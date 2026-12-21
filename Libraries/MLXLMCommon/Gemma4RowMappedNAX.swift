// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0

import Cmlx
import Foundation
import MLX

/// A guarded ordinary-evaluation route; transformations keep the original graph.
enum Gemma4RowMappedNAX {
    // Automatic on eligible inputs; explicit settings retain their previous meaning.
    static let requested =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_NAX_ROW_MAP", default: "1"] == "1"
    // Affine 4-bit group-32 expert banks (the QAT lattice) are opt-in; unset keeps
    // the parent route, which admits group-64 banks only.
    static let groupSize32Requested =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_NAX_GROUP32"] == "1"

    #if canImport(Metal)
    /// Tests substitute kernels here; production never sets it.
    @TaskLocal static var kernels: Gemma4RowMappedNAXKernel.Kernels =
        Gemma4RowMappedNAXKernel.production
    #endif

    private static func ordinary(_ array: MLXArray) -> Bool {
        var identity: UInt = 0
        var ordinary = false
        return _mlx_array_constant_cache_identity(&identity, &ordinary, array.ctx) == 0
            && ordinary
    }

    static func supported(_ bank: QuantizedSwitchLinear) -> Bool {
        ObjectIdentifier(type(of: bank)) == ObjectIdentifier(QuantizedSwitchLinear.self)
            && !bank.training && bank.bias == nil
            && bank.mode == .affine && bank.bits == 4 && bank.groupSize == 64
            && bank.globalScales == nil
            && bank.weight.shape == [128, 704, 352] && bank.weight.dtype == .uint32
            && bank.scales.shape == [128, 704, 44] && bank.scales.dtype == .bfloat16
            && bank.biases?.shape == [128, 704, 44] && bank.biases?.dtype == .bfloat16
    }

    static func supportedGroup32(_ bank: QuantizedSwitchLinear) -> Bool {
        ObjectIdentifier(type(of: bank)) == ObjectIdentifier(QuantizedSwitchLinear.self)
            && !bank.training && bank.bias == nil
            && bank.mode == .affine && bank.bits == 4 && bank.groupSize == 32
            && bank.globalScales == nil
            && bank.weight.shape == [128, 704, 352] && bank.weight.dtype == .uint32
            && bank.scales.shape == [128, 704, 88] && bank.scales.dtype == .bfloat16
            && bank.biases?.shape == [128, 704, 88] && bank.biases?.dtype == .bfloat16
    }

    static func supportsDownProjection(
        _ projection: SwitchLinear, groupSize32: Bool = groupSize32Requested
    ) -> Bool {
        guard let bank = projection as? QuantizedSwitchLinear,
            ObjectIdentifier(type(of: bank)) == ObjectIdentifier(QuantizedSwitchLinear.self),
            !bank.training, bank.bias == nil, bank.globalScales == nil,
            bank.mode == .affine, bank.bits == 4,
            bank.weight.shape == [128, 2816, 88], bank.weight.dtype == .uint32,
            bank.scales.dtype == .bfloat16,
            let biases = bank.biases, biases.dtype == .bfloat16
        else { return false }
        let groups: Int
        switch bank.groupSize {
        case 64: groups = 11
        case 32 where groupSize32: groups = 22
        default: return false
        }
        guard bank.scales.shape == [128, 2816, groups], biases.shape == [128, 2816, groups]
        else { return false }
        return [bank.weight, bank.scales, biases].allSatisfy(ordinary)
    }

    /// All arrays remain live graph inputs. No weight, map or array identity is cached.
    /// The caller owns the stock-module and explicit-prefill contract.
    static func tryPair(
        _ x: MLXArray, indices: MLXArray, gate: SwitchLinear, up: SwitchLinear,
        enabled: Bool = requested, groupSize32: Bool = groupSize32Requested
    ) -> (gate: MLXArray, up: MLXArray, sorted: MLXArray, inverseOrder: MLXArray)? {
        #if canImport(Metal)
        guard enabled, x.ndim == 2, x.dim(1) == 2816, x.dtype == .bfloat16,
            x.dim(0) >= 64, x.dim(0) <= 2048,
            indices.shape == [x.dim(0), 8], indices.dtype == .uint32,
            let gate = gate as? QuantizedSwitchLinear,
            let up = up as? QuantizedSwitchLinear,
            MLXProcessStreams.isOnDefaultGPUStream
        else { return nil }
        let group32: Bool
        if supported(gate) && supported(up) {
            group32 = false
        } else if groupSize32, supportedGroup32(gate), supportedGroup32(up) {
            group32 = true
        } else {
            return nil
        }
        guard let gateBiases = gate.biases, let upBiases = up.biases else { return nil }
        let kernels = Self.kernels
        // Read the core's actual OS/architecture/build gate after CPU refusal.
        guard
            !kernels.requiresNAX
                || (GPU.gemma4ExpertQMMDiagnostics().naxAvailable
                    && NAXKernelEnablement.provenForHost(.gemma4RowMappedNAX)),
            [
                x, indices, gate.weight, gate.scales, gateBiases,
                up.weight, up.scales, upBiases,
            ].allSatisfy(ordinary)
        else { return nil }
        // The first call that passes the checks above compiles the selected kernels.
        let kernelsAvailable: Bool
        if group32 {
            kernelsAvailable = kernels.availableGroup32
        } else {
            kernelsAvailable = kernels.available
        }
        guard kernelsAvailable else { return nil }

        let flat = indices.flattened()
        let order = argSort(flat)
        let sorted = flat[order]
        let rowMap = order.floorDivide(8)
        let tokenRows = x.reshaped([-1, 1, 2816])
        guard [order, sorted, rowMap, tokenRows].allSatisfy(ordinary) else { return nil }
        let pair = Gemma4RowMappedNAXKernel.pair(
            tokenRows: tokenRows, sortedExperts: sorted, rowMap: rowMap,
            gate: .init(weight: gate.weight, scales: gate.scales, biases: gateBiases),
            up: .init(weight: up.weight, scales: up.scales, biases: upBiases),
            groupSize: group32 ? 32 : 64, kernels: kernels)
        CBv2StepProfiler.recordEvent("v2.gemma4.nax.row_map")
        return (pair.gate, pair.up, sorted, argSort(order))
        #else
        return nil
        #endif
    }
}
