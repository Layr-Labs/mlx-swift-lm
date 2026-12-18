// Copyright © 2026 Eigen Labs.
//
// Qwen4 (qwen4_moe) MoE prefill: the routed experts and the sigmoid-gated
// shared expert of one prompt window `[1, T, 2048]` (T > 32: more than 256
// sorted assignments, past the per-assignment QMV), as a
// Qwen4-owned dispatch from `Qwen4ExpDecoderLayer.routedMLP`. Qwen4 A3B's
// MoE: a dense bf16 router 2048 -> 256, a precise softmax and the top-8 with
// normalized scores, 256 experts of 4-bit g64 affine fused gate/up
// (2048 -> 2 x 512) and down (512 -> 2048), SwiGLU, a slot-order weighted
// combine, and a shared expert (8-bit g128, 512 wide) gated by
// sigmoid(shared_expert_gate(x)).
//
// This first version is the same graph the shared `Qwen35SparseMoeBlock`
// builds for these windows, op for op (so the same bits), split into named
// prefill profile stages (`DARKBLOOM_QWEN4_PREFILL_PROFILE=1`):
//   moe.router   gate(x), precise softmax, top-8 (argpartition), normalize
//   moe.sort     the route sort: order, its inverse, the replicated rows
//   moe.gateup   sorted gather QMM over the fused gate/up bank
//   moe.swiglu   silu(gate) * up
//   moe.down     sorted gather QMM over the down bank
//   moe.combine  the inverse-order slot-order weighted sum
//   moe.shared   the shared expert; moe.sgate its N = 1 gate; the combine
// Faster exact kernels replace stages one at a time behind their own
// switches. `DARKBLOOM_QWEN4_MOE_PREFILL=0` keeps the shared block.
// Where the GPU has tensor units the expert GEMMs run on Qwen4ExpNAXGateUp
// (MLX's sorted NAX arithmetic per element; row map, SwiGLU epilogue and
// down projection behind their own switches; kill
// `DARKBLOOM_QWEN4_MOE_NAX_GATEUP=0`), each kernel kind checked bit for bit
// against this graph before it is used.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSparseMoePrefill {
    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_PREFILL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// Sorted windows of up to this many expert assignments take the
    /// per-assignment QMV in the shared block (`Qwen4ExpAffineQMV.maxAssignments`,
    /// asserted equal in the tests); this dispatch covers the windows past it,
    /// where the expert GEMMs are MLX's sorted gather QMM.
    static let qmvSortedAssignmentLimit = 256

    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    static func snapshot() -> Int { lock.withLock { calls } }

    typealias Bank = (
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
    )

    /// The block's routed gate/up and down banks (4-bit g64 affine, no bias,
    /// no global scales), or nil.
    static func expertBanks(_ switchMLP: SwitchGLU) -> (gateUp: Bank, down: Bank)? {
        var gateUp: Bank?
        var down: Bank?
        for (path, module) in switchMLP.leafModules().flattened() {
            guard let q = module as? QuantizedSwitchLinear,
                ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedSwitchLinear.self),
                q.mode == .affine, let biases = q.biases, q.bits == 4, q.groupSize == 64,
                q.weight.dtype == .uint32, q.weight.ndim == 3,
                q.scales.dtype == .bfloat16, biases.dtype == .bfloat16
            else { continue }
            let names = Set(q.parameters().flattened().map(\.0))
            guard names == ["weight", "scales", "biases"] else { continue }
            if path == "gate_up_proj" { gateUp = (q.weight, q.scales, biases, q.bits, q.groupSize) }
            if path == "down_proj" { down = (q.weight, q.scales, biases, q.bits, q.groupSize) }
        }
        guard let gateUp, let down else { return nil }
        return (gateUp, down)
    }

    /// The block's output for a prompt window, or nil (the caller keeps the
    /// shared block).
    static func apply(_ block: Qwen35SparseMoeBlock, _ x: MLXArray) -> MLXArray? {
        let env = Qwen4ExpEnvironment.snapshot
        guard isEnabled, x.ndim == 3, x.dim(0) == 1, x.dim(1) * 8 > qmvSortedAssignmentLimit,
            x.dtype == .bfloat16, x.dim(2) == 2048,
            block.numExperts == 256, block.topK == 8, block.normTopkProb,
            Qwen4ExpFusions.isEnabled, Qwen4ExpRowOwnedRouter.enabled(),
            Qwen4WeightedExpertUnsort.isEnabled(),
            env["DARKBLOOM_QWEN4_EXACT_SHARED_GATE"] != "0",
            env["DARKBLOOM_QWEN4_A3B_PREFILL_TILES"] != "1",
            SwitchGLUSortScope.minimumAssignments == nil,
            !Qwen35BatchDecodeProjection.applies(x),
            let banks = expertBanks(block.switchMLP)
        else { return nil }
        typealias P = Qwen4ExpDecodeProfile
        let tokenShape = x.shape
        let hidden = 512
        // Diagnostic builds only (`-DQWEN4_NAX_DIAG_SELFTEST`): the once-per-
        // process device self-test of the tensor-unit kernels on these banks.
        if Qwen4ExpNAXGateUp.selfTestRequested {
            Qwen4ExpNAXGateUp.runSelfTestOnce(
                gateUp: (banks.gateUp.weight, banks.gateUp.scales, banks.gateUp.biases),
                down: (banks.down.weight, banks.down.scales, banks.down.biases), hidden: hidden)
        }

        // Router: dense bf16 gate, precise softmax, top-8, normalized scores
        // (the stock route for more than 16 rows).
        let route = P.substage(
            "moe.router",
            {
                let probabilities = MLX.softmax(block.gate(x), axis: -1, precise: true)
                return qwen35A3BStockRoute(probabilities, topK: 8, normalize: true)
            }, arrays: { [$0.expertIDs, $0.routeScores] })
        let flatX = x.reshaped([-1, x.dim(-1)])
        let flatIndices = route.expertIDs.reshaped([-1, 8])
        let weights = route.routeScores.reshaped([-1, 8]).asType(x.dtype)

        // The tensor-unit expert GEMMs (Qwen4ExpNAXGateUp; nil without tensor
        // units or with the kill), each checked against the stock graph below
        // before it is used.
        // Only windows MLX itself sends to its sorted NAX kernel (at least
        // 1024 sorted rows: 128 tokens); shorter ones keep the stock graph,
        // whose gather QMV these kernels do not reproduce.
        let nax =
            x.dim(1) * 8 >= Qwen4ExpNAXGateUp.sortedRouteRows(experts: block.numExperts)
            ? Qwen4ExpNAXGateUp.activeOptions : nil
        let rowMapped = nax?.rowMap == true

        // Route sort (stable by expert, then route), its inverse, and the
        // replicated token rows (or, row-mapped, each sorted row's token row:
        // the replicated copy is then only built by the self-check).
        let sorted = P.substage(
            "moe.sort",
            { () -> (rows: MLXArray?, ids: MLXArray, inverse: MLXArray, rowMap: MLXArray?) in
                if rowMapped {
                    let flat = flatIndices.flattened()
                    let order = argSort(flat)
                    return (
                        nil, flat[order], argSort(order),
                        order.floorDivide(8).asType(.uint32)
                    )
                }
                let (rows, ids, inverse) = gatherSort(
                    x: MLX.expandedDimensions(flatX, axes: [-2, -3]), indices: flatIndices)
                return (rows, ids, inverse, nil)
            },
            arrays: { sort in
                [sort.ids, sort.inverse] + [sort.rows, sort.rowMap].compactMap { $0 }
            })
        let ids = sorted.ids
        let inverseOrder = sorted.inverse
        let rows: () -> MLXArray = {
            sorted.rows ?? MLX.expandedDimensions(flatX[sorted.rowMap!], axis: -2)
        }

        func gatherQMM(_ input: MLXArray, _ bank: Bank) -> MLXArray {
            Qwen4ExpActivation.keep(
                MLX.gatherQuantizedMM(
                    input, bank.weight, scales: bank.scales, biases: bank.biases,
                    lhsIndices: nil, rhsIndices: ids, transpose: true,
                    groupSize: bank.groupSize, bits: bank.bits, mode: .affine,
                    sortedIndices: true))
        }
        func swiGLU(_ gateUp: MLXArray) -> MLXArray {
            compiledSiluProduct(gateUp[.ellipsis, ..<hidden], gateUp[.ellipsis, hidden...])
        }
        let naxIDs = ids.dtype == .uint32 ? ids : ids.asType(.uint32)
        let naxGateUpInput = rowMapped ? flatX : (sorted.rows ?? flatX)
        let naxGateUpOptions = nax.map {
            Qwen4ExpNAXGateUp.gateUpOptions(forPromptTokens: x.dim(1), $0)
        }
        let naxGateUp =
            nax.map {
                Qwen4ExpNAXGateUp.supports(
                    x: naxGateUpInput, ids: naxIDs, rowMap: sorted.rowMap,
                    weight: banks.gateUp.weight, scales: banks.gateUp.scales,
                    biases: banks.gateUp.biases)
                    && (!$0.swiGLU || banks.gateUp.weight.dim(1) == 2 * hidden)
            } ?? false
        func naxProject(
            _ input: MLXArray, _ bank: Bank, rowMap: MLXArray?, swiGLU: Bool,
            options: Qwen4ExpNAXGateUp.Options
        ) -> MLXArray {
            Qwen4ExpNAXGateUp.launch(
                x: input, ids: naxIDs, rowMap: rowMap, weight: bank.weight, scales: bank.scales,
                biases: bank.biases, swiGLU: swiGLU, options: options)
        }

        let activated: MLXArray
        if let nax, let gateUpOptions = naxGateUpOptions, naxGateUp, nax.swiGLU {
            activated = P.substage("moe.gateup") {
                Qwen4ExpNAXGateUp.checked(
                    "gateup+swiglu \(gateUpOptions)", rows: naxIDs.size,
                    experts: block.numExperts,
                    kernel: {
                        naxProject(
                            naxGateUpInput, banks.gateUp, rowMap: sorted.rowMap, swiGLU: true,
                            options: gateUpOptions)
                    },
                    stock: { swiGLU(gatherQMM(rows(), banks.gateUp)) })
            }
        } else if let gateUpOptions = naxGateUpOptions, naxGateUp {
            let gateUp = P.substage("moe.gateup") {
                Qwen4ExpNAXGateUp.checked(
                    "gateup \(gateUpOptions)", rows: naxIDs.size, experts: block.numExperts,
                    kernel: {
                        naxProject(
                            naxGateUpInput, banks.gateUp, rowMap: sorted.rowMap, swiGLU: false,
                            options: gateUpOptions)
                    },
                    stock: { gatherQMM(rows(), banks.gateUp) })
            }
            activated = P.substage("moe.swiglu") { swiGLU(gateUp) }
        } else {
            let gateUp = P.substage("moe.gateup") { gatherQMM(rows(), banks.gateUp) }
            activated = P.substage("moe.swiglu") { swiGLU(gateUp) }
        }
        let down: MLXArray
        if let nax, nax.down,
            Qwen4ExpNAXGateUp.supports(
                x: activated, ids: naxIDs, rowMap: nil, weight: banks.down.weight,
                scales: banks.down.scales, biases: banks.down.biases)
        {
            down = P.substage("moe.down") {
                Qwen4ExpNAXGateUp.checked(
                    "down \(nax)", rows: naxIDs.size, experts: block.numExperts,
                    kernel: {
                        naxProject(
                            activated, banks.down, rowMap: nil, swiGLU: false, options: nax)
                    },
                    stock: { gatherQMM(activated, banks.down) })
            }
        } else {
            down = P.substage("moe.down") { gatherQMM(activated, banks.down) }
        }
        let combined = P.substage("moe.combine") {
            weightedExpertUnsort(
                sortedOutputs: MLX.squeezed(down, axis: -2), inverseOrder: inverseOrder,
                weights: weights
            ).reshaped(tokenShape)
        }

        // Shared expert, its N = 1 gate, and the gated combine.
        let sharedY = P.substage("moe.shared") { block.sharedExpert.qwen4AffinePrefill(x) }
        let sharedGate = P.substage("moe.sgate") {
            Qwen4ExpAffineQMM.apply(block.sharedExpertGate, x)
        }
        let y = P.substage("moe.mix") {
            Qwen4ExpFusions.sharedExpertCombine(combined, sharedGate, sharedY)
        }
        lock.withLock { calls += 1 }
        return y
    }
}
