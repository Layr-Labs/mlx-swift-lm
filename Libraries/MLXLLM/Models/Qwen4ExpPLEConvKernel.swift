// Copyright © 2026 Eigen Labs.
//
// Fused dilated depthwise 1D short-convolution + SiLU + residual tail + state
// rollout for `Qwen4ExpPLELayer` (`kernelSize = 4, dilation = 3, groups = 8192`).
//
// Because `dilation == 3 != 1`, MLX's `conv_1D_gpu` bypasses both
// `depthwise_conv_1D_gpu` and `depthwise_conv_2D_gpu` and falls through to
// `implicit_gemm_conv_2D_gpu` (`groups = 8,192`, `bm = 32, bn = 8, bk = 16`,
// 128 threads/group = 1,048,576 threads executing 99.85%-padded 32x8x16 MMA
// tiles), preceded by `concatenated([convState, normed])` and followed by
// `silu`, `gated + conv`, `hidden + ple`, and `newConv` / `convStack` slicing.
//
// This module replaces the entire post-mix tail with one coalesced vector
// Metal launch (`grid = (C, T, B)`, `threadGroup = (256, 1, 1)`) using the
// exact sequential FP32 FMA order of Apple Silicon's `simdgroup_bfloat16_matrix`
// (`fma(x3, w3, fma(x2, w2, fma(x1, w1, fma(x0, w0, 0))))`) and MLX's exact
// `Sigmoid` / `SiLU` `bfloat16` rounding, while writing `newConv [B, 9, C]`
// (ordinary decode / prefill) or `convStacks [B, T, 9, C]` (rectangular MTP
// verify) directly without materializing `concatenated([convState, normed])`.
//
// Verified bit-for-bit at load (`preCheck`) against stock `conv1d` + `silu` +
// residual + state slicing across `T = 1, 4, 16`; any mismatch keeps stock.
// Kill switch: `DARKBLOOM_QWEN4_PLE_FUSED_CONV=0`.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

enum Qwen4ExpPLEConvKernel {
    static let envFlag = "DARKBLOOM_QWEN4_PLE_FUSED_CONV"
    static let maxWidth = 65_535
    static let maxBatch = 64
    static let stateLen = 9

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct LaunchKey: Hashable {
        let channels: Int
        let batch: Int
        let width: Int
        let addResidual: Bool
        let captured: Bool
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verifiedChannels: Set<Int> = []
    nonisolated(unsafe) private static var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var widthScalars: [Int: MLXArray] = [:]

    private static func cachedWidth(_ width: Int) -> MLXArray {
        lock.withLock {
            if let hit = widthScalars[width] { return hit }
            let arr = MLXArray([Int32(width)])
            eval(arr)
            if widthScalars.count < 128 { widthScalars[width] = arr }
            return arr
        }
    }

    private static func compatible(
        hidden: MLXArray, gated: MLXArray, normed: MLXArray, convState: MLXArray,
        conv1d: Conv1d, shortConvStateLen: Int, convDilation: Int
    ) -> Int? {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            shortConvStateLen == stateLen, convDilation == 3,
            conv1d.bias == nil, conv1d.stride == 1, conv1d.padding == 0, conv1d.dilation == 3,
            hidden.ndim == 3, gated.shape == hidden.shape, normed.shape == hidden.shape,
            hidden.dtype == .bfloat16, gated.dtype == .bfloat16,
            normed.dtype == .bfloat16, convState.dtype == .bfloat16,
            conv1d.weight.dtype == .bfloat16
        else { return nil }
        let batch = hidden.dim(0)
        let width = hidden.dim(1)
        let channels = hidden.dim(2)
        guard (1 ... maxBatch).contains(batch), (1 ... maxWidth).contains(width),
            channels >= 256, channels % 256 == 0,
            conv1d.groups == channels,
            conv1d.weight.shape == [channels, 4, 1],
            convState.shape == [batch, stateLen, channels]
        else { return nil }
        return channels
    }

    static func applyForward(
        hidden: MLXArray, gated: MLXArray, normed: MLXArray, convState: MLXArray,
        conv1d: Conv1d, shortConvStateLen: Int, convDilation: Int, addResidual: Bool
    ) -> (output: MLXArray, newConv: MLXArray)? {
        guard
            let channels = compatible(
                hidden: hidden, gated: gated, normed: normed, convState: convState,
                conv1d: conv1d, shortConvStateLen: shortConvStateLen, convDilation: convDilation),
            lock.withLock({ verifiedChannels.contains(channels) })
        else { return nil }
        let outs = launchUnchecked(
            hidden: hidden, gated: gated, normed: normed, convState: convState,
            weight: conv1d.weight, channels: channels, addResidual: addResidual, captured: false)
        return (outs[0], outs[1])
    }

    static func applyCaptured(
        hidden: MLXArray, gated: MLXArray, normed: MLXArray, convState: MLXArray,
        conv1d: Conv1d, shortConvStateLen: Int, convDilation: Int, addResidual: Bool
    ) -> (output: MLXArray, convStacks: MLXArray)? {
        guard hidden.dim(1) <= Qwen4ExpPLEFusedChains.maximumWidth,
            let channels = compatible(
                hidden: hidden, gated: gated, normed: normed, convState: convState,
                conv1d: conv1d, shortConvStateLen: shortConvStateLen, convDilation: convDilation),
            lock.withLock({ verifiedChannels.contains(channels) })
        else { return nil }
        let outs = launchUnchecked(
            hidden: hidden, gated: gated, normed: normed, convState: convState,
            weight: conv1d.weight, channels: channels, addResidual: addResidual, captured: true)
        return (outs[0], outs[1])
    }

    private static func launchUnchecked(
        hidden: MLXArray, gated: MLXArray, normed: MLXArray, convState: MLXArray,
        weight: MLXArray, channels: Int, addResidual: Bool, captured: Bool
    ) -> [MLXArray] {
        let batch = hidden.dim(0)
        let width = hidden.dim(1)
        let tScalar = cachedWidth(width)
        let key = LaunchKey(
            channels: channels, batch: batch, width: width,
            addResidual: addResidual, captured: captured)
        let launch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = launches[key] { return hit }
            let stateShape =
                captured ? [batch, width, stateLen, channels] : [batch, stateLen, channels]
            let kernel = captured ? capturedKernel : forwardKernel
            let built = kernel.prepare(
                template: [
                    ("C", channels),
                    ("ADD_RES", addResidual),
                ],
                grid: (channels, width, batch),
                threadGroup: (256, 1, 1),
                outputShapes: [[batch, width, channels], stateShape],
                outputDTypes: [.bfloat16, .bfloat16])
            if launches.count < 128 { launches[key] = built }
            return built
        }
        return launch([convState, normed, weight, gated, hidden, tScalar])
    }

    @discardableResult
    static func preCheck(
        conv1d: Conv1d, shortConvStateLen: Int, convDilation: Int, channels: Int
    ) -> Bool {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            shortConvStateLen == stateLen, convDilation == 3,
            channels >= 256, channels % 256 == 0,
            conv1d.bias == nil, conv1d.stride == 1, conv1d.padding == 0, conv1d.dilation == 3,
            conv1d.groups == channels,
            conv1d.weight.shape == [channels, 4, 1],
            conv1d.weight.dtype == .bfloat16
        else { return false }
        if lock.withLock({ verifiedChannels.contains(channels) }) { return true }

        var ok = true
        for (probe, (width, scale)) in [(1, Float(0.9)), (4, Float(2.1)), (16, Float(0.4))]
            .enumerated()
        where ok {
            let st = (MLXRandom.normal(
                [1, stateLen, channels], key: MLXRandom.key(UInt64(0x5043_5630 + probe * 4))) * scale)
                .asType(.bfloat16)
            let nm = (MLXRandom.normal(
                [1, width, channels], key: MLXRandom.key(UInt64(0x5043_5631 + probe * 4))) * scale)
                .asType(.bfloat16)
            let gt = (MLXRandom.normal(
                [1, width, channels], key: MLXRandom.key(UInt64(0x5043_5632 + probe * 4))) * scale)
                .asType(.bfloat16)
            let hd = (MLXRandom.normal(
                [1, width, channels], key: MLXRandom.key(UInt64(0x5043_5633 + probe * 4))) * scale)
                .asType(.bfloat16)

            let convInput = concatenated([st, nm], axis: 1)
            let conv = conv1d(convInput)
            let siluConv = MLXNN.silu(conv)
            let refNoRes = gt + siluConv
            let refRes = hd + refNoRes
            let refNewConv = convInput[0..., (-stateLen)..., 0...]

            let fwdRes = launchUnchecked(
                hidden: hd, gated: gt, normed: nm, convState: st, weight: conv1d.weight,
                channels: channels, addResidual: true, captured: false)
            let fwdNoRes = launchUnchecked(
                hidden: hd, gated: gt, normed: nm, convState: st, weight: conv1d.weight,
                channels: channels, addResidual: false, captured: false)
            eval(refRes, refNoRes, refNewConv, fwdRes[0], fwdRes[1], fwdNoRes[0], fwdNoRes[1])
            if !all(refRes.view(dtype: .uint16) .== fwdRes[0].view(dtype: .uint16)).item(Bool.self)
                || !all(refNewConv.view(dtype: .uint16) .== fwdRes[1].view(dtype: .uint16))
                    .item(Bool.self)
                || !all(refNoRes.view(dtype: .uint16) .== fwdNoRes[0].view(dtype: .uint16))
                    .item(Bool.self)
            {
                ok = false
                break
            }

            if width <= 8 {
                let refStack = concatenated(
                    (0 ..< width).map { pos in
                        convInput[0 ..< 1, (pos + 1) ..< (pos + 1 + stateLen), 0...]
                    }, axis: 0)
                let capRes = launchUnchecked(
                    hidden: hd, gated: gt, normed: nm, convState: st, weight: conv1d.weight,
                    channels: channels, addResidual: true, captured: true)
                let capStack = capRes[1].reshaped([width, stateLen, channels])
                eval(refStack, capRes[0], capStack)
                if !all(refRes.view(dtype: .uint16) .== capRes[0].view(dtype: .uint16))
                    .item(Bool.self)
                    || !all(refStack.view(dtype: .uint16) .== capStack.view(dtype: .uint16))
                        .item(Bool.self)
                {
                    ok = false
                    break
                }
            }
        }
        if ok {
            lock.withLock { _ = verifiedChannels.insert(channels) }
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-ple-conv] load-time self-check: \(ok ? "ok" : "mismatched (off)")\n".utf8))
        return ok
    }

    private static let sharedHeader = """
        inline bfloat16_t qwen4_ple_conv_silu_elem(
            const device bfloat16_t* st_b,
            const device bfloat16_t* nm_b,
            const device bfloat16_t* w_c,
            uint c,
            uint t,
            uint ch
        ) {
            constexpr uint STATE_LEN = 9u;
            const size_t c_sz = size_t(ch);
            const float x0 = float((t + 0u < STATE_LEN) ? st_b[size_t(t + 0u) * c_sz + c] : nm_b[size_t(t + 0u - STATE_LEN) * c_sz + c]);
            const float x1 = float((t + 3u < STATE_LEN) ? st_b[size_t(t + 3u) * c_sz + c] : nm_b[size_t(t + 3u - STATE_LEN) * c_sz + c]);
            const float x2 = float((t + 6u < STATE_LEN) ? st_b[size_t(t + 6u) * c_sz + c] : nm_b[size_t(t + 6u - STATE_LEN) * c_sz + c]);
            const float x3 = float((t + 9u < STATE_LEN) ? st_b[size_t(t + 9u) * c_sz + c] : nm_b[size_t(t + 9u - STATE_LEN) * c_sz + c]);
            float acc = metal::fma(x0, float(w_c[0]), 0.0f);
            acc = metal::fma(x1, float(w_c[1]), acc);
            acc = metal::fma(x2, float(w_c[2]), acc);
            acc = metal::fma(x3, float(w_c[3]), acc);
            const bfloat16_t cv = bfloat16_t(acc);
            const bfloat16_t y = bfloat16_t(1.0f) / (bfloat16_t(1.0f) + metal::precise::exp(metal::abs(cv)));
            const bfloat16_t sig = (cv < bfloat16_t(0.0f)) ? y : (bfloat16_t(1.0f) - y);
            return cv * sig;
        }
        """

    private static let forwardKernel = MLXFast.metalKernel(
        name: "qwen4_ple_conv_forward",
        inputNames: ["state", "normed", "weight", "gated", "hidden", "t_in"],
        outputNames: ["out", "new_conv"],
        source: """
            constexpr uint CH = uint(C);
            constexpr uint STATE_LEN = 9u;
            const uint c = thread_position_in_grid.x;
            const uint t = thread_position_in_grid.y;
            const uint b = thread_position_in_grid.z;
            const uint T_LEN = uint(t_in[0]);
            const device bfloat16_t* st_b = state + size_t(b) * size_t(STATE_LEN) * size_t(CH);
            const device bfloat16_t* nm_b = normed + size_t(b) * size_t(T_LEN) * size_t(CH);
            const bfloat16_t sv = qwen4_ple_conv_silu_elem(st_b, nm_b, weight + size_t(c) * 4u, c, t, CH);
            const size_t idx = (size_t(b) * size_t(T_LEN) + size_t(t)) * size_t(CH) + size_t(c);
            const bfloat16_t ple = gated[idx] + sv;
            out[idx] = ADD_RES ? (hidden[idx] + ple) : ple;
            if (t + 1u == T_LEN) {
                device bfloat16_t* nc_b = new_conv + size_t(b) * size_t(STATE_LEN) * size_t(CH);
                for (uint s = 0u; s < STATE_LEN; ++s) {
                    const uint pos = T_LEN + s;
                    nc_b[size_t(s) * size_t(CH) + size_t(c)] =
                        (pos < STATE_LEN)
                        ? st_b[size_t(pos) * size_t(CH) + size_t(c)]
                        : nm_b[size_t(pos - STATE_LEN) * size_t(CH) + size_t(c)];
                }
            }
            """,
        header: sharedHeader,
        ensureRowContiguous: true)

    private static let capturedKernel = MLXFast.metalKernel(
        name: "qwen4_ple_conv_captured",
        inputNames: ["state", "normed", "weight", "gated", "hidden", "t_in"],
        outputNames: ["out", "conv_stacks"],
        source: """
            constexpr uint CH = uint(C);
            constexpr uint STATE_LEN = 9u;
            const uint c = thread_position_in_grid.x;
            const uint t = thread_position_in_grid.y;
            const uint b = thread_position_in_grid.z;
            const uint T_LEN = uint(t_in[0]);
            const device bfloat16_t* st_b = state + size_t(b) * size_t(STATE_LEN) * size_t(CH);
            const device bfloat16_t* nm_b = normed + size_t(b) * size_t(T_LEN) * size_t(CH);
            const bfloat16_t sv = qwen4_ple_conv_silu_elem(st_b, nm_b, weight + size_t(c) * 4u, c, t, CH);
            const size_t idx = (size_t(b) * size_t(T_LEN) + size_t(t)) * size_t(CH) + size_t(c);
            const bfloat16_t ple = gated[idx] + sv;
            out[idx] = ADD_RES ? (hidden[idx] + ple) : ple;
            device bfloat16_t* cs_bt =
                conv_stacks + ((size_t(b) * size_t(T_LEN) + size_t(t)) * size_t(STATE_LEN)) * size_t(CH);
            for (uint s = 0u; s < STATE_LEN; ++s) {
                const uint pos = t + 1u + s;
                cs_bt[size_t(s) * size_t(CH) + size_t(c)] =
                    (pos < STATE_LEN)
                    ? st_b[size_t(pos) * size_t(CH) + size_t(c)]
                    : nm_b[size_t(pos - STATE_LEN) * size_t(CH) + size_t(c)];
            }
            """,
        header: sharedHeader,
        ensureRowContiguous: true)
}
