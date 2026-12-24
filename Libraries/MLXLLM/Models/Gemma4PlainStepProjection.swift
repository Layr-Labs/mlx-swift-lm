// Copyright © 2026 Eigen Labs.
// Per-row arithmetic of MLX's `qmv_fast_impl` and `qmv_impl` with `load_vector`
// and `qdot` (mlx/backend/metal/kernels/quantized.h), Copyright © 2023-2024
// Apple Inc., MIT license.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Gemma 4's dense products of one request's verify window with the bits of its
/// plain steps (`CBv2MTPPlainStepWindow`).
///
/// MLX multiplies one row with `qmv_fast` or `qmv`, and two to seven with
/// `qmv_wide`, which adds up in another order. The kernel here keeps the
/// arithmetic of the first two for every row and reads each weight once for all
/// of them. It runs only where `check` found the plain step's bytes on the
/// model's own weights; everything else goes to MLX's kernel for one row, once
/// per row: slower, the same bits.
enum Gemma4PlainStepProjection {
    static let checkedRows = 2 ... 3

    static func applies(_ input: MLXArray) -> Bool {
        CBv2MTPPlainStepWindow.active && input.ndim == 3 && input.dim(0) == 1 && input.dim(1) > 1
    }

    static func linear(_ linear: Linear, _ input: MLXArray) -> MLXArray? {
        guard applies(input) else { return nil }
        guard let bank = Bank(linear) else { return perPosition(input, linear.callAsFunction) }
        let result = product(input, bank)
        return linear.bias.map { result + $0 } ?? result
    }

    static func embedding(_ embedding: Embedding, _ input: MLXArray) -> MLXArray? {
        guard applies(input) else { return nil }
        guard let bank = Bank(embedding) else { return perPosition(input, embedding.asLinear) }
        return product(input, bank)
    }

    private static func perPosition(
        _ input: MLXArray, _ forward: (MLXArray) -> MLXArray
    ) -> MLXArray {
        concatenated((0 ..< input.dim(1)).map { forward(input[0..., $0 ..< $0 + 1]) }, axis: 1)
    }

    /// Affine 8-bit weights in groups of 64 with BF16 constants, as the served
    /// Gemma 4 has them, in whole blocks of eight outputs.
    struct Bank {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray

        var inputs: Int { weight.dim(1) * 4 }
        var outputs: Int { weight.dim(0) }

        init?(_ module: Module) {
            if type(of: module) == QuantizedLinear.self, let packed = module as? QuantizedLinear {
                self.init(
                    packed.weight, packed.scales, packed.biases, packed.globalScale,
                    packed.groupSize, packed.bits, packed.mode)
            } else if type(of: module) == QuantizedEmbedding.self,
                let packed = module as? QuantizedEmbedding
            {
                self.init(
                    packed.weight, packed.scales, packed.biases, packed.globalScale,
                    packed.groupSize, packed.bits, packed.mode)
            } else {
                return nil
            }
        }

        private init?(
            _ weight: MLXArray, _ scales: MLXArray, _ biases: MLXArray?, _ globalScale: MLXArray?,
            _ groupSize: Int, _ bits: Int, _ mode: QuantizationMode
        ) {
            guard let biases, globalScale == nil, mode == .affine, bits == 8, groupSize == 64,
                weight.ndim == 2, weight.dtype == .uint32, scales.dtype == .bfloat16,
                biases.dtype == .bfloat16, weight.dim(0) % 8 == 0,
                // MLX has a third kernel for 64 and 128 inputs.
                weight.dim(1) * 4 % 64 == 0, weight.dim(1) * 4 > 128,
                scales.shape == [weight.dim(0), weight.dim(1) / 16], biases.shape == scales.shape
            else { return nil }
            (self.weight, self.scales, self.biases) = (weight, scales, biases)
        }
    }

    private static func product(_ input: MLXArray, _ bank: Bank) -> MLXArray {
        let rows = input.dim(1)
        if input.dtype == .bfloat16, holds(Form(bank, rows: rows)) { return launch(input, bank) }
        return Gemma4BatchDecodeProjection.project(
            input.reshaped(rows, 1, input.dim(2)), weight: bank.weight, scales: bank.scales,
            biases: bank.biases, groupSize: 64, bits: 8
        ).reshaped(1, rows, bank.outputs)
    }

    // MARK: - Check at load

    private struct Form: Hashable {
        let inputs: Int
        let outputs: Int
        let rows: Int

        init(_ bank: Bank, rows: Int) {
            (inputs, outputs, self.rows) = (bank.inputs, bank.outputs, rows)
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var checked: [Form: Bool] = [:]

    private static func holds(_ form: Form) -> Bool { lock.withLock { checked[form] == true } }

    /// Multiplies every bank with the same rows as plain steps and as windows of
    /// two and three rows. A shape is used only if all its banks agree byte for
    /// byte; one line on stderr says how it went.
    static func check(_ modules: [Module]) {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let start = ContinuousClock.now
        let banks = modules.compactMap(Bank.init)
        var probes: [Int: MLXArray] = [:]
        var differs: [Form: [MLXArray]] = [:]
        for bank in banks {
            let x =
                probes[bank.inputs]
                ?? MLXRandom.normal(
                    [1, checkedRows.upperBound, bank.inputs], key: MLXRandom.key(26)
                ).asType(.bfloat16)
            probes[bank.inputs] = x
            let steps = concatenated(
                (0 ..< checkedRows.upperBound).map {
                    quantizedMM(
                        x[0..., $0 ..< $0 + 1], bank.weight, scales: bank.scales,
                        biases: bank.biases, transpose: true, groupSize: 64, bits: 8)
                }, axis: 1
            ).view(dtype: .uint16)
            for rows in checkedRows {
                let window = launch(x[0..., ..<rows], bank).view(dtype: .uint16)
                differs[Form(bank, rows: rows), default: []].append(
                    (window .!= steps[0..., ..<rows]).any())
            }
        }
        let verdicts = differs.map { (form: $0.key, differs: stacked($0.value).any()) }
        let error: String? = {
            do {
                try withError { fault in
                    eval(verdicts.map(\.differs))
                    try fault.check()
                }
                return nil
            } catch { return "\(error)" }
        }()
        var failed: [Form] = []
        for verdict in verdicts {
            let same = error == nil && !verdict.differs.item(Bool.self)
            if !same { failed.append(verdict.form) }
            lock.withLock { checked[verdict.form] = same }
        }
        let line =
            "[gemma-exact-json] checked \(banks.count) of \(modules.count) dense products, "
            + "\(verdicts.count - failed.count) of \(verdicts.count) forms equal plain steps"
            + failed.map { ", not \($0.inputs)x\($0.outputs) at \($0.rows) rows" }.joined()
            + (error.map { ", \($0)" } ?? "") + ", \(ContinuousClock.now - start)\n"
        try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
    }

    // MARK: - Kernel

    private static func launch(_ input: MLXArray, _ bank: Bank) -> MLXArray {
        // `qmv_fast` takes whole blocks of 256 inputs, eight a lane; `qmv` the rest, four a lane.
        kernel(
            [input, bank.weight, bank.scales, bank.biases],
            template: [("ROWS", input.dim(1)), ("VALUES", bank.inputs % 256 == 0 ? 8 : 4)],
            grid: (32, bank.outputs / 4, 1), threadGroup: (32, 2, 1),
            outputShapes: [[1, input.dim(1), bank.outputs]], outputDTypes: [.bfloat16])[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "gemma4_plain_step_qmv", inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            const int inputs = w_shape[1] * 4;
            const int outputs = w_shape[0];
            const int groups = inputs / 64;
            const int lane = int(thread_index_in_simdgroup);
            const int out_row = int(threadgroup_position_in_grid.y) * 8
                + int(simdgroup_index_in_threadgroup) * 4;
            const device uint8_t* ws =
                (const device uint8_t*)w + size_t(out_row) * inputs + lane * VALUES;
            const device bfloat16_t* sl = scales + size_t(out_row) * groups + lane / (64 / VALUES);
            const device bfloat16_t* bl = biases + size_t(out_row) * groups + lane / (64 / VALUES);

            float result[ROWS][4];
            for (int r = 0; r < ROWS; r++) {
                for (int row = 0; row < 4; row++) { result[r][row] = 0; }
            }
            float values[ROWS][VALUES];
            float sum[ROWS];

            // The last block of `qmv` may be short; its lanes hold four values or none.
            for (int k = lane * VALUES; k < inputs; k += VALUES * 32) {
                for (int r = 0; r < ROWS; r++) {
                    const device bfloat16_t* xr = x + size_t(r) * inputs + k;
                    float s = 0;
                    for (int i = 0; i < VALUES; i++) {
                        s += xr[i];
                        values[r][i] = xr[i];
                    }
                    sum[r] = s;
                }
                for (int row = 0; row < 4; row++) {
                    const device uint8_t* wl = ws + size_t(row) * inputs;
                    const float scale = sl[row * groups];
                    const float bias = bl[row * groups];
                    for (int r = 0; r < ROWS; r++) {
                        float accum = 0;
                        for (int i = 0; i < VALUES; i++) { accum += values[r][i] * wl[i]; }
                        result[r][row] += scale * accum + sum[r] * bias;
                    }
                }
                ws += VALUES * 32;
                sl += VALUES / 2;
                bl += VALUES / 2;
            }

            for (int r = 0; r < ROWS; r++) {
                for (int row = 0; row < 4; row++) {
                    const float value = simd_sum(result[r][row]);
                    if (lane == 0) {
                        y[size_t(r) * outputs + out_row + row] = static_cast<bfloat16_t>(value);
                    }
                }
            }
            """, ensureRowContiguous: true)
}
