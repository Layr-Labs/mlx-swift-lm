// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The exact multi-row tile (`Qwen4ExpTileQMV`'s kernel, copied verbatim in
// `Qwen4ExpTileR4Sources.swift`) at 4 output rows per SIMD group for 2-4
// window rows. Each lane loads and expands its window rows' x once per K
// block and shares them across the SIMD group's output rows, so R=4 halves
// the per-weight x work of the stock R=2 tables. Every output keeps the
// one-row statements and order (`qmv_unpack`, `qmv_qdot_unpacked`,
// `simd_sum`), so the bits do not depend on R.
//
// Kinds are checked at load against the one-row route on the real bank
// (`preCheck`, from `Qwen4ExpAffineQMM.preCheckTiles`); an unchecked or
// mismatched kind keeps the stock route. `DARKBLOOM_QWEN4_TILE_R4`: unset =
// `inproj,head`; `all` adds `outproj`; `0` = off.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpTileR4 {
    enum Bank: String, CaseIterable {
        case inproj, outproj, head

        static func of(bits: Int, inputDim: Int, outputDim: Int) -> Bank? {
            switch (bits, inputDim, outputDim) {
            case (8, 2048, 12_352): return .inproj
            case (8, 4096, 2048): return .outproj
            case (6, 2048, 248_320): return .head
            default: return nil
            }
        }
    }

    static let enabledBanks: Set<Bank> = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_TILE_R4"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        // Off by default: both judged entries of ours that used it were 0.3 to
        // 0.5 % slower per token on the two easy prompts than close relatives
        // without it, and wider SIMD-group ownership has lost on this chip before.
        if raw.isEmpty { return [] }
        if raw == "1" { return [.inproj, .head] }
        if ["0", "false", "no", "off"].contains(raw) { return [] }
        if raw == "all" { return Set(Bank.allCases) }
        return Set(raw.split(separator: ",").compactMap { Bank(rawValue: String($0)) })
    }()

    static let rowsPerSimdgroup = 4

    /// (bank, window rows) when this tile takes the call; one chunk of all rows.
    static func applies(rows: Int, bits: Int, inputDim: Int, outputDim: Int) -> Bank? {
        guard (2 ... 4).contains(rows),
            let bank = Bank.of(bits: bits, inputDim: inputDim, outputDim: outputDim),
            enabledBanks.contains(bank)
        else { return nil }
        return bank
    }

    private static let kernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
        name: "qwen4_alu_affine_qmv_tile_r4",
        inputNames: ["x", "w", "scales", "biases", "tokens"],
        outputNames: ["y"],
        source: aluCopyTileSource,
        header: aluCopyAffineQMVHeader + aluCopyMultiTokenHeader,
        ensureRowContiguous: true)

    /// The same tile with the half-pipe unpack (`qmv_unpack_h`: 6/8-bit values
    /// through half, exact). `DARKBLOOM_QWEN4_TILE_R4_HALF=0` keeps `kernel`.
    private static let halfKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
        name: "qwen4_alu_affine_qmv_tile_r4_half",
        inputNames: ["x", "w", "scales", "biases", "tokens"],
        outputNames: ["y"],
        source: aluCopyTileHalfSource,
        header: aluCopyAffineQMVHeader + aluCopyMultiTokenHeader,
        ensureRowContiguous: true)

    static let halfEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_TILE_R4_HALF"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return !["0", "false", "no", "off"].contains(raw)
    }()
    nonisolated(unsafe) private static var halfVerdicts: [String: Bool] = [:]

    private static func bankKey(bits: Int, groupSize: Int, inputDim: Int, outputDim: Int)
        -> String
    {
        "b\(bits) g\(groupSize) k\(inputDim) n\(outputDim)"
    }

    /// One prepared launch per kind and output shape, with its row count input
    /// already evaluated: the verify window runs this in every GDN layer of
    /// every round, and text keys, the template list and a new scalar were
    /// built on each of those calls. Holds no weights and no activations.
    private struct Kind: Hashable {
        let bits: Int
        let groupSize: Int
        let inputDim: Int
        let outputDim: Int
        let rows: Int
    }
    private struct LaunchKey: Hashable {
        let kind: Kind
        let half: Bool
        let dtype: String
        let outputShape: [Int]
    }
    private struct Prepared {
        let launch: MLXFast.MLXFastKernel.Launch
        let rows: MLXArray
    }
    private static let launchCacheLimit = 64
    nonisolated(unsafe) private static var launches: [LaunchKey: Prepared] = [:]
    /// Kinds that passed the load-time check, and those of them that also
    /// passed the half-unpack check.
    nonisolated(unsafe) private static var passed: Set<Kind> = []
    nonisolated(unsafe) private static var passedHalf: Set<Kind> = []

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [String: Bool] = [:]

    private static func key(bits: Int, groupSize: Int, inputDim: Int, outputDim: Int, rows: Int)
        -> String
    {
        "b\(bits) g\(groupSize) k\(inputDim) n\(outputDim) rows\(rows)"
    }

    static func launch(
        x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int,
        groupSize: Int, rows: Int, outputShape: [Int], half useHalf: Bool? = nil
    ) -> MLXArray? {
        let kind = Kind(
            bits: bits, groupSize: groupSize, inputDim: x.dim(-1), outputDim: weight.dim(0),
            rows: rows)
        let wantHalf =
            useHalf ?? (halfEnabled && lock.withLock({ passedHalf.contains(kind) }))
        guard let kernel = wantHalf ? halfKernel : kernel else { return nil }
        let inputDim = x.dim(-1)
        let outputDim = weight.dim(0)
        let packs = Qwen4ExpAffineQMV.packsPerThread(
            inputDim: inputDim, outputDim: outputDim, bits: bits)
        let valuesPerThread = (bits == 6 ? 4 : 32 / bits) * packs
        guard packs == 2, inputDim % (valuesPerThread * 32) == 0,
            groupSize % valuesPerThread == 0
        else { return nil }
        let key = LaunchKey(
            kind: kind, half: wantHalf, dtype: dtypeName(scales.dtype), outputShape: outputShape)
        if let prepared = lock.withLock({ launches[key] }) {
            return prepared.launch([x, weight, scales, biases, prepared.rows]).first
        }
        let r = rowsPerSimdgroup
        let rowCount = MLXArray(Int32(rows))
        eval(rowCount)
        let prepared = Prepared(
            launch: kernel.prepare(
                template: [
                    ("T", scales.dtype),
                    ("BITS", bits),
                    ("GS", groupSize),
                    ("K_SIZE", inputDim),
                    ("N_SIZE", outputDim),
                    ("PACKS_PER_THREAD", packs),
                    ("ROWS", r),
                    ("TOKENS_PER_TG", rows),
                    ("PARTIAL", 0),
                ],
                grid: (32, 2, (outputDim + 2 * r - 1) / (2 * r)),
                threadGroup: (32, 2, 1),
                outputShapes: [outputShape],
                outputDTypes: [scales.dtype]),
            rows: rowCount)
        lock.withLock {
            if launches.count < launchCacheLimit { launches[key] = prepared }
        }
        return prepared.launch([x, weight, scales, biases, prepared.rows]).first
    }

    /// The only output types this tile meets; others get a name per call.
    private static func dtypeName(_ dtype: DType) -> String {
        switch dtype {
        case .bfloat16: return "bf16"
        case .float16: return "f16"
        case .float32: return "f32"
        default: return "\(dtype)"
        }
    }

    /// The tile's output for a pre-checked kind, else nil (stock route).
    static func apply(
        x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int,
        groupSize: Int
    ) -> MLXArray? {
        let inputDim = x.dim(-1)
        let outputDim = weight.dim(0)
        let rows = x.size / inputDim
        guard applies(rows: rows, bits: bits, inputDim: inputDim, outputDim: outputDim) != nil,
            lock.withLock({ passed.contains(Kind(
                bits: bits, groupSize: groupSize, inputDim: inputDim, outputDim: outputDim,
                rows: rows)) })
        else { return nil }
        return launch(
            x: x, weight: weight, scales: scales, biases: biases, bits: bits,
            groupSize: groupSize, rows: rows, outputShape: Array(x.shape.dropLast()) + [outputDim])
    }

    /// Load-time check of a bank's kinds (rows 2-4) against the one-row
    /// route, bit for bit, on three probes each. Returns (checked, failed).
    static func preCheck(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
    ) -> (checked: Int, failed: Int) {
        guard weight.ndim == 2, scales.ndim == 2 else { return (0, 0) }
        let inputDim = scales.dim(1) * groupSize
        let outputDim = weight.dim(0)
        var checked = 0
        var failed = 0
        for rows in 2 ... 4 {
            guard applies(rows: rows, bits: bits, inputDim: inputDim, outputDim: outputDim) != nil
            else { continue }
            let k = key(
                bits: bits, groupSize: groupSize, inputDim: inputDim, outputDim: outputDim,
                rows: rows)
            if lock.withLock({ verdicts[k] }) != nil { continue }
            checked += 1
            var ok = true
            for (probe, scale) in [(0, Float(0.5)), (1, Float(4)), (2, Float(0.01))] where ok {
                let x =
                    (MLXRandom.normal(
                        [rows, inputDim], key: MLXRandom.key(UInt64(0x414C_5534 + 16 * rows + probe)))
                    * scale).asType(scales.dtype)
                guard
                    let got = launch(
                        x: x, weight: weight, scales: scales, biases: biases, bits: bits,
                        groupSize: groupSize, rows: rows, outputShape: [rows, outputDim])
                else {
                    ok = false
                    break
                }
                var wanted: [MLXArray] = []
                for row in 0 ..< rows {
                    guard
                        let one = Qwen4ExpAffineQMV.tryMatmul(
                            x: x[row ..< row + 1], weight: weight, scales: scales,
                            biases: biases, bits: bits, groupSize: groupSize)
                    else {
                        ok = false
                        break
                    }
                    wanted.append(one.reshaped(1, outputDim))
                }
                guard ok else { break }
                let want = concatenated(wanted, axis: 0)
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(got, want)
                ok =
                    got.shape == want.shape && got.dtype == want.dtype
                    && notEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
                        .asType(.int32).sum().item(Int.self) == 0
            }
            lock.withLock {
                verdicts[k] = ok
                if ok {
                    passed.insert(Kind(
                        bits: bits, groupSize: groupSize, inputDim: inputDim,
                        outputDim: outputDim, rows: rows))
                }
            }
            if !ok { failed += 1 }
            FileHandle.standardError.write(
                Data(
                    "[qwen4-tile-r4] self-check \(ok ? "ok" : "MISMATCH: keeps the stock route") \(k)\n"
                        .utf8))
        }
        if halfEnabled, bits == 6 || bits == 8, applies(
            rows: 4, bits: bits, inputDim: inputDim, outputDim: outputDim) != nil
        {
            checkHalf(
                weight: weight, scales: scales, biases: biases, bits: bits,
                groupSize: groupSize, inputDim: inputDim, outputDim: outputDim)
        }
        return (checked, failed)
    }

    /// Load-time check of the half-pipe kernel against the current kernel,
    /// bit for bit, at 1 to 4 rows (every verify width) on three probes each.
    /// Any mismatch keeps the current kernel for this bank.
    private static func checkHalf(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int,
        inputDim: Int, outputDim: Int
    ) {
        let k = bankKey(bits: bits, groupSize: groupSize, inputDim: inputDim, outputDim: outputDim)
        if lock.withLock({ halfVerdicts[k] }) != nil { return }
        var ok = halfKernel != nil
        for rows in 1 ... 4 where ok {
            for (probe, scale) in [(0, Float(0.5)), (1, Float(4)), (2, Float(0.01))] where ok {
                let x =
                    (MLXRandom.normal(
                        [rows, inputDim],
                        key: MLXRandom.key(UInt64(0x4841_4C46 + 16 * rows + probe)))
                    * scale).asType(scales.dtype)
                guard
                    let a = launch(
                        x: x, weight: weight, scales: scales, biases: biases, bits: bits,
                        groupSize: groupSize, rows: rows, outputShape: [rows, outputDim],
                        half: false),
                    let b = launch(
                        x: x, weight: weight, scales: scales, biases: biases, bits: bits,
                        groupSize: groupSize, rows: rows, outputShape: [rows, outputDim],
                        half: true)
                else {
                    ok = false
                    break
                }
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(a, b)
                ok =
                    a.shape == b.shape && a.dtype == b.dtype
                    && notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                        .asType(.int32).sum().item(Int.self) == 0
            }
        }
        lock.withLock {
            halfVerdicts[k] = ok
            if ok {
                for rows in 1 ... 4 {
                    passedHalf.insert(Kind(
                        bits: bits, groupSize: groupSize, inputDim: inputDim,
                        outputDim: outputDim, rows: rows))
                }
            }
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-tile-r4] half-unpack self-check \(ok ? "ok" : "MISMATCH: keeps the current kernel") \(k)\n"
                    .utf8))
    }
}
