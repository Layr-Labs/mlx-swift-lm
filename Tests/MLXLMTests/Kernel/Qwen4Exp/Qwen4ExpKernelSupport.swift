import Foundation
import MLX
import Metal
import Testing

@testable import MLXLMCommon

/// Shared helpers for the Qwen4Exp kernel tests.
///
/// The reference of each quantized kernel dequantizes the packed weight to
/// float32 and multiplies in float32. The kernels keep a float32
/// accumulator and round the output once to bfloat16 or float16, so the
/// difference is near one rounding step of the output dtype.
enum Qwen4ExpKernelSupport {

    /// A packed affine weight with seeded random values.
    ///
    /// `shape` is `[outputs, inputs]` or `[experts, outputs, inputs]`. The
    /// values are normal with a standard deviation of `1 / sqrt(inputs)`, so
    /// one output of a product with a unit normal input has a standard
    /// deviation near 1.
    static func packed(
        _ shape: [Int], bits: Int, groupSize: Int, dtype: DType = .bfloat16, seed: UInt64
    ) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray) {
        let inputs = shape[shape.count - 1]
        let values =
            (MLXRandom.normal(shape, key: MLXRandom.key(seed))
            * Float(1 / Double(inputs).squareRoot())).asType(dtype)
        let (weight, scales, biases) = MLX.quantized(
            values, groupSize: groupSize, bits: bits, mode: .affine)
        let offsets = biases ?? MLXArray.zeros(like: scales)
        eval(weight, scales, offsets)
        return (weight, scales, offsets)
    }

    /// A packed 4-bit, group-64 expert bank `[experts, outputs, inputs]` with
    /// bfloat16 scales and offsets, without a dense float copy. Eight random
    /// experts repeat over the bank (`experts` is a multiple of 8); the
    /// scales differ for every expert. Each weight is `scale * (q - 8)`.
    static func expertBank(
        experts: Int, outputs: Int, inputs: Int, seed: UInt64
    ) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray) {
        let base = MLXRandom.randInt(
            0 ..< Int32(1 << 30), [8, outputs, inputs / 8], key: MLXRandom.key(seed)
        ).asType(.uint32)
        let weight = tiled(base, repetitions: [experts / 8, 1, 1])
        let scales =
            (abs(MLXRandom.normal([experts, outputs, inputs / 64], key: MLXRandom.key(seed + 1)))
            * Float(0.004) + Float(0.008)).asType(.bfloat16)
        let biases = (scales.asType(.float32) * Float(-8)).asType(.bfloat16)
        eval(weight, scales, biases)
        return (weight, scales, biases)
    }

    /// The exact bits of `value`, widened to float32 (bfloat16 and float16
    /// widen exactly).
    static func bitPatterns(_ value: MLXArray) -> [UInt32] {
        value.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }

    /// FNV-1a 64 of the UTF-8 bytes. The tests pin the Flash-Next kernel
    /// sources with it: MLX compiles a JIT kernel from its source text, so
    /// identical text with identical template values gives the same binary.
    static func fnv1a64(_ text: String) -> UInt64 {
        var hash: UInt64 = 0xCBF2_9CE4_8422_2325
        for byte in text.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x0000_0100_0000_01B3
        }
        return hash
    }

    /// `source` without its threadgroup scratch clear: without the final
    /// `clear`, the `alignas(16)` of its arrays and the whole-threadgroup return
    /// comments. Nil when `source` does not end with `clear`.
    static func withoutScratchClear(_ source: String, clear: String) -> String? {
        guard source.hasSuffix(clear) else { return nil }
        let marker = "// The whole threadgroup returns here, before it uses threadgroup memory."
        return String(source.dropLast(clear.count))
            .replacingOccurrences(of: "alignas(16) threadgroup", with: "threadgroup")
            .split(separator: "\n", omittingEmptySubsequences: false)
            .filter { $0.trimmingCharacters(in: .whitespaces) != marker }
            .joined(separator: "\n")
    }

    /// The packed weight as float32 values, with float32 scales and biases.
    static func dequantizedFloat32(
        _ weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
    ) -> MLXArray {
        dequantized(
            weight, scales: scales.asType(.float32), biases: biases.asType(.float32),
            groupSize: groupSize, bits: bits, mode: .affine)
    }

    /// Seeded unit normal input in `dtype`.
    static func input(_ shape: [Int], dtype: DType = .bfloat16, seed: UInt64) -> MLXArray {
        let x = MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(dtype)
        eval(x)
        return x
    }

    static func maxAbsDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        max(abs(a.asType(.float32) - b.asType(.float32))).item(Float.self)
    }

    /// True when `|actual - expected| <= atol + rtol * |expected|` for each
    /// element.
    static func isClose(
        _ actual: MLXArray, _ expected: MLXArray, atol: Float, rtol: Float
    ) -> Bool {
        let a = actual.asType(.float32)
        let e = expected.asType(.float32)
        return all(abs(a - e) .<= (abs(e) * rtol + atol)).item(Bool.self)
    }

    /// True when `value` is nil. The kernels return nil for inputs outside
    /// their contract.
    static func isNil<T>(_ value: T?) -> Bool {
        value == nil
    }

    static func isEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape && all(a .== b).item(Bool.self)
    }

    // MARK: The tile's runtime gate (kernel-direct tile tests)

    // The tile tests launch `Qwen4ExpTileQMV.apply` / `applyFold` directly,
    // at every bits value, on whatever GPU runs them. The runtime serves a
    // tile kind only when (1) its table selects the call's bits and shape
    // (`Qwen4ExpTileQMV.geometry` / `foldGeometry`) and (2) the kind passes
    // the runtime's per-process self-check on the running GPU (`checkedApply`
    // / `checkedApplyFold`: the kind against the one-row route, bit for bit;
    // a mismatch keeps the earlier route). So a kernel-direct row may differ
    // from its one-row result ONLY at bits the table never selects, and then
    // only when that self-check declines the kind on this GPU, which the
    // test asserts. Such a row is NOT APPLICABLE on this GPU: it is counted
    // and printed with the GPU's name. Every other mismatch fails, and the
    // served route at the table's bits must equal the one-row route on
    // every GPU. No tolerance anywhere.

    /// The Metal device the tests run on (printed by every gated test).
    static var gpuName: String { MTLCreateSystemDefaultDevice()?.name ?? "unknown GPU" }

    /// The shapes the single-bank tile's table is queried at: the
    /// `qwen4_moe` GDN in-projection, the 4,096 -> 2,048 projections and the
    /// target head. The verdicts come from `Qwen4ExpTileQMV.geometry` itself.
    static let tileTableShapes: [(inputDim: Int, outputDim: Int)] = [
        (2048, 12_352), (4096, 2048), (2048, 248_320),
    ]

    /// The A3B QSA banks the fold's table is queried at (8-bit, group 64).
    static let foldTableOutputs = [8192, 512, 512, 640]

    /// The distinct self-check kinds of a single-bank table over 2 ...
    /// `maxRows` rows: the count its load-time pre-check runs.
    static func tableKindCount(inputDim: Int, outputDim: Int, bits: Int, groupSize: Int = 64)
        -> Int
    {
        Set(
            (2 ... Qwen4ExpTileQMV.maxRows).compactMap { rows in
                Qwen4ExpTileQMV.geometry(
                    rows: rows, inputDim: inputDim, outputDim: outputDim, bits: bits
                ).map {
                    Qwen4ExpTileQMV.kind(
                        bits: bits, groupSize: groupSize, inputDim: inputDim,
                        outputDim: outputDim, rows: rows, geometry: $0, dtype: .bfloat16)
                }
            }
        ).count
    }

    /// The distinct runtime paths (`Qwen4ExpTileQMV.widthPath`) of the fold's
    /// table over 2 ... `maxRows` rows.
    static var foldTablePathCount: Int {
        Set(
            (2 ... Qwen4ExpTileQMV.maxRows).compactMap { rows in
                Qwen4ExpTileQMV.foldGeometry(
                    rows: rows, inputDim: 2048, outputDims: foldTableOutputs, bits: 8,
                    groupSize: 64
                ).map {
                    "\(Qwen4ExpTileQMV.widthPath(rows: rows, geometry: $0)) \($0.rowsPerSimdgroup)x\($0.rowsPerThreadgroup)"
                }
            }
        ).count
    }

    /// Whether `Qwen4ExpTileQMV.geometry` selects `bits` at any table shape
    /// and any width.
    static func tileTableSelects(bits: Int) -> Bool {
        tileTableShapes.contains { shape in
            (1 ... Qwen4ExpTileQMV.maxRows + 1).contains { width in
                Qwen4ExpTileQMV.geometry(
                    rows: width, inputDim: shape.inputDim, outputDim: shape.outputDim, bits: bits)
                    != nil
            }
        }
    }

    /// Whether `Qwen4ExpTileQMV.foldGeometry` selects `bits` at any width.
    static func foldTableSelects(bits: Int) -> Bool {
        (1 ... Qwen4ExpTileQMV.maxRows + 1).contains { width in
            Qwen4ExpTileQMV.foldGeometry(
                rows: width, inputDim: 2048, outputDims: foldTableOutputs, bits: bits,
                groupSize: 64) != nil
        }
    }

    /// Gate (a) for a single-bank row: the table selects `bits` at none of
    /// its shapes, and `geometry` is nil at the failing call's own shape for
    /// every width.
    static func tileNeverSelects(bits: Int, inputDim: Int, outputDim: Int) -> Bool {
        !tileTableSelects(bits: bits)
            && (1 ... Qwen4ExpTileQMV.maxRows + 1).allSatisfy { width in
                Qwen4ExpTileQMV.geometry(
                    rows: width, inputDim: inputDim, outputDim: outputDim, bits: bits) == nil
            }
    }

    /// Gate (a) for a fold row: the fold's table selects `bits` at no width,
    /// and `foldGeometry` is nil at the failing call's own banks for every
    /// width.
    static func foldNeverSelects(bits: Int, inputDim: Int, outputDims: [Int]) -> Bool {
        !foldTableSelects(bits: bits)
            && (1 ... Qwen4ExpTileQMV.maxRows + 1).allSatisfy { width in
                Qwen4ExpTileQMV.foldGeometry(
                    rows: width, inputDim: inputDim, outputDims: outputDims, bits: bits,
                    groupSize: 64) == nil
            }
    }

    /// The bits the runtime's single-bank table serves (6 and 8 today), read
    /// from `geometry`.
    static var servedTileBits: [Int] { (1 ... 8).filter { tileTableSelects(bits: $0) } }

    /// The bits the fold's table serves (8 today), read from `foldGeometry`.
    static var servedFoldBits: [Int] { (1 ... 8).filter { foldTableSelects(bits: $0) } }

    /// The served bits a test case checks: its own when the table serves
    /// them, else every served bits value, so no case is vacuous.
    static func servedBitsToCheck(_ bits: Int, served: [Int]) -> [Int] {
        served.contains(bits) ? [bits] : served
    }

    /// The runtime's own self-check of a single-bank tile kind on this GPU
    /// (`Qwen4ExpTileQMV.checkedApply` against the one-row route).
    static func tileSelfCheck(
        packed: (weight: MLXArray, scales: MLXArray, biases: MLXArray), bits: Int,
        groupSize: Int, inputDim: Int, outputDim: Int, rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)
    ) -> (declined: Bool, kind: String) {
        let kind = Qwen4ExpTileQMV.kind(
            bits: bits, groupSize: groupSize, inputDim: inputDim, outputDim: outputDim,
            rows: rows, geometry: geometry, dtype: packed.scales.dtype)
        let routed = Qwen4ExpTileQMV.checkedApply(
            x: input([rows, inputDim], seed: 61_000 + UInt64(rows)), weight: packed.weight,
            scales: packed.scales, biases: packed.biases, bits: bits, groupSize: groupSize,
            rows: rows, outputShape: [rows, outputDim], geometry: geometry,
            reference: { row in
                Qwen4ExpAffineQMV.tryMatmul(
                    x: row, weight: packed.weight, scales: packed.scales, biases: packed.biases,
                    bits: bits, groupSize: groupSize, environment: [:])
            })
        return (routed == nil && Qwen4ExpTileQMV.verdict(kind) == false, kind)
    }

    /// The runtime's own self-check of a fold kind on this GPU
    /// (`Qwen4ExpTileQMV.checkedApplyFold` against the one-row fold).
    static func foldSelfCheck(
        projections: [Qwen4ExpTileProjection], inputDim: Int, rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)
    ) -> (declined: Bool, kind: String) {
        let kind = Qwen4ExpTileQMV.foldKind(
            projections: projections, rows: rows, geometry: geometry)
        let routed = Qwen4ExpTileQMV.checkedApplyFold(
            x: input([rows, inputDim], seed: 62_000 + UInt64(rows)), projections: projections,
            rows: rows, leading: [rows], geometry: geometry,
            reference: { row in
                Qwen4ExpAffineQMV.tryMulti(x: row, projections: projections, environment: [:])
            })
        return (routed == nil && Qwen4ExpTileQMV.verdict(kind) == false, kind)
    }

    /// The SERVED single-bank route on this GPU: for each of `bitsList`, at
    /// every table shape whose `geometry` selects those bits, each row of a
    /// 2 ... `maxRows`-row call through `tryMatmul(tile: true)` (the tile
    /// where its self-check passed, else the earlier route) equals that row
    /// alone. Returns (rows compared, rows that differ; each recorded).
    static func servedTileRoute(bitsList: [Int], groupSize: Int = 64) throws -> (
        compared: Int, mismatches: Int
    ) {
        let maxRows = Qwen4ExpTileQMV.maxRows
        var compared = 0
        var mismatches = 0
        for bits in bitsList {
            for (index, shape) in tileTableShapes.enumerated()
            where (2 ... maxRows).contains(where: { width in
                Qwen4ExpTileQMV.geometry(
                    rows: width, inputDim: shape.inputDim, outputDim: shape.outputDim, bits: bits)
                    != nil
            }) {
                let seed = UInt64(63_000 + 10 * bits + index)
                let packed = Self.packed(
                    [shape.outputDim, shape.inputDim], bits: bits, groupSize: groupSize, seed: seed)
                let x = input([maxRows, 1, shape.inputDim], seed: seed + 50)
                let ones = try (0 ..< maxRows).map { row in
                    try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: x[row ..< row + 1], weight: packed.weight, scales: packed.scales,
                            biases: packed.biases, bits: bits, groupSize: groupSize,
                            environment: [:]))
                }
                for rows in 2 ... maxRows {
                    let y = try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: x[0 ..< rows].reshaped(1, rows, shape.inputDim),
                            weight: packed.weight, scales: packed.scales, biases: packed.biases,
                            bits: bits, groupSize: groupSize, environment: [:], tile: true))
                    eval(y)
                    for row in 0 ..< rows {
                        compared += 1
                        let got = y[0..., row ..< row + 1].reshaped(1, 1, shape.outputDim)
                        if !isEqual(got, ones[row]) {
                            mismatches += 1
                            Issue.record(
                                "served route bits=\(bits) \(shape) rows=\(rows) row \(row)")
                        }
                    }
                }
                Memory.clearCache()
            }
        }
        return (compared, mismatches)
    }

    /// The SERVED fold route on this GPU: for each of `bitsList` that
    /// `foldGeometry` selects, each row of a 2 ... `maxRows`-row call through
    /// `tryMulti(tile: true)` over the A3B QSA banks equals that row's
    /// one-row fold. Returns (rows compared, rows that differ; each recorded).
    static func servedFoldRoute(bitsList: [Int]) throws -> (compared: Int, mismatches: Int) {
        let maxRows = Qwen4ExpTileQMV.maxRows
        var compared = 0
        var mismatches = 0
        for bits in bitsList where foldTableSelects(bits: bits) {
            let banks = foldTableOutputs.enumerated().map { (p, n) in
                Self.packed(
                    [n, 2048], bits: bits, groupSize: 64, seed: UInt64(64_000 + 10 * bits + p))
            }
            let projections = banks.map { ($0.weight, $0.scales, $0.biases, bits, 64) }
            let x = input([maxRows, 1, 2048], seed: UInt64(64_500 + bits))
            let ones = try (0 ..< maxRows).map { row in
                try #require(
                    Qwen4ExpAffineQMV.tryMulti(
                        x: x[row ..< row + 1], projections: projections, environment: [:]))
            }
            for rows in 2 ... maxRows {
                let ys = try #require(
                    Qwen4ExpAffineQMV.tryMulti(
                        x: x[0 ..< rows].reshaped(1, rows, 2048), projections: projections,
                        environment: [:], tile: true))
                eval(ys)
                for p in 0 ..< foldTableOutputs.count {
                    for row in 0 ..< rows {
                        compared += 1
                        let one = ones[row][p]
                        if !isEqual(ys[p][0..., row ..< row + 1].reshaped(one.shape), one) {
                            mismatches += 1
                            Issue.record("served fold bits=\(bits) rows=\(rows) p\(p) row \(row)")
                        }
                    }
                }
            }
            Memory.clearCache()
        }
        return (compared, mismatches)
    }

    /// Prints, for every job, the GPU and the rows that were NOT APPLICABLE
    /// on it (kinds the runtime declines here), per kind and in total.
    static func reportNotApplicable(
        _ declined: [String: Int], compared: Int, served: (compared: Int, bits: [Int]),
        _ label: String
    ) {
        let gpu = gpuName
        for (kind, count) in declined.sorted(by: { $0.key < $1.key }) {
            print(
                "[qwen4-tile-test] NOT APPLICABLE on \(gpu): runtime declines \(kind)"
                    + " (\(count) rows)")
        }
        let total = declined.values.reduce(0, +)
        print(
            "[qwen4-tile-test] \(label) on \(gpu): \(compared) rows compared,"
                + " \(total) NOT APPLICABLE (\(declined.count) kinds the runtime declines here);"
                + " served route \(served.compared) rows compared at bits \(served.bits)")
    }

    /// Sets the process environment variables in `values` for the time of
    /// `body`, then restores the old values. `Qwen4ExpEnvironment` keeps a
    /// snapshot, so the snapshot is read again before and after `body`.
    ///
    /// CI runs the tests with `--no-parallel`. The suites that call this
    /// function are also `.serialized`.
    static func withEnvironment<T>(
        _ values: [String: String?], _ body: () throws -> T
    ) rethrows -> T {
        var previous: [String: String?] = [:]
        for (name, value) in values {
            previous.updateValue(ProcessInfo.processInfo.environment[name], forKey: name)
            if let value {
                setenv(name, value, 1)
            } else {
                unsetenv(name)
            }
        }
        Qwen4ExpEnvironment.refresh()
        defer {
            for (name, value) in previous {
                if let value {
                    setenv(name, value, 1)
                } else {
                    unsetenv(name)
                }
            }
            Qwen4ExpEnvironment.refresh()
        }
        return try body()
    }
}
