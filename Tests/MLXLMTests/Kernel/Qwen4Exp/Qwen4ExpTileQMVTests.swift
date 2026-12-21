import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {

    /// Tests of `Qwen4ExpTileQMV`, the exact multi-row tile QMV for `qwen4_moe`
    /// verify windows and batched rows. The reference of every row is that
    /// row alone through `Qwen4ExpAffineQMV.tryMatmul` (the shape's N = 1
    /// launch: the one-token kernel, or the K-split kernel for long rows).
    @Suite(.serialized)
    struct Qwen4ExpTileQMVTests {
        typealias Support = Qwen4ExpKernelSupport

        /// (rows per SIMD group, window rows per threadgroup) pairs the tests
        /// run on every shape: full and partial last chunks.
        static let geometries: [(Int, Int)] = [
            (1, 1), (1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (2, 5), (2, 7), (4, 2),
            (4, 3), (4, 4),
        ]

        /// Every row of a 1...8-row call on every tile geometry inside the
        /// unrolled envelope equals that row alone through `tryMatmul`, at 4,
        /// 6 and 8 bits, both group sizes. Shapes: the GDN in-projection and
        /// out-projection (a K-split shape), an N tail (one pack per lane),
        /// and a short K. Geometries outside the envelope get no launch.
        @Test(arguments: [4, 6, 8])
        func tileRowsKeepTheirOneRowBits(_ bits: Int) throws {
            let shapes: [(inputs: Int, outputs: Int, groupSize: Int)] = [
                (2048, 12_352, 64), (4096, 2048, 64), (2048, 1_036, 64), (1024, 264, 128),
            ]
            var mismatches = 0
            var compared = 0
            var declined: [String: Int] = [:]
            for (index, shape) in shapes.enumerated() {
                let seed = UInt64(6_100 + 10 * bits + index)
                let packed = Support.packed(
                    [shape.outputs, shape.inputs], bits: bits, groupSize: shape.groupSize,
                    seed: seed)
                let x = Support.input([8, 1, shape.inputs], seed: seed + 50)
                let ones = try (0 ..< 8).map { row in
                    try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: x[row ..< row + 1], weight: packed.weight, scales: packed.scales,
                            biases: packed.biases, bits: bits, groupSize: shape.groupSize,
                            environment: [:]))
                }
                let packs = Qwen4ExpAffineQMV.packsPerThread(
                    inputDim: shape.inputs, outputDim: shape.outputs, bits: bits)
                for (r, tc) in Self.geometries {
                    guard
                        Qwen4ExpTileQMV.withinEnvelope(
                            bits: bits, packsPerThread: packs, rowsPerSimdgroup: r,
                            rowsPerThreadgroup: tc)
                    else {
                        #expect(
                            Qwen4ExpTileQMV.apply(
                                x: x[0 ..< 2].reshaped(1, 2, shape.inputs), weight: packed.weight,
                                scales: packed.scales, biases: packed.biases, bits: bits,
                                groupSize: shape.groupSize, rows: 2,
                                outputShape: [1, 2, shape.outputs], geometry: (r, tc)) == nil)
                        continue
                    }
                    for rows in 1 ... 8 {
                        let window = x[0 ..< rows].reshaped(1, rows, shape.inputs)
                        let y = try #require(
                            Qwen4ExpTileQMV.apply(
                                x: window, weight: packed.weight, scales: packed.scales,
                                biases: packed.biases, bits: bits, groupSize: shape.groupSize,
                                rows: rows, outputShape: [1, rows, shape.outputs],
                                geometry: (r, tc)),
                            "bits=\(bits) \(shape) R=\(r) TC=\(tc)")
                        eval(y)
                        for row in 0 ..< rows {
                            compared += 1
                            let got = y[0..., row ..< row + 1].reshaped(1, 1, shape.outputs)
                            if !Support.isEqual(got, ones[row]) {
                                // The runtime-declines gate (see `Qwen4ExpKernelSupport`, "The
                                // tile's runtime gate"): a row may differ only at bits
                                // `Qwen4ExpTileQMV.geometry` never selects, and only when the
                                // runtime's own self-check (`checkedApply`) declines the kind on
                                // this GPU, which is asserted here.
                                if Support.tileNeverSelects(
                                    bits: bits, inputDim: shape.inputs, outputDim: shape.outputs)
                                {
                                    let check = Support.tileSelfCheck(
                                        packed: packed, bits: bits, groupSize: shape.groupSize,
                                        inputDim: shape.inputs, outputDim: shape.outputs,
                                        rows: rows, geometry: (r, tc))
                                    #expect(
                                        check.declined,
                                        "\(check.kind) differs; its self-check accepts it"
                                    )
                                    if check.declined {
                                        declined[check.kind, default: 0] += 1
                                        continue
                                    }
                                }
                                mismatches += 1
                                Issue.record(
                                    "bits=\(bits) \(shape) R=\(r) TC=\(tc) rows=\(rows) row \(row): max diff \(Support.maxAbsDifference(got, ones[row]))"
                                )
                            }
                        }
                    }
                }
                Memory.clearCache()
            }
            // The served route at the bits the runtime serves stays exact on this GPU.
            let servedBits = Support.servedBitsToCheck(bits, served: Support.servedTileBits)
            let served = try Support.servedTileRoute(bitsList: servedBits)
            Support.reportNotApplicable(
                declined, compared: compared, served: (served.compared, servedBits),
                "tileRowsKeepTheirOneRowBits(\(bits))")
            #expect(mismatches == 0, "\(mismatches) of \(compared) rows differ")
            #expect(served.compared > 0 && served.mismatches == 0)
        }

        /// The routing: `tile: true` takes the tile for the table's shapes
        /// and widths only (8-bit GDN in-projection and the 4096 -> 2048
        /// projections, 2...8 rows), and every row of those calls, windows
        /// `[1, W, K]` and batched rows `[B, 1, K]`, equals the row alone and
        /// the route without the tile.
        @Test
        func tileRouteKeepsEveryRowsBits() throws {
            #expect(Qwen4ExpTileQMV.applies(modelType: "qwen4_moe", enabled: true))
            #expect(Qwen4ExpTileQMV.applies(modelType: "qwen4_moe_text", enabled: true))
            #expect(!Qwen4ExpTileQMV.applies(modelType: "qwen4_moe", enabled: false))
            #expect(!Qwen4ExpTileQMV.applies(modelType: "qwen4_exp", enabled: true))
            #expect(!Qwen4ExpTileQMV.applies(modelType: "qwen3_5_moe", enabled: true))
            #expect(!Qwen4ExpTileQMV.applies(modelType: nil, enabled: true))
            let key = Qwen4ExpTileQMV.environmentKey
            #expect(key == "DARKBLOOM_QWEN4_QMV_TILE")
            #expect(Qwen4ExpTileQMV.enabled(environment: [:]))
            for off in ["0", "false", "no", "off"] {
                #expect(!Qwen4ExpTileQMV.enabled(environment: [key: off]))
            }
            for rows in 2 ... 8 {
                #expect(
                    Qwen4ExpTileQMV.geometry(rows: rows, inputDim: 2048, outputDim: 12_352, bits: 8)
                        != nil)
                #expect(
                    Qwen4ExpTileQMV.geometry(rows: rows, inputDim: 4096, outputDim: 2048, bits: 8)
                        != nil)
                #expect(
                    Qwen4ExpTileQMV.geometry(rows: rows, inputDim: 2048, outputDim: 12_352, bits: 4)
                        == nil)
                #expect(
                    Qwen4ExpTileQMV.geometry(rows: rows, inputDim: 2048, outputDim: 8192, bits: 8)
                        == nil)
                // The qwen4_moe head (6-bit 248,320 x 2,048): one chunk a call.
                let head = try #require(
                    Qwen4ExpTileQMV.geometry(
                        rows: rows, inputDim: 2048, outputDim: 248_320, bits: 6))
                #expect(rows % head.rowsPerThreadgroup == 0, "head W=\(rows): whole chunks")
                #expect(
                    Qwen4ExpTileQMV.geometry(
                        rows: rows, inputDim: 2048, outputDim: 248_320, bits: 8) == nil)
            }
            #expect(
                Qwen4ExpTileQMV.geometry(rows: 1, inputDim: 2048, outputDim: 12_352, bits: 8) == nil
            )
            for rows in 9 ... 16 {
                #expect(
                    Qwen4ExpTileQMV.geometry(rows: rows, inputDim: 2048, outputDim: 12_352, bits: 8)
                        != nil)
                #expect(
                    Qwen4ExpTileQMV.geometry(rows: rows, inputDim: 4096, outputDim: 2048, bits: 8)
                        != nil)
                #expect(
                    Qwen4ExpTileQMV.geometry(
                        rows: rows, inputDim: 2048, outputDim: 248_320, bits: 6) != nil)
            }
            #expect(
                Qwen4ExpTileQMV.geometry(rows: 17, inputDim: 2048, outputDim: 12_352, bits: 8)
                    == nil
            )

            for (index, shape) in [(2048, 12_352), (4096, 2048)].enumerated() {
                let packed = Support.packed(
                    [shape.1, shape.0], bits: 8, groupSize: 64, seed: UInt64(6_400 + index))
                let x = Support.input([8, 1, shape.0], seed: UInt64(6_450 + index))
                func run(_ input: MLXArray, tile: Bool?) throws -> MLXArray {
                    let y = try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: input, weight: packed.weight, scales: packed.scales,
                            biases: packed.biases, bits: 8, groupSize: 64, environment: [:],
                            tile: tile))
                    eval(y)
                    return y
                }
                let ones = try (0 ..< 8).map { try run(x[$0 ..< $0 + 1], tile: true) }
                for rows in 1 ... 8 {
                    let window = x[0 ..< rows].reshaped(1, rows, shape.0)
                    let tiled = try run(window, tile: true)
                    let untiled = try run(window, tile: nil)
                    #expect(tiled.shape == [1, rows, shape.1])
                    #expect(
                        Support.isEqual(tiled, untiled),
                        "\(shape) W=\(rows): tile differs from route")
                    let batched = try run(x[0 ..< rows], tile: true)
                    #expect(batched.shape == [rows, 1, shape.1])
                    for row in 0 ..< rows {
                        #expect(
                            Support.isEqual(
                                tiled[0..., row ..< row + 1].reshaped(1, 1, shape.1), ones[row]),
                            "\(shape) W=\(rows) row \(row)")
                        #expect(
                            Support.isEqual(batched[row ..< row + 1], ones[row]),
                            "\(shape) B=\(rows) row \(row)")
                    }
                }
                Memory.clearCache()
            }
        }

        /// Every table width (2 ... `maxRows`) on its own table geometry,
        /// launched directly (no self-check in the way): each row keeps its
        /// one-row bits, through several window chunks (9 ... 16 rows) and the
        /// partial last chunks of the prime widths (11 and 13 rows: 3 and 1
        /// rows at `TC = 4`). The GDN in-projection and 4096 -> 2048 banks at
        /// 8 bits, the 6-bit 248,320-row head (random packed bits, no float
        /// copy) and the QSA fold. Widths on different runtime paths never
        /// share a verdict, and no other bits or shape takes the tile.
        @Test
        func tableWidthsKeepTheirOneRowBitsThroughSixteenRows() throws {
            let maxRows = Qwen4ExpTileQMV.maxRows
            let head = 248_320
            let shapes: [(inputs: Int, outputs: Int, bits: Int)] = [
                (2048, 12_352, 8), (4096, 2048, 8), (2048, head, 6),
            ]
            var compared = 0
            for (index, shape) in shapes.enumerated() {
                let seed = UInt64(6_900 + index)
                let bank: (weight: MLXArray, scales: MLXArray, biases: MLXArray)
                if shape.outputs == head {
                    let packedShape = [shape.outputs, shape.inputs * shape.bits / 32]
                    let high = MLXRandom.randInt(
                        0 ..< Int32(1 << 16), packedShape, key: MLXRandom.key(seed))
                    let low = MLXRandom.randInt(
                        0 ..< Int32(1 << 16), packedShape, key: MLXRandom.key(seed + 1))
                    let scales =
                        (abs(
                            MLXRandom.normal(
                                [shape.outputs, shape.inputs / 64], key: MLXRandom.key(seed + 2)))
                        * Float(0.002) + Float(0.002)).asType(.bfloat16)
                    bank = (
                        high.asType(.uint32) * MLXArray(UInt32(1 << 16)) + low.asType(.uint32),
                        scales, (scales.asType(.float32) * Float(-32)).asType(.bfloat16)
                    )
                    eval(bank.weight, bank.scales, bank.biases)
                } else {
                    bank = Support.packed(
                        [shape.outputs, shape.inputs], bits: shape.bits, groupSize: 64,
                        seed: seed)
                }
                let x = Support.input([maxRows, 1, shape.inputs], seed: seed + 50)
                let ones = try (0 ..< maxRows).map { row in
                    try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: x[row ..< row + 1], weight: bank.weight, scales: bank.scales,
                            biases: bank.biases, bits: shape.bits, groupSize: 64,
                            environment: [:]))
                }
                for rows in 2 ... maxRows {
                    let geometry = try #require(
                        Qwen4ExpTileQMV.geometry(
                            rows: rows, inputDim: shape.inputs, outputDim: shape.outputs,
                            bits: shape.bits), "\(shape) rows=\(rows)")
                    let y = try #require(
                        Qwen4ExpTileQMV.apply(
                            x: x[0 ..< rows].reshaped(1, rows, shape.inputs),
                            weight: bank.weight, scales: bank.scales, biases: bank.biases,
                            bits: shape.bits, groupSize: 64, rows: rows,
                            outputShape: [1, rows, shape.outputs], geometry: geometry))
                    eval(y)
                    for row in 0 ..< rows {
                        compared += 1
                        #expect(
                            Support.isEqual(
                                y[0..., row ..< row + 1].reshaped(1, 1, shape.outputs), ones[row]),
                            "\(shape) rows=\(rows) \(geometry) row \(row)")
                    }
                }
                // Widths on different paths of one compiled tile never share
                // a verdict: a lone chunk vs several, a last chunk of 3 vs 1.
                func key(_ rows: Int) throws -> String {
                    let geometry = try #require(
                        Qwen4ExpTileQMV.geometry(
                            rows: rows, inputDim: shape.inputs, outputDim: shape.outputs,
                            bits: shape.bits))
                    return Qwen4ExpTileQMV.kind(
                        bits: shape.bits, groupSize: 64, inputDim: shape.inputs,
                        outputDim: shape.outputs, rows: rows, geometry: geometry,
                        dtype: .bfloat16)
                }
                #expect(try key(11) != key(13), "\(shape)")
                for bits in [4, 5, 7] {
                    #expect(
                        (1 ... maxRows + 1).allSatisfy {
                            Qwen4ExpTileQMV.geometry(
                                rows: $0, inputDim: shape.inputs, outputDim: shape.outputs,
                                bits: bits) == nil
                        }, "\(shape) bits=\(bits)")
                }
                for (inputs, outputs) in [
                    (shape.inputs, shape.outputs + 64), (shape.inputs + 512, shape.outputs),
                ] {
                    #expect(
                        (1 ... maxRows + 1).allSatisfy {
                            Qwen4ExpTileQMV.geometry(
                                rows: $0, inputDim: inputs, outputDim: outputs,
                                bits: shape.bits) == nil
                        }, "\(inputs) x \(outputs)")
                }
                Memory.clearCache()
            }
            // The in-projection runs 3 rows in one chunk and 9 in three.
            let three = try #require(
                Qwen4ExpTileQMV.geometry(rows: 3, inputDim: 2048, outputDim: 12_352, bits: 8))
            let nine = try #require(
                Qwen4ExpTileQMV.geometry(rows: 9, inputDim: 2048, outputDim: 12_352, bits: 8))
            #expect(
                three.rowsPerSimdgroup == nine.rowsPerSimdgroup
                    && three.rowsPerThreadgroup == nine.rowsPerThreadgroup)
            #expect(
                Qwen4ExpTileQMV.kind(
                    bits: 8, groupSize: 64, inputDim: 2048, outputDim: 12_352, rows: 3,
                    geometry: three, dtype: .bfloat16)
                    != Qwen4ExpTileQMV.kind(
                        bits: 8, groupSize: 64, inputDim: 2048, outputDim: 12_352, rows: 9,
                        geometry: nine, dtype: .bfloat16))

            // The QSA fold at every width its table serves.
            let banks = Support.foldTableOutputs.enumerated().map { (p, n) in
                Support.packed([n, 2048], bits: 8, groupSize: 64, seed: UInt64(6_950 + p))
            }
            let projections = banks.map { ($0.weight, $0.scales, $0.biases, 8, 64) }
            let x = Support.input([maxRows, 1, 2048], seed: 6_960)
            let ones = try (0 ..< maxRows).map { row in
                try #require(
                    Qwen4ExpAffineQMV.tryMulti(
                        x: x[row ..< row + 1], projections: projections, environment: [:]))
            }
            for rows in 2 ... maxRows {
                guard
                    let geometry = Qwen4ExpTileQMV.foldGeometry(
                        rows: rows, inputDim: 2048, outputDims: Support.foldTableOutputs,
                        bits: 8, groupSize: 64)
                else {
                    #expect(rows == 2, "only two rows keep the grouped fold")
                    continue
                }
                let ys = try #require(
                    Qwen4ExpTileQMV.applyFold(
                        x: x[0 ..< rows].reshaped(1, rows, 2048), projections: projections,
                        rows: rows, leading: [1, rows], geometry: geometry))
                eval(ys)
                for p in 0 ..< projections.count {
                    for row in 0 ..< rows {
                        compared += 1
                        let one = ones[row][p]
                        #expect(
                            Support.isEqual(ys[p][0..., row ..< row + 1].reshaped(one.shape), one),
                            "fold rows=\(rows) \(geometry) p\(p) row \(row)")
                    }
                }
            }
            #expect(compared > 0)
            Memory.clearCache()
        }

        /// The first-use self-check: a kind that fails it is never used (the
        /// call keeps its route, same values) and the verdict sticks; a kind
        /// that passes it is used from then on.
        @Test
        func selfCheckGatesEachKindAndFallsBack() throws {
            Qwen4ExpTileQMV.resetForTesting()
            defer { Qwen4ExpTileQMV.resetForTesting() }
            let packed = Support.packed([12_352, 2048], bits: 8, groupSize: 64, seed: 6_500)
            let x = Support.input([1, 4, 2048], seed: 6_501)
            func run(tile: Bool?) throws -> MLXArray {
                let y = try #require(
                    Qwen4ExpAffineQMV.tryMatmul(
                        x: x, weight: packed.weight, scales: packed.scales,
                        biases: packed.biases, bits: 8, groupSize: 64, environment: [:],
                        tile: tile))
                eval(y)
                return y
            }
            let geometry = try #require(
                Qwen4ExpTileQMV.geometry(rows: 4, inputDim: 2048, outputDim: 12_352, bits: 8))
            let key = Qwen4ExpTileQMV.kind(
                bits: 8, groupSize: 64, inputDim: 2048, outputDim: 12_352, rows: 4,
                geometry: geometry, dtype: .bfloat16)
            let routed = try run(tile: nil)
            #expect(Qwen4ExpTileQMV.verdict(key) == nil)
            try Qwen4ExpTileQMV.$failSelfCheckForTesting.withValue(true) {
                let tiled = try run(tile: true)
                #expect(Support.isEqual(tiled, routed))
            }
            #expect(Qwen4ExpTileQMV.verdict(key) == false)
            // The failed verdict sticks for the process (no re-check).
            let stuck = try run(tile: true)
            #expect(Support.isEqual(stuck, routed))
            #expect(Qwen4ExpTileQMV.verdict(key) == false)
            Qwen4ExpTileQMV.resetForTesting()
            let checked = try run(tile: true)
            #expect(Support.isEqual(checked, routed))
            #expect(Qwen4ExpTileQMV.verdict(key) == true)
        }

        /// The load-time pre-check: every table width of a bank gets a verdict
        /// (in-projection: 13 kinds, 4096 -> 2048 projection: 11 kinds; one
        /// per runtime path, so widths that predicate a different last chunk
        /// or run several chunks are checked on their own); a second
        /// pre-check checks nothing; a call then takes the tile with no
        /// first-use check, with the row-alone bits.
        @Test
        func preCheckCoversEveryTableWidthBeforeFirstUse() throws {
            Qwen4ExpTileQMV.resetForTesting()
            defer { Qwen4ExpTileQMV.resetForTesting() }
            for (index, shape) in [(2048, 12_352), (4096, 2048)].enumerated() {
                let packed = Support.packed(
                    [shape.1, shape.0], bits: 8, groupSize: 64, seed: UInt64(6_600 + index))
                let first = Qwen4ExpAffineQMV.preCheckTiles(
                    weight: packed.weight, scales: packed.scales, biases: packed.biases, bits: 8,
                    groupSize: 64)
                let expectedChecked = Support.tableKindCount(
                    inputDim: shape.0, outputDim: shape.1, bits: 8)
                #expect(expectedChecked == (shape.0 == 2048 ? 13 : 11), "\(shape)")
                #expect(first.checked == expectedChecked && first.failed == 0, "\(shape): \(first)")
                for rows in 2 ... 16 {
                    let geometry = try #require(
                        Qwen4ExpTileQMV.geometry(
                            rows: rows, inputDim: shape.0, outputDim: shape.1, bits: 8))
                    let key = Qwen4ExpTileQMV.kind(
                        bits: 8, groupSize: 64, inputDim: shape.0, outputDim: shape.1,
                        rows: rows, geometry: geometry, dtype: .bfloat16)
                    #expect(Qwen4ExpTileQMV.verdict(key) == true, "\(shape) rows=\(rows)")
                }
                let again = Qwen4ExpAffineQMV.preCheckTiles(
                    weight: packed.weight, scales: packed.scales, biases: packed.biases, bits: 8,
                    groupSize: 64)
                #expect(again.checked == 0)
                // A 4-bit bank of the same shape has no table entry: nothing to check.
                let fourBit = Support.packed(
                    [shape.1, shape.0], bits: 4, groupSize: 64, seed: UInt64(6_650 + index))
                #expect(
                    Qwen4ExpAffineQMV.preCheckTiles(
                        weight: fourBit.weight, scales: fourBit.scales, biases: fourBit.biases,
                        bits: 4, groupSize: 64
                    ).checked == 0)
                // Pre-checked kinds run without a check (a forced failure is not consulted).
                let x = Support.input([5, 1, shape.0], seed: UInt64(6_660 + index))
                try Qwen4ExpTileQMV.$failSelfCheckForTesting.withValue(true) {
                    let y = try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: x, weight: packed.weight, scales: packed.scales,
                            biases: packed.biases, bits: 8, groupSize: 64, environment: [:],
                            tile: true))
                    eval(y)
                    for row in 0 ..< 5 {
                        let one = try #require(
                            Qwen4ExpAffineQMV.tryMatmul(
                                x: x[row ..< row + 1], weight: packed.weight,
                                scales: packed.scales, biases: packed.biases, bits: 8,
                                groupSize: 64, environment: [:]))
                        #expect(Support.isEqual(y[row ..< row + 1], one), "\(shape) row \(row)")
                    }
                }
                Memory.clearCache()
            }
        }

        /// The QSA projection fold on the multi-projection tile: every row of
        /// every projection, at every tile geometry inside the envelope and 1
        /// ... 8 rows, equals the one-row fold of that row (the plain decode
        /// launch) and that projection's own one-row matmul. 4, 6 and 8 bits;
        /// a two-pack set and a one-pack set whose projections end mid-tile at
        /// four rows per SIMD group.
        @Test(arguments: [4, 6, 8])
        func foldTileRowsKeepTheirOneRowFoldBits(_ bits: Int) throws {
            let sets: [(inputs: Int, outputs: [Int])] = [
                (1024, [264, 512, 128, 640]), (1024, [1036, 132, 260, 68]),
            ]
            var mismatches = 0
            var compared = 0
            var declined: [String: Int] = [:]
            for (index, set) in sets.enumerated() {
                let banks = set.outputs.enumerated().map { (p, n) in
                    Support.packed(
                        [n, set.inputs], bits: bits, groupSize: 64,
                        seed: UInt64(6_700 + 100 * index + 10 * bits + p))
                }
                let projections = banks.map { ($0.weight, $0.scales, $0.biases, bits, 64) }
                let x = Support.input([8, 1, set.inputs], seed: UInt64(6_750 + index + bits))
                let folds = try (0 ..< 8).map { row in
                    try #require(
                        Qwen4ExpAffineQMV.tryMulti(
                            x: x[row ..< row + 1], projections: projections, environment: [:]))
                }
                for row in 0 ..< 8 {
                    for p in 0 ..< 4 {
                        let alone = try #require(
                            Qwen4ExpAffineQMV.tryMatmul(
                                x: x[row ..< row + 1], weight: banks[p].weight,
                                scales: banks[p].scales, biases: banks[p].biases, bits: bits,
                                groupSize: 64, environment: [:]))
                        if !Support.isEqual(folds[row][p], alone) {
                            mismatches += 1
                            Issue.record(
                                "bits=\(bits) set=\(index) row \(row) p\(p): fold != matmul")
                        }
                    }
                }
                let packs = Qwen4ExpAffineQMV.packsPerThread(
                    inputDim: set.inputs, outputDim: set.outputs[0], bits: bits)
                for (r, tc) in Self.geometries {
                    guard
                        Qwen4ExpTileQMV.withinEnvelope(
                            bits: bits, packsPerThread: packs, rowsPerSimdgroup: r,
                            rowsPerThreadgroup: tc)
                    else { continue }
                    for rows in 1 ... 8 {
                        let window = x[0 ..< rows].reshaped(1, rows, set.inputs)
                        let ys = try #require(
                            Qwen4ExpTileQMV.applyFold(
                                x: window, projections: projections, rows: rows,
                                leading: [1, rows], geometry: (r, tc)),
                            "bits=\(bits) set=\(index) R=\(r) TC=\(tc)")
                        eval(ys)
                        for p in 0 ..< 4 {
                            for row in 0 ..< rows {
                                let got = ys[p][0..., row ..< row + 1].reshaped(
                                    folds[row][p].shape)
                                compared += 1
                                if !Support.isEqual(got, folds[row][p]) {
                                    // The runtime-declines gate (`Qwen4ExpKernelSupport`): a
                                    // row may differ only at bits `foldGeometry` never
                                    // selects, and only when the runtime's own fold
                                    // self-check (`checkedApplyFold`) declines the kind on
                                    // this GPU, which is asserted here.
                                    if Support.foldNeverSelects(
                                        bits: bits, inputDim: set.inputs, outputDims: set.outputs)
                                    {
                                        let check = Support.foldSelfCheck(
                                            projections: projections, inputDim: set.inputs,
                                            rows: rows, geometry: (r, tc))
                                        #expect(
                                            check.declined,
                                            "\(check.kind) differs; its self-check accepts it"
                                        )
                                        if check.declined {
                                            declined[check.kind, default: 0] += 1
                                            continue
                                        }
                                    }
                                    mismatches += 1
                                    Issue.record(
                                        "bits=\(bits) set=\(index) R=\(r) TC=\(tc) rows=\(rows) p\(p) row \(row)"
                                    )
                                }
                            }
                        }
                    }
                }
                Memory.clearCache()
            }
            // The served fold route at the bits the runtime serves stays exact here.
            let servedBits = Support.servedBitsToCheck(bits, served: Support.servedFoldBits)
            let served = try Support.servedFoldRoute(bitsList: servedBits)
            Support.reportNotApplicable(
                declined, compared: compared, served: (served.compared, servedBits),
                "foldTileRowsKeepTheirOneRowFoldBits(\(bits))")
            #expect(mismatches == 0)
            #expect(served.compared > 0 && served.mismatches == 0)
        }

        /// The fold's route: `tile: true` takes the tile for the A3B QSA banks
        /// (q 8,192, k 512, v 512, indexer 640; 8-bit g64, K = 2,048) at the
        /// table's row counts only (3 ... 8; 2 rows keep the grouped fold); its
        /// calls (windows `[1, W, K]` and batched rows `[B, 1, K]`) equal the
        /// fold without the tile and each row's one-row fold at every width;
        /// the load-time pre-check gives every table kind a verdict.
        @Test
        func foldTileRouteKeepsTheFoldsBits() throws {
            // The fold's source derives from the single-bank tile's; a source
            // without its tile-index read exactly once gives no kernel (the
            // fold keeps its earlier route) instead of failing at load.
            #expect(Qwen4ExpTileQMV.foldKernelAvailable)
            #expect(qwen4TileFoldSource(qwen4AffineQMVTileSource) != nil)
            #expect(qwen4TileFoldSource("uint n_tile = threadgroup_position_in_grid.z;\n") == nil)
            #expect(qwen4TileFoldSource(qwen4AffineQMVTileSource + qwen4AffineQMVTileSource) == nil)
            let key = Qwen4ExpTileQMV.qsaFoldEnvironmentKey
            #expect(key == "DARKBLOOM_QWEN4_QSA_TILE")
            #expect(Qwen4ExpTileQMV.qsaFoldEnabled(environment: [:]))
            for off in ["0", "false", "no", "off"] {
                #expect(!Qwen4ExpTileQMV.qsaFoldEnabled(environment: [key: off]))
            }
            #expect(Qwen4ExpTileQMV.qsaFoldApplies(modelType: "qwen4_moe", enabled: true))
            #expect(!Qwen4ExpTileQMV.qsaFoldApplies(modelType: "qwen4_moe", enabled: false))
            #expect(!Qwen4ExpTileQMV.qsaFoldApplies(modelType: "qwen4_exp", enabled: true))
            let sizes = [8192, 512, 512, 640]
            // The table's widths take the tile; the others keep the grouped fold.
            for rows in 2 ... 8 {
                let geometry = Qwen4ExpTileQMV.foldGeometry(
                    rows: rows, inputDim: 2048, outputDims: sizes, bits: 8, groupSize: 64)
                #expect(
                    (geometry == nil) == (Qwen4ExpTileQMV.qsaFoldTiles[rows] == nil), "rows \(rows)"
                )
                #expect(
                    (geometry == nil) == (rows == 2), "rows \(rows): 2 rows keep the grouped fold")
                if let g = geometry {
                    #expect(sizes.allSatisfy { $0 % (2 * g.rowsPerSimdgroup) == 0 })
                }
                #expect(
                    Qwen4ExpTileQMV.foldGeometry(
                        rows: rows, inputDim: 2048, outputDims: sizes, bits: 4, groupSize: 64)
                        == nil)
                #expect(
                    Qwen4ExpTileQMV.foldGeometry(
                        rows: rows, inputDim: 2048, outputDims: sizes, bits: 8, groupSize: 128)
                        == nil)
                #expect(
                    Qwen4ExpTileQMV.foldGeometry(
                        rows: rows, inputDim: 2048, outputDims: [8192, 512, 512, 644], bits: 8,
                        groupSize: 64) == nil)
            }
            for rows in [1, 17] {
                #expect(
                    Qwen4ExpTileQMV.foldGeometry(
                        rows: rows, inputDim: 2048, outputDims: sizes, bits: 8, groupSize: 64)
                        == nil)
            }
            for rows in 9 ... 16 {
                #expect(
                    Qwen4ExpTileQMV.foldGeometry(
                        rows: rows, inputDim: 2048, outputDims: sizes, bits: 8, groupSize: 64)
                        != nil)
            }
            let banks = sizes.enumerated().map { (p, n) in
                Support.packed([n, 2048], bits: 8, groupSize: 64, seed: UInt64(6_800 + p))
            }
            let projections = banks.map { ($0.weight, $0.scales, $0.biases, 8, 64) }
            Qwen4ExpTileQMV.resetForTesting()
            defer { Qwen4ExpTileQMV.resetForTesting() }
            let pre = Qwen4ExpAffineQMV.preCheckFoldTiles(projections: projections)
            #expect(Support.foldTablePathCount == 12)
            #expect(pre.checked == Support.foldTablePathCount && pre.failed == 0, "\(pre)")
            let x = Support.input([16, 1, 2048], seed: 6_850)
            func fold(_ input: MLXArray, tile: Bool?) throws -> [MLXArray] {
                let ys = try #require(
                    Qwen4ExpAffineQMV.tryMulti(
                        x: input, projections: projections, environment: [:], tile: tile))
                eval(ys)
                return ys
            }
            let ones = try (0 ..< 16).map { try fold(x[$0 ..< $0 + 1], tile: nil) }
            for rows in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16] {
                let window = x[0 ..< rows].reshaped(1, rows, 2048)
                let tiled = try fold(window, tile: true)
                let grouped = try fold(window, tile: nil)
                let batched = try fold(x[0 ..< rows], tile: true)
                for p in 0 ..< 4 {
                    #expect(Support.isEqual(tiled[p], grouped[p]), "W=\(rows) p\(p): tile != fold")
                    for row in 0 ..< rows {
                        let one = ones[row][p]
                        #expect(
                            Support.isEqual(
                                tiled[p][0..., row ..< row + 1].reshaped(one.shape), one),
                            "W=\(rows) p\(p) row \(row)")
                        #expect(
                            Support.isEqual(batched[p][row ..< row + 1].reshaped(one.shape), one),
                            "B=\(rows) p\(p) row \(row)")
                    }
                }
            }
            Memory.clearCache()
        }

        /// `DARKBLOOM_QWEN4_HEAD_TILE_ROWS6`: on selects the one-chunk `(2, 6)`
        /// geometry for the 6-row head inside the unrolled envelope; off keeps the
        /// parent `(4, 3)` two-chunk table; other shapes and widths are unchanged;
        /// only on-words enable it.
        @Test func headRows6OneChunkGeometry() {
            #expect(Qwen4ExpTileQMV.headTileRows6Key == "DARKBLOOM_QWEN4_HEAD_TILE_ROWS6")
            for raw in ["1", "true", "YES", " on "] {
                #expect(
                    Qwen4ExpTileQMV.headTileRows6Enabled(
                        environment: [Qwen4ExpTileQMV.headTileRows6Key: raw]), "\(raw)")
            }
            for raw in [nil, "", "0", "false", "no", "off", "2", "truex"] as [String?] {
                var env: [String: String] = [:]
                if let raw { env[Qwen4ExpTileQMV.headTileRows6Key] = raw }
                #expect(
                    !Qwen4ExpTileQMV.headTileRows6Enabled(environment: env), "\(raw ?? "unset")")
            }
            let off = Qwen4ExpTileQMV.geometry(
                rows: 6, inputDim: 2048, outputDim: 248_320, bits: 6, rows6OneChunk: false)
            #expect(off?.rowsPerSimdgroup == 4 && off?.rowsPerThreadgroup == 3)
            let on = Qwen4ExpTileQMV.geometry(
                rows: 6, inputDim: 2048, outputDim: 248_320, bits: 6, rows6OneChunk: true)
            #expect(on?.rowsPerSimdgroup == 2 && on?.rowsPerThreadgroup == 6)
            let packs = Qwen4ExpAffineQMV.packsPerThread(
                inputDim: 2048, outputDim: 248_320, bits: 6)
            #expect(
                Qwen4ExpTileQMV.withinEnvelope(
                    bits: 6, packsPerThread: packs, rowsPerSimdgroup: 2, rowsPerThreadgroup: 6))
            if let on {
                #expect(Qwen4ExpTileQMV.widthPath(rows: 6, geometry: on) == "one-chunk last6")
            }
            for rows in [2, 3, 4, 5, 7, 8, 9, 10, 12, 15, 16] {
                let parent = Qwen4ExpTileQMV.geometry(
                    rows: rows, inputDim: 2048, outputDim: 248_320, bits: 6, rows6OneChunk: false)
                let forced = Qwen4ExpTileQMV.geometry(
                    rows: rows, inputDim: 2048, outputDim: 248_320, bits: 6, rows6OneChunk: true)
                #expect(
                    parent?.rowsPerSimdgroup == forced?.rowsPerSimdgroup
                        && parent?.rowsPerThreadgroup == forced?.rowsPerThreadgroup,
                    "rows \(rows)")
            }
            let inproj = Qwen4ExpTileQMV.geometry(
                rows: 6, inputDim: 2048, outputDim: 12_352, bits: 8, rows6OneChunk: true)
            #expect(inproj?.rowsPerSimdgroup == 2 && inproj?.rowsPerThreadgroup == 6)
            let outproj = Qwen4ExpTileQMV.geometry(
                rows: 6, inputDim: 4096, outputDim: 2048, bits: 8, rows6OneChunk: true)
            #expect(outproj?.rowsPerSimdgroup == 2 && outproj?.rowsPerThreadgroup == 3)
        }

        /// `DARKBLOOM_QWEN4_OUT_TILE_ROWS6`: on selects the one-chunk `(2, 6)`
        /// geometry for the 6-row 8-bit 4096 -> 2048 out-projection / QSA
        /// o-projection inside the unrolled envelope; off keeps the parent
        /// `(2, 3)` two-chunk table; other shapes, rows and widths are unchanged;
        /// only on-words enable it.
        @Test func outRows6OneChunkGeometry() {
            #expect(Qwen4ExpTileQMV.outTileRows6Key == "DARKBLOOM_QWEN4_OUT_TILE_ROWS6")
            for raw in ["1", "true", "YES", " on "] {
                #expect(
                    Qwen4ExpTileQMV.outTileRows6Enabled(
                        environment: [Qwen4ExpTileQMV.outTileRows6Key: raw]), "\(raw)")
            }
            for raw in [nil, "", "0", "false", "no", "off", "2", "truex"] as [String?] {
                var env: [String: String] = [:]
                if let raw { env[Qwen4ExpTileQMV.outTileRows6Key] = raw }
                #expect(
                    !Qwen4ExpTileQMV.outTileRows6Enabled(environment: env), "\(raw ?? "unset")")
            }
            let off = Qwen4ExpTileQMV.geometry(
                rows: 6, inputDim: 4096, outputDim: 2048, bits: 8, outRows6OneChunk: false)
            #expect(off?.rowsPerSimdgroup == 2 && off?.rowsPerThreadgroup == 3)
            let on = Qwen4ExpTileQMV.geometry(
                rows: 6, inputDim: 4096, outputDim: 2048, bits: 8, outRows6OneChunk: true)
            #expect(on?.rowsPerSimdgroup == 2 && on?.rowsPerThreadgroup == 6)
            let packs = Qwen4ExpAffineQMV.packsPerThread(
                inputDim: 4096, outputDim: 2048, bits: 8)
            #expect(packs == 2)
            #expect(
                Qwen4ExpTileQMV.withinEnvelope(
                    bits: 8, packsPerThread: packs, rowsPerSimdgroup: 2, rowsPerThreadgroup: 6))
            if let on {
                #expect(Qwen4ExpTileQMV.widthPath(rows: 6, geometry: on) == "one-chunk last6")
                let kind = Qwen4ExpTileQMV.kind(
                    bits: 8, groupSize: 64, inputDim: 4096, outputDim: 2048, rows: 6,
                    geometry: on, dtype: .bfloat16)
                #expect(kind.contains("k4096 n2048 one-chunk last6 r2 tc6"), "\(kind)")
            }
            for rows in [2, 3, 4, 5, 7, 8, 9, 10, 12, 15, 16] {
                let parent = Qwen4ExpTileQMV.geometry(
                    rows: rows, inputDim: 4096, outputDim: 2048, bits: 8, outRows6OneChunk: false)
                let forced = Qwen4ExpTileQMV.geometry(
                    rows: rows, inputDim: 4096, outputDim: 2048, bits: 8, outRows6OneChunk: true)
                #expect(
                    parent?.rowsPerSimdgroup == forced?.rowsPerSimdgroup
                        && parent?.rowsPerThreadgroup == forced?.rowsPerThreadgroup,
                    "rows \(rows)")
            }
            // The switch is scoped to the 8-bit 4096 -> 2048 projection at rows 6.
            for (inputDim, outputDim, bits) in [(2048, 12_352, 8), (4096, 2048, 6)] {
                let forced = Qwen4ExpTileQMV.geometry(
                    rows: 6, inputDim: inputDim, outputDim: outputDim, bits: bits,
                    outRows6OneChunk: true)
                let off = Qwen4ExpTileQMV.geometry(
                    rows: 6, inputDim: inputDim, outputDim: outputDim, bits: bits,
                    outRows6OneChunk: false)
                #expect(
                    forced?.rowsPerSimdgroup == off?.rowsPerSimdgroup
                        && forced?.rowsPerThreadgroup == off?.rowsPerThreadgroup,
                    "\(bits) \(inputDim) -> \(outputDim)")
            }
            let inproj = Qwen4ExpTileQMV.geometry(
                rows: 6, inputDim: 2048, outputDim: 12_352, bits: 8, outRows6OneChunk: true)
            #expect(inproj?.rowsPerSimdgroup == 2 && inproj?.rowsPerThreadgroup == 6)
            let headForced = Qwen4ExpTileQMV.geometry(
                rows: 6, inputDim: 2048, outputDim: 248_320, bits: 6, outRows6OneChunk: true)
            let headOff = Qwen4ExpTileQMV.geometry(
                rows: 6, inputDim: 2048, outputDim: 248_320, bits: 6, outRows6OneChunk: false)
            #expect(
                headForced?.rowsPerSimdgroup == headOff?.rowsPerSimdgroup
                    && headForced?.rowsPerThreadgroup == headOff?.rowsPerThreadgroup)
            #expect(headForced?.rowsPerSimdgroup == 4 && headForced?.rowsPerThreadgroup == 3)
        }

    }
}
