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
        /// (in-projection: 8 kinds, 4096 -> 2048 projection: 6 kinds); a
        /// second pre-check checks nothing; a call then takes the tile with no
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
                let expectedChecked = shape.0 == 2048 ? 8 : 6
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
            #expect(pre.checked == 7 && pre.failed == 0, "\(pre)")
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
    }
}
