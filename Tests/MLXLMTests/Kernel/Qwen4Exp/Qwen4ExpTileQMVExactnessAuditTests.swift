import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {

    /// TESTAUDIT exactness audit (item 7), DFLASH tile QMV (9ede143f /
    /// 925f862c). The lane's suite pins every geometry at g64 on the served
    /// shapes, one g128 short-K shape and one N tail. These add:
    /// - the served 8-bit shapes at group sizes 32, 64 and 128 through the
    ///   table route, tile on against tile off (the kill-switch path), every
    ///   table width, windows and batched rows. The table is keyed on shape
    ///   and bits only, so a checkpoint with another group size takes the
    ///   tile too.
    /// - the load-time pre-check per group size: each group size is its own
    ///   kind, so a g64 pre-check leaves a g128 bank's kinds to the first-use
    ///   check, which then still keeps the route's values.
    /// - N tails at several residues (one 8-, 16-, 24-, 32-, 40- and 56-row
    ///   tail past a 64-row multiple) at 4/6/8 bits, every in-envelope
    ///   geometry, each row against that row alone.
    @Suite(.serialized)
    struct Qwen4ExpTileQMVExactnessAuditTests {
        typealias Support = Qwen4ExpKernelSupport

        static let servedShapes: [(inputs: Int, outputs: Int)] = [(2048, 12_352), (4096, 2048)]

        @Test(arguments: [32, 64, 128])
        func servedShapesKeepTheRoutesBitsAtEveryGroupSize(_ groupSize: Int) throws {
            Qwen4ExpTileQMV.resetForTesting()
            defer { Qwen4ExpTileQMV.resetForTesting() }
            for (index, shape) in Self.servedShapes.enumerated() {
                let seed = UInt64(47_000 + 10 * groupSize + index)
                let packed = Support.packed(
                    [shape.outputs, shape.inputs], bits: 8, groupSize: groupSize, seed: seed)
                let x = Support.input([8, 1, shape.inputs], seed: seed + 1)
                func run(_ input: MLXArray, tile: Bool?) -> MLXArray? {
                    guard
                        let y = Qwen4ExpAffineQMV.tryMatmul(
                            x: input, weight: packed.weight, scales: packed.scales,
                            biases: packed.biases, bits: 8, groupSize: groupSize, environment: [:],
                            tile: tile)
                    else { return nil }
                    eval(y)
                    return y
                }
                // A group size the QMV does not serve has no route to compare.
                guard let probe = run(x[0 ..< 1], tile: nil) else {
                    #expect(run(x[0 ..< 2].reshaped(1, 2, shape.inputs), tile: true) == nil)
                    continue
                }
                _ = probe
                for rows in 2 ... 8 {
                    let window = x[0 ..< rows].reshaped(1, rows, shape.inputs)
                    let tiled = try #require(
                        run(window, tile: true), "g\(groupSize) \(shape) W=\(rows)")
                    let untiled = try #require(run(window, tile: nil))
                    #expect(
                        Support.isEqual(tiled, untiled),
                        "g\(groupSize) \(shape) W=\(rows): tile vs route")
                    let batched = try #require(run(x[0 ..< rows], tile: true))
                    let batchedUntiled = try #require(run(x[0 ..< rows], tile: nil))
                    #expect(
                        Support.isEqual(batched, batchedUntiled),
                        "g\(groupSize) \(shape) B=\(rows): tile vs route")
                    for row in 0 ..< rows {
                        let one = try #require(run(x[row ..< row + 1], tile: nil))
                        #expect(
                            Support.isEqual(
                                tiled[0..., row ..< row + 1].reshaped(1, 1, shape.outputs), one),
                            "g\(groupSize) \(shape) W=\(rows) row \(row)")
                    }
                }
                Memory.clearCache()
            }
        }

        /// A g64 pre-check gives g64 kinds their verdicts and none to a g128
        /// bank of the same shape; that bank's first call is checked (a forced
        /// failure keeps the route's values and sticks); its own pre-check
        /// gives it every kind of the table (13 for the in-projection).
        @Test
        func preCheckVerdictsArePerGroupSize() throws {
            Qwen4ExpTileQMV.resetForTesting()
            defer { Qwen4ExpTileQMV.resetForTesting() }
            let shape = Self.servedShapes[0]
            let g64 = Support.packed(
                [shape.outputs, shape.inputs], bits: 8, groupSize: 64, seed: 48_001)
            let g128 = Support.packed(
                [shape.outputs, shape.inputs], bits: 8, groupSize: 128, seed: 48_002)
            let kinds = Support.tableKindCount(
                inputDim: shape.inputs, outputDim: shape.outputs, bits: 8)
            #expect(kinds == 13)
            let checked64 = Qwen4ExpAffineQMV.preCheckTiles(
                weight: g64.weight, scales: g64.scales, biases: g64.biases, bits: 8, groupSize: 64)
            #expect(checked64.checked == kinds && checked64.failed == 0)
            for rows in 2 ... Qwen4ExpTileQMV.maxRows {
                let geometry = try #require(
                    Qwen4ExpTileQMV.geometry(
                        rows: rows, inputDim: shape.inputs, outputDim: shape.outputs, bits: 8))
                let key128 = Qwen4ExpTileQMV.kind(
                    bits: 8, groupSize: 128, inputDim: shape.inputs, outputDim: shape.outputs,
                    rows: rows, geometry: geometry, dtype: .bfloat16)
                #expect(Qwen4ExpTileQMV.verdict(key128) == nil, "rows=\(rows): no g128 verdict yet")
            }
            let x = Support.input([1, 3, shape.inputs], seed: 48_003)
            guard
                let routed = Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: g128.weight, scales: g128.scales, biases: g128.biases, bits: 8,
                    groupSize: 128, environment: [:], tile: nil)
            else { return }
            eval(routed)
            let geometry = try #require(
                Qwen4ExpTileQMV.geometry(
                    rows: 3, inputDim: shape.inputs, outputDim: shape.outputs, bits: 8))
            let key = Qwen4ExpTileQMV.kind(
                bits: 8, groupSize: 128, inputDim: shape.inputs, outputDim: shape.outputs, rows: 3,
                geometry: geometry, dtype: .bfloat16)
            try Qwen4ExpTileQMV.$failSelfCheckForTesting.withValue(true) {
                let y = try #require(
                    Qwen4ExpAffineQMV.tryMatmul(
                        x: x, weight: g128.weight, scales: g128.scales, biases: g128.biases,
                        bits: 8,
                        groupSize: 128, environment: [:], tile: true))
                #expect(Support.isEqual(y, routed))
            }
            #expect(Qwen4ExpTileQMV.verdict(key) == false, "the g128 kind was checked at first use")
            Qwen4ExpTileQMV.resetForTesting()
            let checked128 = Qwen4ExpAffineQMV.preCheckTiles(
                weight: g128.weight, scales: g128.scales, biases: g128.biases, bits: 8,
                groupSize: 128)
            #expect(checked128.checked == kinds && checked128.failed == 0)
        }

        /// N tails past a 64-row multiple at several residues, every
        /// in-envelope geometry, 1...8 rows: each row == that row alone.
        @Test(arguments: [4, 6, 8])
        func nTailsKeepTheirOneRowBits(_ bits: Int) throws {
            let geometries: [(Int, Int)] = [(1, 1), (1, 4), (2, 2), (2, 3), (2, 7), (4, 2), (4, 4)]
            var mismatches = 0
            var compared = 0
            var declined: [String: Int] = [:]
            for outputs in [1_032, 1_040, 1_048, 1_056, 1_064, 1_080] {
                let seed = UInt64(49_000 + 10 * bits + outputs % 97)
                let packed = Support.packed([outputs, 2048], bits: bits, groupSize: 64, seed: seed)
                let x = Support.input([8, 1, 2048], seed: seed + 1)
                let ones = try (0 ..< 8).map { row in
                    try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: x[row ..< row + 1], weight: packed.weight, scales: packed.scales,
                            biases: packed.biases, bits: bits, groupSize: 64, environment: [:]))
                }
                let packs = Qwen4ExpAffineQMV.packsPerThread(
                    inputDim: 2048, outputDim: outputs, bits: bits)
                for (r, tc) in geometries
                where Qwen4ExpTileQMV.withinEnvelope(
                    bits: bits, packsPerThread: packs, rowsPerSimdgroup: r, rowsPerThreadgroup: tc)
                {
                    for rows in [2, 3, 5, 8] {
                        guard
                            let y = Qwen4ExpTileQMV.apply(
                                x: x[0 ..< rows].reshaped(1, rows, 2048), weight: packed.weight,
                                scales: packed.scales, biases: packed.biases, bits: bits,
                                groupSize: 64,
                                rows: rows, outputShape: [1, rows, outputs], geometry: (r, tc))
                        else {
                            Issue.record("bits=\(bits) N=\(outputs) R=\(r) TC=\(tc): no launch")
                            continue
                        }
                        eval(y)
                        compared += rows
                        for row in 0 ..< rows
                        where !Support.isEqual(
                            y[0..., row ..< row + 1].reshaped(1, 1, outputs), ones[row])
                        {
                            // The runtime-declines gate (`Qwen4ExpKernelSupport`): a row
                            // may differ only at bits `Qwen4ExpTileQMV.geometry` never
                            // selects, and only when the runtime's own self-check
                            // (`checkedApply`) declines the kind on this GPU, which is
                            // asserted here.
                            if Support.tileNeverSelects(
                                bits: bits, inputDim: 2048, outputDim: outputs)
                            {
                                let check = Support.tileSelfCheck(
                                    packed: packed, bits: bits, groupSize: 64, inputDim: 2048,
                                    outputDim: outputs, rows: rows, geometry: (r, tc))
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
                                "bits=\(bits) N=\(outputs) R=\(r) TC=\(tc) rows=\(rows) row \(row)")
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
                "nTailsKeepTheirOneRowBits(\(bits))")
            #expect(mismatches == 0)
            #expect(served.compared > 0 && served.mismatches == 0)
        }
    }
}
