import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {

    /// `DARKBLOOM_QWEN4_MULTIROW_MOE_FRONT_BAND`: on-words and band choices;
    /// the band placement is a bijection on the routed threadgroups that is
    /// the parent slot-major order at a full band; the source transform swaps
    /// only the routed tile indices; and the banded rows-adjacent front keeps
    /// the parent's bits bit for bit on synthetic A3B banks (multirow decode,
    /// cohort verify and one-request verify windows, folded and selected
    /// routing, split and unsplit fronts, several bands).
    @Suite(.serialized)
    struct Qwen4ExpMoEFrontBandTests {
        typealias Support = Qwen4ExpKernelSupport

        static func sameBits(_ a: MLXArray, _ b: MLXArray) -> Bool {
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            if a.dtype == .bfloat16 {
                return all(a.view(dtype: .uint16) .== b.view(dtype: .uint16)).item(Bool.self)
            }
            return all(a .== b).item(Bool.self)
        }

        @Test func parserReadsOnWordsAndBandChoices() {
            let key = Qwen4ExpAffineQMV.multirowFrontBandKey
            #expect(key == "DARKBLOOM_QWEN4_MULTIROW_MOE_FRONT_BAND")
            #expect(Qwen4ExpAffineQMV.multirowFrontBandChoices == [2, 4, 8, 16, 32, 64])
            for raw in ["1", "true", "YES", " on "] {
                #expect(
                    Qwen4ExpAffineQMV.multirowFrontBandEnabled(environment: [key: raw]) == 4,
                    "\(raw)")
            }
            for band in [2, 4, 8, 16, 32, 64] {
                #expect(
                    Qwen4ExpAffineQMV.multirowFrontBandEnabled(
                        environment: [key: "\(band)"]) == band)
                #expect(
                    Qwen4ExpAffineQMV.multirowFrontBandEnabled(
                        environment: [key: " \(band) "]) == band)
            }
            for raw in [
                nil, "", "0", "false", "no", "off", "1x", "3", "128", "256", "64x", "on1",
                "+4", "04", "004", "4.0", "0x4", " 04 ",
            ] as [String?]
            {
                var env: [String: String] = [:]
                if let raw { env[key] = raw }
                #expect(
                    Qwen4ExpAffineQMV.multirowFrontBandEnabled(environment: env) == 0,
                    "\(raw ?? "unset")")
            }
        }

        @Test func placementIsBijectionAndParentOrderAtFullBand() {
            for topK in [1, 4, 8] {
                for rTiles in [64, 128] {
                    for band in Qwen4ExpAffineQMV.multirowFrontBandChoices
                    where band <= rTiles
                    {
                        var seen = Set<Int>()
                        for t in 0 ..< (topK * rTiles) {
                            let placed = Qwen4ExpAffineQMV.multirowFrontBandPlacement(
                                t: t, topK: topK, rTiles: rTiles, band: band)
                            #expect(placed.slot >= 0 && placed.slot < topK)
                            #expect(placed.tile >= 0 && placed.tile < rTiles)
                            #expect(seen.insert(placed.slot * rTiles + placed.tile).inserted)
                        }
                        #expect(seen.count == topK * rTiles)
                    }
                    let last = topK * rTiles - 1
                    let full = Qwen4ExpAffineQMV.multirowFrontBandPlacement(
                        t: last, topK: topK, rTiles: rTiles, band: rTiles)
                    #expect(full.slot == last / rTiles && full.tile == last % rTiles)
                }
            }
        }

        @Test func sourceTransformPlacesOnlyTheRoutedIndices() throws {
            let rows = try #require(
                Qwen4ExpAffineQMV.bandedFrontKernelSource(routerLogits: false, band: 4))
            #expect(rows.contains("const int in_band = t % (4 * TOPK);"))
            #expect(rows.contains("const int k = in_band / 4;"))
            #expect(rows.contains("const int r_tile = t / (4 * TOPK) * 4 + in_band % 4;"))
            #expect(rows.contains("const int out_row = r_tile * BN + (SPLIT ? 0 : int(sg) * 4);"))
            #expect(rows.contains("const int slot = int(b_idx) * TOPK + k;"))
            #expect(rows.contains("const int pair_row = r_tile * 4 + int(sg) * 2;"))
            #expect(rows.contains("const uint expert = idx[slot];"))
            #expect(!rows.contains("const int k = t / R_TILES;"))
            #expect(!rows.contains("(t % R_TILES)"))
            // Rows-adjacent grid, as the parent kernels wrap the template:
            // tile on z, row on y.
            #expect(rows.contains("uint n_tile = threadgroup_position_in_grid.z;"))
            #expect(rows.contains("uint b_idx = threadgroup_position_in_grid.y;"))
            #expect(!rows.contains("uint n_tile = threadgroup_position_in_grid.y;"))
            #expect(!rows.contains("uint b_idx = threadgroup_position_in_grid.z;"))
            #expect(rows.components(separatedBy: "threadgroup_position_in_grid").count == 3)
            let routed = try #require(
                Qwen4ExpAffineQMV.bandedFrontKernelSource(routerLogits: true, band: 8))
            #expect(routed.contains("const int in_band = t % (8 * TOPK);"))
            #expect(routed.contains("const int r_tile = t / (8 * TOPK) * 8 + in_band % 8;"))
            #expect(routed.contains("route_ids[k]"))
            #expect(routed.contains("ids_out"))
            #expect(routed.contains("scores_out"))
            #expect(!routed.contains("const int k = t / R_TILES;"))
            #expect(routed.contains("uint n_tile = threadgroup_position_in_grid.z;"))
            #expect(routed.contains("uint b_idx = threadgroup_position_in_grid.y;"))
            #expect(!routed.contains("uint n_tile = threadgroup_position_in_grid.y;"))
            #expect(!routed.contains("uint b_idx = threadgroup_position_in_grid.z;"))
            #expect(Qwen4ExpAffineQMV.bandedFrontKernelSource(routerLogits: false, band: 0) == nil)
            #expect(Qwen4ExpAffineQMV.bandedFrontKernelSource(routerLogits: true, band: -4) == nil)
            #expect(Qwen4ExpAffineQMV.bandedFrontSource("no routed block", band: 4) == nil)
        }

        @Test func bandedFrontKeepsParentBits() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let gateBank = Support.packed([512, 2048], bits: 8, groupSize: 128, seed: 7_101)
            let upBank = Support.packed([512, 2048], bits: 8, groupSize: 128, seed: 7_102)
            let logitBank = Support.packed([1, 2048], bits: 8, groupSize: 64, seed: 7_103)
            let routedBank = Support.expertBank(
                experts: 256, outputs: 1024, inputs: 2048, seed: 7_104)
            let gate = (
                weight: gateBank.weight, scales: gateBank.scales, biases: gateBank.biases,
                bits: 8, groupSize: 128
            )
            let up = (
                weight: upBank.weight, scales: upBank.scales, biases: upBank.biases,
                bits: 8, groupSize: 128
            )
            let gateLogit = (
                weight: logitBank.weight, scales: logitBank.scales, biases: logitBank.biases,
                bits: 8, groupSize: 64
            )
            let routedGateUp = (
                weight: routedBank.weight, scales: routedBank.scales, biases: routedBank.biases,
                bits: 4, groupSize: 64
            )

            func run(
                _ x: MLXArray, _ logits: MLXArray, _ indices: MLXArray, folded: Bool
            ) throws -> [MLXArray] {
                if folded {
                    let out = try #require(
                        Qwen4ExpAffineQMV.tryMoEFrontRouted(
                            x: x, gate: gate, up: up, gateLogit: gateLogit,
                            routedGateUp: routedGateUp, routerLogits: logits, rowsAdjacent: true,
                            environment: [:]))
                    return [out.swiglu, out.gateLogit, out.routed, out.ids, out.scores]
                }
                let out = try #require(
                    Qwen4ExpAffineQMV.tryMoEFront(
                        x: x, gate: gate, up: up, gateLogit: gateLogit,
                        routedGateUp: routedGateUp, indices: indices, topK: 8,
                        rowsAdjacent: true, environment: [:]))
                return [out.swiglu, out.gateLogit, out.routed]
            }

            func withSettings<T>(
                split: Bool, band: Int, _ body: () throws -> T
            ) rethrows -> T {
                try Qwen4ExpAffineQMV.$frontSplitOverride.withValue(split) {
                    try Qwen4ExpAffineQMV.$frontPairedOverride.withValue(false) {
                        try Qwen4ExpAffineQMV.$frontEarlyRanksOverride.withValue(true) {
                            try Qwen4ExpAffineQMV.$multirowFrontBandOverride.withValue(band) {
                                try body()
                            }
                        }
                    }
                }
            }

            // Multirow decode [3, 1], cohort verify [3, 2], a one-request verify
            // window [1, 2], and a wider multirow window [2, 4]. Every row shares
            // expert 42 at a different slot, so a band brings its writes together.
            let shapes: [(rows: Int, columns: Int)] = [(3, 1), (3, 2), (1, 2), (2, 4)]
            var compared = 0
            for (index, shape) in shapes.enumerated() {
                let rows = shape.rows * shape.columns
                let x = Support.input(
                    [shape.rows, shape.columns, 2048], seed: UInt64(7_200 + index))
                let logits = MLXRandom.normal(
                    [rows, 256], key: MLXRandom.key(UInt64(7_300 + index))
                ).asType(.bfloat16)
                eval(logits)
                var ids = [UInt32]()
                for row in 0 ..< rows {
                    for slot in 0 ..< 8 {
                        let expert =
                            slot == row % 8 ? UInt32(42) : UInt32((row * 7 + slot * 29 + 3) % 200 + 56)
                        ids.append(expert)
                    }
                }
                let indices = MLXArray(ids, [rows, 8])
                eval(indices)
                for split in [true, false] {
                    for folded in [true, false] {
                        let parent = try withSettings(split: split, band: 0) {
                            try run(x, logits, indices, folded: folded)
                        }
                        eval(parent)
                        for band in [2, 4, 8] {
                            let banded = try withSettings(split: split, band: band) {
                                try run(x, logits, indices, folded: folded)
                            }
                            eval(banded)
                            #expect(parent.count == banded.count)
                            for (a, b) in zip(parent, banded) {
                                #expect(
                                    Self.sameBits(a, b),
                                    "shape \(shape) split \(split) folded \(folded) band \(band)")
                            }
                            compared += 1
                        }
                        // A band that does not divide the routed tile count, and a
                        // full band, keep the parent kernel and its bits.
                        for fallback in [3, 64, 128] {
                            let kept = try withSettings(split: split, band: fallback) {
                                try run(x, logits, indices, folded: folded)
                            }
                            eval(kept)
                            for (a, b) in zip(parent, kept) {
                                #expect(
                                    Self.sameBits(a, b),
                                    "fallback \(fallback) shape \(shape) split \(split)")
                            }
                        }
                    }
                }
            }
            #expect(compared == shapes.count * 2 * 2 * 3)
            Memory.clearCache()
        }
    }
}
