// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
import os

@testable import MLXLLM

/// Real GPU parity, `0-ULP` lossless codec, 8-SG paged attention, `w21RingBias`
/// boundary/fallback, tenant isolation, and non-vacuous cache eviction tests at
/// Inkling 2 Mini production shapes (`hidden = 2304`, `intermediate = 1152`,
/// `heads = 24`, `kvHeads = 8`, `headDim = 128`, `B = 1` & `B = 2`).
extension KernelTests {
    @Suite(.serialized)
    struct Inkling2DecodeCodecsAndPaged8Tests {
        static func bitsEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            switch a.dtype {
            case .bfloat16, .float16:
                return arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16)).item(Bool.self)
            case .float32:
                return arrayEqual(a.view(dtype: .uint32), b.view(dtype: .uint32)).item(Bool.self)
            default:
                return arrayEqual(a, b).item(Bool.self)
            }
        }

        static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
            abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
        }

        static func isAllFinite(_ a: MLXArray) -> Bool {
            let f = a.asType(.float32)
            return !isNaN(f).any().item(Bool.self) && !isInf(f).any().item(Bool.self)
        }

        /// Minimal `CBv2SequenceKV` stub for verifying tenant-scoped routing hint isolation
        /// across distinct sequences, prefix-checkpoint rollbacks, and sequence release.
        final class StubSequenceKV: CBv2SequenceKV {
            var absoluteOffset: Int
            var retainedCount: Int { absoluteOffset }
            var byteCount: Int { 0 }
            var supportsSpeculativeWrites: Bool { false }

            init(offset: Int) { self.absoluteOffset = offset }

            func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
                (keys, values)
            }

            func snapshot() -> (keys: MLXArray, values: MLXArray, offset: Int) {
                (MLXArray.zeros([1, 1, 1, 1]), MLXArray.zeros([1, 1, 1, 1]), absoluteOffset)
            }

            func rollback(_ n: Int) {
                absoluteOffset = max(0, absoluteOffset - n)
            }
        }

        /// Minimal `CBv2AttendingLayerCache` stub for testing `StepContext.expertSlotScope`
        /// single-row (`b == 1`) scoping vs multi-row (`b > 1`) suppression.
        final class StubAttendingLayerCache: CBv2AttendingLayerCache {
            let layerIndex: Int
            let kind: CBv2LayerKind
            private(set) var rows: [CBv2SequenceKV]
            var positionOffsets: MLXArray {
                MLXArray(rows.map { Int32($0.absoluteOffset) })
            }

            init(layerIndex: Int, kind: CBv2LayerKind, rows: [CBv2SequenceKV]) {
                self.layerIndex = layerIndex
                self.kind = kind
                self.rows = rows
            }

            func setRows(_ rows: [CBv2SequenceKV]) { self.rows = rows }

            func updateAndAttend(
                queries: MLXArray, keys: MLXArray, values: MLXArray,
                scale: Float, sinks: MLXArray?
            ) -> MLXArray { queries }

            func attendBorrowing(
                source: CBv2AttendingLayerCache,
                queries: MLXArray, scale: Float, sinks: MLXArray?
            ) -> MLXArray { queries }
        }

        /// Builds a compact `Inkling2Model` with production hidden/head geometry
        /// (`hidden = 2304`, `intermediate = 1152`, `heads = 24`, `kvHeads = 8`,
        /// `headDim = 128`) and configurable expert count / layer count.
        static func makeProductionGeometryModel(
            hiddenLayers: Int = 4,
            coreStart: Int = 1,
            coreEnd: Int = 3,
            passes: Int = 2,
            experts: Int = 16,
            topK: Int = 8,
            seed: UInt64 = 101
        ) throws -> Inkling2Model {
            let dict: [String: Any] = [
                "model_type": "inkling2_loop",
                "eos_token_id": 3,
                "text_config": [
                    "model_type": "inkling2_loop_text",
                    "hidden_size": 2304,
                    "num_hidden_layers": hiddenLayers,
                    "vocab_size": 128,
                    "unpadded_vocab_size": 128,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "d_rel": 16,
                    "rel_extent": 1024,
                    "log_scaling_n_floor": 128,
                    "log_scaling_alpha": 0.5,
                    "rms_norm_eps": 1e-6,
                    "qk_l2_clip_threshold": 4.0,
                    "rel_l2_clip_threshold": 2.0,
                    "local_layer_ids": Array(0 ..< max(1, hiddenLayers - 1)),
                    "sconv_kernel_size": 4,
                    "final_logit_softcapping": 30.0,
                    "sliding_window_size": 1024,
                    "n_layers_per_attn_res_block": 1,
                    "n_routed_experts": experts,
                    "num_experts_per_tok": topK,
                    "n_shared_experts": 0,
                    "intermediate_size": 1152,
                    "mlp_gate_softcap": 4.0,
                    "mlp_up_softcap": 25.0,
                    "route_scale": 8.0,
                    "loop_config": [
                        "core_start": coreStart,
                        "core_end": coreEnd,
                        "num_passes": passes,
                        "gate_rank": 64,
                        "is_varloop": false,
                    ],
                ] as [String: Any],
            ]
            let config = try SyntheticModel.configuration(Inkling2Configuration.self, dict)
            let model = Inkling2Model(config)
            SyntheticModel.randomize(model, seed: seed)
            model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map {
                        (
                            $0.0,
                            $0.1.dtype == .float32 && !Inkling2Checkpoint.keepsFP32($0.0)
                                ? $0.1.asType(.bfloat16) : $0.1
                        )
                    }))
            return model
        }

        // MARK: - 1. BF16 12-bit Window Codec (`Inkling2BytesProjection`)

        /// `DARKBLOOM_INKLING2_PACKED_TILES_ONLY`: the attention's two banks at production shapes
        /// keep their tiles alone, every step of 1 to 8 rows gives the raw kernel's bits, what needs
        /// the row order declines, no matrix is coded a second time, and half the bytes are gone.
        @Test func tilesOnlyKeepsBitsAndDropsTheRowOrder() throws {
            let k = 2304
            let sizes = [3072, 384, 24, 3072, 1024, 1024]
            let parts = sizes.enumerated().map {
                (MLXRandom.normal([$0.element, k], key: MLXRandom.key(UInt64(900 + $0.offset)))
                    * 0.04)
                    .asType(.bfloat16)
            }
            var out = MLXRandom.normal([2304, 3072], key: MLXRandom.key(910)) * 0.04
            out[7, 11] = MLXArray(Float(1e-25))
            out[2000, 3000] = MLXArray(Float(1e+20))
            let output = out.asType(.bfloat16)
            eval(parts + [output])
            defer { Inkling2BytesProjection.invalidate(weights: parts + [output]) }
            let segments = parts.map { Inkling2Kernels.Segment(input: 0, weight: $0) }
            func with<T>(_ tilesOnly: Bool, _ body: () throws -> T) rethrows -> T {
                try Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    try Inkling2BytesProjection.$tilesOnlyOverride.withValue(
                        tilesOnly, operation: body)
                }
            }
            func bytes(_ tilesOnly: Bool) throws -> Int {
                Inkling2BytesProjection.invalidate(weights: parts + [output])
                return try with(tilesOnly) {
                    let before = Inkling2BytesProjection.residentBytes()
                    let inputs = try #require(
                        Inkling2BytesProjection.codedBank(parts, preSizes: sizes))
                    let one = try #require(
                        Inkling2BytesProjection.codedBank([output], preSizes: [2304]))
                    #expect(inputs.packedPreTile != nil && one.packedPreTile != nil)
                    #expect((inputs.packed == nil) == tilesOnly && (one.packed == nil) == tilesOnly)
                    #expect(Inkling2BytesProjection.hasTilesOnly(parts) == tilesOnly)
                    let after = Inkling2BytesProjection.residentBytes()
                    #expect((after.rows == before.rows) == tilesOnly)
                    return after.rows + after.tiles - before.rows - before.tiles
                }
            }
            let full = try bytes(false)
            let lean = try bytes(true)
            #expect(Double(lean) < 0.52 * Double(full), "\(lean) of \(full) bytes")

            for rows in 1 ... 8 {
                let x = (MLXRandom.normal([rows, k], key: MLXRandom.key(UInt64(920 + rows))) * 0.5)
                    .asType(.bfloat16)
                eval(x)
                let raw = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                        Inkling2Kernels.segmentedProduct([x], segments, outType: .bfloat16)
                    })
                let tiled = try #require(
                    with(true) {
                        Inkling2BytesProjection.segmentedProduct([x], segments, outType: .bfloat16)
                    })
                eval(raw, tiled)
                #expect(Self.bitsEqual(tiled, raw), "\(rows) rows")
            }

            let y = (MLXRandom.normal([1, 3072], key: MLXRandom.key(930)) * 0.5).asType(.bfloat16)
            let x = (MLXRandom.normal([1, k], key: MLXRandom.key(931)) * 0.5).asType(.bfloat16)
            let gate = MLXRandom.normal([1, 8600], key: MLXRandom.key(932)).asType(.bfloat16)
            let vals = MLXRandom.normal([1, 1, k], key: MLXRandom.key(933)).asType(.float32)
            let tails = MLXRandom.normal([1, 1, 1], key: MLXRandom.key(934)).asType(.float32)
            let norm = MLXRandom.normal([k], key: MLXRandom.key(935)).asType(.bfloat16)
            eval(y, x, gate, vals, tails, norm)
            let singles = Inkling2BytesProjection.cachedEntryCounts(for: parts + [output]).codes
            try with(true) {
                #expect(
                    Inkling2BytesProjection.outputGateProduct(
                        attended: y, products: gate, offset: 3480, weight: output,
                        outType: .bfloat16) == nil)
                let input = Inkling2Kernels.TransformedInput.gateTails(
                    vals: vals, parts: tails, norms: [norm], eps: 1e-6)
                #expect(
                    Inkling2BytesProjection.transformedProduct(
                        input, segments, k: k, dtype: .bfloat16, outType: .bfloat16) == nil)
                let prepared = try #require(
                    Inkling2Kernels.PreparedSegments(segments, k: k, dtype: .bfloat16))
                #expect(
                    Inkling2Kernels.transformedProduct(
                        input, prepared: prepared, dtype: .bfloat16, outType: .bfloat16) == nil,
                    "one row takes the tiles, not the raw weights")
                #expect(Inkling2BytesProjection.product(x, parts[0]) == nil)
                let single = try #require(Inkling2Kernels.rowProduct(x, transposedWeight: parts[0]))
                let raw = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                        Inkling2Kernels.rowProduct(x, transposedWeight: parts[0])
                    })
                eval(single, raw)
                #expect(Self.bitsEqual(single, raw))
            }
            #expect(
                Inkling2BytesProjection.cachedEntryCounts(for: parts + [output]).codes == singles)
        }

        /// `DARKBLOOM_INKLING2_PREFILL_UNEMBED=0`: no way to the output layer's product codes it, not
        /// the prefill's and not the ordinary one, and the products keep their bits.
        @Test func uncodedOutputLayerStaysUncodedOnEveryWay() throws {
            let k = 2304
            let w =
                (MLXRandom.normal(
                    [Inkling2BytesProjection.unembedRows, k], key: MLXRandom.key(940)) * 0.04)
                .asType(.bfloat16)
            let other = (MLXRandom.normal([1024, k], key: MLXRandom.key(941)) * 0.04).asType(
                .bfloat16)
            let x = (MLXRandom.normal([1, k], key: MLXRandom.key(942)) * 0.5).asType(.bfloat16)
            eval(w, other, x)
            defer { Inkling2BytesProjection.invalidate(weights: [w, other]) }
            func with<T>(_ codes: Bool, _ body: () throws -> T) rethrows -> T {
                try Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    try Inkling2BytesProjection.$prefillUnembedOverride.withValue(
                        codes, operation: body)
                }
            }
            let raw = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                    Inkling2Kernels.rowProduct(x, transposedWeight: w)
                })
            let before = Inkling2BytesProjection.residentBytes().singles
            try with(false) {
                #expect(Inkling2BytesProjection.prefillGemv(x, w) == nil)
                #expect(Inkling2BytesProjection.product(x, w) == nil)
                #expect(Inkling2BytesProjection.coded(w) == nil)
                let plain = try #require(Inkling2Kernels.rowProduct(x, transposedWeight: w))
                eval(raw, plain)
                #expect(Self.bitsEqual(plain, raw))
            }
            #expect(Inkling2BytesProjection.residentBytes().singles == before)
            #expect(Inkling2BytesProjection.cachedEntryCounts(for: [w]).codes == 0)
            // Every other matrix is still coded, and so is the output layer with the switch on.
            #expect(with(false) { Inkling2BytesProjection.product(x, other) } != nil)
            let coded = try #require(with(true) { Inkling2BytesProjection.product(x, w) })
            eval(coded)
            #expect(Self.bitsEqual(coded, raw))
            #expect(Inkling2BytesProjection.residentBytes().singles > before)
        }

        @Test func bf16WindowCodecZeroUlpParityFallbackAndKillSwitch() throws {
            let k = 2304
            let w0 = (MLXRandom.normal([1024, k], key: MLXRandom.key(201)) * 0.04)
                .asType(.bfloat16)
            let w1 = (MLXRandom.normal([1024, k], key: MLXRandom.key(202)) * 0.04)
                .asType(.bfloat16)
            // Production-width pre-tiled bank (`N = 2048 + 2048 = 4096 >= 4096`) exercising
            // `packedPreTile` / `segmentedPreKernel`, `pairedRows(3/4)` (`shuf`), and `packed` (`R=5,6`).
            let wBig0 = (MLXRandom.normal([2048, k], key: MLXRandom.key(203)) * 0.04)
                .asType(.bfloat16)
            let wBig1 = (MLXRandom.normal([2048, k], key: MLXRandom.key(204)) * 0.04)
                .asType(.bfloat16)
            eval(w0, w1, wBig0, wBig1)
            defer { Inkling2BytesProjection.invalidate(weights: [w0, w1, wBig0, wBig1]) }

            let smallSegments = [
                Inkling2Kernels.Segment(input: 0, weight: w0),
                Inkling2Kernels.Segment(input: 0, weight: w1),
            ]
            let bigSegments = [
                Inkling2Kernels.Segment(input: 0, weight: wBig0),
                Inkling2Kernels.Segment(input: 0, weight: wBig1),
            ]

            for rows in [1, 2, 3, 4, 5, 6] {
                let x = (MLXRandom.normal([rows, k], key: MLXRandom.key(UInt64(210 + rows))) * 0.5)
                    .asType(.bfloat16)
                eval(x)

                // Kill switch / default-off: DARKBLOOM_INKLING2_LOSSLESS_CODEC=0 must bypass coded projection.
                let rawSmall = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                        #expect(Inkling2BytesProjection.coded(w0) == nil)
                        #expect(
                            Inkling2BytesProjection.segmentedProduct(
                                [x], smallSegments, outType: .bfloat16) == nil)
                        return Inkling2Kernels.segmentedProduct(
                            [x], smallSegments, outType: .bfloat16)
                    })

                let codedSmall = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                        Inkling2BytesProjection.segmentedProduct(
                            [x], smallSegments, outType: .bfloat16)
                    })
                eval(rawSmall, codedSmall)
                #expect(
                    Self.bitsEqual(codedSmall, rawSmall),
                    "BF16 12-bit window codec must be 0-ULP vs raw at H=\(k), N=2048, rows=\(rows)")

                let rawBig = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                        Inkling2Kernels.segmentedProduct([x], bigSegments, outType: .bfloat16)
                    })
                let codedBig = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                        Inkling2BytesProjection.segmentedProduct(
                            [x], bigSegments, outType: .bfloat16)
                    })
                eval(rawBig, codedBig)
                #expect(
                    Self.bitsEqual(codedBig, rawBig),
                    "BF16 pre-tiled bank (N=4096) must be 0-ULP vs raw at H=\(k), rows=\(rows)")
            }

            // Confirm the N >= 4096 bank actually built and cached `packedPreTile`.
            #expect(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2BytesProjection.cachedPreTile([wBig0, wBig1]) != nil
                }, "N=4096 BF16 bank must materialize packedPreTile")

            // Verify 0-ULP escape-list exactness when extreme BF16 outliers sit outside the 12-bit
            // exponent window (`1e-25`, `1e+20`), plus automatic raw fallback on unsupported dtype.
            var extreme = [Float](repeating: 0.01, count: 256 * k)
            extreme[0] = 1e-25
            extreme[1] = 1e+20
            let withOutliers = MLXArray(extreme, [256, k]).asType(.bfloat16)
            let x1 = (MLXRandom.normal([1, k], key: MLXRandom.key(299)) * 0.5).asType(.bfloat16)
            eval(withOutliers, x1)
            defer { Inkling2BytesProjection.invalidate(weights: [withOutliers]) }

            let outlierRaw = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                    Inkling2Kernels.segmentedProduct(
                        [x1], [Inkling2Kernels.Segment(input: 0, weight: withOutliers)],
                        outType: .bfloat16)
                })
            let outlierCoded = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2BytesProjection.segmentedProduct(
                        [x1], [Inkling2Kernels.Segment(input: 0, weight: withOutliers)],
                        outType: .bfloat16)
                })
            eval(outlierRaw, outlierCoded)
            #expect(
                Self.bitsEqual(outlierCoded, outlierRaw),
                "Outlier BF16 weights outside the 12-bit window must still be 0-ULP via escapes")

            let fp32Weight = (MLXRandom.normal([256, k], key: MLXRandom.key(300)) * 0.05)
                .asType(.float32)
            let x1FP32 = x1.asType(.float32)
            eval(fp32Weight, x1FP32)
            #expect(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2BytesProjection.segmentedProduct(
                        [x1FP32], [Inkling2Kernels.Segment(input: 0, weight: fp32Weight)],
                        outType: .float32)
                } == nil,
                "Non-BF16 weights must cleanly return nil and fall back to raw")
            let rawFallback = try #require(
                Inkling2Kernels.segmentedProduct(
                    [x1FP32], [Inkling2Kernels.Segment(input: 0, weight: fp32Weight)],
                    outType: .float32))
            eval(rawFallback)
            #expect(Self.isAllFinite(rawFallback))

            // Bounds and norm-aliasing guards on `Inkling2BytesProjection.transformedProduct`:
            // out-of-range `Segment.input` or insufficient `norms.count < vals.dim(0)` must return nil.
            let gtVals = MLXRandom.normal([2, 1, k], key: MLXRandom.key(301)).asType(.float32)
            let gtParts = MLXRandom.normal([2, 1, 1], key: MLXRandom.key(302)).asType(.float32)
            let norm0 = MLXRandom.normal([k], key: MLXRandom.key(303)).asType(.bfloat16)
            eval(gtVals, gtParts, norm0)
            Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                #expect(
                    Inkling2BytesProjection.transformedProduct(
                        .gateTails(vals: gtVals, parts: gtParts, norms: [norm0], eps: 1e-6),
                        [Inkling2Kernels.Segment(input: 0, weight: w0)],
                        k: k, dtype: .bfloat16, outType: .bfloat16) == nil,
                    "transformedProduct must reject norms.count < vals.dim(0) instead of aliasing"
                )
                #expect(
                    Inkling2BytesProjection.transformedProduct(
                        .gateTails(
                            vals: gtVals, parts: gtParts, norms: [norm0, norm0], eps: 1e-6),
                        [Inkling2Kernels.Segment(input: 2, weight: w0)],
                        k: k, dtype: .bfloat16, outType: .bfloat16) == nil,
                    "transformedProduct must reject Segment.input >= vals.dim(0)"
                )
                #expect(
                    Inkling2BytesProjection.transformedProduct(
                        .gateTails(
                            vals: gtVals, parts: gtParts, norms: [norm0, norm0], eps: 1e-6),
                        [Inkling2Kernels.Segment(input: -1, weight: w0)],
                        k: k, dtype: .bfloat16, outType: .bfloat16) == nil,
                    "transformedProduct must reject negative Segment.input"
                )
            }
        }

        // MARK: - 2. NVFP4 SC5 / SC5_MODE6 + Weight Tiles/Bitrev

        /// Builds `[experts, rows, sCount]` NVFP4 scales inside the admissible `64..<127` domain
        /// combining narrow lanes (`span <= 15`, mode 2), medium lanes (`16..31`, mode 6 pool),
        /// and raw fallback lanes (`span > 31` or `< 64`) so every SC5_MODE6 branch is exercised.
        static func makeMixedNVFP4Scales(
            experts: Int, rows: Int, sCount: Int,
            narrowExperts: Int, pooledExperts: Int, seed: UInt64
        ) -> MLXArray {
            precondition(narrowExperts + pooledExperts <= experts)
            let rawExperts = experts - narrowExperts - pooledExperts
            var parts: [MLXArray] = []
            if narrowExperts > 0 {
                parts.append(
                    Inkling2ExpertKernelTests.uniformInts(
                        [narrowExperts, rows, sCount], 70, 83, seed: seed
                    ).asType(.uint8))
            }
            if pooledExperts > 0 {
                parts.append(
                    Inkling2ExpertKernelTests.uniformInts(
                        [pooledExperts, rows, sCount], 70, 96, seed: seed + 1
                    ).asType(.uint8))
            }
            if rawExperts > 0 {
                parts.append(
                    Inkling2ExpertKernelTests.uniformInts(
                        [rawExperts, rows, sCount], 10, 200, seed: seed + 2
                    ).asType(.uint8))
            }
            return concatenated(parts, axis: 0)
        }

        /// Builds realistic MXFP8 E4M3 weights where bit 6 (`0x40`) is mostly set (`~80%` constant
        /// planes) with `~20%` of 32-byte lanes clearing bit 6 on selected bytes so `Inkling2MXPlane`
        /// passes its `< 12/32` profitability gate while genuinely exercising mixed-plane lookups.
        static func makeMixedPlaneMXFP8Weights(
            experts: Int, rows: Int, wordsPerRow: Int, seed: UInt64
        ) -> MLXArray {
            let base =
                (Inkling2ExpertKernelTests.randomWords([experts, rows, wordsPerRow], seed: seed)
                    & MLXArray(UInt32(0xDFDF_DFDF)))
                | MLXArray(UInt32(0x4040_4040))
            // Clear bit 6 on one byte inside 1 of every 5 8-word (32-byte) lanes -> ~20% mixed lanes (< 37.5%).
            let laneIndex = MLXArray(0 ..< wordsPerRow).floorDivide(MLXArray(8))
            let wordInLane = MLXArray(0 ..< wordsPerRow) % MLXArray(8)
            let isMixedWord =
                (laneIndex % MLXArray(5) .== MLXArray(0)) .&& (wordInLane .== MLXArray(0))
            let clearMask = which(
                isMixedWord, MLXArray(UInt32(0xBFBF_FFFF)), MLXArray(UInt32(0xFFFF_FFFF))
            ).reshaped([1, 1, wordsPerRow])
            return base & clearMask
        }

        /// Counts non-zero `meta.x` mixed-lane bitmasks in an `Inkling2MXPlane` permuted layout.
        static func mxPlaneMixedMaskCount(_ layout: MLXArray, k: Int) -> Int {
            let groups = layout.dim(0)
            let steps = ((k / 8) + 31) / 32
            let metaWords = layout[0..., k ..< (k + steps * 2)]
            eval(metaWords)
            let raw = metaWords.asArray(UInt32.self)
            var nonZero = 0
            for g in 0 ..< groups {
                for s in 0 ..< steps where raw[(g * steps + s) * 2] != 0 {
                    nonZero += 1
                }
            }
            return nonZero
        }

        @Test func nvfp4Sc5Mode6AndWeightTilesZeroUlpParityAndFallback() throws {
            let experts = 16
            let hidden = 2304
            let intermediate = 1152
            let topK = 8

            // GateUp K=2304: 8 narrow experts ([70..82], span <= 15), 6 pooled experts ([70..95],
            // span 16..31 -> SC5_MODE6 pool), and 2 raw-fallback experts ([10..200], out of range).
            let upWeight = Inkling2ExpertKernelTests.randomWords(
                [experts, 2 * intermediate, hidden / 8], seed: 301)
            let upScales = Self.makeMixedNVFP4Scales(
                experts: experts, rows: 2 * intermediate, sCount: hidden / 16,
                narrowExperts: 8, pooledExperts: 6, seed: 302)
            let upGlobal = MLXRandom.uniform(
                low: 0.5, high: 2.0, [experts], key: MLXRandom.key(303))

            // Down K=1152: all 16 experts inside [70..88] (mn >= 64, mx < 127, span <= 31 -> allFit == true).
            let downWeight = Inkling2ExpertKernelTests.randomWords(
                [experts, hidden, intermediate / 8], seed: 304)
            let downScales = Inkling2ExpertKernelTests.uniformInts(
                [experts, hidden, intermediate / 16], 70, 89, seed: 305
            ).asType(.uint8)
            let downGlobal = MLXRandom.uniform(
                low: 0.5, high: 2.0, [experts], key: MLXRandom.key(306))
            eval(upWeight, upScales, upGlobal, downWeight, downScales, downGlobal)

            let up = Inkling2ExpertWeights(
                format: .nvfp4, weight: upWeight, scales: upScales, globalScale: upGlobal)
            let down = Inkling2ExpertWeights(
                format: .nvfp4, weight: downWeight, scales: downScales, globalScale: downGlobal)

            defer {
                Inkling2NVFP4Scales5.invalidate(scales: [upScales, downScales])
                Inkling2ExpertWeightTiles.invalidate(weights: [upWeight, downWeight])
            }

            let upBank = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2NVFP4Scales5.warm(scales: upScales, k: hidden, format: .nvfp4)
                })
            #expect(upBank.mode == 6, "Mixed K=2304 NVFP4 scales must select SC5_MODE6 (mode 6)")
            #expect(
                upBank.poolWords > 0,
                "SC5_MODE6 bank must genuinely emit pooled 5-bit lanes (not fall back every lane to raw)"
            )
            #expect(
                !upBank.allFit,
                "SC5_MODE6 bank with out-of-range lanes must report allFit == false")
            let totalUpLanes = experts * (2 * intermediate / 4) * 32
            #expect(
                upBank.poolWords < totalUpLanes * 2,
                "SC5_MODE6 bank must also retain narrow 4-bit lanes alongside pooled lanes")

            let downBank = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2NVFP4Scales5.warm(scales: downScales, k: intermediate, format: .nvfp4)
                })
            #expect(downBank.mode == 3, "K=1152 NVFP4 scales must select SC5 mode 3")
            #expect(
                downBank.allFit,
                "K=1152 NVFP4 scales in [70..88] must fit every lane (allFit == true)")

            _ = Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                Inkling2ExpertWeightTiles.warm(upWeight, tiled: true, bitrev: true)
            }
            _ = Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                Inkling2ExpertWeightTiles.warm(downWeight, tiled: true, bitrev: true)
            }

            for rows in [1, 2, 3, 4, 5, 6] {
                let x =
                    (MLXRandom.normal([rows, hidden], key: MLXRandom.key(UInt64(320 + rows)))
                    * 0.25).asType(.bfloat16)
                let (indices, _) = Inkling2ExpertKernelTests.routing(
                    rows: rows, experts: experts, topK: topK, seed: UInt64(330 + rows))
                eval(x, indices)

                let raw = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                        #expect(Inkling2NVFP4Scales5.lookup(upScales) == nil)
                        #expect(Inkling2ExpertWeightTiles.lookup(upWeight) == nil)
                        return Inkling2Kernels.expertsUpDown(
                            x, indices: indices, gateUp: up, down: down, gateCap: 4.0, upCap: 25.0)
                    })
                let coded = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                        #expect(Inkling2NVFP4Scales5.lookup(upScales) != nil)
                        return Inkling2Kernels.expertsUpDown(
                            x, indices: indices, gateUp: up, down: down, gateCap: 4.0, upCap: 25.0)
                    })
                eval(raw, coded)
                #expect(
                    Self.bitsEqual(coded, raw),
                    "NVFP4 SC5_MODE6 + WTILE/BITREV must be 0-ULP vs raw at rows=\(rows)")
            }

            // Partly-fitting 16-expert wide-span banks (passes `e >= 8` guard): half experts fit,
            // half span [10..200] -> must return non-nil banks with `allFit == false` and match raw
            // bit-for-bit across both K=2304 (mode 6) and K=1152 (mode 3).
            let wideUpScales = Self.makeMixedNVFP4Scales(
                experts: experts, rows: 2 * intermediate, sCount: hidden / 16,
                narrowExperts: 4, pooledExperts: 4, seed: 391)
            let wideDownScales = Self.makeMixedNVFP4Scales(
                experts: experts, rows: hidden, sCount: intermediate / 16,
                narrowExperts: 0, pooledExperts: 8, seed: 395)
            eval(wideUpScales, wideDownScales)
            defer { Inkling2NVFP4Scales5.invalidate(scales: [wideUpScales, wideDownScales]) }

            let wideUpBank = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2NVFP4Scales5.warm(scales: wideUpScales, k: hidden, format: .nvfp4)
                })
            #expect(wideUpBank.mode == 6 && wideUpBank.poolWords > 0 && !wideUpBank.allFit)
            let wideDownBank = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2NVFP4Scales5.warm(
                        scales: wideDownScales, k: intermediate, format: .nvfp4)
                })
            #expect(wideDownBank.mode == 3 && !wideDownBank.allFit)

            let wideUp = Inkling2ExpertWeights(
                format: .nvfp4, weight: upWeight, scales: wideUpScales, globalScale: upGlobal)
            let wideDown = Inkling2ExpertWeights(
                format: .nvfp4, weight: downWeight, scales: wideDownScales, globalScale: downGlobal)
            let xWide = (MLXRandom.normal([3, hidden], key: MLXRandom.key(398)) * 0.25)
                .asType(.bfloat16)
            let (idxWide, _) = Inkling2ExpertKernelTests.routing(
                rows: 3, experts: experts, topK: topK, seed: 399)
            eval(xWide, idxWide)
            let wideRaw = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                    Inkling2Kernels.expertsUpDown(
                        xWide, indices: idxWide, gateUp: wideUp, down: wideDown,
                        gateCap: 4.0, upCap: 25.0)
                })
            let wideCoded = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2Kernels.expertsUpDown(
                        xWide, indices: idxWide, gateUp: wideUp, down: wideDown,
                        gateCap: 4.0, upCap: 25.0)
                })
            eval(wideRaw, wideCoded)
            #expect(
                Self.bitsEqual(wideCoded, wideRaw),
                "Partly-fitting NVFP4 SC5_MODE6 + mode 3 banks (allFit == false) must be 0-ULP vs raw"
            )
        }

        // MARK: - 3. MXFP8 SC3 + MXPlane

        @Test func mxfp8Sc3AndMXPlaneZeroUlpParityAndFallback() throws {
            let experts = 16
            let hidden = 2304
            let intermediate = 1152
            let topK = 8

            // Mixed-plane E4M3 weights (~80% constant bit-6 planes, ~20% mixed planes < 12/32 cap)
            // so `Inkling2MXPlane` passes its profitability gate while exercising mixed-lane lookups.
            let upWeight = Self.makeMixedPlaneMXFP8Weights(
                experts: experts, rows: 2 * intermediate, wordsPerRow: hidden / 4, seed: 401)
            let upScales = Inkling2ExpertKernelTests.uniformInts(
                [experts, 2 * intermediate, hidden / 32], 120, 127, seed: 402
            ).asType(.uint8)
            let downWeight = Self.makeMixedPlaneMXFP8Weights(
                experts: experts, rows: hidden, wordsPerRow: intermediate / 4, seed: 403)
            let downScales = Inkling2ExpertKernelTests.uniformInts(
                [experts, hidden, intermediate / 32], 120, 127, seed: 404
            ).asType(.uint8)
            eval(upWeight, upScales, downWeight, downScales)

            let up = Inkling2ExpertWeights(format: .mxfp8, weight: upWeight, scales: upScales)
            let down = Inkling2ExpertWeights(format: .mxfp8, weight: downWeight, scales: downScales)

            defer {
                Inkling2NVFP4Scales5.invalidate(scales: [upScales, downScales])
                Inkling2MXPlane.invalidate(weights: [upWeight, downWeight])
            }

            let upBank = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2NVFP4Scales5.warm(scales: upScales, k: hidden, format: .mxfp8)
                })
            #expect(upBank.mode == 4 && upBank.isMX && upBank.allFit)
            let downBank = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2NVFP4Scales5.warm(scales: downScales, k: intermediate, format: .mxfp8)
                })
            #expect(downBank.mode == 5 && downBank.isMX && downBank.allFit)

            try Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                Inkling2MXPlane.warmDecode(upWeight, k: hidden)
                Inkling2MXPlane.warmDecode(downWeight, k: intermediate)
                let upLayout = try #require(Inkling2MXPlane.decode(upWeight))
                let downLayout = try #require(Inkling2MXPlane.decode(downWeight))
                #expect(
                    Self.mxPlaneMixedMaskCount(upLayout, k: hidden) > 0,
                    "upWeight MXPlane layout must contain non-zero mixed-lane masks")
                #expect(
                    Self.mxPlaneMixedMaskCount(downLayout, k: intermediate) > 0,
                    "downWeight MXPlane layout must contain non-zero mixed-lane masks")
            }

            for rows in [1, 2, 3, 4, 5, 6] {
                let x =
                    (MLXRandom.normal([rows, hidden], key: MLXRandom.key(UInt64(420 + rows)))
                    * 0.25).asType(.bfloat16)
                let (indices, _) = Inkling2ExpertKernelTests.routing(
                    rows: rows, experts: experts, topK: topK, seed: UInt64(430 + rows))
                eval(x, indices)

                let raw = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                        #expect(Inkling2NVFP4Scales5.lookup(upScales) == nil)
                        #expect(Inkling2MXPlane.decode(upWeight) == nil)
                        return Inkling2Kernels.expertsUpDown(
                            x, indices: indices, gateUp: up, down: down, gateCap: 4.0, upCap: 25.0)
                    })
                let coded = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                        return Inkling2Kernels.expertsUpDown(
                            x, indices: indices, gateUp: up, down: down, gateCap: 4.0, upCap: 25.0)
                    })
                eval(raw, coded)
                #expect(
                    Self.bitsEqual(coded, raw),
                    "MXFP8 SC3 + mixed-lane MXPlane must be 0-ULP vs raw at rows=\(rows)")
            }

            // Partly-fitting 16-expert MXFP8 scale banks (passes `e >= 8` guard): half experts
            // fit 3-bit [120..126], half span [100..140] (> 8 codes -> raw sentinel) -> non-nil
            // banks with `allFit == false` and bit-exact coded vs raw parity.
            let wideMxUpScales = concatenated(
                [
                    Inkling2ExpertKernelTests.uniformInts(
                        [8, 2 * intermediate, hidden / 32], 120, 127, seed: 491
                    ).asType(.uint8),
                    Inkling2ExpertKernelTests.uniformInts(
                        [8, 2 * intermediate, hidden / 32], 100, 140, seed: 492
                    ).asType(.uint8),
                ], axis: 0)
            let wideMxDownScales = concatenated(
                [
                    Inkling2ExpertKernelTests.uniformInts(
                        [8, hidden, intermediate / 32], 120, 127, seed: 493
                    ).asType(.uint8),
                    Inkling2ExpertKernelTests.uniformInts(
                        [8, hidden, intermediate / 32], 100, 140, seed: 494
                    ).asType(.uint8),
                ], axis: 0)
            eval(wideMxUpScales, wideMxDownScales)
            defer { Inkling2NVFP4Scales5.invalidate(scales: [wideMxUpScales, wideMxDownScales]) }

            let wideMxUpBank = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2NVFP4Scales5.warm(scales: wideMxUpScales, k: hidden, format: .mxfp8)
                })
            #expect(wideMxUpBank.mode == 4 && wideMxUpBank.isMX && !wideMxUpBank.allFit)
            let wideMxDownBank = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2NVFP4Scales5.warm(
                        scales: wideMxDownScales, k: intermediate, format: .mxfp8)
                })
            #expect(wideMxDownBank.mode == 5 && wideMxDownBank.isMX && !wideMxDownBank.allFit)

            let wideMxUp = Inkling2ExpertWeights(
                format: .mxfp8, weight: upWeight, scales: wideMxUpScales)
            let wideMxDown = Inkling2ExpertWeights(
                format: .mxfp8, weight: downWeight, scales: wideMxDownScales)
            let xMxWide = (MLXRandom.normal([3, hidden], key: MLXRandom.key(498)) * 0.25)
                .asType(.bfloat16)
            let (idxMxWide, _) = Inkling2ExpertKernelTests.routing(
                rows: 3, experts: experts, topK: topK, seed: 499)
            eval(xMxWide, idxMxWide)
            let wideMxRaw = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                    Inkling2Kernels.expertsUpDown(
                        xMxWide, indices: idxMxWide, gateUp: wideMxUp, down: wideMxDown,
                        gateCap: 4.0, upCap: 25.0)
                })
            let wideMxCoded = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2Kernels.expertsUpDown(
                        xMxWide, indices: idxMxWide, gateUp: wideMxUp, down: wideMxDown,
                        gateCap: 4.0, upCap: 25.0)
                })
            eval(wideMxRaw, wideMxCoded)
            #expect(
                Self.bitsEqual(wideMxCoded, wideMxRaw),
                "Partly-fitting MXFP8 SC3 banks (allFit == false) must be 0-ULP vs raw")
        }

        // MARK: - 1b. lmHead prefillGemv 0-ULP Parity at Production Width (N >= 32768)

        @Test func lmHeadPrefillGemvMatchesMatmulAtProductionWidth() throws {
            let n = 32_768
            let k = 2304
            let w = (MLXRandom.normal([n, k], key: MLXRandom.key(191)) * 0.05).asType(.bfloat16)
            let x = (MLXRandom.normal([1, 1, k], key: MLXRandom.key(192)) * 0.1).asType(.bfloat16)
            eval(w, x)
            defer { Inkling2BytesProjection.invalidate(weights: [w]) }

            let ref = matmul(x, w.transposed())
            let coded = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2BytesProjection.prefillGemv(x, w)
                }, "prefillGemv must run at production lmHead threshold N=\(n), K=\(k)")
            eval(ref, coded)

            #expect(coded.shape == [1, 1, n])
            #expect(Self.isAllFinite(coded))
            #expect(
                Self.bitsEqual(coded, ref),
                "lmHead prefillGemv must be 0-ULP bit-identical to MLX.matmul at N=\(n), K=\(k)")

            let bypassed = Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                Inkling2BytesProjection.prefillGemv(x, w)
            }
            #expect(bypassed == nil, "DARKBLOOM_INKLING2_LOSSLESS_CODEC=0 must bypass prefillGemv")

            let before = Inkling2BytesProjection.cachedEntryCounts(for: [w])
            #expect(before.codes == 1)
            Inkling2BytesProjection.invalidate(weights: [w])
            let after = Inkling2BytesProjection.cachedEntryCounts(for: [w])
            #expect(after.codes == 0 && after.banks == 0)
        }

        // MARK: - 4. 8-SG Paged Attention Parity, Kill Switch & Sliding-Window Fallback

        @Test func paged8AttentionParityAndSequentialSlidingWindowFallback() {
            let proj = Inkling2PagedAttentionTests.makeProj(seed: 501, dtype: .bfloat16)
            eval(proj)

            // Part A1: B=1 across L in [1, 2, 3, 4], including non-page-aligned qstart crossing
            // a 16-token page boundary (qstart=269, l=4 writes slots 13..15 of page 16 + slot 0 of page 17).
            let seqA = Inkling2PagedAttentionTests.makeSequence(
                total: 400, seed: 511, dtype: .bfloat16)
            for (l, qstart) in [(1, 256), (2, 263), (3, 270), (4, 269)] {
                let (pool, tables, lengths) = Inkling2PagedAttentionTests.layout(
                    [seqA], history: [qstart], ringPages: nil, dtype: .bfloat16,
                    seed: UInt64(520 + l))
                let call = Inkling2PagedAttentionTests.call(
                    [seqA], start: [qstart], l: l, tableLengths: lengths, dtype: .bfloat16)

                for kernel in [
                    Inkling2PagedAttention.Kernel.fused,
                    Inkling2PagedAttention.Kernel.split,
                    Inkling2PagedAttention.Kernel.sequential,
                ] {
                    let classic = Inkling2DecodeSwitches.$paged8Override.withValue(false) {
                        Inkling2PagedAttentionTests.run(
                            call, pool: pool, tables: tables, proj: proj, window: nil,
                            kernel: kernel
                        ).output
                    }
                    let paged8 = Inkling2DecodeSwitches.$paged8Override.withValue(true) {
                        Inkling2PagedAttentionTests.run(
                            call, pool: pool, tables: tables, proj: proj, window: nil,
                            kernel: kernel
                        ).output
                    }
                    eval(classic, paged8)
                    #expect(Self.isAllFinite(paged8))
                    #expect(
                        Self.bitsEqual(paged8, classic),
                        "8-SG paged attention \(kernel) B=1 L=\(l) qstart=\(qstart) must be bit-identical to classic baseline"
                    )
                }
            }

            // Part A2: B=2 with unequal non-page-aligned lengths (`starts = [135, 389]`, different
            // partition counts) across L in [1, 3, 4] and all three kernels.
            let seqB0 = Inkling2PagedAttentionTests.makeSequence(
                total: 512, seed: 531, dtype: .bfloat16)
            let seqB1 = Inkling2PagedAttentionTests.makeSequence(
                total: 512, seed: 532, dtype: .bfloat16)
            let unequalStarts = [135, 389]
            for l in [1, 3, 4] {
                let (pool, tables, lengths) = Inkling2PagedAttentionTests.layout(
                    [seqB0, seqB1], history: unequalStarts, ringPages: nil, dtype: .bfloat16,
                    seed: UInt64(540 + l))
                let call = Inkling2PagedAttentionTests.call(
                    [seqB0, seqB1], start: unequalStarts, l: l, tableLengths: lengths,
                    dtype: .bfloat16)

                for kernel in [
                    Inkling2PagedAttention.Kernel.fused,
                    Inkling2PagedAttention.Kernel.split,
                    Inkling2PagedAttention.Kernel.sequential,
                ] {
                    let classic = Inkling2DecodeSwitches.$paged8Override.withValue(false) {
                        Inkling2PagedAttentionTests.run(
                            call, pool: pool, tables: tables, proj: proj, window: nil,
                            kernel: kernel
                        ).output
                    }
                    let paged8 = Inkling2DecodeSwitches.$paged8Override.withValue(true) {
                        Inkling2PagedAttentionTests.run(
                            call, pool: pool, tables: tables, proj: proj, window: nil,
                            kernel: kernel
                        ).output
                    }
                    eval(classic, paged8)
                    #expect(Self.isAllFinite(paged8))
                    #expect(
                        Self.bitsEqual(paged8, classic),
                        "8-SG paged attention \(kernel) B=2 unequal starts=\(unequalStarts) L=\(l) must be bit-identical to classic"
                    )
                }
            }

            // Part A3: `.tokenMajor` with `write: true` crossing a page boundary (`qstart=269, l=4`),
            // verifying written K/V pages match classic bit-for-bit AND reading the written pages back
            // on the subsequent step (`qstart=273, l=3`).
            do {
                let writeSeq = Inkling2PagedAttentionTests.makeSequence(
                    total: 320, seed: 555, dtype: .bfloat16)
                let (basePool, tables, lengths) = Inkling2PagedAttentionTests.layout(
                    [writeSeq], history: [280], ringPages: nil, dtype: .bfloat16, seed: 556)
                let kClassic = basePool.kSlab + MLXArray(0, dtype: .bfloat16)
                let vClassic = basePool.vSlab + MLXArray(0, dtype: .bfloat16)
                let kPaged8 = basePool.kSlab + MLXArray(0, dtype: .bfloat16)
                let vPaged8 = basePool.vSlab + MLXArray(0, dtype: .bfloat16)
                eval(kClassic, vClassic, kPaged8, vPaged8)

                let step1 = Inkling2PagedAttentionTests.call(
                    [writeSeq], start: [269], l: 4, tableLengths: lengths, dtype: .bfloat16)
                let step2 = Inkling2PagedAttentionTests.call(
                    [writeSeq], start: [273], l: 3, tableLengths: lengths, dtype: .bfloat16)

                func runTokenMajor(
                    _ c: Inkling2PagedAttentionTests.Call,
                    kSlab: MLXArray, vSlab: MLXArray, fence: MLXArray,
                    write: Bool, kernel: Inkling2PagedAttention.Kernel, paged8: Bool
                ) -> Inkling2PagedAttention.Output {
                    Inkling2DecodeSwitches.$paged8Override.withValue(paged8) {
                        Inkling2PagedAttention.attend(
                            queries: c.queries.transposed(0, 2, 1, 3).contiguous(),
                            newKeys: c.newKeys.transposed(0, 2, 1, 3).contiguous(),
                            newValues: c.newValues.transposed(0, 2, 1, 3).contiguous(),
                            relativeStates: c.states.transposed(0, 2, 1, 3).contiguous(),
                            proj: proj,
                            sinks: c.sinks.transposed(0, 2, 1).contiguous(),
                            cache: .init(
                                keys: kSlab, values: vSlab, tables: tables, writeFence: fence),
                            rows: c.rows, window: nil,
                            scale: Inkling2PagedAttentionTests.scale,
                            write: write, layout: .tokenMajor, kernel: kernel)
                    }
                }

                let zeroFence = MLXArray.zeros([1], dtype: .int32)
                let r1Classic = runTokenMajor(
                    step1, kSlab: kClassic, vSlab: vClassic, fence: zeroFence,
                    write: true, kernel: .fused, paged8: false)
                let r1Paged8 = runTokenMajor(
                    step1, kSlab: kPaged8, vSlab: vPaged8, fence: zeroFence,
                    write: true, kernel: .fused, paged8: true)
                eval(r1Classic.output, r1Classic.writeFence, r1Paged8.output, r1Paged8.writeFence)
                #expect(Self.bitsEqual(r1Paged8.output, r1Classic.output))
                #expect(Self.bitsEqual(kPaged8, kClassic))
                #expect(Self.bitsEqual(vPaged8, vClassic))

                let r2Classic = runTokenMajor(
                    step2, kSlab: kClassic, vSlab: vClassic, fence: r1Classic.writeFence,
                    write: false, kernel: .fused, paged8: false)
                let r2Paged8 = runTokenMajor(
                    step2, kSlab: kPaged8, vSlab: vPaged8, fence: r1Paged8.writeFence,
                    write: false, kernel: .fused, paged8: true)
                eval(r2Classic.output, r2Paged8.output)
                #expect(
                    Self.bitsEqual(r2Paged8.output, r2Classic.output),
                    "Reading back tokenMajor written pages across a page boundary must be bit-identical"
                )
            }

            // Part B (M1–M4 / non-NAX `.sequential` sliding-window coverage):
            // 1) Ring-paged history > 1024 (`history = 1293, window = 1024, ringPages = 65`) so
            //    `sequential8Body` actually reads wrapped ring KV pages (not only inline tokens).
            // 2) Fresh-prompt lengths `[64, 1024, 2048, 4096]` verifying `usesW21RingBias` boundary
            //    predicate + `.sequential` bit-exactness vs classic (`PAGED8=0`).
            let longSeq = Inkling2PagedAttentionTests.makeSequence(
                total: 4096, seed: 590, dtype: .bfloat16)
            for l in [1, 4, 64] {
                let history = 1293
                let (pool, tables, lengths) = Inkling2PagedAttentionTests.layout(
                    [longSeq], history: [history], ringPages: 65, dtype: .bfloat16,
                    seed: UInt64(595 + l))
                let call = Inkling2PagedAttentionTests.call(
                    [longSeq], start: [history], l: l, tableLengths: lengths, dtype: .bfloat16)
                for kernel in [
                    Inkling2PagedAttention.Kernel.sequential,
                    Inkling2PagedAttention.Kernel.split,
                ] {
                    let classic = Inkling2DecodeSwitches.$paged8Override.withValue(false) {
                        Inkling2PagedAttentionTests.run(
                            call, pool: pool, tables: tables, proj: proj, window: 1024,
                            kernel: kernel
                        ).output
                    }
                    let paged8 = Inkling2DecodeSwitches.$paged8Override.withValue(true) {
                        Inkling2PagedAttentionTests.run(
                            call, pool: pool, tables: tables, proj: proj, window: 1024,
                            kernel: kernel
                        ).output
                    }
                    eval(classic, paged8)
                    #expect(
                        Self.bitsEqual(paged8, classic),
                        "Sliding window=1024 with history=\(history) > 1024 (\(kernel) L=\(l)) must be bit-identical to classic"
                    )
                }
            }

            for l in [64, 1024, 2048, 4096] {
                let expectsRingBias = (64 ... 1024).contains(l)
                #expect(
                    Inkling2PagedAttention.$w21RingBiasOverride.withValue(true) {
                        Inkling2PagedAttention.usesW21RingBias(
                            prefillReg8: true, b: 1, tokenMajor: true, dtype: .bfloat16,
                            qpt: 16, gqa: 3, relativeWidth: 16, extent: 1024, l: l)
                    } == expectsRingBias,
                    "w21RingBias predicate mismatch at l=\(l)")

                let (pool, tables, lengths) = Inkling2PagedAttentionTests.layout(
                    [longSeq], history: [l], ringPages: nil, dtype: .bfloat16,
                    seed: UInt64(600 + l))
                let call = Inkling2PagedAttentionTests.call(
                    [longSeq], start: [0], l: l, tableLengths: lengths, dtype: .bfloat16)

                let classic = Inkling2DecodeSwitches.$paged8Override.withValue(false) {
                    Inkling2PagedAttention.$w21RingBiasOverride.withValue(false) {
                        Inkling2PagedAttentionTests.run(
                            call, pool: pool, tables: tables, proj: proj, window: 1024,
                            kernel: .sequential
                        ).output
                    }
                }
                let fast = Inkling2DecodeSwitches.$paged8Override.withValue(true) {
                    Inkling2PagedAttention.$w21RingBiasOverride.withValue(true) {
                        Inkling2PagedAttentionTests.run(
                            call, pool: pool, tables: tables, proj: proj, window: 1024,
                            kernel: .sequential
                        ).output
                    }
                }
                eval(classic, fast)
                #expect(Self.isAllFinite(fast))
                #expect(
                    Self.bitsEqual(fast, classic),
                    "Sliding-window .sequential paged8 l=\(l) (window=1024) must be bit-identical to classic (maxDiff=\(Self.maxAbsDiff(fast, classic)))"
                )
            }

            // Part C (`DREL < 16` with `all_in == true`, e.g. `d_rel=4, rel_extent=24, qstart=22`):
            // Ensures `page_qk_bias_tmax` keeps `simdgroup_multiply_accumulate` uniform across all
            // 32 lanes when `kr >= DREL` lanes are inactive (preventing M2/paravirt MMA divergence).
            for dtype in [DType.bfloat16, .float32] {
                let dRel = 4
                let relExtent = 24
                let qh = 2
                let kvh = 1
                let hd = 64
                let qstart = 22
                let proj4 =
                    (MLXRandom.normal([dRel, relExtent], key: MLXRandom.key(641)) * 0.25)
                    .asType(dtype)
                let kSlab =
                    (MLXRandom.normal([4, kvh, 16, hd], key: MLXRandom.key(642)) * 0.25)
                    .asType(dtype)
                let vSlab =
                    (MLXRandom.normal([4, kvh, 16, hd], key: MLXRandom.key(643)) * 0.25)
                    .asType(dtype)
                let tables4 = MLXArray([Int32(0), 1, 2, 3, 0, 0, 0, 0], [1, 8])
                let fence4 = MLXArray.zeros([1], dtype: .int32)
                for l in [1, 2, 5] {
                    let q4 =
                        (MLXRandom.normal([1, l, qh, hd], key: MLXRandom.key(UInt64(644 + l)))
                        * 0.25).asType(dtype)
                    let kn4 =
                        (MLXRandom.normal([1, l, kvh, hd], key: MLXRandom.key(UInt64(654 + l)))
                        * 0.25).asType(dtype)
                    let vn4 =
                        (MLXRandom.normal([1, l, kvh, hd], key: MLXRandom.key(UInt64(664 + l)))
                        * 0.25).asType(dtype)
                    let r4 =
                        (MLXRandom.normal([1, l, qh, dRel], key: MLXRandom.key(UInt64(674 + l)))
                        * 0.25).asType(dtype)
                    let s4 =
                        (MLXRandom.normal([1, l, qh], key: MLXRandom.key(UInt64(684 + l))) * 0.25)
                        .asType(dtype)
                    eval(proj4, kSlab, vSlab, tables4, fence4, q4, kn4, vn4, r4, s4)
                    let rows4 = [
                        Inkling2PagedAttention.Row(queryStart: qstart, base: 0, tableLength: 4)
                    ]
                    let cache4 = Inkling2PagedAttention.PagedKV(
                        keys: kSlab, values: vSlab, tables: tables4, writeFence: fence4)
                    for kernel in [
                        Inkling2PagedAttention.Kernel.fused,
                        Inkling2PagedAttention.Kernel.split,
                        Inkling2PagedAttention.Kernel.sequential,
                    ] {
                        let classic4 = Inkling2DecodeSwitches.$paged8Override.withValue(false) {
                            Inkling2PagedAttention.attend(
                                queries: q4, newKeys: kn4, newValues: vn4, relativeStates: r4,
                                proj: proj4, sinks: s4, cache: cache4, rows: rows4, window: 24,
                                scale: 1.0 / Float(hd).squareRoot(), write: false,
                                layout: .tokenMajor, kernel: kernel
                            ).output
                        }
                        let paged84 = Inkling2DecodeSwitches.$paged8Override.withValue(true) {
                            Inkling2PagedAttention.attend(
                                queries: q4, newKeys: kn4, newValues: vn4, relativeStates: r4,
                                proj: proj4, sinks: s4, cache: cache4, rows: rows4, window: 24,
                                scale: 1.0 / Float(hd).squareRoot(), write: false,
                                layout: .tokenMajor, kernel: kernel
                            ).output
                        }
                        eval(classic4, paged84)
                        #expect(
                            Self.bitsEqual(paged84, classic4),
                            "DREL=4 all_in paged8 (\(dtype), \(kernel), L=\(l)) must match classic bit-for-bit"
                        )
                    }
                }
            }
        }

        @Test(
            .enabled(
                if: Inkling2PagedAttention.neuralAcceleratorsAvailable,
                "Requires Apple M5 neural accelerators (NAX) to execute the .prefill ringBias kernel"
            ))
        func w21RingBiasPrefillParityOnM5() {
            let proj = Inkling2PagedAttentionTests.makeProj(seed: 651, dtype: .bfloat16)
            eval(proj)
            let longSeq = Inkling2PagedAttentionTests.makeSequence(
                total: 4096, seed: 652, dtype: .bfloat16)
            for l in [64, 1024, 2048, 4096] {
                let (pool, tables, lengths) = Inkling2PagedAttentionTests.layout(
                    [longSeq], history: [l], ringPages: nil, dtype: .bfloat16,
                    seed: UInt64(660 + l))
                let call = Inkling2PagedAttentionTests.call(
                    [longSeq], start: [0], l: l, tableLengths: lengths, dtype: .bfloat16)
                let q = call.queries.transposed(0, 2, 1, 3).contiguous()
                let k = call.newKeys.transposed(0, 2, 1, 3).contiguous()
                let v = call.newValues.transposed(0, 2, 1, 3).contiguous()
                let r = call.states.transposed(0, 2, 1, 3).contiguous()
                let s = call.sinks.transposed(0, 2, 1).contiguous()
                let fence = MLXArray.zeros([1], dtype: .int32)

                let baseline = Inkling2PagedAttention.$w21RingBiasOverride.withValue(false) {
                    Inkling2PagedAttention.attend(
                        queries: q, newKeys: k, newValues: v, relativeStates: r, proj: proj,
                        sinks: s,
                        cache: .init(
                            keys: pool.kSlab, values: pool.vSlab, tables: tables, writeFence: fence),
                        rows: call.rows, window: 1024,
                        scale: Inkling2PagedAttentionTests.scale, write: false,
                        layout: .tokenMajor, kernel: .prefill
                    ).output
                }
                let ringBias = Inkling2PagedAttention.$w21RingBiasOverride.withValue(true) {
                    Inkling2PagedAttention.attend(
                        queries: q, newKeys: k, newValues: v, relativeStates: r, proj: proj,
                        sinks: s,
                        cache: .init(
                            keys: pool.kSlab, values: pool.vSlab, tables: tables, writeFence: fence),
                        rows: call.rows, window: 1024,
                        scale: Inkling2PagedAttentionTests.scale, write: false,
                        layout: .tokenMajor, kernel: .prefill
                    ).output
                }
                eval(baseline, ringBias)
                #expect(Self.isAllFinite(ringBias))
                #expect(
                    Self.bitsEqual(ringBias, baseline),
                    "M5 .prefill tokenMajor w21RingBias l=\(l) (window=1024) must be 0-ULP bit-identical to baseline (maxDiff=\(Self.maxAbsDiff(ringBias, baseline)))"
                )
            }
        }

        // MARK: - 4b. Default-On Served-Math Parity: attendFusedPrep, Fused Prefill OGate, LUT SwiGLU

        @Test func attendFusedPrepMatchesUnfusedOutputConvAndWrittenPages() throws {
            let queryHeads = 24
            let kvHeads = 8
            let headDim = 128
            let rel = 16
            let kvWidth = kvHeads * headDim
            let qWidth = queryHeads * headDim
            let rWidth = queryHeads * rel
            let sWidth = queryHeads
            let gWidth = qWidth
            let dynWidth = kvHeads * 4
            let proj = Inkling2PagedAttentionTests.makeProj(seed: 671, dtype: .bfloat16)
            let qScale = MLXRandom.uniform(
                low: 0.5, high: 1.5, [queryHeads, headDim], key: MLXRandom.key(672)
            ).asType(.bfloat16)
            let rScale = MLXRandom.uniform(
                low: 0.5, high: 1.5, [queryHeads, rel], key: MLXRandom.key(673)
            ).asType(.bfloat16)
            let keyStatic = (MLXRandom.normal([kvWidth, 4], key: MLXRandom.key(674)) * 0.25)
                .asType(.float32)
            let valStatic = (MLXRandom.normal([kvWidth, 4], key: MLXRandom.key(675)) * 0.25)
                .asType(.float32)
            // Matches `Inkling2Kernels.layerConstants.params(_:)` / `.tokenCount(_:)`
            // (8-element Float32 buffers; `attentionPrepKernel` reads `lp[1]` for L == 3 || 4).
            let prepParams = MLXArray([
                Float(4.0), Float(2.0), Float(1e-6), Float(128.0), Float(0.5), 0, 0, 0,
            ])
            func tokenCountParams(_ l: Int) -> MLXArray {
                MLXArray([Float(l), 0, 0, 0, 0, 0, 0, 0])
            }
            eval(proj, qScale, rScale, keyStatic, valStatic, prepParams)

            let longSeq = Inkling2PagedAttentionTests.makeSequence(
                total: 1400, seed: 676, dtype: .bfloat16)

            // Cases cover:
            // - sliding + directPrefix + shortPrefix (`qstart=259`, `window=1024`, `end <= 1024`)
            // - sliding + directSliding (`qstart=1101`, `window=1024`, `ringPages=65`, `end > 1024`)
            // - full + directPrefix + shortPrefix (`qstart=259`, `window=nil`, `isFull=true`)
            // across `L = 1...4` plus `OGATE` and `PPACK` on `L = 1...4`.
            struct CaseSpec {
                let label: String
                let isFull: Bool
                let window: Int?
                let qstart: Int
                let ringPages: Int?
            }
            let specs: [CaseSpec] = [
                .init(
                    label: "sliding-directPrefix-shortPrefix", isFull: false, window: 1024,
                    qstart: 259, ringPages: nil),
                .init(
                    label: "sliding-directSliding", isFull: false, window: 1024,
                    qstart: 1101, ringPages: 65),
                .init(
                    label: "full-directPrefix-shortPrefix", isFull: true, window: nil,
                    qstart: 259, ringPages: nil),
            ]

            let ro = qWidth
            let so = ro + rWidth
            let go = so + sWidth
            let ko = go + gWidth
            let vo = ko + kvWidth
            let kdo = vo + kvWidth
            let vdo = kdo + dynWidth

            for (specIdx, spec) in specs.enumerated() {
                let ntot = spec.isFull ? (vdo + dynWidth) : (vo + kvWidth)
                for l in 1 ... 4 {
                    let history = spec.qstart + l
                    let (basePool, tables, lengths) = Inkling2PagedAttentionTests.layout(
                        [longSeq], history: [history], ringPages: spec.ringPages, dtype: .bfloat16,
                        seed: UInt64(680 + specIdx * 10 + l))

                    // Clone slabs so fused and unfused write into independent pages.
                    let kFused = basePool.kSlab + MLXArray(0, dtype: .bfloat16)
                    let vFused = basePool.vSlab + MLXArray(0, dtype: .bfloat16)
                    let kUnfused = basePool.kSlab + MLXArray(0, dtype: .bfloat16)
                    let vUnfused = basePool.vSlab + MLXArray(0, dtype: .bfloat16)

                    let products =
                        (MLXRandom.normal(
                            [l, ntot], key: MLXRandom.key(UInt64(700 + specIdx * 10 + l)))
                        * 0.35).asType(.bfloat16)
                    let convPrev =
                        (MLXRandom.normal(
                            [1, 3, 2 * kvWidth], key: MLXRandom.key(UInt64(740 + specIdx * 10 + l)))
                        * 0.25).asType(.bfloat16)
                    eval(kFused, vFused, kUnfused, vUnfused, products, convPrev)

                    let row = Inkling2PagedAttention.Row(
                        queryStart: spec.qstart, base: 0, tableLength: lengths[0])
                    let plan = Inkling2PagedAttention.Plan(
                        rows: [row], queries: l, window: spec.window,
                        scale: Inkling2PagedAttentionTests.scale, workspace: nil)
                    let zeroFence = MLXArray.zeros([1], dtype: .int32)

                    let fusedPrep = Inkling2PagedAttention.FusedPrepInputs(
                        products: products, queryScale: qScale, relativeScale: rScale,
                        keyStatic: keyStatic, valueStatic: valStatic, convPrev: convPrev,
                        params: prepParams, ntot: ntot, ro: ro, so: so, ko: ko, vo: vo,
                        kdo: spec.isFull ? kdo : 0, vdo: spec.isFull ? vdo : 0,
                        isFull: spec.isFull, referenceRounding: true, capture: false)

                    let fusedOut = try #require(
                        Inkling2PagedAttention.$fusedAttnPrepOverride.withValue(true) {
                            Inkling2PagedAttention.attendFusedPrep(
                                prep: fusedPrep, proj: proj, queryHeads: queryHeads,
                                kvHeads: kvHeads, headDim: headDim,
                                cache: .init(
                                    keys: kFused, values: vFused, tables: tables,
                                    writeFence: zeroFence),
                                plan: plan, write: true)
                        }, "\(spec.label) L=\(l) must execute attendFusedPrep")

                    // Unfused reference: `attentionPrepKernel` + `Inkling2PagedAttention.attend`.
                    let positions = MLXArray(
                        (0 ..< l).map { Int32(spec.qstart + $0) }, [1, l])
                    let tokensParams = tokenCountParams(l)
                    let keyPrev = convPrev[0..., 0..., ..<kvWidth].contiguous()
                    let valPrev = convPrev[0..., 0..., kvWidth...].contiguous()
                    let prepared = Inkling2Kernels.attentionPrepKernel(
                        [
                            products, qScale, rScale, keyStatic, valStatic, keyPrev, valPrev,
                            positions, prepParams, tokensParams, Inkling2Kernels.liveRowsScalar(),
                        ],
                        template: [
                            ("T", DType.bfloat16), ("HEADS", queryHeads), ("KVH", kvHeads),
                            ("D", headDim), ("DR", rel), ("NTOT", ntot), ("QO", 0), ("RO", ro),
                            ("SO", so), ("KO", ko), ("VO", vo),
                            ("KDO", spec.isFull ? kdo : 0), ("VDO", spec.isFull ? vdo : 0),
                            ("LC", l == 1 ? 1 : 0), ("FULL", spec.isFull), ("KS", 4),
                            ("RR", true), ("CAP", false),
                        ],
                        grid: (32, queryHeads + 2 * kvHeads + (queryHeads + 1) / 2, l),
                        threadGroup: (32, 1, 1),
                        outputShapes: [
                            [l, queryHeads, headDim], [l, kvHeads, headDim], [l, kvHeads, headDim],
                            [l, queryHeads, rel], [l, queryHeads], [1, 3, 2 * kvWidth],
                        ],
                        outputDTypes: [
                            .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16,
                        ])
                    let unfusedOut = Inkling2PagedAttention.attend(
                        queries: prepared[0].reshaped(1, l, queryHeads, headDim),
                        newKeys: prepared[1].reshaped(1, l, kvHeads, headDim),
                        newValues: prepared[2].reshaped(1, l, kvHeads, headDim),
                        relativeStates: prepared[3].reshaped(1, l, queryHeads, rel),
                        proj: proj,
                        sinks: prepared[4].reshaped(1, l, queryHeads),
                        cache: .init(
                            keys: kUnfused, values: vUnfused, tables: tables, writeFence: zeroFence),
                        plan: plan, write: true, layout: .tokenMajor, kernel: .fused)
                    eval(
                        fusedOut.output, fusedOut.convState, fusedOut.writeFence,
                        unfusedOut.output, prepared[5], unfusedOut.writeFence)

                    #expect(
                        Self.bitsEqual(fusedOut.output, unfusedOut.output),
                        "\(spec.label) L=\(l): attendFusedPrep output must match unfused attentionPrepKernel + attend bit-for-bit"
                    )
                    #expect(
                        Self.bitsEqual(fusedOut.convState, prepared[5]),
                        "\(spec.label) L=\(l): attendFusedPrep convState must match unfused attentionPrepKernel bit-for-bit"
                    )
                    #expect(
                        Self.bitsEqual(kFused, kUnfused),
                        "\(spec.label) L=\(l): attendFusedPrep written K pages must match unfused bit-for-bit"
                    )
                    #expect(
                        Self.bitsEqual(vFused, vUnfused),
                        "\(spec.label) L=\(l): attendFusedPrep written V pages must match unfused bit-for-bit"
                    )

                    // Exercise `OGATE` and `PPACK` epilogues on the same inputs.
                    let kGate = basePool.kSlab + MLXArray(0, dtype: .bfloat16)
                    let vGate = basePool.vSlab + MLXArray(0, dtype: .bfloat16)
                    let kPack = basePool.kSlab + MLXArray(0, dtype: .bfloat16)
                    let vPack = basePool.vSlab + MLXArray(0, dtype: .bfloat16)
                    eval(kGate, vGate, kPack, vPack)

                    var gatePrep = fusedPrep
                    gatePrep.gateOffset = go
                    let gatedOut = try #require(
                        Inkling2PagedAttention.$fusedAttnPrepOverride.withValue(true) {
                            Inkling2PagedAttention.attendFusedPrep(
                                prep: gatePrep, proj: proj, queryHeads: queryHeads,
                                kvHeads: kvHeads, headDim: headDim,
                                cache: .init(
                                    keys: kGate, values: vGate, tables: tables,
                                    writeFence: zeroFence),
                                plan: plan, write: true)
                        })
                    #expect(gatedOut.outputGateApplied && !gatedOut.oProjPrepacked)
                    let gateSlice = products[0..., go ..< (go + gWidth)].reshaped(1, l, qWidth)
                        .contiguous()
                    let expectedGated = try #require(
                        Inkling2StageFusion.outputGate(unfusedOut.output, gate: gateSlice))
                    eval(gatedOut.output, gatedOut.writeFence, expectedGated)
                    #expect(
                        Self.bitsEqual(gatedOut.output, expectedGated),
                        "\(spec.label) L=\(l): OGATE epilogue must match unfused outputGate bit-for-bit"
                    )

                    var packPrep = gatePrep
                    packPrep.prepackOProj = true
                    let packedOut = try #require(
                        Inkling2PagedAttention.$fusedAttnPrepOverride.withValue(true) {
                            Inkling2PagedAttention.attendFusedPrep(
                                prep: packPrep, proj: proj, queryHeads: queryHeads,
                                kvHeads: kvHeads, headDim: headDim,
                                cache: .init(
                                    keys: kPack, values: vPack, tables: tables,
                                    writeFence: zeroFence),
                                plan: plan, write: true)
                        })
                    #expect(packedOut.outputGateApplied && packedOut.oProjPrepacked)
                    eval(packedOut.output, packedOut.writeFence)
                    let packedU16 = packedOut.output.view(dtype: .uint16).asArray(UInt16.self)
                    let gatedU16 = gatedOut.output.view(dtype: .uint16).asArray(UInt16.self)
                    #expect(packedU16.count == 4 * qWidth)
                    for r in 0 ..< 4 {
                        let srcRow = min(r, l - 1)
                        let rowPairOffset = (r >> 1) * 2 * qWidth + (r & 1)
                        for col in 0 ..< qWidth {
                            let pos = (col & ~7) + ((col & 1) << 2) + ((col >> 1) & 3)
                            let got = packedU16[2 * pos + rowPairOffset]
                            let want = gatedU16[srcRow * qWidth + col]
                            if got != want {
                                Issue.record(
                                    "\(spec.label) L=\(l) PPACK mismatch at r=\(r) col=\(col): got=\(got) want=\(want)"
                                )
                                break
                            }
                        }
                    }
                }
            }

            // Also verify lazy fallback AND end-to-end bit parity on `Inkling2KernelAttentionCore.attendFusedPrep`:
            // when the fused prep happy path succeeds on non-zero KV & conv states, the unfused `fallback`
            // closure must NOT be invoked and output + convState must match unfused `attentionPrepKernel` + `attend`.
            do {
                let kind = CBv2LayerKind(
                    attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: queryHeads,
                    modelLayerIndex: 0)
                let poolConfig = PagedKVPoolConfig(
                    capacityBytes: 32 << 20, dtype: .bfloat16, maxPrefillChunk: 32,
                    nominalMaxSequenceLength: 256, segmentSizeBytes: 1 << 20,
                    layerDTypes: [.bfloat16])
                let poolFused = try PagedKVBackend(layerKinds: [kind], config: poolConfig)
                let poolRef = try PagedKVBackend(layerKinds: [kind], config: poolConfig)
                let seqFused = try #require(
                    try poolFused.makeSequenceState(
                        layerKinds: [kind], promptLength: 8, maxLength: 64
                    ).first ?? nil)
                let seqRef = try #require(
                    try poolRef.makeSequenceState(
                        layerKinds: [kind], promptLength: 8, maxLength: 64
                    ).first ?? nil)
                let cacheFused = poolFused.makeLayerCaches()[0]
                let cacheRef = poolRef.makeLayerCaches()[0]
                cacheFused.setRows([seqFused])
                cacheRef.setRows([seqRef])
                defer {
                    poolFused.release([seqFused])
                    poolRef.release([seqRef])
                }

                // Seed 8 non-zero prompt tokens + non-zero conv state so attention & conv are non-trivial.
                let seedK =
                    (MLXRandom.normal([1, kvHeads, 8, headDim], key: MLXRandom.key(797))
                    * 0.25).asType(.bfloat16)
                let seedV =
                    (MLXRandom.normal([1, kvHeads, 8, headDim], key: MLXRandom.key(798))
                    * 0.25).asType(.bfloat16)
                let ntotFull = vdo + dynWidth
                let prod1 = (MLXRandom.normal([1, ntotFull], key: MLXRandom.key(799)) * 0.25)
                    .asType(.bfloat16)
                let conv1 = (MLXRandom.normal([1, 3, 2 * kvWidth], key: MLXRandom.key(800)) * 0.25)
                    .asType(.bfloat16)
                eval(seedK, seedV, prod1, conv1)
                _ = seqFused.update(keys: seedK, values: seedV)
                _ = seqRef.update(keys: seedK, values: seedV)

                func runUnfusedPrepInputs() -> (
                    inputs: Inkling2AttentionInputs, convState: MLXArray
                ) {
                    let pos = MLXArray([Int32(8)], [1, 1])
                    let tokensParams = tokenCountParams(1)
                    let keyPrev = conv1[0..., 0..., ..<kvWidth].contiguous()
                    let valPrev = conv1[0..., 0..., kvWidth...].contiguous()
                    let prepared = Inkling2Kernels.attentionPrepKernel(
                        [
                            prod1, qScale, rScale, keyStatic, valStatic, keyPrev, valPrev,
                            pos, prepParams, tokensParams, Inkling2Kernels.liveRowsScalar(),
                        ],
                        template: [
                            ("T", DType.bfloat16), ("HEADS", queryHeads), ("KVH", kvHeads),
                            ("D", headDim), ("DR", rel), ("NTOT", ntotFull), ("QO", 0), ("RO", ro),
                            ("SO", so), ("KO", ko), ("VO", vo), ("KDO", kdo), ("VDO", vdo),
                            ("LC", 1), ("FULL", true), ("KS", 4), ("RR", true), ("CAP", false),
                        ],
                        grid: (32, queryHeads + 2 * kvHeads + (queryHeads + 1) / 2, 1),
                        threadGroup: (32, 1, 1),
                        outputShapes: [
                            [1, queryHeads, headDim], [1, kvHeads, headDim], [1, kvHeads, headDim],
                            [1, queryHeads, rel], [1, queryHeads], [1, 3, 2 * kvWidth],
                        ],
                        outputDTypes: [
                            .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16,
                        ])
                    let relStates = prepared[3].reshaped(1, 1, queryHeads, rel)
                    let inputs = Inkling2AttentionInputs(
                        queries: prepared[0].reshaped(1, 1, queryHeads, headDim).transposed(
                            0, 2, 1, 3),
                        keys: prepared[1].reshaped(1, 1, kvHeads, headDim).transposed(0, 2, 1, 3),
                        values: prepared[2].reshaped(1, 1, kvHeads, headDim).transposed(0, 2, 1, 3),
                        relativeLogits: matmul(relStates, proj).transposed(0, 2, 1, 3),
                        relativeStates: relStates,
                        relativeProjection: proj,
                        sinks: prepared[4].reshaped(1, 1, queryHeads).transposed(0, 2, 1),
                        positions: pos,
                        window: nil,
                        scale: Inkling2PagedAttentionTests.scale,
                        isPrefill: false)
                    return (inputs, prepared[5])
                }

                let core = Inkling2KernelAttentionCore()
                var fallbackCalls = 0
                let res = Inkling2PagedAttention.$fusedAttnPrepOverride.withValue(true) {
                    core.attendFusedPrep(
                        slot: 0, cache: cacheFused, batch: 1, queries: 1, queryHeads: queryHeads,
                        kvHeads: kvHeads, headDim: headDim, dtype: .bfloat16, window: nil,
                        scale: Inkling2PagedAttentionTests.scale, relativeProjection: proj,
                        prep: Inkling2PagedAttention.FusedPrepInputs(
                            products: prod1, queryScale: qScale, relativeScale: rScale,
                            keyStatic: keyStatic, valueStatic: valStatic, convPrev: conv1,
                            params: prepParams, ntot: ntotFull, ro: ro, so: so, ko: ko, vo: vo,
                            kdo: kdo, vdo: vdo, isFull: true, referenceRounding: true,
                            capture: false),
                        fallback: {
                            fallbackCalls += 1
                            return runUnfusedPrepInputs()
                        })
                }
                let refPrep = runUnfusedPrepInputs()
                let refOut = core.attend(slot: 0, cache: cacheRef, rowOffsets: [8], refPrep.inputs)
                eval(res.output, res.convState, refOut, refPrep.convState)
                #expect(fallbackCalls == 0)
                #expect(
                    Self.bitsEqual(res.output, refOut),
                    "End-to-end Inkling2KernelAttentionCore.attendFusedPrep output must match unfused core.attend bit-for-bit"
                )
                #expect(
                    Self.bitsEqual(res.convState, refPrep.convState),
                    "End-to-end Inkling2KernelAttentionCore.attendFusedPrep convState must match unfused attentionPrepKernel bit-for-bit"
                )
            }
        }

        @Test func prefillOutputGateFusedEpilogueMatchesUnfusedOnSequential() throws {
            let proj = Inkling2PagedAttentionTests.makeProj(seed: 691, dtype: .bfloat16)
            let seq = Inkling2PagedAttentionTests.makeSequence(
                total: 512, seed: 692, dtype: .bfloat16)
            eval(proj)

            let qWidth = Inkling2PagedAttentionTests.qh * Inkling2PagedAttentionTests.d
            for window: Int? in [1024, nil] {
                for l in [64, 128] {
                    let qstart = 135
                    let (pool, tables, lengths) = Inkling2PagedAttentionTests.layout(
                        [seq], history: [qstart], ringPages: nil, dtype: .bfloat16,
                        seed: UInt64(693 + l + (window ?? 0)))
                    let call = Inkling2PagedAttentionTests.call(
                        [seq], start: [qstart], l: l, tableLengths: lengths, dtype: .bfloat16)
                    let og =
                        (MLXRandom.normal([1, l, qWidth], key: MLXRandom.key(UInt64(695 + l)))
                        * 0.5).asType(.bfloat16)
                    let q = call.queries.transposed(0, 2, 1, 3).contiguous()
                    let k = call.newKeys.transposed(0, 2, 1, 3).contiguous()
                    let v = call.newValues.transposed(0, 2, 1, 3).contiguous()
                    let r = call.states.transposed(0, 2, 1, 3).contiguous()
                    let s = call.sinks.transposed(0, 2, 1).contiguous()
                    let fence = MLXArray.zeros([1], dtype: .int32)
                    eval(og, q, k, v, r, s)

                    for paged8 in [true, false] {
                        let (fused, unfused) = Inkling2DecodeSwitches.$paged8Override.withValue(
                            paged8
                        ) {
                            let f = Inkling2PagedAttention.attend(
                                queries: q, newKeys: k, newValues: v, relativeStates: r,
                                proj: proj, sinks: s,
                                cache: .init(
                                    keys: pool.kSlab, values: pool.vSlab, tables: tables,
                                    writeFence: fence),
                                rows: call.rows, window: window,
                                scale: Inkling2PagedAttentionTests.scale, write: false,
                                layout: .tokenMajor, kernel: .sequential, outputGate: og)
                            let u = Inkling2PagedAttention.attend(
                                queries: q, newKeys: k, newValues: v, relativeStates: r,
                                proj: proj, sinks: s,
                                cache: .init(
                                    keys: pool.kSlab, values: pool.vSlab, tables: tables,
                                    writeFence: fence),
                                rows: call.rows, window: window,
                                scale: Inkling2PagedAttentionTests.scale, write: false,
                                layout: .tokenMajor, kernel: .sequential, outputGate: nil)
                            return (f, u)
                        }
                        #expect(fused.outputGateApplied)
                        #expect(!unfused.outputGateApplied)
                        let unfusedGated = try #require(
                            Inkling2StageFusion.outputGate(unfused.output, gate: og))
                        eval(fused.output, unfusedGated)
                        #expect(
                            Self.bitsEqual(fused.output, unfusedGated),
                            "Fused .sequential output-gate epilogue (paged8=\(paged8), window=\(String(describing: window)), l=\(l)) must match Inkling2StageFusion.outputGate bit-for-bit"
                        )
                    }
                }
            }
        }

        @Test func lutSwiGLUExpertActivationMatchesCompiledGraphBitForBit() {
            // 0. Default-OFF verification: when `DARKBLOOM_INKLING2_LUT_SWIGLU` is off,
            // calling `expertActivation` on BF16 must NOT allocate any 65,536-entry LUT.
            Inkling2Fused.invalidateLUTs()
            #expect(Inkling2Fused.cachedLUTCount == 0)
            let probeBF16 = (MLXRandom.normal([4, 64], key: MLXRandom.key(698)) * 1.5)
                .asType(.bfloat16)
            let offOut = Inkling2Fused.$lutSwiGLUOverride.withValue(false) {
                Inkling2Fused.expertActivation(
                    probeBF16, gateCap: 4.0, upCap: 25.0, dtype: .bfloat16)
            }
            eval(offOut)
            #expect(Inkling2Fused.cachedLUTCount == 0)

            // 1. Exhaustive sweep over all non-NaN BF16 bit patterns (0x0000...0xFFFF excluding NaN).
            var nonNanBits: [UInt16] = []
            nonNanBits.reserveCapacity(65_536)
            for bits in UInt16.min ... UInt16.max {
                let exp = (bits >> 7) & 0xFF
                let mant = bits & 0x7F
                if exp == 0xFF && mant != 0 { continue }  // exclude NaN
                nonNanBits.append(bits)
            }
            if nonNanBits.count % 2 != 0 { nonNanBits.append(0) }
            // Pair each bit pattern with a shifted partner so both gate and up hit every value.
            var interleaved = [UInt16](repeating: 0, count: nonNanBits.count * 2)
            let count = nonNanBits.count
            for i in 0 ..< count {
                interleaved[2 * i] = nonNanBits[i]
                interleaved[2 * i + 1] = nonNanBits[(i * 257 + 13) % count]
            }
            let sweepBF16 = MLXArray(interleaved, [count, 2]).view(dtype: .bfloat16)
            // Opt in to the LUT path via TaskLocal override; FP32 input exercises the compiled `act:` graph.
            let lutSweep = Inkling2Fused.$lutSwiGLUOverride.withValue(true) {
                Inkling2Fused.expertActivation(
                    sweepBF16, gateCap: 4.0, upCap: 25.0, dtype: .bfloat16)
            }
            let graphSweep = Inkling2Fused.$lutSwiGLUOverride.withValue(false) {
                Inkling2Fused.expertActivation(
                    sweepBF16, gateCap: 4.0, upCap: 25.0, dtype: .bfloat16)
            }
            eval(lutSweep, graphSweep)
            #expect(Inkling2Fused.cachedLUTCount == 1)
            #expect(
                Self.bitsEqual(lutSweep, graphSweep),
                "LUT SwiGLU expertActivation must match compiled act: graph bit-for-bit across all non-NaN BF16 bit patterns"
            )

            // 2. Production intermediate shape `[16, 2304]` with random Gaussian activations.
            let randBF16 = (MLXRandom.normal([16, 2304], key: MLXRandom.key(699)) * 3.0)
                .asType(.bfloat16)
            let lutRand = Inkling2Fused.$lutSwiGLUOverride.withValue(true) {
                Inkling2Fused.expertActivation(
                    randBF16, gateCap: 4.0, upCap: 25.0, dtype: .bfloat16)
            }
            let graphRand = Inkling2Fused.$lutSwiGLUOverride.withValue(false) {
                Inkling2Fused.expertActivation(
                    randBF16, gateCap: 4.0, upCap: 25.0, dtype: .bfloat16)
            }
            eval(lutRand, graphRand)
            #expect(
                Self.bitsEqual(lutRand, graphRand),
                "LUT SwiGLU expertActivation must match compiled act: graph bit-for-bit on production [16, 2304] BF16 inputs"
            )

            // 3. Eviction clears LUT cache completely.
            Inkling2Fused.invalidateLUTs()
            #expect(Inkling2Fused.cachedLUTCount == 0)
        }

        // MARK: - 5. Fused Layer Parity at Production hidden = 2304, B = 1 & B = 2

        @Test func fusedLayerParityAtProductionHidden2304Batch1And2() throws {
            let model = try Self.makeProductionGeometryModel(
                hiddenLayers: 4, coreStart: 1, coreEnd: 3, passes: 2, experts: 16, topK: 8,
                seed: 701)
            // Separate synthetic router biases slightly so top-8 routing on random Gaussian
            // weights does not flip across an arbitrary 1-ULP tie at later loop visits.
            let separatedBias = MLXArray((0 ..< 16).map { Float($0) * 0.25 })
            for layer in model.model.layers {
                layer.mlp.router.update(
                    parameters: ModuleParameters.unflattened([("bias", separatedBias)]))
            }
            defer { model.invalidateDecodeProjections() }
            try model.prepare()

            for (b, l) in [(1, 1), (1, 2), (2, 1)] {
                let ids = MLXArray(
                    (0 ..< b * l).map { Int32(($0 * 17 + 5) % 128) }, [b, l])
                let emb = model.scaledInputEmbeddings(ids)
                eval(emb)

                let pos = MLXArray((0 ..< l).map { Int32($0) }, [1, l])
                func run(_ fused: Bool, _ codec: Bool) -> (MLXArray, [Int: MLXArray], Int) {
                    var visits: [Int: MLXArray] = [:]
                    let fusedHits = OSAllocatedUnfairLock(initialState: 0)
                    let h = Inkling2RowExact.$active.withValue(true) {
                        Inkling2Kernels.$fusedLayerOverride.withValue(fused) {
                            Inkling2DecodeSwitches.$losslessCodecOverride.withValue(codec) {
                                Inkling2Kernels.$decoderLayerInvocationHook.withValue({
                                    fusedHits.withLock { $0 += 1 }
                                }) {
                                    model.model(
                                        embeddings: emb,
                                        state: Inkling2FullSequenceState(length: l, positions: pos),
                                        visitOutput: { visits[$0] = $1 }
                                    ).hidden
                                }
                            }
                        }
                    }
                    eval(h)
                    return (h, visits, fusedHits.withLock { $0 })
                }
                let (refOut, refVisits, refHits) = run(false, false)
                let (fusedNoCodec, _, fusedNoCodecHits) = run(true, false)
                let (fusedOut, fusedVisits, fusedCodecHits) = run(true, true)

                #expect(refHits == 0, "Module-graph reference must not invoke fused decoderLayer")
                #expect(
                    fusedNoCodecHits == 6,
                    "Fused raw path must execute Inkling2Kernels.decoderLayer on all 6 visits at B=\(b) L=\(l) (got \(fusedNoCodecHits))"
                )
                #expect(
                    fusedCodecHits == 6,
                    "Fused codec path must execute Inkling2Kernels.decoderLayer on all 6 visits at B=\(b) L=\(l) (got \(fusedCodecHits))"
                )

                #expect(Self.isAllFinite(fusedOut))
                // Lossless codec path inside the fused layer must be 0-ULP bit-identical to fused raw.
                #expect(
                    Self.bitsEqual(fusedOut, fusedNoCodec),
                    "Fused layer with lossless codec must be 0-ULP bit-identical to fused raw at B=\(b) L=\(l)"
                )

                let v0Ref = refVisits[0]!.asType(.float32).reshaped(-1)
                let v0Fused = fusedVisits[0]!.asType(.float32).reshaped(-1)
                let v0Cos =
                    ((v0Ref * v0Fused).sum()
                    / sqrt((v0Ref * v0Ref).sum() * (v0Fused * v0Fused).sum())).item(Float.self)
                #expect(
                    v0Cos >= 0.99999,
                    "Single-visit fused layer cosine at hidden=2304 B=\(b) L=\(l) was \(v0Cos)")

                let rf = refOut.asType(.float32).reshaped(-1)
                let ff = fusedOut.asType(.float32).reshaped(-1)
                let cos = ((rf * ff).sum() / sqrt((rf * rf).sum() * (ff * ff).sum())).item(
                    Float.self)
                #expect(
                    cos >= 0.9995,
                    "6-visit fused layer parity at hidden=2304 B=\(b) L=\(l) cos=\(cos)")
            }
        }

        // MARK: - 6. Tenant Isolation (`prevExpertIdsBySlot`/`lastExpertIds`) & Non-Vacuous Cache Eviction

        @Test func tenantIsolationPrevExpertIdsAndNonVacuousCacheEviction() throws {
            let model = try Self.makeProductionGeometryModel(
                hiddenLayers: 2, coreStart: 1, coreEnd: 2, passes: 2, experts: 16, topK: 8,
                seed: 801)
            defer { model.invalidateDecodeProjections() }

            // Install quantized NVFP4 (layer 0) and MXFP8 (layer 1) expert banks so ALL codec caches populate.
            let l0 = model.model.layers[0]
            l0.mlp.experts.install(format: .nvfp4)
            let nvUpW = Inkling2ExpertKernelTests.randomWords([16, 2304, 2304 / 8], seed: 810)
            let nvUpS = Self.makeMixedNVFP4Scales(
                experts: 16, rows: 2304, sCount: 2304 / 16,
                narrowExperts: 8, pooledExperts: 6, seed: 811)
            let nvUpG = MLXRandom.uniform(low: 0.5, high: 2.0, [16], key: MLXRandom.key(812))
            let nvDnW = Inkling2ExpertKernelTests.randomWords([16, 2304, 1152 / 8], seed: 813)
            let nvDnS = Inkling2ExpertKernelTests.uniformInts(
                [16, 2304, 1152 / 16], 70, 89, seed: 814
            )
            .asType(.uint8)
            let nvDnG = MLXRandom.uniform(low: 0.5, high: 2.0, [16], key: MLXRandom.key(815))
            try l0.mlp.experts.gateUp.update(
                parameters: ModuleParameters.unflattened([
                    ("weight", nvUpW), ("scales", nvUpS), ("global_scale", nvUpG),
                ]), verify: [.all])
            try l0.mlp.experts.down.update(
                parameters: ModuleParameters.unflattened([
                    ("weight", nvDnW), ("scales", nvDnS), ("global_scale", nvDnG),
                ]), verify: [.all])

            let l1 = model.model.layers[1]
            l1.mlp.experts.install(format: .mxfp8)
            let mxUpW = Self.makeMixedPlaneMXFP8Weights(
                experts: 16, rows: 2304, wordsPerRow: 2304 / 4, seed: 820)
            let mxUpS = Inkling2ExpertKernelTests.uniformInts(
                [16, 2304, 2304 / 32], 120, 127, seed: 821
            )
            .asType(.uint8)
            let mxDnW = Self.makeMixedPlaneMXFP8Weights(
                experts: 16, rows: 2304, wordsPerRow: 1152 / 4, seed: 822)
            let mxDnS = Inkling2ExpertKernelTests.uniformInts(
                [16, 2304, 1152 / 32], 120, 127, seed: 823
            )
            .asType(.uint8)
            try l1.mlp.experts.gateUp.update(
                parameters: ModuleParameters.unflattened([("weight", mxUpW), ("scales", mxUpS)]),
                verify: [.all])
            try l1.mlp.experts.down.update(
                parameters: ModuleParameters.unflattened([("weight", mxDnW), ("scales", mxDnS)]),
                verify: [.all])

            // Keep router weight FP32 (with exact BF16 values) so `Inkling2Kernels.halfCopies` populates.
            let fp32RouterW = l0.mlp.router.weight.asType(.float32)
            try l0.mlp.router.update(
                parameters: ModuleParameters.unflattened([("weight", fp32RouterW)]),
                verify: [.noUnusedKeys])
            eval(nvUpW, nvUpS, nvUpG, nvDnW, nvDnS, nvDnG, mxUpW, mxUpS, mxDnW, mxDnS, fp32RouterW)

            // Part A: Tenant isolation on `PreparedLayer` routing hints (`prevExpertIdsBySlot` / `lastExpertIds`).
            let prep = try #require(
                Inkling2Kernels.prepareLayer(l0, dtype: .bfloat16, hidden: 2304))
            let dummyIdsA = MLXArray([UInt32(1), 2, 3, 4, 5, 6, 7, 8], [1, 8])
            let live = Inkling2Kernels.liveRowsScalar()
            eval(dummyIdsA, live)

            let tenantA = StubSequenceKV(offset: 10)
            let tenantB = StubSequenceKV(offset: 10)
            let step1Hint = Inkling2Kernels.StepContext.PassRoutingHint()
            let scopeA0 = Inkling2Kernels.PreparedLayer.ExpertSlotScope(
                sequence: tenantA, sequenceID: ObjectIdentifier(tenantA), slot: 0, offset: 10,
                length: 1)
            prep.recordExpertIds(dummyIdsA, liveRows: live, scope: scopeA0, stepHint: step1Hint)
            #expect(prep.recordedExpertIdCount == 1)

            // Same tenant, monotonic next step (offset 11): hits its own routing hint.
            let scopeA1 = Inkling2Kernels.PreparedLayer.ExpertSlotScope(
                sequence: tenantA, sequenceID: ObjectIdentifier(tenantA), slot: 0, offset: 11,
                length: 1)
            #expect(
                prep.predictedExpertIds(scope: scopeA1, preferPrevPass: false, stepHint: nil)
                    != nil)

            // Different tenant in the exact same slot 0: ZERO cross-tenant leakage.
            let scopeB1 = Inkling2Kernels.PreparedLayer.ExpertSlotScope(
                sequence: tenantB, sequenceID: ObjectIdentifier(tenantB), slot: 0, offset: 11,
                length: 1)
            let step2Hint = Inkling2Kernels.StepContext.PassRoutingHint()
            #expect(
                prep.predictedExpertIds(scope: scopeB1, preferPrevPass: false, stepHint: step2Hint)
                    == nil)
            #expect(
                prep.predictedExpertIds(scope: scopeB1, preferPrevPass: true, stepHint: step2Hint)
                    == nil, "Intra-step PassRoutingHint must never cross separate steps or tenants")

            // Prefix-checkpoint rewind / rollback on Tenant A (offset drops to 4 <= 10): evicts stale entry.
            let scopeARewind = Inkling2Kernels.PreparedLayer.ExpertSlotScope(
                sequence: tenantA, sequenceID: ObjectIdentifier(tenantA), slot: 0, offset: 4,
                length: 1)
            #expect(
                prep.predictedExpertIds(scope: scopeARewind, preferPrevPass: false, stepHint: nil)
                    == nil)
            #expect(prep.recordedExpertIdCount == 0)

            // Per-sequence eviction on single-sequence prefill: clearing Tenant A must preserve
            // concurrent Tenant B's decode routing hint.
            prep.recordExpertIds(dummyIdsA, liveRows: live, scope: scopeA0, stepHint: nil)
            let scopeB0 = Inkling2Kernels.PreparedLayer.ExpertSlotScope(
                sequence: tenantB, sequenceID: ObjectIdentifier(tenantB), slot: 0, offset: 10,
                length: 1)
            prep.recordExpertIds(dummyIdsA, liveRows: live, scope: scopeB0, stepHint: nil)
            #expect(prep.recordedExpertIdCount == 2)
            prep.clearExpertIds(for: tenantA)
            #expect(prep.recordedExpertIdCount == 1)
            #expect(
                prep.predictedExpertIds(scope: scopeA1, preferPrevPass: false, stepHint: nil)
                    == nil)
            #expect(
                prep.predictedExpertIds(scope: scopeB1, preferPrevPass: false, stepHint: nil)
                    != nil,
                "Per-sequence prefill eviction must preserve concurrent decode slot hints")
            prep.clearExpertIds(for: tenantB)
            #expect(prep.recordedExpertIdCount == 0)

            // Request teardown / slot release: deallocating a sequence auto-prunes its entry.
            do {
                let tenantC = StubSequenceKV(offset: 20)
                let scopeC = Inkling2Kernels.PreparedLayer.ExpertSlotScope(
                    sequence: tenantC, sequenceID: ObjectIdentifier(tenantC), slot: 2, offset: 20,
                    length: 1)
                prep.recordExpertIds(dummyIdsA, liveRows: live, scope: scopeC, stepHint: nil)
                #expect(prep.recordedExpertIdCount == 1)
            }
            #expect(
                prep.recordedExpertIdCount == 0,
                "Deallocated sequence must auto-prune from prevExpertIdsBySlot")

            let projWeights = Inkling2BytesProjection.modelWeights(
                model.model, lmHead: model.lmHead.weight)

            // Part B0: Default-off verification — with `DARKBLOOM_INKLING2_LOSSLESS_CODEC` off,
            // `model.prepare()` must leave ALL codec caches completely empty (0 B extra residency).
            try Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                try model.prepare()
            }
            let offBytes = Inkling2BytesProjection.cachedEntryCounts(for: projWeights)
            #expect(offBytes.codes == 0 && offBytes.banks == 0)
            #expect(
                Inkling2NVFP4Scales5.cachedEntryCount(for: [nvUpS, nvDnS, mxUpS, mxDnS]) == 0)
            #expect(Inkling2ExpertWeightTiles.cachedEntryCount(for: [nvUpW, nvDnW]) == 0)
            #expect(Inkling2MXPlane.cachedEntryCount(for: [mxUpW, mxDnW]) == 0)

            // Part B1: Explicit opt-in codec warmup + non-vacuous eviction on `invalidateDecodeProjections()`.
            let xLm = (MLXRandom.normal([1, 2304], key: MLXRandom.key(899)) * 0.1)
                .asType(.bfloat16)
            eval(xLm)
            try Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                try model.prepare()
                _ = Inkling2BytesProjection.segmentedProduct(
                    [xLm], [Inkling2Kernels.Segment(input: 0, weight: model.lmHead.weight)],
                    outType: .bfloat16)
            }
            _ = Inkling2Kernels.halfCopiesForRouter(l0.mlp.router.weight)

            let beforeBytes = Inkling2BytesProjection.cachedEntryCounts(for: projWeights)
            let beforeScales = Inkling2NVFP4Scales5.cachedEntryCount(
                for: [nvUpS, nvDnS, mxUpS, mxDnS])
            let beforeTiles = Inkling2ExpertWeightTiles.cachedEntryCount(for: [nvUpW, nvDnW])
            let beforeMXPlane = Inkling2MXPlane.cachedEntryCount(for: [mxUpW, mxDnW])
            let beforeHalf = Inkling2Kernels.cachedHalfCopyCount(for: [l0.mlp.router.weight])

            // Assert every cache is genuinely populated before eviction (non-vacuous!).
            #expect(beforeBytes.codes > 0 || beforeBytes.banks > 0)
            #expect(beforeScales == 4)
            #expect(beforeTiles == 2)
            #expect(beforeMXPlane == 2)
            #expect(beforeHalf == 1)

            model.invalidateDecodeProjections()

            let afterBytes = Inkling2BytesProjection.cachedEntryCounts(for: projWeights)
            let afterScales = Inkling2NVFP4Scales5.cachedEntryCount(
                for: [nvUpS, nvDnS, mxUpS, mxDnS])
            let afterTiles = Inkling2ExpertWeightTiles.cachedEntryCount(for: [nvUpW, nvDnW])
            let afterMXPlane = Inkling2MXPlane.cachedEntryCount(for: [mxUpW, mxDnW])
            let afterHalf = Inkling2Kernels.cachedHalfCopyCount(for: [l0.mlp.router.weight])

            #expect(afterBytes.codes == 0 && afterBytes.banks == 0)
            #expect(afterScales == 0)
            #expect(afterTiles == 0)
            #expect(afterMXPlane == 0)
            #expect(afterHalf == 0)
        }

        // MARK: - 7. Automatic `deinit` Cache Eviction & `expertSlotScope` Batch Guard (`b > 1` -> `nil`)

        @Test func modelDeinitEvictsCodecCachesAndBatchGt1DisablesExpertSlotScope() throws {
            var projWeights: [MLXArray] = []
            var scaleArrays: [MLXArray] = []
            var nvWeights: [MLXArray] = []
            var mxWeights: [MLXArray] = []
            var routerWeights: [MLXArray] = []

            // Scope the model lifetime without calling `invalidateDecodeProjections()` manually:
            // dropping `model` must trigger `Inkling2Model.deinit` and `Inkling2TextModel.deinit`
            // to evict every codec cache entry.
            do {
                let model = try Self.makeProductionGeometryModel(
                    hiddenLayers: 2, coreStart: 1, coreEnd: 2, passes: 2, experts: 16, topK: 8,
                    seed: 901)

                // Verify `StepContext.expertSlotScope` returns non-nil for `b == 1` and `nil` for `b == 2`.
                let cfg = model.model.configuration
                let layerKinds = model.cbv2LayerKinds
                let core = Inkling2KernelAttentionCore()
                let seqA = StubSequenceKV(offset: 12)
                let seqB = StubSequenceKV(offset: 14)

                let reqStateSingle = try CBv2RecurrentRequestState(
                    spec: model.cbv2RecurrentStateSpec)
                let reqStateBatch0 = try CBv2RecurrentRequestState(
                    spec: model.cbv2RecurrentStateSpec)
                let reqStateBatch1 = try CBv2RecurrentRequestState(
                    spec: model.cbv2RecurrentStateSpec)

                let singleCaches: [any CBv2AttendingLayerCache] = layerKinds.enumerated().map {
                    StubAttendingLayerCache(layerIndex: $0.offset, kind: $0.element, rows: [seqA])
                }
                let singleState = Inkling2EngineStepState(
                    configuration: cfg, caches: singleCaches, kvCaches: [], pagedCaches: nil,
                    recurrentState: [try reqStateSingle.bind()], length: 1,
                    positionIds: nil, core: core, dtype: .bfloat16)
                let singleStep = try #require(
                    Inkling2Kernels.StepContext(
                        inputs: MLXArray.zeros([1, 1, 2304], dtype: .bfloat16), state: singleState))
                let scopeB1 = singleStep.expertSlotScope(slot: 0)
                #expect(scopeB1 != nil, "b == 1 CBv2 decode step must produce an expertSlotScope")
                #expect(scopeB1?.sequenceID == ObjectIdentifier(seqA))
                #expect(scopeB1?.offset == 12)

                let batchCaches: [any CBv2AttendingLayerCache] = layerKinds.enumerated().map {
                    StubAttendingLayerCache(
                        layerIndex: $0.offset, kind: $0.element, rows: [seqA, seqB])
                }
                let batchState = Inkling2EngineStepState(
                    configuration: cfg, caches: batchCaches, kvCaches: [], pagedCaches: nil,
                    recurrentState: [
                        try reqStateBatch0.bind(),
                        try reqStateBatch1.bind(),
                    ], length: 1, positionIds: nil, core: core, dtype: .bfloat16)
                let batchStep = try #require(
                    Inkling2Kernels.StepContext(
                        inputs: MLXArray.zeros([2, 1, 2304], dtype: .bfloat16), state: batchState))
                #expect(
                    batchStep.expertSlotScope(slot: 0) == nil,
                    "Multi-row batch (b > 1) must disable per-slot expertSlotScope")

                // Populate every codec cache on the scoped model (explicitly opting in).
                let l0 = model.model.layers[0]
                l0.mlp.experts.install(format: .nvfp4)
                let nvUpW = Inkling2ExpertKernelTests.randomWords([16, 2304, 2304 / 8], seed: 910)
                let nvUpS = Self.makeMixedNVFP4Scales(
                    experts: 16, rows: 2304, sCount: 2304 / 16,
                    narrowExperts: 8, pooledExperts: 6, seed: 911)
                let nvUpG = MLXRandom.uniform(low: 0.5, high: 2.0, [16], key: MLXRandom.key(912))
                let nvDnW = Inkling2ExpertKernelTests.randomWords([16, 2304, 1152 / 8], seed: 913)
                let nvDnS = Inkling2ExpertKernelTests.uniformInts(
                    [16, 2304, 1152 / 16], 70, 89, seed: 914
                ).asType(.uint8)
                let nvDnG = MLXRandom.uniform(low: 0.5, high: 2.0, [16], key: MLXRandom.key(915))
                try l0.mlp.experts.gateUp.update(
                    parameters: ModuleParameters.unflattened([
                        ("weight", nvUpW), ("scales", nvUpS), ("global_scale", nvUpG),
                    ]), verify: [.all])
                try l0.mlp.experts.down.update(
                    parameters: ModuleParameters.unflattened([
                        ("weight", nvDnW), ("scales", nvDnS), ("global_scale", nvDnG),
                    ]), verify: [.all])

                let l1 = model.model.layers[1]
                l1.mlp.experts.install(format: .mxfp8)
                let mxUpW = Self.makeMixedPlaneMXFP8Weights(
                    experts: 16, rows: 2304, wordsPerRow: 2304 / 4, seed: 920)
                let mxUpS = Inkling2ExpertKernelTests.uniformInts(
                    [16, 2304, 2304 / 32], 120, 127, seed: 921
                ).asType(.uint8)
                let mxDnW = Self.makeMixedPlaneMXFP8Weights(
                    experts: 16, rows: 2304, wordsPerRow: 1152 / 4, seed: 922)
                let mxDnS = Inkling2ExpertKernelTests.uniformInts(
                    [16, 2304, 1152 / 32], 120, 127, seed: 923
                ).asType(.uint8)
                try l1.mlp.experts.gateUp.update(
                    parameters: ModuleParameters.unflattened([("weight", mxUpW), ("scales", mxUpS)]
                    ),
                    verify: [.all])
                try l1.mlp.experts.down.update(
                    parameters: ModuleParameters.unflattened([("weight", mxDnW), ("scales", mxDnS)]
                    ),
                    verify: [.all])

                let fp32RouterW = l0.mlp.router.weight.asType(.float32)
                try l0.mlp.router.update(
                    parameters: ModuleParameters.unflattened([("weight", fp32RouterW)]),
                    verify: [.noUnusedKeys])
                eval(
                    nvUpW, nvUpS, nvUpG, nvDnW, nvDnS, nvDnG, mxUpW, mxUpS, mxDnW, mxDnS,
                    fp32RouterW)

                let xLm = (MLXRandom.normal([1, 2304], key: MLXRandom.key(929)) * 0.1)
                    .asType(.bfloat16)
                eval(xLm)
                try Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    try model.prepare()
                    _ = Inkling2BytesProjection.segmentedProduct(
                        [xLm], [Inkling2Kernels.Segment(input: 0, weight: model.lmHead.weight)],
                        outType: .bfloat16)
                }
                _ = Inkling2Kernels.halfCopiesForRouter(l0.mlp.router.weight)

                projWeights = Inkling2BytesProjection.modelWeights(
                    model.model, lmHead: model.lmHead.weight)
                scaleArrays = [nvUpS, nvDnS, mxUpS, mxDnS]
                nvWeights = [nvUpW, nvDnW]
                mxWeights = [mxUpW, mxDnW]
                routerWeights = [l0.mlp.router.weight]

                let beforeBytes = Inkling2BytesProjection.cachedEntryCounts(for: projWeights)
                #expect(beforeBytes.codes > 0 || beforeBytes.banks > 0)
                #expect(Inkling2NVFP4Scales5.cachedEntryCount(for: scaleArrays) == 4)
                #expect(Inkling2ExpertWeightTiles.cachedEntryCount(for: nvWeights) == 2)
                #expect(Inkling2MXPlane.cachedEntryCount(for: mxWeights) == 2)
                #expect(Inkling2Kernels.cachedHalfCopyCount(for: routerWeights) == 1)
            }

            // Without any manual `invalidateDecodeProjections()`, `deinit` must evict all caches.
            let afterBytes = Inkling2BytesProjection.cachedEntryCounts(for: projWeights)
            #expect(afterBytes.codes == 0 && afterBytes.banks == 0)
            #expect(Inkling2NVFP4Scales5.cachedEntryCount(for: scaleArrays) == 0)
            #expect(Inkling2ExpertWeightTiles.cachedEntryCount(for: nvWeights) == 0)
            #expect(Inkling2MXPlane.cachedEntryCount(for: mxWeights) == 0)
            #expect(Inkling2Kernels.cachedHalfCopyCount(for: routerWeights) == 0)
        }

        // MARK: - 8. Explicit `positionIds` Preservation in Fused Attention Prep (Full Attention)

        @Test func fusedAttnPrepPreservesExplicitPositionIdsOnFullAttention() throws {
            // Layer 0 is sliding (`local_layer_ids: [0]`), layer 1 is full attention with
            // `log_scaling_n_floor = 128`, `log_scaling_alpha = 0.5`.
            let model = try Self.makeProductionGeometryModel(
                hiddenLayers: 2, coreStart: 1, coreEnd: 2, passes: 2, experts: 16, topK: 8,
                seed: 951)
            defer { model.invalidateDecodeProjections() }
            try model.prepare()

            let kinds = model.cbv2LayerKinds
            let pool = try PagedKVBackend(
                layerKinds: kinds,
                config: PagedKVPoolConfig(
                    capacityBytes: 96 << 20, dtype: .bfloat16, maxPrefillChunk: 32,
                    nominalMaxSequenceLength: 256, segmentSizeBytes: 1 << 20,
                    layerDTypes: Array(repeating: .bfloat16, count: kinds.count)))

            let prompt = MLXArray([Int32(1), 5, 9, 13, 17, 21, 25, 29], [1, 8])

            func runStep(
                tokens: MLXArray, positionIds: MLXArray?, fusedPrep: Bool
            ) throws -> MLXArray {
                let rows = try pool.makeSequenceState(
                    layerKinds: kinds, promptLength: 8, maxLength: 32
                ).map { $0! }
                let caches = pool.makeLayerCaches()
                for (cache, row) in zip(caches, rows) { cache.setRows([row]) }
                let recurrent = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
                defer {
                    pool.release(rows.map { Optional($0) })
                    try? recurrent.release()
                }

                // Prefill 8 tokens (`absoluteOffset == 8`, below `log_scaling_n_floor = 128`).
                let prefillEval = try recurrent.bind()
                let prefillOut = model.cbv2RecurrentPrefill(
                    prompt, inputEmbedding: nil, cache: caches.map { $0 as KVCache },
                    recurrentState: [prefillEval], positionIds: nil,
                    requirement: .evaluationOnly)
                eval(try prefillEval.evaluate() + [prefillOut])
                try prefillEval.commit()

                // Decode / verify step with explicit `positionIds` (or `nil` for cache-offset control).
                let stepEval = try recurrent.bind()
                let logits = Inkling2PagedAttention.$fusedAttnPrepOverride.withValue(fusedPrep) {
                    model.cbv2Forward(
                        tokens, caches: caches.map { $0 as KVCache }, recurrentState: [stepEval],
                        positionIds: positionIds)
                }
                eval(try stepEval.evaluate() + [logits])
                try stepEval.commit()
                return logits
            }

            // Test both single-token decode (L=1) and multi-token verify (L=2) where explicit
            // positions (`512`, `[512, 513]`) exceed `log_scaling_n_floor = 128` (`tau ≈ 1.694`)
            // while KV-cache offset `qstart = 8` gives `tau = 1.0`.
            let cases: [(label: String, tokens: MLXArray, explicitPos: MLXArray)] = [
                ("L=1 decode", MLXArray([Int32(42)], [1, 1]), MLXArray([Int32(512)], [1, 1])),
                (
                    "L=2 verify", MLXArray([Int32(42), 43], [1, 2]),
                    MLXArray([Int32(512), 513], [1, 2])
                ),
            ]
            for (label, tokens, explicitPos) in cases {
                let fused = try runStep(tokens: tokens, positionIds: explicitPos, fusedPrep: true)
                let unfused = try runStep(
                    tokens: tokens, positionIds: explicitPos, fusedPrep: false)
                let implicitControl = try runStep(
                    tokens: tokens, positionIds: nil, fusedPrep: true)

                #expect(Self.isAllFinite(fused))
                #expect(
                    Self.bitsEqual(fused, unfused),
                    "\(label): fusedAttnPrep=true must match unfused attentionPrepKernel 0-ULP when explicit positionIds diverge from KV offsets (maxDiff=\(Self.maxAbsDiff(fused, unfused)))"
                )
                #expect(
                    !Self.bitsEqual(fused, implicitControl),
                    "\(label): test must be non-vacuous (explicit positionIds=512 must alter full-attention log scaling vs qstart=8)"
                )
            }
        }
    }
}
