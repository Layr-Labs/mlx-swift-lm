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

        @Test func bf16WindowCodecZeroUlpParityFallbackAndKillSwitch() throws {
            let k = 2304
            let w0 = (MLXRandom.normal([1024, k], key: MLXRandom.key(201)) * 0.04)
                .asType(.bfloat16)
            let w1 = (MLXRandom.normal([1024, k], key: MLXRandom.key(202)) * 0.04)
                .asType(.bfloat16)
            eval(w0, w1)
            defer { Inkling2BytesProjection.invalidate(weights: [w0, w1]) }

            let segments = [
                Inkling2Kernels.Segment(input: 0, weight: w0),
                Inkling2Kernels.Segment(input: 0, weight: w1),
            ]

            for rows in [1, 2, 3] {
                let x = (MLXRandom.normal([rows, k], key: MLXRandom.key(UInt64(210 + rows))) * 0.5)
                    .asType(.bfloat16)
                eval(x)

                // Kill switch: DARKBLOOM_INKLING2_LOSSLESS_CODEC=0 must bypass coded projection.
                let raw = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                        #expect(
                            Inkling2BytesProjection.segmentedProduct(
                                [x], segments, outType: .bfloat16) == nil)
                        return Inkling2Kernels.segmentedProduct([x], segments, outType: .bfloat16)
                    })

                let coded = try #require(
                    Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                        Inkling2BytesProjection.segmentedProduct([x], segments, outType: .bfloat16)
                    })
                eval(raw, coded)
                #expect(
                    Self.bitsEqual(coded, raw),
                    "BF16 12-bit window codec must be 0-ULP vs raw at H=\(k), rows=\(rows)")
            }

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
        }

        // MARK: - 2. NVFP4 SC5 / SC5_MODE6 + Weight Tiles/Bitrev

        @Test func nvfp4Sc5Mode6AndWeightTilesZeroUlpParityAndFallback() throws {
            let experts = 16
            let hidden = 2304
            let intermediate = 1152
            let topK = 8

            // GateUp K=2304 with wide-span scales [40, 62] (span 23 in 16..31) triggers SC5_MODE6 (mode == 6).
            let upWeight = Inkling2ExpertKernelTests.randomWords(
                [experts, 2 * intermediate, hidden / 8], seed: 301)
            let upScales = Inkling2ExpertKernelTests.uniformInts(
                [experts, 2 * intermediate, hidden / 16], 40, 63, seed: 302
            ).asType(.uint8)
            let upGlobal = MLXRandom.uniform(
                low: 0.5, high: 2.0, [experts], key: MLXRandom.key(303))

            // Down K=1152 with narrow-span scales [40, 52] triggers SC5 mode 3.
            let downWeight = Inkling2ExpertKernelTests.randomWords(
                [experts, hidden, intermediate / 8], seed: 304)
            let downScales = Inkling2ExpertKernelTests.uniformInts(
                [experts, hidden, intermediate / 16], 40, 52, seed: 305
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
            #expect(
                upBank.mode == 6, "Wide-span K=2304 NVFP4 scales must select SC5_MODE6 (mode 6)")
            let downBank = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2NVFP4Scales5.warm(scales: downScales, k: intermediate, format: .nvfp4)
                })
            #expect(downBank.mode == 3, "Narrow-span K=1152 NVFP4 scales must select SC5 mode 3")

            _ = Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                Inkling2ExpertWeightTiles.warm(upWeight, tiled: true, bitrev: true)
            }
            _ = Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                Inkling2ExpertWeightTiles.warm(downWeight, tiled: true, bitrev: true)
            }

            for rows in [1, 2, 3] {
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

            // Automatic raw fallback when scale span exceeds 5-bit window (> 32 values).
            let wideScales = Inkling2ExpertKernelTests.uniformInts(
                [4, 2 * intermediate, hidden / 16], 10, 200, seed: 399
            ).asType(.uint8)
            eval(wideScales)
            defer { Inkling2NVFP4Scales5.invalidate(scales: [wideScales]) }
            let uncodableBank = Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                Inkling2NVFP4Scales5.warm(scales: wideScales, k: hidden, format: .nvfp4)
            }
            #expect(uncodableBank == nil, "NVFP4 scales spanning > 32 codes must fall back to raw")
        }

        // MARK: - 3. MXFP8 SC3 + MXPlane

        @Test func mxfp8Sc3AndMXPlaneZeroUlpParityAndFallback() throws {
            let experts = 16
            let hidden = 2304
            let intermediate = 1152
            let topK = 8

            // Realistic E4M3 weights with bit 6 predominantly set (exponent 8..11, never NaN)
            // so `Inkling2MXPlane` passes its constant-plane profitability & GPU bit-check.
            let upWeight =
                (Inkling2ExpertKernelTests.randomWords(
                    [experts, 2 * intermediate, hidden / 4], seed: 401)
                    & MLXArray(UInt32(0xDFDF_DFDF)))
                | MLXArray(UInt32(0x4040_4040))
            let upScales = Inkling2ExpertKernelTests.uniformInts(
                [experts, 2 * intermediate, hidden / 32], 120, 127, seed: 402
            ).asType(.uint8)
            let downWeight =
                (Inkling2ExpertKernelTests.randomWords(
                    [experts, hidden, intermediate / 4], seed: 403)
                    & MLXArray(UInt32(0xDFDF_DFDF)))
                | MLXArray(UInt32(0x4040_4040))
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
            #expect(upBank.mode == 4 && upBank.isMX)
            let downBank = try #require(
                Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                    Inkling2NVFP4Scales5.warm(scales: downScales, k: intermediate, format: .mxfp8)
                })
            #expect(downBank.mode == 5 && downBank.isMX)

            Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                Inkling2MXPlane.warmDecode(upWeight, k: hidden)
                Inkling2MXPlane.warmDecode(downWeight, k: intermediate)
                #expect(Inkling2MXPlane.decode(upWeight) != nil)
                #expect(Inkling2MXPlane.decode(downWeight) != nil)
            }

            for rows in [1, 2, 3] {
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
                    "MXFP8 SC3 + MXPlane must be 0-ULP vs raw at rows=\(rows)")
            }

            // Automatic raw fallback when MXFP8 E8M0 scale span exceeds 3-bit window (> 8 values).
            let wideMxScales = Inkling2ExpertKernelTests.uniformInts(
                [4, 2 * intermediate, hidden / 32], 100, 140, seed: 499
            ).asType(.uint8)
            eval(wideMxScales)
            defer { Inkling2NVFP4Scales5.invalidate(scales: [wideMxScales]) }
            let uncodableMx = Inkling2DecodeSwitches.$losslessCodecOverride.withValue(true) {
                Inkling2NVFP4Scales5.warm(scales: wideMxScales, k: hidden, format: .mxfp8)
            }
            #expect(uncodableMx == nil, "MXFP8 scales spanning > 8 codes must fall back to raw")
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

            // Part A: B=1 and B=2 across fused8, split8, sequential8 vs classic baseline (PAGED8=0).
            for b in [1, 2] {
                let seqs = (0 ..< b).map { i in
                    Inkling2PagedAttentionTests.makeSequence(
                        total: 320, seed: UInt64(510 + b * 10 + i), dtype: .bfloat16)
                }
                let starts = (0 ..< b).map { 256 + $0 * 16 }
                let (pool, tables, lengths) = Inkling2PagedAttentionTests.layout(
                    seqs, history: starts, ringPages: nil, dtype: .bfloat16,
                    seed: UInt64(520 + b))
                let call = Inkling2PagedAttentionTests.call(
                    seqs, start: starts, l: 2, tableLengths: lengths, dtype: .bfloat16)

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
                        "8-SG paged attention \(kernel) B=\(b) must be bit-identical to classic baseline (maxDiff=\(Self.maxAbsDiff(paged8, classic)))"
                    )
                }
            }

            // Part B (M1–M4 / non-NAX `.sequential` sliding-window fallback coverage):
            // Verifies the `usesW21RingBias` boundary predicate (`true` at 64/1024, `false` fallback
            // at 2048/4096) AND runs the `.sequential` sliding-window kernel on GPU at all four
            // lengths comparing `PAGED8=1` vs `PAGED8=0`. Actual NAX `.prefill` (`ringBias`)
            // execution is covered separately by `w21RingBiasPrefillParityOnM5`.
            let longSeq = Inkling2PagedAttentionTests.makeSequence(
                total: 4096, seed: 590, dtype: .bfloat16)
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

                let baseline = Inkling2PagedAttention.$w21RingBiasOverride.withValue(false) {
                    Inkling2PagedAttentionTests.run(
                        call, pool: pool, tables: tables, proj: proj, window: 1024,
                        kernel: .prefill
                    ).output
                }
                let ringBias = Inkling2PagedAttention.$w21RingBiasOverride.withValue(true) {
                    Inkling2PagedAttentionTests.run(
                        call, pool: pool, tables: tables, proj: proj, window: 1024,
                        kernel: .prefill
                    ).output
                }
                eval(baseline, ringBias)
                #expect(Self.isAllFinite(ringBias))
                let diff = Self.maxAbsDiff(ringBias, baseline)
                #expect(
                    diff <= 2e-2,
                    "M5 .prefill w21RingBias l=\(l) (window=1024) diverged from .prefill baseline: maxDiff=\(diff)"
                )
            }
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
            let nvUpS = Inkling2ExpertKernelTests.uniformInts(
                [16, 2304, 2304 / 16], 40, 52, seed: 811
            )
            .asType(.uint8)
            let nvUpG = MLXRandom.uniform(low: 0.5, high: 2.0, [16], key: MLXRandom.key(812))
            let nvDnW = Inkling2ExpertKernelTests.randomWords([16, 2304, 1152 / 8], seed: 813)
            let nvDnS = Inkling2ExpertKernelTests.uniformInts(
                [16, 2304, 1152 / 16], 40, 52, seed: 814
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
            let mxUpW =
                (Inkling2ExpertKernelTests.randomWords([16, 2304, 2304 / 4], seed: 820)
                    & MLXArray(UInt32(0xDFDF_DFDF)))
                | MLXArray(UInt32(0x4040_4040))
            let mxUpS = Inkling2ExpertKernelTests.uniformInts(
                [16, 2304, 2304 / 32], 120, 127, seed: 821
            )
            .asType(.uint8)
            let mxDnW =
                (Inkling2ExpertKernelTests.randomWords([16, 2304, 1152 / 4], seed: 822)
                    & MLXArray(UInt32(0xDFDF_DFDF)))
                | MLXArray(UInt32(0x4040_4040))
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

            // Part B: Non-vacuous codec cache eviction on `model.invalidateDecodeProjections()`.
            try model.prepare()
            // Also explicitly code lmHead to verify lmHead cache eviction.
            let xLm = (MLXRandom.normal([1, 2304], key: MLXRandom.key(899)) * 0.1)
                .asType(.bfloat16)
            eval(xLm)
            _ = Inkling2BytesProjection.segmentedProduct(
                [xLm], [Inkling2Kernels.Segment(input: 0, weight: model.lmHead.weight)],
                outType: .bfloat16)
            _ = Inkling2Kernels.halfCopiesForRouter(l0.mlp.router.weight)

            let projWeights = Inkling2BytesProjection.modelWeights(
                model.model, lmHead: model.lmHead.weight)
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

                // Populate every codec cache on the scoped model.
                let l0 = model.model.layers[0]
                l0.mlp.experts.install(format: .nvfp4)
                let nvUpW = Inkling2ExpertKernelTests.randomWords([16, 2304, 2304 / 8], seed: 910)
                let nvUpS = Inkling2ExpertKernelTests.uniformInts(
                    [16, 2304, 2304 / 16], 40, 52, seed: 911
                ).asType(.uint8)
                let nvUpG = MLXRandom.uniform(low: 0.5, high: 2.0, [16], key: MLXRandom.key(912))
                let nvDnW = Inkling2ExpertKernelTests.randomWords([16, 2304, 1152 / 8], seed: 913)
                let nvDnS = Inkling2ExpertKernelTests.uniformInts(
                    [16, 2304, 1152 / 16], 40, 52, seed: 914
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
                let mxUpW =
                    (Inkling2ExpertKernelTests.randomWords([16, 2304, 2304 / 4], seed: 920)
                        & MLXArray(UInt32(0xDFDF_DFDF)))
                    | MLXArray(UInt32(0x4040_4040))
                let mxUpS = Inkling2ExpertKernelTests.uniformInts(
                    [16, 2304, 2304 / 32], 120, 127, seed: 921
                ).asType(.uint8)
                let mxDnW =
                    (Inkling2ExpertKernelTests.randomWords([16, 2304, 1152 / 4], seed: 922)
                        & MLXArray(UInt32(0xDFDF_DFDF)))
                    | MLXArray(UInt32(0x4040_4040))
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

                try model.prepare()
                let xLm = (MLXRandom.normal([1, 2304], key: MLXRandom.key(929)) * 0.1)
                    .asType(.bfloat16)
                eval(xLm)
                _ = Inkling2BytesProjection.segmentedProduct(
                    [xLm], [Inkling2Kernels.Segment(input: 0, weight: model.lmHead.weight)],
                    outType: .bfloat16)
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
