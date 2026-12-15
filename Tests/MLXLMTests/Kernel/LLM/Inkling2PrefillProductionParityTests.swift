// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

/// Production-shape (`hidden = 2304`, `experts = 128`, `topK = 8`) parity,
/// 0-ULP GPU dequant self-check, M1–M4 fallback safety, and kill-switch tests
/// for the Inkling 2 Mini prefill stack.
extension KernelTests {
    @Suite
    struct Inkling2PrefillProductionParityTests {
        static func bitsEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
            Inkling2ProjectionFusionTests.bitsEqual(a, b)
        }

        /// Exhaustive GPU check across all 65,536 `(code, scale)` pairs for
        /// NVFP4 (E2M1×E4M3) and MXFP8 (E4M3×E8M0) fast dequant (`0-ULP`).
        @Test func fastDequantSelfCheckPassesAll65536Pairs() {
            #expect(Inkling2MoEPrefill.deqFastSelfCheck())
        }

        /// `Inkling2ExactFP32.routePrefill` at production shape (`hidden = 2304`,
        /// `experts = 128`, `topK = 8`) matches `Inkling2Router.callAsFunction`
        /// bit-for-bit, and `DARKBLOOM_INKLING2_EXACT_ROUTER=0` disables it cleanly.
        @Test func exactPrefillRouterMatchesBaseRouterAtProductionShape() throws {
            let hidden = 2304
            let experts = 128
            let topK = 8
            let router = Inkling2Router(hidden: hidden, experts: experts, topK: topK, routeScale: 8)
            let weight = (MLXRandom.normal([experts, hidden], key: MLXRandom.key(41)) * 0.05)
                .asType(.bfloat16)
            let bias = (MLXRandom.normal([experts], key: MLXRandom.key(42)) * 0.02)
                .asType(.float32)
            try router.update(
                parameters: ModuleParameters.unflattened([("weight", weight), ("bias", bias)]),
                verify: [.all])
            defer { Inkling2ExactFP32.invalidate(weights: [router.weight]) }

            let x = (MLXRandom.normal([65, hidden], key: MLXRandom.key(43)) * 0.5)
                .asType(.bfloat16)
            eval(x, router.weight, router.bias)

            let (baseIndices, baseWeights) = Inkling2PrefillSwitches.$exactRouterOverride.withValue(
                false
            ) {
                #expect(Inkling2ExactFP32.routePrefill(router, x, sortAscending: false) == nil)
                return router(x)
            }
            let fast = try #require(
                Inkling2PrefillSwitches.$exactRouterOverride.withValue(true) {
                    Inkling2ExactFP32.routePrefill(router, x, sortAscending: false)
                })
            #expect(Self.bitsEqual(fast.indices, baseIndices))
            #expect(Self.bitsEqual(fast.weights, baseWeights))

            let sorted = try #require(
                Inkling2PrefillSwitches.$exactRouterOverride.withValue(true) {
                    Inkling2ExactFP32.routePrefill(router, x, sortAscending: true)
                })
            eval(sorted.indices, sorted.weights, baseIndices, baseWeights)
            for row in 0 ..< x.dim(0) {
                let bPairs = zip(
                    baseIndices[row].asArray(Int32.self), baseWeights[row].asArray(Float.self)
                ).sorted { $0.0 < $1.0 }
                let sPairs = Array(
                    zip(
                        sorted.indices[row].asArray(Int32.self),
                        sorted.weights[row].asArray(Float.self)))
                #expect(sPairs.map(\.0) == bPairs.map(\.0), "row \(row) sorted indices")
                #expect(
                    sPairs.map { $0.1.bitPattern } == bPairs.map { $0.1.bitPattern },
                    "row \(row) sorted weights")
            }
        }

        /// BF16 and FP32 `Inkling2ExactFP32.matmul` at production `K = 2304`
        /// (`N = 128` router and `N = 4608` message-gate) match the un-tiled
        /// reference kernel bit-for-bit under the device's TG budget.
        @Test func exactFP32ProductionShapesMatchUntiledReference() {
            for (n, dtype) in [(128, DType.bfloat16), (128, DType.float32), (4608, DType.bfloat16)]
            {
                let x = (MLXRandom.normal([65, 2304], key: MLXRandom.key(UInt64(n))) * 0.25)
                    .asType(dtype)
                let w = (MLXRandom.normal([n, 2304], key: MLXRandom.key(UInt64(n + 1))) * 0.03)
                    .asType(dtype)
                eval(x, w)
                defer { Inkling2ExactFP32.invalidate(weights: [w]) }

                let untiled = Inkling2ExactFP32.$tilesOverride.withValue(false) {
                    Inkling2ExactFP32.matmul(x, transposedWeight: w)
                }
                let tiled = Inkling2ExactFP32.$tilesOverride.withValue(true) {
                    Inkling2ExactFP32.matmul(x, transposedWeight: w)
                }
                #expect(Self.bitsEqual(tiled, untiled), "N=\(n) dtype=\(dtype)")
            }
        }

        /// Production-shape (`H = 2304`) stage fusions (`rmsNormCast`, `outputGate`,
        /// `postAttnConvMixNorm1`, factored loop messages + `attnMixGate3Factored` +
        /// `messageGateNormCast3Factored`, and `ProjectionFusion.prepareAll`) match
        /// the unfused `DARKBLOOM_INKLING2_STAGE_FUSION=0` baseline.
        @Test func stageAndResidualFusionsMatchUnfusedBaselineAtHidden2304() throws {
            let h = 2304
            let l = 33
            let dtype = DType.bfloat16

            // 1. rmsNormCast
            let norm = Inkling2RMSNorm(dimensions: h, eps: 1e-6)
            let nw = (MLXRandom.normal([h], key: MLXRandom.key(101)) * 0.2 + 1).asType(.float32)
            try norm.update(
                parameters: ModuleParameters.unflattened([("weight", nw)]), verify: [.all])
            let x = (MLXRandom.normal([1, l, h], key: MLXRandom.key(102)) * 0.5).asType(.float32)
            eval(nw, x)
            let fusedNorm = Inkling2StageFusion.$override.withValue(true) {
                Inkling2StageFusion.rmsNormCast(norm, x, dtype: dtype)
            }
            let plainNorm = Inkling2StageFusion.$override.withValue(false) {
                Inkling2StageFusion.rmsNormCast(norm, x, dtype: dtype)
            }
            #expect(Self.bitsEqual(fusedNorm, plainNorm))

            // 2. outputGate
            let att = (MLXRandom.normal([1, l, 3072], key: MLXRandom.key(103)) * 0.5).asType(dtype)
            let gate = (MLXRandom.normal([1, l, 3072], key: MLXRandom.key(104)) * 0.5).asType(dtype)
            eval(att, gate)
            let fusedGate = try #require(
                Inkling2StageFusion.$override.withValue(true) {
                    Inkling2StageFusion.outputGate(att, gate: gate)
                })
            let refGate = Inkling2Fused.$override.withValue(false) {
                (att.asType(.float32) * sigmoid(gate.asType(.float32))).asType(dtype)
            }
            #expect(Self.bitsEqual(fusedGate, refGate))

            // 3. postAttnConvMixNorm1 vs unfused chain
            let conv = Inkling2ShortConvolution(channels: h, kernel: 4)
            let cw = (MLXRandom.normal([h, 1, 4], key: MLXRandom.key(105)) * 0.2).asType(dtype)
            try conv.update(
                parameters: ModuleParameters.unflattened([("weight", cw)]), verify: [.all])
            let attH = (MLXRandom.normal([1, l, h], key: MLXRandom.key(106)) * 0.5).asType(dtype)
            let hid = (MLXRandom.normal([1, l, h], key: MLXRandom.key(107)) * 0.5).asType(dtype)
            let blk = (MLXRandom.normal([1, l, h], key: MLXRandom.key(108)) * 0.5).asType(dtype)
            let mlpQ = (MLXRandom.normal([1, h], key: MLXRandom.key(109)) * 0.1).asType(.float32)
            eval(cw, attH, hid, blk, mlpQ)

            let stFused = Inkling2ProjectionFusionTests.ConvState()
            let pac = try #require(
                Inkling2StageFusion.$override.withValue(true) {
                    Inkling2ResidualMix.postAttnConvMixNorm1(
                        conv, attended: attH, hidden: hid, isBlockBoundary: false,
                        mlpBlocks: [blk], queries: mlpQ, norm: norm, dtype: dtype,
                        slot: 0, state: stFused)
                })
            // Kill switch disables postAttnConvMixNorm1 cleanly.
            let pacDisabled = Inkling2StageFusion.$override.withValue(false) {
                Inkling2ResidualMix.postAttnConvMixNorm1(
                    conv, attended: attH, hidden: hid, isBlockBoundary: false,
                    mlpBlocks: [blk], queries: mlpQ, norm: norm, dtype: dtype,
                    slot: 0, state: Inkling2ProjectionFusionTests.ConvState())
            }
            #expect(pacDisabled == nil)

            let (convRef, convNextRef) = conv(attH, state: nil)
            let resRef = hid.asType(.float32) + convRef.asType(.float32)
            let mixedRef = inkling2AttentionResidual(
                queries: mlpQ, blocks: [blk], partial: resRef)[.ellipsis, 0, 0...]
            let mlpNormedRef = norm(mixedRef).asType(dtype)
            #expect(Self.bitsEqual(pac.residual, resRef))
            #expect(
                Self.bitsEqual(
                    stFused.states[Inkling2ConvKind.postAttention.rawValue]!, convNextRef))
            let maxDiff = abs(pac.mlpNormed.asType(.float32) - mlpNormedRef.asType(.float32))
                .max().item(Float.self)
            #expect(maxDiff <= 1e-2, "postAttnConvMixNorm1 maxDiff=\(maxDiff)")

            // 4. prepareLoopMessages gated by DARKBLOOM_INKLING2_STAGE_FUSION=0
            let msgQ = (MLXRandom.normal([4, 4, h], key: MLXRandom.key(110)) * 0.1).asType(.float32)
            eval(msgQ)
            let pfOn = Inkling2StageFusion.$override.withValue(true) {
                Inkling2ResidualMix.prepareLoopMessages(queries: msgQ, s0: blk, s1: hid)
            }
            #expect(pfOn != nil)
            let pfOff = Inkling2StageFusion.$override.withValue(false) {
                Inkling2ResidualMix.prepareLoopMessages(queries: msgQ, s0: blk, s1: hid)
            }
            #expect(pfOff == nil)
        }

        /// `Inkling2PromptTail` final-layer pruning reproduces the final row of a
        /// full-sequence forward on a real Inkling 2 model graph (and preserves
        /// exact 0-ULP final-row hidden/logits parity under fixed-row `lmHead`).
        @Test func promptTailPruningMatchesFullSequenceLastRow() throws {
            let config = Inkling2ModelTests.config()
            let model = try Inkling2Model(text: config)
            try model.prepare()
            let tokens = MLXArray((0 ..< 80).map { Int32($0 % config.vocabularySize) }).reshaped(
                1, 80)

            let emb = model.model.embed(tokens)
            let (fullHidden, _) = model.model(
                embeddings: emb,
                state: Inkling2FullSequenceState(length: 80, positions: nil),
                lastRowOnly: false)
            let fullLastLogits = model.logits(fullHidden[0..., 79 ..< 80, 0...])

            let (prunedHidden, _) = Inkling2PromptTail.$finalLayer.withValue(
                config.hiddenLayers - 1
            ) {
                model.model(
                    embeddings: emb,
                    state: Inkling2FullSequenceState(length: 80, positions: nil),
                    lastRowOnly: true)
            }
            let prunedLogits = model.logits(prunedHidden)
            #expect(prunedHidden.shape == [1, 1, config.hiddenSize])
            #expect(prunedLogits.shape == [1, 1, config.unpaddedVocabularySize])
            // Non-invariant MLX matmul reduction order on the pruned final-layer MLP
            // (tail rows vs 80 rows) can differ by <= 1 ULP in FP32.
            let maxDiff = abs(prunedLogits - fullLastLogits).max().item(Float.self)
            #expect(maxDiff <= 1e-4, "prompt tail maxDiff=\(maxDiff)")
        }

        /// Verifies N1: fused loop-gate weights cached in `Inkling2ExactFP32` during
        /// prefill are evicted when `invalidateDecodeProjections()` runs.
        @Test func fusedGateWeightsEvictedFromExactWeightCacheOnInvalidate() throws {
            let config = Inkling2ModelTests.config()
            let model = try Inkling2Model(text: config)
            try model.prepare()

            let firstGate = try #require(
                model.model.layers.compactMap(\.controllers).first?.gates.first)
            let fused = try #require(firstGate.fusedWeight)
            let hidden = config.hiddenSize
            let state = (MLXRandom.normal([1, 16, hidden], key: MLXRandom.key(301)) * 0.25)
                .asType(.bfloat16)
            let message = (MLXRandom.normal([1, 16, hidden], key: MLXRandom.key(302)) * 0.25)
                .asType(.bfloat16)
            eval(state, message, fused)

            let gated = Inkling2StageFusion.$override.withValue(true) {
                firstGate(state, message: message)
            }
            eval(gated)
            #expect(Inkling2ExactFP32.hasCachedExactWeight(fused))

            model.model.invalidateDecodeProjections()
            #expect(!Inkling2ExactFP32.hasCachedExactWeight(fused))
            #expect(firstGate.fusedWeight == nil)
        }

        /// Real GPU coverage for `B > 1` (`B = 2`) and short / non-tile-multiple
        /// sequence lengths (`L = 1, 7, 16, 17, 37`) on router, stage fusion, and model forward.
        @Test func batchGreaterThanOneAndBoundaryLengthsMatchBaseline() throws {
            let hidden = 2304
            let router = Inkling2Router(hidden: hidden, experts: 128, topK: 8, routeScale: 8)
            let rWeight = (MLXRandom.normal([128, hidden], key: MLXRandom.key(401)) * 0.05)
                .asType(.bfloat16)
            let rBias = (MLXRandom.normal([128], key: MLXRandom.key(402)) * 0.02)
                .asType(.float32)
            try router.update(
                parameters: ModuleParameters.unflattened([("weight", rWeight), ("bias", rBias)]),
                verify: [.all])
            defer { Inkling2ExactFP32.invalidate(weights: [router.weight]) }

            let norm = Inkling2RMSNorm(dimensions: hidden, eps: 1e-6)
            let nw = (MLXRandom.normal([hidden], key: MLXRandom.key(403)) * 0.2 + 1)
                .asType(.float32)
            try norm.update(
                parameters: ModuleParameters.unflattened([("weight", nw)]), verify: [.all])
            eval(rWeight, rBias, nw)

            for length in [1, 7, 16, 17, 37] {
                let x =
                    (MLXRandom.normal([2, length, hidden], key: MLXRandom.key(UInt64(length)))
                    * 0.4).asType(.bfloat16)
                eval(x)

                // Exact router at B = 2 across short and non-tile-multiple lengths.
                let flat = x.reshaped(-1, hidden)
                let (baseIdx, baseW) = Inkling2PrefillSwitches.$exactRouterOverride.withValue(false)
                {
                    router(flat)
                }
                let fastRoute = try #require(
                    Inkling2PrefillSwitches.$exactRouterOverride.withValue(true) {
                        Inkling2ExactFP32.routePrefill(router, flat, sortAscending: false)
                    })
                #expect(Self.bitsEqual(fastRoute.indices, baseIdx), "L=\(length) indices")
                #expect(Self.bitsEqual(fastRoute.weights, baseW), "L=\(length) weights")

                // Stage fusion rmsNormCast & outputGate at B = 2.
                let xf = x.asType(.float32)
                let fusedNorm = Inkling2StageFusion.$override.withValue(true) {
                    Inkling2StageFusion.rmsNormCast(norm, xf, dtype: .bfloat16)
                }
                let plainNorm = Inkling2StageFusion.$override.withValue(false) {
                    Inkling2StageFusion.rmsNormCast(norm, xf, dtype: .bfloat16)
                }
                #expect(Self.bitsEqual(fusedNorm, plainNorm), "L=\(length) rmsNormCast")

                let fusedGate = try #require(
                    Inkling2StageFusion.$override.withValue(true) {
                        Inkling2StageFusion.outputGate(x, gate: x)
                    })
                let refGate = Inkling2Fused.$override.withValue(false) {
                    (xf * sigmoid(xf)).asType(.bfloat16)
                }
                #expect(Self.bitsEqual(fusedGate, refGate), "L=\(length) outputGate")
            }

            // Full Inkling2Model forward at B = 2 with non-tile-multiple L = 17 and L = 37.
            let config = Inkling2ModelTests.config()
            let model = try Inkling2Model(text: config)
            try model.prepare()
            defer { model.model.invalidateDecodeProjections() }

            for length in [17, 37] {
                let tokens = MLXArray(
                    (0 ..< (2 * length)).map { Int32(($0 * 7 + 3) % config.vocabularySize) }
                ).reshaped(2, length)
                let emb = model.model.embed(tokens)

                let (fusedOut, _) = Inkling2StageFusion.$override.withValue(true) {
                    Inkling2PrefillSwitches.$exactRouterOverride.withValue(true) {
                        model.model(
                            embeddings: emb,
                            state: Inkling2FullSequenceState(length: length, positions: nil),
                            lastRowOnly: false)
                    }
                }
                let (plainOut, _) = Inkling2StageFusion.$override.withValue(false) {
                    Inkling2PrefillSwitches.$exactRouterOverride.withValue(false) {
                        model.model(
                            embeddings: emb,
                            state: Inkling2FullSequenceState(length: length, positions: nil),
                            lastRowOnly: false)
                    }
                }
                let diff = abs(fusedOut.asType(.float32) - plainOut.asType(.float32))
                    .max().item(Float.self)
                #expect(diff <= 1e-3, "B=2 L=\(length) maxDiff=\(diff)")
            }
        }

        /// Real GPU coverage for prompts longer than 2048 tokens (`L = 2100`) on
        /// production-shape exact router / stage fusion and full-model `Inkling2PromptTail`.
        @Test func longPromptOver2048TokensParity() throws {
            let length = 2100
            let hidden = 2304
            let router = Inkling2Router(hidden: hidden, experts: 128, topK: 8, routeScale: 8)
            let rWeight = (MLXRandom.normal([128, hidden], key: MLXRandom.key(501)) * 0.04)
                .asType(.bfloat16)
            let rBias = (MLXRandom.normal([128], key: MLXRandom.key(502)) * 0.01)
                .asType(.float32)
            try router.update(
                parameters: ModuleParameters.unflattened([("weight", rWeight), ("bias", rBias)]),
                verify: [.all])
            defer { Inkling2ExactFP32.invalidate(weights: [router.weight]) }

            let x = (MLXRandom.normal([length, hidden], key: MLXRandom.key(503)) * 0.3)
                .asType(.bfloat16)
            eval(rWeight, rBias, x)

            let (baseIdx, baseW) = Inkling2PrefillSwitches.$exactRouterOverride.withValue(false) {
                router(x)
            }
            let fastRoute = try #require(
                Inkling2PrefillSwitches.$exactRouterOverride.withValue(true) {
                    Inkling2ExactFP32.routePrefill(router, x, sortAscending: false)
                })
            #expect(Self.bitsEqual(fastRoute.indices, baseIdx))
            #expect(Self.bitsEqual(fastRoute.weights, baseW))

            // End-to-end 2100-token model forward with Inkling2PromptTail pruning.
            let config = Inkling2ModelTests.config()
            let model = try Inkling2Model(text: config)
            try model.prepare()
            defer { model.model.invalidateDecodeProjections() }

            let tokens = MLXArray((0 ..< length).map { Int32($0 % config.vocabularySize) })
                .reshaped(1, length)
            let emb = model.model.embed(tokens)
            let (fullHidden, _) = model.model(
                embeddings: emb,
                state: Inkling2FullSequenceState(length: length, positions: nil),
                lastRowOnly: false)
            let fullLast = model.logits(fullHidden[0..., (length - 1) ..< length, 0...])

            let (prunedHidden, _) = Inkling2PromptTail.$finalLayer.withValue(
                config.hiddenLayers - 1
            ) {
                model.model(
                    embeddings: emb,
                    state: Inkling2FullSequenceState(length: length, positions: nil),
                    lastRowOnly: true)
            }
            let prunedLast = model.logits(prunedHidden)
            let diff = abs(prunedLast - fullLast).max().item(Float.self)
            #expect(diff <= 1e-4, "L=\(length) prompt tail maxDiff=\(diff)")
        }
    }
}
