// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

/// Production-shape (`hidden = 2304`, `experts = 128`, `topK = 8`, `qHeads = 24`,
/// `kvHeads = 4`, `headDim = 128`, `rDim = 16`, `rank = 64`) bit-for-bit parity,
/// 0-ULP GPU dequant self-check, M1–M4 fallback safety, randomized full-model
/// prompt-tail pruning (with negative control), and kill-switch tests for the
/// Inkling 2 Mini prefill stack.
extension KernelTests {
    @Suite
    struct Inkling2PrefillProductionParityTests {
        static func bitsEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
            Inkling2ProjectionFusionTests.bitsEqual(a, b)
        }

        private static func makeRandomNorm(hidden: Int, seed: UInt64) throws -> Inkling2RMSNorm {
            let norm = Inkling2RMSNorm(dimensions: hidden, eps: 1e-6)
            let w = (MLXRandom.normal([hidden], key: MLXRandom.key(seed)) * 0.2 + 1)
                .asType(.float32)
            try norm.update(
                parameters: ModuleParameters.unflattened([("weight", w)]), verify: [.all])
            return norm
        }

        private static func makeRandomGate(hidden: Int, rank: Int, seed: UInt64) throws
            -> Inkling2MessageGate
        {
            let gate = Inkling2MessageGate(hidden: hidden, rank: rank)
            let down = (MLXRandom.normal([rank, 2 * hidden], key: MLXRandom.key(seed)) * 0.03)
                .asType(.bfloat16)
            let forget = (MLXRandom.normal([hidden, rank], key: MLXRandom.key(seed + 1)) * 0.05)
                .asType(.bfloat16).asType(.float32)
            let gain = (MLXRandom.normal([hidden, rank], key: MLXRandom.key(seed + 2)) * 0.05)
                .asType(.bfloat16).asType(.float32)
            _ = try gate.update(
                parameters: ModuleParameters.unflattened([
                    ("down_weight", down), ("forget_weight", forget), ("gain_weight", gain),
                ]),
                verify: [.all])
            gate.prepareFusedGates()
            return gate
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
            for (n, dtype) in [
                (128, DType.bfloat16), (128, DType.float32),
                (4608, DType.bfloat16), (4608, DType.float32),
            ] {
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

        /// Production-shape (`H = 2304`, `L = 40`, `rank = 64`) bit-for-bit (`0-ULP`)
        /// parity against the `DARKBLOOM_INKLING2_STAGE_FUSION=0` baseline across:
        /// - `Inkling2StageFusion.rmsNormCast`, `outputGate`
        /// - `Inkling2ResidualMix.mixNormCast1` (used in `finalNorm` on every prefill)
        /// - `Inkling2ResidualMix.postAttnConvMixNorm1`
        /// - `Inkling2ResidualMix.prepareLoopMessages` + `attnMixGate3Factored` (`sharedH: false/true`)
        /// - `Inkling2StageFusion.messageGateNormCast3` and `messageGateNormCast3Factored` (`sharedH: false/true`)
        /// - `Inkling2ResidualMix.postAttnConvMixGate1Factored`
        @Test func stageAndResidualFusionsMatchUnfusedBaselineBitForBitAtHidden2304() throws {
            let h = 2304
            let l = 40
            let rank = 64
            let dtype = DType.bfloat16

            let norm0 = try Self.makeRandomNorm(hidden: h, seed: 101)
            let norm1 = try Self.makeRandomNorm(hidden: h, seed: 102)
            let norm2 = try Self.makeRandomNorm(hidden: h, seed: 103)

            let x = (MLXRandom.normal([1, l, h], key: MLXRandom.key(104)) * 0.5).asType(.float32)
            let att = (MLXRandom.normal([1, l, 3072], key: MLXRandom.key(105)) * 0.5).asType(dtype)
            let gate = (MLXRandom.normal([1, l, 3072], key: MLXRandom.key(106)) * 0.5).asType(dtype)
            let attH = (MLXRandom.normal([1, l, h], key: MLXRandom.key(107)) * 0.5).asType(dtype)
            let hid = (MLXRandom.normal([1, l, h], key: MLXRandom.key(108)) * 0.5).asType(dtype)
            let blk = (MLXRandom.normal([1, l, h], key: MLXRandom.key(109)) * 0.5).asType(dtype)
            let mlpQ = (MLXRandom.normal([1, h], key: MLXRandom.key(110)) * 0.1).asType(.float32)
            let attnQ3 = (MLXRandom.normal([3, h], key: MLXRandom.key(111)) * 0.1).asType(.float32)
            let attnQ1 = (MLXRandom.normal([1, h], key: MLXRandom.key(112)) * 0.1).asType(.float32)
            let msgQ = (MLXRandom.normal([2, 4, h], key: MLXRandom.key(113)) * 0.1).asType(.float32)

            let conv = Inkling2ShortConvolution(channels: h, kernel: 4)
            let cw = (MLXRandom.normal([h, 1, 4], key: MLXRandom.key(114)) * 0.2).asType(dtype)
            try conv.update(
                parameters: ModuleParameters.unflattened([("weight", cw)]), verify: [.all])

            let g0Mod = try Self.makeRandomGate(hidden: h, rank: rank, seed: 120)
            let g1Mod = try Self.makeRandomGate(hidden: h, rank: rank, seed: 125)
            let g2Mod = try Self.makeRandomGate(hidden: h, rank: rank, seed: 130)
            defer {
                Inkling2ExactFP32.invalidate(weights: [
                    g0Mod.forget, g0Mod.gain, g1Mod.forget, g1Mod.gain, g2Mod.forget, g2Mod.gain,
                ])
                g0Mod.invalidateFusedGates()
                g1Mod.invalidateFusedGates()
                g2Mod.invalidateFusedGates()
            }
            eval(
                norm0.weight, norm1.weight, norm2.weight, x, att, gate, attH, hid, blk,
                mlpQ, attnQ3, attnQ1, msgQ, cw, g0Mod.down, g0Mod.forget, g0Mod.gain,
                g1Mod.down, g1Mod.forget, g1Mod.gain, g2Mod.down, g2Mod.forget, g2Mod.gain)

            // 1. rmsNormCast
            let fusedNorm = Inkling2StageFusion.$override.withValue(true) {
                Inkling2StageFusion.rmsNormCast(norm0, x, dtype: dtype)
            }
            let plainNorm = Inkling2StageFusion.$override.withValue(false) {
                Inkling2StageFusion.rmsNormCast(norm0, x, dtype: dtype)
            }
            #expect(Self.bitsEqual(fusedNorm, plainNorm), "rmsNormCast 0-ULP")

            // 2. outputGate
            let fusedGate = try #require(
                Inkling2StageFusion.$override.withValue(true) {
                    Inkling2StageFusion.outputGate(att, gate: gate)
                })
            let refGate = Inkling2Fused.$override.withValue(false) {
                (att.asType(.float32) * sigmoid(gate.asType(.float32))).asType(dtype)
            }
            #expect(Self.bitsEqual(fusedGate, refGate), "outputGate 0-ULP")

            // 3. mixNormCast1 (finalNorm hot path on every prefill) vs STAGE_FUSION=0 (`mix` + `norm(x).asType(dtype)`)
            let fusedMixNorm = try #require(
                Inkling2StageFusion.$override.withValue(true) {
                    Inkling2ResidualMix.mixNormCast1(
                        queries: mlpQ, states: [blk, hid], norm: norm0, dtype: dtype)
                })
            #expect(
                Inkling2StageFusion.$override.withValue(false) {
                    Inkling2ResidualMix.mixNormCast1(
                        queries: mlpQ, states: [blk, hid], norm: norm0, dtype: dtype)
                } == nil)
            let refMixNorm = Inkling2StageFusion.$override.withValue(false) {
                let mixed = Inkling2ResidualMix.mix(queries: mlpQ, states: [blk, hid])[
                    .ellipsis, 0, 0...]
                return norm0(mixed).asType(dtype)
            }
            #expect(
                Self.bitsEqual(fusedMixNorm, refMixNorm), "mixNormCast1 0-ULP vs STAGE_FUSION=0")

            // 4. postAttnConvMixNorm1 vs STAGE_FUSION=0 (conv + residual + mix + norm.asType)
            let stFused = Inkling2ProjectionFusionTests.ConvState()
            let pac = try #require(
                Inkling2StageFusion.$override.withValue(true) {
                    Inkling2ResidualMix.postAttnConvMixNorm1(
                        conv, attended: attH, hidden: hid, isBlockBoundary: false,
                        mlpBlocks: [blk], queries: mlpQ, norm: norm0, dtype: dtype,
                        slot: 0, state: stFused)
                })
            #expect(
                Inkling2StageFusion.$override.withValue(false) {
                    Inkling2ResidualMix.postAttnConvMixNorm1(
                        conv, attended: attH, hidden: hid, isBlockBoundary: false,
                        mlpBlocks: [blk], queries: mlpQ, norm: norm0, dtype: dtype,
                        slot: 0, state: Inkling2ProjectionFusionTests.ConvState())
                } == nil)
            let (resRef, convNextRef, mlpNormedRef) = Inkling2StageFusion.$override.withValue(false)
            {
                let (convOut, nextState) = conv(attH, state: nil)
                let res = hid.asType(.float32) + convOut.asType(.float32)
                let mixed = Inkling2ResidualMix.mix(queries: mlpQ, states: [blk, res])[
                    .ellipsis, 0, 0...]
                return (res, nextState, norm0(mixed).asType(dtype))
            }
            #expect(Self.bitsEqual(pac.residual, resRef), "postAttnConvMixNorm1 residual 0-ULP")
            #expect(
                Self.bitsEqual(
                    stFused.states[Inkling2ConvKind.postAttention.rawValue]!, convNextRef),
                "postAttnConvMixNorm1 convState 0-ULP")
            #expect(
                Self.bitsEqual(pac.mlpNormed, mlpNormedRef),
                "postAttnConvMixNorm1 mlpNormed 0-ULP vs STAGE_FUSION=0")

            // 5. prepareLoopMessages + attnMixGate3Factored (sharedH: false AND true)
            #expect(
                Inkling2StageFusion.$override.withValue(false) {
                    Inkling2ResidualMix.prepareLoopMessages(queries: msgQ, s0: blk, s1: hid)
                } == nil)
            let pf = try #require(
                Inkling2StageFusion.$override.withValue(true) {
                    Inkling2ResidualMix.prepareLoopMessages(queries: msgQ, s0: blk, s1: hid)
                })
            let factored = Inkling2FactoredMessages(
                s0: pf.s0, s1: pf.s1, inv0: pf.inv0, inv1: pf.inv1, weights: pf.weights[0])
            let fullMessages = Inkling2ResidualMix.mix(
                queries: msgQ[0 ..< 1].squeezed(axis: 0), states: [blk, hid])

            for (sharedH, qAttn) in [(false, attnQ3), (true, attnQ1)] {
                let amg = try #require(
                    Inkling2StageFusion.$override.withValue(true) {
                        Inkling2ResidualMix.attnMixGate3Factored(
                            queries: qAttn, states: [blk, hid], sharedH: sharedH,
                            messages: factored, dtype: dtype)
                    })
                let refMixed = Inkling2ResidualMix.mix(queries: qAttn, states: [blk, hid])
                let refH = sharedH ? refMixed[.ellipsis, 0, 0...] : refMixed
                #expect(Self.bitsEqual(amg.h, refH), "attnMixGate3Factored h sharedH=\(sharedH)")
                let refGi: [MLXArray] = (0 ..< 3).map { idx in
                    let hSlice = sharedH ? refH : refH[.ellipsis, idx, 0...]
                    let mSlice = fullMessages[.ellipsis, idx, 0...]
                    return Inkling2GateInput.normalized(hSlice, mSlice, dtype: dtype)
                }
                #expect(Self.bitsEqual(amg.gi0, refGi[0]), "amg.gi0 sharedH=\(sharedH)")
                #expect(Self.bitsEqual(amg.gi1, refGi[1]), "amg.gi1 sharedH=\(sharedH)")
                #expect(Self.bitsEqual(amg.gi2, refGi[2]), "amg.gi2 sharedH=\(sharedH)")

                // 6. messageGateNormCast3 & messageGateNormCast3Factored vs STAGE_FUSION=0
                let g0 = Inkling2RowExact.matmul(amg.gi0, transposedWeight: g0Mod.down)
                let g1 = Inkling2RowExact.matmul(amg.gi1, transposedWeight: g1Mod.down)
                let g2 = Inkling2RowExact.matmul(amg.gi2, transposedWeight: g2Mod.down)

                let mg3 = try #require(
                    Inkling2StageFusion.$override.withValue(true) {
                        Inkling2StageFusion.messageGateNormCast3(
                            g0, g1, g2, gates: (g0Mod, g1Mod, g2Mod), h: refH, sharedH: sharedH,
                            messages: fullMessages, norms: (norm0, norm1, norm2), dtype: dtype)
                    })
                let mg3Fact = try #require(
                    Inkling2StageFusion.$override.withValue(true) {
                        Inkling2StageFusion.messageGateNormCast3Factored(
                            g0, g1, g2, gates: (g0Mod, g1Mod, g2Mod), h: refH, sharedH: sharedH,
                            messages: factored, norms: (norm0, norm1, norm2), dtype: dtype)
                    })
                let refMg: [MLXArray] = Inkling2StageFusion.$override.withValue(false) {
                    let gs = [g0, g1, g2]
                    let mods = [g0Mod, g1Mod, g2Mod]
                    let norms = [norm0, norm1, norm2]
                    return (0 ..< 3).map { idx in
                        let hSlice = sharedH ? refH : refH[.ellipsis, idx, 0...]
                        let mSlice = fullMessages[.ellipsis, idx, 0...]
                        let gf = gs[idx].asType(.float32)
                        let fl = Inkling2RowExact.fp32Rows(gf, mods[idx].forget)
                        let gl = Inkling2RowExact.fp32Rows(gf, mods[idx].gain)
                        let y =
                            Inkling2Fused.active
                            ? Inkling2Fused.messageGateTail(hSlice, mSlice, f: fl, g: gl)
                            : (1 - tanh(fl)) * hSlice + tanh(gl) * mSlice
                        return norms[idx](y).asType(dtype)
                    }
                }
                #expect(Self.bitsEqual(mg3.0, refMg[0]), "mg3.0 sharedH=\(sharedH)")
                #expect(Self.bitsEqual(mg3.1, refMg[1]), "mg3.1 sharedH=\(sharedH)")
                #expect(Self.bitsEqual(mg3.2, refMg[2]), "mg3.2 sharedH=\(sharedH)")
                #expect(Self.bitsEqual(mg3Fact.0, refMg[0]), "mg3Fact.0 sharedH=\(sharedH)")
                #expect(Self.bitsEqual(mg3Fact.1, refMg[1]), "mg3Fact.1 sharedH=\(sharedH)")
                #expect(Self.bitsEqual(mg3Fact.2, refMg[2]), "mg3Fact.2 sharedH=\(sharedH)")
            }

            // 7. postAttnConvMixGate1Factored vs STAGE_FUSION=0 (conv + residual + mix + gateInput)
            let stPacGate = Inkling2ProjectionFusionTests.ConvState()
            let pacGate = try #require(
                Inkling2StageFusion.$override.withValue(true) {
                    Inkling2ResidualMix.postAttnConvMixGate1Factored(
                        conv, attended: attH, hidden: hid, isBlockBoundary: false,
                        mlpBlocks: [blk], queries: mlpQ, messages: factored, dtype: dtype,
                        slot: 0, state: stPacGate)
                })
            let refMlpIn = Inkling2ResidualMix.mix(queries: mlpQ, states: [blk, resRef])[
                .ellipsis, 0, 0...]
            let refMlpGi = Inkling2GateInput.normalized(
                refMlpIn, fullMessages[.ellipsis, 3, 0...], dtype: dtype)
            #expect(Self.bitsEqual(pacGate.residual, resRef), "pacGate residual 0-ULP")
            #expect(
                Self.bitsEqual(
                    stPacGate.states[Inkling2ConvKind.postAttention.rawValue]!, convNextRef),
                "pacGate convState 0-ULP")
            #expect(Self.bitsEqual(pacGate.mlpIn, refMlpIn), "pacGate mlpIn 0-ULP")
            #expect(Self.bitsEqual(pacGate.gi, refMlpGi), "pacGate gi 0-ULP")
        }

        /// Production-shape (`qHeads = 24`, `kvHeads = 4`, `headDim = 128`, `rDim = 16`, `L = 40`)
        /// bit-for-bit (`0-ULP`) parity of `Inkling2ProjectionFusion.prepareAll` (both fresh and
        /// carried conv state, with `LogScale.positions`) against the `STAGE_FUSION=0` unfused
        /// clip + convolution + norm reference.
        @Test func projectionFusionPrepareAllMatchesUnfusedBaselineBitForBit() throws {
            let (b, l, qHeads, kvHeads, headDim, rDim) = (1, 40, 24, 4, 128, 16)
            let kvC = kvHeads * headDim
            let dtype = DType.bfloat16
            let qkThreshold: Float = 22.627417
            let relThreshold: Float = 8.0
            let eps: Float = 1e-6
            let floor = 64
            let alpha: Float = 0.2

            let qClip = Inkling2ScaledL2Clip(
                heads: qHeads, dimensions: headDim, threshold: qkThreshold)
            let rClip = Inkling2ScaledL2Clip(
                heads: qHeads, dimensions: rDim, threshold: relThreshold)
            try qClip.update(
                parameters: ModuleParameters.unflattened([
                    (
                        "scale",
                        (MLXRandom.normal([qHeads, headDim], key: MLXRandom.key(201)) * 0.2 + 1)
                            .asType(dtype)
                    )
                ]), verify: [.all])
            try rClip.update(
                parameters: ModuleParameters.unflattened([
                    (
                        "scale",
                        (MLXRandom.normal([qHeads, rDim], key: MLXRandom.key(202)) * 0.2 + 1)
                            .asType(dtype)
                    )
                ]), verify: [.all])

            let kConv = Inkling2ShortConvolution(channels: kvC, kernel: 4)
            let vConv = Inkling2ShortConvolution(channels: kvC, kernel: 4)
            try kConv.update(
                parameters: ModuleParameters.unflattened([
                    (
                        "weight",
                        (MLXRandom.normal([kvC, 1, 4], key: MLXRandom.key(203)) * 0.2)
                            .asType(dtype)
                    )
                ]), verify: [.all])
            try vConv.update(
                parameters: ModuleParameters.unflattened([
                    (
                        "weight",
                        (MLXRandom.normal([kvC, 1, 4], key: MLXRandom.key(204)) * 0.2)
                            .asType(dtype)
                    )
                ]), verify: [.all])

            let qx = (MLXRandom.normal([b, l, qHeads * headDim], key: MLXRandom.key(205)) * 1.2)
                .asType(dtype)
            let rx = (MLXRandom.normal([b, l, qHeads * rDim], key: MLXRandom.key(206)) * 1.2)
                .asType(dtype)
            let sx = (MLXRandom.normal([b, l, qHeads], key: MLXRandom.key(207)) * 0.5)
                .asType(dtype)
            let kx = (MLXRandom.normal([b, l, kvC], key: MLXRandom.key(208)) * 1.2).asType(dtype)
            let vx = (MLXRandom.normal([b, l, kvC], key: MLXRandom.key(209)) * 1.2).asType(dtype)
            let positions = MLXArray((50 ..< (50 + l)).map(Int32.init)).reshaped(1, l)
            eval(
                qClip.scale, rClip.scale, kConv.weight, vConv.weight, qx, rx, sx, kx, vx, positions)

            for carried in [false, true] {
                let stFused = Inkling2ProjectionFusionTests.ConvState()
                let stRef = Inkling2ProjectionFusionTests.ConvState()
                if carried {
                    let prevK = (MLXRandom.normal([b, 3, kvC], key: MLXRandom.key(210)) * 0.5)
                        .asType(dtype)
                    let prevV = (MLXRandom.normal([b, 3, kvC], key: MLXRandom.key(211)) * 0.5)
                        .asType(dtype)
                    eval(prevK, prevV)
                    stFused.states[Inkling2ConvKind.key.rawValue] = prevK
                    stFused.states[Inkling2ConvKind.value.rawValue] = prevV
                    stRef.states[Inkling2ConvKind.key.rawValue] = prevK
                    stRef.states[Inkling2ConvKind.value.rawValue] = prevV
                }

                #expect(
                    Inkling2StageFusion.$override.withValue(false) {
                        Inkling2ProjectionFusion.prepareAll(
                            queryProducts: qx, queryClip: qClip,
                            relativeProducts: rx, relativeClip: rClip,
                            sinkProducts: sx,
                            keyConvolution: kConv, keyProducts: kx, keyInput: kx,
                            keyProjected: nil, qkThreshold: qkThreshold,
                            valueConvolution: vConv, valueProducts: vx, valueInput: vx,
                            valueProjected: nil, eps: eps,
                            kvHeads: kvHeads,
                            logScale: .positions(positions, floor: floor, alpha: alpha),
                            slot: 0, state: Inkling2ProjectionFusionTests.ConvState())
                    } == nil)

                let prepped = try #require(
                    Inkling2StageFusion.$override.withValue(true) {
                        Inkling2ProjectionFusion.prepareAll(
                            queryProducts: qx, queryClip: qClip,
                            relativeProducts: rx, relativeClip: rClip,
                            sinkProducts: sx,
                            keyConvolution: kConv, keyProducts: kx, keyInput: kx,
                            keyProjected: nil, qkThreshold: qkThreshold,
                            valueConvolution: vConv, valueProducts: vx, valueInput: vx,
                            valueProjected: nil, eps: eps,
                            kvHeads: kvHeads,
                            logScale: .positions(positions, floor: floor, alpha: alpha),
                            slot: 0, state: stFused)
                    })

                // STAGE_FUSION=0 reference path matching Inkling2Attention.swift:466-498.
                let tau =
                    1
                    + alpha
                    * log(
                        maximum(positions.asType(.float32) + 1, MLXArray(Float(floor)))
                            / Float(floor))
                let tauExpanded = tau.reshaped(b, l, 1, 1)
                let refQ =
                    (qClip(qx.reshaped(b, l, qHeads, headDim)).asType(.float32)
                    * tauExpanded).asType(dtype)
                let refR =
                    (rClip(rx.reshaped(b, l, qHeads, rDim)).asType(.float32)
                    * tauExpanded).asType(dtype)
                let (kOut, kNext) = kConv(kx, state: stRef.convState(slot: 0, .key))
                let (vOut, vNext) = vConv(vx, state: stRef.convState(slot: 0, .value))
                let refK = Inkling2Math.l2Clip(
                    kOut.reshaped(b, l, kvHeads, headDim), threshold: qkThreshold
                ).asType(dtype)
                let refV = Inkling2Math.unweightedRMSNorm(
                    vOut.reshaped(b, l, kvHeads, headDim), eps: eps
                ).asType(dtype)

                #expect(Self.bitsEqual(prepped.queries, refQ), "prepareAll Q carried=\(carried)")
                #expect(
                    Self.bitsEqual(prepped.relativeStates, refR),
                    "prepareAll R carried=\(carried)")
                #expect(Self.bitsEqual(prepped.sinks, sx), "prepareAll S carried=\(carried)")
                #expect(Self.bitsEqual(prepped.keys, refK), "prepareAll K carried=\(carried)")
                #expect(Self.bitsEqual(prepped.values, refV), "prepareAll V carried=\(carried)")
                #expect(
                    Self.bitsEqual(stFused.states[Inkling2ConvKind.key.rawValue]!, kNext),
                    "prepareAll key convState carried=\(carried)")
                #expect(
                    Self.bitsEqual(stFused.states[Inkling2ConvKind.value.rawValue]!, vNext),
                    "prepareAll value convState carried=\(carried)")
            }
        }

        /// `Inkling2PromptTail` final-layer pruning on a randomized (non-zero) model
        /// reproduces the final row of a full-sequence forward, AND a planted negative
        /// control (dropping the 3 preceding short-conv rows on the final layer) proves
        /// the test detects a wrong tail window.
        @Test func promptTailPruningMatchesFullSequenceLastRow() throws {
            let config = Inkling2ModelTests.config()
            let model = try Inkling2ModelTests.makeModel(seed: 17)
            try model.prepare()
            defer { model.model.invalidateDecodeProjections() }
            let tokens = Inkling2ModelTests.tokens(19, count: 80)

            let emb = model.model.embed(tokens)
            let (fullHidden, _) = model.model(
                embeddings: emb,
                state: Inkling2FullSequenceState(length: 80, positions: nil),
                lastRowOnly: false)
            let fullLastLogits = model.logits(fullHidden[0..., 79 ..< 80, 0...])

            // Sanity: randomized model produces non-trivial final-row logits and non-zero MLP output.
            #expect(abs(fullLastLogits).max().item(Float.self) > 1e-2)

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
            // (tail rows vs 80 rows) can differ by <= 1e-4 in FP32.
            let maxDiff = abs(prunedLogits - fullLastLogits).max().item(Float.self)
            #expect(maxDiff <= 1e-4, "prompt tail maxDiff=\(maxDiff)")

            // Negative control: feeding only the final row (tail=1 < kernel=4) starves
            // the final layer's 4-tap postMLP short convolution of its 3 context rows,
            // so logits MUST diverge from fullLastLogits (proving the parity check can fail).
            let lastLayer = model.model.layers[config.hiddenLayers - 1]
            let lastLayerInput = fullHidden
            let fullTailOut = lastLayer.mlp(
                lastLayer.mlpNorm(lastLayerInput[0..., 76 ..< 80, 0...]).asType(.float32))
            let (convFull, _) = lastLayer.postMLPConvolution(fullTailOut, state: nil)
            let (convStarved, _) = lastLayer.postMLPConvolution(
                fullTailOut[0..., 3 ..< 4, 0...], state: nil)
            let controlDiff = abs(
                convFull[0..., 3 ..< 4, 0...].asType(.float32) - convStarved.asType(.float32)
            ).max().item(Float.self)
            #expect(
                controlDiff > 1e-3,
                "negative control failed: starving postMLP conv should diverge, got \(controlDiff)")
        }

        /// Verifies N1: fused loop-gate weights cached in `Inkling2ExactFP32` during
        /// prefill on a randomized model are evicted when `invalidateDecodeProjections()` runs.
        @Test func fusedGateWeightsEvictedFromExactWeightCacheOnInvalidate() throws {
            let config = Inkling2ModelTests.config()
            let model = try Inkling2ModelTests.makeModel(seed: 23)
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

        /// Verifies P1-1: disabling `Inkling2ExactFP32`, `exactRouterActive`, or
        /// `exactWeightCacheActive` skips warming/populating `ExactWeightCache`
        /// during `prepare()` and `Inkling2ExactFP32.matmul(...)`.
        @Test func exactWeightCacheKillSwitchSkipsPopulationOnPrepareAndMatmul() throws {
            let model = try Inkling2ModelTests.makeModel(seed: 29)
            defer { model.model.invalidateDecodeProjections() }

            try Inkling2PrefillSwitches.$exactRouterOverride.withValue(false) {
                try Inkling2ExactFP32.$exactWeightCacheOverride.withValue(false) {
                    try model.prepare()
                }
            }
            for layer in model.model.layers {
                #expect(!Inkling2ExactFP32.hasCachedExactWeight(layer.mlp.router.weight))
                if let controllers = layer.controllers {
                    for gate in controllers.gates {
                        #expect(!Inkling2ExactFP32.hasCachedExactWeight(gate.forget))
                        #expect(!Inkling2ExactFP32.hasCachedExactWeight(gate.gain))
                        if let fused = gate.fusedWeight {
                            #expect(!Inkling2ExactFP32.hasCachedExactWeight(fused))
                        }
                    }
                }
            }

            let x = (MLXRandom.normal([16, 128], key: MLXRandom.key(311)) * 0.25).asType(.bfloat16)
            let w = (MLXRandom.normal([64, 128], key: MLXRandom.key(312)) * 0.05).asType(.bfloat16)
            eval(x, w)
            defer { Inkling2ExactFP32.invalidate(weights: [w]) }

            let noCache = Inkling2ExactFP32.$exactWeightCacheOverride.withValue(false) {
                Inkling2ExactFP32.matmul(x, transposedWeight: w)
            }
            eval(noCache)
            #expect(!Inkling2ExactFP32.hasCachedExactWeight(w))

            let offSwitch = Inkling2ExactFP32.$override.withValue(false) {
                Inkling2ExactFP32.matmul(x, transposedWeight: w)
            }
            eval(offSwitch)
            #expect(!Inkling2ExactFP32.hasCachedExactWeight(w))
            let maxDiff = abs(offSwitch - noCache).max().item(Float.self)
            #expect(maxDiff <= 1e-4, "offSwitch vs noCache maxDiff=\(maxDiff)")
        }

        /// Real GPU coverage for `B > 1` (`B = 2`) and short / non-tile-multiple
        /// sequence lengths (`L = 1, 7, 16, 17, 37`) on router, stage fusion, and randomized model forward.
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

            let norm = try Self.makeRandomNorm(hidden: hidden, seed: 403)
            eval(rWeight, rBias, norm.weight)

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

            // Full randomized Inkling2Model forward at B = 2 with non-tile-multiple L = 17 and L = 37.
            let config = Inkling2ModelTests.config()
            let model = try Inkling2ModelTests.makeModel(seed: 31)
            try model.prepare()
            defer { model.model.invalidateDecodeProjections() }

            for length in [17, 37] {
                let tokens = MLXArray(
                    (0 ..< (2 * length)).map { Int32(($0 * 7 + 3) % config.unpaddedVocabularySize) }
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
                #expect(abs(fusedOut.asType(.float32)).max().item(Float.self) > 1e-2)
                let diff = abs(fusedOut.asType(.float32) - plainOut.asType(.float32))
                    .max().item(Float.self)
                #expect(diff <= 1e-3, "B=2 L=\(length) maxDiff=\(diff)")
            }
        }

        /// Real GPU coverage for prompts longer than 2048 tokens (`L = 2100`) on
        /// production-shape exact router / stage fusion and randomized full-model `Inkling2PromptTail`.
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

            // End-to-end 2100-token randomized model forward with Inkling2PromptTail pruning.
            let config = Inkling2ModelTests.config()
            let model = try Inkling2ModelTests.makeModel(seed: 47)
            try model.prepare()
            defer { model.model.invalidateDecodeProjections() }

            let tokens = Inkling2ModelTests.tokens(53, count: length)
            let emb = model.model.embed(tokens)
            let (fullHidden, _) = model.model(
                embeddings: emb,
                state: Inkling2FullSequenceState(length: length, positions: nil),
                lastRowOnly: false)
            let fullLast = model.logits(fullHidden[0..., (length - 1) ..< length, 0...])
            #expect(abs(fullLast).max().item(Float.self) > 1e-2)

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
