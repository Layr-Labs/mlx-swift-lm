// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM

extension UnitTests {

    /// Production kill switches, `<= 24 KB` non-NAX threadgroup memory ceilings,
    /// and `w21RingBias` boundary predicates for the Inkling 2 decode codec and
    /// 8-SG paged attention stack.
    @Suite
    struct Inkling2DecodeSwitchesTests {

        @Test func killSwitchEnvironmentParsing() {
            let defaultOnKeys = [
                Inkling2DecodeSwitches.paged8Key,
                "DARKBLOOM_INKLING2_CODED_PROJECTIONS",
                "DARKBLOOM_INKLING2_W21_RING_BIAS",
                "DARKBLOOM_INKLING2_FUSED_ATTN_PREP",
                "DARKBLOOM_INKLING2_FUSED_LAYER",
                "DARKBLOOM_INKLING2_REFERENCE_ROUNDING",
                "DARKBLOOM_INKLING2_POSTMLP_1D",
                "DARKBLOOM_INKLING2_EXPERT_WTILE_UP",
                "DARKBLOOM_INKLING2_EXPERT_WTILE_DOWN",
                "DARKBLOOM_INKLING2_NVFP4_SC5",
                "DARKBLOOM_INKLING2_SC5_MODE6",
                "DARKBLOOM_INKLING2_MXFP8_SC3",
                "DARKBLOOM_INKLING2_MX_PLANE",
                "DARKBLOOM_INKLING2_PREFILL_OGATE_FUSED",
                "DARKBLOOM_INKLING2_PREFILL_UNEMBED",
                "DARKBLOOM_INKLING2_OPROJ_POSTATTN",
                "DARKBLOOM_INKLING2_DENSE_PREFILL",
                "DARKBLOOM_INKLING2_PREFILL_VALUE_STAGES",
                "DARKBLOOM_INKLING2_ROUTER_MMA_BURST",
                "DARKBLOOM_INKLING2_SC5_DIRECT_DOWN",
                "DARKBLOOM_INKLING2_W20_MX_FUSED_DOWN_POST",
                "DARKBLOOM_INKLING2_ATTN_DIRECT_PREFIX",
                "DARKBLOOM_INKLING2_ATTN_PAGE_MASK",
            ]
            for key in defaultOnKeys {
                #expect(Inkling2DecodeSwitches.envFlag(key, environment: [:]), "\(key) unset")
                for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                    #expect(
                        !Inkling2DecodeSwitches.envFlag(key, environment: [key: off]),
                        "\(key)=\(off)")
                }
                for on in ["1", "true", "TRUE", "on", "yes", " 1 ", "\ttrue\n"] {
                    #expect(
                        Inkling2DecodeSwitches.envFlag(key, environment: [key: on]),
                        "\(key)=\(on)")
                }
            }

            // Lossless decode codecs are opt-in (default OFF) until SlotSizingSnapshot budgets
            // the ~16.4 GiB resident codec sidecars alongside raw weights.
            let codecKey = Inkling2DecodeSwitches.losslessCodecKey
            #expect(
                !Inkling2DecodeSwitches.envFlag(codecKey, default: false, environment: [:]),
                "\(codecKey) must default OFF when unset")
            #expect(
                !Inkling2DecodeSwitches.envFlag(
                    codecKey, default: false, environment: [codecKey: "   "]))
            #expect(
                !Inkling2DecodeSwitches.envFlag(
                    codecKey, default: false, environment: [codecKey: "garbage"]))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                #expect(
                    !Inkling2DecodeSwitches.envFlag(
                        codecKey, default: false, environment: [codecKey: off]),
                    "\(codecKey)=\(off)")
            }
            for on in ["1", "true", "TRUE", "on", "yes", " 1 ", "\ttrue\n"] {
                #expect(
                    Inkling2DecodeSwitches.envFlag(
                        codecKey, default: false, environment: [codecKey: on]),
                    "\(codecKey)=\(on)")
            }
            if !Inkling2Env.isSet(codecKey) {
                #expect(!Inkling2DecodeSwitches.losslessCodecEnabled)
                #expect(!Inkling2DecodeSwitches.losslessCodecActive)
                #expect(!Inkling2BytesProjection.active)
            }

            // BF16 65,536-entry SwiGLU LUT is also opt-in (default OFF) and evictable.
            let lutKey = Inkling2Fused.lutSwiGLUKey
            #expect(
                !Inkling2DecodeSwitches.envFlag(lutKey, default: false, environment: [:]),
                "\(lutKey) must default OFF when unset")
            #expect(
                Inkling2DecodeSwitches.envFlag(
                    lutKey, default: false, environment: [lutKey: " 1 "]))
            if !Inkling2Env.isSet(lutKey) {
                #expect(!Inkling2Fused.lutSwiGLUEnabled)
                #expect(!Inkling2Fused.lutSwiGLUActive)
            }

            // 1-row router MMA_BURST yields whenever DARKBLOOM_INKLING2_ROUTER_RANK or _OPG
            // is explicitly set or DARKBLOOM_INKLING2_ROUTER_MMA_BURST=0.
            #expect(
                Inkling2Kernels.shouldUseOneRowRouterBurst(
                    rank: 1, opg: 2, rankExplicit: false, opgExplicit: false, burstEnabled: true))
            #expect(
                !Inkling2Kernels.shouldUseOneRowRouterBurst(
                    rank: 1, opg: 2, rankExplicit: true, opgExplicit: false, burstEnabled: true),
                "Explicit DARKBLOOM_INKLING2_ROUTER_RANK=1 must not be silently bypassed by MMA_BURST"
            )
            #expect(
                !Inkling2Kernels.shouldUseOneRowRouterBurst(
                    rank: 0, opg: 2, rankExplicit: false, opgExplicit: false, burstEnabled: true))
            #expect(
                !Inkling2Kernels.shouldUseOneRowRouterBurst(
                    rank: 1, opg: 4, rankExplicit: false, opgExplicit: false, burstEnabled: true))
            #expect(
                !Inkling2Kernels.shouldUseOneRowRouterBurst(
                    rank: 1, opg: 2, rankExplicit: false, opgExplicit: true, burstEnabled: true))
            #expect(
                !Inkling2Kernels.shouldUseOneRowRouterBurst(
                    rank: 1, opg: 2, rankExplicit: false, opgExplicit: false, burstEnabled: false))

            #expect(
                !Inkling2DecodeSwitches.envFlag(
                    "DARKBLOOM_INKLING2_CODEC_LOG", default: false, environment: [:]))
            #expect(
                Inkling2DecodeSwitches.envFlag(
                    "DARKBLOOM_INKLING2_CODEC_LOG", default: false,
                    environment: ["DARKBLOOM_INKLING2_CODEC_LOG": " 1 "]))
        }

        @Test func liveBitrevAndExpertGroupKnobParsers() {
            // Exercise `Inkling2ExpertWeightTiles.parseBitrevMode` directly (not only `envFlag`).
            #expect(Inkling2ExpertWeightTiles.parseBitrevMode(nil) == 1)
            #expect(Inkling2ExpertWeightTiles.parseBitrevMode("") == 1)
            #expect(Inkling2ExpertWeightTiles.parseBitrevMode("   ") == 1)
            for off in ["0", " 0 ", "false", "FALSE", "\toff\n", "no"] {
                #expect(
                    Inkling2ExpertWeightTiles.parseBitrevMode(off) == 0,
                    "DEC_BITREV=\(off) must parse to 0")
            }
            #expect(Inkling2ExpertWeightTiles.parseBitrevMode("1") == 1)
            #expect(Inkling2ExpertWeightTiles.parseBitrevMode(" 1 ") == 1)
            #expect(Inkling2ExpertWeightTiles.parseBitrevMode("2") == 2)
            #expect(Inkling2ExpertWeightTiles.parseBitrevMode(" 2\n") == 2)
            #expect(Inkling2ExpertWeightTiles.parseBitrevMode("99") == 1)
            #expect(Inkling2ExpertWeightTiles.parseBitrevMode("invalid") == 1)

            // Exercise `Inkling2Kernels.expertGroupKnob` directly for `DARKBLOOM_INKLING2_MOE_PLANE_STREAM`
            // including whitespace trimming via `Inkling2Env`.
            let streamKey = "DARKBLOOM_INKLING2_MOE_PLANE_STREAM"
            #expect(Inkling2Kernels.expertGroupKnob(streamKey, default: 1, environment: [:]) == 1)
            #expect(
                Inkling2Kernels.expertGroupKnob(
                    streamKey, default: 1, environment: [streamKey: "0"]) == 0)
            #expect(
                Inkling2Kernels.expertGroupKnob(
                    streamKey, default: 1, environment: [streamKey: " 0\n"]) == 0)
            #expect(
                Inkling2Kernels.expertGroupKnob(
                    streamKey, default: 1, environment: [streamKey: "1"]) == 1)
            #expect(
                Inkling2Kernels.expertGroupKnob(
                    streamKey, default: 1, environment: [streamKey: " 1 "]) == 1)
            #expect(
                Inkling2Kernels.expertGroupKnob(
                    streamKey, default: 1, environment: [streamKey: "2"]) == 1)
            #expect(
                Inkling2Kernels.expertGroupKnob(
                    streamKey, default: 1, environment: [streamKey: "bad"]) == 1)
        }

        @Test func taskLocalKillSwitchesDisableTargets() {
            let probeWeight = MLXArray.zeros([128, 128], dtype: .bfloat16)
            Inkling2DecodeSwitches.$losslessCodecOverride.withValue(false) {
                #expect(!Inkling2DecodeSwitches.losslessCodecActive)
                #expect(!Inkling2BytesProjection.active)
                #expect(!Inkling2BytesProjection.projectionPairsEnabled)
                #expect(Inkling2BytesProjection.coded(probeWeight) == nil)
            }

            Inkling2DecodeSwitches.$paged8Override.withValue(false) {
                #expect(!Inkling2DecodeSwitches.paged8Active)
                #expect(!Inkling2PagedAttention.fusedAttnPrepActive)
            }

            Inkling2PagedAttention.$w21RingBiasOverride.withValue(false) {
                #expect(!Inkling2PagedAttention.w21RingBiasActive)
            }
        }

        @Test func nonNAXThreadgroupMemoryCapsAt24KB() {
            let limit = Inkling2DecodeSwitches.nonNAXThreadgroupLimit
            #expect(limit == 24_576)

            // 1. Fused one-row router (`routerFusedKernel`): production H=2304, E=128, topK=8, BF16.
            let oneRowOpg2 = Inkling2Kernels.routerFusedOneRowThreadgroupBytes(
                opg: 2, k: 2304, weightItemSize: 2, inputItemSize: 2,
                experts: 128, topK: 8, rank: true)
            let oneRowOpg4E128 = Inkling2Kernels.routerFusedOneRowThreadgroupBytes(
                opg: 4, k: 2304, weightItemSize: 2, inputItemSize: 2,
                experts: 128, topK: 8, rank: true)
            let oneRowOpg4E256 = Inkling2Kernels.routerFusedOneRowThreadgroupBytes(
                opg: 4, k: 2304, weightItemSize: 2, inputItemSize: 2,
                experts: 256, topK: 8, rank: true)
            let oneRowOpg8 = Inkling2Kernels.routerFusedOneRowThreadgroupBytes(
                opg: 8, k: 2304, weightItemSize: 2, inputItemSize: 2,
                experts: 128, topK: 8, rank: true)
            #expect(oneRowOpg2 <= limit)
            #expect(oneRowOpg4E128 <= limit)
            #expect(oneRowOpg4E256 > limit)
            #expect(oneRowOpg8 > limit)

            // 2. Fused multi-row router (`routerFusedMultiKernel`): MMA burst & non-MMA overrides.
            for rows in 1 ... 8 {
                let burstBytes = Inkling2Kernels.routerFusedMultiRowThreadgroupBytes(
                    mmaBurst: true, opg: 8, k: 2304, weightItemSize: 2, sk: 8,
                    experts: 128, topK: 8, rows: rows, threads: 256, planOn: rows >= 2)
                #expect(
                    burstBytes <= limit,
                    "routerFusedMulti mmaBurst rows=\(rows) uses \(burstBytes) B")
            }
            let nonBurstOpg8 = Inkling2Kernels.routerFusedMultiRowThreadgroupBytes(
                mmaBurst: false, opg: 8, k: 2304, weightItemSize: 2, sk: 4,
                experts: 128, topK: 8, rows: 2, threads: 128, planOn: true)
            #expect(nonBurstOpg8 > limit)

            // 3. Fused mix + down (`mixDownKernel`): BF16 fits <= 24 KB; FP32 non-MMA at H=2304 exceeds 24 KB and must fall back.
            for s in 1 ... 7 {
                for nq in [0, 1, 3] {
                    for outs in [8, 16] {
                        let mmaBytes = Inkling2Kernels.mixDownThreadgroupBytes(
                            hidden: 2304, poItemSize: 2, mmaDown: true, outs: outs, s: s, nq: nq)
                        #expect(
                            mmaBytes <= limit,
                            "mixDown MMA s=\(s) nq=\(nq) outs=\(outs) uses \(mmaBytes) B")
                    }
                    let bf16PlainBytes = Inkling2Kernels.mixDownThreadgroupBytes(
                        hidden: 2304, poItemSize: 2, mmaDown: false, outs: 8, s: s, nq: nq)
                    #expect(
                        bf16PlainBytes <= limit,
                        "mixDown BF16 plain s=\(s) nq=\(nq) uses \(bf16PlainBytes) B")
                }
            }
            let fp32PlainOverflow = Inkling2Kernels.mixDownThreadgroupBytes(
                hidden: 2304, poItemSize: 4, mmaDown: false, outs: 8, s: 7, nq: 3)
            #expect(fp32PlainOverflow > limit)

            // 4. Staged input buffer in `transformedGemvKernel` (default XPAD vs oversized XPAD override).
            let stageDefault = Inkling2Kernels.transformedStageThreadgroupBytes(
                k: 2304, itemSize: 2, xpad: 8)
            let stageOversized = Inkling2Kernels.transformedStageThreadgroupBytes(
                k: 2304, itemSize: 2, xpad: 256)
            #expect(stageDefault <= limit)
            #expect(stageOversized > limit)

            // 5. 8-SG paged attention kernels (`split8Body`/`fused8Body`, `sequential8Body`, `fused8PrepBody`).
            #expect(Inkling2PagedAttention.split8ThreadgroupBytes(headDim: 128) <= limit)
            #expect(Inkling2PagedAttention.sequential8ThreadgroupBytes(headDim: 128) <= limit)
            #expect(
                Inkling2PagedAttention.fused8PrepThreadgroupBytes(
                    headDim: 128, relativeWidth: 16, elementSize: 2) <= limit)
            #expect(
                Inkling2PagedAttention.fused8PrepThreadgroupBytes(
                    headDim: 128, relativeWidth: 16, elementSize: 4) <= limit)
            #expect(
                Inkling2PagedAttention.fused8PrepThreadgroupBytes(
                    headDim: 256, relativeWidth: 16, elementSize: 2) > limit)
        }

        @Test func w21RingBiasBoundaryAndFallback() {
            func check(_ l: Int, extent: Int = 1024, b: Int = 1) -> Bool {
                Inkling2PagedAttention.usesW21RingBias(
                    prefillReg8: true, b: b, tokenMajor: true, dtype: .bfloat16,
                    qpt: 16, gqa: 3, relativeWidth: 16, extent: extent, l: l)
            }

            Inkling2PagedAttention.$w21RingBiasOverride.withValue(true) {
                #expect(!check(63))
                #expect(check(64))
                #expect(check(1024))
                #expect(!check(1025))
                #expect(!check(2048))
                #expect(!check(4096))
                #expect(!check(256, extent: 512))
                #expect(!check(256, b: 2))
            }

            Inkling2PagedAttention.$w21RingBiasOverride.withValue(false) {
                #expect(!check(64))
                #expect(!check(1024))
                #expect(!check(2048))
                #expect(!check(4096))
            }
        }
    }
}
