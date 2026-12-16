// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {

    /// Production switches, opt-in default-OFF NAX & Layer-0 precompute RAM gates,
    /// unified `Inkling2Env` parsing across all 15+ switches, transient headroom
    /// budgeting, and `<= 24 KB` non-NAX threadgroup memory ceilings parsed directly
    /// from all 23 live non-NAX MSL kernel sources for PR 3.
    @Suite(.serialized)
    struct Inkling2CertifiedHeadAndL0SwitchesTests {

        @Test func certifiedHeadAndNaxSwitchParsing() {
            // 1. DARKBLOOM_INKLING2_CERTIFIED_HEAD + legacy DARKBLOOM_INKLING2_CERTIFIED (default ON).
            #expect(Inkling2Model.parseCertifiedEnabled(environment: [:]))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                #expect(
                    !Inkling2Model.parseCertifiedEnabled(
                        environment: [Inkling2Model.certifiedHeadKey: off]),
                    "DARKBLOOM_INKLING2_CERTIFIED_HEAD=\(off)")
                #expect(
                    !Inkling2Model.parseCertifiedEnabled(
                        environment: [Inkling2Model.certifiedLegacyKey: off]),
                    "DARKBLOOM_INKLING2_CERTIFIED=\(off)")
            }
            for on in ["1", "true", "TRUE", "on", "yes", " 1 ", "\ttrue\n"] {
                #expect(
                    Inkling2Model.parseCertifiedEnabled(
                        environment: [Inkling2Model.certifiedHeadKey: on]),
                    "DARKBLOOM_INKLING2_CERTIFIED_HEAD=\(on)")
            }

            // 2. DARKBLOOM_CERTIFIED_TOKENS (CBv2 seam, default ON).
            #expect(CBv2CertifiedTokenRequest.parseEnabled(nil))
            #expect(CBv2CertifiedTokenRequest.parseEnabled("   "))
            for off in ["0", "false", "off", "no", " 0 ", "\tno\n"] {
                #expect(
                    !CBv2CertifiedTokenRequest.parseEnabled(off),
                    "DARKBLOOM_CERTIFIED_TOKENS=\(off)")
            }
            #expect(CBv2CertifiedTokenRequest.parseEnabled(" 1 "))

            // 3. DARKBLOOM_INKLING2_CERTIFIED_NAX (M5 NAX greedy head, default OFF).
            let naxKey = Inkling2CertifiedHead.naxSwitchKey
            #expect(!Inkling2CertifiedHead.parseNaxEnabled(environment: [:]))
            #expect(!Inkling2CertifiedHead.parseNaxEnabled(environment: [naxKey: "   "]))
            for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                #expect(
                    !Inkling2CertifiedHead.parseNaxEnabled(environment: [naxKey: off]),
                    "\(naxKey)=\(off)")
            }
            for on in ["1", "true", "TRUE", "on", "yes", " 1 ", "\ttrue\n"] {
                #expect(
                    Inkling2CertifiedHead.parseNaxEnabled(environment: [naxKey: on]),
                    "\(naxKey)=\(on)")
            }
            if !Inkling2Env.isSet(naxKey) {
                #expect(!Inkling2CertifiedHead.naxEnabled)
                #expect(!Inkling2CertifiedHead.naxActive)
            }

            // 4–8. All remaining certified-head boolean switches.
            #expect(Inkling2CertifiedHead.parseLm16WarpBlkEnabled(environment: [:]))
            #expect(
                !Inkling2CertifiedHead.parseLm16WarpBlkEnabled(
                    environment: ["DARKBLOOM_INKLING2_LM16_WARPBLK": " 0 "]))
            #expect(
                Inkling2CertifiedHead.parseLm16WarpBlkEnabled(
                    environment: ["DARKBLOOM_INKLING2_LM16_WARPBLK": "yes"]))

            #expect(Inkling2CertifiedHead.parseCertifiedLm16P2(environment: [:]))
            #expect(
                !Inkling2CertifiedHead.parseCertifiedLm16P2(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_LM16_P2": "false"]))
            #expect(
                Inkling2CertifiedHead.parseCertifiedLm16P2(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_LM16_P2": "1"]))

            #expect(!Inkling2CertifiedHead.parseLm16SlcTouch(environment: [:]))
            #expect(
                Inkling2CertifiedHead.parseLm16SlcTouch(
                    environment: ["DARKBLOOM_INKLING2_LM16_SLC_TOUCH": " 1 "]))
            #expect(
                !Inkling2CertifiedHead.parseLm16SlcTouch(
                    environment: ["DARKBLOOM_INKLING2_LM16_SLC_TOUCH": "off"]))

            #expect(Inkling2CertifiedHead.parseTauSpeculativeSearch(environment: [:]))
            #expect(
                !Inkling2CertifiedHead.parseTauSpeculativeSearch(
                    environment: ["DARKBLOOM_INKLING2_TAU_SPEC_SEARCH": " 0 "]))
            #expect(
                Inkling2CertifiedHead.parseTauSpeculativeSearch(
                    environment: ["DARKBLOOM_INKLING2_TAU_SPEC_SEARCH": "true"]))

            #expect(!Inkling2CertifiedHead.parseForceRaceFallback(environment: [:]))
            #expect(
                Inkling2CertifiedHead.parseForceRaceFallback(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_FORCE_FALLBACK": " 1 "]))
            #expect(
                !Inkling2CertifiedHead.parseForceRaceFallback(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_FORCE_FALLBACK": "no"]))

            // 9–15. All integer and bitmask switches with bounded domain checks.
            #expect(Inkling2CertifiedHead.parseCertifiedBM(environment: [:]) == 8)
            #expect(
                Inkling2CertifiedHead.parseCertifiedBM(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_BM": " 4\n"]) == 4)
            #expect(
                Inkling2CertifiedHead.parseCertifiedBM(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_BM": "99"]) == 8)

            #expect(Inkling2CertifiedHead.parseCertTailOpt(environment: [:]) == 6)
            #expect(
                Inkling2CertifiedHead.parseCertTailOpt(
                    environment: ["DARKBLOOM_INKLING2_CERT_TAIL_OPT": " 0 "]) == 0)
            #expect(
                Inkling2CertifiedHead.parseCertTailOpt(
                    environment: ["DARKBLOOM_INKLING2_CERT_TAIL_OPT": "7"]) == 7)
            for outOfDomain in ["-1", "8", "999", "false"] {
                #expect(
                    Inkling2CertifiedHead.parseCertTailOpt(
                        environment: ["DARKBLOOM_INKLING2_CERT_TAIL_OPT": outOfDomain]) == 6,
                    "out-of-domain certTailOpt=\(outOfDomain) must fall back to default 6")
            }

            #expect(Inkling2CertifiedHead.parseCertOpt(environment: [:]) == 2)
            #expect(
                Inkling2CertifiedHead.parseCertOpt(
                    environment: ["DARKBLOOM_INKLING2_CERT_OPT": " 0 "]) == 0)
            for outOfDomain in ["-1", "8", "false"] {
                #expect(
                    Inkling2CertifiedHead.parseCertOpt(
                        environment: ["DARKBLOOM_INKLING2_CERT_OPT": outOfDomain]) == 2)
            }

            #expect(Inkling2CertifiedHead.parseNaxSlcTouchMB(environment: [:]) == 4)
            #expect(
                Inkling2CertifiedHead.parseNaxSlcTouchMB(
                    environment: ["DARKBLOOM_INKLING2_NAX_SLC_TOUCH_MB": " 0 "]) == 0)
            #expect(
                Inkling2CertifiedHead.parseNaxSlcTouchMB(
                    environment: ["DARKBLOOM_INKLING2_NAX_SLC_TOUCH_MB": "256"]) == 256)
            for outOfDomain in ["-1", "257", "999999999", "bogus"] {
                #expect(
                    Inkling2CertifiedHead.parseNaxSlcTouchMB(
                        environment: ["DARKBLOOM_INKLING2_NAX_SLC_TOUCH_MB": outOfDomain]) == 4,
                    "out-of-domain naxSlcTouchMB=\(outOfDomain) must fall back to default 4")
            }

            #expect(Inkling2CertifiedHead.parseNaxRc1Cap(environment: [:]) == 512)
            #expect(
                Inkling2CertifiedHead.parseNaxRc1Cap(
                    environment: ["DARKBLOOM_INKLING2_CERT_RC1_CAP": " 256 "]) == 256)
            #expect(
                Inkling2CertifiedHead.parseNaxRc1Cap(
                    environment: ["DARKBLOOM_INKLING2_CERT_RC1_CAP": "999"]) == 512)

            #expect(Inkling2Model.parseCertifiedRowLimit(environment: [:]) == 8)
            #expect(
                Inkling2Model.parseCertifiedRowLimit(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_ROWS": " 16 "]) == 16)
            #expect(
                Inkling2Model.parseCertifiedRowLimit(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_ROWS": "-5"]) == 0)
            #expect(
                Inkling2Model.parseCertifiedRowLimit(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_ROWS": "999"]) == 64)

            #expect(Inkling2Model.parseCertifiedRaceRowLimit(environment: [:]) == 8)
            #expect(
                Inkling2Model.parseCertifiedRaceRowLimit(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_RACE_ROWS": " 4 "]) == 4)
            #expect(
                Inkling2Model.parseCertifiedRaceRowLimit(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_RACE_ROWS": "-1"]) == 0)
            #expect(
                Inkling2Model.parseCertifiedRaceRowLimit(
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_RACE_ROWS": "128"]) == 64)
        }

        @Test func layer0PrecomputeDefaultOffRamGateAndOptInSwitches() {
            let gib: UInt64 = 1024 * 1024 * 1024
            let threshold = Inkling2Layer0Precompute.minimumPhysicalMemoryBytes
            #expect(threshold == 96 * gib)

            // Exercise the single production gate `Inkling2Layer0Precompute.isActive(...)` directly.
            // Default OFF across ALL RAM sizes (including >= 96 GiB) until d-inference budgets
            // the 6.000 GiB residency in SlotSizingSnapshot.
            let memorySizes: [UInt64] = [
                16 * gib, 32 * gib, 64 * gib, threshold - 1, threshold, 128 * gib, 512 * gib,
            ]
            for mem in memorySizes {
                #expect(
                    !Inkling2Layer0Precompute.isActive(physicalMemory: mem, environment: [:]),
                    "must default OFF on \(mem / gib) GiB host")
                #expect(
                    !Inkling2Layer0Precompute.isActive(
                        table: .firstVisit, physicalMemory: mem, environment: [:]))
                #expect(
                    !Inkling2Layer0Precompute.isActive(
                        table: .seedTable, physicalMemory: mem, environment: [:]))
            }
            if !Inkling2Env.isSet(Inkling2Layer0Precompute.masterSwitchKey) {
                #expect(!Inkling2Layer0Precompute.enabledFromEnvironment)
                #expect(!Inkling2Layer0Precompute.isActive(physicalMemory: 512 * gib))
            }

            // Explicit opt-in (=1) MUST still respect the < 96 GiB physical memory floor.
            for mem in [16 * gib, 32 * gib, 64 * gib, threshold - 1] {
                #expect(
                    !Inkling2Layer0Precompute.isActive(
                        physicalMemory: mem,
                        environment: [Inkling2Layer0Precompute.masterSwitchKey: "1"]),
                    "even explicit =1 must respect < 96 GiB floor")
            }

            // Explicit opt-in on >= 96 GiB hosts enables unless a per-table switch disables it.
            for mem in [threshold, 128 * gib, 192 * gib, 512 * gib] {
                for on in ["1", "true", "TRUE", "on", "yes", " 1 ", "\ttrue\n"] {
                    #expect(
                        Inkling2Layer0Precompute.isActive(
                            physicalMemory: mem,
                            environment: [Inkling2Layer0Precompute.masterSwitchKey: on]),
                        "opt-in \(on) on \(mem / gib) GiB")
                }
                for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                    #expect(
                        !Inkling2Layer0Precompute.isActive(
                            physicalMemory: mem,
                            environment: [Inkling2Layer0Precompute.masterSwitchKey: off]),
                        "off \(off) on \(mem / gib) GiB")
                }
                #expect(
                    Inkling2Layer0Precompute.isActive(
                        table: .firstVisit, physicalMemory: mem,
                        environment: [Inkling2Layer0Precompute.masterSwitchKey: "1"]))
                #expect(
                    !Inkling2Layer0Precompute.isActive(
                        table: .firstVisit, physicalMemory: mem,
                        environment: [
                            Inkling2Layer0Precompute.masterSwitchKey: "1",
                            Inkling2Layer0Precompute.firstVisitSwitchKey: " 0 ",
                        ]))
                #expect(
                    !Inkling2Layer0Precompute.isActive(
                        table: .seedTable, physicalMemory: mem,
                        environment: [
                            Inkling2Layer0Precompute.masterSwitchKey: "1",
                            Inkling2Layer0Precompute.seedTableSwitchKey: "false",
                        ]))
            }

            // Transient peak budgeting: reject when peakBytes exceeds working-set headroom even
            // when retained `bytes` alone is small.
            #expect(
                !Inkling2Layer0Precompute.hasDeviceHeadroom(
                    bytes: 4096, peakBytes: Int.max / 4, largestBuffer: 4096))
            #expect(
                !Inkling2Layer0Precompute.hasDeviceHeadroom(
                    bytes: 0, peakBytes: 4096, largestBuffer: 4096))
        }

        @Test func nonNAXMetalKernelsStayWithin24KBThreadgroupCeiling() {
            let limit = Inkling2DecodeSwitches.nonNAXThreadgroupLimit
            #expect(limit == 24_576)

            // Parsed directly from the live MSL `threadgroup` array declarations registered
            // by EVERY non-NAX kernel in Inkling2BytesCertified.swift (all 23 kernels).
            let certifiedBytes = Inkling2CertifiedHead.nonNAXKernelThreadgroupBytes()
            #expect(certifiedBytes.count == 23)
            let zeroThreadgroupKernels: Set<String> = [
                "inkling2_certified_compact_fast",
                "inkling2_certified_compact",
                "inkling2_certified_scores",
                "inkling2_certified_race_final",
                "inkling2_certified_mask",
            ]
            for (name, bytes) in certifiedBytes {
                if zeroThreadgroupKernels.contains(name) {
                    #expect(bytes == 0, "expected 0 B threadgroup for \(name), got \(bytes)")
                } else {
                    #expect(bytes > 0, "expected non-zero threadgroup declaration for \(name)")
                }
                #expect(
                    bytes <= limit,
                    "Inkling2CertifiedHead non-NAX kernel \(name) uses \(bytes) B > \(limit) B")
            }

            // Negative control: verify the live MSL parser ignores comments, evaluates arithmetic
            // expressions, and catches oversized declarations (> 24 KB).
            let oversized = Inkling2CertifiedHead.threadgroupBytes(
                inKernelSource: """
                    // threadgroup float ignoredInComment[99999];
                    /* threadgroup float alsoIgnored[99999]; */
                    threadgroup float oversized[(4 + 4) * 1024];
                    """,
                constants: [:])
            #expect(oversized == 32_768)
            #expect(oversized > limit)

            // M5 NAX exact stage must match Inkling2Kernels.rowProduct's splitK(K) reduction.
            for k in [32, 64, 256, 512, 1024, 2304, 4096] {
                #expect(
                    Inkling2CertifiedHead.naxExactStageSplitK(k) == Inkling2Kernels.splitK(k),
                    "NAX exact stage splitK must match rowProduct splitK for K=\(k)")
            }
        }
    }
}
