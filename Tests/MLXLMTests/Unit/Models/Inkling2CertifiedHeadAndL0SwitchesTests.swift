// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {

    /// Production switches, opt-in default-OFF NAX & Layer-0 precompute RAM gates,
    /// unified `Inkling2Env` parsing, and `<= 24 KB` non-NAX threadgroup memory
    /// ceilings parsed directly from live MSL kernel sources for PR 3.
    @Suite
    struct Inkling2CertifiedHeadAndL0SwitchesTests {

        @Test func certifiedHeadAndNaxSwitchParsing() {
            // Exercise Inkling2Model.parseCertifiedEnabled directly (whitespace-trimmed).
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

            // M5 NAX greedy head is opt-in (default OFF) until M5 silicon runs verify Stage 1,
            // seed prep, and end-to-end greedyNax parity.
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

            // Exercise CBv2CertifiedTokenRequest.parseEnabled directly.
            #expect(CBv2CertifiedTokenRequest.parseEnabled(nil))
            for off in ["0", "false", "off", "no", " 0 ", "\tno\n"] {
                #expect(
                    !CBv2CertifiedTokenRequest.parseEnabled(off),
                    "DARKBLOOM_CERTIFIED_TOKENS=\(off)")
            }
            #expect(CBv2CertifiedTokenRequest.parseEnabled(" 1 "))

            // Exercise Inkling2CertifiedHead.parseIntSwitch directly (including integer bitmasks
            // DARKBLOOM_INKLING2_CERT_TAIL_OPT default 6, DARKBLOOM_INKLING2_CERT_OPT default 2,
            // DARKBLOOM_INKLING2_CERTIFIED_BM default 8, DARKBLOOM_INKLING2_NAX_SLC_TOUCH_MB
            // default 4, and DARKBLOOM_INKLING2_CERT_RC1_CAP default 512).
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_CERTIFIED_BM", default: 8, valid: { $0 == 4 || $0 == 8 },
                    environment: [:]) == 8)
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_CERTIFIED_BM", default: 8, valid: { $0 == 4 || $0 == 8 },
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_BM": " 4\n"]) == 4)
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_CERTIFIED_BM", default: 8, valid: { $0 == 4 || $0 == 8 },
                    environment: ["DARKBLOOM_INKLING2_CERTIFIED_BM": "99"]) == 8)
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_CERT_TAIL_OPT", default: 6, valid: { $0 >= 0 },
                    environment: [:]) == 6)
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_CERT_TAIL_OPT", default: 6, valid: { $0 >= 0 },
                    environment: ["DARKBLOOM_INKLING2_CERT_TAIL_OPT": " 0 "]) == 0)
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_CERT_TAIL_OPT", default: 6, valid: { $0 >= 0 },
                    environment: ["DARKBLOOM_INKLING2_CERT_TAIL_OPT": "false"]) == 6)
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_CERT_OPT", default: 2, valid: { (0 ... 7).contains($0) },
                    environment: [:]) == 2)
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_CERT_OPT", default: 2, valid: { (0 ... 7).contains($0) },
                    environment: ["DARKBLOOM_INKLING2_CERT_OPT": " 0 "]) == 0)
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_CERT_OPT", default: 2, valid: { (0 ... 7).contains($0) },
                    environment: ["DARKBLOOM_INKLING2_CERT_OPT": "false"]) == 2)
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_NAX_SLC_TOUCH_MB", default: 4, valid: { $0 >= 0 },
                    environment: ["DARKBLOOM_INKLING2_NAX_SLC_TOUCH_MB": " 0 "]) == 0)
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_CERT_RC1_CAP", default: 512,
                    valid: { (0 ... 512).contains($0) },
                    environment: ["DARKBLOOM_INKLING2_CERT_RC1_CAP": " 256 "]) == 256)
            #expect(
                Inkling2CertifiedHead.parseIntSwitch(
                    "DARKBLOOM_INKLING2_CERT_RC1_CAP", default: 512,
                    valid: { (0 ... 512).contains($0) },
                    environment: ["DARKBLOOM_INKLING2_CERT_RC1_CAP": "999"]) == 512)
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
        }

        @Test func nonNAXMetalKernelsStayWithin24KBThreadgroupCeiling() {
            let limit = Inkling2DecodeSwitches.nonNAXThreadgroupLimit
            #expect(limit == 24_576)

            // Parsed directly from the live MSL `threadgroup` array declarations registered
            // by every non-NAX kernel in Inkling2BytesCertified.swift.
            let certifiedBytes = Inkling2CertifiedHead.nonNAXKernelThreadgroupBytes()
            #expect(certifiedBytes.count == 14)
            for (name, bytes) in certifiedBytes {
                #expect(bytes > 0, "expected non-zero threadgroup declaration for \(name)")
                #expect(
                    bytes <= limit,
                    "Inkling2CertifiedHead non-NAX kernel \(name) uses \(bytes) B > \(limit) B")
            }

            // Negative control: verify the live MSL parser catches an oversized declaration (> 24 KB).
            let oversized = Inkling2CertifiedHead.threadgroupBytes(
                inKernelSource: "threadgroup float oversized[8192];", constants: [:])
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
