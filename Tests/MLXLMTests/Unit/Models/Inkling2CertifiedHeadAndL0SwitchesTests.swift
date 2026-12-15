// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {

    /// Production switches, RAM gates, strict `Inkling2StepperTopK` API gates,
    /// `EngineV2` wired residency caps, and `<= 24 KB` non-NAX threadgroup memory
    /// ceilings for PR 3 (certified LM head + Layer-0 vocabulary precompute).
    @Suite
    struct Inkling2CertifiedHeadAndL0SwitchesTests {

        private final class DummySiblingSteppableModel: CBv2SteppableModel, @unchecked Sendable {
            func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
                MLXArray.zeros([1, 1, 1], dtype: .float32)
            }
        }

        private final class OptInWiredSteppableModel: CBv2SteppableModel, CBv2WiredResidencyModel,
            @unchecked Sendable
        {
            let cbv2PrefersWiredWeightResidency: Bool
            init(_ enabled: Bool) { self.cbv2PrefersWiredWeightResidency = enabled }

            func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
                MLXArray.zeros([1, 1, 1], dtype: .float32)
            }
        }

        @Test func certifiedHeadAndTopKSwitchParsing() {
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

            // Exercise Inkling2StepperTopK.parseEnabled directly.
            #expect(Inkling2StepperTopK.parseEnabled(environment: [:]))
            for off in ["0", "false", "off", "no", " 0 ", "\toff\n"] {
                #expect(
                    !Inkling2StepperTopK.parseEnabled(
                        environment: [Inkling2StepperTopK.switchKey: off]),
                    "DARKBLOOM_INKLING2_STEPPER_TOPK=\(off)")
            }
            #expect(
                Inkling2StepperTopK.parseEnabled(
                    environment: [Inkling2StepperTopK.switchKey: " 1 "]))

            // Exercise CBv2CertifiedTokenRequest.parseEnabled directly.
            #expect(CBv2CertifiedTokenRequest.parseEnabled(nil))
            for off in ["0", "false", "off", "no", " 0 ", "\tno\n"] {
                #expect(
                    !CBv2CertifiedTokenRequest.parseEnabled(off),
                    "DARKBLOOM_CERTIFIED_TOKENS=\(off)")
            }
            #expect(CBv2CertifiedTokenRequest.parseEnabled(" 1 "))

            // Exercise Inkling2CertifiedHead.parseIntSwitch directly (including integer bitmasks
            // DARKBLOOM_INKLING2_CERT_TAIL_OPT default 6 and DARKBLOOM_INKLING2_CERT_OPT default 2).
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
        }

        @Test func layer0PrecomputeRamGateAndKillSwitches() {
            let gib: UInt64 = 1024 * 1024 * 1024
            let threshold = Inkling2Layer0Precompute.minimumPhysicalMemoryBytes
            #expect(threshold == 96 * gib)

            // Default OFF on all hosts with < 96 GiB RAM.
            for mem in [16 * gib, 32 * gib, 64 * gib, threshold - 1] {
                #expect(
                    !Inkling2Layer0Precompute.shouldEnable(
                        physicalMemory: mem, environment: [:]),
                    "must auto-skip on \(mem / gib) GiB host")
                #expect(
                    !Inkling2Layer0Precompute.shouldEnable(
                        physicalMemory: mem,
                        environment: [Inkling2Layer0Precompute.masterSwitchKey: "1"]),
                    "even explicit =1 must respect < 96 GiB floor")
            }

            // Default ON on hosts with >= 96 GiB RAM unless killed via env.
            for mem in [threshold, 128 * gib, 192 * gib, 512 * gib] {
                #expect(
                    Inkling2Layer0Precompute.shouldEnable(
                        physicalMemory: mem, environment: [:]),
                    "must enable on \(mem / gib) GiB host")
                for off in ["0", "false", "FALSE", "off", "no", " 0 ", "\tfalse\n"] {
                    #expect(
                        !Inkling2Layer0Precompute.shouldEnable(
                            physicalMemory: mem,
                            environment: [Inkling2Layer0Precompute.masterSwitchKey: off]),
                        "master kill switch \(off) on \(mem / gib) GiB")
                }
                #expect(
                    !Inkling2Layer0Precompute.shouldEnable(
                        physicalMemory: mem,
                        environment: [Inkling2Layer0Precompute.firstVisitSwitchKey: " 0 "],
                        tableSwitchKey: Inkling2Layer0Precompute.firstVisitSwitchKey))
                #expect(
                    !Inkling2Layer0Precompute.shouldEnable(
                        physicalMemory: mem,
                        environment: [Inkling2Layer0Precompute.seedTableSwitchKey: "false"],
                        tableSwitchKey: Inkling2Layer0Precompute.seedTableSwitchKey))
            }
        }

        @Test func stepperTopKStrictAPIGateMatrix() {
            // Production serving default (EngineLoopV2 binds active == false, context == nil).
            #expect(!Inkling2StepperTopK.isEligible(active: false, context: nil))
            #expect(!Inkling2StepperTopK.isEligible(active: nil, context: nil))

            let valid = CBv2StepperTopKContext(topK: 8)
            #expect(valid.allowsTopKMaskedLogits)
            #expect(!Inkling2StepperTopK.isEligible(active: false, context: valid))
            #expect(!Inkling2StepperTopK.isEligible(active: nil, context: valid))
            #expect(Inkling2StepperTopK.isEligible(active: true, context: valid))

            // Every topK in 1...8 is eligible when clean; 0 and > 8 are rejected.
            for k in 1 ... 8 {
                #expect(
                    Inkling2StepperTopK.isEligible(
                        active: true, context: CBv2StepperTopKContext(topK: k)),
                    "topK=\(k)")
            }
            for badK in [-1, 0, 9, 16, 64] {
                let ctx = CBv2StepperTopKContext(topK: badK)
                #expect(!ctx.allowsTopKMaskedLogits, "topK=\(badK) must reject")
                #expect(!Inkling2StepperTopK.isEligible(active: true, context: ctx))
            }

            // Sampling, probabilities / topLogprobs, constraints, logit bias, and penalties MUST bypass.
            #expect(
                !Inkling2StepperTopK.isEligible(
                    active: true,
                    context: CBv2StepperTopKContext(topK: 8, needsProbabilities: true)))
            #expect(
                !Inkling2StepperTopK.isEligible(
                    active: true,
                    context: CBv2StepperTopKContext(topK: 8, isSampled: true)))
            #expect(
                !Inkling2StepperTopK.isEligible(
                    active: true,
                    context: CBv2StepperTopKContext(topK: 8, hasConstraints: true)))
            #expect(
                !Inkling2StepperTopK.isEligible(
                    active: true,
                    context: CBv2StepperTopKContext(topK: 8, logitBias: [42: 0.5])))
            #expect(
                !Inkling2StepperTopK.isEligible(
                    active: true,
                    context: CBv2StepperTopKContext(
                        topK: 8, penalties: CBv2SamplingParams(repetitionPenalty: 1.1))))

            // Kill switch overrides eligibility to false.
            Inkling2StepperTopK.$enabledOverride.withValue(false) {
                #expect(!Inkling2StepperTopK.isEligible(active: true, context: valid))
            }
        }

        @Test func nonNAXMetalKernelsStayWithin24KBThreadgroupCeiling() {
            let limit = Inkling2DecodeSwitches.nonNAXThreadgroupLimit
            #expect(limit == 24_576)

            let certifiedBytes = Inkling2CertifiedHead.nonNAXKernelThreadgroupBytes()
            #expect(!certifiedBytes.isEmpty)
            for (name, bytes) in certifiedBytes {
                #expect(
                    bytes <= limit,
                    "Inkling2CertifiedHead non-NAX kernel \(name) uses \(bytes) B > \(limit) B")
            }

            #expect(Inkling2StepperTopK.maxThreadgroupBytes <= limit)
            #expect(Inkling2StepperTopK.maxThreadgroupBytes == 8_448)

            // M5 NAX exact stage must match Inkling2Kernels.rowProduct's splitK(K) reduction.
            for k in [32, 64, 256, 512, 1024, 2304, 4096] {
                #expect(
                    Inkling2CertifiedHead.naxExactStageSplitK(k) == Inkling2Kernels.splitK(k),
                    "NAX exact stage splitK must match rowProduct splitK for K=\(k)")
            }
        }

        @Test func engineV2WiredResidencyCapAndSiblingModelIsolation() {
            let gib: UInt64 = 1 << 30
            // Sibling models that do not conform to CBv2WiredResidencyModel are completely unaffected.
            #expect(!EngineV2.shouldApplyWiredResidency(for: DummySiblingSteppableModel()))
            #expect(!EngineV2.shouldApplyWiredResidency(for: OptInWiredSteppableModel(false)))
            #expect(EngineV2.shouldApplyWiredResidency(for: OptInWiredSteppableModel(true)))

            // Cap stays strictly below recommendedMaxWorkingSetSize across all Apple Silicon RAM tiers.
            for recGiB: UInt64 in [16, 24, 32, 48, 64, 96, 128, 192, 512] {
                let rec = recGiB * gib
                let active = rec - 1024  // even when active approaches recommended
                let limit = EngineV2.computeWiredResidencyLimit(
                    maxRecommendedWorkingSetSize: rec, activeMemory: active)
                #expect(limit != nil, "rec=\(recGiB) GiB")
                if let limit {
                    #expect(limit > 0, "rec=\(recGiB) GiB")
                    #expect(limit < rec, "wired limit \(limit) must stay strictly < rec \(rec)")
                    #expect(limit <= 64 * gib, "wired limit must not exceed 64 GiB ceiling")
                    #expect(
                        limit <= UInt64(Double(rec) * 0.80),
                        "wired limit must not exceed 80% of recommended working set")
                }
            }

            // Active memory smaller than cap uses active memory rather than over-wiring.
            let smallActive = 12 * gib
            #expect(
                EngineV2.computeWiredResidencyLimit(
                    maxRecommendedWorkingSetSize: 96 * gib, activeMemory: smallActive)
                    == smallActive)

            // Degenerate inputs return nil (no wire call).
            #expect(
                EngineV2.computeWiredResidencyLimit(
                    maxRecommendedWorkingSetSize: 0, activeMemory: 1024) == nil)
            #expect(
                EngineV2.computeWiredResidencyLimit(
                    maxRecommendedWorkingSetSize: 1, activeMemory: 1024) == nil)
            #expect(
                EngineV2.computeWiredResidencyLimit(
                    maxRecommendedWorkingSetSize: 64 * gib, activeMemory: 0) == nil)
        }
    }
}
