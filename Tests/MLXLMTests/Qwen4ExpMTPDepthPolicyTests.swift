import Foundation
import Testing

@testable import MLXLLM

/// W15-06 Qwen4 MTP depth policy (`DARKBLOOM_QWEN4_MTP_DEPTH_POLICY`): off
/// unless an on word is set, scoped to `qwen4_moe`/`qwen4_moe_text` on
/// M5-family chips, every verify window fits eight token rows, environment
/// caps still combine by the tighter value, and the policy bundles batched
/// sparse verify only on the verified architecture.
struct Qwen4ExpMTPDepthPolicyTests {
    typealias Policy = Qwen4ExpMTPDepthPolicy
    static let key = Policy.environmentKey

    @Test func switchIsOffUnlessTrimmedOnWord() {
        for value in ["", " ", "0", "false", "no", "off", " OFF ", "2", "yes please", "enabled"] {
            #expect(!Policy.isEnabled(environment: [Self.key: value]), "\(value)")
        }
        for value in ["1", "true", "yes", "on", " ON ", " Yes ", "TRUE", "\t1\n"] {
            #expect(Policy.isEnabled(environment: [Self.key: value]), "\(value)")
        }
        #expect(!Policy.isEnabled(environment: [:]))
    }

    @Test func policyAppliesOnlyToQualifiedQwen4ModelsOnM5Chips() {
        let on = [Self.key: "on"]
        for modelType in ["qwen4_moe", "qwen4_moe_text"] {
            for gpu in ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra"] {
                #expect(
                    Policy.applies(modelType: modelType, gpu: gpu, environment: on),
                    "\(modelType) on \(gpu)")
            }
        }
        for modelType in ["qwen4_exp", "qwen4_moe_vl", "Qwen4_MOE", "qwen3_5", ""] {
            #expect(
                !Policy.applies(modelType: modelType, gpu: "Apple M5 Ultra", environment: on),
                "\(modelType)")
        }
        for gpu in ["", "Apple M4 Max", "Apple M5 Ultra ", "Apple M6", "apple m5 ultra"] {
            #expect(
                !Policy.applies(modelType: "qwen4_moe", gpu: gpu, environment: on), "\(gpu)")
        }
        #expect(
            !Policy.applies(modelType: "qwen4_moe", gpu: "Apple M5 Ultra", environment: [:]))
    }

    @Test func depthCapsFitEveryVerifyWindowWithinEightTokenRows() {
        #expect((1 ... 8).map(Policy.depthCap) == [2, 1, 1, 1, 0, 0, 0, 0])
        for rows in 1 ... 8 {
            let cap = Policy.depthCap(decodeRows: rows)
            #expect(rows * (1 + cap) <= 8, "rows \(rows) cap \(cap)")
            #expect(cap <= 3, "rows \(rows) width")
        }
        #expect(Policy.depthCap(decodeRows: 0) == 0)
        #expect(Policy.depthCap(decodeRows: 9) == 0)
        #expect(Policy.depthCap(decodeRows: 100) == 0)
    }

    @Test func environmentCapsCombineWithThePolicyByTheTighterValue() {
        #expect(
            Policy.resolvedDepthCap(decodeRows: 3, environmentCap: nil, policyActive: false)
                == nil)
        #expect(
            Policy.resolvedDepthCap(decodeRows: 3, environmentCap: 2, policyActive: false) == 2)
        #expect(
            Policy.resolvedDepthCap(decodeRows: 1, environmentCap: nil, policyActive: true) == 2)
        #expect(
            Policy.resolvedDepthCap(decodeRows: 2, environmentCap: nil, policyActive: true) == 1)
        #expect(
            Policy.resolvedDepthCap(decodeRows: 3, environmentCap: nil, policyActive: true) == 1)
        #expect(
            Policy.resolvedDepthCap(decodeRows: 4, environmentCap: nil, policyActive: true) == 1)
        #expect(
            Policy.resolvedDepthCap(decodeRows: 5, environmentCap: nil, policyActive: true) == 0)
        #expect(
            Policy.resolvedDepthCap(decodeRows: 3, environmentCap: 2, policyActive: true) == 1)
        #expect(
            Policy.resolvedDepthCap(decodeRows: 3, environmentCap: 0, policyActive: true) == 0)
        #expect(
            Policy.resolvedDepthCap(decodeRows: 1, environmentCap: 1, policyActive: true) == 1)
        #expect(
            Policy.resolvedDepthCap(decodeRows: 5, environmentCap: 2, policyActive: true) == 0)
    }

    /// The cohort row cap overrides only the marked provider-injected default
    /// `2`; an explicit operator `COHORT_MAX_ROWS` value (or the policy off)
    /// is respected.
    @Test func cohortRowCapOverridesOnlyTheInjectedDefaultWhilePolicyOn() {
        let on = [Self.key: "on"]
        let injected =
            on.merging([
                Policy.cohortMaximumRowsKey: "2",
                Policy.injectedMarkerKey:
                    "DARKBLOOM_MTP_GRAMMAR_MTP,\(Policy.cohortMaximumRowsKey)",
            ]) { _, new in new }
        #expect(
            Policy.resolvedCohortMaximumRows(
                base: 2, modelType: "qwen4_moe", gpu: "Apple M5 Ultra", environment: injected)
                == 5)
        #expect(
            Policy.resolvedCohortMaximumRows(
                base: 5, modelType: "qwen4_moe", gpu: "Apple M5 Ultra", environment: on) == 5)
        #expect(
            Policy.resolvedCohortMaximumRows(
                base: nil, modelType: "qwen4_moe", gpu: "Apple M5 Ultra", environment: on) == 5)
        // Policy off, or unqualified model/chip, keeps the base unchanged even
        // when the provider marker names an injected default.
        #expect(
            Policy.resolvedCohortMaximumRows(
                base: 2, modelType: "qwen4_moe", gpu: "Apple M5 Ultra",
                environment: [
                    Policy.cohortMaximumRowsKey: "2",
                    Policy.injectedMarkerKey: Policy.cohortMaximumRowsKey,
                ]) == 2)
        #expect(
            Policy.resolvedCohortMaximumRows(
                base: 2, modelType: "qwen4_moe", gpu: "Apple M4 Max", environment: injected) == 2)
        #expect(
            Policy.resolvedCohortMaximumRows(
                base: 2, modelType: "qwen4_exp", gpu: "Apple M5 Ultra", environment: injected)
                == 2)
        // Explicit operator values while the policy is on are respected:
        // the provider marker does not list them.
        for (raw, base, expected) in [
            ("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("5", 5, 5), ("8", 8, 8),
        ] {
            #expect(
                Policy.resolvedCohortMaximumRows(
                    base: base, modelType: "qwen4_moe", gpu: "Apple M5 Ultra",
                    environment: on.merging([Policy.cohortMaximumRowsKey: raw]) { _, new in new })
                    == expected, "\(raw)")
        }
        // Zero removes the cap (nil base); an unrelated marker key or a marker
        // whose value is no longer the injected default is not treated as
        // injected.
        #expect(
            Policy.resolvedCohortMaximumRows(
                base: nil, modelType: "qwen4_moe", gpu: "Apple M5 Ultra",
                environment: on.merging([Policy.cohortMaximumRowsKey: "0"]) { _, new in new })
                == nil)
        let unrelatedMarker =
            on.merging([
                Policy.cohortMaximumRowsKey: "2",
                Policy.injectedMarkerKey: "DARKBLOOM_OTHER_SWITCH",
            ]) { _, new in new }
        #expect(
            Policy.resolvedCohortMaximumRows(
                base: 2, modelType: "qwen4_moe", gpu: "Apple M5 Ultra",
                environment: unrelatedMarker) == 2)
        let changedValue =
            on.merging([
                Policy.cohortMaximumRowsKey: "3",
                Policy.injectedMarkerKey: Policy.cohortMaximumRowsKey,
            ]) { _, new in new }
        #expect(
            Policy.resolvedCohortMaximumRows(
                base: 3, modelType: "qwen4_moe", gpu: "Apple M5 Ultra",
                environment: changedValue) == 3)
    }

    /// Precedence for the provider-injected default
    /// `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS=2` (named in the SDK marker):
    /// with the policy on, qualified `qwen4_moe`/`qwen4_moe_text` targets
    /// resolve the row cap to five, so B3/B4 draft at depth one; policy off,
    /// unqualified models/chips, and explicit operator values (no marker) keep
    /// the operator's cap.
    @Test func policyRowCapSupersedesInjectedCohortMaxRowsTwoForB3AndB4() {
        typealias A = Qwen4ExpInlineMTPAssistant
        let on = [Self.key: "on"]
        let injectedRows = [A.cohortMaximumRowsKey: "2"]
        let injected =
            on.merging([
                A.cohortMaximumRowsKey: "2", Policy.injectedMarkerKey: A.cohortMaximumRowsKey,
            ]) { _, new in new }
        let baseInjected = A.cohortMaximumRows(modelType: "qwen4_moe", environment: injectedRows)
        #expect(baseInjected == 2)
        #expect(
            A.resolvedCohortMaximumDraftRows(
                base: baseInjected, modelType: "qwen4_moe", gpu: "Apple M5 Ultra",
                policyEnvironment: injected) == 5)
        #expect(
            A.resolvedCohortMaximumDraftRows(
                base: baseInjected, modelType: "qwen4_moe_text", gpu: "Apple M5",
                policyEnvironment: injected) == 5)
        // Explicit operator values are respected while the policy is on.
        for raw in ["1", "2", "3", "5"] {
            let rows = [A.cohortMaximumRowsKey: raw]
            let explicit =
                on.merging(rows) { _, new in new }
            #expect(
                A.resolvedCohortMaximumDraftRows(
                    base: A.cohortMaximumRows(modelType: "qwen4_moe", environment: rows),
                    modelType: "qwen4_moe", gpu: "Apple M5 Max", policyEnvironment: explicit)
                    == Int(raw), "\(raw)")
        }
        let noCap = on.merging([A.cohortMaximumRowsKey: "0"]) { _, new in new }
        #expect(
            A.resolvedCohortMaximumDraftRows(
                base: A.cohortMaximumRows(
                    modelType: "qwen4_moe", environment: [A.cohortMaximumRowsKey: "0"]),
                modelType: "qwen4_moe", gpu: "Apple M5 Max", policyEnvironment: noCap) == nil)
        // Unset cap resolves to five on qualified targets; policy off,
        // unqualified chips/models keep the injected two.
        #expect(
            A.resolvedCohortMaximumDraftRows(
                base: A.cohortMaximumRows(modelType: "qwen4_moe", environment: [:]),
                modelType: "qwen4_moe", gpu: "Apple M5 Pro", policyEnvironment: on) == 5)
        #expect(
            A.resolvedCohortMaximumDraftRows(
                base: baseInjected, modelType: "qwen4_moe", gpu: "Apple M5 Ultra",
                policyEnvironment: [
                    A.cohortMaximumRowsKey: "2", Policy.injectedMarkerKey: "DARKBLOOM_OTHER",
                ]) == 2)
        #expect(
            A.resolvedCohortMaximumDraftRows(
                base: baseInjected, modelType: "qwen4_moe", gpu: "Apple M4 Max",
                policyEnvironment: injected) == 2)
        #expect(
            A.resolvedCohortMaximumDraftRows(
                base: baseInjected, modelType: "qwen4_exp", gpu: "Apple M5 Ultra",
                policyEnvironment: injected) == 2)
    }

    @Test func sparseVerifyBundlesOnlyForPolicyOnVerifiedArchitecture() {
        typealias Batched = Qwen4ExpBatchedSparseQSA
        #expect(!Batched.verifyEnabled(environment: [:]))
        #expect(!Batched.verifyEnabled(environment: [Batched.verifyKey: "0"]))
        #expect(Batched.verifyEnabled(environment: [Batched.verifyKey: "1"]))
        let policy = [Self.key: "on"]
        Batched.$architectureOverride.withValue("applegpu_g17d") {
            #expect(
                Batched.verifyEnabled(
                    forModelType: "qwen4_moe", gpu: "Apple M5 Ultra", environment: policy))
            #expect(
                !Batched.verifyEnabled(
                    forModelType: "qwen4_moe", gpu: "Apple M5 Ultra", environment: [:]))
            #expect(
                !Batched.verifyEnabled(
                    forModelType: "qwen4_exp", gpu: "Apple M5 Ultra", environment: policy))
            #expect(
                !Batched.verifyEnabled(
                    forModelType: "qwen4_moe", gpu: "Apple M4 Max", environment: policy))
            // The explicit verification switch keeps its existing meaning.
            #expect(
                Batched.verifyEnabled(
                    forModelType: "qwen4_exp", gpu: "Apple M4 Max",
                    environment: [Batched.verifyKey: "on"]))
            // The production gate's bundled switch is policy-only: explicit
            // `SPARSE_VERIFY_BATCH` stays with `Qwen4ExpProductionArms`.
            #expect(
                Qwen4ExpProductionGates.sparseVerifyBatchActive(
                    modelType: "qwen4_moe", environment: policy, gpu: "Apple M5 Ultra"))
            #expect(
                !Qwen4ExpProductionGates.sparseVerifyBatchActive(
                    modelType: "qwen4_moe", environment: [:], gpu: "Apple M5 Ultra"))
            #expect(
                !Qwen4ExpProductionGates.sparseVerifyBatchActive(
                    modelType: "qwen4_exp", environment: policy, gpu: "Apple M5 Ultra"))
            #expect(
                !Qwen4ExpProductionGates.sparseVerifyBatchActive(
                    modelType: "qwen4_moe", environment: policy, gpu: "Apple M4 Max"))
        }
        Batched.$architectureOverride.withValue("applegpu_unknown") {
            #expect(
                !Batched.verifyEnabled(
                    forModelType: "qwen4_moe", gpu: "Apple M5 Ultra", environment: policy))
            #expect(
                !Batched.verifyEnabled(
                    forModelType: "qwen4_moe", gpu: "Apple M5 Max", environment: policy))
            #expect(
                !Qwen4ExpProductionGates.sparseVerifyBatchActive(
                    modelType: "qwen4_moe", environment: policy, gpu: "Apple M5 Ultra"))
        }
    }
}
