import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// W24-01 (W22-03 candidate A): `DARKBLOOM_QWEN4_MTP_COHORT_SMALL_PLAN_CAP`
/// is default OFF and a pure policy cap on the shared cohort depth hook.
/// No model artifact or GPU device is required; `gpu` and `modelType` are
/// injected.
@Suite("Qwen4 MTP small-plan cohort cap")
struct Qwen4ExpMTPSmallPlanCapTests {
    typealias A = Qwen4ExpInlineMTPAssistant
    static let key = "DARKBLOOM_QWEN4_MTP_COHORT_SMALL_PLAN_CAP"
    static let depthKey = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"
    static let budgetKey = "DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET"
    static let modelTypes = ["qwen4_moe", "qwen4_moe_text"]
    static let m5GPUs = ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra"]
    static let otherGPUs = ["Apple M4 Max", "Apple M5x", "Apple M6", "applegpu_g17d", ""]

    static func resolve(
        _ rows: Int, model: String? = "qwen4_moe", gpu: String = "Apple M5 Max",
        environment: [String: String],
        productionDepth: [String: String] = [:],
        maximumDepth: [String: String] = [:],
        rowBudget: [String: String] = [:]
    ) -> Int? {
        A.resolvedCohortMaximumDraftDepth(
            decodeRows: rows, modelType: model, gpu: gpu, environment: environment,
            productionDepthEnvironment: productionDepth,
            maximumDepthEnvironment: maximumDepth,
            rowBudgetEnvironment: rowBudget)
    }

    @Test func parserConstantsAndExactScope() {
        #expect(A.cohortDepthMinimumRows == 3)
        #expect(A.cohortSmallPlanCapKey == Self.key)
        #expect(A.cohortMaximumDepthKey == Self.depthKey)
        #expect(A.cohortRowBudgetKey == Self.budgetKey)
        #expect(A.cohortSmallPlanCapRows == [1: 2, 2: 1])
        for modelType in Self.modelTypes {
            #expect(
                !A.cohortSmallPlanCapEnabled(
                    modelType: modelType, environment: [:], gpu: "Apple M5 Max"),
                "\(modelType)")
            for raw in ["1", "true", " TRUE ", "yes", "Yes", "on", " On "] {
                #expect(
                    A.cohortSmallPlanCapEnabled(
                        modelType: modelType, environment: [Self.key: raw], gpu: "Apple M5 Max"),
                    "\(modelType)=\(raw)")
            }
            for raw in ["", " ", "0", "false", "no", "off", " OFF ", "2", "1x", "bogus", "force"] {
                #expect(
                    !A.cohortSmallPlanCapEnabled(
                        modelType: modelType, environment: [Self.key: raw], gpu: "Apple M5 Max"),
                    "\(modelType)=\(raw)")
            }
        }
        for gpu in Self.m5GPUs {
            for modelType in Self.modelTypes {
                #expect(
                    A.cohortSmallPlanCapEnabled(
                        modelType: modelType, environment: [Self.key: "1"], gpu: gpu),
                    "\(modelType) \(gpu)")
            }
        }
        for gpu in Self.otherGPUs {
            #expect(
                !A.cohortSmallPlanCapEnabled(
                    modelType: "qwen4_moe", environment: [Self.key: "1"], gpu: gpu), "\(gpu)")
        }
        for modelType in [
            "qwen4_moe_mtp", "qwen4_exp", "qwen4_exp_text", "qwen3_moe", "Qwen4_MoE", "",
        ] {
            #expect(
                !A.cohortSmallPlanCapEnabled(
                    modelType: modelType, environment: [Self.key: "1"], gpu: "Apple M5 Ultra"),
                "\(modelType)")
        }
        #expect(
            !A.cohortSmallPlanCapEnabled(
                modelType: nil, environment: [Self.key: "1"], gpu: "Apple M5 Ultra"))
    }

    @Test func offPreservesAlignedParentPath() {
        for rows in 1 ... 8 {
            #expect(Self.resolve(rows, environment: [:]) == nil, "\(rows)")
            #expect(Self.resolve(rows, environment: [Self.key: "0"]) == nil, "\(rows)")
            for raw in ["", " ", "off", "false", "no", "2", "bogus"] {
                #expect(Self.resolve(rows, environment: [Self.key: raw]) == nil, "\(raw) \(rows)")
            }
        }
        // Parent row-budget behavior stays unchanged when the opt-in is off:
        // three or more decode rows only.
        #expect(Self.resolve(3, environment: [:], rowBudget: [Self.budgetKey: "8"]) == 1)
        #expect(Self.resolve(1, environment: [:], rowBudget: [Self.budgetKey: "8"]) == nil)
        // Off: raw COHORT_MAX_DEPTH stays ignored on the instance path; the
        // Ultra production gate is passed separately, and other scopes keep
        // the parent path for every row count.
        for rows in 1 ... 8 {
            #expect(
                Self.resolve(
                    rows, environment: [Self.key: "0"], maximumDepth: [Self.depthKey: "1"]) == nil,
                "\(rows)")
            #expect(
                Self.resolve(
                    rows, model: "qwen4_exp", gpu: "Apple M5 Max",
                    environment: [Self.key: "1"]) == nil, "\(rows)")
            #expect(
                Self.resolve(
                    rows, gpu: "Apple M4 Max", environment: [Self.key: "1"]) == nil, "\(rows)")
            #expect(
                Self.resolve(
                    rows, model: nil, gpu: "Apple M5 Max", environment: [Self.key: "1"]) == nil,
                "\(rows)")
        }
        // Existing helper semantics are unchanged: explicit depth/budget
        // only limit plans of cohortDepthMinimumRows or more decode rows.
        for rows in 1 ... 2 {
            #expect(
                A.cohortMaximumDepth(decodeRows: rows, environment: [Self.depthKey: "1"]) == nil)
            #expect(
                A.cohortRowBudget(decodeRows: rows, environment: [Self.budgetKey: "8"]) == nil)
            #expect(
                A.cohortMaximumDraftDepth(
                    decodeRows: rows, maximumDepthEnvironment: [Self.depthKey: "1"],
                    rowBudgetEnvironment: [Self.budgetKey: "8"]) == nil)
        }
        #expect(
            A.cohortMaximumDraftDepth(
                decodeRows: 3, maximumDepthEnvironment: [Self.depthKey: "2"],
                rowBudgetEnvironment: [Self.budgetKey: "8"]) == 1)
        #expect(A.cohortRowBudget(decodeRows: 0, environment: [Self.budgetKey: "8"]) == nil)
        #expect(A.cohortRowBudgetRaw(decodeRows: 0, environment: [Self.budgetKey: "8"]) == nil)
        #expect(A.cohortRowBudgetRaw(decodeRows: -1, environment: [Self.budgetKey: "8"]) == nil)
        #expect(A.cohortMaximumDepthRaw(environment: [Self.depthKey: "0"]) == nil)
        #expect(A.cohortMaximumDepthRaw(environment: [Self.depthKey: " 2 "]) == 2)
        #expect(A.cohortMaximumDepthRaw(environment: [Self.depthKey: "x"]) == nil)
    }

    @Test func onCapsOneAndTwoRowPlansForQualifiedScopeOnly() {
        let on = [Self.key: "1"]
        let expected: [(Int, Int?)] = [
            (0, nil), (1, 2), (2, 1), (3, nil), (4, nil), (5, nil), (8, nil),
        ]
        for gpu in Self.m5GPUs {
            for modelType in Self.modelTypes {
                for (rows, cap) in expected {
                    #expect(
                        Self.resolve(rows, model: modelType, gpu: gpu, environment: on) == cap,
                        "\(modelType) \(gpu) rows=\(rows)")
                }
            }
        }
        for gpu in Self.otherGPUs {
            for rows in 1 ... 8 {
                #expect(
                    Self.resolve(rows, gpu: gpu, environment: on) == nil, "\(gpu) \(rows)")
            }
        }
        for modelType in ["qwen4_moe_mtp", "qwen4_exp", "qwen4_exp_text", "qwen3_moe", ""] {
            for rows in 1 ... 8 {
                #expect(
                    Self.resolve(rows, model: modelType, environment: on) == nil,
                    "\(modelType) \(rows)")
            }
        }
        for rows in 1 ... 8 {
            #expect(Self.resolve(rows, model: nil, environment: on) == nil, "\(rows)")
            for raw in ["0", "off", "false", "no", "bogus", "", " "] {
                #expect(
                    Self.resolve(rows, environment: [Self.key: raw]) == nil, "\(raw) \(rows)")
            }
        }
    }

    @Test func explicitDepthBudgetAndProductionMinWithTheSmallPlanTable() {
        let on = [Self.key: "1"]
        let depth1 = [Self.depthKey: "1"]
        let depth2 = [Self.depthKey: "2"]
        let budget8 = [Self.budgetKey: "8"]
        let budget3 = [Self.budgetKey: "3"]
        // Explicit depth min'd with the small-plan table; a valid explicit
        // depth is also honoured for rows >= 3 under the opt-in.
        for rows in 1 ... 8 {
            #expect(
                Self.resolve(rows, environment: on, maximumDepth: depth1) == 1, "depth1 \(rows)")
        }
        #expect(Self.resolve(1, environment: on, maximumDepth: depth2) == 2)
        #expect(Self.resolve(2, environment: on, maximumDepth: depth2) == 1)
        for rows in 3 ... 8 {
            #expect(Self.resolve(rows, environment: on, maximumDepth: depth2) == 2, "depth2 \(rows)")
        }
        // Invalid explicit depth is ignored: table applies, rows >= 3 parent nil.
        for raw in ["0", "-1", "x", ""] {
            let depth = [Self.depthKey: raw]
            #expect(Self.resolve(1, environment: on, maximumDepth: depth) == 2, "\(raw)")
            #expect(Self.resolve(2, environment: on, maximumDepth: depth) == 1, "\(raw)")
            for rows in 3 ... 8 {
                #expect(
                    Self.resolve(rows, environment: on, maximumDepth: depth) == nil,
                    "\(raw) \(rows)")
            }
        }
        // Row budget: floor division decodeRows * (1 + depth) <= N, also for
        // rows 1-2 under the opt-in.
        #expect(Self.resolve(1, environment: on, rowBudget: budget3) == 2)
        #expect(Self.resolve(2, environment: on, rowBudget: budget3) == 0)
        for rows in 3 ... 8 {
            #expect(Self.resolve(rows, environment: on, rowBudget: budget3) == 0, "budget3 \(rows)")
        }
        #expect(Self.resolve(1, environment: on, rowBudget: budget8) == 2)
        #expect(Self.resolve(2, environment: on, rowBudget: budget8) == 1)
        for rows in 3 ... 4 {
            #expect(Self.resolve(rows, environment: on, rowBudget: budget8) == 1, "budget8 \(rows)")
        }
        for rows in 5 ... 8 {
            #expect(Self.resolve(rows, environment: on, rowBudget: budget8) == 0, "budget8 \(rows)")
        }
        // Tighter of small plan, explicit depth and row budget.
        #expect(Self.resolve(1, environment: on, maximumDepth: depth1, rowBudget: budget3) == 1)
        #expect(Self.resolve(2, environment: on, maximumDepth: depth1, rowBudget: budget3) == 0)
        #expect(Self.resolve(2, environment: on, maximumDepth: depth2, rowBudget: budget8) == 1)
        // W16-02 production depth gate (Ultra pair) reaches rows >= 3 and
        // mins with the small-plan table.
        let production = [Self.depthKey: "1"]
        #expect(
            Self.resolve(
                1, model: "qwen4_moe", gpu: "Apple M5 Ultra", environment: on,
                productionDepth: production, maximumDepth: depth1) == 1)
        #expect(
            Self.resolve(
                1, model: "qwen4_moe", gpu: "Apple M5 Ultra", environment: on,
                productionDepth: production, maximumDepth: depth2) == 2)
        #expect(
            Self.resolve(
                2, model: "qwen4_moe", gpu: "Apple M5 Ultra", environment: on,
                productionDepth: production, maximumDepth: depth2) == 1)
        for rows in 3 ... 8 {
            #expect(
                Self.resolve(
                    rows, model: "qwen4_moe", gpu: "Apple M5 Ultra", environment: on,
                    productionDepth: production, maximumDepth: depth2) == 1, "prod \(rows)")
        }
        // Raw depth is ignored on M5 Max when the opt-in is off (parent).
        #expect(
            Self.resolve(4, gpu: "Apple M5 Max", environment: [:], maximumDepth: depth1) == nil)
    }

    @Test func m5MaxFrozenCohortMaxDepthTruthTable() {
        // Frozen W17-11 mtp_on.env assigns COHORT_MAX_DEPTH=1 and
        // COHORT_MAX_ROWS=5. COHORT_MAX_ROWS is a cohort-size switch, not a
        // depth cap, and is unchanged here.
        let frozenMax: [String: String] = [Self.depthKey: "1"]
        let off = [Self.key: "0"]
        let on = [Self.key: "1"]
        for rows in 1 ... 8 {
            // Off: the parent M5 Max path ignores raw COHORT_MAX_DEPTH.
            #expect(
                Self.resolve(
                    rows, gpu: "Apple M5 Max", environment: off,
                    maximumDepth: frozenMax) == nil, "off \(rows)")
            // On: raw COHORT_MAX_DEPTH=1 is honoured under the opt-in and
            // tightens every row count, row 1 included (min(2, 1) == 1).
            #expect(
                Self.resolve(
                    rows, gpu: "Apple M5 Max", environment: on,
                    maximumDepth: frozenMax) == 1, "on \(rows)")
        }
        // Without raw COHORT_MAX_DEPTH the pure policy is row 1 depth 2,
        // row 2 depth 1, and rows >= 3 keep the parent (nil with no budget).
        let clean = [Self.key: "1"]
        #expect(Self.resolve(1, gpu: "Apple M5 Max", environment: clean) == 2)
        #expect(Self.resolve(2, gpu: "Apple M5 Max", environment: clean) == 1)
        for rows in 3 ... 8 {
            #expect(Self.resolve(rows, gpu: "Apple M5 Max", environment: clean) == nil, "\(rows)")
        }
    }
}
