import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Submission of three prepared proposals")
struct Qwen4SubmittedPrefoldTests {
    @Test func bothStepsMustSucceedBeforeTheNextRoundCanJoin() {
        enum Refused: Error { case mlx, native }
        for fault in 0 ... 2 {
            var records = 0
            let submitted = CBv2PrefoldSubmission.confirmed(
                submit: { if fault == 1 { throw Refused.mlx } },
                record: {
                    records += 1
                    if fault == 2 { throw Refused.native }
                })
            #expect(records == (fault == 1 ? 0 : 1))
            let joined = CBv2PrefoldSubmission.join(submitted: submitted, batched: true, copied: false)
            #expect(joined == (fault == 0))
        }
    }

    @Test func submissionRequiresTheExactBatchAndNoCopy() {
        for rows in 1 ... 5 {
            for depth in 0 ... 3 {
                for mask in 0 ..< 64 {
                    let candidate = CBv2PrefoldSubmission.qualifies(
                        rows: rows, depth: depth, exact: mask & 1 == 0, serial: mask & 2 != 0,
                        includesPrefill: mask & 4 != 0)
                    let joined = CBv2PrefoldSubmission.join(
                        submitted: candidate && mask & 8 == 0, batched: mask & 16 == 0,
                        copied: mask & 32 != 0)
                    #expect(joined == (rows == 3 && depth == 1 && mask == 0))
                }
            }
        }
    }

    @Test func onlyAcknowledgedConcreteTwoColumnFoldsQualify() {
        typealias Fold = Qwen4ExpInlineMTPAssistant.Prefold
        let token = MLXArray([Int32(7)])
        let residual = MLXArray([Float(1)])
        let concrete = Fold(baseOffset: 0, width: 2, draft: token, residual: residual)
        #expect(!concrete.submittedWithCohort)
        concrete.acknowledgeCohortSubmission()
        #expect(concrete.submittedWithCohort)
        let lazy = Fold(baseOffset: 0, width: 2, draft: nil, mixed: residual, residual: residual)
        lazy.acknowledgeCohortSubmission()
        #expect(!lazy.submittedWithCohort)
        lazy.draft = token
        #expect(!lazy.submittedWithCohort)
        let cached = Fold(baseOffset: 0, width: 2, draft: token, residual: residual, cacheOnly: true)
        cached.acknowledgeCohortSubmission()
        #expect(!cached.submittedWithCohort)
        let wide = Fold(baseOffset: 0, width: 3, draft: token, residual: residual)
        wide.acknowledgeCohortSubmission()
        #expect(!wide.submittedWithCohort)
    }

    @Test func rejectsUnknownHardwareAndDifferentModels() {
        var model = Qwen4ExpTextConfiguration()
        model.modelType = "qwen4_moe_text"
        model.hiddenLayers = 40
        model.hiddenSize = 2048
        model.numExperts = 256
        model.numExpertsPerTok = 8
        model.moeIntermediateSize = 512
        model.sharedExpertIntermediateSize = 512
        func eligible(_ gpu: String, _ architecture: String) -> Bool {
            Qwen4ExpInlineMTPAssistant.supportsJoinedPrefolds(
                model, gpu: gpu, architecture: architecture)
        }
        #expect(eligible("Apple M5 Ultra", "applegpu_g17d"))
        #expect(!eligible("Apple M5 Max", "applegpu_g17s"))
        #expect(!eligible("Apple M5 Ultra", ""))
        #expect(!eligible("Apple M3 Ultra", "applegpu_g17d"))
        model.modelType = "qwen4_exp_text"
        #expect(!eligible("Apple M5 Ultra", "applegpu_g17d"))
        model.modelType = "qwen4_moe"
        model.hiddenSize = 2560
        #expect(!eligible("Apple M5 Ultra", "applegpu_g17d"))
    }
}
