import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

@Suite("Three-row assistant projection after attention", .serialized)
struct Qwen4TrioProjectionTests {
    typealias Selection = Qwen4TrioProjection

    @Test func accept3DeclinesExistingB3Controls() {
        let env = [
            "DARKBLOOM_QWEN4_MTP_ACCEPT3": "1",
            "DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK": "1",
            "DARKBLOOM_QWEN4_MTP_FIXED_DEPTH": "3",
            "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH": "1",
            "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS": "5",
            "DARKBLOOM_PREFIX_CACHE": "0", "DARKBLOOM_PREFIX_CACHE_MEMORY": "0",
        ]
        let allows = Qwen4ExpInlineMTPAssistant.allowsAccept3
        #expect(allows(env, "Apple M5 Ultra", "applegpu_g17d"))
        for key in [
            "DARKBLOOM_QWEN4_MTP_B3_EARLY_MOE", "DARKBLOOM_QWEN4_JOIN_B3_PREFOLD",
            "DARKBLOOM_QWEN4_MTP_B3_PLANE_HEAD", "DARKBLOOM_QWEN4_MTP_HEAD6",
        ] {
            for value in ["1", "0", ""] {
                var changed = env
                changed[key] = value
                #expect(!allows(changed, "Apple M5 Ultra", "applegpu_g17d"))
            }
        }
    }

    @Test func explicitProductionInputsOnly() {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = "qwen4_moe_text"
        c.hiddenLayers = 40
        c.hiddenSize = 2048
        c.attentionHeads = 16
        c.numExperts = 256
        c.numExpertsPerTok = 8
        c.moeIntermediateSize = 512
        c.sharedExpertIntermediateSize = 512
        c.mtpNumHiddenLayers = 1
        let e = [
            Selection.key: "1", "DARKBLOOM_PREFIX_CACHE": "0",
            "DARKBLOOM_QWEN4_FAIR_TAIL_TRIO": "1",
            "DARKBLOOM_PREFIX_CACHE_MEMORY": "0",
            "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS": "5",
            "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH": "1",
        ]
        func allows(
            _ cfg: Qwen4ExpTextConfiguration, _ env: [String: String],
            gpu: String = "Apple M5 Ultra", arch: String = "applegpu_g17d"
        ) -> Bool {
            Selection.requested(cfg, environment: env, gpu: gpu, arch: arch)
        }
        #expect(allows(c, e))
        var enabled = e
        enabled[Selection.key] = nil
        enabled["DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK"] = "1"
        enabled["DARKBLOOM_QWEN4_MTP_FIXED_DEPTH"] = "3"
        func enabledForDraft(_ env: [String: String], arch: String = "applegpu_g17d") -> Bool {
            Selection.allowsTrioDrafts(c, environment: env, gpu: "Apple M5 Ultra", arch: arch)
        }
        #expect(!enabledForDraft(enabled))
        enabled[Selection.coldKey] = "1"
        #expect(enabledForDraft(enabled))
        #expect(!allows(c, enabled))
        #expect(!enabledForDraft(enabled, arch: "applegpu_g17s"))
        for key in enabled.keys {
            var v = enabled
            for value in [nil, "01", "1 ", "revoked"] as [String?] {
                v[key] = value
                #expect(!enabledForDraft(v))
            }
        }
        for key in ["PRIME_TOKENS", "SKIP_PROMPT_REPLAY", "SKIP_COLD_PROMPT_REPLAY"] {
            var v = enabled
            v["DARKBLOOM_QWEN4_MTP_" + key] = "0"
            #expect(!enabledForDraft(v))
        }
        enabled[Selection.parallelKey] = "1"
        #expect(!enabledForDraft(enabled))
        enabled["DARKBLOOM_QWEN4_MTP_DRAFT_PICK"] = "1"
        #expect(enabledForDraft(enabled))
        enabled[Selection.coldKey] = nil
        #expect(enabledForDraft(enabled))
        #expect(!allows(c, e, arch: "applegpu_g17s"))
        #expect(!allows(c, e, arch: ""))
        #expect(!allows(c, e, gpu: "Apple M5 Max"))
        for key in e.keys {
            var v = e
            v[key] = nil
            #expect(!allows(c, v))
            for value in ["2", " 1", "1 ", "on", "true", ""] {
                v[key] = value
                #expect(!allows(c, v))
            }
        }
        for key in [
            "DARKBLOOM_QWEN4_MTP_B3_EARLY_PICK", "DARKBLOOM_QWEN4_MTP_B3_JOIN",
            "DARKBLOOM_QWEN4_MTP_B3_EARLY_MOE", "DARKBLOOM_QWEN4_JOIN_B3_PREFOLD",
        ] {
            var options = e
            options[key] = "1"
            #expect(!allows(c, options))
        }
        var v = e
        v["DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET"] = "8"
        #expect(!allows(c, v))
        v = e
        v["DARKBLOOM_QWEN4_MTP_B3_PREFOLD_PICK"] = "1"
        #expect(!allows(c, v))
        v = e
        v["DARKBLOOM_QWEN4_MTP_COHORT_NEXT_STATE"] = "1"
        #expect(!allows(c, v))
        c.modelType = "qwen4_moe"
        #expect(allows(c, e))
        c.modelType = "qwen4_exp"
        #expect(!allows(c, e))
        c.modelType = "qwen4_moe"
        c.hiddenLayers = 48
        #expect(!allows(c, e))
        c.hiddenLayers = 40
        c.hcCount = 2
        #expect(!allows(c, e))
        c.hcCount = 4
        c.mtpNumHiddenLayers = 0
        #expect(!allows(c, e))
    }

    @Test(
        .enabled(
            if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"
                && ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_B3_PROJECT_ONE_TEST"] == "1"))
    func rowIdentityAndStride() throws {
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
        try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
        let ids: [Int32] = [7, 17, 27]
        let targets = MLXArray([Int32(7), 8, 17, 18, 27, 28]).reshaped([3, 2])
        for mask in 0 ..< 8 {
            let positions = (0 ..< 3).map { (mask >> $0) & 1 }
            let drafts = (0 ..< 3).map { positions[$0] == 1 ? ids[$0] : Int32(29) }
            let accepted = Qwen4ExpInlineMTPAssistant.acceptedDrafts(
                draftTokens: MLXArray(drafts).reshaped([3, 1]), targetTokens: targets)
            let choice = Selection(accepted: accepted)
            #expect(!choice.projected)
            #expect(choice.selectAttention(MLXArray.zeros([3, 2, 4096], dtype: .float32)) == nil)
            #expect(choice.selectAttention(MLXArray.zeros([3, 1, 4096], dtype: .bfloat16)) == nil)
            #expect(!choice.projected)
            for width in [4096, 4, 2048, 8192] {
                let bits = MLXArray((0 ..< 6 * (width + 1)).map { UInt16($0) })
                let x = bits.reshaped([3, 2, width + 1])[0..., 0..., 0 ..< width].view(dtype: .bfloat16)
                let ref = (0 ..< 3).map { r -> MLXArray in
                    let t = positions[r]
                    return x[r ..< r + 1, t ..< t + 1, 0...]
                }
                let picked: MLXArray
                if width == 4096 {
                    picked = try #require(choice.selectAttention(x))
                    #expect(choice.projected)
                    #expect(choice.selectAttention(x) == nil)
                } else {
                    picked = choice.selected(x)
                }
                let same = try Qwen4ExpExpertFront.matches([concatenated(ref, axis: 0)], [picked])
                #expect(same)
            }
        }
    }

    @Test(
        .enabled(
            if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"
                && ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_B3_PARALLEL_IDS_TEST"] == "1"))
    func prefoldIDsMatchParent() throws {
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
        try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
        let pick = Qwen4ExpInlineMTPAssistant.parallelTrioPick
        #expect(pick(.zeros([2, 8192])) == nil)
        #expect(pick(.zeros([3, 8191])) == nil)
        #expect(pick(.zeros([3, 8192], dtype: .int32)) == nil)
        for width in [65_536, 98_304, 131_072, 151_680, 248_044, 248_320] {
            let stride = width + 7
            var values = [Float](repeating: -2, count: 3 * stride)
            values[2] = 2
            values[width - 1] = 2
            values[width] = 100
            values[stride + 8_193] = .nan
            values[stride + width - 2] = .nan
            values[2 * stride + width - 3] = .infinity
            for dtype in [DType.float16, .bfloat16, .float32] {
                let logits = MLXArray(values).reshaped([3, stride]).asType(dtype)[0..., 0 ..< width]
                let parent = argMax(logits, axis: -1).asType(.int32)
                let child = try #require(pick(logits))
                try checkedEval([parent, child])
                #expect(child.dtype == parent.dtype && child.shape == parent.shape)
                #expect(child.asArray(Int32.self) == parent.asArray(Int32.self))
            }
        }
    }
}
