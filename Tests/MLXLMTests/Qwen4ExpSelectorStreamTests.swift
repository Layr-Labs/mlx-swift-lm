import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// W28-01 `DARKBLOOM_QWEN4_QSA_SCORE_STREAM`: default OFF, exact
/// `qwen4_moe`/`qwen4_moe_text` Apple M5 Ultra scope, streaming kernel source
/// anchors and load-time bit-exact self-check against the parent staged/wide
/// kernels.
@Suite("Qwen4 selector score stream", .serialized)
struct Qwen4ExpSelectorStreamTests {
    static let key = "DARKBLOOM_QWEN4_QSA_SCORE_STREAM"
    static let modelTypes = ["qwen4_moe", "qwen4_moe_text"]
    static let m5Ultra = "Apple M5 Ultra"

    static func environment(_ value: String, extra: [String: String] = [:]) -> [String: String] {
        var out = extra
        out[Self.key] = value
        return out
    }

    @Test func switchIsDefaultOffAndExactlyScoped() {
        #expect(Qwen4ExpSelectorStream.environmentKey == Self.key)
        for modelType in Self.modelTypes {
            #expect(
                !Qwen4ExpSelectorStream.applies(
                    modelType: modelType, gpu: Self.m5Ultra, environment: [:]))
            for raw in ["1", "true", " TRUE ", "yes", " Yes ", "on", " On "] {
                #expect(
                    Qwen4ExpSelectorStream.applies(
                        modelType: modelType, gpu: Self.m5Ultra,
                        environment: Self.environment(raw)),
                    "\(modelType) \(raw)")
            }
            for raw in ["", " ", "0", "false", "no", "off", " OFF ", "2", "1x", "bogus", "force"] {
                #expect(
                    !Qwen4ExpSelectorStream.applies(
                        modelType: modelType, gpu: Self.m5Ultra,
                        environment: Self.environment(raw)),
                    "\(modelType) \(raw)")
            }
            let on = Self.environment("1")
            #expect(
                !Qwen4ExpSelectorStream.applies(
                    modelType: modelType, gpu: Self.m5Ultra,
                    environment: Self.environment(
                        "1", extra: ["DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR": "0"])))
            #expect(
                !Qwen4ExpSelectorStream.applies(
                    modelType: modelType, gpu: Self.m5Ultra,
                    environment: Self.environment(
                        "1", extra: ["DARKBLOOM_QWEN4_QSA_SELECTOR_V2": "0"])))
            #expect(
                !Qwen4ExpSelectorStream.applies(
                    modelType: modelType, gpu: Self.m5Ultra,
                    environment: Self.environment(
                        "1", extra: ["DARKBLOOM_QWEN4_QSA_INDEXER": "0"])))
            #expect(
                !Qwen4ExpSelectorStream.applies(
                    modelType: modelType, gpu: Self.m5Ultra,
                    environment: Self.environment(
                        "1", extra: ["DARKBLOOM_QWEN4_QSA_INDEXER_STEEL": "1"])))
            #expect(
                !Qwen4ExpSelectorStream.applies(
                    modelType: modelType, gpu: Self.m5Ultra,
                    environment: Self.environment(
                        "1", extra: ["DARKBLOOM_QWEN4_QSA_PACKED_SCORE": "1"])))
            #expect(
                Qwen4ExpSelectorStream.applies(
                    modelType: modelType, gpu: Self.m5Ultra, environment: on))
        }
        for gpu in [
            "Apple M5 Max", "Apple M5", "Apple M5 Pro", "Apple M4 Max", "applegpu_g17s", "",
        ] {
            #expect(
                !Qwen4ExpSelectorStream.applies(
                    modelType: "qwen4_moe", gpu: gpu, environment: Self.environment("1")), "\(gpu)")
        }
        for modelType in [
            "qwen4_exp", "qwen4_exp_text", "qwen4_moe_mtp", "qwen3_moe", "Qwen4_MoE", "",
        ] {
            #expect(
                !Qwen4ExpSelectorStream.applies(
                    modelType: modelType, gpu: Self.m5Ultra,
                    environment: Self.environment("1")),
                "\(modelType)")
        }
        #expect(
            !Qwen4ExpSelectorStream.applies(
                modelType: nil, gpu: Self.m5Ultra, environment: Self.environment("1")))
    }

    @Test func streamKernelsKeepParentChainAndDoubleBuffer() {
        let base = Qwen4ExpSelectorStream.singleSource(overlay: false)
        let overlay = Qwen4ExpSelectorStream.singleSource(overlay: true)
        let batched = Qwen4ExpSelectorStream.batchedSource(bindings: 4)
        for source in [base, overlay, batched] {
            #expect(source.contains("constexpr int BN = 32;"))
            #expect(source.contains("constexpr int SGS = 4;"))
            #expect(source.contains("threadgroup T Bs[2][BN * LDB];"))
            #expect(source.contains("uint4 pf[PER_THREAD];"))
            #expect(source.contains("uint4(0)"))
            #expect(source.contains("*((const device uint4*)"))
            #expect(source.contains("for (uint tile = tg_n; tile < uint(tiles_n);"))
            #expect(source.contains("qsa_tile_matmad<float, 1, 1, 1>(C, Atile, Btile, C);"))
            #expect(source.contains("metal::max(scratch[0 * 8 + int(lane)], 0.0f)"))
            #expect(source.contains("metal::max(scratch[3 * 8 + int(lane)], 0.0f)"))
            #expect(source.contains("masked ? kSentinel : acc * kInvSqrtD;"))
            #expect(source.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"))
        }
        // Overlay keeps M=1's one pair and reads the base/overlay split.
        #expect(overlay.contains("constexpr int MAX_PAIRS = 1;"))
        #expect(overlay.contains("const int recent_start = int(layout[0]);"))
        #expect(overlay.contains(": overlay + ulong(gn - recent_start) * o_n;"))
        #expect(!base.contains("const int recent_start"))
        #expect(base.contains("constexpr int MAX_PAIRS = 4;"))
        // Batched rows bind pooled0..3 and read per-row params.
        #expect(batched.contains("const device T* pooled = pooled0;"))
        for row in 1 ..< 4 {
            #expect(batched.contains("if (batch_row == \(row)u) pooled = pooled\(row);"))
        }
        #expect(batched.contains("const int N = int(row_params[1u + 2u * batch_row]);"))
        #expect(batched.contains("const int mask_off = int(row_params[2u + 2u * batch_row]);"))
        #expect(batched.contains("scores += size_t(batch_row) * size_t(M) * out_stride;"))
    }

    @Test func unverifiedKindsNeverTakeTheStream() {
        Qwen4ExpSelectorStream.resetVerdictsForTesting()
        #expect(!Qwen4ExpSelectorStream.readySingle(dtype: .bfloat16, overlay: false, forced: false))
        #expect(!Qwen4ExpSelectorStream.readySingle(dtype: .bfloat16, overlay: true, forced: false))
        #expect(Qwen4ExpSelectorStream.readySingle(dtype: .bfloat16, overlay: false, forced: true))
        #expect(Qwen4ExpSelectorStream.readySingle(dtype: .bfloat16, overlay: true, forced: true))
        for bindings in [1, 2, 4, 8] {
            #expect(
                !Qwen4ExpSelectorStream.verifiedBatched(dtype: .bfloat16, bindings: bindings))
        }
    }

    @Test func selfCheckMatchesParentBitsForEveryKindWhenEnabled() {
        Qwen4ExpSelectorStream.resetVerdictsForTesting()
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let result = Qwen4ExpSelectorStream.preCheck(dtypes: [.bfloat16])
        #expect(result.checked == 6)
        #expect(result.failed == 0)
        #expect(Qwen4ExpSelectorStream.verifiedSingle(dtype: .bfloat16, overlay: false))
        #expect(Qwen4ExpSelectorStream.verifiedSingle(dtype: .bfloat16, overlay: true))
        for bindings in [1, 2, 4, 8] {
            #expect(
                Qwen4ExpSelectorStream.verifiedBatched(dtype: .bfloat16, bindings: bindings))
        }
    }
}
