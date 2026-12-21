// Copyright © 2026 Eigen Labs Inc.
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    @Suite(.serialized)
    struct Qwen4ExpHead6Tests {
        @Test func onlyExplicitNativeProfile() {
            let env = [
                "DARKBLOOM_QWEN4_MTP_HEAD6": "1",
                "DARKBLOOM_PREFIX_CACHE": "0",
                "DARKBLOOM_PREFIX_CACHE_MEMORY": "0",
                "DARKBLOOM_QWEN4_MTP_FIXED_DEPTH": "3",
                "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS": "5",
                "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH": "1",
                "DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK": "1",
                "DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8": "1",
            ]
            let allows = Qwen4ExpPlaneHead.allowsSix
            #expect(allows(env, "Apple M5 Ultra", "applegpu_g17d"))
            #expect(!allows(env, "Apple M5 Ultra", "applegpu_g17s"))
            #expect(!allows(env, "Apple M5 Max", "applegpu_g17d"))
            #expect(!allows(env, "unknown", "unknown"))
            for key in env.keys {
                for value in [nil, "1 ", "on", "01", " 0"] as [String?] {
                    var changed = env
                    changed[key] = value
                    #expect(!allows(changed, "Apple M5 Ultra", "applegpu_g17d"))
                }
            }
            for other in [
                "DARKBLOOM_QWEN4_MTP_B3_PLANE_HEAD",
                "DARKBLOOM_QWEN4_MTP_ACCEPT3", "DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS",
                "DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED", "DARKBLOOM_CBV2_MTP_JOIN_PICK",
            ] {
                for value in ["1", "0", "", "revoked"] {
                    var changed = env
                    changed[other] = value
                    #expect(!allows(changed, "Apple M5 Ultra", "applegpu_g17d"))
                }
            }
            let fresh = CBv2ParallelArgMax.DeferredValidVocab()
            #expect(!fresh.permitsHead6)
        }

        #if DEBUG
        @Test(.enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_HEAD6_DEVICE_TEST"] == "1"))
        func exactSixAgainstFullSyntheticBank() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
            try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
            try #require(Qwen4ExpHCPrefillNax.available)
            let absent = MLXArray([Int32(-1), -1, -1]).reshaped(3, 1)
            let tokens = MLXArray([Int32(1), 61, 3, 71, 5, 248_076]).reshaped(3, 2)
            let seeds = Qwen4ExpPlaneHead.sixSeeds(tokens, missing: absent)
            try checkedEval(seeds)
            #expect(seeds.asArray(Int32.self) == [61, -1, 71, -1, 248_076, -1])
            let n = Qwen4ExpReservedTokenMask.vocabularySize
            let high = MLXRandom.randInt(0 ..< Int32(65536), [n, 384], key: MLXRandom.key(6128))
            let low = MLXRandom.randInt(0 ..< Int32(65536), [n, 384], key: MLXRandom.key(6130))
            let w = high.asType(.uint32) * MLXArray(UInt32(65536)) + low.asType(.uint32)
            let scales = (abs(MLXRandom.normal([n, 32], key: MLXRandom.key(6131)))
                * Float(0.002) + Float(0.002)).asType(.bfloat16)
            // The final valid row beats the ordinary rows for positive
            // constant inputs. The masked tail would otherwise win.
            let ordinary = (scales.asType(.float32) * Float(-32)).asType(.bfloat16)
            let last = MLXArray([Float](repeating: 1, count: 32)).reshaped(1, 32)
            let reserved = MLXArray([Float](repeating: 2, count: 243 * 32)).reshaped(243, 32)
            let offsets = concatenated([
                ordinary[0 ..< 248_076, 0...], last.asType(.bfloat16), reserved.asType(.bfloat16),
            ], axis: 0)
            try checkedEval([w, scales, offsets])
            let linear = QuantizedLinear(
                weight: w, bias: nil, scales: scales, biases: offsets, groupSize: 64,
                bits: 6, mode: .affine)
            Qwen4ExpTileQMV.resetForTesting()
            defer { Qwen4ExpTileQMV.resetForTesting() }
            let pre = Qwen4ExpAffineQMM.preCheckTiles(linear)
            try #require(pre.checked > 0 && pre.failed == 0)
            let ones = MLXArray([Float](repeating: 1, count: 6 * 2048))
                .asType(.bfloat16).reshaped(3, 2, 2048)
            let all = Qwen4ExpMultirowHead.logits(linear, ones, multiToken: true, tile: true)
                .reshaped(6, n)
            let valid = try #require(CBv2ParallelArgMax.pick(all, validVocab: 248_077))
            let raw = try #require(CBv2ParallelArgMax.pick(all))
            try checkedEval([valid.tokens, raw.tokens])
            #expect(valid.tokens.asArray(Int32.self).allSatisfy { $0 == 248_076 })
            #expect(raw.tokens.asArray(Int32.self).allSatisfy { $0 >= 248_077 })
            let matched = Qwen4ExpPlaneHead.compareSixForTesting(linear) { x in
                Qwen4ExpMultirowHead.logits(linear, x, multiToken: true, tile: true)
            }
            #expect(matched)
            let cold = Qwen4ExpPlaneHead()
            let mixed = MLXArray.zeros([3, 2, 2048], dtype: .bfloat16)
            #expect(cold.pickSix(linear, mixed: mixed, tokens: tokens, limit: 248_077) == nil)
        }
        #endif
    }
}
