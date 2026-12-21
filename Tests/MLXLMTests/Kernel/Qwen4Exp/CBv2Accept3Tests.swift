// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    @Suite(.serialized)
    struct CBv2Accept3Tests {
        @Test func exactOptIn() {
            let env = [
                "DARKBLOOM_QWEN4_MTP_ACCEPT3": "1",
                "DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK": "1",
                "DARKBLOOM_QWEN4_MTP_FIXED_DEPTH": "3",
                "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH": "1",
                "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS": "5",
                "DARKBLOOM_PREFIX_CACHE": "0",
                "DARKBLOOM_PREFIX_CACHE_MEMORY": "0",
            ]
            let allowed = Qwen4ExpInlineMTPAssistant.allowsAccept3
            #expect(allowed(env, "Apple M5 Ultra", "applegpu_g17d"))
            for key in env.keys {
                var candidate = env
                for value: String? in [nil, " 1", "true", "01", "revoked"] {
                    candidate[key] = value
                    #expect(!allowed(candidate, "Apple M5 Ultra", "applegpu_g17d"))
                }
            }
            for other in [
                "DARKBLOOM_QWEN4_MTP_HEAD6", "DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS",
                "DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED", "DARKBLOOM_CBV2_MTP_JOIN_PICK",
            ] {
                for value in ["1", "0", "", "revoked"] {
                    var changed = env
                    changed[other] = value
                    #expect(!allowed(changed, "Apple M5 Ultra", "applegpu_g17d"))
                }
            }
            #expect(!allowed(env, "Apple M5 Max", "applegpu_g17s"))
            #expect(!allowed(env, "Apple M5 Ultra", "applegpu_g17s"))
            #expect(!allowed(env, "unknown", "applegpu_g17d"))
        }

        // Explicitly opt in only inside an exclusive test slot on an M5 Ultra.
        @Test(.enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_ACCEPT3_DEVICE_TEST"] == "1"))
        func exactParentAndIdentity() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
            try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
            let plan = try #require(CBv2ParallelArgMax.Accept3.prepare())
            let width = 248_320
            let limit = 248_077
            for mask in 0 ..< 8 {
                var data = [Float](repeating: -9, count: width * 6)
                for row in 0 ..< 6 {
                    data[row * width + 8 + row] = 2
                    data[row * width + 16_400 + row] = 2
                    data[row * width + limit] = .infinity
                    data[(row + 1) * width - 1] = .nan
                }
                data[width + limit - 1] = 8
                data[3 * width + 55] = -.infinity
                data[5 * width + 9] = .nan
                let logits = MLXArray(data).reshaped(3, 2, width).asType(.bfloat16)
                let bits = (0 ..< 3).map { Int32((mask >> $0) & 1) }
                let ids = (0 ..< 3).map { Int32(9 + $0 * 2) - bits[$0] }
                let drafts = MLXArray(ids).reshaped(3, 1)
                let got = try #require(plan.pick(logits, drafts: drafts, validVocab: limit))
                let parent = try #require(CBv2ParallelArgMax.pick(
                    logits.reshaped(6, width), validVocab: limit))
                let signed = CBv2NonFiniteLogits.invalidatingTargets(
                    parent.tokens, flags: parent.nonFinite).reshaped(3, 2)
                let safe = maximum(signed, MLXArray(Int32(0)))
                let offsets = Qwen4ExpInlineMTPAssistant.acceptedDrafts(
                    draftTokens: drafts, targetTokens: safe)
                let packet = concatenated([drafts.reshaped(-1), signed.reshaped(-1)], axis: 0)
                let results = [got.packet, got.targets, got.tokens, got.position]
                let refs = [packet, signed, safe, offsets]
                try checkedEval(results + refs)
                for (a, b) in zip(results, refs) {
                    #expect(a.shape == b.shape)
                    #expect(a.dtype == b.dtype)
                    #expect(a.asArray(Int32.self) == b.asArray(Int32.self))
                }
                #expect(got.position.asArray(Int32.self) == bits)
                #expect(got.packet.asArray(Int32.self) == ids + [8, 248_076, 10, -1, 12, -1])
                let item = CBv2MTPPrefoldSelection(
                    targets: got.targets, drafts: drafts, tokens: got.tokens, position: got.position)
                let matched = try #require(item.inputs(matching: got.targets, drafts: drafts))
                #expect(matched.tokens === got.tokens)
                #expect(matched.position === got.position)
                #expect(item.inputs(matching: signed, drafts: drafts) == nil)
                #expect(item.inputs(matching: got.targets, drafts: MLXArray(ids).reshaped(3, 1)) == nil)
                #expect(plan.pick(logits, drafts: drafts, validVocab: nil) == nil)
                #expect(plan.pick(logits, drafts: drafts, validVocab: limit + 1) == nil)
                #expect(plan.pick(logits.asType(.float32), drafts: drafts, validVocab: limit) == nil)
                #expect(plan.pick(logits, drafts: drafts.reshaped(1, 3), validVocab: limit) == nil)
                #expect(plan.pick(logits, drafts: drafts.asType(.uint32), validVocab: limit) == nil)
                #expect(plan.pick(logits.reshaped(1, 6, width), drafts: drafts, validVocab: limit) == nil)
            }
        }
    }
}
