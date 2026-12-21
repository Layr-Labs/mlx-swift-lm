// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

@Suite("Qwen4 three-request expert reuse", .serialized)
struct Qwen4ExpBatchExpertFrontTests {
    typealias Plan = Qwen4ExpBatchExpertFront
    typealias Front = Qwen4ExpExpertFront

    @Test func optInRequiresExactIdentity() {
        func eligible(
            _ model: String? = "qwen4_moe", gpu: String = "Apple M5 Ultra",
            arch: String = "applegpu_g17d", key: String = "1", conflicting: String? = nil
        ) -> Bool {
            var env = [Plan.key: key, "DARKBLOOM_PREFIX_CACHE": "0", "DARKBLOOM_PREFIX_CACHE_MEMORY": "0"]
            if let conflicting { env[conflicting] = "1" }
            return Plan.eligible(model: model, gpu: gpu, arch: arch, environment: env)
        }
        #expect(eligible())
        #expect(eligible("qwen4_moe_text"))
        for key in ["DARKBLOOM_QWEN4_EXACT_ROUTER", "DARKBLOOM_QWEN4_EXACT_SHARED_GATE"] {
            #expect(!Plan.eligible(
                model: "qwen4_moe", gpu: "Apple M5 Ultra", arch: "applegpu_g17d",
                environment: [Plan.key: "1", key: "0", "DARKBLOOM_PREFIX_CACHE": "0",
                    "DARKBLOOM_PREFIX_CACHE_MEMORY": "0"]))
        }
        #expect(!eligible(nil))
        #expect(!eligible("qwen4_moe_27b"))
        #expect(!eligible("qwen3_5"))
        #expect(!eligible(gpu: "Apple M5 Max"))
        #expect(!eligible(arch: "applegpu_g17s"))
        for key in ["", " 1", "1 ", "0", "on", "true"] { #expect(!eligible(key: key)) }
        #expect(!eligible(conflicting: "DARKBLOOM_QWEN4_DECODE_MOE_SB20"))
        #expect(!eligible(conflicting: "DARKBLOOM_QWEN4_MULTIROW_MOE_FRONT_BAND"))
        #expect(!eligible(conflicting: "DARKBLOOM_QWEN4_B3_GATEUP_REUSE"))
        #expect(!eligible(conflicting: "DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED"))
        #expect(!eligible(conflicting: "DARKBLOOM_PREFIX_CACHE_MEMORY"))
    }

    @Test func rejectionAfterFrontCannotQualifyFallback() {
        let hit = Plan.Witness()
        hit.complete(downUsed: nil)
        #expect(!hit.fired(requireDown: false))
        #expect(!hit.fired(requireDown: true))
        hit.complete(downUsed: false)
        #expect(hit.fired(requireDown: false))
        #expect(!hit.fired(requireDown: true))
        let both = Plan.Witness()
        both.complete(downUsed: true)
        #expect(both.fired(requireDown: true))
        both.complete(downUsed: true)
        #expect(!both.fired(requireDown: true))
    }

    @Test func pairedAndSixRowIndexingAreSeparate() {
        let a = Front.compactFrontSource(six: false)
        let b = Front.compactFrontSource(six: true)
        #expect(a.contains("(t < 4 ? x : x2) + size_t(t & 3)"))
        #expect(a.contains("(t3 < 4u ? x : x2) + size_t(t3 & 3u)"))
        #expect(!b.contains("x2"))
        #expect(b.contains("x + size_t(t3) * 2048u"))
        #expect(b.contains("while (rem != 0u)"))
        #expect(b.contains("if (lane < 6u)"))
        let route = Front.compactRouteSource(six: true)
        #expect(!route.contains("logits2"))
        #expect(route.contains("if (b_idx < 6u)"))
        #expect(route.contains("if (tid < 48u)"))
        #expect(Front.compactRouteSource(six: false).contains("if (tid < 64u)"))
    }

    @Test(.enabled(if: Plan.downEnabled && ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"
        && ProcessInfo.processInfo.environment["DARKBLOOM_TEST_B3_DOWN"] == "1"))
    func downMatchesEveryRankAndSharedProjection() throws {
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Plan.eligible(
            model: "qwen4_moe", gpu: Qwen4ExpInexactOptIn.gpuName,
            arch: GPU.deviceInfo().architecture, environment: Qwen4ExpEnvironment.snapshot))
        func packed(_ shape: [Int], bits: Int, group: Int, seed: UInt64) -> Front.Packed {
            let matrix = MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16)
            let (w, s, b) = quantized(matrix, groupSize: group, bits: bits)
            return (w, s, b!, bits, group)
        }
        let shared = packed([2048, 512], bits: 8, group: 128, seed: 31)
        let routed = packed([256, 2048, 512], bits: 4, group: 64, seed: 32)
        for rows in [1, 2, 4, 5, 7, 8] {
            #expect(Qwen4ExpExpertTail.batchDownLaunch(rows: rows) == nil)
        }
        for width in [1, 2] {
            let window = try #require(Front.batchExpertLaunches(width: width))
            let launch = try #require(Qwen4ExpExpertTail.batchDownLaunch(rows: 3 * width))
            let tail = Qwen4ExpExpertTail(shared: shared, routed: routed, rows: 3 * width)
            for trial in 0 ... 2 {
                let exact = try window.checkDown(tail, launch: launch, trial: trial)
                #expect(exact)
            }
        }
    }

    @Test(.enabled(if: Plan.enabled && ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"
        && ProcessInfo.processInfo.environment["DARKBLOOM_TEST_B3_DOWN"] == "1"))
    func preservesEveryOutputAndRank() throws {
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Plan.eligible(
            model: "qwen4_moe", gpu: Qwen4ExpInexactOptIn.gpuName,
            arch: GPU.deviceInfo().architecture, environment: Qwen4ExpEnvironment.snapshot))
        func packed(_ dims: [Int], bits: Int, group: Int, seed: UInt64) -> Front.Packed {
            let matrix = MLXRandom.normal(dims, key: MLXRandom.key(seed)).asType(.bfloat16)
            let (w, s, b) = quantized(matrix, groupSize: group, bits: bits)
            return (w, s, b!, bits, group)
        }
        let gate = packed([512, 2048], bits: 8, group: 128, seed: 11)
        let up = packed([512, 2048], bits: 8, group: 128, seed: 12)
        let logit = packed([1, 2048], bits: 8, group: 64, seed: 13)
        let routed = packed([256, 1024, 2048], bits: 4, group: 64, seed: 14)
        for width in [1, 2] {
            let window = try #require(Front.batchExpertLaunches(width: width))
            let raw = MLXRandom.normal(
                [3, width, 2056], key: MLXRandom.key(UInt64(width + 21))).asType(.bfloat16)
            let x = raw[0..., 0..., 0 ..< 2048]
            for trial in 0 ... 2 {
                let values = Plan.forcedLogits(rows: 3 * width, trial: trial)
                let logits = MLXArray(values).reshaped([3, width, 256]).asType(.bfloat16)
                let p = Front(
                    gate: gate, up: up, gateLogit: logit, routed: routed, logits: logits,
                    adjacent: true)
                let a = try #require(p.run(.folded, x))
                let b = try #require(window.apply(p, x))
                let equal = try Front.matches(
                    [a.swiglu, a.gateLogit, a.routed, a.ids, a.scores],
                    [b.swiglu, b.gateLogit, b.routed, b.ids, b.scores])
                #expect(equal)
                #expect(window.apply(p, x.reshaped([1, 3 * width, 2048])) == nil)
                #expect(window.apply(p, x[0 ..< 2, 0..., 0...]) == nil)
            }
        }
    }
}
