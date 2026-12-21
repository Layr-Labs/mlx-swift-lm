// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

@Suite("Three-request fused GDN input", .serialized)
struct Qwen4ExpGDN3Tests {
    typealias Plan = Qwen4ExpGDN3

    @Test(.enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"
        && ProcessInfo.processInfo.environment["DARKBLOOM_TEST_B3_GDN3"] == "1"))
    func preparedStripMatchesParentBits() throws {
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Plan.allowed(2, Qwen4ExpEnvironment.snapshot,
            gpu: Qwen4ExpInexactOptIn.gpuName, arch: GPU.deviceInfo().architecture))
        let matrix = MLXRandom.normal([12_352, 2048], key: MLXRandom.key(876)).asType(.bfloat16)
        let (weight, scales, bias) = quantized(matrix, groupSize: 64, bits: 8)
        let biases = try #require(bias)
        for width in [1, 2] {
            let launch = try #require(Qwen4ExpVerifyTile8.prepareGDN3(width: width))
            for stride in [2048, 2049] {
                let raw = MLXRandom.normal([3, width, stride], key: MLXRandom.key(UInt64(stride)))
                    .asType(.bfloat16)
                let x = raw[0..., 0..., 0 ..< 2048]
                let parent = try #require(Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: weight, scales: scales, biases: biases, bits: 8, groupSize: 64, tile: true))
                let exact = try Qwen4ExpExpertFront.matches([parent], launch([x, weight, scales, biases]))
                #expect(exact)
            }
        }
    }

    @Test func onlyPlainOrCapturedPair() {
        for rows in 0 ... 6 {
            for w in 0 ... 8 {
                for captured in [false, true] {
                    for decode in [false, true] {
                        let expected = rows == 3 && w == (captured ? 2 : 1) && decode != captured
                        #expect(Plan.accepts(
                            batch: rows, width: w, capture: captured, decode: decode) == expected)
                    }
                }
            }
        }
    }

    @Test func scopedOptIn() {
        let env = [
            Plan.key: "1", "DARKBLOOM_PREFIX_CACHE": "0", "DARKBLOOM_PREFIX_CACHE_MEMORY": "0",
            "DARKBLOOM_QWEN4_GDN_W23_VEC": "1",
            "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS": "5",
            "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH": "1",
        ]
        func ok(_ width: Int, _ e: [String: String]) -> Bool {
            Plan.allowed(width, e, gpu: "Apple M5 Ultra", arch: "applegpu_g17d")
        }
        for w in [1, 2] {
            #expect(ok(w, env))
            #expect(!ok(w, [:]))
            for (chip, arch) in [
                ("Apple M5 Max", "applegpu_g17s"), ("Apple M5 Max", "applegpu_g17d"),
                ("Apple M5 Ultra", "applegpu_g17s"), ("", ""), ("Apple M5 Ultra", ""),
            ] {
                #expect(!Plan.allowed(w, env, gpu: chip, arch: arch))
            }
            for k in env.keys {
                var trial = env
                trial[k] = nil
                let plain = w == 1 && k.contains("MTP_COHORT")
                #expect(ok(w, trial) == plain)
                for malformed in ["", "true", "1 ", "01", "off"] {
                    trial[k] = malformed
                    #expect(ok(w, trial) == plain)
                }
            }
            for k in [
                "DARKBLOOM_QWEN4_TILE_R4", "DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS",
                "DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED",
            ] {
                var trial = env
                trial[k] = "1"
                #expect(!ok(w, trial))
            }
        }
        var budget = env
        budget["DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET"] = "6"
        #expect(!ok(2, budget))
        for w in [-1, 0, 3, 6, Int.max] { #expect(!ok(w, env)) }
    }

    @Test func cursorRequiresLiveOrderedBanksAndSingleUse() {
        var cursor = Plan.Progress()
        for bank in 0 ..< 30 {
            #expect(cursor.index == bank)
            var stale = cursor
            let r1 = stale.accept(live: false, matched: true)
            #expect(!r1)
            let r2 = stale.accept(live: true, matched: true)
            #expect(!r2)
            let r3 = stale.finish(live: true)
            #expect(r3 == -1)
            var changed = cursor
            let r4 = changed.accept(live: true, matched: false)
            #expect(!r4)
            let r5 = changed.accept(live: true, matched: true)
            #expect(!r5)
            var partial = cursor
            let r6 = partial.finish(live: true)
            #expect(r6 == bank)
            let r7 = partial.accept(live: true, matched: true)
            #expect(!r7)
            let r8 = cursor.accept(live: true, matched: true)
            #expect(r8)
        }
        var extra = cursor
        let r9 = extra.accept(live: true, matched: true)
        #expect(!r9)
        let r10 = extra.finish(live: true)
        #expect(r10 == -1)
        var revoked = cursor
        let r11 = revoked.finish(live: false)
        #expect(r11 == -1)
        let r12 = cursor.finish(live: true)
        #expect(r12 == 30)
        let r13 = cursor.finish(live: true)
        #expect(r13 == -1)
    }
}
