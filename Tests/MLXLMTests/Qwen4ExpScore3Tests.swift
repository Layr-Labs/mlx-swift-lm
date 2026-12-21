// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

@Suite("Three-row packed narrow scores", .serialized)
struct Qwen4ExpScore3Tests {
    typealias Plan = Qwen4ExpScore3

    @Test func perRowBandAndRaggedBounds() {
        for counts in [
            [512, 513, 514], [1024, 1024], [513, 513, 513, 513], [8191, 8192, 8193],
            [24575, 24576, 24577], [49151, 49152, 49153], [98304, 98304, 98305],
            [Int.max, 8193, 8193], [Int.min, 8193, 8193],
        ] {
            #expect(Qwen4ExpScore3Kernel.band(counts) == nil)
        }
        #expect(Qwen4ExpScore3Kernel.band([513, 514, 8191]) == 0)
        #expect(Qwen4ExpScore3Kernel.band([8192, 12517, 24575]) == 1)
        #expect(Qwen4ExpScore3Kernel.band([24576, 32797, 49151]) == 2)
        #expect(Qwen4ExpScore3Kernel.band([49152, 75044, 98304]) == 3)
    }

    @Test func permission() {
        let base = [
            Plan.key: "1", "DARKBLOOM_PREFIX_CACHE": "0", "DARKBLOOM_PREFIX_CACHE_MEMORY": "0",
            "DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH": "1",
            "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH": "1",
            "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS": "5",
        ]
        func ok(_ width: Int, _ env: [String: String]) -> Bool {
            Plan.allowed(width, env, gpu: "Apple M5 Ultra", arch: "applegpu_g17d")
        }
        #expect(ok(1, base))
        #expect(ok(2, base))
        #expect(!ok(0, base))
        #expect(!ok(3, base))
        for key in base.keys {
            var e = base
            e[key] = nil
            #expect(!ok(2, e))
            e[key] = base[key]! + " "
            #expect(!ok(2, e))
        }
        for key in [
            "SPARSE_SELECT_WIDE", "SPARSE_BATCH_OPT", "B3_LONG_TOPK", "B3_RANK3",
            "B3_ADAPTIVE_TOPK", "QSA_SCORE_STREAM", "QSA_BATCHED_HEADPACK", "GDN_MULTIROW_DEFERRED",
            "KERNEL_CHOICE_PINS", "QSA_PACKED_SCORE", "QSA_HEADPACK_SCORE",
            "MTP_COHORT_ROW_BUDGET", "QSA_BLOCK_BITMAP", "PLAIN_LONGCTX_STACK", "QSA_B3_K_FIRST",
        ] {
            var e = base
            e["DARKBLOOM_QWEN4_" + key] = "1"
            #expect(!ok(2, e))
        }
        #expect(!Plan.allowed(1, base, gpu: "Apple M5 Max", arch: "applegpu_g17s"))
        #expect(!Plan.allowed(2, base, gpu: "Apple M5 Ultra", arch: "unknown"))
        #expect(!Plan.allowed(1, base, gpu: "unknown", arch: "applegpu_g17d"))
    }

    @Test func onlyNarrowThreeRowCollectorsCanUseTheBank() {
        typealias Collector = Qwen4ExpBatchedSparseQSA.Collector
        let owner = Plan()
        let id = ObjectIdentifier(owner)
        for width in 1 ... 2 {
            let active = Collector(rows: 3, width: width, selects: true, score3Bank: id)
            #expect(active.score3Bank == id)
        }
        for c in [
            Collector(rows: 2, selects: true, score3Bank: id),
            Collector(rows: 3, width: 3, selects: true, score3Bank: id),
            Collector(rows: 3, selects: true, wide: true, score3Bank: id),
            Collector(rows: 3, selects: true, longBank: id, score3Bank: id),
            Collector(rows: 3, selects: true, score3Bank: id, bitmap: true),
            Collector(rows: 3, selects: true, score3Bank: id, keyMajorBank: 0),
        ] { #expect(c.score3Bank == nil) }
    }

    @Test func profilingAliasesKeepTheParent() {
        for alias in ["W7F_SCORE_HEADPACK4", "W7F_SCORE_HEADPACK4_64"] {
            let e = [Plan.key: "1", "DARKBLOOM_PREFIX_CACHE": "0",
                "DARKBLOOM_PREFIX_CACHE_MEMORY": "0", alias: "1"]
            #expect(!Plan.allowed(1, e, gpu: "Apple M5 Ultra", arch: "applegpu_g17d"))
        }
    }

    @Test func pairedSourceUsesIndependentBindingsAndSharedStride() throws {
        let s = try #require(Qwen4ExpDecodeSelector.score3Source())
        for term in [
            "MAX_PAIRS = 1;", "pooled0;", "pooled1;", "pooled2;", "queries_strides[0]",
            "row_params[1u + 2u * r3]", "row_params[2u + 2u * r3]",
            "size_t(q0) * stride3", "size_t(q1) * stride3", "d += 8",
            "(mask_off + q0 + 1) / 4", "(mask_off + q1 + 1) / 4",
        ] {
            #expect(s.contains(term))
        }
        for term in ["pooled_strides", "pooled_shape", "mask_q_offset", "pooled3"] {
            #expect(!s.contains(term))
        }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"
        && ProcessInfo.processInfo.environment["DARKBLOOM_TEST_B3_SCORE3"] == "1"))
    func exactParentScoresAndIDs() throws {
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
        try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
        for width in 1 ... 2 {
            for slot in 0 ... 3 {
                try #require(Plan.probe(width, slot: slot, timing: false))
            }
        }
    }
}
