// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Three-row narrow selector", .serialized)
struct Qwen4ExpRank3Tests {
    typealias Plan = Qwen4ExpRank3

    @Test func capacityAndRaggedRows() {
        for counts in [
            [8192, 8193, 8194], [8193, 8193], [8193, 8193, 8193, 8193],
            [98304, 12287, 65537], [98305, 98304, 98304],
            [Int.max, 8193, 8193], [Int.min, 8193, 8193],
        ] {
            #expect(Plan.partitions(counts) == nil)
        }
        #expect(Plan.partitions([8193, 12288, 8194]) == 3)
        #expect(Plan.partitions([12289, 12500, 12517]) == 4)
        #expect(Plan.partitions([32768, 32769, 32770]) == 9)
        #expect(Plan.partitions([75011, 75044, 75015]) == 19)
        #expect(Plan.partitions([98304, 12288, 65537]) == 24)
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
            "SPARSE_SELECT_WIDE", "SPARSE_BATCH_OPT", "B3_LONG_TOPK", "B3_SCORE3",
            "B3_ADAPTIVE_TOPK", "QSA_BATCHED_HEADPACK", "QSA_SCORE_STREAM", "GDN_MULTIROW_DEFERRED",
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

    @Test func orderingCode() {
        for merge in [false, true] {
            let source = Qwen4ExpRank3Kernel.source(merge: merge)
            #expect(source.contains("uint CAP = " + (merge ? "12u;" : "4u;")))
            #expect(source.contains("qsa_find_bin_1024("))
            #expect(source.contains("ties >= skip"))
            #expect(!source.contains("out_count"))
            #expect(!source.contains("bitonic"))
            #expect(source.contains("qwen4_ordered_key_32") == !merge)
            #expect(source.contains("int(slice_ids[base + off])") == merge)
        }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"
        && ProcessInfo.processInfo.environment["DARKBLOOM_TEST_B3_RANK3"] == "1"))
    func exactParentIDs() throws {
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
        try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
        try #require(Plan.probe(1))
        try #require(Plan.probe(2))
    }
}
