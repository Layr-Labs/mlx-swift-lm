// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

@Suite("B3 long Top-K", .serialized)
struct Qwen4ExpLongTopKTests {
    typealias Plan = Qwen4ExpLongTopK

    @Test func exactShapesAndCapacity() {
        for (n, old, larger) in [
            (8193, 5, 3), (12517, 7, 4), (32768, 16, 8),
            (32797, 17, 9), (75044, 32, 19), (98304, 32, 24),
        ] {
            for arm in Plan.Arm.allCases {
                let p = Plan.partitions([8193, n, n], arm)
                #expect(p == (arm.large ? larger : old))
            }
        }
        for shape in [[8192, 8193, 8193], [10000, 9000], [98305, 8193, 8193], [Int.max, 8193, 8193]] {
            #expect(Plan.partitions(shape, .both) == nil)
        }
    }

    @Test func originalScopeOnly() {
        var e = [
            Plan.key: "p4", "DARKBLOOM_PREFIX_CACHE": "0", "DARKBLOOM_PREFIX_CACHE_MEMORY": "0",
        ]
        func allowed(_ w: Int, _ wide: Bool, _ f: [String: String]) -> Bool {
            Plan.allowed(w, f, wide: wide, gpu: "Apple M5 Ultra", arch: "applegpu_g17d")
        }
        #expect(allowed(1, false, e))
        #expect(!allowed(2, false, e))
        #expect(!Plan.allowed(1, e, wide: false, gpu: "Apple M5 Max", arch: "applegpu_g17s"))
        #expect(!Plan.allowed(1, e, wide: false, gpu: "Apple M5 Ultra", arch: "?"))
        #expect(!Plan.allowed(1, e, wide: false, gpu: "?", arch: "applegpu_g17d"))
        e["DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE"] = "1"
        e["DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH"] = "1"
        e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"] = "5"
        e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] = "1"
        #expect(allowed(2, true, e))
        for k in e.keys {
            var f = e
            f[k] = nil
            #expect(!allowed(2, true, f))
        }
        for w in [0, 3, 4, 6] { #expect(!allowed(w, true, e)) }
        for raw in ["", "0", "1", "P4", "p4 ", " both", "wide\n"] {
            var f = e
            f[Plan.key] = raw
            #expect(!allowed(2, true, f))
        }
        for key in ["B3_GATEUP_REUSE", "MTP_B3_DRAFT_TILE", "MTP_B3_DRAFT_ARGMAX",
            "QSA_BLOCK_BITMAP", "SPARSE_BATCH_OPT", "MTP_COHORT_ROW_BUDGET"] {
            var f = e
            f["DARKBLOOM_QWEN4_" + key] = "1"
            #expect(!allowed(2, true, f))
        }
    }

    @Test func sparseBatchOptInIsExact() {
        let e = [
            Plan.key: "p4", Plan.adaptiveKey: "1", "DARKBLOOM_PREFIX_CACHE": "0",
            "DARKBLOOM_PREFIX_CACHE_MEMORY": "0", "DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK": "1",
            "DARKBLOOM_QWEN4_SPARSE_BATCH_OPT": "all", "DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH": "1",
            "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH": "1", "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS": "5",
        ]
        func ok(_ width: Int, _ f: [String: String], _ wide: Bool = true) -> Bool {
            Plan.allowedAdaptive(width, f, wide: wide, gpu: "Apple M5 Ultra", arch: "applegpu_g17d")
        }
        for w in [1, 2] {
            #expect(ok(w, e))
            #expect(!ok(w, e, false))
            #expect(!Plan.allowed(w, e, wide: true, gpu: "Apple M5 Ultra", arch: "applegpu_g17d"))
            #expect(!Plan.allowedAdaptive(w, e, wide: true, gpu: "Apple M5 Max", arch: "applegpu_g17s"))
            #expect(!Plan.allowedAdaptive(w, e, wide: true, gpu: "Apple M5 Ultra", arch: "?"))
            for k in e.keys {
                var f = e
                f[k] = nil
                #expect(!ok(w, f))
                for v in ["", " true", "ALL", "all ", "on", "both", "wide", "1\n"] {
                    f[k] = v
                    #expect(!ok(w, f))
                }
            }
            for name in ["B3_GATEUP_REUSE", "MTP_B3_DRAFT_TILE", "MTP_B3_DRAFT_ARGMAX",
                "QSA_BLOCK_BITMAP", "QSA_B3_K_FIRST", "PLAIN_LONGCTX_STACK", "SPARSE_SELECT_WIDE",
                "MTP_COHORT_ROW_BUDGET", "GDN_MULTIROW_DEFERRED", "KERNEL_CHOICE_PINS",
                "HC_FOLD3_WIDTH", "B3_BLOCK_GATHER", "QSA_BATCHED_HEADPACK", "QSA_SCORE_STREAM"] {
                var f = e
                f["DARKBLOOM_QWEN4_" + name] = "0"
                #expect(!ok(w, f))
            }
            var f = e
            f[Plan.traceKey] = "1"
            #expect(ok(w, f))
            f[Plan.traceKey] = "true"
            #expect(!ok(w, f))
        }
        for w in [0, 3, 4, 6] { #expect(!ok(w, e)) }
    }

    @Test func repeatedBankDoesNotCountAsTen() {
        let owners = (0 ..< 10).map { _ in Plan() }
        withExtendedLifetime(owners) {
            let ids = owners.map { ObjectIdentifier($0) }
            let banks = Set(ids)
            let a = Plan.Witness(probe: true)
            let b = Plan.Witness(probe: false)
            let scores = MLXArray([Float(0)])
            let selected = MLXArray([Int32(0)])
            #expect(!a.returned(ids[0], 4, scores, selected))
            for id in ids {
                a.record(id, 4, scores, selected)
                b.record(ids[0], 4, scores, selected)
                if id == ids[0] {
                    #expect(a.returned(id, 4, scores, selected))
                    #expect(!a.returned(id, 4, selected, scores))
                    #expect(!a.returned(id, 9, scores, selected))
                    #expect(!b.returned(id, 4, scores, selected))
                }
            }
            #expect(!a.returned(ids[0], 4, scores, selected))
            #expect(a.summary(2, banks: banks).hasSuffix("full=1\n"))
            #expect(b.summary(2, banks: banks).hasSuffix("full=0\n"))
            a.record(ids[0], 4, scores, selected)
            #expect(a.summary(2, banks: banks).hasSuffix("full=0\n"))
        }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"
        && ProcessInfo.processInfo.environment["DARKBLOOM_TEST_B3_ADAPTIVE_TOPK"] == "1"))
    func adaptiveWideOrdering() throws {
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
        try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
        let base = Qwen4ExpBatchedSparseSelect.preCheck(dtypes: [.bfloat16], verify: true)
        let wide = Qwen4ExpWideSelect.preCheck(
            dtypes: [.bfloat16], verify: true, adaptiveGrid: true)
        try #require(base.checked > 0 && base.failed == 0)
        try #require(wide.checked > 0 && wide.failed == 0)
        for w in [1, 2] {
            #expect(Plan.probe(w, arm: .p4, wide: true))
            #expect(Plan.adaptiveProbe(w))
        }
    }

    @Test func sortSchedule() throws {
        let text = Plan.sortTail()
        // Ten exchange rounds plus the one barrier before the scratch wipe.
        let clearBarrier = "metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);"
        #expect(text.components(separatedBy: clearBarrier).count == 2)
        let sort = text.replacingOccurrences(of: clearBarrier, with: "")
        #expect(sort.components(separatedBy: "threadgroup_barrier(").count == 11)
        #expect(text.components(separatedBy: "metal::simd_shuffle(").count == 36)
        let body = try #require(Plan.sortedSource)
        #expect(!body.contains("qsa_bitonic_sort_512_1024(sel_idx, tid);"))
        #expect(body.contains("idx >= idx_threshold"))
        #expect(body.hasSuffix(text))
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"
        && ProcessInfo.processInfo.environment["DARKBLOOM_TEST_B3_LONG_TOPK"] == "1"))
    func exactDeviceOrdering() throws {
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
        try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
        for arm in Plan.Arm.allCases {
            for (width, wide) in [(1, false), (1, true), (2, true)] {
                #expect(Plan.probe(width, arm: arm, wide: wide))
            }
        }
    }
}
