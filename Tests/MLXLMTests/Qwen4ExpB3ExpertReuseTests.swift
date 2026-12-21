// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

@Suite("Qwen4 B3 gate and up reuse", .serialized)
struct Qwen4ExpB3ExpertReuseTests {
    typealias Plan = Qwen4ExpB3ExpertReuse
    typealias Front = Qwen4ExpExpertFront

    @Test func exactOptIn() {
        let e = [
            Plan.key: "1", "DARKBLOOM_QWEN4_EXACT_SHARED_GATE": "1",
            "DARKBLOOM_PREFIX_CACHE": "0", "DARKBLOOM_PREFIX_CACHE_MEMORY": "0",
            "DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS": "5", "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH": "1",
        ]
        func valid(_ width: Int, _ flags: [String: String]) -> Bool {
            Plan.allowed(width, flags, gpu: "Apple M5 Ultra", arch: "applegpu_g17d")
        }
        for raw in ["", "01", "1 ", " 1", "true", "2", "1\n"] {
            var bad = e
            bad[Plan.key] = raw
            #expect(!valid(1, bad) && !valid(2, bad))
        }
        for w in [1, 2] {
            #expect(valid(w, e))
            #expect(!Plan.allowed(w, e, gpu: "Apple M5 Max", arch: "applegpu_g17s"))
            #expect(!Plan.allowed(w, e, gpu: "Apple M5 Ultra", arch: "unknown"))
            #expect(!Plan.allowed(w, e, gpu: "unknown", arch: "applegpu_g17d"))
            for field in e.keys {
                var edited = e
                edited[field] = nil
                // An unset EXACT_SHARED_GATE is on, like 1 (Qwen4ExpExactSharedGate).
                let kept =
                    field == Qwen4ExpExactSharedGate.flag
                    || (w == 1 && field.contains("_MTP_COHORT_"))
                #expect(valid(w, edited) == kept, "\(field)")
            }
            var gateOff = e
            gateOff[Qwen4ExpExactSharedGate.flag] = "0"
            #expect(!valid(w, gateOff))
            for conflict in ["DECODE_MOE_SB20", "MULTIROW_MOE_FRONT_BAND", "B3_EXPERT_REUSE",
                "B3_ROUTE_PAIRS", "MTP_B3_DRAFT_TILE", "MTP_B3_DRAFT_ARGMAX"] {
                var edited = e
                edited["DARKBLOOM_QWEN4_" + conflict] = "1"
                #expect(!valid(w, edited))
            }
        }
        for w in [0, 3, 4, 6] { #expect(!valid(w, e)) }
        var deep = e
        deep["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] = "2"
        #expect(!valid(2, deep))
    }

    @Test func frozenSource() throws {
        let m = try #require(Plan.sources())
        #expect(m.route.contains("const uint b = lane + 32u;"))
        #expect(!m.route.contains("static_assert(total <= 32,"))
        #expect(m.front.contains("packed & 0x3Fu"))
        #expect(m.front.contains("(packed >> (6u + uint(ti) * 3u)) & 7u"))
        #expect(!m.front.contains("packed & 0xFu"))
    }

    // Synthetic inputs only. An explicit exclusive GPU test slot is required.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"
        && ProcessInfo.processInfo.environment["DARKBLOOM_TEST_B3_GATEUP_REUSE"] == "1"))
    func metalMatchesAllFiveFoldedOutputs() throws {
        try #require(Device.defaultDevice().deviceType == .gpu)
        try #require(Qwen4ExpInexactOptIn.gpuName == "Apple M5 Ultra")
        try #require(GPU.deviceInfo().architecture == "applegpu_g17d")
        func packed(_ shape: [Int], _ bits: Int, _ group: Int, _ seed: UInt64) -> Front.Packed {
            let matrix = MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16)
            let (w, s, b) = quantized(matrix, groupSize: group, bits: bits)
            return (w, s, b!, bits, group)
        }
        let g = packed([512, 2048], 8, 128, 1)
        let u = packed([512, 2048], 8, 128, 2)
        let l = packed([1, 2048], 8, 64, 3)
        let r = packed([256, 1024, 2048], 4, 64, 4)
        do {
            for width in [1, 2] {
                let launch = try #require(Plan.prepareLaunches(width))
                let window = Plan.Window(
                    width: width, banks: [ObjectIdentifier(r.weight)], launches: launch)
                let raw = MLXRandom.normal([3, width, 2056], key: MLXRandom.key(5)).asType(.bfloat16)
                let x = raw[0..., 0..., 0 ..< 2048]
                for trial in 0 ..< 3 {
                    let logits = MLXArray(Plan.forcedLogits(rows: 3 * width, trial: trial))
                        .reshaped([3, width, 256]).asType(.bfloat16)
                    let front = Front(gate: g, up: u, gateLogit: l, routed: r, logits: logits, adjacent: true)
                    let a = try #require(front.run(.folded, x))
                    let b = try #require(window.apply(front, x))
                    let equal = try Front.matches(
                        [a.swiglu, a.gateLogit, a.routed, a.ids, a.scores],
                        [b.swiglu, b.gateLogit, b.routed, b.ids, b.scores])
                    #expect(equal)
                    #expect(window.apply(front, x.reshaped([1, width * 3, 2048])) == nil)
                    let transposed = Front(
                        gate: g, up: u, gateLogit: l, routed: r,
                        logits: logits.reshaped([width, 3, 256]), adjacent: true)
                    #expect(window.apply(transposed, x) == nil)
                    let different = MLXArray.zeros([256, 1024, 256], dtype: .uint32)
                    let other = Plan.Window(
                        width: width, banks: [ObjectIdentifier(different)], launches: launch)
                    #expect(other.apply(front, x) == nil)
                }
            }
        }
    }
}
