// long_context_attention_harness.swift
//
// CPU-only harness for the opt-in long-context ring/streaming/sliding core.
// Compile with the pure core file (no MLX/GPU):
//
//   swiftc Libraries/MLXLMCommon/ContinuousBatchingV2/LongContext/LongContextAttentionCore.swift \
//     scripts/long_context_attention_harness.swift -o /tmp/long_context_attention_harness
//   /tmp/long_context_attention_harness
//
// It checks ring addressing, returned-view/mask completeness, exact attention
// equivalence against a full-history streaming reference and prints a memory
// projection table. Hardware/model measurements are NOT produced here.

import Foundation

private var failures = 0

private func check(_ condition: Bool, _ message: String) {
    if !condition {
        failures += 1
        print("FAIL: \(message)")
    }
}

private func approxEqual(_ a: Double, _ b: Double, eps: Double = 1e-9) -> Bool {
    abs(a - b) <= eps
}

/// Full-history streaming attention reference in Double precision.
private func fullHistoryAttention(
    queries: [[Double]], keys: [[Double]], values: [[Double]],
    queryPositions: [Int], geometry: CBv2StreamingRingGeometry
) -> [[Double]] {
    var out: [[Double]] = []
    let d = values.first?.count ?? 0
    for (qi, q) in queries.enumerated() {
        let qp = queryPositions[qi]
        var scores: [(Int, Double)] = []
        var maxScore = -Double.infinity
        for (ki, k) in keys.enumerated() {
            let kp = ki
            guard geometry.attends(queryPosition: qp, keyPosition: kp) else { continue }
            var dot = 0.0
            for j in 0 ..< d { dot += q[j] * k[j] }
            let scale = 1.0 / Double(d).squareRoot()
            let score = dot * scale
            scores.append((ki, score))
            maxScore = max(maxScore, score)
        }
        var denom = 0.0
        var acc = Array(repeating: 0.0, count: d)
        for (ki, score) in scores {
            let w = exp(score - maxScore)
            denom += w
            for j in 0 ..< d { acc[j] += w * values[ki][j] }
        }
        out.append(acc.map { $0 / denom })
    }
    return out
}

/// Attention over the views returned by an update, using the plan key
/// positions and geometry mask. Mirrors what AttentionV1 computes on MLX.
private func viewAttention(
    queries: [[Double]], viewKeys: [[Double]], viewValues: [[Double]],
    queryPositions: [Int], keyPositions: [Int], geometry: CBv2StreamingRingGeometry
) -> [[Double]] {
    var out: [[Double]] = []
    let d = viewValues.first?.count ?? 0
    let scale = 1.0 / Double(d).squareRoot()
    for (qi, q) in queries.enumerated() {
        let qp = queryPositions[qi]
        var scores: [(Int, Double)] = []
        var maxScore = -Double.infinity
        for (ki, k) in viewKeys.enumerated() {
            guard geometry.attends(queryPosition: qp, keyPosition: keyPositions[ki]) else {
                continue
            }
            var dot = 0.0
            for j in 0 ..< d { dot += q[j] * k[j] }
            let score = dot * scale
            scores.append((ki, score))
            maxScore = max(maxScore, score)
        }
        var denom = 0.0
        var acc = Array(repeating: 0.0, count: d)
        for (ki, score) in scores {
            let w = exp(score - maxScore)
            denom += w
            for j in 0 ..< d { acc[j] += w * viewValues[ki][j] }
        }
        out.append(acc.map { $0 / denom })
    }
    return out
}

private struct DeterministicGenerator {
    var state: UInt64
    mutating func next() -> Double {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let x = Double((state >> 11) & 0xFFFF_FFFF) / Double(0xFFFF_FFFF)
        return x * 2 - 1
    }
}

private func checkGeometry(_ geometry: CBv2StreamingRingGeometry) {
    let label = "sink=\(geometry.sinkTokens) window=\(geometry.recentWindow)"
    // Slot mapping and retained-set simulation over many chunk patterns.
    let chunkPatterns = [
        [1, 1, 1, 1, 1, 1, 1, 1], [1, 2, 3, 1, 4, 1], [5, 1, 1, 7], [geometry.capacity, 1, 1],
        [1, geometry.capacity + 3],
    ]
    var allPositions: [Int] = []
    for pattern in chunkPatterns {
        for _ in 0 ..< 3 { allPositions.append(contentsOf: pattern) }
    }
    var offset = 0
    // Independent simulation: physical slot contents after each update.
    var physical = [Int: Int]()
    var oldestValidRecent = geometry.sinkTokens
    var logicalKeys: [Int: [Double]] = [:]
    var logicalValues: [Int: [Double]] = [:]
    var checked = 0
    for n in allPositions {
        let plan = geometry.updatePlan(
            chunkStart: offset, count: n, oldestValidRecent: oldestValidRecent)
        check(plan.chunkStart == offset && plan.chunkEnd == offset + n, "\(label) plan bounds")
        check(plan.keyPositions == plan.keyPositions.sorted(), "\(label) key positions sorted")
        check(
            Set(plan.keyPositions).count == plan.keyPositions.count,
            "\(label) duplicate key positions")

        // Expected pre-write history: stored sink positions + valid recent
        // positions that can affect any query in the chunk.
        var expectedHistory: [Int] = Array(0 ..< min(geometry.sinkTokens, offset))
        if offset > geometry.sinkTokens {
            let lower = max(
                geometry.sinkTokens, oldestValidRecent, offset - (geometry.recentWindow - 1))
            if lower < offset { expectedHistory.append(contentsOf: lower ..< offset) }
        }
        let expectedKeys = expectedHistory + Array(offset ..< (offset + n))
        check(
            plan.keyPositions == expectedKeys,
            "\(label) keyPositions mismatch at offset \(offset) n \(n)")

        // Every logically attendable history key must be present in the view.
        let viewSet = Set(plan.keyPositions)
        for q in offset ..< (offset + n) {
            for p in 0 ..< q {
                if geometry.attends(queryPosition: q, keyPosition: p) {
                    check(viewSet.contains(p), "\(label) missing visible key \(p) for query \(q)")
                }
            }
        }

        // Build logical K/V for the chunk.
        var gen = DeterministicGenerator(
            state: UInt64(offset + n + geometry.sinkTokens * 31 + geometry.recentWindow * 17))
        for p in offset ..< (offset + n) {
            logicalKeys[p] = (0 ..< 3).map { _ in gen.next() }
            logicalValues[p] = (0 ..< 3).map { _ in gen.next() }
        }
        // Exact attention equivalence: ring view attention == full history.
        let queries = (offset ..< (offset + n)).map { logicalValues[$0]! }
        let queryPositions = Array(offset ..< (offset + n))
        let viewK = plan.keyPositions.map { logicalKeys[$0]! }
        let viewV = plan.keyPositions.map { logicalValues[$0]! }
        let fullK = Array(0 ..< (offset + n)).map { logicalKeys[$0]! }
        let fullV = Array(0 ..< (offset + n)).map { logicalValues[$0]! }
        // Queries use a distinct pattern from keys so outputs are non-trivial.
        var qgen = DeterministicGenerator(state: 0xABCDEF ^ UInt64(offset * 13 + n))
        let qVectors = queryPositions.map { _ in (0 ..< 3).map { _ in qgen.next() } }
        _ = queries
        let ringOut = viewAttention(
            queries: qVectors, viewKeys: viewK, viewValues: viewV,
            queryPositions: queryPositions, keyPositions: plan.keyPositions, geometry: geometry)
        let fullOut = fullHistoryAttention(
            queries: qVectors, keys: fullK, values: fullV,
            queryPositions: queryPositions, geometry: geometry)
        for i in ringOut.indices {
            for j in 0 ..< 3 {
                check(
                    approxEqual(ringOut[i][j], fullOut[i][j]),
                    "\(label) attention mismatch offset \(offset) n \(n)")
            }
        }

        // Simulate physical writes and compare with core slot mapping.
        if plan.sinkWriteCount > 0 {
            for i in 0 ..< plan.sinkWriteCount {
                let p = plan.chunkStart + i
                physical[geometry.slot(forPosition: p)] = p
            }
            check(
                plan.sinkWriteCount == max(0, min(offset + n, geometry.sinkTokens) - offset),
                "\(label) sink write count")
        }
        if plan.recentWriteCount > 0 {
            let first = plan.recentWriteFirstPosition
            for i in 0 ..< plan.recentWriteCount {
                let p = first + i
                physical[geometry.slot(forPosition: p)] = p
            }
        }
        offset += n
        oldestValidRecent = plan.oldestValidRecentAfter
        // Compare retained positions vs physical slot ownership.
        let retained = geometry.retainedPositions(
            absoluteOffset: offset, oldestValidRecent: oldestValidRecent)
        check(retained == retained.sorted(), "\(label) retained temporal order")
        for p in retained {
            check(
                physical[geometry.slot(forPosition: p)] == p,
                "\(label) retained token \(p) not in mapped slot")
        }
        check(
            retained.count
                == geometry.retainedCount(
                    absoluteOffset: offset, oldestValidRecent: oldestValidRecent),
            "\(label) retained count")
        check(retained.count <= geometry.capacity, "\(label) retained exceeds capacity")
        if geometry.sinkTokens > 0 {
            for p in 0 ..< min(geometry.sinkTokens, offset) {
                check(physical[p] == p, "\(label) sink \(p) overwritten")
            }
        }
        checked += 1
    }
    check(checked > 5, "\(label) exercised updates")
}

private func checkPolicy() {
    let envOff: [String: String] = [:]
    check(
        CBv2LongContextAttentionArchitecture.resolve(
            modelType: "gpt_oss", chipFamily: "applegpu_g15d", environment: envOff) == nil,
        "default-off")
    let envBad: [String: String] = [CBv2LongContextAttentionArchitecture.environmentKey: "0"]
    check(
        CBv2LongContextAttentionArchitecture.resolve(
            modelType: "gpt_oss", chipFamily: "applegpu_g15d", environment: envBad) == nil,
        "explicit off")
    let envOn: [String: String] = [CBv2LongContextAttentionArchitecture.environmentKey: "1"]
    check(
        CBv2LongContextAttentionArchitecture.resolve(
            modelType: "qwen4_moe", chipFamily: "applegpu_g15d", environment: envOn) == nil,
        "model scope gate")
    check(
        CBv2LongContextAttentionArchitecture.resolve(
            modelType: "gpt_oss", chipFamily: "applegpu_g99x", environment: envOn) == nil,
        "chip scope gate")
    check(
        CBv2LongContextAttentionArchitecture.resolve(
            modelType: "gpt_oss", chipFamily: "unknown", environment: envOn) == nil, "unknown chip")
    let plan = CBv2LongContextAttentionArchitecture.resolve(
        modelType: "gpt_oss", chipFamily: "applegpu_g15d", environment: envOn)
    check(plan != nil, "qualified resolve")
    check(plan?.geometry.sinkTokens == 4 && plan?.geometry.recentWindow == 1024, "default geometry")
    let small = CBv2LongContextAttentionPlan(
        modelType: "gpt_oss", chipFamily: "applegpu_g15d",
        geometry: CBv2StreamingRingGeometry(sinkTokens: 2, recentWindow: 8))
    check(small.cacheIdentity != plan?.cacheIdentity, "cache identity includes geometry")
    check(
        CBv2LongContextAttentionArchitecture.chipFamilyCode(for: "applegpu_g17d") == 17,
        "chip parse g17d")
    check(
        CBv2LongContextAttentionArchitecture.chipFamilyCode(for: "applegpu_g16s") == 16,
        "chip parse g16s")

    let gptossLayers: [CBv2LongContextLayerDescriptor] = [
        .init(attention: .slidingWindow(128)),
        .init(attention: .full),
        .init(attention: .slidingWindow(128)),
        .init(attention: .full),
    ]
    check(
        CBv2LongContextEligibility.streamingLayerIndices(layerKinds: gptossLayers) == [1, 3],
        "gpt-oss layout eligibility")
    check(
        CBv2LongContextEligibility.streamingLayerIndices(layerKinds: [
            .init(attention: .slidingWindow(128))
        ]) == nil, "all sliding falls back")
    check(
        CBv2LongContextEligibility.streamingLayerIndices(layerKinds: [
            .init(attention: .full, sharesKVWithLayer: true)
        ]) == nil, "KV sharing falls back")
    check(
        CBv2LongContextEligibility.streamingLayerIndices(layerKinds: [
            .init(attention: .full, isBidirectional: true)
        ]) == nil, "bidirectional falls back")
    check(
        CBv2LongContextEligibility.streamingLayerIndices(layerKinds: [
            .init(attention: .full, hasExtraStorage: true)
        ]) == nil, "extra storage falls back")
    check(
        CBv2LongContextEligibility.streamingLayerIndices(layerKinds: [
            .init(attention: .full, hasQwen4Indexer: true)
        ]) == nil, "QSA falls back")
    check(
        CBv2LongContextEligibility.streamingLayerIndices(layerKinds: []) == nil, "empty falls back")
}

private func checkSlidingWindowEquivalence() {
    let geometry = CBv2StreamingRingGeometry(sinkTokens: 0, recentWindow: 4)
    var offset = 0
    var oldest = 0
    var keys: [[Double]] = []
    var values: [[Double]] = []
    var gen = DeterministicGenerator(state: 77)
    for _ in 0 ..< 12 {
        keys.append((0 ..< 3).map { _ in gen.next() })
        values.append((0 ..< 3).map { _ in gen.next() })
    }
    for step in 0 ..< 15 {
        let n = (step % 4) + 1
        let plan = geometry.updatePlan(chunkStart: offset, count: n, oldestValidRecent: oldest)
        let qPositions = Array(offset ..< (offset + n))
        let viewSet = Set(plan.keyPositions)
        for q in qPositions {
            for p in 0 ..< q {
                if p > q - geometry.recentWindow {
                    check(viewSet.contains(p), "sliding window visible key missing from view")
                }
                check(
                    geometry.attends(queryPosition: q, keyPosition: p)
                        == (p > q - geometry.recentWindow), "sliding mask matches window")
            }
            for p in viewSet where p < q {
                check(
                    geometry.attends(queryPosition: q, keyPosition: p)
                        == (p > q - geometry.recentWindow), "sliding view key mask")
            }
        }
        offset += n
        oldest = plan.oldestValidRecentAfter
    }
}

private func printProjectionTable() {
    // Illustrative projection only (not a hardware measurement). Uses a
    // GPT-OSS-20B-shaped full-layer budget: 12 full layers, 8 KV heads,
    // 64 head dim, fp16 K and V -> 2048 bytes/token/layer = 24,576 bytes/token.
    let fullLayers = 12
    let kvHeads = 8
    let headDim = 64
    let elementBytes = 2
    let bytesPerTokenPerFullLayer = kvHeads * headDim * elementBytes * 2
    let bytesPerToken = bytesPerTokenPerFullLayer * fullLayers
    let geometry = CBv2LongContextAttentionArchitecture.defaultGeometry
    let streamingTokens = geometry.capacity
    print("")
    print(
        "Memory projection (illustrative GPT-OSS-20B-like full-layer geometry; NOT a hardware measurement)"
    )
    print(
        "full_layers=\(fullLayers) kv_heads=\(kvHeads) head_dim=\(headDim) element_bytes=\(elementBytes)"
    )
    print("bytes_per_token_full_layers=\(bytesPerToken) streaming_ring_tokens=\(streamingTokens)")
    print(
        "context_tokens | full_kv_bytes | streaming_ring_bytes | bytes_saved | decode_keys_full | decode_keys_streaming"
    )
    for context in [4096, 32768, 131072, 300000, 524288] {
        let full = context * bytesPerToken
        let stream = streamingTokens * bytesPerToken
        print(
            "\(context) | \(full) | \(stream) | \(full - stream) | \(context) | \(streamingTokens)")
    }
}

@main
struct LongContextAttentionHarness {
    static func main() {
        for geometry in [
            CBv2StreamingRingGeometry(sinkTokens: 4, recentWindow: 8),
            CBv2StreamingRingGeometry(sinkTokens: 2, recentWindow: 1),
            CBv2StreamingRingGeometry(sinkTokens: 0, recentWindow: 5),
            CBv2StreamingRingGeometry(sinkTokens: 4, recentWindow: 1),
        ] {
            checkGeometry(geometry)
        }
        checkPolicy()
        checkSlidingWindowEquivalence()
        printProjectionTable()
        if failures == 0 {
            print("")
            print("PASS: long-context attention core harness (0 failures)")
        } else {
            print("FAILED: \(failures) failures")
            exit(1)
        }
    }
}
