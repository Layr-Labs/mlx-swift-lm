// Copyright © 2026 Eigen Labs.

import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Three-row early assistant selection")
struct Qwen4ExpThreeRowPrefoldTests {
    @Test func requiresExactThreeByTwo() {
        func permits(
            _ rows: Int = 3, _ depth: Int = 1, exact: Bool = true, serial: Bool = false,
            prefill: Bool = false, perRow: Bool = true, copied: Bool = false,
            constrained: Bool = false
        ) -> Bool {
            CBv2ThreeRowPrefold.permits(
                rows: rows, depth: depth, exact: exact, serial: serial, prefill: prefill,
                perRow: perRow, copied: copied, constrained: constrained)
        }
        #expect(permits())
        #expect(!permits(1))
        #expect(!permits(4))
        #expect(!permits(3, 2))
        #expect(!permits(exact: false))
        #expect(!permits(serial: true))
        #expect(!permits(prefill: true))
        #expect(!permits(perRow: false))
        #expect(!permits(copied: true))
        #expect(!permits(constrained: true))
        #expect(!CBv2ThreeRowPrefold.active)
    }

    @Test func allAcceptanceMasks() throws {
        let target = MLXArray([Int32(0), 4, 17, 33, 21, 11], [3, 2])
        for pattern in 0 ..< 8 {
            var drafts = [Int32]()
            var expected = [Int32]()
            for row in 0 ..< 3 {
                let same = (pattern & (1 << row)) != 0
                drafts.append(same ? [Int32(0), 17, 21][row] : 52)
                expected.append(same ? 1 : 0)
            }
            let d = MLXArray(drafts, [3, 1])
            let selected = try #require(
                Qwen4ExpInlineMTPAssistant.threeRowPositions(drafts: d, safe: target))
            let parent = Qwen4ExpInlineMTPAssistant.acceptedDrafts(
                draftTokens: d, targetTokens: target)
            #expect(selected.shape == [3])
            #expect(selected.dtype == .int32)
            #expect(selected.asArray(Int32.self) == expected)
            #expect(parent.asArray(Int32.self) == expected)
        }
        let bad = MLXArray.zeros([3, 2], dtype: .int32)
        #expect(Qwen4ExpInlineMTPAssistant.threeRowPositions(drafts: bad, safe: target) == nil)
        let d = MLXArray.zeros([3, 1], dtype: .int32)
        let unsafe = MLXArray([Int32(-1), 0, 7, -1, 2, 3], [3, 2])
        let safe = maximum(unsafe, MLXArray(Int32(0)))
        let picked = try #require(Qwen4ExpInlineMTPAssistant.threeRowPositions(drafts: d, safe: safe))
        #expect(picked.asArray(Int32.self) == [1, 0, 0])
        #expect(unsafe.asArray(Int32.self) == [-1, 0, 7, -1, 2, 3])
    }
}
