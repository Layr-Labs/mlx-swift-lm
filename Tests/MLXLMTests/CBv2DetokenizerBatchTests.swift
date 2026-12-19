import Foundation
import XCTest

@testable import MLXLMCommon

private final class DecodeCounter: @unchecked Sendable {
    var calls = 0
}

private struct CountingByteTokenizer: Tokenizer {
    let table: [Int: [UInt8]]
    let counter: DecodeCounter

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        counter.calls += 1
        var bytes = [UInt8]()
        for id in tokenIds { bytes.append(contentsOf: table[id] ?? []) }
        return String(decoding: bytes, as: UTF8.self)
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { throw TokenizerError.missingChatTemplate }
}

private struct CountingPieceTokenizer: Tokenizer {
    let pieces: [Int: String]
    let counter: DecodeCounter

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        counter.calls += 1
        return tokenIds.map { pieces[$0] ?? "" }.joined()
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { throw TokenizerError.missingChatTemplate }
}

/// Non-append-only SentencePiece-like collapse: two or more spaces before a
/// comma become one space (idempotent).
private struct CollapsingBatchTokenizer: Tokenizer {
    let pieces: [Int: String]

    static func collapse(_ text: String) -> String {
        text.replacingOccurrences(of: " {2,},", with: " ,", options: .regularExpression)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        Self.collapse(tokenIds.compactMap { pieces[$0] }.joined())
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { throw TokenizerError.missingChatTemplate }
}

private struct BatchSplitMix64: RandomNumberGenerator {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

final class CBv2DetokenizerBatchTests: XCTestCase {

    private func makeBridge(
        _ tokenizer: any Tokenizer, batchPush: Bool, maxSegmentTokens: Int = 256,
        stopStrings: [String] = []
    ) -> CBv2TextDetokenizer {
        CBv2TextDetokenizer(
            detokenizer: DetokenizerV2(
                tokenizer: tokenizer, maxSegmentTokens: maxSegmentTokens),
            holdback: StopHoldback(stopStrings: stopStrings),
            batchPush: batchPush)
    }

    func testBatchPushDecodesMultiTokenSegmentOnce() {
        let counter = DecodeCounter()
        let tokenizer = CountingPieceTokenizer(
            pieces: [0: "Hel", 1: "lo", 2: "!", 3: " ", 4: "wor", 5: "ld"], counter: counter)
        let sequential = makeBridge(tokenizer, batchPush: false)
        let batched = makeBridge(tokenizer, batchPush: true)

        counter.calls = 0
        let seqFirst = sequential.push([0, 1, 2])
        let seqFirstCalls = counter.calls
        counter.calls = 0
        let batchFirst = batched.push([0, 1, 2])
        let batchFirstCalls = counter.calls
        XCTAssertEqual(seqFirst, "Hello!")
        XCTAssertEqual(batchFirst, seqFirst)
        XCTAssertEqual(seqFirstCalls, 3, "default path decodes the segment once per token")
        XCTAssertEqual(batchFirstCalls, 1, "batch path decodes a multi-token push once")

        counter.calls = 0
        let seqSecond = sequential.push([3, 4, 5])
        let seqCalls = counter.calls
        counter.calls = 0
        let batchSecond = batched.push([3, 4, 5])
        let batchCalls = counter.calls
        XCTAssertEqual(seqSecond, " world")
        XCTAssertEqual(batchSecond, seqSecond)
        XCTAssertEqual(seqCalls, 3)
        XCTAssertEqual(batchCalls, 1, "batch path decodes a multi-token push once")
        XCTAssertEqual(sequential.flush(), batched.flush())
    }

    func testFactoryCarriesBatchPushFlag() {
        let counter = DecodeCounter()
        let tokenizer = CountingPieceTokenizer(
            pieces: [0: "a", 1: "b", 2: "c"], counter: counter)
        let plain = CBv2TextDetokenizerFactory(tokenizer: tokenizer).makeDetokenizer(
            stopStrings: [])
        XCTAssertEqual(plain.push([0, 1, 2]), "abc")
        XCTAssertEqual(counter.calls, 3)

        counter.calls = 0
        let batched = CBv2TextDetokenizerFactory(tokenizer: tokenizer, batchPush: true)
            .makeDetokenizer(stopStrings: [])
        XCTAssertEqual(batched.push([0, 1, 2]), "abc")
        XCTAssertEqual(counter.calls, 1)
    }

    func testBatchPushSingleAndEmptyTokensKeepExistingPath() {
        let counter = DecodeCounter()
        let tokenizer = CountingPieceTokenizer(pieces: [0: "a", 1: "b"], counter: counter)
        let batched = makeBridge(tokenizer, batchPush: true)
        XCTAssertEqual(batched.push([]), "")
        XCTAssertEqual(counter.calls, 0)
        XCTAssertEqual(batched.push([0]), "a")
        XCTAssertEqual(counter.calls, 1)
        XCTAssertEqual(batched.push([1]), "b")
        XCTAssertEqual(counter.calls, 2)
        XCTAssertEqual(batched.flush(), "")
    }

    func testBatchPushHoldsBackSplitUTF8AcrossBatchBoundaries() {
        let table: [Int: [UInt8]] = [
            0: Array("Hi".utf8), 1: [0xF0, 0x9F], 2: [0xA6, 0x84], 3: Array("!".utf8),
        ]
        let seqCounter = DecodeCounter()
        let batchCounter = DecodeCounter()
        let sequential = makeBridge(
            CountingByteTokenizer(table: table, counter: seqCounter), batchPush: false)
        let batched = makeBridge(
            CountingByteTokenizer(table: table, counter: batchCounter), batchPush: true)

        var seqText = ""
        var batchText = ""
        for chunk in [[0, 1], [2, 3]] {
            for token in chunk { seqText += sequential.push([token]) }
            batchText += batched.push(chunk)
            XCTAssertFalse(batchText.contains("\u{fffd}"))
        }
        XCTAssertEqual(batchText, "Hi🦄!")
        XCTAssertEqual(seqText, batchText)
        XCTAssertEqual(seqCounter.calls, 4)
        XCTAssertEqual(batchCounter.calls, 2)
        XCTAssertEqual(sequential.flush(), "")
        XCTAssertEqual(batched.flush(), "")
    }

    func testBatchPushNewlineAndSegmentCapStayByteExact() {
        let table: [Int: [UInt8]] = [
            0: Array("ab".utf8), 1: Array("\n".utf8), 2: [0xE4], 3: [0xB8, 0xAD],
            4: Array(" ".utf8), 5: Array("end".utf8),
        ]
        let streams: [[Int]] = [
            [0, 1, 4, 0, 1, 0],
            [2, 3, 1, 0, 1, 2, 3, 4, 5],
            [0, 0, 1, 4, 4, 1, 5],
        ]
        for maxSegment in [2, 4, 256] {
            for tokens in streams {
                let seqCounter = DecodeCounter()
                let batchCounter = DecodeCounter()
                let sequential = makeBridge(
                    CountingByteTokenizer(table: table, counter: seqCounter),
                    batchPush: false, maxSegmentTokens: maxSegment)
                let batched = makeBridge(
                    CountingByteTokenizer(table: table, counter: batchCounter),
                    batchPush: true, maxSegmentTokens: maxSegment)
                var seqText = ""
                var batchText = ""
                var index = 0
                var width = 2
                while index < tokens.count {
                    let end = min(index + width, tokens.count)
                    for token in tokens[index ..< end] {
                        seqText += sequential.push([token])
                    }
                    batchText += batched.push(Array(tokens[index ..< end]))
                    index = end
                    width = width == 2 ? 3 : 2
                }
                seqText += sequential.flush()
                batchText += batched.flush()
                let full = CountingByteTokenizer(table: table, counter: DecodeCounter())
                    .decode(tokenIds: tokens, skipSpecialTokens: false)
                XCTAssertEqual(
                    Array(batchText.utf8), Array(full.utf8),
                    "maxSegment \(maxSegment), tokens \(tokens)")
                XCTAssertEqual(
                    Array(seqText.utf8), Array(batchText.utf8),
                    "maxSegment \(maxSegment), tokens \(tokens)")
            }
        }
    }

    func testBatchPushCollapsingDecodeLosesNothing() {
        let pieces: [Int: String] = [0: "\n", 1: "  ", 2: ",", 3: "a", 4: "中", 5: "\""]
        let tokenizer = CollapsingBatchTokenizer(pieces: pieces)
        var rng = BatchSplitMix64(seed: 0xB47C_4001)
        for iteration in 0 ..< 200 {
            let length = Int.random(in: 1 ... 30, using: &rng)
            let tokens = (0 ..< length).map { _ in Int.random(in: 0 ... 5, using: &rng) }
            let maxSegment = [4, 8, 256].randomElement(using: &rng)!
            let bridge = makeBridge(
                tokenizer, batchPush: true, maxSegmentTokens: maxSegment)
            var joined = ""
            var index = 0
            while index < tokens.count {
                let width = Int.random(in: 1 ... 4, using: &rng)
                let end = min(index + width, tokens.count)
                joined += bridge.push(Array(tokens[index ..< end]))
                index = end
            }
            joined += bridge.flush()
            let full = tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
            XCTAssertEqual(
                CollapsingBatchTokenizer.collapse(joined), full,
                "iteration \(iteration), tokens \(tokens), maxSegment \(maxSegment)")
            if CollapsingBatchTokenizer.collapse(joined) != full { break }
        }
    }

    func testBatchPushStopStringsStillCutBeforeMatch() {
        let table: [Int: [UInt8]] = [
            0: Array("result: ".utf8), 1: Array("42 ST".utf8), 2: Array("OP tail".utf8),
        ]
        let batched = makeBridge(
            CountingByteTokenizer(table: table, counter: DecodeCounter()),
            batchPush: true, stopStrings: ["STOP"])
        let text = batched.push([0, 1, 2])
        XCTAssertTrue(batched.matchedStopString)
        XCTAssertEqual(text, "result: 42 ")
        XCTAssertEqual(batched.flush(), "")

        let sequential = makeBridge(
            CountingByteTokenizer(table: table, counter: DecodeCounter()),
            batchPush: false, stopStrings: ["STOP"])
        var seqText = ""
        for token in [0, 1, 2] where !sequential.matchedStopString {
            seqText += sequential.push([token])
        }
        XCTAssertTrue(sequential.matchedStopString)
        XCTAssertEqual(seqText, text)
        XCTAssertEqual(sequential.flush(), batched.flush())
    }
}
