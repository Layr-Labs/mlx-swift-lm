// Copyright © 2026 Eigen Labs Inc.
//
// `CBv2TokenConstraint.leavesUnmasked`: a constrained row in a state its
// constraint leaves unmasked (here, its free span) is sampled exactly as a
// row without a constraint (no mask build, logits untouched), and its first
// token out of that state is drawn in it; the masked states after it keep
// their masks.

import Foundation
import MLX
import MLXRandom
import XCTest

@testable import MLXLMCommon

/// State 0 is a free span whose own mask would refuse the last token id;
/// `open` leaves it for state 1, which admits only multiples of 7 and
/// `close`, which returns to the span.
final class CBv2FreeSpanPhaseConstraint: CBv2FreeSpanTokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .auto
    let maxTokens: Int
    let fallbackTokenID = 0
    let initialState = 0
    let allowsChainedDecode = true
    let vocab: Int
    let unmasked: Bool
    let open = 5
    let close = 9

    init(maxTokens: Int, vocab: Int, unmasked: Bool) {
        self.maxTokens = maxTokens
        self.vocab = vocab
        self.unmasked = unmasked
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard remainingTokens > 0 else { return [] }
        if state == 0 { return Array(0 ..< (vocab - 1)) }
        return (0 ..< vocab).filter { $0 % 7 == 0 || $0 == close }
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        guard (0 ..< vocab).contains(tokenID) else { return nil }
        if state == 0 { return tokenID == open ? 1 : 0 }
        if tokenID == close { return 0 }
        return tokenID % 7 == 0 ? 1 : nil
    }

    func maskCacheKey(state: Int, remainingTokens: Int) -> Int? {
        remainingTokens > 0 ? state : nil
    }

    func isFreeSpan(state: Int) -> Bool { state == 0 }

    func leavesUnmasked(state: Int) -> Bool { unmasked && state == 0 }

    func isFreeSpanContinuation(state: Int, tokenID: Int) -> Bool {
        state == 0 && tokenID != open && (0 ..< vocab).contains(tokenID)
    }
}

/// State 0 is free while more than `reserve` output tokens are left.
private final class ReservedSpanConstraint: CBv2FreeSpanTokenConstraint, @unchecked Sendable {
    let mode = CBv2TokenConstraintMode.auto
    let initialState = 0
    let maxTokens = 40
    let fallbackTokenID = 0
    let reserve: Int
    let hasKeys: Bool

    init(reserve: Int, hasKeys: Bool = true) {
        self.reserve = reserve
        self.hasKeys = hasKeys
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        remainingTokens > reserve ? [1, 2] : [2]
    }
    func maskCacheKey(state: Int, remainingTokens: Int) -> Int? {
        hasKeys && remainingTokens > 0 ? (remainingTokens > reserve ? 0 : -1) : nil
    }
    func nextState(state: Int, tokenID: Int) -> Int? { 0 }
    func isFreeSpan(state: Int) -> Bool { true }
    func isFreeSpanContinuation(state: Int, tokenID: Int) -> Bool { tokenID == 1 }
}

final class CBv2UnmaskedFreeSpanTests: XCTestCase {
    /// A step emits its accepted drafts and one more token, all of them inside the span.
    func testAStepTakesNoMoreTokensThanTheSpanHasLeft() {
        let reserve = 10
        let span = CBv2MTPFreeSpan(
            constraint: ReservedSpanConstraint(reserve: reserve), state: 0)
        for depth in 0 ... 4 {
            for left in 1 ... 8 {
                XCTAssertEqual(
                    span.acceptableDrafts(depth, remainingTokens: reserve + left),
                    min(depth, left - 1), "depth \(depth), \(left) left")
            }
            // From the limit on one mask holds to the end of the budget.
            XCTAssertEqual(span.acceptableDrafts(depth, remainingTokens: reserve), depth)
            let unkeyed = CBv2MTPFreeSpan(
                constraint: ReservedSpanConstraint(reserve: reserve, hasKeys: false), state: 0)
            XCTAssertEqual(unkeyed.acceptableDrafts(depth, remainingTokens: reserve + 1), depth)
        }
    }

    private let vocab = 64

    private func row(
        _ id: CBv2RequestID, _ constraint: (any CBv2TokenConstraint)?, outputs: [Int] = [],
        params: CBv2SamplingParams = .init(temperature: 0)
    ) -> CBv2SamplerRow {
        CBv2SamplerRow(
            id: id, params: params, promptTokens: [1, 2], outputTokens: outputs,
            tokenConstraint: constraint, maxTokens: 64)
    }

    private func bytes(_ array: MLXArray) -> Data { array.asData(access: .copy).data }

    func testAFreeSpanLeftUnmaskedPassesTheLogitsThroughAndBuildsNoMask() {
        let id = CBv2RequestID(1)
        let constraint = CBv2FreeSpanPhaseConstraint(maxTokens: 64, vocab: vocab, unmasked: true)
        let sampler = CBv2TokenConstraintSampler()
        sampler.configure([row(id, constraint)])
        let logits = MLXRandom.normal([1, vocab], key: MLXRandom.key(7))
        XCTAssertFalse(sampler.requiresMask(in: [id]))
        XCTAssertEqual(bytes(sampler.mask(logits, requestIDs: [id])), bytes(logits))
        XCTAssertEqual(sampler.maskBuildCount, 0)
        // Leaving the span: the next draw is masked.
        sampler.confirm(tokens: [constraint.open], requestIDs: [id])
        XCTAssertTrue(sampler.requiresMask(in: [id]))
        let masked = sampler.mask(logits, requestIDs: [id]).asArray(Float.self)
        XCTAssertEqual(sampler.maskBuildCount, 1)
        XCTAssertEqual(masked[1], -Float.infinity)
        // Back in the span: unmasked again.
        sampler.confirm(tokens: [constraint.close], requestIDs: [id])
        XCTAssertEqual(bytes(sampler.mask(logits, requestIDs: [id])), bytes(logits))
        XCTAssertEqual(sampler.maskBuildCount, 1)
        #if DEBUG
        XCTAssertEqual(sampler.maskBuildsByRow[id], 1)
        XCTAssertEqual(sampler.unmaskedFreeSpanDrawsByRow[id], 2)
        #endif
    }

    func testWithoutTheOptInAFreeSpanKeepsItsMask() {
        let id = CBv2RequestID(2)
        let constraint = CBv2FreeSpanPhaseConstraint(maxTokens: 64, vocab: vocab, unmasked: false)
        let sampler = CBv2TokenConstraintSampler()
        sampler.configure([row(id, constraint)])
        let logits = MLXRandom.normal([1, vocab], key: MLXRandom.key(8))
        XCTAssertTrue(sampler.requiresMask(in: [id]))
        let masked = sampler.mask(logits, requestIDs: [id]).asArray(Float.self)
        XCTAssertEqual(masked[vocab - 1], -Float.infinity)
        XCTAssertEqual(sampler.maskBuildCount, 1)
    }

    /// A mixed batch: the unmasked free row's logits are untouched beside a
    /// masked row.
    func testAMixedBatchMasksOnlyTheRowOutsideItsSpan() {
        let free = CBv2RequestID(3)
        let framed = CBv2RequestID(4)
        let constraint = CBv2FreeSpanPhaseConstraint(maxTokens: 64, vocab: vocab, unmasked: true)
        let sampler = CBv2TokenConstraintSampler()
        sampler.configure([
            row(free, constraint), row(framed, constraint, outputs: [constraint.open]),
        ])
        let logits = MLXRandom.normal([2, vocab], key: MLXRandom.key(9))
        let masked = sampler.mask(logits, requestIDs: [free, framed])
        XCTAssertEqual(bytes(masked[0 ..< 1, 0...]), bytes(logits[0 ..< 1, 0...]))
        XCTAssertEqual(masked[1 ..< 2, 0...].asArray(Float.self)[1], -Float.infinity)
        XCTAssertEqual(sampler.maskBuildCount, 1)
    }

    /// Chained decode: a successor sampled unmasked in the span is
    /// invalidated when its predecessor's confirmed token leaves the span,
    /// and kept when it stays.
    func testAChainedSuccessorIsRedrawnWhenItsPredecessorLeavesTheSpan() {
        let id = CBv2RequestID(5)
        let constraint = CBv2FreeSpanPhaseConstraint(maxTokens: 64, vocab: vocab, unmasked: true)
        let sampler = CBv2TokenConstraintSampler()
        sampler.configure([row(id, constraint)])
        let logits = MLXRandom.normal([1, vocab], key: MLXRandom.key(10))
        sampler.beginSpeculation()
        _ = sampler.mask(logits, requestIDs: [id], speculative: true)
        sampler.confirm(tokens: [3], requestIDs: [id])
        XCTAssertEqual(sampler.takeInvalidated(), [])
        sampler.beginSpeculation()
        _ = sampler.mask(logits, requestIDs: [id], speculative: true)
        sampler.confirm(tokens: [constraint.open], requestIDs: [id])
        XCTAssertEqual(sampler.takeInvalidated(), [id])
    }

    /// Sampled rows (temperature, top-k/top-p, penalties, a logit bias):
    /// before the span ends, a constrained row's draws equal an
    /// unconstrained row's on the same logits, token for token, including
    /// the token that leaves the span; after it, the frame's mask holds.
    func testDrawsInTheSpanEqualUnconstrainedDraws() throws {
        let steps = 48
        let params = [
            CBv2SamplingParams(temperature: 0),
            CBv2SamplingParams(
                temperature: 0.9, topP: 0.92, topK: 24, repetitionPenalty: 1.2,
                repetitionContextSize: 8, frequencyPenalty: 0.3, presencePenalty: 0.1,
                seed: 11, logitBias: [5: 1.5, 63: 2.0]),
        ]
        let logits = (0 ..< steps).map {
            MLXRandom.normal([1, vocab], key: MLXRandom.key(UInt64(2000 + $0))) * 3
        }
        for param in params {
            func run(constrained: Bool) -> [Int] {
                let id = CBv2RequestID(21)
                let constraint =
                    constrained
                    ? CBv2FreeSpanPhaseConstraint(maxTokens: 64, vocab: vocab, unmasked: true) : nil
                let sampler = CBv2DefaultSampler(fallbackSeed: 42)
                var out: [Int] = []
                var state = 0
                for step in 0 ..< steps {
                    let snapshot = out
                    let token = sampler.sample(
                        logits: logits[step], params: [param], requestIDs: [id], stepIndex: step,
                        pendingSampledTokens: nil,
                        rowContext: { [self] in
                            [row(id, constraint, outputs: snapshot, params: param)]
                        }
                    ).asArray(Int32.self).map(Int.init)[0]
                    sampler.confirmSampledTokens([token], requestIDs: [id])
                    out.append(token)
                    if constrained {
                        state = constraint!.nextState(state: state, tokenID: token) ?? -1
                        XCTAssertNotEqual(state, -1, "a masked draw left the frame's language")
                        if state != 0 { break }
                    }
                }
                if constrained {
                    XCTAssertEqual(sampler.constraintMaskBuildCount, 0)
                }
                return out
            }
            let constrained = run(constrained: true)
            let free = run(constrained: false)
            XCTAssertEqual(constrained, Array(free.prefix(constrained.count)), "\(param)")
        }
    }
}
