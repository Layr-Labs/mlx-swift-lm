// CBv2PackedPrefillMixedSampleTests.swift — opt-in mixed-sample packed prompt
// prefill.
//
// `EngineLoopV2.executeMixed` normally groups prompt rows by
// `(chunk length, samples flag)`. With
// `CBv2EngineLoopConfig.packedPrefillMixesSamples` (or
// `DARKBLOOM_CBV2_PACKED_PREFILL_MIXED_SAMPLE`) on, equal-length prompt rows
// share one rectangular `[B, chunk]` forward even when only some of them
// reach their prompt frontier and sample this step. The sampling rows are
// sliced out for the sampler; the non-sampling rows keep their trunk and KV
// writes. Default off restores the parent grouping.
//
// Everything runs on the same tiny seeded fixtures as `CBv2PackedPrefillTests`;
// no checkpoints, no GPU-specific shapes beyond the CPU/GPU MLX fixture.

import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

private func mixedPackedBitIdentical(_ a: MLXArray, _ b: MLXArray) -> Bool {
    guard a.shape == b.shape else { return false }
    if a.size == 0 { return true }
    return (a .== b).all().item(Bool.self)
}

final class CBv2PackedPrefillMixedSampleTests: XCTestCase {
    private let weightSeed: UInt64 = 0xC0FFEE

    /// Every layer's per-row KV must agree exactly with the singleton path.
    private func assertKVBitIdentical(
        _ packed: [CBv2SequenceKV?], _ singleton: [CBv2SequenceKV?],
        row: String, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertFalse(packed.isEmpty, "\(row): test premise", file: file, line: line)
        XCTAssertEqual(
            packed.count, singleton.count, "\(row): layer count", file: file, line: line)
        for (layer, pair) in zip(packed, singleton).enumerated() {
            let (packedKV, singletonKV) = pair
            guard let packedKV, let singletonKV else {
                XCTAssertNil(packedKV, "\(row) layer \(layer)", file: file, line: line)
                XCTAssertNil(singletonKV, "\(row) layer \(layer)", file: file, line: line)
                continue
            }
            XCTAssertEqual(
                packedKV.absoluteOffset, singletonKV.absoluteOffset,
                "\(row) layer \(layer): absolute offset", file: file, line: line)
            XCTAssertEqual(
                packedKV.retainedCount, singletonKV.retainedCount,
                "\(row) layer \(layer): retained KV length", file: file, line: line)
            let packedSnapshot = packedKV.snapshot()
            let singletonSnapshot = singletonKV.snapshot()
            eval(
                packedSnapshot.keys, packedSnapshot.values,
                singletonSnapshot.keys, singletonSnapshot.values)
            XCTAssertTrue(
                mixedPackedBitIdentical(packedSnapshot.keys, singletonSnapshot.keys),
                "\(row) layer \(layer): retained KEYS", file: file, line: line)
            XCTAssertTrue(
                mixedPackedBitIdentical(packedSnapshot.values, singletonSnapshot.values),
                "\(row) layer \(layer): retained VALUES", file: file, line: line)
        }
    }

    /// One packed arm and one singleton reference over the same weights.
    private func makePair(
        base: TinyTestModel, prefillChunkSize: Int, maxBatchedTokensPerStep: Int,
        maxConcurrentRequests: Int = 8
    ) -> (subject: CBv2PackedHarness, reference: CBv2PackedHarness) {
        (
            CBv2PackedHarness(
                inner: base, layerKinds: base.layerKinds, modelClaimsPacking: true,
                prefillChunkSize: prefillChunkSize,
                maxBatchedTokensPerStep: maxBatchedTokensPerStep,
                maxConcurrentRequests: maxConcurrentRequests,
                packedPrefillMixesSamples: true),
            CBv2PackedHarness(
                inner: base, layerKinds: base.layerKinds, modelClaimsPacking: false,
                prefillChunkSize: prefillChunkSize,
                maxBatchedTokensPerStep: maxBatchedTokensPerStep,
                maxConcurrentRequests: maxConcurrentRequests,
                packedPrefillMixesSamples: false)
        )
    }

    private func assertParity(
        prompts: [[Int]], steps: Int, file: StaticString = #filePath, line: UInt = #line
    ) throws -> (subject: CBv2PackedHarness, reference: CBv2PackedHarness) {
        let base = TinyTestModel.make(seed: weightSeed)
        let (subject, reference) = makePair(
            base: base, prefillChunkSize: 8, maxBatchedTokensPerStep: 64)
        for prompt in prompts {
            XCTAssertNoThrow(try subject.enqueue(prompt: prompt), file: file, line: line)
            XCTAssertNoThrow(try reference.enqueue(prompt: prompt), file: file, line: line)
        }
        try subject.run(steps: steps)
        try reference.run(steps: steps)
        XCTAssertTrue(
            !subject.model.packedPrefillShapes.isEmpty,
            "test premise: packed prompts must have run", file: file, line: line)
        XCTAssertTrue(
            reference.model.packedPrefillShapes.isEmpty,
            "test premise: the reference run must stay on the [1, chunk] path",
            file: file, line: line)
        for (index, id) in subject.order.enumerated() {
            let referenceID = reference.order[index]
            XCTAssertEqual(
                subject.generated[id] ?? [], reference.generated[referenceID] ?? [],
                "row \(index): tokens changed", file: file, line: line)
            let packedTokens = subject.generated[id] ?? []
            XCTAssertFalse(packedTokens.isEmpty, "row \(index): no token", file: file, line: line)
            let expectedOffset = prompts[index].count + max(0, packedTokens.count - 1)
            for (layer, state) in subject.kv(id).enumerated() {
                guard let state else { continue }
                XCTAssertEqual(
                    state.absoluteOffset, expectedOffset,
                    "row \(index) layer \(layer): offset", file: file, line: line)
            }
            assertKVBitIdentical(
                subject.kv(id), reference.kv(referenceID), row: "row \(index)",
                file: file, line: line)
        }
        return (subject, reference)
    }

    // MARK: - Default-off rollback and mixed cohort shape

    /// With the switch off the mixed chunk stays two solo `[1, 8]` forwards;
    /// with it on the same step is one `[2, 8]` frontier forward that samples
    /// only the row whose prompt ended.
    func testMixedSampleRowsPackWhenEnabledAndStaySoloWhenOff() throws {
        let base = TinyTestModel.make(seed: weightSeed)
        let off = CBv2PackedHarness(
            inner: base, layerKinds: base.layerKinds, modelClaimsPacking: true,
            prefillChunkSize: 8, maxBatchedTokensPerStep: 64,
            packedPrefillMixesSamples: false)
        let on = CBv2PackedHarness(
            inner: base, layerKinds: base.layerKinds, modelClaimsPacking: true,
            prefillChunkSize: 8, maxBatchedTokensPerStep: 64,
            packedPrefillMixesSamples: true)
        let prompts = [
            makePromptTokens(length: 24, seed: 7101),
            makePromptTokens(length: 40, seed: 7102),
        ]
        for prompt in prompts {
            try off.enqueue(prompt: prompt)
            try on.enqueue(prompt: prompt)
        }
        for harness in [off, on] {
            harness.model.reset()
            try harness.run(steps: 2)
            XCTAssertEqual(
                harness.model.calls,
                Array(
                    repeating: .prefill(
                        shape: [2, 8], requirement: .evaluationOnly, spliced: false), count: 2),
                "two intermediate chunks still pack")
            harness.model.reset()
        }

        // Step 3: row 0 reaches its prompt frontier (24), row 1 is mid-prefill.
        let offSampled = try off.step()
        let onSampled = try on.step()
        XCTAssertEqual(
            off.model.calls,
            [
                .prefill(shape: [1, 8], requirement: .lastPositionLogits, spliced: false),
                .prefill(shape: [1, 8], requirement: .evaluationOnly, spliced: false),
            ],
            "switch off keeps the parent solo split")
        XCTAssertEqual(
            on.model.calls,
            [.prefill(shape: [2, 8], requirement: .lastPositionLogits, spliced: false)],
            "switch on packs the mixed frontier cohort")
        XCTAssertEqual(offSampled.count, 1, "only the frontier row samples")
        XCTAssertEqual(onSampled.count, 1, "only the frontier row samples")
        XCTAssertEqual(offSampled.first?.id, off.order[0])
        XCTAssertEqual(onSampled.first?.id, on.order[0])
        XCTAssertEqual(offSampled.first?.token, onSampled.first?.token)
    }

    // MARK: - Exact parity against the singleton path

    func testMixedSamplePackingIsBitIdenticalToSingleton() throws {
        let prompts = [
            makePromptTokens(length: 24, seed: 7201),
            makePromptTokens(length: 40, seed: 7202),
        ]
        let result = try assertParity(prompts: prompts, steps: 6)
        XCTAssertTrue(
            result.subject.model.calls.contains(
                .prefill(shape: [2, 8], requirement: .lastPositionLogits, spliced: false)),
            "the mixed frontier cohort must have packed")
        XCTAssertEqual(
            result.subject.generated[result.subject.order[0]]?.count, 4,
            "row 0 sampled at step 3 and decoded three more steps")
        XCTAssertEqual(
            result.subject.generated[result.subject.order[1]]?.count, 2,
            "row 1 sampled at step 5 and decoded one more step")
    }

    /// Non-contiguous sampling rows inside a mixed packed cohort
    /// (frontier, intermediate, frontier, intermediate) sample only their own
    /// logit rows and stay token- and KV-identical to the singleton path.
    func testNonContiguousSamplingRowsInMixedPackedCohortAreParity() throws {
        let prompts = [
            makePromptTokens(length: 32, seed: 7301),
            makePromptTokens(length: 16, seed: 7302),
            makePromptTokens(length: 32, seed: 7303),
            makePromptTokens(length: 16, seed: 7304),
        ]
        let base = TinyTestModel.make(seed: weightSeed)
        let (subject, reference) = makePair(
            base: base, prefillChunkSize: 8, maxBatchedTokensPerStep: 64)
        for prompt in prompts {
            try subject.enqueue(prompt: prompt)
            try reference.enqueue(prompt: prompt)
        }
        try subject.step()
        XCTAssertEqual(
            subject.model.calls,
            [.prefill(shape: [4, 8], requirement: .evaluationOnly, spliced: false)],
            "step 1: all intermediate")
        subject.model.reset()
        let sampled = try subject.step()
        XCTAssertEqual(
            subject.model.calls,
            [.prefill(shape: [4, 8], requirement: .lastPositionLogits, spliced: false)],
            "step 2: one mixed packed forward")
        XCTAssertEqual(
            sampled.map(\.id), [subject.order[1], subject.order[3]],
            "only the non-contiguous frontier rows sample")
        try subject.run(steps: 4)
        try reference.run(steps: 6)
        XCTAssertTrue(reference.model.packedPrefillShapes.isEmpty, "reference stays solo")
        for (index, id) in subject.order.enumerated() {
            let referenceID = reference.order[index]
            XCTAssertEqual(
                subject.generated[id] ?? [], reference.generated[referenceID] ?? [],
                "row \(index): tokens changed")
            assertKVBitIdentical(
                subject.kv(id), reference.kv(referenceID), row: "row \(index)")
        }
    }

    /// The model-side packing claim still vetoes mixed-sample packing.
    func testMixedSamplePackingStillRequiresTheModelPackingClaim() throws {
        let base = TinyTestModel.make(seed: weightSeed)
        let mixed = CBv2PackedHarness(
            inner: base, layerKinds: base.layerKinds, modelClaimsPacking: false,
            prefillChunkSize: 8, maxBatchedTokensPerStep: 64,
            packedPrefillMixesSamples: true)
        let reference = CBv2PackedHarness(
            inner: base, layerKinds: base.layerKinds, modelClaimsPacking: false,
            prefillChunkSize: 8, maxBatchedTokensPerStep: 64,
            packedPrefillMixesSamples: false)
        let prompts = [
            makePromptTokens(length: 24, seed: 7401),
            makePromptTokens(length: 40, seed: 7402),
        ]
        for prompt in prompts {
            try mixed.enqueue(prompt: prompt)
            try reference.enqueue(prompt: prompt)
        }
        try mixed.run(steps: 6)
        try reference.run(steps: 6)
        XCTAssertTrue(mixed.model.packedPrefillShapes.isEmpty)
        for (index, id) in mixed.order.enumerated() {
            XCTAssertEqual(
                mixed.generated[id] ?? [], reference.generated[reference.order[index]] ?? [],
                "row \(index): tokens changed")
        }
    }
}
