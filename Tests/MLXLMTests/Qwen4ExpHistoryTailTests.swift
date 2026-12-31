import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// A prompt chunk's last layer runs over the rows the MTP drafter keeps
/// (`Qwen4ExpHistoryTail`): the logits, every cache and the kept rows are those
/// of the whole chunk, and the drafter never reads the rows above them.
final class Qwen4ExpHistoryTailTests: XCTestCase {
    private func model() -> Qwen4ExpTextModel {
        var c = Qwen4ExpTextConfiguration()
        c.hiddenSize = 64
        c.hiddenLayers = 2
        c.attentionHeads = 2
        c.kvHeads = 1
        c.headDim = 64
        c.linearNumValueHeads = 2
        c.linearNumKeyHeads = 1
        c.linearKeyHeadDim = 64
        c.linearValueHeadDim = 64
        c.vocabularySize = 64
        c.maxPositionEmbeddings = 8192
        c.fullAttentionInterval = 2
        c.layerTypes = ["linear_attention", "qwen_sparse_attention"]
        c.hcCount = 4
        c.hcLowrank = 8
        c.pleLayerIds = []
        c.pleEmbedDim = 64
        c.indexerNHeads = 2
        c.indexerKVHeads = 1
        c.indexerHeadDim = 32
        c.indexerBudget = 16
        c.indexerCompressRatio = 4
        c.numExperts = 4
        c.numExpertsPerTok = 2
        c.sharedExpertIntermediateSize = 32
        c.moeIntermediateSize = 32
        c.mropeSection = [2, 1, 1]
        c.partialRotaryFactor = 0.25
        MLXRandom.seed(8911)
        let model = Qwen4ExpTextModel(c)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(model)
        return model
    }

    private func run(_ model: Qwen4ExpTextModel, chunks: [Int], history: Int?) throws
        -> (hidden: [MLXArray], logits: MLXArray, state: [MLXArray])
    {
        model.mtpHistory = .init()
        model.mtpHistory.adopt(history)
        defer { model.mtpHistory = .init() }
        let caches = try model.cbv2LayerKinds.enumerated().map { index, kind in
            let row = CBv2FullSequenceKV(
                promptLength: 4096, maxLength: 8192, kvHeads: 1, headDim: 64)
            return try CBv2LayerCache(layerIndex: index, kind: kind, rows: [row])
        }
        let recurrent = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
        var hidden: [MLXArray] = []
        var logits = MLXArray(0)
        var staged: [MLXArray] = []
        var position = 0
        for (index, width) in chunks.enumerated() {
            let tokens = (position ..< position + width).map { Int32(1 + ($0 * 7 + 3) % 61) }
            let transaction = try recurrent.bind()
            let output = model.cbv2ForwardWithHiddenForPrefill(
                MLXArray(tokens, [1, width]), caches: caches, recurrentState: [transaction],
                positionIds: nil,
                requirement: index == chunks.count - 1 ? .lastPositionLogits : .evaluationOnly)
            staged = try transaction.evaluate()
            eval([output.logits, output.lastHidden] + staged + caches.flatMap { $0.innerState() })
            try transaction.commit()
            hidden.append(output.lastHidden)
            logits = output.logits
            position += width
        }
        return (hidden, logits, staged + caches.flatMap { $0.innerState() })
    }

    func testKeptRowsStartOnATileAndCoverTheHistory() {
        XCTAssertEqual(Qwen4ExpHistoryTail.historyRows(limit: 512, trims: true), 513)
        XCTAssertNil(Qwen4ExpHistoryTail.historyRows(limit: 512, trims: false))
        XCTAssertNil(Qwen4ExpHistoryTail.historyRows(limit: 0, trims: true))
        XCTAssertEqual(Qwen4ExpHistoryTail.rows(width: 4096, history: nil), 0)
        XCTAssertEqual(Qwen4ExpHistoryTail.rows(width: 4096, history: 4097), 0)
        XCTAssertEqual(Qwen4ExpHistoryTail.rows(width: 1024, history: 513), 0)
        XCTAssertEqual(Qwen4ExpHistoryTail.rows(width: 4096, history: 513), 576)
        XCTAssertEqual(Qwen4ExpHistoryTail.rows(width: 4097, history: 513), 513)
        for width in 1 ... 5000 {
            let keep = Qwen4ExpHistoryTail.rows(width: width, history: 513)
            guard keep > 0 else { continue }
            XCTAssertTrue((513 ... 576).contains(keep), "\(width)")
            XCTAssertEqual((width - keep) % 64, 0, "\(width)")
        }
    }

    func testSwitchReadsOffWords() {
        for word in ["0", "false", " OFF ", "no"] {
            XCTAssertFalse(
                Qwen4ExpHistoryTail.isEnabled(environment: [Qwen4ExpHistoryTail.envFlag: word]))
        }
        XCTAssertTrue(Qwen4ExpHistoryTail.isEnabled(environment: [:]))
        XCTAssertTrue(
            Qwen4ExpHistoryTail.isEnabled(environment: [Qwen4ExpHistoryTail.envFlag: "1"]))
    }

    /// Whole chunks, a last chunk shorter than the history and one longer, and
    /// one whose last row is alone in its query tile.
    func testKeptRowsLogitsAndCachesKeepTheirBits() throws {
        let model = model()
        for chunks in [[1536, 1536, 40], [1536, 1601], [1536, 2049]] {
            let full = try run(model, chunks: chunks, history: nil)
            let before = Qwen4ExpHistoryTail.snapshot()
            let tail = try run(model, chunks: chunks, history: 513)
            XCTAssertEqual(Qwen4ExpHistoryTail.snapshot() - before, 2, "\(chunks)")
            for (index, (a, b)) in zip(full.hidden, tail.hidden).enumerated() {
                XCTAssertEqual(a.shape, b.shape)
                let start = max(0, a.dim(1) - 513)
                XCTAssertEqual(
                    Qwen4ExpKernelSupport.bitPatterns(a[0..., start..., 0...]),
                    Qwen4ExpKernelSupport.bitPatterns(b[0..., start..., 0...]),
                    "\(chunks) chunk \(index)")
            }
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(full.logits),
                Qwen4ExpKernelSupport.bitPatterns(tail.logits))
            XCTAssertEqual(full.state.count, tail.state.count)
            for (index, (a, b)) in zip(full.state, tail.state).enumerated() {
                XCTAssertTrue(
                    arrayEqual(a, b, equalNAN: true).item(Bool.self), "\(chunks) state \(index)")
            }
        }
    }

    func testDraftersThatDisagreeKeepEveryRow() {
        var policy = Qwen4ExpHistoryTail.Policy()
        XCTAssertNil(policy.rows)
        policy.adopt(513)
        policy.adopt(513)
        XCTAssertEqual(policy.rows, 513)
        policy.adopt(4097)
        XCTAssertNil(policy.rows)
        var failedFirst = Qwen4ExpHistoryTail.Policy()
        failedFirst.adopt(nil)
        failedFirst.adopt(513)
        XCTAssertNil(failedFirst.rows)
    }

    /// A tail attends in the whole window's query tiles, so its last rows take
    /// the kernels their own tile's width selects.
    func testTailKeepsTheWindowsQueryTiles() {
        let keyTokens = 3000
        func random(_ shape: [Int], _ seed: UInt64) -> MLXArray {
            MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16)
        }
        let k = random([1, 2, keyTokens, 256], 1)
        let v = random([1, 2, keyTokens, 256], 2)
        let pooled = random([1, keyTokens / 4, 128], 3)
        for width in [2048, 2049, 2064, 2080] {
            let q = random([1, 16, width, 256], 4)
            let index = random([1, width, 4, 128], 5)
            func attend(_ start: Int) -> MLXArray {
                Qwen4ExpGatheredQSA.attend(
                    queries: q[0..., 0..., start..., 0...], keys: k, values: v,
                    indexQueries: index[0..., start..., 0..., 0...],
                    indexKeys: pooled, indexPositionIds: pooled,
                    queryHeads: 16, kvHeads: 2, headDim: 256, indexerHeadDim: 128,
                    compressRatio: 4, tokenBudget: 2048,
                    indexKeyNorm: { $0 }, applyIndexRope: { states, _ in states },
                    pooledIndexKeys: pooled, leadingRows: start,
                    scoreTile: true, inexactPrefill: true, selectorV2: true)
            }
            let start = width - Qwen4ExpHistoryTail.rows(width: width, history: 513)
            XCTAssertGreaterThan(start, 0)
            XCTAssertEqual(
                Qwen4ExpKernelSupport.bitPatterns(attend(0)[0..., start..., 0..., 0...]),
                Qwen4ExpKernelSupport.bitPatterns(attend(start)), "\(width)")
        }
    }

    /// Rows above the newest `limit` pairs and the frontier are poisoned: the
    /// drafts and a checkpoint at any chunk end must not change.
    func testDrafterAndCheckpointReadOnlyTheKeptRows() throws {
        let limit = 16
        let assistant = try Qwen4ExpMTPPrefixCheckpointTests().fixture(
            modelType: "qwen4_moe_text", primeTokenLimit: limit, maxPositionEmbeddings: 256)
        XCTAssertTrue(assistant.checkpointPolicy.trim)
        let kept = try XCTUnwrap(
            Qwen4ExpHistoryTail.historyRows(
                limit: assistant.primeTokenLimit, trims: assistant.checkpointPolicy.trim))
        let width = assistant.prefixCheckpointGeometry.width
        let chunks = [40, 5, 24, 1]
        func feed(poisoned: Bool) throws -> (checkpoints: [MLXArray], draft: [MLXArray]) {
            let state = assistant.makeRequestState()
            defer {
                assistant.discardRound(requestState: state)
                assistant.releaseRequestState(state)
            }
            var position = 0
            var arrays: [MLXArray] = []
            for (index, rows) in chunks.enumerated() {
                var hidden = MLXRandom.normal([1, rows, width], key: MLXRandom.key(UInt64(index)))
                    .asType(.bfloat16)
                if poisoned, rows > kept {
                    let above = broadcast(MLXArray(Float.nan), to: [1, rows - kept, width])
                        .asType(.bfloat16)
                    hidden = concatenated([above, hidden[0..., (rows - kept)..., 0...]], axis: 1)
                }
                let tokens = MLXArray(
                    (position ..< position + rows).map { Int32(1 + $0 % 61) }, [1, rows])
                assistant.observeCommittedTarget(
                    .init(tokens: tokens, hidden: hidden), requestState: state)
                position += rows
                let checkpoint = try XCTUnwrap(
                    assistant.capturePrefixCheckpoint(
                        requestState: state, targetInputCount: position))
                eval(checkpoint.evaluationTargets)
                arrays += checkpoint.evaluationTargets
            }
            let last = MLXRandom.normal([1, 1, width], key: MLXRandom.key(99)).asType(.bfloat16)
            let output = assistant.draftStep(
                tokens: MLXArray([Int32(5)], [1, 1]), hidden: last, shortlist: nil,
                requestState: state)
            eval([output.tokens, output.hidden] + assistant.evaluationTargets(for: state))
            return (arrays, [output.tokens, output.hidden])
        }
        let clean = try feed(poisoned: false)
        let poisoned = try feed(poisoned: true)
        XCTAssertEqual(clean.checkpoints.count, poisoned.checkpoints.count)
        for (a, b) in zip(clean.checkpoints + clean.draft, poisoned.checkpoints + poisoned.draft) {
            XCTAssertTrue(arrayEqual(a, b).item(Bool.self))
        }
    }
}
