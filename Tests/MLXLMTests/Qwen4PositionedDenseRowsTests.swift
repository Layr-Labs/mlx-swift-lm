// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

// The test hooks these tests drive exist only in DEBUG builds.
#if DEBUG

/// Negative controls for the unit run's red passes (test target only): the
/// test process's `QWEN4_PDR_TEST_CONTROL` word, `rotation` or `address`,
/// turns on one internal test hook around each engine run below; unset (every
/// green pass) turns on nothing. No shipped code reads this word, and these
/// two calls are the hooks' only setters.
enum Qwen4PositionedDenseRowsControl {
    static let word = ProcessInfo.processInfo.environment["QWEN4_PDR_TEST_CONTROL"] ?? ""

    static func install() {
        Qwen4ExpMultirow.rotationControlForTesting = word == "rotation"
        PagedLayerCache.addressControlForTesting = word == "address"
    }

    static func uninstall() {
        Qwen4ExpMultirow.rotationControlForTesting = false
        PagedLayerCache.addressControlForTesting = false
    }
}

/// `DARKBLOOM_QWEN4_POSITIONED_DENSE_ROWS` (`Qwen4ExpMultirow.positionedDenseRows`):
/// exact multirow decode rows whose request carries positions take the
/// dense rows in the canonical text form, each keeping its own rotary and
/// index positions. One serialized parent: every test below shares process
/// globals (the profiler, the switch and the test hooks).
@Suite("Qwen4 positioned dense rows", .serialized)
struct Qwen4PositionedDenseRowsTests {

/// The switch, its predicate, the test hooks at rest and the step profiler counts.
@Suite("switch")
struct Qwen4PositionedDenseRowsSwitchTests {

    /// Every observer, override and control hook is off until a test sets
    /// it: nil / false at rest, in a process whose control word is unset.
    @Test func theTestHooksAreOffUntilATestSetsThem() {
        #expect(Qwen4ExpMultirow.positionedDenseRowsForTesting == nil)
        #expect(Qwen4ExpMultirow.denseRowsForTesting == nil)
        #expect(Qwen4ExpMultirow.denseRowsObserverForTesting == nil)
        #expect(Qwen4ExpIndexRowBatch.slotsObserverForTesting == nil)
        #expect(Qwen4ExpGatheredQSA.selectedBlocksObserverForTesting == nil)
        #expect(PagedLayerCache.sharedRowsReadObserverForTesting == nil)
        #expect(!Qwen4ExpMultirow.rotationControlForTesting)
        #expect(!PagedLayerCache.addressControlForTesting)
    }

    @Test func theSwitchIsOffUnlessAnOnWord() {
        let key = Qwen4ExpMultirow.positionedDenseRowsKey
        for value in [nil, "", "0", "off", "false", "no", "2", "maybe"] as [String?] {
            let environment = value.map { [key: $0] } ?? [:]
            #expect(
                !Qwen4ExpMultirow.positionedDenseRowsEnabled(environment: environment),
                "\(String(describing: value))")
        }
        for value in ["1", "on", " TRUE ", "yes"] {
            #expect(
                Qwen4ExpMultirow.positionedDenseRowsEnabled(environment: [key: value]),
                "\(value)")
        }
    }

    /// Only a decode row's `[1, 1]` text-form slice joins, and only with the
    /// switch on: broadcast planes and verify windows keep the per-row path.
    @Test func onlyATextFormDecodeSliceJoins() {
        defer { Qwen4ExpMultirow.positionedDenseRowsForTesting = nil }
        let text = MLXArray([Int32(41)]).reshaped([1, 1])
        let planes = MLXArray([Int32(41), 41, 41]).reshaped([3, 1, 1])
        let window = MLXArray([Int32(41), 42]).reshaped([1, 2])
        Qwen4ExpMultirow.positionedDenseRowsForTesting = false
        #expect(!Qwen4ExpMultirow.densePositionedRow(text, length: 1))
        Qwen4ExpMultirow.positionedDenseRowsForTesting = true
        #expect(Qwen4ExpMultirow.densePositionedRow(text, length: 1))
        #expect(!Qwen4ExpMultirow.densePositionedRow(planes, length: 1))
        #expect(!Qwen4ExpMultirow.densePositionedRow(window, length: 2))
    }

    /// Counts and host time under fixed names only while the profiler is on;
    /// nothing is recorded with it off.
    @Test func thePathProfileRecordsOnlyUnderTheProfiler() {
        let wasEnabled = CBv2StepProfiler.enabled
        defer {
            CBv2StepProfiler.enabled = wasEnabled
            CBv2StepProfiler.reset()
        }
        let profile = Qwen4ExpQSAPathProfile(
            positioned: true, positionedRefused: true, overBudget: true)
        CBv2StepProfiler.reset()
        CBv2StepProfiler.enabled = false
        profile.record(.perRow, seconds: 0.001)
        #expect(CBv2StepProfiler.snapshot().isEmpty)
        CBv2StepProfiler.enabled = true
        profile.record(.perRow, seconds: 0.001)
        Qwen4ExpQSAPathProfile(positioned: true).record(.dense, seconds: 0.001)
        let counts = CBv2StepProfiler.snapshot().mapValues(\.count)
        #expect(counts["v2.qwen4.qsa.per_row"] == 1)
        #expect(counts["v2.qwen4.qsa.declined.positioned"] == 1)
        #expect(counts["v2.qwen4.qsa.declined.budget"] == 1)
        #expect(counts["v2.qwen4.qsa.dense"] == 1)
        #expect(counts["v2.qwen4.qsa.dense.positioned"] == 1)
        #expect(Set(counts.keys).allSatisfy { $0.hasPrefix("v2.qwen4.qsa.") })
    }
}

/// The engine: a miniature exact multirow `qwen4_moe` target on a paged
/// backend, greedy with logprobs, decode text positions on. Rows with
/// positions (an earlier image's history, a negative delta; a text-ramp span
/// with a small and a planted large positive delta) beside text rows.
/// Native multirow kernels, as `Qwen4MultirowEngineTests`: exclusive GPU runs.
@Suite(
    "engine",
    .enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"))
struct Qwen4PositionedDenseRowsEngineTests {
    typealias Run = Qwen4DecodeTextPositionsTests.Run

    /// A budget of 64 keeps every row below it (dense steps only); 16 makes
    /// the rows cross it mid-answer, so later steps select from the history
    /// the dense steps wrote.
    static func model(budget: Int) -> Qwen4ExpTextModel {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = "qwen4_moe_text"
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
        c.maxPositionEmbeddings = 4096
        c.fullAttentionInterval = 2
        c.layerTypes = ["linear_attention", "qwen_sparse_attention"]
        c.hcCount = 2
        c.hcLowrank = 8
        c.pleLayerIds = []
        c.pleEmbedDim = 64
        c.indexerNHeads = 2
        c.indexerKVHeads = 1
        c.indexerHeadDim = 32
        c.indexerBudget = budget
        c.indexerCompressRatio = 4
        c.numExperts = 4
        c.numExpertsPerTok = 2
        c.sharedExpertIntermediateSize = 32
        c.moeIntermediateSize = 32
        c.mropeSection = [2, 1, 1]
        c.partialRotaryFactor = 0.25
        MLXRandom.seed(8329)
        let model = Qwen4ExpTextModel(c)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        eval(model)
        return model
    }

    static func engine(target: Qwen4ExpTextModel, rows: Int) throws -> EngineV2 {
        let adapter = CBv2SteppableLanguageModelAdapter(target)
        let kinds = target.cbv2LayerKinds
        let observed = try CBv2NativeKVTypeProbe.run(
            model: adapter, layerKinds: kinds,
            caches: target.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) })
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 256 << 20, maxPrefillChunk: chunk, nominalMaxSequenceLength: 512,
                segmentSizeBytes: 64 << 10, layerDTypes: observed.layerDTypes))
        let engine = EngineV2(
            model: adapter, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2DefaultSampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: rows, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 8, enablePrefixCache: false),
            admissionConfig: .init(watermarkFraction: 0))
        engine.loopForTesting.qwen4DecodeTextPositionsActive = true
        return engine
    }

    /// One row: its prompt and, for a positioned row, its span and state.
    struct Row {
        var id: UInt64
        var tokens: [Int]
        var span: Range<Int>?
        var state: CBv2PositionState?
        var maxTokens = 12
    }

    static func request(_ row: Row, target: Qwen4ExpTextModel) -> CBv2Request {
        let sampling = CBv2SamplingParams(temperature: 0, topLogprobs: 4)
        guard let span = row.span, let state = row.state else {
            return CBv2Request(
                id: .init(row.id), promptTokens: row.tokens, sampling: sampling,
                maxTokens: row.maxTokens, prefixCacheEnabled: false)
        }
        return CBv2Request(
            id: .init(row.id), promptTokens: row.tokens, sampling: sampling,
            maxTokens: row.maxTokens, prefixCacheEnabled: false,
            multimodal: Qwen4DecodeTextPositionsTests.media(
                row.tokens, span: span, positions: state, target: target),
            positionState: state)
    }

    typealias State = Qwen4DecodeTextPositionsTests
    /// Image history, delta -5 (stored index history keeps three planes).
    static let image = Row(
        id: 9201, tokens: [1, 3, 6, 10, 15, 21, 28, 36, 45, 55], span: 2 ..< 8,
        state: State.state(prompt: 10, delta: -5, image: 2 ..< 8))
    static let text = Row(id: 9202, tokens: [2, 4, 8, 16, 32, 1, 3, 9])
    /// A text-ramp span (2-D stored history, so the index-row bank takes it), +7.
    static let positive = Row(
        id: 9203, tokens: [5, 7, 11, 13, 17, 19, 23], span: 1 ..< 3,
        state: State.state(prompt: 7, delta: 7))
    /// Planted: a text-ramp span whose positions run far past its own KV
    /// length and the bank's capacity (+900), a different prompt length.
    static let planted = Row(
        id: 9204, tokens: [9, 8, 7, 6, 5, 4, 3, 2, 1, 2, 3, 4, 5], span: 1 ..< 3,
        state: State.state(prompt: 13, delta: 900))
    static let text2 = Row(id: 9205, tokens: [11, 22, 33, 44, 55, 6])

    /// Decodes `rows` together (all submitted before the first step), with
    /// the switch as given and the step profiler on; per-row runs, the path
    /// counts, and every dense call's rows and index slots.
    struct Outcome {
        var runs: [Run]
        var counts: [String: Int]
        var denseCalls: [(offsets: [Int], positioned: [Bool], positions: [Int32]?)]
        var slotCalls: [(slots: [Int32], offsets: [Int], length: Int, capacity: Int)]
        /// Every decode selection: its blocks and the row's completed-block count.
        var selections: [(blocks: [Int32], maxBlocks: Int)]
        /// Every shared-row call: its write slots and each row's read slots.
        var sharedReads: [(writes: [Int32], readsByRow: [[Int32]])]
    }

    /// The observers keep arrays as they are and read them back only after
    /// the run: no host read inside a step's graph build.
    final class Box: @unchecked Sendable {
        let lock = NSLock()
        var dense: [(offsets: [Int], positioned: [Bool], positions: MLXArray?)] = []
        var slots: [(slots: [Int32], offsets: [Int], length: Int, capacity: Int)] = []
        var selections: [(blocks: MLXArray, maxBlocks: Int)] = []
        var sharedReads: [(writes: [Int32], readsByRow: [[Int32]])] = []
    }

    static func decode(
        _ rows: [Row], on: Bool, budget: Int = 64, denseRows: Bool? = nil,
        mixedDenseRows: Bool? = nil
    ) async throws -> Outcome {
        let wasEnabled = CBv2StepProfiler.enabled
        Qwen4ExpMultirow.positionedDenseRowsForTesting = on
        Qwen4ExpMultirow.denseRowsForTesting = denseRows
        Qwen4ExpMultirow.mixedDenseRowsForTesting = mixedDenseRows
        CBv2StepProfiler.reset()
        CBv2StepProfiler.enabled = true
        Qwen4PositionedDenseRowsControl.install()
        let box = Box()
        Qwen4ExpMultirow.denseRowsObserverForTesting = { offsets, positioned, positions in
            box.lock.withLock { box.dense.append((offsets, positioned, positions)) }
        }
        Qwen4ExpIndexRowBatch.slotsObserverForTesting = { slots, offsets, length, capacity in
            box.lock.withLock { box.slots.append((slots, offsets, length, capacity)) }
        }
        Qwen4ExpGatheredQSA.selectedBlocksObserverForTesting = { blocks, maxBlocks in
            box.lock.withLock { box.selections.append((blocks, maxBlocks)) }
        }
        PagedLayerCache.sharedRowsReadObserverForTesting = { writes, readsByRow in
            box.lock.withLock { box.sharedReads.append((writes, readsByRow)) }
        }
        defer {
            Qwen4ExpMultirow.positionedDenseRowsForTesting = nil
            Qwen4ExpMultirow.denseRowsForTesting = nil
            Qwen4ExpMultirow.mixedDenseRowsForTesting = nil
            Qwen4ExpMultirow.denseRowsObserverForTesting = nil
            Qwen4ExpIndexRowBatch.slotsObserverForTesting = nil
            Qwen4ExpGatheredQSA.selectedBlocksObserverForTesting = nil
            PagedLayerCache.sharedRowsReadObserverForTesting = nil
            Qwen4PositionedDenseRowsControl.uninstall()
            CBv2StepProfiler.enabled = wasEnabled
        }
        let target = model(budget: budget)
        let engine = try engine(target: target, rows: max(1, rows.count))
        let requests = rows.map { request($0, target: target) }
        let streams = try engine.loopForTesting.onEngineQueueSync {
            try requests.map { try engine.submit($0) }
        }
        var runs: [Run] = []
        await withTaskGroup(of: (Int, Run).self) { group in
            for (index, stream) in streams.enumerated() {
                group.addTask { (index, await Qwen4DecodeTextPositionsTests.collect(stream)) }
            }
            var byIndex: [Int: Run] = [:]
            for await (index, run) in group { byIndex[index] = run }
            runs = (0 ..< streams.count).map { byIndex[$0] ?? Run() }
        }
        await engine.shutdown()
        let counts = CBv2StepProfiler.snapshot().mapValues(\.count)
        CBv2StepProfiler.reset()
        let (dense, slots, selections, sharedReads) = box.lock.withLock {
            (box.dense, box.slots, box.selections, box.sharedReads)
        }
        // After the run: every observed array has been evaluated by its step.
        return Outcome(
            runs: runs, counts: counts,
            denseCalls: dense.map {
                ($0.offsets, $0.positioned, $0.positions?.asArray(Int32.self))
            },
            slotCalls: slots,
            selections: selections.map {
                ($0.blocks.asType(.int32).asArray(Int32.self), $0.maxBlocks)
            },
            sharedReads: sharedReads)
    }

    static func expectFinished(_ outcome: Outcome, _ label: String) {
        for (index, run) in outcome.runs.enumerated() {
            #expect(run.finished, "\(label) row \(index)")
            #expect(!run.tokens.isEmpty, "\(label) row \(index)")
            #expect(run.logprobBits.count == run.tokens.count, "\(label) row \(index)")
        }
    }

    /// G2 and G3: with the switch on, positioned rows attend with the dense
    /// rows and every row (image and text) emits the same tokens with the
    /// same logprob bits as with it off (each positioned row on its one-row
    /// path, the text rows dense or split as today); the path counts show the
    /// change (off: declined as positioned, never dense with a positioned row).
    @Test(arguments: [2, 3, 4])
    func positionedRowsTakeTheDenseRowsWithTheSameBits(_ size: Int) async throws {
        let rows = Array([Self.image, Self.text, Self.positive, Self.text2].prefix(size))
        let off = try await Self.decode(rows, on: false)
        let on = try await Self.decode(rows, on: true)
        Self.expectFinished(off, "off")
        Self.expectFinished(on, "on")
        for index in rows.indices {
            #expect(on.runs[index] == off.runs[index], "size \(size) row \(index)")
        }
        #expect((off.counts["v2.qwen4.qsa.dense.positioned"] ?? 0) == 0, "\(off.counts)")
        #expect((off.counts["v2.qwen4.qsa.declined.positioned"] ?? 0) > 0, "\(off.counts)")
        #expect((on.counts["v2.qwen4.qsa.dense.positioned"] ?? 0) > 0, "\(on.counts)")
        #expect((on.counts["v2.qwen4.qsa.declined.positioned"] ?? 0) == 0, "\(on.counts)")
    }

    /// Labelled check (not a gate): each row batched under the switch equals
    /// the same row alone.
    @Test func eachBatchedRowEqualsItselfAlone() async throws {
        let rows = [Self.image, Self.text, Self.positive, Self.planted]
        let together = try await Self.decode(rows, on: true)
        for (index, row) in rows.enumerated() {
            let alone = try await Self.decode([row], on: true)
            #expect(together.runs[index] == alone.runs[0], "row \(index)")
        }
    }

    /// G1, the isolation gate: at a fixed shape (batch size, prompt lengths,
    /// positions) only a neighbour's CONTENT changes; every other row keeps
    /// its tokens and logprob bits. An image row at each batch position.
    @Test(arguments: [0, 1, 2, 3])
    func aNeighboursContentNeverReachesARow(_ imageAt: Int) async throws {
        var rows = [Self.text, Self.text2, Self.positive, Self.planted]
        rows.insert(Self.image, at: imageAt)
        rows = Array(rows.prefix(4))
        let base = try await Self.decode(rows, on: true)
        for neighbour in rows.indices {
            var swapped = rows
            // Same length, same span and positions: different tokens.
            swapped[neighbour].tokens = rows[neighbour].tokens.map { 1 + ($0 * 7 + 13) % 62 }
            let other = try await Self.decode(swapped, on: true)
            for index in rows.indices where index != neighbour {
                #expect(
                    other.runs[index] == base.runs[index],
                    "image at \(imageAt): row \(index) changed when row \(neighbour) did")
            }
        }
    }

    /// The text rows' step positions equal their own cache offsets (the
    /// canonical text form fills them with the offset), and every positioned
    /// row's equals its offset plus its delta: the dense call reads both.
    @Test func textRowsPositionsAreTheirCacheOffsets() async throws {
        let rows = [Self.image, Self.text, Self.positive, Self.planted]
        let outcome = try await Self.decode(rows, on: true)
        let withPositions = outcome.denseCalls.filter { $0.positions != nil }
        #expect(!withPositions.isEmpty)
        for call in withPositions {
            let positions = try #require(call.positions)
            #expect(positions.count == call.offsets.count)
            for (row, offset) in call.offsets.enumerated() where !call.positioned[row] {
                #expect(Int(positions[row]) == offset, "text row \(row)")
            }
        }
    }

    /// The in-range assertion, with a planted row whose positions
    /// (+900) run past its own KV length and the bank's capacity: every
    /// index-history slot the dense rows write for a row lies inside that
    /// row's own region of the shared bank, at its own cache offset; rows of
    /// different prompt lengths; the budget crossed mid-answer, so later steps
    /// select from that history.
    @Test(arguments: [64, 16])
    func everyIndexSlotStaysInsideItsRow(_ budget: Int) async throws {
        let rows = [Self.positive, Self.text, Self.planted, Self.text2]
        let outcome = try await Self.decode(
            rows.map { var row = $0; row.maxTokens = 20; return row }, on: true, budget: budget)
        Self.expectFinished(outcome, "budget \(budget)")
        #expect(!outcome.slotCalls.isEmpty, "the index-row bank took the rows")
        for call in outcome.slotCalls {
            let rowCount = call.offsets.count
            #expect(call.slots.count == rowCount * call.length)
            for (index, slot) in call.slots.enumerated() {
                let row = index / call.length
                let column = index % call.length
                let base = row * call.capacity
                #expect(Int(slot) == base + call.offsets[row] + column, "slot \(index)")
                #expect(Int(slot) >= base && Int(slot) < base + call.capacity, "slot \(index)")
            }
        }
        // The planted row went in as data: its positions are its offset + 900.
        let planted = outcome.denseCalls.filter {
            $0.positions != nil && $0.positioned.contains(true)
        }
        #expect(!planted.isEmpty)
        let plantedRow = 2
        for call in planted where call.offsets.count == rows.count {
            let positions = try #require(call.positions)
            #expect(Int(positions[plantedRow]) == call.offsets[plantedRow] + 900)
        }
    }

    /// The read side, past the budget (16) with the planted rows (+7, +900)
    /// among rows of different lengths: every block a decode selection picks
    /// lies below that row's completed-block count, and every shared-row
    /// call reads each row's own slots only (its own write among them, no
    /// slot read by two rows).
    @Test func everyReadStaysInsideItsRow() async throws {
        let rows = [Self.positive, Self.text, Self.planted, Self.text2]
        let outcome = try await Self.decode(
            rows.map { var row = $0; row.maxTokens = 20; return row }, on: true, budget: 16)
        Self.expectFinished(outcome, "read side")
        #expect(!outcome.selections.isEmpty, "rows crossed the budget and selected")
        for (index, selection) in outcome.selections.enumerated() {
            #expect(selection.maxBlocks > 0, "selection \(index)")
            for block in selection.blocks {
                #expect(block >= 0 && Int(block) < selection.maxBlocks, "selection \(index)")
            }
        }
        #expect(!outcome.sharedReads.isEmpty, "the dense rows read through one shared call")
        for (index, call) in outcome.sharedReads.enumerated() {
            let rowCount = call.readsByRow.count
            #expect(rowCount > 1 && call.writes.count % rowCount == 0, "call \(index)")
            guard rowCount > 0, call.writes.count % rowCount == 0 else { continue }
            let perRow = call.writes.count / rowCount
            let owned = call.readsByRow.map(Set.init)
            for row in 0 ..< rowCount {
                for write in call.writes[row * perRow ..< (row + 1) * perRow] {
                    #expect(owned[row].contains(write), "call \(index) row \(row)")
                }
                for other in (row + 1) ..< rowCount {
                    #expect(owned[row].isDisjoint(with: owned[other]), "call \(index) rows")
                }
            }
        }
    }

    /// Inert: with the dense rows off nothing takes them (no dense call, no
    /// positioned row in one); with the split off no split runs.
    @Test func inertWhereTheDenseRowsAreOff() async throws {
        let rows = [Self.image, Self.text, Self.text2]
        let noDense = try await Self.decode(rows, on: true, denseRows: false)
        #expect((noDense.counts["v2.qwen4.qsa.dense"] ?? 0) == 0, "\(noDense.counts)")
        #expect((noDense.counts["v2.qwen4.qsa.dense.positioned"] ?? 0) == 0, "\(noDense.counts)")
        let noSplit = try await Self.decode(rows, on: true, mixedDenseRows: false)
        #expect((noSplit.counts["v2.qwen4.qsa.split"] ?? 0) == 0, "\(noSplit.counts)")
        #expect(
            (noSplit.counts["v2.qwen4.qsa.split.positioned"] ?? 0) == 0, "\(noSplit.counts)")
    }
}
}

#endif
