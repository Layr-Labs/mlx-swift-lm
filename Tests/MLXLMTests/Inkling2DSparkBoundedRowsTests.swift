import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `DARKBLOOM_INKLING2_DSPARK_BOUNDED_ROWS`: queued feature rows stay bounded, and admission
/// charges the drafter's state what it holds at most.
@Suite("Inkling2 DSpark bounded rows", .serialized)
struct Inkling2DSparkBoundedRowsTests {
    static let limits = Inkling2DSparkDrafter.StateLimits(promptRows: 2_048, requests: 8)

    static func layerKinds(_ c: Inkling2DSparkConfiguration) -> [CBv2LayerKind] {
        (0 ..< c.numHiddenLayers).map { index in
            CBv2LayerKind(
                attention: c.isLocal(layer: index) ? .slidingWindow(c.slidingWindowSize) : .full,
                headDim: c.headDim, kvHeads: c.numKeyValueHeads, queryHeads: c.numAttentionHeads,
                modelLayerIndex: index)
        }
    }

    /// The private pool's own charge, as `PagedState` asks for it.
    static func poolBytes(_ c: Inkling2DSparkConfiguration, bound: Int) throws -> Int {
        let kinds = layerKinds(c)
        return try #require(
            PagedKVPool.segmentedRowReservationBytes(
                layerKinds: kinds, maxLength: bound,
                config: PagedKVPoolConfig(
                    capacityBytes: 1 << 30, dtype: .bfloat16,
                    maxPrefillChunk: Inkling2DSparkDrafter.contextChunk,
                    nominalMaxSequenceLength: bound, segmentSizeBytes: 4 * 1024 * 1024,
                    layerDTypes: kinds.map { _ in .bfloat16 })))
    }

    static func projection(_ specs: [CBv2AuxiliaryAllocationSpec]) throws
        -> CBv2AuxiliaryAllocationProjection
    {
        let policy = try #require(Memory.allocationFootprintPolicy())
        return try #require(CBv2AuxiliaryAllocationProjection(policy: policy, buffers: specs))
    }

    static func declared(
        _ c: Inkling2DSparkConfiguration,
        limits: Inkling2DSparkDrafter.StateLimits = limits
    ) -> [CBv2AuxiliaryAllocationSpec] {
        let price = Inkling2DSparkStatePrice(c, limits: limits)
        return [
            .init(
                bytesPerToken: price.bytesPerToken, tokenGranularity: CBv2PagedDefaults.pageSize,
                tokenPadding: price.paddingTokens)
        ]
    }

    /// Never below what the state can hold: the pool for the whole bound, a round's copies of
    /// every layer's context and the restored one, the rows of two prompt
    /// chunks twice each, and a full queue of decoded rows that each keep a step alive.
    @Test(arguments: [
        Inkling2DSparkDrafter.StateLimits(promptRows: 2_048, requests: 8),
        .init(promptRows: 8_192, requests: 64), .init(promptRows: 512, requests: 1),
    ])
    func thePriceCoversTheStateAtEveryLength(limits: Inkling2DSparkDrafter.StateLimits) throws {
        let c = try Inkling2DSparkPoolSizingTests.configuration()
        let policy = try #require(Memory.allocationFootprintPolicy())
        let price = try Self.projection(Self.declared(c, limits: limits))
        let row = c.featureWidth * 2
        let layer = 2 * c.numKeyValueHeads * c.headDim
        let step = try #require(
            policy.upperBound(byteCount: row * limits.requests * c.blockSize))
        var lengths = Array(1 ... 4_200)
        lengths += stride(from: 4_201, through: 524_288, by: 977)
        lengths += (12 ... 19).flatMap { [(1 << $0) - 1, 1 << $0, (1 << $0) + 1] }
        lengths += [41_432, 41_433, 46_048, 71_036, 524_288]
        var tightest = Int.max
        for tokens in lengths {
            let chunk = try #require(
                policy.upperBound(byteCount: row * min(tokens, limits.promptRows)))
            var held =
                try Self.poolBytes(c, bound: tokens + c.blockSize) + 4 * chunk
                + min(tokens, Inkling2DSparkDrafter.boundedRowLimit) * step
            for index in 0 ..< c.numHiddenLayers {
                let rows = c.isLocal(layer: index) ? min(tokens, c.slidingWindowSize) : tokens
                // Keys and values are arrays of their own: half a copy each.
                held +=
                    (Inkling2DSparkStatePrice.roundHalfCopies + 2)
                    * (try #require(policy.upperBound(byteCount: layer * (rows + 8))))
            }
            let charged = try #require(price.bytes(forTokens: tokens))
            tightest = min(tightest, charged - held)
            if charged < held { Issue.record("\(tokens) tokens: \(charged) < \(held)") }
        }
        #expect(tightest >= 0)
    }

    /// The real drafter geometry (its K/V and feature widths) with small random weights.
    static func realGeometryDrafter() throws -> Inkling2DSparkDrafter {
        let vocabulary = 64
        let c = Inkling2DSparkConfiguration(
            hiddenSize: 2304, numHiddenLayers: 3, numAttentionHeads: 24, numKeyValueHeads: 8,
            headDim: 128, intermediateSize: 64, localLayerIds: [0, 2], slidingWindowSize: 1024,
            blockSize: 8, markovRank: vocabulary, targetLayerIds: [5, 23, 41, 48],
            vocabularySize: vocabulary, paddedVocabularySize: vocabulary,
            finalLogitSoftcapping: 30, targetLayerVisits: 48)
        try c.validate()
        let model = Inkling2DSparkModel(c)
        var weights: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            weights[key] =
                key.lowercased().contains("norm")
                ? MLXArray.ones(value.shape, dtype: .bfloat16)
                : (MLXRandom.normal(value.shape, key: MLXRandom.key(UInt64(weights.count)))
                    * 0.02).asType(.bfloat16)
        }
        try model.load(weights: weights)
        let target = Inkling2DSparkArrayTarget(
            embedding: MLXRandom.normal([vocabulary, 2304], key: MLXRandom.key(7))
                .asType(.bfloat16),
            embeddingNorm: MLXArray.ones([2304], dtype: .bfloat16),
            unembedding: MLXRandom.normal([vocabulary, 2304], key: MLXRandom.key(8))
                .asType(.bfloat16), eps: 1e-6)
        eval(target.embedding, target.embeddingNorm, target.unembedding)
        let drafter = Inkling2DSparkDrafter(model: model, target: target)
        drafter.stateLimits = limits
        return drafter
    }

    static func rows(_ count: Int, _ width: Int) -> MLXArray {
        let x = MLXArray.ones([1, count, width], dtype: .bfloat16) * 0.5
        eval(x)
        return x
    }

    /// As the engine feeds a prompt: chunks of 2,048 rows, the queue written after each step.
    static func feed(
        _ drafter: Inkling2DSparkDrafter, _ state: any CBv2MTPRequestState, _ count: Int
    ) {
        let width = drafter.model.configuration.featureWidth
        var left = count
        while left > 0 {
            let n = min(left, limits.promptRows)
            drafter.observeCommittedTarget(
                .init(tokens: MLXArray.zeros([1, n], dtype: .int32), hidden: rows(n, width)),
                requestState: state)
            eval(drafter.historyMaintenanceTargets(requestState: state))
            left -= n
        }
    }

    static func round(_ drafter: Inkling2DSparkDrafter, _ states: [any CBv2MTPRequestState]) {
        let width = drafter.model.configuration.featureWidth
        let drafts = drafter.draftBlock(
            tokens: states.map { _ in MLXArray([Int32(1)]).reshaped(1, 1) },
            hidden: states.map { _ in rows(1, width) }, requestStates: states, depth: 7)
        eval([drafts] + states.flatMap { drafter.evaluationTargets(for: $0) })
        for (index, state) in states.enumerated() {
            drafter.finalizeRound(
                requestState: state, confirmedInputTokens: 3,
                committedDraftTokens: drafts[index ..< index + 1, 0 ..< 2],
                committedTargetHidden: rows(2, width))
        }
    }

    /// MLX's own peak while requests of these prompt lengths are read and draft, against what
    /// they are charged. Lengths past 27K are where one uncharged copy would show.
    @Test(arguments: [[60_000], [40_000, 1_000], [30_000, 30_000, 2_048], [300]])
    func theRealPeakStaysUnderThePrice(prompts: [Int]) throws {
        try Inkling2DSparkDrafter.$boundedRowsOverride.withValue(true) {
            let drafter = try Self.realGeometryDrafter()
            let price = try Self.projection(try #require(drafter.requestStateAllocationSpecs))
            let output = 256
            Stream.gpu.synchronize()
            Memory.clearCache()
            let before = Memory.activeMemory
            Memory.peakMemory = 0
            var states: [any CBv2MTPRequestState] = []
            for prompt in prompts {
                let state = drafter.makeRequestState()
                try drafter.configureRequestState(state, maximumSequenceLength: prompt + output)
                states.append(state)
                Self.feed(drafter, state, prompt)
            }
            for _ in 0 ..< 3 { Self.round(drafter, states) }
            let peak = Memory.peakMemory - before
            let charged = try prompts.reduce(0) {
                $0 + (try #require(price.bytes(forTokens: $1 + output)))
            }
            print("[ink-price] prompts=\(prompts) peak=\(peak) charged=\(charged)")
            #expect(peak <= charged)
            #expect(peak > 0)
            for state in states { drafter.releaseRequestState(state) }
        }
    }

    /// A restored prompt: the checkpoint's own arrays count too.
    @Test func theRealPeakOfARestoredPromptStaysUnderThePrice() throws {
        try Inkling2DSparkDrafter.$boundedRowsOverride.withValue(true) {
            let drafter = try Self.realGeometryDrafter()
            let price = try Self.projection(try #require(drafter.requestStateAllocationSpecs))
            let boundary = 40_960
            let prompt = boundary + 1_500
            Stream.gpu.synchronize()
            Memory.clearCache()
            let before = Memory.activeMemory
            let checkpoint = try {
                let donor = drafter.makeRequestState()
                try drafter.configureRequestState(donor, maximumSequenceLength: prompt + 256)
                try drafter.installPrefixCaptureContext(
                    requestState: donor, promptTokens: Array(repeating: 0, count: prompt))
                Self.feed(drafter, donor, boundary)
                let taken = try #require(
                    drafter.capturePrefixCheckpoint(
                        requestState: donor, targetInputCount: boundary)
                        as? Inkling2DSparkPrefixCheckpoint)
                eval(taken.evaluationTargets)
                drafter.releaseRequestState(donor)
                return taken
            }()
            Stream.gpu.synchronize()
            Memory.clearCache()
            var peak = 0
            var notes = ["checkpoint=\(Memory.activeMemory - before)"]
            func phase(_ name: String, _ body: () throws -> Void) rethrows {
                Memory.peakMemory = 0
                try body()
                let reached = Memory.peakMemory - before
                Stream.gpu.synchronize()
                notes.append("\(name)=\(reached) then \(Memory.activeMemory - before)")
                peak = max(peak, reached)
            }
            let state = try #require(drafter.restorePrefixCheckpoint(checkpoint))
            try phase("configure") {
                try drafter.configureRequestState(state, maximumSequenceLength: prompt + 256)
            }
            phase("write") { Self.feed(drafter, state, prompt - boundary) }
            for _ in 0 ..< 3 { phase("round") { Self.round(drafter, [state]) } }
            print("[ink-price] restored: \(notes.joined(separator: ", "))")
            let charged = try #require(price.bytes(forTokens: prompt + 256))
            print("[ink-price] restored=\(boundary) peak=\(peak) charged=\(charged)")
            #expect(peak <= charged)
            drafter.releaseRequestState(state)
        }
    }

    /// What a draft round and a restored prompt's write hold beside the pool, at several
    /// lengths: the copies of the full layer's context the price has to cover.
    @Test func theCopiesOfARoundAndOfARestore() throws {
        try Inkling2DSparkDrafter.$boundedRowsOverride.withValue(true) {
            let drafter = try Self.realGeometryDrafter()
            let price = try Self.projection(try #require(drafter.requestStateAllocationSpecs))
            for boundary in [8_192, 20_480, 40_960, 81_920, 163_840] {
                Stream.gpu.synchronize()
                Memory.clearCache()
                let before = Memory.activeMemory
                let prompt = boundary + 100
                let checkpoint = try {
                    let donor = drafter.makeRequestState()
                    try drafter.configureRequestState(donor, maximumSequenceLength: prompt + 256)
                    try drafter.installPrefixCaptureContext(
                        requestState: donor, promptTokens: Array(repeating: 0, count: prompt))
                    Self.feed(drafter, donor, boundary)
                    let taken = try #require(
                        drafter.capturePrefixCheckpoint(
                            requestState: donor, targetInputCount: boundary)
                            as? Inkling2DSparkPrefixCheckpoint)
                    eval(taken.evaluationTargets)
                    drafter.releaseRequestState(donor)
                    return taken
                }()
                Stream.gpu.synchronize()
                Memory.clearCache()
                let state = try #require(drafter.restorePrefixCheckpoint(checkpoint))
                try drafter.configureRequestState(state, maximumSequenceLength: prompt + 256)
                func above(_ body: () -> Void) -> Int {
                    Stream.gpu.synchronize()
                    let active = Memory.activeMemory
                    Memory.peakMemory = 0
                    body()
                    return Memory.peakMemory - active
                }
                let held = Memory.activeMemory - before
                // The restore's own writes run while the engine waits: how long it stands still.
                let start = ContinuousClock.now
                let write = above { Self.feed(drafter, state, prompt - boundary) }
                let stands = (ContinuousClock.now - start) / .milliseconds(1)
                let rounds = (0 ..< 3).map { _ in above { Self.round(drafter, [state]) } }
                let copy = Double(4_096 * prompt)
                print(
                    "[ink-price] at \(prompt): held \(held), write +\(write) in \(stands) ms = "
                        + "\(Double(write) / copy) copies, rounds +\(rounds) = "
                        + "\(rounds.map { Double($0) / copy }) copies")
                let peak = held + max(write, try #require(rounds.max()))
                let charged = try #require(price.bytes(forTokens: prompt + 256))
                #expect(peak <= charged, "\(prompt) tokens: \(peak) > \(charged)")
                // The checkpoint is this test's own; the round's copies alone, without the
                // price's constant part to hide in.
                let slope = Double(try #require(rounds.max()) - 80_000_000) / copy
                #expect(slope <= Double(Inkling2DSparkStatePrice.roundHalfCopies) / 2)
                drafter.releaseRequestState(state)
            }
        }
    }

    /// Without the engine's limits, or with the second kind of storage, the old price stands.
    @Test func withoutLimitsOrWithContiguousStorageThePriceIsTheOldOne() throws {
        let f = try Inkling2DSparkTests.fixture()
        let drafter = Inkling2DSparkTests.makeDrafter(f)
        drafter.stateLimits = nil
        Inkling2DSparkDrafter.$boundedRowsOverride.withValue(true) {
            #expect(drafter.boundedPrice == nil)
            #expect(drafter.requestStateAllocationSpecs == nil)
            drafter.stateLimits = Self.limits
            #expect(drafter.boundedPrice != nil)
            Inkling2DSparkDrafter.$contiguousKVOverride.withValue(true) {
                #expect(drafter.boundedPrice == nil)
                #expect(
                    drafter.requestStateTokenAllocationPadding
                        == f.model.configuration.blockSize)
            }
        }
    }

    /// The engine's fallback for undeclared state charges every byte of a token as its own
    /// allocation; the declaration charges one envelope.
    @Test func theDeclarationReplacesTheFallbackCharge() throws {
        let c = try Inkling2DSparkPoolSizingTests.configuration()
        let undeclared = 2 * 8 * 128 * 2 * 3 + c.featureWidth * 2
        #expect(undeclared == 30_720)
        let fallback = try Self.projection([
            .init(
                bytesPerToken: 1, allocationCount: undeclared,
                tokenGranularity: CBv2PagedDefaults.pageSize, tokenPadding: c.blockSize,
                partitioned: true)
        ])
        let tokens = 5_500 + 65_536
        let before = try #require(fallback.bytes(forTokens: tokens))
        let after = try #require(try Self.projection(Self.declared(c)).bytes(forTokens: tokens))
        #expect(before >= undeclared * tokens)
        #expect(after < undeclared * tokens)
        #expect(after < 2_000_000_000)
        print("[ink-price] tokens=\(tokens) before=\(before) after=\(after)")
    }

    /// The ledger with this price: more requests fit, never past the capacity, and all of it
    /// comes back.
    @Test func theLedgerNeverPassesItsCapacity() throws {
        let c = try Inkling2DSparkPoolSizingTests.configuration()
        let price = Inkling2DSparkStatePrice(c, limits: Self.limits)
        let kinds = (0 ..< 48).map { index in
            CBv2LayerKind(
                attention: index % 6 == 5 ? .full : .slidingWindow(1_024), headDim: 128,
                kvHeads: 8, queryHeads: 24, modelLayerIndex: index)
        }
        func ledger(_ specs: [CBv2AuxiliaryAllocationSpec], rate: Int, padding: Int) throws
            -> AdmissionV2
        {
            var config = AdmissionV2.Config(
                watermarkFraction: 0.05, elementBytes: 2, layerElementBytes: nil,
                fixedBytesPerRequest: 0, auxiliaryBytesPerToken: rate,
                auxiliaryTokenGranularity: CBv2PagedDefaults.pageSize,
                auxiliaryTokenAllocationPadding: padding)
            config.auxiliaryAllocationProjection = try Self.projection(specs)
            return AdmissionV2(layerKinds: kinds, bytesCapacity: 24_000_000_000, config: config)
        }
        func fill(_ admission: AdmissionV2) -> Int {
            var count = 0
            while count < 64,
                (try? admission.reserve(
                    id: .init(UInt64(count + 1)), additionalTokens: 5_500 + 65_536)) != nil
            {
                count += 1
                #expect(admission.bytesReserved <= 24_000_000_000)
            }
            return count
        }
        let old = try ledger(
            [
                .init(
                    bytesPerToken: 1, allocationCount: 30_720,
                    tokenGranularity: CBv2PagedDefaults.pageSize, tokenPadding: c.blockSize,
                    partitioned: true)
            ], rate: 30_720, padding: c.blockSize)
        let new = try ledger(
            Self.declared(c), rate: price.bytesPerToken, padding: price.paddingTokens)
        let before = fill(old)
        let after = fill(new)
        print("[ink-price] 24 GB hold before=\(before) after=\(after)")
        #expect(after > before)
        for id in 1 ... after { new.releaseAll(id: .init(UInt64(id))) }
        #expect(new.bytesReserved == 0)
    }

    @Test func offDeclaresWhatItDeclaredBefore() throws {
        let f = try Inkling2DSparkTests.fixture()
        let drafter = Inkling2DSparkTests.makeDrafter(f)
        drafter.stateLimits = Self.limits
        let c = f.model.configuration
        Inkling2DSparkDrafter.$boundedRowsOverride.withValue(false) {
            #expect(
                drafter.requestStateBytesPerToken
                    == 2 * c.numKeyValueHeads * c.headDim * 2 * c.numHiddenLayers
                    + c.featureWidth * 2)
            #expect(drafter.requestStateTokenAllocationPadding == c.blockSize)
            #expect(drafter.requestStateAllocationSpecs == nil)
            #expect(!drafter.compactsStepObservedHistory)
        }
        Inkling2DSparkDrafter.$boundedRowsOverride.withValue(true) {
            #expect(
                drafter.requestStateBytesPerToken
                    == Inkling2DSparkStatePrice(c, limits: Self.limits).bytesPerToken)
            #expect(drafter.requestStateAllocationSpecs?.count == 1)
            #expect(drafter.compactsStepObservedHistory)
        }
    }

    /// A long stretch without drafts: the queue never passes its limit, no position is lost or
    /// written twice, and the state still drafts.
    @Test(arguments: [true, false])
    func aStretchWithoutDraftsKeepsTheQueueBounded(bounded: Bool) throws {
        let f = try Inkling2DSparkTests.fixture()
        let drafter = Inkling2DSparkTests.makeDrafter(f)
        drafter.stateLimits = Self.limits
        let features = try #require(f.arrays["case0.features"])
        let source = features.dim(0)
        try Inkling2DSparkDrafter.$boundedRowsOverride.withValue(bounded) {
            let request = drafter.makeRequestState()
            try drafter.configureRequestState(request, maximumSequenceLength: 1_024)
            let state = try #require(request as? Inkling2DSparkDrafter.State)
            var longest = 0
            func counted() -> UInt64 { CBv2WayCounts.bySize(.boundedDraftRows)[1] ?? 0 }
            let before = counted()
            for index in 0 ..< 400 {
                let at = index % source
                drafter.observeCommittedTarget(
                    .init(
                        tokens: MLXArray.zeros([1, 1], dtype: .int32),
                        hidden: features[at ..< at + 1].reshaped(1, 1, -1)),
                    requestState: request)
                let written = drafter.historyMaintenanceTargets(requestState: request)
                eval(written)
                longest = max(longest, state.pendingRows)
                #expect(state.contextWritten + state.pendingRows + 1 == index + 1)
                #expect(state.roots.isEmpty)
            }
            #expect(longest == (bounded ? Inkling2DSparkDrafter.boundedRowLimit - 1 : 399))
            #expect(drafter.boundedFlushCountForTesting == (bounded ? 6 : 0))
            if bounded { #expect(counted() >= before + 6) }
            let drafts = Inkling2DSparkTests.draft(
                drafter, state: request, anchor: 1,
                seed: features[(399 % source) ..< (399 % source + 1)].reshaped(1, 1, -1),
                depth: 2)
            #expect(drafts.count == 2)
            #expect(state.contextWritten == 400)
            drafter.releaseRequestState(request)
        }
    }
}
