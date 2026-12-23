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

    static func declared(_ c: Inkling2DSparkConfiguration) -> [CBv2AuxiliaryAllocationSpec] {
        let price = Inkling2DSparkStatePrice(c)
        return [
            .init(
                bytesPerToken: price.bytesPerToken, tokenGranularity: CBv2PagedDefaults.pageSize,
                tokenPadding: price.paddingTokens)
        ]
    }

    /// Never below what the state can hold: the pool for the whole bound, the rows of two
    /// prompt chunks twice each (no more than the request has tokens), and a full queue of
    /// decoded rows that each keep a step of 64 requests alive.
    @Test func thePriceCoversTheStateAtEveryLength() throws {
        let c = try Inkling2DSparkPoolSizingTests.configuration()
        let policy = try #require(Memory.allocationFootprintPolicy())
        let price = try Self.projection(Self.declared(c))
        let row = c.featureWidth * 2
        let step = try #require(policy.upperBound(byteCount: row * 64))
        var lengths = Array(1 ... 4_200)
        lengths += stride(from: 4_201, through: 524_288, by: 977)
        lengths += (12 ... 19).flatMap { [(1 << $0) - 1, 1 << $0, (1 << $0) + 1] }
        lengths += [41_432, 41_433, 46_048, 71_036, 524_288]
        var tightest = Int.max
        for tokens in lengths {
            let chunk = try #require(policy.upperBound(byteCount: row * min(tokens, 2_048)))
            let held =
                try Self.poolBytes(c, bound: tokens + c.blockSize) + 4 * chunk
                + min(tokens, Inkling2DSparkDrafter.boundedRowLimit) * step
            let charged = try #require(price.bytes(forTokens: tokens))
            tightest = min(tightest, charged - held)
            if charged < held { Issue.record("\(tokens) tokens: \(charged) < \(held)") }
        }
        #expect(tightest >= 0)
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
        #expect(after < 700_000_000)
        #expect(after * 3 < undeclared * tokens)
        print("[ink-price] tokens=\(tokens) before=\(before) after=\(after)")
    }

    /// The ledger with this price: more requests fit, never past the capacity, and all of it
    /// comes back.
    @Test func theLedgerNeverPassesItsCapacity() throws {
        let c = try Inkling2DSparkPoolSizingTests.configuration()
        let price = Inkling2DSparkStatePrice(c)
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
        for id in 1 ... after { new.release(id: .init(UInt64(id))) }
        #expect(new.bytesReserved == 0)
    }

    @Test func offDeclaresWhatItDeclaredBefore() throws {
        let f = try Inkling2DSparkTests.fixture()
        let drafter = Inkling2DSparkTests.makeDrafter(f)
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
                drafter.requestStateBytesPerToken == Inkling2DSparkStatePrice(c).bytesPerToken)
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
        let features = try #require(f.arrays["case0.features"])
        let source = features.dim(0)
        try Inkling2DSparkDrafter.$boundedRowsOverride.withValue(bounded) {
            let request = drafter.makeRequestState()
            try drafter.configureRequestState(request, maximumSequenceLength: 1_024)
            let state = try #require(request as? Inkling2DSparkDrafter.State)
            var longest = 0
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
