import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Admission prices a Qwen4 QSA layer's indexer side-state at the dtypes the
/// build stores (`Qwen4ExpQSAStateDeclaration`), and what a row really holds
/// never exceeds it.
final class Qwen4QSAStateDeclarationTests: XCTestCase {
    private func model(modelType: String, dtype: DType?) -> Qwen4ExpTextModel {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = modelType
        c.hiddenSize = 64
        c.hiddenLayers = 4
        c.attentionHeads = 2
        c.kvHeads = 1
        c.headDim = 64
        c.linearNumValueHeads = 2
        c.linearNumKeyHeads = 1
        c.linearKeyHeadDim = 64
        c.linearValueHeadDim = 64
        c.vocabularySize = 64
        c.maxPositionEmbeddings = 512
        c.fullAttentionInterval = 2
        c.layerTypes = [
            "linear_attention", "qwen_sparse_attention", "linear_attention",
            "qwen_sparse_attention",
        ]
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
        MLXRandom.seed(9311)
        let model = Qwen4ExpTextModel(c)
        if let dtype {
            model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map { ($0.0, $0.1.asType(dtype)) }))
        }
        eval(model)
        return model
    }

    /// Per QSA layer: raw keys, positions, pooled bank. `tight`: four
    /// allocations with 16,384 tokens of padding
    /// (`Qwen4ExpQSAStateDeclaration.tightApplies`, A3B's default), else eight
    /// with 8,192.
    private func perLayer(_ all: [CBv2AuxiliaryAllocationSpec]?, tight: Bool = true) throws -> [Int]
    {
        let specs = try XCTUnwrap(all).filter { $0.allocationCount != 1 }
        XCTAssertEqual(specs.count, 2 * 3, "two QSA layers, three buffers each")
        for spec in specs {
            XCTAssertEqual(spec.allocationCount, tight ? 4 : 8)
            XCTAssertEqual(spec.tokenGranularity, 8192)
            XCTAssertEqual(spec.tokenPadding, tight ? 16384 : 8192)
            XCTAssertFalse(spec.partitioned)
        }
        XCTAssertEqual(specs[0 ..< 3].map(\.bytesPerToken), specs[3 ..< 6].map(\.bytesPerToken))
        return specs[0 ..< 3].map(\.bytesPerToken)
    }

    /// 32-wide index keys at ratio 4: bfloat16 keys 64 B a token, pooled
    /// 16; float32 128 and 32; positions always three int32 planes (12 B).
    /// The kill (and Flash-Next unless the switch is on) keep the float32 /
    /// three-int64 envelope.
    func testDeclarationPricesTheStoredDTypes() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let flag = Qwen4ExpQSAStateDeclaration.envFlag
        XCTAssertTrue(Qwen4ExpQSAStateDeclaration.enabled(modelType: "qwen4_moe", environment: [:]))
        XCTAssertTrue(
            Qwen4ExpQSAStateDeclaration.enabled(modelType: "qwen4_moe_text", environment: [:]))
        XCTAssertFalse(
            Qwen4ExpQSAStateDeclaration.enabled(modelType: "qwen4_exp_text", environment: [:]))
        XCTAssertFalse(
            Qwen4ExpQSAStateDeclaration.enabled(modelType: "qwen4_moe", environment: [flag: "0"]))
        XCTAssertTrue(
            Qwen4ExpQSAStateDeclaration.enabled(modelType: "qwen4_exp", environment: [flag: "1"]))

        let bf16 = model(modelType: "qwen4_moe_text", dtype: .bfloat16)
        // The prompt-chunk gather: one layer's K and V for the range, 2 x 1
        // K/V head x 64 x 2 B; three times that unbounded; none for Flash-Next.
        func gather(_ m: Qwen4ExpTextModel) -> [Int] {
            (m.cbv2TargetAuxiliaryAllocationSpecs ?? []).filter { $0.allocationCount == 1 }
                .map(\.bytesPerToken)
        }
        XCTAssertEqual(gather(bf16), [256])
        try Qwen4ExpKernelSupport.withEnvironment([
            Qwen4ExpPrefillMirror.boundedGatherEnvFlag: "0"
        ]) { XCTAssertEqual(gather(bf16), [768]) }
        XCTAssertEqual(bf16.qsaIndexElementBytes.raw, 2)
        XCTAssertEqual(bf16.qsaIndexElementBytes.pooled, 2)
        XCTAssertEqual(try perLayer(bf16.cbv2TargetAuxiliaryAllocationSpecs), [64, 12, 16])
        let float32 = model(modelType: "qwen4_moe_text", dtype: .float32)
        XCTAssertEqual(try perLayer(float32.cbv2TargetAuxiliaryAllocationSpecs), [128, 12, 32])
        try Qwen4ExpKernelSupport.withEnvironment([flag: "0"]) {
            XCTAssertEqual(try perLayer(bf16.cbv2TargetAuxiliaryAllocationSpecs), [128, 24, 32])
        }
        XCTAssertEqual(gather(float32), [512])
        let flashNext = model(modelType: "qwen4_exp_text", dtype: .bfloat16)
        XCTAssertEqual(
            try perLayer(flashNext.cbv2TargetAuxiliaryAllocationSpecs, tight: false), [128, 24, 32])
        XCTAssertEqual(gather(flashNext), [], "Flash-Next's gather stays undeclared")
        try Qwen4ExpKernelSupport.withEnvironment([flag: "1"]) {
            XCTAssertEqual(
                try perLayer(flashNext.cbv2TargetAuxiliaryAllocationSpecs, tight: false),
                [64, 12, 16])
        }

        // A float32 k-LayerNorm beside bfloat16 keys promotes the pooled bank.
        let mixed = model(modelType: "qwen4_moe_text", dtype: .bfloat16)
        for layer in mixed.model.layers {
            guard let indexer = layer.selfAttn?.indexer else { continue }
            indexer.kLayerNorm.update(
                parameters: ModuleParameters.unflattened([
                    ("weight", indexer.kLayerNorm.weight.asType(.float32))
                ]))
        }
        XCTAssertEqual(try perLayer(mixed.cbv2TargetAuxiliaryAllocationSpecs), [64, 12, 32])

        // A quantized projection counts its scales; packed or e8m0 values
        // count as float32, never below what is stored.
        let quantized = QuantizedLinear(
            weight: MLXRandom.normal([96, 64]).asType(.bfloat16), bias: nil, groupSize: 64, bits: 4)
        let sources = Qwen4ExpQSAStateDeclaration.dtypeSources(quantized)
        XCTAssertEqual(sources.map(\.dtype), [.bfloat16])
        XCTAssertEqual(Qwen4ExpQSAStateDeclaration.elementBytes(sources), 2)
        XCTAssertEqual(
            Qwen4ExpQSAStateDeclaration.elementBytes([MLXArray.zeros([4], dtype: .uint8)]), 4)
        XCTAssertEqual(
            Qwen4ExpQSAStateDeclaration.elementBytes([MLXArray.zeros([4], dtype: .float16)]), 2)
    }

    /// The rows each declared buffer covers for `tokens`: `tokens` plus the
    /// tight padding, rounded up to the 8,192-token granularity.
    private static func declaredRows(_ tokens: Int) -> Int {
        let padded = tokens + Qwen4ExpQSAStateDeclaration.tightTokenPadding
        let granularity = Qwen4ExpQSAStateDeclaration.tokenGranularity
        return (padded + granularity - 1) / granularity * granularity
    }

    /// The tight envelope (`tightApplies`) prices four states at
    /// `roundUp(tokens + 16,384, 8,192)` rows each, so every path that grows
    /// an index buffer must stay within that: one `growthCapacity` call per
    /// growth, bounded by `roundUp(needed, 8192) + 8192`, through prompt chunks
    /// of 2,048 (and a short last chunk), one-token decode appends, MTP windows
    /// of up to 16 tokens with rollback trims (the next append grows from the
    /// trimmed view's length while the old buffer is still referenced), a
    /// prefix-cache restore (exact length) and the dense multirow cohort bank
    /// (rows below the 2,048-token QSA budget). The pooled bank grows in
    /// 2,048-block steps. A3B's declared rate halves: 13,280 B a token for its
    /// ten QSA layers (four allocations of 256 + 12 + 64 B).
    func testTheTightEnvelopeCoversEveryGrowthPath() throws {
        let flag = Qwen4ExpQSAStateDeclaration.tightEnvFlag
        XCTAssertTrue(
            Qwen4ExpQSAStateDeclaration.tightApplies(modelType: "qwen4_moe", environment: [:]))
        XCTAssertFalse(
            Qwen4ExpQSAStateDeclaration.tightApplies(modelType: "qwen4_exp_text", environment: [:]))
        XCTAssertTrue(
            Qwen4ExpQSAStateDeclaration.tightApplies(
                modelType: "qwen4_exp", environment: [flag: "1"]))
        XCTAssertFalse(
            Qwen4ExpQSAStateDeclaration.tightApplies(
                modelType: "qwen4_moe", environment: [flag: "0"]))
        let step = Qwen4ExpPooledIndex.tokenStep
        XCTAssertEqual(step, 8192)
        func grow(_ current: Int, _ needed: Int, step: Int = 8192) -> Int {
            Qwen4ExpIndexCapacity.growthCapacity(current: current, needed: needed, step: step)
        }
        // One growth, any current and need.
        for current in [0, 1, 100, 4095, 8191, 8192, 16_384, 65_536, 131_072, 1_000_000] {
            for extra in [1, 16, 2048, 8191, 8192, 8193, 100_000] {
                let needed = current + extra
                let grown = grow(current, needed)
                XCTAssertGreaterThanOrEqual(grown, needed)
                XCTAssertLessThan(grown, needed + 2 * step, "current \(current), need \(needed)")
                XCTAssertLessThanOrEqual(grown, Self.declaredRows(needed))
                // The pooled bank: blocks in 2,048-block steps.
                let blocks = needed / 4 + 1
                let pooled = grow(current / 4, blocks, step: step / 4)
                XCTAssertLessThan(pooled, blocks + 2 * (step / 4))
            }
            XCTAssertEqual(grow(current + 10, current + 5), current + 10, "no growth when it fits")
        }
        // Lifecycles: track one buffer's capacity against the declaration.
        func check(_ capacity: Int, _ tokens: Int, _ what: String) {
            XCTAssertLessThanOrEqual(capacity, Self.declaredRows(tokens), what)
        }
        for prompt in [1, 2047, 2048, 9899, 37_498, 128_351, 1_039_947] {
            var capacity = 0
            var tokens = 0
            while tokens < prompt {
                let width = min(2048, prompt - tokens)
                capacity = grow(capacity, tokens + width)
                tokens += width
                check(capacity, tokens, "prompt \(prompt) at \(tokens)")
            }
            for _ in 0 ..< 300 {  // decode
                capacity = grow(capacity, tokens + 1)
                tokens += 1
                check(capacity, tokens, "decode at \(tokens)")
            }
            for window in [2, 5, 16, 16, 9] {  // MTP verify, rollback to 1 accepted
                capacity = grow(capacity, tokens + window)
                check(capacity, tokens + window, "verify at \(tokens)")
                let retained = capacity  // a trimmed view keeps this buffer
                tokens += 1
                capacity = tokens  // the trim's view
                capacity = grow(capacity, tokens + window)
                check(retained, tokens, "retained after rollback at \(tokens)")
                check(capacity, tokens + window, "regrown at \(tokens)")
            }
            // A prefix-cache restore at the exact length, then appends.
            capacity = grow(tokens, tokens + 1)
            check(capacity, tokens + 1, "after restore at \(tokens)")
        }
        // The dense cohort bank: rows below the QSA budget share one capacity.
        for longest in [1, 1000, 2047, 2048 + 16] {
            let bank = grow(0, longest)
            for row in [1, 17, longest] { check(bank, row, "cohort bank, row \(row)") }
        }
        // A3B's rate: ten QSA layers of 256 (keys) + 12 (positions) + 64 (pooled) B.
        XCTAssertEqual(
            10 * (256 + 12 + 64) * Qwen4ExpQSAStateDeclaration.tightAllocationCount, 13_280)
        XCTAssertEqual(10 * (256 + 12 + 64) * Qwen4ExpQSAStateDeclaration.allocationCount, 26_560)
    }

    /// Prompt chunks past the budget, decode steps and a four-row window on
    /// paged KV: after every call each QSA layer's raw keys cost exactly the
    /// declared bytes a token of their capacity, positions and the pooled
    /// bank at most theirs, and the capacity stays within the envelope's
    /// 2 × (tokens + one growth step). Three-plane positions (a multimodal
    /// history) cost the declared 12 B a token.
    func testTheStoredStateFitsTheDeclaration() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        let model = model(modelType: "qwen4_moe_text", dtype: .bfloat16)
        let declared = try perLayer(model.cbv2TargetAuxiliaryAllocationSpecs)
        let ratio = model.configuration.indexerCompressRatio
        let backend = try PagedKVBackend(
            layerKinds: model.cbv2LayerKinds,
            config: .init(
                capacityBytes: 8 << 20, maxPrefillChunk: 32, nominalMaxSequenceLength: 128,
                segmentSizeBytes: 32768, layerDTypes: [.bfloat16, .bfloat16]))
        let rows = try backend.makeSequenceState(
            layerKinds: backend.layerKinds, promptLength: 0, maxLength: 128)
        let caches = backend.makeLayerCaches()
        for (cache, row) in zip(caches, rows) { cache.setRows([try XCTUnwrap(row)]) }
        defer {
            Stream.gpu.synchronize()
            for cache in caches { cache.setRows([]) }
            backend.release(rows)
        }
        let recurrent = try CBv2RecurrentRequestState(spec: model.cbv2RecurrentStateSpec)
        var calls: [[Int32]] = []
        var position = 0
        for width in [20, 22, 19, 1, 1, 4, 1] {
            calls.append((0 ..< width).map { Int32(1 + ((position + $0) * 7 + 3) % 61) })
            position += width
        }
        var tokens = 0
        var pooledSeen = false
        for call in calls {
            let transaction = try recurrent.bind()
            let hidden = model.model.cbv2ForwardResidual(
                MLXArray(call, [1, call.count]), caches: caches, recurrentState: [transaction])
            let state = try transaction.evaluate()
            eval([hidden] + state + caches.flatMap { $0.innerState() })
            try transaction.commit()
            tokens += call.count
            for (layer, cache) in caches.enumerated() {
                let keys = try XCTUnwrap(cache.qwen4IndexKeys, "layer \(layer)")
                let positions = try XCTUnwrap(cache.qwen4IndexPositionIds, "layer \(layer)")
                eval(keys, positions)
                let capacity = keys.dim(1)
                XCTAssertGreaterThanOrEqual(capacity, tokens)
                XCTAssertLessThanOrEqual(
                    capacity, Self.declaredRows(tokens), "the tight envelope's bound")
                XCTAssertEqual(keys.nbytes, capacity * declared[0], "raw keys, layer \(layer)")
                XCTAssertLessThanOrEqual(
                    positions.nbytes, positions.dim(-1) * declared[1], "positions, layer \(layer)")
                if let pooled = cache.qwen4PooledIndexKeys {
                    eval(pooled)
                    pooledSeen = true
                    XCTAssertLessThanOrEqual(
                        pooled.nbytes, pooled.dim(1) * ratio * declared[2], "pooled, layer \(layer)"
                    )
                }
            }
        }
        XCTAssertTrue(pooledSeen, "the prompt chunks past the budget pooled their blocks")

        let planes = Qwen4ExpIndexCapacity.appendPositions(
            buffer: nil, offset: 0,
            rows: broadcast(
                MLXArray((0 ..< Int32(40)).map { $0 }).reshaped([1, 1, 40]), to: [3, 1, 40]
            ).asType(.int32))
        eval(planes)
        XCTAssertEqual(planes.nbytes, planes.dim(-1) * declared[1], "three int32 planes")
    }
}
