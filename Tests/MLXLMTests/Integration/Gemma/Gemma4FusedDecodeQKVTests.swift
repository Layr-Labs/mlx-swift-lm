import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

private struct EnableFusedDecodeQKV: SuiteTrait, TestScoping {
    func provideScope(
        for test: Test, testCase: Test.Case?, performing function: @Sendable () async throws -> Void
    ) async throws {
        try await Gemma4FusedNorms.$enabledOverride.withValue(true) {
            try await Gemma4FusedDecodeQKV.$enabledOverride.withValue(true, operation: function)
        }
    }
}

/// `Gemma4FusedDecodeQKV` writes the bits of the separate q/k/v projections and
/// prologue on Gemma 4 26B's attention geometry (hidden 2816, 8-bit group 64).
@Suite("Gemma 4 fused decode q/k/v", .tags(.kernel), .serialized, EnableFusedDecodeQKV())
struct Gemma4FusedDecodeQKVTests {
    private static let eps: Float = 1e-6
    private static let hidden = 2816

    /// Sliding layers own their values; global layers reuse the raw keys.
    private struct Geometry: CustomStringConvertible {
        let queryHeads: Int
        let keyValueHeads: Int
        let headDim: Int
        let valuesAreKeys: Bool

        var rows: [Int] {
            let keys = keyValueHeads * headDim
            return [queryHeads * headDim, keys] + (valuesAreKeys ? [] : [keys])
        }
        var description: String { valuesAreKeys ? "global" : "sliding" }
    }

    private static let sliding = Geometry(
        queryHeads: 16, keyValueHeads: 8, headDim: 256, valuesAreKeys: false)
    private static let global = Geometry(
        queryHeads: 16, keyValueHeads: 2, headDim: 512, valuesAreKeys: true)

    /// Bits are promised only where the fused prologue runs and the MLX routes
    /// were checked; elsewhere the plan is nil and today's path runs.
    private var verified: Bool {
        Device.defaultDevice().deviceType == .gpu
            && ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family())
            && Gemma4FusedNorms.verifiedFamilies.contains(AffineQuantizedVectors.family())
            && Gemma4FusedDecodeQKV.verifiedFamilies.contains(AffineQuantizedVectors.family())
    }

    private func random(_ shape: [Int], _ seed: UInt64, _ dtype: DType, scale: Float = 1)
        -> MLXArray
    {
        let x = (MLXRandom.normal(shape, key: MLXRandom.key(seed)) * scale).asType(dtype)
        eval(x)
        return x
    }

    private func weight(_ width: Int, _ seed: UInt64, _ dtype: DType) -> MLXArray {
        let w = (MLXRandom.normal([width], key: MLXRandom.key(seed)) / 4 + 1).asType(dtype)
        eval(w)
        return w
    }

    private func bytes(_ x: MLXArray) -> Data {
        eval(x)
        return x.asData(access: .copy).data
    }

    private func expectExact(
        _ actual: MLXArray, _ expected: MLXArray, _ comment: Comment? = nil
    ) {
        #expect(actual.shape == expected.shape, comment)
        #expect(actual.dtype == expected.dtype, comment)
        #expect(bytes(actual) == bytes(expected), comment)
    }

    /// A stock affine projection of random bf16 weights, group 64.
    private func projection(_ rows: Int, seed: UInt64, bits: Int = 8) -> QuantizedLinear {
        let w = random([rows, Self.hidden], seed, .bfloat16, scale: 0.05)
        let layer = QuantizedLinear(weight: w, bias: nil, groupSize: 64, bits: bits)
        eval(layer)
        return layer
    }

    private func projections(_ geometry: Geometry, seed: UInt64) -> [QuantizedLinear] {
        geometry.rows.enumerated().map { projection($1, seed: seed + UInt64($0)) }
    }

    private static func route(_ scoped: Bool) -> Gemma4FusedDecodeQKV.Route {
        scoped ? .scoped : .unscoped
    }

    private func columns(_ x: MLXArray, _ widths: [Int]) -> [MLXArray] {
        var start = 0
        return widths.map { width in
            defer { start += width }
            return x[0..., 0..., start ..< start + width]
        }
    }

    // MARK: - Projection

    /// The fused matmul's columns are the separate projections' bits: 2 to 7
    /// plain rows (`qmv_wide`), 2 to 8 rows in a batch-decode scope (`qmv`).
    @Test(arguments: [false, true])
    func projectionsKeepTheirBits(scoped: Bool) throws {
        guard verified else { return }
        for geometry in [Self.sliding, Self.global] {
            let linears = projections(geometry, seed: UInt64(31_000 + geometry.headDim))
            let batches = scoped ? Array(2 ... 8) : Array(Gemma4FusedDecodeQKV.unscopedRows)
            for batch in batches {
                let x = random([batch, 1, Self.hidden], UInt64(32_000 + batch), .bfloat16, scale: 4)
                try Gemma4BatchDecodeProjection.$active.withValue(scoped) {
                    let plan = try #require(
                        Gemma4FusedDecodeQKV.plan(x, linears: linears, outputRows: geometry.rows),
                        "\(geometry) rows \(batch)")
                    #expect(plan.route == Self.route(scoped))
                    let fused = Gemma4FusedDecodeQKV.project(
                        x, Gemma4FusedDecodeQKV.Weights().packed(plan.sources), route: plan.route)
                    for (index, (linear, column)) in zip(linears, columns(fused, geometry.rows))
                        .enumerated()
                    {
                        expectExact(
                            column, Gemma4BatchDecodeProjection.linear(linear, x),
                            "\(geometry) rows \(batch) projection \(index)")
                    }
                }
            }
        }
    }

    // MARK: - Prologue

    /// A proportional rotation as Gemma 4's global layers build it.
    private static func proportional(_ dims: Int, partial: Float) -> MLXArray {
        let rope = ProportionalRoPE(
            dims: dims, traditional: false, base: 1_000_000,
            scalingConfig: ["partial_rotary_factor": .float(partial)])
        let frequencies = rope.exactRotation!.frequencies
        eval(frequencies)
        return frequencies
    }

    /// `attentionPrologueFused` on one projection writes what
    /// `attentionPrologue` writes on its columns (K-eq-V: values are the keys).
    @Test func fusedPrologueWritesTheSeparateBits() throws {
        guard verified else { return }
        for dtype in [DType.bfloat16, .float16, .float32] {
            for geometry in [Self.sliding, Self.global] {
                let dims = geometry.headDim
                let rotation = try #require(
                    Gemma4FusedNorms.RotationCache().rotation(
                        headDim: dims, base: geometry.valuesAreKeys ? nil : 10_000,
                        frequencies: geometry.valuesAreKeys
                            ? Self.proportional(dims, partial: 0.25) : nil,
                        dtype: dtype))
                for batch in [2, 3, 4, 7, 8] {
                    let seed = UInt64(33_000 + batch * 10 + dims)
                    let projected = random(
                        [batch, 1, geometry.rows.reduce(0, +)], seed, dtype, scale: 4)
                    let parts = columns(projected, geometry.rows)
                    let wq = weight(dims, seed + 1, dtype)
                    let wk = weight(dims, seed + 2, dtype)
                    let offsets = MLXArray(
                        (0 ..< batch).map { Int32(($0 * 104_729 + Int(seed) * 7_919) % 300_000) })
                    let expected = Gemma4FusedNorms.attentionPrologue(
                        queries: parts[0], keys: parts[1],
                        values: geometry.valuesAreKeys ? parts[1] : parts[2],
                        queryHeads: geometry.queryHeads, keyValueHeads: geometry.keyValueHeads,
                        headDim: dims, queryWeight: wq, keyWeight: wk, offsets: offsets,
                        rotation: rotation, eps: Self.eps)
                    let fused = Gemma4FusedNorms.attentionPrologueFused(
                        projected: projected, queryHeads: geometry.queryHeads,
                        keyValueHeads: geometry.keyValueHeads, headDim: dims,
                        valuesAreKeys: geometry.valuesAreKeys, queryWeight: wq, keyWeight: wk,
                        offsets: offsets, rotation: rotation, eps: Self.eps)
                    let label: Comment = "\(geometry) \(dtype) rows \(batch)"
                    expectExact(fused.queries, expected.queries, label)
                    expectExact(fused.keys, expected.keys, label)
                    expectExact(fused.values, expected.values, label)
                }
            }
        }
    }

    // MARK: - Attention layer

    /// Records what the attention hands the paged cache.
    private final class RecordingCache: CBv2AttendingLayerCache, KVCache {
        let layerIndex: Int
        let kind: CBv2LayerKind
        let positionOffsets: MLXArray
        var recorded: [MLXArray] = []
        private let legacy = KVCacheSimple()

        var offset: Int { legacy.offset }
        var maxSize: Int? { legacy.maxSize }
        func innerState() -> [MLXArray] { legacy.innerState() }
        func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
            legacy.update(keys: keys, values: values)
        }
        var state: [MLXArray] {
            get { legacy.state }
            set { legacy.state = newValue }
        }
        var metaState: [String] {
            get { legacy.metaState }
            set { legacy.metaState = newValue }
        }
        var isTrimmable: Bool { legacy.isTrimmable }
        @discardableResult func trim(_ n: Int) -> Int { legacy.trim(n) }
        func makeMask(n: Int, windowSize: Int?, returnArray: Bool)
            -> MLXFast.ScaledDotProductAttentionMaskMode
        {
            legacy.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
        }
        func copy() -> any KVCache { legacy.copy() }

        init(layerIndex: Int, kind: CBv2LayerKind, offsets: MLXArray) {
            self.layerIndex = layerIndex
            self.kind = kind
            self.positionOffsets = offsets
        }

        var rows: [CBv2SequenceKV] { [] }
        func setRows(_ rows: [CBv2SequenceKV]) {}

        func updateAndAttend(
            queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, sinks: MLXArray?
        ) -> MLXArray {
            recorded = [queries, keys, values]
            // Something of the attention's shape that depends on all three.
            let keySum = keys.sum(axis: 2, keepDims: true)
            let valueSum = values.sum(axis: 2, keepDims: true)
            let repeats = queries.dim(1) / keys.dim(1)
            return queries
                + MLX.repeated(keySum + valueSum, count: repeats, axis: 1).asType(queries.dtype)
        }

        func attendBorrowing(
            source: CBv2AttendingLayerCache, queries: MLXArray, scale: Float, sinks: MLXArray?
        ) -> MLXArray { queries }
    }

    /// Gemma 4 26B's attention: a sliding layer and a global K-eq-V layer.
    private func configuration() throws -> Gemma4TextConfiguration {
        try JSONDecoder().decode(
            Gemma4TextConfiguration.self,
            from: Data(
                """
                {
                    "model_type": "gemma4_text", "vocab_size": 64,
                    "hidden_size": 2816, "intermediate_size": 256,
                    "num_hidden_layers": 2, "num_attention_heads": 16,
                    "num_key_value_heads": 8, "num_global_key_value_heads": 2,
                    "head_dim": 256, "global_head_dim": 512, "attention_k_eq_v": true,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "num_kv_shared_layers": 0, "sliding_window": 16, "rms_norm_eps": 1e-6,
                    "rope_parameters": {
                        "sliding_attention": {"rope_theta": 10000.0},
                        "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25}
                    },
                    "final_logit_softcapping": 30.0, "tie_word_embeddings": true,
                    "enable_moe_block": false,
                    "hidden_size_per_layer_input": 0, "vocab_size_per_layer_input": 0
                }
                """.utf8))
    }

    /// Random bf16 weights (norm weights near one), then 8-bit group-64 projections.
    private func quantizedAttention(layer: Int, seed: UInt64) throws -> Gemma4Attention {
        let attention = Gemma4Attention(try configuration(), layerIdx: layer)
        var weights = [String: MLXArray]()
        for (index, (name, parameter)) in attention.parameters().flattened().sorted(by: {
            $0.0 < $1.0
        }).enumerated() {
            let key = MLXRandom.key(seed + UInt64(index))
            let scale: Float = parameter.ndim < 2 ? 8 : 16
            let base: Float = parameter.ndim < 2 ? 1 : 0
            weights[name] = (MLXRandom.normal(parameter.shape, key: key) / scale + base)
                .asType(.bfloat16)
        }
        try attention.update(parameters: .unflattened(weights), verify: .all)
        attention.train(false)
        quantize(model: attention, groupSize: 64, bits: 8, mode: .affine)
        eval(attention)
        let heads = (attention.nHeads, attention.nKvHeads, attention.effectiveHeadDim)
        #expect(layer == 0 ? heads == (16, 8, 256) : heads == (16, 2, 512))
        #expect(attention.useKeqV == (layer == 1))
        return attention
    }

    private func run(
        _ attention: Gemma4Attention, _ x: MLXArray, offsets: MLXArray, fused: Bool
    ) -> (MLXArray, [MLXArray]) {
        Gemma4FusedDecodeQKV.$enabledOverride.withValue(fused) {
            let cache = RecordingCache(
                layerIndex: attention.layerIdx,
                kind: CBv2LayerKind(
                    attention: .full, headDim: attention.effectiveHeadDim,
                    kvHeads: attention.nKvHeads, queryHeads: attention.nHeads),
                offsets: offsets)
            let (out, _, _) = attention(x, cache: cache)
            return (out, cache.recorded)
        }
    }

    /// The paged cache receives the same queries, keys and values, and the
    /// layer returns the same output, with and without the switch: 2 to 7
    /// plain rows and 2 to 8 rows in a batch-decode scope.
    @Test(arguments: [0, 1])
    func attentionKeepsItsBits(layer: Int) throws {
        guard verified else { return }
        let attention = try quantizedAttention(layer: layer, seed: UInt64(34_000 + layer * 100))
        for scoped in [false, true] {
            let batches = scoped ? Array(2 ... 8) : Array(Gemma4FusedDecodeQKV.unscopedRows)
            for batch in batches {
                let x = random([batch, 1, Self.hidden], UInt64(34_500 + batch), .bfloat16, scale: 4)
                let offsets = MLXArray((0 ..< batch).map { Int32(17 + $0 * 40_003) })
                try Gemma4BatchDecodeProjection.$active.withValue(scoped) {
                    let label: Comment = "layer \(layer) scoped \(scoped) rows \(batch)"
                    let plan = try #require(attention.fusedDecodeQKVPlan(x), label)
                    #expect(plan.route == Self.route(scoped), label)
                    let (expected, expectedRecorded) = run(
                        attention, x, offsets: offsets, fused: false)
                    let (out, recorded) = run(attention, x, offsets: offsets, fused: true)
                    #expect(attention.fusedDecodeWeights.isPrepared, label)
                    expectExact(out, expected, label)
                    #expect(recorded.count == 3 && expectedRecorded.count == 3, label)
                    for (a, b) in zip(recorded, expectedRecorded) { expectExact(a, b, label) }
                }
            }
        }
    }

    /// Replacing a projection or updating its arrays drops the fused weights,
    /// and the next step builds them from the new ones.
    @Test func updatesDropTheFusedWeights() throws {
        guard verified else { return }
        let attention = try quantizedAttention(layer: 0, seed: 35_000)
        let x = random([2, 1, Self.hidden], 35_100, .bfloat16, scale: 4)
        let offsets = MLXArray([Int32(5), 900])
        func check(_ label: Comment) {
            let (expected, _) = run(attention, x, offsets: offsets, fused: false)
            let (out, _) = run(attention, x, offsets: offsets, fused: true)
            #expect(attention.fusedDecodeWeights.isPrepared, label)
            expectExact(out, expected, label)
        }
        check("initial")
        let values = projection(attention.nKvHeads * attention.effectiveHeadDim, seed: 35_200)
        attention.update(modules: ModuleChildren.unflattened([("v_proj", values as Module)]))
        #expect(!attention.fusedDecodeWeights.isPrepared)
        check("module replaced")
        let other = projection(attention.nHeads * attention.effectiveHeadDim, seed: 35_300)
        let otherBiases = try #require(other.biases)
        try attention.update(
            parameters: .unflattened([
                "q_proj.weight": other.weight, "q_proj.scales": other.scales,
                "q_proj.biases": otherBiases,
            ]), verify: [])
        #expect(!attention.fusedDecodeWeights.isPrepared)
        check("parameters updated")
    }

    // MARK: - Declines

    private final class CustomQuantized: QuantizedLinear {}

    /// Where one matmul is not shown to keep the bits, there is no plan.
    @Test func declinesOutsideItsShapes() throws {
        let rows = Self.sliding.rows
        let linears: [Linear] = projections(Self.sliding, seed: 36_000)
        func plan(
            _ shape: [Int], dtype: DType = .bfloat16, scoped: Bool = false, enabled: Bool = true,
            _ sources: [Linear]? = nil
        ) -> Gemma4FusedDecodeQKV.Plan? {
            let x = MLXArray.zeros(shape, dtype: dtype)
            return Gemma4FusedDecodeQKV.$enabledOverride.withValue(enabled) {
                Gemma4BatchDecodeProjection.$active.withValue(scoped) {
                    Gemma4FusedDecodeQKV.plan(x, linears: sources ?? linears, outputRows: rows)
                }
            }
        }
        let decode = [2, 1, Self.hidden]
        if verified {
            #expect(plan(decode)?.route == .unscoped)
            #expect(plan([7, 1, Self.hidden])?.route == .unscoped)
            #expect(plan([8, 1, Self.hidden], scoped: true)?.route == .scoped)
        } else {
            #expect(plan(decode)?.route == nil)
        }
        #expect(plan(decode, enabled: false)?.route == nil)
        // One row, a prompt chunk, 8 plain rows (MLX's split-K NAX), 9 scoped rows.
        #expect(plan([1, 1, Self.hidden])?.route == nil)
        #expect(plan([2, 2, Self.hidden])?.route == nil)
        #expect(plan([8, 1, Self.hidden])?.route == nil)
        #expect(plan([9, 1, Self.hidden], scoped: true)?.route == nil)
        // Constants in another dtype than the input (a cast in one path).
        #expect(plan(decode, dtype: .float32)?.route == nil)
        let query = try #require(linears[0] as? QuantizedLinear)
        let subclass = CustomQuantized(
            weight: query.weight, scales: query.scales, biases: query.biases,
            groupSize: query.groupSize, bits: query.bits)
        let biased = QuantizedLinear(
            weight: query.weight, bias: MLXArray.zeros([rows[0]], dtype: .bfloat16),
            scales: query.scales, biases: query.biases, groupSize: query.groupSize,
            bits: query.bits)
        let fourBit = projection(rows[2], seed: 36_100, bits: 4)
        #expect(plan(decode, [subclass, linears[1], linears[2]])?.route == nil)
        #expect(plan(decode, [biased, linears[1], linears[2]])?.route == nil)
        #expect(plan(decode, [linears[0], linears[1], fourBit])?.route == nil)
    }
}
