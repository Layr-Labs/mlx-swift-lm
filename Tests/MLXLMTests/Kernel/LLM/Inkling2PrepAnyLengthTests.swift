// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

/// `DARKBLOOM_INKLING2_PREP_ANY_LENGTH`: a prompt's prepared projections have the same bits
/// whether its length is compiled in or read from the input's shape.
/// `INKLING2_PREP_WEIGHTS=<model folder>` compares every layer of the real weights over the
/// full list of lengths (minutes).
extension KernelTests {
    @Suite(.serialized)
    struct Inkling2PrepAnyLengthTests {
        typealias Fusion = Inkling2ProjectionFusion
        typealias Stubs = Inkling2DecodeCodecsAndPaged8Tests

        static let heads = 24
        static let kvHeads = 8
        static let headDim = 128
        static let relative = 16
        static let hidden = 2304
        static let channels = kvHeads * headDim
        static let threshold = Float(22.627416997969522)

        struct Layer {
            let isFull: Bool
            let queryClip: Inkling2ScaledL2Clip
            let relativeClip: Inkling2ScaledL2Clip
            let key: Module
            let value: Module
            /// Query, relative, sink, key and value projections; nil draws their products.
            let projections: [MLXArray]?
        }

        static func layer(
            isFull: Bool, dynamic: Bool, scale: (String, [Int]) -> MLXArray,
            projections: [MLXArray]? = nil
        ) throws -> Layer {
            func load<M: Module>(_ module: M, _ values: [(String, MLXArray)]) throws -> M {
                try module.update(parameters: ModuleParameters.unflattened(values), verify: [.all])
                return module
            }
            func convolution(_ name: String) throws -> Module {
                if dynamic {
                    return try load(
                        Inkling2DynamicShortConvolution(
                            channels: channels, inputDimensions: hidden, heads: kvHeads, kernel: 4),
                        [
                            ("static_w", scale("\(name).static_w", [4, channels])),
                            ("weight_proj", scale("\(name).weight_proj", [kvHeads * 4, hidden])),
                        ])
                }
                return try load(
                    Inkling2ShortConvolution(channels: channels, kernel: 4),
                    [("weight", scale("\(name).weight", [channels, 1, 4]))])
            }
            return Layer(
                isFull: isFull,
                queryClip: try load(
                    Inkling2ScaledL2Clip(heads: heads, dimensions: headDim, threshold: threshold),
                    [("scale", scale("q_l2_clip.scale", [heads, headDim]))]),
                relativeClip: try load(
                    Inkling2ScaledL2Clip(heads: heads, dimensions: relative, threshold: 8),
                    [("scale", scale("rel_l2_clip.scale", [heads, relative]))]),
                key: try convolution("k_sconv"), value: try convolution("v_sconv"),
                projections: projections)
        }

        static func drawnLayers() throws -> [Layer] {
            var seed: UInt64 = 1224
            return try [(false, false), (true, true), (true, false), (false, true)].map {
                isFull, dynamic in
                try layer(isFull: isFull, dynamic: dynamic) { name, shape in
                    seed += 1
                    let x = MLXRandom.normal(shape, key: MLXRandom.key(seed))
                    return (name.contains("clip") ? x * 0.2 + 1 : x * 0.05).asType(.bfloat16)
                }
            }
        }

        static func realLayers(_ folder: String) throws -> [Layer] {
            let url = URL(fileURLWithPath: folder)
            let arrays = try loadArrays(
                url: url.appendingPathComponent("model-00001-of-00001.safetensors"))
            let json = try #require(
                try JSONSerialization.jsonObject(
                    with: Data(contentsOf: url.appendingPathComponent("config.json")))
                    as? [String: Any])
            let text = try #require(json["text_config"] as? [String: Any])
            let local = Set(try #require(text["local_layer_ids"] as? [Int]))
            return try (0 ..< 24).map { index in
                let prefix = "model.llm.layers.\(index).attn."
                func weight(_ name: String) throws -> MLXArray {
                    try #require(arrays[prefix + name], "\(prefix + name)")
                }
                let projections = try [
                    "wq_du.weight", "wr_du.weight", "attn_sink_proj.weight", "wk_dv.weight",
                    "wv_dv.weight",
                ].map(weight)
                return try layer(
                    isFull: !local.contains(index),
                    dynamic: arrays[prefix + "k_sconv.static_w"] != nil,
                    scale: { name, _ in arrays[prefix + name]! }, projections: projections)
            }
        }

        /// The engine's own step state over one row, `slot` 0 carrying `history` when given.
        static func configuration() throws -> Inkling2TextConfiguration {
            try SyntheticModel.configuration(
                Inkling2Configuration.self,
                [
                    "model_type": "inkling2_loop", "eos_token_id": 3,
                    "text_config": [
                        "model_type": "inkling2_loop_text", "hidden_size": hidden,
                        "num_hidden_layers": 2, "vocab_size": 128, "unpadded_vocab_size": 128,
                        "num_attention_heads": heads, "num_key_value_heads": kvHeads,
                        "head_dim": headDim, "d_rel": relative, "rel_extent": 1024,
                        "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
                        "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
                        "local_layer_ids": [0], "sconv_kernel_size": 4,
                        "final_logit_softcapping": 30.0, "sliding_window_size": 1024,
                        "n_layers_per_attn_res_block": 1, "n_routed_experts": 16,
                        "num_experts_per_tok": 8, "n_shared_experts": 0, "intermediate_size": 1152,
                        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
                        "loop_config": [
                            "core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": 64,
                            "is_varloop": false,
                        ],
                    ] as [String: Any],
                ]
            ).text
        }

        static func engineState(_ length: Int, offset: Int, history: MLXArray?) throws
            -> Inkling2EngineStepState
        {
            let text = try configuration()
            let request = try CBv2RecurrentRequestState(
                spec: text.cbv2RecurrentStateSpec(activationDType: .bfloat16))
            if let history {
                let first = try request.bind()
                for slot in text.slotLayers.indices {
                    try first.stage(
                        modelLayerIndex: slot, conv: history,
                        ssm: MLXArray.zeros([1, 3, 2 * hidden], dtype: .bfloat16))
                }
                eval(try first.evaluate())
                try first.commit()
            }
            let row = Stubs.StubSequenceKV(offset: offset)
            return Inkling2EngineStepState(
                configuration: text,
                caches: text.cbv2LayerKinds.enumerated().map {
                    Stubs.StubAttendingLayerCache(
                        layerIndex: $0.offset, kind: $0.element, rows: [row])
                },
                kvCaches: [], pagedCaches: nil, recurrentState: [try request.bind()],
                length: length, positionIds: nil, core: Inkling2KernelAttentionCore(),
                dtype: .bfloat16)
        }

        static func prepare(
            _ layer: Layer, _ x: MLXArray, _ products: [MLXArray], positions: MLXArray,
            state: Inkling2StepState, anyLength: Bool
        ) throws -> [MLXArray] {
            let out = try #require(
                Fusion.$anyLengthOverride.withValue(anyLength) {
                    Fusion.$override.withValue(true) {
                        Inkling2StageFusion.$override.withValue(true) {
                            Fusion.prepareAll(
                                queryProducts: products[0], queryClip: layer.queryClip,
                                relativeProducts: products[1], relativeClip: layer.relativeClip,
                                sinkProducts: products[2], keyConvolution: layer.key,
                                keyProducts: products[3], keyInput: x, keyProjected: nil,
                                qkThreshold: threshold, valueConvolution: layer.value,
                                valueProducts: products[4], valueInput: x, valueProjected: nil,
                                eps: 1e-6, kvHeads: kvHeads,
                                logScale: layer.isFull
                                    ? .positions(positions, floor: 8192, alpha: 0.1) : .none,
                                slot: 0, state: state)
                        }
                    }
                })
            return [out.queries, out.relativeStates, out.sinks, out.keys, out.values]
        }

        static func differing(_ a: [MLXArray], _ b: [MLXArray]) -> MLXArray {
            precondition(a.map(\.shape) == b.map(\.shape) && a.map(\.dtype) == b.map(\.dtype))
            return zip(a, b).map {
                (contiguous($0).view(dtype: .uint16) .!= contiguous($1).view(dtype: .uint16)).sum()
            }.reduce(MLXArray(Int32(0)), +)
        }

        /// Compares both ways over 1 to 4 requests at once, with and without history, and over
        /// the engine's packed history for one request of more than 16 rows.
        static func compare(_ layers: [Layer], _ lengths: [Int]) throws -> (
            values: Int, differing: Int
        ) {
            var values = 0
            var wrong = 0
            for length in lengths {
                for (index, layer) in layers.enumerated() {
                    let seed = UInt64(length * 100 + index)
                    func normal(_ shape: [Int], _ n: UInt64) -> MLXArray {
                        MLXRandom.normal(shape, key: MLXRandom.key(seed &* 16 &+ n))
                    }
                    var x = normal([4, length, hidden], 0)
                    // A zero row and a large one reach both sides of the clips.
                    x[0, 0] = MLXArray.zeros([hidden])
                    x[0, length - 1] = x[0, length - 1] * 50
                    let input = x.asType(.bfloat16)
                    let products: [MLXArray] =
                        if let projections = layer.projections {
                            projections.map { matmul(input, $0.T) }
                        } else {
                            [heads * headDim, heads * relative, heads, channels, channels]
                                .enumerated().map {
                                    (normal([4, length, $0.element], UInt64($0.offset + 1)) * 2)
                                        .asType(.bfloat16)
                                }
                        }
                    let history = (normal([4, 3, 2 * channels], 9) * 0.5).asType(.bfloat16)
                    let positions = MLXArray(
                        (0 ..< 4).flatMap { row in
                            (0 ..< length).map { Int32(row * 9_000 + 100 * index + $0) }
                        }, [4, length])
                    eval(products + [input, history, positions])
                    var counts: [MLXArray] = []
                    func check(_ run: (Bool) throws -> [MLXArray]) throws {
                        let (old, new) = (try run(false), try run(true))
                        values += old.reduce(0) { $0 + $1.size }
                        counts.append(differing(old, new))
                    }
                    for rows in 1 ... 4 {
                        for carried in [false, true] {
                            try check { anyLength in
                                let state = Inkling2ProjectionFusionTests.ConvState()
                                if carried {
                                    let halves = split(history[0 ..< rows], axis: -1)
                                    state.states[Inkling2ConvKind.key.rawValue] = contiguous(
                                        halves.0)
                                    state.states[Inkling2ConvKind.value.rawValue] = contiguous(
                                        halves.1)
                                }
                                let out = try prepare(
                                    layer, input[0 ..< rows], products.map { $0[0 ..< rows] },
                                    positions: positions[0 ..< rows], state: state,
                                    anyLength: anyLength)
                                return out + [
                                    state.states[Inkling2ConvKind.key.rawValue]!,
                                    state.states[Inkling2ConvKind.value.rawValue]!,
                                ]
                            }
                        }
                    }
                    if length > 16 {
                        for carried in [false, true] {
                            try check { anyLength in
                                let state = try engineState(
                                    length, offset: 100 * index,
                                    history: carried ? contiguous(history[0 ..< 1]) : nil)
                                #expect(state.allowsPackedPrefillKV)
                                let out = try Inkling2PrefillStep.$active.withValue(true) {
                                    try prepare(
                                        layer, input[0 ..< 1], products.map { $0[0 ..< 1] },
                                        positions: state.positions, state: state,
                                        anyLength: anyLength)
                                }
                                return out + [try #require(state.packedPrefillKV).conv]
                            }
                        }
                    }
                    let bad = counts.reduce(MLXArray(Int32(0)), +).item(Int.self)
                    if bad != 0 {
                        print("PREP length \(length) layer \(index): \(bad) values differ")
                    }
                    wrong += bad
                }
                // Each length left compiled programs and buffers behind.
                Memory.clearCache()
            }
            return (values, wrong)
        }

        /// 9 to 128, the edges around the grid and window sizes, and 100 drawn ones.
        static let lengths: [Int] = {
            var all = Set(9 ... 128)
            for edge in [256, 512, 896, 1024, 1536] { all.formUnion(edge - 1 ... edge + 1) }
            all.formUnion([749, 2047, 2048])
            var state: UInt64 = 1224
            var drawn = Set<Int>()
            while drawn.count < 100 {
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                let length = 129 + Int((state >> 33) % 1918)
                if !all.contains(length) { drawn.insert(length) }
            }
            return all.union(drawn).sorted()
        }()

        @Test func everyLengthKeepsTheBits() throws {
            let short = [9, 15, 16, 17, 21, 22, 40, 129, 749, 1023, 1025, 2047, 2048]
            let result = try Self.compare(Self.drawnLayers(), short)
            #expect(result.differing == 0)
            #expect(result.values > 0)
        }

        /// Up to `fixedLengthRows` rows keep the compiled-in counts, so decode is untouched;
        /// above, both the plain and the packed way launch the one program for every length.
        @Test func onlyLongerStepsReadTheirLength() throws {
            _ = try Self.compare([Self.drawnLayers()[0]], [6, 7, 8, 11, 43])
            for rows in [6, 7, 8] { #expect(Fusion.launches.kinds(rows: rows) == [4]) }
            #expect(Fusion.launches.kinds(rows: 11) == [4, 6])
            #expect(Fusion.launches.kinds(rows: 43) == [4, 5, 6, 7])
        }

        @Test(.enabled(if: ProcessInfo.processInfo.environment["INKLING2_PREP_WEIGHTS"] != nil))
        func realWeightsKeepTheBits() throws {
            let folder = try #require(
                ProcessInfo.processInfo.environment["INKLING2_PREP_WEIGHTS"])
            let layers = try Self.realLayers(folder)
            #expect(layers.count == 24)
            #expect(layers.filter(\.isFull).count == 4)
            let result = try Self.compare(layers, Self.lengths)
            print(
                "PREP REAL WEIGHTS: \(layers.count) layers (\(layers.filter { $0.key is Inkling2DynamicShortConvolution }.count) dynamic), \(Self.lengths.count) lengths from \(Self.lengths.first!) to \(Self.lengths.last!), 1 to 4 requests, \(result.values) values compared, \(result.differing) differ, MLX_ENABLE_TF32=\(ProcessInfo.processInfo.environment["MLX_ENABLE_TF32"] ?? "not set")"
            )
            #expect(result.differing == 0)
        }
    }
}
