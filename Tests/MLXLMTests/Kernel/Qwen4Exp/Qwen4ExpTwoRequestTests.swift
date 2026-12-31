// Copyright © 2026 Eigen Labs.
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    /// What two requests in one step take over from the one-request path.
    @Suite(.serialized)
    struct Qwen4ExpTwoRequestTests {
        /// Finer key blocks only split the work: every score keeps its bits.
        @Test(arguments: [8, 16])
        func finerKeyBlocksKeepEveryScore(blocks: Int) {
            for rows in 2 ... 4 {
                for tokens in 1 ... 4 {
                    // Tails of every length within a block of 32.
                    let counts = (0 ..< rows).map { 513 + 37 * tokens + 211 * $0 }
                    let queries = (0 ..< rows).map {
                        MLXRandom.normal([1, tokens, 4, 128], key: MLXRandom.key(UInt64(100 + $0)))
                            .asType(.bfloat16)
                    }
                    let keys = counts.enumerated().map {
                        MLXRandom.normal([1, $1, 128], key: MLXRandom.key(UInt64(200 + $0)))
                            .asType(.bfloat16)
                    }
                    let operands = Qwen4ExpBatchedSparseSelect.operands(
                        indexQueries: queries, pooled: keys, maskQOffsets: counts.map { 4 * $0 - 5 }
                    )
                    let one = Qwen4ExpWideSelect.scores(
                        operands, subtilesPerSimdgroup: 2, blocks: 32)
                    for spread in [1, 2] {
                        let fine = Qwen4ExpWideSelect.scores(
                            operands, subtilesPerSimdgroup: spread, blocks: blocks)
                        var at = 0
                        for count in counts {
                            let part = (0 ..< tokens).map { at + $0 }
                            for row in part {
                                let a = one[0, row, ..<count].view(dtype: .uint32)
                                let b = fine[0, row, ..<count].view(dtype: .uint32)
                                #expect((a .== b).all().item(Bool.self))
                            }
                            at += tokens
                        }
                    }
                }
            }
        }

        /// A request's drafts seed the rows that predict them; its last row has no seed.
        @Test func seedsBelongToTheRowsBefore() {
            let two = MLXArray([10, 11, 20, 21] as [Int32], [2, 2])
            #expect(Qwen4ExpTextModel.cohortSeeds(two).asArray(Int32.self) == [11, -1, 21, -1])
            let one = MLXArray([10, 20, 30] as [Int32], [3, 1])
            #expect(Qwen4ExpTextModel.cohortSeeds(one).asArray(Int32.self) == [-1, -1, -1])
        }

        @Test func onlySmallWindowsOfSeveralRequestsAreOneWindow() {
            Qwen4ExpMultirow.$oneWindowOverride.withValue(true) {
                #expect(Qwen4ExpMultirow.asOneWindow(rows: 2, width: 2))
                for (rows, width) in [(1, 4), (2, 1), (4, 1), (2, 3), (3, 2)] {
                    #expect(
                        Qwen4ExpMultirow.asOneWindow(rows: rows, width: width)
                            == (rows > 1 && width > 1
                                && Qwen4ExpMultirow.largerWindows.contains(rows * width)))
                }
            }
        }

        @Test func moreDraftsNeedLikelyFirstDrafts() {
            typealias Assistant = Qwen4ExpInlineMTPAssistant
            #expect(Assistant.cohortDepth([0.9, 0.5], second: 0.7, third: nil) == 2)
            #expect(Assistant.cohortDepth([0.9, 0.4], second: 0.7, third: nil) == 1)
            #expect(Assistant.cohortDepth([0.9, 0.3, 0.9], second: 0.7, third: 0.8) == 2)
            #expect(Assistant.cohortDepth([0.9, 0.6, 0.9], second: 0.7, third: 0.8) == 3)
            #expect(Assistant.cohortDepth([.nan, 1], second: 0.7, third: 0.8) == 1)
            #expect(Assistant.draftFloors(nil) == nil)
            #expect(Assistant.draftFloors("0") == nil)
            #expect(Assistant.draftFloors("0.6,0.5,0.4") == nil)
            #expect(Assistant.draftFloors("0.6") == [0.6])
            #expect(Assistant.draftFloors("0, 0.55") == [nil, 0.55])
        }

        /// The draft layer alone keeps its whole history longer; the target's budget stays.
        @Test func onlyTheDraftLayerKeepsAWholeHistory() throws {
            #expect(["2048", " 8192 "].map(Qwen4ExpDraftHistory.tokens) == [2_048, 8_192])
            #expect(
                [nil, "", "1", "1024", "8000", "65536", "on"].allSatisfy {
                    Qwen4ExpDraftHistory.tokens($0) == nil
                })
            let target = try Self.madeUpModel().configuration
            #expect(lightningMTPLayerConfiguration(target, denseTokens: nil).indexerBudget == 2_048)
            #expect(
                lightningMTPLayerConfiguration(target, denseTokens: 8_192).indexerBudget == 8_192)
            #expect(target.indexerBudget == 2_048)
        }

        /// Random weights in the served sizes and bits, prepared as a load prepares them.
        static func madeUpModel() throws -> Qwen4ExpTextModel {
            let object: [String: Any] = [
                "model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 4,
                "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                "linear_num_value_heads": 32, "linear_num_key_heads": 16,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "vocab_size": 8192,
                "max_position_embeddings": 1_048_576, "full_attention_interval": 4,
                "layer_types": ["linear", "linear", "linear", "full"].map { "\($0)_attention" },
                "hc_count": 4, "hc_lowrank": 256, "ple_layer_ids": [Int](), "ple_embed_dim": 2048,
                "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
                "indexer_budget": 2048, "indexer_compress_ratio": 4,
                "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512, "norm_topk_prob": true,
                "output_gate_type": "sigmoid", "rms_norm_eps": 1e-6, "tie_word_embeddings": false,
                "rope_parameters": [
                    "type": "default", "mrope_section": [11, 11, 10], "mrope_interleaved": true,
                    "rope_theta": 10_000_000, "partial_rotary_factor": 0.25,
                ] as [String: Any],
            ]
            MLXRandom.seed(31)
            let model = Qwen4ExpTextModel(
                try JSONDecoder().decode(
                    Qwen4ExpTextConfiguration.self,
                    from: try JSONSerialization.data(withJSONObject: object)))
            model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map { ($0.0, ($0.1 * 0.5).asType(.bfloat16)) }))
            quantize(model: model) {
                path, _ -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
                if path.hasSuffix(".mlp.gate") { return nil }
                if path.contains("switch_mlp") { return (64, 4, .affine) }
                if path.contains("shared_expert.") { return (128, 8, .affine) }
                return (64, path == "lm_head" ? 6 : 8, .affine)
            }
            for layer in model.model.layers { eval(layer) }
            eval(model)
            try model.prepare()
            return model
        }

        /// The final mixer of two to four requests with one to four tokens each as one window:
        /// each request keeps the bits of the group's old way, request by request, and of its own
        /// call alone, with the last block's injection still pending too.
        @Test(.enabled(if: Qwen4ExpHCPrefillNax.available))
        func finalMixerRowsKeepEveryRequestsBits() throws {
            typealias Support = Qwen4ExpKernelSupport
            typealias Final = Qwen4ExpFinalHCFused
            let model = try Self.madeUpModel()
            let mixer = model.model.hyperConnectionMixer
            #expect(Final.verifiedInject(for: mixer) != nil)
            let widths = Final.$rowsOverride.withValue(true) { Final.preCheckRows(mixer) }
            #expect(widths == Swift.Set(Final.rowWidths))
            func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
                a.shape == b.shape && Support.bitPatterns(a) == Support.bitPatterns(b)
            }
            for requests in 2 ... 4 {
                for tokens in 1 ... 4 {
                    for (probe, scale) in [Float(0.02), 1, 30].enumerated() {
                        let label = "\(requests) x \(tokens), scale \(scale)"
                        let seed = UInt64(1_000 * requests + 100 * tokens + 10 * probe)
                        func input(_ width: Int, _ salt: UInt64) -> MLXArray {
                            (MLXRandom.normal(
                                [requests, tokens, width], key: MLXRandom.key(seed + salt)) * scale)
                                .asType(.bfloat16)
                        }
                        let hyper = input(8192, 0)
                        let (branch, injection) = (input(2048, 1), input(4, 2))
                        let joint = Final.rowWidths.contains(requests * tokens) ? 1 : 0
                        let before = Final.servedRows
                        let on = Final.$rowsOverride.withValue(true) { mixer.mix(hyper) }
                        #expect(Final.servedRows == before + joint, "\(label)")
                        let off = Final.$rowsOverride.withValue(false) { mixer.mix(hyper) }
                        #expect(Final.servedRows == before + joint, "\(label)")
                        #expect(same(on, off), "\(label)")
                        let pending = Final.$rowsOverride.withValue(true) {
                            Final.applyRows(mixer, hyper, pending: (branch, injection))
                        }
                        #expect((pending != nil) == (joint == 1), "\(label)")
                        for request in 0 ..< requests {
                            let r = request ..< request + 1
                            #expect(same(on[r], mixer.mix(hyper[r])), "\(label), \(request)")
                            guard let pending else { continue }
                            let own = Qwen4ExpFusions.hyperInjection(
                                branch: branch[r], hyper: hyper[r], injection: injection[r])
                            #expect(same(pending.residual[r], own), "\(label), \(request)")
                            #expect(same(pending.mixed[r], mixer.mix(own)), "\(label), \(request)")
                        }
                    }
                }
            }
            Memory.clearCache()
        }

        /// Mixers, projections and experts of several requests run as one window give each
        /// request the bits it gets alone. With `COHORT_WINDOW_ROWS` larger windows too.
        @Test(.enabled(if: Qwen4ExpHCPrefillNax.available))
        func sharedWindowsKeepEveryRequestsBits() throws {
            typealias Support = Qwen4ExpKernelSupport
            let model = try Self.madeUpModel()
            func outputs(
                _ layer: Qwen4ExpDecoderLayer, _ hyper: MLXArray, _ branch: MLXArray,
                _ injection: MLXArray
            ) -> [(String, MLXArray)] {
                let (batch, width) = (branch.dim(0), branch.dim(1))
                let mixed = layer.attnHyperConnection(hyper)
                let injected = layer.mlpHyperConnection.injectThenProject(
                    branch: branch, hyper: hyper, injection: injection)
                var out = [
                    ("mixed", mixed.0), ("injection", mixed.2), ("hidden", injected.0),
                    ("injected mixed", injected.1), ("injected injection", injected.2),
                    ("experts", layer.routedMLP(branch)),
                ]
                if let gdn = layer.linearAttn {
                    let parts = gdn.projectInputs(branch, B: batch, S: width)
                    let wide = concatenated([branch, branch * Float16(-0.5)], axis: -1)
                        .asType(.bfloat16)
                    out += [
                        ("qkv", parts.0), ("z", parts.1), ("b", parts.2), ("a", parts.3),
                        ("out", Qwen4ExpAffineQMM.apply(gdn.outProj, wide, tile: true)),
                    ]
                }
                eval(out.map(\.1))
                return out
            }
            let shapes = [(2, 2), (2, 3), (3, 2), (2, 4), (4, 2), (3, 3), (3, 4)].filter {
                $0.0 * $0.1 == 4 || Qwen4ExpMultirow.largerWindows.contains($0.0 * $0.1)
            }
            for (requests, width) in shapes {
                let tokens = MLXArray.zeros([requests, width], dtype: .int32)
                for (index, layer) in model.model.layers.enumerated() {
                    let seed = UInt64(100 * requests + 10 * width + index)
                    let hyper = Support.input([requests, width, 8192], seed: seed)
                    let branch = Support.input([requests, width, 2048], seed: seed + 1)
                    let injection =
                        (sigmoid(Support.input([requests, width, 4], seed: seed + 2)) * 2)
                        .asType(.bfloat16)
                    let shared = Qwen4ExpMultirow.$oneWindowOverride.withValue(true) {
                        model.withVerifyWindow(tokens) {
                            if requests * width == 4 {
                                #expect(Qwen4ExpHCWindow.current?.tokens == 4)
                                #expect(Qwen4ExpVerifyTile8.window?.rows == 4)
                            }
                            return outputs(layer, hyper, branch, injection)
                        }
                    }
                    for row in 0 ..< requests {
                        let r = row ..< row + 1
                        let alone = model.withVerifyWindow(tokens[r]) {
                            outputs(layer, hyper[r], branch[r], injection[r])
                        }
                        for (a, b) in zip(shared, alone) {
                            #expect(
                                Support.bitPatterns(a.1[r]) == Support.bitPatterns(b.1),
                                "\(a.0), layer \(index), request \(row) of \(requests) x \(width)")
                        }
                    }
                }
            }
            Memory.clearCache()
        }

        #if DEBUG
        /// The rows of several requests, searched as one request's, give the full head's tokens.
        @Test(.enabled(if: Qwen4ExpHCPrefillNax.available))
        func screenedHeadPicksEveryRequestsTokens() throws {
            typealias Head = Qwen4ExpHeadRoundingTests
            let head = Head.madeUpHead()
            let limit = Head.limit
            let labels =
                [2, 3, 4].flatMap { rows in
                    ["", " f16", " fp16", " fp16+f16"].map { "plane head v3\($0) rows=\(rows)" }
                } + ["plane head pair8 nax vs 2x4"]
            let table = Qwen4ExpKernelTable(
                choices: Dictionary(uniqueKeysWithValues: labels.map { ($0, true) }), complete: true
            )
            let plane = Qwen4ExpPlaneHead()
            Qwen4ExpKernelTable.$override.withValue(table) {
                plane.prepare(head, limit: limit) {
                    Qwen4ExpMultirowHead.logits(head, $0, multiToken: true, tile: true)
                }
            }
            // Inputs along a row of the head, as a trained model's are: one clear winner each.
            let shapes = [(2, 2), (3, 2), (2, 3), (4, 2), (2, 4), (5, 1), (3, 3), (3, 4)].filter {
                $0.0 * $0.1 <= max(8, Qwen4ExpMultirow.largerWindows.max() ?? 0)
            }
            #expect(plane.served.pair8 == Qwen4ExpPlaneHead.pair8Enabled)
            for (requests, width) in shapes {
                let count = requests * width
                for seed in 0 ..< 4 {
                    let some = MLXArray(
                        (0 ..< count).map { Int32((1009 + 7 * 1033 * ($0 + seed * count)) % limit) }
                    )
                    let rows = dequantized(
                        head.weight[some], scales: head.scales[some],
                        biases: head.biases?[some], groupSize: 64, bits: 6)
                    let noise = MLXRandom.normal([count, 2048], key: MLXRandom.key(UInt64(seed)))
                    let x = (rows.asType(.float32) * 100 + noise)
                        .reshaped([requests, width, 2048]).asType(.bfloat16)
                    let logits = Qwen4ExpMultirowHead.logits(head, x, multiToken: true, tile: true)
                    let right = argMax(logits[.ellipsis, ..<limit], axis: -1).asType(.int32)
                    let wrong = MLXArray.full([requests, width], values: MLXArray(Int32(7)))
                    for drafts in [right, wrong] {
                        let tokens = concatenated(
                            [
                                MLXArray.zeros([requests, 1], dtype: .int32),
                                drafts[0..., ..<(width - 1)],
                            ], axis: 1)
                        let picked = try #require(
                            plane.pickCohort(
                                head, x: x.reshaped([1, -1, 2048]), limit: limit,
                                seedTokens: Qwen4ExpTextModel.cohortSeeds(tokens)))
                        #expect(
                            picked.tokens.asArray(Int32.self)
                                == right.reshaped([-1]).asArray(Int32.self))
                        #expect(!picked.nonFinite.asType(.bool).any().item(Bool.self))
                    }
                }
            }
        }
        #endif
    }
}
