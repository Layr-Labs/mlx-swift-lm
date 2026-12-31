import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The DSpark Markov head looks up `markov_w1` with the target's sampled token
/// first and with its own drafts after that. A drafter directory loads against
/// a target only when `markov_w1` has a row for every id the target samples and
/// the drafter's vocabulary fits inside the target's output. The tiny target
/// (`Inkling2DSparkTargetEngineTests.target`) embeds 64 rows and samples 60 ids.
@Suite(.serialized)
struct Inkling2DSparkTokenRangeTests {
    /// A drafter directory (`config.json`, `mtp.safetensors`) whose `markov_w1`
    /// has `rows` rows and whose `unpadded_vocab_size` is `vocabulary`.
    static func drafterDirectory(rows: Int, vocabulary: Int) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "inkling2-dspark-range-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let config: [String: Any] = [
            "model_type": "inkling2_loop",
            "text_config": [
                "hidden_size": 128, "num_hidden_layers": 6, "vocab_size": rows,
                "unpadded_vocab_size": vocabulary, "final_logit_softcapping": 30.0,
                "loop_config": ["core_start": 2, "core_end": 4, "num_passes": 3],
            ] as [String: Any],
            "mtp_config": [
                "hidden_size": 128, "num_hidden_layers": 3, "num_attention_heads": 2,
                "num_key_value_heads": 1, "head_dim": 64, "intermediate_size": 64,
                "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0, "local_layer_ids": [0, 2],
                "sliding_window_size": 16, "block_size": 8, "markov_rank": 16,
                "markov_head_type": "rnn_hidden",
                "target_layer_ids": Inkling2DSparkTargetEngineTests.visits,
            ] as [String: Any],
        ]
        try JSONSerialization.data(withJSONObject: config)
            .write(to: directory.appending(component: "config.json"))
        let configuration = try Inkling2DSparkConfiguration.read(
            configURL: directory.appending(component: "config.json"))
        let model = Inkling2DSparkModel(configuration)
        SyntheticModel.randomize(model, seed: 5)
        let weights = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map {
                ($0.0, $0.1.asType(.bfloat16))
            })
        try save(arrays: weights, url: directory.appending(component: "mtp.safetensors"))
        return directory
    }

    static func load(rows: Int, vocabulary: Int, target: Inkling2Model) throws
        -> Inkling2DSparkDrafter
    {
        let directory = try drafterDirectory(rows: rows, vocabulary: vocabulary)
        defer { try? FileManager.default.removeItem(at: directory) }
        return try Inkling2DSparkDrafter.load(directory: directory, target: target)
    }

    @Test(
        "a drafter that cannot look up every id the target samples, or drafts ids the target cannot sample, is refused",
        arguments: [(32, 32), (32, 30), (96, 90), (59, 59), (64, 61)])
    func incompatibleDrafterIsRefused(rows: Int, vocabulary: Int) throws {
        let target = try Inkling2DSparkTargetEngineTests.target(dtype: .bfloat16)
        #expect(target.dsparkUnembedWeight.dim(0) == 60)
        #expect {
            _ = try Self.load(rows: rows, vocabulary: vocabulary, target: target)
        } throws: { error in
            guard case .target = error as? Inkling2DSparkError else { return false }
            return true
        }
    }

    @Test("an assistant fits when it has a row for every sampled id and drafts only those ids")
    func assistantFitRule() {
        func fits(_ rows: [Int], _ width: Int, target: Int) -> Bool {
            CBv2TokenTables(directRowCounts: rows, logitsWidth: width)
                .assistantFits(targetLogitsWidth: target)
        }
        #expect(fits([60], 60, target: 60))
        #expect(fits([64], 48, target: 60))
        #expect(fits([96, 60], 60, target: 60))
        #expect(!fits([59], 59, target: 60))
        #expect(!fits([96, 59], 60, target: 60))
        #expect(!fits([64], 61, target: 60))
        #expect(!fits([64], 0, target: 60))
        #expect(!fits([], 60, target: 60))
        #expect(!fits([64], 60, target: 0))
    }

    @Test("the drafter states its Markov table rows and its vocabulary")
    func drafterStatesItsTables() throws {
        let target = try Inkling2DSparkTargetEngineTests.target(dtype: .bfloat16)
        let drafter = try Self.load(rows: 64, vocabulary: 48, target: target)
        let stated = (drafter as any CBv2MTPAssistantTokenTableProviding).cbv2AssistantTokenTables
        #expect(stated == CBv2TokenTables(directRowCounts: [64], logitsWidth: 48))

        // A drafter built without the loader states the tables it was built with.
        let directory = try Self.drafterDirectory(rows: 32, vocabulary: 32)
        defer { try? FileManager.default.removeItem(at: directory) }
        let unchecked = Inkling2DSparkDrafter(
            model: try Inkling2DSparkModel.load(directory: directory), target: target
        ).withServingLimits()
        #expect(!unchecked.cbv2AssistantTokenTables.assistantFits(targetLogitsWidth: 60))
    }

    @Test("an engine given a drafter whose tables do not fit serves the target alone")
    func engineServesTheTargetAloneForAnUnfitDrafter() async throws {
        let dtype = DType.bfloat16
        let target = try Inkling2DSparkTargetEngineTests.target(dtype: dtype)
        let prompts = [SyntheticModel.tokens(count: 9, vocabularySize: 60, seed: 40)]
        let baseline = try Inkling2DSparkTargetEngineTests.engine(
            target, drafter: nil, dtype: dtype, rows: 1)
        let expected = try await Inkling2DSparkTargetEngineTests.run(
            baseline, prompts: prompts, tokens: 10)
        await baseline.shutdown()

        for (rows, vocabulary) in [(32, 32), (32, 30), (96, 90)] {
            // Built without the loader, so only the engine's check stands.
            let directory = try Self.drafterDirectory(rows: rows, vocabulary: vocabulary)
            defer { try? FileManager.default.removeItem(at: directory) }
            let drafter = Inkling2DSparkDrafter(
                model: try Inkling2DSparkModel.load(directory: directory), target: target,
                requiredVerificationMode: .rectangularExact, commitsAcceptedPrefixPerRow: true
            ).withServingLimits()
            let engine = try Inkling2DSparkTargetEngineTests.engine(
                target, drafter: drafter, dtype: dtype, rows: 1)
            #expect(engine.loopForTesting.mtp == nil, "rows \(rows), vocabulary \(vocabulary)")
            #expect(
                engine.mtpInactiveReason == "drafter token tables do not fit the target's output")
            let actual = try await Inkling2DSparkTargetEngineTests.run(
                engine, prompts: prompts, tokens: 10)
            await engine.shutdown()
            #expect(actual == expected, "rows \(rows), vocabulary \(vocabulary)")
        }
    }

    @Test("a configuration with zero heads or an out-of-range loop is refused, not trapped")
    func degenerateConfigurationIsRefused() throws {
        func parse(mtp: [String: Any] = [:], text: [String: Any] = [:]) throws {
            var mtpConfig: [String: Any] = [
                "hidden_size": 128, "num_hidden_layers": 3, "num_attention_heads": 2,
                "num_key_value_heads": 1, "head_dim": 64, "intermediate_size": 64,
                "local_layer_ids": [0, 2], "sliding_window_size": 16, "block_size": 8,
                "markov_rank": 16, "markov_head_type": "rnn_hidden",
                "target_layer_ids": Inkling2DSparkTargetEngineTests.visits,
            ]
            var textConfig: [String: Any] = [
                "hidden_size": 128, "num_hidden_layers": 6, "vocab_size": 64,
                "unpadded_vocab_size": 60,
                "loop_config": ["core_start": 2, "core_end": 4, "num_passes": 3],
            ]
            mtpConfig.merge(mtp) { _, new in new }
            textConfig.merge(text) { _, new in new }
            _ = try Inkling2DSparkConfiguration.parse(
                rootConfig: JSONSerialization.data(withJSONObject: [
                    "text_config": textConfig, "mtp_config": mtpConfig,
                ]))
        }
        try parse()
        for (mtp, text) in [
            (["num_key_value_heads": 0], [:]),
            (["num_attention_heads": 0], [:]),
            (["num_hidden_layers": -1], [:]),
            ([:], ["num_hidden_layers": -6]),
            ([:], ["loop_config": ["core_start": 2, "core_end": 4, "num_passes": 1 << 62]]),
            ([:], ["loop_config": ["core_start": 4, "core_end": 2, "num_passes": 3]]),
        ] as [([String: Any], [String: Any])] {
            #expect(throws: Inkling2DSparkError.self, "\(mtp) \(text)") {
                try parse(mtp: mtp, text: text)
            }
        }
    }

    @Test("compatible drafters load, draft, and leave every token unchanged")
    func compatibleDraftersKeepTokens() async throws {
        let dtype = DType.bfloat16
        let target = try Inkling2DSparkTargetEngineTests.target(dtype: dtype)
        let prompts = (0 ..< 2).map {
            SyntheticModel.tokens(count: 9 + 13 * $0, vocabularySize: 60, seed: 40 + $0)
        }
        let baseline = try Inkling2DSparkTargetEngineTests.engine(
            target, drafter: nil, dtype: dtype, rows: 2)
        let expected = try await Inkling2DSparkTargetEngineTests.run(
            baseline, prompts: prompts, tokens: 10)
        await baseline.shutdown()
        #expect(expected.allSatisfy { $0.count == 10 })

        // (60, 60): 60 rows against a target with 64 input rows and 60 outputs.
        for (rows, vocabulary) in [(60, 60), (64, 60), (96, 60), (64, 48)] {
            let drafter = try Self.load(rows: rows, vocabulary: vocabulary, target: target)
            let engine = try Inkling2DSparkTargetEngineTests.engine(
                target, drafter: drafter, dtype: dtype, rows: 2)
            let actual = try await Inkling2DSparkTargetEngineTests.run(
                engine, prompts: prompts, tokens: 10)
            let metrics = try #require(engine.mtpMetricsSnapshot())
            await engine.shutdown()
            #expect(actual == expected, "rows \(rows), vocabulary \(vocabulary)")
            #expect(metrics.rounds > 0, "rows \(rows), vocabulary \(vocabulary)")
        }
    }
}
