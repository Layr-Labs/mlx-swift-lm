import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Synthetic-weight Qwen4-35B-A3B MTP verify-window bench: the real
/// per-layer geometry and quantization layout (as
/// `Qwen4A3BSyntheticDecodeBench`) plus the real vocabulary and a random
/// one-layer Lightning MTP head, served through EngineV2 on native paged KV.
/// Each depth runs with a fixed draft count; random drafts are rejected, so
/// every round verifies `1 + depth` columns and commits one token, and the
/// per-token wall time is the round cost at that depth. Opt in:
/// DARKBLOOM_QWEN4_A3B_VERIFY_BENCH=<layers> (multiple of 4);
/// DARKBLOOM_QWEN4_A3B_VERIFY_DEPTHS (default 0,1,2,3,4,5,6; 0 = plain decode),
/// DARKBLOOM_QWEN4_A3B_VERIFY_TOKENS (timed rounds, default 64),
/// DARKBLOOM_QWEN4_A3B_VERIFY_PROMPT (prompt tokens, default 128),
/// DARKBLOOM_QWEN4_A3B_VERIFY_VOCAB (default 248320). With the Qwen4 decode
/// profile flags the per-stage lines appear on stderr. No checkpoint is read.
final class Qwen4A3BSyntheticVerifyBench: XCTestCase {
    private static func setting(_ key: String) -> String? {
        ProcessInfo.processInfo.environment[key]
    }

    private func configuration(layers: Int, vocabulary: Int) throws -> Qwen4ExpTextConfiguration {
        let pattern = [
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
        ]
        let object: [String: Any] = [
            "model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": layers,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "linear_num_value_heads": 32, "linear_num_key_heads": 16,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "vocab_size": vocabulary,
            "max_position_embeddings": 1_048_576, "full_attention_interval": 4,
            "layer_types": (0 ..< layers).map { pattern[$0 % 4] },
            "hc_count": 4, "hc_lowrank": 256, "ple_layer_ids": [Int](), "ple_embed_dim": 2048,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "norm_topk_prob": true,
            "output_gate_type": "sigmoid", "rms_norm_eps": 1e-6, "tie_word_embeddings": false,
            "mtp_num_hidden_layers": 1,
            "rope_parameters": [
                "type": "default", "mrope_section": [11, 11, 10], "mrope_interleaved": true,
                "rope_theta": 10_000_000, "partial_rotary_factor": 0.25,
            ] as [String: Any],
        ]
        return try JSONDecoder().decode(
            Qwen4ExpTextConfiguration.self,
            from: try JSONSerialization.data(withJSONObject: object))
    }

    private static func quantization(
        _ path: String, _ module: Module
    ) -> (groupSize: Int, bits: Int, mode: QuantizationMode)? {
        if path.hasSuffix(".mlp.gate") { return nil }
        if path.contains("switch_mlp") { return (64, 4, .affine) }
        if path.contains("shared_expert.") { return (128, 8, .affine) }
        if path == "lm_head" { return (64, 6, .affine) }
        return (64, 8, .affine)
    }

    /// Halves (as BF16) every parameter whose path starts with `prefix`.
    private static func halvedBF16(_ module: Module, prefix: String = "") {
        module.update(
            parameters: ModuleParameters.unflattened(
                module.parameters().flattened().filter { $0.0.hasPrefix(prefix) }
                    .map { ($0.0, ($0.1 * 0.5).asType(.bfloat16)) }))
    }

    func testSyntheticA3BVerifyWindowCost() async throws {
        guard let layers = Self.setting("DARKBLOOM_QWEN4_A3B_VERIFY_BENCH").flatMap(Int.init),
            layers >= 4, layers % 4 == 0
        else {
            throw XCTSkip("set DARKBLOOM_QWEN4_A3B_VERIFY_BENCH=<layers> (multiple of 4)")
        }
        let depths =
            Self.setting("DARKBLOOM_QWEN4_A3B_VERIFY_DEPTHS")?.split(separator: ",")
            .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) } ?? Array(0 ... 6)
        let rounds = Self.setting("DARKBLOOM_QWEN4_A3B_VERIFY_TOKENS").flatMap(Int.init) ?? 64
        let promptCount =
            Self.setting("DARKBLOOM_QWEN4_A3B_VERIFY_PROMPT").flatMap(Int.init) ?? 128
        let vocabulary =
            Self.setting("DARKBLOOM_QWEN4_A3B_VERIFY_VOCAB").flatMap(Int.init) ?? 248_320

        MLXRandom.seed(4242)
        let configuration = try configuration(layers: layers, vocabulary: vocabulary)
        let target = Qwen4ExpTextModel(configuration)
        Self.halvedBF16(target)
        quantize(model: target) {
            path, module -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
            Self.quantization(path, module)
        }
        eval(target.model.embedTokens)
        for layer in target.model.layers { eval(layer) }
        eval(target)
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: configuration, blockSize: 3, target: target, verificationMode: nil)
        // The assistant also holds the (already quantized) target; only its
        // own head (`mtp.*`) is initialized here.
        Self.halvedBF16(assistant, prefix: "mtp.")
        quantize(model: assistant) {
            path, module -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
            path.hasPrefix("mtp.") ? Self.quantization(path, module) : nil
        }
        eval(assistant)

        let adapter = CBv2SteppableLanguageModelAdapter(target)
        let kinds = target.cbv2LayerKinds
        let observed = try CBv2NativeKVTypeProbe.run(
            model: adapter, layerKinds: kinds,
            caches: target.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) })
        let chunk = 256
        let prompt = (0 ..< promptCount).map { 1 + ($0 * 37) % 8000 }
        var plainMilliseconds: Double?
        for depth in depths {
            let backend = try PagedKVBackend(
                layerKinds: kinds,
                config: .init(
                    capacityBytes: 4 << 30, maxPrefillChunk: chunk,
                    nominalMaxSequenceLength: 8192,
                    segmentSizeBytes: 1 << 20, layerDTypes: observed.layerDTypes))
            let engine = EngineV2(
                model: adapter, layerKinds: kinds, backend: backend,
                cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
                sampler: CBv2GreedySampler(),
                schedulerConfig: .init(
                    maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                    prefillChunkSize: chunk, maxWaiting: 4, enablePrefixCache: false),
                admissionConfig: .init(watermarkFraction: 0),
                mtpDrafter: depth > 0 ? assistant : nil,
                mtpConfig: .init(
                    enabled: depth > 0, maxDraftTokens: max(depth, 1),
                    maxSpeculativeBatch: 1, fixedDraftTokens: depth > 0 ? depth : nil))
            var nextID = UInt64(depth * 10 + 1)
            func run(_ maxTokens: Int) async throws -> (tokens: Int, seconds: Double) {
                let start = Date()
                let collected = await cbv2SchedCollect(
                    try engine.submit(
                        .init(
                            id: .init(nextID), promptTokens: prompt,
                            sampling: .init(temperature: 0), maxTokens: maxTokens)),
                    timeoutSeconds: 900)
                nextID += 1
                return (collected.tokens.count, Date().timeIntervalSince(start))
            }
            // Warm the kernels at this width, then time prefill alone and
            // prefill plus `rounds` decode steps.
            _ = try await run(16)
            let prefill = try await run(1)
            let timed = try await run(rounds + 1)
            XCTAssertEqual(prefill.tokens, 1)
            XCTAssertEqual(timed.tokens, rounds + 1)
            let metrics = engine.mtpMetricsSnapshot()
            let milliseconds = (timed.seconds - prefill.seconds) * 1000 / Double(rounds)
            if depth == 0 { plainMilliseconds = milliseconds }
            let perColumn = plainMilliseconds.map { (milliseconds - $0) / Double(depth) }
            var line =
                "[qwen4-a3b-verify] layers=\(layers) vocab=\(vocabulary) prompt=\(promptCount) "
                + "depth=\(depth) "
                + String(format: "ms_per_round=%.3f", milliseconds)
            if depth > 0, let perColumn {
                line += String(format: " ms_per_extra_column=%.3f", perColumn)
            }
            if let metrics {
                line +=
                    " rounds=\(metrics.rounds) accepted=\(metrics.acceptedTokens)"
                    + " cost="
                    + metrics.costInputs.map {
                        String(format: "d%d:%.2f", $0.depth, Double($0.ewmaWallTimeNanos) / 1e6)
                    }.joined(separator: ",")
            }
            FileHandle.standardError.write((line + "\n").data(using: .utf8)!)
            await engine.shutdown()
        }
    }
}
