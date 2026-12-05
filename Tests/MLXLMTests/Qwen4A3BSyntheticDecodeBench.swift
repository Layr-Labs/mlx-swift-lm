import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Synthetic-weight Qwen4-35B-A3B decode bench: the real per-layer geometry
/// and quantization layout (8-bit g64 projections and hyper-connections,
/// 4-bit g64 routed experts, 8-bit g128 shared expert, BF16 router) over a
/// few layers, served through EngineV2 on native paged KV with greedy plain
/// decode. Opt in: DARKBLOOM_QWEN4_A3B_SYNTH_BENCH=<layers> (multiple of 4).
/// Prints tokens per second; with DARKBLOOM_QWEN4_DECODE_COARSE_PROFILE=1
/// or DARKBLOOM_QWEN4_DECODE_PROFILE=build the decode profile lines appear
/// on stderr. No checkpoint is read.
final class Qwen4A3BSyntheticDecodeBench: XCTestCase {
    private static var layers: Int? {
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_A3B_SYNTH_BENCH"].flatMap(Int.init)
    }

    private func configuration(layers: Int) throws -> Qwen4ExpTextConfiguration {
        let pattern = [
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
        ]
        let object: [String: Any] = [
            "model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": layers,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "linear_num_value_heads": 32, "linear_num_key_heads": 16,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "vocab_size": 8192,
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

    private func model(layers: Int) throws -> Qwen4ExpTextModel {
        MLXRandom.seed(4242)
        let model = Qwen4ExpTextModel(try configuration(layers: layers))
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, ($0.1 * 0.5).asType(.bfloat16)) }))
        quantize(model: model) {
            path, module -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
            if path.hasSuffix(".mlp.gate") { return nil }
            if path.contains("switch_mlp") { return (64, 4, .affine) }
            if path.contains("shared_expert.") { return (128, 8, .affine) }
            if path == "lm_head" { return (64, 6, .affine) }
            return (64, 8, .affine)
        }
        eval(model.model.embedTokens)
        for layer in model.model.layers { eval(layer) }
        eval(model)
        return model
    }

    func testSyntheticA3BPlainDecodeThroughput() async throws {
        guard let layers = Self.layers, layers >= 4, layers % 4 == 0 else {
            throw XCTSkip("set DARKBLOOM_QWEN4_A3B_SYNTH_BENCH=<layers> (multiple of 4)")
        }
        let target = try model(layers: layers)
        let adapter = CBv2SteppableLanguageModelAdapter(target)
        let kinds = target.cbv2LayerKinds
        let observed = try CBv2NativeKVTypeProbe.run(
            model: adapter, layerKinds: kinds,
            caches: target.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) })
        let chunk = 256
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 4 << 30, maxPrefillChunk: chunk, nominalMaxSequenceLength: 4096,
                segmentSizeBytes: 1 << 20, layerDTypes: observed.layerDTypes))
        let engine = EngineV2(
            model: adapter, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 4, enablePrefixCache: false),
            admissionConfig: .init(watermarkFraction: 0))
        let prompt = (0 ..< 128).map { 1 + ($0 * 37) % 8000 }
        // Warm the kernels, then time a second request.
        _ = await cbv2SchedCollect(
            try engine.submit(
                .init(
                    id: .init(1), promptTokens: prompt, sampling: .init(temperature: 0),
                    maxTokens: 16)), timeoutSeconds: 600)
        let decodeTokens = 96
        let shortStart = Date()
        let short = await cbv2SchedCollect(
            try engine.submit(
                .init(
                    id: .init(2), promptTokens: prompt, sampling: .init(temperature: 0),
                    maxTokens: 1)), timeoutSeconds: 600)
        let prefillSeconds = Date().timeIntervalSince(shortStart)
        let start = Date()
        let long = await cbv2SchedCollect(
            try engine.submit(
                .init(
                    id: .init(3), promptTokens: prompt, sampling: .init(temperature: 0),
                    maxTokens: decodeTokens + 1)), timeoutSeconds: 600)
        let seconds = Date().timeIntervalSince(start) - prefillSeconds
        XCTAssertEqual(short.tokens.count, 1)
        XCTAssertEqual(long.tokens.count, decodeTokens + 1)
        let line =
            "[qwen4-a3b-synth] layers=\(layers) decode_tokens=\(decodeTokens) "
            + String(
                format: "seconds=%.3f tok_s=%.1f ms_per_token=%.3f ms_per_layer=%.4f",
                seconds, Double(decodeTokens) / seconds, seconds * 1000 / Double(decodeTokens),
                seconds * 1000 / Double(decodeTokens) / Double(layers))
        FileHandle.standardError.write((line + "\n").data(using: .utf8)!)
        await engine.shutdown()
    }
}
