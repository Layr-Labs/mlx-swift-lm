// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// The family gate of `CBv2PrefillRowInvariance` and what a dense Qwen 3.5 model computes
/// inside MLX's prefill-row scope.
final class CBv2PrefillRowInvarianceTests: XCTestCase {

    private func configuration(moe: Bool) -> Data {
        Data(
            """
            {
                "model_type": "qwen3_5", "vocab_size": 512,
                "text_config": {
                    "model_type": "qwen3_5_text", "hidden_size": 64,
                    "num_hidden_layers": 2, "intermediate_size": 128,
                    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
                    "vocab_size": 512, "full_attention_interval": 2,
                    "tie_word_embeddings": false, "linear_num_value_heads": 2,
                    "linear_num_key_heads": 1, "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
                    "num_experts": \(moe ? 4 : 0), "num_experts_per_tok": 2,
                    "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
                    "max_position_embeddings": 4096,
                    "rope_parameters": {"mrope_section": [8,4,4], "rope_theta": 100000,
                        "partial_rotary_factor": 1.0, "type": "default"}
                }
            }
            """.utf8)
    }

    private func model(moe: Bool = false) throws -> Qwen35Model {
        let config = try JSONDecoder().decode(
            Qwen35Configuration.self, from: configuration(moe: moe))
        return withRandomState(MLXRandom.RandomState(seed: 17)) { Qwen35Model(config) }
    }

    func testOnlyQualifiedFamiliesTurnOn() {
        XCTAssertTrue(CBv2PrefillRowInvariance.qualified.contains(.qwen35Dense))
        XCTAssertTrue(
            CBv2PrefillRowInvariance.defaultOn.isSubset(of: CBv2PrefillRowInvariance.qualified))
        let family = CBv2PrefillRowInvariance.Family.qwen35Dense
        for raw in ["1", "on", "TRUE", " yes "] {
            XCTAssertTrue(CBv2PrefillRowInvariance.enabled(family, environment: raw), raw)
            XCTAssertFalse(CBv2PrefillRowInvariance.enabled(nil, environment: raw), raw)
        }
        for raw in ["0", "off", "False", "no"] {
            XCTAssertFalse(CBv2PrefillRowInvariance.enabled(family, environment: raw), raw)
        }
        let byDefault = CBv2PrefillRowInvariance.defaultOn.contains(family)
        for raw in [nil, "", "2", "auto"] {
            XCTAssertEqual(
                CBv2PrefillRowInvariance.enabled(family, environment: raw), byDefault,
                raw ?? "nil")
        }
    }

    func testReferenceRowsCoverTheLongestChunk() {
        typealias Gate = CBv2PrefillRowInvariance
        XCTAssertEqual(
            Gate.referenceRows(prefillChunkSize: 512, soloPrefillStripeTokens: nil), 4096)
        XCTAssertEqual(
            Gate.referenceRows(prefillChunkSize: 512, soloPrefillStripeTokens: 4096), 4096)
        XCTAssertEqual(
            Gate.referenceRows(prefillChunkSize: 512, soloPrefillStripeTokens: 16384), 16384)
        XCTAssertEqual(
            Gate.referenceRows(prefillChunkSize: 8192, soloPrefillStripeTokens: nil), 8192)
    }

    /// The switch must enter the provider's complete-checkpoint numerics fingerprint,
    /// whose filter matches `DARKBLOOM_CBV2_`-prefixed keys, and the scope identity
    /// token must differ between off and on.
    func testEnvironmentKeyAndCacheIdentitySeparateSettings() {
        XCTAssertTrue(CBv2PrefillRowInvariance.environmentKey.hasPrefix("DARKBLOOM_CBV2_"))
        let off = CBv2PrefillRowInvariance.cacheIdentityToken(rows: 0)
        let on = CBv2PrefillRowInvariance.cacheIdentityToken(rows: 4096)
        let wider = CBv2PrefillRowInvariance.cacheIdentityToken(rows: 16384)
        XCTAssertNotEqual(off, on)
        XCTAssertNotEqual(on, wider)
        XCTAssertFalse(off.contains("rows="))

        let base = CBv2HybridPrefixCacheConfig(
            maximumBytes: 1 << 20, modelID: "model", promptContractID: "template",
            buildID: "provider-build")
        XCTAssertEqual(CBv2PrefillRowInvariance.scopedHybridConfig(base, rows: 0), base)
        let scoped = CBv2PrefillRowInvariance.scopedHybridConfig(base, rows: 4096)
        XCTAssertNotEqual(scoped, base)
        XCTAssertTrue(scoped.buildID.contains(on))
        XCTAssertEqual(CBv2PrefillRowInvariance.scopedHybridConfig(scoped, rows: 4096), scoped)
        XCTAssertNotEqual(
            CBv2PrefillRowInvariance.scopedHybridConfig(base, rows: 16384).buildID,
            scoped.buildID)
    }

    func testOnlyPrefillForwardsOpenTheScope() {
        XCTAssertTrue(CBv2PrefillRowInvariance.scopesForward(phase: .prefill))
        XCTAssertFalse(CBv2PrefillRowInvariance.scopesForward(phase: .decode))
        XCTAssertFalse(CBv2PrefillRowInvariance.scopesForward(phase: .mtpVerification))
        XCTAssertFalse(CBv2PrefillRowInvariance.scopesForward(phase: .mixedFrontier))
    }

    /// Off-grid configured cuts keep the scope off; an on-grid configuration
    /// keeps it enabled. With the scope on, unaligned prompt-end sub-block
    /// capture is refused; with it off the T4 gate is unchanged.
    func testOffGridCutsAndUnalignedPromptEndsAreGuarded() throws {
        typealias Gate = CBv2PrefillRowInvariance
        XCTAssertTrue(
            Gate.validChunkConfiguration(prefillChunkSize: 512, soloPrefillStripeTokens: nil))
        XCTAssertTrue(
            Gate.validChunkConfiguration(prefillChunkSize: 512, soloPrefillStripeTokens: 4096))
        XCTAssertFalse(
            Gate.validChunkConfiguration(prefillChunkSize: 500, soloPrefillStripeTokens: nil))
        XCTAssertFalse(
            Gate.validChunkConfiguration(prefillChunkSize: 512, soloPrefillStripeTokens: 4000))
        let adapter = CBv2SteppableLanguageModelAdapter(try model())
        XCTAssertEqual(
            Gate.engineRows(
                model: adapter, config: CBv2SchedulerConfig(prefillChunkSize: 500),
                environment: "1"),
            0)
        XCTAssertEqual(
            Gate.engineRows(
                model: adapter,
                config: CBv2SchedulerConfig(prefillChunkSize: 512, soloPrefillStripeTokens: 4000),
                environment: "1"),
            0)
        XCTAssertEqual(
            Gate.engineRows(
                model: adapter,
                config: CBv2SchedulerConfig(prefillChunkSize: 512, soloPrefillStripeTokens: 4096),
                environment: "1"),
            4096)
        XCTAssertTrue(Gate.allowsPromptEndSubBlock(rows: 0, promptEnd: 413))
        XCTAssertTrue(Gate.allowsPromptEndSubBlock(rows: 4096, promptEnd: 4096))
        XCTAssertFalse(Gate.allowsPromptEndSubBlock(rows: 4096, promptEnd: 413))
    }

    /// The numeric scope changes only kernel routes; it never relaxes the ZDR
    /// (`memoryOnly`) or tenant-salt shared prefix gates.
    func testScopeDoesNotRelaxSharedPrefixZDRGates() {
        let zdr = CBv2Request(
            id: .init(1), promptTokens: [1, 2], maxTokens: 1, cacheSalt: "tenant",
            prefixCacheEnabled: true, memoryOnly: true)
        let plain = CBv2Request(
            id: .init(2), promptTokens: [1, 2], maxTokens: 1, cacheSalt: "tenant",
            prefixCacheEnabled: true)
        CBv2PrefixFeatureFlags.resetTestingOverrides()
        XCTAssertFalse(zdr.allowsSharedPrefixCache)
        XCTAssertTrue(plain.allowsSharedPrefixCache)
        XCTAssertTrue(CBv2PrefillRowInvariance.enabled(.qwen35Dense, environment: "1"))
        XCTAssertFalse(zdr.allowsSharedPrefixCache)
        XCTAssertTrue(plain.allowsSharedPrefixCache)
    }

    func testDenseQwen35IsTheQualifiedFamily() throws {
        let dense = try model()
        let moe = try model(moe: true)
        XCTAssertEqual(dense.prefillRowInvarianceFamily, .qwen35Dense)
        XCTAssertEqual(dense.languageModel.prefillRowInvarianceFamily, .qwen35Dense)
        XCTAssertNil(moe.prefillRowInvarianceFamily)

        typealias Gate = CBv2PrefillRowInvariance
        let adapter = CBv2SteppableLanguageModelAdapter(dense)
        let moeAdapter = CBv2SteppableLanguageModelAdapter(moe)
        XCTAssertEqual(adapter.prefillRowInvarianceFamily, .qwen35Dense)
        XCTAssertNil(moeAdapter.prefillRowInvarianceFamily)
        let config = CBv2SchedulerConfig(prefillChunkSize: 512, soloPrefillStripeTokens: 16384)
        XCTAssertEqual(Gate.engineRows(model: adapter, config: config, environment: "1"), 16384)
        XCTAssertEqual(
            Gate.engineRows(model: adapter, config: CBv2SchedulerConfig(), environment: "1"), 4096)
        XCTAssertEqual(Gate.engineRows(model: adapter, config: config, environment: "0"), 0)
        XCTAssertEqual(Gate.engineRows(model: moeAdapter, config: config, environment: "1"), 0)
        XCTAssertEqual(
            Gate.engineRows(model: adapter, config: config, environment: nil),
            Gate.defaultOn.contains(.qwen35Dense) ? 16384 : 0)
    }

    /// A 4-bit dense model (a gated delta layer and a full-attention layer) prefilled in
    /// chunks cut on multiples of 128 inside the scope: each chunk's logits have the bits of
    /// the same rows of the whole prompt in one call.
    func testChunkedPrefillInTheScopeKeepsTheWholePromptsBits() throws {
        let model = try model()
        quantize(model: model, groupSize: 32, bits: 4)
        model.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
        eval(model)
        let length = 384
        let tokens = MLXArray((0 ..< length).map { ($0 * 13 + 7) % 480 }).reshaped(1, length)

        func prefill(_ cuts: [Int]) throws -> [MLXArray] {
            let cache = try model.newCache(parameters: nil)
            var start = 0
            var chunks: [MLXArray] = []
            for end in cuts + [length] {
                let logits = GPU.withPrefillRowInvariance(rows: 4096) {
                    model(
                        LMInput.Text(tokens: tokens[0..., start ..< end]), cache: cache,
                        state: nil
                    ).logits
                }
                eval(logits, cache)
                chunks.append(logits)
                start = end
            }
            return chunks
        }
        func sameBits(_ a: MLXArray, _ b: MLXArray) -> Bool {
            a.shape == b.shape
                && arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16)).item(Bool.self)
        }

        let whole = try prefill([])[0]
        XCTAssertEqual(whole.dtype, .bfloat16)
        for cuts in [[128], [256], [128, 256], [128, 128, 128]] {
            let chunks = try prefill(cuts)
            var start = 0
            for (chunk, end) in zip(chunks, cuts + [length]) {
                XCTAssertTrue(
                    sameBits(chunk, whole[0..., start ..< end, 0...]),
                    "cuts \(cuts), rows \(start)..<\(end)")
                start = end
            }
        }
    }
}
