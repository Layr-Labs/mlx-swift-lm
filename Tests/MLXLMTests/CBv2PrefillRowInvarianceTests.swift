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

    private func prismConfiguration() -> Data {
        Data(
            """
            {
                "schema_version": 2, "model_type": "prism_hadamard_qwen35",
                "base_model_type": "qwen3_5", "gdn_activation_layout": "grouped",
                "tensor_namespace": "mlx-vlm-qwen3_5", "hadamard_config": "hadamard.json",
                "components": {"text": true, "vision": false, "mtp": false},
                "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
                "modules": [{
                    "path": "model.embed_tokens", "block": 512, "embedding": true,
                    "dtype": "float16"
                }],
                "text_config": {
                    "model_type": "qwen3_5_text", "hidden_size": 64,
                    "num_hidden_layers": 2, "intermediate_size": 128,
                    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
                    "vocab_size": 512, "full_attention_interval": 2,
                    "tie_word_embeddings": false, "linear_num_value_heads": 2,
                    "linear_num_key_heads": 1, "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
                    "num_experts": 0, "num_experts_per_tok": 2,
                    "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
                    "max_position_embeddings": 4096,
                    "rope_parameters": {"mrope_section": [8,4,4], "rope_theta": 100000,
                        "partial_rotary_factor": 1.0, "type": "default"}
                }
            }
            """.utf8)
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

        let numericsOff = CBv2PrefillRowInvariance.identityAdditionalNumerics(rows: 0)
        let numericsOn = CBv2PrefillRowInvariance.identityAdditionalNumerics(rows: 4096)
        let numericsWide = CBv2PrefillRowInvariance.identityAdditionalNumerics(rows: 16384)
        XCTAssertNotEqual(numericsOff, numericsOn)
        XCTAssertNotEqual(numericsOn, numericsWide)
        XCTAssertTrue(numericsOn.values.contains(on))

        // A wider row count's token must not make rows=4096 look present.
        let widerBuild = CBv2HybridPrefixCacheConfig(
            maximumBytes: 1 << 20, modelID: "model", promptContractID: "template",
            buildID: "provider-build:\(CBv2PrefillRowInvariance.cacheIdentityToken(rows: 40960))")
        let narrowed = CBv2PrefillRowInvariance.scopedHybridConfig(widerBuild, rows: 4096)
        XCTAssertNotEqual(narrowed.buildID, widerBuild.buildID)
        XCTAssertTrue(narrowed.buildID.hasSuffix(":" + on))
        XCTAssertEqual(
            CBv2PrefillRowInvariance.scopedHybridConfig(narrowed, rows: 4096), narrowed)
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
        XCTAssertTrue(
            Gate.validChunkConfiguration(
                prefillChunkSize: 512, soloPrefillStripeTokens: 4096,
                maxBatchedTokensPerStep: 256, mixedStepPrefillTokenCap: 128,
                maxConcurrentRequests: 1))
        XCTAssertFalse(
            Gate.validChunkConfiguration(
                prefillChunkSize: 512, soloPrefillStripeTokens: nil,
                maxBatchedTokensPerStep: 64, maxConcurrentRequests: 1))
        XCTAssertFalse(
            Gate.validChunkConfiguration(
                prefillChunkSize: 512, soloPrefillStripeTokens: nil,
                mixedStepPrefillTokenCap: 64))
        XCTAssertFalse(
            Gate.validChunkConfiguration(
                prefillChunkSize: 512, soloPrefillStripeTokens: nil,
                soloPrefillStripeMediaCeiling: 200))
        XCTAssertFalse(
            Gate.validChunkConfiguration(
                prefillChunkSize: 512, soloPrefillStripeTokens: nil,
                bidirectionalMediaPrefillChunkCeiling: 200))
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
        XCTAssertEqual(
            Gate.engineRows(
                model: adapter,
                config: CBv2SchedulerConfig(maxBatchedTokensPerStep: 64, prefillChunkSize: 512),
                environment: "1"),
            0)
        XCTAssertEqual(
            Gate.engineRows(
                model: adapter,
                config: CBv2SchedulerConfig(
                    maxBatchedTokensPerStep: 1024, prefillChunkSize: 512,
                    mixedStepPrefillTokenCap: 64),
                environment: "1"),
            0)
        var ceilingConfig = CBv2SchedulerConfig(prefillChunkSize: 512)
        ceilingConfig.soloPrefillStripeMediaCeiling = 200
        XCTAssertEqual(
            Gate.engineRows(model: adapter, config: ceilingConfig, environment: "1"), 0)
        var bidirectionalConfig = CBv2SchedulerConfig(prefillChunkSize: 512)
        bidirectionalConfig.bidirectionalMediaPrefillChunkCeiling = 200
        XCTAssertEqual(
            Gate.engineRows(model: adapter, config: bidirectionalConfig, environment: "1"), 0)
        XCTAssertTrue(Gate.allowsPromptEndSubBlock(rows: 0, promptEnd: 413))
        XCTAssertTrue(Gate.allowsPromptEndSubBlock(rows: 4096, promptEnd: 4096))
        XCTAssertFalse(Gate.allowsPromptEndSubBlock(rows: 4096, promptEnd: 413))
    }

    /// The numeric scope changes only kernel routes; it never relaxes the ZDR
    /// (`memoryOnly`) or tenant-salt shared prefix gates.
    func testMemoryOnlyRequestsNeverAllowSharedPrefixCache() {
        CBv2PrefixFeatureFlags.resetTestingOverrides()
        defer { CBv2PrefixFeatureFlags.resetTestingOverrides() }
        let zdr = CBv2Request(
            id: .init(1), promptTokens: [1, 2], maxTokens: 1, cacheSalt: "tenant",
            prefixCacheEnabled: true, memoryOnly: true)
        let plain = CBv2Request(
            id: .init(2), promptTokens: [1, 2], maxTokens: 1, cacheSalt: "tenant",
            prefixCacheEnabled: true)
        XCTAssertFalse(zdr.allowsSharedPrefixCache)
        XCTAssertTrue(plain.allowsSharedPrefixCache)
        CBv2PrefixFeatureFlags.setTestingOverride(.requireTenantSalt, true)
        let nilSalt = CBv2Request(
            id: .init(3), promptTokens: [1, 2], maxTokens: 1, cacheSalt: nil,
            prefixCacheEnabled: true)
        XCTAssertFalse(nilSalt.allowsSharedPrefixCache)
        XCTAssertFalse(zdr.allowsSharedPrefixCache)
    }

    func testAlignedPromptCutTrimsOnlyNonFinalTextChunks() {
        typealias Scheduler = SchedulerV2
        XCTAssertEqual(
            Scheduler.alignedPromptCut(
                alignment: nil, start: 0, promptTokens: 1000, proposed: 500,
                hasMultimodalBlocks: false), 500)
        XCTAssertEqual(
            Scheduler.alignedPromptCut(
                alignment: 0, start: 0, promptTokens: 1000, proposed: 500,
                hasMultimodalBlocks: false), 500)
        XCTAssertEqual(
            Scheduler.alignedPromptCut(
                alignment: 128, start: 0, promptTokens: 1000, proposed: 500,
                hasMultimodalBlocks: false), 384)
        XCTAssertEqual(
            Scheduler.alignedPromptCut(
                alignment: 128, start: 384, promptTokens: 1000, proposed: 300,
                hasMultimodalBlocks: false), 256)
        XCTAssertEqual(
            Scheduler.alignedPromptCut(
                alignment: 128, start: 128, promptTokens: 1000, proposed: 64,
                hasMultimodalBlocks: false), 0)
        XCTAssertEqual(
            Scheduler.alignedPromptCut(
                alignment: 128, start: 896, promptTokens: 1000, proposed: 104,
                hasMultimodalBlocks: false), 104)
        XCTAssertEqual(
            Scheduler.alignedPromptCut(
                alignment: 128, start: 0, promptTokens: 1000, proposed: 500,
                hasMultimodalBlocks: true), 500)
        XCTAssertEqual(
            Scheduler.alignedPromptCut(
                alignment: 128, start: 1000, promptTokens: 1000, proposed: 1,
                hasMultimodalBlocks: false), 1)
    }

    func testSchedulerKeepsNonFinalPromptCutsOnTheGridUnderTightBudget() throws {
        let scheduler = SchedulerV2(
            config: CBv2SchedulerConfig(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: 200,
                prefillChunkSize: 256, maxWaiting: 8))
        scheduler.promptChunkCutAlignment = 128
        let prompt = Array(0 ..< 1000)
        let request = CBv2SchedFixtures.request(prompt: prompt, maxTokens: 1)
        try scheduler.enqueue(request)
        var start = 0
        var cuts: [Int] = []
        for _ in 0 ..< 20 {
            guard let rec = scheduler.record(for: request.id), !rec.isDecodeReady else { break }
            let plan = scheduler.plan()
            guard let assignment = plan.assignments.first(where: { $0.id == request.id }) else {
                XCTFail("no assignment at start \(start)")
                break
            }
            let end = start + assignment.numTokens
            XCTAssertLessThanOrEqual(end, prompt.count)
            if end < prompt.count {
                XCTAssertEqual(end % 128, 0, "non-final cut \(start)..<\(end) off grid")
            }
            cuts.append(assignment.numTokens)
            start = end
            CBv2SchedSim.confirm(scheduler, plan: plan)
            if start >= prompt.count { break }
        }
        XCTAssertEqual(start, prompt.count)
        XCTAssertTrue(cuts.allSatisfy { $0 <= 200 })
        XCTAssertTrue(
            cuts.contains { $0 == 128 }, "tight budget trimmed a chunk to the grid: \(cuts)")
    }

    func testSchedulerKeepsCutsOnTheGridUnderMixedQuota() throws {
        let scheduler = SchedulerV2(
            config: CBv2SchedulerConfig(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: 1024,
                prefillChunkSize: 512, mixedStepPrefillTokenCap: 200, maxWaiting: 8))
        scheduler.promptChunkCutAlignment = 128
        let long = CBv2SchedFixtures.request(prompt: Array(0 ..< 1400), maxTokens: 1)
        try scheduler.enqueue(long)
        var plan = scheduler.plan()
        CBv2SchedSim.confirm(scheduler, plan: plan)

        let short = CBv2SchedFixtures.request(prompt: Array(0 ..< 64), maxTokens: 4)
        try scheduler.enqueue(short)
        plan = scheduler.plan()
        CBv2SchedSim.confirm(scheduler, plan: plan)
        XCTAssertNotNil(scheduler.record(for: short.id))
        XCTAssertEqual(scheduler.record(for: long.id)?.numComputedTokens, 1024)
        XCTAssertTrue(scheduler.record(for: short.id)?.isDecodeReady == true)

        plan = scheduler.plan()
        let assignment = try XCTUnwrap(plan.assignments.first(where: { $0.id == long.id }))
        XCTAssertEqual(assignment.numTokens, 128)
        XCTAssertLessThanOrEqual(
            plan.assignments.reduce(0) { $0 + $1.numTokens },
            scheduler.config.maxBatchedTokensPerStep)
        let decode = try XCTUnwrap(plan.assignments.first(where: { $0.id == short.id }))
        XCTAssertEqual(decode.numTokens, 1)
    }

    func testCheckpointGeometryBoundaryRequiresThePromptCutGridInTheScope() {
        typealias Geometry = CBv2RecurrentCheckpointGeometry
        XCTAssertFalse(
            Geometry.isRecurrentBoundary(64, chunkSize: 64, boundaryAlignment: 128))
        XCTAssertTrue(
            Geometry.isRecurrentBoundary(128, chunkSize: 64, boundaryAlignment: 128))
        XCTAssertTrue(Geometry.isRecurrentBoundary(64, chunkSize: 64))

        var offGrid = Geometry()
        XCTAssertFalse(
            offGrid.record(
                range: 0 ..< 64, cap: 64, promptLength: 512, packed: false,
                boundaryAlignment: 128))
        XCTAssertTrue(offGrid.isArmed)
        XCTAssertNil(offGrid.disarmReason)
        XCTAssertTrue(
            offGrid.record(
                range: 64 ..< 128, cap: 64, promptLength: 512, packed: false,
                boundaryAlignment: 128))

        var concise = Geometry()
        XCTAssertFalse(
            concise.record(
                range: 0 ..< 64, cap: 64, promptLength: 512, packed: false, chunkGrid: 64,
                boundaryAlignment: 128))
        XCTAssertTrue(
            concise.record(
                range: 64 ..< 128, cap: 64, promptLength: 512, packed: false, chunkGrid: 64,
                boundaryAlignment: 128))
    }

    func testDenseQwen35IsTheQualifiedFamily() throws {
        let dense = try model()
        let moe = try model(moe: true)
        XCTAssertEqual(dense.prefillRowInvarianceFamily, .qwen35Dense)
        XCTAssertEqual(dense.languageModel.prefillRowInvarianceFamily, .qwen35Dense)
        XCTAssertNil(moe.prefillRowInvarianceFamily)

        let moeConfig = try JSONDecoder().decode(
            Qwen35Configuration.self, from: configuration(moe: true))
        let moeSubclass = withRandomState(MLXRandom.RandomState(seed: 19)) {
            Qwen35MoEModel(moeConfig)
        }
        XCTAssertNil(moeSubclass.prefillRowInvarianceFamily)
        XCTAssertNil(CBv2SteppableLanguageModelAdapter(moeSubclass).prefillRowInvarianceFamily)

        let prism = try PrismHadamardQwen35TextModel(
            configurationData: prismConfiguration())
        XCTAssertNil(prism.prefillRowInvarianceFamily)
        XCTAssertNil(CBv2SteppableLanguageModelAdapter(prism).prefillRowInvarianceFamily)

        XCTAssertNil(Gemma4TextModel.self as? CBv2PrefillRowInvarianceProviding.Type)
        XCTAssertNil(Qwen4ExpModel.self as? CBv2PrefillRowInvarianceProviding.Type)
        XCTAssertNil(Qwen4ExpTextModel.self as? CBv2PrefillRowInvarianceProviding.Type)
        XCTAssertNotNil(Qwen35MoEModel.self as? CBv2PrefillRowInvarianceProviding.Type)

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

    private func sameBits(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape && a.dtype == b.dtype
            && arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16)).item(Bool.self)
    }

    /// Dense Qwen 3.5 9B key/value projection shape (N 1024, K 4096, 4-bit
    /// groups of 64, bfloat16): short products inside the scope have the bits
    /// of the 4096-row reference; outside the scope at least one short shape
    /// takes another route on a Mac GPU.
    func testQuantizedMMShortProductsFollowTheScopeAndOffScopeControlDiffers() {
        let product = PrefillRowInvarianceProduct(rows: 4096)
        var outsideDiffered = false
        var reference: MLXArray?
        for m in [2, 16, 257] {
            let outside = product(product.rows(m))
            eval(outside)
            GPU.withPrefillRowInvariance(rows: 4096) {
                if reference == nil {
                    let r = product(product.x)
                    eval(r)
                    reference = r
                }
                let inside = product(product.rows(m))
                eval(inside)
                guard let reference else { return }
                XCTAssertTrue(sameBits(inside, reference[0 ..< m]), "in-scope rows \(m)")
                if !sameBits(outside, reference[0 ..< m]) { outsideDiffered = true }
            }
        }
        XCTAssertTrue(outsideDiffered, "off-scope short product must take another route")
    }

    /// ZDR: with the scope on, a `memoryOnly` request still skips every cache
    /// tier and never reads, writes, captures or donates hybrid/complete entries.
    func testScopeOnMemoryOnlyRequestSkipsHybridAndDurableCaches() async throws {
        CBv2PrefillRowInvariance.setTestingRowsForTesting(4096)
        defer { CBv2PrefillRowInvariance.setTestingRowsForTesting(nil) }
        let chunk = 128
        let kinds = [
            CBv2LayerKind(
                attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1, modelLayerIndex: 1)
        ]
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 64 << 20, kvDType: .float32))
        let scheduler = CBv2SchedulerConfig(
            maxConcurrentRequests: 1, maxBatchedTokensPerStep: 256,
            prefillChunkSize: chunk, maxWaiting: 4, enablePrefixCache: true)
        let model = ScopedInvarianceCheckpointModel()
        XCTAssertEqual(CBv2PrefillRowInvariance.engineRows(model: model, config: scheduler), 4096)
        let store = CompleteCheckpointFixtureStore()
        let engine = EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: scheduler, admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 8 << 20, maximumEntries: 8, maximumCheckpointsPerRequest: 2,
                modelID: "tiny-qwen", promptContractID: "same-template", buildID: "same-build"),
            completePrefixCache: store)
        let prompt = Array(repeating: 1, count: 3 * chunk + 1)
        let donor = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: .init(701), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
                    prefixCacheReceiptID: .init(1701))))
        XCTAssertEqual(donor.finishReason, .length)
        let ready = await cbv2SchedWait {
            store.saved.count >= 1 && (engine.hybridPrefixCache?.stats.entries ?? 0) >= 1
        }
        XCTAssertTrue(ready)
        let savedBefore = store.saved.count
        let hybridBefore = try XCTUnwrap(engine.hybridPrefixCache?.stats)

        let memoryOnly = CBv2Request(
            id: .init(702), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
            prefixCacheEnabled: true, memoryOnly: true, prefixCacheReceiptID: .init(1702))
        XCTAssertNil(engine.residentPrefixCandidate(for: memoryOnly))
        let cold = await cbv2SchedCollect(try engine.submit(memoryOnly))
        XCTAssertEqual(cold.finishReason, .length)
        XCTAssertEqual(cold.usage?.prefixCacheOutcome, .skippedPolicy)
        XCTAssertEqual(cold.usage?.prefixCacheHitTokens, 0)
        XCTAssertEqual(cold.usage?.prefixCachePrefillTokensSaved, 0)
        XCTAssertEqual(cold.usage?.prefixCacheTier, nil)
        XCTAssertEqual(cold.tokens, donor.tokens)
        try? await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(store.saved.count, savedBefore, "memory_only must not publish durable")
        XCTAssertEqual(
            engine.hybridPrefixCache?.stats, hybridBefore, "must not read/publish hybrid")
        let normalCandidate = engine.residentPrefixCandidate(
            for: CBv2Request(
                id: .init(703), promptTokens: prompt, maxTokens: 2, cacheSalt: "tenant",
                prefixCacheEnabled: true))
        XCTAssertGreaterThan(normalCandidate?.matchedTokens ?? 0, 0)
        store.finishPublicationCallbacks(engine: engine)
        let drained = await cbv2SchedWait { backend.bytesReserved == 0 }
        XCTAssertTrue(drained)
        await engine.shutdown()
    }
}

private struct PrefillRowInvarianceProduct {
    let x: MLXArray
    let wq: MLXArray
    let scales: MLXArray
    let biases: MLXArray?

    init(rows: Int, n: Int = 1024, k: Int = 4096) {
        x = MLXRandom.normal([rows, k], key: MLXRandom.key(UInt64(k + n))).asType(.bfloat16)
        let w =
            (MLXRandom.normal([n, k], key: MLXRandom.key(UInt64(3 * k + n)))
            / Float(k).squareRoot()).asType(.bfloat16)
        (wq, scales, biases) = quantized(w, groupSize: 64, bits: 4)
        eval(x, wq, scales)
        if let biases { eval(biases) }
    }

    func callAsFunction(_ rows: MLXArray) -> MLXArray {
        quantizedMM(
            rows, wq, scales: scales, biases: biases, transpose: true, groupSize: 64, bits: 4)
    }

    func rows(_ count: Int) -> MLXArray {
        let r = contiguous(x[0 ..< count])
        eval(r)
        return r
    }
}

private final class ScopedInvarianceCheckpointModel: CompleteCheckpointFixtureModel,
    CBv2PrefillRowInvarianceProviding
{
    var prefillRowInvarianceFamily: CBv2PrefillRowInvariance.Family? { .qwen35Dense }
}
