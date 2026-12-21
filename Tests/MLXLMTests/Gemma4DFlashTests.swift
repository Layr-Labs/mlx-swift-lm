import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXRandom
import Testing

@_spi(GemmaEncoder) @testable import MLXLLM

@Suite("Gemma 4 DFlash Block-Diffusion Speculative Drafter", .serialized)
struct Gemma4DFlashTests {

    private func makeTiny() throws -> Gemma4DFlashDraftModel {
        let numTargetLayers = 6, blockSize = 16, targetLayerIds = [1, 3, 5]
        let dflashCfg = Gemma4DFlashConfiguration(
            hiddenSize: 128,
            numHiddenLayers: 2,
            numAttentionHeads: 4,
            numKeyValueHeads: 2,
            headDim: 64,
            intermediateSize: 256,
            vocabSize: 256,
            rmsNormEps: 1e-6,
            ropeTheta: 1_000_000.0,
            maxPositionEmbeddings: 1024,
            numTargetLayers: numTargetLayers,
            blockSize: blockSize,
            layerTypes: ["sliding_attention", "full_attention"],
            slidingWindow: 32,
            finalLogitSoftcapping: 30.0,
            isCausal: nil,
            maskTokenId: 4,
            targetLayerIds: targetLayerIds)
        let dflash = try Gemma4DFlashDraftModel(dflashCfg)
        dflash.train(false)
        eval(dflash)

        return dflash
    }

    @Test func firstBlockAndRejectionUseTargetDecisions() throws {
        let data = Data("""
            {"model_type":"gemma4_text","vocab_size":256,"hidden_size":128,
             "intermediate_size":256,"num_hidden_layers":6,"num_attention_heads":4,
             "num_key_value_heads":2,"head_dim":64,"global_head_dim":64,"sliding_window":32,
             "layer_types":["sliding_attention","full_attention","sliding_attention",
                            "full_attention","sliding_attention","full_attention"],
             "num_kv_shared_layers":0,"hidden_size_per_layer_input":0,
             "vocab_size_per_layer_input":0,"tie_word_embeddings":true}
            """.utf8)
        let target = Gemma4TextModel(try JSONDecoder().decode(Gemma4TextConfiguration.self, from: data))
        target.train(false)
        let draft = try makeTiny()
        let ids = draft.configuration.targetLayerIds
        let prompt = MLXArray([Int32(1), 2, 3], [1, 3])
        let cache = target.newCache(parameters: nil)
        let prefix = try target.forwardForDFlash(prompt, cache: cache, targetLayerIds: ids)
        let baseline = target.newCache(parameters: nil)
        let plain = target(prompt, cache: baseline)
        #expect(plain.asData(access: .copy).data == prefix.logits.asData(access: .copy).data)
        let proposals = try draft.proposeFirstBlock(target: target, prefix: prefix, seed: 4, depth: 3)
        #expect(proposals.count == 3)
        let expected = target(MLXArray([Int32(4)], [1, 1]), cache: baseline)
            .argMax(axis: -1).asType(.int32).item(Int32.self)
        let result = try target.verifyDFlashGreedySerial(
            seed: 4, proposals: [(expected + 1) % 256] + proposals, cache: cache, targetLayerIds: ids)
        #expect(result.tokens == [expected])
        #expect(cache.map(\.offset) == baseline.map(\.offset))
        #expect(result.hidden.shape == [1, 1, 384])
    }

    @Test func batchMatchesIndependentDrafts() throws {
        let model = try makeTiny()
        let x = MLXRandom.normal([2, 6, 128])
        let contexts = [MLXRandom.normal([1, 4, 128]), MLXRandom.normal([1, 7, 128])]
        let batched = model.forwardDraftBlockBatch(
            embeddedBlocks: x, projectedContexts: contexts,
            cachesByRow: [model.makeCaches(), model.makeCaches()])
        for row in 0 ..< 2 {
            let single = model.forwardDraftBlock(
                embeddedBlock: x[row ..< row + 1], projectedContext: contexts[row],
                caches: model.makeCaches())
            #expect(MLX.abs(single - batched[row ..< row + 1]).max().item(Float.self) < 1e-4)
        }
    }

    @Test func stagedGrowthDiscardsWithoutChangingHistory() throws {
        let cache = Gemma4DFlashLayerCache(maxSize: nil)
        let prefix = MLXRandom.normal([1, 2, 250, 64])
        _ = cache.appendContext(keys: prefix, values: prefix)
        cache.commitStaged()
        let tail = MLXRandom.normal([1, 2, 13, 64])
        _ = cache.appendContext(keys: tail, values: tail)
        cache.discardStaged()
        #expect(cache.used == 250)
        let restored = try #require(cache.activeKeys)
        #expect(restored.asArray(Float.self) == prefix.asArray(Float.self))
        _ = cache.appendContext(keys: tail, values: tail)
        cache.commitStaged()
        #expect(cache.used == 263)
    }

    @Test
    func dflashFusionParityInvalidationAndSteppedRollback() throws {
        // 1. Direct numerical parity (Linear + 4-bit QuantizedLinear), idempotency, and invalidation.
        for quant4 in [false, true] {
            let dflash = try makeTiny()
            if quant4 {
                quantize(model: dflash) { _, module in
                    guard let linear = module as? Linear, !(module is QuantizedLinear),
                        linear.weight.dim(1) % 64 == 0
                    else { return nil }
                    return (groupSize: 64, bits: 4, mode: .affine)
                }
                dflash.train(false)
                eval(dflash)
            }
            let x = MLXRandom.normal([1, 6, 128]).asType(.float32)
            let ctx = MLXRandom.normal([1, 20, 128]).asType(.float32)
            let refOut = dflash.forwardDraftBlock(
                embeddedBlock: x, projectedContext: ctx, caches: dflash.makeCaches())
            eval(refOut)

            let beforeKeys = Set(dflash.parameters().flattened().map(\.0))
            dflash.prepareFusions()
            dflash.prepareFusions()  // idempotent second call
            eval(dflash)
            let afterKeys = Set(dflash.parameters().flattened().map(\.0))
            #expect(
                afterKeys == beforeKeys, "prepareFusions must not pollute Module parameter tree")
            for layer in dflash.layers {
                #expect(!layer.selfAttn.qProj.training)
                #expect(!layer.mlp.gateProj.training)
            }

            let fusedOut = dflash.forwardDraftBlock(
                embeddedBlock: x, projectedContext: ctx, caches: dflash.makeCaches())
            eval(fusedOut)
            let maxDiff = abs(fusedOut - refOut).max().item(Float.self)
            #expect(
                maxDiff < 1e-4, "fused vs unfused DFlash diverged (quant4=\(quant4)): \(maxDiff)")

            // Reloading parameters with verify: .all must succeed and invalidate fused caches.
            let origParams = Dictionary(uniqueKeysWithValues: dflash.parameters().flattened())
            try dflash.update(parameters: ModuleParameters.unflattened(origParams), verify: .all)
            if !quant4 {
                // Re-prepare so each mutation tests invalidation of a live fused projection.
                dflash.prepareFusions()
                eval(dflash)
                let zeroGate = MLXArray.zeros(like: dflash.layers[0].mlp.gateProj.weight)
                try dflash.update(
                    parameters: ModuleParameters.unflattened([
                        "layers.0.mlp.gate_proj.weight": zeroGate
                    ]),
                    verify: .none)
                let afterGateMutate = dflash.forwardDraftBlock(
                    embeddedBlock: x, projectedContext: ctx, caches: dflash.makeCaches())
                eval(afterGateMutate)
                let gateDelta = abs(afterGateMutate - fusedOut).max().item(Float.self)
                #expect(
                    gateDelta > 1e-4, "post-fusion update(parameters:) must invalidate fusedGateUp")

                dflash.prepareFusions()
                eval(dflash)
                let zeroQ = MLXArray.zeros(like: dflash.layers[0].selfAttn.qProj.weight)
                try dflash.update(
                    parameters: ModuleParameters.unflattened([
                        "layers.0.self_attn.q_proj.weight": zeroQ
                    ]),
                    verify: .none)
                let afterQMutate = dflash.forwardDraftBlock(
                    embeddedBlock: x, projectedContext: ctx, caches: dflash.makeCaches())
                eval(afterQMutate)
                let qDelta = abs(afterQMutate - afterGateMutate).max().item(Float.self)
                #expect(qDelta > 1e-4, "post-fusion update(parameters:) must invalidate fusedQKV")
            }
        }
    }
}
