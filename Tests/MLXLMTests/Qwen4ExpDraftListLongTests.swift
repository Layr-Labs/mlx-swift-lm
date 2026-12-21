import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// The compact draft list at long context: a request with more than one
/// 64-row block of committed ids past the leading rows keeps a list sized to
/// its ids (whole 64-row blocks, up to `draftListMaximumIDs`) instead of
/// drafting from the head-row prefix. Past the cap the prefix path is
/// unchanged. Drafts only: the target verifies every draft.
@Suite("Qwen4 MTP long draft list", .serialized)
struct Qwen4ExpDraftListLongTests {
    private typealias A = Qwen4ExpInlineMTPAssistant
    private typealias L = Qwen4ExpDraftDepthList

    @Test func listRowsAreWholeBlocksOfTheRequestsIDs() {
        #expect(L.paddedRows(distinct: 0) == 0)
        #expect(L.paddedRows(distinct: 1) == 64)
        #expect(L.paddedRows(distinct: 64) == 64)
        #expect(L.paddedRows(distinct: 65) == 128)
        #expect(L.paddedRows(distinct: 1_219) == 1_280)
        #expect(L.paddedRows(distinct: 4_096) == 4_096)
    }

    @Test func capIs4096UnlessPrunedOrOverridden() {
        #expect(L.resolvedMaximumIDs(override: nil, pruned: false) == 4_096)
        #expect(L.resolvedMaximumIDs(override: nil, pruned: true) == 64)
        #expect(L.resolvedMaximumIDs(override: 64, pruned: false) == 64)
        #expect(L.resolvedMaximumIDs(override: 2_048, pruned: true) == 2_048)
        for raw in [nil, "", "0", "32", "100", "-64", "4097", "many"] as [String?] {
            #expect(L.parsedMaximumIDs(raw) == nil, "\(raw ?? "nil")")
        }
        #expect(L.parsedMaximumIDs("64") == 64)
        #expect(L.parsedMaximumIDs(" 2048 ") == 2_048)
        #expect(L.parsedMaximumIDs("4096") == 4_096)
        #expect(
            L.maximumIDs
                == L.resolvedMaximumIDs(
                    override: L.maximumIDsOverride, pruned: A.draftListPruneMode != .off))
        #expect(A.draftListMaximumIDs == L.maximumIDs)
        if L.maximumIDsOverride == nil, A.draftListPruneMode == .off {
            #expect(A.draftListMaximumIDs == 4_096)
        }
    }

    /// The 4-bit draft rows are built for `qwen4_moe` targets unless switched
    /// off; a head-row prefix draft reads them only when the switch is `4`.
    @Test func headBitsResolution() {
        #expect(A.resolvedDraftHeadBits(modelType: "qwen4_moe_text", override: nil) == 4)
        #expect(A.resolvedDraftHeadBits(modelType: "qwen4_moe", override: nil) == 4)
        #expect(A.resolvedDraftHeadBits(modelType: "qwen4_exp_text", override: nil) == nil)
        #expect(A.resolvedDraftHeadBits(modelType: "qwen4_moe_text", override: .some(nil)) == nil)
        #expect(A.resolvedDraftHeadBits(modelType: "qwen4_exp_text", override: .some(4)) == 4)
        #expect(A.draftHeadBits == (A.draftHeadBitsOverride ?? nil))
        if A.draftHeadBitsOverride == nil { #expect(A.draftHeadBits == nil) }
    }

    private static func configuration(vocabulary: Int = 65_600) -> Qwen4ExpTextConfiguration {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = "qwen4_moe_text"
        c.hiddenSize = 64
        c.hiddenLayers = 1
        c.attentionHeads = 2
        c.kvHeads = 1
        c.headDim = 32
        c.vocabularySize = vocabulary
        c.maxPositionEmbeddings = 256
        c.fullAttentionInterval = 1
        c.layerTypes = ["qwen_sparse_attention"]
        c.hcCount = 2
        c.hcLowrank = 8
        c.pleLayerIds = []
        c.pleEmbedDim = 64
        c.indexerNHeads = 2
        c.indexerKVHeads = 1
        c.indexerHeadDim = 16
        c.indexerBudget = 16
        c.indexerCompressRatio = 4
        c.numExperts = 1
        c.numExpertsPerTok = 1
        c.sharedExpertIntermediateSize = 64
        c.moeIntermediateSize = 64
        c.mropeSection = [2, 1, 1]
        c.partialRotaryFactor = 0.25
        c.mtpNumHiddenLayers = 1
        return c
    }

    private func fixture() throws -> (target: Qwen4ExpTextModel, assistant: A) {
        let c = Self.configuration()
        MLXRandom.seed(7_311)
        let target = Qwen4ExpTextModel(c)
        quantize(
            model: target, groupSize: 64, bits: 8, mode: .affine,
            filter: { path, _ in path == "lm_head" })
        let assistant = try A(
            configuration: c, blockSize: 3, target: target,
            verificationMode: .rectangularExact, primeChunkTokens: 0,
            skipColdPromptReplay: false)
        eval(target.parameters(), assistant.parameters())
        return (target, assistant)
    }

    private func hidden(_ count: Int, _ scale: Float) -> MLXArray {
        ((MLXArray(0 ..< Int32(count * 128)).asType(.float32).reshaped([1, count, 128]) * 0.001
            + scale)).asType(.bfloat16)
    }

    /// `count` distinct ids in `[49_152, 65_536)`, so the request stays on the
    /// 65,536-row prefix tier.
    private static func highIDs(_ count: Int) -> [Int] {
        (0 ..< count).map { 49_152 + ($0 * 13) % 16_384 }
    }

    /// A first draft step over 64, 65, 1,219 and the cap of committed ids
    /// past the 49,152 leading rows scores a list of whole 64-row blocks and
    /// proposes its exact 4-bit argmax; one id past the cap proposes the
    /// unchanged prefix draft (the head's own rows).
    @Test func listsSizedToTheRequestAndThePrefixPastTheCap() throws {
        guard A.draftListLeadingRows == 49_152, A.draftHeadBits == nil,
            A.draftVocabularyOverride == nil, A.draftListPruneMode == .off,
            L.leading(depth: 1, default: 49_152) == 49_152,
            L.rescores(depth: 1, modelType: "qwen4_moe_text") == 0
        else { return }
        let (target, assistant) = try fixture()
        guard assistant.draftsEveryStepFromPrefix else { return }
        let head = try #require(target.lmHead as? QuantizedLinear)
        let low = try #require(A.makeDraftHeadRows(head, rows: head.weight.dim(0), bits: 4))
        let lowBiases = try #require(low.biases)
        let cap = A.draftListMaximumIDs
        let counts = [64, 65, 1_219, cap, cap + 1].filter {
            49_152 + L.paddedRows(distinct: $0) < 65_536
        }
        #expect(counts.contains(cap + 1) || cap > 16_000)
        for count in counts {
            let ids = Self.highIDs(count)
            let sorted = ids.sorted()
            let state = assistant.makeRequestState()
            defer { assistant.releaseRequestState(state) }
            let history = (0 ..< 9).map { 3 + $0 * 37 }
            assistant.observeCommittedHostTokens(
                (history + ids)[...], startingAt: 0, requestState: state)
            assistant.observeCommittedTarget(
                .init(
                    tokens: MLXArray(history.map(Int32.init)).reshaped([1, 9]),
                    hidden: hidden(9, 0.05)),
                requestState: state)
            let step = assistant.draftStep(
                tokens: MLXArray([Int32(ids.last!)]).reshaped([1, 1]),
                hidden: hidden(1, 0.3), shortlist: nil, requestState: state)
            eval([step.tokens, step.hidden] + assistant.evaluationTargets(for: state))
            let t = try #require(state as? A.RequestState)
            #expect(t.roundCopy.isEmpty, "\(count)")
            let mixed = t.roundRoots[t.roundRoots.count - 2]
            let draft = step.tokens.reshaped([-1])[0].item(Int32.self)
            let expected: MLXArray
            if count <= cap {
                let list = try #require(t.draftListCaches[49_152])
                #expect(!list.exceededCap && list.version == t.draftListVersion, "\(count)")
                let padded = L.paddedRows(distinct: count)
                let rows = try #require(list.rows)
                #expect(rows.weight.dim(0) == padded, "\(count)")
                #expect(list.distinctColumns == 49_152 + count, "\(count)")
                let entries = rows.entries.asArray(Int32.self).map(Int.init)
                #expect(entries.first == count, "\(count)")
                #expect(
                    Array(entries.dropFirst())
                        == sorted + Array(repeating: sorted.last!, count: padded - count),
                    "\(count)")
                // The list path's own operations, on an independently built bank.
                let index = MLXArray(entries.dropFirst().map(Int32.init))
                let prefix = quantizedMM(
                    mixed, low.weight[0 ..< 49_152], scales: low.scales[0 ..< 49_152],
                    biases: lowBiases[0 ..< 49_152], transpose: true, groupSize: 64,
                    bits: 4, mode: .affine)
                let tail = quantizedMM(
                    mixed, take(low.weight, index, axis: 0),
                    scales: take(low.scales, index, axis: 0),
                    biases: take(lowBiases, index, axis: 0), transpose: true, groupSize: 64,
                    bits: 4, mode: .affine)
                let row = concatenated([prefix, tail], axis: -1).reshaped([1, -1])
                let columns = concatenated([MLXArray(Int32(0) ..< Int32(49_152)), index])
                expected = take(columns, argMax(row, axis: -1))
                #expect(draft < 49_152 || Set(ids).contains(Int(draft)), "\(count)")
            } else {
                if A.draftListCapPerDepthEnabled {
                    let list = try #require(t.draftListCaches[49_152])
                    #expect(list.exceededCap && list.rows == nil, "\(count)")
                } else {
                    #expect(t.draftListCaches[49_152] == nil, "\(count)")
                }
                // `leadingRowLogits` over the 65,536-row tier at the head's own bits.
                let row = quantizedMM(
                    mixed, head.weight[0 ..< 65_536], scales: head.scales[0 ..< 65_536],
                    biases: head.biases.map { $0[0 ..< 65_536] }, transpose: true,
                    groupSize: head.groupSize, bits: head.bits, mode: head.mode)[0..., -1, 0...]
                expected = argMax(row, axis: -1)
            }
            let reference = expected.reshaped([-1])[0].asType(.int32).item(Int32.self)
            #expect(draft == reference, "\(count)")
        }
    }

    // MARK: - Engine parity

    private var chunk: Int { max(32, CBv2AttentionV1.queryBlockSize) }

    private func engineModel() -> Qwen4ExpTextModel {
        var c = Self.configuration()
        c.hiddenLayers = 2
        c.headDim = 64
        c.linearNumValueHeads = 2
        c.linearNumKeyHeads = 1
        c.linearKeyHeadDim = 64
        c.linearValueHeadDim = 64
        c.maxPositionEmbeddings = 2_048
        c.fullAttentionInterval = 2
        c.layerTypes = ["linear_attention", "qwen_sparse_attention"]
        c.indexerHeadDim = 32
        c.numExperts = 4
        c.numExpertsPerTok = 2
        c.sharedExpertIntermediateSize = 32
        c.moeIntermediateSize = 32
        MLXRandom.seed(8_317)
        let model = Qwen4ExpTextModel(c)
        model.update(
            parameters: ModuleParameters.unflattened(
                model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
        quantize(
            model: model, groupSize: 64, bits: 8, mode: .affine,
            filter: { path, _ in path == "lm_head" })
        eval(model)
        return model
    }

    private func engine(target: Qwen4ExpTextModel, mtp: Bool) throws -> EngineV2 {
        let adapter = CBv2SteppableLanguageModelAdapter(target)
        let kinds = target.cbv2LayerKinds
        let observed = try CBv2NativeKVTypeProbe.run(
            model: adapter, layerKinds: kinds,
            caches: target.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) })
        let backend = try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 512 << 20, maxPrefillChunk: chunk,
                nominalMaxSequenceLength: 2_048,
                segmentSizeBytes: 64 << 10, layerDTypes: observed.layerDTypes))
        let assistant =
            try mtp
            ? A(
                configuration: target.configuration, blockSize: 3, target: target,
                verificationMode: .rectangular) : nil
        if let assistant { eval(assistant) }
        return EngineV2(
            model: adapter, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
            sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 8, enablePrefixCache: false),
            admissionConfig: .init(watermarkFraction: 0),
            mtpDrafter: assistant,
            mtpConfig: .init(
                enabled: mtp, maxDraftTokens: 2, fixedDraftTokens: mtp ? 2 : nil,
                verificationMode: .rectangular))
    }

    /// A greedy request whose prompt carries 1,219 distinct ids past the
    /// leading rows emits the same tokens with MTP (drafting from the long
    /// list) as plain decode.
    @Test(
        .enabled(
            if: ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"))
    func greedyOutputsMatchPlainDecodeWithALongList() async throws {
        let target = engineModel()
        let prompt =
            (0 ..< 9).map { 3 + $0 * 37 } + Self.highIDs(1_219) + (0 ..< 4).map { 11 + $0 * 53 }
        let request = CBv2Request(
            id: .init(4_242), promptTokens: prompt, sampling: .init(temperature: 0),
            maxTokens: 24)
        let plain = try engine(target: target, mtp: false)
        let expected = await cbv2SchedCollect(try plain.submit(request), timeoutSeconds: 120)
        await plain.shutdown()
        #expect(expected.tokens.count == 24)

        // Sentinel: a first draft through the list records 49,152 leading rows,
        // one through the 65,536-row prefix records 65,536.
        L.record(depth: 1, leading: 1, rescoredStep: false)
        let speculative = try engine(target: target, mtp: true)
        let actual = await cbv2SchedCollect(try speculative.submit(request), timeoutSeconds: 120)
        #expect(actual.tokens == expected.tokens)
        let metrics = try #require(speculative.mtpMetricsSnapshot())
        #expect(metrics.draftedTokens > 0)
        if A.draftListMaximumIDs >= 1_219, A.draftListLeadingRows == 49_152,
            A.draftListPruneMode == .off, A.draftVocabularyOverride == nil
        {
            #expect(L.snapshot().leading[0] == 49_152, "\(L.snapshot().leading)")
        }
        await speculative.shutdown()
    }
}
