import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Qwen4 bounded assistant priming", .serialized)
struct Qwen4ExpMTPPrimingTests {
    @Test func defaultPolicyIsBoundedAndRetainsExplicitRollback() {
        let key = Qwen4ExpMTPPriming.environmentFlag
        for raw in ["", "0", "-1", "8193", "1.5", "true", "999999999999999999999"] {
            #expect(Qwen4ExpMTPPriming.environmentChunkTokens(environment: [key: raw]) == 0)
        }
        #expect(Qwen4ExpMTPPriming.environmentChunkTokens(environment: [:]) == 2048)
        #expect(Qwen4ExpMTPPriming.environmentChunkTokens(environment: [key: " 2048 "]) == 2048)
        #expect(Qwen4ExpMTPPriming.environmentChunkTokens(environment: [key: "8192"]) == 8192)
        #expect(!Qwen4ExpMTPPriming.needsChunking(backlog: [], chunkTokens: 1))
        let backlog = [MLXArray.zeros([1, 7], dtype: .int32)]
        #expect(!Qwen4ExpMTPPriming.needsChunking(backlog: backlog, chunkTokens: 8))
        #expect(Qwen4ExpMTPPriming.needsChunking(backlog: backlog, chunkTokens: 7))
        #expect(!Qwen4ExpMTPPriming.needsChunking(backlog: backlog, chunkTokens: 0))

        let skipKey = Qwen4ExpMTPPriming.skipColdPromptReplayEnvironmentFlag
        let replayKey = Qwen4ExpMTPPriming.skipPromptReplayEnvironmentFlag
        #expect(Qwen4ExpMTPPriming.replayPolicy(environment: [:]) == .unprimed)
        #expect(Qwen4ExpMTPPriming.replayPolicy(environment: [skipKey: "1"]) == .coldOnly)
        #expect(
            Qwen4ExpMTPPriming.replayPolicy(environment: [replayKey: "0", skipKey: "1"]) == .full)
        #expect(
            Qwen4ExpMTPPriming.replayPolicy(environment: [replayKey: "1", skipKey: "0"])
                == .unprimed)
        #expect(Qwen4ExpMTPPriming.skipsColdPromptReplay(environment: [:]))
        for raw in ["", "0", "false", "off", "invalid"] {
            #expect(
                !Qwen4ExpMTPPriming.skipsColdPromptReplay(
                    environment: [skipKey: raw]))
        }
        for raw in ["1", "true", "YES", " on "] {
            #expect(
                Qwen4ExpMTPPriming.skipsColdPromptReplay(
                    environment: [skipKey: raw]))
        }
    }

    @Test func moeTargetsIncludingM5A3BReplayByDefaultAndSwitchesStillWin() {
        let skipKey = Qwen4ExpMTPPriming.skipColdPromptReplayEnvironmentFlag
        let replayKey = Qwen4ExpMTPPriming.skipPromptReplayEnvironmentFlag
        for type in ["qwen4_moe", "qwen4_moe_text"] {
            var target = Qwen4ExpTextConfiguration()
            target.modelType = type
            target.hiddenSize = 2048
            target.hiddenLayers = 40
            target.numExperts = 256
            target.numExpertsPerTok = 8
            #expect(target.isQwen4A3B)
            for gpu in ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra", "Apple M4"] {
                let policy = Qwen4ExpMTPPriming.defaultReplayPolicy(target, gpu: gpu)
                #expect(policy == .full, "\(gpu)")
                #expect(
                    Qwen4ExpMTPPriming.replayPolicy(environment: [:], defaultPolicy: policy)
                        == .full)
                #expect(
                    Qwen4ExpMTPPriming.replayPolicy(
                        environment: [replayKey: "1"], defaultPolicy: policy) == .unprimed)
                #expect(
                    Qwen4ExpMTPPriming.replayPolicy(
                        environment: [replayKey: "0"], defaultPolicy: policy) == .full)
            }
            target.hiddenLayers = 48
            let policy = Qwen4ExpMTPPriming.defaultReplayPolicy(target, gpu: "Apple M5 Ultra")
            #expect(policy == .full)
            #expect(
                Qwen4ExpMTPPriming.replayPolicy(environment: [:], defaultPolicy: policy) == .full)
            #expect(
                Qwen4ExpMTPPriming.replayPolicy(
                    environment: [replayKey: "1"], defaultPolicy: policy)
                    == .unprimed)
            #expect(
                Qwen4ExpMTPPriming.replayPolicy(environment: [skipKey: "1"], defaultPolicy: policy)
                    == .coldOnly)
        }
        // Flash-Next keeps its qualified carry-only head.
        for type in ["qwen4_exp", "qwen4_exp_text"] {
            var target = Qwen4ExpTextConfiguration()
            target.modelType = type
            #expect(Qwen4ExpMTPPriming.defaultReplayPolicy(target) == .unprimed)
        }
    }

    @Test func costRefreshDefaultsToTheMoEFamilyAndHonorsItsSwitch() {
        typealias A = Qwen4ExpInlineMTPAssistant
        #expect(A.resolvedCostRefresh(modelType: "qwen4_moe_text", override: nil))
        #expect(A.resolvedCostRefresh(modelType: "qwen4_moe", override: nil))
        #expect(!A.resolvedCostRefresh(modelType: "qwen4_exp_text", override: nil))
        #expect(!A.resolvedCostRefresh(modelType: "qwen4_moe_text", override: false))
        #expect(A.resolvedCostRefresh(modelType: "qwen4_exp_text", override: true))
        for raw in ["0", "false", " NO ", "off"] { #expect(A.parseSwitch(raw) == false) }
        for raw in ["1", "true", "Yes", " on "] { #expect(A.parseSwitch(raw) == true) }
        for raw in [nil, "", "2", "maybe"] as [String?] { #expect(A.parseSwitch(raw) == nil) }
    }

    @Test func draftVocabularyTiersFollowTheCommittedTokens() {
        typealias A = Qwen4ExpInlineMTPAssistant
        func rows(_ type: String, _ override: Int??, _ maximum: Int) -> Int? {
            A.resolvedDraftVocabularyRows(
                modelType: type, override: override, maximumHostToken: maximum)
        }
        #expect(rows("qwen4_moe_text", nil, -1) == 65_536)
        #expect(rows("qwen4_moe_text", nil, 65_535) == 65_536)
        #expect(rows("qwen4_moe_text", nil, 65_536) == 98_304)
        #expect(rows("qwen4_moe_text", nil, 98_303) == 98_304)
        #expect(rows("qwen4_moe_text", nil, 98_304) == 131_072)
        #expect(rows("qwen4_moe_text", nil, 151_643) == 151_680)
        #expect(rows("qwen4_moe_text", nil, 151_680) == nil)
        #expect(rows("qwen4_exp_text", nil, 10) == nil)
        #expect(rows("qwen4_moe_text", .some(nil), 10) == nil)
        #expect(rows("qwen4_exp_text", .some(4096), 10) == 4096)
        #expect(rows("qwen4_moe_text", .some(4096), 4096) == nil)
        #expect(A.resolvedDraftVocabularyEveryStep(modelType: "qwen4_moe_text", override: nil))
        #expect(!A.resolvedDraftVocabularyEveryStep(modelType: "qwen4_exp_text", override: nil))
        #expect(!A.resolvedDraftVocabularyEveryStep(modelType: "qwen4_moe_text", override: false))
        #expect(A.resolvedDraftVocabularyEveryStep(modelType: "qwen4_exp_text", override: true))
        #expect(A.qwen4MoEDraftVocabularyTiers.allSatisfy { $0 % 64 == 0 })
        #expect(A.qwen4MoEDraftVocabularyTiers.last! >= 151_643)
        // The cap keeps the last tier past it instead of the whole head.
        func capped(_ type: String, _ maximum: Int) -> Int? {
            A.resolvedDraftVocabularyRows(
                modelType: type, override: nil, maximumHostToken: maximum, capped: true)
        }
        #expect(capped("qwen4_moe_text", 65_535) == 65_536)
        #expect(capped("qwen4_moe_text", 151_680) == 151_680)
        #expect(capped("qwen4_moe_text", 248_043) == 151_680)
        #expect(capped("qwen4_exp_text", 248_043) == nil)
        #expect(
            A.resolvedDraftVocabularyRows(
                modelType: "qwen4_moe_text", override: .some(4096), maximumHostToken: 4096,
                capped: true) == nil)
    }

    /// The draft-only 4-bit head rows are the head's first rows, dequantized
    /// and requantized at group 64: the same bits as quantizing those rows'
    /// values directly.
    @Test func draftHeadRowsRequantizeTheHeadsLeadingRows() throws {
        MLXRandom.seed(4141)
        let linear = Linear(256, 1000, bias: false)
        eval(linear)
        let head = QuantizedLinear(linear, groupSize: 64, bits: 8)
        eval(head)
        let low = try #require(
            Qwen4ExpInlineMTPAssistant.makeDraftHeadRows(head, rows: 640, bits: 4))
        #expect(low.rows == 640)
        let dense = dequantized(
            head.weight[0 ..< 640], scales: head.scales[0 ..< 640],
            biases: head.biases.map { $0[0 ..< 640] }, groupSize: 64, bits: 8, mode: .affine)
        let reference = quantized(dense, groupSize: 64, bits: 4, mode: .affine)
        #expect(arrayEqual(low.weight, reference.wq).item(Bool.self))
        #expect(arrayEqual(low.scales, reference.scales).item(Bool.self))
        #expect(
            arrayEqual(try #require(low.biases), try #require(reference.biases)).item(Bool.self))
        // More rows than the head has: all of them. Not a lower width: nil.
        #expect(
            Qwen4ExpInlineMTPAssistant.makeDraftHeadRows(head, rows: 5000, bits: 4)?.rows == 1000)
        #expect(Qwen4ExpInlineMTPAssistant.makeDraftHeadRows(head, rows: 640, bits: 8) == nil)
        // The low-bit rows score close to the head's own rows.
        let x = MLXRandom.normal([1, 1, 256]).asType(.float32)
        let full = head(x)[0..., 0..., 0 ..< 640]
        let approx = quantizedMM(
            x, low.weight, scales: low.scales, biases: low.biases, transpose: true,
            groupSize: 64, bits: 4, mode: .affine)
        #expect(approx.shape == full.shape)
        let error = abs(approx - full).max().item(Float.self)
        let scale = abs(full).max().item(Float.self)
        #expect(error < 0.1 * scale)
    }

    @Test func fragmentsCrossChunksWithoutDroppingOrDuplicatingSeed() {
        let tokens = [
            MLXArray([Int32(0), 1, 2]).reshaped([1, 3]),
            MLXArray([Int32(3)]).reshaped([1, 1]),
            MLXArray([Int32(4), 5, 6, 7, 8]).reshaped([1, 5]),
        ]
        let hidden = tokens.map { $0.asType(.float32).expandedDimensions(axis: -1) }
        var seen: [Int32] = []
        var widths: [Int] = []
        var materialized = 0
        let result = Qwen4ExpMTPPriming.forward(
            hidden: hidden, tokens: tokens, chunkTokens: 4,
            forward: { h, t in
                #expect(materialized == widths.count)
                widths.append(t.dim(1))
                seen += t.asArray(Int32.self)
                #expect(h.asArray(Float.self) == t.asArray(Int32.self).map(Float.init))
                return (h, h)
            },
            materialize: { output in
                eval(output.mixed, output.residual)
                materialized += 1
            })
        #expect(widths == [4, 4, 1])
        #expect(seen == Array(Int32(0) ... Int32(8)))
        #expect(result.residual.asArray(Float.self) == [8])
    }

    private func configuration() -> Qwen4ExpTextConfiguration {
        var c = Qwen4ExpTextConfiguration()
        c.hiddenSize = 32
        c.hiddenLayers = 1
        c.attentionHeads = 2
        c.kvHeads = 1
        c.headDim = 16
        c.vocabularySize = 64
        c.maxPositionEmbeddings = 128
        c.fullAttentionInterval = 1
        c.layerTypes = ["qwen_sparse_attention"]
        c.hcCount = 2
        c.hcLowrank = 8
        c.pleLayerIds = []
        c.pleEmbedDim = 32
        c.indexerNHeads = 2
        c.indexerKVHeads = 1
        c.indexerHeadDim = 8
        c.indexerBudget = 16
        c.indexerCompressRatio = 4
        c.numExperts = 1
        c.numExpertsPerTok = 1
        c.sharedExpertIntermediateSize = 16
        c.moeIntermediateSize = 16
        c.mropeSection = [2, 1, 1]
        c.partialRotaryFactor = 0.25
        c.mtpNumHiddenLayers = 1
        return c
    }

    private func fixture() throws -> (Qwen4ExpInlineMTPAssistant, Qwen4ExpInlineMTPAssistant) {
        let c = configuration()
        MLXRandom.seed(8421)
        let target = Qwen4ExpTextModel(c)
        let whole = try Qwen4ExpInlineMTPAssistant(
            configuration: c, blockSize: 3,
            target: target, verificationMode: .rectangularExact, primeChunkTokens: 0,
            skipColdPromptReplay: false)
        let chunked = try Qwen4ExpInlineMTPAssistant(
            configuration: c, blockSize: 3,
            target: target, verificationMode: .rectangularExact, primeChunkTokens: 8,
            skipColdPromptReplay: false)
        chunked.update(parameters: whole.parameters())
        eval(target.parameters(), whole.parameters(), chunked.parameters())
        return (whole, chunked)
    }

    private func coldAssistant(skip: Bool) throws -> Qwen4ExpInlineMTPAssistant {
        let c = configuration()
        MLXRandom.seed(8421)
        let target = Qwen4ExpTextModel(c)
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: c, blockSize: 3, target: target,
            verificationMode: .rectangularExact, primeChunkTokens: 0,
            skipColdPromptReplay: skip)
        eval(target.parameters(), assistant.parameters())
        return assistant
    }

    private func observe(
        _ assistant: Qwen4ExpInlineMTPAssistant,
        _ state: any CBv2MTPRequestState, range: Range<Int>
    ) {
        let tokens = MLXArray(range.map { Int32($0 % 64) }).reshaped([1, range.count])
        let hidden = MLXArray(
            (range.lowerBound * 64 ..< range.upperBound * 64).map {
                Float($0 % 37) / 100
            }, [1, range.count, 64]
        ).asType(.bfloat16)
        assistant.observeCommittedTarget(.init(tokens: tokens, hidden: hidden), requestState: state)
    }

    private func draft(
        _ assistant: Qwen4ExpInlineMTPAssistant,
        _ state: any CBv2MTPRequestState, seed: Int32
    ) -> MLXArray {
        let result = assistant.draftStep(
            tokens: MLXArray([seed]).reshaped([1, 1]),
            hidden: MLXArray.ones([1, 1, 64], dtype: .bfloat16) * 0.25,
            shortlist: nil, requestState: state)
        eval([result.tokens, result.hidden] + assistant.evaluationTargets(for: state))
        #expect(result.tokens.item(Int32.self) >= 0 && result.tokens.item(Int32.self) < 64)
        return result.hidden
    }

    private func settle(
        _ assistant: Qwen4ExpInlineMTPAssistant,
        _ state: any CBv2MTPRequestState
    ) {
        assistant.finalizeRound(
            requestState: state, confirmedInputTokens: 1,
            committedDraftTokens: MLXArray.zeros([1, 0], dtype: .int32),
            committedTargetHidden: MLXArray.zeros([1, 0, 64], dtype: .bfloat16))
    }

    private func near(_ lhs: MLXArray, _ rhs: MLXArray) {
        #expect(lhs.shape == rhs.shape)
        #expect(
            allClose(lhs.asType(.float32), rhs.asType(.float32), rtol: 0.02, atol: 0.02).item(
                Bool.self))
    }

    @Test func tinyAssistantWholeVsChunkedRolloverRestoreAndSuffix() throws {
        let (whole, chunked) = try fixture()
        let reference = whole.makeRequestState()
        let candidate = chunked.makeRequestState()
        defer {
            whole.releaseRequestState(reference)
            chunked.releaseRequestState(candidate)
        }
        for range in [0 ..< 7, 7 ..< 19, 19 ..< 25] {
            observe(whole, reference, range: range)
            observe(chunked, candidate, range: range)
        }
        // Crosses dense/sparse QSA and multiple compressed-index frontiers.
        // Assistant numerical closeness is not a target-token parity claim.
        near(draft(whole, reference, seed: 25), draft(chunked, candidate, seed: 25))
        settle(whole, reference)
        settle(chunked, candidate)
        let a = try whole.snapshotRequestState(reference)
        let b = try chunked.snapshotRequestState(candidate)
        #expect(a.committedInputCount == 25 && b.committedInputCount == 25)
        near(a.cacheLayers[0].keys, b.cacheLayers[0].keys)
        near(a.cacheLayers[0].values, b.cacheLayers[0].values)
        let ai = try #require(a.cacheLayers[0].qwen4Indexer)
        let bi = try #require(b.cacheLayers[0].qwen4Indexer)
        #expect(ai.tokenCount == bi.tokenCount && ai.pooledIndexBlocks == bi.pooledIndexBlocks)
        near(ai.indexKeys, bi.indexKeys)
        #expect(ai.positionIds.asArray(Int64.self) == bi.positionIds.asArray(Int64.self))
        if let ap = ai.pooledIndexKeys, let bp = bi.pooledIndexKeys { near(ap, bp) }
        let restored = try chunked.restoreRequestState(from: b)
        defer { chunked.releaseRequestState(restored) }
        for state in [candidate, restored] { observe(chunked, state, range: 26 ..< 39) }
        let next = draft(chunked, candidate, seed: 39)
        let resumed = draft(chunked, restored, seed: 39)
        #expect(next.asArray(Float.self) == resumed.asArray(Float.self))
        chunked.discardRound(requestState: candidate)
        chunked.discardRound(requestState: restored)
        #expect(candidate.stagedInputCount == 0 && restored.stagedInputCount == 0)
        #expect(candidate.committedInputCount == restored.committedInputCount)
        // Discard restores trusted input ownership; retrying the same transition
        // from two restored copies must still agree after the cursor rollback.
        let retried = draft(chunked, candidate, seed: 40)
        let retriedCopy = draft(chunked, restored, seed: 40)
        #expect(retried.asArray(Float.self) == retriedCopy.asArray(Float.self))
        settle(chunked, candidate)
        settle(chunked, restored)
    }

    @Test func coldSkipUsesOnlyCarryAndPreservesWarmCheckpointReplay() throws {
        let assistant = try coldAssistant(skip: true)
        let cold = assistant.makeRequestState()
        defer { assistant.releaseRequestState(cold) }
        observe(assistant, cold, range: 0 ..< 25)

        // Capturing remains legacy-compatible before the first cold round.
        let stateSnapshot = try assistant.snapshotRequestState(cold)
        let prefix = try #require(
            assistant.capturePrefixCheckpoint(
                requestState: cold, targetInputCount: 25))
        let warm = try #require(assistant.restorePrefixCheckpoint(prefix))
        let resumed = try assistant.restoreRequestState(from: stateSnapshot)
        defer {
            assistant.releaseRequestState(warm)
            assistant.releaseRequestState(resumed)
        }

        _ = draft(assistant, cold, seed: 25)
        _ = draft(assistant, warm, seed: 25)
        _ = draft(assistant, resumed, seed: 25)
        settle(assistant, cold)
        settle(assistant, warm)
        settle(assistant, resumed)

        let coldSettled = try assistant.snapshotRequestState(cold)
        let warmSettled = try assistant.snapshotRequestState(warm)
        let resumedSettled = try assistant.snapshotRequestState(resumed)
        #expect(coldSettled.cacheLayers[0].offset == 1)
        #expect(coldSettled.committedInputCount == 25)
        #expect(coldSettled.logicalInputBase == 24)
        // Restored prefix and settled-state snapshots deliberately retain the
        // established whole-history replay; this flag is cold-only, not a warm
        // suffix-replay equivalence claim.
        #expect(warmSettled.cacheLayers[0].offset == 25)
        #expect(resumedSettled.cacheLayers[0].offset == 25)
        #expect(warmSettled.logicalInputBase == 0)
        #expect(resumedSettled.logicalInputBase == 0)
        #expect(warmSettled.committedInputCount == coldSettled.committedInputCount)
        #expect(resumedSettled.committedInputCount == coldSettled.committedInputCount)
    }

    @Test func boundedPrimingReplaysOnlyTheNewestPairs() throws {
        let c = configuration()
        MLXRandom.seed(8421)
        let target = Qwen4ExpTextModel(c)
        let bounded = try Qwen4ExpInlineMTPAssistant(
            configuration: c, blockSize: 3, target: target,
            verificationMode: .rectangularExact, primeChunkTokens: 0,
            skipColdPromptReplay: false, primeTokenLimit: 8)
        let whole = try Qwen4ExpInlineMTPAssistant(
            configuration: c, blockSize: 3, target: target,
            verificationMode: .rectangularExact, primeChunkTokens: 0,
            skipColdPromptReplay: false, primeTokenLimit: 0)
        whole.update(parameters: bounded.parameters())
        eval(target.parameters(), bounded.parameters(), whole.parameters())
        #expect(bounded.primeTokenLimit == 8 && whole.primeTokenLimit == 0)

        let state = bounded.makeRequestState()
        let reference = whole.makeRequestState()
        defer {
            bounded.releaseRequestState(state)
            whole.releaseRequestState(reference)
        }
        // 24 trusted pairs plus the carry: the bounded head replays the newest
        // seven pairs and the carry; the reference sees only those pairs.
        observe(bounded, state, range: 0 ..< 25)
        observe(whole, reference, range: 17 ..< 25)
        let first = draft(bounded, state, seed: 25)
        let expected = draft(whole, reference, seed: 25)
        #expect(first.asArray(Float.self) == expected.asArray(Float.self))
        // Discard restores the whole trusted history (the carry included) for
        // the next round, which still replays only the newest eight inputs.
        bounded.discardRound(requestState: state)
        #expect(state.committedInputCount == 25 && state.stagedInputCount == 0)
        _ = draft(bounded, state, seed: 26)
        settle(bounded, state)
        let settled = try bounded.snapshotRequestState(state)
        #expect(settled.cacheLayers[0].offset == 8)
        #expect(settled.logicalInputBase == 18)
        #expect(settled.committedInputCount == 26)
        // A warm head is never bounded again.
        observe(bounded, state, range: 26 ..< 40)
        _ = draft(bounded, state, seed: 40)
        settle(bounded, state)
        #expect(try bounded.snapshotRequestState(state).cacheLayers[0].offset == 8 + 14)
        #expect(
            Qwen4ExpInlineMTPAssistant.resolvedPrimeTokens(
                modelType: "qwen4_moe_text", override: nil, shortPrime: true) == 512)
        #expect(
            Qwen4ExpInlineMTPAssistant.resolvedPrimeTokens(
                modelType: "qwen4_moe_text", override: 4096) == 4096)
        #expect(
            Qwen4ExpInlineMTPAssistant.resolvedPrimeTokens(
                modelType: "qwen4_moe_text", override: 0) == 0)
        #expect(
            Qwen4ExpInlineMTPAssistant.resolvedPrimeTokens(
                modelType: "qwen4_exp_text", override: nil) == 0)
    }

    @Test func checkpointPolicyRequiresExactA3BAndM5() {
        for type in ["qwen4_moe", "qwen4_moe_text", "qwen4_moe_other", "qwen4_exp_text"] {
            for gpu in ["Apple M4", "Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra"] {
                let enabled = gpu != "Apple M4" && ["qwen4_moe", "qwen4_moe_text"].contains(type)
                let p = Qwen4CheckpointPolicy(modelType: type, gpu: gpu, environment: [:])
                let flags = [
                    p.grid, p.dualTier, p.shortPrime, p.tailCodec, p.trim, p.restoreHostHistory,
                ]
                #expect(flags.allSatisfy { $0 == enabled })
                let limit = Qwen4ExpInlineMTPAssistant.resolvedPrimeTokens(
                    modelType: type, override: nil, shortPrime: p.shortPrime)
                #expect(limit == (enabled ? 512 : (type == "qwen4_exp_text" ? 0 : 4096)))
            }
        }
        func off(_ key: String) -> Qwen4CheckpointPolicy {
            .init(
                modelType: "qwen4_moe", gpu: "Apple M5",
                environment: ["DARKBLOOM_QWEN4_" + key: "0"])
        }
        #expect(!off("CHECKPOINT_GRID").grid)
        #expect(!off("CHECKPOINT_DUAL_TIER").dualTier)
        #expect(!off("MTP_SHORT_PRIME").shortPrime)
        #expect(!off("MTP_RESTORE_HOST").restoreHostHistory)
        #expect(!off("MTP_TAIL_V2").tailCodec && !off("MTP_TAIL_V2").trim)
        #expect(!off("MTP_TRIM_BACKLOG").trim && off("MTP_TRIM_BACKLOG").tailCodec)
    }

    @Test func observeCommittedTargetTrimsColdBacklogPastPrimeLimit() throws {
        var c = configuration()
        c.modelType = "qwen4_moe_text"
        MLXRandom.seed(8422)
        let target = Qwen4ExpTextModel(c)
        let bounded = try Qwen4ExpInlineMTPAssistant(
            configuration: c, blockSize: 3, target: target,
            verificationMode: .rectangularExact, primeChunkTokens: 0,
            skipColdPromptReplay: false, primeTokenLimit: 8,
            checkpointGPU: "Apple M5", checkpointEnvironment: [:])
        let reference = try Qwen4ExpInlineMTPAssistant(
            configuration: c, blockSize: 3, target: target,
            verificationMode: .rectangularExact, primeChunkTokens: 0,
            skipColdPromptReplay: false, primeTokenLimit: 0)
        reference.update(parameters: bounded.parameters())
        eval(target.parameters(), bounded.parameters(), reference.parameters())

        let state = bounded.makeRequestState()
        let refState = reference.makeRequestState()
        defer {
            bounded.releaseRequestState(state)
            reference.releaseRequestState(refState)
        }
        let typed = try #require(state as? Qwen4ExpInlineMTPAssistant.RequestState)
        var bytesAfterSecondChunk = 0
        for (index, range) in [0 ..< 10, 10 ..< 20, 20 ..< 30, 30 ..< 40].enumerated() {
            observe(bounded, state, range: range)
            let maintenance = bounded.historyMaintenanceTargets(requestState: state)
            #expect(!maintenance.isEmpty)
            #expect(bounded.historyMaintenanceTargets(requestState: state).isEmpty)
            eval(maintenance + bounded.evaluationTargets(for: state))
            #expect(typed.backlogInputCount == 8)
            #expect(typed.committedInputCount == range.upperBound - 1)
            #expect(typed.logicalInputBase == (range.upperBound - 1) - 8)
            if index == 1 {
                bytesAfterSecondChunk = typed.materializedBytes
            } else if index > 1 {
                // Live backlog stays flat across subsequent prompt chunks.
                #expect(typed.materializedBytes <= bytesAfterSecondChunk)
            }
        }
        // Reference observes only the newest 8 tokens (7 backlog pairs + frontier)
        // matching what the bounded cold head replays with the carry.
        observe(reference, refState, range: 32 ..< 40)
        let actual = draft(bounded, state, seed: 40)
        let expected = draft(reference, refState, seed: 40)
        #expect(actual.asArray(Float.self) == expected.asArray(Float.self))
    }

    @Test func coldSkipDiscardRestoresTrustedHistoryForRetry() throws {
        let assistant = try coldAssistant(skip: true)
        let state = assistant.makeRequestState()
        defer { assistant.releaseRequestState(state) }
        observe(assistant, state, range: 0 ..< 8)

        _ = draft(assistant, state, seed: 8)
        assistant.discardRound(requestState: state)
        let rolledBack = try assistant.snapshotRequestState(state)
        #expect(rolledBack.cacheLayers[0].offset == 0)
        #expect(rolledBack.backlogTokens.reduce(0) { $0 + $1.dim(1) } == 8)
        #expect(rolledBack.committedInputCount == 8)

        _ = draft(assistant, state, seed: 9)
        settle(assistant, state)
        let retried = try assistant.snapshotRequestState(state)
        #expect(retried.cacheLayers[0].offset == 1)
        #expect(retried.committedInputCount == 9)
        #expect(retried.logicalInputBase == 8)
    }

    @Test func coldSkipStateIsRequestLocal() throws {
        let assistant = try coldAssistant(skip: true)
        let first = assistant.makeRequestState()
        let second = assistant.makeRequestState()
        defer {
            assistant.releaseRequestState(first)
            assistant.releaseRequestState(second)
        }
        observe(assistant, first, range: 0 ..< 12)
        observe(assistant, second, range: 0 ..< 4)
        _ = draft(assistant, first, seed: 12)
        _ = draft(assistant, second, seed: 4)
        settle(assistant, first)
        settle(assistant, second)
        let firstSnapshot = try assistant.snapshotRequestState(first)
        let secondSnapshot = try assistant.snapshotRequestState(second)
        #expect(firstSnapshot.cacheLayers[0].offset == 1)
        #expect(secondSnapshot.cacheLayers[0].offset == 1)
        #expect(firstSnapshot.committedInputCount == 12)
        #expect(secondSnapshot.committedInputCount == 4)
    }
}
