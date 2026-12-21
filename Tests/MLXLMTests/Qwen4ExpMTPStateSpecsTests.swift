import Cmlx
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `DARKBLOOM_QWEN4_MTP_STATE_SPECS` with `DARKBLOOM_QWEN4_MTP_HISTORY_COMPACT`:
/// the Lightning head's declared request state
/// (`Qwen4ExpInlineMTPAssistant.stateAllocationSpecs`) never prices a family
/// below what it holds, and compacting its queued history changes no draft.
/// Tiny random modules only.
@Suite
struct Qwen4ExpMTPStateSpecsTests {
    private func tinyConfig(modelType: String = "qwen4_moe_text") -> Qwen4ExpTextConfiguration {
        var args = Qwen4ExpTextConfiguration()
        args.modelType = modelType
        args.hiddenSize = 32
        args.hiddenLayers = 1
        args.attentionHeads = 2
        args.kvHeads = 1
        args.headDim = 16
        args.linearNumValueHeads = 2
        args.linearNumKeyHeads = 1
        args.linearKeyHeadDim = 8
        args.linearValueHeadDim = 8
        args.vocabularySize = 64
        args.maxPositionEmbeddings = 1 << 16
        args.fullAttentionInterval = 1
        args.layerTypes = ["qwen_sparse_attention"]
        args.hcCount = 2
        args.hcLowrank = 8
        args.pleLayerIds = []
        args.pleEmbedDim = 32
        args.indexerNHeads = 2
        args.indexerKVHeads = 1
        args.indexerHeadDim = 8
        // Every key inside the budget: the dense QSA path at these lengths.
        args.indexerBudget = 8192
        args.indexerCompressRatio = 4
        args.numExperts = 1
        args.numExpertsPerTok = 1
        args.sharedExpertIntermediateSize = 16
        args.moeIntermediateSize = 16
        args.mropeSection = [2, 1, 1]
        args.partialRotaryFactor = 0.25
        args.mtpNumHiddenLayers = 1
        return args
    }

    private func roundUp(_ value: Int, _ granularity: Int) -> Int {
        (value + granularity - 1) / granularity * granularity
    }

    /// Bytes `specs` declare at `tokens`, before allocator rounding.
    private func declared(_ specs: [CBv2AuxiliaryAllocationSpec], tokens: Int) -> Int {
        specs.reduce(0) { total, spec in
            total + roundUp(tokens + spec.tokenPadding, spec.tokenGranularity)
                * spec.bytesPerToken * spec.allocationCount
        }
    }

    @Test("A3B geometry: the declared families and their linear rate")
    func a3bGeometry() throws {
        var args = Qwen4ExpTextConfiguration()
        args.modelType = "qwen4_moe_text"
        args.kvHeads = 2
        args.headDim = 256
        args.hcCount = 4
        args.hiddenSize = 2048
        args.indexerKVHeads = 1
        args.indexerHeadDim = 128
        args.indexerCompressRatio = 4
        let specs = try #require(
            Qwen4ExpInlineMTPAssistant.stateAllocationSpecs(
                configuration: args, layerCount: 1, elementBytes: 2, contextCopy: true))
        #expect(specs.map(\.bytesPerToken) == [1024, 1024, 512, 24, 128, 16384, 4, 160])
        #expect(specs.map(\.allocationCount) == [2, 2, 3, 3, 4, 1, 1, 1])
        #expect(specs.map(\.tokenGranularity) == [256, 256, 8192, 8192, 8192, 1, 1, 1])
        // K/V and index families pad one allocation step plus the chained drafts.
        let drafts = Qwen4ExpInlineMTPAssistant.maximumChainedDraftTokens
        #expect(
            specs.map(\.tokenPadding)
                == [256 + drafts, 256 + drafts, 8192 + drafts, 8192 + drafts, 8192 + drafts, 528, 528, 0])
        #expect(specs.map(\.partitioned) == [false, false, false, false, false, true, true, false])
        #expect(Qwen4ExpInlineMTPAssistant.declaredBytesPerToken(specs) == 22_764)
        let withoutCopy = try #require(
            Qwen4ExpInlineMTPAssistant.stateAllocationSpecs(
                configuration: args, layerCount: 1, elementBytes: 2, contextCopy: false))
        #expect(withoutCopy.count == specs.count - 1)
    }

    @Test("the switch: on for qwen4_moe, off for Flash-Next, either way when set")
    func switchResolution() throws {
        typealias A = Qwen4ExpInlineMTPAssistant
        #expect(A.resolvedStateSpecs(modelType: "qwen4_moe_text", override: nil))
        #expect(!A.resolvedStateSpecs(modelType: "qwen4_exp_text", override: nil))
        #expect(!A.resolvedStateSpecs(modelType: "qwen4_moe_text", override: false))
        #expect(A.resolvedStateSpecs(modelType: "qwen4_exp_text", override: true))
        #expect(A.resolvedHistoryCompact(modelType: "qwen4_moe_text", override: nil))
        #expect(!A.resolvedHistoryCompact(modelType: "qwen4_exp_text", override: nil))
        #expect(!A.resolvedHistoryCompact(modelType: "qwen4_moe_text", override: false))
        #expect(A.resolvedHistoryCompact(modelType: "qwen4_exp_text", override: true))
        guard A.stateSpecsOverride == nil, A.historyCompactOverride == nil else { return }

        let moe = tinyConfig()
        let declaring = try A(
            configuration: moe, blockSize: 3, target: Qwen4ExpTextModel(moe),
            verificationMode: .rectangular, skipColdPromptReplay: false)
        let specs = try #require(declaring.requestStateAllocationSpecs)
        #expect(declaring.requestStateBytesPerToken == A.declaredBytesPerToken(specs))
        #expect(declaring.compactsHistory)

        let flash = tinyConfig(modelType: "qwen4_exp_text")
        let undeclared = try A(
            configuration: flash, blockSize: 3, target: Qwen4ExpTextModel(flash),
            verificationMode: .rectangular, skipColdPromptReplay: false)
        #expect(undeclared.requestStateAllocationSpecs == nil)
        #expect(!undeclared.compactsHistory)
        #expect(
            undeclared.historyMaintenanceTargets(requestState: undeclared.makeRequestState())
                .isEmpty)
        // Tiny random norms are float32.
        #expect(
            undeclared.requestStateBytesPerToken
                == A.stateBytesPerToken(
                    configuration: flash, layerCount: 1, cacheElementBytes: 4,
                    hiddenElementBytes: 4))

        // An unchunked cold replay holds a whole-backlog head output: undeclared.
        let unchunked = try A(
            configuration: moe, blockSize: 3, target: Qwen4ExpTextModel(moe),
            verificationMode: .rectangular, primeChunkTokens: 0, skipColdPromptReplay: false)
        #expect(unchunked.requestStateAllocationSpecs == nil)
    }

    @Test("a growth step bounds the head rows; no step keeps doubling")
    func growthStepCapacity() {
        typealias KV = CBv2FullSequenceKV
        #expect(KV.grownCapacity(current: 256, needed: 257, step: nil) == 512)
        #expect(KV.grownCapacity(current: 256, needed: 3000, step: nil) == 3000)
        #expect(KV.grownCapacity(current: 256, needed: 257, step: 256) == 512)
        #expect(KV.grownCapacity(current: 4096, needed: 4097, step: 256) == 4608)
        #expect(KV.grownCapacity(current: 4096, needed: 9000, step: 256) == 9216)
        var capacity = 256
        for needed in 257 ... 70_000 where needed > capacity {
            capacity = KV.grownCapacity(current: capacity, needed: needed, step: 256)
            #expect(capacity <= (needed + 255) / 256 * 256 + 256)
        }
    }

    @Test("head K/V growth stays within its family: steady, growing and copied")
    func headCacheGrowthBound() throws {
        let args = tinyConfig()
        let specs = try #require(
            Qwen4ExpInlineMTPAssistant.stateAllocationSpecs(
                configuration: args, layerCount: 1, elementBytes: 4, contextCopy: false))
        let kv = Array(specs[0 ..< 2])
        let drafts = Qwen4ExpInlineMTPAssistant.maximumChainedDraftTokens
        let row = CBv2FullSequenceKV(
            promptLength: 0, maxLength: args.maxPositionEmbeddings,
            kvHeads: args.kvHeads, headDim: args.headDim,
            growthStep: Qwen4ExpInlineMTPAssistant.cacheAllocationStep)
        func append(_ count: Int) {
            let k = MLXArray.zeros([1, args.kvHeads, count, args.headDim], dtype: .float32)
            let before = row.byteCount
            _ = row.update(keys: k, values: k)
            eval(row.cbv2InnerState())
            let after = row.byteCount
            // Committed tokens can trail the rows held by the in-flight drafts.
            let tokens = max(0, row.absoluteOffset - drafts)
            let bound = declared(kv, tokens: tokens)
            // Steady, plus a non-donating append's copy of both buffers.
            #expect(2 * after <= bound, "rows \(row.absoluteOffset)")
            if after != before {
                #expect(before + after <= bound, "growth at rows \(row.absoluteOffset)")
            }
        }
        for _ in 0 ..< 600 { append(1) }
        for count in [3, 255, 2048, 2048, 4097, 1, 1, 30_000, 1] { append(count) }
        #expect(row.absoluteOffset == 39_054)
    }

    @Test("index side-state growth stays within its families")
    func indexGrowthBound() throws {
        let args = tinyConfig()
        let specs = try #require(
            Qwen4ExpInlineMTPAssistant.stateAllocationSpecs(
                configuration: args, layerCount: 1, elementBytes: 4, contextCopy: false))
        let raw = specs[2]
        let pooled = specs[4]
        let step = Qwen4ExpPooledIndex.tokenStep
        let ratio = args.indexerCompressRatio
        let drafts = Qwen4ExpInlineMTPAssistant.maximumChainedDraftTokens
        func rows(_ spec: CBv2AuxiliaryAllocationSpec, _ tokens: Int) -> Int {
            spec.allocationCount * roundUp(tokens + spec.tokenPadding, spec.tokenGranularity)
        }
        // Raw keys / positions: appends of 1 ... 2,048 rows, and after a
        // rollback the bank rebuilt from the logical view's length.
        var capacity = 0
        var held = 0
        var appends = 0
        while held < 120_000 {
            appends += 1
            let length = appends % 97 == 0 ? 2048 : 1 + appends % 7
            let current = appends % 5 == 0 ? held : capacity
            let needed = held + length
            let grown = Qwen4ExpIndexCapacity.growthCapacity(
                current: current, needed: needed, step: step)
            let tokens = max(0, needed - drafts)
            // Current, successor, and a non-donating copy of the successor.
            #expect(capacity + 2 * grown <= rows(raw, tokens), "needed \(needed)")
            capacity = grown
            held = needed
        }
        // Pooled keys: doubling from one step of blocks.
        var blocksCapacity = 0
        for blocks in stride(from: 1, through: 40_000, by: 3) {
            // The bank grows only when the completed blocks outrun it
            // (`Qwen4ExpPooledIndex.extend`).
            let grown =
                blocks > blocksCapacity
                ? Qwen4ExpPooledIndex.growthCapacity(
                    current: blocksCapacity, needed: blocks, step: step / ratio)
                : blocksCapacity
            let tokens = max(0, blocks * ratio - drafts)
            let live = max(blocksCapacity + grown, 2 * grown) * ratio
            #expect(live <= rows(pooled, tokens), "blocks \(blocks)")
            blocksCapacity = grown
        }
    }

    @Test("the whole request state stays within the declaration across rounds")
    func requestStateWithinDeclaration() throws {
        let args = tinyConfig()
        let target = Qwen4ExpTextModel(args)
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: args, blockSize: 3, target: target,
            verificationMode: .rectangular, primeChunkTokens: 256,
            skipColdPromptReplay: false, primeTokenLimit: 1024)
        // Weights must be final before the first decode (see
        // Qwen4ExpLightningMTPTests.fiveDraftChainRollback).
        eval(target, assistant)
        let specs = try #require(
            Qwen4ExpInlineMTPAssistant.stateAllocationSpecs(
                configuration: args, layerCount: 1, elementBytes: 4,
                contextCopy: assistant.usesContextCopy))
        let width = args.hcCount * args.hiddenSize
        for prompt in [1, 300, 5000] {
            let state = assistant.makeRequestState()
            defer { assistant.releaseRequestState(state) }
            var observed = 0
            while observed < prompt {
                let count = min(1000, prompt - observed)
                assistant.observeCommittedTarget(
                    CBv2MTPCommittedTargetObservation(
                        tokens: MLXArray((0 ..< count).map { Int32(($0 + observed) % 60) })
                            .reshaped([1, count]),
                        hidden: MLXRandom.normal([1, count, width])),
                    requestState: state)
                observed += count
            }
            eval(assistant.evaluationTargets(for: state))
            #expect(
                state.materializedBytes <= declared(specs, tokens: state.committedInputCount),
                "prompt \(prompt) before the first round")
            for round in 0 ..< 40 {
                var token = MLXArray([Int32(7 + round % 5)]).reshaped([1, 1])
                var hidden = MLXRandom.normal([1, 1, width])
                for _ in 0 ..< 3 {
                    let output = assistant.draftStep(
                        tokens: token, hidden: hidden, shortlist: nil, requestState: state)
                    token = output.tokens.reshaped([1, 1])
                    hidden = output.hidden
                }
                eval(assistant.evaluationTargets(for: state))
                let tokens = state.committedInputCount
                #expect(
                    state.materializedBytes <= declared(specs, tokens: tokens),
                    "prompt \(prompt) round \(round) in flight")
                assistant.finalizeRound(
                    requestState: state, confirmedInputTokens: 2,
                    committedDraftTokens: MLXArray([Int32(3)]).reshaped([1, 1]),
                    committedTargetHidden: MLXRandom.normal([1, 1, width]))
                eval(assistant.evaluationTargets(for: state))
                #expect(
                    state.materializedBytes <= declared(specs, tokens: state.committedInputCount),
                    "prompt \(prompt) round \(round) settled")
            }
        }
    }

    /// `count` single-row observations, each a view of its own `[4, 1, W]`
    /// step buffer the way ordinary-decode history hands them over.
    private func observeDecodeViews(
        _ assistant: Qwen4ExpInlineMTPAssistant, state: any CBv2MTPRequestState,
        count: Int, width: Int, seed: Int, compacting: Bool
    ) -> Int {
        var compactions = 0
        for step in 0 ..< count {
            MLXRandom.seed(UInt64(seed + step))
            let batchHidden = MLXRandom.normal([4, 1, width])
            let batchTokens = MLXArray((0 ..< 4).map { Int32((step + $0) % 60) }).reshaped([4, 1])
            eval(batchHidden, batchTokens)
            assistant.observeCommittedTarget(
                CBv2MTPCommittedTargetObservation(
                    tokens: batchTokens[1 ..< 2, 0...], hidden: batchHidden[1 ..< 2, 0..., 0...]),
                requestState: state)
            if compacting {
                let targets = assistant.historyMaintenanceTargets(requestState: state)
                if !targets.isEmpty {
                    compactions += 1
                    eval(targets)
                }
            }
        }
        return compactions
    }

    @Test("compaction copies every eight queued views and changes no draft")
    func compactionKeepsDrafts() throws {
        let args = tinyConfig()
        let target = Qwen4ExpTextModel(args)
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: args, blockSize: 3, target: target,
            verificationMode: .rectangular, primeChunkTokens: 256,
            skipColdPromptReplay: false, primeTokenLimit: 1024)
        eval(target, assistant)
        let width = args.hcCount * args.hiddenSize
        let compacted = assistant.makeRequestState()
        let plain = assistant.makeRequestState()
        defer {
            assistant.releaseRequestState(compacted)
            assistant.releaseRequestState(plain)
        }
        for state in [compacted, plain] {
            assistant.observeCommittedTarget(
                CBv2MTPCommittedTargetObservation(
                    tokens: MLXArray((0 ..< 40).map { Int32($0 % 60) }).reshaped([1, 40]),
                    hidden: MLXRandom.normal([1, 40, width], key: MLXRandom.key(3))),
                requestState: state)
        }
        let compactions = observeDecodeViews(
            assistant, state: compacted, count: 21, width: width, seed: 100, compacting: true)
        _ = observeDecodeViews(
            assistant, state: plain, count: 21, width: width, seed: 100, compacting: false)
        #expect(compactions == 2)
        let c = try #require(compacted as? Qwen4ExpInlineMTPAssistant.RequestState)
        let p = try #require(plain as? Qwen4ExpInlineMTPAssistant.RequestState)
        #expect(c.committedInputCount == p.committedInputCount)
        #expect(c.backlogTokens.count == p.backlogTokens.count - 2 * 8 + 2)
        #expect(Qwen4ExpInlineMTPAssistant.trailingHistoryViews(c.backlogTokens) < 8)
        let joined = { (parts: [MLXArray]) in concatenated(parts, axis: 1) }
        #expect(
            joined(c.backlogTokens).asArray(Int32.self)
                == joined(p.backlogTokens).asArray(Int32.self))
        #expect(
            joined(c.backlogHidden).asArray(Float.self)
                == joined(p.backlogHidden).asArray(Float.self))
        let token = MLXArray([Int32(9)]).reshaped([1, 1])
        let hidden = MLXRandom.normal([1, 1, width], key: MLXRandom.key(5))
        var outputs: [(MLXArray, MLXArray)] = []
        for state in [compacted, plain] {
            var t = token
            var h = hidden
            var drafts: [MLXArray] = []
            for _ in 0 ..< 3 {
                let output = assistant.draftStep(
                    tokens: t, hidden: h, shortlist: nil, requestState: state)
                t = output.tokens.reshaped([1, 1])
                h = output.hidden
                drafts.append(output.tokens)
            }
            outputs.append((concatenated(drafts), h))
        }
        eval(outputs.flatMap { [$0.0, $0.1] })
        #expect(outputs[0].0.asArray(Int32.self) == outputs[1].0.asArray(Int32.self))
        #expect(outputs[0].1.asArray(Float.self) == outputs[1].1.asArray(Float.self))
        assistant.discardRound(requestState: compacted)
        assistant.discardRound(requestState: plain)
    }

    @Test("step-observed history: on for qwen4_moe only; mid-round and prompt rows untouched")
    func stepObservedHistoryScope() throws {
        typealias A = Qwen4ExpInlineMTPAssistant
        let resolvers: [(String, Bool?) -> Bool] = [
            A.resolvedStepCompact(modelType:override:),
            A.resolvedStepHistoryStorage(modelType:override:),
        ]
        for resolve in resolvers {
            #expect(resolve("qwen4_moe_text", nil))
            #expect(resolve("qwen4_moe", nil))
            #expect(!resolve("qwen4_exp_text", nil))
            #expect(!resolve("qwen3_5_moe", nil))
            #expect(!resolve("qwen4_moe_text", false))
            #expect(resolve("qwen4_exp_text", true))
        }
        let args = tinyConfig()
        let target = Qwen4ExpTextModel(args)
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: args, blockSize: 3, target: target,
            verificationMode: .rectangular, primeChunkTokens: 256,
            skipColdPromptReplay: false, primeTokenLimit: 1024)
        eval(target, assistant)
        // Step compaction needs ordinary compaction; the default follows both.
        #expect(assistant.compactsStepObservedHistory == (A.stepCompactOverride != false))
        #expect(
            assistant.stepHistoryRequiresSpeculativeStorage
                == (A.stepHistoryStorageOverride != false))
        assistant.stepHistoryStorage.compactForTesting = true
        #expect(assistant.compactsStepObservedHistory)
        let width = args.hcCount * args.hiddenSize
        let state = assistant.makeRequestState()
        defer { assistant.releaseRequestState(state) }
        assistant.observeCommittedTarget(
            CBv2MTPCommittedTargetObservation(
                tokens: MLXArray((0 ..< 40).map { Int32($0 % 60) }).reshaped([1, 40]),
                hidden: MLXRandom.normal([1, 40, width], key: MLXRandom.key(3))),
            requestState: state)
        _ = observeDecodeViews(
            assistant, state: state, count: 9, width: width, seed: 200, compacting: false)
        let typed = try #require(state as? Qwen4ExpInlineMTPAssistant.RequestState)
        // A round in flight: its trusted rows are the round's, never rewritten.
        let round = assistant.draftStep(
            tokens: MLXArray([Int32(9)]).reshaped([1, 1]),
            hidden: MLXRandom.normal([1, 1, width], key: MLXRandom.key(5)),
            shortlist: nil, requestState: state)
        eval([round.tokens, round.hidden] + assistant.evaluationTargets(for: state))
        #expect(typed.roundInFlight)
        let before = assistant.historyMaintenanceWitness.snapshot
        #expect(assistant.historyMaintenanceTargets(requestState: state).isEmpty)
        #expect(assistant.historyMaintenanceWitness.snapshot.calls == before.calls)
        // Settled again: the queued one-row views are copied together and the
        // prompt fragment (a prefill chunk's own buffer) stays as it is.
        assistant.discardRound(requestState: state)
        #expect(!typed.roundInFlight)
        let tokensBefore = concatenated(typed.backlogTokens, axis: 1).asArray(Int32.self)
        let promptRows = typed.backlogTokens.first?.dim(1)
        let targets = assistant.historyMaintenanceTargets(requestState: state)
        #expect(!targets.isEmpty)
        eval(targets)
        #expect(typed.backlogTokens.first?.dim(1) == promptRows)
        #expect(Qwen4ExpInlineMTPAssistant.trailingHistoryViews(typed.backlogTokens) == 0)
        #expect(concatenated(typed.backlogTokens, axis: 1).asArray(Int32.self) == tokensBefore)
    }

    @Test("compacted decode history stays within the declaration")
    func decodeHistoryWithinDeclaration() throws {
        let args = tinyConfig()
        let target = Qwen4ExpTextModel(args)
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: args, blockSize: 3, target: target,
            verificationMode: .rectangular, primeChunkTokens: 256,
            skipColdPromptReplay: false, primeTokenLimit: 1024)
        eval(target, assistant)
        let specs = try #require(
            Qwen4ExpInlineMTPAssistant.stateAllocationSpecs(
                configuration: args, layerCount: 1, elementBytes: 4,
                contextCopy: assistant.usesContextCopy))
        let width = args.hcCount * args.hiddenSize
        let state = assistant.makeRequestState()
        defer { assistant.releaseRequestState(state) }
        _ = observeDecodeViews(
            assistant, state: state, count: 300, width: width, seed: 7, compacting: true)
        let qwen = try #require(state as? Qwen4ExpInlineMTPAssistant.RequestState)
        // Every queued view still holds its whole 4-row step buffer.
        let views = Qwen4ExpInlineMTPAssistant.trailingHistoryViews(qwen.backlogTokens)
        #expect(views < Qwen4ExpInlineMTPAssistant.historyCompactViews)
        let rowBytes = width * 4
        let held = qwen.materializedBytes + (views + 1) * 3 * rowBytes
        #expect(held <= declared(specs, tokens: state.committedInputCount))
    }

    @Test("native index pricing: the switch and the A3B geometry")
    func nativeIndexPricingGeometry() throws {
        typealias A = Qwen4ExpInlineMTPAssistant
        #expect(A.resolvedDeclareNative(modelType: "qwen4_moe_text", override: nil))
        #expect(!A.resolvedDeclareNative(modelType: "qwen4_exp_text", override: nil))
        #expect(!A.resolvedDeclareNative(modelType: "qwen4_moe_text", override: false))
        #expect(A.resolvedDeclareNative(modelType: "qwen4_exp_text", override: true))
        #expect(
            A.IndexPricing.envelope
                == A.IndexPricing(
                    rawElementBytes: 4, pooledElementBytes: 4, positionBytes: 24))
        var args = Qwen4ExpTextConfiguration()
        args.modelType = "qwen4_moe_text"
        args.kvHeads = 2
        args.headDim = 256
        args.hcCount = 4
        args.hiddenSize = 2048
        args.indexerKVHeads = 1
        args.indexerHeadDim = 128
        args.indexerCompressRatio = 4
        let envelope = try #require(
            A.stateAllocationSpecs(
                configuration: args, layerCount: 1, elementBytes: 2, contextCopy: true))
        let native = try #require(
            A.stateAllocationSpecs(
                configuration: args, layerCount: 1, elementBytes: 2, contextCopy: true,
                index: .init(rawElementBytes: 2, pooledElementBytes: 2, positionBytes: 12)))
        // bf16 raw keys and pooled bank, three int32 position planes.
        #expect(native.map(\.bytesPerToken) == [1024, 1024, 256, 12, 64, 16384, 4, 160])
        #expect(A.declaredBytesPerToken(native) == 21_704)
        #expect(A.declaredBytesPerToken(envelope) == 22_764)
        // The envelope is the same: copies, growth step and padding.
        #expect(native.map(\.allocationCount) == envelope.map(\.allocationCount))
        #expect(native.map(\.tokenGranularity) == envelope.map(\.tokenGranularity))
        #expect(native.map(\.tokenPadding) == envelope.map(\.tokenPadding))
        #expect(native.map(\.partitioned) == envelope.map(\.partitioned))
    }

    /// A head's QSA layer past its index budget, so it pools blocks.
    private func pooledHeadConfig() -> Qwen4ExpTextConfiguration {
        var args = tinyConfig()
        args.indexerBudget = 16
        return args
    }

    @Test("the head's stored index side-state fits its native pricing", arguments: [false, true])
    func storedIndexStateFitsNativePricing(bf16: Bool) throws {
        typealias A = Qwen4ExpInlineMTPAssistant
        let args = pooledHeadConfig()
        let target = Qwen4ExpTextModel(args)
        let assistant = try A(
            configuration: args, blockSize: 3, target: target,
            verificationMode: .rectangular, primeChunkTokens: 256,
            skipColdPromptReplay: false, primeTokenLimit: 1024)
        if bf16 {
            for module in [target as Module, assistant] {
                module.update(
                    parameters: ModuleParameters.unflattened(
                        module.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            }
        }
        eval(target, assistant)
        let element = bf16 ? 2 : 4
        let pricing = assistant.headIndexPricing(activationBytes: element)
        #expect(
            pricing
                == A.IndexPricing(
                    rawElementBytes: element, pooledElementBytes: element, positionBytes: 12))
        if A.declareNativeOverride == nil, A.stateSpecsOverride == nil,
            A.historyCompactOverride == nil
        {
            let specs = try #require(assistant.requestStateAllocationSpecs)
            #expect(specs[2].bytesPerToken == args.indexerKVHeads * args.indexerHeadDim * element)
            #expect(specs[3].bytesPerToken == 12)
        }
        let specs = try #require(
            A.stateAllocationSpecs(
                configuration: args, layerCount: 1, elementBytes: element, contextCopy: false,
                index: pricing))
        let ratio = args.indexerCompressRatio
        let width = args.hcCount * args.hiddenSize
        let dtype: DType = bf16 ? .bfloat16 : .float32
        let state = assistant.makeRequestState()
        defer { assistant.releaseRequestState(state) }
        assistant.observeCommittedTarget(
            CBv2MTPCommittedTargetObservation(
                tokens: MLXArray((0 ..< 300).map { Int32($0 % 60) }).reshaped([1, 300]),
                hidden: MLXRandom.normal([1, 300, width], key: MLXRandom.key(11)).asType(dtype)),
            requestState: state)
        var keysSeen = false
        var pooledSeen = false
        func check(_ label: String) throws {
            eval(assistant.evaluationTargets(for: state))
            let qwen = try #require(state as? A.RequestState)
            for layer in qwen.caches.compactMap({ $0 as? CBv2LayerCache }) {
                if let keys = layer.qwen4IndexKeys {
                    keysSeen = true
                    let declaredKeys = keys.dim(1) * specs[2].bytesPerToken
                    // The bf16 build stores exactly its declared bytes; a float32
                    // module build can store narrower keys (bf16 activations).
                    #expect(
                        bf16 ? keys.nbytes == declaredKeys : keys.nbytes <= declaredKeys,
                        "raw keys \(label): \(keys.dtype) \(keys.shape) \(keys.nbytes) B vs \(declaredKeys)"
                    )
                }
                if let positions = layer.qwen4IndexPositionIds {
                    #expect(
                        positions.nbytes <= positions.dim(-1) * specs[3].bytesPerToken,
                        "positions \(label)")
                }
                if let pooled = layer.qwen4PooledIndexKeys {
                    pooledSeen = true
                    #expect(
                        pooled.nbytes <= pooled.dim(1) * ratio * specs[4].bytesPerToken,
                        "pooled \(label)")
                }
            }
        }
        for round in 0 ..< 30 {
            var token = MLXArray([Int32(7 + round % 5)]).reshaped([1, 1])
            var hidden = MLXRandom.normal([1, 1, width], key: MLXRandom.key(UInt64(20 + round)))
                .asType(dtype)
            for _ in 0 ..< 3 {
                let output = assistant.draftStep(
                    tokens: token, hidden: hidden, shortlist: nil, requestState: state)
                token = output.tokens.reshaped([1, 1])
                hidden = output.hidden
            }
            try check("round \(round) in flight")
            assistant.finalizeRound(
                requestState: state, confirmedInputTokens: 2,
                committedDraftTokens: MLXArray([Int32(3)]).reshaped([1, 1]),
                committedTargetHidden: MLXRandom.normal(
                    [1, 1, width], key: MLXRandom.key(UInt64(60 + round))
                ).asType(dtype))
            try check("round \(round) settled")
        }
        #expect(keysSeen, "the head built its index keys")
        #expect(pooledSeen, "past the budget, the head pooled its blocks")
    }

    // MARK: - DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT

    /// The Metal allocator's bound under 16 KiB pages
    /// (`get_allocation_footprint_policy`): sizes past a page round up to a
    /// page, then the cache may hand out up to two pages more (at most 2×).
    private static let metalBound = Qwen4ExpInlineMTPAssistant.BufferBound(
        upperBound: { bytes in
            guard bytes > 0 else { return 0 }
            let page = 16_384
            let aligned = bytes > page && bytes % page != 0 ? bytes + page - bytes % page : bytes
            return aligned + min(aligned - 1, 2 * page - 1)
        }, maximumExtraBytes: (16_384 - 1) + (2 * 16_384 - 1))

    private func a3bConfiguration() -> Qwen4ExpTextConfiguration {
        var args = Qwen4ExpTextConfiguration()
        args.modelType = "qwen4_moe_text"
        args.kvHeads = 2
        args.headDim = 256
        args.hcCount = 4
        args.hiddenSize = 2048
        args.indexerKVHeads = 1
        args.indexerHeadDim = 128
        args.indexerCompressRatio = 4
        return args
    }

    @Test("tight backlog: one family at a row of an eight-row buffer, padded for the rest")
    func tightBacklogGeometry() throws {
        typealias A = Qwen4ExpInlineMTPAssistant
        let native = A.IndexPricing(rawElementBytes: 2, pooledElementBytes: 2, positionBytes: 12)
        let tight = try #require(
            A.stateAllocationSpecs(
                configuration: a3bConfiguration(), layerCount: 1, elementBytes: 2,
                contextCopy: true, index: native, backlog: .tight(Self.metalBound)))
        #expect(tight.map(\.bytesPerToken) == [1024, 1024, 256, 12, 64, 20_480, 4, 160])
        #expect(tight.map(\.allocationCount) == [2, 2, 3, 3, 4, 1, 1, 1])
        #expect(tight.map(\.tokenGranularity) == [256, 256, 8192, 8192, 8192, 1, 1, 1])
        let drafts = A.maximumChainedDraftTokens
        #expect(
            tight.map(\.tokenPadding)
                == [256 + drafts, 256 + drafts, 8192 + drafts, 8192 + drafts, 8192 + drafts, 448, 528, 0])
        #expect(
            tight.map(\.partitioned) == [false, false, false, false, false, false, true, false])
        #expect(A.declaredBytesPerToken(tight) == 25_800)
        // An eight-row buffer of 16 KiB rows: 128 KiB plus two pages of reuse.
        let row = 16_384
        #expect(Self.metalBound.upperBound(8 * row) == 8 * row + 32_767)
        // No buffer of at least eight rows costs more a row; the prompt's
        // 2,048-row chunks cost far less.
        for rows in Array(8 ... 4_096) + [8_192, 65_536, 1_048_576] {
            let held = try #require(Self.metalBound.upperBound(rows * row))
            #expect(held <= rows * 20_480, "\(rows) rows")
        }
        // The padding: eleven buffers of 48 rows behind views, three short
        // buffers' extra (the partial chunks and a restored prefix).
        let viewBuffer = try #require(Self.metalBound.upperBound(48 * row))
        let fixed = 11 * viewBuffer + 3 * 49_150
        #expect(448 * 20_480 >= fixed && 447 * 20_480 < fixed)
        // The kill switch (`.partitioned`) is the family as before.
        let partitioned = try #require(
            A.stateAllocationSpecs(
                configuration: a3bConfiguration(), layerCount: 1, elementBytes: 2,
                contextCopy: true, index: native))
        #expect(partitioned.map(\.bytesPerToken) == [1024, 1024, 256, 12, 64, 16_384, 4, 160])
        #expect(
            partitioned.map(\.tokenPadding)
                == [256 + drafts, 256 + drafts, 8192 + drafts, 8192 + drafts, 8192 + drafts, 528, 528, 0])
        #expect(
            partitioned.map(\.partitioned) == [
                false, false, false, false, false, true, true, false,
            ])
        #expect(A.declaredBytesPerToken(partitioned) == 21_704)
        // Under the process's own allocator (16 KiB pages): the drafter's part
        // of the MTP-on line, 38,100 -> 25,812 B a token.
        if let policy = Memory.allocationFootprintPolicy(), policy.maximumExtraBytes == 49_150 {
            let bound = try #require(A.BufferBound(policy: policy))
            let live = try #require(
                A.stateAllocationSpecs(
                    configuration: a3bConfiguration(), layerCount: 1, elementBytes: 2,
                    contextCopy: true, index: native, backlog: .tight(bound)))
            #expect(live.map(\.bytesPerToken) == tight.map(\.bytesPerToken))
            #expect(live.map(\.tokenPadding) == tight.map(\.tokenPadding))
            let projected = try #require(
                CBv2AuxiliaryAllocationProjection(policy: policy, buffers: live))
            #expect(projected.linearBytesPerToken == 25_812)
            let before = try #require(
                CBv2AuxiliaryAllocationProjection(policy: policy, buffers: partitioned))
            #expect(before.linearBytesPerToken == 38_100)
        }
        // A float32 residual (`DARKBLOOM_QWEN4_BF16_HIDDEN=0`): 32 KiB rows.
        let wide = try #require(A.tightBacklogSpec(hiddenRow: 32_768, bound: Self.metalBound))
        #expect(wide.bytesPerToken == 32_768 + 4_096)
        #expect(!wide.partitioned && wide.allocationCount == 1 && wide.tokenGranularity == 1)
    }

    @Test("tight backlog applies only with its switch, the prompt grid and both compactions")
    func tightBacklogResolution() throws {
        typealias A = Qwen4ExpInlineMTPAssistant
        func tight(
            _ modelType: String = "qwen4_moe_text", override: Bool? = nil, grid: Bool = true,
            step: Bool = true, bound: A.BufferBound? = Self.metalBound
        ) -> Bool {
            if case .tight = A.resolvedBacklogPricing(
                modelType: modelType, override: override, fixedPrefillGrid: grid,
                stepHistoryCompacts: step, bufferBound: bound)
            {
                return true
            }
            return false
        }
        #expect(tight())
        #expect(!tight("qwen4_exp_text"))
        #expect(tight("qwen4_exp_text", override: true))
        // DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT=0 restores the partitioned family.
        #expect(!tight(override: false))
        // Without the fixed prompt grid a chunk can be one row: partitioned.
        #expect(!tight(grid: false))
        // Without the MTP-step compaction (DARKBLOOM_QWEN4_MTP_STEP_COMPACT=0,
        // or history compaction off): partitioned.
        #expect(!tight(step: false))
        #expect(!tight(override: true, step: false))
        #expect(!tight(bound: nil))
        let args = tinyConfig()
        let assistant = try A(
            configuration: args, blockSize: 3, target: Qwen4ExpTextModel(args),
            verificationMode: .rectangular, skipColdPromptReplay: false)
        // The live gate reads the drafter's MTP-step compaction.
        assistant.stepHistoryStorage.compactForTesting = false
        if case .tight = assistant.backlogPricing {
            Issue.record("tight backlog without the MTP-step compaction")
        }
        assistant.stepHistoryStorage.compactForTesting = nil
        guard A.backlogTightOverride == nil, A.stateSpecsOverride == nil,
            A.historyCompactOverride == nil
        else { return }
        // The live predicate follows the target's grid and the drafter's
        // compactions.
        let expected =
            args.cbv2Capabilities.prefillPartitionIgnoresCompany
            && assistant.compactsStepObservedHistory
            && Memory.allocationFootprintPolicy()?.maximumExtraBytes != nil
            && (A.backlogMirrorCoupledOverride == false
                || Qwen4ExpPrefillMirror.reservesItsBytes(modelType: args.modelType))
        if case .tight = assistant.backlogPricing {
            #expect(expected)
            let specs = try #require(assistant.requestStateAllocationSpecs)
            #expect(specs.filter(\.partitioned).count == 1, "only the ids stay partitioned")
        } else {
            #expect(!expected)
        }
    }

    /// `DARKBLOOM_QWEN4_MTP_BACKLOG_MIRROR_COUPLED`: the tight backlog only
    /// while the target's prompt mirror reserves its own bytes (charged, or
    /// no mirror). The charge's `off` rollback (an uncharged mirror under the
    /// 1/80 rule, or past it with the mirror's `on` word) declares the
    /// partitioned backlog again, on its own, in the live predicate too.
    @Test("tight backlog falls back when the prompt mirror stops reserving its bytes")
    func tightBacklogNeedsAReservedMirror() throws {
        typealias A = Qwen4ExpInlineMTPAssistant
        typealias M = Qwen4ExpPrefillMirror
        func tight(coupled: Bool, reserved: Bool) -> Bool {
            if case .tight = A.resolvedBacklogPricing(
                modelType: "qwen4_moe_text", override: nil, fixedPrefillGrid: true,
                stepHistoryCompacts: true, bufferBound: Self.metalBound, mirrorCoupled: coupled,
                mirrorReservesItsBytes: reserved)
            {
                return true
            }
            return false
        }
        #expect(tight(coupled: true, reserved: true))
        #expect(!tight(coupled: true, reserved: false), "an uncharged mirror: partitioned")
        #expect(tight(coupled: false, reserved: false), "the coupling's off word")
        #expect(tight(coupled: false, reserved: true))
        // Which mirrors reserve their bytes.
        let charged = M.chargedEnvFlag
        let mirror = M.envFlag
        #expect(
            M.reservesItsBytes(
                modelType: "qwen4_moe_text", environment: [:], pagedMirrorEnabled: true))
        #expect(
            M.reservesItsBytes(modelType: "qwen4_moe", environment: [:], pagedMirrorEnabled: true))
        #expect(
            !M.reservesItsBytes(
                modelType: "qwen4_moe_text", environment: [charged: "0"], pagedMirrorEnabled: true))
        #expect(
            M.reservesItsBytes(
                modelType: "qwen4_moe_text", environment: [charged: "0", mirror: "0"],
                pagedMirrorEnabled: true),
            "no mirror: nothing outside admission")
        #expect(
            !M.reservesItsBytes(
                modelType: "qwen4_moe_text", environment: [charged: "off", mirror: "1"],
                pagedMirrorEnabled: true),
            "the mirror's on word arms an uncharged mirror past the rule")
        #expect(
            M.reservesItsBytes(
                modelType: "qwen4_moe_text", environment: [charged: "0"], pagedMirrorEnabled: false)
        )
        #expect(
            !M.reservesItsBytes(
                modelType: "qwen4_exp_text", environment: [:], pagedMirrorEnabled: true))
        #expect(
            M.reservesItsBytes(
                modelType: "qwen4_exp_text", environment: [charged: "1"], pagedMirrorEnabled: true))
        #expect(A.parseSwitch("0") == false && A.parseSwitch(nil) == nil)
        // The live predicate: the charge's off word alone turns the tight backlog off.
        guard A.backlogTightOverride == nil, A.backlogMirrorCoupledOverride == nil,
            A.stateSpecsOverride == nil,
            A.historyCompactOverride == nil, PagedLayerCache.prefillMirrorEnabled
        else { return }
        let args = tinyConfig()
        let assistant = try A(
            configuration: args, blockSize: 3, target: Qwen4ExpTextModel(args),
            verificationMode: .rectangular, skipColdPromptReplay: false)
        guard case .tight = assistant.backlogPricing else { return }  // its other conditions do not hold here
        try Qwen4ExpKernelSupport.withEnvironment([charged: "0", mirror: nil]) {
            if case .tight = assistant.backlogPricing {
                Issue.record("tight backlog beside an uncharged prompt mirror")
            }
        }
        if case .partitioned = assistant.backlogPricing {
            Issue.record("the charged mirror restores the tight backlog")
        }
    }

    /// Bytes of the distinct buffers behind `arrays`, each once at its
    /// allocated size (what keeping any view of it alive holds). The arrays
    /// must be evaluated.
    private func heldBufferBytes(_ arrays: [MLXArray]) throws -> Int {
        var buffers: [UInt: Int] = [:]
        for array in arrays {
            let info = try #require(try array.evaluatedBufferInfo())
            let pointer = try #require(mlx_array_data_uint8(array.ctx))
            let base = UInt(bitPattern: pointer) - UInt(info.dataOffset)
            buffers[base] = max(buffers[base] ?? 0, info.allocatedBytes)
        }
        return buffers.values.reduce(0, +)
    }

    /// Every path that creates or keeps backlog rows, at A3B's row (8,192
    /// values in the target's hidden dtype: 16 KiB in bf16), against the tight
    /// family under this process's allocator: prompt
    /// chunks on a 64-row grid with a short last chunk, a prefix-checkpoint
    /// restore and its partial first chunk, ordinary decode views of 16-row
    /// steps, a row an MTP step observes outside a round (seed steps of a
    /// depth-0 cohort with ordinary-decode history off, or decode rows of
    /// mixed prefill steps: one-row views of 3-row step buffers) with the
    /// MTP-step compaction, round commits from an 8 × 6 verify output, and a
    /// discarded round. Without the MTP-step compaction those views outgrow
    /// the family, which is why it gates it.
    @Test("tight backlog: every path holds no more than the family declares")
    func tightBacklogHoldsOnEveryPath() throws {
        typealias A = Qwen4ExpInlineMTPAssistant
        var args = tinyConfig()
        args.hiddenSize = 2048
        args.hcCount = 4
        let target = Qwen4ExpTextModel(args)
        let assistant = try A(
            configuration: args, blockSize: 3, target: target,
            verificationMode: .rectangular, primeChunkTokens: 256,
            skipColdPromptReplay: false, primeTokenLimit: 1024)
        eval(target, assistant)
        let width = args.hcCount * args.hiddenSize
        // The prefix checkpoint stores rows in the target's hidden dtype.
        let dtype = Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens)
        let row = width * dtype.size
        #expect(dtype != .bfloat16 || row == 16_384)
        let bound = try #require(A.BufferBound(policy: Memory.allocationFootprintPolicy()))
        let family = try #require(A.tightBacklogSpec(hiddenRow: row, bound: bound))
        var seed = 0
        func observe(_ state: any CBv2MTPRequestState, rows: Int, batch: Int = 1) {
            seed += 1
            let hidden = MLXRandom.normal([batch, rows, width], key: MLXRandom.key(UInt64(seed)))
                .asType(dtype)
            let tokens = MLXArray((0 ..< batch * rows).map { Int32(($0 + seed) % 60) })
                .reshaped([batch, rows])
            eval(hidden, tokens)
            let b = batch / 2
            assistant.observeCommittedTarget(
                CBv2MTPCommittedTargetObservation(
                    tokens: tokens[b ..< b + 1, 0...], hidden: hidden[b ..< b + 1, 0..., 0...]),
                requestState: state)
        }
        func compact(_ state: any CBv2MTPRequestState) {
            let targets = assistant.historyMaintenanceTargets(requestState: state)
            if !targets.isEmpty { eval(targets) }
        }
        func measure(_ state: any CBv2MTPRequestState) throws -> (held: Int, declared: Int) {
            eval(assistant.evaluationTargets(for: state))
            let q = try #require(state as? A.RequestState)
            let held = try heldBufferBytes(
                q.backlogHidden + [q.targetHiddenFrontier].compactMap { $0 } + q.roundTrustedHidden)
            return (held, (q.committedInputCount + family.tokenPadding) * family.bytesPerToken)
        }
        func check(_ state: any CBv2MTPRequestState, _ label: String) throws {
            let (held, declared) = try measure(state)
            #expect(held <= declared, "\(label): held \(held) B, declared \(declared) B")
        }

        // Prompt chunks on the grid, then the short last chunk.
        let state = assistant.makeRequestState()
        defer { assistant.releaseRequestState(state) }
        for chunk in [64, 64, 64, 64, 5] {
            observe(state, rows: chunk)
            try check(state, "prompt chunk of \(chunk)")
        }
        // A prefix-checkpoint restore: one buffer and a one-row frontier, then
        // the partial chunk to the next grid line and a whole one.
        let q = try #require(state as? A.RequestState)
        let checkpoint = try #require(
            assistant.capturePrefixCheckpoint(
                requestState: state, targetInputCount: q.committedInputCount + 1))
        eval(checkpoint.evaluationTargets)
        let restored = try #require(assistant.restorePrefixCheckpoint(checkpoint))
        defer { assistant.releaseRequestState(restored) }
        try check(restored, "restored")
        observe(restored, rows: 320 - 261)
        observe(restored, rows: 64)
        try check(restored, "after the restore's chunks")
        // Ordinary decode: one-row views of 16-row steps, compacted.
        for step in 0 ..< 120 {
            observe(state, rows: 1, batch: 16)
            compact(state)
            try check(state, "ordinary decode step \(step)")
        }
        // Round commits from an 8 × 6 verify output, then a discarded round.
        let verify = MLXRandom.normal([8, 6, width], key: MLXRandom.key(900)).asType(dtype)
        eval(verify)
        for round in 0 ..< 3 {
            var token = MLXArray([Int32(7 + round)]).reshaped([1, 1])
            var hidden = MLXRandom.normal([1, 1, width], key: MLXRandom.key(UInt64(910 + round)))
                .asType(dtype)
            for _ in 0 ..< 3 {
                let output = assistant.draftStep(
                    tokens: token, hidden: hidden, shortlist: nil, requestState: state)
                token = output.tokens.reshaped([1, 1])
                hidden = output.hidden
            }
            try check(state, "round \(round) in flight")
            if round == 2 {
                assistant.discardRound(requestState: state)
                try check(state, "discarded round")
            } else {
                assistant.finalizeRound(
                    requestState: state, confirmedInputTokens: 3,
                    committedDraftTokens: MLXArray([Int32(3), Int32(4)]).reshaped([1, 2]),
                    committedTargetHidden: verify[(3 + round) ..< (4 + round), 0 ..< 2, 0...])
                try check(state, "round \(round) committed")
                for step in 0 ..< 12 {
                    observe(state, rows: 1, batch: 16)
                    compact(state)
                    try check(state, "decode after round \(round), step \(step)")
                }
            }
        }
        // Rows an MTP step observes outside a round (seed steps of a depth-0
        // cohort with ordinary-decode history off, or decode rows of mixed
        // prefill steps): one-row views of 3-row step buffers, compacted as the
        // MTP finalize does under DARKBLOOM_QWEN4_MTP_STEP_COMPACT.
        let seedRow = assistant.makeRequestState()
        defer { assistant.releaseRequestState(seedRow) }
        let uncompacted = assistant.makeRequestState()
        defer { assistant.releaseRequestState(uncompacted) }
        observe(seedRow, rows: 64)
        observe(uncompacted, rows: 64)
        var exceeded = false
        for step in 0 ..< 600 {
            observe(seedRow, rows: 1, batch: 3)
            compact(seedRow)
            try check(seedRow, "seed row step \(step)")
            observe(uncompacted, rows: 1, batch: 3)
            let (held, declared) = try measure(uncompacted)
            if held > declared { exceeded = true }
        }
        #expect(exceeded, "uncompacted MTP-step views outgrow the tight family")
    }
}
