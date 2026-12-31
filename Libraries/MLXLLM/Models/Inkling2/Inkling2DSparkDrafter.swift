import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// CBv2 request-stateful adapter for the Inkling 2 DSpark drafter.
///
/// The target hands every committed position's four captured features
/// (`target_layer_ids`, concatenated: [1, n, 4 * hidden]) through
/// observations, the round seed, and `finalizeRound`. They become the
/// drafter's context K/V in a private paged cache (layers 0 and 2 slide over
/// 1024 positions, layer 1 is full). The first `draftStep` of a round runs the
/// whole block forward and the base logits; each step then advances the
/// Markov head by one token. Context is append-only: drafts never enter the
/// cache, so nothing is rolled back.
public final class Inkling2DSparkDrafter: CBv2MTPRequestStatefulDrafter, @unchecked Sendable {
    public let model: Inkling2DSparkModel
    public let target: any Inkling2DSparkTarget
    public let head: Inkling2DSparkFoldedHead
    private let identity: ObjectIdentifier
    private let draftLimit: Int
    private let rowSkipParameters: MLXArray?
    private let rowSkipParametersLinear: MLXArray?

    private static func makeRowSkipParameters(softcap: Float, siblingActive: Bool) -> MLXArray {
        let siblingK3Active = siblingActive && Inkling2SiblingVerify.k3Enabled
        let siblingD1Active = siblingK3Active && Inkling2SiblingVerify.k3Depth1Enabled
        // 10...12: two-draft root fork; 13...17: three-draft root fork;
        // 18...20: three-draft depth-1 fork (2.0 = off).
        let values: [Float] = [
            softcap,
            Inkling2RowSkip.threshold1, Inkling2RowSkip.threshold2,
            Inkling2RowSkip.threshold3, Inkling2RowSkip.threshold4,
            Inkling2RowSkip.marginal1, Inkling2RowSkip.marginal2,
            Inkling2RowSkip.marginal3, Inkling2RowSkip.marginal4,
            Inkling2RowSkip.tailAlpha,
            siblingActive ? Inkling2SiblingVerify.minSecondProb : 2.0,
            siblingActive ? Inkling2SiblingVerify.upgradeThreshold : 2.0,
            siblingActive ? Inkling2SiblingVerify.p1ForkGate : 0.0,
            siblingK3Active ? Inkling2SiblingVerify.k3MinSecondProb : 2.0,
            siblingK3Active ? Inkling2SiblingVerify.k3UpgradeThreshold : 2.0,
            Inkling2SiblingVerify.k3Ratio,
            siblingK3Active ? Inkling2SiblingVerify.k3Prev2Threshold : 2.0,
            siblingK3Active ? Inkling2SiblingVerify.k3Prev1Threshold : 2.0,
            siblingD1Active ? Inkling2SiblingVerify.k3Depth1MinProb : 2.0,
            siblingD1Active ? Inkling2SiblingVerify.k3Depth1UpgradeThreshold : 2.0,
            Inkling2SiblingVerify.k3Depth1Ratio,
        ]
        let params = MLXArray(values)
        eval(params)
        return params
    }

    func activeRowSkipParameters(
        allowSibling: Bool
    ) -> (params: MLXArray, siblingAllowed: Bool)? {
        guard let rowSkipParameters else { return nil }
        let siblingOK =
            allowSibling && Inkling2SiblingVerify.enabled && Inkling2Kernels.fusedLayerActive
            && Inkling2DecodeSwitches.paged8Active
        let params = siblingOK ? rowSkipParameters : (rowSkipParametersLinear ?? rowSkipParameters)
        return (params, siblingOK)
    }
    /// The RowSkip step that may replace the last draft with the step-0 runner-up
    /// (`d0_top2`, root fork): step 1 of a two-draft block, step 2 of a three-draft one.
    /// It receives the step-0 sibling state; its sibling output is the verify flag.
    private static func siblingForkStep(depth: Int) -> Int? {
        if depth == 2 { return 1 }
        if depth == 3 && Inkling2SiblingVerify.k3Enabled { return 2 }
        return nil
    }
    /// Step that may upgrade the three-draft fork candidate from `d0_top2` to `d1_top2`.
    private static func siblingDepth1Step(depth: Int) -> Int? {
        depth == 3 && Inkling2SiblingVerify.k3Depth1Enabled ? 1 : nil
    }
    private let verificationMode: CBv2MTPVerificationMode?
    private let perRowCommit: Bool
    private let speculativeBatch: Int?
    /// Positions written per context chunk (the paged windowed write bound).
    static let contextChunk = 512
    /// Test seam: every prefix capture is refused (a lost checkpoint, never a
    /// changed request). Off in production.
    var refusesPrefixCaptureForTesting = false
    /// Certified draft selection over the target's certified head
    /// (`Inkling2DSparkCertifiedUnembed`): the full product's drafts from the
    /// int6 proxy and the rows in reach. Off unless
    /// `DARKBLOOM_INKLING2_DSPARK_CERTIFIED=1`: it saves about 0.6 ms of GPU
    /// per round but adds more host build than that to the exposed draft
    /// build, so rounds were not faster (M5 Max, 2026-11-21). Tests set
    /// `certifiedOverride`.
    @TaskLocal static var certifiedOverride: Bool? = nil
    static let certifiedFromEnvironment = environmentSwitch("DARKBLOOM_INKLING2_DSPARK_CERTIFIED")
    static var certifiedUnembedEnabled: Bool { certifiedOverride ?? certifiedFromEnvironment }

    /// Opt-in switches: "1", "true", "on" or "yes" turn one on; unset is off.
    static func environmentSwitch(_ name: String) -> Bool {
        Inkling2Env.bool(name, default: false)
    }

    /// Default-on switches: "0", "false", "off" or "no" turn one off; unset is on.
    static func environmentSwitchDefaultOn(_ name: String) -> Bool {
        Inkling2Env.bool(name, default: true)
    }

    /// Zero-copy contiguous KV buffers for non-checkpointed requests (`DARKBLOOM_INKLING2_DSPARK_CONTIGUOUS_KV`,
    /// default OFF). Opt-in replaces `PagedState` snapshot + concatenation with in-place buffer updates and
    /// fused FlashDecoding SDPA.
    static let contiguousKVFromEnvironment = environmentSwitch(
        "DARKBLOOM_INKLING2_DSPARK_CONTIGUOUS_KV")
    @TaskLocal static var contiguousKVOverride: Bool? = nil
    static var contiguousKVEnabled: Bool { contiguousKVOverride ?? contiguousKVFromEnvironment }

    /// Flush queued prompt context rows during `observeCommittedTarget` when > 8 rows are queued
    /// (`DARKBLOOM_INKLING2_DSPARK_PREFILL_FLUSH`, default OFF).
    static let prefillFlushEnabled = environmentSwitch("DARKBLOOM_INKLING2_DSPARK_PREFILL_FLUSH")
    /// Warm the drafter's per-layer context-K/V path for fewer than 32 rows at load
    /// (`DARKBLOOM_INKLING2_WARM_CTXKV`, default OFF).
    static let warmContextKVEnabled = environmentSwitch("DARKBLOOM_INKLING2_WARM_CTXKV")
    /// Maximum sequence bound eligible for `ContiguousState`; longer sequences use `PagedState`.
    static let contiguousKVMaxTokens = 32_768

    /// Submit `batch == 1` contiguous context KV updates + anchor embedding immediately
    /// after `prepareRoundContext` (`DARKBLOOM_INKLING2_DSPARK_EARLY_CTX`, default OFF).
    static let earlyContextSubmitEnabled = environmentSwitch("DARKBLOOM_INKLING2_DSPARK_EARLY_CTX")

    /// Submit the round's context writes, block forward and base-logit bounds
    /// before building the Markov chain, so the GPU starts them while the host
    /// builds the rest. Values are unchanged; only submission order moves.
    /// Off unless `DARKBLOOM_INKLING2_DSPARK_PIPELINED=1`: rounds were not
    /// faster (M5 Max and M3 Ultra, 2026-11-21; slower at depth 7).
    static let pipelinedSubmission = environmentSwitch("DARKBLOOM_INKLING2_DSPARK_PIPELINED")

    /// The full path's Markov chain (`markovStep` then `draftTokens`, per
    /// step) as one compiled function: the same ops at their traced dtypes
    /// (fused kernels keep every op's dtype), so the same drafts, built with
    /// one call per round instead of about 29 ops per step and run in fewer
    /// kernels. MLX traces it once per (rows, depth); a new pair pays one
    /// trace on its first round. Off unless
    /// `DARKBLOOM_INKLING2_DSPARK_COMPILED_CHAIN=1`: the draft build fell by
    /// only 0.05-0.15 ms and rounds stayed within noise (M5 Max and M3 Ultra,
    /// 2026-11-21). Tests set `compiledChainOverride`.
    @TaskLocal static var compiledChainOverride: Bool? = nil
    static let compiledChainFromEnvironment = environmentSwitch(
        "DARKBLOOM_INKLING2_DSPARK_COMPILED_CHAIN")
    static var compiledChainEnabled: Bool { compiledChainOverride ?? compiledChainFromEnvironment }

    /// A multi-row round runs each row's block forward over that row's own
    /// context, then stacks the blocks: no right-padding of every row's
    /// context K/V to the longest row, no cross-row concatenation and no
    /// padding mask. Each row's block is the one its lone round builds; the
    /// padded batch can move a draft across a bf16 near-tie, so only drafts
    /// can differ, never a committed token (acceptance is exact). Off unless
    /// `DARKBLOOM_INKLING2_DSPARK_ROW_BLOCKS=1` until it is measured: it
    /// trades one copy of every row's context per layer for one block
    /// forward per row. Tests set `rowBlocksOverride`.
    @TaskLocal static var rowBlocksOverride: Bool? = nil
    static let rowBlocksFromEnvironment = environmentSwitch("DARKBLOOM_INKLING2_DSPARK_ROW_BLOCKS")
    static var rowBlocksEnabled: Bool { rowBlocksOverride ?? rowBlocksFromEnvironment }

    /// `DARKBLOOM_INKLING2_DSPARK_BOUNDED_ROWS=1`: feature rows are written into the context K/V
    /// once `boundedRowLimit` of them are queued and their step has finished, instead of waiting
    /// for the next round, and admission charges what the state then holds at most
    /// (`Inkling2DSparkStatePrice`). Without it a request that decodes without drafts queues one
    /// row per token, so every reserved token pays for a queued row. Off by default. Only drafts
    /// can differ (the context is projected in other row counts), never a committed token.
    /// Acts only once the host has named its engine's limits (`stateLimits`) and not with
    /// `DARKBLOOM_INKLING2_DSPARK_CONTIGUOUS_KV`, whose buffers double as they grow.
    @TaskLocal static var boundedRowsOverride: Bool? = nil
    static let boundedRowsFromEnvironment = environmentSwitch(
        "DARKBLOOM_INKLING2_DSPARK_BOUNDED_ROWS")
    static var boundedRowsEnabled: Bool { boundedRowsOverride ?? boundedRowsFromEnvironment }
    static let boundedRowLimit = 64

    /// The most the engines this drafter serves run in one step.
    public struct StateLimits: Equatable, Sendable {
        /// Prompt rows of one request.
        public let promptRows: Int
        /// Requests, drafting or not.
        public let requests: Int

        public init(promptRows: Int, requests: Int) {
            self.promptRows = max(1, promptRows)
            self.requests = max(1, requests)
        }
    }
    /// Set by the host from its resolved scheduler configuration before it builds an engine: the
    /// engine reads the state's price at construction. nil keeps the price without a bound.
    public var stateLimits: StateLimits?

    /// The bounded state's price, or nil while the state is not bounded.
    var boundedPrice: Inkling2DSparkStatePrice? {
        guard Self.boundedRowsEnabled, !Self.contiguousKVEnabled, let stateLimits else {
            return nil
        }
        return Inkling2DSparkStatePrice(configuration, limits: stateLimits)
    }

    /// [context [B, depth, 3r] fp32, seeds [B] int32, base logits [B, depth, padded] bf16]
    /// -> [drafts [B, depth] int32]. Built in `init`, not lazily: a drafter
    /// may serve several engines, and Swift's lazy initialisation is not
    /// thread-safe (MLX guards the compiled function's own trace cache).
    private let compiledChain: ([MLXArray]) -> [MLXArray]

    /// The full path's chain, op by op (the compiled function's body).
    static func markovChain(
        model: Inkling2DSparkModel, head: Inkling2DSparkFoldedHead, context: MLXArray,
        seeds: MLXArray, base: MLXArray, rows: MLXArray? = nil,
        shortlist: Inkling2DSparkShortlist? = nil
    ) -> MLXArray {
        let depth = context.dim(1)
        var markov = model.initialMarkovState(batch: context.dim(0))
        var previous = seeds
        var drafts: [MLXArray] = []
        drafts.reserveCapacity(depth)
        for step in 0 ..< depth {
            let sr = step ..< (step + 1)
            let next = model.markovStep(
                state: markov, previous: previous,
                context: context[0..., sr, 0...].squeezed(axis: 1),
                needNextState: step < depth - 1)
            markov = next.state
            let isFinalAppend = (step == depth - 1 && (depth == 2 || depth == 3 || depth == 4))
            previous = model.draftTokens(
                base: base[0..., sr, 0...].squeezed(axis: 1), latent: next.latent, head: head,
                hiddenRow: rows.map { $0[0..., sr, 0...].squeezed(axis: 1) }, shortlist: shortlist,
                appendPrev: isFinalAppend ? drafts : [])
            if isFinalAppend { return previous }
            drafts.append(previous)
        }
        return depth == 1 ? drafts[0].reshaped(context.dim(0), 1) : stacked(drafts, axis: 1)
    }

    /// Benchmark seam for round anatomy: drafts are constant zeros with no
    /// block forward or Markov chain (the round's own bookkeeping still runs),
    /// so a round costs the target's verify window alone. Off in production.
    public var benchmarkNullDrafts = false

    /// - Parameters:
    ///   - targetIdentity: must equal the bound steppable model's
    ///     `mtpTargetIdentity`; defaults to the target object.
    ///   - requiredVerificationMode / commitsAcceptedPrefixPerRow: the
    ///     target's verification guarantees, passed through to the engine.
    public init(
        model: Inkling2DSparkModel, target: any Inkling2DSparkTarget,
        head: Inkling2DSparkFoldedHead? = nil, targetIdentity: ObjectIdentifier? = nil,
        maximumDraftTokens: Int? = nil,
        requiredVerificationMode: CBv2MTPVerificationMode? = nil,
        commitsAcceptedPrefixPerRow: Bool = false, maximumSpeculativeBatch: Int? = nil
    ) {
        self.model = model
        self.target = target
        let rowSkipParameters: MLXArray?
        let rowSkipParametersLinear: MLXArray?
        if Inkling2RowSkip.enabled {
            let siblingActive =
                Inkling2SiblingVerify.enabled && Inkling2Kernels.fusedLayerActive
                && Inkling2DecodeSwitches.paged8Active
            let primary = Self.makeRowSkipParameters(
                softcap: model.configuration.finalLogitSoftcapping, siblingActive: siblingActive)
            rowSkipParameters = primary
            rowSkipParametersLinear =
                siblingActive
                ? Self.makeRowSkipParameters(
                    softcap: model.configuration.finalLogitSoftcapping, siblingActive: false)
                : primary
        } else {
            rowSkipParameters = nil
            rowSkipParametersLinear = nil
        }
        self.rowSkipParameters = rowSkipParameters
        self.rowSkipParametersLinear = rowSkipParametersLinear
        var folded = head ?? model.foldHead(unembedding: target.dsparkUnembedWeight)
        if folded.certified == nil, Self.certifiedUnembedEnabled,
            let certified = target.dsparkCertifiedHead(),
            certified.rows == folded.unembedding.dim(0),
            certified.columns == folded.unembedding.dim(1)
        {
            folded.certified = .init(
                head: certified, cap: model.configuration.finalLogitSoftcapping,
                vocabularySize: model.configuration.vocabularySize, dtype: model.dtype)
        }
        if folded.certified == nil, folded.approxBaseHead == nil,
            Inkling2DSparkModel.approxBaseEnabled,
            let certified = target.dsparkCertifiedHead(),
            certified.rows == folded.unembedding.dim(0),
            certified.columns == folded.unembedding.dim(1)
        {
            folded.approxBaseHead = certified
            if Inkling2DSparkShortlist.enabled, folded.shortlist == nil,
                let shortlist = Inkling2DSparkShortlist(
                    head: folded, vocabularySize: model.configuration.vocabularySize)
            {
                folded.shortlist = shortlist
                model.prepareShortlistFold(&folded)
                // Prewarm listed base-logit, Stage-1 fold, Stage-2 top-K/final, and Markov/block
                // fused kernels at load so no timed round pays Metal JIT compilation.
                let c = model.configuration
                let latent = MLXArray.zeros([1, c.markovRank], dtype: model.dtype)
                for count in [1, 2, 3, 4] {
                    let hidden = MLXArray.zeros([count, certified.columns], dtype: .bfloat16)
                    let listed = certified.approximateBaseLogits(
                        hidden, bits: Inkling2DSparkModel.dsparkBaseBits, rows: shortlist.rows)
                    let tok = model.draftTokens(
                        base: listed[0 ..< 1], latent: latent, head: folded,
                        hiddenRow: hidden[0 ..< 1], shortlist: shortlist)
                    var warm: [MLXArray] = [listed, tok]
                    if count == 1 {
                        warm.append(
                            model.draftTokens(
                                base: listed[0 ..< 1], latent: latent, head: folded,
                                hiddenRow: hidden[0 ..< 1], shortlist: shortlist, appendPrev: [tok])
                        )
                        warm.append(
                            model.draftTokens(
                                base: listed[0 ..< 1], latent: latent, head: folded,
                                hiddenRow: hidden[0 ..< 1], shortlist: shortlist,
                                appendPrev: [tok, tok]))
                        warm.append(
                            model.draftTokens(
                                base: listed[0 ..< 1], latent: latent, head: folded,
                                hiddenRow: hidden[0 ..< 1], shortlist: shortlist,
                                appendPrev: [tok, tok, tok]))
                        if let rowSkipParameters {
                            for (step, prev) in [
                                (0, [] as [MLXArray]), (1, []), (1, [tok]),
                                (2, []), (2, [tok, tok]), (3, [tok, tok, tok]),
                            ] {
                                let gStep = (Inkling2RowSkip.gateDeadSteps && step > 0) ? step : 0
                                let selected = model.draftWithRowSkip(
                                    base: listed[0 ..< 1], latent: latent, head: folded,
                                    hiddenRow: hidden[0 ..< 1], shortlist: shortlist, step: step,
                                    previousProbability: Inkling2RowSkip.one,
                                    previousRowCount: Inkling2RowSkip.five,
                                    parameters: rowSkipParameters, appendPrev: prev, gateStep: gStep
                                )
                                warm.append(contentsOf: [
                                    selected.ids, selected.probability, selected.rowCount,
                                ])
                                if let sib = selected.siblingState { warm.append(sib) }
                            }
                        }
                    }
                    eval(warm)
                }
                if model.dtype == .bfloat16 {
                    let wf = MLXArray.zeros([1, c.hiddenSize], dtype: .bfloat16)
                    let wi = model.initBlockNorm(anchors: wf)
                    let wc = model.markovContext(
                        rows: MLXArray.zeros([1, 2, c.hiddenSize], dtype: .bfloat16),
                        markovFeatures: wf)
                    let wc3 = model.markovContext(
                        rows: MLXArray.zeros([1, 3, c.hiddenSize], dtype: .bfloat16),
                        markovFeatures: wf)
                    let wc4 = model.markovContext(
                        rows: MLXArray.zeros([1, 4, c.hiddenSize], dtype: .bfloat16),
                        markovFeatures: wf)
                    let ws0 = model.markovStep(
                        state: wf, previous: MLXArray([Int32(0)]), context: wc[0..., 0, 0...],
                        zeroState: true)
                    let ws = model.markovStep(
                        state: ws0.state, previous: MLXArray([Int32(0)]), context: wc[0..., 0, 0...]
                    )
                    var warmStep: [MLXArray] = [
                        wi.h, wi.residual, wc, wc3, wc4, ws0.state, ws0.latent, ws.state, ws.latent,
                    ]
                    // TERMINAL plans (`draftBlock` / `finishDraft`): JIT the dead-tail variants up front.
                    for wk in [1, 2, 3, 4] {
                        warmStep.append(
                            model.markovContext(
                                rows: MLXArray.zeros([1, wk, c.hiddenSize], dtype: .bfloat16),
                                markovFeatures: wf,
                                terminal: true))
                    }
                    if Inkling2RowSkip.enabled && Inkling2RowSkip.gateDeadSteps,
                        let rowSkipParameters
                    {
                        for gs in [1, 2, 3] {
                            let wsg = model.markovStep(
                                state: ws0.state, previous: MLXArray([Int32(0)]),
                                context: wc[0..., 0, 0...], gateStep: gs,
                                previousRowCount: Inkling2RowSkip.five,
                                previousProbability: Inkling2RowSkip.one,
                                rowSkipParameters: rowSkipParameters)
                            warmStep.append(contentsOf: [wsg.state, wsg.latent])
                            if Inkling2DSparkModel.gruLatentOnlyEnabled {
                                let wsgL = model.markovStep(
                                    state: ws0.state, previous: MLXArray([Int32(0)]),
                                    context: wc[0..., 0, 0...], gateStep: gs,
                                    previousRowCount: Inkling2RowSkip.five,
                                    previousProbability: Inkling2RowSkip.one,
                                    rowSkipParameters: rowSkipParameters, needNextState: false)
                                warmStep.append(wsgL.latent)
                            }
                        }
                    }
                    if Inkling2DSparkModel.gruLatentOnlyEnabled {
                        let wsL0 = model.markovStep(
                            state: wf, previous: MLXArray([Int32(0)]), context: wc[0..., 0, 0...],
                            zeroState: true, needNextState: false)
                        let wsL1 = model.markovStep(
                            state: ws0.state, previous: MLXArray([Int32(0)]),
                            context: wc[0..., 0, 0...], needNextState: false)
                        warmStep.append(contentsOf: [wsL0.latent, wsL1.latent])
                    }
                    if model.canUseFusedPrefillCtx3 {
                        let pf = model.fusedPrefillContextKV(
                            features: MLXArray.zeros([32, c.featureWidth], dtype: .bfloat16),
                            start: 0, cap: 64)
                        warmStep.append(contentsOf: pf.keys + pf.values)
                    }
                    eval(warmStep)
                    if Self.warmContextKVEnabled {
                        var ctxWarm: [MLXArray] = []
                        for li in 0 ..< c.numHiddenLayers {
                            let kv = model.contextKV(
                                layer: li,
                                features: MLXArray.zeros([4, c.featureWidth], dtype: .bfloat16),
                                start: 0)
                            ctxWarm.append(contentsOf: [kv.keys, kv.values])
                        }
                        eval(ctxWarm)
                        _ = Self.prewarmExtendedContextKV(model: model)
                    }
                    if model.canUseFusedContiguousSDPA {
                        let kDummy = MLXArray.zeros(
                            [1, c.numKeyValueHeads, 512, c.headDim], dtype: .bfloat16)
                        for warmCtx in [64, 192, 512] {
                            let ctxs = (0 ..< c.numHiddenLayers).map { _ in
                                (keys: kDummy, values: kDummy, startSlot: 0, ctxLen: warmCtx)
                            }
                            for dWarm in [2, 3, 4] where dWarm <= c.draftTokens {
                                eval(
                                    model.blockHiddenContiguous(
                                        anchor: wf, position: warmCtx, contexts: ctxs,
                                        activeDepth: dWarm))
                            }
                        }
                        if model.canUseFusedSpec3 {
                            let wk = (0 ..< 3).map { _ in
                                MLXArray.zeros(
                                    [1, c.numKeyValueHeads, 16, c.headDim], dtype: .bfloat16)
                            }
                            let wv = (0 ..< 3).map { _ in
                                MLXArray.zeros(
                                    [1, c.numKeyValueHeads, 16, c.headDim], dtype: .bfloat16)
                            }
                            eval(wk + wv)
                            let ep = target.dsparkEmbeddingParameters
                            for kWarm in [2, 3, 4] where kWarm <= c.draftTokens {
                                let fs = model.fusedSpecPreambleAndContextKV(
                                    targets: MLXArray.zeros([1, kWarm + 1], dtype: .int32),
                                    drafts: MLXArray.zeros([1, kWarm], dtype: .int32),
                                    features: MLXArray.zeros(
                                        [kWarm + 1, c.featureWidth], dtype: .bfloat16),
                                    start: 0, slots: (0, 0, 0), kBufs: wk, vBufs: wv, depth: kWarm,
                                    embedParams: ep)
                                var toEval = [fs.seedToken, fs.position, fs.markovFeat] + fs.metas
                                if let bi = fs.blockInit {
                                    toEval.append(contentsOf: [bi.h, bi.residual])
                                }
                                eval(toEval)
                                _ = Self.prewarmExtendedFusedSpec3(
                                    model: model, kWarm: kWarm, embedParams: ep,
                                    kBufs: wk, vBufs: wv,
                                    earlyContextEnabled: Self.earlyContextEnabled)
                            }
                        }
                    }
                }
            }
        }
        if let rowSkipParameters, let certified = folded.certified {
            let n = certified.head.rows
            let zeros = MLXArray.zeros([1, n], dtype: .bfloat16)
            let reach = MLXArray.zeros([1, n], dtype: .float32)
            let tau = MLXArray([-Float.infinity])
            let list = MLXArray([UInt32(0)])
            let count = MLXArray([UInt32(1)])
            var inputs: [MLXArray] = [zeros, zeros, certified.softcap.table, reach]
            inputs.append(contentsOf: [
                tau, list, count, Inkling2RowSkip.one, Inkling2RowSkip.oneRow, rowSkipParameters,
            ])
            let shapes: [[Int]] = [[1], [1], [1]]
            let dtypes: [DType] = [.int32, .float32, .int32]
            for step in [0, 1, 2, 3] {
                let warmed = Inkling2DSparkCertifiedUnembed.rowSkipSelectKernel(
                    inputs,
                    template: [
                        ("N", n), ("V", certified.vocabularySize), ("THREADS", 256), ("STEP", step),
                    ],
                    grid: (256, 1, 1), threadGroup: (256, 1, 1), outputShapes: shapes,
                    outputDTypes: dtypes)
                eval(warmed)
            }
        }
        self.head = folded
        self.compiledChain = compile(inputs: [], outputs: [], shapeless: false) {
            [model, folded] args in
            let sl =
                (folded.shortlist != nil && args[2].dim(2) == folded.shortlist!.count)
                ? folded.shortlist : nil
            return [
                Self.markovChain(
                    model: model, head: folded, context: args[0], seeds: args[1], base: args[2],
                    rows: args.count > 3 ? args[3] : nil, shortlist: sl)
            ]
        }
        self.identity = targetIdentity ?? ObjectIdentifier(target)
        let blockDrafts = model.configuration.draftTokens
        self.draftLimit = min(max(maximumDraftTokens ?? blockDrafts, 1), blockDrafts)
        self.verificationMode = requiredVerificationMode
        self.perRowCommit = commitsAcceptedPrefixPerRow
        self.speculativeBatch = maximumSpeculativeBatch
    }

    /// Compile-only prewarm of extended `contextKV` row counts (`m in [8, 32]`).
    /// `>= 32` queued context rows take the NSG 8 / SK 1 projection; `8` rows
    /// warm the mid GEMM shape. Returns the number of `(m, layer)` projections warmed.
    @discardableResult
    static func prewarmExtendedContextKV(model: Inkling2DSparkModel) -> Int {
        guard CBv2PrewarmAll.enabled else { return 0 }
        let c = model.configuration
        guard (1 ... 16384).contains(c.featureWidth), (1 ... 16).contains(c.numHiddenLayers) else {
            return 0
        }
        var warmed = 0
        for m in [8, 32] {
            for li in 0 ..< c.numHiddenLayers {
                let kv = model.contextKV(
                    layer: li,
                    features: MLXArray.zeros([m, c.featureWidth], dtype: .bfloat16),
                    start: 0)
                eval(kv.keys, kv.values)
                warmed += 1
            }
        }
        return warmed
    }

    /// Compile-only prewarm of `fusedSpecPreambleAndContextKV` sibling (`HAS_SIB`)
    /// and `earlyContext` variants at `k in [2, 3]`, including `position` and
    /// `blockInit` outputs.
    @discardableResult
    static func prewarmExtendedFusedSpec3(
        model: Inkling2DSparkModel,
        kWarm: Int,
        embedParams: (weight: MLXArray, normWeight: MLXArray, eps: Float)?,
        kBufs: [MLXArray],
        vBufs: [MLXArray],
        earlyContextEnabled: Bool
    ) -> (siblingWarmed: Bool, earlyContextWarmed: Int) {
        guard CBv2PrewarmAll.enabled, Inkling2SiblingVerify.enabled,
            Inkling2DecodeSwitches.paged8Active,
            (1 ... 16384).contains(model.configuration.featureWidth),
            kWarm == 2 || kWarm == 3, model.canUseFusedSpec3
        else {
            return (false, 0)
        }
        let c = model.configuration
        var earlyWarmed = 0
        do {
            let sibZero = MLXArray([Int32(0)])
            let fsSibling = model.fusedSpecPreambleAndContextKV(
                targets: MLXArray.zeros([1, kWarm + 1], dtype: .int32),
                drafts: MLXArray.zeros([1, kWarm], dtype: .int32),
                features: MLXArray.zeros([kWarm + 1, c.featureWidth], dtype: .bfloat16),
                start: 0, slots: (0, 0, 0), kBufs: kBufs, vBufs: vBufs,
                depth: kWarm, embedParams: embedParams, siblingFlag: sibZero)
            var sibEval =
                [fsSibling.seedToken, fsSibling.position, fsSibling.markovFeat] + fsSibling.metas
            if let bi = fsSibling.blockInit {
                sibEval.append(contentsOf: [bi.h, bi.residual])
            }
            eval(sibEval)

            if earlyContextEnabled {
                let x = MLXArray.zeros([kWarm + 1, c.featureWidth], dtype: .bfloat16)
                if let kv = model.earlyContextProjection(x, k: kWarm) {
                    for sibling in [nil, sibZero] {
                        let early = model.fusedSpecPreambleAndContextKV(
                            targets: MLXArray.zeros([1, kWarm + 1], dtype: .int32),
                            drafts: MLXArray.zeros([1, kWarm], dtype: .int32),
                            features: x, start: 0, slots: (0, 0, 0),
                            kBufs: kBufs, vBufs: vBufs, depth: kWarm,
                            embedParams: embedParams, siblingFlag: sibling,
                            earlyContext: kv)
                        var earlyEval =
                            [early.seedToken, early.position, early.markovFeat] + early.metas
                        if let bi = early.blockInit {
                            earlyEval.append(contentsOf: [bi.h, bi.residual])
                        }
                        eval(earlyEval)
                        earlyWarmed += 1
                    }
                }
            }
        }
        return (true, earlyWarmed)
    }

    /// Compile-only prewarm of DSpark feature-pack, shortlist SLC-touch, and
    /// MTP seed/draft join Metal pipelines for explicit serving prompt-row
    /// buckets (no hardcoded `[512]` default).
    public func prewarm(promptRows: [Int] = CBv2PrewarmAll.promptRows) {
        guard CBv2PrewarmAll.enabled else { return }
        let c = model.configuration
        let perVisitWidth = c.featureWidth / 4
        let sanitizedRows = CBv2PrewarmAll.sanitizePromptRows(promptRows)
        for rows in sanitizedRows {
            Inkling2Model.prewarmFeaturesOneCopy(rows: rows, width: perVisitWidth)
        }
        model.prewarmShortlistTouch()
        let widths = [3, 4, 8].filter { $0 <= c.draftTokens + 1 }
        if !widths.isEmpty {
            CBv2PrewarmAll.prewarmMTPSeedDraftJoin(widths: widths)
        }
    }

    var configuration: Inkling2DSparkConfiguration { model.configuration }

    // MARK: Policy

    public var mtpTargetIdentity: ObjectIdentifier? { identity }
    public var requiredVerificationMode: CBv2MTPVerificationMode? { verificationMode }
    public var maximumDraftTokens: Int? { draftLimit }
    public var maximumSpeculativeBatch: Int? { speculativeBatch }
    /// Acceptance compares drafts with the target's own (pre-sampled) tokens,
    /// so it is exact at any temperature; drafts stay greedy.
    public var supportsTargetPrefixAcceptance: Bool { true }
    public var commitsAcceptedPrefixPerRow: Bool { perRowCommit }
    public var supportsOrdinaryDecodeHistory: Bool { true }
    public var supportsDepthZeroChaining: Bool { true }
    public var followsInklingAdaptiveDepth: Bool { true }

    /// Context K/V of all three layers (bf16), plus queued feature rows held
    /// until the next round writes them.
    public var requestStateBytesPerToken: Int {
        let c = configuration
        if let boundedPrice { return boundedPrice.bytesPerToken }
        let kv = 2 * c.numKeyValueHeads * c.headDim * 2 * c.numHiddenLayers
        return kv + c.featureWidth * 2
    }
    public var requestStateTokenGranularity: Int { CBv2PagedDefaults.pageSize }
    public var requestStateTokenAllocationPadding: Int {
        boundedPrice?.paddingTokens ?? configuration.blockSize
    }
    /// One envelope for the whole state (`Inkling2DSparkStatePrice`); nil keeps the engine's
    /// fallback for undeclared state, a separate allocation for every byte of a token.
    public var requestStateAllocationSpecs: [CBv2AuxiliaryAllocationSpec]? {
        boundedPrice.map { price in
            [
                .init(
                    bytesPerToken: price.bytesPerToken,
                    tokenGranularity: requestStateTokenGranularity,
                    tokenPadding: price.paddingTokens)
            ]
        }
    }
    public var compactsStepObservedHistory: Bool { boundedPrice != nil }

    public func historyMaintenanceTargets(requestState: any CBv2MTPRequestState) -> [MLXArray] {
        guard boundedPrice != nil else { return [] }
        let s = state(requestState)
        guard s.stagedInputCount == 0, s.configuredBound > 0,
            s.pendingRows >= Self.boundedRowLimit
        else { return [] }
        CBv2WayCounts.took(.boundedDraftRows, s.pendingRows / Self.boundedRowLimit)
        ensureStorage(s)
        flushContext(s)
        boundedFlushCountForTesting += 1
        // The engine submits these now; kept as roots they would hold the written rows
        // until the next round.
        let written = s.roots
        s.roots.removeAll(keepingCapacity: true)
        return written
    }

    // MARK: State

    final class PagedState {
        let backend: PagedKVBackend
        let rows: [PagedSequenceKV]
        let caches: [PagedLayerCache]
        let maximumSequenceLength: Int
        private var released = false

        init(
            configuration c: Inkling2DSparkConfiguration, dtype: DType = .bfloat16,
            maximumSequenceLength: Int
        ) throws {
            self.maximumSequenceLength = maximumSequenceLength
            let kinds = (0 ..< c.numHiddenLayers).map { index in
                CBv2LayerKind(
                    attention: c.isLocal(layer: index)
                        ? .slidingWindow(c.slidingWindowSize) : .full,
                    headDim: c.headDim, kvHeads: c.numKeyValueHeads,
                    queryHeads: c.numAttentionHeads, modelLayerIndex: index)
            }
            let pageTokens = CBv2PagedDefaults.pageSize
            let pageBytes = 2 * c.numKeyValueHeads * c.headDim * pageTokens * max(1, dtype.size)
            let fullPages = (maximumSequenceLength + pageTokens - 1) / pageTokens
            let ringPages =
                (c.slidingWindowSize + CBv2PagedSpeculation.maxSpeculativeSpan
                    + Inkling2DSparkDrafter.contextChunk + pageTokens - 1) / pageTokens
            let pages = kinds.reduce(0) { total, kind in
                if case .full = kind.attention { return total + fullPages + 2 }
                return total + min(fullPages, ringPages) + 2
            }
            let segmentBytes = 4 * 1024 * 1024
            var config = PagedKVPoolConfig(
                capacityBytes: pageBytes * pages + segmentBytes, dtype: dtype,
                maxPrefillChunk: Inkling2DSparkDrafter.contextChunk,
                nominalMaxSequenceLength: maximumSequenceLength,
                segmentSizeBytes: segmentBytes,
                layerDTypes: kinds.map { _ in dtype })
            // The pool charges its grant whole segments (one poison page
            // each, power-of-two sizes, allocation footprint), more than the
            // pages alone past about 41K tokens: grant the row what it charges.
            guard
                let reservation = PagedKVPool.segmentedRowReservationBytes(
                    layerKinds: kinds, maxLength: maximumSequenceLength, config: config)
            else {
                throw CBv2KVError.backendIneligible(
                    reason: "Inkling2 DSpark pool geometry is invalid")
            }
            config.capacityBytes = max(config.capacityBytes, reservation)
            backend = try PagedKVBackend(layerKinds: kinds, config: config)
            let state = try backend.makeSequenceState(
                layerKinds: kinds, promptLength: 0, maxLength: maximumSequenceLength)
            rows = state.map { $0 as! PagedSequenceKV }
            caches = backend.makeLayerCaches()
            for (cache, row) in zip(caches, rows) { cache.setRows([row]) }
        }

        var written: Int { rows[0].absoluteOffset }

        func release() {
            guard !released else { return }
            for cache in caches { cache.setRows([]) }
            backend.release(rows.map { $0 as CBv2SequenceKV? })
            released = true
        }

        deinit { release() }
    }

    /// Pre-allocated contiguous context K/V buffers per layer (`[1, kvHeads, cap, headDim]`),
    /// updated in-place via MLX donor `sliceUpdate` with zero per-round snapshots and zero
    /// concatenation with block K/V. Sliding layers compact when crossing buffer capacity.
    final class ContiguousState {
        nonisolated(unsafe) static let donationPlaceholder: MLXArray = {
            let a = MLXArray(Int32(0))
            eval(a)
            return a
        }()
        let configuration: Inkling2DSparkConfiguration
        let dtype: DType
        let maximumSequenceLength: Int
        var keys: [MLXArray] = []
        var values: [MLXArray] = []
        var evalTargets: [MLXArray] { keys + values }
        var basePositions: [Int]
        var written: Int = 0
        private var released = false

        init(configuration c: Inkling2DSparkConfiguration, dtype: DType, maximumSequenceLength: Int)
        {
            self.configuration = c
            self.dtype = dtype
            self.maximumSequenceLength = maximumSequenceLength
            self.basePositions = Array(repeating: 0, count: c.numHiddenLayers)
        }

        func appendLayer(index: Int, keys newK: MLXArray, values newV: MLXArray) {
            let c = configuration
            let n = newK.dim(2)
            guard n > 0 else { return }
            precondition(
                written + n <= maximumSequenceLength,
                "ContiguousState.appendLayer exceeded maximumSequenceLength (\(written) + \(n) > \(maximumSequenceLength))"
            )
            if keys.isEmpty {
                let aligned = ((n + 128 + 255) / 256) * 256
                let cap = max(n, min(maximumSequenceLength, max(1024, aligned)))
                keys = (0 ..< c.numHiddenLayers).map { _ in
                    MLXArray.zeros([1, c.numKeyValueHeads, cap, c.headDim], dtype: dtype)
                }
                values = (0 ..< c.numHiddenLayers).map { _ in
                    MLXArray.zeros([1, c.numKeyValueHeads, cap, c.headDim], dtype: dtype)
                }
            }
            let slot = written - basePositions[index]
            let oldCap = keys[index].dim(2)
            if slot + n <= oldCap {
                keys[index][0..., 0..., slot ..< (slot + n), 0...] = newK
                values[index][0..., 0..., slot ..< (slot + n), 0...] = newV
                return
            }
            if c.isLocal(layer: index), written > c.slidingWindowSize {
                let retain = min(slot, c.slidingWindowSize)
                let keepStart = slot - retain
                let retainedK = keys[index][0..., 0..., keepStart ..< slot, 0...]
                let retainedV = values[index][0..., 0..., keepStart ..< slot, 0...]
                let targetCap = max(
                    retain + n,
                    min(
                        maximumSequenceLength,
                        max(oldCap, max(c.slidingWindowSize * 2, retain + n + 64))))
                let tail = targetCap - (retain + n)
                if tail > 0 {
                    let zeros = MLXArray.zeros(
                        [1, c.numKeyValueHeads, tail, c.headDim], dtype: dtype)
                    keys[index] = concatenated([retainedK, newK, zeros], axis: 2)
                    values[index] = concatenated([retainedV, newV, zeros], axis: 2)
                } else {
                    keys[index] = concatenated([retainedK, newK], axis: 2)
                    values[index] = concatenated([retainedV, newV], axis: 2)
                }
                basePositions[index] = written - retain
                return
            }
            let needed = slot + n
            let aligned = ((needed + 255) / 256) * 256
            let nextCap = max(needed, min(maximumSequenceLength, max(oldCap * 2, aligned)))
            let tail = nextCap - needed
            let prefixK = keys[index][0..., 0..., 0 ..< slot, 0...]
            let prefixV = values[index][0..., 0..., 0 ..< slot, 0...]
            if tail > 0 {
                let zeros = MLXArray.zeros(
                    [1, c.numKeyValueHeads, tail, c.headDim], dtype: dtype)
                keys[index] = concatenated([prefixK, newK, zeros], axis: 2)
                values[index] = concatenated([prefixV, newV, zeros], axis: 2)
            } else {
                keys[index] = concatenated([prefixK, newK], axis: 2)
                values[index] = concatenated([prefixV, newV], axis: 2)
            }
        }

        func advanceWritten(by n: Int) {
            written += n
        }

        func installSpeculated(
            keys newKeys: [MLXArray], values newValues: [MLXArray], advanceBy n: Int
        ) {
            keys = newKeys
            values = newValues
            written += n
        }

        func contextSlices() -> [(keys: MLXArray, values: MLXArray, startSlot: Int, ctxLen: Int)] {
            let c = configuration
            return (0 ..< c.numHiddenLayers).map { index in
                let endSlot = written - basePositions[index]
                let maxLen = c.isLocal(layer: index) ? c.slidingWindowSize : written
                let ctxLen = min(endSlot, maxLen)
                let startSlot = endSlot - ctxLen
                return (
                    keys: keys[index], values: values[index], startSlot: startSlot, ctxLen: ctxLen
                )
            }
        }

        func snapshotContexts() -> [(keys: MLXArray, values: MLXArray)] {
            contextSlices().map { slice in
                let end = slice.startSlot + slice.ctxLen
                return (
                    keys: slice.keys[0..., 0..., slice.startSlot ..< end, 0...],
                    values: slice.values[0..., 0..., slice.startSlot ..< end, 0...]
                )
            }
        }

        func release() {
            guard !released else { return }
            keys = []
            values = []
            written = 0
            released = true
        }

        deinit { release() }
    }

    final class State: CBv2MTPRequestState {
        let owner: ObjectIdentifier
        /// Next round's draft built behind the in-flight verify (`speculateNextRound`);
        /// usable once `confirmedAccepted` is set.
        var speculation: Speculation?
        var rowCount: MLXArray?
        var siblingFlag: MLXArray?

        struct Speculation {
            let verifyDepth: Int
            let blockDepth: Int
            let startWritten: Int
            let ids: MLXArray
            let rowCount: MLXArray?
            let siblingFlag: MLXArray?
            let sibAware: Bool
            let projectedKV: [(keys: MLXArray, values: MLXArray)]?
            let nextContiguousKeys: [MLXArray]?
            let nextContiguousValues: [MLXArray]?
            var confirmedAccepted: Int? = nil
            /// Built behind a lookup verify under `CBv2MTPLookupSpeculation`: a drafter
            /// round of the same depth may take it; a lookup round never adopts it.
            var afterLookup = false
        }
        var paged: PagedState?
        var contiguous: ContiguousState?
        var contextWritten: Int { paged?.written ?? contiguous?.written ?? 0 }
        var configuredBound = 0
        var committedInputCount = 0
        var stagedInputCount = 0
        var released = false
        /// Feature rows [1, n, featureWidth] queued for the context, in order.
        var pending: [MLXArray] = []
        /// The newest observed row; a round seed carries the same position.
        var frontier: MLXArray?
        var plan: Inkling2DSparkMarkovPlan?
        var markovState: MLXArray?
        var blockHidden: MLXArray?
        var roots: [MLXArray] = []
        /// Set by `discardRound`: the cache already holds the seed's position.
        var seedWritten = false
        /// Set by `stageExternalDraftRound` when it queued the seed row in `pending`
        /// instead of writing it to K/V storage, so `discardRound` can pop it cleanly.
        var stagedSeedPending = false
        /// A prefix checkpoint's context, written at the first flush.
        var restored: Inkling2DSparkPrefixCheckpoint?
        /// Prefix-capture context: the request's prompt, installed once before
        /// observation; observed prompt inputs are its identity evidence.
        var prefixContext: [Int32]?
        var prefixMayInstall = true
        /// True until the first round: only prompt history has been observed.
        var promptOnly = true
        var observedTokens: [MLXArray] = []

        init(owner: ObjectIdentifier) { self.owner = owner }

        var pendingRows: Int { pending.reduce(0) { $0 + $1.dim(1) } }
        var hasPendingPrefillForCostAccounting: Bool {
            (paged == nil && contiguous == nil) || pendingRows > 8
        }
        var arrays: [MLXArray] {
            var out: [MLXArray] = []
            if let p = paged { for c in p.caches { out.append(contentsOf: c.innerState()) } }
            if let c = contiguous { out.append(contentsOf: c.evalTargets) }
            if !pending.isEmpty { out.append(contentsOf: pending) }
            if let f = frontier { out.append(f) }
            if let m = markovState { out.append(m) }
            if let h = blockHidden { out.append(h) }
            if !roots.isEmpty { out.append(contentsOf: roots) }
            if let rowCount { out.append(rowCount) }
            if let siblingFlag { out.append(siblingFlag) }
            if let r = restored { out.append(contentsOf: r.evaluationTargets) }
            return out
        }
    }

    private final class Prepared: CBv2MTPPreparedCapture {}

    private func state(_ value: any CBv2MTPRequestState) -> State {
        guard let s = value as? State, s.owner == ObjectIdentifier(self), !s.released else {
            preconditionFailure("Inkling2 DSpark: foreign or released request state")
        }
        return s
    }

    public func makeRequestState() -> any CBv2MTPRequestState {
        State(owner: ObjectIdentifier(self))
    }

    public func configureRequestState(
        _ requestState: any CBv2MTPRequestState, maximumSequenceLength: Int
    ) throws {
        let s = state(requestState)
        guard maximumSequenceLength > 0 else {
            throw CBv2KVError.backendIneligible(
                reason: "Inkling2 DSpark requires a positive sequence bound")
        }
        let bound = maximumSequenceLength + configuration.blockSize
        if s.configuredBound > 0 {
            guard s.configuredBound >= bound else {
                throw CBv2KVError.backendIneligible(
                    reason: "Inkling2 DSpark state bound \(s.configuredBound) < \(bound)")
            }
            return
        }
        s.configuredBound = bound
        if s.restored != nil || !Self.contiguousKVEnabled || bound > Self.contiguousKVMaxTokens {
            s.paged = try PagedState(
                configuration: configuration, dtype: model.dtype, maximumSequenceLength: bound)
        }
    }

    /// Initializes either `ContiguousState` (zero-copy fast path for non-checkpointed requests)
    /// or `PagedState` (prefix checkpoints or very long bounds).
    private func ensureStorage(_ s: State) {
        if s.contiguous != nil || s.paged != nil { return }
        let bound = s.configuredBound
        precondition(bound > 0, "Inkling2 DSpark state requires an admitted sequence bound")
        if Self.contiguousKVEnabled && s.prefixContext == nil && s.restored == nil
            && bound <= Self.contiguousKVMaxTokens
        {
            s.contiguous = ContiguousState(
                configuration: configuration, dtype: model.dtype, maximumSequenceLength: bound)
        } else {
            do {
                s.paged = try PagedState(
                    configuration: configuration, dtype: model.dtype, maximumSequenceLength: bound)
            } catch {
                preconditionFailure("Inkling2 DSpark PagedState allocation failed: \(error)")
            }
        }
    }

    public func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture { Prepared() }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        preconditionFailure("Inkling2 DSpark requires request-owned state")
    }

    public func observeCommittedTarget(
        _ observation: CBv2MTPCommittedTargetObservation,
        requestState: any CBv2MTPRequestState
    ) {
        let s = state(requestState)
        s.speculation = nil
        s.rowCount = nil
        s.siblingFlag = nil
        precondition(s.stagedInputCount == 0)
        let n = observation.tokens.dim(1)
        precondition(
            observation.tokens.ndim == 2 && observation.tokens.dim(0) == 1
                && observation.hidden.ndim == 3 && observation.hidden.dim(0) == 1
                && observation.hidden.dim(1) == n
                && observation.hidden.dim(2) == configuration.featureWidth,
            "Inkling2 DSpark observation \(observation.hidden.shape) is not [1, n, features]")
        guard n > 0 else { return }
        s.committedInputCount += n
        if s.promptOnly {
            // Identity evidence matters only while a capture strictly inside
            // the installed prompt is still possible (capturePrefixCheckpoint);
            // past it, or with no capture context, the list would only grow
            // (an ordinary-decode stretch before the first round).
            if let context = s.prefixContext, s.committedInputCount < context.count {
                s.observedTokens.append(observation.tokens)
            } else {
                s.observedTokens = []
            }
        }
        var rows = observation.hidden
        if s.seedWritten && s.frontier == nil {
            // A discarded round already wrote this carry row.
            s.seedWritten = false
            guard n > 1 else { return }
            rows = rows[0..., 1..., 0...]
        }
        let count = rows.dim(1)
        if let frontier = s.frontier { s.pending.append(frontier) }
        if count > 1 { s.pending.append(rows[0..., 0 ..< (count - 1), 0...]) }
        s.frontier = rows[0..., (count - 1) ..< count, 0...]
        // Flush prompt context rows during prefill observation (> 8 rows) so Round 1 of timed
        // decode only projects the 1-row seed and does not disable zero-bubble draft pre-launch.
        // `EngineLoopV2+MTPExecution` evaluates `evaluationTargets(for: state)` with the step.
        if Self.prefillFlushEnabled, s.prefixContext == nil, s.restored == nil,
            s.configuredBound > 0, s.pendingRows > 8
        {
            ensureStorage(s)
            flushContext(s)
        }
    }

    /// Writes every queued feature row into the context cache. Returns true if any rows were written.
    @discardableResult
    private func flushContext(_ s: State) -> Bool {
        if let contiguous = s.contiguous {
            guard !s.pending.isEmpty else { return false }
            let rows = s.pending.count == 1 ? s.pending[0] : concatenated(s.pending, axis: 1)
            s.pending.removeAll(keepingCapacity: true)
            let total = rows.dim(1)
            if contiguous.keys.isEmpty, contiguous.written == 0, total >= 32,
                rows.dtype == .bfloat16, model.canUseFusedPrefillCtx3
            {
                let aligned = ((total + 128 + 255) / 256) * 256
                let cap = max(total, min(contiguous.maximumSequenceLength, max(1024, aligned)))
                let features = rows.reshaped(total, configuration.featureWidth)
                let (newK, newV) = model.fusedPrefillContextKV(
                    features: features, start: 0, cap: cap)
                contiguous.installSpeculated(keys: newK, values: newV, advanceBy: total)
                return true
            }
            for start in stride(from: 0, to: total, by: Self.contextChunk) {
                let end = min(start + Self.contextChunk, total)
                let features =
                    (start == 0 && end == total)
                    ? rows.reshaped(total, configuration.featureWidth)
                    : rows.squeezed(axis: 0)[start ..< end, 0...]
                let position = contiguous.written
                for index in 0 ..< configuration.numHiddenLayers {
                    let (keys, values) = model.contextKV(
                        layer: index, features: features, start: position)
                    contiguous.appendLayer(index: index, keys: keys, values: values)
                }
                contiguous.advanceWritten(by: end - start)
            }
            return true
        }
        guard let paged = s.paged else { return false }
        if let restored = s.restored {
            writeRestored(restored, into: s)
            s.restored = nil
        }
        guard !s.pending.isEmpty else { return false }
        let rows = s.pending.count == 1 ? s.pending[0] : concatenated(s.pending, axis: 1)
        s.pending.removeAll(keepingCapacity: true)
        let total = rows.dim(1)
        for start in stride(from: 0, to: total, by: Self.contextChunk) {
            let end = min(start + Self.contextChunk, total)
            let features =
                (start == 0 && end == total)
                ? rows.reshaped(total, configuration.featureWidth)
                : rows.squeezed(axis: 0)[start ..< end, 0...]
            let position = paged.written
            for (index, cache) in paged.caches.enumerated() {
                let (keys, values) = model.contextKV(
                    layer: index, features: features, start: position)
                s.roots += cache.appendTrusted(keys: keys, values: values)
            }
        }
        return true
    }

    /// Common round preparation: marks prompt complete, queues seed row unless already written,
    /// ensures storage exists, and flushes pending context rows.
    @discardableResult
    private func prepareRoundContext(_ s: State, seed hidden: MLXArray) -> Bool {
        precondition(
            hidden.ndim == 3 && hidden.dim(0) == 1 && hidden.dim(1) == 1
                && hidden.dim(2) == configuration.featureWidth,
            "Inkling2 DSpark seed hidden \(hidden.shape) is not [1, 1, features]")
        s.promptOnly = false
        s.prefixMayInstall = false
        if !s.observedTokens.isEmpty { s.observedTokens.removeAll(keepingCapacity: true) }
        // The seed row replaces the observed frontier (same position).
        s.frontier = nil
        if s.seedWritten {
            s.seedWritten = false
        } else {
            s.pending.append(hidden)
        }
        ensureStorage(s)
        return flushContext(s)
    }

    /// Writes the queued context and the seed row (the position before the
    /// anchor), and returns the anchor position and each layer's attendable
    /// context K/V (sliding layers hold only their window).
    private func beginRound(_ s: State, seed hidden: MLXArray) -> (
        position: Int, contexts: [(keys: MLXArray, values: MLXArray)]
    ) {
        prepareRoundContext(s, seed: hidden)
        if let contiguous = s.contiguous {
            return (contiguous.written, contiguous.snapshotContexts())
        }
        guard let paged = s.paged else {
            preconditionFailure("Inkling2 DSpark state requires an admitted sequence bound")
        }
        let contexts = paged.rows.map { row -> (keys: MLXArray, values: MLXArray) in
            let snapshot = row.snapshot()
            return (snapshot.keys, snapshot.values)
        }
        return (paged.written, contexts)
    }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
        requestState: any CBv2MTPRequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let s = state(requestState)
        s.speculation = nil
        s.rowCount = nil
        s.siblingFlag = nil
        let c = configuration
        precondition(s.stagedInputCount < draftLimit && tokens.shape == [1, 1])
        if s.stagedInputCount == 0 {
            prepareRoundContext(s, seed: hidden)
            let anchors = target.dsparkNormedEmbedding(tokens).reshaped(1, c.hiddenSize)
            let maskRows: MLXArray
            if let contiguous = s.contiguous {
                maskRows = model.blockHiddenContiguous(
                    anchor: anchors, position: contiguous.written,
                    contexts: contiguous.contextSlices(), activeDepth: draftLimit)
            } else {
                let paged = s.paged!
                let contexts = paged.rows.map {
                    row -> (keys: MLXArray, values: MLXArray, mask: MLXArray?) in
                    let snapshot = row.snapshot()
                    return (keys: snapshot.keys, values: snapshot.values, mask: nil)
                }
                maskRows = model.blockHidden(
                    anchors: anchors, positions: [paged.written], contexts: contexts,
                    activeDepth: draftLimit)
            }
            s.blockHidden = maskRows
            s.plan = model.markovPlan(
                rows: maskRows,
                markovFeatures: model.markovFeatures(hidden.reshaped(1, c.featureWidth)),
                head: head)
            s.markovState = model.initialMarkovState(batch: 1)
        }
        let step = s.stagedInputCount
        let plan = s.plan!
        let next = model.markovStep(
            state: s.markovState!, previous: tokens.reshaped(1).asType(.int32),
            context: plan.context[0..., step ..< (step + 1), 0...].squeezed(axis: 1))
        s.markovState = next.state
        let ids = model.draftTokens(plan: plan, step: step, latent: next.latent, head: head)
        s.stagedInputCount += 1
        s.roots += [ids, next.state]
        return (ids, s.blockHidden![0..., step ..< (step + 1), 0...])
    }

    /// Drafts `depth` tokens for every row at once: one block forward over
    /// all rows (contexts padded and masked) and one Markov chain whose base
    /// logits read the unembedding once. Each state stages `depth` inputs, as
    /// `depth` calls of `draftStep` would. Returns [rows, depth] int32.
    public func draftBlock(
        tokens: [MLXArray], hidden: [MLXArray], requestStates: [any CBv2MTPRequestState],
        depth: Int
    ) -> MLXArray {
        draftBlock(
            tokens: tokens, hidden: hidden, requestStates: requestStates, depth: depth,
            coupled: nil)
    }

    /// `draftBlock` whose proposals come from `selection` (coupled drafting,
    /// `CBv2MTPConfig.coupledProposals`): each step forms the full draft
    /// logits and the next Markov step consumes the selected token. Stages
    /// exactly what `draftBlock` stages; the context cache never holds drafts,
    /// so a rejected proposal leaves nothing to roll back.
    public func draftBlock(
        tokens: [MLXArray], hidden: [MLXArray], requestStates: [any CBv2MTPRequestState],
        depth: Int, selection: CBv2MTPBlockProposalSelection
    ) -> MLXArray {
        draftBlock(
            tokens: tokens, hidden: hidden, requestStates: requestStates, depth: depth,
            coupled: selection)
    }

    /// Rounds drafted with a coupled selection (tests).
    var coupledRoundCountForTesting = 0
    var boundedFlushCountForTesting = 0
    var postVerifySpeculationCountForTesting = 0
    var postVerifySpeculationAdoptedCountForTesting = 0

    private func draftBlock(
        tokens: [MLXArray], hidden: [MLXArray], requestStates: [any CBv2MTPRequestState],
        depth: Int, coupled selection: CBv2MTPBlockProposalSelection?
    ) -> MLXArray {
        let c = configuration
        let batch = requestStates.count
        precondition(
            batch > 0 && tokens.count == batch && hidden.count == batch
                && (1 ... draftLimit).contains(depth))
        let singleState = batch == 1 ? state(requestStates[0]) : nil
        let states = batch == 1 ? [singleState!] : requestStates.map { state($0) }
        if batch == 1, selection == nil, !benchmarkNullDrafts,
            let s = singleState, let spec = s.speculation, let accepted = spec.confirmedAccepted,
            spec.blockDepth >= depth, !spec.afterLookup || spec.blockDepth == depth,
            s.stagedInputCount == 0,
            !s.seedWritten, s.restored == nil, s.pendingRows == accepted
        {
            let chainedStart = CBv2StepProfiler.enabled ? CFAbsoluteTimeGetCurrent() : 0
            var matched = false
            if let contiguous = s.contiguous, contiguous.written == spec.startWritten,
                let nextKeys = spec.nextContiguousKeys, let nextValues = spec.nextContiguousValues
            {
                contiguous.installSpeculated(
                    keys: nextKeys, values: nextValues, advanceBy: accepted + 1)
                matched = true
            } else if let paged = s.paged, paged.written == spec.startWritten,
                let projectedKV = spec.projectedKV
            {
                for (index, cache) in paged.caches.enumerated() {
                    let kv = projectedKV[index]
                    s.roots += cache.appendTrusted(
                        keys: kv.keys[0..., 0..., 0 ..< (accepted + 1), 0...],
                        values: kv.values[0..., 0..., 0 ..< (accepted + 1), 0...])
                }
                matched = true
            }
            if matched {
                postVerifySpeculationAdoptedCountForTesting += 1
                s.speculation = nil
                s.rowCount = nil
                s.siblingFlag = nil
                s.promptOnly = false
                s.prefixMayInstall = false
                if !s.observedTokens.isEmpty { s.observedTokens.removeAll(keepingCapacity: true) }
                s.frontier = nil
                s.pending.removeAll(keepingCapacity: true)
                if CBv2StepProfiler.enabled {
                    CBv2StepProfiler.record(
                        "v2.mtp.draft.chained", seconds: CFAbsoluteTimeGetCurrent() - chainedStart)
                }
                let drafted = spec.blockDepth == depth ? spec.ids : spec.ids[0..., 0 ..< depth]
                s.stagedInputCount = depth
                if spec.blockDepth == 3, depth == 2, !spec.afterLookup, let limit = spec.rowCount {
                    // A shorter linear prefix keeps the device mask. It never
                    // inherits a sibling flag from a three-draft chain.
                    s.rowCount = MLX.minimum(limit, Inkling2RowSkip.three)
                } else {
                    s.rowCount =
                        (spec.blockDepth == depth && (depth == 2 || depth == 3 || depth == 4))
                        ? spec.rowCount : nil
                }
                s.siblingFlag =
                    (CBv2MTPSiblingVerifySpeculation.roundAllowsSiblingDraft
                        && spec.blockDepth == depth && (depth == 2 || depth == 3))
                    ? spec.siblingFlag : nil
                s.roots.append(drafted)
                return drafted
            }
        }
        for s in states {
            s.speculation = nil
            s.rowCount = nil
            s.siblingFlag = nil
        }
        if benchmarkNullDrafts {
            // No context writes, block forward or Markov chain: drafter cost zero.
            let result = MLXArray.zeros([batch, depth], dtype: .int32)
            for s in states {
                precondition(s.stagedInputCount == 0)
                s.stagedInputCount = depth
                s.roots.append(result)
            }
            return result
        }
        let rawSeeds = batch == 1 ? tokens[0] : concatenated(tokens, axis: 0)
        let seeds = rawSeeds.dtype == .int32 ? rawSeeds : rawSeeds.asType(.int32)
        let anchors = target.dsparkNormedEmbedding(seeds).reshaped(batch, c.hiddenSize)
        let maskRows: MLXArray
        if let s = singleState {
            precondition(
                s.stagedInputCount == 0 && tokens[0].ndim == 2 && tokens[0].dim(0) == 1
                    && tokens[0].dim(1) == 1)
            let flushed = prepareRoundContext(s, seed: hidden[0])
            if let contiguous = s.contiguous {
                if Self.earlyContextSubmitEnabled && flushed && selection == nil {
                    var early = contiguous.evalTargets
                    early.append(anchors)
                    asyncEval(early)
                }
                maskRows = model.blockHiddenContiguous(
                    anchor: anchors, position: contiguous.written,
                    contexts: contiguous.contextSlices(), activeDepth: depth)
            } else {
                let paged = s.paged!
                let contexts = paged.rows.map {
                    row -> (keys: MLXArray, values: MLXArray, mask: MLXArray?) in
                    let snapshot = row.snapshot()
                    return (keys: snapshot.keys, values: snapshot.values, mask: nil)
                }
                maskRows = model.blockHidden(
                    anchors: anchors, positions: [paged.written], contexts: contexts,
                    activeDepth: depth)
            }
        } else if Self.rowBlocksEnabled || boundedPrice != nil {
            // Padded contexts would hold the longest row's length for every row, which a
            // short request's price does not cover.
            var rowBlocks: [MLXArray] = []
            rowBlocks.reserveCapacity(batch)
            for (row, s) in states.enumerated() {
                precondition(s.stagedInputCount == 0 && tokens[row].shape == [1, 1])
                prepareRoundContext(s, seed: hidden[row])
                if let contiguous = s.contiguous {
                    rowBlocks.append(
                        model.blockHiddenContiguous(
                            anchor: anchors[row ..< (row + 1)], position: contiguous.written,
                            contexts: contiguous.contextSlices(), activeDepth: depth))
                } else {
                    let paged = s.paged!
                    let contexts = paged.rows.map {
                        r -> (keys: MLXArray, values: MLXArray, mask: MLXArray?) in
                        let snapshot = r.snapshot()
                        return (keys: snapshot.keys, values: snapshot.values, mask: nil)
                    }
                    rowBlocks.append(
                        model.blockHidden(
                            anchors: anchors[row ..< (row + 1)], positions: [paged.written],
                            contexts: contexts, activeDepth: depth))
                }
            }
            maskRows = concatenated(rowBlocks, axis: 0)
            CBv2WayCounts.took(.rowBlocks, batch)
        } else {
            var positions: [Int] = []
            var rowContexts: [[(keys: MLXArray, values: MLXArray)]] = []
            for (index, s) in states.enumerated() {
                precondition(s.stagedInputCount == 0 && tokens[index].shape == [1, 1])
                let round = beginRound(s, seed: hidden[index])
                positions.append(round.position)
                rowContexts.append(round.contexts)
            }
            let contexts = (0 ..< c.numHiddenLayers).map { layer in
                Self.padded(rowContexts.map { $0[layer] }, block: c.blockSize)
            }
            maskRows = model.blockHidden(
                anchors: anchors, positions: positions, contexts: contexts, activeDepth: depth)
        }
        let hiddenFlat =
            batch == 1
            ? hidden[0].reshaped(1, c.featureWidth)
            : concatenated(hidden, axis: 0).reshaped(batch, c.featureWidth)
        // Every chain below (coupled selection, `compiledChain`, row-skip/greedy loop) discards
        // its Markov state after the last step, whose context row only feeds the latent bank,
        // so the plan's last row is TERMINAL. `needNextState` gating is unchanged.
        let plan = model.markovPlan(
            rows: maskRows,
            markovFeatures: model.markovFeatures(hiddenFlat),
            head: head, terminal: Inkling2DSparkModel.terminalContextEnabled)
        if Self.pipelinedSubmission {
            // The engine's round submission joins these; nothing waits here.
            asyncEval(
                [maskRows, plan.context] + states.flatMap(\.arrays)
                    + [plan.baseLogits, plan.listedLogits, plan.lower, plan.upper].compactMap { $0 }
            )
        }
        var rowCount: MLXArray?
        var siblingFlag: MLXArray?
        let result: MLXArray
        if let selection {
            // Full draft logits per step: the certified/shortlist plan keeps no
            // full base logits, so its rows take one full product here.
            let base =
                plan.baseLogits
                ?? Inkling2DSparkModel.baseProduct(
                    maskRows.reshaped(batch * depth, c.hiddenSize),
                    head.unembedding
                ).reshaped(batch, depth, -1)
            var markov = model.initialMarkovState(batch: batch)
            var previous = seeds.reshaped(batch)
            var drafts: [MLXArray] = []
            for step in 0 ..< depth {
                let sr = step ..< (step + 1)
                let next = model.markovStep(
                    state: markov, previous: previous,
                    context: plan.context[0..., sr, 0...].squeezed(axis: 1))
                markov = next.state
                let logits = model.draftLogits(
                    base: base[0..., sr, 0...].squeezed(axis: 1), latent: next.latent, head: head)
                previous =
                    selection.propose(logits, step: step)?.asType(.int32)
                    ?? argMax(logits, axis: -1).asType(.int32)
                drafts.append(previous)
            }
            result = stacked(drafts, axis: 1)
            coupledRoundCountForTesting += 1
        } else if Self.compiledChainEnabled,
            !(batch == 1 && (depth == 2 || depth == 3 || depth == 4) && rowSkipParameters != nil),
            let base = plan.listedLogits ?? plan.baseLogits
        {
            let chainArgs =
                plan.rows.map { [plan.context, seeds.reshaped(batch), base, $0] }
                ?? [plan.context, seeds.reshaped(batch), base]
            result = compiledChain(chainArgs)[0]
        } else {
            var markov: MLXArray? = nil
            var previous = seeds.reshaped(batch)
            var drafts: [MLXArray] = []
            drafts.reserveCapacity(depth)
            var fusedResult: MLXArray? = nil
            var probability: MLXArray?
            var sibCandidate: MLXArray?
            let activeRowSkip =
                (batch == 1 && (depth == 2 || depth == 3 || depth == 4))
                ? activeRowSkipParameters(
                    allowSibling: CBv2MTPSiblingVerifySpeculation.roundAllowsSiblingDraft)
                : nil
            let forkStep =
                (activeRowSkip?.siblingAllowed == true) ? Self.siblingForkStep(depth: depth) : nil
            let depth1Step =
                (activeRowSkip?.siblingAllowed == true) ? Self.siblingDepth1Step(depth: depth) : nil
            let useRowSkip = activeRowSkip != nil
            for step in 0 ..< depth {
                let gStep = (useRowSkip && Inkling2RowSkip.gateDeadSteps && step > 0) ? step : 0
                let next = model.markovStep(
                    state: markov ?? previous, previous: previous,
                    context: plan.context[0..., step ..< (step + 1), 0...].squeezed(axis: 1),
                    zeroState: step == 0, gateStep: gStep, previousRowCount: rowCount,
                    previousProbability: probability, rowSkipParameters: activeRowSkip?.params,
                    needNextState: step < depth - 1)
                markov = next.state
                let isFinalAppend = (step == depth - 1 && (depth == 2 || depth == 3 || depth == 4))
                if let activeRowSkip {
                    let selected = model.draftWithRowSkip(
                        plan: plan, step: step, latent: next.latent, head: head,
                        previousProbability: probability ?? Inkling2RowSkip.one,
                        previousRowCount: rowCount ?? Inkling2RowSkip.oneRow,
                        parameters: activeRowSkip.params,
                        appendPrev: isFinalAppend ? drafts : [], gateStep: gStep,
                        previousSiblingState: (step == forkStep || step == depth1Step)
                            ? sibCandidate : nil)
                    previous = selected.ids
                    probability = selected.probability
                    rowCount = selected.rowCount
                    if activeRowSkip.siblingAllowed {
                        if step == 0 { sibCandidate = selected.siblingState }
                        if step == depth1Step, let st = selected.siblingState { sibCandidate = st }
                        if step == forkStep, let st = selected.siblingState {
                            siblingFlag = st[0 ..< 1]
                        }
                    }
                    if isFinalAppend { fusedResult = previous } else { drafts.append(previous) }
                } else {
                    previous = model.draftTokens(
                        plan: plan, step: step, latent: next.latent, head: head,
                        appendPrev: isFinalAppend ? drafts : [])
                    if isFinalAppend { fusedResult = previous } else { drafts.append(previous) }
                }
            }
            result =
                fusedResult
                ?? (depth == 1 ? drafts[0].reshaped(batch, 1) : stacked(drafts, axis: 1))
        }
        if let s = singleState {
            s.rowCount = rowCount
            s.siblingFlag = siblingFlag
            s.stagedInputCount = depth
            s.roots.append(result)
        } else {
            for s in states {
                s.stagedInputCount = depth
                s.roots.append(result)
            }
        }
        return result
    }

    /// Right-pads per-row context K/V to one length and masks the padding.
    static func padded(_ rows: [(keys: MLXArray, values: MLXArray)], block: Int) -> (
        keys: MLXArray, values: MLXArray, mask: MLXArray?
    ) {
        let lengths = rows.map { $0.keys.dim(2) }
        let longest = lengths.max() ?? 0
        guard rows.count > 1 else {
            return (rows[0].keys, rows[0].values, nil)
        }
        func pad(_ x: MLXArray, _ length: Int) -> MLXArray {
            guard length < longest else { return x }
            var shape = x.shape
            shape[2] = longest - length
            return concatenated([x, MLXArray.zeros(shape, dtype: x.dtype)], axis: 2)
        }
        let keys = concatenated(
            zip(rows, lengths).map { pad($0.0.keys, $0.1) }, axis: 0)
        let values = concatenated(
            zip(rows, lengths).map { pad($0.0.values, $0.1) }, axis: 0)
        guard lengths.contains(where: { $0 != longest }) else { return (keys, values, nil) }
        let columns = MLXArray(Int32(0) ..< Int32(longest + block)).reshaped(1, -1)
        let limits = MLXArray(lengths.map { Int32($0) }).reshaped(-1, 1)
        let visible = (columns .< limits) .|| (columns .>= Int32(longest))
        return (keys, values, visible.reshaped(rows.count, 1, 1, longest + block))
    }

    public func evaluationTargets(for requestState: any CBv2MTPRequestState) -> [MLXArray] {
        state(requestState).arrays
    }

    public func finalizeRound(
        requestState: any CBv2MTPRequestState, confirmedInputTokens: Int,
        committedDraftTokens: MLXArray, committedTargetHidden: MLXArray
    ) {
        let s = state(requestState)
        precondition(
            s.stagedInputCount > 0
                && (1 ... (s.stagedInputCount + 1)).contains(confirmedInputTokens))
        let n = committedDraftTokens.dim(1)
        precondition(
            n <= s.stagedInputCount && n <= confirmedInputTokens - 1
                && committedTargetHidden.ndim == 3 && committedTargetHidden.dim(0) == 1
                && committedTargetHidden.dim(1) == n
                && committedTargetHidden.dim(2) == configuration.featureWidth)
        // Rows 0 ..< n are the anchor and accepted drafts; the next seed
        // carries row n.
        if n > 0 { s.pending.append(committedTargetHidden) }
        s.committedInputCount += confirmedInputTokens
        clearRound(s)
    }

    /// Context writes are committed target truth and stay; the seed row they
    /// include must not be written twice if the carry is replayed.
    public func discardRound(requestState: any CBv2MTPRequestState) {
        let s = state(requestState)
        s.speculation = nil
        s.rowCount = nil
        s.siblingFlag = nil
        guard s.stagedInputCount > 0 else { return }
        if s.stagedSeedPending {
            _ = s.pending.popLast()
        } else {
            s.seedWritten = true
        }
        clearRound(s)
    }

    private func clearRound(_ s: State) {
        s.stagedInputCount = 0
        s.stagedSeedPending = false
        s.plan = nil
        s.markovState = nil
        s.blockHidden = nil
        s.roots.removeAll(keepingCapacity: true)
    }

    public func releaseRequestState(_ requestState: any CBv2MTPRequestState) {
        guard let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released
        else { return }
        clearRound(s)
        s.speculation = nil
        s.rowCount = nil
        s.siblingFlag = nil
        s.paged?.release()
        s.paged = nil
        s.contiguous?.release()
        s.contiguous = nil
        s.configuredBound = 0
        s.pending = []
        s.frontier = nil
        s.restored = nil
        s.observedTokens = []
        s.prefixContext = nil
        s.committedInputCount = 0
        s.released = true
    }
}

extension Inkling2DSparkDrafter: CBv2MTPCoupledBlockDrafter {
    /// The engine configuration the drafter ships with: on, up to the
    /// checkpoint's full block (7 drafts), up to eight speculating rows, one
    /// verify window per round. `adaptive` lets the engine's marginal policy
    /// pick each round's depth from the request's measured acceptance and the
    /// measured cost of each window depth (down to plain decode where drafting
    /// does not pay); otherwise every round drafts `maxDraftTokens`. The exactness of
    /// the window is the target's claim (`requiredVerificationMode`).
    /// `coupledProposals` (off by default) lets sampled rows under exact
    /// acceptance propose their verify draw's keyed race instead of the
    /// argmax; output is unchanged.
    public static func defaultMTPConfig(
        maxDraftTokens: Int = 7, adaptive: Bool = true, maxSpeculativeRows: Int = 8,
        coupledProposals: Bool = false
    ) -> CBv2MTPConfig {
        CBv2MTPConfig(
            enabled: true, maxDraftTokens: maxDraftTokens,
            maxSpeculativeBatch: maxSpeculativeRows,
            fixedDraftTokens: adaptive ? nil : maxDraftTokens, verificationMode: .rectangular,
            maxAutomaticRectangularTokens: maxSpeculativeRows * (maxDraftTokens + 1),
            costCurveDepthSelection: true,
            speculativeBatchLimit: maxSpeculativeRows,
            coupledProposals: coupledProposals)
    }
}

/// Zero-bubble post-verify device-outcome speculation directly behind the in-flight verify.
/// Prefers zero-copy `ContiguousState` + fused FlashDecoding SDPA (`devicePositions` + dynamic
/// per-layer `[startSlot, ctxLen]` `meta` with zero mask / zero concat), falling back to
/// `PagedState` when `contiguous` is inactive.
extension Inkling2DSparkDrafter: CBv2MTPEarlyProjecting {
    /// Either the DSpark switch or the master overlap switch can disable speculation.
    private static let postVerifySpecEnvEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_DSPARK_POST_VERIFY_SPEC", default: true)
    @TaskLocal static var postVerifySpecOverride: Bool? = nil

    static var postVerifySpeculationEnabled: Bool {
        CBv2MTPPostVerifyOverlap.enabled && (postVerifySpecOverride ?? postVerifySpecEnvEnabled)
    }

    static let earlyContextFromEnvironment = environmentSwitch("DARKBLOOM_INKLING2_EARLY_CTX")
    @TaskLocal static var earlyContextOverride: Bool? = nil
    static var earlyContextEnabled: Bool { earlyContextOverride ?? earlyContextFromEnvironment }

    public func projectVerifyFeatures(
        _ hidden: MLXArray, depth k: Int, requestState: any CBv2MTPRequestState
    ) -> MLXArray? {
        guard Self.earlyContextEnabled, Self.postVerifySpeculationEnabled, !benchmarkNullDrafts,
            k == 2 || k == 3, hidden.shape == [1, k + 1, configuration.featureWidth],
            hidden.dtype == .bfloat16, configuration.numHiddenLayers == 3,
            let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released,
            s.speculation == nil, s.stagedInputCount >= k,
            s.pending.isEmpty, s.restored == nil, !s.seedWritten,
            let contiguous = s.contiguous, contiguous.keys.count == 3,
            model.canUseFusedContiguousSDPA, model.canUseFusedSpec3
        else { return nil }
        for layer in 0 ..< 3 {
            let slot = contiguous.written - contiguous.basePositions[layer]
            guard slot >= 0, slot + k + 1 <= contiguous.keys[layer].dim(2) else { return nil }
        }
        return model.earlyContextProjection(hidden, k: k)
    }

    public func speculateNextRound(
        targetTokens: MLXArray, targetHidden: MLXArray, draftTokens: MLXArray, depth k: Int,
        draftDepth: Int, requestState: any CBv2MTPRequestState, earlyContext: MLXArray?
    ) -> [MLXArray] {
        guard Self.postVerifySpeculationEnabled, !benchmarkNullDrafts,
            let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released,
            s.speculation == nil, s.stagedInputCount >= k, k > 0,
            s.pending.isEmpty, s.restored == nil, !s.seedWritten
        else { return [] }
        let c = configuration
        let n = k + 1
        guard targetHidden.ndim == 3, targetHidden.dim(0) == 1, targetHidden.dim(1) >= n,
            targetHidden.dim(2) == c.featureWidth
        else { return [] }

        let targets = targetTokens.reshaped([1, n]).asType(.int32)
        let drafts = draftTokens.reshaped([1, k]).asType(.int32)
        let features =
            targetHidden.dim(1) == n
            ? targetHidden.reshaped(n, c.featureWidth)
            : targetHidden.squeezed(axis: 0)[0 ..< n, 0...]
        let depth = min(max(draftDepth, 1), draftLimit)

        var nextRowCount: MLXArray?
        var nextSiblingFlag: MLXArray?
        func finishDraft(rows: MLXArray, markovFeat: MLXArray, seed: MLXArray) -> MLXArray {
            // Last proposal's state is discarded (latent-only): TERMINAL plan.
            let plan = model.markovPlan(
                rows: rows, markovFeatures: markovFeat, head: head,
                terminal: Inkling2DSparkModel.terminalContextEnabled)
            var markov: MLXArray? = nil
            var previous = seed.reshaped(1)
            var proposals: [MLXArray] = []
            proposals.reserveCapacity(depth)
            var probability: MLXArray?
            var sibCandidate: MLXArray?
            let activeRowSkip =
                (depth == 2 || depth == 3 || depth == 4)
                ? activeRowSkipParameters(
                    allowSibling: CBv2MTPSiblingVerifySpeculation.roundAllowsSiblingDraft)
                : nil
            let forkStep =
                (activeRowSkip?.siblingAllowed == true) ? Self.siblingForkStep(depth: depth) : nil
            let depth1Step =
                (activeRowSkip?.siblingAllowed == true) ? Self.siblingDepth1Step(depth: depth) : nil
            let useRowSkip = activeRowSkip != nil
            for step in 0 ..< depth {
                let gStep = (useRowSkip && Inkling2RowSkip.gateDeadSteps && step > 0) ? step : 0
                let next = model.markovStep(
                    state: markov ?? previous, previous: previous,
                    context: plan.context[0..., step ..< (step + 1), 0...].squeezed(axis: 1),
                    zeroState: step == 0, gateStep: gStep, previousRowCount: nextRowCount,
                    previousProbability: probability, rowSkipParameters: activeRowSkip?.params,
                    needNextState: step < depth - 1)
                markov = next.state
                let isFinalAppend = (step == depth - 1 && (depth == 2 || depth == 3 || depth == 4))
                if let activeRowSkip {
                    let selected = model.draftWithRowSkip(
                        plan: plan, step: step, latent: next.latent, head: head,
                        previousProbability: probability ?? Inkling2RowSkip.one,
                        previousRowCount: nextRowCount ?? Inkling2RowSkip.oneRow,
                        parameters: activeRowSkip.params,
                        appendPrev: isFinalAppend ? proposals : [], gateStep: gStep,
                        previousSiblingState: (step == forkStep || step == depth1Step)
                            ? sibCandidate : nil)
                    previous = selected.ids
                    probability = selected.probability
                    nextRowCount = selected.rowCount
                    if activeRowSkip.siblingAllowed {
                        if step == 0 { sibCandidate = selected.siblingState }
                        if step == depth1Step, let st = selected.siblingState { sibCandidate = st }
                        if step == forkStep, let st = selected.siblingState {
                            nextSiblingFlag = st[0 ..< 1]
                        }
                    }
                    if isFinalAppend { return previous }
                } else {
                    previous = model.draftTokens(
                        plan: plan, step: step, latent: next.latent, head: head,
                        appendPrev: isFinalAppend ? proposals : [])
                    if isFinalAppend { return previous }
                }
                proposals.append(previous)
            }
            return depth == 1 ? proposals[0].reshaped(1, 1) : stacked(proposals, axis: 1)
        }

        func fallbackPreamble() -> (accepted: MLXArray, seedToken: MLXArray, anchor: MLXArray) {
            let acc = cumprod(equal(drafts, targets[0..., 0 ..< k]).asType(.int32), axis: 1).sum()
                .asType(.int32)
            let seed = maximum(
                takeAlong(targets, acc.reshaped([1, 1]), axis: 1), MLXArray(Int32(0)))
            return (acc, seed, target.dsparkNormedEmbedding(seed).reshaped(1, c.hiddenSize))
        }

        if let contiguous = s.contiguous, !contiguous.keys.isEmpty,
            contiguous.keys.count == c.numHiddenLayers, model.canUseFusedContiguousSDPA
        {
            let start = contiguous.written
            for layer in 0 ..< c.numHiddenLayers {
                let slot = start - contiguous.basePositions[layer]
                guard slot >= 0, slot + n <= contiguous.keys[layer].dim(2) else { return [] }
            }
            if CBv2MTPLookupSpeculation.exactAfterLookup {
                return exactSpeculationAfterLookup(
                    s, contiguous: contiguous, targets: targets, drafts: drafts,
                    features: features, targetHidden: targetHidden, k: k, depth: depth,
                    finishDraft: finishDraft, rowCount: { nextRowCount },
                    siblingFlag: { nextSiblingFlag })
            }
            if model.canUseFusedSpec3 && c.numHiddenLayers == 3 && features.dtype == .bfloat16 {
                let curSib =
                    (CBv2MTPSiblingVerifySpeculation.verifyUsedSiblingFlag
                        && (k == 2 || (k == 3 && Inkling2SiblingVerify.k3Enabled))
                        && Inkling2SiblingVerify.enabled && Inkling2Kernels.fusedLayerActive
                        && Inkling2DecodeSwitches.paged8Active)
                    ? s.siblingFlag : nil
                let s0 = start - contiguous.basePositions[0]
                let s1 = start - contiguous.basePositions[1]
                let s2 = start - contiguous.basePositions[2]
                let kBufs = contiguous.keys
                let vBufs = contiguous.values
                let ep = target.dsparkEmbeddingParameters
                let fused = model.fusedSpecPreambleAndContextKV(
                    targets: targets, drafts: drafts, features: features,
                    start: start, slots: (s0, s1, s2), kBufs: kBufs, vBufs: vBufs, depth: k,
                    embedParams: ep,
                    siblingFlag: curSib, earlyContext: earlyContext)
                let anchor =
                    fused.blockInit?.residual
                    ?? target.dsparkNormedEmbedding(fused.seedToken).reshaped(1, c.hiddenSize)
                let contexts = [
                    (kBufs[0], vBufs[0], 0, s0 + 1), (kBufs[1], vBufs[1], 0, s1 + 1),
                    (kBufs[2], vBufs[2], 0, s2 + 1),
                ]
                let rows = model.blockHiddenContiguous(
                    anchor: anchor, position: start + 1, contexts: contexts, activeDepth: depth,
                    devicePositions: fused.position, contextMetas: fused.metas,
                    preInit: fused.blockInit, seeded: model.seedQKV(fused.seedToken, ep))
                let ids = finishDraft(
                    rows: rows, markovFeat: fused.markovFeat, seed: fused.seedToken)
                s.speculation = State.Speculation(
                    verifyDepth: k, blockDepth: depth, startWritten: start, ids: ids,
                    rowCount: nextRowCount, siblingFlag: nextSiblingFlag, sibAware: curSib != nil,
                    projectedKV: nil, nextContiguousKeys: kBufs, nextContiguousValues: vBufs)
                postVerifySpeculationCountForTesting += 1
                var roots: [MLXArray] = [ids]
                roots.append(contentsOf: fused.metas)
                if let nextRowCount { roots.append(nextRowCount) }
                if let nextSiblingFlag { roots.append(nextSiblingFlag) }
                return roots
            }
            let (accepted, seedToken, anchor) = fallbackPreamble()
            var nextKeys: [MLXArray] = []
            var nextValues: [MLXArray] = []
            var metas: [MLXArray] = []
            var contexts: [(keys: MLXArray, values: MLXArray, startSlot: Int, ctxLen: Int)] = []
            let accepted1 = accepted.reshaped([1])
            let winCap = MLXArray([Int32(c.slidingWindowSize)], [1])
            for layer in 0 ..< c.numHiddenLayers {
                let slot = start - contiguous.basePositions[layer]
                let projected = model.contextKV(layer: layer, features: features, start: start)
                var kBuf = contiguous.keys[layer]
                var vBuf = contiguous.values[layer]
                let ph = ContiguousState.donationPlaceholder
                contiguous.keys[layer] = ph
                contiguous.values[layer] = ph
                kBuf[0..., 0..., slot ..< (slot + n), 0...] = projected.keys
                vBuf[0..., 0..., slot ..< (slot + n), 0...] = projected.values
                contiguous.keys[layer] = kBuf
                contiguous.values[layer] = vBuf
                nextKeys.append(kBuf)
                nextValues.append(vBuf)
                let endSlot = MLXArray([Int32(slot + 1)], [1]) + accepted1
                let ctxLen = c.isLocal(layer: layer) ? minimum(endSlot, winCap) : endSlot
                metas.append(concatenated([endSlot - ctxLen, ctxLen], axis: 0))
                contexts.append((keys: kBuf, values: vBuf, startSlot: 0, ctxLen: slot + 1))
            }
            let position = MLXArray([Int32(start + 1)], [1]) + accepted1
            let rows = model.blockHiddenContiguous(
                anchor: anchor, position: start + 1, contexts: contexts, activeDepth: depth,
                devicePositions: position, contextMetas: metas)
            let last = take(targetHidden.squeezed(axis: 0), accepted, axis: 0).reshaped(
                1, c.featureWidth)
            let ids = finishDraft(
                rows: rows, markovFeat: model.markovFeatures(last), seed: seedToken)
            s.speculation = State.Speculation(
                verifyDepth: k, blockDepth: depth, startWritten: start, ids: ids,
                rowCount: nextRowCount,
                siblingFlag: nextSiblingFlag, sibAware: false,
                projectedKV: nil, nextContiguousKeys: nextKeys, nextContiguousValues: nextValues)
            postVerifySpeculationCountForTesting += 1
            var roots: [MLXArray] = [ids]
            roots.append(contentsOf: nextKeys)
            roots.append(contentsOf: nextValues)
            if let nextRowCount { roots.append(nextRowCount) }
            if let nextSiblingFlag { roots.append(nextSiblingFlag) }
            return roots
        }

        let (accepted, seedToken, anchor) = fallbackPreamble()
        guard let paged = s.paged else { return [] }
        let start = paged.written
        if (0 ..< c.numHiddenLayers).contains(where: { c.isLocal(layer: $0) }) {
            guard start + n <= c.slidingWindowSize else { return [] }
        }
        var projectedKV: [(keys: MLXArray, values: MLXArray)] = []
        projectedKV.reserveCapacity(c.numHiddenLayers)
        var contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)] = []
        contexts.reserveCapacity(c.numHiddenLayers)
        let slots = MLXArray(Array(Int32(0) ..< Int32(n)))
        let visibleNew = lessEqual(slots, accepted)
        let block = c.blockSize
        for layer in 0 ..< c.numHiddenLayers {
            let projected = model.contextKV(layer: layer, features: features, start: start)
            projectedKV.append(projected)
            let snapshot = paged.rows[layer].snapshot()
            let existing = snapshot.keys.dim(2)
            let columns = concatenated(
                [
                    MLXArray.ones([existing], type: Bool.self), visibleNew,
                    MLXArray.ones([block], type: Bool.self),
                ], axis: 0)
            contexts.append(
                (
                    keys: concatenated([snapshot.keys, projected.keys], axis: 2),
                    values: concatenated([snapshot.values, projected.values], axis: 2),
                    mask: columns.reshaped([1, 1, 1, existing + n + block])
                ))
        }
        let position = MLXArray([Int32(start + 1)], [1]) + accepted.reshaped([1])
        let rows = model.blockHidden(
            anchors: anchor, positions: [start + 1], contexts: contexts, activeDepth: depth,
            devicePositions: position)
        let last = take(targetHidden[0], accepted, axis: 0).reshaped(1, c.featureWidth)
        let ids = finishDraft(rows: rows, markovFeat: model.markovFeatures(last), seed: seedToken)
        s.speculation = State.Speculation(
            verifyDepth: k, blockDepth: depth, startWritten: start, ids: ids,
            rowCount: nextRowCount,
            siblingFlag: nextSiblingFlag, sibAware: false,
            projectedKV: projectedKV, nextContiguousKeys: nil, nextContiguousValues: nil)
        postVerifySpeculationCountForTesting += 1
        var roots: [MLXArray] = [ids]
        for kv in projectedKV { roots.append(contentsOf: [kv.keys, kv.values]) }
        if let nextRowCount { roots.append(nextRowCount) }
        if let nextSiblingFlag { roots.append(nextSiblingFlag) }
        return roots
    }

    /// The next round's draft behind a lookup verify, built exactly as the plain
    /// path after that round would build it: the round's rows through `contextKV`
    /// (as `flushContext` writes them), `initBlockNorm` of the seed embedding, and
    /// each layer's split-K taken from its real context length. Empty when that
    /// split-K depends on the not-yet-known acceptance.
    private func exactSpeculationAfterLookup(
        _ s: State, contiguous: ContiguousState, targets: MLXArray, drafts: MLXArray,
        features: MLXArray, targetHidden: MLXArray, k: Int, depth: Int,
        finishDraft: (MLXArray, MLXArray, MLXArray) -> MLXArray,
        rowCount: () -> MLXArray?, siblingFlag: () -> MLXArray?
    ) -> [MLXArray] {
        let c = configuration
        let start = contiguous.written
        func recordedLength(_ layer: Int, accepted: Int) -> Int {
            let written = start + accepted + 1
            let endSlot = written - contiguous.basePositions[layer]
            return min(endSlot, c.isLocal(layer: layer) ? c.slidingWindowSize : written)
        }
        let acc = cumprod(equal(drafts, targets[0..., 0 ..< k]).asType(.int32), axis: 1).sum()
            .asType(.int32)
        let seedToken = maximum(
            takeAlong(targets, acc.reshaped([1, 1]), axis: 1), MLXArray(Int32(0)))
        let anchor = target.dsparkNormedEmbedding(seedToken).reshaped(1, c.hiddenSize)
        var nextKeys: [MLXArray] = []
        var nextValues: [MLXArray] = []
        var metas: [MLXArray] = []
        var contexts: [(keys: MLXArray, values: MLXArray, startSlot: Int, ctxLen: Int)] = []
        let accepted1 = acc.reshaped([1])
        let winCap = MLXArray([Int32(c.slidingWindowSize)], [1])
        let n = k + 1
        for layer in 0 ..< c.numHiddenLayers {
            let slot = start - contiguous.basePositions[layer]
            let projected = model.contextKV(layer: layer, features: features, start: start)
            var kBuf = contiguous.keys[layer]
            var vBuf = contiguous.values[layer]
            let ph = ContiguousState.donationPlaceholder
            contiguous.keys[layer] = ph
            contiguous.values[layer] = ph
            kBuf[0..., 0..., slot ..< (slot + n), 0...] = projected.keys
            vBuf[0..., 0..., slot ..< (slot + n), 0...] = projected.values
            contiguous.keys[layer] = kBuf
            contiguous.values[layer] = vBuf
            nextKeys.append(kBuf)
            nextValues.append(vBuf)
            let endSlot = MLXArray([Int32(slot + 1)], [1]) + accepted1
            let ctxLen = c.isLocal(layer: layer) ? minimum(endSlot, winCap) : endSlot
            metas.append(concatenated([endSlot - ctxLen, ctxLen], axis: 0))
            contexts.append(
                (
                    keys: kBuf, values: vBuf, startSlot: 0,
                    ctxLen: recordedLength(layer, accepted: 0)
                ))
        }
        let position = MLXArray([Int32(start + 1)], [1]) + accepted1
        let rows = model.blockHiddenContiguous(
            anchor: anchor, position: start + 1, contexts: contexts, activeDepth: depth,
            devicePositions: position, contextMetas: metas)
        let last = take(targetHidden.squeezed(axis: 0), acc, axis: 0).reshaped(1, c.featureWidth)
        let ids = finishDraft(rows, model.markovFeatures(last), seedToken)
        var spec = State.Speculation(
            verifyDepth: k, blockDepth: depth, startWritten: start, ids: ids,
            rowCount: rowCount(), siblingFlag: siblingFlag(), sibAware: false,
            projectedKV: nil, nextContiguousKeys: nextKeys, nextContiguousValues: nextValues)
        spec.afterLookup = true
        s.speculation = spec
        postVerifySpeculationCountForTesting += 1
        var roots: [MLXArray] = [ids]
        roots.append(contentsOf: nextKeys)
        roots.append(contentsOf: nextValues)
        if let r = rowCount() { roots.append(r) }
        if let f = siblingFlag() { roots.append(f) }
        return roots
    }

    public func confirmSpeculation(
        acceptedDrafts: Int, carryTokenIsTarget: Bool, requestState: any CBv2MTPRequestState
    ) {
        guard let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released,
            var spec = s.speculation, spec.confirmedAccepted == nil,
            carryTokenIsTarget, (0 ... spec.verifyDepth).contains(acceptedDrafts)
        else {
            dropSpeculation(requestState: requestState)
            return
        }
        spec.confirmedAccepted = acceptedDrafts
        s.speculation = spec
    }

    public func dropSpeculation(requestState: any CBv2MTPRequestState) {
        guard let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released
        else { return }
        s.speculation = nil
        s.rowCount = nil
        s.siblingFlag = nil
    }

    public func hasConfirmedSpeculation(
        requestState: any CBv2MTPRequestState, depth: Int
    ) -> Bool {
        guard !benchmarkNullDrafts,
            let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released,
            let spec = s.speculation, let accepted = spec.confirmedAccepted,
            spec.blockDepth >= depth, !spec.afterLookup || spec.blockDepth == depth,
            s.stagedInputCount == 0,
            !s.seedWritten, s.restored == nil, s.pendingRows == accepted,
            let contiguous = s.contiguous, contiguous.written == spec.startWritten,
            spec.nextContiguousKeys != nil, spec.nextContiguousValues != nil
        else { return false }
        return true
    }
}

extension Inkling2DSparkDrafter: CBv2MTPVerificationRowLimitProvider {
    public func verificationRowLimit(for requestState: any CBv2MTPRequestState) -> MLXArray? {
        guard Inkling2RowSkip.enabled else { return nil }
        return state(requestState).rowCount
    }
}

extension Inkling2DSparkDrafter: CBv2MTPSiblingFlagProvider {
    public func verificationSiblingFlag(for requestState: any CBv2MTPRequestState) -> MLXArray? {
        guard
            Inkling2SiblingVerify.enabled && Inkling2Kernels.fusedLayerActive
                && Inkling2DecodeSwitches.paged8Active
        else { return nil }
        return state(requestState).siblingFlag
    }

    public func speculationSupportsSibling(requestState: any CBv2MTPRequestState) -> Bool {
        state(requestState).speculation?.sibAware == true
    }
}

extension Inkling2DSparkDrafter: CBv2MTPExternalDraftBypassing {
    public func stageExternalDraftRound(
        seedHidden: MLXArray, depth: Int, requestState: any CBv2MTPRequestState
    ) -> Bool {
        guard !benchmarkNullDrafts,
            let s = requestState as? State, s.owner == ObjectIdentifier(self), !s.released,
            s.stagedInputCount == 0, depth > 0,
            seedHidden.ndim == 3, seedHidden.dim(0) == 1, seedHidden.dim(1) == 1,
            seedHidden.dim(2) == configuration.featureWidth
        else { return false }
        // If post-verify speculation already projected pending + seed rows into contiguous K/V
        // on the GPU, adopt those buffers at zero extra GPU cost; otherwise defer projection
        // by appending `seedHidden` to `pending` (flushed in one batch on the next drafter miss).
        if let spec = s.speculation, let accepted = spec.confirmedAccepted, !spec.afterLookup,
            !s.seedWritten, s.restored == nil, s.pendingRows == accepted,
            let contiguous = s.contiguous, contiguous.written == spec.startWritten,
            let nextKeys = spec.nextContiguousKeys, let nextValues = spec.nextContiguousValues
        {
            contiguous.installSpeculated(
                keys: nextKeys, values: nextValues, advanceBy: accepted + 1)
            postVerifySpeculationAdoptedCountForTesting += 1
            s.speculation = nil
            s.rowCount = nil
            s.siblingFlag = nil
            s.promptOnly = false
            s.prefixMayInstall = false
            if !s.observedTokens.isEmpty { s.observedTokens.removeAll(keepingCapacity: true) }
            s.frontier = nil
            s.pending.removeAll(keepingCapacity: true)
            s.stagedInputCount = depth
            s.stagedSeedPending = false
            return true
        }
        s.speculation = nil
        s.rowCount = nil
        s.siblingFlag = nil
        if s.seedWritten {
            s.seedWritten = false
            s.stagedSeedPending = false
        } else {
            s.pending.append(seedHidden)
            s.stagedSeedPending = true
        }
        s.stagedInputCount = depth
        return true
    }
}
