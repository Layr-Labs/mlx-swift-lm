import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Target side of the DSpark MTP seam. Every hidden row the engine hands the
// drafter is that position's four captured features, concatenated in
// `target_layer_ids` order: [B, L, 4 * hidden]. Logits come from exactly the
// forward the target runs without the drafter, so drafting never changes them.

extension Inkling2Model: Inkling2DSparkTarget {
    public func dsparkNormedEmbedding(_ ids: MLXArray) -> MLXArray { model.embed(ids) }
    public var dsparkUnembedWeight: MLXArray { lmHead.weight }
    /// The drafter shares the head the certified sampler builds from `lm_head`.
    public func dsparkCertifiedHead() -> Inkling2CertifiedHead? { certifiedHeadIfSupported() }
    public var dsparkEmbeddingParameters: (weight: MLXArray, normWeight: MLXArray, eps: Float)? {
        (model.embedding.weight, model.embeddingNorm.weight, model.embeddingNorm.eps)
    }
}

extension Inkling2Model {
    private static let defaultDSparkVisits = [5, 23, 41, 48]
    private static let defaultDSparkVisitSet: Set<Int> = [5, 23, 41, 48]

    /// The drafter's target visits; the last one is the final-norm output.
    public var dsparkVisits: [Int] {
        if let ids = configuration.mtp?.targetLayerIds { return ids }
        let n = configuration.text.visitCount
        return n == 48 ? Self.defaultDSparkVisits : [5, 23, 41, n]
    }

    private var dsparkVisitSet: Set<Int> {
        let visits = dsparkVisits
        return visits == Self.defaultDSparkVisits ? Self.defaultDSparkVisitSet : Set(visits)
    }

    func dsparkFeatures(_ captured: Inkling2CapturedHidden) -> MLXArray {
        let rows = dsparkVisits.map { visit in
            guard let row = captured[visit] else {
                preconditionFailure("Inkling2 DSpark: visit \(visit) was not captured")
            }
            return row
        }
        if Self.featuresOneCopyEnabled, let one = Self.featuresOneCopy(rows) { return one }
        return concatenated(rows, axis: -1)
    }

    /// Set `DARKBLOOM_INKLING2_FEATURES_ONE_COPY=1` to fuse the four concatenation copies (default OFF).
    private static let featuresOneCopyFromEnvironment = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_FEATURES_ONE_COPY", default: false)
    @TaskLocal static var featuresOneCopyOverride: Bool? = nil
    static var featuresOneCopyEnabled: Bool {
        featuresOneCopyOverride ?? featuresOneCopyFromEnvironment
    }

    private static let featuresOneCopyKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_features_one_copy",
        inputNames: ["a0", "a1", "a2", "a3"],
        outputNames: ["out"],
        source: """
            const uint gid = thread_position_in_grid.x;
            constexpr uint groupsPerRow = H / VEC;
            uint R_rt = 1u;
            for (int d = 0; d < a0_ndim - 1; ++d) R_rt *= uint(a0_shape[d]);
            if (gid >= R_rt * groupsPerRow) return;
            const uint q = thread_position_in_grid.y, r = gid / groupsPerRow;
            const uint e = (gid % groupsPerRow) * uint(VEC);
            const device T* src = q == 0u ? a0 : q == 1u ? a1 : q == 2u ? a2 : a3;
            const int nd = q == 0u ? a0_ndim : q == 1u ? a1_ndim : q == 2u ? a2_ndim : a3_ndim;
            const auto sh = q == 0u ? a0_shape : q == 1u ? a1_shape : q == 2u ? a2_shape : a3_shape;
            const auto st = q == 0u ? a0_strides : q == 1u ? a1_strides : q == 2u ? a2_strides : a3_strides;
            int64_t off = int64_t(e) * st[nd - 1];
            uint rem = r;
            for (int d = nd - 2; d >= 0; d--) {
                const uint n = uint(sh[d]);
                off += int64_t(rem % n) * st[d];
                rem /= n;
            }
            device T* dst = out + (r * 4u + q) * uint(H) + e;
            if constexpr (VEC == 8) {
                if (st[nd - 1] == 1 && (reinterpret_cast<uint64_t>(src + off) & 15u) == 0u) {
                    *reinterpret_cast<device uint4*>(dst) = *reinterpret_cast<const device uint4*>(src + off);
                    return;
                }
            }
            #pragma unroll
            for (uint j = 0; j < uint(VEC); ++j) dst[j] = src[off + int64_t(j) * st[nd - 1]];
            """,
        ensureRowContiguous: false)

    /// Compile-only prewarm of the one-copy feature-pack Metal pipeline for a
    /// serving prompt-row bucket and per-visit hidden width.
    ///
    /// Note: `featuresOneCopyKernel` templates on `(T, H, VEC)` rather than
    /// `rows`, so any positive `rows` warms the same Metal PSO while larger
    /// buckets additionally exercise runtime buffer sizing.
    @discardableResult
    static func prewarmFeaturesOneCopy(rows: Int, width: Int) -> Bool {
        guard CBv2PrewarmAll.enabled, featuresOneCopyEnabled,
            CBv2PrewarmAll.fitsFeatureBudget(rows: rows, width: width)
        else { return false }
        let executed: Bool
        do {
            let z = MLXArray.zeros([rows, width], dtype: .bfloat16)
            if let out = featuresOneCopy([z, z, z, z]) {
                eval(out)
                executed = true
            } else {
                executed = false
            }
        }
        return executed
    }

    static func featuresOneCopy(_ rows: [MLXArray]) -> MLXArray? {
        guard rows.count == 4, let a = rows.first, a.ndim >= 1, a.ndim <= 4,
            rows.allSatisfy({ $0.shape == a.shape && $0.dtype == a.dtype })
        else { return nil }
        let h = a.dim(-1)
        let r = a.size / max(h, 1)
        guard h > 0, r > 0, r * 4 * h < Int(Int32.max) else { return nil }
        let vec = a.itemSize == 2 && h % 8 == 0 ? 8 : 1
        let total = r * (h / vec)
        let outShape = Array(a.shape.dropLast()) + [4 * h]
        return featuresOneCopyKernel(
            rows,
            template: [("T", a.dtype), ("H", h), ("VEC", vec)],
            grid: ((total + 255) / 256 * 256, 4, 1), threadGroup: (256, 1, 1),
            outputShapes: [outShape], outputDTypes: [a.dtype])[0]
    }
}

extension Inkling2Model: CBv2RecurrentMTPForwardable {
    /// Decode, seed and serial verify steps: the row-exact `cbv2Forward` path.
    public func cbv2ForwardWithHidden(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        let (logits, captured) = cbv2ForwardCapturing(
            tokens, caches: caches, recurrentState: recurrentState, positionIds: positionIds,
            captureVisits: dsparkVisitSet)
        return (logits, dsparkFeatures(captured))
    }
}

extension Inkling2Model: CBv2RecurrentCaptureMTPForwardable {
    /// One verify window staging every position's conv state.
    public func cbv2ForwardWithHiddenCaptured(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        let (logits, captured) = cbv2ForwardCapturing(
            tokens, caches: caches, recurrentState: recurrentState, positionIds: positionIds,
            captureVisits: dsparkVisitSet, capturesPositions: true)
        return (logits, dsparkFeatures(captured))
    }
}

extension Inkling2Model: CBv2RecurrentPrefillHiddenForwardable {
    /// Prompt chunks: the same trunk as `cbv2RecurrentPrefill`, keeping every
    /// row's features and projecting only the last row.
    public func cbv2ForwardWithHiddenForPrefill(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> (logits: MLXArray, lastHidden: MLXArray) {
        // The same prefill step as cbv2RecurrentPrefill, so drafting never changes the prompt's bits.
        let (hidden, captured) = Inkling2PrefillStep.$active.withValue(true) {
            cbv2Hidden(
                tokens, inputEmbedding: nil, cache: caches, recurrentState: recurrentState,
                positionIds: positionIds, capture: dsparkVisitSet)
        }
        Inkling2Diagnostics.stepHook?("prefill-built", tokens.dim(1))
        let last = hidden[0..., (hidden.dim(1) - 1)..., 0...]
        let features = dsparkFeatures(captured)
        switch requirement {
        case .evaluationOnly: return (last[0..., 0..., 0 ..< 1], features)
        case .lastPositionLogits: return (logits(last), features)
        }
    }
}

/// Media requests run this target's ordinary recurrent token and embedding
/// forwards for their whole lifetime (target-only: no drafts, verify, carry
/// or assistant state) while text requests keep drafting in the same batch.
/// Exact because Inkling 2 decode is row-exact (`Inkling2RowExact`: decode
/// steps and verify windows of at most 16 positions, so a row never depends
/// on the other rows of its forward) and its prompt chunks run the same
/// prefill step either way (`Inkling2PrefillStep`).
extension Inkling2Model: CBv2RecurrentMTPRequestScopedMediaFallback {}

extension Inkling2Model: CBv2MTPPolicyTopTwoProviding {
    public func cbv2MTPTopTwo(_ logits: MLXArray) -> (ids: MLXArray, values: MLXArray) {
        cbv2TopTwoRows(logits)
    }
}

extension Inkling2Model {
    // Rolling back plain decode leaves the drafter and verifier at their own limit.
    static let mtpCommandBufferOperationsKey = "DARKBLOOM_INKLING2_MTP_CB_OPS"
    static let mtpCommandBufferOperations = resolvedMTPOperations()

    static func resolvedMTPOperations(environment: [String: String] = Inkling2Env.current) -> Int? {
        commandBufferOperations(
            Inkling2Env.raw(mtpCommandBufferOperationsKey, environment: environment))
    }
}

extension Inkling2DSparkDrafter {
    /// `DARKBLOOM_INKLING2_MTP_MAX_DRAFT`: a positive draft cap for the loaded
    /// serving drafter. Unset or non-positive keeps the parent value (nil: the
    /// checkpoint's full block, clamped in the initializer). Read once per
    /// process.
    public static let mtpMaxDraftTokensKey = "DARKBLOOM_INKLING2_MTP_MAX_DRAFT"

    static func mtpMaxDraftTokens(_ raw: String?) -> Int? {
        FamilyInferenceTuning.positiveInteger(raw)
    }

    static func resolvedMTPMaxDraftTokens(
        environment: [String: String] = Inkling2Env.current
    ) -> Int? {
        mtpMaxDraftTokens(Inkling2Env.raw(mtpMaxDraftTokensKey, environment: environment))
    }

    static let configuredMTPMaxDraftTokens = resolvedMTPMaxDraftTokens()

    /// The checkpoint's drafter (`mtp.safetensors` beside `config.json`)
    /// bound to its loaded target. Verification is the target's row-exact
    /// window (decode steps and windows of at most 16 positions). It loads only
    /// when `markov_w1` has a row for every id the target samples and its
    /// vocabulary fits inside the target's output.
    public static func load(directory: URL, target: Inkling2Model) throws
        -> Inkling2DSparkDrafter
    {
        let model = try Inkling2DSparkModel.load(directory: directory)
        guard model.configuration.targetLayerIds == target.dsparkVisits,
            model.configuration.hiddenSize == target.configuration.text.hiddenSize
        else {
            throw Inkling2DSparkError.target("drafter and target layer visits or width differ")
        }
        // The first Markov step looks up a target sample; later steps look up drafts.
        guard
            model.assistantTokenTables.assistantFits(
                targetLogitsWidth: target.dsparkUnembedWeight.dim(0))
        else {
            throw Inkling2DSparkError.target("drafter and target token ranges differ")
        }
        let drafter = Inkling2DSparkDrafter(
            model: model, target: target,
            maximumDraftTokens: configuredMTPMaxDraftTokens,
            requiredVerificationMode: Inkling2DSparkDrafter.servingVerificationMode,
            commitsAcceptedPrefixPerRow: true)
        target.model.prepareFirstVisit()
        model.prepareSeedTable(
            target.dsparkEmbeddingParameters,
            normedEmbedding: { target.dsparkNormedEmbedding($0) })
        model.prepareShortlistTouch(head: drafter.head)
        if CBv2PrewarmAll.enabled {
            drafter.prewarm(promptRows: CBv2PrewarmAll.promptRows)
        }
        return drafter
    }
}

extension Inkling2DSparkModel {
    /// The Markov head's token table (`markov_w1`) and the width drafts are
    /// chosen from (`vocab_size`).
    public var assistantTokenTables: CBv2TokenTables {
        CBv2TokenTables(
            directRowCounts: [markovHead.tokenEmbedding.weight.dim(0)],
            logitsWidth: configuration.vocabularySize)
    }
}

extension Inkling2DSparkDrafter: CBv2MTPAssistantTokenTableProviding {
    public var cbv2AssistantTokenTables: CBv2TokenTables { model.assistantTokenTables }
}

extension Inkling2DSparkDrafter {
    /// The verification mode a loaded serving drafter requires
    /// (`Inkling2DSparkCBv2.load`): Inkling 2 verify windows are row-exact,
    /// so every window position computes a one-token decode step's logits.
    /// `CBv2MTPConfig.requiring(_:)` with it gives the configuration the
    /// round driver runs.
    public static let servingVerificationMode: CBv2MTPVerificationMode = .rectangularExact
}
