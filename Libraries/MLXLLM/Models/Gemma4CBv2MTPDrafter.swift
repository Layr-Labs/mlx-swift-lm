// Copyright © 2026 Apple Inc.

// ContinuousBatchingV2 drafter adapter: `CBv2MTPDrafter` over the v1
// `Gemma4AssistantDraftModel`. The engine hands per-row frozen-KV captures
// (`CBv2MTPRowCapture`); this adapter owns padding, mask construction,
// target-embedding lookup, and the greedy argmax chain (a coupled round takes
// the engine's proposals instead) — the drafter module itself is reused
// unchanged.
//
// Round invariants (must match the v1 `runGemma4MTPGreedyRound` semantics):
//  - The query RoPE position is CONSTANT for every draft step of a round
//    (each row's anchor), carried as a `.batch` offset.
//  - Full attention is bidirectional over the whole retained snapshot.
//  - Sliding attention uses ABSOLUTE retained positions and the target's
//    strict `(anchor - window, anchor + window)` rule. A full rotating ring
//    retains the boundary key at `anchor-window`; it must be masked even for
//    B == 1.
//  - B > 1 right-pads each row's capture to the batch max length and combines
//    the absolute sliding-window rule with the padding mask.
//    v1's `makeMasks` is NOT reused here: it reads row 0 of a `.batch`
//    offset (a shared-frontier assumption that is wrong for CBv2 rows at
//    genuinely different positions) and it keys the sliding mask to
//    0-based storage indices rather than absolute positions.
//  - No host syncs: lengths/anchors are host ints from capture metadata;
//    padding, masks, and the argmax chain all stay lazy on device.

import Foundation
import MLX
import MLXLMCommon

struct Gemma4Wave4: Sendable {
    static let current = Gemma4Wave4(ProcessInfo.processInfo.environment)
    let idleWake: Bool
    let parallelArgMax: Bool
    let rectAttention: Bool

    init(_ environment: [String: String]) {
        let master = environment["DARKBLOOM_GEMMA4_MTP_RECT_VERIFY"]
        let wakeRaw = (master ?? environment["DARKBLOOM_GEMMA4_IDLE_WAKE"])?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if let wakeRaw, ["0", "false", "no", "off"].contains(wakeRaw) {
            idleWake = false
        } else if let wakeRaw, ["1", "true", "yes", "on"].contains(wakeRaw) {
            idleWake = true
        } else {
            idleWake = true
        }
        parallelArgMax = (master ?? environment["DARKBLOOM_GEMMA4_PARALLEL_ARGMAX"]) == "1"
        rectAttention = (master ?? environment["DARKBLOOM_GEMMA4_RECT_ATTENTION"]) == "1"
    }

    func rectangular(_ config: Gemma4TextConfiguration, gpu: String)
        -> Bool
    {
        rectAttention && gpu == "Apple M5 Ultra" && config.modelType == "gemma4_text"
            && gemma4SupportsProductionExpertTopology(config)
            && config.numAttentionHeads == 16 && config.numKeyValueHeads == 8
            && config.numGlobalKeyValueHeads == 2 && config.headDim == 256
            && config.globalHeadDim == 512
    }
}

/// CBv2 engine drafter for Gemma 4 MTP. Construct once per (drafter, target)
/// pair; `init` binds the drafter to the target so compatibility validation
/// errors surface at construction, not mid-round.
public final class Gemma4CBv2MTPDrafter: CBv2MTPCoupledStepDrafter, CBv2MTPAheadDrafter {

    /// Round-scoped state built by `prepare(rows:)`: the padded/stacked
    /// shared KV, the per-row padding masks, and the constant anchor
    /// positions for the round.
    private final class Prepared: CBv2MTPPreparedCapture {
        let sharedKV: Gemma4SharedKV
        let masks: Gemma4DrafterMasks
        let positionOffset: Gemma4.PositionOffset

        init(
            sharedKV: Gemma4SharedKV, masks: Gemma4DrafterMasks,
            positionOffset: Gemma4.PositionOffset
        ) {
            self.sharedKV = sharedKV
            self.masks = masks
            self.positionOffset = positionOffset
        }
    }

    private let drafter: Gemma4AssistantDraftModel
    private let target: any Gemma4MTPTarget
    private let rectangularVerify: Bool
    private let rowWidthOverride: Bool?

    /// Set by the owner before the engine is built: the parts that rounds of
    /// several requests need, on together. nil leaves each to its own switch.
    public var groupRounds: Gemma4GroupRounds?

    /// Binds `drafter` to `target` (idempotent on the same target) so
    /// drafter/target compatibility validation runs here.
    public init(drafter: Gemma4AssistantDraftModel, target: any Gemma4MTPTarget) throws {
        try drafter.bind(target: target)
        self.drafter = drafter
        self.target = target
        rectangularVerify = Gemma4Wave4.current.rectangular(
            target.mtpConfiguration, gpu: Qwen4ExpInexactOptIn.gpuName)
        self.rowWidthOverride = nil
        if verifiesLoneGrammarRowAsPlainSteps { checkPlainStepProducts() }
    }

    /// Tests inject the row-width choice instead of a process-wide override.
    init(
        drafter: Gemma4AssistantDraftModel, target: any Gemma4MTPTarget,
        commitsAcceptedPrefixPerRow: Bool?
    ) throws {
        try drafter.bind(target: target)
        self.drafter = drafter
        self.target = target
        self.rowWidthOverride = commitsAcceptedPrefixPerRow
        rectangularVerify = Gemma4Wave4.current.rectangular(
            target.mtpConfiguration, gpu: Qwen4ExpInexactOptIn.gpuName)
    }

    // MARK: - CBv2MTPDrafter

    public var mtpTargetIdentity: ObjectIdentifier? { ObjectIdentifier(target) }

    /// Drafts are greedy proposals, or a coupled round's keyed race
    /// (`CBv2MTPCoupledStepDrafter`). The engine accepts only their prefix
    /// matching independently keyed samples from the real target distribution,
    /// emits the target correction at the first mismatch and discards the
    /// rejected suffix. This needs no persistent assistant history or draft
    /// probability correction; unsupported sampler transforms remain gated.
    public var supportsTargetPrefixAcceptance: Bool { true }

    public var supportsEarlyDraftSubmission: Bool { true }

    /// Full-attention layers use `PagedMultiQueryAttention` (single KV scan
    /// across the verify columns); sliding-window layers fall through to
    /// `attendColumnsAsDecodeRows` (one segmented decode dispatch for all
    /// `B * L` columns instead of `L` serial dispatches).
    public var prefersBatchedRectangularAttention: Bool {
        rectangularVerify || Self.batchedAttention
    }

    private var columnsAsRowsOverride: Bool?
    private var loneRowOverride: Bool?
    private var draftsAheadOverride: Bool?
    private var wideWindowsOverride: Bool?
    private var loneRoundCostsOverride: [Double]?
    private var loneRoundCostFactorsOverride: [CBv2MTPRoundCostFactor]?
    private var exactJSONOverride: Bool?

    convenience init(
        drafter: Gemma4AssistantDraftModel, target: any Gemma4MTPTarget,
        batchesVerifyColumnsAsDecodeRows: Bool?, loneRow: Bool? = nil,
        draftsAhead: Bool? = nil, wideWindows: Bool? = nil, loneRoundCosts: [Double]? = nil,
        loneRoundCostFactors: [CBv2MTPRoundCostFactor]? = nil, exactJSON: Bool? = nil
    ) throws {
        try self.init(drafter: drafter, target: target)
        self.columnsAsRowsOverride = batchesVerifyColumnsAsDecodeRows
        self.loneRowOverride = loneRow
        self.draftsAheadOverride = draftsAhead
        self.wideWindowsOverride = wideWindows
        self.loneRoundCostsOverride = loneRoundCosts
        self.loneRoundCostFactorsOverride = loneRoundCostFactors
        self.exactJSONOverride = exactJSON
        if exactJSON == true { checkPlainStepProducts() }
    }

    public var batchesVerifyColumnsAsDecodeRows: Bool {
        if let forced = columnsAsRowsOverride ?? Gemma4MTPColumnsAsRows.overrideForTesting {
            return forced
        }
        // Explicit Wave 4 routing, including its rollback, owns the complete window.
        if Gemma4MTPColumnsAsRows.wave4Selected || rectangularVerify { return rectangularVerify }
        return groupRounds?.columnsAsRows ?? Gemma4MTPColumnsAsRows.enabled
    }

    public func batchesVerifyColumnsAsDecodeRows(rows: Int) -> Bool {
        if batchesVerifyColumnsAsDecodeRows { return true }
        return rows == 1 && columnsAsRowsOverride == nil && !rectangularVerify
            && !Gemma4MTPColumnsAsRows.wave4Selected
            && (loneRowOverride ?? Gemma4MTPColumnsAsRows.enabledForLoneRow)
    }

    /// Opt in with `DARKBLOOM_GEMMA4_MTP_BATCHED_ATTENTION=1/true/yes/on`:
    /// paged full-attention layers (head dim 512, GQA 8) verify a rectangular
    /// window with one multi-query pass (`PagedMTPBatchedColumns`) instead of one
    /// decode dispatch per column. This does not change sliding-window layers.
    static let batchedAttentionKey = "DARKBLOOM_GEMMA4_MTP_BATCHED_ATTENTION"
    static let batchedAttention: Bool = batchedAttentionOptIn(
        environment: ProcessInfo.processInfo.environment)
    static func batchedAttentionOptIn(environment: [String: String]) -> Bool {
        // The Wave 4 master selects its qualified route or rolls all routes back.
        guard environment["DARKBLOOM_GEMMA4_MTP_RECT_VERIFY"] == nil else { return false }
        guard
            let raw = environment[batchedAttentionKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    /// `DARKBLOOM_GEMMA4_MTP_ROW_WIDTHS`: a multi-row round commits each
    /// row's own accepted prefix instead of the common minimum width.
    public var commitsAcceptedPrefixPerRow: Bool {
        rowWidthOverride ?? groupRounds?.rowWidths ?? Gemma4MTPRowWidths.enabled
    }

    public func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
        precondition(!rows.isEmpty, "Gemma4CBv2MTPDrafter.prepare: rows must be non-empty")
        let positionOffset = Gemma4.PositionOffset.batch(
            MLXArray(rows.map { Int32($0.anchor) }))

        let slidingWindow = drafter.config.textConfig.slidingWindow
        if rows.count == 1 {
            let row = rows[0]
            let slidingMask = Self.slidingMask(
                rows: rows, tMax: row.slidingKeys.dim(2), window: slidingWindow,
                dtype: row.slidingKeys.dtype)
            return Prepared(
                sharedKV: Gemma4SharedKV(
                    fullAttention: (row.fullKeys, row.fullValues),
                    slidingAttention: (row.slidingKeys, row.slidingValues)),
                masks: Gemma4DrafterMasks(
                    full: .none,
                    sliding: slidingMask.map { .array($0) } ?? .none),
                positionOffset: positionOffset)
        }

        let (fullKV, fullMask) = Self.padAndMask(
            keys: rows.map(\.fullKeys), values: rows.map(\.fullValues))
        let (slidingKV, slidingMask) = Self.padAndMask(
            keys: rows.map(\.slidingKeys), values: rows.map(\.slidingValues))
        let absoluteSlidingMask = Self.slidingMask(
            rows: rows, tMax: slidingKV.0.dim(2), window: slidingWindow,
            dtype: slidingKV.0.dtype)
        return Prepared(
            sharedKV: Gemma4SharedKV(fullAttention: fullKV, slidingAttention: slidingKV),
            masks: Gemma4DrafterMasks(
                full: .array(fullMask),
                sliding: .array(absoluteSlidingMask ?? slidingMask)),
            positionOffset: positionOffset)
    }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let (logits, newHidden) = draftLogits(tokens: tokens, hidden: hidden, prepared: prepared)
        return (logits.argMax(axis: -1).asType(.int32), newHidden)
    }

    /// Sampled rows propose the selection's keyed race over the draft logits;
    /// the selection gives greedy rows the argmax, as `draftStep` does.
    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture, step: Int,
        selection: CBv2MTPBlockProposalSelection
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let (logits, newHidden) = draftLogits(tokens: tokens, hidden: hidden, prepared: prepared)
        let next = selection.propose(logits, step: step) ?? logits.argMax(axis: -1)
        return (next.asType(.int32), newHidden)
    }

    /// One drafter step: `[B, vocab]` draft logits and the next hidden.
    private func draftLogits(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (logits: MLXArray, hidden: MLXArray) {
        guard let prepared = prepared as? Prepared else {
            preconditionFailure(
                "Gemma4CBv2MTPDrafter.draftStep: prepared capture "
                    + "\(type(of: prepared)) was not built by prepare(rows:)")
        }
        // Mirror runGemma4MTPGreedyRound: seed = concat(target embedding of
        // the token, carried hidden) along the feature axis.
        let inputsEmbeds = concatenated(
            [target.embedTokensForDrafter(tokens), hidden], axis: -1)
        let (newHidden, logits) = drafter(
            inputsEmbeds: inputsEmbeds,
            sharedKV: prepared.sharedKV,
            positionOffset: prepared.positionOffset,
            masks: prepared.masks)
        return (logits.squeezed(axis: 1), newHidden)
    }

    // MARK: - Verify windows of 8 and more rows

    /// `DARKBLOOM_GEMMA4_MTP_WIDE_WINDOWS=1`, off otherwise. A window counts a
    /// row for every request and position. From 8 on MLX multiplies the target's
    /// large dense banks with another kernel, which rounds differently from the
    /// plain steps of the same requests. The target also sorts its rows by expert
    /// there: with 128 experts the same bits, but more launches. On, windows of 8
    /// to 11 rows stay with the programs of smaller ones. Read once per process.
    static let wideWindowsKey = "DARKBLOOM_GEMMA4_MTP_WIDE_WINDOWS"
    private static let wideWindowsInProcess =
        ProcessInfo.processInfo.environment[wideWindowsKey] == "1"

    /// 11 rows with 8 experts each stay unsorted.
    public var verifySortMinimumAssignments: Int? {
        (wideWindowsOverride ?? groupRounds?.wideWindows ?? Self.wideWindowsInProcess) ? 89 : nil
    }

    // MARK: - Round costs without a clock

    /// `DARKBLOOM_GEMMA4_MTP_ROUND_COSTS=1.60,1.83`, unset otherwise: what a round
    /// with one draft, two drafts and so on costs in plain steps, for a request
    /// that decodes alone. A verify window rounds differently from plain steps, so
    /// the places where Gemma drafts decide near ties, and with measured times
    /// they move with the load and with every faster release. Constants give the
    /// same request the same places. They say nothing about requests that decode
    /// together. Read once per process.
    static let roundCostsKey = "DARKBLOOM_GEMMA4_MTP_ROUND_COSTS"
    private static let roundCostsInProcess = roundCosts(
        ProcessInfo.processInfo.environment[roundCostsKey])

    /// One to seven numbers from 1 to 10, separated by commas; anything else is off.
    static func roundCosts(_ raw: String?) -> [Double]? { numbers(raw, in: 1 ... 10) }

    private static func numbers(_ raw: String?, in range: ClosedRange<Double>) -> [Double]? {
        guard let raw else { return nil }
        let parts = raw.split(separator: ",", omittingEmptySubsequences: false)
        let costs = parts.compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
        guard costs.count == parts.count, (1 ... 7).contains(costs.count),
            costs.allSatisfy(range.contains)
        else { return nil }
        return costs
    }

    public var loneRoundCosts: [Double]? { loneRoundCostsOverride ?? Self.roundCostsInProcess }

    // MARK: - Round costs on an earlier release's scale

    /// `DARKBLOOM_GEMMA4_MTP_ROUND_COST_FACTORS=1.05,1.04`, unset otherwise: what
    /// the measured cost of a round with one draft, two drafts and so on is
    /// multiplied by, for a request that decodes alone. A release whose rounds
    /// gain more than its plain steps drafts at other places, and there near ties
    /// fall the other way. With the factors a round costs as many plain steps as
    /// in the release they were taken from; the clock still decides. They hold
    /// for one chip and one state of the kernels. `1.05/1.06,1.04` gives a round with
    /// one draft 1.05 in a request at temperature 0 and 1.06 in one that draws its
    /// tokens; one number stands for both. Read once per process.
    static let roundCostFactorsKey = "DARKBLOOM_GEMMA4_MTP_ROUND_COST_FACTORS"
    private static let roundCostFactorsInProcess = roundCostFactors(
        ProcessInfo.processInfo.environment[roundCostFactorsKey])

    /// One to seven entries separated by commas, each one number from 0.5 to 2 or two
    /// separated by a slash; anything else is off.
    static func roundCostFactors(_ raw: String?) -> [CBv2MTPRoundCostFactor]? {
        guard let raw else { return nil }
        var factors: [CBv2MTPRoundCostFactor] = []
        for entry in raw.split(separator: ",", omittingEmptySubsequences: false) {
            guard
                let kinds = numbers(entry.replacingOccurrences(of: "/", with: ","), in: 0.5 ... 2),
                kinds.count <= 2
            else { return nil }
            factors.append(.init(greedy: kinds[0], drawn: kinds[kinds.count - 1]))
        }
        return factors.count <= 7 ? factors : nil
    }

    public var loneRoundCostFactors: [CBv2MTPRoundCostFactor]? {
        loneRoundCostFactorsOverride ?? Self.roundCostFactorsInProcess
    }

    // MARK: - JSON answers that write alone

    /// `DARKBLOOM_GEMMA4_MTP_EXACT_JSON=1`, off otherwise. A JSON answer that
    /// writes alone decodes in plain steps unless its rounds are switched on, and
    /// then its scores round as a verify window's. On, the target's dense banks
    /// give every position of such a window the bits of its plain step
    /// (`Gemma4PlainStepProjection`), and its drafted positions attend in one
    /// launch and its next drafts run behind it, whatever
    /// `batchesVerifyColumnsAsDecodeRows` and `draftsAhead` say. Read once per process.
    static let exactJSONKey = "DARKBLOOM_GEMMA4_MTP_EXACT_JSON"
    private static let exactJSONInProcess =
        ProcessInfo.processInfo.environment[exactJSONKey] == "1"

    public var verifiesLoneGrammarRowAsPlainSteps: Bool {
        exactJSONOverride ?? Self.exactJSONInProcess
    }

    private func checkPlainStepProducts() {
        guard let target = target as? Gemma4TextModel else { return }
        Gemma4PlainStepProjection.check(target.plainStepBanks)
    }

    // MARK: - Drafts behind the running round

    /// `DARKBLOOM_GEMMA4_MTP_DRAFTS_AHEAD=1` (`CBv2MTPDraftsAhead`), off
    /// otherwise. Read once per process.
    static let draftsAheadKey = "DARKBLOOM_GEMMA4_MTP_DRAFTS_AHEAD"
    private static let draftsAheadInProcess =
        ProcessInfo.processInfo.environment[draftsAheadKey] == "1"

    public var draftsAhead: Bool {
        draftsAheadOverride ?? groupRounds?.draftsAhead ?? Self.draftsAheadInProcess
    }

    /// The captures reach past the anchors, which only the GPU knows: masks hide
    /// what the round gives back. Rows that lose drafts see up to that many
    /// positions less at the far end of the window than `prepare(rows:)` gives.
    public func prepareAhead(
        rows: [CBv2MTPRowCapture], anchors: MLXArray
    ) -> CBv2MTPPreparedCapture {
        precondition(!rows.isEmpty, "Gemma4CBv2MTPDrafter.prepareAhead: rows must be non-empty")
        let window = Int32(drafter.config.textConfig.slidingWindow)
        let ends = anchors.reshaped([-1, 1, 1, 1])
        func shared(_ arrays: [MLXArray]) -> MLXArray {
            rows.count == 1
                ? arrays[0] : Self.padStack(arrays, to: arrays.map { $0.dim(2) }.max()!)
        }
        func mask(_ valid: MLXArray, _ dtype: DType) -> MLXFast.ScaledDotProductAttentionMaskMode {
            .array(
                MLX.where(
                    valid, MLXArray(0.0).asType(dtype), MLXArray(-Float.infinity).asType(dtype)))
        }
        func positions(_ keys: MLXArray) -> MLXArray {
            MLXArray(Int32(0) ..< Int32(keys.dim(2))).reshaped([1, 1, 1, -1])
        }
        let full = (shared(rows.map(\.fullKeys)), shared(rows.map(\.fullValues)))
        let sliding = (shared(rows.map(\.slidingKeys)), shared(rows.map(\.slidingValues)))
        let place =
            positions(sliding.0)
            + MLXArray(rows.map { Int32($0.slidingStart) }).reshaped([-1, 1, 1, 1])
        return Prepared(
            sharedKV: Gemma4SharedKV(fullAttention: full, slidingAttention: sliding),
            masks: Gemma4DrafterMasks(
                full: mask(positions(full.0) .< ends, full.0.dtype),
                sliding: mask(
                    MLX.logicalAnd(place .< ends, place .> ends - window), sliding.0.dtype)),
            positionOffset: .batch(anchors))
    }

    // MARK: - Padding + masks (B > 1)

    /// Right-pad per-row `[1, kvHeads, T_r, headDim]` captures to
    /// `[B, kvHeads, Tmax, headDim]` and build the additive padding mask
    /// `[B, 1, 1, Tmax]` — 0 for valid entries, `-inf` for the padded tail
    /// (`Gemma4DrafterMaskBuilder`'s convention). All lengths are host ints
    /// from array metadata; the tensors stay lazy.
    private static func padAndMask(
        keys: [MLXArray], values: [MLXArray]
    ) -> (kv: (MLXArray, MLXArray), mask: MLXArray) {
        let lengths = keys.map { $0.dim(2) }
        let tMax = lengths.max() ?? 0
        precondition(tMax > 0, "Gemma4CBv2MTPDrafter: empty KV capture")

        let padded = (padStack(keys, to: tMax), padStack(values, to: tMax))

        let positions = MLXArray(Int32(0) ..< Int32(tMax)).reshaped([1, 1, 1, tMax])
        let valid = positions .< MLXArray(lengths.map { Int32($0) }).reshaped([-1, 1, 1, 1])
        let dtype = keys[0].dtype
        let zero = MLXArray(0.0).asType(dtype)
        let negInf = MLXArray(-Float.infinity).asType(dtype)
        return (padded, MLX.where(valid, zero, negInf))
    }

    /// Additive `[B, 1, 1, Tmax]` mask for CBv2 sliding captures. Returns nil
    /// only when every retained position is strictly inside its row's window
    /// and no padding exists. Internal so the absolute boundary is pinned by
    /// weight-free tests without exposing it as product API.
    static func slidingMask(
        rows: [CBv2MTPRowCapture], tMax: Int, window: Int, dtype: DType
    ) -> MLXArray? {
        let lengths = rows.map { $0.slidingKeys.dim(2) }
        let needsMask = rows.enumerated().contains { index, row in
            lengths[index] < tMax || row.slidingStart <= row.anchor - window
        }
        guard needsMask else { return nil }

        let positions = MLXArray(Int32(0) ..< Int32(tMax)).reshaped([1, 1, 1, tMax])
        let lengthsArray = MLXArray(lengths.map(Int32.init)).reshaped([-1, 1, 1, 1])
        let starts = MLXArray(rows.map { Int32($0.slidingStart) }).reshaped([-1, 1, 1, 1])
        let lowerBounds = MLXArray(rows.map { Int32($0.anchor - window) })
            .reshaped([-1, 1, 1, 1])
        let insideLength = positions .< lengthsArray
        let insideWindow = (positions + starts) .> lowerBounds
        let valid = MLX.logicalAnd(insideLength, insideWindow)
        let zero = MLXArray(0.0).asType(dtype)
        let negInf = MLXArray(-Float.infinity).asType(dtype)
        return MLX.where(valid, zero, negInf)
    }

    private static func padStack(_ rows: [MLXArray], to tMax: Int) -> MLXArray {
        if rows.allSatisfy({ $0.dim(2) == tMax }) {
            return concatenated(rows, axis: 0)
        }
        let out = MLXArray.zeros(
            [rows.count, rows[0].dim(1), tMax, rows[0].dim(3)], dtype: rows[0].dtype)
        for (i, row) in rows.enumerated() {
            out[i ..< (i + 1), 0..., 0 ..< row.dim(2), 0...] = row
        }
        return out
    }
}

/// Constrained rows are drawn inside the verify step, from masks along the round's drafts,
/// where grammar-aware MTP takes them. `DARKBLOOM_GEMMA4_MTP_GRAMMAR_STEP_MASKS=0` samples
/// them at finalize instead, one host read per verified position. Read once per process.
extension Gemma4CBv2MTPDrafter: CBv2MTPStepGrammarSource {
    static let grammarStepMasksKey = "DARKBLOOM_GEMMA4_MTP_GRAMMAR_STEP_MASKS"
    static let grammarStepMasks: Bool = grammarStepMasks(
        environment: ProcessInfo.processInfo.environment)
    static func grammarStepMasks(environment: [String: String]) -> Bool {
        let raw = environment[grammarStepMasksKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    public var masksGrammarInStep: Bool { Self.grammarStepMasks }
}
