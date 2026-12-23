// LogitsPipelineV2.swift
//
// Ordered, vectorized logits-transform pipeline for the ContinuousBatchingV2
// engine (workstream E). Operates on [B, vocab] logits, one row per running
// request, in the vLLM sampler order (research report 08 §6):
//
//   (0) capture RAW logprobs (log_softmax) when any row requests them —
//       BEFORE any transform, so reported logprobs reflect the untampered
//       distribution; top-k gather is lazy (`CBv2Logprobs`).
//   (1) logit-bias scatter-add.
//   (2) penalties — repetition (multiply/divide on presence over the
//       prompt ∪ output window), frequency (α·count over output), presence
//       (β·mask over output). Counts are per-row [B, vocab] tensors
//       maintained INCREMENTALLY via scatter-add each step; they are never
//       re-binned from scratch in the step path.
//   (3) temperature divide (greedy rows use 1.0 — argmax-invariant).
//   (4) top-k / top-p / min-p via a single descending vocab sort + cumsum
//       threshold, per-row parameters broadcast as [B, 1] tensors. With
//       `DARKBLOOM_CBV2_TOPK_FIRST` on, a row whose top-k is at most
//       `topKFirstLimit` sorts only its top-k candidates (`applyTopKFirst`)
//       instead of the whole vocab.
//
// Batch-composition invariance: every transform is row-independent (per-row
// reductions along the vocab axis only), so a row's transformed logits
// depend only on that row's raw logits, parameters, and history — never on
// batchmates.
//
// Threading: `process`/`commit` are engine-step-thread ops that only build
// graph nodes (no eval, no `.item()`, no host syncs). `setRows` runs at
// batch-membership change (join/leave) and may loop over rows on the host —
// that is the ONLY place per-row Swift loops are allowed.

import Foundation
import MLX

// MARK: - Row description (membership-change input)

/// Everything the sampling stage needs to know about one batch row.
/// Handed to `LogitsPipelineV2.setRows` / `SamplerV2.setRows` whenever batch
/// membership changes (a request joins, leaves, or is preempted/resumed).
/// Row order MUST match the batch row order of the logits tensors.
public struct CBv2SamplerRow {
    public var id: CBv2RequestID
    public var params: CBv2SamplingParams
    /// Prompt tokens (used to seed the repetition-penalty window).
    public var promptTokens: [Int]
    /// Tokens generated so far (non-empty when a mid-flight request is
    /// re-vectorized after a membership change or preemption resume).
    public var outputTokens: [Int]
    /// Optional row-local inference constraint. The ordinary path is nil.
    public var tokenConstraint: (any CBv2TokenConstraint)?
    /// Request output ceiling, used by the constraint runtime to reserve
    /// enough tokens to close the grammar before the engine length stop.
    public var maxTokens: Int
    public var reasoningBudget: CBv2ReasoningBudget?

    public init(
        id: CBv2RequestID, params: CBv2SamplingParams,
        promptTokens: [Int], outputTokens: [Int] = [],
        tokenConstraint: (any CBv2TokenConstraint)? = nil,
        maxTokens: Int = .max,
        reasoningBudget: CBv2ReasoningBudget? = nil
    ) {
        self.id = id
        self.params = params
        self.promptTokens = promptTokens
        self.outputTokens = outputTokens
        self.tokenConstraint = tokenConstraint
        self.maxTokens = maxTokens
        self.reasoningBudget = reasoningBudget
    }
}

// MARK: - Pipeline

/// Vectorized [B, vocab] logits pipeline. One instance per engine; rebuild
/// per-row tensors with `setRows` at every batch-membership change, then per
/// step call `process` (pure) and, after sampling, `commit` (state update).
public final class LogitsPipelineV2 {

    /// Temperatures below this are treated as greedy (matches vLLM).
    public static let greedyEpsilon: Float = 1e-5

    public struct Output {
        /// Fully transformed logits [B, vocab] (float32), ready for
        /// greedy argmax or Gumbel-max sampling. Masked tokens are -inf.
        /// With `topKFirst`, the logits BEFORE stage (4): the sampler draws
        /// from the top-k-first candidates instead (`CBv2TopKFirstDraw`).
        public let sampling: MLXArray
        /// log_softmax of the RAW logits [B, vocab], present only when at
        /// least one row requested logprobs. Consumers gather top-k lazily
        /// via `CBv2Logprobs`.
        public let rawLogprobs: MLXArray?
        /// Stage (4)'s top-k-first candidates, when `topKFirstDraw` leaves
        /// the scatter and the draw to `SamplerV2.sample(from:topKFirst:)`.
        public let topKFirst: TopKFirstRows?
        /// The rows' top-p `[B, 1]`, when `topPDraw` leaves stage (4) and the
        /// draw to `SamplerV2.sample(from:topP:)`: `sampling` is then its input.
        let topPOnly: MLXArray?

        init(
            sampling: MLXArray, rawLogprobs: MLXArray?, topKFirst: TopKFirstRows? = nil,
            topPOnly: MLXArray? = nil
        ) {
            self.sampling = sampling
            self.rawLogprobs = rawLogprobs
            self.topKFirst = topKFirst
            self.topPOnly = topPOnly
        }
    }

    /// `applyTopKFirst`'s tensors before its scatter, for a batch where every
    /// sampled row takes the top-k-first path (`TopKFirstPlan.needsFullSort`
    /// false): each row's `width` candidates best first (`sortedIndices`,
    /// uint32), their logits, `filterSorted`'s kept mask, and the plan's greedy
    /// rows (`topKFirstRows`).
    public struct TopKFirstRows {
        let sortedIndices: MLXArray
        let sortedLogits: MLXArray
        let keep: MLXArray
        let greedyRows: MLXArray?

        /// `applyTopKTopPMinP`'s result for these rows (`x` the logits the
        /// candidates came from): the same ops, for a draw the kernel does not
        /// cover.
        func masked(_ x: MLXArray) -> MLXArray {
            let candidates = putAlong(
                LogitsPipelineV2.negativeInfinity(like: x), sortedIndices,
                values: which(keep, sortedLogits, MLXArray(-Float.infinity)), axis: -1)
            if let greedyRows {
                return which(greedyRows, x, candidates)
            }
            return candidates
        }
    }

    /// `DARKBLOOM_QWEN4_TOPK_FIRST_DRAW` via
    /// `CBv2ModelCapabilities.topKFirstDrawVocabulary`: when every sampled row
    /// takes the top-k-first path, stage (4) stops before its scatter and the
    /// sampler draws from the candidates (`CBv2TopKFirstDraw`). Set once,
    /// before `setRows`.
    var topKFirstDraw = false

    /// `DARKBLOOM_CBV2_TOPP_DRAW` via `CBv2ModelCapabilities.topPDrawVocabulary`:
    /// batches with top-p and neither top-k nor min-p draw without the full
    /// sort (`CBv2TopPDraw`). Set once, before `setRows`.
    var topPDraw = false

    public let vocabSize: Int

    /// True when every row is greedy (temperature < `greedyEpsilon`).
    /// `SamplerV2` uses this for the single-argmax fast path.
    public private(set) var allGreedy = true
    /// True when at least one row requested logprobs.
    public private(set) var wantsLogprobs = false
    /// Count of `process` calls that built logprob graph nodes (the raw
    /// log_softmax capture). Telemetry/test hook: batches where no row
    /// requests logprobs must keep this at zero — logprob capture is the
    /// ONLY extra tensor work the logprobs feature adds to the step path.
    public private(set) var logprobBuildCount = 0

    // Per-batch flags, fixed between membership changes so the graph shape
    // is stable step to step (numerically pinned path per composition).
    private var rowCount = 0
    private var anyBias = false
    private var anyRepetition = false
    private var anyFrequencyPresence = false
    private var anyTemperature = false
    private var anyTopKPMinP = false
    private var anyTopKOrMinP = false

    // Per-row parameter tensors, [B, 1] float32 unless noted. Built once in
    // `setRows`; never touched in the step path.
    private var temperature: MLXArray?  // greedy rows pinned to 1.0
    private var repetitionPenalty: MLXArray?
    private var frequencyPenalty: MLXArray?
    private var presencePenalty: MLXArray?
    private var topK: MLXArray?  // [B, 1] int32; disabled rows = vocabSize
    private var topP: MLXArray?  // [B, 1]; disabled rows = 2.0 sentinel
    private var minP: MLXArray?  // [B, 1]; disabled rows = 0.0
    /// Stage (4)'s top-k-first plan (`TopKFirstPlan`), nil when every row
    /// takes the full sort.
    private var topKFirst: TopKFirstPlan?
    private var biasMatrix: MLXArray?  // [B, vocab] float32

    // Penalty state (incrementally maintained; see `commit`).
    /// Counts of every generated token per row [B, vocab] float32
    /// (frequency/presence penalties — output only, unwindowed).
    private var outputCounts: MLXArray?
    /// Counts of tokens inside the repetition window per row [B, vocab].
    private var repWindowCounts: MLXArray?
    /// Ring buffer of the window's token ids [B, W] int32; -1 = empty slot.
    /// W = max over rows of repetitionContextSize. Rows with a smaller
    /// window only ever use their first `windowSize` slots.
    private var repWindow: MLXArray?
    /// Next ring slot to overwrite per row [B] int32.
    private var ringPos: MLXArray?
    /// Per-row window capacity [B] int32 (≥ 1).
    private var windowSizes: MLXArray?
    /// Cached arange(B) int32 for scatter-add row indices.
    private var rowIndices: MLXArray?

    public init(vocabSize: Int) {
        precondition(vocabSize > 0, "vocabSize must be positive")
        self.vocabSize = vocabSize
    }

    // MARK: Membership change (host loops allowed here, and only here)

    /// Rebuild all per-row tensors for a new batch composition. Row order
    /// must match the logits row order used in `process`/`commit`.
    public func setRows(_ rows: [CBv2SamplerRow]) {
        rowCount = rows.count
        guard !rows.isEmpty else {
            clearState()
            return
        }

        // Plain greedy rows use no parameter tensors or penalty state.
        // Keep hard constraints in process and request/RNG state in the sampler.
        if rows.allSatisfy({ row in
            let p = row.params
            return p.temperature < Self.greedyEpsilon && p.topLogprobs <= 0
                && p.logitBias.isEmpty
                && (p.repetitionPenalty == 1 || p.repetitionContextSize <= 0)
                && p.frequencyPenalty == 0 && p.presencePenalty == 0
        }) {
            clearState()
            return
        }

        let b = rows.count
        var temps = [Float](repeating: 1, count: b)
        var repPs = [Float](repeating: 1, count: b)
        var freqPs = [Float](repeating: 0, count: b)
        var presPs = [Float](repeating: 0, count: b)
        var topKs = [Int32](repeating: Int32(vocabSize), count: b)
        var topPs = [Float](repeating: 2, count: b)
        var minPs = [Float](repeating: 0, count: b)
        var windows = [Int32](repeating: 1, count: b)

        allGreedy = true
        wantsLogprobs = false
        anyBias = false
        anyRepetition = false
        anyFrequencyPresence = false
        anyTemperature = false
        anyTopKPMinP = false
        anyTopKOrMinP = false

        for (i, row) in rows.enumerated() {
            let p = row.params
            let greedy = p.temperature < Self.greedyEpsilon
            if !greedy {
                allGreedy = false
                temps[i] = p.temperature
                if p.temperature != 1 { anyTemperature = true }
                // Filtering transforms are argmax-invariant, so they only
                // matter for non-greedy rows.
                if p.topK > 0, p.topK < vocabSize {
                    topKs[i] = Int32(p.topK)
                    anyTopKPMinP = true
                    anyTopKOrMinP = true
                }
                if p.topP > 0, p.topP < 1 {
                    topPs[i] = p.topP
                    anyTopKPMinP = true
                } else if p.topP <= 0 {
                    // top_p == 0 keeps only the most probable token.
                    topPs[i] = 0
                    anyTopKPMinP = true
                }
                if p.minP > 0 {
                    minPs[i] = min(p.minP, 1)
                    anyTopKPMinP = true
                    anyTopKOrMinP = true
                }
            }
            if p.topLogprobs > 0 { wantsLogprobs = true }
            if !p.logitBias.isEmpty { anyBias = true }
            let windowedRepetition = p.repetitionPenalty != 1 && p.repetitionContextSize > 0
            if windowedRepetition {
                repPs[i] = p.repetitionPenalty
                anyRepetition = true
                windows[i] = Int32(max(1, p.repetitionContextSize))
            }
            if p.frequencyPenalty != 0 || p.presencePenalty != 0 {
                freqPs[i] = p.frequencyPenalty
                presPs[i] = p.presencePenalty
                anyFrequencyPresence = true
            }
        }

        temperature = anyTemperature ? MLXArray(temps).reshaped([b, 1]) : nil
        repetitionPenalty = anyRepetition ? MLXArray(repPs).reshaped([b, 1]) : nil
        frequencyPenalty = anyFrequencyPresence ? MLXArray(freqPs).reshaped([b, 1]) : nil
        presencePenalty = anyFrequencyPresence ? MLXArray(presPs).reshaped([b, 1]) : nil
        topK = anyTopKPMinP ? MLXArray(topKs).reshaped([b, 1]) : nil
        topP = anyTopKPMinP ? MLXArray(topPs).reshaped([b, 1]) : nil
        minP = anyTopKPMinP ? MLXArray(minPs).reshaped([b, 1]) : nil
        topKFirst =
            anyTopKPMinP
            ? TopKFirstPlan(
                topKs: topKs, sampled: rows.map { $0.params.temperature >= Self.greedyEpsilon },
                vocabSize: vocabSize) : nil
        if let forced = Self.topKFirstForTesting {
            topKFirst =
                anyTopKPMinP
                ? TopKFirstPlan(
                    topKs: topKs, sampled: rows.map { $0.params.temperature >= Self.greedyEpsilon },
                    vocabSize: vocabSize, enabled: forced) : nil
        }

        biasMatrix = anyBias ? Self.buildBiasMatrix(rows: rows, vocabSize: vocabSize) : nil

        rowIndices = MLXArray(Array(0 ..< Int32(b)))
        if anyFrequencyPresence {
            outputCounts = Self.buildCounts(
                tokenLists: rows.map(\.outputTokens), vocabSize: vocabSize)
        } else {
            outputCounts = nil
        }
        if anyRepetition {
            windowSizes = MLXArray(windows)
            let (window, positions) = Self.buildRepetitionWindow(
                rows: rows, windows: windows, vocabSize: vocabSize)
            repWindow = window
            ringPos = positions
            let windowTokens = rows.enumerated().map { i, row in
                Array((row.promptTokens + row.outputTokens).suffix(Int(windows[i])))
            }
            repWindowCounts = Self.buildCounts(
                tokenLists: windowTokens, vocabSize: vocabSize)
        } else {
            windowSizes = nil
            repWindow = nil
            ringPos = nil
            repWindowCounts = nil
        }
    }

    private func clearState() {
        allGreedy = true
        wantsLogprobs = false
        anyBias = false
        anyRepetition = false
        anyFrequencyPresence = false
        anyTemperature = false
        anyTopKPMinP = false
        temperature = nil
        repetitionPenalty = nil
        frequencyPenalty = nil
        presencePenalty = nil
        topK = nil
        topP = nil
        minP = nil
        topKFirst = nil
        biasMatrix = nil
        outputCounts = nil
        repWindowCounts = nil
        repWindow = nil
        ringPos = nil
        windowSizes = nil
        rowIndices = nil
    }

    /// True when `process` applies nothing to the configured rows beyond the temperature divide
    /// (and the caller's hard mask): no logprob capture, logit bias, penalty or top-k / top-p /
    /// min-p. `process` takes exactly that path when this holds, so certified token selection
    /// (`CBv2CertifiedTokenRequest`) and the pipeline share one definition: a stage added below the
    /// fast path must clear this, or it never runs.
    public var appliesOnlyTemperature: Bool {
        !wantsLogprobs && biasMatrix == nil && repetitionPenalty == nil
            && frequencyPenalty == nil && presencePenalty == nil && !anyTopKPMinP
    }

    /// The `[B, 1]` divisor of stage (3) (greedy rows pinned to 1), nil when no row divides.
    public var temperatureColumn: MLXArray? { temperature }

    // MARK: Step path — graph-build only, no host syncs, no per-row loops

    /// Apply the ordered transform pipeline to raw logits [B, vocab].
    /// Pure: does not mutate pipeline state.
    public func process(
        _ logits: MLXArray,
        rawLogprobsFrom rawLogits: MLXArray? = nil,
        hardMask: ((MLXArray) -> MLXArray)? = nil
    ) -> Output {
        precondition(
            logits.dim(0) == rowCount,
            "logits rows (\(logits.dim(0))) != configured rows (\(rowCount)) — call setRows")

        // Work in float32 for numerically stable softmax/cumsum (vLLM does
        // the same). f16→f32 is exact, so greedy argmax is unaffected.
        var x = logits.asType(.float32)

        // Temperature only: the stages below would all be identities.
        if appliesOnlyTemperature {
            if let temperature {
                x = x / temperature
            }
            if let hardMask {
                x = hardMask(x)
            }
            return Output(sampling: x, rawLogprobs: nil)
        }

        // (0) Raw logprobs BEFORE any transform. (The counter is a telemetry
        // side effect only; the transform pipeline itself stays pure.)
        let rawLogprobs: MLXArray?
        if wantsLogprobs {
            logprobBuildCount += 1
            let raw = (rawLogits ?? logits).asType(.float32)
            rawLogprobs = raw - logSumExp(raw, axis: -1, keepDims: true)
        } else {
            rawLogprobs = nil
        }

        // (1) Logit bias.
        if let biasMatrix {
            x = x + biasMatrix
        }

        // (2) Penalties.
        if let repetitionPenalty, let repWindowCounts {
            let present = repWindowCounts .> 0
            let penalized = which(x .> 0, x / repetitionPenalty, x * repetitionPenalty)
            x = which(present, penalized, x)
        }
        if let frequencyPenalty, let presencePenalty, let outputCounts {
            x = x - frequencyPenalty * outputCounts
            x = x - presencePenalty * (outputCounts .> 0).asType(.float32)
        }

        // (3) Temperature (greedy rows pinned to 1.0 in the tensor).
        if let temperature {
            x = x / temperature
        }

        // Arithmetic transforms above can turn a forbidden -infinity into a
        // finite/+infinity value for malformed-but-decodable parameters
        // (for example a negative repetition penalty or temperature). Restore
        // hard language constraints before probability filtering so top-k/p
        // never discard every legal token in favor of a resurrected one.
        if let hardMask {
            x = hardMask(x)
        }

        // (4) top-k / top-p / min-p via one descending sort + cumsum.
        if anyTopKPMinP, let topK, let topP, let minP {
            if topPDraw, !anyTopKOrMinP, CBv2TopPDraw.covers(x) {
                return Output(sampling: x, rawLogprobs: rawLogprobs, topPOnly: topP)
            }
            if topKFirstDraw, let plan = topKFirst, !plan.needsFullSort {
                return Output(
                    sampling: x, rawLogprobs: rawLogprobs,
                    topKFirst: Self.topKFirstRows(x, plan: plan, topK: topK, topP: topP, minP: minP)
                )
            }
            x = Self.applyTopKTopPMinP(x, topK: topK, topP: topP, minP: minP, topKFirst: topKFirst)
        }

        return Output(sampling: x, rawLogprobs: rawLogprobs)
    }

    /// Fold this step's sampled tokens [B] into the incremental penalty
    /// state (scatter-add; never re-binned). Call exactly once per sampled
    /// step, after `process`. Device-only: `sampledTokens` stays on device.
    public func commit(sampledTokens: MLXArray) {
        guard rowCount > 0, anyRepetition || anyFrequencyPresence else { return }
        precondition(
            sampledTokens.dim(0) == rowCount,
            "sampledTokens rows (\(sampledTokens.dim(0))) != configured rows (\(rowCount))")
        guard let rowIndices else { return }
        let tokens = sampledTokens.asType(.int32)

        if let counts = outputCounts {
            outputCounts = counts.at[rowIndices, tokens].add(Float(1))
        }

        if let window = repWindow, let positions = ringPos, let windowSizes,
            let counts = repWindowCounts
        {
            let slot = positions.expandedDimensions(axis: 1)  // [B, 1]
            // Read the token this write evicts BEFORE overwriting it.
            let evicted = takeAlong(window, slot, axis: 1).squeezed(axis: 1)  // [B]
            // An empty or out-of-vocabulary slot decrements nothing, at column 0.
            let valid = logicalAnd(evicted .>= 0, evicted .< Int32(vocabSize))  // [B]
            let evictedIndex = MLX.where(valid, evicted, MLXArray(Int32(0)))
            var updated = counts.at[rowIndices, evictedIndex].add(-valid.asType(.float32))
            updated = updated.at[rowIndices, tokens].add(Float(1))
            repWindowCounts = updated
            repWindow = putAlong(
                window, slot, values: tokens.expandedDimensions(axis: 1), axis: 1)
            ringPos = remainder(positions + 1, windowSizes)
        }
    }

    /// The incrementally maintained penalty state (immutable device arrays,
    /// so a snapshot is a set of references). Constrained chained decode
    /// restores the state from just before a speculative step's `commit` and
    /// redraws that step exactly.
    struct PenaltyState {
        fileprivate let outputCounts: MLXArray?
        fileprivate let repWindowCounts: MLXArray?
        fileprivate let repWindow: MLXArray?
        fileprivate let ringPos: MLXArray?
    }

    /// Test-only: the incremental output counts `[B, vocab]`, nil without
    /// presence/frequency rows.
    var outputCountsForTesting: MLXArray? { outputCounts }

    /// Test-only: the repetition-window counts `[B, vocab]`, nil without
    /// repetition rows.
    var repetitionWindowCountsForTesting: MLXArray? { repWindowCounts }

    var penaltyState: PenaltyState {
        PenaltyState(
            outputCounts: outputCounts, repWindowCounts: repWindowCounts,
            repWindow: repWindow, ringPos: ringPos)
    }

    /// Restore a snapshot taken under the SAME `setRows` configuration.
    func restore(_ state: PenaltyState) {
        outputCounts = state.outputCounts
        repWindowCounts = state.repWindowCounts
        repWindow = state.repWindow
        ringPos = state.ringPos
    }

    // MARK: - Vectorized top-k/top-p/min-p

    /// `DARKBLOOM_CBV2_TOPK_FIRST`: `1`, `true`, `yes` or `on` (trimmed, any
    /// case) sorts only the top-k candidates of a row whose top-k is at most
    /// `topKFirstLimit`; unset or any other value gives every row the full
    /// sort. Off unless set: a host turns it on where it was measured. Read
    /// once per process.
    public static let topKFirstEnabled = topKFirstSwitch(
        environment: ProcessInfo.processInfo.environment)

    /// Tests only: replaces `topKFirstEnabled` for plans `setRows` and MTP
    /// verification's top-k-first draw build inside the task.
    @TaskLocal static var topKFirstForTesting: Bool?

    /// The switch as the top-k-first draw reads it: `topKFirstEnabled` unless a
    /// test sets `topKFirstForTesting`.
    static var topKFirstActive: Bool { topKFirstForTesting ?? topKFirstEnabled }

    static func topKFirstSwitch(environment: [String: String]) -> Bool {
        guard let raw = environment["DARKBLOOM_CBV2_TOPK_FIRST"] else { return false }
        return ["1", "true", "yes", "on"].contains(
            raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }

    /// The largest top-k a row may have and still sort only its candidates.
    static let topKFirstLimit = 1_024

    /// How a batch's rows take stage (4), decided per row from that row's own
    /// parameters only, so a row's filter never depends on its batchmates. A
    /// sampled row whose top-k is at most `topKFirstLimit` sorts only its
    /// candidates; a greedy row keeps its logits as they are (the full sort
    /// keeps every token of it: its top-k, top-p and min-p are disabled); any
    /// other sampled row takes the full sort.
    struct TopKFirstPlan {
        /// The most candidates any row needs: the largest such top-k.
        let width: Int
        /// `[B, 1]` rows that sort only their candidates; nil when every row
        /// does.
        let fastRows: MLXArray?
        /// `[B, 1]` greedy rows, when no row needs the full sort and some
        /// row is greedy.
        let greedyRows: MLXArray?
        /// Whether some sampled row takes the full sort.
        let needsFullSort: Bool

        /// nil when no sampled row sorts only its candidates, or the switch
        /// is off.
        init?(topKs: [Int32], sampled: [Bool], vocabSize: Int, enabled: Bool = topKFirstEnabled) {
            guard enabled, topKs.count == sampled.count else { return nil }
            let fast = zip(topKs, sampled).map { topK, sampled in
                sampled && topK > 0 && Int(topK) <= LogitsPipelineV2.topKFirstLimit
                    && Int(topK) < vocabSize
            }
            guard let width = zip(topKs, fast).filter({ $0.1 }).map({ Int($0.0) }).max() else {
                return nil
            }
            self.width = width
            needsFullSort = zip(fast, sampled).contains { fast, sampled in sampled && !fast }
            fastRows = fast.allSatisfy { $0 } ? nil : MLXArray(fast).reshaped([fast.count, 1])
            greedyRows =
                !needsFullSort && sampled.contains(false)
                ? MLXArray(sampled.map { !$0 }).reshaped([sampled.count, 1]) : nil
        }
    }

    /// Stage (4). Rows in `topKFirst` sort only their top-k candidates
    /// (`applyTopKFirst`), greedy rows beside them are left as they are, and
    /// every other row takes the single full sort (`applyFullSort`).
    static func applyTopKTopPMinP(
        _ logits: MLXArray, topK: MLXArray, topP: MLXArray, minP: MLXArray,
        topKFirst: TopKFirstPlan? = nil
    ) -> MLXArray {
        guard let topKFirst else {
            return applyFullSort(logits, topK: topK, topP: topP, minP: minP)
        }
        let candidates = applyTopKFirst(
            logits, width: topKFirst.width, topK: topK, topP: topP, minP: minP)
        if topKFirst.needsFullSort, let fastRows = topKFirst.fastRows {
            return which(
                fastRows, candidates, applyFullSort(logits, topK: topK, topP: topP, minP: minP))
        }
        if let greedyRows = topKFirst.greedyRows {
            return which(greedyRows, logits, candidates)
        }
        return candidates
    }

    /// Single-sort implementation of stage (4). All three filters share one
    /// descending sort and one cumsum (vLLM's native path). The most
    /// probable token of each row is kept by construction, so a fully
    /// masked row cannot exist.
    static func applyFullSort(
        _ logits: MLXArray, topK: MLXArray, topP: MLXArray, minP: MLXArray
    ) -> MLXArray {
        let vocab = logits.dim(-1)
        // Descending sort.
        let sortedIndices = argSort(-logits, axis: -1)
        let sortedLogits = takeAlong(logits, sortedIndices, axis: -1)
        let probs = softmax(sortedLogits, axis: -1)
        let masked = filterSorted(
            sortedLogits, probs: probs, ranks: ranks(vocab), topK: topK, topP: topP, minP: minP)
        // Scatter back to original token order: the sort is a permutation,
        // so every position is written once.
        return putAlong(negativeInfinity(like: logits), sortedIndices, values: masked, axis: -1)
    }

    /// Stage (4) over each row's `width` most probable candidates, best first.
    /// Their probabilities are taken against the whole row
    /// (`logSumExp`), so top-p and min-p read the same mass the full sort
    /// reads; every token outside the candidates is dropped, as a row's top-k
    /// (at most `width`) drops it. Rounding of that mass can differ from the
    /// full sort's in the last bit, so a token whose cumulative mass sits
    /// exactly on top-p can fall on the other side.
    static func applyTopKFirst(
        _ logits: MLXArray, width: Int, topK: MLXArray, topP: MLXArray, minP: MLXArray
    ) -> MLXArray {
        let candidates = argPartition(-logits, kth: width - 1, axis: -1)[0..., ..<width]
        let candidateLogits = takeAlong(logits, candidates, axis: -1)
        let order = argSort(-candidateLogits, axis: -1)
        let sortedIndices = takeAlong(candidates, order, axis: -1)
        let sortedLogits = takeAlong(candidateLogits, order, axis: -1)
        let probs = exp(sortedLogits - logSumExp(logits, axis: -1, keepDims: true))
        let masked = filterSorted(
            sortedLogits, probs: probs, ranks: ranks(width), topK: topK, topP: topP, minP: minP)
        return putAlong(negativeInfinity(like: logits), sortedIndices, values: masked, axis: -1)
    }

    /// The three filters over descending `sortedLogits` and their `probs`.
    private static func filterSorted(
        _ sortedLogits: MLXArray, probs: MLXArray, ranks: MLXArray,
        topK: MLXArray, topP: MLXArray, minP: MLXArray
    ) -> MLXArray {
        let cumulative = cumsum(probs, axis: -1)
        // top-k: keep ranks < k (disabled rows carry k == vocab).
        var keep = ranks .< topK
        // top-p: keep tokens whose preceding cumulative mass is within p
        // (the first token crossing the threshold stays in). Disabled rows
        // carry the sentinel 2.0, which keeps everything.
        keep = keep .&& ((cumulative - probs) .<= topP)
        // min-p: drop tokens below minP × max prob (column 0 after the
        // descending sort). Disabled rows carry 0.
        let maxProb = probs[0..., ..<1]
        keep = keep .&& (probs .>= (minP * maxProb))
        return which(keep, sortedLogits, MLXArray(-Float.infinity))
    }

    private static func negativeInfinity(like logits: MLXArray) -> MLXArray {
        full(logits.shape, values: MLXArray(-Float.infinity), dtype: logits.dtype)
    }

    /// Stage (4)'s candidates for a batch `plan` sends wholly down the
    /// top-k-first path (`plan.needsFullSort` false), for the top-k-first draw:
    /// `applyTopKFirst`'s ops up to its kept mask, the same ops in the same
    /// order on the same inputs (so the same values), without its scatter.
    static func topKFirstRows(
        _ logits: MLXArray, plan: TopKFirstPlan, topK: MLXArray, topP: MLXArray, minP: MLXArray
    ) -> TopKFirstRows {
        precondition(!plan.needsFullSort, "the top-k-first draw takes no full-sort row")
        let width = plan.width
        let sortedIndices: MLXArray
        let sortedLogits: MLXArray
        if let best = CBv2TopKRows.select(logits, k: width) {
            CBv2WayCounts.took(.draw, logits.dim(0))
            (sortedIndices, sortedLogits) = best
        } else {
            let candidates = argPartition(-logits, kth: width - 1, axis: -1)[0..., ..<width]
            let candidateLogits = takeAlong(logits, candidates, axis: -1)
            let order = argSort(-candidateLogits, axis: -1)
            sortedIndices = takeAlong(candidates, order, axis: -1)
            sortedLogits = takeAlong(candidateLogits, order, axis: -1)
        }
        let probs = exp(sortedLogits - logSumExp(logits, axis: -1, keepDims: true))
        let keep = topKFirstKept(
            probs: probs, ranks: ranks(width), topK: topK, topP: topP, minP: minP)
        return TopKFirstRows(
            sortedIndices: sortedIndices, sortedLogits: sortedLogits, keep: keep,
            greedyRows: plan.greedyRows)
    }

    /// `filterSorted`'s kept mask (its ops, in its order) for `topKFirstRows`.
    private static func topKFirstKept(
        probs: MLXArray, ranks: MLXArray, topK: MLXArray, topP: MLXArray, minP: MLXArray
    ) -> MLXArray {
        let cumulative = cumsum(probs, axis: -1)
        var keep = ranks .< topK
        keep = keep .&& ((cumulative - probs) .<= topP)
        let maxProb = probs[0..., ..<1]
        keep = keep .&& (probs .>= (minP * maxProb))
        return keep
    }

    /// `[1, count]` int32 ranks `0 ..< count`, built once per count.
    static func ranks(_ count: Int) -> MLXArray { rankCache.ranks(count) }

    private static let rankCache = RankCache()

    private final class RankCache: @unchecked Sendable {
        private let lock = NSLock()
        private var arrays: [Int: MLXArray] = [:]

        func ranks(_ count: Int) -> MLXArray {
            lock.withLock {
                if let cached = arrays[count] { return cached }
                if arrays.count >= 64 { arrays.removeAll() }
                // Data-backed (no lazy node), so every engine thread may read it.
                let ranks = MLXArray(Array(0 ..< Int32(count)), [1, count])
                arrays[count] = ranks
                return ranks
            }
        }
    }

    // MARK: - Membership-change tensor builders

    /// The `[B, vocab]` float32 bias `process` adds at stage (1) for rows with
    /// these parameters, built exactly as `setRows` builds it. MTP verification
    /// adds it at every window position.
    static func biasMatrix(params: [CBv2SamplingParams], vocabSize: Int) -> MLXArray {
        buildBiasMatrix(
            rows: params.enumerated().map { index, p in
                CBv2SamplerRow(
                    id: CBv2RequestID(UInt64(index)), params: p, promptTokens: [],
                    outputTokens: [])
            },
            vocabSize: vocabSize)
    }

    private static func buildBiasMatrix(rows: [CBv2SamplerRow], vocabSize: Int) -> MLXArray {
        var rowIdx = [Int32]()
        var colIdx = [Int32]()
        var values = [Float]()
        for (i, row) in rows.enumerated() {
            for (token, bias) in row.params.logitBias where token >= 0 && token < vocabSize {
                rowIdx.append(Int32(i))
                colIdx.append(Int32(token))
                values.append(bias)
            }
        }
        let zeros = MLXArray.zeros([rows.count, vocabSize], type: Float.self)
        guard !rowIdx.isEmpty else { return zeros }
        return zeros.at[MLXArray(rowIdx), MLXArray(colIdx)].add(MLXArray(values))
    }

    /// Bin an arbitrary token list per row into [B, vocab] float32 counts.
    /// Membership-change only (one scatter-add over all rows' tokens).
    private static func buildCounts(tokenLists: [[Int]], vocabSize: Int) -> MLXArray {
        var rowIdx = [Int32]()
        var colIdx = [Int32]()
        for (i, tokens) in tokenLists.enumerated() {
            for token in tokens where token >= 0 && token < vocabSize {
                rowIdx.append(Int32(i))
                colIdx.append(Int32(token))
            }
        }
        let zeros = MLXArray.zeros([tokenLists.count, vocabSize], type: Float.self)
        guard !rowIdx.isEmpty else { return zeros }
        return zeros.at[MLXArray(rowIdx), MLXArray(colIdx)].add(Float(1))
    }

    /// Seed the repetition ring buffer with the most recent
    /// min(windowSize, |history|) tokens of prompt ∪ output. When the
    /// window is full the oldest token sits at the row's ring position, so
    /// the next write evicts it; when partially filled, writes land on -1
    /// (empty) slots first. An id outside `0..<vocabSize` keeps its slot as
    /// -1, so `commit` never indexes past the row with it.
    private static func buildRepetitionWindow(
        rows: [CBv2SamplerRow], windows: [Int32], vocabSize: Int
    ) -> (window: MLXArray, ringPos: MLXArray) {
        let b = rows.count
        let maxWindow = Int(windows.max() ?? 1)
        var flat = [Int32](repeating: -1, count: b * maxWindow)
        var positions = [Int32](repeating: 0, count: b)
        for (i, row) in rows.enumerated() {
            let w = Int(windows[i])
            let history = row.promptTokens + row.outputTokens
            let recent = history.suffix(w)
            for (j, token) in recent.enumerated() {
                flat[i * maxWindow + j] = (0 ..< vocabSize).contains(token) ? Int32(token) : -1
            }
            positions[i] = recent.count == w ? 0 : Int32(recent.count)
        }
        return (MLXArray(flat, [b, maxWindow]), MLXArray(positions))
    }
}

// MARK: - Lazy logprob gather

/// Lazy top-k gather over the raw logprobs captured by the pipeline.
/// `gather` builds graph nodes only (safe on the engine thread);
/// `assemble` materializes host values and MUST run off the engine step
/// thread (it synchronizes).
public enum CBv2Logprobs {

    public struct Gathered {
        /// Logprob of the sampled token per row [B].
        public let chosen: MLXArray
        /// Top-k logprob values per row [B, k], descending.
        public let topValues: MLXArray
        /// Token ids matching `topValues` [B, k].
        public let topIndices: MLXArray
    }

    /// Gather the sampled token's logprob and the top-k alternatives from
    /// `rawLogprobs` [B, vocab]. `k` should be the max `topLogprobs` across
    /// rows; per-row truncation happens in `assemble`.
    public static func gather(
        rawLogprobs: MLXArray, sampledTokens: MLXArray, k: Int
    ) -> Gathered {
        let tokens = sampledTokens.asType(.int32).expandedDimensions(axis: 1)
        let chosen = takeAlong(rawLogprobs, tokens, axis: -1).squeezed(axis: 1)
        let vocab = rawLogprobs.dim(-1)
        let kEff = max(0, min(k, vocab))
        guard kEff > 0 else {
            let empty = MLXArray.zeros([rawLogprobs.dim(0), 0], type: Float.self)
            return Gathered(chosen: chosen, topValues: empty, topIndices: empty.asType(.int32))
        }
        let sortedIndices = argSort(-rawLogprobs, axis: -1)[0..., ..<kEff]
        let sortedValues = takeAlong(rawLogprobs, sortedIndices, axis: -1)
        return Gathered(
            chosen: chosen, topValues: sortedValues, topIndices: sortedIndices.asType(.int32))
    }

    /// Turn a materialized `Gathered` plus host token ids into per-row
    /// `CBv2TokenLogprob`s. Rows whose `topLogprobs` is 0 get nil.
    /// Synchronizes on the arrays — only call at a sanctioned readback
    /// boundary: the engine calls this at step FINALIZATION, right where
    /// the sampled tokens are read back (the arrays rode the step's
    /// `asyncEval`, so no extra GPU work is forced), never mid graph-build.
    public static func assemble(
        _ gathered: Gathered, sampledTokens: [Int], topLogprobsPerRow: [Int]
    ) -> [CBv2TokenLogprob?] {
        // Three host readbacks per logprob segment, each counted (gated
        // like every CBv2 sync point; the arrays are already evaluated).
        let chosen = gathered.chosen.asArray(Float.self)
        CBv2CoreInstrumentation.recordHostSync()
        let k = gathered.topValues.dim(-1)
        let values = gathered.topValues.asArray(Float.self)
        CBv2CoreInstrumentation.recordHostSync()
        let indices = gathered.topIndices.asArray(Int32.self)
        CBv2CoreInstrumentation.recordHostSync()
        var out = [CBv2TokenLogprob?]()
        out.reserveCapacity(sampledTokens.count)
        for row in 0 ..< sampledTokens.count {
            let want = min(topLogprobsPerRow[row], k)
            guard want > 0 else {
                out.append(nil)
                continue
            }
            var top = [(token: Int, logprob: Float)]()
            top.reserveCapacity(want)
            for j in 0 ..< want {
                top.append((token: Int(indices[row * k + j]), logprob: values[row * k + j]))
            }
            out.append(
                CBv2TokenLogprob(
                    token: sampledTokens[row], logprob: chosen[row], topLogprobs: top))
        }
        return out
    }
}

// MARK: - Per-step logprob handoff (sampler → engine loop)

/// One `sample` call's LAZY logprob gather, handed from the sampler to the
/// engine loop (`CBv2StepSampler.takeStepLogprobs`). `gathered` holds
/// graph-only handles over the RAW (pre-transform) logprobs; the loop adds
/// `evalTargets` to the step's `asyncEval` set and materializes the values
/// at the finalize boundary — one step late, alongside the sampled tokens,
/// matching the engine's readback discipline.
public struct CBv2StepLogprobs {
    /// Row ids in the gather's row order (== the `sample` call's row order).
    public let rows: [CBv2RequestID]
    /// Each row's requested `topLogprobs` (0 ⇒ that row reports nothing).
    public let topLogprobsPerRow: [Int]
    public let gathered: CBv2Logprobs.Gathered

    public init(
        rows: [CBv2RequestID], topLogprobsPerRow: [Int], gathered: CBv2Logprobs.Gathered
    ) {
        self.rows = rows
        self.topLogprobsPerRow = topLogprobsPerRow
        self.gathered = gathered
    }

    /// Arrays the engine adds to the step's `asyncEval` so finalization's
    /// readback finds them already computed.
    public var evalTargets: [MLXArray] {
        [gathered.chosen, gathered.topValues, gathered.topIndices]
    }
}
