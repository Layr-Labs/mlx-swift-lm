// SamplerV2.swift
//
// Vectorized token selection for ContinuousBatchingV2 (workstream E).
// Consumes the transformed [B, vocab] logits produced by
// `LogitsPipelineV2.process` and returns one token per row [B].
//
//  - All-greedy fast path: a single `argMax` when every row is greedy
//    (temperature < 1e-5), matching the legacy vectorized greedy path
//    bit for bit.
//  - Mixed batches: Gumbel-max via the exponential-noise race
//    (`argmax(probs / e)`, e ~ Exp(1)) so there is no multinomial and no
//    host sync. Greedy and sampled picks are merged with a per-row
//    `where(greedy, argmax, sampled)`.
//  - Per-row keyed RNG: each row's noise is generated from its own key,
//    derived ONLY from (seed, random stream, per-request step index); the
//    stream is the requestID unless the request names one. A row's
//    random stream therefore never depends on its batchmates or on when it
//    joined the batch — the batch-composition-invariance requirement
//    (research report 12, item 5). Reproducibility is best-effort under
//    batching, per the contract: fixed (seed, stream) reproduces the
//    same stream across runs given the same per-row logits.
//
// Threading: `sample` builds graph nodes only (no eval, no `.item()`).
// `setRows` runs at batch-membership change; `commit` is O(B) host counter
// bookkeeping (no device work).

import Cmlx
import Foundation
import MLX
import MLXRandom

public final class SamplerV2 {

    /// Temperatures below this are treated as greedy (matches vLLM and
    /// `LogitsPipelineV2.greedyEpsilon`).
    public static let greedyEpsilon: Float = LogitsPipelineV2.greedyEpsilon

    /// Engine-level fallback used for rows that did not supply a seed.
    /// Fixed at init so nil-seed rows are still batch-invariant within a
    /// process; across runs they are intentionally non-deterministic.
    private let fallbackSeed: UInt64

    private struct RowState {
        var stream: UInt64
        var seed: UInt64
        var greedy: Bool
        /// Per-request decode step index (number of tokens sampled so far
        /// for this request). Keying noise to the per-request index — not
        /// the global engine step — is what keeps a row's stream
        /// independent of when it joined the batch.
        var step: UInt64
    }

    private var rows: [RowState] = []
    private var allGreedy = true
    /// Argmaxes through `CBv2ParallelArgMax` (the same indices), and no
    /// greedy mask or greedy argmax when no row is greedy
    /// (`CBv2ModelCapabilities.parallelArgMaxSampling`). Set once, before the
    /// first `setRows`.
    var parallelArgMax = false
    /// Routes of the top-p draws whose replays aren't counted yet.
    private var topPRoutes: [MLXArray] = []
    /// [B] bool, built once per membership change.
    private var greedyMask: MLXArray?

    public init(fallbackSeed: UInt64? = nil) {
        self.fallbackSeed = fallbackSeed ?? UInt64.random(in: .min ... .max)
    }

    // MARK: Membership change

    /// Rebuild per-row sampling state. Row order must match the logits row
    /// order passed to `sample`. Mid-flight rows resume their step index
    /// from `outputTokens.count`, so re-vectorization after a membership
    /// change does not perturb their random streams.
    public func setRows(_ rows: [CBv2SamplerRow]) {
        self.rows = rows.map { row in
            RowState(
                stream: row.params.randomStream(of: row.id),
                seed: row.params.seed ?? fallbackSeed,
                greedy: row.params.temperature < Self.greedyEpsilon,
                step: UInt64(row.outputTokens.count)
            )
        }
        allGreedy = self.rows.allSatisfy(\.greedy)
        // `which(all false, greedy, sampled)` is `sampled`: without greedy rows
        // the parallel path skips the mask and the greedy argmax.
        let noGreedy = parallelArgMax && !self.rows.contains(where: \.greedy)
        greedyMask = allGreedy || noGreedy ? nil : MLXArray(self.rows.map(\.greedy))
    }

    // MARK: Step path

    /// Select one token per row from transformed logits [B, vocab].
    /// Returns [B] int32. Pure graph construction — call `commit()` once
    /// per step afterwards to advance the per-row step indices.
    public func sample(from logits: MLXArray) -> MLXArray {
        precondition(
            logits.dim(0) == rows.count,
            "logits rows (\(logits.dim(0))) != configured rows (\(rows.count)) — call setRows")

        // Fast path: every row greedy ⇒ one argMax, bit-identical to the
        // legacy vectorized greedy decode.
        let greedyTokens = Self.argMaxTokens(logits, parallel: parallelArgMax)
        if allGreedy {
            return greedyTokens
        }

        // Mixed batch: exponential-race Gumbel-max. probs/e keeps masked
        // tokens (-inf logits → probability 0) unreachable, and argmax of
        // the ratio is an exact categorical draw.
        let vocab = logits.dim(-1)
        let probs = softmax(logits, axis: -1)
        let noise = exponentialNoise(vocab: vocab)
        let sampledTokens = Self.argMaxTokens(probs / noise, parallel: parallelArgMax)

        guard let greedyMask else { return sampledTokens }
        return which(greedyMask, greedyTokens, sampledTokens)
    }

    /// `sample(from:)` of `candidates.masked(logits)`, for rows whose stage (4)
    /// stopped before the top-k-first scatter (`LogitsPipelineV2.Output.topKFirst`,
    /// `logits` the values the candidates came from): `CBv2TopKFirstDraw`
    /// draws every sampled row and takes every greedy row's argmax from the
    /// candidates (the same tokens). Builds the masked row where the draw does
    /// not cover the rows.
    func sample(
        from logits: MLXArray, topKFirst candidates: LogitsPipelineV2.TopKFirstRows
    ) -> MLXArray {
        guard !allGreedy,
            let drawn = CBv2TopKFirstDraw.draw(
                x: logits, sortedIndices: candidates.sortedIndices, keep: candidates.keep,
                greedy: greedyMask, keys: keyWords())
        else { return sample(from: candidates.masked(logits)) }
        return drawn
    }

    /// `sample(from:)` after stage (4)'s full sort of `logits` with `topP [rows, 1]`
    /// alone, without the sort (`CBv2TopPDraw`, whose cases `logits` must be).
    func sample(from logits: MLXArray, topP: MLXArray) -> MLXArray {
        CBv2WayCounts.took(.topPDraw, rows.count)
        let drawn = CBv2TopPDraw.draw(
            x: logits, topP: topP, greedy: greedyMask, keys: keyWords())
        countTopPReplays()
        topPRoutes.append(drawn.route)
        return drawn.tokens
    }

    /// `sample(from:topP:)` for a verify window's rows, keyed as `verifyExponentialNoise` is.
    func verifySample(
        from logits: MLXArray, topP: MLXArray, greedy: MLXArray?,
        rows: [(seed: UInt64?, id: UInt64, step: UInt64, greedy: Bool)]
    ) -> MLXArray {
        CBv2WayCounts.took(.topPVerify, rows.count)
        let drawn = CBv2TopPDraw.draw(
            x: logits, topP: topP, greedy: greedy, keys: verifyKeyWords(rows: rows))
        countTopPReplays()
        topPRoutes.append(drawn.route)
        return drawn.tokens
    }

    /// Counts the rows that took the replay in the draws that are finished by
    /// now. Reads only those, so it never waits for the GPU; the last draws
    /// before a pause are counted with the next one.
    private func countTopPReplays() {
        topPRoutes.removeAll { route in
            var ready = false
            guard _mlx_array_is_available(&ready, route.ctx) == 0, ready else { return false }
            let replayed = route.asArray(Int32.self).filter { $0 < 0 }.count
            if replayed > 0 { CBv2WayCounts.took(.topPReplay, replayed) }
            return true
        }
        // A draw that was never run never becomes ready; don't hold its graph.
        if topPRoutes.count > 16 { topPRoutes.removeFirst(topPRoutes.count - 16) }
    }

    /// `[rows, 2]` uint32: each row's `MLXRandom.key` words at its current
    /// step (`exponentialNoise`'s keys; greedy rows' are unused).
    func keyWords() -> MLXArray {
        var words: [UInt32] = []
        words.reserveCapacity(2 * rows.count)
        for row in rows {
            let (a, b) = CBv2TopKFirstDraw.keyWords(
                Self.mix(seed: row.seed, id: row.stream, step: row.step))
            words.append(contentsOf: [a, b])
        }
        return MLXArray(words).reshaped([rows.count, 2])
    }

    /// `keyWords` for MTP verify rows, keyed as `verifyExponentialNoise` keys
    /// them.
    func verifyKeyWords(rows: [(seed: UInt64?, id: UInt64, step: UInt64, greedy: Bool)]) -> MLXArray
    {
        var words: [UInt32] = []
        words.reserveCapacity(2 * rows.count)
        for row in rows {
            let (a, b) = CBv2TopKFirstDraw.keyWords(
                Self.mix(seed: row.seed ?? fallbackSeed, id: row.id, step: row.step))
            words.append(contentsOf: [a, b])
        }
        return MLXArray(words).reshaped([rows.count, 2])
    }

    /// `argMax(x, axis: -1).asType(.int32)` for `x [rows, vocab]`; with
    /// `parallel`, through `CBv2ParallelArgMax` (MLX's comparator, so the same
    /// index) where it covers `x`.
    static func argMaxTokens(_ x: MLXArray, parallel: Bool) -> MLXArray {
        if parallel, x.ndim == 2, let picked = CBv2ParallelArgMax.pick(x) {
            return picked.tokens
        }
        return argMax(x, axis: -1).asType(.int32)
    }

    /// Advance every row's per-request step index. Call exactly once per
    /// sampled step, after `sample` (alongside `LogitsPipelineV2.commit`).
    public func commit() {
        for i in rows.indices {
            rows[i].step &+= 1
        }
    }

    /// Per-row greedy flags, row-aligned with `setRows`.
    var greedyRows: [Bool] { rows.map(\.greedy) }

    /// The Exp(1) noise `sample` would draw at the current step indices (`[B, vocab]`, greedy rows
    /// 1), or nil when every row is greedy. Pure: does not advance the steps.
    func pendingNoise(vocab: Int) -> MLXArray? {
        allGreedy ? nil : exponentialNoise(vocab: vocab)
    }

    /// Per-row step indices (RNG key inputs), row-aligned with `setRows`.
    var stepIndices: [UInt64] { rows.map(\.step) }

    /// Restore indices captured under the SAME `setRows` configuration, so
    /// a redrawn step uses exactly the keys of the draw it replaces.
    func restoreStepIndices(_ steps: [UInt64]) {
        precondition(steps.count == rows.count, "step snapshot does not match configured rows")
        for i in rows.indices { rows[i].step = steps[i] }
    }

    // MARK: - Per-row keyed noise

    /// Exp(1) noise [B, vocab]; row r is generated from key
    /// mix(seed_r, id_r, step_r) and stacked, so each row's draw is a pure
    /// function of that row's identity — never of batchmates. Greedy rows
    /// receive a constant placeholder (their sampled pick is discarded by
    /// the `where` merge).
    private func exponentialNoise(vocab: Int) -> MLXArray {
        var perRow = [MLXArray]()
        perRow.reserveCapacity(rows.count)
        for row in rows {
            if row.greedy {
                perRow.append(MLXArray.full([1, vocab], values: MLXArray(Float(1))))
                continue
            }
            let key = MLXRandom.key(Self.mix(seed: row.seed, id: row.stream, step: row.step))
            perRow.append(Self.exponentialNoise(vocab: vocab, key: key))
        }
        return concatenated(perRow, axis: 0)
    }

    /// MTP verify pre-sampling noise: one Exp(1) row per (request, window
    /// position), keyed EXACTLY like the step path —
    /// `mix(seed ?? fallbackSeed, id, step)` with the same noise transform,
    /// so a verify position's draw is bitwise the
    /// draw the ordinary path would have made at that per-request step.
    /// Greedy rows receive the same constant placeholder as `sample`.
    func verifyExponentialNoise(
        rows: [(seed: UInt64?, id: UInt64, step: UInt64, greedy: Bool)], vocab: Int
    ) -> MLXArray {
        var perRow = [MLXArray]()
        perRow.reserveCapacity(rows.count)
        for row in rows {
            if row.greedy {
                perRow.append(MLXArray.full([1, vocab], values: MLXArray(Float(1))))
                continue
            }
            let key = MLXRandom.key(
                Self.mix(seed: row.seed ?? fallbackSeed, id: row.id, step: row.step))
            perRow.append(Self.exponentialNoise(vocab: vocab, key: key))
        }
        return concatenated(perRow, axis: 0)
    }

    private static func exponentialNoise(vocab: Int, key: MLXArray) -> MLXArray {
        let u = MLXRandom.uniform(
            low: Float(0), high: Float(1), [1, vocab], type: Float.self, key: key)
        return exponentialNoise(fromUniform: u)
    }

    /// Exp(1) noise from uniform draws in [0, 1), elementwise.
    package static func exponentialNoise(fromUniform u: MLXArray) -> MLXArray {
        // Put zero at the midpoint of its 32-bit RNG bucket. log1p preserves
        // small positive draws that would round 1 - u to 1 in Float32. An
        // accurate log1p gives -log1p(-v) >= v >= 2^-33, so the outer floor
        // changes nothing there; it keeps the noise positive if a fast-math
        // log rounds a small draw's log1p to zero.
        let tiny = Float(0x1p-33)
        return maximum(-log1p(-maximum(u, tiny)), tiny)
    }

    /// SplitMix64-style mix of (seed, requestID, step) into one RNG key
    /// seed. Deterministic across processes (no `Hasher`), and a pure
    /// function of exactly the three inputs the contract allows.
    static func mix(seed: UInt64, id: UInt64, step: UInt64) -> UInt64 {
        func splitmix(_ value: UInt64) -> UInt64 {
            var z = value &+ 0x9E37_79B9_7F4A_7C15
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        return splitmix(splitmix(splitmix(seed) ^ id) ^ step)
    }
}
