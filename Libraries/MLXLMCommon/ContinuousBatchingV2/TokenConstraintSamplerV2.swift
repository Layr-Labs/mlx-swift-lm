// Copyright © 2026 Eigen Labs.
//
// Row-local host state and dense logit masking for CBv2 token constraints.
// Ordinary batches never enter this file's mask construction path.
//
// Device masks: each row keeps a small LRU of uploaded `[1, vocab]` bool
// masks keyed by the constraint's opt-in `maskCacheKey`. A hit performs no
// O(vocab) host work and no upload; the hard mask is one `which` over the
// batch. Masked values are bitwise those of the historical
// takeAlong/putAlong construction (allowed logits unchanged, every other
// entry -infinity).
//
// Chained decode (opt-in, `CBv2TokenConstraint.allowsChainedDecode`): a
// speculative mask is built for step N+1 while step N's token is still on
// the GPU, from the state confirmed through N-1 and the budget N+1 will
// have. It is a pure function of that pair and latches nothing. Confirming
// step N's token either validates it (the confirmed state and budget equal
// the ones it used, so the unchained path would have built the same mask)
// or reports the row through `takeInvalidated()` for an exact redraw.

import MLX

struct CBv2ConstrainedColumnPreview {
    let mask: MLXArray?
    let failures: [String?]

    /// Apply this column's combined row mask as `CBv2TokenConstraintSampler.mask`
    /// does (untouched logits when no row draws masked).
    func apply(to logits: MLXArray) -> MLXArray {
        guard let mask else { return logits }
        let broadcastMask = logits.ndim == 3 ? mask.expandedDimensions(axis: 1) : mask
        return which(broadcastMask, logits, MLXArray(-Float.infinity).asType(logits.dtype))
    }
}

final class CBv2TokenConstraintSampler {
    /// The mask an in-flight chained successor was sampled under.
    private struct Speculation {
        let state: Int
        /// Confirmed tokens when the mask was built; the successor's sample is
        /// output index `consumed + 1`.
        let consumed: Int
        /// The impossible-state failure that mask produced, if any.
        let failure: String?
    }

    /// Bounded per-row LRU of uploaded masks.
    private struct MaskCache {
        static let capacity = 8
        private(set) var entries: [(key: Int, mask: MLXArray)] = []

        mutating func lookup(_ key: Int, vocab: Int) -> MLXArray? {
            guard let index = entries.firstIndex(where: { $0.key == key }) else { return nil }
            let entry = entries.remove(at: index)
            guard entry.mask.dim(-1) == vocab else { return nil }
            entries.append(entry)
            return entry.mask
        }

        mutating func insert(_ key: Int, _ mask: MLXArray) {
            entries.removeAll { $0.key == key }
            if entries.count == Self.capacity { entries.removeFirst() }
            entries.append((key, mask))
        }
    }

    private struct RowState {
        let constraint: any CBv2TokenConstraint
        var state: Int
        var consumed: Int
        var failure: String?
        var speculation: Speculation?
        /// A validated speculative mask failed. The failure belongs to the
        /// successor's sample, so it is latched when that sample is
        /// confirmed, exactly where the unchained path would observe it.
        var successorFailure: String?
        var masks = MaskCache()
    }

    private var rows: [CBv2RequestID: RowState] = [:]
    private var invalidated: [CBv2RequestID] = []
    private var openRow: MLXArray?

    /// Test hooks: mask builds that ran `allowedTokenIDs` + upload, and
    /// cached-mask reuses; in debug builds, per row (kept after the request
    /// finishes), mask builds and draws left unmasked
    /// (`CBv2TokenConstraint.leavesUnmasked`).
    private(set) var maskBuildCount = 0
    private(set) var maskCacheHitCount = 0
    private(set) var maskBuildsByRow: [CBv2RequestID: Int] = [:]
    private(set) var unmaskedFreeSpanDrawsByRow: [CBv2RequestID: Int] = [:]

    var hasRows: Bool { !rows.isEmpty }

    func hasRows(in ids: [CBv2RequestID]) -> Bool {
        ids.contains { rows[$0] != nil }
    }

    /// Whether a row's next draw is masked: always, unless the row has not
    /// failed and its constraint leaves the confirmed state unmasked
    /// (`CBv2TokenConstraint.leavesUnmasked`).
    private static func masks(_ row: RowState) -> Bool {
        row.failure != nil || !row.constraint.leavesUnmasked(state: row.state)
    }

    /// Whether any of `ids` draws under a mask.
    func requiresMask(in ids: [CBv2RequestID]) -> Bool {
        ids.contains { rows[$0].map(Self.masks) ?? false }
    }

    func configure(_ descriptions: [CBv2SamplerRow]) {
        for row in descriptions {
            guard let constraint = row.tokenConstraint else {
                rows.removeValue(forKey: row.id)
                continue
            }
            let existing = rows[row.id]
            let sameConstraint =
                existing.map {
                    ObjectIdentifier($0.constraint) == ObjectIdentifier(constraint)
                } ?? false
            if let existing, sameConstraint, existing.consumed == row.outputTokens.count {
                continue
            }

            var rebuilt = RowState(
                constraint: constraint,
                state: constraint.initialState,
                consumed: 0,
                failure: nil)
            // Masks are a function of (constraint instance, key) only.
            if let existing, sameConstraint { rebuilt.masks = existing.masks }
            for token in row.outputTokens {
                guard
                    let next = constraint.nextState(
                        state: rebuilt.state, tokenID: token)
                else {
                    rebuilt.failure = CBv2TokenConstraintFailure.impossibleState
                    break
                }
                rebuilt.state = next
                rebuilt.consumed += 1
            }
            rows[row.id] = rebuilt
        }
    }

    /// A speculative sample starts a new chain epoch: invalidations reported
    /// for any earlier successor are stale.
    func beginSpeculation() {
        invalidated.removeAll(keepingCapacity: true)
    }

    /// Apply a per-row mask to `[B, vocab]` or `[B, width, vocab]` logits.
    /// The unconstrained path returns the original array without a mask.
    ///
    /// `speculative`: every row has exactly one launched-but-unconfirmed
    /// sample (chained decode). Masks use the confirmed state with the
    /// successor's budget and latch nothing; see the file header.
    func mask(
        _ logits: MLXArray, requestIDs: [CBv2RequestID], speculative: Bool = false
    ) -> MLXArray {
        guard hasRows(in: requestIDs) else { return logits }

        let vocab = logits.dim(-1)
        var rowMasks: [MLXArray] = []
        rowMasks.reserveCapacity(requestIDs.count)
        var anyMasked = false
        for id in requestIDs {
            guard var row = rows[id] else {
                rowMasks.append(open(vocab: vocab))
                continue
            }
            if !Self.masks(row) {
                // A state left unmasked: sampled as an unconstrained row. A
                // chained successor still records the state it assumed, so a
                // confirmed token that leaves it invalidates the successor.
                rowMasks.append(open(vocab: vocab))
                #if DEBUG
                unmaskedFreeSpanDrawsByRow[id, default: 0] += 1
                #endif
                if speculative {
                    row.speculation = Speculation(
                        state: row.state, consumed: row.consumed, failure: nil)
                } else {
                    row.speculation = nil
                    row.successorFailure = nil
                }
                rows[id] = row
                continue
            }
            anyMasked = true
            let consumed = row.consumed + (speculative ? 1 : 0)
            let remaining = max(0, row.constraint.maxTokens - consumed)
            let (rowMask, failure) = hardMask(
                &row, id: id, state: row.state, remaining: remaining, vocab: vocab)
            rowMasks.append(rowMask)
            if speculative {
                row.speculation = Speculation(
                    state: row.state, consumed: row.consumed, failure: failure)
            } else {
                row.speculation = nil
                row.successorFailure = nil
                if let failure { row.failure = failure }
            }
            rows[id] = row
        }
        // Every row unmasked: the logits pass through untouched, as for a
        // batch without constraints.
        guard anyMasked else { return logits }
        let mask = rowMasks.count == 1 ? rowMasks[0] : concatenated(rowMasks, axis: 0)
        let broadcastMask = logits.ndim == 3 ? mask.expandedDimensions(axis: 1) : mask
        return which(broadcastMask, logits, MLXArray(-Float.infinity).asType(logits.dtype))
    }

    /// The mask of `row` in `state` with `remaining` output tokens left, and
    /// the failure it raises (the fallback token alone is allowed then).
    /// Latches nothing.
    private func hardMask(
        _ row: inout RowState, id: CBv2RequestID, state: Int, remaining: Int, vocab: Int
    ) -> (mask: MLXArray, failure: String?) {
        let key =
            row.failure == nil
            ? row.constraint.maskCacheKey(state: state, remainingTokens: remaining) : nil
        if let key, let cached = row.masks.lookup(key, vocab: vocab) {
            maskCacheHitCount += 1
            return (cached, nil)
        }
        var allowed =
            row.failure == nil
            ? row.constraint.allowedTokenIDs(state: state, remainingTokens: remaining) : []
        var failure: String?
        if allowed.isEmpty || allowed.contains(where: { $0 < 0 || $0 >= vocab }) {
            failure = CBv2TokenConstraintFailure.impossibleState
            allowed = [row.constraint.fallbackTokenID]
        }
        let mask = Self.deviceMask(allowed: allowed, vocab: vocab)
        maskBuildCount += 1
        #if DEBUG
        maskBuildsByRow[id, default: 0] += 1
        #endif
        if let key, failure == nil { row.masks.insert(key, mask) }
        return (mask, failure)
    }

    /// `[1, vocab]` bool, true exactly at `allowed`. An out-of-range id
    /// (only possible for a malformed fallback) yields an all-false row,
    /// i.e. every logit -infinity, as before.
    private static func deviceMask(allowed: [Int], vocab: Int) -> MLXArray {
        var flags = [Bool](repeating: false, count: vocab)
        if allowed.allSatisfy({ $0 >= 0 && $0 < vocab }) {
            for token in allowed { flags[token] = true }
        }
        return MLXArray(flags).reshaped([1, vocab])
    }

    private func open(vocab: Int) -> MLXArray {
        if let openRow, openRow.dim(-1) == vocab { return openRow }
        let row = MLXArray.ones([1, vocab], type: Bool.self)
        openRow = row
        return row
    }

    /// Build the per-column hard masks for a batched grammar-aware MTP
    /// verification walk. Every transition uses the constraint's pure
    /// `previewNextState` along the draft token at that column; `nextState` is
    /// never called here, so discarded drafts intern nothing. nil when the
    /// configured rows are missing, failed, or their constraints did not opt
    /// in, or when a draft token admitted by a row's mask has no preview
    /// transition while a later column still needs the state: that fails
    /// closed to the serial walk instead of leaving later columns unmasked.
    func previewGrammarColumns(
        descriptions: [CBv2SamplerRow], drafts: [Int], depth: Int, columns: Int, vocab: Int
    ) -> [CBv2ConstrainedColumnPreview]? {
        precondition(drafts.count == descriptions.count * depth)
        guard !descriptions.isEmpty else { return nil }
        var walks: [(masks: [MLXArray?], failures: [String?])] = []
        walks.reserveCapacity(descriptions.count)
        for (index, description) in descriptions.enumerated() {
            guard rows[description.id]?.consumed == description.outputTokens.count,
                let walk = previewWalk(
                    id: description.id, drafts: drafts[(index * depth) ..< ((index + 1) * depth)],
                    columns: columns, vocab: vocab)
            else { return nil }
            walks.append(walk)
        }
        return (0 ..< columns).map { column in
            let masks = walks.map { $0.masks[column] }
            let combined: MLXArray? =
                masks.contains { $0 != nil }
                ? concatenated(masks.map { $0 ?? open(vocab: vocab) }, axis: 0) : nil
            return CBv2ConstrainedColumnPreview(
                mask: combined, failures: walks.map { $0.failures[column] })
        }
    }

    /// One row's hard masks for `columns` verified positions along `drafts`,
    /// each with the budget it has there; nil where the position stays open:
    /// its state is left unmasked, or a refused draft or a failed mask ends the
    /// walk before it. `failures` holds what each mask raises. Latches nothing.
    private func previewWalk(
        id: CBv2RequestID, drafts: ArraySlice<Int>, columns: Int, vocab: Int
    ) -> (masks: [MLXArray?], failures: [String?])? {
        guard var row = rows[id], row.failure == nil, row.constraint.allowsSpeculativeGrammarPreview
        else { return nil }
        defer { rows[id] = row }
        var masks = [MLXArray?](repeating: nil, count: columns)
        var failures = [String?](repeating: nil, count: columns)
        var state = row.state
        for column in 0 ..< columns {
            let remaining = max(0, row.constraint.maxTokens - row.consumed - column)
            if !row.constraint.leavesUnmasked(state: state) {
                let built = hardMask(
                    &row, id: id, state: state, remaining: remaining, vocab: vocab)
                masks[column] = built.mask
                failures[column] = built.failure
                if built.failure != nil { break }
            }
            guard column + 1 < columns else { break }
            let draft = drafts[drafts.startIndex + column]
            guard let next = row.constraint.previewNextState(state: state, tokenID: draft) else {
                // An admitted draft without a transition would leave the next
                // position open although the walk reaches it.
                let admitted = Self.admits(
                    draft, constraint: row.constraint, state: state, remaining: remaining,
                    vocab: vocab)
                if admitted { return nil }
                break
            }
            state = next
        }
        return (masks, failures)
    }

    /// `mask` for every position of a verify window `[B, W, vocab]`: a row in
    /// `spans` keeps its confirmed state's mask at every position, as `mask`
    /// gives it there; every other constrained row takes at position `j` the
    /// mask of the state that its first `j` drafts lead to (`previewNextState`)
    /// with the budget it has there. `failures` holds what each of these masks
    /// raises. A position behind a refused draft stays open: the walk that
    /// accepts drafts ends before it. nil where a row cannot be previewed.
    func maskWindow(
        _ logits: MLXArray, requestIDs: [CBv2RequestID], spans: Set<CBv2RequestID>,
        drafts: [[Int]]
    ) -> (logits: MLXArray, failures: [CBv2RequestID: [String?]])? {
        precondition(logits.ndim == 3 && logits.dim(0) == requestIDs.count)
        let width = logits.dim(1)
        let vocab = logits.dim(2)
        var masks: [MLXArray] = []
        masks.reserveCapacity(requestIDs.count * width)
        var failures: [CBv2RequestID: [String?]] = [:]
        var anyMasked = false
        for (index, id) in requestIDs.enumerated() {
            guard var row = rows[id] else {
                masks.append(contentsOf: repeatElement(open(vocab: vocab), count: width))
                continue
            }
            if spans.contains(id) {
                var mask = open(vocab: vocab)
                if Self.masks(row) {
                    let remaining = max(0, row.constraint.maxTokens - row.consumed)
                    let built = hardMask(
                        &row, id: id, state: row.state, remaining: remaining, vocab: vocab)
                    if let failure = built.failure { row.failure = failure }
                    mask = built.mask
                    anyMasked = true
                }
                row.speculation = nil
                row.successorFailure = nil
                rows[id] = row
                masks.append(contentsOf: repeatElement(mask, count: width))
                continue
            }
            guard drafts[index].count == width - 1,
                let walk = previewWalk(
                    id: id, drafts: drafts[index][...], columns: width, vocab: vocab)
            else { return nil }
            anyMasked = anyMasked || walk.masks.contains { $0 != nil }
            masks.append(contentsOf: walk.masks.map { $0 ?? open(vocab: vocab) })
            failures[id] = walk.failures
        }
        guard anyMasked else { return (logits, failures) }
        let mask = concatenated(masks, axis: 0).reshaped([requestIDs.count, width, vocab])
        return (which(mask, logits, MLXArray(-Float.infinity).asType(logits.dtype)), failures)
    }

    /// Confirm one batched column exactly as the serial non-speculative
    /// `mask` + `confirm` pair would: the active row's mask has already been
    /// reflected in `maskFailure` (nil when it was allowed to sample), and
    /// `nextState` runs only on the host-confirmed token.
    func confirmPreviewed(tokens: [Int], requestIDs: [CBv2RequestID], maskFailures: [String?]) {
        precondition(tokens.count == requestIDs.count && tokens.count == maskFailures.count)
        for index in tokens.indices {
            let id = requestIDs[index]
            guard var row = rows[id] else { continue }
            row.speculation = nil
            row.successorFailure = nil
            if let failure = maskFailures[index] { row.failure = failure }
            if row.failure == nil {
                if let next = row.constraint.nextState(
                    state: row.state, tokenID: tokens[index])
                {
                    row.state = next
                    row.consumed += 1
                } else {
                    row.failure = CBv2TokenConstraintFailure.impossibleState
                }
            }
            rows[id] = row
        }
    }

    /// Whether `token` may be drawn at `id`'s next position under the mask
    /// that `mask` would build there. False for a row that has failed or whose
    /// allowed set is no valid one: only `mask` latches a failure.
    func admits(_ token: Int, id: CBv2RequestID, vocab: Int) -> Bool {
        guard let row = rows[id], row.failure == nil else { return false }
        return Self.admits(
            token, constraint: row.constraint, state: row.state,
            remaining: max(0, row.constraint.maxTokens - row.consumed), vocab: vocab)
    }

    private static func admits(
        _ token: Int, constraint: any CBv2TokenConstraint, state: Int, remaining: Int, vocab: Int
    ) -> Bool {
        guard token >= 0, token < vocab else { return false }
        if constraint.leavesUnmasked(state: state) { return true }
        if let known = constraint.allows(state: state, remainingTokens: remaining, tokenID: token) {
            return known
        }
        let allowed = constraint.allowedTokenIDs(state: state, remainingTokens: remaining)
        // Sorted and unique: the ends bound every id, as `mask` checks them.
        guard let first = allowed.first, let last = allowed.last, first >= 0, last < vocab else {
            return false
        }
        var low = 0
        var high = allowed.count
        while low < high {
            let middle = (low + high) / 2
            if allowed[middle] < token { low = middle + 1 } else { high = middle }
        }
        return low < allowed.count && allowed[low] == token
    }

    func confirm(tokens: [Int], requestIDs: [CBv2RequestID]) {
        precondition(tokens.count == requestIDs.count)
        for (token, id) in zip(tokens, requestIDs) {
            guard var row = rows[id] else { continue }
            let speculation = row.speculation
            row.speculation = nil
            if let pending = row.successorFailure {
                row.failure = pending
                row.successorFailure = nil
            }
            if row.failure == nil {
                if let next = row.constraint.nextState(state: row.state, tokenID: token) {
                    row.state = next
                    row.consumed += 1
                } else {
                    row.failure = CBv2TokenConstraintFailure.impossibleState
                }
            }
            if let speculation {
                // The successor's mask is exact iff it was built from this
                // confirmed state and budget. A failed row finishes at this
                // boundary (its successor is discarded); report it anyway so
                // the engine, not this class, decides.
                if row.failure == nil, speculation.state == row.state,
                    speculation.consumed + 1 == row.consumed
                {
                    row.successorFailure = speculation.failure
                } else {
                    invalidated.append(id)
                }
            }
            rows[id] = row
        }
    }

    /// Rows whose chained successor was sampled under a mask the confirmed
    /// token invalidated (take semantics).
    func takeInvalidated() -> [CBv2RequestID] {
        defer { invalidated.removeAll(keepingCapacity: true) }
        return invalidated
    }

    func failure(for id: CBv2RequestID) -> String? {
        rows[id]?.failure
    }

    func confirmedState(for id: CBv2RequestID, outputTokenCount: Int) -> Int? {
        guard let row = rows[id], row.failure == nil, row.consumed == outputTokenCount else {
            return nil
        }
        return row.state
    }

    func requestDidFinish(_ id: CBv2RequestID) {
        rows.removeValue(forKey: id)
    }
}
