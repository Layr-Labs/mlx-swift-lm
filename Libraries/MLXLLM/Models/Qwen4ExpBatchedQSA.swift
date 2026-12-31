import Foundation
import MLX
import MLXLMCommon

#if canImport(os)
import os
#endif

extension Qwen4ExpTextModel: CBv2Qwen4BatchCapabilityConfiguring {
    public var cbv2Qwen4BatchedAttentionEnabled: Bool {
        model.batchingPolicy.read { model.currentBatchedQSAPolicy }
    }

    /// Exact multirow targets (`Qwen4ExpMultirow`) admit eight rows; the
    /// Flash-Next opt-in keeps its four-row candidate.
    public var cbv2Qwen4MaximumBatchRows: Int {
        guard cbv2Qwen4BatchedAttentionEnabled else { return 1 }
        return model.exactMultirow
            ? Qwen4ExpMultirow.maximumRows : CBv2Qwen4BatchPolicy.maximumCandidateRows
    }

    public var cbv2Qwen4BatchesByDefault: Bool { model.exactMultirow }

    /// Construction/load-time only, before this model is attached to a live
    /// engine. This is the same policy bit every QSA layer actually reads.
    public func cbv2ConfigureQwen4BatchedAttention(enabled: Bool) throws {
        try configureBatching(enabled: enabled, seal: false)
    }

    public func cbv2InstallQwen4BatchedAttention(enabled: Bool) throws {
        try configureBatching(enabled: enabled, seal: true)
    }

    private func configureBatching(enabled: Bool, seal: Bool) throws {
        try model.batchingPolicy.configure(
            enabled: enabled, seal: seal,
            current: { model.currentBatchedQSAPolicy }
        ) {
            for layer in model.layers { layer.selfAttn?.batchedQSAEnabled = enabled }
        }
    }
}

extension Qwen4ExpModel: CBv2Qwen4BatchCapabilityConfiguring {
    public var cbv2Qwen4BatchedAttentionEnabled: Bool {
        languageModel.cbv2Qwen4BatchedAttentionEnabled
    }

    public var cbv2Qwen4MaximumBatchRows: Int {
        languageModel.cbv2Qwen4MaximumBatchRows
    }

    public var cbv2Qwen4BatchesByDefault: Bool {
        languageModel.cbv2Qwen4BatchesByDefault
    }

    public func cbv2ConfigureQwen4BatchedAttention(enabled: Bool) throws {
        try languageModel.cbv2ConfigureQwen4BatchedAttention(enabled: enabled)
    }

    public func cbv2InstallQwen4BatchedAttention(enabled: Bool) throws {
        try languageModel.cbv2InstallQwen4BatchedAttention(enabled: enabled)
    }
}

/// The model owns the policy, not a particular provider preparation. First
/// installation OR first real forward seals it. Same-value reuse performs no
/// writes; a competing configuration fails before any live layer can change.
final class Qwen4ExpBatchedQSAPolicyState {
    private let lock = NSLock()
    private var sealed: Bool?

    func read(current: () -> Bool) -> Bool {
        lock.withLock { sealed ?? current() }
    }

    func sealOnForward(current: () -> Bool) {
        lock.withLock {
            if sealed == nil { sealed = current() }
        }
    }

    func configure(enabled: Bool, seal: Bool, current: () -> Bool, apply: () -> Void) throws {
        try lock.withLock {
            if let sealed {
                guard sealed == enabled else { throw CBv2Qwen4BatchPolicyError.alreadySealed }
                return
            }
            if current() != enabled { apply() }
            guard current() == enabled else { throw CBv2Qwen4BatchPolicyError.unavailable }
            if seal { sealed = enabled }
        }
    }
}

/// Exact multirow decode for the 35B-A3B (`qwen4_moe*`): up to
/// `maximumRows` decode rows share one target forward and every row keeps
/// the bytes of its own one-row call (the Qwen batching contract).
///
/// Row-invariant by construction: the affine QMV and gather QMV kernels
/// (one grid slice per vector), PLE, GDN and the per-row sparse attention
/// views. Shape-dependent pieces are routed so a row cannot see its
/// batchmates: decode-shaped MoE calls never sort their assignments (the
/// sorted reduction rounds differently from the unsorted one), and the
/// hyper-connection mixers fold `[B, 1, W]` rows into the window
/// `[1, B, W]` of their per-token kernels (column t of a window equals the
/// T = 1 launch on row t) or run each row through its own call.
///
/// Default on for `qwen4_moe*` targets only; Flash-Next (`qwen4_exp*`)
/// keeps its single-row default and the four-row opt-in.
/// `DARKBLOOM_QWEN4_MULTIROW=0` restores the previous behaviour for every
/// Qwen4 target (read once per process).
public enum Qwen4ExpMultirow {
    public static let environmentKey = "DARKBLOOM_QWEN4_MULTIROW"
    /// Tests only: harvest bank rows' index history before the bank call
    /// writes their K/V (the ordering that lost the history), to exercise
    /// the refusal of a batched window that has no history to select from.
    nonisolated(unsafe) static var harvestsBankRowsBeforeTheWriteForTesting = false
    /// Rows one exact multirow forward accepts.
    public static let maximumRows = 8

    public static func isEnabled(
        modelType: String?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if raw == "0" || raw == "false" || raw == "no" || raw == "off" { return false }
        guard let modelType else { return false }
        return modelType.hasPrefix("qwen4_moe")
    }

    /// Widest MTP verify window a cohort row carries (1 + the five-step
    /// draft chain), with headroom.
    public static let maximumWindow = 8

    /// Dense rows share their rotary embeddings and index-query math
    /// (`Qwen4ExpAttention.attendRowsDense`); `DARKBLOOM_QWEN4_MULTIROW_DENSE=0`
    /// keeps the per-row path.
    /// Prompts are cut on one grid alone or in company
    /// (`CBv2ModelCapabilities.prefillPartitionIgnoresCompany`);
    /// `DARKBLOOM_QWEN4_COMPANY_INVARIANT_PREFILL=0` keeps the historical
    /// planning (a lone request's solo stripe, plain chunks beside others).
    static var companyInvariantPrefill: Bool {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_COMPANY_INVARIANT_PREFILL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    /// Dense rows of a paged bank attend in one bank call (shared K/V write
    /// and read passes); `DARKBLOOM_QWEN4_MULTIROW_BANK=0` attends row by row
    /// through the views.
    static let bankAttention: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_BANK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Dense rows append their QSA index windows to one cohort bank per
    /// layer (`Qwen4ExpIndexRowBatch`); `DARKBLOOM_QWEN4_INDEX_ROW_BATCH=0`
    /// appends row by row.
    static let indexRowBatch: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_INDEX_ROW_BATCH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Exact multirow decode rows take the one-request QSA folds: the q, k,
    /// v and indexer projections in one launch and the q/k norms with each
    /// row's rotary in one launch (`Qwen4ExpQSAProjectionFold`,
    /// `Qwen4ExpQSAQKKernel`), every row a token row with its one-row bits.
    /// `DARKBLOOM_QWEN4_MULTIROW_QSA_FOLDS=0` keeps the separate launches.
    static let qsaFolds: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_QSA_FOLDS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Rows that carry their own positions (a request with images) share the
    /// exact multirow path of text rows: one rotary launch over the batch
    /// (`Qwen4ExpAttention.rotatedRows`), the dense rows' one bank attention,
    /// and layers submitted while the step is still being built. Each row
    /// keeps the bits of its one-request call.
    /// On by default on an M5 Ultra only (`Qwen4ExpImageRowDefault`).
    /// `DARKBLOOM_QWEN4_MULTIROW_POSITIONS=0` attends every row of a batch that
    /// holds one alone and submits the step once, as before.
    static let rowPositionsKey = "DARKBLOOM_QWEN4_MULTIROW_POSITIONS"
    static let rowPositionsByEnvironment = rowPositionsEnabled(
        environment: Qwen4ExpEnvironment.snapshot)
    static func rowPositionsEnabled(
        environment: [String: String], gpu: String = Qwen4ExpImageRowDefault.gpu
    ) -> Bool {
        Qwen4ExpImageRowDefault.isOn(environment[rowPositionsKey], gpu: gpu)
    }
    /// Tests only (nil: the environment's choice). A static, not a task
    /// local: the engine runs the forward on its own queue.
    nonisolated(unsafe) static var rowPositionsForTesting: Bool?
    static var rowPositions: Bool { rowPositionsForTesting ?? rowPositionsByEnvironment }

    static let denseRows: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_DENSE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// A batch with rows past the QSA budget still attends its dense rows
    /// together (`Qwen4ExpAttention.attendRowsSplit`: a bank over those rows)
    /// and only the sparse rows alone; every row keeps its one-row bits.
    /// `DARKBLOOM_QWEN4_MIXED_DENSE_ROWS=0` attends every row of such a batch
    /// alone, as before.
    static let mixedDenseRowsKey = "DARKBLOOM_QWEN4_MIXED_DENSE_ROWS"
    static let mixedDenseRowsByEnvironment: Bool = mixedDenseRowsEnabled(
        environment: Qwen4ExpEnvironment.snapshot)
    static func mixedDenseRowsEnabled(environment: [String: String]) -> Bool {
        let raw = environment[mixedDenseRowsKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }
    /// Tests only (nil: the environment's choice). A static, not a task
    /// local: the engine runs the forward on its own queue.
    nonisolated(unsafe) static var mixedDenseRowsForTesting: Bool?
    static var mixedDenseRows: Bool { mixedDenseRowsForTesting ?? mixedDenseRowsByEnvironment }

    /// The rows past the QSA budget of a batch that also holds rows below it take the launches of
    /// a batch of their own (`Qwen4ExpAttention.attendLongRows`): one index window, one
    /// selection, one K/V write and one attention, where each went alone because one short
    /// request was there. Off unless `DARKBLOOM_QWEN4_MIXED_LONG_ROWS=1`.
    static let mixedLongRowsByEnvironment =
        Qwen4ExpEnvironment.processSnapshot["DARKBLOOM_QWEN4_MIXED_LONG_ROWS"] == "1"
    /// Tests only (nil: the environment's choice). A static, not a task
    /// local: the engine runs the forward on its own queue.
    nonisolated(unsafe) static var mixedLongRowsForTesting: Bool?
    static var mixedLongRows: Bool { mixedLongRowsForTesting ?? mixedLongRowsByEnvironment }

    /// Decode-shaped multirow input `[B, 1, ...]` with `2 ... maximumRows` rows.
    static func isMultirowDecode(_ x: MLXArray) -> Bool {
        x.ndim >= 2 && x.dim(1) == 1 && (2 ... maximumRows).contains(x.dim(0))
    }

    /// Multirow decode rows or MTP cohort verify windows `[B, T, ...]`:
    /// `2 ... maximumRows` rows of `1 ... maximumWindow` tokens. Qwen4 has no
    /// packed prefill, so a multirow call is never a prompt chunk.
    /// `DARKBLOOM_QWEN4_COHORT_ONE_WINDOW=1`: a verify window of several requests with two to
    /// four rows together runs its mixers, projections and experts as one request's window of
    /// that many rows. None of them looks at another row, and each launch is checked bit for bit
    /// at load, so a row's values don't depend on whose it is. Attention and GDN stay per request.
    static let oneWindowEnabled =
        Qwen4ExpEnvironment.processSnapshot["DARKBLOOM_QWEN4_COHORT_ONE_WINDOW"] == "1"

    /// Tests only (nil: the environment's choice).
    @TaskLocal static var oneWindowOverride: Bool?

    static func asOneWindow(rows: Int, width: Int) -> Bool {
        (oneWindowOverride ?? oneWindowEnabled) && rows > 1 && width > 1
            && (rows * width <= 4 || largerWindows.contains(rows * width))
    }

    /// `DARKBLOOM_QWEN4_COHORT_WINDOW_ROWS=N` (with `COHORT_ONE_WINDOW=1`; unset: 4): windows of
    /// 6, 8, 9 and 12 rows, up to N, run their experts as one window too and search the output
    /// head in one pass. No kernel table lists these widths, so a load takes the launches on
    /// their bits alone. Mixers have their own launches (`Qwen4ExpHCCohort`); one launch for the
    /// 8-bit projections of all rows cost the whole step more than it saved.
    static let largerWindows: [Int] = {
        let raw = Qwen4ExpEnvironment.processSnapshot["DARKBLOOM_QWEN4_COHORT_WINDOW_ROWS"]
        guard oneWindowEnabled, let widest = raw.flatMap({ Int($0) }) else { return [] }
        return [6, 8, 9, 12].filter { $0 <= widest }
    }()

    /// The rows of the larger window whose experts run or are being checked: they keep the
    /// row kernels past the width where a lone request's calls change to matrix kernels.
    @TaskLocal static var largerWindowRows: Int?

    /// `body` as the experts of a joint window of `rows` rows run: never sorted, and with more
    /// than four rows on `largerWindowRows`.
    static func withExperts<T>(rows: Int, _ body: () throws -> T) rethrows -> T {
        try $largerWindowRows.withValue(rows > 4 ? rows : nil) {
            try SwitchGLUSortScope.$minimumAssignments.withValue(Int.max, operation: body)
        }
    }

    static func isMultirowWindow(_ x: MLXArray) -> Bool {
        x.ndim >= 2 && (2 ... maximumRows).contains(x.dim(0))
            && (1 ... maximumWindow).contains(x.dim(1))
    }

    /// `DARKBLOOM_QWEN4_MULTIROW_MOE_PER_ROW=1` (off by default): an exact
    /// multirow verify window's sparse MoE block runs once per row through the
    /// compiled single-window path (width 2 ... 6) instead of one flattened
    /// folded multirow launch. Each row then takes its width's load-selected
    /// front and tail kernels and compiled trace, with the same per-row bits.
    /// Unset, `0`, or any other value keeps the flattened multirow launch
    /// unchanged (exact rollback). Read once per process.
    public static let moePerRowKey = "DARKBLOOM_QWEN4_MULTIROW_MOE_PER_ROW"
    public static let moePerRowMaxWindow = 6
    static let moePerRowEnvironment = Qwen4ExpEnvironment.snapshot
    public static let moePerRowEnabled: Bool = moePerRowWanted(environment: moePerRowEnvironment)
    static func moePerRowWanted(environment: [String: String]) -> Bool {
        let raw = environment[moePerRowKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }
    static func moePerRowEligible(rows: Int, width: Int, tailRows: Int = 0) -> Bool {
        tailRows == 0 && (2 ... maximumRows).contains(rows)
            && (2 ... moePerRowMaxWindow).contains(width)
    }
}

/// The QSA index history (raw index keys and positions) of an exact multirow
/// cohort's dense rows in one bank per layer: `[B, capacity, D]` keys and
/// `[B, capacity]` positions. Each step writes every row's window at its own
/// offset with one scatter per array, instead of two writes per row, and
/// hands each row a `[1, capacity, ...]` view of its bank row. The values a
/// row holds are exactly those its own appends would hold; only the backing
/// is shared. The bank is reused while the same rows come back holding the
/// views it handed out; otherwise it is rebuilt from the rows' histories (one
/// copy per row).
final class Qwen4ExpIndexRowBatch {
    private var keys: MLXArray?
    private var positions: MLXArray?
    private var owners: [ObjectIdentifier] = []
    private var handed: [(keys: MLXArray, positions: MLXArray)] = []

    /// A row of the bank appended a window by itself (`updateIndexer`). That
    /// write goes into the very arrays the bank handed out, so their identity
    /// no longer tells that the bank holds the row's history: drop the bank.
    /// The next cohort append copies every row's own history into a new one.
    func forget(_ cache: any CBv2Qwen4GatheredCache) {
        guard !owners.isEmpty, let row = (cache as? PagedLayerCache)?.rows.first,
            owners.contains(ObjectIdentifier(row))
        else { return }
        keys = nil
        positions = nil
        owners = []
        handed = []
    }

    /// Append `rawKeys` `[B, L, D]` and text `positions` `[B, L]` at each row's
    /// `offsets[row]` with `updateIndexer`'s frontier rules. False (nothing
    /// written) where a row needs the one-row path: no committed history,
    /// the first window, multimodal positions or a different layout.
    func append(
        views: [any CBv2AttendingLayerCache & CBv2Qwen4GatheredCache],
        offsets: [Int], length: Int, rawKeys: MLXArray, positions window: MLXArray,
        compressRatio: Int
    ) -> Bool {
        let rows = views.count
        guard rows > 1, offsets.count == rows, length > 0,
            rawKeys.ndim == 3, rawKeys.dim(0) == rows, rawKeys.dim(1) == length,
            window.ndim == 2, window.dim(0) == rows, window.dim(1) == length,
            Qwen4ExpIndexCapacity.isEnabled()
        else { return false }
        let width = rawKeys.dim(2)
        var owners: [ObjectIdentifier] = []
        owners.reserveCapacity(rows)
        for (row, view) in views.enumerated() {
            guard let layer = view as? PagedLayerCache, layer.rows.count == 1 else { return false }
            if view.qwen4IndexKeys == nil {
                _ = CBv2Qwen4IndexerBind.restore(view, from: layer.rows[0])
            }
            guard offsets[row] > 0,
                let keys = view.qwen4IndexKeys, let stored = view.qwen4IndexPositionIds,
                keys.ndim == 3, keys.dim(0) == 1, keys.dim(2) == width,
                keys.dtype == rawKeys.dtype,
                stored.ndim == 2, stored.dim(0) == 1, stored.dtype == window.dtype,
                CBv2Qwen4IndexerFrontier.covers(
                    offsets[row], count: view.qwen4IndexTokenCount, keys: keys,
                    positions: stored)
            else { return false }
            owners.append(ObjectIdentifier(layer.rows[0]))
        }
        for (row, view) in views.enumerated() {
            Qwen4ExpPooledIndex.reconcileCommittedFrontier(
                cache: view, committedTokens: offsets[row], compressRatio: compressRatio)
        }
        let ends = offsets.map { $0 + length }
        let needed = ends.max() ?? 0
        var bankKeys: MLXArray
        var bankPositions: MLXArray
        if let keys, let positions, owners == self.owners, handed.count == rows,
            zip(views, handed).allSatisfy({
                $0.qwen4IndexKeys === $1.keys && $0.qwen4IndexPositionIds === $1.positions
            })
        {
            if keys.dim(1) >= needed {
                bankKeys = keys
                bankPositions = positions
            } else {
                let capacity = Qwen4ExpIndexCapacity.growthCapacity(
                    current: keys.dim(1), needed: needed, step: Qwen4ExpPooledIndex.tokenStep)
                bankKeys = MLXArray.zeros([rows, capacity, width], dtype: keys.dtype)
                bankKeys[0..., 0 ..< keys.dim(1), 0...] = keys
                bankPositions = MLXArray.zeros([rows, capacity], dtype: positions.dtype)
                bankPositions[0..., 0 ..< positions.dim(1)] = positions
            }
        } else {
            let capacity = Qwen4ExpIndexCapacity.growthCapacity(
                current: 0, needed: needed, step: Qwen4ExpPooledIndex.tokenStep)
            bankKeys = MLXArray.zeros([rows, capacity, width], dtype: rawKeys.dtype)
            bankPositions = MLXArray.zeros([rows, capacity], dtype: window.dtype)
            for (row, view) in views.enumerated() {
                let offset = offsets[row]
                bankKeys[row ..< row + 1, 0 ..< offset, 0...] =
                    view.qwen4IndexKeys![0..., 0 ..< offset, 0...]
                bankPositions[row ..< row + 1, 0 ..< offset] =
                    view.qwen4IndexPositionIds![0..., 0 ..< offset]
            }
        }
        let capacity = bankKeys.dim(1)
        var slots: [Int32] = []
        slots.reserveCapacity(rows * length)
        for row in 0 ..< rows {
            for column in 0 ..< length {
                slots.append(Int32(row * capacity + offsets[row] + column))
            }
        }
        let index = MLXArray(slots)
        var flatKeys = bankKeys.reshaped(rows * capacity, width)
        flatKeys[index] = rawKeys.reshaped(rows * length, width)
        bankKeys = flatKeys.reshaped(rows, capacity, width)
        var flatPositions = bankPositions.reshaped(rows * capacity)
        flatPositions[index] = window.reshaped(rows * length)
        bankPositions = flatPositions.reshaped(rows, capacity)
        var handed: [(keys: MLXArray, positions: MLXArray)] = []
        handed.reserveCapacity(rows)
        for (row, view) in views.enumerated() {
            let rowKeys = bankKeys[row ..< row + 1]
            let rowPositions = bankPositions[row ..< row + 1]
            view.qwen4IndexKeys = rowKeys
            view.qwen4IndexPositionIds = rowPositions
            view.qwen4IndexTokenCount = ends[row]
            handed.append((rowKeys, rowPositions))
        }
        self.keys = bankKeys
        self.positions = bankPositions
        self.owners = owners
        self.handed = handed
        Qwen4ExpIndexRowBatchInvocation.record(rows: rows)
        return true
    }
}

enum Qwen4ExpIndexRowBatchInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    static func record(rows: Int) { lock.withLock { calls += 1 } }
    static func snapshot() -> Int { lock.withLock { calls } }
}

/// Experimental multirow QSA. Production admission uses this same exact
/// opt-in spelling; absence never enables an unqualified batching path.
enum Qwen4ExpBatchedQSA {
    static let environmentKey = "DARKBLOOM_QWEN4_BATCHED_QSA"

    static func isEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        environment[environmentKey] == "1"
    }

    /// The `[B, L]` text form of a multirow window's positions, and which rows
    /// carry their own; every other row's values are its cache-offset ramp
    /// (`CBv2PositionState.decodeTextPositionIds`). Nil for one row, for
    /// broadcast planes and with `Qwen4ExpMultirow.rowPositions` off.
    static func rowPositions(
        _ positions: MLXArray?, batch: Int, length: Int
    ) -> (positions: MLXArray, explicit: [Bool])? {
        guard Qwen4ExpMultirow.rowPositions, batch > 1, let positions,
            positions.ndim == 2, positions.shape == [batch, length], positions.dtype == .int32
        else { return nil }
        return (
            positions,
            (0 ..< batch).map {
                CBv2Qwen4PositionScope.explicitPosition(row: $0, batch: batch) ?? true
            }
        )
    }

    /// Text positions are [B,L]; M-RoPE positions are [3,B,L]. Preserve the
    /// request's complete three-plane slice, including non-text history.
    static func positions(_ positions: MLXArray?, row: Int, batch: Int, length: Int) -> MLXArray? {
        // The engine's rectangular fill is not permission to switch a text
        // request from its original offset-based RoPE to explicit M-RoPE.
        // Never infer absence by comparing plane values: genuine media
        // decode positions may also have three identical planes.
        // No positions: offset-based RoPE whatever the scope says (a cohort's
        // draft step runs outside the target's position scope).
        guard let positions else { return nil }
        if CBv2Qwen4PositionScope.explicitPosition(row: row, batch: batch) == false {
            return nil
        }
        precondition(row >= 0 && row < batch)
        if positions.ndim == 2, positions.shape == [batch, length] {
            return positions[row ..< row + 1, 0...]
        }
        precondition(
            positions.ndim == 3 && positions.shape == [3, batch, length],
            "Qwen4 batched positions must retain a distinct request axis")
        return positions[0..., row ..< row + 1, 0...]
    }
}

/// Attention calls whose rows with their own positions took the shared
/// multirow path: rotated together, and attended by one bank call.
public enum Qwen4ExpRowPositionsInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var rotated = 0
    nonisolated(unsafe) private static var attended = 0
    static func record(rotated: Int = 0, attended: Int = 0) {
        lock.withLock {
            self.rotated += rotated
            self.attended += attended
        }
    }
    public static func snapshot() -> (rotated: Int, attended: Int) {
        lock.withLock { (rotated, attended) }
    }
}

/// Mixed batches whose dense rows attended together (`attendRowsSplit`),
/// and where the other multirow calls that reached it left it.
public enum Qwen4ExpMixedDenseRowsInvocation {
    public struct Snapshot: Sendable, Equatable {
        public var calls = 0
        public var denseRows = 0
        public var aloneRows = 0
        /// Multirow calls `attendRowsDense` declined (the split was asked).
        public var reached = 0
        /// The cache was not a paged bank.
        public var notPaged = 0
        /// Fewer than two dense rows, or no other row.
        public var notMixed = 0
        /// `PagedLayerCache.qwen4SubsetBank` declined.
        public var noSubset = 0
        /// `attendRowsDense` declined the subset.
        public var denseDeclined = 0
    }
    enum Exit { case reached, notPaged, notMixed, noSubset, denseDeclined }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var state = Snapshot()

    static func record(dense: Int, alone: Int) {
        lock.withLock {
            state.calls += 1
            state.denseRows += dense
            state.aloneRows += alone
        }
    }

    static func record(_ exit: Exit) {
        lock.withLock {
            switch exit {
            case .reached: state.reached += 1
            case .notPaged: state.notPaged += 1
            case .notMixed: state.notMixed += 1
            case .noSubset: state.noSubset += 1
            case .denseDeclined: state.denseDeclined += 1
            }
        }
    }

    public static func snapshot() -> Snapshot { lock.withLock { state } }
}

/// Counts actual multirow attention execution, not clients or scheduler
/// assignments. No tokens, request identifiers, arrays, or timers retained.
public enum Qwen4ExpBatchedQSAInvocation {
    private static let lock = NSLock()
    #if canImport(os)
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4BatchedQSA")
    #else
    private static let logger = LinuxLogger(subsystem: "darkbloom", category: "Qwen4BatchedQSA")
    #endif
    private static let diagnose =
        Qwen4ExpEnvironment.snapshot[
            "DARKBLOOM_QWEN4_BATCHED_QSA_DIAGNOSTICS"] == "1"
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var maximumBatch = 0

    static func record(batch: Int) {
        lock.lock()
        let newMaximum = batch > maximumBatch
        calls += 1
        maximumBatch = max(maximumBatch, batch)
        lock.unlock()
        // At most one line per increasing batch width, only when explicitly
        // requested. This records planned native work after a valid host
        // scope, not GPU completion; successful request output is separate
        // evidence. No request IDs, tokens, arrays or synchronization retained.
        if newMaximum && diagnose {
            logger.info("qwen4_batched_qsa maximum_planned_batch=\(batch, privacy: .public)")
        }
    }

    public static func snapshot() -> (calls: Int, maximumBatch: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (calls, maximumBatch)
    }

    public static func reset() {
        lock.lock()
        calls = 0
        maximumBatch = 0
        lock.unlock()
    }
}
