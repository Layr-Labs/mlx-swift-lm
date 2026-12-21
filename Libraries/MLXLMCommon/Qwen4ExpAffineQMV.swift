// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Fusion `qwen3_5_target_verify_qmv` (Apache-2.0) for Qwen4-only affine
// decode: T=1 serial and Lightning MTP verify widths S=2..15. Variant-8
// BM=64 is a prefill tile; M=1 on that tile is wrong/slow, which is why
// `Qwen4ExpAffineQMM.minTokens` stays 2048. This kernel is the lossless
// quantized GEMV those engines hold at 55–70 tok/s. Same nibble qdot as
// `Qwen4ExpHCHybrid` / MLX `quantized.h` (Apple MIT). Unsorted MoE gather
// (decode top-10) uses the expert-indexed variant instead of the sorted
// BM=32 prefill tile. Kill: DARKBLOOM_QWEN4_AFFINE_QMV=0.

import Foundation
import MLX
import MLXFast
import MLXNN

public enum Qwen4ExpAffineQMVInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var native = 0
    nonisolated(unsafe) private static var gatherNative = 0

    public static func reset() {
        lock.lock()
        native = 0
        gatherNative = 0
        lock.unlock()
    }

    package static func recordNative() {
        lock.lock()
        native += 1
        lock.unlock()
    }

    package static func recordGatherNative() {
        lock.lock()
        gatherNative += 1
        lock.unlock()
    }

    public static func snapshot() -> (native: Int, gatherNative: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (native, gatherNative)
    }
}

/// Scoped by the native Qwen4 target after per-bank validation.
package protocol Qwen4GDN3Projection: Sendable {
    func project(
        _ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray
    ) -> MLXArray?
}

public enum Qwen4ExpAffineQMV: Sendable {
    package static let gdn3Requested =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_B3_GDN3"] == "1"

    @TaskLocal private static var gdn3: (any Qwen4GDN3Projection)?

    package static func withGDN3<R>(
        _ projection: (any Qwen4GDN3Projection)?, _ body: () -> R
    ) -> R {
        $gdn3.withValue(projection, operation: body)
    }

    public static let envFlag = "DARKBLOOM_QWEN4_AFFINE_QMV"
    /// Serial decode plus Lightning MTP verify (S=2..15). Prefill stays on
    /// the BM=64 / BM=32 tiles.
    public static let maxTokens = 16
    static let maxAssignments = 256
    /// Vectors of one call made of several requests' rows (`[B, T, K]`,
    /// B > 1, T ≤ `maxTokens`): Qwen4 exact multirow decode and MTP cohort
    /// verify. Every vector is its own grid slice, so each row keeps the bits
    /// of its one-request call at any count. One-request calls keep
    /// `maxTokens` (wider prompt chunks stay on the QMM tiles).
    public static let maxMultirowVectors = 128
    /// Unsorted expert assignments of a multirow call (each assignment is
    /// its own grid slice). Unsorted calls past 256 assignments exist only
    /// under a `SwitchGLUSortScope` (Qwen4 exact multirow); sorted calls keep
    /// `maxAssignments`.
    static let maxUnsortedAssignments = 2048
    static let simdWidth = 32
    static let resultsPerSimdgroup = 4
    static let simdgroups = 2
    static let blockN = resultsPerSimdgroup * simdgroups
    static let fastPacksPerThread = 2

    private static let lock = NSLock()
    nonisolated(unsafe) private static var disabled = false

    /// `DARKBLOOM_QWEN4_QMV_TOKEN_MINOR`: dense QMV threadgroups iterate a
    /// window's tokens fastest (one output tile's rows back to back), so a
    /// verify window streams each weight tile once; the 248,320-row head was
    /// re-streamed from memory per column (≈0.4 ms per extra column on an M5
    /// Ultra). Same kernel arithmetic per threadgroup; decode (one token)
    /// uses the same binary. On unless `0/false/no/off`. Read once.
    public static let tokenMinor: Bool = tokenMinorEnabled(
        environment: Qwen4ExpEnvironment.snapshot)

    static func tokenMinorEnabled(environment: [String: String]) -> Bool {
        let raw = environment["DARKBLOOM_QWEN4_QMV_TOKEN_MINOR"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// `DARKBLOOM_QWEN4_QMV_TOKEN_GROUPED`: a one-request window of 2 ...
    /// `maxGroupedTokens` tokens runs every token's simdgroups for one output
    /// tile in ONE threadgroup (2 simdgroups per token), so the tokens read
    /// each weight tile together on one GPU core instead of re-streaming it
    /// per column through the shared cache. Each simdgroup runs the
    /// token-major kernel's source with only its token/simdgroup index reads
    /// changed: the same arithmetic per output. Decode (one token) and
    /// multirow calls are unchanged. On unless `0/false/no/off`. Read once.
    public static let tokenGrouped: Bool = tokenGroupedEnabled(
        environment: Qwen4ExpEnvironment.snapshot)
    /// Widest grouped window: 2 simdgroups of 32 lanes per token, 512 lanes.
    public static let maxGroupedTokens = 8

    /// `DARKBLOOM_QWEN4_QMV_MULTI_TOKEN`: a one-request window of 2 ...
    /// `maxMultiTokens` tokens runs one simdgroup per four output rows for
    /// every token: each weight pack is converted to float once and reused
    /// by every token, whose dot products keep the token-major kernel's
    /// expression for expression (same products, same accumulation order;
    /// only where the integer-to-float conversion of a weight happens
    /// moves). Experimental: on only when set to `1/true/yes/on`, and only
    /// once the bitwise tests against the one-token kernel hold. Read once.
    public static let multiToken: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QMV_MULTI_TOKEN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }()
    public static let maxMultiTokens = 8

    /// Output rows per simdgroup of the multi-token kernel: four (as the
    /// one-token kernel) for head-sized outputs, one for the layers'
    /// projections so a window keeps enough simdgroups in flight. Each
    /// row's arithmetic does not depend on how many rows share a simdgroup.
    static func multiTokenRowsPerSimdgroup(outputDim: Int) -> Int {
        outputDim >= 65_536 ? 4 : 1
    }

    /// Exact multirow calls (several requests' rows, one token each) of 2 ...
    /// `maxGroupedTokens` rows take the token-grouped kernel too: every row's
    /// simdgroups of one output tile in one threadgroup, so the rows read
    /// each weight tile together; each simdgroup keeps the one-token
    /// arithmetic. `DARKBLOOM_QWEN4_MULTIROW_QMV_GROUPED=0` keeps the
    /// row-interleaved grid. Read once.
    public static let multirowGroupedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_QMV_GROUPED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `tryMulti` (the QSA q/k/v/indexer fold) over 2 ... `maxGroupedTokens`
    /// rows: one threadgroup per output tile holding every row's simdgroups,
    /// each with the one-row arithmetic, so the projections' banks stream
    /// once per call instead of once per row.
    /// `DARKBLOOM_QWEN4_QMV_MULTI_GROUPED=0` keeps the rows on grid z. Read once.
    public static let multiGroupedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QMV_MULTI_GROUPED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var multiGroupedOverride: Bool?

    /// Exact multirow calls (several requests' rows, one token each) of 2 ...
    /// `maxMultiTokens` rows whose one-row launch is not the K-split kernel
    /// take the multi-token kernel: each weight pack is converted to float
    /// once and reused by every row, whose dot products keep the one-token
    /// kernel's expression for expression (`multiToken`'s bitwise tests
    /// cover every row of such a launch; rows read as flat vectors, exactly
    /// as a window's tokens). The token-grouped kernel converted the weights
    /// once per row (sd2: c5 +3.8%, c8 +7.0% with this on).
    /// `DARKBLOOM_QWEN4_MULTIROW_QMV_MULTI_TOKEN=0` keeps the token-grouped
    /// kernel. Read once.
    public static let multirowMultiTokenEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_QMV_MULTI_TOKEN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static func tokenGroupedEnabled(environment: [String: String]) -> Bool {
        let raw = environment["DARKBLOOM_QWEN4_QMV_TOKEN_GROUPED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    public static func isEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if raw == "0" || raw == "false" || raw == "no" || raw == "off" {
            return false
        }
        return true
    }

    package static var canRunBatchExpertFront: Bool {
        isEnabled() && lock.withLock { !disabled } && moeFrontRoutedRowsKernel != nil
    }

    static func disable() {
        lock.lock()
        disabled = true
        lock.unlock()
    }

    /// `DARKBLOOM_QWEN4_QMV_LOG_SHAPES=1`: print each distinct dispatch
    /// geometry once (diagnostic; off by default).
    #if DEBUG
    public static let logShapes =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QMV_LOG_SHAPES"] == "1"
    #else
    public static let logShapes = false
    #endif
    #if DEBUG
    nonisolated(unsafe) private static var loggedShapes: Set<String> = []
    #endif

    public static func logShapeOnce(_ line: String) {
        #if DEBUG
        lock.lock()
        let inserted = loggedShapes.insert(line).inserted
        lock.unlock()
        if inserted {
            FileHandle.standardError.write(("[qwen4-qmv-shape] " + line + "\n").data(using: .utf8)!)
        }
        #endif
    }

    static func packFactor(_ bits: Int) -> Int {
        bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits)
    }

    static func bytesPerPack(_ bits: Int) -> Int {
        let powerOfTwo = (bits & (bits - 1)) == 0
        return powerOfTwo ? 4 : (bits == 5 ? 5 : 3)
    }

    /// MLX dispatches `qmv_fast` (two packs per lane, 512-value blocks for
    /// 4-bit) only when `N % 8 == 0 && K % fastAlignment == 0`; otherwise the
    /// non-fast `qmv` walks K with ONE pack per lane (256-value blocks). The
    /// two orders round differently (layer-7 block_inject, N=4: 1 ULP on a
    /// real row, enough to flip a greedy token downstream). Mirror the
    /// dispatch so every shape reproduces stock bit for bit.
    public static func packsPerThread(inputDim: Int, outputDim: Int, bits: Int) -> Int {
        // DIAGNOSTIC ONLY (non-exact): DARKBLOOM_QWEN4_QMV_FORCE_FAST=1 keeps
        // the two-pack layout on every shape to measure the non-fast cost.
        #if DEBUG
        let force = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QMV_FORCE_FAST"]
        #else
        let force: String? = nil
        #endif
        if force == "1" { return 2 }
        let fastAlignment = packFactor(bits) * 2 * 32
        // DIAGNOSTIC ONLY (non-exact vs stock): "k" keeps the two-pack layout
        // on K-misaligned shapes whose rows are 8-aligned (HC up K=320,
        // down projections K=640) while N tails stay non-fast.
        if force == "k", outputDim % blockN == 0 { return 2 }
        return (outputDim % blockN == 0 && inputDim % fastAlignment == 0) ? 2 : 1
    }

    public static func matchesDecodeGeometry(
        tokens: Int, inputDim: Int, outputDim: Int, bits: Int, groupSize: Int
    ) -> Bool {
        guard tokens >= 1, tokens <= maxTokens else { return false }
        guard bits == 4 || bits == 5 || bits == 6 || bits == 8 else { return false }
        guard groupSize == 64 || groupSize == 128 else { return false }
        guard inputDim > 0, outputDim > 0 else { return false }
        // Any N: the kernels tile N in BN-row tiles and guard the tail rows
        // (Flash-Next has N=1 shared_expert_gate and N=4 block_inject banks
        // that must take this exact path at verify width too).
        #if DEBUG
        if Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QMV_ANY_N"] == "0",
            outputDim % blockN != 0
        {
            return false
        }
        #endif
        guard inputDim % groupSize == 0 else { return false }
        let vpt =
            packFactor(bits) * packsPerThread(inputDim: inputDim, outputDim: outputDim, bits: bits)
        return inputDim % vpt == 0 && groupSize % vpt == 0
    }

    /// The first routing choice of `tryMatmul` for a call of `rows` vectors:
    /// a one-request window (`!multirow`) of a K-split shape runs the K-split
    /// kernel per row (`splitWindow`), and so does a multirow call of one
    /// (`multirowSplitWindow`), 2 ... `multirowSplitWindowMaxRows` rows; else a multirow
    /// call of a shape whose one-row launch is not the K-split kernel
    /// (`multirowMultiToken`), or a one-request window (`multiToken`), of 2 ...
    /// `maxMultiTokens` rows takes the multi-token kernel; else the later
    /// layouts (token-grouped, rows-adjacent, token-minor, rows on z).
    enum WindowRoute: Equatable { case splitWindow, multiToken, other }

    static func windowRoute(
        rows: Int, multirow: Bool, inputDim: Int, outputDim: Int, bits: Int,
        splitWindow: Bool, multiToken: Bool, multirowMultiToken: Bool,
        multirowSplitWindow: Bool = false
    ) -> WindowRoute {
        let splits = splitsRows(inputDim: inputDim, outputDim: outputDim, bits: bits)
        if !multirow || multirowSplitWindow,
            (2 ... (multirow ? multirowSplitWindowMaxRows : maxTokens)).contains(rows),
            splitWindow, splits
        {
            return .splitWindow
        }
        let multi = multirow ? multirowMultiToken && !splits : multiToken
        if multi, (2 ... maxMultiTokens).contains(rows) { return .multiToken }
        return .other
    }

    package static var permitsB3Reuse: Bool {
        isEnabled() && lock.withLock { !disabled } && moeFrontRoutedRowsKernel != nil
            && frontSplitEnabled && !frontPairedEnabled && !multirowExpertOrder
            && frontSplitOverride == nil && frontPairedOverride == nil
            && frontEarlyRanksOverride == nil && expertOrderOverride == nil
    }

    package static func recordReusedFront() {
        Qwen4ExpAffineQMVInvocation.recordNative()
    }

    public static func tryMatmul(
        x: MLXArray,
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        bits: Int,
        groupSize: Int,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        tokenMinor: Bool? = nil,
        tokenGrouped: Bool? = nil,
        multiToken: Bool? = nil,
        multirowGrouped: Bool? = nil,
        multirowMultiToken: Bool? = nil,
        splitWindow: Bool? = nil,
        multirowSplitWindow: Bool? = nil,
        multiTokenRows: Int? = nil,
        tile: Bool? = nil,
        sharedKsplit: Bool? = nil
    ) -> MLXArray? {
        lock.lock()
        let dead = disabled || !isEnabled(environment: environment)
        lock.unlock()
        if dead { return nil }
        guard let kernel = qmvKernel else { return nil }
        guard weight.ndim == 2, scales.ndim == 2, biases.ndim == 2 else { return nil }
        let compute = scales.dtype
        guard compute == .bfloat16 || compute == .float16,
            biases.dtype == compute,
            x.dtype == compute || x.dtype == .bfloat16 || x.dtype == .float16
        else { return nil }
        let xCompute = x.dtype == compute ? x : x.asType(compute)
        guard xCompute.ndim >= 2 else { return nil }
        let inputDim = xCompute.dim(-1)
        let tokens = xCompute.dim(-2)
        let outputDim = weight.dim(0)
        guard
            matchesDecodeGeometry(
                tokens: tokens, inputDim: inputDim, outputDim: outputDim, bits: bits,
                groupSize: groupSize)
        else { return nil }
        let packedK = inputDim * bits / 32
        let groups = inputDim / groupSize
        guard weight.dtype == .uint32,
            weight.dim(1) == packedK,
            scales.dim(0) == outputDim, scales.dim(1) == groups,
            biases.shape == scales.shape
        else { return nil }

        let leading = Array(xCompute.shape.dropLast())
        let rows = xCompute.size / inputDim
        let multirow = xCompute.ndim == 3 && xCompute.dim(0) > 1
        guard rows >= 1, rows <= (multirow ? maxMultirowVectors : maxTokens) else { return nil }
        if Self.logShapes {
            Self.logShapeOnce(
                "qmv T=\(rows) K=\(inputDim) N=\(outputDim) bits=\(bits) gs=\(groupSize)")
        }
        // The kernel reads x and writes y as flat row-major rows (row
        // contiguous inputs), so both keep the caller's leading shape: no
        // reshape nodes on the decode path.
        let nTiles = (outputDim + blockN - 1) / blockN
        let template: [(String, any KernelTemplateArg)] = [
            ("T", compute),
            ("BITS", bits),
            ("GS", groupSize),
            ("K_SIZE", inputDim),
            ("N_SIZE", outputDim),
            (
                "PACKS_PER_THREAD",
                Self.packsPerThread(inputDim: inputDim, outputDim: outputDim, bits: bits)
            ),
        ]
        // Several requests' rows: the same per-vector code with the rows on
        // grid y and the output tiles on grid z, so the rows of one weight
        // tile run back to back and share its reads (rows on z stream the
        // whole matrix once per row).
        let interleaved =
            multirow && Self.interleavesRows(environment: environment) && qmvRowsKernel != nil
        // (0a) A Qwen4 caller's default-OFF shared-weight K-split multirow
        // kernel (`sharedKsplit`), selected only behind the same `tile: true`
        // model opt-in (`Qwen4ExpTileQMV.applies`: `qwen4_moe` /
        // `qwen4_moe_text`) for the K-split shape at 2 ... 6 rows; a
        // bit-exact self-check keeps the parent path on any mismatch. Off
        // executes no new kernel, check or state.
        if tile == true, (sharedKsplit ?? Self.sharedKsplitInProcess),
            let shared = Self.sharedKsplitCheckedApply(
                x: xCompute, weight: weight, scales: scales, biases: biases, bits: bits,
                groupSize: groupSize, rows: rows, outputShape: leading + [outputDim],
                reference: { row in
                    Self.tryMatmul(
                        x: row, weight: weight, scales: scales, biases: biases, bits: bits,
                        groupSize: groupSize, environment: environment, tile: false)
                })
        {
            let y = Qwen4ExpActivation.nativeOutput(shared, matching: x, compute: compute)
            Qwen4ExpAffineQMVInvocation.recordNative()
            return y
        }
        // The GDN input strip preserves this call's leading [B, S] shape.
        // All existing affine eligibility and kill switches have run above.
        if Self.gdn3Requested, tile == true, multirow, inputDim == 2048,
            outputDim == 12_352, bits == 8, groupSize == 64, xCompute.dtype == .bfloat16,
            Qwen4ExpTileQMV.enabledInProcess, let gdn3 = Self.gdn3,
            let y = gdn3.project(xCompute, weight: weight, scales: scales, biases: biases)
        {
            Qwen4ExpAffineQMVInvocation.recordNative()
            return Qwen4ExpActivation.nativeOutput(y, matching: x, compute: compute)
        }
        // (0) A Qwen4 caller's exact multi-row tile (`Qwen4ExpTileQMV`, opt-in
        // per call site) for the shapes and widths in its table.
        if tile == true, Qwen4ExpTileQMV.enabledInProcess,
            let geometry = Qwen4ExpTileQMV.geometry(
                rows: rows, inputDim: inputDim, outputDim: outputDim, bits: bits),
            var y = Qwen4ExpTileQMV.checkedApply(
                x: xCompute, weight: weight, scales: scales, biases: biases, bits: bits,
                groupSize: groupSize, rows: rows, outputShape: leading + [outputDim],
                geometry: geometry,
                reference: { row in
                    Self.tryMatmul(
                        x: row, weight: weight, scales: scales, biases: biases, bits: bits,
                        groupSize: groupSize, environment: environment)
                })
        {
            y = Qwen4ExpActivation.nativeOutput(y, matching: x, compute: compute)
            Qwen4ExpAffineQMVInvocation.recordNative()
            return y
        }
        let outputs: [MLXArray]
        // Order: (1) a one-request window (2 ... `maxTokens` rows) or a
        // multirow call (2 ... `multirowSplitWindowMaxRows`) of a K-split shape
        // runs the K-split kernel per row (`splitWindow`,
        // `multirowSplitWindow`); (2) a multirow call
        // of a shape whose one-row launch is not the K-split kernel, or a
        // one-request window with `multiToken`, takes the multi-token kernel;
        // (3) the rest below (token-grouped, rows-adjacent, token-minor, rows
        // on z), unchanged.
        let route = Self.windowRoute(
            rows: rows, multirow: multirow, inputDim: inputDim, outputDim: outputDim, bits: bits,
            splitWindow: splitWindow ?? Self.splitWindow,
            multiToken: multiToken ?? Self.multiToken,
            multirowMultiToken: multirowMultiToken ?? Self.multirowMultiTokenEnabled,
            multirowSplitWindow: multirowSplitWindow ?? Self.multirowSplitWindowEnabled)
        if route == .splitWindow, let splitWindowKernel = qmvSplitTokenMinorKernel {
            // A window or multirow call of a long-row shape (`splitWindow`,
            // `multirowSplitWindow`): every row runs the K-split kernel a
            // decode token of that shape runs, with the row on the threadgroup
            // x axis (a tile's rows run back to back and share its weight
            // reads): the decode bits per row. Rows are read as flat vectors,
            // so `[B, T, K]` multirow rows index the same way as a window's.
            outputs = splitWindowKernel(
                [xCompute, weight, scales, biases],
                template: template,
                grid: (simdWidth * rows, 4 * simdgroups * nTiles, 1),
                threadGroup: (simdWidth, 4 * simdgroups, 1),
                outputShapes: [leading + [outputDim]],
                outputDTypes: [compute])
        } else if route == .multiToken, let multiKernel = qmvMultiTokenKernel {
            // Multi-token (`multiToken`): one simdgroup computes `ROWS`
            // output rows for every token of the window (up to `MAX_TOKENS`).
            // `multiTokenRows` (the Qwen4 target head) sets the output rows
            // per simdgroup; each row's arithmetic does not depend on it.
            let rowsPerSimdgroup =
                multiTokenRows.map { max(1, $0) }
                ?? Self.multiTokenRowsPerSimdgroup(outputDim: outputDim)
            let tiles =
                (outputDim + simdgroups * rowsPerSimdgroup - 1)
                / (simdgroups * rowsPerSimdgroup)
            outputs = multiKernel(
                [xCompute, weight, scales, biases, MLXArray(Int32(rows))],
                template: template + [
                    ("ROWS", rowsPerSimdgroup),
                    ("MAX_TOKENS", rows <= 2 ? 2 : (rows <= 4 ? 4 : 8)),
                ],
                grid: (simdWidth, simdgroups * tiles, 1),
                threadGroup: (simdWidth, simdgroups, 1),
                outputShapes: [leading + [outputDim]],
                outputDTypes: [compute])
        } else if tokenGrouped ?? Self.tokenGrouped,
            !multirow || (multirowGrouped ?? Self.multirowGroupedEnabled),
            (2 ... maxGroupedTokens).contains(rows), let groupedKernel = qmvTokenGroupedKernel
        {
            // Token-grouped (`tokenGrouped`): threadgroup = one output tile,
            // simdgroup 2t + s = token t's simdgroup s.
            outputs = groupedKernel(
                [xCompute, weight, scales, biases],
                template: template,
                grid: (simdWidth, simdgroups * rows * nTiles, 1),
                threadGroup: (simdWidth, simdgroups * rows, 1),
                outputShapes: [leading + [outputDim]],
                outputDTypes: [compute])
        } else {
            // Token-minor order (`tokenMinor`) for one request's verify window:
            // the window's rows of one output tile are consecutive
            // threadgroups. Each threadgroup's arithmetic is unchanged.
            let tokenMinorKernel =
                !interleaved && (tokenMinor ?? Self.tokenMinor) ? qmvTokenMinorKernel : nil
            if !interleaved, tokenMinorKernel == nil || rows == 1,
                Self.splitsRows(inputDim: inputDim, outputDim: outputDim, bits: bits),
                let splitKernel = qmvSplitKernel
            {
                outputs = splitKernel(
                    [xCompute, weight, scales, biases],
                    template: template,
                    grid: (simdWidth, 4 * simdgroups * nTiles, rows),
                    threadGroup: (simdWidth, 4 * simdgroups, 1),
                    outputShapes: [leading + [outputDim]],
                    outputDTypes: [compute])
                guard var y = outputs.first else { return nil }
                y = Qwen4ExpActivation.nativeOutput(y, matching: x, compute: compute)
                Qwen4ExpAffineQMVInvocation.recordNative()
                return y
            }
            outputs = (interleaved ? qmvRowsKernel! : (tokenMinorKernel ?? kernel))(
                [xCompute, weight, scales, biases],
                template: template,
                grid: interleaved
                    ? (simdWidth, simdgroups * rows, nTiles)
                    : tokenMinorKernel == nil
                        ? (simdWidth, simdgroups * nTiles, rows)
                        : (simdWidth * rows, simdgroups * nTiles, 1),
                threadGroup: (simdWidth, simdgroups, 1),
                outputShapes: [leading + [outputDim]],
                outputDTypes: [compute])
        }
        guard var y = outputs.first else { return nil }
        y = Qwen4ExpActivation.nativeOutput(y, matching: x, compute: compute)
        Qwen4ExpAffineQMVInvocation.recordNative()
        return y
    }

    /// Load-time self-check of the QSA fold's tile kinds
    /// (`Qwen4ExpTileQMV.preCheckFold`) against the one-row fold of these
    /// projections. Returns (kinds checked, failed).
    public static func preCheckFoldTiles(
        projections: [(
            weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
        )],
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> (checked: Int, failed: Int) {
        Qwen4ExpTileQMV.preCheckFold(
            projections: projections,
            reference: { row in
                Self.tryMulti(x: row, projections: projections, environment: environment)
            })
    }

    /// Load-time self-check of a bank's tile kinds (`Qwen4ExpTileQMV.preCheck`)
    /// against this bank's one-row route. Returns (kinds checked, failed).
    public static func preCheckTiles(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> (checked: Int, failed: Int) {
        Qwen4ExpTileQMV.preCheck(
            weight: weight, scales: scales, biases: biases, bits: bits, groupSize: groupSize,
            reference: { row in
                Self.tryMatmul(
                    x: row, weight: weight, scales: scales, biases: biases, bits: bits,
                    groupSize: groupSize, environment: environment)
            })
    }

    private static let sharedKsplitVerdictLock = NSLock()
    nonisolated(unsafe) private static var sharedKsplitVerdicts: [String: Bool] = [:]

    /// Tests only: forget the shared K-split self-check verdicts.
    public static func resetSharedKsplitForTesting() {
        sharedKsplitVerdictLock.lock()
        sharedKsplitVerdicts.removeAll()
        sharedKsplitVerdictLock.unlock()
    }

    /// Tests only: one kind's self-check verdict, nil before its first use.
    public static func sharedKsplitVerdict(_ kind: String) -> Bool? {
        sharedKsplitVerdictLock.lock()
        defer { sharedKsplitVerdictLock.unlock() }
        return sharedKsplitVerdicts[kind]
    }

    /// Tests only: make every shared K-split self-check fail.
    @TaskLocal public static var sharedKsplitFailSelfCheck = false

    private static func sharedKsplitCheckedApply(
        x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray,
        bits: Int, groupSize: Int, rows: Int, outputShape: [Int],
        reference: (MLXArray) -> MLXArray?
    ) -> MLXArray? {
        let inputDim = x.dim(-1)
        let outputDim = weight.dim(0)
        guard sharedKsplitGeometry(
            rows: rows, inputDim: inputDim, outputDim: outputDim, bits: bits,
            groupSize: groupSize)
        else { return nil }
        let kind = "r\(rows) k\(inputDim) n\(outputDim) b\(bits) g\(groupSize) \(scales.dtype)"
        let ok: Bool
        if let known = sharedKsplitVerdictLock.withLock({ sharedKsplitVerdicts[kind] }) {
            ok = known
        } else {
            ok =
                !sharedKsplitFailSelfCheck
                && sharedKsplitSelfCheck(
                    weight: weight, scales: scales, biases: biases, bits: bits,
                    groupSize: groupSize, rows: rows, inputDim: inputDim, outputDim: outputDim,
                    reference: reference)
            sharedKsplitVerdictLock.withLock { sharedKsplitVerdicts[kind] = ok }
            FileHandle.standardError.write(
                Data(
                    ("[qwen4-shared-ksplit-qmv] "
                        + (ok ? "self-check ok " : "self-check MISMATCH, parent path kept ")
                        + kind + "\n").utf8))
        }
        guard ok else { return nil }
        return sharedKsplitApply(
            x: x, weight: weight, scales: scales, biases: biases, bits: bits,
            groupSize: groupSize, rows: rows, outputShape: outputShape)
    }

    private static func sharedKsplitSelfCheck(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int,
        groupSize: Int, rows: Int, inputDim: Int, outputDim: Int,
        reference: (MLXArray) -> MLXArray?
    ) -> Bool {
        let probe =
            (MLXRandom.normal([rows, inputDim], key: MLXRandom.key(UInt64(9_431 + rows)))
            * Float(0.5)).asType(scales.dtype)
        guard
            let got = sharedKsplitApply(
                x: probe, weight: weight, scales: scales, biases: biases, bits: bits,
                groupSize: groupSize, rows: rows, outputShape: [rows, outputDim])
        else { return false }
        var wanted: [MLXArray] = []
        wanted.reserveCapacity(rows)
        for row in 0 ..< rows {
            guard let one = reference(probe[row ..< row + 1]) else { return false }
            wanted.append(one.reshaped(1, outputDim))
        }
        let want = concatenated(wanted, axis: 0)
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(got, want)
        guard got.shape == want.shape, got.dtype == want.dtype, got.dtype.size == 2 else {
            return false
        }
        let differing = notEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
            .asType(.int32).sum().item(Int.self)
        return differing == 0
    }

    private static func sharedKsplitApply(
        x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray,
        bits: Int, groupSize: Int, rows: Int, outputShape: [Int]
    ) -> MLXArray? {
        guard sharedKsplitGeometry(
            rows: rows, inputDim: x.dim(-1), outputDim: weight.dim(0), bits: bits,
            groupSize: groupSize),
            let kernel = qmvSharedKsplitKernel
        else { return nil }
        let inputDim = x.dim(-1)
        let outputDim = weight.dim(0)
        let tiles = outputDim / sharedKsplitOutputRows
        return kernel(
            [x, weight, scales, biases],
            template: [
                ("T", scales.dtype),
                ("BITS", bits),
                ("GS", groupSize),
                ("K_SIZE", inputDim),
                ("N_SIZE", outputDim),
                (
                    "PACKS_PER_THREAD",
                    packsPerThread(inputDim: inputDim, outputDim: outputDim, bits: bits)
                ),
                ("ROWS", rows),
            ],
            grid: (simdWidth, 4 * tiles, 1),
            threadGroup: (simdWidth, 4, 1),
            outputShapes: [outputShape],
            outputDTypes: [scales.dtype]
        ).first
    }

    /// `DARKBLOOM_QWEN4_QMV_SPLIT_WINDOW`: a one-request window (2 ...
    /// `maxTokens` rows) of a shape whose decode token takes the K-split
    /// kernel (`splitsRows`: K = 4096 at 8 bits, such as o_proj) runs that
    /// same kernel for every row, the rows on the threadgroup x axis, instead
    /// of the token-grouped kernel (which has no K split: a quarter of the
    /// simdgroups walk the whole row). Each row's arithmetic is the K-split
    /// kernel's, which reproduces the one-chain kernel bit for bit. On unless
    /// `0/false/no/off`. Read once.
    public static let splitWindow: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QMV_SPLIT_WINDOW"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `DARKBLOOM_QWEN4_MULTIROW_QMV_SPLIT_WINDOW`: exact multirow calls
    /// (several requests' rows) of 2 ... `multirowSplitWindowMaxRows` rows of a shape
    /// whose decode token takes the K-split kernel (`splitsRows`: the GDN
    /// out-projection and the QSA o-projection, K = 4096 at 8 bits) run that
    /// kernel per row, the rows on the threadgroup x axis (the `splitWindow`
    /// launch), instead of the token-grouped kernel, where two SIMD groups per
    /// row walk all of K (above 8 rows: the rows-interleaved one-chain
    /// kernel). Each row keeps its one-row K-split bits. Needs `splitWindow`
    /// on as well (`DARKBLOOM_QWEN4_QMV_SPLIT_WINDOW`). The
    /// grouped kernel cost a flat +0.60 ms per step from two rows on (sd2,
    /// lanes/ROWSLOPE.md §B); per launch at 2048 x 4096 (sd2 microbench,
    /// dflash/sd2/results/qb-p1.json) the per-row K split takes 12.6 / 18.7 /
    /// 26.9 / 31.0 µs at 2 / 4 / 5 / 8 rows vs 26.9 / 26.8 / 27.1 / 36.3. On
    /// unless `0/false/no/off`. Read once.
    public static let multirowSplitWindowEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_QMV_SPLIT_WINDOW"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Widest multirow call on the split window. In the engine (sd2, BATCH
    /// kab10 and dflash ks.sh) the split window gained at 2 and 5 rows and was
    /// within noise but pointing slower at 8 (plain and MTP c8 -0.8 %), so 7
    /// and 8 rows keep the token-grouped kernel; same bits either way.
    public static let multirowSplitWindowMaxRows = 6

    /// `DARKBLOOM_QWEN4_QMV_SHARED_KSPLIT`: a default-OFF shared-weight
    /// K-split multirow kernel for the Qwen4 `qwen4_moe` K-split projection
    /// shape (8 bits, K 4096, N 2048, group size 64 or 128) at 2 ... 6 rows.
    /// One 128-thread threadgroup per 2 output rows holds four K-quarter SIMD
    /// groups; each weight pack is unpacked once per block and applied to every
    /// input row, keeping each row's K-split block, lane and staged-add order.
    /// Selected only when a Qwen4 caller passed `tile: true` (the
    /// `Qwen4ExpTileQMV.applies` model scope) on an M5-family GPU with an on
    /// word (`1`, `true`, `yes`, `on`); each kind self-checks bit-exact
    /// against the row's one-row route before use and falls back to the parent
    /// path on a mismatch. Read once. Off executes no new kernel, precheck or state.
    public static let sharedKsplitKey = "DARKBLOOM_QWEN4_QMV_SHARED_KSPLIT"
    public static let sharedKsplitMaxRows = 6
    public static let sharedKsplitOutputRows = 2
    public static let sharedKsplitGPUs = [
        "Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra",
    ]

    static func sharedKsplitEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpu: String? = nil
    ) -> Bool {
        let raw = environment[sharedKsplitKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard ["1", "true", "yes", "on"].contains(raw ?? "") else { return false }
        return sharedKsplitGPUs.contains(gpu ?? Qwen4ExpInexactOptIn.gpuName)
    }
    public static let sharedKsplitInProcess: Bool = sharedKsplitEnabled()

    static func sharedKsplitGeometry(
        rows: Int, inputDim: Int, outputDim: Int, bits: Int, groupSize: Int
    ) -> Bool {
        guard (2 ... sharedKsplitMaxRows).contains(rows), bits == 8,
            inputDim == 4096, outputDim == 2048,
            groupSize == 64 || groupSize == 128,
            outputDim % sharedKsplitOutputRows == 0,
            packsPerThread(inputDim: inputDim, outputDim: outputDim, bits: bits) == 2
        else { return false }
        let block = packFactor(bits) * 2 * simdWidth
        guard inputDim % block == 0 else { return false }
        let blocks = inputDim / block
        let staged =
            sharedKsplitOutputRows * (blocks - blocks / 4) * simdWidth * rows * 4
        return blocks >= 16 && blocks % 4 == 0 && staged <= 24 * 1024
    }

    /// `DARKBLOOM_QWEN4_QMV_KSPLIT=0`: long rows keep one SIMD group per quad
    /// walking the whole row.
    public static let kSplitEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QMV_KSPLIT"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var kSplitOverride: Bool?

    /// Rows long enough that one SIMD group's block chain sets the launch
    /// (16 or more whole blocks: K = 4096 at 8 bits, 8192 at 4 bits), with
    /// whole 8-row tiles and staged values within 24 KB.
    static func splitsRows(inputDim: Int, outputDim: Int, bits: Int) -> Bool {
        guard kSplitOverride ?? kSplitEnabled, outputDim % blockN == 0 else { return false }
        let block =
            packFactor(bits) * packsPerThread(inputDim: inputDim, outputDim: outputDim, bits: bits)
            * simdWidth
        guard inputDim % block == 0 else { return false }
        let blocks = inputDim / block
        return blocks >= 16 && blocks % 4 == 0
            && 2 * 4 * (blocks - blocks / 4) * 32 * 4 <= 24 * 1024
    }

    /// `DARKBLOOM_QWEN4_QMV_INTERLEAVE=0` keeps multirow calls on the row-major
    /// grid (one full matrix pass per row).
    static func interleavesRows(environment: [String: String]) -> Bool {
        let raw = environment["DARKBLOOM_QWEN4_QMV_INTERLEAVE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    /// The shared expert's front half in ONE launch for `rows` ≤ `maxTokens`
    /// decode/verify vectors: `silu(x Wg^T) * (x Wu^T)` (`[..., N]`) and, when
    /// `gateWeight` is given, the N=1 shared-expert gate logit `x Wsg^T`
    /// (`[..., 1]`). Each gate, up and gate-logit row runs the dense QMV
    /// kernel's own per-row loop (same packs per lane as `tryMatmul` picks
    /// for that projection, same order, its own pass over K), so every
    /// projection value equals the separate `tryMatmul` launch; the SwiGLU
    /// then applies the compiled `x * sigmoid(x) * up` with MLX's `Sigmoid`
    /// functor, each op rounded to the activation dtype. Three or four
    /// launches become one. Nil where any projection would not take
    /// `tryMatmul` (the caller keeps the separate launches).
    public static func trySharedExpertFront(
        x: MLXArray,
        gate: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        up: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        gateLogit: (
            weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
        )?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> (swiglu: MLXArray, gateLogit: MLXArray?)? {
        lock.lock()
        let dead = disabled || !isEnabled(environment: environment)
        lock.unlock()
        if dead { return nil }
        guard let kernel = sharedFrontKernel else { return nil }
        let compute = gate.scales.dtype
        guard compute == .bfloat16, x.dtype == compute, x.ndim >= 2,
            gate.weight.ndim == 2, up.weight.ndim == 2,
            gate.weight.shape == up.weight.shape, gate.scales.shape == up.scales.shape,
            gate.biases.shape == gate.scales.shape, up.biases.shape == up.scales.shape,
            up.scales.dtype == compute, gate.biases.dtype == compute, up.biases.dtype == compute,
            gate.bits == up.bits, gate.groupSize == up.groupSize,
            gate.weight.dtype == .uint32, up.weight.dtype == .uint32
        else { return nil }
        let inputDim = x.dim(-1)
        let rows = x.size / inputDim
        let outputDim = gate.weight.dim(0)
        guard rows >= 1, rows <= maxTokens,
            matchesDecodeGeometry(
                tokens: rows, inputDim: inputDim, outputDim: outputDim, bits: gate.bits,
                groupSize: gate.groupSize),
            gate.weight.dim(1) == inputDim * gate.bits / 32,
            gate.scales.dim(0) == outputDim, gate.scales.dim(1) == inputDim / gate.groupSize
        else { return nil }
        var logitBits = 8
        var logitGroup = 64
        var logitN = 0
        if let gl = gateLogit {
            guard gl.scales.dtype == compute, gl.biases.dtype == compute,
                gl.weight.dtype == .uint32, gl.weight.ndim == 2,
                gl.weight.dim(1) == inputDim * gl.bits / 32,
                gl.scales.dim(0) == gl.weight.dim(0), gl.scales.dim(1) == inputDim / gl.groupSize,
                gl.biases.shape == gl.scales.shape, gl.weight.dim(0) <= blockN,
                matchesDecodeGeometry(
                    tokens: rows, inputDim: inputDim, outputDim: gl.weight.dim(0), bits: gl.bits,
                    groupSize: gl.groupSize)
            else { return nil }
            logitBits = gl.bits
            logitGroup = gl.groupSize
            logitN = gl.weight.dim(0)
        }
        let leading = Array(x.shape.dropLast())
        let nTiles = (outputDim + blockN - 1) / blockN
        let logit = gateLogit ?? gate
        let outputs = kernel(
            [
                x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
                logit.weight, logit.scales, logit.biases,
            ],
            template: [
                ("T", compute),
                ("BITS", gate.bits),
                ("GS", gate.groupSize),
                ("K_SIZE", inputDim),
                ("N_SIZE", outputDim),
                (
                    "PACKS_PER_THREAD",
                    packsPerThread(inputDim: inputDim, outputDim: outputDim, bits: gate.bits)
                ),
                ("BITS2", logitBits),
                ("GS2", logitGroup),
                ("N2_SIZE", max(1, logitN)),
                (
                    "PACKS_PER_THREAD2",
                    packsPerThread(inputDim: inputDim, outputDim: max(1, logitN), bits: logitBits)
                ),
                ("N_TILES", nTiles),
            ],
            grid: (simdWidth, simdgroups * (nTiles + (logitN > 0 ? 1 : 0)), rows),
            threadGroup: (simdWidth, simdgroups, 1),
            outputShapes: [leading + [outputDim], leading + [max(1, logitN)]],
            outputDTypes: [compute, compute])
        guard outputs.count == 2 else { return nil }
        Qwen4ExpAffineQMVInvocation.recordNative()
        return (outputs[0], logitN > 0 ? outputs[1] : nil)
    }

    /// The Qwen4 MoE tail for one or two token rows in ONE launch: the shared
    /// expert's down projection (dense QMV rows), the routed experts' down
    /// projections (indexed QMV rows, `tryGather`'s per-assignment rows), the
    /// BF16 weighted sum over the K slots (A3B top-8: MLX's sequential
    /// reduction, `qwen35_a3b_combine_bf16_exact`; Flash-Next top-10:
    /// `col_reduce_small`'s lane order for 10 slots) and the shared combine
    /// `sum + sigmoid(gate) * shared`. Every projection row runs the dense
    /// kernel's own per-row loop, so each value equals its separate launch.
    /// `sharedX [rows, K]`, `routedX [rows * topK, K]`, `indices`, `scores`
    /// `[rows * topK]`, `gate [rows]`; nil where either projection would not
    /// take the QMV or the shapes do not match.
    public static func tryMoETail(
        sharedX: MLXArray,
        shared: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        routedX: MLXArray,
        indices: MLXArray,
        routed: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        scores: MLXArray,
        gate: MLXArray,
        rows: Int,
        topK: Int,
        maxRows: Int = 7,
        rowsAdjacent: Bool = false,
        allowFlashNextGeometry: Bool = false,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> MLXArray? {
        lock.lock()
        let dead = disabled || !isEnabled(environment: environment)
        lock.unlock()
        if dead { return nil }
        // Each row is its own grid slice; a larger `maxRows` serves exact
        // multirow calls (`Qwen4ExpMoEDecodeFolds.multirowRows`).
        guard let baseKernel = moeTailKernel, (1 ... min(maxRows, maxTokens)).contains(rows),
            topK == 8 || (allowFlashNextGeometry && topK == 10)
        else { return nil }
        let flashNext = allowFlashNextGeometry && topK == 10
        guard let kernel = flashNext ? moeTailFlashNextKernel : baseKernel else { return nil }
        let compute = MLX.DType.bfloat16
        guard sharedX.dtype == compute, routedX.dtype == compute, scores.dtype == compute,
            gate.dtype == compute, indices.dtype == .uint32,
            shared.scales.dtype == compute, shared.biases.dtype == compute,
            routed.scales.dtype == compute, routed.biases.dtype == compute,
            shared.weight.dtype == .uint32, routed.weight.dtype == .uint32,
            shared.weight.ndim == 2, routed.weight.ndim == 3
        else { return nil }
        let inputDim = sharedX.dim(-1)
        let outputDim = shared.weight.dim(0)
        guard
            !(allowFlashNextGeometry && topK == 10)
                || (outputDim == 2_560 && inputDim == 640),
            sharedX.size == rows * inputDim, routedX.size == rows * topK * inputDim,
            indices.size == rows * topK, scores.size == rows * topK, gate.size == rows,
            routed.weight.dim(1) == outputDim,
            shared.weight.dim(1) == inputDim * shared.bits / 32,
            routed.weight.dim(2) == inputDim * routed.bits / 32,
            shared.scales.shape == [outputDim, inputDim / shared.groupSize],
            shared.biases.shape == shared.scales.shape,
            routed.scales.shape == [routed.weight.dim(0), outputDim, inputDim / routed.groupSize],
            routed.biases.shape == routed.scales.shape,
            matchesDecodeGeometry(
                tokens: rows, inputDim: inputDim, outputDim: outputDim, bits: shared.bits,
                groupSize: shared.groupSize),
            matchesDecodeGeometry(
                tokens: 1, inputDim: inputDim, outputDim: outputDim, bits: routed.bits,
                groupSize: routed.groupSize)
        else { return nil }
        let nTiles = (outputDim + blockN - 1) / blockN
        // Parallel experts: one threadgroup per 4-row quad, SIMD group k < 8
        // runs expert k's rows and SIMD group 8 the shared rows; the combine
        // then reads them in slot order (`moeTailParallelKernel`).
        let parallelKernel =
            flashNext ? moeTailParallelFlashNextKernel : moeTailParallelKernel
        let parallel =
            (tailParallelOverride ?? tailParallelEnabled) && outputDim % 4 == 0
            && parallelKernel != nil
        // Several requests' rows (`rowsAdjacent`): rows on grid y, tiles on z,
        // so every row's threadgroup of one weight tile runs back to back.
        let rowsKernel = flashNext ? moeTailFlashNextRowsKernel : moeTailRowsKernel
        let parallelRowsKernel =
            flashNext ? moeTailParallelFlashNextRowsKernel : moeTailParallelRowsKernel
        let adjacent =
            rowsAdjacent && rows > 1 && parallelRowsKernel != nil
            && rowsKernel != nil
        let chosen =
            adjacent
            ? (parallel ? parallelRowsKernel! : rowsKernel!)
            : (parallel ? parallelKernel! : kernel)
        let outputs = chosen(
            [
                sharedX, shared.weight, shared.scales, shared.biases,
                routedX, indices, routed.weight, routed.scales, routed.biases, scores, gate,
            ],
            template: [
                ("T", compute),
                ("K_SIZE", inputDim),
                ("N_SIZE", outputDim),
                ("TOPK", topK),
                ("BITS_S", shared.bits),
                ("GS_S", shared.groupSize),
                (
                    "PPT_S",
                    packsPerThread(inputDim: inputDim, outputDim: outputDim, bits: shared.bits)
                ),
                ("BITS_R", routed.bits),
                ("GS_R", routed.groupSize),
                (
                    "PPT_R",
                    packsPerThread(inputDim: inputDim, outputDim: outputDim, bits: routed.bits)
                ),
                ("LANE_COMBINE", tailLaneCombineOverride ?? tailLaneCombine),
            ],
            grid: adjacent
                ? (parallel
                    ? (simdWidth, (topK + 1) * rows, outputDim / 4)
                    : (simdWidth, simdgroups * rows, nTiles))
                : (parallel
                    ? (simdWidth, (topK + 1) * (outputDim / 4), rows)
                    : (simdWidth, simdgroups * nTiles, rows)),
            threadGroup: parallel ? (simdWidth, topK + 1, 1) : (simdWidth, simdgroups, 1),
            outputShapes: [[rows, outputDim]],
            outputDTypes: [compute])
        guard let y = outputs.first else { return nil }
        Qwen4ExpAffineQMVInvocation.recordGatherNative()
        return y
    }

    /// `DARKBLOOM_QWEN4_MOE_TAIL_LANE_COMBINE`: the parallel tail's combine
    /// (each row's slot-order weighted sum plus the gated shared row) runs one
    /// lane a row instead of one lane for the quad's four rows in turn. Each
    /// row's operations and their order are unchanged. On unless
    /// `0/false/no/off`. Read once.
    static let tailLaneCombine: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_TAIL_LANE_COMBINE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var tailLaneCombineOverride: Bool?

    /// `DARKBLOOM_QWEN4_MOE_FRONT_EARLY_RANKS`: a routed front SIMD group of
    /// slot k (the front with the router's top-8 folded in) runs the rank
    /// selection only up to its own slot's rank, 8 - k of the 8 steps; the
    /// first slot's group, which writes the row's ids and scores, runs all
    /// eight. Each step is unchanged, so every expert id is the same. On
    /// unless `0/false/no/off`. Read once.
    static let frontEarlyRanks: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FRONT_EARLY_RANKS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var frontEarlyRanksOverride: Bool?

    /// `DARKBLOOM_QWEN4_MOE_FRONT_SPLIT=0`: each front SIMD group runs both the
    /// gate and the up rows of its quad (the previous layout).
    public static let frontSplitEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FRONT_SPLIT"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var frontSplitOverride: Bool?

    /// `DARKBLOOM_QWEN4_MOE_FRONT_PAIRED=1` (split fronts only): each routed
    /// SIMD group runs two gate rows and their two up rows sharing the x
    /// loads (oMLX's routed gate+up layout) instead of four gate or four up
    /// rows meeting in threadgroup memory. Same values. Experimental, off.
    public static let frontPairedEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FRONT_PAIRED"] == "1"
    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var frontPairedOverride: Bool?

    /// `DARKBLOOM_QWEN4_MULTIROW_MOE_FRONT_BAND`: the rows-adjacent MoE front
    /// (`qwen4_moe_front_rows` / `qwen4_moe_front_routed_rows`, used by exact
    /// multirow decode and cohort verify and by one-request verify windows)
    /// dispatches its routed tiles in bands of this many output tiles across
    /// all slots instead of slot-major order: a shared expert read again by
    /// another slot runs inside the same band of tiles, beside its first read
    /// (`Qwen4ExpExpertFrontLanes.band`'s order for the single-request lanes
    /// front). A bijection on the same threadgroups: every (row, slot, tile)
    /// computes the same values and writes the same output once, only the
    /// launch order of the threadgroups changes, so every output keeps the
    /// parent's bits. Unset, `0`, `false`, `off`, `no` or any other value
    /// keeps the parent kernel byte for byte (no banded kernel is built); an
    /// on word (`1`, `true`, `yes`, `on`) selects 4, a plain decimal in
    /// `multirowFrontBandChoices` selects that band. A band that does not
    /// divide the front's routed tile count keeps the parent kernel. Read
    /// once.
    public static let multirowFrontBandKey = "DARKBLOOM_QWEN4_MULTIROW_MOE_FRONT_BAND"
    public static let multirowFrontBandChoices = [2, 4, 8, 16, 32, 64]
    public static func multirowFrontBandEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int {
        let raw = environment[multirowFrontBandKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""
        if ["1", "true", "yes", "on"].contains(raw) { return 4 }
        // Plain decimal only: ASCII digits, no sign and no leading zero.
        guard !raw.isEmpty, raw.allSatisfy({ $0.isASCII && $0.isNumber }),
            raw.first != "0", let band = Int(raw), multirowFrontBandChoices.contains(band)
        else { return 0 }
        return band
    }
    static let multirowFrontBandInProcess = multirowFrontBandEnabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var multirowFrontBandOverride: Int?

    /// `DARKBLOOM_QWEN4_MOE_TAIL_PARALLEL=0`: the tail's experts run one after
    /// another in each SIMD group (the previous kernel).
    public static let tailParallelEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_TAIL_PARALLEL"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var tailParallelOverride: Bool?

    /// Up to four dense QMV projections of the same `x` (same bits, group
    /// size and packs per lane) in ONE launch: each projection's rows run
    /// the dense kernel's own per-row loop in their own tiles, so every
    /// output equals its separate `tryMatmul` launch. Nil where any
    /// projection would not take `tryMatmul`'s QMV.
    /// `tile: true` (the `qwen4_moe` QSA fold only, `Qwen4ExpTileQMV`): the
    /// row counts and banks of its table (3 ... 8 rows) on the exact
    /// multi-projection tile, ahead of the routes below; nil keeps them.
    public static func tryMulti(
        x: MLXArray,
        projections: [(
            weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
        )],
        rowsAdjacent: Bool = false,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        tile: Bool? = nil
    ) -> [MLXArray]? {
        lock.lock()
        let dead = disabled || !isEnabled(environment: environment)
        lock.unlock()
        if dead { return nil }
        guard let kernel = multiKernel, (2 ... 4).contains(projections.count), x.ndim >= 2,
            x.dtype == .bfloat16
        else { return nil }
        let inputDim = x.dim(-1)
        let rows = x.size / inputDim
        let first = projections[0]
        var sizes: [Int] = []
        for p in projections {
            guard p.bits == first.bits, p.groupSize == first.groupSize,
                p.weight.dtype == .uint32, p.weight.ndim == 2,
                p.scales.dtype == .bfloat16, p.biases.dtype == .bfloat16,
                p.weight.dim(1) == inputDim * p.bits / 32,
                p.scales.shape == [p.weight.dim(0), inputDim / p.groupSize],
                p.biases.shape == p.scales.shape,
                matchesDecodeGeometry(
                    tokens: rows, inputDim: inputDim, outputDim: p.weight.dim(0), bits: p.bits,
                    groupSize: p.groupSize),
                packsPerThread(inputDim: inputDim, outputDim: p.weight.dim(0), bits: p.bits)
                    == packsPerThread(
                        inputDim: inputDim, outputDim: first.weight.dim(0), bits: first.bits)
            else { return nil }
            sizes.append(p.weight.dim(0))
        }
        guard rows >= 1, rows <= maxTokens else { return nil }
        // (0) The caller's exact multi-projection tile (`Qwen4ExpTileQMV`):
        // the row counts and banks in its table, checked against this fold's
        // one-row launch (the plain decode launch) before first use.
        if tile == true, Qwen4ExpTileQMV.enabledInProcess, Qwen4ExpTileQMV.qsaFoldEnabledInProcess,
            let geometry = Qwen4ExpTileQMV.foldGeometry(
                rows: rows, inputDim: inputDim, outputDims: sizes, bits: first.bits,
                groupSize: first.groupSize),
            let ys = Qwen4ExpTileQMV.checkedApplyFold(
                x: x, projections: projections, rows: rows, leading: Array(x.shape.dropLast()),
                geometry: geometry,
                reference: { row in
                    Self.tryMulti(
                        x: row, projections: projections, rowsAdjacent: rowsAdjacent,
                        environment: environment)
                })
        {
            for _ in 0 ..< projections.count { Qwen4ExpAffineQMVInvocation.recordNative() }
            return ys
        }
        var padded = projections
        var paddedSizes = sizes
        while padded.count < 4 {
            padded.append(first)
            paddedSizes.append(sizes[0])
        }
        let tiles = paddedSizes.map { ($0 + blockN - 1) / blockN }
        let used = projections.count
        let totalTiles = tiles[0 ..< used].reduce(0, +)
        let leading = Array(x.shape.dropLast())
        var inputs: [MLXArray] = [x]
        for p in padded { inputs += [p.weight, p.scales, p.biases] }
        // 2 ... maxGroupedTokens rows (a verify window or exact multirow
        // rows): one threadgroup per output tile with every row's simdgroups
        // (`multiGrouped`), so the bank streams once, not once per row.
        let groupedKernel =
            (multiGroupedOverride ?? multiGroupedEnabled) && (2 ... maxGroupedTokens).contains(rows)
            ? multiGroupedKernel : nil
        // Otherwise several requests' rows (`rowsAdjacent`: more than eight
        // token rows of MTP cohort verify windows, or any rows with the
        // grouped tile off): rows on grid y, tiles on z, every row's
        // threadgroup of one weight tile back to back. Else rows on z.
        let adjacent =
            groupedKernel == nil && rowsAdjacent && rows > 1 && multiRowsKernel != nil
        let outputs = (groupedKernel ?? (adjacent ? multiRowsKernel! : kernel))(
            inputs,
            template: [
                ("T", MLX.DType.bfloat16),
                ("BITS", first.bits),
                ("GS", first.groupSize),
                (
                    "PACKS_PER_THREAD",
                    packsPerThread(inputDim: inputDim, outputDim: sizes[0], bits: first.bits)
                ),
                ("K_SIZE", inputDim),
                ("N0", paddedSizes[0]), ("N1", paddedSizes[1]),
                ("N2", paddedSizes[2]), ("N3", paddedSizes[3]),
                ("T1", tiles[0]), ("T2", tiles[0] + tiles[1]),
                ("T3", tiles[0] + tiles[1] + tiles[2]),
            ],
            grid: groupedKernel != nil
                ? (simdWidth, simdgroups * rows * totalTiles, 1)
                : adjacent
                    ? (simdWidth, simdgroups * rows, totalTiles)
                    : (simdWidth, simdgroups * totalTiles, rows),
            threadGroup: groupedKernel != nil
                ? (simdWidth, simdgroups * rows, 1) : (simdWidth, simdgroups, 1),
            outputShapes: paddedSizes.map { leading + [$0] },
            outputDTypes: Array(repeating: .bfloat16, count: 4))
        guard outputs.count == 4 else { return nil }
        for _ in 0 ..< used { Qwen4ExpAffineQMVInvocation.recordNative() }
        return Array(outputs[0 ..< used])
    }

    /// `trySharedExpertFront` plus the routed experts' gate/up and SwiGLU in
    /// the same launch: for each of the `topK` selected experts of each
    /// token row, the stock `gather_qmv_fast` rows of the fused gate/up bank
    /// (this MLX's arithmetic: `load_vector` sums in float, then `qdot`),
    /// each rounded to the activation dtype, then the compiled
    /// `silu(gate) * up`. Returns the shared SwiGLU `[..., N]`, the shared
    /// gate logit `[..., 1]` and the routed activations `[rows * topK, I]`.
    /// Nil where the routed bank would not take `gather_qmv_fast`.
    public static func tryMoEFront(
        x: MLXArray,
        gate: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        up: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        gateLogit: (
            weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
        ),
        routedGateUp: (
            weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
        ),
        indices: MLXArray,
        topK: Int,
        rowsAdjacent: Bool = false,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> (swiglu: MLXArray, gateLogit: MLXArray, routed: MLXArray)? {
        guard
            let front = moeFront(
                x: x, gate: gate, up: up, gateLogit: gateLogit, routedGateUp: routedGateUp,
                indices: indices, routerLogits: nil, topK: topK, rowsAdjacent: rowsAdjacent,
                environment: environment)
        else { return nil }
        return (front.swiglu, front.gateLogit, front.routed)
    }

    /// `tryMoEFront` with the E256/K8 router's precise softmax and top-8
    /// recomputed inside the launch from `routerLogits [rows, 256]` (BF16):
    /// also returns the ids `[rows, 8]` and BF16 scores of
    /// `Qwen4ExpFusedRouter`'s arithmetic.
    public static func tryMoEFrontRouted(
        x: MLXArray,
        gate: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        up: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        gateLogit: (
            weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
        ),
        routedGateUp: (
            weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
        ),
        routerLogits: MLXArray,
        rowsAdjacent: Bool = false,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> (swiglu: MLXArray, gateLogit: MLXArray, routed: MLXArray, ids: MLXArray, scores: MLXArray)?
    {
        guard routerLogits.dtype == .bfloat16, routerLogits.dim(-1) == 256,
            routedGateUp.weight.ndim == 3, routedGateUp.weight.dim(0) == 256
        else { return nil }
        let rows = routerLogits.size / 256
        guard
            let front = moeFront(
                x: x, gate: gate, up: up, gateLogit: gateLogit, routedGateUp: routedGateUp,
                indices: MLXArray.zeros([rows, 8], dtype: .uint32), routerLogits: routerLogits,
                topK: 8, rowsAdjacent: rowsAdjacent, environment: environment),
            let ids = front.ids, let scores = front.scores
        else { return nil }
        return (front.swiglu, front.gateLogit, front.routed, ids, scores)
    }

    /// `DARKBLOOM_QWEN4_MULTIROW_MOE_EXPERT_ORDER=1`: multirow fronts with
    /// their ids routed in their own launch dispatch each routed tile's
    /// assignments in expert order (`moeFrontExpertOrderKernel`). Experimental,
    /// off: it measured no faster (the per-row cost is not repeated reads).
    /// Read once.
    public static let multirowExpertOrder: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_MOE_EXPERT_ORDER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var expertOrderOverride: Bool?
    /// Tests: the expert-order source was built (its routed lines matched).
    public static var hasExpertOrderKernel: Bool { moeFrontExpertOrderKernel != nil }

    private static func moeFront(
        x: MLXArray,
        gate: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        up: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        gateLogit: (
            weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
        ),
        routedGateUp: (
            weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
        ),
        indices: MLXArray,
        routerLogits: MLXArray?,
        topK: Int,
        rowsAdjacent: Bool = false,
        environment: [String: String]
    ) -> (
        swiglu: MLXArray, gateLogit: MLXArray, routed: MLXArray, ids: MLXArray?, scores: MLXArray?
    )? {
        lock.lock()
        let dead = disabled || !isEnabled(environment: environment)
        lock.unlock()
        if dead { return nil }
        guard var kernel = routerLogits == nil ? moeFrontKernel : moeFrontRoutedKernel
        else { return nil }
        let compute = MLX.DType.bfloat16
        guard x.dtype == compute, x.ndim >= 2,
            gate.weight.shape == up.weight.shape, gate.bits == up.bits,
            gate.groupSize == up.groupSize,
            [
                gate.scales, gate.biases, up.scales, up.biases, gateLogit.scales,
                gateLogit.biases, routedGateUp.scales, routedGateUp.biases,
            ]
            .allSatisfy({ $0.dtype == compute }),
            [gate.weight, up.weight, gateLogit.weight, routedGateUp.weight]
                .allSatisfy({ $0.dtype == .uint32 }),
            gate.weight.ndim == 2, gateLogit.weight.ndim == 2, routedGateUp.weight.ndim == 3,
            indices.dtype == .uint32
        else { return nil }
        let inputDim = x.dim(-1)
        let rows = x.size / inputDim
        let sharedN = gate.weight.dim(0)
        let logitN = gateLogit.weight.dim(0)
        let experts = routedGateUp.weight.dim(0)
        let routedRows = routedGateUp.weight.dim(1)
        let intermediate = routedRows / 2
        let rBits = routedGateUp.bits
        let rGroup = routedGateUp.groupSize
        // MLX `gather_qmv_fast`: N % 8 == 0 and K a multiple of its block
        // (512 values for 3/4/5-bit, 256 for 6/8-bit); 4-bit here.
        guard rows >= 1, rows <= maxTokens, topK >= 1, indices.size == rows * topK,
            rBits == 4, [32, 64, 128].contains(rGroup), routedRows % 2 == 0,
            routedRows % blockN == 0, intermediate % blockN == 0, inputDim % 512 == 0,
            routedGateUp.weight.dim(2) == inputDim * rBits / 32,
            routedGateUp.scales.shape == [experts, routedRows, inputDim / rGroup],
            routedGateUp.biases.shape == routedGateUp.scales.shape,
            gate.weight.dim(1) == inputDim * gate.bits / 32,
            gate.scales.shape == [sharedN, inputDim / gate.groupSize],
            gate.biases.shape == gate.scales.shape,
            up.scales.shape == gate.scales.shape, up.biases.shape == gate.scales.shape,
            gateLogit.weight.dim(1) == inputDim * gateLogit.bits / 32,
            gateLogit.scales.shape == [logitN, inputDim / gateLogit.groupSize],
            gateLogit.biases.shape == gateLogit.scales.shape, logitN <= blockN,
            matchesDecodeGeometry(
                tokens: rows, inputDim: inputDim, outputDim: sharedN, bits: gate.bits,
                groupSize: gate.groupSize),
            matchesDecodeGeometry(
                tokens: rows, inputDim: inputDim, outputDim: logitN, bits: gateLogit.bits,
                groupSize: gateLogit.groupSize)
        else { return nil }
        let leading = Array(x.shape.dropLast())
        // `frontSplit`: one 4-row quad a threadgroup, its gate and up rows
        // in the two SIMD groups.
        let split = frontSplitOverride ?? frontSplitEnabled
        let tileRows = split ? 4 : blockN
        let sharedTiles = (sharedN + tileRows - 1) / tileRows
        let routedTiles = intermediate / tileRows
        // Several requests' rows (`rowsAdjacent`): rows on grid y, tiles on z.
        let adjacentKernel = routerLogits == nil ? moeFrontRowsKernel : moeFrontRoutedRowsKernel
        let adjacent = rowsAdjacent && rows > 1 && adjacentKernel != nil
        if adjacent { kernel = adjacentKernel! }
        let expertOrder =
            adjacent && routerLogits == nil && (expertOrderOverride ?? multirowExpertOrder)
            && moeFrontExpertOrderKernel != nil
        if expertOrder { kernel = moeFrontExpertOrderKernel! }
        let band = multirowFrontBandOverride ?? multirowFrontBandInProcess
        if adjacent, !expertOrder, band > 0, band < routedTiles, routedTiles % band == 0,
            let banded = bandedFrontKernel(routerLogits: routerLogits != nil, band: band)
        {
            kernel = banded
        }
        let outputs = kernel(
            [
                x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
                gateLogit.weight, gateLogit.scales, gateLogit.biases,
                routedGateUp.weight, routedGateUp.scales, routedGateUp.biases,
                routerLogits ?? indices,
            ],
            template: [
                ("T", compute),
                ("BITS", gate.bits),
                ("GS", gate.groupSize),
                ("K_SIZE", inputDim),
                ("N_SIZE", sharedN),
                (
                    "PACKS_PER_THREAD",
                    packsPerThread(inputDim: inputDim, outputDim: sharedN, bits: gate.bits)
                ),
                ("BITS2", gateLogit.bits),
                ("GS2", gateLogit.groupSize),
                ("N2_SIZE", logitN),
                (
                    "PACKS_PER_THREAD2",
                    packsPerThread(inputDim: inputDim, outputDim: logitN, bits: gateLogit.bits)
                ),
                ("N_TILES", sharedTiles),
                ("SPLIT", split),
                ("PAIRED", split && (frontPairedOverride ?? frontPairedEnabled)),
                ("BITS_R", rBits),
                ("GS_R", rGroup),
                ("I_SIZE", intermediate),
                ("R_TILES", routedTiles),
                ("TOPK", topK),
                ("EARLY_RANKS", frontEarlyRanksOverride ?? frontEarlyRanks),
            ] + (expertOrder ? [("ROWS", rows)] : []),
            grid: adjacent
                ? (simdWidth, simdgroups * rows, sharedTiles + 1 + topK * routedTiles)
                : (simdWidth, simdgroups * (sharedTiles + 1 + topK * routedTiles), rows),
            threadGroup: (simdWidth, simdgroups, 1),
            outputShapes: [leading + [sharedN], leading + [logitN], [rows * topK, intermediate]]
                + (routerLogits == nil ? [] : [[rows, topK], [rows, topK]]),
            outputDTypes: [compute, compute, compute]
                + (routerLogits == nil ? [] : [.uint32, compute]))
        guard outputs.count == (routerLogits == nil ? 3 : 5) else { return nil }
        Qwen4ExpAffineQMVInvocation.recordNative()
        return (
            outputs[0], outputs[1], outputs[2],
            routerLogits == nil ? nil : outputs[3], routerLogits == nil ? nil : outputs[4]
        )
    }


    /// Places routed threadgroup `t` of the rows-adjacent MoE front on its
    /// `(slot, tile)` under band `band`: the first `band` tiles of every
    /// slot, then the next `band` (`Qwen4ExpExpertFrontLanes`' launch order).
    /// At `band == rTiles` this is the parent slot-major order. Mirrors the
    /// index lines `bandedFrontSource` writes into the kernel.
    static func multirowFrontBandPlacement(
        t: Int, topK: Int, rTiles: Int, band: Int
    ) -> (slot: Int, tile: Int) {
        let inBand = t % (band * topK)
        return (slot: inBand / band, tile: t / (band * topK) * band + inBand % band)
    }

    /// The front source with its routed tile indices placed in bands of
    /// `band` output tiles across all slots; nil unless the routed block and
    /// its paired-row index are found exactly once. Only the placed indices
    /// change: every routed threadgroup computes the same values it did at
    /// its parent `(slot, tile)`.
    static func bandedFrontSource(_ source: String, band: Int) -> String? {
        guard band > 0 else { return nil }
        let old = """
              const int t = int(n_tile) - N_TILES - 1;
              const int k = t / R_TILES;
              const int out_row = (t % R_TILES) * BN + (SPLIT ? 0 : int(sg) * 4);
              const int slot = int(b_idx) * TOPK + k;
            """
        let new = """
              const int t = int(n_tile) - N_TILES - 1;
              // Launch order: BAND row tiles of every slot, then the next BAND.
              const int in_band = t % (\(band) * TOPK);
              const int k = in_band / \(band);
              const int r_tile = t / (\(band) * TOPK) * \(band) + in_band % \(band);
              const int out_row = r_tile * BN + (SPLIT ? 0 : int(sg) * 4);
              const int slot = int(b_idx) * TOPK + k;
            """
        let pairOld = "const int pair_row = (t % R_TILES) * 4 + int(sg) * 2;"
        let pairNew = "const int pair_row = r_tile * 4 + int(sg) * 2;"
        guard source.components(separatedBy: old).count == 2,
            source.components(separatedBy: pairOld).count == 2
        else { return nil }
        return
            source
            .replacingOccurrences(of: old, with: new)
            .replacingOccurrences(of: pairOld, with: pairNew)
    }

    /// The full banded front kernel source (router folded or ids selected) for
    /// `band`; nil where the template does not carry the routed block once.
    static func bandedFrontKernelSource(routerLogits: Bool, band: Int) -> String? {
        let expert =
            routerLogits
            ? qwen4FrontRouteSource
            : "          const uint expert = idx[slot];"
        let base = qwen4MoEFrontSourceTemplate.replacingOccurrences(
            of: "/*EXPERT*/", with: expert)
        guard let banded = bandedFrontSource(base, band: band) else { return nil }
        // The rows-adjacent launch grid swaps tile to z and row to y; the
        // parent rows-adjacent kernels wrap the same template the same way.
        return qwen4RowsAdjacent(banded, tile: "n_tile")
    }

    private static let bandedFrontLock = NSLock()
    nonisolated(unsafe) private static var bandedFrontKernels = [String: MLXFast.MLXFastKernel]()

    /// The banded rows-adjacent front kernel, built lazily on the first launch
    /// with the switch on. The same template values, inputs, outputs, header
    /// and arithmetic as `moeFrontRowsKernel` / `moeFrontRoutedRowsKernel`;
    /// only the routed `(slot, tile)` placement comes from `bandedFrontSource`.
    private static func bandedFrontKernel(routerLogits: Bool, band: Int) -> MLXFast.MLXFastKernel? {
        let key = "\(routerLogits ? "routed" : "rows")-\(band)"
        bandedFrontLock.lock()
        defer { bandedFrontLock.unlock() }
        if let hit = bandedFrontKernels[key] { return hit }
        guard let source = bandedFrontKernelSource(routerLogits: routerLogits, band: band)
        else { return nil }
        let kernel = MLXFast.metalKernel(
            name: routerLogits
                ? "qwen4_moe_front_routed_rows_band\(band)"
                : "qwen4_moe_front_rows_band\(band)",
            inputNames: [
                "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
                "w_r", "s_r", "b_r", routerLogits ? "logits" : "idx",
            ],
            outputNames: routerLogits
                ? ["y", "yl", "yr", "ids_out", "scores_out"] : ["y", "yl", "yr"],
            source: source,
            header: qwen4AffineQMVHeader + qwen4SharedFrontHeader + qwen4StockQMVHeader,
            ensureRowContiguous: true)
        bandedFrontKernels[key] = kernel
        return kernel
    }

    public static func tryGather(
        x: MLXArray,
        indices: MLXArray,
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        bits: Int,
        groupSize: Int,
        maximumAssignments: Int? = nil,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> MLXArray? {
        lock.lock()
        let dead = disabled || !isEnabled(environment: environment)
        lock.unlock()
        if dead { return nil }
        guard let kernel = gatherQmvKernel else { return nil }
        guard weight.ndim == 3, scales.ndim == 3, biases.ndim == 3 else { return nil }
        let compute = scales.dtype
        guard compute == .bfloat16 || compute == .float16,
            biases.dtype == compute
        else { return nil }
        let xCompute = x.dtype == compute ? x : x.asType(compute)
        guard xCompute.ndim >= 2 else { return nil }
        let inputDim = xCompute.dim(-1)
        let outputDim = weight.dim(1)
        let experts = weight.dim(0)
        let assignments = xCompute.size / inputDim
        guard assignments >= 1, assignments <= (maximumAssignments ?? maxAssignments) else {
            return nil
        }
        guard
            matchesDecodeGeometry(
                tokens: 1, inputDim: inputDim, outputDim: outputDim, bits: bits,
                groupSize: groupSize)
        else { return nil }
        let packedK = inputDim * bits / 32
        let groups = inputDim / groupSize
        guard weight.dtype == .uint32,
            weight.dim(2) == packedK,
            scales.dim(0) == experts, scales.dim(1) == outputDim, scales.dim(2) == groups,
            biases.shape == scales.shape,
            indices.size == assignments
        else { return nil }

        let leading = Array(xCompute.shape.dropLast())
        // Row-contiguous x and indices are read as flat rows and the output
        // is declared with the caller's leading shape: no reshape nodes.
        let idx = indices.dtype == .uint32 ? indices : indices.asType(.uint32)
        let nTiles = (outputDim + blockN - 1) / blockN
        let outputs = kernel(
            [xCompute, idx, weight, scales, biases],
            template: [
                ("T", compute),
                ("BITS", bits),
                ("GS", groupSize),
                ("K_SIZE", inputDim),
                ("N_SIZE", outputDim),
                (
                    "PACKS_PER_THREAD",
                    Self.packsPerThread(inputDim: inputDim, outputDim: outputDim, bits: bits)
                ),
            ],
            grid: (simdWidth, simdgroups * nTiles, assignments),
            threadGroup: (simdWidth, simdgroups, 1),
            outputShapes: [leading + [outputDim]],
            outputDTypes: [compute])
        guard var y = outputs.first else { return nil }
        y = Qwen4ExpActivation.nativeOutput(y, matching: x, compute: compute)
        Qwen4ExpAffineQMVInvocation.recordGatherNative()
        return y
    }
}

private let qmvKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv",
    inputNames: ["x", "w", "scales", "biases"],
    outputNames: ["y"],
    source: qwen4AffineQMVSource,
    header: qwen4AffineQMVHeader,
    ensureRowContiguous: true)

/// `qmvKernel` for long rows with each 4-row quad's lane chains split across
/// four SIMD groups (`Qwen4ExpAffineQMV.kSplit`): one 8-row tile per
/// 256-thread threadgroup.
private let qmvSplitKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_ks",
    inputNames: ["x", "w", "scales", "biases"],
    outputNames: ["y"],
    source: qwen4AffineQMVSplitSource,
    header: ThreadgroupScratch.metalSource + qwen4AffineQMVHeader,
    ensureRowContiguous: true)

/// `qmvSplitKernel` with the window row on the threadgroup x axis
/// (`Qwen4ExpAffineQMV.splitWindow`): the K-split source with exactly its
/// row index read changed.
private let qmvSplitTokenMinorKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_ks_tm",
    inputNames: ["x", "w", "scales", "biases"],
    outputNames: ["y"],
    source: qwen4AffineQMVSplitTokenMinorSource,
    header: ThreadgroupScratch.metalSource + qwen4AffineQMVHeader,
    ensureRowContiguous: true)

let qwen4AffineQMVSplitTokenMinorSource: String = {
    let tokenMajor = "uint b_idx = threadgroup_position_in_grid.z;"
    precondition(
        qwen4AffineQMVSplitSource.components(separatedBy: tokenMajor).count == 2,
        "Qwen4 K-split QMV source must read its row index exactly once")
    return qwen4AffineQMVSplitSource.replacingOccurrences(
        of: tokenMajor, with: "uint b_idx = threadgroup_position_in_grid.x;")
}()

/// Test access to the dense and K-split kernels (same inputs and template).
enum Qwen4ExpAffineQMVKernels {
    static var dense: MLXFast.MLXFastKernel? { qmvKernel }
    static var split: MLXFast.MLXFastKernel? { qmvSplitKernel }
}

/// `qwen4AffineQMVSource` with the per-lane block chain of each 4-row quad
/// split: SIMD group (rq, kq) computes blocks [kq·NB/4, (kq+1)·NB/4) of quad
/// rq. Every block's `qmv_qdot` is the same value wherever it is computed,
/// so SIMD group kq = 0 adds its own blocks in order and then the others'
/// staged values in block order: the stock chain `((0 + q0) + q1) + ...`.
/// Then the same `simd_sum` and rounding. Whole blocks and whole 8-row
/// tiles only.
let qwen4AffineQMVSplitSource = """
    constexpr int PF = qmv_pack_factor<BITS>();
    constexpr int BP = qmv_bytes_per_pack<BITS>();
    constexpr int PPT = PACKS_PER_THREAD;
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int BN = 8;
    constexpr int NB = K_SIZE / BLOCK;
    constexpr int NQ = NB / 4;
    alignas(16) threadgroup float staged[2 * 4 * (NB - NQ) * 32];
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sgi = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    const int rq = int(sgi) / 4;
    const int kq = int(sgi) % 4;
    int out_row = int(n_tile) * BN + rq * 4;
    int in_vec_size_w = K_SIZE * BP / PF;
    int in_vec_size_g = K_SIZE / GS;
    const device T* x_row = x + int(b_idx) * K_SIZE;
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float xv[VPT];
    for (int b = kq * NQ; b < (kq + 1) * NQ; ++b) {
      const int k = b * BLOCK;
      const device uint8_t* ws = (const device uint8_t*)w
          + out_row * in_vec_size_w + int(lane) * PPT * BP + k * BP / PF;
      auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP + k / GS;
      auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP + k / GS;
      const device T* xp = x_row + int(lane) * VPT + k;
      float sum = qmv_load_vector<T, VPT, BITS>(xp, xv);
      for (int row = 0; row < 4; ++row) {
        if (kq == 0) {
          result[row] += qmv_qdot<VPT, BITS>(
              ws + row * in_vec_size_w, xv,
              float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
        } else {
          staged[((rq * 4 + row) * (NB - NQ) + (b - NQ)) * 32 + int(lane)] =
              qmv_qdot<VPT, BITS>(
                  ws + row * in_vec_size_w, xv,
                  float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kq == 0) {
      for (int row = 0; row < 4; ++row) {
        for (int b = NQ; b < NB; ++b) {
          result[row] += staged[((rq * 4 + row) * (NB - NQ) + (b - NQ)) * 32 + int(lane)];
        }
        int n = out_row + row;
        float r = simd_sum(result[row]);
        if (lane == 0) {
          y[int(b_idx) * N_SIZE + n] = T(r);
        }
      }
    }
    // The dispatch is 8 SIMD groups: 2 quads by 4 K quarters.
    threadgroup_clear(sgi * 32 + lane, 256u, staged);
    """

/// `qwen4AffineQMVSplitSource` over several rows: the shared-weight multirow
/// variant of the K-split QMV (`Qwen4ExpAffineQMV.sharedKsplit`). One
/// 128-thread threadgroup per 2 output rows: SIMD group kq = 0..3 walks the
/// K blocks [kq*NQ, (kq+1)*NQ), unpacks each weight pack once per block and
/// applies it to every input row of the call, keeping the K-split kernel's
/// per-block and staged-add order for each row. Selected only by
/// `Qwen4ExpAffineQMV.sharedKsplitGeometry` with a bit-exact self-check.
private let qmvSharedKsplitKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_ks_shared",
    inputNames: ["x", "w", "scales", "biases"],
    outputNames: ["y"],
    source: qwen4AffineQMVSharedSource,
    header: qwen4AffineQMVHeader + qwen4AffineQMVMultiTokenHeader,
    ensureRowContiguous: true)

let qwen4AffineQMVSharedSource = """
    constexpr int PF = qmv_pack_factor<BITS>();
    constexpr int BP = qmv_bytes_per_pack<BITS>();
    constexpr int PPT = PACKS_PER_THREAD;
    constexpr int VPT = PF * PPT;
    constexpr int WPT = qmv_unpacked_count<VPT, BITS>();
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int NB = K_SIZE / BLOCK;
    constexpr int NQ = NB / 4;
    constexpr int OR = 2;
    constexpr int ROWS_HERE = ROWS;
    alignas(16) threadgroup float staged[ROWS_HERE * OR * (NB - NQ) * 32];
    uint n_tile = threadgroup_position_in_grid.y;
    uint kq = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    const int out_row = int(n_tile) * OR;
    int in_vec_size_w = K_SIZE * BP / PF;
    int in_vec_size_g = K_SIZE / GS;
    const device uint8_t* ws_base = (const device uint8_t*)w
        + out_row * in_vec_size_w + int(lane) * PPT * BP;
    auto sc_base = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    auto bs_base = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    float result[ROWS_HERE][OR];
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < ROWS_HERE; ++s) {
      _Pragma("clang loop unroll(full)")
      for (int row = 0; row < OR; ++row) result[s][row] = 0.0f;
    }
    float xv[VPT];
    float wf[OR][WPT];
    float sr[OR];
    float br[OR];
    for (int b = int(kq) * NQ; b < (int(kq) + 1) * NQ; ++b) {
      const int k = b * BLOCK;
      const device uint8_t* ws = ws_base + b * BLOCK * BP / PF;
      auto sc = sc_base + b * BLOCK / GS;
      auto bs = bs_base + b * BLOCK / GS;
      _Pragma("clang loop unroll(full)")
      for (int row = 0; row < OR; ++row) {
        qmv_unpack<VPT, BITS>(ws + row * in_vec_size_w, wf[row]);
        sr[row] = float(sc[row * in_vec_size_g]);
        br[row] = float(bs[row * in_vec_size_g]);
      }
      _Pragma("clang loop unroll(full)")
      for (int s = 0; s < ROWS_HERE; ++s) {
        const device T* xp = x + s * K_SIZE + k + int(lane) * VPT;
        float sum = qmv_load_vector<T, VPT, BITS>(xp, xv);
        _Pragma("clang loop unroll(full)")
        for (int row = 0; row < OR; ++row) {
          float q = qmv_qdot_unpacked<VPT, BITS>(wf[row], xv, sr[row], br[row], sum);
          if (kq == 0) {
            result[s][row] += q;
          } else {
            staged[((s * OR + row) * (NB - NQ) + (b - NQ)) * 32 + int(lane)] = q;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kq == 0) {
      _Pragma("clang loop unroll(full)")
      for (int s = 0; s < ROWS_HERE; ++s) {
        _Pragma("clang loop unroll(full)")
        for (int row = 0; row < OR; ++row) {
          float r = result[s][row];
          for (int b = NQ; b < NB; ++b) {
            r += staged[((s * OR + row) * (NB - NQ) + (b - NQ)) * 32 + int(lane)];
          }
          float total = simd_sum(r);
          if (lane == 0) {
            y[s * N_SIZE + out_row + row] = T(total);
          }
        }
      }
    }
    \(KernelScratch.clear("staged"))
    """

/// `qmvKernel` with the token index on the threadgroup x axis (fastest) and
/// the output tile on y. The source is the token-major source with exactly
/// that one index read changed.
private let qmvTokenMinorKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_tm",
    inputNames: ["x", "w", "scales", "biases"],
    outputNames: ["y"],
    source: qwen4AffineQMVTokenMinorSource,
    header: qwen4AffineQMVHeader,
    ensureRowContiguous: true)

let qwen4AffineQMVTokenMinorSource: String = {
    let tokenMajor = "uint b_idx = threadgroup_position_in_grid.z;"
    precondition(
        qwen4AffineQMVSource.components(separatedBy: tokenMajor).count == 2,
        "Qwen4 QMV source must read its token index exactly once")
    return qwen4AffineQMVSource.replacingOccurrences(
        of: tokenMajor, with: "uint b_idx = threadgroup_position_in_grid.x;")
}()

/// `qmvKernel` with a window's tokens grouped in one threadgroup per output
/// tile (`Qwen4ExpAffineQMV.tokenGrouped`). The source is the token-major
/// source with exactly its token and simdgroup index reads changed.
private let qmvTokenGroupedKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_tg",
    inputNames: ["x", "w", "scales", "biases"],
    outputNames: ["y"],
    source: qwen4AffineQMVTokenGroupedSource,
    header: qwen4AffineQMVHeader,
    ensureRowContiguous: true)

let qwen4AffineQMVTokenGroupedSource: String = {
    let tokenMajor = "uint b_idx = threadgroup_position_in_grid.z;"
    let simdgroup = "uint sg = simdgroup_index_in_threadgroup;"
    precondition(
        qwen4AffineQMVSource.components(separatedBy: tokenMajor).count == 2
            && qwen4AffineQMVSource.components(separatedBy: simdgroup).count == 2,
        "Qwen4 QMV source must read its token and simdgroup indices exactly once")
    return
        qwen4AffineQMVSource
        .replacingOccurrences(
            of: tokenMajor, with: "uint b_idx = simdgroup_index_in_threadgroup / 2;"
        )
        .replacingOccurrences(of: simdgroup, with: "uint sg = simdgroup_index_in_threadgroup % 2;")
}()

/// `qmvKernel` over a whole window per simdgroup (`Qwen4ExpAffineQMV.multiToken`).
private let qmvMultiTokenKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_mt",
    inputNames: ["x", "w", "scales", "biases", "tokens"],
    outputNames: ["y"],
    source: qwen4AffineQMVMultiTokenSource,
    header: qwen4AffineQMVHeader + qwen4AffineQMVMultiTokenHeader,
    ensureRowContiguous: true)

/// `qmv_qdot` split in two: `qmv_unpack` converts one pack run of a weight
/// row to floats, and `qmv_qdot_unpacked` is `qmv_qdot`'s accumulation with
/// each `(pack & mask)` operand replaced by its converted float, statement
/// for statement and operand for operand.
let qwen4AffineQMVMultiTokenHeader = """

    template <int N, int bits>
    inline void qmv_unpack(const device uint8_t* w, thread float* wf) {
        if (bits == 4) {
            const device uint16_t* ws = (const device uint16_t*)w;
            for (int i = 0; i < N / 4; ++i) {
                wf[4 * i] = ws[i] & 0x000f;
                wf[4 * i + 1] = ws[i] & 0x00f0;
                wf[4 * i + 2] = ws[i] & 0x0f00;
                wf[4 * i + 3] = ws[i] & 0xf000;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                const device uint8_t* wb = w + 5 * i;
                thread float* w12 = wf + 12 * i;
                w12[0] = wb[0] & 0x1f;
                w12[1] = wb[0] & 0xe0;
                w12[2] = wb[1] & 0x3;
                w12[3] = wb[1] & 0x7c;
                w12[4] = wb[1] & 0x80;
                w12[5] = wb[2] & 0xf;
                w12[6] = wb[2] & 0xf0;
                w12[7] = wb[3] & 0x1;
                w12[8] = wb[3] & 0x3e;
                w12[9] = wb[3] & 0xc0;
                w12[10] = wb[4] & 0x7;
                w12[11] = wb[4] & 0xf8;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const device uint8_t* wb = w + 3 * i;
                thread float* w6 = wf + 6 * i;
                w6[0] = wb[0] & 0x3f;
                w6[1] = wb[0] & 0xc0;
                w6[2] = wb[1] & 0x0f;
                w6[3] = wb[1] & 0xf0;
                w6[4] = wb[2] & 0x03;
                w6[5] = wb[2] & 0xfc;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) wf[i] = w[i];
        }
    }

    /// Floats `qmv_unpack` writes for N values.
    template <int N, int bits>
    inline constexpr int qmv_unpacked_count() {
        return bits == 5 ? N / 8 * 12 : (bits == 6 ? N / 4 * 6 : N);
    }

    template <int N, int bits>
    inline float qmv_qdot_unpacked(
        const thread float* wf,
        const thread float* xt,
        float scale,
        float bias,
        float sum) {
        float accum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N / 4; ++i) {
                accum +=
                    (xt[4 * i] * wf[4 * i]
                     + xt[4 * i + 1] * wf[4 * i + 1]
                     + xt[4 * i + 2] * wf[4 * i + 2]
                     + xt[4 * i + 3] * wf[4 * i + 3]);
            }
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                const thread float* x8 = xt + 8 * i;
                const thread float* w12 = wf + 12 * i;
                accum += w12[0] * x8[0];
                accum += w12[1] * x8[1];
                accum += w12[2] * (x8[1] * 256.0f);
                accum += w12[3] * x8[2];
                accum += w12[4] * x8[3];
                accum += w12[5] * (x8[3] * 256.0f);
                accum += w12[6] * x8[4];
                accum += w12[7] * (x8[4] * 256.0f);
                accum += w12[8] * x8[5];
                accum += w12[9] * x8[6];
                accum += w12[10] * (x8[6] * 256.0f);
                accum += w12[11] * x8[7];
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const thread float* x4 = xt + 4 * i;
                const thread float* w6 = wf + 6 * i;
                accum += w6[0] * x4[0];
                accum += w6[1] * x4[1];
                accum += w6[2] * (x4[1] * 256.0f);
                accum += w6[3] * x4[2];
                accum += w6[4] * (x4[2] * 256.0f);
                accum += w6[5] * x4[3];
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) accum += xt[i] * wf[i];
        }
        return scale * accum + sum * bias;
    }
    """

private let qwen4AffineQMVMultiTokenSource = """
    constexpr int PF = qmv_pack_factor<BITS>();
    constexpr int BP = qmv_bytes_per_pack<BITS>();
    constexpr int PPT = PACKS_PER_THREAD;
    constexpr int VPT = PF * PPT;
    constexpr int WPT = qmv_unpacked_count<VPT, BITS>();
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int R = ROWS;
    constexpr int BN = 2 * R;
    constexpr int TOKENS_CAP = MAX_TOKENS;
    uint n_tile = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    const int token_count = tokens;

    int out_row = int(n_tile) * BN + int(sg) * R;
    if (out_row >= N_SIZE) {
      return;
    }
    // Every loop below has a compile-time trip count (TOKENS_CAP, R) and a
    // uniform predicate instead of an early exit, so the window unrolls and
    // its accumulators stay in registers. Each row's and token's arithmetic
    // is the one-token kernel's.
    const int rows_here = min(R, N_SIZE - out_row);
    int in_vec_size_w = K_SIZE * BP / PF;
    int in_vec_size_g = K_SIZE / GS;
    const device uint8_t* ws = (const device uint8_t*)w
        + out_row * in_vec_size_w + int(lane) * PPT * BP;
    auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    float result[TOKENS_CAP][R];
    #pragma unroll
    for (int t = 0; t < TOKENS_CAP; ++t) {
      #pragma unroll
      for (int row = 0; row < R; ++row) result[t][row] = 0.0f;
    }
    float xv[VPT];
    float wf[R][WPT];
    float row_scale[R];
    float row_bias[R];
    int k = 0;
    for (; k + BLOCK <= K_SIZE; k += BLOCK) {
      #pragma unroll
      for (int row = 0; row < R; ++row) {
        if (row < rows_here) {
          qmv_unpack<VPT, BITS>(ws + row * in_vec_size_w, wf[row]);
          row_scale[row] = float(sc[row * in_vec_size_g]);
          row_bias[row] = float(bs[row * in_vec_size_g]);
        }
      }
      #pragma unroll
      for (int t = 0; t < TOKENS_CAP; ++t) {
        if (t < token_count) {
          const device T* xp = x + t * K_SIZE + k + int(lane) * VPT;
          float sum = qmv_load_vector<T, VPT, BITS>(xp, xv);
          #pragma unroll
          for (int row = 0; row < R; ++row) {
            if (row < rows_here) {
              result[t][row] += qmv_qdot_unpacked<VPT, BITS>(
                  wf[row], xv, row_scale[row], row_bias[row], sum);
            }
          }
        }
      }
      ws += BLOCK * BP / PF;
      sc += BLOCK / GS;
      bs += BLOCK / GS;
    }
    if (k < K_SIZE) {
      const int col = k + int(lane) * VPT;
      if (col < K_SIZE) {
        #pragma unroll
        for (int row = 0; row < R; ++row) {
          if (row < rows_here) {
            qmv_unpack<VPT, BITS>(ws + row * in_vec_size_w, wf[row]);
            row_scale[row] = float(sc[row * in_vec_size_g]);
            row_bias[row] = float(bs[row * in_vec_size_g]);
          }
        }
        #pragma unroll
        for (int t = 0; t < TOKENS_CAP; ++t) {
          if (t < token_count) {
            float sum = qmv_load_vector_bounded<T, VPT, BITS>(x + t * K_SIZE, col, K_SIZE, xv);
            #pragma unroll
            for (int row = 0; row < R; ++row) {
              if (row < rows_here) {
                result[t][row] += qmv_qdot_unpacked<VPT, BITS>(
                    wf[row], xv, row_scale[row], row_bias[row], sum);
              }
            }
          }
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < TOKENS_CAP; ++t) {
      if (t < token_count) {
        #pragma unroll
        for (int row = 0; row < R; ++row) {
          int n = out_row + row;
          float r = simd_sum(result[t][row]);
          if (lane == 0 && n < N_SIZE) {
            y[t * N_SIZE + n] = T(r);
          }
        }
      }
    }
    """

/// `qwen4AffineQMVSource` with the grid axes swapped: rows on y, output
/// tiles on z. The per-vector arithmetic is the same source text.
private let qmvRowsKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_rows",
    inputNames: ["x", "w", "scales", "biases"],
    outputNames: ["y"],
    source:
        qwen4AffineQMVSource
        .replacingOccurrences(
            of: "uint n_tile = threadgroup_position_in_grid.y;",
            with: "uint n_tile = threadgroup_position_in_grid.z;"
        )
        .replacingOccurrences(
            of: "uint b_idx = threadgroup_position_in_grid.z;",
            with: "uint b_idx = threadgroup_position_in_grid.y;"),
    header: qwen4AffineQMVHeader,
    ensureRowContiguous: true)

private let gatherQmvKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_gather_qmv",
    inputNames: ["x", "indices", "w", "scales", "biases"],
    outputNames: ["y"],
    source: qwen4GatherQMVSource,
    header: qwen4AffineQMVHeader,
    ensureRowContiguous: true)

private let sharedFrontKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_shared_front",
    inputNames: ["x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l"],
    outputNames: ["y", "yl"],
    source: qwen4SharedFrontSource,
    header: qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

// This MLX's `qmv_fast_impl` row loop (packs_per_thread 2, float
// `load_vector` sums, `qdot`), the stock `gather_qmv_fast` arithmetic.
private let qwen4StockQMVHeader = """

    template <typename T, int N, int bits>
    inline float stock_load_vector(const device T* x, thread float* xt) {
      float sum = 0.0f;
      if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
          sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
          xt[i] = x[i];
          xt[i + 1] = x[i + 1] / 16.0f;
          xt[i + 2] = x[i + 2] / 256.0f;
          xt[i + 3] = x[i + 3] / 4096.0f;
        }
      } else if (bits == 8) {
        for (int i = 0; i < N; i++) {
          sum += x[i];
          xt[i] = x[i];
        }
      }
      return sum;
    }

    template <typename T, int BITS, int GS, int K, int N>
    inline void stock_qmv_fast_rows(
        const device T* x_row, const device uint32_t* w, const device T* scales,
        const device T* biases, int out_row, uint lane, thread float* result) {
      constexpr int PPT = 2;
      constexpr int PF = qmv_pack_factor<BITS>();
      constexpr int BP = qmv_bytes_per_pack<BITS>();
      constexpr int VPT = PF * PPT;
      constexpr int BLOCK = VPT * 32;
      constexpr int SCALE_STEP = GS / VPT;
      const int in_vec_size_w = K * BP / PF;
      const int in_vec_size_g = K / GS;
      const device uint8_t* ws = (const device uint8_t*)w
          + out_row * in_vec_size_w + int(lane) * PPT * BP;
      const device T* sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
      const device T* bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
      const device T* xp = x_row + int(lane) * VPT;
      float xv[VPT];
      for (int k = 0; k < K; k += BLOCK) {
        float sum = stock_load_vector<T, VPT, BITS>(xp, xv);
        for (int row = 0; row < 4; row++) {
          const device uint8_t* wl = ws + row * in_vec_size_w;
          float s = sc[row * in_vec_size_g];
          float b = bs[row * in_vec_size_g];
          result[row] += qmv_qdot<VPT, BITS>(wl, xv, s, b, sum);
        }
        ws += BLOCK * BP / PF;
        sc += BLOCK / GS;
        bs += BLOCK / GS;
        xp += BLOCK;
      }
    }

    // `stock_qmv_fast_rows` over rows out_row, out_row + 1 (results 0, 1)
    // and UP + out_row, UP + out_row + 1 (results 2, 3) of one bank: an
    // expert's two gate rows and their two up rows share every x load. Each
    // row's arithmetic is `stock_qmv_fast_rows`'.
    template <typename T, int BITS, int GS, int K, int UP>
    inline void stock_qmv_fast_rows_gate_up(
        const device T* x_row, const device uint32_t* w, const device T* scales,
        const device T* biases, int out_row, uint lane, thread float* result) {
      constexpr int PPT = 2;
      constexpr int PF = qmv_pack_factor<BITS>();
      constexpr int BP = qmv_bytes_per_pack<BITS>();
      constexpr int VPT = PF * PPT;
      constexpr int BLOCK = VPT * 32;
      constexpr int SCALE_STEP = GS / VPT;
      const int in_vec_size_w = K * BP / PF;
      const int in_vec_size_g = K / GS;
      const device uint8_t* ws = (const device uint8_t*)w
          + out_row * in_vec_size_w + int(lane) * PPT * BP;
      const device T* sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
      const device T* bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
      const device T* xp = x_row + int(lane) * VPT;
      float xv[VPT];
      for (int k = 0; k < K; k += BLOCK) {
        float sum = stock_load_vector<T, VPT, BITS>(xp, xv);
        for (int row = 0; row < 4; row++) {
          const int rr = row < 2 ? row : UP + row - 2;
          const device uint8_t* wl = ws + rr * in_vec_size_w;
          float s = sc[rr * in_vec_size_g];
          float b = bs[rr * in_vec_size_g];
          result[row] += qmv_qdot<VPT, BITS>(wl, xv, s, b, sum);
        }
        ws += BLOCK * BP / PF;
        sc += BLOCK / GS;
        bs += BLOCK / GS;
        xp += BLOCK;
      }
    }
    """

let qwen4MoEFrontSourceTemplate = """
    // SPLIT: one 4-row quad a threadgroup, SIMD group 0 its gate rows and
    // SIMD group 1 its up rows (the up values meet the gate's in
    // threadgroup memory); else two quads a threadgroup, each SIMD group
    // both projections of its quad.
    constexpr int BN = SPLIT ? 4 : 8;
    alignas(16) threadgroup T split_up[4];
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    const device T* x_row = x + int(b_idx) * K_SIZE;
    if (int(n_tile) < N_TILES) {
      int out_row = int(n_tile) * BN + (SPLIT ? 0 : int(sg) * 4);
      // With SPLIT both SIMD groups share out_row, so the barrier stays uniform.
      if (out_row < N_SIZE) {
        float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!SPLIT || sg == 0) {
          qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N_SIZE>(
              x_row, w_g, s_g, b_g, out_row, lane, gate);
        }
        if (!SPLIT || sg == 1) {
          qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N_SIZE>(
              x_row, w_u, s_u, b_u, out_row, lane, up);
        }
        if (SPLIT) {
          if (sg == 1) {
            for (int row = 0; row < 4; ++row) {
              T u = T(simd_sum(up[row]));
              if (lane == 0) {
                split_up[row] = u;
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!SPLIT || sg == 0) {
          for (int row = 0; row < 4; ++row) {
            int n = out_row + row;
            T g = T(simd_sum(gate[row]));
            T u;
            if (SPLIT) {
              u = split_up[row];
            } else {
              u = T(simd_sum(up[row]));
            }
            if (lane == 0 && n < N_SIZE) {
              const T s = Qwen4SharedSigmoid()(g);
              const T a = g * s;
              y[int(b_idx) * N_SIZE + n] = a * u;
            }
          }
          if (SPLIT) {
            // Owned exit wipe: SIMD group 1 last touched split_up before the barrier
            // above; SIMD group 0 has now read every row, so its lanes 0...3 zero it.
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 4) {
              \(KernelScratch.owned("split_up", at: "lane", as: "T"))
            }
          }
        }
      }
    } else if (int(n_tile) == N_TILES) {
      int out_row = int(sg) * 4;
      if (out_row < N2_SIZE) {
        float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        qwen4_qmv_rows<T, BITS2, GS2, PACKS_PER_THREAD2, K_SIZE, N2_SIZE>(
            x_row, w_l, s_l, b_l, out_row, lane, logit);
        for (int row = 0; row < 4; ++row) {
          int n = out_row + row;
          float r = simd_sum(logit[row]);
          if (lane == 0 && n < N2_SIZE) {
            yl[int(b_idx) * N2_SIZE + n] = T(r);
          }
        }
      }
    } else {
      const int t = int(n_tile) - N_TILES - 1;
      const int k = t / R_TILES;
      const int out_row = (t % R_TILES) * BN + (SPLIT ? 0 : int(sg) * 4);
      const int slot = int(b_idx) * TOPK + k;
    /*EXPERT*/
      constexpr int PF_R = qmv_pack_factor<BITS_R>();
      constexpr int BP_R = qmv_bytes_per_pack<BITS_R>();
      const size_t row_w = size_t(K_SIZE * BP_R / PF_R);
      const size_t row_g = size_t(K_SIZE / GS_R);
      const size_t expert_rows = size_t(2 * I_SIZE);
      const device uint32_t* we = (const device uint32_t*)(
          (const device uint8_t*)w_r + size_t(expert) * expert_rows * row_w);
      const device T* se = s_r + size_t(expert) * expert_rows * row_g;
      const device T* be = b_r + size_t(expert) * expert_rows * row_g;
      if (PAIRED) {
        // Two gate and the two matching up rows a SIMD group, sharing
        // the x loads; no exchange between SIMD groups.
        const int pair_row = (t % R_TILES) * 4 + int(sg) * 2;
        float gu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        stock_qmv_fast_rows_gate_up<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
            x_row, we, se, be, pair_row, lane, gu);
        for (int row = 0; row < 2; ++row) {
          T g = T(simd_sum(gu[row]));
          T u = T(simd_sum(gu[2 + row]));
          if (lane == 0) {
            const T s = Qwen4SharedSigmoid()(g);
            const T a = g * s;
            yr[size_t(slot) * I_SIZE + pair_row + row] = a * u;
          }
        }
      } else {
        float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!SPLIT || sg == 0) {
          stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
              x_row, we, se, be, out_row, lane, gate);
        }
        if (!SPLIT || sg == 1) {
          stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
              x_row, (const device uint32_t*)((const device uint8_t*)we + size_t(I_SIZE) * row_w),
              se + size_t(I_SIZE) * row_g, be + size_t(I_SIZE) * row_g, out_row, lane, up);
        }
        if (SPLIT) {
          if (sg == 1) {
            for (int row = 0; row < 4; ++row) {
              T u = T(simd_sum(up[row]));
              if (lane == 0) {
                split_up[row] = u;
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!SPLIT || sg == 0) {
          for (int row = 0; row < 4; ++row) {
            T g = T(simd_sum(gate[row]));
            T u;
            if (SPLIT) {
              u = split_up[row];
            } else {
              u = T(simd_sum(up[row]));
            }
            if (lane == 0) {
              const T s = Qwen4SharedSigmoid()(g);
              const T a = g * s;
              yr[size_t(slot) * I_SIZE + out_row + row] = a * u;
            }
          }
          if (SPLIT) {
            // Owned exit wipe: SIMD group 1 last touched split_up before the barrier
            // above; SIMD group 0 has now read every row, so its lanes 0...3 zero it.
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 4) {
              \(KernelScratch.owned("split_up", at: "lane", as: "T"))
            }
          }
        }
      }
    }
    """

private let moeFrontKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_front",
    inputNames: [
        "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
        "w_r", "s_r", "b_r", "idx",
    ],
    outputNames: ["y", "yl", "yr"],
    source: qwen4MoEFrontSourceTemplate.replacingOccurrences(
        of: "/*EXPERT*/", with: "          const uint expert = idx[slot];"),
    header: ThreadgroupScratch.metalSource + qwen4AffineQMVHeader + qwen4SharedFrontHeader
        + qwen4StockQMVHeader,
    ensureRowContiguous: true)

// The E256/K8 router's precise softmax and top-8 (`Qwen4ExpFusedRouter`'s
// arithmetic: 64 threads, MLX's block_softmax_precise, the row-owned
// selection order and BF16 scores), recomputed by every routed threadgroup
// of the front launch for its token row. The first routed threadgroup of a
// row also writes the row's ids and scores for the tail launch.
let qwen4FrontRouteSource = """
              // MLX's block_softmax_precise of the 256-wide row runs on 64
              // threads (two SIMD groups, four values a thread). Each SIMD group
              // here plays both: lane l holds thread l's values (v0) and thread
              // 32 + l's (v1), so every simd_max / simd_sum sees MLX's values in
              // its lane order, and the two partials meet in lanes 0 and 1 as in
              // MLX's threadgroup step. No barrier, no threadgroup memory.
              uint route_ids[8];
              bfloat route_scores[8];
              {
                float v0[4];
                float v1[4];
                const device T* in = logits + size_t(b_idx) * 256;
                for (int i = 0; i < 4; i++) {
                  v0[i] = float(in[int(lane) * 4 + i]);
                  v1[i] = float(in[(32 + int(lane)) * 4 + i]);
                }
                float m0 = -metal::numeric_limits<float>::max();
                float m1 = -metal::numeric_limits<float>::max();
                for (int i = 0; i < 4; i++) {
                  m0 = (m0 < v0[i]) ? v0[i] : m0;
                  m1 = (m1 < v1[i]) ? v1[i] : m1;
                }
                m0 = simd_max(m0);
                m1 = simd_max(m1);
                const float maxval = simd_max(
                    lane == 0 ? m0 : (lane == 1 ? m1 : -metal::numeric_limits<float>::infinity()));
                float n0 = 0;
                float n1 = 0;
                for (int i = 0; i < 4; i++) {
                  float e0 = metal::fast::exp(v0[i] - maxval);
                  v0[i] = e0;
                  n0 += e0;
                  float e1 = metal::fast::exp(v1[i] - maxval);
                  v1[i] = e1;
                  n1 += e1;
                }
                n0 = simd_sum(n0);
                n1 = simd_sum(n1);
                const float normalizer = 1 / simd_sum(lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));
                // Packed keys (see the fused router): probability bits with the
                // expert index, plus one; one simd_max a rank.
                uint keys[8];
                for (int i = 0; i < 4; i++) {
                  const float p0 = float(bfloat(v0[i] * normalizer));
                  const float p1 = float(bfloat(v1[i] * normalizer));
                  keys[i] = (as_type<uint>(p0) | uint(int(lane) * 4 + i)) + 1u;
                  keys[4 + i] = (as_type<uint>(p1) | uint((32 + int(lane)) * 4 + i)) + 1u;
                }
                float merged_probabilities[8];
                int merged_indices[8];
                // Slot k's expert is rank 7 - k (`route_ids` is the reversed rank
                // order), so a routed SIMD group stops after that rank
                // (EARLY_RANKS); the first slot's, which writes the row's ids and
                // scores, runs all eight. The same keys and steps either way.
                const int ranks = EARLY_RANKS ? 8 - k : 8;
                for (int rank = 0; rank < ranks; ++rank) {
                  uint best = 0u;
                  for (int j = 0; j < 8; ++j) {
                    best = keys[j] > best ? keys[j] : best;
                  }
                  const uint winner = simd_max(best);
                  const uint w = winner - 1u;
                  merged_probabilities[rank] = as_type<float>(w & 0xFFFF0000u);
                  merged_indices[rank] = int(w & 0xFFFFu);
                  for (int j = 0; j < 8; ++j) {
                    if (keys[j] == winner) { keys[j] = 0u; }
                  }
                }
                if (ranks == 8) {
                  bfloat rounded_denominator = bfloat(0.0f);
                  for (int output = 0; output < 8; ++output) {
                    rounded_denominator = bfloat(
                        float(rounded_denominator) + merged_probabilities[8 - 1 - output]);
                  }
                  for (int output = 0; output < 8; ++output) {
                    int source = 8 - 1 - output;
                    route_ids[output] = uint(merged_indices[source]);
                    route_scores[output] = bfloat(
                        merged_probabilities[source] / float(rounded_denominator));
                  }
                } else {
                  route_ids[k] = uint(merged_indices[8 - 1 - k]);
                }
              }
              const uint expert = route_ids[k];
              if (t == 0 && sg == 0 && lane < 8) {
                for (int output = 0; output < 8; ++output) {
                  if (int(lane) == output) {
                    ids_out[int(b_idx) * 8 + output] = route_ids[output];
                    scores_out[int(b_idx) * 8 + output] = route_scores[output];
                  }
                }
              }
    """

private let moeFrontRoutedKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_front_routed",
    inputNames: [
        "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
        "w_r", "s_r", "b_r", "logits",
    ],
    outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
    source: """
        """
            + qwen4MoEFrontSourceTemplate.replacingOccurrences(
                of: "/*EXPERT*/", with: qwen4FrontRouteSource),
    header: ThreadgroupScratch.metalSource + qwen4AffineQMVHeader + qwen4SharedFrontHeader
        + qwen4StockQMVHeader,
    ensureRowContiguous: true)

private let multiKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_multi",
    inputNames: ["x", "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2", "w3", "s3", "b3"],
    outputNames: ["y0", "y1", "y2", "y3"],
    source: qwen4AffineQMVMultiSource,
    header: qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

/// `multiKernel` with a window's (or multirow call's) rows grouped in one
/// threadgroup per output tile (`Qwen4ExpAffineQMV.multiGrouped`): the
/// multi source with exactly its row and simdgroup index reads changed, so
/// each simdgroup keeps the one-row arithmetic and the rows read each weight
/// tile together.
private let multiGroupedKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_multi_tg",
    inputNames: ["x", "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2", "w3", "s3", "b3"],
    outputNames: ["y0", "y1", "y2", "y3"],
    source: {
        let row = "uint b_idx = threadgroup_position_in_grid.z;"
        let simdgroup = "uint sg = simdgroup_index_in_threadgroup;"
        precondition(
            qwen4AffineQMVMultiSource.components(separatedBy: row).count == 2
                && qwen4AffineQMVMultiSource.components(separatedBy: simdgroup).count == 2,
            "Qwen4 multi QMV source must read its row and simdgroup indices exactly once")
        return
            qwen4AffineQMVMultiSource
            .replacingOccurrences(of: row, with: "uint b_idx = simdgroup_index_in_threadgroup / 2;")
            .replacingOccurrences(
                of: simdgroup, with: "uint sg = simdgroup_index_in_threadgroup % 2;")
    }(),
    header: qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

private let qwen4AffineQMVMultiSource = """
    constexpr int BN = 8;
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    const device T* x_row = x + int(b_idx) * K_SIZE;
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (int(n_tile) < T1) {
      int out_row = int(n_tile) * BN + int(sg) * 4;
      if (out_row >= N0) { return; }
      qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N0>(
          x_row, w0, s0, b0, out_row, lane, result);
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        float r = simd_sum(result[row]);
        if (lane == 0 && n < N0) { y0[int(b_idx) * N0 + n] = T(r); }
      }
    } else if (int(n_tile) < T2) {
      int out_row = (int(n_tile) - T1) * BN + int(sg) * 4;
      if (out_row >= N1) { return; }
      qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N1>(
          x_row, w1, s1, b1, out_row, lane, result);
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        float r = simd_sum(result[row]);
        if (lane == 0 && n < N1) { y1[int(b_idx) * N1 + n] = T(r); }
      }
    } else if (int(n_tile) < T3) {
      int out_row = (int(n_tile) - T2) * BN + int(sg) * 4;
      if (out_row >= N2) { return; }
      qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N2>(
          x_row, w2, s2, b2, out_row, lane, result);
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        float r = simd_sum(result[row]);
        if (lane == 0 && n < N2) { y2[int(b_idx) * N2 + n] = T(r); }
      }
    } else {
      int out_row = (int(n_tile) - T3) * BN + int(sg) * 4;
      if (out_row >= N3) { return; }
      qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N3>(
          x_row, w3, s3, b3, out_row, lane, result);
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        float r = simd_sum(result[row]);
        if (lane == 0 && n < N3) { y3[int(b_idx) * N3 + n] = T(r); }
      }
    }
    """

private let multiRowsKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_multi_rows",
    inputNames: ["x", "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2", "w3", "s3", "b3"],
    outputNames: ["y0", "y1", "y2", "y3"],
    source: qwen4RowsAdjacent(qwen4AffineQMVMultiSource, tile: "n_tile"),
    header: qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

/// A kernel source with its tile read from grid z and its row read from grid
/// y (rows of one tile adjacent in dispatch order); the arithmetic is the
/// source's own.
private func qwen4RowsAdjacent(_ source: String, tile: String) -> String {
    let tileRead = "uint \(tile) = threadgroup_position_in_grid.y;"
    let rowRead = "uint b_idx = threadgroup_position_in_grid.z;"
    precondition(
        source.components(separatedBy: tileRead).count == 2
            && source.components(separatedBy: rowRead).count == 2,
        "Qwen4 rows-adjacent source must read its tile and row indices exactly once")
    return
        source
        .replacingOccurrences(of: tileRead, with: "uint \(tile) = threadgroup_position_in_grid.z;")
        .replacingOccurrences(of: rowRead, with: "uint b_idx = threadgroup_position_in_grid.y;")
}

private let moeFrontRowsKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_front_rows",
    inputNames: [
        "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
        "w_r", "s_r", "b_r", "idx",
    ],
    outputNames: ["y", "yl", "yr"],
    source: qwen4RowsAdjacent(
        qwen4MoEFrontSourceTemplate.replacingOccurrences(
            of: "/*EXPERT*/", with: "          const uint expert = idx[slot];"),
        tile: "n_tile"),
    header: ThreadgroupScratch.metalSource + qwen4AffineQMVHeader + qwen4SharedFrontHeader
        + qwen4StockQMVHeader,
    ensureRowContiguous: true)

/// `moeFrontRowsKernel` with each routed tile's assignments (every row's
/// `TOPK` experts) dispatched in order of expert id, then assignment: the
/// assignments of an expert several rows chose read its tile back to back
/// (one read from memory, the rest from cache) instead of at their rows'
/// slot ranks. Threadgroup (tile, position p) finds the assignment of rank p
/// by counting; each assignment's arithmetic and output slot are unchanged.
let qwen4MoEFrontExpertOrderSource = qwen4RowsAdjacent(
    qwen4MoEFrontSourceTemplate
        .replacingOccurrences(
            of: "  const int t = int(n_tile) - N_TILES - 1;\n"
                + "  const int k = t / R_TILES;\n"
                + "  const int out_row = (t % R_TILES) * BN + (SPLIT ? 0 : int(sg) * 4);\n"
                + "  const int slot = int(b_idx) * TOPK + k;",
            with: """
                          const int t = int(n_tile) - N_TILES - 1;
                          const int position = (t % TOPK) * ROWS + int(b_idx);
                          int found = 0;
                          for (int j = int(lane); j < ROWS * TOPK; j += 32) {
                            const uint e = idx[j];
                            int rank = 0;
                            for (int i = 0; i < ROWS * TOPK; ++i) {
                              const uint f = idx[i];
                              rank += (f < e || (f == e && i < j)) ? 1 : 0;
                            }
                            if (rank == position) {
                              found = j + 1;
                            }
                          }
                          const int slot = simd_max(found) - 1;
                          const int out_row = (t / TOPK) * BN + (SPLIT ? 0 : int(sg) * 4);
                          const device T* x_row = x + (slot / TOPK) * K_SIZE;
                """
        )
        .replacingOccurrences(of: "/*EXPERT*/", with: "          const uint expert = idx[slot];"),
    tile: "n_tile")

private let moeFrontExpertOrderKernel: MLXFast.MLXFastKernel? =
    qwen4MoEFrontExpertOrderSource.contains("const int position = ")
    ? MLXFast.metalKernel(
        name: "qwen4_moe_front_expert_order",
        inputNames: [
            "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
            "w_r", "s_r", "b_r", "idx",
        ],
        outputNames: ["y", "yl", "yr"],
        source: qwen4MoEFrontExpertOrderSource,
        header: ThreadgroupScratch.metalSource + qwen4AffineQMVHeader + qwen4SharedFrontHeader
            + qwen4StockQMVHeader,
        ensureRowContiguous: true) : nil

private let moeFrontRoutedRowsKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_front_routed_rows",
    inputNames: [
        "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
        "w_r", "s_r", "b_r", "logits",
    ],
    outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
    source: qwen4RowsAdjacent(
        qwen4MoEFrontSourceTemplate.replacingOccurrences(
            of: "/*EXPERT*/", with: qwen4FrontRouteSource),
        tile: "n_tile"),
    header: ThreadgroupScratch.metalSource + qwen4AffineQMVHeader + qwen4SharedFrontHeader
        + qwen4StockQMVHeader,
    ensureRowContiguous: true)

private let moeTailRowsKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_tail_qmv_combine_rows",
    inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r", "scores", "gate"],
    outputNames: ["y"],
    source: qwen4RowsAdjacent(qwen4MoETailSource, tile: "n_tile"),
    header: qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

private let moeTailKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_tail_qmv_combine",
    inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r", "scores", "gate"],
    outputNames: ["y"],
    source: qwen4MoETailSource,
    header: qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

private let qwen4MoETailSource = """
    constexpr int BN = 8;
    constexpr int PF_R = qmv_pack_factor<BITS_R>();
    constexpr int BP_R = qmv_bytes_per_pack<BITS_R>();
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int out_row = int(n_tile) * BN + int(sg) * 4;
    if (out_row >= N_SIZE) {
      return;
    }
    float sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    qwen4_qmv_rows<T, BITS_S, GS_S, PPT_S, K_SIZE, N_SIZE>(
        xs + int(b_idx) * K_SIZE, w_s, s_s, b_s, out_row, lane, sh);
    T shared_v[4];
    for (int row = 0; row < 4; ++row) {
      shared_v[row] = T(simd_sum(sh[row]));
    }
    const size_t expert_w_bytes = size_t(N_SIZE) * size_t(K_SIZE * BP_R / PF_R);
    const size_t expert_g = size_t(N_SIZE) * size_t(K_SIZE / GS_R);
    T acc[4] = {T(0.0f), T(0.0f), T(0.0f), T(0.0f)};
    for (int k = 0; k < TOPK; ++k) {
      const int slot = int(b_idx) * TOPK + k;
      const uint expert = idx[slot];
      const device uint32_t* we = (const device uint32_t*)(
          (const device uint8_t*)w_r + size_t(expert) * expert_w_bytes);
      float rr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS_R, GS_R, PPT_R, K_SIZE, N_SIZE>(
          xr + slot * K_SIZE, we, s_r + size_t(expert) * expert_g,
          b_r + size_t(expert) * expert_g, out_row, lane, rr);
      const T score = scores[slot];
      for (int row = 0; row < 4; ++row) {
        const T routed_v = T(simd_sum(rr[row]));
        const T product = T(float(routed_v) * float(score));
        acc[row] = T(float(acc[row]) + float(product));
      }
    }
    if (lane == 0) {
      const T g = gate[b_idx];
      const T s = Qwen4SharedSigmoid()(g);
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        if (n < N_SIZE) {
          const T weighted = s * shared_v[row];
          y[int(b_idx) * N_SIZE + n] = acc[row] + weighted;
        }
      }
    }
    """

// The tail with its eight experts and the shared rows in parallel SIMD
// groups of one threadgroup per 4-row quad. Every projection runs the same
// `qwen4_qmv_rows` and `simd_sum` as `qwen4MoETailSource`; the combine then
// takes the rounded values in slot order, so the output is that kernel's.
let qwen4MoETailParallelSource = """
    constexpr int PF_R = qmv_pack_factor<BITS_R>();
    constexpr int BP_R = qmv_bytes_per_pack<BITS_R>();
    uint quad = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int out_row = int(quad) * 4;
    alignas(16) threadgroup T routed_tg[TOPK * 4];
    alignas(16) threadgroup T shared_tg[4];
    if (int(sg) < TOPK) {
      const int k = int(sg);
      const size_t expert_w_bytes = size_t(N_SIZE) * size_t(K_SIZE * BP_R / PF_R);
      const size_t expert_g = size_t(N_SIZE) * size_t(K_SIZE / GS_R);
      const int slot = int(b_idx) * TOPK + k;
      const uint expert = idx[slot];
      const device uint32_t* we = (const device uint32_t*)(
          (const device uint8_t*)w_r + size_t(expert) * expert_w_bytes);
      float rr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS_R, GS_R, PPT_R, K_SIZE, N_SIZE>(
          xr + slot * K_SIZE, we, s_r + size_t(expert) * expert_g,
          b_r + size_t(expert) * expert_g, out_row, lane, rr);
      for (int row = 0; row < 4; ++row) {
        const T routed_v = T(simd_sum(rr[row]));
        if (lane == 0) {
          routed_tg[k * 4 + row] = routed_v;
        }
      }
    } else {
      float sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS_S, GS_S, PPT_S, K_SIZE, N_SIZE>(
          xs + int(b_idx) * K_SIZE, w_s, s_s, b_s, out_row, lane, sh);
      for (int row = 0; row < 4; ++row) {
        const T shared_v = T(simd_sum(sh[row]));
        if (lane == 0) {
          shared_tg[row] = shared_v;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (LANE_COMBINE) {
      // One lane a row (LANE_COMBINE): each row's slot-order sum and
      // shared combine are the same operations in the same order.
      if (sg == 0 && lane < 4) {
        const int row = int(lane);
        T acc = T(0.0f);
        for (int k = 0; k < TOPK; ++k) {
          const T score = scores[int(b_idx) * TOPK + k];
          const T product = T(float(routed_tg[k * 4 + row]) * float(score));
          acc = T(float(acc) + float(product));
        }
        const T g = gate[b_idx];
        const T s = Qwen4SharedSigmoid()(g);
        const T weighted = s * shared_tg[row];
        y[int(b_idx) * N_SIZE + out_row + row] = acc + weighted;
        // Owned exit wipe: every writer finished before the barrier above, and this
        // lane is the only reader of column `row`.
        for (int k = 0; k < TOPK; ++k) {
          \(KernelScratch.owned("routed_tg", at: "k * 4 + row", as: "T"))
        }
        \(KernelScratch.owned("shared_tg", at: "row", as: "T"))
      }
    } else if (sg == 0 && lane == 0) {
      T acc[4] = {T(0.0f), T(0.0f), T(0.0f), T(0.0f)};
      for (int k = 0; k < TOPK; ++k) {
        const T score = scores[int(b_idx) * TOPK + k];
        for (int row = 0; row < 4; ++row) {
          const T product = T(float(routed_tg[k * 4 + row]) * float(score));
          acc[row] = T(float(acc[row]) + float(product));
        }
      }
      const T g = gate[b_idx];
      const T s = Qwen4SharedSigmoid()(g);
      for (int row = 0; row < 4; ++row) {
        const T weighted = s * shared_tg[row];
        y[int(b_idx) * N_SIZE + out_row + row] = acc[row] + weighted;
      }
      // Owned exit wipe: lane 0 of SIMD group 0 is the only reader after the barrier.
      for (int i = 0; i < TOPK * 4; ++i) {
        \(KernelScratch.owned("routed_tg", at: "i", as: "T"))
      }
      for (int row = 0; row < 4; ++row) {
        \(KernelScratch.owned("shared_tg", at: "row", as: "T"))
      }
    }
    """

private let moeTailParallelKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_tail_parallel",
    inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r", "scores", "gate"],
    outputNames: ["y"],
    source: qwen4MoETailParallelSource,
    header: ThreadgroupScratch.metalSource + qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

private let moeTailParallelRowsKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_tail_parallel_rows",
    inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r", "scores", "gate"],
    outputNames: ["y"],
    source: qwen4RowsAdjacent(qwen4MoETailParallelSource, tile: "quad"),
    header: ThreadgroupScratch.metalSource + qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

// Flash-Next top-10 tail variants (`DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS`).
// Their weighted sum follows MLX `col_reduce_small`'s lane order for
// `reduction_size == 10`, `threadgroup_y == 8`:
// lane 0 sums slots 0 and 8, lane 1 sums slots 1 and 9, lane 0 then folds
// lane 1 and slots 2...7 (`(p0+p8)` / `(p1+p9)` pairs before the tail). The
// A3B top-8 kernels above stay untouched with their sequential slot order.
private let moeTailFlashNextKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_tail_flashnext_qmv_combine",
    inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r", "scores", "gate"],
    outputNames: ["y"],
    source: qwen4MoETailFlashNextSource,
    header: qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

private let moeTailFlashNextRowsKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_tail_flashnext_qmv_combine_rows",
    inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r", "scores", "gate"],
    outputNames: ["y"],
    source: qwen4RowsAdjacent(qwen4MoETailFlashNextSource, tile: "n_tile"),
    header: qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

private let moeTailParallelFlashNextKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_tail_parallel_flashnext",
    inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r", "scores", "gate"],
    outputNames: ["y"],
    source: qwen4MoETailParallelFlashNextSource,
    header: qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

private let moeTailParallelFlashNextRowsKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_moe_tail_parallel_flashnext_rows",
    inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r", "scores", "gate"],
    outputNames: ["y"],
    source: qwen4RowsAdjacent(qwen4MoETailParallelFlashNextSource, tile: "quad"),
    header: qwen4AffineQMVHeader + qwen4SharedFrontHeader,
    ensureRowContiguous: true)

private let qwen4MoETailFlashNextSource = """
    constexpr int BN = 8;
    constexpr int PF_R = qmv_pack_factor<BITS_R>();
    constexpr int BP_R = qmv_bytes_per_pack<BITS_R>();
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int out_row = int(n_tile) * BN + int(sg) * 4;
    if (out_row >= N_SIZE) {
      return;
    }
    float sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    qwen4_qmv_rows<T, BITS_S, GS_S, PPT_S, K_SIZE, N_SIZE>(
        xs + int(b_idx) * K_SIZE, w_s, s_s, b_s, out_row, lane, sh);
    T shared_v[4];
    for (int row = 0; row < 4; ++row) {
      shared_v[row] = T(simd_sum(sh[row]));
    }
    const size_t expert_w_bytes = size_t(N_SIZE) * size_t(K_SIZE * BP_R / PF_R);
    const size_t expert_g = size_t(N_SIZE) * size_t(K_SIZE / GS_R);
    T products[TOPK][4];
    for (int k = 0; k < TOPK; ++k) {
      const int slot = int(b_idx) * TOPK + k;
      const uint expert = idx[slot];
      const device uint32_t* we = (const device uint32_t*)(
          (const device uint8_t*)w_r + size_t(expert) * expert_w_bytes);
      float rr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS_R, GS_R, PPT_R, K_SIZE, N_SIZE>(
          xr + slot * K_SIZE, we, s_r + size_t(expert) * expert_g,
          b_r + size_t(expert) * expert_g, out_row, lane, rr);
      const T score = scores[slot];
      for (int row = 0; row < 4; ++row) {
        const T routed_v = T(simd_sum(rr[row]));
        products[k][row] = T(float(routed_v) * float(score));
      }
    }
    T acc[4];
    for (int row = 0; row < 4; ++row) {
      T t0 = T(0.0f);
      t0 = T(float(products[0][row]) + float(t0));
      t0 = T(float(products[8][row]) + float(t0));
      T t1 = T(0.0f);
      t1 = T(float(products[1][row]) + float(t1));
      t1 = T(float(products[9][row]) + float(t1));
      T sum = T(float(t1) + float(t0));
      for (int k = 2; k < 8; ++k) {
        const T slot = T(float(products[k][row]) + 0.0f);
        sum = T(float(slot) + float(sum));
      }
      acc[row] = sum;
    }
    if (lane == 0) {
      const T g = gate[b_idx];
      const T s = Qwen4SharedSigmoid()(g);
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        if (n < N_SIZE) {
          const T weighted = s * shared_v[row];
          y[int(b_idx) * N_SIZE + n] = acc[row] + weighted;
        }
      }
    }
    """

private let qwen4MoETailParallelFlashNextSource = """
    constexpr int PF_R = qmv_pack_factor<BITS_R>();
    constexpr int BP_R = qmv_bytes_per_pack<BITS_R>();
    uint quad = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int out_row = int(quad) * 4;
    alignas(16) threadgroup T routed_tg[TOPK * 4];
    alignas(16) threadgroup T shared_tg[4];
    if (int(sg) < TOPK) {
      const int k = int(sg);
      const size_t expert_w_bytes = size_t(N_SIZE) * size_t(K_SIZE * BP_R / PF_R);
      const size_t expert_g = size_t(N_SIZE) * size_t(K_SIZE / GS_R);
      const int slot = int(b_idx) * TOPK + k;
      const uint expert = idx[slot];
      const device uint32_t* we = (const device uint32_t*)(
          (const device uint8_t*)w_r + size_t(expert) * expert_w_bytes);
      float rr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS_R, GS_R, PPT_R, K_SIZE, N_SIZE>(
          xr + slot * K_SIZE, we, s_r + size_t(expert) * expert_g,
          b_r + size_t(expert) * expert_g, out_row, lane, rr);
      for (int row = 0; row < 4; ++row) {
        const T routed_v = T(simd_sum(rr[row]));
        if (lane == 0) {
          routed_tg[k * 4 + row] = routed_v;
        }
      }
    } else {
      float sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS_S, GS_S, PPT_S, K_SIZE, N_SIZE>(
          xs + int(b_idx) * K_SIZE, w_s, s_s, b_s, out_row, lane, sh);
      for (int row = 0; row < 4; ++row) {
        const T shared_v = T(simd_sum(sh[row]));
        if (lane == 0) {
          shared_tg[row] = shared_v;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (LANE_COMBINE) {
      if (sg == 0 && lane < 4) {
        const int row = int(lane);
        T products[TOPK];
        for (int k = 0; k < TOPK; ++k) {
          const T score = scores[int(b_idx) * TOPK + k];
          products[k] = T(float(routed_tg[k * 4 + row]) * float(score));
        }
        T t0 = T(0.0f);
        t0 = T(float(products[0]) + float(t0));
        t0 = T(float(products[8]) + float(t0));
        T t1 = T(0.0f);
        t1 = T(float(products[1]) + float(t1));
        t1 = T(float(products[9]) + float(t1));
        T acc = T(float(t1) + float(t0));
        for (int k = 2; k < 8; ++k) {
          const T slot = T(float(products[k]) + 0.0f);
          acc = T(float(slot) + float(acc));
        }
        const T g = gate[b_idx];
        const T s = Qwen4SharedSigmoid()(g);
        const T weighted = s * shared_tg[row];
        y[int(b_idx) * N_SIZE + out_row + row] = acc + weighted;
      }
    } else if (sg == 0 && lane == 0) {
      T products[TOPK][4];
      for (int k = 0; k < TOPK; ++k) {
        const T score = scores[int(b_idx) * TOPK + k];
        for (int row = 0; row < 4; ++row) {
          products[k][row] = T(float(routed_tg[k * 4 + row]) * float(score));
        }
      }
      T acc[4];
      for (int row = 0; row < 4; ++row) {
        T t0 = T(0.0f);
        t0 = T(float(products[0][row]) + float(t0));
        t0 = T(float(products[8][row]) + float(t0));
        T t1 = T(0.0f);
        t1 = T(float(products[1][row]) + float(t1));
        t1 = T(float(products[9][row]) + float(t1));
        T sum = T(float(t1) + float(t0));
        for (int k = 2; k < 8; ++k) {
          const T slot = T(float(products[k][row]) + 0.0f);
          sum = T(float(slot) + float(sum));
        }
        acc[row] = sum;
      }
      const T g = gate[b_idx];
      const T s = Qwen4SharedSigmoid()(g);
      for (int row = 0; row < 4; ++row) {
        const T weighted = s * shared_tg[row];
        y[int(b_idx) * N_SIZE + out_row + row] = acc[row] + weighted;
      }
    }
    \(KernelScratch.clear("routed_tg shared_tg"))
    """

// MLX's `Sigmoid` functor (mlx/backend/metal/kernels/unary_ops.h) and the
// dense kernel's per-row loop, so the fused launch reproduces each separate
// projection and the compiled SwiGLU.
private let qwen4SharedFrontHeader = """

    struct Qwen4SharedSigmoid {
      template <typename U>
      U operator()(U x) thread {
        auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        return (x < 0) ? y : 1 - y;
      }
    };

    template <typename T, int BITS, int GS, int PPT, int K, int N>
    inline void qwen4_qmv_rows(
        const device T* x_row, const device uint32_t* w, const device T* scales,
        const device T* biases, int out_row, uint lane, thread float* result) {
      constexpr int PF = qmv_pack_factor<BITS>();
      constexpr int BP = qmv_bytes_per_pack<BITS>();
      constexpr int VPT = PF * PPT;
      constexpr int BLOCK = VPT * 32;
      constexpr int SCALE_STEP = GS / VPT;
      int in_vec_size_w = K * BP / PF;
      int in_vec_size_g = K / GS;
      const device uint8_t* ws = (const device uint8_t*)w
          + out_row * in_vec_size_w + int(lane) * PPT * BP;
      auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
      auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
      const device T* xp = x_row + int(lane) * VPT;
      float xv[VPT];
      int k = 0;
      for (; k + BLOCK <= K; k += BLOCK) {
        float sum = qmv_load_vector<T, VPT, BITS>(xp, xv);
        for (int row = 0; row < 4; ++row) {
          if (out_row + row >= N) break;
          result[row] += qmv_qdot<VPT, BITS>(
              ws + row * in_vec_size_w, xv,
              float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
        }
        ws += BLOCK * BP / PF;
        sc += BLOCK / GS;
        bs += BLOCK / GS;
        xp += BLOCK;
      }
      if (k < K) {
        const int col = k + int(lane) * VPT;
        if (col < K) {
          float sum = qmv_load_vector_bounded<T, VPT, BITS>(x_row, col, K, xv);
          for (int row = 0; row < 4; ++row) {
            if (out_row + row >= N) break;
            result[row] += qmv_qdot<VPT, BITS>(
                ws + row * in_vec_size_w, xv,
                float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
          }
        }
      }
    }
    """

private let qwen4SharedFrontSource = """
    constexpr int BN = 8;
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    const device T* x_row = x + int(b_idx) * K_SIZE;
    if (int(n_tile) < N_TILES) {
      int out_row = int(n_tile) * BN + int(sg) * 4;
      if (out_row >= N_SIZE) {
        return;
      }
      float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N_SIZE>(
          x_row, w_g, s_g, b_g, out_row, lane, gate);
      float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS, GS, PACKS_PER_THREAD, K_SIZE, N_SIZE>(
          x_row, w_u, s_u, b_u, out_row, lane, up);
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        T g = T(simd_sum(gate[row]));
        T u = T(simd_sum(up[row]));
        if (lane == 0 && n < N_SIZE) {
          const T s = Qwen4SharedSigmoid()(g);
          const T a = g * s;
          y[int(b_idx) * N_SIZE + n] = a * u;
        }
      }
    } else {
      int out_row = int(sg) * 4;
      if (out_row >= N2_SIZE) {
        return;
      }
      float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      qwen4_qmv_rows<T, BITS2, GS2, PACKS_PER_THREAD2, K_SIZE, N2_SIZE>(
          x_row, w_l, s_l, b_l, out_row, lane, logit);
      for (int row = 0; row < 4; ++row) {
        int n = out_row + row;
        float r = simd_sum(logit[row]);
        if (lane == 0 && n < N2_SIZE) {
          yl[int(b_idx) * N2_SIZE + n] = T(r);
        }
      }
    }
    """

// MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.
// Transcribed from mlx/backend/metal/kernels/quantized.h (qmv / qdot)
// and Fusion qwen3_5_target_verify_qmv. Arithmetic is the stock affine
// nibble reconstruction — bit-identical to QuantizedLinear / gather QMM.
let qwen4AffineQMVHeader = """
    using namespace metal;

    template <int bits>
    inline constexpr short qmv_pack_factor() {
        return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
    }

    template <int bits>
    inline constexpr short qmv_bytes_per_pack() {
        constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
        return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
    }

    template <typename T, int N, int bits>
    inline float qmv_load_vector(const device T* x, thread float* xt) {
        float sum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 16.0f;
                xt[i + 2] = x[i + 2] / 256.0f;
                xt[i + 3] = x[i + 3] / 4096.0f;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N; i += 8) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3]
                    + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 32.0f;
                xt[i + 2] = x[i + 2] / 4.0f;
                xt[i + 3] = x[i + 3] / 128.0f;
                xt[i + 4] = x[i + 4] / 16.0f;
                xt[i + 5] = x[i + 5] / 2.0f;
                xt[i + 6] = x[i + 6] / 64.0f;
                xt[i + 7] = x[i + 7] / 8.0f;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) {
                sum += x[i];
                xt[i] = x[i];
            }
        }
        return sum;
    }

    template <typename T, int N, int bits>
    inline float qmv_load_vector_bounded(
        const device T* x_row, int col, int K, thread float* xt) {
        T tmp[N];
        for (int i = 0; i < N; ++i) {
            tmp[i] = (col + i < K) ? x_row[col + i] : T(0);
        }
        float sum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
                sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3];
                xt[i] = tmp[i];
                xt[i + 1] = tmp[i + 1] / 16.0f;
                xt[i + 2] = tmp[i + 2] / 256.0f;
                xt[i + 3] = tmp[i + 3] / 4096.0f;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N; i += 8) {
                sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3]
                    + tmp[i + 4] + tmp[i + 5] + tmp[i + 6] + tmp[i + 7];
                xt[i] = tmp[i];
                xt[i + 1] = tmp[i + 1] / 32.0f;
                xt[i + 2] = tmp[i + 2] / 4.0f;
                xt[i + 3] = tmp[i + 3] / 128.0f;
                xt[i + 4] = tmp[i + 4] / 16.0f;
                xt[i + 5] = tmp[i + 5] / 2.0f;
                xt[i + 6] = tmp[i + 6] / 64.0f;
                xt[i + 7] = tmp[i + 7] / 8.0f;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
                sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3];
                xt[i] = tmp[i];
                xt[i + 1] = tmp[i + 1] / 64.0f;
                xt[i + 2] = tmp[i + 2] / 16.0f;
                xt[i + 3] = tmp[i + 3] / 4.0f;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) {
                sum += tmp[i];
                xt[i] = tmp[i];
            }
        }
        return sum;
    }

    template <int N, int bits>
    inline float qmv_qdot(
        const device uint8_t* w,
        const thread float* xt,
        float scale,
        float bias,
        float sum) {
        float accum = 0.0f;
        if (bits == 4) {
            const device uint16_t* ws = (const device uint16_t*)w;
            for (int i = 0; i < N / 4; ++i) {
                accum +=
                    (xt[4 * i] * (ws[i] & 0x000f)
                     + xt[4 * i + 1] * (ws[i] & 0x00f0)
                     + xt[4 * i + 2] * (ws[i] & 0x0f00)
                     + xt[4 * i + 3] * (ws[i] & 0xf000));
            }
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                const thread float* x8 = xt + 8 * i;
                const device uint8_t* wb = w + 5 * i;
                accum += (wb[0] & 0x1f) * x8[0];
                accum += (wb[0] & 0xe0) * x8[1];
                accum += (wb[1] & 0x3) * (x8[1] * 256.0f);
                accum += (wb[1] & 0x7c) * x8[2];
                accum += (wb[1] & 0x80) * x8[3];
                accum += (wb[2] & 0xf) * (x8[3] * 256.0f);
                accum += (wb[2] & 0xf0) * x8[4];
                accum += (wb[3] & 0x1) * (x8[4] * 256.0f);
                accum += (wb[3] & 0x3e) * x8[5];
                accum += (wb[3] & 0xc0) * x8[6];
                accum += (wb[4] & 0x7) * (x8[6] * 256.0f);
                accum += (wb[4] & 0xf8) * x8[7];
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const thread float* x4 = xt + 4 * i;
                const device uint8_t* wb = w + 3 * i;
                accum += (wb[0] & 0x3f) * x4[0];
                accum += (wb[0] & 0xc0) * x4[1];
                accum += (wb[1] & 0x0f) * (x4[1] * 256.0f);
                accum += (wb[1] & 0xf0) * x4[2];
                accum += (wb[2] & 0x03) * (x4[2] * 256.0f);
                accum += (wb[2] & 0xfc) * x4[3];
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
        }
        return scale * accum + sum * bias;
    }
    """

// Tokens ride the grid z-axis: every column runs the SAME kernel binary
// MLX's qmv would, so a verify window is bit-identical to serial decode by
// construction. A token-folded variant (one weight pass, tokens looped
// in-thread) was tried on 2026-09-05: its per-width template instantiations
// let the Metal compiler contract FMAs differently and one element in ~3M
// diverged at width 2 (K=10240, N=320) — enough to flip a greedy token.
// The live model showed no speed gain from the fold either. N tails
// (Flash-Next N=1 shared_expert_gate, N=4 block_inject) are guarded so those
// banks take this exact path at every width.
private let qwen4AffineQMVSource = """
    constexpr int PF = qmv_pack_factor<BITS>();
    constexpr int BP = qmv_bytes_per_pack<BITS>();
    constexpr int PPT = PACKS_PER_THREAD;
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int BN = 8;
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    int out_row = int(n_tile) * BN + int(sg) * 4;
    if (out_row >= N_SIZE) {
      return;
    }
    int in_vec_size_w = K_SIZE * BP / PF;
    int in_vec_size_g = K_SIZE / GS;
    const device uint8_t* ws = (const device uint8_t*)w
        + out_row * in_vec_size_w + int(lane) * PPT * BP;
    auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    const device T* x_row = x + int(b_idx) * K_SIZE;
    const device T* xp = x_row + int(lane) * VPT;
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float xv[VPT];
    int k = 0;
    for (; k + BLOCK <= K_SIZE; k += BLOCK) {
      float sum = qmv_load_vector<T, VPT, BITS>(xp, xv);
      for (int row = 0; row < 4; ++row) {
        if (out_row + row >= N_SIZE) break;
        result[row] += qmv_qdot<VPT, BITS>(
            ws + row * in_vec_size_w, xv,
            float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
      }
      ws += BLOCK * BP / PF;
      sc += BLOCK / GS;
      bs += BLOCK / GS;
      xp += BLOCK;
    }
    if (k < K_SIZE) {
      const int col = k + int(lane) * VPT;
      if (col < K_SIZE) {
        float sum = qmv_load_vector_bounded<T, VPT, BITS>(x_row, col, K_SIZE, xv);
        for (int row = 0; row < 4; ++row) {
          if (out_row + row >= N_SIZE) break;
          result[row] += qmv_qdot<VPT, BITS>(
              ws + row * in_vec_size_w, xv,
              float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
        }
      }
    }
    for (int row = 0; row < 4; ++row) {
      int n = out_row + row;
      float r = simd_sum(result[row]);
      if (lane == 0 && n < N_SIZE) {
        y[int(b_idx) * N_SIZE + n] = T(r);
      }
    }
    """

private let qwen4GatherQMVSource = """
    constexpr int PF = qmv_pack_factor<BITS>();
    constexpr int BP = qmv_bytes_per_pack<BITS>();
    constexpr int PPT = PACKS_PER_THREAD;
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int BN = 8;
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    int out_row = int(n_tile) * BN + int(sg) * 4;
    if (out_row >= N_SIZE) {
      return;
    }
    const uint expert = indices[b_idx];
    int in_vec_size_w = K_SIZE * BP / PF;
    int in_vec_size_g = K_SIZE / GS;
    const size_t expert_w_stride = size_t(N_SIZE) * size_t(in_vec_size_w);
    const size_t expert_g_stride = size_t(N_SIZE) * size_t(in_vec_size_g);
    const device uint8_t* ws = (const device uint8_t*)w
        + size_t(expert) * expert_w_stride
        + out_row * in_vec_size_w + int(lane) * PPT * BP;
    auto sc = scales + size_t(expert) * expert_g_stride
        + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    auto bs = biases + size_t(expert) * expert_g_stride
        + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    const device T* x_row = x + int(b_idx) * K_SIZE;
    const device T* xp = x_row + int(lane) * VPT;
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float xv[VPT];
    int k = 0;
    for (; k + BLOCK <= K_SIZE; k += BLOCK) {
      float sum = qmv_load_vector<T, VPT, BITS>(xp, xv);
      for (int row = 0; row < 4; ++row) {
        if (out_row + row >= N_SIZE) break;
        result[row] += qmv_qdot<VPT, BITS>(
            ws + row * in_vec_size_w, xv,
            float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
      }
      ws += BLOCK * BP / PF;
      sc += BLOCK / GS;
      bs += BLOCK / GS;
      xp += BLOCK;
    }
    if (k < K_SIZE) {
      const int col = k + int(lane) * VPT;
      if (col < K_SIZE) {
        float sum = qmv_load_vector_bounded<T, VPT, BITS>(x_row, col, K_SIZE, xv);
        for (int row = 0; row < 4; ++row) {
          if (out_row + row >= N_SIZE) break;
          result[row] += qmv_qdot<VPT, BITS>(
              ws + row * in_vec_size_w, xv,
              float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
        }
      }
    }
    for (int row = 0; row < 4; ++row) {
      int n = out_row + row;
      float r = simd_sum(result[row]);
      if (lane == 0 && n < N_SIZE) {
        y[int(b_idx) * N_SIZE + n] = T(r);
      }
    }
    """
