// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// The paged backend's prefill mirror (`PagedLayerCache.prefillMirrorAllowed`)
// for Qwen4 QSA layers in prefill. Without it every prompt chunk gathers the
// row's whole history out of the pages per QSA layer before the sparse
// attention reads its selected blocks: O(context) bytes per chunk per layer,
// so prefill slowed with the prompt length (the profile's qsa.kv_write grew
// from 4 to 15 ms per 2048-token chunk between 2K and 64K of context). The
// mirror keeps the prefilling row's K/V contiguous, written chunk by chunk,
// and holds the very bytes the pages hold, so attention reads the same values
// (bit-identical, `PagedLayerCache`). It is transient memory the pool does
// not charge, dropped when the row leaves its prompt, so it is armed only
// while one layer's mirror (K and V for the row's maximum length) fits
// 1/80 of physical memory (the 10 QSA layers: 1/8).
// Prompt chunks only (more than 16 rows): decode and verification windows
// read the pages, and release their rows' mirrors (`release`).
// DARKBLOOM_QWEN4_PREFILL_MIRROR=1 arms it for prompt chunks regardless of
// the memory budget, =0 never.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPrefillMirror {
    static let envFlag = "DARKBLOOM_QWEN4_PREFILL_MIRROR"
    static let budgetDivisor: UInt64 = 80
    /// Windows of at most this many rows (decode and MTP verification) read
    /// the pages as before the mirror: they interleave with the compact
    /// paths' page-only writes and rollbacks.
    static let maximumVerifyRows = 16

    /// A row's mirror ends with its prompt: before every window of at most
    /// `maximumVerifyRows` rows (decode steps, MTP verification) the cache
    /// disarms and drops the mirrors of the window's rows. Those windows read
    /// the pages, which hold the same bytes, so the bits are unchanged.
    /// Before, nothing on Qwen4's decode and verification paths dropped it
    /// (`PagedLayerCache` drops mirrors only in its own attention and on
    /// rebinding without the row), so a mirrored prompt's 20,480 B/token
    /// stayed for the row's whole generation, and a verification window
    /// still armed from the last prompt chunk could reuse it or, after a
    /// rollback, rebuild it with a whole-history gather.
    /// `qwen4_moe` (A3B) releases by default (`releaseApplies`); the other
    /// Qwen4 families (Flash-Next) skip it unless the switch is on. Since
    /// main's prompt-mirror fix (5c306030) the paged cache itself drops a
    /// row's mirror at its first one-token or compact selected-KV write and
    /// keeps it from every serialized MTP verification window, so without the
    /// release a mirror outlives the prompt only through a window of 2 to 16
    /// rows that is neither. Kill: DARKBLOOM_QWEN4_PREFILL_MIRROR_RELEASE=0.
    static let releaseEnvFlag = "DARKBLOOM_QWEN4_PREFILL_MIRROR_RELEASE"

    /// Whether a model's attention calls `release`: an off word never, an on
    /// word for every Qwen4 family, unset for `qwen4_moe` only.
    static func releaseApplies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[releaseEnvFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType?.hasPrefix("qwen4_moe") ?? false
    }

    static func releaseEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[releaseEnvFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    private struct MirrorKey: Hashable {
        let cache: ObjectIdentifier
        let row: ObjectIdentifier
    }

    private struct TrackedMirror {
        weak var row: PagedSequenceKV?
        let expectedOffset: Int
        let chunksBeforeArm: Int
        let refusalsBeforeArm: Int
    }

    private static let trackedLock = NSLock()
    nonisolated(unsafe) private static var trackedMirrors: [MirrorKey: TrackedMirror] = [:]

    private static func hasTrackedMirror(_ paged: PagedLayerCache, row: PagedSequenceKV) -> Bool {
        guard paged.prefillMirrorBytes > 0 else { return false }
        let key = MirrorKey(cache: ObjectIdentifier(paged), row: ObjectIdentifier(row))
        return trackedLock.withLock {
            guard let entry = trackedMirrors[key], entry.row === row else { return false }
            return entry.expectedOffset == row.absoluteOffset
                && paged.prefillMirrorChunks > entry.chunksBeforeArm
                && paged.prefillMirrorRefusals == entry.refusalsBeforeArm
        }
    }

    private static func updateTrackedMirror(
        _ paged: PagedLayerCache, row: PagedSequenceKV, allowed: Bool, chunkLength: Int
    ) {
        let key = MirrorKey(cache: ObjectIdentifier(paged), row: ObjectIdentifier(row))
        trackedLock.withLock {
            if allowed, let prompt = row.admittedPromptLength, prompt > 0,
                row.absoluteOffset + chunkLength < prompt
            {
                trackedMirrors = trackedMirrors.filter { $0.value.row != nil }
                trackedMirrors[key] = TrackedMirror(
                    row: row, expectedOffset: row.absoluteOffset + chunkLength,
                    chunksBeforeArm: paged.prefillMirrorChunks,
                    refusalsBeforeArm: paged.prefillMirrorRefusals)
            } else {
                trackedMirrors.removeValue(forKey: key)
            }
        }
    }

    private static func clearTrackedMirrors(_ paged: PagedLayerCache) {
        let cacheID = ObjectIdentifier(paged)
        let rowIDs = paged.rows.compactMap { ($0 as? PagedSequenceKV).map(ObjectIdentifier.init) }
        guard !rowIDs.isEmpty else { return }
        trackedLock.withLock {
            for rowID in rowIDs {
                trackedMirrors.removeValue(forKey: MirrorKey(cache: cacheID, row: rowID))
            }
        }
    }

    /// Drops and disarms any prompt mirrors on `paged`'s bound rows (used when
    /// a page-only path such as tiled compact QSA writes past the mirror).
    static func dropBoundMirrors(_ paged: PagedLayerCache) {
        paged.prefillMirrorAllowed = false
        paged.dropPrefillMirrorsOfBoundRows()
        clearTrackedMirrors(paged)
    }

    /// Called before every Qwen4 QSA window of `rows` rows: a decode or
    /// verification window releases its rows' mirrors (see `releaseEnvFlag`);
    /// a prompt chunk leaves them to `arm`.
    static func release(
        _ cache: any CBv2AttendingLayerCache, rows: Int,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) {
        guard rows <= maximumVerifyRows, let paged = cache as? PagedLayerCache,
            releaseEnabled(environment: environment)
        else { return }
        dropBoundMirrors(paged)
    }

    /// The prompt-chunk gather the mirror falls back to (refused, off, or
    /// past its arming rule) keeps ONE layer's history alive: the chunk is
    /// written first and the row's range gathered once
    /// (`PagedLayerCache.qwen4BoundedPrefillGather`, no history-plus-chunk
    /// concatenation), and the QSA layer that took it evaluates its output
    /// before the next layer builds (`layerBoundary`), so the gathered range
    /// (2,048 B a token for A3B's two 256-wide K/V heads in bfloat16) is
    /// freed before the next one. Unbounded, the lazy graph kept about 2.7
    /// layers' history and concatenation alive (5,850 B a token at 1M,
    /// PROVIDER's tr1 / tr4). The same rows are attended, so the same bits.
    /// Admission declares the bounded range (`gatherBytesPerToken`), three
    /// times it when the switch is off. `qwen4_moe` by default; the other
    /// Qwen4 families keep today's gather unless the switch is on.
    /// Kill: DARKBLOOM_QWEN4_PREFILL_GATHER_SCRATCH=0.
    static let boundedGatherEnvFlag = "DARKBLOOM_QWEN4_PREFILL_GATHER_SCRATCH"

    /// An off word: never; an on word: every Qwen4 family; unset: `qwen4_moe`.
    static func boundedGatherApplies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[boundedGatherEnvFlag]?.trimmingCharacters(
            in: .whitespacesAndNewlines
        ).lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType?.hasPrefix("qwen4_moe") ?? false
    }

    /// Whether admission declares the prompt-chunk gather for this model:
    /// every family whose gather is bounded, and `qwen4_moe` with the switch
    /// off (at three times the bounded range).
    static func gatherDeclared(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> (declared: Bool, bounded: Bool) {
        let bounded = boundedGatherApplies(modelType: modelType, environment: environment)
        return (bounded || (modelType?.hasPrefix("qwen4_moe") ?? false), bounded)
    }

    /// The bounded gather's K and V are views of its one combined gather
    /// (`PagedLayerCache.qwen4PrefillGatherViews`). The paged gather returned
    /// them through integer subscripts, which are `take`s: two new arrays,
    /// each half the range, filled while the combined destination was still
    /// live. So a gathered QSA layer held two ranges' bytes during its
    /// attention: 3.94 GiB at 1M (PROVIDER's census: the in-layer transient
    /// of one more range), and C's 2,048 B a token was really 4,096 in-layer.
    /// Same values, so the same bits. `qwen4_moe` by default; an on word
    /// extends it to Flash-Next's bounded gather.
    /// Kill: DARKBLOOM_QWEN4_PREFILL_GATHER_VIEWS=0.
    static let gatherViewsEnvFlag = "DARKBLOOM_QWEN4_PREFILL_GATHER_VIEWS"

    /// An off word: never; an on word: every Qwen4 family; unset: `qwen4_moe`.
    static func gatherViewsApplies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[gatherViewsEnvFlag]?.trimmingCharacters(
            in: .whitespacesAndNewlines
        ).lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType?.hasPrefix("qwen4_moe") ?? false
    }

    /// After a bounded-gather layer's attention (see `boundedGatherEnvFlag`).
    static func layerBoundary(_ output: MLXArray) {
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(output)
    }

    /// Arms or disarms `cache`'s mirror for its current row before a prefill
    /// chunk's K/V write.
    static func arm(
        _ cache: any CBv2AttendingLayerCache, keys: MLXArray, boundedGather: Bool = false,
        charged: Bool = false, gatherViews: Bool = false, requiresAdmission: Bool = false,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) {
        guard let paged = cache as? PagedLayerCache else { return }
        paged.qwen4BoundedPrefillGather = boundedGather
        paged.qwen4PrefillGatherViews = gatherViews
        paged.qwen4ChargedMirror = charged
        paged.qwen4MirrorRequiresAdmission = requiresAdmission
        let allowed = admits(
            paged, keys: keys, charged: charged, environment: environment,
            physicalMemory: physicalMemory)
        paged.prefillMirrorAllowed = allowed
        if paged.rows.count == 1, let row = paged.rows.first as? PagedSequenceKV {
            updateTrackedMirror(paged, row: row, allowed: allowed, chunkLength: keys.dim(2))
        }
    }

    /// The charged mirror (`PagedLayerCache.qwen4ChargedMirror`): allocated
    /// once for the row's admitted prompt (the release at the row's first
    /// decode or verification window means it never holds decode tokens),
    /// its K and V bytes reserved through admission before it is made, and a
    /// refused reservation serves the chunk with the bounded gather instead
    /// (the same rows). The reservation goes with the mirror: at the row's
    /// first decode or verification window, when the row is released
    /// (`PagedKVBackend.release`, so a cancelled or aborted prompt returns it),
    /// on a rollback's rebuild and with the cache. The mirror stays while its
    /// row lives, so another row's decode step between this row's prompt
    /// chunks no longer drops it (each later chunk reseeded it with a
    /// whole-history gather). Charged, the 1/80-of-memory arming rule no
    /// longer applies: admission decides. `qwen4_moe` by default; an on word
    /// also charges Flash-Next's mirror, which otherwise keeps today's.
    /// Kill: DARKBLOOM_QWEN4_PREFILL_MIRROR_CHARGED=0 (today's uncharged,
    /// growing mirror under the arming rule).
    static let chargedEnvFlag = "DARKBLOOM_QWEN4_PREFILL_MIRROR_CHARGED"

    /// A charged mirror needs a bound admission
    /// (`PagedLayerCache.qwen4MirrorRequiresAdmission`): on a pool without
    /// one, its reservation is refused and the chunk takes the bounded gather
    /// (the same rows). Before, the reservation came back empty and the
    /// mirror was made anyway, uncharged and, because charged mirrors skip the
    /// 1/80 arming rule (`admits`), unbounded. Production pools bind the
    /// engine's admission (`EngineV2`), so this is insurance. An off word:
    /// never; an on word: every Qwen4 family; unset: `qwen4_moe`.
    /// Kill: DARKBLOOM_QWEN4_PREFILL_MIRROR_NEEDS_ADMISSION=0.
    static let requiresAdmissionEnvFlag = "DARKBLOOM_QWEN4_PREFILL_MIRROR_NEEDS_ADMISSION"

    static func requiresAdmissionApplies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[requiresAdmissionEnvFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType?.hasPrefix("qwen4_moe") ?? false
    }

    /// An off word: never; an on word: every Qwen4 family; unset: `qwen4_moe`.
    static func chargedApplies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[chargedEnvFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType?.hasPrefix("qwen4_moe") ?? false
    }

    /// Whether a `modelType` target's prompt mirror keeps its bytes inside
    /// admission: no mirror arms for prompt chunks (an off word for `envFlag`,
    /// or the paged backend's `DARKBLOOM_PAGED_PREFILL_MIRROR=0`), or the
    /// mirror is charged (`chargedApplies`: reserved through admission before
    /// it is made, refused to the bounded gather). An uncharged mirror (the
    /// charge's off word, or a family it does not cover) arms under the 1/80
    /// rule, or past it with `envFlag`'s on word, outside admission.
    static func reservesItsBytes(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        pagedMirrorEnabled: Bool = PagedLayerCache.prefillMirrorEnabled
    ) -> Bool {
        let raw = environment[envFlag]?.trimmingCharacters(in: .whitespaces).lowercased()
        if !pagedMirrorEnabled || ["0", "false", "off", "no"].contains(raw ?? "") { return true }
        return chargedApplies(modelType: modelType, environment: environment)
    }

    /// True when `chunkLength` completes the admitted prompt on a row that
    /// already holds cached prefix history (`absoluteOffset > 0`) and has no
    /// live mirror from an earlier prefill chunk: seeding a mirror now would
    /// allocate and copy the whole prefix only to drop it at decode step 1.
    static func isFinalWarmSuffixWithoutMirror(
        _ paged: PagedLayerCache, row: PagedSequenceKV, chunkLength: Int
    ) -> Bool {
        guard let prompt = row.admittedPromptLength, prompt > 0,
            row.absoluteOffset > 0,
            row.absoluteOffset + chunkLength >= prompt
        else { return false }
        return !hasTrackedMirror(paged, row: row)
    }

    static func admits(
        _ paged: PagedLayerCache, keys: MLXArray, charged: Bool = false,
        environment: [String: String], physicalMemory: UInt64
    ) -> Bool {
        guard keys.ndim == 4, keys.dim(2) > maximumVerifyRows else { return false }
        switch environment[envFlag]?.trimmingCharacters(in: .whitespaces).lowercased() {
        case "1", "true", "on", "yes": return true
        case "0", "false", "off", "no": return false
        default: break
        }
        guard paged.rows.count == 1, let row = paged.rows.first as? PagedSequenceKV
        else { return false }
        if isFinalWarmSuffixWithoutMirror(paged, row: row, chunkLength: keys.dim(2)) {
            return false
        }
        if charged { return true }
        let bytes =
            UInt64(2) * UInt64(keys.dim(1)) * UInt64(max(row.maxLength, 0))
            * UInt64(keys.dim(3)) * UInt64(keys.dtype.size)
        return bytes <= physicalMemory / budgetDivisor
    }
}
