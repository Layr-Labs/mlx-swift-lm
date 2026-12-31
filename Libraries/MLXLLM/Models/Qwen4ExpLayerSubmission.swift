import Cmlx
import Foundation
import MLX
import MLXLMCommon

#if canImport(os)
import os
#endif

/// Default native layer scheduling, adapted from the oMLX
/// Qwen4 decoder loop's early layer submission. No model arithmetic changes.
/// The proof scope is singleton text decode/verify on native paged KV; unknown
/// caches, media payloads, positions that require a host readback and wider
/// prefill retain old scheduling.
enum Qwen4ExpLayerSubmission {
    static let flag = "DARKBLOOM_QWEN4_LAYER_ASYNC"

    /// Exact multirow steps (`Qwen4ExpMultirow`) submit their layers the
    /// same way; `DARKBLOOM_QWEN4_MULTIROW_LAYER_ASYNC=0` keeps them on one
    /// final evaluation.
    static let multirowFlag = "DARKBLOOM_QWEN4_MULTIROW_LAYER_ASYNC"

    /// Plain B=1 decode only: `DARKBLOOM_QWEN4_PLAIN_SINGLE_CB=1` keeps the
    /// width-1 decode step on one final evaluation (no per-layer early
    /// submission) while MTP verify widths keep their existing schedule.
    /// Off by default; with it off the parent plan expression is unchanged.
    static let plainSingleCBFlag = "DARKBLOOM_QWEN4_PLAIN_SINGLE_CB"

    static func plainSingleCBEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[plainSingleCBFlag]?.trimmingCharacters(
            in: .whitespacesAndNewlines
        ).lowercased()
        return raw == "1" || raw == "true" || raw == "yes" || raw == "on"
    }

    static func plainSingleCBSkipsPlan(
        batchSize: Int, sequenceWidth: Int,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        batchSize == 1 && sequenceWidth == 1 && plainSingleCBEnabled(environment: environment)
    }

    /// Process snapshot read once at load; `plan` checks this cached value so
    /// the default-OFF path does no per-step env lookup or string parsing.
    /// An empty or whitespace-only value is treated as unset (canonical Qwen4
    /// rule): `LaunchAgent.passthroughEnvironment` drops empty values, so
    /// foreground and installed service agree.
    static let plainSingleCBProcessEnabled: Bool =
        plainSingleCBEnabled(environment: Qwen4ExpEnvironment.snapshot)
    static let plainSingleCBExplicitlySet: Bool =
        Qwen4ExpEnvironment.snapshot[plainSingleCBFlag].map {
            !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        } ?? false

    /// Explicit non-empty, non-whitespace `DARKBLOOM_QWEN4_PLAIN_SINGLE_CB`
    /// wins; when it is unset or empty/whitespace-only the default-OFF
    /// `DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK` enables the same plain-width-1
    /// single-buffer schedule for `qwen4_moe` on Apple M5 Ultra.
    static func plainSingleCBForModel(
        _ modelType: String, gpu: String,
        environment: [String: String]
    ) -> Bool {
        if let raw = environment[plainSingleCBFlag],
            !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            return value == "1" || value == "true" || value == "yes" || value == "on"
        }
        return Qwen4ExpPlainLongCtxStack.qualified(
            modelType: modelType, gpu: gpu, environment: environment)
    }

    /// Process-snapshot form for `plan`; no per-step environment lookup.
    static func plainSingleCBForModelInProcess(_ modelType: String) -> Bool {
        if plainSingleCBExplicitlySet { return plainSingleCBProcessEnabled }
        return Qwen4ExpPlainLongCtxStack.qualifiedInProcess(modelType: modelType)
    }

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        environment[flag, default: "1"] == "1"
    }

    /// `DARKBLOOM_QWEN4_LAYER_ASYNC_EVERY=<n>`: submit after every n-th layer
    /// instead of every layer (default 1). Each submission is one MLX
    /// evaluation with its own fixed host cost (events, commit, graph walk);
    /// evaluation order only, never the arithmetic.
    static let everyFlag = "DARKBLOOM_QWEN4_LAYER_ASYNC_EVERY"

    static func every(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Int {
        guard let raw = environment[everyFlag]?.trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw), value >= 1
        else { return 1 }
        return value
    }

    /// `DARKBLOOM_QWEN4_LAYER_SUBMIT_BATCH`: default OFF. On an `on` word
    /// (`1`, `true`, `yes`, `on`) groups two layers per `asyncEval`; a plain
    /// integer `2 ... 8` groups that many layers per submit. Qualified only for
    /// exact `qwen4_moe` / `qwen4_moe_text` on M5-family GPUs on the GPU device
    /// while `DARKBLOOM_QWEN4_LAYER_ASYNC_EVERY` is unset. Every other model,
    /// GPU or step keeps the parent per-layer cadence. Evaluation order only,
    /// never the arithmetic: the engine still owns the final checked roots.
    static let batchFlag = "DARKBLOOM_QWEN4_LAYER_SUBMIT_BATCH"

    /// Layers per submission under `batchFlag`, or nil when the switch is off
    /// or not qualified. Only `on` words and integers `2 ... 8` are accepted;
    /// `0`, malformed or out-of-range values keep the parent cadence (`1` is an
    /// `on` word and groups two layers).
    static func batchEvery(
        modelType: String?, gpu: String = Qwen4ExpInexactOptIn.gpuName,
        device: DeviceType = Device.defaultDevice().deviceType,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int? {
        guard
            let raw = environment[batchFlag]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return nil }
        guard device == .gpu, environment[everyFlag] == nil, let modelType else { return nil }
        let type = modelType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard Qwen4ExpInexactOptIn.qualified(modelType: type, gpu: gpu) else { return nil }
        if ["1", "true", "yes", "on"].contains(raw) { return 2 }
        guard let value = Int(raw), (2 ... 8).contains(value) else { return nil }
        return value
    }

    /// Group up to three layers only when the GPU is still behind. An explicit
    /// layer stride (including 1) or `DARKBLOOM_QWEN4_VERIFY_COALESCE=0`
    /// keeps the fixed cadence.
    static let coalesceFlag = "DARKBLOOM_QWEN4_VERIFY_COALESCE"

    /// `maximumRows` is 1 except on exact multirow targets, whose decode and
    /// cohort verify rows keep their one-request arithmetic: only the
    /// enqueue points move. Positions must be readback-free: `[1, L]` for one
    /// row, `[B, L]` for more (`Qwen4ExpBatchedQSA.rowPositions`).
    static func plan(
        batchSize: Int, sequenceWidth: Int, hasEmbeddings: Bool, hasPositions: Bool,
        positionsAreCanonicalText: Bool = false, rowPositionsAreCanonicalText: Bool = false,
        caches: [any CBv2AttendingLayerCache], maximumRows: Int = 1, verifyLayers: Int = 0,
        modelType: String = "",
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        device: DeviceType = Device.defaultDevice().deviceType,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Plan? {
        let rowLimit = environment[multirowFlag, default: "1"] == "0" ? 1 : maximumRows
        guard enabled(environment: environment), (1 ... max(1, rowLimit)).contains(batchSize),
            (1 ... 6).contains(sequenceWidth), !hasEmbeddings,
            !hasPositions
                || (batchSize == 1 ? positionsAreCanonicalText : rowPositionsAreCanonicalText),
            !caches.isEmpty
        else { return nil }
        let native = caches.compactMap { $0 as? PagedLayerCache }
        guard native.count == caches.count,
            native.allSatisfy({ $0.rows.count == batchSize && !$0.qwen4HasWriteFault })
        else { return nil }
        guard !(batchSize == 1 && sequenceWidth == 1 && plainSingleCBForModelInProcess(modelType))
        else {
            return nil
        }
        let batch = batchEvery(
            modelType: modelType, gpu: gpu, device: device, environment: environment)
        // Chained decode carries deferred host-backed fills tuned for per-layer
        // submissions; keep its parent cadence.
        let batched = batch != nil && CBv2DeferredHostFill.current == nil
        let verifyEligible =
            verifyLayers > 4 && batchSize == 1
            && (2 ... 4).contains(sequenceWidth) && environment[everyFlag] == nil
            && CBv2DeferredHostFill.current == nil && device == .gpu
        let verifyWanted = verifyEligible && environment[coalesceFlag, default: "1"] == "1"
        return Plan(
            batchSize: batchSize, sequenceWidth: sequenceWidth, caches: native,
            every: batched ? batch! : every(environment: environment),
            verifyLayers: verifyWanted ? verifyLayers : 0, batched: batched)
    }

    final class Plan {
        let batchSize: Int
        let sequenceWidth: Int
        let caches: [PagedLayerCache]
        let every: Int
        /// True when the qualified `batchFlag` cadence is on (not the parent
        /// `everyFlag` lab stride).
        let batched: Bool
        private var layersSinceSubmit = 0

        private var failed = false
        private var verifyLayersLeft: Int
        /// Visible to the safety tests: whether the verify-layers throttle is
        /// active for this plan.
        var tracksVerifyLayers: Bool { verifyLayersLeft > 0 }
        private var recent: (MLXArray?, MLXArray?, MLXArray?, MLXArray?) = (nil, nil, nil, nil)
        private let sharedFaultCache: PagedLayerCache?

        init(
            batchSize: Int = 1, sequenceWidth: Int, caches: [PagedLayerCache], every: Int = 1,
            verifyLayers: Int = 0, batched: Bool = false
        ) {
            self.batchSize = batchSize
            self.sequenceWidth = sequenceWidth
            self.caches = caches
            self.every = max(1, every)
            self.batched = batched
            self.verifyLayersLeft = verifyLayers
            // Pool identity is fixed. Each pool shares a single write-fault latch.
            if verifyLayers > 0, let first = caches.first,
                caches.allSatisfy({ $0.poolIdentity == first.poolIdentity })
            {
                sharedFaultCache = first
            } else {
                sharedFaultCache = nil
            }
        }

        private var healthy: Bool {
            if let sharedFaultCache { return !sharedFaultCache.qwen4HasWriteFault }
            return caches.allSatisfy { !$0.qwen4HasWriteFault }
        }

        /// Enqueue the current valid layer or let the next one consume it. The
        /// engine continues to own final evaluation roots, recurrent commit,
        /// page fences and retirement.
        @discardableResult
        func submit(_ hidden: MLXArray, paired: MLXArray? = nil) -> Bool {
            guard !failed else { return false }
            layersSinceSubmit += 1
            guard layersSinceSubmit >= every else {
                if batched { Qwen4ExpLayerSubmissionInvocation.recordBatchedHeld() }
                return false
            }
            if verifyLayersLeft > 0 {
                if batched {
                    // Count the layers this group consumes, and always let the
                    // final group submit. If the oldest of four submitted
                    // branches is unfinished, hold at most two layers past the
                    // stride, then submit (the parent's three-layer cap for a
                    // stride of one).
                    let lastGroup = verifyLayersLeft <= layersSinceSubmit
                    if !lastGroup, layersSinceSubmit < every + 2, let oldest = recent.0 {
                        var ready = false
                        if _mlx_array_is_available(&ready, oldest.ctx) == 0 && !ready {
                            Qwen4ExpLayerSubmissionInvocation.recordBatchedHeld()
                            return false
                        }
                    }
                    verifyLayersLeft -= layersSinceSubmit
                } else {
                    verifyLayersLeft -= 1
                    // Keep the first four submissions and the final one. If even
                    // the oldest of four submitted branches is unfinished, three
                    // newer submissions are queued behind it. Check once per
                    // boundary, never wait. A ready branch or probe error submits.
                    if verifyLayersLeft > 0, layersSinceSubmit < 3, let oldest = recent.0 {
                        var ready = false
                        if _mlx_array_is_available(&ready, oldest.ctx) == 0 && !ready {
                            return false
                        }
                    }
                }
            }
            layersSinceSubmit = 0
            guard hidden.ndim == 3, hidden.dim(0) == batchSize,
                hidden.dim(1) == sequenceWidth, healthy
            else { return false }
            // Chained decode can reference unfilled host-backed PLE inputs.
            // Drain registered fills, but leave the engine's scope OPEN so
            // later layers can register more. Never submit a stale placeholder.
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            guard healthy else { return false }
            do {
                try withError { error in
                    if let paired, paired.ndim == 3, paired.shape3 == hidden.shape3,
                        paired.dtype == hidden.dtype
                    {
                        // Both independent four-row MoEs enter the same command buffer.
                        asyncEval([hidden, paired])
                    } else {
                        asyncEval([hidden])
                    }
                    try error.check()
                }
            } catch {
                // Stop early submissions on this plan. The engine retains the
                // original roots for its final checked evaluation.
                failed = true
                return false
            }
            if verifyLayersLeft > 0 {
                recent = (recent.1, recent.2, recent.3, hidden)
            }
            Qwen4ExpLayerSubmissionInvocation.record(width: sequenceWidth, batched: batched)
            return true
        }
    }
}

/// Numeric path witness. It contains no prompt, token, tensor or user content.
public enum Qwen4ExpLayerSubmissionInvocation {
    private static let lock = NSLock()
    #if canImport(os)
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4LayerSubmission")
    #else
    private static let logger = LinuxLogger(
        subsystem: "darkbloom", category: "Qwen4LayerSubmission")
    #endif
    private static let diagnoseFirst =
        Qwen4ExpEnvironment.snapshot[
            "DARKBLOOM_QWEN4_LAYER_ASYNC_DIAGNOSTICS"] == "1"
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var batchedSubmits = 0
    nonisolated(unsafe) private static var batchedHeld = 0
    static func record(width: Int, batched: Bool = false) {
        let first = lock.withLock {
            calls += 1
            if batched { batchedSubmits += 1 }
            return calls == 1
        }
        if first && diagnoseFirst {
            // Numeric enqueue witness only. Completed output/state and request
            // semantics still require their independent qualification gates.
            logger.info(
                "qwen4_layer_async first_submitted_layer=1 width=\(width, privacy: .public) batched=\(batched)"
            )
        }
    }
    static func recordBatchedHeld() { lock.withLock { batchedHeld += 1 } }
    public static func snapshot() -> Int { lock.withLock { calls } }
    /// Qualified batched-plan submissions and the layer calls they held back,
    /// for the parity/attribution tests and build-profile evidence.
    public static func batchSnapshot() -> (submits: Int, held: Int) {
        lock.withLock { (batchedSubmits, batchedHeld) }
    }
}
