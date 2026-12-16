import Foundation
import MLX
import MLXLMCommon
import os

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

    /// `maximumRows` is 1 except on exact multirow targets, whose decode and
    /// cohort verify rows keep their one-request arithmetic: only the
    /// enqueue points move.
    static func plan(
        batchSize: Int, sequenceWidth: Int, hasEmbeddings: Bool, hasPositions: Bool,
        positionsAreCanonicalText: Bool = false,
        caches: [any CBv2AttendingLayerCache], maximumRows: Int = 1,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Plan? {
        let rowLimit = environment[multirowFlag, default: "1"] == "0" ? 1 : maximumRows
        guard enabled(environment: environment), (1 ... max(1, rowLimit)).contains(batchSize),
            (1 ... 6).contains(sequenceWidth), !hasEmbeddings,
            !hasPositions || (batchSize == 1 && positionsAreCanonicalText), !caches.isEmpty
        else { return nil }
        let native = caches.compactMap { $0 as? PagedLayerCache }
        guard native.count == caches.count,
            native.allSatisfy({ $0.rows.count == batchSize && !$0.qwen4HasWriteFault })
        else { return nil }
        return Plan(
            batchSize: batchSize, sequenceWidth: sequenceWidth, caches: native,
            every: every(environment: environment))
    }

    final class Plan {
        let batchSize: Int
        let sequenceWidth: Int
        let caches: [PagedLayerCache]
        let every: Int
        private var layersSinceSubmit = 0

        init(batchSize: Int = 1, sequenceWidth: Int, caches: [PagedLayerCache], every: Int = 1) {
            self.batchSize = batchSize
            self.sequenceWidth = sequenceWidth
            self.caches = caches
            self.every = max(1, every)
        }

        /// Enqueue only the current valid layer (every `every`-th call). The
        /// engine continues to own final evaluation roots, recurrent commit,
        /// page fences and retirement.
        @discardableResult
        func submit(_ hidden: MLXArray) -> Bool {
            layersSinceSubmit += 1
            guard layersSinceSubmit >= every else { return false }
            layersSinceSubmit = 0
            guard hidden.ndim == 3, hidden.dim(0) == batchSize, hidden.dim(1) == sequenceWidth,
                caches.allSatisfy({ !$0.qwen4HasWriteFault })
            else { return false }
            // Chained decode can reference unfilled host-backed PLE inputs.
            // Drain registered fills, but leave the engine's scope OPEN so
            // later layers can register more. Never submit a stale placeholder.
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            guard caches.allSatisfy({ !$0.qwen4HasWriteFault }) else { return false }
            asyncEval(hidden)
            Qwen4ExpLayerSubmissionInvocation.record(width: sequenceWidth)
            return true
        }
    }
}

/// Numeric path witness. It contains no prompt, token, tensor or user content.
public enum Qwen4ExpLayerSubmissionInvocation {
    private static let lock = NSLock()
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4LayerSubmission")
    private static let diagnoseFirst =
        Qwen4ExpEnvironment.snapshot[
            "DARKBLOOM_QWEN4_LAYER_ASYNC_DIAGNOSTICS"] == "1"
    nonisolated(unsafe) private static var calls = 0
    static func record(width: Int) {
        let first = lock.withLock {
            calls += 1
            return calls == 1
        }
        if first && diagnoseFirst {
            // Numeric enqueue witness only. Completed output/state and request
            // semantics still require their independent qualification gates.
            logger.info(
                "qwen4_layer_async first_submitted_layer=1 width=\(width, privacy: .public)")
        }
    }
    public static func snapshot() -> Int { lock.withLock { calls } }
}
