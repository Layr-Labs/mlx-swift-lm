// CBv2LayerSubmission.swift
//
// Early layer submission for step graphs that are built while the GPU idles.

import Foundation
import MLX

/// Submits a step's graph a few layers at a time while the engine builds it,
/// so the GPU can run the first layers while the host builds the rest.
///
/// Only the engine opens a scope, around steps that do not chain: MTP rounds
/// and `executeMixed`. Chained decode already builds while its predecessor
/// runs. Layer caches call `layerBoundary` before they attend; consecutive
/// calls for one layer count once. The design premise is that only the points
/// where command buffers are committed move: kernels, their inputs and the
/// order of every paged slab access are fixed by graph edges (the group write
/// fence chain), as with Qwen4's own layer submission
/// (`Qwen4ExpLayerSubmission`).
///
/// The stride is per engine (`CBv2EngineLoopConfig.layerSubmissionStride`);
/// nil takes `DARKBLOOM_CBV2_LAYER_SUBMIT` (unset or `0`: off).
///
/// Decode-only by default: unless `CBv2EngineLoopConfig.layerSubmissionIncludesPrefill`
/// is true (nil takes `DARKBLOOM_CBV2_LAYER_SUBMIT_PREFILL`; only `1`, `true`,
/// `yes` or `on` is true), every step that carries prompt work keeps
/// whole-graph submission, so only decode work (MTP rounds, decode-only
/// unchained steps) submits early.
public final class CBv2LayerSubmission {
    static let flag = "DARKBLOOM_CBV2_LAYER_SUBMIT"
    static let prefillFlag = "DARKBLOOM_CBV2_LAYER_SUBMIT_PREFILL"
    private static let threadKey = "darkbloom.cbv2.layerSubmission"

    static let configuredStride = CBv2LayerSubmission.stride(
        ProcessInfo.processInfo.environment[flag])
    static let configuredIncludesPrefill = CBv2LayerSubmission.includesPrefill(
        ProcessInfo.processInfo.environment[prefillFlag])

    static func stride(_ raw: String?) -> Int {
        guard let raw, let value = Int(raw.trimmingCharacters(in: .whitespaces)), value > 0
        else { return 0 }
        return min(value, 1 << 16)
    }

    /// `1`, `true`, `yes` or `on` (trimmed, any case) also submits early in
    /// steps that carry prompt work; unset or anything else keeps layer
    /// submission to decode work.
    static func includesPrefill(_ raw: String?) -> Bool {
        guard let raw else { return false }
        return ["1", "true", "yes", "on"].contains(
            raw.trimmingCharacters(in: .whitespaces).lowercased())
    }

    static var current: CBv2LayerSubmission? {
        Thread.current.threadDictionary[threadKey] as? CBv2LayerSubmission
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var openScopes = 0
    nonisolated(unsafe) private static var submittedTotal = 0

    /// Partial submissions issued by every scope in this process.
    public static func submissionCount() -> Int { lock.withLock { submittedTotal } }

    let stride: Int
    private let mayEvaluate: () -> Bool
    private var layers = 0
    private var lastLayer: Int?
    /// Partial submissions issued in this scope.
    private(set) var submissions = 0
    /// Partial submissions attempted in this scope, failed ones included.
    private(set) var attempts = 0
    /// A partial submission failed. Later layers no longer submit, and the
    /// step's own evaluation reports the error where it did before.
    private(set) var failed = false

    private init(stride: Int, mayEvaluate: @escaping () -> Bool) {
        self.stride = stride
        self.mayEvaluate = mayEvaluate
    }

    /// Runs `body` with a scope open on this thread. Without a positive
    /// stride, or inside an open scope, `body` runs unchanged.
    /// `mayEvaluate` is checked before every partial submission.
    /// `afterFailedSubmission` runs when `body` throws after at least one
    /// attempted partial submission, before the error propagates.
    static func withScope<R>(
        stride: Int, mayEvaluate: @escaping () -> Bool,
        afterFailedSubmission: () -> Void,
        _ body: () throws -> R
    ) rethrows -> R {
        guard stride > 0, current == nil else { return try body() }
        let scope = CBv2LayerSubmission(stride: stride, mayEvaluate: mayEvaluate)
        Thread.current.threadDictionary[threadKey] = scope
        lock.withLock { openScopes += 1 }
        defer {
            lock.withLock { openScopes -= 1 }
            Thread.current.threadDictionary.removeObject(forKey: threadKey)
        }
        do {
            return try body()
        } catch {
            if scope.attempts > 0 { afterFailedSubmission() }
            throw error
        }
    }

    /// Layer caches call this before they attend, with the arrays the layer
    /// is about to consume.
    static func layerBoundary(layer: Int, _ arrays: @autoclosure () -> [MLXArray]) {
        guard lock.withLock({ openScopes > 0 }), let scope = current else { return }
        scope.boundary(layer: layer, arrays())
    }

    /// A model's own submission point inside a prompt step (before its first
    /// attention layer has reached `layerBoundary`): the same partial
    /// submission, outside the per-attention-layer stride count. Evaluation
    /// order only. A no-op without an open scope.
    public static func modelBoundary(_ arrays: @autoclosure () -> [MLXArray]) {
        guard lock.withLock({ openScopes > 0 }), let scope = current else { return }
        guard !scope.failed, scope.mayEvaluate() else { return }
        scope.enqueue(arrays())
    }

    private func boundary(layer: Int, _ arrays: [MLXArray]) {
        guard layer != lastLayer else { return }
        lastLayer = layer
        defer { layers += 1 }
        guard !failed, layers % stride == 0, mayEvaluate() else { return }
        enqueue(arrays)
    }

    private func enqueue(_ arrays: [MLXArray]) {
        // A model may hold host-backed inputs that are not filled yet.
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        guard mayEvaluate() else { return }
        let start = CBv2StepProfiler.enabled ? lmWallTimeNow() : 0
        attempts += 1
        do {
            try withError { error in
                asyncEval(arrays)
                try error.check()
            }
            submissions += 1
            Self.lock.withLock { Self.submittedTotal += 1 }
        } catch {
            failed = true
        }
        if CBv2StepProfiler.enabled {
            CBv2StepProfiler.record(
                "v2.layer.submit", seconds: lmWallTimeNow() - start)
        }
    }
}

extension EngineLoopV2 {
    /// Opens a layer-submission scope around one unchained step's graph
    /// construction and submission. Native-tracked engines, step-owned paged
    /// attention, native paged bindings and attention capture keep whole-graph
    /// submission. `promptWork` is read only for decode-only submission.
    func withLayerSubmission<R>(
        promptWork: @autoclosure () -> Bool = false, _ body: () throws -> R
    ) rethrows -> R {
        if submitsPromptLayersEarly, config.layerSubmissionStride == nil,
            CBv2LayerSubmission.configuredStride == 0
        {
            return try withPromptLayerSubmission(promptWork: promptWork(), body)
        }
        let stride = config.layerSubmissionStride ?? CBv2LayerSubmission.configuredStride
        guard stride > 0 else { return try body() }
        let pool = (backend as? PagedKVBackend)?.pool
        guard nativeShutdownState == nil, attentionMetadata == nil, attentionPacket == nil,
            pool?.usesStepOwnedAttention != true, pool?.nativeModelBinding == nil
        else { return try body() }
        guard
            config.layerSubmissionIncludesPrefill ?? CBv2LayerSubmission.configuredIncludesPrefill
                || !promptWork()
        else {
            layerSubmissionPromptStepsKept += 1
            return try body()
        }
        layerSubmissionScopeSteps += 1
        return try CBv2LayerSubmission.withScope(
            stride: stride,
            mayEvaluate: { !(pool?.writeValidation.isFaulted ?? false) },
            afterFailedSubmission: { Stream.gpu.synchronize() },
            body)
    }

    /// True when any row of `plan` feeds prompt (or recomputed) tokens: more
    /// than one token of its planned range was already known, the
    /// scheduler's own prefill-row test before its optimistic advance. A row
    /// without a record counts as prompt work. The answer only chooses
    /// whether the step submits early, never what it runs.
    func planCarriesPromptWork(_ plan: CBv2StepPlan) -> Bool {
        plan.assignments.contains { assignment in
            guard let rec = scheduler.record(for: assignment.id) else { return true }
            let start = rec.numComputedTokens - assignment.numTokens
            return rec.effectiveTokenCount - start > 1
        }
    }
}

// MARK: - Prompt-step layer submission (`CBv2PromptLayerSubmissionModel`)

extension EngineLoopV2 {
    /// `withLayerSubmission` for a model that submits its prompt steps early: the
    /// same exclusions (native tracking, metadata / packet observers, step-owned
    /// attention, native bindings), stride 1, prompt steps only. Decode-only
    /// steps run their body as today (the model's own scheduling).
    fileprivate func withPromptLayerSubmission<R>(
        promptWork: Bool, _ body: () throws -> R
    ) rethrows -> R {
        let pool = (backend as? PagedKVBackend)?.pool
        guard promptWork, nativeShutdownState == nil, attentionMetadata == nil,
            attentionPacket == nil, pool?.usesStepOwnedAttention != true,
            pool?.nativeModelBinding == nil
        else { return try body() }
        layerSubmissionScopeSteps += 1
        return try CBv2LayerSubmission.withScope(
            stride: 1,
            mayEvaluate: { !(pool?.writeValidation.isFaulted ?? false) },
            afterFailedSubmission: { Stream.gpu.synchronize() },
            body)
    }
}
