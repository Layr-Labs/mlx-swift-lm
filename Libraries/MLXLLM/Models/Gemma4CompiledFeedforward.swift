import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The supported FFN's current arrays in a fixed order. This includes neither
/// attention parameters nor any KV, prefix, position, or persistence state.
struct Gemma4FeedforwardCompilationState {
    let parameters: [MLXArray]
    let modules: [Module]
    let topK: Int
    let suppliesHostRowIndices: Bool
}

private final class Gemma4WeakFeedforwardState: Updatable {
    weak var owner: Gemma4DecoderLayer?

    init(_ owner: Gemma4DecoderLayer) { self.owner = owner }

    func innerState() -> [MLXArray] {
        guard let state = owner?.feedforwardCompilationState() else {
            preconditionFailure("Gemma feed-forward topology changed during a compiled call")
        }
        return state.parameters
    }
}

/// Opaque holder so Module reflection does not expose a second parameter tree.
/// Weak state and weak closure captures avoid retaining the owning decoder.
final class Gemma4CompiledFeedforwardCache: CompiledTraceInvalidating {
    struct Middle: Equatable {
        let routing: Gemma4FusedNorms.Routing?
        let expertRows: Bool
        let exactGeGLU: Bool
        /// Whether the dense MLP's GeGLU reads its joined projection in place.
        let joinedGeGLU: Bool
        /// Whether the experts' gate, up and GeGLU are one launch.
        let expertFront: Bool
        /// Whether their down projection behind it is the short program.
        let expertDown: Bool
    }

    private struct Entry {
        // Retaining these objects prevents identity reuse after replacement.
        // They are the original child modules, not derived copies of weights.
        let modules: [Module]
        let suppliesHostRowIndices: Bool
        let middle: Middle?
        let forward: ([MLXArray]) -> [MLXArray]
    }

    private let lock = NSLock()
    private var entry: Entry?
    /// A plain-step window has the shapes of other windows and other kernels.
    private let plainStepWindows: Gemma4CompiledFeedforwardCache?

    init(plainStepWindows: Bool = true) {
        self.plainStepWindows = plainStepWindows ? .init(plainStepWindows: false) : nil
    }

    private static let enabled: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment[
                "DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD"]
        else { return true }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }()

    /// Steps whose top-K assignments reach 64 (at top-8: 8 to 16 decode rows,
    /// or 4 to 8 verification rows of two tokens) take the sorted expert path;
    /// they compile unless `DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD_SORTED` is set
    /// to something other than 1, true, yes or on.
    static let sortedEnabled = sortedEnabled(
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD_SORTED"])

    static func sortedEnabled(_ raw: String?) -> Bool {
        guard let raw else { return true }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }

    /// Tests only: replaces the environment's choice for sorted rows (nil: the
    /// environment's) in the calling task.
    @TaskLocal static var sortedOverrideForTesting: Bool?

    private static let maxCompiledRows: Int = resolveMaxCompiledRows(
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_COMPILED_FEEDFORWARD_MAX_ROWS"])

    static func resolveMaxCompiledRows(_ raw: String?) -> Int {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
            let parsed = Int(raw)
        else { return 32 }
        return max(16, min(64, parsed))
    }

    /// Tests only: replaces `maxCompiledRows` (nil: the environment's) in the calling task.
    @TaskLocal static var maxRowsOverrideForTesting: Int?

    /// Whether `[rows, width]` decode or verification input may take the trace.
    /// Width is 1...3: up to 7 rows below 64 assignments keep the unsorted
    /// expert path. Width 1 or 2 at 64 or more assignments sort inside the
    /// trace exactly as the eager graph does while within the configured row limit (with
    /// top-8, 8 to 16 decode rows or 4 to 8 two-token verification rows).
    /// A scoped batch-decode or prompt projection keeps those sorted sizes eager.
    /// Width 3 (two-draft MTP verification) takes the trace only below 64
    /// assignments, outside those scopes.
    static func admitsShape(rows: Int, width: Int, topK: Int) -> Bool {
        guard topK > 0, (1 ... 3).contains(width), rows >= 1 else { return false }
        let assignments = rows * width * topK
        if width == 3 {
            return assignments < 64
                && !Gemma4BatchDecodeProjection.active && !Gemma4PrefillProjection.active
        }
        if rows <= 7 && assignments < 64 { return true }
        return (sortedOverrideForTesting ?? sortedEnabled)
            && assignments >= 64 && rows * width <= (maxRowsOverrideForTesting ?? maxCompiledRows)
            && !Gemma4BatchDecodeProjection.active && !Gemma4PrefillProjection.active
    }

    var isCompiled: Bool { lock.withLock { entry != nil } }

    private static func canCompile(
        _ owner: Gemma4DecoderLayer, _ input: MLXArray,
        state: Gemma4FeedforwardCompilationState, isExpertPrefill: Bool
    ) -> Bool {
        Device.defaultDevice().deviceType == .gpu
            && !isExpertPrefill && input.ndim == 3 && input.dtype == .bfloat16
            && input.dim(2) == owner.config.hiddenSize
            && Self.admitsShape(rows: input.dim(0), width: input.dim(1), topK: state.topK)
            // Preserve existing per-invocation component receipts.
            && !CBv2ForwardShapeObservation.isActive
    }

    func invalidate() {
        plainStepWindows?.invalidate()
        let retired = lock.withLock {
            let retired = entry
            entry = nil
            return retired
        }
        // CompiledFunction.deinit acquires MLX's eval lock. Retire outside
        // this holder's lock to preserve the eval-lock -> holder-lock order.
        withExtendedLifetime(retired) {}
    }

    func callAsFunction(
        _ owner: Gemma4DecoderLayer, _ input: MLXArray, isExpertPrefill: Bool
    ) -> MLXArray? {
        call(owner, [input], middle: nil, isExpertPrefill: isExpertPrefill)?.first
    }

    func call(
        _ owner: Gemma4DecoderLayer, _ inputs: [MLXArray], middle: Middle?,
        isExpertPrefill: Bool
    ) -> [MLXArray]? {
        guard Self.enabled, MLXHardwareInfo.isCompiledDecodeSupported else { return nil }
        if CBv2MTPPlainStepWindow.active, let plainStepWindows {
            return plainStepWindows.call(
                owner, inputs, middle: middle, isExpertPrefill: isExpertPrefill)
        }
        // Structural fallback must also retire an older trace. Otherwise an
        // adapter or unsupported replacement would retain the old weight bank.
        guard let state = owner.feedforwardCompilationState() else {
            invalidate()
            return nil
        }
        let canCompile = Self.canCompile(
            owner, inputs[0], state: state, isExpertPrefill: isExpertPrefill)

        let result: (forward: (([MLXArray]) -> [MLXArray])?, retired: Entry?) = lock.withLock {
            var retired: Entry?
            if let current = entry,
                current.middle != middle
                    || current.suppliesHostRowIndices != state.suppliesHostRowIndices
                    || current.modules.count != state.modules.count
                    || !zip(current.modules, state.modules).allSatisfy({ $0 === $1 })
            {
                retired = current
                entry = nil
            }
            // A changed topology is retired even during prefill, training,
            // CPU execution or another call that must keep the eager path.
            guard canCompile else { return (nil, retired) }
            if let entry { return (entry.forward, retired) }
            let weights = Gemma4WeakFeedforwardState(owner)
            let created = compile(inputs: [weights], shapeless: false) {
                [weak owner] (arguments: [MLXArray]) -> [MLXArray] in
                guard let owner else {
                    preconditionFailure("Gemma feed-forward trace outlived its decoder")
                }
                if let middle {
                    let (dense, experts, weights) = owner.fusedFeedforwardMiddle(
                        arguments[0], arguments[1], arguments[2], isExpertPrefill: false,
                        routing: middle.routing, expertRows: middle.expertRows,
                        exactGeGLU: middle.exactGeGLU,
                        joinedGeGLU: middle.joinedGeGLU, expertFront: middle.expertFront,
                        expertDown: middle.expertDown)
                    return [dense, experts] + (weights.map { [$0] } ?? [])
                }
                return [owner.feedforward(arguments[0], isExpertPrefill: false)]
            }
            entry = Entry(
                modules: state.modules,
                suppliesHostRowIndices: state.suppliesHostRowIndices,
                middle: middle, forward: created)
            return (created, retired)
        }
        withExtendedLifetime(result.retired) {}
        guard let forward = result.forward else { return nil }
        // Enter MLX's eval/compile locks only after releasing the holder lock.
        return forward(inputs)
    }
}
