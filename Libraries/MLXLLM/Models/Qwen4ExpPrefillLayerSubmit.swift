// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLXLMCommon

/// Qwen4 A3B prompt-step layer submission: the engine submits a prompt step's
/// graph at every layer boundary as it builds it (`CBv2PromptLayerSubmissionModel`,
/// `CBv2LayerSubmission` at stride 1 in steps carrying prompt work), so the GPU
/// runs the first layers while the host builds the rest. QUAL's served A/B
/// (f17-lsp, the shared env switches on the wr bin): the prefill step 35.4 ->
/// 31.3 ms hot and 58.7 -> 47.5 / 66.2 -> 54.7 ms after 0.5 / 2 s idle, tokens
/// identical. Evaluation order only: BIT-IDENTICAL. Decode-only steps keep
/// Qwen4's own submission. `qwen4_moe` by default; an on word extends it to
/// Flash-Next; `DARKBLOOM_QWEN4_PREFILL_LAYER_SUBMIT=0` (also `false/no/off`, read
/// once) keeps whole-graph prompt steps. An explicit engine config stride or
/// `DARKBLOOM_CBV2_LAYER_SUBMIT` still wins.
enum Qwen4ExpPrefillLayerSubmit {
    static let environmentKey = "DARKBLOOM_QWEN4_PREFILL_LAYER_SUBMIT"

    /// Layers at the start of a prompt window that also submit at their own end
    /// (`CBv2LayerSubmission.modelBoundary`), ahead of the first attention
    /// layer's boundary. Evaluation order only: the same kernels in the same
    /// graph order. `DARKBLOOM_QWEN4_PREFILL_EARLY_LAYERS=0` keeps the engine's
    /// boundaries alone.
    static let earlyLayers: Int = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_EARLY_LAYERS"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)), value >= 0
        else { return 3 }
        return min(value, 40)
    }()

    /// Tests only: the switch for models built in this scope.
    @TaskLocal static var enabledOverride: Bool?

    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return false }
        if let enabledOverride { return enabledOverride && modelType.hasPrefix("qwen4_moe") }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }
}

extension Qwen4ExpTextModel: CBv2PromptLayerSubmissionModel {
    public var cbv2SubmitsPromptLayersEarly: Bool { submitsPromptLayersEarly }
}

extension Qwen4ExpModel: CBv2PromptLayerSubmissionModel {
    public var cbv2SubmitsPromptLayersEarly: Bool { languageModel.cbv2SubmitsPromptLayersEarly }
}
