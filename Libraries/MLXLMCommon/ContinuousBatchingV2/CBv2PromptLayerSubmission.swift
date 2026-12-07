// CBv2PromptLayerSubmission.swift
//
// Opt-in seam (Qwen4 A3B today): a model whose engine submits the layers of
// steps that carry prompt work early by default (`CBv2LayerSubmission`, stride
// 1), when neither the engine config nor `DARKBLOOM_CBV2_LAYER_SUBMIT` chose a
// stride. Decode-only steps keep their own scheduling. Evaluation order only:
// every step computes what it computed.

import Foundation

/// A model that asks for early layer submission in its prompt steps. Models
/// that do not conform (or answer false) keep the shared default.
public protocol CBv2PromptLayerSubmissionModel: AnyObject {
    /// True: steps carrying prompt work submit at every layer boundary when the
    /// engine config and the shared environment leave the stride unset. Read
    /// once per engine loop.
    var cbv2SubmitsPromptLayersEarly: Bool { get }
}

// The adapter's forward is in SteppableAdapterV2.swift (its model is private to that file).
