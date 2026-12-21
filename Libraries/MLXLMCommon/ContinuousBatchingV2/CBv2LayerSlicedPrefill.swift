// CBv2LayerSlicedPrefill.swift
//
// Default-OFF layer-sliced prompt prefill (Qwen4). A prompt chunk keeps its
// exact fixed-grid token partition, but its layer traversal is split across
// engine steps so decode rows interleave with every slice
// (`DARKBLOOM_QWEN4_PREFILL_SLICE_LAYERS=<n>`). The carry between slices is
// the model's own residual stream; every layer runs the parent arithmetic in
// the parent order, so tokens are unchanged.

import Foundation
import MLX

/// Opaque carry between slices of one prompt chunk. `payload` belongs to the
/// model that created it; `evaluationRoots` are the residual arrays the
/// engine must evaluate with the slice's step.
public final class CBv2PrefillSliceState {
    public var payload: AnyObject?
    public var evaluationRoots: [MLXArray] = []

    public init() {}
}

/// Engine-facing layer-sliced prompt seam. Models that do not conform (or
/// answer a non-positive layer count) keep the parent whole-chunk forward.
public protocol CBv2LayerSlicedPrefillSteppableModel: CBv2SteppableModel {
    var cbv2PrefillLayerCount: Int { get }

    /// Run `layersPerSlice` layers of the current chunk, resuming from `state`
    /// (fresh state: chunk start). `finished` means the chunk reached its last
    /// layer and `output` is the normal chunk output for `requirement`;
    /// otherwise `output` is a small handle that forces this slice's work and
    /// the same `state` must be passed to the next call.
    func forwardPrefillSlice(
        tokens: MLXArray,
        caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray?,
        state: CBv2PrefillSliceState,
        layersPerSlice: Int,
        forMTPHistory: Bool,
        requirement: CBv2PrefillRequirement
    ) -> (output: MLXArray, lastHidden: MLXArray?, finished: Bool)
}

/// Model-level (KVCache-shaped) twin reached through
/// `CBv2SteppableLanguageModelAdapter`.
public protocol CBv2RecurrentLayerSlicedPrefillForwardable {
    var cbv2PrefillSliceLayerCount: Int { get }

    func cbv2RecurrentPrefillSlice(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation],
        positionIds: MLXArray?,
        state: CBv2PrefillSliceState,
        layersPerSlice: Int,
        forMTPHistory: Bool,
        requirement: CBv2PrefillRequirement
    ) -> (output: MLXArray, lastHidden: MLXArray?, finished: Bool)
}
