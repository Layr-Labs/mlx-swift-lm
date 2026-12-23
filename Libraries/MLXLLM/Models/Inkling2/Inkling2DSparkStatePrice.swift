import Foundation
import MLXLMCommon

/// What one request's DSpark state holds at most while its queued feature rows are bounded
/// (`Inkling2DSparkDrafter.boundedRowsEnabled`): `bytesPerToken * (tokens + paddingTokens)`.
///
/// Only the full-attention layers' context K/V grows with the request. Everything else is
/// constant and sits in the padding:
/// - the sliding layers' rings and the private pool's segment rounding;
/// - feature rows of prompt chunks: one chunk queued, one in flight, and each once more while
///   it is joined and projected;
/// - decoded rows still queued. Each can be a view that keeps its whole step's rows alive, so
///   each is charged as a step of `maximumStepRows` rows.
struct Inkling2DSparkStatePrice: Equatable {
    /// Inkling 2's fixed prefill grid; no prompt step observes more rows of one request.
    static let promptChunkRows = 2_048
    static let maximumStepRows = 64

    let bytesPerToken: Int
    let paddingTokens: Int

    init(_ c: Inkling2DSparkConfiguration) {
        let layer = 2 * c.numKeyValueHeads * c.headDim * 2
        let sliding = (0 ..< c.numHiddenLayers).filter { c.isLocal(layer: $0) }.count
        let growing = layer * max(1, c.numHiddenLayers - sliding)
        // One poison page per 32 and each segment's own allocation rounding.
        bytesPerToken = growing + growing / 16
        let ring = layer * (c.slidingWindowSize + Inkling2DSparkDrafter.contextChunk + 256)
        let segments = 2 * 16 * 1024 * 1024
        let row = c.featureWidth * 2
        let fixed =
            sliding * (ring + ring / 16) + segments
            + row * (4 * Self.promptChunkRows)
            + row * (Inkling2DSparkDrafter.boundedRowLimit * Self.maximumStepRows)
        paddingTokens = c.blockSize + (fixed + bytesPerToken - 1) / bytesPerToken
    }
}
