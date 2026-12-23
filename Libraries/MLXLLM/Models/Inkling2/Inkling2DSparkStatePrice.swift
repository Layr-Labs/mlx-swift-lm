import Foundation
import MLXLMCommon

/// What one request's DSpark state holds at most while its queued feature rows are bounded
/// (`Inkling2DSparkDrafter.boundedPrice`): `bytesPerToken * (tokens + paddingTokens)`.
///
/// Per token, the full-attention layers' context K/V: once in the private pool, `roundCopies`
/// while a round's block reads it, and once more as the restored checkpoint a request starts
/// from. Everything else is constant and sits in the padding:
/// - the sliding layers' rings with the same copies of their windows;
/// - the pool's segment rounding;
/// - feature rows of prompt chunks: one chunk queued, one in flight, and each once more while
///   it is joined and projected;
/// - decoded rows still queued. Each can be a view that keeps its whole step's rows alive, so
///   each is charged as a step in which every request verifies a full block.
struct Inkling2DSparkStatePrice: Equatable {
    /// A round reads the context out of the pool's segments, puts them together and joins the
    /// block's own K/V to it. MLX's peak grows by 3.15 to 3.35 copies per token from 8K to 82K
    /// tokens (`Inkling2DSparkBoundedRowsTests.theCopiesOfARoundAndOfARestore`), in halves:
    static let roundHalfCopies = 7

    let bytesPerToken: Int
    let paddingTokens: Int

    init(_ c: Inkling2DSparkConfiguration, limits: Inkling2DSparkDrafter.StateLimits) {
        let layer = 2 * c.numKeyValueHeads * c.headDim * 2
        let sliding = (0 ..< c.numHiddenLayers).filter { c.isLocal(layer: $0) }.count
        let growing = layer * max(1, c.numHiddenLayers - sliding)
        // The pool adds one poison page per 32 and each segment's own allocation rounding.
        let copies = Self.roundHalfCopies + 2
        bytesPerToken = growing + growing / 16 + growing * copies / 2
        let ring = layer * (c.slidingWindowSize + Inkling2DSparkDrafter.contextChunk + 256)
        let window = layer * (c.slidingWindowSize + c.blockSize)
        let segments = 2 * 16 * 1024 * 1024
        let row = c.featureWidth * 2
        // 16 KiB: a small array's own allocation rounding.
        let step = row * limits.requests * c.blockSize + 16 * 1024
        let fixed =
            sliding * (ring + ring / 16 + window * copies / 2) + segments
            + row * 4 * limits.promptRows
            + step * Inkling2DSparkDrafter.boundedRowLimit
        paddingTokens = c.blockSize + (fixed + bytesPerToken - 1) / bytesPerToken
    }
}
