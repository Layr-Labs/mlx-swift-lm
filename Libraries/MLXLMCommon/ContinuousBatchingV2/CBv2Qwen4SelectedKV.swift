import MLX

/// Optional native-paging seam. Indices are absolute token positions, packed
/// in the caller's exact attention traversal order; -1 requests a zero row.
/// The returned independent typed buffers live only through this engine step.
/// Implementations must order the read after writes AND before later writes.
public protocol CBv2Qwen4SelectedKVCache: CBv2Qwen4GatheredCache {
    func qwen4CanGatherSelectedKV(keys: MLXArray, values: MLXArray) -> Bool
    func qwen4UpdateAndGatherSelectedKV(
        keys: MLXArray, values: MLXArray, tokenIndices: MLXArray
    ) -> (keys: MLXArray, values: MLXArray)
    /// Whether `qwen4UpdateAndGatherSelectedBlocks` can serve this window.
    /// Checked before any write.
    func qwen4CanGatherSelectedBlocks(keys: MLXArray, values: MLXArray) -> Bool
    /// `qwen4UpdateAndGatherSelectedKV` with the token indices computed in
    /// the gather from the window's selected 4-token blocks (`[1, W, 512]`
    /// int32, chronological; the window's first query at `queryOffset`):
    /// per query, the selected blocks' rows then the incomplete tail, invalid
    /// slots zero. The same rows, one launch.
    func qwen4UpdateAndGatherSelectedBlocks(
        keys: MLXArray, values: MLXArray, selectedBlocks: MLXArray, queryOffset: Int
    ) -> (keys: MLXArray, values: MLXArray)
}

extension CBv2Qwen4SelectedKVCache {
    public func qwen4CanGatherSelectedBlocks(keys: MLXArray, values: MLXArray) -> Bool { false }
    public func qwen4UpdateAndGatherSelectedBlocks(
        keys: MLXArray, values: MLXArray, selectedBlocks: MLXArray, queryOffset: Int
    ) -> (keys: MLXArray, values: MLXArray) {
        preconditionFailure(
            "qwen4UpdateAndGatherSelectedBlocks without qwen4CanGatherSelectedBlocks")
    }
}

extension PagedLayerCache: CBv2Qwen4SelectedKVCache {}
