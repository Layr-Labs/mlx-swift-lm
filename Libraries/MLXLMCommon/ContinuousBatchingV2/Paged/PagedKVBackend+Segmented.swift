import MLX

extension PagedKVBackend {
    /// Backing grows in segments of this many bytes as admitted demand grows.
    public static let servingSegmentBytes = PagedKVSegmentLayout.defaultTargetBytes

    /// Ten full A3B layers can exceed 17 bindings at 32K tokens with 64 MiB segments.
    static func segmentTarget(
        modelType: String?, maxLength: Int, grant: Int,
        gpu: @autoclosure () -> String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int {
        guard let modelType, maxLength >= 32_768, grant >= 512 << 20,
            Qwen4ExpInexactOptIn.qualified(modelType: modelType, gpu: gpu())
        else { return servingSegmentBytes }
        switch environment["DARKBLOOM_QWEN4_PAGED_SEGMENT_MIB"] {
        case nil, "512": return 512 << 20
        default: return servingSegmentBytes
        }
    }

    /// The serving pool, built one way for every owner (the provider's engine
    /// and the cluster's stage hosts). The caller has already admitted this
    /// grant: the pool starts empty and follows it, with no second
    /// physical-RAM fraction, eager-pool budget or model-demand ceiling.
    /// Native construction validates dtype, owner/borrower geometry, window
    /// rings, per-segment Metal buffer limits and kernel addressability; a
    /// packed `quantization` also validates every quantized layer's format.
    public static func segmented(
        admittedGrantBytes: Int,
        layerKinds: [CBv2LayerKind],
        layerDTypes: [DType],
        maxPrefillChunk: Int,
        nominalMaxSequenceLength: Int,
        maxBufferLength: Int,
        quantization: PagedKVQuantizationConfig? = nil,
        nativeLayerIndices: Set<Int> = [],
        residentPrefixCache: CBv2PagedPrefixCacheConfig? = nil,
        sharedRadixPrefixCache: CBv2PagedSharedRadixConfig? = nil,
        modelType: String? = nil
    ) throws -> PagedKVBackend {
        try PagedKVBackend(
            layerKinds: layerKinds,
            config: PagedKVPoolConfig(
                capacityBytes: admittedGrantBytes,
                dtype: layerDTypes.first ?? .float16,
                maxPrefillChunk: maxPrefillChunk,
                nominalMaxSequenceLength: nominalMaxSequenceLength,
                maxBufferLength: maxBufferLength,
                segmentSizeBytes: segmentTarget(
                    modelType: quantization == nil ? modelType : nil,
                    maxLength: nominalMaxSequenceLength, grant: admittedGrantBytes),
                layerDTypes: layerDTypes,
                quantization: quantization,
                nativeLayerIndices: nativeLayerIndices),
            slabCommitment: .atFirstAdmission,
            residentPrefixCache: residentPrefixCache,
            sharedRadixPrefixCache: sharedRadixPrefixCache)
    }

    /// The storage keys `segmented` derives for these layers, in storage order,
    /// before the pool exists, so a caller can size its grant from their real
    /// bytes per token (`PagedKVGroupKey.bytesPerToken`).
    public static func segmentedGroupKeys(
        layerKinds: [CBv2LayerKind], layerDTypes: [DType],
        quantization: PagedKVQuantizationConfig?, nativeLayerIndices: Set<Int> = []
    ) -> [PagedKVGroupKey] {
        PagedKVGroupKey.storageKeys(
            layerKinds: layerKinds, dtypes: layerDTypes, separateWindow: true,
            quantization: quantization, nativeLayerIndices: nativeLayerIndices)
    }
}
