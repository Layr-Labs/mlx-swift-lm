import MLX

extension PagedKVBackend {
    static let stridedSegmentWriteKey = "DARKBLOOM_CBV2_STRIDED_SEGMENT_WRITE"

    static func usesStridedSegmentWrites(
        modelType: String?, gpu: String, layers: [CBv2LayerKind], environment: [String: String]
    ) -> Bool {
        guard environment[stridedSegmentWriteKey] == "1", gpu == "Apple M5 Ultra",
            let modelType, Qwen4ExpInexactOptIn.qualified(modelType: modelType, gpu: gpu),
            layers.count == 10
        else { return false }
        return layers.enumerated().allSatisfy { index, layer in
            layer.modelLayerIndex == 4 * index + 3 && layer.attention == .full
                && layer.kvHeads == 2 && layer.queryHeads == 16 && layer.headDim == 256
                && layer.valueHeadDim == 256 && layer.qwen4IndexerCompressRatio == 4
                && layer.sharesKVWithLayer == nil && !layer.hasSinks && !layer.isBidirectional
        }
    }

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

    /// Default-on switch for one padded-quantum tail segment (`0`/`false`/`no`/`off` disables).
    public static let segmentTailEnvironmentKey = "DARKBLOOM_QWEN4_PAGED_SEGMENT_TAIL"

    /// Exact gate for `.boundedQuantum`: qualified long-context A3B on M5 with
    /// the 512 MiB segment target unless explicitly disabled via
    /// `DARKBLOOM_QWEN4_PAGED_SEGMENT_TAIL=0` (or `false`/`no`/`off`).
    /// Everything else keeps the parent power-of-two layout byte for byte; a
    /// `DARKBLOOM_QWEN4_PAGED_SEGMENT_MIB=64` rollback also restores it.
    static func segmentTailPolicy(
        modelType: String?, maxLength: Int, grant: Int, segmentSizeBytes: Int,
        gpu: @autoclosure () -> String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> PagedKVSegmentTailPolicy {
        let raw = environment[segmentTailEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let disabled = raw == "0" || raw == "false" || raw == "no" || raw == "off"
        guard let modelType, maxLength >= 32_768, grant >= 512 << 20,
            segmentSizeBytes == 512 << 20,
            Qwen4ExpInexactOptIn.qualified(modelType: modelType, gpu: gpu()),
            !disabled
        else { return .powerOfTwo }
        return .boundedQuantum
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
        modelType: String? = nil,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpuName: String? = nil
    ) throws -> PagedKVBackend {
        let effectiveModelType = quantization == nil ? modelType : nil
        let resolvedGPU = gpuName ?? Qwen4ExpInexactOptIn.gpuName
        let target = segmentTarget(
            modelType: effectiveModelType, maxLength: nominalMaxSequenceLength,
            grant: admittedGrantBytes, gpu: resolvedGPU, environment: environment)
        let tailPolicy = segmentTailPolicy(
            modelType: effectiveModelType, maxLength: nominalMaxSequenceLength,
            grant: admittedGrantBytes, segmentSizeBytes: target, gpu: resolvedGPU,
            environment: environment)
        var config = PagedKVPoolConfig(
            capacityBytes: admittedGrantBytes,
            dtype: layerDTypes.first ?? .float16,
            maxPrefillChunk: maxPrefillChunk,
            nominalMaxSequenceLength: nominalMaxSequenceLength,
            maxBufferLength: maxBufferLength,
            segmentSizeBytes: target,
            layerDTypes: layerDTypes,
            quantization: quantization,
            nativeLayerIndices: nativeLayerIndices,
            segmentTailPolicy: tailPolicy)
        config.stridedSegmentWrites = usesStridedSegmentWrites(
            modelType: effectiveModelType, gpu: resolvedGPU, layers: layerKinds,
            environment: environment)
        return try PagedKVBackend(
            layerKinds: layerKinds, config: config,
            slabCommitment: .atFirstAdmission,
            residentPrefixCache: residentPrefixCache,
            sharedRadixPrefixCache: sharedRadixPrefixCache, environment: environment)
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
