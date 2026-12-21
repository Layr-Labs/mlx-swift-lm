import Foundation
import MLX

/// Immutable loaded-model validation; safe to use from the provider's staging
/// queue. It never executes a model or changes assistant request state.
package final class CBv2CompleteCheckpointCodec: @unchecked Sendable {
    let identity: CBv2CompleteCheckpointIdentity
    let layerKinds: [CBv2LayerKind]
    /// Legacy/unissued paged entries keep refusing asymmetry. Only a validated
    /// contiguous layout or the actual package-issued page/store/assistant
    /// binding grants its distinct complete format.
    let unsupportedAsymmetricGeometry: Bool
    let recurrentSpec: CBv2RecurrentStateSpec?
    /// Opt-in: windowed attention rows use the historical layout and the
    /// recurrent state follows the target tensors (`pagedHistoricalRecurrentLayout`).
    let historicalRecurrent: Bool
    let kvDTypes: [DType]
    let assistant: (any CBv2MTPPrefixCheckpointCoding)?
    let qwen4Geometries: [CBv2Qwen4CheckpointGeometry]
    let admission: AdmissionV2
    /// Copied immutable layout only. Planning/staging never reads live pool maps.
    let pagedConfig: PagedKVPoolConfig?
    /// Lossy durable encoding, independent of the physical serving layout.
    let checkpointQuantization: PagedKVQuantizationConfig?
    enum HistoricalPrefillPolicy: Equatable {
        case ordinary
        case fixed(Int)
        case recompute

        /// Lossless, width-one, target-only text serving on a grid-sensitive
        /// model requires a proven fixed prefill grid (`widthOneText`).
        /// Concurrent, MTP, and quantized-KV/checkpoint serving keep
        /// `.ordinary` historical checkpoints.
        static func select(
            _ config: CBv2SchedulerConfig, needsGrid: Bool, hasMTP: Bool,
            quantizedCheckpoint: Bool, quantizedPages: Bool,
            ordinaryServing: Bool = ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA_HISTORICAL_RESTORE"] != "0"
        ) -> Self {
            if needsGrid && !ordinaryServing {
                guard !hasMTP, !quantizedCheckpoint, !quantizedPages else { return .recompute }
                return widthOneText(config)
            }
            guard needsGrid, config.maxConcurrentRequests == 1,
                !hasMTP, !quantizedCheckpoint, !quantizedPages
            else { return .ordinary }
            return widthOneText(config)
        }

        static func widthOneText(_ config: CBv2SchedulerConfig) -> Self {
            // An optional stripe is selected anew every step. A younger waiter
            // can change even the first cold forward that a restore would skip.
            guard config.maxConcurrentRequests == 1,
                config.resolvedSoloPrefillStripeTokens(isMultimodal: false) == nil,
                config.demandedLatestCheckpointMinimumTokens == nil,
                config.demandedCaptureBoundaryMinimumTokens == nil
            else { return .recompute }
            let grid = min(config.prefillChunkSize, config.maxBatchedTokensPerStep)
            return grid > 1 ? .fixed(grid) : .recompute
        }
    }
    let historicalPrefillPolicy: HistoricalPrefillPolicy
    var historicalPrefillGrid: Int? {
        guard case .fixed(let grid) = historicalPrefillPolicy else { return nil }
        return grid
    }
    let historicalLayout: CBv2HistoricalAttentionLayout?
    let contiguousLayout: CBv2HistoricalAttentionLayout?
    let glm5NextLayout: CBv2GLM5NextCompleteCheckpointLayout?
    /// Present only after the actual package-issued bank/store/assistant tuple
    /// validates. Untracked asymmetric page codecs remain refused.
    let nativePagedBinding: CBv2NativePagedModelBinding?
    var isNativePagedHistorical: Bool { nativePagedBinding != nil && historicalLayout != nil }
    var isNativePagedGLM5Next: Bool {
        nativePagedBinding?.isGLM5Next == true && glm5NextLayout != nil
    }
    var isNativePagedComplete: Bool { isNativePagedHistorical || isNativePagedGLM5Next }
    var targetTensorCount: Int {
        (contiguousLayout?.owningIndices.count ?? historicalLayout?.owningIndices.count
            ?? layerKinds.count) * 2
    }
    var backendLayout: String {
        if let glm5NextLayout {
            return glm5NextLayout.latentQuantization == nil
                ? CBv2CompleteCheckpointManifest.glm5NextPagedLayout
                : CBv2CompleteCheckpointManifest.glm5NextQuantizedPagedLayout
        }
        if checkpointQuantization != nil {
            if pagedConfig != nil {
                guard recurrentSpec != nil else {
                    return CBv2CompleteCheckpointManifest.nativeQuantizedHistoricalLayout
                }
                return assistant == nil
                    ? CBv2CompleteCheckpointManifest.nativeQuantizedPagedLayout
                    : CBv2CompleteCheckpointManifest.nativeQuantizedPagedMTPLayout
            }
            return contiguousLayout == nil
                ? CBv2CompleteCheckpointManifest.nativeQuantizedContiguousLayout
                : CBv2CompleteCheckpointManifest.nativeQuantizedContiguousHistoricalLayout
        }
        if usesQuantizedCheckpoint {
            return recurrentSpec == nil
                ? CBv2CompleteCheckpointManifest.quantizedHistoricalLayout
                : CBv2CompleteCheckpointManifest.quantizedPagedLayout
        }
        if contiguousLayout != nil {
            if !unsupportedAsymmetricGeometry {
                return CBv2CompleteCheckpointManifest.nativeContiguousHistoricalLayout
            }
            return assistant == nil
                ? CBv2CompleteCheckpointManifest.contiguousAsymmetricLayout
                : CBv2CompleteCheckpointManifest.contiguousAsymmetricMTPLayout
        }
        if isNativePagedHistorical {
            return assistant == nil
                ? CBv2CompleteCheckpointManifest.pagedAsymmetricLayout
                : CBv2CompleteCheckpointManifest.pagedAsymmetricMTPLayout
        }
        if historicalRecurrent {
            return assistant == nil
                ? CBv2CompleteCheckpointManifest.pagedHistoricalRecurrentLayout
                : CBv2CompleteCheckpointManifest.pagedHistoricalRecurrentMTPLayout
        }
        if recurrentSpec == nil { return CBv2CompleteCheckpointManifest.historicalAttentionLayout }
        return pagedConfig == nil
            ? CBv2CompleteCheckpointManifest.layout : CBv2CompleteCheckpointManifest.pagedLayout
    }
    var exportScratchBytes: Int {
        // Paged export copies shared native backing straight into the
        // provider-owned bounded Data; it creates no packing arrays.
        pagedConfig == nil ? CBv2CompleteCheckpointManifest.maximumSegmentBytes : 0
    }

    init(
        identity: CBv2CompleteCheckpointIdentity, layerKinds: [CBv2LayerKind],
        recurrentSpec: CBv2RecurrentStateSpec?, kvDTypes: [DType],
        assistant: (any CBv2MTPPrefixCheckpointCoding)?, admission: AdmissionV2,
        pagedConfig: PagedKVPoolConfig? = nil,
        checkpointQuantization: PagedKVQuantizationConfig? = nil,
        qwen4Geometries: [CBv2Qwen4CheckpointGeometry] = [],
        nativePagedBinding: CBv2NativePagedModelBinding? = nil,
        contiguousHistorical: Bool = false,
        glm5NextBackend: PagedKVBackend? = nil,
        historicalRecurrent: Bool = false,
        historicalPrefillPolicy: HistoricalPrefillPolicy = .ordinary
    ) {
        self.identity = identity
        self.historicalPrefillPolicy = historicalPrefillPolicy
        self.layerKinds = layerKinds
        let asymmetric = layerKinds.contains { $0.valueHeadDim != $0.headDim }
        self.unsupportedAsymmetricGeometry = asymmetric
        self.recurrentSpec = recurrentSpec
        // Exact native rows only: no Qwen4 side state, no lossy profile. An
        // assistant must keep its own exact history (historical coding).
        let mixedHistoricalRecurrent =
            historicalRecurrent && recurrentSpec?.layers.isEmpty == false && !asymmetric
            && pagedConfig != nil && pagedConfig?.quantization == nil
            && (assistant == nil || assistant is any CBv2HistoricalMTPPrefixCheckpointCoding)
            && qwen4Geometries.isEmpty && checkpointQuantization == nil
            && nativePagedBinding == nil && glm5NextBackend == nil
        self.kvDTypes = kvDTypes
        self.assistant = assistant
        self.qwen4Geometries = qwen4Geometries
        self.admission = admission
        self.pagedConfig = pagedConfig
        if let glm5NextBackend, let recurrentSpec, let pagedConfig,
            qwen4Geometries.isEmpty,
            assistant == nil
                || assistant?.mtpTargetIdentity
                    == glm5NextBackend.glm5NextModelBinding?.targetIdentity,
            glm5NextBackend.nativeModelBinding == nil
                || (nativePagedBinding === glm5NextBackend.nativeModelBinding
                    && nativePagedBinding?.validatesCompletePrefixCodec(
                        identity: identity,
                        layerKinds: layerKinds, layerDTypes: kvDTypes,
                        assistant: assistant.map { $0 as AnyObject }) == true)
        {
            glm5NextLayout = try? .init(
                backend: glm5NextBackend, admission: admission, layerKinds: layerKinds,
                recurrentSpec: recurrentSpec, dtypes: kvDTypes, config: pagedConfig,
                latentQuantization: CBv2CompleteCheckpointStorageQuantization.resolveGLM5Next(
                    checkpointQuantization, layerKinds: layerKinds, pagedConfig: pagedConfig,
                    assistant: assistant))
        } else {
            glm5NextLayout = nil
        }
        // EngineV2 offers every paged backend as a GLM candidate; only an
        // actual GLM layout resolves through its latent-only rule. Elsewhere an
        // exact-history assistant's tensors ride beside lossy rows only in the
        // paged recurrent MTP layout; every other assistant keeps native.
        if let glm5NextLayout {
            self.checkpointQuantization = glm5NextLayout.latentQuantization
        } else if mixedHistoricalRecurrent {
            self.checkpointQuantization = nil
        } else {
            self.checkpointQuantization = CBv2CompleteCheckpointStorageQuantization.resolve(
                checkpointQuantization, layerKinds: layerKinds, layerDTypes: kvDTypes,
                pagedConfig: pagedConfig,
                hasAssistantState: !CBv2CompleteCheckpointStorageQuantization.permitsLossyTarget(
                    besideAssistant: assistant,
                    pagedRecurrent: pagedConfig != nil && recurrentSpec != nil))
        }
        let historicalAssistant =
            assistant == nil || assistant is any CBv2HistoricalMTPPrefixCheckpointCoding
        let issuedPaged =
            asymmetric && recurrentSpec == nil && pagedConfig != nil
            && qwen4Geometries.isEmpty && historicalAssistant
            && nativePagedBinding?.validatesCompletePrefixCodec(
                identity: identity,
                layerKinds: layerKinds, layerDTypes: kvDTypes,
                assistant: assistant.map { $0 as AnyObject }) == true
        let issuedGLM =
            glm5NextLayout != nil && nativePagedBinding?.isGLM5Next == true
            && nativePagedBinding?.validatesCompletePrefixCodec(
                identity: identity,
                layerKinds: layerKinds, layerDTypes: kvDTypes,
                assistant: assistant.map { $0 as AnyObject }) == true
        self.nativePagedBinding = issuedPaged || issuedGLM ? nativePagedBinding : nil
        self.historicalLayout =
            issuedPaged
            ? try? .init(layerKinds: layerKinds, dtypes: kvDTypes, allowAsymmetric: true)
            : (!asymmetric && (recurrentSpec == nil || mixedHistoricalRecurrent)
                && pagedConfig != nil
                && (assistant == nil || mixedHistoricalRecurrent)
                ? try? .init(layerKinds: layerKinds, dtypes: kvDTypes) : nil)
        self.historicalRecurrent = mixedHistoricalRecurrent && self.historicalLayout != nil
        self.contiguousLayout =
            (asymmetric || contiguousHistorical) && recurrentSpec == nil
                && pagedConfig == nil && historicalAssistant
                && qwen4Geometries.isEmpty
            ? try? .init(layerKinds: layerKinds, dtypes: kvDTypes, allowAsymmetric: true) : nil
    }

    func tensorDescriptors(
        position: Int, qwen4: [CBv2CheckpointTensorDescriptor] = [],
        mediaTargetOnly: Bool = false
    ) throws -> [CBv2CheckpointTensorDescriptor] {
        if let glm5NextLayout {
            guard identity.isValid, position > 1, qwen4.isEmpty else {
                throw CBv2CompleteCheckpointError.incompatibleCheckpoint
            }
            var result = try glm5NextLayout.descriptors(position: position)
            if let assistant, !mediaTargetOnly {
                guard
                    let auxiliary = assistant.prefixCheckpointTensorDescriptors(
                        targetInputCount: position), !auxiliary.isEmpty
                else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
                result.append(contentsOf: auxiliary)
            }
            return result
        }
        if let completeLayout = contiguousLayout
            ?? (isNativePagedHistorical ? historicalLayout : nil)
        {
            guard identity.isValid, position > 1, qwen4.isEmpty, !mediaTargetOnly else {
                throw CBv2CompleteCheckpointError.incompatibleCheckpoint
            }
            var descriptors =
                try checkpointQuantization == nil
                ? completeLayout.tensorDescriptors(position: position)
                : checkpointTargetDescriptors(position: position)
            if let assistant {
                guard assistant is any CBv2HistoricalMTPPrefixCheckpointCoding,
                    let auxiliary = assistant.prefixCheckpointTensorDescriptors(
                        targetInputCount: position),
                    !auxiliary.isEmpty
                else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
                descriptors.append(contentsOf: auxiliary)
            }
            return descriptors
        }
        guard !unsupportedAsymmetricGeometry else {
            throw CBv2CompleteCheckpointError.incompatibleCheckpoint
        }
        guard !mediaTargetOnly || !qwen4Geometries.isEmpty else {
            throw CBv2CompleteCheckpointError.incompatibleCheckpoint
        }
        try validateQwen4Descriptors(qwen4, position: position)
        if let historicalLayout {
            guard identity.isValid, position > 1 else {
                throw CBv2CompleteCheckpointError.incompatibleCheckpoint
            }
            var descriptors =
                try usesQuantizedCheckpoint
                ? checkpointTargetDescriptors(position: position)
                : historicalLayout.tensorDescriptors(position: position)
            if historicalRecurrent {
                descriptors.append(contentsOf: try recurrentStateDescriptors())
                if assistant != nil {
                    // Media requests stay target-only and never use this layout.
                    guard !mediaTargetOnly else {
                        throw CBv2CompleteCheckpointError.incompatibleCheckpoint
                    }
                    descriptors.append(contentsOf: try assistantDescriptors(position: position))
                }
            }
            return descriptors
        }
        guard kvDTypes.count == layerKinds.count, recurrentSpec?.layers.isEmpty == false,
            identity.isValid, position > 1
        else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
        var result: [CBv2CheckpointTensorDescriptor] =
            usesQuantizedCheckpoint
            ? try checkpointTargetDescriptors(position: position) : []
        for (index, kind) in layerKinds.enumerated() {
            if usesQuantizedCheckpoint { continue }
            guard case .full = kind.attention, kind.sharesKVWithLayer == nil,
                kind.kvHeads > 0, kind.headDim > 0,
                let kvDType = CBv2CheckpointDType(kvDTypes[index]), kvDType.isFloatingPoint
            else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
            for role in [CBv2CheckpointTensorRole.keys, .values] {
                result.append(
                    try .init(
                        role: role, layer: kind.modelLayerIndex ?? index,
                        shape: [1, kind.kvHeads, position, kind.headDim], dtype: kvDType))
            }
        }
        result.append(contentsOf: try recurrentStateDescriptors())
        result.append(contentsOf: qwen4)
        if let assistant, !mediaTargetOnly {
            guard
                let descriptors = assistant.prefixCheckpointTensorDescriptors(
                    targetInputCount: position)
            else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
            result.append(contentsOf: descriptors)
        }
        return result
    }

    /// The assistant's own prefix-history tensors at `position`.
    func assistantDescriptors(position: Int) throws -> [CBv2CheckpointTensorDescriptor] {
        guard let assistant,
            let descriptors = assistant.prefixCheckpointTensorDescriptors(
                targetInputCount: position), !descriptors.isEmpty
        else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
        return descriptors
    }

    /// Convolution then recurrent state for each spec layer, in spec order.
    func recurrentStateDescriptors() throws -> [CBv2CheckpointTensorDescriptor] {
        var result: [CBv2CheckpointTensorDescriptor] = []
        for spec in recurrentSpec?.layers ?? [] {
            guard let conv = CBv2CheckpointDType(spec.convDType),
                let ssm = CBv2CheckpointDType(spec.ssmDType)
            else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
            result.append(
                try .init(
                    role: .convolution, layer: spec.modelLayerIndex, shape: spec.convShape,
                    dtype: conv))
            // A convolution-only layer has no SSM tensor to encode.
            guard spec.hasSSMState else { continue }
            result.append(
                try .init(
                    role: .recurrent, layer: spec.modelLayerIndex, shape: spec.ssmShape, dtype: ssm)
            )
        }
        return result
    }

    func plan(
        manifest: CBv2CompleteCheckpointManifest, request: CBv2Request
    ) throws -> CBv2CompleteCheckpointImportPlan {
        guard
            !unsupportedAsymmetricGeometry || contiguousLayout != nil || isNativePagedHistorical
                || glm5NextLayout != nil
        else {
            throw CBv2CompleteCheckpointError.incompatibleCheckpoint
        }
        guard historicalPrefillPolicy != .recompute,
            manifest.historicalPrefillGrid == historicalPrefillGrid
        else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
        if let grid = historicalPrefillGrid {
            guard grid > 1, manifest.position.isMultiple(of: grid) else {
                throw CBv2CompleteCheckpointError.incompatibleCheckpoint
            }
        }
        _ = try manifest.validateStructure()
        let (maximumLength, overflow) = request.promptTokens.count.addingReportingOverflow(
            max(1, request.maxTokens))
        guard !overflow, request.permitsDurableHybridCheckpoint(layerKinds: layerKinds),
            manifest.identity == identity,
            manifest.backendLayout == backendLayout,
            manifest.checkpointQuantization == checkpointQuantization,
            manifest.checkpointNativeDTypes == checkpointNativeDTypes,
            manifest.cacheSalt == request.checkpointCacheSalt,
            manifest.mediaIdentity == request.hybridPrefixIdentity,
            manifest.mediaTargetOnly == request.usesTargetOnlyMediaCheckpoint,
            manifest.position < request.promptTokens.count,
            manifest.prefixTokens.elementsEqual(request.promptTokens.prefix(manifest.position)),
            // Codec changes are cold misses in both directions, even when a
            // short prefix gives the old and new codecs identical shapes.
            manifest.assistantCodecID
                == (manifest.mediaTargetOnly ? nil : assistant?.prefixCheckpointCodecID),
            manifest.attentionLayers
                == (glm5NextLayout?.attention.layers ?? contiguousLayout?.layers
                    ?? historicalLayout?.layers),
            manifest.glm5NextState == glm5NextLayout?.state(position: manifest.position),
            manifest.tensors
                == (try tensorDescriptors(
                    position: manifest.position, qwen4: qwen4Descriptors(in: manifest),
                    mediaTargetOnly: manifest.mediaTargetOnly))
        else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
        if let topology = manifest.tokenByteTopologies {
            guard
                let expected = try checkpointTokenByteTopologies(
                    descriptors: manifest.tensors, position: manifest.position),
                topology == expected
            else {
                throw CBv2CompleteCheckpointError.incompatibleCheckpoint
            }
        }
        return try .init(codec: self, manifest: manifest, maximumSequenceLength: maximumLength)
    }

    /// Build views only on the engine queue while retired source KV remains
    /// reserved. The export queue waits for those already-scheduled roots.
    func export(
        checkpoint: CBv2RecurrentCheckpoint,
        kv: [(keys: MLXArray, values: MLXArray, offset: Int)?],
        tokens: [Int], cacheSalt: String?
    ) throws -> CBv2CompleteCheckpointExport {
        if contiguousLayout != nil {
            return try exportContiguousV2(
                checkpoint: checkpoint, kv: kv, tokens: tokens, cacheSalt: cacheSalt)
        }
        guard !unsupportedAsymmetricGeometry, pagedConfig == nil,
            checkpoint.position < tokens.count, kv.count == layerKinds.count
        else {
            throw CBv2CompleteCheckpointError.incompatibleCheckpoint
        }
        let metadataPermit = try CBv2CheckpointManifestMemory.Permit(
            admission: admission, position: checkpoint.position,
            includeTokenByteTopologies: emitsTokenByteTopologies)
        return try withExtendedLifetime(metadataPermit) {
            try makeContiguousExport(
                checkpoint: checkpoint, kv: kv, tokens: tokens,
                cacheSalt: cacheSalt, metadataPermit: metadataPermit)
        }
    }

    private func makeContiguousExport(
        checkpoint: CBv2RecurrentCheckpoint, kv: [(keys: MLXArray, values: MLXArray, offset: Int)?],
        tokens: [Int], cacheSalt: String?, metadataPermit: CBv2CheckpointManifestMemory.Permit
    ) throws -> CBv2CompleteCheckpointExport {
        let descriptors = try tensorDescriptors(
            position: checkpoint.position, qwen4: qwen4Descriptors(checkpoint),
            mediaTargetOnly: checkpoint.mediaTargetOnly)
        var arrays: [MLXArray] = []
        for entry in kv {
            guard let entry, entry.offset >= checkpoint.position else {
                throw CBv2CompleteCheckpointError.incompatibleCheckpoint
            }
            arrays.append(entry.keys[.ellipsis, ..<checkpoint.position, 0...])
            arrays.append(entry.values[.ellipsis, ..<checkpoint.position, 0...])
        }
        for spec in recurrentSpec?.layers ?? [] {
            guard let state = checkpoint.layers[spec.modelLayerIndex],
                let conv = state.conv, spec.admitsSSM(state.ssm)
            else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
            arrays.append(conv)
            if let ssm = state.ssm { arrays.append(ssm) }
        }
        arrays.append(contentsOf: try qwen4Arrays(checkpoint))
        if let assistant, !checkpoint.mediaTargetOnly {
            guard let state = checkpoint.assistant,
                let encoded = assistant.encodePrefixCheckpoint(state)
            else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
            arrays.append(contentsOf: encoded)
        } else if checkpoint.assistant != nil {
            throw CBv2CompleteCheckpointError.incompatibleCheckpoint
        }
        let sources = try checkpointSources(arrays: arrays, position: checkpoint.position)
        guard sources.count == descriptors.count,
            zip(sources, descriptors).allSatisfy({ $0.0.matches($0.1) })
        else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
        var manifest = CBv2CompleteCheckpointManifest(
            schemaVersion: CBv2CompleteCheckpointManifest.currentSchemaVersion, identity: identity,
            backendLayout: backendLayout, position: checkpoint.position,
            chunkSize: checkpoint.chunkSize,
            cacheSalt: cacheSalt,
            assistantCodecID: checkpoint.mediaTargetOnly ? nil : assistant?.prefixCheckpointCodecID,
            mediaIdentity: checkpoint.mediaIdentity, mediaTargetOnly: checkpoint.mediaTargetOnly,
            checkpointQuantization: checkpointQuantization,
            checkpointNativeDTypes: checkpointNativeDTypes,
            metadata: .init(
                tokens: Array(tokens.prefix(checkpoint.position)), tensors: descriptors,
                tokenByteTopologies: try checkpointTokenByteTopologies(
                    descriptors: descriptors, position: checkpoint.position),
                permit: metadataPermit))
        manifest.historicalPrefillGrid = historicalPrefillGrid
        _ = try manifest.validateStructure()
        return .init(
            manifest: manifest, sources: sources,
            usesProcessMemoryOwner: admission.hasProcessMemoryOwner)
    }

    func export(
        checkpoint: CBv2RecurrentCheckpoint, state: [CBv2SequenceKV?],
        tokens: [Int], cacheSalt: String?
    ) throws -> CBv2CompleteCheckpointExport {
        if contiguousLayout != nil {
            try validateContiguousRows(state, position: checkpoint.position, exactWindow: true)
            return try exportContiguousV2(
                checkpoint: checkpoint, kv: state.map { $0?.snapshot() },
                tokens: tokens, cacheSalt: cacheSalt,
                retainedOwners: state.compactMap { $0.map { $0 as AnyObject } })
        }
        if glm5NextLayout != nil {
            return try exportPaged(
                checkpoint: checkpoint, state: state,
                tokens: tokens, cacheSalt: cacheSalt)
        }
        guard !unsupportedAsymmetricGeometry else {
            throw CBv2CompleteCheckpointError.incompatibleCheckpoint
        }
        if pagedConfig != nil {
            return try exportPaged(
                checkpoint: checkpoint, state: state, tokens: tokens, cacheSalt: cacheSalt)
        }
        return try export(
            checkpoint: checkpoint, kv: state.map { $0?.snapshot() },
            tokens: tokens, cacheSalt: cacheSalt)
    }

    func preparedState(
        manifest: CBv2CompleteCheckpointManifest, arrays: [MLXArray], maximumSequenceLength: Int,
        contiguousBacking: CBv2ContiguousCheckpointBacking? = nil
    ) throws -> CBv2PreparedCompleteCheckpoint {
        if contiguousLayout != nil {
            guard let contiguousBacking else {
                throw CBv2CompleteCheckpointError.incompleteTransfer
            }
            return try preparedContiguousV2(
                manifest: manifest, arrays: arrays,
                maximumSequenceLength: maximumSequenceLength, backing: contiguousBacking)
        }
        guard !unsupportedAsymmetricGeometry else {
            throw CBv2CompleteCheckpointError.incompatibleCheckpoint
        }
        guard pagedConfig == nil, arrays.count == manifest.tensors.count else {
            throw CBv2CompleteCheckpointError.incompleteTransfer
        }
        var rows: [CBv2SequenceKV?] = []
        for (index, kind) in layerKinds.enumerated() {
            rows.append(
                try CBv2FullSequenceKV(
                    restoredKeys: arrays[index * 2], restoredValues: arrays[index * 2 + 1],
                    offset: manifest.position, maxLength: maximumSequenceLength,
                    kvHeads: kind.kvHeads, headDim: kind.headDim))
        }
        let checkpoint = try recurrentCheckpoint(
            manifest: manifest, auxiliary: Array(arrays.dropFirst(targetTensorCount)))
        try restoreQwen4(checkpoint, rows: rows)
        return .init(state: rows, checkpoint: checkpoint)
    }

    /// Decode only after the complete authenticated import owns evaluated
    /// destinations. These arrays become request state, never a resident bank.
    func recurrentCheckpoint(
        manifest: CBv2CompleteCheckpointManifest, auxiliary: [MLXArray]
    ) throws -> CBv2RecurrentCheckpoint {
        defer { withExtendedLifetime(manifest) {} }
        guard
            recurrentSpec != nil
                || ((contiguousLayout != nil || isNativePagedHistorical)
                    && assistant is any CBv2HistoricalMTPPrefixCheckpointCoding)
        else {
            throw CBv2CompleteCheckpointError.incompatibleCheckpoint
        }
        // Destinations: GLM roles stored narrower were widened back to FP32.
        let descriptors = Array(try nativeDescriptors(for: manifest).dropFirst(targetTensorCount))
        guard
            manifest.tensors
                == (try tensorDescriptors(
                    position: manifest.position, qwen4: qwen4Descriptors(in: manifest),
                    mediaTargetOnly: manifest.mediaTargetOnly)),
            auxiliary.count == descriptors.count,
            zip(auxiliary, descriptors).allSatisfy({
                $0.0.shape == $0.1.shape && $0.0.dtype == $0.1.dtype.mlxDType
            })
        else { throw CBv2CompleteCheckpointError.incompleteTransfer }
        var layers: [Int: CBv2RecurrentLayerState] = [:]
        var cursor = 0
        var checkpointBytes = 0
        for spec in recurrentSpec?.layers ?? [] {
            let ssm = spec.hasSSMState ? auxiliary[cursor + 1] : nil
            layers[spec.modelLayerIndex] = .init(conv: auxiliary[cursor], ssm: ssm)
            checkpointBytes += auxiliary[cursor].nbytes + (ssm?.nbytes ?? 0)
            cursor += spec.hasSSMState ? 2 : 1
        }
        var qwen4Snapshots: [Int: CBv2Qwen4IndexerSnapshot] = [:]
        for geometry in qwen4Geometries {
            let side = qwen4Descriptors(in: manifest).filter { $0.layer == geometry.layer }
            let values = Array(auxiliary[cursor ..< cursor + side.count])
            qwen4Snapshots[geometry.layer] = try CBv2Qwen4CheckpointTensorCodec.decode(
                values, descriptors: side, position: manifest.position, geometry: geometry)
            checkpointBytes += values.reduce(0) { $0 + $1.nbytes }
            cursor += side.count
        }
        var assistantCheckpoint: (any CBv2MTPPrefixCheckpoint)?
        if let assistant, !manifest.mediaTargetOnly {
            guard
                let restored = assistant.decodePrefixCheckpoint(
                    tensors: Array(auxiliary[cursor...]), prefixTokens: manifest.prefixTokens)
            else { throw CBv2CompleteCheckpointError.incompatibleCheckpoint }
            assistantCheckpoint = restored
            checkpointBytes = try CBv2CheckpointAllocationFootprint.add(
                checkpointBytes, restored.materializedBytes)
        }
        return .init(
            position: manifest.position, chunkSize: manifest.chunkSize,
            layers: layers, byteCount: checkpointBytes, assistant: assistantCheckpoint,
            qwen4: qwen4Snapshots, mediaIdentity: manifest.mediaIdentity,
            mediaTargetOnly: manifest.mediaTargetOnly)
    }

}

final class CBv2PreparedCompleteCheckpoint {
    var state: [CBv2SequenceKV?]
    var checkpoint: CBv2RecurrentCheckpoint?
    var pagedFrame: CBv2PagedCheckpointFrame?
    var historicalAssistantRestoration: CBv2PreparedHistoricalAssistant?
    var nativePagedPreparation: CBv2PreparedNativePagedCheckpoint?
    var glm5NextAssistantPreparation: CBv2GLM5NextPreparedAssistant?

    init(state: [CBv2SequenceKV?], checkpoint: CBv2RecurrentCheckpoint) {
        self.state = state
        self.checkpoint = checkpoint
    }

    init(pagedFrame: CBv2PagedCheckpointFrame) {
        state = []
        self.pagedFrame = pagedFrame
    }

    func clear() {
        // GLM preparation is explicitly closed by the native import retirement
        // callback, where a failed release can preserve the loan and charges.
        glm5NextAssistantPreparation = nil
        historicalAssistantRestoration?.closeAfterNativeCompletion()
        historicalAssistantRestoration = nil
        state.removeAll()
        checkpoint = nil
        pagedFrame?.close()
        pagedFrame = nil
        // Native import retirement already completed the page operation and
        // dropped its duplicate arrays. Never fall through to a deinit refund.
        nativePagedPreparation?.closeAfterNativeCompletion()
        nativePagedPreparation = nil
    }
}
