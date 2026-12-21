// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXNN

extension PackedDType {
    package init?(_ dtype: DType) {
        switch dtype {
        case .bool: self = .bool
        case .uint8: self = .uint8
        case .int8: self = .int8
        case .uint16: self = .uint16
        case .int16: self = .int16
        case .uint32: self = .uint32
        case .int32: self = .int32
        case .uint64: self = .uint64
        case .int64: self = .int64
        case .float16: self = .float16
        case .bfloat16: self = .bfloat16
        case .float32: self = .float32
        case .float64: self = .float64
        case .complex64: self = .complex64
        }
    }

    package var mlxDType: DType {
        switch self {
        case .bool: return .bool
        case .uint8: return .uint8
        case .int8: return .int8
        case .uint16: return .uint16
        case .int16: return .int16
        case .uint32: return .uint32
        case .int32: return .int32
        case .uint64: return .uint64
        case .int64: return .int64
        case .float16: return .float16
        case .bfloat16: return .bfloat16
        case .float32: return .float32
        case .float64: return .float64
        case .complex64: return .complex64
        }
    }
}

package enum PackedWeightLoader {
    /// Load the final parameter tensors of a `.wpack` file as MLX arrays.
    ///
    /// Large page-multiple tensors are wrapped over the read-only mapping,
    /// which MLX's Metal allocator backs with a no-copy buffer; other tensors
    /// are copied into MLX-owned memory. The mapping lives as long as any
    /// wrapped array. Identity, pipeline, inventory and read failures decline
    /// the pack so the caller keeps the stock safetensors loader.
    package static func loadCheckpoint(
        packURL: URL, modelDirectory: URL, modelType: String, urls: [URL],
        requiredParameterKeys: Set<String>,
        requiresNgramShards: Bool = false,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        isRead: (String) throws -> Bool,
        log: (String) -> Void = { message in
            FileHandle.standardError.write(Data("\(message)\n".utf8))
        }
    ) throws -> ModelCheckpoint? {
        do {
            let file = try PackedWeightFile(url: packURL)
            let sourceFiles = try PackedSourceIdentity.sourceFiles(urls: urls)
            try PackedWeightValidator.validateIdentity(
                header: file.header, modelType: modelType,
                configDigest: PackedSourceIdentity.configDigest(modelDirectory: modelDirectory),
                sourceFiles: sourceFiles)
            if file.header.postBF16Conversion,
                !PackedWeightFormat.bf16ConversionEnabled(environment: environment)
            {
                throw PackedWeightFormatError.identityMismatch(
                    "pack was written after bf16 conversion but DARKBLOOM_BF16_WEIGHTS is not \"1\""
                )
            }
            if requiresNgramShards,
                !file.header.tensors.contains(where: {
                    $0.name.contains(".ngram_embedding.shards.")
                })
            {
                throw PackedWeightFormatError.identityMismatch(
                    "model needs resident n-gram PLE shards but the pack has none")
            }
            // Never read excluded payloads merely to verify the pack. A filtered
            // model needs an artifact containing just the resident tensors.
            let selectedEntries = file.header.tensors
            for entry in selectedEntries where try !isRead(entry.name) {
                throw PackedWeightFormatError.identityMismatch(
                    "pack contains excluded tensors; rebuild with the active checkpoint filter")
            }
            if !requiredParameterKeys.isEmpty {
                try PackedWeightValidator.validateInventory(
                    packNames: selectedEntries.map(\.name),
                    requiredParameterKeys: requiredParameterKeys)
            }
            // Verify every payload on the descriptor used for mapping, including lazy banks.
            _ = try PackedWeightVerifier.verify(file: file)
            let mapping = try file.map()
            var holders = [MLXArray]()
            var weights = [String: MLXArray]()
            weights.reserveCapacity(selectedEntries.count)
            for entry in selectedEntries {
                let pointer = mapping.pointer(for: entry, in: file)
                let dtype = entry.dtype.mlxDType
                if entry.isZeroCopyEligible {
                    let base = MLXArray(
                        rawPointer: pointer, entry.shape, dtype: dtype
                    ) { [mapping] in
                        _ = mapping
                    }
                    holders.append(base)
                    weights[entry.name] = asStrided(base, entry.shape, strides: base.strides)
                } else {
                    let data = try file.readData(for: entry)
                    weights[entry.name] = MLXArray(data, entry.shape, dtype: dtype)
                }
            }
            var checkpoint = ModelCheckpoint(weights: weights, metadata: file.header.metadata)
            checkpoint.mappedRangeHolders = holders
            return checkpoint
        } catch {
            log(
                "[packed-weights] declined \(packURL.lastPathComponent): \(error); using stock loader"
            )
            return nil
        }
    }
}

package enum PackedWeightConverter {
    /// Write the final parameters of an already loaded model to a `.wpack`.
    ///
    /// The model must have been loaded with the stock loader (so its sanitizer,
    /// dtype conversion and quantization topology are the baseline ones). The
    /// pack records those exact tensors, the source checkpoint headers/sizes
    /// and the `config.json` digest. It does not hash source payload bytes, so
    /// the loader refuses packs whose model type, config, shard headers/sizes
    /// or model inventory differ, not a foreign pack with an identical header
    /// layout and matching local file generation; run the weight-digest gate against the served checkpoint.
    package static func write(
        model: Module, modelDirectory: URL, metadata: [String: String]? = nil,
        weightFileSelection: WeightFileSelection = .automatic,
        additionalFiles: [String] = [], postBF16Conversion: Bool? = nil, to outputURL: URL
    ) throws -> PackedHeader {
        let urls = try safetensorWeightURLs(
            in: modelDirectory, selection: weightFileSelection,
            additionalFiles: additionalFiles)
        return try write(
            model: model, modelDirectory: modelDirectory, urls: urls, metadata: metadata,
            postBF16Conversion: postBF16Conversion, to: outputURL)
    }

    package static func write(
        model: Module, modelDirectory: URL, urls: [URL], metadata: [String: String]? = nil,
        postBF16Conversion: Bool? = nil, to outputURL: URL
    ) throws -> PackedHeader {
        guard let modelType = PackedSourceIdentity.modelType(inDirectory: modelDirectory) else {
            throw PackedWeightFormatError.identityMismatch(
                "model directory has no config.json model_type")
        }
        guard PackedWeightFormat.qualifies(modelType: modelType) else {
            throw PackedWeightFormatError.unqualifiedModelType(modelType)
        }
        let parameters = model.parameters().flattened().sorted { $0.0 < $1.0 }
        guard !parameters.isEmpty else {
            throw PackedWeightFormatError.emptyTensorInventory
        }
        var payloads = [PackedTensorPayload]()
        payloads.reserveCapacity(parameters.count)
        for (name, array) in parameters {
            guard let dtype = PackedDType(array.dtype) else {
                throw PackedWeightFormatError.malformedHeader("unsupported dtype for '\(name)'")
            }
            let shape = array.shape
            let byteCount = array.nbytes
            payloads.append(
                PackedTensorPayload(
                    name: name, dtype: dtype, shape: shape, byteCount: byteCount
                ) { sink in
                    array.eval()
                    let contiguous = array.asData(access: .noCopyIfContiguous)
                    guard contiguous.data.count == byteCount else {
                        throw PackedWeightFormatError.payloadMismatch(name)
                    }
                    try sink.write(contiguous.data)
                })
        }
        let sourceFiles = try PackedSourceIdentity.sourceFiles(urls: urls)
        let resolvedMetadata = metadata ?? PackedSourceIdentity.firstMetadata(urls: urls)
        let resolvedPostBF16 =
            postBF16Conversion
            ?? PackedWeightFormat.bf16ConversionEnabled(
                environment: ProcessInfo.processInfo.environment)
        return try PackedWeightWriter.write(
            to: outputURL, modelType: modelType, metadata: resolvedMetadata,
            configDigest: PackedSourceIdentity.configDigest(modelDirectory: modelDirectory),
            sourceFiles: sourceFiles, postBF16Conversion: resolvedPostBF16,
            payloads: payloads)
    }
}

package struct PackedWeightModelDigestReport: Equatable, Sendable {
    package let weightsDigest: String
    package let tensorCount: Int
    package let elementCount: Int
    package let payloadBytes: Int
}

/// Byte-exact SHA-256 digest of a loaded model's final parameter tensors.
/// It hashes each tensor's raw bytes and combines them with the same canonical
/// manifest as the pack header `weightsDigest`, so running `PackWeights
/// --checksum` with the pack switch off and on proves the pack installed
/// byte-identical parameters (unlike a floating-point tensor sum digest).
package enum PackedWeightModelDigest {
    package static func compute(
        parameters: [(String, MLXArray)]
    ) throws -> PackedWeightModelDigestReport {
        let sorted = parameters.sorted { $0.0 < $1.0 }
        var manifest = [
            (name: String, dtype: PackedDType, shape: [Int], byteCount: Int, payloadDigest: String)
        ]()
        manifest.reserveCapacity(sorted.count)
        var elements = 0
        var payloadBytes = 0
        for (name, array) in sorted {
            guard let dtype = PackedDType(array.dtype) else {
                throw PackedWeightFormatError.malformedHeader("unsupported dtype for '\(name)'")
            }
            let shape = array.shape
            let byteCount = array.nbytes
            array.eval()
            let data = array.asData(access: .noCopyIfContiguous).data
            guard data.count == byteCount else {
                throw PackedWeightFormatError.payloadMismatch(name)
            }
            let digest = PackedWeightChecksum.hexDigest(data)
            manifest.append(
                (
                    name: name, dtype: dtype, shape: shape, byteCount: byteCount,
                    payloadDigest: digest
                ))
            elements += array.size
            payloadBytes += byteCount
        }
        let weightsDigest = try PackedWeightChecksum.canonicalWeightsDigest(tensors: manifest)
        return PackedWeightModelDigestReport(
            weightsDigest: weightsDigest, tensorCount: manifest.count, elementCount: elements,
            payloadBytes: payloadBytes)
    }

    package static func compute(model: Module) throws -> PackedWeightModelDigestReport {
        try compute(parameters: model.parameters().flattened())
    }
}
