// Copyright © 2026 Eigen Labs / Darkbloom.

import CryptoKit
import Foundation

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// On-disk pre-quantized weight pack (`.wpack`, format 1).
///
/// A pack stores the final parameter tensors of a loaded model, after the
/// model's checkpoint sanitizer has fused and renamed them and after the
/// loader's dtype conversion. Each tensor is page-aligned and mapped read-only,
/// so a loader can hand the pages to MLX without copying. Tensors are ordered
/// hot first and routed-expert banks after them; the latter are demand-paged
/// with `MADV_RANDOM` after the mandatory sequential verification pass.
///
/// File layout:
///   [0..8)            magic "WPACK001"
///   [8..12)           format version, little-endian UInt32
///   [12..20)          JSON header length, little-endian UInt64
///   [20..20+length)   UTF-8 JSON header
///   [..dataStart)     zero padding to the pack page size
///   [dataStart..)     tensor payloads at page-aligned relative offsets
package enum PackedWeightFormat {
    package static let magic: [UInt8] = Array("WPACK001".utf8)
    package static let formatVersion: UInt32 = 1
    package static let pageSize: Int = 16384
    package static let prefixBytes: Int = 20
    package static let maximumHeaderBytes: Int = 64 * 1024 * 1024
    package static let environmentKey = "DARKBLOOM_PACKED_WEIGHTS"
    package static let pathEnvironmentKey = "DARKBLOOM_PACKED_WEIGHTS_PATH"
    package static let defaultFileName = "model.wpack"

    /// Model families whose final parameter layout the pack writer knows how
    /// to classify. Every other model keeps the stock safetensors loader even
    /// when the switch is on.
    package static let qualifiedModelTypes: Set<String> = [
        "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text",
        "gemma4", "gemma4_text",
    ]

    /// Tests only: overrides the environment choice for the synchronous load
    /// on the calling task (nil: read the environment).
    @TaskLocal package static var enabledOverride: Bool?

    /// Matches the stock loader's fp16-to-bf16 gate: unset means on, and only
    /// the exact string `1` enables conversion.
    package static func bf16ConversionEnabled(environment: [String: String]) -> Bool {
        (environment["DARKBLOOM_BF16_WEIGHTS"] ?? "1") == "1"
    }

    package static func isEnabled(environment: [String: String]) -> Bool {
        if let enabledOverride { return enabledOverride }
        guard
            let raw = environment[environmentKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    package static func packURL(
        modelDirectory: URL, environment: [String: String]
    ) -> URL {
        if let raw = environment[pathEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty
        {
            return URL(fileURLWithPath: raw)
        }
        return modelDirectory.appendingPathComponent(defaultFileName)
    }

    package static func qualifies(modelType: String) -> Bool {
        qualifiedModelTypes.contains(modelType)
    }

    package static var runtimePageSize: Int { Int(getpagesize()) }

    package static func align(_ value: Int, to alignment: Int) -> Int {
        guard alignment > 1 else { return value }
        let remainder = value % alignment
        return remainder == 0 ? value : value + (alignment - remainder)
    }
}

package enum PackedDType: String, Codable, CaseIterable, Sendable {
    case bool = "BOOL"
    case uint8 = "U8"
    case int8 = "I8"
    case uint16 = "U16"
    case int16 = "I16"
    case uint32 = "U32"
    case int32 = "I32"
    case uint64 = "U64"
    case int64 = "I64"
    case float16 = "F16"
    case bfloat16 = "BF16"
    case float32 = "F32"
    case float64 = "F64"
    case complex64 = "C64"

    package var byteWidth: Int {
        switch self {
        case .bool, .uint8, .int8: return 1
        case .uint16, .int16, .float16, .bfloat16: return 2
        case .uint32, .int32, .float32: return 4
        case .uint64, .int64, .float64, .complex64: return 8
        }
    }
}

package enum WeightResidency: String, Codable, Sendable {
    /// Read on every token; warmed with `MADV_WILLNEED`.
    case hot
    /// Routed-expert bank; pages fault per chosen expert with `MADV_RANDOM`.
    case lazy
}

package struct PackedSourceFile: Codable, Equatable, Sendable {
    package let name: String
    package let byteCount: Int
    package let headerDigest: String

    /// A local pack is invalidated by a same-layout replacement or modification.
    package let fileGeneration: String?

    package init(name: String, byteCount: Int, headerDigest: String, fileGeneration: String? = nil) {
        self.fileGeneration = fileGeneration
        self.name = name
        self.byteCount = byteCount
        self.headerDigest = headerDigest
    }
}

package struct PackedTensorEntry: Codable, Equatable, Sendable {
    package let name: String
    package let dtype: PackedDType
    package let shape: [Int]
    /// Byte offset from the start of the data region (`PackedWeightFile.dataStart`).
    package let offset: Int
    package let byteCount: Int
    package let residency: WeightResidency
    /// SHA-256 of the tensor payload bytes, lowercase hex. Optional so packs
    /// written before payload checksums existed can be inspected. Both the
    /// loader and `PackWeights --verify` require it.
    package let payloadDigest: String?

    package init(
        name: String, dtype: PackedDType, shape: [Int], offset: Int, byteCount: Int,
        residency: WeightResidency, payloadDigest: String? = nil
    ) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.offset = offset
        self.byteCount = byteCount
        self.residency = residency
        self.payloadDigest = payloadDigest
    }

    package var isZeroCopyEligible: Bool {
        byteCount > 0 && byteCount % PackedWeightFormat.pageSize == 0
    }
}

package struct PackedHeader: Codable, Equatable, Sendable {
    package let formatVersion: Int
    package let pageSize: Int
    package let modelType: String
    package let metadata: [String: String]
    package let configDigest: String?
    package let sourceFiles: [PackedSourceFile]
    /// True when the tensors were written after the loader's fp16-to-bf16
    /// conversion. A load with `DARKBLOOM_BF16_WEIGHTS=0` declines such a pack
    /// so it keeps the checkpoint's original dtypes.
    package let postBF16Conversion: Bool
    /// SHA-256 over the canonical tensor manifest (sorted names with dtype,
    /// shape, byte count and payload digest). Optional for legacy packs.
    package let weightsDigest: String?
    package let tensors: [PackedTensorEntry]

    package init(
        formatVersion: Int = Int(PackedWeightFormat.formatVersion),
        pageSize: Int = PackedWeightFormat.pageSize,
        modelType: String,
        metadata: [String: String] = [:],
        configDigest: String? = nil,
        sourceFiles: [PackedSourceFile] = [],
        postBF16Conversion: Bool = false,
        weightsDigest: String? = nil,
        tensors: [PackedTensorEntry]
    ) {
        self.formatVersion = formatVersion
        self.pageSize = pageSize
        self.modelType = modelType
        self.metadata = metadata
        self.configDigest = configDigest
        self.sourceFiles = sourceFiles
        self.postBF16Conversion = postBF16Conversion
        self.weightsDigest = weightsDigest
        self.tensors = tensors
    }
}

package struct PackedWeightLayoutSummary: Equatable, Sendable {
    package let hotBytes: Int
    package let lazyBytes: Int
    package let totalTensorBytes: Int
    package let fileBytes: Int
    package let overheadBytes: Int
    package let hotTensorCount: Int
    package let lazyTensorCount: Int
    package let zeroCopyTensorCount: Int
    package let copiedTensorCount: Int

    package init(header: PackedHeader, fileSize: Int) {
        var hot = 0
        var lazy = 0
        var hotCount = 0
        var lazyCount = 0
        var mapped = 0
        var copied = 0
        for entry in header.tensors {
            if entry.residency == .hot {
                hot += entry.byteCount
                hotCount += 1
            } else {
                lazy += entry.byteCount
                lazyCount += 1
            }
            if entry.isZeroCopyEligible {
                mapped += 1
            } else {
                copied += 1
            }
        }
        hotBytes = hot
        lazyBytes = lazy
        totalTensorBytes = hot + lazy
        fileBytes = fileSize
        overheadBytes = max(0, fileSize - totalTensorBytes)
        hotTensorCount = hotCount
        lazyTensorCount = lazyCount
        zeroCopyTensorCount = mapped
        copiedTensorCount = copied
    }
}

package enum PackedWeightFormatError: Error, Equatable, LocalizedError {
    case invalidMagic
    case unsupportedVersion(Int)
    case invalidPageSize(Int)
    case headerTooLarge(Int)
    case truncatedHeader
    case malformedHeader(String)
    case unqualifiedModelType(String)
    case emptyTensorInventory
    case duplicateTensor(String)
    case invalidTensor(String)
    case unalignedTensor(String)
    case outOfBoundsTensor(String)
    case overlappingTensors
    case identityMismatch(String)
    case inventoryMismatch(missing: [String], unexpected: [String])
    case payloadMismatch(String)
    case malformedChecksum(String)
    case missingChecksum(String)
    case checksumMismatch(String)
    case weightsDigestMismatch(expected: String, actual: String)
    case io(String)

    package var errorDescription: String? {
        switch self {
        case .invalidMagic: return "not a WPACK001 weight pack"
        case .unsupportedVersion(let version): return "unsupported pack version \(version)"
        case .invalidPageSize(let size): return "invalid pack page size \(size)"
        case .headerTooLarge(let bytes): return "pack header of \(bytes) bytes is too large"
        case .truncatedHeader: return "truncated pack header"
        case .malformedHeader(let reason): return "malformed pack header: \(reason)"
        case .unqualifiedModelType(let type):
            return "model type '\(type)' is not qualified for packs"
        case .emptyTensorInventory: return "pack holds no tensors"
        case .duplicateTensor(let name): return "duplicate pack tensor '\(name)'"
        case .invalidTensor(let name): return "invalid pack tensor '\(name)'"
        case .unalignedTensor(let name): return "pack tensor '\(name)' is not page aligned"
        case .outOfBoundsTensor(let name): return "pack tensor '\(name)' is outside the file"
        case .overlappingTensors: return "pack tensor payloads overlap"
        case .identityMismatch(let reason): return "pack does not match checkpoint: \(reason)"
        case .inventoryMismatch(let missing, let unexpected):
            let sample = (missing + unexpected).prefix(5).joined(separator: ", ")
            return
                "pack inventory differs from model (missing \(missing.count), unexpected \(unexpected.count)): \(sample)"
        case .payloadMismatch(let name): return "pack writer wrote the wrong bytes for '\(name)'"
        case .malformedChecksum(let name): return "malformed SHA-256 checksum for '\(name)'"
        case .missingChecksum(let name): return "pack has no SHA-256 checksum for '\(name)'"
        case .checksumMismatch(let name): return "payload SHA-256 mismatch for '\(name)'"
        case .weightsDigestMismatch(let expected, let actual):
            return "weights digest mismatch: header \(expected), computed \(actual)"
        case .io(let reason): return "pack I/O error: \(reason)"
        }
    }
}

// MARK: - Source identity

/// Identity of the checkpoint a pack was built from: `config.json` digest and
/// source safetensors shard headers/sizes. Source payload bytes are not hashed.
package enum PackedSourceIdentity {
    package static func hexDigest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    package static func configDigest(modelDirectory: URL) -> String? {
        let url = modelDirectory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: url) else { return nil }
        return hexDigest(data)
    }

    package static func modelType(inDirectory modelDirectory: URL) -> String? {
        let url = modelDirectory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: url),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let modelType = root["model_type"] as? String,
            !modelType.isEmpty
        else { return nil }
        return modelType
    }

    /// SHA-256 over the safetensors length prefix and JSON header. Reading the
    /// header identifies the tensor inventory, dtypes and offsets without
    /// reading the payload.
    package static func safetensorsHeaderDigest(url: URL) throws -> String {
        let handle: FileHandle
        do { handle = try FileHandle(forReadingFrom: url) } catch {
            throw PackedWeightFormatError.io("open \(url.lastPathComponent): \(error)")
        }
        defer { try? handle.close() }
        guard let lengthData = try handle.read(upToCount: 8), lengthData.count == 8 else {
            throw PackedWeightFormatError.io("short safetensors header \(url.lastPathComponent)")
        }
        let headerLength = lengthData.withUnsafeBytes {
            $0.loadUnaligned(as: UInt64.self)
        }.littleEndian
        guard headerLength > 0, headerLength <= UInt64(512 * 1024 * 1024) else {
            throw PackedWeightFormatError.io(
                "invalid safetensors header length \(url.lastPathComponent)")
        }
        guard let headerData = try handle.read(upToCount: Int(headerLength)),
            headerData.count == Int(headerLength)
        else {
            throw PackedWeightFormatError.io(
                "truncated safetensors header \(url.lastPathComponent)")
        }
        var hasher = SHA256()
        hasher.update(data: lengthData)
        hasher.update(data: headerData)
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// The first nonempty `__metadata__` block among the source shards, the
    /// same metadata the stock loader hands to a model's sanitizer.
    package static func firstMetadata(urls: [URL]) -> [String: String] {
        for url in urls {
            if let metadata = firstMetadataBlock(url: url), !metadata.isEmpty {
                return metadata
            }
        }
        return [:]
    }

    private static func firstMetadataBlock(url: URL) -> [String: String]? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        guard let lengthData = try? handle.read(upToCount: 8), lengthData.count == 8 else {
            return nil
        }
        let headerLength = lengthData.withUnsafeBytes {
            $0.loadUnaligned(as: UInt64.self)
        }.littleEndian
        guard headerLength > 0, headerLength <= UInt64(512 * 1024 * 1024),
            let headerData = try? handle.read(upToCount: Int(headerLength)),
            headerData.count == Int(headerLength),
            let root = try? JSONSerialization.jsonObject(with: headerData) as? [String: Any],
            let metadata = root["__metadata__"] as? [String: Any]
        else { return nil }
        var result = [String: String]()
        for (key, value) in metadata {
            if let string = value as? String { result[key] = string }
        }
        return result
    }

    package static func sourceFiles(urls: [URL]) throws -> [PackedSourceFile] {
        var files = [PackedSourceFile]()
        for url in urls {
            let source = try MappedFileFingerprint.current(of: url)
            let generation = "\(source.device):\(source.inode):\(source.mtimeSeconds):\(source.mtimeNanoseconds)"
            let digest = try safetensorsHeaderDigest(url: url)
            files.append(
                PackedSourceFile(
                    name: url.lastPathComponent, byteCount: Int(source.size), headerDigest: digest,
                    fileGeneration: generation))
        }
        return files.sorted { $0.name < $1.name }
    }
}

// MARK: - Checksums

/// Canonical SHA-256 checksums for pack payloads and the whole weight set.
/// The canonical digest is independent of pack layout order: tensors are
/// sorted by name and each field is length-prefixed, so a digest computed from
/// loaded model parameters (`PackedWeightModelDigest`) equals the digest stored
/// in a pack header and recomputed by `PackedWeightVerifier`.
package enum PackedWeightChecksum {
    package static let digestLength = 64
    package static let canonicalDomain = "WPACK-WEIGHTS-V1"

    package static func hexDigest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    package static func isValidHexDigest(_ value: String) -> Bool {
        guard value.utf8.count == digestLength else { return false }
        return value.utf8.allSatisfy { byte in
            (48 ... 57).contains(byte) || (97 ... 102).contains(byte)
        }
    }

    package static func canonicalWeightsDigest(
        tensors: [(
            name: String, dtype: PackedDType, shape: [Int], byteCount: Int, payloadDigest: String
        )]
    ) throws -> String {
        var hasher = SHA256()
        hasher.update(data: Data((canonicalDomain + "\0").utf8))
        for tensor in tensors.sorted(by: { $0.name < $1.name }) {
            guard isValidHexDigest(tensor.payloadDigest) else {
                throw PackedWeightFormatError.malformedChecksum(tensor.name)
            }
            feed(&hasher, tensor.name)
            feed(&hasher, tensor.dtype.rawValue)
            feed(&hasher, tensor.shape.map(String.init).joined(separator: ","))
            feed(&hasher, String(tensor.byteCount))
            feed(&hasher, tensor.payloadDigest)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func feed(_ hasher: inout SHA256, _ value: String) {
        let bytes = Array(value.utf8)
        var length = UInt64(bytes.count).littleEndian
        withUnsafeBytes(of: &length) { hasher.update(data: Data($0)) }
        hasher.update(data: Data(bytes))
    }
}

// MARK: - Model-specific residency layout

package enum PackedWeightLayoutPlanner {
    package static func residency(
        for name: String, shape: [Int], modelType: String
    ) -> WeightResidency? {
        guard PackedWeightFormat.qualifies(modelType: modelType) else { return nil }
        if isRoutedExpertBank(name: name, shape: shape) { return .lazy }
        if isRowLookupTable(name: name, shape: shape) { return .lazy }
        return .hot
    }

    /// A large embedding table read by token id: one row per token, while the
    /// rest of the table is cold. Gemma 4's per-layer input embeddings and
    /// Qwen4's n-gram PLE shards are the production cases.
    package static func isRowLookupTable(name: String, shape: [Int]) -> Bool {
        guard shape.count == 2 || shape.count == 3 else { return false }
        guard
            name.contains(".embed_tokens_per_layer.") || name.contains(".ngram_embedding.")
        else { return false }
        return name.hasSuffix(".weight") || name.hasSuffix(".scales")
            || name.hasSuffix(".biases")
    }

    /// A stacked routed-expert bank has a leading expert axis and lives under
    /// the model's `switch_mlp` / `switch_glu` / `experts` subtree. Dense MLP
    /// projections, routers, attention, norms, embeddings and the head stay hot.
    package static func isRoutedExpertBank(name: String, shape: [Int]) -> Bool {
        guard shape.count == 3, shape[0] > 1 else { return false }
        guard
            name.contains(".switch_mlp.") || name.contains(".switch_glu.")
                || name.contains(".experts.")
        else { return false }
        return name.hasSuffix(".weight") || name.hasSuffix(".scales")
            || name.hasSuffix(".biases")
    }
}

// MARK: - Validation

package enum PackedWeightValidator {
    package static func validate(
        header: PackedHeader, fileSize: Int, dataStart: Int,
        pageSize: Int = PackedWeightFormat.pageSize
    ) throws {
        guard header.formatVersion == Int(PackedWeightFormat.formatVersion) else {
            throw PackedWeightFormatError.unsupportedVersion(header.formatVersion)
        }
        guard header.pageSize == pageSize, header.pageSize > 0 else {
            throw PackedWeightFormatError.invalidPageSize(header.pageSize)
        }
        guard PackedWeightFormat.qualifies(modelType: header.modelType) else {
            throw PackedWeightFormatError.unqualifiedModelType(header.modelType)
        }
        guard dataStart >= PackedWeightFormat.prefixBytes, dataStart <= fileSize else {
            throw PackedWeightFormatError.truncatedHeader
        }
        guard !header.tensors.isEmpty else {
            throw PackedWeightFormatError.emptyTensorInventory
        }
        if let digest = header.weightsDigest,
            !PackedWeightChecksum.isValidHexDigest(digest)
        {
            throw PackedWeightFormatError.malformedChecksum("header weightsDigest")
        }
        var names = Set<String>()
        var ranges = [(start: Int, end: Int, name: String)]()
        for entry in header.tensors {
            guard !entry.name.isEmpty else {
                throw PackedWeightFormatError.invalidTensor(entry.name)
            }
            guard names.insert(entry.name).inserted else {
                throw PackedWeightFormatError.duplicateTensor(entry.name)
            }
            if let digest = entry.payloadDigest,
                !PackedWeightChecksum.isValidHexDigest(digest)
            {
                throw PackedWeightFormatError.malformedChecksum(entry.name)
            }
            guard entry.shape.allSatisfy({ $0 > 0 && $0 <= Int(Int32.max) }) else {
                throw PackedWeightFormatError.invalidTensor(entry.name)
            }
            var elements = 1
            for dimension in entry.shape {
                let (product, overflow) = elements.multipliedReportingOverflow(by: dimension)
                guard !overflow else { throw PackedWeightFormatError.invalidTensor(entry.name) }
                elements = product
            }
            let (expected, byteOverflow) = elements.multipliedReportingOverflow(
                by: entry.dtype.byteWidth)
            guard !byteOverflow, expected == entry.byteCount, entry.byteCount > 0 else {
                throw PackedWeightFormatError.invalidTensor(entry.name)
            }
            guard entry.offset >= 0, entry.offset % header.pageSize == 0 else {
                throw PackedWeightFormatError.unalignedTensor(entry.name)
            }
            let (end, endOverflow) = dataStart.addingReportingOverflow(entry.offset)
            let (tensorEnd, tensorOverflow) = end.addingReportingOverflow(entry.byteCount)
            guard !endOverflow, !tensorOverflow, tensorEnd <= fileSize else {
                throw PackedWeightFormatError.outOfBoundsTensor(entry.name)
            }
            ranges.append((end, tensorEnd, entry.name))
        }
        ranges.sort { $0.start < $1.start }
        for index in 1 ..< ranges.count where ranges[index].start < ranges[index - 1].end {
            throw PackedWeightFormatError.overlappingTensors
        }
    }

    package static func validateIdentity(
        header: PackedHeader, modelType: String, configDigest: String?,
        sourceFiles: [PackedSourceFile]
    ) throws {
        guard header.modelType == modelType else {
            throw PackedWeightFormatError.identityMismatch(
                "pack model type '\(header.modelType)' != '\(modelType)'")
        }
        guard let packedConfig = header.configDigest, let currentConfig = configDigest else {
            throw PackedWeightFormatError.identityMismatch("config.json digest missing")
        }
        guard packedConfig == currentConfig else {
            throw PackedWeightFormatError.identityMismatch("config.json changed")
        }
        guard !header.sourceFiles.isEmpty else {
            throw PackedWeightFormatError.identityMismatch("pack lists no source shards")
        }
        let packed = header.sourceFiles.sorted { $0.name < $1.name }
        let current = sourceFiles.sorted { $0.name < $1.name }
        guard packed == current else {
            throw PackedWeightFormatError.identityMismatch(
                "safetensors inventory, generation or headers changed")
        }
    }

    /// Every model parameter key must be present in the selected pack tensors.
    /// Extra pack keys are accepted only as quantization companions
    /// (`<path>.scales` / `<path>.biases`) of a model `<path>.weight` parameter.
    package static func validateInventory(
        packNames: [String], requiredParameterKeys: Set<String>
    ) throws {
        let names = Set(packNames)
        let missing = requiredParameterKeys.subtracting(names).sorted()
        var unexpected = [String]()
        for name in names where !requiredParameterKeys.contains(name) {
            let companionBase: String?
            if name.hasSuffix(".scales") {
                companionBase = String(name.dropLast(".scales".count)) + ".weight"
            } else if name.hasSuffix(".biases") {
                companionBase = String(name.dropLast(".biases".count)) + ".weight"
            } else {
                companionBase = nil
            }
            guard let companionBase, requiredParameterKeys.contains(companionBase) else {
                unexpected.append(name)
                continue
            }
        }
        guard missing.isEmpty, unexpected.isEmpty else {
            throw PackedWeightFormatError.inventoryMismatch(
                missing: missing, unexpected: unexpected.sorted())
        }
    }
}

// MARK: - Writer

/// Streaming payload sink: writes tensor bytes to the pack and hashes the
/// exact bytes written for the header `payloadDigest`.
package final class PackedPayloadSink {
    private let handle: FileHandle
    private var hasher = SHA256()
    fileprivate(set) var bytesWritten = 0

    fileprivate init(handle: FileHandle) {
        self.handle = handle
    }

    package func write(_ data: Data) throws {
        try handle.write(contentsOf: data)
        hasher.update(data: data)
        bytesWritten += data.count
    }

    fileprivate func finalizeDigest() -> String {
        hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

package struct PackedTensorPayload {
    package let name: String
    package let dtype: PackedDType
    package let shape: [Int]
    package let byteCount: Int
    package let write: (PackedPayloadSink) throws -> Void

    package init(
        name: String, dtype: PackedDType, shape: [Int], byteCount: Int,
        write: @escaping (PackedPayloadSink) throws -> Void
    ) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.byteCount = byteCount
        self.write = write
    }

    package init(name: String, dtype: PackedDType, shape: [Int], data: Data) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.byteCount = data.count
        self.write = { sink in try sink.write(data) }
    }
}

package enum PackedWeightWriter {
    package static func write(
        to outputURL: URL, modelType: String, metadata: [String: String] = [:],
        configDigest: String? = nil, sourceFiles: [PackedSourceFile] = [],
        postBF16Conversion: Bool = false, payloads: [PackedTensorPayload]
    ) throws -> PackedHeader {
        guard PackedWeightFormat.qualifies(modelType: modelType) else {
            throw PackedWeightFormatError.unqualifiedModelType(modelType)
        }
        guard !payloads.isEmpty else {
            throw PackedWeightFormatError.emptyTensorInventory
        }
        let page = PackedWeightFormat.pageSize
        var seen = Set<String>()
        for payload in payloads {
            guard !payload.name.isEmpty, seen.insert(payload.name).inserted else {
                throw PackedWeightFormatError.invalidTensor(payload.name)
            }
        }

        // Hot weights first, then routed-expert banks, each group in name
        // order. The hot region is contiguous for one read-ahead hint.
        let ordered = payloads.sorted { lhs, rhs in
            let lhsLazy =
                PackedWeightLayoutPlanner.residency(
                    for: lhs.name, shape: lhs.shape, modelType: modelType) == .lazy
            let rhsLazy =
                PackedWeightLayoutPlanner.residency(
                    for: rhs.name, shape: rhs.shape, modelType: modelType) == .lazy
            if lhsLazy != rhsLazy { return !lhsLazy }
            return lhs.name < rhs.name
        }

        var entries = [PackedTensorEntry]()
        var relativeOffset = 0
        for payload in ordered {
            var elements = 1
            for dimension in payload.shape {
                let (product, overflow) = elements.multipliedReportingOverflow(by: dimension)
                guard !overflow else { throw PackedWeightFormatError.invalidTensor(payload.name) }
                elements = product
            }
            let (expected, overflow) = elements.multipliedReportingOverflow(
                by: payload.dtype.byteWidth)
            guard !overflow, expected == payload.byteCount, payload.byteCount > 0 else {
                throw PackedWeightFormatError.invalidTensor(payload.name)
            }
            guard
                let residency = PackedWeightLayoutPlanner.residency(
                    for: payload.name, shape: payload.shape, modelType: modelType)
            else { throw PackedWeightFormatError.unqualifiedModelType(modelType) }
            entries.append(
                PackedTensorEntry(
                    name: payload.name, dtype: payload.dtype, shape: payload.shape,
                    offset: relativeOffset, byteCount: payload.byteCount,
                    residency: residency))
            relativeOffset += PackedWeightFormat.align(payload.byteCount, to: page)
        }

        // Header JSON length is stable across the placeholder -> real digest
        // backfill because every digest is fixed-width lowercase hex. Write a
        // placeholder header first, stream payloads while hashing the exact
        // bytes written, then seek back to offset 20 and write the final
        // header with the same encoded length.
        let placeholderDigest = String(
            repeating: "0", count: PackedWeightChecksum.digestLength)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let sortedSourceFiles = sourceFiles.sorted { $0.name < $1.name }
        let placeholderHeader = PackedHeader(
            modelType: modelType, metadata: metadata, configDigest: configDigest,
            sourceFiles: sortedSourceFiles, postBF16Conversion: postBF16Conversion,
            weightsDigest: placeholderDigest,
            tensors: entries.map { entry in
                PackedTensorEntry(
                    name: entry.name, dtype: entry.dtype, shape: entry.shape,
                    offset: entry.offset, byteCount: entry.byteCount,
                    residency: entry.residency, payloadDigest: placeholderDigest)
            })
        let placeholderHeaderData: Data
        do { placeholderHeaderData = try encoder.encode(placeholderHeader) } catch {
            throw PackedWeightFormatError.malformedHeader("encode: \(error)")
        }
        guard placeholderHeaderData.count <= PackedWeightFormat.maximumHeaderBytes else {
            throw PackedWeightFormatError.headerTooLarge(placeholderHeaderData.count)
        }
        let dataStart = PackedWeightFormat.align(
            PackedWeightFormat.prefixBytes + placeholderHeaderData.count, to: page)

        let directory = outputURL.deletingLastPathComponent()
        let temporaryURL = directory.appendingPathComponent(
            ".\(outputURL.lastPathComponent).\(UUID().uuidString).tmp")
        guard FileManager.default.createFile(atPath: temporaryURL.path, contents: nil) else {
            throw PackedWeightFormatError.io("create \(temporaryURL.lastPathComponent)")
        }
        var succeeded = false
        defer {
            if !succeeded { try? FileManager.default.removeItem(at: temporaryURL) }
        }
        var finalHeader: PackedHeader?
        do {
            let handle = try FileHandle(forWritingTo: temporaryURL)
            defer { try? handle.close() }
            var prefix = Data(PackedWeightFormat.magic)
            var version = PackedWeightFormat.formatVersion.littleEndian
            var headerLength = UInt64(placeholderHeaderData.count).littleEndian
            withUnsafeBytes(of: &version) { prefix.append(contentsOf: $0) }
            withUnsafeBytes(of: &headerLength) { prefix.append(contentsOf: $0) }
            try handle.write(contentsOf: prefix)
            try handle.write(contentsOf: placeholderHeaderData)
            try writeZeros(
                handle,
                count: dataStart - (PackedWeightFormat.prefixBytes + placeholderHeaderData.count))

            var digests = [String]()
            digests.reserveCapacity(ordered.count)
            for (payload, entry) in zip(ordered, entries) {
                let expectedOffset = UInt64(dataStart + entry.offset)
                let currentOffset = try handle.offset()
                guard currentOffset == expectedOffset else {
                    throw PackedWeightFormatError.payloadMismatch(payload.name)
                }
                let sink = PackedPayloadSink(handle: handle)
                try payload.write(sink)
                let afterWrite = try handle.offset()
                guard sink.bytesWritten == payload.byteCount,
                    afterWrite == expectedOffset + UInt64(payload.byteCount)
                else {
                    throw PackedWeightFormatError.payloadMismatch(payload.name)
                }
                let digest = sink.finalizeDigest()
                guard PackedWeightChecksum.isValidHexDigest(digest) else {
                    throw PackedWeightFormatError.malformedHeader(
                        "digest for '\(payload.name)'")
                }
                digests.append(digest)
                let padding =
                    PackedWeightFormat.align(payload.byteCount, to: page) - payload.byteCount
                try writeZeros(handle, count: padding)
            }
            let finalEntries = zip(entries, digests).map { entry, digest in
                PackedTensorEntry(
                    name: entry.name, dtype: entry.dtype, shape: entry.shape,
                    offset: entry.offset, byteCount: entry.byteCount,
                    residency: entry.residency, payloadDigest: digest)
            }
            let weightsDigest = try PackedWeightChecksum.canonicalWeightsDigest(
                tensors: finalEntries.map {
                    (
                        name: $0.name, dtype: $0.dtype, shape: $0.shape,
                        byteCount: $0.byteCount,
                        payloadDigest: $0.payloadDigest ?? placeholderDigest
                    )
                })
            let header = PackedHeader(
                modelType: modelType, metadata: metadata, configDigest: configDigest,
                sourceFiles: sortedSourceFiles, postBF16Conversion: postBF16Conversion,
                weightsDigest: weightsDigest, tensors: finalEntries)
            let headerData: Data
            do { headerData = try encoder.encode(header) } catch {
                throw PackedWeightFormatError.malformedHeader("encode: \(error)")
            }
            guard headerData.count == placeholderHeaderData.count else {
                throw PackedWeightFormatError.malformedHeader(
                    "header size changed during checksum backfill")
            }
            try handle.seek(toOffset: UInt64(PackedWeightFormat.prefixBytes))
            try handle.write(contentsOf: headerData)
            try handle.synchronize()
            finalHeader = header
        } catch let error as PackedWeightFormatError {
            throw error
        } catch {
            throw PackedWeightFormatError.io("write \(outputURL.lastPathComponent): \(error)")
        }
        guard let header = finalHeader else {
            throw PackedWeightFormatError.io(
                "missing final header for \(outputURL.lastPathComponent)")
        }
        do {
            if FileManager.default.fileExists(atPath: outputURL.path) {
                _ = try FileManager.default.replaceItemAt(outputURL, withItemAt: temporaryURL)
            } else {
                try FileManager.default.moveItem(at: temporaryURL, to: outputURL)
            }
        } catch {
            throw PackedWeightFormatError.io("install \(outputURL.lastPathComponent): \(error)")
        }
        succeeded = true
        return header
    }

    private static func writeZeros(_ handle: FileHandle, count: Int) throws {
        guard count > 0 else { return }
        let chunk = Data(count: min(count, 1 << 20))
        var remaining = count
        while remaining > 0 {
            let bytes = min(remaining, chunk.count)
            try handle.write(contentsOf: bytes == chunk.count ? chunk : Data(count: bytes))
            remaining -= bytes
        }
    }
}

// MARK: - Reader and mapping

package final class PackedWeightFile {
    package let url: URL
    package let header: PackedHeader
    package let dataStart: Int
    package let fileSize: Int
    private let descriptor: Int32

    package var fileDescriptor: Int32 { descriptor }

    package init(url: URL) throws {
        let fd = open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else {
            throw PackedWeightFormatError.io(
                "open \(url.lastPathComponent): \(String(cString: strerror(errno)))")
        }
        do {
            var fileStat = stat()
            guard fstat(fd, &fileStat) == 0 else {
                throw PackedWeightFormatError.io(
                    "stat \(url.lastPathComponent): \(String(cString: strerror(errno)))")
            }
            let size = Int(fileStat.st_size)
            guard size >= PackedWeightFormat.prefixBytes else {
                throw PackedWeightFormatError.truncatedHeader
            }
            guard
                let prefix = try Self.readExact(
                    descriptor: fd, offset: 0, count: PackedWeightFormat.prefixBytes)
            else { throw PackedWeightFormatError.truncatedHeader }
            let prefixBytes = [UInt8](prefix)
            guard Array(prefixBytes[0 ..< 8]) == PackedWeightFormat.magic else {
                throw PackedWeightFormatError.invalidMagic
            }
            let (version, headerLength): (UInt32, UInt64) = prefix.withUnsafeBytes { bytes in
                let version = bytes.loadUnaligned(fromByteOffset: 8, as: UInt32.self).littleEndian
                let length = bytes.loadUnaligned(fromByteOffset: 12, as: UInt64.self).littleEndian
                return (version, length)
            }
            guard version == PackedWeightFormat.formatVersion else {
                throw PackedWeightFormatError.unsupportedVersion(Int(version))
            }
            guard headerLength > 0, headerLength <= UInt64(PackedWeightFormat.maximumHeaderBytes)
            else {
                throw PackedWeightFormatError.headerTooLarge(
                    Int(min(headerLength, UInt64(Int.max))))
            }
            guard PackedWeightFormat.prefixBytes + Int(headerLength) <= size else {
                throw PackedWeightFormatError.truncatedHeader
            }
            guard
                let headerData = try Self.readExact(
                    descriptor: fd, offset: PackedWeightFormat.prefixBytes, count: Int(headerLength)
                )
            else { throw PackedWeightFormatError.truncatedHeader }
            let decoded: PackedHeader
            do { decoded = try JSONDecoder().decode(PackedHeader.self, from: headerData) } catch {
                throw PackedWeightFormatError.malformedHeader("\(error)")
            }
            let start = PackedWeightFormat.align(
                PackedWeightFormat.prefixBytes + Int(headerLength), to: PackedWeightFormat.pageSize)
            try PackedWeightValidator.validate(header: decoded, fileSize: size, dataStart: start)
            self.url = url
            self.header = decoded
            self.dataStart = start
            self.fileSize = size
            self.descriptor = fd
        } catch {
            close(fd)
            throw error
        }
    }

    deinit {
        close(descriptor)
    }

    /// Read exactly `count` bytes at `offset` from the validated descriptor.
    /// `pread` does not move the descriptor offset and is safe for concurrent
    /// tensor copies. A short or failed read returns nil; callers map that to
    /// a truncated/out-of-bounds error.
    private static func readExact(descriptor: Int32, offset: Int, count: Int) throws -> Data? {
        guard count >= 0 else { return nil }
        if count == 0 { return Data() }
        var data = Data(count: count)
        var total = 0
        let ok: Bool = data.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return false }
            while total < count {
                let read = pread(
                    descriptor, base.advanced(by: total), count - total, off_t(offset + total))
                if read < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                if read == 0 { return false }
                total += Int(read)
            }
            return true
        }
        return ok ? data : nil
    }

    package func entry(named name: String) -> PackedTensorEntry? {
        header.tensors.first { $0.name == name }
    }

    package func fileOffset(for entry: PackedTensorEntry) -> Int {
        dataStart + entry.offset
    }

    package func readData(for entry: PackedTensorEntry) throws -> Data {
        guard
            let data = try Self.readExact(
                descriptor: descriptor, offset: fileOffset(for: entry), count: entry.byteCount)
        else { throw PackedWeightFormatError.outOfBoundsTensor(entry.name) }
        return data
    }

    /// Stream one tensor payload through SHA-256 using `pread` on the
    /// validated read-only descriptor, without loading the tensor into memory
    /// and without changing the file.
    package func payloadDigest(
        for entry: PackedTensorEntry, chunkSize: Int = PackedWeightVerifier.defaultChunkSize
    ) throws -> String {
        let chunk = max(1, chunkSize)
        let buffer = UnsafeMutableRawPointer.allocate(byteCount: chunk, alignment: 1)
        defer { buffer.deallocate() }
        var hasher = SHA256()
        let base = fileOffset(for: entry)
        var consumed = 0
        while consumed < entry.byteCount {
            let want = min(chunk, entry.byteCount - consumed)
            var got = 0
            while got < want {
                let read = pread(
                    descriptor, buffer.advanced(by: got), want - got,
                    off_t(base + consumed + got))
                if read < 0 {
                    if errno == EINTR { continue }
                    throw PackedWeightFormatError.io(
                        "read \(entry.name): \(String(cString: strerror(errno)))")
                }
                if read == 0 {
                    throw PackedWeightFormatError.outOfBoundsTensor(entry.name)
                }
                got += Int(read)
            }
            hasher.update(data: Data(bytesNoCopy: buffer, count: want, deallocator: .none))
            consumed += want
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    package func map(applyResidencyAdvice: Bool = true) throws -> PackedWeightMapping {
        try PackedWeightMapping(file: self, applyResidencyAdvice: applyResidencyAdvice)
    }

    package var layoutSummary: PackedWeightLayoutSummary {
        PackedWeightLayoutSummary(header: header, fileSize: fileSize)
    }
}

package struct PackedWeightVerificationReport: Equatable, Sendable {
    package let weightsDigest: String
    package let tensorCount: Int
    package let payloadBytes: Int
}

/// Offline, read-only checksum verifier for a `.wpack` file. Every tensor
/// payload is streamed through SHA-256 and compared with the header's
/// `payloadDigest`, then the canonical manifest digest is compared with the
/// header's `weightsDigest`. It never maps or writes the pack.
package enum PackedWeightVerifier {
    package static let defaultChunkSize = 4 * 1024 * 1024

    package static func verify(
        file: PackedWeightFile, chunkSize: Int = defaultChunkSize
    ) throws -> PackedWeightVerificationReport {
        guard let headerDigest = file.header.weightsDigest else {
            throw PackedWeightFormatError.missingChecksum("header weights digest")
        }
        guard PackedWeightChecksum.isValidHexDigest(headerDigest) else {
            throw PackedWeightFormatError.malformedChecksum("header weights digest")
        }
        var manifest = [
            (name: String, dtype: PackedDType, shape: [Int], byteCount: Int, payloadDigest: String)
        ]()
        manifest.reserveCapacity(file.header.tensors.count)
        var payloadBytes = 0
        for entry in file.header.tensors {
            guard let expected = entry.payloadDigest else {
                throw PackedWeightFormatError.missingChecksum(entry.name)
            }
            guard PackedWeightChecksum.isValidHexDigest(expected) else {
                throw PackedWeightFormatError.malformedChecksum(entry.name)
            }
            let actual = try file.payloadDigest(for: entry, chunkSize: chunkSize)
            guard actual == expected else {
                throw PackedWeightFormatError.checksumMismatch(entry.name)
            }
            manifest.append(
                (
                    name: entry.name, dtype: entry.dtype, shape: entry.shape,
                    byteCount: entry.byteCount, payloadDigest: actual
                ))
            payloadBytes += entry.byteCount
        }
        let computed = try PackedWeightChecksum.canonicalWeightsDigest(tensors: manifest)
        guard computed == headerDigest else {
            throw PackedWeightFormatError.weightsDigestMismatch(
                expected: headerDigest, actual: computed)
        }
        return PackedWeightVerificationReport(
            weightsDigest: computed, tensorCount: manifest.count, payloadBytes: payloadBytes)
    }

    package static func verify(
        url: URL, chunkSize: Int = defaultChunkSize
    ) throws -> PackedWeightVerificationReport {
        let file = try PackedWeightFile(url: url)
        return try verify(file: file, chunkSize: chunkSize)
    }
}

/// One read-only mapping of a pack file. MLX arrays created over its pages
/// capture this object in their finalizer, so the mapping stays alive while
/// any array refers to it and is unmapped after the last array is released.
package final class PackedWeightMapping: @unchecked Sendable {
    private let base: UnsafeMutableRawPointer
    private let length: Int
    private let pageSize: Int

    package init(file: PackedWeightFile, applyResidencyAdvice: Bool = true) throws {
        let mapped = mmap(nil, file.fileSize, PROT_READ, MAP_SHARED, file.fileDescriptor, 0)
        guard mapped != MAP_FAILED, let pointer = mapped else {
            throw PackedWeightFormatError.io(
                "mmap \(file.url.lastPathComponent): \(String(cString: strerror(errno)))")
        }
        self.base = UnsafeMutableRawPointer(pointer)
        self.length = file.fileSize
        self.pageSize = PackedWeightFormat.runtimePageSize
        if applyResidencyAdvice {
            advise(file: file)
        }
    }

    deinit {
        munmap(base, length)
    }

    package func pointer(for entry: PackedTensorEntry, in file: PackedWeightFile)
        -> UnsafeMutableRawPointer
    {
        base.advanced(by: file.fileOffset(for: entry))
    }

    private func advise(file: PackedWeightFile) {
        // Routed experts are read out of order: suppress kernel read-ahead.
        for entry in file.header.tensors where entry.residency == .lazy {
            adviseRange(
                fileOffset: file.fileOffset(for: entry), count: entry.byteCount, advice: MADV_RANDOM
            )
        }
        // The pack writer puts hot tensors first; hint each contiguous run
        // without touching a page table entry.
        let hot = file.header.tensors.filter { $0.residency == .hot }.sorted {
            $0.offset < $1.offset
        }
        var runStart: (start: Int, end: Int)?
        for entry in hot {
            let start = file.fileOffset(for: entry)
            let end = start + entry.byteCount
            if let current = runStart, start <= current.end {
                runStart = (current.start, max(current.end, end))
            } else {
                if let current = runStart {
                    adviseRange(
                        fileOffset: current.start, count: current.end - current.start,
                        advice: MADV_WILLNEED)
                }
                runStart = (start, end)
            }
        }
        if let current = runStart {
            adviseRange(
                fileOffset: current.start, count: current.end - current.start, advice: MADV_WILLNEED
            )
        }
    }

    private func adviseRange(fileOffset: Int, count: Int, advice: Int32) {
        guard count > 0, fileOffset >= 0, fileOffset < length else { return }
        let start = fileOffset - (fileOffset % pageSize)
        let end = min(length, PackedWeightFormat.align(fileOffset + count, to: pageSize))
        guard end > start else { return }
        _ = madvise(base.advanced(by: start), end - start, advice)
    }
}

// MARK: - Eligibility and fallback

package enum PackedWeightDecision: Equatable, Sendable {
    case usePack(URL)
    case stock(String)

    package var packURL: URL? {
        if case .usePack(let url) = self { return url }
        return nil
    }
}

package enum PackedWeightEligibility {
    package static func decide(
        environment: [String: String], modelDirectory: URL, configModelType: String?,
        hasExcludedComponents: Bool, usesDefaultComponentLoading: Bool
    ) -> PackedWeightDecision {
        guard PackedWeightFormat.isEnabled(environment: environment) else {
            return .stock("switch off")
        }
        guard usesDefaultComponentLoading else {
            return .stock("component loading is not on first use")
        }
        guard !hasExcludedComponents else {
            return .stock("excluded components selected")
        }
        guard let modelType = configModelType,
            PackedWeightFormat.qualifies(modelType: modelType)
        else {
            return .stock("model type not qualified")
        }
        let url = PackedWeightFormat.packURL(
            modelDirectory: modelDirectory, environment: environment)
        guard FileManager.default.fileExists(atPath: url.path) else {
            return .stock("pack file absent")
        }
        return .usePack(url)
    }
}
