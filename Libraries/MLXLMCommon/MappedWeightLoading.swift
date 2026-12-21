// Copyright © 2026 Eigen Labs.
//
// Lazy, zero-copy weight loading over memory-mapped safetensors shards.
//
// Opt in with DARKBLOOM_MMAP_WEIGHTS=1/true/yes/on (default off until the Gemma 4
// correctness gate and decode A/B). When enabled, loadModelCheckpoint
// maps each file's read-tensor ranges page-aligned (MAP_PRIVATE, clean
// file-backed pages), wraps each range once in an MLXArray over the mapping
// via MLXArray(rawPointer:) and builds every tensor as a zero-copy
// AsStrided/View/Reshape view over that buffer. Data pages are faulted by the
// OS on first use (lazy loading) and remain reclaimable clean page-cache pages
// instead of anonymous MLX allocations.
//
// Dropped mappings park in a bounded LRU keyed by path + stat fingerprint;
// a later load of the same unchanged shard re-wraps the parked mapping
// without open/mmap (warm re-entry), while the OS may evict its pages freely.
// Any malformed/unsupported/oversized file returns nil so the caller falls
// back to the stock loader with identical errors and bytes.

import Foundation
import MLX

#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

extension MappedSafetensorsIndex.DType {
    var mlxDType: DType {
        switch self {
        case .F32: .float32
        case .F16: .float16
        case .BF16: .bfloat16
        case .I64: .int64
        case .I32: .int32
        case .I16: .int16
        case .I8: .int8
        case .U64: .uint64
        case .U32: .uint32
        case .U16: .uint16
        case .U8: .uint8
        case .BOOL: .bool
        case .C64: .complex64
        // Mirrors MLX's safetensors reader: both 8-bit float encodings load
        // as raw uint8 payloads.
        case .F8_E4M3, .F8_E8M0: .uint8
        }
    }
}

public struct MappedWeightResidencySnapshot: Equatable, Sendable {
    public let enabled: Bool
    public let activeRanges: Int
    public let parkedRanges: Int
    public let activeBytes: Int
    public let parkedBytes: Int
    public let mappedRangesCreated: Int
    public let mapReuses: Int
    public let mappedTensorBytes: Int
    public let zeroCopyCandidateBytes: Int
    public let copyFallbackBytes: Int
}

/// Public residency view for diagnostics. All state is process-wide (one MLX
/// allocator per process).
public enum MappedWeightResidency {
    public static let environmentKey = "DARKBLOOM_MMAP_WEIGHTS"
    /// Mapped ranges are kept at or below Int32.max bytes, the largest Swift
    /// MLX shape dimension; larger tensors or ranges fall back to the stock
    /// loader.
    public static let maxMappedRangeBytes = Int(Int32.max)
    public static let maxParkedRanges = 64
    public static let maxParkedBytes = 64 * 1024 * 1024 * 1024

    public static func isEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard
            let raw = environment[environmentKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    public static func snapshot() -> MappedWeightResidencySnapshot {
        MappedRangeCache.shared.snapshot()
    }

    /// Drop every parked (ownerless) mapping. Active mappings are untouched.
    @discardableResult
    public static func releaseParkedMappings() -> Int {
        MappedRangeCache.shared.releaseParkedMappings()
    }
}

final class MappedRange: @unchecked Sendable {
    let key: MappedRangeCache.Key
    let pointer: UnsafeMutableRawPointer
    let length: Int
    private let lock = NSLock()
    private var activeOwners = 0
    private var retired = false
    private var unmapped = false
    private weak var activeBase: MLXArray?

    init(key: MappedRangeCache.Key, fileOffset: Int, length: Int) throws {
        self.key = key
        self.length = length
        #if canImport(Darwin)
        let fd = open(key.path, O_RDONLY)
        #else
        let fd = open(key.path, O_RDONLY | O_CLOEXEC)
        #endif
        guard fd >= 0 else {
            throw MappedSafetensorsError.fileUnreadable("open failed for \(key.path)")
        }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0 else {
            throw MappedSafetensorsError.fileUnreadable("fstat failed for \(key.path)")
        }
        let fingerprint: MappedFileFingerprint
        #if canImport(Darwin)
        fingerprint = MappedFileFingerprint(
            device: UInt64(info.st_dev), inode: UInt64(info.st_ino),
            size: Int64(info.st_size), mtimeSeconds: Int64(info.st_mtimespec.tv_sec),
            mtimeNanoseconds: Int64(info.st_mtimespec.tv_nsec))
        #elseif canImport(Glibc)
        fingerprint = MappedFileFingerprint(
            device: UInt64(info.st_dev), inode: UInt64(info.st_ino),
            size: Int64(info.st_size), mtimeSeconds: Int64(info.st_mtim.tv_sec),
            mtimeNanoseconds: Int64(info.st_mtim.tv_nsec))
        #endif
        guard fingerprint == key.fingerprint else {
            throw MappedSafetensorsError.fileUnreadable("file changed while mapping \(key.path)")
        }
        let mapped = mmap(
            nil, length, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, off_t(fileOffset))
        guard mapped != MAP_FAILED, let mappedPointer = mapped else {
            throw MappedSafetensorsError.fileUnreadable("mmap failed for \(key.path)")
        }
        pointer = mappedPointer
        activeOwners = 1
    }

    var activeOwnerCount: Int { lock.withLock { activeOwners } }
    var mappedBytes: Int { length }

    func sharedActiveBase() -> MLXArray? {
        lock.withLock { activeOwners > 0 ? activeBase : nil }
    }

    func setActiveBase(_ base: MLXArray) {
        lock.withLock {
            if activeOwners > 0 { activeBase = base }
        }
    }

    func retainOwner() {
        lock.withLock { activeOwners += 1 }
    }

    /// Returns true when this call left the mapping ownerless and retired it.
    @discardableResult
    func releaseOwner() -> Bool {
        lock.withLock {
            activeOwners = max(0, activeOwners - 1)
            if activeOwners == 0 {
                activeBase = nil
                if retired {
                    unmapLocked()
                    return true
                }
            }
            return false
        }
    }

    /// Remove from active use: unmap now when no MLX array still owns the
    /// mapping, otherwise unmap as soon as the last owner releases it.
    func retire() {
        lock.withLock {
            retired = true
            if activeOwners == 0 { unmapLocked() }
        }
    }

    private func unmapLocked() {
        guard !unmapped else { return }
        unmapped = true
        _ = munmap(pointer, length)
    }

    deinit {
        lock.withLock { unmapLocked() }
    }
}

final class MappedRangeCache: @unchecked Sendable {
    struct Key: Hashable, Sendable {
        let path: String
        let fileOffset: Int
        let length: Int
        let fingerprint: MappedFileFingerprint
    }

    static let shared = MappedRangeCache()

    private struct Entry {
        let mapping: MappedRange
        var lastUsed: UInt64
    }

    private let lock = NSLock()
    private var entries: [Key: Entry] = [:]
    private var sequence: UInt64 = 0
    private var mappedRangesCreated = 0
    private var mapReuses = 0
    private var mappedTensorBytes = 0
    private var zeroCopyCandidateBytes = 0
    private var copyFallbackBytes = 0

    /// Acquire a mapping and a shared `MLXArray` base buffer over it.
    /// - Parked (`activeOwnerCount == 0`) mappings are reused with a fresh
    ///   `MLXArray(rawPointer:)` wrapper.
    /// - Active mappings whose live `activeBase` is still referenced share
    ///   that exact `MLXArray` (single `allocator::Data`, accurate `use_count()`).
    /// - Active mappings whose `activeBase` has already been dropped while
    ///   derived model tensors still keep `activeOwnerCount > 0` are NOT
    ///   re-wrapped with a second raw-pointer `MLXArray`; instead the caller
    ///   receives a private uncached `MAP_PRIVATE` mapping retired on release,
    ///   preventing cross-loader raw-pointer aliasing.
    func acquireBase(
        key: Key, fileOffset: Int, length: Int
    ) throws -> (mapping: MappedRange, base: MLXArray, reused: Bool) {
        var reusedParked: MappedRange?
        lock.lock()
        if var entry = entries[key] {
            if entry.mapping.activeOwnerCount == 0 {
                entry.mapping.retainOwner()
                sequence &+= 1
                entry.lastUsed = sequence
                entries[key] = entry
                mapReuses += 1
                reusedParked = entry.mapping
            } else if let sharedBase = entry.mapping.sharedActiveBase() {
                sequence &+= 1
                entry.lastUsed = sequence
                entries[key] = entry
                mapReuses += 1
                lock.unlock()
                return (entry.mapping, sharedBase, true)
            }
        }
        lock.unlock()

        if let mapping = reusedParked {
            let base = makeBaseArray(for: mapping, length: length)
            mapping.setActiveBase(base)
            return (mapping, base, true)
        }

        let created = try MappedRange(key: key, fileOffset: fileOffset, length: length)
        var createdBase: MLXArray? = makeBaseArray(for: created, length: length)

        var racedParked: MappedRange?
        var racedShared: (MappedRange, MLXArray)?
        lock.lock()
        // A concurrent loader may have mapped the same range meanwhile.
        if var existing = entries[key] {
            if existing.mapping.activeOwnerCount == 0 {
                existing.mapping.retainOwner()
                sequence &+= 1
                existing.lastUsed = sequence
                entries[key] = existing
                mapReuses += 1
                created.retire()
                racedParked = existing.mapping
            } else if let sharedBase = existing.mapping.sharedActiveBase() {
                sequence &+= 1
                existing.lastUsed = sequence
                entries[key] = existing
                mapReuses += 1
                created.retire()
                racedShared = (existing.mapping, sharedBase)
            } else {
                // Another loader still owns `existing` without a shareable
                // base; keep `created` as a private uncached mapping retired
                // as soon as its last owner releases it.
                created.retire()
                mappedRangesCreated += 1
                let base = createdBase!
                lock.unlock()
                return (created, base, false)
            }
        } else {
            let base = createdBase!
            created.setActiveBase(base)
            sequence &+= 1
            entries[key] = Entry(mapping: created, lastUsed: sequence)
            mappedRangesCreated += 1
            enforceParkedLimitLocked()
            lock.unlock()
            return (created, base, false)
        }
        lock.unlock()

        // Drop the unused base outside `lock` so its finalizer can release and
        // unmap `created` without re-entering `lock`.
        createdBase = nil
        if let (mapping, sharedBase) = racedShared {
            return (mapping, sharedBase, true)
        }
        let mapping = racedParked!
        let base = makeBaseArray(for: mapping, length: length)
        mapping.setActiveBase(base)
        return (mapping, base, true)
    }

    private func makeBaseArray(for mapping: MappedRange, length: Int) -> MLXArray {
        MLXArray(rawPointer: mapping.pointer, [length], dtype: .uint8) {
            self.releaseOwner(mapping)
        }
    }

    /// Called by the MLX buffer finalizer when one owner's array is freed.
    func releaseOwner(_ mapping: MappedRange) {
        lock.lock()
        let leftRetired = mapping.releaseOwner()
        if leftRetired {
            let keys = entries.filter { $0.value.mapping === mapping }.map(\.key)
            for key in keys { entries.removeValue(forKey: key) }
        } else if mapping.activeOwnerCount == 0 {
            enforceParkedLimitLocked()
        }
        lock.unlock()
    }

    func noteTensor(byteCount: Int, zeroCopyCandidate: Bool) {
        lock.lock()
        mappedTensorBytes += byteCount
        if zeroCopyCandidate {
            zeroCopyCandidateBytes += byteCount
        } else {
            copyFallbackBytes += byteCount
        }
        lock.unlock()
    }

    @discardableResult
    func releaseParkedMappings() -> Int {
        lock.lock()
        let parkedKeys = entries.filter { $0.value.mapping.activeOwnerCount == 0 }.map(\.key)
        let mappings = parkedKeys.compactMap { entries.removeValue(forKey: $0)?.mapping }
        lock.unlock()
        for mapping in mappings { mapping.retire() }
        return mappings.count
    }

    private func enforceParkedLimitLocked() {
        func parkedEntries() -> [(key: Key, entry: Entry)] {
            entries.filter { $0.value.mapping.activeOwnerCount == 0 }
                .map { (key: $0.key, entry: $0.value) }
        }
        var parked = parkedEntries()
        var parkedBytes = parked.reduce(0) { $0 + $1.entry.mapping.mappedBytes }
        while parked.count > MappedWeightResidency.maxParkedRanges
            || parkedBytes > MappedWeightResidency.maxParkedBytes,
            let oldest = parked.min(by: { $0.entry.lastUsed < $1.entry.lastUsed })
        {
            entries.removeValue(forKey: oldest.key)
            parked.removeAll { $0.key == oldest.key }
            parkedBytes -= oldest.entry.mapping.mappedBytes
            oldest.entry.mapping.retire()
        }
    }

    func snapshot() -> MappedWeightResidencySnapshot {
        lock.lock()
        defer { lock.unlock() }
        var activeRanges = 0
        var parkedRanges = 0
        var activeBytes = 0
        var parkedBytes = 0
        for entry in entries.values {
            if entry.mapping.activeOwnerCount > 0 {
                activeRanges += 1
                activeBytes += entry.mapping.mappedBytes
            } else {
                parkedRanges += 1
                parkedBytes += entry.mapping.mappedBytes
            }
        }
        return MappedWeightResidencySnapshot(
            enabled: MappedWeightResidency.isEnabled(),
            activeRanges: activeRanges, parkedRanges: parkedRanges,
            activeBytes: activeBytes, parkedBytes: parkedBytes,
            mappedRangesCreated: mappedRangesCreated, mapReuses: mapReuses,
            mappedTensorBytes: mappedTensorBytes,
            zeroCopyCandidateBytes: zeroCopyCandidateBytes,
            copyFallbackBytes: copyFallbackBytes)
    }
}

enum MappedWeightLoading {
    /// Build the checkpoint from memory-mapped weights. Returns nil when the
    /// caller must use the stock loader (feature off, unsupported file, or a
    /// mapping that could not be created). Errors in header validation are
    /// also returned as nil by the hook so the stock loader owns the error.
    static func loadModelCheckpoint(
        urls: [URL], isRead: @escaping @Sendable (String) -> Bool
    ) throws -> ModelCheckpoint? {
        guard MappedWeightResidency.isEnabled() else { return nil }
        var weights: [String: MLXArray] = [:]
        var weightMetadata: [String: [String: String]] = [:]
        var firstMetadata: [String: String]?
        var mappedRangeHolders: [MLXArray] = []
        for url in urls {
            let resolvedURL = url.resolvingSymlinksInPath()
            let path = resolvedURL.standardizedFileURL.path
            let fingerprint = try MappedFileFingerprint.current(of: resolvedURL)
            let index = try MappedSafetensorsIndex.parse(fileURL: resolvedURL)
            let readTensors = index.tensors.filter { isRead($0.name) }
            if firstMetadata == nil, !index.metadata.isEmpty {
                firstMetadata = index.metadata
            }
            guard !readTensors.isEmpty else {
                // Still a real file whose metadata the checkpoint exposes.
                continue
            }
            if readTensors.contains(where: {
                $0.byteCount == 0 || !MappedSafetensorsIndex.fitsMLXShape($0)
            }) {
                return nil
            }
            let ranges = index.pageAlignedRanges(for: readTensors)
            for range in ranges {
                guard range.length > 0,
                    range.length <= MappedWeightResidency.maxMappedRangeBytes
                else { return nil }
                let key = MappedRangeCache.Key(
                    path: path, fileOffset: range.fileOffset, length: range.length,
                    fingerprint: fingerprint)
                let (_, base, _) = try MappedRangeCache.shared.acquireBase(
                    key: key, fileOffset: range.fileOffset, length: range.length)
                mappedRangeHolders.append(base)
                for tensor in range.tensors {
                    let offset = range.offsetInRange(of: tensor, dataStart: index.dataStart)
                    guard offset >= 0, offset + tensor.byteCount <= range.length else {
                        return nil
                    }
                    // MLX custom Metal kernels bind fewer than eight elements
                    // in the constant address space. A dtype-aligned view can
                    // still have a half-word buffer offset (Gemma layer_scalar).
                    // Give these tiny arguments independent offset-zero storage.
                    let smallArgument = tensor.byteCount / tensor.dtype.byteSize < 8
                    if smallArgument {
                        // Read the live base: MLX may have copied a rejected
                        // no-copy buffer and released the raw mapping already.
                        let bytes = base.asData(access: .noCopy).data.subdata(
                            in: offset ..< (offset + tensor.byteCount))
                        weights[tensor.name] = MLXArray(
                            bytes, tensor.shape, dtype: tensor.dtype.mlxDType)
                    } else {
                        let flat = asStrided(
                            base, [tensor.byteCount], strides: [1], offset: offset)
                        let typed = flat.view(dtype: tensor.dtype.mlxDType)
                        weights[tensor.name] = typed.reshaped(tensor.shape)
                    }
                    weightMetadata[tensor.name] = index.metadata
                    MappedRangeCache.shared.noteTensor(
                        byteCount: tensor.byteCount,
                        zeroCopyCandidate: !smallArgument && offset % tensor.dtype.byteSize == 0)
                }
            }
        }
        var checkpoint = ModelCheckpoint(
            weights: weights, metadata: firstMetadata ?? [:],
            weightMetadata: weightMetadata)
        checkpoint.mappedRangeHolders = mappedRangeHolders
        return checkpoint
    }
}
