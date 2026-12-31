// Copyright © 2026 Eigen Labs.

import Foundation

#if canImport(CryptoKit)
import CryptoKit
#else
import Crypto
#endif

/// A weight file whose SHA-256 is known beforehand, with a sum over its chunk digests.
///
/// A file's SHA-256 is one chain and runs on one core, its chunk digests run on many.
/// `partSum` covers the file's length, the chunk size and every chunk digest in file
/// order, so a file that gives the same part sum has the same bytes, and with them this
/// SHA-256. That only holds for a pair taken from one file by a source the caller trusts
/// as much as its own code: a wrong pair names the wrong file.
public struct KnownWeightFile: Sendable, Equatable {
    /// The whole file's SHA-256, 32 bytes.
    public let sha256: Data
    public let byteCount: Int
    public let chunkSize: Int
    /// `partSum(byteCount:chunkSize:chunkDigests:)` of the file, 32 bytes.
    public let partSum: Data

    public init(sha256: Data, byteCount: Int, chunkSize: Int, partSum: Data) {
        self.sha256 = sha256
        self.byteCount = byteCount
        self.chunkSize = chunkSize
        self.partSum = partSum
    }

    /// SHA-256 over a fixed heading, the length and the chunk size (each 8 bytes, little
    /// endian) and the chunk digests in file order.
    public static func partSum(byteCount: Int, chunkSize: Int, chunkDigests: Data) -> Data {
        var hasher = SHA256()
        hasher.update(data: Data("darkbloom weight file parts v1\n".utf8))
        for value in [UInt64(byteCount), UInt64(chunkSize)] {
            withUnsafeBytes(of: value.littleEndian) { hasher.update(bufferPointer: $0) }
        }
        hasher.update(data: chunkDigests)
        return Data(hasher.finalize())
    }
}

extension ChunkVerifiedWeightFile {
    /// What a file's parts say about it.
    public enum PartsCheck: Sendable {
        /// The file is `known`, and is read through its checked chunk digests.
        case matched(ChunkVerifiedWeightFile, known: KnownWeightFile)
        /// No known file has this length and chunk size; nothing was read.
        case unknown
        /// The file has a known file's length and other bytes.
        case different
    }

    /// Reads done at once by `checkingParts`, and the bytes of each: 32 MiB in all.
    static let partReaders = 16
    static let partReadBytes = 2 << 20

    /// Reads the file at `url` once, its chunks on several cores and without its SHA-256,
    /// and compares its part sum with those of `known`. Only `matched` verifies the file:
    /// after any other result it still has to be measured (`measuring`).
    public static func checkingParts(
        url: URL, known: [KnownWeightFile],
        chunkSize: Int = WeightFileChunkDigests.defaultChunkSize, cached: Bool = false
    ) throws -> PartsCheck {
        let file = try WeightFileDescriptor(url: url, cached: cached)
        return try checkingParts(
            file, reopenURL: url, known: known, chunkSize: chunkSize
        ) { try file.readFully(into: $0, at: $1) }
    }

    static func checkingParts(
        _ file: WeightFileDescriptor, reopenURL: URL?, known: [KnownWeightFile], chunkSize: Int,
        read: @Sendable (UnsafeMutableRawBufferPointer, Int) throws -> Void
    ) throws -> PartsCheck {
        let candidates = candidates(for: file, in: known, chunkSize)
        guard !candidates.isEmpty else { return .unknown }
        let digests = try chunkDigests(
            byteCount: file.byteCount, chunkSize: chunkSize,
            places: { range, window, buffer in
                let start = range.lowerBound - window.lowerBound
                return [
                    UnsafeMutableRawBufferPointer(rebasing: buffer[start ..< start + range.count])
                ]
            }, read: { try read($0[0], $1) })
        guard let match = match(digests, of: file, among: candidates, chunkSize) else {
            return .different
        }
        return .matched(
            try verified(file, digests, reopenURL: reopenURL, chunkSize), known: match)
    }

    /// `checkingParts` with the file cache, that also holds those tensors of a safetensors file
    /// whose names pass `holds`, the ones the load will take (`measuringAndHolding`). Each reader
    /// puts its chunks where they stay and hashes them there. `held` is nil unless the file
    /// matched and can be held; after any other result nothing of the file stays in memory.
    public static func checkingPartsAndHolding(
        url: URL, known: [KnownWeightFile],
        chunkSize: Int = WeightFileChunkDigests.defaultChunkSize, holds: (String) -> Bool
    ) throws -> (check: PartsCheck, held: HeldWeightTensors?) {
        let file = try WeightFileDescriptor(url: url, cached: true)
        return try checkingPartsAndHolding(
            file, reopenURL: url, known: known, chunkSize: chunkSize, holds: holds
        ) { try file.readFully(into: $0, at: $1) }
    }

    static func checkingPartsAndHolding(
        _ file: WeightFileDescriptor, reopenURL: URL, known: [KnownWeightFile], chunkSize: Int,
        holds: (String) -> Bool,
        read: @Sendable ([UnsafeMutableRawBufferPointer], Int) throws -> Void
    ) throws -> (check: PartsCheck, held: HeldWeightTensors?) {
        let candidates = candidates(for: file, in: known, chunkSize)
        guard !candidates.isEmpty else { return (.unknown, nil) }
        guard let status = HeldWeightFileStatus(file),
            let layout = try HeldWeightLayout(file: file, holds: holds),
            let pages = HeldWeightReader.reserve(layout)
        else {
            let check = try checkingParts(
                file, reopenURL: reopenURL, known: known, chunkSize: chunkSize
            ) { try read([$0], $1) }
            return (check, nil)
        }
        let header = UnsafeMutableRawBufferPointer.allocate(
            byteCount: layout.dataStart, alignment: 16)
        defer { header.deallocate() }
        // Every byte of the file has one place, and each reader writes only what it took.
        nonisolated(unsafe) let (place, headerPlace) = (layout, header)
        let digests = try chunkDigests(
            byteCount: file.byteCount, chunkSize: chunkSize,
            places: { range, window, buffer in
                place.pieces(
                    of: range, header: headerPlace, pages: pages, window: window, passing: buffer)
            }, read: read)
        // Read-only from the last byte to the hand-over, before any sum counts.
        let isLayout = layout.header.withUnsafeBytes {
            $0.count == header.count
                && memcmp($0.baseAddress!, header.baseAddress!, header.count) == 0
        }
        let isSealed = isLayout && pages.allSatisfy { $0?.protect(writable: false) != false }
        guard let match = match(digests, of: file, among: candidates, chunkSize) else {
            return (.different, nil)
        }
        let checked = try verified(file, digests, reopenURL: reopenURL, chunkSize)
        let held =
            isSealed
            ? HeldWeightTensors(
                file: file, status: status, layout: layout, pages: pages, sha256: match.sha256)
            : nil
        return (.matched(checked, known: match), held)
    }

    /// The files of `known` that `file` can be, by its length.
    private static func candidates(
        for file: WeightFileDescriptor, in known: [KnownWeightFile], _ chunkSize: Int
    ) -> [KnownWeightFile] {
        known.filter { $0.byteCount == file.byteCount && $0.chunkSize == chunkSize }
    }

    private static func match(
        _ digests: Data, of file: WeightFileDescriptor, among candidates: [KnownWeightFile],
        _ chunkSize: Int
    ) -> KnownWeightFile? {
        let sum = KnownWeightFile.partSum(
            byteCount: file.byteCount, chunkSize: chunkSize, chunkDigests: digests)
        return candidates.first { $0.partSum == sum }
    }

    private static func verified(
        _ file: WeightFileDescriptor, _ digests: Data, reopenURL: URL?, _ chunkSize: Int
    ) throws -> ChunkVerifiedWeightFile {
        try ChunkVerifiedWeightFile(
            file: file,
            chunks: WeightFileChunkDigests(
                byteCount: file.byteCount, chunkSize: chunkSize, digests: digests),
            reopenURL: reopenURL)
    }

    /// The digest of every chunk in file order. Each reader takes the next few chunks not
    /// yet taken, so a slow read holds up no other. `places` gives the memory a range of the
    /// file goes to: of the window being read, which `read` fills, and of each chunk in it.
    /// The buffer it gets is the reader's own and as long as a window.
    private static func chunkDigests(
        byteCount: Int, chunkSize: Int,
        places:
            @Sendable (
                _ range: Range<Int>, _ window: Range<Int>, _ buffer: UnsafeMutableRawBufferPointer
            ) -> [UnsafeMutableRawBufferPointer],
        read: @Sendable ([UnsafeMutableRawBufferPointer], Int) throws -> Void
    ) throws -> Data {
        precondition(chunkSize > 0)
        let chunkCount = (byteCount + chunkSize - 1) / chunkSize
        let readSize = max(1, partReadBytes / chunkSize) * chunkSize
        let digests = UnsafeMutableRawBufferPointer.allocate(
            byteCount: chunkCount * SHA256.byteCount, alignment: 16)
        defer { digests.deallocate() }
        // Each reader writes only the digests of the chunks it took.
        nonisolated(unsafe) let output = digests
        let reads = PartReads(count: (byteCount + readSize - 1) / readSize)
        DispatchQueue.concurrentPerform(iterations: min(partReaders, reads.count)) { _ in
            let buffer = UnsafeMutableRawBufferPointer.allocate(
                byteCount: readSize, alignment: 16384)
            defer { buffer.deallocate() }
            while let index = reads.next() {
                let start = index * readSize
                let window = start ..< min(start + readSize, byteCount)
                do { try read(places(window, window, buffer), start) } catch {
                    return reads.fail(error)
                }
                for chunk in stride(from: start, to: window.upperBound, by: chunkSize) {
                    let range = chunk ..< min(chunk + chunkSize, window.upperBound)
                    var hasher = SHA256()
                    for piece in places(range, window, buffer) {
                        hasher.update(bufferPointer: UnsafeRawBufferPointer(piece))
                    }
                    let slot = chunk / chunkSize * SHA256.byteCount
                    hasher.finalize().withUnsafeBytes {
                        UnsafeMutableRawBufferPointer(
                            rebasing: output[slot ..< slot + SHA256.byteCount]
                        ).copyMemory(from: $0)
                    }
                }
            }
        }
        try reads.check()
        return Data(UnsafeRawBufferPointer(digests))
    }
}

/// Hands out the reads of a file one by one; none after the first failure.
private final class PartReads: @unchecked Sendable {
    let count: Int
    private let lock = NSLock()
    private var taken = 0
    private var failure: (any Error)?

    init(count: Int) { self.count = count }

    func next() -> Int? {
        lock.withLock {
            guard failure == nil, taken < count else { return nil }
            defer { taken += 1 }
            return taken
        }
    }

    func fail(_ error: any Error) { lock.withLock { if failure == nil { failure = error } } }

    func check() throws { if let failure = lock.withLock({ failure }) { throw failure } }
}
