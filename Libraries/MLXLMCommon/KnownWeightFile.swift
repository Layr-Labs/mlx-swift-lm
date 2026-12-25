// Copyright © 2026 Eigen Labs.

#if canImport(CryptoKit)
import CryptoKit
#else
import Crypto
#endif
import Foundation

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
        let candidates = known.filter {
            $0.byteCount == file.byteCount && $0.chunkSize == chunkSize
        }
        guard !candidates.isEmpty else { return .unknown }
        let digests = try chunkDigests(byteCount: file.byteCount, chunkSize: chunkSize, read: read)
        let sum = KnownWeightFile.partSum(
            byteCount: file.byteCount, chunkSize: chunkSize, chunkDigests: digests)
        guard let match = candidates.first(where: { $0.partSum == sum }) else { return .different }
        let chunks = WeightFileChunkDigests(
            byteCount: file.byteCount, chunkSize: chunkSize, digests: digests)
        return .matched(
            try ChunkVerifiedWeightFile(file: file, chunks: chunks, reopenURL: reopenURL),
            known: match)
    }

    /// The digest of every chunk in file order. Each reader takes the next few chunks not
    /// yet taken, so a slow read holds up no other.
    private static func chunkDigests(
        byteCount: Int, chunkSize: Int,
        read: @Sendable (UnsafeMutableRawBufferPointer, Int) throws -> Void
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
                let region = UnsafeMutableRawBufferPointer(
                    rebasing: buffer[..<min(readSize, byteCount - start)])
                do { try read(region, start) } catch { return reads.fail(error) }
                for offset in stride(from: 0, to: region.count, by: chunkSize) {
                    var hasher = SHA256()
                    hasher.update(
                        bufferPointer: UnsafeRawBufferPointer(
                            rebasing: region[offset ..< min(offset + chunkSize, region.count)]))
                    let slot = (start + offset) / chunkSize * SHA256.byteCount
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
