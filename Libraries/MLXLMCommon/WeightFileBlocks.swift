import Foundation
import MLX

#if canImport(CryptoKit)
import CryptoKit
#else
import Crypto
#endif

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// SHA-256 digests of the small blocks under chosen byte ranges of a file, measured in
/// the same pass as its chunk digests.
///
/// Small random reads, such as the rows of a large table read from a mapping, can be
/// checked against these without reading a whole chunk. Blocks start at multiples of
/// `blockSize` from the start of the file.
public struct WeightFileBlockDigests: Sendable, Equatable {
    /// Small enough that a decode step's gather hashes a few KiB per row, at 32
    /// bytes of digest per block (8 MB per GB of table).
    public static let defaultBlockSize = 4 << 10

    public let byteCount: Int
    public let blockSize: Int
    /// Runs of consecutive measured blocks, in file order, and where each run's
    /// digests start in `digests` (counted in digests).
    let runs: [Run]
    /// 32 bytes per measured block, run after run.
    var digests: Data

    struct Run: Sendable, Equatable {
        let blocks: Range<Int>
        let firstDigest: Int

        /// The byte offset in `digests` of the digest of block `index`, a block of this run.
        func digestOffset(ofBlock index: Int) -> Int {
            (firstDigest + index - blocks.lowerBound) * SHA256.byteCount
        }
    }

    /// Blocks covering `ranges` of a `byteCount`-byte file, with no digests yet.
    init(byteCount: Int, blockSize: Int, ranges: [Range<Int>]) {
        precondition(blockSize > 0)
        self.byteCount = byteCount
        self.blockSize = blockSize
        let touched =
            ranges
            .map { $0.clamped(to: 0 ..< byteCount) }
            .filter { !$0.isEmpty }
            .map { $0.lowerBound / blockSize ..< ($0.upperBound - 1) / blockSize + 1 }
            .sorted { $0.lowerBound < $1.lowerBound }
        var merged: [Range<Int>] = []
        for range in touched {
            if let last = merged.last, range.lowerBound <= last.upperBound {
                merged[merged.count - 1] =
                    last.lowerBound ..< max(last.upperBound, range.upperBound)
            } else {
                merged.append(range)
            }
        }
        var first = 0
        runs = merged.map { blocks in
            defer { first += blocks.count }
            return Run(blocks: blocks, firstDigest: first)
        }
        digests = Data(count: first * SHA256.byteCount)
    }

    public var isEmpty: Bool { runs.isEmpty }
    var blockCount: Int { digests.count / SHA256.byteCount }

    /// Whether every block `range` touches was measured.
    public func covers(_ range: Range<Int>) -> Bool {
        guard !range.isEmpty else { return true }
        guard range.lowerBound >= 0, range.upperBound <= byteCount,
            let run = run(containing: range.lowerBound / blockSize)
        else { return false }
        return (range.upperBound - 1) / blockSize < run.blocks.upperBound
    }

    /// The file bytes block `index` covers.
    public func byteRange(ofBlock index: Int) -> Range<Int> {
        let start = index * blockSize
        return start ..< min(start + blockSize, byteCount)
    }

    /// Whether `bytes` are block `index` as measured.
    public func matches(block index: Int, _ bytes: UnsafeRawBufferPointer) -> Bool {
        guard let slot = run(containing: index)?.digestOffset(ofBlock: index) else { return false }
        let digest = SHA256.hash(data: bytes)
        return digests.withUnsafeBytes { stored in
            digest.withUnsafeBytes { actual in
                memcmp(
                    stored.baseAddress!.advanced(by: slot), actual.baseAddress!, SHA256.byteCount)
                    == 0
            }
        }
    }

    /// Copies `range` of the file mapped at `file` to `destination`, a verified block
    /// at a time: each block is copied into `block`, checked, and only then read from.
    public func copy(
        _ range: Range<Int>, from file: UnsafeRawPointer, to destination: UnsafeMutableRawPointer,
        through block: WeightFileVerifiedBlock, path: String
    ) throws {
        precondition(block.capacity >= blockSize)
        var offset = range.lowerBound
        while offset < range.upperBound {
            let index = offset / blockSize
            let bytes = byteRange(ofBlock: index)
            if block.index != index {
                block.index = nil
                let copy = UnsafeMutableRawBufferPointer(rebasing: block.buffer[..<bytes.count])
                copy.copyMemory(
                    from: UnsafeRawBufferPointer(
                        start: file.advanced(by: bytes.lowerBound), count: bytes.count))
                guard matches(block: index, UnsafeRawBufferPointer(copy)) else {
                    throw WeightFileReadError.blockMismatch(path: path, block: index)
                }
                block.index = index
            }
            let end = min(range.upperBound, bytes.upperBound)
            destination.advanced(by: offset - range.lowerBound).copyMemory(
                from: block.buffer.baseAddress!.advanced(by: offset - bytes.lowerBound),
                byteCount: end - offset)
            offset = end
        }
    }

    /// Hashes every measured block that starts in `chunk` (bytes at file offset
    /// `start`) into its slot of `output`. Calls for different chunks touch
    /// different slots, so they can run at once.
    func measure(
        chunk: UnsafeRawBufferPointer, at start: Int, into output: UnsafeMutableRawBufferPointer
    ) {
        precondition(start % blockSize == 0)
        let end = start + chunk.count
        for run in runs {
            let firstBlock = max(run.blocks.lowerBound, start / blockSize)
            let lastBlock = min(run.blocks.upperBound, (end + blockSize - 1) / blockSize)
            guard firstBlock < lastBlock else { continue }
            for index in firstBlock ..< lastBlock {
                let from = index * blockSize - start
                let to = min(from + blockSize, chunk.count)
                let digest = SHA256.hash(data: UnsafeRawBufferPointer(rebasing: chunk[from ..< to]))
                let slot = run.digestOffset(ofBlock: index)
                digest.withUnsafeBytes {
                    UnsafeMutableRawBufferPointer(
                        rebasing: output[slot ..< slot + SHA256.byteCount]
                    )
                    .copyMemory(from: $0)
                }
            }
        }
    }

    private func run(containing block: Int) -> Run? {
        var low = 0
        var high = runs.count
        while low < high {
            let middle = (low + high) / 2
            if runs[middle].blocks.upperBound <= block {
                low = middle + 1
            } else {
                high = middle
            }
        }
        guard low < runs.count, runs[low].blocks.contains(block) else { return nil }
        return runs[low]
    }
}

/// One verified copy of a block, reused while consecutive reads stay in it.
/// Not shared between threads.
public final class WeightFileVerifiedBlock {
    let buffer: UnsafeMutableRawBufferPointer
    var index: Int?

    public init(capacity: Int = WeightFileBlockDigests.defaultBlockSize) {
        buffer = .allocate(byteCount: capacity, alignment: 16)
    }

    deinit { buffer.deallocate() }

    var capacity: Int { buffer.count }
}

/// A weight file source whose chunk (and block) digests came from the pass that
/// verified the file.
public protocol WeightFileDigestSource: WeightFileSource {
    var chunkDigests: WeightFileChunkDigests { get }

    /// The file the verifying pass read, when the source reads one: a reader that maps
    /// the file by path maps it only when the path still names that file.
    var measuredFile: WeightFileIdentity? { get }
}

extension WeightFileDigestSource {
    public var measuredFile: WeightFileIdentity? { nil }
}

/// The device and inode of an open regular file.
public struct WeightFileIdentity: Sendable, Equatable {
    public let device: UInt64
    public let inode: UInt64

    public init(device: UInt64, inode: UInt64) {
        self.device = device
        self.inode = inode
    }

    /// The identity of the file `status` describes.
    public init(_ status: stat) {
        self.init(
            device: UInt64(truncatingIfNeeded: status.st_dev),
            inode: UInt64(truncatingIfNeeded: status.st_ino))
    }
}
