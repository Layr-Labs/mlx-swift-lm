// Copyright © 2026 Eigen Labs.

import Foundation
import MLXLMCommon

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Page-aligned tensor payload reads for an F_NOCACHE/F_RDAHEAD descriptor.
///
/// Darwin only bypasses the unified buffer cache when the file offset, length
/// and destination are page aligned; an unaligned `read` into `Data` is served
/// through the file cache even with F_NOCACHE set. Payloads are therefore read
/// in aligned windows into one bounded anonymous scratch extent, and only the
/// selected bytes are copied into the returned `Data`. Mirrors DarkBloom's
/// shared checkpoint reader without depending on it.
enum GLM5NextAlignedPayloadReader {
    typealias Read = (Int32, UnsafeMutableRawPointer, Int, off_t) -> Int

    static let alignmentBytes = 16_384
    static let maximumScratchRequestBytes = 8 * 1024 * 1024
    /// Host allowance callers must price on top of the returned `Data`: one
    /// scratch extent plus one alignment page.
    static let scratchAllowanceBytes = maximumScratchRequestBytes + alignmentBytes

    struct Plan: Equatable {
        let selectedStart: Int, selectedEnd: Int, alignedStart: Int, alignedEnd: Int
        let scratchBytes: Int

        init(
            fileSize: Int, offset: Int, count: Int,
            alignment a: Int = GLM5NextAlignedPayloadReader.alignmentBytes
        ) throws {
            guard fileSize >= 0, offset >= 0, offset <= fileSize, count > 0,
                count <= fileSize - offset
            else { throw GLM5NextArtifactError.invalid("payload read range") }
            selectedStart = offset
            selectedEnd = offset + count
            alignedStart = offset - offset % a
            let remainder = selectedEnd % a
            let (end, overflow) = selectedEnd.addingReportingOverflow(
                remainder == 0 ? 0 : a - remainder)
            guard !overflow else { throw GLM5NextArtifactError.invalid("payload read range") }
            alignedEnd = end
            scratchBytes = min(
                GLM5NextAlignedPayloadReader.maximumScratchRequestBytes, alignedEnd - alignedStart)
        }
    }

    /// Reads exactly `count` bytes at `offset` from the caller's open
    /// descriptor. `checkUnchanged` runs before and after every read call; the
    /// scratch is unmapped on every exit path, before the caller builds an array.
    /// With `chunks`, windows cover whole chunks and each chunk must match its
    /// digest before any of its bytes are copied out of the same scratch;
    /// `lanes` cores share a window's checks.
    static func read(
        descriptor: Int32, fileSize: Int, offset: Int, count: Int,
        chunks: WeightFileChunkDigests? = nil, lanes: Int = 1,
        checkUnchanged: () throws -> Void,
        readCall: Read = { systemPread($0, $1, $2, $3) }
    ) throws -> Data {
        let alignment = chunks?.chunkSize ?? alignmentBytes
        guard alignment % alignmentBytes == 0, maximumScratchRequestBytes % alignment == 0,
            chunks.map({ $0.byteCount == fileSize }) ?? true
        else { throw GLM5NextArtifactError.invalid("payload read chunk layout") }
        let plan = try Plan(fileSize: fileSize, offset: offset, count: count, alignment: alignment)
        guard descriptor >= 0, Int(getpagesize()) <= alignmentBytes,
            alignmentBytes % Int(getpagesize()) == 0
        else { throw GLM5NextArtifactError.invalid("payload read descriptor or page size") }
        try checkUnchanged()
        // Anonymous private pages only (fd=-1), never a mapping of the payload file.
        let allocation = mmap(
            nil, plan.scratchBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)
        guard allocation != MAP_FAILED, let scratch = allocation,
            UInt(bitPattern: scratch) % UInt(alignmentBytes) == 0
        else {
            if let allocation, allocation != MAP_FAILED { munmap(allocation, plan.scratchBytes) }
            throw GLM5NextArtifactError.invalid("payload read scratch")
        }
        defer { munmap(scratch, plan.scratchBytes) }
        var data = Data(count: count)
        try data.withUnsafeMutableBytes { destination in
            var current = plan.alignedStart
            var written = 0
            while current < plan.alignedEnd {
                try Task.checkCancellation()
                let requested = min(plan.scratchBytes, plan.alignedEnd - current)
                let expected = min(requested, fileSize - current)
                try checkUnchanged()
                let n = readCall(descriptor, scratch, requested, off_t(current))
                if n < 0 && errno == EINTR { continue }  // same aligned pointer, offset, length
                // Only end-of-file may shorten a window; any other short read fails.
                guard n > 0, n == expected else {
                    throw GLM5NextArtifactError.invalid("truncated read")
                }
                try checkUnchanged()
                if let chunks {
                    try check(
                        UnsafeRawBufferPointer(start: scratch, count: n), at: current,
                        against: chunks, lanes: lanes)
                }
                let lower = max(current, plan.selectedStart)
                let upper = min(current + n, plan.selectedEnd)
                guard lower < upper, lower == plan.selectedStart + written else {
                    throw GLM5NextArtifactError.invalid("payload read frontier")
                }
                destination.baseAddress!.advanced(by: written).copyMemory(
                    from: scratch.advanced(by: lower - current), byteCount: upper - lower)
                written += upper - lower
                current += requested
            }
            guard written == count else { throw GLM5NextArtifactError.invalid("truncated read") }
        }
        return data
    }

    /// Checks every chunk of `window`, which starts at file offset `offset`, a
    /// chunk boundary. Fails with the first chunk that differs, or when any
    /// chunk went unchecked.
    private static func check(
        _ window: UnsafeRawBufferPointer, at offset: Int, against chunks: WeightFileChunkDigests,
        lanes: Int
    ) throws {
        let size = chunks.chunkSize
        let first = offset / size
        let count = (window.count + size - 1) / size
        let lanes = max(1, min(lanes, count))
        let result = ChunkCheckResult()
        nonisolated(unsafe) let window = window
        DispatchQueue.concurrentPerform(iterations: lanes) { lane in
            let share = lane * count / lanes ..< (lane + 1) * count / lanes
            let mismatch = share.first { index in
                let start = index * size
                let end = min(start + size, window.count)
                return !chunks.matches(
                    chunk: first + index, UnsafeRawBufferPointer(rebasing: window[start ..< end]))
            }
            result.record(matched: mismatch == nil ? share.count : 0, mismatch: mismatch)
        }
        if let mismatch = result.mismatch {
            throw GLM5NextArtifactError.invalid("verified chunk \(first + mismatch)")
        }
        guard result.matched == count else {
            throw GLM5NextArtifactError.invalid("unchecked payload chunk")
        }
    }
}

/// What the lanes of one window's check found.
private final class ChunkCheckResult: @unchecked Sendable {
    private let lock = NSLock()
    private(set) var matched = 0
    private(set) var mismatch: Int?
    func record(matched count: Int, mismatch index: Int?) {
        lock.withLock {
            matched += count
            if let index { mismatch = min(index, mismatch ?? index) }
        }
    }
}

private func systemPread(
    _ fd: Int32, _ bytes: UnsafeMutableRawPointer, _ count: Int, _ offset: off_t
) -> Int {
    #if canImport(Darwin)
    Darwin.pread(fd, bytes, count, offset)
    #else
    Glibc.pread(fd, bytes, count, offset)
    #endif
}
