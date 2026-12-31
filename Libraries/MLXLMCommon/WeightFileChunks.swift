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

/// SHA-256 digests of a file's fixed-size chunks, measured in the same pass as the
/// whole file's SHA-256.
///
/// When the whole-file digest is one a caller accepts, the chunk digests describe the
/// accepted bytes, so a later read can be checked a chunk at a time without reading
/// the whole file again.
public struct WeightFileChunkDigests: Sendable, Equatable {
    public static let defaultChunkSize = 1 << 20

    public let byteCount: Int
    public let chunkSize: Int
    /// 32 bytes per chunk, in file order.
    private let digests: Data
    /// Digests of the small blocks under the byte ranges a caller asked for; empty
    /// when none were.
    public let blocks: WeightFileBlockDigests

    public var chunkCount: Int { digests.count / SHA256.byteCount }

    /// Whether `bytes` are chunk `index` as measured.
    public func matches(chunk index: Int, _ bytes: UnsafeRawBufferPointer) -> Bool {
        guard index >= 0, index < chunkCount else { return false }
        var hasher = SHA256()
        hasher.update(bufferPointer: bytes)
        let digest = hasher.finalize()
        return digests.withUnsafeBytes { stored in
            digest.withUnsafeBytes { actual in
                memcmp(
                    stored.baseAddress!.advanced(by: index * SHA256.byteCount), actual.baseAddress!,
                    SHA256.byteCount) == 0
            }
        }
    }

    /// Builds the chunk digests and the whole-file digest from the file's bytes in order.
    public struct Builder {
        public var chunkSize: Int { chunks.size }
        private var whole = SHA256()
        private var chunks: ChunkHasher
        private var byteCount = 0

        /// `expectedByteCount` sizes the digest storage up front; it does not limit the file.
        public init(
            chunkSize: Int = WeightFileChunkDigests.defaultChunkSize, expectedByteCount: Int = 0
        ) {
            precondition(chunkSize > 0 && expectedByteCount >= 0)
            chunks = ChunkHasher(size: chunkSize)
            chunks.digests.reserveCapacity(
                (expectedByteCount / chunkSize + 1) * SHA256.byteCount)
        }

        public mutating func update(_ bytes: UnsafeRawBufferPointer) {
            whole.update(bufferPointer: bytes)
            chunks.update(bytes)
            byteCount += bytes.count
        }

        /// `update` with the file digest and the chunk digests on two cores.
        public mutating func updateConcurrently(_ bytes: UnsafeRawBufferPointer) {
            withUnsafeMutablePointer(to: &whole) { whole in
                withUnsafeMutablePointer(to: &chunks) { chunks in
                    nonisolated(unsafe) let (whole, chunks, bytes) = (whole, chunks, bytes)
                    DispatchQueue.concurrentPerform(iterations: 2) { task in
                        if task == 0 {
                            whole.pointee.update(bufferPointer: bytes)
                        } else {
                            chunks.pointee.update(bytes)
                        }
                    }
                }
            }
            byteCount += bytes.count
        }

        public mutating func finalize() -> (chunks: WeightFileChunkDigests, sha256: SHA256.Digest) {
            chunks.finish()
            let chunks = WeightFileChunkDigests(
                byteCount: byteCount, chunkSize: chunkSize, digests: chunks.digests,
                blocks: WeightFileBlockDigests(
                    byteCount: byteCount, blockSize: WeightFileBlockDigests.defaultBlockSize,
                    ranges: []))
            return (chunks, whole.finalize())
        }
    }

    /// The digests of consecutive chunks of a byte stream.
    private struct ChunkHasher {
        let size: Int
        var digests = Data()
        private var chunk = SHA256()
        private var fill = 0

        init(size: Int) { self.size = size }

        mutating func update(_ bytes: UnsafeRawBufferPointer) {
            var rest = bytes
            while !rest.isEmpty {
                let take = min(size - fill, rest.count)
                chunk.update(bufferPointer: UnsafeRawBufferPointer(rebasing: rest[..<take]))
                fill += take
                rest = UnsafeRawBufferPointer(rebasing: rest[take...])
                if fill == size { close() }
            }
        }

        /// Closes a short last chunk.
        mutating func finish() { if fill > 0 { close() } }

        private mutating func close() {
            digests.append(contentsOf: chunk.finalize())
            chunk = SHA256()
            fill = 0
        }
    }

    /// Reads the file at `url` once, around the file cache, and returns its chunk
    /// digests and SHA-256.
    public static func measure(
        fileAt url: URL, chunkSize: Int = defaultChunkSize,
        isCancelled: () -> Bool = { false }
    ) throws -> (chunks: WeightFileChunkDigests, sha256: SHA256.Digest) {
        let file = try WeightFileDescriptor(url: url)
        return try measure(
            byteCount: file.byteCount, chunkSize: chunkSize, isCancelled: isCancelled,
            read: file.readFully)
    }

    /// Reads all of `source` once and returns its chunk digests and SHA-256.
    public static func measure(
        source: any WeightFileSource, chunkSize: Int = defaultChunkSize,
        readsAhead: Bool = false, isCancelled: () -> Bool = { false }
    ) throws -> (chunks: WeightFileChunkDigests, sha256: SHA256.Digest) {
        try measure(
            byteCount: source.byteCount, chunkSize: chunkSize, readsAhead: readsAhead,
            isCancelled: isCancelled, read: source.read)
    }

    /// Reads windows of whole chunks; the file digest, each window's chunk digests
    /// and the block digests under `blockRanges` are computed in parallel. With `readsAhead`
    /// the next window is read beside them.
    fileprivate static func measure(
        byteCount: Int, chunkSize: Int, blockRanges: [Range<Int>] = [],
        readsAhead: Bool = false, isCancelled: () -> Bool,
        read: (UnsafeMutableRawBufferPointer, Int) throws -> Void
    ) throws -> (chunks: WeightFileChunkDigests, sha256: SHA256.Digest) {
        precondition(chunkSize > 0)
        let blocks = WeightFileBlockDigests(
            byteCount: byteCount, blockSize: WeightFileBlockDigests.defaultBlockSize,
            ranges: blockRanges)
        precondition(blocks.isEmpty || chunkSize % blocks.blockSize == 0)
        let blockDigests = UnsafeMutableRawBufferPointer.allocate(
            byteCount: blocks.digests.count, alignment: 16)
        defer { blockDigests.deallocate() }
        let blockOutput = UncheckedBuffer(blockDigests)
        let windowSize = max(1, (8 << 20) / chunkSize) * chunkSize
        let windows = (0 ..< (readsAhead ? 2 : 1)).map { _ in
            UnsafeMutableRawBufferPointer.allocate(byteCount: windowSize, alignment: 16384)
        }
        defer { for window in windows { window.deallocate() } }
        func buffer(ofWindow window: Int, at offset: Int) -> UncheckedBuffer {
            UncheckedBuffer(
                UnsafeMutableRawBufferPointer(
                    rebasing: windows[window % windows.count][
                        ..<min(windowSize, byteCount - offset)]))
        }
        let chunkCount = (byteCount + chunkSize - 1) / chunkSize
        let digests = UnsafeMutableRawBufferPointer.allocate(
            byteCount: chunkCount * SHA256.byteCount, alignment: 16)
        defer { digests.deallocate() }
        let output = UncheckedBuffer(digests)
        let whole = WholeFileHasher()
        let nextRead = FirstFailure()
        for (window, offset) in stride(from: 0, to: byteCount, by: windowSize).enumerated() {
            if isCancelled() { throw CancellationError() }
            let region = buffer(ofWindow: window, at: offset)
            if window == 0 || !readsAhead { try read(region.buffer, offset) }
            let count = region.buffer.count
            let nextOffset = offset + count
            let next =
                readsAhead && nextOffset < byteCount
                ? buffer(ofWindow: window + 1, at: nextOffset) : nil
            let firstChunk = offset / chunkSize
            let chunks = (count + chunkSize - 1) / chunkSize
            // The closure does not outlive the call; one task reads, and only `next`.
            nonisolated(unsafe) let read = read
            DispatchQueue.concurrentPerform(iterations: chunks + (next == nil ? 1 : 2)) { task in
                if task == 0, let next {
                    do { try read(next.buffer, nextOffset) } catch { nextRead.record(error) }
                    return
                }
                let task = next == nil ? task : task - 1
                guard task < chunks else {
                    whole.hasher.update(bufferPointer: UnsafeRawBufferPointer(region.buffer))
                    return
                }
                let start = task * chunkSize
                let bytes = UnsafeRawBufferPointer(
                    rebasing: region.buffer[start ..< min(start + chunkSize, count)])
                var hasher = SHA256()
                hasher.update(bufferPointer: bytes)
                hasher.finalize().withUnsafeBytes { digestBytes in
                    let slot = (firstChunk + task) * SHA256.byteCount
                    UnsafeMutableRawBufferPointer(
                        rebasing: output.buffer[slot ..< slot + SHA256.byteCount]
                    ).copyMemory(from: digestBytes)
                }
                if !blocks.isEmpty {
                    blocks.measure(chunk: bytes, at: offset + start, into: blockOutput.buffer)
                }
            }
            try nextRead.check()
        }
        var measuredBlocks = blocks
        measuredBlocks.digests = Data(UnsafeRawBufferPointer(blockDigests))
        let chunkDigests = WeightFileChunkDigests(
            byteCount: byteCount, chunkSize: chunkSize,
            digests: Data(UnsafeRawBufferPointer(digests)), blocks: measuredBlocks)
        return (chunkDigests, whole.hasher.finalize())
    }

    /// Digests that `HeldWeightReader` measured: 32 bytes per chunk, in file order.
    static func measured(
        byteCount: Int, chunkSize: Int, digests: Data, blocks: WeightFileBlockDigests
    ) -> WeightFileChunkDigests {
        WeightFileChunkDigests(
            byteCount: byteCount, chunkSize: chunkSize, digests: digests, blocks: blocks)
    }
}

extension WeightFileChunkDigests {
    /// Chunk digests measured elsewhere, 32 bytes each in file order, without block digests.
    init(byteCount: Int, chunkSize: Int, digests: Data) {
        precondition(
            digests.count == (byteCount + chunkSize - 1) / chunkSize * SHA256.byteCount)
        self.init(
            byteCount: byteCount, chunkSize: chunkSize, digests: digests,
            blocks: WeightFileBlockDigests(
                byteCount: byteCount, blockSize: WeightFileBlockDigests.defaultBlockSize,
                ranges: []))
    }
}

/// The whole-file hasher; one task of each window updates it.
private final class WholeFileHasher: @unchecked Sendable {
    var hasher = SHA256()
}

private final class FirstFailure: @unchecked Sendable {
    private let lock = NSLock()
    private var error: (any Error)?
    func record(_ failure: any Error) { lock.withLock { if error == nil { error = failure } } }
    func check() throws { if let error = lock.withLock({ error }) { throw error } }
}

private struct UncheckedBuffer: @unchecked Sendable {
    let buffer: UnsafeMutableRawBufferPointer
    init(_ buffer: UnsafeMutableRawBufferPointer) { self.buffer = buffer }
}

public enum WeightFileReadError: Error, Equatable, CustomStringConvertible {
    case unreadable(path: String, errno: Int32)
    case sizeChanged(path: String, expected: Int, actual: Int)
    case outOfRange(path: String, offset: Int, count: Int)
    case chunkMismatch(path: String, chunk: Int)
    case blockMismatch(path: String, block: Int)

    public var description: String {
        switch self {
        case .unreadable(let path, let code):
            "\(path) could not be read: \(String(cString: strerror(code)))"
        case .sizeChanged(let path, let expected, let actual):
            "\(path) is \(actual) bytes, not the \(expected) bytes that were verified"
        case .outOfRange(let path, let offset, let count):
            "read of \(count) bytes at \(offset) is outside \(path)"
        case .chunkMismatch(let path, let chunk):
            "chunk \(chunk) of \(path) no longer matches its verified digest"
        case .blockMismatch(let path, let block):
            "block \(block) of \(path) no longer matches its verified digest"
        }
    }
}

/// An open regular file read with `pread`, around the file cache unless `cached`.
final class WeightFileDescriptor: @unchecked Sendable {
    let path: String
    let byteCount: Int
    let identity: WeightFileIdentity
    let descriptor: Int32

    convenience init(url: URL, cached: Bool = false) throws {
        let path = url.path(percentEncoded: false)
        let descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)
        guard descriptor >= 0 else {
            throw WeightFileReadError.unreadable(path: path, errno: errno)
        }
        try self.init(owning: descriptor, path: path, cached: cached)
    }

    /// Reads the open file `descriptor` refers to through a duplicate of it.
    convenience init(duplicating descriptor: Int32, path: String) throws {
        let copy = fcntl(descriptor, F_DUPFD_CLOEXEC, 0)
        guard copy >= 0 else { throw WeightFileReadError.unreadable(path: path, errno: errno) }
        try self.init(owning: copy, path: path, cached: false)
    }

    private init(owning descriptor: Int32, path: String, cached: Bool) throws {
        self.path = path
        self.descriptor = descriptor
        var status = stat()
        let failure = fstat(descriptor, &status) == 0 ? nil : errno
        guard failure == nil, status.st_mode & S_IFMT == S_IFREG else {
            close(descriptor)
            throw WeightFileReadError.unreadable(path: path, errno: failure ?? EINVAL)
        }
        byteCount = Int(status.st_size)
        identity = WeightFileIdentity(status)
        #if canImport(Darwin)
        if !cached { _ = fcntl(descriptor, F_NOCACHE, 1) }
        #endif
    }

    deinit { close(descriptor) }

    func readFully(into buffer: UnsafeMutableRawBufferPointer, at offset: Int) throws {
        var done = 0
        while done < buffer.count {
            let count = pread(
                descriptor, buffer.baseAddress!.advanced(by: done), buffer.count - done,
                off_t(offset + done))
            if count < 0 && errno == EINTR { continue }
            guard count > 0 else {
                throw WeightFileReadError.unreadable(path: path, errno: count < 0 ? errno : EIO)
            }
            done += count
        }
    }
}

/// A weight file whose reads are checked against chunk digests measured earlier.
///
/// Every byte handed to a reader comes from a chunk that was read into process memory
/// and matched its digest first, so a change to the file after it was measured fails
/// the read instead of reaching the model.
public final class ChunkVerifiedWeightFile: WeightFileDigestSource, @unchecked Sendable {
    /// Whole chunks a single request reads and checks per worker.
    static let batchChunks = 32
    /// Verified chunks kept for requests that start or end inside a chunk.
    static let cachedEdgeChunks = 8

    public let chunks: WeightFileChunkDigests
    private let path: String
    /// Where a released reader reopens its file; nil for one bound to a duplicated descriptor.
    private let reopenURL: URL?
    private let lock = NSLock()
    private var openFile: WeightFileDescriptor?
    private var edgeChunks: [(index: Int, bytes: Data)] = []

    public convenience init(url: URL, chunks: WeightFileChunkDigests) throws {
        try self.init(file: WeightFileDescriptor(url: url), chunks: chunks, reopenURL: url)
    }

    /// Reads the open file `descriptor` refers to, never reopening `path`.
    public convenience init(
        duplicating descriptor: Int32, path: String, chunks: WeightFileChunkDigests
    ) throws {
        let file = try WeightFileDescriptor(duplicating: descriptor, path: path)
        try self.init(file: file, chunks: chunks, reopenURL: nil)
    }

    /// Measures the file at `url` and reads it through the descriptor it was measured with.
    /// `blockRanges` are byte ranges whose 4 KiB blocks also get digests, for
    /// small reads that are checked without reading a whole chunk. With `cached` the file
    /// stays in the file cache, so reads that soon follow come from memory; they are checked
    /// all the same. The caller makes sure there is memory for it, and drops it afterwards.
    /// `readsAhead` reads each window of the file while the one before it is hashed, with a
    /// second buffer of 8 MiB.
    public static func measuring(
        url: URL, chunkSize: Int = WeightFileChunkDigests.defaultChunkSize,
        blockRanges: [Range<Int>] = [], cached: Bool = false, readsAhead: Bool = false,
        isCancelled: () -> Bool = { false }
    ) throws -> (file: ChunkVerifiedWeightFile, sha256: SHA256.Digest) {
        try measuring(
            WeightFileDescriptor(url: url, cached: cached), reopenURL: url, chunkSize, blockRanges,
            readsAhead, isCancelled)
    }

    /// Measures the open file `descriptor` refers to and reads it through a duplicate,
    /// never reopening `path`.
    public static func measuring(
        duplicating descriptor: Int32, path: String,
        chunkSize: Int = WeightFileChunkDigests.defaultChunkSize,
        isCancelled: () -> Bool = { false }
    ) throws -> (file: ChunkVerifiedWeightFile, sha256: SHA256.Digest) {
        let file = try WeightFileDescriptor(duplicating: descriptor, path: path)
        return try measuring(file, reopenURL: nil, chunkSize, [], false, isCancelled)
    }

    private static func measuring(
        _ file: WeightFileDescriptor, reopenURL: URL?, _ chunkSize: Int,
        _ blockRanges: [Range<Int>], _ readsAhead: Bool, _ isCancelled: () -> Bool
    ) throws -> (file: ChunkVerifiedWeightFile, sha256: SHA256.Digest) {
        let measured = try WeightFileChunkDigests.measure(
            byteCount: file.byteCount, chunkSize: chunkSize, blockRanges: blockRanges,
            readsAhead: readsAhead, isCancelled: isCancelled, read: file.readFully)
        let verified = try ChunkVerifiedWeightFile(
            file: file, chunks: measured.chunks, reopenURL: reopenURL)
        return (verified, measured.sha256)
    }

    init(file: WeightFileDescriptor, chunks: WeightFileChunkDigests, reopenURL: URL?)
        throws
    {
        guard file.byteCount == chunks.byteCount else {
            throw WeightFileReadError.sizeChanged(
                path: file.path, expected: chunks.byteCount, actual: file.byteCount)
        }
        self.path = file.path
        self.reopenURL = reopenURL
        self.openFile = file
        self.chunks = chunks
        self.measured = file.identity
    }

    /// The file this reader was opened on.
    private let measured: WeightFileIdentity

    public var byteCount: Int { chunks.byteCount }
    public var chunkDigests: WeightFileChunkDigests { chunks }
    public var measuredFile: WeightFileIdentity? { measured }

    /// Frees the verified chunk copies and, for a reader opened by path, its descriptor.
    /// The next read reopens the file and checks every chunk it uses again.
    public func releaseUntilNextRead() {
        lock.withLock {
            edgeChunks.removeAll()
            if reopenURL != nil { openFile = nil }
        }
    }

    /// The open file, reopened after a release; a file of another size is refused.
    private func descriptor() throws -> WeightFileDescriptor {
        try lock.withLock {
            if let openFile { return openFile }
            let file = try WeightFileDescriptor(url: reopenURL!)
            guard file.byteCount == chunks.byteCount else {
                throw WeightFileReadError.sizeChanged(
                    path: path, expected: chunks.byteCount, actual: file.byteCount)
            }
            openFile = file
            return file
        }
    }

    public func read(into buffer: UnsafeMutableRawBufferPointer, at offset: Int) throws {
        guard !buffer.isEmpty else { return }
        guard offset >= 0, offset <= byteCount, buffer.count <= byteCount - offset else {
            throw WeightFileReadError.outOfRange(
                path: path, offset: offset, count: buffer.count)
        }
        let size = chunks.chunkSize
        let end = offset + buffer.count
        let first = offset / size
        let last = (end - 1) / size
        // Chunks wholly inside the request are read straight into the caller's buffer.
        let innerFirst = offset % size == 0 ? first : first + 1
        let innerLast = end % size == 0 || end == byteCount ? last : last - 1
        if innerFirst <= innerLast {
            try readInner(
                innerFirst ... innerLast, of: descriptor(), into: buffer, requestOffset: offset)
        }
        for edge in Set([first, last]) where edge < innerFirst || edge > innerLast {
            let verified = try edgeChunk(edge)
            let chunkStart = edge * size
            let from = max(chunkStart, offset)
            let to = min(chunkStart + verified.count, end)
            verified.withUnsafeBytes { source in
                buffer.baseAddress!.advanced(by: from - offset).copyMemory(
                    from: source.baseAddress!.advanced(by: from - chunkStart), byteCount: to - from)
            }
        }
    }

    private func range(ofChunk index: Int) -> Range<Int> {
        let start = index * chunks.chunkSize
        return start ..< min(start + chunks.chunkSize, byteCount)
    }

    private func readInner(
        _ inner: ClosedRange<Int>, of file: WeightFileDescriptor,
        into buffer: UnsafeMutableRawBufferPointer, requestOffset: Int
    ) throws {
        let batches = (inner.count + Self.batchChunks - 1) / Self.batchChunks
        let failure = FirstFailure()
        let base = UncheckedBuffer(buffer)
        DispatchQueue.concurrentPerform(iterations: batches) { batch in
            let firstChunk = inner.lowerBound + batch * Self.batchChunks
            let lastChunk = min(firstChunk + Self.batchChunks - 1, inner.upperBound)
            let start = range(ofChunk: firstChunk).lowerBound
            let stop = range(ofChunk: lastChunk).upperBound
            let region = UnsafeMutableRawBufferPointer(
                rebasing: base.buffer[(start - requestOffset) ..< (stop - requestOffset)])
            do {
                try file.readFully(into: region, at: start)
                for index in firstChunk ... lastChunk {
                    let chunk = range(ofChunk: index)
                    let bytes = UnsafeRawBufferPointer(
                        rebasing: base.buffer[
                            (chunk.lowerBound - requestOffset)
                                ..< (chunk.upperBound - requestOffset)])
                    guard chunks.matches(chunk: index, bytes) else {
                        throw WeightFileReadError.chunkMismatch(path: path, chunk: index)
                    }
                }
            } catch {
                region.initializeMemory(as: UInt8.self, repeating: 0)
                failure.record(error)
            }
        }
        try failure.check()
    }

    private func edgeChunk(_ index: Int) throws -> Data {
        if let cached = lock.withLock({ edgeChunks.first { $0.index == index }?.bytes }) {
            return cached
        }
        let chunk = range(ofChunk: index)
        let file = try descriptor()
        var bytes = Data(count: chunk.count)
        try bytes.withUnsafeMutableBytes { region in
            try file.readFully(into: region, at: chunk.lowerBound)
            guard chunks.matches(chunk: index, UnsafeRawBufferPointer(region)) else {
                throw WeightFileReadError.chunkMismatch(path: path, chunk: index)
            }
        }
        lock.withLock {
            edgeChunks.removeAll { $0.index == index }
            edgeChunks.append((index, bytes))
            if edgeChunks.count > Self.cachedEdgeChunks { edgeChunks.removeFirst() }
        }
        return bytes
    }
}

/// The bytes of a small weight-adjacent file (an index, a configuration), read through
/// the installed `WeightFileSources` opener when it gives a source for `url`.
public func weightFileContents(of url: URL) throws -> Data {
    guard let source = try WeightFileSources.source(for: url) else {
        return url.isFileURL ? try regularFileContents(of: url) : try Data(contentsOf: url)
    }
    var bytes = Data(count: source.byteCount)
    try bytes.withUnsafeMutableBytes { try source.read(into: $0, at: 0) }
    return bytes
}

/// The bytes of the regular file at `url`, refused above `maximumBytes`. Never waits on a
/// FIFO or device in the file's place. A missing or protected file throws the error
/// `Data(contentsOf:)` throws.
package func regularFileContents(of url: URL, maximumBytes: Int = .max) throws -> Data {
    let file: WeightFileDescriptor
    do {
        file = try WeightFileDescriptor(url: url)
    } catch WeightFileReadError.unreadable(let path, let code) {
        throw foundationReadError(for: url, errno: code)
            ?? WeightFileReadError.unreadable(path: path, errno: code)
    }
    guard file.byteCount <= maximumBytes else {
        throw CocoaError(.fileReadTooLarge, userInfo: [NSFilePathErrorKey: file.path])
    }
    var bytes = Data(count: file.byteCount)
    try bytes.withUnsafeMutableBytes { try file.readFully(into: $0, at: 0) }
    return bytes
}

/// The error `Data(contentsOf:)` throws when a missing or protected file fails to open with
/// `code`; nil for any other failure. macOS privacy denials are `EPERM`.
func foundationReadError(for url: URL, errno code: Int32) -> CocoaError? {
    let reason: CocoaError.Code
    switch code {
    case ENOENT: reason = .fileReadNoSuchFile
    case EACCES, EPERM: reason = .fileReadNoPermission
    default: return nil
    }
    return CocoaError(
        reason, userInfo: [NSFilePathErrorKey: url.path(percentEncoded: false), NSURLErrorKey: url])
}
