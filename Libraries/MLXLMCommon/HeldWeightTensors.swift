// Copyright © 2026 Eigen Labs.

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

/// The tensors of a safetensors file, kept in the memory they were read into while the file was
/// measured, so that a load takes them from there instead of reading the file a second time.
///
/// `ChunkVerifiedWeightFile.measuringAndHolding` reads each tensor into pages of its own and
/// computes the file's digests over those pages, in file order. What was measured is then what a
/// load uses: nothing writes to the pages between the last digest and the hand-over (they are
/// read-only in that time), and the file is not read again for them.
///
/// Until `open(for:)` is called with the digest of exactly this read, the pages are ordinary
/// process memory: no array and no Metal buffer refers to them and there is no way to get one.
///
/// Only tensors the load will take are held: the caller says which, before the read. Any other
/// passes through a small buffer that is used again, so it is measured and takes no memory.
///
/// The header decides where bytes are written, and until the file is accepted it is untrusted:
/// `HeldWeightLayout` checks it in full before any memory is reserved, and the tensors are held
/// only if the header that was measured is the one that was checked. Wherever anything is in
/// doubt, nothing is held and the load reads the file as it does without this type, with the same
/// checks and the same errors.
public final class HeldWeightTensors: @unchecked Sendable {
    private enum State { case sealed, open, closed }

    public let path: String
    /// The digest the file must be accepted by.
    private let sha256: Data
    private let layout: HeldWeightLayout
    private let file: WeightFileDescriptor
    /// The file as it was when its reading began.
    private let status: HeldWeightFileStatus
    private let lock = NSLock()
    private var state = State.sealed
    private var pages: [String: HeldWeightPages]

    init(
        file: WeightFileDescriptor, status: HeldWeightFileStatus, layout: HeldWeightLayout,
        pages: [HeldWeightPages?], sha256: Data
    ) {
        self.path = file.path
        self.file = file
        self.status = status
        self.layout = layout
        self.sha256 = sha256
        self.pages = Dictionary(
            uniqueKeysWithValues: zip(layout.tensors, pages).compactMap { tensor, pages in
                pages.map { (tensor.name, $0) }
            })
    }

    /// The bytes of every tensor still held.
    public var byteCount: Int {
        lock.withLock { pages.values.reduce(0) { $0 + $1.byteCount } }
    }

    /// Whether a load may take the tensors.
    public var isOpen: Bool { lock.withLock { state == .open } }

    /// Lets a load take the tensors, once the caller has accepted the file by `sha256`. False,
    /// and still sealed, for the digest of any other read.
    @discardableResult
    public func open(for sha256: some Sequence<UInt8>) -> Bool {
        let sha256 = Data(sha256)
        return lock.withLock {
            guard state != .closed, sha256 == self.sha256 else { return false }
            state = .open
            return true
        }
    }

    /// Frees every tensor no load took. Nothing is handed over afterwards.
    public func close() {
        let rest = lock.withLock {
            defer { pages = [:] }
            state = .closed
            return pages
        }
        for page in rest.values { page.free() }
    }

    deinit { close() }

    /// Tests only: where the tensor `name` still lies.
    func pointer(of name: String) -> UnsafeMutableRawPointer? {
        lock.withLock { pages[name]?.pointer }
    }

    // MARK: Handing over

    /// The names a load that reads the tensors `isRead` passes takes from here; nil when it has to
    /// read the file itself: not accepted, a tensor not held or already taken, or a file changed
    /// since it was measured, whose chunks the ordinary read then checks and refuses as before.
    fileprivate func namesToTake(_ isRead: (String) -> Bool) -> [String]? {
        let names = layout.tensors.map(\.name).filter(isRead)
        guard HeldWeightFileStatus(file) == status else { return nil }
        return lock.withLock {
            state == .open && names.allSatisfy { pages[$0] != nil } ? names : nil
        }
    }

    /// Why `namesToTake` answers nil, for the log.
    private func refusal(_ isRead: (String) -> Bool) -> String {
        let names = layout.tensors.map(\.name).filter(isRead)
        let missing = lock.withLock { state == .open ? names.filter { pages[$0] == nil } : nil }
        let file = URL(fileURLWithPath: path).lastPathComponent
        guard let missing else { return "\(file) was not accepted" }
        guard let first = missing.first else { return "\(file) changed since it was measured" }
        return "\(file): \(missing.count) of \(names.count) tensors were not kept, first \(first)"
    }

    /// Arrays over the pages of `names`, which belong to the arrays from here on; nil, with every
    /// page freed, when MLX would copy one.
    fileprivate func take(_ names: [String]) -> [String: MLXArray]? {
        let taken = lock.withLock { () -> [(String, HeldWeightPages)]? in
            guard state == .open else { return nil }
            let taken = names.compactMap { name in pages[name].map { (name, $0) } }
            guard taken.count == names.count else { return nil }
            for name in names { pages[name] = nil }
            return taken
        }
        guard let taken else { return nil }
        var arrays: [String: MLXArray] = [:]
        for (index, (name, pages)) in taken.enumerated() {
            guard let array = pages.array(of: layout.tensor(named: name)) else {
                for (_, rest) in taken[index...] { rest.free() }
                return nil
            }
            arrays[name] = array
        }
        return arrays
    }

    /// The checkpoint `files` hold, taken from memory. Nil when any of them has to be read: the
    /// load then reads them all. Either way nothing stays held behind it.
    static func checkpoint(files: [CheckpointFile], isRead: (String) -> Bool) -> ModelCheckpoint? {
        let held = files.compactMap { ($0.source as? any HeldWeightSource)?.heldTensors }
        guard !held.isEmpty else { return nil }
        // `taken` names a closer reason, and `add` clears it.
        handedOver.refuse(
            held.count == files.count
                ? "MLX reported an error" : "\(held.count) of \(files.count) files were kept")
        // A Metal or MLX error is a reason to read the files, not to end the load.
        let checkpoint =
            held.count == files.count
            ? try? withLoaderThreadError { taken(from: held, isRead: isRead) } : nil
        for file in held { file.close() }
        return checkpoint
    }

    private static func taken(from files: [HeldWeightTensors], isRead: (String) -> Bool)
        -> ModelCheckpoint?
    {
        guard HeldWeightPages.areTakenOver else {
            handedOver.refuse("MLX copies kept memory here")
            return nil
        }
        var names: [[String]] = []
        for file in files {
            guard let taken = file.namesToTake(isRead) else {
                handedOver.refuse(file.refusal(isRead))
                return nil
            }
            names.append(taken)
        }

        var weights: [String: MLXArray] = [:]
        var weightMetadata: [String: [String: String]] = [:]
        for (file, names) in zip(files, names) {
            guard let arrays = file.take(names) else {
                handedOver.refuse("MLX copied a kept tensor")
                return nil
            }
            // As an ordinary load merges them: the later file wins.
            weights.merge(arrays) { _, new in new }
            for name in names { weightMetadata[name] = file.layout.metadata }
        }
        eval(Array(weights.values))
        handedOver.add(tensors: weights.count)
        return ModelCheckpoint(
            weights: weights,
            metadata: files.map(\.layout.metadata).first { !$0.isEmpty } ?? [:],
            weightMetadata: weightMetadata)
    }

    /// Loads that took their weights from memory, and their tensors, since the process started.
    public static var handOvers: (loads: Int, tensors: Int) { handedOver.counts }
    /// Why the last load that found kept weights read its files instead; nil when it took them or
    /// no load found any. For the log: a file's name and a tensor's, nothing of their contents.
    public static var refusal: String? { handedOver.lastRefusal }
    private static let handedOver = HandOverCount()
    private final class HandOverCount: @unchecked Sendable {
        private let lock = NSLock()
        private var loads = 0
        private var tensors = 0
        private var refusal: String?
        var counts: (Int, Int) { lock.withLock { (loads, tensors) } }
        var lastRefusal: String? { lock.withLock { refusal } }
        func refuse(_ reason: String) { lock.withLock { refusal = reason } }
        func add(tensors count: Int) {
            lock.withLock {
                loads += 1
                tensors += count
                refusal = nil
            }
        }
    }
}

/// A weight file source that may hold its file's tensors in memory.
public protocol HeldWeightSource: WeightFileSource {
    var heldTensors: HeldWeightTensors? { get }
}

// MARK: - The file

/// What a change to an open file changes: its size, the times of its last change and of its
/// entry's, and the number of its names. Reading a file changes none of them.
struct HeldWeightFileStatus: Equatable {
    private let values: [Int64]

    init?(_ file: WeightFileDescriptor) {
        var status = stat()
        guard fstat(file.descriptor, &status) == 0 else { return nil }
        #if canImport(Darwin)
        let times = [status.st_mtimespec, status.st_ctimespec]
        #else
        let times = [status.st_mtim, status.st_ctim]
        #endif
        values =
            [Int64(status.st_size), Int64(status.st_nlink)]
            + times.flatMap { [Int64($0.tv_sec), Int64($0.tv_nsec)] }
    }
}

/// Where each byte of a safetensors file goes: its header beside the tensors, every tensor that is
/// held to the start of pages of its own, and the others to a buffer that is used again.
struct HeldWeightLayout {
    typealias Tensor = MappedSafetensorsIndex.Tensor

    /// Larger than any checkpoint's header; refused before memory is reserved for it.
    static let maximumHeaderLength = 32 << 20

    /// The header as read before the file was measured, with its eight bytes of length.
    let header: Data
    let metadata: [String: String]
    /// In file order. They cover the file behind its header without a gap and share no byte.
    let tensors: [Tensor]
    /// Whether each of `tensors` is held.
    let isHeld: [Bool]
    private let indexByName: [String: Int]

    var dataStart: Int { header.count }
    func tensor(named name: String) -> Tensor { tensors[indexByName[name]!] }

    /// Nil when the file can't be held: a header that is not one, is not complete, names a tensor
    /// twice, or describes tensors that overlap, leave a gap, are empty, or that MLX or this
    /// process can't hold as one array. An ordinary load then says what is wrong with it.
    init?(file: WeightFileDescriptor, holds: (String) -> Bool = { _ in true }) throws {
        guard file.byteCount > 8 else { return nil }
        var length = UInt64(0)
        try withUnsafeMutableBytes(of: &length) { try file.readFully(into: $0, at: 0) }
        length = UInt64(littleEndian: length)
        guard length > 0, length <= UInt64(Self.maximumHeaderLength),
            length <= UInt64(file.byteCount - 8)
        else { return nil }
        var header = Data(count: 8 + Int(length))
        try header.withUnsafeMutableBytes { try file.readFully(into: $0, at: 0) }
        self.init(header: header, byteCount: file.byteCount, holds: holds)
    }

    /// `header` with its eight bytes of length, of a file of `byteCount` bytes.
    init?(header: Data, byteCount: Int, holds: (String) -> Bool = { _ in true }) {
        let json = Data(header.dropFirst(8))
        guard
            let index = try? MappedSafetensorsIndex.parse(headerJSON: json, fileSize: byteCount),
            // JSON objects may repeat a name; one of the two would be lost without a word.
            Self.nameCount(json) == index.tensors.count + (index.metadata.isEmpty ? 0 : 1)
        else { return nil }
        let tensors = index.tensors.sorted {
            ($0.dataOffset, $0.byteCount) < ($1.dataOffset, $1.byteCount)
        }
        var end = 0
        for tensor in tensors {
            guard tensor.dataOffset == end, tensor.byteCount > 0,
                let length = Self.pageLength(tensor.byteCount),
                length / tensor.dtype.byteSize <= Int(Int32.max),
                tensor.shape.allSatisfy({ $0 <= Int(Int32.max) })
            else { return nil }
            end += tensor.byteCount
        }
        guard end == byteCount - header.count else { return nil }
        self.header = header
        self.metadata = index.metadata
        self.tensors = tensors
        isHeld = tensors.map { holds($0.name) }
        indexByName = Dictionary(
            uniqueKeysWithValues: tensors.enumerated().map { ($1.name, $0) })
    }

    static let pageSize = MappedSafetensorsIndex.defaultPageSize

    /// `byteCount` rounded up to whole pages; nil when that overflows.
    static func pageLength(_ byteCount: Int) -> Int? {
        let (sum, overflow) = byteCount.addingReportingOverflow(pageSize - 1)
        return overflow ? nil : sum / pageSize * pageSize
    }

    /// The names of a JSON object's own members, repeated ones counted each time; -1 for anything
    /// else. `json` was parsed before, so it is well formed.
    static func nameCount(_ json: Data) -> Int {
        var depth = 0
        var names = 0
        var inString = false
        var escaped = false
        var expectsName = false
        for byte in json {
            if inString {
                if escaped {
                    escaped = false
                } else if byte == UInt8(ascii: "\\") {
                    escaped = true
                } else if byte == UInt8(ascii: "\"") {
                    inString = false
                }
                continue
            }
            switch byte {
            case UInt8(ascii: "\""):
                inString = true
                if depth == 1, expectsName {
                    names += 1
                    expectsName = false
                }
            case UInt8(ascii: "{"), UInt8(ascii: "["):
                if depth == 0, byte != UInt8(ascii: "{") { return -1 }
                depth += 1
                if depth == 1 { expectsName = true }
            case UInt8(ascii: "}"), UInt8(ascii: "]"): depth -= 1
            case UInt8(ascii: ","): if depth == 1 { expectsName = true }
            default: break
            }
        }
        return names
    }

    /// The memory `range` of the file goes to, in file order: a part of `header`, then of one
    /// tensor after the other. `range` lies in the file and in `window`, whose bytes of tensors
    /// that aren't held go to `passing`, a buffer of the window's length.
    func pieces(
        of range: Range<Int>, header: UnsafeMutableRawBufferPointer, pages: [HeldWeightPages?],
        window: Range<Int>, passing: UnsafeMutableRawBufferPointer
    ) -> [UnsafeMutableRawBufferPointer] {
        var pieces: [UnsafeMutableRawBufferPointer] = []
        var from = range.lowerBound
        if from < dataStart {
            let to = min(range.upperBound, dataStart)
            pieces.append(UnsafeMutableRawBufferPointer(rebasing: header[from ..< to]))
            from = to
        }
        var low = 0
        var high = tensors.count
        while low < high {
            let middle = (low + high) / 2
            if dataStart + tensors[middle].dataOffset + tensors[middle].byteCount <= from {
                low = middle + 1
            } else {
                high = middle
            }
        }
        while from < range.upperBound {
            let start = from - dataStart - tensors[low].dataOffset
            let count = min(tensors[low].byteCount - start, range.upperBound - from)
            // The layout proved this; nothing is ever written outside a tensor's own pages.
            precondition(start >= 0 && count > 0)
            if let pages = pages[low] {
                precondition(start + count <= pages.length)
                pieces.append(
                    UnsafeMutableRawBufferPointer(start: pages.pointer + start, count: count))
            } else {
                let place = from - window.lowerBound
                pieces.append(
                    UnsafeMutableRawBufferPointer(rebasing: passing[place ..< place + count]))
            }
            from += count
            low += 1
        }
        return pieces
    }
}

// MARK: - The memory

/// Whole pages of this process that hold one tensor from their start on.
final class HeldWeightPages: @unchecked Sendable {
    let pointer: UnsafeMutableRawPointer
    /// The tensor's bytes, and the pages they lie in.
    let byteCount: Int
    let length: Int
    private let lock = NSLock()
    private var isFree = false

    /// Nil when the system has no memory for them.
    init?(byteCount: Int) {
        guard let length = HeldWeightLayout.pageLength(byteCount), length > 0,
            let memory = mmap(
                nil, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0),
            memory != MAP_FAILED
        else { return nil }
        pointer = memory
        self.byteCount = byteCount
        self.length = length
    }

    func protect(writable: Bool) -> Bool {
        mprotect(pointer, length, writable ? PROT_READ | PROT_WRITE : PROT_READ) == 0
    }

    func free() {
        lock.withLock {
            guard !isFree else { return }
            isFree = true
            munmap(pointer, length)
        }
    }

    deinit { free() }

    /// An array of `tensor`'s type and shape over these pages, which are freed with the last array
    /// on them. Nil when MLX copied them, as it does without a word when Metal refuses them.
    fileprivate func array(of tensor: HeldWeightLayout.Tensor) -> MLXArray? {
        guard protect(writable: true) else { return nil }
        let count = tensor.byteCount / tensor.dtype.byteSize
        let whole = MLXArray(
            rawPointer: pointer, [length / tensor.dtype.byteSize], dtype: tensor.dtype.mlxDType
        ) { self.free() }
        guard whole.isStored(at: pointer) else { return nil }
        return asStrided(whole, [count], strides: [1], offset: 0, stream: .cpu)
            .reshaped(tensor.shape, stream: .cpu)
    }

    /// Whether MLX takes over a page of this process without copying it, tried once.
    static let areTakenOver: Bool = {
        guard let page = HeldWeightPages(byteCount: 1) else { return false }
        let array = MLXArray(rawPointer: page.pointer, [page.length], dtype: .uint8) {
            page.free()
        }
        return array.isStored(at: page.pointer)
    }()
}

extension MLXArray {
    /// Whether this evaluated array's first element lies at `pointer`.
    fileprivate func isStored(at pointer: UnsafeMutableRawPointer) -> Bool {
        asData(access: .noCopy).data.withUnsafeBytes { $0.baseAddress == UnsafeRawPointer(pointer) }
    }
}

// MARK: - Measuring into it

extension ChunkVerifiedWeightFile {
    /// `measuring(url:chunkSize:blockRanges:cached:readsAhead:isCancelled:)` with the file cache,
    /// reading ahead, that also holds those tensors of a safetensors file whose names pass `holds`,
    /// the ones the load will take. `held` is nil when the file or the memory does not allow it;
    /// the digests are those of the whole file either way.
    public static func measuringAndHolding(
        url: URL, chunkSize: Int = WeightFileChunkDigests.defaultChunkSize,
        blockRanges: [Range<Int>] = [], holds: (String) -> Bool,
        isCancelled: () -> Bool = { false }
    ) throws -> (file: ChunkVerifiedWeightFile, sha256: SHA256.Digest, held: HeldWeightTensors?) {
        let file = try WeightFileDescriptor(url: url, cached: true)
        guard let status = HeldWeightFileStatus(file),
            let layout = try HeldWeightLayout(file: file, holds: holds),
            let pages = HeldWeightReader.reserve(layout)
        else {
            let measured = try measuring(
                url: url, chunkSize: chunkSize, blockRanges: blockRanges, cached: true,
                readsAhead: true, isCancelled: isCancelled)
            return (measured.file, measured.sha256, nil)
        }
        let reader = HeldWeightReader(file: file, layout: layout, pages: pages)
        let measured = try reader.measure(
            chunkSize: chunkSize, blockRanges: blockRanges, isCancelled: isCancelled)
        let verified = try ChunkVerifiedWeightFile(
            file: file, chunks: measured.chunks, reopenURL: url)
        // Read-only from the last digest to the hand-over.
        let isSealed =
            measured.isLayout && pages.allSatisfy { $0?.protect(writable: false) != false }
        let held =
            isSealed
            ? HeldWeightTensors(
                file: file, status: status, layout: layout, pages: pages,
                sha256: Data(measured.sha256))
            : nil
        return (verified, measured.sha256, held)
    }
}

/// Reads a file into the places its layout gives it and measures it there.
final class HeldWeightReader {
    private let file: WeightFileDescriptor
    private let layout: HeldWeightLayout
    private let pages: [HeldWeightPages?]
    private let header: UnsafeMutableRawBufferPointer
    /// For tensors that aren't held: one for the window being hashed, one for the one being read.
    private var passing: [UnsafeMutableRawBufferPointer] = []

    /// Pages for every tensor `layout` holds; nil when the system has no memory for one.
    static func reserve(_ layout: HeldWeightLayout) -> [HeldWeightPages?]? {
        var pages: [HeldWeightPages?] = []
        for (tensor, isHeld) in zip(layout.tensors, layout.isHeld) {
            let own = isHeld ? HeldWeightPages(byteCount: tensor.byteCount) : nil
            guard isHeld == (own != nil) else { return nil }
            pages.append(own)
        }
        return pages
    }

    init(file: WeightFileDescriptor, layout: HeldWeightLayout, pages: [HeldWeightPages?]) {
        self.file = file
        self.layout = layout
        self.pages = pages
        header = .allocate(byteCount: layout.dataStart, alignment: 16)
    }

    deinit {
        header.deallocate()
        for buffer in passing { buffer.deallocate() }
    }

    private func pieces(_ range: Range<Int>, of window: Range<Int>, _ windowSize: Int)
        -> [UnsafeMutableRawBufferPointer]
    {
        layout.pieces(
            of: range, header: header, pages: pages, window: window,
            passing: passing[window.lowerBound / windowSize % 2])
    }

    /// The digests of `WeightFileChunkDigests.measure`, computed over the places the bytes stay
    /// in. `isLayout`: the header measured is the one the layout was made from.
    func measure(chunkSize: Int, blockRanges: [Range<Int>], isCancelled: () -> Bool) throws -> (
        chunks: WeightFileChunkDigests, sha256: SHA256.Digest, isLayout: Bool
    ) {
        precondition(chunkSize > 0)
        let byteCount = file.byteCount
        var blocks = WeightFileBlockDigests(
            byteCount: byteCount, blockSize: WeightFileBlockDigests.defaultBlockSize,
            ranges: blockRanges)
        precondition(blocks.isEmpty || chunkSize % blocks.blockSize == 0)
        let chunkCount = (byteCount + chunkSize - 1) / chunkSize
        let output = SharedBytes(count: chunkCount * SHA256.byteCount)
        let blockOutput = SharedBytes(count: blocks.digests.count)
        let whole = Hasher()
        let failure = Failure()
        let windowSize = max(1, (8 << 20) / chunkSize) * chunkSize
        let passes = layout.isHeld.contains(false)
        passing = (0 ..< 2).map { _ in
            .allocate(byteCount: passes ? windowSize : 0, alignment: HeldWeightLayout.pageSize)
        }
        nonisolated(unsafe) let reader = self
        let unhashed = blocks
        for offset in stride(from: 0, to: byteCount, by: windowSize) {
            if isCancelled() { throw CancellationError() }
            let window = offset ..< min(offset + windowSize, byteCount)
            if offset == 0 {
                try file.readFully(into: pieces(window, of: window, windowSize), at: offset)
            }
            let next = window.upperBound ..< min(window.upperBound + windowSize, byteCount)
            let chunks = (window.count + chunkSize - 1) / chunkSize
            // Beside one another: the next window's read, the file's digest, one task a chunk.
            DispatchQueue.concurrentPerform(iterations: chunks + 2) { task in
                switch task {
                case 0:
                    guard !next.isEmpty else { return }
                    do {
                        try reader.file.readFully(
                            into: reader.pieces(next, of: next, windowSize), at: next.lowerBound)
                    } catch { failure.record(error) }
                case 1:
                    for piece in reader.pieces(window, of: window, windowSize) {
                        whole.hasher.update(bufferPointer: UnsafeRawBufferPointer(piece))
                    }
                default:
                    let start = window.lowerBound + (task - 2) * chunkSize
                    let chunk = start ..< min(start + chunkSize, window.upperBound)
                    let pieces = reader.pieces(chunk, of: window, windowSize)
                    var hasher = SHA256()
                    for piece in pieces {
                        hasher.update(bufferPointer: UnsafeRawBufferPointer(piece))
                    }
                    output.store(hasher.finalize(), at: start / chunkSize)
                    guard !unhashed.isEmpty else { return }
                    Self.withContiguousBytes(of: pieces) {
                        unhashed.measure(chunk: $0, at: start, into: blockOutput.bytes)
                    }
                }
            }
            try failure.check()
        }
        blocks.digests = blockOutput.data
        let digests = WeightFileChunkDigests.measured(
            byteCount: byteCount, chunkSize: chunkSize, digests: output.data, blocks: blocks)
        let isLayout = layout.header.withUnsafeBytes {
            $0.count == header.count
                && memcmp($0.baseAddress!, header.baseAddress!, header.count) == 0
        }
        return (digests, whole.hasher.finalize(), isLayout)
    }

    /// One chunk as one buffer: itself when it lies in one place, a copy when it doesn't.
    private static func withContiguousBytes(
        of pieces: [UnsafeMutableRawBufferPointer], _ body: (UnsafeRawBufferPointer) -> Void
    ) {
        if pieces.count == 1 { return body(UnsafeRawBufferPointer(pieces[0])) }
        var copy = Data(capacity: pieces.reduce(0) { $0 + $1.count })
        for piece in pieces { copy.append(contentsOf: UnsafeRawBufferPointer(piece)) }
        copy.withUnsafeBytes(body)
    }

    private final class Hasher: @unchecked Sendable { var hasher = SHA256() }

    private final class Failure: @unchecked Sendable {
        private let lock = NSLock()
        private var error: (any Error)?
        func record(_ failure: any Error) { lock.withLock { error = error ?? failure } }
        func check() throws { if let error = lock.withLock({ error }) { throw error } }
    }

    /// Bytes that concurrent tasks fill, each its own digests.
    private final class SharedBytes: @unchecked Sendable {
        let bytes: UnsafeMutableRawBufferPointer
        init(count: Int) { bytes = .allocate(byteCount: count, alignment: 16) }
        deinit { bytes.deallocate() }
        var data: Data { Data(UnsafeRawBufferPointer(bytes)) }
        func store(_ digest: SHA256.Digest, at index: Int) {
            digest.withUnsafeBytes {
                UnsafeMutableRawBufferPointer(
                    rebasing: bytes[index * SHA256.byteCount ..< (index + 1) * SHA256.byteCount]
                ).copyMemory(from: $0)
            }
        }
    }
}

extension WeightFileDescriptor {
    /// `readFully(into:at:)` for consecutive bytes of the file that go to several places.
    func readFully(into pieces: [UnsafeMutableRawBufferPointer], at offset: Int) throws {
        var offset = offset
        var rest = pieces[...].filter { !$0.isEmpty }[...]
        while !rest.isEmpty {
            var vectors = rest.prefix(Int(IOV_MAX)).map {
                iovec(iov_base: $0.baseAddress!, iov_len: $0.count)
            }
            var count = preadv(descriptor, &vectors, Int32(vectors.count), off_t(offset))
            if count < 0 && errno == EINTR { continue }
            guard count > 0 else {
                throw WeightFileReadError.unreadable(path: path, errno: count < 0 ? errno : EIO)
            }
            offset += count
            while let first = rest.first, count >= first.count {
                count -= first.count
                rest = rest.dropFirst()
            }
            if count > 0, let first = rest.first {
                rest[rest.startIndex] = UnsafeMutableRawBufferPointer(
                    rebasing: first[first.startIndex.advanced(by: count)...])
            }
        }
    }
}
