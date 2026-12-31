// Copyright © 2026 Eigen Labs.

import CryptoKit
import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {
    /// A known file checked by its parts in the places its tensors stay in.
    @Suite(.serialized) struct HeldKnownWeightFileTests {
        private typealias Entry = (name: String, bytes: Data)
        private static let chunkSize = 4096
        private static let window = ChunkVerifiedWeightFile.partReadBytes

        /// No chunk is like another.
        private static func bytes(_ count: Int, seed: Int) -> Data {
            Data(
                (0 ..< count).map {
                    UInt8(truncatingIfNeeded: (($0 &+ seed << 20) &* 2_654_435_761) >> 24)
                })
        }

        /// Several reads long; the tower, which the load leaves out, begins and ends inside one.
        private static let entries: [Entry] = [
            ("llm.small", bytes(7, seed: 1)), ("llm.big", bytes(3 * window + 5000, seed: 2)),
            ("visual.tower", bytes(window + 4321, seed: 3)), ("llm.last", bytes(9001, seed: 4)),
        ]
        private static let taken: @Sendable (String) -> Bool = { !$0.hasPrefix("visual.") }

        private static func file(_ entries: [Entry]) -> Data {
            var members: [String] = []
            var offset = 0
            for entry in entries {
                members.append(
                    "\"\(entry.name)\":{\"dtype\":\"U8\",\"shape\":[\(entry.bytes.count)],"
                        + "\"data_offsets\":[\(offset),\(offset + entry.bytes.count)]}")
                offset += entry.bytes.count
            }
            let header = Data("{\(members.joined(separator: ","))}".utf8)
            var length = UInt64(header.count).littleEndian
            return entries.reduce(withUnsafeBytes(of: &length) { Data($0) } + header) {
                $0 + $1.bytes
            }
        }

        private static func known(_ bytes: Data) -> KnownWeightFile {
            var digests = Data()
            for start in stride(from: 0, to: bytes.count, by: chunkSize) {
                digests.append(
                    contentsOf: SHA256.hash(
                        data: bytes[start ..< min(start + chunkSize, bytes.count)]))
            }
            return KnownWeightFile(
                sha256: Data(SHA256.hash(data: bytes)), byteCount: bytes.count,
                chunkSize: chunkSize,
                partSum: KnownWeightFile.partSum(
                    byteCount: bytes.count, chunkSize: chunkSize, chunkDigests: digests))
        }

        private final class TestFile {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(
                "held-known-\(UUID()).safetensors")
            init(_ bytes: Data) throws { try bytes.write(to: url) }
            deinit { try? FileManager.default.removeItem(at: url) }
        }

        private static func write(_ bytes: Data, at offset: Int, to url: URL) throws {
            let handle = try FileHandle(forUpdating: url)
            defer { try? handle.close() }
            try handle.seek(toOffset: UInt64(offset))
            try handle.write(contentsOf: bytes)
        }

        private final class Source: HeldWeightSource {
            let reader: ChunkVerifiedWeightFile
            let heldTensors: HeldWeightTensors?
            init(_ reader: ChunkVerifiedWeightFile, _ held: HeldWeightTensors?) {
                (self.reader, heldTensors) = (reader, held)
            }
            var byteCount: Int { reader.byteCount }
            func read(into buffer: UnsafeMutableRawBufferPointer, at offset: Int) throws {
                try reader.read(into: buffer, at: offset)
            }
        }

        private static func check(_ url: URL, _ known: [KnownWeightFile]) throws -> (
            check: ChunkVerifiedWeightFile.PartsCheck, held: HeldWeightTensors?
        ) {
            try ChunkVerifiedWeightFile.checkingPartsAndHolding(
                url: url, known: known, chunkSize: chunkSize, holds: taken)
        }

        private static func matched(_ url: URL, _ known: KnownWeightFile) throws -> Source {
            let result = try check(url, [known])
            guard case .matched(let file, let match) = result.check else {
                throw CocoaError(.fileReadCorruptFile)
            }
            #expect(match == known)
            return Source(file, result.held)
        }

        /// The digests, tensors and memory are those of a file measured in place.
        @Test func aKnownFileIsHeldAsAMeasuredOneIs() throws {
            let data = Self.file(Self.entries)
            let file = try TestFile(data)
            let known = Self.known(data)
            let measured = try ChunkVerifiedWeightFile.measuringAndHolding(
                url: file.url, chunkSize: Self.chunkSize, holds: Self.taken)
            #expect(Data(measured.sha256) == known.sha256)

            let source = try Self.matched(file.url, known)
            let held = try #require(source.heldTensors)
            #expect(source.reader.chunkDigests == measured.file.chunkDigests)
            #expect(held.byteCount == measured.held?.byteCount)
            #expect(held.pointer(of: "visual.tower") == nil, "held for nothing")
            for entry in Self.entries where Self.taken(entry.name) {
                let pages = try #require(held.pointer(of: entry.name))
                #expect(
                    Data(bytes: pages, count: entry.bytes.count) == entry.bytes, "\(entry.name)")
            }

            // Shut until the file is accepted by the digest the table names.
            let pages = try #require(held.pointer(of: "llm.big"))
            #expect(!held.open(for: SHA256.hash(data: Data("another file".utf8))))
            #expect(!held.open(for: known.partSum))
            #expect(held.open(for: known.sha256))
            let files = [CheckpointFile(url: file.url, source: source)]
            let loads = HeldWeightTensors.handOvers.loads
            let loaded = try loadModelCheckpoint(files: files, isRead: Self.taken)
            #expect(HeldWeightTensors.handOvers.loads == loads + 1)
            #expect(loaded.weights.count == 3)
            for entry in Self.entries where Self.taken(entry.name) {
                #expect(loaded.weights[entry.name]?.asData(access: .copy).data == entry.bytes)
            }
            let address = loaded.weights["llm.big"]?.asData(access: .noCopy).data.withUnsafeBytes {
                $0.baseAddress
            }
            #expect(address == UnsafeRawPointer(pages), "copied")
        }

        @Test func theCheckedMemoryIsReadOnly() throws {
            let data = Self.file(Self.entries)
            let file = try TestFile(data)
            let held = try #require(try Self.matched(file.url, Self.known(data)).heldTensors)
            let handle = try FileHandle(forReadingFrom: file.url)
            defer { try? handle.close() }
            for entry in Self.entries where Self.taken(entry.name) {
                let pages = try #require(held.pointer(of: entry.name))
                // The kernel writes there for us, so a refusal is an error and not a crash.
                #expect(pread(handle.fileDescriptor, pages, 1, 0) == -1 && errno == EFAULT)
            }
        }

        /// One bit in the header, in a tensor that is held, in one that is not, and at the end.
        @Test func aChangedBitHoldsNothing() throws {
            let data = Self.file(Self.entries)
            let known = Self.known(data)
            let start = data.count - Self.entries.reduce(0) { $0 + $1.bytes.count }
            let tower = start + 7 + 3 * Self.window + 5000 + 100
            for offset in [10, start + 5, start + 2 * Self.window, tower, data.count - 1] {
                let file = try TestFile(data)
                try Self.write(Data([data[offset] ^ 1]), at: offset, to: file.url)
                let result = try Self.check(file.url, [known])
                guard case .different = result.check else {
                    Issue.record("not different at \(offset)")
                    continue
                }
                #expect(result.held == nil)
            }
        }

        @Test func aWrongPartSumAndAnotherLengthHoldNothing() throws {
            let data = Self.file(Self.entries)
            let file = try TestFile(data)
            let known = Self.known(data)
            let wrong = KnownWeightFile(
                sha256: known.sha256, byteCount: known.byteCount, chunkSize: known.chunkSize,
                partSum: known.sha256)
            let different = try Self.check(file.url, [wrong])
            guard case .different = different.check else {
                Issue.record("accepted")
                return
            }
            #expect(different.held == nil)
            let unknown = try Self.check(file.url, [Self.known(data + [0])])
            guard case .unknown = unknown.check else {
                Issue.record("read")
                return
            }
            #expect(unknown.held == nil)
        }

        /// A known file whose header can't be held is still checked by its parts.
        @Test func aKnownFileThatCannotBeHeldStillMatches() throws {
            for data in [Self.bytes(3 * Self.window + 9, seed: 5), Self.file(Self.entries) + [0]] {
                let file = try TestFile(data)
                #expect(try Self.matched(file.url, Self.known(data)).heldTensors == nil)
            }
        }

        /// The header that says where the tensors go is read before the file is. Two tensors of
        /// one length that changed places in between must not be swapped without a word.
        @Test func aHeaderThatChangedBeforeTheReadHoldsNothing() throws {
            let (a, b) = (Self.bytes(5000, seed: 1), Self.bytes(5000, seed: 2))
            let before = Self.file([("two", a), ("one", b)])
            let after = Self.file([("one", a), ("two", b)])
            #expect(before.count == after.count)
            for (first, isHeld) in [(before, false), (after, true)] {
                let file = try TestFile(first)
                let url = file.url
                let descriptor = try WeightFileDescriptor(url: url, cached: true)
                let result = try ChunkVerifiedWeightFile.checkingPartsAndHolding(
                    descriptor, reopenURL: url, known: [Self.known(after)],
                    chunkSize: Self.chunkSize, holds: { _ in true }
                ) { pieces, offset in
                    if offset == 0 { try Self.write(after, at: 0, to: url) }
                    try descriptor.readFully(into: pieces, at: offset)
                }
                guard case .matched = result.check else {
                    Issue.record("no match")
                    continue
                }
                #expect((result.held != nil) == isHeld)
            }
        }

        /// Changed after the check: the held bytes are not used, and the read refuses the file.
        @Test func aFileChangedAfterTheCheckIsReadAsBefore() throws {
            let data = Self.file(Self.entries)
            let file = try TestFile(data)
            let known = Self.known(data)
            let source = try Self.matched(file.url, known)
            source.heldTensors?.open(for: known.sha256)
            try Self.write(Data([data[data.count - 1] ^ 1]), at: data.count - 1, to: file.url)
            let files = [CheckpointFile(url: file.url, source: source)]
            let loads = HeldWeightTensors.handOvers.loads
            #expect(throws: (any Error).self) {
                try loadModelCheckpoint(files: files, isRead: Self.taken)
            }
            #expect(HeldWeightTensors.handOvers.loads == loads)
            #expect(source.heldTensors?.byteCount == 0)
        }

        private struct Refused: Error {}

        @Test func aFailedReadFailsTheCheck() throws {
            let data = Self.file(Self.entries)
            let file = try TestFile(data)
            let descriptor = try WeightFileDescriptor(url: file.url, cached: true)
            #expect(throws: Refused.self) {
                try ChunkVerifiedWeightFile.checkingPartsAndHolding(
                    descriptor, reopenURL: file.url, known: [Self.known(data)],
                    chunkSize: Self.chunkSize, holds: Self.taken
                ) { pieces, offset in
                    if offset > 0 { throw Refused() }
                    try descriptor.readFully(into: pieces, at: offset)
                }
            }
        }
    }
}
