// Copyright © 2026 Eigen Labs.

import CryptoKit
import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {
    /// Tensors kept in the memory a file was measured in: the same bytes as an ordinary load, no
    /// way to them before the file is accepted, and an ordinary load wherever anything is in doubt.
    @Suite(.serialized) struct HeldWeightTensorsTests {
        private typealias Entry = (name: String, dtype: String, shape: [Int], bytes: Data)

        /// A folder of its own for the files of one test.
        private final class Folder {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(
                "held-weights-\(UUID())")
            init() throws {
                try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            }
            deinit { try? FileManager.default.removeItem(at: url) }
        }

        /// Bytes that don't repeat, so that a piece in the wrong place shows. The shift stands
        /// outside the brackets: in Swift it would otherwise come before the product.
        private static func bytes(_ count: Int, seed: Int) -> Data {
            Data(
                (0 ..< count).map {
                    UInt8(truncatingIfNeeded: (($0 &+ seed) &* 2_654_435_761) >> 24)
                })
        }

        /// Tensors of every size that matters: one element, less and more than a page, exactly a
        /// page, and more than two windows of the reader, at offsets that fit no page.
        private static let entries: [Entry] = [
            ("scalar", "F32", [], bytes(4, seed: 1)),
            ("scales", "BF16", [3, 11], bytes(66, seed: 2)),
            ("odd", "U8", [7], bytes(7, seed: 3)),
            (
                "page", "U32", [HeldWeightLayout.pageSize / 8, 2],
                bytes(HeldWeightLayout.pageSize, seed: 4)
            ),
            ("big", "U32", [5, 1_048_576], bytes(20 << 20, seed: 5)),
            ("last", "F16", [9, 4001], bytes(72_018, seed: 6)),
        ]

        /// A safetensors file of `entries`; `header` changes its header after the offsets are set.
        private static func file(
            _ entries: [Entry], metadata: [String: String] = ["format": "mlx"],
            header change: (String) -> String = { $0 }
        ) -> Data {
            var members = [
                "\"__metadata__\":{"
                    + metadata.sorted { $0.key < $1.key }.map { "\"\($0)\":\"\($1)\"" }.joined(
                        separator: ",")
                    + "}"
            ]
            var offset = 0
            for entry in entries {
                members.append(
                    "\"\(entry.name)\":{\"dtype\":\"\(entry.dtype)\",\"shape\":\(entry.shape),"
                        + "\"data_offsets\":[\(offset),\(offset + entry.bytes.count)]}")
                offset += entry.bytes.count
            }
            return whole(
                Data(change("{" + members.joined(separator: ",") + "}").utf8),
                entries.reduce(Data()) { $0 + $1.bytes })
        }

        private static func whole(_ header: Data, _ data: Data, length: UInt64? = nil) -> Data {
            var count = (length ?? UInt64(header.count)).littleEndian
            return withUnsafeBytes(of: &count) { Data($0) } + header + data
        }

        /// A verified file as a loader sees it.
        private final class Source: HeldWeightSource {
            let reader: ChunkVerifiedWeightFile
            let sha256: SHA256.Digest
            let heldTensors: HeldWeightTensors?
            init(_ url: URL, holds: (String) -> Bool = { _ in true }) throws {
                let measured = try ChunkVerifiedWeightFile.measuringAndHolding(
                    url: url, holds: holds)
                (reader, sha256, heldTensors) = (measured.file, measured.sha256, measured.held)
            }
            var byteCount: Int { reader.byteCount }
            func read(into buffer: UnsafeMutableRawBufferPointer, at offset: Int) throws {
                try reader.read(into: buffer, at: offset)
            }
        }

        private static func write(_ data: Data, _ name: String, in folder: Folder) throws -> URL {
            let url = folder.url.appendingPathComponent(name)
            try data.write(to: url)
            return url
        }

        private static func contents(_ checkpoint: ModelCheckpoint) -> [String: Data] {
            checkpoint.weights.mapValues { $0.asData(access: .copy).data }
        }

        private static func hold(_ data: Data, in folder: Folder, _ name: String = "a.safetensors")
            throws -> (url: URL, source: Source, held: HeldWeightTensors)
        {
            let url = try write(data, name, in: folder)
            let source = try Source(url)
            return (url, source, try #require(source.heldTensors))
        }

        @Test(
            arguments: [4096, 1 << 20, 3 << 20],
            [[], ["big"], ["odd", "last"], entries.map(\.name)])
        func theDigestsAreThoseOfAnOrdinaryRead(chunkSize: Int, leftOut: [String]) throws {
            let holds = { (name: String) in !leftOut.contains(name) }
            let folder = try Folder()
            let data = Self.file(Self.entries)
            let url = try Self.write(data, "a.safetensors", in: folder)
            let ranges = [
                100 ..< 9_000, 9 << 20 ..< (9 << 20) + 70_000, data.count - 5 ..< data.count,
            ]
            let held = try ChunkVerifiedWeightFile.measuringAndHolding(
                url: url, chunkSize: chunkSize, blockRanges: ranges, holds: holds)
            let plain = try ChunkVerifiedWeightFile.measuring(
                url: url, chunkSize: chunkSize, blockRanges: ranges)
            #expect(held.held != nil)
            #expect(held.sha256 == plain.sha256 && held.sha256 == SHA256.hash(data: data))
            #expect(held.file.chunks == plain.file.chunks)
        }

        /// Every tensor, bit for bit, with its type, shape and metadata; and the arrays lie in the
        /// memory that was measured.
        @Test func aLoadTakesTheMeasuredMemory() throws {
            let folder = try Folder()
            let second = Self.file(
                [
                    ("scales", "BF16", [2], Self.bytes(4, seed: 9)),
                    ("own", "I32", [1, 1], Self.bytes(4, seed: 8)),
                ],
                metadata: ["part": "2"])
            let urls = [
                try Self.write(Self.file(Self.entries), "a.safetensors", in: folder),
                try Self.write(second, "b.safetensors", in: folder),
            ]
            let ordinary = try loadModelCheckpoint(urls: urls) { $0 != "odd" }
            let sources = try urls.map { try Source($0) }
            let before = HeldWeightTensors.handOvers
            let pages = try #require(sources[0].heldTensors?.pointer(of: "big"))
            for source in sources { #expect(source.heldTensors?.open(for: source.sha256) == true) }
            let files = zip(urls, sources).map { CheckpointFile(url: $0, source: $1) }
            let taken = try loadModelCheckpoint(files: files) { $0 != "odd" }

            #expect(HeldWeightTensors.handOvers.loads == before.loads + 1)
            #expect(HeldWeightTensors.handOvers.tensors == before.tensors + 6)
            #expect(taken.weights["odd"] == nil && taken.weights.count == ordinary.weights.count)
            #expect(Self.contents(taken) == Self.contents(ordinary))
            for (name, array) in ordinary.weights {
                #expect(taken.weights[name]?.shape == array.shape, "\(name)")
                #expect(taken.weights[name]?.dtype == array.dtype, "\(name)")
            }
            #expect(taken.metadata == ordinary.metadata)
            for name in ordinary.weights.keys {
                #expect(taken.metadata(forWeight: name) == ordinary.metadata(forWeight: name))
            }
            let address = taken.weights["big"]?.asData(access: .noCopy).data.withUnsafeBytes {
                $0.baseAddress
            }
            #expect(address == UnsafeRawPointer(pages), "copied")
            // What the load didn't ask for doesn't stay behind.
            #expect(sources[0].heldTensors?.pointer(of: "odd") == nil)
            #expect(sources.allSatisfy { $0.heldTensors?.byteCount == 0 })
        }

        /// Tables that stay on disk, or a draft head loaded later: a tensor the load leaves out is
        /// measured with its file and takes no memory; the others are taken over all the same. A
        /// load that asks for it after all reads the files.
        @Test(arguments: [false, true])
        func aTensorTheLoadLeavesOutIsNeverHeld(isAskedFor: Bool) throws {
            let folder = try Folder()
            let table = Self.file([("table", "U8", [30_000], Self.bytes(30_000, seed: 7))])
            let urls = [
                try Self.write(Self.file(Self.entries), "a.safetensors", in: folder),
                try Self.write(table, "b.safetensors", in: folder),
            ]
            let holds = { @Sendable (name: String) in !["big", "table", "scalar"].contains(name) }
            let sources = try urls.map { try Source($0, holds: holds) }
            for source in sources { source.heldTensors?.open(for: source.sha256) }
            #expect(
                sources[0].heldTensors?.byteCount == 66 + 7 + HeldWeightLayout.pageSize + 72_018)
            #expect(sources[1].heldTensors?.byteCount == 0)
            #expect(sources[0].heldTensors?.pointer(of: "big") == nil)
            let before = HeldWeightTensors.handOvers.loads
            let files = zip(urls, sources).map { CheckpointFile(url: $0, source: $1) }
            let loaded = try loadModelCheckpoint(files: files) {
                holds($0) || isAskedFor && $0 == "big"
            }
            #expect(HeldWeightTensors.handOvers.loads == before + (isAskedFor ? 0 : 1))
            #expect(
                HeldWeightTensors.refusal
                    == (isAskedFor
                        ? "a.safetensors: 1 of 5 tensors were not kept, first big" : nil))
            #expect(loaded.weights.count == (isAskedFor ? 5 : 4))
            for entry in Self.entries where loaded.weights[entry.name] != nil {
                #expect(loaded.weights[entry.name]?.asData(access: .copy).data == entry.bytes)
            }
            #expect(sources.allSatisfy { $0.heldTensors?.byteCount == 0 })
        }

        /// Before the file is accepted there is no array and no buffer over its bytes, whatever
        /// else is tried; and only the digest of this very read opens it.
        @Test func nothingIsHandedOverBeforeTheFileIsAccepted() throws {
            let folder = try Folder()
            let active = Memory.activeMemory
            let (url, source, held) = try Self.hold(Self.file(Self.entries), in: folder)
            let other = SHA256.hash(data: Data("another file".utf8))
            #expect(!held.open(for: other))
            #expect(Memory.activeMemory == active)
            let before = HeldWeightTensors.handOvers.loads
            let file = CheckpointFile(url: url, source: source)
            let loaded = try loadModelCheckpoint(files: [file]) { _ in true }
            #expect(HeldWeightTensors.handOvers.loads == before, "taken without the digest")
            #expect(HeldWeightTensors.refusal == "a.safetensors was not accepted")
            // A load that found nothing kept, as a drafter's, leaves that reason alone.
            _ = try loadModelCheckpoint(files: [CheckpointFile(url: url)]) { _ in true }
            #expect(HeldWeightTensors.refusal == "a.safetensors was not accepted")
            #expect(loaded.weights.count == Self.entries.count)
            // The ordinary read has the bytes now; the held ones are gone, for good.
            #expect(held.byteCount == 0 && !held.open(for: source.sha256))
        }

        /// From the last digest to the hand-over the system refuses every write to the pages.
        @Test func theMeasuredMemoryIsReadOnly() throws {
            let folder = try Folder()
            let (url, source, held) = try Self.hold(Self.file(Self.entries), in: folder)
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            for name in Self.entries.map(\.name) {
                let pages = try #require(held.pointer(of: name))
                // The kernel writes there for us, so a refusal is an error and not a crash.
                #expect(
                    pread(handle.fileDescriptor, pages, 1, 0) == -1 && errno == EFAULT, "\(name)")
            }
            held.open(for: source.sha256)
            let files = [CheckpointFile(url: url, source: source)]
            let taken = try loadModelCheckpoint(files: files) { _ in true }
            for entry in Self.entries {
                #expect(taken.weights[entry.name]?.asData(access: .copy).data == entry.bytes)
            }
        }

        /// The pages go with the last array on them.
        @Test func thePagesAreFreedWithTheLastArray() throws {
            let folder = try Folder()
            let (url, source, held) = try Self.hold(Self.file(Self.entries), in: folder)
            let pages = try #require(held.pointer(of: "big"))
            func isMapped() -> Bool { msync(pages, HeldWeightLayout.pageSize, MS_ASYNC) == 0 }
            held.open(for: source.sha256)
            let files = [CheckpointFile(url: url, source: source)]
            var taken: ModelCheckpoint? = try loadModelCheckpoint(files: files) { _ in true }
            var view = taken?.weights["big"]
            taken = nil
            #expect(isMapped() && view != nil)
            view = nil
            #expect(!isMapped())
        }

        /// A file that changed after it was measured is read again, a chunk at a time against its
        /// digests, and refused as before; one that was only given another name is loaded.
        @Test(arguments: ["byte", "byte, time set back", "cut", "longer", "link"])
        func aFileChangedAfterItWasMeasuredIsReadAsBefore(change: String) throws {
            let folder = try Folder()
            let (url, source, held) = try Self.hold(Self.file(Self.entries), in: folder)
            held.open(for: source.sha256)
            let handle = try FileHandle(forUpdating: url)
            defer { try? handle.close() }
            let end = try handle.seekToEnd()
            switch change {
            case "cut": try handle.truncate(atOffset: end - 1000)
            case "longer": try handle.write(contentsOf: Data([1, 2, 3]))
            case "link":
                try FileManager.default.linkItem(
                    at: url, to: folder.url.appendingPathComponent("b"))
            default:
                let date = try FileManager.default.attributesOfItem(atPath: url.path)[
                    .modificationDate]
                try handle.seek(toOffset: 5 << 20)
                try handle.write(contentsOf: [0xa5, 0x5a, 0xa5])
                try handle.synchronize()
                if change != "byte" {
                    try FileManager.default.setAttributes(
                        [.modificationDate: try #require(date)], ofItemAtPath: url.path)
                }
            }
            let before = HeldWeightTensors.handOvers.loads
            let files = [CheckpointFile(url: url, source: source)]
            if ["longer", "link"].contains(change) {
                #expect(
                    try loadModelCheckpoint(files: files) { _ in true }.weights.count
                        == Self.entries.count)
            } else {
                #expect(throws: (any Error).self) {
                    try loadModelCheckpoint(files: files) { _ in true }
                }
            }
            #expect(HeldWeightTensors.handOvers.loads == before, "taken from a changed file")
            #expect(HeldWeightTensors.refusal == "a.safetensors changed since it was measured")
            #expect(held.byteCount == 0, "still held beside the ordinary read")
        }

        /// One file that can't be taken: the whole model is read, and nothing stays held.
        @Test(arguments: ["sealed", "not held", "taken before"])
        func oneFileInDoubtMeansAnOrdinaryLoadOfAll(reason: String) throws {
            let folder = try Folder()
            let first = try Self.hold(Self.file(Self.entries), in: folder)
            let more = try Self.hold(
                Self.file([("own", "I32", [2], Self.bytes(8, seed: 8))]), in: folder,
                "b.safetensors")
            first.held.open(for: first.source.sha256)
            var second: any WeightFileSource = more.source
            switch reason {
            case "not held":
                second = try ChunkVerifiedWeightFile.measuring(url: more.url).file
            case "taken before":
                more.held.open(for: more.source.sha256)
                let alone = [CheckpointFile(url: more.url, source: more.source)]
                _ = try loadModelCheckpoint(files: alone) { _ in true }
            default: break
            }
            let before = HeldWeightTensors.handOvers.loads
            let files = [
                CheckpointFile(url: first.url, source: first.source),
                CheckpointFile(url: more.url, source: second),
            ]
            let loaded = try loadModelCheckpoint(files: files) { _ in true }
            #expect(loaded.weights.count == Self.entries.count + 1)
            #expect(HeldWeightTensors.handOvers.loads == before)
            let refusals = [
                "sealed": "b.safetensors was not accepted", "not held": "1 of 2 files were kept",
                "taken before": "b.safetensors was not accepted",
            ]
            #expect(HeldWeightTensors.refusal == refusals[reason])
            #expect(first.held.byteCount == 0)
        }

        /// Headers of a file nobody accepted yet. None of them is held; the digest is that of the
        /// file, and an ordinary load says the same about it as before.
        @Test(arguments: Self.hostileNames)
        func aHeaderInDoubtIsNotHeld(name: String) throws {
            let folder = try Folder()
            let data = try #require(Self.hostile[name])
            let url = try Self.write(data, "a.safetensors", in: folder)
            let measured = try ChunkVerifiedWeightFile.measuringAndHolding(url: url) { _ in true }
            #expect(measured.held == nil)
            #expect(measured.sha256 == SHA256.hash(data: data))
            #expect(
                HeldWeightLayout(
                    header: Data(data.prefix(Self.headerCount(data))), byteCount: data.count) == nil
            )
        }

        private static func headerCount(_ data: Data) -> Int {
            let length = data.prefix(8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
                .littleEndian
            return 8 + Int(clamping: min(length, UInt64(data.count - 8)))
        }

        private static let hostileNames = hostile.keys.sorted()
        private static let hostile: [String: Data] = {
            let two: [Entry] = [
                ("a", "U8", [64], bytes(64, seed: 1)), ("b", "U8", [64], bytes(64, seed: 2)),
            ]
            func changed(_ from: String, _ to: String) -> Data {
                file(two) {
                    precondition($0.contains(from))
                    return $0.replacingOccurrences(of: from, with: to)
                }
            }
            let good = file(two)
            let header = Data(good.dropFirst(8).prefix(headerCount(good) - 8))
            let data = Data(good.suffix(128))
            return [
                "length 2^63": whole(header, data, length: 1 << 63),
                "length 2^64 - 1": whole(header, data, length: .max),
                "length 0": whole(header, data, length: 0),
                "length of 1 GB": whole(header, data, length: 1 << 30),
                "length past the end": whole(
                    header, data, length: UInt64(header.count + data.count + 1)),
                "an offset past the end": changed("[64,128]", "[64,129]"),
                "an offset that overflows": changed(
                    "[64,128]", "[9223372036854775807,9223372036854775871]"),
                "an offset below zero": changed("[64,128]", "[-64,0]"),
                "two on the same bytes": changed("[64,128]", "[0,64]"),
                "overlapping by one": changed("[64,128]", "[63,127]"),
                "a gap": changed("[0,64]},", "[0,64]},").dropLast(0) + Data([0]),
                "a shape that overflows": changed(
                    "\"shape\":[64],\"data_offsets\":[64,128]",
                    "\"shape\":[4294967296,4294967296,16],\"data_offsets\":[64,128]"),
                "a shape that isn't the bytes": changed(
                    "\"shape\":[64],\"data_offsets\":[64,128]",
                    "\"shape\":[63],\"data_offsets\":[64,128]"),
                "a name twice": changed("\"b\":", "\"a\":"),
                "a name twice, escaped": changed("\"b\":", "\"\\u0061\":"),
                "a name twice on the same bytes": changed(
                    "\"b\":",
                    "\"a\":{\"dtype\":\"I8\",\"shape\":[8,8],\"data_offsets\":[0,64]},\"b\":"),
                "a name twice on the same bytes, escaped": changed(
                    "\"b\":",
                    "\"\\u0061\":{\"dtype\":\"I8\",\"shape\":[8,8],\"data_offsets\":[0,64]},\"b\":"),
                "an unknown type": changed("\"b\":{\"dtype\":\"U8\"", "\"b\":{\"dtype\":\"U4\""),
                "an empty tensor": changed(
                    "\"b\":",
                    "\"c\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[64,64]},\"b\":"),
                "not JSON": changed("\"b\":", "\"b\""),
                "a list": whole(Data("[1,2]".utf8), data),
                "a cut file": Data(good.dropLast(1)),
                "only a length": Data(good.prefix(8)),
            ]
        }()

        /// The header is read once to know where everything goes, and again with the file. Two
        /// tensors of one shape that changed places in between would be swapped without a word.
        @Test func aHeaderSwappedBeforeTheReadIsNoticed() throws {
            let folder = try Folder()
            let (a, b) = (Self.bytes(4096, seed: 1), Self.bytes(4096, seed: 2))
            let before = Self.file([("one", "U8", [4096], a), ("two", "U8", [4096], b)])
            let after = Self.file([("two", "U8", [4096], a), ("one", "U8", [4096], b)])
            #expect(before.count == after.count)
            let url = try Self.write(after, "a.safetensors", in: folder)
            let file = try WeightFileDescriptor(url: url, cached: true)
            for (data, isLayout) in [(before, false), (after, true)] {
                let layout = try #require(
                    HeldWeightLayout(
                        header: Data(data.prefix(Self.headerCount(data))), byteCount: data.count))
                let pages = try #require(HeldWeightReader.reserve(layout))
                let measured = try HeldWeightReader(file: file, layout: layout, pages: pages)
                    .measure(
                        chunkSize: 4096, blockRanges: [], isCancelled: { false })
                #expect(measured.isLayout == isLayout)
                #expect(measured.sha256 == SHA256.hash(data: after))
            }
        }

        /// Every range of a file goes to memory of the same length, inside the pages of the
        /// tensors it covers or, for one that isn't held, to its window's buffer, in file order.
        @Test func everyByteHasOnePlace() throws {
            let small: [Entry] = [
                ("x", "U8", [1], Self.bytes(1, seed: 1)), ("y", "U16", [3], Self.bytes(6, seed: 2)),
                ("z", "U8", [5], Self.bytes(5, seed: 3)),
            ]
            let data = Self.file(small)
            let layout = try #require(
                HeldWeightLayout(
                    header: Data(data.prefix(Self.headerCount(data))), byteCount: data.count
                ) {
                    $0 != "y"
                })
            let pages = try #require(HeldWeightReader.reserve(layout))
            #expect(pages.map { $0 != nil } == [true, false, true])
            let header = UnsafeMutableRawBufferPointer.allocate(
                byteCount: layout.dataStart, alignment: 16)
            let passing = UnsafeMutableRawBufferPointer.allocate(
                byteCount: data.count, alignment: 16)
            defer {
                header.deallocate()
                passing.deallocate()
            }
            func pieces(_ range: Range<Int>) -> [UnsafeMutableRawBufferPointer] {
                layout.pieces(
                    of: range, header: header, pages: pages, window: 0 ..< data.count,
                    passing: passing)
            }
            data.withUnsafeBytes { bytes in
                var start = 0
                for piece in pieces(0 ..< data.count) {
                    piece.copyMemory(
                        from: UnsafeRawBufferPointer(rebasing: bytes[start ..< start + piece.count])
                    )
                    start += piece.count
                }
            }
            for from in 0 ..< data.count {
                for to in from + 1 ... min(from + 24, data.count) {
                    let read = pieces(from ..< to).reduce(Data()) {
                        $0 + Data(UnsafeRawBufferPointer($1))
                    }
                    #expect(read == data[from ..< to], "\(from) ..< \(to)")
                }
            }
        }
    }
}
