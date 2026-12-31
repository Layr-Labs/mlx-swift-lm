// Copyright © 2026 Eigen Labs.

import CryptoKit
import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite(.serialized) struct WeightFileChunksTests {
        private static let chunkSize = 4096
        // More than one batch of whole chunks, and a short last chunk.
        private static let size = (ChunkVerifiedWeightFile.batchChunks * 2 + 5) * chunkSize + 123

        private final class PatternFile {
            let url: URL
            let bytes: Data
            init(size: Int) throws {
                url = FileManager.default.temporaryDirectory.appendingPathComponent(
                    "weight-chunks-\(UUID())")
                bytes = Data(
                    (0 ..< size).map { UInt8(truncatingIfNeeded: ($0 &* 2_654_435_761) >> 24) })
                try bytes.write(to: url)
            }
            /// Changes one byte in place; the size stays the same.
            func flip(at offset: Int) throws {
                let handle = try FileHandle(forUpdating: url)
                defer { try? handle.close() }
                try handle.seek(toOffset: UInt64(offset))
                try handle.write(contentsOf: [bytes[offset] ^ 0xff])
            }
            deinit { try? FileManager.default.removeItem(at: url) }
        }

        private func read(_ file: ChunkVerifiedWeightFile, _ offset: Int, _ count: Int) throws
            -> Data
        {
            var data = Data(count: count)
            try data.withUnsafeMutableBytes { try file.read(into: $0, at: offset) }
            return data
        }

        @Test func measuringGivesTheFileDigestAndOneDigestPerChunk() throws {
            let file = try PatternFile(size: Self.size)
            let measured = try WeightFileChunkDigests.measure(
                fileAt: file.url, chunkSize: Self.chunkSize)
            #expect(measured.sha256 == SHA256.hash(data: file.bytes))
            #expect(measured.chunks.byteCount == Self.size)
            #expect(measured.chunks.chunkCount == (Self.size + Self.chunkSize - 1) / Self.chunkSize)
            let last = measured.chunks.chunkCount - 1
            file.bytes[(last * Self.chunkSize)...].withUnsafeBytes {
                #expect(measured.chunks.matches(chunk: last, $0))
                #expect(!measured.chunks.matches(chunk: last - 1, $0))
            }
            #expect(!Data().withUnsafeBytes { measured.chunks.matches(chunk: last + 1, $0) })
        }

        @Test(arguments: [4096, 3_000_000])
        func measuringSeveralBlocksMatchesTheStreamingBuilder(chunkSize: Int) throws {
            let file = try PatternFile(size: (9 << 20) + 5)
            let measured = try WeightFileChunkDigests.measure(
                fileAt: file.url, chunkSize: chunkSize)
            var builder = WeightFileChunkDigests.Builder(chunkSize: chunkSize)
            file.bytes.withUnsafeBytes { builder.update($0) }
            let streamed = builder.finalize()
            #expect(measured.chunks == streamed.chunks)
            #expect(measured.sha256 == streamed.sha256)
            #expect(measured.sha256 == SHA256.hash(data: file.bytes))
        }

        /// Reads are 8 MiB: less than one, exactly two, and several with a short last one.
        @Test(arguments: [0, 1, 5000, 16 << 20, (33 << 20) + 5], [false, true])
        func readingAheadAndCachingChangeNoDigest(size: Int, cached: Bool) throws {
            let file = try PatternFile(size: size)
            let block = WeightFileBlockDigests.defaultBlockSize
            let ranges =
                size > 20 << 20 ? [100 ..< 9000, (8 << 20) - block ..< (24 << 20) + 1] : []
            let plain = try ChunkVerifiedWeightFile.measuring(url: file.url, blockRanges: ranges)
            let ahead = try ChunkVerifiedWeightFile.measuring(
                url: file.url, blockRanges: ranges, cached: cached, readsAhead: true)
            #expect(ahead.sha256 == SHA256.hash(data: file.bytes))
            #expect(ahead.sha256 == plain.sha256)
            #expect(ahead.file.chunkDigests == plain.file.chunkDigests)
            #expect(try read(ahead.file, 0, size) == file.bytes)
        }

        /// A changed byte is refused when the reads that follow come from the file cache.
        @Test func aCachedFileIsCheckedInTheBufferItIsReadInto() throws {
            let file = try PatternFile(size: 9 << 20)
            let measured = try ChunkVerifiedWeightFile.measuring(
                url: file.url, cached: true, readsAhead: true)
            try file.flip(at: (3 << 20) + 17)
            #expect(throws: WeightFileReadError.chunkMismatch(path: file.url.path, chunk: 3)) {
                try read(measured.file, 0, 9 << 20)
            }
            #expect(try read(measured.file, 0, 3 << 20) == file.bytes.prefix(3 << 20))
        }

        private final class FailingSource: WeightFileSource {
            struct Refused: Error {}
            let byteCount = 40 << 20
            let failsAt: Int
            init(failsAt: Int) { self.failsAt = failsAt }
            func read(into buffer: UnsafeMutableRawBufferPointer, at offset: Int) throws {
                if offset <= failsAt, failsAt < offset + buffer.count { throw Refused() }
                buffer.initializeMemory(as: UInt8.self, repeating: 1)
            }
        }

        @Test(arguments: [0, 8 << 20, (40 << 20) - 1], [false, true])
        func aFailedReadFailsTheMeasurement(failsAt: Int, readsAhead: Bool) throws {
            #expect(throws: FailingSource.Refused.self) {
                try WeightFileChunkDigests.measure(
                    source: FailingSource(failsAt: failsAt), readsAhead: readsAhead)
            }
        }

        /// Windows that end inside a chunk, on its edge and past several chunks.
        @Test(arguments: [1, 4096, 5000, 1 << 20])
        func hashingAFileAndItsChunksSideBySideGivesTheSameDigests(window: Int) throws {
            let size = window == 1 ? 9000 : Self.size
            let bytes = Data(
                (0 ..< size).map { UInt8(truncatingIfNeeded: ($0 &* 2_654_435_761) >> 24) })
            var serial = WeightFileChunkDigests.Builder(chunkSize: Self.chunkSize)
            var concurrent = WeightFileChunkDigests.Builder(
                chunkSize: Self.chunkSize, expectedByteCount: size)
            bytes.withUnsafeBytes { bytes in
                serial.update(bytes)
                for start in stride(from: 0, to: size, by: window) {
                    concurrent.updateConcurrently(
                        UnsafeRawBufferPointer(rebasing: bytes[start ..< min(start + window, size)])
                    )
                }
            }
            let (expected, actual) = (serial.finalize(), concurrent.finalize())
            #expect(actual.chunks == expected.chunks)
            #expect(actual.sha256 == expected.sha256)
            #expect(actual.sha256 == SHA256.hash(data: bytes))
        }

        @Test func readsReturnTheVerifiedBytesAcrossChunkEdges() throws {
            let file = try PatternFile(size: Self.size)
            let measured = try WeightFileChunkDigests.measure(
                fileAt: file.url, chunkSize: Self.chunkSize)
            let reader = try ChunkVerifiedWeightFile(url: file.url, chunks: measured.chunks)
            let c = Self.chunkSize
            let cases: [(Int, Int)] = [
                (0, 1), (0, Self.size), (1, c), (c - 1, 2), (c, c), (c, 40 * c), (77, 3 * c + 5),
                (5 * c + 9, 10), (Self.size - 1, 1), (Self.size - 123, 123),
                (Self.size - c - 7, c + 7), (0, 0),
            ]
            for (offset, count) in cases {
                #expect(
                    try read(reader, offset, count)
                        == file.bytes.subdata(in: offset ..< offset + count))
            }
            #expect(
                throws: WeightFileReadError.outOfRange(
                    path: file.url.path, offset: Self.size, count: 1)
            ) {
                try read(reader, Self.size, 1)
            }
        }

        /// -1 is the last byte.
        @Test(arguments: [0, 4096 * 3 + 17, 4096 * 40 + 1, -1])
        func aByteChangedAfterMeasuringFailsEveryReadOfItsChunk(at position: Int) throws {
            let changed = position < 0 ? Self.size - 1 : position
            let file = try PatternFile(size: Self.size)
            let measured = try WeightFileChunkDigests.measure(
                fileAt: file.url, chunkSize: Self.chunkSize)
            let reader = try ChunkVerifiedWeightFile(url: file.url, chunks: measured.chunks)
            try file.flip(at: changed)
            let chunk = changed / Self.chunkSize
            let mismatch = WeightFileReadError.chunkMismatch(path: file.url.path, chunk: chunk)
            // The whole file, the changed byte alone, and a range that ends inside its chunk.
            #expect(throws: mismatch) { try read(reader, 0, Self.size) }
            #expect(throws: mismatch) { try read(reader, changed, 1) }
            #expect(throws: mismatch) {
                try read(
                    reader, max(0, chunk * Self.chunkSize - 5),
                    min(Self.size, changed + 1) - max(0, chunk * Self.chunkSize - 5))
            }
            // Bytes of other chunks still read.
            let other = chunk == 0 ? Self.chunkSize : 0
            #expect(try read(reader, other, 100) == file.bytes.subdata(in: other ..< other + 100))
        }

        @Test func aChunkVerifiedBeforeAChangeIsServedFromItsVerifiedCopy() throws {
            let file = try PatternFile(size: Self.size)
            let measured = try WeightFileChunkDigests.measure(
                fileAt: file.url, chunkSize: Self.chunkSize)
            let reader = try ChunkVerifiedWeightFile(url: file.url, chunks: measured.chunks)
            let expected = file.bytes.subdata(in: 10 ..< 20)
            #expect(try read(reader, 10, 10) == expected)
            try file.flip(at: 15)
            #expect(try read(reader, 10, 10) == expected)
            // Without its copy the chunk is read and checked again.
            reader.releaseUntilNextRead()
            #expect(throws: WeightFileReadError.chunkMismatch(path: file.url.path, chunk: 0)) {
                _ = try read(reader, 10, 10)
            }
        }

        @Test func aMeasuredReaderKeepsItsDescriptorUntilReleased() throws {
            let file = try PatternFile(size: Self.size)
            let measured = try ChunkVerifiedWeightFile.measuring(
                url: file.url, chunkSize: Self.chunkSize)
            #expect(measured.sha256 == SHA256.hash(data: file.bytes))
            // Another file of the same size renamed over the path: the measured
            // descriptor still reads the measured bytes.
            let replacement = try PatternFile(size: Self.size)
            var other = file.bytes
            other[Self.chunkSize * 3] ^= 0xff
            try other.write(to: replacement.url)
            #expect(rename(replacement.url.path, file.url.path) == 0)
            #expect(try read(measured.file, 0, Self.size) == file.bytes)
            // Released, it reopens the path and refuses the other bytes.
            measured.file.releaseUntilNextRead()
            #expect(throws: WeightFileReadError.chunkMismatch(path: file.url.path, chunk: 3)) {
                _ = try read(measured.file, 0, Self.size)
            }
            #expect(try read(measured.file, 0, Self.chunkSize) == file.bytes.prefix(Self.chunkSize))
        }

        @Test func aDuplicatedDescriptorIsNeverReopened() throws {
            let file = try PatternFile(size: Self.size)
            let descriptor = open(file.url.path, O_RDONLY)
            #expect(descriptor >= 0)
            defer { close(descriptor) }
            let measured = try ChunkVerifiedWeightFile.measuring(
                duplicating: descriptor, path: file.url.path, chunkSize: Self.chunkSize)
            let replacement = try PatternFile(size: Self.size)
            var other = file.bytes
            other[0] ^= 0xff
            try other.write(to: replacement.url)
            #expect(rename(replacement.url.path, file.url.path) == 0)
            measured.file.releaseUntilNextRead()
            #expect(try read(measured.file, 0, Self.size) == file.bytes)
        }

        @Test func aFileOfAnotherSizeIsRefused() throws {
            let file = try PatternFile(size: Self.size)
            let measured = try WeightFileChunkDigests.measure(
                fileAt: file.url, chunkSize: Self.chunkSize)
            try (file.bytes + [0]).write(to: file.url)
            #expect(
                throws: WeightFileReadError.sizeChanged(
                    path: file.url.path, expected: Self.size, actual: Self.size + 1)
            ) {
                try ChunkVerifiedWeightFile(url: file.url, chunks: measured.chunks)
            }
        }

        @Test func measuringASourceMatchesMeasuringItsFile() throws {
            let file = try PatternFile(size: Self.size)
            let measured = try WeightFileChunkDigests.measure(
                fileAt: file.url, chunkSize: Self.chunkSize)
            let reader = try ChunkVerifiedWeightFile(url: file.url, chunks: measured.chunks)
            let again = try WeightFileChunkDigests.measure(
                source: reader, chunkSize: Self.chunkSize)
            #expect(again.chunks == measured.chunks && again.sha256 == measured.sha256)
        }

        @Test func blockDigestsCoverTheRequestedRangesAndCheckCopies() throws {
            // Three chunks and a short tail; ranges inside the first chunk and
            // running to the end of the file.
            let size = 3 * WeightFileChunkDigests.defaultChunkSize + 1000
            let file = try PatternFile(size: size)
            let block = WeightFileBlockDigests.defaultBlockSize
            let ranges = [5000 ..< 40000, 2_100_000 ..< size, 30000 ..< 50000]
            let measured = try ChunkVerifiedWeightFile.measuring(url: file.url, blockRanges: ranges)
            #expect(measured.sha256 == SHA256.hash(data: file.bytes))
            let blocks = measured.file.chunkDigests.blocks
            for range in ranges { #expect(blocks.covers(range)) }
            // The first and last ranges overlap, so they share one run of blocks.
            let first = 5000 / block * block
            #expect(blocks.covers(first ..< first + 10))
            #expect(!blocks.covers(first - 10 ..< first))
            #expect(!blocks.covers(1_000_000 ..< 1_000_010))
            #expect(!blocks.covers(40000 ..< 70000))
            #expect(
                blocks.blockCount
                    == (49_999 / block - 5000 / block + 1)
                    + ((size - 1) / block - 2_100_000 / block + 1))
            for index in [5000 / block, 49_999 / block, 2_100_000 / block, (size - 1) / block] {
                let bytes = blocks.byteRange(ofBlock: index)
                file.bytes[bytes].withUnsafeBytes { #expect(blocks.matches(block: index, $0)) }
            }

            func copy(_ range: Range<Int>, through verified: WeightFileVerifiedBlock) throws -> Data
            {
                // A mapping keeps the bytes it was made with, so map for each copy.
                let mapped = try Data(contentsOf: file.url, options: .alwaysMapped)
                var out = Data(count: range.count)
                try mapped.withUnsafeBytes { source in
                    try out.withUnsafeMutableBytes { destination in
                        try blocks.copy(
                            range, from: source.baseAddress!, to: destination.baseAddress!,
                            through: verified, path: file.url.path)
                    }
                }
                return out
            }
            // Across a block boundary, and the file's short last block.
            #expect(
                try copy(16000 ..< 17000, through: WeightFileVerifiedBlock())
                    == file.bytes[16000 ..< 17000])
            #expect(
                try copy(size - 300 ..< size, through: WeightFileVerifiedBlock())
                    == file.bytes[(size - 300)...])

            try file.flip(at: 33000)
            let changed = 33000 / block
            #expect(throws: WeightFileReadError.blockMismatch(path: file.url.path, block: changed))
            {
                _ = try copy(32800 ..< 32900, through: WeightFileVerifiedBlock())
            }
            #expect(
                try copy(5000 ..< 6000, through: WeightFileVerifiedBlock())
                    == file.bytes[5000 ..< 6000])
        }

        @Test func contentsWithoutASourceAreTheRegularFilesBytes() throws {
            let file = try PatternFile(size: 5000)
            let link = file.url.appendingPathExtension("link")
            let empty = file.url.appendingPathExtension("empty")
            defer {
                try? FileManager.default.removeItem(at: link)
                try? FileManager.default.removeItem(at: empty)
            }
            try FileManager.default.createSymbolicLink(at: link, withDestinationURL: file.url)
            try Data().write(to: empty)
            #expect(try weightFileContents(of: file.url) == file.bytes)
            #expect(try weightFileContents(of: link) == file.bytes)
            #expect(try weightFileContents(of: empty).isEmpty)
            #expect(try regularFileContents(of: file.url, maximumBytes: 5000) == file.bytes)
            #expect(throws: CocoaError.self) {
                try regularFileContents(of: file.url, maximumBytes: 4999)
            }
        }

        /// Model factories show this error to users.
        @Test func aMissingFileThrowsTheErrorFoundationThrows() throws {
            let missing = FileManager.default.temporaryDirectory.appendingPathComponent(
                "missing-\(UUID())/config.json")
            func error(_ read: (URL) throws -> Data) -> NSError? {
                do { _ = try read(missing) } catch { return error as NSError }
                return nil
            }
            let expected = try #require(error { try Data(contentsOf: $0) })
            let actual = try #require(error(weightFileContents(of:)))
            #expect(actual.domain == expected.domain && actual.code == expected.code)
            #expect(actual.localizedDescription == expected.localizedDescription)
        }

        @Test func aProtectedFileThrowsTheErrorFoundationThrows() throws {
            let file = try PatternFile(size: 10)
            #expect(chmod(file.url.path, 0) == 0)
            defer { chmod(file.url.path, 0o600) }
            func error(_ read: (URL) throws -> Data) -> NSError? {
                do { _ = try read(file.url) } catch { return error as NSError }
                return nil
            }
            let expected = try #require(error { try Data(contentsOf: $0) })
            // A privacy denial (EPERM) cannot be made in a test; Foundation reports it like EACCES.
            let denied = try #require(foundationReadError(for: file.url, errno: EPERM)) as NSError
            for actual in [try #require(error(weightFileContents(of:))), denied] {
                #expect(actual.domain == expected.domain && actual.code == expected.code)
                #expect(actual.localizedDescription == expected.localizedDescription)
            }
            #expect(foundationReadError(for: file.url, errno: EIO) == nil)
        }

        /// Opening a FIFO for reading waits for a writer.
        @Test(.timeLimit(.minutes(1))) func aFIFOInAFilesPlaceIsRefusedWithoutWaiting() throws {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(
                "weight-fifo-\(UUID())")
            #expect(mkfifo(url.path, 0o600) == 0)
            defer { try? FileManager.default.removeItem(at: url) }
            // An earlier failure's errno must not become this one's reason.
            #expect(open(url.path + "-missing", O_RDONLY) == -1)
            #expect(throws: WeightFileReadError.unreadable(path: url.path, errno: EINVAL)) {
                try weightFileContents(of: url)
            }
        }

        @Test func contentsAreReadThroughAnInstalledSource() throws {
            let file = try PatternFile(size: Self.size)
            let measured = try WeightFileChunkDigests.measure(
                fileAt: file.url, chunkSize: Self.chunkSize)
            let reader = try ChunkVerifiedWeightFile(url: file.url, chunks: measured.chunks)
            let path = file.url.path
            WeightFileSources.setOpener { $0.path == path ? reader : nil }
            defer { WeightFileSources.setOpener(nil) }
            #expect(try weightFileContents(of: file.url) == file.bytes)
            try file.flip(at: 9)
            #expect(throws: WeightFileReadError.chunkMismatch(path: path, chunk: 0)) {
                try weightFileContents(of: file.url)
            }
        }

        @Test func tokenizerAndTemplateFilesAreReadThroughAnInstalledSource() throws {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("metadata-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let served = [
                "tokenizer_config.json": Data(
                    #"{"processor_class":"DiffusionGemma4Processor","tokenizer_class":"GemmaTokenizer"}"#
                        .utf8),
                "chat_template.jinja": Data("{{ served }}".utf8),
                "tokenizer.json": Data(#"{"served":true}"#.utf8),
            ]
            for name in served.keys {
                try Data("on disk".utf8).write(to: directory.appendingPathComponent(name))
            }
            let root = directory.path
            WeightFileSources.setOpener { url in
                guard url.deletingLastPathComponent().path == root else { return nil }
                return served[url.lastPathComponent].map(BytesSource.init)
            }
            defer { WeightFileSources.setOpener(nil) }

            let inputs = try #require(
                try DiffusionGemmaTokenizerConfiguration.load(from: directory))
            #expect(
                try inputs.configurationDictionary()["chat_template"] as? String == "{{ served }}")
            #expect(try inputs.dataDictionary()["served"] as? Bool == true)
            #expect(
                TokenizerToolCallConfiguration(directory: directory).chatTemplate == "{{ served }}")
        }

        /// Fixed bytes, as a verified snapshot serves what it verified.
        private final class BytesSource: WeightFileSource {
            let bytes: Data
            init(_ bytes: Data) { self.bytes = bytes }
            var byteCount: Int { bytes.count }
            func read(into buffer: UnsafeMutableRawBufferPointer, at offset: Int) throws {
                bytes.withUnsafeBytes {
                    buffer.copyMemory(
                        from: UnsafeRawBufferPointer(rebasing: $0[offset ..< offset + buffer.count])
                    )
                }
            }
        }
    }
}
