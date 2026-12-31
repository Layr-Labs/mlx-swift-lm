// Copyright © 2026 Eigen Labs.

import CryptoKit
import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite(.serialized) struct KnownWeightFileTests {
        private static let chunkSize = 4096
        // Several reads of whole chunks, and a short last chunk.
        private static let size = 3 * ChunkVerifiedWeightFile.partReadBytes + 5 * chunkSize + 123

        private final class PatternFile {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(
                "known-weight-file-\(UUID())")
            let bytes: Data
            init(_ bytes: Data) throws {
                self.bytes = bytes
                try bytes.write(to: url)
            }
            deinit { try? FileManager.default.removeItem(at: url) }
        }

        /// No chunk is like another.
        private static func pattern(_ size: Int) -> Data {
            Data((0 ..< size).map { UInt8(truncatingIfNeeded: ($0 &* 2_654_435_761) >> 24) })
        }

        private static func flip(_ url: URL, at offset: Int) throws {
            let handle = try FileHandle(forUpdating: url)
            defer { try? handle.close() }
            try handle.seek(toOffset: UInt64(offset))
            let byte = try #require(try handle.read(upToCount: 1)?.first)
            try handle.seek(toOffset: UInt64(offset))
            try handle.write(contentsOf: [byte ^ 1])
        }

        /// The pair as the release tool makes it: one chunk after the other, in plain code.
        private static func known(_ bytes: Data, chunkSize: Int = chunkSize) -> KnownWeightFile {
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

        private func check(_ url: URL, _ known: [KnownWeightFile], cached: Bool = false) throws
            -> ChunkVerifiedWeightFile.PartsCheck
        {
            try ChunkVerifiedWeightFile.checkingParts(
                url: url, known: known, chunkSize: Self.chunkSize, cached: cached)
        }

        private func isDifferent(_ check: ChunkVerifiedWeightFile.PartsCheck) -> Bool {
            if case .different = check { true } else { false }
        }

        private func isUnknown(_ check: ChunkVerifiedWeightFile.PartsCheck) -> Bool {
            if case .unknown = check { true } else { false }
        }

        /// The value of `scripts/weight-file-parts.py` for the same bytes.
        @Test func thePartSumIsTheOneTheReleaseToolGives() {
            let known = Self.known(Data((0 ..< 10_000).map { UInt8($0 % 251) }))
            #expect(
                known.partSum.map { String(format: "%02x", $0) }.joined()
                    == "6f219f68474db8b3add30bc537453bf77de1a7a7a3df2e00399d3fe8d08f60ae")
        }

        @Test(arguments: [1, chunkSize, chunkSize + 1, size], [false, true])
        func aKnownFileMatchesAndReadsLikeAMeasuredOne(size: Int, cached: Bool) throws {
            let file = try PatternFile(Self.pattern(size))
            let measured = try ChunkVerifiedWeightFile.measuring(
                url: file.url, chunkSize: Self.chunkSize)
            let known = Self.known(file.bytes)
            guard
                case .matched(let checked, let match) = try check(
                    file.url, [known], cached: cached)
            else {
                Issue.record("not matched")
                return
            }
            #expect(match == known)
            #expect(match.sha256 == Data(measured.sha256))
            #expect(checked.chunkDigests == measured.file.chunkDigests)
            #expect(checked.measuredFile == measured.file.measuredFile)
            var read = Data(count: size)
            try read.withUnsafeMutableBytes { try checked.read(into: $0, at: 0) }
            #expect(read == file.bytes)
        }

        /// One bit in the first, a middle and the short last chunk.
        @Test(arguments: [0, size / 2, size - 1])
        func oneChangedBitIsDifferent(offset: Int) throws {
            let file = try PatternFile(Self.pattern(Self.size))
            let known = Self.known(file.bytes)
            try Self.flip(file.url, at: offset)
            #expect(isDifferent(try check(file.url, [known])))
        }

        /// Beside each other in one read, and in two reads.
        @Test(arguments: [1, 1 + ChunkVerifiedWeightFile.partReadBytes / chunkSize])
        func twoSwappedChunksAreDifferent(other: Int) throws {
            let bytes = Self.pattern(Self.size)
            func chunk(_ index: Int) -> Range<Int> {
                index * Self.chunkSize ..< (index + 1) * Self.chunkSize
            }
            var swapped = bytes
            swapped.replaceSubrange(chunk(0), with: bytes[chunk(other)])
            swapped.replaceSubrange(chunk(other), with: bytes[chunk(0)])
            #expect(swapped != bytes)
            let file = try PatternFile(swapped)
            #expect(isDifferent(try check(file.url, [Self.known(bytes)])))
        }

        /// Nothing of a file of another length, or listed with another chunk size, is read.
        @Test func anotherLengthOrChunkSizeIsUnknown() throws {
            let bytes = Self.pattern(Self.size)
            let known = Self.known(bytes)
            for other in [bytes.dropLast(), bytes + [0]] {
                let file = try PatternFile(Data(other))
                #expect(isUnknown(try check(file.url, [known])))
            }
            let file = try PatternFile(bytes)
            #expect(isUnknown(try check(file.url, [Self.known(bytes, chunkSize: 8192)])))
            #expect(isUnknown(try check(file.url, [])))
        }

        @Test func aWrongPartSumIsDifferentAndTheRightPairIsFoundBesideIt() throws {
            let file = try PatternFile(Self.pattern(Self.size))
            let known = Self.known(file.bytes)
            var sum = known.partSum
            sum[31] ^= 1
            let wrong = KnownWeightFile(
                sha256: Data(repeating: 9, count: 32), byteCount: known.byteCount,
                chunkSize: known.chunkSize, partSum: sum)
            #expect(isDifferent(try check(file.url, [wrong])))
            guard case .matched(_, let match) = try check(file.url, [wrong, known]) else {
                Issue.record("not matched")
                return
            }
            #expect(match == known)
        }

        /// The length and the chunk size are part of the sum, not only of the lookup.
        @Test func theSumCoversLengthChunkSizeAndOrder() {
            let digests = Data((0 ..< 64).map { UInt8($0) })
            let sums = [
                KnownWeightFile.partSum(byteCount: 8192, chunkSize: 4096, chunkDigests: digests),
                KnownWeightFile.partSum(byteCount: 8191, chunkSize: 4096, chunkDigests: digests),
                KnownWeightFile.partSum(byteCount: 8192, chunkSize: 4097, chunkDigests: digests),
                KnownWeightFile.partSum(
                    byteCount: 8192, chunkSize: 4096,
                    chunkDigests: digests.suffix(32) + digests.prefix(32)),
                KnownWeightFile.partSum(
                    byteCount: 8192, chunkSize: 4096, chunkDigests: digests.prefix(32)),
            ]
            #expect(Set(sums).count == sums.count)
        }

        /// Changed in place during the check: the bytes read no longer are the known file.
        @Test func aFileChangedDuringTheCheckIsDifferent() throws {
            let file = try PatternFile(Self.pattern(Self.size))
            let url = file.url
            let descriptor = try WeightFileDescriptor(url: url)
            let result = try ChunkVerifiedWeightFile.checkingParts(
                descriptor, reopenURL: url, known: [Self.known(file.bytes)],
                chunkSize: Self.chunkSize
            ) { buffer, offset in
                if offset == 0 { try Self.flip(url, at: 17) }
                try descriptor.readFully(into: buffer, at: offset)
            }
            #expect(isDifferent(result))
        }

        /// Changed in place after its bytes were checked: the read that loads it is refused.
        @Test func aFileChangedAfterTheCheckIsRefusedWhenRead() throws {
            let file = try PatternFile(Self.pattern(Self.size))
            guard case .matched(let checked, _) = try check(file.url, [Self.known(file.bytes)])
            else {
                Issue.record("not matched")
                return
            }
            try Self.flip(file.url, at: 2 * Self.chunkSize + 1)
            var read = Data(count: Self.size)
            #expect(throws: WeightFileReadError.chunkMismatch(path: file.url.path, chunk: 2)) {
                try read.withUnsafeMutableBytes { try checked.read(into: $0, at: 0) }
            }
        }

        private struct Refused: Error {}

        @Test func aFailedReadFailsTheCheck() throws {
            let file = try PatternFile(Self.pattern(Self.size))
            let descriptor = try WeightFileDescriptor(url: file.url)
            #expect(throws: Refused.self) {
                try ChunkVerifiedWeightFile.checkingParts(
                    descriptor, reopenURL: file.url, known: [Self.known(file.bytes)],
                    chunkSize: Self.chunkSize
                ) { buffer, offset in
                    if offset > 0 { throw Refused() }
                    try descriptor.readFully(into: buffer, at: offset)
                }
            }
        }
    }
}
