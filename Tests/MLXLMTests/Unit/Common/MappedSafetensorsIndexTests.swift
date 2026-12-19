import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// Pure header/range/fingerprint tests for the default-off
    /// DARKBLOOM_MMAP_WEIGHTS safetensors path. No MLX array or GPU is used.
    @Suite
    struct MappedSafetensorsIndexTests {
        private func fileData(header: [String: Any], payload: Data) -> Data {
            let headerData = try! JSONSerialization.data(withJSONObject: header)
            var data = Data()
            var length = UInt64(headerData.count).littleEndian
            withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
            data.append(headerData)
            data.append(payload)
            return data
        }

        private func parse(header: [String: Any], payload: Data) throws -> MappedSafetensorsIndex {
            let data = fileData(header: header, payload: payload)
            let headerLength = Int(
                data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }.littleEndian)
            let headerData = data.subdata(in: 8 ..< 8 + headerLength)
            return try MappedSafetensorsIndex.parse(headerJSON: headerData, fileSize: data.count)
        }

        @Test func parsesDtypesShapesOffsetsAndMetadata() throws {
            let payload = Data((0 ..< 32).map { UInt8($0) })
            let header: [String: Any] = [
                "__metadata__": ["format": "pt", "source": "unit"],
                "a.weight": [
                    "dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12],
                ],
                "b.weight": ["dtype": "F32", "shape": [2], "data_offsets": [12, 20]],
                "c.fp8": ["dtype": "F8_E4M3", "shape": [4], "data_offsets": [20, 24]],
                "d.scalar": ["dtype": "I64", "shape": [Int](), "data_offsets": [24, 32]],
            ]
            let index = try parse(header: header, payload: payload)
            #expect(index.metadata == ["format": "pt", "source": "unit"])
            #expect(index.tensors.map(\.name) == ["a.weight", "b.weight", "c.fp8", "d.scalar"])
            let a = try #require(index.tensorByName["a.weight"])
            #expect(a.dtype == .BF16)
            #expect(a.dtype.byteSize == 2)
            #expect(a.shape == [2, 3])
            #expect(a.dataOffset == 0)
            #expect(a.byteCount == 12)
            #expect(a.isZeroCopyAligned)
            let d = try #require(index.tensorByName["d.scalar"])
            #expect(d.shape == [])
            #expect(d.byteCount == 8)
            #expect(index.tensorByName["c.fp8"]?.dtype.mlxDType == .uint8)
            #expect(index.dataStart == index.headerLength + 8)
            #expect(index.fileSize == index.dataStart + payload.count)
        }

        @Test func pageAlignedRangesCoverOnlyReadTensors() throws {
            // 4 pages of payload with a large excluded tensor in the middle.
            let page = 16
            let payload = Data((0 ..< 64).map { UInt8($0) })
            let header: [String: Any] = [
                "first": ["dtype": "U8", "shape": [4], "data_offsets": [0, 4]],
                "excluded.big": ["dtype": "U8", "shape": [40], "data_offsets": [4, 44]],
                "last": ["dtype": "U8", "shape": [4], "data_offsets": [44, 48]],
            ]
            let index = try parse(header: header, payload: payload)
            let read = index.tensors.filter { $0.name != "excluded.big" }
            let ranges = index.pageAlignedRanges(for: read, pageSize: page)
            #expect(ranges.count == 2)
            for range in ranges {
                #expect(range.fileOffset % page == 0)
                #expect(range.length % page == 0)
                #expect(range.length > 0)
                for tensor in range.tensors {
                    let offset = range.offsetInRange(of: tensor, dataStart: index.dataStart)
                    #expect(offset >= 0)
                    #expect(offset + tensor.byteCount <= range.length)
                }
            }
            let covered = ranges.flatMap { $0.tensors.map(\.name) }.sorted()
            #expect(covered == ["first", "last"])
            // The excluded 40-byte tensor must not be mapped.
            let totalLength = ranges.reduce(0) { $0 + $1.length }
            #expect(totalLength < 64 + 2 * page)
        }

        @Test func adjacentReadTensorsMergeIntoOneRange() throws {
            let payload = Data((0 ..< 40).map { UInt8($0) })
            let header: [String: Any] = [
                "a": ["dtype": "U8", "shape": [10], "data_offsets": [0, 10]],
                "b": ["dtype": "U8", "shape": [10], "data_offsets": [10, 20]],
                "c": ["dtype": "U8", "shape": [10], "data_offsets": [20, 30]],
            ]
            let index = try parse(header: header, payload: payload)
            let ranges = index.pageAlignedRanges(for: index.tensors, pageSize: 16)
            #expect(ranges.count == 1)
            #expect(ranges[0].length % 16 == 0)
            #expect(ranges[0].tensors.map(\.name) == ["a", "b", "c"])
        }

        @Test func rangeBytesMatchPayload() throws {
            let page = 16
            let payload = Data((0 ..< 48).map { UInt8(truncatingIfNeeded: $0 &* 7) })
            let header: [String: Any] = [
                "a": ["dtype": "U8", "shape": [5], "data_offsets": [0, 5]],
                "b": ["dtype": "BF16", "shape": [3], "data_offsets": [5, 11]],
                "c": ["dtype": "U8", "shape": [7], "data_offsets": [11, 18]],
            ]
            let index = try parse(header: header, payload: payload)
            let data = fileData(header: header, payload: payload)
            for range in index.pageAlignedRanges(for: index.tensors, pageSize: page) {
                for tensor in range.tensors {
                    let absolute = tensor.absoluteOffset(dataStart: index.dataStart)
                    let offset = range.offsetInRange(of: tensor, dataStart: index.dataStart)
                    let fileStart = range.fileOffset + offset
                    #expect(fileStart == absolute)
                    let fileBytes = data.subdata(in: fileStart ..< fileStart + tensor.byteCount)
                    let payloadBytes = payload.subdata(
                        in: tensor.dataOffset ..< tensor.dataOffset + tensor.byteCount)
                    #expect(fileBytes == payloadBytes)
                }
            }
        }

        @Test func emptyTensorIsRecordedButExcludedFromRanges() throws {
            let header: [String: Any] = [
                "empty": ["dtype": "F32", "shape": [0], "data_offsets": [0, 0]],
                "full": ["dtype": "F32", "shape": [1], "data_offsets": [0, 4]],
            ]
            let index = try parse(header: header, payload: Data([1, 2, 3, 4]))
            #expect(index.tensorByName["empty"]?.byteCount == 0)
            let ranges = index.pageAlignedRanges(for: index.tensors, pageSize: 16)
            #expect(ranges.flatMap { $0.tensors.map(\.name) } == ["full"])
        }

        @Test func misalignedTensorIsMarkedNotZeroCopyCandidate() throws {
            let header: [String: Any] = [
                "odd": ["dtype": "U8", "shape": [1], "data_offsets": [0, 1]],
                "bf16": ["dtype": "BF16", "shape": [1], "data_offsets": [1, 3]],
            ]
            let index = try parse(header: header, payload: Data([1, 2, 3]))
            #expect(index.tensorByName["odd"]?.isZeroCopyAligned == true)
            #expect(index.tensorByName["bf16"]?.isZeroCopyAligned == false)
        }

        @Test func rejectsMalformedHeadersAndUnsupportedDtypes() throws {
            func expectError(
                _ name: String, _ header: [String: Any], payload: Data,
                _ check: (MappedSafetensorsError) -> Bool
            ) {
                do {
                    _ = try parse(header: header, payload: payload)
                    Issue.record("expected \(name) to fail")
                } catch let error as MappedSafetensorsError {
                    #expect(check(error), "\(name): \(error)")
                } catch {
                    Issue.record("\(name): unexpected error \(error)")
                }
            }
            expectError(
                "unsupported dtype",
                ["a": ["dtype": "Q4", "shape": [1], "data_offsets": [0, 1]]],
                payload: Data([0])
            ) { $0 == .unsupportedDType("Q4") }
            expectError(
                "byte span mismatch",
                ["a": ["dtype": "BF16", "shape": [2], "data_offsets": [0, 3]]],
                payload: Data([0, 0, 0])
            ) { if case .malformedHeader = $0 { return true } else { return false } }
            expectError(
                "out of bounds",
                ["a": ["dtype": "U8", "shape": [4], "data_offsets": [0, 4]]],
                payload: Data([0, 0])
            ) { if case .outOfBounds = $0 { return true } else { return false } }
            expectError(
                "reversed offsets",
                ["a": ["dtype": "U8", "shape": [1], "data_offsets": [2, 1]]],
                payload: Data([0, 0, 0])
            ) { if case .malformedHeader = $0 { return true } else { return false } }
            expectError(
                "non-string metadata",
                [
                    "__metadata__": ["n": 4],
                    "a": ["dtype": "U8", "shape": [1], "data_offsets": [0, 1]],
                ],
                payload: Data([0])
            ) { if case .malformedHeader = $0 { return true } else { return false } }
            expectError(
                "negative shape",
                ["a": ["dtype": "U8", "shape": [-1], "data_offsets": [0, 0]]],
                payload: Data()
            ) { if case .malformedHeader = $0 { return true } else { return false } }
            expectError(
                "missing dtype",
                ["a": ["shape": [1], "data_offsets": [0, 1]]],
                payload: Data([0])
            ) { if case .malformedHeader = $0 { return true } else { return false } }

            let invalidJSON = Data("not json".utf8)
            #expect(throws: MappedSafetensorsError.self) {
                _ = try MappedSafetensorsIndex.parse(headerJSON: invalidJSON, fileSize: 100)
            }
            let notObject = Data("[1,2]".utf8)
            #expect(throws: MappedSafetensorsError.self) {
                _ = try MappedSafetensorsIndex.parse(headerJSON: notObject, fileSize: 100)
            }
        }

        @Test func rejectsShortOrInvalidFileHeaderLength() throws {
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("mapped-index-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: dir) }
            let short = dir.appendingPathComponent("short.safetensors")
            try Data([1, 2, 3]).write(to: short)
            #expect(throws: MappedSafetensorsError.self) {
                _ = try MappedSafetensorsIndex.parse(fileURL: short)
            }
            let zeroLength = dir.appendingPathComponent("zero.safetensors")
            try Data(repeating: 0, count: 16).write(to: zeroLength)
            #expect(throws: MappedSafetensorsError.self) {
                _ = try MappedSafetensorsIndex.parse(fileURL: zeroLength)
            }
            let valid = dir.appendingPathComponent("valid.safetensors")
            let header: [String: Any] = [
                "a": ["dtype": "F32", "shape": [2], "data_offsets": [0, 8]]
            ]
            try fileData(header: header, payload: Data(count: 8)).write(to: valid)
            let parsed = try MappedSafetensorsIndex.parse(fileURL: valid)
            #expect(parsed.tensorByName["a"]?.byteCount == 8)
            #expect(parsed.fileSize == 8 + parsed.headerLength + 8)
        }

        @Test func fingerprintChangesWhenFileIsRewritten() throws {
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("mapped-fp-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: dir) }
            let url = dir.appendingPathComponent("shard.safetensors")
            try Data([1, 2, 3, 4]).write(to: url)
            let first = try MappedFileFingerprint.current(of: url)
            try Data([1, 2, 3, 4, 5]).write(to: url)
            let grown = try MappedFileFingerprint.current(of: url)
            #expect(first != grown)
            #expect(grown.size == 5)
            try FileManager.default.setAttributes(
                [.modificationDate: Date(timeIntervalSinceNow: 60)], ofItemAtPath: url.path)
            let touched = try MappedFileFingerprint.current(of: url)
            #expect(touched != grown)
        }

        @Test func mappedWeightsRequireExplicitOptIn() {
            #expect(!MappedWeightResidency.isEnabled(environment: [:]))
            for value in ["", " ", "0", "false", "no", "off", " FALSE ", "Off\n", "2", "on-ish"] {
                #expect(
                    !MappedWeightResidency.isEnabled(environment: ["DARKBLOOM_MMAP_WEIGHTS": value])
                )
            }
            for value in ["1", "true", "on", " YES "] {
                #expect(
                    MappedWeightResidency.isEnabled(environment: ["DARKBLOOM_MMAP_WEIGHTS": value]))
            }
        }

        @Test func rejectsHugeHeaderLengthWithoutTrapping() throws {
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("mapped-huge-header-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: dir) }
            for raw in [
                UInt64.max, UInt64(1) << 63, UInt64(MappedSafetensorsIndex.maximumHeaderLength),
            ] {
                let url = dir.appendingPathComponent("bad-\(raw).safetensors")
                var data = Data()
                var value = raw.littleEndian
                withUnsafeBytes(of: &value) { data.append(contentsOf: $0) }
                data.append(Data(count: 16))
                try data.write(to: url)
                #expect(throws: MappedSafetensorsError.self) {
                    _ = try MappedSafetensorsIndex.parse(fileURL: url)
                }
            }
        }

        @Test func rejectsJSONBooleanShapeAndOffsets() throws {
            let shapeHeader = try JSONSerialization.data(withJSONObject: [
                "a": ["dtype": "F32", "shape": [true], "data_offsets": [0, 4]]
            ])
            #expect(throws: MappedSafetensorsError.self) {
                _ = try MappedSafetensorsIndex.parse(headerJSON: shapeHeader, fileSize: 100)
            }
            let offsetHeader = try JSONSerialization.data(withJSONObject: [
                "a": ["dtype": "F32", "shape": [1], "data_offsets": [false, true]]
            ])
            #expect(throws: MappedSafetensorsError.self) {
                _ = try MappedSafetensorsIndex.parse(headerJSON: offsetHeader, fileSize: 100)
            }
        }

        @Test func rejectsTensorsBeyondInt32MLXShape() throws {
            let header: [String: Any] = [
                "huge": [
                    "dtype": "U8", "shape": [3_000_000_000], "data_offsets": [0, 3_000_000_000],
                ],
                "ok": [
                    "dtype": "U8", "shape": [4], "data_offsets": [3_000_000_000, 3_000_000_004],
                ],
            ]
            let data = fileData(header: header, payload: Data())
            let headerLength = Int(
                data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }.littleEndian)
            let headerData = data.subdata(in: 8 ..< 8 + headerLength)
            let index = try MappedSafetensorsIndex.parse(
                headerJSON: headerData, fileSize: 8 + headerLength + 3_000_000_004)
            let huge = try #require(index.tensorByName["huge"])
            let ok = try #require(index.tensorByName["ok"])
            #expect(!MappedSafetensorsIndex.fitsMLXShape(huge))
            #expect(MappedSafetensorsIndex.fitsMLXShape(ok))
        }

        @Test func pageAlignedRangesSplitAtMaxRangeBytes() throws {
            let page = 16
            let payload = Data(count: 160)
            let header: [String: Any] = [
                "a": ["dtype": "U8", "shape": [page], "data_offsets": [0, page]],
                "b": ["dtype": "U8", "shape": [page], "data_offsets": [64, 64 + page]],
                "c": ["dtype": "U8", "shape": [page], "data_offsets": [128, 128 + page]],
            ]
            let index = try parse(header: header, payload: payload)
            let ranges = index.pageAlignedRanges(
                for: index.tensors, pageSize: page, maxRangeBytes: 2 * page)
            #expect(ranges.count == 3)
            #expect(ranges.allSatisfy { $0.length <= 2 * page })
            #expect(ranges.flatMap(\.tensors).map(\.name) == ["a", "b", "c"])
        }

        @Test func parsesSymlinkedSafetensorsShard() throws {
            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("mapped-symlink-\(UUID().uuidString)")
            let blobs = root.appendingPathComponent("blobs", isDirectory: true)
            let snapshot = root.appendingPathComponent("snapshots/rev1", isDirectory: true)
            try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }

            let payload = Data((0 ..< 64).map { UInt8(truncatingIfNeeded: $0 &* 3) })
            let header: [String: Any] = [
                "__metadata__": ["format": "pt"],
                "model.embed_tokens.weight": [
                    "dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64],
                ],
            ]
            let data = fileData(header: header, payload: payload)
            let blobURL = blobs.appendingPathComponent(
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
            try data.write(to: blobURL)

            let symlinkURL = snapshot.appendingPathComponent("model.safetensors")
            try FileManager.default.createSymbolicLink(
                atPath: symlinkURL.path,
                withDestinationPath: "../../blobs/\(blobURL.lastPathComponent)")

            let index = try MappedSafetensorsIndex.parse(fileURL: symlinkURL)
            #expect(index.fileSize == data.count)
            #expect(index.tensors.count == 1)
            #expect(index.tensorByName["model.embed_tokens.weight"]?.byteCount == 64)
            #expect(index.metadata["format"] == "pt")
        }
    }
}
