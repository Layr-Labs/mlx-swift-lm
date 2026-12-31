// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLMCommon
import XCTest

@testable import MLXLLM

final class Qwen4ExpSafeTensorMMapTests: XCTestCase {
    func testBF16RowsPreserveEveryBitAcrossReopenAndRepeatedLookups() throws {
        // Include signed zero, infinities and NaN payload bits. SSD lookup
        // transports checkpoint bits; it must not round-trip through Float.
        var words: [UInt16] = [0x0000, 0x8000, 0x3f80, 0x7f80, 0xff80, 0x7fc1]
        let payload = words.withUnsafeMutableBytes { Data($0) }
        let url = try makeSafeTensor(
            entries: [
                "weight": [
                    "dtype": "BF16", "shape": [3, 2], "data_offsets": [0, 12],
                ]
            ], payload: payload)
        let expected: [UInt16] = [0xff80, 0x7fc1, 0x0000, 0x8000, 0xff80, 0x7fc1]
        for _ in 0 ..< 3 {
            let mapped = try Qwen4ExpSafeTensorMMap(url: url)
            XCTAssertEqual(try mapped.rowsUInt16(key: "weight", rows: [2, 0, 2]), expected)
        }
    }

    func testCopiesExactUInt32Rows() throws {
        let url = try makeSafeTensor(
            entries: [
                "weight": [
                    "dtype": "U32",
                    "shape": [2, 2],
                    "data_offsets": [0, 16],
                ]
            ],
            payload: uint32Data([1, 2, 3, 4]))
        let mapped = try Qwen4ExpSafeTensorMMap(url: url)

        XCTAssertEqual(try mapped.rowsUInt32(key: "weight", rows: [1]), [3, 4])
    }

    func testRejectsMalformedTensorEntryAtOpen() throws {
        let url = try makeSafeTensor(
            entries: [
                "weight": [
                    "shape": [1, 1],
                    "data_offsets": [0, 4],
                ]
            ],
            payload: uint32Data([1]))

        XCTAssertThrowsError(try Qwen4ExpSafeTensorMMap(url: url)) { error in
            XCTAssertTrue(String(describing: error).contains("malformed tensor entry weight"))
        }
    }

    func testRejectsHeaderBeyondBoundBeforeJSONParse() throws {
        var raw = UInt64(Qwen4ExpSafeTensorMMap.maxHeaderBytes + 1).littleEndian
        let data = withUnsafeBytes(of: &raw) { Data($0) }
        let url = try writeTemporary(data)

        XCTAssertThrowsError(try Qwen4ExpSafeTensorMMap(url: url)) { error in
            XCTAssertTrue(String(describing: error).contains("header exceeds"))
        }
    }

    func testRejectsTensorByteCountMismatch() throws {
        let url = try makeSafeTensor(
            entries: [
                "weight": [
                    "dtype": "U32",
                    "shape": [2, 2],
                    "data_offsets": [0, 12],
                ]
            ],
            payload: uint32Data([1, 2, 3]))
        let mapped = try Qwen4ExpSafeTensorMMap(url: url)

        XCTAssertThrowsError(try mapped.rowsUInt32(key: "weight", rows: [0])) { error in
            XCTAssertTrue(String(describing: error).contains("byte count"))
        }
    }

    func testRejectsSourceAndDestinationRowsOutOfRange() throws {
        let url = try makeSafeTensor(
            entries: [
                "weight": [
                    "dtype": "U32",
                    "shape": [1, 2],
                    "data_offsets": [0, 8],
                ]
            ],
            payload: uint32Data([1, 2]))
        let mapped = try Qwen4ExpSafeTensorMMap(url: url)
        XCTAssertThrowsError(try mapped.rowsUInt32(key: "weight", rows: [1])) { error in
            XCTAssertTrue(String(describing: error).contains("row 1 out of range"))
        }

        var destination = [UInt32](repeating: 0, count: 2)
        XCTAssertThrowsError(
            try destination.withUnsafeMutableBufferPointer { buffer in
                try mapped.copyIndexedRows(
                    key: "weight",
                    sourceRows: [0],
                    destRows: [1],
                    destinationRowCount: 1,
                    destination: XCTUnwrap(buffer.baseAddress))
            }
        ) { error in
            XCTAssertTrue(String(describing: error).contains("destination row 1 out of range"))
        }
    }

    func testRejectsBooleanTensorDimensions() throws {
        let url = try makeSafeTensor(
            entries: [
                "weight": [
                    "dtype": "U32", "shape": [true, 1], "data_offsets": [0, 4],
                ]
            ], payload: uint32Data([1]))
        XCTAssertThrowsError(try Qwen4ExpSafeTensorMMap(url: url))
    }

    func testRejectsUnrepresentableAndFractionalMetadataWithoutTrapping() throws {
        for invalid in [
            NSNumber(value: UInt64.max), NSNumber(value: UInt64(1) << 63),
            NSNumber(value: -1), NSNumber(value: 0.5),
        ] {
            for dimension in [true, false] {
                let shape: [Any] = dimension ? [invalid, 1] : [1, 1]
                let offsets: [Any] = dimension ? [0, 4] : [0, invalid]
                let url = try makeSafeTensor(
                    entries: [
                        "weight": [
                            "dtype": "U32",
                            "shape": shape, "data_offsets": offsets,
                        ]
                    ], payload: uint32Data([1]))
                XCTAssertThrowsError(try Qwen4ExpSafeTensorMMap(url: url))
            }
        }
    }

    func testRejectsOverflowingRowGeometryBeforeAllocatingOutput() throws {
        let url = try makeSafeTensor(
            entries: [
                "weight": [
                    "dtype": "U32", "shape": [2, Int.max], "data_offsets": [0, 4],
                ]
            ], payload: uint32Data([1]))
        let mapped = try Qwen4ExpSafeTensorMMap(url: url)
        XCTAssertThrowsError(try mapped.rowsUInt32(key: "weight", rows: [0, 1]))
    }

    /// `MADV_RANDOM` at open and `MADV_WILLNEED` per in-range row, both off
    /// with the kill switch; the copied rows never change.
    func testPageAdviceIsCountedAndSwitchable() throws {
        let flag = Qwen4ExpPLEMadvise.envFlag
        XCTAssertTrue(Qwen4ExpPLEMadvise.isEnabled(environment: [:]))
        XCTAssertFalse(Qwen4ExpPLEMadvise.isEnabled(environment: [flag: "0"]))
        XCTAssertFalse(Qwen4ExpPLEMadvise.isEnabled(environment: [flag: "off"]))
        XCTAssertTrue(Qwen4ExpPLEMadvise.isEnabled(environment: [flag: "1"]))
        // Several pages, so the file is a real mapping.
        let url = try makeSafeTensor(
            entries: [
                "weight": ["dtype": "U32", "shape": [8192, 2], "data_offsets": [0, 65_536]]
            ],
            payload: uint32Data((0 ..< 16_384).map { UInt32($0) }))

        let before = Qwen4ExpPLEMadvise.snapshot()
        let advised = try Qwen4ExpSafeTensorMMap(url: url, advise: true)
        XCTAssertEqual(Qwen4ExpPLEMadvise.snapshot().randomMappings, before.randomMappings + 1)
        advised.adviseRows(key: "weight", rows: [3, 0, 8192, -1])
        advised.adviseRows(key: "missing", rows: [0])
        XCTAssertEqual(Qwen4ExpPLEMadvise.snapshot().willNeedRows, before.willNeedRows + 2)
        XCTAssertEqual(try advised.rowsUInt32(key: "weight", rows: [3, 0]), [6, 7, 0, 1])

        let quiet = Qwen4ExpPLEMadvise.snapshot()
        let plain = try Qwen4ExpSafeTensorMMap(url: url, advise: false)
        plain.adviseRows(key: "weight", rows: [3, 0])
        XCTAssertEqual(Qwen4ExpPLEMadvise.snapshot(), quiet)
        XCTAssertEqual(try plain.rowsUInt32(key: "weight", rows: [3, 0]), [6, 7, 0, 1])
    }

    // MARK: Rows checked against the verified read

    private static let tableKey =
        "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shards.0.weight"

    private static let tableRows = 16_384

    /// A 16384 x 20 U32 table (80-byte rows, so some rows cross a block
    /// boundary; 1.25 MiB, so it runs past the header's 1 MiB chunk) after a
    /// small tensor, with an index naming it.
    private func makeTable() throws -> (url: URL, rows: [[UInt32]], tableStart: Int) {
        let rows = (0 ..< Self.tableRows).map { row in (0 ..< 20).map { UInt32(row * 20 + $0) } }
        var payload = uint32Data([7, 7, 7, 7])
        payload.append(uint32Data(rows.flatMap { $0 }))
        let url = try makeSafeTensor(
            entries: [
                "small": ["dtype": "U32", "shape": [4], "data_offsets": [0, 16]],
                Self.tableKey: [
                    "dtype": "U32", "shape": [Self.tableRows, 20],
                    "data_offsets": [16, 16 + Self.tableRows * 80],
                ],
            ], payload: payload)
        let index = [
            "weight_map": [Self.tableKey: "model.safetensors", "small": "model.safetensors"]
        ]
        try JSONSerialization.data(withJSONObject: index).write(
            to: url.deletingLastPathComponent().appendingPathComponent(
                "model.safetensors.index.json"))
        let file = try Data(contentsOf: url)
        return (url, rows, file.count - Self.tableRows * 80)
    }

    /// Rewrites one byte in place, keeping the file's size.
    private func flipByte(_ url: URL, at offset: Int) throws {
        let handle = try FileHandle(forUpdating: url)
        defer { try? handle.close() }
        try handle.seek(toOffset: UInt64(offset))
        let byte = try XCTUnwrap(handle.read(upToCount: 1)).first!
        try handle.seek(toOffset: UInt64(offset))
        try handle.write(contentsOf: Data([byte ^ 0xff]))
    }

    func testTableRangesNameTheTableTensorsOnly() throws {
        let (url, _, tableStart) = try makeTable()
        let ranges = try Qwen4ExpPLETableRanges.byteRanges(
            inSnapshot: url.deletingLastPathComponent())
        XCTAssertEqual(
            ranges, ["model.safetensors": [tableStart ..< tableStart + Self.tableRows * 80]])
        XCTAssertEqual(
            try Qwen4ExpPLETableRanges.byteRanges(
                inSnapshot: FileManager.default.temporaryDirectory.appendingPathComponent(
                    UUID().uuidString)), [:])
    }

    /// Opening a FIFO for reading waits for a writer, so an index replaced by one must be
    /// refused at open.
    func testAFIFOInTheIndexesPlaceIsRefusedWithoutWaiting() throws {
        let (url, _, _) = try makeTable()
        let folder = url.deletingLastPathComponent()
        let index = folder.appendingPathComponent("model.safetensors.index.json")
        try FileManager.default.removeItem(at: index)
        XCTAssertEqual(mkfifo(index.path, 0o600), 0)

        let refused = expectation(description: "the index is refused")
        DispatchQueue.global().async {
            if (try? Qwen4ExpPLETableRanges.byteRanges(inSnapshot: folder)) == nil {
                refused.fulfill()
            }
        }
        let result = XCTWaiter.wait(for: [refused], timeout: 10)
        if result != .completed {
            // Free a reader still waiting on the FIFO.
            let writer = open(index.path, O_WRONLY | O_NONBLOCK)
            if writer >= 0 { close(writer) }
        }
        XCTAssertEqual(result, .completed)
    }

    func testRowsAreCheckedAgainstTheVerifiedBlocks() throws {
        let (url, rows, tableStart) = try makeTable()
        let ranges = try Qwen4ExpPLETableRanges.byteRanges(
            inSnapshot: url.deletingLastPathComponent())
        let verified = try ChunkVerifiedWeightFile.measuring(
            url: url, blockRanges: ranges["model.safetensors"] ?? [])
        XCTAssertTrue(
            verified.file.chunkDigests.blocks.covers(
                tableStart ..< tableStart + Self.tableRows * 80))
        let mapped = try Qwen4ExpSafeTensorMMap(url: url, advise: false, source: verified.file)
        // Row 204 crosses the first block boundary of the file.
        let wanted = [204, 0, 16_383, 300, 204]
        XCTAssertEqual(
            try mapped.rowsUInt32(key: Self.tableKey, rows: wanted), wanted.flatMap { rows[$0] })

        // One byte of row 15000 (past the header's chunk), changed in place after the
        // verified read and before the table is mapped: a mapping keeps the bytes it
        // was made with, so the change reaches only a later mapping.
        try flipByte(url, at: tableStart + 15_000 * 80 + 3)
        let remapped = try Qwen4ExpSafeTensorMMap(url: url, advise: false, source: verified.file)
        let block = (tableStart + 15_000 * 80) / WeightFileBlockDigests.defaultBlockSize
        XCTAssertThrowsError(try remapped.rowsUInt32(key: Self.tableKey, rows: [0, 15_000])) {
            error in
            XCTAssertEqual(
                error as? WeightFileReadError, .blockMismatch(path: url.path, block: block))
        }
        // Rows in other blocks still read as verified.
        XCTAssertEqual(
            try remapped.rowsUInt32(key: Self.tableKey, rows: [16_383]), rows[16_383])
    }

    func testRowsWithoutBlockDigestsAreReadThroughTheSource() throws {
        let (url, rows, tableStart) = try makeTable()
        let verified = try ChunkVerifiedWeightFile.measuring(url: url)
        let mapped = try Qwen4ExpSafeTensorMMap(url: url, advise: false, source: verified.file)
        XCTAssertEqual(try mapped.rowsUInt32(key: Self.tableKey, rows: [5]), rows[5])
        try flipByte(url, at: tableStart + 900 * 80)
        verified.file.releaseUntilNextRead()
        XCTAssertThrowsError(try mapped.rowsUInt32(key: Self.tableKey, rows: [900])) { error in
            XCTAssertEqual(error as? WeightFileReadError, .chunkMismatch(path: url.path, chunk: 0))
        }
    }

    func testAFileThatIsNotTheVerifiedSizeIsRefused() throws {
        let (url, _, _) = try makeTable()
        let verified = try ChunkVerifiedWeightFile.measuring(url: url)
        let handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data([0]))
        try handle.close()
        XCTAssertThrowsError(
            try Qwen4ExpSafeTensorMMap(url: url, advise: false, source: verified.file)
        ) { error in
            XCTAssertTrue(String(describing: error).contains("not the size that was verified"))
        }
    }

    /// The table's folder replaced, after the verified read, by a link to a copy with one
    /// table byte changed: the path no longer names the verified file, so it is not mapped.
    func testATableWhoseFolderWasReplacedAfterTheVerifiedReadIsNotMapped() throws {
        let (url, _, tableStart) = try makeTable()
        let ranges = try Qwen4ExpPLETableRanges.byteRanges(
            inSnapshot: url.deletingLastPathComponent())
        let verified = try ChunkVerifiedWeightFile.measuring(
            url: url, blockRanges: ranges["model.safetensors"] ?? [])
        let folder = url.deletingLastPathComponent()
        let aside = folder.appendingPathExtension("verified")
        let other = folder.appendingPathExtension("other")
        addTeardownBlock {
            try? FileManager.default.removeItem(at: aside)
            try? FileManager.default.removeItem(at: other)
        }
        try FileManager.default.copyItem(at: folder, to: other)
        try flipByte(other.appendingPathComponent("model.safetensors"), at: tableStart + 7)
        try FileManager.default.moveItem(at: folder, to: aside)
        try FileManager.default.createSymbolicLink(at: folder, withDestinationURL: other)

        XCTAssertThrowsError(
            try Qwen4ExpSafeTensorMMap(url: url, advise: false, source: verified.file)
        ) { error in
            XCTAssertTrue(
                String(describing: error).contains("not the file that was verified"), "\(error)")
        }
        // Without a verified source the path is mapped as before.
        XCTAssertNoThrow(try Qwen4ExpSafeTensorMMap(url: url, advise: false, source: nil))
    }

    private func makeSafeTensor(
        entries: [String: Any],
        payload: Data
    ) throws -> URL {
        let header = try JSONSerialization.data(withJSONObject: entries, options: [.sortedKeys])
        var headerSize = UInt64(header.count).littleEndian
        var data = withUnsafeBytes(of: &headerSize) { Data($0) }
        data.append(header)
        data.append(payload)
        return try writeTemporary(data)
    }

    private func uint32Data(_ values: [UInt32]) -> Data {
        var littleEndian = values.map(\.littleEndian)
        return littleEndian.withUnsafeMutableBytes { Data($0) }
    }

    private func writeTemporary(_ data: Data) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-ple-mmap-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("model.safetensors")
        try data.write(to: url)
        addTeardownBlock {
            try? FileManager.default.removeItem(at: directory)
        }
        return url
    }
}
