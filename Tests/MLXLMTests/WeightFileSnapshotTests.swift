// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import XCTest
import os

@testable import MLXLLM
@testable import MLXLMCommon

private final class LayerModel: Module, BaseLanguageModel {
    @ModuleInfo(key: "layer") var layer = Linear(2, 2, bias: false)
}

/// The bytes a source serves, and how many reads it served.
final class SnapshotBytesSource: WeightFileSource, @unchecked Sendable {
    let bytes: Data
    private let lock = NSLock()
    private var count = 0
    init(_ bytes: Data) { self.bytes = bytes }
    var byteCount: Int { bytes.count }
    var reads: Int { lock.withLock { count } }
    func read(into buffer: UnsafeMutableRawBufferPointer, at offset: Int) throws {
        lock.withLock { count += 1 }
        bytes.withUnsafeBytes {
            buffer.copyMemory(
                from: UnsafeRawBufferPointer(rebasing: $0[offset ..< offset + buffer.count]))
        }
    }
}

struct UnverifiedSnapshotFile: Error { let name: String }

/// A directory's files as a verifying process measured them: each regular file directly in
/// it (a link counts as the file it names), read once when the snapshot is made.
final class MeasuredWeightFileSnapshot: WeightFileSnapshot, @unchecked Sendable {
    let directory: URL
    let sources: [String: SnapshotBytesSource]
    /// Names whose source throws, as a verified file that can no longer be read does.
    var unreadable: Set<String> = []

    init(measuring directory: URL) throws {
        self.directory = directory
        var sources: [String: SnapshotBytesSource] = [:]
        for name in try FileManager.default.contentsOfDirectory(atPath: directory.path) {
            let url = directory.appendingPathComponent(name)
            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
                !isDirectory.boolValue
            else { continue }
            sources[name] = SnapshotBytesSource(try Data(contentsOf: url))
        }
        self.sources = sources
    }

    var fileNames: Set<String> { Set(sources.keys) }

    func source(named name: String) throws -> any WeightFileSource {
        guard let source = sources[name], !unreadable.contains(name) else {
            throw UnverifiedSnapshotFile(name: name)
        }
        return source
    }

    /// The resolver a verifying process installs: this snapshot for its directory only.
    func install() {
        let path = directory.path
        WeightFileSnapshots.setResolver { [self] in $0.path == path ? self : nil }
    }
}

/// A model folder with a `snapshots` folder whose `revision` folder a load reads.
private struct ModelFolders: Sendable {
    let root: URL
    let snapshots: URL
    let directory: URL

    init() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("WeightFileSnapshotTests-\(UUID().uuidString)")
        snapshots = root.appendingPathComponent("model/snapshots")
        directory = snapshots.appendingPathComponent("revision")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    func remove() { try? FileManager.default.removeItem(at: root) }

    func writeLayer(_ values: [Float], to name: String, in folder: URL? = nil) throws {
        try save(
            arrays: ["layer.weight": MLXArray(values, [2, 2])],
            url: (folder ?? directory).appendingPathComponent(name))
    }

    func writeIndex(naming file: String, in folder: URL? = nil) throws {
        try JSONSerialization.data(withJSONObject: ["weight_map": ["layer.weight": file]])
            .write(to: (folder ?? directory).appendingPathComponent("model.safetensors.index.json"))
    }

    /// Moves the `snapshots` folder aside and leaves a link to another whose `revision`
    /// folder holds `replaced` in `weightFile`, with an index naming it when `indexed`.
    func replaceParentFolder(weightFile: String, indexed: Bool) throws {
        let other = root.appendingPathComponent("other/snapshots/revision")
        try FileManager.default.createDirectory(at: other, withIntermediateDirectories: true)
        try writeLayer(replaced, to: weightFile, in: other)
        if indexed { try writeIndex(naming: weightFile, in: other) }
        try FileManager.default.moveItem(
            at: snapshots, to: root.appendingPathComponent("model/snapshots.verified"))
        try FileManager.default.createSymbolicLink(
            at: snapshots, withDestinationURL: other.deletingLastPathComponent())
    }

    /// The layer a load of the revision folder gives the model.
    func loadedLayer() throws -> [Float] {
        let model = LayerModel()
        try loadWeights(modelDirectory: directory, model: model)
        return model.layer.weight.asArray(Float.self)
    }
}

private let verified: [Float] = [1, 2, 3, 4]
private let replaced: [Float] = [5, 6, 7, 8]

final class WeightFileSnapshotTests: XCTestCase {
    private var folders: ModelFolders!

    override func setUpWithError() throws {
        folders = try ModelFolders()
    }

    override func tearDownWithError() throws {
        WeightFileSnapshots.setResolver(nil)
        WeightFileSources.setOpener(nil)
        folders.remove()
    }

    // MARK: - Shard choice

    /// A load of a verified directory names the files it read through their verified sources,
    /// and the bytes a file holds by then do not reach the model.
    func testALoadReportsTheFilesItReadThroughVerifiedSources() throws {
        let folders = try ModelFolders()
        defer { folders.remove() }
        try folders.writeLayer([1, 2, 3, 4], to: "model.safetensors")
        let reported = OSAllocatedUnfairLock(initialState: [[String]]())
        func load() throws -> [Float] {
            let model = LayerModel()
            try WeightLoadObserver.$current.withValue(
                WeightLoadObserver(didReadWeights: { files in
                    reported.withLock { $0.append(files.map(\.lastPathComponent)) }
                })
            ) { try loadWeights(modelDirectory: folders.directory, model: model) }
            return model.layer.weight.asArray(Float.self)
        }

        try MeasuredWeightFileSnapshot(measuring: folders.directory).install()
        try folders.writeLayer([5, 6, 7, 8], to: "model.safetensors")
        XCTAssertEqual(try load(), [1, 2, 3, 4])
        XCTAssertEqual(reported.withLock { $0 }, [["model.safetensors"]])

        WeightFileSnapshots.setResolver(nil)
        XCTAssertEqual(try load(), [5, 6, 7, 8])
        XCTAssertEqual(reported.withLock { $0 }, [["model.safetensors"], []])
    }

    func testOnlyFilesWithoutAVerifiedSourceGetTheReadAheadHint() throws {
        final class Source: WeightFileSource {
            let byteCount = 0
            func read(into buffer: UnsafeMutableRawBufferPointer, at offset: Int) throws {}
        }
        let plain = URL(fileURLWithPath: "/plain")
        let verified = URL(fileURLWithPath: "/verified")
        let files = [
            CheckpointFile(url: plain), CheckpointFile(url: verified, source: Source()),
        ]
        XCTAssertEqual(shardsToPrefetch(files, environment: [:]), [plain])
        let key = "DARKBLOOM_FAST_WEIGHT_READ"
        XCTAssertEqual(shardsToPrefetch(files, environment: [key: "1"]), [plain])
        XCTAssertEqual(shardsToPrefetch(files, environment: [key: "0"]), [plain, verified])
    }

    func testAParentFolderReplacedAfterVerificationLeavesTheVerifiedWeights() throws {
        for (verifiedIndex, replacement, replacementIndex) in [
            (false, "model.safetensors", false),
            (true, "model.safetensors", false),
            (false, "model-00001-of-00001.safetensors", false),
            (true, "model-00001-of-00001.safetensors", true),
            (false, "model-00001-of-00001.safetensors", true),
        ] {
            let folders = try ModelFolders()
            defer { folders.remove() }
            try folders.writeLayer(verified, to: "model.safetensors")
            if verifiedIndex { try folders.writeIndex(naming: "model.safetensors") }
            let snapshot = try MeasuredWeightFileSnapshot(measuring: folders.directory)
            snapshot.install()
            try folders.replaceParentFolder(weightFile: replacement, indexed: replacementIndex)

            XCTAssertEqual(
                try folders.loadedLayer(), verified,
                "verified index \(verifiedIndex), replaced by \(replacement) index \(replacementIndex)"
            )
            XCTAssertGreaterThan(snapshot.sources["model.safetensors"]!.reads, 0)
        }
    }

    func testAParentFolderReplacedWhileTheLoadResolvesItsSnapshotLeavesTheVerifiedWeights()
        throws
    {
        let folders = self.folders!
        try folders.writeLayer(verified, to: "model.safetensors")
        let snapshot = try MeasuredWeightFileSnapshot(measuring: folders.directory)
        let path = folders.directory.path
        let swaps = LockedCount()
        // The load resolves the snapshot, then the folder changes before it chooses files.
        WeightFileSnapshots.setResolver { url in
            guard url.path == path else { return nil }
            if swaps.increment() == 1 {
                try folders.replaceParentFolder(weightFile: "model.safetensors", indexed: false)
            }
            return snapshot
        }

        XCTAssertEqual(try folders.loadedLayer(), verified)
        XCTAssertEqual(swaps.value, 1)
    }

    func testAVerifiedIndexThatCannotBeReadFailsTheLoad() throws {
        try folders.writeLayer(verified, to: "model.safetensors")
        try folders.writeIndex(naming: "model.safetensors")
        let snapshot = try MeasuredWeightFileSnapshot(measuring: folders.directory)
        snapshot.unreadable = ["model.safetensors.index.json"]
        snapshot.install()

        XCTAssertThrowsError(try folders.loadedLayer()) {
            XCTAssertTrue($0 is UnverifiedSnapshotFile, "\($0)")
        }
    }

    func testAVerifiedFileThatCannotBeReadFailsTheLoad() throws {
        try folders.writeLayer(verified, to: "model.safetensors")
        let snapshot = try MeasuredWeightFileSnapshot(measuring: folders.directory)
        snapshot.unreadable = ["model.safetensors"]
        snapshot.install()

        XCTAssertThrowsError(try folders.loadedLayer()) {
            XCTAssertTrue($0 is UnverifiedSnapshotFile, "\($0)")
        }
    }

    func testFilesAddedAfterVerificationAreNotChosen() throws {
        try folders.writeLayer(verified, to: "weights.safetensors")
        try MeasuredWeightFileSnapshot(measuring: folders.directory).install()
        // A conventional name and an index that would both win over `weights.safetensors`.
        try folders.writeLayer(replaced, to: "model.safetensors")
        try folders.writeIndex(naming: "model.safetensors")

        XCTAssertEqual(try folders.loadedLayer(), verified)
        for selection in [WeightFileSelection.automatic, .allFilesPresent] {
            XCTAssertEqual(
                try checkpointFiles(
                    in: folders.directory, selection: selection,
                    additionalFiles: ["model.safetensors"]
                ).map(\.url.lastPathComponent),
                ["weights.safetensors"])
        }
    }

    func testAnIndexNamingAFileOutsideTheSnapshotFallsBackToItsVerifiedNames() throws {
        try folders.writeLayer(verified, to: "model.safetensors")
        try folders.writeIndex(naming: "../model.safetensors")
        try MeasuredWeightFileSnapshot(measuring: folders.directory).install()

        XCTAssertEqual(
            try checkpointFiles(in: folders.directory).map(\.url.lastPathComponent),
            ["model.safetensors"])
        XCTAssertEqual(try folders.loadedLayer(), verified)
    }

    func testVerifiedFilesAreReadOnlyThroughTheirSources() throws {
        try folders.writeLayer(verified, to: "model.safetensors")
        try MeasuredWeightFileSnapshot(measuring: folders.directory).install()
        let asked = LockedCount()
        WeightFileSources.setOpener { _ in
            asked.increment()
            return nil
        }
        // The same name and size on disk, other bytes.
        try folders.writeLayer(replaced, to: "model.safetensors")

        XCTAssertEqual(try folders.loadedLayer(), verified)
        XCTAssertEqual(asked.value, 0)
    }

    func testSharedBlobLinksLoadWithAndWithoutASnapshot() throws {
        let blobs = folders.root.appendingPathComponent("model/blobs")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        // A blob is named by its digest, without an extension.
        try folders.writeLayer(verified, to: "blob.safetensors", in: blobs)
        try FileManager.default.moveItem(
            at: blobs.appendingPathComponent("blob.safetensors"),
            to: blobs.appendingPathComponent("0123abcd"))
        try FileManager.default.createSymbolicLink(
            atPath: folders.directory.appendingPathComponent("model.safetensors").path,
            withDestinationPath: "../../blobs/0123abcd")

        XCTAssertEqual(try folders.loadedLayer(), verified)
        let snapshot = try MeasuredWeightFileSnapshot(measuring: folders.directory)
        XCTAssertEqual(snapshot.fileNames, ["model.safetensors"])
        snapshot.install()
        XCTAssertEqual(try folders.loadedLayer(), verified)
        XCTAssertGreaterThan(snapshot.sources["model.safetensors"]!.reads, 0)
    }

    /// A FIFO in a verified shard's place after the swap neither blocks the load nor is read.
    func testAFIFOPutInAVerifiedShardsPlaceDoesNotBlockTheLoad() throws {
        try folders.writeLayer(verified, to: "model.safetensors")
        try MeasuredWeightFileSnapshot(measuring: folders.directory).install()
        let other = folders.root.appendingPathComponent("fifo/snapshots/revision")
        try FileManager.default.createDirectory(at: other, withIntermediateDirectories: true)
        XCTAssertEqual(mkfifo(other.appendingPathComponent("model.safetensors").path, 0o600), 0)
        try FileManager.default.moveItem(
            at: folders.snapshots,
            to: folders.root.appendingPathComponent("model/snapshots.verified"))
        try FileManager.default.createSymbolicLink(
            at: folders.snapshots, withDestinationURL: other.deletingLastPathComponent())

        let load = self.folders!
        let result = LockedResult()
        let done = DispatchSemaphore(value: 0)
        DispatchQueue.global().async {
            result.set(Result { try load.loadedLayer() })
            done.signal()
        }
        XCTAssertEqual(done.wait(timeout: .now() + 30), .success, "the load blocked")
        XCTAssertEqual(try result.get()?.get(), verified)
    }

    func testWithoutASnapshotTheDirectoryIsListed() throws {
        try folders.writeLayer(verified, to: "model.safetensors")
        WeightFileSnapshots.setResolver { _ in nil }
        XCTAssertEqual(try checkpointFiles(in: folders.directory).map { $0.source == nil }, [true])
        XCTAssertEqual(try folders.loadedLayer(), verified)

        WeightFileSnapshots.setResolver(nil)
        XCTAssertEqual(try folders.loadedLayer(), verified)
    }

    // MARK: - Loaders that list a directory

    func testStandaloneMTPWeightsComeFromTheVerifiedSnapshot() throws {
        try folders.writeLayer(verified, to: "mtp.safetensors")
        try MeasuredWeightFileSnapshot(measuring: folders.directory).install()
        try folders.replaceParentFolder(weightFile: "other.safetensors", indexed: false)

        let qwen4 = try Qwen4ExpInlineMTPAssistant.loadStandaloneWeights(from: folders.directory)
        let qwen35 = try Qwen35InlineMTPAssistant.loadStandaloneWeights(from: folders.directory)
        for weights in [qwen4, qwen35] {
            XCTAssertEqual(Set(weights.keys), ["layer.weight"])
            XCTAssertEqual(weights["layer.weight"]?.asArray(Float.self), verified)
        }
        XCTAssertEqual(
            try verifiedTopLevelSafetensorFiles(in: folders.directory)?.map(
                \.url.lastPathComponent),
            ["mtp.safetensors"])
        XCTAssertNil(try verifiedTopLevelSafetensorFiles(in: folders.root))
    }

    func testSnapshotRelativeNames() {
        XCTAssertEqual(snapshotRelativeName("model.safetensors"), "model.safetensors")
        XCTAssertEqual(snapshotRelativeName("./sub//a.safetensors"), "sub/a.safetensors")
        XCTAssertNil(snapshotRelativeName("../a.safetensors"))
        XCTAssertNil(snapshotRelativeName("sub/../../a.safetensors"))
        XCTAssertNil(snapshotRelativeName("/a.safetensors"))
        XCTAssertNil(snapshotRelativeName("."))
    }
}

private final class LockedCount: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    var value: Int { lock.withLock { count } }
    @discardableResult func increment() -> Int {
        lock.withLock {
            count += 1
            return count
        }
    }
}

private final class LockedResult: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Result<[Float], any Error>?
    func set(_ result: Result<[Float], any Error>) { lock.withLock { value = result } }
    func get() -> Result<[Float], any Error>? { lock.withLock { value } }
}
