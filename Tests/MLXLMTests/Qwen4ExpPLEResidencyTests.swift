// Copyright © 2026 Eigen Labs Inc.

import Foundation
import XCTest

@testable import MLXLLM

final class Qwen4ExpPLEResidencyTests: XCTestCase {
    private var binding: Qwen4ExpPLETestBinding?

    func testDirectoryScopesWaitAcrossThreads() {
        let entered = DispatchSemaphore(value: 0)
        let finish = DispatchSemaphore(value: 0)
        let finished = DispatchSemaphore(value: 0)
        Thread {
            let other = Qwen4ExpPLETestBinding()
            entered.signal()
            finish.wait()
            other.release()
            other.release()  // release is idempotent, including teardown/deinit
            finished.signal()
        }.start()
        XCTAssertEqual(entered.wait(timeout: .now() + 0.05), .timedOut)
        binding = nil
        XCTAssertEqual(entered.wait(timeout: .now() + 5), .success)
        finish.signal()
        XCTAssertEqual(finished.wait(timeout: .now() + 5), .success)
        binding = Qwen4ExpPLETestBinding()
    }

    func testFactoryLeaseTransfersToModelOwnership() throws {
        guard Qwen4ExpPLEResidency.useMmap else { throw XCTSkip("Requires default mmap policy") }
        let dir = try makeSnapshot(modelType: "qwen4_exp")
        let loader = try XCTUnwrap(
            Qwen4ExpPLEResidency.acquireLoadLease(
                directory: dir, modelType: "qwen4_exp"))
        let model = try XCTUnwrap(Qwen4ExpPLEResidency.retainCurrentDirectory())
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 2)
        loader.release()
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 1)
        XCTAssertEqual(Qwen4ExpPLEResidency.modelDirectory, dir.standardizedFileURL)
        model.release()
        XCTAssertNil(Qwen4ExpPLEResidency.modelDirectory)
    }

    func testFactoryLeaseFailureAndNonQwenLeaveNoBinding() throws {
        guard Qwen4ExpPLEResidency.useMmap else { throw XCTSkip("Requires default mmap policy") }
        let dir = try makeSnapshot(modelType: "qwen4_exp")
        XCTAssertNil(try Qwen4ExpPLEResidency.acquireLoadLease(directory: dir, modelType: "gemma4"))
        enum Failure: Error { case fixture }
        func failedLoad() throws {
            let loader = try Qwen4ExpPLEResidency.acquireLoadLease(
                directory: dir, modelType: "qwen4_exp_text")
            defer { loader?.release() }
            throw Failure.fixture
        }
        XCTAssertThrowsError(try failedLoad())
        XCTAssertNil(Qwen4ExpPLEResidency.modelDirectory)
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
    }

    func testModelLeaseOutlivesLoaderAndDeinitReleasesBinding() throws {
        let dir = try makeSnapshot(modelType: "qwen4_exp")
        XCTAssertTrue(Qwen4ExpPLEResidency.adoptIfQwen4Exp(directory: dir))
        var lease = Qwen4ExpPLEResidency.retainCurrentDirectory()
        XCTAssertNotNil(lease)
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 2)
        Qwen4ExpPLEResidency.release(directory: dir)
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 1)
        XCTAssertEqual(Qwen4ExpPLEResidency.modelDirectory, dir.standardizedFileURL)
        lease = nil
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
        XCTAssertNil(Qwen4ExpPLEResidency.modelDirectory)
    }

    func testExplicitLeaseReleaseCannotReleaseLaterModelsBinding() throws {
        let first = try makeSnapshot(modelType: "qwen4_exp")
        let second = try makeSnapshot(modelType: "qwen4_exp")
        XCTAssertTrue(Qwen4ExpPLEResidency.adoptIfQwen4Exp(directory: first))
        let lease = try XCTUnwrap(Qwen4ExpPLEResidency.retainCurrentDirectory())
        Qwen4ExpPLEResidency.release(directory: first)
        lease.release()
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
        XCTAssertTrue(Qwen4ExpPLEResidency.adoptIfQwen4Exp(directory: second))
        lease.release()
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 1)
        XCTAssertEqual(Qwen4ExpPLEResidency.modelDirectory, second.standardizedFileURL)
        Qwen4ExpPLEResidency.release(directory: second)
    }

    override func setUp() {
        super.setUp()
        binding = Qwen4ExpPLETestBinding()
        Qwen4ExpPLEResidency.reset()
    }

    override func tearDown() {
        Qwen4ExpPLEResidency.reset()
        binding = nil
        super.tearDown()
    }

    func testNonQwen4ConfigDoesNotAdopt() throws {
        let dir = try makeSnapshot(modelType: "gemma4")
        XCTAssertFalse(Qwen4ExpPLEResidency.adoptIfQwen4Exp(directory: dir))
        XCTAssertNil(Qwen4ExpPLEResidency.modelDirectory)
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
    }

    func testQwen4AdoptReleaseClearsProcessRoot() throws {
        let dir = try makeSnapshot(modelType: "qwen4_exp")
        XCTAssertTrue(Qwen4ExpPLEResidency.adoptIfQwen4Exp(directory: dir))
        XCTAssertEqual(
            Qwen4ExpPLEResidency.modelDirectory?.standardizedFileURL,
            dir.standardizedFileURL)
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 1)

        Qwen4ExpPLEResidency.release(directory: dir)
        XCTAssertNil(Qwen4ExpPLEResidency.modelDirectory)
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
    }

    func testRetainCountKeepsRootUntilLastRelease() throws {
        let dir = try makeSnapshot(modelType: "qwen4_exp")
        XCTAssertTrue(Qwen4ExpPLEResidency.adoptIfQwen4Exp(directory: dir))
        XCTAssertTrue(Qwen4ExpPLEResidency.adoptIfQwen4Exp(directory: dir))
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 2)

        Qwen4ExpPLEResidency.release(directory: dir)
        XCTAssertEqual(
            Qwen4ExpPLEResidency.modelDirectory?.standardizedFileURL,
            dir.standardizedFileURL)
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 1)

        Qwen4ExpPLEResidency.release(directory: dir)
        XCTAssertNil(Qwen4ExpPLEResidency.modelDirectory)
    }

    func testLiveTreeIsNotOverwrittenByADifferentQwen4Path() throws {
        let first = try makeSnapshot(modelType: "qwen4_exp")
        let second = try makeSnapshot(modelType: "qwen4_exp")
        XCTAssertTrue(Qwen4ExpPLEResidency.adoptIfQwen4Exp(directory: first))
        XCTAssertFalse(Qwen4ExpPLEResidency.adoptIfQwen4Exp(directory: second))
        XCTAssertEqual(
            Qwen4ExpPLEResidency.modelDirectory?.standardizedFileURL,
            first.standardizedFileURL)

        Qwen4ExpPLEResidency.release(directory: second)
        XCTAssertEqual(
            Qwen4ExpPLEResidency.modelDirectory?.standardizedFileURL,
            first.standardizedFileURL)

        Qwen4ExpPLEResidency.release(directory: first)
        XCTAssertNil(Qwen4ExpPLEResidency.modelDirectory)
    }

    func testProviderLoadSeamRejectsDifferentLiveQwen4Tree() throws {
        let first = try makeSnapshot(modelType: "qwen4_exp")
        let second = try makeSnapshot(modelType: "qwen4_exp")
        XCTAssertTrue(
            try Qwen4ExpPLEResidency.adoptForLoadIfQwen4Exp(directory: first))
        XCTAssertThrowsError(
            try Qwen4ExpPLEResidency.adoptForLoadIfQwen4Exp(directory: second)
        ) { error in
            XCTAssertEqual(
                error as? Qwen4ExpPLEResidencyError,
                .conflictingActiveModel)
        }
        XCTAssertEqual(
            Qwen4ExpPLEResidency.modelDirectory?.standardizedFileURL,
            first.standardizedFileURL)
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 1)
    }

    func testDirectNilAssignmentClearsRetainCount() throws {
        let dir = try makeSnapshot(modelType: "qwen4_exp")
        Qwen4ExpPLEResidency.modelDirectory = dir
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 1)
        Qwen4ExpPLEResidency.modelDirectory = nil
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
        XCTAssertNil(Qwen4ExpPLEResidency.modelDirectory)
    }

    func testResidencyResolutionPrecedence() {
        let residency = Qwen4ExpPLEResidency.self
        let new = residency.residencyFlag
        let legacy = residency.mmapFlag
        func mode(
            _ type: String?, _ environment: [String: String],
            requested: Qwen4ExpPLEResidencyMode? = nil
        ) -> Qwen4ExpPLEResidencyMode {
            residency.resolveMode(modelType: type, requested: requested, environment: environment)
        }
        // Type defaults.
        XCTAssertEqual(mode("qwen4_moe", [:]), .memory)
        XCTAssertEqual(mode("qwen4_moe_text", [:]), .memory)
        XCTAssertEqual(mode("qwen4_exp", [:]), .ssd)
        XCTAssertEqual(mode("qwen4_exp_text", [:]), .ssd)
        XCTAssertEqual(mode(nil, [:]), .ssd)
        // The legacy switch keeps its meaning for every type.
        XCTAssertEqual(mode("qwen4_moe", [legacy: "1"]), .ssd)
        XCTAssertEqual(mode("qwen4_exp", [legacy: " off "]), .memory)
        XCTAssertEqual(mode("qwen4_moe", [legacy: "maybe"]), .memory)
        // The residency variable wins over the legacy switch.
        XCTAssertEqual(mode("qwen4_exp", [new: "memory", legacy: "1"]), .memory)
        XCTAssertEqual(mode("qwen4_moe", [new: "SSD", legacy: "0"]), .ssd)
        XCTAssertEqual(mode("qwen4_exp", [new: "resident"]), .memory)
        XCTAssertEqual(mode("qwen4_moe", [new: "mmap"]), .ssd)
        XCTAssertEqual(mode("qwen4_moe", [new: "fast", legacy: "1"]), .ssd)
        XCTAssertEqual(mode("qwen4_moe", [new: "fast"]), .memory)
        // An explicit request wins over both variables.
        XCTAssertEqual(mode("qwen4_moe", [new: "memory"], requested: .ssd), .ssd)
        XCTAssertEqual(mode("qwen4_exp", [legacy: "1"], requested: .memory), .memory)
    }

    func testRequestedModeSelectsResidencyAndLease() throws {
        let dir = try makeSnapshot(modelType: "qwen4_moe")
        try Qwen4ExpPLEResidency.$requestedMode.withValue(.memory) {
            XCTAssertEqual(Qwen4ExpPLEResidency.resolvedMode(forModelType: "qwen4_exp"), .memory)
            XCTAssertFalse(Qwen4ExpPLEResidency.useMmap(forModelType: "qwen4_exp"))
            XCTAssertNil(
                try Qwen4ExpPLEResidency.acquireLoadLease(directory: dir, modelType: "qwen4_moe"))
            XCTAssertNil(Qwen4ExpPLEResidency.modelDirectory)
            XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
        }
        try Qwen4ExpPLEResidency.$requestedMode.withValue(.ssd) {
            XCTAssertEqual(Qwen4ExpPLEResidency.resolvedMode(forModelType: "qwen4_moe"), .ssd)
            let lease = try XCTUnwrap(
                Qwen4ExpPLEResidency.acquireLoadLease(directory: dir, modelType: "qwen4_moe"))
            XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 1)
            lease.release()
            XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
            XCTAssertNil(
                try Qwen4ExpPLEResidency.acquireLoadLease(directory: dir, modelType: "gemma4"))
        }
    }

    /// A memory-resident model needs no directory: it takes no lease and
    /// validates. An SSD model built without a bound directory fails
    /// validation at load instead of at its first forward.
    func testModelResidencyWithoutADirectory() throws {
        let c = Qwen4FactoryFixture.configuration(splitNgramParts: 2)
        let config = Qwen4ExpConfiguration(textConfig: c)
        let resident = Qwen4ExpModel(config, pleResidency: .memory)
        XCTAssertEqual(resident.pleResidency, .memory)
        XCTAssertFalse(resident.languageModel.mmapPLE)
        XCTAssertEqual(
            resident.languageModel.model.layers[0].ple?.pleEmbedding.ngramEmbedding.shards.count,
            2)
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
        XCTAssertNoThrow(try resident.validateExternalPLEResources())
        resident.releaseExternalPLEResources()

        let ssd = Qwen4ExpModel(config, pleResidency: .ssd)
        XCTAssertTrue(ssd.languageModel.mmapPLE)
        XCTAssertEqual(
            ssd.languageModel.model.layers[0].ple?.pleEmbedding.ngramEmbedding.shards.count, 0)
        XCTAssertThrowsError(try ssd.validateExternalPLEResources()) { error in
            XCTAssertTrue(String(describing: error).contains("no model directory"), "\(error)")
        }

        // The wrapper resolves from the top-level type, not the text type.
        var moe = config
        moe.modelType = "qwen4_moe"
        XCTAssertEqual(moe.textConfig.modelType, "qwen4_exp_text")
        Qwen4ExpPLEResidency.$requestedMode.withValue(.ssd) {
            XCTAssertEqual(Qwen4ExpModel(moe).pleResidency, .ssd)
        }
        let environment = ProcessInfo.processInfo.environment
        if environment[Qwen4ExpPLEResidency.residencyFlag] == nil,
            environment[Qwen4ExpPLEResidency.mmapFlag] == nil
        {
            XCTAssertEqual(Qwen4ExpModel(moe).pleResidency, .memory)
            XCTAssertEqual(Qwen4ExpModel(config).pleResidency, .ssd)
        }
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
    }

    private func makeSnapshot(modelType: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-ple-residency-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let json = #"{"model_type":"\#(modelType)","vision_config":{}}"#
        try Data(json.utf8).write(to: dir.appendingPathComponent("config.json"))
        addTeardownBlock {
            try? FileManager.default.removeItem(at: dir)
        }
        return dir
    }
}
