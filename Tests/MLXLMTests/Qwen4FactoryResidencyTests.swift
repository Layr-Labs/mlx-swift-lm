// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// A qwen4_moe miniature checkpoint loaded through both factories with the
/// n-gram table in memory and on SSD. The modes must give the same logits
/// bit for bit; only the SSD load binds the checkpoint directory.
final class Qwen4FactoryResidencyTests: XCTestCase {
    private var binding: Qwen4ExpPLETestBinding?

    override func setUpWithError() throws {
        try super.setUpWithError()
        binding = Qwen4ExpPLETestBinding()
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0, "A live model owns the lane")
    }

    override func tearDown() {
        binding = nil
        super.tearDown()
    }

    private func snapshot() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-residency-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        try Qwen4FactoryFixture.write(
            to: directory, modelType: "qwen4_moe", splitNgramParts: 4, quantization: true)
        return directory
    }

    /// Prompt and one decode step through the legacy cache path, as bits.
    private func run(
        _ directory: URL, mode: Qwen4ExpPLEResidencyMode, vision: Bool
    ) async throws -> [UInt32] {
        let tokenizer = Qwen4FactoryFixture.Loader()
        let container = try await Qwen4ExpPLEResidency.$requestedMode.withValue(mode) {
            if vision {
                return try await VLMModelFactory.shared.loadContainer(
                    from: directory, using: tokenizer)
            }
            return try await LLMModelFactory.shared.loadContainer(
                from: directory, using: tokenizer)
        }
        XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, mode == .ssd ? 1 : 0)
        let bits = try await container.perform { context -> [UInt32] in
            let reporting = try XCTUnwrap(context.model as? any Qwen4ExpPLEResidencyReporting)
            XCTAssertEqual(reporting.pleResidency, mode)
            let cache = try context.model.newCache(parameters: nil)
            let prompt = context.model(MLXArray([Int32(1), 2, 3, 0, 5], [1, 5]), cache: cache)
            let step = context.model(MLXArray([Int32(7)], [1, 1]), cache: cache)
            let logits = concatenated([prompt, step], axis: 1).asType(.float32)
            eval(logits)
            XCTAssertTrue(all(isFinite(logits)).item(Bool.self))
            return logits.asArray(Float.self).map(\.bitPattern)
        }
        await container.perform {
            ($0.model as? any Qwen4ExpExternalPLEReleasing)?.releaseExternalPLEResources()
        }
        return bits
    }

    func testMemoryAndSSDLoadsGiveTheSameLogits() async throws {
        let directory = try snapshot()
        for vision in [false, true] {
            let ssd = try await run(directory, mode: .ssd, vision: vision)
            XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
            let before = Qwen4ExpPLEResidentGatherInvocation.snapshot()
            let memory = try await run(directory, mode: .memory, vision: vision)
            let after = Qwen4ExpPLEResidentGatherInvocation.snapshot()
            XCTAssertEqual(after.gpu, before.gpu + 2, "vision \(vision)")
            XCTAssertEqual(after.host, before.host, "vision \(vision)")
            XCTAssertEqual(memory.count, 6 * 64)
            XCTAssertEqual(memory, ssd, "vision \(vision)")
            XCTAssertEqual(Qwen4ExpPLEResidency.retainCount, 0)
            XCTAssertNil(Qwen4ExpPLEResidency.modelDirectory)
        }
    }
}
