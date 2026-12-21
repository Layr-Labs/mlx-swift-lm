import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Pure policy checks for the default-OFF `DARKBLOOM_QWEN4_LAYER_SUBMIT_BATCH`
/// switch. No model artifact or GPU device is required: `device:` and `gpu:`
/// are injected, so this class also runs on a CPU-only test process.
final class Qwen4LayerSubmitBatchPolicyTests: XCTestCase {
    private let key = Qwen4ExpLayerSubmission.batchFlag

    func testBatchEveryAcceptsOnWordsAndBoundedIntegersOnly() {
        let gpu = "Apple M5 Ultra"
        for value in ["1", "on", "true", " TRUE ", "yes", "Yes"] {
            XCTAssertEqual(
                Qwen4ExpLayerSubmission.batchEvery(
                    modelType: "qwen4_moe", gpu: gpu, device: .gpu, environment: [key: value]),
                2, value)
        }
        for (value, expected) in [("2", 2), ("3", 3), ("4", 4), ("8", 8), (" 8 ", 8)] {
            XCTAssertEqual(
                Qwen4ExpLayerSubmission.batchEvery(
                    modelType: "qwen4_moe", gpu: gpu, device: .gpu, environment: [key: value]),
                expected, value)
        }
        for value in ["", " ", "0", "off", "false", "no", "1x", "x", "-2", "9", "16", "1.0"] {
            XCTAssertNil(
                Qwen4ExpLayerSubmission.batchEvery(
                    modelType: "qwen4_moe", gpu: gpu, device: .gpu, environment: [key: value]),
                value)
        }
        XCTAssertNil(
            Qwen4ExpLayerSubmission.batchEvery(
                modelType: "qwen4_moe", gpu: gpu, device: .gpu, environment: [:]))
    }

    func testBatchEveryIsExactQwen4MoEOnM5FamilyGPUOnly() {
        let environment = [key: "1"]
        for modelType in ["qwen4_moe", "qwen4_moe_text", " QWEN4_MOE ", "Qwen4_Moe_Text"] {
            XCTAssertEqual(
                Qwen4ExpLayerSubmission.batchEvery(
                    modelType: modelType, gpu: "Apple M5 Ultra", device: .gpu,
                    environment: environment),
                2, modelType)
        }
        for modelType in [
            "qwen4_exp", "qwen4_exp_text", "qwen4_moe_vl", "qwen4", "qwen3_5", "",
        ] {
            XCTAssertNil(
                Qwen4ExpLayerSubmission.batchEvery(
                    modelType: modelType, gpu: "Apple M5 Ultra", device: .gpu,
                    environment: environment),
                modelType)
        }
        XCTAssertNil(
            Qwen4ExpLayerSubmission.batchEvery(
                modelType: nil, gpu: "Apple M5 Ultra", device: .gpu, environment: environment))
        for gpu in ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra"] {
            XCTAssertEqual(
                Qwen4ExpLayerSubmission.batchEvery(
                    modelType: "qwen4_moe", gpu: gpu, device: .gpu, environment: environment),
                2, gpu)
        }
        for gpu in ["Apple M4 Max", "Apple M5x", "Apple M6", ""] {
            XCTAssertNil(
                Qwen4ExpLayerSubmission.batchEvery(
                    modelType: "qwen4_moe", gpu: gpu, device: .gpu, environment: environment),
                gpu)
        }
        XCTAssertNil(
            Qwen4ExpLayerSubmission.batchEvery(
                modelType: "qwen4_moe", gpu: "Apple M5 Ultra", device: .cpu,
                environment: environment))
    }

    func testExplicitLayerAsyncCadenceWinsOverBatch() {
        for every in ["1", "2", "4"] {
            XCTAssertNil(
                Qwen4ExpLayerSubmission.batchEvery(
                    modelType: "qwen4_moe", gpu: "Apple M5 Ultra", device: .gpu,
                    environment: [
                        key: "1", Qwen4ExpLayerSubmission.everyFlag: every,
                    ]), every)
        }
    }
}

/// Batched layer submission safety. Run alone on the GPU
/// (`DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1`); no full model artifact required.
final class Qwen4LayerSubmitBatchPlanTests: XCTestCase {
    override func setUpWithError() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
    }

    private let gpu = "Apple M5 Ultra"

    private func backend() throws -> PagedKVBackend {
        let kinds = (0 ..< 2).map { _ in
            CBv2LayerKind(
                attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)
        }
        return try PagedKVBackend(
            layerKinds: kinds,
            config: .init(
                capacityBytes: 8 << 20, maxPrefillChunk: 16, nominalMaxSequenceLength: 64,
                segmentSizeBytes: 32768, layerDTypes: [.bfloat16, .bfloat16]))
    }

    private func bound(_ backend: PagedKVBackend, rowCount: Int = 1) throws
        -> ([PagedLayerCache], [[CBv2SequenceKV?]])
    {
        var states: [[CBv2SequenceKV?]] = []
        for _ in 0 ..< rowCount {
            states.append(
                try backend.makeSequenceState(
                    layerKinds: backend.layerKinds, promptLength: 0, maxLength: 32))
        }
        let caches = backend.makeLayerCaches()
        for (index, cache) in caches.enumerated() {
            cache.setRows(states.map { $0[index]! })
        }
        return (caches, states)
    }

    private func release(
        _ backend: PagedKVBackend, _ caches: [PagedLayerCache],
        _ states: [[CBv2SequenceKV?]]
    ) {
        for cache in caches { cache.setRows([]) }
        for state in states { backend.release(state) }
    }

    private func plan(
        _ caches: [any CBv2AttendingLayerCache], batchSize: Int = 1, sequenceWidth: Int = 1,
        hasEmbeddings: Bool = false, hasPositions: Bool = false, maximumRows: Int = 1,
        verifyLayers: Int = 0, modelType: String = "qwen4_moe", gpu: String? = nil,
        device: DeviceType = .gpu, environment: [String: String]
    ) -> Qwen4ExpLayerSubmission.Plan? {
        Qwen4ExpLayerSubmission.plan(
            batchSize: batchSize, sequenceWidth: sequenceWidth,
            hasEmbeddings: hasEmbeddings, hasPositions: hasPositions, caches: caches,
            maximumRows: maximumRows, verifyLayers: verifyLayers, modelType: modelType,
            gpu: gpu ?? self.gpu, device: device, environment: environment)
    }

    func testQualifiedPlanPairsAndEveryUnqualifiedCallerKeepsParentCadence() throws {
        let backend = try backend()
        let (caches, states) = try bound(backend)
        defer { release(backend, caches, states) }
        let on = [Qwen4ExpLayerSubmission.batchFlag: "1"]
        let parent = try XCTUnwrap(plan(caches, environment: [:]))
        XCTAssertEqual(parent.every, 1)
        XCTAssertFalse(parent.batched)
        for (environment, expected) in [
            (on, 2), ([Qwen4ExpLayerSubmission.batchFlag: "4"], 4),
            ([Qwen4ExpLayerSubmission.batchFlag: "8"], 8),
        ] {
            let candidate = try XCTUnwrap(plan(caches, environment: environment))
            XCTAssertEqual(candidate.every, expected)
            XCTAssertTrue(candidate.batched)
            XCTAssertFalse(candidate.tracksVerifyLayers)
        }
        for value in ["0", "off", "false", "x", "9"] {
            let off = try XCTUnwrap(
                plan(caches, environment: [Qwen4ExpLayerSubmission.batchFlag: value]))
            XCTAssertEqual(off.every, 1, value)
            XCTAssertFalse(off.batched, value)
        }
        // Other model types, other GPU families and the CPU device keep the
        // parent per-layer cadence; the switch does not disable the parent plan.
        for (modelType, gpu, device) in [
            ("qwen4_exp", gpu, DeviceType.gpu), ("qwen4_exp_text", gpu, .gpu),
            ("qwen4_moe", "Apple M4 Max", .gpu), ("qwen4_moe", gpu, .cpu),
        ] {
            let fallback = try XCTUnwrap(
                plan(
                    caches, modelType: modelType, gpu: gpu, device: device, environment: on))
            XCTAssertEqual(fallback.every, 1, "\(modelType) \(gpu) \(device)")
            XCTAssertFalse(fallback.batched, "\(modelType) \(gpu) \(device)")
        }
        // The explicit lab stride wins; the batch switch adds no grouping.
        let explicit = try XCTUnwrap(
            plan(
                caches,
                environment: [
                    Qwen4ExpLayerSubmission.batchFlag: "1",
                    Qwen4ExpLayerSubmission.everyFlag: "3",
                ]))
        XCTAssertEqual(explicit.every, 3)
        XCTAssertFalse(explicit.batched)
        // Existing shape guards still close the plan even with the switch on.
        XCTAssertNil(plan(caches, sequenceWidth: 7, environment: on))
        XCTAssertNil(plan(caches, hasEmbeddings: true, environment: on))
        XCTAssertNil(plan(caches, hasPositions: true, environment: on))
        XCTAssertNil(plan(caches, batchSize: 0, environment: on))
        XCTAssertNil(plan(caches, batchSize: 2, maximumRows: 8, environment: on))
        let unknown = CBv2LayerCache(layerIndex: 0, kind: backend.layerKinds[0])
        XCTAssertNil(plan([unknown], environment: on))
    }

    func testThreeRowVerifyPlanIsBatchedWithoutTheSingleRowThrottle() throws {
        let backend = try backend()
        let (caches, states) = try bound(backend, rowCount: 3)
        defer { release(backend, caches, states) }
        let on = [Qwen4ExpLayerSubmission.batchFlag: "1"]
        let threeRow = try XCTUnwrap(
            plan(
                caches, batchSize: 3, sequenceWidth: 2, maximumRows: 8, verifyLayers: 40,
                environment: on))
        XCTAssertEqual(threeRow.every, 2)
        XCTAssertTrue(threeRow.batched)
        XCTAssertFalse(threeRow.tracksVerifyLayers)
        let oneRow = try XCTUnwrap(
            plan(
                caches, batchSize: 3, sequenceWidth: 2, maximumRows: 8, verifyLayers: 40,
                environment: [:]))
        XCTAssertEqual(oneRow.every, 1)
        XCTAssertFalse(oneRow.tracksVerifyLayers)
        // Single-row verify keeps the parent's verify throttle under batching
        // unless DARKBLOOM_QWEN4_VERIFY_COALESCE=0.
        let singleBackend = try self.backend()
        let (singleCaches, singleStates) = try bound(singleBackend)
        defer { release(singleBackend, singleCaches, singleStates) }
        let tracked = try XCTUnwrap(
            plan(
                singleCaches, sequenceWidth: 2, verifyLayers: 40, environment: on))
        XCTAssertTrue(tracked.batched)
        XCTAssertTrue(tracked.tracksVerifyLayers)
        let untracked = try XCTUnwrap(
            plan(
                singleCaches, sequenceWidth: 2, verifyLayers: 40,
                environment: [
                    Qwen4ExpLayerSubmission.batchFlag: "1",
                    Qwen4ExpLayerSubmission.coalesceFlag: "0",
                ]))
        XCTAssertTrue(untracked.batched)
        XCTAssertFalse(untracked.tracksVerifyLayers)
    }

    func testChainedDecodeDeferredHostFillScopeKeepsParentCadence() throws {
        let backend = try backend()
        let (caches, states) = try bound(backend)
        defer { release(backend, caches, states) }
        let scope = CBv2DeferredHostFill.open()
        defer {
            scope.close()
            scope.run()
        }
        let chained = try XCTUnwrap(
            plan(
                caches, environment: [Qwen4ExpLayerSubmission.batchFlag: "1"]))
        XCTAssertEqual(chained.every, 1)
        XCTAssertFalse(chained.batched)
        let hidden = MLXArray.ones([1, 1, 4])
        let before = Qwen4ExpLayerSubmissionInvocation.batchSnapshot()
        XCTAssertTrue(chained.submit(hidden))
        XCTAssertTrue(chained.submit(hidden))
        let after = Qwen4ExpLayerSubmissionInvocation.batchSnapshot()
        XCTAssertEqual(after.submits, before.submits)
        XCTAssertEqual(after.held, before.held)
    }

    func testBatchedCadenceCountersAndExactChainValues() throws {
        let backend = try backend()
        let (caches, states) = try bound(backend)
        defer {
            Stream.gpu.synchronize()
            release(backend, caches, states)
        }
        let slot = MLXArray.zeros([1, 1, 4], dtype: .float32)
        eval(slot)
        func run(_ environment: [String: String], layers: Int) throws -> (
            flags: [Bool], output: [Float], submits: Int, held: Int
        ) {
            let plan = try XCTUnwrap(plan(caches, environment: environment))
            let before = Qwen4ExpLayerSubmissionInvocation.batchSnapshot()
            var hidden = slot
            var flags: [Bool] = []
            for _ in 0 ..< layers {
                hidden = hidden + Float(1)
                flags.append(plan.submit(hidden))
            }
            eval(hidden)
            let after = Qwen4ExpLayerSubmissionInvocation.batchSnapshot()
            return (
                flags, hidden.asArray(Float.self), after.submits - before.submits,
                after.held - before.held
            )
        }
        let parent = try run([:], layers: 7)
        XCTAssertEqual(parent.flags, Array(repeating: true, count: 7))
        XCTAssertEqual(parent.output, [7, 7, 7, 7])
        XCTAssertEqual(parent.submits, 0)
        XCTAssertEqual(parent.held, 0)
        let pair = try run([Qwen4ExpLayerSubmission.batchFlag: "1"], layers: 7)
        XCTAssertEqual(pair.flags, [false, true, false, true, false, true, false])
        XCTAssertEqual(pair.output, parent.output)
        XCTAssertEqual(pair.submits, 3)
        XCTAssertEqual(pair.held, 4)
        let quad = try run([Qwen4ExpLayerSubmission.batchFlag: "4"], layers: 7)
        XCTAssertEqual(quad.flags, [false, false, false, true, false, false, false])
        XCTAssertEqual(quad.output, parent.output)
        XCTAssertEqual(quad.submits, 1)
        XCTAssertEqual(quad.held, 6)
        let octet = try run([Qwen4ExpLayerSubmission.batchFlag: "8"], layers: 7)
        XCTAssertEqual(octet.flags, Array(repeating: false, count: 7))
        XCTAssertEqual(octet.output, parent.output)
        XCTAssertEqual(octet.submits, 0)
        XCTAssertEqual(octet.held, 7)
    }

    func testBatchedPairedBranchRootsAreExact() throws {
        let backend = try backend()
        let (caches, states) = try bound(backend)
        defer {
            Stream.gpu.synchronize()
            release(backend, caches, states)
        }
        let slotA = MLXArray.zeros([1, 1, 4], dtype: .float32)
        let slotB = MLXArray.zeros([1, 1, 4], dtype: .float32)
        eval(slotA, slotB)
        let plan = try XCTUnwrap(
            plan(caches, environment: [Qwen4ExpLayerSubmission.batchFlag: "1"]))
        var a = slotA
        var b = slotB
        for _ in 0 ..< 7 {
            a = a + Float(1)
            b = b + Float(2)
            plan.submit(a, paired: b)
        }
        eval(a, b)
        XCTAssertEqual(a.asArray(Float.self), [7, 7, 7, 7])
        XCTAssertEqual(b.asArray(Float.self), [14, 14, 14, 14])
    }

    func testBatchedSubmissionDrainsDeferredHostFillAtTheGroupBoundary() throws {
        let backend = try backend()
        let (caches, states) = try bound(backend)
        defer {
            Stream.gpu.synchronize()
            release(backend, caches, states)
        }
        let plan = try XCTUnwrap(
            plan(caches, environment: [Qwen4ExpLayerSubmission.batchFlag: "1"]))
        let slot = MLXArray.zeros([1, 1, 4], dtype: .float32)
        eval(slot)
        let view = slot.asData(access: .noCopy)
        let scope = CBv2DeferredHostFill.open()
        defer {
            scope.close()
            scope.run()
        }
        var fills = 0
        func register(_ value: Float) {
            scope.register {
                XCTAssertNil(CBv2DeferredHostFill.current)
                view.data.withUnsafeBytes { raw in
                    let pointer = UnsafeMutableRawPointer(mutating: raw.baseAddress!)
                        .assumingMemoryBound(to: Float.self)
                    for index in 0 ..< 4 { pointer[index] = value }
                }
                fills += 1
            }
        }
        register(7)
        let output = slot + Float(2)
        XCTAssertFalse(plan.submit(output))
        XCTAssertEqual(fills, 0)
        register(11)
        XCTAssertTrue(plan.submit(output + Float(1)))
        XCTAssertEqual(fills, 2)
        XCTAssertTrue(CBv2DeferredHostFill.current === scope)
        eval(output)
        XCTAssertEqual(output.asArray(Float.self), [13, 13, 13, 13])
    }

    func testBatchedVerifyFinalGroupAlwaysSubmits() throws {
        let backend = try backend()
        let (caches, states) = try bound(backend)
        defer {
            Stream.gpu.synchronize()
            release(backend, caches, states)
        }
        let plan = try XCTUnwrap(
            plan(
                caches, sequenceWidth: 2, verifyLayers: 6,
                environment: [Qwen4ExpLayerSubmission.batchFlag: "1"]))
        XCTAssertEqual(plan.every, 2)
        XCTAssertTrue(plan.batched)
        XCTAssertTrue(plan.tracksVerifyLayers)
        let before = Qwen4ExpLayerSubmissionInvocation.batchSnapshot()
        let hidden = MLXArray.ones([1, 2, 4])
        let flags = (0 ..< 6).map { _ in plan.submit(hidden) }
        XCTAssertEqual(flags, [false, true, false, true, false, true])
        let after = Qwen4ExpLayerSubmissionInvocation.batchSnapshot()
        XCTAssertEqual(after.submits - before.submits, 3)
        XCTAssertEqual(after.held - before.held, 3)
        XCTAssertFalse(
            plan.submit(hidden), "Verify layers are consumed; the engine final root remains")
    }
}
