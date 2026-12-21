// Copyright © 2026 Eigen Labs.
//
// `DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED`: a cohort's captured verify window
// (B rows of S tokens, each row with its own state) through the per-row
// deferred GDN state path. Every row's output and committed conv/FP32 state
// must equal the parent stacked rows launch for every acceptance prefix, over
// consecutive rounds (the second through `stepWithPrevReplay`), bit for bit.
// Geometry spec: the three-row cohort matrix runs S = 2, 3 and 6 (the W22-02
// rank-6 A/B widths; stop the GPU arm if S = 3 is neutral). Off by default;
// the gate accepts only its on words, and the override off arm is the parent
// path byte for byte with no prechecks or self-checks.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpGDNMultirowDeferredTests: XCTestCase {
    func testModelPreparationCannotChangeAnOpenVerifyWindow() {
        typealias Deferred = Qwen4ExpGDNDeferred
        let first = Deferred.Readiness()
        let second = Deferred.Readiness()
        let pass = Deferred.Selection(
            key: .init(hk: 16, hv: 32, channels: 8192, rps: 1),
            replay: true, packed: [4: [1, 2]], pair: true)
        func check(_ ready: Bool) {
            XCTAssertEqual(Deferred.verified, ready)
            XCTAssertEqual(Deferred.fusedReplayVerified, ready)
            XCTAssertEqual(Deferred.pairVerified, ready)
            XCTAssertEqual(Deferred.packedCount, ready ? 2 : 0)
            XCTAssertEqual(Deferred.replayWindow(rows: 1, positions: 4), ready)
        }

        Qwen4ExpEnvironment.$modelSnapshot.withValue(.init([:])) {
            first.publish(pass)
            second.publish(nil)
            first.withWindow {
                check(true)
                second.withWindow {
                    check(false)
                    let published = DispatchSemaphore(value: 0)
                    DispatchQueue.global().async {
                        first.publish(nil)
                        second.publish(pass)
                        published.signal()
                    }
                    XCTAssertEqual(published.wait(timeout: .now() + 10), .success)
                    check(false)
                }
                check(true)
            }
            first.withWindow { check(false) }
            second.withWindow { check(true) }
        }
    }

    private func assertBitIdentical(
        _ got: MLXArray, _ want: MLXArray, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(got.dtype, want.dtype, "\(label): dtype", file: file, line: line)
        XCTAssertEqual(got.shape, want.shape, "\(label): shape", file: file, line: line)
        let a = got.asType(.float32).asArray(Float.self)
        let b = want.asType(.float32).asArray(Float.self)
        let mismatches = zip(a, b).lazy.filter { $0.bitPattern != $1.bitPattern }.count
        XCTAssertEqual(
            mismatches, 0, "\(label): \(mismatches)/\(a.count) elements differ bitwise",
            file: file, line: line)
    }

    func testGateParsesOnWordsOnlyAndCoversCohortWindows() {
        XCTAssertEqual(
            Qwen4ExpGDNMultirowDeferred.environmentKey,
            "DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED")
        XCTAssertEqual(Qwen4ExpGDNMultirowDeferred.maximumRows, 8)
        for raw in ["1", "true", "TRUE", " yes ", "On"] {
            XCTAssertTrue(
                Qwen4ExpGDNMultirowDeferred.enabled(environment: [
                    Qwen4ExpGDNMultirowDeferred.environmentKey: raw
                ]), raw)
        }
        for raw in [nil, "", "0", "false", "no", "off", "auto", "2", "onx"] as [String?] {
            var environment: [String: String] = [:]
            if let raw { environment[Qwen4ExpGDNMultirowDeferred.environmentKey] = raw }
            XCTAssertFalse(
                Qwen4ExpGDNMultirowDeferred.enabled(environment: environment),
                raw ?? "unset")
        }
        XCTAssertFalse(Qwen4ExpGDNMultirowDeferred.covers(rows: 1, steps: 2))
        XCTAssertFalse(Qwen4ExpGDNMultirowDeferred.covers(rows: 9, steps: 2))
        XCTAssertFalse(Qwen4ExpGDNMultirowDeferred.covers(rows: 3, steps: 1))
        XCTAssertFalse(Qwen4ExpGDNMultirowDeferred.covers(rows: 3, steps: 17))
        for rows in 2 ... 8 {
            for steps in 2 ... 16 {
                XCTAssertTrue(Qwen4ExpGDNMultirowDeferred.covers(rows: rows, steps: steps))
            }
        }
        // Geometry spec for the one-layer A/B (W22-02 rank 6): a three-row
        // cohort's verified windows at S = 2, 3 and 6 stay covered, and the
        // outer guard boundaries of the rows/steps rectangle are closed.
        XCTAssertTrue(Qwen4ExpGDNMultirowDeferred.covers(rows: 3, steps: 2))
        XCTAssertTrue(Qwen4ExpGDNMultirowDeferred.covers(rows: 3, steps: 3))
        XCTAssertTrue(Qwen4ExpGDNMultirowDeferred.covers(rows: 3, steps: 6))
        XCTAssertTrue(Qwen4ExpGDNMultirowDeferred.covers(rows: 2, steps: 2))
        XCTAssertTrue(Qwen4ExpGDNMultirowDeferred.covers(rows: 8, steps: 16))
        XCTAssertFalse(Qwen4ExpGDNMultirowDeferred.covers(rows: 8, steps: 17))
        // Default off, and the test override is the only gate: off is the
        // parent stacked path, on is the multirow deferred path.
        XCTAssertFalse(Qwen4ExpGDNMultirowDeferred.enabled(environment: [:]), "unset is off")
        XCTAssertFalse(
            Qwen4ExpGDNMultirowDeferred.$enabledOverride.withValue(false) {
                Qwen4ExpGDNMultirowDeferred.isEnabled
            }, "override off")
        XCTAssertTrue(
            Qwen4ExpGDNMultirowDeferred.$enabledOverride.withValue(true) {
                Qwen4ExpGDNMultirowDeferred.isEnabled
            }, "override on")
    }

    private func qwen4A3BHeadGDN(
        seed: UInt64, outputGate: QwenGatedNormActivation = .sigmoid,
        convKernelSize: Int = 4
    ) throws -> Qwen35GatedDeltaNet {
        let json = """
            {
                "model_type": "qwen3_5_text", "hidden_size": 512, "num_hidden_layers": 2,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
                "linear_num_value_heads": 32, "linear_num_key_heads": 16,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": \(convKernelSize), "vocab_size": 32,
                "full_attention_interval": 2, "num_experts": 4, "num_experts_per_tok": 2,
                "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32
            }
            """
        let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data(json.utf8))
        let gdn = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let gdn = Qwen35GatedDeltaNet(
                config, qkNormalization: .qwen4L2, outputGate: outputGate)
            gdn.update(
                parameters: ModuleParameters.unflattened(
                    gdn.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            return gdn
        }
        quantize(model: gdn, groupSize: 64, bits: 8)
        eval(gdn)
        return gdn
    }

    /// An MTP cohort's captured verify windows (three rows of S = 2, 3 and 6
    /// tokens) run the per-row deferred path when the gate is on: every row's
    /// output and committed conv/FP32 state equal the parent stacked rows
    /// launch for a rejection, a partial and a full acceptance, and a second
    /// consecutive round (replaying the strictly accepted prefix) stays
    /// bit-identical. The gate-off arm is the parent path byte for byte.
    func testQwen4CohortVerifyWindowsTakeTheMultirowDeferredGDNPath() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            "Qwen4ExpGDNMultirowDeferred kernels are not verified on this GPU family")
        let gdn = try qwen4A3BHeadGDN(seed: 117)
        let check = Qwen4ExpGDNDeferred.selfCheck(gdn, vectorState: true)
        XCTAssertEqual(check.failed, 0, "deferred GDN self-check failures")
        try XCTSkipUnless(
            Qwen4ExpGDNDeferred.verified && Qwen4ExpGDNDeferred.fusedReplayVerified,
            "deferred GDN self-check did not verify: \(check)")

        let spec = CBv2RecurrentStateSpec(layers: [
            CBv2RecurrentLayerStateSpec(
                modelLayerIndex: 0, convShape: [1, gdn.convKernelSize - 1, gdn.convDim],
                convDType: .bfloat16,
                ssmShape: [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], ssmDType: .float32)
        ])
        let rows = 3
        func freshState(_ row: Int) throws -> CBv2RecurrentRequestState {
            let history = withRandomState(MLXRandom.RandomState(seed: UInt64(119 + row))) {
                (MLXRandom.normal([1, 3 + row, 512]) * 0.5).asType(.bfloat16)
            }
            let state = try CBv2RecurrentRequestState(spec: spec)
            let warm = try state.bind()
            _ = gdn.cbv2Forward(history, modelLayerIndex: 0, recurrentState: [warm])
            _ = try warm.evaluate()
            try warm.commit()
            return state
        }
        func window(_ seed: UInt64, steps: Int) -> MLXArray {
            let w = withRandomState(MLXRandom.RandomState(seed: seed)) {
                (MLXRandom.normal([rows, steps, 512]) * 0.5).asType(.bfloat16)
            }
            eval(w)
            return w
        }
        func run(
            _ window: MLXArray, _ states: [CBv2RecurrentRequestState], gate: Bool, keep: Int
        ) throws -> (output: MLXArray, stackedDelta: Int) {
            let evaluations = try states.map { try $0.bind() }
            let before = Qwen4ExpGDNStackedVerify.snapshot().stacked
            let output = Qwen4ExpGDNMultirowDeferred.$enabledOverride.withValue(gate) {
                Qwen4ExpGDNVecState.$scope.withValue(true) {
                    gdn.cbv2ForwardCaptured(
                        window, modelLayerIndex: 0, recurrentState: evaluations,
                        preferCapturedStacks: true)
                }
            }
            let stackedDelta = Qwen4ExpGDNStackedVerify.snapshot().stacked - before
            for evaluation in evaluations {
                XCTAssertTrue(evaluation.isCaptured)
                _ = try evaluation.evaluate()
            }
            eval(output)
            for evaluation in evaluations {
                try evaluation.commit(keepPositions: keep)
            }
            return (output, stackedDelta)
        }
        func committed(_ state: CBv2RecurrentRequestState) throws -> (
            conv: MLXArray, ssm: MLXArray, replay: Bool
        ) {
            let layer = try XCTUnwrap(state.state(modelLayerIndex: 0))
            let conv = try XCTUnwrap(layer.conv) + 0
            let ssm = try XCTUnwrap(layer.ssm) + 0
            eval(conv, ssm)
            return (conv, ssm, layer.pendingReplay != nil)
        }

        for steps in [2, 3, 6] {
            let first = window(UInt64(3_600 + steps), steps: steps)
            for keep in Array(Set([1, (steps + 1) / 2, steps])).sorted() {
                let label = "S=\(steps) keep=\(keep)"
                let offStates = try (0 ..< rows).map { try freshState($0) }
                let onStates = try (0 ..< rows).map { try freshState($0) }
                let off = try run(first, offStates, gate: false, keep: keep)
                let on = try run(first, onStates, gate: true, keep: keep)
                XCTAssertEqual(off.stackedDelta, 1, "parent stacked launch " + label)
                XCTAssertEqual(on.stackedDelta, 0, "no stacked launch " + label)
                assertBitIdentical(on.output, off.output, "output " + label)
                for row in 0 ..< rows {
                    let offCommitted = try committed(offStates[row])
                    let onCommitted = try committed(onStates[row])
                    assertBitIdentical(
                        onCommitted.conv, offCommitted.conv, "conv row \(row) " + label)
                    assertBitIdentical(
                        onCommitted.ssm, offCommitted.ssm, "ssm row \(row) " + label)
                    XCTAssertFalse(offCommitted.replay, "parent replay row \(row) " + label)
                    XCTAssertEqual(
                        onCommitted.replay, keep < steps,
                        "deferred replay pending row \(row) " + label)
                }
                guard keep == 1 else { continue }

                // A second consecutive round from the strictly accepted prefix:
                // the row's `pendingReplay` is replayed in registers by
                // `stepWithPrevReplay`; output and committed states stay
                // bit-identical to the parent stacked launch.
                let second = window(UInt64(3_700 + steps), steps: steps)
                let off2 = try run(second, offStates, gate: false, keep: steps)
                let on2 = try run(second, onStates, gate: true, keep: steps)
                let label2 = label + " round2"
                XCTAssertEqual(off2.stackedDelta, 1, "parent stacked launch " + label2)
                XCTAssertEqual(on2.stackedDelta, 0, "no stacked launch " + label2)
                assertBitIdentical(on2.output, off2.output, "output " + label2)
                for row in 0 ..< rows {
                    let offCommitted = try committed(offStates[row])
                    let onCommitted = try committed(onStates[row])
                    assertBitIdentical(
                        onCommitted.conv, offCommitted.conv, "conv row \(row) " + label2)
                    assertBitIdentical(
                        onCommitted.ssm, offCommitted.ssm, "ssm row \(row) " + label2)
                    XCTAssertFalse(onCommitted.replay, "replay spent row \(row) " + label2)
                }
            }
        }
    }

    /// A captured multirow cohort transaction that includes PLE layers stages
    /// every recurrent layer in one compact prefix-replay mode when the lever
    /// is on. Before rev3, GDN staged compact rows and PLE staged captured
    /// stacks in the same transaction, which traps in
    /// `CBv2RecurrentStateEvaluation`. The off arm is the parent captured
    /// path, and both arms commit bit-identical GDN and PLE states for every
    /// acceptance prefix.
    func testQwen4MultirowDeferredPleAndGdnShareCompactStaging() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            "Qwen4ExpGDNMultirowDeferred kernels are not verified on this GPU family")
        let gdn = try qwen4A3BHeadGDN(seed: 131)
        let check = Qwen4ExpGDNDeferred.selfCheck(gdn, vectorState: true)
        XCTAssertEqual(check.failed, 0, "deferred GDN self-check failures")
        try XCTSkipUnless(
            Qwen4ExpGDNDeferred.verified && Qwen4ExpGDNDeferred.fusedReplayVerified,
            "deferred GDN self-check did not verify: \(check)")

        let config = KernelTests.Qwen4ExpPLEMmapTests.configuration()
        let checkpoint = try KernelTests.Qwen4ExpPLEMmapTests.write(config)
        try KernelTests.Qwen4ExpPLEMmapTests.bound(checkpoint.directory) {
            let ple = try KernelTests.Qwen4ExpPLEMmapTests.layer(config)
            let pleIndex = Qwen4ExpNGramGeometry.recurrentLayerIndex(0)
            let spec = CBv2RecurrentStateSpec(
                layers: [
                    CBv2RecurrentLayerStateSpec(
                        modelLayerIndex: 0, convShape: [1, gdn.convKernelSize - 1, gdn.convDim],
                        convDType: .bfloat16,
                        ssmShape: [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim],
                        ssmDType: .float32)
                ] + config.cbv2RecurrentStateSpec().layers)
            let width = 4
            let hiddenSize = 512
            let hcHidden = config.hcCount * config.hiddenSize
            func run(
                _ states: [CBv2RecurrentRequestState], gate: Bool, keep: Int
            ) throws -> (gdn: MLXArray, ple: MLXArray) {
                let rows = states.count
                let evaluations = try states.map { try $0.bind() }
                let gdnHidden = withRandomState(MLXRandom.RandomState(seed: UInt64(1_500 + rows))) {
                    (MLXRandom.normal([rows, width, hiddenSize]) * 0.5).asType(.bfloat16)
                }
                let pleHidden = withRandomState(MLXRandom.RandomState(seed: UInt64(1_600 + rows))) {
                    (MLXRandom.normal([rows, width, hcHidden]) * 0.5).asType(.bfloat16)
                }
                let ids = withRandomState(MLXRandom.RandomState(seed: UInt64(1_700 + rows))) {
                    MLXRandom.randInt(1 ..< Int32(config.vocabularySize), [rows, width])
                }
                eval(gdnHidden, pleHidden, ids)
                let (gdnOut, pleOut) = Qwen4ExpGDNMultirowDeferred.$enabledOverride.withValue(gate) {
                    // Real decoder order: a layer's PLE runs before its GDN.
                    let pleOut = ple.cbv2ForwardCaptured(
                        pleHidden, inputIds: ids, recurrentState: evaluations,
                        addResidual: false)
                    let gdnOut = gdn.cbv2ForwardCaptured(
                        gdnHidden, modelLayerIndex: 0, recurrentState: evaluations,
                        preferCapturedStacks: true)
                    return (gdnOut, pleOut)
                }
                for evaluation in evaluations {
                    XCTAssertTrue(evaluation.isCaptured)
                    if gate {
                        XCTAssertNotNil(evaluation.replayStageArrays(modelLayerIndex: 0))
                        XCTAssertNotNil(evaluation.replayStageArrays(modelLayerIndex: pleIndex))
                    }
                    _ = try evaluation.evaluate()
                }
                eval(gdnOut, pleOut)
                for evaluation in evaluations {
                    try evaluation.commit(keepPositions: keep)
                }
                return (gdnOut, pleOut)
            }
            func committed(
                _ state: CBv2RecurrentRequestState, _ index: Int
            ) throws -> (conv: MLXArray, ssm: MLXArray) {
                let layer = try XCTUnwrap(state.state(modelLayerIndex: index))
                let conv = try XCTUnwrap(layer.conv) + 0
                let ssm = try XCTUnwrap(layer.ssm) + 0
                eval(conv, ssm)
                return (conv, ssm)
            }

            for rows in [2, 3] {
                XCTAssertTrue(
                    Qwen4ExpGDNMultirowDeferred.$enabledOverride.withValue(true) {
                        Qwen4ExpGDNMultirowDeferred.compactStaging(rows: rows, steps: width)
                    },
                    "multirow compact staging must be active for rows=\(rows)")
                for keep in 1 ... width {
                    let label = "B=\(rows) S=\(width) keep=\(keep)"
                    let offStates = try (0 ..< rows).map { _ in
                        try CBv2RecurrentRequestState(spec: spec)
                    }
                    let onStates = try (0 ..< rows).map { _ in
                        try CBv2RecurrentRequestState(spec: spec)
                    }
                    let stackedBeforeOff = Qwen4ExpGDNStackedVerify.snapshot().stacked
                    let off = try run(offStates, gate: false, keep: keep)
                    let offStacked = Qwen4ExpGDNStackedVerify.snapshot().stacked - stackedBeforeOff
                    let stackedBeforeOn = Qwen4ExpGDNStackedVerify.snapshot().stacked
                    let on = try run(onStates, gate: true, keep: keep)
                    let onStacked = Qwen4ExpGDNStackedVerify.snapshot().stacked - stackedBeforeOn
                    XCTAssertEqual(offStacked, 1, "parent stacked launch " + label)
                    XCTAssertEqual(onStacked, 0, "no stacked launch " + label)
                    assertBitIdentical(on.gdn, off.gdn, "gdn output " + label)
                    assertBitIdentical(on.ple, off.ple, "ple output " + label)
                    for row in 0 ..< rows {
                        for (name, index) in [("gdn", 0), ("ple", pleIndex)] {
                            let offCommitted = try committed(offStates[row], index)
                            let onCommitted = try committed(onStates[row], index)
                            assertBitIdentical(
                                onCommitted.conv, offCommitted.conv,
                                "\(name) conv row \(row) " + label)
                            assertBitIdentical(
                                onCommitted.ssm, offCommitted.ssm,
                                "\(name) ssm row \(row) " + label)
                        }
                    }
                }
            }
            ple.releaseExternalResources()
        }
    }

    /// Real decoder order (PLE before GDN) with each fallback path that can
    /// miss a layer's compact fast path. The transaction must stay in one
    /// prefix-replay staging mode: PLE's captured fallback stages replay, and
    /// GDN's parent captured computation stages replay when the lever is on,
    /// so neither order traps and every committed state stays bit-identical
    /// to the parent captured path.
    func testQwen4MultirowDeferredPleFirstFallbacksStayInReplayMode() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        try XCTSkipUnless(
            ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
            "Qwen4ExpGDNMultirowDeferred kernels are not verified on this GPU family")
        let verifier = try qwen4A3BHeadGDN(seed: 141)
        let check = Qwen4ExpGDNDeferred.selfCheck(verifier, vectorState: true)
        XCTAssertEqual(check.failed, 0, "deferred GDN self-check failures")
        try XCTSkipUnless(
            Qwen4ExpGDNDeferred.verified && Qwen4ExpGDNDeferred.fusedReplayVerified,
            "deferred GDN self-check did not verify: \(check)")

        var normalPle = KernelTests.Qwen4ExpPLEMmapTests.configuration()
        normalPle.pleConvKernelSize = 3
        try assertPleFirstTransaction(
            "silu gate miss", gdn: try qwen4A3BHeadGDN(seed: 151, outputGate: .silu),
            config: normalPle, rows: 2, width: 4, expectedStackedDelta: 1) { _ in }
        try assertPleFirstTransaction(
            "conv kernel-3 guard miss",
            gdn: try qwen4A3BHeadGDN(seed: 161, convKernelSize: 3),
            config: normalPle, rows: 2, width: 4, expectedStackedDelta: 1) { _ in }
        var shortConvPle = KernelTests.Qwen4ExpPLEMmapTests.configuration()
        shortConvPle.pleConvKernelSize = 1
        try assertPleFirstTransaction(
            "PLE zero short-conv state", gdn: try qwen4A3BHeadGDN(seed: 171),
            config: shortConvPle, rows: 2, width: 4, expectedStackedDelta: 0
        ) { ple in
            XCTAssertEqual(ple.shortConvStateLen, 0)
            XCTAssertGreaterThan(ple.tables.contextLen, 0)
        }
    }

    // Run in a fresh process with DARKBLOOM_QWEN4_GDN_STACKED_VERIFY=0 as
    // well as with the default. SiLU forces a per-layer decline in either case.
    func testSingletonDeferredFallbackInBothLayerOrders() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1")
        try XCTSkipUnless(ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()))
        let verifier = try qwen4A3BHeadGDN(seed: 181)
        let check = Qwen4ExpGDNDeferred.selfCheck(verifier, vectorState: true)
        XCTAssertEqual(check.failed, 0)
        XCTAssertTrue(Qwen4ExpGDNDeferred.verified)
        let stacked = Qwen4ExpGDNStackedVerify.isEnabled()
        if !stacked { XCTAssertEqual(Qwen4ExpGDNDeferred.packedCount, 0) }
        let miss = try qwen4A3BHeadGDN(seed: 182, outputGate: .silu)
        for width in 2 ... 4 {
            XCTAssertTrue(Qwen4ExpGDNDeferred.replayWindow(rows: 1, positions: width))
            try assertPleFirstTransaction(
                "singleton decline", gdn: stacked ? miss : verifier,
                config: KernelTests.Qwen4ExpPLEMmapTests.configuration(),
                rows: 1, width: width, expectedStackedDelta: stacked ? 1 : 0
            ) { _ in }
        }
    }

    private func assertPleFirstTransaction(
        _ label: String,
        gdn: Qwen35GatedDeltaNet,
        config: Qwen4ExpTextConfiguration,
        rows: Int,
        width: Int,
        expectedStackedDelta: Int,
        extra: (Qwen4ExpPLELayer) -> Void
    ) throws {
        let checkpoint = try KernelTests.Qwen4ExpPLEMmapTests.write(config)
        try KernelTests.Qwen4ExpPLEMmapTests.bound(checkpoint.directory) {
            let ple = try KernelTests.Qwen4ExpPLEMmapTests.layer(config)
            extra(ple)
            let spec = CBv2RecurrentStateSpec(
                layers: [
                    CBv2RecurrentLayerStateSpec(
                        modelLayerIndex: 0, convShape: [1, gdn.convKernelSize - 1, gdn.convDim],
                        convDType: .bfloat16,
                        ssmShape: [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim],
                        ssmDType: .float32)
                ] + config.cbv2RecurrentStateSpec().layers)
            XCTAssertTrue(
                Qwen4ExpGDNMultirowDeferred.$enabledOverride.withValue(true) {
                    Qwen4ExpGDNDeferred.replayWindow(rows: rows, positions: width)
                },
                label + ": compact staging must be active")
            for keep in 1 ... width {
                let arm = "\(label) B=\(rows) S=\(width) keep=\(keep)"
                let off = try runPleFirst(
                    gdn: gdn, ple: ple, config: config, spec: spec, rows: rows,
                    width: width, keep: keep, gate: false)
                let on = try runPleFirst(
                    gdn: gdn, ple: ple, config: config, spec: spec, rows: rows,
                    width: width, keep: keep, gate: true)
                XCTAssertEqual(
                    on.stackedDelta, expectedStackedDelta, "stacked launch count " + arm)
                assertBitIdentical(on.gdn, off.gdn, "gdn output " + arm)
                assertBitIdentical(on.ple, off.ple, "ple output " + arm)
                for row in 0 ..< rows {
                    assertBitIdentical(
                        on.gdnStates[row].conv, off.gdnStates[row].conv, "gdn conv row \(row) " + arm)
                    assertBitIdentical(
                        on.gdnStates[row].ssm, off.gdnStates[row].ssm, "gdn ssm row \(row) " + arm)
                    assertBitIdentical(
                        on.pleStates[row].conv, off.pleStates[row].conv, "ple conv row \(row) " + arm)
                    assertBitIdentical(
                        on.pleStates[row].ssm, off.pleStates[row].ssm, "ple ssm row \(row) " + arm)
                }
            }
            ple.releaseExternalResources()
        }
    }

    private func runPleFirst(
        gdn: Qwen35GatedDeltaNet, ple: Qwen4ExpPLELayer, config: Qwen4ExpTextConfiguration,
        spec: CBv2RecurrentStateSpec, rows: Int, width: Int, keep: Int, gate: Bool
    ) throws -> (
        gdn: MLXArray, ple: MLXArray, stackedDelta: Int,
        gdnStates: [(conv: MLXArray, ssm: MLXArray)],
        pleStates: [(conv: MLXArray, ssm: MLXArray)]
    ) {
        let pleIndex = Qwen4ExpNGramGeometry.recurrentLayerIndex(0)
        let states = try (0 ..< rows).map { _ in try CBv2RecurrentRequestState(spec: spec) }
        let evaluations = try states.map { try $0.bind() }
        let hiddenSize = 512
        let hcHidden = config.hcCount * config.hiddenSize
        let gdnHidden = withRandomState(MLXRandom.RandomState(seed: UInt64(1_500 + rows))) {
            (MLXRandom.normal([rows, width, hiddenSize]) * 0.5).asType(.bfloat16)
        }
        let pleHidden = withRandomState(MLXRandom.RandomState(seed: UInt64(1_600 + rows))) {
            (MLXRandom.normal([rows, width, hcHidden]) * 0.5).asType(.bfloat16)
        }
        let ids = withRandomState(MLXRandom.RandomState(seed: UInt64(1_700 + rows))) {
            MLXRandom.randInt(1 ..< Int32(config.vocabularySize), [rows, width])
        }
        eval(gdnHidden, pleHidden, ids)
        let before = Qwen4ExpGDNStackedVerify.snapshot().stacked
        let (gdnOut, pleOut) = Qwen4ExpGDNMultirowDeferred.$enabledOverride.withValue(gate) {
            Qwen4ExpGDNVecState.$scope.withValue(true) {
                func runPLE() -> MLXArray {
                    ple.cbv2ForwardCaptured(
                        pleHidden, inputIds: ids, recurrentState: evaluations, addResidual: false)
                }
                func runGDN() -> MLXArray {
                    if rows == 1 {
                        XCTAssertNil(gdn.qwen4DeferredVerify(
                            gdnHidden, modelLayerIndex: 0, recurrentState: evaluations))
                    }
                    return gdn.cbv2ForwardCaptured(
                        gdnHidden, modelLayerIndex: 0, recurrentState: evaluations,
                        preferCapturedStacks: true)
                }
                if rows == 1 && !gate { return (runGDN(), runPLE()) }
                let pleOut = runPLE()
                return (runGDN(), pleOut)
            }
        }
        let stackedDelta = Qwen4ExpGDNStackedVerify.snapshot().stacked - before
        for evaluation in evaluations {
            XCTAssertTrue(evaluation.isCaptured)
            if gate || rows == 1 {
                XCTAssertNotNil(
                    evaluation.replayStageArrays(modelLayerIndex: pleIndex),
                    "PLE fallback must stage prefix replay")
                XCTAssertNotNil(
                    evaluation.replayStageArrays(modelLayerIndex: 0),
                    "GDN fallback must stage prefix replay")
            } else {
                XCTAssertNil(evaluation.replayStageArrays(modelLayerIndex: pleIndex))
                XCTAssertNil(evaluation.replayStageArrays(modelLayerIndex: 0))
            }
            _ = try evaluation.evaluate()
        }
        eval(gdnOut, pleOut)
        for evaluation in evaluations {
            try evaluation.commit(keepPositions: keep)
        }
        func committed(_ state: CBv2RecurrentRequestState, _ index: Int) throws -> (
            conv: MLXArray, ssm: MLXArray
        ) {
            let layer = try XCTUnwrap(state.state(modelLayerIndex: index))
            let conv = try XCTUnwrap(layer.conv) + 0
            let ssm = try XCTUnwrap(layer.ssm) + 0
            eval(conv, ssm)
            return (conv, ssm)
        }
        let gdnStates = try states.map { try committed($0, 0) }
        let pleStates = try states.map { try committed($0, pleIndex) }
        return (gdnOut, pleOut, stackedDelta, gdnStates, pleStates)
    }
}
