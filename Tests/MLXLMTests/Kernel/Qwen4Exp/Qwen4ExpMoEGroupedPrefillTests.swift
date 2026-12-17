// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Tests for `Qwen4ExpMoEGroupedPrefill`: the exact-1 switch, Flash-Next
// geometry plan, kernel source invariants, hook fallbacks, and (with
// `DARKBLOOM_QWEN4_MOE_GROUPED_DEVICE_TESTS=1` on a GPU) the route group,
// row-mapped grouped tiles, production-geometry parent `Qwen4ExpGatherQMM`
// tile parity, and full Flash-Next block parity/OFF behavior bit for bit.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpMoEGroupedPrefillTests: XCTestCase {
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

    private func hostInts(_ array: MLXArray) -> [Int] {
        array.asType(.int32).asArray(Int32.self).map(Int.init)
    }

    // MARK: Switch and guard (no GPU)

    func testSwitchParsesExactOneOnly() {
        XCTAssertTrue(Qwen4ExpMoEGroupedPrefill.requested("1"))
        XCTAssertTrue(Qwen4ExpMoEGroupedPrefill.requested(" 1\n"))
        for off in ["", "0", "true", "on", "yes", "01", "2", "off", "false", "true "] as [String] {
            XCTAssertFalse(
                Qwen4ExpMoEGroupedPrefill.requested(off), "value \(off.debugDescription)")
        }
        XCTAssertFalse(Qwen4ExpMoEGroupedPrefill.requested(nil))
    }

    func testGeometryPlanAcceptsOnlyFlashNextTiledWindows() {
        func plan(
            batch: Int = 1, tokens: Int = 205, hidden: Int = 2560, dtype: DType = .bfloat16,
            experts: Int = 512, topK: Int = 10, normTopkProb: Bool = true,
            hasFusedGateUp: Bool = true
        ) -> Qwen4ExpMoEGroupedPrefill.Plan? {
            Qwen4ExpMoEGroupedPrefill.plan(
                batch: batch, tokens: tokens, hidden: hidden, dtype: dtype, experts: experts,
                topK: topK, normTopkProb: normTopkProb, hasFusedGateUp: hasFusedGateUp)
        }
        XCTAssertEqual(
            plan(),
            Qwen4ExpMoEGroupedPrefill.Plan(
                tokens: 205, assignments: 2050, maximumTiles: 576))
        // 204 tokens route 2040 assignments, below the 2048-assignment tile floor.
        XCTAssertNil(plan(tokens: 204))
        XCTAssertNotNil(plan(tokens: 205))
        XCTAssertNotNil(plan(tokens: 262_144))
        XCTAssertNil(plan(batch: 2))
        XCTAssertNil(plan(tokens: 0))
        for hidden in [2048, 2560 + 64] {
            XCTAssertNil(plan(hidden: hidden), "hidden \(hidden)")
        }
        for dtype in [DType.float16, .float32] {
            XCTAssertNil(plan(dtype: dtype), "dtype \(dtype)")
        }
        for experts in [256, 128, 0] {
            XCTAssertNil(plan(experts: experts), "experts \(experts)")
        }
        for topK in [8, 9, 11] {
            XCTAssertNil(plan(topK: topK), "topK \(topK)")
        }
        XCTAssertNil(plan(normTopkProb: false))
        XCTAssertNil(plan(hasFusedGateUp: false))
        // A3B geometry is the shared prefill dispatch's, never this one.
        XCTAssertNil(plan(hidden: 2048, experts: 256, topK: 8))
    }

    func testPlanTileBoundCoversCountingSortTileCounts() {
        for tokens in [205, 206, 300, 1_024, 2_048, 8_192, 32_768] {
            let plan = Qwen4ExpMoEGroupedPrefill.plan(
                batch: 1, tokens: tokens, hidden: 2560, dtype: .bfloat16, experts: 512,
                topK: 10, normTopkProb: true, hasFusedGateUp: true)
            guard let plan else {
                XCTFail("tokens \(tokens) did not plan")
                continue
            }
            // sum_e ceil(count_e / 32) is at most ceil(M / 32) + usedExperts - 1.
            let maximumSum = (plan.assignments + 31) / 32 + 511
            XCTAssertLessThanOrEqual(maximumSum, plan.maximumTiles, "tokens \(tokens)")
            XCTAssertEqual(
                plan.maximumTiles, (plan.assignments + 31) / 32 + 511, "tokens \(tokens)")
        }
    }

    func testGatherQMMKillSwitchGuard() {
        XCTAssertTrue(
            Qwen4ExpMoEGroupedPrefill.gatherQMMEnabled(environment: [:]))
        XCTAssertTrue(
            Qwen4ExpMoEGroupedPrefill.gatherQMMEnabled(
                environment: ["DARKBLOOM_QWEN4_GATHER_QMM": "1"]))
        for off in ["0", "false", "no", "off", " OFF "] {
            XCTAssertFalse(
                Qwen4ExpMoEGroupedPrefill.gatherQMMEnabled(
                    environment: ["DARKBLOOM_QWEN4_GATHER_QMM": off]), off)
        }
    }

    func testTaskLocalOverrideOnlyChangesTheSwitch() {
        Qwen4ExpMoEGroupedPrefill.$enabledOverride.withValue(true) {
            XCTAssertTrue(Qwen4ExpMoEGroupedPrefill.isEnabled)
        }
        Qwen4ExpMoEGroupedPrefill.$enabledOverride.withValue(false) {
            XCTAssertFalse(Qwen4ExpMoEGroupedPrefill.isEnabled)
        }
    }

    func testTileSourcesCarryTheExactGridAndRowMap() {
        let rowMap = Qwen4ExpMoEGroupedPrefill.tileSource(rowMap: true)
        let contiguous = Qwen4ExpMoEGroupedPrefill.tileSource(rowMap: false)
        XCTAssertTrue(rowMap.contains("constexpr bool ROW_MAP = true;"))
        XCTAssertTrue(contiguous.contains("constexpr bool ROW_MAP = false;"))
        for source in [rowMap, contiguous] {
            XCTAssertTrue(source.contains("constexpr int BM_MAX = 32;"))
            XCTAssertTrue(source.contains("constexpr int BK = 32;"))
            XCTAssertTrue(source.contains("constexpr int BN = 32;"))
            XCTAssertTrue(source.contains("constexpr int group_size = 64;"))
            XCTAssertTrue(source.contains("constexpr int bits = 4;"))
            XCTAssertTrue(source.contains("constexpr int TOPK = 10;"))
            XCTAssertTrue(source.contains("constexpr int bits = 4;"))
            XCTAssertTrue(source.contains("qwen4_moe_grouped_tile_qmm"))
            XCTAssertTrue(source.contains("const uint4 desc"))
            XCTAssertTrue(source.contains("mma_op.store_result_safe"))
            XCTAssertTrue(source.contains("num_els < BM || num_outs < BN"))
            XCTAssertTrue(source.contains("threadgroup_barrier"))
        }
        XCTAssertTrue(rowMap.contains("order[sorted_row_base + uint(bi)] / uint32_t(TOPK)"))
        XCTAssertTrue(rowMap.contains("if constexpr (ROW_MAP)"))
        XCTAssertFalse(rowMap.contains("atomic"), "the route order must stay deterministic")
    }

    // MARK: GPU kernels (opt-in device lane only)

    private func skipUnlessDeviceTests() throws {
        guard ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MOE_GROUPED_DEVICE_TESTS"] == "1"
        else {
            throw XCTSkip(
                "Qwen4ExpMoEGroupedPrefill: DARKBLOOM_QWEN4_MOE_GROUPED_DEVICE_TESTS not set")
        }
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("Qwen4ExpMoEGroupedPrefill: no GPU device")
        }
    }

    /// Deterministic Flash-Next-shaped assignments with ties and one expert
    /// spanning several 16/32-row tiles.
    private func skewedRouteValues(tokens: Int, seed: UInt64) -> [UInt32] {
        var state = seed
        func next() -> UInt32 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return UInt32(truncatingIfNeeded: state >> 32)
        }
        var values: [UInt32] = []
        values.reserveCapacity(tokens * 10)
        for token in 0 ..< tokens {
            for slot in 0 ..< 10 {
                let index = token * 10 + slot
                if index < 900 {
                    values.append(7)
                } else if index < 1_400 {
                    values.append(UInt32((token + slot) % 16))
                } else {
                    values.append(next() % 512)
                }
            }
        }
        return values
    }

    private func packedBank(
        experts: Int, outputs: Int, inputs: Int, seed: UInt64
    ) -> Qwen4ExpMoEGroupedPrefill.Bank {
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 3)
        let weight = MLXRandom.randInt(
            0 ..< Int32(1 << 30), [experts, outputs, inputs / 8], key: keys[0]
        ).asType(.uint32)
        let scales =
            (abs(MLXRandom.normal([experts, outputs, inputs / 64], key: keys[1])) * Float(0.004)
            + Float(0.008)).asType(.bfloat16)
        let biases = (scales.asType(.float32) * Float(-8)).asType(.bfloat16)
        eval(weight, scales, biases)
        return (weight, scales, biases, 4, 64)
    }

    func testRouteGroupMatchesStableArgsortAndTileList() throws {
        try skipUnlessDeviceTests()
        let tokens = 205
        let values = skewedRouteValues(tokens: tokens, seed: 0x51A7)
        let indices = MLXArray(values, [tokens, 10])
        let prepared = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.prepare(indices: indices, experts: 512, topK: 10))
        eval(prepared.order, prepared.inverse, prepared.tiles.list, prepared.tiles.count)

        // Host reference: stable argsort by (expert, flat index), inverse and
        // 32-row tiles in (first, expert, count, 0) layout.
        let orderReference = values.indices.sorted {
            values[$0] == values[$1] ? $0 < $1 : values[$0] < values[$1]
        }
        var inverseReference = [Int](repeating: 0, count: values.count)
        for (position, route) in orderReference.enumerated() {
            inverseReference[route] = position
        }
        var expectedTiles: [Int] = []
        var position = 0
        while position < orderReference.count {
            let expert = Int(values[orderReference[position]])
            var end = position
            while end < orderReference.count, Int(values[orderReference[end]]) == expert {
                end += 1
            }
            var start = position
            while start < end {
                let count = min(32, end - start)
                expectedTiles += [start, expert, count, 0]
                start += count
            }
            position = end
        }
        let order = hostInts(prepared.order)
        let inverse = hostInts(prepared.inverse)
        XCTAssertEqual(order, orderReference)
        XCTAssertEqual(inverse, inverseReference)
        let count = hostInts(prepared.tiles.count)
        XCTAssertEqual(count, [expectedTiles.count / 4])
        let tiles = hostInts(prepared.tiles.list)
        XCTAssertEqual(Array(tiles.prefix(expectedTiles.count)), expectedTiles)
        let sortedExperts = order.map { Int(values[$0]) }
        XCTAssertEqual(sortedExperts, sortedExperts.sorted())
        XCTAssertGreaterThanOrEqual(expectedTiles.count / 4, (2_050 + 31) / 32)
    }

    func testRowMapTileMatchesContiguousTileBitwise() throws {
        try skipUnlessDeviceTests()
        let tokens = 205
        let experts = 512
        let hidden = 128
        let outputDim = 128
        let indices = MLXArray(skewedRouteValues(tokens: tokens, seed: 0x51A8), [tokens, 10])
        let prepared = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.prepare(indices: indices, experts: experts, topK: 10))
        let assignments = tokens * 10
        let key = MLXRandom.key(0x51A9)
        let x = (MLXRandom.normal([tokens, hidden], key: key) * 0.8).asType(.bfloat16)
        let bank = packedBank(experts: experts, outputs: outputDim, inputs: hidden, seed: 0x51AA)
        let rowMap = prepared.order.floorDivide(10)
        let replicated = x[rowMap]
        eval(x, rowMap, replicated)
        let mapped = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.tileMatmul(
                x: x, order: prepared.order, assignments: assignments, tiles: prepared.tiles,
                weight: bank.weight, scales: bank.scales, biases: bank.biases,
                inputDim: hidden, outputDim: outputDim, rowMap: true))
        let contiguous = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.tileMatmul(
                x: replicated, order: prepared.order, assignments: assignments,
                tiles: prepared.tiles, weight: bank.weight, scales: bank.scales,
                biases: bank.biases, inputDim: hidden, outputDim: outputDim, rowMap: false))
        eval(mapped, contiguous)
        assertBitIdentical(mapped, contiguous, "row-mapped grouped tiles")
    }

    func testGroupedRoutedMatchesContiguousPipelineBitwise() throws {
        try skipUnlessDeviceTests()
        let tokens = 205
        let experts = 512
        let hidden = 128
        let intermediate = 64
        let indices = MLXArray(skewedRouteValues(tokens: tokens, seed: 0x51B0), [tokens, 10])
        let weights =
            (MLXRandom.normal(
                [tokens, 10], key: MLXRandom.key(0x51B1)) * 0.5).asType(.bfloat16)
        let x =
            (MLXRandom.normal(
                [tokens, hidden], key: MLXRandom.key(0x51B2)) * 0.8).asType(.bfloat16)
        let gateUp = packedBank(
            experts: experts, outputs: 2 * intermediate, inputs: hidden, seed: 0x51B3)
        let down = packedBank(
            experts: experts, outputs: hidden, inputs: intermediate, seed: 0x51B4)
        let banks = Qwen4ExpMoEGroupedPrefill.Banks(gateUp: gateUp, down: down)
        let routed = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.routed(
                x: x, routeIDs: indices, weights: weights, banks: banks, experts: experts,
                topK: 10, hidden: hidden, intermediate: intermediate))
        let prepared = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.prepare(indices: indices, experts: experts, topK: 10))
        let assignments = tokens * 10
        let replicated = x[prepared.order.floorDivide(10)]
        let gateUpReference = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.tileMatmul(
                x: replicated, order: prepared.order, assignments: assignments,
                tiles: prepared.tiles, weight: gateUp.weight, scales: gateUp.scales,
                biases: gateUp.biases, inputDim: hidden, outputDim: 2 * intermediate,
                rowMap: false))
        let activated = compiledSiluProduct(
            gateUpReference[.ellipsis, ..<intermediate], gateUpReference[.ellipsis, intermediate...]
        )
        let downReference = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.tileMatmul(
                x: activated, order: prepared.order, assignments: assignments,
                tiles: prepared.tiles, weight: down.weight, scales: down.scales,
                biases: down.biases, inputDim: intermediate, outputDim: hidden, rowMap: false))
        let reference = weightedExpertUnsort(
            sortedOutputs: downReference, inverseOrder: prepared.inverse, weights: weights)
        eval(routed, reference)
        assertBitIdentical(routed, reference, "grouped routed pipeline")
    }

    // MARK: Parent and full-block parity (opt-in device lane only)

    func testHookCallSitesAreAdditiveFallbacks() throws {
        let source = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Libraries/MLXLLM/Models/Qwen4Exp.swift")
        let text = try String(contentsOf: source, encoding: .utf8)
        XCTAssertTrue(text.contains("?? Qwen4ExpMoEGroupedPrefill.apply(mlp, mlpMixed)"))
        XCTAssertTrue(text.contains("?? Qwen4ExpMoEGroupedPrefill.apply(mlp, x)"))
        XCTAssertEqual(
            text.components(separatedBy: "Qwen4ExpMoEGroupedPrefill.apply(mlp,").count - 1, 2,
            "the grouped prefill hook must remain an optional fallback at both MoE call sites")
    }

    private func tiledPackedBank(
        experts: Int, outputs: Int, inputs: Int, seed: UInt64
    ) -> Qwen4ExpMoEGroupedPrefill.Bank {
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 3)
        let base = MLXRandom.randInt(
            0 ..< Int32(1 << 30), [8, outputs, inputs / 8], key: keys[0]
        ).asType(.uint32)
        let weight = tiled(base, repetitions: [experts / 8, 1, 1])
        let scales =
            (abs(MLXRandom.normal([experts, outputs, inputs / 64], key: keys[1])) * Float(0.004)
            + Float(0.008)).asType(.bfloat16)
        let biases = (scales.asType(.float32) * Float(-8)).asType(.bfloat16)
        eval(weight, scales, biases)
        return (weight, scales, biases, 4, 64)
    }

    /// Production Flash-Next geometry: the grouped row-map/contiguous tiles
    /// are bit-identical to the parent `Qwen4ExpGatherQMM.tryMatmul` tile
    /// kernel on the same packed gate/up and down banks and sorted rows.
    func testParentGatherQMMTilesMatchGroupedTilesBitwise() throws {
        try skipUnlessDeviceTests()
        let tokens = 205
        let assignments = tokens * 10
        let hidden = 2560
        let intermediate = 640
        let experts = 512
        let values = skewedRouteValues(tokens: tokens, seed: 0x51C0)
        let routeIDs = MLXArray(values, [tokens, 10])
        let prepared = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.prepare(indices: routeIDs, experts: experts, topK: 10))
        let x =
            (MLXRandom.normal(
                [tokens, hidden], key: MLXRandom.key(0x51C1)) * 0.8).asType(.bfloat16)
        let gateUp = tiledPackedBank(
            experts: experts, outputs: 2 * intermediate, inputs: hidden, seed: 0x51C2)
        let down = tiledPackedBank(
            experts: experts, outputs: hidden, inputs: intermediate, seed: 0x51C3)
        let tokenRows = prepared.order.floorDivide(10)
        let sortedX = x[tokenRows]
        let sortedIDs = routeIDs.flattened()[prepared.order]
        eval(x, sortedX, sortedIDs, prepared.order, prepared.tiles.list, prepared.tiles.count)

        let mapped = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.tileMatmul(
                x: x, order: prepared.order, assignments: assignments, tiles: prepared.tiles,
                weight: gateUp.weight, scales: gateUp.scales, biases: gateUp.biases,
                inputDim: hidden, outputDim: 2 * intermediate, rowMap: true))
        let contiguous = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.tileMatmul(
                x: sortedX, order: prepared.order, assignments: assignments,
                tiles: prepared.tiles, weight: gateUp.weight, scales: gateUp.scales,
                biases: gateUp.biases, inputDim: hidden, outputDim: 2 * intermediate,
                rowMap: false))
        let parentGateUp = try XCTUnwrap(
            Qwen4ExpGatherQMM.tryMatmul(
                x: sortedX, indices: sortedIDs, weight: gateUp.weight, scales: gateUp.scales,
                affineBiases: gateUp.biases, sorted: true, bits: 4, groupSize: 64,
                mode: .affine), "parent gather-QMM refused the Flash-Next gate/up geometry")
        eval(mapped, contiguous, parentGateUp)
        assertBitIdentical(mapped, parentGateUp, "row-map gate/up vs parent Qwen4ExpGatherQMM")
        assertBitIdentical(contiguous, parentGateUp, "contiguous gate/up vs parent GatherQMM")

        let activated = compiledSiluProduct(
            mapped[.ellipsis, ..<intermediate], mapped[.ellipsis, intermediate...])
        let downGrouped = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.tileMatmul(
                x: activated, order: prepared.order, assignments: assignments,
                tiles: prepared.tiles, weight: down.weight, scales: down.scales,
                biases: down.biases, inputDim: intermediate, outputDim: hidden, rowMap: false))
        let parentDown = try XCTUnwrap(
            Qwen4ExpGatherQMM.tryMatmul(
                x: activated, indices: sortedIDs, weight: down.weight, scales: down.scales,
                affineBiases: down.biases, sorted: true, bits: 4, groupSize: 64, mode: .affine),
            "parent gather-QMM refused the Flash-Next down geometry")
        eval(downGrouped, parentDown)
        assertBitIdentical(downGrouped, parentDown, "down tiles vs parent Qwen4ExpGatherQMM")
        Memory.clearCache()
    }

    /// Full Flash-Next sparse MoE block at production geometry: the grouped
    /// prefill output is bit-identical to the parent `Qwen35SparseMoeBlock`
    /// graph, and turning the switch off or missing the token floor returns
    /// nil without touching the route/tile counters.
    ///
    /// This fixture allocates the production routed bank (~20 GB during the
    /// dense-to-quantized construction), so it stays in the opt-in device lane.
    func testFullFlashNextBlockParityAndOffHook() throws {
        try skipUnlessDeviceTests()
        let block = try flashNextMoE(seed: 0x72B0)
        let x = withRandomState(MLXRandom.RandomState(seed: 0x72B1)) {
            (MLXRandom.normal([1, 205, 2560]) * 0.8).asType(.bfloat16)
        }
        eval(x)

        let before = Qwen4ExpMoEGroupedPrefill.snapshot()
        let off = Qwen4ExpMoEGroupedPrefill.$enabledOverride.withValue(false) {
            Qwen4ExpMoEGroupedPrefill.apply(block, x)
        }
        XCTAssertNil(off, "the switch off must keep the parent block")
        let afterOff = Qwen4ExpMoEGroupedPrefill.snapshot()
        XCTAssertEqual(afterOff.calls, before.calls)
        XCTAssertEqual(afterOff.routeGroups, before.routeGroups)
        XCTAssertEqual(afterOff.tileLaunches, before.tileLaunches)

        let grouped = try XCTUnwrap(
            Qwen4ExpMoEGroupedPrefill.$enabledOverride.withValue(true) {
                Qwen4ExpMoEGroupedPrefill.apply(block, x)
            }, "grouped prefill refused the full Flash-Next block")
        let afterOn = Qwen4ExpMoEGroupedPrefill.snapshot()
        XCTAssertEqual(afterOn.calls, before.calls + 1)
        XCTAssertEqual(afterOn.routeGroups, before.routeGroups + 1)
        XCTAssertEqual(afterOn.tileLaunches, before.tileLaunches + 2)
        let reference = block(x)
        eval(grouped, reference)
        assertBitIdentical(grouped, reference, "full Flash-Next MoE block")

        let short = MLXArray.zeros([1, 204, 2560], dtype: .bfloat16)
        let afterOnSnapshot = Qwen4ExpMoEGroupedPrefill.snapshot()
        let tooShort = Qwen4ExpMoEGroupedPrefill.$enabledOverride.withValue(true) {
            Qwen4ExpMoEGroupedPrefill.apply(block, short)
        }
        XCTAssertNil(tooShort, "204 tokens route 2040 assignments, below the tile floor")
        let afterShort = Qwen4ExpMoEGroupedPrefill.snapshot()
        XCTAssertEqual(afterShort.calls, afterOnSnapshot.calls)
        XCTAssertEqual(afterShort.routeGroups, afterOnSnapshot.routeGroups)
        XCTAssertEqual(afterShort.tileLaunches, afterOnSnapshot.tileLaunches)
        Memory.clearCache()
    }

    private func flashNextMoE(seed: UInt64) throws -> Qwen35SparseMoeBlock {
        let json = """
            {
                "model_type": "qwen3_5_text", "hidden_size": 2560, "num_hidden_layers": 1,
                "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                "linear_num_value_heads": 32, "linear_num_key_heads": 16,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "vocab_size": 64, "full_attention_interval": 4,
                "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640, "norm_topk_prob": true
            }
            """
        let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data(json.utf8))
        let block = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let block = Qwen35SparseMoeBlock(
                config, fuseGateUp: true, weightedReductionProfile: .qwen4ProductionSwiGLU)
            block.update(
                parameters: ModuleParameters.unflattened(
                    block.parameters().flattened().map { ($0.0, ($0.1 * 0.5).asType(.bfloat16)) }))
            return block
        }
        quantize(model: block) { path, _ -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
            if path == "gate" { return nil }
            if path.hasPrefix("switch_mlp") { return (64, 4, .affine) }
            if path.hasPrefix("shared_expert.") { return (128, 8, .affine) }
            return (64, 8, .affine)
        }
        eval(block)
        return block
    }
}
