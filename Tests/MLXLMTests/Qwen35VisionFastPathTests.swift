// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import XCTest

@testable import MLXVLM

final class Qwen35VisionFastPathTests: XCTestCase {
    func testGridRequiresExactFrameRowsAndCompleteMergeTiles() {
        typealias Grid = Qwen35VisionFastPath.Grid
        let pair = [Grid(t: 2, h: 4, w: 6), Grid(t: 1, h: 2, w: 2)]
        XCTAssertTrue(Qwen35VisionFastPath.matchesGrid(pair, merge: 2, rows: 52))
        for rows in [0, 51, 53, Int.max] {
            XCTAssertFalse(Qwen35VisionFastPath.matchesGrid(pair, merge: 2, rows: rows))
        }
        for grid in [Grid(t: 1, h: 3, w: 4), Grid(t: 0, h: 2, w: 2), Grid(t: .max, h: 4, w: 2)] {
            XCTAssertFalse(Qwen35VisionFastPath.matchesGrid([grid], merge: 2, rows: 12))
        }
        XCTAssertFalse(Qwen35VisionFastPath.matchesGrid(pair, merge: 0, rows: 52))
    }

    private final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        private var value = 0

        func increment() {
            lock.lock()
            value += 1
            lock.unlock()
        }

        var count: Int {
            lock.lock()
            defer { lock.unlock() }
            return value
        }
    }

    private func visionConfiguration(
        modelType: String = "qwen3_5", depth: Int = 2, deepstack: [Int] = []
    ) throws -> Qwen3VLConfiguration.VisionConfiguration {
        let object: [String: Any] = [
            "model_type": modelType,
            "depth": depth,
            "hidden_size": 16,
            "intermediate_size": 32,
            "out_hidden_size": 16,
            "num_heads": 2,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": deepstack,
        ]
        return try JSONDecoder().decode(
            Qwen3VLConfiguration.VisionConfiguration.self,
            from: JSONSerialization.data(withJSONObject: object))
    }

    private func makeTower(
        modelType: String = "qwen3_5", depth: Int = 2, deepstack: [Int] = [],
        seed: UInt64 = 17
    ) throws -> Qwen3VLVision.VisionModel {
        let model = Qwen3VLVision.VisionModel(
            try visionConfiguration(modelType: modelType, depth: depth, deepstack: deepstack))
        SyntheticModel.randomize(model, seed: seed)
        return model
    }

    private func pixels(rows: Int, seed: UInt64 = 9) -> MLXArray {
        let value = MLXRandom.normal([rows, 96], key: MLXRandom.key(seed))
        eval(value)
        return value
    }

    private func bits(_ values: [Float]) -> [UInt32] {
        values.map(\.bitPattern)
    }

    // MARK: - Switch and scope

    func testEnvironmentParserAcceptsOnWordsOnly() {
        let flag = Qwen35VisionFastPath.envFlag
        XCTAssertEqual(flag, "DARKBLOOM_QWEN35_VISION_FAST_PATH")
        for raw in ["1", "true", "YES", " On ", "\ttrue\n"] {
            XCTAssertTrue(
                Qwen35VisionFastPath.enabled(environment: [flag: raw]), "expected on for \(raw)")
        }
        for raw in ["", "0", "false", "no", "off", "enabled", "2", "onoff"] {
            XCTAssertFalse(
                Qwen35VisionFastPath.enabled(environment: [flag: raw]),
                "expected off for \(raw)")
        }
        XCTAssertFalse(Qwen35VisionFastPath.enabled(environment: [:]))
    }

    func testScopeGateIsQwen35FamilyVisionContractsAndKnownChipFamilies() {
        for modelType in [
            "qwen3_5", "qwen3_5_vision", "qwen3_5_moe", "qwen3_5_moe_vision",
            "qwen3_6", "qwen3_6_vision", "qwen3_6_moe", "qwen3_6_moe_vision",
            "qwen3_8", "qwen3_8_vision", "qwen3_8_moe", "qwen3_8_moe_vision",
            "qwen4_moe_vision",
        ] {
            for family in [15, 16, 17] {
                XCTAssertTrue(
                    Qwen35VisionFastPath.supports(
                        visionModelType: modelType, chipFamily: family, enabled: true),
                    "\(modelType) family \(family)")
            }
        }
        for modelType in [
            "qwen3_vl", "qwen3_vl_moe", "qwen4_exp", "qwen4_moe", "qwen4_moe_text",
            "prism_hadamard_qwen35", "qwen3_5_text", "gemma4", "", "unknown",
        ] {
            XCTAssertFalse(
                Qwen35VisionFastPath.supports(
                    visionModelType: modelType, chipFamily: 17, enabled: true),
                "out-of-scope model \(modelType)")
        }
        for family in [0, 12, 13, 14, 18, 99] {
            XCTAssertFalse(
                Qwen35VisionFastPath.supports(
                    visionModelType: "qwen3_5", chipFamily: family, enabled: true),
                "out-of-scope family \(family)")
        }
        XCTAssertFalse(
            Qwen35VisionFastPath.supports(
                visionModelType: "qwen3_5", chipFamily: 17, enabled: false))
    }

    /// Unset, both vision switches are on for Qwen4-35B-A3B on an M5 Ultra only;
    /// a set value decides everywhere the fast path is supported.
    func testUnsetSwitchesAreOnForQwen4OnM5UltraOnly() {
        func tables(_ type: String, _ gpu: String, _ value: String?) -> Bool {
            Qwen35VisionFastPath.enabled(
                environment: value.map { [Qwen35VisionFastPath.envFlag: $0] } ?? [:],
                visionModelType: type, gpu: gpu)
        }
        func head72(_ type: String, _ gpu: String, _ value: String?) -> Bool {
            Qwen3VLVisionFusedSDPA.enabled(
                forVisionModelType: type,
                environment: value.map { [Qwen3VLVisionFusedSDPA.flag: $0] } ?? [:],
                gpu: gpu)
        }
        let (ultra, max) = ("applegpu_g17d", "applegpu_g17s")
        for enabled in [tables, head72] {
            XCTAssertTrue(enabled("qwen4_moe_vision", ultra, nil))
            XCTAssertTrue(enabled("qwen4_moe_vision", ultra, "1"))
            XCTAssertTrue(enabled("qwen4_moe_vision", max, "1"))
            for off in ["0", "false", "no", " OFF ", ""] {
                XCTAssertFalse(enabled("qwen4_moe_vision", ultra, off), off)
            }
            for gpu in [
                max, "applegpu_g17p", "applegpu_g16s", "applegpu_g15d", "applegpu_g18d", "",
            ] {
                XCTAssertFalse(enabled("qwen4_moe_vision", gpu, nil), gpu)
            }
            for type in [
                "qwen3_5", "qwen3_6_moe", "qwen3_8_moe_vision", "qwen3_vl", "qwen4_exp", "",
            ] {
                XCTAssertFalse(enabled(type, ultra, nil), type)
            }
            XCTAssertTrue(enabled("qwen3_5", ultra, "1"))
        }
    }

    /// A Qwen4 tower as a checkpoint builds it (nothing overridden) against
    /// the parent path, bit for bit, at the production head dim 72.
    func testQwen4DefaultTowerMatchesParent() throws {
        let object: [String: Any] = [
            "model_type": "qwen4_moe_vision", "depth": 2, "hidden_size": 144,
            "intermediate_size": 288, "out_hidden_size": 32, "num_heads": 2, "patch_size": 4,
            "spatial_merge_size": 2, "temporal_patch_size": 2, "num_position_embeddings": 16,
            "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": [],
        ]
        let configuration = try JSONDecoder().decode(
            Qwen3VLConfiguration.VisionConfiguration.self,
            from: JSONSerialization.data(withJSONObject: object))
        func tower() -> Qwen3VLVision.VisionModel {
            let model = Qwen3VLVision.VisionModel(configuration)
            SyntheticModel.randomize(model, seed: 31)
            model.update(parameters: model.mapParameters { $0.asType(.bfloat16) })
            return model
        }
        let onUltra = GPU.deviceInfo().architecture == "applegpu_g17d"
        let model = tower()
        XCTAssertEqual(model.fastPathEnabled, onUltra)
        XCTAssertEqual(model.blocks.map(\.attention.fusedHead72), [onUltra, onUltra])
        // Below and above the 512 patches from which MLX pads the head
        // dimension for the neural accelerators, aligned to 64 or not.
        for grid in [THW(1, 2, 2), THW(1, 14, 10), THW(1, 22, 24), THW(1, 30, 26), THW(1, 32, 32)] {
            let input = pixels(rows: grid.product).asType(.bfloat16)
            let parent = Qwen35VisionFastPathRuntime.$enabledOverride.withValue(false) {
                Qwen3VLVisionFusedSDPA.$enabledOverride.withValue(false) {
                    let output = tower()(input, gridTHW: [grid]).0
                    eval(output)
                    return output
                }
            }
            let output = model(input, gridTHW: [grid]).0
            XCTAssertEqual(output.shape, parent.shape)
            XCTAssertEqual(
                bits(output.asType(.float32).asArray(Float.self)),
                bits(parent.asType(.float32).asArray(Float.self)), "\(grid)")
        }
    }

    func testRuntimeScopeBypassesDisallowedModelTypeWithOverride() throws {
        let disallowed = Qwen35VisionFastPathRuntime.$enabledOverride.withValue(true) {
            Qwen35VisionFastPathRuntime.enabled(forVisionModelType: "qwen3_vl")
        }
        let allowed = Qwen35VisionFastPathRuntime.$enabledOverride.withValue(true) {
            Qwen35VisionFastPathRuntime.enabled(forVisionModelType: "qwen3_5")
        }
        let off = Qwen35VisionFastPathRuntime.$enabledOverride.withValue(false) {
            Qwen35VisionFastPathRuntime.enabled(forVisionModelType: "qwen3_5")
        }
        XCTAssertFalse(disallowed)
        XCTAssertTrue(allowed)
        XCTAssertFalse(off)
        XCTAssertFalse(
            Qwen35VisionFastPathRuntime.enabled(forVisionModelType: "qwen3_5"))
    }

    // MARK: - Host tables equal the parent MLX expressions

    func testCornerTablesEqualParentPositionalIndicesAndWeights() throws {
        let grids = [
            Qwen35VisionFastPath.Grid(t: 1, h: 4, w: 4),
            Qwen35VisionFastPath.Grid(t: 1, h: 6, w: 2),
            Qwen35VisionFastPath.Grid(t: 1, h: 3, w: 5),
        ]
        let numGridPerSide = 4
        let maxIndex = numGridPerSide - 1

        var parentIndices: [[MLXArray]] = Array(repeating: [], count: 4)
        var parentWeights: [[MLXArray]] = Array(repeating: [], count: 4)
        for grid in grids {
            let h = grid.h
            let w = grid.w
            var hLinspace = MLXArray(0 ..< h).asType(.float32)
            hLinspace = hLinspace * MLXArray(Float(maxIndex)) / MLXArray(Float(max(1, h - 1)))
            var wLinspace = MLXArray(0 ..< w).asType(.float32)
            wLinspace = wLinspace * MLXArray(Float(maxIndex)) / MLXArray(Float(max(1, w - 1)))
            let hFloor = hLinspace.asType(.int32)
            let hCeil = minimum(hFloor + 1, maxIndex)
            let dh = hLinspace - hFloor.asType(.float32)
            let wFloor = wLinspace.asType(.int32)
            let wCeil = minimum(wFloor + 1, maxIndex)
            let dw = wLinspace - wFloor.asType(.float32)
            let hFloorExpanded = expandedDimensions(hFloor, axis: 1)
            let hCeilExpanded = expandedDimensions(hCeil, axis: 1)
            let wFloorExpanded = expandedDimensions(wFloor, axis: 0)
            let wCeilExpanded = expandedDimensions(wCeil, axis: 0)
            let baseH = hFloorExpanded * numGridPerSide
            let baseHCeil = hCeilExpanded * numGridPerSide
            parentIndices[0].append((baseH + wFloorExpanded).flattened())
            parentIndices[1].append((baseH + wCeilExpanded).flattened())
            parentIndices[2].append((baseHCeil + wFloorExpanded).flattened())
            parentIndices[3].append((baseHCeil + wCeilExpanded).flattened())
            let dhExpanded = expandedDimensions(dh, axis: 1)
            let dwExpanded = expandedDimensions(dw, axis: 0)
            parentWeights[0].append(((1 - dhExpanded) * (1 - dwExpanded)).flattened())
            parentWeights[1].append(((1 - dhExpanded) * dwExpanded).flattened())
            parentWeights[2].append((dhExpanded * (1 - dwExpanded)).flattened())
            parentWeights[3].append((dhExpanded * dwExpanded).flattened())
        }

        let tables = Qwen35VisionFastPath.cornerTables(
            grids: grids, numGridPerSide: numGridPerSide)
        XCTAssertEqual(tables.gridSizes, grids.map { $0.h * $0.w })
        for corner in 0 ..< 4 {
            let expectedIndices = concatenated(parentIndices[corner], axis: 0).asType(.int32)
            let expectedWeights = concatenated(parentWeights[corner], axis: 0)
            let actualIndices = MLXArray(tables.indices[corner])
            let actualWeights = MLXArray(tables.weights[corner])
            eval(expectedIndices, expectedWeights, actualIndices, actualWeights)
            XCTAssertEqual(
                actualIndices.asArray(Int32.self), expectedIndices.asArray(Int32.self),
                "corner \(corner) indices")
            XCTAssertEqual(
                bits(actualWeights.asArray(Float.self)),
                bits(expectedWeights.asArray(Float.self)),
                "corner \(corner) weights")
        }
    }

    func testRotaryCoordinatesEqualParentCoordinateConstruction() throws {
        let merge = 2
        let grids = [
            Qwen35VisionFastPath.Grid(t: 1, h: 4, w: 6),
            Qwen35VisionFastPath.Grid(t: 3, h: 4, w: 4),
            Qwen35VisionFastPath.Grid(t: 1, h: 2, w: 2),
        ]

        var allCoords: [MLXArray] = []
        let mergeScalar = MLXArray(Int32(merge))
        for grid in grids {
            let mergedH = grid.h / merge
            let mergedW = grid.w / merge
            var blockRows = MLXArray(0 ..< mergedH).asType(.int32)
            blockRows = blockRows.reshaped([mergedH, 1, 1, 1])
            var blockCols = MLXArray(0 ..< mergedW).asType(.int32)
            blockCols = blockCols.reshaped([1, mergedW, 1, 1])
            let intra = MLXArray(0 ..< merge).asType(.int32)
            let intraRow = intra.reshaped([1, 1, merge, 1])
            let intraCol = intra.reshaped([1, 1, 1, merge])
            var hIndex = blockRows * mergeScalar + intraRow
            var wIndex = blockCols * mergeScalar + intraCol
            hIndex = broadcast(hIndex, to: [mergedH, mergedW, merge, merge])
            wIndex = broadcast(wIndex, to: [mergedH, mergedW, merge, merge])
            var coords = stacked([hIndex.flattened(), wIndex.flattened()], axis: -1)
            if grid.t > 1 {
                coords = tiled(coords, repetitions: [grid.t, 1])
            }
            allCoords.append(coords)
        }
        let parent = concatenated(allCoords, axis: 0)
        let expectedH = parent[0..., 0].asType(.int32)
        let expectedW = parent[0..., 1].asType(.int32)

        let actual = Qwen35VisionFastPath.rotaryCoordinates(grids: grids, merge: merge)
        eval(expectedH, expectedW)
        XCTAssertEqual(actual.h, expectedH.asArray(Int32.self))
        XCTAssertEqual(actual.w, expectedW.asArray(Int32.self))
    }

    func testSegmentBoundariesEqualParentCumulativeSequenceLengths() throws {
        let grids = [
            Qwen35VisionFastPath.Grid(t: 1, h: 4, w: 4),
            Qwen35VisionFastPath.Grid(t: 2, h: 6, w: 4),
            Qwen35VisionFastPath.Grid(t: 3, h: 2, w: 8),
        ]
        var seqLengths: [MLXArray] = []
        for grid in grids {
            let perFrame = grid.h * grid.w
            seqLengths.append(tiled(MLXArray(perFrame), repetitions: [grid.t]))
        }
        let cumSum = concatenated(seqLengths).asType(.int32).cumsum()
        let parent = padded(
            cumSum, widths: [IntOrPair((1, 0))], mode: .constant,
            value: MLXArray(0, dtype: cumSum.dtype))
        eval(parent)
        XCTAssertEqual(
            Qwen35VisionFastPath.segmentBoundaries(grids: grids),
            parent.asArray(Int32.self).map(Int.init))
        XCTAssertEqual(Qwen35VisionFastPath.segmentBoundaries(grids: []), [0])
    }

    func testSharedRotaryTableApplyEqualsParentApplyRotary() throws {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let freqs = MLXRandom.normal([8, 4], dtype: .float32, key: MLXRandom.key(3))
            let tensor = MLXRandom.normal([8, 2, 8], dtype: dtype, key: MLXRandom.key(5))
            let actual = Qwen35VisionFastPathRuntime.RotaryTable(freqs: freqs).apply(tensor)
            let expected = Qwen3VLVision.applyRotary(tensor, freqs: freqs)
            eval(actual, expected)
            XCTAssertEqual(bits(actual.asArray(Float.self)), bits(expected.asArray(Float.self)))
        }
    }

    func testRotatedLayoutEqualsTheStepsItReplaces() throws {
        for dtype in [DType.bfloat16, .float16, .float32] {
            for (rows, heads, headDim, width) in [
                (1, 2, 8, 8), (37, 16, 72, 72), (300, 16, 72, 80), (1200, 16, 72, 72),
            ] {
                let joint =
                    MLXRandom.normal(
                        [rows, 3 * heads * headDim], dtype: .float32, key: MLXRandom.key(7)
                    ).asType(dtype) * 3
                let table = Qwen35VisionFastPathRuntime.RotaryTable(
                    freqs: MLXRandom.normal([rows, headDim / 2], key: MLXRandom.key(8)) * 9)
                let parts = joint.reshaped(rows, 3, heads, headDim)
                func laidOut(_ part: Int, rotated: Bool) -> MLXArray {
                    let one = parts[0..., part, 0..., 0...]
                    let turned = (rotated ? table.apply(one) : one)
                        .reshaped(1, rows, heads, headDim).transposed(0, 2, 1, 3)
                    return padded(turned, widths: [0, 0, 0, .init((0, width - headDim))])
                }
                let made = QwenVisionRotatedQKV.layout(
                    joint, table: table, heads: heads, headDim: headDim, width: width)
                for (actual, expected) in [
                    (made.queries, laidOut(0, rotated: true)),
                    (made.keys, laidOut(1, rotated: true)),
                    (made.values, laidOut(2, rotated: false)),
                ] {
                    XCTAssertEqual(actual.shape, expected.shape)
                    XCTAssertEqual(
                        bits(actual.asType(.float32).asArray(Float.self)),
                        bits(expected.asType(.float32).asArray(Float.self)),
                        "\(dtype) \(rows) rows, width \(width)")
                }
            }
        }
    }

    // MARK: - Tower parity and dispatch proof

    /// Whole towers with and without `QwenVisionRotatedQKV`, several images in one call too.
    func testTowerWithTheRotatedLayoutMatchesBitForBit() throws {
        let object: [String: Any] = [
            "model_type": "qwen4_moe_vision", "depth": 2, "hidden_size": 144,
            "intermediate_size": 288, "out_hidden_size": 32, "num_heads": 2, "patch_size": 4,
            "spatial_merge_size": 2, "temporal_patch_size": 2, "num_position_embeddings": 16,
            "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": [],
        ]
        let configuration = try JSONDecoder().decode(
            Qwen3VLConfiguration.VisionConfiguration.self,
            from: JSONSerialization.data(withJSONObject: object))
        XCTAssertFalse(QwenVisionRotatedQKV.enabled, "off by default")
        for head72 in [true, false] {
            try Qwen35VisionFastPathRuntime.$enabledOverride.withValue(true) {
                try Qwen3VLVisionFusedSDPA.$enabledOverride.withValue(head72) {
                    let model = Qwen3VLVision.VisionModel(configuration)
                    SyntheticModel.randomize(model, seed: 31)
                    model.update(parameters: model.mapParameters { $0.asType(.bfloat16) })
                    XCTAssertTrue(model.fastPathEnabled)
                    for grids in [
                        [THW(1, 2, 2)], [THW(1, 14, 10)], [THW(1, 30, 40)], [THW(1, 54, 72)],
                        [THW(1, 14, 10), THW(1, 30, 26), THW(2, 4, 4)],
                    ] {
                        let rows = grids.reduce(0) { $0 + $1.product }
                        let input = pixels(rows: rows).asType(.bfloat16)
                        let expected = model(input, gridTHW: grids).0
                        eval(expected)
                        let before = CBv2WayCounts.bySize(.visionLayout).values.reduce(0, +)
                        let actual = QwenVisionRotatedQKV.$override.withValue(true) {
                            model(input, gridTHW: grids).0
                        }
                        XCTAssertEqual(
                            CBv2WayCounts.bySize(.visionLayout).values.reduce(0, +) - before, 2,
                            "one per block")
                        XCTAssertEqual(
                            bits(actual.asType(.float32).asArray(Float.self)),
                            bits(expected.asType(.float32).asArray(Float.self)), "\(grids)")
                    }
                }
            }
        }
    }

    func testTowerOutputsAndDeepstackMatchParentOffVsOn() throws {
        let counter = Counter()
        let grids = [THW(1, 4, 4), THW(1, 4, 2), THW(2, 4, 4)]
        let rows = grids.reduce(0) { $0 + $1.t * $1.h * $1.w }
        let input = pixels(rows: rows)

        let offModel = try makeTower(deepstack: [0], seed: 21)
        let off = Qwen35VisionFastPathRuntime.$enabledOverride.withValue(false) {
            offModel(input, gridTHW: grids)
        }

        var on: (MLXArray, [MLXArray])?
        let probe: @Sendable () -> Void = { counter.increment() }
        Qwen35VisionFastPathRuntime.$rotaryTableBuiltProbe.withValue(
            probe,
            operation: {
                Qwen35VisionFastPathRuntime.$enabledOverride.withValue(true) {
                    let model = try? makeTower(deepstack: [0], seed: 21)
                    XCTAssertNotNil(model)
                    XCTAssertEqual(model?.fastPathEnabled, true)
                    on = model?(input, gridTHW: grids)
                }
            })

        XCTAssertEqual(counter.count, 1, "fast path must build its table once per forward")
        let onResult = try XCTUnwrap(on)
        eval(off.0, onResult.0)
        XCTAssertEqual(off.0.shape, onResult.0.shape)
        XCTAssertEqual(
            bits(off.0.asArray(Float.self)), bits(onResult.0.asArray(Float.self)))
        XCTAssertEqual(off.1.count, onResult.1.count)
        for (expected, actual) in zip(off.1, onResult.1) {
            eval(expected, actual)
            XCTAssertEqual(bits(expected.asArray(Float.self)), bits(actual.asArray(Float.self)))
        }
    }

    /// Every other Qwen tower keeps its steps, whatever the switch says.
    func testRotatedLayoutIsForQwen4Only() throws {
        let grids = [THW(1, 4, 4)]
        let input = pixels(rows: 16)
        try Qwen35VisionFastPathRuntime.$enabledOverride.withValue(true) {
            try QwenVisionRotatedQKV.$override.withValue(true) {
                for (type, blocks) in [("qwen3_5", 0), ("qwen4_moe_vision", 2)] {
                    let model = try makeTower(modelType: type)
                    XCTAssertTrue(model.fastPathEnabled, type)
                    let before = CBv2WayCounts.bySize(.visionLayout).values.reduce(0, +)
                    eval(model(input, gridTHW: grids).0)
                    let after = CBv2WayCounts.bySize(.visionLayout).values.reduce(0, +)
                    XCTAssertEqual(Int(after - before), blocks, type)
                }
            }
        }
    }

    func testDisallowedModelTypeNeverRunsFastPath() throws {
        let counter = Counter()
        let input = pixels(rows: 16)
        let grids = [THW(1, 4, 4)]
        let probe: @Sendable () -> Void = { counter.increment() }
        Qwen35VisionFastPathRuntime.$rotaryTableBuiltProbe.withValue(
            probe,
            operation: {
                Qwen35VisionFastPathRuntime.$enabledOverride.withValue(true) {
                    let model = try? makeTower(modelType: "qwen3_vl", seed: 23)
                    XCTAssertEqual(model?.fastPathEnabled, false)
                    if let model {
                        let output = model(input, gridTHW: grids)
                        eval(output.0)
                        XCTAssertEqual(output.0.shape, [4, 16])
                    }
                }
            })
        XCTAssertEqual(counter.count, 0)
    }

    func testEnabledVisionModelMarksRouteAtConstruction() throws {
        let enabled = Qwen35VisionFastPathRuntime.$enabledOverride.withValue(true) {
            try? makeTower(modelType: "qwen3_8", seed: 4)
        }
        let disabled = Qwen35VisionFastPathRuntime.$enabledOverride.withValue(false) {
            try? makeTower(modelType: "qwen3_8", seed: 4)
        }
        XCTAssertEqual(enabled?.fastPathEnabled, true)
        XCTAssertEqual(disabled?.fastPathEnabled, false)
    }
}
