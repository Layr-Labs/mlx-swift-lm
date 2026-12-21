#if canImport(Metal)
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM

/// Machine-readable receipt lines consumed by
/// `scripts/gemma4_multirow_qmv_geometry_probe.py`. Keep the key order and
/// field names in sync with that script's expected matrix.
private func qmvProbeLine(_ fields: [(String, String)]) {
    let body = fields.map { "\($0.0)=\($0.1)" }.joined(separator: " ")
    FileHandle.standardOutput.write(Data("GEMMA4_QMV_PROBE \(body)\n".utf8))
}

/// A quantized linear subclass with its own forward override. The decode route
/// must keep calling the override instead of reading the base-class arrays.
private final class QMVProbeMarkerLinear: QuantizedLinear {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        super.callAsFunction(x) + MLXArray(Float(1)).asType(x.dtype)
    }
}

extension KernelTests {
    @Suite("Gemma 4 multi-row quantized projection per-geometry probe", .serialized)
    struct Gemma4MultiRowQMVProbeTests {
        private static let bitsOptions = [4, 8]
        private static let groupOptions = [32, 64]
        private static let dtypeOptions: [DType] = [.bfloat16, .float16]
        private static let probeWidths = [256, 2816, 5376]
        private static let probeRows = [2, 3, 4, 5, 7, 8, 9, 13]
        private static let frameRows = [2, 3, 4, 5, 7, 8]
        private static let prefillRows = [2, 3, 5, 8, 13]
        private static let frameWidth = 2816
        private static let productionRows = 65536
        private static let productionWidth = 2816
        private static let productionM = 5
        private static let headRows = 262144
        private static let headProbeWidth = 256
        private static let headFullWidth = 2816
        private static let headM = 5

        private func dtypeName(_ dtype: DType) -> String {
            dtype == .bfloat16 ? "bfloat16" : "float16"
        }

        private func bytes(_ value: MLXArray) -> Data {
            eval(value)
            return value.asData(access: .copy).data
        }

        private func packed(
            rows: Int, width: Int, bits: Int, group: Int, dtype: DType, seed: UInt32 = 0
        ) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray) {
            let packedWidth = width * bits / 32
            let weight = (0 ..< rows * packedWidth).map {
                UInt32(truncatingIfNeeded: UInt64($0) &* 1_664_525 &+ UInt64(seed) &+ 1_013_904_223)
            }
            let groups = rows * (width / group)
            let scales = (0 ..< groups).map { Float(($0 + Int(seed)) % 19 + 1) / 128 }
            let biases = (0 ..< groups).map { Float(($0 + Int(seed)) % 17 - 8) / 128 }
            return (
                MLXArray(weight, [rows, packedWidth]),
                MLXArray(scales, [rows, width / group]).asType(dtype),
                MLXArray(biases, [rows, width / group]).asType(dtype)
            )
        }

        /// Builds packed weights from small broadcast operands so production
        /// shapes do not allocate full-size host Swift arrays.
        private func largePacked(
            rows: Int, width: Int, bits: Int, group: Int, dtype: DType
        ) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray) {
            let packedWidth = width * bits / 32
            let groups = width / group
            let columns =
                arange(packedWidth).asType(.uint32) * UInt32(1_664_525) + UInt32(1_013_904_223)
            let rowOffsets = arange(rows).asType(.uint32) * UInt32(2_654_435_761)
            let weight =
                (columns.expandedDimensions(axis: 0) + rowOffsets.expandedDimensions(axis: 1))
                .reshaped([rows, packedWidth])
            let rowIndex = arange(rows).asType(.float32).expandedDimensions(axis: 1)
            let columnIndex = arange(groups).asType(.float32).expandedDimensions(axis: 0)
            let scales =
                ((sin(rowIndex * 0.37 + columnIndex * 0.017) + 1.25) / 1024)
                .reshaped([rows, groups]).asType(dtype)
            let biases =
                ((sin(rowIndex * 0.13 + columnIndex * 0.031) * 0.5 - 0.25) / 128)
                .reshaped([rows, groups]).asType(dtype)
            eval(weight, scales, biases)
            return (weight, scales, biases)
        }

        private func input(rows: Int, width: Int, dtype: DType) -> MLXArray {
            MLXArray(
                (0 ..< rows * width).map { sin(Float($0) * 0.37) + Float($0 % 7 - 3) / 128 },
                [rows, 1, width]
            ).asType(dtype)
        }

        private func decode<T>(rows: Int, _ body: () -> T) -> T {
            Gemma4BatchDecodeScope.withDecodeFrame(
                tokens: MLXArray.zeros([rows, 1], dtype: .int32), enabled: true, body)
        }

        private func parentProjection(
            _ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray,
            group: Int, bits: Int
        ) -> MLXArray {
            quantizedMM(
                x, weight.expandedDimensions(axis: 0),
                scales: scales.expandedDimensions(axis: 0),
                biases: biases.expandedDimensions(axis: 0),
                transpose: true, groupSize: group, bits: bits)
        }

        /// Runs the new route under explicit test overrides and compares its
        /// bytes with the parent broadcast route. `minimumRows` nil means the
        /// production 65,536-row threshold.
        private func parityCase(
            bits: Int, group: Int, dtype: DType, rows: Int, width: Int, n: Int,
            minimumRows: Int?, values: (weight: MLXArray, scales: MLXArray, biases: MLXArray),
            fields: [(String, String)]
        ) -> Bool {
            let x = input(rows: rows, width: width, dtype: dtype)
            let expected = parentProjection(
                x, weight: values.weight, scales: values.scales, biases: values.biases,
                group: group, bits: bits)
            let actual: MLXArray? = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                if let minimumRows {
                    return Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(minimumRows) {
                        Gemma4MultiRowQMV.project(
                            x, weight: values.weight, scales: values.scales, biases: values.biases,
                            groupSize: group, bits: bits)
                    }
                }
                return Gemma4MultiRowQMV.project(
                    x, weight: values.weight, scales: values.scales, biases: values.biases,
                    groupSize: group, bits: bits)
            }
            guard let actual else {
                qmvProbeLine(fields + [("status", "fail"), ("reason", "route")])
                return false
            }
            eval(expected, actual)
            let same =
                expected.shape == actual.shape && expected.dtype == actual.dtype
                && expected.asData(access: .copy).data == actual.asData(access: .copy).data
            qmvProbeLine(fields + [("status", same ? "pass" : "fail")])
            return same
        }

        private func productionCase(
            bits: Int, group: Int, dtype: DType, n: Int, width: Int, rows: Int,
            kind: String, fields: [(String, String)]
        ) -> Bool {
            let values = largePacked(rows: n, width: width, bits: bits, group: group, dtype: dtype)
            return parityCase(
                bits: bits, group: group, dtype: dtype, rows: rows, width: width, n: n,
                minimumRows: nil, values: values, fields: fields)
        }

        @Test func productionReadinessPerGeometry() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            for bits in Self.bitsOptions {
                for group in Self.groupOptions {
                    for dtype in Self.dtypeOptions {
                        let kernels = Gemma4MultiRowQMV.Kernels(
                            bits4: Gemma4MultiRowQMV.production.bits4,
                            bits8: Gemma4MultiRowQMV.production.bits8)
                        let geometry = Gemma4MultiRowQMV.Geometry(
                            bits: bits, groupSize: group, dtype: dtype)
                        let first = kernels.ready(geometry)
                        let second = kernels.ready(geometry)
                        let ok = first && second
                        qmvProbeLine([
                            ("kind", "readiness"), ("bits", "\(bits)"),
                            ("group", "\(group)"), ("dtype", dtypeName(dtype)),
                            ("status", ok ? "pass" : "fail"),
                        ])
                        #expect(ok)
                    }
                }
            }
        }

        @Test func readinessIsolatesBrokenKernelPerGeometry() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let inputs = ["x", "w", "scales", "biases", "params"]
            let invalid = MLXFast.metalKernel(
                name: "gemma4_multirow_qmv_probe_invalid", inputNames: inputs,
                outputNames: ["y"], source: "this is not metal {{{", header: "")
            for broken in Self.bitsOptions {
                let kernels = Gemma4MultiRowQMV.Kernels(
                    bits4: broken == 4 ? invalid : Gemma4MultiRowQMV.production.bits4,
                    bits8: broken == 8 ? invalid : Gemma4MultiRowQMV.production.bits8)
                var ok = true
                for bits in Self.bitsOptions {
                    for group in Self.groupOptions {
                        for dtype in Self.dtypeOptions {
                            let geometry = Gemma4MultiRowQMV.Geometry(
                                bits: bits, groupSize: group, dtype: dtype)
                            let expected = bits != broken
                            if kernels.ready(geometry) != expected { ok = false }
                        }
                    }
                }
                qmvProbeLine([
                    ("kind", "readiness_isolation"), ("broken", "bits\(broken)"),
                    ("status", ok ? "pass" : "fail"),
                ])
                #expect(ok)
            }
        }

        @Test func parityMatrixAllGeometries() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            for bits in Self.bitsOptions {
                for group in Self.groupOptions {
                    for dtype in Self.dtypeOptions {
                        for width in Self.probeWidths {
                            let values = packed(
                                rows: 64, width: width, bits: bits, group: group, dtype: dtype,
                                seed: UInt32(bits * 100 + group))
                            for rows in Self.probeRows {
                                let ok = parityCase(
                                    bits: bits, group: group, dtype: dtype, rows: rows,
                                    width: width, n: 64, minimumRows: 64, values: values,
                                    fields: [
                                        ("kind", "parity"), ("bits", "\(bits)"),
                                        ("group", "\(group)"), ("dtype", dtypeName(dtype)),
                                        ("k", "\(width)"), ("n", "64"), ("m", "\(rows)"),
                                        ("route", "new"),
                                    ])
                                #expect(ok)
                            }
                        }
                    }
                }
            }
        }

        @Test func productionThresholdAndHeadShapes() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            for bits in Self.bitsOptions {
                for group in Self.groupOptions {
                    for dtype in Self.dtypeOptions {
                        let ok = productionCase(
                            bits: bits, group: group, dtype: dtype, n: Self.productionRows,
                            width: Self.productionWidth, rows: Self.productionM,
                            kind: "production",
                            fields: [
                                ("kind", "production"), ("bits", "\(bits)"),
                                ("group", "\(group)"), ("dtype", dtypeName(dtype)),
                                ("n", "\(Self.productionRows)"), ("k", "\(Self.productionWidth)"),
                                ("m", "\(Self.productionM)"), ("route", "new"),
                            ])
                        Memory.clearCache()
                        #expect(ok)
                    }
                }
            }
            for bits in Self.bitsOptions {
                for group in Self.groupOptions {
                    for dtype in Self.dtypeOptions {
                        let ok = productionCase(
                            bits: bits, group: group, dtype: dtype, n: Self.headRows,
                            width: Self.headProbeWidth, rows: Self.headM, kind: "head",
                            fields: [
                                ("kind", "head"), ("bits", "\(bits)"),
                                ("group", "\(group)"), ("dtype", dtypeName(dtype)),
                                ("n", "\(Self.headRows)"), ("k", "\(Self.headProbeWidth)"),
                                ("m", "\(Self.headM)"), ("route", "new"),
                            ])
                        Memory.clearCache()
                        #expect(ok)
                    }
                }
            }
            for bits in Self.bitsOptions {
                let ok = productionCase(
                    bits: bits, group: 64, dtype: .bfloat16, n: Self.headRows,
                    width: Self.headFullWidth, rows: Self.headM, kind: "head_full",
                    fields: [
                        ("kind", "head_full"), ("bits", "\(bits)"), ("group", "64"),
                        ("dtype", "bfloat16"), ("n", "\(Self.headRows)"),
                        ("k", "\(Self.headFullWidth)"), ("m", "\(Self.headM)"), ("route", "new"),
                    ])
                Memory.clearCache()
                #expect(ok)
            }
        }

        @Test func decodeAndPrefillFrameParityAllGeometries() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            for bits in Self.bitsOptions {
                for group in Self.groupOptions {
                    for dtype in Self.dtypeOptions {
                        let width = Self.frameWidth
                        let values = packed(
                            rows: 64, width: width, bits: bits, group: group, dtype: dtype,
                            seed: UInt32(bits * 31 + group))
                        let bias = MLXArray((0 ..< 64).map { Float($0 % 13 - 6) / 64 }, [64])
                            .asType(dtype)
                        let linear = QuantizedLinear(
                            weight: values.weight, bias: bias, scales: values.scales,
                            biases: values.biases, groupSize: group, bits: bits)
                        let embedding = QuantizedEmbedding(
                            weight: values.weight, scales: values.scales, biases: values.biases,
                            groupSize: group, bits: bits)
                        for rows in Self.frameRows {
                            let x = input(rows: rows, width: width, dtype: dtype)
                            let direct = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                                Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                                    Gemma4MultiRowQMV.project(
                                        x, weight: values.weight, scales: values.scales,
                                        biases: values.biases, groupSize: group, bits: bits)
                                }
                            }
                            let expectedLinear = Gemma4MultiRowQMV.$enabledOverride.withValue(false)
                            {
                                decode(rows: rows) { Gemma4BatchDecodeProjection.linear(linear, x) }
                            }
                            let expectedEmbedding = Gemma4MultiRowQMV.$enabledOverride.withValue(
                                false
                            ) {
                                decode(rows: rows) {
                                    Gemma4BatchDecodeProjection.embedding(embedding, x)
                                }
                            }
                            let actualLinear = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                                Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                                    decode(rows: rows) {
                                        Gemma4BatchDecodeProjection.linear(linear, x)
                                    }
                                }
                            }
                            let actualEmbedding = Gemma4MultiRowQMV.$enabledOverride.withValue(true)
                            {
                                Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                                    decode(rows: rows) {
                                        Gemma4BatchDecodeProjection.embedding(embedding, x)
                                    }
                                }
                            }
                            let route = direct == nil ? "fallback" : "new"
                            let linearOK =
                                route == "new"
                                && bytes(actualLinear) == bytes(expectedLinear)
                            let embeddingOK =
                                route == "new"
                                && bytes(actualEmbedding) == bytes(expectedEmbedding)
                            qmvProbeLine([
                                ("kind", "frame"), ("path", "decode_linear"),
                                ("bits", "\(bits)"), ("group", "\(group)"),
                                ("dtype", dtypeName(dtype)), ("k", "\(width)"),
                                ("m", "\(rows)"), ("n", "64"), ("route", route),
                                ("status", linearOK ? "pass" : "fail"),
                            ])
                            qmvProbeLine([
                                ("kind", "frame"), ("path", "decode_embedding"),
                                ("bits", "\(bits)"), ("group", "\(group)"),
                                ("dtype", dtypeName(dtype)), ("k", "\(width)"),
                                ("m", "\(rows)"), ("n", "64"), ("route", route),
                                ("status", embeddingOK ? "pass" : "fail"),
                            ])
                            #expect(linearOK)
                            #expect(embeddingOK)
                        }
                        let prefillLinear = QuantizedLinear(
                            weight: values.weight, bias: bias, scales: values.scales,
                            biases: values.biases, groupSize: group, bits: bits)
                        for rows in Self.prefillRows {
                            let x = MLXArray(
                                (0 ..< rows * width).map {
                                    sin(Float($0) * 0.37) + Float($0 % 7 - 3) / 128
                                },
                                [1, rows, width]
                            ).asType(dtype)
                            let tokens = MLXArray.zeros([1, rows], dtype: .int32)
                            let expected = Gemma4MultiRowQMV.$enabledOverride.withValue(false) {
                                Gemma4PrefillProjectionScope.withPrefillFrame(
                                    tokens: tokens, enabled: true
                                ) {
                                    prefillLinear(x)
                                }
                            }
                            let actual = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                                Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                                    Gemma4PrefillProjectionScope.withPrefillFrame(
                                        tokens: tokens, enabled: true
                                    ) {
                                        prefillLinear(x)
                                    }
                                }
                            }
                            let newRoute = group == 64 && dtype == .bfloat16
                            let route = newRoute ? "new" : "parent"
                            let ok = bytes(actual) == bytes(expected)
                            qmvProbeLine([
                                ("kind", "frame"), ("path", "prefill"),
                                ("bits", "\(bits)"), ("group", "\(group)"),
                                ("dtype", dtypeName(dtype)), ("k", "\(width)"),
                                ("m", "\(rows)"), ("n", "64"), ("route", route),
                                ("status", ok ? "pass" : "fail"),
                            ])
                            #expect(ok)
                        }
                    }
                }
            }
        }

        private func expectNil(_ fields: [(String, String)], _ body: () -> MLXArray?) {
            let ok = body() == nil
            qmvProbeLine(fields + [("status", ok ? "pass" : "fail")])
            #expect(ok)
        }

        @Test func guardFallbacksKeepParent() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let base = packed(rows: 64, width: 256, bits: 4, group: 64, dtype: .bfloat16, seed: 11)
            let x = input(rows: 2, width: 256, dtype: .bfloat16)
            let enabled: (() -> MLXArray?) -> MLXArray? = { body in
                Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                    Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) { body() }
                }
            }
            func project(
                x: MLXArray = x, weight: MLXArray, scales: MLXArray, biases: MLXArray?,
                group: Int = 64, bits: Int = 4
            ) -> MLXArray? {
                Gemma4MultiRowQMV.project(
                    x, weight: weight, scales: scales, biases: biases, groupSize: group, bits: bits)
            }

            expectNil([("kind", "guard"), ("guard", "switch_off")]) {
                Gemma4MultiRowQMV.$enabledOverride.withValue(false) {
                    Gemma4MultiRowQMV.project(
                        x, weight: base.weight, scales: base.scales, biases: base.biases,
                        groupSize: 64, bits: 4)
                }
            }
            expectNil([("kind", "guard"), ("guard", "input_rows_one")]) {
                enabled {
                    project(
                        x: input(rows: 1, width: 256, dtype: .bfloat16), weight: base.weight,
                        scales: base.scales, biases: base.biases)
                }
            }
            expectNil([("kind", "guard"), ("guard", "output_rows_below_threshold")]) {
                let small = largePacked(
                    rows: 65528, width: 256, bits: 4, group: 64, dtype: .bfloat16)
                defer { Memory.clearCache() }
                return Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                    project(weight: small.weight, scales: small.scales, biases: small.biases)
                }
            }
            expectNil([("kind", "guard"), ("guard", "output_rows_below_override")]) {
                let small = packed(rows: 56, width: 256, bits: 4, group: 64, dtype: .bfloat16)
                return enabled {
                    project(weight: small.weight, scales: small.scales, biases: small.biases)
                }
            }
            expectNil([("kind", "guard"), ("guard", "output_rows_mod8")]) {
                let bad = packed(rows: 65, width: 256, bits: 4, group: 64, dtype: .bfloat16)
                return enabled {
                    project(weight: bad.weight, scales: bad.scales, biases: bad.biases)
                }
            }
            let k128 = packed(rows: 64, width: 128, bits: 4, group: 64, dtype: .bfloat16)
            let x128 = input(rows: 2, width: 128, dtype: .bfloat16)
            expectNil([("kind", "guard"), ("guard", "width_below_256"), ("bits", "4")]) {
                enabled {
                    project(x: x128, weight: k128.weight, scales: k128.scales, biases: k128.biases)
                }
            }
            let k384x4 = packed(rows: 64, width: 384, bits: 4, group: 64, dtype: .bfloat16)
            let x384 = input(rows: 2, width: 384, dtype: .bfloat16)
            expectNil([("kind", "guard"), ("guard", "width_not_256"), ("bits", "4")]) {
                enabled {
                    project(
                        x: x384, weight: k384x4.weight, scales: k384x4.scales, biases: k384x4.biases
                    )
                }
            }
            let k384x8 = packed(rows: 64, width: 384, bits: 8, group: 64, dtype: .bfloat16)
            expectNil([("kind", "guard"), ("guard", "width_not_256"), ("bits", "8")]) {
                enabled {
                    project(
                        x: x384, weight: k384x8.weight, scales: k384x8.scales,
                        biases: k384x8.biases,
                        bits: 8)
                }
            }
            for width in [512, 1024] {
                let values = packed(rows: 64, width: width, bits: 4, group: 64, dtype: .bfloat16)
                let wide = input(rows: 2, width: width, dtype: .bfloat16)
                expectNil([
                    ("kind", "guard"), ("guard", "bits4_width_512"), ("bits", "4"),
                    ("k", "\(width)"),
                ]) {
                    enabled {
                        project(
                            x: wide, weight: values.weight, scales: values.scales,
                            biases: values.biases)
                    }
                }
            }
            for bits in [3, 6] {
                expectNil([("kind", "guard"), ("guard", "bits_unsupported"), ("bits", "\(bits)")]) {
                    enabled {
                        project(
                            weight: base.weight, scales: base.scales, biases: base.biases,
                            bits: bits)
                    }
                }
            }
            for group in [128, 16] {
                expectNil([
                    ("kind", "guard"), ("guard", "group_unsupported"), ("group", "\(group)"),
                ]) {
                    enabled {
                        project(
                            weight: base.weight, scales: base.scales, biases: base.biases,
                            group: group)
                    }
                }
            }
            expectNil([("kind", "guard"), ("guard", "missing_biases")]) {
                enabled { project(weight: base.weight, scales: base.scales, biases: nil) }
            }
            expectNil([("kind", "guard"), ("guard", "weight_not_uint32")]) {
                enabled {
                    project(
                        weight: base.weight.asType(.int32), scales: base.scales,
                        biases: base.biases)
                }
            }
            let wrongWidth = packed(rows: 64, width: 128, bits: 4, group: 64, dtype: .bfloat16)
            expectNil([("kind", "guard"), ("guard", "weight_shape")]) {
                enabled {
                    project(weight: wrongWidth.weight, scales: base.scales, biases: base.biases)
                }
            }
            expectNil([("kind", "guard"), ("guard", "weight_ndim")]) {
                enabled {
                    project(
                        weight: base.weight.expandedDimensions(axis: 0), scales: base.scales,
                        biases: base.biases)
                }
            }
            expectNil([("kind", "guard"), ("guard", "scales_shape")]) {
                enabled {
                    project(weight: base.weight, scales: wrongWidth.scales, biases: base.biases)
                }
            }
            expectNil([("kind", "guard"), ("guard", "biases_shape")]) {
                enabled {
                    project(weight: base.weight, scales: base.scales, biases: wrongWidth.biases)
                }
            }
            expectNil([("kind", "guard"), ("guard", "scales_dtype")]) {
                enabled {
                    project(
                        weight: base.weight, scales: base.scales.asType(.float32),
                        biases: base.biases)
                }
            }
            expectNil([("kind", "guard"), ("guard", "biases_dtype")]) {
                enabled {
                    project(
                        weight: base.weight, scales: base.scales,
                        biases: base.biases.asType(.float32))
                }
            }
            expectNil([("kind", "guard"), ("guard", "input_float32")]) {
                enabled {
                    project(
                        x: input(rows: 2, width: 256, dtype: .float32), weight: base.weight,
                        scales: base.scales, biases: base.biases)
                }
            }
            let half = packed(rows: 64, width: 256, bits: 4, group: 64, dtype: .float16)
            expectNil([("kind", "guard"), ("guard", "input_scales_dtype_mismatch")]) {
                enabled { project(weight: half.weight, scales: half.scales, biases: half.biases) }
            }
            expectNil([("kind", "guard"), ("guard", "input_ndim_2d")]) {
                enabled {
                    project(
                        x: x.reshaped([2, 256]), weight: base.weight, scales: base.scales,
                        biases: base.biases)
                }
            }
            expectNil([("kind", "guard"), ("guard", "input_ndim_4d")]) {
                enabled {
                    project(
                        x: x.reshaped([2, 1, 1, 256]), weight: base.weight, scales: base.scales,
                        biases: base.biases)
                }
            }
            expectNil([("kind", "guard"), ("guard", "input_dim1_not_one")]) {
                enabled {
                    project(
                        x: x.reshaped([2, 2, 128]), weight: base.weight, scales: base.scales,
                        biases: base.biases)
                }
            }
            expectNil([("kind", "guard"), ("guard", "cpu_device")]) {
                Device.withDefaultDevice(.cpu) {
                    enabled {
                        project(weight: base.weight, scales: base.scales, biases: base.biases)
                    }
                }
            }
            expectNil([("kind", "guard"), ("guard", "custom_stream")]) {
                Stream.withNewDefaultStream(device: .gpu) {
                    enabled {
                        project(weight: base.weight, scales: base.scales, biases: base.biases)
                    }
                }
            }

            let bias = MLXArray((0 ..< 64).map { Float($0 % 13 - 6) / 64 }, [64])
                .asType(.bfloat16)
            let globalScale = MLXArray([Float(1.5)], [1]).asType(.bfloat16)
            let globalLinear = QuantizedLinear(
                weight: base.weight, bias: bias, scales: base.scales, biases: base.biases,
                groupSize: 64, bits: 4, mode: .affine, globalScale: globalScale)
            let globalEmbedding = QuantizedEmbedding(
                weight: base.weight, scales: base.scales, biases: base.biases,
                groupSize: 64, bits: 4, mode: .affine, globalScale: globalScale)
            let parentLinear = Gemma4MultiRowQMV.$enabledOverride.withValue(false) {
                decode(rows: 2) { Gemma4BatchDecodeProjection.linear(globalLinear, x) }
            }
            let childLinear = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                    decode(rows: 2) { Gemma4BatchDecodeProjection.linear(globalLinear, x) }
                }
            }
            let linearOK = bytes(parentLinear) == bytes(childLinear)
            qmvProbeLine([
                ("kind", "guard"), ("guard", "globalScale_linear"),
                ("status", linearOK ? "pass" : "fail"),
            ])
            #expect(linearOK)
            let parentEmbedding = Gemma4MultiRowQMV.$enabledOverride.withValue(false) {
                decode(rows: 2) { Gemma4BatchDecodeProjection.embedding(globalEmbedding, x) }
            }
            let childEmbedding = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                    decode(rows: 2) { Gemma4BatchDecodeProjection.embedding(globalEmbedding, x) }
                }
            }
            let embeddingOK = bytes(parentEmbedding) == bytes(childEmbedding)
            qmvProbeLine([
                ("kind", "guard"), ("guard", "globalScale_embedding"),
                ("status", embeddingOK ? "pass" : "fail"),
            ])
            #expect(embeddingOK)

            let plain = QuantizedLinear(
                weight: base.weight, bias: bias, scales: base.scales, biases: base.biases,
                groupSize: 64, bits: 4)
            let marker = QMVProbeMarkerLinear(
                weight: base.weight, bias: bias, scales: base.scales, biases: base.biases,
                groupSize: 64, bits: 4)
            let plainExpected = Gemma4MultiRowQMV.$enabledOverride.withValue(false) {
                decode(rows: 2) { Gemma4BatchDecodeProjection.linear(plain, x) }
            }
            let markerParent = Gemma4MultiRowQMV.$enabledOverride.withValue(false) {
                decode(rows: 2) { Gemma4BatchDecodeProjection.linear(marker, x) }
            }
            let markerChild = Gemma4MultiRowQMV.$enabledOverride.withValue(true) {
                Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                    decode(rows: 2) { Gemma4BatchDecodeProjection.linear(marker, x) }
                }
            }
            let subclassOK =
                bytes(markerParent) == bytes(markerChild)
                && bytes(markerParent) != bytes(plainExpected)
            qmvProbeLine([
                ("kind", "guard"), ("guard", "subclass_override"),
                ("status", subclassOK ? "pass" : "fail"),
            ])
            #expect(subclassOK)
        }

        @Test func environmentArmSwitchAndRollback() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let raw = ProcessInfo.processInfo.environment[Gemma4MultiRowQMV.switchKey]
            let enabled = Gemma4MultiRowQMV.isEnabled(for: raw)
            var ok = Gemma4MultiRowQMV.enabledByEnvironment == enabled
            let values = packed(rows: 64, width: 256, bits: 4, group: 64, dtype: .bfloat16, seed: 5)
            let bias = MLXArray((0 ..< 64).map { Float($0 % 11 - 5) / 64 }, [64])
                .asType(.bfloat16)
            let linear = QuantizedLinear(
                weight: values.weight, bias: bias, scales: values.scales, biases: values.biases,
                groupSize: 64, bits: 4)
            let x = input(rows: 2, width: 256, dtype: .bfloat16)
            let parent = Gemma4MultiRowQMV.$enabledOverride.withValue(false) {
                decode(rows: 2) { Gemma4BatchDecodeProjection.linear(linear, x) }
            }
            if enabled {
                let direct = Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                    Gemma4MultiRowQMV.project(
                        x, weight: values.weight, scales: values.scales, biases: values.biases,
                        groupSize: 64, bits: 4)
                }
                let actual = Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                    decode(rows: 2) { Gemma4BatchDecodeProjection.linear(linear, x) }
                }
                ok = ok && direct != nil && bytes(actual) == bytes(parent)
                qmvProbeLine([
                    ("kind", "environment"), ("arm", "on"), ("status", ok ? "pass" : "fail"),
                ])
            } else {
                let direct = Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                    Gemma4MultiRowQMV.project(
                        x, weight: values.weight, scales: values.scales, biases: values.biases,
                        groupSize: 64, bits: 4)
                }
                let actual = Gemma4MultiRowQMV.$minimumOutputRowsOverride.withValue(64) {
                    decode(rows: 2) { Gemma4BatchDecodeProjection.linear(linear, x) }
                }
                ok = ok && direct == nil && bytes(actual) == bytes(parent)
                qmvProbeLine([
                    ("kind", "environment"), ("arm", "off"), ("status", ok ? "pass" : "fail"),
                ])
            }
            #expect(ok)
        }
    }
}
#endif
