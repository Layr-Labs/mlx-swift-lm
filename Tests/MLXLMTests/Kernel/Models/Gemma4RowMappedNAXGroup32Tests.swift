// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0

#if canImport(Metal)
import Cmlx
import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLMCommon

// An empty subclass retains the complete parent SwitchGLU implementation and is
// refused by the exact-class row-map guard, giving the stock reference path.
private final class Group32OriginalSwitch: SwitchGLU {}
private final class Group32CustomBank: QuantizedSwitchLinear {}

enum Gemma4RowMappedNAXGroup32Oracle {
    struct Bank {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
    }

    struct Inputs {
        let x: MLXArray
        let indices: MLXArray
        let weights: MLXArray
    }

    static func alias(_ x: MLXArray) -> MLXArray {
        var handle = mlx_array_new()
        mlx_array_set(&handle, x.ctx)
        return MLXArray(handle)
    }

    static func bytes(_ x: MLXArray) -> Data { x.asData(access: .copy).data }

    static func expectExact(_ actual: MLXArray, _ expected: MLXArray, label: String) {
        let a = bytes(actual)
        let b = bytes(expected)
        let equal = actual.shape == expected.shape && actual.dtype == expected.dtype && a == b
        #expect(equal, "\(label): native bytes, shape or dtype differ")
    }

    static func makeBank(
        inputDims: Int, outputDims: Int, numExperts: Int = 128,
        groupSize: Int, bits: Int = 4,
        weightShape: [Int]? = nil, scalesShape: [Int]? = nil,
        weightDType: DType = .uint32, scalesDType: DType = .bfloat16,
        seed: UInt64 = 0, randomized: Bool, evaluated: Bool = true
    ) -> Bank {
        let packed = inputDims / 32 * bits
        let groups = inputDims / groupSize
        let wShape = weightShape ?? [numExperts, outputDims, packed]
        let sShape = scalesShape ?? [numExperts, outputDims, groups]
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        if randomized {
            weight = MLXRandom.randInt(
                UInt32.min ..< UInt32.max, wShape, key: MLXRandom.key(seed))
            let s =
                (abs(MLXRandom.normal(sShape, key: MLXRandom.key(seed + 1))) * Float(0.003)
                + Float(0.001)).asType(scalesDType)
            let b = (MLXRandom.normal(sShape, key: MLXRandom.key(seed + 2)) * Float(0.02)).asType(
                scalesDType)
            scales = s
            biases = b
        } else {
            weight = MLXArray.zeros(wShape, dtype: weightDType)
            scales = MLXArray.zeros(sShape, dtype: scalesDType)
            biases = MLXArray.zeros(sShape, dtype: scalesDType)
        }
        if evaluated { eval(weight, scales, biases) }
        return Bank(weight: weight, scales: scales, biases: biases)
    }

    static func banks(
        groupSize: Int, randomized: Bool, seedBase: UInt64 = 94000
    ) -> [Bank] {
        (0 ..< 3).map { index in
            let k = index == 2 ? 704 : 2816
            let n = index == 2 ? 2816 : 704
            let seed = seedBase + UInt64(index * 10)
            return makeBank(
                inputDims: k, outputDims: n, numExperts: 128, groupSize: groupSize,
                bits: 4, seed: seed, randomized: randomized)
        }
    }

    static func setParameters(_ module: Module, _ values: [(String, MLXArray)]) {
        var params = ModuleParameters()
        for (key, value) in values { params[key] = .value(value) }
        module.update(parameters: params)
    }

    static func child(
        _ bank: Bank, inputDims: Int, outputDims: Int, numExperts: Int = 128,
        groupSize: Int = 32, bits: Int = 4, custom: Bool = false, bias: MLXArray? = nil
    ) throws -> QuantizedSwitchLinear {
        let result: QuantizedSwitchLinear
        if custom {
            result = try Group32CustomBank(
                inputDims: inputDims, outputDims: outputDims, numExperts: numExperts,
                weight: alias(bank.weight), scales: alias(bank.scales),
                biases: alias(bank.biases), bias: bias, groupSize: groupSize, bits: bits)
        } else {
            result = try QuantizedSwitchLinear(
                inputDims: inputDims, outputDims: outputDims, numExperts: numExperts,
                weight: alias(bank.weight), scales: alias(bank.scales),
                biases: alias(bank.biases), bias: bias, groupSize: groupSize, bits: bits)
        }
        result.train(false)
        return result
    }

    static func child(
        _ bank: Bank, index: Int, groupSize: Int = 32, bits: Int = 4,
        custom: Bool = false, bias: MLXArray? = nil
    ) throws -> QuantizedSwitchLinear {
        let k = index == 2 ? 704 : 2816
        let n = index == 2 ? 2816 : 704
        return try child(
            bank, inputDims: k, outputDims: n, numExperts: 128, groupSize: groupSize,
            bits: bits, custom: custom, bias: bias)
    }

    static func model(
        _ banks: [Bank], groupSize: Int = 32, original: Bool = false,
        customIndex: Int? = nil, biasIndex: Int? = nil
    ) throws -> SwitchGLU {
        let profile: SwitchGLUWeightedReductionProfile = .gemma4ProductionGeGLU
        let activation: (MLXArray) -> MLXArray = { safeGeluApproximate($0) }
        let result: SwitchGLU
        if original {
            result = Group32OriginalSwitch(
                inputDims: 2816, hiddenDims: 704, numExperts: 128,
                activation: activation, weightedReductionProfile: profile)
        } else {
            result = SwitchGLU(
                inputDims: 2816, hiddenDims: 704, numExperts: 128,
                activation: activation, weightedReductionProfile: profile)
        }
        var children: [(String, Module)] = []
        for (index, name) in ["gate_proj", "up_proj", "down_proj"].enumerated() {
            let bias: MLXArray? =
                index == biasIndex
                ? full(
                    [128, index == 2 ? 2816 : 704],
                    values: MLXArray(Float(0.125)), dtype: banks[index].biases.dtype)
                : nil
            children.append(
                (
                    name,
                    try child(
                        banks[index], index: index, groupSize: groupSize,
                        custom: customIndex == index, bias: bias)
                ))
        }
        result.update(modules: .unflattened(children))
        result.train(false)
        return result
    }

    static func pairInputs(_ rows: Int = 64) -> (x: MLXArray, indices: MLXArray) {
        let x =
            (MLXRandom.normal([rows, 2816], key: MLXRandom.key(UInt64(97000 + rows)))
            * Float(0.25)).asType(.bfloat16)
        let ids = (0 ..< rows * 8).map { UInt32(($0 * 37 + 11) % 128) }
        let indices = MLXArray(ids, [rows, 8])
        eval(x, indices)
        return (x: x, indices: indices)
    }

    static func inputs(_ rows: Int = 64, hot: Bool = false) -> Inputs {
        let x =
            (MLXRandom.normal([rows, 2816], key: MLXRandom.key(UInt64(97500 + rows)))
            * Float(0.25)).asType(.bfloat16)
        let ids = (0 ..< rows * 8).map { UInt32(hot ? 127 : ($0 * 37 + 11) % 128) }
        let indices = MLXArray(ids, [rows, 8])
        let weights = softmax(
            MLXRandom.normal([rows, 8], key: MLXRandom.key(UInt64(98000 + rows))), axis: -1
        ).asType(.bfloat16)
        eval(x, indices, weights)
        return Inputs(x: x, indices: indices, weights: weights)
    }

    static func call(
        _ model: SwitchGLU, _ input: Inputs, fused: Bool = false, prefill: Bool = true
    ) -> MLXArray {
        model.callAndWeightedReduce(
            input.x, input.indices, weights: input.weights,
            fuseSortedReduction: fused, isProductionPrefill: prefill)
    }

    static func measuredCall(
        _ model: SwitchGLU, _ input: Inputs, fused: Bool = false, prefill: Bool = true
    ) -> (output: MLXArray, graph: String, calls: Int) {
        CBv2StepProfiler.armEvents()
        let output = call(model, input, fused: fused, prefill: prefill)
        let graph = graphDescription([output])
        eval(output)
        let calls = CBv2StepProfiler.snapshotAndDisarmEvents()["v2.gemma4.nax.row_map", default: 0]
        return (output: output, graph: graph, calls: calls)
    }

    static func nodeCount(_ graph: String, prefix: String) -> Int {
        graph.split(separator: "\n").filter { $0.hasPrefix(prefix) }.count
    }

    static func customNodes(_ graph: String) -> Int {
        nodeCount(graph, prefix: "CustomKernel ")
    }

    static func gatherQMMNodes(_ graph: String) -> Int {
        nodeCount(graph, prefix: "GatherQMM ")
    }

    static func substituteKernel(_ name: String, source: String) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: name,
            inputNames: ["x", "w", "scales", "biases", "row_map", "offsets", "params"],
            outputNames: ["y"], source: source)
    }

    static func substituteKernels(
        _ label: String, group64Source: String = "", group32Source: String? = ""
    ) -> Gemma4RowMappedNAXKernel.Kernels {
        let projection = substituteKernel("gemma4_rowmap_g32_\(label)_g64", source: group64Source)
        let group32 = group32Source.map {
            substituteKernel("gemma4_rowmap_g32_\(label)_g32", source: $0)
        }
        return Gemma4RowMappedNAXKernel.Kernels(
            offsets: Gemma4RowMappedNAXKernel.production.offsets,
            projection: projection, projectionGroup32: group32, requiresNAX: false)
    }

    static func accepted(
        _ kernels: Gemma4RowMappedNAXKernel.Kernels,
        _ x: MLXArray, _ indices: MLXArray,
        gate: SwitchLinear, up: SwitchLinear,
        enabled: Bool = true, groupSize32: Bool = true
    ) -> Bool {
        Gemma4RowMappedNAX.$kernels.withValue(kernels) {
            Gemma4RowMappedNAX.tryPair(
                x, indices: indices, gate: gate, up: up,
                enabled: enabled, groupSize32: groupSize32) != nil
        }
    }
}

extension KernelTests {
    @Suite("Gemma4 row-map group32 eligibility", .serialized)
    struct Gemma4RowMappedNAXGroup32EligibilityTests {
        typealias O = Gemma4RowMappedNAXGroup32Oracle

        @Test("env gate is exact-1 and defaults off")
        func environmentFlagSemanticsAndDefaultOff() {
            let environment = ProcessInfo.processInfo.environment
            let flag = environment["DARKBLOOM_GEMMA4_NAX_GROUP32"]
            #expect(Gemma4RowMappedNAX.groupSize32Requested == (flag == "1"))
            if flag == nil { #expect(!Gemma4RowMappedNAX.groupSize32Requested) }
            if flag == "0" { #expect(!Gemma4RowMappedNAX.groupSize32Requested) }
            let rowMapFlag = environment["DARKBLOOM_GEMMA4_NAX_ROW_MAP"]
            #expect(Gemma4RowMappedNAX.requested == (rowMapFlag == nil || rowMapFlag == "1"))
            if rowMapFlag == nil { #expect(Gemma4RowMappedNAX.requested) }
        }

        @Test("group32 banks require the explicit group32 opt-in switch")
        func group32BanksRequireExplicitOptIn() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let banks = O.banks(groupSize: 32, randomized: false)
            let gate = try O.child(banks[0], index: 0, groupSize: 32)
            let up = try O.child(banks[1], index: 1, groupSize: 32)
            let input = O.pairInputs()
            let kernels = O.substituteKernels("eligibility_opt_in")
            #expect(
                O.accepted(kernels, input.x, input.indices, gate: gate, up: up, groupSize32: true))
            #expect(
                !O.accepted(kernels, input.x, input.indices, gate: gate, up: up, groupSize32: false)
            )
            #expect(
                !O.accepted(
                    kernels, input.x, input.indices, gate: gate, up: up,
                    enabled: false, groupSize32: true))
            let defaulted = Gemma4RowMappedNAX.$kernels.withValue(kernels) {
                Gemma4RowMappedNAX.tryPair(
                    input.x, indices: input.indices, gate: gate, up: up, enabled: true)
            }
            #expect((defaulted != nil) == Gemma4RowMappedNAX.groupSize32Requested)
            if let defaulted {
                #expect(defaulted.gate.shape == [input.x.dim(0) * 8, 1, 704])
                #expect(defaulted.up.shape == [input.x.dim(0) * 8, 1, 704])
                #expect(defaulted.sorted.shape == [input.x.dim(0) * 8])
                #expect(defaulted.inverseOrder.shape == [input.x.dim(0) * 8])
            }
        }

        @Test("group64 eligibility is unchanged by the group32 flag")
        func group64Unchanged() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let banks = O.banks(groupSize: 64, randomized: false)
            let gate = try O.child(banks[0], index: 0, groupSize: 64)
            let up = try O.child(banks[1], index: 1, groupSize: 64)
            let input = O.pairInputs()
            let kernels = O.substituteKernels(
                "eligibility_g64", group64Source: "", group32Source: "not_a_metal_function();")
            #expect(
                O.accepted(
                    kernels, input.x, input.indices, gate: gate, up: up, groupSize32: false))
            #expect(
                O.accepted(
                    kernels, input.x, input.indices, gate: gate, up: up, groupSize32: true))
            #expect(
                !O.accepted(
                    kernels, input.x, input.indices, gate: gate, up: up,
                    enabled: false, groupSize32: true))
        }

        @Test("non-group32 geometry, dtype, mode, bias, training and subclasses are rejected")
        func rejectionMatrix() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let base = O.banks(groupSize: 32, randomized: false)
            let validGate = try O.child(base[0], index: 0, groupSize: 32)
            let validUp = try O.child(base[1], index: 1, groupSize: 32)
            let input = O.pairInputs()
            let kernels = O.substituteKernels("eligibility_reject")
            #expect(
                O.accepted(
                    kernels, input.x, input.indices, gate: validGate, up: validUp,
                    groupSize32: true), "positive control")
            func rejected(_ invalid: SwitchLinear, _ label: String) {
                #expect(
                    !O.accepted(
                        kernels, input.x, input.indices, gate: invalid, up: validUp,
                        groupSize32: true), "\(label) accepted as gate")
                #expect(
                    !O.accepted(
                        kernels, input.x, input.indices, gate: validGate, up: invalid,
                        groupSize32: true), "\(label) accepted as up")
            }

            let banks128 = O.banks(groupSize: 128, randomized: false)
            rejected(try O.child(banks128[0], index: 0, groupSize: 128), "groupSize 128")

            #expect(throws: QuantizedSwitchLinear.LoadError.self) {
                _ = try QuantizedSwitchLinear(
                    inputDims: 2816, outputDims: 704, numExperts: 128,
                    weight: MLXArray.zeros([1], dtype: .uint32),
                    scales: MLXArray.zeros([1], dtype: .bfloat16),
                    biases: MLXArray.zeros([1], dtype: .bfloat16),
                    groupSize: 16, bits: 4)
            }

            for bits in [2, 8] {
                let dummy = MLXArray.zeros([128, 704, 2816 / 32 * bits], dtype: .uint32)
                let bank = try QuantizedSwitchLinear(
                    inputDims: 2816, outputDims: 704, numExperts: 128,
                    weight: dummy, scales: O.alias(base[0].scales),
                    biases: O.alias(base[0].biases), groupSize: 32, bits: bits)
                bank.train(false)
                O.setParameters(bank, [("weight", O.alias(base[0].weight))])
                eval(bank.weight, bank.scales, bank.biases!)
                rejected(bank, "bits \(bits)")
            }

            let nearInput = O.makeBank(
                inputDims: 1408, outputDims: 704, groupSize: 32, bits: 4,
                seed: 0, randomized: false)
            rejected(
                try O.child(
                    nearInput, inputDims: 1408, outputDims: 704, groupSize: 32),
                "half inputDims")
            let nearOutput = O.makeBank(
                inputDims: 2816, outputDims: 352, groupSize: 32, bits: 4,
                seed: 0, randomized: false)
            rejected(
                try O.child(
                    nearOutput, inputDims: 2816, outputDims: 352, groupSize: 32),
                "half outputDims")
            let nearExperts = O.makeBank(
                inputDims: 2816, outputDims: 704, numExperts: 64, groupSize: 32, bits: 4,
                seed: 0, randomized: false)
            rejected(
                try O.child(
                    nearExperts, inputDims: 2816, outputDims: 704, numExperts: 64,
                    groupSize: 32), "half numExperts")

            let fp16 = O.makeBank(
                inputDims: 2816, outputDims: 704, groupSize: 32, bits: 4,
                scalesDType: .float16, seed: 0, randomized: false)
            rejected(try O.child(fp16, index: 0, groupSize: 32), "float16 scales")
            let fp32 = O.makeBank(
                inputDims: 2816, outputDims: 704, groupSize: 32, bits: 4,
                scalesDType: .float32, seed: 0, randomized: false)
            rejected(try O.child(fp32, index: 0, groupSize: 32), "float32 scales")

            let wrongWeightType = try O.child(base[0], index: 0, groupSize: 32)
            O.setParameters(
                wrongWeightType, [("weight", MLXArray.zeros([128, 704, 352], dtype: .int32))])
            eval(wrongWeightType.weight)
            rejected(wrongWeightType, "int32 weight")

            let wrongBiasType = try O.child(base[0], index: 0, groupSize: 32)
            O.setParameters(
                wrongBiasType, [("biases", MLXArray.zeros([128, 704, 88], dtype: .float16))])
            eval(wrongBiasType.biases!)
            rejected(wrongBiasType, "float16 biases")

            let wrongWeightShape = try O.child(base[0], index: 0, groupSize: 32)
            O.setParameters(
                wrongWeightShape, [("weight", MLXArray.zeros([128, 704, 176], dtype: .uint32))])
            eval(wrongWeightShape.weight)
            rejected(wrongWeightShape, "wrong weight shape")

            let wrongScalesShape = try O.child(base[0], index: 0, groupSize: 32)
            O.setParameters(
                wrongScalesShape, [("scales", MLXArray.zeros([128, 704, 44], dtype: .bfloat16))])
            eval(wrongScalesShape.scales)
            rejected(wrongScalesShape, "wrong scales shape")

            let wrongBiasesShape = try O.child(base[0], index: 0, groupSize: 32)
            O.setParameters(
                wrongBiasesShape, [("biases", MLXArray.zeros([128, 704, 44], dtype: .bfloat16))])
            eval(wrongBiasesShape.biases!)
            rejected(wrongBiasesShape, "wrong biases shape")

            let dense = SwitchLinear(inputDims: 64, outputDims: 64, numExperts: 1, bias: false)
            let mxfp4 = QuantizedSwitchLinear(dense, groupSize: 32, bits: 4, mode: .mxfp4)
            mxfp4.train(false)
            // mxfp4 has no affine biases; the mode guard rejects it before shapes.
            eval(mxfp4.weight, mxfp4.scales)
            rejected(mxfp4, "mxfp4 mode")

            let biasValues = full(
                [128, 704], values: MLXArray(Float(0.125)), dtype: .bfloat16)
            eval(biasValues)
            rejected(
                try O.child(base[0], index: 0, groupSize: 32, bias: biasValues), "linear bias")

            let training = try O.child(base[0], index: 0, groupSize: 32)
            training.train(true)
            rejected(training, "training")

            rejected(
                try O.child(base[0], index: 0, groupSize: 32, custom: true), "subclass")
        }

        @Test("valid parameter mapping preserves group32 eligibility")
        func validParameterMappingKeepsEligibility() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let banks = O.banks(groupSize: 32, randomized: true, seedBase: 94500)
            let gate = try O.child(banks[0], index: 0, groupSize: 32)
            let up = try O.child(banks[1], index: 1, groupSize: 32)
            let input = O.pairInputs()
            let kernels = O.substituteKernels("valid_mapping")
            #expect(
                O.accepted(
                    kernels, input.x, input.indices, gate: gate, up: up, groupSize32: true))
            O.setParameters(
                gate,
                [
                    ("weight", O.alias(banks[0].weight)),
                    ("scales", O.alias(banks[0].scales)),
                    ("biases", O.alias(banks[0].biases)),
                ])
            eval(gate.weight, gate.scales, gate.biases!)
            #expect(gate.weight.shape == [128, 704, 352])
            #expect(gate.scales.shape == [128, 704, 88])
            #expect(gate.biases?.shape == [128, 704, 88])
            #expect(
                O.accepted(
                    kernels, input.x, input.indices, gate: gate, up: up, groupSize32: true))
            #expect(
                !O.accepted(
                    kernels, input.x, input.indices, gate: gate, up: up, groupSize32: false))
        }

        @Test("down projection admits group32 only behind the same switch")
        func downProjectionEligibilityFollowsGate() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let banks32 = O.banks(groupSize: 32, randomized: false)
            let down32 = try O.child(banks32[2], index: 2, groupSize: 32)
            #expect(Gemma4RowMappedNAX.supportsDownProjection(down32, groupSize32: true))
            #expect(!Gemma4RowMappedNAX.supportsDownProjection(down32, groupSize32: false))
            #expect(
                Gemma4RowMappedNAX.supportsDownProjection(down32)
                    == Gemma4RowMappedNAX.groupSize32Requested)

            let banks64 = O.banks(groupSize: 64, randomized: false)
            let down64 = try O.child(banks64[2], index: 2, groupSize: 64)
            #expect(Gemma4RowMappedNAX.supportsDownProjection(down64, groupSize32: false))
            #expect(Gemma4RowMappedNAX.supportsDownProjection(down64, groupSize32: true))

            let fp16 = O.makeBank(
                inputDims: 704, outputDims: 2816, groupSize: 32, bits: 4,
                scalesDType: .float16, seed: 0, randomized: false)
            let fp16Child = try O.child(
                fp16, inputDims: 704, outputDims: 2816, groupSize: 32)
            #expect(
                !Gemma4RowMappedNAX.supportsDownProjection(fp16Child, groupSize32: true))

            let wrongScalesShape = try O.child(banks32[2], index: 2, groupSize: 32)
            O.setParameters(
                wrongScalesShape, [("scales", MLXArray.zeros([128, 2816, 11], dtype: .bfloat16))])
            eval(wrongScalesShape.scales)
            #expect(
                !Gemma4RowMappedNAX.supportsDownProjection(
                    wrongScalesShape, groupSize32: true))

            let wrongWeightShape = try O.child(banks32[2], index: 2, groupSize: 32)
            O.setParameters(
                wrongWeightShape, [("weight", MLXArray.zeros([128, 2816, 44], dtype: .uint32))])
            eval(wrongWeightShape.weight)
            #expect(
                !Gemma4RowMappedNAX.supportsDownProjection(
                    wrongWeightShape, groupSize32: true))

            let biasValues = full(
                [128, 2816], values: MLXArray(Float(0.125)), dtype: .bfloat16)
            eval(biasValues)
            let biasedDown = try O.child(
                banks32[2], index: 2, groupSize: 32, bias: biasValues)
            #expect(
                !Gemma4RowMappedNAX.supportsDownProjection(biasedDown, groupSize32: true))

            let training = try O.child(banks32[2], index: 2, groupSize: 32)
            training.train(true)
            #expect(
                !Gemma4RowMappedNAX.supportsDownProjection(training, groupSize32: true))

            let custom = try O.child(banks32[2], index: 2, groupSize: 32, custom: true)
            #expect(
                !Gemma4RowMappedNAX.supportsDownProjection(custom, groupSize32: true))
        }
    }

    @Suite("Gemma4 row-map group32 kernel selection", .serialized)
    struct Gemma4RowMappedNAXGroup32KernelSelectionTests {
        typealias O = Gemma4RowMappedNAXGroup32Oracle

        @Test("group32 and group64 pipelines compile and cache independently")
        func independentKernelSelectionAndFailureIsolation() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let banks64 = O.banks(groupSize: 64, randomized: false)
            let gate64 = try O.child(banks64[0], index: 0, groupSize: 64)
            let up64 = try O.child(banks64[1], index: 1, groupSize: 64)
            let banks32 = O.banks(groupSize: 32, randomized: false)
            let gate32 = try O.child(banks32[0], index: 0, groupSize: 32)
            let up32 = try O.child(banks32[1], index: 1, groupSize: 32)
            let input = O.pairInputs()
            let broken = "not_a_metal_function();"

            let onlyGroup64 = O.substituteKernels("only64", group32Source: broken)
            #expect(
                O.accepted(
                    onlyGroup64, input.x, input.indices, gate: gate64, up: up64,
                    groupSize32: true))
            #expect(
                !O.accepted(
                    onlyGroup64, input.x, input.indices, gate: gate32, up: up32,
                    groupSize32: true))
            #expect(
                O.accepted(
                    onlyGroup64, input.x, input.indices, gate: gate64, up: up64,
                    groupSize32: true), "group32 failure must not invalidate group64")

            let onlyGroup32 = O.substituteKernels("only32", group64Source: broken)
            #expect(
                O.accepted(
                    onlyGroup32, input.x, input.indices, gate: gate32, up: up32,
                    groupSize32: true))
            #expect(
                !O.accepted(
                    onlyGroup32, input.x, input.indices, gate: gate64, up: up64,
                    groupSize32: true))
            #expect(
                O.accepted(
                    onlyGroup32, input.x, input.indices, gate: gate32, up: up32,
                    groupSize32: true), "group64 failure must not invalidate group32")

            let missingGroup32 = O.substituteKernels("missing32", group32Source: nil)
            #expect(
                O.accepted(
                    missingGroup32, input.x, input.indices, gate: gate64, up: up64,
                    groupSize32: false))
            #expect(
                !O.accepted(
                    missingGroup32, input.x, input.indices, gate: gate32, up: up32,
                    groupSize32: true))

            let group64OnlyFlag = O.substituteKernels("g64flag", group32Source: "")
            #expect(
                !O.accepted(
                    group64OnlyFlag, input.x, input.indices, gate: gate32, up: up32,
                    groupSize32: false))
            #expect(
                O.accepted(
                    group64OnlyFlag, input.x, input.indices, gate: gate32, up: up32,
                    groupSize32: true))
        }
    }

    @Suite(
        "Gemma4 row-map group32 gate-off rollback", .serialized,
        .enabled(if: Gemma4RowMappedNAX.requested && !Gemma4RowMappedNAX.groupSize32Requested))
    struct Gemma4RowMappedNAXGroup32RollbackTests {
        typealias O = Gemma4RowMappedNAXGroup32Oracle

        @Test("gate off reproduces the parent stock path byte-for-byte")
        func gateOffReproducesParentPath() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let banks = O.banks(groupSize: 32, randomized: true)
            let candidate = try O.model(banks, groupSize: 32)
            let reference = try O.model(banks, groupSize: 32, original: true)
            for rows in [64, 65] {
                let input = O.inputs(rows)
                for fused in [false, true] {
                    let a = O.measuredCall(candidate, input, fused: fused)
                    let b = O.measuredCall(reference, input, fused: fused)
                    let label = "gate-off T\(rows) fused\(fused)"
                    #expect(a.calls == 0 && b.calls == 0, "\(label): route must not run")
                    #expect(
                        O.customNodes(a.graph) == O.customNodes(b.graph),
                        "\(label): stock graph")
                    #expect(
                        O.gatherQMMNodes(a.graph) == O.gatherQMMNodes(b.graph),
                        "\(label): stock projections")
                    O.expectExact(a.output, b.output, label: label)
                }
            }
            let gate = try O.child(banks[0], index: 0, groupSize: 32)
            let up = try O.child(banks[1], index: 1, groupSize: 32)
            let input = O.pairInputs()
            let kernels = O.substituteKernels("rollback")
            #expect(
                !O.accepted(
                    kernels, input.x, input.indices, gate: gate, up: up, groupSize32: false))
            let defaulted = Gemma4RowMappedNAX.$kernels.withValue(kernels) {
                Gemma4RowMappedNAX.tryPair(
                    input.x, indices: input.indices, gate: gate, up: up, enabled: true)
            }
            #expect(defaulted == nil, "default groupSize32 gate must be off")
        }
    }

    @Suite(
        "Gemma4 row-map group32 gate-on fallback", .serialized,
        .enabled(if: Gemma4RowMappedNAX.requested && Gemma4RowMappedNAX.groupSize32Requested))
    struct Gemma4RowMappedNAXGroup32GateOnTests {
        typealias O = Gemma4RowMappedNAXGroup32Oracle

        @Test("gate on keeps stock bytes on non-NAX and matches stock behind production kernels")
        func nonNAXFallbackOrProductionParity() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let nax = GPU.gemma4ExpertQMMDiagnostics().naxAvailable
            let banks = O.banks(groupSize: 32, randomized: true)
            let candidate = try O.model(banks, groupSize: 32)
            let reference = try O.model(banks, groupSize: 32, original: true)
            let gate = try O.child(banks[0], index: 0, groupSize: 32)
            let up = try O.child(banks[1], index: 1, groupSize: 32)
            let pairInput = O.pairInputs()
            let direct = Gemma4RowMappedNAX.tryPair(
                pairInput.x, indices: pairInput.indices, gate: gate, up: up,
                enabled: true, groupSize32: true)
            if nax {
                #expect(direct != nil, "NAX should select the production group32 route")
            } else {
                #expect(direct == nil, "non-NAX production kernels must refuse the group32 route")
            }
            for (rows, fused) in [(64, false), (64, true), (65, false)] {
                let input = O.inputs(rows)
                let a = O.measuredCall(candidate, input, fused: fused)
                let b = O.measuredCall(reference, input, fused: fused)
                let label = "gate-on T\(rows) fused\(fused) nax\(nax)"
                #expect(a.calls == (nax ? 1 : 0) && b.calls == 0, "\(label): route calls")
                #expect(
                    O.customNodes(a.graph) - O.customNodes(b.graph) == (nax ? 3 : 0),
                    "\(label): route graph")
                let gatherA = O.gatherQMMNodes(a.graph)
                let gatherB = O.gatherQMMNodes(b.graph)
                if nax {
                    #expect(gatherA == 1 && gatherB == 3, "\(label): projection nodes")
                } else {
                    #expect(gatherA == gatherB, "\(label): stock projection nodes")
                    #expect(
                        O.customNodes(a.graph) == O.customNodes(b.graph),
                        "\(label): stock graph")
                }
                O.expectExact(a.output, b.output, label: label)
            }
        }

        @Test("a failing group32 substitute keeps the complete stock graph")
        func brokenSubstituteFallsBack() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let banks = O.banks(groupSize: 32, randomized: true)
            let candidate = try O.model(banks, groupSize: 32)
            let reference = try O.model(banks, groupSize: 32, original: true)
            let input = O.inputs(64)
            let broken = O.substituteKernels(
                "broken_fallback", group64Source: "", group32Source: "not_a_metal_function();")
            let a = Gemma4RowMappedNAX.$kernels.withValue(broken) {
                O.measuredCall(candidate, input, fused: false)
            }
            let b = O.measuredCall(reference, input, fused: false)
            #expect(a.calls == 0 && b.calls == 0)
            #expect(O.customNodes(a.graph) == O.customNodes(b.graph))
            #expect(O.gatherQMMNodes(a.graph) == O.gatherQMMNodes(b.graph))
            O.expectExact(a.output, b.output, label: "broken group32 substitute fallback")
        }

        @Test("a compiling group32 substitute selects the route graph")
        func compilingSubstituteSelectsRoute() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let banks = O.banks(groupSize: 32, randomized: false)
            let candidate = try O.model(banks, groupSize: 32)
            let reference = try O.model(banks, groupSize: 32, original: true)
            let input = O.inputs(64)
            let empty = O.substituteKernels(
                "empty_route", group64Source: "", group32Source: "")
            let (graphA, callsA) = Gemma4RowMappedNAX.$kernels.withValue(empty) {
                CBv2StepProfiler.armEvents()
                let output = O.call(candidate, input, fused: false)
                let graph = graphDescription([output])
                let calls =
                    CBv2StepProfiler.snapshotAndDisarmEvents()["v2.gemma4.nax.row_map", default: 0]
                return (graph, calls)
            }
            let referenceOutput = O.call(reference, input, fused: false)
            let graphB = graphDescription([referenceOutput])
            #expect(callsA == 1, "compiling group32 substitute must take the route")
            #expect(O.customNodes(graphA) - O.customNodes(graphB) == 3, "route graph")
            #expect(O.gatherQMMNodes(graphB) == 3)
            #expect(O.gatherQMMNodes(graphA) == 1)
        }
    }

    @Suite(
        "Gemma4 row-map group32 NAX production parity", .serialized,
        .enabled(
            if: Gemma4RowMappedNAX.requested && Gemma4RowMappedNAX.groupSize32Requested
                && ProcessInfo.processInfo.environment["GEMMA4_ROW_MAP_GROUP32_PRODUCTION_TEST"]
                    == "1"
        )
    )
    struct Gemma4RowMappedNAXGroup32ProductionParityTests {
        typealias O = Gemma4RowMappedNAXGroup32Oracle

        @Test("group32 production route is byte-identical to stock for every shape")
        func productionRouteMatchesStockBytes() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            try #require(GPU.gemma4ExpertQMMDiagnostics().naxAvailable)
            try #require(
                ProcessInfo.processInfo.environment["MLX_GEMMA4_NAX_GATHER_STAGED"] == nil)
            try #require(
                ProcessInfo.processInfo.environment["MLX_GEMMA4_NAX_GATHER_EXPERIMENT"] == nil)
            let banks = O.banks(groupSize: 32, randomized: true)
            let candidate = try O.model(banks, groupSize: 32)
            let reference = try O.model(banks, groupSize: 32, original: true)
            var cases = 0
            for rows in [64, 65, 512, 2048] {
                for hot in [false, true] {
                    let input = O.inputs(rows, hot: hot)
                    for fused in [false, true] {
                        let a = O.measuredCall(candidate, input, fused: fused)
                        let b = O.measuredCall(reference, input, fused: fused)
                        let label = "T\(rows) hot\(hot) fused\(fused)"
                        #expect(a.calls == 1 && b.calls == 0, "\(label): route calls")
                        #expect(
                            O.customNodes(a.graph) - O.customNodes(b.graph) == 3,
                            "\(label): route graph")
                        #expect(O.gatherQMMNodes(a.graph) == 1, "\(label): candidate projections")
                        #expect(O.gatherQMMNodes(b.graph) == 3, "\(label): reference projections")
                        O.expectExact(a.output, b.output, label: label)
                        cases += 1
                    }
                }
            }
            #expect(cases == 16)
        }

        /// The route comparison above reduces both sides the same way, so it
        /// can't tell the one launch from the three passes.
        @Test("one launch reduces expert rows to the bytes of unsort, multiply and sum")
        func reductionMatchesThreePasses() throws {
            try #require(GPU.gemma4ExpertQMMDiagnostics().naxAvailable)
            let banks = O.banks(groupSize: 32, randomized: true)
            let model = try O.model(banks, groupSize: 32)
            for rows in [64, 257, 578, 1152, 2048] {
                for hot in [false, true] {
                    let input = O.inputs(rows, hot: hot)
                    let passes = O.measuredCall(model, input, fused: false)
                    let one = O.measuredCall(model, input, fused: true)
                    #expect(O.customNodes(one.graph) == O.customNodes(passes.graph) + 1)
                    #expect(passes.output.shape == [rows, 2816])
                    #expect(abs(passes.output).max().item(Float.self) > 0)
                    O.expectExact(one.output, passes.output, label: "T\(rows) hot\(hot)")
                }
            }
        }
    }
}
#endif
