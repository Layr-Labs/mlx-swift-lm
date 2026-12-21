// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0

#if canImport(Metal)
import Cmlx
import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXNN
@testable import MLXVLM

private final class KernelTuningGuardPrepareCounter: @unchecked Sendable {
    var calls = 0
}

private enum KernelTuningGuardOracle {
    static func alias(_ x: MLXArray) -> MLXArray {
        var handle = mlx_array_new()
        mlx_array_set(&handle, x.ctx)
        return MLXArray(handle)
    }

    static func child(
        inputDims: Int, outputDims: Int, numExperts: Int = 128, groupSize: Int
    ) throws -> QuantizedSwitchLinear {
        let packed = inputDims / 32 * 4
        let groups = inputDims / groupSize
        let weight = MLXArray.zeros([numExperts, outputDims, packed], dtype: .uint32)
        let scales = MLXArray.zeros([numExperts, outputDims, groups], dtype: .bfloat16)
        let biases = MLXArray.zeros([numExperts, outputDims, groups], dtype: .bfloat16)
        eval(weight, scales, biases)
        let bank = try QuantizedSwitchLinear(
            inputDims: inputDims, outputDims: outputDims, numExperts: numExperts,
            weight: alias(weight), scales: alias(scales), biases: alias(biases),
            groupSize: groupSize, bits: 4)
        bank.train(false)
        eval(bank.weight, bank.scales, bank.biases!)
        return bank
    }

    static func gateUpDown(groupSize: Int) throws -> (
        gate: QuantizedSwitchLinear, up: QuantizedSwitchLinear, down: QuantizedSwitchLinear
    ) {
        (
            gate: try child(inputDims: 2816, outputDims: 704, groupSize: groupSize),
            up: try child(inputDims: 2816, outputDims: 704, groupSize: groupSize),
            down: try child(inputDims: 704, outputDims: 2816, groupSize: groupSize)
        )
    }

    static func setGlobalScales(_ bank: QuantizedSwitchLinear, _ value: MLXArray) {
        let info: ModuleInfo<MLXArray?>? =
            Mirror(reflecting: bank).children
            .first { $0.label == "_globalScales" }?.value as? ModuleInfo<MLXArray?>
        precondition(info != nil, "QuantizedSwitchLinear has no global_scales module info")
        info?.module = value
    }

    static func pairInputs() -> (x: MLXArray, indices: MLXArray) {
        let x = MLXArray.zeros([64, 2816], dtype: .bfloat16)
        let ids = (0 ..< 64 * 8).map { UInt32(($0 * 37 + 11) % 128) }
        let indices = MLXArray(ids, [64, 8])
        eval(x, indices)
        return (x, indices)
    }

    static func acceptsPair(
        _ kernels: Gemma4RowMappedNAXKernel.Kernels,
        _ x: MLXArray, _ indices: MLXArray,
        gate: SwitchLinear, up: SwitchLinear, groupSize32: Bool
    ) -> Bool {
        Gemma4RowMappedNAX.$kernels.withValue(kernels) {
            Gemma4RowMappedNAX.tryPair(
                x, indices: indices, gate: gate, up: up,
                enabled: true, groupSize32: groupSize32) != nil
        }
    }

    static func admits(
        rows: Int, width: Int, topK: Int, sorted: Bool?
    ) -> Bool {
        Gemma4CompiledFeedforwardCache.$sortedOverrideForTesting.withValue(sorted) {
            Gemma4CompiledFeedforwardCache.$maxRowsOverrideForTesting.withValue(16) {
                Gemma4CompiledFeedforwardCache.admitsShape(
                    rows: rows, width: width, topK: topK)
            }
        }
    }

    static var verifiedFusedNormsHost: Bool {
        Device.defaultDevice().deviceType == .gpu
            && ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family())
            && Gemma4FusedNorms.verifiedFamilies.contains(AffineQuantizedVectors.family())
    }

    static func hasFusedNormsResult(width: Int, dtype: DType) -> Bool {
        Gemma4FusedNorms.Readiness.shared.hasResult(width: width, dtype: dtype)
    }
}

extension KernelTests {
    @Suite("Gemma4 kernel tuning guards", .serialized)
    struct Gemma4KernelTuningGuardTests {
        @Test("globalScales present rejects row-map gate/up and down banks")
        func globalScalesRejectedOnEligibleBanks() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            for groupSize in [64, 32] {
                let group32 = groupSize == 32
                let banks = try KernelTuningGuardOracle.gateUpDown(groupSize: groupSize)
                func admitsGateUp(_ gate: QuantizedSwitchLinear, _ up: QuantizedSwitchLinear)
                    -> Bool
                {
                    group32
                        ? Gemma4RowMappedNAX.supportedGroup32(gate)
                            && Gemma4RowMappedNAX.supportedGroup32(up)
                        : Gemma4RowMappedNAX.supported(gate)
                            && Gemma4RowMappedNAX.supported(up)
                }
                #expect(
                    Gemma4RowMappedNAX.supportsDownProjection(
                        banks.down, groupSize32: group32), "positive down \(groupSize)")
                #expect(
                    admitsGateUp(banks.gate, banks.up), "positive gate/up \(groupSize)")

                let scaled = MLXArray.ones([128], dtype: .float32)
                eval(scaled)
                let gate = try KernelTuningGuardOracle.child(
                    inputDims: 2816, outputDims: 704, groupSize: groupSize)
                KernelTuningGuardOracle.setGlobalScales(
                    gate, KernelTuningGuardOracle.alias(scaled))
                eval(gate.globalScales!)
                #expect(
                    !admitsGateUp(gate, banks.up), "gate globalScales \(groupSize)")

                let up = try KernelTuningGuardOracle.child(
                    inputDims: 2816, outputDims: 704, groupSize: groupSize)
                KernelTuningGuardOracle.setGlobalScales(
                    up, KernelTuningGuardOracle.alias(scaled))
                eval(up.globalScales!)
                #expect(
                    !admitsGateUp(banks.gate, up), "up globalScales \(groupSize)")

                let down = try KernelTuningGuardOracle.child(
                    inputDims: 704, outputDims: 2816, groupSize: groupSize)
                KernelTuningGuardOracle.setGlobalScales(
                    down, KernelTuningGuardOracle.alias(scaled))
                eval(down.globalScales!)
                #expect(
                    !Gemma4RowMappedNAX.supportsDownProjection(down, groupSize32: group32),
                    "down globalScales \(groupSize)")
            }
        }

        @Test("production kernels keep their NAX and group32 prerequisites without needing NAX")
        func productionKernelPreconditionsWithoutNAX() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let production = Gemma4RowMappedNAXKernel.production
            #expect(production.requiresNAX)
            #expect(production.projectionGroup32 != nil)

            let banks32 = try KernelTuningGuardOracle.gateUpDown(groupSize: 32)
            let banks64 = try KernelTuningGuardOracle.gateUpDown(groupSize: 64)
            #expect(Gemma4RowMappedNAX.supportsDownProjection(banks32.down, groupSize32: true))
            #expect(Gemma4RowMappedNAX.supportsDownProjection(banks64.down, groupSize32: true))
            let pair = KernelTuningGuardOracle.pairInputs()
            if !GPU.gemma4ExpertQMMDiagnostics().naxAvailable {
                #expect(
                    !KernelTuningGuardOracle.acceptsPair(
                        production, pair.x, pair.indices, gate: banks32.gate, up: banks32.up,
                        groupSize32: true), "non-NAX must refuse group32 before probing")
                #expect(
                    !KernelTuningGuardOracle.acceptsPair(
                        production, pair.x, pair.indices, gate: banks64.gate, up: banks64.up,
                        groupSize32: true), "non-NAX must refuse group64 before probing")
            }
        }

        @Test("command-buffer operations limit helper, default and rollback semantics")
        func decodeCommandBufferLimitsAndRollback() {
            typealias Buffers = Gemma4DecodeCommandBuffers
            #expect(Buffers.defaultOperations == 100)
            let megabytes = 1 << 20
            let expectedParsing: [(String?, Int?)] = [
                (nil, 100), ("400", 400), (" 1000 ", 1000), ("\t250\n", 100),
                ("+25", 25), ("0010", 10), ("1", 1), ("0", nil), ("-5", nil),
                (" -1 ", nil), ("", 100), ("  ", 100), ("abc", 100), ("4.5", 100),
                ("0x10", 100), ("999999999999999999999999999", 100),
            ]
            for (raw, expected) in expectedParsing {
                #expect(Buffers.operations(raw) == expected, "operations \(raw ?? "nil")")
                let limit = Buffers.limit(operations: raw)
                if let expected {
                    #expect(limit?.operations == expected, "limit \(raw ?? "nil")")
                    #expect(limit?.megabytes == megabytes, "limit megabytes \(raw ?? "nil")")
                } else {
                    #expect(limit == nil, "limit nil \(raw ?? "nil")")
                }
            }

            let requested = ProcessInfo.processInfo.environment[Buffers.operationsKey]
            let expected = Buffers.operations(requested)
            #expect(Buffers.configuredOperations == expected)
            #expect(Buffers.limits.operations == (expected ?? 100))
            #expect(Buffers.limits.megabytes == megabytes)
            if let expected {
                #expect(Buffers.configuredLimits?.operations == expected)
                #expect(Buffers.configuredLimits?.megabytes == megabytes)
            } else {
                #expect(Buffers.configuredLimits == nil)
            }
            #expect(Buffers.limit(operations: "0") == nil)
            #expect(Buffers.limit(operations: "100")?.operations == 100)
        }

        @Test("MTP speculative command-buffer switch parsing")
        func speculativeCommandBufferParsing() {
            let parse: (String?) -> Bool = Gemma4DecodeCommandBuffers.speculativeEnabled
            #expect(parse(nil))
            for on in ["1", "true", "TRUE", "True", "yes", "YES", "on", "On"] {
                #expect(parse(on), "\(on)")
            }
            for off in ["0", "-1", "false", "FALSE", "off", "no", "", "2", "yes!", " 1 ", " true "]
            {
                #expect(!parse(off), "\(off)")
            }
        }

        @Test("compiled feedforward admitsShape width/row/topK matrix")
        func admitsShapeMatrix() {
            typealias Cache = Gemma4CompiledFeedforwardCache
            let sortedDefault = Cache.sortedEnabled
            for sorted in [false, true] {
                for topK in [0, -1] {
                    #expect(
                        !KernelTuningGuardOracle.admits(
                            rows: 1, width: 1, topK: topK, sorted: sorted))
                }
                for width in [0, -1, 4, 8] {
                    #expect(
                        !KernelTuningGuardOracle.admits(
                            rows: 1, width: width, topK: 8, sorted: sorted), "width \(width)")
                    #expect(
                        !KernelTuningGuardOracle.admits(
                            rows: 1, width: width, topK: 1, sorted: sorted), "width \(width)")
                }
                for rows in [0, -1] {
                    for width in [1, 2, 3] {
                        #expect(
                            !KernelTuningGuardOracle.admits(
                                rows: rows, width: width, topK: 8, sorted: sorted),
                            "rows \(rows) width \(width)")
                    }
                }
                // Width 1 and 2, rows <= 7 and assignments < 64: unsorted path.
                for rows in 1 ... 7 {
                    #expect(
                        KernelTuningGuardOracle.admits(
                            rows: rows, width: 1, topK: 8, sorted: sorted),
                        "unsorted r\(rows) w1 k8")
                    #expect(
                        KernelTuningGuardOracle.admits(
                            rows: rows, width: 1, topK: 1, sorted: sorted),
                        "unsorted r\(rows) w1 k1")
                    #expect(
                        KernelTuningGuardOracle.admits(
                            rows: rows, width: 2, topK: 1, sorted: sorted),
                        "unsorted r\(rows) w2 k1")
                    #expect(
                        KernelTuningGuardOracle.admits(
                            rows: rows, width: 2, topK: 8, sorted: sorted)
                            == (rows <= 3 || sorted),
                        "w2 k8 r\(rows) sorted \(sorted)")
                }
                // Width 2, topK 8, rows 4...7: 64 or more assignments, sorted path.
                for rows in 4 ... 7 {
                    let assignments = rows * 2 * 8
                    #expect(assignments >= 64)
                    #expect(rows * 2 <= 16)
                    #expect(
                        KernelTuningGuardOracle.admits(
                            rows: rows, width: 2, topK: 8, sorted: sorted) == sorted,
                        "sorted r\(rows) w2 k8")
                }
                // Width 1 and 2, topK 1: rows > 7 never reach 64 assignments.
                for width in [1, 2] {
                    for rows in [8, 16, 17] {
                        #expect(
                            !KernelTuningGuardOracle.admits(
                                rows: rows, width: width, topK: 1, sorted: sorted),
                            "k1 r\(rows) w\(width)")
                    }
                }
                // Sorted path: rows 8...16 width 1, rows 4...8 width 2.
                for rows in [8, 16] {
                    #expect(
                        KernelTuningGuardOracle.admits(
                            rows: rows, width: 1, topK: 8, sorted: sorted) == sorted,
                        "sorted r\(rows) w1 k8")
                }
                for rows in [9, 16, 17] {
                    #expect(
                        !KernelTuningGuardOracle.admits(
                            rows: rows, width: 2, topK: 8, sorted: sorted),
                        "over 16 tokens r\(rows) w2")
                }
                #expect(
                    !KernelTuningGuardOracle.admits(
                        rows: 17, width: 1, topK: 8, sorted: sorted), "17 rows w1")
                // Width 3 takes the unsorted trace only below 64 assignments.
                // Boundary: 21 * 3 * 1 = 63 admits, 22 * 3 * 1 = 66 does not.
                for rows in [1, 2, 3, 4, 7, 21] {
                    #expect(
                        KernelTuningGuardOracle.admits(
                            rows: rows, width: 3, topK: 1, sorted: sorted),
                        "width3 k1 r\(rows)")
                    #expect(
                        KernelTuningGuardOracle.admits(
                            rows: rows, width: 3, topK: 8, sorted: sorted)
                            == (rows <= 2),
                        "width3 k8 r\(rows)")
                }
                for rows in [22, 32] {
                    #expect(
                        !KernelTuningGuardOracle.admits(
                            rows: rows, width: 3, topK: 1, sorted: sorted),
                        "width3 k1 >=64 r\(rows)")
                    #expect(
                        !KernelTuningGuardOracle.admits(
                            rows: rows, width: 3, topK: 8, sorted: sorted),
                        "width3 k8 >=64 r\(rows)")
                }
            }
            // Exact 64-assignment boundaries: 8 * 1 * 8 and 4 * 2 * 8.
            #expect(
                KernelTuningGuardOracle.admits(rows: 7, width: 1, topK: 8, sorted: false))
            #expect(
                !KernelTuningGuardOracle.admits(rows: 8, width: 1, topK: 8, sorted: false))
            #expect(
                KernelTuningGuardOracle.admits(rows: 8, width: 1, topK: 8, sorted: true))
            #expect(
                !KernelTuningGuardOracle.admits(rows: 4, width: 2, topK: 8, sorted: false))
            #expect(
                KernelTuningGuardOracle.admits(rows: 4, width: 2, topK: 8, sorted: true))
            #expect(
                KernelTuningGuardOracle.admits(rows: 21, width: 3, topK: 1, sorted: true))
            #expect(
                !KernelTuningGuardOracle.admits(rows: 22, width: 3, topK: 1, sorted: true))
            // The unset override reads the environment-derived switch.
            #expect(
                KernelTuningGuardOracle.admits(rows: 8, width: 1, topK: 8, sorted: nil)
                    == sortedDefault)
            #expect(
                KernelTuningGuardOracle.admits(rows: 7, width: 1, topK: 8, sorted: nil))
            #expect(
                KernelTuningGuardOracle.admits(rows: 2, width: 3, topK: 8, sorted: nil))
            #expect(
                !KernelTuningGuardOracle.admits(rows: 3, width: 3, topK: 8, sorted: nil))
        }

        @Test("projection scopes keep sorted and width-3 shapes eager but not unsorted ones")
        func admitsShapeProjectionScopes() {
            func check() {
                #expect(
                    !KernelTuningGuardOracle.admits(rows: 8, width: 1, topK: 8, sorted: true))
                #expect(
                    !KernelTuningGuardOracle.admits(rows: 4, width: 2, topK: 8, sorted: true))
                #expect(
                    !KernelTuningGuardOracle.admits(rows: 2, width: 3, topK: 8, sorted: true))
                #expect(
                    !KernelTuningGuardOracle.admits(rows: 1, width: 3, topK: 1, sorted: true))
                #expect(
                    KernelTuningGuardOracle.admits(rows: 7, width: 1, topK: 8, sorted: true))
                #expect(
                    KernelTuningGuardOracle.admits(rows: 3, width: 2, topK: 8, sorted: true))
                #expect(
                    KernelTuningGuardOracle.admits(rows: 7, width: 1, topK: 1, sorted: true))
            }
            Gemma4BatchDecodeProjection.$active.withValue(true) { check() }
            Gemma4PrefillProjection.$active.withValue(true) { check() }
        }

        @Test("fused norms warmUp is gated, CPU and custom-stream fallbacks compute nothing")
        func fusedNormsWarmUpGuards() throws {
            let gatedKey = (width: 2817, dtype: DType.bfloat16)
            let gatedBefore = KernelTuningGuardOracle.hasFusedNormsResult(
                width: gatedKey.width, dtype: gatedKey.dtype)
            let gatedResult = Gemma4FusedNorms.$enabledOverride.withValue(false) {
                Gemma4FusedNorms.warmUp(width: gatedKey.width, dtype: gatedKey.dtype)
            }
            #expect(!gatedResult)
            #expect(
                KernelTuningGuardOracle.hasFusedNormsResult(
                    width: gatedKey.width, dtype: gatedKey.dtype) == gatedBefore)
            #expect(
                !Gemma4FusedNorms.$enabledOverride.withValue(false) {
                    Gemma4FusedNorms.supports(width: 2816, dtype: .bfloat16)
                })

            let cpuKey = (width: 2819, dtype: DType.float16)
            let cpuBefore = KernelTuningGuardOracle.hasFusedNormsResult(
                width: cpuKey.width, dtype: cpuKey.dtype)
            let cpuResult = Device.withDefaultDevice(.cpu) {
                Gemma4FusedNorms.$enabledOverride.withValue(true) {
                    (
                        warmUp: Gemma4FusedNorms.warmUp(
                            width: cpuKey.width, dtype: cpuKey.dtype),
                        supports: Gemma4FusedNorms.supports(
                            width: 2816, dtype: .bfloat16)
                    )
                }
            }
            #expect(!cpuResult.warmUp)
            #expect(!cpuResult.supports)
            #expect(
                KernelTuningGuardOracle.hasFusedNormsResult(
                    width: cpuKey.width, dtype: cpuKey.dtype) == cpuBefore)

            try #require(Device.defaultDevice().deviceType == .gpu)
            let streamKey = (width: 2821, dtype: DType.float32)
            let streamBefore = KernelTuningGuardOracle.hasFusedNormsResult(
                width: streamKey.width, dtype: streamKey.dtype)
            let gpu = Stream.withNewDefaultStream(device: .gpu) {
                Gemma4FusedNorms.$enabledOverride.withValue(true) {
                    (
                        onDefault: MLXProcessStreams.isOnDefaultGPUStream,
                        warmUp: Gemma4FusedNorms.warmUp(
                            width: streamKey.width, dtype: streamKey.dtype),
                        supports: Gemma4FusedNorms.supports(
                            width: streamKey.width, dtype: streamKey.dtype)
                    )
                }
            }
            #expect(!gpu.onDefault)
            #expect(!gpu.warmUp)
            #expect(!gpu.supports)
            #expect(
                KernelTuningGuardOracle.hasFusedNormsResult(
                    width: streamKey.width, dtype: streamKey.dtype) == streamBefore)
            let cpuStreamSupports = Stream.withNewDefaultStream(device: .cpu) {
                Gemma4FusedNorms.$enabledOverride.withValue(true) {
                    Gemma4FusedNorms.supports(width: 2816, dtype: .bfloat16)
                }
            }
            #expect(!cpuStreamSupports)

            let verified = KernelTuningGuardOracle.verifiedFusedNormsHost
            let warm = Gemma4FusedNorms.$enabledOverride.withValue(true) {
                Gemma4FusedNorms.warmUp(width: 2816, dtype: .bfloat16)
            }
            if verified {
                #expect(warm)
                #expect(
                    KernelTuningGuardOracle.hasFusedNormsResult(width: 2816, dtype: .bfloat16))
                #expect(
                    Gemma4FusedNorms.$enabledOverride.withValue(true) {
                        Gemma4FusedNorms.supports(width: 2816, dtype: .bfloat16)
                    })
                #expect(
                    !Gemma4FusedNorms.$enabledOverride.withValue(false) {
                        Gemma4FusedNorms.supports(width: 2816, dtype: .bfloat16)
                    })
            } else {
                #expect(!warm)
            }
            #expect(Gemma4FusedNorms.verifiedFamilies == [17])
        }

        @Test("fused norms prologue rotation and routing decline custom GPU streams")
        func fusedNormsDerivedPathsRejectCustomStreams() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let rotationCache = Gemma4FusedNorms.RotationCache()
            Stream.withNewDefaultStream(device: .gpu) {
                let rotation = Gemma4FusedNorms.$enabledOverride.withValue(true) {
                    rotationCache.rotation(
                        headDim: 256, base: 10_000, frequencies: nil, dtype: .bfloat16)
                }
                #expect(rotation == nil)
                let routing = Gemma4FusedNorms.$enabledOverride.withValue(true) {
                    Gemma4FusedNorms.routing(experts: 128, topK: 8, dtype: .bfloat16)
                }
                #expect(routing == nil)
            }
        }

        @Test("Gemma4Model wrapper forwards prepare() to the text model")
        func llmWrapperForwardsPrepare() throws {
            let configJSON = """
                {
                  "model_type": "gemma4_text",
                  "hidden_size": 192, "num_hidden_layers": 2, "intermediate_size": 384,
                  "num_attention_heads": 4, "head_dim": 16, "global_head_dim": 32,
                  "num_key_value_heads": 2, "num_global_key_value_heads": 1,
                  "num_kv_shared_layers": 0, "hidden_size_per_layer_input": 0,
                  "enable_moe_block": false, "use_double_wide_mlp": false,
                  "vocab_size": 128, "rms_norm_eps": 1e-6,
                  "sliding_window": 32, "sliding_window_pattern": 2,
                  "rope_theta": 10000, "rope_local_base_freq": 10000,
                  "attention_k_eq_v": true, "max_position_embeddings": 512
                }
                """
            let wrapped =
                #"{"model_type": "gemma4_unified", "vocab_size": 128, "text_config": "#
                + configJSON + "}"
            let config = try JSONDecoder().decode(
                MLXLLM.Gemma4Configuration.self, from: Data(wrapped.utf8))
            let model = Gemma4Model(config)
            let width = model.textModel.configuration.hiddenSize
            #expect(width == 192)
            // The text model stays the only command-buffer limits provider.
            #expect(
                !(model is CBv2DecodeCommandBufferLimitsProviding),
                "wrapper limits stay off until gated by M5 evidence")
            #expect(
                model.textModel is CBv2DecodeCommandBufferLimitsProviding)

            let normDtype = try #require(
                model.textModel.parameters().flattened().first {
                    $0.0.hasSuffix(".norm.weight") && !$0.0.contains(".layers.")
                }?.1.dtype)
            let counter = KernelTuningGuardPrepareCounter()
            let verified = KernelTuningGuardOracle.verifiedFusedNormsHost
            if verified {
                #expect(
                    !KernelTuningGuardOracle.hasFusedNormsResult(width: width, dtype: normDtype))
            }
            let observer: @Sendable () -> Void = { counter.calls += 1 }
            try Gemma4FusedNorms.$prepareObserverForTesting.withValue(observer) {
                try Gemma4FusedNorms.$enabledOverride.withValue(true) {
                    try model.prepare()
                }
            }
            #expect(
                counter.calls == 1, "wrapper prepare() must reach Gemma4TextModel.prepare()")
            if verified {
                #expect(
                    KernelTuningGuardOracle.hasFusedNormsResult(width: width, dtype: normDtype),
                    "prepare() must warm fused norms when the TaskLocal override enables them")
            }
        }

        @Test("MLXVLM Gemma4 wrapper forwards prepare() to the text model")
        func vlmWrapperForwardsPrepare() throws {
            let json = """
                {
                  "model_type": "gemma4",
                  "image_token_id": 100,
                  "video_token_id": 101,
                  "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 64,
                    "num_hidden_layers": 1,
                    "intermediate_size": 128,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 32,
                    "global_head_dim": 32,
                    "vocab_size": 128,
                    "vocab_size_per_layer_input": 0,
                    "rms_norm_eps": 1e-6,
                    "sliding_window": 16,
                    "sliding_window_pattern": 1,
                    "layer_types": ["full_attention"],
                    "tie_word_embeddings": true,
                    "hidden_size_per_layer_input": 0,
                    "num_kv_shared_layers": 0,
                    "use_double_wide_mlp": false,
                    "enable_moe_block": false,
                    "attention_k_eq_v": true
                  },
                  "vision_config": {
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "rms_norm_eps": 1e-6,
                    "patch_size": 8,
                    "position_embedding_size": 64,
                    "default_output_length": 4,
                    "pooling_kernel_size": 2
                  }
                }
                """
            let config = try JSONDecoder().decode(
                MLXVLM.Gemma4Configuration.self, from: Data(json.utf8))
            let model = MLXVLM.Gemma4(config)
            let counter = KernelTuningGuardPrepareCounter()
            let observer: @Sendable () -> Void = { counter.calls += 1 }
            try Gemma4FusedNorms.$prepareObserverForTesting.withValue(observer) {
                try model.prepare()
            }
            #expect(
                counter.calls == 1, "VLM wrapper prepare() must reach Gemma4TextModel.prepare()")
            #expect(model.textModel is CBv2DecodeCommandBufferLimitsProviding)
            #expect(!(model is CBv2DecodeCommandBufferLimitsProviding))
        }

        @Test("masked embedder structured gather keeps [B,L,vocab] shape and min-1 sentinel")
        func maskedEmbedderStructuredGatherShapeAndSentinel() {
            Device.withDefaultDevice(.cpu) {
                let (h, v, c, k) = (8, 24, 4, 2)
                let (b, l) = (2, 3)
                let n = k * (v / c)
                let embedder = Gemma4MaskedEmbedder(
                    hiddenSize: h, numCentroids: c, topK: k, vocabSize: v)
                let ordering = MLXArray((0 ..< v).map { Int32($0) })
                let centroids = MLXArray.zeros([c, h])
                embedder.setTestWeights(
                    centroidsWeight: centroids, tokenOrdering: ordering)
                let weight = MLXArray(
                    (0 ..< v * h).map { Float($0 % 7) * 0.1 + 0.05 }
                ).reshaped([v, h])
                let hidden = MLXArray(
                    (0 ..< b * l * h).map { Float($0 % 5) * 0.25 + 0.5 }
                ).reshaped([b, l, h])
                let tied = Embedding(weight: weight)
                let logits = embedder(hiddenStates: hidden, tiedEmbedding: tied)
                #expect(logits.shape == [b, l, v])
                #expect(logits.dtype == hidden.dtype)
                let rows = logits.reshaped([b * l, v])
                let reference = matmul(hidden, weight.swappedAxes(-1, -2))
                    .reshaped([b * l, v])
                let sentinel = logits.min()
                let keptAll = logits .!= sentinel
                #expect(
                    keptAll.sum().item(Int.self) == b * l * n,
                    "every row keeps its topK * vsc selected positions")
                let globalKeptMin = MLX.where(
                    keptAll, logits, MLXArray(Float.infinity)
                ).min()
                let expectedSentinel = globalKeptMin - 1.0
                #expect(
                    abs(sentinel - expectedSentinel).item(Float.self) < 1e-6,
                    "one global sentinel is min(selected over all rows) - 1")
                for rowIndex in 0 ..< b * l {
                    let row = rows[rowIndex]
                    let refRow = reference[rowIndex]
                    let kept = row .!= sentinel
                    #expect(kept.sum().item(Int.self) == n, "row \(rowIndex) selected count")
                    let agree = MLX.where(
                        kept, abs(row - refRow) .< 1e-4, MLXArray(true))
                    #expect(agree.all().item(Bool.self), "row \(rowIndex) gathered logits")
                }
            }
        }
    }
}
#endif
