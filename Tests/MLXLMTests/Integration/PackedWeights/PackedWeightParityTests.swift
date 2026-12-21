// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

private final class PackedTestWeight: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray

    init(shape: [Int], dtype: DType) {
        _weight.wrappedValue = MLXArray.zeros(shape, dtype: dtype)
        super.init()
    }
}

private final class PackedTestSwitchMLP: Module {
    @ModuleInfo(key: "gate_up_proj") var gateUpProj: PackedTestWeight

    override init() {
        _gateUpProj.wrappedValue = PackedTestWeight(shape: [2, 64, 128], dtype: .bfloat16)
        super.init()
    }
}

private final class PackedTestMLP: Module {
    @ModuleInfo(key: "switch_mlp") var switchMLP: PackedTestSwitchMLP

    override init() {
        _switchMLP.wrappedValue = PackedTestSwitchMLP()
        super.init()
    }
}

private final class PackedTestLayer: Module {
    @ModuleInfo(key: "mlp") var mlp: PackedTestMLP
    @ModuleInfo(key: "proj") var proj: Linear

    override init() {
        _mlp.wrappedValue = PackedTestMLP()
        _proj.wrappedValue = Linear(16, 16, bias: false)
        super.init()
    }
}

private final class PackedTestInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [PackedTestLayer]

    override init() {
        _embedTokens.wrappedValue = Embedding(embeddingCount: 32, dimensions: 16)
        _layers.wrappedValue = [PackedTestLayer()]
        super.init()
    }
}

private final class PackedTestModel: Module, BaseLanguageModel {
    @ModuleInfo(key: "model") var model: PackedTestInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    override init() {
        _model.wrappedValue = PackedTestInner()
        _lmHead.wrappedValue = Linear(16, 32, bias: false)
        super.init()
    }

    func callAsFunction(_ tokens: MLXArray) -> MLXArray {
        var hidden = model.embedTokens(tokens).asType(.bfloat16)
        hidden = model.layers[0].proj(hidden)
        let bank = model.layers[0].mlp.switchMLP.gateUpProj.weight
        hidden = hidden + bank.reshaped([-1]).sum() * MLXArray(0.0).asType(.bfloat16)
        return lmHead(hidden)
    }
}

@Suite("Packed weight store: exact parameter and forward parity", .tags(.integration))
struct PackedWeightParityTests {
    private func array(_ count: Int, shape: [Int], dtype: DType, seed: Int = 0) -> MLXArray {
        let values = (0 ..< count).map { Float(($0 * 17 + seed * 5) % 31 - 15) / 16.0 }
        return MLXArray(values, shape).asType(dtype)
    }

    private func makeTemporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(
            "packed-parity-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func zeroPayload(at url: URL) throws {
        var data = try Data(contentsOf: url)
        let headerLength = data.prefix(8).withUnsafeBytes {
            $0.loadUnaligned(as: UInt64.self)
        }.littleEndian
        let start = 8 + Int(headerLength)
        data.replaceSubrange(
            start ..< data.count, with: Data(count: data.count - start))
        try data.write(to: url)
    }

    private func parameters(_ model: Module) -> [String: Data] {
        var result = [String: Data]()
        for (name, array) in model.parameters().flattened() {
            result[name] = array.asData(access: .copy).data
        }
        return result
    }

    private func output(_ model: PackedTestModel, tokens: [Int32]) -> Data {
        let input = MLXArray(tokens).reshaped([1, tokens.count])
        return model(input).asData(access: .copy).data
    }

    @Test func packedLoadMatchesBaselineAndRejectsStaleSource() throws {
        try Device.withDefaultDevice(.cpu) { try compareLoads() }
    }

    private func compareLoads() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"model_type":"qwen4_moe_text"}"#.utf8).write(
            to: directory.appendingPathComponent("config.json"))

        let checkpoint: [String: MLXArray] = [
            "model.embed_tokens.weight": array(
                32 * 16, shape: [32, 16], dtype: .bfloat16, seed: 1),
            "model.layers.0.proj.weight": array(
                16 * 16, shape: [16, 16], dtype: .bfloat16, seed: 2),
            "model.layers.0.mlp.switch_mlp.gate_up_proj.weight": array(
                2 * 64 * 128, shape: [2, 64, 128], dtype: .bfloat16, seed: 3),
            "lm_head.weight": array(32 * 16, shape: [32, 16], dtype: .bfloat16, seed: 4),
        ]
        let shardURL = directory.appendingPathComponent("model.safetensors")
        try save(arrays: checkpoint, url: shardURL)
        let originalShardBytes = try Data(contentsOf: shardURL)
        let tokens: [Int32] = [1, 5, 9]

        let baseline = PackedTestModel()
        try PackedWeightFormat.$enabledOverride.withValue(false) {
            try loadWeights(modelDirectory: directory, model: baseline)
        }
        let baselineParameters = parameters(baseline)
        let baselineOutput = output(baseline, tokens: tokens)

        let packURL = directory.appendingPathComponent(PackedWeightFormat.defaultFileName)
        let header = try PackedWeightConverter.write(
            model: baseline, modelDirectory: directory, to: packURL)
        #expect(header.modelType == "qwen4_moe_text")
        #expect(header.tensors.count == 4)
        let bank = try #require(
            header.tensors.first {
                $0.name == "model.layers.0.mlp.switch_mlp.gate_up_proj.weight"
            })
        #expect(bank.residency == .lazy)
        #expect(bank.isZeroCopyEligible)
        let proj = try #require(header.tensors.first { $0.name == "model.layers.0.proj.weight" })
        #expect(proj.residency == .hot)
        #expect(!proj.isZeroCopyEligible)

        // Conversion and verification are read-only on the checkpoint, the
        // header checksum equals the byte-exact digest of the loaded baseline
        // parameters, and a tampered pack copy fails verification.
        #expect(try Data(contentsOf: shardURL) == originalShardBytes)
        let verified = try PackedWeightVerifier.verify(url: packURL)
        #expect(header.weightsDigest == verified.weightsDigest)
        let baselineDigest = try PackedWeightModelDigest.compute(model: baseline)
        #expect(baselineDigest.weightsDigest == verified.weightsDigest)
        #expect(baselineDigest.tensorCount == 4)
        #expect(baselineDigest.payloadBytes == verified.payloadBytes)
        let packFile = try PackedWeightFile(url: packURL)
        let bankEntry = try #require(
            packFile.entry(named: "model.layers.0.mlp.switch_mlp.gate_up_proj.weight"))
        var tamperedPack = try Data(contentsOf: packURL)
        tamperedPack[packFile.fileOffset(for: bankEntry) + 7] ^= 0xff
        let tamperedURL = directory.appendingPathComponent("tampered.wpack")
        try tamperedPack.write(to: tamperedURL)
        #expect(throws: PackedWeightFormatError.checksumMismatch(bankEntry.name)) {
            _ = try PackedWeightVerifier.verify(url: tamperedURL)
        }
        #expect(
            try PackedWeightVerifier.verify(url: packURL).weightsDigest
                == baselineDigest.weightsDigest)

        // Pipeline mismatches decline before mapping: a bf16-converted pack
        // when the stock conversion gate is not exactly "1", or a resident-PLE
        // model with no shards.
        let requiredKeys = Set(baselineParameters.keys)
        for value in ["0", "false", "off", "", "no", "2"] {
            let bf16Off = try PackedWeightLoader.loadCheckpoint(
                packURL: packURL, modelDirectory: directory, modelType: "qwen4_moe_text",
                urls: [shardURL], requiredParameterKeys: requiredKeys,
                environment: ["DARKBLOOM_BF16_WEIGHTS": value],
                isRead: { _ in true }, log: { _ in })
            #expect(bf16Off == nil, "bf16 value \(value)")
        }
        let bf16On = try PackedWeightLoader.loadCheckpoint(
            packURL: packURL, modelDirectory: directory, modelType: "qwen4_moe_text",
            urls: [shardURL], requiredParameterKeys: requiredKeys,
            environment: ["DARKBLOOM_BF16_WEIGHTS": "1"],
            isRead: { _ in true }, log: { _ in })
        #expect(bf16On != nil)
        let needsShards = try PackedWeightLoader.loadCheckpoint(
            packURL: packURL, modelDirectory: directory, modelType: "qwen4_moe_text",
            urls: [shardURL], requiredParameterKeys: requiredKeys,
            requiresNgramShards: true, environment: [:], isRead: { _ in true }, log: { _ in })
        #expect(needsShards == nil)

        // A damaged excluded bank distinguishes an early filter refusal from a checksum read.
        var refusal = ""
        let filtered = try PackedWeightLoader.loadCheckpoint(
            packURL: tamperedURL, modelDirectory: directory, modelType: "qwen4_moe_text",
            urls: [shardURL], requiredParameterKeys: requiredKeys.subtracting([bankEntry.name]),
            isRead: { $0 != bankEntry.name }, log: { refusal = $0 })
        #expect(filtered == nil)
        #expect(refusal.contains("pack contains excluded tensors"))

        // Measure identical fresh model loads in balanced order. No model files outside this fixture.
        for usePack in [false, true, true, false, false, true, true, false] {
            let sample = PackedTestModel()
            let elapsed = try ContinuousClock().measure {
                try PackedWeightFormat.$enabledOverride.withValue(usePack) {
                    try loadWeights(modelDirectory: directory, model: sample)
                }
            }
            print("packed_fixture enabled=\(usePack) load=\(elapsed) bytes=\(verified.payloadBytes)")
            #expect(parameters(sample) == baselineParameters)
        }

        let packed = PackedTestModel()
        try PackedWeightFormat.$enabledOverride.withValue(true) {
            try loadWeights(modelDirectory: directory, model: packed)
        }
        #expect(parameters(packed) == baselineParameters)
        #expect(output(packed, tokens: tokens) == baselineOutput)
        #expect(
            try PackedWeightModelDigest.compute(model: packed).weightsDigest
                == baselineDigest.weightsDigest)

        // Compare a greedy decode trajectory, feeding the previous prediction back.
        var history = tokens
        for _ in 0 ..< 8 {
            let input = MLXArray(history).reshaped([1, history.count])
            let expected = argMax(baseline(input), axis: -1).asArray(Int32.self)
            let actual = argMax(packed(input), axis: -1).asArray(Int32.self)
            #expect(actual == expected)
            history.append(try #require(actual.last))
        }
        // A valid header with a damaged lazy payload must be refused at runtime.
        let corruptPayload = try PackedWeightLoader.loadCheckpoint(
            packURL: tamperedURL, modelDirectory: directory, modelType: "qwen4_moe_text",
            urls: [shardURL], requiredParameterKeys: requiredKeys, isRead: { _ in true })
        #expect(corruptPayload == nil)
        try tamperedPack.write(to: packURL, options: .atomic)
        let refused = PackedTestModel()
        try PackedWeightFormat.$enabledOverride.withValue(true) {
            try loadWeights(modelDirectory: directory, model: refused)
        }
        #expect(parameters(refused) == baselineParameters)
        _ = try PackedWeightConverter.write(model: baseline, modelDirectory: directory, to: packURL)
        try zeroPayload(at: shardURL)
        let stock = PackedTestModel()
        try PackedWeightFormat.$enabledOverride.withValue(false) {
            try loadWeights(modelDirectory: directory, model: stock)
        }
        let stockParameters = parameters(stock)
        #expect(
            stockParameters["model.layers.0.proj.weight"]
                != baselineParameters["model.layers.0.proj.weight"])
        #expect(
            try PackedWeightModelDigest.compute(model: stock).weightsDigest
                != baselineDigest.weightsDigest)
        #expect(stockParameters["model.layers.0.proj.weight"] == Data(count: 16 * 16 * 2))

        let stale = PackedTestModel()
        try PackedWeightFormat.$enabledOverride.withValue(true) {
            try loadWeights(modelDirectory: directory, model: stale)
        }
        #expect(parameters(stale) == stockParameters)

        // A corrupt pack declines and the stock loader still runs.
        var corrupt = try Data(contentsOf: packURL)
        corrupt[0] = 0
        try corrupt.write(to: packURL, options: .atomic)
        let fallback = PackedTestModel()
        try PackedWeightFormat.$enabledOverride.withValue(true) {
            try loadWeights(modelDirectory: directory, model: fallback)
        }
        #expect(parameters(fallback) == stockParameters)
    }

    @Test func incompletePackInventoryDeclinesToStockLoader() throws {
        try Device.withDefaultDevice(.cpu) { try checkIncompletePack() }
    }

    private func checkIncompletePack() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"model_type":"qwen4_moe_text"}"#.utf8).write(
            to: directory.appendingPathComponent("config.json"))
        let checkpoint: [String: MLXArray] = [
            "model.embed_tokens.weight": array(
                32 * 16, shape: [32, 16], dtype: .bfloat16, seed: 1),
            "model.layers.0.proj.weight": array(
                16 * 16, shape: [16, 16], dtype: .bfloat16, seed: 2),
            "model.layers.0.mlp.switch_mlp.gate_up_proj.weight": array(
                2 * 64 * 128, shape: [2, 64, 128], dtype: .bfloat16, seed: 3),
            "lm_head.weight": array(32 * 16, shape: [32, 16], dtype: .bfloat16, seed: 4),
        ]
        let shardURL = directory.appendingPathComponent("model.safetensors")
        try save(arrays: checkpoint, url: shardURL)
        let baseline = PackedTestModel()
        try PackedWeightFormat.$enabledOverride.withValue(false) {
            try loadWeights(modelDirectory: directory, model: baseline)
        }
        let parameters = baseline.parameters().flattened().sorted { $0.0 < $1.0 }
        let urls = try safetensorWeightURLs(
            in: directory, selection: .automatic, additionalFiles: [])
        let payloads =
            try parameters
            .filter { $0.0 != "model.layers.0.proj.weight" }
            .map { name, array -> PackedTensorPayload in
                guard let dtype = PackedDType(array.dtype) else {
                    throw PackedWeightFormatError.malformedHeader(name)
                }
                return PackedTensorPayload(
                    name: name, dtype: dtype, shape: array.shape,
                    data: array.asData(access: .copy).data)
            }
        let packURL = directory.appendingPathComponent(PackedWeightFormat.defaultFileName)
        try zeroPayload(at: shardURL)
        _ = try PackedWeightWriter.write(
            to: packURL, modelType: "qwen4_moe_text",
            configDigest: PackedSourceIdentity.configDigest(modelDirectory: directory),
            sourceFiles: PackedSourceIdentity.sourceFiles(urls: urls),
            postBF16Conversion: true, payloads: payloads)

        // If the missing tensor were not declined before parameter update, the
        // strict update would throw after this zeroed stock checkpoint load.
        let model = PackedTestModel()
        try PackedWeightFormat.$enabledOverride.withValue(true) {
            try loadWeights(modelDirectory: directory, model: model)
        }
        let loaded = self.parameters(model)
        #expect(loaded.count == parameters.count)
        for (name, value) in loaded {
            #expect(value == Data(count: value.count), "\(name)")
        }
    }
}
