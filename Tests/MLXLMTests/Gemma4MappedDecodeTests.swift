import Foundation
import MLX
@testable import MLXLLM
import MLXLMCommon
import Testing

/// Local, read-only 26B QAT fixture. Run alone: the load switch and the
/// parked range cache are process-wide, and both loads need the real device.
@Suite(.serialized)
struct Gemma4MappedDecodeTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_MMAP_FIXTURE"] != nil
        && ProcessInfo.processInfo.environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1"))
    func tiedEmbeddingsDecodeBeyondPrefill() throws {
        let path = try #require(ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_MMAP_FIXTURE"])
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(Gemma4Configuration.self, from: data)
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let key = MappedWeightResidency.environmentKey
        let prior = ProcessInfo.processInfo.environment[key]
        defer {
            if let prior { setenv(key, prior, 1) } else { unsetenv(key) }
            MappedWeightResidency.releaseParkedMappings()
        }
        func decode(_ mode: String) throws -> [Int] {
            setenv(key, mode, 1)
            let model = Gemma4Model(config)
            try loadWeights(modelDirectory: directory, model: model,
                perLayerQuantization: base.perLayerQuantization)
            model.train(false)
            MappedWeightResidency.releaseParkedMappings()
            let cache = model.newCache(parameters: nil)
            // Cross the 16-token fused-norm boundary between prefill and decode.
            let prompt = [2, 105, 2364, 107] + Array(1234 ... 1257) + [106, 105, 4368, 107]
            var input = MLXArray(prompt).reshaped([1, -1])
            var ids = [Int]()
            for _ in 0 ..< 8 {
                let logits = Gemma4FusedNorms.$enabledOverride.withValue(true) {
                    model(input, cache: cache)[0, -1]
                }
                let id = argMax(logits).item(Int.self)
                ids.append(id)
                input = MLXArray([id]).reshaped([1, 1])
            }
            print("Gemma mapped=\(mode) tokens=\(ids) \(MappedWeightResidency.snapshot())")
            return ids
        }
        let stock = try decode("0")
        let before = MappedWeightResidency.snapshot()
        let mapped = try decode("1")
        #expect(MappedWeightResidency.snapshot().mappedTensorBytes > before.mappedTensorBytes)
        #expect(mapped.dropFirst().allSatisfy { $0 != 0 })
        #expect(mapped == stock)
    }
}
