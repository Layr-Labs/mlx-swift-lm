import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized, .tags(.integration))
struct Inkling2CopyLifecycleTests {
    @Test func repeatedPreparationAndSurvivingReader() throws {
        let a = try Inkling2PagedEngineTests.model(dtype: .bfloat16)
        let b = try Inkling2PagedEngineTests.model(dtype: .bfloat16)
        let router = a.model.layers[0].mlp.router.weight
        let other = try #require(b.model.withWeightCopies { Inkling2WeightCopies.current })
        #expect(other.copy(router, requireEvaluated: false) == nil)
        weak var retired: Inkling2WeightCopies?
        do {
            let owner = try #require(a.model.withWeightCopies { Inkling2WeightCopies.current })
            retired = owner
            let first = try #require(owner.copy(router, requireEvaluated: false))
            try a.prepare()
            try a.prepare()
            #expect(a.model.withWeightCopies { Inkling2WeightCopies.current } === owner)
            #expect(owner.cached(router) === first)
            a.invalidateDecodeProjections()
            try a.prepare()
            let next = try #require(a.model.withWeightCopies { Inkling2WeightCopies.current })
            #expect(next !== owner)
            #expect(b.model.withWeightCopies { Inkling2WeightCopies.current } === other)
            let replacement = try #require(next.copy(router, requireEvaluated: false))
            let late = try #require(owner.copy(router, requireEvaluated: true))
            #expect(late === first)
            #expect(arrayEqual(late, replacement).item(Bool.self))
            if first.dtype == .bfloat16 { #expect(first !== replacement) }
        }
        #expect(retired == nil)
    }

    @Test func cancelThenReplayWithSameModel() async throws {
        let model = try Inkling2PagedEngineTests.model(dtype: .bfloat16)
        let prompt = Inkling2PagedEngineTests.prompt(43, count: 45)
        let (engine, backend) = try Inkling2PagedEngineTests.engine(model, dtype: .bfloat16, chunk: 32)
        do {
            let control = try await Inkling2PagedEngineTests.generate(
                engine, id: 1, prompt: prompt, tokens: 6)
            let victim = try engine.submit(.init(
                id: .init(2), promptTokens: prompt, sampling: .init(temperature: 0),
                maxTokens: 64, prefixCacheEnabled: false))
            engine.cancel(.init(2))
            let result = await cbv2SchedCollect(victim, timeoutSeconds: 120)
            #expect(result.finishReason == .cancelled)
            let replay = try await Inkling2PagedEngineTests.generate(
                engine, id: 3, prompt: prompt, tokens: 6)
            #expect(control.count == 6 && replay == control)
        } catch {
            await engine.shutdown()
            throw error
        }
        await engine.shutdown()
        #expect(backend.bytesInUse == 0 && backend.bytesReserved == 0)
    }
}
