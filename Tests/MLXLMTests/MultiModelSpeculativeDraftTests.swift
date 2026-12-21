// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXNN
import MLXScriptedLM
import Testing

@testable import MLXLMCommon

/// Deterministic transition-kernel fixture: each token maps to exactly one
/// high-logit successor. Used for both main and draft containers so the
/// speculative path can be exercised on CPU-sized arrays without real weights.
private final class TransitionKernelFixture: Module, LanguageModel, KVCacheDimensionProvider {
    let vocabularySize: Int
    var kvHeads: [Int] { [] }

    init(vocabularySize: Int) {
        self.vocabularySize = vocabularySize
        super.init()
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state _: LMOutput.State?, prefill _: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache _: [KVCache]?) -> MLXArray {
        let tokenIds = inputs.asArray(Int.self)
        var logits = Array(repeating: Float(-100), count: tokenIds.count * vocabularySize)
        for (position, token) in tokenIds.enumerated() {
            logits[position * vocabularySize + (token * 31 + 7) % vocabularySize] = 100
        }
        return MLXArray(logits, [1, tokenIds.count, vocabularySize])
    }
}

private final class LockedCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0

    func increment() {
        lock.lock()
        count += 1
        lock.unlock()
    }

    var value: Int {
        lock.lock()
        defer { lock.unlock() }
        return count
    }
}

@Suite(.serialized)
struct MultiModelSpeculativeDraftTests {
    private func fixtureProcessor(_ id: String) -> (TestInputProcessor, PseudoWordTokenizer) {
        let tokenizer = PseudoWordTokenizer(vocabularySize: 100)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: id),
            messageGenerator: DefaultMessageGenerator())
        return (processor, tokenizer)
    }

    private func makeContainer(_ id: String) -> ModelContainer {
        let (processor, tokenizer) = fixtureProcessor(id)
        return ModelContainer(
            context: ModelContext(
                configuration: processor.configuration,
                model: TransitionKernelFixture(vocabularySize: 100),
                processor: processor,
                tokenizer: tokenizer))
    }

    @Test func multiModelDraftPolicyIsDefaultOffAndNeedsExactOne() {
        #expect(!MultiModelSpeculativeDraftPolicy.isEnabled(environment: [:]))
        #expect(
            !MultiModelSpeculativeDraftPolicy.isEnabled(environment: [
                MultiModelSpeculativeDraftPolicy.environmentKey: "0"
            ]))
        #expect(
            !MultiModelSpeculativeDraftPolicy.isEnabled(environment: [
                MultiModelSpeculativeDraftPolicy.environmentKey: "true"
            ]))
        #expect(
            !MultiModelSpeculativeDraftPolicy.isEnabled(environment: [
                MultiModelSpeculativeDraftPolicy.environmentKey: "yes"
            ]))
        #expect(
            MultiModelSpeculativeDraftPolicy.isEnabled(environment: [
                MultiModelSpeculativeDraftPolicy.environmentKey: "1"
            ]))
    }

    @Test func disabledCoordinatorNeverInvokesLoaders() async throws {
        let calls = LockedCounter()
        let container = makeContainer("disabled-coordinator")
        let coordinator = MultiModelSpeculativeDraftCoordinator(enabled: false, limitBytes: 10_000)
        await coordinator.register(
            slot: "main", mainModelBytes: 500, estimatedDraftBytes: 100,
            loader: {
                calls.increment()
                return container
            })
        let statuses = await coordinator.refresh()
        #expect(statuses["main"]?.decision == .disabled)
        #expect(statuses["main"]?.reservedDraftBytes == 0)
        #expect(calls.value == 0)
        let snapshot = await coordinator.snapshot()
        #expect(snapshot.createdSlotCount == 0)
        #expect(snapshot.reservedDraftBytes == 0)
        do {
            _ = try await coordinator.loadOrCreateDraft(for: "main")
            Issue.record("disabled coordinator must not create a draft")
        } catch let error as SpeculativeDraftCreationError {
            #expect(error == SpeculativeDraftCreationError(slot: "main", reason: .disabled))
        }
        #expect(calls.value == 0)
    }

    @Test func sharedBudgetAdmitsPriorityAndUnregisterFreesCapacity() async throws {
        let aCalls = LockedCounter()
        let bCalls = LockedCounter()
        let container = makeContainer("budget-order")
        let coordinator = MultiModelSpeculativeDraftCoordinator(enabled: true, limitBytes: 200)
        await coordinator.register(
            slot: "a", mainModelBytes: 100, estimatedDraftBytes: 40, priority: 2,
            measureBytes: { _ in 40 },
            loader: {
                aCalls.increment()
                return container
            })
        await coordinator.register(
            slot: "b", mainModelBytes: 50, estimatedDraftBytes: 40, priority: 1,
            measureBytes: { _ in 40 },
            loader: {
                bCalls.increment()
                return container
            })
        let first = await coordinator.refresh()
        #expect(first["a"]?.decision == .created)
        #expect(first["b"]?.decision == .deferredToParent)
        #expect(aCalls.value == 1)
        #expect(bCalls.value == 0)
        let snapshot = await coordinator.snapshot()
        #expect(snapshot.totalBytes == 190)
        #expect(snapshot.reservedDraftBytes == 40)
        #expect(snapshot.createdSlotCount == 1)
        await coordinator.unregister(slot: "a")
        let second = await coordinator.refresh()
        #expect(second["b"]?.decision == .created)
        #expect(bCalls.value == 1)
        let freed = await coordinator.snapshot()
        #expect(freed.reservedDraftBytes == 40)
        #expect(freed.mainModelBytes == 50)
        #expect(freed.createdSlotCount == 1)
    }

    @Test func overBudgetMeasurementReleasesDraftAndAdmitsNextPriority() async throws {
        let container = makeContainer("over-budget")
        let coordinator = MultiModelSpeculativeDraftCoordinator(enabled: true, limitBytes: 100)
        await coordinator.register(
            slot: "large", mainModelBytes: 40, estimatedDraftBytes: 50, priority: 2,
            measureBytes: { _ in 80 },
            loader: { container })
        await coordinator.register(
            slot: "small", mainModelBytes: 0, estimatedDraftBytes: 40, priority: 1,
            measureBytes: { _ in 40 },
            loader: { container })
        let statuses = await coordinator.refresh()
        #expect(statuses["large"]?.decision == .overBudgetAfterLoad)
        #expect(statuses["small"]?.decision == .created)
        let snapshot = await coordinator.snapshot()
        #expect(snapshot.reservedDraftBytes == 40)
        #expect(snapshot.totalBytes == 80)
    }

    @Test func loaderFailureFallsBackAndFreesBudget() async throws {
        let container = makeContainer("loader-failure")
        let coordinator = MultiModelSpeculativeDraftCoordinator(enabled: true, limitBytes: 100)
        await coordinator.register(
            slot: "failing", mainModelBytes: 0, estimatedDraftBytes: 50, priority: 2,
            measureBytes: { _ in 50 },
            loader: {
                throw SpeculativeDraftCreationError(slot: "failing", reason: .loadFailed)
            })
        await coordinator.register(
            slot: "ok", mainModelBytes: 0, estimatedDraftBytes: 50, priority: 1,
            measureBytes: { _ in 50 },
            loader: { container })
        let statuses = await coordinator.refresh()
        #expect(statuses["failing"]?.decision == .loadFailed)
        #expect(statuses["ok"]?.decision == .created)
        #expect(statuses["ok"]?.reservedDraftBytes == 50)
        do {
            _ = try await coordinator.loadOrCreateDraft(for: "failing")
            Issue.record("failing loader must not return a draft")
        } catch let error as SpeculativeDraftCreationError {
            #expect(error == SpeculativeDraftCreationError(slot: "failing", reason: .loadFailed))
        }
    }

    @Test func coordinatedDraftPreservesParentTokensAndReportsTelemetry() async throws {
        let container = makeContainer("coordinated-generation")
        let coordinator = MultiModelSpeculativeDraftCoordinator(enabled: true, limitBytes: 10_000)
        await coordinator.register(
            slot: "main", mainModelBytes: 500, estimatedDraftBytes: 100,
            loader: { container })
        let created = try await coordinator.loadOrCreateDraft(for: "main")
        let draftModel = await created.perform { context in
            SendableBox(context.model)
        }.consume()
        let (processor, tokenizer) = fixtureProcessor("coordinated-generation-main")
        let mainContext = ModelContext(
            configuration: processor.configuration,
            model: TransitionKernelFixture(vocabularySize: 100),
            processor: processor,
            tokenizer: tokenizer)
        let input = LMInput(tokens: MLXArray([92, 85, 2, 95, 55, 7, 94, 42]))
        let parameters = GenerateParameters(maxTokens: 24, temperature: 0.0)
        var plain: [Int] = []
        for await generation in try generateTokens(
            input: input, parameters: parameters, context: mainContext)
        {
            if let token = generation.token { plain.append(token) }
        }
        var speculative: [Int] = []
        var telemetry: SpeculativeDecodingTelemetry?
        for await generation in try generateTokens(
            input: input, parameters: parameters, context: mainContext,
            draftModel: draftModel, numDraftTokens: 4)
        {
            if let token = generation.token { speculative.append(token) }
            if let info = generation.info { telemetry = info.speculativeDecodingTelemetry }
        }
        #expect(plain.count == 24)
        #expect(speculative == plain)
        let completion = try #require(telemetry)
        #expect(completion.roundCount > 0)
        #expect(completion.draftTokenCount > 0)
        let snapshot = await coordinator.snapshot()
        #expect(snapshot.createdSlotCount == 1)
    }

    @Test func coordinatedConfigLoadsOnceAndFallsBackWhenDisabled() async throws {
        let calls = LockedCounter()
        let container = makeContainer("coordinated-config")
        let disabled = MultiModelSpeculativeDraftCoordinator(enabled: false, limitBytes: 10_000)
        await disabled.register(
            slot: "main", mainModelBytes: 100, estimatedDraftBytes: 10,
            loader: {
                calls.increment()
                return container
            })
        let disabledConfig = SpeculativeDecodingConfig(coordinator: disabled, slot: "main")
        #expect(disabledConfig.draftModel == nil)
        do {
            _ = try await disabledConfig.loadDraftModel()
            Issue.record("disabled coordinated config must fall back")
        } catch let error as SpeculativeDraftCreationError {
            #expect(error == SpeculativeDraftCreationError(slot: "main", reason: .disabled))
        }
        #expect(calls.value == 0)

        let enabled = MultiModelSpeculativeDraftCoordinator(enabled: true, limitBytes: 10_000)
        await enabled.register(
            slot: "main", mainModelBytes: 100, estimatedDraftBytes: 10,
            loader: {
                calls.increment()
                return container
            })
        let enabledConfig = SpeculativeDecodingConfig(coordinator: enabled, slot: "main")
        _ = try await enabledConfig.loadDraftModel()
        _ = try await enabledConfig.loadDraftModel()
        #expect(calls.value == 1)
    }
}
