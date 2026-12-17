import Foundation
import MLX

@testable import MLXLMCommon

/// Runs a declarative scenario against the real `EngineV2` stack one engine
/// step at a time. The engine loop is held with its test-only suspension hook
/// so arrivals, cancellations and prefix waits land at exact scripted cycle
/// boundaries; no wall-clock timing decides scheduling.
struct CBv2ReplayDriver {
    private struct Stack {
        let engine: EngineV2
        let prefixCache: PrefixCacheV2?
    }

    func run(_ scenario: CBv2ReplayScenario) async throws -> CBv2ReplayTranscript {
        try scenario.validate()

        let specs = scenario.requests
        let requestIDs = specs.indices.map { CBv2RequestID(UInt64($0 + 1)) }
        let labelForID = Dictionary(
            uniqueKeysWithValues: zip(requestIDs, specs.map(\.label)))
        let idForLabel = Dictionary(
            uniqueKeysWithValues: zip(specs.map(\.label), requestIDs))
        let requestByLabel = Dictionary(
            uniqueKeysWithValues: zip(
                specs.map(\.label),
                specs.enumerated().map { (index, spec) in
                    scenario.makeRequest(for: spec, index: index)
                }
            ))

        let stack = try makeStack(scenario)
        let loop = stack.engine.loopForTesting
        loop.onEngineQueueSync { loop.suspendStepExecutionAtCountForTesting = loop.stepCount }

        var collectors: [String: Task<CBv2SchedCollected, Never>] = [:]
        var submitted: Set<String> = []
        var steps: [CBv2ReplayStepTranscript] = []
        var eventsByStep: [Int: [CBv2ReplayEvent]] = [:]
        for event in scenario.events {
            eventsByStep[event.atStep, default: []].append(event)
        }

        for cycle in 0 ..< scenario.cycles {
            for event in eventsByStep[cycle] ?? [] {
                switch event.kind {
                case .submit:
                    let label = event.request!
                    let stream = try stack.engine.submit(requestByLabel[label]!)
                    submitted.insert(label)
                    collectors[label] = Task {
                        await cbv2SchedCollect(
                            stream, timeoutSeconds: cbv2TestStreamTimeoutSeconds)
                    }
                    loop.onEngineQueueSync {}
                case .cancel:
                    stack.engine.cancel(idForLabel[event.request!]!)
                    loop.onEngineQueueSync {}
                case .waitPrefixEntries:
                    guard let prefixCache = stack.prefixCache else {
                        throw CBv2ReplayError.waitPrefixEntryRequiresPrefixCache
                    }
                    try await waitForPrefixEntries(prefixCache, count: event.count ?? 1)
                }
            }
            if try await runSingleCycle(loop: loop) {
                let snapshot = loop.onEngineQueueSync { () -> CBv2ReplayStepTranscript in
                    let active = loop.scheduler.running.compactMap { labelForID[$0.id] }.sorted()
                    let waiting = loop.scheduler.waiting.compactMap { labelForID[$0.id] }.sorted()
                    return CBv2ReplayStepTranscript(
                        cycle: cycle,
                        engineStepsExecuted: loop.stepCount,
                        active: active,
                        waiting: waiting,
                        hasInFlight: loop.hasInFlightStepForTesting,
                        prefixEntries: stack.prefixCache?.stats().entryCount ?? 0)
                }
                steps.append(snapshot)
            }
        }
        loop.onEngineQueueSync { loop.suspendStepExecutionAtCountForTesting = nil }

        var requestTranscripts: [CBv2ReplayRequestTranscript] = []
        for spec in specs {
            guard submitted.contains(spec.label), let task = collectors[spec.label] else {
                throw CBv2ReplayError.missingSubmit(label: spec.label)
            }
            let collected = await task.value
            guard let finishReason = collected.finishReason else {
                throw CBv2ReplayError.unfinishedRequest(label: spec.label)
            }
            guard let usage = collected.usage else {
                throw CBv2ReplayError.missingUsage(label: spec.label)
            }
            requestTranscripts.append(
                CBv2ReplayRequestTranscript(
                    label: spec.label,
                    promptTokenCount: scenario.resolvedPrompt(for: spec).count,
                    tokens: collected.tokens,
                    text: collected.text,
                    finishReason: Self.render(finishReason),
                    completionTokens: usage.completionTokens,
                    promptUsageTokens: usage.promptTokens,
                    prefixCacheHitTokens: usage.prefixCacheHitTokens))
        }
        await stack.engine.shutdown()
        return CBv2ReplayTranscript(
            scenarioName: scenario.name, requests: requestTranscripts, steps: steps)
    }

    private func makeStack(_ scenario: CBv2ReplayScenario) throws -> Stack {
        let fixture = scenario.fixture
        let scheduler = scenario.scheduler
        let enablePrefixCache = fixture.resolvedPrefixCache
        let schedulerConfig = CBv2SchedulerConfig(
            maxConcurrentRequests: scheduler.maxConcurrentRequests,
            maxBatchedTokensPerStep: scheduler.maxBatchedTokensPerStep,
            prefillChunkSize: scheduler.prefillChunkSize,
            maxWaiting: scheduler.maxWaiting,
            enablePrefixCache: enablePrefixCache)
        switch fixture.model {
        case .tinyTestModel:
            let model = TinyTestModel.make(
                seed: fixture.resolvedSeed, headDim: fixture.resolvedHeadDim,
                stackedSlidingFull: fixture.resolvedStackedSlidingFull)
            let backend = CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 28))
            let bank = CBv2LayerCacheBank(layerKinds: model.layerKinds)
            let prefixCache: PrefixCacheV2? =
                enablePrefixCache
                ? PrefixCacheV2(
                    config: .init(
                        blockSize: fixture.resolvedPrefixBlockSize,
                        promptContractID: "cbv2-replay", materializeOnDonate: false))
                : nil
            let engine = EngineV2(
                model: model, layerKinds: model.layerKinds, backend: backend,
                cacheProvider: bank, sampler: CBv2DefaultSampler(fallbackSeed: 11),
                detokenizerFactory: CBv2SchedScriptedDetokFactory(),
                schedulerConfig: schedulerConfig,
                admissionConfig: .init(watermarkFraction: 0),
                prefixCache: prefixCache)
            return Stack(engine: engine, prefixCache: prefixCache)
        case .scripted:
            let layerKinds = CBv2SchedFixtures.tinyLayerKinds()
            let engine = EngineV2(
                model: CBv2SchedScriptedModel(vocab: fixture.resolvedVocab),
                layerKinds: layerKinds,
                backend: CBv2SchedMockBackend(),
                cacheProvider: CBv2SchedMockCacheProvider(layerKinds: layerKinds),
                sampler: CBv2GreedySampler(),
                detokenizerFactory: CBv2SchedScriptedDetokFactory(),
                schedulerConfig: schedulerConfig,
                admissionConfig: .init(watermarkFraction: 0))
            return Stack(engine: engine, prefixCache: nil)
        }
    }

    /// Lets the engine run exactly one engine-step cycle: finalize the
    /// previous in-flight step, plan and launch at most one new step, then
    /// re-arm the suspension at the new step count. Returns false when the
    /// engine has neither queued work nor an in-flight step to finalize.
    private func runSingleCycle(loop: EngineLoopV2) async throws -> Bool {
        let before = loop.onEngineQueueSync {
            (
                step: loop.stepCount,
                inFlight: loop.hasInFlightStepForTesting,
                hasWork: loop.scheduler.hasWork
            )
        }
        if !before.hasWork && !before.inFlight { return false }

        loop.onEngineQueueSync { loop.suspendStepExecutionAtCountForTesting = before.step + 1 }
        let deadline = Date().addingTimeInterval(30)
        while Date() < deadline {
            let finished = loop.onEngineQueueSync { () -> Bool in
                if loop.stepCount > before.step { return true }
                if before.inFlight && !loop.hasInFlightStepForTesting { return true }
                return false
            }
            if finished {
                loop.onEngineQueueSync {
                    loop.suspendStepExecutionAtCountForTesting = loop.stepCount
                }
                return true
            }
            try await Task.sleep(nanoseconds: 500_000)
        }
        throw CBv2ReplayError.engineStalled("cycle did not complete within 30s")
    }

    private func waitForPrefixEntries(_ cache: PrefixCacheV2, count: Int) async throws {
        let deadline = Date().addingTimeInterval(15)
        while Date() < deadline {
            if cache.stats().entryCount >= count { return }
            try await Task.sleep(nanoseconds: 2_000_000)
        }
        throw CBv2ReplayError.engineStalled("prefix cache never reached \(count) entries")
    }

    private static func render(_ reason: CBv2FinishReason) -> String {
        switch reason {
        case .stop: return "stop"
        case .length: return "length"
        case .cancelled: return "cancelled"
        case .error(let message): return "error:\(message)"
        case .terminal(let cause, let message):
            return "terminal:\(String(describing: cause)):\(message)"
        }
    }
}
