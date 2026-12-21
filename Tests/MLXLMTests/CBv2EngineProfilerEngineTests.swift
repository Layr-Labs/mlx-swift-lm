import Foundation
import MLX
import Testing

@_spi(Benchmarking) @testable import MLXLMCommon

@Suite("CBv2 engine profile integration", .serialized)
struct CBv2EngineProfilerEngineTests {
    private func runRequests(_ loopConfig: CBv2EngineLoopConfig) async throws
        -> (results: [CBv2SchedCollected], receipt: CBv2EngineProfileReceipt, engine: EngineV2)
    {
        let harness = CBv2SchedHarness(
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 64, prefillChunkSize: 16,
                maxWaiting: 8, enablePrefixCache: false),
            loopConfig: loopConfig)
        let streams = try [
            CBv2SchedFixtures.request(prompt: [3], maxTokens: 6),
            CBv2SchedFixtures.request(prompt: [10, 11], maxTokens: 4),
        ].map { try harness.engine.submit($0) }
        var results = Array(repeating: CBv2SchedCollected(), count: streams.count)
        await withTaskGroup(of: (Int, CBv2SchedCollected).self) { group in
            for (index, stream) in streams.enumerated() {
                group.addTask { (index, await cbv2SchedCollect(stream)) }
            }
            for await (index, collected) in group { results[index] = collected }
        }
        await harness.engine.shutdown()
        let receipt = harness.engine.engineProfileReceipt()
        return (results, receipt, harness.engine)
    }

    @Test func explicitOffIsDisabledAndDoesNotChangeTokens() async throws {
        var config = CBv2EngineLoopConfig()
        #expect(config.engineProfile == nil)
        config.engineProfile = .init(enabled: false)
        let harness = CBv2SchedHarness(loopConfig: config)
        #expect(harness.engine.engineProfileReceipt() == .disabled)
        do {
            _ = try harness.engine.beginEngineProfileObservation()
            Issue.record("beginEngineProfileObservation must throw when disabled")
        } catch {
            #expect((error as? CBv2EngineProfileError) == .profilerDisabled)
        }
        let request = CBv2SchedFixtures.request(prompt: [3], maxTokens: 5)
        let stream = try harness.engine.submit(request)
        let collected = await cbv2SchedCollect(stream)
        await harness.engine.shutdown()
        #expect(collected.tokens == [4, 5, 6, 7, 8])
        #expect(collected.finishReason == .length)
        #expect(collected.usage?.completionTokens == 5)
        #expect(harness.engine.engineProfileReceipt() == .disabled)
        #expect(!harness.engine.engineProfileReceipt().enabled)
    }

    @Test func enabledReceiptMatchesEngineCountersAndTokensAreUnchanged() async throws {
        var offConfig = CBv2EngineLoopConfig()
        offConfig.engineProfile = .init(enabled: false)
        var onConfig = CBv2EngineLoopConfig()
        onConfig.engineProfile = .init(maxSamplesPerPhase: 64)

        let baseline = try await runRequests(offConfig)
        let profiled = try await runRequests(onConfig)
        #expect(baseline.receipt == .disabled)
        #expect(profiled.results.map(\.tokens) == baseline.results.map(\.tokens))
        #expect(profiled.results.map(\.finishReason) == baseline.results.map(\.finishReason))
        #expect(
            profiled.results.map { $0.usage?.completionTokens }
                == baseline.results.map { $0.usage?.completionTokens })
        #expect(profiled.results[0].tokens == [4, 5, 6, 7, 8, 9])
        #expect(profiled.results[1].tokens == [12, 13, 14, 15])

        let receipt = profiled.receipt
        #expect(receipt.enabled)
        #expect(receipt.complete)
        #expect(receipt.scope == 1)
        #expect(receipt.schemaVersion == CBv2EngineProfileReceipt.currentSchemaVersion)
        #expect(receipt.counters.stepsExecuted == UInt64(profiled.engine.stepCount))
        #expect(receipt.counters.chainedSteps == UInt64(profiled.engine.chainedStepCount))
        #expect(receipt.counters.preemptions == UInt64(profiled.engine.preemptionCount))
        #expect(receipt.counters.stepsExecuted > 0)
        #expect(receipt.counters.plannedRows >= 2)
        #expect(receipt.counters.plannedTokens >= 8)
        #expect(receipt.bounds.maxSamplesPerPhase == 64)
        #expect(receipt.bounds.droppedPhaseSamples == 0)
        #expect(receipt.provenance == .standard)

        let phases = Dictionary(
            uniqueKeysWithValues: receipt.phases.map { ($0.phase, $0) })
        for required in [
            CBv2EngineProfilePhase.engineStep, .plan, .finalize, .finalizeReadback,
        ] {
            let phase = try #require(phases[required])
            #expect(phase.count > 0)
            #expect(phase.retainedSamples == Int(clamping: phase.count))
            #expect(phase.totalNanos > 0)
            #expect(phase.minNanos <= phase.p50Nanos)
            #expect(phase.p50Nanos <= phase.p95Nanos)
            #expect(phase.p95Nanos <= phase.p99Nanos)
            #expect(phase.p99Nanos <= phase.maxNanos)
            #expect(phase.samplesComplete)
        }
        #expect(
            receipt.phases.map(\.phase.rawValue)
                == receipt.phases.map(\.phase.rawValue).sorted())
        let events = Dictionary(
            uniqueKeysWithValues: receipt.events.map { ($0.event, $0.count) })
        #expect((events[.tick] ?? 0) > 0)
        #expect((events[.finalizeEntered] ?? 0) > 0)
        #expect((events[.readbackCompleted] ?? 0) > 0)
        #expect(
            (events[.launchChained] ?? 0) + (events[.launchGeneral] ?? 0)
                + (events[.launchMTP] ?? 0) > 0)
        #expect(phases[.engineStep]?.count == events[.tick])
        #expect(phases[.finalize]?.count == events[.finalizeEntered])
        #expect(phases[.finalizeReadback]?.count == events[.readbackCompleted])
        #expect(receipt.packedPrefill != nil)
        #expect(
            try CBv2EngineProfileReceipt.decode(from: try receipt.jsonData()) == receipt)

        let reset = try profiled.engine.beginEngineProfileObservation()
        #expect(reset.scope == receipt.scope + 1)
        #expect(reset.complete)
        #expect(reset.phases.isEmpty)
        #expect(reset.events.isEmpty)
        #expect(reset.bounds.droppedPhaseSamples == 0)
        #expect(reset.counters.plannedRows == 0)
        #expect(reset.counters.plannedTokens == 0)
        #expect(reset.counters.stepsExecuted == receipt.counters.stepsExecuted)
    }
}
