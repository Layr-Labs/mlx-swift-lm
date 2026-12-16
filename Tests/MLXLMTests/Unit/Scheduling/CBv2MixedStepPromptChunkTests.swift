import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// Mixed-step single-prompt-chunk quantum and the ordinary-text finishing
    /// prompt's own step (`CBv2SchedulerConfig.mixedStepSinglePromptChunk`).
    /// Pure scheduler bookkeeping: no MLX arrays, engine or model forward.
    struct CBv2MixedStepPromptChunkTests {
        private static let key = "DARKBLOOM_CBV2_MIXED_STEP_SINGLE_PROMPT_CHUNK"

        private func scheduler(
            on: Bool = true, chunk: Int = 4, budget: Int = 8, decodeSteps: Int = 0,
            partialPrefills: Int? = 1, lane: Bool = true
        ) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 8, maxBatchedTokensPerStep: budget,
                prefillChunkSize: chunk, maxConcurrentPartialPrefills: partialPrefills,
                maxWaiting: 16)
            config.finishingPromptsPassPartialCap = lane
            config.decodeStepsBetweenPrefillChunks = decodeSteps
            config.mixedStepSinglePromptChunk = on
            return SchedulerV2(config: config)
        }

        private func request(prompt: Int, maxTokens: Int = 32) -> CBv2Request {
            CBv2SchedFixtures.request(
                prompt: Array(repeating: 3, count: prompt), maxTokens: maxTokens)
        }

        /// One decode-ready running row.
        private func makeDecoder(_ scheduler: SchedulerV2, maxTokens: Int = 200) throws
            -> CBv2Request
        {
            let decoder = request(prompt: 2, maxTokens: maxTokens)
            try scheduler.enqueue(decoder)
            CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())
            #expect(scheduler.record(for: decoder.id)?.isDecodeReady == true)
            return decoder
        }

        /// Starts a long prompt with its first chunk already computed.
        @discardableResult
        private func startLong(
            _ scheduler: SchedulerV2, prompt: Int = 20, maxTokens: Int = 8
        ) throws -> CBv2Request {
            let long = request(prompt: prompt, maxTokens: maxTokens)
            try scheduler.enqueue(long)
            let plan = scheduler.plan()
            CBv2SchedSim.confirm(scheduler, plan: plan)
            return long
        }

        private func tokens(_ plan: CBv2StepPlan, _ id: CBv2RequestID) -> Int {
            plan.assignments.first { $0.id == id }?.numTokens ?? 0
        }

        private func promptTokens(_ plan: CBv2StepPlan, _ scheduler: SchedulerV2) -> Int {
            plan.assignments.reduce(0) { total, assignment in
                guard let rec = scheduler.record(for: assignment.id) else { return total }
                let start = rec.numComputedTokens - assignment.numTokens
                return total
                    + min(assignment.numTokens, max(0, rec.request.promptTokens.count - start))
            }
        }

        private func promptChunks(
            _ scheduler: SchedulerV2, id: CBv2RequestID, limit: Int = 80
        ) -> [Int] {
            var chunks: [Int] = []
            for _ in 0 ..< limit {
                guard let rec = scheduler.record(for: id),
                    rec.numComputedTokens < rec.request.promptTokens.count
                else { break }
                let before = rec.numComputedTokens
                let plan = scheduler.plan()
                if let count = plan.assignments.first(where: { $0.id == id })?.numTokens {
                    chunks.append(count)
                }
                CBv2SchedSim.confirm(scheduler, plan: plan)
                #expect((scheduler.record(for: id)?.numComputedTokens ?? before) >= before)
            }
            return chunks
        }

        @Test func switchIsOnOnlyForOnWordsAndOffRestoresCoupledPlan() throws {
            for on in ["1", "on", "true", "yes", " ON "] {
                #expect(
                    CBv2SchedulerConfig.mixedStepSinglePromptChunkOn(
                        environment: [Self.key: on]), "\(on)")
            }
            for off in ["0", "off", "false", "no", "", "2"] {
                #expect(
                    !CBv2SchedulerConfig.mixedStepSinglePromptChunkOn(
                        environment: [Self.key: off]), "\(off)")
            }
            #expect(
                !CBv2SchedulerConfig.mixedStepSinglePromptChunkOn(environment: [:]))
            #expect(
                CBv2SchedulerConfig().mixedStepSinglePromptChunk
                    == CBv2SchedulerConfig.envMixedStepSinglePromptChunk)

            // Off: the finishing prompt shares the long prompt's chunk step.
            let off = scheduler(on: false)
            _ = try makeDecoder(off)
            let longOff = try startLong(off)
            let shortOff = request(prompt: 3, maxTokens: 1)
            try off.enqueue(shortOff)
            let paired = off.plan()
            #expect(tokens(paired, longOff.id) == 4)
            #expect(tokens(paired, shortOff.id) == 3)
            #expect(promptTokens(paired, off) == 7)
        }

        @Test func finishingPromptGetsOwnStepAheadOfLongPrefill() throws {
            let on = scheduler()
            let decoder = try makeDecoder(on)
            let long = try startLong(on)
            let short = request(prompt: 3, maxTokens: 1)
            try on.enqueue(short)

            let first = on.plan()
            #expect(tokens(first, short.id) == 3)
            #expect(tokens(first, decoder.id) == 1)
            #expect(tokens(first, long.id) == 0)
            #expect(promptTokens(first, on) == 3)
            #expect(on.finishingClaimsPassed[long.id] == 1)
            CBv2SchedSim.confirm(on, plan: first)
            #expect(on.record(for: short.id)?.isDecodeReady == true)

            let second = on.plan()
            #expect(tokens(second, long.id) == 4)
            #expect(tokens(second, decoder.id) == 1)
            #expect(tokens(second, short.id) == 1)
            #expect(promptTokens(second, on) <= 4)
        }

        @Test func mixedPromptTokensStayWithinOneChunkAndCutsMatchOff() throws {
            func scenario(on: Bool) throws -> (
                maxMixed: Int, shortChunk: Int, longChunks: [Int], shortStepPrompt: Int,
                promptBeforeLongDone: Int, stepsToLongDone: Int
            ) {
                let scheduler = self.scheduler(on: on)
                let decoder = try makeDecoder(scheduler)
                let short = request(prompt: 3, maxTokens: 2)
                let long = request(prompt: 20, maxTokens: 8)
                try scheduler.enqueue(long)
                var maxMixed = 0
                var shortChunk = 0
                var shortStepPrompt = 0
                var shortSeen = false
                var longChunks: [Int] = []
                var promptTotal = 0
                var steps = 0
                for _ in 0 ..< 12 {
                    let plan = scheduler.plan()
                    steps += 1
                    let prompt = promptTokens(plan, scheduler)
                    promptTotal += prompt
                    if plan.assignments.contains(where: { $0.id == decoder.id }) {
                        maxMixed = max(maxMixed, prompt)
                    }
                    if !shortSeen,
                        let count = plan.assignments.first(where: { $0.id == short.id })?.numTokens
                    {
                        shortChunk = count
                        shortStepPrompt = prompt
                        shortSeen = true
                    }
                    if let count = plan.assignments.first(where: { $0.id == long.id })?.numTokens,
                        (scheduler.record(for: long.id)?.numComputedTokens ?? 0) <= 20
                    {
                        longChunks.append(count)
                    }
                    CBv2SchedSim.confirm(scheduler, plan: plan)
                    if (scheduler.record(for: long.id)?.numComputedTokens ?? 0) >= 20 {
                        break
                    }
                }
                return (
                    maxMixed, shortChunk, longChunks, shortStepPrompt, promptTotal, steps
                )
            }
            let off = try scenario(on: false)
            let on = try scenario(on: true)
            #expect(off.maxMixed == 7)
            #expect(on.maxMixed <= 4)
            #expect(on.shortChunk == off.shortChunk)
            #expect(on.shortStepPrompt == 3)
            #expect(on.longChunks == off.longChunks)
            #expect(on.promptBeforeLongDone == off.promptBeforeLongDone)
            #expect(off.promptBeforeLongDone == 23)
            #expect(on.stepsToLongDone == off.stepsToLongDone + 1)
        }

        @Test func ownStepReservesDecodeTokensAndKeepsTheTrimmedCut() throws {
            for on in [false, true] {
                let scheduler = self.scheduler(on: on)
                let first = try makeDecoder(scheduler)
                let second = try makeDecoder(scheduler)
                let long = try startLong(scheduler)
                let short = request(prompt: 3, maxTokens: 2)
                try scheduler.enqueue(short)
                var shortCuts: [Int] = []
                var claimDecodeTokens = 0
                for _ in 0 ..< 8 {
                    let plan = scheduler.plan()
                    let shortTokens = tokens(plan, short.id)
                    if shortTokens > 0,
                        (scheduler.record(for: short.id)?.generatedTokenCount ?? 0) == 0,
                        (scheduler.record(for: short.id)?.pendingSamples ?? 0) == 0
                    {
                        shortCuts.append(shortTokens)
                        if on, promptTokens(plan, scheduler) == shortTokens {
                            claimDecodeTokens = tokens(plan, first.id) + tokens(plan, second.id)
                        }
                    }
                    CBv2SchedSim.confirm(scheduler, plan: plan)
                    if (scheduler.record(for: long.id)?.numComputedTokens ?? 0) >= 20,
                        (scheduler.record(for: short.id)?.numComputedTokens ?? 0) >= 3
                    {
                        break
                    }
                }
                #expect(shortCuts == [2, 1], "on \(on)")
                if on { #expect(claimDecodeTokens == 2) }
            }
        }

        @Test func midPrefillRowIsPassedAtMostTwiceThenProgresses() throws {
            let scheduler = scheduler()
            let decoder = try makeDecoder(scheduler)
            let long = try startLong(scheduler, prompt: 24)
            for _ in 0 ..< 2 {
                let short = request(prompt: 3, maxTokens: 1)
                try scheduler.enqueue(short)
                let claim = scheduler.plan()
                #expect(tokens(claim, short.id) == 3)
                #expect(tokens(claim, long.id) == 0)
                #expect(tokens(claim, decoder.id) == 1)
                CBv2SchedSim.confirm(scheduler, plan: claim)
                scheduler.finish(id: short.id, reason: .length)
                let progressed = scheduler.plan()
                #expect(tokens(progressed, long.id) == 4)
                #expect(tokens(progressed, decoder.id) == 1)
                CBv2SchedSim.confirm(scheduler, plan: progressed)
            }
            #expect(scheduler.finishingClaimsPassed[long.id] == 2)
            let third = request(prompt: 3, maxTokens: 1)
            try scheduler.enqueue(third)
            let held = scheduler.plan()
            #expect(tokens(held, long.id) == 4)
            #expect(tokens(held, third.id) == 0)
            #expect(tokens(held, decoder.id) == 1)
            #expect(scheduler.mixedFinishingClaim == nil)
        }

        @Test func purePrefillBurstKeepsParentCohort() throws {
            func firstPlan(on: Bool) throws -> [(CBv2RequestID, Int)] {
                let scheduler = self.scheduler(on: on)
                for _ in 0 ..< 3 { try scheduler.enqueue(request(prompt: 4, maxTokens: 4)) }
                return scheduler.plan().assignments.map { ($0.id, $0.numTokens) }
            }
            let off = try firstPlan(on: false)
            let on = try firstPlan(on: true)
            #expect(off.map { $0.1 } == on.map { $0.1 })
            #expect(off.count == 2)
        }

        @Test func projectionRefusesUnderTheSwitchAndRollbackKeepsTheClaimSafe() throws {
            let probeOff = scheduler(on: false)
            _ = try makeDecoder(probeOff)
            _ = try startLong(probeOff)
            let probeShort = request(prompt: 3, maxTokens: 1)
            try probeOff.enqueue(probeShort)
            if case .bounded(_, _) = probeOff.firstTokenWorkProjection(for: probeShort.id) {
            } else {
                Issue.record("the parent scheduler stays predictable")
            }
            let probeOn = scheduler(on: true)
            _ = try makeDecoder(probeOn)
            _ = try startLong(probeOn)
            let probeShortOn = request(prompt: 3, maxTokens: 1)
            try probeOn.enqueue(probeShortOn)
            guard
                case .unbounded(reason: .unsupportedScheduler) =
                    probeOn.firstTokenWorkProjection(for: probeShortOn.id)
            else {
                Issue.record("the switch refuses the unsupported forecast")
                return
            }

            let on = scheduler(on: true, decodeSteps: 1)
            let first = try makeDecoder(on)
            let second = try makeDecoder(on)
            let drain = on.plan()
            CBv2SchedSim.confirm(on, plan: drain)
            #expect(on.decodeOnlyStepsOwed == 0)
            let long = request(prompt: 20, maxTokens: 8)
            try on.enqueue(long)
            CBv2SchedSim.confirm(on, plan: on.plan())
            #expect(on.record(for: long.id)?.numComputedTokens == 4)
            #expect(on.decodeOnlyStepsOwed == 1)
            let short = request(prompt: 3, maxTokens: 2)
            try on.enqueue(short)
            CBv2SchedSim.confirm(on, plan: on.plan())
            #expect(on.decodeOnlyStepsOwed == 0)
            let armedStep = on.plan()
            #expect(tokens(armedStep, long.id) == 4)
            #expect(tokens(armedStep, short.id) == 0)
            guard let claim = on.mixedFinishingClaim else {
                Issue.record("expected a captured finishing claim")
                return
            }
            #expect(claim.id == short.id && claim.tokens == 2)
            CBv2SchedSim.confirm(on, plan: armedStep)
            #expect(on.decodeOnlyStepsOwed == 1)
            let claimPlan = on.plan()
            #expect(tokens(claimPlan, short.id) == 2)
            #expect(tokens(claimPlan, first.id) == 1)
            #expect(tokens(claimPlan, second.id) == 1)
            #expect(on.decodeOnlyStepsOwed == 1)
            on.rollback(claimPlan)
            #expect(on.decodeOnlyStepsOwed == 1)
            #expect(on.record(for: short.id)?.numComputedTokens == 0)
            let recovered = on.plan()
            #expect(recovered.assignments.contains { $0.id == first.id })
        }
    }
}
