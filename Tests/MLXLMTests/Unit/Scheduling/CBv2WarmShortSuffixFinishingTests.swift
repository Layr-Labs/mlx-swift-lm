// Copyright © 2026 Eigen Labs.
//
// Warm-hit short-suffix finishing-prompt claim (`warmShortSuffixFinishingClaim`,
// `finishingLaneMaxTokens`) on both non-fixed-grid and fixed-grid schedulers,
// plus `FirstTokenDeadlineAdmissionV2` projection parity and cold-prefill
// anti-starvation bounds. Pure scheduler tests — no MLX arrays or GPU work.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite("Warm-hit short-suffix finishing claim & projection parity")
    struct CBv2WarmShortSuffixFinishingTests {

        private func makeWarmRequest(
            _ scheduler: SchedulerV2, promptLength: Int, matched: Int, maxTokens: Int = 8
        ) throws -> CBv2Request {
            let req = CBv2SchedFixtures.request(
                prompt: Array(repeating: 4, count: promptLength), maxTokens: maxTokens)
            try scheduler.enqueue(req)
            let capability = CBv2PrefixReuseCapability.derive(
                layerKinds: CBv2SchedFixtures.tinyLayerKinds(), backend: .contiguousUnquantized)
            let plan = try #require(capability.plan(matchedBoundary: matched))
            let rec = try #require(scheduler.record(for: req.id))
            rec.prefixReusePlan = plan
            rec.numComputedTokens = plan.replayStart
            return req
        }

        private func tokens(_ plan: CBv2StepPlan, _ id: CBv2RequestID) -> Int {
            plan.assignments.first { $0.id == id }?.numTokens ?? 0
        }

        private func simulate(
            _ scheduler: SchedulerV2, until target: CBv2RequestID, limit: Int = 512
        ) -> CBv2FirstTokenScheduledWork {
            var prefill = 0
            var decode = 0
            var steps = 0
            var mixed = 0
            var shapes: [CBv2DecodeStepShape: Int] = [:]
            for _ in 0 ..< limit {
                let plan = scheduler.plan()
                var stepPrefill = 0
                var stepDecode = 0
                var decodeRows = 0
                var widest = 0
                for (id, count) in plan.assignments {
                    guard let rec = scheduler.record(for: id) else { continue }
                    let start = rec.numComputedTokens - count
                    let promptCount = min(count, max(0, rec.request.promptTokens.count - start))
                    stepPrefill += promptCount
                    stepDecode += count - promptCount
                    if count > promptCount {
                        decodeRows += 1
                        widest = max(widest, count - promptCount)
                    }
                }
                steps += 1
                prefill += stepPrefill
                decode += stepDecode
                if stepPrefill > 0, stepDecode > 0 { mixed += 1 }
                if decodeRows > 0 {
                    shapes[CBv2DecodeStepShape(rows: decodeRows, width: widest), default: 0] += 1
                }
                if CBv2SchedSim.confirm(scheduler, plan: plan).contains(target) { break }
                for rec in scheduler.running
                where rec.generatedTokenCount >= rec.request.maxTokens {
                    scheduler.finish(id: rec.id, reason: .length)
                }
            }
            return CBv2FirstTokenScheduledWork(
                prefillTokens: prefill, decodeTokens: decode, scheduledSteps: steps,
                mixedSteps: mixed, decodeSteps: shapes)
        }

        /// Under a running decode row + 32K cold prefill consuming 100% of
        /// `mixedStepPrefillTokenCap` (256 tok), a warm-hit short-suffix waiter
        /// queued behind a cold waiter claims the next step's prefill turn
        /// (beside the decode row only) instead of starving for 128 steps.
        /// `firstTokenWorkProjection` matches live scheduling exactly.
        @Test func warmHitShortSuffixPreemptsColdPrefillWhenMixedCapExhausted() throws {
            let config = CBv2SchedulerConfig(
                maxConcurrentRequests: 8, maxBatchedTokensPerStep: 4_096,
                prefillChunkSize: 2_048, maxConcurrentPartialPrefills: 1,
                mixedStepPrefillTokenCap: 256, maxWaiting: 32)
            #expect(config.warmShortSuffixFinishingClaim)
            #expect(config.finishingLaneMaxTokens == 256)
            let s = SchedulerV2(config: config)

            // Live decode row.
            let decoder = CBv2SchedFixtures.request(prompt: [1, 2, 3], maxTokens: 500)
            try s.enqueue(decoder)
            CBv2SchedSim.confirm(s, plan: s.plan())
            #expect(s.record(for: decoder.id)?.isDecodeReady == true)

            // Running 32K cold prefill consuming the full 256-tok mixed cap.
            let coldLong = CBv2SchedFixtures.request(
                prompt: Array(repeating: 7, count: 32_768), maxTokens: 8)
            try s.enqueue(coldLong)
            let firstChunk = s.plan()
            #expect(tokens(firstChunk, decoder.id) == 1)
            #expect(tokens(firstChunk, coldLong.id) == 256)
            CBv2SchedSim.confirm(s, plan: firstChunk)

            // Cold waiter ahead of a 99% RAM L1 warm hit (64-token suffix).
            let coldWaiter = CBv2SchedFixtures.request(
                prompt: Array(repeating: 8, count: 8_192), maxTokens: 8)
            try s.enqueue(coldWaiter)
            let warmHit = try makeWarmRequest(s, promptLength: 10_000, matched: 9_936)

            // Projection is bounded and dramatically smaller than the cold-starved
            // baseline (2 live steps + conservative unvisited-peer pricing under
            // #616 shared pricing, vs 160 steps with warm finishing claims off).
            guard case .bounded(let warmProjection, _) = s.firstTokenWorkProjection(for: warmHit.id)
            else {
                Issue.record("expected bounded projection for warm-hit short suffix")
                return
            }
            var disabledConfig = config
            disabledConfig.warmShortSuffixFinishingClaim = false
            let disabled = SchedulerV2(config: disabledConfig)
            let dDec = CBv2SchedFixtures.request(prompt: [1, 2, 3], maxTokens: 500)
            try disabled.enqueue(dDec)
            CBv2SchedSim.confirm(disabled, plan: disabled.plan())
            let dLong = CBv2SchedFixtures.request(
                prompt: Array(repeating: 7, count: 32_768), maxTokens: 8)
            try disabled.enqueue(dLong)
            CBv2SchedSim.confirm(disabled, plan: disabled.plan())
            try disabled.enqueue(
                CBv2SchedFixtures.request(prompt: Array(repeating: 8, count: 8_192), maxTokens: 8))
            let dWarm = try makeWarmRequest(disabled, promptLength: 10_000, matched: 9_936)
            guard
                case .bounded(let starvedProjection, _) = disabled.firstTokenWorkProjection(
                    for: dWarm.id)
            else {
                Issue.record("expected bounded starved baseline projection")
                return
            }
            #expect(warmProjection.scheduledSteps < starvedProjection.scheduledSteps)
            #expect(warmProjection.scheduledSteps == 2 + 16 + 4)
            #expect(warmProjection.prefillTokens == 32_768 - 256 + 8_192 + 64)

            // Step 1: cold prefill uses mixed cap; scheduler scans past coldWaiter
            // and arms `warmShortSuffixClaimID == warmHit.id`.
            let step1 = s.plan()
            #expect(tokens(step1, coldLong.id) == 256)
            #expect(tokens(step1, warmHit.id) == 0)
            #expect(s.warmShortSuffixClaimID == warmHit.id)
            CBv2SchedSim.confirm(s, plan: step1)

            // Step 2: warmHit claims the prefill turn beside the decoder (coldLong waits 1 step).
            let step2 = s.plan()
            #expect(tokens(step2, warmHit.id) == 64)
            #expect(tokens(step2, decoder.id) == 1)
            #expect(tokens(step2, coldLong.id) == 0)
            #expect(tokens(step2, coldWaiter.id) == 0)
            #expect(s.finishingClaimsPassed[coldLong.id] == 1)
            let sampled = CBv2SchedSim.confirm(s, plan: step2)
            #expect(sampled.contains(warmHit.id))
            #expect(warmProjection.scheduledSteps >= 2)
            #expect(warmProjection.prefillTokens >= 256 + 64)
            #expect(warmProjection.decodeTokens >= 2)
        }

        /// Anti-starvation bound: each running mid-prefill row is passed by at
        /// most `SchedulerV2.maxFinishingClaimsPerPartialPrefill` (2) warm claims,
        /// never two claim steps back-to-back, and projection mirrors the bound.
        @Test func warmHitShortSuffixBoundsColdPrefillDisplacement() throws {
            let config = CBv2SchedulerConfig(
                maxConcurrentRequests: 8, maxBatchedTokensPerStep: 4_096,
                prefillChunkSize: 2_048, maxConcurrentPartialPrefills: 1,
                mixedStepPrefillTokenCap: 256, maxWaiting: 32)
            let s = SchedulerV2(config: config)
            let decoder = CBv2SchedFixtures.request(prompt: [1, 2], maxTokens: 500)
            try s.enqueue(decoder)
            CBv2SchedSim.confirm(s, plan: s.plan())

            let coldLong = CBv2SchedFixtures.request(
                prompt: Array(repeating: 7, count: 1_536), maxTokens: 8)
            try s.enqueue(coldLong)
            CBv2SchedSim.confirm(s, plan: s.plan())

            var warmIDs: [CBv2RequestID] = []
            for _ in 0 ..< 4 {
                warmIDs.append(try makeWarmRequest(s, promptLength: 1_000, matched: 960).id)
            }

            // Project both the displaced cold prefill and the 3rd warm waiter (past pass cap).
            guard case .bounded(let coldProj, _) = s.firstTokenWorkProjection(for: coldLong.id),
                case .bounded(let thirdProj, _) = s.firstTokenWorkProjection(for: warmIDs[2])
            else {
                Issue.record("expected bounded projections under warm-hit anti-starvation bound")
                return
            }

            var coldChunks: [Int] = []
            var steps = 0
            while steps < 20, s.record(for: coldLong.id)?.isDecodeReady != true {
                let plan = s.plan()
                coldChunks.append(tokens(plan, coldLong.id))
                CBv2SchedSim.confirm(s, plan: plan)
                steps += 1
            }
            // At most 2 claim steps displaced coldLong, never back-to-back.
            #expect(
                coldChunks.filter { $0 == 0 }.count
                    == SchedulerV2.maxFinishingClaimsPerPartialPrefill)
            #expect(!zip(coldChunks, coldChunks.dropFirst()).contains { $0 == 0 && $1 == 0 })
            #expect(steps == 5 + SchedulerV2.maxFinishingClaimsPerPartialPrefill)
            // Conservative projection covers the 7 live steps + 2 unvisited peer prompts.
            #expect(coldProj.scheduledSteps >= steps)
            #expect(coldProj.scheduledSteps == steps + 2)
            // The 3rd warm waiter must NOT have been admitted before coldLong finished.
            #expect(s.record(for: warmIDs[2])?.status == .waiting)
            let remainingForThird = simulate(s, until: warmIDs[2])
            let liveThirdSteps = steps + remainingForThird.scheduledSteps
            #expect(liveThirdSteps > steps)
            #expect(thirdProj.scheduledSteps >= liveThirdSteps)
        }

        /// On a company-invariant fixed grid with default config
        /// (`finishingPromptsClaimUnderFixedGrid == false`,
        /// `warmShortSuffixFinishingClaim == true`), a warm-hit short-suffix
        /// waiter queued behind a cold waiter claims the next cell cleanly and
        /// `firstTokenWorkProjection` matches live execution.
        @Test func warmHitShortSuffixScansPastColdWaiterOnFixedGridByDefault() throws {
            let grid = 256
            let config = CBv2SchedulerConfig(
                maxConcurrentRequests: 6, maxBatchedTokensPerStep: grid + 2,
                prefillChunkSize: grid, maxConcurrentPartialPrefills: 1, maxWaiting: 16)
            #expect(!config.finishingPromptsClaimUnderFixedGrid)
            #expect(config.warmShortSuffixFinishingClaim)
            let s = SchedulerV2(config: config)
            s.fixedPrefillChunkGrid = grid
            s.disarmsSoloStripe = true

            let decoder = CBv2SchedFixtures.request(prompt: [1, 2, 3], maxTokens: 200)
            try s.enqueue(decoder)
            CBv2SchedSim.confirm(s, plan: s.plan())

            let coldLong = CBv2SchedFixtures.request(
                prompt: Array(repeating: 5, count: 1_024), maxTokens: 8)
            try s.enqueue(coldLong)
            CBv2SchedSim.confirm(s, plan: s.plan())

            let coldWaiter = CBv2SchedFixtures.request(
                prompt: Array(repeating: 6, count: 600), maxTokens: 8)
            try s.enqueue(coldWaiter)
            let warmHit = try makeWarmRequest(s, promptLength: 1_000, matched: 900)

            guard case .bounded(let projected, _) = s.firstTokenWorkProjection(for: warmHit.id)
            else {
                Issue.record("expected bounded fixed-grid warm-hit projection")
                return
            }
            let live = simulate(s, until: warmHit.id)
            #expect(live.scheduledSteps == 2)
            #expect(projected.scheduledSteps >= live.scheduledSteps)
            #expect(projected.prefillTokens >= live.prefillTokens)
        }

        /// Kill-switch (`DARKBLOOM_CBV2_WARM_FINISHING_CLAIM`) and max-tokens
        /// (`DARKBLOOM_CBV2_FINISHING_LANE_MAX_TOKENS`) parsing contracts.
        @Test func warmFinishingClaimKillSwitchAndMaxTokensParsing() {
            let claimKey = "DARKBLOOM_CBV2_WARM_FINISHING_CLAIM"
            let maxKey = "DARKBLOOM_CBV2_FINISHING_LANE_MAX_TOKENS"
            #expect(CBv2SchedulerConfig.warmShortSuffixFinishingClaim(environment: [:]))
            for off in ["0", "false", "no", " OFF "] {
                #expect(
                    !CBv2SchedulerConfig.warmShortSuffixFinishingClaim(
                        environment: [claimKey: off]), "\(off)")
            }
            for on in ["1", "true", "yes", " ON "] {
                #expect(
                    CBv2SchedulerConfig.warmShortSuffixFinishingClaim(
                        environment: [claimKey: on]), "\(on)")
            }
            #expect(
                CBv2SchedulerConfig.finishingLaneMaxTokens(environment: [:])
                    == CBv2SchedulerConfig.defaultFinishingLaneMaxTokens)
            #expect(CBv2SchedulerConfig.finishingLaneMaxTokens(environment: [maxKey: "128"]) == 128)
            #expect(CBv2SchedulerConfig.finishingLaneMaxTokens(environment: [maxKey: "0"]) == 0)
            #expect(CBv2SchedulerConfig.finishingLaneMaxTokens(environment: [maxKey: "-5"]) == 0)
            #expect(
                CBv2SchedulerConfig.finishingLaneMaxTokens(environment: [maxKey: "invalid"])
                    == CBv2SchedulerConfig.defaultFinishingLaneMaxTokens)
        }

        /// Fixed-grid warm-hit parity: an optional terminal chained successor
        /// cannot discharge mandatory decode spacing when `claimGrid` is active
        /// via `warmShortSuffixFinishingClaim`, and an armed warm claim whose
        /// prefix plan is later discarded does not admit as a cold claim when
        /// `finishingPromptsClaimUnderFixedGrid == false`.
        @Test func fixedGridWarmClaimHonorsSpacingGuardAndAdmissionRevalidation() throws {
            let grid = 256
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: grid,
                prefillChunkSize: grid, maxConcurrentPartialPrefills: 1, maxWaiting: 16)
            config.decodeStepsBetweenPrefillChunks = 2
            #expect(!config.finishingPromptsClaimUnderFixedGrid)
            #expect(config.warmShortSuffixFinishingClaim)
            let s = SchedulerV2(config: config)
            s.fixedPrefillChunkGrid = grid
            s.disarmsSoloStripe = true

            let decoder = CBv2SchedFixtures.request(prompt: [1, 2, 3], maxTokens: 200)
            try s.enqueue(decoder)
            CBv2SchedSim.confirm(s, plan: s.plan())
            let terminal = CBv2SchedFixtures.request(prompt: [4, 5], maxTokens: 1)
            try s.enqueue(terminal)
            let warmHead = try makeWarmRequest(s, promptLength: 500, matched: 400)
            let launched = s.plan()
            #expect(s.decodeOnlyStepsOwed == 2)
            #expect(
                s.firstTokenWorkProjection(
                    for: warmHead.id, inFlightAssignments: launched.assignments)
                    == .unbounded(reason: .chainedStepUnprojectable))
            guard
                case .bounded(let work, _) = s.firstTokenWorkProjection(
                    for: warmHead.id, inFlightAssignments: launched.assignments,
                    inFlightAllowsChainedSuccessor: false)
            else {
                Issue.record("expected bounded projection when chained successor is skipped")
                return
            }
            #expect(work.scheduledSteps >= 4)

            // Admission-time revalidation: arm warm claim, then discard its
            // prefix plan via `recurrentChunkWaits >= 3`; it must NOT admit as
            // a cold claim when `finishingPromptsClaimUnderFixedGrid == false`.
            let s2 = SchedulerV2(
                config: CBv2SchedulerConfig(
                    maxConcurrentRequests: 6, maxBatchedTokensPerStep: grid + 2,
                    prefillChunkSize: grid, maxConcurrentPartialPrefills: 1, maxWaiting: 16))
            s2.fixedPrefillChunkGrid = grid
            s2.disarmsSoloStripe = true
            let long = CBv2SchedFixtures.request(
                prompt: Array(repeating: 5, count: 1_024), maxTokens: 8)
            try s2.enqueue(long)
            CBv2SchedSim.confirm(s2, plan: s2.plan())
            let warm = try makeWarmRequest(s2, promptLength: 356, matched: 256)
            CBv2SchedSim.confirm(s2, plan: s2.plan())
            #expect(s2.fixedGridFinishingClaimID == warm.id)
            s2.record(for: warm.id)?.recurrentChunkWaits = 3
            let afterReset = s2.plan()
            #expect(tokens(afterReset, warm.id) == 0)
            #expect(s2.record(for: warm.id)?.prefixReusePlan == nil)
        }
    }
}
