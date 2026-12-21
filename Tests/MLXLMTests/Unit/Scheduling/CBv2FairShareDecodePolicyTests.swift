import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// Scheduler simulations. No model, GPU or wall-clock timing.
    struct CBv2FairShareDecodePolicyTests {
        static let switchKey = "DARKBLOOM_CBV2_FAIR_SHARE_DECODE"

        static func policy(
            minTokens: Int = 1, target: Int? = nil, depth: Int = 0,
            prefillUs: Int = 100, grace: Int = 0, maxStall: Int = 64
        ) -> CBv2FairShareDecodePolicy {
            CBv2FairShareDecodePolicy(
                minDecodeTokens: minTokens, targetRoundUs: target,
                assumedDraftDepth: depth, prefillTokenUs: prefillUs,
                maxStallRounds: maxStall, shortWorkGraceUs: grace)
        }

        static func request(_ id: UInt64, prompt: Int, maxTokens: Int = 64) -> CBv2Request {
            CBv2Request(
                id: CBv2RequestID(id), promptTokens: Array(repeating: 3, count: prompt),
                maxTokens: maxTokens)
        }

        static func confirm(_ scheduler: SchedulerV2, _ plan: CBv2StepPlan) {
            for (id, _) in plan.assignments {
                guard let rec = scheduler.record(for: id),
                    rec.numComputedTokens == rec.effectiveTokenCount
                else { continue }
                scheduler.markPendingSamples(ids: [id])
                scheduler.recordSampled(id: id, token: 5)
            }
        }

        static func ids(_ plan: CBv2StepPlan) -> [UInt64] {
            plan.assignments.map(\.id.raw)
        }

        @Test func parserEnablesOnlyOnExplicitWordAndFallsBackPerKey() {
            #expect(CBv2FairShareDecodePolicy.resolve(environment: [:]) == nil)
            for off in ["", "0", "false", "off", "no", "2", "on-grid"] {
                #expect(CBv2FairShareDecodePolicy.resolve(environment: [Self.switchKey: off]) == nil)
            }
            guard
                let defaults = CBv2FairShareDecodePolicy.resolve(environment: [Self.switchKey: " On "])
            else {
                Issue.record("expected the switch to parse")
                return
            }
            #expect(defaults.minDecodeTokens == 1)
            #expect(defaults.targetRoundUs == nil)
            #expect(defaults.decodeFixedUs == 3900)
            #expect(defaults.decodeRowUs == 1530)
            #expect(defaults.assumedDraftDepth == 1)
            #expect(defaults.contextNsPerRowToken == 3)
            #expect(defaults.prefillTokenUs == 103)
            #expect(defaults.sliceOverheadUs == 0)
            #expect(defaults.maxStallRounds == 64)
            #expect(defaults.shortWorkGraceUs == 1000)

            guard
                let tuned = CBv2FairShareDecodePolicy.resolve(environment: [
                    Self.switchKey: "TRUE",
                    CBv2FairShareDecodePolicy.minTokensKey: "8",
                    CBv2FairShareDecodePolicy.targetRoundUsKey: "7240",
                    CBv2FairShareDecodePolicy.decodeFixedUsKey: "3900",
                    CBv2FairShareDecodePolicy.decodeRowUsKey: "1530",
                    CBv2FairShareDecodePolicy.assumedDepthKey: "0",
                    CBv2FairShareDecodePolicy.contextNsKey: "3",
                    CBv2FairShareDecodePolicy.prefillTokenUsKey: "103",
                    CBv2FairShareDecodePolicy.sliceOverheadUsKey: "250",
                    CBv2FairShareDecodePolicy.maxStallRoundsKey: "100000",
                    CBv2FairShareDecodePolicy.shortGraceUsKey: "0",
                ])
            else {
                Issue.record("expected the tuned policy to parse")
                return
            }
            #expect(tuned.minDecodeTokens == 8)
            #expect(tuned.targetRoundUs == 7240)
            #expect(tuned.assumedDraftDepth == 0)
            #expect(tuned.sliceOverheadUs == 250)
            #expect(tuned.maxStallRounds == 100_000)
            #expect(tuned.shortWorkGraceUs == 0)

            let invalid = CBv2FairShareDecodePolicy.resolve(environment: [
                Self.switchKey: "1",
                CBv2FairShareDecodePolicy.minTokensKey: "0",
                CBv2FairShareDecodePolicy.targetRoundUsKey: "0",
                CBv2FairShareDecodePolicy.decodeFixedUsKey: "-1",
                CBv2FairShareDecodePolicy.decodeRowUsKey: "row",
                CBv2FairShareDecodePolicy.assumedDepthKey: "9",
                CBv2FairShareDecodePolicy.contextNsKey: "-3",
                CBv2FairShareDecodePolicy.prefillTokenUsKey: "0",
                CBv2FairShareDecodePolicy.sliceOverheadUsKey: "x",
                CBv2FairShareDecodePolicy.maxStallRoundsKey: "0",
                CBv2FairShareDecodePolicy.shortGraceUsKey: "-1",
            ])
            #expect(invalid == defaults)
            #expect(CBv2FairShareDecodePolicy.allKeys.count == 11)
            #expect(Set(CBv2FairShareDecodePolicy.allKeys).count == 11)
        }

        @Test func costEstimateScalesWithRowsContextAndSlices() {
            let policy = CBv2FairShareDecodePolicy(assumedDraftDepth: 1)
            #expect(policy.verifyRows(decodeRowCount: 3) == 6)
            // Synthetic integer pricing for six verify positions.
            #expect(policy.decodeCostUs(decodeRowCount: 3, maxContextTokens: 300_000) == 18_480)
            #expect(policy.decodeCostUs(decodeRowCount: 1, maxContextTokens: 0) == 6960)
            #expect(
                policy.workCostUs(
                    cellTokens: 2048, sliced: false, layersPerSlice: 1, modelLayerCount: 48) == 2048
                    * 103)
            // One of 4 slices over 48 layers: a quarter of the tokens plus overhead.
            #expect(
                policy.workCostUs(
                    cellTokens: 2048, sliced: true, layersPerSlice: 12, modelLayerCount: 48)
                    == (2048 * 103 * 12) / 48)
            let overhead = CBv2FairShareDecodePolicy(sliceOverheadUs: 250)
            #expect(
                overhead.workCostUs(
                    cellTokens: 2048, sliced: true, layersPerSlice: 12, modelLayerCount: 48)
                    == (2048 * 103 * 12) / 48 + 250)
            #expect(overhead.creditCapUs(targetRoundUs: 7240) == 2048 * 103 + 7240 + 1000 + 1)
        }

        private final class Capacity: CBv2StepCapacity {
            var refused: CBv2RequestID?
            var held: [CBv2RequestID: Int] = [:]
            func reserve(id: CBv2RequestID, additionalTokens: Int) throws {
                if id == refused {
                    throw CBv2KVError.capacityExhausted(needed: additionalTokens, available: 0)
                }
                held[id, default: 0] += additionalTokens
            }
            func unreserve(id: CBv2RequestID, tokens: Int) {
                held[id, default: 0] -= tokens
            }
            func releaseAll(id: CBv2RequestID) { held[id] = nil }
            func hasHeadroom(additionalTokens: Int) -> Bool { true }
        }

        private static func make(
            enabled: Bool = true, layers: Int = 1, grid: Int = 2048, capacity: CBv2StepCapacity? = nil
        ) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 3, maxBatchedTokensPerStep: grid,
                prefillChunkSize: 512, maxConcurrentPartialPrefills: 1)
            config.decodeStepsBetweenPrefillChunks = 1
            config.finishingPromptsClaimUnderFixedGrid = false
            config.warmShortSuffixFinishingClaim = true
            if enabled {
                config.fairShareDecodePolicy = CBv2FairShareDecodePolicy(
                    targetRoundUs: 7240, maxStallRounds: 4)
            }
            let scheduler = SchedulerV2(config: config, capacity: capacity)
            scheduler.fixedPrefillChunkGrid = grid
            scheduler.disarmsSoloStripe = true
            scheduler.mixedPrefillLayers = layers
            return scheduler
        }

        @Test func inactiveConfigurationsPreserveRunningFirst() throws {
            #expect(CBv2SchedulerConfig().fairShareDecodePolicy == nil)
            let plain = Self.make()
            plain.disarmsSoloStripe = false
            for scheduler in [
                Self.make(enabled: false), Self.make(layers: 0), Self.make(layers: 2),
                Self.make(grid: 1024), plain,
            ] {
                #expect(!scheduler.fairShareConfigured)
                try scheduler.enqueue(Self.request(1, prompt: 9000))
                try scheduler.enqueue(Self.request(2, prompt: 9000))
                for _ in 0 ..< 2 {
                    let step = scheduler.plan()
                    #expect(Self.ids(step) == [1])
                    #expect(step.fairShareBefore == nil)
                }
            }
        }

        @Test func cellRotorRestoresOrderAfterRollbackAndKeepsTail() throws {
            for grid in [2048, 4096] {
                let scheduler = Self.make(grid: grid)
                for i in 1 ... 3 {
                    try scheduler.enqueue(Self.request(UInt64(i), prompt: grid * 2 + 22))
                }
                for i in [1, 2, 3, 1, 2, 3] {
                    let before = scheduler.fairShareState
                    let step = scheduler.plan()
                    #expect(Self.ids(step) == [UInt64(i)])
                    #expect(step.assignments.first?.numTokens == grid)
                    scheduler.rollback(step)
                    #expect(scheduler.fairShareState == before)
                    let replay = scheduler.plan()
                    #expect(Self.ids(replay) == [UInt64(i)])
                    #expect(replay.assignments.first?.numTokens == grid)
                }
                let tail = scheduler.plan()
                #expect(Self.ids(tail) == [1])
                #expect(tail.assignments.first?.numTokens == 22)
                #expect(scheduler.running.map { $0.id.raw } == [1, 2, 3])
            }
        }

        final class Owner: CBv2ProcessMemoryOwner, @unchecked Sendable {
            private enum Refusal: Error { case denied }
            private let lock = NSLock()
            private var refuse = false
            private var attempts = 0
            var calls: Int { lock.withLock { attempts } }
            func denyNext() { lock.withLock { refuse = true } }
            func replaceCharge(_ bytes: UInt64) throws {
                try lock.withLock {
                    attempts += 1
                    if refuse {
                        refuse = false
                        throw Refusal.denied
                    }
                }
            }
            func recordMaterialization(_ bytes: UInt64) throws {}
            func withdrawCoverage(_ bytes: UInt64) throws {}
            func retire() {}
        }

        @Test func blockedWaiterCanYieldOneTailOnlyAtALocalLimit() throws {
            for spare in [21, 22, 44, 2048] {
                let owner = Owner()
                let cap = AdmissionV2(
                    layerKinds: [.init(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 2)],
                    bytesCapacity: 16 * (8192 + spare),
                    config: .init(watermarkFraction: 0), processMemoryOwner: owner)
                let scheduler = Self.make(capacity: cap)
                for id in 1 ... 2 { try scheduler.enqueue(Self.request(UInt64(id), prompt: 4118)) }
                for _ in 0 ..< 4 {
                    try #require(scheduler.plan().assignments.map(\.numTokens) == [2048])
                }
                try scheduler.enqueue(Self.request(3, prompt: 4118))
                let before = scheduler.fairShareState
                let ids = scheduler.running.map(\.id)
                try #require(cap.bytesReserved == 8192 * 16)
                if spare >= 22 {
                    owner.denyNext()
                    let denied = scheduler.plan()
                    #expect(denied.assignments.isEmpty)
                    #expect(denied.preemptions.isEmpty)
                    #expect(cap.bytesReserved == 8192 * 16)
                    #expect(scheduler.fairShareState == before)
                }
                let plan = scheduler.plan()
                #expect(plan.preemptions.isEmpty)
                if spare == 2048 {
                    #expect(Self.ids(plan) == [3])
                    #expect(plan.assignments.map(\.numTokens) == [2048])
                    continue
                }
                #expect(plan.assignments.map(\.numTokens) == (spare >= 22 ? [22] : []))
                #expect(cap.bytesReserved == (8192 + (spare >= 22 ? 22 : 0)) * 16)
                #expect(scheduler.running.map(\.id) == ids)
                #expect(scheduler.waiting.map(\.id) == [CBv2RequestID(3)])
                scheduler.rollback(plan)
                #expect(cap.bytesReserved == 8192 * 16)
                #expect(scheduler.fairShareState == before)
                #expect(scheduler.running.map(\.numComputedTokens) == [4096, 4096])
            }
        }

        @Test func overflowDoesNotAuthorizeTheLocalLimitRetry() throws {
            let cap = AdmissionV2(
                layerKinds: [.init(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 2)],
                bytesCapacity: 16 * 2048, config: .init(watermarkFraction: 0))
            let id = CBv2RequestID(1)
            try cap.reserve(id: id, additionalTokens: 1)
            var localLimit = true
            do {
                try cap.reserveReportingLocalLimit(
                    id: id, additionalTokens: Int.max, additionalBytes: 0, localLimit: &localLimit)
                Issue.record("overflow reservation succeeded")
            } catch {
                #expect(!localLimit)
                #expect(cap.bytesReserved == 16)
            }
        }

        @Test func staleSliceNeverOwnsReusedIDOrRequeuedRange() throws {
            let scheduler = Self.make()
            let first = try scheduler.enqueue(Self.request(1, prompt: 4118))
            _ = scheduler.plan()
            let pending = CBv2PendingPrefillSlice(
                arrival: first.arrivalSeq, preemptions: first.preemptionCount,
                start: 0, count: 2048, chunkSamples: false, forMTPHistory: true,
                state: CBv2PrefillSliceState())
            #expect(pending.owns(first))
            try #require(scheduler.requeueOnCapacity(first.id))
            _ = scheduler.plan()
            #expect(first.numComputedTokens == 2048)
            #expect(!pending.owns(first))
            scheduler.finish(id: first.id, reason: .cancelled)
            let next = try scheduler.enqueue(Self.request(1, prompt: 4118))
            _ = scheduler.plan()
            #expect(next.numComputedTokens == 2048)
            #expect(!pending.owns(next))
        }

        @Test func prepaidTailsKeepTheirReservationAcrossRollback() throws {
            let prior = 2 * (4118 + 64)
            let cap = AdmissionV2(
                layerKinds: [.init(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 2)],
                bytesCapacity: 16 * prior, config: .init(watermarkFraction: 0))
            let scheduler = Self.make(capacity: cap)
            scheduler.reserveFullSequenceTokens = true
            for id in 1 ... 2 { try scheduler.enqueue(Self.request(UInt64(id), prompt: 4118)) }
            for _ in 0 ..< 4 { try #require(scheduler.plan().assignments.map(\.numTokens) == [2048]) }
            try scheduler.enqueue(Self.request(3, prompt: 4118))
            let before = scheduler.fairShareState
            for _ in 0 ..< 2 {
                let step = scheduler.plan()
                #expect(step.assignments.map(\.numTokens) == [22])
                #expect(step.preemptions.isEmpty)
                #expect(cap.bytesReserved == 16 * prior)
                scheduler.rollback(step)
                #expect(scheduler.fairShareState == before)
                #expect(cap.bytesReserved == 16 * prior)
                #expect(scheduler.running.map(\.numComputedTokens) == [4096, 4096])
            }
        }

        @Test func opaqueReservationDenialNeverAuthorizesAnotherRow() throws {
            let capacity = Capacity()
            let scheduler = Self.make(capacity: capacity)
            try scheduler.enqueue(Self.request(1, prompt: 4118))
            try scheduler.enqueue(Self.request(2, prompt: 4119))
            _ = scheduler.plan()
            capacity.refused = CBv2RequestID(2)
            let step = scheduler.plan()
            #expect(Self.ids(step).isEmpty)
            #expect(step.preemptions.isEmpty)
            #expect(capacity.held[CBv2RequestID(1)] == 2048)
            #expect(capacity.held[CBv2RequestID(2)] == nil)
            #expect(scheduler.waiting.count == 1)
            scheduler.rollback(step)
            #expect(capacity.held[CBv2RequestID(1)] == 2048)
            capacity.refused = nil
            let admitted = scheduler.plan()
            #expect(Self.ids(admitted) == [2])
        }

        @Test func stallBoundAndSuspendedCellNeverReserveOrRefundTwice() throws {
            let capacity = Capacity()
            let scheduler = Self.make(capacity: capacity)
            try scheduler.enqueue(Self.request(1, prompt: 8))
            Self.confirm(scheduler, scheduler.plan())
            let prompt = try scheduler.enqueue(Self.request(2, prompt: 4118))
            for _ in 0 ..< 4 {
                let step = scheduler.plan()
                #expect(Self.ids(step) == [1])
                Self.confirm(scheduler, step)
            }
            #expect(scheduler.fairShareState.stalls == 4)
            let before = scheduler.fairShareState
            let mixed = scheduler.plan()
            #expect(Self.ids(mixed) == [1, 2])
            #expect(capacity.held[prompt.id] == 2048)
            scheduler.rollback(mixed)
            #expect(scheduler.fairShareState == before)
            #expect(capacity.held[prompt.id] == 0)
            let replay = scheduler.plan()
            #expect(Self.ids(replay) == [1, 2])
            Self.confirm(scheduler, replay)
            // Mirror the engine's suspension at the original cursor, retaining its reservation.
            prompt.numComputedTokens = 0
            prompt.prefillSlice = CBv2PrefillLayerSlice(width: 2048)
            for _ in 0 ..< 4 {
                let step = scheduler.plan()
                #expect(Self.ids(step) == [1])
                Self.confirm(scheduler, step)
            }
            let suspended = scheduler.fairShareState
            let continuation = scheduler.plan()
            #expect(Self.ids(continuation) == [1, 2])
            #expect(capacity.held[prompt.id] == 2048)
            scheduler.rollback(continuation)
            #expect(scheduler.fairShareState == suspended)
            #expect(prompt.numComputedTokens == 0)
            #expect(capacity.held[prompt.id] == 2048)
            scheduler.suspendedScratchRetry = prompt.id
            let retry = scheduler.plan()
            #expect(Self.ids(retry) == [2])
            scheduler.rollback(retry)
            #expect(capacity.held[prompt.id] == 2048)
            #expect(scheduler.fairShareState == suspended)
        }

        @Test func threeDistinctD1ReservationsRemainSchedulerEvidenceOnly() throws {
            let scheduler = Self.make()
            for i in 1 ... 3 {
                try scheduler.enqueue(Self.request(UInt64(i), prompt: 8))
                Self.confirm(scheduler, scheduler.plan())
            }
            scheduler.speculationPlanner = { _ in 1 }
            let before = scheduler.fairShareState
            let cursors = scheduler.running.map(\.numComputedTokens)
            let plan = scheduler.plan()
            #expect(Self.ids(plan) == [1, 2, 3])
            #expect(plan.assignments.map(\.numTokens) == [2, 2, 2])
            #expect(plan.speculationFallbacks.isEmpty)
            scheduler.rollback(plan)
            #expect(scheduler.running.map(\.numComputedTokens) == cursors)
            #expect(scheduler.fairShareState == before)
        }

        @Test func deficitFollowsTheRequestAndACatchUpStepHoldsEvenShortWork() throws {
            let scheduler = Self.make()
            for id in [UInt64(1), UInt64(2)] {
                try scheduler.enqueue(Self.request(id, prompt: 8))
                Self.confirm(scheduler, scheduler.plan())
            }
            let prompt = try scheduler.enqueue(Self.request(3, prompt: 8))
            let initial = try #require(scheduler.fairShareRound(allowWaiter: true))
            let onlyFirst = CBv2StepPlan(assignments: [(CBv2RequestID(1), 2)])
            let missed = initial.accounted(onlyFirst, price: nil)
            let catchUp = CBv2FairShareRound(
                policy: initial.policy, target: 7240, prior: missed,
                running: scheduler.running, waiter: prompt)
            let order = scheduler.running.sorted(by: catchUp.decodeFirst)
            #expect(order.map(\.id.raw) == [2, 1])
            #expect(!catchUp.allows(cost: 1))
            let both = CBv2StepPlan(assignments: [(CBv2RequestID(2), 2), (CBv2RequestID(1), 2)])
            let caught = catchUp.accounted(both, price: nil)
            #expect(caught.behind.isEmpty)
            let next = CBv2FairShareRound(
                policy: initial.policy, target: 7240, prior: caught,
                running: scheduler.running, waiter: prompt)
            #expect(next.allows(cost: 1))
            #expect(!next.allows(cost: 1001))
        }

        @Test func warmedCreditReleasesWorkBeforeTheStallOverride() throws {
            let scheduler = Self.make()
            try scheduler.enqueue(Self.request(1, prompt: 8))
            Self.confirm(scheduler, scheduler.plan())
            // Four idle decode turns bank 1120 credit units at this short context.
            for _ in 0 ..< 4 { Self.confirm(scheduler, scheduler.plan()) }
            try scheduler.enqueue(Self.request(2, prompt: 12))
            let step = scheduler.plan()
            #expect(Self.ids(step) == [1, 2])
            #expect(scheduler.fairShareState.credit == 164)
            scheduler.rollback(step)
            #expect(scheduler.fairShareState.credit == 1120)
        }

        @Test func positiveCheckpointHintUsesOriginalPlanner() throws {
            for hint in [0, 64] {
                let scheduler = Self.make()
                let request = CBv2Request(
                    id: CBv2RequestID(1), promptTokens: Array(repeating: 3, count: 4118),
                    maxTokens: 64, prefixCheckpointTargetTokens: hint)
                try scheduler.enqueue(request)
                let step = scheduler.plan()
                let participated =
                    step.fairShareBefore != nil && !scheduler.fairShareState.service.isEmpty
                #expect(participated == (hint == 0))
            }
        }

        @Test func projectedDeadlineRefusesAndUnsafeInputsBypass() throws {
            let scheduler = Self.make()
            let row = try scheduler.enqueue(Self.request(1, prompt: 4118))
            guard
                case .unbounded(reason: .unsupportedScheduler) =
                    scheduler.firstTokenWorkProjection(for: row.id)
            else {
                Issue.record("Fair-share deadline forecast must decline")
                return
            }
            row.requiresWholePrefill = true
            #expect(scheduler.fairShareRound(allowWaiter: true) == nil)
            row.requiresWholePrefill = false
            scheduler.pause(row.id)
            #expect(scheduler.fairShareRound(allowWaiter: true) == nil)
            scheduler.resume(row.id)
            #expect(scheduler.fairShareRound(allowWaiter: true) != nil)
            scheduler.finish(id: row.id, reason: .cancelled)
            #expect(scheduler.fairShareRound(allowWaiter: true) == nil)
        }
    }
}
