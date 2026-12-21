import Testing

@testable import MLXLMCommon

extension UnitTests {
    struct FinalCellSelectionTests {
        @Test func preservesOriginalCells() {
            for n in [4118, 6144, 50_070, 131_188, 300_177] {
                let cut = (n - 1) / 2048 * 2048
                let starts = Array(repeating: cut, count: 3)
                let ends = Array(repeating: n, count: 3)
                #expect(CBv2FinalPromptCells.select(starts: starts, ends: ends, adjacent: false) == [0, 1, 2])
            }
            #expect(CBv2FinalPromptCells.select(
                starts: [4096, 4096, 4096], ends: [4118, 6144, 6146], adjacent: true) == [2])
            #expect(CBv2FinalPromptCells.select(
                starts: [4096, 4096, 6144], ends: [4118, 6144, 6146], adjacent: true) == [0, 1, 2])
            #expect(CBv2FinalPromptCells.select(
                starts: [4096, 4096, 6144], ends: [4118, 6144, 6146], adjacent: false) == nil)
        }

        @Test func malformedOrIncompleteRowsFallBack() {
            for ends in [
                [4118, 4119], [4118, 4119, 4097], [6111, 6112, 4096],
                [4118, 4120, 8194], [8195, 8195, 8195], [Int.max, 4118, 4119],
            ] {
                #expect(CBv2FinalPromptCells.select(
                    starts: [4096, 4096, 4096], ends: ends, adjacent: true) == nil)
            }
            for starts in [[4096], [0, 4096, 4096], [4095, 4096, 4096], [-2048, 4096, 4096]] {
                #expect(CBv2FinalPromptCells.select(
                    starts: starts, ends: [4118, 4119, 4120], adjacent: false) == nil)
            }
        }

        @Test func boundedCatchUpInEveryArrivalOrder() throws {
            for ends in [
                [4118, 6144, 6146], [4118, 6146, 6144], [6144, 4118, 6146],
                [6144, 6146, 4118], [6146, 4118, 6144], [6146, 6144, 4118],
            ] {
                var starts = ends.map { $0 == 4118 ? 4096 : 2048 }
                var steps = 0
                while steps < 5 {
                    let selected = try #require(
                        CBv2FinalPromptCells.select(starts: starts, ends: ends, adjacent: true))
                    steps += 1
                    for i in selected { starts[i] += min(2048, ends[i] - starts[i]) }
                    if selected.count == 3 { break }
                }
                #expect(steps == 4)
                #expect(starts == ends)
            }
            #expect(CBv2FinalPromptCells.select(
                starts: [8192, 2048, 2048], ends: [8210, 8211, 8212], adjacent: true) == nil)
        }
    }

    @Suite("Fair-share prompt tails before the first decode")
    struct CBv2FairTailTrioTests {
        private func ledger(tokens: Int) -> AdmissionV2 {
            AdmissionV2(
                layerKinds: [.init(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 2)],
                bytesCapacity: 16 * tokens, config: .init(watermarkFraction: 0))
        }

        private func make(
            _ enabled: Bool, capacity: AdmissionV2? = nil,
            configure: (inout CBv2SchedulerConfig) -> Void = { _ in }
        ) -> SchedulerV2 {
            var c = CBv2SchedulerConfig(
                maxConcurrentRequests: 3, maxBatchedTokensPerStep: 6208, prefillChunkSize: 512,
                soloPrefillStripeTokens: 2048, maxConcurrentPartialPrefills: 3, maxWaiting: 16)
            c.fairShareDecodePolicy = CBv2FairShareDecodePolicy(targetRoundUs: 7240)
            c.prefillDecodeBudget = nil
            c.decodePriorityEnabled = false
            c.finishingPromptsClaimUnderFixedGrid = false
            c.prefillDecodeMaxRows = nil
            c.multiDecodeHoldCap = nil
            c.prefillHoldWaitersCap = nil
            c.joinFairShareTails = enabled
            configure(&c)
            let scheduler = SchedulerV2(config: c, capacity: capacity)
            scheduler.fixedPrefillChunkGrid = 2048
            scheduler.disarmsSoloStripe = true
            scheduler.mixedPrefillLayers = 1
            return scheduler
        }

        private func add(_ s: SchedulerV2, _ id: Int, _ count: Int) throws {
            try s.enqueue(CBv2Request(
                id: CBv2RequestID(UInt64(id)), promptTokens: Array(repeating: 3, count: count),
                maxTokens: 512))
        }

        private func drive(
            _ s: SchedulerV2, _ lengths: [Int], arrivals: [Int] = [0, 0, 0]
        ) throws {
            let cells = lengths.map { ($0 - 1) / 2048 }.reduce(0, +)
            for step in 0 ..< cells {
                for i in 0 ..< 3 where arrivals[i] == step { try add(s, i + 1, lengths[i]) }
                let p = s.plan()
                try #require(p.assignments.map(\.numTokens) == [2048])
                try #require(p.preemptions.isEmpty)
            }
            try #require(s.running.count == 3 && s.waiting.isEmpty)
            for row in s.running {
                try #require(row.numComputedTokens == ((row.request.promptTokens.count - 1) / 2048) * 2048)
                try #require(row.generatedTokenCount == 0 && row.pendingSamples == 0)
            }
        }

        @Test func schedulerPlansThreeD1RowsAndRestoresCharges() throws {
            for lengths in [
                [4118, 4119, 4120], [6144, 6144, 6144], [50_070, 50_070, 50_070],
                [131_188, 131_188, 131_188], [300_177, 300_177, 300_177],
            ] {
                let cap = ledger(tokens: lengths.reduce(0, +) + 32)
                let s = make(true, capacity: cap)
                try drive(s, lengths)
                let state = s.fairShareState
                let bytes = cap.bytesReserved
                let cursors = s.running.map(\.numComputedTokens)
                let plan = s.plan()
                try #require(plan.assignments.map(\.numTokens) == lengths.map { ($0 - 1) % 2048 + 1 })
                #expect(plan.assignments.map(\.id.raw) == [1, 2, 3])
                #expect(plan.preemptions.isEmpty)
                s.rollback(plan)
                #expect(s.running.map(\.numComputedTokens) == cursors)
                #expect(cap.bytesReserved == bytes)
                #expect(s.fairShareState == state)
                let redo = s.plan()
                try #require(redo.assignments.map(\.numTokens) == plan.assignments.map(\.numTokens))
                let ids = redo.assignments.map(\.id)
                s.markPendingSamples(ids: ids)
                for id in ids { s.recordSampled(id: id, token: 7) }
                s.speculationPlanner = { _ in 1 }
                let verify = s.plan()
                #expect(verify.assignments.map(\.numTokens) == [2, 2, 2])
                s.rollback(verify)
                #expect(s.running.allSatisfy { $0.remainingTokens == 1 })
            }
        }

        @Test func oneCellWhenOffOrInsufficientRoomForAllThree() throws {
            let lengths = [4118, 4119, 4120]
            for enabled in [false, true] {
                let cap = ledger(tokens: 3 * 4096 + (enabled ? 25 : 2048))
                let s = make(enabled, capacity: cap)
                try drive(s, lengths)
                let bytes = cap.bytesReserved
                let plan = s.plan()
                try #require(plan.assignments.count == 1)
                #expect(plan.preemptions.isEmpty)
                s.rollback(plan)
                #expect(cap.bytesReserved == bytes)
            }
        }

        @Test func lateCacheAndSliceOverridesDeclineTrio() throws {
            for cache in [false, true] {
                let s = make(true) { config in
                    config.enablePrefixCache = cache
                    config.prefillSliceLayers = cache ? 0 : 1
                }
                try drive(s, [4118, 4119, 4120])
                let plan = s.plan()
                #expect(plan.assignments.count == 1)
                #expect(plan.preemptions.isEmpty)
            }
        }

        @Test func ownerVetoStopsThisTurnAndRollbackCannotRefundTwice() throws {
            let owner = CBv2FairShareDecodePolicyTests.Owner()
            let cap = AdmissionV2(
                layerKinds: [.init(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 2)],
                bytesCapacity: 16 * 16_384, config: .init(watermarkFraction: 0),
                processMemoryOwner: owner)
            let scheduler = make(true, capacity: cap)
            try drive(scheduler, [4118, 4119, 4120])
            let before = scheduler.fairShareState
            let calls = owner.calls
            let bytes = cap.bytesReserved
            owner.denyNext()
            let denied = scheduler.plan()
            #expect(owner.calls == calls + 1)
            #expect(denied.assignments.isEmpty && denied.preemptions.isEmpty)
            #expect(scheduler.fairShareState == before)
            #expect(cap.bytesReserved == bytes)
            let approved = scheduler.plan()
            try #require(approved.assignments.map(\.numTokens) == [22, 23, 24])
            #expect(owner.calls == calls + 2)
            #expect(cap.bytesReserved == bytes + 69 * 16)
            scheduler.rollback(approved)
            scheduler.rollback(approved)
            #expect(cap.bytesReserved == bytes)
            #expect(scheduler.running.map(\.numComputedTokens) == [4096, 4096, 4096])
            #expect(scheduler.fairShareState == before)
            let redo = scheduler.plan()
            scheduler.rollback(approved)
            #expect(cap.bytesReserved == bytes + 69 * 16)
            #expect(scheduler.running.map(\.numComputedTokens) == [4118, 4119, 4120])
            scheduler.rollback(redo)
            #expect(cap.bytesReserved == bytes)
        }

        @Test func adjacentProgressUsesOneCellThenEveryFinalRange() throws {
            for lengths in [[4118, 4119, 6146], [4118, 6146, 4119], [6146, 4118, 4119]] {
                let cap = ledger(tokens: lengths.reduce(0, +))
                let scheduler = make(true, capacity: cap) { $0.fairTailProgress = true }
                for i in lengths.indices { try add(scheduler, i + 1, lengths[i]) }
                for _ in 0 ..< 7 {
                    let step = scheduler.plan()
                    try #require(step.assignments.map(\.numTokens) == [2048])
                    #expect(step.preemptions.isEmpty)
                }
                let complete = scheduler.plan()
                #expect(complete.assignments.map(\.id.raw) == [1, 2, 3])
                #expect(complete.assignments.map(\.numTokens) == lengths.map { $0 % 2048 })
                #expect(cap.bytesReserved == lengths.reduce(0, +) * 16)
                scheduler.rollback(complete)
                #expect(cap.bytesReserved == 7 * 2048 * 16)
            }
        }
    }
}
