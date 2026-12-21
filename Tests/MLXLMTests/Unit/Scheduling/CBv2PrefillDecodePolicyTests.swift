import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// CBv2 prefill/decode budget & priority policy (default OFF): parsers,
    /// pure credit math, decode priority, prompt-row ceiling, budget governor,
    /// hold replacement, projection refusal and rollback parity.
    struct CBv2PrefillDecodePolicyTests {
        static func scheduler(
            decodePriority: Bool = false,
            maxRows: Int? = nil,
            budgetUnits: Int? = nil,
            fixedCost: Int = 41,
            rowCost: Int = 16,
            tokenCost: Int = 1,
            layersPerSlice: Int = 0,
            modelLayers: Int = 0,
            decodeSteps: Int = 0,
            maxPrefillRows: Int? = nil,
            maxBudget: Int = 64,
            chunk: Int = 16
        ) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 8, maxBatchedTokensPerStep: maxBudget,
                prefillChunkSize: chunk, maxWaiting: 16)
            config.decodePriorityEnabled = decodePriority
            config.prefillDecodeMaxRows = maxRows
            config.prefillDecodeBudget = budgetUnits
            config.decodeFixedCost = fixedCost
            config.decodeRowCost = rowCost
            config.prefillTokenCost = tokenCost
            config.prefillSliceLayers = layersPerSlice
            config.prefillModelLayerCount = modelLayers
            config.decodeStepsBetweenPrefillChunks = decodeSteps
            config.maxPrefillRowsPerStep = maxPrefillRows
            return SchedulerV2(config: config)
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

        static func makeDecodeReady(_ scheduler: SchedulerV2, id: UInt64) throws {
            try scheduler.enqueue(request(id, prompt: 4))
            let plan = scheduler.plan()
            confirm(scheduler, plan)
            #expect(scheduler.record(for: CBv2RequestID(id))?.isDecodeReady == true)
        }

        @Test func parsersAcceptExactWordsRangesAndTrimmedIntegers() {
            #expect(
                CBv2SchedulerConfig.decodePriorityEnabled(
                    environment: ["DARKBLOOM_CBV2_DECODE_PRIORITY": "  On\n"]))
            for word in ["1", "true", "YES", "on"] {
                #expect(
                    CBv2SchedulerConfig.decodePriorityEnabled(
                        environment: ["DARKBLOOM_CBV2_DECODE_PRIORITY": word]), "\(word)")
            }
            for word in ["", "0", "false", "off", "2", "on2"] {
                #expect(
                    !CBv2SchedulerConfig.decodePriorityEnabled(
                        environment: ["DARKBLOOM_CBV2_DECODE_PRIORITY": word]), "\(word)")
            }
            #expect(
                CBv2SchedulerConfig.prefillDecodeMaxRows(
                    environment: ["DARKBLOOM_CBV2_PREFILL_DECODE_MAX_ROWS": " 8 "]) == 8)
            for raw in ["0", "9", "-1", "x", ""] {
                #expect(
                    CBv2SchedulerConfig.prefillDecodeMaxRows(
                        environment: ["DARKBLOOM_CBV2_PREFILL_DECODE_MAX_ROWS": raw]) == nil,
                    "\(raw)")
            }
            #expect(
                CBv2SchedulerConfig.prefillDecodeBudget(
                    environment: ["DARKBLOOM_CBV2_PREFILL_DECODE_BUDGET": "1000000"])
                    == 1_000_000)
            for raw in ["0", "1000001", "-5", "1.5", ""] {
                #expect(
                    CBv2SchedulerConfig.prefillDecodeBudget(
                        environment: ["DARKBLOOM_CBV2_PREFILL_DECODE_BUDGET": raw]) == nil,
                    "\(raw)")
            }
            let costParsers: [(String, ([String: String]) -> Int?)] = [
                ("DARKBLOOM_CBV2_DECODE_FIXED_COST", CBv2PrefillDecodePolicy.decodeFixedCost),
                ("DARKBLOOM_CBV2_DECODE_ROW_COST", CBv2PrefillDecodePolicy.decodeRowCost),
                ("DARKBLOOM_CBV2_PREFILL_TOKEN_COST", CBv2PrefillDecodePolicy.prefillTokenCost),
            ]
            for (key, parse) in costParsers {
                #expect(parse([key: "10000"]) == 10_000)
                #expect(parse([key: "0"]) == nil)
                #expect(parse([key: "10001"]) == nil)
                #expect(parse([key: " 7 "]) == 7)
            }
        }

        @Test func policyResolverReadsCostKeysOnlyWithBudgetOn() {
            let off = CBv2SchedulerConfig.prefillDecodePolicy(environment: [
                "DARKBLOOM_CBV2_DECODE_PRIORITY": "on",
                "DARKBLOOM_CBV2_DECODE_FIXED_COST": "99",
            ])
            #expect(off.decodePriorityEnabled)
            #expect(off.prefillDecodeBudget == nil)
            #expect(off.decodeFixedCost == nil)
            #expect(off.anyEnabled)

            let on = CBv2SchedulerConfig.prefillDecodePolicy(environment: [
                "DARKBLOOM_CBV2_PREFILL_DECODE_BUDGET": "500",
                "DARKBLOOM_CBV2_DECODE_FIXED_COST": "7",
                "DARKBLOOM_CBV2_DECODE_ROW_COST": "bad",
                "DARKBLOOM_CBV2_PREFILL_TOKEN_COST": "3",
            ])
            #expect(on.anyEnabled)
            #expect(on.prefillDecodeBudget == 500)
            #expect(on.decodeFixedCost == 7)
            #expect(on.decodeRowCost == nil)
            #expect(on.prefillTokenCost == 3)

            let empty = CBv2SchedulerConfig.prefillDecodePolicy(environment: [:])
            #expect(!empty.anyEnabled)
        }

        @Test func pureCreditMathClampsAndScalesSlices() {
            let whole = CBv2PrefillDecodeBudget.Inputs(
                decodeVerifyRows: 3, fixedCost: 41, rowCost: 16, tokenCost: 1,
                budget: 100, promptTokens: 2048)
            #expect(CBv2PrefillDecodeBudget.decodeCost(whole) == 89)
            #expect(CBv2PrefillDecodeBudget.slack(whole) == 11)
            #expect(CBv2PrefillDecodeBudget.promptWorkCost(whole) == 2048)
            #expect(CBv2PrefillDecodeBudget.creditCap(whole, maxCellTokens: 2048) == 2148)
            #expect(CBv2PrefillDecodeBudget.accrue(credit: 0, inputs: whole, maxCellTokens: 2048) == 11)
            #expect(CBv2PrefillDecodeBudget.accrue(credit: 2148, inputs: whole, maxCellTokens: 2048) == 2148)
            #expect(CBv2PrefillDecodeBudget.canAdmitPrompt(credit: 2048, inputs: whole))
            #expect(!CBv2PrefillDecodeBudget.canAdmitPrompt(credit: 2047, inputs: whole))
            #expect(CBv2PrefillDecodeBudget.consume(credit: 2048, inputs: whole) == 0)

            var sliced = whole
            sliced.promptTokens = 16
            sliced.layersPerSlice = 40
            sliced.layerCount = 64
            #expect(CBv2PrefillDecodeBudget.promptWorkCost(sliced) == 10)

            var overflow = whole
            overflow.fixedCost = Int.max
            overflow.rowCost = Int.max
            #expect(CBv2PrefillDecodeBudget.decodeCost(overflow) == Int.max)
            #expect(CBv2PrefillDecodeBudget.slack(overflow) == 0)
        }

        @Test func decodePrioritySchedulesDecodeRowsBeforePromptWorkAndRestoresOrder() throws {
            let scheduler = Self.scheduler(decodePriority: true, maxBudget: 64, chunk: 16)
            try Self.makeDecodeReady(scheduler, id: 1)
            try scheduler.enqueue(Self.request(2, prompt: 48))
            let before = scheduler.running.map(\.id)
            let plan = scheduler.plan()
            #expect(plan.assignments.first?.id == CBv2RequestID(1))
            #expect(plan.assignments.first?.numTokens == 1)
            let prompt = plan.assignments.first { $0.id == CBv2RequestID(2) }
            #expect(prompt?.numTokens == 16)
            #expect(scheduler.running.map(\.id).first == before.first)
        }

        @Test func decodePriorityReservesDecodeWidthBeforePromptChunks() throws {
            let scheduler = Self.scheduler(decodePriority: true, maxBudget: 10, chunk: 16)
            scheduler.speculationDraftTokenUpperBound = 1
            scheduler.speculationPlanner = { _ in 1 }
            try Self.makeDecodeReady(scheduler, id: 1)
            try scheduler.enqueue(Self.request(2, prompt: 32))
            let plan = scheduler.plan()
            let decode = plan.assignments.first { $0.id == CBv2RequestID(1) }
            let prompt = plan.assignments.first { $0.id == CBv2RequestID(2) }
            #expect(decode?.numTokens == 2)
            #expect(prompt?.numTokens == 8)
            #expect((decode?.numTokens ?? 0) + (prompt?.numTokens ?? 0) <= 10)
        }

        /// OFF purity at the fixed-grid finishing claim: with every policy
        /// switch off, the parent claim is admitted exactly as before even
        /// when the parent prompt-row ceiling is set.
        @Test func offFixedGridFinishingClaimIsUnchangedByRowCeiling() throws {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 8, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 256, maxConcurrentPartialPrefills: 1,
                maxWaiting: 16)
            config.finishingPromptsPassPartialCap = true
            config.finishingPromptsClaimUnderFixedGrid = true
            config.maxPrefillRowsPerStep = 1
            config.decodePriorityEnabled = false
            config.prefillDecodeMaxRows = nil
            config.prefillDecodeBudget = nil
            let scheduler = SchedulerV2(config: config)
            scheduler.fixedPrefillChunkGrid = 256
            scheduler.disarmsSoloStripe = true

            try scheduler.enqueue(Self.request(1, prompt: 1000, maxTokens: 8))
            let first = scheduler.plan()
            #expect(first.assignments.first?.numTokens == 256)
            Self.confirm(scheduler, first)
            try scheduler.enqueue(Self.request(2, prompt: 100, maxTokens: 8))

            let arm = scheduler.plan()
            #expect(arm.assignments.first { $0.id == CBv2RequestID(1) }?.numTokens == 256)
            #expect(scheduler.fixedGridFinishingClaimID == CBv2RequestID(2))
            Self.confirm(scheduler, arm)

            let claim = scheduler.plan()
            #expect(claim.assignments.first { $0.id == CBv2RequestID(2) }?.numTokens == 100)
            #expect(claim.assignments.first { $0.id == CBv2RequestID(1) } == nil)
        }

        @Test func promptRowCeilingAppliesOnlyWhileDecodeRowsLive() throws {
            let scheduler = Self.scheduler(maxRows: 1)
            try Self.makeDecodeReady(scheduler, id: 1)
            try scheduler.enqueue(Self.request(2, prompt: 8))
            try scheduler.enqueue(Self.request(3, prompt: 8))
            let plan = scheduler.plan()
            let prompted = plan.assignments.filter { $0.id != CBv2RequestID(1) }
            #expect(prompted.count == 1)

            let solo = Self.scheduler(maxRows: 1)
            try solo.enqueue(Self.request(1, prompt: 8))
            try solo.enqueue(Self.request(2, prompt: 8))
            let soloPlan = solo.plan()
            #expect(soloPlan.assignments.count == 2)
        }

        @Test func budgetGovernorGatesPromptWorkAndDecodeAlwaysRuns() throws {
            let scheduler = Self.scheduler(
                budgetUnits: 100, fixedCost: 20, rowCost: 10, tokenCost: 1,
                maxBudget: 64, chunk: 16)
            try Self.makeDecodeReady(scheduler, id: 1)
            try scheduler.enqueue(Self.request(2, prompt: 64))
            var decodeSteps = 0
            var promptTokens = 0
            for _ in 0 ..< 40 {
                let plan = scheduler.plan()
                #expect(plan.assignments.contains { $0.id == CBv2RequestID(1) && $0.numTokens == 1 })
                if plan.assignments.contains(where: { $0.id == CBv2RequestID(1) }) { decodeSteps += 1 }
                if let p = plan.assignments.first(where: { $0.id == CBv2RequestID(2) }) {
                    promptTokens += p.numTokens
                    #expect(p.numTokens <= 16)
                }
                Self.confirm(scheduler, plan)
                if scheduler.record(for: CBv2RequestID(2))?.isDecodeReady == true { break }
            }
            #expect(promptTokens == 64)
            #expect(decodeSteps >= 4)
        }

        @Test func budgetReplacesStaticHoldDebtAndResetsWithoutDecodeRows() throws {
            let scheduler = Self.scheduler(
                budgetUnits: 1000, decodeSteps: 3, maxBudget: 64, chunk: 16)
            try Self.makeDecodeReady(scheduler, id: 1)
            try scheduler.enqueue(Self.request(2, prompt: 32))
            let first = scheduler.plan()
            #expect(first.assignments.contains { $0.id == CBv2RequestID(2) })
            Self.confirm(scheduler, first)
            let second = scheduler.plan()
            #expect(second.assignments.contains { $0.id == CBv2RequestID(2) })
            #expect(scheduler.decodeOnlyStepsOwed == 0)

            let solo = Self.scheduler(budgetUnits: 1000, maxBudget: 64, chunk: 16)
            try solo.enqueue(Self.request(1, prompt: 16))
            _ = solo.plan()
            #expect(solo.prefillDecodeCredit == 0)
        }

        @Test func firstTokenProjectionRefusesUnderAnyPolicySwitch() throws {
            let configurers: [(inout CBv2SchedulerConfig) -> Void] = [
                { $0.decodePriorityEnabled = true },
                { $0.prefillDecodeMaxRows = 1 },
                { $0.prefillDecodeBudget = 100 },
            ]
            for configure in configurers {
                var config = CBv2SchedulerConfig(
                    maxConcurrentRequests: 8, maxBatchedTokensPerStep: 64,
                    prefillChunkSize: 16, maxWaiting: 16)
                config.maxConcurrentPartialPrefills = 1
                configure(&config)
                let scheduler = SchedulerV2(config: config)
                let request = Self.request(1, prompt: 40)
                try scheduler.enqueue(request)
                let projection = scheduler.firstTokenWorkProjection(for: request.id)
                guard case .unbounded(reason: .unsupportedScheduler) = projection else {
                    Issue.record("projection did not refuse under policy switch")
                    continue
                }
            }
        }

        @Test func sliceCostFieldsSetAfterInitPricePromptChunks() throws {
            let scheduler = Self.scheduler(
                budgetUnits: 100, fixedCost: 20, rowCost: 10, tokenCost: 1,
                maxBudget: 64, chunk: 16)
            scheduler.prefillSliceLayers = 40
            scheduler.prefillModelLayerCount = 64
            try Self.makeDecodeReady(scheduler, id: 1)
            try scheduler.enqueue(Self.request(2, prompt: 16))
            let plan = scheduler.plan()
            #expect(plan.assignments.first { $0.id == CBv2RequestID(2) }?.numTokens == 16)
            #expect(scheduler.prefillDecodeCredit == 60)
        }

        @Test func rollbackRestoresBudgetCredit() throws {
            let scheduler = Self.scheduler(
                budgetUnits: 100, fixedCost: 20, rowCost: 10, tokenCost: 1,
                maxBudget: 64, chunk: 16)
            try Self.makeDecodeReady(scheduler, id: 1)
            try scheduler.enqueue(Self.request(2, prompt: 32))
            let plan = scheduler.plan()
            #expect(scheduler.prefillDecodeCredit == 54)
            scheduler.rollback(plan)
            #expect(scheduler.prefillDecodeCredit == 0)
            let retried = scheduler.plan()
            #expect(retried.assignments.map(\.id) == plan.assignments.map(\.id))
            #expect(scheduler.prefillDecodeCredit == 54)
        }
    }
}
