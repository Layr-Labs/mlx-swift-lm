import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// Host-only scheduling and projection proof for the end-of-prompt
    /// partition (`CBv2SchedulerConfig.demandedLatestCheckpointMinimumTokens`)
    /// on dense Qwen's serving geometry: 512-token chunks, a 4,096-token solo
    /// stripe, one partial prefill at a time, and its short-checkpoint
    /// partition beside it.
    struct CBv2DemandedLatestCheckpointTests {
        private func config(latest: Bool = true) -> CBv2SchedulerConfig {
            var value = CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 2_048, prefillChunkSize: 512,
                soloPrefillStripeTokens: 4_096, maxConcurrentPartialPrefills: 1,
                enablePrefixCache: true)
            value.demandedShortCheckpointMinimumTokens = 1_024
            value.demandedLatestCheckpointMinimumTokens = latest ? 1_024 : nil
            return value
        }

        private func donor(
            _ id: UInt64, prompt: Int, hint: Int?, salt: String? = "tenant-fixture"
        ) -> CBv2Request {
            CBv2Request(
                id: .init(id), promptTokens: Array(repeating: 1, count: prompt), maxTokens: 1,
                cacheSalt: salt, prefixCheckpointTargetTokens: hint)
        }

        /// Prefill ranges of `request` until its prompt is computed. With
        /// `company`, a one-token request decodes in every step.
        private func prefillRanges(
            _ config: CBv2SchedulerConfig, _ request: CBv2Request, company: Bool = false
        ) throws -> [Int] {
            let scheduler = SchedulerV2(config: config)
            let neighbour = CBv2Request(id: .init(9_999), promptTokens: [1], maxTokens: 512)
            func confirmNeighbour() {
                scheduler.markPendingSamples(ids: [neighbour.id])
                scheduler.recordSampled(id: neighbour.id, token: 2)
            }
            if company {
                try scheduler.enqueue(neighbour)
                #expect(scheduler.plan().assignments.map(\.numTokens) == [1])
                confirmNeighbour()
            }
            let record = try scheduler.enqueue(request)
            var ranges: [Int] = []
            while record.numComputedTokens < request.promptTokens.count, ranges.count < 256 {
                let plan = scheduler.plan()
                if company { confirmNeighbour() }
                if let count = plan.assignments.first(where: { $0.id == request.id })?.numTokens {
                    ranges.append(count)
                }
            }
            #expect(record.numComputedTokens == request.promptTokens.count)
            return ranges
        }

        private func ends(_ ranges: [Int]) -> [Int] {
            ranges.reduce(into: [Int]()) { $0.append(($0.last ?? 0) + $1) }
        }

        /// The conversation qualification's first turn: the last stripe ends at
        /// 28,672, and the next turn would otherwise re-prefill 1,492 tokens.
        @Test func soloDonorEndsARangeJustBelowItsPromptEnd() throws {
            let ranges = try prefillRanges(config(), donor(1, prompt: 30_164, hint: nil))
            #expect(ranges == Array(repeating: 4_096, count: 7) + [1_280, 212])
            #expect(ends(ranges).contains(29_952))
            let ordinary = try prefillRanges(
                config(latest: false), donor(2, prompt: 30_164, hint: nil))
            #expect(ordinary == Array(repeating: 4_096, count: 7) + [1_492])
        }

        /// Only the cut range runs outside packed prefill, which would disarm
        /// its capture; the stripes and the tail keep the packing policy.
        @Test func onlyTheCutRangeIsMarkedForCapture() throws {
            let scheduler = SchedulerV2(config: config())
            let request = donor(12, prompt: 30_164, hint: nil)
            let record = try scheduler.enqueue(request)
            var markedEnds: [Int] = []
            for _ in 0 ..< 16 where record.numComputedTokens < request.promptTokens.count {
                if scheduler.plan().demandedShortCheckpointRows.contains(request.id) {
                    markedEnds.append(record.numComputedTokens)
                }
            }
            #expect(record.numComputedTokens == request.promptTokens.count)
            #expect(markedEnds == [29_952])
        }

        /// The boundary keeps `demandedLatestPromptEndMarginTokens` below the
        /// prompt end, so a re-rendered generation prompt cannot diverge before
        /// it: 13,568 is aligned but only 32 tokens from the end of a
        /// 13,600-token prompt, so 13,312 is cut instead.
        @Test func boundaryKeepsAMarginBelowThePromptEnd() throws {
            #expect(CBv2SchedulerConfig.demandedLatestPromptEndMarginTokens == 64)
            let near = try prefillRanges(config(), donor(3, prompt: 13_600, hint: nil))
            #expect(ends(near) == [4_096, 8_192, 12_288, 13_312, 13_600])
            let clear = try prefillRanges(config(), donor(4, prompt: 13_700, hint: nil))
            #expect(ends(clear) == [4_096, 8_192, 12_288, 13_568, 13_700])
        }

        /// A cut that saves less than the floor over its range's start costs an
        /// extra prefill range and checkpoint for little reuse, so the tail
        /// stays one ordinary range.
        @Test func shortGainKeepsTheOrdinaryTail() throws {
            // The boundary 49,664 saves 512 tokens over the 49,152 stripe end.
            let small = try prefillRanges(config(), donor(5, prompt: 49_852, hint: nil))
            #expect(ends(small).suffix(2) == [49_152, 49_852])
            // 1,024 tokens is enough.
            let enough = try prefillRanges(config(), donor(6, prompt: 50_300, hint: nil))
            #expect(ends(enough).suffix(3) == [49_152, 50_176, 50_300])
        }

        /// Beside a decoding request the plain chunk is 512 tokens, so no cut can
        /// save the floor and the ordinary geometry stays.
        @Test func companyChunksAreNeverCut() throws {
            let busy = try prefillRanges(
                config(), donor(7, prompt: 9_500, hint: nil), company: true)
            let ordinary = try prefillRanges(
                config(latest: false), donor(8, prompt: 9_500, hint: nil), company: true)
            #expect(busy == ordinary)
        }

        /// The short-checkpoint partition still ends a range on the hinted fork
        /// target; the end-of-prompt boundary is cut after it.
        @Test func composesWithTheShortPartition() throws {
            let ranges = try prefillRanges(config(), donor(9, prompt: 3_500, hint: 2_048))
            #expect(ends(ranges) == [2_048, 3_328, 3_500])
            let shortOnly = try prefillRanges(
                config(latest: false), donor(10, prompt: 3_500, hint: 2_048))
            #expect(ends(shortOnly) == [2_048, 3_500])
        }

        /// A fleet-novel prompt (a hint below the floor) is not written, and an
        /// unscoped or cache-disabled request takes no checkpoint, so none of
        /// them pays an extra range.
        @Test func writeDemandAndScopeDecideWhetherARangeIsCut() {
            func tail(_ config: CBv2SchedulerConfig, hint: Int?, scoped: Bool = true) -> Int {
                config.demandedCheckpointRange(
                    promptTokens: 30_164, hintTokens: hint, computedTokens: 28_672, proposed: 1_492,
                    armedSoloStripeTokens: 4_096, hasPrefixReuse: false,
                    requestAllowsCheckpoint: scoped, continuation: nil
                ).count
            }
            #expect(tail(config(), hint: nil) == 1_280)
            #expect(tail(config(), hint: 1_024) == 1_280)
            for hint in [0, 512, 1_023] { #expect(tail(config(), hint: hint) == 1_492) }
            #expect(tail(config(), hint: nil, scoped: false) == 1_492)
            var off = config()
            off.enablePrefixCache = false
            #expect(tail(off, hint: nil) == 1_492)
            #expect(tail(config(latest: false), hint: nil) == 1_492)
        }

        /// An adopter restored at 29,952 is cut above its restore like a donor.
        @Test func adopterIsCutAboveItsRestore() {
            func cut(_ computed: Int, _ proposed: Int) -> Int {
                config().demandedCheckpointRange(
                    promptTokens: 35_279, hintTokens: 30_155, computedTokens: computed,
                    proposed: proposed, armedSoloStripeTokens: 4_096, hasPrefixReuse: true,
                    requestAllowsCheckpoint: true, continuation: nil
                ).count
            }
            #expect(cut(29_952, 4_096) == 4_096)
            #expect(cut(34_048, 1_231) == 1_024)
            #expect(cut(35_072, 207) == 207)
        }

        /// The capture-boundary partition (GLM) already ends ranges below the
        /// prompt end, so it is used unchanged when both are configured.
        @Test func captureBoundaryPartitionTakesPrecedence() {
            var both = config()
            both.demandedCaptureBoundaryMinimumTokens = 1_024
            var captureOnly = config(latest: false)
            captureOnly.demandedCaptureBoundaryMinimumTokens = 1_024
            for computed in stride(from: 0, to: 30_164, by: 512) {
                let proposed = min(4_096, 30_164 - computed)
                func count(_ config: CBv2SchedulerConfig) -> Int {
                    config.demandedCheckpointRange(
                        promptTokens: 30_164, hintTokens: 20_000, computedTokens: computed,
                        proposed: proposed, armedSoloStripeTokens: 4_096, hasPrefixReuse: false,
                        requestAllowsCheckpoint: true, continuation: nil
                    ).count
                }
                #expect(count(both) == count(captureOnly))
            }
        }

        /// The first-token projection charges the same extra range.
        @Test func deadlineProjectionCountsTheCutRange() throws {
            for latest in [false, true] {
                let scheduler = SchedulerV2(config: config(latest: latest))
                let request = donor(11, prompt: 30_164, hint: nil)
                try scheduler.enqueue(request)
                guard
                    case .bounded(let work, _) = scheduler.firstTokenWorkProjection(for: request.id)
                else {
                    Issue.record("text-work projection must be bounded")
                    return
                }
                #expect(work.prefillTokens == 30_164)
                #expect(work.scheduledSteps == (latest ? 9 : 8))
            }
        }

        private func companyInvariantPrefillRanges(
            _ config: CBv2SchedulerConfig, _ request: CBv2Request, grid: Int = 4_096,
            disarmsSoloStripe: Bool = true, company: Bool = false
        ) throws -> (ranges: [Int], markedEnds: [Int]) {
            let scheduler = SchedulerV2(config: config)
            scheduler.fixedPrefillChunkGrid = grid
            scheduler.disarmsSoloStripe = disarmsSoloStripe
            let neighbour = CBv2Request(id: .init(9_998), promptTokens: [1], maxTokens: 512)
            func confirmNeighbour() {
                scheduler.markPendingSamples(ids: [neighbour.id])
                scheduler.recordSampled(id: neighbour.id, token: 2)
            }
            if company {
                try scheduler.enqueue(neighbour)
                #expect(scheduler.plan().assignments.map(\.numTokens) == [1])
                confirmNeighbour()
            }
            let record = try scheduler.enqueue(request)
            var ranges: [Int] = []
            var markedEnds: [Int] = []
            while record.numComputedTokens < request.promptTokens.count, ranges.count < 256 {
                let plan = scheduler.plan()
                if company { confirmNeighbour() }
                if let count = plan.assignments.first(where: { $0.id == request.id })?.numTokens {
                    ranges.append(count)
                    if plan.demandedShortCheckpointRows.contains(request.id) {
                        markedEnds.append(record.numComputedTokens)
                    }
                }
            }
            #expect(record.numComputedTokens == request.promptTokens.count)
            return (ranges, markedEnds)
        }

        /// Qwen4's company-invariant grid (`fixedPrefillChunkGrid = 4096`,
        /// `disarmsSoloStripe = true`) captures prompt-end checkpoints for both
        /// `< 4096` prompts and off-grid long prompts (capping tail re-prefill
        /// to `65...320` tokens) while remaining 100% company-invariant. A
        /// strict `requiresFixedPrefillChunkGrid` (`disarmsSoloStripe = false`)
        /// still bypasses demanded cuts.
        @Test func companyInvariantGridCapturesShortAndLongPromptEndCheckpoints() throws {
            var qwen4 = config()
            qwen4.maxBatchedTokensPerStep = 4_096
            // Short prompt (< 4,096): captures 1,280 with 220-token tail.
            let shortAlone = try companyInvariantPrefillRanges(
                qwen4, donor(20, prompt: 1_500, hint: nil), company: false)
            let shortCompany = try companyInvariantPrefillRanges(
                qwen4, donor(21, prompt: 1_500, hint: nil), company: true)
            #expect(shortAlone.ranges == [1_280, 220])
            #expect(shortAlone.markedEnds == [1_280])
            #expect(shortCompany.ranges == shortAlone.ranges)
            #expect(shortCompany.markedEnds == shortAlone.markedEnds)

            // Exact 4,096-token prompt: captures 3,840 instead of 0 checkpoints.
            let exactGrid = try companyInvariantPrefillRanges(
                qwen4, donor(22, prompt: 4_096, hint: nil), company: true)
            #expect(exactGrid.ranges == [3_840, 256])
            #expect(exactGrid.markedEnds == [3_840])

            // Long off-grid prompt (32,123 tok): captures 32,000, tail = 123 tok.
            let longAlone = try companyInvariantPrefillRanges(
                qwen4, donor(23, prompt: 32_123, hint: nil), company: false)
            let longCompany = try companyInvariantPrefillRanges(
                qwen4, donor(24, prompt: 32_123, hint: nil), company: true)
            let expectedLong = Array(repeating: 4_096, count: 7) + [3_328, 123]
            #expect(longAlone.ranges == expectedLong)
            #expect(longAlone.markedEnds == [32_000])
            #expect(longCompany.ranges == expectedLong)
            #expect(longCompany.markedEnds == [32_000])

            // Short tail past last 4K boundary (28,672 + 628 = 29,300): cuts at
            // 29,184 (512-token cut >= 256 >= historyCompactViews) so tail is
            // 116 tokens instead of 628.
            let shortTailAlone = try companyInvariantPrefillRanges(
                qwen4, donor(25, prompt: 29_300, hint: nil), company: false)
            let shortTailCompany = try companyInvariantPrefillRanges(
                qwen4, donor(26, prompt: 29_300, hint: nil), company: true)
            #expect(shortTailAlone.ranges == Array(repeating: 4_096, count: 7) + [512, 116])
            #expect(shortTailCompany.ranges == shortTailAlone.ranges)

            // Tight step budget (< 4,096) beside a decoding row stays identical.
            var tight = qwen4
            tight.maxBatchedTokensPerStep = 2_048
            let tightShort = try companyInvariantPrefillRanges(
                tight, donor(27, prompt: 1_500, hint: nil), company: true)
            let tightLong = try companyInvariantPrefillRanges(
                tight, donor(28, prompt: 32_123, hint: nil), company: true)
            #expect(tightShort.ranges == [1_280, 220])
            #expect(tightLong.ranges == expectedLong)

            // Strict `requiresFixedPrefillChunkGrid` (`disarmsSoloStripe = false`)
            // keeps demanded cuts bypassed.
            let strictShort = try companyInvariantPrefillRanges(
                qwen4, donor(29, prompt: 1_500, hint: nil), disarmsSoloStripe: false,
                company: false)
            let strictLong = try companyInvariantPrefillRanges(
                qwen4, donor(30, prompt: 32_123, hint: nil), disarmsSoloStripe: false,
                company: false)
            #expect(strictShort.ranges == [1_500])
            #expect(strictLong.ranges == Array(repeating: 4_096, count: 7) + [3_451])
        }

        /// Under Qwen4's company-invariant grid, coordinator
        /// `prefixCheckpointTargetTokens` fork hints cut at the aligned fork
        /// target AND compose with prompt-end checkpoints identically alone and
        /// beside decoding rows.
        @Test func companyInvariantGridHonorsCoordinatorForkHints() throws {
            var qwen4 = config()
            qwen4.maxBatchedTokensPerStep = 4_096
            // Short prompt with fork hint + prompt-end checkpoint.
            let shortForkAlone = try companyInvariantPrefillRanges(
                qwen4, donor(31, prompt: 3_500, hint: 2_048), company: false)
            let shortForkCompany = try companyInvariantPrefillRanges(
                qwen4, donor(32, prompt: 3_500, hint: 2_048), company: true)
            #expect(shortForkAlone.ranges == [2_048, 1_280, 172])
            #expect(ends(shortForkAlone.ranges) == [2_048, 3_328, 3_500])
            #expect(shortForkCompany.ranges == shortForkAlone.ranges)

            // Tighter short prompt (2,800 tok, hint 2,100): fork at 2,048,
            // prompt-end at 2,560 (512-token cut), tail 240.
            let tighterFork = try companyInvariantPrefillRanges(
                qwen4, donor(33, prompt: 2_800, hint: 2_100), company: true)
            #expect(tighterFork.ranges == [2_048, 512, 240])
            #expect(ends(tighterFork.ranges) == [2_048, 2_560, 2_800])

            // Long prompt with fork hint + long-prompt partition enabled.
            var longForkConfig = qwen4
            longForkConfig.demandedCheckpointPartitionIncludesLongPrompts = true
            let longForkAlone = try companyInvariantPrefillRanges(
                longForkConfig, donor(34, prompt: 32_123, hint: 10_000), company: false)
            let longForkCompany = try companyInvariantPrefillRanges(
                longForkConfig, donor(35, prompt: 32_123, hint: 10_000), company: true)
            let expectedLongFork = [
                4_096, 4_096, 1_792, 2_304, 4_096, 4_096, 4_096, 4_096, 3_328, 123,
            ]
            #expect(longForkAlone.ranges == expectedLongFork)
            #expect(ends(longForkAlone.ranges).contains(9_984))
            #expect(ends(longForkAlone.ranges).contains(12_288))
            #expect(ends(longForkAlone.ranges).contains(32_000))
            #expect(longForkCompany.ranges == expectedLongFork)

            // Fork inside first cell of a 4,500-token prompt stays on the 4,096
            // boundary both alone (4,096 budget) and in company (2,048 budget).
            var tightLongFork = longForkConfig
            tightLongFork.maxBatchedTokensPerStep = 2_048
            let crossCellAlone = try companyInvariantPrefillRanges(
                longForkConfig, donor(36, prompt: 4_500, hint: 1_024), company: false)
            let crossCellCompany = try companyInvariantPrefillRanges(
                tightLongFork, donor(37, prompt: 4_500, hint: 1_024), company: true)
            #expect(crossCellAlone.ranges == [1_024, 3_072, 256, 148])
            #expect(crossCellCompany.ranges == crossCellAlone.ranges)

            // Fleet-novel (hint = 0) and unscoped (salt = nil) keep uncut grid.
            let novel = try companyInvariantPrefillRanges(
                qwen4, donor(38, prompt: 1_500, hint: 0), company: true)
            let unscoped = try companyInvariantPrefillRanges(
                qwen4, donor(39, prompt: 1_500, hint: nil, salt: nil), company: true)
            #expect(novel.ranges == [1_500])
            #expect(unscoped.ranges == [1_500])

            // Finishing claim does not swallow a scoped <4K prompt that demands
            // a prompt-end cut (preserving its `[1_280, 220]` partition).
            var claimConfig = qwen4
            claimConfig.finishingPromptsClaimUnderFixedGrid = true
            let scheduler = SchedulerV2(config: claimConfig)
            scheduler.fixedPrefillChunkGrid = 4_096
            scheduler.disarmsSoloStripe = true
            let longDonor = donor(40, prompt: 10_000, hint: nil)
            let shortWaiter = donor(41, prompt: 1_500, hint: nil)
            try scheduler.enqueue(longDonor)
            try scheduler.enqueue(shortWaiter)
            _ = scheduler.plan()
            #expect(scheduler.fixedGridFinishingClaimID == nil)
        }
    }
}
