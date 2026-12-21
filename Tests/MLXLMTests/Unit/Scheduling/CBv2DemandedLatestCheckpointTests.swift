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

        /// A fleet-novel prompt (a hint below the floor) is not written, and a
        /// request that allows no end-of-prompt checkpoint (cache disabled,
        /// media) takes none, so none of them pays an extra range. The short
        /// partition's scope requirement does not apply to this boundary.
        @Test func writeDemandAndQualificationDecideWhetherARangeIsCut() {
            func tail(
                _ config: CBv2SchedulerConfig, hint: Int?, scoped: Bool = true,
                allowed: Bool = true
            ) -> Int {
                config.demandedCheckpointRange(
                    promptTokens: 30_164, hintTokens: hint, computedTokens: 28_672, proposed: 1_492,
                    armedSoloStripeTokens: 4_096, hasPrefixReuse: false,
                    requestAllowsCheckpoint: scoped && allowed,
                    requestAllowsLatestCheckpoint: allowed, continuation: nil
                ).count
            }
            #expect(tail(config(), hint: nil) == 1_280)
            #expect(tail(config(), hint: 1_024) == 1_280)
            for hint in [0, 512, 1_023] { #expect(tail(config(), hint: hint) == 1_492) }
            #expect(tail(config(), hint: nil, scoped: false) == 1_280)
            #expect(tail(config(), hint: nil, allowed: false) == 1_492)
            var off = config()
            off.enablePrefixCache = false
            #expect(tail(off, hint: nil) == 1_492)
            #expect(tail(config(latest: false), hint: nil) == 1_492)
        }

        /// A local caller's request has no cache scope; its checkpoints are
        /// captured and restored under the cache-level salt, so its first turn
        /// is cut just below the prompt end like a scoped donor's. The short
        /// partition still requires a scope, and a cache-disabled or media
        /// request still qualifies for neither.
        @Test func unscopedDonorEndsARangeJustBelowItsPromptEnd() throws {
            let scheduler = SchedulerV2(config: config())
            let unscoped = try scheduler.enqueue(donor(13, prompt: 30_164, hint: nil, salt: nil))
            #expect(unscoped.canScheduleDemandedLatestCheckpoint)
            #expect(!unscoped.canScheduleDemandedShortCheckpoint)
            let empty = try scheduler.enqueue(donor(14, prompt: 30_164, hint: nil, salt: ""))
            #expect(empty.canScheduleDemandedLatestCheckpoint)
            #expect(!empty.canScheduleDemandedShortCheckpoint)
            var disabled = donor(15, prompt: 30_164, hint: nil, salt: nil)
            disabled.prefixCacheEnabled = false
            #expect(!disabled.canScheduleDemandedLatestCheckpoint)

            let ranges = try prefillRanges(
                config(), donor(16, prompt: 30_164, hint: nil, salt: nil))
            #expect(ranges == Array(repeating: 4_096, count: 7) + [1_280, 212])
            // A short-partition hint is ignored without a scope; the
            // end-of-prompt boundary is still cut.
            let hinted = try prefillRanges(
                config(), donor(17, prompt: 3_500, hint: 2_048, salt: nil))
            #expect(ends(hinted) == [3_328, 3_500])
        }

        /// An adopter restored at 29,952 is cut above its restore like a donor.
        @Test func adopterIsCutAboveItsRestore() {
            func cut(_ computed: Int, _ proposed: Int) -> Int {
                config().demandedCheckpointRange(
                    promptTokens: 35_279, hintTokens: 30_155, computedTokens: computed,
                    proposed: proposed, armedSoloStripeTokens: 4_096, hasPrefixReuse: true,
                    requestAllowsCheckpoint: true, requestAllowsLatestCheckpoint: true,
                    continuation: nil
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
                        requestAllowsCheckpoint: true, requestAllowsLatestCheckpoint: true,
                        continuation: nil
                    ).count
                }
                #expect(count(both) == count(captureOnly))
            }
        }

        /// The first-token projection charges the same extra range, for a
        /// scoped and an unscoped donor.
        @Test(arguments: ["tenant-fixture", nil] as [String?])
        func deadlineProjectionCountsTheCutRange(salt: String?) throws {
            for latest in [false, true] {
                let scheduler = SchedulerV2(config: config(latest: latest))
                let request = donor(11, prompt: 30_164, hint: nil, salt: salt)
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

        @Test func invariantGridRejectsOffGridDonorsAndForks() throws {
            var policy = config()
            policy.nearEndCheckpointOnGrid = false
            policy.demandedCheckpointPartitionIncludesLongPrompts = true
            for grid in [2_048, 4_096] {
                for company in [false, true] {
                    for size in [1_500, 1_800, grid + 1_500, grid + 1_800, 32_123] {
                        let expected = Array(repeating: grid, count: size / grid) + [size % grid]
                        for hint: Int? in [nil, 0, 10_000] {
                            let plan = try companyInvariantPrefillRanges(
                                policy, donor(20, prompt: size, hint: hint), grid: grid,
                                company: company)
                            #expect(plan.ranges == expected)
                            #expect(plan.markedEnds.isEmpty)
                        }
                    }
                }
                var geometry = CBv2RecurrentCheckpointGeometry()
                let short = geometry.record(
                    range: 0 ..< 1_280, cap: grid, promptLength: grid + 1, packed: false,
                    chunkGrid: grid)
                let aligned = geometry.record(
                    range: 1_280 ..< grid, cap: grid, promptLength: grid + 1, packed: false,
                    chunkGrid: grid)
                #expect(!short && !aligned && !geometry.isArmed)
            }
        }

        private func fixedGridScheduler(latest: Bool = true) -> SchedulerV2 {
            var value = CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 4_096, prefillChunkSize: 512,
                soloPrefillStripeTokens: 4_096, maxConcurrentPartialPrefills: 1,
                enablePrefixCache: true)
            value.demandedLatestCheckpointMinimumTokens = latest ? 1_024 : nil
            value.nearEndCheckpointOnGrid = true
            value.finishingPromptsClaimUnderFixedGrid = false
            let scheduler = SchedulerV2(config: value)
            scheduler.fixedPrefillChunkGrid = 4_096
            scheduler.disarmsSoloStripe = true
            return scheduler
        }

        @Test func cutDoesNotAuthorizeOffGridCapture() throws {
            let key = "DARKBLOOM_QWEN4_NEAR_END_CHECKPOINT"
            #expect(!CBv2SchedulerConfig.nearEndCheckpointEnabled(environment: [:]))
            #expect(!CBv2SchedulerConfig.nearEndCheckpointEnabled(environment: [key: "0"]))
            #expect(CBv2SchedulerConfig.nearEndCheckpointEnabled(environment: [key: " YES "]))
            let scheduler = fixedGridScheduler()
            scheduler.projectsCheckpointGrid = true
            let request = donor(32, prompt: 4_096, hint: nil)
            try scheduler.enqueue(request)
            let step = scheduler.plan()
            let width = try #require(step.assignments.first?.numTokens)
            #expect(width == 3_840)
            #expect(step.demandedShortCheckpointRows.contains(request.id))
            var proof = CBv2RecurrentCheckpointGeometry()
            let acceptsCut = proof.record(
                range: 0 ..< width, cap: 4_096, promptLength: 4_096, packed: false,
                chunkGrid: 4_096)
            #expect(!acceptsCut && !proof.isArmed)
        }

        private func fixedGridRanges(
            latest: Bool = true, request: CBv2Request
        ) throws -> [Int] {
            let scheduler = fixedGridScheduler(latest: latest)
            let record = try scheduler.enqueue(request)
            var ranges: [Int] = []
            while record.numComputedTokens < request.promptTokens.count, ranges.count < 64 {
                let plan = scheduler.plan()
                if let count = plan.assignments.first(where: { $0.id == request.id })?.numTokens {
                    ranges.append(count)
                }
            }
            #expect(record.numComputedTokens == request.promptTokens.count)
            return ranges
        }

        /// Qwen4's fixed 4,096 grid takes the near-prompt-end boundary only
        /// when configured: the cell crossing it ends there, cells before it
        /// stay whole and the tail keeps the ordinary grid rule.
        @Test func fixedGridNearEndCutEndsTheCellCrossingIt() throws {
            let cases: [(prompt: Int, latest: Bool, ranges: [Int])] = [
                (4_096, true, [3_840, 256]),
                (3_700, true, [3_584, 116]),
                (8_192, true, [4_096, 3_840, 256]),
                (15_000, true, [4_096, 4_096, 4_096, 2_560, 152]),
                (15_000, false, [4_096, 4_096, 4_096, 2_712]),
                (4_096, false, [4_096]),
            ]
            for (index, item) in cases.enumerated() {
                let ranges = try fixedGridRanges(
                    latest: item.latest,
                    request: donor(UInt64(21 + index), prompt: item.prompt, hint: nil))
                #expect(ranges == item.ranges, "prompt \(item.prompt), latest \(item.latest)")
            }
        }

        @Test func fixedGridNearEndCutMarksOnlyItsRangeForCapture() throws {
            let scheduler = fixedGridScheduler()
            let request = donor(27, prompt: 15_000, hint: nil)
            let record = try scheduler.enqueue(request)
            var markedEnds: [Int] = []
            for _ in 0 ..< 16 where record.numComputedTokens < request.promptTokens.count {
                if scheduler.plan().demandedShortCheckpointRows.contains(request.id) {
                    markedEnds.append(record.numComputedTokens)
                }
            }
            #expect(record.numComputedTokens == request.promptTokens.count)
            #expect(markedEnds == [14_848])
        }

        @Test func fixedGridNearEndCutHonorsWriteDemandAndFloor() throws {
            let hinted = try fixedGridRanges(request: donor(28, prompt: 15_000, hint: 512))
            #expect(hinted == [4_096, 4_096, 4_096, 2_712])
            let below = try fixedGridRanges(request: donor(29, prompt: 1_088, hint: nil))
            #expect(below == [1_088])
            let cut = try fixedGridRanges(request: donor(30, prompt: 1_200, hint: nil))
            #expect(cut == [1_024, 176])
        }

        /// The first-token projection charges the fixed grid's extra cut step.
        @Test func fixedGridDeadlineProjectionCountsTheCutRange() throws {
            for latest in [false, true] {
                let scheduler = fixedGridScheduler(latest: latest)
                let request = donor(31, prompt: 15_000, hint: nil)
                try scheduler.enqueue(request)
                guard
                    case .bounded(let work, _) = scheduler.firstTokenWorkProjection(for: request.id)
                else {
                    Issue.record("fixed-grid text-work projection must be bounded")
                    return
                }
                #expect(work.prefillTokens == 15_000)
                #expect(work.scheduledSteps == (latest ? 5 : 4))
            }
        }
    }
}
