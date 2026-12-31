// Copyright © 2026 Eigen Labs.
//
// Short answers write first (`CBv2SchedulerConfig.shortAnswersFirstTokens`): who
// waits, for how long and how often. Pure scheduler bookkeeping on a made-up
// clock, 13 ms a step; the tokens are compared in `Qwen4MultirowEngineTests`.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    struct CBv2ShortAnswersFirstTests {
        typealias Order = CBv2ArrivalOrderTests
        static let step: Duration = .milliseconds(13)
        static let start = ContinuousClock.now

        /// A run in which the requests in `jobs` are image jobs.
        final class Bench {
            let run: CBv2ArrivalOrderTests.Run
            var jobs: Set<UInt64> = []
            var now = CBv2ShortAnswersFirstTests.start
            /// Per plan, who had a row in it.
            var rows: [Set<UInt64>] = []

            init(
                _ first: Int, limit: Int? = CBv2ArrivalOrderTests.limit, breath: Duration? = nil,
                share: Double? = nil, grid: Int = 4_096, spacing: Int = 1
            ) {
                var config = Order.scheduler(
                    .init(grid: grid, budget: 4_096, partials: 3), spacing: spacing
                ).config
                config.shortAnswersFirstTokens = first
                config.shortAnswersFirstBreath = breath
                config.shortAnswersFirstJobShare = share
                config.arrivalOrderShortPromptTokens = limit
                let scheduler = SchedulerV2(config: config)
                scheduler.fixedPrefillChunkGrid = grid
                scheduler.disarmsSoloStripe = true
                run = .init(scheduler)
                scheduler.isLongJob = { [unowned self] in jobs.contains($0.id.raw) }
            }

            func job(_ output: Int = 4_000) throws -> UInt64 {
                let id = try run.add(2_000, output: output)
                jobs.insert(id)
                return id
            }

            func row(_ id: UInt64) -> CBv2ScheduledRequest? {
                run.scheduler.record(for: CBv2RequestID(id))
            }

            @discardableResult
            func plan(after wait: Duration = CBv2ShortAnswersFirstTests.step) -> Set<UInt64> {
                now += wait
                _ = run.scheduler.updateShortAnswersFirst(now: now)
                rows.append(Set(run.plan().assignments.map(\.id.raw)))
                return rows[rows.count - 1]
            }

            /// Texts one after the other for `plans` plans. Returns, per job, in how many
            /// of the plans in which it was writing it had no row, and the largest share
            /// of its writing time it had waited at any moment.
            func texts(_ plans: Int, jobs: [UInt64], output: Int = 150) throws -> [UInt64: (
                missed: Int, worst: Double
            )] {
                var text = try run.add(300, output: output)
                var seen: [UInt64: (missed: Int, worst: Double)] = [:]
                for _ in 0 ..< plans {
                    let had = plan()
                    for id in jobs {
                        guard let row = row(id), let since = row.shortAnswersFirst.writesSince
                        else { continue }
                        let state = row.shortAnswersFirst
                        let time = since.duration(to: now)
                        let waited =
                            state.waited
                            + (state.waitingSince.map { $0.duration(to: now) } ?? .zero)
                        let old = seen[id] ?? (0, 0)
                        seen[id] = (
                            old.missed + (had.contains(id) ? 0 : 1),
                            max(old.worst, time > .zero ? waited / time : 0)
                        )
                    }
                    if row(text) == nil { text = try run.add(300, output: output) }
                }
                return seen
            }

            /// When each request got its tokens, by `timed`.
            var tokens: [UInt64: [ContinuousClock.Instant]] = [:]
            /// The plans of `timed` that read a prompt, and who had a row in them.
            var reading: [Set<UInt64>] = []

            /// One plan that takes as long as on an M5 Ultra: 11 ms, and 80 us for each
            /// token of a prompt. A row has its token at the end of it.
            func timed() {
                _ = run.scheduler.updateShortAnswersFirst(now: now)
                let writers = Set(
                    run.scheduler.running.filter { $0.generatedTokenCount >= 64 }.map(\.id.raw))
                let ids = Set(run.plan().assignments.map(\.id.raw))
                let read = run.cells.values.joined().filter { $0.step == run.step - 1 }.reduce(0) {
                    $0 + $1.tokens
                }
                now += .microseconds(11_000 + 80 * read)
                for id in ids where run.first[id] != nil { tokens[id, default: []].append(now) }
                if read > 0 { reading.append(writers.subtracting(ids)) }
            }

            func longestPause(_ id: UInt64, from: Int = 0) -> Duration {
                let times = tokens[id]!.dropFirst(from)
                return zip(times, times.dropFirst()).map { $0.duration(to: $1) }.max()!
            }

            func write(_ id: UInt64, until tokens: Int) {
                while let row = row(id), row.generatedTokenCount < tokens { plan() }
            }
        }

        @Test func aTextWritesItsFirstTokensAloneThenAllGoOn() throws {
            let bench = Bench(100)
            let jobs = [try bench.job(), try bench.job()]
            for id in jobs { bench.write(id, until: 80) }
            let text = try bench.run.add(300, output: 400)
            while bench.run.first[text] == nil {
                #expect(bench.plan().isSuperset(of: jobs), "while it is read")
            }
            let written = jobs.map { bench.row($0)!.generatedTokenCount }
            var alone = 0
            while bench.row(text)!.generatedTokenCount < 100 {
                #expect(bench.plan() == [text])
                alone += 1
            }
            #expect(alone == 99)
            #expect(
                jobs.map { bench.row($0)!.generatedTokenCount } == written,
                "they keep what they have")
            #expect(jobs.allSatisfy { bench.row($0)!.isPaused })
            for _ in 0 ..< 50 { #expect(bench.plan() == Set(jobs + [text])) }
            #expect(bench.run.scheduler.shortAnswersFirstWaits == 2 && bench.run.problems.isEmpty)
        }

        /// While they wait, the jobs take part in one common step every so often:
        /// no stream stands still for longer, and the text still writes nearly alone.
        @Test func waitingJobsBreatheTogether() throws {
            let bench = Bench(100, breath: .milliseconds(300))
            let jobs = [try bench.job(), try bench.job()]
            for id in jobs { bench.write(id, until: 80) }
            let text = try bench.run.add(300, output: 400)
            while bench.run.first[text] == nil { bench.plan() }
            let from = bench.rows.count
            while bench.row(text)!.generatedTokenCount < 100 { bench.plan() }
            let rows = bench.rows[from...]
            #expect(rows.count == 99, "the text is in every step")
            let common = rows.enumerated().filter { $1 != [text] }
            #expect(common.allSatisfy { $1 == Set(jobs + [text]) }, "never one job alone")
            // 1.29 s in steps of 13 ms: every 24th.
            #expect(common.map(\.offset) == [24, 48, 72, 96])
            #expect(
                jobs.allSatisfy {
                    bench.row($0)!.shortAnswersFirst.waitingSince != nil && bench.row($0)!.isPaused
                })
            for _ in 0 ..< 50 { #expect(bench.plan() == Set(jobs + [text])) }
            #expect(
                bench.run.scheduler.shortAnswersFirstWaits == 2, "a breath doesn't begin a new wait"
            )
        }

        /// Texts that come one after another never take more than a quarter of a
        /// job's time, nor more than 1.5 s at a stretch.
        @Test func aJobNeverGivesUpMoreThanAQuarter() throws {
            let bench = Bench(200)
            let job = try bench.job(100_000)
            bench.write(job, until: 80)
            let from = bench.rows.count
            var text = try bench.run.add(300, output: 150)
            for _ in 0 ..< 6_000 {
                bench.plan()
                if bench.row(text) == nil { text = try bench.run.add(300, output: 150) }
            }
            let rows = bench.rows[from...].map { $0.contains(job) }
            var longest = 0
            var waited = 0
            var stretch = 0
            for writes in rows {
                stretch = writes ? 0 : stretch + 1
                waited += writes ? 0 : 1
                longest = max(longest, stretch)
            }
            #expect(longest <= 117, "\(longest) steps of 13 ms")
            #expect(
                Double(waited) / Double(rows.count) < 0.27 && waited > 500,
                "\(waited) of \(rows.count)")
        }

        /// With a share the job never has waited for more of its writing time, however
        /// closely the texts come, and uses nearly all of what it may.
        @Test(arguments: [0.05, 0.08, 0.12])
        func aJobNeverWaitsForMoreThanItsShare(share: Double) throws {
            let bench = Bench(200, breath: .milliseconds(150), share: share)
            let job = try bench.job(100_000)
            let seen = try #require(try bench.texts(8_000, jobs: [job])[job])
            // One step of 13 ms may pass before the scheduler looks again.
            #expect(seen.worst < share + 0.01, "\(seen.worst)")
            #expect(
                Double(seen.missed) / 8_000 > share * 0.75 && Double(seen.missed) / 8_000 <= share,
                "\(seen.missed) of 8000")
        }

        /// A new job has earned nothing yet: a text beside it writes with it. Later
        /// there is room for a whole short answer.
        @Test func aNewJobHasNoRoomYet() throws {
            let bench = Bench(200, share: 0.08)
            let job = try bench.job()
            bench.write(job, until: 70)
            let early = try bench.run.add(300, output: 60)
            while bench.run.first[early] == nil { bench.plan() }
            #expect(bench.plan() == [job, early], "0.9 s of writing are worth 0.07 s")
            while bench.row(early) != nil { bench.plan() }
            // 13 s of writing earn 1 s.
            bench.write(job, until: 1_000)
            let late = try bench.run.add(300, output: 60)
            while bench.run.first[late] == nil { bench.plan() }
            while bench.row(late) != nil { #expect(bench.plan() == [late]) }
            #expect(bench.plan() == [job])
        }

        /// Several jobs: the one with the least room decides for all, and a job that
        /// has finished no longer does.
        @Test func theJobWithTheLeastRoomDecidesForAll() throws {
            let bench = Bench(200, share: 0.08)
            let old = try bench.job(100_000)
            bench.write(old, until: 1_000)
            // It ends before it has earned the shortest wait (97 tokens).
            let young = try bench.job(90)
            bench.write(young, until: 70)
            let text = try bench.run.add(300, output: 400)
            while bench.run.first[text] == nil { bench.plan() }
            #expect(
                bench.plan() == [old, young, text], "the old job could wait, the young one can't")
            while bench.row(young) != nil { bench.plan() }
            #expect(bench.row(text)!.generatedTokenCount < 100)
            #expect(bench.plan() == [text], "the young one has finished")
            #expect(bench.row(old)!.isPaused)
        }

        /// Three jobs that start one after another, texts all the time: each stays
        /// within its own share at every moment.
        @Test func everyJobKeepsItsOwnAccount() throws {
            let bench = Bench(200, breath: .milliseconds(150), share: 0.08)
            var jobs = [try bench.job(3_000)]
            var seen = try bench.texts(600, jobs: jobs)
            for _ in 0 ..< 2 {
                jobs.append(try bench.job(3_000))
                for (id, value) in try bench.texts(1_200, jobs: jobs) {
                    seen[id] = (
                        (seen[id]?.missed ?? 0) + value.missed,
                        max(seen[id]?.worst ?? 0, value.worst)
                    )
                }
            }
            #expect(seen.count == 3)
            for id in jobs { #expect(seen[id]!.worst < 0.09, "\(id): \(seen[id]!)") }
            #expect(seen[jobs[0]]!.missed > 0)
        }

        /// The same for a job that was writing: its time in the queue earns nothing.
        @Test func aWritingJobEarnsNothingInTheQueue() throws {
            let bench = Bench(200, share: 0.08)
            let job = try bench.job()
            bench.write(job, until: 1_000)
            #expect(bench.run.scheduler.requeueOnCapacity(CBv2RequestID(job)))
            #expect(
                bench.row(job)!.shortAnswersFirst.writesSince == nil
                    && bench.row(job)!.shortAnswersFirst.waited == .zero)
            // A minute later it is read again and writes on.
            bench.plan(after: .seconds(60))
            bench.write(job, until: 1_010)
            let text = try bench.run.add(300, output: 400)
            while bench.run.first[text] == nil { bench.plan() }
            #expect(bench.plan() == [job, text], "a few steps of writing earn no wait")
        }

        /// Out of memory and back in the queue: the account begins again.
        @Test func theAccountBeginsAgainAfterTheQueue() throws {
            let bench = Bench(200, share: 0.08)
            let job = try bench.job()
            bench.write(job, until: 1_000)
            let text = try bench.run.add(300, output: 400)
            while bench.run.first[text] == nil { bench.plan() }
            #expect(bench.plan() == [text])
            #expect(bench.run.scheduler.requeueOnCapacity(CBv2RequestID(job)))
            #expect(
                bench.row(job)!.shortAnswersFirst.writesSince == nil
                    && bench.row(job)!.shortAnswersFirst.waited == .zero)
            for _ in 0 ..< 10 { bench.plan() }
            #expect(!bench.row(job)!.isPaused, "no room from before")
        }

        /// SPEED's mix, December 23: an image job near its end, a text of 27 tokens, and
        /// 40 ms after the text's first token a prompt of 17,831 tokens. The job stood
        /// still for 0.79 s instead of 0.36, two steps that read the prompt.
        @Test func aLongPromptBesideTheTextDoesNotStopTheJob() throws {
            func pause(_ first: Int) throws -> Duration {
                let bench = Bench(
                    first, breath: CBv2SchedulerConfig.defaultShortAnswersFirstBreath, share: 0.05,
                    grid: 2_048, spacing: 2)
                let job = try bench.job(4_572)
                while (bench.row(job)?.generatedTokenCount ?? 0) < 4_300 { bench.timed() }
                let text = try bench.run.add(597, output: 27)
                while bench.run.first[text] == nil { bench.timed() }
                for _ in 0 ..< 4 { bench.timed() }
                #expect(bench.row(job)!.isPaused == (first > 0), "it waits when the prompt comes")
                let long = try bench.run.add(17_831, output: 800)
                while bench.row(job) != nil { bench.timed() }
                #expect(bench.run.first[long] != nil && bench.reading.count > 9)
                #expect(
                    bench.reading.allSatisfy { $0.isEmpty },
                    "who writes has a row in every step that reads")
                return bench.longestPause(job, from: 100)
            }
            let off = try pause(0)
            let on = try pause(200)
            #expect(on <= off + .milliseconds(100), "\(on) instead of \(off)")
        }

        /// The engine asks while the step before is still under way: rows that write have
        /// nothing left to compute then, and that is no prompt being read.
        @Test func aStepUnderWayDoesNotEndTheWait() throws {
            let bench = Bench(200)
            let job = try bench.job()
            bench.write(job, until: 80)
            let text = try bench.run.add(300, output: 400)
            while bench.run.first[text] == nil { bench.plan() }
            #expect(bench.plan() == [text])
            let scheduler = bench.run.scheduler
            #expect(scheduler.plan().assignments.map(\.id.raw) == [text])
            #expect(bench.row(text)!.remainingTokens == 0)
            #expect(scheduler.updateShortAnswersFirst(now: bench.now + Self.step).isEmpty)
            #expect(bench.row(job)!.isPaused)
        }

        /// The other one: a job of 1,907 tokens beside two long ones, a text of 903 tokens,
        /// short texts and a prompt of 27,728 tokens. It keeps to its own share, whatever
        /// the older jobs could still give, and takes no more than that longer.
        @Test func aShortJobBesideALongTextKeepsItsShare() throws {
            func run(_ first: Int) throws -> (
                time: Duration, pause: Duration, worst: Double, waits: Int
            ) {
                let bench = Bench(
                    first, breath: CBv2SchedulerConfig.defaultShortAnswersFirstBreath, share: 0.05,
                    grid: 2_048, spacing: 2)
                let old = [try bench.job(9_000), try bench.job(9_000)]
                while (bench.row(old[1])?.generatedTokenCount ?? 0) < 1_500 { bench.timed() }
                let text = try bench.run.add(201, output: 903)
                while bench.run.first[text] == nil { bench.timed() }
                let job = try bench.job(1_907)
                var texts = [
                    (100, 3_296, 35), (300, 833, 12), (600, 1_803, 89), (900, 27_728, 47),
                    (1_300, 517, 160), (1_600, 331, 119),
                ][...]
                var worst = 0.0
                while bench.run.first[job] == nil || bench.row(job) != nil {
                    if let next = texts.first, (bench.row(job)?.generatedTokenCount ?? 0) >= next.0
                    {
                        _ = try bench.run.add(next.1, output: next.2)
                        texts.removeFirst()
                    }
                    bench.timed()
                    guard let state = bench.row(job)?.shortAnswersFirst,
                        let since = state.writesSince
                    else { continue }
                    let waited =
                        state.waited
                        + (state.waitingSince.map { $0.duration(to: bench.now) } ?? .zero)
                    worst = max(
                        worst, waited / max(since.duration(to: bench.now), .milliseconds(1)))
                }
                #expect(texts.isEmpty && bench.reading.allSatisfy { $0.isEmpty })
                return (
                    bench.tokens[job]!.first!.duration(to: bench.tokens[job]!.last!),
                    bench.longestPause(job),
                    worst, bench.run.scheduler.shortAnswersFirstWaits
                )
            }
            let off = try run(0)
            let on = try run(200)
            #expect(off.waits == 0 && on.waits > 0)
            // One step may pass before the scheduler looks again.
            #expect(on.worst < 0.055, "\(on.worst)")
            #expect(on.time / off.time < 1.06, "\(on.time) instead of \(off.time)")
            #expect(
                on.pause <= off.pause + .milliseconds(100), "\(on.pause) instead of \(off.pause)")
        }

        /// A step with a piece of a long prompt takes 0.4 s: the clock counts, not
        /// the steps.
        @Test func longStepsEndTheWaitToo() throws {
            let bench = Bench(200)
            let job = try bench.job()
            bench.write(job, until: 80)
            let text = try bench.run.add(300, output: 400)
            while bench.run.first[text] == nil { bench.plan() }
            for _ in 0 ..< 4 { #expect(bench.plan(after: .milliseconds(400)) == [text]) }
            #expect(bench.plan(after: .milliseconds(400)) == [job, text])
        }

        @Test func whoDoesNotWait() throws {
            let bench = Bench(200)
            // A job with fewer than 64 tokens, and a text whatever its length.
            let young = try bench.job()
            let old = try bench.run.add(300, output: 4_000)
            bench.write(old, until: 30)
            let text = try bench.run.add(300, output: 400)
            while bench.run.first[text] == nil { bench.plan() }
            #expect(bench.plan() == [young, old, text])
            bench.write(young, until: 64)
            #expect(
                bench.plan() == [old, text], "both texts have begun, the job is old enough now")
            #expect(!bench.row(old)!.isPaused)
        }

        @Test func endsWithTheTextAndIsNoSlowReader() throws {
            let bench = Bench(200)
            let job = try bench.job()
            bench.write(job, until: 80)
            let text = try bench.run.add(300, output: 400)
            while bench.run.first[text] == nil { bench.plan() }
            #expect(bench.plan() == [text])
            #expect(bench.row(job)!.isPaused && !bench.row(job)!.isBackpressured)
            // A slow reader that comes back doesn't end the wait, and the other way round.
            bench.run.scheduler.pause(CBv2RequestID(job))
            bench.run.scheduler.resume(CBv2RequestID(job))
            #expect(bench.plan() == [text])
            bench.run.scheduler.pause(CBv2RequestID(job))
            bench.run.cancel(text)
            bench.plan()
            #expect(
                bench.row(job)!.isPaused && bench.row(job)!.shortAnswersFirst.waitingSince == nil)
            bench.run.scheduler.resume(CBv2RequestID(job))
            #expect(bench.plan() == [job])
        }

        /// Out of memory a waiting job goes back to the queue. It must not go on
        /// waiting there, where nothing ends the wait, and it writes again beside
        /// the text.
        @Test func aWaitingJobSentBackToTheQueueGoesOn() throws {
            let bench = Bench(200)
            let job = try bench.job()
            bench.write(job, until: 80)
            let text = try bench.run.add(300, output: 400)
            while bench.run.first[text] == nil { bench.plan() }
            #expect(bench.plan() == [text] && bench.row(job)!.isPaused)
            #expect(bench.run.scheduler.requeueOnCapacity(CBv2RequestID(job)))
            #expect(!bench.row(job)!.isPaused && bench.row(job)!.generatedTokenCount >= 80)
            let written = bench.row(job)!.generatedTokenCount
            for _ in 0 ..< 20 { bench.plan() }
            #expect(
                bench.row(text)!.generatedTokenCount < 200, "the text still writes its first tokens"
            )
            #expect(bench.row(job)!.generatedTokenCount > written && !bench.row(job)!.isPaused)
        }

        @Test func offItChangesNothing() throws {
            func rows(_ first: Int, limit: Int?) throws -> [Set<UInt64>] {
                let bench = Bench(first, limit: limit)
                let job = try bench.job()
                bench.write(job, until: 80)
                _ = try bench.run.add(300, output: 400)
                for _ in 0 ..< 300 { bench.plan() }
                return bench.rows
            }
            #expect(
                try rows(0, limit: Order.limit) == rows(200, limit: nil),
                "needs arrival order's grid")
            #expect(try rows(0, limit: Order.limit) != rows(200, limit: Order.limit))
            #expect(CBv2SchedulerConfig().shortAnswersFirstTokens == 0)
        }

        @Test func theSwitch() {
            func tokens(_ value: String?) -> Int {
                CBv2SchedulerConfig.shortAnswersFirstTokens(
                    environment: value.map { ["DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST": $0] } ?? [:])
            }
            for off in [nil, "", "0", "off", "false", "15", "2049", "x"] {
                #expect(tokens(off) == 0)
            }
            for on in ["1", " On ", "true", "yes", "200"] { #expect(tokens(on) == 200) }
            #expect(tokens("16") == 16 && tokens("2048") == 2_048)
            func breath(_ value: String) -> Duration? {
                CBv2SchedulerConfig.shortAnswersFirstBreath(
                    environment: ["DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_BREATH_MS": value])
            }
            #expect(breath("0") == nil && breath(" 0 ") == nil)
            for usual in ["", "49", "1001", "-1", "x"] {
                #expect(breath(usual) == .milliseconds(80))
            }
            #expect(breath("50") == .milliseconds(50) && breath(" 300 ") == .milliseconds(300))
            #expect(CBv2SchedulerConfig().shortAnswersFirstBreath == .milliseconds(80))
            func share(_ value: String?) -> Double? {
                CBv2SchedulerConfig.shortAnswersFirstJobShare(
                    environment: value.map { ["DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_JOB_SHARE": $0] }
                        ?? [:])
            }
            for off in [nil, "", "0", "26", "-5", "5%", "x"] { #expect(share(off) == nil) }
            #expect(share("1") == 0.01 && share(" 8 ") == 0.08 && share("25") == 0.25)
            #expect(CBv2SchedulerConfig().shortAnswersFirstJobShare == nil)
        }
    }
}
