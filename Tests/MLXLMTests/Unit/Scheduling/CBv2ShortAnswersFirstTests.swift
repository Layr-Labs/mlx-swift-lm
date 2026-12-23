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

            init(_ first: Int, limit: Int? = CBv2ArrivalOrderTests.limit, breath: Duration? = nil) {
                var config = Order.scheduler(.init(grid: 4_096, budget: 4_096, partials: 3), spacing: 1).config
                config.shortAnswersFirstTokens = first
                config.shortAnswersFirstBreath = breath
                config.arrivalOrderShortPromptTokens = limit
                let scheduler = SchedulerV2(config: config)
                scheduler.fixedPrefillChunkGrid = 4_096
                scheduler.disarmsSoloStripe = true
                run = .init(scheduler)
                scheduler.isLongJob = { [unowned self] in jobs.contains($0.id.raw) }
            }

            func job(_ output: Int = 4_000) throws -> UInt64 {
                let id = try run.add(2_000, output: output)
                jobs.insert(id)
                return id
            }

            func row(_ id: UInt64) -> CBv2ScheduledRequest? { run.scheduler.record(for: CBv2RequestID(id)) }

            @discardableResult
            func plan(after wait: Duration = CBv2ShortAnswersFirstTests.step) -> Set<UInt64> {
                now += wait
                _ = run.scheduler.updateShortAnswersFirst(now: now)
                rows.append(Set(run.plan().assignments.map(\.id.raw)))
                return rows[rows.count - 1]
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
            while bench.run.first[text] == nil { #expect(bench.plan().isSuperset(of: jobs), "while it is read") }
            let written = jobs.map { bench.row($0)!.generatedTokenCount }
            var alone = 0
            while bench.row(text)!.generatedTokenCount < 100 {
                #expect(bench.plan() == [text])
                alone += 1
            }
            #expect(alone == 99)
            #expect(jobs.map { bench.row($0)!.generatedTokenCount } == written, "they keep what they have")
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
            #expect(jobs.allSatisfy { bench.row($0)!.shortAnswersFirst.waitingSince != nil && bench.row($0)!.isPaused })
            for _ in 0 ..< 50 { #expect(bench.plan() == Set(jobs + [text])) }
            #expect(bench.run.scheduler.shortAnswersFirstWaits == 2, "a breath doesn't begin a new wait")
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
            var longest = 0, waited = 0, stretch = 0
            for writes in rows {
                stretch = writes ? 0 : stretch + 1
                waited += writes ? 0 : 1
                longest = max(longest, stretch)
            }
            #expect(longest <= 117, "\(longest) steps of 13 ms")
            #expect(Double(waited) / Double(rows.count) < 0.27 && waited > 500, "\(waited) of \(rows.count)")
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
            let young = try bench.job(), old = try bench.run.add(300, output: 4_000)
            bench.write(old, until: 30)
            let text = try bench.run.add(300, output: 400)
            while bench.run.first[text] == nil { bench.plan() }
            #expect(bench.plan() == [young, old, text])
            bench.write(young, until: 64)
            #expect(bench.plan() == [old, text], "both texts have begun, the job is old enough now")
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
            #expect(bench.row(job)!.isPaused && bench.row(job)!.shortAnswersFirst.waitingSince == nil)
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
            #expect(bench.row(text)!.generatedTokenCount < 200, "the text still writes its first tokens")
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
            #expect(try rows(0, limit: Order.limit) == rows(200, limit: nil), "needs arrival order's grid")
            #expect(try rows(0, limit: Order.limit) != rows(200, limit: Order.limit))
            #expect(CBv2SchedulerConfig().shortAnswersFirstTokens == 0)
        }

        @Test func theSwitch() {
            func tokens(_ value: String?) -> Int {
                CBv2SchedulerConfig.shortAnswersFirstTokens(
                    environment: value.map { ["DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST": $0] } ?? [:])
            }
            for off in [nil, "", "0", "off", "false", "15", "2049", "x"] { #expect(tokens(off) == 0) }
            for on in ["1", " On ", "true", "yes", "200"] { #expect(tokens(on) == 200) }
            #expect(tokens("16") == 16 && tokens("2048") == 2_048)
            func breath(_ value: String) -> Duration? {
                CBv2SchedulerConfig.shortAnswersFirstBreath(
                    environment: ["DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_BREATH_MS": value])
            }
            #expect(breath("0") == nil && breath(" 0 ") == nil)
            for usual in ["", "49", "1001", "-1", "x"] { #expect(breath(usual) == .milliseconds(150)) }
            #expect(breath("50") == .milliseconds(50) && breath(" 300 ") == .milliseconds(300))
            #expect(CBv2SchedulerConfig().shortAnswersFirstBreath == .milliseconds(150))
        }
    }
}
