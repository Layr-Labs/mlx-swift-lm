// Copyright © 2026 Eigen Labs.
//
// Short answers write first (`CBv2SchedulerConfig.shortAnswersFirstTokens`): while
// a text answer writes its first tokens, long image jobs beside it wait. The wait
// is the pause a slow reader already causes (`CBv2ScheduledRequest.isPaused`): the
// request keeps its slot, its memory and its state, and no step holds its row. Who
// shares a step changes; what a row computes does not.

import Foundation

extension CBv2SchedulerConfig {
    public static let defaultShortAnswersFirstTokens = 200

    /// `DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST`: off unless `1`, `true`, `yes` or `on`
    /// (trimmed, any case; 200 tokens) or an integer 16...2,048, which sets the
    /// tokens. Read once per process.
    public static let envShortAnswersFirstTokens = shortAnswersFirstTokens(
        environment: ProcessInfo.processInfo.environment)

    static func shortAnswersFirstTokens(environment: [String: String]) -> Int {
        guard
            let raw = environment["DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return 0 }
        if ["1", "true", "yes", "on"].contains(raw) { return defaultShortAnswersFirstTokens }
        guard let value = Int(raw), (16 ... 2_048).contains(value) else { return 0 }
        return value
    }

    public static let defaultShortAnswersFirstBreath: Duration = .milliseconds(80)

    /// `DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_BREATH_MS`: `0` lets jobs wait without a
    /// break, 50...1,000 sets the milliseconds, anything else keeps 80: with the step
    /// under way and the common one, a stream then stands still for about 0.1 s. Read
    /// once per process.
    public static let envShortAnswersFirstBreath = shortAnswersFirstBreath(
        environment: ProcessInfo.processInfo.environment)

    static func shortAnswersFirstBreath(environment: [String: String]) -> Duration? {
        let raw = environment["DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_BREATH_MS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let value = raw.flatMap({ Int($0) }) else { return defaultShortAnswersFirstBreath }
        if value == 0 { return nil }
        return (50 ... 1_000).contains(value)
            ? .milliseconds(value) : defaultShortAnswersFirstBreath
    }
}

extension CBv2SchedulerConfig {
    /// `DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_JOB_SHARE`: 1...25 percent, otherwise no
    /// limit of its own. Read once per process.
    public static let envShortAnswersFirstJobShare = shortAnswersFirstJobShare(
        environment: ProcessInfo.processInfo.environment)

    static func shortAnswersFirstJobShare(environment: [String: String]) -> Double? {
        environment["DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_JOB_SHARE"]
            .flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
            .flatMap { (1 ... 25).contains($0) ? Double($0) / 100 : nil }
    }
}

/// Where a request stands with waiting for short answers.
struct CBv2ShortAnswersFirstState {
    /// A job starts to wait only after it has written so much.
    static let firstTokensOfAJob = 64
    /// The longest wait at a stretch.
    static let longestWait: Duration = .milliseconds(1_500)
    /// After a wait the job writes at least so many times as long as it waited, so
    /// that it never gives up more than a quarter of its time.
    static let writesPerWait = 3

    /// When the present wait began; nil while it writes.
    var waitingSince: ContinuousClock.Instant?
    /// Not again before this.
    var writesUntil: ContinuousClock.Instant?
    /// Takes part in this one step although it waits.
    var breathes = false
    /// When it last did, in the present wait.
    var breathedAt: ContinuousClock.Instant?

    /// A wait begins only if it can last so long: a shorter one costs the job two
    /// changes of company and gives the text nothing.
    static let shortestWait: Duration = .milliseconds(100)

    /// When its writing time began to count, and how much of it the job has waited,
    /// the present wait left out.
    var writesSince: ContinuousClock.Instant?
    var waited: Duration = .zero

    /// How much longer the job may wait so that it never has waited for more than
    /// `share` of its writing time.
    func room(now: ContinuousClock.Instant, share: Double) -> Duration {
        guard let writesSince else { return .zero }
        let present = waitingSince.map { $0.duration(to: now) } ?? .zero
        return writesSince.duration(to: now) * share - waited - present
    }

    /// Whether no step may hold its row now.
    var holdsStill: Bool { waitingSince != nil && !breathes }

    /// Out of memory, the request goes back to the queue: the wait ends, and the
    /// next one is as far away as after the longest wait.
    mutating func leavesTheRunning() {
        // Time in the queue is no writing time, whether it waited or wrote: its
        // account begins again with its next token.
        writesSince = nil
        waited = .zero
        guard let since = waitingSince else { return }
        waitingSince = nil
        breathes = false
        breathedAt = nil
        writesUntil = since + Self.longestWait * (1 + Self.writesPerWait)
    }
}

extension SchedulerV2 {
    /// Decides who waits, once at the top of a step and before anything is planned.
    /// Returns the requests whose waiting changed. Needs arrival order's grid
    /// (`arrivalOrderShortLimit`), under which a row's arithmetic does not depend on
    /// the rows beside it.
    func updateShortAnswersFirst(now: ContinuousClock.Instant) -> [CBv2RequestID] {
        guard config.shortAnswersFirstTokens > 0, arrivalOrderShortLimit != nil else { return [] }
        // A step that reads a prompt takes many times as long as one that only writes.
        // Without a row in it a job would stand still for two of them in a row, and the
        // text beside it would gain nothing: nobody waits while a prompt is read. (A row
        // whose token is still under way isn't ready to decode either, but it reads none.)
        let reads =
            running.contains {
                $0.numComputedTokens < $0.request.promptTokens.count && !$0.isBackpressured
                    && !$0.cancelRequested
            }
            || (running.count < config.maxConcurrentRequests
                && waiting.contains { !$0.isBackpressured && !$0.cancelRequested })
        let begins =
            !reads
            && running.contains { row in
                !row.isBackpressured && !row.cancelRequested && !isLongJob(row)
                    && row.numComputedTokens >= row.request.promptTokens.count
                    && row.generatedTokenCount
                        < min(config.shortAnswersFirstTokens, row.request.maxTokens)
            }
        var changed: [CBv2RequestID] = []
        var begun = 0
        // One job without room, and all write together: the text would share its steps
        // anyway, and the others would use up theirs for little.
        var haveRoom = true
        if let share = config.shortAnswersFirstJobShare {
            for row in running where isLongJob(row) && row.generatedTokenCount > 0 {
                if row.shortAnswersFirst.writesSince == nil {
                    row.shortAnswersFirst.writesSince = now
                }
                guard !row.isBackpressured, !row.cancelRequested,
                    row.generatedTokenCount >= CBv2ShortAnswersFirstState.firstTokensOfAJob
                else { continue }
                let isWaiting = row.shortAnswersFirst.waitingSince != nil
                let room = row.shortAnswersFirst.room(now: now, share: share)
                if isWaiting ? room <= .zero : room < CBv2ShortAnswersFirstState.shortestWait {
                    haveRoom = false
                }
            }
        }
        // Waiting jobs breathe together: one step with all of them instead of one each.
        let breathDue =
            config.shortAnswersFirstBreath.map { breath in
                running.contains { row in
                    let state = row.shortAnswersFirst
                    guard let since = state.waitingSince else { return false }
                    return (state.breathedAt ?? since).duration(to: now) >= breath
                }
            } ?? false
        for row in running where isLongJob(row) {
            var state = row.shortAnswersFirst
            defer { row.shortAnswersFirst = state }
            state.breathes = false
            if let since = state.waitingSince {
                guard
                    !begins || !haveRoom || row.cancelRequested
                        || since.duration(to: now) >= CBv2ShortAnswersFirstState.longestWait
                else {
                    if breathDue {
                        state.breathes = true
                        state.breathedAt = now
                    }
                    continue
                }
                state.waitingSince = nil
                state.breathedAt = nil
                state.waited += since.duration(to: now)
                // A wait cut short by a prompt may go on after it: the job's own account
                // limits it. Without an account the job first writes its three times.
                if !reads || config.shortAnswersFirstJobShare == nil {
                    state.writesUntil =
                        now + since.duration(to: now) * CBv2ShortAnswersFirstState.writesPerWait
                }
            } else {
                guard begins, haveRoom, !row.cancelRequested,
                    state.writesUntil.map({ now >= $0 }) ?? true,
                    row.generatedTokenCount >= CBv2ShortAnswersFirstState.firstTokensOfAJob
                else { continue }
                state.waitingSince = now
                begun += 1
            }
            changed.append(row.id)
        }
        if begun > 0 {
            shortAnswersFirstWaits += begun
            CBv2WayCounts.took(.shortAnswerWaits, begun)
        }
        return changed
    }
}
