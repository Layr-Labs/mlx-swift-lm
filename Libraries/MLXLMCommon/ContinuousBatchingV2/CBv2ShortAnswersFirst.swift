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

    public static let defaultShortAnswersFirstBreath: Duration = .milliseconds(150)

    /// `DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_BREATH_MS`: `0` lets jobs wait without a
    /// break, 50...1,000 sets the milliseconds, anything else keeps 150: the text
    /// writes as fast as with one long wait, and no image job's stream stood still
    /// for longer than without short answers first. Read once per process.
    public static let envShortAnswersFirstBreath = shortAnswersFirstBreath(
        environment: ProcessInfo.processInfo.environment)

    static func shortAnswersFirstBreath(environment: [String: String]) -> Duration? {
        let raw = environment["DARKBLOOM_CBV2_SHORT_ANSWERS_FIRST_BREATH_MS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let value = raw.flatMap({ Int($0) }) else { return defaultShortAnswersFirstBreath }
        if value == 0 { return nil }
        return (50 ... 1_000).contains(value) ? .milliseconds(value) : defaultShortAnswersFirstBreath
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

    /// Whether no step may hold its row now.
    var holdsStill: Bool { waitingSince != nil && !breathes }

    /// Out of memory, the request goes back to the queue: the wait ends, and the
    /// next one is as far away as after the longest wait.
    mutating func leavesTheRunning() {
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
        let begins = running.contains { row in
            !row.isBackpressured && !row.cancelRequested && !isLongJob(row)
                && row.numComputedTokens >= row.request.promptTokens.count
                && row.generatedTokenCount < min(config.shortAnswersFirstTokens, row.request.maxTokens)
        }
        var changed: [CBv2RequestID] = []
        var begun = 0
        // Waiting jobs breathe together: one step with all of them instead of one each.
        let breathDue = config.shortAnswersFirstBreath.map { breath in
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
                guard !begins || row.cancelRequested || since.duration(to: now) >= CBv2ShortAnswersFirstState.longestWait
                else {
                    if breathDue {
                        state.breathes = true
                        state.breathedAt = now
                    }
                    continue
                }
                state.waitingSince = nil
                state.breathedAt = nil
                state.writesUntil = now + since.duration(to: now) * CBv2ShortAnswersFirstState.writesPerWait
            } else {
                guard begins, !row.cancelRequested, state.writesUntil.map({ now >= $0 }) ?? true,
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
