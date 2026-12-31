// Copyright © 2026 Eigen Labs.
//
// More decode-only steps for an answer that has just begun while a long prompt
// is read (`CBv2SchedulerConfig.arrivalOrderFirstTurns`). Under arrival order a
// short prompt gets its first token at once, but then writes only in the few
// steps between the long prompt's chunks. Its first tokens cost the same steps
// whenever they are written; written early, a short answer is finished early.
// Which step decodes alone changes; where a prompt is cut does not.

import Foundation

extension CBv2SchedulerConfig {
    public static let defaultArrivalOrderFirstTurns = 8
    /// An answer counts as just begun up to this many tokens.
    static let arrivalOrderFirstTurnsAnswerTokens = 64
    /// A long prompt pays for at most one added step per this many of its
    /// tokens, so it is read later by a bounded share of its own time.
    static let arrivalOrderFirstTurnsPromptTokens = 4_096

    /// `DARKBLOOM_CBV2_ARRIVAL_ORDER_FIRST_TURNS`: on by default; `0`, `false`,
    /// `no` or `off` (trimmed, any case) turns it off, an integer 2...32 sets
    /// the steps, any other value keeps the default. Read once per process.
    public static let envArrivalOrderFirstTurns = arrivalOrderFirstTurns(
        environment: ProcessInfo.processInfo.environment)

    static func arrivalOrderFirstTurns(environment: [String: String]) -> Int {
        guard
            let raw = environment["DARKBLOOM_CBV2_ARRIVAL_ORDER_FIRST_TURNS"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return defaultArrivalOrderFirstTurns }
        if ["0", "false", "no", "off"].contains(raw) { return 0 }
        guard let value = Int(raw), (2 ... 32).contains(value) else {
            return defaultArrivalOrderFirstTurns
        }
        return value
    }
}

/// What a plan took from a long prompt's allowance; `rollback(_:)` gives it back.
struct CBv2ArrivalOrderFirstTurnsUndo {
    let id: CBv2RequestID
    let left: Int?
}

extension SchedulerV2 {
    /// The long prompt being read, while the rule applies.
    private var firstTurnsLong: (row: CBv2ScheduledRequest, limit: Int)? {
        guard config.arrivalOrderFirstTurns > 0, let limit = arrivalOrderShortLimit,
            let row = running.first(where: {
                !$0.isPaused && !$0.cancelRequested && $0.numComputedTokens > 0
                    && $0.remainingTokens > limit
            })
        else { return nil }
        return (row, limit)
    }

    /// Whether a prompt other than `long` could be read next. Its first token
    /// goes before anyone's further ones.
    private func shortPromptWaits(beside long: CBv2ScheduledRequest, limit: Int) -> Bool {
        running.contains {
            $0 !== long && !$0.isPaused && !$0.cancelRequested && !$0.isDecodeReady
                && $0.remainingTokens > 1 && $0.remainingTokens <= limit
        }
            || waiting.contains {
                !$0.isPaused && !$0.cancelRequested && $0.pendingSamples == 0
                    && $0.remainingTokens > 0 && $0.remainingTokens <= limit
            }
    }

    /// `decodeOnlyStepsOwed`, without the added steps once a short prompt waits.
    func decodeOnlyStepsStillOwed() -> Int {
        let usual = max(0, config.decodeStepsBetweenPrefillChunks)
        guard decodeOnlyStepsOwed > usual, let long = firstTurnsLong,
            shortPromptWaits(beside: long.row, limit: long.limit)
        else { return decodeOnlyStepsOwed }
        return usual
    }

    /// The decode-only steps to add to `owed` after a plan that read prompt
    /// tokens, taken from the long prompt's allowance. Called after the plan's
    /// optimistic advance, so an answer whose prompt this plan finishes counts.
    func takeArrivalOrderFirstTurns(owed: Int) -> (
        steps: Int, undo: CBv2ArrivalOrderFirstTurnsUndo
    )? {
        guard owed < config.arrivalOrderFirstTurns, let long = firstTurnsLong else { return nil }
        let begun = CBv2SchedulerConfig.arrivalOrderFirstTurnsAnswerTokens
        // Tokens the answers just begun still want; a step writes at least one.
        let wanted = running.reduce(0) { most, row in
            guard !row.isPaused, !row.cancelRequested,
                row.numComputedTokens >= row.request.promptTokens.count
            else { return most }
            return max(
                most,
                min(begun, row.request.maxTokens) - row.generatedTokenCount - row.pendingSamples)
        }
        let left =
            long.row.firstTurnsLeft
            ?? long.row.remainingTokens / CBv2SchedulerConfig.arrivalOrderFirstTurnsPromptTokens
        let steps = min(min(config.arrivalOrderFirstTurns, wanted) - owed, left)
        guard steps > 0, !shortPromptWaits(beside: long.row, limit: long.limit) else { return nil }
        let undo = CBv2ArrivalOrderFirstTurnsUndo(id: long.row.id, left: long.row.firstTurnsLeft)
        long.row.firstTurnsLeft = left - steps
        return (steps, undo)
    }
}
