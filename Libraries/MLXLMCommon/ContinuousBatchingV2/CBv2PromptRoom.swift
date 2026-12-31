// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Room for another engine's prompt. Two engines of one process share the GPU.
// While one only writes, the other reads a prompt at full pace; while both read,
// a short prompt can wait for a long one's pieces. An engine that gives room
// starts no new prompt piece while a prompt of an asking engine waits for its
// first token. Its answers go on, and where its prompts are cut doesn't change.

import Foundation

/// An engine's part in the rule (`CBv2EngineLoopConfig.promptRoom`).
public enum CBv2PromptRoomRole: Sendable, Equatable {
    case none
    /// Its prompts ask the giving engines for room until their first token.
    case asks
    /// Holds its own prompts back: at most `nanos` for each asking prompt,
    /// counted from its arrival, and at most twice that for any own prompt.
    case gives(nanos: UInt64)
}

/// What the engines of the process tell each other: the newest prompt without a
/// first token of each asking engine, and which announcing engines have requests.
final class CBv2PromptRoom: @unchecked Sendable {
    static let shared = CBv2PromptRoom()

    private let lock = NSLock()
    private var newestArrival: [ObjectIdentifier: UInt64] = [:]
    /// Engines with requests, and until when one that has none any more still
    /// counts, so that nobody changes ways between two of its requests.
    private var busy: Set<ObjectIdentifier> = []
    private var lingersUntil: [ObjectIdentifier: UInt64] = [:]
    static let defaultLingerNanos: UInt64 = 500_000_000
    private var lingerNanos = CBv2PromptRoom.defaultLingerNanos

    /// `arrival` is nil once every prompt of `engine` has its first token.
    func publish(_ arrival: UInt64?, of engine: ObjectIdentifier) {
        lock.withLock { newestArrival[engine] = arrival }
    }

    func publish(
        hasRequests: Bool, of engine: ObjectIdentifier,
        now: UInt64 = DispatchTime.now().uptimeNanoseconds
    ) {
        lock.withLock {
            if hasRequests {
                busy.insert(engine)
            } else if busy.remove(engine) != nil {
                lingersUntil[engine] = now &+ lingerNanos
            }
        }
    }

    /// Whether an announcing engine other than `engine` has a request, or had
    /// one a moment ago.
    func hasRequests(
        besides engine: ObjectIdentifier, now: UInt64 = DispatchTime.now().uptimeNanoseconds
    ) -> Bool {
        lock.withLock {
            busy.contains { $0 != engine }
                || lingersUntil.contains { $0.key != engine && now < $0.value }
        }
    }

    func remove(_ engine: ObjectIdentifier) {
        lock.withLock {
            newestArrival[engine] = nil
            busy.remove(engine)
            lingersUntil[engine] = nil
        }
    }

    func setLingerForTesting(nanos: UInt64) { lock.withLock { lingerNanos = nanos } }

    func asks(until nanos: UInt64, now: UInt64, besides engine: ObjectIdentifier) -> Bool {
        lock.withLock {
            newestArrival.contains { $0.key != engine && now < $0.value &+ nanos }
        }
    }
}

extension CBv2ScheduledRequest {
    /// Whether the prompt has used up the time it gives to others.
    func hasGivenRoom(nanos limit: UInt64, now: UInt64) -> Bool {
        roomGivenNanos &+ (roomSinceNanos.map { now &- $0 } ?? 0) >= limit
    }
}

extension SchedulerV2 {
    /// The arrival of the newest prompt that still waits for its first token.
    var newestPromptArrival: UInt64? {
        (running + waiting).lazy
            .filter { $0.generatedTokenCount == 0 && !$0.cancelRequested }
            .map(\.enqueuedNanos).max()
    }

    /// `plan()` in an engine that gives room. While `asked`, prompts sit out as
    /// rows paused by their consumer do, except those that have given `limit`;
    /// decode rows are planned as ever. Returns how many prompts began to.
    func plan(givingRoom asked: Bool, limit: UInt64, now: UInt64) -> (
        plan: CBv2StepPlan, began: Int
    ) {
        var held: [CBv2ScheduledRequest] = []
        var began = 0
        for row in running + waiting {
            let holds =
                asked && !row.isPaused && !row.cancelRequested && row.remainingTokens > 1
                && !row.hasGivenRoom(nanos: limit, now: now)
            if holds {
                held.append(row)
                if row.roomSinceNanos == nil {
                    row.roomSinceNanos = now
                    began += 1
                }
            } else if let since = row.roomSinceNanos {
                row.roomGivenNanos &+= now &- since
                row.roomSinceNanos = nil
            }
        }
        for row in held { row.isBackpressured = true }
        defer { for row in held { row.isBackpressured = false } }
        return (plan(), began)
    }
}
