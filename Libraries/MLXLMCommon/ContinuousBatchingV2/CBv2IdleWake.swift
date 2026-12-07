// CBv2IdleWake.swift
//
// Opt-in seam (Qwen4 today): a model whose engine wakes for a request the
// moment it is enqueued on an idle loop (superseding the pending idle recheck)
// and, while truly idle (no work, not draining) for 100 ms, re-polls every
// 25 ms instead of every 1 ms. The 1 ms poll is ~1,000 wake-ups a second (~3.7 %
// of a core on an idle provider); the kick keeps pickup immediate however long
// the recheck sleeps. Scheduling only: every step computes what it computed.

import Foundation

/// A model that asks for the idle wake. Models that do not conform (or answer
/// false) keep today's 1 ms idle recheck.
public protocol CBv2IdleWakeModel: AnyObject {
    /// True: enqueue kicks an idle loop and the idle recheck backs off. Read
    /// once per engine loop.
    var cbv2WakesIdleEngine: Bool { get }
    /// True (with `cbv2WakesIdleEngine`): from 1 s of true idle the recheck runs
    /// every 200 ms instead of 25 ms, never past the residency heartbeat's due
    /// time. Read once per engine loop.
    var cbv2IdleWakeLongBackoff: Bool { get }
    /// True (with `cbv2WakesIdleEngine`): a kick that wakes an IDLE engine
    /// steps 0.4 ms after the latest enqueue, at most 1.5 ms after the kick,
    /// so a concurrent burst is admitted in one step. Read once per engine loop.
    var cbv2IdleWakeCoalesce: Bool { get }
}

extension CBv2IdleWakeModel {
    /// Default: the 25 ms stage only.
    public var cbv2IdleWakeLongBackoff: Bool { false }
    /// Default: the kick steps at once.
    public var cbv2IdleWakeCoalesce: Bool { false }
}

// The adapter's forward is in SteppableAdapterV2.swift (its model is private to that file).
