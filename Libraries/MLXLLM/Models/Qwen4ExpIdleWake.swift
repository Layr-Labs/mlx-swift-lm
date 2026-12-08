// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLXLMCommon

/// Qwen4 idle wake (`CBv2IdleWakeModel`): the engine picks a request up the
/// moment it is enqueued on an idle loop, and while truly idle re-polls every
/// 25 ms (after 100 ms) instead of every 1 ms. An idle provider spent ~3.7 % of a
/// core on the 1 ms poll (QUAL f17hb-stk); the kick keeps admission immediate.
/// Scheduling only: tokens are identical. On for A3B (`qwen4_moe*`) since
/// QUAL's gate (f17iw-iwq: wake-ups ~750 -> ~55 a second, idle CPU 3.6 % ->
/// 1.7 % of a core, admission after idle 1.30 -> 0.15 ms, TTFT unchanged,
/// tokens identical); `DARKBLOOM_QWEN4_IDLE_WAKE=0` (also `false/no/off`)
/// rolls back, an `on` word also extends it to Flash-Next. Read once.
enum Qwen4ExpIdleWake {
    static let environmentKey = "DARKBLOOM_QWEN4_IDLE_WAKE"

    /// Tests only: the switch for models built in this scope.
    @TaskLocal static var enabledOverride: Bool?

    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return false }
        if let enabledOverride { return enabledOverride }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }
}

/// The idle wake's second stage (`CBv2IdleWakeModel.cbv2IdleWakeLongBackoff`):
/// from 1 s of true idle the recheck runs every 200 ms instead of 25 ms, never
/// past the residency heartbeat's due time (QUAL f17ib-ibq: idle CPU 16.6 ->
/// 14.5 ms/s, wake-ups ~56 -> ~18 a second, tokens, heartbeat and admission
/// unchanged). On for A3B (`qwen4_moe*`), where the idle wake runs;
/// `DARKBLOOM_QWEN4_IDLE_WAKE_LONG_BACKOFF=0` (also `false/no/off`) keeps the
/// 25 ms stage, an `on` word also extends it to Flash-Next. Read once.
enum Qwen4ExpIdleWakeLongBackoff {
    static let environmentKey = "DARKBLOOM_QWEN4_IDLE_WAKE_LONG_BACKOFF"

    /// Tests only: the switch for models built in this scope.
    @TaskLocal static var enabledOverride: Bool?

    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return false }
        if let enabledOverride { return enabledOverride }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }
}

/// Burst coalescing (`CBv2IdleWakeModel.cbv2IdleWakeCoalesce`): a kick that
/// wakes an IDLE engine steps 0.4 ms after the latest enqueue (at most 1.5 ms
/// after the kick), so a concurrent burst is admitted in one prefill wave, as
/// the old 1 ms recheck did; a lone request is admitted after ~0.4-0.6 ms. On
/// for A3B (`qwen4_moe*`) where the idle wake runs; `=0` (also `false/no/off`)
/// keeps the immediate kick, an `on` word also extends it to Flash-Next.
/// Scheduling only: tokens are identical. Read once.
enum Qwen4ExpIdleWakeCoalesce {
    static let environmentKey = "DARKBLOOM_QWEN4_IDLE_WAKE_COALESCE"

    /// Tests only: the switch for models built in this scope.
    @TaskLocal static var enabledOverride: Bool?

    static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return false }
        if let enabledOverride { return enabledOverride }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }
}

extension Qwen4ExpTextModel: CBv2IdleWakeModel {
    public var cbv2WakesIdleEngine: Bool { wakesIdleEngine }
    public var cbv2IdleWakeLongBackoff: Bool { idleWakeLongBackoff }
    public var cbv2IdleWakeCoalesce: Bool { idleWakeCoalesce }
}

extension Qwen4ExpModel: CBv2IdleWakeModel {
    public var cbv2WakesIdleEngine: Bool { languageModel.cbv2WakesIdleEngine }
    public var cbv2IdleWakeLongBackoff: Bool { languageModel.cbv2IdleWakeLongBackoff }
    public var cbv2IdleWakeCoalesce: Bool { languageModel.cbv2IdleWakeCoalesce }
}
