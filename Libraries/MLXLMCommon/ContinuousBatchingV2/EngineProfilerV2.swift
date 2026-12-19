// EngineProfilerV2.swift
//
// Opt-in, per-engine phase profiler and low-cardinality counters for the
// ContinuousBatchingV2 engine loop. Disabled by default: the loop stores a nil
// optional and every hook is one optional check with no clock read, allocation,
// lock, or counter update. Enabled state is engine-queue confined and the
// resulting receipt is a bounded, versioned Codable schema.

import Foundation

public struct CBv2EngineProfileConfig: Sendable, Equatable {
    public static let defaultMaxSamplesPerPhase = 4096
    public static let maximumSamplesPerPhase = 65536
    public static let environmentKey = "DARKBLOOM_CBV2_ENGINE_PROFILE"

    /// Explicit configuration wins over the environment. A configuration with
    /// `enabled == false` forces the profiler off even when the environment
    /// variable is set.
    public let enabled: Bool
    /// Retained raw samples per phase for percentile summaries. Exact count,
    /// total, min and max keep accumulating after this cap; excess samples are
    /// counted in `droppedPhaseSamples`.
    public let maxSamplesPerPhase: Int

    public init(
        enabled: Bool = true,
        maxSamplesPerPhase: Int = CBv2EngineProfileConfig.defaultMaxSamplesPerPhase
    ) {
        self.enabled = enabled
        self.maxSamplesPerPhase = min(
            max(1, maxSamplesPerPhase), Self.maximumSamplesPerPhase)
    }

    private static func parse(_ raw: String?) -> CBv2EngineProfileConfig? {
        guard let raw else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard ["1", "true", "yes", "on"].contains(value) else { return nil }
        return CBv2EngineProfileConfig()
    }

    /// `nil` unless `DARKBLOOM_CBV2_ENGINE_PROFILE` is an on word
    /// (`1`, `true`, `yes`, `on`). The default is off.
    public static func fromEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> CBv2EngineProfileConfig? {
        parse(environment[environmentKey])
    }

    /// Read once per process, at the first engine that leaves
    /// `CBv2EngineLoopConfig.engineProfile` nil.
    static let processEnvironment: CBv2EngineProfileConfig? = parse(
        ProcessInfo.processInfo.environment[environmentKey])
}

public enum CBv2EngineProfilePhase: String, Codable, Sendable, CaseIterable {
    case finalize = "engine.finalize"
    case finalizeReadback = "engine.finalize.readback"
    case launchChained = "engine.launch.chained"
    case launchGeneral = "engine.launch.general"
    case launchMTP = "engine.launch.mtp"
    case plan = "engine.plan"
    case engineStep = "engine.step"
}

public enum CBv2EngineProfileEvent: String, Codable, Sendable, CaseIterable {
    case finalizeEntered = "engine.finalize.entered"
    case readbackCompleted = "engine.finalize.readback.completed"
    case launchChained = "engine.launch.chained"
    case launchFailed = "engine.launch.failed"
    case launchGeneral = "engine.launch.general"
    case launchMTP = "engine.launch.mtp"
    case planEmpty = "engine.plan.empty"
    case preemption = "engine.preemption"
    case tick = "engine.tick"
}

public struct CBv2EngineProfilePhaseSummary: Codable, Sendable, Equatable {
    public let phase: CBv2EngineProfilePhase
    /// Total observations in this scope, including observations whose raw
    /// sample was dropped after `maxSamplesPerPhase`.
    public let count: UInt64
    public let retainedSamples: Int
    public let totalNanos: UInt64
    /// Zero when `count == 0`.
    public let minNanos: UInt64
    public let maxNanos: UInt64
    public let meanNanos: Double
    /// Nearest-rank over retained samples; zero when `count == 0`.
    public let p50Nanos: UInt64
    public let p95Nanos: UInt64
    public let p99Nanos: UInt64
    /// False once any sample for this phase was dropped; percentiles then
    /// describe the retained prefix, not the whole run.
    public let samplesComplete: Bool
}

public struct CBv2EngineProfileEventCount: Codable, Sendable, Equatable {
    public let event: CBv2EngineProfileEvent
    public let count: UInt64
}

public struct CBv2EngineProfileCounters: Codable, Sendable, Equatable {
    /// Profiler-scope counters, reset by `beginEngineProfileObservation()`.
    public let plannedRows: UInt64
    public let plannedTokens: UInt64
    /// Engine-lifetime monotonic counters, not reset by a new profile scope.
    public let stepsExecuted: UInt64
    public let chainedSteps: UInt64
    public let preemptions: UInt64
    public let stepWallNanosTotal: UInt64
    public let decodeRowsTotal: UInt64
    public let layerSubmissionScopeSteps: UInt64
    public let layerSubmissionPromptStepsKept: UInt64
    public let certifiedTokenSteps: UInt64
    public let certifiedTokenRows: UInt64
    public let offsetChainEvalSteps: UInt64

    public static let zero = CBv2EngineProfileCounters(
        plannedRows: 0, plannedTokens: 0, stepsExecuted: 0, chainedSteps: 0,
        preemptions: 0, stepWallNanosTotal: 0, decodeRowsTotal: 0,
        layerSubmissionScopeSteps: 0, layerSubmissionPromptStepsKept: 0,
        certifiedTokenSteps: 0, certifiedTokenRows: 0, offsetChainEvalSteps: 0)
}

public struct CBv2EngineProfilePackedPrefillCounters: Codable, Sendable, Equatable {
    public let supported: Bool
    public let groupsExecuted: UInt64
    public let rowsExecuted: UInt64
}

public struct CBv2EngineProfileMTPCounters: Codable, Sendable, Equatable {
    public let active: Bool
    public let rounds: UInt64
    public let seedSteps: UInt64
    public let draftedTokens: UInt64
    public let acceptedTokens: UInt64
    public let emittedTokens: UInt64
    public let earlyDraftSubmissions: UInt64
    public let batchedDraftSteps: UInt64
    public let prefoldWindows: UInt64
    public let rectangularVerificationRounds: UInt64
    public let serialVerificationRounds: UInt64
}

public struct CBv2EngineProfileBounds: Codable, Sendable, Equatable {
    public let maxSamplesPerPhase: Int
    public let droppedPhaseSamples: UInt64

    public static let disabled = CBv2EngineProfileBounds(
        maxSamplesPerPhase: 0, droppedPhaseSamples: 0)
}

public struct CBv2EngineProfileProvenance: Codable, Sendable, Equatable {
    public let clock: String
    public let percentile: String
    public let disabledOverhead: String

    public static let standard = CBv2EngineProfileProvenance(
        clock: "dispatch_time.uptime_nanoseconds",
        percentile: "nearest-rank over retained samples",
        disabledOverhead:
            "one optional check per hook; no clock read, allocation, lock, or counter update"
            + " when disabled")
}

public struct CBv2EngineProfileReceipt: Codable, Sendable, Equatable {
    public static let currentSchemaVersion = 1

    public let schemaVersion: Int
    public let enabled: Bool
    /// True only when the snapshot was taken at an idle engine boundary, so no
    /// in-flight step can still mutate the sampled scope.
    public let complete: Bool
    public let scope: UInt64
    public let scopeElapsedNanos: UInt64
    public let phases: [CBv2EngineProfilePhaseSummary]
    public let events: [CBv2EngineProfileEventCount]
    public let counters: CBv2EngineProfileCounters
    public let mtp: CBv2EngineProfileMTPCounters?
    public let packedPrefill: CBv2EngineProfilePackedPrefillCounters?
    public let bounds: CBv2EngineProfileBounds
    public let provenance: CBv2EngineProfileProvenance

    public static let disabled = CBv2EngineProfileReceipt(
        schemaVersion: currentSchemaVersion, enabled: false, complete: false, scope: 0,
        scopeElapsedNanos: 0, phases: [], events: [], counters: .zero, mtp: nil,
        packedPrefill: nil, bounds: .disabled, provenance: .standard)

    public func jsonData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try encoder.encode(self)
    }

    public static func decode(from data: Data) throws -> CBv2EngineProfileReceipt {
        try JSONDecoder().decode(CBv2EngineProfileReceipt.self, from: data)
    }
}

public enum CBv2EngineProfileError: Error, Equatable, Sendable {
    case profilerDisabled
    case engineBusy
    case scopeExhausted
}

final class CBv2EngineProfiler: @unchecked Sendable {
    private struct PhaseState {
        var count: UInt64 = 0
        var totalNanos: UInt64 = 0
        var minNanos: UInt64 = .max
        var maxNanos: UInt64 = 0
        var samples: [UInt64] = []
    }

    let configuration: CBv2EngineProfileConfig
    private let sampleCapacity: Int
    private var phases: [PhaseState]
    private var eventCounts: [UInt64]
    private var totalDroppedSamples: UInt64 = 0
    private var scope: UInt64 = 1
    private var scopeStartedNanos: UInt64

    var plannedRows: UInt64 = 0
    var plannedTokens: UInt64 = 0

    init(
        configuration: CBv2EngineProfileConfig,
        scopeStartedNanos: UInt64 = DispatchTime.now().uptimeNanoseconds
    ) {
        let capacity = min(
            max(1, configuration.maxSamplesPerPhase),
            CBv2EngineProfileConfig.maximumSamplesPerPhase)
        self.configuration = configuration
        self.sampleCapacity = capacity
        self.scopeStartedNanos = scopeStartedNanos
        self.phases = CBv2EngineProfilePhase.allCases.map { _ in
            var state = PhaseState()
            state.samples.reserveCapacity(capacity)
            return state
        }
        self.eventCounts = Array(repeating: 0, count: CBv2EngineProfileEvent.allCases.count)
    }

    @inline(__always)
    static func saturatingAdd(_ a: UInt64, _ b: UInt64) -> UInt64 {
        let (sum, overflow) = a.addingReportingOverflow(b)
        return overflow ? .max : sum
    }

    @inline(__always)
    private static func phaseIndex(_ phase: CBv2EngineProfilePhase) -> Int {
        switch phase {
        case .finalize: 0
        case .finalizeReadback: 1
        case .launchChained: 2
        case .launchGeneral: 3
        case .launchMTP: 4
        case .plan: 5
        case .engineStep: 6
        }
    }

    @inline(__always)
    private static func eventIndex(_ event: CBv2EngineProfileEvent) -> Int {
        switch event {
        case .finalizeEntered: 0
        case .readbackCompleted: 1
        case .launchChained: 2
        case .launchFailed: 3
        case .launchGeneral: 4
        case .launchMTP: 5
        case .planEmpty: 6
        case .preemption: 7
        case .tick: 8
        }
    }

    @inline(__always)
    func begin(_ phase: CBv2EngineProfilePhase) -> UInt64 {
        DispatchTime.now().uptimeNanoseconds
    }

    @inline(__always)
    func record(_ phase: CBv2EngineProfilePhase, nanos: UInt64) {
        let index = Self.phaseIndex(phase)
        phases[index].count = Self.saturatingAdd(phases[index].count, 1)
        phases[index].totalNanos = Self.saturatingAdd(phases[index].totalNanos, nanos)
        if phases[index].count == 1 {
            phases[index].minNanos = nanos
            phases[index].maxNanos = nanos
        } else {
            if nanos < phases[index].minNanos { phases[index].minNanos = nanos }
            if nanos > phases[index].maxNanos { phases[index].maxNanos = nanos }
        }
        if phases[index].samples.count < sampleCapacity {
            phases[index].samples.append(nanos)
        } else {
            totalDroppedSamples = Self.saturatingAdd(totalDroppedSamples, 1)
        }
    }

    @inline(__always)
    func end(_ phase: CBv2EngineProfilePhase, startedAt start: UInt64) {
        record(phase, nanos: DispatchTime.now().uptimeNanoseconds &- start)
    }

    @inline(__always)
    func end(_ phase: CBv2EngineProfilePhase, startedAt start: UInt64, endedAt end: UInt64) {
        record(phase, nanos: end >= start ? end &- start : 0)
    }

    @inline(__always)
    func increment(_ event: CBv2EngineProfileEvent) {
        let index = Self.eventIndex(event)
        eventCounts[index] = Self.saturatingAdd(eventCounts[index], 1)
    }

    @inline(__always)
    func recordPlan(rows: Int, tokens: Int) {
        plannedRows = Self.saturatingAdd(plannedRows, UInt64(clamping: rows))
        plannedTokens = Self.saturatingAdd(plannedTokens, UInt64(clamping: tokens))
    }

    var currentScope: UInt64 { scope }

    /// Clear the current scope and start the next one. Returns false once the
    /// scope counter reaches `UInt64.max`.
    func beginScope(now: UInt64 = DispatchTime.now().uptimeNanoseconds) -> Bool {
        guard scope < UInt64.max else { return false }
        scope += 1
        scopeStartedNanos = now
        plannedRows = 0
        plannedTokens = 0
        totalDroppedSamples = 0
        for index in phases.indices {
            phases[index].count = 0
            phases[index].totalNanos = 0
            phases[index].minNanos = .max
            phases[index].maxNanos = 0
            phases[index].samples.removeAll(keepingCapacity: true)
        }
        for index in eventCounts.indices { eventCounts[index] = 0 }
        return true
    }

    func snapshot(
        complete: Bool,
        counters: CBv2EngineProfileCounters,
        mtp: CBv2EngineProfileMTPCounters?,
        packedPrefill: CBv2EngineProfilePackedPrefillCounters?,
        now: UInt64 = DispatchTime.now().uptimeNanoseconds
    ) -> CBv2EngineProfileReceipt {
        var phaseSummaries: [CBv2EngineProfilePhaseSummary] = []
        for phase in CBv2EngineProfilePhase.allCases.sorted(by: { $0.rawValue < $1.rawValue }) {
            let state = phases[Self.phaseIndex(phase)]
            guard state.count > 0 else { continue }
            let sorted = state.samples.sorted()
            phaseSummaries.append(
                CBv2EngineProfilePhaseSummary(
                    phase: phase,
                    count: state.count,
                    retainedSamples: state.samples.count,
                    totalNanos: state.totalNanos,
                    minNanos: state.minNanos,
                    maxNanos: state.maxNanos,
                    meanNanos: Double(state.totalNanos) / Double(state.count),
                    p50Nanos: Self.percentile(sorted, 0.50),
                    p95Nanos: Self.percentile(sorted, 0.95),
                    p99Nanos: Self.percentile(sorted, 0.99),
                    samplesComplete: UInt64(state.samples.count) == state.count))
        }
        var eventCounts: [CBv2EngineProfileEventCount] = []
        for event in CBv2EngineProfileEvent.allCases.sorted(by: { $0.rawValue < $1.rawValue }) {
            let count = self.eventCounts[Self.eventIndex(event)]
            guard count > 0 else { continue }
            eventCounts.append(.init(event: event, count: count))
        }
        let elapsed = now >= scopeStartedNanos ? now &- scopeStartedNanos : 0
        return CBv2EngineProfileReceipt(
            schemaVersion: CBv2EngineProfileReceipt.currentSchemaVersion,
            enabled: true,
            complete: complete,
            scope: scope,
            scopeElapsedNanos: elapsed,
            phases: phaseSummaries,
            events: eventCounts,
            counters: counters,
            mtp: mtp,
            packedPrefill: packedPrefill,
            bounds: CBv2EngineProfileBounds(
                maxSamplesPerPhase: sampleCapacity,
                droppedPhaseSamples: totalDroppedSamples),
            provenance: .standard)
    }

    private static func percentile(_ sorted: [UInt64], _ quantile: Double) -> UInt64 {
        guard !sorted.isEmpty else { return 0 }
        let rank = Int((quantile * Double(sorted.count)).rounded(.up)) - 1
        return sorted[min(max(rank, 0), sorted.count - 1)]
    }
}

extension Optional where Wrapped == CBv2EngineProfiler {
    @inline(__always)
    func beginProfile(_ phase: CBv2EngineProfilePhase) -> UInt64? {
        self?.begin(phase)
    }

    @inline(__always)
    func endProfile(_ phase: CBv2EngineProfilePhase, startedAt start: UInt64?) {
        guard let self, let start else { return }
        self.end(phase, startedAt: start)
    }

    @inline(__always)
    func endProfile(
        _ phase: CBv2EngineProfilePhase, startedAt start: UInt64?, endedAt end: UInt64
    ) {
        guard let self, let start else { return }
        self.end(phase, startedAt: start, endedAt: end)
    }

    @inline(__always)
    func noteProfileEvent(_ event: CBv2EngineProfileEvent) {
        self?.increment(event)
    }

    @inline(__always)
    func noteProfilePlan(rows: Int, tokens: Int) {
        self?.recordPlan(rows: rows, tokens: tokens)
    }
}
