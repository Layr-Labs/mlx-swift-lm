// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation

/// Deterministic accounting model and receipt types for proving how CBv2's
/// active allocations, MLX's freed-buffer cache and lazy graph roots move
/// through the states reported by `Memory.snapshot()`.
///
/// Diagnostics only: no engine path calls this file, it reads no environment
/// variable and it changes no allocator, cache or graph lifetime. The CPU
/// harness in `benchmarks/allocator-graph-memory-proof` and
/// `CBv2AllocatorGraphMemoryProofTests` drive it; on an assigned GPU lane the
/// test also feeds it live `Memory.snapshot()` samples.
public struct CBv2AllocatorMemoryCategories: Codable, Equatable, Sendable {
    public var weightsBytes: UInt64
    public var kvBytes: UInt64
    public var graphRootBytes: UInt64
    public var scratchBytes: UInt64

    public init(
        weightsBytes: UInt64 = 0, kvBytes: UInt64 = 0, graphRootBytes: UInt64 = 0,
        scratchBytes: UInt64 = 0
    ) {
        self.weightsBytes = weightsBytes
        self.kvBytes = kvBytes
        self.graphRootBytes = graphRootBytes
        self.scratchBytes = scratchBytes
    }

    public var totalBytes: UInt64 {
        weightsBytes &+ kvBytes &+ graphRootBytes &+ scratchBytes
    }
}

/// One observed allocator state. `categories` is populated by the model and is
/// nil for live MLX snapshots, which do not split active memory by owner.
public struct CBv2AllocatorMemorySample: Codable, Equatable, Sendable {
    public var label: String
    public var activeBytes: UInt64
    public var cacheBytes: UInt64
    public var peakActiveBytes: UInt64
    public var peakTotalBytes: UInt64?
    public var cacheLimitBytes: UInt64
    public var categories: CBv2AllocatorMemoryCategories?

    public init(
        label: String, activeBytes: UInt64, cacheBytes: UInt64, peakActiveBytes: UInt64,
        peakTotalBytes: UInt64? = nil, cacheLimitBytes: UInt64,
        categories: CBv2AllocatorMemoryCategories? = nil
    ) {
        self.label = label
        self.activeBytes = activeBytes
        self.cacheBytes = cacheBytes
        self.peakActiveBytes = peakActiveBytes
        self.peakTotalBytes = peakTotalBytes
        self.cacheLimitBytes = cacheLimitBytes
        self.categories = categories
    }

    public var totalBytes: UInt64 { activeBytes &+ cacheBytes }
    public var graphRootBytes: UInt64 { categories?.graphRootBytes ?? 0 }
}

/// MLX accounting model: live arrays are active memory, freed buffers move to
/// the process-wide cache up to `cacheLimitBytes`, and `clearCache()` or a
/// smaller limit returns cached buffers without touching active memory.
public struct CBv2AllocatorGraphMemoryModel: Sendable {
    public enum Category: String, Codable, Sendable, CaseIterable {
        case weights
        case kv
        case graphRoot
        case scratch
    }

    public enum ModelError: Error, Equatable, CustomStringConvertible {
        case underflow(category: Category, requested: UInt64, available: UInt64)

        public var description: String {
            switch self {
            case .underflow(let category, let requested, let available):
                return
                    "release underflow in \(category.rawValue): requested \(requested), available \(available)"
            }
        }
    }

    public private(set) var weightsBytes: UInt64 = 0
    public private(set) var kvBytes: UInt64 = 0
    public private(set) var graphRootBytes: UInt64 = 0
    public private(set) var scratchBytes: UInt64 = 0
    public private(set) var cacheBytes: UInt64 = 0
    public private(set) var cacheLimitBytes: UInt64
    public private(set) var peakActiveBytes: UInt64 = 0
    public private(set) var peakTotalBytes: UInt64 = 0

    public init(cacheLimitBytes: UInt64) {
        self.cacheLimitBytes = cacheLimitBytes
    }

    public var activeBytes: UInt64 {
        weightsBytes &+ kvBytes &+ graphRootBytes &+ scratchBytes
    }

    public var categories: CBv2AllocatorMemoryCategories {
        .init(
            weightsBytes: weightsBytes, kvBytes: kvBytes, graphRootBytes: graphRootBytes,
            scratchBytes: scratchBytes)
    }

    public mutating func allocate(_ bytes: UInt64, category: Category) {
        switch category {
        case .weights: weightsBytes &+= bytes
        case .kv: kvBytes &+= bytes
        case .graphRoot: graphRootBytes &+= bytes
        case .scratch: scratchBytes &+= bytes
        }
        recordPeaks()
    }

    /// Frees `bytes` back to MLX. Freed bytes fill the reusable cache up to
    /// `cacheLimitBytes`; any excess is returned to the OS immediately.
    @discardableResult
    public mutating func release(_ bytes: UInt64, category: Category) throws -> UInt64 {
        let available: UInt64
        switch category {
        case .weights: available = weightsBytes
        case .kv: available = kvBytes
        case .graphRoot: available = graphRootBytes
        case .scratch: available = scratchBytes
        }
        guard bytes <= available else {
            throw ModelError.underflow(category: category, requested: bytes, available: available)
        }
        switch category {
        case .weights: weightsBytes &-= bytes
        case .kv: kvBytes &-= bytes
        case .graphRoot: graphRootBytes &-= bytes
        case .scratch: scratchBytes &-= bytes
        }
        let headroom = cacheLimitBytes &- cacheBytes
        let admitted = min(bytes, headroom)
        cacheBytes &+= admitted
        recordPeaks()
        return admitted
    }

    /// Returns every cached buffer to the OS. Active allocations, weights and
    /// graph roots are untouched.
    @discardableResult
    public mutating func clearCache() -> UInt64 {
        let dropped = cacheBytes
        cacheBytes = 0
        return dropped
    }

    /// Shrinking the limit returns the excess cached buffers immediately;
    /// growing it keeps the current cache.
    @discardableResult
    public mutating func setCacheLimit(_ bytes: UInt64) -> UInt64 {
        let dropped = cacheBytes > bytes ? cacheBytes &- bytes : 0
        cacheBytes &-= dropped
        cacheLimitBytes = bytes
        return dropped
    }

    public func snapshot(label: String) -> CBv2AllocatorMemorySample {
        .init(
            label: label, activeBytes: activeBytes, cacheBytes: cacheBytes,
            peakActiveBytes: peakActiveBytes, peakTotalBytes: peakTotalBytes,
            cacheLimitBytes: cacheLimitBytes, categories: categories)
    }

    private mutating func recordPeaks() {
        let active = activeBytes
        let total = active &+ cacheBytes
        if active > peakActiveBytes { peakActiveBytes = active }
        if total > peakTotalBytes { peakTotalBytes = total }
    }
}

public struct CBv2AllocatorGraphMemoryCheck: Codable, Equatable, Sendable {
    public enum Status: String, Codable, Sendable {
        case pass
        case fail
    }

    public var name: String
    public var status: Status
    public var detail: String

    public init(name: String, passed: Bool, detail: String) {
        self.name = name
        self.status = passed ? .pass : .fail
        self.detail = detail
    }

    public var passed: Bool { status == .pass }
}

public struct CBv2AllocatorGraphMemoryScenario: Codable, Equatable, Sendable {
    public var name: String
    public var provenance: String
    public var summary: String
    public var parameters: [String: UInt64]
    public var measurements: [String: UInt64]
    public var samples: [CBv2AllocatorMemorySample]
    public var checks: [CBv2AllocatorGraphMemoryCheck]

    public init(
        name: String, provenance: String, summary: String,
        parameters: [String: UInt64] = [:], measurements: [String: UInt64] = [:],
        samples: [CBv2AllocatorMemorySample], checks: [CBv2AllocatorGraphMemoryCheck]
    ) {
        self.name = name
        self.provenance = provenance
        self.summary = summary
        self.parameters = parameters
        self.measurements = measurements
        self.samples = samples
        self.checks = checks
    }

    public var passed: Bool { !checks.isEmpty && checks.allSatisfy(\.passed) }

    private enum CodingKeys: String, CodingKey {
        case name, provenance, summary, parameters, measurements, samples, checks, passed
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        name = try container.decode(String.self, forKey: .name)
        provenance = try container.decode(String.self, forKey: .provenance)
        summary = try container.decode(String.self, forKey: .summary)
        parameters = try container.decode([String: UInt64].self, forKey: .parameters)
        measurements = try container.decode([String: UInt64].self, forKey: .measurements)
        samples = try container.decode([CBv2AllocatorMemorySample].self, forKey: .samples)
        checks = try container.decode([CBv2AllocatorGraphMemoryCheck].self, forKey: .checks)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(name, forKey: .name)
        try container.encode(provenance, forKey: .provenance)
        try container.encode(summary, forKey: .summary)
        try container.encode(parameters, forKey: .parameters)
        try container.encode(measurements, forKey: .measurements)
        try container.encode(samples, forKey: .samples)
        try container.encode(checks, forKey: .checks)
        try container.encode(passed, forKey: .passed)
    }
}

public struct CBv2AllocatorGraphMemoryReceipt: Codable, Equatable, Sendable {
    public static let schema = "darkbloom.cbv2.allocator-graph-memory-proof.v1"

    public enum ReceiptError: Error, Equatable, CustomStringConvertible {
        case unsupportedSchema(String)

        public var description: String {
            switch self {
            case .unsupportedSchema(let schema):
                return "unsupported allocator graph memory proof receipt schema: \(schema)"
            }
        }
    }

    public var schema: String
    public var provenance: String
    public var scenarios: [CBv2AllocatorGraphMemoryScenario]

    public init(provenance: String, scenarios: [CBv2AllocatorGraphMemoryScenario]) {
        self.schema = Self.schema
        self.provenance = provenance
        self.scenarios = scenarios
    }

    public var passed: Bool { !scenarios.isEmpty && scenarios.allSatisfy(\.passed) }

    private enum CodingKeys: String, CodingKey {
        case schema, provenance, scenarios, passed
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        schema = try container.decode(String.self, forKey: .schema)
        provenance = try container.decode(String.self, forKey: .provenance)
        scenarios = try container.decode(
            [CBv2AllocatorGraphMemoryScenario].self, forKey: .scenarios)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(schema, forKey: .schema)
        try container.encode(provenance, forKey: .provenance)
        try container.encode(scenarios, forKey: .scenarios)
        try container.encode(passed, forKey: .passed)
    }

    public var failedChecks: [String] {
        scenarios.flatMap { scenario in
            scenario.checks.filter { !$0.passed }.map {
                "\(scenario.name)/\($0.name): \($0.detail)"
            }
        }
    }

    public func jsonData(pretty: Bool = true) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting =
            pretty ? [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes] : [.sortedKeys]
        return try encoder.encode(self)
    }

    public func jsonString(pretty: Bool = true) throws -> String {
        String(decoding: try jsonData(pretty: pretty), as: UTF8.self)
    }

    public static func decode(_ data: Data) throws -> CBv2AllocatorGraphMemoryReceipt {
        let receipt = try JSONDecoder().decode(CBv2AllocatorGraphMemoryReceipt.self, from: data)
        guard receipt.schema == Self.schema else {
            throw ReceiptError.unsupportedSchema(receipt.schema)
        }
        return receipt
    }
}

public enum CBv2AllocatorGraphMemoryVerifier {
    public static func check(
        _ name: String, _ passed: Bool, _ detail: @autoclosure () -> String
    ) -> CBv2AllocatorGraphMemoryCheck {
        .init(name: name, passed: passed, detail: detail())
    }

    public static func activeConserved(_ sample: CBv2AllocatorMemorySample)
        -> CBv2AllocatorGraphMemoryCheck
    {
        guard let categories = sample.categories else {
            return check(
                "\(sample.label).activeConserved", false,
                "sample has no owner categories to account for active bytes")
        }
        return check(
            "\(sample.label).activeConserved", categories.totalBytes == sample.activeBytes,
            "active \(sample.activeBytes) vs weights+kv+graphRoot+scratch \(categories.totalBytes)")
    }

    public static func cacheWithinLimit(_ sample: CBv2AllocatorMemorySample)
        -> CBv2AllocatorGraphMemoryCheck
    {
        check(
            "\(sample.label).cacheWithinLimit", sample.cacheBytes <= sample.cacheLimitBytes,
            "cache \(sample.cacheBytes) <= limit \(sample.cacheLimitBytes)")
    }

    public static func clearCachePreservesActive(
        before: CBv2AllocatorMemorySample, after: CBv2AllocatorMemorySample
    ) -> CBv2AllocatorGraphMemoryCheck {
        check(
            "clear.preservesActive",
            after.activeBytes == before.activeBytes
                && after.graphRootBytes == before.graphRootBytes,
            "active \(before.activeBytes) -> \(after.activeBytes), graphRoots \(before.graphRootBytes) -> \(after.graphRootBytes)"
        )
    }

    public static func clearCacheReclaims(
        before: CBv2AllocatorMemorySample, after: CBv2AllocatorMemorySample,
        minimumReclaimedBytes: UInt64
    ) -> CBv2AllocatorGraphMemoryCheck {
        let reclaimed =
            before.cacheBytes >= after.cacheBytes ? before.cacheBytes &- after.cacheBytes : 0
        return check(
            "clear.reclaimsCache",
            after.cacheBytes < before.cacheBytes && reclaimed >= minimumReclaimedBytes,
            "cache \(before.cacheBytes) -> \(after.cacheBytes), reclaimed \(reclaimed), minimum \(minimumReclaimedBytes)"
        )
    }

    public static func noGraphRootsAtIdle(_ sample: CBv2AllocatorMemorySample)
        -> CBv2AllocatorGraphMemoryCheck
    {
        guard sample.categories != nil else {
            return check(
                "\(sample.label).noGraphRootsAtIdle", false,
                "sample has no owner categories to account for graph roots")
        }
        return check(
            "\(sample.label).noGraphRootsAtIdle", sample.graphRootBytes == 0,
            "graphRoots \(sample.graphRootBytes)")
    }

    public static func activeBoundedAcrossRequests(
        first: CBv2AllocatorMemorySample, last: CBv2AllocatorMemorySample,
        toleranceBytes: UInt64
    ) -> CBv2AllocatorGraphMemoryCheck {
        let growth =
            last.activeBytes > first.activeBytes ? last.activeBytes &- first.activeBytes : 0
        return check(
            "active.boundedAcrossRequests", growth <= toleranceBytes,
            "active \(first.activeBytes) -> \(last.activeBytes), growth \(growth), tolerance \(toleranceBytes)"
        )
    }
}

public enum CBv2AllocatorGraphMemoryProof {
    public static let deterministicProvenance = "deterministic-model"
    public static let gpuLaneProvenance = "gpu-lane-measurement"

    /// All model-derived scenarios. These are arithmetic measurements of the
    /// documented allocator semantics, not hardware readings.
    public static func standardReceipt(
        provenance: String = deterministicProvenance
    ) throws -> CBv2AllocatorGraphMemoryReceipt {
        try CBv2AllocatorGraphMemoryReceipt(
            provenance: provenance,
            scenarios: [
                idleCacheTrimReclaimsOnlyFreedBuffers(provenance: provenance),
                unevaluatedLazyGraphGrowthIsDetected(provenance: provenance),
                coresidentBusyEngineHoldsBackIdleTrim(provenance: provenance),
                retainedKVReleaseRearmsTrimWindow(provenance: provenance),
                cacheLimitBoundsReusableBuffers(provenance: provenance),
            ])
    }

    private static let mib: UInt64 = 1 << 20

    private static func scenario(
        _ name: String, provenance: String, summary: String,
        parameters: [String: UInt64], measurements: [String: UInt64],
        samples: [CBv2AllocatorMemorySample], checks: [CBv2AllocatorGraphMemoryCheck]
    ) -> CBv2AllocatorGraphMemoryScenario {
        .init(
            name: name, provenance: provenance, summary: summary, parameters: parameters,
            measurements: measurements, samples: samples, checks: checks)
    }

    private static func idleCacheTrimReclaimsOnlyFreedBuffers(provenance: String) throws
        -> CBv2AllocatorGraphMemoryScenario
    {
        let weights = 512 * mib
        let kv = 64 * mib
        let scratch = 8 * mib
        let steps = UInt64(4)
        let limit = 128 * mib

        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: limit)
        model.allocate(weights, category: .weights)
        model.allocate(kv, category: .kv)
        for _ in 0 ..< steps {
            model.allocate(scratch, category: .scratch)
            try model.release(scratch, category: .scratch)
        }
        let activeRequest = model.snapshot(label: "activeRequest")
        try model.release(kv, category: .kv)
        let idleBeforeTrim = model.snapshot(label: "idleBeforeTrim")
        let dropped = model.clearCache()
        let idleAfterTrim = model.snapshot(label: "idleAfterTrim")

        var parent = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: limit)
        parent.allocate(weights, category: .weights)
        parent.allocate(kv, category: .kv)
        for _ in 0 ..< steps {
            parent.allocate(scratch, category: .scratch)
            try parent.release(scratch, category: .scratch)
        }
        try parent.release(kv, category: .kv)
        let parentIdle = parent.snapshot(label: "parentIdleWithoutTrim")

        let checks = [
            CBv2AllocatorGraphMemoryVerifier.activeConserved(activeRequest),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(idleBeforeTrim),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(idleAfterTrim),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(idleBeforeTrim),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(idleAfterTrim),
            CBv2AllocatorGraphMemoryVerifier.clearCachePreservesActive(
                before: idleBeforeTrim, after: idleAfterTrim),
            CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
                before: idleBeforeTrim, after: idleAfterTrim, minimumReclaimedBytes: 96 * mib),
            CBv2AllocatorGraphMemoryVerifier.check(
                "trim.returnsToWeightsOnly", idleAfterTrim.activeBytes == weights,
                "active \(idleAfterTrim.activeBytes) vs weights \(weights)"),
            CBv2AllocatorGraphMemoryVerifier.check(
                "parent.withoutTrimRetainsCache",
                parentIdle.cacheBytes == idleBeforeTrim.cacheBytes,
                "parent cache \(parentIdle.cacheBytes), trim-arm pre-clear cache \(idleBeforeTrim.cacheBytes)"
            ),
            CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(idleAfterTrim),
            CBv2AllocatorGraphMemoryVerifier.check(
                "peakActive.bounded", idleBeforeTrim.peakActiveBytes == weights + kv + scratch,
                "peak active \(idleBeforeTrim.peakActiveBytes) vs expected \(weights + kv + scratch)"
            ),
        ]

        return scenario(
            "idle_cache_trim_reclaims_only_freed_buffers", provenance: provenance,
            summary:
                "A finished request's freed scratch and KV land in the MLX cache; clearCache returns only that cache to the OS, leaves active weights untouched and does not raise the peak.",
            parameters: [
                "weightsBytes": weights, "promptKVBytes": kv, "stepScratchBytes": scratch,
                "decodeSteps": steps, "cacheLimitBytes": limit,
            ],
            measurements: [
                "peakActiveBytes": idleBeforeTrim.peakActiveBytes,
                "peakTotalBytes": idleBeforeTrim.peakTotalBytes ?? 0,
                "parentIdleCacheBytes": parentIdle.cacheBytes,
                "trimmedIdleCacheBytes": idleAfterTrim.cacheBytes,
                "reclaimedBytes": dropped,
                "idleActiveBytes": idleAfterTrim.activeBytes,
            ],
            samples: [activeRequest, idleBeforeTrim, idleAfterTrim, parentIdle], checks: checks)
    }

    private static func unevaluatedLazyGraphGrowthIsDetected(provenance: String) throws
        -> CBv2AllocatorGraphMemoryScenario
    {
        let weights = 256 * mib
        let kv = 32 * mib
        let stepGraph = 16 * mib
        let steps = UInt64(8)
        let base = weights + kv

        var bounded = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 0)
        bounded.allocate(weights, category: .weights)
        bounded.allocate(kv, category: .kv)
        let boundedStart = bounded.snapshot(label: "boundedStart")
        for _ in 0 ..< steps {
            bounded.allocate(stepGraph, category: .graphRoot)
            try bounded.release(stepGraph, category: .graphRoot)
        }
        let boundedIdle = bounded.snapshot(label: "boundedIdle")

        var lazy = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 0)
        lazy.allocate(weights, category: .weights)
        lazy.allocate(kv, category: .kv)
        let lazyStart = lazy.snapshot(label: "lazyStart")
        for _ in 0 ..< steps {
            lazy.allocate(stepGraph, category: .graphRoot)
        }
        let lazyIdle = lazy.snapshot(label: "lazyIdle")

        let lazyIdleCheck = CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(lazyIdle)
        let lazyGrowthCheck = CBv2AllocatorGraphMemoryVerifier.activeBoundedAcrossRequests(
            first: lazyStart, last: lazyIdle, toleranceBytes: stepGraph)
        let lazyDetected = !lazyIdleCheck.passed && !lazyGrowthCheck.passed

        let checks = [
            CBv2AllocatorGraphMemoryVerifier.activeConserved(boundedStart),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(boundedIdle),
            CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(boundedIdle),
            CBv2AllocatorGraphMemoryVerifier.check(
                "bounded.peakActiveIsOneStepGraph",
                boundedIdle.peakActiveBytes == base + stepGraph,
                "peak active \(boundedIdle.peakActiveBytes) vs expected \(base + stepGraph)"),
            CBv2AllocatorGraphMemoryVerifier.activeBoundedAcrossRequests(
                first: boundedStart, last: boundedIdle, toleranceBytes: 0),
            CBv2AllocatorGraphMemoryVerifier.check(
                "lazyGraphActiveGrowsWithSteps",
                lazyIdle.activeBytes == base + steps * stepGraph
                    && lazyIdle.graphRootBytes == steps * stepGraph,
                "active \(lazyIdle.activeBytes) vs expected \(base + steps * stepGraph), graphRoots \(lazyIdle.graphRootBytes)"
            ),
            CBv2AllocatorGraphMemoryVerifier.check(
                "negativeControl.lazyGraphRejected", lazyDetected,
                "expected idle and growth checks to fail: \(lazyIdleCheck.name)=\(lazyIdleCheck.status.rawValue), \(lazyGrowthCheck.name)=\(lazyGrowthCheck.status.rawValue)"
            ),
        ]

        return scenario(
            "unevaluated_lazy_graph_growth_is_detected", provenance: provenance,
            summary:
                "Evaluating and releasing each step's graph keeps active memory at weights + KV + one step graph with zero graph roots at idle; a negative-control trace that never evaluates accumulates one graph working set per step and the verifier rejects it.",
            parameters: [
                "weightsBytes": weights, "promptKVBytes": kv, "stepGraphBytes": stepGraph,
                "decodeSteps": steps, "cacheLimitBytes": 0,
            ],
            measurements: [
                "boundedIdleActiveBytes": boundedIdle.activeBytes,
                "boundedPeakActiveBytes": boundedIdle.peakActiveBytes,
                "lazyIdleActiveBytes": lazyIdle.activeBytes,
                "lazyIdleGraphRootBytes": lazyIdle.graphRootBytes,
                "lazyActiveGrowthBytes": lazyIdle.activeBytes &- lazyStart.activeBytes,
            ],
            samples: [boundedStart, boundedIdle, lazyStart, lazyIdle], checks: checks)
    }

    private static func coresidentBusyEngineHoldsBackIdleTrim(provenance: String) throws
        -> CBv2AllocatorGraphMemoryScenario
    {
        let weightsA = 256 * mib
        let weightsB = 256 * mib
        let weightsTotal = weightsA + weightsB
        let kvA = 32 * mib
        let scratchA = 16 * mib
        let scratchB = 8 * mib
        let limit = 128 * mib

        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: limit)
        model.allocate(weightsA, category: .weights)
        model.allocate(weightsB, category: .weights)
        model.allocate(kvA, category: .kv)
        model.allocate(scratchA, category: .scratch)
        try model.release(scratchA, category: .scratch)
        try model.release(kvA, category: .kv)
        model.allocate(scratchB, category: .scratch)
        let siblingBusy = model.snapshot(label: "siblingBusy")
        model.allocate(scratchB, category: .scratch)
        let siblingStillBusy = model.snapshot(label: "siblingStillBusy")
        try model.release(2 * scratchB, category: .scratch)
        let bothIdleBeforeTrim = model.snapshot(label: "bothIdleBeforeTrim")
        let dropped = model.clearCache()
        let bothIdleAfterTrim = model.snapshot(label: "bothIdleAfterTrim")
        let secondDropped = model.clearCache()

        let checks = [
            CBv2AllocatorGraphMemoryVerifier.activeConserved(siblingBusy),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(siblingStillBusy),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(bothIdleBeforeTrim),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(bothIdleAfterTrim),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(siblingStillBusy),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(bothIdleBeforeTrim),
            CBv2AllocatorGraphMemoryVerifier.check(
                "siblingBusy.noTrimWhileSiblingServes",
                siblingStillBusy.cacheBytes == siblingBusy.cacheBytes
                    && siblingStillBusy.cacheBytes == scratchA + kvA,
                "cache \(siblingBusy.cacheBytes) -> \(siblingStillBusy.cacheBytes) while sibling busy"
            ),
            CBv2AllocatorGraphMemoryVerifier.clearCachePreservesActive(
                before: bothIdleBeforeTrim, after: bothIdleAfterTrim),
            CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
                before: bothIdleBeforeTrim, after: bothIdleAfterTrim,
                minimumReclaimedBytes: scratchA + kvA + 2 * scratchB),
            CBv2AllocatorGraphMemoryVerifier.check(
                "trim.runsOnceAndReturnsToWeights",
                dropped == scratchA + kvA + 2 * scratchB && secondDropped == 0
                    && bothIdleAfterTrim.cacheBytes == 0
                    && bothIdleAfterTrim.activeBytes == weightsTotal,
                "dropped \(dropped), second dropped \(secondDropped), cache \(bothIdleAfterTrim.cacheBytes), active \(bothIdleAfterTrim.activeBytes) vs weights \(weightsTotal)"
            ),
            CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(bothIdleAfterTrim),
        ]

        return scenario(
            "coresident_busy_engine_holds_back_idle_trim", provenance: provenance,
            summary:
                "Two engines share one process-wide buffer cache: while the sibling is busy no clear runs and cached buffers stay reusable; once both are idle one clear returns the whole cache to the OS while both engines' weights stay active.",
            parameters: [
                "weightsA": weightsA, "weightsB": weightsB, "kvA": kvA,
                "scratchA": scratchA, "scratchB": scratchB, "cacheLimitBytes": limit,
            ],
            measurements: [
                "cacheWhileSiblingBusyBytes": siblingStillBusy.cacheBytes,
                "cacheBeforeTrimBytes": bothIdleBeforeTrim.cacheBytes,
                "reclaimedBytes": dropped,
                "secondTrimDroppedBytes": secondDropped,
                "idleActiveBytes": bothIdleAfterTrim.activeBytes,
            ],
            samples: [siblingBusy, siblingStillBusy, bothIdleBeforeTrim, bothIdleAfterTrim],
            checks: checks)
    }

    private static func retainedKVReleaseRearmsTrimWindow(provenance: String) throws
        -> CBv2AllocatorGraphMemoryScenario
    {
        let weights = 512 * mib
        let retainedKV = 48 * mib
        let limit = 128 * mib

        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: limit)
        model.allocate(weights, category: .weights)
        model.allocate(retainedKV, category: .kv)
        let initialIdle = model.snapshot(label: "initialIdle")
        let firstDropped = model.clearCache()
        let afterFirstTrim = model.snapshot(label: "afterFirstTrim")
        try model.release(retainedKV, category: .kv)
        let afterRetainedRelease = model.snapshot(label: "afterRetainedRelease")
        let secondDropped = model.clearCache()
        let afterSecondTrim = model.snapshot(label: "afterSecondTrim")

        let checks = [
            CBv2AllocatorGraphMemoryVerifier.activeConserved(initialIdle),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(afterRetainedRelease),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(afterSecondTrim),
            CBv2AllocatorGraphMemoryVerifier.check(
                "firstTrim.dropsOnlyExistingCache",
                firstDropped == 0 && initialIdle.cacheBytes == 0,
                "initial cache \(initialIdle.cacheBytes), dropped \(firstDropped)"),
            CBv2AllocatorGraphMemoryVerifier.clearCachePreservesActive(
                before: initialIdle, after: afterFirstTrim),
            CBv2AllocatorGraphMemoryVerifier.check(
                "retainedRelease.movesActiveKVIntoCache",
                afterRetainedRelease.activeBytes == weights
                    && afterRetainedRelease.cacheBytes == retainedKV
                    && afterSecondTrim.activeBytes == weights,
                "active \(afterRetainedRelease.activeBytes) vs weights \(weights), cache \(afterRetainedRelease.cacheBytes) vs released \(retainedKV)"
            ),
            CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
                before: afterRetainedRelease, after: afterSecondTrim,
                minimumReclaimedBytes: retainedKV),
            CBv2AllocatorGraphMemoryVerifier.check(
                "rearmedTrim.returnsRetainedReleaseToOS",
                secondDropped == retainedKV && afterSecondTrim.cacheBytes == 0,
                "second dropped \(secondDropped), cache after \(afterSecondTrim.cacheBytes)"),
            CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(afterSecondTrim),
        ]

        return scenario(
            "retained_kv_release_rearms_trim_window", provenance: provenance,
            summary:
                "An idle trim that finds an empty cache does nothing; when retained KV is released later its freed backing enters the cache, and a second trim after a fresh window returns exactly that release without changing active memory.",
            parameters: [
                "weightsBytes": weights, "retainedKVBytes": retainedKV,
                "cacheLimitBytes": limit, "idleTrimWindowSeconds": 5,
                "retainedReleaseSeconds": 30,
            ],
            measurements: [
                "firstTrimDroppedBytes": firstDropped,
                "retainedReleaseBytes": retainedKV,
                "resetWindowTrimDroppedBytes": secondDropped,
                "cacheAfterSecondTrimBytes": afterSecondTrim.cacheBytes,
                "idleActiveBytes": afterSecondTrim.activeBytes,
            ],
            samples: [initialIdle, afterFirstTrim, afterRetainedRelease, afterSecondTrim],
            checks: checks)
    }

    private static func cacheLimitBoundsReusableBuffers(provenance: String) throws
        -> CBv2AllocatorGraphMemoryScenario
    {
        let weights = 128 * mib
        let limit = 64 * mib
        let chunk = 32 * mib
        let cycles = UInt64(3)

        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: limit)
        model.allocate(weights, category: .weights)
        var admittedTotal: UInt64 = 0
        for _ in 0 ..< cycles {
            model.allocate(chunk, category: .scratch)
            admittedTotal &+= try model.release(chunk, category: .scratch)
        }
        let capped = model.snapshot(label: "capped")
        let shrinkDropped = model.setCacheLimit(16 * mib)
        let shrunk = model.snapshot(label: "shrunkLimit")
        let growDropped = model.setCacheLimit(128 * mib)
        let grown = model.snapshot(label: "grownLimit")
        let clearDropped = model.clearCache()
        let cleared = model.snapshot(label: "cleared")

        let checks = [
            CBv2AllocatorGraphMemoryVerifier.activeConserved(capped),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(shrunk),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(cleared),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(capped),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(shrunk),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(grown),
            CBv2AllocatorGraphMemoryVerifier.check(
                "cacheCapsAtLimitAndReturnsExcess",
                capped.cacheBytes == limit && admittedTotal == limit
                    && cycles * chunk - admittedTotal == chunk,
                "cache \(capped.cacheBytes), limit \(limit), admitted \(admittedTotal), immediate excess \(cycles * chunk - admittedTotal)"
            ),
            CBv2AllocatorGraphMemoryVerifier.check(
                "shrinkLimitDropsExcess",
                shrinkDropped == 48 * mib && shrunk.cacheBytes == 16 * mib,
                "shrink dropped \(shrinkDropped), cache \(shrunk.cacheBytes)"),
            CBv2AllocatorGraphMemoryVerifier.check(
                "growLimitKeepsCache",
                growDropped == 0 && grown.cacheBytes == shrunk.cacheBytes,
                "grow dropped \(growDropped), cache \(grown.cacheBytes)"),
            CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
                before: grown, after: cleared, minimumReclaimedBytes: 16 * mib),
            CBv2AllocatorGraphMemoryVerifier.check(
                "clearLeavesWeightsOnlyAndDropsRemaining",
                clearDropped == 16 * mib && cleared.activeBytes == weights
                    && cleared.cacheBytes == 0
                    && capped.peakActiveBytes == weights + chunk,
                "clear dropped \(clearDropped), active \(cleared.activeBytes), cache \(cleared.cacheBytes), peak active \(capped.peakActiveBytes)"
            ),
            CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(cleared),
        ]

        return scenario(
            "cache_limit_bounds_reusable_buffers", provenance: provenance,
            summary:
                "Freed buffers fill the reusable cache only up to cacheLimit; excess is returned immediately, shrinking the limit drops the excess, growing it keeps the cache, and clearCache returns the remainder without touching active weights or changing the peak.",
            parameters: [
                "weightsBytes": weights, "cacheLimitBytes": limit, "chunkBytes": chunk,
                "cycles": cycles, "shrunkLimitBytes": 16 * mib,
            ],
            measurements: [
                "admittedBytes": admittedTotal,
                "immediateReturnedBytes": cycles * chunk - admittedTotal,
                "shrinkDroppedBytes": shrinkDropped,
                "clearDroppedBytes": clearDropped,
                "peakActiveBytes": capped.peakActiveBytes,
                "finalActiveBytes": cleared.activeBytes,
            ],
            samples: [capped, shrunk, grown, cleared], checks: checks)
    }
}
