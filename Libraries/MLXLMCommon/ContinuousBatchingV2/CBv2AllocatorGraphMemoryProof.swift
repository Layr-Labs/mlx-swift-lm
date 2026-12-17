// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation

/// Deterministic accounting model and receipt types for proving how CBv2's
/// active allocations, MLX's freed-buffer cache and lazy graph roots move
/// through the states reported by `Memory.snapshot()`.
///
/// Diagnostics only: no engine path calls this file, it reads no environment
/// variable and it changes no allocator, cache or graph lifetime. The scenarios
/// are synthetic allocator arithmetic; they do not model the SW-37 idle-trim
/// timing ledger (PR #639 owns that ledger and its engine tests). The CPU
/// harness in `benchmarks/allocator-graph-memory-proof` and
/// `CBv2AllocatorGraphMemoryProofTests` drive it; on an assigned GPU lane the
/// test also feeds it live `Memory.snapshot()` samples.
public enum CBv2AllocatorGraphMemoryLimits {
    public static let maximumPlausibleBytes: UInt64 = 1 << 46

    static func checkedAdd(_ lhs: UInt64, _ rhs: UInt64, _ context: String) throws -> UInt64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else {
            throw CBv2AllocatorGraphMemoryError.overflow(context)
        }
        return sum
    }
}

public enum CBv2AllocatorGraphMemoryError: Error, Equatable, CustomStringConvertible {
    case underflow(
        category: CBv2AllocatorGraphMemoryModel.Category, requested: UInt64, available: UInt64)
    case overflow(String)
    case implausibleBytes(String)

    public var description: String {
        switch self {
        case .underflow(let category, let requested, let available):
            return
                "release underflow in \(category.rawValue): requested \(requested), available \(available)"
        case .overflow(let context):
            return "byte accounting overflow in \(context)"
        case .implausibleBytes(let context):
            return "implausible byte count in \(context)"
        }
    }
}

public enum CBv2AllocatorGraphMemoryReceiptError: Error, Equatable, CustomStringConvertible {
    case unsupportedSchema(String)
    case inconsistentPassed(String)
    case validationFailed(String)

    public var description: String {
        switch self {
        case .unsupportedSchema(let schema):
            return "unsupported allocator graph memory proof receipt schema: \(schema)"
        case .inconsistentPassed(let context):
            return "encoded passed flag disagrees with checks in \(context)"
        case .validationFailed(let reason):
            return "receipt validation failed: \(reason)"
        }
    }
}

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

    public func checkedTotalBytes() throws -> UInt64 {
        var total: UInt64 = 0
        for (name, bytes) in [
            ("weightsBytes", weightsBytes), ("kvBytes", kvBytes),
            ("graphRootBytes", graphRootBytes), ("scratchBytes", scratchBytes),
        ] {
            guard bytes <= CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes else {
                throw CBv2AllocatorGraphMemoryError.implausibleBytes("categories.\(name)")
            }
            total = try CBv2AllocatorGraphMemoryLimits.checkedAdd(
                total, bytes, "categories.\(name)")
        }
        return total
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

    public var graphRootBytes: UInt64 { categories?.graphRootBytes ?? 0 }
}

/// Synthetic allocator model: live arrays are active memory, freed buffers move
/// to the process-wide cache up to `cacheLimitBytes`, and `clearCache()` or a
/// smaller limit returns cached buffers without touching active memory. The
/// optional work owners are a synthetic all-idle gate for the shared-cache
/// scenario, not the SW-37 timing ledger.
public struct CBv2AllocatorGraphMemoryModel: Sendable {
    public enum Category: String, Codable, Sendable, CaseIterable {
        case weights
        case kv
        case graphRoot
        case scratch
    }

    public private(set) var weightsBytes: UInt64 = 0
    public private(set) var kvBytes: UInt64 = 0
    public private(set) var graphRootBytes: UInt64 = 0
    public private(set) var scratchBytes: UInt64 = 0
    public private(set) var activeBytes: UInt64 = 0
    public private(set) var cacheBytes: UInt64 = 0
    public private(set) var cacheLimitBytes: UInt64
    public private(set) var peakActiveBytes: UInt64 = 0
    public private(set) var peakTotalBytes: UInt64 = 0
    private var activeWorkOwners: Set<String> = []

    public init(cacheLimitBytes: UInt64) {
        self.cacheLimitBytes = cacheLimitBytes
    }

    public var categories: CBv2AllocatorMemoryCategories {
        .init(
            weightsBytes: weightsBytes, kvBytes: kvBytes, graphRootBytes: graphRootBytes,
            scratchBytes: scratchBytes)
    }

    public var hasActiveWork: Bool { !activeWorkOwners.isEmpty }

    public mutating func beginWork(owner: String) {
        activeWorkOwners.insert(owner)
    }

    public mutating func endWork(owner: String) {
        activeWorkOwners.remove(owner)
    }

    public mutating func allocate(_ bytes: UInt64, category: Category) throws {
        try validate(cacheLimitBytes, context: "cacheLimitBytes")
        try validate(bytes, context: "allocate.\(category.rawValue)")
        let nextActive = try CBv2AllocatorGraphMemoryLimits.checkedAdd(
            activeBytes, bytes, "active.\(category.rawValue)")
        guard nextActive <= CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes else {
            throw CBv2AllocatorGraphMemoryError.implausibleBytes("active.\(category.rawValue)")
        }
        switch category {
        case .weights:
            weightsBytes = try CBv2AllocatorGraphMemoryLimits.checkedAdd(
                weightsBytes, bytes, "weightsBytes")
        case .kv:
            kvBytes = try CBv2AllocatorGraphMemoryLimits.checkedAdd(kvBytes, bytes, "kvBytes")
        case .graphRoot:
            graphRootBytes = try CBv2AllocatorGraphMemoryLimits.checkedAdd(
                graphRootBytes, bytes, "graphRootBytes")
        case .scratch:
            scratchBytes = try CBv2AllocatorGraphMemoryLimits.checkedAdd(
                scratchBytes, bytes, "scratchBytes")
        }
        activeBytes = nextActive
        try recordPeaks()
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
            throw CBv2AllocatorGraphMemoryError.underflow(
                category: category, requested: bytes, available: available)
        }
        switch category {
        case .weights: weightsBytes = available - bytes
        case .kv: kvBytes = available - bytes
        case .graphRoot: graphRootBytes = available - bytes
        case .scratch: scratchBytes = available - bytes
        }
        activeBytes = activeBytes - bytes
        let headroom = cacheLimitBytes >= cacheBytes ? cacheLimitBytes - cacheBytes : 0
        let admitted = min(bytes, headroom)
        cacheBytes = try CBv2AllocatorGraphMemoryLimits.checkedAdd(
            cacheBytes, admitted, "cacheBytes")
        try recordPeaks()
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

    /// Clears the shared cache only when no engine has active work; otherwise
    /// returns 0 and leaves cached buffers reusable.
    @discardableResult
    public mutating func clearCacheIfAllIdle() -> UInt64 {
        guard activeWorkOwners.isEmpty else { return 0 }
        return clearCache()
    }

    /// Shrinking the limit returns the excess cached buffers immediately;
    /// growing it keeps the current cache.
    @discardableResult
    public mutating func setCacheLimit(_ bytes: UInt64) throws -> UInt64 {
        try validate(bytes, context: "cacheLimitBytes")
        let dropped = cacheBytes > bytes ? cacheBytes - bytes : 0
        cacheBytes = cacheBytes - dropped
        cacheLimitBytes = bytes
        return dropped
    }

    public func snapshot(label: String) -> CBv2AllocatorMemorySample {
        .init(
            label: label, activeBytes: activeBytes, cacheBytes: cacheBytes,
            peakActiveBytes: peakActiveBytes, peakTotalBytes: peakTotalBytes,
            cacheLimitBytes: cacheLimitBytes, categories: categories)
    }

    private func validate(_ bytes: UInt64, context: String) throws {
        guard bytes <= CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes else {
            throw CBv2AllocatorGraphMemoryError.implausibleBytes(context)
        }
    }

    private mutating func recordPeaks() throws {
        if activeBytes > peakActiveBytes { peakActiveBytes = activeBytes }
        let total = try CBv2AllocatorGraphMemoryLimits.checkedAdd(
            activeBytes, cacheBytes, "peakTotalBytes")
        guard total <= CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes else {
            throw CBv2AllocatorGraphMemoryError.implausibleBytes("peakTotalBytes")
        }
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
        let derived = !checks.isEmpty && checks.allSatisfy(\.passed)
        let declared = try container.decode(Bool.self, forKey: .passed)
        if declared != derived {
            throw CBv2AllocatorGraphMemoryReceiptError.inconsistentPassed("scenario \(name)")
        }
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
        let derived = !scenarios.isEmpty && scenarios.allSatisfy(\.passed)
        let declared = try container.decode(Bool.self, forKey: .passed)
        if declared != derived {
            throw CBv2AllocatorGraphMemoryReceiptError.inconsistentPassed("receipt")
        }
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

    /// Re-validates a receipt instead of trusting self-reported check status:
    /// deterministic receipts must equal the canonical model receipt, and
    /// GPU-lane receipts must rebuild from their live samples and token digests.
    public func validate() throws {
        guard schema == Self.schema else {
            throw CBv2AllocatorGraphMemoryReceiptError.unsupportedSchema(schema)
        }
        switch provenance {
        case CBv2AllocatorGraphMemoryProof.deterministicProvenance:
            let canonical = try CBv2AllocatorGraphMemoryProof.standardReceipt()
            guard self == canonical else {
                throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                    "deterministic receipt differs from the canonical model receipt")
            }
        case CBv2AllocatorGraphMemoryProof.gpuLaneProvenance:
            guard scenarios.count == 1 else {
                throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                    "gpu-lane receipt must contain exactly one live scenario")
            }
            try CBv2AllocatorGraphMemoryLiveProof.validate(scenario: scenarios[0])
        default:
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "unknown receipt provenance \(provenance)")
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
        try validateJSONShape(data)
        let receipt = try JSONDecoder().decode(CBv2AllocatorGraphMemoryReceipt.self, from: data)
        try receipt.validate()
        return receipt
    }

    /// Reject unknown keys and missing derived fields so "equal to canonical"
    /// is a JSON-shape contract as well as a semantic one.
    public static func validateJSONShape(_ data: Data) throws {
        let parsed: Any
        do {
            parsed = try JSONSerialization.jsonObject(with: data)
        } catch {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed("invalid JSON")
        }
        func requireKeys(_ object: [String: Any], _ keys: Set<String>, _ context: String) throws {
            let actual = Set(object.keys)
            guard actual == keys else {
                throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                    "\(context) keys \(actual.sorted()) != expected \(keys.sorted())")
            }
        }
        guard let root = parsed as? [String: Any] else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed("receipt is not an object")
        }
        try requireKeys(root, ["schema", "provenance", "scenarios", "passed"], "receipt")
        guard root["passed"] is Bool else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "receipt passed is not a bool")
        }
        guard let scenarios = root["scenarios"] as? [[String: Any]] else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed("scenarios is not an array")
        }
        for scenario in scenarios {
            try requireKeys(
                scenario,
                [
                    "name", "provenance", "summary", "parameters", "measurements", "samples",
                    "checks", "passed",
                ],
                "scenario")
            guard scenario["passed"] is Bool else {
                throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                    "scenario passed is not a bool")
            }
            guard scenario["parameters"] is [String: Any], scenario["measurements"] is [String: Any]
            else {
                throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                    "scenario parameters/measurements are not objects")
            }
            guard let samples = scenario["samples"] as? [[String: Any]] else {
                throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                    "scenario samples is not an array")
            }
            let baseSampleKeys: Set<String> = [
                "label", "activeBytes", "cacheBytes", "peakActiveBytes", "cacheLimitBytes",
            ]
            let sampleKeys = baseSampleKeys.union(["peakTotalBytes", "categories"])
            for sample in samples {
                let actual = Set(sample.keys)
                guard actual.isSubset(of: sampleKeys), baseSampleKeys.isSubset(of: actual) else {
                    throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                        "sample keys \(actual.sorted()) invalid")
                }
                if let categories = sample["categories"] {
                    guard let object = categories as? [String: Any] else {
                        throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                            "sample categories is not an object")
                    }
                    try requireKeys(
                        object,
                        ["weightsBytes", "kvBytes", "graphRootBytes", "scratchBytes"],
                        "categories")
                }
            }
            guard let checks = scenario["checks"] as? [[String: Any]] else {
                throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                    "scenario checks is not an array")
            }
            for item in checks {
                try requireKeys(item, ["name", "status", "detail"], "check")
            }
        }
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
        do {
            let total = try categories.checkedTotalBytes()
            return check(
                "\(sample.label).activeConserved",
                total == sample.activeBytes
                    && sample.activeBytes <= CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes,
                "active \(sample.activeBytes) vs weights+kv+graphRoot+scratch \(total)")
        } catch {
            return check(
                "\(sample.label).activeConserved", false,
                "category accounting rejected: \(error)")
        }
    }

    public static func cacheWithinLimit(_ sample: CBv2AllocatorMemorySample)
        -> CBv2AllocatorGraphMemoryCheck
    {
        let plausible =
            sample.cacheBytes <= CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes
            && sample.cacheLimitBytes <= CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes
        return check(
            "\(sample.label).cacheWithinLimit",
            plausible && sample.cacheBytes <= sample.cacheLimitBytes,
            "cache \(sample.cacheBytes) <= limit \(sample.cacheLimitBytes), plausible \(plausible)")
    }

    public static func sampleBounds(_ sample: CBv2AllocatorMemorySample)
        -> CBv2AllocatorGraphMemoryCheck
    {
        let limit = CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes
        let scalars = [
            sample.activeBytes, sample.cacheBytes, sample.peakActiveBytes, sample.cacheLimitBytes,
        ]
        let plausible =
            scalars.allSatisfy { $0 <= limit } && (sample.peakTotalBytes ?? 0) <= limit
        let peakCoversActive = sample.peakActiveBytes >= sample.activeBytes
        var totalConsistent = true
        if let peakTotal = sample.peakTotalBytes {
            let (total, overflow) = sample.activeBytes.addingReportingOverflow(sample.cacheBytes)
            totalConsistent = !overflow && peakTotal >= total
        }
        let categoriesConsistent: Bool
        if let categories = sample.categories {
            do {
                let total = try categories.checkedTotalBytes()
                categoriesConsistent =
                    total == sample.activeBytes && (sample.peakTotalBytes ?? total) >= total
            } catch {
                categoriesConsistent = false
            }
        } else {
            categoriesConsistent = true
        }
        return check(
            "\(sample.label).sampleBounds",
            plausible && peakCoversActive && totalConsistent && categoriesConsistent,
            "plausible \(plausible), peak \(sample.peakActiveBytes) >= active \(sample.activeBytes), totalConsistent \(totalConsistent), categories \(categoriesConsistent)"
        )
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
            before.cacheBytes >= after.cacheBytes ? before.cacheBytes - after.cacheBytes : 0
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
        toleranceBytes: UInt64, name: String = "active.boundedAcrossRequests"
    ) -> CBv2AllocatorGraphMemoryCheck {
        let growth = last.activeBytes > first.activeBytes ? last.activeBytes - first.activeBytes : 0
        let plausible =
            first.activeBytes <= CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes
            && last.activeBytes <= CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes
        return check(
            name, plausible && growth <= toleranceBytes,
            "active \(first.activeBytes) -> \(last.activeBytes), growth \(growth), tolerance \(toleranceBytes)"
        )
    }

    public static func activeWithinTolerance(
        reference: CBv2AllocatorMemorySample, sample: CBv2AllocatorMemorySample,
        toleranceBytes: UInt64, name: String
    ) -> CBv2AllocatorGraphMemoryCheck {
        let difference =
            sample.activeBytes >= reference.activeBytes
            ? sample.activeBytes - reference.activeBytes
            : reference.activeBytes - sample.activeBytes
        let plausible =
            reference.activeBytes <= CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes
            && sample.activeBytes <= CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes
        return check(
            name, plausible && difference <= toleranceBytes,
            "reference \(reference.label) active \(reference.activeBytes), sample \(sample.label) active \(sample.activeBytes), difference \(difference), tolerance \(toleranceBytes)"
        )
    }
}

public enum CBv2AllocatorGraphMemoryLiveProof {
    public static let scenarioName = "live_allocator_and_graph_memory"
    public static let summary =
        "GPU-lane MLX snapshot proof: repeated greedy requests emit identical tokens with bounded active memory; a freed 64 MiB temporary enters the buffer cache and clearCache reclaims at least three quarters of it with bounded residual cache; a 16 MiB graph probe raises active memory and returns to baseline after scope exit (graph-root proxy, not an owner-categorized measurement)."
    public static let requests: UInt64 = 5
    public static let tokensPerRequest: UInt64 = 12
    public static let seededTempBytes: UInt64 = 64 << 20
    public static let graphProbeBytes: UInt64 = 16 << 20
    public static let activeGrowthToleranceBytes: UInt64 = 8 << 20
    public static let minimumTempCacheBytes: UInt64 = (64 << 20) * 3 / 4
    public static let minimumTempReclaimedBytes: UInt64 = (64 << 20) * 3 / 4
    public static let maximumPostClearCacheBytes: UInt64 = (64 << 20) / 4
    public static let minimumGraphProbeActiveBytes: UInt64 = (16 << 20) * 3 / 4
    public static let graphReleaseToleranceBytes: UInt64 = 8 << 20
    public static let maximumPeakRiseBytes: UInt64 =
        3 * (64 << 20) + (16 << 20) + (8 << 20)
    public static let sampleLabels = [
        "baseline", "afterFirstRequest", "afterRequest91", "afterRequest92", "afterRequest93",
        "beforeClear", "afterClear", "afterClearRequest", "beforeGraphProbe", "duringGraphProbe",
        "afterGraphScope", "afterGraphClear",
    ]
    public static let defaultParameters: [String: UInt64] = [
        "requests": requests, "tokensPerRequest": tokensPerRequest,
        "seededTempBytes": seededTempBytes, "graphProbeBytes": graphProbeBytes,
    ]
    public static let tokenDigestKeys = [
        "tokenDigestFirst", "tokenDigestLast", "tokenDigestAfterClear",
    ]

    public static func tokenDigest(_ tokens: [Int]) -> UInt64 {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for token in tokens {
            var bits = UInt64(bitPattern: Int64(token))
            for _ in 0 ..< 8 {
                hash ^= bits & 0xff
                hash = hash &* 0x0000_0100_0000_01b3
                bits >>= 8
            }
        }
        return hash
    }

    public static func validateLiveSample(_ sample: CBv2AllocatorMemorySample) throws {
        guard sample.categories == nil else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "live sample \(sample.label) must not carry model owner categories")
        }
        guard sample.peakTotalBytes == nil else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "live sample \(sample.label) must not carry model peakTotalBytes")
        }
        let limit = CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes
        guard
            sample.activeBytes <= limit, sample.cacheBytes <= limit,
            sample.peakActiveBytes <= limit, sample.cacheLimitBytes <= limit
        else {
            throw CBv2AllocatorGraphMemoryError.implausibleBytes("live sample \(sample.label)")
        }
        guard sample.cacheBytes <= sample.cacheLimitBytes else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "live sample \(sample.label) cache exceeds limit")
        }
        guard sample.peakActiveBytes >= sample.activeBytes else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "live sample \(sample.label) peak below active")
        }
    }

    public static func makeScenario(
        samples: [CBv2AllocatorMemorySample],
        tokenDigests: (first: UInt64, last: UInt64, afterClear: UInt64)
    ) throws -> CBv2AllocatorGraphMemoryScenario {
        guard samples.map(\.label) == sampleLabels else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "live scenario sample labels must be \(sampleLabels)")
        }
        for sample in samples { try validateLiveSample(sample) }
        let byLabel = Dictionary(uniqueKeysWithValues: samples.map { ($0.label, $0) })
        guard
            let baseline = byLabel["baseline"],
            let afterFirst = byLabel["afterFirstRequest"],
            let after91 = byLabel["afterRequest91"],
            let after92 = byLabel["afterRequest92"],
            let after93 = byLabel["afterRequest93"],
            let beforeClear = byLabel["beforeClear"],
            let afterClear = byLabel["afterClear"],
            let afterClearRequest = byLabel["afterClearRequest"],
            let beforeGraph = byLabel["beforeGraphProbe"],
            let duringGraph = byLabel["duringGraphProbe"],
            let afterGraphScope = byLabel["afterGraphScope"],
            let afterGraphClear = byLabel["afterGraphClear"]
        else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "live scenario is missing samples")
        }
        var checks: [CBv2AllocatorGraphMemoryCheck] = [
            .init(
                name: "tokens.identicalAcrossRequests",
                passed: tokenDigests.first == tokenDigests.last
                    && tokenDigests.last == tokenDigests.afterClear,
                detail:
                    "digests first \(tokenDigests.first), last \(tokenDigests.last), afterClear \(tokenDigests.afterClear)"
            )
        ]
        for sample in samples {
            checks.append(CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(sample))
            checks.append(CBv2AllocatorGraphMemoryVerifier.sampleBounds(sample))
            checks.append(
                .init(
                    name: "\(sample.label).peakBounded",
                    passed: sample.peakActiveBytes
                        <= baseline.peakActiveBytes + maximumPeakRiseBytes,
                    detail:
                        "peak \(sample.peakActiveBytes) <= baseline peak \(baseline.peakActiveBytes) + \(maximumPeakRiseBytes)"
                ))
        }
        let boundedActiveSamples: [(String, CBv2AllocatorMemorySample)] = [
            ("baseline", baseline), ("afterRequest91", after91), ("afterRequest92", after92),
            ("afterRequest93", after93), ("beforeClear", beforeClear), ("afterClear", afterClear),
            ("afterClearRequest", afterClearRequest), ("beforeGraphProbe", beforeGraph),
            ("afterGraphScope", afterGraphScope), ("afterGraphClear", afterGraphClear),
        ]
        for (label, sample) in boundedActiveSamples {
            checks.append(
                CBv2AllocatorGraphMemoryVerifier.activeWithinTolerance(
                    reference: afterFirst, sample: sample,
                    toleranceBytes: activeGrowthToleranceBytes,
                    name: "\(label).activeWithinTolerance"))
        }
        checks.append(
            .init(
                name: "baseline.peakBounded",
                passed: baseline.peakActiveBytes
                    <= baseline.activeBytes + activeGrowthToleranceBytes,
                detail:
                    "baseline peak \(baseline.peakActiveBytes) <= active \(baseline.activeBytes) + \(activeGrowthToleranceBytes)"
            ))
        checks.append(
            .init(
                name: "peak.nonDecreasing",
                passed: zip(samples, samples.dropFirst()).allSatisfy {
                    $0.peakActiveBytes <= $1.peakActiveBytes
                },
                detail: "sample peakActiveBytes must be nondecreasing across the proof"))
        checks.append(
            .init(
                name: "cacheLimit.consistentAcrossSamples",
                passed: samples.allSatisfy { $0.cacheLimitBytes == baseline.cacheLimitBytes },
                detail: "all live samples must observe cacheLimit \(baseline.cacheLimitBytes)"))
        checks.append(
            .init(
                name: "live.tempBufferEnteredCache",
                passed: beforeClear.cacheBytes >= minimumTempCacheBytes,
                detail:
                    "cache \(beforeClear.cacheBytes) >= \(minimumTempCacheBytes) of seeded \(seededTempBytes)"
            ))
        checks.append(
            CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
                before: beforeClear, after: afterClear,
                minimumReclaimedBytes: minimumTempReclaimedBytes))
        checks.append(
            .init(
                name: "live.postClearCacheBounded",
                passed: afterClear.cacheBytes <= maximumPostClearCacheBytes,
                detail:
                    "afterClear cache \(afterClear.cacheBytes) <= \(maximumPostClearCacheBytes)"))
        checks.append(
            .init(
                name: "clear.doesNotGrowActive",
                passed: afterClear.activeBytes <= beforeClear.activeBytes
                    && afterClearRequest.activeBytes
                        <= afterClear.activeBytes + activeGrowthToleranceBytes,
                detail:
                    "before \(beforeClear.activeBytes), after \(afterClear.activeBytes), afterRequest \(afterClearRequest.activeBytes)"
            ))
        checks.append(
            .init(
                name: "graph.probeRaisesActive",
                passed: duringGraph.activeBytes
                    >= beforeGraph.activeBytes + minimumGraphProbeActiveBytes,
                detail:
                    "before \(beforeGraph.activeBytes), during \(duringGraph.activeBytes), minimum rise \(minimumGraphProbeActiveBytes)"
            ))
        checks.append(
            .init(
                name: "graph.probeRiseBounded",
                passed: duringGraph.activeBytes
                    <= beforeGraph.activeBytes + graphProbeBytes + activeGrowthToleranceBytes,
                detail:
                    "before \(beforeGraph.activeBytes), during \(duringGraph.activeBytes), maximum rise \(graphProbeBytes + activeGrowthToleranceBytes)"
            ))
        checks.append(
            .init(
                name: "graph.scopeReleasesActive",
                passed: afterGraphScope.activeBytes
                    <= beforeGraph.activeBytes + graphReleaseToleranceBytes,
                detail:
                    "before \(beforeGraph.activeBytes), afterScope \(afterGraphScope.activeBytes), tolerance \(graphReleaseToleranceBytes)"
            ))
        checks.append(
            .init(
                name: "graph.clearCacheDoesNotGrowActive",
                passed: afterGraphClear.activeBytes <= afterGraphScope.activeBytes
                    && afterGraphClear.cacheBytes <= afterGraphScope.cacheBytes,
                detail:
                    "active \(afterGraphScope.activeBytes) -> \(afterGraphClear.activeBytes), cache \(afterGraphScope.cacheBytes) -> \(afterGraphClear.cacheBytes)"
            ))
        let measurements: [String: UInt64] = [
            "tokenDigestFirst": tokenDigests.first,
            "tokenDigestLast": tokenDigests.last,
            "tokenDigestAfterClear": tokenDigests.afterClear,
            "baselineActiveBytes": baseline.activeBytes,
            "afterFirstRequestActiveBytes": afterFirst.activeBytes,
            "afterLastRequestActiveBytes": after93.activeBytes,
            "beforeClearActiveBytes": beforeClear.activeBytes,
            "beforeClearCacheBytes": beforeClear.cacheBytes,
            "afterClearCacheBytes": afterClear.cacheBytes,
            "peakActiveBytes": beforeClear.peakActiveBytes,
            "graphProbeActiveBytes": duringGraph.activeBytes,
            "graphReleasedActiveBytes": afterGraphScope.activeBytes,
        ]
        return CBv2AllocatorGraphMemoryScenario(
            name: scenarioName, provenance: CBv2AllocatorGraphMemoryProof.gpuLaneProvenance,
            summary: summary, parameters: defaultParameters, measurements: measurements,
            samples: samples, checks: checks)
    }

    public static func makeReceipt(
        samples: [CBv2AllocatorMemorySample],
        tokenDigests: (first: UInt64, last: UInt64, afterClear: UInt64)
    ) throws -> CBv2AllocatorGraphMemoryReceipt {
        let scenario = try makeScenario(samples: samples, tokenDigests: tokenDigests)
        return CBv2AllocatorGraphMemoryReceipt(
            provenance: CBv2AllocatorGraphMemoryProof.gpuLaneProvenance, scenarios: [scenario])
    }

    public static func validate(scenario: CBv2AllocatorGraphMemoryScenario) throws {
        guard scenario.provenance == CBv2AllocatorGraphMemoryProof.gpuLaneProvenance else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "live scenario must carry gpu-lane provenance")
        }
        guard scenario.name == scenarioName else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "unexpected gpu-lane scenario \(scenario.name)")
        }
        guard scenario.parameters == defaultParameters else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "gpu-lane scenario parameters differ from the live proof contract")
        }
        guard let first = scenario.measurements["tokenDigestFirst"],
            let last = scenario.measurements["tokenDigestLast"],
            let afterClear = scenario.measurements["tokenDigestAfterClear"]
        else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "gpu-lane scenario is missing token digests")
        }
        let rebuilt = try makeScenario(
            samples: scenario.samples, tokenDigests: (first, last, afterClear))
        guard rebuilt == scenario else {
            throw CBv2AllocatorGraphMemoryReceiptError.validationFailed(
                "gpu-lane scenario does not match checks/measurements rebuilt from its samples")
        }
    }
}

public enum CBv2AllocatorGraphMemoryProof {
    public static let deterministicProvenance = "deterministic-model"
    public static let gpuLaneProvenance = "gpu-lane-measurement"

    /// All model-derived scenarios. These are arithmetic measurements of the
    /// documented allocator semantics, not hardware readings.
    public static func standardReceipt() throws -> CBv2AllocatorGraphMemoryReceipt {
        try CBv2AllocatorGraphMemoryReceipt(
            provenance: deterministicProvenance,
            scenarios: [
                idleCacheTrimReclaimsOnlyFreedBuffers(),
                unevaluatedLazyGraphGrowthIsDetected(),
                sharedCacheClearBlockedByActivePeer(),
                retainedKVReleaseReclaimedBySecondClear(),
                cacheLimitBoundsReusableBuffers(),
            ])
    }

    private static let mib: UInt64 = 1 << 20

    private static func scenario(
        _ name: String, summary: String,
        parameters: [String: UInt64], measurements: [String: UInt64],
        samples: [CBv2AllocatorMemorySample], checks: [CBv2AllocatorGraphMemoryCheck]
    ) -> CBv2AllocatorGraphMemoryScenario {
        .init(
            name: name, provenance: deterministicProvenance, summary: summary,
            parameters: parameters, measurements: measurements, samples: samples, checks: checks)
    }

    private static func idleCacheTrimReclaimsOnlyFreedBuffers() throws
        -> CBv2AllocatorGraphMemoryScenario
    {
        let weights = 512 * mib
        let kv = 64 * mib
        let scratch = 8 * mib
        let steps = UInt64(4)
        let limit = 128 * mib

        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: limit)
        try model.allocate(weights, category: .weights)
        try model.allocate(kv, category: .kv)
        for _ in 0 ..< steps {
            try model.allocate(scratch, category: .scratch)
            try model.release(scratch, category: .scratch)
        }
        let activeRequest = model.snapshot(label: "activeRequest")
        try model.release(kv, category: .kv)
        let idleBeforeTrim = model.snapshot(label: "idleBeforeTrim")
        let dropped = model.clearCache()
        let idleAfterTrim = model.snapshot(label: "idleAfterTrim")

        var parent = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: limit)
        try parent.allocate(weights, category: .weights)
        try parent.allocate(kv, category: .kv)
        for _ in 0 ..< steps {
            try parent.allocate(scratch, category: .scratch)
            try parent.release(scratch, category: .scratch)
        }
        try parent.release(kv, category: .kv)
        let parentIdle = parent.snapshot(label: "parentIdleWithoutTrim")

        let checks = [
            CBv2AllocatorGraphMemoryVerifier.activeConserved(activeRequest),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(idleBeforeTrim),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(idleAfterTrim),
            CBv2AllocatorGraphMemoryVerifier.sampleBounds(idleBeforeTrim),
            CBv2AllocatorGraphMemoryVerifier.sampleBounds(idleAfterTrim),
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
            "idle_cache_trim_reclaims_only_freed_buffers",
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

    private static func unevaluatedLazyGraphGrowthIsDetected() throws
        -> CBv2AllocatorGraphMemoryScenario
    {
        let weights = 256 * mib
        let kv = 32 * mib
        let stepGraph = 16 * mib
        let steps = UInt64(8)
        let base = weights + kv

        var bounded = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 0)
        try bounded.allocate(weights, category: .weights)
        try bounded.allocate(kv, category: .kv)
        let boundedStart = bounded.snapshot(label: "boundedStart")
        for _ in 0 ..< steps {
            try bounded.allocate(stepGraph, category: .graphRoot)
            try bounded.release(stepGraph, category: .graphRoot)
        }
        let boundedIdle = bounded.snapshot(label: "boundedIdle")

        var lazy = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 0)
        try lazy.allocate(weights, category: .weights)
        try lazy.allocate(kv, category: .kv)
        let lazyStart = lazy.snapshot(label: "lazyStart")
        for _ in 0 ..< steps {
            try lazy.allocate(stepGraph, category: .graphRoot)
        }
        let lazyIdle = lazy.snapshot(label: "lazyIdle")

        let lazyIdleCheck = CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(lazyIdle)
        let lazyGrowthCheck = CBv2AllocatorGraphMemoryVerifier.activeBoundedAcrossRequests(
            first: lazyStart, last: lazyIdle, toleranceBytes: stepGraph)
        let lazyDetected = !lazyIdleCheck.passed && !lazyGrowthCheck.passed

        let checks = [
            CBv2AllocatorGraphMemoryVerifier.activeConserved(boundedStart),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(boundedIdle),
            CBv2AllocatorGraphMemoryVerifier.sampleBounds(boundedIdle),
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
            "unevaluated_lazy_graph_growth_is_detected",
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
                "lazyActiveGrowthBytes": lazyIdle.activeBytes - lazyStart.activeBytes,
            ],
            samples: [boundedStart, boundedIdle, lazyStart, lazyIdle], checks: checks)
    }

    private static func sharedCacheClearBlockedByActivePeer() throws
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
        try model.allocate(weightsA, category: .weights)
        try model.allocate(weightsB, category: .weights)
        model.beginWork(owner: "engineA")
        try model.allocate(kvA, category: .kv)
        try model.allocate(scratchA, category: .scratch)
        try model.release(scratchA, category: .scratch)
        model.endWork(owner: "engineA")
        model.beginWork(owner: "engineB")
        try model.release(kvA, category: .kv)
        try model.allocate(scratchB, category: .scratch)
        let peerActive = model.snapshot(label: "peerActive")
        let clearWhilePeerActive = model.clearCacheIfAllIdle()
        let peerStillActive = model.snapshot(label: "peerStillActive")
        try model.allocate(scratchB, category: .scratch)
        try model.release(2 * scratchB, category: .scratch)
        model.endWork(owner: "engineB")
        let allIdleBeforeClear = model.snapshot(label: "allIdleBeforeClear")
        let dropped = model.clearCacheIfAllIdle()
        let allIdleAfterClear = model.snapshot(label: "allIdleAfterClear")
        let secondDropped = model.clearCacheIfAllIdle()

        let checks = [
            CBv2AllocatorGraphMemoryVerifier.activeConserved(peerActive),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(peerStillActive),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(allIdleBeforeClear),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(allIdleAfterClear),
            CBv2AllocatorGraphMemoryVerifier.sampleBounds(allIdleBeforeClear),
            CBv2AllocatorGraphMemoryVerifier.sampleBounds(allIdleAfterClear),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(peerStillActive),
            CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(allIdleBeforeClear),
            CBv2AllocatorGraphMemoryVerifier.check(
                "peerActive.clearBlocked",
                clearWhilePeerActive == 0 && peerStillActive.cacheBytes == peerActive.cacheBytes
                    && peerStillActive.activeBytes == peerActive.activeBytes
                    && peerStillActive.cacheBytes == kvA + scratchA,
                "clear dropped \(clearWhilePeerActive), cache \(peerActive.cacheBytes) -> \(peerStillActive.cacheBytes), active \(peerActive.activeBytes) -> \(peerStillActive.activeBytes)"
            ),
            CBv2AllocatorGraphMemoryVerifier.clearCachePreservesActive(
                before: allIdleBeforeClear, after: allIdleAfterClear),
            CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
                before: allIdleBeforeClear, after: allIdleAfterClear,
                minimumReclaimedBytes: kvA + scratchA + 2 * scratchB),
            CBv2AllocatorGraphMemoryVerifier.check(
                "allIdle.clearReclaimsAndRunsOnce",
                dropped == kvA + scratchA + 2 * scratchB && secondDropped == 0
                    && allIdleAfterClear.cacheBytes == 0
                    && allIdleAfterClear.activeBytes == weightsTotal,
                "dropped \(dropped), second dropped \(secondDropped), cache \(allIdleAfterClear.cacheBytes), active \(allIdleAfterClear.activeBytes) vs weights \(weightsTotal)"
            ),
            CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(allIdleAfterClear),
            CBv2AllocatorGraphMemoryVerifier.check(
                "peakActive.bounded",
                allIdleBeforeClear.peakActiveBytes == weightsTotal + kvA + scratchA,
                "peak active \(allIdleBeforeClear.peakActiveBytes) vs expected \(weightsTotal + kvA + scratchA)"
            ),
        ]

        return scenario(
            "shared_cache_clear_blocked_by_active_peer",
            summary:
                "Synthetic shared-cache gate: while a peer work owner is active, clearCacheIfAllIdle drops 0 bytes and cached buffers remain reusable; after all work owners finish one clear reclaims the whole 64 MiB cache while both engines' weights stay active. This models allocator arithmetic, not the SW-37 timing ledger.",
            parameters: [
                "weightsA": weightsA, "weightsB": weightsB, "kvA": kvA,
                "scratchA": scratchA, "scratchB": scratchB, "cacheLimitBytes": limit,
            ],
            measurements: [
                "cacheWhilePeerActiveBytes": peerStillActive.cacheBytes,
                "clearWhilePeerActiveDroppedBytes": clearWhilePeerActive,
                "cacheBeforeClearBytes": allIdleBeforeClear.cacheBytes,
                "reclaimedBytes": dropped,
                "secondClearDroppedBytes": secondDropped,
                "idleActiveBytes": allIdleAfterClear.activeBytes,
            ],
            samples: [peerActive, peerStillActive, allIdleBeforeClear, allIdleAfterClear],
            checks: checks)
    }

    private static func retainedKVReleaseReclaimedBySecondClear() throws
        -> CBv2AllocatorGraphMemoryScenario
    {
        let weights = 512 * mib
        let retainedKV = 48 * mib
        let limit = 128 * mib

        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: limit)
        try model.allocate(weights, category: .weights)
        try model.allocate(retainedKV, category: .kv)
        let initialIdle = model.snapshot(label: "initialIdle")
        let firstDropped = model.clearCache()
        let afterFirstClear = model.snapshot(label: "afterFirstClear")
        try model.release(retainedKV, category: .kv)
        let afterRetainedRelease = model.snapshot(label: "afterRetainedRelease")
        let secondDropped = model.clearCache()
        let afterSecondClear = model.snapshot(label: "afterSecondClear")

        let checks = [
            CBv2AllocatorGraphMemoryVerifier.activeConserved(initialIdle),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(afterRetainedRelease),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(afterSecondClear),
            CBv2AllocatorGraphMemoryVerifier.sampleBounds(afterSecondClear),
            CBv2AllocatorGraphMemoryVerifier.check(
                "firstClear.dropsOnlyExistingCache",
                firstDropped == 0 && initialIdle.cacheBytes == 0,
                "initial cache \(initialIdle.cacheBytes), dropped \(firstDropped)"),
            CBv2AllocatorGraphMemoryVerifier.clearCachePreservesActive(
                before: initialIdle, after: afterFirstClear),
            CBv2AllocatorGraphMemoryVerifier.check(
                "retainedRelease.movesActiveKVIntoCache",
                afterRetainedRelease.activeBytes == weights
                    && afterRetainedRelease.cacheBytes == retainedKV
                    && afterSecondClear.activeBytes == weights,
                "active \(afterRetainedRelease.activeBytes) vs weights \(weights), cache \(afterRetainedRelease.cacheBytes) vs released \(retainedKV)"
            ),
            CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
                before: afterRetainedRelease, after: afterSecondClear,
                minimumReclaimedBytes: retainedKV),
            CBv2AllocatorGraphMemoryVerifier.check(
                "secondClear.returnsRetainedReleaseToOS",
                secondDropped == retainedKV && afterSecondClear.cacheBytes == 0,
                "second dropped \(secondDropped), cache after \(afterSecondClear.cacheBytes)"),
            CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(afterSecondClear),
        ]

        return scenario(
            "retained_kv_release_reclaimed_by_second_clear",
            summary:
                "Synthetic allocator trace: a clear on an empty cache drops 0 bytes; releasing 48 MiB of retained KV afterwards moves it from active into the cache, and a second clear reclaims exactly that release without changing active memory. This does not model SW-37's 5 s/30 s ledger timing.",
            parameters: [
                "weightsBytes": weights, "retainedKVBytes": retainedKV,
                "cacheLimitBytes": limit,
            ],
            measurements: [
                "firstTrimDroppedBytes": firstDropped,
                "retainedReleaseBytes": retainedKV,
                "resetWindowTrimDroppedBytes": secondDropped,
                "cacheAfterSecondTrimBytes": afterSecondClear.cacheBytes,
                "idleActiveBytes": afterSecondClear.activeBytes,
            ],
            samples: [initialIdle, afterFirstClear, afterRetainedRelease, afterSecondClear],
            checks: checks)
    }

    private static func cacheLimitBoundsReusableBuffers() throws
        -> CBv2AllocatorGraphMemoryScenario
    {
        let weights = 128 * mib
        let limit = 64 * mib
        let chunk = 32 * mib
        let cycles = UInt64(3)

        var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: limit)
        try model.allocate(weights, category: .weights)
        var admittedTotal: UInt64 = 0
        for _ in 0 ..< cycles {
            try model.allocate(chunk, category: .scratch)
            admittedTotal += try model.release(chunk, category: .scratch)
        }
        let capped = model.snapshot(label: "capped")
        let shrinkDropped = try model.setCacheLimit(16 * mib)
        let shrunk = model.snapshot(label: "shrunkLimit")
        let growDropped = try model.setCacheLimit(128 * mib)
        let grown = model.snapshot(label: "grownLimit")
        let clearDropped = model.clearCache()
        let cleared = model.snapshot(label: "cleared")

        let checks = [
            CBv2AllocatorGraphMemoryVerifier.activeConserved(capped),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(shrunk),
            CBv2AllocatorGraphMemoryVerifier.activeConserved(cleared),
            CBv2AllocatorGraphMemoryVerifier.sampleBounds(capped),
            CBv2AllocatorGraphMemoryVerifier.sampleBounds(shrunk),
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
            "cache_limit_bounds_reusable_buffers",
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
