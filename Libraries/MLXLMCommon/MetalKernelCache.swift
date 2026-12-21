import Foundation

/// Stable identity of one custom Metal kernel definition and its call options.
///
/// The source digest is deterministic across processes, unlike `Hasher`, so a
/// cache entry can never alias two kernels that share a name but not a body.
package struct MetalKernelSourceDigest: Hashable, Sendable {
    package let first: UInt64
    package let second: UInt64

    package init(header: String, source: String) {
        // Length-prefix every string so a boundary shift changes the digest.
        self.first = Self.stableHash([header, source], seed: 0xcbf2_9ce4_8422_2325)
        self.second = Self.stableHash([header, source], seed: 0x6c62_272e_07bb_0142)
    }

    private static let prime: UInt64 = 0x0000_0100_0000_01b3

    package static func stableHash(_ strings: [String], seed: UInt64) -> UInt64 {
        var hash = seed
        for string in strings {
            var length = UInt64(string.utf8.count)
            for _ in 0 ..< 8 {
                hash ^= length & 0xff
                hash = hash &* prime
                length >>= 8
            }
            for byte in string.utf8 {
                hash ^= UInt64(byte)
                hash = hash &* prime
            }
        }
        return hash
    }
}

/// The full identity of a compiled custom Metal kernel.
package struct MetalKernelIdentity: Hashable, Sendable {
    package let name: String
    package let digest: MetalKernelSourceDigest
    package let inputNames: [String]
    package let outputNames: [String]
    package let ensureRowContiguous: Bool
    package let atomicOutputs: Bool
    package let mutableInputs: [String]
    package let fencedInputs: [String]
    package let mathMode: String
    package let deviceKey: String
    private let fingerprint: UInt64

    package init(
        name: String,
        inputNames: [String],
        outputNames: [String],
        source: String,
        header: String = "",
        ensureRowContiguous: Bool = true,
        atomicOutputs: Bool = false,
        mutableInputs: [String] = [],
        fencedInputs: [String] = [],
        mathMode: String = "safe",
        deviceKey: String = ""
    ) {
        let digest = MetalKernelSourceDigest(header: header, source: source)
        self.name = name
        self.digest = digest
        self.inputNames = inputNames
        self.outputNames = outputNames
        self.ensureRowContiguous = ensureRowContiguous
        self.atomicOutputs = atomicOutputs
        self.mutableInputs = mutableInputs
        self.fencedInputs = fencedInputs
        self.mathMode = mathMode
        self.deviceKey = deviceKey
        var fields = [
            name, String(digest.first), String(digest.second),
            ensureRowContiguous ? "1" : "0", atomicOutputs ? "1" : "0",
            mathMode, deviceKey, String(inputNames.count),
        ]
        fields.append(contentsOf: inputNames)
        fields.append(String(outputNames.count))
        fields.append(contentsOf: outputNames)
        fields.append(String(mutableInputs.count))
        fields.append(contentsOf: mutableInputs)
        fields.append(String(fencedInputs.count))
        fields.append(contentsOf: fencedInputs)
        self.fingerprint = MetalKernelSourceDigest.stableHash(
            fields, seed: 0x517c_c1b7_2722_0a95)
    }

    package func hash(into hasher: inout Hasher) {
        hasher.combine(fingerprint)
    }

    package static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.fingerprint == rhs.fingerprint && lhs.name == rhs.name
            && lhs.digest == rhs.digest && lhs.inputNames == rhs.inputNames
            && lhs.outputNames == rhs.outputNames
            && lhs.ensureRowContiguous == rhs.ensureRowContiguous
            && lhs.atomicOutputs == rhs.atomicOutputs
            && lhs.mutableInputs == rhs.mutableInputs
            && lhs.fencedInputs == rhs.fencedInputs && lhs.mathMode == rhs.mathMode
            && lhs.deviceKey == rhs.deviceKey
    }
}

package enum MetalKernelTemplateArgument: Hashable, Sendable {
    case int(Int)
    case bool(Bool)
    case dtype(String)
}

package struct MetalKernelTemplateEntry: Hashable, Sendable {
    package let name: String
    package let value: MetalKernelTemplateArgument

    package init(name: String, value: MetalKernelTemplateArgument) {
        self.name = name
        self.value = value
    }
}

/// Everything bound into one prepared launch of a kernel.
package struct MetalKernelLaunchKey: Hashable, Sendable {
    package let kernel: MetalKernelIdentity
    package let template: [MetalKernelTemplateEntry]
    package let grid: [Int]
    package let threadGroup: [Int]
    package let outputShapes: [[Int]]
    package let outputDTypes: [String]
    package let initValueBits: UInt32?
    package let verbose: Bool

    package init(
        kernel: MetalKernelIdentity,
        template: [MetalKernelTemplateEntry] = [],
        grid: [Int],
        threadGroup: [Int],
        outputShapes: [[Int]],
        outputDTypes: [String],
        initValue: Float? = nil,
        verbose: Bool = false
    ) {
        self.kernel = kernel
        self.template = template
        self.grid = grid
        self.threadGroup = threadGroup
        self.outputShapes = outputShapes
        self.outputDTypes = outputDTypes
        self.initValueBits = initValue?.bitPattern
        self.verbose = verbose
    }
}

package struct MetalKernelCacheStats: Equatable, Sendable {
    package var hits = 0
    package var misses = 0
    package var builds = 0
    package var joinedBuilds = 0
    package var buildFailures = 0
    package var evictions = 0
    package var residentCount = 0
    package var peakResidentCount = 0
    package var totalBuildNanos: UInt64 = 0
    package var maxBuildNanos: UInt64 = 0

    package init() {}

    package func receiptFields(_ label: String) -> String {
        "\(label)_hits=\(hits) \(label)_misses=\(misses) \(label)_builds=\(builds)"
            + " \(label)_joins=\(joinedBuilds) \(label)_failures=\(buildFailures)"
            + " \(label)_evictions=\(evictions) \(label)_resident=\(residentCount)"
            + " \(label)_peak=\(peakResidentCount) \(label)_build_ns=\(totalBuildNanos)"
            + " \(label)_max_build_ns=\(maxBuildNanos)"
    }
}

/// Bounded, thread-safe cache with one build per key in flight.
///
/// The build runs outside the lock, so concurrent first calls share one
/// result instead of compiling rival kernels. Eviction is least-recently-used
/// and happens only on insert; growth is bounded by `capacity`.
package final class MetalKernelCompileCache<Key: Hashable, Value>: @unchecked Sendable {
    private final class Flight {
        var finished = false
        var value: Value?
        var error: (any Error)?
    }

    package let capacity: Int
    private let condition = NSCondition()
    private var entries: [Key: Value] = [:]
    private var order: [Key] = []
    private var flights: [Key: Flight] = [:]
    private var stats = MetalKernelCacheStats()

    package init(capacity: Int) {
        self.capacity = max(1, capacity)
    }

    package var statsSnapshot: MetalKernelCacheStats {
        condition.lock()
        defer { condition.unlock() }
        return stats
    }

    package var count: Int {
        condition.lock()
        defer { condition.unlock() }
        return entries.count
    }

    package func contains(_ key: Key) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        return entries[key] != nil
    }

    /// Returns the cached value, building it once if absent. The builder must
    /// not call back into this cache for the same key.
    package func value(for key: Key, build: () -> Value) -> Value {
        try! resolve(key: key, build: build)
    }

    package func value(for key: Key, buildThrowing build: () throws -> Value) throws -> Value {
        try resolve(key: key, build: build)
    }

    private func resolve(key: Key, build: () throws -> Value) throws -> Value {
        condition.lock()
        if let cached = entries[key] {
            stats.hits += 1
            touchLocked(key)
            condition.unlock()
            return cached
        }
        if let flight = flights[key] {
            stats.joinedBuilds += 1
            while !flight.finished {
                condition.wait()
            }
            condition.unlock()
            if let value = flight.value {
                return value
            }
            if let error = flight.error {
                throw error
            }
            preconditionFailure("finished kernel cache flight has neither value nor error")
        }

        stats.misses += 1
        let flight = Flight()
        flights[key] = flight
        condition.unlock()

        let started = DispatchTime.now().uptimeNanoseconds
        let built: Value
        do {
            built = try build()
        } catch {
            let elapsed = DispatchTime.now().uptimeNanoseconds - started
            condition.lock()
            stats.buildFailures += 1
            stats.totalBuildNanos += elapsed
            stats.maxBuildNanos = max(stats.maxBuildNanos, elapsed)
            flight.error = error
            flight.finished = true
            if flights[key] === flight {
                flights.removeValue(forKey: key)
            }
            condition.broadcast()
            condition.unlock()
            throw error
        }
        let elapsed = DispatchTime.now().uptimeNanoseconds - started

        condition.lock()
        entries[key] = built
        order.append(key)
        stats.builds += 1
        stats.totalBuildNanos += elapsed
        stats.maxBuildNanos = max(stats.maxBuildNanos, elapsed)
        while entries.count > capacity {
            let evicted = order.removeFirst()
            entries.removeValue(forKey: evicted)
            stats.evictions += 1
        }
        stats.residentCount = entries.count
        stats.peakResidentCount = max(stats.peakResidentCount, entries.count)
        flight.value = built
        flight.finished = true
        if flights[key] === flight {
            flights.removeValue(forKey: key)
        }
        condition.broadcast()
        condition.unlock()
        return built
    }

    private func touchLocked(_ key: Key) {
        guard let index = order.firstIndex(of: key) else { return }
        order.remove(at: index)
        order.append(key)
    }

    package func removeAll() {
        condition.lock()
        entries.removeAll(keepingCapacity: false)
        order.removeAll(keepingCapacity: false)
        stats.residentCount = 0
        condition.unlock()
    }
}

/// Default-off switch and eligibility gate for the Qwen4 Metal kernel cache.
package enum MetalKernelCacheGate {
    package static let environmentKey = "DARKBLOOM_QWEN4_METAL_KERNEL_CACHE"
    package static let qualifiedModelTypes: Set<String> = ["qwen4_moe", "qwen4_moe_text"]
    package static let qualifiedGPUs: Set<String> = [
        "Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra",
    ]
    private static let onWords: Set<String> = ["1", "true", "yes", "on"]

    package static func isRequested(environment: [String: String]) -> Bool {
        guard let raw = environment[environmentKey] else { return false }
        return onWords.contains(
            raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }

    package static func requests(environment: [String: String], modelType: String) -> Bool {
        isRequested(environment: environment) && qualifiedModelTypes.contains(modelType)
    }

    package static func applies(
        modelType: String, gpu: String, environment: [String: String]
    ) -> Bool {
        requests(environment: environment, modelType: modelType)
            && qualifiedGPUs.contains(gpu)
    }
}
