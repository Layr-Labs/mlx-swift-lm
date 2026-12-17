// SW-32 paged segment binding cache long-context host harness.
//
// Compiles the production `PagedSegmentBindingCache.swift` unchanged against a
// minimal host-only `MLXArray` shim, models the exact segment size-class layout
// (PagedKVSegmentLayout.adding + 17-segment binding batches) at long-context
// page counts, and emits a JSON receipt with cache occupancy, bounded-entry
// behavior and host-side lookup vs fresh-construction timings. It measures the
// host metadata/key path only: no MLX evaluation, Metal upload or GPU kernel
// time is included. Swift tests in
// `Tests/MLXLMTests/CBv2PagedSegmentBindingCacheLongContextTests.swift` pin the
// layout constants and exercise the real GPU gather paths; hardware runs use
// the same harness driver with the T3-HW lane.

import Dispatch
import Foundation
import MLX

struct PagedKVSegment {
    let pages: Range<Int>
    let valueOffset: Int
}

struct LayoutModel {
    let pageBytes: Int
    let maximumUsablePages: Int
    let ranges: [Range<Int>]
    let usablePages: [Int]

    init(pageBytes: Int, targetBytes: Int, maximumBufferBytes: Int, usablePages wanted: Int) {
        precondition(pageBytes > 0 && targetBytes > 0 && maximumBufferBytes > 0 && wanted > 0)
        let physical = min(targetBytes, maximumBufferBytes) / pageBytes
        precondition(physical >= 2, "segment must fit a poison page and one usable page")
        let maxUsable = Self.sizeClass(atMost: physical - 1)
        var ranges: [Range<Int>] = []
        var usable: [Int] = []
        var next = 0
        var remaining = wanted
        while remaining > 0 {
            let count = Self.sizeClass(atMost: min(maxUsable, remaining))
            ranges.append(next ..< next + count + 1)
            usable.append(count)
            next += count + 1
            remaining -= count
        }
        self.pageBytes = pageBytes
        self.maximumUsablePages = maxUsable
        self.ranges = ranges
        self.usablePages = usable
    }

    private static func sizeClass(atMost value: Int) -> Int {
        precondition(value > 0)
        return 1 << (Int.bitWidth - 1 - value.leadingZeroBitCount)
    }
}

struct Configuration {
    let name: String
    let pageBytes: Int
    let targetBytes: Int
    let maximumBufferBytes: Int
    let pageSize: Int
    let layers: Int
    let headDim: Int
    let kvHeads: Int
    let contexts: [Int]
    let note: String
}

struct Timing: Codable {
    let iterations: Int
    let minimumNanosecondsPerGather: Double
    let medianNanosecondsPerGather: Double
    let meanNanosecondsPerGather: Double
    let nanosecondsPerMetadataCall: Double
}

struct ContextReport: Codable {
    let tokensPerLayer: Int
    let totalUsablePages: Int
    let pagesPerLayer: Int
    let segments: Int
    let maximumUsablePagesPerSegment: Int
    let bindingBatches: Int
    let lastBatchClass: Int
    let entriesNeededPerGather: Int
    let fitsCacheEntryBound: Bool
    let cacheEntriesAfterGather: Int
    let cacheEvictionsDuringGather: Int
    let cachedMetadataBytesPayload: Int
    let freshMetadataBytesPayloadPerGather: Int
    let coldOnGather: Timing
    let warmOnHitsGather: Timing
    let freshOffGather: Timing
    let warmOnHitsPerGather: Int
    let warmOnMissesPerGather: Int
    let warmOnEvictionsPerGather: Int
    let warmOnFasterThanFreshOff: Bool
    let metadataParityWithFresh: Bool
}

struct ConfigurationReport: Codable {
    let name: String
    let pageSize: Int
    let pageBytes: Int
    let targetBytes: Int
    let maximumBufferBytes: Int
    let layers: Int
    let headDim: Int
    let kvHeads: Int
    let note: String
    let contexts: [ContextReport]
}

struct Receipt: Codable {
    let harness: String
    let revision: String
    let generatedAt: String
    let scope: String
    let environment: String
    let entriesBound: Int
    let bindingClassMaximum: Int
    let configurations: [ConfigurationReport]
}

private func bindingClass(_ count: Int) -> Int {
    let classes = [1, 4, 8, 17]
    guard let value = classes.first(where: { $0 >= count }) else {
        preconditionFailure("binding count \(count) exceeds bindingClasses")
    }
    return value
}

private func freshMetadata(
    segments: [PagedKVSegment], bindingCount: Int
) -> (bounds: MLXArray, valueOffsets: MLXArray) {
    var bounds = segments.flatMap { [Int32($0.pages.lowerBound), Int32($0.pages.upperBound)] }
    bounds.append(contentsOf: repeatElement(Int32(0), count: 2 * (bindingCount - segments.count)))
    var offsets = segments.map { Int64($0.valueOffset) }
    offsets.append(contentsOf: repeatElement(Int64(0), count: bindingCount - segments.count))
    return (MLXArray(bounds), MLXArray(offsets))
}

private func metadataMatches(
    _ cached: (bounds: MLXArray, valueOffsets: MLXArray),
    _ fresh: (bounds: MLXArray, valueOffsets: MLXArray)
) -> Bool {
    cached.bounds.int32Values == fresh.bounds.int32Values
        && cached.valueOffsets.int64Values == fresh.valueOffsets.int64Values
}

private func timeGather(iterations: Int, _ body: () -> Void) -> Timing {
    var samples: [UInt64] = []
    samples.reserveCapacity(iterations)
    for _ in 0 ..< iterations {
        let start = DispatchTime.now().uptimeNanoseconds
        body()
        samples.append(DispatchTime.now().uptimeNanoseconds - start)
    }
    let sorted = samples.sorted()
    let total = sorted.reduce(UInt64(0), &+)
    let median = sorted[sorted.count / 2]
    return Timing(
        iterations: iterations,
        minimumNanosecondsPerGather: Double(sorted.first ?? 0),
        medianNanosecondsPerGather: Double(median),
        meanNanosecondsPerGather: Double(total) / Double(sorted.count),
        nanosecondsPerMetadataCall: 0)
}

private func withPerCall(_ timing: Timing, callsPerIteration: Int) -> Timing {
    Timing(
        iterations: timing.iterations,
        minimumNanosecondsPerGather: timing.minimumNanosecondsPerGather,
        medianNanosecondsPerGather: timing.medianNanosecondsPerGather,
        meanNanosecondsPerGather: timing.meanNanosecondsPerGather,
        nanosecondsPerMetadataCall: timing.medianNanosecondsPerGather / Double(callsPerIteration))
}

private func measure(
    configuration: Configuration, tokens: Int, revision: String
) throws -> ContextReport {
    let pagesPerLayer = (tokens + configuration.pageSize - 1) / configuration.pageSize
    let totalUsablePages = configuration.layers * pagesPerLayer
    let layout = LayoutModel(
        pageBytes: configuration.pageBytes,
        targetBytes: configuration.targetBytes,
        maximumBufferBytes: configuration.maximumBufferBytes,
        usablePages: totalUsablePages)
    let segments = layout.ranges.map { range in
        PagedKVSegment(
            pages: range,
            valueOffset: range.count * configuration.kvHeads * configuration.pageSize
                * configuration.headDim)
    }
    let batches = stride(from: 0, to: segments.count, by: 17).map { start in
        Array(segments[start ..< min(start + 17, segments.count)])
    }
    precondition(!batches.isEmpty)
    let batchCount = batches.count
    let batchClasses = batches.map { bindingClass($0.count) }

    // Verify cached metadata equals the parent per-pass construction for every
    // batch before timing.
    PagedSegmentBindingCache.resetForTesting()
    var parity = true
    for (batch, bindingCount) in zip(batches, batchClasses) {
        let cached = PagedSegmentBindingCache.metadata(
            bindingCount: bindingCount, segments: batch)
        let fresh = freshMetadata(segments: batch, bindingCount: bindingCount)
        parity = parity && metadataMatches(cached, fresh)
    }
    let coldSnapshot = PagedSegmentBindingCache.snapshotForTesting()
    func payloadBytes(bindingCount: Int) -> Int {
        2 * bindingCount * MemoryLayout<Int32>.size
            + bindingCount * MemoryLayout<Int64>.size
    }
    let freshPayloadPerGather = batchClasses.reduce(0) { total, bindingCount in
        total + payloadBytes(bindingCount: bindingCount)
    }
    let residentCount = min(batchCount, PagedSegmentBindingCache.maximumEntries)
    let cachedPayload = zip(batches.suffix(residentCount), batchClasses.suffix(residentCount))
        .reduce(0) { total, entry in total + payloadBytes(bindingCount: entry.1) }

    let callsScale = max(1, batchCount)
    let targetCalls = 12_000
    let iterations = max(60, min(2_000, targetCalls / callsScale))

    // Cold single gather (after reset) timed one gather at a time; each run
    // resets the cache to force misses, mirroring a fresh process/row.
    let coldIters = max(8, min(64, 2_000 / callsScale))
    var coldSamples: [UInt64] = []
    for _ in 0 ..< coldIters {
        PagedSegmentBindingCache.resetForTesting()
        let start = DispatchTime.now().uptimeNanoseconds
        for (batch, bindingCount) in zip(batches, batchClasses) {
            _ = PagedSegmentBindingCache.metadata(bindingCount: bindingCount, segments: batch)
        }
        coldSamples.append(DispatchTime.now().uptimeNanoseconds - start)
    }
    let sortedCold = coldSamples.sorted()
    let coldTotal = sortedCold.reduce(UInt64(0), &+)
    let cold = withPerCall(
        Timing(
            iterations: coldIters,
            minimumNanosecondsPerGather: Double(sortedCold.first ?? 0),
            medianNanosecondsPerGather: Double(sortedCold[sortedCold.count / 2]),
            meanNanosecondsPerGather: Double(coldTotal) / Double(coldIters),
            nanosecondsPerMetadataCall: 0), callsPerIteration: batchCount)

    // Warm gather: one fill so every batch is resident when it fits the bound.
    PagedSegmentBindingCache.resetForTesting()
    for (batch, bindingCount) in zip(batches, batchClasses) {
        _ = PagedSegmentBindingCache.metadata(bindingCount: bindingCount, segments: batch)
    }
    let statsBeforeWarm = PagedSegmentBindingCache.snapshotForTesting()
    let warmTiming = withPerCall(
        timeGather(iterations: iterations) {
            for (batch, bindingCount) in zip(batches, batchClasses) {
                _ = PagedSegmentBindingCache.metadata(bindingCount: bindingCount, segments: batch)
            }
        }, callsPerIteration: batchCount)
    let statsAfterWarm = PagedSegmentBindingCache.snapshotForTesting()
    let warmHits = (statsAfterWarm.hits - statsBeforeWarm.hits) / iterations
    let warmMisses = (statsAfterWarm.misses - statsBeforeWarm.misses) / iterations
    let warmEvictions = (statsAfterWarm.evictions - statsBeforeWarm.evictions) / iterations

    // Fresh (parent) per-pass construction.
    let offTiming = withPerCall(
        timeGather(iterations: iterations) {
            for (batch, bindingCount) in zip(batches, batchClasses) {
                _ = freshMetadata(segments: batch, bindingCount: bindingCount)
            }
        }, callsPerIteration: batchCount)

    return ContextReport(
        tokensPerLayer: tokens,
        totalUsablePages: totalUsablePages,
        pagesPerLayer: pagesPerLayer,
        segments: segments.count,
        maximumUsablePagesPerSegment: layout.maximumUsablePages,
        bindingBatches: batchCount,
        lastBatchClass: batchClasses.last!,
        entriesNeededPerGather: batchCount,
        fitsCacheEntryBound: batchCount <= PagedSegmentBindingCache.maximumEntries,
        cacheEntriesAfterGather: coldSnapshot.entries,
        cacheEvictionsDuringGather: coldSnapshot.evictions,
        cachedMetadataBytesPayload: cachedPayload,
        freshMetadataBytesPayloadPerGather: freshPayloadPerGather,
        coldOnGather: cold,
        warmOnHitsGather: warmTiming,
        freshOffGather: offTiming,
        warmOnHitsPerGather: warmHits,
        warmOnMissesPerGather: warmMisses,
        warmOnEvictionsPerGather: warmEvictions,
        warmOnFasterThanFreshOff:
            warmTiming.medianNanosecondsPerGather < offTiming.medianNanosecondsPerGather,
        metadataParityWithFresh: parity)
}

@main
struct Harness {
    static func main() throws {
        var outputPath: String?
        var revision = "unknown"
        var arguments = CommandLine.arguments.dropFirst()
        while let argument = arguments.popFirst() {
            switch argument {
            case "--output":
                outputPath = arguments.popFirst()
            case "--revision":
                revision = arguments.popFirst() ?? "unknown"
            default:
                FileHandle.standardError.write(Data("unknown argument \(argument)\n".utf8))
                exit(2)
            }
        }

        // Self-check: constants pinned by production Swift tests.
        let large = LayoutModel(
            pageBytes: 32 << 10, targetBytes: 512 << 20, maximumBufferBytes: 1 << 40,
            usablePages: 17 * 8_192)
        precondition(large.maximumUsablePages == 8_192 && large.ranges.count == 17)
        let small = LayoutModel(
            pageBytes: 32 << 10, targetBytes: 64 << 20, maximumBufferBytes: 1 << 40,
            usablePages: 17 * 1_024)
        precondition(small.maximumUsablePages == 1_024 && small.ranges.count == 17)
        let proxy = LayoutModel(
            pageBytes: 4096, targetBytes: 4096 * 257, maximumBufferBytes: 64 << 20,
            usablePages: 32 * 256)
        precondition(proxy.maximumUsablePages == 256 && proxy.ranges.count == 32)
        let stressed = LayoutModel(
            pageBytes: 4096, targetBytes: 4096 * 3, maximumBufferBytes: 16 << 20,
            usablePages: 17 * 2)
        precondition(stressed.maximumUsablePages == 2 && stressed.ranges.count == 17)

        let qwen4Contexts = [32_768, 65_536, 131_072, 222_822, 262_144, 524_288, 1_048_576]
        let configurations: [Configuration] = [
            Configuration(
                name: "qwen4_a3b_10layer_512mib",
                pageBytes: 32 << 10, targetBytes: 512 << 20, maximumBufferBytes: 1 << 40,
                pageSize: 16, layers: 10, headDim: 256, kvHeads: 2, contexts: qwen4Contexts,
                note:
                    "Qwen4 A3B unquantized long-context serving target (10 full-attention layers sharing one geometry group; pageBytes 32 KiB; 512 MiB segments)."
            ),
            Configuration(
                name: "qwen4_a3b_10layer_64mib",
                pageBytes: 32 << 10, targetBytes: 64 << 20, maximumBufferBytes: 1 << 40,
                pageSize: 16, layers: 10, headDim: 256, kvHeads: 2, contexts: qwen4Contexts,
                note:
                    "Qwen4 A3B at the shared 64 MiB segment default/MIB=64 rollback (10 full-attention layers)."
            ),
            Configuration(
                name: "proxy_single_layer_1mib",
                pageBytes: 4096, targetBytes: 4096 * 257, maximumBufferBytes: 64 << 20,
                pageSize: 16, layers: 1, headDim: 64, kvHeads: 1,
                contexts: [32_768, 65_536, 131_072, 262_144, 524_288],
                note:
                    "Proxy geometry used by the Swift long-context tests: 4 KiB pages, 257-page segments (256 usable), one row."
            ),
            Configuration(
                name: "fragmented_3page_stress",
                pageBytes: 4096, targetBytes: 4096 * 3, maximumBufferBytes: 16 << 20,
                pageSize: 16, layers: 1, headDim: 64, kvHeads: 1,
                contexts: [32_768, 69_632, 131_072, 139_264, 262_144],
                note:
                    "Pathological 3-page segments (2 usable): 17 segments per 544 tokens. Shows where the 256-entry FIFO thrashing point (~139K tokens) is far above production segment geometry."
            ),
        ]

        var reports: [ConfigurationReport] = []
        for configuration in configurations {
            var contexts: [ContextReport] = []
            for context in configuration.contexts {
                contexts.append(
                    try measure(configuration: configuration, tokens: context, revision: revision))
            }
            reports.append(
                ConfigurationReport(
                    name: configuration.name,
                    pageSize: configuration.pageSize,
                    pageBytes: configuration.pageBytes,
                    targetBytes: configuration.targetBytes,
                    maximumBufferBytes: configuration.maximumBufferBytes,
                    layers: configuration.layers,
                    headDim: configuration.headDim,
                    kvHeads: configuration.kvHeads,
                    note: configuration.note,
                    contexts: contexts))
        }

        let formatter = ISO8601DateFormatter()
        let receipt = Receipt(
            harness: "sw32-binding-cache-long-context-host",
            revision: revision,
            generatedAt: formatter.string(from: Date()),
            scope:
                "Host-only CPU harness over the production PagedSegmentBindingCache.swift compiled with a host MLXArray shim; models PagedKVSegmentLayout size classes and 17-segment binding batches. Excludes MLX buffer allocation/upload and GPU kernel time (hardware/gather evidence comes from the Swift suite on a lane or CI).",
            environment:
                "\(ProcessInfo.processInfo.operatingSystemVersionString); swift \(swiftVersion)",
            entriesBound: PagedSegmentBindingCache.maximumEntries,
            bindingClassMaximum: 17,
            configurations: reports)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(receipt)
        if let outputPath {
            try data.write(to: URL(fileURLWithPath: outputPath), options: .atomic)
        } else {
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write(Data("\n".utf8))
        }
    }

    private static var swiftVersion: String {
        #if swift(>=6.0)
        return "6+"
        #else
        return "5"
        #endif
    }
}
