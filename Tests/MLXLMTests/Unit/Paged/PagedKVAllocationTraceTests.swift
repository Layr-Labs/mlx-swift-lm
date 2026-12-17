import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension UnitTests {

    /// Replays a busy provider's arrivals and retirements through the paged
    /// page allocator (`PagedKVFreePages`) and counts the segmented decode's
    /// part dispatches per step with the real planner
    /// (`PagedSegmentDispatchPlan`: one dispatch per bucket per layer).
    ///
    /// The trace keeps the pool rules that decide where pages land: a row
    /// reserves `prompt + max_tokens` at admission and growth commits
    /// size-class segments (`PagedKVSegmentLayout.adding`); every layer of a
    /// row has its own table in the one shared group; prefill allocates in
    /// 512-token chunks layer by layer; a retiring row releases its tables
    /// tail-first; each release retires whole free segments, highest first,
    /// while the rest still covers the reservations
    /// (`PagedKVGroup.trimSegments`). Prefix-cache pages are not modelled.
    @Suite struct PagedKVAllocationTraceTests {

        /// Qwen 3.6 under GPQA at c = 4: 10 full-attention layers, 32 KiB
        /// pages (1,024-page segments), short prompts, long reasoning
        /// outputs, `max_tokens` 131,072.
        @Test func reasoningRowsKeepTheFreshDispatchCount() throws {
            let summary = try Trace(
                layers: 10, pageBytes: 32 << 10, concurrency: 4, rows: 16, sampleEvery: 1_000,
                prompt: { $0.integer(200 ... 600) },
                output: { $0.logNormal(median: 10_000, sigma: 0.6, in: 2_000 ... 30_000) },
                maxTokens: { _ in 131_072 }
            ).run()
            summary.expectBounded(layers: 10)
        }

        /// The 9B under production-like load at c = 3: 8 full-attention
        /// layers, 64 KiB pages (512-page segments), ~4K-token prompts,
        /// ~350-token outputs, mixed `max_tokens`.
        @Test func productionRowsKeepTheFreshDispatchCount() throws {
            let summary = try Trace(
                layers: 8, pageBytes: 64 << 10, concurrency: 3, rows: 400, sampleEvery: 500,
                prompt: { $0.logNormal(median: 4_000, sigma: 0.8, in: 200 ... 30_000) },
                output: { $0.logNormal(median: 350, sigma: 0.9, in: 64 ... 4_000) },
                maxTokens: {
                    [1_000, 1_000, 1_000, 1_000, 1_000, 4_096, 4_096, 16_384, 32_768, 64_000][
                        $0.integer(0 ... 9)]
                }
            ).run()
            summary.expectBounded(layers: 8)
        }

        @Test func onlyLongContextA3BPoolsUseLargeSegments() {
            func target(
                _ model: String?, _ value: String? = nil, length: Int = 131_072,
                gpu: String = "Apple M5 Ultra", grant: Int = 1 << 30
            ) -> Int {
                PagedKVBackend.segmentTarget(
                    modelType: model, maxLength: length, grant: grant, gpu: gpu,
                    environment: value.map { ["DARKBLOOM_QWEN4_PAGED_SEGMENT_MIB": $0] } ?? [:])
            }
            #expect(PagedKVBackend.servingSegmentBytes == 64 << 20)
            for model in [nil, "gemma4", "qwen3_5", "qwen4_exp", "qwen4_exp_text", "glm5"] {
                #expect(target(model) == 64 << 20)
                #expect(target(model, "512") == 64 << 20)
            }
            for model in ["qwen4_moe", "qwen4_moe_text"] {
                #expect(target(model) == 512 << 20)
                #expect(target(model, "512") == 512 << 20)
                #expect(target(model, "64") == 64 << 20)
                #expect(target(model, "512", length: 8_192) == 64 << 20)
                #expect(target(model, "512", gpu: "Apple M4") == 64 << 20)
                #expect(target(model, "512", grant: 256 << 20) == 64 << 20)
            }
        }

        /// The 512 MiB segment target gives 8,192 usable 32 KiB pages per
        /// segment (one 17-binding pass through 222.8K tokens across 10 QSA
        /// layers) while decomposing small demands into the exact same
        /// power-of-two size classes <= needed.
        @Test func largeSegmentTargetScalesToLongContextAndKeepsSmallClasses() throws {
            let pageBytes = 32 << 10
            let layout = try PagedKVSegmentLayout(
                pageBytes: pageBytes, targetBytes: 512 << 20,
                maximumBufferBytes: 1 << 40)
            #expect(layout.maximumUsablePages == 8_192)
            let fullPass = try layout.adding(usablePages: 17 * 8_192, excluding: [])
            #expect(fullPass.segmentIDs.count == 17)
            #expect(PagedSelectedGather.bindingBatches(segmentIDs: fullPass.segmentIDs).count == 1)

            let smallTarget = try PagedKVSegmentLayout(
                pageBytes: pageBytes, targetBytes: 64 << 20, maximumBufferBytes: 1 << 40)
            for needed in [1, 15, 16, 17, 64, 512, 1_024] {
                let grown = try layout.adding(usablePages: needed, excluding: [])
                let legacy = try smallTarget.adding(usablePages: needed, excluding: [])
                let sizes = grown.segmentIDs.map { grown.layout.range($0).count - 1 }
                let legacySizes = legacy.segmentIDs.map { legacy.layout.range($0).count - 1 }
                #expect(sizes == legacySizes, "small demand \(needed)")
                #expect(sizes.reduce(0, +) == needed)
                #expect(sizes.allSatisfy { $0 > 0 && ($0 & ($0 - 1)) == 0 && $0 <= needed })
            }
        }

        @Test func segmentTailPolicyDefaultsOnAndHonorsKillSwitch() {
            let key = PagedKVBackend.segmentTailEnvironmentKey
            func policy(
                _ model: String? = "qwen4_moe_text", length: Int = 131_072,
                gpu: String = "Apple M5 Ultra", grant: Int = 1 << 30,
                segment: Int = 512 << 20, environment: [String: String]
            ) -> PagedKVSegmentTailPolicy {
                PagedKVBackend.segmentTailPolicy(
                    modelType: model, maxLength: length, grant: grant,
                    segmentSizeBytes: segment, gpu: gpu, environment: environment)
            }
            #expect(policy(environment: [:]) == .boundedQuantum)
            for value in ["", "1", "true", "yes", "on"] {
                #expect(policy(environment: [key: value]) == .boundedQuantum, "value \(value)")
            }
            for value in ["0", "false", "no", "off", " FALSE ", "Off\n"] {
                #expect(policy(environment: [key: value]) == .powerOfTwo, "value \(value)")
            }
            #expect(policy("qwen4_moe", environment: [:]) == .boundedQuantum)
            for model in [nil, "gemma4", "qwen3_5", "qwen4_exp", "qwen4_exp_text", "glm5"] {
                #expect(policy(model, environment: [:]) == .powerOfTwo, "\(model ?? "nil")")
            }
            for gpu in ["Apple M4", "Apple M3 Ultra", "Apple M5 Pro", "Apple M5 Max"] {
                let expected: PagedKVSegmentTailPolicy =
                    ["Apple M5 Pro", "Apple M5 Max"].contains(gpu) ? .boundedQuantum : .powerOfTwo
                #expect(policy(gpu: gpu, environment: [:]) == expected, "\(gpu)")
            }
            #expect(policy(length: 32_767, environment: [:]) == .powerOfTwo)
            #expect(policy(length: 32_768, environment: [:]) == .boundedQuantum)
            #expect(policy(grant: (512 << 20) - 1, environment: [:]) == .powerOfTwo)
            #expect(policy(grant: 512 << 20, environment: [:]) == .boundedQuantum)
            #expect(policy(segment: 64 << 20, environment: [:]) == .powerOfTwo)
        }

        @Test func boundedQuantumTailMinimizesSegmentsAndGatherPasses() throws {
            let pageBytes = 32 << 10
            let legacy = try PagedKVSegmentLayout(
                pageBytes: pageBytes, targetBytes: 512 << 20, maximumBufferBytes: 1 << 40)
            let bounded = try PagedKVSegmentLayout(
                pageBytes: pageBytes, targetBytes: 512 << 20, maximumBufferBytes: 1 << 40,
                tailPolicy: .boundedQuantum)
            #expect(legacy.maximumUsablePages == 8_192 && bounded.maximumUsablePages == 8_192)
            #expect(legacy.tailQuantumPages == 0 && bounded.tailQuantumPages == 128)
            let cases: [(tokens: Int, legacy: Int, bounded: Int)] = [
                (65_520, 15, 5), (65_521, 5, 5), (103_201, 18, 8),
                (131_056, 20, 10), (196_592, 25, 15), (209_712, 27, 16),
                (222_800, 26, 17), (222_822, 19, 18),
            ]
            for entry in cases {
                let pages = 10 * ((entry.tokens + 15) / 16)
                let old = try legacy.adding(usablePages: pages, excluding: [])
                let new = try bounded.adding(usablePages: pages, excluding: [])
                #expect(old.segmentIDs.count == entry.legacy, "L=\(entry.tokens) legacy")
                #expect(new.segmentIDs.count == entry.bounded, "L=\(entry.tokens) bounded")
                #expect(entry.bounded == (pages + 8_191) / 8_192, "L=\(entry.tokens) minimal")
                for id in new.segmentIDs {
                    let usable = new.layout.range(id).count - 1
                    #expect(usable > 0 && usable <= 8_192 && usable % 128 == 0)
                }
                let usable = new.segmentIDs.reduce(0) {
                    $0 + new.layout.range($1).count - 1
                }
                #expect(usable >= pages && usable < pages + 128)
                #expect(
                    PagedSelectedGather.bindingBatches(segmentIDs: new.segmentIDs).count
                        == (entry.bounded + 16) / 17)
            }
            let legacyPasses = try legacy.adding(usablePages: 81_910, excluding: [])
            let boundedPasses = try bounded.adding(usablePages: 81_910, excluding: [])
            #expect(
                PagedSelectedGather.bindingBatches(segmentIDs: legacyPasses.segmentIDs).count == 2)
            #expect(
                PagedSelectedGather.bindingBatches(segmentIDs: boundedPasses.segmentIDs).count == 1)

            for needed in [1, 15, 16, 17, 64, 512, 1_024, 8_192] {
                let old = try legacy.adding(usablePages: needed, excluding: [])
                let new = try bounded.adding(usablePages: needed, excluding: [])
                let oldSizes = old.segmentIDs.map { old.layout.range($0).count - 1 }
                let newSizes = new.segmentIDs.map { new.layout.range($0).count - 1 }
                #expect(oldSizes == newSizes, "small demand \(needed)")
            }
        }

        @Test func boundedQuantumTailArithmeticChargesPaddedTailAndBoundsPeakMemory() throws {
            let pageBytes = 1_024
            let target = 1_025 * 1_024
            let legacy = try PagedKVSegmentLayout(
                pageBytes: pageBytes, targetBytes: target, maximumBufferBytes: 1 << 30)
            let bounded = try PagedKVSegmentLayout(
                pageBytes: pageBytes, targetBytes: target, maximumBufferBytes: 1 << 30,
                tailPolicy: .boundedQuantum)
            let maximum = bounded.maximumUsablePages
            let quantum = bounded.tailQuantumPages
            #expect(maximum == 1_024 && quantum == 16)

            for physicalPages in [2, 3, 15, 16, 17, 64, 1_024, 1_025, 1_026, 1_100, 2_049, 3_000] {
                for layout in [legacy, bounded] {
                    let eager = try PagedKVSegmentLayout(
                        pageCount: physicalPages, pageBytes: pageBytes, targetBytes: target,
                        maximumBufferBytes: 1 << 30,
                        tailPolicy: layout.segmentTailPolicy)
                    #expect(
                        eager.usablePageCount
                            == layout.usablePages(fittingPhysicalPages: physicalPages),
                        "pages \(physicalPages) \(layout.segmentTailPolicy)")
                    #expect(eager.pageCount <= physicalPages)
                    #expect(eager.usablePages(fittingPhysicalPages: physicalPages) <= physicalPages)
                }
            }

            let demands = [
                1, 7, 16, 17, 64, 512, maximum, maximum + 1, maximum + quantum,
                maximum + quantum + 1, 2 * maximum, 2 * maximum + 1, 3 * maximum + 37,
                4 * maximum + 1, 4 * maximum + 16, 4 * maximum + 1_014,
            ]
            for demand in demands {
                let old = try legacy.adding(usablePages: demand, excluding: [])
                let new = try bounded.adding(usablePages: demand, excluding: [])
                #expect(new.layout.physicalBytes == new.layout.pageCount * pageBytes)
                #expect(
                    new.layout.physicalBytes(addingUsablePages: demand) == new.layout.physicalBytes)
                #expect(
                    old.layout.physicalBytes(addingUsablePages: demand) == old.layout.physicalBytes)
                let allocated = try new.segmentIDs.reduce(0) {
                    $0 + (try new.layout.allocationBytes(forSegment: $1))
                }
                #expect(new.layout.allocationBytes(addingUsablePages: demand) == allocated)
                let usable = new.segmentIDs.reduce(0) {
                    $0 + new.layout.range($1).count - 1
                }
                #expect(usable >= demand)
                if demand <= maximum {
                    #expect(usable == demand)
                } else {
                    #expect(usable < demand + quantum)
                    let slack = quantum == 0 ? 0 : quantum - 1
                    #expect(
                        new.layout.physicalBytes <= old.layout.physicalBytes + slack * pageBytes,
                        "demand \(demand) peak overhead")
                }
            }

            var growing = bounded
            let cycle = [maximum + 1, 2 * maximum + 17, 16, maximum + quantum, 1, 3 * maximum + 1]
            var warmedPageCount: Int?
            for _ in 0 ..< 8 {
                for demand in cycle {
                    let before = growing
                    let planned = try growing.adding(usablePages: demand, excluding: [])
                    let usable = planned.segmentIDs.reduce(0) {
                        $0 + planned.layout.range($1).count - 1
                    }
                    #expect(usable >= demand && usable < demand + quantum)
                    if warmedPageCount != nil {
                        #expect(planned.layout.pageCount == before.pageCount)
                        #expect(
                            planned.segmentIDs.allSatisfy { $0 < before.segmentCount },
                            "demand \(demand) reused a retired class")
                    }
                    growing = planned.layout
                }
                if let warmed = warmedPageCount {
                    #expect(growing.pageCount == warmed)
                } else {
                    warmedPageCount = growing.pageCount
                }
            }
            let expectedWarmPages =
                3 * (maximum + 1) + (quantum + 1) + (2 * quantum + 1) + (1 + 1)
            #expect(warmedPageCount == expectedWarmPages)
            #expect(growing.segmentCount == 6)
            var config = PagedKVPoolConfig(
                capacityBytes: 1 << 20, maxBufferLength: 1 << 20,
                segmentSizeBytes: 1 << 20)
            #expect(config.segmentTailPolicy == .powerOfTwo)
            config.segmentTailPolicy = .boundedQuantum
            #expect(config.segmentTailPolicy == .boundedQuantum)
        }

        @Test func checkpointImportRejectsMismatchedTailPolicyAndAcceptsMatchingEmptyStaging()
            throws
        {
            try Device.withDefaultDevice(.cpu) {
                let key = PagedKVGroupKey(kvHeads: 2, headDim: 64, dtype: .float16)
                let pageSize = 16
                let pageBytes = try key.bytesPerToken() * pageSize
                let target = 1_025 * pageBytes
                let legacy = try PagedKVSegmentLayout(
                    pageBytes: pageBytes, targetBytes: target, maximumBufferBytes: 1 << 30)
                let bounded = try PagedKVSegmentLayout(
                    pageBytes: pageBytes, targetBytes: target, maximumBufferBytes: 1 << 30,
                    tailPolicy: .boundedQuantum)
                let legacyGroup = PagedKVGroup(
                    key: key, pageCount: 0, pageSize: pageSize, dtype: .float16,
                    segmentLayout: legacy)
                let boundedGroup = PagedKVGroup(
                    key: key, pageCount: 0, pageSize: pageSize, dtype: .float16,
                    segmentLayout: bounded)
                let legacySource = CBv2PagedCheckpointStorage.Group(
                    layout: legacy, segments: [:], pages: [])
                let boundedSource = CBv2PagedCheckpointStorage.Group(
                    layout: bounded, segments: [:], pages: [])
                #expect(throws: CBv2CompleteCheckpointError.incompatibleCheckpoint) {
                    _ = try legacyGroup.planImport(boundedSource, additionalReservedPages: 0)
                }
                #expect(throws: CBv2CompleteCheckpointError.incompatibleCheckpoint) {
                    _ = try boundedGroup.planImport(legacySource, additionalReservedPages: 0)
                }
                let legacyPlan = try legacyGroup.planImport(
                    legacySource, additionalReservedPages: 0)
                #expect(legacyPlan.importedIDs.isEmpty)
                #expect(legacyPlan.layout.segmentTailPolicy == .powerOfTwo)
                let boundedPlan = try boundedGroup.planImport(
                    boundedSource, additionalReservedPages: 0)
                #expect(boundedPlan.importedIDs.isEmpty)
                #expect(boundedPlan.layout.segmentTailPolicy == .boundedQuantum)
                #expect(boundedPlan.layout.tailQuantumPages == 16)
            }
        }
    }
}

/// Part dispatches per decode step over one trace.
private struct DispatchSummary {
    let name: String
    /// Largest count before the first row retired.
    let fresh: Int
    /// Counts sampled after the first row retired.
    let afterRetirement: [Int]

    var mean: Double { Double(afterRetirement.reduce(0, +)) / Double(afterRetirement.count) }
    var maximum: Int { afterRetirement.max() ?? 0 }

    /// One bucket per layer is the fresh pool's count. A busy run may cost
    /// a few more buckets, never one per partition.
    func expectBounded(layers: Int) {
        let report =
            "\(name): fresh \(fresh), after the first retirement mean "
            + String(format: "%.1f", mean) + ", max \(maximum) part dispatches per step"
        print(report)
        #expect(fresh == layers, "\(report)")
        #expect(!afterRetirement.isEmpty, "\(report)")
        #expect(mean <= 1.5 * Double(layers), "\(report)")
        #expect(maximum <= 3 * layers, "\(report)")
    }
}

private struct Trace {
    let layers: Int
    let pageBytes: Int
    let concurrency: Int
    let rows: Int
    let sampleEvery: Int
    let prompt: (inout SplitMix64) -> Int
    let output: (inout SplitMix64) -> Int
    let maxTokens: (inout SplitMix64) -> Int

    static let pageSize = 16
    static let prefillChunk = 512

    private struct Row {
        let prompt: Int
        let output: Int
        let reservedPages: Int
        var length = 0
        var tables: [[Int32]]
    }

    func run(seed: UInt64 = 1) throws -> DispatchSummary {
        var random = SplitMix64(seed: seed)
        var pool = try TracePool(pageBytes: pageBytes)
        var live: [Row] = []
        var started = 0
        var retired = 0
        var fresh = 0
        var afterRetirement: [Int] = []

        func pages(_ tokens: Int) -> Int { (tokens + Self.pageSize - 1) / Self.pageSize }

        func admit() throws {
            let maxTokens = maxTokens(&random)
            let prompt = prompt(&random)
            var row = Row(
                prompt: prompt, output: min(output(&random), maxTokens),
                reservedPages: pages(prompt + maxTokens),
                tables: Array(repeating: [], count: layers))
            started += 1
            try pool.reserve(row.reservedPages * layers)
            var done = 0
            while done < row.prompt {
                let chunk = min(Self.prefillChunk, row.prompt - done)
                for layer in 0 ..< layers {
                    while row.tables[layer].count < pages(done + chunk) {
                        row.tables[layer].append(pool.allocate(after: row.tables[layer].last))
                    }
                }
                done += chunk
            }
            row.length = row.prompt
            live.append(row)
        }

        for _ in 0 ..< concurrency { try admit() }
        var step = 0
        while !live.isEmpty {
            step += 1
            var index = 0
            while index < live.count {
                if live[index].length % Self.pageSize == 0 {
                    for layer in 0 ..< layers {
                        live[index].tables[layer].append(
                            pool.allocate(after: live[index].tables[layer].last))
                    }
                }
                live[index].length += 1
                if live[index].length >= live[index].prompt + live[index].output {
                    let row = live.remove(at: index)
                    for table in row.tables { pool.release(table.reversed()) }
                    pool.unreserve(row.reservedPages * layers)
                    retired += 1
                    if started < rows { try admit() }
                } else {
                    index += 1
                }
            }
            if step == 1 || step % sampleEvery == 0, !live.isEmpty {
                let count = dispatches(live, layout: pool.layout)
                if retired == 0 { fresh = max(fresh, count) } else { afterRetirement.append(count) }
            }
        }
        return DispatchSummary(
            name:
                "\(layers) layers, \(pageBytes >> 10) KiB pages, c = \(concurrency), \(rows) rows",
            fresh: fresh, afterRetirement: afterRetirement)
    }

    private func dispatches(_ rows: [Row], layout: PagedKVSegmentLayout) -> Int {
        (0 ..< layers).reduce(0) { total, layer in
            let planned = rows.map { row in
                let table = row.tables[layer]
                let last = row.length - 1
                return PagedSegmentDispatchPlan.Row(
                    pages: table,
                    info: PagedAttentionKernel.SeqInfoRow(
                        attendStart: 0, attendLength: row.length, tableLength: table.count,
                        writePage: table[last / Self.pageSize], writeSlot: last % Self.pageSize))
            }
            return total
                + PagedSegmentDispatchPlan(
                    rows: planned, layout: layout, pageSize: Self.pageSize,
                    partitionTokens: PagedAttentionKernel.partitionTokens, hasWrite: true
                ).buckets.count
        }
    }
}

/// The page bookkeeping of one segmented `PagedKVGroup`, without storage.
private struct TracePool {
    private(set) var layout: PagedKVSegmentLayout
    private var free: PagedKVFreePages
    private var committed: [Int: Range<Int>] = [:]
    private var heldBySegment: [Int: Int] = [:]
    private var reserved = 0

    init(pageBytes: Int) throws {
        layout = try PagedKVSegmentLayout(
            pageBytes: pageBytes, targetBytes: PagedKVSegmentLayout.defaultTargetBytes,
            maximumBufferBytes: 1 << 40)
        free = PagedKVFreePages(layout: layout)
    }

    private var committedUsable: Int { committed.values.reduce(0) { $0 + $1.count - 1 } }

    mutating func reserve(_ pages: Int) throws {
        reserved += pages
        let missing = reserved - committedUsable
        guard missing > 0 else { return }
        let grown = try layout.adding(usablePages: missing, excluding: Set(committed.keys))
        free.extend(to: grown.layout)
        layout = grown.layout
        for index in grown.segmentIDs {
            committed[index] = layout.range(index)
            free.addFresh(layout.range(index).dropFirst().lazy.map { Int32($0) })
        }
    }

    mutating func unreserve(_ pages: Int) {
        reserved -= pages
        var remaining = committedUsable
        for index in committed.keys.sorted(by: >) {
            let range = committed[index]!
            guard remaining - (range.count - 1) >= reserved, heldBySegment[index, default: 0] == 0
            else { continue }
            for page in range.dropFirst() { free.remove(Int32(page)) }
            committed.removeValue(forKey: index)
            remaining -= range.count - 1
        }
    }

    mutating func allocate(after hint: Int32?) -> Int32 {
        let page = free.next(after: hint)!
        free.remove(page)
        heldBySegment[layout.segmentIndex(page: page), default: 0] += 1
        return page
    }

    mutating func release(_ pages: some Sequence<Int32>) {
        let pages = Array(pages)
        for page in pages { heldBySegment[layout.segmentIndex(page: page)]! -= 1 }
        free.addReleased(uncached: pages, cached: [])
    }
}

/// Seeded generator, so the trace is the same on every run.
private struct SplitMix64 {
    private var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// Uniform in (0, 1).
    mutating func unit() -> Double { (Double(next() >> 11) + 0.5) / Double(1 << 53) }

    mutating func integer(_ range: ClosedRange<Int>) -> Int {
        range.lowerBound + Int(next() % UInt64(range.count))
    }

    mutating func logNormal(median: Double, sigma: Double, in range: ClosedRange<Int>) -> Int {
        let normal = (-2 * log(unit())).squareRoot() * cos(2 * Double.pi * unit())
        let value = Int(median * exp(sigma * normal))
        return min(range.upperBound, max(range.lowerBound, value))
    }
}
