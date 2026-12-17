import Foundation

private enum SelfTestError: Error, CustomStringConvertible {
    case failed(String)

    var description: String {
        switch self {
        case .failed(let name): return "self-test failed: \(name)"
        }
    }
}

private func require(_ condition: Bool, _ name: String) throws {
    if !condition { throw SelfTestError.failed(name) }
}

private func rejected(_ receipt: CBv2AllocatorGraphMemoryReceipt) -> Bool {
    do {
        let data = try receipt.jsonData()
        _ = try CBv2AllocatorGraphMemoryReceipt.decode(data)
        return false
    } catch {
        return true
    }
}

private func rejectedData(_ data: Data) -> Bool {
    do {
        _ = try CBv2AllocatorGraphMemoryReceipt.decode(data)
        return false
    } catch {
        return true
    }
}

private func liveFixtureSamples() -> [CBv2AllocatorMemorySample] {
    let mib: UInt64 = 1 << 20
    let limit = 1024 * mib
    let active = 100 * mib
    let peak = 180 * mib
    func sample(_ label: String, active: UInt64, cache: UInt64, peakActive: UInt64)
        -> CBv2AllocatorMemorySample
    {
        .init(
            label: label, activeBytes: active, cacheBytes: cache, peakActiveBytes: peakActive,
            cacheLimitBytes: limit)
    }
    return [
        sample("baseline", active: active, cache: 0, peakActive: active),
        sample("afterFirstRequest", active: active, cache: 0, peakActive: 120 * mib),
        sample("afterRequest91", active: active, cache: 0, peakActive: 120 * mib),
        sample("afterRequest92", active: active, cache: 0, peakActive: 120 * mib),
        sample("afterRequest93", active: active, cache: 0, peakActive: 120 * mib),
        sample("beforeClear", active: active, cache: 64 * mib, peakActive: peak),
        sample("afterClear", active: active, cache: 8 * mib, peakActive: peak),
        sample("afterClearRequest", active: active, cache: 0, peakActive: peak),
        sample("beforeGraphProbe", active: active, cache: 0, peakActive: peak),
        sample("duringGraphProbe", active: 120 * mib, cache: 0, peakActive: peak),
        sample("afterGraphScope", active: 102 * mib, cache: 16 * mib, peakActive: peak),
        sample("afterGraphClear", active: 102 * mib, cache: 0, peakActive: peak),
    ]
}

private func runSelfTest() throws -> Int {
    var checks = 0
    func check(_ condition: Bool, _ name: String) throws {
        checks += 1
        try require(condition, name)
    }

    let mib: UInt64 = 1 << 20
    var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 100)
    try model.allocate(60, category: .weights)
    try model.allocate(40, category: .scratch)
    try check(model.activeBytes == 100 && model.cacheBytes == 0, "model.initialActive")
    try check(model.peakActiveBytes == 100 && model.peakTotalBytes == 100, "model.initialPeak")
    try check(try model.release(40, category: .scratch) == 40, "model.releaseAdmitted")
    try check(model.activeBytes == 60 && model.cacheBytes == 40, "model.freedToCache")
    try model.allocate(50, category: .graphRoot)
    try check(model.peakActiveBytes == 110 && model.peakTotalBytes == 150, "model.peakGrows")
    try check(try model.release(50, category: .graphRoot) == 50, "model.graphRelease")
    try check(try model.release(60, category: .weights) == 10, "model.cacheCapAdmitsPartial")
    try check(model.activeBytes == 0 && model.cacheBytes == 100, "model.cacheCapped")
    try check(model.clearCache() == 100 && model.cacheBytes == 0, "model.clearCache")
    try model.allocate(80, category: .kv)
    try check(try model.release(80, category: .kv) == 80, "model.kvRelease")
    try check(try model.setCacheLimit(20) == 60 && model.cacheBytes == 20, "model.shrinkLimit")
    try check(try model.setCacheLimit(200) == 0 && model.cacheBytes == 20, "model.growLimit")
    do {
        try model.allocate(10, category: .scratch)
        _ = try model.release(11, category: .scratch)
        try check(false, "model.underflowThrows")
    } catch let error as CBv2AllocatorGraphMemoryError {
        try check(
            error == .underflow(category: .scratch, requested: 11, available: 10),
            "model.underflow")
    }
    var overflowModel = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 0)
    do {
        try overflowModel.allocate(
            CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes + 1, category: .weights)
        try check(false, "model.rejectsImplausibleAllocation")
    } catch let error as CBv2AllocatorGraphMemoryError {
        try check(
            { if case .implausibleBytes = error { return true } else { return false } }(),
            "model.implausibleAllocation")
    }
    do {
        try overflowModel.allocate(
            CBv2AllocatorGraphMemoryLimits.maximumPlausibleBytes, category: .weights)
        try overflowModel.allocate(1, category: .scratch)
        try check(false, "model.rejectsActiveOverflow")
    } catch let error as CBv2AllocatorGraphMemoryError {
        try check(
            { if case .implausibleBytes = error { return true } else { return false } }(),
            "model.activeOverflow")
    }

    var good = model.snapshot(label: "good")
    good.categories?.graphRootBytes = 32
    good.activeBytes = (try? good.categories?.checkedTotalBytes()) ?? .max
    try check(CBv2AllocatorGraphMemoryVerifier.activeConserved(good).passed, "verifier.acceptsGood")
    try check(
        CBv2AllocatorGraphMemoryVerifier.sampleBounds(good).passed, "verifier.acceptsGoodBounds")
    try check(
        !CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(good).passed,
        "verifier.rejectsGraphRoot")
    var bad = good
    bad.activeBytes += 1
    try check(
        !CBv2AllocatorGraphMemoryVerifier.activeConserved(bad).passed,
        "verifier.rejectsActiveMismatch")
    var overflowSample = good
    overflowSample.categories = .init(
        weightsBytes: UInt64.max, kvBytes: 1, graphRootBytes: 0, scratchBytes: 0)
    overflowSample.activeBytes = 0
    try check(
        !CBv2AllocatorGraphMemoryVerifier.activeConserved(overflowSample).passed,
        "verifier.rejectsCategoryOverflow")
    try check(
        !CBv2AllocatorGraphMemoryVerifier.sampleBounds(overflowSample).passed,
        "verifier.rejectsOverflowBounds")
    var over = good
    over.cacheBytes = over.cacheLimitBytes + 1
    try check(
        !CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(over).passed,
        "verifier.rejectsCacheOverLimit")
    var peakBad = good
    peakBad.peakActiveBytes = peakBad.activeBytes - 1
    try check(
        !CBv2AllocatorGraphMemoryVerifier.sampleBounds(peakBad).passed,
        "verifier.rejectsPeakBelowActive")
    let before = CBv2AllocatorMemorySample(
        label: "before", activeBytes: 0, cacheBytes: 40, peakActiveBytes: 40, cacheLimitBytes: 100)
    var after = before
    after.activeBytes = 1
    try check(
        !CBv2AllocatorGraphMemoryVerifier.clearCachePreservesActive(before: before, after: after)
            .passed, "verifier.rejectsActiveChange")
    after = before
    after.cacheBytes = 39
    try check(
        CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
            before: before, after: after, minimumReclaimedBytes: 1
        ).passed, "verifier.acceptsReclaim")
    try check(
        !CBv2AllocatorGraphMemoryVerifier.clearCacheReclaims(
            before: before, after: after, minimumReclaimedBytes: 2
        ).passed, "verifier.rejectsShortReclaim")
    var noCategories = good
    noCategories.categories = nil
    try check(
        !CBv2AllocatorGraphMemoryVerifier.activeConserved(noCategories).passed,
        "verifier.rejectsNoCategories")
    try check(
        !CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(noCategories).passed,
        "verifier.rejectsNoCategoryGraphRoots")
    var first = good
    first.activeBytes = 100
    var last = good
    last.activeBytes = 110
    try check(
        !CBv2AllocatorGraphMemoryVerifier.activeBoundedAcrossRequests(
            first: first, last: last, toleranceBytes: 9
        ).passed, "verifier.rejectsGrowth")
    try check(
        CBv2AllocatorGraphMemoryVerifier.activeBoundedAcrossRequests(
            first: first, last: last, toleranceBytes: 10
        ).passed, "verifier.acceptsBoundedGrowth")

    let receipt = try CBv2AllocatorGraphMemoryProof.standardReceipt()
    try check(receipt.passed && receipt.failedChecks.isEmpty, "receipt.passes")
    try check(receipt.schema == CBv2AllocatorGraphMemoryReceipt.schema, "receipt.schema")
    try check(receipt.scenarios.count == 5, "receipt.scenarioCount")
    let data = try receipt.jsonData()
    let second = try receipt.jsonData()
    try check(data == second, "receipt.deterministicJSON")
    try check(try CBv2AllocatorGraphMemoryReceipt.decode(data) == receipt, "receipt.roundTrip")
    let json = try JSONSerialization.jsonObject(with: data) as? [String: Any]
    try check(json?["passed"] as? Bool == true, "receipt.encodesPassed")
    let scenarios = json?["scenarios"] as? [[String: Any]]
    try check(
        scenarios?.allSatisfy { $0["passed"] as? Bool == true } == true,
        "receipt.encodesScenarioPassed")
    let trim = scenarios?.first {
        $0["name"] as? String == "idle_cache_trim_reclaims_only_freed_buffers"
    }
    let measurements = trim?["measurements"] as? [String: UInt64]
    try check(measurements?["reclaimedBytes"] == 96 * mib, "receipt.trimReclaimNumber")
    try check(measurements?["idleActiveBytes"] == 512 * mib, "receipt.trimActiveNumber")

    var failedReceipt = receipt
    failedReceipt.scenarios[0].checks.append(
        .init(name: "injected.failure", passed: false, detail: "self-test"))
    try check(
        !failedReceipt.passed && failedReceipt.failedChecks.count == 1, "receipt.reportsFailure")

    var tamperedSchema = receipt
    tamperedSchema.schema = "darkbloom.cbv2.allocator-graph-memory-proof.v0"
    try check(rejected(tamperedSchema), "receipt.rejectsSchema")
    var tamperedMeasurement = receipt
    tamperedMeasurement.scenarios[0].measurements["reclaimedBytes"] = 1
    try check(rejected(tamperedMeasurement), "receipt.rejectsTamperedMeasurement")
    var tamperedSample = receipt
    tamperedSample.scenarios[0].samples[0].activeBytes = 0
    try check(rejected(tamperedSample), "receipt.rejectsTamperedSample")
    var tamperedCheck = receipt
    tamperedCheck.scenarios[0].checks[0].detail = "injected"
    try check(rejected(tamperedCheck), "receipt.rejectsTamperedCheckDetail")
    var dropped = receipt
    dropped.scenarios = [dropped.scenarios[0]]
    try check(rejected(dropped), "receipt.rejectsDroppedScenarios")
    var duplicated = receipt
    duplicated.scenarios += duplicated.scenarios
    try check(rejected(duplicated), "receipt.rejectsDuplicateScenarios")
    var forgedGPU = receipt
    forgedGPU.provenance = CBv2AllocatorGraphMemoryProof.gpuLaneProvenance
    for index in forgedGPU.scenarios.indices {
        forgedGPU.scenarios[index].provenance = CBv2AllocatorGraphMemoryProof.gpuLaneProvenance
    }
    try check(rejected(forgedGPU), "receipt.rejectsForgedGPUProvenance")
    var forgedOneGPU = receipt
    forgedOneGPU.provenance = CBv2AllocatorGraphMemoryProof.gpuLaneProvenance
    forgedOneGPU.scenarios = [forgedOneGPU.scenarios[0]]
    forgedOneGPU.scenarios[0].provenance = CBv2AllocatorGraphMemoryProof.gpuLaneProvenance
    try check(rejected(forgedOneGPU), "receipt.rejectsForgedSingleScenarioGPU")
    let fabricated = CBv2AllocatorGraphMemoryReceipt(
        provenance: CBv2AllocatorGraphMemoryProof.gpuLaneProvenance,
        scenarios: [
            .init(
                name: "forged", provenance: CBv2AllocatorGraphMemoryProof.gpuLaneProvenance,
                summary: "made up", samples: [],
                checks: [.init(name: "forged.check", passed: true, detail: "made up")])
        ])
    try check(rejected(fabricated), "receipt.rejectsFabricatedMinimal")
    var absurd = receipt
    absurd.scenarios[0].samples[0].activeBytes = UInt64.max
    absurd.scenarios[0].samples[0].cacheLimitBytes = UInt64.max
    try check(rejected(absurd), "receipt.rejectsAbsurdUInt64")
    let withPassedFalseData: Data = {
        guard var object = json,
            let scenarios = object["scenarios"]
        else { return Data() }
        object["passed"] = false
        object["scenarios"] = scenarios
        return (try? JSONSerialization.data(withJSONObject: object)) ?? Data()
    }()
    do {
        _ = try CBv2AllocatorGraphMemoryReceipt.decode(withPassedFalseData)
        try check(false, "receipt.rejectsEncodedPassedFalse")
    } catch CBv2AllocatorGraphMemoryReceiptError.inconsistentPassed {
        try check(true, "receipt.rejectsEncodedPassedFalse")
    }

    let liveSamples = liveFixtureSamples()
    let liveReceipt = try CBv2AllocatorGraphMemoryLiveProof.makeReceipt(
        samples: liveSamples, tokenDigests: (first: 42, last: 42, afterClear: 42))
    try check(liveReceipt.passed, "liveReceipt.passes")
    let liveData = try liveReceipt.jsonData()
    try check(
        try CBv2AllocatorGraphMemoryReceipt.decode(liveData) == liveReceipt,
        "liveReceipt.roundTrip")
    var tamperedLiveSample = liveReceipt
    tamperedLiveSample.scenarios[0].samples[5].cacheBytes = 32 * mib
    try check(rejected(tamperedLiveSample), "liveReceipt.rejectsRebuildMismatch")
    var tamperedLiveMeasurement = liveReceipt
    tamperedLiveMeasurement.scenarios[0].measurements["beforeClearCacheBytes"] = 64 * mib + 1
    try check(rejected(tamperedLiveMeasurement), "liveReceipt.rejectsMeasurementTamper")
    var tamperedLiveDigest = liveReceipt
    tamperedLiveDigest.scenarios[0].measurements["tokenDigestLast"] = 43
    try check(rejected(tamperedLiveDigest), "liveReceipt.rejectsDigestMismatch")
    var tamperedLiveProvenance = liveReceipt
    tamperedLiveProvenance.provenance = CBv2AllocatorGraphMemoryProof.deterministicProvenance
    try check(rejected(tamperedLiveProvenance), "liveReceipt.rejectsWrongProvenance")
    var badLiveSample = liveSamples
    badLiveSample[5].cacheBytes = badLiveSample[5].cacheLimitBytes + 1
    do {
        _ = try CBv2AllocatorGraphMemoryLiveProof.makeReceipt(
            samples: badLiveSample, tokenDigests: (first: 1, last: 1, afterClear: 1))
        try check(false, "liveReceipt.rejectsCacheOverLimit")
    } catch {
        try check(true, "liveReceipt.rejectsCacheOverLimit")
    }
    var absurdLiveSample = liveSamples
    absurdLiveSample[0].activeBytes = UInt64.max
    do {
        _ = try CBv2AllocatorGraphMemoryLiveProof.makeReceipt(
            samples: absurdLiveSample, tokenDigests: (first: 1, last: 1, afterClear: 1))
        try check(false, "liveReceipt.rejectsAbsurdSample")
    } catch {
        try check(true, "liveReceipt.rejectsAbsurdSample")
    }
    for index in [2, 3] {
        var activeTamper = liveReceipt
        activeTamper.scenarios[0].samples[index].activeBytes = 1 << 40
        activeTamper.scenarios[0].samples[index].peakActiveBytes = 1 << 40
        try check(rejected(activeTamper), "liveReceipt.rejectsSample\(index)Active1TiB")
        var peakTamper = liveReceipt
        peakTamper.scenarios[0].samples[index].peakActiveBytes = 1 << 46
        try check(rejected(peakTamper), "liveReceipt.rejectsSample\(index)Peak64TiB")
    }
    var baselinePeak = liveReceipt
    baselinePeak.scenarios[0].samples[0].peakActiveBytes = 1 << 46
    try check(rejected(baselinePeak), "liveReceipt.rejectsBaselinePeak64TiB")
    var limitTamper = liveReceipt
    limitTamper.scenarios[0].samples[2].cacheLimitBytes = 512 * mib
    try check(rejected(limitTamper), "liveReceipt.rejectsCacheLimitTamper")
    var cacheTamper = liveReceipt
    cacheTamper.scenarios[0].samples[2].cacheBytes = 1
    try check(rejected(cacheTamper), "liveReceipt.rejectsCacheTamper")
    var shapeObject =
        try JSONSerialization.jsonObject(with: try receipt.jsonData()) as? [String: Any] ?? [:]
    shapeObject["followed_by"] = "not canonical extra key"
    if let shapeData = try? JSONSerialization.data(withJSONObject: shapeObject) {
        try check(rejectedData(shapeData), "receipt.rejectsUnknownJSONKey")
    }
    var omittedObject =
        try JSONSerialization.jsonObject(with: try receipt.jsonData()) as? [String: Any] ?? [:]
    omittedObject.removeValue(forKey: "passed")
    if let omittedData = try? JSONSerialization.data(withJSONObject: omittedObject) {
        try check(rejectedData(omittedData), "receipt.rejectsOmittedPassed")
    }
    return checks
}

private func usage() -> Never {
    let text = """
        usage: allocator-graph-memory-proof [--output <receipt.json>]
               allocator-graph-memory-proof --verify <receipt.json>
        """
    FileHandle.standardError.write(Data((text + "\n").utf8))
    exit(64)
}

var outputPath: String?
var verifyPath: String?
var arguments = Array(CommandLine.arguments.dropFirst())
var index = 0
while index < arguments.count {
    switch arguments[index] {
    case "--output":
        index += 1
        guard index < arguments.count, !arguments[index].isEmpty, !arguments[index].hasPrefix("--")
        else { usage() }
        outputPath = arguments[index]
    case "--verify":
        index += 1
        guard index < arguments.count, !arguments[index].isEmpty, !arguments[index].hasPrefix("--")
        else { usage() }
        verifyPath = arguments[index]
    case "--help", "-h":
        print("Deterministic CBv2 allocator cache/graph memory proof harness")
        print("  --output <path>   write the deterministic model receipt JSON")
        print("  --verify <path>   validate a receipt JSON (including a GPU-lane receipt)")
        exit(0)
    default:
        usage()
    }
    index += 1
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data(("error: " + message + "\n").utf8))
    exit(1)
}

do {
    let selfTestChecks = try runSelfTest()
    FileHandle.standardError.write(Data("self-test checks=\(selfTestChecks) passed=true\n".utf8))
    if let verifyPath {
        let data = try Data(contentsOf: URL(fileURLWithPath: verifyPath))
        let receipt = try CBv2AllocatorGraphMemoryReceipt.decode(data)
        try receipt.validate()
        let checkCount = receipt.scenarios.map(\.checks.count).reduce(0, +)
        print(
            "verified schema=\(receipt.schema) provenance=\(receipt.provenance) scenarios=\(receipt.scenarios.count) checks=\(checkCount) passed=\(receipt.passed)"
        )
        if !receipt.passed {
            for failed in receipt.failedChecks { print("FAIL \(failed)") }
            exit(1)
        }
        exit(0)
    }

    let receipt = try CBv2AllocatorGraphMemoryProof.standardReceipt()
    let data = try receipt.jsonData()
    if let outputPath {
        let url = URL(fileURLWithPath: outputPath)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
        let checkCount = receipt.scenarios.map(\.checks.count).reduce(0, +)
        print(
            "wrote \(outputPath) provenance=\(receipt.provenance) scenarios=\(receipt.scenarios.count) checks=\(checkCount) passed=\(receipt.passed)"
        )
    } else {
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
    if !receipt.passed {
        for failed in receipt.failedChecks { print("FAIL \(failed)") }
        exit(1)
    }
} catch {
    fail("\(error)")
}
