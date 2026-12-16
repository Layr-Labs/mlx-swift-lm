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

private func runSelfTest() throws -> Int {
    var checks = 0
    func check(_ condition: Bool, _ name: String) throws {
        checks += 1
        try require(condition, name)
    }

    let mib: UInt64 = 1 << 20
    var model = CBv2AllocatorGraphMemoryModel(cacheLimitBytes: 100)
    model.allocate(60, category: .weights)
    model.allocate(40, category: .scratch)
    try check(model.activeBytes == 100 && model.cacheBytes == 0, "model.initialActive")
    try check(model.peakActiveBytes == 100 && model.peakTotalBytes == 100, "model.initialPeak")
    try check(try model.release(40, category: .scratch) == 40, "model.releaseAdmitted")
    try check(model.activeBytes == 60 && model.cacheBytes == 40, "model.freedToCache")
    model.allocate(50, category: .graphRoot)
    try check(model.peakActiveBytes == 110 && model.peakTotalBytes == 150, "model.peakGrows")
    try check(try model.release(50, category: .graphRoot) == 50, "model.graphRelease")
    try check(try model.release(60, category: .weights) == 10, "model.cacheCapAdmitsPartial")
    try check(model.activeBytes == 0 && model.cacheBytes == 100, "model.cacheCapped")
    try check(model.clearCache() == 100 && model.cacheBytes == 0, "model.clearCache")
    model.allocate(80, category: .kv)
    try check(try model.release(80, category: .kv) == 80, "model.kvRelease")
    try check(model.setCacheLimit(20) == 60 && model.cacheBytes == 20, "model.shrinkLimit")
    try check(model.setCacheLimit(200) == 0 && model.cacheBytes == 20, "model.growLimit")
    do {
        model.allocate(10, category: .scratch)
        _ = try model.release(11, category: .scratch)
        try check(false, "model.underflowThrows")
    } catch let error as CBv2AllocatorGraphMemoryModel.ModelError {
        try check(
            error == .underflow(category: .scratch, requested: 11, available: 10), "model.underflow"
        )
    }

    var good = model.snapshot(label: "good")
    good.categories?.graphRootBytes = 32
    good.activeBytes = good.categories?.totalBytes ?? 0
    try check(CBv2AllocatorGraphMemoryVerifier.activeConserved(good).passed, "verifier.acceptsGood")
    try check(
        !CBv2AllocatorGraphMemoryVerifier.noGraphRootsAtIdle(good).passed,
        "verifier.rejectsGraphRoot")
    var bad = good
    bad.activeBytes += 1
    try check(
        !CBv2AllocatorGraphMemoryVerifier.activeConserved(bad).passed,
        "verifier.rejectsActiveMismatch")
    var over = good
    over.cacheBytes = over.cacheLimitBytes + 1
    try check(
        !CBv2AllocatorGraphMemoryVerifier.cacheWithinLimit(over).passed,
        "verifier.rejectsCacheOverLimit")
    var before = good
    before.cacheBytes = 40
    before.categories = .init(weightsBytes: 0, kvBytes: 0, graphRootBytes: 0, scratchBytes: 0)
    before.activeBytes = 0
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

    var tampered = receipt
    tampered.schema = "darkbloom.cbv2.allocator-graph-memory-proof.v0"
    let tamperedData = try JSONEncoder().encode(tampered)
    do {
        _ = try CBv2AllocatorGraphMemoryReceipt.decode(tamperedData)
        try check(false, "receipt.rejectsSchema")
    } catch CBv2AllocatorGraphMemoryReceipt.ReceiptError.unsupportedSchema {
        try check(true, "receipt.rejectsSchema")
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
        guard index < arguments.count else { usage() }
        outputPath = arguments[index]
    case "--verify":
        index += 1
        guard index < arguments.count else { usage() }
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
