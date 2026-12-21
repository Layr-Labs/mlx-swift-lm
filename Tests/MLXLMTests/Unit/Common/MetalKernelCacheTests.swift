import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

private final class LockedCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0

    func increment() {
        lock.lock()
        value += 1
        lock.unlock()
    }

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}

private final class LockedStrings: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [String] = []

    func append(_ value: String) {
        lock.lock()
        values.append(value)
        lock.unlock()
    }

    var snapshot: [String] {
        lock.lock()
        defer { lock.unlock() }
        return values
    }
}

private final class LockedInts: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Int]

    init(count: Int) {
        self.values = [Int](repeating: 0, count: count)
    }

    func set(_ index: Int, _ value: Int) {
        lock.lock()
        values[index] = value
        lock.unlock()
    }

    var snapshot: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return values
    }
}

private struct TestBuildError: Error, Equatable {
    let code: Int
}

extension UnitTests {

    @Suite("Metal kernel compile/warmup cache")
    struct MetalKernelCacheTests {

        private func identity(
            source: String = "kernel_body",
            header: String = "",
            name: String = "test_kernel",
            deviceKey: String = "Apple M5"
        ) -> MetalKernelIdentity {
            MetalKernelIdentity(
                name: name,
                inputNames: ["x"],
                outputNames: ["y"],
                source: source,
                header: header,
                deviceKey: deviceKey)
        }

        @Test func switchIsDefaultOffAndRequiresExplicitOnWord() {
            let key = MetalKernelCacheGate.environmentKey
            #expect(key == "DARKBLOOM_QWEN4_METAL_KERNEL_CACHE")
            #expect(!MetalKernelCacheGate.isRequested(environment: [:]))
            for off in ["0", "false", "no", "off", "", "  OFF ", "maybe", "2"] {
                #expect(
                    !MetalKernelCacheGate.isRequested(environment: [key: off]),
                    "\(off)")
            }
            for on in ["1", "true", "yes", "on", " TRUE ", "\ton\n"] {
                #expect(
                    MetalKernelCacheGate.isRequested(environment: [key: on]),
                    "\(on)")
            }
        }

        @Test func gateRequiresQualifiedModelTypeAndChip() {
            let key = MetalKernelCacheGate.environmentKey
            let on = [key: "1"]
            for modelType in ["qwen4_moe", "qwen4_moe_text"] {
                for gpu in [
                    "Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra",
                ] {
                    #expect(
                        MetalKernelCacheGate.applies(
                            modelType: modelType, gpu: gpu, environment: on))
                }
            }
            for modelType in ["qwen4_exp_text", "qwen4_exp", "gemma4_text", "qwen4_moe_text_x", ""]
            {
                #expect(
                    !MetalKernelCacheGate.applies(
                        modelType: modelType, gpu: "Apple M5 Max", environment: on),
                    "\(modelType)")
            }
            for gpu in ["Apple M3 Ultra", "Apple M4", "Apple M5 Max Extra", ""] {
                #expect(
                    !MetalKernelCacheGate.applies(
                        modelType: "qwen4_moe", gpu: gpu, environment: on),
                    "\(gpu)")
            }
            #expect(
                !MetalKernelCacheGate.applies(
                    modelType: "qwen4_moe", gpu: "Apple M5 Max", environment: [key: "0"]))
            #expect(
                !MetalKernelCacheGate.applies(
                    modelType: "qwen4_moe", gpu: "Apple M5 Max", environment: [:]))
        }

        @Test func depaddedScoreAndValueBanksHaveDistinctIdentities() {
            let qk = Qwen4ExpDecodePV.scoresIdentity(gqa: 8)
            let pv = Qwen4ExpDecodePV.valuesIdentity(gqa: 8)
            let compactQK = Qwen4ExpDecodePV.scoresIdentity(gqa: 8, depad: true)
            let compactPV = Qwen4ExpDecodePV.valuesIdentity(gqa: 8, depad: true)
            #expect(Set([qk, pv, compactQK, compactPV]).count == 4)
            #expect(qk.digest != compactQK.digest)
            #expect(pv.digest != compactPV.digest)
        }

        @Test func identitySeparatesSourceSignatureOptionsAndDevice() {
            let base = identity()
            #expect(base == identity())
            #expect(base.digest.first != 0 || base.digest.second != 0)
            #expect(base != identity(source: "other_body"))
            #expect(base != identity(header: "other_header"))
            #expect(base != identity(name: "other_name"))
            #expect(base != identity(deviceKey: "Apple M3 Ultra"))
            #expect(base.digest != MetalKernelSourceDigest(header: "", source: "other_body"))
            let changedOptions = MetalKernelIdentity(
                name: "test_kernel", inputNames: ["x"], outputNames: ["y"],
                source: "kernel_body", header: "", ensureRowContiguous: false,
                deviceKey: "Apple M5")
            #expect(base != changedOptions)
            let changedInputs = MetalKernelIdentity(
                name: "test_kernel", inputNames: ["z"], outputNames: ["y"],
                source: "kernel_body", header: "", deviceKey: "Apple M5")
            #expect(base != changedInputs)
            let changedMath = MetalKernelIdentity(
                name: "test_kernel", inputNames: ["x"], outputNames: ["y"],
                source: "kernel_body", header: "", mathMode: "relaxed",
                deviceKey: "Apple M5")
            #expect(base != changedMath)
            let changedAtomic = MetalKernelIdentity(
                name: "test_kernel", inputNames: ["x"], outputNames: ["y"],
                source: "kernel_body", header: "", atomicOutputs: true,
                deviceKey: "Apple M5")
            #expect(base != changedAtomic)
            let mutable = MetalKernelIdentity(
                name: "test_kernel", inputNames: ["x"], outputNames: ["y"],
                source: "kernel_body", header: "", mutableInputs: ["x"],
                deviceKey: "Apple M5")
            let fenced = MetalKernelIdentity(
                name: "test_kernel", inputNames: ["x"], outputNames: ["y"],
                source: "kernel_body", header: "", fencedInputs: ["x"],
                deviceKey: "Apple M5")
            #expect(mutable != fenced)
            let boundaryA = MetalKernelSourceDigest(header: "a", source: "bc")
            let boundaryB = MetalKernelSourceDigest(header: "ab", source: "c")
            #expect(boundaryA != boundaryB)
        }

        @Test func launchKeySeparatesTemplateGeometryOutputsAndOptions() {
            let kernel = identity()
            let base = MetalKernelLaunchKey(
                kernel: kernel,
                template: [
                    MetalKernelTemplateEntry(name: "T", value: .dtype("bfloat16")),
                    MetalKernelTemplateEntry(name: "BK", value: .int(64)),
                    MetalKernelTemplateEntry(name: "FLAG", value: .bool(true)),
                ],
                grid: [64, 2, 1], threadGroup: [32, 2, 1],
                outputShapes: [[1, 2, 16, 1024]], outputDTypes: ["float32"])
            #expect(
                base
                    == MetalKernelLaunchKey(
                        kernel: kernel,
                        template: [
                            MetalKernelTemplateEntry(name: "T", value: .dtype("bfloat16")),
                            MetalKernelTemplateEntry(name: "BK", value: .int(64)),
                            MetalKernelTemplateEntry(name: "FLAG", value: .bool(true)),
                        ],
                        grid: [64, 2, 1], threadGroup: [32, 2, 1],
                        outputShapes: [[1, 2, 16, 1024]], outputDTypes: ["float32"]))
            let reordered = MetalKernelLaunchKey(
                kernel: kernel,
                template: [
                    MetalKernelTemplateEntry(name: "BK", value: .int(64)),
                    MetalKernelTemplateEntry(name: "T", value: .dtype("bfloat16")),
                    MetalKernelTemplateEntry(name: "FLAG", value: .bool(true)),
                ],
                grid: [64, 2, 1], threadGroup: [32, 2, 1],
                outputShapes: [[1, 2, 16, 1024]], outputDTypes: ["float32"])
            #expect(base != reordered)
            let changedTemplate = MetalKernelLaunchKey(
                kernel: kernel,
                template: [
                    MetalKernelTemplateEntry(name: "T", value: .dtype("bfloat16")),
                    MetalKernelTemplateEntry(name: "BK", value: .int(32)),
                    MetalKernelTemplateEntry(name: "FLAG", value: .bool(true)),
                ],
                grid: [64, 2, 1], threadGroup: [32, 2, 1],
                outputShapes: [[1, 2, 16, 1024]], outputDTypes: ["float32"])
            #expect(base != changedTemplate)
            let changedGrid = MetalKernelLaunchKey(
                kernel: kernel,
                template: base.template, grid: [64, 2, 2], threadGroup: base.threadGroup,
                outputShapes: base.outputShapes, outputDTypes: base.outputDTypes)
            #expect(base != changedGrid)
            let changedThreads = MetalKernelLaunchKey(
                kernel: kernel,
                template: base.template, grid: base.grid, threadGroup: [32, 1, 1],
                outputShapes: base.outputShapes, outputDTypes: base.outputDTypes)
            #expect(base != changedThreads)
            let changedShapes = MetalKernelLaunchKey(
                kernel: kernel,
                template: base.template, grid: base.grid, threadGroup: base.threadGroup,
                outputShapes: [[1, 2, 16, 2048]], outputDTypes: base.outputDTypes)
            #expect(base != changedShapes)
            let changedDtypes = MetalKernelLaunchKey(
                kernel: kernel,
                template: base.template, grid: base.grid, threadGroup: base.threadGroup,
                outputShapes: base.outputShapes, outputDTypes: ["float16"])
            #expect(base != changedDtypes)
            let zero = MetalKernelLaunchKey(
                kernel: kernel, template: base.template, grid: base.grid,
                threadGroup: base.threadGroup, outputShapes: base.outputShapes,
                outputDTypes: base.outputDTypes, initValue: 0.0)
            let negativeZero = MetalKernelLaunchKey(
                kernel: kernel, template: base.template, grid: base.grid,
                threadGroup: base.threadGroup, outputShapes: base.outputShapes,
                outputDTypes: base.outputDTypes, initValue: -0.0)
            let noInit = MetalKernelLaunchKey(
                kernel: kernel, template: base.template, grid: base.grid,
                threadGroup: base.threadGroup, outputShapes: base.outputShapes,
                outputDTypes: base.outputDTypes)
            #expect(noInit != zero)
            #expect(zero != negativeZero)
            let verbose = MetalKernelLaunchKey(
                kernel: kernel, template: base.template, grid: base.grid,
                threadGroup: base.threadGroup, outputShapes: base.outputShapes,
                outputDTypes: base.outputDTypes, verbose: true)
            #expect(base != verbose)
        }

        @Test func cacheBuildsOnceThenHits() {
            let cache = MetalKernelCompileCache<String, Int>(capacity: 4)
            let builds = LockedCounter()
            let first = cache.value(for: "a") {
                builds.increment()
                return 11
            }
            let second = cache.value(for: "a") {
                builds.increment()
                return 22
            }
            #expect(first == 11)
            #expect(second == 11)
            #expect(builds.count == 1)
            #expect(cache.count == 1)
            #expect(cache.contains("a"))
            let stats = cache.statsSnapshot
            #expect(stats.misses == 1)
            #expect(stats.builds == 1)
            #expect(stats.hits == 1)
            #expect(stats.evictions == 0)
            #expect(stats.residentCount == 1)
            #expect(stats.peakResidentCount == 1)
            #expect(stats.totalBuildNanos > 0)
        }

        @Test func lruEvictsLeastRecentlyUsedAndBoundsGrowth() {
            let cache = MetalKernelCompileCache<String, Int>(capacity: 2)
            _ = cache.value(for: "a") { 1 }
            _ = cache.value(for: "b") { 2 }
            #expect(cache.value(for: "a") { 99 } == 1)
            let c = cache.value(for: "c") { 3 }
            #expect(c == 3)
            #expect(cache.contains("a"))
            #expect(!cache.contains("b"))
            #expect(cache.contains("c"))
            #expect(cache.count == 2)
            var stats = cache.statsSnapshot
            #expect(stats.evictions == 1)
            #expect(stats.residentCount == 2)
            #expect(stats.peakResidentCount == 2)
            #expect(stats.hits == 1)
            _ = cache.value(for: "d") { 4 }
            #expect(!cache.contains("a"))
            #expect(cache.contains("c"))
            #expect(cache.contains("d"))
            stats = cache.statsSnapshot
            #expect(stats.evictions == 2)
            #expect(stats.peakResidentCount == 2)
            cache.removeAll()
            #expect(cache.count == 0)
            #expect(cache.statsSnapshot.residentCount == 0)
            #expect(cache.value(for: "e") { 5 } == 5)
            #expect(cache.count == 1)
        }

        @Test func unrelatedKeysBuildIndependently() {
            let cache = MetalKernelCompileCache<MetalKernelIdentity, Int>(capacity: 4)
            let builds = LockedCounter()
            let a = cache.value(for: identity(source: "a")) {
                builds.increment()
                return 1
            }
            let b = cache.value(for: identity(source: "b")) {
                builds.increment()
                return 2
            }
            #expect(a == 1)
            #expect(b == 2)
            #expect(builds.count == 2)
            #expect(cache.count == 2)
        }

        @Test func concurrentFirstCallsShareOneBuild() {
            let cache = MetalKernelCompileCache<String, Int>(capacity: 4)
            let builds = LockedCounter()
            let results = LockedInts(count: 8)
            let started = DispatchSemaphore(value: 0)
            let release = DispatchSemaphore(value: 0)
            let group = DispatchGroup()
            group.enter()
            DispatchQueue.global().async {
                results.set(
                    0,
                    cache.value(for: "shared") {
                        builds.increment()
                        started.signal()
                        release.wait()
                        return 42
                    })
                group.leave()
            }
            #expect(started.wait(timeout: .now() + 2) == .success)
            for index in 1 ..< 8 {
                group.enter()
                DispatchQueue.global().async {
                    results.set(
                        index,
                        cache.value(for: "shared") {
                            builds.increment()
                            return 99
                        })
                    group.leave()
                }
            }
            usleep(50_000)
            release.signal()
            #expect(group.wait(timeout: .now() + 3) == .success)
            #expect(builds.count == 1)
            #expect(results.snapshot == [Int](repeating: 42, count: 8))
            let stats = cache.statsSnapshot
            #expect(stats.builds == 1)
            #expect(stats.misses == 1)
            #expect(stats.joinedBuilds >= 1)
            #expect(stats.residentCount == 1)
        }

        @Test func builderFailureIsNotCachedAndWaitersSeeIt() {
            let cache = MetalKernelCompileCache<String, Int>(capacity: 4)
            let builds = LockedCounter()
            #expect(throws: TestBuildError.self) {
                try cache.value(
                    for: "k",
                    buildThrowing: {
                        builds.increment()
                        throw TestBuildError(code: 7)
                    })
            }
            var stats = cache.statsSnapshot
            #expect(stats.buildFailures == 1)
            #expect(stats.builds == 0)
            #expect(stats.residentCount == 0)
            #expect(!cache.contains("k"))
            let value = cache.value(for: "k") {
                builds.increment()
                return 5
            }
            #expect(value == 5)
            stats = cache.statsSnapshot
            #expect(builds.count == 2)
            #expect(stats.buildFailures == 1)
            #expect(stats.builds == 1)
            #expect(stats.hits == 0)
        }

        @Test func warmupRegistryRunsEachPlanOnceAndRecordsReceipt() {
            let lines = LockedStrings()
            let registry = MetalKernelWarmupRegistry { line in lines.append(line) }
            let workCalls = LockedCounter()
            let ran = registry.runOnce(
                plan: "qwen4-mtp-prepare:qwen4_moe",
                cacheSummary: { "cache kernel_hits=2" },
                work: {
                    workCalls.increment()
                    return 7
                })
            #expect(ran)
            let duplicate = registry.runOnce(
                plan: "qwen4-mtp-prepare:qwen4_moe",
                cacheSummary: { "cache kernel_hits=2" },
                work: {
                    workCalls.increment()
                    return 9
                })
            #expect(!duplicate)
            #expect(workCalls.count == 1)
            let stats = registry.statsSnapshot
            #expect(stats.completedPlans == 1)
            #expect(stats.failedPlans == 0)
            #expect(stats.duplicateSkips == 1)
            #expect(stats.receipts.count == 1)
            #expect(stats.receipts[0].plan == "qwen4-mtp-prepare:qwen4_moe")
            #expect(stats.receipts[0].status == "completed")
            #expect(stats.receipts[0].entries == 7)
            #expect(stats.receipts[0].cacheSummary == "cache kernel_hits=2")
            let emitted = lines.snapshot
            #expect(emitted.count == 1)
            #expect(emitted[0].contains("[qwen4-metal-kernel-cache]"))
            #expect(emitted[0].contains("plan=qwen4-mtp-prepare:qwen4_moe"))
            #expect(emitted[0].contains("status=completed"))
            #expect(emitted[0].contains("entries=7"))
            #expect(emitted[0].contains("elapsed_ms="))
            #expect(emitted[0].contains("cache kernel_hits=2"))
            #expect(emitted[0].hasSuffix("\n"))
        }

        @Test func warmupFailureIsContainedAndReceiptIsSingleLine() {
            let lines = LockedStrings()
            let registry = MetalKernelWarmupRegistry { line in lines.append(line) }
            let ran = registry.runOnce(
                plan: "failing", cacheSummary: { "cache kernel_hits=0" },
                work: { throw TestBuildError(code: 3) })
            #expect(!ran)
            let retry = registry.runOnce(plan: "failing") { 1 }
            #expect(!retry)
            let stats = registry.statsSnapshot
            #expect(stats.completedPlans == 0)
            #expect(stats.failedPlans == 1)
            #expect(stats.duplicateSkips == 1)
            #expect(stats.receipts.count == 1)
            #expect(stats.receipts[0].status == "failed")
            #expect(stats.receipts[0].errorDescription?.contains("code: 3") == true)
            let emitted = lines.snapshot
            #expect(emitted.count == 1)
            #expect(emitted[0].contains("status=failed"))
            #expect(emitted[0].contains("error="))
            #expect(emitted[0].split(separator: "\n").count == 1)
        }

        @Test func warmupReceiptsAreBounded() {
            let lines = LockedStrings()
            let registry = MetalKernelWarmupRegistry(maxReceipts: 2) { line in
                lines.append(line)
            }
            for index in 0 ..< 4 {
                #expect(registry.runOnce(plan: "p\(index)") { index })
            }
            let stats = registry.statsSnapshot
            #expect(stats.completedPlans == 4)
            #expect(stats.receipts.count == 2)
            #expect(stats.receipts.map(\.plan) == ["p2", "p3"])
            #expect(lines.snapshot.count == 4)
        }

        @Test func concurrentWarmupCallForOnePlanSkipsDuplicate() {
            let lines = LockedStrings()
            let registry = MetalKernelWarmupRegistry { line in lines.append(line) }
            let workCalls = LockedCounter()
            let started = DispatchSemaphore(value: 0)
            let release = DispatchSemaphore(value: 0)
            let group = DispatchGroup()
            let firstResult = LockedInts(count: 2)
            group.enter()
            DispatchQueue.global().async {
                let ran = registry.runOnce(plan: "concurrent") {
                    workCalls.increment()
                    started.signal()
                    release.wait()
                    return 1
                }
                firstResult.set(0, ran ? 1 : 0)
                group.leave()
            }
            #expect(started.wait(timeout: .now() + 2) == .success)
            group.enter()
            DispatchQueue.global().async {
                let ran = registry.runOnce(plan: "concurrent") {
                    workCalls.increment()
                    return 2
                }
                firstResult.set(1, ran ? 1 : 0)
                group.leave()
            }
            usleep(50_000)
            release.signal()
            #expect(group.wait(timeout: .now() + 3) == .success)
            #expect(firstResult.snapshot == [1, 0])
            #expect(workCalls.count == 1)
            #expect(registry.statsSnapshot.duplicateSkips == 1)
            #expect(registry.statsSnapshot.completedPlans == 1)
            #expect(lines.snapshot.count == 1)
        }
    }
}
