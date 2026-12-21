// Copyright © 2026 Eigen Labs.
//
// Deterministic scheduler replay harness for the opt-in fair batch policy.
// Pure scheduler bookkeeping: no MLX arrays, no model forward and no GPU work.
// One simulated step is one `SchedulerV2.plan()` plus immediate sample
// confirmation, so TTFT/decode-gap numbers are in scheduler steps, not wall
// time. A scheduling change never changes the per-request token oracle here;
// token sequences are compared across arms to catch bookkeeping corruption.

import Foundation

@testable import MLXLMCommon

extension UnitTests {
    struct CBv2FairBatchReplayHarness {
        struct Request {
            let id: UInt64
            let promptTokens: Int
            let maxTokens: Int
            let arrivalStep: Int
            let priority: Int

            init(
                id: UInt64, promptTokens: Int, maxTokens: Int = 16,
                arrivalStep: Int = 0, priority: Int = 0
            ) {
                self.id = id
                self.promptTokens = promptTokens
                self.maxTokens = maxTokens
                self.arrivalStep = arrivalStep
                self.priority = priority
            }
        }

        enum Control {
            case pause(UInt64)
            case resume(UInt64)
        }

        struct Scenario {
            let name: String
            let requests: [Request]
            let controls: [Int: [Control]]
            let maxSteps: Int
            let makeConfig: (CBv2FairBatchPolicy?) -> CBv2SchedulerConfig

            init(
                name: String, requests: [Request], controls: [Int: [Control]] = [:],
                maxSteps: Int = 20_000,
                makeConfig: @escaping (CBv2FairBatchPolicy?) -> CBv2SchedulerConfig
            ) {
                self.name = name
                self.requests = requests
                self.controls = controls
                self.maxSteps = maxSteps
                self.makeConfig = makeConfig
            }
        }

        struct RunResult {
            let scenario: String
            let arm: String
            let requests: Int
            let completed: Int
            let steps: Int
            let makespanSteps: Int
            let totalAssignedTokens: Int
            let promptTokens: Int
            let outputTokens: Int
            let ttftByID: [UInt64: Int]
            let ttftMean: Double
            let ttftP50: Double
            let ttftP95: Double
            let ttftMax: Int
            let decodeGapMax: Int
            let decodeGapP95: Double
            let meanAssignedTokensPerStep: Double
            let tokenSequences: [UInt64: [Int]]
            let violations: [String]

            var summary: String {
                String(
                    format:
                        "%@ %@: completed %d/%d steps %d makespan %d ttftMean %.2f p50 %.2f p95 %.2f max %d maxDecodeGap %d decodeGapP95 %.2f meanAssigned/step %.1f violations %d",
                    scenario, arm, completed, requests, steps, makespanSteps, ttftMean,
                    ttftP50, ttftP95, ttftMax, decodeGapMax, decodeGapP95,
                    meanAssignedTokensPerStep, violations.count)
            }
        }

        static func token(requestID: UInt64, generatedCount: Int) -> Int {
            Int((requestID &* 1_000_003 &+ UInt64(generatedCount) &* 97) % 30_000) + 1
        }

        static func p95(_ values: [Int]) -> Double {
            guard !values.isEmpty else { return 0 }
            let sorted = values.sorted()
            let index = min(sorted.count - 1, Int(ceil(Double(sorted.count) * 0.95)) - 1)
            return Double(sorted[index])
        }

        static func median(_ values: [Int]) -> Double {
            guard !values.isEmpty else { return 0 }
            let sorted = values.sorted()
            let mid = sorted.count / 2
            if sorted.count % 2 == 0 {
                return Double(sorted[mid - 1] + sorted[mid]) / 2
            }
            return Double(sorted[mid])
        }

        static func run(
            scenario: Scenario, policy: CBv2FairBatchPolicy?
        ) -> RunResult {
            let config = scenario.makeConfig(policy)
            let scheduler = SchedulerV2(config: config)
            var arrivals: [Int: [Request]] = [:]
            for req in scenario.requests {
                arrivals[req.arrivalStep, default: []].append(req)
            }
            let orderedArrivalSteps = arrivals.keys.sorted()

            var sampleSteps: [UInt64: [Int]] = [:]
            var tokensByID: [UInt64: [Int]] = [:]
            var finishStep: [UInt64: Int] = [:]
            var totalAssigned = 0
            var violations: [String] = []
            var step = 0
            var nextArrivalIndex = 0
            let totalRequests = scenario.requests.count

            while finishStep.count < totalRequests, step < scenario.maxSteps {
                while nextArrivalIndex < orderedArrivalSteps.count,
                    orderedArrivalSteps[nextArrivalIndex] == step
                {
                    let batch = arrivals[step] ?? []
                    for req in batch.sorted(by: { $0.id < $1.id }) {
                        do {
                            try scheduler.enqueue(
                                CBv2Request(
                                    id: CBv2RequestID(req.id),
                                    promptTokens: Array(
                                        repeating: Int(req.id % 97) + 1,
                                        count: req.promptTokens),
                                    maxTokens: req.maxTokens,
                                    priority: req.priority))
                        } catch {
                            violations.append("enqueue failed for \(req.id): \(error)")
                        }
                    }
                    nextArrivalIndex += 1
                }
                for control in scenario.controls[step] ?? [] {
                    switch control {
                    case .pause(let id): scheduler.pause(CBv2RequestID(id))
                    case .resume(let id): scheduler.resume(CBv2RequestID(id))
                    }
                }
                let plan = scheduler.plan()
                let assignedInPlan = plan.assignments.reduce(0) { $0 + $1.numTokens }
                totalAssigned += assignedInPlan
                if assignedInPlan > config.maxBatchedTokensPerStep {
                    violations.append(
                        "step \(step): assigned \(assignedInPlan) > budget \(config.maxBatchedTokensPerStep)"
                    )
                }
                if scheduler.runningCount > config.maxConcurrentRequests {
                    violations.append(
                        "step \(step): running \(scheduler.runningCount) > maxConcurrent \(config.maxConcurrentRequests)"
                    )
                }
                for (id, num) in plan.assignments {
                    if num <= 0 {
                        violations.append("step \(step): nonpositive assignment \(id) \(num)")
                    }
                    guard let rec = scheduler.record(for: id) else {
                        violations.append("step \(step): assignment to unknown \(id)")
                        continue
                    }
                    if rec.isPaused || rec.cancelRequested {
                        violations.append("step \(step): assigned paused/cancelled \(id)")
                    }
                    if rec.numComputedTokens > rec.effectiveTokenCount {
                        violations.append(
                            "step \(step): computed beyond known for \(id): \(rec.numComputedTokens) > \(rec.effectiveTokenCount)"
                        )
                    }
                }
                for (id, _) in plan.assignments {
                    guard let rec = scheduler.record(for: id) else { continue }
                    if rec.numComputedTokens == rec.effectiveTokenCount {
                        let generatedBefore = rec.generatedTokenCount
                        let next = token(requestID: id.raw, generatedCount: generatedBefore)
                        scheduler.markPendingSamples(ids: [id])
                        scheduler.recordSampled(id: id, token: next)
                        sampleSteps[id.raw, default: []].append(step)
                        tokensByID[id.raw, default: []].append(next)
                        if rec.generatedTokenCount >= rec.request.maxTokens {
                            scheduler.finish(id: id, reason: .length)
                            finishStep[id.raw] = step
                        }
                    }
                }
                step += 1
            }
            if finishStep.count < totalRequests {
                violations.append(
                    "unfinished requests after \(scenario.maxSteps) steps: \(totalRequests - finishStep.count)"
                )
            }

            var ttftByID: [UInt64: Int] = [:]
            var allGaps: [Int] = []
            var maxGap = 0
            for req in scenario.requests {
                if let samples = sampleSteps[req.id], let first = samples.first {
                    ttftByID[req.id] = max(0, first - req.arrivalStep)
                    if samples.count > 1 {
                        for index in 1 ..< samples.count {
                            let gap = samples[index] - samples[index - 1]
                            allGaps.append(gap)
                            maxGap = max(maxGap, gap)
                        }
                    }
                }
            }
            let ttfts = Array(ttftByID.values)
            let meanTTFT =
                ttfts.isEmpty ? 0 : Double(ttfts.reduce(0, +)) / Double(ttfts.count)
            let firstArrival = scenario.requests.map(\.arrivalStep).min() ?? 0
            let lastFinish = finishStep.values.max() ?? firstArrival
            let promptTotal = scenario.requests.reduce(0) { $0 + $1.promptTokens }
            let outputTotal = scenario.requests.reduce(0) { $0 + $1.maxTokens }
            return RunResult(
                scenario: scenario.name,
                arm: policy == nil ? "parent" : "fair",
                requests: totalRequests,
                completed: finishStep.count,
                steps: step,
                makespanSteps: lastFinish - firstArrival + 1,
                totalAssignedTokens: totalAssigned,
                promptTokens: promptTotal,
                outputTokens: outputTotal,
                ttftByID: ttftByID,
                ttftMean: meanTTFT,
                ttftP50: median(ttfts),
                ttftP95: p95(ttfts),
                ttftMax: ttfts.max() ?? 0,
                decodeGapMax: maxGap,
                decodeGapP95: p95(allGaps),
                meanAssignedTokensPerStep:
                    step == 0 ? 0 : Double(totalAssigned) / Double(step),
                tokenSequences: tokensByID,
                violations: violations)
        }

        static func baseConfig(
            maxConcurrent: Int = 4, budget: Int = 2048, chunk: Int = 512,
            maxWaiting: Int = 32
        ) -> CBv2SchedulerConfig {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: maxConcurrent, maxBatchedTokensPerStep: budget,
                prefillChunkSize: chunk, maxWaiting: maxWaiting)
            config.finishingPromptsPassPartialCap = false
            config.finishingPromptsClaimUnderFixedGrid = false
            return config
        }

        // MARK: Scenarios

        static func skewedBurstScenario() -> Scenario {
            Scenario(
                name: "skewed-burst",
                requests: [
                    Request(id: 1, promptTokens: 4096, maxTokens: 16),
                    Request(id: 2, promptTokens: 32, maxTokens: 16),
                    Request(id: 3, promptTokens: 32, maxTokens: 16),
                    Request(id: 4, promptTokens: 32, maxTokens: 16),
                ],
                makeConfig: { policy in
                    var config = baseConfig(
                        maxConcurrent: 4, budget: 2048, chunk: 512, maxWaiting: 16)
                    config.maxConcurrentPartialPrefills = 1
                    config.fairBatchPolicy = policy
                    return config
                })
        }

        static func prefillShareScenario() -> Scenario {
            Scenario(
                name: "prefill-share",
                requests: [
                    Request(id: 11, promptTokens: 160, maxTokens: 8),
                    Request(id: 12, promptTokens: 160, maxTokens: 8),
                    Request(id: 13, promptTokens: 160, maxTokens: 8),
                ],
                makeConfig: { policy in
                    var config = baseConfig(
                        maxConcurrent: 4, budget: 40, chunk: 16, maxWaiting: 16)
                    config.fairBatchPolicy = policy
                    return config
                })
        }

        static func resumedDecodeScenario() -> Scenario {
            Scenario(
                name: "resumed-prefill-decode",
                requests: [
                    Request(id: 21, promptTokens: 1000, maxTokens: 8),
                    Request(id: 22, promptTokens: 4, maxTokens: 24, arrivalStep: 1),
                ],
                controls: [1: [.pause(21)], 2: [.resume(21)]],
                makeConfig: { policy in
                    var config = baseConfig(
                        maxConcurrent: 4, budget: 100, chunk: 100, maxWaiting: 16)
                    config.fairBatchPolicy = policy
                    return config
                })
        }

        static func poissonMixedScenario() -> Scenario {
            var rng = CBv2FairBatchSplitMix64(seed: 0x2026_1216)
            var requests: [Request] = []
            var step = 0
            var nextID: UInt64 = 100
            for index in 0 ..< 48 {
                if index > 0 { step += Int(rng.next() % 3) }
                let bucket = rng.next() % 10
                let prompt: Int
                if bucket < 3 {
                    prompt = 12 + Int(rng.next() % 37)
                } else if bucket < 6 {
                    prompt = 200 + Int(rng.next() % 400)
                } else {
                    prompt = 1200 + Int(rng.next() % 2800)
                }
                let maxTokens = 8 + Int(rng.next() % 25)
                let priority = rng.next() % 10 == 0 ? 1 : 0
                requests.append(
                    Request(
                        id: nextID, promptTokens: prompt, maxTokens: maxTokens,
                        arrivalStep: step, priority: priority))
                nextID += 1
            }
            return Scenario(
                name: "poisson-mixed",
                requests: requests,
                makeConfig: { policy in
                    var config = baseConfig(
                        maxConcurrent: 4, budget: 1024, chunk: 256, maxWaiting: 128)
                    config.maxConcurrentPartialPrefills = 1
                    config.fairBatchPolicy = policy
                    return config
                })
        }

        static func scenarios() -> [Scenario] {
            [
                skewedBurstScenario(), prefillShareScenario(), resumedDecodeScenario(),
                poissonMixedScenario(),
            ]
        }

        static func runBothArms(_ scenario: Scenario) -> (parent: RunResult, fair: RunResult) {
            let parent = run(scenario: scenario, policy: nil)
            let fair = run(scenario: scenario, policy: CBv2FairBatchPolicy())
            return (parent, fair)
        }

        static func receiptJSON(rows: [(Scenario, RunResult, RunResult)]) -> String {
            var scenarios: [[String: Any]] = []
            for (scenario, parent, fair) in rows {
                func dict(_ result: RunResult) -> [String: Any] {
                    [
                        "arm": result.arm,
                        "completed": result.completed,
                        "requests": result.requests,
                        "steps": result.steps,
                        "makespanSteps": result.makespanSteps,
                        "totalAssignedTokens": result.totalAssignedTokens,
                        "promptTokens": result.promptTokens,
                        "outputTokens": result.outputTokens,
                        "ttftMean": result.ttftMean,
                        "ttftP50": result.ttftP50,
                        "ttftP95": result.ttftP95,
                        "ttftMax": result.ttftMax,
                        "decodeGapMax": result.decodeGapMax,
                        "decodeGapP95": result.decodeGapP95,
                        "meanAssignedTokensPerStep": result.meanAssignedTokensPerStep,
                        "violations": result.violations,
                    ]
                }
                scenarios.append([
                    "name": scenario.name,
                    "requests": scenario.requests.count,
                    "parent": dict(parent),
                    "fair": dict(fair),
                ])
            }
            let root: [String: Any] = [
                "harness": "CBv2FairBatchReplayHarness",
                "units": "scheduler steps (plan + immediate sample); no GPU/wall-clock",
                "model": "pure SchedulerV2 bookkeeping; scheduling-independent tokens",
                "scenarios": scenarios,
            ]
            if let data = try? JSONSerialization.data(
                withJSONObject: root, options: [.prettyPrinted, .sortedKeys]),
                let text = String(data: data, encoding: .utf8)
            {
                return text
            }
            return "{}"
        }

        static func writeReceiptIfRequested(_ rows: [(Scenario, RunResult, RunResult)]) -> String {
            let text = receiptJSON(rows: rows)
            if let path = ProcessInfo.processInfo.environment["CBV2_FAIR_REPLAY_OUT"],
                !path.isEmpty
            {
                try? text.write(toFile: path, atomically: true, encoding: .utf8)
            }
            return text
        }
    }

    struct CBv2FairBatchSplitMix64: RandomNumberGenerator {
        private var state: UInt64
        init(seed: UInt64) { self.state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }
}
