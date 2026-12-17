import Foundation
import Testing

@testable import MLXLMCommon

private enum CBv2ReplayGolden {
    static let scriptedDelayed = "ff24c08d542cf88a096a1358326b140aabc1a7ea94adcdc5d8815125628f6d0e"
    static let scriptedStopCancel =
        "c66edde06e163274f9733f477ab6f1aa5ccb4eaabd4f91638d589db31bcf71c2"
    static let scriptedQueue = "8d183d17b65b8d465f72c1a7ee966c7013535fa8b5f36265103e0c25701d287f"
    static let tinyBatchedDelayed =
        "ad28c0ff7ff74cd15e6a9fcdbd3c7926581507e8601a05365ae9c15d3df5be2f"
    static let tinyPrefixRestore =
        "66029436f3569c66d356267ae2ca35d17d08c86b4e8a8e35713dc139eb7fc334"
}

@Suite("CBv2 deterministic replay and token exactness", .serialized, .tags(.integration))
struct CBv2ReplayExactnessTests {
    private let driver = CBv2ReplayDriver()

    // MARK: - Scenarios

    private func scriptedDelayedScenario() -> CBv2ReplayScenario {
        CBv2ReplayScenario(
            name: "scripted-delayed",
            fixture: CBv2ReplayFixture(model: .scripted, vocab: 64),
            cycles: 3,
            requests: [
                CBv2ReplayRequestSpec(label: "alpha", promptTokens: [1, 2, 3, 4], maxTokens: 4),
                CBv2ReplayRequestSpec(label: "beta", promptTokens: [7, 7, 7], maxTokens: 3),
            ],
            events: [
                CBv2ReplayEvent(atStep: 0, kind: .submit, request: "alpha"),
                CBv2ReplayEvent(atStep: 1, kind: .submit, request: "beta"),
            ])
    }

    private func scriptedStopCancelScenario() -> CBv2ReplayScenario {
        CBv2ReplayScenario(
            name: "scripted-stop-cancel",
            fixture: CBv2ReplayFixture(model: .scripted, vocab: 64),
            cycles: 5,
            requests: [
                CBv2ReplayRequestSpec(
                    label: "stopper", promptTokens: [10], maxTokens: 12, stopTokens: [12]),
                CBv2ReplayRequestSpec(label: "victim", promptTokens: [20], maxTokens: 20),
                CBv2ReplayRequestSpec(
                    label: "survivor", promptTokens: [30, 31, 32], maxTokens: 4),
            ],
            events: [
                CBv2ReplayEvent(atStep: 0, kind: .submit, request: "stopper"),
                CBv2ReplayEvent(atStep: 0, kind: .submit, request: "victim"),
                CBv2ReplayEvent(atStep: 1, kind: .submit, request: "survivor"),
                CBv2ReplayEvent(atStep: 2, kind: .cancel, request: "victim"),
            ])
    }

    private func scriptedQueueScenario() -> CBv2ReplayScenario {
        CBv2ReplayScenario(
            name: "scripted-queue",
            fixture: CBv2ReplayFixture(model: .scripted, vocab: 64),
            scheduler: CBv2ReplayScheduler(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 8),
            cycles: 3,
            requests: [
                CBv2ReplayRequestSpec(label: "first", promptTokens: [40], maxTokens: 6),
                CBv2ReplayRequestSpec(label: "second", promptTokens: [50], maxTokens: 2),
            ],
            events: [
                CBv2ReplayEvent(atStep: 0, kind: .submit, request: "first"),
                CBv2ReplayEvent(atStep: 0, kind: .submit, request: "second"),
            ])
    }

    private func tinyRequests() -> [CBv2ReplayRequestSpec] {
        [
            CBv2ReplayRequestSpec(
                label: "short", promptLength: 5, promptSeed: 11, maxTokens: 8),
            CBv2ReplayRequestSpec(
                label: "long", promptLength: 24, promptSeed: 22, maxTokens: 6),
        ]
    }

    private func tinyBatchedDelayedScenario(seed: UInt64 = 0xC0FFEE) -> CBv2ReplayScenario {
        CBv2ReplayScenario(
            name: "tiny-batched-delayed",
            fixture: CBv2ReplayFixture(model: .tinyTestModel, seed: seed),
            scheduler: CBv2ReplayScheduler(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16),
            cycles: 5,
            requests: tinyRequests(),
            events: [
                CBv2ReplayEvent(atStep: 0, kind: .submit, request: "short"),
                CBv2ReplayEvent(atStep: 1, kind: .submit, request: "long"),
            ])
    }

    private func tinySoloScenario(_ spec: CBv2ReplayRequestSpec) -> CBv2ReplayScenario {
        CBv2ReplayScenario(
            name: "tiny-solo-\(spec.label)",
            fixture: CBv2ReplayFixture(model: .tinyTestModel, seed: 0xC0FFEE),
            scheduler: CBv2ReplayScheduler(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16),
            cycles: 2,
            requests: [spec],
            events: [CBv2ReplayEvent(atStep: 0, kind: .submit, request: spec.label)])
    }

    private func tinyPrefixScenario() -> CBv2ReplayScenario {
        CBv2ReplayScenario(
            name: "tiny-prefix-restore",
            fixture: CBv2ReplayFixture(
                model: .tinyTestModel, seed: 0xC0FFEE, prefixCache: true,
                prefixBlockSize: 8),
            scheduler: CBv2ReplayScheduler(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16),
            cycles: 18,
            requests: [
                CBv2ReplayRequestSpec(
                    label: "cold", promptLength: 41, promptSeed: 77, maxTokens: 8),
                CBv2ReplayRequestSpec(
                    label: "warm", promptLength: 41, promptSeed: 77, maxTokens: 8),
            ],
            events: [
                CBv2ReplayEvent(atStep: 0, kind: .submit, request: "cold"),
                CBv2ReplayEvent(atStep: 12, kind: .waitPrefixEntries, count: 1),
                CBv2ReplayEvent(atStep: 13, kind: .submit, request: "warm"),
            ])
    }

    private func recordGoldenIfRequested(
        name: String, transcript: CBv2ReplayTranscript
    ) throws -> String {
        let digest = try transcript.digest()
        if let dir = ProcessInfo.processInfo.environment["CBV2_REPLAY_GOLDEN_DIR"],
            !dir.isEmpty
        {
            let url = URL(fileURLWithPath: dir)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            try transcript.canonicalData(pretty: true).write(
                to: url.appendingPathComponent("\(name).json"))
            try digest.write(
                to: url.appendingPathComponent("\(name).digest"), atomically: true,
                encoding: .utf8)
        }
        return digest
    }

    private func expectGolden(
        name: String, transcript: CBv2ReplayTranscript, expected: String
    ) throws {
        let digest = try recordGoldenIfRequested(name: name, transcript: transcript)
        #expect(digest == expected, "golden \(name) changed; actual digest \(digest)")
    }

    // MARK: - Scenario validation and canonical encoding

    @Test("scenario JSON round-trips and invalid inputs fail closed")
    func scenarioValidationFailsClosed() throws {
        let scenario = scriptedDelayedScenario()
        try scenario.validate()
        let data = try JSONEncoder().encode(scenario)
        let decoded = try JSONDecoder().decode(CBv2ReplayScenario.self, from: data)
        #expect(decoded == scenario)

        let badVersion = CBv2ReplayScenario(
            schemaVersion: 2, name: "bad-version", cycles: 1,
            requests: [CBv2ReplayRequestSpec(label: "a", promptTokens: [1], maxTokens: 1)],
            events: [CBv2ReplayEvent(atStep: 0, kind: .submit, request: "a")])
        #expect(throws: CBv2ReplayError.unsupportedSchemaVersion(2)) {
            try badVersion.validate()
        }

        let unknownModelJSON = Data(
            """
            {"schemaVersion":1,"name":"x","fixture":{"model":"mystery"},"cycles":1,
             "requests":[{"label":"a","promptTokens":[1],"maxTokens":1}],
             "events":[{"atStep":0,"kind":"submit","request":"a"}]}
            """.utf8)
        #expect(throws: (any Error).self) {
            _ = try JSONDecoder().decode(CBv2ReplayScenario.self, from: unknownModelJSON)
        }

        func expectValidationError(
            _ expected: CBv2ReplayError,
            _ scenario: CBv2ReplayScenario
        ) {
            #expect(throws: expected) { try scenario.validate() }
        }

        expectValidationError(
            .missingPrompt(label: "a"),
            CBv2ReplayScenario(
                name: "missing-prompt", cycles: 1,
                requests: [CBv2ReplayRequestSpec(label: "a", maxTokens: 1)],
                events: [CBv2ReplayEvent(atStep: 0, kind: .submit, request: "a")]))
        expectValidationError(
            .ambiguousPrompt(label: "a"),
            CBv2ReplayScenario(
                name: "ambiguous-prompt", cycles: 1,
                requests: [
                    CBv2ReplayRequestSpec(
                        label: "a", promptTokens: [1], promptLength: 2, promptSeed: 3,
                        maxTokens: 1)
                ],
                events: [CBv2ReplayEvent(atStep: 0, kind: .submit, request: "a")]))
        expectValidationError(
            .promptTokenOutOfRange(label: "a", token: 128, vocab: 128),
            CBv2ReplayScenario(
                name: "bad-token", cycles: 1,
                requests: [CBv2ReplayRequestSpec(label: "a", promptTokens: [128], maxTokens: 1)],
                events: [CBv2ReplayEvent(atStep: 0, kind: .submit, request: "a")]))
        expectValidationError(
            .sampledRequestRequiresSeed(label: "a"),
            CBv2ReplayScenario(
                name: "no-seed", cycles: 1,
                requests: [
                    CBv2ReplayRequestSpec(
                        label: "a", promptTokens: [1], maxTokens: 1, temperature: 0.7)
                ],
                events: [CBv2ReplayEvent(atStep: 0, kind: .submit, request: "a")]))
        expectValidationError(
            .cancelBeforeSubmit(label: "a"),
            CBv2ReplayScenario(
                name: "early-cancel", cycles: 2,
                requests: [CBv2ReplayRequestSpec(label: "a", promptTokens: [1], maxTokens: 1)],
                events: [
                    CBv2ReplayEvent(atStep: 0, kind: .submit, request: "a"),
                    CBv2ReplayEvent(atStep: 0, kind: .cancel, request: "a"),
                ]))
        expectValidationError(
            .duplicateSubmit(label: "a"),
            CBv2ReplayScenario(
                name: "double-submit", cycles: 2,
                requests: [CBv2ReplayRequestSpec(label: "a", promptTokens: [1], maxTokens: 1)],
                events: [
                    CBv2ReplayEvent(atStep: 0, kind: .submit, request: "a"),
                    CBv2ReplayEvent(atStep: 1, kind: .submit, request: "a"),
                ]))
        expectValidationError(
            .unknownRequestInEvent(label: "ghost"),
            CBv2ReplayScenario(
                name: "unknown", cycles: 1,
                requests: [CBv2ReplayRequestSpec(label: "a", promptTokens: [1], maxTokens: 1)],
                events: [
                    CBv2ReplayEvent(atStep: 0, kind: .submit, request: "a"),
                    CBv2ReplayEvent(atStep: 0, kind: .submit, request: "ghost"),
                ]))
        expectValidationError(
            .unsupportedPrefixCacheForFixture("scripted"),
            CBv2ReplayScenario(
                name: "scripted-prefix",
                fixture: CBv2ReplayFixture(model: .scripted, prefixCache: true),
                cycles: 1,
                requests: [CBv2ReplayRequestSpec(label: "a", promptTokens: [1], maxTokens: 1)],
                events: [CBv2ReplayEvent(atStep: 0, kind: .submit, request: "a")]))
        expectValidationError(
            .waitPrefixEntryRequiresPrefixCache,
            CBv2ReplayScenario(
                name: "wait-without-cache", cycles: 1,
                requests: [CBv2ReplayRequestSpec(label: "a", promptTokens: [1], maxTokens: 1)],
                events: [
                    CBv2ReplayEvent(atStep: 0, kind: .submit, request: "a"),
                    CBv2ReplayEvent(atStep: 0, kind: .waitPrefixEntries, count: 1),
                ]))
        expectValidationError(
            .eventsNotOrdered(atStep: 0, previous: 1),
            CBv2ReplayScenario(
                name: "unordered", cycles: 2,
                requests: [CBv2ReplayRequestSpec(label: "a", promptTokens: [1], maxTokens: 1)],
                events: [
                    CBv2ReplayEvent(atStep: 1, kind: .submit, request: "a"),
                    CBv2ReplayEvent(atStep: 0, kind: .waitPrefixEntries, count: 1),
                ]))
        expectValidationError(
            .eventOutsideScriptedCycles(atStep: 2, cycles: 2),
            CBv2ReplayScenario(
                name: "outside", cycles: 2,
                requests: [CBv2ReplayRequestSpec(label: "a", promptTokens: [1], maxTokens: 1)],
                events: [
                    CBv2ReplayEvent(atStep: 0, kind: .submit, request: "a"),
                    CBv2ReplayEvent(atStep: 2, kind: .cancel, request: "a"),
                ]))
    }

    // MARK: - Comparator and canonical transcript

    private func sampleTranscript(tokens: [Int] = [1, 2, 3]) -> CBv2ReplayTranscript {
        CBv2ReplayTranscript(
            scenarioName: "unit",
            requests: [
                CBv2ReplayRequestTranscript(
                    label: "a", promptTokenCount: 4, tokens: tokens,
                    text: tokens.map { "<\($0)>" }.joined(),
                    finishReason: "length", completionTokens: tokens.count, promptUsageTokens: 4,
                    prefixCacheHitTokens: 0)
            ],
            steps: [
                CBv2ReplayStepTranscript(
                    cycle: 0, engineStepsExecuted: 1, active: ["a"], waiting: [],
                    hasInFlight: true)
            ])
    }

    @Test("transcript digest is canonical and every mismatch is reported")
    func transcriptComparatorAndDigest() throws {
        let baseline = sampleTranscript()
        let data = try baseline.canonicalData(pretty: true)
        let decoded = try CBv2ReplayTranscript.decode(data)
        #expect(decoded == baseline)
        #expect(try decoded.digest() == (try baseline.digest()))
        #expect(try baseline.digest().count == 64)
        #expect(CBv2ReplayComparator.compare(baseline, decoded).isEmpty)

        let flipped = sampleTranscript(tokens: [1, 9, 3])
        #expect(try flipped.digest() != (try baseline.digest()))
        let flipDiffs = CBv2ReplayComparator.compareTokens(baseline, flipped)
        #expect(
            flipDiffs == [
                .tokenDivergence(label: "a", index: 1, expected: 2, actual: 9)
            ])

        let truncated = sampleTranscript(tokens: [1, 2])
        #expect(
            CBv2ReplayComparator.compareTokens(baseline, truncated).contains(
                .tokenCount(label: "a", expected: 3, actual: 2)))

        let empty = CBv2ReplayTranscript(
            scenarioName: "unit",
            requests: [
                CBv2ReplayRequestTranscript(
                    label: "a", promptTokenCount: 4, tokens: [], text: "", finishReason: "length",
                    completionTokens: 0, promptUsageTokens: 4, prefixCacheHitTokens: 0)
            ],
            steps: [])
        #expect(
            CBv2ReplayComparator.compareTokens(empty, baseline).contains(
                .tokenCount(label: "a", expected: 0, actual: 3)),
            "an empty expected transcript must never compare equal to a real one")

        let missingRequest = CBv2ReplayTranscript(
            scenarioName: "unit", requests: [], steps: [])
        #expect(
            CBv2ReplayComparator.compare(baseline, missingRequest).contains(.missingRequest("a")))
        #expect(
            CBv2ReplayComparator.compare(missingRequest, baseline).contains(
                .unexpectedRequest("a")))

        let badFinish = CBv2ReplayTranscript(
            scenarioName: "unit",
            requests: [
                CBv2ReplayRequestTranscript(
                    label: "a", promptTokenCount: 4, tokens: [1, 2, 3], text: "<1><2><3>",
                    finishReason: "stop", completionTokens: 3, promptUsageTokens: 4,
                    prefixCacheHitTokens: 0)
            ],
            steps: baseline.steps)
        #expect(
            CBv2ReplayComparator.compare(baseline, badFinish).contains(
                .finishReason(label: "a", expected: "length", actual: "stop")))

        let badUsage = CBv2ReplayTranscript(
            scenarioName: "unit",
            requests: [
                CBv2ReplayRequestTranscript(
                    label: "a", promptTokenCount: 4, tokens: [1, 2, 3], text: "<1><2><3>",
                    finishReason: "length", completionTokens: 9, promptUsageTokens: 4,
                    prefixCacheHitTokens: 0)
            ],
            steps: baseline.steps)
        #expect(
            CBv2ReplayComparator.compare(baseline, badUsage).contains(
                .usage(label: "a", field: "completionTokens", expected: 3, actual: 9)))

        let badText = CBv2ReplayTranscript(
            scenarioName: "unit",
            requests: [
                CBv2ReplayRequestTranscript(
                    label: "a", promptTokenCount: 4, tokens: [1, 2, 3], text: "oops",
                    finishReason: "length", completionTokens: 3, promptUsageTokens: 4,
                    prefixCacheHitTokens: 0)
            ],
            steps: baseline.steps)
        #expect(
            CBv2ReplayComparator.compare(baseline, badText).contains(.textMismatch(label: "a")))
        #expect(
            CBv2ReplayComparator.compareTokens(baseline, badText).isEmpty,
            "token comparison ignores rendering")

        let badStep = CBv2ReplayTranscript(
            scenarioName: "unit", requests: baseline.requests,
            steps: [
                CBv2ReplayStepTranscript(
                    cycle: 0, engineStepsExecuted: 1, active: ["a"], waiting: ["b"],
                    hasInFlight: true)
            ])
        #expect(
            CBv2ReplayComparator.compare(baseline, badStep).contains(
                .stepMismatch(cycle: 0, field: "waiting", expected: "[]", actual: "[\"b\"]")))
        #expect(CBv2ReplayComparator.compareTokens(baseline, badStep).isEmpty)

        let extraStep = CBv2ReplayTranscript(
            scenarioName: "unit", requests: baseline.requests,
            steps: baseline.steps + baseline.steps)
        #expect(
            CBv2ReplayComparator.compare(baseline, extraStep).contains(
                .stepCount(expected: 1, actual: 2)))
    }

    // MARK: - Scripted engine replays

    @Test("scripted delayed-arrival replay is deterministic and matches golden")
    func scriptedDelayedReplay() async throws {
        let scenario = scriptedDelayedScenario()
        let first = try await driver.run(scenario)
        let second = try await driver.run(scenario)
        #expect(first == second)
        #expect(try first.digest() == (try second.digest()))
        #expect(CBv2ReplayComparator.compare(first, second).isEmpty)

        let alpha = try #require(first.requests.first { $0.label == "alpha" })
        let beta = try #require(first.requests.first { $0.label == "beta" })
        #expect(alpha.tokens == [5, 6, 7, 8])
        #expect(alpha.finishReason == "length")
        #expect(alpha.completionTokens == 4)
        #expect(beta.tokens == [8, 9, 10])
        #expect(beta.finishReason == "length")
        #expect(try first.steps.count >= 2)
        try expectGolden(
            name: "scripted-delayed", transcript: first, expected: CBv2ReplayGolden.scriptedDelayed)
    }

    @Test("scripted stop, cancel and survivor replay is deterministic and matches golden")
    func scriptedStopCancelReplay() async throws {
        let scenario = scriptedStopCancelScenario()
        let first = try await driver.run(scenario)
        let second = try await driver.run(scenario)
        #expect(first == second)
        #expect(CBv2ReplayComparator.compare(first, second).isEmpty)

        let stopper = try #require(first.requests.first { $0.label == "stopper" })
        let victim = try #require(first.requests.first { $0.label == "victim" })
        let survivor = try #require(first.requests.first { $0.label == "survivor" })
        #expect(stopper.finishReason == "stop")
        #expect(stopper.tokens.first == 11)
        #expect(stopper.tokens.last == 12)
        #expect(victim.finishReason == "cancelled")
        #expect(victim.tokens.count < 20)
        #expect(survivor.finishReason == "length")
        #expect(survivor.tokens == [33, 34, 35, 36])
        try expectGolden(
            name: "scripted-stop-cancel", transcript: first,
            expected: CBv2ReplayGolden.scriptedStopCancel)
    }

    @Test("scripted single-slot queue records waiting state and matches golden")
    func scriptedQueueReplay() async throws {
        let scenario = scriptedQueueScenario()
        let first = try await driver.run(scenario)
        let second = try await driver.run(scenario)
        #expect(first == second)
        #expect(CBv2ReplayComparator.compare(first, second).isEmpty)

        let a = try #require(first.requests.first { $0.label == "first" })
        let b = try #require(first.requests.first { $0.label == "second" })
        #expect(a.tokens == [41, 42, 43, 44, 45, 46])
        #expect(b.tokens == [51, 52])
        #expect(
            first.steps.contains { $0.active == ["first"] && $0.waiting == ["second"] },
            "the single-slot scenario must record the queued request in the step transcript")
        try expectGolden(
            name: "scripted-queue", transcript: first, expected: CBv2ReplayGolden.scriptedQueue)
    }

    // MARK: - Real tiny-model engine replays

    @Test("tiny model delayed-arrival replay is deterministic and matches golden")
    func tinyBatchedDelayedReplay() async throws {
        let scenario = tinyBatchedDelayedScenario()
        let first = try await driver.run(scenario)
        let second = try await driver.run(scenario)
        #expect(first == second)
        #expect(try first.digest() == (try second.digest()))
        #expect(CBv2ReplayComparator.compare(first, second).isEmpty)

        let short = try #require(first.requests.first { $0.label == "short" })
        let long = try #require(first.requests.first { $0.label == "long" })
        #expect(short.finishReason == "length")
        #expect(short.tokens.count == 8)
        #expect(short.completionTokens == 8)
        #expect(short.promptTokenCount == 5)
        #expect(short.promptUsageTokens == 5)
        #expect(short.text == short.tokens.map { "<\($0)>" }.joined())
        #expect(long.finishReason == "length")
        #expect(long.tokens.count == 6)
        #expect(long.promptTokenCount == 24)
        #expect(first.steps.contains { $0.active == ["long", "short"] })
        try expectGolden(
            name: "tiny-batched-delayed", transcript: first,
            expected: CBv2ReplayGolden.tinyBatchedDelayed)
    }

    private func combinedSoloTranscript(
        _ solos: [CBv2ReplayTranscript], name: String
    ) -> CBv2ReplayTranscript {
        CBv2ReplayTranscript(
            scenarioName: name, requests: solos.flatMap { $0.requests }, steps: [])
    }

    @Test(
        "tiny model greedy tokens are exact across solo, concurrent and reversed-arrival schedules")
    func tinyModelScheduleInvariance() async throws {
        let specs = tinyRequests()
        var solos: [CBv2ReplayTranscript] = []
        for spec in specs {
            solos.append(try await driver.run(tinySoloScenario(spec)))
        }
        let baseline = combinedSoloTranscript(solos, name: "solo-baseline")

        let concurrent = CBv2ReplayScenario(
            name: "tiny-concurrent",
            fixture: CBv2ReplayFixture(model: .tinyTestModel, seed: 0xC0FFEE),
            scheduler: CBv2ReplayScheduler(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16),
            cycles: 4, requests: specs,
            events: specs.map { CBv2ReplayEvent(atStep: 0, kind: .submit, request: $0.label) })
        let delayed = tinyBatchedDelayedScenario()
        let reversed = CBv2ReplayScenario(
            name: "tiny-reversed-arrival",
            fixture: CBv2ReplayFixture(model: .tinyTestModel, seed: 0xC0FFEE),
            scheduler: CBv2ReplayScheduler(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16),
            cycles: 4, requests: specs,
            events: [
                CBv2ReplayEvent(atStep: 0, kind: .submit, request: "long"),
                CBv2ReplayEvent(atStep: 2, kind: .submit, request: "short"),
            ])

        let concurrentOut = try await driver.run(concurrent)
        let delayedOut = try await driver.run(delayed)
        let reversedOut = try await driver.run(reversed)

        #expect(CBv2ReplayComparator.compareTokens(baseline, concurrentOut).isEmpty)
        #expect(CBv2ReplayComparator.compareTokens(baseline, delayedOut).isEmpty)
        #expect(CBv2ReplayComparator.compareTokens(baseline, reversedOut).isEmpty)
        #expect(CBv2ReplayComparator.compareTokens(concurrentOut, delayedOut).isEmpty)
        #expect(CBv2ReplayComparator.compareTokens(concurrentOut, reversedOut).isEmpty)
        func hasStepDifference(_ differences: [CBv2ReplayDifference]) -> Bool {
            differences.contains { difference in
                switch difference {
                case .stepMismatch, .stepCount: return true
                default: return false
                }
            }
        }
        #expect(
            hasStepDifference(CBv2ReplayComparator.compare(concurrentOut, delayedOut)),
            "different arrival schedules must produce distinct step snapshots")
        #expect(
            hasStepDifference(CBv2ReplayComparator.compare(concurrentOut, reversedOut)),
            "reversed arrival order must produce distinct step snapshots")
    }

    @Test("tiny model fixed-seed sampled replay repeats exactly")
    func tinyModelSampledRepeatability() async throws {
        let scenario = CBv2ReplayScenario(
            name: "tiny-sampled",
            fixture: CBv2ReplayFixture(model: .tinyTestModel, seed: 0xC0FFEE),
            scheduler: CBv2ReplayScheduler(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 8),
            cycles: 3,
            requests: [
                CBv2ReplayRequestSpec(
                    label: "sample", promptLength: 8, promptSeed: 31, maxTokens: 6,
                    temperature: 0.8, topP: 0.95, topK: 32, seed: 1234)
            ],
            events: [CBv2ReplayEvent(atStep: 0, kind: .submit, request: "sample")])
        let first = try await driver.run(scenario)
        let second = try await driver.run(scenario)
        #expect(first == second)
        #expect(try first.digest() == (try second.digest()))
        let sample = try #require(first.requests.first)
        #expect(sample.finishReason == "length")
        #expect(sample.tokens.count == 6)
        #expect(sample.completionTokens == 6)
    }

    @Test("tiny model replay catches model-weight and budget drift")
    func tinyModelDriftDetection() async throws {
        let baselineScenario = tinyBatchedDelayedScenario()
        let baseline = try await driver.run(baselineScenario)
        let drifted = try await driver.run(tinyBatchedDelayedScenario(seed: 0xBAD5_EED))
        let driftDiffs = CBv2ReplayComparator.compareTokens(baseline, drifted)
        #expect(!driftDiffs.isEmpty, "a different weight seed must diverge under the token oracle")
        #expect(
            driftDiffs.contains { diff in
                switch diff {
                case .tokenDivergence, .tokenCount, .finishReason: return true
                default: return false
                }
            })

        var shortened = baselineScenario
        shortened.requests[0].maxTokens = 4
        shortened.name = "tiny-shortened"
        let truncated = try await driver.run(shortened)
        #expect(
            CBv2ReplayComparator.compareTokens(baseline, truncated).contains(
                .tokenCount(label: "short", expected: 8, actual: 4)))
    }

    @Test("tiny model prefix-cache restore is token-exact and matches golden")
    func tinyModelPrefixRestore() async throws {
        let scenario = tinyPrefixScenario()
        let first = try await driver.run(scenario)
        let second = try await driver.run(scenario)
        #expect(first == second)
        #expect(CBv2ReplayComparator.compare(first, second).isEmpty)

        let cold = try #require(first.requests.first { $0.label == "cold" })
        let warm = try #require(first.requests.first { $0.label == "warm" })
        #expect(cold.finishReason == "length")
        #expect(warm.finishReason == "length")
        #expect(cold.tokens.count == 8)
        #expect(warm.tokens == cold.tokens, "prefix restore must be token-exact vs cold")
        #expect(cold.prefixCacheHitTokens == 0)
        #expect(warm.prefixCacheHitTokens > 0)
        try expectGolden(
            name: "tiny-prefix-restore", transcript: first,
            expected: CBv2ReplayGolden.tinyPrefixRestore)
    }
}
