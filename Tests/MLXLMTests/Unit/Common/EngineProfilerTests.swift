import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite("CBv2 engine profiler receipt and bounds")
    struct EngineProfilerTests {
        private static var packageRoot: URL {
            var url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            while !FileManager.default.fileExists(
                atPath: url.appendingPathComponent("Package.swift").path)
            {
                url.deleteLastPathComponent()
            }
            return url
        }

        private func receiptFromJSON(_ data: Data) throws -> [String: Any] {
            try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        }

        @Test func disabledReceiptIsStableAndRoundTrips() throws {
            let receipt = CBv2EngineProfileReceipt.disabled
            #expect(receipt.schemaVersion == CBv2EngineProfileReceipt.currentSchemaVersion)
            #expect(receipt.schemaVersion == 1)
            #expect(!receipt.enabled)
            #expect(!receipt.complete)
            #expect(receipt.scope == 0)
            #expect(receipt.phases.isEmpty)
            #expect(receipt.events.isEmpty)
            #expect(receipt.counters == .zero)
            #expect(receipt.mtp == nil)
            #expect(receipt.packedPrefill == nil)
            #expect(receipt.bounds == .disabled)
            #expect(receipt.provenance == .standard)

            let data = try receipt.jsonData()
            #expect(try CBv2EngineProfileReceipt.decode(from: data) == receipt)
            let object = try receiptFromJSON(data)
            #expect(object["schemaVersion"] as? Int == 1)
            #expect(object["enabled"] as? Bool == false)
            #expect((object["phases"] as? [Any])?.isEmpty == true)
            #expect((object["events"] as? [Any])?.isEmpty == true)
        }

        @Test func configurationEnvironmentParsingIsDefaultOffAndBounded() {
            #expect(CBv2EngineLoopConfig().engineProfile == nil)
            #expect(CBv2EngineProfileConfig.fromEnvironment([:]) == nil)
            for value in ["0", "false", "no", "off", "disabled", "", "  "] {
                #expect(
                    CBv2EngineProfileConfig.fromEnvironment(
                        [CBv2EngineProfileConfig.environmentKey: value]) == nil)
            }
            for value in ["1", "true", "TRUE", "yes", "on", " on \n"] {
                #expect(
                    CBv2EngineProfileConfig.fromEnvironment(
                        [CBv2EngineProfileConfig.environmentKey: value])
                        == CBv2EngineProfileConfig())
            }
            #expect(CBv2EngineProfileConfig(enabled: false).enabled == false)
            #expect(CBv2EngineProfileConfig(maxSamplesPerPhase: 0).maxSamplesPerPhase == 1)
            #expect(
                CBv2EngineProfileConfig(maxSamplesPerPhase: 1_000_000)
                    .maxSamplesPerPhase == CBv2EngineProfileConfig.maximumSamplesPerPhase)
        }

        @Test func phaseStatisticsAreExactWhenSamplesDropAndPercentilesUseNearestRank() throws {
            let profiler = CBv2EngineProfiler(
                configuration: .init(maxSamplesPerPhase: 4), scopeStartedNanos: 1_000)
            for nanos in [UInt64(10), 20, 30, 40, 50] {
                profiler.record(.engineStep, nanos: nanos)
            }
            let receipt = profiler.snapshot(
                complete: true, counters: .zero, mtp: nil, packedPrefill: nil, now: 2_000)
            #expect(receipt.enabled)
            #expect(receipt.complete)
            #expect(receipt.scope == 1)
            #expect(receipt.scopeElapsedNanos == 1_000)
            #expect(receipt.phases.count == 1)
            let phase = try #require(receipt.phases.first)
            #expect(phase.phase == .engineStep)
            #expect(phase.count == 5)
            #expect(phase.retainedSamples == 4)
            #expect(phase.totalNanos == 150)
            #expect(phase.minNanos == 10)
            #expect(phase.maxNanos == 50)
            #expect(phase.meanNanos == 30)
            #expect(phase.p50Nanos == 20)
            #expect(phase.p95Nanos == 40)
            #expect(phase.p99Nanos == 40)
            #expect(!phase.samplesComplete)
            #expect(receipt.bounds.maxSamplesPerPhase == 4)
            #expect(receipt.bounds.droppedPhaseSamples == 1)
        }

        @Test func eventsAreSortedAndConfiguredMonotonic() throws {
            let profiler = CBv2EngineProfiler(configuration: .init(), scopeStartedNanos: 10)
            profiler.increment(.tick)
            profiler.increment(.preemption)
            profiler.increment(.tick)
            profiler.recordPlan(rows: 3, tokens: 17)
            let receipt = profiler.snapshot(
                complete: false, counters: .zero, mtp: nil, packedPrefill: nil, now: 30)
            #expect(receipt.events.map(\.event) == [.preemption, .tick])
            #expect(receipt.events.map(\.count) == [1, 2])
            #expect(profiler.plannedRows == 3)
            #expect(profiler.plannedTokens == 17)
            #expect(profiler.currentScope == 1)
            #expect(!receipt.complete)
        }

        @Test func plannedCountersSaturateAtUInt64Max() throws {
            let profiler = CBv2EngineProfiler(configuration: .init(), scopeStartedNanos: 1)
            profiler.recordPlan(rows: Int.max, tokens: Int.max)
            profiler.recordPlan(rows: Int.max, tokens: Int.max)
            #expect(profiler.plannedRows == UInt64(Int.max) * 2)
            #expect(profiler.plannedTokens == UInt64(Int.max) * 2)
            profiler.recordPlan(rows: Int.max, tokens: Int.max)
            #expect(profiler.plannedRows == UInt64.max)
            #expect(profiler.plannedTokens == UInt64.max)
            profiler.recordPlan(rows: 1, tokens: 1)
            #expect(profiler.plannedRows == UInt64.max)
            #expect(profiler.plannedTokens == UInt64.max)
        }

        @Test func beginScopeClearsScopeLocalStateAndOptionalHooksNoOpWhenDisabled() throws {
            let none: CBv2EngineProfiler? = nil
            let nilStart = none.beginProfile(.engineStep)
            #expect(nilStart == nil)
            none.endProfile(.engineStep, startedAt: nilStart)
            none.endProfile(.engineStep, startedAt: nilStart, endedAt: 5)
            none.noteProfileEvent(.tick)
            none.noteProfilePlan(rows: 1, tokens: 2)

            let profiler = CBv2EngineProfiler(configuration: .init(), scopeStartedNanos: 100)
            let start = profiler.begin(.plan)
            #expect(start >= 100)
            profiler.end(.plan, startedAt: start, endedAt: start &+ 25)
            profiler.increment(.tick)
            profiler.recordPlan(rows: 2, tokens: 9)
            let before = profiler.snapshot(
                complete: true, counters: .zero, mtp: nil, packedPrefill: nil, now: 200)
            #expect(before.phases.count == 1)
            #expect(before.events.count == 1)
            #expect(before.phases.first?.totalNanos == 25)

            #expect(profiler.beginScope(now: 500))
            #expect(profiler.currentScope == 2)
            #expect(profiler.plannedRows == 0)
            #expect(profiler.plannedTokens == 0)
            let after = profiler.snapshot(
                complete: true, counters: .zero, mtp: nil, packedPrefill: nil, now: 650)
            #expect(after.scope == 2)
            #expect(after.scopeElapsedNanos == 150)
            #expect(after.phases.isEmpty)
            #expect(after.events.isEmpty)
            #expect(after.bounds.droppedPhaseSamples == 0)
        }

        @Test func receiptSchemaMatchesEncodedKeysAndEnums() throws {
            let schemaURL = Self.packageRoot.appendingPathComponent(
                "docs/engine-v2/engine-profile-receipt.schema.json")
            let schemaData = try Data(contentsOf: schemaURL)
            let schema = try receiptFromJSON(schemaData)
            let properties = try #require(schema["properties"] as? [String: Any])
            let required = try #require(schema["required"] as? [String])
            let defs = try #require(schema["$defs"] as? [String: Any])

            #expect(required.allSatisfy { properties[$0] != nil })
            let phaseDef = try #require(defs["phase"] as? [String: Any])
            let phaseValues = try #require(phaseDef["enum"] as? [String])
            #expect(phaseValues == CBv2EngineProfilePhase.allCases.map(\.rawValue))
            let eventDef = try #require(defs["event"] as? [String: Any])
            let eventValues = try #require(eventDef["enum"] as? [String])
            #expect(eventValues == CBv2EngineProfileEvent.allCases.map(\.rawValue))
            #expect(phaseValues == phaseValues.sorted())
            #expect(eventValues == eventValues.sorted())

            let profiler = CBv2EngineProfiler(configuration: .init(), scopeStartedNanos: 1)
            profiler.record(.engineStep, nanos: 9)
            profiler.increment(.tick)
            let counters = CBv2EngineProfileCounters(
                plannedRows: 1, plannedTokens: 2, stepsExecuted: 3, chainedSteps: 4,
                preemptions: 5, stepWallNanosTotal: 6, decodeRowsTotal: 7,
                layerSubmissionScopeSteps: 8, layerSubmissionPromptStepsKept: 9,
                certifiedTokenSteps: 10, certifiedTokenRows: 11, offsetChainEvalSteps: 12)
            let mtp = CBv2EngineProfileMTPCounters(
                active: true, rounds: 1, seedSteps: 2, draftedTokens: 3, acceptedTokens: 4,
                emittedTokens: 5, earlyDraftSubmissions: 6, batchedDraftSteps: 7,
                prefoldWindows: 8, rectangularVerificationRounds: 9,
                serialVerificationRounds: 10)
            let packed = CBv2EngineProfilePackedPrefillCounters(
                supported: true, groupsExecuted: 2, rowsExecuted: 3)
            let receipt = profiler.snapshot(
                complete: true, counters: counters, mtp: mtp, packedPrefill: packed, now: 5)
            let object = try receiptFromJSON(try receipt.jsonData())
            #expect(Set(object.keys) == Set(properties.keys))
            #expect(Set(required).isSubset(of: Set(object.keys)))

            let disabled = try receiptFromJSON(try CBv2EngineProfileReceipt.disabled.jsonData())
            #expect(Set(disabled.keys).isSubset(of: Set(properties.keys)))
            #expect(Set(required).isSubset(of: Set(disabled.keys)))

            let nested: [(String, String)] = [
                ("phases", "phaseSummary"), ("events", "eventCount"), ("counters", "counters"),
                ("mtp", "mtpCounters"), ("packedPrefill", "packedPrefillCounters"),
                ("bounds", "bounds"), ("provenance", "provenance"),
            ]
            for (key, defName) in nested {
                let def = try #require(defs[defName] as? [String: Any])
                let defProperties = try #require(def["properties"] as? [String: Any])
                let defRequired = try #require(def["required"] as? [String])
                #expect(defRequired.allSatisfy { defProperties[$0] != nil })
                if key == "phases" || key == "events" {
                    let property = try #require(properties[key] as? [String: Any])
                    let items = try #require(property["items"] as? [String: Any])
                    #expect(items["$ref"] as? String == "#/$defs/\(defName)")
                    let first = try #require((object[key] as? [[String: Any]])?.first)
                    #expect(Set(first.keys) == Set(defProperties.keys))
                    #expect(Set(defRequired).isSubset(of: Set(first.keys)))
                } else {
                    let value = try #require(object[key] as? [String: Any])
                    #expect(Set(value.keys) == Set(defProperties.keys))
                    #expect(Set(defRequired).isSubset(of: Set(value.keys)))
                }
            }
        }
    }
}
