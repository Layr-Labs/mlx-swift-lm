import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {
    @Suite("Qwen4 kernel table: a listed GPU times nothing at load")
    struct Qwen4ExpKernelTableTests {
        typealias Table = Qwen4ExpKernelTable
        struct Timed: Error {}
        private static let listed = Table.tables.keys.sorted()

        @Test func onlyAListedGPUSettlesEveryChoice() {
            #expect(Self.listed == ["Apple M5 Max", "Apple M5 Ultra"])
            for gpu in Self.listed {
                let table = Table.resolve(gpu: gpu, environment: [:])
                #expect(table.complete)
                #expect(table.answer("plane head v3 f16 rows=2") == true)
                #expect(table.answer("expert front single-dedup vs folded-lanes rows=3") == false)
                #expect(table.answer("a kernel nobody measured") == false)
            }
            for gpu in ["Apple M4 Max", "Apple M5 Ultra Next", "Apple M3 Ultra", ""] {
                let table = Table.resolve(gpu: gpu, environment: [:])
                #expect(!table.complete, "\(gpu)")
                #expect(table.answer("6-bit head rows=2") == true, "\(gpu)")
                #expect(table.answer("plane head v3 f16 rows=2") == nil, "\(gpu)")
            }
        }

        /// The rollback gives a listed GPU what every other GPU gets.
        @Test func rollbackAndOverride() {
            let gpu = "Apple M5 Ultra"
            let elsewhere = Table.resolve(gpu: "Apple M3 Ultra", environment: [:])
            for off in ["0", " off ", "FALSE", "no"] {
                let env = ["DARKBLOOM_QWEN4_KERNEL_CHOICE_TABLE": off]
                for gpu in Self.listed {
                    #expect(Table.resolve(gpu: gpu, environment: env) == elsewhere, "\(gpu) \(off)")
                }
            }
            for on in ["1", "", "on", "junk"] {
                let env = ["DARKBLOOM_QWEN4_KERNEL_CHOICE_TABLE": on]
                #expect(Table.resolve(gpu: gpu, environment: env).complete, "\(on)")
            }
            let pins = "DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS"
            #expect(
                Table.resolve(gpu: gpu, environment: [pins: "0"])
                    == Table(choices: [:], complete: false))
            #expect(
                Table.resolve(gpu: gpu, environment: [pins: " a rows=2=1;b=0;junk "])
                    == Table(choices: ["a rows=2": true, "b": false], complete: false))
            #expect(Table.resolve(gpu: gpu, environment: [pins: " "]).complete)
        }

        /// The shared entries hold on an M5 Ultra except where a measurement there disagrees.
        @Test func theUltraTableChangesOnlyMeasuredEntries() {
            let shared = Table.resolve(gpu: "Apple M3 Ultra", environment: [:]).choices
            let ultra = Table.resolve(gpu: "Apple M5 Ultra", environment: [:]).choices
            #expect(
                shared.filter { ultra[$0.key] != $0.value } == [
                    "draft Q4 tail=true confidence=false": false,
                    "draft Q4 tail=true confidence=true": false,
                    "6-bit head rows=3 prep vs packed": true,
                ])
        }

        /// The M5 Max's own entries only add to the shared ones, and reach no other GPU.
        @Test func theMaxTableStaysOnTheMax() {
            let shared = Table.resolve(gpu: "Apple M3 Ultra", environment: [:]).choices
            let max = Table.resolve(gpu: "Apple M5 Max", environment: [:]).choices
            #expect(shared.allSatisfy { max[$0.key] == $0.value })
            #expect(max.count == shared.count + 43)
            #expect(max["mtp fuse mlp_residual+final_hc T=1"] == true)
            let ultra = Table.resolve(gpu: "Apple M5 Ultra", environment: [:])
            #expect(ultra.choices["mtp fuse mlp_residual+final_hc T=1"] == nil)
            #expect(shared["mtp fuse mlp_residual+final_hc T=1"] == nil)
        }

        /// A complete table answers "original" for whatever it leaves out, so a
        /// kernel that wins on the M5 Ultra must be decided for the M5 Max too:
        /// `true` there, or listed here with the reason why not.
        @Test func noWinnerOfTheUltraIsForgottenOnTheMax() {
            let max = Table.resolve(gpu: "Apple M5 Max", environment: [:])
            let ultra = Table.resolve(gpu: "Apple M5 Ultra", environment: [:]).choices
            #expect(
                Set(ultra.filter { $0.value && max.answer($0.key) != true }.keys) == [
                    "6-bit head rows=1",  // level over 14 loads
                    // Not timed there; `DARKBLOOM_QWEN4_PACKED_HEAD_GROUPS` is an M5 Ultra switch.
                    "6-bit head group rows=4", "6-bit head group rows=6",
                    "6-bit head group rows=8",
                    "draft Q4 tail=true confidence=false",  // slower, a shared entry
                    "draft Q4 tail=true confidence=true",  // slower, a shared entry
                ])
        }

        /// A listed GPU times nothing, so a width without an entry is switched on for nothing.
        @Test func everyWidthOfTheGroupHeadServesOnTheUltra() {
            let ultra = Table.resolve(gpu: "Apple M5 Ultra", environment: [:])
            for rows in Qwen4ExpPackedHead.groupWidths {
                #expect(ultra.answer(Qwen4ExpPackedHead.groupChoice(rows: rows)) == true, "\(rows)")
            }
            #expect(Qwen4ExpPackedHead.groupWidths.contains(6))
        }

        @Test func aLoadSaysWhetherItTimesKernels() {
            for (gpu, off, times) in [
                ("Apple M5 Ultra", nil, false), ("Apple M5 Ultra", "0", true),
                ("Apple M5 Max", nil, false), ("Apple M5 Max", "0", true),
                ("Apple M3 Ultra", nil, true),
            ] as [(String, String?, Bool)] {
                let env = off.map { ["DARKBLOOM_QWEN4_KERNEL_CHOICE_TABLE": $0] } ?? [:]
                Table.$override.withValue(Table.resolve(gpu: gpu, environment: env)) {
                    #expect(Table.timesAtLoad == times, "\(gpu) \(off ?? "unset")")
                }
            }
        }

        @Test func wave6EntriesNeedTheirSwitch() {
            let label = "8-bit verify K=2048 N=12352 rows=2 vec_r2"
            for gpu in ["Apple M5 Ultra", "Apple M5 Max"] {
                let plain = Table.resolve(gpu: gpu, environment: [:])
                let wave6 = Table.resolve(
                    gpu: gpu, environment: ["DARKBLOOM_QWEN4_WAVE6_KERNEL_PINS": "1"])
                #expect(plain.choices[label] == nil)
                #expect(wave6.answer(label) == true)
                #expect(plain.choices["HC upmix pair rows=8"] == false)
                #expect(wave6.answer("HC upmix pair rows=8") == true)
            }
        }

        /// Every trial entry point answers from the table without running either kernel.
        @Test func noTrialRunsOnAListedGPU() throws {
            for gpu in Self.listed {
                try Table.$override.withValue(Table.resolve(gpu: gpu, environment: [:])) {
                    let before = Qwen4ExpKernelTrialClock.reads
                    for (label, want) in [
                        ("plane head v3 f16 rows=2", true), ("a kernel nobody measured", false),
                    ] {
                        let run: (Bool, Int) throws -> [MLXArray] = { _, _ in throw Timed() }
                        let cold: (Bool) throws -> [MLXArray] = { _ in throw Timed() }
                        let answers = [
                            try Qwen4ExpKernelChoice.preferAlternative(label, outputs: 1, run: run),
                            try Qwen4ExpHCPrefillNax.coldRace(label, run: cold).won,
                            try Qwen4ExpPrefillMoEAhead.coldRace(label, run: cold).won,
                        ]
                        #expect(answers == [want, want, want], "\(gpu) \(label)")
                    }
                    #expect(Qwen4ExpKernelTrialClock.reads == before)
                }
            }
            Table.$override.withValue(Table(choices: [:], complete: false)) {
                #expect(throws: Timed.self) {
                    try Qwen4ExpKernelChoice.preferAlternative("a", outputs: 1) { _, _ in
                        throw Timed()
                    }
                }
                #expect(throws: Timed.self) {
                    try Qwen4ExpHCPrefillNax.coldRace("a") { _ in throw Timed() }
                }
            }
        }

        /// A new trial that reads its own clock would bypass the table. Every clock
        /// read in the Qwen4 kernel files is counted here; these only time log lines
        /// and serving, never a choice.
        static let otherClockReads = [
            "Qwen4Exp.swift": 18, "Qwen4ExpCPUPreramp.swift": 1,
            "Qwen4ExpCacheAttention.swift": 2, "Qwen4ExpDecodeProfile.swift": 2,
            "Qwen4ExpDecodeRouting.swift": 2, "Qwen4ExpFinalHCFused.swift": 2,
            "Qwen4ExpFirstUse.swift": 2, "Qwen4ExpGDN3.swift": 2,
            "Qwen4ExpGDNBlocked.swift": 2, "Qwen4ExpGDNDeferred.swift": 2,
            "Qwen4ExpGDNHalfOut.swift": 4, "Qwen4ExpGDNPrefill.swift": 2,
            "Qwen4ExpGDNPrefillSeq.swift": 2, "Qwen4ExpHCCohort.swift": 2,
            "Qwen4ExpHistoryTail.swift": 2, "Qwen4ExpKernelTable.swift": 1,
            "Qwen4ExpLastLayerTail.swift": 6, "Qwen4ExpMTP.swift": 2,
            "Qwen4ExpNAXGateUp.swift": 2, "Qwen4ExpPLEGroupedGather.swift": 2,
            "Qwen4ExpPackedScales.swift": 2, "Qwen4ExpPairExperts.swift": 2,
            "Qwen4ExpPrefillDense.swift": 4, "Qwen4ExpPrefillMoERegFast.swift": 2,
            "Qwen4ExpPromptPair.swift": 2,
            "Qwen4ExpQSASparseSplit.swift": 2, "Qwen4ExpWideSelect.swift": 1,
            "CBv2Qwen4CausalSoftmax.swift": 2, "PagedDirectVectorSDPA.swift": 0,
        ]
        /// Files that time kernels, each of them only after asking the table.
        static let trialFiles: Set<String> = [
            "Qwen4ExpKernelChoice.swift", "Qwen4ExpHCPrefillNax.swift",
            "Qwen4ExpPrefillMoEAhead.swift", "Qwen4ExpGDNPrefillSeq.swift",
            "Qwen4ExpQSASparseSplit.swift", "CBv2Qwen4CausalSoftmax.swift",
            "PagedDirectVectorSDPA.swift",
        ]

        @Test func everyKernelTrialAsksTheTable() throws {
            let clocks = try Regex(
                "DispatchTime\\.now|ContinuousClock|SuspendingClock|mach_absolute_time|"
                    + "mach_continuous_time|CFAbsoluteTime|clock_gettime|systemUptime|Date\\(\\)")
            var seen = [String: Int]()
            var trials = Set<String>()
            let libraries = Qwen4KernelVariantGuardTests.root.appendingPathComponent("Libraries")
            let files = try #require(
                FileManager.default.enumerator(at: libraries, includingPropertiesForKeys: nil))
            for case let url as URL in files where url.pathExtension == "swift" {
                let name = url.lastPathComponent
                guard
                    name.hasPrefix("Qwen4") || name.hasPrefix("CBv2Qwen4")
                        || Self.otherClockReads[name] != nil
                else { continue }
                let text = try String(contentsOf: url, encoding: .utf8)
                let reads = text.matches(of: clocks).count
                if reads > 0 || Self.otherClockReads[name] != nil {
                    seen[name, default: 0] += reads
                }
                if name != "Qwen4ExpKernelTable.swift",
                    text.contains("Qwen4ExpKernelTrialClock.now()")
                {
                    trials.insert(name)
                    #expect(text.contains("Qwen4ExpKernelTable.settled("), "\(name)")
                }
            }
            #expect(seen == Self.otherClockReads)
            #expect(trials == Self.trialFiles)
        }
    }
}
