import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {
    @Suite("Qwen4 prefill selector activation", .serialized)
    struct Qwen4PrefillSelectorActivationTests {
        private static let trackedKeys = [
            "DARKBLOOM_QWEN4_MOE_COMBINE_VEC8", "DARKBLOOM_QWEN4_GDN_HALF_OUT_V2",
            "DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_V2", "DARKBLOOM_QWEN4_GDN_PREFILL_FGATES",
            "DARKBLOOM_QWEN4_PREFILL_DENSE_V2", "DARKBLOOM_QWEN4_PREFILL_DENSE_TALL",
            "DARKBLOOM_QWEN4_PREFILL_DENSE_GDN_IN_TILES",
        ]

        private static var trackedKeysAreUnset: Bool {
            for key in trackedKeys {
                let raw = ProcessInfo.processInfo.environment[key]?
                    .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
                if !raw.isEmpty && !["0", "false", "off", "no"].contains(raw) {
                    return false
                }
            }
            return true
        }

        private static let zero = Qwen4PrefillSelectorActivation.Snapshot(
            moeCombineVec8: 0, gdnHalfOutV2: 0, gdnSlideV2: 0, gdnPair2FGates: 0,
            denseV2: 0, denseTall: 0, denseGdnInTiles: 0)

        /// Deterministic activation is exact `force` only: it never turns on
        /// for unset/off/race words and falls back when the bit check failed or
        /// the shape/context is unqualified.
        @Test func testDeterministicSelectionRequiresForceExactAndQualified() {
            for mode in ["off", "", "0", "race", "auto", "1", "true", "pair2", "bogus"] {
                #expect(
                    !Qwen4PrefillSelectorActivation.deterministicSelection(
                        mode: mode, exact: true, qualified: true),
                    "mode=\(mode)")
            }
            #expect(
                Qwen4PrefillSelectorActivation.deterministicSelection(
                    mode: "force", exact: true, qualified: true))
            #expect(
                !Qwen4PrefillSelectorActivation.deterministicSelection(
                    mode: "force", exact: false, qualified: true))
            #expect(
                !Qwen4PrefillSelectorActivation.deterministicSelection(
                    mode: "force", exact: true, qualified: false))
            #expect(
                !Qwen4PrefillSelectorActivation.deterministicSelection(
                    mode: "force", exact: false, qualified: false))

            #expect(Qwen4ExpMoEPrefillCombine.parseMode("force") == "force")
            #expect(Qwen4ExpGDNHalfOut.parseMode("force") == "force")
            #expect(Qwen4ExpGDNPrefillSeq.parseMode("force") == "force")
            #expect(Qwen4ExpGDNPrefillSeq.parseMode("pair2") == "force")
            #expect(Qwen4ExpPrefillDense.parseMode("force") == "force")
            #expect(Qwen4ExpPrefillDense.parseTileSetting("128x32") == "128x32")
            #expect(Qwen4ExpPrefillDense.parseTileSetting("256x32") == "256x32")
            #expect(Qwen4ExpPrefillDense.parseTileSetting("force") != "128x32")
        }

        /// Counters ignore load-time prechecks and increment only after serving
        /// is armed, per lever, and reset back to zero.
        @Test func testActivationCountersCountOnlyWhileServing() {
            let activation = Qwen4PrefillSelectorActivation.self
            activation.reset()
            activation.setServing(false)
            defer {
                activation.setServing(false)
                activation.reset()
            }
            activation.note(.moeCombineVec8, detail: "load probe")
            activation.note(.denseV2, detail: "load probe")
            #expect(activation.snapshot() == Self.zero)

            activation.setServing(true)
            activation.note(.moeCombineVec8, detail: "tokens=512 hidden=2048 topK=8")
            activation.note(.moeCombineVec8, detail: "second")
            activation.note(.denseV2, detail: "kind=gdn_in rows=256")
            activation.note(.gdnPair2FGates, detail: "tokens=256 keyHeads=16")
            let snap = activation.snapshot()
            #expect(snap.moeCombineVec8 == 2)
            #expect(snap.gdnHalfOutV2 == 0)
            #expect(snap.gdnSlideV2 == 0)
            #expect(snap.gdnPair2FGates == 1)
            #expect(snap.denseV2 == 1)
            #expect(snap.denseTall == 0)
            #expect(snap.denseGdnInTiles == 0)
            #expect(snap.total == 4)
            #expect(snap[.moeCombineVec8] == 2)
            #expect(snap.line.contains("moe_combine_vec8=2"))
            #expect(snap.line.contains("dense_v2=1"))
            #expect(activation.count(.gdnPair2FGates) == 1)

            activation.reset()
            #expect(activation.snapshot() == Self.zero)
        }

        @Test func testActivationLogsOnlyAtPowerOfTwoCounts() {
            let activation = Qwen4PrefillSelectorActivation.self
            #expect(!activation.shouldLog(0))
            for count in [1, 2, 4, 8, 16, 1024] {
                #expect(activation.shouldLog(count), "count=\(count)")
            }
            for count in [3, 5, 6, 7, 9, 15, 1023] {
                #expect(!activation.shouldLog(count), "count=\(count)")
            }
        }

        @Test func testPrefillDenseRowQualificationAndFormPrecedence() {
            #expect(Qwen4ExpPrefillDense.applyRowsQualified(.gdnIn, rows: 512))
            #expect(Qwen4ExpPrefillDense.applyRowsQualified(.gdnIn, rows: 256))
            #expect(!Qwen4ExpPrefillDense.applyRowsQualified(.gdnIn, rows: 128))
            #expect(!Qwen4ExpPrefillDense.applyRowsQualified(.gdnIn, rows: 1))
            #expect(Qwen4ExpPrefillDense.applyRowsQualified(.qsaQ, rows: 512))
            #expect(!Qwen4ExpPrefillDense.applyRowsQualified(.qsaQ, rows: 256))
            #expect(Qwen4ExpPrefillDense.gdnOutRowsQualified(rows: 512))
            #expect(Qwen4ExpPrefillDense.gdnOutRowsQualified(rows: 256))
            #expect(!Qwen4ExpPrefillDense.gdnOutRowsQualified(rows: 128))

            let t128 = Qwen4ExpPrefillDense.forcedTile(for: "128x32")
            let t256 = Qwen4ExpPrefillDense.forcedTile(for: "256x32")
            #expect(t128?.name == "128x32")
            #expect(t256?.name == "256x32")
            #expect(Qwen4ExpPrefillDense.forcedTile(for: "64x16") == nil)
            #expect(Qwen4ExpPrefillDense.forcedTile(for: "off") == nil)

            let incumbent = Qwen4ExpPrefillDense.incumbentTile
            #expect(
                Qwen4ExpPrefillDense.formChoice(
                    kind: .gdnIn, tall: true, v2: false, tile: nil) == .tall)
            #expect(
                Qwen4ExpPrefillDense.formChoice(
                    kind: .gdnIn, tall: true, v2: true, tile: nil) == .v2)
            #expect(
                Qwen4ExpPrefillDense.formChoice(
                    kind: .gdnIn, tall: false, v2: true, tile: t128) == .v2)
            #expect(
                Qwen4ExpPrefillDense.formChoice(
                    kind: .gdnIn, tall: false, v2: true, tile: nil) == .v2)
            #expect(
                Qwen4ExpPrefillDense.formChoice(
                    kind: .gdnIn, tall: false, v2: false, tile: t128) == .tile(t128!))
            #expect(
                Qwen4ExpPrefillDense.formChoice(
                    kind: .gdnIn, tall: false, v2: false, tile: nil) == .base)
            #expect(
                Qwen4ExpPrefillDense.formChoice(
                    kind: .gdnIn, tall: false, v2: false, tile: incumbent) == .base)
            #expect(
                Qwen4ExpPrefillDense.formChoice(
                    kind: .qsaQ, tall: false, v2: false, tile: t128) == .base)
            #expect(
                Qwen4ExpPrefillDense.formChoice(
                    kind: .qsaQ, tall: false, v2: false, tile: nil) == .base)

            #expect(
                Qwen4ExpPrefillDense.tileChoice(
                    forced: t128, verified: [t128!], incumbent: incumbent) == t128)
            #expect(
                Qwen4ExpPrefillDense.tileChoice(
                    forced: t128, verified: [], incumbent: incumbent) == incumbent)
            #expect(
                Qwen4ExpPrefillDense.tileChoice(
                    forced: nil, verified: [t128!], incumbent: incumbent) == incumbent)
            #expect(
                Qwen4ExpPrefillDense.tileChoice(
                    forced: nil, verified: [], incumbent: incumbent) == incumbent)
        }

        @Test func testGDNSelectorShapeQualifications() {
            #expect(Qwen4ExpGDNPrefillSeq.pair2FGatesQualified(tokens: 64))
            #expect(Qwen4ExpGDNPrefillSeq.pair2FGatesQualified(tokens: 256))
            #expect(Qwen4ExpGDNPrefillSeq.pair2FGatesQualified(tokens: 512))
            #expect(!Qwen4ExpGDNPrefillSeq.pair2FGatesQualified(tokens: 63))
            #expect(!Qwen4ExpGDNPrefillSeq.pair2FGatesQualified(tokens: 65))

            #expect(
                Qwen4ExpGDNPrefillPrework.slidingQualified(
                    keyHeads: 16, valueHeads: 32, steps: 64))
            #expect(
                Qwen4ExpGDNPrefillPrework.slidingQualified(
                    keyHeads: 16, valueHeads: 32, steps: 68))
            #expect(
                Qwen4ExpGDNPrefillPrework.slidingQualified(
                    keyHeads: 16, valueHeads: 32, steps: 512))
            #expect(
                !Qwen4ExpGDNPrefillPrework.slidingQualified(
                    keyHeads: 16, valueHeads: 32, steps: 60))
            #expect(
                !Qwen4ExpGDNPrefillPrework.slidingQualified(
                    keyHeads: 16, valueHeads: 32, steps: 65))
            #expect(
                !Qwen4ExpGDNPrefillPrework.slidingQualified(
                    keyHeads: 8, valueHeads: 32, steps: 512))
            #expect(
                !Qwen4ExpGDNPrefillPrework.slidingQualified(
                    keyHeads: 16, valueHeads: 16, steps: 512))
        }

        /// Default-OFF purity: every tracked key unset leaves serving unarmed
        /// and the counters at zero even if called before preparation ends.
        @Test(.enabled(if: Qwen4PrefillSelectorActivationTests.trackedKeysAreUnset))
        func testDefaultOffLeavesServingUnarmedAndCountsZero() {
            let activation = Qwen4PrefillSelectorActivation.self
            activation.reset()
            activation.setServing(false)
            defer {
                activation.setServing(false)
                activation.reset()
            }
            #expect(!activation.anyEnabled)
            activation.beginServingIfEnabled()
            #expect(!activation.isServing)
            activation.note(.moeCombineVec8, detail: "off")
            activation.note(.denseV2, detail: "off")
            #expect(activation.snapshot() == Self.zero)
        }
    }
}
