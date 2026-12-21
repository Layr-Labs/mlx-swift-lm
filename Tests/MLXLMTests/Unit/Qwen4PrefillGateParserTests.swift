import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {
    @Suite("Qwen4 prefill gate parsers")
    struct Qwen4PrefillGateParserTests {
        private static let defaultOffKeys = [
            "DARKBLOOM_QWEN4_GDN_HALF_OUT_V2", "DARKBLOOM_QWEN4_GDN_HALF_OUT_JOIN",
            "DARKBLOOM_QWEN4_GDN_PREFILL_FGATES", "DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_V2",
            "DARKBLOOM_QWEN4_PREFILL_DENSE_TALL", "DARKBLOOM_QWEN4_PREFILL_DENSE_V2",
            "DARKBLOOM_QWEN4_PREFILL_DENSE_GDN_IN_TILES", "DARKBLOOM_QWEN4_QSA_FUSED_GATED",
            "DARKBLOOM_QWEN4_MOE_COMBINE_VEC8", "DARKBLOOM_QWEN4_PFMOE_PANELS",
            "DARKBLOOM_QWEN4_PFMOE_AHEAD",
        ]

        private static var defaultOffKeysAreUnset: Bool {
            for key in defaultOffKeys {
                let raw = ProcessInfo.processInfo.environment[key]?
                    .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
                if !raw.isEmpty && !["0", "false", "off", "no"].contains(raw) {
                    return false
                }
            }
            return true
        }

        @Test func testHalfOutModeIsStrictOffByDefault() {
            let off: [String?] = [nil, "", " ", "0", "off", "false", "no", "OFF", "bogus"]
            for raw in off {
                #expect(Qwen4ExpGDNHalfOut.parseMode(raw) == "off", "raw=\(raw ?? "nil")")
            }
            for raw in ["1", "true", "on", "yes", "race", "auto", "TRUE", " Race "] {
                #expect(Qwen4ExpGDNHalfOut.parseMode(raw) == "race", "raw=\(raw)")
            }
            for raw in ["force", "FORCE", " force "] {
                #expect(Qwen4ExpGDNHalfOut.parseMode(raw) == "force", "raw=\(raw)")
            }
            let optOut: [String?] = [nil, "", "0", "off", "false", "no", "bogus"]
            for raw in optOut {
                #expect(!Qwen4ExpGDNHalfOut.parseOptIn(raw), "raw=\(raw ?? "nil")")
            }
            for raw in ["1", "true", "on", "yes", "force", "race", "auto"] {
                #expect(Qwen4ExpGDNHalfOut.parseOptIn(raw), "raw=\(raw)")
            }
        }

        @Test func testGDNPrefillFGatesMode() {
            for raw: String? in [nil, "", "0", "off", "false", "no", "xor8", "xor16", "bogus"] {
                #expect(Qwen4ExpGDNPrefillSeq.parseMode(raw) == "off", "raw=\(raw ?? "nil")")
            }
            for raw in ["1", "true", "on", "yes", "race", "auto"] {
                #expect(Qwen4ExpGDNPrefillSeq.parseMode(raw) == "race", "raw=\(raw)")
            }
            for raw in ["force", "pair2", "PAIR2"] {
                #expect(Qwen4ExpGDNPrefillSeq.parseMode(raw) == "force", "raw=\(raw)")
            }
        }

        @Test func testPrefillDenseModesAndTiles() {
            for raw: String? in [nil, "", "0", "off", "false", "no", "bogus"] {
                #expect(Qwen4ExpPrefillDense.parseMode(raw) == "off", "raw=\(raw ?? "nil")")
                #expect(
                    Qwen4ExpPrefillDense.parseTileSetting(raw) == "off", "raw=\(raw ?? "nil")")
            }
            for raw in ["1", "true", "on", "yes", "race", "auto"] {
                #expect(Qwen4ExpPrefillDense.parseMode(raw) == "race", "raw=\(raw)")
                #expect(Qwen4ExpPrefillDense.parseTileSetting(raw) == "race", "raw=\(raw)")
            }
            #expect(Qwen4ExpPrefillDense.parseMode("force") == "force")
            #expect(Qwen4ExpPrefillDense.parseTileSetting("128x32") == "128x32")
            #expect(Qwen4ExpPrefillDense.parseTileSetting("256x32") == "256x32")
            #expect(Qwen4ExpPrefillDense.parseTileSetting("64x16") == "off")
            #expect(Qwen4ExpPrefillDense.incumbentTile.bm == 64)
            #expect(Qwen4ExpPrefillDense.incumbentTile.sm == 16)
        }

        @Test func testFusionModesAreStrictOffByDefault() {
            for raw: String? in [nil, "", "0", "off", "false", "no", "bogus"] {
                #expect(
                    CBv2Qwen4CausalSoftmax.parseFusedGatedMode(raw) == "off",
                    "raw=\(raw ?? "nil")")
                #expect(
                    Qwen4ExpMoEPrefillCombine.parseMode(raw) == "off", "raw=\(raw ?? "nil")")
            }
            for raw in ["1", "true", "on", "yes", "race", "auto"] {
                #expect(CBv2Qwen4CausalSoftmax.parseFusedGatedMode(raw) == "race", "raw=\(raw)")
                #expect(Qwen4ExpMoEPrefillCombine.parseMode(raw) == "race", "raw=\(raw)")
            }
            #expect(CBv2Qwen4CausalSoftmax.parseFusedGatedMode("force") == "force")
            #expect(Qwen4ExpMoEPrefillCombine.parseMode("force") == "force")
        }

        /// Masked-softmax precheck wiring: unset keeps the combined tree's dormant
        /// base path out of the default load; an explicit base opt-in arms only the
        /// base check; QSA_FUSED_GATED prechecks independently and survives
        /// QSA_MASKED_SOFTMAX=0.
        @Test func testQSAMaskedSoftmaxAndFusedGatedPrechecksAreDecoupled() {
            #expect(
                !CBv2Qwen4CausalSoftmax.shouldPrecheck(
                    enabled: true, fusedGated: false, maskedExplicit: false))
            #expect(
                CBv2Qwen4CausalSoftmax.shouldPrecheck(
                    enabled: true, fusedGated: false, maskedExplicit: true))
            #expect(
                CBv2Qwen4CausalSoftmax.shouldPrecheck(
                    enabled: true, fusedGated: true, maskedExplicit: false))
            #expect(
                CBv2Qwen4CausalSoftmax.shouldPrecheck(
                    enabled: false, fusedGated: true, maskedExplicit: false))
            #expect(
                !CBv2Qwen4CausalSoftmax.shouldPrecheck(
                    enabled: false, fusedGated: false, maskedExplicit: true))
            for raw: String? in [nil, "", "0", "off", "false", "no", "bogus"] {
                #expect(
                    !CBv2Qwen4CausalSoftmax.parseMaskedSoftmaxExplicit(raw),
                    "raw=\(raw ?? "nil")")
            }
            for raw in ["1", "true", "on", "yes", "race", "auto", "force", " ON "] {
                #expect(
                    CBv2Qwen4CausalSoftmax.parseMaskedSoftmaxExplicit(raw), "raw=\(raw)")
            }
        }

        /// Isolated GDN GDN_PREFILL_FGATES / HALF_OUT measurements need the exact
        /// blocked recurrence: the pipelined whole path makes the split check skip.
        @Test func testGDNExactBlockedPrerequisites() {
            for (fusions, blocked, pipelined) in [
                (true, true, false), (true, true, true), (true, false, false),
                (false, true, false), (false, false, true),
            ] {
                #expect(
                    Qwen4ExpGDNPrefillSeq.sharedPathGate(
                        fusions: fusions, blockedSeq: blocked, pipelined: pipelined)
                        == (fusions && blocked && !pipelined),
                    "fusions=\(fusions) blocked=\(blocked) pipelined=\(pipelined)")
            }
            for (inexact, pipelined, geometry) in [
                (true, true, true), (true, true, false), (true, false, true),
                (false, true, true), (false, false, false),
            ] {
                #expect(
                    Qwen4ExpGDNPrefill.splitCheckSkippedForPipelined(
                        inexactPrefill: inexact, pipelined: pipelined, geometry: geometry)
                        == (inexact && pipelined && geometry),
                    "inexact=\(inexact) pipelined=\(pipelined) geometry=\(geometry)")
            }
        }

        /// Panel probes and packing require both PFMOE_PANELS and its PFMOE_AHEAD
        /// master; PFMOE_PANELS alone must not allocate or collect.
        @Test func testPFMOEPanelsRequireAheadMaster() {
            #expect(Qwen4ExpPrefillMoEAhead.collectPanelsWhen(master: true, panels: true))
            #expect(!Qwen4ExpPrefillMoEAhead.collectPanelsWhen(master: false, panels: true))
            #expect(!Qwen4ExpPrefillMoEAhead.collectPanelsWhen(master: true, panels: false))
            #expect(!Qwen4ExpPrefillMoEAhead.collectPanelsWhen(master: false, panels: false))
        }

        /// Default-OFF purity: with every new prefill key unset the process-level
        /// switches resolve off (no prechecks, warm-ups, or self-checks).
        @Test(.enabled(if: Qwen4PrefillGateParserTests.defaultOffKeysAreUnset))
        func testProcessDefaultsAreOffWhenKeysUnset() {
            #expect(Qwen4ExpGDNHalfOut.v2Mode == "off")
            #expect(!Qwen4ExpGDNHalfOut.joinEnabled)
            #expect(Qwen4ExpGDNPrefillSeq.fgatesMode == "off")
            #expect(Qwen4ExpPrefillDense.tallMode == "off")
            #expect(Qwen4ExpPrefillDense.v2Mode == "off")
            #expect(!Qwen4ExpPrefillDense.tileRace)
            #expect(CBv2Qwen4CausalSoftmax.fusedGatedMode == "off")
            #expect(Qwen4ExpMoEPrefillCombine.vec8Mode == "off")
            #expect(!Qwen4ExpPrefillMoEAhead.panelsEnabled)
            #expect(!Qwen4ExpPrefillMoEAhead.master)
            #expect(!Qwen4ExpPrefillMoEAhead.collectPanels)
        }
    }
}
