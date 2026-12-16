// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM

extension UnitTests {

    /// Production kill switches, unified `Inkling2Env` parsing, source-level guard
    /// against raw `ProcessInfo.processInfo.environment` reads, M5 NAX hardware gating,
    /// default-off `RegNax`, and `<= 24 KB` threadgroup memory ceilings on M1–M4 fallback.
    @Suite
    struct Inkling2PrefillSwitchesTests {

        /// Source-level guard: every env switch in `Libraries/MLXLLM/Models/Inkling2/`
        /// must go through `Inkling2Env` (zero raw `ProcessInfo.processInfo.environment`
        /// reads outside `Inkling2Env.swift`).
        @Test func noRawProcessInfoEnvironmentReadsOutsideInkling2Env() throws {
            let testsFile = URL(fileURLWithPath: #filePath)
            // Tests/MLXLMTests/Unit/Models/Inkling2PrefillSwitchesTests.swift -> repo root
            let repoRoot =
                testsFile
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .deletingLastPathComponent()
            let inkling2Dir = repoRoot.appendingPathComponent(
                "Libraries/MLXLLM/Models/Inkling2", isDirectory: true)
            let fm = FileManager.default
            let enumerator = try #require(
                fm.enumerator(
                    at: inkling2Dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]))
            var swiftFiles: [URL] = []
            for case let file as URL in enumerator where file.pathExtension == "swift" {
                swiftFiles.append(file)
            }
            #expect(swiftFiles.contains { $0.lastPathComponent == "Inkling2Env.swift" })

            var violations: [String] = []
            for file in swiftFiles where file.lastPathComponent != "Inkling2Env.swift" {
                let text = try String(contentsOf: file, encoding: .utf8)
                for (index, line) in text.components(separatedBy: .newlines).enumerated() {
                    if line.contains("ProcessInfo.processInfo.environment") {
                        let rel = file.path.replacingOccurrences(
                            of: inkling2Dir.path + "/", with: "")
                        violations.append("\(rel):\(index + 1): \(line)")
                    }
                }
            }
            #expect(
                violations.isEmpty,
                "Raw ProcessInfo.processInfo.environment reads outside Inkling2Env.swift:\n\(violations.joined(separator: "\n"))"
            )
        }

        @Test func unifiedInkling2EnvParsing() {
            let key = "DARKBLOOM_INKLING2_TEST_SWITCH"
            // Default-on (opt-out) switches
            #expect(Inkling2Env.bool(key, default: true, environment: [:]))
            #expect(Inkling2Env.bool(key, default: true, environment: [key: "   "]))
            #expect(Inkling2Env.bool(key, default: true, environment: [key: "garbage"]))
            for off in ["0", "false", "FALSE", "off", "OFF", "no", "NO", " 0 ", "\tfalse\n"] {
                #expect(
                    !Inkling2Env.bool(key, default: true, environment: [key: off]), "off=\(off)")
                #expect(
                    !Inkling2Env.bool(key, default: false, environment: [key: off]),
                    "opt-in off=\(off)")
            }
            // Default-off (opt-in) switches
            #expect(!Inkling2Env.bool(key, default: false, environment: [:]))
            #expect(!Inkling2Env.bool(key, default: false, environment: [key: "   "]))
            #expect(!Inkling2Env.bool(key, default: false, environment: [key: "garbage"]))
            for on in ["1", "true", "TRUE", "on", "ON", "yes", "YES", " 1 ", "\ttrue\n"] {
                #expect(Inkling2Env.bool(key, default: true, environment: [key: on]), "on=\(on)")
                #expect(
                    Inkling2Env.bool(key, default: false, environment: [key: on]),
                    "opt-in on=\(on)")
            }

            // Numeric & string helpers trim whitespace consistently.
            #expect(Inkling2Env.int(key, environment: [key: " 42\n"]) == 42)
            #expect(Inkling2Env.int(key, environment: [key: "nope"]) == nil)
            #expect(Inkling2Env.int(key, default: 7, environment: [key: "  "]) == 7)
            #expect(Inkling2Env.float(key, environment: [key: " 2.5 "]) == 2.5)
            #expect(Inkling2Env.double(key, environment: [key: " 3.25 "]) == 3.25)
            #expect(Inkling2Env.string(key, default: "small", environment: [key: "  "]) == "small")
            #expect(Inkling2Env.string(key, default: "small", environment: [key: " all "]) == "all")
            #expect(!Inkling2Env.isSet(key, environment: [key: "  "]))
            #expect(Inkling2Env.isSet(key, environment: [key: "0"]))
            #expect(
                Inkling2Env.firstRaw(["K1", "K2"], environment: ["K1": " ", "K2": " mlx "]) == "mlx"
            )
        }

        @Test func killSwitchEnvironmentParsingAndRegNaxDefaultOff() {
            let defaultOnKeys = [
                Inkling2PrefillSwitches.naxPrefillKey,
                Inkling2PrefillSwitches.stageFusionKey,
                Inkling2PrefillSwitches.exactRouterKey,
            ]
            for key in defaultOnKeys {
                #expect(Inkling2PrefillSwitches.envFlag(key, environment: [:]), "\(key) unset")
                for off in ["0", "false", "FALSE", "off", "no", " 0 "] {
                    #expect(
                        !Inkling2PrefillSwitches.envFlag(key, environment: [key: off]),
                        "\(key)=\(off)")
                    #expect(
                        !Inkling2StageFusion.envFlag(key, environment: [key: off]),
                        "stageFusion.envFlag(\(key)=\(off))")
                }
                for on in ["1", "true", "TRUE", "on", "yes", " 1 "] {
                    #expect(
                        Inkling2PrefillSwitches.envFlag(key, environment: [key: on]),
                        "\(key)=\(on)")
                    #expect(
                        Inkling2StageFusion.envFlag(key, environment: [key: on]),
                        "stageFusion.envFlag(\(key)=\(on))")
                }
            }

            // RegNax is opt-in (default OFF) until d-inference SlotSizingSnapshot budgets it.
            let regKey = Inkling2PrefillSwitches.regNaxKey
            #expect(!Inkling2PrefillSwitches.envFlag(regKey, default: false, environment: [:]))
            #expect(
                Inkling2PrefillSwitches.envFlag(regKey, default: false, environment: [regKey: "1"]))
            #expect(
                Inkling2PrefillSwitches.envFlag(
                    regKey, default: false, environment: [regKey: " true "]))
            #expect(
                !Inkling2PrefillSwitches.envFlag(
                    regKey, default: false, environment: [regKey: " 0 "]))
            // Verify RegNax active gating deterministically via @TaskLocal overrides
            // regardless of ambient process environment.
            Inkling2MoEPrefill.$regNaxOverride.withValue(false) {
                #expect(!Inkling2MoEPrefill.regNaxActive)
            }
            Inkling2PrefillSwitches.$naxPrefillOverride.withValue(false) {
                Inkling2MoEPrefill.$regNaxOverride.withValue(true) {
                    #expect(!Inkling2MoEPrefill.regNaxActive)
                }
            }
            // Wide-strip prefill modes are opt-in (default OFF).
            #expect(
                !Inkling2Env.bool(
                    "DARKBLOOM_INKLING2_PREFILL_WIDE", default: false, environment: [:]))
            #expect(
                !Inkling2Env.bool(
                    "DARKBLOOM_INKLING2_PREFILL_WIDE_MX", default: false, environment: [:]))
            // Exact weight cache defaults ON and honors DARKBLOOM_INKLING2_EXACT_WEIGHT_CACHE=0.
            #expect(
                Inkling2Env.bool(
                    "DARKBLOOM_INKLING2_EXACT_WEIGHT_CACHE", default: true, environment: [:]))
            #expect(
                !Inkling2Env.bool(
                    "DARKBLOOM_INKLING2_EXACT_WEIGHT_CACHE", default: true,
                    environment: ["DARKBLOOM_INKLING2_EXACT_WEIGHT_CACHE": "0"]))

            // Single canonical definition of DARKBLOOM_INKLING2_PREFILL_CB_OPS:
            // unset or <= 0 resolves to nil (MLX defaults); positive integer resolves to itself.
            let cbKey = Inkling2PrefillSwitches.prefillCommandBufferOperationsKey
            #expect(
                Inkling2PrefillSwitches.parsePrefillCommandBufferOperations(environment: [:]) == nil
            )
            #expect(
                Inkling2PrefillSwitches.parsePrefillCommandBufferOperations(
                    environment: [cbKey: "0"]) == nil)
            #expect(
                Inkling2PrefillSwitches.parsePrefillCommandBufferOperations(
                    environment: [cbKey: " -4 "]) == nil)
            #expect(
                Inkling2PrefillSwitches.parsePrefillCommandBufferOperations(
                    environment: [cbKey: " 400 "]) == 400)
        }

        @Test func taskLocalKillSwitchesDisableTargets() {
            Inkling2PrefillSwitches.$naxPrefillOverride.withValue(false) {
                #expect(!Inkling2PrefillSwitches.naxPrefillActive)
                #expect(!Inkling2MoEPrefill.active)
                #expect(!Inkling2MoEPrefill.regNaxActive)
                #expect(!Inkling2PrefillGEMM.active)
                #expect(!Inkling2PrefillGEMM.fastActive)
                #expect(Inkling2ExactFP32.certRouterMode == 0)
            }

            Inkling2PrefillSwitches.$exactRouterOverride.withValue(false) {
                #expect(!Inkling2PrefillSwitches.exactRouterActive)
                #expect(Inkling2ExactFP32.certRouterMode == 0)
            }

            Inkling2StageFusion.$override.withValue(false) {
                #expect(!Inkling2StageFusion.active)
                #expect(!Inkling2ProjectionFusion.active)
            }
        }

        @Test func nonNAXHardwareGatesDisableNAXAndCapThreadgroupMemoryAt24KB() {
            let limit = Inkling2PrefillSwitches.nonNAXThreadgroupLimit
            #expect(limit == 24_576)

            // Unconditionally exercise non-NAX hardware gates via @TaskLocal override
            // so M1–M4 and M5 CI hosts both verify the exact gate invariants.
            Inkling2PrefillSwitches.$isNAXAvailableOverride.withValue(false) {
                #expect(!Inkling2PrefillSwitches.isNAXAvailable)
                #expect(!Inkling2MoEPrefill.isNAXAvailable)
                #expect(!Inkling2PrefillGEMM.isNAXAvailable)
                #expect(!Inkling2MoEPrefill.active)
                #expect(!Inkling2MoEPrefill.regNaxActive)
                #expect(!Inkling2PrefillGEMM.active)
                #expect(Inkling2ExactFP32.certRouterMode == 0)
                #expect(!Inkling2ExactFP32.routerDbufEnabled)
                #expect(Inkling2ExactFP32.threadgroupByteLimit == limit)
                #expect(Inkling2PrefillGEMM.alignNPadStep == 128)
            }

            // Tile.valid rejects depth == 32 && padding == 0 (which would OOB store_swiz XOR swizzle).
            #expect(
                !Inkling2MoEPrefill.Tile(
                    rows: 64, columns: 64, depth: 32, rowGroups: 2, columnGroups: 2, padding: 0
                ).valid)
            #expect(
                Inkling2MoEPrefill.Tile(
                    rows: 64, columns: 64, depth: 32, rowGroups: 2, columnGroups: 2, padding: 8
                ).valid)

            // Every default ExactFP32 tile chosen under the 24 KB M1–M4 budget
            // must stay strictly <= 24,576 bytes across router, loop, and gate shapes,
            // computed from the same TileTGLayout constants interpolated into tiledKernel MSL.
            let outputs = [16, 48, 128, 256, 4608]
            let dtypes: [(DType, DType)] = [
                (.bfloat16, .bfloat16),
                (.float32, .float32),
                (.bfloat16, .float32),
                (.float32, .bfloat16),
            ]
            for n in outputs {
                for (xt, wt) in dtypes {
                    let chosen = Inkling2ExactFP32.tile(
                        outputs: n, inputType: xt, weightType: wt, tgLimit: limit)
                    #expect(chosen.valid)
                    let tgBytes = Inkling2ExactFP32.estimatedThreadgroupBytes(
                        tile: chosen, inputType: xt, weightType: wt, tgLimit: limit,
                        routerDbuf: false)
                    #expect(
                        tgBytes <= limit,
                        "N=\(n) xt=\(xt) wt=\(wt) tile=\(chosen) uses \(tgBytes) B > \(limit) B")
                }
            }

            // Specifically verify FP32×FP32 router falls back from routerWide (25,088 B) to wide (<= 24 KB).
            #expect(
                Inkling2ExactFP32.TileTGLayout.r1Bytes(
                    tile: .routerWide, inputType: .float32, weightType: .float32) > limit)
            let fp32RouterTile = Inkling2ExactFP32.tile(
                outputs: 128, inputType: .float32, weightType: .float32, tgLimit: limit)
            #expect(fp32RouterTile == .wide)
            #expect(
                Inkling2ExactFP32.estimatedThreadgroupBytes(
                    tile: fp32RouterTile, inputType: .float32, weightType: .float32,
                    tgLimit: limit, routerDbuf: false) <= limit)

            // Oversized tile overrides (32 KB > 24 KB) must be rejected under M1–M4's 24 KB budget
            // both by Tile parsing and by tile(outputs:..., tgLimit:).
            #expect(Inkling2ExactFP32.Tile("64x64:64:4x4", maxThreadgroupBytes: limit) == nil)
            #expect(Inkling2ExactFP32.Tile("64x64:64:4x4", maxThreadgroupBytes: 32_768) != nil)
            let oversized = Inkling2ExactFP32.Tile(
                rows: 64, columns: 64, depth: 64, threadRows: 4, threadColumns: 4)
            #expect(!oversized.valid(maxThreadgroupBytes: limit))
            let clamped = Inkling2ExactFP32.$tileOverride.withValue(oversized) {
                Inkling2ExactFP32.tile(
                    outputs: 128, inputType: .bfloat16, weightType: .bfloat16, tgLimit: limit)
            }
            #expect(clamped != oversized)
            #expect(
                Inkling2ExactFP32.estimatedThreadgroupBytes(
                    tile: clamped, inputType: .bfloat16, weightType: .bfloat16, tgLimit: limit,
                    routerDbuf: false) <= limit)

            // Verify Inkling2StageFusion's MSL SY_TG ceiling constant honors the 24 KB M1–M4 cap.
            #expect(Inkling2StageFusion.messageGateNormSyTgLimit == limit)
        }
    }
}
