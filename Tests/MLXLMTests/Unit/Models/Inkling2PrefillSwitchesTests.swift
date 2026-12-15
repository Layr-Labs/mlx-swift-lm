// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM

extension UnitTests {

    /// Production kill switches, M5 NAX hardware gating, and `<= 24 KB`
    /// threadgroup memory ceilings on M1–M4 fallback for the Inkling 2 prefill stack.
    @Suite
    struct Inkling2PrefillSwitchesTests {

        @Test func killSwitchEnvironmentParsing() {
            let keys = [
                Inkling2PrefillSwitches.naxPrefillKey,
                Inkling2PrefillSwitches.stageFusionKey,
                Inkling2PrefillSwitches.exactRouterKey,
            ]
            for key in keys {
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
        }

        @Test func taskLocalKillSwitchesDisableTargets() {
            Inkling2PrefillSwitches.$naxPrefillOverride.withValue(false) {
                #expect(!Inkling2PrefillSwitches.naxPrefillActive)
                #expect(!Inkling2MoEPrefill.active)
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

            if !Inkling2PrefillSwitches.isNAXAvailable {
                #expect(!Inkling2MoEPrefill.isNAXAvailable)
                #expect(!Inkling2PrefillGEMM.isNAXAvailable)
                #expect(!Inkling2MoEPrefill.active)
                #expect(!Inkling2PrefillGEMM.active)
                #expect(Inkling2ExactFP32.certRouterMode == 0)
                #expect(!Inkling2ExactFP32.routerDbufEnabled)
                #expect(Inkling2ExactFP32.threadgroupByteLimit == limit)
            }

            // Every default ExactFP32 tile chosen under the 24 KB M1–M4 budget
            // must stay strictly <= 24,576 bytes across router, loop, and gate shapes.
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
