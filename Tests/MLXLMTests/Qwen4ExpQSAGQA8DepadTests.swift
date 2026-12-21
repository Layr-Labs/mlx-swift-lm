import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

/// W23-01: default-OFF GQA 8 QSA half-warp / score-bank de-padding. Exact
/// scope only (`DARKBLOOM_QWEN4_QSA_GQA8_DEPAD=1`, `qwen4_moe`/`qwen4_moe_text`,
/// Apple M5 Ultra `applegpu_g17d`); every other value/model/chip/geometry uses
/// the parent `H_PAD=16`, `WM=2` sources byte for byte.
@Suite("W23-01 QSA GQA 8 de-padding")
struct Qwen4ExpQSAGQA8DepadTests {
    typealias Depad = Qwen4ExpQSAGQA8Depad
    static let ultra = "Apple M5 Ultra"
    static let arch = "applegpu_g17d"

    @Test func keyAndExactScopeDefaultOff() {
        #expect(Depad.key == "DARKBLOOM_QWEN4_QSA_GQA8_DEPAD")
        #expect(Depad.key == Qwen4ExpProductionArms.qsaGQA8DepadKey)
        #expect(Qwen4ExpProductionArms.managedKeys.contains(Depad.key))
        #expect(!Depad.active(
            modelType: "qwen4_moe", environment: [:], gpu: Self.ultra,
            architecture: Self.arch))
        let on = [Depad.key: "1"]
        for model in ["qwen4_moe", "qwen4_moe_text"] {
            #expect(Depad.active(
                modelType: model, environment: on, gpu: Self.ultra, architecture: Self.arch))
            #expect(Qwen4ExpProductionGates.qsaGQA8DepadActive(
                modelType: model, environment: on, gpu: Self.ultra,
                architecture: Self.arch))
        }
        #expect(Depad.active(
            modelType: "qwen4_moe", environment: [Depad.key: " 1 "], gpu: Self.ultra,
            architecture: Self.arch))
        for raw in ["0", "false", "no", "off", "true", "yes", "on", "2", "bogus", ""] {
            #expect(!Depad.active(
                modelType: "qwen4_moe", environment: [Depad.key: raw], gpu: Self.ultra,
                architecture: Self.arch), "\(raw)")
        }
        for model in ["qwen4_moe_mtp", "qwen4_exp", "qwen4_exp_text", "qwen3_moe", "", nil] {
            #expect(!Depad.active(
                modelType: model, environment: on, gpu: Self.ultra,
                architecture: Self.arch), "\(model ?? "nil")")
        }
        for (gpu, architecture) in [
            ("Apple M5 Max", "applegpu_g17s"), ("Apple M5 Pro", "applegpu_g17s"),
            ("Apple M5 Ultra", "applegpu_g17s"), ("Apple M5 Ultra", ""),
            ("", "applegpu_g17d"),
        ] {
            #expect(!Depad.active(
                modelType: "qwen4_moe", environment: on, gpu: gpu,
                architecture: architecture), "\(gpu)/\(architecture)")
        }
    }

    @Test func geometryGuardsAndParentFallback() {
        #expect(Depad.geometryGuard(gqa: 8, kvHeads: 2, headDim: 256))
        #expect(!Depad.geometryGuard(gqa: 12, kvHeads: 2, headDim: 256))
        #expect(!Depad.geometryGuard(gqa: 8, kvHeads: 4, headDim: 256))
        #expect(!Depad.geometryGuard(gqa: 8, kvHeads: 2, headDim: 128))
        #expect(Depad.hPad(gqa: 8, enabled: true) == 8)
        #expect(Depad.hPad(gqa: 8, enabled: false) == 16)
        #expect(Depad.hPad(gqa: 12, enabled: true) == 16)
        #expect(Depad.warps(gqa: 8, enabled: true) == 1)
        #expect(Depad.warps(gqa: 8, enabled: false) == 2)
        #expect(Depad.warps(gqa: 12, enabled: true) == 2)
    }

    @Test func steelPrefixOnlyChangesPadAndWarpsForActiveGQA8() {
        for qkOnly in [false, true] {
            let parent = qwen4SparseGQASteelPrefix(qkOnly: qkOnly, gqa: 8)
            #expect(Depad.steelPrefix(qkOnly: qkOnly, gqa: 8, depad: false) == parent)
            let active = Depad.steelPrefix(qkOnly: qkOnly, gqa: 8, depad: true)
            #expect(active.contains("constexpr int H_PAD = 8;"))
            #expect(active.contains("constexpr int WM = 1;"))
            #expect(!active.contains("constexpr int H_PAD = 16;"))
            #expect(!active.contains("constexpr int WM = 2;"))
            #expect(active.contains("constexpr int tgp_size = WM * 32;"))
            #expect(active.contains("threadgroup T Qs[H_PAD * LDQ];"))
        }
        let parent12 = qwen4SparseGQASteelPrefix(qkOnly: false, gqa: 12)
        #expect(Depad.steelPrefix(qkOnly: false, gqa: 12, depad: true) == parent12)
        #expect(parent12.contains("constexpr int H_PAD = 16;"))
        #expect(parent12.contains("constexpr int WM = 2;"))
    }

    @Test func parallelQSASourcesKeepParentBytesOffAndDepadGeometryOn() {
        #expect(
            Qwen4ExpParallelQSA.scoresSource(gqa: 8, depad: false)
                == Qwen4ExpParallelQSA.scoresSource(gqa: 8))
        #expect(
            Qwen4ExpParallelQSA.valuesSource(gqa: 8, depad: false)
                == Qwen4ExpParallelQSA.valuesSource(gqa: 8))
        let parentScores = Qwen4ExpParallelQSA.scoresSource(gqa: 8)
        let parentValues = Qwen4ExpParallelQSA.valuesSource(gqa: 8)
        #expect(parentScores.contains("constexpr int H_PAD = 16;"))
        #expect(parentScores.contains("constexpr int WM = 2;"))
        #expect(parentValues.contains("constexpr int H_PAD = 16;"))
        #expect(parentValues.contains("constexpr int WM = 2;"))
        let depadScores = Qwen4ExpParallelQSA.scoresSource(gqa: 8, depad: true)
        let depadValues = Qwen4ExpParallelQSA.valuesSource(gqa: 8, depad: true)
        #expect(depadScores.contains("constexpr int H_PAD = 8;"))
        #expect(depadScores.contains("constexpr int WM = 1;"))
        #expect(depadValues.contains("constexpr int H_PAD = 8;"))
        #expect(depadValues.contains("constexpr int WM = 1;"))
        #expect(depadScores.contains("short2(BK - sn, H_PAD - (tm + sm))"))
        #expect(depadValues.contains("constexpr int tgp_size = WM * 32;"))
        #expect(
            Qwen4ExpParallelQSA.scoresSource(gqa: 12, depad: true)
                == Qwen4ExpParallelQSA.scoresSource(gqa: 12))
        #expect(
            Qwen4ExpParallelQSA.valuesSource(gqa: 12, depad: true)
                == Qwen4ExpParallelQSA.valuesSource(gqa: 12))
    }

    @Test func decodePVSourcesParameterizeHeadPadAndWarps() {
        let parentScores = Qwen4ExpDecodePV.scoresSource(gqa: 8)
        let parentValues = Qwen4ExpDecodePV.valuesSource(gqa: 8)
        let parentGated = Qwen4ExpDecodePV.valuesSource(gqa: 8, gated: true)
        let parentTilePos = Qwen4ExpDecodePV.valuesTilePosSource(gqa: 8)
        #expect(Qwen4ExpDecodePV.scoresSource(gqa: 8, depad: false) == parentScores)
        #expect(Qwen4ExpDecodePV.valuesSource(gqa: 8, depad: false) == parentValues)
        #expect(Qwen4ExpDecodePV.valuesSource(gqa: 8, gated: true, depad: false) == parentGated)
        #expect(Qwen4ExpDecodePV.valuesTilePosSource(gqa: 8, depad: false) == parentTilePos)
        for source in [parentScores, parentValues, parentGated, parentTilePos] {
            #expect(source.contains("constexpr int H_PAD = 16;"))
            #expect(source.contains("constexpr int WM = 2;"))
        }
        let depadSources = [
            Qwen4ExpDecodePV.scoresSource(gqa: 8, depad: true),
            Qwen4ExpDecodePV.valuesSource(gqa: 8, depad: true),
            Qwen4ExpDecodePV.valuesSource(gqa: 8, gated: true, depad: true),
            Qwen4ExpDecodePV.valuesTilePosSource(gqa: 8, depad: true),
        ]
        for source in depadSources {
            #expect(source.contains("constexpr int H_PAD = 8;"))
            #expect(source.contains("constexpr int WM = 1;"))
            #expect(!source.contains("constexpr int H_PAD = 16;"))
            #expect(!source.contains("constexpr int WM = 2;"))
        }
        #expect(
            Qwen4ExpDecodePV.scoresSource(gqa: 12, depad: true)
                == Qwen4ExpDecodePV.scoresSource(gqa: 12))
        #expect(
            Qwen4ExpDecodePV.valuesSource(gqa: 12, depad: true)
                == Qwen4ExpDecodePV.valuesSource(gqa: 12))
        #expect(
            Qwen4ExpDecodePV.valuesTilePosSource(gqa: 12, depad: true)
                == Qwen4ExpDecodePV.valuesTilePosSource(gqa: 12))
    }

    /// Runs only when the parity gate asks for it on a GPU; compares every
    /// active GQA 8 batched row kernel against the parent one-row kernels
    /// bit for bit (uint16) across partitions, widths 1 and 4, and gqa 12.
    @Test func optInGPUKernelParityCheck() {
        guard
            ProcessInfo.processInfo.environment["W2301_QSA_GQA8_DEPAD_GPU_PARITY"] == "1",
            Device.defaultDevice().deviceType == .gpu
        else { return }
        for partitions in [1, 2, 4, 8, 16, 32] {
            #expect(
                Qwen4ExpBatchedSparseQSA.check(
                    gqa: 8, dtype: .bfloat16, partitions: partitions, depad: true),
                "partitions=\(partitions)")
        }
        #expect(
            Qwen4ExpBatchedSparseQSA.check(
                gqa: 8, dtype: .bfloat16, partitions: 32,
                rowOffsets: [2_051, 16_389], width: 4, depad: true))
        #expect(
            Qwen4ExpBatchedSparseQSA.check(
                gqa: 8, dtype: .bfloat16, partitions: 32,
                rowOffsets: [2_051, 4_442, 9_003, 16_389, 33_000], depad: true))
        #expect(
            Qwen4ExpBatchedSparseQSA.check(
                gqa: 12, dtype: .bfloat16, partitions: 32, depad: true))
    }
}
