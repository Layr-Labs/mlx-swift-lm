import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Qwen4 prompt-window router fusion", .serialized)
struct Qwen4PrefillRouterTests {
    private static func parentRoute(_ logits: MLXArray) -> (
        expertIDs: MLXArray, routeScores: MLXArray
    ) {
        let probabilities = MLX.softmax(logits, axis: -1, precise: true)
        return qwen35A3BStockRoute(probabilities, topK: 8, normalize: true)
    }

    private static func bitIdentical(_ a: MLXArray, _ b: MLXArray) -> Bool {
        guard a.dtype == b.dtype, a.shape == b.shape else { return false }
        return a.asType(.float32).asArray(Float.self).map(\.bitPattern)
            == b.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }

    private static func idsEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.asType(.int32).asArray(Int32.self) == b.asType(.int32).asArray(Int32.self)
    }

    private static func tieLogits(rows: Int, magnitude: Float, seed: UInt64) -> MLXArray {
        let raw =
            MLXRandom.normal([1, rows, 256], key: MLXRandom.key(seed))
            .asType(.float32) * magnitude
        return (floor(raw * 4) / 4).asType(.bfloat16)
    }

    @Test func switchIsExactOneOptIn() {
        #expect(Qwen4ExpFusedRouter.prefillFlag == "DARKBLOOM_QWEN4_ROUTER_PREFILL")
        #expect(!Qwen4ExpFusedRouter.prefillEnabled(environment: [:]))
        #expect(
            Qwen4ExpFusedRouter.prefillEnabled(environment: [
                Qwen4ExpFusedRouter.prefillFlag: "1"
            ]))
        #expect(
            Qwen4ExpFusedRouter.prefillEnabled(environment: [
                Qwen4ExpFusedRouter.prefillFlag: " 1\n"
            ]))
        for value in ["", "0", "true", "on", "yes", "2", "01", "1 1"] {
            #expect(
                !Qwen4ExpFusedRouter.prefillEnabled(environment: [
                    Qwen4ExpFusedRouter.prefillFlag: value
                ]), "\(value)")
        }
    }

    @Test func prefillFusionIsOffByDefaultAndRollsBackToParent() throws {
        Qwen4ExpFusedRouter.resetPrefillCallCount()
        for rows in [17, 33, 64, 257] {
            let logits = Self.tieLogits(rows: rows, magnitude: 4, seed: UInt64(9_000 + rows))
            eval(logits)
            let parent = Self.parentRoute(logits)
            let routed = Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                Qwen4ExpFusedRouter.$prefillOverride.withValue(false) {
                    Qwen4ExpPrefillRouter.route(logits)
                }
            }
            eval(parent.expertIDs, parent.routeScores, routed.expertIDs, routed.routeScores)
            #expect(Self.idsEqual(routed.expertIDs, parent.expertIDs), "ids rows=\(rows)")
            #expect(
                Self.bitIdentical(routed.routeScores, parent.routeScores), "scores rows=\(rows)")
            let fused = Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                Qwen4ExpFusedRouter.$prefillOverride.withValue(false) {
                    Qwen4ExpFusedRouter.applyPrefill(logits)
                }
            }
            #expect(fused == nil)
            let direct = Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                Qwen4ExpFusedRouter.$prefillOverride.withValue(false) {
                    Qwen4ExpFusedRouter.apply(logits)
                }
            }
            #expect(direct == nil)
        }
        #expect(Qwen4ExpFusedRouter.prefillCallCount() == 0)
    }

    @Test func prefillFusionMatchesParentRouteAcrossWideRows() throws {
        var cases: [(String, MLXArray)] = []
        for rows in [17, 18, 31, 32, 33, 64, 128, 257, 512, 1_024, 2_048, 4_096] {
            for magnitude in [Float(1), 30] {
                let seed = UInt64(10_000 + rows * 2 + Int(magnitude))
                cases.append(
                    (
                        "rows=\(rows) x\(magnitude)",
                        Self.tieLogits(rows: rows, magnitude: magnitude, seed: seed)
                    ))
            }
        }
        for rows in [33, 64, 2_048] {
            cases.append(
                (
                    "rows=\(rows) x0.05",
                    Self.tieLogits(rows: rows, magnitude: 0.05, seed: UInt64(20_000 + rows))
                ))
        }
        for rows in [17, 33, 64, 512, 2_048] {
            cases.append(
                (
                    "constant rows=\(rows)",
                    MLXArray.zeros([1, rows, 256], dtype: .bfloat16)
                ))
            var boundary = [Float](repeating: -2, count: 256)
            for expert in [0, 1, 248, 249, 250, 251, 254, 255] { boundary[expert] = 3 }
            let pattern = MLXArray(boundary).reshaped(1, 1, 256)
            cases.append(
                (
                    "boundary ties rows=\(rows)",
                    broadcast(pattern, to: [1, rows, 256]).asType(.bfloat16)
                ))
        }
        Qwen4ExpFusedRouter.resetPrefillCallCount()
        var ran = 0
        for (label, logits) in cases {
            eval(logits)
            let rows = logits.size / 256
            let parent = Self.parentRoute(logits)
            let fused = try #require(
                Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                    Qwen4ExpFusedRouter.$prefillOverride.withValue(true) {
                        Qwen4ExpFusedRouter.applyPrefill(logits)
                    }
                }, "\(label)")
            let routed = Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                Qwen4ExpFusedRouter.$prefillOverride.withValue(true) {
                    Qwen4ExpPrefillRouter.route(logits)
                }
            }
            eval(
                fused.expertIDs, fused.routeScores, routed.expertIDs, routed.routeScores,
                parent.expertIDs, parent.routeScores)
            #expect(fused.expertIDs.shape == [1, rows, 8], "\(label) ids shape")
            #expect(fused.routeScores.shape == [1, rows, 8], "\(label) scores shape")
            #expect(Self.idsEqual(fused.expertIDs, parent.expertIDs), "\(label) ids")
            #expect(Self.bitIdentical(fused.routeScores, parent.routeScores), "\(label) scores")
            #expect(Self.idsEqual(routed.expertIDs, parent.expertIDs), "\(label) route ids")
            #expect(
                Self.bitIdentical(routed.routeScores, parent.routeScores), "\(label) route scores"
            )
            ran += 2
        }
        #expect(Qwen4ExpFusedRouter.prefillCallCount() == ran)
    }

    @Test func prefillFusionLeavesDecodeLaneAndRespectsFusedRouterKillSwitch() throws {
        Qwen4ExpFusedRouter.resetPrefillCallCount()
        let small = Self.tieLogits(rows: 16, magnitude: 4, seed: 31_001)
        eval(small)
        let off = try #require(
            Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                Qwen4ExpFusedRouter.$prefillOverride.withValue(false) {
                    Qwen4ExpFusedRouter.apply(small)
                }
            })
        let on = try #require(
            Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                Qwen4ExpFusedRouter.$prefillOverride.withValue(true) {
                    Qwen4ExpFusedRouter.apply(small)
                }
            })
        eval(off.expertIDs, off.routeScores, on.expertIDs, on.routeScores)
        #expect(Self.idsEqual(off.expertIDs, on.expertIDs))
        #expect(Self.bitIdentical(off.routeScores, on.routeScores))
        #expect(Qwen4ExpFusedRouter.prefillCallCount() == 0)

        let wide = Self.tieLogits(rows: 33, magnitude: 4, seed: 31_002)
        eval(wide)
        let parent = Self.parentRoute(wide)
        let killed = Qwen4ExpFusedRouter.$enabledOverride.withValue(false) {
            Qwen4ExpFusedRouter.$prefillOverride.withValue(true) {
                Qwen4ExpPrefillRouter.route(wide)
            }
        }
        eval(killed.expertIDs, killed.routeScores)
        #expect(Self.idsEqual(killed.expertIDs, parent.expertIDs))
        #expect(Self.bitIdentical(killed.routeScores, parent.routeScores))
        #expect(Qwen4ExpFusedRouter.prefillCallCount() == 0)
    }

    @Test func wideMultirowAndUnsupportedShapesKeepParentPath() throws {
        Qwen4ExpFusedRouter.resetPrefillCallCount()
        for shape in [[2, 9, 256], [4, 8, 256], [8, 8, 256]] {
            let seed = UInt64(32_000 + shape[0] * 10 + shape[1])
            let logits = Self.tieLogits(rows: shape[0] * shape[1], magnitude: 4, seed: seed)
                .reshaped(shape)
            eval(logits)
            let parent = Self.parentRoute(logits)
            let routed = Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                Qwen4ExpFusedRouter.$prefillOverride.withValue(true) {
                    Qwen4ExpPrefillRouter.route(logits)
                }
            }
            eval(parent.expertIDs, parent.routeScores, routed.expertIDs, routed.routeScores)
            #expect(Self.idsEqual(routed.expertIDs, parent.expertIDs), "ids \(shape)")
            #expect(Self.bitIdentical(routed.routeScores, parent.routeScores), "scores \(shape)")
            let fused = Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                Qwen4ExpFusedRouter.$prefillOverride.withValue(true) {
                    Qwen4ExpFusedRouter.apply(logits)
                }
            }
            let prefill = Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                Qwen4ExpFusedRouter.$prefillOverride.withValue(true) {
                    Qwen4ExpFusedRouter.applyPrefill(logits)
                }
            }
            #expect(fused == nil, "apply \(shape)")
            #expect(prefill == nil, "applyPrefill \(shape)")
        }
        for logits in [
            Self.tieLogits(rows: 33, magnitude: 4, seed: 32_100).asType(.float16),
            Self.tieLogits(rows: 33, magnitude: 4, seed: 32_101)[0..., 0..., 0 ..< 128],
            Self.tieLogits(rows: 33, magnitude: 4, seed: 32_102).reshaped(33, 256),
        ] {
            eval(logits)
            let fused = Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                Qwen4ExpFusedRouter.$prefillOverride.withValue(true) {
                    Qwen4ExpFusedRouter.apply(logits)
                }
            }
            let prefill = Qwen4ExpFusedRouter.$enabledOverride.withValue(true) {
                Qwen4ExpFusedRouter.$prefillOverride.withValue(true) {
                    Qwen4ExpFusedRouter.applyPrefill(logits)
                }
            }
            #expect(fused == nil, "shape \(logits.shape) \(logits.dtype)")
            #expect(prefill == nil, "prefill shape \(logits.shape) \(logits.dtype)")
        }
        #expect(Qwen4ExpFusedRouter.prefillCallCount() == 0)
    }

    @Test func sparseMoePrefillDispatchesThroughPrefillRouter() throws {
        var root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        while !FileManager.default.fileExists(
            atPath: root.appendingPathComponent("Package.swift").path)
        {
            root.deleteLastPathComponent()
        }
        let source = try String(
            contentsOf: root.appendingPathComponent(
                "Libraries/MLXLLM/Models/Qwen4ExpSparseMoePrefill.swift"), encoding: .utf8)
        #expect(source.contains("var logits = block.gate(x)"))
        let optIn = try #require(source.range(of: "Qwen4ExpPrefillRouter.route(logits)"))
        let fallback = try #require(source.range(of: "qwen35A3BStockRoute(probabilities, topK: 8, normalize: true)"))
        #expect(optIn.upperBound < fallback.lowerBound)
        let routing = try String(
            contentsOf: root.appendingPathComponent("Libraries/MLXLLM/Models/Qwen35.swift"),
            encoding: .utf8)
        #expect(routing.contains("let fused = Qwen4ExpFusedRouter.apply(gates)"))
    }
}
