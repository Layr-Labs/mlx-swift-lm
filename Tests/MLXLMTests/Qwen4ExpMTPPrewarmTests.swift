import Testing

@testable import MLXLLM

/// The opt-in MTP verify-envelope prewarm table
/// (`DARKBLOOM_QWEN4_MTP_PREWARM_ENVELOPE`): its scope gate, exact
/// width/shape tables for the W15-07 envelope and the shapes the parent
/// warm-ups miss. Pure table tests; the GPU fixture parity test lives in
/// `Qwen4ExpMTPPrefoldTests.envelopeWarmupsLeaveDraftsUnchangedAndCountTheirShapes`.
@Suite("Qwen4 MTP prewarm envelope", .serialized)
struct Qwen4ExpMTPPrewarmTests {
    private typealias P = Qwen4ExpMTPPrewarm

    @Test func theSwitchIsDefaultOffScopedToMoEAndVerifiedArchitecture() {
        let key = P.environmentKey
        #expect(key == "DARKBLOOM_QWEN4_MTP_PREWARM_ENVELOPE")
        #expect(P.applies(modelType: "qwen4_moe", architectureVerified: true, environment: [:]) == false)
        #expect(P.applies(modelType: "qwen4_moe_text", architectureVerified: true, environment: [:]) == false)
        for on in ["1", "true", "yes", "on", " ON "] {
            for model in ["qwen4_moe", "qwen4_moe_text"] {
                #expect(
                    P.applies(
                        modelType: model, architectureVerified: true,
                        environment: [key: on]), "\(model) \(on)")
            }
        }
        for off in ["", "0", "false", "no", "off", "x", "bogus"] {
            #expect(
                P.applies(
                    modelType: "qwen4_moe", architectureVerified: true,
                    environment: [key: off]) == false, "\(off)")
        }
        for model in ["qwen4_exp_text", "qwen4_exp", "qwen3_5", "gemma4", ""] {
            #expect(
                P.applies(
                    modelType: model, architectureVerified: true,
                    environment: [key: "1"]) == false, "\(model)")
        }
        #expect(
            P.applies(
                modelType: nil, architectureVerified: true, environment: [key: "1"]) == false)
        for model in ["qwen4_moe", "qwen4_moe_text"] {
            #expect(
                P.applies(
                    modelType: model, architectureVerified: false,
                    environment: [key: "1"]) == false, "\(model)")
        }
        // With the switch off the architecture query never runs.
        var architectureChecks = 0
        func architecture() -> Bool {
            architectureChecks += 1
            return true
        }
        // Keep the lazy argument outside #expect's argument capture.
        let disabled = P.applies(
            modelType: "qwen4_moe", architectureVerified: architecture(), environment: [:])
        #expect(!disabled)
        #expect(architectureChecks == 0)
        let enabled = P.applies(
            modelType: "qwen4_moe", architectureVerified: architecture(), environment: [key: "1"])
        #expect(enabled)
        #expect(architectureChecks == 1)
    }

    @Test func widthsMatchTheW15EnvelopeAndTheSixteenRowCliff() {
        let widths = (1 ... 8).map { P.widths(decodeRows: $0).last ?? 0 }
        #expect(widths == [6, 6, 5, 4, 3, 2, 2, 2])
        let depths = widths.map { $0 - 1 }
        #expect(depths == [5, 5, 4, 3, 2, 1, 1, 1])
        for rows in 1 ... 16 {
            let expected = min(6, 16 / rows)
            #expect(P.widths(decodeRows: rows) == Array(1 ... expected), "\(rows)")
            #expect(P.widths(decodeRows: rows).last == expected, "\(rows)")
            #expect(rows * expected <= 16, "\(rows)")
        }
        #expect(P.widths(decodeRows: 0).isEmpty)
        #expect(P.widths(decodeRows: 17).isEmpty)
        #expect(P.widths(decodeRows: -1).isEmpty)
    }

    @Test func shapesCoverTheCohortEnvelopeAndTheAuditedThreeRowCell() {
        let shapes = P.shapes(cohortRows: 4)
        #expect(shapes.count == 21)
        for shape in shapes {
            #expect(shape.width <= P.maxVerifyWidth, "\(shape)")
            #expect(shape.tokenRows <= P.maxVerifyTokenRows, "\(shape)")
            #expect(shape.width <= 16 / shape.rows, "\(shape)")
            #expect(shape.tokenRows == shape.rows * shape.width)
        }
        #expect(shapes.contains(P.Shape(rows: 3, width: 2)))
        #expect(shapes.contains(P.Shape(rows: 3, width: 5)))
        #expect(!shapes.contains(P.Shape(rows: 4, width: 5)))
        #expect(P.shapes(cohortRows: 1) == (1 ... 6).map { P.Shape(rows: 1, width: $0) })
        #expect(P.shapes(cohortRows: 0).isEmpty)
        #expect(
            P.shapes(cohortRows: 2) == (1 ... 2).flatMap { rows in
                (1 ... 6).map { P.Shape(rows: rows, width: $0) }
            })
    }

    @Test func extraShapesAreExactlyWhatTheParentWarmupsMiss() {
        let extended = P.extendedWidthShapes(cohortRows: 4)
        #expect(
            extended
                == [
                    P.Shape(rows: 1, width: 5), P.Shape(rows: 1, width: 6),
                    P.Shape(rows: 2, width: 5), P.Shape(rows: 2, width: 6),
                    P.Shape(rows: 3, width: 5),
                ])
        #expect(P.extraWidths(decodeRows: 1) == [5, 6])
        #expect(P.extraWidths(decodeRows: 2) == [5, 6])
        #expect(P.extraWidths(decodeRows: 3) == [5])
        #expect(P.extraWidths(decodeRows: 4).isEmpty)

        let gdn = P.extraGDNShapes(cohortRows: 4)
        #expect(gdn.count == 13)
        for shape in gdn {
            #expect(shape.rows > 2 || shape.width > 4, "\(shape)")
        }
        #expect(gdn.contains(P.Shape(rows: 3, width: 1)))
        #expect(gdn.contains(P.Shape(rows: 3, width: 2)))
        #expect(gdn.contains(P.Shape(rows: 3, width: 5)))
        #expect(gdn.contains(P.Shape(rows: 4, width: 4)))
        #expect(!gdn.contains(P.Shape(rows: 2, width: 4)))

        let hc = P.extraHyperConnectionShapes(cohortRows: 4)
        #expect(hc.count == 17)
        for parent in [
            P.Shape(rows: 1, width: 1), P.Shape(rows: 1, width: 2),
            P.Shape(rows: 2, width: 1), P.Shape(rows: 2, width: 2),
        ] {
            #expect(!hc.contains(parent))
        }
        #expect(hc.contains(P.Shape(rows: 1, width: 3)))
        #expect(hc.contains(P.Shape(rows: 1, width: 4)))
        #expect(hc.contains(P.Shape(rows: 3, width: 2)))
        #expect(hc.contains(P.Shape(rows: 3, width: 5)))

        #expect(P.extraTopTwoBatches(cohortRows: 1).isEmpty)
        #expect(P.extraTopTwoBatches(cohortRows: 2).isEmpty)
        #expect(P.extraTopTwoBatches(cohortRows: 4) == [3, 4])
    }

    @Test func foldedTokenRowsAndSummaryAreFixedTables() {
        #expect(
            P.foldedTokenRows(cohortRows: 4)
                == [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16])
        for absent in [7, 11, 13, 14] {
            #expect(!P.foldedTokenRows(cohortRows: 4).contains(absent))
        }
        #expect(
            P.summary(cohortRows: 4)
                == "rows=1...4 widths=6,6,5,4 shapes=21")
        #expect(P.summary(cohortRows: 0) == "rows=none widths=none shapes=0")
    }
}
