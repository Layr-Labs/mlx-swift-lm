import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// W26-05 shared-weight K-split multirow QMV kernel
/// (`DARKBLOOM_QWEN4_QMV_SHARED_KSPLIT`): default OFF, exact M5-family and
/// shape/row scope, parent-path geometry guards, and the self-check registry.
@Suite("Qwen4 shared-weight K-split multirow QMV", .serialized)
struct Qwen4ExpSharedKsplitQMVTests {
    static let key = Qwen4ExpAffineQMV.sharedKsplitKey

    @Test func switchIsDefaultOffAndScopedToM5FamilyAndOnWords() {
        #expect(Self.key == "DARKBLOOM_QWEN4_QMV_SHARED_KSPLIT")
        #expect(Qwen4ExpAffineQMV.sharedKsplitMaxRows == 6)
        #expect(Qwen4ExpAffineQMV.sharedKsplitOutputRows == 2)
        for gpu in ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra"] {
            for on in ["1", "true", "yes", "on", " ON ", "\ttrue\n"] {
                #expect(
                    Qwen4ExpAffineQMV.sharedKsplitEnabled(environment: [Self.key: on], gpu: gpu),
                    "\(gpu) \(on)")
            }
            for off in ["", "0", "false", "no", "off", " OFF ", "bogus", "2"] {
                #expect(
                    !Qwen4ExpAffineQMV.sharedKsplitEnabled(
                        environment: [Self.key: off], gpu: gpu), "\(gpu) \(off)")
            }
        }
        #expect(
            !Qwen4ExpAffineQMV.sharedKsplitEnabled(environment: [Self.key: "1"], gpu: ""))
        for other in ["Apple M4 Max", "Apple M3 Ultra", "Apple M5x", "apple m5 max"] {
            #expect(
                !Qwen4ExpAffineQMV.sharedKsplitEnabled(
                    environment: [Self.key: "1"], gpu: other), "\(other)")
        }
        #expect(!Qwen4ExpAffineQMV.sharedKsplitEnabled(environment: [:], gpu: "Apple M5 Max"))
        #expect(
            Qwen4ExpAffineQMV.sharedKsplitEnabled(environment: [Self.key: "1"], gpu: "Apple M5 Max")
                == true)
    }

    @Test func geometryCoversOnlyTheKsplitShapeAtTwoToSixRows() {
        for rows in 2 ... 6 {
            for groupSize in [64, 128] {
                #expect(
                    Qwen4ExpAffineQMV.sharedKsplitGeometry(
                        rows: rows, inputDim: 4096, outputDim: 2048, bits: 8,
                        groupSize: groupSize), "rows=\(rows) gs=\(groupSize)")
            }
            #expect(
                !Qwen4ExpAffineQMV.sharedKsplitGeometry(
                    rows: rows, inputDim: 4096, outputDim: 2048, bits: 8, groupSize: 32))
            #expect(
                !Qwen4ExpAffineQMV.sharedKsplitGeometry(
                    rows: rows, inputDim: 4096, outputDim: 2048, bits: 4, groupSize: 64))
            #expect(
                !Qwen4ExpAffineQMV.sharedKsplitGeometry(
                    rows: rows, inputDim: 2048, outputDim: 4096, bits: 8, groupSize: 64))
            #expect(
                !Qwen4ExpAffineQMV.sharedKsplitGeometry(
                    rows: rows, inputDim: 2048, outputDim: 12_352, bits: 8, groupSize: 64))
        }
        for rows in [0, 1, 7, 8, 16] {
            #expect(
                !Qwen4ExpAffineQMV.sharedKsplitGeometry(
                    rows: rows, inputDim: 4096, outputDim: 2048, bits: 8, groupSize: 64),
                "rows=\(rows)")
        }
    }

    @Test func selfCheckVerdictRegistryIsEmptyAndResettable() {
        Qwen4ExpAffineQMV.resetSharedKsplitForTesting()
        #expect(Qwen4ExpAffineQMV.sharedKsplitVerdict("r6 k4096 n2048 b8 g64") == nil)
        Qwen4ExpAffineQMV.resetSharedKsplitForTesting()
        #expect(Qwen4ExpAffineQMV.sharedKsplitVerdict("r6 k4096 n2048 b8 g64") == nil)
        #expect(Qwen4ExpAffineQMV.sharedKsplitInProcess == Qwen4ExpAffineQMV.sharedKsplitEnabled())
    }

    @Test func selfCheckFailureOverrideDefaultsOffAndStaysTaskLocal() {
        #expect(!Qwen4ExpAffineQMV.sharedKsplitFailSelfCheck)
        Qwen4ExpAffineQMV.$sharedKsplitFailSelfCheck.withValue(true) {
            #expect(Qwen4ExpAffineQMV.sharedKsplitFailSelfCheck)
        }
        #expect(!Qwen4ExpAffineQMV.sharedKsplitFailSelfCheck)
    }
}
