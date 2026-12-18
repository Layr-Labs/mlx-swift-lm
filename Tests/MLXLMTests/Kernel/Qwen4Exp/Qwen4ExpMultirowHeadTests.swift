import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// Tests of `Qwen4ExpMultirowHead`: the `qwen4_moe` target head scores a
    /// verify window on the multi-token QMV, and every window row keeps the
    /// bits of that token alone through the one-token head (plain decode),
    /// which is what keeps MTP == plain at temperature 0.
    @Suite(.serialized)
    struct Qwen4ExpMultirowHeadTests {
        typealias Support = Qwen4ExpKernelSupport

        @Test
        func appliesToQwen4MoETargetsUnlessSwitchedOff() {
            #expect(Qwen4ExpMultirowHead.applies(modelType: "qwen4_moe", enabled: true))
            #expect(Qwen4ExpMultirowHead.applies(modelType: "qwen4_moe_text", enabled: true))
            #expect(!Qwen4ExpMultirowHead.applies(modelType: "qwen4_moe", enabled: false))
            #expect(!Qwen4ExpMultirowHead.applies(modelType: "qwen4_exp", enabled: true))
            #expect(!Qwen4ExpMultirowHead.applies(modelType: "qwen3_5_moe", enabled: true))
            let key = Qwen4ExpMultirowHead.environmentKey
            #expect(key == "DARKBLOOM_QWEN4_HEAD_MULTIROW")
            #expect(Qwen4ExpMultirowHead.enabled(environment: [:]))
            #expect(Qwen4ExpMultirowHead.enabled(environment: [key: "1"]))
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(!Qwen4ExpMultirowHead.enabled(environment: [key: off]), "\(off)")
            }
        }

        /// A head-sized bank (K = 2048 fast layout) at 6 and 8 bits: every row
        /// of a 1...8-row window equals that row alone through the same call
        /// (W = 1 takes the one-token kernel), and the whole window equals the
        /// token-grouped head and the multi-token kernel at its default four
        /// rows per SIMD group (the switch and the head's two rows change no
        /// bits). Batched rows `[B, 1, K]` through the same call keep their
        /// one-row bits too.
        @Test(arguments: [6, 8])
        func windowRowsKeepTheirOneRowHeadBits(_ bits: Int) throws {
            let inputs = 2048
            let outputs = 65_544
            // The head passes its own rows per SIMD group; the shared default
            // (every other caller) stays 4 at head size.
            #expect(Qwen4ExpMultirowHead.rowsPerSimdgroup == 2)
            #expect(Qwen4ExpAffineQMV.multiTokenRowsPerSimdgroup(outputDim: outputs) == 4)
            #expect(
                Qwen4ExpAffineQMV.packsPerThread(inputDim: inputs, outputDim: outputs, bits: bits)
                    == 2)
            var mismatches = 0
            for seedOffset in 0 ..< 2 {
                let seed = UInt64(5100 + 100 * seedOffset + bits)
                let packed = Support.packed(
                    [outputs, inputs], bits: bits, groupSize: 64, seed: seed)
                let head = QuantizedLinear(
                    weight: packed.weight, bias: nil, scales: packed.scales,
                    biases: packed.biases, groupSize: 64, bits: bits, mode: .affine)
                let x = Support.input([1, 8, inputs], seed: seed + 50)
                mismatches += Self.compare(
                    head: head, x: x, label: "bits=\(bits) seed=\(seedOffset)")
                Memory.clearCache()
            }
            #expect(mismatches == 0)
        }

        /// The served head's geometry: 6-bit g64, 248,320 x 2,048 (random
        /// packed bits, so no float copy of the bank), every window width; its
        /// 2 ... 8-row calls run the exact tile QMV after its load-time
        /// pre-check (13 kinds over 2 ... 16 rows), and still equal the row alone, the
        /// token-grouped head and the multi-token kernel.
        @Test
        func fullSixBitHeadWindowRowsKeepTheirOneRowBits() throws {
            let inputs = 2048
            let outputs = Qwen4ExpReservedTokenMask.vocabularySize
            // Every bit of every pack random: two 16-bit halves per word.
            let packedShape = [outputs, inputs * 6 / 32]
            let high = MLXRandom.randInt(
                0 ..< Int32(1 << 16), packedShape, key: MLXRandom.key(5300))
            let low = MLXRandom.randInt(0 ..< Int32(1 << 16), packedShape, key: MLXRandom.key(5303))
            let weight = high.asType(.uint32) * MLXArray(UInt32(1 << 16)) + low.asType(.uint32)
            let scales =
                (abs(MLXRandom.normal([outputs, inputs / 64], key: MLXRandom.key(5301)))
                * Float(0.002) + Float(0.002)).asType(.bfloat16)
            let biases = (scales.asType(.float32) * Float(-32)).asType(.bfloat16)
            eval(weight, scales, biases)
            let head = QuantizedLinear(
                weight: weight, bias: nil, scales: scales, biases: biases, groupSize: 64,
                bits: 6, mode: .affine)
            let x = Support.input([1, 8, inputs], seed: 5302)
            // The head's tile kinds (2 ... 8 rows) are pre-checked as at model
            // load; the window and batched rows below then run on the tile.
            Qwen4ExpTileQMV.resetForTesting()
            defer { Qwen4ExpTileQMV.resetForTesting() }
            let pre = Qwen4ExpAffineQMM.preCheckTiles(head)
            let kinds = Support.tableKindCount(inputDim: inputs, outputDim: outputs, bits: 6)
            #expect(kinds == 13)
            #expect(pre.checked == kinds && pre.failed == 0, "\(pre)")
            #expect(Self.compare(head: head, x: x, label: "full 6-bit head") == 0)
            Memory.clearCache()
        }

        /// `DARKBLOOM_QWEN4_HEAD_TILE`: off keeps the head's 2 ... 8-row calls
        /// on the multi-token kernel (the tile is never consulted: no verdict
        /// for its kind), on takes the tile; both give the same bits.
        @Test
        func headTileSwitchRoutesWithoutChangingBits() throws {
            let key = Qwen4ExpMultirowHead.tileEnvironmentKey
            #expect(key == "DARKBLOOM_QWEN4_HEAD_TILE")
            #expect(Qwen4ExpMultirowHead.tileEnabled(environment: [:]))
            #expect(Qwen4ExpMultirowHead.tileEnabled(environment: [key: "1"]))
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(
                    !Qwen4ExpMultirowHead.tileEnabled(environment: [key: off]), "\(off)")
            }
            let inputs = 2048
            let outputs = Qwen4ExpReservedTokenMask.vocabularySize
            let packedShape = [outputs, inputs * 6 / 32]
            let high = MLXRandom.randInt(
                0 ..< Int32(1 << 16), packedShape, key: MLXRandom.key(5400))
            let low = MLXRandom.randInt(0 ..< Int32(1 << 16), packedShape, key: MLXRandom.key(5401))
            let weight = high.asType(.uint32) * MLXArray(UInt32(1 << 16)) + low.asType(.uint32)
            let scales =
                (abs(MLXRandom.normal([outputs, inputs / 64], key: MLXRandom.key(5402)))
                * Float(0.002) + Float(0.002)).asType(.bfloat16)
            let biases = (scales.asType(.float32) * Float(-32)).asType(.bfloat16)
            eval(weight, scales, biases)
            let head = QuantizedLinear(
                weight: weight, bias: nil, scales: scales, biases: biases, groupSize: 64,
                bits: 6, mode: .affine)
            let x = Support.input([1, 5, inputs], seed: 5403)
            let geometry = try #require(
                Qwen4ExpTileQMV.geometry(rows: 5, inputDim: inputs, outputDim: outputs, bits: 6))
            let kind = Qwen4ExpTileQMV.kind(
                bits: 6, groupSize: 64, inputDim: inputs, outputDim: outputs, rows: 5,
                geometry: geometry, dtype: .bfloat16)
            Qwen4ExpTileQMV.resetForTesting()
            defer { Qwen4ExpTileQMV.resetForTesting() }
            let multiToken = Qwen4ExpMultirowHead.logits(head, x, multiToken: true, tile: false)
            eval(multiToken)
            #expect(Qwen4ExpTileQMV.verdict(kind) == nil)
            let tiled = Qwen4ExpMultirowHead.logits(head, x, multiToken: true, tile: true)
            eval(tiled)
            #expect(Qwen4ExpTileQMV.verdict(kind) == true)
            #expect(Support.isEqual(tiled, multiToken))
            Memory.clearCache()
        }

        /// Mismatching rows of `head` over `x` (`[1, 8, K]`); records each.
        static func compare(head: QuantizedLinear, x: MLXArray, label: String) -> Int {
            let outputs = head.weight.dim(0)
            func logits(_ input: MLXArray, multiToken: Bool) -> MLXArray {
                let y = Qwen4ExpMultirowHead.logits(head, input, multiToken: multiToken)
                eval(y)
                return y
            }
            var mismatches = 0
            let rows = (0 ..< 8).map { logits(x[0..., $0 ..< $0 + 1], multiToken: true) }
            for row in 0 ..< 8 {
                let alone = logits(x[0..., row ..< row + 1], multiToken: false)
                if !Support.isEqual(rows[row], alone) {
                    mismatches += 1
                    Issue.record("\(label) row \(row): W=1 differs between the switch settings")
                }
            }
            for width in 1 ... 8 {
                let window = logits(x[0..., 0 ..< width], multiToken: true)
                #expect(window.shape == [1, width, outputs])
                let grouped = logits(x[0..., 0 ..< width], multiToken: false)
                if !Support.isEqual(window, grouped) {
                    mismatches += 1
                    Issue.record(
                        "\(label) W=\(width): multi-token window differs from token-grouped")
                }
                // The default four rows per SIMD group: the same bits.
                let fourRows = Qwen4ExpAffineQMM.apply(
                    head, x[0..., 0 ..< width], multiToken: true)
                eval(fourRows)
                if !Support.isEqual(window, fourRows) {
                    mismatches += 1
                    Issue.record("\(label) W=\(width): 2 rows per SIMD group differ from 4")
                }
                for row in 0 ..< width
                where !Support.isEqual(window[0..., row ..< row + 1], rows[row]) {
                    mismatches += 1
                    Issue.record(
                        "\(label) W=\(width) row \(row): max diff \(Support.maxAbsDifference(window[0..., row ..< row + 1], rows[row]))"
                    )
                }
                if width > 1 {
                    let batched = logits(
                        x[0..., 0 ..< width].reshaped(width, 1, x.dim(2)), multiToken: true)
                    for row in 0 ..< width
                    where !Support.isEqual(batched[row ..< row + 1], rows[row]) {
                        mismatches += 1
                        Issue.record("\(label) batched B=\(width) row \(row) differs from one row")
                    }
                }
            }
            return mismatches
        }
    }
}
