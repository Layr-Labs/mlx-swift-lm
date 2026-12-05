import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

extension KernelTests {

    /// Routed-expert parity of the Qwen4 owner at both qualified checkpoint
    /// geometries: Flash-Next (2560/640, 512 experts, top-10) and A3B
    /// (2048/512, 256 experts, top-8).
    ///
    /// An MTP verify window of S tokens runs the experts once over S rows.
    /// Serial decode runs them once per token. Each verify row must keep
    /// the bits of its own serial call. The banks are packed synthetic
    /// weights at the real shapes (A3B about 450 MB, Flash-Next about
    /// 1.4 GB); eight random experts repeat over each bank.
    ///
    /// The dispatch counters are process-wide, so run this suite alone.
    @Suite(.serialized)
    struct Qwen4ExpExpertParityTests {
        typealias Support = Qwen4ExpKernelSupport

        /// A Qwen4-owned fused SwitchGLU at geometry `g` holding packed banks.
        static func experts(_ g: Qwen4ExpExpertGeometry, seed: UInt64) throws -> SwitchGLU {
            let glu = SwitchGLU(
                inputDims: g.hidden, hiddenDims: g.intermediate, numExperts: g.experts,
                fuseGateUp: true, weightedReductionProfile: .qwen4ProductionSwiGLU)
            let gateUp = Support.expertBank(
                experts: g.experts, outputs: 2 * g.intermediate, inputs: g.hidden, seed: seed)
            let down = Support.expertBank(
                experts: g.experts, outputs: g.hidden, inputs: g.intermediate, seed: seed + 10)
            let modules: [(String, Module)] = [
                (
                    "gate_up_proj",
                    try QuantizedSwitchLinear(
                        inputDims: g.hidden, outputDims: 2 * g.intermediate,
                        numExperts: g.experts, weight: gateUp.weight, scales: gateUp.scales,
                        biases: gateUp.biases)
                ),
                (
                    "down_proj",
                    try QuantizedSwitchLinear(
                        inputDims: g.intermediate, outputDims: g.hidden, numExperts: g.experts,
                        weight: down.weight, scales: down.scales, biases: down.biases)
                ),
            ]
            glu.update(modules: ModuleChildren.unflattened(modules))
            return glu
        }

        /// `width` rows of input, distinct experts per row and bfloat16
        /// router weights.
        static func route(_ g: Qwen4ExpExpertGeometry, width: Int, seed: UInt64)
            -> (x: MLXArray, indices: MLXArray, weights: MLXArray)
        {
            let x = Support.input([width, g.hidden], seed: seed)
            let stride = g.experts / g.topK
            let ids: [UInt32] = (0 ..< width).flatMap { row in
                (0 ..< g.topK).map { UInt32((row * 37 + $0 * stride + 5) % g.experts) }
            }
            let weights = softmax(
                MLXRandom.normal([width, g.topK], key: MLXRandom.key(seed + 1)), axis: -1
            ).asType(.bfloat16)
            let indices = MLXArray(ids, [width, g.topK])
            eval(x, indices, weights)
            return (x, indices, weights)
        }

        /// The production MoE call: `Qwen35SparseMoeBlock` reduces through
        /// `callAndWeightedReduce` with the fused reduction requested.
        static func reduce(
            _ glu: SwitchGLU, _ x: MLXArray, _ indices: MLXArray, _ weights: MLXArray
        )
            -> MLXArray
        {
            glu.callAndWeightedReduce(
                x, indices, weights: weights, fuseSortedReduction: true, isProductionPrefill: true)
        }

        /// Rows of the verify call whose bits differ from the serial calls.
        static func mismatchedRows(
            _ glu: SwitchGLU, _ g: Qwen4ExpExpertGeometry, width: Int, seed: UInt64
        ) -> (rows: [Int], maxDifference: Float) {
            let routed = route(g, width: width, seed: seed)
            let window = reduce(glu, routed.x, routed.indices, routed.weights)
            eval(window)
            #expect(window.shape == [width, g.hidden])
            #expect(window.dtype == .bfloat16)
            var rows: [Int] = []
            var maxDifference: Float = 0
            for row in 0 ..< width {
                let serial = reduce(
                    glu, routed.x[row ..< row + 1], routed.indices[row ..< row + 1],
                    routed.weights[row ..< row + 1])
                eval(serial)
                let column = window[row ..< row + 1]
                if Support.bitPatterns(column) != Support.bitPatterns(serial) {
                    rows.append(row)
                    maxDifference = Swift.max(
                        maxDifference, Support.maxAbsDifference(column, serial))
                }
            }
            return (rows, maxDifference)
        }

        @Test func qualifiedGeometriesNameBothCheckpoints() {
            #expect(Qwen4ExpExpertGeometry.qualified == [.flashNext, .a3b])
            #expect(
                Qwen4ExpExpertGeometry.matching(
                    hidden: 2560, intermediate: 640, experts: 512, topK: 10) == .flashNext)
            #expect(
                Qwen4ExpExpertGeometry.matching(
                    hidden: 2048, intermediate: 512, experts: 256, topK: 8) == .a3b)
            // Each field must match one checkpoint; mixtures are not qualified.
            #expect(
                Qwen4ExpExpertGeometry.matching(
                    hidden: 2048, intermediate: 512, experts: 256, topK: 10) == nil)
            #expect(
                Qwen4ExpExpertGeometry.matching(
                    hidden: 2560, intermediate: 512, experts: 512, topK: 10) == nil)
            #expect(Qwen4ExpExpertGeometry.isQualifiedBank(experts: 512))
            #expect(Qwen4ExpExpertGeometry.isQualifiedBank(experts: 256))
            #expect(!Qwen4ExpExpertGeometry.isQualifiedBank(experts: 128))
            #expect(!Qwen4ExpExpertGeometry.isQualifiedBank(experts: 4))
        }

        /// Verify windows below the 64-assignment sort threshold run the same
        /// dispatch per row as serial decode: the stock gather for the fused
        /// gate/up (one input row per token) and the Qwen4 indexed QMV for the
        /// down projection (one row per assignment). Each row is bit-identical
        /// to its serial call. Production MTP verifies at most 6 tokens.
        @Test func unsortedVerifyRowsMatchSerialDecodeAtBothGeometries() throws {
            for (g, widths) in [
                (Qwen4ExpExpertGeometry.a3b, [2, 4, 6, 7]),
                (Qwen4ExpExpertGeometry.flashNext, [2, 4, 6]),
            ] {
                let glu = try Self.experts(g, seed: UInt64(7300 + g.experts))
                for width in widths {
                    #expect(width * g.topK < 64)
                    let before = Qwen4ExpGatherQMMInvocation.snapshot()
                    let result = Self.mismatchedRows(
                        glu, g, width: width, seed: UInt64(7400 + width))
                    let after = Qwen4ExpGatherQMMInvocation.snapshot()
                    #expect(
                        result.rows.isEmpty,
                        "\(g) S=\(width): rows \(result.rows) differ by up to \(result.maxDifference)"
                    )
                    // One verify call and `width` serial calls; each runs the
                    // down projection on the QMV and keeps gate/up on stock.
                    #expect(after.native - before.native == width + 1, "\(g) S=\(width)")
                    #expect(after.missSorted - before.missSorted == width + 1, "\(g) S=\(width)")
                }
                Memory.clearCache()
            }
        }

        /// At 64 or more assignments the verify call sorts its rows by expert.
        /// Both projections then take the Qwen4 indexed QMV and the fused
        /// weighted unsort reduces the rows, at both geometries.
        ///
        /// The serial gate/up stays on the stock gather, which sums the
        /// input in float32 where the Qwen4 kernel sums groups of four in
        /// the input dtype, so these rows are NOT bit-identical to serial
        /// decode. The bfloat16 differences pass through SiLU, the product
        /// and the down projection. Tolerance: 5% of the largest serial
        /// output covers a few such roundings; a wrong expert is of order
        /// 100%.
        @Test func sortedVerifyTakesTheQwen4KernelsAtBothGeometries() throws {
            for (g, widths) in [
                (Qwen4ExpExpertGeometry.a3b, [8, 16]),
                (Qwen4ExpExpertGeometry.flashNext, [7, 16]),
            ] {
                let glu = try Self.experts(g, seed: UInt64(7500 + g.experts))
                for width in widths {
                    #expect(width * g.topK >= 64)
                    let routed = Self.route(g, width: width, seed: UInt64(7600 + width))
                    let before = Qwen4ExpGatherQMMInvocation.snapshot()
                    resetWeightedExpertUnsortStats()
                    let window = Self.reduce(glu, routed.x, routed.indices, routed.weights)
                    eval(window)
                    let unsorts = weightedExpertUnsortStats().effectiveCalls
                    let after = Qwen4ExpGatherQMMInvocation.snapshot()
                    #expect(after.native - before.native == 2, "\(g) S=\(width)")
                    #expect(unsorts == 1, "\(g) S=\(width) fused weighted unsort")
                    let serial = concatenated(
                        (0 ..< width).map { row in
                            Self.reduce(
                                glu, routed.x[row ..< row + 1], routed.indices[row ..< row + 1],
                                routed.weights[row ..< row + 1])
                        }, axis: 0)
                    eval(serial)
                    let difference = Support.maxAbsDifference(window, serial)
                    let scale = max(abs(serial.asType(.float32))).item(Float.self)
                    print(
                        "[qwen4-expert-parity] \(g) S=\(width) sorted max_abs=\(difference) scale=\(scale)"
                    )
                    #expect(
                        difference <= 0.05 * Swift.max(scale, 1e-3),
                        "\(g) S=\(width) max difference \(difference) of \(scale)")
                }
                Memory.clearCache()
            }
        }

        /// Prefill at both geometries: 2048 or more sorted assignments take
        /// the fused weighted unsort. Flash-Next's projections take the expert
        /// tiles; A3B's keep the stock sorted gather, counted as neither a
        /// native call nor a fallback. The output is within bfloat16 rounding
        /// of the stock gather's (kernels off): `5e-2 + 2e-2 * |stock|`.
        @Test func sortedPrefillTakesTheExpertTilesAtBothGeometries() throws {
            for g in [Qwen4ExpExpertGeometry.a3b, .flashNext] {
                let glu = try Self.experts(g, seed: UInt64(7900 + g.experts))
                let tokens = (2048 + g.topK - 1) / g.topK
                let routed = Self.route(g, width: tokens, seed: UInt64(7950 + g.experts))
                let before = Qwen4ExpGatherQMMInvocation.snapshot()
                resetWeightedExpertUnsortStats()
                let native = Self.reduce(glu, routed.x, routed.indices, routed.weights)
                eval(native)
                let unsorts = weightedExpertUnsortStats().effectiveCalls
                let after = Qwen4ExpGatherQMMInvocation.snapshot()
                let tiles = g == .flashNext
                #expect(after.native - before.native == (tiles ? 2 : 0), "\(g)")
                #expect(after.fallback == before.fallback, "\(g)")
                #expect(after.missGeometry - before.missGeometry == (tiles ? 0 : 2), "\(g)")
                #expect(unsorts == 1, "\(g)")
                let stock = Support.withEnvironment([Qwen4ExpGatherQMM.envFlag: "0"]) {
                    let y = Self.reduce(glu, routed.x, routed.indices, routed.weights)
                    eval(y)
                    return y
                }
                #expect(native.shape == [tokens, g.hidden])
                #expect(
                    Support.isClose(native, stock, atol: 5e-2, rtol: 2e-2),
                    "\(g) max difference \(Support.maxAbsDifference(native, stock))")
                Memory.clearCache()
            }
        }

        /// With the Qwen4 expert kernels switched off every projection takes
        /// the stock gather. Stock M=1 gathers run the same `gather_qmv` for
        /// any assignment count below 4 x E, so every verify row keeps its
        /// serial bits at every width, sorted or not.
        @Test func stockGatherVerifyRowsMatchSerialDecodeAtA3B() throws {
            let g = Qwen4ExpExpertGeometry.a3b
            let glu = try Self.experts(g, seed: 7700)
            Support.withEnvironment([Qwen4ExpGatherQMM.envFlag: "0"]) {
                for width in [2, 6, 8, 16] {
                    let before = Qwen4ExpGatherQMMInvocation.snapshot()
                    let result = Self.mismatchedRows(
                        glu, g, width: width, seed: UInt64(7800 + width))
                    #expect(Qwen4ExpGatherQMMInvocation.snapshot() == before)
                    #expect(
                        result.rows.isEmpty,
                        "stock S=\(width): rows \(result.rows) differ by up to \(result.maxDifference)"
                    )
                }
            }
            Memory.clearCache()
        }
    }
}
