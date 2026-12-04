import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {

    /// Tests of the Qwen4 routed-expert dispatcher in
    /// `Qwen4ExpGatherQMM.swift`.
    ///
    /// The dispatcher accepts 4-bit, group-64 banks with bfloat16 scales.
    /// Up to 256 assignments with one input row each go to the
    /// expert-indexed QMV kernel, whatever the expert count. 2048 or more
    /// sorted assignments with a projection shape of a qualified checkpoint
    /// (Flash-Next over 512 experts, A3B over 256) go to the expert-tile
    /// kernel. All other inputs return nil, so the caller keeps
    /// `gatherQuantizedMM`.
    @Suite(.serialized)
    struct Qwen4ExpGatherQMMTests {
        typealias Support = Qwen4ExpKernelSupport

        static let experts = Qwen4ExpGatherQMM.expertCount

        static func call(
            _ x: MLXArray, _ indices: MLXArray,
            _ packed: (weight: MLXArray, scales: MLXArray, biases: MLXArray),
            sorted: Bool, bits: Int = 4, groupSize: Int = 64
        ) -> MLXArray? {
            Qwen4ExpGatherQMM.tryMatmul(
                x: x, indices: indices, weight: packed.weight, scales: packed.scales,
                affineBiases: packed.biases, sorted: sorted, bits: bits, groupSize: groupSize,
                mode: .affine)
        }

        /// Decode: 10 unsorted assignments over a 512-expert bank go to the
        /// expert-indexed QMV kernel.
        ///
        /// Tolerance: `5e-2 + 2e-2 * |reference|`, as in
        /// `Qwen4ExpAffineQMVTests` (one bfloat16 rounding of the output and
        /// bfloat16 rounding of the input sums of the bias term).
        @Test func decodeAssignmentsUseTheIndexedQMVKernel() throws {
            let packed = Support.packed(
                [Self.experts, 16, 128], bits: 4, groupSize: 64, seed: 6100)
            let indices = MLXArray([Int32(511), 3, 3, 0, 200, 17, 64, 511, 1, 300], [10])
            let x = Support.input([10, 1, 128], seed: 6101)
            let before = Qwen4ExpGatherQMMInvocation.snapshot()
            let y = try #require(Self.call(x, indices, packed, sorted: false))
            let w = Support.dequantizedFloat32(
                packed.weight, scales: packed.scales, biases: packed.biases, bits: 4,
                groupSize: 64)
            let expected = (w[indices] * x.asType(.float32)).sum(axis: -1)
                .reshaped([10, 1, 16])
            eval(y, expected)
            #expect(Qwen4ExpGatherQMMInvocation.snapshot().native == before.native + 1)
            #expect(y.shape == [10, 1, 16])
            #expect(y.dtype == .bfloat16)
            #expect(
                Support.isClose(y, expected, atol: 5e-2, rtol: 2e-2),
                "max difference \(Support.maxAbsDifference(y, expected))")
        }

        /// The QMV kernel does not depend on the expert count: the A3B bank
        /// (256 experts, top-8) and a 4-expert bank take it too. Sorted and
        /// unsorted rows give the same bits for the same (row, expert) pair.
        @Test func indexedQMVServesEveryExpertCount() throws {
            for (experts, topK) in [(256, 8), (4, 2)] {
                let packed = Support.packed(
                    [experts, 16, 128], bits: 4, groupSize: 64, seed: UInt64(6130 + experts))
                let rows: [Int32] = (0 ..< topK).map { Int32(($0 * 37 + 5) % experts) }
                let indices = MLXArray(rows, [topK])
                let x = Support.input([topK, 1, 128], seed: UInt64(6131 + experts))
                let before = Qwen4ExpGatherQMMInvocation.snapshot()
                let unsorted = try #require(Self.call(x, indices, packed, sorted: false))
                let order = rows.indices.sorted { rows[$0] < rows[$1] }
                let sortedRows = MLXArray(order.map { rows[$0] }, [topK])
                let sortedX = x[MLXArray(order.map(Int32.init))]
                let sorted = try #require(Self.call(sortedX, sortedRows, packed, sorted: true))
                #expect(Qwen4ExpGatherQMMInvocation.snapshot().native == before.native + 2)
                let w = Support.dequantizedFloat32(
                    packed.weight, scales: packed.scales, biases: packed.biases, bits: 4,
                    groupSize: 64)
                let expected = (w[indices] * x.asType(.float32)).sum(axis: -1)
                    .reshaped([topK, 1, 16])
                eval(unsorted, sorted, expected)
                #expect(unsorted.dtype == .bfloat16)
                #expect(
                    Support.isClose(unsorted, expected, atol: 5e-2, rtol: 2e-2),
                    "E=\(experts) max difference \(Support.maxAbsDifference(unsorted, expected))")
                for (slot, row) in order.enumerated() {
                    #expect(
                        Support.bitPatterns(sorted[slot]) == Support.bitPatterns(unsorted[row]),
                        "E=\(experts) slot \(slot)")
                }
            }
        }

        /// The misses are counted by kind and return nil.
        @Test func ineligibleInputsAreCountedAndReturnNil() {
            let packed = Support.packed(
                [Self.experts, 16, 96], bits: 4, groupSize: 32, seed: 6110)
            let indices = MLXArray([Int32(1), 2], [2])
            let x = Support.input([2, 1, 96], seed: 6111)
            let before = Qwen4ExpGatherQMMInvocation.snapshot()

            // Group size 32 is not a Qwen4 expert bank.
            #expect(Support.isNil(Self.call(x, indices, packed, sorted: false, groupSize: 32)))

            let bank = Support.packed(
                [Self.experts, 16, 128], bits: 4, groupSize: 64, seed: 6114)
            // Float16 biases are not the Flash-Next bank.
            let odd = (
                weight: bank.weight, scales: bank.scales, biases: bank.biases.asType(.float16)
            )
            #expect(
                Support.isNil(
                    Self.call(Support.input([2, 1, 128], seed: 6115), indices, odd, sorted: false)))
            // Unsorted rows past the multirow assignment limit miss the QMV
            // kernel and stay on the stock path.
            let wider = Support.input(
                [Qwen4ExpAffineQMV.maxUnsortedAssignments + 1, 1, 128], seed: 6117)
            let widerIndices = MLXArray.zeros(
                [Qwen4ExpAffineQMV.maxUnsortedAssignments + 1], dtype: .int32)
            #expect(Support.isNil(Self.call(wider, widerIndices, bank, sorted: false)))
            // Sorted rows past 256 assignments and below 2048 miss the tile geometry.
            let wide = Support.input([300, 1, 128], seed: 6116)
            let wideIndices = MLXArray.zeros([300], dtype: .int32)
            #expect(Support.isNil(Self.call(wide, wideIndices, bank, sorted: true)))

            let after = Qwen4ExpGatherQMMInvocation.snapshot()
            #expect(after.missDtype == before.missDtype + 2)
            #expect(after.missSorted == before.missSorted + 1)
            #expect(after.missGeometry == before.missGeometry + 1)
            #expect(after.native == before.native)
            #expect(after.line.hasPrefix("gatherQmm native="))
        }

        @Test func geometryRules() {
            #expect(Qwen4ExpGatherQMM.isEnabled(environment: [:]))
            #expect(!Qwen4ExpGatherQMM.isEnabled(environment: [Qwen4ExpGatherQMM.envFlag: "no"]))
            func matches(
                assignments: Int = 2048, inputDim: Int = 2560, outputDim: Int = 640,
                experts: Int = 512
            ) -> Bool {
                Qwen4ExpGatherQMM.matchesGeometry(
                    assignments: assignments, inputDim: inputDim, outputDim: outputDim,
                    experts: experts)
            }
            #expect(matches())
            #expect(matches(outputDim: 1280), "fused gate and up")
            #expect(matches(inputDim: 640, outputDim: 2560), "down")
            #expect(!matches(experts: 256))
            #expect(!matches(assignments: 2047))
            #expect(!matches(inputDim: 0))
            #expect(!matches(inputDim: 2592), "K is not a multiple of 64")
            #expect(!matches(outputDim: 650), "N is not a multiple of 32")
            #expect(!matches(inputDim: 1280, outputDim: 640), "not a Flash-Next shape")
            #expect(matches(inputDim: 2048, outputDim: 1024, experts: 256), "A3B fused gate and up")
            #expect(matches(inputDim: 2048, outputDim: 512, experts: 256), "A3B gate or up")
            #expect(matches(inputDim: 512, outputDim: 2048, experts: 256), "A3B down")
            #expect(!matches(inputDim: 2048, outputDim: 1024, experts: 512), "A3B shape, E=512")
            #expect(
                !matches(inputDim: 2560, outputDim: 1280, experts: 256), "Flash-Next shape, E=256")
            #expect(!matches(inputDim: 2048, outputDim: 1024, experts: 128))
        }

        /// The tile builder runs one thread per expert. Flash-Next keeps its
        /// kernel name and its source text byte for byte (checksum of the
        /// source before the expert count became a parameter).
        @Test func flashNextBuilderSourceIsUnchanged() {
            #expect(Qwen4ExpGatherQMM.expertCount == 512)
            #expect(qwen4GatherBuilderName(experts: 512) == "qwen4_build_sorted_expert_tiles_e512")
            #expect(qwen4GatherBuilderName(experts: 256) == "qwen4_build_sorted_expert_tiles_e256")
            let flashNext = qwen4GatherBuilderSource(experts: 512)
            #expect(flashNext.utf8.count == 2963)
            #expect(Support.fnv1a64(flashNext) == 0xC869_0FFE_6199_8551)
            #expect(
                qwen4GatherBuilderSource(experts: 256).contains(
                    "constexpr uint expert_count = 256;"))
        }

        /// Prefill: 2048 sorted assignments in the Flash-Next down shape
        /// (K=640, N=2560) go to the expert-tile kernel. The bank holds all
        /// 512 experts (420 MB of packed weight). The rows are in 64 expert
        /// segments of 40 or 24 rows, so the kernel runs full 32-row tiles,
        /// partial tiles of more than 16 rows and tiles of 8 rows.
        ///
        /// The reference is the stock `gatherQuantizedMM` with sorted
        /// indices. Both round the output to bfloat16 once, from a float32
        /// accumulator. The outputs have a standard deviation near 2, so
        /// the tolerance is `5e-2 + 2e-2 * |reference|` (two rounding steps
        /// and the order of the sums).
        @Test func sortedPrefillUsesTheExpertTileKernel() throws {
            let inputs = 640
            let outputs = 2560
            let packedInputs = inputs * 4 / 32
            // Unique random packed rows for 8 experts, repeated to fill the
            // bank. The scales differ for each of the 512 experts.
            let base = MLXRandom.randInt(
                0 ..< Int32(1 << 30), [8, outputs, packedInputs], key: MLXRandom.key(6120)
            ).asType(.uint32)
            let weight = tiled(base, repetitions: [Self.experts / 8, 1, 1])
            let scales =
                (abs(
                    MLXRandom.normal(
                        [Self.experts, outputs, inputs / 64], key: MLXRandom.key(6121)))
                * Float(0.004) + Float(0.008)).asType(.bfloat16)
            let biases = (scales.asType(.float32) * Float(-8)).asType(.bfloat16)
            eval(weight, scales, biases)

            var rows: [Int32] = []
            for segment in 0 ..< 64 {
                let count = segment.isMultiple(of: 2) ? 40 : 24
                rows += Array(repeating: Int32(segment * 8), count: count)
            }
            #expect(rows.count == 2048)
            let indices = MLXArray(rows, [2048])
            let x = Support.input([2048, 1, inputs], seed: 6122)

            let before = Qwen4ExpGatherQMMInvocation.snapshot()
            let y = try #require(
                Self.call(x, indices, (weight, scales, biases), sorted: true))
            let expected = gatherQuantizedMM(
                x, weight, scales: scales, biases: biases, rhsIndices: indices,
                transpose: true, groupSize: 64, bits: 4, mode: .affine, sortedIndices: true)
            eval(y, expected)
            #expect(Qwen4ExpGatherQMMInvocation.snapshot().native == before.native + 1)
            #expect(y.shape == [2048, 1, outputs])
            #expect(y.dtype == .bfloat16)
            #expect(
                Support.isClose(y, expected, atol: 5e-2, rtol: 2e-2),
                "max difference \(Support.maxAbsDifference(y, expected))")
        }

        /// Prefill at the A3B bank (256 experts): 2048 sorted assignments in
        /// the down shape (K=512, N=2048) and the fused gate/up shape
        /// (K=2048, N=1024) go to the expert-tile kernel through the 256-thread
        /// builder. Expert segments of 40 and 24 rows exercise full, partial
        /// and short tiles. Reference and tolerance as in the Flash-Next case.
        @Test func sortedPrefillUsesTheExpertTileKernelAtA3B() throws {
            let g = Qwen4ExpExpertGeometry.a3b
            var rows: [Int32] = []
            for segment in 0 ..< 64 {
                let count = segment.isMultiple(of: 2) ? 40 : 24
                rows += Array(repeating: Int32(segment * 4 + 1), count: count)
            }
            #expect(rows.count == 2048)
            let indices = MLXArray(rows, [2048])
            for (inputs, outputs) in [(g.intermediate, g.hidden), (g.hidden, 2 * g.intermediate)] {
                let bank = Support.expertBank(
                    experts: g.experts, outputs: outputs, inputs: inputs,
                    seed: UInt64(6140 + inputs))
                let x = Support.input([2048, 1, inputs], seed: UInt64(6141 + inputs))
                let before = Qwen4ExpGatherQMMInvocation.snapshot()
                let y = try #require(Self.call(x, indices, bank, sorted: true))
                let expected = gatherQuantizedMM(
                    x, bank.weight, scales: bank.scales, biases: bank.biases, rhsIndices: indices,
                    transpose: true, groupSize: 64, bits: 4, mode: .affine, sortedIndices: true)
                eval(y, expected)
                let after = Qwen4ExpGatherQMMInvocation.snapshot()
                #expect(after.native == before.native + 1, "K=\(inputs) N=\(outputs)")
                #expect(after.missGeometry == before.missGeometry)
                #expect(y.shape == [2048, 1, outputs])
                #expect(y.dtype == .bfloat16)
                #expect(
                    Support.isClose(y, expected, atol: 5e-2, rtol: 2e-2),
                    "K=\(inputs) N=\(outputs) max difference \(Support.maxAbsDifference(y, expected))"
                )
            }
            Memory.clearCache()
        }
    }
}
