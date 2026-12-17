import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {

    /// Tests of the Qwen4 affine quantized matrix-vector kernels in
    /// `Qwen4ExpAffineQMV.swift`: `tryMatmul` (dense decode and verify) and
    /// `tryGather` (expert decode).
    ///
    /// Each case compares the kernel output with a float32 reference: the
    /// packed weight dequantized to float32, times the input in float32.
    ///
    /// Tolerance against the float32 reference: `5e-2 + 2e-2 * |reference|`.
    /// The kernel keeps a float32 accumulator and rounds the output once
    /// to bfloat16 (relative step 2^-8). It also adds the input values for
    /// the bias term in groups of 4 or 8 in the input dtype, as the stock
    /// MLX `qmv` does, so the bias term carries bfloat16 rounding. For 4, 5
    /// and 6 bits this gives differences up to 0.034 on outputs near 1 on
    /// the CI runner. 8 bits adds one value at a time.
    ///
    /// The dense kernel is also compared with the stock `quantizedMM`
    /// with the same bound, because the stock kernel can add the input
    /// values in another order.
    @Suite(.serialized)
    struct Qwen4ExpAffineQMVTests {
        typealias Support = Qwen4ExpKernelSupport

        static let atol: Float = 5e-2
        static let rtol: Float = 2e-2

        struct Case: CustomStringConvertible, Sendable {
            let bits: Int
            let groupSize: Int
            let tokens: Int
            let inputs: Int
            let outputs: Int
            /// The value of `packsPerThread` for this shape: 2 is the fast
            /// layout, 1 is the layout for shapes that are not aligned.
            let packs: Int

            var description: String {
                "bits=\(bits) gs=\(groupSize) T=\(tokens) K=\(inputs) N=\(outputs)"
            }
        }

        /// Each bit width and group size, in two shapes:
        /// - K=512, N=16: the fast layout (two packs for each lane).
        /// - K=640, N=4: the layout with one pack for each lane. N=4 is less
        ///   than one 8-row tile, and K=640 leaves a K tail for 4 and 5 bits.
        static let cases: [Case] = {
            var cases: [Case] = []
            for bits in [4, 5, 6, 8] {
                for groupSize in [64, 128] {
                    cases.append(
                        Case(
                            bits: bits, groupSize: groupSize, tokens: 1, inputs: 512,
                            outputs: 16, packs: 2))
                    cases.append(
                        Case(
                            bits: bits, groupSize: groupSize, tokens: 3, inputs: 640,
                            outputs: 4, packs: 1))
                }
            }
            return cases
        }()

        static func reference(
            _ x: MLXArray, _ packed: (weight: MLXArray, scales: MLXArray, biases: MLXArray),
            bits: Int, groupSize: Int
        ) -> MLXArray {
            let w = Support.dequantizedFloat32(
                packed.weight, scales: packed.scales, biases: packed.biases, bits: bits,
                groupSize: groupSize)
            return matmul(x.asType(.float32), w.T)
        }

        @Test(arguments: cases)
        func denseMatchesDequantizedReference(_ c: Case) throws {
            #expect(
                Qwen4ExpAffineQMV.packsPerThread(
                    inputDim: c.inputs, outputDim: c.outputs, bits: c.bits) == c.packs)
            #expect(
                Qwen4ExpAffineQMV.matchesDecodeGeometry(
                    tokens: c.tokens, inputDim: c.inputs, outputDim: c.outputs, bits: c.bits,
                    groupSize: c.groupSize))
            let packed = Support.packed(
                [c.outputs, c.inputs], bits: c.bits, groupSize: c.groupSize, seed: 4100)
            let x = Support.input([c.tokens, c.inputs], seed: 4101)
            let before = Qwen4ExpAffineQMVInvocation.snapshot().native
            let y = try #require(
                Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: packed.weight, scales: packed.scales, biases: packed.biases,
                    bits: c.bits, groupSize: c.groupSize, environment: [:]),
                "\(c)")
            let expected = Self.reference(x, packed, bits: c.bits, groupSize: c.groupSize)
            eval(y, expected)
            #expect(Qwen4ExpAffineQMVInvocation.snapshot().native == before + 1)
            #expect(y.shape == [c.tokens, c.outputs])
            #expect(y.dtype == .bfloat16)
            #expect(
                Support.isClose(y, expected, atol: Self.atol, rtol: Self.rtol),
                "\(c): max difference \(Support.maxAbsDifference(y, expected))")
            let stock = quantizedMM(
                x, packed.weight, scales: packed.scales, biases: packed.biases, transpose: true,
                groupSize: c.groupSize, bits: c.bits, mode: .affine)
            #expect(
                Support.isClose(y, stock, atol: Self.atol, rtol: Self.rtol),
                "\(c): max difference to stock \(Support.maxAbsDifference(y, stock))")
        }

        /// The token-minor grid (`DARKBLOOM_QWEN4_QMV_TOKEN_MINOR`) changes
        /// only which threadgroup computes which (token, tile): every window
        /// width is bit-identical to the token-major kernel, and every window
        /// row to that token alone (verify columns equal serial decode).
        @Test(arguments: [4, 5, 6, 8])
        func tokenMinorOrderIsBitIdentical(_ bits: Int) throws {
            let shapes: [(inputs: Int, outputs: Int, groupSize: Int)] = [
                (2048, 264, 64), (2048, 4096, 64), (640, 4, 64), (512, 16, 128),
                (4096, 2048, 64),
            ]
            for (index, shape) in shapes.enumerated() {
                let packed = Support.packed(
                    [shape.outputs, shape.inputs], bits: bits, groupSize: shape.groupSize,
                    seed: UInt64(4200 + 10 * bits + index))
                let x = Support.input([8, shape.inputs], seed: UInt64(4300 + 10 * bits + index))
                func run(_ input: MLXArray, tokenMinor: Bool) throws -> MLXArray {
                    try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: input, weight: packed.weight, scales: packed.scales,
                            biases: packed.biases, bits: bits, groupSize: shape.groupSize,
                            environment: [:], tokenMinor: tokenMinor))
                }
                let rows = try (0 ..< 8).map { try run(x[$0 ..< $0 + 1], tokenMinor: true) }
                for tokens in 1 ... 8 {
                    let window = x[0 ..< tokens]
                    let major = try run(window, tokenMinor: false)
                    let minor = try run(window, tokenMinor: true)
                    eval(major, minor)
                    #expect(
                        arrayEqual(major, minor).item(Bool.self),
                        "bits=\(bits) \(shape) T=\(tokens): token-minor differs from token-major")
                    for row in 0 ..< tokens {
                        #expect(
                            arrayEqual(minor[row ..< row + 1], rows[row]).item(Bool.self),
                            "bits=\(bits) \(shape) T=\(tokens) row \(row) differs from serial")
                    }
                }
            }
        }

        /// Token-grouped threadgroups (one output tile, every token's
        /// simdgroups) reproduce the token-major kernel bit for bit at every
        /// grouped width, and each window row equals that token alone through
        /// the decode kernel (verify columns equal serial decode). Includes the
        /// lm_head geometry (K=2048, 6-bit) and N tails.
        @Test(arguments: [4, 5, 6, 8])
        func tokenGroupedOrderIsBitIdentical(_ bits: Int) throws {
            let shapes: [(inputs: Int, outputs: Int, groupSize: Int)] = [
                (2048, 264, 64), (2048, 4096, 64), (640, 4, 64), (512, 16, 128),
                (4096, 2048, 64), (2048, 12_352, 64), (2048, 1_036, 128),
            ]
            for (index, shape) in shapes.enumerated() {
                let packed = Support.packed(
                    [shape.outputs, shape.inputs], bits: bits, groupSize: shape.groupSize,
                    seed: UInt64(4500 + 10 * bits + index))
                let x = Support.input([1, 8, shape.inputs], seed: UInt64(4600 + 10 * bits + index))
                func run(_ input: MLXArray, grouped: Bool, tokenMinor: Bool = true) throws
                    -> MLXArray
                {
                    try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: input, weight: packed.weight, scales: packed.scales,
                            biases: packed.biases, bits: bits, groupSize: shape.groupSize,
                            environment: [:], tokenMinor: tokenMinor, tokenGrouped: grouped))
                }
                let rows = try (0 ..< 8).map {
                    try run(x[0..., $0 ..< $0 + 1], grouped: false)
                }
                for tokens in 2 ... Qwen4ExpAffineQMV.maxGroupedTokens {
                    let window = x[0..., 0 ..< tokens]
                    let major = try run(window, grouped: false, tokenMinor: false)
                    let grouped = try run(window, grouped: true)
                    eval(major, grouped)
                    #expect(grouped.shape == [1, tokens, shape.outputs])
                    #expect(
                        arrayEqual(major, grouped).item(Bool.self),
                        "bits=\(bits) \(shape) T=\(tokens): token-grouped differs from token-major")
                    for row in 0 ..< tokens {
                        #expect(
                            arrayEqual(grouped[0..., row ..< row + 1], rows[row]).item(Bool.self),
                            "bits=\(bits) \(shape) T=\(tokens) row \(row) differs from serial")
                    }
                }
            }
        }

        /// A window of a long-row shape (the decode token takes the K-split
        /// kernel) runs the K-split kernel per row: every row of a 2...16-row
        /// window equals that token alone (the decode bits) and the
        /// token-grouped window, and the switch keeps the grouped kernel.
        @Test(arguments: [4, 8])
        func splitWindowRowsKeepTheirDecodeBits(_ bits: Int) throws {
            let shapes: [(inputs: Int, outputs: Int, groupSize: Int)] = [
                (4096, 2048, 64), (8192, 1024, 64), (4096, 264, 64),
            ]
            for (index, shape) in shapes.enumerated() {
                let packed = Support.packed(
                    [shape.outputs, shape.inputs], bits: bits, groupSize: shape.groupSize,
                    seed: UInt64(4700 + 10 * bits + index))
                let x = Support.input(
                    [1, 16, shape.inputs], seed: UInt64(4800 + 10 * bits + index))
                let splits = Qwen4ExpAffineQMV.splitsRows(
                    inputDim: shape.inputs, outputDim: shape.outputs, bits: bits)
                func run(_ input: MLXArray, split: Bool) throws -> MLXArray {
                    try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: input, weight: packed.weight, scales: packed.scales,
                            biases: packed.biases, bits: bits, groupSize: shape.groupSize,
                            environment: [:], tokenGrouped: true, splitWindow: split))
                }
                let rows = try (0 ..< 16).map { try run(x[0..., $0 ..< $0 + 1], split: true) }
                for tokens in [2, 3, 4, 5, 8, 16] {
                    let window = x[0..., 0 ..< tokens]
                    let split = try run(window, split: true)
                    eval(split)
                    #expect(split.shape == [1, tokens, shape.outputs])
                    for row in 0 ..< tokens {
                        #expect(
                            arrayEqual(split[0..., row ..< row + 1], rows[row]).item(Bool.self),
                            "bits=\(bits) \(shape) splits=\(splits) T=\(tokens) row \(row)")
                    }
                    if tokens <= Qwen4ExpAffineQMV.maxGroupedTokens {
                        let grouped = try run(window, split: false)
                        #expect(
                            arrayEqual(split, grouped).item(Bool.self),
                            "bits=\(bits) \(shape) T=\(tokens): split window differs from grouped")
                    }
                }
            }
            // K = 4096 at 8 bits is a K-split shape (o_proj); 2048 is not.
            #expect(Qwen4ExpAffineQMV.splitsRows(inputDim: 4096, outputDim: 2048, bits: 8))
            #expect(!Qwen4ExpAffineQMV.splitsRows(inputDim: 2048, outputDim: 4096, bits: 8))
        }

        /// The multi-token kernel (each weight pack converted once, reused by
        /// every token) gives every row of a 2...8-token window the bits of
        /// that token alone through the decode kernel, over several seeds and
        /// the A3B geometries (8-bit projections, 6-bit lm_head, g128 shared
        /// expert) plus N tails. Any difference keeps the kernel off.
        @Test(arguments: [4, 5, 6, 8])
        func multiTokenRowsKeepTheirOneTokenBits(_ bits: Int) throws {
            let shapes: [(inputs: Int, outputs: Int, groupSize: Int)] = [
                (2048, 12_352, 64), (4096, 2048, 64), (2048, 1_024, 128), (512, 2048, 64),
                (2048, 1_036, 64), (640, 4, 64), (2048, 65_536, 64),
            ]
            var mismatches = 0
            var compared = 0
            for (index, shape) in shapes.enumerated() {
                for seedOffset in 0 ..< 3 {
                    let seed = UInt64(4700 + 100 * seedOffset + 10 * bits + index)
                    let packed = Support.packed(
                        [shape.outputs, shape.inputs], bits: bits, groupSize: shape.groupSize,
                        seed: seed)
                    let x = Support.input([1, 8, shape.inputs], seed: seed + 50)
                    func run(_ input: MLXArray, multi: Bool) throws -> MLXArray {
                        try #require(
                            Qwen4ExpAffineQMV.tryMatmul(
                                x: input, weight: packed.weight, scales: packed.scales,
                                biases: packed.biases, bits: bits, groupSize: shape.groupSize,
                                environment: [:], tokenGrouped: false, multiToken: multi))
                    }
                    let rows = try (0 ..< 8).map { try run(x[0..., $0 ..< $0 + 1], multi: false) }
                    for tokens in 2 ... Qwen4ExpAffineQMV.maxMultiTokens {
                        let window = try run(x[0..., 0 ..< tokens], multi: true)
                        eval(window)
                        #expect(window.shape == [1, tokens, shape.outputs])
                        for row in 0 ..< tokens {
                            compared += 1
                            if !arrayEqual(window[0..., row ..< row + 1], rows[row]).item(Bool.self)
                            {
                                mismatches += 1
                                let diff = Support.maxAbsDifference(
                                    window[0..., row ..< row + 1], rows[row])
                                Issue.record(
                                    "bits=\(bits) \(shape) seed=\(seedOffset) T=\(tokens) row \(row): max diff \(diff)"
                                )
                            }
                        }
                    }
                    Memory.clearCache()
                }
            }
            #expect(mismatches == 0, "\(mismatches) of \(compared) rows differ")
        }

        /// Exact multirow rows (`[B, 1, K]`, several requests) on the
        /// multi-token kernel: every row has the bits of that row alone
        /// through the one-token kernel, 2...8 rows, at the A3B projection
        /// shapes; the token-grouped multirow kernel agrees.
        @Test(arguments: [4, 6, 8])
        func multirowRowsOnTheMultiTokenKernelKeepTheirOneRowBits(_ bits: Int) throws {
            let shapes: [(inputs: Int, outputs: Int, groupSize: Int)] = [
                (2048, 12_352, 64), (4096, 2048, 64), (2048, 8192, 64), (2048, 1_036, 64),
                (512, 2048, 128),
            ]
            for (index, shape) in shapes.enumerated() {
                let seed = UInt64(5_100 + 10 * bits + index)
                let packed = Support.packed(
                    [shape.outputs, shape.inputs], bits: bits, groupSize: shape.groupSize,
                    seed: seed)
                let x = Support.input([8, 1, shape.inputs], seed: seed + 50)
                func run(_ input: MLXArray, multi: Bool) throws -> MLXArray {
                    try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: input, weight: packed.weight, scales: packed.scales,
                            biases: packed.biases, bits: bits, groupSize: shape.groupSize,
                            environment: [:], multirowMultiToken: multi))
                }
                let ones = try (0 ..< 8).map { try run(x[$0 ..< $0 + 1], multi: false) }
                for rows in 2 ... 8 {
                    let multi = try run(x[0 ..< rows], multi: true)
                    let grouped = try run(x[0 ..< rows], multi: false)
                    eval(multi, grouped)
                    #expect(multi.shape == [rows, 1, shape.outputs])
                    #expect(arrayEqual(multi, grouped).item(Bool.self), "\(shape) rows=\(rows)")
                    for row in 0 ..< rows {
                        #expect(
                            arrayEqual(multi[row ..< row + 1], ones[row]).item(Bool.self),
                            "bits=\(bits) \(shape) rows=\(rows) row \(row)")
                    }
                }
                Memory.clearCache()
            }
        }

        /// The routing order of the split window (one request's K-split
        /// windows) and the multirow multi-token kernel: a one-request K-split
        /// window takes the split window; a multirow call of a non-K-split
        /// shape takes the multi-token kernel; a multirow K-split call takes
        /// the split window with `multirowSplitWindow` and keeps the later
        /// layouts (grouped / rows-adjacent) without it, as does a one-request
        /// window of a non-K-split shape without `multiToken`.
        @Test func splitWindowAndMultirowMultiTokenPrecedence() {
            // 8-bit: K = 4096 splits (16 blocks of 256), K = 2048 does not.
            #expect(Qwen4ExpAffineQMV.splitsRows(inputDim: 4096, outputDim: 2048, bits: 8))
            #expect(!Qwen4ExpAffineQMV.splitsRows(inputDim: 2048, outputDim: 12_352, bits: 8))
            func route(_ rows: Int, multirow: Bool, k: Int, n: Int, multiToken: Bool = false)
                -> Qwen4ExpAffineQMV.WindowRoute
            {
                Qwen4ExpAffineQMV.windowRoute(
                    rows: rows, multirow: multirow, inputDim: k, outputDim: n, bits: 8,
                    splitWindow: true, multiToken: multiToken, multirowMultiToken: true)
            }
            #expect(route(3, multirow: false, k: 4096, n: 2048) == .splitWindow)
            #expect(route(16, multirow: false, k: 4096, n: 2048) == .splitWindow)
            #expect(route(3, multirow: false, k: 4096, n: 2048, multiToken: true) == .splitWindow)
            #expect(route(5, multirow: true, k: 2048, n: 12_352) == .multiToken)
            #expect(route(8, multirow: true, k: 2048, n: 12_352) == .multiToken)
            #expect(route(12, multirow: true, k: 2048, n: 12_352) == .other)
            #expect(route(5, multirow: true, k: 4096, n: 2048) == .other)
            #expect(route(3, multirow: false, k: 2048, n: 12_352) == .other)
            #expect(route(3, multirow: false, k: 2048, n: 12_352, multiToken: true) == .multiToken)
            #expect(route(1, multirow: false, k: 4096, n: 2048) == .other)
            #expect(
                Qwen4ExpAffineQMV.windowRoute(
                    rows: 3, multirow: false, inputDim: 4096, outputDim: 2048, bits: 8,
                    splitWindow: false, multiToken: false, multirowMultiToken: true) == .other)
            #expect(
                Qwen4ExpAffineQMV.windowRoute(
                    rows: 5, multirow: true, inputDim: 2048, outputDim: 12_352, bits: 8,
                    splitWindow: true, multiToken: false, multirowMultiToken: false) == .other)
            // `multirowSplitWindow`: multirow K-split calls of 2 ... 6 rows take
            // the split window; other shapes and widths keep their routes.
            func multirowRoute(_ rows: Int, k: Int, n: Int, on: Bool = true)
                -> Qwen4ExpAffineQMV.WindowRoute
            {
                Qwen4ExpAffineQMV.windowRoute(
                    rows: rows, multirow: true, inputDim: k, outputDim: n, bits: 8,
                    splitWindow: true, multiToken: false, multirowMultiToken: true,
                    multirowSplitWindow: on)
            }
            #expect(Qwen4ExpAffineQMV.multirowSplitWindowMaxRows == 6)
            #expect(multirowRoute(2, k: 4096, n: 2048) == .splitWindow)
            #expect(multirowRoute(5, k: 4096, n: 2048) == .splitWindow)
            #expect(multirowRoute(6, k: 4096, n: 2048) == .splitWindow)
            #expect(multirowRoute(7, k: 4096, n: 2048) == .other)
            #expect(multirowRoute(8, k: 4096, n: 2048) == .other)
            #expect(multirowRoute(16, k: 4096, n: 2048) == .other)
            // One-request windows keep the split window to `maxTokens`.
            #expect(route(16, multirow: false, k: 4096, n: 2048) == .splitWindow)
            #expect(multirowRoute(5, k: 4096, n: 2048, on: false) == .other)
            #expect(multirowRoute(5, k: 2048, n: 12_352) == .multiToken)
        }

        /// Exact multirow rows (`[B, 1, K]` and `[B, T, K]`) of K-split shapes
        /// on the split window (`multirowSplitWindow`): every row has the bits
        /// of that row alone through the decode kernel (the K-split kernel),
        /// at every width (the split window to 6 rows, the token-grouped kernel
        /// to 8, rows-interleaved above), and the split window equals the route
        /// it replaces. Shapes that do not split keep their route (same bits).
        @Test(arguments: [4, 8])
        func multirowSplitWindowRowsKeepTheirOneRowBits(_ bits: Int) throws {
            let shapes: [(inputs: Int, outputs: Int, groupSize: Int)] = [
                (4096, 2048, 64), (8192, 1024, 64), (4096, 264, 64), (2048, 4096, 64),
            ]
            for (index, shape) in shapes.enumerated() {
                let seed = UInt64(5_300 + 10 * bits + index)
                let packed = Support.packed(
                    [shape.outputs, shape.inputs], bits: bits, groupSize: shape.groupSize,
                    seed: seed)
                let x = Support.input([16, 1, shape.inputs], seed: seed + 50)
                let splits = Qwen4ExpAffineQMV.splitsRows(
                    inputDim: shape.inputs, outputDim: shape.outputs, bits: bits)
                func run(_ input: MLXArray, split: Bool) throws -> MLXArray {
                    try #require(
                        Qwen4ExpAffineQMV.tryMatmul(
                            x: input, weight: packed.weight, scales: packed.scales,
                            biases: packed.biases, bits: bits, groupSize: shape.groupSize,
                            environment: [:], multirowSplitWindow: split))
                }
                let ones = try (0 ..< 16).map { try run(x[$0 ..< $0 + 1], split: true) }
                for rows in [2, 3, 4, 5, 6, 7, 8, 12, 16] {
                    let split = try run(x[0 ..< rows], split: true)
                    let grouped = try run(x[0 ..< rows], split: false)
                    eval(split, grouped)
                    #expect(split.shape == [rows, 1, shape.outputs])
                    #expect(
                        arrayEqual(split, grouped).item(Bool.self),
                        "bits=\(bits) \(shape) rows=\(rows): differs from the old route")
                    for row in 0 ..< rows {
                        #expect(
                            arrayEqual(split[row ..< row + 1], ones[row]).item(Bool.self),
                            "bits=\(bits) \(shape) splits=\(splits) rows=\(rows) row \(row)")
                    }
                }
                // Two requests' two-token windows (`[B, T, K]`, 4 flat rows).
                let cohort = x[0 ..< 4].reshaped(2, 2, shape.inputs)
                let windows = try run(cohort, split: true)
                eval(windows)
                #expect(windows.shape == [2, 2, shape.outputs])
                for row in 0 ..< 4 {
                    let window = windows[row / 2, row % 2].reshaped(1, 1, shape.outputs)
                    #expect(
                        arrayEqual(window, ones[row]).item(Bool.self),
                        "bits=\(bits) \(shape) cohort row \(row)")
                }
                Memory.clearCache()
            }
            #expect(Qwen4ExpAffineQMV.splitsRows(inputDim: 8192, outputDim: 1024, bits: 4))
            #expect(!Qwen4ExpAffineQMV.splitsRows(inputDim: 4096, outputDim: 2048, bits: 4))
        }

        /// A 3-D input keeps its leading axes. K=128 is shorter than one
        /// 256-value block, so only the bounded tail loop runs. A float16
        /// input is cast to the bfloat16 compute dtype.
        @Test func leadingAxesTailOnlyBlockAndFloat16Input() throws {
            let packed = Support.packed([20, 128], bits: 4, groupSize: 64, seed: 4110)
            let x = Support.input([1, 2, 128], seed: 4111)
            let y = try #require(
                Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: packed.weight, scales: packed.scales, biases: packed.biases,
                    bits: 4, groupSize: 64, environment: [:]))
            let expected = Self.reference(x, packed, bits: 4, groupSize: 64)
            #expect(y.shape == [1, 2, 20])
            #expect(
                Support.isClose(y, expected, atol: Self.atol, rtol: Self.rtol),
                "max difference \(Support.maxAbsDifference(y, expected))")

            let half = x.asType(.float16)
            let fromHalf = try #require(
                Qwen4ExpAffineQMV.tryMatmul(
                    x: half, weight: packed.weight, scales: packed.scales,
                    biases: packed.biases, bits: 4, groupSize: 64, environment: [:]))
            #expect(fromHalf.dtype == .bfloat16)
            #expect(
                Support.isClose(fromHalf, expected, atol: Self.atol, rtol: Self.rtol),
                "max difference \(Support.maxAbsDifference(fromHalf, expected))")
        }

        /// Float16 scales select float16 compute and a float16 output.
        @Test func float16ScalesComputeInFloat16() throws {
            let packed = Support.packed(
                [16, 512], bits: 4, groupSize: 64, dtype: .float16, seed: 4120)
            #expect(packed.scales.dtype == .float16)
            let x = Support.input([2, 512], dtype: .float16, seed: 4121)
            let y = try #require(
                Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: packed.weight, scales: packed.scales, biases: packed.biases,
                    bits: 4, groupSize: 64, environment: [:]))
            let expected = Self.reference(x, packed, bits: 4, groupSize: 64)
            #expect(y.dtype == .float16)
            #expect(
                Support.isClose(y, expected, atol: Self.atol, rtol: Self.rtol),
                "max difference \(Support.maxAbsDifference(y, expected))")
        }

        /// Shapes and dtypes outside the kernel contract return nil, so the
        /// caller keeps the stock path.
        @Test func ineligibleInputsReturnNil() {
            let packed = Support.packed([16, 512], bits: 4, groupSize: 64, seed: 4130)
            let x = Support.input([1, 512], seed: 4131)
            func run(
                _ x: MLXArray, weight: MLXArray? = nil, scales: MLXArray? = nil,
                biases: MLXArray? = nil, bits: Int = 4,
                environment: [String: String] = [:]
            ) -> MLXArray? {
                Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: weight ?? packed.weight, scales: scales ?? packed.scales,
                    biases: biases ?? packed.biases, bits: bits, groupSize: 64,
                    environment: environment)
            }
            #expect(Support.isNil(run(x, environment: [Qwen4ExpAffineQMV.envFlag: "0"])))
            #expect(Support.isNil(run(x.asType(.float32))))
            #expect(Support.isNil(run(Support.input([17, 512], seed: 4132))))
            #expect(Support.isNil(run(Support.input([512], seed: 4133))))
            #expect(
                Support.isNil(
                    run(
                        x, scales: packed.scales.asType(.float32),
                        biases: packed.biases.asType(.float32))))
            #expect(Support.isNil(run(x, biases: packed.biases.asType(.float16))))
            #expect(Support.isNil(run(x, weight: packed.weight.expandedDimensions(axis: 0))))
            #expect(Support.isNil(run(x, bits: 8)), "packed width does not match 8 bits")
        }

        @Test func geometryAndLayoutRules() {
            #expect(Qwen4ExpAffineQMV.isEnabled(environment: [:]))
            #expect(Qwen4ExpAffineQMV.isEnabled(environment: [Qwen4ExpAffineQMV.envFlag: "1"]))
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(
                    !Qwen4ExpAffineQMV.isEnabled(environment: [Qwen4ExpAffineQMV.envFlag: off]))
            }
            #expect(Qwen4ExpAffineQMV.packFactor(4) == 8)
            #expect(Qwen4ExpAffineQMV.packFactor(5) == 8)
            #expect(Qwen4ExpAffineQMV.packFactor(6) == 4)
            #expect(Qwen4ExpAffineQMV.packFactor(8) == 4)
            #expect(Qwen4ExpAffineQMV.bytesPerPack(4) == 4)
            #expect(Qwen4ExpAffineQMV.bytesPerPack(5) == 5)
            #expect(Qwen4ExpAffineQMV.bytesPerPack(6) == 3)
            #expect(Qwen4ExpAffineQMV.bytesPerPack(8) == 4)
            // The fast layout needs N % 8 == 0 and K % (packFactor * 64) == 0.
            #expect(Qwen4ExpAffineQMV.packsPerThread(inputDim: 512, outputDim: 8, bits: 4) == 2)
            #expect(Qwen4ExpAffineQMV.packsPerThread(inputDim: 256, outputDim: 8, bits: 4) == 1)
            #expect(Qwen4ExpAffineQMV.packsPerThread(inputDim: 256, outputDim: 8, bits: 8) == 2)
            #expect(Qwen4ExpAffineQMV.packsPerThread(inputDim: 512, outputDim: 12, bits: 4) == 1)

            func matches(
                tokens: Int = 1, inputDim: Int = 512, outputDim: Int = 16, bits: Int = 4,
                groupSize: Int = 64
            ) -> Bool {
                Qwen4ExpAffineQMV.matchesDecodeGeometry(
                    tokens: tokens, inputDim: inputDim, outputDim: outputDim, bits: bits,
                    groupSize: groupSize)
            }
            #expect(matches())
            #expect(matches(tokens: Qwen4ExpAffineQMV.maxTokens))
            #expect(!matches(tokens: 0))
            #expect(!matches(tokens: Qwen4ExpAffineQMV.maxTokens + 1))
            #expect(!matches(bits: 3))
            #expect(!matches(bits: 2))
            #expect(!matches(groupSize: 32))
            #expect(!matches(inputDim: 0))
            #expect(!matches(outputDim: 0))
            #expect(!matches(inputDim: 96, groupSize: 64), "K is not a multiple of the group")
            #expect(matches(outputDim: 1), "an N tail is allowed")
        }

        struct GatherCase: CustomStringConvertible, Sendable {
            let bits: Int
            let groupSize: Int
            let inputs: Int
            let outputs: Int

            var description: String { "bits=\(bits) gs=\(groupSize) K=\(inputs) N=\(outputs)" }
        }

        static let gatherCases: [GatherCase] = [
            GatherCase(bits: 4, groupSize: 64, inputs: 512, outputs: 16),
            GatherCase(bits: 4, groupSize: 128, inputs: 640, outputs: 4),
            GatherCase(bits: 5, groupSize: 64, inputs: 512, outputs: 16),
            GatherCase(bits: 6, groupSize: 64, inputs: 640, outputs: 4),
            GatherCase(bits: 8, groupSize: 128, inputs: 512, outputs: 16),
        ]

        /// Each assignment row uses the weight of its own expert. The
        /// reference takes the dequantized expert weights by index and
        /// multiplies each row in float32.
        @Test(arguments: gatherCases)
        func gatherMatchesPerExpertReference(_ c: GatherCase) throws {
            let experts = 4
            let packed = Support.packed(
                [experts, c.outputs, c.inputs], bits: c.bits, groupSize: c.groupSize,
                seed: 4200)
            let indices = MLXArray([Int32(3), 0, 2, 3, 1], [5])
            let x = Support.input([5, c.inputs], seed: 4201)
            let before = Qwen4ExpAffineQMVInvocation.snapshot().gatherNative
            let y = try #require(
                Qwen4ExpAffineQMV.tryGather(
                    x: x, indices: indices, weight: packed.weight, scales: packed.scales,
                    biases: packed.biases, bits: c.bits, groupSize: c.groupSize,
                    environment: [:]),
                "\(c)")
            let w = Support.dequantizedFloat32(
                packed.weight, scales: packed.scales, biases: packed.biases, bits: c.bits,
                groupSize: c.groupSize)
            let selected = w[indices]
            let expected = (selected * expandedDimensions(x.asType(.float32), axis: 1))
                .sum(axis: -1)
            eval(y, expected)
            #expect(Qwen4ExpAffineQMVInvocation.snapshot().gatherNative == before + 1)
            #expect(y.shape == [5, c.outputs])
            #expect(
                Support.isClose(y, expected, atol: Self.atol, rtol: Self.rtol),
                "\(c): max difference \(Support.maxAbsDifference(y, expected))")
        }

        /// Unsigned indices and a 3-D input with leading axes.
        @Test func gatherKeepsLeadingAxesWithUnsignedIndices() throws {
            let packed = Support.packed([3, 16, 512], bits: 4, groupSize: 64, seed: 4210)
            let indices = MLXArray([UInt32(2), 1], [2, 1])
            let x = Support.input([2, 1, 512], seed: 4211)
            let y = try #require(
                Qwen4ExpAffineQMV.tryGather(
                    x: x, indices: indices, weight: packed.weight, scales: packed.scales,
                    biases: packed.biases, bits: 4, groupSize: 64, environment: [:]))
            let w = Support.dequantizedFloat32(
                packed.weight, scales: packed.scales, biases: packed.biases, bits: 4,
                groupSize: 64)
            let selected = w[indices.reshaped([2]).asType(.int32)]
            let expected = (selected * x.asType(.float32)).sum(axis: -1).reshaped([2, 1, 16])
            #expect(y.shape == [2, 1, 16])
            #expect(
                Support.isClose(y, expected, atol: Self.atol, rtol: Self.rtol),
                "max difference \(Support.maxAbsDifference(y, expected))")
        }

        @Test func gatherRejectsIneligibleInputs() {
            let packed = Support.packed([2, 16, 512], bits: 4, groupSize: 64, seed: 4220)
            let indices = MLXArray([Int32(0), 1], [2])
            let x = Support.input([2, 512], seed: 4221)
            func run(
                _ x: MLXArray, indices: MLXArray, weight: MLXArray? = nil,
                scales: MLXArray? = nil, biases: MLXArray? = nil,
                environment: [String: String] = [:]
            ) -> MLXArray? {
                Qwen4ExpAffineQMV.tryGather(
                    x: x, indices: indices, weight: weight ?? packed.weight,
                    scales: scales ?? packed.scales, biases: biases ?? packed.biases, bits: 4,
                    groupSize: 64, environment: environment)
            }
            #expect(
                Support.isNil(
                    run(x, indices: indices, environment: [Qwen4ExpAffineQMV.envFlag: "off"])))
            #expect(
                Support.isNil(run(x, indices: MLXArray([Int32(0)], [1]))), "index count differs")
            #expect(Support.isNil(run(x, indices: indices, weight: packed.weight[0])))
            #expect(
                Support.isNil(
                    run(
                        x, indices: indices, scales: packed.scales.asType(.float32),
                        biases: packed.biases.asType(.float32))))
            let many = Qwen4ExpAffineQMV.maxAssignments + 1
            #expect(
                Support.isNil(
                    run(
                        Support.input([many, 512], seed: 4222),
                        indices: MLXArray.zeros([many], dtype: .int32))))
            #expect(Support.isNil(run(Support.input([512], seed: 4223), indices: indices)))
        }
    }
}
