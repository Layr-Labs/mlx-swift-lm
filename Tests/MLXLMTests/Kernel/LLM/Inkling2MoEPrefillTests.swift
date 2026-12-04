import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

/// The prefill expert kernels (M5 neural accelerators): accuracy against an
/// FP32 reference next to the sorted `gather_qmm` route, outputs independent of
/// chunking and company, and the module taking them only outside row-exact
/// steps. Skipped without the neural accelerators.
extension KernelTests {
    @Suite(.enabled(if: Inkling2PagedAttention.neuralAcceleratorsAvailable))
    struct Inkling2MoEPrefillTests {
        typealias Components = Inkling2ComponentTests

        static let gateCap: Float = 4
        static let upCap: Float = 25

        /// A bank of `format` with `rows` outputs and `columns` inputs, and its
        /// host-decoded FP32 weights `[experts, rows, columns]`.
        static func bank(
            _ format: Inkling2ExpertFormat, experts: Int, rows: Int, columns: Int, seed: UInt64
        ) throws -> (Inkling2ExpertBank, MLXArray) {
            if format == .dense {
                let w =
                    (MLXRandom.normal(
                        [experts, rows, columns], key: MLXRandom.key(seed)) * 0.05).asType(
                        .bfloat16)
                let bank = Inkling2DenseExpertBank(
                    experts: experts, inputDimensions: columns, outputDimensions: rows)
                try bank.update(
                    parameters: ModuleParameters.unflattened([("weight", w)]), verify: [.all])
                return (bank, w.asType(.float32))
            }
            let made =
                format == .nvfp4
                ? Components.nvfp4Bank(experts: experts, rows: rows, columns: columns, seed: seed)
                : Components.mxfp8Bank(experts: experts, rows: rows, columns: columns, seed: seed)
            let converted = try Inkling2Checkpoint.convertExperts(
                Components.checkpoint("w2", made.tensors),
                configuration: Inkling2ModelTests.config(), layer: "test")
            let bank = Inkling2QuantizedExpertBank(
                format: format, experts: experts, inputDimensions: columns, outputDimensions: rows)
            let parameters = converted.compactMap { key, value -> (String, MLXArray)? in
                key.hasPrefix("w2.") ? (String(key.dropFirst(3)), value) : nil
            }
            try bank.update(parameters: ModuleParameters.unflattened(parameters), verify: [.all])
            return (bank, MLXArray(made.dense, [experts, rows, columns]))
        }

        /// A bank of `format` filled from random bytes on the GPU (no host copy).
        static func randomBank(
            _ format: Inkling2ExpertFormat, experts: Int, rows: Int, columns: Int, seed: UInt64
        ) throws -> Inkling2ExpertBank {
            let key = MLXRandom.key(seed)
            let bank = Inkling2QuantizedExpertBank(
                format: format, experts: experts, inputDimensions: columns, outputDimensions: rows)
            var parameters: [(String, MLXArray)]
            if format == .nvfp4 {
                let words = MLXRandom.randInt(
                    low: 0, high: 256, [experts, rows, columns / 2], key: key
                )
                .asType(.uint8).view(dtype: .uint32)
                // Normal positive E4M3 block scales between 2^-3 and 2^2.
                let exponent = MLXRandom.randInt(
                    low: 4, high: 10, [experts, rows, columns / 16], key: MLXRandom.key(seed + 1))
                let mantissa = MLXRandom.randInt(
                    low: 0, high: 8, [experts, rows, columns / 16], key: MLXRandom.key(seed + 2))
                parameters = [
                    ("weight", words), ("scales", (exponent * 8 + mantissa).asType(.uint8)),
                    (
                        "global_scale",
                        MLXRandom.uniform(
                            low: 0.5, high: 3.5, [experts], key: MLXRandom.key(seed + 3))
                    ),
                ]
            } else {
                // E4M3 bytes with exponents 0-14 (no NaN codes), E8M0 scales 2^-16 to 2^-12.
                let shape = [experts, rows, columns]
                let sign = MLXRandom.randInt(low: 0, high: 2, shape, key: key)
                let exponent = MLXRandom.randInt(
                    low: 0, high: 15, shape, key: MLXRandom.key(seed + 1))
                let mantissa = MLXRandom.randInt(
                    low: 0, high: 8, shape, key: MLXRandom.key(seed + 2))
                let bytes = (sign * 128 + exponent * 8 + mantissa).asType(.uint8)
                parameters = [
                    ("weight", bytes.view(dtype: .uint32)),
                    (
                        "scales",
                        MLXRandom.randInt(
                            low: 111, high: 116, [experts, rows, columns / 32],
                            key: MLXRandom.key(seed + 3)
                        ).asType(.uint8)
                    ),
                ]
            }
            try bank.update(parameters: ModuleParameters.unflattened(parameters), verify: [.all])
            eval(bank)
            return bank
        }

        /// `tokens` rows of `topK` distinct experts each, drawn with uneven
        /// expert popularity (some experts get many rows, some none), and FP32
        /// weights that sum to 8 per row.
        static func routing(tokens: Int, experts: Int, topK: Int, seed: UInt64)
            -> (MLXArray, MLXArray)
        {
            var rng = Components.Lcg(state: seed)
            let popularity = (0 ..< experts).map { e -> Double in
                let u = Double(rng.next() % 10_000) / 10_000
                return 0.02 + pow(u, 4) * Double(e % 7 + 1)
            }
            var ids: [UInt32] = []
            var weights: [Float] = []
            for _ in 0 ..< tokens {
                var picked: [Int] = []
                while picked.count < topK {
                    var target =
                        Double(rng.next() % 1_000_000) / 1_000_000
                        * popularity.reduce(0, +)
                    var e = 0
                    while e < experts - 1, target >= popularity[e] {
                        target -= popularity[e]
                        e += 1
                    }
                    if !picked.contains(e) { picked.append(e) }
                }
                let raw = picked.map { _ in 0.1 + rng.unit() }
                let total = raw.reduce(0, +)
                ids += picked.map(UInt32.init)
                weights += raw.map { $0 / total * 8 }
            }
            return (MLXArray(ids, [tokens, topK]), MLXArray(weights, [tokens, topK]))
        }

        /// The sorted route: rows sorted by expert, `gather_qmm` on the
        /// sorted indices, the activation, down, unsort and the FP32 combine.
        static func sortedRoute(
            _ x: MLXArray, indices: MLXArray, weights: MLXArray, gateUp: Inkling2ExpertBank,
            down: Inkling2ExpertBank
        ) -> MLXArray {
            let rows = expandedDimensions(x, axes: [-2, -3])
            let (sortedRows, sortedIndices, inverse) = gatherSort(x: rows, indices: indices)
            let gu = gateUp(sortedRows, sortedIndices, sorted: true).asType(.float32)
            let gate = gu[.ellipsis, .stride(from: 0, by: 2)]
            let up = gu[.ellipsis, .stride(from: 1, by: 2)]
            let activated =
                (Inkling2Math.softcap(gate, gateCap) * sigmoid(gate)
                * Inkling2Math.softcap(up, upCap)).asType(x.dtype)
            let projected = scatterUnsort(
                x: down(activated, sortedIndices, sorted: true), invOrder: inverse,
                shape: indices.shape)
            let perExpert = projected.squeezed(axis: -2).asType(.float32)
            return (perExpert * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(
                x.dtype)
        }

        /// FP32 from the decoded weights without intermediate rounding (products
        /// on the CPU, so no TF32).
        static func reference(
            _ x: MLXArray, indices: MLXArray, weights: MLXArray, gateUp: MLXArray, down: MLXArray
        ) -> MLXArray {
            let xs = x.asType(.float32)
            let ids = indices.asArray(UInt32.self).map(Int.init)
            let topK = indices.dim(1)
            var rows: [MLXArray] = []
            for t in 0 ..< x.dim(0) {
                var acc = MLXArray.zeros([x.dim(1)], dtype: .float32)
                for slot in 0 ..< topK {
                    let e = ids[t * topK + slot]
                    let gu = matmul(gateUp[e], xs[t], stream: .cpu)
                    let gate = gu[.stride(from: 0, by: 2)]
                    let up = gu[.stride(from: 1, by: 2)]
                    let act =
                        tanh(gate / gateCap) * gateCap * sigmoid(gate) * tanh(up / upCap)
                        * upCap
                    acc = acc + matmul(down[e], act, stream: .cpu) * weights[t, slot]
                }
                rows.append(acc)
            }
            return stacked(rows)
        }

        static func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
            let x = a.asType(.float32).asArray(Float.self).map(Double.init)
            let y = b.asType(.float32).asArray(Float.self).map(Double.init)
            let dot = zip(x, y).reduce(0) { $0 + $1.0 * $1.1 }
            let nx = x.reduce(0) { $0 + $1 * $1 }.squareRoot()
            let ny = y.reduce(0) { $0 + $1 * $1 }.squareRoot()
            return dot / (nx * ny)
        }

        static func run(
            _ x: MLXArray, _ indices: MLXArray, _ weights: MLXArray, _ gateUp: Inkling2ExpertBank,
            _ down: Inkling2ExpertBank
        ) -> MLXArray {
            let (g, d) = (Inkling2MoEPrefill.Bank(gateUp)!, Inkling2MoEPrefill.Bank(down)!)
            let tile = Inkling2MoEPrefill.defaultTile
            precondition(
                Inkling2MoEPrefill.covers(
                    rows: x.dim(0), hidden: x.dim(1), dtype: x.dtype, topK: indices.dim(1),
                    gateUp: g, down: d, tile: tile))
            let y = Inkling2MoEPrefill.experts(
                x, indices: indices, weights: weights, gateUp: g, down: d, gateCap: gateCap,
                upCap: upCap, tile: tile)
            eval(y)
            return y
        }

        // MARK: Accuracy

        /// Cosine and max |error| / max |reference| against the FP32 reference,
        /// for the kernels and for the sorted `gather_qmm` route. The kernels
        /// may be more accurate (NVFP4 global scale in FP32), never notably less.
        @Test(arguments: [Inkling2ExpertFormat.nvfp4, .mxfp8, .dense])
        func matchesTheFP32ReferenceLikeTheSortedRoute(format: Inkling2ExpertFormat) throws {
            let (experts, hidden, intermediate, tokens, topK) = (16, 256, 128, 96, 8)
            let (gateUp, gateUpDense) = try Self.bank(
                format, experts: experts, rows: 2 * intermediate, columns: hidden, seed: 11)
            let (down, downDense) = try Self.bank(
                format, experts: experts, rows: hidden, columns: intermediate, seed: 12)
            let (indices, weights) = Self.routing(
                tokens: tokens, experts: experts, topK: topK, seed: 3)
            let x = (MLXRandom.normal([tokens, hidden], key: MLXRandom.key(4))).asType(.bfloat16)

            let kernel = Self.run(x, indices, weights, gateUp, down)
            let route = Self.sortedRoute(
                x, indices: indices, weights: weights, gateUp: gateUp, down: down)
            let reference = Self.reference(
                x, indices: indices, weights: weights, gateUp: gateUpDense, down: downDense)
            let scale = abs(reference).max().item(Float.self)
            let kernelError =
                abs(kernel.asType(.float32) - reference).max().item(Float.self) / scale
            let routeError = abs(route.asType(.float32) - reference).max().item(Float.self) / scale
            let (kernelCosine, routeCosine) = (
                Self.cosine(kernel, reference), Self.cosine(route, reference)
            )
            print(
                "inkling2-moe-prefill accuracy \(format): kernel cosine \(kernelCosine) max rel \(kernelError); sorted route cosine \(routeCosine) max rel \(routeError)"
            )
            #expect(kernelCosine >= 0.9999)
            #expect(kernelCosine >= routeCosine - 2e-6)
            #expect(kernelError <= routeError * 1.25 + 1e-4)
        }

        // MARK: Invariance

        /// Every token's output is bit-identical however the tokens are chunked,
        /// ordered or accompanied, and from run to run.
        @Test(arguments: [Inkling2ExpertFormat.nvfp4, .mxfp8])
        func outputsDoNotDependOnChunkingOrCompany(format: Inkling2ExpertFormat) throws {
            let (experts, hidden, intermediate, tokens, topK) = (32, 512, 256, 1024, 8)
            let gateUp = try Self.randomBank(
                format, experts: experts, rows: 2 * intermediate, columns: hidden, seed: 21)
            let down = try Self.randomBank(
                format, experts: experts, rows: hidden, columns: intermediate, seed: 22)
            try Self.checkInvariance(
                gateUp, down, hidden: hidden, tokens: tokens, topK: topK, experts: experts,
                chunks: [512, 256, 100, 7, 1])
        }

        /// The real expert shapes (128 experts, hidden 2,304, intermediate 1,152)
        /// at 2,048 and 512 tokens.
        @Test(arguments: [Inkling2ExpertFormat.nvfp4, .mxfp8])
        func realShapesAreInvariantAt2048And512(format: Inkling2ExpertFormat) throws {
            let (experts, hidden, intermediate, topK) = (128, 2304, 1152, 8)
            let gateUp = try Self.randomBank(
                format, experts: experts, rows: 2 * intermediate, columns: hidden, seed: 31)
            let down = try Self.randomBank(
                format, experts: experts, rows: hidden, columns: intermediate, seed: 32)
            try Self.checkInvariance(
                gateUp, down, hidden: hidden, tokens: 2048, topK: topK, experts: experts,
                chunks: [512])
        }

        static func checkInvariance(
            _ gateUp: Inkling2ExpertBank, _ down: Inkling2ExpertBank, hidden: Int, tokens: Int,
            topK: Int, experts: Int, chunks: [Int]
        ) throws {
            let (indices, weights) = routing(
                tokens: tokens, experts: experts, topK: topK, seed: 9)
            let x = MLXRandom.normal([tokens, hidden], key: MLXRandom.key(5)).asType(.bfloat16)
            let full = run(x, indices, weights, gateUp, down)
            #expect(arrayEqual(run(x, indices, weights, gateUp, down), full).item(Bool.self))

            for chunk in chunks {
                var parts: [MLXArray] = []
                var start = 0
                while start < tokens {
                    let end = min(tokens, start + chunk)
                    parts.append(
                        run(
                            x[start ..< end], indices[start ..< end], weights[start ..< end],
                            gateUp, down))
                    start = end
                }
                let joined = concatenated(parts, axis: 0)
                #expect(arrayEqual(joined, full).item(Bool.self), "chunk \(chunk)")
            }

            var rng = Components.Lcg(state: 77)
            var permutation = Array(0 ..< tokens)
            for i in stride(from: tokens - 1, to: 0, by: -1) {
                permutation.swapAt(i, Int(rng.next() % UInt64(i + 1)))
            }
            let p = MLXArray(permutation.map(Int32.init))
            let shuffled = run(x[p], indices[p], weights[p], gateUp, down)
            #expect(arrayEqual(shuffled, full[p]).item(Bool.self), "shuffled")

            // The first 100 tokens among 300 others, in a shuffled order.
            let company = Array(permutation.filter { $0 >= 100 }.prefix(300)) + Array(0 ..< 100)
            var mixed = company
            for i in stride(from: mixed.count - 1, to: 0, by: -1) {
                mixed.swapAt(i, Int(rng.next() % UInt64(i + 1)))
            }
            let m = MLXArray(mixed.map(Int32.init))
            let accompanied = run(x[m], indices[m], weights[m], gateUp, down)
            #expect(arrayEqual(accompanied, full[m]).item(Bool.self), "company")
        }

        // MARK: Module

        static func module() throws -> Inkling2SparseMoE {
            var base = Inkling2ModelTests.base
            var text = base["text_config"] as! [String: Any]
            text["hidden_size"] = 128
            text["intermediate_size"] = 64
            text["moe_intermediate_size"] = 64
            text["n_routed_experts"] = 16
            text["num_experts_per_tok"] = 8
            base["text_config"] = text
            let c = try SyntheticModel.configuration(Inkling2Configuration.self, base).text
            let moe = Inkling2SparseMoE(c, format: .dense)
            SyntheticModel.randomize(moe, seed: 8)
            let banks = moe.experts.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }
            try moe.experts.update(parameters: ModuleParameters.unflattened(banks), verify: [.all])
            eval(moe)
            return moe
        }

        /// Prefill calls take the kernels (same result as calling them on the
        /// router's output); row-exact steps and the off switch keep the old path.
        @Test func moduleTakesTheKernelsOnlyOutsideRowExactSteps() throws {
            let moe = try Self.module()
            let x = MLXRandom.normal([1, 40, 128], key: MLXRandom.key(6)).asType(.bfloat16)
            let flat = x.reshaped(40, 128)
            let (indices, weights) = moe.router(flat)
            let direct = Self.run(flat, indices, weights, moe.experts.gateUp, moe.experts.down)

            let on = Inkling2MoEPrefill.$override.withValue(true) { moe(x) }
            let off = Inkling2MoEPrefill.$override.withValue(false) { moe(x) }
            let rowExactOn = Inkling2RowExact.$active.withValue(true) {
                Inkling2MoEPrefill.$override.withValue(true) { moe(x) }
            }
            let rowExactOff = Inkling2RowExact.$active.withValue(true) {
                Inkling2MoEPrefill.$override.withValue(false) { moe(x) }
            }
            #expect(arrayEqual(on.reshaped(40, 128), direct).item(Bool.self))
            #expect(arrayEqual(rowExactOn, rowExactOff).item(Bool.self))
            // The sorted route differs only by rounding.
            let scale = abs(off.asType(.float32)).max().item(Float.self)
            #expect(
                abs(on.asType(.float32) - off.asType(.float32)).max().item(Float.self)
                    <= 0.02 * scale)
        }

        /// Fused prefill `combineAndConvolve` matches unfused `combineKernel` +
        /// `Inkling2StageFusion.convolution` bit-for-bit (`0` mismatched bits)
        /// across short, `S_TILE=61`-boundary, multi-batch, non-256-multiple `hidden`,
        /// carried/strided states, and signed-zero/edge values.
        @Test func combineAndConvolveIsBitExact() throws {
            let kernel = 4
            for (b, l, c, topK) in [
                (1, 1, 64, 2),
                (1, 2, 128, 8),
                (1, 3, 64, 4),
                (1, 17, 320, 8),
                (1, 61, 256, 8),
                (1, 62, 128, 8),
                (2, 65, 320, 8),
                (1, 131, 256, 8),
            ] {
                let rows = b * l
                let pairs = rows * topK
                let seed = UInt64(b * 10000 + l * 100 + c)
                var projected = (MLXRandom.normal([pairs, c], key: MLXRandom.key(seed)) * 0.7)
                    .asType(.bfloat16)
                // Exercise signed zeros and extreme magnitudes.
                projected[0] = (-MLXArray.zeros([c], dtype: .float32)).asType(.bfloat16)
                if pairs > 1 { projected[pairs - 1] = projected[pairs - 1] * 25 }
                let (indices, weights) = Self.routing(
                    tokens: rows, experts: 16, topK: topK, seed: seed + 1)
                let flatIndices = indices.reshaped(pairs).asType(.uint32)
                let flatWeights = weights.reshaped(pairs).asType(.float32)

                let convModule = try Inkling2StageFusionTests.module(
                    channels: c, dtype: .bfloat16, seed: seed + 2)
                let taps = convModule.weight.reshaped(c, kernel).asType(.float32)

                for outType in [DType.bfloat16, .float32] {
                    for strided in [false, true] {
                        let residualBase =
                            strided
                            ? Inkling2StageFusionTests.values(
                                b, l, c, dtype: .float32, layout: 1, sigma: 1.5, seed: seed + 3)
                            : (MLXRandom.normal([b, l, c], key: MLXRandom.key(seed + 3)) * 1.5)
                                .asType(.float32)
                        let prevBase: MLXArray? =
                            strided
                            ? Inkling2StageFusionTests.values(
                                b, kernel - 1, c, dtype: .bfloat16, layout: 2, sigma: 0.9,
                                seed: seed + 4)
                            : (MLXRandom.normal([b, kernel - 1, c], key: MLXRandom.key(seed + 4))
                                * 0.9).asType(.bfloat16)
                        let prev = prevBase ?? MLXArray.zeros([b, kernel - 1, c], dtype: .bfloat16)
                        eval(projected, flatIndices, flatWeights, taps, residualBase, prev)

                        // Unfused reference: `combineKernel` -> `Inkling2StageFusion.convolution`.
                        let combineLaunch = Inkling2MoEPrefill.launches.launch(
                            Inkling2MoEPrefill.Key(
                                kind: 3, format: 0, n: c, k: 0, experts: 0, topK: topK, rows: rows,
                                tile: Inkling2MoEPrefill.Tile())
                        ) {
                            Inkling2MoEPrefill.combineKernel.prepare(
                                template: [("T", DType.bfloat16), ("N", c), ("TOPK", topK)],
                                grid: ((c / 4 + 63) / 64 * 64, rows, 1),
                                threadGroup: (64, 1, 1),
                                outputShapes: [[rows, c]], outputDTypes: [.bfloat16])
                        }
                        let combined = combineLaunch([projected, flatIndices, flatWeights])[0]
                            .reshaped(b, l, c)
                        let refState = Inkling2ProjectionFusionTests.ConvState()
                        refState.states[kernel - 1] = nil
                        refState.states[Inkling2ConvKind.postMLP.rawValue] = prevBase
                        let fusedStage = Inkling2StageFusion.$override.withValue(true) {
                            Inkling2StageFusion.convolution(
                                convModule, combined, tail: .residual(residualBase, outType),
                                slot: 0, kind: .postMLP, state: refState)
                        }!

                        let (gotOut, gotNext) = Inkling2MoEPrefill.combineAndConvolve(
                            projected: projected, flatIndices: flatIndices, weights: flatWeights,
                            previous: prev, taps: taps, residual: residualBase,
                            batch: b, length: l, hidden: c, topK: topK, kernel: kernel,
                            inputType: .bfloat16, outputType: outType)
                        eval(fusedStage.output, fusedStage.next, gotOut, gotNext)

                        #expect(
                            Inkling2ProjectionFusionTests.bitsEqual(gotOut, fusedStage.output),
                            "output mismatch b=\(b) l=\(l) c=\(c) topK=\(topK) outType=\(outType) strided=\(strided)"
                        )
                        #expect(
                            Inkling2ProjectionFusionTests.bitsEqual(gotNext, fusedStage.next),
                            "next mismatch b=\(b) l=\(l) c=\(c) topK=\(topK) outType=\(outType) strided=\(strided)"
                        )
                    }
                }
            }
        }

        /// Full `Inkling2Model` prefill (`fusedCombineConvOverride` on vs off)
        /// matches bit-for-bit on logits and carried conv states across short,
        /// `S_TILE=61`-boundary, and chunked sequence lengths.
        @Test func decoderPrefillFusedCombineConvIsBitExact() throws {
            var base = Inkling2ModelTests.base
            var textCfg = base["text_config"] as! [String: Any]
            textCfg["hidden_size"] = 128
            textCfg["intermediate_size"] = 64
            textCfg["moe_intermediate_size"] = 64
            textCfg["n_routed_experts"] = 16
            textCfg["num_experts_per_tok"] = 8
            base["text_config"] = textCfg
            let config = try SyntheticModel.configuration(Inkling2Configuration.self, base)
            let model = Inkling2Model(config)
            SyntheticModel.randomize(model, seed: 42)
            model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map {
                        (
                            $0.0,
                            $0.1.dtype == .float32 && !Inkling2Checkpoint.keepsFP32($0.0)
                                ? $0.1.asType(.bfloat16) : $0.1
                        )
                    }))
            try model.prepare()
            eval(model)

            // Confirm the fused combine+conv kernel actually covers the layer call.
            let layer0 = model.model.layers[0]
            let probeX = MLXRandom.normal([1, 5, 128], key: MLXRandom.key(77)).asType(.bfloat16)
            let probeRes = MLXRandom.normal([1, 5, 128], key: MLXRandom.key(78)).asType(.float32)
            let probeState = Inkling2ModelTests.IncrementalState()
            probeState.begin(5)
            #expect(
                Inkling2RowExact.$active.withValue(false) {
                    Inkling2MoEPrefill.$override.withValue(true) {
                        Inkling2MoEPrefill.$sumTiledOverride.withValue(true) {
                            Inkling2MoEPrefill.$fusedCombineConvOverride.withValue(true) {
                                Inkling2MoEPrefill.sparseMoEAndPostConv(
                                    layer0.mlp, probeX, convolution: layer0.postMLPConvolution,
                                    residual: probeRes, outputType: .bfloat16, slot: 0,
                                    kind: .postMLP, state: probeState)
                            }
                        }
                    }
                } != nil)

            let tokens = Inkling2ModelTests.tokens(9, count: 67)
            for chunks in [[2, 17, 48], [65]] {
                let stateOn = Inkling2ModelTests.IncrementalState()
                let stateOff = Inkling2ModelTests.IncrementalState()
                var logitsOn: [MLXArray] = []
                var logitsOff: [MLXArray] = []
                for length in chunks {
                    let slice = tokens[0..., stateOn.offset ..< stateOn.offset + length]
                    stateOn.begin(length)
                    stateOff.begin(length)
                    logitsOn.append(
                        Inkling2RowExact.$active.withValue(false) {
                            Inkling2MoEPrefill.$override.withValue(true) {
                                Inkling2MoEPrefill.$sumTiledOverride.withValue(true) {
                                    Inkling2MoEPrefill.$fusedCombineConvOverride.withValue(true) {
                                        model.forward(slice, state: stateOn).logits
                                    }
                                }
                            }
                        })
                    logitsOff.append(
                        Inkling2RowExact.$active.withValue(false) {
                            Inkling2MoEPrefill.$override.withValue(true) {
                                Inkling2MoEPrefill.$fusedCombineConvOverride.withValue(false) {
                                    model.forward(slice, state: stateOff).logits
                                }
                            }
                        })
                    stateOn.end(length)
                    stateOff.end(length)
                }
                let outOn = concatenated(logitsOn, axis: 1)
                let outOff = concatenated(logitsOff, axis: 1)
                eval(outOn, outOff)
                #expect(
                    Inkling2ProjectionFusionTests.bitsEqual(outOn, outOff),
                    "prefill logits mismatch for chunks \(chunks)")
                #expect(stateOn.conv.count == stateOff.conv.count)
                for (slotKey, onArr) in stateOn.conv {
                    let offArr = stateOff.conv[slotKey]!
                    eval(onArr, offArr)
                    #expect(
                        Inkling2ProjectionFusionTests.bitsEqual(onArr, offArr),
                        "conv state mismatch at slotKey \(slotKey) chunks \(chunks)")
                }
            }
        }
        // MARK: Bench

        /// `INKLING2_MOE_BENCH=1`: ms per call at the real shapes, 2,048 tokens,
        /// kernels (total and sectioned) vs the sorted route. Routing from
        /// `INKLING2_MOE_ROUTER` (an oracle `router.safetensors`), else synthetic.
        @Test(.enabled(if: ProcessInfo.processInfo.environment["INKLING2_MOE_BENCH"] == "1"))
        func benchRealShapes() throws {
            let env = ProcessInfo.processInfo.environment
            let tokens = Int(env["INKLING2_MOE_TOKENS"] ?? "2048")!
            let (experts, hidden, intermediate, topK) = (128, 2304, 1152, 8)
            let router =
                env["INKLING2_MOE_ROUTER"].map {
                    try? loadArrays(url: URL(fileURLWithPath: $0))
                } ?? nil
            for (format, app) in [(Inkling2ExpertFormat.nvfp4, 10), (.mxfp8, 21)] {
                let gateUp = try Self.randomBank(
                    format, experts: experts, rows: 2 * intermediate, columns: hidden, seed: 41)
                let down = try Self.randomBank(
                    format, experts: experts, rows: hidden, columns: intermediate, seed: 42)
                var (indices, weights) = Self.routing(
                    tokens: tokens, experts: experts, topK: topK, seed: 9)
                if let r = router, let i = r["router_topk_indices"],
                    let w = r["router_topk_weights"]
                {
                    indices = i[app, 0 ..< tokens].asType(.uint32)
                    weights = w[app, 0 ..< tokens].asType(.float32)
                }
                let x = MLXRandom.normal([tokens, hidden], key: MLXRandom.key(5)).asType(.bfloat16)
                eval(indices, weights, x)
                func time(_ body: () -> MLXArray) -> Double {
                    for _ in 0 ..< 3 { eval(body()) }
                    let start = Date()
                    let n = 20
                    for _ in 0 ..< n { eval(body()) }
                    return Date().timeIntervalSince(start) / Double(n) * 1000
                }
                let kernel = time { Self.run(x, indices, weights, gateUp, down) }
                let route = time {
                    Self.sortedRoute(
                        x, indices: indices, weights: weights, gateUp: gateUp, down: down)
                }
                let clock = Clock()
                for _ in 0 ..< 3 { _ = Self.run(x, indices, weights, gateUp, down) }
                clock.reset()
                let hook: @Sendable (String, [MLXArray]) -> Void = { clock.mark($0, $1) }
                for _ in 0 ..< 10 {
                    clock.last = Date()
                    let y = Inkling2Diagnostics.$section.withValue(hook) {
                        Self.run(x, indices, weights, gateUp, down)
                    }
                    clock.mark("combine", [y])
                }
                let parts = clock.totals.mapValues { ($0 / 10 * 1000 * 1000).rounded() / 1000 }
                let flops = 2.0 * Double(tokens * topK) * Double(3 * hidden * intermediate)
                print(
                    "inkling2-moe-prefill bench \(format) tokens \(tokens) routing \(router == nil ? "synthetic" : "app \(app)"): kernels \(kernel) ms (\(flops / kernel / 1e9) TFLOPS), sorted route \(route) ms; sections \(parts)"
                )
            }
        }

        /// `INKLING2_MOE_BENCH=1`: A/B latency of fused `combineAndConvolve` vs
        /// unfused `combineKernel` + `Inkling2StageFusion.convolution` at real
        /// prefill shapes (`hidden = 2304`, `topK = 8`, `kernel = 4`), verifying
        /// bit-exactness on both output and next conv state.
        @Test(.enabled(if: ProcessInfo.processInfo.environment["INKLING2_MOE_BENCH"] == "1"))
        func benchCombineAndConvolve() throws {
            let (hidden, topK, kernel) = (2304, 8, 4)
            let convModule = try Inkling2StageFusionTests.module(
                channels: hidden, dtype: .bfloat16, seed: 101)
            let taps = convModule.weight.reshaped(hidden, kernel).asType(.float32)
            eval(taps)

            for l in [64, 512, 2048] {
                let rows = l
                let pairs = rows * topK
                let projected =
                    (MLXRandom.normal(
                        [pairs, hidden], key: MLXRandom.key(UInt64(200 + l))) * 0.7).asType(
                        .bfloat16)
                let (indices, weights) = Self.routing(
                    tokens: rows, experts: 128, topK: topK, seed: UInt64(300 + l))
                let flatIndices = indices.reshaped(pairs).asType(.uint32)
                let flatWeights = weights.reshaped(pairs).asType(.float32)
                let residual =
                    (MLXRandom.normal(
                        [1, l, hidden], key: MLXRandom.key(UInt64(400 + l))) * 1.5).asType(.float32)
                let prev =
                    (MLXRandom.normal(
                        [1, kernel - 1, hidden], key: MLXRandom.key(UInt64(500 + l))) * 0.9).asType(
                        .bfloat16)
                eval(projected, flatIndices, flatWeights, residual, prev)

                let combineLaunch = Inkling2MoEPrefill.launches.launch(
                    Inkling2MoEPrefill.Key(
                        kind: 3, format: 0, n: hidden, k: 0, experts: 0, topK: topK, rows: rows,
                        tile: Inkling2MoEPrefill.Tile())
                ) {
                    Inkling2MoEPrefill.combineKernel.prepare(
                        template: [("T", DType.bfloat16), ("N", hidden), ("TOPK", topK)],
                        grid: ((hidden / 4 + 63) / 64 * 64, rows, 1),
                        threadGroup: (64, 1, 1),
                        outputShapes: [[rows, hidden]], outputDTypes: [.bfloat16])
                }

                func runFused() -> [MLXArray] {
                    let r = Inkling2MoEPrefill.combineAndConvolve(
                        projected: projected, flatIndices: flatIndices, weights: flatWeights,
                        previous: prev, taps: taps, residual: residual,
                        batch: 1, length: l, hidden: hidden, topK: topK, kernel: kernel,
                        inputType: .bfloat16, outputType: .bfloat16)
                    return [r.output, r.next]
                }

                func runUnfused() -> [MLXArray] {
                    let combined = combineLaunch([projected, flatIndices, flatWeights])[0]
                        .reshaped(1, l, hidden)
                    let refState = Inkling2ProjectionFusionTests.ConvState()
                    refState.states[kernel - 1] = nil
                    refState.states[Inkling2ConvKind.postMLP.rawValue] = prev
                    let stage = Inkling2StageFusion.$override.withValue(true) {
                        Inkling2StageFusion.convolution(
                            convModule, combined, tail: .residual(residual, .bfloat16),
                            slot: 0, kind: .postMLP, state: refState)!
                    }
                    return [stage.output, stage.next]
                }

                let fusedCheck = runFused()
                let unfusedCheck = runUnfused()
                eval(fusedCheck[0], fusedCheck[1], unfusedCheck[0], unfusedCheck[1])
                #expect(Inkling2ProjectionFusionTests.bitsEqual(fusedCheck[0], unfusedCheck[0]))
                #expect(Inkling2ProjectionFusionTests.bitsEqual(fusedCheck[1], unfusedCheck[1]))

                func measure(_ body: () -> [MLXArray]) -> Double {
                    for _ in 0 ..< 5 { eval(body()) }
                    let start = Date()
                    let n = 30
                    for _ in 0 ..< n { eval(body()) }
                    return Date().timeIntervalSince(start) / Double(n) * 1000
                }

                let fusedMs = measure(runFused)
                let unfusedMs = measure(runUnfused)
                let speedup = unfusedMs / fusedMs
                let savedMs = unfusedMs - fusedMs
                if l == 64 {
                    func measure48(_ body: () -> [MLXArray]) -> Double {
                        for _ in 0 ..< 2 {
                            var outs: [MLXArray] = []
                            for _ in 0 ..< 48 { outs.append(contentsOf: body()) }
                            eval(outs)
                        }
                        let start = Date()
                        let n = 15
                        for _ in 0 ..< n {
                            var outs: [MLXArray] = []
                            for _ in 0 ..< 48 { outs.append(contentsOf: body()) }
                            eval(outs)
                        }
                        return Date().timeIntervalSince(start) / Double(n) * 1000
                    }
                    let fused48 = measure48(runFused)
                    let unfused48 = measure48(runUnfused)
                    print(
                        String(
                            format:
                                "INKLING2_BENCH combineAndConvolve l=%d fused_ms=%.3f unfused_ms=%.3f speedup=%.2fx saved_ms=%.3f fused_48x_ms=%.3f unfused_48x_ms=%.3f bits_equal=true",
                            l, fusedMs, unfusedMs, speedup, savedMs, fused48, unfused48))
                } else {
                    print(
                        String(
                            format:
                                "INKLING2_BENCH combineAndConvolve l=%d fused_ms=%.3f unfused_ms=%.3f speedup=%.2fx saved_ms=%.3f bits_equal=true",
                            l, fusedMs, unfusedMs, speedup, savedMs))
                }
            }
        }

        final class Clock: @unchecked Sendable {
            var last = Date()
            var totals: [String: Double] = [:]
            func reset() { totals = [:] }
            func mark(_ name: String, _ arrays: [MLXArray]) {
                eval(arrays)
                let t = Date()
                totals[name, default: 0] += t.timeIntervalSince(last)
                last = t
            }
        }

        /// Tiled `combineAndConvolve` S-tiles (`DARKBLOOM_INKLING2_SUM_TILED`,
        /// `DARKBLOOM_INKLING2_SUM_STILE`) and prefill MoE CTA swizzle
        /// (`DARKBLOOM_INKLING2_MOE_PREFILL_SWZ`) preserve exact output bits.
        @Test func sumTiledAndSwizzleAreBitExact() throws {
            // 1. Verify `sumTiledSTileOverride` across valid S-tile sizes matches unfused bits.
            let (b, l, c, topK, kernel) = (1, 130, 128, 8, 4)
            let rows = b * l
            let pairs = rows * topK
            let convModule = try Inkling2StageFusionTests.module(
                channels: c, dtype: .bfloat16, seed: 301)
            let taps = convModule.weight.reshaped(c, kernel).asType(.float32)
            let projected =
                (MLXRandom.normal([pairs, c], key: MLXRandom.key(302)) * 0.6).asType(.bfloat16)
            let (indices, weights) = Self.routing(tokens: rows, experts: 16, topK: topK, seed: 303)
            let flatIndices = indices.reshaped(pairs).asType(.uint32)
            let flatWeights = weights.reshaped(pairs).asType(.float32)
            let residual = MLXRandom.normal([b, l, c], key: MLXRandom.key(304))
            let prev = MLXRandom.normal([b, kernel - 1, c], key: MLXRandom.key(305)).asType(
                .bfloat16)
            eval(taps, projected, flatIndices, flatWeights, residual, prev)

            var sTileOuts: [(MLXArray, MLXArray)] = []
            for sTile in [13, 29, 45, 53, 61] {
                let res = Inkling2MoEPrefill.$sumTiledOverride.withValue(true) {
                    Inkling2MoEPrefill.$sumTiledSTileOverride.withValue(sTile) {
                        Inkling2MoEPrefill.combineAndConvolve(
                            projected: projected, flatIndices: flatIndices, weights: flatWeights,
                            previous: prev, taps: taps, residual: residual, batch: b, length: l,
                            hidden: c, topK: topK, kernel: kernel, inputType: .bfloat16,
                            outputType: .bfloat16)
                    }
                }
                eval(res.output, res.next)
                sTileOuts.append(res)
            }
            for i in 1 ..< sTileOuts.count {
                #expect(
                    Inkling2ProjectionFusionTests.bitsEqual(sTileOuts[i].0, sTileOuts[0].0),
                    "sTile output mismatch at index \(i)")
                #expect(
                    Inkling2ProjectionFusionTests.bitsEqual(sTileOuts[i].1, sTileOuts[0].1),
                    "sTile next mismatch at index \(i)")
            }

            // 2. Verify MoE prefill CTA swizzle matches `swz = 0` bit-for-bit across all formats.
            let (experts, hidden, intermediate, tokens) = (16, 256, 128, 72)
            let x = MLXRandom.normal([tokens, hidden], key: MLXRandom.key(310)).asType(.bfloat16)
            let (idxSwz, wtSwz) = Self.routing(
                tokens: tokens, experts: experts, topK: topK, seed: 311)
            for format in [Inkling2ExpertFormat.nvfp4, .mxfp8, .dense] {
                let (gateUp, _) = try Self.bank(
                    format, experts: experts, rows: 2 * intermediate, columns: hidden, seed: 320)
                let (down, _) = try Self.bank(
                    format, experts: experts, rows: hidden, columns: intermediate, seed: 321)
                let ref = Inkling2MoEPrefill.$swizzleOverride.withValue(0) {
                    Self.run(x, idxSwz, wtSwz, gateUp, down)
                }
                for swz in [3, 4] {
                    let got = Inkling2MoEPrefill.$swizzleOverride.withValue(swz) {
                        Self.run(x, idxSwz, wtSwz, gateUp, down)
                    }
                    #expect(
                        Inkling2ProjectionFusionTests.bitsEqual(got, ref),
                        "moe prefill swz=\(swz) format=\(format)")
                }
            }
        }
    }
}
