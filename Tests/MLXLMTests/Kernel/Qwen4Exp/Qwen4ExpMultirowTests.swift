import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// Exact multirow decode (`Qwen4ExpMultirow`): every row of a `[B, 1, ...]`
    /// call keeps the bits of its own `[1, 1, ...]` call.
    @Suite(.serialized)
    struct Qwen4ExpMultirowTests {
        typealias Support = Qwen4ExpKernelSupport

        /// An A3B-geometry mixer (`Qwen4ExpHCFusedTests` banks, 4/5/4 bits)
        /// of the given model type.
        static func a3bMixer(
            seed: UInt64, modelType: String = "qwen4_moe_text", useCombine: Bool = true
        ) -> Qwen4ExpGatedResidual {
            var config = Qwen4ExpTextConfiguration()
            config.modelType = modelType
            config.hiddenSize = 2048
            config.hcCount = 4
            config.hcLowrank = 256
            let mixer = Qwen4ExpGatedResidual(config, useCombine: useCombine)
            let width = 4 * 2048
            func bank(_ rows: Int, _ inputs: Int, _ bits: Int, _ seed: UInt64) -> QuantizedLinear {
                let packed = Support.packed([rows, inputs], bits: bits, groupSize: 64, seed: seed)
                return QuantizedLinear(
                    weight: packed.weight, scales: packed.scales, biases: packed.biases,
                    groupSize: 64, bits: bits)
            }
            var modules: [(String, Module)] = [
                ("input_mix_weight_down", bank(256, width, 4, seed)),
                ("input_mix_weight_up", bank(width, 256, 4, seed + 1)),
            ]
            if useCombine { modules.append(("block_inject_weight", bank(4, width, 5, seed + 2))) }
            mixer.update(modules: ModuleChildren.unflattened(modules))
            let norm = (MLXRandom.normal([width], key: MLXRandom.key(seed + 3)) * 0.1)
                .asType(.bfloat16)
            mixer.update(parameters: ModuleParameters.unflattened([("hc_norm.weight", norm)]))
            eval(mixer)
            return mixer
        }

        @Test func policyIsDefaultOnForA3BOnly() {
            Support.withEnvironment([Qwen4ExpMultirow.environmentKey: nil]) {
                #expect(Qwen4ExpMultirow.isEnabled(modelType: "qwen4_moe"))
                #expect(Qwen4ExpMultirow.isEnabled(modelType: "qwen4_moe_text"))
                #expect(!Qwen4ExpMultirow.isEnabled(modelType: "qwen4_exp"))
                #expect(!Qwen4ExpMultirow.isEnabled(modelType: "qwen4_exp_text"))
                #expect(!Qwen4ExpMultirow.isEnabled(modelType: nil))
            }
            for off in ["0", "false", "off", "no"] {
                Support.withEnvironment([Qwen4ExpMultirow.environmentKey: off]) {
                    #expect(!Qwen4ExpMultirow.isEnabled(modelType: "qwen4_moe"))
                }
            }
            #expect(Qwen4ExpMultirow.maximumRows == 8)
        }

        /// Decoder mixers fold the rows into the fused mixer's per-token
        /// window; each row equals its one-row call, plain and injected.
        @Test func decoderMixerRowsKeepTheirOneRowBits() throws {
            let mixer = Self.a3bMixer(seed: 9700)
            let width = 4 * 2048
            for rows in 2 ... Qwen4ExpMultirow.maximumRows {
                let seed = UInt64(9710 + rows)
                let hyper = Support.input([rows, 1, width], seed: seed)
                let branch = Support.input([rows, 1, 2048], seed: seed + 1)
                let injection = (sigmoid(Support.input([rows, 1, 4], seed: seed + 2)) * 2)
                    .asType(.bfloat16)
                eval(injection)
                #expect(mixer.foldsRows(hyper))
                #expect(
                    mixer.canInjectThenProject(branch: branch, hyper: hyper, injection: injection))
                let before = Qwen4ExpHCFusedInvocation.snapshot()
                let plain = mixer(hyper)
                let injected = mixer.injectThenProject(
                    branch: branch, hyper: hyper, injection: injection)
                eval(plain.0, plain.2, injected.0, injected.1, injected.2)
                #expect(Qwen4ExpHCFusedInvocation.snapshot() == before + 2, "B=\(rows) fused")
                let bits = Support.bitPatterns
                for row in 0 ..< rows {
                    let r = row ..< row + 1
                    let one = mixer(hyper[r])
                    let oneInjected = mixer.injectThenProject(
                        branch: branch[r], hyper: hyper[r], injection: injection[r])
                    eval(one.0, one.2, oneInjected.0, oneInjected.1, oneInjected.2)
                    let label = "B=\(rows) row=\(row)"
                    #expect(bits(plain.0[r]) == bits(one.0), "\(label) mixed")
                    #expect(bits(plain.2[r]) == bits(one.2), "\(label) injection")
                    #expect(bits(injected.0[r]) == bits(oneInjected.0), "\(label) hidden")
                    #expect(bits(injected.1[r]) == bits(oneInjected.1), "\(label) injected mixed")
                    #expect(bits(injected.2[r]) == bits(oneInjected.2), "\(label) injected inject")
                }
            }
            Memory.clearCache()
        }

        /// With the fused mixer off every row runs its own compiled call.
        @Test func killSwitchedFusedMixerRunsRowByRow() throws {
            let mixer = Self.a3bMixer(seed: 9720)
            let rows = 8
            let hyper = Support.input([rows, 1, 4 * 2048], seed: 9721)
            let branch = Support.input([rows, 1, 2048], seed: 9722)
            let injection = (sigmoid(Support.input([rows, 1, 4], seed: 9723)) * 2)
                .asType(.bfloat16)
            eval(injection)
            Support.withEnvironment([Qwen4ExpHCFused.envFlag: "0"]) {
                #expect(
                    !mixer.canInjectThenProject(branch: branch, hyper: hyper, injection: injection))
                let plain = mixer(hyper)
                eval(plain.0, plain.2)
                for row in 0 ..< rows {
                    let one = mixer(hyper[row ..< row + 1])
                    eval(one.0, one.2)
                    #expect(
                        Support.bitPatterns(plain.0[row ..< row + 1]) == Support.bitPatterns(one.0))
                    #expect(
                        Support.bitPatterns(plain.2[row ..< row + 1]) == Support.bitPatterns(one.2))
                }
            }
            Memory.clearCache()
        }

        /// The final mixer has no fused plan: rows run their compiled call.
        @Test func finalMixerRowsKeepTheirOneRowBits() {
            let final = Self.a3bMixer(seed: 9730, useCombine: false)
            let rows = 5
            let hyper = Support.input([rows, 1, 4 * 2048], seed: 9731)
            let mixed = final.mix(hyper)
            eval(mixed)
            for row in 0 ..< rows {
                let one = final.mix(hyper[row ..< row + 1])
                eval(one)
                #expect(Support.bitPatterns(mixed[row ..< row + 1]) == Support.bitPatterns(one))
            }
            Memory.clearCache()
        }

        /// Flash-Next mixers never fold: the B1 contract is unchanged.
        @Test func flashNextMixersDoNotFold() {
            let mixer = Self.a3bMixer(seed: 9740, modelType: "qwen4_exp_text")
            #expect(!mixer.foldsRows(Support.input([2, 1, 4 * 2048], seed: 9741)))
        }

        /// MTP cohort verify windows `[B, T, W]` fold into `[1, B·T, W]`:
        /// each row equals its own one-request window (the fused mixer at
        /// T ≤ 7), plain and injected.
        @Test func cohortVerifyWindowsKeepTheirOneRequestBits() throws {
            let mixer = Self.a3bMixer(seed: 9770)
            for (rows, columns) in [(2, 2), (3, 5), (8, 5), (8, 6)] {
                let seed = UInt64(9780 + rows * 10 + columns)
                let hyper = Support.input([rows, columns, 4 * 2048], seed: seed)
                let branch = Support.input([rows, columns, 2048], seed: seed + 1)
                let injection = (sigmoid(Support.input([rows, columns, 4], seed: seed + 2)) * 2)
                    .asType(.bfloat16)
                eval(injection)
                #expect(
                    mixer.canInjectThenProject(branch: branch, hyper: hyper, injection: injection))
                let plain = mixer(hyper)
                let injected = mixer.injectThenProject(
                    branch: branch, hyper: hyper, injection: injection)
                eval(plain.0, plain.2, injected.0, injected.1, injected.2)
                let bits = Support.bitPatterns
                for row in 0 ..< rows {
                    let r = row ..< row + 1
                    let one = mixer(hyper[r])
                    let oneInjected = mixer.injectThenProject(
                        branch: branch[r], hyper: hyper[r], injection: injection[r])
                    eval(one.0, one.2, oneInjected.0, oneInjected.1, oneInjected.2)
                    let label = "B=\(rows) T=\(columns) row=\(row)"
                    #expect(bits(plain.0[r]) == bits(one.0), "\(label) mixed")
                    #expect(bits(plain.2[r]) == bits(one.2), "\(label) injection")
                    #expect(bits(injected.0[r]) == bits(oneInjected.0), "\(label) hidden")
                    #expect(bits(injected.1[r]) == bits(oneInjected.1), "\(label) injected mixed")
                    #expect(bits(injected.2[r]) == bits(oneInjected.2), "\(label) injected inject")
                }
            }
            Memory.clearCache()
        }

        /// Affine projections of several rows' short windows keep each
        /// vector on the per-vector QMV past the one-request limit, on the
        /// row-interleaved grid, at the A3B projection geometries (attention,
        /// GDN, shared expert, hyper-connection, indexer, head) and bit widths.
        @Test func multirowProjectionVectorsKeepTheirOneRequestBits() throws {
            for (outputs, inputs, bits, group) in [
                (8192, 2048, 8, 64), (512, 2048, 8, 64), (2048, 4096, 8, 64),
                (12288, 2048, 8, 64), (512, 2048, 8, 128), (2048, 512, 8, 128),
                (256, 8192, 8, 64), (8192, 256, 4, 64), (4, 8192, 5, 64), (640, 2048, 8, 64),
                (4096, 2048, 6, 64), (248, 2048, 6, 64), (1000, 2048, 4, 64),
            ] {
                let packed = Support.packed(
                    [outputs, inputs], bits: bits, groupSize: group,
                    seed: UInt64(9800 + bits + outputs))
                let linear = QuantizedLinear(
                    weight: packed.weight, scales: packed.scales, biases: packed.biases,
                    groupSize: group, bits: bits)
                for (rows, columns) in [(2, 1), (8, 1), (8, 5), (6, 6)] {
                    let x = Support.input(
                        [rows, columns, inputs], seed: UInt64(9810 + rows + columns))
                    let before = Qwen4ExpAffineQMVInvocation.snapshot().native
                    let y = Qwen4ExpAffineQMM.apply(linear, x)
                    eval(y)
                    #expect(Qwen4ExpAffineQMVInvocation.snapshot().native == before + 1)
                    for row in 0 ..< rows {
                        let one = Qwen4ExpAffineQMM.apply(linear, x[row ..< row + 1])
                        eval(one)
                        #expect(
                            Support.bitPatterns(y[row ..< row + 1]) == Support.bitPatterns(one),
                            "N=\(outputs) K=\(inputs) bits=\(bits) g=\(group) B=\(rows) T=\(columns) row=\(row)"
                        )
                    }
                }
            }
            Memory.clearCache()
        }

        /// A cohort verify of eight five-token A3B windows (320 unsorted
        /// assignments) keeps every row's one-window bits.
        @Test func cohortVerifyExpertsWithoutSortingKeepTheirOneWindowBits() throws {
            typealias Parity = Qwen4ExpExpertParityTests
            let g = Qwen4ExpExpertGeometry.a3b
            let glu = try Parity.experts(g, seed: 9820)
            let (rows, columns) = (8, 5)
            let routed = Parity.route(g, width: rows * columns, seed: 9830)
            SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) {
                let window = Parity.reduce(glu, routed.x, routed.indices, routed.weights)
                eval(window)
                for row in 0 ..< rows {
                    let r = (row * columns) ..< ((row + 1) * columns)
                    let one = Parity.reduce(
                        glu, routed.x[r], routed.indices[r], routed.weights[r])
                    eval(one)
                    #expect(
                        Support.bitPatterns(window[r]) == Support.bitPatterns(one), "row=\(row)")
                }
            }
            Memory.clearCache()
        }

        /// Router rows as one gathered GEMV keep each vector's M = 1
        /// GEMV bits, at A3B and Flash-Next geometry, for decode rows,
        /// one-request verify windows and cohort verify windows.
        @Test func routerRowsAsOneGatheredGEMVKeepTheirOneVectorBits() throws {
            for (hidden, experts) in [(2048, 256), (2560, 512)] {
                let gate = Linear(hidden, experts, bias: false)
                let w =
                    (MLXRandom.normal(
                        [experts, hidden], key: MLXRandom.key(UInt64(9850 + experts)))
                    * 0.02).asType(.bfloat16)
                gate.update(parameters: ModuleParameters.unflattened([("weight", w)]))
                eval(gate)
                for (rows, columns) in [
                    (1, 2), (1, 6), (2, 1), (5, 1), (8, 1), (2, 6), (3, 5), (8, 5), (8, 6),
                ] {
                    let x = Support.input(
                        [rows, columns, hidden], seed: UInt64(9860 + rows * 10 + columns))
                    let projected = try #require(qwen4RowExactRouterProjection(gate, x))
                    eval(projected)
                    #expect(projected.shape == [rows, columns, experts])
                    for row in 0 ..< rows {
                        for column in 0 ..< columns {
                            let one = gate(x[row ..< row + 1, column ..< column + 1])
                            eval(one)
                            #expect(
                                Support.bitPatterns(
                                    projected[row ..< row + 1, column ..< column + 1])
                                    == Support.bitPatterns(one),
                                "H=\(hidden) B=\(rows) T=\(columns) row=\(row) col=\(column)")
                        }
                    }
                }
                Support.withEnvironment([Qwen4ExpRouterWide.flag: "0"]) {
                    #expect(
                        qwen4RowExactRouterProjection(
                            gate, Support.input([2, 1, hidden], seed: 9870)) == nil)
                }
            }
            Memory.clearCache()
        }

        /// Dense multirow attention shares the rotary embeddings (per-row
        /// offsets) and the index-query math across rows: each row equals its
        /// one-request call, for decode rows and verify windows.
        @Test func denseRowsShareRotaryAndIndexMathWithOneRequestBits() throws {
            var config = Qwen4ExpTextConfiguration()
            config.modelType = "qwen4_moe_text"
            config.hiddenSize = 2048
            config.attentionHeads = 16
            config.kvHeads = 2
            config.headDim = 256
            let attention = Qwen4ExpAttention(config)
            let normWeight = (MLXRandom.normal([128], key: MLXRandom.key(9890)) * 0.1)
                .asType(.bfloat16)
            attention.update(
                parameters: ModuleParameters.unflattened([
                    ("indexer.q_layernorm.weight", normWeight)
                ]))
            eval(attention)
            let bits = Support.bitPatterns
            for (offsets, columns) in [
                ([59, 60, 1023, 7, 2040, 300, 1, 1500], 1), ([59, 600, 31], 5), ([2, 1000], 6),
            ] {
                let rows = offsets.count
                let label = "B=\(rows) T=\(columns)"
                let queries = Support.input([rows, 16, columns, 256], seed: UInt64(9891 + rows))
                let keys = Support.input([rows, 2, columns, 256], seed: UInt64(9892 + rows))
                let offsetArray = MLXArray(offsets.map { Int32($0) })
                let q = attention.rope(queries, offset: offsetArray)
                let k = attention.rope(keys, offset: offsetArray)
                let projected = Support.input([rows, columns, 5, 128], seed: UInt64(9893 + rows))
                var ramps: [Int32] = []
                for offset in offsets {
                    for position in offset ..< offset + columns { ramps.append(Int32(position)) }
                }
                let window = attention.indexerWindow(
                    projected: projected, positions: MLXArray(ramps, [rows, columns]))
                let windowQueries = try #require(window.queries)
                eval(q, k, windowQueries, window.rawKeys, window.positions)
                for row in 0 ..< rows {
                    let r = row ..< row + 1
                    let one = MLXArray([Int32(offsets[row])])
                    let oneQ = attention.rope(queries[r], offset: one + 0)
                    let oneK = attention.rope(keys[r], offset: one + 0)
                    let oneWindow = attention.indexerWindow(
                        projected: projected[r],
                        positions: Qwen4ExpTextPositions.synthesized(
                            offset: offsets[row], length: columns))
                    let oneQueries = try #require(oneWindow.queries)
                    eval(oneQ, oneK, oneQueries, oneWindow.rawKeys, oneWindow.positions)
                    #expect(bits(q[r]) == bits(oneQ), "\(label) row=\(row) q rope")
                    #expect(bits(k[r]) == bits(oneK), "\(label) row=\(row) k rope")
                    #expect(
                        bits(windowQueries[r]) == bits(oneQueries),
                        "\(label) row=\(row) index queries")
                    #expect(
                        bits(window.rawKeys[r]) == bits(oneWindow.rawKeys),
                        "\(label) row=\(row) raw index keys")
                    #expect(
                        window.positions[r].asArray(Int32.self)
                            == oneWindow.positions.asArray(Int32.self),
                        "\(label) row=\(row) positions")
                }
            }
            Memory.clearCache()
        }

        /// Eight A3B decode rows (64 assignments) inside the multirow sort
        /// scope stay unsorted: each row keeps its one-row bits.
        @Test func eightA3BRowsWithoutSortingKeepTheirOneRowBits() throws {
            typealias Parity = Qwen4ExpExpertParityTests
            let g = Qwen4ExpExpertGeometry.a3b
            let glu = try Parity.experts(g, seed: 9750)
            for width in [8] {
                #expect(width * g.topK >= switchSortMinimumAssignments)
                SwitchGLUSortScope.$minimumAssignments.withValue(Int.max) {
                    resetWeightedExpertUnsortStats()
                    let result = Parity.mismatchedRows(glu, g, width: width, seed: 9760)
                    #expect(weightedExpertUnsortStats().effectiveCalls == 0)
                    #expect(
                        result.rows.isEmpty,
                        "S=\(width): rows \(result.rows) differ by up to \(result.maxDifference)")
                }
            }
            Memory.clearCache()
        }
    }
}
