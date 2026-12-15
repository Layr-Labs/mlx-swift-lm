// Copyright 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

extension KernelTests {
    /// The GLM-5.3 kernels clear their threadgroup scratch before they return.
    /// Every source variant passes the structural check, and each kernel that
    /// production runs gives the same output bits as its body without the clears.
    @Suite("GLM-5.3 kernels clear threadgroup scratch", .serialized)
    struct ThreadgroupScratchGLM5NextTests {
        typealias HC = GLM5NextHyperConnectionKernel
        typealias KDA = GLM5NextLinearDecodeKernel
        typealias Sparse = GLM5NextSparseDecodeKernel

        static let sources: [(String, String)] = [
            ("glm5_next_index_layer_norm", GLM5NextIndexNormKernel.source),
            ("glm5_next_dense_selection_softmax", GLM5NextDenseSelectionKernel.source),
            ("glm5_next_hc_inverse_rms", GLM5NextHyperConnectionKernel.inverseRMSSource),
            ("glm5_next_hc_projection_partials", GLM5NextHyperConnectionKernel.projectionSource),
            ("glm5_next_hc4_collapse", GLM5NextHyperConnectionKernel.collapseSource),
            (
                "glm5_next_hc4_pre_collapse_norm",
                GLM5NextHyperConnectionKernel.preCollapseSource(
                    load: GLM5NextHyperConnectionKernel.streamLoad)
            ),
            (
                "glm5_next_hc4_expand_pre_collapse_norm",
                GLM5NextHyperConnectionKernel.preCollapseSource(
                    load: GLM5NextHyperConnectionKernel.expandLoad)
            ),
            ("glm5_next_hc4_post_comb", GLM5NextHyperConnectionKernel.postCombSource),
            (
                "glm5_next_hc4_site_collapse_norm",
                "#define GLM5_HC_SITE_EXPAND 0\n" + GLM5NextHyperConnectionKernel.oneLaunchSource
            ),
            (
                "glm5_next_hc4_site_expand_collapse_norm",
                "#define GLM5_HC_SITE_EXPAND 1\n" + GLM5NextHyperConnectionKernel.oneLaunchSource
            ),
            (
                "glm5_next_hc4_prefill_collapse_norm",
                GLM5NextHyperConnectionKernel.prefillSource(stage: "")
            ),
            (
                "glm5_next_hc4_expand_prefill_collapse_norm",
                GLM5NextHyperConnectionKernel.prefillSource(
                    stage: GLM5NextHyperConnectionKernel.expandStage)
            ),
            (
                "glm5_next_hc4_fused_expand_prefill_collapse_norm",
                GLM5NextHyperConnectionKernel.fusedExpandPrefillSource()
            ),
            ("glm5_next_kda_long_recurrence", GLM5NextLinearDecodeKernel.longRecurrenceSource),
            (
                "glm5_next_kda_step",
                GLM5NextLinearDecodeKernel.stepSource(lowRank: false, capture: false)
            ),
            (
                "glm5_next_kda_step_capture",
                GLM5NextLinearDecodeKernel.stepSource(lowRank: false, capture: true)
            ),
            (
                "glm5_next_kda_step_low_rank",
                GLM5NextLinearDecodeKernel.stepSource(lowRank: true, capture: false)
            ),
            (
                "glm5_next_kda_step_low_rank_capture",
                GLM5NextLinearDecodeKernel.stepSource(lowRank: true, capture: true)
            ),
            ("glm5_next_moe_decode_router_split", GLM5NextMoEDecodeKernel.splitRouterSource),
            ("glm5_next_sparse_decode_pool_scores", GLM5NextSparseDecodeKernel.scoreSource),
            ("glm5_next_sparse_decode_expand", GLM5NextSparseDecodeKernel.expandSource),
            ("glm5_next_sparse_decode_attention_blocks", GLM5NextSparseDecodeKernel.blockSource),
            (
                "glm5_next_sparse_decode_attention_blocks_paired",
                GLM5NextSparseDecodeKernel.pairedBlockSource
            ),
            ("glm5_next_parallel_sparse_selection", GLM5NextSparseSelection.parallelSource),
        ]

        @Test(arguments: sources)
        func kernelsClearTheirScratchAfterItsLastUse(kernel: String, body: String) throws {
            try ThreadgroupScratchSourceCheck.expectClearsEveryArray(body, kernel: kernel)
        }

        // MARK: - Bit identity with the bodies before the clears

        /// The kernel with `source` minus its clears, under a test-only name.
        private static func uncleared(
            _ name: String, inputs: [String], outputs: [String], source: String,
            header: String = "", rowContiguous: Bool = true, mutableInputs: [String] = [],
            fencedInputs: [String] = []
        ) -> MLXFast.MLXFastKernel {
            MLXFast.metalKernel(
                name: name + "_uncleared", inputNames: inputs, outputNames: outputs,
                source: ThreadgroupScratchSourceCheck.uncleared(source), header: header,
                ensureRowContiguous: rowContiguous, mutableInputs: mutableInputs,
                fencedInputs: fencedInputs)
        }

        private static func evaluate(_ arrays: [MLXArray]) throws {
            try withError { error in
                eval(arrays)
                try error.check()
            }
        }

        private static func expectSameBits(
            _ actual: [MLXArray], _ expected: [MLXArray], _ label: String
        ) throws {
            try evaluate(actual + expected)
            #expect(actual.count == expected.count, "\(label) outputs")
            for (index, (a, e)) in zip(actual, expected).enumerated() {
                #expect(a.shape == e.shape && a.dtype == e.dtype, "\(label) output \(index) layout")
                #expect(
                    a.asData(access: .copy).data == e.asData(access: .copy).data,
                    "\(label) output \(index) bits")
            }
        }

        private static func keys(_ seed: UInt64, _ count: Int) -> [MLXArray] {
            MLXRandom.split(key: MLXRandom.key(seed), into: count)
        }

        @Test(arguments: [DType.float32, .bfloat16, .float16])
        func indexNormKeepsItsBits(dtype: DType) throws {
            try Device.withDefaultDevice(.gpu) {
                let threads = GLM5NextIndexNormKernel.threads
                let kernel = Self.uncleared(
                    "glm5_next_index_layer_norm", inputs: ["x", "weight", "bias"], outputs: ["y"],
                    source: GLM5NextIndexNormKernel.source)
                for width in [128, 300, 512] {
                    let k = Self.keys(UInt64(width), 3)
                    let x = MLXRandom.normal([2, 3, width], key: k[0]).asType(dtype)
                    let weight = MLXRandom.normal([width], key: k[1]).asType(dtype)
                    let bias = MLXRandom.normal([width], key: k[2]).asType(dtype)
                    let actual = try #require(
                        GLM5NextIndexNormKernel.apply(x, weight: weight, bias: bias))
                    let expected = kernel(
                        [x, weight, bias],
                        template: [("T", dtype), ("Width", width), ("Threads", threads)],
                        grid: (threads, 6, 1), threadGroup: (threads, 1, 1),
                        outputShapes: [x.shape], outputDTypes: [dtype])
                    try Self.expectSameBits([actual], expected, "\(dtype) width \(width)")
                }
            }
        }

        @Test(arguments: [DType.float32, .bfloat16])
        func denseSelectionSoftmaxKeepsItsBits(dtype: DType) throws {
            try Device.withDefaultDevice(.gpu) {
                let threads = GLM5NextDenseSelectionKernel.threads
                let kernel = Self.uncleared(
                    "glm5_next_dense_selection_softmax",
                    inputs: ["score", "key_validity", "query_validity", "query_start", "scale"],
                    outputs: ["probability"], source: GLM5NextDenseSelectionKernel.source)
                let (batch, heads, queries, length) = (2, 3, 4, 301)
                let score = MLXRandom.normal(
                    [batch, heads, queries, length], key: MLXRandom.key(7))
                // Row 1 starts four keys late and has holes; its last query is invalid.
                let keyValidity = MLXArray(
                    (0 ..< batch * length).map { index in
                        let (row, n) = index.quotientAndRemainder(dividingBy: length)
                        return row == 0 || (n >= 4 && n % 37 != 9)
                    }, [batch, length])
                let queryValidity = MLXArray(
                    (0 ..< batch * queries).map { $0 != batch * queries - 1 }, [batch, queries])
                let start = length - queries
                let actual = try GLM5NextDenseSelectionKernel.maskedSoftmax(
                    score: score, keyValidity: keyValidity, queryValidity: queryValidity,
                    queryStart: start, scale: 0.125, roundingType: dtype)
                let expected = kernel(
                    [
                        score, keyValidity, queryValidity, MLXArray(Int32(start)),
                        MLXArray(Float(0.125)),
                    ],
                    template: [("T", dtype), ("Threads", threads)],
                    grid: (threads, batch * heads * queries, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [score.shape], outputDTypes: [.float32])
                try Self.expectSameBits([actual], expected, "\(dtype)")
            }
        }

        /// No production entry runs the router alone, so the cleared kernel is
        /// built here from the production source and header as well.
        @Test func moeRouterSplitKeepsItsBits() throws {
            try Device.withDefaultDevice(.gpu) {
                let split = GLM5NextMoEDecodeKernel.routerSplit
                func kernel(_ name: String, source: String, header: String) -> MLXFast.MLXFastKernel
                {
                    MLXFast.metalKernel(
                        name: name, inputNames: ["x", "weight", "bias"],
                        outputNames: ["scores", "corrected"], source: source, header: header,
                        ensureRowContiguous: true)
                }
                let cleared = kernel(
                    "glm5_next_moe_decode_router_split_cleared_check",
                    source: GLM5NextMoEDecodeKernel.splitRouterSource,
                    header: ThreadgroupScratch.metalSource)
                let original = kernel(
                    "glm5_next_moe_decode_router_split_uncleared",
                    source: ThreadgroupScratchSourceCheck.uncleared(
                        GLM5NextMoEDecodeKernel.splitRouterSource),
                    header: "")
                let (width, experts) = (4096, 64)
                for tokens in [1, 4, GLM5NextMoEDecodeKernel.maximumTokens] {
                    let k = Self.keys(UInt64(tokens), 3)
                    let x = MLXRandom.normal([tokens, width], key: k[0]).asType(.bfloat16)
                    let weight = (MLXRandom.normal([experts, width], key: k[1]) * 0.02)
                        .asType(.bfloat16)
                    let bias = MLXRandom.normal([experts], key: k[2]) * 0.05
                    func run(_ kernel: MLXFast.MLXFastKernel) -> [MLXArray] {
                        kernel(
                            [x, weight, bias],
                            template: [
                                ("Tokens", tokens), ("Width", width), ("Experts", experts),
                                ("Split", split),
                            ],
                            grid: (32 * split * experts, 1, 1), threadGroup: (32 * split, 1, 1),
                            outputShapes: [[tokens, experts], [tokens, experts]],
                            outputDTypes: [.float32, .float32])
                    }
                    try Self.expectSameBits(run(cleared), run(original), "tokens \(tokens)")
                }
            }
        }

        // MARK: Sparse decode

        /// Keys of row 1 start late and have holes, so pools straddle invalid keys.
        private static func keyValidity(batch: Int, length: Int) -> MLXArray {
            MLXArray(
                (0 ..< batch * length).map { index in
                    let (row, n) = index.quotientAndRemainder(dividingBy: length)
                    return row == 0 || (n >= 6 && n % 53 != 17)
                }, [batch, length])
        }

        @Test(arguments: [Sparse.Layout.original, .serving])
        func sparsePoolScoresKeepTheirBits(layout: Sparse.Layout) throws {
            try Device.withDefaultDevice(.gpu) {
                let kernel = Self.uncleared(
                    "glm5_next_sparse_decode_pool_scores",
                    inputs: [
                        "queries", "weights", "keys", "gates", "bias", "validity", "query_start",
                        "scales",
                    ],
                    outputs: ["scores", "complete_pools"], source: Sparse.scoreSource,
                    rowContiguous: false)
                let (batch, queries, heads, dimension, length) = (2, 3, 32, 128, 1003)
                let k = Self.keys(11, 5)
                let indexQueries = MLXRandom.normal([batch, queries, heads, dimension], key: k[0])
                    .asType(.bfloat16)
                let headWeights = MLXRandom.normal([batch, queries, heads], key: k[1])
                    .asType(.bfloat16)
                let indexKeys = MLXRandom.normal([batch, length, dimension], key: k[2])
                    .asType(.bfloat16)
                let gates = MLXRandom.normal([batch, length, dimension], key: k[3]).asType(
                    .bfloat16)
                let bias = MLXRandom.normal([4, dimension], key: k[4]).asType(.bfloat16)
                let validity = Self.keyValidity(batch: batch, length: length)
                let start = length - queries
                let actual = try Sparse.poolScores(
                    indexQueries: indexQueries, headWeights: headWeights, indexKeys: indexKeys,
                    poolGates: gates, poolPositionBias: bias, keyValidity: validity,
                    queryStart: start, poolingType: .bfloat16, layout: layout)
                let pools = (length + 3) / 4
                let expected = kernel(
                    [
                        indexQueries, headWeights, indexKeys, gates, bias, validity,
                        MLXArray(Int32(start)),
                        MLXArray([
                            1 / Foundation.sqrt(Float(dimension)),
                            1 / Foundation.sqrt(Float(heads)),
                        ]),
                    ],
                    template: [
                        ("R", DType.bfloat16), ("PT", layout.poolTile),
                        ("MaxD", Sparse.maximumIndexDimension), ("Threads", Sparse.scoreThreads),
                    ],
                    grid: (
                        Sparse.scoreThreads * ((pools + layout.poolTile - 1) / layout.poolTile),
                        batch, 1
                    ),
                    threadGroup: (Sparse.scoreThreads, 1, 1),
                    outputShapes: [[batch, queries, pools], [batch, pools]],
                    outputDTypes: [.float32, .bool])
                try Self.expectSameBits(
                    [actual.scores, actual.complete], expected, "pool tile \(layout.poolTile)")
            }
        }

        @Test func sparseExpandKeepsItsBits() throws {
            try Device.withDefaultDevice(.gpu) {
                let kernel = Self.uncleared(
                    "glm5_next_sparse_decode_expand",
                    inputs: ["chosen", "validity", "query_validity", "params"],
                    outputs: ["tokens"], source: Sparse.expandSource, rowContiguous: false)
                let (batch, queries, length) = (2, 3, 1003)
                let pools = (length + 3) / 4
                let validity = Self.keyValidity(batch: batch, length: length)
                let queryValidity = MLXArray(
                    (0 ..< batch * queries).map { $0 != 4 }, [batch, queries])
                let start = length - queries
                // Small budgets choose some pools; the largest chooses every pool.
                for budget in [64, 512, 4 * pools + 8] {
                    let count = min(budget / 4, pools)
                    // Distinct pools in a scrambled order, the last two padding.
                    let chosen = MLXArray(
                        (0 ..< batch * queries * count).map { index -> Int32 in
                            let (row, j) = index.quotientAndRemainder(dividingBy: count)
                            return j >= count - 2 ? Int32(pools) : Int32((j * 7 + row * 3) % pools)
                        }, [batch * queries, count])
                    let actual = try Sparse.expand(
                        chosen: chosen, keyValidity: validity, queryValidity: queryValidity,
                        queryStart: start, tokenBudget: budget)
                    let expected = kernel(
                        [
                            chosen, validity, queryValidity,
                            MLXArray([Int32(start), Int32(budget)]),
                        ],
                        template: [("Threads", Sparse.expandThreads)],
                        grid: (Sparse.expandThreads, batch * queries, 1),
                        threadGroup: (Sparse.expandThreads, 1, 1),
                        outputShapes: [[batch, queries, budget + 3]], outputDTypes: [.int32])
                    try Self.expectSameBits([actual], expected, "budget \(budget)")
                }
            }
        }

        /// `attend`'s block partials through the production merge.
        @Test(arguments: [(Sparse.Layout.original, false), (Sparse.Layout.serving, true)])
        func sparseAttentionBlocksKeepTheirBits(layout: Sparse.Layout, paired: Bool) throws {
            try Device.withDefaultDevice(.gpu) {
                let blockKernel = Self.uncleared(
                    paired
                        ? "glm5_next_sparse_decode_attention_blocks_paired"
                        : "glm5_next_sparse_decode_attention_blocks",
                    inputs: ["queries", "latents", "ids", "scale"],
                    outputs: ["block_max", "block_sum", "block_values"],
                    source: paired ? Sparse.pairedBlockSource : Sparse.blockSource,
                    header: "#include <metal_simdgroup_matrix>\n", rowContiguous: false)
                let (batch, heads, count, dimension, length, width) = (2, 16, 2, 512, 700, 300)
                let k = Self.keys(13, 3)
                let queryLatents = MLXRandom.normal([batch, heads, count, dimension], key: k[0])
                    .asType(.bfloat16)
                let latents = MLXRandom.normal([batch, length, dimension], key: k[1])
                    .asType(.bfloat16)
                // Some slots are -1; a few repeat a key.
                let ids = MLXArray(
                    (0 ..< batch * count * width).map { index -> Int32 in
                        index % 11 == 3 ? -1 : Int32((index * 13) % length)
                    }, [batch, count, width])
                let scale: Float = 0.0625
                let actual = try Sparse.attend(
                    queryLatents: queryLatents, latents: latents, indices: ids, scale: scale,
                    outputType: .bfloat16, layout: layout)
                let rows = batch * count
                let blocks = (width + Sparse.keyBlock - 1) / Sparse.keyBlock
                let threads = layout.attentionThreads
                var template: [(String, any KernelTemplateArg)] = [
                    ("H", heads), ("C", dimension), ("BK", Sparse.keyBlock),
                    ("HG", layout.headGroup), ("Threads", threads),
                ]
                if paired { template.append(("LT", DType.bfloat16)) }
                let partials = blockKernel(
                    [queryLatents, latents, ids, MLXArray(scale)], template: template,
                    grid: (
                        threads * blocks, (heads + layout.headGroup - 1) / layout.headGroup, rows
                    ),
                    threadGroup: (threads, 1, 1),
                    outputShapes: [
                        [rows, blocks, heads], [rows, blocks, heads],
                        [rows, blocks, heads, dimension],
                    ],
                    outputDTypes: [.float32, .float32, .float32])
                let outputs = rows * heads * dimension
                let expected = Sparse.mergeKernel(prefetched: layout.prefetchedMerge)(
                    partials + [MLXArray(Int32(count))],
                    template: [("H", heads), ("C", dimension), ("OT", DType.bfloat16)],
                    grid: (
                        (outputs + Sparse.mergeThreads - 1) / Sparse.mergeThreads
                            * Sparse.mergeThreads, 1, 1
                    ),
                    threadGroup: (Sparse.mergeThreads, 1, 1),
                    outputShapes: [[batch, heads, count, dimension]], outputDTypes: [.bfloat16])
                try Self.expectSameBits([actual], expected, "paired \(paired)")
            }
        }

        /// Coarse scores tie across the selection boundary in some rows, which
        /// takes the kernel's early return; distinct scores take the full path.
        @Test(arguments: [256, 1024])
        func parallelSparseSelectionKeepsItsBits(threads: Int) throws {
            try Device.withDefaultDevice(.gpu) {
                let kernel = Self.uncleared(
                    "glm5_next_parallel_sparse_selection", inputs: ["scores", "complete"],
                    outputs: ["selection"], source: GLM5NextSparseSelection.parallelSource,
                    header: GLM5NextSparseSelection.parallelHeader)
                let (batch, pools) = (4, 2051)
                let values = (0 ..< batch * pools).map { index -> Float in
                    let (row, pool) = index.quotientAndRemainder(dividingBy: pools)
                    return row < 2
                        ? Float((pool &* 2_654_435_761) % 9)
                        : Float((pool &* 2_654_435_761) % 1_000_003) / 1_000_003
                }
                let scores = MLXArray(values, [batch, pools])
                let complete = MLXArray((0 ..< pools).map { $0 % 41 != 5 }, [1, pools])
                for requested in [1, 64, 300] {
                    let actual = try GLM5NextSparseSelection.select(
                        scores: scores, completePools: complete, requestedCount: requested,
                        strategy: .parallelThreshold, threads: threads)
                    let layout = try GLM5NextSparseSelection.Layout(
                        shape: scores.shape, requestedCount: requested)
                    let expected = kernel(
                        [scores, complete],
                        template: GLM5NextSparseSelection.parallelTemplate(
                            requestedCount: requested, threads: threads),
                        grid: (threads, batch, 1), threadGroup: (threads, 1, 1),
                        outputShapes: [[batch, layout.scratchWidth]], outputDTypes: [.int32])[0]
                    try Self.expectSameBits(
                        [actual], [expected[0..., ..<layout.count]], "K \(requested)")
                }
            }
        }

        // MARK: KDA

        @Test(arguments: [DType.float32, .bfloat16])
        func kdaLongRecurrenceKeepsItsBits(dtype: DType) throws {
            try Device.withDefaultDevice(.gpu) {
                let kernel = Self.uncleared(
                    "glm5_next_kda_long_recurrence",
                    inputs: [
                        "activated", "forget", "beta_logits", "a_log", "dt_bias", "state_in",
                        "validity", "params", "token_count", "beta_layout",
                    ],
                    outputs: ["core", "state_out"], source: KDA.longRecurrenceSource)
                let (batch, tokens, heads, dimension) = (2, 37, 2, 128)
                let width = heads * dimension
                let k = Self.keys(17, 6)
                let activated = MLXRandom.normal([batch, tokens, 3 * width], key: k[0]).asType(
                    dtype)
                let forget = MLXRandom.normal([batch, tokens, heads, dimension], key: k[1])
                    .asType(dtype)
                let betaLogits = (MLXRandom.normal([batch, tokens, heads], key: k[2]) * 2)
                    .asType(dtype)
                let aLog = MLXRandom.normal([heads], scale: 0.3, key: k[3])
                let dtBias = MLXRandom.normal([width], loc: -4, key: k[4]).asType(dtype)
                let state = MLXRandom.normal(
                    [batch, heads, dimension, dimension], scale: 0.1, key: k[5])
                let validity = MLXArray(
                    (0 ..< batch * tokens).map { index in
                        let (row, t) = index.quotientAndRemainder(dividingBy: tokens)
                        return !((row == 1 && t < 3) || t % 19 == 5)
                    }, [batch, tokens])
                let (gateLowerBound, queryScale): (Float, Float) = (
                    -5, 1 / Foundation.sqrt(Float(dimension))
                )
                let betaLayout = [Int32(heads), 0]
                let actual = KDA.valueSplitRecurrence(
                    activated: activated, forget: forget, betaLogits: betaLogits,
                    betaLayout: betaLayout, aLog: aLog, dtBias: dtBias, state: state,
                    validity: validity, gateLowerBound: gateLowerBound, queryScale: queryScale)
                let threads = KDA.longStepRows * KDA.longStepLanes
                let expected = kernel(
                    [
                        activated, forget, betaLogits, aLog, dtBias, state, validity,
                        MLXArray([gateLowerBound, queryScale]), MLXArray(Int32(tokens)),
                        MLXArray(betaLayout),
                    ],
                    template: [
                        ("T", dtype), ("H", heads), ("D", dimension), ("TB", KDA.longStepBlock),
                        ("Rows", KDA.longStepRows), ("Lanes", KDA.longStepLanes),
                    ],
                    grid: (threads * batch * heads * (dimension / KDA.longStepRows), 1, 1),
                    threadGroup: (threads, 1, 1),
                    outputShapes: [[batch, tokens, heads, dimension], state.shape],
                    outputDTypes: [dtype, .float32])
                try Self.expectSameBits([actual.core, actual.state], expected, "\(dtype)")
            }
        }

        @Test(arguments: [false, true], [false, true])
        func kdaStepKeepsItsBits(lowRank: Bool, capture: Bool) throws {
            try Device.withDefaultDevice(.gpu) {
                let gateNames =
                    lowRank
                    ? ["forget_in", "gate_in", "fb_w", "fb_s", "fb_b", "gb_w", "gb_s", "gb_b"]
                    : ["forget", "gate"]
                let kernel = Self.uncleared(
                    "glm5_next_kda_step" + (lowRank ? "_low_rank" : "")
                        + (capture ? "_capture" : ""),
                    inputs: ["query", "key", "value"] + gateNames + [
                        "beta_logits", "q_conv", "k_conv", "v_conv", "a_log", "dt_bias", "out_norm",
                        "conv_in", "state_in", "validity", "params", "token_count",
                    ],
                    outputs: ["values", "conv_out", "state_out"]
                        + (capture ? ["state_capture", "conv_capture"] : []),
                    source: KDA.stepSource(lowRank: lowRank, capture: capture))
                let dtype = DType.bfloat16
                let (batch, heads, dimension, taps) = (2, 3, 128, 4)
                let width = heads * dimension
                for tokens in [1, 5, KDA.maximumTokens] {
                    let shape = [batch, tokens, heads, dimension]
                    let k = Self.keys(UInt64(19 + tokens), 18)
                    let raw = (0 ..< 3).map { MLXRandom.normal(shape, key: k[$0]).asType(dtype) }
                    let gates: KDA.Gates
                    let gateInputs: [MLXArray]
                    if lowRank {
                        func packed(_ key: MLXArray) -> QuantizedLinear {
                            let weight = MLXRandom.normal([width, KDA.lowRank], key: key) * 0.2
                            let (words, scales, biases) = MLX.quantized(
                                weight, groupSize: 64, bits: 4)
                            return QuantizedLinear(
                                weight: words, scales: scales.asType(dtype),
                                biases: biases?.asType(dtype), groupSize: 64, bits: 4)
                        }
                        let (forget, output) = (packed(k[3]), packed(k[4]))
                        let forgetInput =
                            (MLXRandom.normal([batch, tokens, KDA.lowRank], key: k[5]) * 2)
                            .asType(dtype)
                        let outputInput =
                            (MLXRandom.normal([batch, tokens, KDA.lowRank], key: k[6]) * 2)
                            .asType(dtype)
                        gates = try #require(
                            KDA.Gates.inKernel(
                                forgetInput: forgetInput, outputInput: outputInput, forget: forget,
                                output: output))
                        gateInputs = [
                            forgetInput, outputInput, forget.weight, forget.scales, forget.biases!,
                            output.weight, output.scales, output.biases!,
                        ]
                    } else {
                        let forget = (MLXRandom.normal(shape, key: k[3]) * 3).asType(dtype)
                        let output = (MLXRandom.normal(shape, key: k[4]) * 2).asType(dtype)
                        gates = .projected(forget: forget, output: output)
                        gateInputs = [forget, output]
                    }
                    let convolutions = (7 ..< 10).map {
                        (MLXRandom.normal([width, 1, taps], key: k[$0]) * 0.4).asType(dtype)
                    }
                    let inputs = KDA.Inputs(
                        query: raw[0], key: raw[1], value: raw[2], gates: gates,
                        betaLogits: (MLXRandom.normal([batch, tokens, heads], key: k[10]) * 2)
                            .asType(dtype),
                        queryConvolution: convolutions[0], keyConvolution: convolutions[1],
                        valueConvolution: convolutions[2],
                        aLog: MLXRandom.normal([heads], key: k[11]),
                        dtBias: MLXRandom.normal([width], key: k[12]).asType(dtype),
                        outputNorm: MLXRandom.normal([dimension], key: k[13]).asType(dtype),
                        state: .init(
                            convolution: MLXRandom.normal([batch, 3 * width, taps], key: k[14])
                                .asType(dtype),
                            recurrent: MLXRandom.normal(
                                [batch, heads, dimension, dimension], key: k[15]) * 0.1),
                        validity: MLXArray(
                            (0 ..< batch * tokens).map { $0 % 4 != 2 }, [batch, tokens]))
                    let (normEpsilon, gateLowerBound): (Float, Float) = (1e-5, -5)
                    let result = try KDA.apply(
                        inputs, normEpsilon: normEpsilon, gateLowerBound: gateLowerBound,
                        capture: capture)
                    var actual = [
                        result.output.values, result.output.state.convolution,
                        result.output.state.recurrent,
                    ]
                    if capture {
                        actual += [
                            try #require(result.capturedRecurrent),
                            try #require(result.capturedConvolution),
                        ]
                    }
                    let threads = lowRank || tokens > 1 ? KDA.wideThreads : KDA.singleTokenThreads
                    let convolutionShape = [batch, 3 * width, taps]
                    let stateShape = [batch, heads, dimension, dimension]
                    var shapes = [shape, convolutionShape, stateShape]
                    var types = [dtype, dtype, DType.float32]
                    if capture {
                        shapes += [
                            [batch, tokens, heads, dimension, dimension],
                            [batch, tokens, 3 * width, taps],
                        ]
                        types += [.float32, dtype]
                    }
                    let expected = kernel(
                        [raw[0], raw[1], raw[2]] + gateInputs + [
                            inputs.betaLogits, inputs.queryConvolution, inputs.keyConvolution,
                            inputs.valueConvolution, inputs.aLog, inputs.dtBias, inputs.outputNorm,
                            inputs.state!.convolution, inputs.state!.recurrent, inputs.validity,
                            MLXArray([
                                gateLowerBound, normEpsilon, 1 / Foundation.sqrt(Float(dimension)),
                                1 / Float(dimension),
                            ]),
                            MLXArray(Int32(tokens)),
                        ],
                        template: [
                            ("T", dtype), ("C", dtype), ("H", heads), ("D", dimension), ("K", taps),
                            ("TK", tokens), ("Threads", threads),
                        ],
                        grid: (threads * batch * heads, 1, 1), threadGroup: (threads, 1, 1),
                        outputShapes: shapes, outputDTypes: types)
                    try Self.expectSameBits(
                        actual, expected, "low rank \(lowRank) capture \(capture) T\(tokens)")
                }
            }
        }

        // MARK: Hyper-connection sites

        private struct SiteInputs {
            let streams, output, post, comb, fn, base, scale, weight: MLXArray

            init(dtype: DType, batch: Int, tokens: Int, width: Int, seed: UInt64) {
                let k = MLXRandom.split(key: MLXRandom.key(seed), into: 8)
                streams = MLXRandom.normal([batch, tokens, 4, width], key: k[0]).asType(dtype)
                output = MLXRandom.normal([batch, tokens, width], key: k[1]).asType(dtype)
                post = MLXRandom.uniform(low: Float(0), high: 2, [batch, tokens, 4], key: k[2])
                comb = MLXRandom.uniform(
                    low: Float(0), high: 0.5, [batch, tokens, 4, 4], key: k[3])
                fn = (MLXRandom.normal([24, 4 * width], key: k[4]) * 0.05).asType(dtype)
                base = (MLXRandom.normal([24], key: k[5]) * 0.5).asType(dtype)
                scale = MLXRandom.uniform(low: Float(0.5), high: Float(1.5), [3], key: k[6])
                    .asType(dtype)
                weight = MLXRandom.uniform(low: Float(0.5), high: Float(1.5), [width], key: k[7])
                    .asType(dtype)
            }
        }

        private static let siteIterations = 20
        private static let siteEpsilon: Float = 1e-6
        private static let siteRMSEpsilon: Float = 1e-5
        private static let siteNormEpsilon: Float = 1e-5

        private static func siteParams(width: Int) -> [Float] {
            [
                siteEpsilon, Float(1.0 / Double(4 * width)), siteRMSEpsilon,
                Float(1.0 / Double(width)), siteNormEpsilon,
            ]
        }

        private static let expandInputs = [
            "output", "residual", "previous_post", "previous_comb", "fn", "base", "scale",
            "norm_weight", "params", "row_count",
        ]

        /// The prefill launches (`prefillCollapse`): streams, the two-pass expand
        /// and the fused expand.
        @Test(arguments: [DType.bfloat16, .float32])
        func hcPrefillCollapseNormKeepsItsBits(dtype: DType) throws {
            try Device.withDefaultDevice(.gpu) {
                let header = "#include <metal_simdgroup_matrix>\n" + HC.coefficientHeader
                let streamsKernel = Self.uncleared(
                    "glm5_next_hc4_prefill_collapse_norm",
                    inputs: [
                        "streams", "fn", "base", "scale", "norm_weight", "params", "row_count",
                    ],
                    outputs: ["post", "comb", "normalized"], source: HC.prefillSource(stage: ""),
                    header: header)
                let expandKernel = Self.uncleared(
                    "glm5_next_hc4_expand_prefill_collapse_norm", inputs: Self.expandInputs,
                    outputs: ["expanded", "post", "comb", "normalized"],
                    source: HC.prefillSource(stage: HC.expandStage), header: header)
                let fusedKernel = Self.uncleared(
                    "glm5_next_hc4_fused_expand_prefill_collapse_norm", inputs: Self.expandInputs,
                    outputs: ["expanded", "post", "comb", "normalized"],
                    source: HC.fusedExpandPrefillSource(), header: header)
                for geometry in [[1, 20, 4096], [2, 9, 1000]] {
                    let (batch, tokens, width) = (geometry[0], geometry[1], geometry[2])
                    let x = SiteInputs(
                        dtype: dtype, batch: batch, tokens: tokens, width: width,
                        seed: UInt64(width + tokens))
                    let layout = try HC.FusedLayout(streamsShape: x.streams.shape)
                    let coefficientShapes = [
                        [batch, tokens, 4], [batch, tokens, 4, 4], [batch, tokens, width],
                    ]
                    let sources: [(String, HC.StreamsSource, Bool)] = [
                        ("streams", .streams(x.streams), false),
                        (
                            "expand",
                            .expand(
                                output: x.output, residual: x.streams, post: x.post, comb: x.comb),
                            false
                        ),
                        (
                            "fused expand",
                            .expand(
                                output: x.output, residual: x.streams, post: x.post, comb: x.comb),
                            true
                        ),
                    ]
                    for (name, source, fused) in sources where !fused || width % 8 == 0 {
                        let site = HC.prefillCollapse(
                            source, layout: layout, fn: x.fn, base: x.base, scale: x.scale,
                            rmsNormEpsilon: Self.siteRMSEpsilon, epsilon: Self.siteEpsilon,
                            sinkhornIterations: Self.siteIterations, normWeight: x.weight,
                            normEpsilon: Self.siteNormEpsilon, dtype: dtype, fusedExpand: fused)
                        let tileRows = fused ? 8 : HC.prefillTileRows(rows: layout.rows)
                        let template: [(String, any KernelTemplateArg)] = [
                            ("T", dtype), ("Width", width), ("Channels", 4 * width),
                            ("Slice", (4 * width + 255) / 256 * 8), ("TileRows", tileRows),
                            ("Iterations", Self.siteIterations),
                        ]
                        let grid = ((layout.rows + tileRows - 1) / tileRows * 1024, 1, 1)
                        let params = MLXArray(Self.siteParams(width: width))
                        let rowCount = MLXArray(Int32(layout.rows))
                        let label = "\(dtype) \(name) B\(batch) T\(tokens) D\(width)"
                        if case .streams = source {
                            let expected = streamsKernel(
                                [x.streams, x.fn, x.base, x.scale, x.weight, params, rowCount],
                                template: template, grid: grid, threadGroup: (1024, 1, 1),
                                outputShapes: coefficientShapes,
                                outputDTypes: [.float32, .float32, dtype])
                            try Self.expectSameBits(
                                [site.post, site.comb, site.normalized], expected, label)
                        } else {
                            let expected = (fused ? fusedKernel : expandKernel)(
                                [
                                    x.output, x.streams, x.post, x.comb, x.fn, x.base, x.scale,
                                    x.weight, params, rowCount,
                                ],
                                template: template, grid: grid, threadGroup: (1024, 1, 1),
                                outputShapes: [x.streams.shape] + coefficientShapes,
                                outputDTypes: [dtype, .float32, .float32, dtype])
                            try Self.expectSameBits(
                                [site.streams, site.post, site.comb, site.normalized], expected,
                                label)
                        }
                    }
                }
            }
        }

        /// The one-launch decode site, whose non-final threadgroups return early.
        @Test(arguments: [DType.bfloat16, .float32])
        func hcSiteCollapseNormKeepsItsBits(dtype: DType) throws {
            try Device.withDefaultDevice(.gpu) {
                let streamsKernel = Self.uncleared(
                    "glm5_next_hc4_site_collapse_norm",
                    inputs: [
                        "streams", "fn", "base", "scale", "norm_weight", "params", "counters",
                        "partials",
                    ],
                    outputs: ["normalized", "post_out", "comb_out"],
                    source: "#define GLM5_HC_SITE_EXPAND 0\n" + HC.oneLaunchSource,
                    header: HC.coefficientHeader, mutableInputs: ["counters", "partials"])
                let expandKernel = Self.uncleared(
                    "glm5_next_hc4_site_expand_collapse_norm",
                    inputs: [
                        "output", "residual", "post", "comb", "fn", "base", "scale", "norm_weight",
                        "params", "counters", "partials",
                    ],
                    outputs: ["normalized", "expanded", "post_out", "comb_out"],
                    source: "#define GLM5_HC_SITE_EXPAND 1\n" + HC.oneLaunchSource,
                    header: HC.coefficientHeader, mutableInputs: ["counters", "partials"],
                    fencedInputs: ["output"])
                let cleared = HC.SiteWorkspace()
                let original = HC.SiteWorkspace()
                for geometry in [[1, 1, 4096], [2, 4, 4096], [1, 8, 1000], [1, 3, 33]] {
                    let (batch, tokens, width) = (geometry[0], geometry[1], geometry[2])
                    let x = SiteInputs(
                        dtype: dtype, batch: batch, tokens: tokens, width: width,
                        seed: UInt64(3 * width + tokens))
                    let threads = HC.normalizedCollapseThreads
                    let template: [(String, any KernelTemplateArg)] = [
                        ("T", dtype), ("Width", width), ("Threads", threads),
                        ("PerThread", (width + threads - 1) / threads),
                        ("Iterations", Self.siteIterations), ("MaxRows", original.rows),
                    ]
                    let grid = (threads * HC.oneLaunchGroups, batch * tokens, 1)
                    let rowShape = [batch, tokens, width]
                    let coefficientShapes = [[batch, tokens, 4], [batch, tokens, 4, 4]]
                    for expand in [false, true] {
                        let source: HC.StreamsSource =
                            expand
                            ? .expand(
                                output: x.output, residual: x.streams, post: x.post, comb: x.comb)
                            : .streams(x.streams)
                        let site = try HC.collapseNormalized(
                            source, fn: x.fn, base: x.base, scale: x.scale,
                            rmsNormEpsilon: Self.siteRMSEpsilon, epsilon: Self.siteEpsilon,
                            sinkhornIterations: Self.siteIterations, normWeight: x.weight,
                            normEpsilon: Self.siteNormEpsilon, splitForm: .oneLaunch,
                            workspace: cleared)
                        let params = MLXArray(
                            Self.siteParams(width: width) + [Float(original.nextSlot())])
                        let label = "\(dtype) expand \(expand) B\(batch) T\(tokens) D\(width)"
                        if expand {
                            let expected = expandKernel(
                                [
                                    x.output, x.streams, x.post, x.comb, x.fn, x.base, x.scale,
                                    x.weight, params, original.counters, original.partials,
                                ],
                                template: template, grid: grid, threadGroup: (threads, 1, 1),
                                outputShapes: [rowShape, x.streams.shape] + coefficientShapes,
                                outputDTypes: [dtype, dtype, .float32, .float32])
                            try Self.expectSameBits(
                                [site.normalized, site.streams, site.post, site.comb], expected,
                                label)
                        } else {
                            let expected = streamsKernel(
                                [
                                    x.streams, x.fn, x.base, x.scale, x.weight, params,
                                    original.counters, original.partials,
                                ],
                                template: template, grid: grid, threadGroup: (threads, 1, 1),
                                outputShapes: [rowShape] + coefficientShapes,
                                outputDTypes: [dtype, .float32, .float32])
                            try Self.expectSameBits(
                                [site.normalized, site.post, site.comb], expected, label)
                        }
                    }
                }
                #expect(cleared.counters.asArray(UInt32.self).allSatisfy { $0 == 0 })
                #expect(original.counters.asArray(UInt32.self).allSatisfy { $0 == 0 })
            }
        }
    }
}
