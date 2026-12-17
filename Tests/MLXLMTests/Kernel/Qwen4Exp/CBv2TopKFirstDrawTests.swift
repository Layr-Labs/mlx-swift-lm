import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// `CBv2ModelCapabilities.topKFirstDrawVocabulary` (`DARKBLOOM_QWEN4_TOPK_FIRST_DRAW`):
    /// with the top-k-first path on, `CBv2TopKFirstDraw` draws every token that
    /// `applyTopKFirst`'s masked row + `SamplerV2.sample` draw, bit for bit, in
    /// the step draw and MTP verification alike, through the owner lists and
    /// through the scan (a thread owning more than `ownedLimit` kept tokens);
    /// its in-kernel uniform is MLX's (every 32-bit input, and `rbitsc`'s
    /// counter layout at even and odd widths); the noise's log is MLX's own
    /// `Log1p`.
    @Suite(.serialized)
    struct CBv2TopKFirstDrawTests {
        typealias Grid = CBv2ParallelArgMaxSamplingTests
        static let vocab = Grid.vocab

        static var tiny: MLXArray { MLXArray(Float(0x1p-33)) }

        /// Runs `body` with the top-k-first path on, as the provider runs it
        /// (`LogitsPipelineV2.topKFirstForTesting`: the step pipeline's plan and
        /// verification's top-k-first draw).
        static func topKFirst<R>(_ body: () throws -> R) rethrows -> R {
            try LogitsPipelineV2.$topKFirstForTesting.withValue(true) { try body() }
        }

        /// MTP verification's tokens on the top-k-first masked row, op for op as
        /// `verifyWindow` builds them with the top-k-first path on (bias,
        /// temperature, `applyTopKTopPMinP` with the plan, softmax, keyed noise,
        /// argmax, the greedy merge; no penalties): the expected tokens, `[b * w]`.
        static func verifyOracle(
            logits: MLXArray, params: [CBv2SamplingParams], ids: [CBv2RequestID], stepBases: [Int],
            topKFirst: Bool = true
        ) -> [Int32] {
            let b = logits.dim(0)
            let w = logits.dim(1)
            let vocab = logits.dim(2)
            var flat = logits.reshaped([b * w, vocab]).asType(.float32)
            if params.contains(where: { !$0.logitBias.isEmpty }) {
                let bias = LogitsPipelineV2.biasMatrix(params: params, vocabSize: vocab)
                flat =
                    flat
                    + broadcast(bias.reshaped([b, 1, vocab]), to: [b, w, vocab]).reshaped([
                        b * w, vocab,
                    ])
            }
            let greedyTokens = argMax(flat, axis: -1).asType(.int32)
            var temps = [Float](repeating: 1, count: b * w)
            var topKs = [Int32](repeating: Int32(vocab), count: b * w)
            var topPs = [Float](repeating: 2, count: b * w)
            var minPs = [Float](repeating: 0, count: b * w)
            var greedy = [Bool](repeating: true, count: b * w)
            var noiseRows: [(seed: UInt64?, id: UInt64, step: UInt64, greedy: Bool)] = []
            var anyTemperature = false
            var anyFilter = false
            for r in 0 ..< b {
                let p = params[r]
                let isGreedy = p.temperature < LogitsPipelineV2.greedyEpsilon
                for j in 0 ..< w {
                    let i = r * w + j
                    greedy[i] = isGreedy
                    noiseRows.append(
                        (
                            seed: p.seed, id: ids[r].raw, step: UInt64(stepBases[r] + j),
                            greedy: isGreedy
                        ))
                    guard !isGreedy else { continue }
                    temps[i] = p.temperature
                    if p.temperature != 1 { anyTemperature = true }
                    if p.topK > 0, p.topK < vocab {
                        topKs[i] = Int32(p.topK)
                        anyFilter = true
                    }
                    if p.topP > 0, p.topP < 1 {
                        topPs[i] = p.topP
                        anyFilter = true
                    } else if p.topP <= 0 {
                        topPs[i] = 0
                        anyFilter = true
                    }
                    if p.minP > 0 {
                        minPs[i] = min(p.minP, 1)
                        anyFilter = true
                    }
                }
            }
            guard greedy.contains(false) else { return greedyTokens.asArray(Int32.self) }
            var x = flat
            if anyTemperature { x = x / MLXArray(temps).reshaped([b * w, 1]) }
            if anyFilter {
                x = LogitsPipelineV2.applyTopKTopPMinP(
                    x, topK: MLXArray(topKs).reshaped([b * w, 1]),
                    topP: MLXArray(topPs).reshaped([b * w, 1]),
                    minP: MLXArray(minPs).reshaped([b * w, 1]),
                    topKFirst: LogitsPipelineV2.TopKFirstPlan(
                        topKs: topKs, sampled: greedy.map { !$0 }, vocabSize: vocab,
                        enabled: topKFirst))
            }
            let probs = softmax(x, axis: -1)
            let noise = SamplerV2(fallbackSeed: 42).verifyExponentialNoise(
                rows: noiseRows, vocab: vocab)
            let tokens = which(
                MLXArray(greedy), greedyTokens, argMax(probs / noise, axis: -1).asType(.int32))
            eval(tokens)
            return tokens.asArray(Int32.self)
        }

        static func sampler(parallel: Bool, draw: Bool) -> CBv2DefaultSampler {
            let s = CBv2DefaultSampler(fallbackSeed: 42)
            if parallel { s.enableParallelArgMax() }
            if draw { s.enableTopKFirstDraw(vocabulary: vocab) }
            return s
        }

        /// `-maximum(u, 2^-33)` for MLX's `uniform(low: 0, high: 1, key:)` row.
        static func mlxNegUniform(seed: UInt64, vocab: Int) -> MLXArray {
            -maximum(
                MLXRandom.uniform(
                    low: Float(0), high: Float(1), [1, vocab], type: Float.self,
                    key: MLXRandom.key(seed)), tiny)
        }

        /// `rows` rows whose top `crowd` values are all read by one thread of
        /// MLX's `softmax_looped` (`CBv2TopKFirstDraw.sameThreadTokens`): distinct
        /// values on even rows, a tie on odd rows.
        static func crowdedLogits(rows: Int, crowd: Int, seed: UInt64) -> MLXArray {
            let owned = CBv2TopKFirstDraw.sameThreadTokens(count: crowd)
            var out: [MLXArray] = []
            for r in 0 ..< rows {
                var top = [Float](repeating: -.infinity, count: vocab)
                for (i, v) in owned.enumerated() { top[v] = r % 2 == 0 ? 20 - 0.25 * Float(i) : 11 }
                let x = (MLXRandom.normal([1, vocab], key: MLXRandom.key(seed &+ UInt64(r))) * 2)
                    .asType(.bfloat16).asType(.float32)
                out.append(maximum(x, MLXArray(top).reshaped([1, vocab])))
            }
            return concatenated(out, axis: 0)
        }

        @Test func keyedUniformIsMLXs() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            for vocab in [Self.vocab, Self.vocab + 1, 4_097, 100_003] {
                for seed: UInt64 in [0, 1, 42, 0xDEAD_BEEF_0123_4567, UInt64.max, 1 << 33] {
                    let expected = Self.mlxNegUniform(seed: seed, vocab: vocab)
                    let got = CBv2TopKFirstDraw.keyedNegUniformForTesting(
                        key: CBv2TopKFirstDraw.keyWords(seed), vocab: vocab)
                    eval(expected, got)
                    #expect(
                        expected.asArray(Float.self) == got.asArray(Float.self),
                        "vocab \(vocab) seed \(seed)")
                }
            }
        }

        /// Every 32-bit input of the in-kernel uniform and the noise's first
        /// maximum and negation, against MLX's ops as `MLXRandom.uniform`
        /// composes them (random.cpp).
        @Test func theUniformMatchesOnEveryInput() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let chunk = 1 << 24
            let upper = MLXArray(Float(1).nextDown)
            let offsets = MLXArray((0 ..< UInt32(chunk)).map { $0 })
            var mismatched = 0
            for c in 0 ..< (1 << 32) / chunk {
                let bits = MLXArray(UInt32(c) << 24) + offsets
                var u = minimum(bits / MLXArray(Float(UInt32.max)), upper).asType(.float32)
                u = MLXArray(Float(1)) * u + MLXArray(Float(0))
                let expected = -maximum(u, Self.tiny)
                let got = CBv2TopKFirstDraw.negUniformForTesting(bits: bits)
                let differ = Int(sum(expected .!= got).asType(.int32).item(Int32.self))
                mismatched += differ
                if differ > 0 { Issue.record("chunk \(c): \(differ) values differ") }
            }
            #expect(mismatched == 0)
        }

        @Test func theSelfCheckPasses() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let report = try #require(CBv2TopKFirstDraw.selfCheckReport(vocab: Self.vocab))
            #expect(report.tokens)
            #expect(report.probabilities)
            #expect(report.uniforms)
            #expect(report.routes, "rows 5 and 6 take the scan, the others the owner lists")
            #expect(CBv2TopKFirstDraw.selfCheck(vocab: Self.vocab))
            #expect(CBv2TopKFirstDraw.verified(vocab: Self.vocab))
            #expect(CBv2TopKFirstDraw.covers(rows: 8, vocab: Self.vocab, width: 20))
            #expect(CBv2TopKFirstDraw.covers(rows: 8, vocab: Self.vocab, width: 1_024))
            #expect(!CBv2TopKFirstDraw.covers(rows: 8, vocab: Self.vocab, width: 1_025))
            #expect(
                !CBv2TopKFirstDraw.covers(rows: 8, vocab: 4_096, width: 20),
                "MLX's block softmax: not replayed")
            #expect(
                !CBv2TopKFirstDraw.covers(
                    rows: 8, vocab: 32 * CBv2TopKFirstDraw.maxBitmapWords + 1, width: 20))
            #expect(
                !CBv2TopKFirstDraw.covers(rows: 8, vocab: 8_000, width: 300),
                "the owner list fits the bitmap words")
            #expect(
                CBv2TopKFirstDraw.selfCheckReport(vocab: 50_000) == nil,
                "too narrow for the scan rows")
        }

        @Test func stepDrawsKeepEveryToken() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            try Self.topKFirst {
                for configuration in 0 ..< 12 {
                    let rows = [1, 3, 5, 8][configuration % 4]
                    var params = (0 ..< rows).map { Grid.params(configuration, row: $0) }
                    if configuration % 2 == 0 {
                        params = params.map {
                            var p = $0
                            if p.temperature == 0 { p.temperature = 0.8 }
                            return p
                        }
                    }
                    // Most batches put every sampled row on the top-k-first path
                    // (the draw); every fourth keeps Grid's top-k 0 rows (a
                    // full-sort row: the masked row).
                    if configuration % 4 != 3 {
                        params = params.enumerated().map { i, p in
                            var p = p
                            if p.topK == 0 { p.topK = [20, 1_024, 50][(configuration + i) % 3] }
                            return p
                        }
                    }
                    let logits = (0 ..< 3).map {
                        Grid.logits(rows: rows, seed: UInt64(300 + configuration * 10 + $0))
                    }
                    eval(logits)
                    let base = Grid.draws(
                        Self.sampler(parallel: false, draw: false), logits: logits, params: params)
                    for parallel in [false, true] {
                        let drawn = Grid.draws(
                            Self.sampler(parallel: parallel, draw: true), logits: logits,
                            params: params)
                        #expect(
                            drawn.tokens == base.tokens,
                            "configuration \(configuration) parallel \(parallel)")
                        #expect(
                            drawn.logprobs == base.logprobs,
                            "configuration \(configuration) logprobs")
                    }
                }
            }
        }

        /// The oracle is `verifyWindow`'s draw: at this process's top-k-first
        /// switch (off unless set), it equals the default sampler's tokens.
        @Test func theVerifyOracleIsVerifyWindow() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            for configuration in 0 ..< 4 {
                let rows = [1, 2, 4, 3][configuration]
                let params = (0 ..< rows).map { r -> CBv2SamplingParams in
                    var p = Grid.params(configuration, row: r)
                    p.repetitionPenalty = 1
                    p.frequencyPenalty = 0
                    p.presencePenalty = 0
                    p.topLogprobs = 0
                    return p
                }
                let ids = (0 ..< rows).map { CBv2RequestID(UInt64(970 + $0)) }
                let logits = Grid.logits(rows: rows * 3, seed: UInt64(840 + configuration))
                    .reshaped([rows, 3, Self.vocab])
                eval(logits)
                let bases = (0 ..< rows).map { 2 * $0 }
                let a = try #require(
                    Self.sampler(parallel: false, draw: false).mtpVerifySample(
                        logits: logits, params: params, requestIDs: ids, stepBases: bases))
                eval(a)
                #expect(
                    a.asArray(Int32.self)
                        == Self.verifyOracle(
                            logits: logits, params: params, ids: ids, stepBases: bases,
                            topKFirst: LogitsPipelineV2.topKFirstEnabled),
                    "configuration \(configuration)")
            }
        }

        @Test func verifyWindowsKeepEveryToken() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            try Self.topKFirst {
                for configuration in 0 ..< 8 {
                    let rows = [1, 2, 4][configuration % 3]
                    let window = 4
                    let params = (0 ..< rows).map { r -> CBv2SamplingParams in
                        var p = Grid.params(configuration, row: r)
                        p.repetitionPenalty = 1
                        p.frequencyPenalty = 0
                        p.presencePenalty = 0
                        p.topLogprobs = 0
                        if configuration % 4 != 3, p.topK == 0 { p.topK = 20 }
                        return p
                    }
                    let ids = (0 ..< rows).map { CBv2RequestID(UInt64(950 + $0)) }
                    let logits = Grid.logits(rows: rows * window, seed: UInt64(800 + configuration))
                        .reshaped([rows, window, Self.vocab])
                    eval(logits)
                    let bases = (0 ..< rows).map { 5 * $0 + 1 }
                    let expected = Self.verifyOracle(
                        logits: logits, params: params, ids: ids, stepBases: bases)
                    for parallel in [false, true] {
                        let b = try #require(
                            Self.sampler(parallel: parallel, draw: true).mtpVerifySample(
                                logits: logits, params: params, requestIDs: ids, stepBases: bases))
                        eval(b)
                        #expect(
                            b.asArray(Int32.self) == expected,
                            "configuration \(configuration) parallel \(parallel)")
                    }
                }
            }
        }

        /// The step draw with the draw on equals MTP verification's with it on,
        /// position for position (the lockstep property).
        @Test func stepAndVerifyDrawTogether() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            try Self.topKFirst {
                let id = CBv2RequestID(77)
                let params = CBv2SamplingParams(temperature: 1, topP: 0.95, topK: 20, seed: 1234)
                let row = CBv2SamplerRow(id: id, params: params, promptTokens: [1, 2, 3])
                let steps = (0 ..< 4).map { Grid.logits(rows: 1, seed: UInt64(990 + $0)) }
                eval(steps)
                let ordinary = Self.sampler(parallel: true, draw: true)
                var drawn: [Int32] = []
                for (i, x) in steps.enumerated() {
                    let t = ordinary.sample(
                        logits: x, params: [params], requestIDs: [id], stepIndex: i,
                        pendingSampledTokens: nil, rowContext: { [row] })
                    eval(t)
                    drawn.append(t.item(Int32.self))
                }
                let window = concatenated(steps.map { $0.reshaped([1, 1, Self.vocab]) }, axis: 1)
                let verified = try #require(
                    Self.sampler(parallel: true, draw: true).mtpVerifySample(
                        logits: window, params: [params], requestIDs: [id], stepBases: [0]))
                eval(verified)
                #expect(verified.asArray(Int32.self) == drawn)
            }
        }

        /// Rows whose kept tokens one thread reads more than `ownedLimit` of
        /// take the scan in the kernel (`special` -2) and keep every token, in
        /// the step draw and verification, beside rows on the owner lists.
        @Test func crowdedRowsTakeTheScanAndKeepEveryToken() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            try Self.topKFirst {
                let crowded = Self.crowdedLogits(rows: 4, crowd: 30, seed: 41)
                let x = concatenated([crowded, Grid.logits(rows: 2, seed: 43)], axis: 0)
                eval(x)
                // Rows 0-3 keep more than 16 of the crowded tokens (top-k 20 of
                // 30, the whole 30-way tie under top-p 0.95, top-k 1,024); rows 4
                // and 5 are ordinary.
                let topKs = [20, 50, 1_024, 20, 20, 50]
                let topPs: [Float] = [1, 0.95, 1, 1, 0.95, 0.9]
                let params = topKs.indices.map { i in
                    CBv2SamplingParams(
                        temperature: [1, 0.7][i % 2], topP: topPs[i], topK: topKs[i],
                        seed: UInt64(600 + i))
                }
                // The routes, straight from the kernel.
                let n = params.count
                // `TopKFirstPlan`'s default reads the process switch (off here),
                // not `topKFirstForTesting`: the path on, explicitly.
                let plan = try #require(
                    LogitsPipelineV2.TopKFirstPlan(
                        topKs: topKs.map { Int32($0) }, sampled: [Bool](repeating: true, count: n),
                        vocabSize: Self.vocab, enabled: true))
                let pipeline = LogitsPipelineV2(vocabSize: Self.vocab)
                let ids = (0 ..< n).map { CBv2RequestID(UInt64(70 + $0)) }
                let rows = (0 ..< n).map {
                    CBv2SamplerRow(id: ids[$0], params: params[$0], promptTokens: [1])
                }
                pipeline.setRows(rows)
                pipeline.topKFirstDraw = true
                let output = pipeline.process(x)
                let candidates = try #require(output.topKFirst)
                #expect(plan.width == 1_024)
                let keys = MLXArray(
                    (0 ..< n).flatMap { r -> [UInt32] in
                        let (a, b) = CBv2TopKFirstDraw.keyWords(UInt64(9 + r))
                        return [a, b]
                    }
                ).reshaped([n, 2])
                let kept = try #require(
                    CBv2TopKFirstDraw.keptList(
                        x: output.sampling, sortedIndices: candidates.sortedIndices,
                        keep: candidates.keep, greedy: nil, keys: keys))
                eval(kept.special)
                #expect(kept.special.asArray(Int32.self) == [-2, -2, -2, -2, -1, -1])
                // The tokens.
                for pattern in [
                    [false, false, false, false, false, false],
                    [false, true, false, false, true, false],
                ] {
                    let mixed = zip(params, pattern).map { p, g in
                        var p = p
                        if g { p.temperature = 0 }
                        return p
                    }
                    let mixedRows = (0 ..< n).map {
                        CBv2SamplerRow(id: ids[$0], params: mixed[$0], promptTokens: [1])
                    }
                    let a = Self.sampler(parallel: false, draw: false).sample(
                        logits: x, params: mixed, requestIDs: ids, stepIndex: 0,
                        pendingSampledTokens: nil, rowContext: { mixedRows })
                    let b = Self.sampler(parallel: true, draw: true).sample(
                        logits: x, params: mixed, requestIDs: ids, stepIndex: 0,
                        pendingSampledTokens: nil, rowContext: { mixedRows })
                    eval(a, b)
                    #expect(a.asArray(Int32.self) == b.asArray(Int32.self), "pattern \(pattern)")
                    let window = x.reshaped([n, 1, Self.vocab])
                    let bases = [Int](repeating: 3, count: n)
                    let expected = Self.verifyOracle(
                        logits: window, params: mixed, ids: ids, stepBases: bases)
                    let vb = try #require(
                        Self.sampler(parallel: true, draw: true).mtpVerifySample(
                            logits: window, params: mixed, requestIDs: ids, stepBases: bases))
                    eval(vb)
                    #expect(vb.asArray(Int32.self) == expected, "verify pattern \(pattern)")
                }
            }
        }

        /// Non-finite rows in a mixed batch: the launch and verification give
        /// MLX's tokens (token 0 where the masked row is NaN or -infinity at
        /// every token).
        @Test func nonFiniteRowsKeepEveryToken() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            try Self.topKFirst {
                let base = (MLXRandom.normal([6, Self.vocab], key: MLXRandom.key(13)) * 4).asType(
                    .float32)
                let edits: [MLXArray] = [
                    Grid.constantRow(0, .nan, at: [17]),
                    Grid.constantRow(0, .infinity, at: [Self.vocab - 1]),
                    Grid.constantRow(-.infinity, -.infinity, at: []),
                    Grid.constantRow(0, 0, at: []),
                    Grid.constantRow(0, .nan, at: [0, 9, Self.vocab - 2]),
                    Grid.constantRow(0, .infinity, at: [4, 40]),
                ]
                let x = base + concatenated(edits, axis: 0)
                eval(x)
                let sampled = CBv2SamplingParams(temperature: 1, topP: 0.95, topK: 20, seed: 3)
                let greedy = CBv2SamplingParams(temperature: 0, topP: 0.95, topK: 20)
                for pattern in [
                    [false, true, false, false, true, true],
                    [false, false, false, false, false, false],
                ] {
                    let params = pattern.map { $0 ? greedy : sampled }
                    let ids = params.indices.map { CBv2RequestID(UInt64(60 + $0)) }
                    let rows = params.indices.map {
                        CBv2SamplerRow(id: ids[$0], params: params[$0], promptTokens: [1])
                    }
                    let a = Self.sampler(parallel: false, draw: false).sample(
                        logits: x, params: params, requestIDs: ids, stepIndex: 0,
                        pendingSampledTokens: nil, rowContext: { rows })
                    let b = Self.sampler(parallel: true, draw: true).sample(
                        logits: x, params: params, requestIDs: ids, stepIndex: 0,
                        pendingSampledTokens: nil, rowContext: { rows })
                    eval(a, b)
                    #expect(a.asArray(Int32.self) == b.asArray(Int32.self), "pattern \(pattern)")
                    let window = x.reshaped([6, 1, Self.vocab])
                    let bases = [Int](repeating: 0, count: 6)
                    let expected = Self.verifyOracle(
                        logits: window, params: params, ids: ids, stepBases: bases)
                    let vb = try #require(
                        Self.sampler(parallel: true, draw: true).mtpVerifySample(
                            logits: window, params: params, requestIDs: ids, stepBases: bases))
                    eval(vb)
                    #expect(vb.asArray(Int32.self) == expected, "verify pattern \(pattern)")
                }
            }
        }

        /// A batch with a full-sort sampled row (top-p only, or a top-k above
        /// the top-k-first limit) keeps the masked row; so does the top-k-first
        /// path being off, and a vocabulary the draw was not checked at.
        @Test func otherBatchesKeepTheMaskedRow() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let params = [
                CBv2SamplingParams(temperature: 1, topP: 0.95, topK: 20, seed: 70),
                CBv2SamplingParams(temperature: 1, topP: 0.95, seed: 71),
                CBv2SamplingParams(temperature: 0.7, topP: 1, topK: 2_000, seed: 72),
            ]
            let logits = (0 ..< 2).map { Grid.logits(rows: 3, seed: UInt64(880 + $0)) }
            eval(logits)
            Self.topKFirst {
                let a = Grid.draws(
                    Self.sampler(parallel: false, draw: false), logits: logits, params: params)
                let b = Grid.draws(
                    Self.sampler(parallel: true, draw: true), logits: logits, params: params)
                #expect(a.tokens == b.tokens)
            }
            LogitsPipelineV2.$topKFirstForTesting.withValue(false) {
                let sampledOnly = [params[0], params[0]]
                let a = Grid.draws(
                    Self.sampler(parallel: false, draw: false), logits: logits.map { $0[0 ..< 2] },
                    params: sampledOnly)
                let b = Grid.draws(
                    Self.sampler(parallel: true, draw: true), logits: logits.map { $0[0 ..< 2] },
                    params: sampledOnly)
                #expect(a.tokens == b.tokens)
            }
            // A 3,000-wide vocabulary: never checked, so the masked row.
            Self.topKFirst {
                let vocab = 3_000
                let ids = [CBv2RequestID(1), CBv2RequestID(2)]
                let small = [
                    CBv2SamplingParams(temperature: 1, topP: 0.9, topK: 20, seed: 5),
                    CBv2SamplingParams(temperature: 0.7, topP: 0.5, topK: 50, seed: 6),
                ]
                let rows = zip(ids, small).map {
                    CBv2SamplerRow(id: $0, params: $1, promptTokens: [1])
                }
                let x = (MLXRandom.normal([2, vocab], key: MLXRandom.key(9)) * 3).asType(.bfloat16)
                    .asType(.float32)
                eval(x)
                let a = Self.sampler(parallel: false, draw: false).sample(
                    logits: x, params: small, requestIDs: ids, stepIndex: 0,
                    pendingSampledTokens: nil, rowContext: { rows })
                let b = Self.sampler(parallel: true, draw: true).sample(
                    logits: x, params: small, requestIDs: ids, stepIndex: 0,
                    pendingSampledTokens: nil, rowContext: { rows })
                eval(a, b)
                #expect(a.asArray(Int32.self) == b.asArray(Int32.self))
            }
        }

        @Test func theSwitchAndTheCapability() {
            typealias S = Qwen4ExpTopKFirstDraw
            #expect(S.environmentKey == "DARKBLOOM_QWEN4_TOPK_FIRST_DRAW")
            #expect(S.applies(modelType: "qwen4_moe_text", override: nil))
            #expect(!S.applies(modelType: "qwen4_exp_text", override: nil))
            #expect(S.applies(modelType: "qwen4_exp_text", override: true))
            #expect(!S.applies(modelType: "qwen4_moe_text", override: false))
            #expect(!S.applies(modelType: nil, override: nil))
            #expect(CBv2ModelCapabilities.attentionOnly.topKFirstDrawVocabulary == 0)
            #expect(CBv2ModelCapabilities.initialRecurrentTarget.topKFirstDrawVocabulary == 0)
            #expect(!CBv2DefaultSampler().topKFirstDraw)
            #expect(LogitsPipelineV2.topKFirstForTesting == nil)
            guard S.overrideInProcess == nil else { return }
            var moe = Qwen4ExpTextConfiguration()
            moe.modelType = "qwen4_moe_text"
            #expect(moe.cbv2Capabilities.topKFirstDrawVocabulary == moe.vocabularySize)
            var flash = Qwen4ExpTextConfiguration()
            flash.modelType = "qwen4_exp_text"
            #expect(flash.cbv2Capabilities.topKFirstDrawVocabulary == 0)
        }
    }
}
