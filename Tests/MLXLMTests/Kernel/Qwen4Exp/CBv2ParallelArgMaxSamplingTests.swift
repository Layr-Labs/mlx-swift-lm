import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// `CBv2ModelCapabilities.parallelArgMaxSampling` (`DARKBLOOM_QWEN4_SAMPLER_FUSED`):
    /// the default sampler's step draws, MTP verify windows and the decode
    /// non-finite flags give the same tokens, logprobs and flags with the
    /// parallel argmax as with MLX's ops, over the 248,320-wide vocabulary.
    ///
    /// Covered: every temperature / top-p / top-k / min-p combination below,
    /// with logit bias, repetition / presence / frequency penalties, logprobs,
    /// greedy rows beside sampled ones, batches without greedy rows, bf16 ties
    /// at the top, -infinity masks, NaN and +/-infinity rows, and flat rows
    /// whose top-p boundary falls deep in the tail.
    @Suite(.serialized)
    struct CBv2ParallelArgMaxSamplingTests {
        static let vocab = 248_320

        /// A `[1, vocab]` row: `fill` everywhere but `value` at `indices`.
        static func constantRow(_ fill: Float, _ value: Float, at indices: [Int]) -> MLXArray {
            var row = [Float](repeating: fill, count: vocab)
            for i in indices { row[i] = value }
            return MLXArray(row).reshaped([1, vocab])
        }

        /// `rows` logits rows: random bf16 values (so equal values occur),
        /// rows whose top values tie, a flat row, a row with masked tokens.
        static func logits(rows: Int, seed: UInt64) -> MLXArray {
            var out: [MLXArray] = []
            for r in 0 ..< rows {
                let key = MLXRandom.key(seed &* 31 &+ UInt64(r))
                switch r % 4 {
                case 0:
                    out.append((MLXRandom.normal([1, vocab], key: key) * 4).asType(.bfloat16))
                case 1:
                    // Ties at the top: the largest value repeated at many indices.
                    let x = (MLXRandom.normal([1, vocab], key: key) * 2).asType(.float32)
                    let ties = constantRow(
                        -.infinity, 12, at: Array(stride(from: 3, to: vocab, by: 9_973)))
                    out.append(maximum(x, ties).asType(.bfloat16))
                case 2:
                    // Flat: the top-p boundary lies deep in the tail.
                    out.append((MLXRandom.normal([1, vocab], key: key) * 0.05).asType(.bfloat16))
                default:
                    // Masked tokens (-infinity), as a grammar or the reserved ids leave them.
                    let x = (MLXRandom.normal([1, vocab], key: key) * 3).asType(.float32)
                    let mask = constantRow(0, 1, at: Array(0 ..< 200)) .> 0
                    out.append(which(mask, MLXArray(-Float.infinity), x).asType(.bfloat16))
                }
            }
            return concatenated(out, axis: 0).asType(.float32)
        }

        static func params(_ configuration: Int, row: Int) -> CBv2SamplingParams {
            let temperatures: [Float] = [0.3, 0.7, 1, 1.5, 0]
            let topPs: [Float] = [0.5, 0.95, 1, 0]
            let topKs = [0, 1, 20, 50]
            let i = configuration + row
            var p = CBv2SamplingParams(
                temperature: temperatures[i % temperatures.count],
                topP: topPs[(i / 5) % topPs.count],
                topK: topKs[(i / 3) % topKs.count],
                minP: i % 7 == 3 ? 0.05 : 0,
                seed: UInt64(1_000 + i))
            if i % 6 == 1 { p.logitBias = [5: 3.5, 77: -2, 40_000: 1.25] }
            if i % 6 == 2 { p.repetitionPenalty = 1.15 }
            if i % 6 == 4 {
                p.frequencyPenalty = 0.4
                p.presencePenalty = 0.3
            }
            if i % 5 == 2 { p.topLogprobs = 5 }
            return p
        }

        static func draws(
            _ sampler: CBv2DefaultSampler, logits: [MLXArray], params: [CBv2SamplingParams]
        ) -> (tokens: [[Int32]], logprobs: [[Float]]) {
            let ids = params.indices.map { CBv2RequestID(UInt64(500 + $0)) }
            let rows = params.indices.map { r in
                CBv2SamplerRow(id: ids[r], params: params[r], promptTokens: [1, 2, 3, 4])
            }
            var tokens: [[Int32]] = []
            var logprobs: [[Float]] = []
            for (step, x) in logits.enumerated() {
                let t = sampler.sample(
                    logits: x, params: params, requestIDs: ids, stepIndex: step,
                    pendingSampledTokens: nil, rowContext: { rows })
                eval(t)
                tokens.append(t.asArray(Int32.self))
                if let lp = sampler.takeStepLogprobs() {
                    eval(lp.evalTargets)
                    logprobs.append(
                        lp.gathered.chosen.asArray(Float.self)
                            + lp.gathered.topValues.asArray(Float.self)
                            + lp.gathered.topIndices.asType(.float32).asArray(Float.self))
                }
            }
            return (tokens, logprobs)
        }

        @Test func stepDrawsKeepEveryToken() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            for configuration in 0 ..< 12 {
                let rows = [1, 3, 5, 8][configuration % 4]
                var params = (0 ..< rows).map { Self.params(configuration, row: $0) }
                // Every other batch has no greedy row (no greedy mask then).
                if configuration % 2 == 0 {
                    params = params.map {
                        var p = $0
                        if p.temperature == 0 { p.temperature = 0.8 }
                        return p
                    }
                }
                let logits = (0 ..< 3).map {
                    Self.logits(rows: rows, seed: UInt64(configuration * 10 + $0))
                }
                eval(logits)
                let base = Self.draws(
                    CBv2DefaultSampler(fallbackSeed: 42), logits: logits, params: params)
                let fused = CBv2DefaultSampler(fallbackSeed: 42)
                fused.enableParallelArgMax()
                #expect(fused.parallelArgMax)
                let parallel = Self.draws(fused, logits: logits, params: params)
                #expect(parallel.tokens == base.tokens, "configuration \(configuration)")
                #expect(
                    parallel.logprobs == base.logprobs, "configuration \(configuration) logprobs")
            }
        }

        @Test func verifyWindowsKeepEveryToken() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            for configuration in 0 ..< 8 {
                let rows = [1, 2, 4][configuration % 3]
                let window = 4
                let params = (0 ..< rows).map { r -> CBv2SamplingParams in
                    // Verify pre-sampling takes bias and stateless filters.
                    var p = Self.params(configuration, row: r)
                    p.repetitionPenalty = 1
                    p.frequencyPenalty = 0
                    p.presencePenalty = 0
                    p.topLogprobs = 0
                    return p
                }
                let ids = (0 ..< rows).map { CBv2RequestID(UInt64(900 + $0)) }
                let logits = Self.logits(rows: rows * window, seed: UInt64(700 + configuration))
                    .reshaped([rows, window, Self.vocab])
                eval(logits)
                let base = CBv2DefaultSampler(fallbackSeed: 7)
                let fused = CBv2DefaultSampler(fallbackSeed: 7)
                fused.enableParallelArgMax()
                let a = try #require(
                    base.mtpVerifySample(
                        logits: logits, params: params, requestIDs: ids,
                        stepBases: (0 ..< rows).map { 3 * $0 }))
                let b = try #require(
                    fused.mtpVerifySample(
                        logits: logits, params: params, requestIDs: ids,
                        stepBases: (0 ..< rows).map { 3 * $0 }))
                eval(a, b)
                #expect(
                    a.asArray(Int32.self) == b.asArray(Int32.self), "configuration \(configuration)"
                )
                // All greedy: the early argmax walk.
                let greedy = params.map {
                    var p = $0
                    p.temperature = 0
                    return p
                }
                let ga = try #require(
                    base.mtpVerifySample(
                        logits: logits, params: greedy, requestIDs: ids,
                        stepBases: [Int](repeating: 0, count: rows)))
                let gb = try #require(
                    fused.mtpVerifySample(
                        logits: logits, params: greedy, requestIDs: ids,
                        stepBases: [Int](repeating: 0, count: rows)))
                eval(ga, gb)
                #expect(ga.asArray(Int32.self) == gb.asArray(Int32.self))
            }
        }

        /// The identity `EngineLoopV2.stepNonFiniteFlags` relies on: the pick's
        /// flags on the `[rows, vocab]` view equal `CBv2NonFiniteLogits.flags`,
        /// for decode rows and for verify windows (`keptAxes: 2`).
        @Test func nonFiniteFlagsMatch() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            let base = (MLXRandom.normal([6, Self.vocab], key: MLXRandom.key(3)) * 4).asType(
                .float32)
            let edits: [MLXArray] = [
                Self.constantRow(0, 0, at: []),
                Self.constantRow(0, .nan, at: [17]),
                Self.constantRow(0, .infinity, at: [Self.vocab - 1]),
                Self.constantRow(0, -.infinity, at: [8_192]),
                Self.constantRow(-.infinity, -.infinity, at: []),
                Self.constantRow(0, .nan, at: [0, 9, Self.vocab - 2]),
            ]
            // Row 4 is all -infinity; the others add their edits.
            let x = (base + concatenated(edits, axis: 0)).asType(.bfloat16)
            for logits in [x, x.asType(.float32)] {
                let picked = try #require(CBv2ParallelArgMax.pick(logits))
                let expected = CBv2NonFiniteLogits.flags(logits)
                eval(picked.nonFinite, expected)
                #expect(picked.nonFinite.asArray(Int32.self) == expected.asArray(Int32.self))
                #expect(picked.nonFinite.dtype == expected.dtype)
                let window = logits.reshaped([2, 3, Self.vocab])
                let pickedWindow = try #require(
                    CBv2ParallelArgMax.pick(window.reshaped([6, Self.vocab])))
                let expectedWindow = CBv2NonFiniteLogits.flags(window, keptAxes: 2)
                eval(pickedWindow.nonFinite, expectedWindow)
                #expect(
                    pickedWindow.nonFinite.reshaped([2, 3]).asArray(Int32.self)
                        == expectedWindow.asArray(Int32.self))
            }
        }

        @Test func theSwitchAndTheCapability() {
            typealias S = Qwen4ExpSamplerFused
            #expect(S.environmentKey == "DARKBLOOM_QWEN4_SAMPLER_FUSED")
            #expect(S.parse(nil) == nil)
            for on in ["1", "true", "YES", " on "] { #expect(S.parse(on) == true, "\(on)") }
            for off in ["0", "false", "No", "off"] { #expect(S.parse(off) == false, "\(off)") }
            #expect(S.parse("maybe") == nil)
            #expect(S.applies(modelType: "qwen4_moe_text", override: nil))
            #expect(S.applies(modelType: "qwen4_moe", override: nil))
            #expect(!S.applies(modelType: "qwen4_exp_text", override: nil))
            #expect(S.applies(modelType: "qwen4_exp_text", override: true))
            #expect(!S.applies(modelType: "qwen4_moe_text", override: false))
            #expect(!S.applies(modelType: nil, override: nil))
            #expect(!CBv2ModelCapabilities.attentionOnly.parallelArgMaxSampling)
            #expect(!CBv2ModelCapabilities.initialRecurrentTarget.parallelArgMaxSampling)
            #expect(!CBv2DefaultSampler().parallelArgMax)
            guard S.overrideInProcess == nil else { return }
            var moe = Qwen4ExpTextConfiguration()
            moe.modelType = "qwen4_moe_text"
            #expect(moe.cbv2Capabilities.parallelArgMaxSampling)
            var flash = Qwen4ExpTextConfiguration()
            flash.modelType = "qwen4_exp_text"
            #expect(!flash.cbv2Capabilities.parallelArgMaxSampling)
        }
    }
}
