import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// `Qwen4ExpGreedyPick` (`qwen4_moe`, `DARKBLOOM_QWEN4_GREEDY_PICK`): the
    /// greedy token and non-finite flag of each row must equal MLX's
    /// `argMax(logits.asType(.float32))` and `CBv2NonFiniteLogits.flags`,
    /// including ties (lower index), NaN (beats every number, lower index
    /// between NaNs), +/-infinity, all-equal and all -infinity rows, -0 / +0
    /// ties and maxima at the first pass's chunk boundaries.
    @Suite(.serialized)
    struct Qwen4ExpGreedyPickTests {

        struct SplitMix: RandomNumberGenerator {
            var state: UInt64
            mutating func next() -> UInt64 {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                return z ^ (z >> 31)
            }
        }

        /// Named rows of `vocab` values.
        static func rows(vocab: Int, rng: inout SplitMix) -> [(String, [Float])] {
            func random(_ scale: Float = 4) -> [Float] {
                (0 ..< vocab).map { _ in Float.random(in: -1 ... 1, using: &rng) * scale }
            }
            func at(_ values: [Float], _ edits: [(Int, Float)]) -> [Float] {
                var row = values
                for (index, value) in edits where index < vocab { row[index] = value }
                return row
            }
            let chunk = Qwen4ExpGreedyPick.chunk
            let last = vocab - 1
            var rows: [(String, [Float])] = [
                ("random", random()),
                (
                    "small ints (ties)",
                    (0 ..< vocab).map { _ in Float(Int.random(in: 0 ..< 4, using: &rng)) }
                ),
                ("all zero", [Float](repeating: 0, count: vocab)),
                ("all -inf", [Float](repeating: -.infinity, count: vocab)),
                ("max first", at(random(), [(0, 100)])),
                ("max last", at(random(), [(last, 100)])),
                (
                    "tie across chunks",
                    at(random(), [(chunk + 5, 50), (chunk - 1, 50), (2 * chunk, 50)])
                ),
                ("tie at chunk edge", at(random(), [(chunk, 50), (chunk - 1, 50)])),
                ("nan after max", at(random(), [(1, 100), (last, .nan)])),
                (
                    "two nans",
                    at(random(), [(min(last, 3 * chunk + 1), .nan), (min(last, chunk + 2), .nan)])
                ),
                ("nan first", at(random(), [(0, .nan)])),
                (
                    "+inf twice",
                    at(random(), [(min(last, 7), .infinity), (min(last, 2), .infinity)])
                ),
                (
                    "-inf with one finite",
                    at([Float](repeating: -.infinity, count: vocab), [(last / 2, -5)])
                ),
                ("-inf and nan", at([Float](repeating: -.infinity, count: vocab), [(last, .nan)])),
                (
                    "lowest finite",
                    at(
                        [Float](repeating: -.infinity, count: vocab),
                        [
                            (last / 3, -Float.greatestFiniteMagnitude),
                            (last, -Float.greatestFiniteMagnitude),
                        ])
                ),
            ]
            // -0 before +0 and +0 before -0, every other value negative.
            let negative = (0 ..< vocab).map { _ in -Float.random(in: 1 ... 5, using: &rng) }
            rows.append(("-0 then +0", at(negative, [(min(last, 5), -0.0), (last, 0.0)])))
            rows.append(("+0 then -0", at(negative, [(min(last, 5), 0.0), (last, -0.0)])))
            return rows
        }

        @Test(arguments: [1, 31, 8_192, 8_193, 248_320])
        func pickMatchesMLXArgmaxAndFlags(_ vocab: Int) throws {
            var rng = SplitMix(state: UInt64(8_800 + vocab))
            var mismatches = 0
            let named = Self.rows(vocab: vocab, rng: &rng)
            for dtype in [DType.bfloat16, .float16, .float32] {
                // Each row alone, then all of them as one batch.
                var batches: [(String, [[Float]])] = named.map { ($0.0, [$0.1]) }
                batches.append(("batch", named.map(\.1)))
                for (name, values) in batches {
                    let logits = MLXArray(values.flatMap { $0 }, [values.count, vocab]).asType(
                        dtype)
                    let picked = try #require(Qwen4ExpGreedyPick.pick(logits))
                    let tokens = argMax(logits.asType(.float32), axis: -1).asType(.int32)
                    let flags = CBv2NonFiniteLogits.flags(logits)
                    eval(picked.tokens, picked.nonFinite, tokens, flags)
                    if picked.tokens.asArray(Int32.self) != tokens.asArray(Int32.self)
                        || picked.nonFinite.asArray(Int32.self) != flags.asArray(Int32.self)
                    {
                        mismatches += 1
                        Issue.record(
                            "vocab \(vocab) \(dtype) \(name): tokens \(picked.tokens.asArray(Int32.self)) vs \(tokens.asArray(Int32.self)), flags \(picked.nonFinite.asArray(Int32.self)) vs \(flags.asArray(Int32.self))"
                        )
                    }
                }
            }
            Memory.clearCache()
            #expect(mismatches == 0)
        }

        /// The seam: only an all-greedy offer for exactly these `[B, 1, vocab]`
        /// logits is fulfilled, with the sampler's tokens and the engine's flags.
        @Test
        func fulfillsOnlyAllGreedyOffers() throws {
            let vocab = 20_000
            var rng = SplitMix(state: 9_100)
            let values = (0 ..< 2 * vocab).map { _ in Float.random(in: -3 ... 3, using: &rng) }
            var edited = values
            edited[vocab + 77] = .nan
            let logits = MLXArray(edited, [2, 1, vocab]).asType(.bfloat16)

            let greedy = CBv2CertifiedTokenRequest(
                vocabularySize: vocab, greedy: [true, true], temperature: nil, noise: nil)
            let placeholder = try #require(Qwen4ExpGreedyPick.fulfill(greedy, logits: logits))
            #expect(placeholder.shape == [2, 1, 1])
            let flat = logits.reshaped([2, vocab])
            let tokens = argMax(flat.asType(.float32), axis: -1).asType(.int32)
            let flags = CBv2NonFiniteLogits.flags(flat)
            let got = try #require(greedy.tokens)
            let gotFlags = try #require(greedy.nonFinite)
            #expect(got.asArray(Int32.self) == tokens.asArray(Int32.self))
            #expect(gotFlags.asArray(Int32.self) == flags.asArray(Int32.self))
            #expect(gotFlags.asArray(Int32.self) == [0, 1])
            // Fulfilled once only.
            #expect(Qwen4ExpKernelSupport.isNil(Qwen4ExpGreedyPick.fulfill(greedy, logits: logits)))

            let mixed = CBv2CertifiedTokenRequest(
                vocabularySize: vocab, greedy: [true, false],
                temperature: MLXArray([Float(1), 0.7]).reshaped([2, 1]),
                noise: MLXArray.ones([2, vocab]))
            #expect(Qwen4ExpKernelSupport.isNil(Qwen4ExpGreedyPick.fulfill(mixed, logits: logits)))
            #expect(!mixed.isFulfilled)
            let wrongRows = CBv2CertifiedTokenRequest(
                vocabularySize: vocab, greedy: [true], temperature: nil, noise: nil)
            #expect(
                Qwen4ExpKernelSupport.isNil(Qwen4ExpGreedyPick.fulfill(wrongRows, logits: logits)))
            let wrongVocab = CBv2CertifiedTokenRequest(
                vocabularySize: vocab + 1, greedy: [true, true], temperature: nil, noise: nil)
            #expect(
                Qwen4ExpKernelSupport.isNil(Qwen4ExpGreedyPick.fulfill(wrongVocab, logits: logits)))
            let window = CBv2CertifiedTokenRequest(
                vocabularySize: vocab, greedy: [true], temperature: nil, noise: nil)
            #expect(
                Qwen4ExpKernelSupport.isNil(
                    Qwen4ExpGreedyPick.fulfill(window, logits: logits.reshaped([1, 2, vocab]))))
            #expect(Qwen4ExpKernelSupport.isNil(Qwen4ExpGreedyPick.fulfill(nil, logits: logits)))
        }

        @Test
        func switchAndModelGate() {
            let key = Qwen4ExpGreedyPick.environmentKey
            #expect(key == "DARKBLOOM_QWEN4_GREEDY_PICK")
            #expect(Qwen4ExpGreedyPick.enabled(environment: [:]))
            for off in ["0", "false", "no", "off", " OFF "] {
                #expect(!Qwen4ExpGreedyPick.enabled(environment: [key: off]), "\(off)")
            }
            #expect(Qwen4ExpGreedyPick.applies(modelType: "qwen4_moe", enabled: true))
            #expect(!Qwen4ExpGreedyPick.applies(modelType: "qwen4_moe", enabled: false))
            for modelType in ["qwen4_exp", "qwen4_exp_text", "qwen3_5_moe"] {
                #expect(!Qwen4ExpGreedyPick.applies(modelType: modelType, enabled: true))
            }
            #expect(!Qwen4ExpGreedyPick.applies(modelType: nil, enabled: true))
        }
    }
}
