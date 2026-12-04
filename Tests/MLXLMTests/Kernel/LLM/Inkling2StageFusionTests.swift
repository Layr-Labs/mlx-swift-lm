import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

/// The stage kernels give the bits of the chains and of the plain graphs: the
/// short convolution with each tail (FP32 value, added to the layer input,
/// residual add and cast), chunks shorter than the kernel, strided inputs and
/// carried states; a message gate's products with their tail; and a forward of
/// a random model, one-shot and in chunks.
extension KernelTests {
    @Suite
    struct Inkling2StageFusionTests {
        typealias ConvState = Inkling2ProjectionFusionTests.ConvState

        static func bitsEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
            Inkling2ProjectionFusionTests.bitsEqual(a, b)
        }

        static func fused<R>(_ on: Bool, _ body: () throws -> R) rethrows -> R {
            try Inkling2StageFusion.$override.withValue(on) { try body() }
        }

        /// `[b, l, c]` of `dtype` with a zero row and a large one; `layout` 1
        /// takes the rows from inside a wider buffer, 2 every second element.
        static func values(
            _ b: Int, _ l: Int, _ c: Int, dtype: DType, layout: Int, sigma: Float, seed: UInt64
        ) -> MLXArray {
            let width = layout == 1 ? c + 40 : (layout == 2 ? 2 * c : c)
            var x = MLXRandom.normal([b, l, width], key: MLXRandom.key(seed)) * sigma
            x[0, 0] = MLXArray.zeros([width])
            x[0, l - 1] = x[0, l - 1] * 50
            x = x.asType(dtype)
            eval(x)
            switch layout {
            case 1: return x[0..., 0..., 24 ..< 24 + c]
            case 2: return x[0..., 0..., .stride(from: 0, by: 2)]
            default: return x
            }
        }

        static func module(channels: Int, dtype: DType, seed: UInt64) throws
            -> Inkling2ShortConvolution
        {
            let module = Inkling2ShortConvolution(channels: channels, kernel: 4)
            let weight = (MLXRandom.normal([channels, 1, 4], key: MLXRandom.key(seed)) * 0.5)
                .asType(dtype)
            try module.update(
                parameters: ModuleParameters.unflattened([("weight", weight)]), verify: [.all])
            return module
        }

        /// The layer's chain: the module, then the tail's casts and add.
        static func reference(
            _ module: Inkling2ShortConvolution, _ x: MLXArray, previous: MLXArray?,
            tail: Inkling2StageFusion.Tail, compiled: Bool
        ) -> (MLXArray, MLXArray) {
            Inkling2Fused.$override.withValue(compiled) {
                let (y, next) = module(x, state: previous)
                switch tail {
                case .widened:
                    return (y.asType(.float32), next)
                case .added(let other):
                    return (other.asType(.float32) + y.asType(.float32), next)
                case .residual(let residual, let dtype):
                    return ((residual + y.asType(.float32)).asType(dtype), next)
                }
            }
        }

        @Test(arguments: [0, 1, 2])
        func convolutionsMatchTheChains(tailKind: Int) throws {
            for dtype in [DType.bfloat16, .float32] {
                for channels in [2304, 70] {
                    let module = try Self.module(channels: channels, dtype: dtype, seed: 11)
                    for (b, l) in [(1, 1), (1, 2), (1, 3), (1, 4), (1, 37), (2, 9), (1, 300)] {
                        for layout in 0 ..< 3 {
                            for carried in [false, true] {
                                let seed = UInt64(b * 1000 + l * 10 + layout)
                                let x = Self.values(
                                    b, l, channels, dtype: dtype, layout: layout, sigma: 1.2,
                                    seed: seed)
                                let tail: Inkling2StageFusion.Tail =
                                    switch tailKind {
                                    case 0: .widened
                                    case 1:
                                        .added(
                                            Self.values(
                                                b, l, channels, dtype: dtype, layout: layout,
                                                sigma: 2, seed: seed + 1))
                                    default:
                                        .residual(
                                            Self.values(
                                                b, l, channels, dtype: .float32, layout: layout,
                                                sigma: 3, seed: seed + 2), dtype)
                                    }
                                let previous: MLXArray? =
                                    carried
                                    ? Self.values(
                                        b, 3, channels, dtype: dtype, layout: 1, sigma: 1,
                                        seed: seed + 3)
                                    : nil
                                let state = ConvState()
                                if let previous { state.states[5 * 4 + 3] = previous }
                                let got = try #require(
                                    Self.fused(true) {
                                        Inkling2StageFusion.convolution(
                                            module, x, tail: tail, slot: 5, kind: .postMLP,
                                            state: state)
                                    })
                                let label =
                                    "tail \(tailKind) \(dtype) c\(channels) b\(b) l\(l) layout \(layout) carried \(carried)"
                                for compiled in [true, false] {
                                    let (y, next) = Self.reference(
                                        module, x, previous: previous, tail: tail,
                                        compiled: compiled)
                                    #expect(Self.bitsEqual(got.output, y), "\(compiled) \(label)")
                                    #expect(
                                        Self.bitsEqual(got.next, next), "next \(compiled) \(label)")
                                    #expect(
                                        Self.bitsEqual(state.states[23]!, next),
                                        "stored \(compiled) \(label)")
                                }
                                #expect(state.inputs[23]! === x, "input \(label)")
                            }
                        }
                    }
                }
            }
        }

        /// Switched off, with the plain graphs, or with a state of another
        /// dtype: the chains run and nothing is stored.
        @Test func uncoveredCallsReturnNil() throws {
            let module = try Self.module(channels: 64, dtype: .bfloat16, seed: 3)
            let x = Self.values(1, 5, 64, dtype: .bfloat16, layout: 0, sigma: 1, seed: 4)
            func call(_ state: ConvState) -> Bool {
                Inkling2StageFusion.convolution(
                    module, x, tail: .widened, slot: 0, kind: .postAttention, state: state) != nil
            }
            #expect(Self.fused(true) { call(ConvState()) })
            let off = ConvState()
            #expect(!Self.fused(false) { call(off) })
            #expect(off.states.isEmpty)
            #expect(
                !Inkling2Fused.$override.withValue(false) { Self.fused(true) { call(ConvState()) } }
            )
            let other = ConvState()
            other.states[2] = MLXArray.zeros([1, 3, 64], dtype: .float32)
            #expect(!Self.fused(true) { call(other) })
        }

        static func gate(hidden: Int, rank: Int, dtype: DType, seed: UInt64) throws
            -> Inkling2MessageGate
        {
            let gate = Inkling2MessageGate(hidden: hidden, rank: rank)
            let parameters: [(String, MLXArray)] = [
                (
                    "down_weight",
                    (MLXRandom.normal([rank, 2 * hidden], key: MLXRandom.key(seed)) * 0.1)
                        .asType(dtype)
                ),
                (
                    "forget_weight",
                    MLXRandom.normal([hidden, rank], key: MLXRandom.key(seed + 1)) * 0.6
                ),
                (
                    "gain_weight",
                    MLXRandom.normal([hidden, rank], key: MLXRandom.key(seed + 2)) * 0.6
                ),
            ]
            try gate.update(parameters: ModuleParameters.unflattened(parameters), verify: [.all])
            gate.prepareFusedGates()
            return gate
        }

        /// The module with the stage kernel against the product and the
        /// compiled tail, and against the plain graph of the tail.
        @Test(arguments: [(96, 8), (2304, 64)])
        func messageGatesMatchTheChains(hidden: Int, rank: Int) throws {
            for dtype in [DType.bfloat16, .float32] {
                let gate = try Self.gate(hidden: hidden, rank: rank, dtype: dtype, seed: 21)
                #expect(gate.hasFusedGates)
                for (b, l) in [(1, 1), (1, 7), (1, 65), (2, 9), (1, 300)] {
                    let seed = UInt64(b * 100 + l)
                    // Scales from the linear part of tanh to saturation.
                    let h = Self.values(
                        b, l, hidden, dtype: .float32, layout: 0, sigma: 3, seed: seed)
                    let m = Self.values(
                        b, l, hidden, dtype: .float32, layout: 1, sigma: 3, seed: seed + 1)
                    let on = Self.fused(true) { gate(h, message: m) }
                    let off = Self.fused(false) { gate(h, message: m) }
                    let label = "\(hidden)x\(rank) \(dtype) b\(b) l\(l)"
                    #expect(on.shape == h.shape && on.dtype == .float32)
                    #expect(Self.bitsEqual(on, off), "\(label)")
                }
            }
        }

        /// The kernel itself, on `g` values chosen to reach the tails of tanh.
        @Test func messageGateKernelMatchesProductAndTail() throws {
            let (hidden, rank, rows) = (160, 16, 77)
            let fused = MLXRandom.normal([2 * hidden, rank], key: MLXRandom.key(31)) * 0.5
            let h = Self.values(1, rows, hidden, dtype: .float32, layout: 0, sigma: 2, seed: 32)
            let m = Self.values(1, rows, hidden, dtype: .float32, layout: 0, sigma: 2, seed: 33)
            for scale: Float in [0.01, 1, 30] {
                var g = MLXRandom.normal([1, rows, rank], key: MLXRandom.key(34)) * scale
                g[0, 0] = MLXArray.zeros([rank])
                eval(g, fused)
                let got = try #require(
                    Self.fused(true) {
                        Inkling2StageFusion.messageGate(g, fused: fused, h: h, m: m)
                    })
                let both = Inkling2RowExact.fp32Rows(g, fused)
                let (f, gain) = (both[.ellipsis, ..<hidden], both[.ellipsis, hidden...])
                #expect(
                    Self.bitsEqual(got, Inkling2Fused.messageGateTail(h, m, f: f, g: gain)),
                    "compiled, scale \(scale)")
                #expect(
                    Self.bitsEqual(got, (1 - tanh(f)) * h + tanh(gain) * m),
                    "plain, scale \(scale)")
            }
            // Row-exact steps take other products: not covered.
            let g = MLXRandom.normal([1, rows, rank], key: MLXRandom.key(35))
            let rowExact = Inkling2RowExact.$active.withValue(true) {
                Self.fused(true) { Inkling2StageFusion.messageGate(g, fused: fused, h: h, m: m) }
            }
            #expect(rowExact == nil)
        }

        /// A random looped model: the whole forward, one-shot and in chunks
        /// (some shorter than the convolution kernel) through carried states,
        /// has the same bits with the stage kernels as with the chains.
        @Test(arguments: [DType.float32, .bfloat16])
        func forwardsMatchBitForBit(dtype: DType) throws {
            let model = try Inkling2ModelTests.makeModel(seed: 41)
            if dtype != .float32 {
                model.update(
                    parameters: ModuleParameters.unflattened(
                        model.parameters().flattened().map {
                            (
                                $0.0,
                                $0.1.dtype == .float32 && !Inkling2Checkpoint.keepsFP32($0.0)
                                    ? $0.1.asType(dtype) : $0.1
                            )
                        }))
            }
            try model.prepare()
            let tokens = Inkling2ModelTests.tokens(9, count: 61)

            func visits(_ on: Bool) -> (MLXArray, [MLXArray]) {
                var outputs: [MLXArray] = []
                let logits = Self.fused(on) {
                    model.forwardNoCache(tokens) { _, output in outputs.append(output) }.logits
                }
                return (logits, outputs)
            }
            let (plain, plainVisits) = visits(false)
            let (fused, fusedVisits) = visits(true)
            #expect(Self.bitsEqual(plain, fused))
            #expect(plainVisits.count == fusedVisits.count)
            for (i, (a, b)) in zip(plainVisits, fusedVisits).enumerated() {
                #expect(Self.bitsEqual(a, b), "visit \(i)")
            }

            func chunked(_ on: Bool, _ lengths: [Int]) -> (MLXArray, [Int: MLXArray]) {
                let state = Inkling2ModelTests.IncrementalState()
                var pieces: [MLXArray] = []
                for length in lengths {
                    state.begin(length)
                    pieces.append(
                        Self.fused(on) {
                            model.forward(
                                tokens[0..., state.offset ..< state.offset + length], state: state
                            ).logits
                        })
                    state.end(length)
                }
                let logits = concatenated(pieces, axis: 1)
                eval([logits] + Array(state.conv.values))
                return (logits, state.conv)
            }
            for lengths in [[29, 32], [1, 2, 3, 1, 54], [60, 1]] {
                let (a, aStates) = chunked(false, lengths)
                let (b, bStates) = chunked(true, lengths)
                #expect(Self.bitsEqual(a, b), "chunks \(lengths)")
                #expect(aStates.count == bStates.count)
                for (key, value) in aStates {
                    #expect(Self.bitsEqual(value, bStates[key]!), "state \(key) chunks \(lengths)")
                }
            }
        }

        /// Fused prefill `convolveAndMix` matches `Inkling2StageFusion.convolution`
        /// followed by `Inkling2ResidualMix.mix` bit-for-bit on `mlpIn`, `residual`,
        /// and carried `.postAttention` state across boundary flags, block counts,
        /// widths (`128`, `2304`), and sequence lengths; plus full-model parity.
        @Test func postAttentionConvolveAndMixIsBitExact() throws {
            for h in [128, 2304] {
                let conv = try Self.module(channels: h, dtype: .bfloat16, seed: UInt64(h + 11))
                let query = MLXRandom.normal([h], key: MLXRandom.key(UInt64(h + 12)))
                eval(conv, query)

                for blockCount in [0, 1, 4] {
                    for boundary in [false, true] {
                        for (b, l) in [(1, 1), (1, 17), (2, 13)] {
                            if h == 2304 && (blockCount == 1 || l == 17) { continue }
                            let seed = UInt64(
                                h * 1000 + blockCount * 100 + l * 10 + (boundary ? 1 : 0))
                            let attended = Self.values(
                                b, l, h, dtype: .bfloat16, layout: 1, sigma: 1.1, seed: seed)
                            let hidden = Self.values(
                                b, l, h, dtype: .bfloat16, layout: 0, sigma: 1.3, seed: seed + 1)
                            let prev = Self.values(
                                b, 3, h, dtype: .bfloat16, layout: 2, sigma: 0.8, seed: seed + 2)
                            let blocks = (0 ..< blockCount).map { i in
                                Self.values(
                                    b, l, h, dtype: .bfloat16, layout: 0, sigma: 1.0,
                                    seed: seed + 10 + UInt64(i))
                            }
                            eval([attended, hidden, prev] + blocks)

                            let stRef = ConvState()
                            stRef.states[Inkling2ConvKind.postAttention.rawValue] = prev
                            let stFused = ConvState()
                            stFused.states[Inkling2ConvKind.postAttention.rawValue] = prev

                            let stage = try #require(
                                Self.fused(true) {
                                    Inkling2StageFusion.convolution(
                                        conv, attended, tail: boundary ? .widened : .added(hidden),
                                        slot: 0, kind: .postAttention, state: stRef)
                                })
                            let refMix = Inkling2ResidualMix.$override.withValue(true) {
                                Inkling2ResidualMix.mix(
                                    queries: query, states: blocks + [stage.output])
                            }[.ellipsis, 0, 0...]

                            let fused = try #require(
                                Inkling2RowExact.$active.withValue(false) {
                                    Self.fused(true) {
                                        Inkling2ResidualMix.$override.withValue(true) {
                                            Inkling2ResidualMix.$postAttentionMixOverride.withValue(
                                                true
                                            ) {
                                                Inkling2ResidualMix.convolveAndMix(
                                                    conv, attended, hidden: hidden,
                                                    isBlockBoundary: boundary, blocks: blocks,
                                                    query: query, slot: 0, kind: .postAttention,
                                                    state: stFused)
                                            }
                                        }
                                    }
                                })
                            eval(
                                refMix, stage.output, stage.next, fused.mlpIn, fused.residual,
                                stFused.states[Inkling2ConvKind.postAttention.rawValue]!)

                            #expect(
                                Self.bitsEqual(fused.residual, stage.output),
                                "residual h=\(h) blk=\(blockCount) bnd=\(boundary) l=\(l)")
                            #expect(
                                Self.bitsEqual(fused.mlpIn, refMix),
                                "mlpIn h=\(h) blk=\(blockCount) bnd=\(boundary) l=\(l)")
                            #expect(
                                Self.bitsEqual(
                                    stFused.states[Inkling2ConvKind.postAttention.rawValue]!,
                                    stage.next),
                                "next h=\(h) blk=\(blockCount) bnd=\(boundary) l=\(l)")
                        }
                    }
                }
            }

            // Full model prefill parity with `postAttentionMixOverride` on vs off.
            let model = try Inkling2ModelTests.makeModel(seed: 71)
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
            let tokens = Inkling2ModelTests.tokens(9, count: 61)
            let on = Inkling2RowExact.$active.withValue(false) {
                Self.fused(true) {
                    Inkling2ResidualMix.$postAttentionMixOverride.withValue(true) {
                        model.forwardNoCache(tokens).logits
                    }
                }
            }
            let off = Inkling2RowExact.$active.withValue(false) {
                Self.fused(true) {
                    Inkling2ResidualMix.$postAttentionMixOverride.withValue(false) {
                        model.forwardNoCache(tokens).logits
                    }
                }
            }
            eval(on, off)
            #expect(Self.bitsEqual(on, off))
        }

        /// `INKLING2_STAGE_BENCH=1`: A/B latency of fused `convolveAndMix` vs
        /// unfused `Inkling2StageFusion.convolution` + `Inkling2ResidualMix.mix`
        /// at real Inkling-2-Mini shapes (`H=2304`, `S=5`, `K=4`).
        @Test(.enabled(if: ProcessInfo.processInfo.environment["INKLING2_STAGE_BENCH"] == "1"))
        func benchPostAttentionConvolveAndMix() throws {
            let (h, kernel, blockCount) = (2304, 4, 4)
            let conv = try Self.module(channels: h, dtype: .bfloat16, seed: 81)
            let query = MLXRandom.normal([h], key: MLXRandom.key(82))
            eval(conv, query)

            for l in [64, 512, 2048] {
                let seed = UInt64(3000 + l)
                let attended = Self.values(
                    1, l, h, dtype: .bfloat16, layout: 0, sigma: 1.1, seed: seed)
                let hidden = Self.values(
                    1, l, h, dtype: .bfloat16, layout: 0, sigma: 1.3, seed: seed + 1)
                let prev = Self.values(
                    1, kernel - 1, h, dtype: .bfloat16, layout: 0, sigma: 0.8, seed: seed + 2)
                let blocks = (0 ..< blockCount).map { i in
                    Self.values(
                        1, l, h, dtype: .bfloat16, layout: 0, sigma: 1.0,
                        seed: seed + 10 + UInt64(i))
                }
                eval([attended, hidden, prev] + blocks)

                func runFused() -> [MLXArray] {
                    let st = ConvState()
                    st.states[Inkling2ConvKind.postAttention.rawValue] = prev
                    let r = Inkling2RowExact.$active.withValue(false) {
                        Self.fused(true) {
                            Inkling2ResidualMix.$override.withValue(true) {
                                Inkling2ResidualMix.$postAttentionMixOverride.withValue(true) {
                                    Inkling2ResidualMix.convolveAndMix(
                                        conv, attended, hidden: hidden, isBlockBoundary: false,
                                        blocks: blocks, query: query, slot: 0,
                                        kind: .postAttention, state: st)!
                                }
                            }
                        }
                    }
                    return [
                        r.mlpIn, r.residual, st.states[Inkling2ConvKind.postAttention.rawValue]!,
                    ]
                }

                func runUnfused() -> [MLXArray] {
                    let st = ConvState()
                    st.states[Inkling2ConvKind.postAttention.rawValue] = prev
                    let stage = Self.fused(true) {
                        Inkling2StageFusion.convolution(
                            conv, attended, tail: .added(hidden), slot: 0,
                            kind: .postAttention, state: st)!
                    }
                    let mix = Inkling2ResidualMix.$override.withValue(true) {
                        Inkling2ResidualMix.mix(queries: query, states: blocks + [stage.output])
                    }[.ellipsis, 0, 0...]
                    return [mix, stage.output, stage.next]
                }

                let a = runFused()
                let b = runUnfused()
                eval(a + b)
                for i in 0 ..< 3 { #expect(Self.bitsEqual(a[i], b[i])) }

                func measure(_ body: () -> [MLXArray]) -> Double {
                    for _ in 0 ..< 5 { eval(body()) }
                    let start = Date()
                    let n = 30
                    for _ in 0 ..< n { eval(body()) }
                    return Date().timeIntervalSince(start) / Double(n) * 1000
                }

                let fusedMs = measure(runFused)
                let unfusedMs = measure(runUnfused)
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
                                "INKLING2_BENCH postAttentionConvolveAndMix l=%d fused_ms=%.3f unfused_ms=%.3f speedup=%.2fx saved_ms=%.3f fused_48x_ms=%.3f unfused_48x_ms=%.3f speedup_48x=%.2fx bits_equal=true",
                            l, fusedMs, unfusedMs, unfusedMs / fusedMs, unfusedMs - fusedMs,
                            fused48, unfused48, unfused48 / fused48))
                } else {
                    print(
                        String(
                            format:
                                "INKLING2_BENCH postAttentionConvolveAndMix l=%d fused_ms=%.3f unfused_ms=%.3f speedup=%.2fx saved_ms=%.3f bits_equal=true",
                            l, fusedMs, unfusedMs, unfusedMs / fusedMs, unfusedMs - fusedMs))
                }
            }
        }

        /// NAX prefill message gates (`DARKBLOOM_INKLING2_GATE_NAX`): matches
        /// `Inkling2MessageGate` for `J=1` and `J=3` (`AJ=1` shared and `AJ=3`
        /// separate), preserves chunk invariance across prefill lengths, and
        /// falls back cleanly when row-exact mode is active.
        @Test(.enabled(if: Inkling2PagedAttention.neuralAcceleratorsAvailable))
        func gateNaxMatchesReferenceAndChunkInvariance() throws {
            let (s, d, rank) = (73, 128, 32)
            func makeGate(seed: UInt64) throws -> Inkling2MessageGate {
                let g = Inkling2MessageGate(hidden: d, rank: rank)
                let down = (MLXRandom.normal([rank, 2 * d], key: MLXRandom.key(seed)) * 0.2)
                    .asType(.bfloat16)
                let forget = (MLXRandom.normal([d, rank], key: MLXRandom.key(seed + 1)) * 0.2)
                    .asType(.bfloat16).asType(.float32)
                let gain = (MLXRandom.normal([d, rank], key: MLXRandom.key(seed + 2)) * 0.2)
                    .asType(.bfloat16).asType(.float32)
                try g.update(
                    parameters: ModuleParameters.unflattened([
                        ("down_weight", down), ("forget_weight", forget), ("gain_weight", gain),
                    ]), verify: .all)
                return g
            }

            let gates = try (0 ..< 3).map { try makeGate(seed: UInt64(400 + $0 * 10)) }
            let h = Self.values(1, s, d, dtype: .bfloat16, layout: 0, sigma: 1.0, seed: 450)
                .reshaped(s, d)
            let m3 = (MLXRandom.normal([3, s, d], key: MLXRandom.key(451)) * 1.1).asType(.bfloat16)
            eval(h, m3)

            // J=1 (`applySingle`) parity + fallback for non-BF16-exact weights.
            let ref0 = Inkling2RowExact.$active.withValue(false) {
                Inkling2GateNAX.$override.withValue(false) {
                    gates[0](h.reshaped(1, s, d), message: m3[0 ..< 1])
                }
            }
            let nax0 = Inkling2RowExact.$active.withValue(false) {
                Inkling2GateNAX.$override.withValue(true) {
                    gates[0](h.reshaped(1, s, d), message: m3[0 ..< 1])
                }
            }
            eval(ref0, nax0)
            let maxAbs0 = abs(nax0.asType(.float32) - ref0.asType(.float32)).max().item(Float.self)
            let scale0 = max(1e-6, abs(ref0.asType(.float32)).max().item(Float.self))
            let cos0 =
                (nax0.asType(.float32) * ref0.asType(.float32)).sum().item(Float.self)
                / (sqrt((nax0.asType(.float32) * nax0.asType(.float32)).sum())
                * sqrt((ref0.asType(.float32) * ref0.asType(.float32)).sum())).item(Float.self)
            #expect(
                cos0 >= 0.9999 && maxAbs0 / scale0 < 3e-2, "gateNax J=1 rel=\(maxAbs0 / scale0)")

            // J=3 (`apply` with AJ=1 shared AND AJ=3 separate) parity against `Inkling2MessageGate`.
            let h3 = MLXRandom.normal([3, s, d], key: MLXRandom.key(452)).asType(.bfloat16)
            eval(h3)
            let downS = stacked(gates.map { $0.down })
            let forgetS = stacked(gates.map { $0.forget.asType(.bfloat16) })
            let gainS = stacked(gates.map { $0.gain.asType(.bfloat16) })
            for aj in [1, 3] {
                let hIn = aj == 1 ? h.reshaped(1, s, d) : h3
                let refs3 = (0 ..< 3).map { j in
                    let hj = (aj == 1 ? h.reshaped(1, s, d) : h3[j ..< j + 1].reshaped(1, s, d))
                    return Inkling2RowExact.$active.withValue(false) {
                        Inkling2GateNAX.$override.withValue(false) {
                            gates[j](hj, message: m3[j ..< j + 1])
                        }
                    }.reshaped(s, d)
                }
                let ref3 = stacked(refs3, axis: 0)
                let nax3 = Inkling2RowExact.$active.withValue(false) {
                    Inkling2GateNAX.$override.withValue(true) {
                        Inkling2GateNAX.apply(
                            h: hIn, m: m3, down: downS, forget: forgetS, gain: gainS)!
                    }
                }
                eval(ref3, nax3)
                let d3 = abs(nax3 - ref3.asType(.float32)).max().item(Float.self)
                let s3 = max(1e-6, abs(ref3.asType(.float32)).max().item(Float.self))
                let c3 =
                    (nax3 * ref3.asType(.float32)).sum().item(Float.self)
                    / (sqrt((nax3 * nax3).sum())
                    * sqrt((ref3.asType(.float32) * ref3.asType(.float32)).sum())).item(
                        Float.self)
                #expect(
                    c3 >= 0.9999 && d3 / s3 < 3e-2, "gateNax J=3 AJ=\(aj) rel=\(d3 / s3) cos=\(c3)")
            }

            // Chunk invariance across single-call vs split prefill for J=3 (`AJ=1`).
            let whole = Inkling2RowExact.$active.withValue(false) {
                Inkling2GateNAX.$override.withValue(true) {
                    Inkling2GateNAX.apply(
                        h: h.reshaped(1, s, d), m: m3, down: downS, forget: forgetS, gain: gainS)!
                }
            }
            let head = Inkling2RowExact.$active.withValue(false) {
                Inkling2GateNAX.$override.withValue(true) {
                    Inkling2GateNAX.apply(
                        h: h[0 ..< 64].reshaped(1, 64, d), m: m3[0..., 0 ..< 64, 0...],
                        down: downS, forget: forgetS, gain: gainS)!
                }
            }
            let tail = Inkling2RowExact.$active.withValue(false) {
                Inkling2GateNAX.$override.withValue(true) {
                    Inkling2GateNAX.apply(
                        h: h[64...].reshaped(1, s - 64, d), m: m3[0..., 64..., 0...],
                        down: downS, forget: forgetS, gain: gainS)!
                }
            }
            let joined = concatenated([head, tail], axis: 1)
            eval(whole, joined)
            #expect(Self.bitsEqual(whole, joined), "gateNax chunk invariance mismatch")

            // Full model prefill (`gateNaxOverride` true vs false) parity and row-exact fallback,
            // sized (`hidden_size = 128`, `gate_rank = 32`) so `Inkling2GateNAX` executes on all loop layers.
            var rawBase = Inkling2ModelTests.base
            var rawText = rawBase["text_config"] as! [String: Any]
            var rawLoop = rawText["loop_config"] as! [String: Any]
            rawText["hidden_size"] = 128
            rawText["head_dim"] = 32
            rawText["intermediate_size"] = 64
            rawText["n_routed_experts"] = 2
            rawText["num_experts_per_tok"] = 2
            rawLoop["gate_rank"] = 32
            rawText["loop_config"] = rawLoop
            rawBase["text_config"] = rawText
            let naxConfig = try SyntheticModel.configuration(Inkling2Configuration.self, rawBase)
            let model = Inkling2Model(naxConfig)
            SyntheticModel.randomize(model, seed: 460)
            model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map {
                        let name = $0.0
                        let arr = $0.1
                        if name.hasSuffix(".forget_weight") || name.hasSuffix(".gain_weight") {
                            return (name, arr.asType(.bfloat16).asType(.float32))
                        }
                        return (
                            name,
                            arr.dtype == .float32 && !Inkling2Checkpoint.keepsFP32(name)
                                ? arr.asType(.bfloat16) : arr
                        )
                    }))
            try model.prepare()
            let tokens = Inkling2ModelTests.tokens(13, count: 65)
            let on = Inkling2RowExact.$active.withValue(false) {
                Inkling2GateNAX.$override.withValue(true) { model.forwardNoCache(tokens).logits }
            }
            let off = Inkling2RowExact.$active.withValue(false) {
                Inkling2GateNAX.$override.withValue(false) { model.forwardNoCache(tokens).logits }
            }
            eval(on, off)
            let diff = abs(on.asType(.float32) - off.asType(.float32)).max().item(Float.self)
            let scale = max(1, abs(off.asType(.float32)).max().item(Float.self))
            let cosM =
                (on.asType(.float32) * off.asType(.float32)).sum().item(Float.self)
                / (sqrt((on.asType(.float32) * on.asType(.float32)).sum())
                * sqrt((off.asType(.float32) * off.asType(.float32)).sum())).item(Float.self)
            #expect(
                cosM >= 0.999 && diff / scale < 5e-2,
                "full model gateNax diff/scale=\(diff / scale) cos=\(cosM)")

            let exactOn = Inkling2RowExact.$active.withValue(true) {
                Inkling2GateNAX.$override.withValue(true) { model.forwardNoCache(tokens).logits }
            }
            let exactOff = Inkling2RowExact.$active.withValue(true) {
                Inkling2GateNAX.$override.withValue(false) { model.forwardNoCache(tokens).logits }
            }
            eval(exactOn, exactOff)
            #expect(Self.bitsEqual(exactOn, exactOff))
        }
    }
}
