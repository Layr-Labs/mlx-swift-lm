import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Port of the Inkling 2 DSpark drafter (`mtp.safetensors`): an anchor plus
// mask block runs through a small dense transformer whose attention reads K/V
// built from mixed target features, then a recurrent (`rnn_hidden`) Markov
// head proposes the block's tokens one by one. Numerics follow the vLLM and
// sglang ports: fp32 math, one bf16 rounding where their kernels round.

/// fp32 RMSNorm with one rounding by the caller (MLX's fused kernel rounds
/// `x * rms` to the input type before the weight multiply).
@inline(__always)
func inkling2DSparkRMS(_ x: MLXArray, _ weight: MLXArray, eps: Float) -> MLXArray {
    MLXFast.rmsNorm(x.asType(.float32), weight: weight.asType(.float32), eps: eps)
}

final class Inkling2DSparkAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "k_proj_ctx") var kProjContext: Linear
    @ModuleInfo(key: "v_proj_ctx") var vProjContext: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    @ModuleInfo(key: "k_norm_ctx") var kNormContext: RMSNorm

    init(_ c: Inkling2DSparkConfiguration) {
        let q = c.numAttentionHeads * c.headDim
        let kv = c.numKeyValueHeads * c.headDim
        _qProj.wrappedValue = Linear(c.hiddenSize, q, bias: false)
        _kProj.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _vProj.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _oProj.wrappedValue = Linear(q, c.hiddenSize, bias: false)
        _kProjContext.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _vProjContext.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
        _kNormContext.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
    }
}

final class Inkling2DSparkMLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ c: Inkling2DSparkConfiguration) {
        _gateProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(c.intermediateSize, c.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gate = gateProj(x).asType(.float32)
        let up = upProj(x).asType(.float32)
        // silu(gate) * up in fp32, rounded once.
        return downProj((gate / (1 + exp(-gate)) * up).asType(x.dtype))
    }
}

final class Inkling2DSparkLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "dflare_norm") var featureNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var attention: Inkling2DSparkAttention
    @ModuleInfo(key: "mlp") var mlp: Inkling2DSparkMLP

    init(_ c: Inkling2DSparkConfiguration) {
        _inputNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _featureNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _attention.wrappedValue = Inkling2DSparkAttention(c)
        _mlp.wrappedValue = Inkling2DSparkMLP(c)
    }
}

final class Inkling2DSparkMarkovHead: Module {
    @ModuleInfo(key: "markov_w1") var tokenEmbedding: Embedding
    @ModuleInfo(key: "rnn_proj") var rnnProjection: Linear
    @ModuleInfo(key: "hidden_out") var hiddenOut: Linear
    @ModuleInfo(key: "dflare_norm") var featureNorm: RMSNorm

    init(_ c: Inkling2DSparkConfiguration) {
        let r = c.markovRank
        _tokenEmbedding.wrappedValue = Embedding(
            embeddingCount: c.paddedVocabularySize, dimensions: r)
        _rnnProjection.wrappedValue = Linear(2 * r + 2 * c.hiddenSize, 3 * r, bias: true)
        _hiddenOut.wrappedValue = Linear(r, c.hiddenSize, bias: true)
        _featureNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }
}

/// Target tensors the drafter shares: the normed token embedding of the
/// anchor and the unembedding (LM head) for base logits.
public protocol Inkling2DSparkTarget: AnyObject {
    /// `embed_norm(embed(ids))` for `ids` [B, L]: [B, L, hidden].
    func dsparkNormedEmbedding(_ ids: MLXArray) -> MLXArray
    /// The unembedding `model.llm.unembed.weight`, [padded vocabulary, hidden].
    var dsparkUnembedWeight: MLXArray { get }
    /// The certified head over `dsparkUnembedWeight` (int6/int8 proxies and the
    /// exact row product), shared with the target's own certified sampling; nil
    /// when unavailable. The drafter then reads the full unembedding.
    func dsparkCertifiedHead() -> Inkling2CertifiedHead?
    /// Raw embedding table and `embed_norm` parameters for fused post-verify preamble + block init.
    var dsparkEmbeddingParameters: (weight: MLXArray, normWeight: MLXArray, eps: Float)? { get }
}

extension Inkling2DSparkTarget {
    public func dsparkCertifiedHead() -> Inkling2CertifiedHead? { nil }
    public var dsparkEmbeddingParameters: (weight: MLXArray, normWeight: MLXArray, eps: Float)? {
        nil
    }
}

/// Plain-array target used by tests and drafter-only runs.
public final class Inkling2DSparkArrayTarget: Inkling2DSparkTarget {
    public let embedding: MLXArray
    public let embeddingNorm: MLXArray
    public let unembedding: MLXArray
    public let eps: Float
    public let certifiedHead: Inkling2CertifiedHead?

    public init(
        embedding: MLXArray, embeddingNorm: MLXArray, unembedding: MLXArray, eps: Float,
        certifiedHead: Inkling2CertifiedHead? = nil
    ) {
        self.embedding = embedding
        self.embeddingNorm = embeddingNorm
        self.unembedding = unembedding
        self.eps = eps
        self.certifiedHead = certifiedHead
    }

    public func dsparkCertifiedHead() -> Inkling2CertifiedHead? { certifiedHead }

    public func dsparkNormedEmbedding(_ ids: MLXArray) -> MLXArray {
        inkling2DSparkRMS(embedding[ids], embeddingNorm, eps: eps).asType(embedding.dtype)
    }

    public var dsparkUnembedWeight: MLXArray { unembedding }
    public var dsparkEmbeddingParameters: (weight: MLXArray, normWeight: MLXArray, eps: Float)? {
        (embedding, embeddingNorm, eps)
    }
}

/// The Markov head folded through the target's unembedding:
/// `foldWeight = unembed @ hidden_out.weight`, `foldBias = unembed @ hidden_out.bias`.
public struct Inkling2DSparkFoldedHead {
    public let unembedding: MLXArray
    public let foldWeight: MLXArray
    public let foldBias: MLXArray
    /// Certified base logits (nil: every round reads the full unembedding or approx int6).
    public var certified: Inkling2DSparkCertifiedUnembed? = nil
    /// Shared certified head for single-pass int6 approximate base logits (reuses existing
    /// `codes6` read-only with zero extra copies of `lm_head`).
    public var approxBaseHead: Inkling2CertifiedHead? = nil
    /// Shortlist of vocabulary rows the approximate draft path scores (nil: full vocabulary).
    public var shortlist: Inkling2DSparkShortlist? = nil
    /// In-memory quantized `foldWeight` (group_size = 64, affine Q4/Q8) for the fused argmax kernel.
    let foldWeightQ: MLXArray?
    let foldScalesQ: MLXArray?
    let foldBiasesQ: MLXArray?
    let foldBits: Int
    /// Fast 1-thread-per-row SWAR packed shortlist `foldWeight` (`SymQ2`/`SymQ4`, cached on load).
    var shortlistFoldW: MLXArray? = nil
    var shortlistFoldScales: MLXArray? = nil
    var shortlistFoldBits: Int = 0
    var shortlistFoldCount: Int = 0

    public init(
        unembedding: MLXArray, foldWeight: MLXArray, foldBias: MLXArray,
        certified: Inkling2DSparkCertifiedUnembed? = nil,
        approxBaseHead: Inkling2CertifiedHead? = nil,
        shortlist: Inkling2DSparkShortlist? = nil
    ) {
        self.unembedding = unembedding
        self.foldWeight = foldWeight
        self.foldBias = foldBias
        self.certified = certified
        self.approxBaseHead = approxBaseHead
        self.shortlist = shortlist
        self.foldWeightQ = nil
        self.foldScalesQ = nil
        self.foldBiasesQ = nil
        self.foldBits = 16
    }

    init(
        unembedding: MLXArray, foldWeight: MLXArray, foldBias: MLXArray,
        certified: Inkling2DSparkCertifiedUnembed? = nil,
        approxBaseHead: Inkling2CertifiedHead? = nil,
        shortlist: Inkling2DSparkShortlist? = nil,
        foldWeightQ: MLXArray?, foldScalesQ: MLXArray?, foldBiasesQ: MLXArray?, foldBits: Int
    ) {
        self.unembedding = unembedding
        self.foldWeight = foldWeight
        self.foldBias = foldBias
        self.certified = certified
        self.approxBaseHead = approxBaseHead
        self.shortlist = shortlist
        self.foldWeightQ = foldWeightQ
        self.foldScalesQ = foldScalesQ
        self.foldBiasesQ = foldBiasesQ
        self.foldBits = foldBits
    }
}

/// Certified draft selection over the unembedding: drafts equal to the full
/// product's (`rowProduct` base logits, the same bias and softcap, first
/// maximum) while reading the int6 proxy and only the rows in reach.
///
/// Per Markov step and row: the proxy bounds `lo <= b_j <= hi` of the bf16 base
/// logit hold for its FP32 accumulation in any order; bf16 addition is
/// monotone, so `bf16(lo + bias_j) <= s_j <= bf16(hi + bias_j)`; the softcap's
/// monotone envelopes (the GPU's tanh is not monotone everywhere) bound
/// `G(s_j)`. Every row whose upper bound reaches the best lower bound `tau`
/// gets its exact base logit (`exactProducts`, bit-equal to `rowProduct`), and
/// the first maximum among those is the draft: every other row is below `tau`
/// by proof, so it can neither win nor tie.
public struct Inkling2DSparkCertifiedUnembed {
    public let head: Inkling2CertifiedHead
    /// The drafter's softcap `bf16(tanh(f32(s) / cap) * cap)` on every bf16 `s`.
    public let softcap: Inkling2CertifiedHead.Envelope
    /// Bounds of the bf16 base product itself.
    public let identity: Inkling2CertifiedHead.Envelope
    /// Unpadded vocabulary: rows at or above it never win.
    public let vocabularySize: Int
    /// Largest `rows x steps` one proxy read serves.
    public static let rowLimit = 64

    /// Per `(r, j)`: the envelope bounds of `G(bf16(b + bias))` from the bf16
    /// bounds of `b` (bf16 addition is monotone), -inf off the vocabulary.
    /// The grid is exactly `R * N` threads (non-uniform last threadgroup), so
    /// the row count is not a template argument: one pipeline serves every
    /// batch size and the first round of a new row count compiles nothing.
    /// The bf16 sums use MLX's own `bfloat16_t` arithmetic, as the elementwise
    /// path does.
    static let reachKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_reach",
        inputNames: ["lower", "upper", "bias", "envLower", "envUpper"],
        outputNames: ["reachLow", "reachHigh"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint j = i % uint(N);
            if (j >= uint(V)) {
                reachLow[i] = -INFINITY;
                reachHigh[i] = -INFINITY;
                return;
            }
            const bfloat16_t b = bias[i];
            const bfloat16_t lo = static_cast<bfloat16_t>(lower[i]) + b;
            const bfloat16_t hi = static_cast<bfloat16_t>(upper[i]) + b;
            reachLow[i] = envLower[as_type<ushort>(lo)];
            reachHigh[i] = envUpper[as_type<ushort>(hi)];
            """)

    /// Per row (one threadgroup): over the listed rows in that row's reach
    /// (`reachHigh >= tau`, inside the vocabulary), the first maximum of
    /// `table[bf16(exact + bias)]`; MLX's argMax rule for NaN (the first NaN).
    /// A row with no candidate (a NaN `tau`) drafts id 0, never -1.
    private static let rowSelectionSource = """
        const uint r = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint total = count[0];
        const float floorTau = tau[r];
        float best = -INFINITY;
        uint index = 0xFFFFFFFFu;
        uint firstNaN = 0xFFFFFFFFu;
        for (uint k = tid; k < total; k += THREADS) {
            const uint j = list[k];
            const size_t at = size_t(r) * N + j;
            if (j >= uint(V) || !(reachHigh[at] >= floorTau)) {
                continue;
            }
            const bfloat16_t s = exact[at] + bias[at];
            const float f = table[as_type<ushort>(s)];
            if (isnan(f)) {
                firstNaN = min(firstNaN, j);
            } else if (f > best || (f == best && j < index)) {
                best = f;
                index = j;
            }
        }
        alignas(16) threadgroup float bests[THREADS];
        alignas(16) threadgroup uint indices[THREADS];
        alignas(16) threadgroup uint nans[THREADS];
        bests[tid] = best;
        indices[tid] = index;
        nans[tid] = firstNaN;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint half_ = THREADS / 2; half_ > 0; half_ >>= 1) {
            if (tid < half_) {
                const float ob = bests[tid + half_];
                const uint oi = indices[tid + half_];
                if (ob > bests[tid] || (ob == bests[tid] && oi < indices[tid])) {
                    bests[tid] = ob;
                    indices[tid] = oi;
                }
                nans[tid] = min(nans[tid], nans[tid + half_]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            const uint picked = nans[0] != 0xFFFFFFFFu ? nans[0] : indices[0];
            token[r] = int(picked != 0xFFFFFFFFu ? picked : 0u);
        }
        """

    /// After the reductions' last barrier only thread 0 reads, and only element 0, so
    /// each thread zeroes its own element (thread 0 after its read), with no barrier.
    /// `THREADS` is the threadgroup size at every dispatch.
    private static let selectionClear = """

        threadgroup_zero_owned(bests, tid);
        threadgroup_zero_owned(indices, tid);
        threadgroup_zero_owned(nans, tid);
        """
    static let selectSource = rowSelectionSource + selectionClear
    static let selectKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_select",
        inputNames: ["exact", "bias", "table", "reachHigh", "tau", "list", "count"],
        outputNames: ["token"],
        source: selectSource, header: Inkling2Scratch.metalSource)

    static let rowSkipSelectSource: String = {
        let probabilitySource = """
            const float top = bests[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mass = 0.0f;
            for (uint k = tid; k < total; k += THREADS) {
                const uint j = list[k];
                const size_t at = size_t(r) * N + j;
                if (j < uint(V) && reachHigh[at] >= floorTau) {
                    const bfloat16_t value = exact[at] + bias[at];
                    const float f = table[as_type<ushort>(value)];
                    if (isfinite(f)) mass += metal::precise::exp(f - top);
                }
            }
            bests[tid] = mass;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint half_ = THREADS / 2; half_ > 0; half_ >>= 1) {
                if (tid < half_) bests[tid] += bests[tid + half_];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                const float p = isfinite(top) && bests[0] >= 1.0f ? min(1.0f, 1.0f / bests[0]) : 1.0f;
                const float cumP = (STEP == 0 ? 1.0f : previousProbability[r]) * p;
                const int prevRows = (STEP == 0) ? 1 : previousRowCount[r];
                probability[r] = cumP;
                rowCount[r] = (prevRows == STEP + 1 && cumP >= rowSkipParams[STEP + 1] && p >= rowSkipParams[STEP + 5]) ? (STEP + 2) : prevRows;
            }
            """
        return rowSelectionSource + "\n" + probabilitySource + selectionClear
    }()

    static let rowSkipSelectKernel: MLXFast.MLXFastKernel = {
        var inputs: [String] = ["exact", "bias", "table", "reachHigh"]
        inputs.append(contentsOf: [
            "tau", "list", "count", "previousProbability", "previousRowCount", "rowSkipParams",
        ])
        let outputs: [String] = ["token", "probability", "rowCount"]
        return MLXFast.metalKernel(
            name: "inkling2_dspark_certified_row_limit", inputNames: inputs,
            outputNames: outputs, source: rowSkipSelectSource,
            header: Inkling2Scratch.metalSource)
    }()

    func selectWithRowSkip(
        rows: MLXArray, lower: MLXArray, upper: MLXArray, bias: MLXArray, step: Int,
        previousProbability: MLXArray, previousRowCount: MLXArray, parameters: MLXArray
    ) -> Inkling2DSparkRowSelection {
        let r = bias.dim(0)
        let n = bias.dim(1)
        let reach = Self.reachKernel(
            [lower, upper, bias, softcap.lower, softcap.upper],
            template: [("N", n), ("V", vocabularySize)],
            grid: (r * n, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, n]], outputDTypes: [.float32, .float32])
        let tau = reach[0].max(axis: -1)
        let list = head.candidates(upper: reach[1], atLeast: tau)
        let exact = head.exactProducts(rows, indices: list.indices, count: list.count)
        var inputs: [MLXArray] = [exact, bias, softcap.table, reach[1]]
        inputs.append(contentsOf: [
            tau, list.indices, list.count, previousProbability, previousRowCount, parameters,
        ])
        let shapes: [[Int]] = [[r], [r], [r]]
        let dtypes: [DType] = [.int32, .float32, .int32]
        let out = Self.rowSkipSelectKernel(
            inputs, template: [("N", n), ("V", vocabularySize), ("THREADS", 256), ("STEP", step)],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: shapes, outputDTypes: dtypes)
        return .init(ids: out[0], probability: out[1], rowCount: out[2], siblingState: nil)
    }

    /// Greedy drafts [R] int32 for bounds `lower`/`upper` [R, N] of the bf16
    /// base logits of `rows` [R, K], with the step's `bias` [R, N] bf16.
    func select(rows: MLXArray, lower: MLXArray, upper: MLXArray, bias: MLXArray) -> MLXArray {
        let (r, n) = (bias.dim(0), bias.dim(1))
        let reach = Self.reachKernel(
            [lower, upper, bias, softcap.lower, softcap.upper],
            template: [("N", n), ("V", vocabularySize)],
            grid: (r * n, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, n]], outputDTypes: [.float32, .float32])
        let tau = reach[0].max(axis: -1)
        let list = head.candidates(upper: reach[1], atLeast: tau)
        let exact = head.exactProducts(rows, indices: list.indices, count: list.count)
        return Self.selectKernel(
            [exact, bias, softcap.table, reach[1], tau, list.indices, list.count],
            template: [("N", n), ("V", vocabularySize), ("THREADS", 256)],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r]], outputDTypes: [.int32])[0]
    }

    public init(head: Inkling2CertifiedHead, cap: Float, vocabularySize: Int, dtype: DType) {
        self.head = head
        self.vocabularySize = vocabularySize
        self.identity = .identity()
        self.softcap = .init { x in
            let logits = x.asType(.float32)
            let capped = cap > 0 ? tanh(logits / cap) * cap : logits
            return capped.asType(dtype)
        }
    }
}

/// One proposal's per-row Markov inputs, built once per block.
struct Inkling2DSparkMarkovPlan {
    /// [B, S, vocabulary] bf16 base logits of the S mask rows (full path).
    let baseLogits: MLXArray?
    /// [B, S, 3r] fp32: `rnn_proj` bias plus its `[hidden, f_rnn]` term.
    let context: MLXArray
    /// Certified path: the mask rows [B, S, hidden] and their proxy bounds
    /// [B, S, vocabulary] (float32 holding bf16 values) of the base product.
    var rows: MLXArray? = nil
    var lower: MLXArray? = nil
    var upper: MLXArray? = nil
    /// Shortlist path: [B, S, M] bf16 approximate base logits of the listed rows.
    var listedLogits: MLXArray? = nil
}

public final class Inkling2DSparkModel: Module {
    public let configuration: Inkling2DSparkConfiguration

    @ModuleInfo(key: "layers") var layers: [Inkling2DSparkLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "markov_head") var markovHead: Inkling2DSparkMarkovHead
    @ParameterInfo(key: "fuse_weight") var fuseWeight: MLXArray
    @ParameterInfo(key: "mask_embed") var maskEmbedding: MLXArray

    /// Derived after loading (`prepareDerivedWeights`).
    private(set) var fuseAlpha: MLXArray?
    private var fuseAlphaRows: [MLXArray] = []
    private(set) var ropeFrequencies: MLXArray?
    private var rnnStateWeight: MLXArray?
    private var rnnStateWeightBF16: MLXArray?
    private var rnnStateQ8: QuantizedLinearWeights?
    private var rnnContextWeight: MLXArray?
    private var rnnContextWeightBF16: MLXArray?
    private var rnnContextQ8: QuantizedLinearWeights?
    private var rnnRowWeight: MLXArray?
    private var rnnFeatWeight: MLXArray?
    private var rnnBias: MLXArray?
    private var derivedLayers: [DerivedLayerWeights] = []
    private var kvCtxAllWeight: MLXArray?
    private var kvCtxAllScales: MLXArray?
    private var kvCtxAllBF16: MLXArray?
    private var kvCtxAllKind: Int = 0
    private var featureNormAll: MLXArray?
    private var kNormCtxAll: MLXArray?
    private var shortlistTouchWeights:
        (head: Inkling2CertifiedHead, weights: Inkling2CertifiedHead.ShortlistQ3)?

    /// In-memory quantized linear projection (group_size = 64): `fastKind == 4` (2-step LS affine Q4),
    /// `fastKind == 8` (zero-shuffle symmetric int8), or `fastKind == 0` (MLX affine Q4/Q8).
    struct QuantizedLinearWeights {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let outFeatures: Int
        let inFeatures: Int
        let bits: Int
        let fastKind: Int
    }

    /// Derived fused/quantized weights for one DSpark transformer layer.
    struct DerivedLayerWeights {
        let qkv: QuantizedLinearWeights?
        let q: QuantizedLinearWeights?
        let kv: QuantizedLinearWeights?
        let o: QuantizedLinearWeights?
        let gateUp: QuantizedLinearWeights?
        let down: QuantizedLinearWeights?
        let kvContext: QuantizedLinearWeights?
    }

    // MARK: Environment switches (A/B knobs)

    private static func parseBitsEnv(_ name: String, allowed: [Int], default fallback: Int) -> Int {
        guard let v = Inkling2Env.int(name), allowed.contains(v) else { return fallback }
        return v
    }

    private static func boolEnvDefaultOff(_ name: String) -> Bool {
        Inkling2Env.bool(name, default: false)
    }

    /// Explicit `DARKBLOOM_INKLING2_DSPARK_BITS` override (`4`, `5`, `6`, `8`, or `16`) sets all MLP projections.
    private static let explicitDsparkBits: Int? = {
        guard let v = Inkling2Env.int("DARKBLOOM_INKLING2_DSPARK_BITS"),
            [4, 5, 6, 8, 16].contains(v)
        else { return nil }
        return v
    }()
    @TaskLocal static var dsparkBitsOverride: Int? = nil
    private static let dsparkBitsEnv: Int = parseBitsEnv(
        "DARKBLOOM_INKLING2_DSPARK_BITS", allowed: [4, 5, 6, 8, 16], default: 16)
    /// Quantization bit-width for DSpark layer-0 MLP weights (`DARKBLOOM_INKLING2_DSPARK_BITS`: 4, 5, 6, 8, or 16; default 16 = BF16).
    static var dsparkBits: Int { dsparkBitsOverride ?? dsparkBitsEnv }

    private static let dsparkDeepMlpBitsEnv: Int = parseBitsEnv(
        "DARKBLOOM_INKLING2_DSPARK_DEEP_MLP_BITS", allowed: [4, 5, 6, 8, 16],
        default: dsparkBitsEnv)
    /// Quantization bit-width for deeper DSpark layers (L1..L2) MLP weights (`DARKBLOOM_INKLING2_DSPARK_DEEP_MLP_BITS`: 4, 5, 6, 8, or 16; default `dsparkBits`).
    static var dsparkDeepMlpBits: Int { dsparkBitsOverride ?? dsparkDeepMlpBitsEnv }

    /// Mixed-precision `gateUp` (`DARKBLOOM_INKLING2_DSPARK_GU4`, default OFF; 1 -> 4-bit 2-step LS aff-Q4).
    private static let dsparkGateUpBitsEnv: Int? = {
        if Inkling2Env.isSet("DARKBLOOM_INKLING2_DSPARK_GU4") {
            return Inkling2Env.bool("DARKBLOOM_INKLING2_DSPARK_GU4", default: false) ? 4 : nil
        }
        return nil
    }()
    @TaskLocal static var dsparkGateUpBitsOverride: Int?? = nil
    static var dsparkGateUpBits: Int? { dsparkGateUpBitsOverride ?? dsparkGateUpBitsEnv }

    private static let dsparkAttnBitsEnv: Int = parseBitsEnv(
        "DARKBLOOM_INKLING2_DSPARK_ATTN_BITS", allowed: [4, 6, 8, 16], default: 16)
    @TaskLocal static var dsparkAttnBitsOverride: Int? = nil
    /// Quantization bit-width for DSpark attention and context projections (`DARKBLOOM_INKLING2_DSPARK_ATTN_BITS`: 4, 6, 8, or 16; default 16 = BF16).
    static var dsparkAttnBits: Int { dsparkAttnBitsOverride ?? dsparkAttnBitsEnv }

    private static let dsparkFoldBitsEnv: Int = parseBitsEnv(
        "DARKBLOOM_INKLING2_DSPARK_FOLD_BITS", allowed: [2, 4, 8, 16], default: 16)
    @TaskLocal static var dsparkFoldBitsOverride: Int? = nil
    /// Quantization bit-width for `foldWeight` (`DARKBLOOM_INKLING2_DSPARK_FOLD_BITS`: 2, 4, 8, or 16; default 16 = BF16).
    static var dsparkFoldBits: Int { dsparkFoldBitsOverride ?? dsparkFoldBitsEnv }

    /// Bit-width for DSpark base logits (`DARKBLOOM_INKLING2_DSPARK_BASE_BITS`: 4, 6, 8, or 16; default 16 = full BF16 unembedding).
    /// Opt-in via `DARKBLOOM_INKLING2_DSPARK_APPROX_BASE=1`.
    private static let dsparkBaseBitsEnv: Int = {
        guard boolEnvDefaultOff("DARKBLOOM_INKLING2_DSPARK_APPROX_BASE") else { return 16 }
        return parseBitsEnv(
            "DARKBLOOM_INKLING2_DSPARK_BASE_BITS", allowed: [4, 6, 8, 16], default: 4)
    }()
    @TaskLocal static var dsparkBaseBitsOverride: Int? = nil
    static var dsparkBaseBits: Int { dsparkBaseBitsOverride ?? dsparkBaseBitsEnv }

    /// Use shared `Inkling2CertifiedHead.approximateBaseLogits` (int4, int6, or int8) when available.
    static var approxBaseEnabled: Bool {
        dsparkBaseBits == 4 || dsparkBaseBits == 6 || dsparkBaseBits == 8
    }
    /// Exact BF16 top-K refinement count for approximate DSpark draft argmax
    /// (`DARKBLOOM_INKLING2_DSPARK_TOPK_REFINE`: 0 = off, default 16 when approx base enabled, max 64).
    static let topKRefine: Int = {
        guard let low = Inkling2Env.lowercased("DARKBLOOM_INKLING2_DSPARK_TOPK_REFINE")
        else { return 16 }
        if ["false", "off", "no"].contains(low) { return 0 }
        guard let v = Int(low) else { return 16 }
        return max(0, min(v, 64))
    }()
    /// Enable custom fused Metal kernels for DSpark (`DARKBLOOM_INKLING2_DSPARK_FUSED_KERNELS`, default OFF).
    private static let fusedKernelsEnv: Bool = boolEnvDefaultOff(
        "DARKBLOOM_INKLING2_DSPARK_FUSED_KERNELS")
    @TaskLocal static var fusedKernelsOverride: Bool? = nil
    static var fusedKernelsEnabled: Bool { fusedKernelsOverride ?? fusedKernelsEnv }

    /// Trim final-layer Q, SDPA, O, MLP, and final norm to `1 ... activeDepth` (`DARKBLOOM_INKLING2_DSPARK_LAST_TRIM`, default OFF).
    static let lastLayerTrimEnabled: Bool = boolEnvDefaultOff("DARKBLOOM_INKLING2_DSPARK_LAST_TRIM")
    /// In-memory quantization of `markovContext` weight (`DARKBLOOM_INKLING2_DSPARK_CTX_Q8`, default OFF).
    private static let contextQ8Env: Bool = boolEnvDefaultOff("DARKBLOOM_INKLING2_DSPARK_CTX_Q8")
    @TaskLocal static var contextQ8Override: Bool? = nil
    static var contextQ8Enabled: Bool { contextQ8Override ?? contextQ8Env }
    /// Quantization bit-width for `markovContext` weight (`DARKBLOOM_INKLING2_DSPARK_CTX_BITS`: 6, 8, or 16; default 6 when `CTX_Q8=1`, else 16).
    private static let dsparkContextBitsEnv: Int = parseBitsEnv(
        "DARKBLOOM_INKLING2_DSPARK_CTX_BITS", allowed: [6, 8, 16], default: 6)
    static var dsparkContextBits: Int { contextQ8Enabled ? dsparkContextBitsEnv : 16 }
    /// In-memory sym-Q8 quantization of `rnnStateW` in `markovStep` (`DARKBLOOM_INKLING2_DSPARK_GRU_Q8`, default OFF).
    private static let gruQ8Env: Bool = boolEnvDefaultOff("DARKBLOOM_INKLING2_DSPARK_GRU_Q8")
    @TaskLocal static var gruQ8Override: Bool? = nil
    static var gruQ8Enabled: Bool { gruQ8Override ?? gruQ8Env }
    /// Final-step latent-only sym-Q8 Markov GRU (`DARKBLOOM_INKLING2_DSPARK_GRU_LATENT_ONLY`, default OFF).
    static let gruLatentOnlyEnabled: Bool = boolEnvDefaultOff(
        "DARKBLOOM_INKLING2_DSPARK_GRU_LATENT_ONLY")
    /// TERMINAL `markovContext` for `draftBlock` / `finishDraft` plans (`DARKBLOOM_INKLING2_DSPARK_TERMINAL`, default OFF).
    static let terminalContextEnabled: Bool = boolEnvDefaultOff(
        "DARKBLOOM_INKLING2_DSPARK_TERMINAL")
    /// Fused 3-layer batched native-BF16 prefill `contextKV` (`DARKBLOOM_INKLING2_DSPARK_PREFILL_CTX_FUSED`, default OFF).
    static let fusedPrefillCtxEnabled: Bool = boolEnvDefaultOff(
        "DARKBLOOM_INKLING2_DSPARK_PREFILL_CTX_FUSED")
    /// Direct `simdgroup_load` for aligned drafter attention KV tiles (`DARKBLOOM_INKLING2_DSPARK_SDPA_DIRECT`,
    /// default OFF; opt-in `=1` for M5/NAX direct matrix loads without TG staging).
    static let sdpaDirectKVKey = "DARKBLOOM_INKLING2_DSPARK_SDPA_DIRECT"
    static let sdpaDirectKVEnabled: Bool = Inkling2Env.bool(sdpaDirectKVKey, default: false)
    /// Pre-convert bf16 activations to `half4` and precompute per-group `half2` sums once per
    /// `affQ4Gemm` call (`DARKBLOOM_INKLING2_DSPARK_PREP_AFFQ4`, default OFF).
    static let prepAffQ4Enabled: Bool = boolEnvDefaultOff("DARKBLOOM_INKLING2_DSPARK_PREP_AFFQ4")
    /// Use `NSG=1` (32 threads/TG) on `SK=1` `affQ4/symQ5/symQ6` DSpark GEMMs (`DARKBLOOM_INKLING2_DSPARK_GEMM_NSG1`, default OFF).
    static let dsparkGemmNSG1: Bool = boolEnvDefaultOff("DARKBLOOM_INKLING2_DSPARK_GEMM_NSG1")
    /// Fuse DSpark L0/L1 post-attention add-norm with affine Q4 activation packing (default OFF).
    private static let fuseAddNormQ4 = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_DSPARK_FUSE_ADDNORM_Q4", default: false)

    private static let q2Hoist = boolEnvDefaultOff("DARKBLOOM_INKLING2_DSPARK_Q2_HOIST")
    private static let slcTouchFromEnvironment = boolEnvDefaultOff(
        "DARKBLOOM_INKLING2_DSPARK_SLC_TOUCH")
    @TaskLocal static var slcTouchOverride: Bool? = nil
    static var slcTouch: Bool { slcTouchOverride ?? slcTouchFromEnvironment }
    private static let slcTouchQKV = boolEnvDefaultOff("DARKBLOOM_INKLING2_DSPARK_SLC_TOUCH_QKV")
    /// M5 NAX `matmul2d(8, 32, 64)` DSpark MLP path (`DARKBLOOM_INKLING2_DSPARK_NAX_MLP=1`,
    /// default OFF; opt-in on M5+ GPUs with neural accelerators).
    static let dsparkNaxMlpKey = "DARKBLOOM_INKLING2_DSPARK_NAX_MLP"
    static let dsparkNaxMlpEnabledFromEnvironment: Bool = Inkling2Env.bool(
        dsparkNaxMlpKey, default: false)
    @TaskLocal static var dsparkNaxMlpOverride: Bool? = nil
    static var dsparkNaxMlpActive: Bool {
        (dsparkNaxMlpOverride ?? dsparkNaxMlpEnabledFromEnvironment)
            && Inkling2PagedAttention.neuralAcceleratorsAvailable
    }

    /// Exact worst-case threadgroup memory (bytes) parsed directly from EVERY registered non-NAX
    /// Metal kernel source in `Inkling2DSparkModel` at worst-case admitted template instantiation
    /// (`SK <= 8`, `NSG <= 8`, `D <= 4096`, `BK = 16`, `GQA <= 16`, `BLOCK = 8`, `R <= 256`,
    /// `K_LIM <= 64`). Used by unit tests to enforce the `<= 24,576 B` (`24 KB`) M1-M4 ceiling
    /// directly against the live MSL `threadgroup` declarations.
    private static func dsparkNonNAXMetalKernel(
        name: String,
        inputNames: [String],
        outputNames: [String],
        source: String,
        header: String = "",
        ensureRowContiguous: Bool = true,
        atomicOutputs: Bool = false,
        mutableInputs: [String] = []
    ) -> MLXFast.MLXFastKernel {
        Inkling2CertifiedHead.nonNAXMetalKernel(
            name: name,
            inputNames: inputNames,
            outputNames: outputNames,
            source: source,
            header: header,
            ensureRowContiguous: ensureRowContiguous,
            atomicOutputs: atomicOutputs,
            mutableInputs: mutableInputs,
            owner: "dspark")
    }

    static func nonNAXKernelThreadgroupBytes() -> [String: Int] {
        _ = (
            affQ4GemmKernel, affQ4GemmPreparedKernel, affQ4GemvKernel, affQ4GemvTouchKernel,
            symQ8GemmKernel, symQ6GemmKernel, symQ6GemmTouchKernel, symQ5GemmKernel,
            symQ5GemmTouchKernel,
            addNormKernel, addNormPrepareAffQ4Kernel, initBlockNormKernel, mixFeaturesKernel,
            qkvNormRoPEKernel, seedQKVNormRoPEKernel, ctxKVNormRoPEKernel,
            sdpaPartKernel, seedNormKernel, ctxKVNormRoPEWrite3Kernel,
            earlyCtxKVNormRoPEWrite3Kernel, mixAll3Kernel, ctxKVNormRoPEAlloc3Kernel,
            markovGruSymQ8Kernel, markovGruSymQ8LatentOnlyKernel, markovGruKernel,
            foldArgmax1TPRKernel, foldArgmaxPartKernel, exactTopKArgmaxKernel,
            foldArgmaxFinalKernel
        )
        let specs: [(key: String, kernelName: String, constants: [String: Int])] = [
            ("affQ4Gemm", "inkling2_dspark_aff_q4_gemm", ["SK": 8, "NSG": 8]),
            ("affQ4GemmPrepared", "inkling2_dspark_aff_q4_gemm_prep", ["SK": 8, "NSG": 8]),
            ("affQ4Gemv", "inkling2_dspark_aff_q4_gemv", [:]),
            ("affQ4GemvTouch", "inkling2_dspark_aff_q4_gemv_touch", [:]),
            ("symQ8Gemm", "inkling2_dspark_sym_q8_gemm", ["SK": 8, "NSG": 8]),
            ("symQ6Gemm", "inkling2_dspark_sym_q6_gemm", ["SK": 8, "NSG": 8]),
            ("symQ6GemmTouch", "inkling2_dspark_sym_q6_gemm_touch", ["SK": 8, "NSG": 8]),
            ("symQ5Gemm", "inkling2_dspark_sym_q5_gemm", ["SK": 8, "NSG": 8]),
            ("symQ5GemmTouch", "inkling2_dspark_sym_q5_gemm_touch", ["SK": 8, "NSG": 8]),
            ("addNorm", "inkling2_dspark_add_norm", [:]),
            ("addNormPrepareAffQ4", "inkling2_dspark_add_norm_prep_aff_q4", [:]),
            ("initBlockNorm", "inkling2_dspark_init_block_norm", [:]),
            ("mixFeatures", "inkling2_dspark_mix_features", [:]),
            ("qkvNormRoPE", "inkling2_dspark_qkv_norm_rope", [:]),
            ("seedQKVNormRoPE", "inkling2_dspark_seed_qkv_norm_rope", [:]),
            ("ctxKVNormRoPE", "inkling2_dspark_ctx_kv_norm_rope", [:]),
            (
                "sdpaDirectGqa16", "inkling2_dspark_sdpa_part",
                [
                    "NO_KV_STAGING": 0, "SEPARATE_PROBABILITIES": 0, "BK": 16, "D": 128,
                    "GQA": 16, "BLOCK": 8,
                ]
            ),
            (
                "sdpaDirectGqa3Sep", "inkling2_dspark_sdpa_part",
                [
                    "NO_KV_STAGING": 0, "SEPARATE_PROBABILITIES": 1, "BK": 16, "D": 128,
                    "GQA": 3, "BLOCK": 8,
                ]
            ),
            ("seedNorm", "inkling2_dspark_seed_norm_table", [:]),
            ("ctxKVNormRoPEWrite3", "inkling2_dspark_ctx_kv_write3", [:]),
            ("earlyCtxKVNormRoPEWrite3", "inkling2_dspark_early_ctx_kv_write3", [:]),
            ("mixAll3", "inkling2_dspark_mix_all3", [:]),
            ("ctxKVAlloc3", "inkling2_dspark_ctx_kv_alloc3", [:]),
            ("markovGruSymQ8", "inkling2_dspark_markov_gru_sym_q8", ["R": 256]),
            (
                "markovGruSymQ8LatentOnly", "inkling2_dspark_markov_gru_sym_q8_latent_only",
                ["R": 256]
            ),
            ("markovGru", "inkling2_dspark_markov_gru", ["R": 256]),
            ("foldArgmax1TPR", "inkling2_dspark_fold_argmax_1tpr", [:]),
            ("foldArgmaxPart", "inkling2_dspark_fold_argmax_part", ["TOT_SM": 16]),
            (
                "exactTopKArgmax", "inkling2_dspark_exact_topk_argmax",
                ["K_DIM": 2304, "SMALL_M": 0, "K_LIM": 64]
            ),
            ("foldArgmaxFinal", "inkling2_dspark_fold_argmax_final", [:]),
        ]
        let registered = Inkling2CertifiedHead.nonNAXRegisteredKernelNames(owner: "dspark")
        let audited = Set(specs.map(\.kernelName))
        precondition(
            audited == registered,
            "Inkling2DSparkModel.nonNAXKernelThreadgroupBytes spec mismatch: missing=\(registered.subtracting(audited)) extra=\(audited.subtracting(registered))"
        )
        var result: [String: Int] = [:]
        for spec in specs {
            guard let source = Inkling2CertifiedHead.nonNAXKernelSource(named: spec.kernelName)
            else {
                preconditionFailure("Missing registered MSL source for \(spec.kernelName)")
            }
            result[spec.key] = Inkling2CertifiedHead.threadgroupBytes(
                inKernelSource: source, constants: spec.constants)
        }
        return result
    }

    deinit {
        invalidateDerivedWeights()
    }

    // MARK: Custom Metal kernels

    private struct LaunchKey: Hashable { let kind, a, b, c, d, e: Int }

    private final class LaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let hit = cache[key] { return hit }
                if cache.count > 2048 { cache.removeAll() }
                let built = make()
                cache[key] = built
                return built
            }
        }
        func clear() {
            lock.withLock { cache.removeAll() }
        }
    }

    private static let launchCache = LaunchCache()
    nonisolated(unsafe) private static let dummyI32: MLXArray = {
        let a = MLXArray([Int32(0)])
        eval(a)
        return a
    }()
    nonisolated(unsafe) private static let dummyF32: MLXArray = {
        let a = MLXArray([Float(1.0)])
        eval(a)
        return a
    }()
    nonisolated(unsafe) private static let dummyBF16: MLXArray = {
        let a = MLXArray([Float(0.0)]).asType(.bfloat16)
        eval(a)
        return a
    }()
    @inline(__always)
    private static func runCached(
        _ kind: Int, _ a: Int, _ b: Int, _ c: Int, _ d: Int, e: Int = 0, _ inputs: [MLXArray],
        _ make: () -> MLXFast.MLXFastKernel.Launch
    ) -> [MLXArray] {
        launchCache.launch(LaunchKey(kind: kind, a: a, b: b, c: c, d: d, e: e), make)(inputs)
    }

    private static let metalHeader =
        Inkling2Scratch.metalSource + """
            #include <metal_simdgroup_matrix>
            static inline __attribute__((always_inline)) void dspark_u4_bf16(
                uint4 u, thread float4& lo, thread float4& hi) {
                lo = float4(as_type<bfloat4>(u.xy));
                hi = float4(as_type<bfloat4>(u.zw));
            }
            static inline __attribute__((always_inline)) uint dspark_pack2(float a, float b) {
                return uint(as_type<ushort>(static_cast<bfloat16_t>(a)))
                    | (uint(as_type<ushort>(static_cast<bfloat16_t>(b))) << 16);
            }
            static inline __attribute__((always_inline)) uint4 dspark_pack8(float4 a, float4 b) {
                return uint4(dspark_pack2(a.x, a.y), dspark_pack2(a.z, a.w),
                             dspark_pack2(b.x, b.y), dspark_pack2(b.z, b.w));
            }
            static inline __attribute__((always_inline)) float dspark_inv_rms(
                float ss, uint sg, uint lane, int D, float eps, threadgroup float* smem) {
                ss = simd_sum(ss);
                if (lane == 0u) smem[sg] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Every simdgroup sums the eight partials (256 threads write all eight)
                // with the same operations simdgroup 0 used, so every thread gets the
                // value it used to read back, without a second barrier. smem is not
                // written again; the caller zeroes it at exit after one barrier.
                const float tot = simd_sum((lane < 8u) ? smem[lane] : 0.0f);
                return rsqrt(tot / float(D) + eps);
            }
            static inline __attribute__((always_inline)) void dspark_write_norm(
                uint idx, const device uint4* w4, device uint4* out4, float4 a0, float4 a1, float inv) {
                float4 w0, w1;
                dspark_u4_bf16(w4[idx], w0, w1);
                out4[idx] = dspark_pack8(a0 * inv * w0, a1 * inv * w1);
            }
            static inline __attribute__((always_inline)) bool dspark_better(
                float av, uint ai, float bv, uint bi) {
                if (ai == 0xFFFFFFFFu || isnan(av)) return false;
                if (bi == 0xFFFFFFFFu || isnan(bv)) return true;
                return (av > bv) || (av == bv && ai < bi);
            }
            static inline __attribute__((always_inline)) bfloat16_t dspark_i8_bf16(char c) {
                return as_type<bfloat16_t>(ushort(as_type<uint>(float(c)) >> 16));
            }
            static inline __attribute__((always_inline)) uint dspark_q6_hi_expand(uint h8) {
                return (((h8 & 0x0Fu) * 0x00001040u) | ((h8 & 0xF0u) * 0x01040000u)) & 0xC0C0C0C0u;
            }
            static inline __attribute__((always_inline)) uint dspark_q5_hi_expand(uint h4) {
                return ((h4 & 0xFu) * 0x10204080u) & 0x80808080u;
            }
            static inline __attribute__((always_inline)) half4 dspark_fma16_q2_h4(
                uint w, threadgroup const half4* x4, half4 a) {
                uint c0 = ((w << 6) & 0xC0C0C0C0u) | 0x20202020u;
                uint c1 = ((w << 4) & 0xC0C0C0C0u) | 0x20202020u;
                uint c2 = ((w << 2) & 0xC0C0C0C0u) | 0x20202020u;
                uint c3 = ( w       & 0xC0C0C0C0u) | 0x20202020u;
                a = fma(half4(as_type<char4>(c0)), x4[0], a);
                a = fma(half4(as_type<char4>(c1)), x4[1], a);
                a = fma(half4(as_type<char4>(c2)), x4[2], a);
                return fma(half4(as_type<char4>(c3)), x4[3], a);
            }
            static inline __attribute__((always_inline)) half4 dspark_fma8_q4_h4(
                uint w, threadgroup const half4* x4, half4 a) {
                uint c0 = (w << 4) & 0xF0F0F0F0u;
                uint c1 =  w       & 0xF0F0F0F0u;
                a = fma(half4(as_type<char4>(c0)), x4[0], a);
                return fma(half4(as_type<char4>(c1)), x4[1], a);
            }
            static inline __attribute__((always_inline)) float dspark_h4_sum(half4 v) {
                return float(v.x + v.y) + float(v.z + v.w);
            }
            static inline __attribute__((always_inline)) ulong dspark_pack_cand(float v, uint idx) {
                if (idx == 0xFFFFFFFFu || isnan(v)) return 0ul;
                uint u = as_type<uint>(v);
                uint ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
                return (ulong(ord) << 32) | ulong(~idx);
            }
            static inline __attribute__((always_inline)) uint dspark_unpack_idx(ulong k) {
                return k == 0ul ? 0xFFFFFFFFu : ~uint(k & 0xFFFFFFFFul);
            }
            static inline __attribute__((always_inline)) float dspark_unpack_val(ulong k) {
                if (k == 0ul) return -INFINITY;
                uint ord = uint(k >> 32);
                uint u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
                return as_type<float>(u);
            }
            static inline __attribute__((always_inline)) ulong dspark_shuf_u64(ulong k, ushort dist) {
                return as_type<ulong>(simd_shuffle_xor(as_type<uint2>(k), dist));
            }
            static inline __attribute__((always_inline)) void dspark_bitonic_cas_u64(
                thread ulong& k, ushort dist, bool want_smaller) {
                ulong ok = dspark_shuf_u64(k, dist);
                k = want_smaller ? min(k, ok) : max(k, ok);
            }
            static inline __attribute__((always_inline)) void dspark_bitonic_sort32_u64(
                thread ulong& k, uint lane, bool descending) {
                #pragma unroll
                for (uint s = 2u; s <= 32u; s <<= 1) {
                    const bool desc = descending ? ((lane & s) == 0u) : ((lane & s) != 0u);
                    #pragma unroll
                    for (uint j = s >> 1; j > 0u; j >>= 1) {
                        const bool hi = ((lane & j) != 0u);
                        dspark_bitonic_cas_u64(k, ushort(j), desc ? hi : !hi);
                    }
                }
            }
            static inline __attribute__((always_inline)) void dspark_bitonic_merge32_u64(
                thread ulong& k, uint lane, bool descending) {
                #pragma unroll
                for (uint j = 16u; j > 0u; j >>= 1) {
                    const bool hi = ((lane & j) != 0u);
                    dspark_bitonic_cas_u64(k, ushort(j), descending ? hi : !hi);
                }
            }
            """ + "\n"

    private static let naxMetalHeader =
        Inkling2Scratch.metalSource + """
            #include <metal_tensor>
            #include <metal_cooperative_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            using namespace metal;
            using namespace mpp::tensor_ops;
            static inline __attribute__((always_inline)) uint dspark_q5_hi_expand(uint h4) {
                return ((h4 & 0xFu) * 0x10204080u) & 0x80808080u;
            }
            """ + "\n"

    /// Load-time GPU packer: 2-step LS affine int4 packed directly into M5 NAX `matmul2d(8, 32, 64)`
    /// right-hand cooperative tensor layout (`256` uints + `32` `half2` scales per `(n32, g)` tile).
    private static let packAffQ4NaxKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_pack_aff_q4_nax",
        inputNames: ["w"],
        outputNames: ["wq", "scales"],
        source: """
            constexpr uint NG = uint(K / 64);
            const uint tgx = threadgroup_position_in_grid.x;
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint n32 = tgx / NG, g = tgx % NG;
            if (n32 >= uint(N / 32)) return;
            alignas(16) threadgroup uchar tgQ[32][64];
            for (uint rr = 0u; rr < 8u; ++rr) {
                const uint rLoc = sg * 8u + rr;
                const uint myR = n32 * 32u + rLoc;
                const size_t wBase = size_t(myR) * uint(K) + size_t(g) * 64u + size_t(lane) * 2u;
                const float w0 = float(w[wBase]), w1 = float(w[wBase + 1u]);
                const float mn = simd_min(min(w0, w1)), mx = simd_max(max(w0, w1));
                float sc = float(half(max((mx - mn) / 15.0f, 1e-7f))), bi = float(half(mn));
                const float wm = simd_sum(w0 + w1) * (1.0f / 64.0f);
                uint q0 = 0u, q1 = 0u;
                if (mx > mn) {
                    #pragma unroll
                    for (int it = 0; it < 2; it++) {
                        const float inv = 1.0f / sc;
                        const float c0 = clamp(rint((w0 - bi) * inv), 0.0f, 15.0f);
                        const float c1 = clamp(rint((w1 - bi) * inv), 0.0f, 15.0f);
                        const float qm = simd_sum(c0 + c1) * (1.0f / 64.0f);
                        const float d0 = c0 - qm, d1 = c1 - qm;
                        const float den = simd_sum(fma(d0, d0, d1 * d1));
                        const float num = simd_sum(fma(w0 - wm, d0, (w1 - wm) * d1));
                        if (den > 1e-12f && num > 0.0f) {
                            const float ns = float(half(max(num / den, 1e-7f)));
                            const float nb = float(half(wm - ns * qm));
                            if (ns > 0.0f && isfinite(ns) && isfinite(nb)) { sc = ns; bi = nb; }
                        }
                    }
                    const float inv = 1.0f / sc;
                    q0 = uint(clamp(int(rint((w0 - bi) * inv)), 0, 15));
                    q1 = uint(clamp(int(rint((w1 - bi) * inv)), 0, 15));
                } else { sc = 0.0f; bi = mn; }
                tgQ[rLoc][lane * 2u] = uchar(q0);
                tgQ[rLoc][lane * 2u + 1u] = uchar(q1);
                if (lane == 0u) ((device half2*)scales)[(size_t(n32) * NG + g) * 32u + rLoc] = half2(half(sc), half(bi));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                constexpr auto desc = matmul2d_descriptor(8, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
                matmul2d<desc, execution_simdgroup> op;
                auto wCT = op.get_right_input_cooperative_tensor<bfloat, half, float>();
                uint4 q0v = uint4(0u), q1v = uint4(0u);
                #pragma unroll
                for (ushort p = 0; p < 4; ++p) {
                    uint e[16];
                    #pragma unroll
                    for (ushort j = 0; j < 16; ++j) {
                        auto ix = wCT.get_multidimensional_index(ushort(p * 16 + j));
                        e[j] = uint(tgQ[uint(ix[1])][uint(ix[0])]);
                    }
                    q0v[p] = e[0] | (e[2] << 4) | (e[4] << 8) | (e[6] << 12)
                           | (e[1] << 16) | (e[3] << 20) | (e[5] << 24) | (e[7] << 28);
                    q1v[p] = e[8] | (e[10] << 4) | (e[12] << 8) | (e[14] << 12)
                           | (e[9] << 16) | (e[11] << 20) | (e[13] << 24) | (e[15] << 28);
                }
                device uint* dst = wq + (size_t(n32) * NG + g) * 256u;
                ((device uint4*)dst)[lane] = q0v;
                ((device uint4*)(dst + 128u))[lane] = q1v;
            }
            threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, tgQ);
            """,
        header: naxMetalHeader)

    /// M5 NAX `matmul2d(8, 32, 64)` affine int4 GEMM (`bfloat x half -> float`) with fused `SiLU * up`
    /// epilogue (zero `xPrep`, zero `gSums`, zero `simd_shuffle_xor` on gate/up pairs).
    private static let naxAffQ4GemmKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_nax_aff_q4_gemm",
        inputNames: ["x", "wq", "scales"],
        outputNames: ["out"],
        source: """
            constexpr uint NG = uint(K / 64);
            const uint blk = threadgroup_position_in_grid.x;
            const uint sgid = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint n32 = blk * uint(SG) + sgid;
            if (n32 >= uint(N / 32)) return;
            const int m0 = int(threadgroup_position_in_grid.y) * 8;
            constexpr auto desc = matmul2d_descriptor(8, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tX(
                const_cast<device bfloat*>(x + size_t(m0) * uint(K)), dextents<int, 2>(int(K), 8));
            auto wCT = op.get_right_input_cooperative_tensor<bfloat, half, float>();
            auto cT = op.get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(tX)>, metal::remove_addrspace_t<decltype(wCT)>, float>();
            for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
            const uint rn0 = uint(wCT.get_multidimensional_index(ushort(0))[1]);
            const uint rn1 = uint(wCT.get_multidimensional_index(ushort(4))[1]);
            const uint rn2 = uint(wCT.get_multidimensional_index(ushort(8))[1]);
            const uint rn3 = uint(wCT.get_multidimensional_index(ushort(12))[1]);
            const device uint* wTile = wq + ulong(n32) * NG * 256u;
            const device half2* sTile = (const device half2*)scales + ulong(n32) * NG * 32u;
            uint4 q0C = ((const device uint4*)wTile)[lane];
            uint4 q1C = ((const device uint4*)(wTile + 128u))[lane];
            half2 sb0C = sTile[rn0], sb1C = sTile[rn1], sb2C = sTile[rn2], sb3C = sTile[rn3];
            const half2 b1024 = half2(-1024.0h), sc16 = half2(0.0625h), b64 = half2(-64.0h);
            #pragma clang loop unroll(disable)
            for (uint g = 0u; g < NG; ++g) {
                const uint4 q0 = q0C, q1 = q1C;
                const half2 sb0 = sb0C, sb1 = sb1C, sb2 = sb2C, sb3 = sb3C;
                if (g + 1u < NG) {
                    const device uint* gpN = wTile + ulong(g + 1u) * 256u;
                    q0C = ((const device uint4*)gpN)[lane];
                    q1C = ((const device uint4*)(gpN + 128u))[lane];
                    const device half2* spN = sTile + ulong(g + 1u) * 32u;
                    sb0C = spN[rn0]; sb1C = spN[rn1]; sb2C = spN[rn2]; sb3C = spN[rn3];
                }
                #define DSPARK_NAX_Q4_PAIR(U, V, SBA, SBB, BASE) { \
                    const half2 a0 = fma(as_type<half2>(((U) & 0x000F000Fu) | 0x64006400u) + b1024, half2((SBA).x), half2((SBA).y)); \
                    const half2 a1 = fma(fma(as_type<half2>(((U) & 0x00F000F0u) | 0x64006400u), sc16, b64), half2((SBA).x), half2((SBA).y)); \
                    const half2 b0 = fma(as_type<half2>(((V) & 0x000F000Fu) | 0x64006400u) + b1024, half2((SBB).x), half2((SBB).y)); \
                    const half2 b1 = fma(fma(as_type<half2>(((V) & 0x00F000F0u) | 0x64006400u), sc16, b64), half2((SBB).x), half2((SBB).y)); \
                    wCT[(BASE) + 0] = a0.x; wCT[(BASE) + 1] = a0.y; wCT[(BASE) + 2] = a1.x; wCT[(BASE) + 3] = a1.y; \
                    wCT[(BASE) + 4] = b0.x; wCT[(BASE) + 5] = b0.y; wCT[(BASE) + 6] = b1.x; wCT[(BASE) + 7] = b1.y; \
                }
                DSPARK_NAX_Q4_PAIR(q0.x, q0.x >> 8, sb0, sb1, 0)
                DSPARK_NAX_Q4_PAIR(q1.x, q1.x >> 8, sb2, sb3, 8)
                DSPARK_NAX_Q4_PAIR(q0.y, q0.y >> 8, sb0, sb1, 16)
                DSPARK_NAX_Q4_PAIR(q1.y, q1.y >> 8, sb2, sb3, 24)
                DSPARK_NAX_Q4_PAIR(q0.z, q0.z >> 8, sb0, sb1, 32)
                DSPARK_NAX_Q4_PAIR(q1.z, q1.z >> 8, sb2, sb3, 40)
                DSPARK_NAX_Q4_PAIR(q0.w, q0.w >> 8, sb0, sb1, 48)
                DSPARK_NAX_Q4_PAIR(q1.w, q1.w >> 8, sb2, sb3, 56)
                #undef DSPARK_NAX_Q4_PAIR
                auto sX = tX.slice<64, 8>(int(g * 64u), 0);
                op.run(sX, wCT, cT);
            }
            const auto c0 = cT.get_multidimensional_index(ushort(0));
            const uint myM = uint(c0[1]), myN0 = uint(c0[0]), myN1 = uint(cT.get_multidimensional_index(ushort(8))[0]);
            const size_t outRow = size_t(m0 + int(myM));
            if constexpr (SILU_MUL) {
                const uint oc0 = (n32 * 32u + myN0) >> 1u, oc1 = (n32 * 32u + myN1) >> 1u;
                const float g0 = cT[0], u0 = cT[1], g1 = cT[2], u1 = cT[3];
                const float g2 = cT[8], u2 = cT[9], g3 = cT[10], u3 = cT[11];
                out[outRow * uint(N / 2) + oc0]      = static_cast<bfloat>((g0 / (1.0f + exp(-g0))) * u0);
                out[outRow * uint(N / 2) + oc0 + 1u] = static_cast<bfloat>((g1 / (1.0f + exp(-g1))) * u1);
                out[outRow * uint(N / 2) + oc1]      = static_cast<bfloat>((g2 / (1.0f + exp(-g2))) * u2);
                out[outRow * uint(N / 2) + oc1 + 1u] = static_cast<bfloat>((g3 / (1.0f + exp(-g3))) * u3);
            } else {
                const uint row0 = n32 * 32u;
                #pragma unroll
                for (ushort j = 0; j < 4; ++j) {
                    out[outRow * uint(N) + row0 + myN0 + j] = static_cast<bfloat>(cT[j]);
                    out[outRow * uint(N) + row0 + myN1 + j] = static_cast<bfloat>(cT[8 + j]);
                }
            }
            """,
        header: naxMetalHeader)

    /// Load-time GPU packer: 1-step LS symmetric int5 packed directly into M5 NAX `matmul2d(8, 32, 64)`
    /// right-hand cooperative tensor layout (`320` uints + `32` `half` scales per `(n32, g)` tile).
    private static let packSymQ5NaxKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_pack_sym_q5_nax",
        inputNames: ["w"],
        outputNames: ["wq", "scales"],
        source: """
            constexpr uint NG = uint(K / 64);
            const uint tgx = threadgroup_position_in_grid.x;
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint n32 = tgx / NG, g = tgx % NG;
            if (n32 >= uint(N / 32)) return;
            alignas(16) threadgroup char tgQ[32][64];
            for (uint rr = 0u; rr < 8u; ++rr) {
                const uint rLoc = sg * 8u + rr;
                const uint myR = n32 * 32u + rLoc;
                const size_t wBase = size_t(myR) * uint(K) + size_t(g) * 64u + size_t(lane) * 2u;
                const float w0 = float(w[wBase]), w1 = float(w[wBase + 1u]);
                const float amax = simd_max(max(abs(w0), abs(w1)));
                float sc = 0.0f; int q0 = 0, q1 = 0;
                if (amax > 0.0f && isfinite(amax)) {
                    float s0 = float(half(max(amax / 15.0f, 1e-7f) * 0.125f)) * 8.0f;
                    float bestSc = s0, inv0 = 1.0f / s0;
                    int c0 = clamp(int(rint(w0 * inv0)), -15, 15), c1 = clamp(int(rint(w1 * inv0)), -15, 15);
                    float d0 = w0 - float(c0) * s0, d1 = w1 - float(c1) * s0;
                    float bestErr = simd_sum(d0 * d0 + d1 * d1);
                    float s1 = float(half(max((amax * 0.90f) / 15.0f, 1e-7f) * 0.125f)) * 8.0f;
                    if (s1 > 0.0f) {
                        float inv1 = 1.0f / s1;
                        int a0 = clamp(int(rint(w0 * inv1)), -15, 15), a1 = clamp(int(rint(w1 * inv1)), -15, 15);
                        float e0 = w0 - float(a0) * s1, e1 = w1 - float(a1) * s1;
                        float err1 = simd_sum(e0 * e0 + e1 * e1);
                        if (err1 < bestErr) { bestErr = err1; bestSc = s1; c0 = a0; c1 = a1; }
                    }
                    float num = simd_sum(w0 * float(c0) + w1 * float(c1));
                    float den = simd_sum(float(c0 * c0 + c1 * c1));
                    if (den > 0.0f) {
                        float sLs = float(half(max(num / den, 1e-7f) * 0.125f)) * 8.0f;
                        if (sLs > 0.0f) {
                            float invL = 1.0f / sLs;
                            int b0 = clamp(int(rint(w0 * invL)), -15, 15), b1 = clamp(int(rint(w1 * invL)), -15, 15);
                            float f0 = w0 - float(b0) * sLs, f1 = w1 - float(b1) * sLs;
                            if (simd_sum(f0 * f0 + f1 * f1) < bestErr) { bestSc = sLs; c0 = b0; c1 = b1; }
                        }
                    }
                    sc = bestSc; q0 = c0; q1 = c1;
                }
                tgQ[rLoc][lane * 2u] = char(q0);
                tgQ[rLoc][lane * 2u + 1u] = char(q1);
                if (lane == 0u) scales[(size_t(n32) * NG + g) * 32u + rLoc] = half(sc * 0.125f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                constexpr auto desc = matmul2d_descriptor(8, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
                matmul2d<desc, execution_simdgroup> op;
                auto wCT = op.get_right_input_cooperative_tensor<bfloat, half, float>();
                uint4 lo0 = uint4(0u), lo1 = uint4(0u);
                uint2 hi = uint2(0u);
                #pragma unroll
                for (ushort p = 0; p < 4; ++p) {
                    uint l0 = 0u, l1 = 0u, h0 = 0u, h1 = 0u;
                    #pragma unroll
                    for (ushort k = 0; k < 4; ++k) {
                        auto i0 = wCT.get_multidimensional_index(ushort(p * 16 + 0 + k));
                        auto i1 = wCT.get_multidimensional_index(ushort(p * 16 + 4 + k));
                        auto i2 = wCT.get_multidimensional_index(ushort(p * 16 + 8 + k));
                        auto i3 = wCT.get_multidimensional_index(ushort(p * 16 + 12 + k));
                        int q0 = int(tgQ[uint(i0[1])][uint(i0[0])]);
                        int q1 = int(tgQ[uint(i1[1])][uint(i1[0])]);
                        int q2 = int(tgQ[uint(i2[1])][uint(i2[0])]);
                        int q3 = int(tgQ[uint(i3[1])][uint(i3[0])]);
                        l0 |= (uint(q0 & 0xF) | (uint(q1 & 0xF) << 4)) << (uint(k) * 8u);
                        l1 |= (uint(q2 & 0xF) | (uint(q3 & 0xF) << 4)) << (uint(k) * 8u);
                        h0 |= (uint((q0 >> 4) & 1) << uint(k)) | (uint((q1 >> 4) & 1) << (4u + uint(k)));
                        h1 |= (uint((q2 >> 4) & 1) << uint(k)) | (uint((q3 >> 4) & 1) << (4u + uint(k)));
                    }
                    lo0[p] = l0; lo1[p] = l1;
                    hi.x |= h0 << (uint(p) * 8u);
                    hi.y |= h1 << (uint(p) * 8u);
                }
                device uint* dst = wq + (size_t(n32) * NG + g) * 320u;
                ((device uint4*)dst)[lane] = lo0;
                ((device uint4*)(dst + 128u))[lane] = lo1;
                ((device uint2*)(dst + 256u))[lane] = hi;
            }
            threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, tgQ);
            """,
        header: naxMetalHeader)

    /// M5 NAX `matmul2d(8, 32, 64)` symmetric int5 GEMM (`bfloat x half -> float`, `SK = 4` for `K=9216`).
    private static let naxSymQ5GemmKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_nax_sym_q5_gemm",
        inputNames: ["x", "wq", "scales"],
        outputNames: ["out"],
        source: """
            static_assert(K % 64 == 0 && N % 32 == 0, "naxSymQ5 requires K % 64 == 0 and N % 32 == 0");
            static_assert(SK >= 1 && SK <= 8, "naxSymQ5 requires SK in 1...8");
            constexpr uint NG = uint(K / 64);
            const uint n32 = threadgroup_position_in_grid.x;
            if (n32 >= uint(N / 32)) return;
            const uint sgid = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint tid = thread_index_in_threadgroup;
            const int m0 = int(threadgroup_position_in_grid.y) * 8;
            constexpr auto desc = matmul2d_descriptor(8, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tX(
                const_cast<device bfloat*>(x + size_t(m0) * uint(K)), dextents<int, 2>(int(K), 8));
            auto wCT = op.get_right_input_cooperative_tensor<bfloat, half, float>();
            auto cT = op.get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(tX)>, metal::remove_addrspace_t<decltype(wCT)>, float>();
            for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
            if (sgid < NG) {
                const uint rn0 = uint(wCT.get_multidimensional_index(ushort(0))[1]);
                const uint rn1 = uint(wCT.get_multidimensional_index(ushort(4))[1]);
                const uint rn2 = uint(wCT.get_multidimensional_index(ushort(8))[1]);
                const uint rn3 = uint(wCT.get_multidimensional_index(ushort(12))[1]);
                const device uint* wTile = wq + ulong(n32) * NG * 320u;
                const device half* sTile = scales + ulong(n32) * NG * 32u;
                const device uint* gp0 = wTile + ulong(sgid) * 320u;
                uint4 lo0C = ((const device uint4*)gp0)[lane];
                uint4 lo1C = ((const device uint4*)(gp0 + 128u))[lane];
                uint2 hiC = ((const device uint2*)(gp0 + 256u))[lane];
                const device half* sp0 = sTile + ulong(sgid) * 32u;
                half4 scC = half4(sp0[rn0], sp0[rn1], sp0[rn2], sp0[rn3]);
                #pragma clang loop unroll(disable)
                for (uint g = sgid; g < NG; g += uint(SK)) {
                    const uint4 lo0 = lo0C, lo1 = lo1C;
                    const uint2 hi = hiC;
                    const half4 sc = scC;
                    const uint gN = g + uint(SK);
                    if (gN < NG) {
                        const device uint* gpN = wTile + ulong(gN) * 320u;
                        lo0C = ((const device uint4*)gpN)[lane];
                        lo1C = ((const device uint4*)(gpN + 128u))[lane];
                        hiC = ((const device uint2*)(gpN + 256u))[lane];
                        const device half* spN = sTile + ulong(gN) * 32u;
                        scC = half4(spN[rn0], spN[rn1], spN[rn2], spN[rn3]);
                    }
                    #define DSPARK_NAX_Q5_PART(L0, L1, H0, H1, BASE) { \
                        const half4 r0 = half4(as_type<char4>(((L0 << 3) & 0x78787878u) | dspark_q5_hi_expand((H0) & 0xFu))) * sc.x; \
                        const half4 r1 = half4(as_type<char4>(((L0 >> 1) & 0x78787878u) | dspark_q5_hi_expand(((H0) >> 4) & 0xFu))) * sc.y; \
                        const half4 r2 = half4(as_type<char4>(((L1 << 3) & 0x78787878u) | dspark_q5_hi_expand((H1) & 0xFu))) * sc.z; \
                        const half4 r3 = half4(as_type<char4>(((L1 >> 1) & 0x78787878u) | dspark_q5_hi_expand(((H1) >> 4) & 0xFu))) * sc.w; \
                        wCT[(BASE) + 0] = r0.x; wCT[(BASE) + 1] = r0.y; wCT[(BASE) + 2] = r0.z; wCT[(BASE) + 3] = r0.w; \
                        wCT[(BASE) + 4] = r1.x; wCT[(BASE) + 5] = r1.y; wCT[(BASE) + 6] = r1.z; wCT[(BASE) + 7] = r1.w; \
                        wCT[(BASE) + 8] = r2.x; wCT[(BASE) + 9] = r2.y; wCT[(BASE) + 10] = r2.z; wCT[(BASE) + 11] = r2.w; \
                        wCT[(BASE) + 12] = r3.x; wCT[(BASE) + 13] = r3.y; wCT[(BASE) + 14] = r3.z; wCT[(BASE) + 15] = r3.w; \
                    }
                    DSPARK_NAX_Q5_PART(lo0.x, lo1.x, hi.x,       hi.y,       0)
                    DSPARK_NAX_Q5_PART(lo0.y, lo1.y, hi.x >> 8,  hi.y >> 8,  16)
                    DSPARK_NAX_Q5_PART(lo0.z, lo1.z, hi.x >> 16, hi.y >> 16, 32)
                    DSPARK_NAX_Q5_PART(lo0.w, lo1.w, hi.x >> 24, hi.y >> 24, 48)
                    #undef DSPARK_NAX_Q5_PART
                    auto sX = tX.slice<64, 8>(int(g * 64u), 0);
                    op.run(sX, wCT, cT);
                }
            }
            const auto c0 = cT.get_multidimensional_index(ushort(0));
            const uint myM = uint(c0[1]), myN0 = uint(c0[0]), myN1 = uint(cT.get_multidimensional_index(ushort(8))[0]);
            if constexpr (SK == 1) {
                const size_t outRow = size_t(m0 + int(myM));
                const uint row0 = n32 * 32u;
                #pragma unroll
                for (ushort j = 0; j < 4; ++j) {
                    out[outRow * uint(N) + row0 + myN0 + j] = static_cast<bfloat>(cT[j]);
                    out[outRow * uint(N) + row0 + myN1 + j] = static_cast<bfloat>(cT[8 + j]);
                }
            } else {
                alignas(16) threadgroup float redBuf[SK * 256u];
                threadgroup float* mine = redBuf + sgid * 256u;
                #pragma unroll
                for (ushort j = 0; j < 4; ++j) {
                    mine[myM * 32u + myN0 + j] = cT[j];
                    mine[myM * 32u + myN1 + j] = cT[8 + j];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = tid; e < 256u; e += uint(SK) * 32u) {
                    const uint m = e >> 5u, col = e & 31u;
                    float sum = redBuf[e];
                    #pragma unroll
                    for (uint s = 1u; s < uint(SK); ++s) sum += redBuf[s * 256u + e];
                    out[size_t(m0 + int(m)) * uint(N) + n32 * 32u + col] = static_cast<bfloat>(sum);
                    // SK * 32 threads: only this thread reads the partials of e. Zero them
                    // after the read; the barrier above ordered every write before it.
                    #pragma unroll
                    for (uint s = 0u; s < uint(SK); ++s) threadgroup_zero_owned(redBuf, s * 256u + e);
                }
            }
            """,
        header: naxMetalHeader)

    /// Load-time GPU packer: 2-step LS affine int4 (`0...15`, interleaved `half2(scale, bias)`)
    /// in half2-bit-trick layout, optional 8-row `TILED` coalesced 256B `uint2` MMA burst layout.
    private static let packAffQ4Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_pack_aff_q4",
        inputNames: ["w"],
        outputNames: ["wq", "scales"],
        source: """
            constexpr uint NG = uint(K / 64);
            const uint gIdx = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            if (gIdx >= uint(N) * NG) return;
            const uint lane = thread_index_in_simdgroup;
            const size_t wBase = size_t(gIdx) * 64u + size_t(lane) * 2u;
            const float w0 = float(w[wBase]), w1 = float(w[wBase + 1u]);
            const float mn = simd_min(min(w0, w1)), mx = simd_max(max(w0, w1));
            float sc = float(half(max((mx - mn) / 15.0f, 1e-7f))), bi = float(half(mn));
            const float wm = simd_sum(w0 + w1) * (1.0f / 64.0f);
            uint q0 = 0u, q1 = 0u;
            if (mx > mn) {
                #pragma unroll
                for (int it = 0; it < 2; it++) {
                    const float inv = 1.0f / sc;
                    const float c0 = clamp(rint((w0 - bi) * inv), 0.0f, 15.0f);
                    const float c1 = clamp(rint((w1 - bi) * inv), 0.0f, 15.0f);
                    const float qm = simd_sum(c0 + c1) * (1.0f / 64.0f);
                    const float d0 = c0 - qm, d1 = c1 - qm;
                    const float den = simd_sum(fma(d0, d0, d1 * d1));
                    const float num = simd_sum(fma(w0 - wm, d0, (w1 - wm) * d1));
                    if (den > 1e-12f && num > 0.0f) {
                        const float ns = float(half(max(num / den, 1e-7f)));
                        const float nb = float(half(wm - ns * qm));
                        if (ns > 0.0f && isfinite(ns) && isfinite(nb)) { sc = ns; bi = nb; }
                    }
                }
                const float inv = 1.0f / sc;
                q0 = uint(clamp(int(rint((w0 - bi) * inv)), 0, 15));
                q1 = uint(clamp(int(rint((w1 - bi) * inv)), 0, 15));
            } else { sc = 0.0f; bi = mn; }
            const uint k = lane & 3u;
            uint part = (q0 << (4u * k)) | (q1 << (16u + 4u * k));
            part |= simd_shuffle_xor(part, 1); part |= simd_shuffle_xor(part, 2);
            if constexpr (TILED) {
                const uint other = simd_shuffle_xor(part, 16);
                if (lane < 16u && k == 0u) {
                    const uint row = gIdx / NG, g = gIdx % NG, tile = row >> 3, fm = row & 7u;
                    ((device uint2*)wq)[(size_t(tile) * NG + g) * 32u + fm * 4u + (lane >> 2)] = uint2(part, other);
                }
            } else if (k == 0u) {
                wq[size_t(gIdx) * 8u + (lane >> 2)] = part;
            }
            if (lane == 0u) ((device half2*)scales)[gIdx] = half2(half(sc), half(bi));
            """)

    /// Zero-shuffle `half2` bit-trick (`0x64006400u`) affine int4 GEMM with 8-row `TILED` coalesced
    /// 256B `uint2` bursts (`NSG = 4`, 44-50 GPR, 0 B spill, any M via tgid.y).
    private static let affQ4GemmKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_aff_q4_gemm",
        inputNames: ["x", "wq", "scales"],
        outputNames: ["out"],
        source: """
            static_assert(!(SILU_MUL && SK > 1), "affQ4Gemm SILU_MUL requires SK == 1");
            const int M = int(x_shape[0]), m0 = int(threadgroup_position_in_grid.y) * 8, mRem = min(8, M - m0);
            const uint lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup), ks = sg % SK, ns = sg / SK;
            const int nb = int(threadgroup_position_in_grid.x) * 8 * NSG + ns * 8, valid = nb < N ? min(8, N - nb) : 0;
            alignas(16) threadgroup float buf[SK > 1 ? SK * NSG * 64 : 1];
            threadgroup float* mine = buf + (ks * NSG + ns) * 64;
            const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u;
            const uint xo0 = uint(m0 + min(fn, mRem - 1)) * uint(K), xo1 = uint(m0 + min(fn + 1, mRem - 1)) * uint(K);
            if (valid > 0) {
                const int row = nb + min(fm, valid - 1);
                const device uint* wRow = wq + size_t(row) * (K / 8);
                const device uint2* wTile2 = (const device uint2*)wq + size_t(nb >> 3) * (K / 64) * 32u + uint(fm) * 4u + q;
                const device half2* sbRow = (const device half2*)scales + size_t(row) * (K / 64);
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                const half2 bias0 = half2(-1024.0h), sc1 = half2(0.0625h), bias1 = half2(-64.0h);
                constexpr int NG = K / 64;
                if (ks < NG) {
                    half2 sbCur = sbRow[ks];
                    uint2 uCur = TILED ? wTile2[uint(ks) * 32u] : uint2(0u);
                    #pragma clang loop unroll(disable)
                    for (int g = ks; g < NG; g += SK) {
                        const half2 sb = sbCur;
                        const uint2 u01 = uCur;
                        const int gNext = g + SK;
                        if (gNext < NG) {
                            sbCur = sbRow[gNext];
                            if constexpr (TILED) uCur = wTile2[uint(gNext) * 32u];
                        }
                        simdgroup_float8x8 part = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        half2 sx = half2(0.0h);
                        #pragma unroll
                        for (int half_ = 0; half_ < 2; half_++) {
                            const uint u = TILED ? ((half_ == 0) ? u01.x : u01.y) : wRow[(g * 2 + half_) * 4 + int(q)];
                            const uint v = u >> 8;
                            const half2 a0 = as_type<half2>((u & 0x000F000Fu) | 0x64006400u) + bias0;
                            const half2 a1 = fma(as_type<half2>((u & 0x00F000F0u) | 0x64006400u), sc1, bias1);
                            const half2 a2 = as_type<half2>((v & 0x000F000Fu) | 0x64006400u) + bias0;
                            const half2 a3 = fma(as_type<half2>((v & 0x00F000F0u) | 0x64006400u), sc1, bias1);
                            simdgroup_matrix<half, 8, 8> A0, A1, A2, A3, B0, B1, B2, B3;
                            A0.thread_elements()[0] = a0.x; A0.thread_elements()[1] = a0.y;
                            A1.thread_elements()[0] = a1.x; A1.thread_elements()[1] = a1.y;
                            A2.thread_elements()[0] = a2.x; A2.thread_elements()[1] = a2.y;
                            A3.thread_elements()[0] = a3.x; A3.thread_elements()[1] = a3.y;
                            const int kx = (g * 2 + half_) * 32 + (fm / 2) * 8;
                            const uint4 xu = *((const device uint4*)(x + xo0 + kx)), xv = *((const device uint4*)(x + xo1 + kx));
                            const half2 b0 = half2(half(as_type<bfloat16_t>(ushort(xu.x >> sh))), half(as_type<bfloat16_t>(ushort(xv.x >> sh))));
                            const half2 b1 = half2(half(as_type<bfloat16_t>(ushort(xu.y >> sh))), half(as_type<bfloat16_t>(ushort(xv.y >> sh))));
                            const half2 b2 = half2(half(as_type<bfloat16_t>(ushort(xu.z >> sh))), half(as_type<bfloat16_t>(ushort(xv.z >> sh))));
                            const half2 b3 = half2(half(as_type<bfloat16_t>(ushort(xu.w >> sh))), half(as_type<bfloat16_t>(ushort(xv.w >> sh))));
                            sx += (b0 + b1) + (b2 + b3);
                            B0.thread_elements()[0] = b0.x; B0.thread_elements()[1] = b0.y;
                            B1.thread_elements()[0] = b1.x; B1.thread_elements()[1] = b1.y;
                            B2.thread_elements()[0] = b2.x; B2.thread_elements()[1] = b2.y;
                            B3.thread_elements()[0] = b3.x; B3.thread_elements()[1] = b3.y;
                            simdgroup_multiply_accumulate(part, A0, B0, part); simdgroup_multiply_accumulate(part, A1, B1, part);
                            simdgroup_multiply_accumulate(part, A2, B2, part); simdgroup_multiply_accumulate(part, A3, B3, part);
                        }
                        sx += simd_shuffle_xor(sx, 2); sx += simd_shuffle_xor(sx, 4); sx += simd_shuffle_xor(sx, 16);
                        acc.thread_elements()[0] = fma(float(sb.y), float(sx.x), fma(float(sb.x), part.thread_elements()[0], acc.thread_elements()[0]));
                        acc.thread_elements()[1] = fma(float(sb.y), float(sx.y), fma(float(sb.x), part.thread_elements()[1], acc.thread_elements()[1]));
                    }
                }
                if constexpr (SK == 1) {
                    const float v0 = acc.thread_elements()[0], v1 = acc.thread_elements()[1];
                    if constexpr (SILU_MUL) {
                        const float u0 = simd_shuffle_xor(v0, 2), u1 = simd_shuffle_xor(v1, 2);
                        if ((fm & 1) == 0 && fm + 1 < valid) {
                            const int oc = (nb + fm) >> 1;
                            if (m0 + fn < M) out[size_t(m0 + fn) * (N / 2) + oc] = static_cast<bfloat16_t>((v0 / (1.0f + exp(-v0))) * u0);
                            if (m0 + fn + 1 < M) out[size_t(m0 + fn + 1) * (N / 2) + oc] = static_cast<bfloat16_t>((v1 / (1.0f + exp(-v1))) * u1);
                        }
                    } else if (fm < valid) {
                        const int orow = nb + fm;
                        if (m0 + fn < M) out[size_t(m0 + fn) * N + orow] = static_cast<bfloat16_t>(v0);
                        if (m0 + fn + 1 < M) out[size_t(m0 + fn + 1) * N + orow] = static_cast<bfloat16_t>(v1);
                    }
                } else { simdgroup_store(acc, mine, 8); }
            }
            if constexpr (SK > 1) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int e = int(thread_index_in_threadgroup); e < NSG * 64; e += int(threads_per_threadgroup.x)) {
                    const int c = e & 7, nl = (e >> 3) & 7, sn = e >> 6, orow = int(threadgroup_position_in_grid.x) * 8 * NSG + sn * 8 + nl;
                    const int at = nl * 8 + c;
                    if (m0 + c < M && orow < N) {
                        float val = buf[sn * 64 + at];
                        #pragma unroll
                        for (int s = 1; s < SK; s++) val += buf[(s * NSG + sn) * 64 + at];
                        out[size_t(m0 + c) * N + orow] = static_cast<bfloat16_t>(val);
                    }
                    // Only this thread reads the SK partials of e, buf[s * NSG * 64 + e]; the
                    // barrier above ordered every write before it. Zero them after the read.
                    #pragma unroll
                    for (int s = 0; s < SK; s++) threadgroup_zero_owned(buf, uint(s * NSG * 64 + e));
                }
            }
            """,
        header: metalHeader)

    /// 0-ULP input preparation for `affQ4GemmPreparedKernel`: converts bf16 activations once per
    /// `(mTile, group)` into lane-aligned `half4` tiles and precomputes the per-group `half2` sums.
    private static let prepareAffQ4InputKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_prep_aff_q4_in",
        inputNames: ["x"],
        outputNames: ["xPrep", "gSums"],
        source: """
            constexpr int NG = K / 64;
            const int g = int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup);
            if (g >= NG) return;
            const int M = int(x_shape[0]);
            const int mTile = int(threadgroup_position_in_grid.y), m0 = mTile * 8, mRem = min(8, M - m0);
            const uint lane = thread_index_in_simdgroup;
            const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u;
            const uint xo0 = uint(m0 + min(fn, mRem - 1)) * uint(K), xo1 = uint(m0 + min(fn + 1, mRem - 1)) * uint(K);
            device half4* xp4 = (device half4*)xPrep;
            device half2* gs2 = (device half2*)gSums;
            half2 sx = half2(0.0h);
            #pragma unroll
            for (int half_ = 0; half_ < 2; half_++) {
                const int kx = (g * 2 + half_) * 32 + (fm / 2) * 8;
                const uint4 xu = *((const device uint4*)(x + xo0 + kx)), xv = *((const device uint4*)(x + xo1 + kx));
                const half2 b0 = half2(half(as_type<bfloat16_t>(ushort(xu.x >> sh))), half(as_type<bfloat16_t>(ushort(xv.x >> sh))));
                const half2 b1 = half2(half(as_type<bfloat16_t>(ushort(xu.y >> sh))), half(as_type<bfloat16_t>(ushort(xv.y >> sh))));
                const half2 b2 = half2(half(as_type<bfloat16_t>(ushort(xu.z >> sh))), half(as_type<bfloat16_t>(ushort(xv.z >> sh))));
                const half2 b3 = half2(half(as_type<bfloat16_t>(ushort(xu.w >> sh))), half(as_type<bfloat16_t>(ushort(xv.w >> sh))));
                sx += (b0 + b1) + (b2 + b3);
                const size_t base = ((size_t(mTile) * NG + g) * 2u + half_) * 64u + size_t(lane) * 2u;
                xp4[base + 0u] = half4(b0.x, b0.y, b1.x, b1.y);
                xp4[base + 1u] = half4(b2.x, b2.y, b3.x, b3.y);
            }
            sx += simd_shuffle_xor(sx, 2); sx += simd_shuffle_xor(sx, 4); sx += simd_shuffle_xor(sx, 16);
            if (fm == 0) gs2[(size_t(mTile) * NG + g) * 4u + q] = sx;
            """,
        header: metalHeader)

    /// Prepared-input tiled affine int4 GEMM: consumes pre-packed `half4` tiles and `gSums` from
    /// `prepareAffQ4InputKernel`, removing per-TG bf16->half unpacking and `simd_shuffle_xor` sums.
    private static let affQ4GemmPreparedKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_aff_q4_gemm_prep",
        inputNames: ["xPrep", "gSums", "wq", "scales"],
        outputNames: ["out"],
        source: """
            static_assert(!(SILU_MUL && SK > 1), "affQ4GemmPrepared SILU_MUL requires SK == 1");
            constexpr int M = M_VAL;
            const int mTile = int(threadgroup_position_in_grid.y), m0 = mTile * 8;
            const uint lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup), ks = sg % SK, ns = sg / SK;
            const int nb = int(threadgroup_position_in_grid.x) * 8 * NSG + ns * 8, valid = nb < N ? min(8, N - nb) : 0;
            alignas(16) threadgroup float buf[SK > 1 ? SK * NSG * 64 : 1];
            threadgroup float* mine = buf + (ks * NSG + ns) * 64;
            const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint q = uint(fn >> 1);
            if (valid > 0) {
                const int row = nb + min(fm, valid - 1);
                const device uint2* wTile2 = (const device uint2*)wq + size_t(nb >> 3) * (K / 64) * 32u + uint(fm) * 4u + q;
                const device half2* sbRow = (const device half2*)scales + size_t(row) * (K / 64);
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                const half2 bias0 = half2(-1024.0h), sc1 = half2(0.0625h), bias1 = half2(-64.0h);
                constexpr int NG = K / 64;
                const device half4* xpBase = ((const device half4*)xPrep) + size_t(mTile) * NG * 128u + size_t(lane) * 2u;
                const device half2* gsBase = ((const device half2*)gSums) + size_t(mTile) * NG * 4u + q;
                if (ks < NG) {
                    half2 sbCur = sbRow[ks];
                    uint2 uCur = wTile2[uint(ks) * 32u];
                    #pragma clang loop unroll(disable)
                    for (int g = ks; g < NG; g += SK) {
                        const half2 sb = sbCur;
                        const uint2 u01 = uCur;
                        const int gNext = g + SK;
                        if (gNext < NG) {
                            sbCur = sbRow[gNext];
                            uCur = wTile2[uint(gNext) * 32u];
                        }
                        simdgroup_float8x8 part = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        const device half4* xg = xpBase + size_t(g) * 128u;
                        #pragma unroll
                        for (int half_ = 0; half_ < 2; half_++) {
                            const uint u = (half_ == 0) ? u01.x : u01.y;
                            const uint v = u >> 8;
                            const half2 a0 = as_type<half2>((u & 0x000F000Fu) | 0x64006400u) + bias0;
                            const half2 a1 = fma(as_type<half2>((u & 0x00F000F0u) | 0x64006400u), sc1, bias1);
                            const half2 a2 = as_type<half2>((v & 0x000F000Fu) | 0x64006400u) + bias0;
                            const half2 a3 = fma(as_type<half2>((v & 0x00F000F0u) | 0x64006400u), sc1, bias1);
                            simdgroup_matrix<half, 8, 8> A0, A1, A2, A3, B0, B1, B2, B3;
                            A0.thread_elements()[0] = a0.x; A0.thread_elements()[1] = a0.y;
                            A1.thread_elements()[0] = a1.x; A1.thread_elements()[1] = a1.y;
                            A2.thread_elements()[0] = a2.x; A2.thread_elements()[1] = a2.y;
                            A3.thread_elements()[0] = a3.x; A3.thread_elements()[1] = a3.y;
                            const half4 b01 = xg[half_ * 64 + 0], b23 = xg[half_ * 64 + 1];
                            B0.thread_elements()[0] = b01.x; B0.thread_elements()[1] = b01.y;
                            B1.thread_elements()[0] = b01.z; B1.thread_elements()[1] = b01.w;
                            B2.thread_elements()[0] = b23.x; B2.thread_elements()[1] = b23.y;
                            B3.thread_elements()[0] = b23.z; B3.thread_elements()[1] = b23.w;
                            simdgroup_multiply_accumulate(part, A0, B0, part); simdgroup_multiply_accumulate(part, A1, B1, part);
                            simdgroup_multiply_accumulate(part, A2, B2, part); simdgroup_multiply_accumulate(part, A3, B3, part);
                        }
                        const half2 sx = gsBase[size_t(g) * 4u];
                        acc.thread_elements()[0] = fma(float(sb.y), float(sx.x), fma(float(sb.x), part.thread_elements()[0], acc.thread_elements()[0]));
                        acc.thread_elements()[1] = fma(float(sb.y), float(sx.y), fma(float(sb.x), part.thread_elements()[1], acc.thread_elements()[1]));
                    }
                }
                if constexpr (SK == 1) {
                    const float v0 = acc.thread_elements()[0], v1 = acc.thread_elements()[1];
                    if constexpr (SILU_MUL) {
                        const float u0 = simd_shuffle_xor(v0, 2), u1 = simd_shuffle_xor(v1, 2);
                        if ((fm & 1) == 0 && fm + 1 < valid) {
                            const int oc = (nb + fm) >> 1;
                            if (m0 + fn < M) out[size_t(m0 + fn) * (N / 2) + oc] = static_cast<bfloat16_t>((v0 / (1.0f + exp(-v0))) * u0);
                            if (m0 + fn + 1 < M) out[size_t(m0 + fn + 1) * (N / 2) + oc] = static_cast<bfloat16_t>((v1 / (1.0f + exp(-v1))) * u1);
                        }
                    } else if (fm < valid) {
                        const int orow = nb + fm;
                        if (m0 + fn < M) out[size_t(m0 + fn) * N + orow] = static_cast<bfloat16_t>(v0);
                        if (m0 + fn + 1 < M) out[size_t(m0 + fn + 1) * N + orow] = static_cast<bfloat16_t>(v1);
                    }
                } else { simdgroup_store(acc, mine, 8); }
            }
            if constexpr (SK > 1) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int e = int(thread_index_in_threadgroup); e < NSG * 64; e += int(threads_per_threadgroup.x)) {
                    const int c = e & 7, nl = (e >> 3) & 7, sn = e >> 6, orow = int(threadgroup_position_in_grid.x) * 8 * NSG + sn * 8 + nl;
                    const int at = nl * 8 + c;
                    if (m0 + c < M && orow < N) {
                        float val = buf[sn * 64 + at];
                        #pragma unroll
                        for (int s = 1; s < SK; s++) val += buf[(s * NSG + sn) * 64 + at];
                        out[size_t(m0 + c) * N + orow] = static_cast<bfloat16_t>(val);
                    }
                    // Only this thread reads the SK partials of e, buf[s * NSG * 64 + e]; the
                    // barrier above ordered every write before it. Zero them after the read.
                    #pragma unroll
                    for (int s = 0; s < SK; s++) threadgroup_zero_owned(buf, uint(s * NSG * 64 + e));
                }
            }
            """,
        header: metalHeader)

    /// Coalesced `uint` 128B-burst affine int4 GEMV (`M = 1...4`, hoisted `half4` unpack, 0 B TG/spill).
    private static let affQ4GemvKernel = makeAffQ4GemvKernel(touch: false)
    private static let affQ4GemvTouchKernel = makeAffQ4GemvKernel(touch: true)

    private static func makeAffQ4GemvKernel(touch: Bool) -> MLXFast.MLXFastKernel {
        let source = """
            const int rBase = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 2;
            if (rBase >= N) return;
            const uint lane = thread_index_in_simdgroup;
            const int r0 = rBase, r1 = min(rBase + 1, N - 1);
            const device uint *w0p = wq + size_t(r0) * (K / 8), *w1p = wq + size_t(r1) * (K / 8);
            const device half2 *s0p = (const device half2*)scales + size_t(r0) * (K / 64), *s1p = (const device half2*)scales + size_t(r1) * (K / 64);
            const device uint4* x4 = (const device uint4*)x;
            const half2 bias0 = half2(-1024.0h), sc1 = half2(0.0625h), bias1 = half2(-64.0h);
            float acc0[M_CONST], acc1[M_CONST];
            for (int m = 0; m < M_CONST; m++) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
            constexpr int K8 = K / 8;
            if (int(lane) < K8) {
                half2 sb0Cur = s0p[lane >> 3], sb1Cur = s1p[lane >> 3];
                uint u0Cur = w0p[lane], u1Cur = w1p[lane];
                #pragma clang loop unroll(disable)
                for (int i = int(lane); i < K8; i += 32) {
                    const half2 sb0 = sb0Cur, sb1 = sb1Cur;
                    const uint u0 = u0Cur, u1 = u1Cur;
                    const int iN = i + 32;
                    if (iN < K8) { sb0Cur = s0p[iN >> 3]; sb1Cur = s1p[iN >> 3]; u0Cur = w0p[iN]; u1Cur = w1p[iN]; }
                    const uint v0 = u0 >> 8, v1 = u1 >> 8;
                    const half2 a0 = as_type<half2>((u0 & 0x000F000Fu) | 0x64006400u) + bias0;
                    const half2 a1 = fma(as_type<half2>((u0 & 0x00F000F0u) | 0x64006400u), sc1, bias1);
                    const half2 a2 = as_type<half2>((v0 & 0x000F000Fu) | 0x64006400u) + bias0;
                    const half2 a3 = fma(as_type<half2>((v0 & 0x00F000F0u) | 0x64006400u), sc1, bias1);
                    const float4 w0lo = float4(half4(a0.x, a0.y, a1.x, a1.y)), w0hi = float4(half4(a2.x, a2.y, a3.x, a3.y));
                    const half2 b0 = as_type<half2>((u1 & 0x000F000Fu) | 0x64006400u) + bias0;
                    const half2 b1 = fma(as_type<half2>((u1 & 0x00F000F0u) | 0x64006400u), sc1, bias1);
                    const half2 b2 = as_type<half2>((v1 & 0x000F000Fu) | 0x64006400u) + bias0;
                    const half2 b3 = fma(as_type<half2>((v1 & 0x00F000F0u) | 0x64006400u), sc1, bias1);
                    const float4 w1lo = float4(half4(b0.x, b0.y, b1.x, b1.y)), w1hi = float4(half4(b2.x, b2.y, b3.x, b3.y));
                    const float s0x = float(sb0.x), s0y = float(sb0.y), s1x = float(sb1.x), s1y = float(sb1.y);
                    #pragma unroll
                    for (int m = 0; m < M_CONST; m++) {
                        float4 xlo, xhi; dspark_u4_bf16(x4[size_t(m) * K8 + i], xlo, xhi);
                        const float xs = ((xlo.x + xlo.y) + (xlo.z + xlo.w)) + ((xhi.x + xhi.y) + (xhi.z + xhi.w));
                        acc0[m] = fma(s0y, xs, fma(s0x, dot(w0lo, xlo) + dot(w0hi, xhi), acc0[m]));
                        acc1[m] = fma(s1y, xs, fma(s1x, dot(w1lo, xlo) + dot(w1hi, xhi), acc1[m]));
                    }
                }
            }
            const size_t outCols = SILU_MUL ? size_t(N / 2) : size_t(N);
            for (int m = 0; m < M_CONST; m++) {
                const float v0 = simd_sum(acc0[m]), v1 = simd_sum(acc1[m]);
                if (lane == 0u) {
                    if constexpr (SILU_MUL) out[size_t(m) * outCols + (rBase >> 1)] = static_cast<bfloat16_t>((v0 / (1.0f + exp(-v0))) * v1);
                    else { out[size_t(m) * outCols + r0] = static_cast<bfloat16_t>(v0); if (rBase + 1 < N) out[size_t(m) * outCols + r1] = static_cast<bfloat16_t>(v1); }
                }
            }
            """
        let touchPrefix =
            touch
            ? "if (thread_position_in_grid.x == 0xFFFFFFFFu) { volatile float _d = float(slcDep[0]); (void)_d; }\n"
            : ""
        return dsparkNonNAXMetalKernel(
            name: touch ? "inkling2_dspark_aff_q4_gemv_touch" : "inkling2_dspark_aff_q4_gemv",
            inputNames: ["x", "wq", "scales"] + (touch ? ["slcDep"] : []),
            outputNames: ["out"],
            source: touchPrefix + source,
            header: metalHeader)
    }

    /// Load-time GPU packer: symmetric int8 (`-127...127`, `group_size = 64`, FP16 scale) in either
    /// row-major (`TILED == false`) or 8-row MMA tile-contiguous (`TILED == true`, 100% coalesced 256B bursts) layout.
    private static let packSymQ8Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_pack_sym_q8",
        inputNames: ["w"],
        outputNames: ["wq", "scales"],
        source: """
            constexpr uint NG = uint(K / 64);
            const uint gIdx = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            if (gIdx >= uint(N) * NG) return;
            const uint lane = thread_index_in_simdgroup;
            const size_t wBase = size_t(gIdx) * 64u + size_t(lane) * 2u;
            const float w0 = float(w[wBase]), w1 = float(w[wBase + 1u]);
            const float amax = simd_max(max(abs(w0), abs(w1)));
            float sc = 0.0f; uint b0 = 0u, b1 = 0u;
            if (amax > 0.0f && isfinite(amax)) {
                sc = float(half(max(amax / 127.0f, 1e-7f)));
                const float inv = 1.0f / sc;
                b0 = uint(clamp(int(rint(w0 * inv)), -127, 127) & 0xFF);
                b1 = uint(clamp(int(rint(w1 * inv)), -127, 127) & 0xFF);
            }
            const uint pair = b0 | (b1 << 8), partner = simd_shuffle_xor(pair, 1);
            if ((lane & 1u) == 0u) {
                const uint packed = pair | (partner << 16), w16 = lane >> 1;
                if constexpr (TILED) {
                    const uint row = gIdx / NG, g = gIdx % NG, tile = row >> 3, fm = row & 7u;
                    const uint half_ = w16 >> 3, q = (w16 >> 1) & 3u, loHi = w16 & 1u;
                    wq[((size_t(tile) * uint(K / 32) + uint(g * 2u + half_)) * 32u + fm * 4u + q) * 2u + loHi] = packed;
                } else {
                    wq[size_t(gIdx) * 16u + w16] = packed;
                }
            }
            if (lane == 0u) scales[gIdx] = half(sc);
            """)

    /// Zero-shuffle symmetric int8 GEMM (`group_size = 64`, bfloat MMA, optional 8-row `TILED` coalesced
    /// layout and 3-layer `BATCHED` grid.z, `42-45 GPR`, 0 B spill).
    private static let symQ8GemmKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_sym_q8_gemm",
        inputNames: ["x", "wq", "scales"],
        outputNames: ["out"],
        source: """
            static_assert(!(SILU_MUL && SK > 1), "symQ8Gemm SILU_MUL requires SK == 1");
            const int layer = BATCHED ? int(threadgroup_position_in_grid.z) : 0;
            const int M = BATCHED ? int(x_shape[1]) : int(x_shape[0]), m0 = int(threadgroup_position_in_grid.y) * 8, mRem = min(8, M - m0);
            const uint lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup), ks = sg % SK, ns = sg / SK;
            const int nb = int(threadgroup_position_in_grid.x) * 8 * NSG + ns * 8, valid = nb < N ? min(8, N - nb) : 0;
            alignas(16) threadgroup float buf[SK > 1 ? SK * NSG * 64 : 1];
            threadgroup float* mine = buf + (ks * NSG + ns) * 64;
            const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u;
            const device bfloat16_t* xBase = x + (BATCHED ? size_t(layer) * uint(M) * uint(K) : 0);
            const size_t outCols = SILU_MUL ? size_t(N / 2) : size_t(N);
            device bfloat16_t* oBase = out + (BATCHED ? size_t(layer) * uint(M) * outCols : 0);
            const uint xo0 = uint(m0 + min(fn, mRem - 1)) * uint(K), xo1 = uint(m0 + min(fn + 1, mRem - 1)) * uint(K);
            if (valid > 0) {
                const int row = nb + min(fm, valid - 1);
                const device uint2* wLayer = (const device uint2*)wq + (BATCHED ? size_t(layer) * uint(N) * uint(K / 8) : 0);
                const device uint2* wRow = wLayer + size_t(row) * (K / 8);
                const device uint2* wTile = wLayer + size_t(nb >> 3) * (K / 32) * 32u + uint(fm) * 4u + q;
                const device half* sRow = scales + (BATCHED ? size_t(layer) * uint(N) * uint(K / 64) : 0) + size_t(row) * (K / 64);
                constexpr int NG = K / 64;
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                if (ks < NG) {
                    const uint gBase0 = uint(ks * 2);
                    uint2 u0Cur = TILED ? wTile[gBase0 * 32u] : wRow[gBase0 * 4u + q];
                    uint2 u1Cur = TILED ? wTile[(gBase0 + 1u) * 32u] : wRow[(gBase0 + 1u) * 4u + q];
                    half scCur = sRow[ks];
                    #pragma clang loop unroll(disable)
                    for (int g = ks; g < NG; g += SK) {
                        const float sc = float(scCur);
                        const uint2 u0 = u0Cur, u1 = u1Cur;
                        const int gNext = g + SK;
                        if (gNext < NG) {
                            const uint gBaseN = uint(gNext * 2);
                            u0Cur = TILED ? wTile[gBaseN * 32u] : wRow[gBaseN * 4u + q];
                            u1Cur = TILED ? wTile[(gBaseN + 1u) * 32u] : wRow[(gBaseN + 1u) * 4u + q];
                            scCur = sRow[gNext];
                        }
                        simdgroup_float8x8 part = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        #pragma unroll
                        for (int half_ = 0; half_ < 2; half_++) {
                            const uint2 u = (half_ == 0) ? u0 : u1;
                            const char4 c0 = as_type<char4>(u.x), c1 = as_type<char4>(u.y);
                            simdgroup_matrix<bfloat16_t, 8, 8> A0, A1, A2, A3, B0, B1, B2, B3;
                            A0.thread_elements()[0] = dspark_i8_bf16(c0.x); A0.thread_elements()[1] = dspark_i8_bf16(c0.y);
                            A1.thread_elements()[0] = dspark_i8_bf16(c0.z); A1.thread_elements()[1] = dspark_i8_bf16(c0.w);
                            A2.thread_elements()[0] = dspark_i8_bf16(c1.x); A2.thread_elements()[1] = dspark_i8_bf16(c1.y);
                            A3.thread_elements()[0] = dspark_i8_bf16(c1.z); A3.thread_elements()[1] = dspark_i8_bf16(c1.w);
                            const int kx = (g * 2 + half_) * 32 + (fm / 2) * 8;
                            const uint4 xu = *((const device uint4*)(xBase + xo0 + kx)), xv = *((const device uint4*)(xBase + xo1 + kx));
                            B0.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.x >> sh)); B0.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.x >> sh));
                            B1.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.y >> sh)); B1.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.y >> sh));
                            B2.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.z >> sh)); B2.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.z >> sh));
                            B3.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.w >> sh)); B3.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.w >> sh));
                            simdgroup_multiply_accumulate(part, A0, B0, part); simdgroup_multiply_accumulate(part, A1, B1, part);
                            simdgroup_multiply_accumulate(part, A2, B2, part); simdgroup_multiply_accumulate(part, A3, B3, part);
                        }
                        acc.thread_elements()[0] = fma(sc, part.thread_elements()[0], acc.thread_elements()[0]);
                        acc.thread_elements()[1] = fma(sc, part.thread_elements()[1], acc.thread_elements()[1]);
                    }
                }
                if constexpr (SK == 1) {
                    const float v0 = acc.thread_elements()[0], v1 = acc.thread_elements()[1];
                    if constexpr (SILU_MUL) {
                        const float u0 = simd_shuffle_xor(v0, 2), u1 = simd_shuffle_xor(v1, 2);
                        if ((fm & 1) == 0 && fm + 1 < valid) {
                            const int oc = (nb + fm) >> 1;
                            if (m0 + fn < M) oBase[size_t(m0 + fn) * outCols + oc] = static_cast<bfloat16_t>((v0 / (1.0f + exp(-v0))) * u0);
                            if (m0 + fn + 1 < M) oBase[size_t(m0 + fn + 1) * outCols + oc] = static_cast<bfloat16_t>((v1 / (1.0f + exp(-v1))) * u1);
                        }
                    } else if (fm < valid) {
                        const int orow = nb + fm;
                        if (m0 + fn < M) oBase[size_t(m0 + fn) * N + orow] = static_cast<bfloat16_t>(v0);
                        if (m0 + fn + 1 < M) oBase[size_t(m0 + fn + 1) * N + orow] = static_cast<bfloat16_t>(v1);
                    }
                } else { simdgroup_store(acc, mine, 8); }
            }
            if constexpr (SK > 1) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int e = int(thread_index_in_threadgroup); e < NSG * 64; e += int(threads_per_threadgroup.x)) {
                    const int c = e & 7, nl = (e >> 3) & 7, sn = e >> 6, orow = int(threadgroup_position_in_grid.x) * 8 * NSG + sn * 8 + nl;
                    const int at = nl * 8 + c;
                    if (m0 + c < M && orow < N) {
                        float val = buf[sn * 64 + at];
                        #pragma unroll
                        for (int s = 1; s < SK; s++) val += buf[(s * NSG + sn) * 64 + at];
                        oBase[size_t(m0 + c) * N + orow] = static_cast<bfloat16_t>(val);
                    }
                    // Only this thread reads the SK partials of e, buf[s * NSG * 64 + e]; the
                    // barrier above ordered every write before it. Zero them after the read.
                    #pragma unroll
                    for (int s = 0; s < SK; s++) threadgroup_zero_owned(buf, uint(s * NSG * 64 + e));
                }
            }
            """,
        header: metalHeader)

    /// Load-time GPU packer: symmetric int6 (`-31...31`, `group_size = 64`, 1-step LS FP16 scale
    /// pre-scaled by `0.25` for carry-free signed-SWAR `4*q` unpack; `TILED` = 96 uints/8-row-tile-group,
    /// row-major = 12 uints/row-group; 6.25 bpw, `-24.2%` DRAM vs sym-Q8).
    private static let packSymQ6Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_pack_sym_q6",
        inputNames: ["w"],
        outputNames: ["wq", "scales"],
        source: """
            constexpr uint NG = uint(K / 64);
            const uint gIdx = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            if (gIdx >= uint(N) * NG) return;
            const uint lane = thread_index_in_simdgroup;
            const size_t wBase = size_t(gIdx) * 64u + size_t(lane) * 2u;
            const float w0 = float(w[wBase]), w1 = float(w[wBase + 1u]);
            const float amax = simd_max(max(abs(w0), abs(w1)));
            float sc = 0.0f; int q0 = 0, q1 = 0;
            if (amax > 0.0f && isfinite(amax)) {
                float s0 = float(half(max(amax / 31.0f, 1e-7f) * 0.25f)) * 4.0f;
                float bestSc = s0, inv0 = 1.0f / s0;
                int c0 = clamp(int(rint(w0 * inv0)), -31, 31), c1 = clamp(int(rint(w1 * inv0)), -31, 31);
                float d0 = w0 - float(c0) * s0, d1 = w1 - float(c1) * s0;
                float bestErr = simd_sum(d0 * d0 + d1 * d1);
                float s1 = float(half(max((amax * 0.92f) / 31.0f, 1e-7f) * 0.25f)) * 4.0f;
                if (s1 > 0.0f) {
                    float inv1 = 1.0f / s1;
                    int a0 = clamp(int(rint(w0 * inv1)), -31, 31), a1 = clamp(int(rint(w1 * inv1)), -31, 31);
                    float e0 = w0 - float(a0) * s1, e1 = w1 - float(a1) * s1;
                    float err1 = simd_sum(e0 * e0 + e1 * e1);
                    if (err1 < bestErr) { bestErr = err1; bestSc = s1; c0 = a0; c1 = a1; }
                }
                float num = simd_sum(w0 * float(c0) + w1 * float(c1));
                float den = simd_sum(float(c0 * c0 + c1 * c1));
                if (den > 0.0f) {
                    float sLs = float(half(max(num / den, 1e-7f) * 0.25f)) * 4.0f;
                    if (sLs > 0.0f) {
                        float invL = 1.0f / sLs;
                        int b0 = clamp(int(rint(w0 * invL)), -31, 31), b1 = clamp(int(rint(w1 * invL)), -31, 31);
                        float f0 = w0 - float(b0) * sLs, f1 = w1 - float(b1) * sLs;
                        if (simd_sum(f0 * f0 + f1 * f1) < bestErr) { bestSc = sLs; c0 = b0; c1 = b1; }
                    }
                }
                sc = bestSc; q0 = c0; q1 = c1;
            }
            const uint sub = lane & 3u;
            const uint loByte = uint(q0 & 0xF) | (uint(q1 & 0xF) << 4);
            uint loWord = loByte << (sub * 8u);
            loWord |= simd_shuffle_xor(loWord, 1); loWord |= simd_shuffle_xor(loWord, 2);
            uint hiWord = (uint((q0 >> 4) & 3) << (sub * 2u)) | (uint((q1 >> 4) & 3) << (8u + sub * 2u));
            hiWord |= simd_shuffle_xor(hiWord, 1); hiWord |= simd_shuffle_xor(hiWord, 2);
            const uint loOther = simd_shuffle_xor(loWord, 16), hiOther = simd_shuffle_xor(hiWord, 16);
            if constexpr (TILED) {
                if (lane < 16u && sub == 0u) {
                    const uint row = gIdx / NG, g = gIdx % NG, tile = row >> 3, fm = row & 7u, tIdx = fm * 4u + (lane >> 2);
                    const size_t base = (size_t(tile) * NG + g) * 96u;
                    wq[base + tIdx * 2u] = loWord;
                    wq[base + tIdx * 2u + 1u] = loOther;
                    wq[base + 64u + tIdx] = hiWord | (hiOther << 16);
                }
            } else {
                const size_t base = size_t(gIdx) * 12u;
                const uint hiPair = simd_shuffle_xor(hiWord, 4);
                if (sub == 0u) {
                    const uint chunk = lane >> 2;
                    wq[base + chunk] = loWord;
                    if ((chunk & 1u) == 0u) wq[base + 8u + (chunk >> 1)] = hiWord | (hiPair << 16);
                }
            }
            if (lane == 0u) scales[gIdx] = half(sc * 0.25f);
            """)

    /// Carry-free signed-SWAR symmetric int6 tiled GEMM (`group_size = 64`, bfloat MMA, optional
    /// 3-layer `BATCHED` grid.z, `43-46 GPR`, 0 B spill on `g17s` & `g15d`).
    private static let symQ6GemmKernel = makeSymQ6GemmKernel(touch: false)
    private static let symQ6GemmTouchKernel = makeSymQ6GemmKernel(touch: true)

    private static func makeSymQ6GemmKernel(touch: Bool) -> MLXFast.MLXFastKernel {
        let source = """
            constexpr uint NG = uint(K / 64), STRIDE = 96u;
            const int layer = BATCHED ? int(threadgroup_position_in_grid.z) : 0;
            static_assert(!(SILU_MUL && SK > 1), "symQ6Gemm SILU_MUL requires SK == 1");
            const int M = BATCHED ? int(x_shape[1]) : int(x_shape[0]), m0 = int(threadgroup_position_in_grid.y) * 8, mRem = min(8, M - m0);
            const uint lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup), ks = sg % SK, ns = sg / SK;
            const int nb = int(threadgroup_position_in_grid.x) * 8 * NSG + ns * 8, valid = nb < N ? min(8, N - nb) : 0;
            alignas(16) threadgroup float buf[SK > 1 ? SK * NSG * 64 : 1];
            threadgroup float* mine = buf + (ks * NSG + ns) * 64;
            const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u, tIdx = uint(fm) * 4u + q;
            const device bfloat16_t* xBase = x + (BATCHED ? size_t(layer) * uint(M) * uint(K) : 0);
            const size_t outCols = SILU_MUL ? size_t(N / 2) : size_t(N);
            device bfloat16_t* oBase = out + (BATCHED ? size_t(layer) * uint(M) * outCols : 0);
            const uint xo0 = uint(m0 + min(fn, mRem - 1)) * uint(K), xo1 = uint(m0 + min(fn + 1, mRem - 1)) * uint(K);
            if (valid > 0) {
                const int row = nb + min(fm, valid - 1);
                const device uint* wTile = wq + (BATCHED ? size_t(layer) * uint((N + 7) >> 3) * NG * STRIDE : 0) + size_t(nb >> 3) * NG * STRIDE;
                const device half* sRow = scales + (BATCHED ? size_t(layer) * uint(N) * NG : 0) + size_t(row) * NG;
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                if (ks < int(NG)) {
                    const device uint* gp0 = wTile + uint(ks) * STRIDE;
                    uint2 loCur = ((const device uint2*)gp0)[tIdx];
                    uint hiCur = gp0[64u + tIdx];
                    half scCur = sRow[ks];
                    #pragma clang loop unroll(disable)
                    for (int g = ks; g < int(NG); g += SK) {
                        const float sc = float(scCur);
                        const uint2 lo01 = loCur;
                        const uint hi01 = hiCur;
                        const int gNext = g + SK;
                        if (gNext < int(NG)) {
                            const device uint* gpN = wTile + uint(gNext) * STRIDE;
                            loCur = ((const device uint2*)gpN)[tIdx];
                            hiCur = gpN[64u + tIdx];
                            scCur = sRow[gNext];
                        }
                        simdgroup_float8x8 part = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        #pragma unroll
                        for (int half_ = 0; half_ < 2; half_++) {
                            const uint lo = (half_ == 0) ? lo01.x : lo01.y;
                            const uint h = (half_ == 0) ? hi01 : (hi01 >> 16);
                            const char4 ev = as_type<char4>(((lo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(h & 0xFFu));
                            const char4 od = as_type<char4>(((lo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand((h >> 8) & 0xFFu));
                            simdgroup_matrix<bfloat16_t, 8, 8> A0, A1, A2, A3, B0, B1, B2, B3;
                            A0.thread_elements()[0] = dspark_i8_bf16(ev.x); A0.thread_elements()[1] = dspark_i8_bf16(od.x);
                            A1.thread_elements()[0] = dspark_i8_bf16(ev.y); A1.thread_elements()[1] = dspark_i8_bf16(od.y);
                            A2.thread_elements()[0] = dspark_i8_bf16(ev.z); A2.thread_elements()[1] = dspark_i8_bf16(od.z);
                            A3.thread_elements()[0] = dspark_i8_bf16(ev.w); A3.thread_elements()[1] = dspark_i8_bf16(od.w);
                            const int kx = (g * 2 + half_) * 32 + (fm / 2) * 8;
                            const uint4 xu = *((const device uint4*)(xBase + xo0 + kx)), xv = *((const device uint4*)(xBase + xo1 + kx));
                            B0.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.x >> sh)); B0.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.x >> sh));
                            B1.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.y >> sh)); B1.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.y >> sh));
                            B2.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.z >> sh)); B2.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.z >> sh));
                            B3.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.w >> sh)); B3.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.w >> sh));
                            simdgroup_multiply_accumulate(part, A0, B0, part); simdgroup_multiply_accumulate(part, A1, B1, part);
                            simdgroup_multiply_accumulate(part, A2, B2, part); simdgroup_multiply_accumulate(part, A3, B3, part);
                        }
                        acc.thread_elements()[0] = fma(sc, part.thread_elements()[0], acc.thread_elements()[0]);
                        acc.thread_elements()[1] = fma(sc, part.thread_elements()[1], acc.thread_elements()[1]);
                    }
                }
                if constexpr (SK == 1) {
                    const float v0 = acc.thread_elements()[0], v1 = acc.thread_elements()[1];
                    if constexpr (SILU_MUL) {
                        const float u0 = simd_shuffle_xor(v0, 2), u1 = simd_shuffle_xor(v1, 2);
                        if ((fm & 1) == 0 && fm + 1 < valid) {
                            const int oc = (nb + fm) >> 1;
                            if (m0 + fn < M) oBase[size_t(m0 + fn) * outCols + oc] = static_cast<bfloat16_t>((v0 / (1.0f + exp(-v0))) * u0);
                            if (m0 + fn + 1 < M) oBase[size_t(m0 + fn + 1) * outCols + oc] = static_cast<bfloat16_t>((v1 / (1.0f + exp(-v1))) * u1);
                        }
                    } else if (fm < valid) {
                        const int orow = nb + fm;
                        if (m0 + fn < M) oBase[size_t(m0 + fn) * N + orow] = static_cast<bfloat16_t>(v0);
                        if (m0 + fn + 1 < M) oBase[size_t(m0 + fn + 1) * N + orow] = static_cast<bfloat16_t>(v1);
                    }
                } else { simdgroup_store(acc, mine, 8); }
            }
            if constexpr (SK > 1) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int e = int(thread_index_in_threadgroup); e < NSG * 64; e += int(threads_per_threadgroup.x)) {
                    const int c = e & 7, nl = (e >> 3) & 7, sn = e >> 6, orow = int(threadgroup_position_in_grid.x) * 8 * NSG + sn * 8 + nl;
                    const int at = nl * 8 + c;
                    if (m0 + c < M && orow < N) {
                        float val = buf[sn * 64 + at];
                        #pragma unroll
                        for (int s = 1; s < SK; s++) val += buf[(s * NSG + sn) * 64 + at];
                        oBase[size_t(m0 + c) * N + orow] = static_cast<bfloat16_t>(val);
                    }
                    // Only this thread reads the SK partials of e, buf[s * NSG * 64 + e]; the
                    // barrier above ordered every write before it. Zero them after the read.
                    #pragma unroll
                    for (int s = 0; s < SK; s++) threadgroup_zero_owned(buf, uint(s * NSG * 64 + e));
                }
            }
            """
        let touchPrefix =
            touch
            ? "if (thread_position_in_grid.x == 0xFFFFFFFFu) { volatile float _d = float(slcDep[0]); (void)_d; }\n"
            : ""
        return dsparkNonNAXMetalKernel(
            name: touch ? "inkling2_dspark_sym_q6_gemm_touch" : "inkling2_dspark_sym_q6_gemm",
            inputNames: ["x", "wq", "scales"] + (touch ? ["slcDep"] : []),
            outputNames: ["out"],
            source: touchPrefix + source,
            header: metalHeader)
    }

    /// Carry-free signed-SWAR symmetric int6 GEMV (`M = 1...4`, optional `BATCHED` grid.z, 0 B spill).
    private static let symQ6GemvKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_sym_q6_gemv", inputNames: ["x", "wq", "scales"],
        outputNames: ["out"],
        source: """
            constexpr uint NG = uint(K / 64);
            const int layer = BATCHED ? int(threadgroup_position_in_grid.z) : 0;
            const int rBase = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 2;
            if (rBase >= N) return;
            const uint lane = thread_index_in_simdgroup; const int r0 = rBase, r1 = min(rBase + 1, N - 1);
            const size_t wOffL = BATCHED ? size_t(layer) * uint(N) * NG * 12u : 0;
            const size_t sOffL = BATCHED ? size_t(layer) * uint(N) * NG : 0;
            const device uint *w0p = wq + wOffL + size_t(r0) * NG * 12u, *w1p = wq + wOffL + size_t(r1) * NG * 12u;
            const device half *s0p = scales + sOffL + size_t(r0) * NG, *s1p = scales + sOffL + size_t(r1) * NG;
            const device uint4* x4 = (const device uint4*)(x + (BATCHED ? size_t(layer) * uint(M_CONST) * uint(K) : 0));
            float acc0[M_CONST], acc1[M_CONST];
            for (int m = 0; m < M_CONST; m++) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
            constexpr int K8 = K / 8;
            if (int(lane) < K8) {
                uint gC = lane >> 3, subC = lane & 7u;
                half sc0C = s0p[gC], sc1C = s1p[gC];
                uint lo0C = w0p[gC * 12u + subC], hi0C = uint(((const device ushort*)(w0p + gC * 12u + 8u))[subC]);
                uint lo1C = w1p[gC * 12u + subC], hi1C = uint(((const device ushort*)(w1p + gC * 12u + 8u))[subC]);
                #pragma clang loop unroll(disable)
                for (int i = int(lane); i < K8; i += 32) {
                    const float sc0 = float(sc0C), sc1 = float(sc1C);
                    const uint lo0 = lo0C, hi0 = hi0C, lo1 = lo1C, hi1 = hi1C;
                    const int iN = i + 32;
                    if (iN < K8) {
                        const uint gN = uint(iN) >> 3, subN = uint(iN) & 7u;
                        sc0C = s0p[gN]; sc1C = s1p[gN];
                        lo0C = w0p[gN * 12u + subN]; hi0C = uint(((const device ushort*)(w0p + gN * 12u + 8u))[subN]);
                        lo1C = w1p[gN * 12u + subN]; hi1C = uint(((const device ushort*)(w1p + gN * 12u + 8u))[subN]);
                    }
                    const float4 w0e = float4(as_type<char4>(((lo0 << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(hi0 & 0xFFu)));
                    const float4 w0o = float4(as_type<char4>(((lo0 >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(hi0 >> 8)));
                    const float4 w1e = float4(as_type<char4>(((lo1 << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(hi1 & 0xFFu)));
                    const float4 w1o = float4(as_type<char4>(((lo1 >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(hi1 >> 8)));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; m++) {
                        float4 x0, x1; dspark_u4_bf16(x4[size_t(m) * K8 + i], x0, x1);
                        const float4 xe = float4(x0.x, x0.z, x1.x, x1.z), xo = float4(x0.y, x0.w, x1.y, x1.w);
                        acc0[m] = fma(sc0, dot(w0e, xe) + dot(w0o, xo), acc0[m]);
                        acc1[m] = fma(sc1, dot(w1e, xe) + dot(w1o, xo), acc1[m]);
                    }
                }
            }
            const size_t outCols = SILU_MUL ? size_t(N / 2) : size_t(N);
            device bfloat16_t* oBase = out + (BATCHED ? size_t(layer) * uint(M_CONST) * outCols : 0);
            for (int m = 0; m < M_CONST; m++) {
                const float v0 = simd_sum(acc0[m]), v1 = simd_sum(acc1[m]);
                if (lane == 0u) {
                    if constexpr (SILU_MUL) oBase[size_t(m) * outCols + (rBase >> 1)] = static_cast<bfloat16_t>((v0 / (1.0f + exp(-v0))) * v1);
                    else { oBase[size_t(m) * outCols + r0] = static_cast<bfloat16_t>(v0); if (rBase + 1 < N) oBase[size_t(m) * outCols + r1] = static_cast<bfloat16_t>(v1); }
                }
            }
            """, header: metalHeader)

    /// Load-time GPU packer: symmetric int5 (`-15...15`, `group_size = 64`, 1-step LS FP16 scale
    /// pre-scaled by `0.125` for carry-free signed-SWAR `8*q` unpack; `TILED` = 80 uints/8-row-tile-group,
    /// row-major = 10 uints/row-group; 5.25 bpw, `-16.0%` DRAM vs sym-Q6).
    private static let packSymQ5Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_pack_sym_q5",
        inputNames: ["w"],
        outputNames: ["wq", "scales"],
        source: """
            constexpr uint NG = uint(K / 64);
            const uint gIdx = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            if (gIdx >= uint(N) * NG) return;
            const uint lane = thread_index_in_simdgroup;
            const size_t wBase = size_t(gIdx) * 64u + size_t(lane) * 2u;
            const float w0 = float(w[wBase]), w1 = float(w[wBase + 1u]);
            const float amax = simd_max(max(abs(w0), abs(w1)));
            float sc = 0.0f; int q0 = 0, q1 = 0;
            if (amax > 0.0f && isfinite(amax)) {
                float s0 = float(half(max(amax / 15.0f, 1e-7f) * 0.125f)) * 8.0f;
                float bestSc = s0, inv0 = 1.0f / s0;
                int c0 = clamp(int(rint(w0 * inv0)), -15, 15), c1 = clamp(int(rint(w1 * inv0)), -15, 15);
                float d0 = w0 - float(c0) * s0, d1 = w1 - float(c1) * s0;
                float bestErr = simd_sum(d0 * d0 + d1 * d1);
                float s1 = float(half(max((amax * 0.90f) / 15.0f, 1e-7f) * 0.125f)) * 8.0f;
                if (s1 > 0.0f) {
                    float inv1 = 1.0f / s1;
                    int a0 = clamp(int(rint(w0 * inv1)), -15, 15), a1 = clamp(int(rint(w1 * inv1)), -15, 15);
                    float e0 = w0 - float(a0) * s1, e1 = w1 - float(a1) * s1;
                    float err1 = simd_sum(e0 * e0 + e1 * e1);
                    if (err1 < bestErr) { bestErr = err1; bestSc = s1; c0 = a0; c1 = a1; }
                }
                float num = simd_sum(w0 * float(c0) + w1 * float(c1));
                float den = simd_sum(float(c0 * c0 + c1 * c1));
                if (den > 0.0f) {
                    float sLs = float(half(max(num / den, 1e-7f) * 0.125f)) * 8.0f;
                    if (sLs > 0.0f) {
                        float invL = 1.0f / sLs;
                        int b0 = clamp(int(rint(w0 * invL)), -15, 15), b1 = clamp(int(rint(w1 * invL)), -15, 15);
                        float f0 = w0 - float(b0) * sLs, f1 = w1 - float(b1) * sLs;
                        if (simd_sum(f0 * f0 + f1 * f1) < bestErr) { bestSc = sLs; c0 = b0; c1 = b1; }
                    }
                }
                sc = bestSc; q0 = c0; q1 = c1;
            }
            const uint sub = lane & 3u;
            const uint loByte = uint(q0 & 0xF) | (uint(q1 & 0xF) << 4);
            uint loWord = loByte << (sub * 8u);
            loWord |= simd_shuffle_xor(loWord, 1); loWord |= simd_shuffle_xor(loWord, 2);
            uint hiByte = (uint((q0 >> 4) & 1) << sub) | (uint((q1 >> 4) & 1) << (4u + sub));
            hiByte |= simd_shuffle_xor(hiByte, 1); hiByte |= simd_shuffle_xor(hiByte, 2);
            if constexpr (TILED) {
                const uint loOther = simd_shuffle_xor(loWord, 16), hiOther = simd_shuffle_xor(hiByte, 16);
                const uint hi16 = hiByte | (hiOther << 8), hiPair = simd_shuffle_xor(hi16, 4);
                if (lane < 16u && sub == 0u) {
                    const uint row = gIdx / NG, g = gIdx % NG, tile = row >> 3, fm = row & 7u, q = lane >> 2, tIdx = fm * 4u + q;
                    const size_t base = (size_t(tile) * NG + g) * 80u;
                    wq[base + tIdx * 2u] = loWord;
                    wq[base + tIdx * 2u + 1u] = loOther;
                    if ((q & 1u) == 0u) wq[base + 64u + (tIdx >> 1)] = hi16 | (hiPair << 16);
                }
            } else {
                const size_t base = size_t(gIdx) * 10u;
                const uint chunk = lane >> 2;
                uint hiPack = hiByte << ((chunk & 3u) * 8u);
                hiPack |= simd_shuffle_xor(hiPack, 4); hiPack |= simd_shuffle_xor(hiPack, 8);
                if (sub == 0u) {
                    wq[base + chunk] = loWord;
                    if ((chunk & 3u) == 0u) wq[base + 8u + (chunk >> 2)] = hiPack;
                }
            }
            if (lane == 0u) scales[gIdx] = half(sc * 0.125f);
            """)

    /// Carry-free signed-SWAR symmetric int5 tiled GEMM (`group_size = 64`, bfloat MMA, optional
    /// 3-layer `BATCHED` grid.z, `42-46 GPR`, 0 B spill on `g17s` & `g15d`).
    private static let symQ5GemmKernel = makeSymQ5GemmKernel(withTouch: false)
    private static let symQ5GemmTouchKernel = makeSymQ5GemmKernel(withTouch: true)

    private static func makeSymQ5GemmKernel(withTouch: Bool) -> MLXFast.MLXFastKernel {
        let touchPrefix =
            withTouch
            ? "if (thread_position_in_grid.x == 0xFFFFFFFFu) { volatile float _d = float(slcDep[0]); (void)_d; }\n"
            : ""
        return dsparkNonNAXMetalKernel(
            name: withTouch ? "inkling2_dspark_sym_q5_gemm_touch" : "inkling2_dspark_sym_q5_gemm",
            inputNames: withTouch ? ["x", "wq", "scales", "slcDep"] : ["x", "wq", "scales"],
            outputNames: ["out"],
            source: touchPrefix + """
                static_assert(!(SILU_MUL && SK > 1), "symQ5Gemm SILU_MUL requires SK == 1");
                constexpr uint NG = uint(K / 64), STRIDE = 80u;
                const int layer = BATCHED ? int(threadgroup_position_in_grid.z) : 0;
                const int M = BATCHED ? int(x_shape[1]) : int(x_shape[0]), m0 = int(threadgroup_position_in_grid.y) * 8, mRem = min(8, M - m0);
                const uint lane = thread_index_in_simdgroup;
                const int sg = int(simdgroup_index_in_threadgroup), ks = sg % SK, ns = sg / SK;
                const int nb = int(threadgroup_position_in_grid.x) * 8 * NSG + ns * 8, valid = nb < N ? min(8, N - nb) : 0;
                alignas(16) threadgroup float buf[SK > 1 ? SK * NSG * 64 : 1];
                threadgroup float* mine = buf + (ks * NSG + ns) * 64;
                const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
                const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u, tIdx = uint(fm) * 4u + q;
                const device bfloat16_t* xBase = x + (BATCHED ? size_t(layer) * uint(M) * uint(K) : 0);
                const size_t outCols = SILU_MUL ? size_t(N / 2) : size_t(N);
                device bfloat16_t* oBase = out + (BATCHED ? size_t(layer) * uint(M) * outCols : 0);
                const uint xo0 = uint(m0 + min(fn, mRem - 1)) * uint(K), xo1 = uint(m0 + min(fn + 1, mRem - 1)) * uint(K);
                if (valid > 0) {
                    const int row = nb + min(fm, valid - 1);
                    const device uint* wTile = wq + (BATCHED ? size_t(layer) * uint((N + 7) >> 3) * NG * STRIDE : 0) + size_t(nb >> 3) * NG * STRIDE;
                    const device half* sRow = scales + (BATCHED ? size_t(layer) * uint(N) * NG : 0) + size_t(row) * NG;
                    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    if (ks < int(NG)) {
                        const device uint* gp0 = wTile + uint(ks) * STRIDE;
                        uint2 loCur = ((const device uint2*)gp0)[tIdx];
                        ushort hiCur = ((const device ushort*)(gp0 + 64u))[tIdx];
                        half scCur = sRow[ks];
                        #pragma clang loop unroll(disable)
                        for (int g = ks; g < int(NG); g += SK) {
                            const float sc = float(scCur);
                            const uint2 lo01 = loCur;
                            const uint hi16 = uint(hiCur);
                            const int gNext = g + SK;
                            if (gNext < int(NG)) {
                                const device uint* gpN = wTile + uint(gNext) * STRIDE;
                                loCur = ((const device uint2*)gpN)[tIdx];
                                hiCur = ((const device ushort*)(gpN + 64u))[tIdx];
                                scCur = sRow[gNext];
                            }
                            simdgroup_float8x8 part = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                            #pragma unroll
                            for (int half_ = 0; half_ < 2; half_++) {
                                const uint lo = (half_ == 0) ? lo01.x : lo01.y;
                                const uint h = (half_ == 0) ? (hi16 & 0xFFu) : (hi16 >> 8);
                                const char4 ev = as_type<char4>(((lo << 3) & 0x78787878u) | dspark_q5_hi_expand(h & 0xFu));
                                const char4 od = as_type<char4>(((lo >> 1) & 0x78787878u) | dspark_q5_hi_expand((h >> 4) & 0xFu));
                                simdgroup_matrix<bfloat16_t, 8, 8> A0, A1, A2, A3, B0, B1, B2, B3;
                                A0.thread_elements()[0] = dspark_i8_bf16(ev.x); A0.thread_elements()[1] = dspark_i8_bf16(od.x);
                                A1.thread_elements()[0] = dspark_i8_bf16(ev.y); A1.thread_elements()[1] = dspark_i8_bf16(od.y);
                                A2.thread_elements()[0] = dspark_i8_bf16(ev.z); A2.thread_elements()[1] = dspark_i8_bf16(od.z);
                                A3.thread_elements()[0] = dspark_i8_bf16(ev.w); A3.thread_elements()[1] = dspark_i8_bf16(od.w);
                                const int kx = (g * 2 + half_) * 32 + (fm / 2) * 8;
                                const uint4 xu = *((const device uint4*)(xBase + xo0 + kx)), xv = *((const device uint4*)(xBase + xo1 + kx));
                                B0.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.x >> sh)); B0.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.x >> sh));
                                B1.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.y >> sh)); B1.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.y >> sh));
                                B2.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.z >> sh)); B2.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.z >> sh));
                                B3.thread_elements()[0] = as_type<bfloat16_t>(ushort(xu.w >> sh)); B3.thread_elements()[1] = as_type<bfloat16_t>(ushort(xv.w >> sh));
                                simdgroup_multiply_accumulate(part, A0, B0, part); simdgroup_multiply_accumulate(part, A1, B1, part);
                                simdgroup_multiply_accumulate(part, A2, B2, part); simdgroup_multiply_accumulate(part, A3, B3, part);
                            }
                            acc.thread_elements()[0] = fma(sc, part.thread_elements()[0], acc.thread_elements()[0]);
                            acc.thread_elements()[1] = fma(sc, part.thread_elements()[1], acc.thread_elements()[1]);
                        }
                    }
                    if constexpr (SK == 1) {
                        const float v0 = acc.thread_elements()[0], v1 = acc.thread_elements()[1];
                        if constexpr (SILU_MUL) {
                            const float u0 = simd_shuffle_xor(v0, 2), u1 = simd_shuffle_xor(v1, 2);
                            if ((fm & 1) == 0 && fm + 1 < valid) {
                                const int oc = (nb + fm) >> 1;
                                if (m0 + fn < M) oBase[size_t(m0 + fn) * outCols + oc] = static_cast<bfloat16_t>((v0 / (1.0f + exp(-v0))) * u0);
                                if (m0 + fn + 1 < M) oBase[size_t(m0 + fn + 1) * outCols + oc] = static_cast<bfloat16_t>((v1 / (1.0f + exp(-v1))) * u1);
                            }
                        } else if (fm < valid) {
                            const int orow = nb + fm;
                            if (m0 + fn < M) oBase[size_t(m0 + fn) * N + orow] = static_cast<bfloat16_t>(v0);
                            if (m0 + fn + 1 < M) oBase[size_t(m0 + fn + 1) * N + orow] = static_cast<bfloat16_t>(v1);
                        }
                    } else { simdgroup_store(acc, mine, 8); }
                }
                if constexpr (SK > 1) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int e = int(thread_index_in_threadgroup); e < NSG * 64; e += int(threads_per_threadgroup.x)) {
                        const int c = e & 7, nl = (e >> 3) & 7, sn = e >> 6, orow = int(threadgroup_position_in_grid.x) * 8 * NSG + sn * 8 + nl;
                        const int at = nl * 8 + c;
                        if (m0 + c < M && orow < N) {
                            float val = buf[sn * 64 + at];
                            #pragma unroll
                            for (int s = 1; s < SK; s++) val += buf[(s * NSG + sn) * 64 + at];
                            oBase[size_t(m0 + c) * N + orow] = static_cast<bfloat16_t>(val);
                        }
                        // Only this thread reads the SK partials of e, buf[s * NSG * 64 + e]; the
                        // barrier above ordered every write before it. Zero them after the read.
                        #pragma unroll
                        for (int s = 0; s < SK; s++) threadgroup_zero_owned(buf, uint(s * NSG * 64 + e));
                    }
                }
                """,
            header: metalHeader)
    }

    /// Carry-free signed-SWAR symmetric int5 GEMV (`M = 1...4`, 0 B spill on `g17s` & `g15d`).
    private static let symQ5GemvKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_sym_q5_gemv", inputNames: ["x", "wq", "scales"],
        outputNames: ["out"],
        source: """
            constexpr uint NG = uint(K / 64);
            const int rBase = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 2;
            if (rBase >= N) return;
            const uint lane = thread_index_in_simdgroup; const int r0 = rBase, r1 = min(rBase + 1, N - 1);
            const device uint *w0p = wq + size_t(r0) * NG * 10u, *w1p = wq + size_t(r1) * NG * 10u;
            const device half *s0p = scales + size_t(r0) * NG, *s1p = scales + size_t(r1) * NG;
            const device uint4* x4 = (const device uint4*)x;
            float acc0[M_CONST], acc1[M_CONST];
            for (int m = 0; m < M_CONST; m++) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
            constexpr int K8 = K / 8;
            if (int(lane) < K8) {
                uint gC = lane >> 3, subC = lane & 7u;
                half sc0C = s0p[gC], sc1C = s1p[gC];
                uint lo0C = w0p[gC * 10u + subC], hi0C = uint(((const device uchar*)(w0p + gC * 10u + 8u))[subC]);
                uint lo1C = w1p[gC * 10u + subC], hi1C = uint(((const device uchar*)(w1p + gC * 10u + 8u))[subC]);
                #pragma clang loop unroll(disable)
                for (int i = int(lane); i < K8; i += 32) {
                    const float sc0 = float(sc0C), sc1 = float(sc1C);
                    const uint lo0 = lo0C, hi0 = hi0C, lo1 = lo1C, hi1 = hi1C;
                    const int iN = i + 32;
                    if (iN < K8) {
                        const uint gN = uint(iN) >> 3, subN = uint(iN) & 7u;
                        sc0C = s0p[gN]; sc1C = s1p[gN];
                        lo0C = w0p[gN * 10u + subN]; hi0C = uint(((const device uchar*)(w0p + gN * 10u + 8u))[subN]);
                        lo1C = w1p[gN * 10u + subN]; hi1C = uint(((const device uchar*)(w1p + gN * 10u + 8u))[subN]);
                    }
                    const float4 w0e = float4(as_type<char4>(((lo0 << 3) & 0x78787878u) | dspark_q5_hi_expand(hi0 & 0xFu)));
                    const float4 w0o = float4(as_type<char4>(((lo0 >> 1) & 0x78787878u) | dspark_q5_hi_expand(hi0 >> 4)));
                    const float4 w1e = float4(as_type<char4>(((lo1 << 3) & 0x78787878u) | dspark_q5_hi_expand(hi1 & 0xFu)));
                    const float4 w1o = float4(as_type<char4>(((lo1 >> 1) & 0x78787878u) | dspark_q5_hi_expand(hi1 >> 4)));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; m++) {
                        float4 x0, x1; dspark_u4_bf16(x4[size_t(m) * K8 + i], x0, x1);
                        const float4 xe = float4(x0.x, x0.z, x1.x, x1.z), xo = float4(x0.y, x0.w, x1.y, x1.w);
                        acc0[m] = fma(sc0, dot(w0e, xe) + dot(w0o, xo), acc0[m]);
                        acc1[m] = fma(sc1, dot(w1e, xe) + dot(w1o, xo), acc1[m]);
                    }
                }
            }
            const size_t outCols = SILU_MUL ? size_t(N / 2) : size_t(N);
            for (int m = 0; m < M_CONST; m++) {
                const float v0 = simd_sum(acc0[m]), v1 = simd_sum(acc1[m]);
                if (lane == 0u) {
                    if constexpr (SILU_MUL) out[size_t(m) * outCols + (rBase >> 1)] = static_cast<bfloat16_t>((v0 / (1.0f + exp(-v0))) * v1);
                    else { out[size_t(m) * outCols + r0] = static_cast<bfloat16_t>(v0); if (rBase + 1 < N) out[size_t(m) * outCols + r1] = static_cast<bfloat16_t>(v1); }
                }
            }
            """, header: metalHeader)

    /// Coalesced `uint2` sym-Q8 GEMV (`M = 1...4`, 48-71 GPR, 0 B spill; optional 3-layer `BATCHED`).
    private static let symQ8GemvKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_sym_q8_gemv", inputNames: ["x", "wq", "scales"],
        outputNames: ["out"],
        source: """
            const int layer = BATCHED ? int(threadgroup_position_in_grid.y) : 0, rBase = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 2;
            if (rBase >= N) return;
            const uint lane = thread_index_in_simdgroup; const int r0 = rBase, r1 = min(rBase + 1, N - 1);
            const size_t wOff = BATCHED ? (size_t(layer) * N * (K / 8)) : 0, sOff = BATCHED ? (size_t(layer) * N * (K / 64)) : 0;
            const device uint2 *w0p = (const device uint2*)wq + wOff + size_t(r0) * (K / 8), *w1p = (const device uint2*)wq + wOff + size_t(r1) * (K / 8);
            const device half *s0p = scales + sOff + size_t(r0) * (K / 64), *s1p = scales + sOff + size_t(r1) * (K / 64);
            const device uint4* x4 = (const device uint4*)x + (BATCHED ? size_t(layer) * M_CONST * (K / 8) : 0);
            float acc0[M_CONST], acc1[M_CONST];
            for (int m = 0; m < M_CONST; m++) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
            for (int i = int(lane); i < K / 8; i += 32) {
                const float sc0 = float(s0p[i >> 3]), sc1 = float(s1p[i >> 3]);
                const uint2 u0 = w0p[i], u1 = w1p[i];
                const half4 w0a = half4(as_type<char4>(u0.x)), w0b = half4(as_type<char4>(u0.y)), w1a = half4(as_type<char4>(u1.x)), w1b = half4(as_type<char4>(u1.y));
                for (int m = 0; m < M_CONST; m++) {
                    float4 x0, x1; dspark_u4_bf16(x4[size_t(m) * (K / 8) + i], x0, x1);
                    acc0[m] = fma(sc0, dot(float4(w0a), x0) + dot(float4(w0b), x1), acc0[m]);
                    acc1[m] = fma(sc1, dot(float4(w1a), x0) + dot(float4(w1b), x1), acc1[m]);
                }
            }
            const size_t outCols = SILU_MUL ? size_t(N / 2) : size_t(N);
            device bfloat16_t* oBase = out + (BATCHED ? size_t(layer) * M_CONST * outCols : 0);
            for (int m = 0; m < M_CONST; m++) {
                const float v0 = simd_sum(acc0[m]), v1 = simd_sum(acc1[m]);
                if (lane == 0u) {
                    if constexpr (SILU_MUL) oBase[size_t(m) * outCols + (rBase >> 1)] = static_cast<bfloat16_t>((v0 / (1.0f + exp(-v0))) * v1);
                    else { oBase[size_t(m) * outCols + r0] = static_cast<bfloat16_t>(v0); if (rBase + 1 < N) oBase[size_t(m) * outCols + r1] = static_cast<bfloat16_t>(v1); }
                }
            }
            """, header: metalHeader)

    private static let addNormSource =
        addNormBody + """

            const device uint4* w4 = (const device uint4*)weight;
            device uint4* no4 = (device uint4*)normed + base8;
            if (tid < D8) dspark_write_norm(tid, w4, no4, a0, a1, inv);
            if (tid + 256u < D8) dspark_write_norm(tid + 256u, w4, no4, b0, b1, inv);
            """

    /// Fused `sum = fp32(residual) + fp32(x)`, optional `newResidual = bf16(sum)` (`WRITE_SUM`),
    /// `normed = bf16(rmsNorm(sum, weight, eps))`. Vectorized 128-bit (D % 8 == 0, D <= 4096).
    private static let addNormKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_add_norm",
        inputNames: ["x", "residual", "weight"],
        outputNames: ["normed", "newResidual"],
        source: addNormSource,
        header: metalHeader)

    private static let addNormBody = """
        constexpr uint D8 = uint(D / 8);
        const uint tid = thread_index_in_threadgroup;
        const size_t base8 = size_t(threadgroup_position_in_grid.x) * D8;
        const device uint4* x4 = (const device uint4*)x + base8;
        const device uint4* r4 = (const device uint4*)residual + base8;
        float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f);
        float ss = 0.0f;
        if (tid < D8) {
            float4 x0, x1, r0, r1;
            dspark_u4_bf16(x4[tid], x0, x1); dspark_u4_bf16(r4[tid], r0, r1);
            a0 = r0 + x0; a1 = r1 + x1;
            if constexpr (WRITE_SUM) { ((device uint4*)newResidual + base8)[tid] = dspark_pack8(a0, a1); }
            ss += dot(a0, a0) + dot(a1, a1);
        }
        if (tid + 256u < D8) {
            const uint i1 = tid + 256u;
            float4 x0, x1, r0, r1;
            dspark_u4_bf16(x4[i1], x0, x1); dspark_u4_bf16(r4[i1], r0, r1);
            b0 = r0 + x0; b1 = r1 + x1;
            if constexpr (WRITE_SUM) { ((device uint4*)newResidual + base8)[i1] = dspark_pack8(b0, b1); }
            ss += dot(b0, b0) + dot(b1, b1);
        }
        alignas(16) threadgroup float smem[8];
        const float inv = dspark_inv_rms(ss, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, D, as_type<float>(uint(EPS_BITS)), smem);
        threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, smem);
        """

    private static let addNormPrepareAffQ4Source =
        "static_assert(M_VAL <= 8, \"addNormPrepareAffQ4 supports at most 8 rows\");\n"
        + addNormBody + """

            const device uint4* w4 = (const device uint4*)weight;
            const uint row = threadgroup_position_in_grid.x;
            if (row >= uint(M_VAL)) return;
            const uint laneRow = ((row & 2u) >> 1u) | ((row & 4u) << 1u);
            for (uint i = tid; i < D8; i += 256u) {
                float4 w0, w1;
                dspark_u4_bf16(w4[i], w0, w1);
                const float4 lo = i == tid ? a0 : b0, hi = i == tid ? a1 : b1;
                const uint4 rounded = dspark_pack8(lo * inv * w0, hi * inv * w1);
                const half4 even = half4(as_type<bfloat4>(ushort4(rounded)));
                const half4 odd = half4(as_type<bfloat4>(ushort4(rounded >> 16u)));

                const uint g = i / 8u, kHalf = (i >> 2u) & 1u;
                const uint laneFM = ((i & 1u) << 2u) | ((i & 2u) << 3u);
                const size_t base = (g * 2u + kHalf) * 256u + (laneFM | laneRow) * 8u + (row & 1u);
                xPrep[base] = even.x;
                xPrep[base + 2u] = even.y;
                xPrep[base + 4u] = even.z;
                xPrep[base + 6u] = even.w;
                xPrep[base + 16u] = odd.x;
                xPrep[base + 18u] = odd.y;
                xPrep[base + 20u] = odd.z;
                xPrep[base + 22u] = odd.w;

                // Combine the two K halves, then reduce in the prepare kernel's fm-bit order.
                const half2 sums = half2((even.x + even.y) + (even.z + even.w),
                                         (odd.x + odd.y) + (odd.z + odd.w));
                const half2 other = simd_shuffle_xor(sums, 4);
                half2 sx = half2(0.0h) + (kHalf == 0u ? sums : other);
                sx += (kHalf == 0u ? other : sums);
                sx += sx.yx;
                sx += simd_shuffle_xor(sx, 1);
                sx += simd_shuffle_xor(sx, 2);
                if (i % 8u == 0u) gSums[g * 8u + row] = sx.x;
            }
            """

    /// One threadgroup per row of the eight-row tile. Each row owns disjoint half slots.
    private static let addNormPrepareAffQ4Kernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_add_norm_prep_aff_q4",
        inputNames: ["x", "residual", "weight"],
        outputNames: ["xPrep", "gSums", "newResidual"],
        source: addNormPrepareAffQ4Source,
        header: metalHeader)

    /// Fused block init (`[anchor, maskEmbed x (BLOCK-1)]` -> `residual` + layer-0 RMSNorm `normed`).
    /// Vectorized 128-bit (`D % 8 == 0, D <= 4096`), eliminates `concatenated` launch and `maskBlock`.
    private static let initBlockNormKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_init_block_norm",
        inputNames: ["anchor", "maskEmbed", "weight"],
        outputNames: ["normed", "residual"],
        source: """
            constexpr uint D8 = uint(D / 8);
            const uint r = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
            const uint b = r / uint(BLOCK), pos = r % uint(BLOCK);
            const device uint4* s4 = (pos == 0u)
                ? ((const device uint4*)anchor + size_t(b) * D8) : (const device uint4*)maskEmbed;
            const device uint4* w4 = (const device uint4*)weight;
            device uint4* r4 = (device uint4*)residual + size_t(r) * D8;
            device uint4* n4 = (device uint4*)normed + size_t(r) * D8;
            float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f);
            float ss = 0.0f;
            if (tid < D8) {
                const uint4 u = s4[tid]; r4[tid] = u;
                dspark_u4_bf16(u, a0, a1); ss += dot(a0, a0) + dot(a1, a1);
            }
            if (tid + 256u < D8) {
                const uint i1 = tid + 256u;
                const uint4 u = s4[i1]; r4[i1] = u;
                dspark_u4_bf16(u, b0, b1); ss += dot(b0, b0) + dot(b1, b1);
            }
            alignas(16) threadgroup float smem[8];
            const float inv = dspark_inv_rms(ss, simdgroup_index_in_threadgroup,
                thread_index_in_simdgroup, D, as_type<float>(uint(EPS_BITS)), smem);
            if (tid < D8) dspark_write_norm(tid, w4, n4, a0, a1, inv);
            if (tid + 256u < D8) dspark_write_norm(tid + 256u, w4, n4, b0, b1, inv);
            threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, smem);
            """,
        header: metalHeader)

    /// Fused `mixFeatures`: alpha-weighted sum of `F` target feature taps + FP32 RMSNorm -> bf16.
    private static let mixFeaturesKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_mix_features",
        inputNames: ["features", "alphaRow", "weight"],
        outputNames: ["out"],
        source: """
            constexpr uint D8 = uint(D / 8);
            const uint row = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
            const device uint4* f4 = (const device uint4*)features + size_t(row) * uint(F) * D8;
            const device uint4* w4 = (const device uint4*)weight;
            device uint4* o4 = (device uint4*)out + size_t(row) * D8;
            float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f);
            float ss = 0.0f;
            if (tid < D8) {
                for (int tap = 0; tap < F; tap++) {
                    float4 f0, f1; dspark_u4_bf16(f4[size_t(tap) * D8 + tid], f0, f1);
                    const float4 al = float4(alphaRow[tap]);
                    a0 = fma(f0, al, a0); a1 = fma(f1, al, a1);
                }
                ss += dot(a0, a0) + dot(a1, a1);
            }
            if (tid + 256u < D8) {
                const uint i1 = tid + 256u;
                for (int tap = 0; tap < F; tap++) {
                    float4 f0, f1; dspark_u4_bf16(f4[size_t(tap) * D8 + i1], f0, f1);
                    const float4 al = float4(alphaRow[tap]);
                    b0 = fma(f0, al, b0); b1 = fma(f1, al, b1);
                }
                ss += dot(b0, b0) + dot(b1, b1);
            }
            alignas(16) threadgroup float smem[8];
            const float inv = dspark_inv_rms(ss, simdgroup_index_in_threadgroup,
                thread_index_in_simdgroup, D, as_type<float>(uint(EPS_BITS)), smem);
            if (tid < D8) dspark_write_norm(tid, w4, o4, a0, a1, inv);
            if (tid + 256u < D8) dspark_write_norm(tid + 256u, w4, o4, b0, b1, inv);
            threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, smem);
            """,
        header: metalHeader)

    /// Fused `qNorm + kNorm + RoPE + transpose` for either fused `qkv [B, BLOCK, (QH+2*KVH)*HD]`
    /// (`SPLIT == false`) or split `q [B, Q_ROWS, QH*HD]` + `kv [B, BLOCK, 2*KVH*HD]` (`SPLIT == true`).
    private static let qkvNormRoPEKernel = makeQKVNormRoPE(seeded: false)
    private static let seedQKVNormRoPEKernel = makeQKVNormRoPE(seeded: true)
    private static func makeQKVNormRoPE(seeded: Bool) -> MLXFast.MLXFastKernel {
        // Only the source row changes. Positions and output rows stay local
        // to the current block, including all seven copies of the mask.
        let seedRow = "(tok == 0u ? size_t(seed[0]) : size_t(VOCAB_LIMIT))"
        let qRow = seeded ? seedRow : "size_t(b) * BLOCK + tok + uint(Q_OFFSET)"
        let kvRow = seeded ? seedRow : "size_t(b) * BLOCK + tok"
        return dsparkNonNAXMetalKernel(
            name: seeded ? "inkling2_dspark_seed_qkv_norm_rope" : "inkling2_dspark_qkv_norm_rope",
            inputNames: ["q", "kv", "qNorm", "kNorm", "freqs", "positions"]
                + (seeded ? ["seed"] : []),
            outputNames: ["qOut", "kOut", "vOut"],
            source: """
                constexpr uint HALF = uint(HD / 2);
                static_assert(HALF / 32u <= 4u, "qkvNormRoPE smem[4] requires HALF <= 128");
                const uint B = uint(q_shape[0]), BLOCK = uint(kv_shape[1]);
                const uint tg = threadgroup_position_in_grid.x, i = thread_index_in_threadgroup;
                bool isQ;
                uint b, tok, outHead;
                float x1, x2;
                if (!SPLIT) {
                    constexpr uint TOTAL_H = uint(QH + 2 * KVH);
                    const uint qTotal = B * uint(Q_ROWS) * uint(QH);
                    isQ = tg < qTotal;
                    if (isQ) {
                        outHead = tg % uint(QH);
                        const uint bt = tg / uint(QH);
                        tok = bt % uint(Q_ROWS);
                        b = bt / uint(Q_ROWS);
                        const size_t inBase = ((\(qRow)) * TOTAL_H + outHead) * uint(HD);
                        x1 = float(q[inBase + i]);
                        x2 = float(q[inBase + i + HALF]);
                    } else {
                        const uint kvTg = tg - qTotal, kvH2 = uint(2 * KVH);
                        const uint head = kvTg % kvH2, bt = kvTg / kvH2;
                        tok = bt % BLOCK;
                        b = bt / BLOCK;
                        const size_t inBase = ((\(kvRow)) * TOTAL_H + uint(QH) + head) * uint(HD);
                        if (head >= uint(KVH)) {
                            const size_t oBase = ((size_t(b) * uint(KVH) + (head - uint(KVH))) * BLOCK + tok) * uint(HD);
                            vOut[oBase + i] = q[inBase + i];
                            vOut[oBase + i + HALF] = q[inBase + i + HALF];
                            return;
                        }
                        outHead = head;
                        x1 = float(q[inBase + i]);
                        x2 = float(q[inBase + i + HALF]);
                    }
                } else {
                    const uint qTotal = B * uint(Q_ROWS) * uint(QH);
                    isQ = tg < qTotal;
                    if (isQ) {
                        outHead = tg % uint(QH);
                        const uint bt = tg / uint(QH);
                        tok = bt % uint(Q_ROWS);
                        b = bt / uint(Q_ROWS);
                        const size_t inBase = (size_t(bt) * uint(QH) + outHead) * uint(HD);
                        x1 = float(q[inBase + i]);
                        x2 = float(q[inBase + i + HALF]);
                    } else {
                        const uint kvTg = tg - qTotal, kvH2 = uint(2 * KVH);
                        const uint head = kvTg % kvH2, bt = kvTg / kvH2;
                        tok = bt % BLOCK;
                        b = bt / BLOCK;
                        const size_t inBase = (size_t(bt) * kvH2 + head) * uint(HD);
                        if (head >= uint(KVH)) {
                            const size_t oBase = ((size_t(b) * uint(KVH) + (head - uint(KVH))) * BLOCK + tok) * uint(HD);
                            vOut[oBase + i] = kv[inBase + i];
                            vOut[oBase + i + HALF] = kv[inBase + i + HALF];
                            return;
                        }
                        outHead = head;
                        x1 = float(kv[inBase + i]);
                        x2 = float(kv[inBase + i + HALF]);
                    }
                }
                float ss = simd_sum(fma(x1, x1, x2 * x2));
                alignas(16) threadgroup float smem[4];
                if (thread_index_in_simdgroup == 0u) { smem[simdgroup_index_in_threadgroup] = ss; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < HALF / 32u; s++) { total += smem[s]; }
                const float invRms = rsqrt(total / float(HD) + as_type<float>(uint(EPS_BITS)));
                const device bfloat16_t* nw = isQ ? qNorm : kNorm;
                const float n1 = float(static_cast<bfloat16_t>(x1 * invRms * float(nw[i])));
                const float n2 = float(static_cast<bfloat16_t>(x2 * invRms * float(nw[i + HALF])));
                const float theta = float(positions[b] + (isQ ? Q_OFFSET : 0) + int(tok)) / freqs[i];
                const float c = metal::fast::cos(theta), s = metal::fast::sin(theta);
                const bfloat16_t r1 = static_cast<bfloat16_t>(n1 * c - n2 * s);
                const bfloat16_t r2 = static_cast<bfloat16_t>(n1 * s + n2 * c);
                if (isQ) {
                    const size_t oBase = ((size_t(b) * uint(QH) + outHead) * uint(Q_ROWS) + tok) * uint(HD);
                    qOut[oBase + i] = r1;
                    qOut[oBase + i + HALF] = r2;
                } else {
                    const size_t oBase = ((size_t(b) * uint(KVH) + outHead) * BLOCK + tok) * uint(HD);
                    kOut[oBase + i] = r1;
                    kOut[oBase + i + HALF] = r2;
                }
                threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, smem);
                """, header: Inkling2Scratch.metalSource)
    }

    /// Fused `kNormContext + RoPE + transpose` over `[N, 2 * KVH * HD]` -> `[1, KVH, N, HD]` K & V.
    private static let ctxKVNormRoPEKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_ctx_kv_norm_rope",
        inputNames: ["kv", "kNorm", "freqs", "startPos"],
        outputNames: ["kOut", "vOut"],
        source: """
            constexpr uint HALF = uint(HD / 2);
            static_assert(HALF / 32u <= 4u, "ctxKVNormRoPE smem[4] requires HALF <= 128");
            constexpr uint TOTAL_H = uint(2 * KVH);
            const uint N = uint(kv_shape[0]);
            const uint tg = threadgroup_position_in_grid.x;
            const uint i = thread_index_in_threadgroup;
            const uint head = tg % TOTAL_H;
            const uint tok = tg / TOTAL_H;
            const size_t inBase = (size_t(tok) * TOTAL_H + head) * HD;
            if (head >= uint(KVH)) {
                const uint vh = head - uint(KVH);
                const size_t oBase = (size_t(vh) * N + tok) * HD;
                vOut[oBase + i] = kv[inBase + i];
                vOut[oBase + i + HALF] = kv[inBase + i + HALF];
                return;
            }
            const float x1 = float(kv[inBase + i]);
            const float x2 = float(kv[inBase + i + HALF]);
            float ss = fma(x1, x1, x2 * x2);
            ss = simd_sum(ss);
            alignas(16) threadgroup float smem[4];
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (lane == 0u) {
                smem[sg] = ss;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            constexpr uint NSG_NORM = HALF / 32u;
            float total = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < NSG_NORM; s++) {
                total += smem[s];
            }
            const float eps = as_type<float>(uint(EPS_BITS));
            const float invRms = rsqrt(total / float(HD) + eps);
            const float n1 = float(static_cast<bfloat16_t>(x1 * invRms * float(kNorm[i])));
            const float n2 = float(static_cast<bfloat16_t>(x2 * invRms * float(kNorm[i + HALF])));
            const float pos = float(startPos[0] + int(tok));
            const float theta = pos / freqs[i];
            const float c = metal::fast::cos(theta);
            const float s = metal::fast::sin(theta);
            const size_t oBase = (size_t(head) * N + tok) * HD;
            kOut[oBase + i] = static_cast<bfloat16_t>(n1 * c - n2 * s);
            kOut[oBase + i + HALF] = static_cast<bfloat16_t>(n1 * s + n2 * c);
            threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, smem);
            """, header: Inkling2Scratch.metalSource)

    private static let sdpaSeparateProbabilitiesEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_DSPARK_SEPARATE_PROBABILITIES", default: true)

    private static let sdpaLaneOperandsEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_DSPARK_LANE_OPERANDS", default: true)

    /// Extend `LANE_OPERANDS` direct KV loads to ragged short tiles and context/block seams
    /// (`DARKBLOOM_INKLING2_DSPARK_NOSTG=0` restores `tgKV` staging; default ON, 0-ULP).
    private static let sdpaNoKVStagingEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_DSPARK_NOSTG", default: true)

    /// Fused FlashDecoding Stage 1 (`B = 1`, `Q_ROWS ∈ 2...8`, `BLOCK = 8`, `D = 128`, `2 * GQA`
    /// simdgroups splitting `D` in half; `DIRECT_KV` enables direct device `simdgroup_load` for
    /// 8-row-aligned KV tiles on M5/NAX: 78 GPR / 0 B spill on `g17s`; TG-staged 62 GPR on `g15d`).
    private static let sdpaPartKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_sdpa_part",
        inputNames: ["q", "ctxK", "ctxV", "blkK", "blkV", "meta"],
        outputNames: ["pOut", "pMax", "pSum"],
        source: """
            constexpr int D = 128, BLOCK = 8, BK = 16;
            static_assert(!SEPARATE_PROBABILITIES || (DIRECT_KV && GQA == 3));
            static_assert(!LANE_OPERANDS || SEPARATE_PROBABILITIES);
            static_assert(!NO_KV_STAGING || LANE_OPERANDS);
            const uint tg = threadgroup_position_in_grid.x;
            const uint kvh = tg / uint(SPLIT_K), sp = tg % uint(SPLIT_K);
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            [[maybe_unused]] const uint tid = thread_index_in_threadgroup;
            const uint qIdx = sg % uint(GQA), dh = sg / uint(GQA);
            const uint qh = kvh * uint(GQA) + qIdx;
            const int cap = int(ctxK_shape[2]), startSlot = meta[0], ctxLen = meta[1];
            const int totalT = ctxLen + BLOCK, chunk = (totalT + SPLIT_K - 1) / SPLIT_K;
            const int tStart = int(sp) * chunk, tEnd = min(totalT, tStart + chunk);
            const float scale = rsqrt(float(D));
            const int fm = ((int(lane) / 4) & 4) + ((int(lane) / 2) % 4);
            const int fn = (((int(lane) / 4) & 2) * 2) + ((int(lane) % 2) * 2);
            const device bfloat16_t* qRowPtr = q + (size_t(qh) * uint(Q_ROWS) + uint(min(fm, Q_ROWS - 1))) * uint(D) + dh * 64u + uint(fn);
            [[maybe_unused]] alignas(16) threadgroup bfloat16_t tgKV[NO_KV_STAGING ? 1 : BK * D];
            alignas(16) threadgroup float tgS[2 * GQA * BLOCK * BK];
            alignas(16) threadgroup float tgAlpha[GQA * BLOCK];
            alignas(16) threadgroup float tgM[SEPARATE_PROBABILITIES ? 1 : GQA * BLOCK];
            alignas(16) threadgroup float tgL[SEPARATE_PROBABILITIES ? 1 : GQA * BLOCK];
            alignas(16) threadgroup bfloat16_t tgP[SEPARATE_PROBABILITIES ? GQA * BLOCK * BK : 1];
            float ownedMax = -INFINITY, ownedSum = 0.0f;
            if constexpr (!SEPARATE_PROBABILITIES) {
                if (dh == 0u && lane < uint(BLOCK)) {
                    tgM[qIdx * BLOCK + lane] = -INFINITY; tgL[qIdx * BLOCK + lane] = 0.0f;
                }
            }
            const size_t ctxOffH = size_t(kvh) * cap * D, blkOffH = size_t(kvh) * BLOCK * D;
            #define OINIT(k) simdgroup_float8x8 o##k = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            OINIT(0) OINIT(1) OINIT(2) OINIT(3) OINIT(4) OINIT(5) OINIT(6) OINIT(7)
            #undef OINIT
            if constexpr (!SEPARATE_PROBABILITIES) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int t0 = tStart; t0 < tEnd; t0 += BK) {
                const int tileLen = min(BK, tEnd - t0);
                [[maybe_unused]] bool second = false, direct = false, ctx0 = false, ctx1 = false;
                [[maybe_unused]] size_t off0 = 0, off1 = 0;
                if constexpr (!NO_KV_STAGING) {
                    const int seam = ctxLen - t0;
                    second = tileLen == BK;
                    direct = DIRECT_KV && (tileLen == 8 || second) && (seam <= 0 || seam == 8 || seam >= tileLen);
                    ctx0 = t0 < ctxLen; ctx1 = t0 + 8 < ctxLen;
                    off0 = !direct ? 0 : (ctx0 ? ctxOffH + size_t(startSlot + t0) * D
                                               : blkOffH + size_t(t0 - ctxLen) * D);
                    off1 = !(direct && second) ? 0 : (ctx1 ? ctxOffH + size_t(startSlot + t0 + 8) * D
                                                           : blkOffH + size_t(t0 + 8 - ctxLen) * D);
                    if (!direct) {
                        for (int idx = int(tid); idx < BK * (D / 8); idx += 2 * GQA * 32) {
                            const int tk = idx >> 4, d8 = (idx & 15) << 3, t = t0 + tk;
                            uint4 val = uint4(0u);
                            if (t < tEnd) {
                                const bool inCtx = t < ctxLen;
                                val = *((const device uint4*)(inCtx ? (ctxK + ctxOffH + size_t(startSlot + t) * D + d8)
                                                                    : (blkK + blkOffH + size_t(t - ctxLen) * D + d8)));
                            }
                            *((threadgroup uint4*)(tgKV + tk * D + d8)) = val;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                // Match the two hardware fragment elements owned by each lane.
                #define LANE_LOAD(mat, src, stride, trans) { \\
                    auto ink2Src = (src); \\
                    if constexpr (trans) { \\
                        mat.thread_elements()[0] = ink2Src[fn * (stride) + fm]; \\
                        mat.thread_elements()[1] = ink2Src[(fn + 1) * (stride) + fm]; \\
                    } else { \\
                        mat.thread_elements()[0] = ink2Src[fm * (stride) + fn]; \\
                        mat.thread_elements()[1] = ink2Src[fm * (stride) + fn + 1]; \\
                    } \\
                }
                #define LOAD_OPERAND(mat, src, stride, trans) \\
                    if constexpr (LANE_OPERANDS) { LANE_LOAD(mat, src, stride, trans) } \\
                    else { simdgroup_load(mat, src, stride, ulong2(0, 0), trans); }
                #define LOAD_PAIR(lowMat, highMat, first, high, col, trans) \
                    if constexpr (DIRECT_KV) { \
                        if (direct) { \
                            LOAD_OPERAND(lowMat, first + dh * 64u + col, D, trans) \
                            if (second) { LOAD_OPERAND(highMat, high + dh * 64u + col, D, trans) } \
                            else { highMat = make_filled_simdgroup_matrix<bfloat16_t, 8, 8>(bfloat16_t(0)); } \
                        } else { \
                            LOAD_OPERAND(lowMat, tgKV + dh * 64u + col, D, trans) \
                            LOAD_OPERAND(highMat, tgKV + 8 * D + dh * 64u + col, D, trans) \
                        } \
                    } else { \
                        LOAD_OPERAND(lowMat, tgKV + dh * 64u + col, D, trans) \
                        LOAD_OPERAND(highMat, tgKV + 8 * D + dh * 64u + col, D, trans) \
                    }
                if constexpr (NO_KV_STAGING) {
                    auto resolveK = [&](int t) -> const device bfloat16_t* {
                        if (t >= tEnd) return nullptr;
                        return (t < ctxLen)
                            ? (ctxK + ctxOffH + size_t(startSlot + t) * D + dh * 64u + uint(fm))
                            : (blkK + blkOffH + size_t(t - ctxLen) * D + dh * 64u + uint(fm));
                    };
                    const device bfloat16_t* k00 = resolveK(t0 + fn);
                    const device bfloat16_t* k01 = resolveK(t0 + fn + 1);
                    const device bfloat16_t* k10 = resolveK(t0 + 8 + fn);
                    const device bfloat16_t* k11 = resolveK(t0 + 8 + fn + 1);
                    #pragma clang loop unroll(disable)
                    for (int c = 0; c < 8; c++) {
                        simdgroup_matrix<bfloat16_t, 8, 8> qm, k0, k1;
                        qm.thread_elements()[0] = qRowPtr[c * 8];
                        qm.thread_elements()[1] = qRowPtr[c * 8 + 1];
                        k0.thread_elements()[0] = (k00 != nullptr) ? k00[c * 8] : bfloat16_t(0);
                        k0.thread_elements()[1] = (k01 != nullptr) ? k01[c * 8] : bfloat16_t(0);
                        k1.thread_elements()[0] = (k10 != nullptr) ? k10[c * 8] : bfloat16_t(0);
                        k1.thread_elements()[1] = (k11 != nullptr) ? k11[c * 8] : bfloat16_t(0);
                        simdgroup_multiply_accumulate(s0, qm, k0, s0);
                        simdgroup_multiply_accumulate(s1, qm, k1, s1);
                    }
                } else {
                    const device bfloat16_t* qPtr = q + size_t(qh) * BLOCK * D + dh * 64u;
                    const device bfloat16_t* kFirst = (ctx0 ? ctxK : blkK) + off0;
                    const device bfloat16_t* kHigh = (ctx1 ? ctxK : blkK) + off1;
                    #pragma clang loop unroll(disable)
                    for (int c = 0; c < 8; c++) {
                        simdgroup_matrix<bfloat16_t, 8, 8> qm, k0, k1;
                        if constexpr (Q_ROWS == 8 && !LANE_OPERANDS) {
                            simdgroup_load(qm, qPtr + c * 8, D);
                        } else {
                            qm.thread_elements()[0] = qRowPtr[c * 8];
                            qm.thread_elements()[1] = qRowPtr[c * 8 + 1];
                        }
                        LOAD_PAIR(k0, k1, kFirst, kHigh, (c * 8), true)
                        simdgroup_multiply_accumulate(s0, qm, k0, s0);
                        simdgroup_multiply_accumulate(s1, qm, k1, s1);
                    }
                }
                threadgroup float* myS = tgS + (dh * GQA + qIdx) * BLOCK * BK;
                if constexpr (LANE_OPERANDS) {
                    const int scoreIndex = fm * BK + fn;
                    myS[scoreIndex] = s0.thread_elements()[0];
                    myS[scoreIndex + 1] = s0.thread_elements()[1];
                    myS[scoreIndex + 8] = s1.thread_elements()[0];
                    myS[scoreIndex + 9] = s1.thread_elements()[1];
                } else {
                    simdgroup_store(s0, myS, BK); simdgroup_store(s1, myS + 8, BK);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if constexpr (!NO_KV_STAGING) {
                    if (!direct) {
                        for (int idx = int(tid); idx < BK * (D / 8); idx += 2 * GQA * 32) {
                            const int tk = idx >> 4, d8 = (idx & 15) << 3, t = t0 + tk;
                            uint4 val = uint4(0u);
                            if (t < tEnd) {
                                const bool inCtx = t < ctxLen;
                                val = *((const device uint4*)(inCtx ? (ctxV + ctxOffH + size_t(startSlot + t) * D + d8)
                                                                    : (blkV + blkOffH + size_t(t - ctxLen) * D + d8)));
                            }
                            *((threadgroup uint4*)(tgKV + tk * D + d8)) = val;
                        }
                    }
                }
                threadgroup bfloat16_t* myP = SEPARATE_PROBABILITIES
                    ? tgP + qIdx * BLOCK * BK
                    : reinterpret_cast<threadgroup bfloat16_t*>(tgS + qIdx * BLOCK * BK);
                if (dh == 0u) {
                    threadgroup float* sLo = tgS + qIdx * BLOCK * BK;
                    threadgroup float* sHi = tgS + (GQA + qIdx) * BLOCK * BK;
                    const uint row = lane >> 2;
                    const int c0 = int((lane & 3u) << 2);
                    const bool liveR = (Q_ROWS == 8) || (row < uint(Q_ROWS));
                    const float sv0 = (liveR && c0 + 0 < tileLen) ? ((sLo[row * BK + c0 + 0] + sHi[row * BK + c0 + 0]) * scale) : -INFINITY;
                    const float sv1 = (liveR && c0 + 1 < tileLen) ? ((sLo[row * BK + c0 + 1] + sHi[row * BK + c0 + 1]) * scale) : -INFINITY;
                    const float sv2 = (liveR && c0 + 2 < tileLen) ? ((sLo[row * BK + c0 + 2] + sHi[row * BK + c0 + 2]) * scale) : -INFINITY;
                    const float sv3 = (liveR && c0 + 3 < tileLen) ? ((sLo[row * BK + c0 + 3] + sHi[row * BK + c0 + 3]) * scale) : -INFINITY;
                    float rmax = max(max(sv0, sv1), max(sv2, sv3));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1)); rmax = max(rmax, simd_shuffle_xor(rmax, 2));
                    float mOld;
                    if constexpr (SEPARATE_PROBABILITIES) {
                        // One lane retains the running state for each four-lane row.
                        mOld = as_type<float>(simd_shuffle(as_type<uint>(ownedMax), ushort(lane & ~3u)));
                    } else {
                        mOld = tgM[qIdx * BLOCK + row];
                    }
                    const float mNew = max(mOld, rmax);
                    const float alpha = (mOld == -INFINITY || !isfinite(mNew)) ? 0.0f : exp(mOld - mNew);
                    const bool okM = liveR && isfinite(mNew);
                    const float pv0 = (c0 + 0 < tileLen && okM) ? exp(sv0 - mNew) : 0.0f;
                    const float pv1 = (c0 + 1 < tileLen && okM) ? exp(sv1 - mNew) : 0.0f;
                    const float pv2 = (c0 + 2 < tileLen && okM) ? exp(sv2 - mNew) : 0.0f;
                    const float pv3 = (c0 + 3 < tileLen && okM) ? exp(sv3 - mNew) : 0.0f;
                    if constexpr (!SEPARATE_PROBABILITIES) {
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    myP[row * BK + c0 + 0] = static_cast<bfloat16_t>(pv0); myP[row * BK + c0 + 1] = static_cast<bfloat16_t>(pv1);
                    myP[row * BK + c0 + 2] = static_cast<bfloat16_t>(pv2); myP[row * BK + c0 + 3] = static_cast<bfloat16_t>(pv3);
                    float rsum = (pv0 + pv1) + (pv2 + pv3);
                    rsum += simd_shuffle_xor(rsum, 1); rsum += simd_shuffle_xor(rsum, 2);
                    if ((lane & 3u) == 0u) {
                        if constexpr (SEPARATE_PROBABILITIES) {
                            ownedMax = mNew;
                            ownedSum = ownedSum * alpha + rsum;
                        } else {
                            tgM[qIdx * BLOCK + row] = mNew;
                            tgL[qIdx * BLOCK + row] = tgL[qIdx * BLOCK + row] * alpha + rsum;
                        }
                        tgAlpha[qIdx * BLOCK + row] = alpha;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float aL = tgAlpha[qIdx * BLOCK + fm];
                simdgroup_matrix<bfloat16_t, 8, 8> p0, p1, v0, v1;
                LOAD_OPERAND(p0, myP, BK, false)
                LOAD_OPERAND(p1, myP + 8, BK, false)
                if constexpr (NO_KV_STAGING) {
                    auto resolveV = [&](int t) -> const device bfloat16_t* {
                        if (t >= tEnd) return nullptr;
                        return (t < ctxLen)
                            ? (ctxV + ctxOffH + size_t(startSlot + t) * D + dh * 64u + uint(fn))
                            : (blkV + blkOffH + size_t(t - ctxLen) * D + dh * 64u + uint(fn));
                    };
                    const device bfloat16_t* vPtr0 = resolveV(t0 + fm);
                    const device bfloat16_t* vPtr1 = resolveV(t0 + 8 + fm);
                    #define SACC_NOSTG(oi, ci) oi.thread_elements()[0] *= aL; oi.thread_elements()[1] *= aL; \
                        if (vPtr0 != nullptr) { v0.thread_elements()[0] = vPtr0[(ci) * 8]; v0.thread_elements()[1] = vPtr0[(ci) * 8 + 1]; } \
                        else { v0.thread_elements()[0] = bfloat16_t(0); v0.thread_elements()[1] = bfloat16_t(0); } \
                        if (vPtr1 != nullptr) { v1.thread_elements()[0] = vPtr1[(ci) * 8]; v1.thread_elements()[1] = vPtr1[(ci) * 8 + 1]; } \
                        else { v1.thread_elements()[0] = bfloat16_t(0); v1.thread_elements()[1] = bfloat16_t(0); } \
                        simdgroup_multiply_accumulate(oi, p0, v0, oi); simdgroup_multiply_accumulate(oi, p1, v1, oi);
                    SACC_NOSTG(o0,0) SACC_NOSTG(o1,1) SACC_NOSTG(o2,2) SACC_NOSTG(o3,3)
                    SACC_NOSTG(o4,4) SACC_NOSTG(o5,5) SACC_NOSTG(o6,6) SACC_NOSTG(o7,7)
                    #undef SACC_NOSTG
                } else {
                    const device bfloat16_t* vFirst = (ctx0 ? ctxV : blkV) + off0;
                    const device bfloat16_t* vHigh = (ctx1 ? ctxV : blkV) + off1;
                    #define SACC(oi, ci) oi.thread_elements()[0] *= aL; oi.thread_elements()[1] *= aL; \
                        LOAD_PAIR(v0, v1, vFirst, vHigh, ((ci) * 8), false) \
                        simdgroup_multiply_accumulate(oi, p0, v0, oi); simdgroup_multiply_accumulate(oi, p1, v1, oi);
                    SACC(o0,0) SACC(o1,1) SACC(o2,2) SACC(o3,3) SACC(o4,4) SACC(o5,5) SACC(o6,6) SACC(o7,7)
                    #undef SACC
                }
                #undef LOAD_PAIR
                #undef LOAD_OPERAND
                #undef LANE_LOAD
                // The next score barrier drains these probability reads before new
                // probabilities are written. Staged K/V also needs protection
                // before another tile can overwrite its shared K/V panel.
                if constexpr (!NO_KV_STAGING) {
                    if (!SEPARATE_PROBABILITIES || !direct) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            device float* oDst = pOut + size_t(qh * uint(SPLIT_K) + sp) * uint(Q_ROWS) * uint(D) + dh * 64u;
            if constexpr (Q_ROWS == 8 && !LANE_OPERANDS) {
                #define OST(oi, ci) simdgroup_store(oi, oDst + (ci) * 8, D);
                OST(o0,0) OST(o1,1) OST(o2,2) OST(o3,3) OST(o4,4) OST(o5,5) OST(o6,6) OST(o7,7)
                #undef OST
            } else if (fm < Q_ROWS) {
                device float* oRow = oDst + size_t(fm) * uint(D) + uint(fn);
                #define OSTR(oi, ci) oRow[(ci) * 8] = oi.thread_elements()[0]; oRow[(ci) * 8 + 1] = oi.thread_elements()[1];
                OSTR(o0,0) OSTR(o1,1) OSTR(o2,2) OSTR(o3,3) OSTR(o4,4) OSTR(o5,5) OSTR(o6,6) OSTR(o7,7)
                #undef OSTR
            }
            if constexpr (SEPARATE_PROBABILITIES) {
                const uint row = lane >> 2;
                if (dh == 0u && (lane & 3u) == 0u && row < uint(Q_ROWS)) {
                    const size_t sIdx = size_t(qh * uint(SPLIT_K) + sp) * uint(Q_ROWS) + row;
                    pMax[sIdx] = ownedMax; pSum[sIdx] = ownedSum;
                }
            } else if (dh == 0u && lane < uint(Q_ROWS)) {
                const size_t sIdx = size_t(qh * uint(SPLIT_K) + sp) * uint(Q_ROWS) + lane;
                pMax[sIdx] = tgM[qIdx * BLOCK + lane]; pSum[sIdx] = tgL[qIdx * BLOCK + lane];
            }
            // Placeholder arrays (one element) that this configuration never touches are
            // skipped. Nothing follows, so no closing barrier.
            threadgroup_clear_exit(tid, threads_per_threadgroup.x, tgS, tgAlpha);
            if constexpr (!NO_KV_STAGING) {
                threadgroup_zero_exit(tid, threads_per_threadgroup.x, tgKV);
            }
            if constexpr (SEPARATE_PROBABILITIES) {
                threadgroup_zero_exit(tid, threads_per_threadgroup.x, tgP);
            } else {
                threadgroup_zero_exit(tid, threads_per_threadgroup.x, tgM, tgL);
            }
            """,
        header: metalHeader)

    /// Zero-threadgroup-memory, zero-alloca SIMD FlashDecoding Stage 1 for trimmed final-layer
    /// attention: attends `Q_ROWS` (`1 ... 7`) queries against contiguous `ctxK/ctxV` + `K_BLOCK = 8`.
    private static let sdpaPartTrimKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_sdpa_part_trim",
        inputNames: ["q", "ctxK", "ctxV", "blkK", "blkV", "meta"],
        outputNames: ["pOut", "pMax", "pSum"],
        source: """
            constexpr int D = 128;
            const uint tg = threadgroup_position_in_grid.x;
            const uint kvh = tg / uint(SPLIT_K), sp = tg % uint(SPLIT_K);
            const uint lane = thread_index_in_simdgroup, d4 = lane * 4u;
            const uint qh = kvh * uint(GQA) + simdgroup_index_in_threadgroup;
            const int cap = int(ctxK_shape[2]), startSlot = meta[0], ctxLen = meta[1];
            const int totalT = ctxLen + K_BLOCK, chunk = (totalT + SPLIT_K - 1) / SPLIT_K;
            const int tStart = int(sp) * chunk, tEnd = min(totalT, tStart + chunk);
            const float scale = rsqrt(float(D));
            const device bfloat16_t* qHead = q + size_t(qh) * uint(Q_ROWS) * uint(D) + d4;
            #define TRIM_DECL(k) \
                float4 q##k = float4(0.0f), o##k = float4(0.0f); \
                float m##k = -INFINITY, l##k = 0.0f; \
                if constexpr (Q_ROWS > k) { \
                    const uint2 qu = *((const device uint2*)(qHead + size_t(k) * uint(D))); \
                    q##k = float4(as_type<float>(qu.x << 16), as_type<float>(qu.x & 0xFFFF0000u), \
                                  as_type<float>(qu.y << 16), as_type<float>(qu.y & 0xFFFF0000u)) * scale; \
                }
            TRIM_DECL(0) TRIM_DECL(1) TRIM_DECL(2) TRIM_DECL(3) TRIM_DECL(4) TRIM_DECL(5) TRIM_DECL(6)
            #undef TRIM_DECL
            const device bfloat16_t* ctxKHead = ctxK + size_t(kvh) * uint(cap) * uint(D) + d4;
            const device bfloat16_t* ctxVHead = ctxV + size_t(kvh) * uint(cap) * uint(D) + d4;
            const device bfloat16_t* blkKHead = blkK + size_t(kvh) * uint(K_BLOCK) * uint(D) + d4;
            const device bfloat16_t* blkVHead = blkV + size_t(kvh) * uint(K_BLOCK) * uint(D) + d4;
            #define TRIM_STEP(k) \
                if constexpr (Q_ROWS > k) { \
                    const float score = simd_sum(dot(q##k, kv)); \
                    if (isfinite(score)) { \
                        if (m##k == -INFINITY) { \
                            m##k = score; l##k = 1.0f; o##k = vv; \
                        } else if (score > m##k) { \
                            const float alpha = exp(m##k - score); \
                            m##k = score; \
                            l##k = fma(l##k, alpha, 1.0f); \
                            o##k = fma(o##k, float4(alpha), vv); \
                        } else { \
                            const float p = exp(score - m##k); \
                            l##k += p; \
                            o##k = fma(vv, float4(p), o##k); \
                        } \
                    } \
                }
            for (int t = tStart; t < tEnd; t++) {
                const bool inCtx = t < ctxLen;
                const size_t off = (inCtx ? size_t(startSlot + t) : size_t(t - ctxLen)) * uint(D);
                const uint2 ku = *((const device uint2*)((inCtx ? ctxKHead : blkKHead) + off));
                const uint2 vu = *((const device uint2*)((inCtx ? ctxVHead : blkVHead) + off));
                const float4 kv = float4(as_type<float>(ku.x << 16), as_type<float>(ku.x & 0xFFFF0000u),
                                         as_type<float>(ku.y << 16), as_type<float>(ku.y & 0xFFFF0000u));
                const float4 vv = float4(as_type<float>(vu.x << 16), as_type<float>(vu.x & 0xFFFF0000u),
                                         as_type<float>(vu.y << 16), as_type<float>(vu.y & 0xFFFF0000u));
                TRIM_STEP(0) TRIM_STEP(1) TRIM_STEP(2) TRIM_STEP(3) TRIM_STEP(4) TRIM_STEP(5) TRIM_STEP(6)
            }
            #undef TRIM_STEP
            device float* oDst = pOut + size_t(qh * uint(SPLIT_K) + sp) * uint(Q_ROWS) * uint(D) + d4;
            const size_t sBase = size_t(qh * uint(SPLIT_K) + sp) * uint(Q_ROWS);
            #define TRIM_OUT(k) \
                if constexpr (Q_ROWS > k) { \
                    *((device float4*)(oDst + size_t(k) * uint(D))) = o##k; \
                    if (lane == 0u) { pMax[sBase + uint(k)] = m##k; pSum[sBase + uint(k)] = l##k; } \
                }
            TRIM_OUT(0) TRIM_OUT(1) TRIM_OUT(2) TRIM_OUT(3) TRIM_OUT(4) TRIM_OUT(5) TRIM_OUT(6)
            #undef TRIM_OUT
            """)

    /// Cooperative 1-SG-per-`(tok, qh)` `float4` FlashDecoding merge (`19-20 GPR`, 0 B TG, 0 B spill).
    private static let sdpaMergeSource = """
        const uint Q_ROWS = uint(pMax_shape[2]), idx = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        if (idx >= Q_ROWS * uint(QH)) return;
        const uint lane = thread_index_in_simdgroup, qh = idx % uint(QH), tok = idx / uint(QH);
        float m = -INFINITY, l = 0.0f;
        if (lane < uint(SPLIT_K)) { const size_t sIdx = size_t(qh * uint(SPLIT_K) + lane) * Q_ROWS + tok; m = pMax[sIdx]; l = pSum[sIdx]; }
        const float mMax = simd_max(m), w = (lane < uint(SPLIT_K) && l > 0.0f) ? exp(m - mMax) : 0.0f, lTot = simd_sum(l * w), myW = lTot > 0.0f ? (w / lTot) : 0.0f;
        float4 acc = float4(0.0f);
        for (int sp = 0; sp < SPLIT_K; sp++) {
            const float wsp = simd_shuffle(myW, ushort(sp));
            if (wsp != 0.0f) acc = fma(*((const device float4*)(pOut + (size_t(qh * uint(SPLIT_K) + uint(sp)) * Q_ROWS + tok) * 128u + lane * 4u)), float4(wsp), acc);
        }
        ((device uint2*)(out + size_t(tok * uint(QH) + qh) * 128u))[lane] = uint2(dspark_pack2(acc.x, acc.y), dspark_pack2(acc.z, acc.w));
        """

    private static let sdpaMergeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_sdpa_merge", inputNames: ["pOut", "pMax", "pSum"],
        outputNames: ["out"],
        source: sdpaMergeSource, header: metalHeader)

    // Both operations follow the split pass. Use disjoint groups so the projection
    // depends on the merge output alone, with no ordering between the two regions.
    private static let sdpaMergeTouchKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_sdpa_merge_touch", inputNames: ["pOut", "pMax", "pSum", "buf"],
        outputNames: ["out", "touch"],
        source: """
            const uint mergeGroups = (uint(pMax_shape[2]) * uint(QH) + 3u) / 4u;
            if (threadgroup_position_in_grid.x >= mergeGroups) {
                // Same 4096 lanes and 128-byte stride as slcTouch(16 groups of 256).
                const uint gid = thread_position_in_grid.x - mergeGroups * 128u;
                const device uint4* src = (const device uint4*)buf;
                uint4 bits = uint4(0);
                for (uint i = gid; i < uint(NVEC4); i += 4096u) bits ^= src[i * 8u];
                const uint checksum = simd_xor(bits.x ^ bits.y ^ bits.z ^ bits.w);
                if (thread_index_in_simdgroup == 0u) touch[gid / 32u] = checksum;
                return;
            }
            """ + "\n" + sdpaMergeSource, header: metalHeader, ensureRowContiguous: false)

    // Early context has already projected every unpermuted row. Run just
    // the Markov and embedding groups and pass the sibling choice to the
    // cache writer in one extra, private word of its input metadata:
    // (context slot << 8) | source row (identity 257 = slot 1 from row 1).
    private static func specPreambleMixBody(early: Bool) -> String {
        """
        // Sibling round (K = 2 or 3), the sibling row is the last one. Flag 1, root fork:
        // drafts = [d0, (d1,) d0_top2]. Flag 2 (K = 3 only), depth-1 fork: drafts = [d0, d1, d1_top2],
        // the sibling is d0's second child (logical slot 2).
        const int sibMode = (K == 2 || K == 3) ? (HAS_SIB ? sibFlag[0] : ((params_shape[0] > 4) ? params[4] : 0)) : 0;
        const bool sibD1 = (K == 3) && (sibMode == 2);
        const bool sib = (sibMode != 0) && !sibD1;
        const bool isM = (tg >= 3u * uint(N));
        uint row;
        if (isM) {
            int acc = 0, col = 0;
            if (sibD1) {
                if (drafts[0] == targets[0]) {
                    if (drafts[1] == targets[1]) { acc = 2; col = 2; }
                    else if (drafts[2] == targets[1]) { acc = 2; col = 3; }
                    else { acc = 1; col = 1; }
                }
            } else if (sib) {
                if (drafts[0] == targets[0]) { acc = (K == 3 && drafts[1] == targets[1]) ? 2 : 1; col = acc; }
                else if (drafts[K - 1] == targets[0]) { acc = 1; col = K; }
            } else {
                for (int i = 0; i < K; i++) { if (drafts[i] == targets[i]) acc++; else break; }
                col = acc;
            }
            row = uint(col);
            if (tid == 0u) {
                \(early ? "meta0[2] = (col == K && (sib || sibD1)) ? ((acc << 8) | K) : 257; ctxAll[0] = bfloat16_t(0);" : "")
                const int tok = targets[col]; seedToken[0] = tok > 0 ? tok : 0; position[0] = params[0] + 1 + acc;
                const int e0 = params[1] + 1 + acc, c0 = LOC0 ? min(e0, WIN) : e0; meta0[0] = e0 - c0; meta0[1] = c0;
                const int e1 = params[2] + 1 + acc, c1 = LOC1 ? min(e1, WIN) : e1; meta1[0] = e1 - c1; meta1[1] = c1;
                const int e2 = params[3] + 1 + acc, c2 = LOC2 ? min(e2, WIN) : e2; meta2[0] = e2 - c2; meta2[1] = c2;
            }
        } else {
            row = tg % uint(N);
            if (sib && row == 1u && drafts[0] != targets[0] && drafts[K - 1] == targets[0]) {
                row = uint(K);
            } else if (sibD1 && row == 2u && drafts[0] == targets[0] && drafts[1] != targets[1] && drafts[2] == targets[1]) {
                row = 3u;
            }
        }
        const uint ai = isM ? 3u : (tg / uint(N));
        const device uint4 *f4 = (const device uint4*)features + size_t(row) * uint(F) * D8, *w4 = (const device uint4*)weightsAll + size_t(ai) * D8;
        const device float* al = fuseAlpha + size_t(ai) * uint(F);
        device uint4* o4 = isM ? (device uint4*)markovFeat : ((device uint4*)ctxAll + size_t(tg) * D8);
        float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f); float ss = 0.0f;
        if (tid < D8) { for (int t = 0; t < F; t++) { float4 f0, f1; dspark_u4_bf16(f4[size_t(t) * D8 + tid], f0, f1); const float4 av = float4(al[t]); a0 = fma(f0, av, a0); a1 = fma(f1, av, a1); } ss += dot(a0, a0) + dot(a1, a1); }
        if (tid + 256u < D8) { const uint i1 = tid + 256u; for (int t = 0; t < F; t++) { float4 f0, f1; dspark_u4_bf16(f4[size_t(t) * D8 + i1], f0, f1); const float4 av = float4(al[t]); b0 = fma(f0, av, b0); b1 = fma(f1, av, b1); } ss += dot(b0, b0) + dot(b1, b1); }
        const float inv = dspark_inv_rms(ss, sg, lane, D, as_type<float>(uint(EPS_BITS)), smem);
        if (tid < D8) dspark_write_norm(tid, w4, o4, a0, a1, inv);
        if (tid + 256u < D8) dspark_write_norm(tid + 256u, w4, o4, b0, b1, inv);
        threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, smem);
        """
    }

    /// Fused post-verify speculation preamble + 4-way feature mix & RMSNorm (fallback when embed params absent).
    private static let specPreambleMixAll4Kernel = makeSpecPreambleMixAll4Kernel(early: false)
    private static let earlySpecPreambleMixAll4Kernel = makeSpecPreambleMixAll4Kernel(early: true)
    private static func makeSpecPreambleMixAll4Kernel(early: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: early
                ? "inkling2_dspark_early_preamble" : "inkling2_dspark_spec_preamble_mix_all4",
            inputNames: [
                "targets", "drafts", "params", "sibFlag", "features", "fuseAlpha", "weightsAll",
            ],
            outputNames: [
                "ctxAll", "markovFeat", "seedToken", "position", "meta0", "meta1", "meta2",
            ],
            source: """
                constexpr uint D8 = uint(D / 8); const uint tg = threadgroup_position_in_grid.x\(early ? " + 3u * uint(N)" : ""), tid = thread_index_in_threadgroup;
                const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
                alignas(16) threadgroup float smem[8];
                """ + "\n" + specPreambleMixBody(early: early), header: metalHeader)
    }

    /// Fused post-verify speculation preamble + 4-way feature mix & RMSNorm + seed embedding lookup/RMSNorm
    /// + layer-0 block init (eliminates 3 serial dispatches; separate kernel so embed buffers are always device-space).
    private static let specPreambleMixAll4EmbedKernel = makeSpecPreambleMixAll4EmbedKernel(
        early: false)
    private static let earlySpecPreambleMixAll4EmbedKernel = makeSpecPreambleMixAll4EmbedKernel(
        early: true)
    private static func makeSpecPreambleMixAll4EmbedKernel(early: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: early
                ? "inkling2_dspark_early_preamble_embed"
                : "inkling2_dspark_spec_preamble_mix_all4_embed",
            inputNames: [
                "targets", "drafts", "params", "sibFlag", "features", "fuseAlpha", "weightsAll",
                "embedWeight", "embedNormW", "maskEmbed", "inputNormW",
            ],
            outputNames: [
                "ctxAll", "markovFeat", "seedToken", "position", "meta0", "meta1", "meta2",
                "blockNormed", "blockResidual",
            ],
            source: """
                constexpr uint D8 = uint(D / 8); const uint tg = threadgroup_position_in_grid.x\(early ? " + 3u * uint(N)" : ""), tid = thread_index_in_threadgroup;
                const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
                alignas(16) threadgroup float smem[16];
                if (tg >= 3u * uint(N) + 1u) {
                    const uint pos = tg - (3u * uint(N) + 1u);
                    device uint4 *r4 = (device uint4*)blockResidual + size_t(pos) * D8, *n4 = (device uint4*)blockNormed + size_t(pos) * D8;
                    const device uint4* inW4 = (const device uint4*)inputNormW;
                    float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f); float ss = 0.0f;
                    if (pos == 0u) {
                        const int sibMode = (K == 2 || K == 3) ? (HAS_SIB ? sibFlag[0] : ((params_shape[0] > 4) ? params[4] : 0)) : 0;
                        const bool sibD1 = (K == 3) && (sibMode == 2);
                        const bool sib = (sibMode != 0) && !sibD1;
                        int col = 0;
                        if (sibD1) {
                            if (drafts[0] == targets[0]) col = (drafts[1] == targets[1]) ? 2 : ((drafts[2] == targets[1]) ? 3 : 1);
                        } else if (sib) {
                            if (drafts[0] == targets[0]) col = (K == 3 && drafts[1] == targets[1]) ? 2 : 1;
                            else if (drafts[K - 1] == targets[0]) col = K;
                        } else {
                            for (int i = 0; i < K; i++) { if (drafts[i] == targets[i]) col++; else break; }
                        }
                        const int tok = targets[col] > 0 ? targets[col] : 0;
                """ + "\n" + seedNormBody + "\n" + specPreambleMixBody(early: early),
            header: metalHeader)
    }

    // Shared verbatim with the fused embedding groups. Each table row
    // uses the same 256 lanes and both original BF16 rounding points.
    private static let seedNormBody = """
                const device uint4* e4 = (const device uint4*)embedWeight + size_t(tok) * D8;
                if (tid < D8) { dspark_u4_bf16(e4[tid], a0, a1); ss += dot(a0, a0) + dot(a1, a1); }
                if (tid + 256u < D8) { dspark_u4_bf16(e4[tid + 256u], b0, b1); ss += dot(b0, b0) + dot(b1, b1); }
                const float invE = dspark_inv_rms(ss, sg, lane, D, as_type<float>(uint(EMB_EPS_BITS)), smem);
                float ss2 = 0.0f;
                if constexpr (EMB_W_F32) {
                    const device float4* ew4 = (const device float4*)embedNormW;
                    if (tid < D8) { const uint4 u = dspark_pack8(a0 * invE * ew4[2u * tid], a1 * invE * ew4[2u * tid + 1u]); r4[tid] = u; dspark_u4_bf16(u, a0, a1); ss2 += dot(a0, a0) + dot(a1, a1); }
                    if (tid + 256u < D8) { const uint i1 = tid + 256u; const uint4 u = dspark_pack8(b0 * invE * ew4[2u * i1], b1 * invE * ew4[2u * i1 + 1u]); r4[i1] = u; dspark_u4_bf16(u, b0, b1); ss2 += dot(b0, b0) + dot(b1, b1); }
                } else {
                    const device uint4* ew4 = (const device uint4*)embedNormW;
                    if (tid < D8) { float4 w0, w1; dspark_u4_bf16(ew4[tid], w0, w1); const uint4 u = dspark_pack8(a0 * invE * w0, a1 * invE * w1); r4[tid] = u; dspark_u4_bf16(u, a0, a1); ss2 += dot(a0, a0) + dot(a1, a1); }
                    if (tid + 256u < D8) { const uint i1 = tid + 256u; float4 w0, w1; dspark_u4_bf16(ew4[i1], w0, w1); const uint4 u = dspark_pack8(b0 * invE * w0, b1 * invE * w1); r4[i1] = u; dspark_u4_bf16(u, b0, b1); ss2 += dot(b0, b0) + dot(b1, b1); }
                }
                ss = ss2;
            } else {
                const device uint4* m4 = (const device uint4*)maskEmbed;
                if (tid < D8) { const uint4 u = m4[tid]; r4[tid] = u; dspark_u4_bf16(u, a0, a1); ss += dot(a0, a0) + dot(a1, a1); }
                if (tid + 256u < D8) { const uint i1 = tid + 256u; const uint4 u = m4[i1]; r4[i1] = u; dspark_u4_bf16(u, b0, b1); ss += dot(b0, b0) + dot(b1, b1); }
            }
            const float invI = dspark_inv_rms(ss, sg, lane, D, as_type<float>(uint(EPS_BITS)), smem + 8);
            if (tid < D8) dspark_write_norm(tid, inW4, n4, a0, a1, invI);
            if (tid + 256u < D8) dspark_write_norm(tid + 256u, inW4, n4, b0, b1, invI);
            threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, smem);
            return;
        }
        """

    private static let seedNormKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_seed_norm_table",
        inputNames: ["embedWeight", "embedNormW", "maskEmbed", "inputNormW"],
        outputNames: ["blockNormed", "blockResidual"],
        source: """
            constexpr uint D8 = uint(D / 8);
            const uint pos = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            alignas(16) threadgroup float smem[16];
            {
                device uint4 *r4 = (device uint4*)blockResidual + size_t(pos) * D8, *n4 = (device uint4*)blockNormed + size_t(pos) * D8;
                const device uint4* inW4 = (const device uint4*)inputNormW;
                float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f); float ss = 0.0f;
                if (pos < uint(VOCAB_LIMIT)) {
                    const int tok = int(pos);
            """ + "\n" + seedNormBody, header: metalHeader)

    private static let ctxKVNormRoPEWrite3Kernel = makeCtxKVNormRoPEWrite3Kernel(early: false)
    private static let earlyCtxKVNormRoPEWrite3Kernel = makeCtxKVNormRoPEWrite3Kernel(early: true)
    private static func makeCtxKVNormRoPEWrite3Kernel(early: Bool) -> MLXFast.MLXFastKernel {
        dsparkNonNAXMetalKernel(
            name: early ? "inkling2_dspark_early_ctx_kv_write3" : "inkling2_dspark_ctx_kv_write3",
            inputNames: [
                "kvAll", "kNormAll", "freqs", "params", "mIn0", "mIn1", "mIn2", "k0", "v0", "k1",
                "v1", "k2", "v2",
            ],
            outputNames: ["mOut0", "mOut1", "mOut2"],
            source: """
                constexpr uint HALF = uint(HD / 2), TOTAL_H = uint(2 * KVH);
                static_assert(HALF / 32u <= 4u, "ctxKVNormRoPEWrite3 smem[4] requires HALF <= 128");
                const uint N = uint(kvAll_shape[1]), tg = threadgroup_position_in_grid.x, i = thread_index_in_threadgroup;
                if (tg == 0u && i < 2u) { mOut0[i] = mIn0[i]; mOut1[i] = mIn1[i]; mOut2[i] = mIn2[i]; }
                const uint pl = N * TOTAL_H, layer = tg / pl, ltg = tg % pl, head = ltg % TOTAL_H, tok = ltg / TOTAL_H;
                const int startPos = params[0], slot = params[1 + layer];
                const uint cap = uint(layer == 0u ? k0_shape[2] : (layer == 1u ? k1_shape[2] : k2_shape[2]));
                device bfloat16_t *kDst = layer == 0u ? k0 : (layer == 1u ? k1 : k2), *vDst = layer == 0u ? v0 : (layer == 1u ? v1 : v2);
                const size_t inB = ((size_t(layer) * N + \(early ? "(tok == (uint(mIn0[2]) >> 8) ? (uint(mIn0[2]) & 255u) : tok)" : "tok")) * TOTAL_H + head) * uint(HD);
                if (head >= uint(KVH)) { const size_t oB = (size_t(head - uint(KVH)) * cap + uint(slot) + tok) * uint(HD); vDst[oB + i] = kvAll[inB + i]; vDst[oB + i + HALF] = kvAll[inB + i + HALF]; return; }
                const float x1 = float(kvAll[inB + i]), x2 = float(kvAll[inB + i + HALF]);
                float ss = simd_sum(fma(x1, x1, x2 * x2)); alignas(16) threadgroup float smem[4];
                if (thread_index_in_simdgroup == 0u) smem[simdgroup_index_in_threadgroup] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = 0.0f; for (uint s = 0u; s < HALF / 32u; s++) tot += smem[s];
                const float invRms = rsqrt(tot / float(HD) + as_type<float>(uint(EPS_BITS)));
                const device bfloat16_t* nw = kNormAll + size_t(layer) * uint(HD);
                const float n1 = float(static_cast<bfloat16_t>(x1 * invRms * float(nw[i]))), n2 = float(static_cast<bfloat16_t>(x2 * invRms * float(nw[i + HALF])));
                const float th = float(startPos + int(tok)) / freqs[i], c = metal::fast::cos(th), s = metal::fast::sin(th);
                const size_t oB = (size_t(head) * cap + uint(slot) + tok) * uint(HD);
                kDst[oB + i] = static_cast<bfloat16_t>(n1 * c - n2 * s); kDst[oB + i + HALF] = static_cast<bfloat16_t>(n1 * s + n2 * c);
                threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, smem);
                """, header: Inkling2Scratch.metalSource,
            mutableInputs: ["k0", "v0", "k1", "v1", "k2", "v2"])
    }

    /// Fused 3-layer prefill feature mix + RMSNorm (`[N, F*D]` -> `[3, N, D]`, `48 GPR`, 0 B spill).
    private static let mixAll3Kernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_mix_all3",
        inputNames: ["features", "fuseAlpha", "weightsAll"],
        outputNames: ["ctxAll"],
        source: """
            constexpr uint D8 = uint(D / 8);
            const uint N = uint(features_shape[0]), tg = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
            const uint layer = tg / N, row = tg % N;
            const device uint4 *f4 = (const device uint4*)features + size_t(row) * uint(F) * D8;
            const device uint4 *w4 = (const device uint4*)weightsAll + size_t(layer) * D8;
            const device float *al = fuseAlpha + size_t(layer) * uint(F);
            device uint4 *o4 = (device uint4*)ctxAll + size_t(tg) * D8;
            float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f);
            float ss = 0.0f;
            if (tid < D8) {
                for (int t = 0; t < F; t++) {
                    float4 f0, f1; dspark_u4_bf16(f4[size_t(t) * D8 + tid], f0, f1);
                    const float4 av = float4(al[t]); a0 = fma(f0, av, a0); a1 = fma(f1, av, a1);
                }
                ss += dot(a0, a0) + dot(a1, a1);
            }
            if (tid + 256u < D8) {
                const uint i1 = tid + 256u;
                for (int t = 0; t < F; t++) {
                    float4 f0, f1; dspark_u4_bf16(f4[size_t(t) * D8 + i1], f0, f1);
                    const float4 av = float4(al[t]); b0 = fma(f0, av, b0); b1 = fma(f1, av, b1);
                }
                ss += dot(b0, b0) + dot(b1, b1);
            }
            alignas(16) threadgroup float smem[8];
            const float inv = dspark_inv_rms(ss, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, D, as_type<float>(uint(EPS_BITS)), smem);
            if (tid < D8) dspark_write_norm(tid, w4, o4, a0, a1, inv);
            if (tid + 256u < D8) dspark_write_norm(tid + 256u, w4, o4, b0, b1, inv);
            threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, smem);
            """, header: metalHeader)

    /// Fused 3-layer prefill context K-RMSNorm + RoPE + direct output allocation (`[1, KVH, CAP, HD]`,
    /// zero `zeros` fill and zero `sliceUpdate` copies during timed prefill).
    private static let ctxKVNormRoPEAlloc3Kernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_ctx_kv_alloc3",
        inputNames: ["kvAll", "kNormAll", "freqs", "startPosBuf"],
        outputNames: ["k0", "v0", "k1", "v1", "k2", "v2"],
        source: """
            constexpr uint HALF = uint(HD / 2), TOTAL_H = uint(2 * KVH);
            static_assert(HALF / 32u <= 4u, "ctxKVNormRoPEAlloc3 smem[4] requires HALF <= 128");
            const uint N = uint(kvAll_shape[1]), tg = threadgroup_position_in_grid.x, i = thread_index_in_threadgroup;
            const uint pl = N * TOTAL_H, layer = tg / pl, ltg = tg % pl, head = ltg % TOTAL_H, tok = ltg / TOTAL_H;
            const int startPos = startPosBuf[0];
            const uint cap = uint(startPosBuf[1]);
            device bfloat16_t *kDst = layer == 0u ? k0 : (layer == 1u ? k1 : k2);
            device bfloat16_t *vDst = layer == 0u ? v0 : (layer == 1u ? v1 : v2);
            const size_t inB = ((size_t(layer) * N + tok) * TOTAL_H + head) * uint(HD);
            if (head >= uint(KVH)) {
                const size_t oB = (size_t(head - uint(KVH)) * cap + tok) * uint(HD);
                vDst[oB + i] = kvAll[inB + i]; vDst[oB + i + HALF] = kvAll[inB + i + HALF];
                return;
            }
            const float x1 = float(kvAll[inB + i]), x2 = float(kvAll[inB + i + HALF]);
            float ss = simd_sum(fma(x1, x1, x2 * x2)); alignas(16) threadgroup float smem[4];
            if (thread_index_in_simdgroup == 0u) smem[simdgroup_index_in_threadgroup] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f; for (uint s = 0u; s < HALF / 32u; s++) tot += smem[s];
            const float invRms = rsqrt(tot / float(HD) + as_type<float>(uint(EPS_BITS)));
            const device bfloat16_t* nw = kNormAll + size_t(layer) * uint(HD);
            const float n1 = float(static_cast<bfloat16_t>(x1 * invRms * float(nw[i]))), n2 = float(static_cast<bfloat16_t>(x2 * invRms * float(nw[i + HALF])));
            const float th = float(startPos + int(tok)) / freqs[i], c = metal::fast::cos(th), s = metal::fast::sin(th);
            const size_t oB = (size_t(head) * cap + tok) * uint(HD);
            kDst[oB + i] = static_cast<bfloat16_t>(n1 * c - n2 * s); kDst[oB + i + HALF] = static_cast<bfloat16_t>(n1 * s + n2 * c);
            threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, smem);
            """, header: Inkling2Scratch.metalSource)

    /// Fused native-BF16 Markov context: `bias + feat @ featW^T + rows @ rowW^T` -> `[B, S, C]` fp32.
    private static let markovContextKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_context",
        inputNames: ["rows", "feat", "ctxW", "bias"],
        outputNames: ["out"],
        source: """
            constexpr uint H8 = uint(H / 8);
            const uint SR = uint(rows_shape[1]), sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint tg = threadgroup_position_in_grid.x, tgsPerB = (uint(C) + 3u) >> 2;
            const uint b = tg / tgsPerB, c = (tg % tgsPerB) * 4u + sg;
            if (c >= uint(C)) return;
            // TERMINAL: the last proposal reads only the latent third (`[2R, 3R)`) of its context row,
            // so gate/candidate columns skip that row (zero-filled); earlier rows are unchanged.
            const bool deadTail = TERMINAL && c < uint(2 * (C / 3));
            if (deadTail && lane == 0u) out[(size_t(b) * SR + SR - 1u) * uint(C) + c] = 0.0f;
            const uint S = SR - uint(deadTail);
            if (S == 0u) return;
            const device uint4* rw4 = (const device uint4*)(ctxW + size_t(c) * uint(2 * H)), *fw4 = rw4 + H8;
            const device uint4* f4 = (const device uint4*)(feat + size_t(b) * uint(H));
            const device uint4* r4 = (const device uint4*)(rows + size_t(b) * SR * uint(H));
            float fAcc = 0.0f;
            for (uint i = lane; i < H8; i += 32u) {
                float4 w0, w1, x0, x1;
                dspark_u4_bf16(fw4[i], w0, w1); dspark_u4_bf16(f4[i], x0, x1);
                fAcc += dot(w0, x0) + dot(w1, x1);
            }
            const float baseVal = bias[c] + simd_sum(fAcc);
            // S == 1: TERMINAL dead-tail columns at SR == 2 (single live row) — specialized, no generic loop (TERMINAL-only).
            if (TERMINAL && S == 1u) {
                float a0 = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    float4 w0, w1, x0, x1;
                    dspark_u4_bf16(rw4[i], w0, w1);
                    dspark_u4_bf16(r4[i], x0, x1); a0 += dot(w0, x0) + dot(w1, x1);
                }
                const float v0 = baseVal + simd_sum(a0);
                if (lane == 0u) out[size_t(b) * SR * uint(C) + c] = v0;
            } else if (S == 2u) {
                float a0 = 0.0f, a1 = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    float4 w0, w1, x0, x1;
                    dspark_u4_bf16(rw4[i], w0, w1);
                    dspark_u4_bf16(r4[i], x0, x1); a0 += dot(w0, x0) + dot(w1, x1);
                    dspark_u4_bf16(r4[H8 + i], x0, x1); a1 += dot(w0, x0) + dot(w1, x1);
                }
                const float v0 = baseVal + simd_sum(a0), v1 = baseVal + simd_sum(a1);
                if (lane == 0u) { const size_t ob = size_t(b) * SR * uint(C) + c; out[ob] = v0; out[ob + uint(C)] = v1; }
            } else if (S == 3u) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    float4 w0, w1, x0, x1;
                    dspark_u4_bf16(rw4[i], w0, w1);
                    dspark_u4_bf16(r4[i], x0, x1); a0 += dot(w0, x0) + dot(w1, x1);
                    dspark_u4_bf16(r4[H8 + i], x0, x1); a1 += dot(w0, x0) + dot(w1, x1);
                    dspark_u4_bf16(r4[2u * H8 + i], x0, x1); a2 += dot(w0, x0) + dot(w1, x1);
                }
                const float v0 = baseVal + simd_sum(a0), v1 = baseVal + simd_sum(a1), v2 = baseVal + simd_sum(a2);
                if (lane == 0u) { const size_t ob = size_t(b) * SR * uint(C) + c; out[ob] = v0; out[ob + uint(C)] = v1; out[ob + 2u * uint(C)] = v2; }
            } else if (S == 4u) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    float4 w0, w1, x0, x1;
                    dspark_u4_bf16(rw4[i], w0, w1);
                    dspark_u4_bf16(r4[i], x0, x1); a0 += dot(w0, x0) + dot(w1, x1);
                    dspark_u4_bf16(r4[H8 + i], x0, x1); a1 += dot(w0, x0) + dot(w1, x1);
                    dspark_u4_bf16(r4[2u * H8 + i], x0, x1); a2 += dot(w0, x0) + dot(w1, x1);
                    dspark_u4_bf16(r4[3u * H8 + i], x0, x1); a3 += dot(w0, x0) + dot(w1, x1);
                }
                const float v0 = baseVal + simd_sum(a0), v1 = baseVal + simd_sum(a1), v2 = baseVal + simd_sum(a2), v3 = baseVal + simd_sum(a3);
                if (lane == 0u) { const size_t ob = size_t(b) * SR * uint(C) + c; out[ob] = v0; out[ob + uint(C)] = v1; out[ob + 2u * uint(C)] = v2; out[ob + 3u * uint(C)] = v3; }
            } else {
                for (uint s = 0u; s < S; s++) {
                    float a0 = 0.0f;
                    for (uint i = lane; i < H8; i += 32u) {
                        float4 w0, w1, x0, x1;
                        dspark_u4_bf16(rw4[i], w0, w1);
                        dspark_u4_bf16(r4[size_t(s) * H8 + i], x0, x1); a0 += dot(w0, x0) + dot(w1, x1);
                    }
                    const float v0 = baseVal + simd_sum(a0);
                    if (lane == 0u) out[(size_t(b) * SR + s) * uint(C) + c] = v0;
                }
            }
            """,
        header: metalHeader)

    /// Fused sym-Q8 Markov context (`group_size = 64`, halves `rnnContextW` DRAM 7.08 -> 3.65 MB).
    private static let markovContextSymQ8Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_context_sym_q8",
        inputNames: ["rows", "feat", "wq", "scales", "bias"],
        outputNames: ["out"],
        source: """
            constexpr uint H8 = uint(H / 8), HG = uint(H / 64);
            const uint SR = uint(rows_shape[1]), sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint tg = threadgroup_position_in_grid.x, tgsPerB = (uint(C) + 3u) >> 2;
            const uint b = tg / tgsPerB, c = (tg % tgsPerB) * 4u + sg;
            if (c >= uint(C)) return;
            // TERMINAL: the last proposal reads only the latent third (`[2R, 3R)`) of its context row,
            // so gate/candidate columns skip that row (zero-filled); earlier rows are unchanged.
            const bool deadTail = TERMINAL && c < uint(2 * (C / 3));
            if (deadTail && lane == 0u) out[(size_t(b) * SR + SR - 1u) * uint(C) + c] = 0.0f;
            const uint S = SR - uint(deadTail);
            if (S == 0u) return;
            const device uint2 *rw2 = (const device uint2*)wq + size_t(c) * (2u * H8), *fw2 = rw2 + H8;
            const device half *rs = scales + size_t(c) * (2u * HG), *fs = rs + HG;
            const device uint4* f4 = (const device uint4*)(feat + size_t(b) * uint(H));
            const device uint4* r4 = (const device uint4*)(rows + size_t(b) * SR * uint(H));
            // S == 1: TERMINAL dead-tail columns at SR == 2 — fused feat+row single pass (same per-lane fma order; TERMINAL-only).
            if (TERMINAL && S == 1u) {
                float fAcc = 0.0f, a0 = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    const uint g = i >> 3;
                    const uint2 fu = fw2[i], ru = rw2[i];
                    const float fsc = float(fs[g]), rsc = float(rs[g]);
                    float4 x0, x1;
                    dspark_u4_bf16(f4[i], x0, x1);
                    fAcc = fma(fsc, dot(float4(as_type<char4>(fu.x)), x0) + dot(float4(as_type<char4>(fu.y)), x1), fAcc);
                    dspark_u4_bf16(r4[i], x0, x1);
                    a0 = fma(rsc, dot(float4(as_type<char4>(ru.x)), x0) + dot(float4(as_type<char4>(ru.y)), x1), a0);
                }
                const float baseVal = bias[c] + simd_sum(fAcc);
                const float v0 = baseVal + simd_sum(a0);
                if (lane == 0u) out[size_t(b) * SR * uint(C) + c] = v0;
            } else if (S == 2u) {
                float fAcc = 0.0f, a0 = 0.0f, a1 = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    const uint g = i >> 3;
                    const uint2 fu = fw2[i], ru = rw2[i];
                    const float fsc = float(fs[g]), rsc = float(rs[g]);
                    float4 x0, x1;
                    dspark_u4_bf16(f4[i], x0, x1);
                    fAcc = fma(fsc, dot(float4(as_type<char4>(fu.x)), x0) + dot(float4(as_type<char4>(fu.y)), x1), fAcc);
                    const float4 w0 = float4(as_type<char4>(ru.x)), w1 = float4(as_type<char4>(ru.y));
                    dspark_u4_bf16(r4[i], x0, x1); a0 = fma(rsc, dot(w0, x0) + dot(w1, x1), a0);
                    dspark_u4_bf16(r4[H8 + i], x0, x1); a1 = fma(rsc, dot(w0, x0) + dot(w1, x1), a1);
                }
                const float baseVal = bias[c] + simd_sum(fAcc);
                const float v0 = baseVal + simd_sum(a0), v1 = baseVal + simd_sum(a1);
                if (lane == 0u) { const size_t ob = size_t(b) * SR * uint(C) + c; out[ob] = v0; out[ob + uint(C)] = v1; }
            } else if (S == 3u) {
                float fAcc = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    const uint g = i >> 3;
                    const uint2 fu = fw2[i], ru = rw2[i];
                    const float fsc = float(fs[g]), rsc = float(rs[g]);
                    float4 x0, x1;
                    dspark_u4_bf16(f4[i], x0, x1);
                    fAcc = fma(fsc, dot(float4(as_type<char4>(fu.x)), x0) + dot(float4(as_type<char4>(fu.y)), x1), fAcc);
                    const float4 w0 = float4(as_type<char4>(ru.x)), w1 = float4(as_type<char4>(ru.y));
                    dspark_u4_bf16(r4[i], x0, x1); a0 = fma(rsc, dot(w0, x0) + dot(w1, x1), a0);
                    dspark_u4_bf16(r4[H8 + i], x0, x1); a1 = fma(rsc, dot(w0, x0) + dot(w1, x1), a1);
                    dspark_u4_bf16(r4[2u * H8 + i], x0, x1); a2 = fma(rsc, dot(w0, x0) + dot(w1, x1), a2);
                }
                const float baseVal = bias[c] + simd_sum(fAcc);
                const float v0 = baseVal + simd_sum(a0), v1 = baseVal + simd_sum(a1), v2 = baseVal + simd_sum(a2);
                if (lane == 0u) { const size_t ob = size_t(b) * SR * uint(C) + c; out[ob] = v0; out[ob + uint(C)] = v1; out[ob + 2u * uint(C)] = v2; }
            } else if (S == 4u) {
                float fAcc = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    const uint g = i >> 3;
                    const uint2 fu = fw2[i], ru = rw2[i];
                    const float fsc = float(fs[g]), rsc = float(rs[g]);
                    float4 x0, x1;
                    dspark_u4_bf16(f4[i], x0, x1);
                    fAcc = fma(fsc, dot(float4(as_type<char4>(fu.x)), x0) + dot(float4(as_type<char4>(fu.y)), x1), fAcc);
                    const float4 w0 = float4(as_type<char4>(ru.x)), w1 = float4(as_type<char4>(ru.y));
                    dspark_u4_bf16(r4[i], x0, x1); a0 = fma(rsc, dot(w0, x0) + dot(w1, x1), a0);
                    dspark_u4_bf16(r4[H8 + i], x0, x1); a1 = fma(rsc, dot(w0, x0) + dot(w1, x1), a1);
                    dspark_u4_bf16(r4[2u * H8 + i], x0, x1); a2 = fma(rsc, dot(w0, x0) + dot(w1, x1), a2);
                    dspark_u4_bf16(r4[3u * H8 + i], x0, x1); a3 = fma(rsc, dot(w0, x0) + dot(w1, x1), a3);
                }
                const float baseVal = bias[c] + simd_sum(fAcc);
                const float v0 = baseVal + simd_sum(a0), v1 = baseVal + simd_sum(a1), v2 = baseVal + simd_sum(a2), v3 = baseVal + simd_sum(a3);
                if (lane == 0u) { const size_t ob = size_t(b) * SR * uint(C) + c; out[ob] = v0; out[ob + uint(C)] = v1; out[ob + 2u * uint(C)] = v2; out[ob + 3u * uint(C)] = v3; }
            } else {
                float fAcc = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    const uint2 fu = fw2[i];
                    float4 x0, x1; dspark_u4_bf16(f4[i], x0, x1);
                    fAcc = fma(float(fs[i >> 3]), dot(float4(as_type<char4>(fu.x)), x0) + dot(float4(as_type<char4>(fu.y)), x1), fAcc);
                }
                const float baseVal = bias[c] + simd_sum(fAcc);
                for (uint s = 0u; s < S; s++) {
                    float a0 = 0.0f;
                    for (uint i = lane; i < H8; i += 32u) {
                        const uint2 ru = rw2[i];
                        float4 x0, x1; dspark_u4_bf16(r4[size_t(s) * H8 + i], x0, x1);
                        a0 = fma(float(rs[i >> 3]), dot(float4(as_type<char4>(ru.x)), x0) + dot(float4(as_type<char4>(ru.y)), x1), a0);
                    }
                    const float v0 = baseVal + simd_sum(a0);
                    if (lane == 0u) out[(size_t(b) * SR + s) * uint(C) + c] = v0;
                }
            }
            """,
        header: metalHeader)

    /// Fused sym-Q6 Markov context (`group_size = 64`, cuts `rnnContextW` DRAM 3.65 -> 2.76 MB, zero loss).
    private static let markovContextSymQ6Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_context_sym_q6",
        inputNames: ["rows", "feat", "wq", "scales", "bias"],
        outputNames: ["out"],
        source: """
            constexpr uint H8 = uint(H / 8), HG = uint(H / 64);
            const uint SR = uint(rows_shape[1]), sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint tg = threadgroup_position_in_grid.x, tgsPerB = (uint(C) + 3u) >> 2;
            const uint b = tg / tgsPerB, c = (tg % tgsPerB) * 4u + sg;
            if (c >= uint(C)) return;
            // TERMINAL: the last proposal reads only the latent third (`[2R, 3R)`) of its context row,
            // so gate/candidate columns skip that row (zero-filled); earlier rows are unchanged.
            const bool deadTail = TERMINAL && c < uint(2 * (C / 3));
            if (deadTail && lane == 0u) out[(size_t(b) * SR + SR - 1u) * uint(C) + c] = 0.0f;
            const uint S = SR - uint(deadTail);
            if (S == 0u) return;
            const device uint *rw = wq + size_t(c) * (2u * HG) * 12u, *fw = rw + HG * 12u;
            const device half *rs = scales + size_t(c) * (2u * HG), *fs = rs + HG;
            const device uint4* f4 = (const device uint4*)(feat + size_t(b) * uint(H));
            const device uint4* r4 = (const device uint4*)(rows + size_t(b) * SR * uint(H));
            // S == 1: TERMINAL dead-tail columns at SR == 2 — fused feat+row single pass (same per-lane fma order; TERMINAL-only).
            if (TERMINAL && S == 1u) {
                float fAcc = 0.0f, a0 = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    const uint g = i >> 3, sub = i & 7u;
                    const float fsc = float(fs[g]), rsc = float(rs[g]);
                    const uint flo = fw[g * 12u + sub], fhi = uint(((const device ushort*)(fw + g * 12u + 8u))[sub]);
                    const uint rlo = rw[g * 12u + sub], rhi = uint(((const device ushort*)(rw + g * 12u + 8u))[sub]);
                    float4 x0, x1;
                    dspark_u4_bf16(f4[i], x0, x1);
                    fAcc = fma(fsc, dot(float4(as_type<char4>(((flo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi & 0xFFu))), float4(x0.x, x0.z, x1.x, x1.z))
                                  + dot(float4(as_type<char4>(((flo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi >> 8))), float4(x0.y, x0.w, x1.y, x1.w)), fAcc);
                    dspark_u4_bf16(r4[i], x0, x1);
                    a0 = fma(rsc, dot(float4(as_type<char4>(((rlo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi & 0xFFu))), float4(x0.x, x0.z, x1.x, x1.z))
                                + dot(float4(as_type<char4>(((rlo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi >> 8))), float4(x0.y, x0.w, x1.y, x1.w)), a0);
                }
                const float baseVal = bias[c] + simd_sum(fAcc);
                const float v0 = baseVal + simd_sum(a0);
                if (lane == 0u) out[size_t(b) * SR * uint(C) + c] = v0;
            } else if (S == 2u) {
                float fAcc = 0.0f, a0 = 0.0f, a1 = 0.0f;
                if constexpr (PREFETCH) {
                    if (lane < H8) {
                        uint gC = lane >> 3, subC = lane & 7u;
                        half fscC = fs[gC], rscC = rs[gC];
                        uint floC = fw[gC * 12u + subC], fhiC = uint(((const device ushort*)(fw + gC * 12u + 8u))[subC]);
                        uint rloC = rw[gC * 12u + subC], rhiC = uint(((const device ushort*)(rw + gC * 12u + 8u))[subC]);
                        #pragma clang loop unroll(disable)
                        for (uint i = lane; i < H8; i += 32u) {
                            const float fsc = float(fscC), rsc = float(rscC);
                            const uint flo = floC, fhi = fhiC, rlo = rloC, rhi = rhiC;
                            const uint iN = i + 32u;
                            if (iN < H8) {
                                const uint gN = iN >> 3, subN = iN & 7u;
                                fscC = fs[gN]; rscC = rs[gN];
                                floC = fw[gN * 12u + subN]; fhiC = uint(((const device ushort*)(fw + gN * 12u + 8u))[subN]);
                                rloC = rw[gN * 12u + subN]; rhiC = uint(((const device ushort*)(rw + gN * 12u + 8u))[subN]);
                            }
                            float4 x0, x1;
                            dspark_u4_bf16(f4[i], x0, x1);
                            fAcc = fma(fsc, dot(float4(as_type<char4>(((flo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi & 0xFFu))), float4(x0.x, x0.z, x1.x, x1.z))
                                          + dot(float4(as_type<char4>(((flo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi >> 8))), float4(x0.y, x0.w, x1.y, x1.w)), fAcc);
                            const float4 we = float4(as_type<char4>(((rlo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi & 0xFFu)));
                            const float4 wo = float4(as_type<char4>(((rlo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi >> 8)));
                            dspark_u4_bf16(r4[i], x0, x1); a0 = fma(rsc, dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w)), a0);
                            dspark_u4_bf16(r4[H8 + i], x0, x1); a1 = fma(rsc, dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w)), a1);
                        }
                    }
                } else {
                    for (uint i = lane; i < H8; i += 32u) {
                        const uint g = i >> 3, sub = i & 7u;
                        const float fsc = float(fs[g]), rsc = float(rs[g]);
                        const uint flo = fw[g * 12u + sub], fhi = uint(((const device ushort*)(fw + g * 12u + 8u))[sub]);
                        const uint rlo = rw[g * 12u + sub], rhi = uint(((const device ushort*)(rw + g * 12u + 8u))[sub]);
                        float4 x0, x1;
                        dspark_u4_bf16(f4[i], x0, x1);
                        fAcc = fma(fsc, dot(float4(as_type<char4>(((flo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi & 0xFFu))), float4(x0.x, x0.z, x1.x, x1.z))
                                      + dot(float4(as_type<char4>(((flo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi >> 8))), float4(x0.y, x0.w, x1.y, x1.w)), fAcc);
                        const float4 we = float4(as_type<char4>(((rlo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi & 0xFFu)));
                        const float4 wo = float4(as_type<char4>(((rlo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi >> 8)));
                        dspark_u4_bf16(r4[i], x0, x1); a0 = fma(rsc, dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w)), a0);
                        dspark_u4_bf16(r4[H8 + i], x0, x1); a1 = fma(rsc, dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w)), a1);
                    }
                }
                const float baseVal = bias[c] + simd_sum(fAcc);
                const float v0 = baseVal + simd_sum(a0), v1 = baseVal + simd_sum(a1);
                if (lane == 0u) { const size_t ob = size_t(b) * SR * uint(C) + c; out[ob] = v0; out[ob + uint(C)] = v1; }
            } else if (S == 3u) {
                float fAcc = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    const uint g = i >> 3, sub = i & 7u;
                    const float fsc = float(fs[g]), rsc = float(rs[g]);
                    const uint flo = fw[g * 12u + sub], fhi = uint(((const device ushort*)(fw + g * 12u + 8u))[sub]);
                    const uint rlo = rw[g * 12u + sub], rhi = uint(((const device ushort*)(rw + g * 12u + 8u))[sub]);
                    float4 x0, x1;
                    dspark_u4_bf16(f4[i], x0, x1);
                    fAcc = fma(fsc, dot(float4(as_type<char4>(((flo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi & 0xFFu))), float4(x0.x, x0.z, x1.x, x1.z))
                                  + dot(float4(as_type<char4>(((flo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi >> 8))), float4(x0.y, x0.w, x1.y, x1.w)), fAcc);
                    const float4 we = float4(as_type<char4>(((rlo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi & 0xFFu)));
                    const float4 wo = float4(as_type<char4>(((rlo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi >> 8)));
                    dspark_u4_bf16(r4[i], x0, x1); a0 = fma(rsc, dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w)), a0);
                    dspark_u4_bf16(r4[H8 + i], x0, x1); a1 = fma(rsc, dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w)), a1);
                    dspark_u4_bf16(r4[2u * H8 + i], x0, x1); a2 = fma(rsc, dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w)), a2);
                }
                const float baseVal = bias[c] + simd_sum(fAcc);
                const float v0 = baseVal + simd_sum(a0), v1 = baseVal + simd_sum(a1), v2 = baseVal + simd_sum(a2);
                if (lane == 0u) { const size_t ob = size_t(b) * SR * uint(C) + c; out[ob] = v0; out[ob + uint(C)] = v1; out[ob + 2u * uint(C)] = v2; }
            } else if (S == 4u) {
                float fAcc = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    const uint g = i >> 3, sub = i & 7u;
                    const float fsc = float(fs[g]), rsc = float(rs[g]);
                    const uint flo = fw[g * 12u + sub], fhi = uint(((const device ushort*)(fw + g * 12u + 8u))[sub]);
                    const uint rlo = rw[g * 12u + sub], rhi = uint(((const device ushort*)(rw + g * 12u + 8u))[sub]);
                    float4 x0, x1;
                    dspark_u4_bf16(f4[i], x0, x1);
                    fAcc = fma(fsc, dot(float4(as_type<char4>(((flo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi & 0xFFu))), float4(x0.x, x0.z, x1.x, x1.z))
                                  + dot(float4(as_type<char4>(((flo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi >> 8))), float4(x0.y, x0.w, x1.y, x1.w)), fAcc);
                    const float4 we = float4(as_type<char4>(((rlo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi & 0xFFu)));
                    const float4 wo = float4(as_type<char4>(((rlo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi >> 8)));
                    dspark_u4_bf16(r4[i], x0, x1); a0 = fma(rsc, dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w)), a0);
                    dspark_u4_bf16(r4[H8 + i], x0, x1); a1 = fma(rsc, dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w)), a1);
                    dspark_u4_bf16(r4[2u * H8 + i], x0, x1); a2 = fma(rsc, dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w)), a2);
                    dspark_u4_bf16(r4[3u * H8 + i], x0, x1); a3 = fma(rsc, dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w)), a3);
                }
                const float baseVal = bias[c] + simd_sum(fAcc);
                const float v0 = baseVal + simd_sum(a0), v1 = baseVal + simd_sum(a1), v2 = baseVal + simd_sum(a2), v3 = baseVal + simd_sum(a3);
                if (lane == 0u) { const size_t ob = size_t(b) * SR * uint(C) + c; out[ob] = v0; out[ob + uint(C)] = v1; out[ob + 2u * uint(C)] = v2; out[ob + 3u * uint(C)] = v3; }
            } else {
                float fAcc = 0.0f;
                for (uint i = lane; i < H8; i += 32u) {
                    const uint g = i >> 3, sub = i & 7u;
                    const uint flo = fw[g * 12u + sub], fhi = uint(((const device ushort*)(fw + g * 12u + 8u))[sub]);
                    float4 x0, x1; dspark_u4_bf16(f4[i], x0, x1);
                    fAcc = fma(float(fs[g]), dot(float4(as_type<char4>(((flo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi & 0xFFu))), float4(x0.x, x0.z, x1.x, x1.z))
                                           + dot(float4(as_type<char4>(((flo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(fhi >> 8))), float4(x0.y, x0.w, x1.y, x1.w)), fAcc);
                }
                const float baseVal = bias[c] + simd_sum(fAcc);
                for (uint s = 0u; s < S; s++) {
                    float a0 = 0.0f;
                    for (uint i = lane; i < H8; i += 32u) {
                        const uint g = i >> 3, sub = i & 7u;
                        const uint rlo = rw[g * 12u + sub], rhi = uint(((const device ushort*)(rw + g * 12u + 8u))[sub]);
                        float4 x0, x1; dspark_u4_bf16(r4[size_t(s) * H8 + i], x0, x1);
                        a0 = fma(float(rs[g]), dot(float4(as_type<char4>(((rlo << 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi & 0xFFu))), float4(x0.x, x0.z, x1.x, x1.z))
                                             + dot(float4(as_type<char4>(((rlo >> 2) & 0x3C3C3C3Cu) | dspark_q6_hi_expand(rhi >> 8))), float4(x0.y, x0.w, x1.y, x1.w)), a0);
                    }
                    const float v0 = baseVal + simd_sum(a0);
                    if (lane == 0u) out[(size_t(b) * SR + s) * uint(C) + c] = v0;
                }
            }
            """,
        header: metalHeader)

    /// Fused sym-Q8 Markov GRU step (`ZERO_STATE` skips state read; `GATE_STEP > 0` early-returns
    /// when `prevRowCount[b] <= GATE_STEP || prevProb[b] < rowSkipParams[GATE_STEP + 1]`, skipping
    /// mathematically dead speculative steps on GPU with zero accuracy loss).
    private static let markovGruSymQ8Kernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_markov_gru_sym_q8",
        inputNames: [
            "state", "previous", "context", "tokenEmb", "wq", "scales", "prevRowCount", "prevProb",
            "rowSkipParams",
        ],
        outputNames: ["nextState", "latent"],
        source: """
            static_assert(!ZERO_STATE || R == 256, "markovGruSymQ8 ZERO_STATE requires R == 256");
            constexpr uint R8 = uint(R / 8), K8 = uint(2 * R / 8), RG = uint(R / 64), KG = uint(2 * R / 64), TGS = uint(R / 4);
            const uint tg = threadgroup_position_in_grid.x, b = tg / TGS;
            if constexpr (GATE_STEP > 0) { if (prevRowCount[b] <= GATE_STEP || prevProb[b] < rowSkipParams[GATE_STEP + 1]) return; }
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = thread_index_in_threadgroup, c = (tg % TGS) * 4u + sg;
            const int tok = previous[b]; float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            if constexpr (ZERO_STATE) {
                alignas(16) threadgroup float4 inp[R / 4];
                if (tid < R8) { float4 a, d; dspark_u4_bf16(((const device uint4*)(tokenEmb + size_t(tok) * uint(R)))[tid], a, d); inp[2u * tid] = a; inp[2u * tid + 1u] = d; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float4 x0 = inp[2u * lane], x1 = inp[2u * lane + 1u];
                const uint g = RG + (lane >> 3);
                const device uint2 *r0 = (const device uint2*)wq + size_t(c) * K8 + R8;
                const device uint2 *r1 = (const device uint2*)wq + size_t(c + uint(R)) * K8 + R8;
                const device uint2 *r2 = (const device uint2*)wq + size_t(c + uint(2 * R)) * K8 + R8;
                const uint2 u0 = r0[lane], u1 = r1[lane], u2 = r2[lane];
                a0 = float(scales[size_t(c) * KG + g]) * (dot(float4(as_type<char4>(u0.x)), x0) + dot(float4(as_type<char4>(u0.y)), x1));
                a1 = float(scales[size_t(c + uint(R)) * KG + g]) * (dot(float4(as_type<char4>(u1.x)), x0) + dot(float4(as_type<char4>(u1.y)), x1));
                a2 = float(scales[size_t(c + uint(2 * R)) * KG + g]) * (dot(float4(as_type<char4>(u2.x)), x0) + dot(float4(as_type<char4>(u2.y)), x1));
                threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, inp);
            } else {
                alignas(16) threadgroup float4 inp[2 * R / 4];
                if (tid < R8) { float4 a, d; dspark_u4_bf16(((const device uint4*)(state + size_t(b) * uint(R)))[tid], a, d); inp[2u * tid] = a; inp[2u * tid + 1u] = d; }
                else if (tid < K8) { float4 a, d; dspark_u4_bf16(((const device uint4*)(tokenEmb + size_t(tok) * uint(R)))[tid - R8], a, d); inp[2u * tid] = a; inp[2u * tid + 1u] = d; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const device uint2 *r0 = (const device uint2*)wq + size_t(c) * K8;
                const device uint2 *r1 = (const device uint2*)wq + size_t(c + uint(R)) * K8;
                const device uint2 *r2 = (const device uint2*)wq + size_t(c + uint(2 * R)) * K8;
                const device half *s0 = scales + size_t(c) * KG, *s1 = scales + size_t(c + uint(R)) * KG, *s2 = scales + size_t(c + uint(2 * R)) * KG;
                for (uint i = lane; i < K8; i += 32u) {
                    const uint g = i >> 3;
                    const float4 x0 = inp[2u * i], x1 = inp[2u * i + 1u];
                    const uint2 u0 = r0[i], u1 = r1[i], u2 = r2[i];
                    a0 = fma(float(s0[g]), dot(float4(as_type<char4>(u0.x)), x0) + dot(float4(as_type<char4>(u0.y)), x1), a0);
                    a1 = fma(float(s1[g]), dot(float4(as_type<char4>(u1.x)), x0) + dot(float4(as_type<char4>(u1.y)), x1), a1);
                    a2 = fma(float(s2[g]), dot(float4(as_type<char4>(u2.x)), x0) + dot(float4(as_type<char4>(u2.y)), x1), a2);
                }
                threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, inp);
            }
            const size_t cb = size_t(b) * uint(3 * R) + c;
            const float acc0 = context[cb] + simd_sum(a0), acc1 = context[cb + uint(R)] + simd_sum(a1), acc2 = context[cb + uint(2 * R)] + simd_sum(a2);
            if (lane == 0u) {
                const float g_in = float(static_cast<bfloat16_t>(acc0)), y = 1.0f / (1.0f + exp(abs(g_in))), gate = float(static_cast<bfloat16_t>(g_in < 0.0f ? y : 1.0f - y));
                const float cand = float(static_cast<bfloat16_t>(tanh(float(static_cast<bfloat16_t>(acc1))))), sold = ZERO_STATE ? 0.0f : float(state[size_t(b) * uint(R) + c]);
                nextState[size_t(b) * uint(R) + c] = static_cast<bfloat16_t>(gate * sold + (1.0f - gate) * cand);
                latent[size_t(b) * uint(R) + c] = static_cast<bfloat16_t>(tanh(float(static_cast<bfloat16_t>(acc2))));
            }
            """, header: metalHeader)

    /// Final-step latent-only sym-Q8 Markov GRU kernel (`25 GPR`, 0 B spill on `g17s`): skips dead
    /// `r0`/`r1` gate & candidate rows (`-66.7%` weight DRAM: `393 KB -> 131 KB`, skips `sigmoid`,
    /// `cand`, and `nextState` write/allocation, 0-ULP bit-identical on `latent`).
    private static let markovGruSymQ8LatentOnlyKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_markov_gru_sym_q8_latent_only",
        inputNames: [
            "state", "previous", "context", "tokenEmb", "wq", "scales", "prevRowCount", "prevProb",
            "rowSkipParams",
        ],
        outputNames: ["latent"],
        source: """
            static_assert(!ZERO_STATE || R == 256, "markovGruSymQ8LatentOnly ZERO_STATE requires R == 256");
            constexpr uint R8 = uint(R / 8), K8 = uint(2 * R / 8), RG = uint(R / 64), KG = uint(2 * R / 64), TGS = uint(R / 4);
            const uint tg = threadgroup_position_in_grid.x, b = tg / TGS;
            if constexpr (GATE_STEP > 0) { if (prevRowCount[b] <= GATE_STEP || prevProb[b] < rowSkipParams[GATE_STEP + 1]) return; }
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = thread_index_in_threadgroup, c = (tg % TGS) * 4u + sg;
            const int tok = previous[b]; float a2 = 0.0f;
            if constexpr (ZERO_STATE) {
                alignas(16) threadgroup float4 inp[R / 4];
                if (tid < R8) { float4 a, d; dspark_u4_bf16(((const device uint4*)(tokenEmb + size_t(tok) * uint(R)))[tid], a, d); inp[2u * tid] = a; inp[2u * tid + 1u] = d; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float4 x0 = inp[2u * lane], x1 = inp[2u * lane + 1u];
                const uint g = RG + (lane >> 3);
                const device uint2 *r2 = (const device uint2*)wq + size_t(c + uint(2 * R)) * K8 + R8;
                const uint2 u2 = r2[lane];
                a2 = float(scales[size_t(c + uint(2 * R)) * KG + g]) * (dot(float4(as_type<char4>(u2.x)), x0) + dot(float4(as_type<char4>(u2.y)), x1));
                threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, inp);
            } else {
                alignas(16) threadgroup float4 inp[2 * R / 4];
                if (tid < R8) { float4 a, d; dspark_u4_bf16(((const device uint4*)(state + size_t(b) * uint(R)))[tid], a, d); inp[2u * tid] = a; inp[2u * tid + 1u] = d; }
                else if (tid < K8) { float4 a, d; dspark_u4_bf16(((const device uint4*)(tokenEmb + size_t(tok) * uint(R)))[tid - R8], a, d); inp[2u * tid] = a; inp[2u * tid + 1u] = d; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const device uint2 *r2 = (const device uint2*)wq + size_t(c + uint(2 * R)) * K8;
                const device half *s2 = scales + size_t(c + uint(2 * R)) * KG;
                for (uint i = lane; i < K8; i += 32u) {
                    const uint g = i >> 3;
                    const float4 x0 = inp[2u * i], x1 = inp[2u * i + 1u];
                    const uint2 u2 = r2[i];
                    a2 = fma(float(s2[g]), dot(float4(as_type<char4>(u2.x)), x0) + dot(float4(as_type<char4>(u2.y)), x1), a2);
                }
                threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, inp);
            }
            const float acc2 = context[size_t(b) * uint(3 * R) + c + uint(2 * R)] + simd_sum(a2);
            if (lane == 0u) {
                latent[size_t(b) * uint(R) + c] = static_cast<bfloat16_t>(tanh(float(static_cast<bfloat16_t>(acc2))));
            }
            """, header: metalHeader)

    /// Load-time GPU packer for 1-thread-per-row SWAR shortlist `foldWeight` (`R = 256`, `group_size = 64`,
    /// `BITS = 2` -> 4.6 MB or `BITS = 4` -> 8.7 MB, 1-step LS FP16 scale, 100% coalesced 32-row block layout).
    private static let packFold1TPRKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_pack_fold_1tpr",
        inputNames: ["w"],
        outputNames: ["foldW", "foldScales"],
        source: """
            const uint blk = threadgroup_position_in_grid.x, g = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint row = (blk << 5) + lane;
            device uint4* dst = (device uint4*)foldW;
            if (row >= uint(V)) {
                if constexpr (BITS == 2) { dst[(size_t(blk) * 4u + g) * 32u + lane] = uint4(0u); }
                else {
                    dst[(size_t(blk) * 8u + g * 2u) * 32u + lane] = uint4(0u);
                    dst[(size_t(blk) * 8u + g * 2u + 1u) * 32u + lane] = uint4(0u);
                }
                foldScales[size_t(row) * 4u + g] = half(0.0h);
                return;
            }
            const device bfloat16_t* wr = w + size_t(row) * 256u + size_t(g) * 64u;
            float amax = 0.0f;
            for (uint k = 0u; k < 64u; k++) amax = max(amax, abs(float(wr[k])));
            if constexpr (BITS == 2) {
                float sc = 0.0f;
                if (amax > 0.0f && isfinite(amax)) {
                    const float s0 = max(amax / 3.0f, 1e-7f);
                    float num = 0.0f, den = 0.0f;
                    for (uint k = 0u; k < 64u; k++) {
                        const float val = float(wr[k]);
                        const int q = (val < -2.0f * s0) ? 0 : ((val < 0.0f) ? 1 : ((val < 2.0f * s0) ? 2 : 3));
                        const float lv = float(2 * q - 3);
                        num = fma(val, lv, num); den = fma(lv, lv, den);
                    }
                    sc = float(half((den > 0.0f && num > 0.0f) ? max(num / den, 1e-7f) : s0));
                }
                uint4 packed = uint4(0u);
                if (sc > 0.0f) {
                    for (uint c = 0u; c < 4u; c++) {
                        uint u = 0u;
                        for (uint t = 0u; t < 16u; t++) {
                            const float val = float(wr[c * 16u + t]);
                            const uint q = (val < -2.0f * sc) ? 0u : ((val < 0.0f) ? 1u : ((val < 2.0f * sc) ? 2u : 3u));
                            u |= (q ^ 2u) << ((t & 3u) * 8u + (t >> 2) * 2u);
                        }
                        packed[c] = u;
                    }
                }
                dst[(size_t(blk) * 4u + g) * 32u + lane] = packed;
                foldScales[size_t(row) * 4u + g] = half(sc);
            } else {
                float sc = 0.0f;
                if (amax > 0.0f && isfinite(amax)) {
                    const float s0 = max(amax / 7.0f, 1e-7f), inv0 = 1.0f / s0;
                    float num = 0.0f, den = 0.0f;
                    for (uint k = 0u; k < 64u; k++) {
                        const float val = float(wr[k]);
                        const float q = float(clamp(int(rint(val * inv0)), -7, 7));
                        num = fma(val, q, num); den = fma(q, q, den);
                    }
                    sc = float(half((den > 0.0f && num > 0.0f) ? max(num / den, 1e-7f) : s0));
                }
                uint4 p0 = uint4(0u), p1 = uint4(0u);
                if (sc > 0.0f) {
                    const float inv = 1.0f / sc;
                    for (uint c = 0u; c < 8u; c++) {
                        uint u = 0u;
                        for (uint t = 0u; t < 8u; t++) {
                            const int q = clamp(int(rint(float(wr[c * 8u + t]) * inv)), -7, 7);
                            u |= uint(q & 0xF) << ((t & 3u) * 8u + (t >> 2) * 4u);
                        }
                        if (c < 4u) p0[c] = u; else p1[c - 4u] = u;
                    }
                }
                dst[(size_t(blk) * 8u + g * 2u) * 32u + lane] = p0;
                dst[(size_t(blk) * 8u + g * 2u + 1u) * 32u + lane] = p1;
                foldScales[size_t(row) * 4u + g] = half(sc);
            }
            """)

    /// Ultra-fast 1-thread-per-row `half4`-FMA SWAR Stage-1 shortlist `foldWeight` screening
    /// (`BITS = 2` -> `16.7 us` M3U / `4.9 MB`; `BITS = 4` -> `17.6 us` M3U / `9.0 MB`; `52-59 GPR`, 0 B spill;
    /// `GATE_STEP > 0` early-returns in `2.2 us` when `prevRowCount[b] <= GATE_STEP || prevProb[b] < rowSkipParams[GATE_STEP + 1]`).
    private static let foldArgmax1TPRKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_fold_argmax_1tpr",
        inputNames: [
            "base", "latent", "foldBias", "foldW", "foldScales", "prevRowCount", "prevProb",
            "rowSkipParams",
        ],
        outputNames: ["partVal", "partIdx"],
        source: """
            const uint tgAll = threadgroup_position_in_grid.x, b = tgAll / uint(GROUPS), gIdx = tgAll % uint(GROUPS);
            if constexpr (GATE_STEP > 0) { if (prevRowCount[b] <= GATE_STEP || prevProb[b] < rowSkipParams[GATE_STEP + 1]) return; }
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = thread_index_in_threadgroup;
            const uint firstBlk = gIdx * 4u + sg;
            const device uint4* fw4 = (const device uint4*)foldW;
            uint4 firstWeight;
            if constexpr (BITS == 2 && HOIST) {
                if ((firstBlk << 5) + lane < uint(V)) firstWeight = fw4[size_t(firstBlk) * 128u + lane];
            }
            alignas(16) threadgroup half4 tgX[64];
            if (tid < 64u) {
                const uint k = tid * 4u;
                const device bfloat16_t* lb = latent + size_t(b) * 256u + k;
                constexpr float invQ = (BITS == 2) ? (1.0f / 32.0f) : (1.0f / 16.0f);
                tgX[tid] = half4(float4(float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3])) * invQ);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint totalBlks = (uint(V) + 31u) >> 5, totalSGs = uint(GROUPS) * 4u;
            const device bfloat16_t* baseRow = base + size_t(b) * uint(N_PAD);
            const device half4* sc4 = (const device half4*)foldScales;
            float bestVal = -INFINITY, secVal = -INFINITY;
            uint bestIdx = 0xFFFFFFFFu, secIdx = 0xFFFFFFFFu;
            for (uint blk = firstBlk; blk < totalBlks; blk += totalSGs) {
                const uint row = (blk << 5) + lane;
                if (row < uint(V)) {
                    const float4 sc = float4(sc4[row]);
                    float acc = float(baseRow[row]) + float(foldBias[row]);
                    if constexpr (BITS == 2) {
                        const size_t baseG = size_t(blk) * 128u + lane;
                        #pragma unroll
                        for (uint g = 0u; g < 4u; g++) {
                            const uint4 w = HOIST && g == 0u && blk == firstBlk
                                ? firstWeight : fw4[baseG + g * 32u];
                            const threadgroup half4* xg = tgX + g * 16u;
                            half4 a = half4(0.0h);
                            a = dspark_fma16_q2_h4(w.x, xg, a);      a = dspark_fma16_q2_h4(w.y, xg + 4u, a);
                            a = dspark_fma16_q2_h4(w.z, xg + 8u, a); a = dspark_fma16_q2_h4(w.w, xg + 12u, a);
                            acc = fma(sc[g], dspark_h4_sum(a), acc);
                        }
                    } else {
                        const size_t baseG = size_t(blk) * 256u + lane;
                        #pragma unroll
                        for (uint g = 0u; g < 4u; g++) {
                            const uint4 w0 = fw4[baseG + (g * 2u) * 32u], w1 = fw4[baseG + (g * 2u + 1u) * 32u];
                            const threadgroup half4* xg = tgX + g * 16u;
                            half4 a = half4(0.0h);
                            a = dspark_fma8_q4_h4(w0.x, xg, a);      a = dspark_fma8_q4_h4(w0.y, xg + 2u, a);
                            a = dspark_fma8_q4_h4(w0.z, xg + 4u, a); a = dspark_fma8_q4_h4(w0.w, xg + 6u, a);
                            a = dspark_fma8_q4_h4(w1.x, xg + 8u, a); a = dspark_fma8_q4_h4(w1.y, xg + 10u, a);
                            a = dspark_fma8_q4_h4(w1.z, xg + 12u, a);a = dspark_fma8_q4_h4(w1.w, xg + 14u, a);
                            acc = fma(sc[g], dspark_h4_sum(a), acc);
                        }
                    }
                    if (dspark_better(acc, row, bestVal, bestIdx)) { secVal = bestVal; secIdx = bestIdx; bestVal = acc; bestIdx = row; }
                    else if (dspark_better(acc, row, secVal, secIdx)) { secVal = acc; secIdx = row; }
                }
            }
            float v = bestVal; uint idx = bestIdx;
            float sgV0 = v; uint sgI0 = idx;
            #pragma unroll
            for (ushort d = 16; d > 0; d >>= 1) { const float ov = simd_shuffle_xor(sgV0, d); const uint oi = simd_shuffle_xor(sgI0, d); if (dspark_better(ov, oi, sgV0, sgI0)) { sgV0 = ov; sgI0 = oi; } }
            if (idx == sgI0) { v = secVal; idx = secIdx; }
            float sgV1 = v; uint sgI1 = idx;
            #pragma unroll
            for (ushort d = 16; d > 0; d >>= 1) { const float ov = simd_shuffle_xor(sgV1, d); const uint oi = simd_shuffle_xor(sgI1, d); if (dspark_better(ov, oi, sgV1, sgI1)) { sgV1 = ov; sgI1 = oi; } }
            alignas(16) threadgroup float tgVal[8]; alignas(16) threadgroup uint tgIdx[8];
            if (lane == 0u) { tgVal[2u * sg] = sgV0; tgIdx[2u * sg] = sgI0; tgVal[2u * sg + 1u] = sgV1; tgIdx[2u * sg + 1u] = sgI1; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Every tgX read precedes this barrier.
            threadgroup_zero_exit(tid, threads_per_threadgroup.x, tgX);
            if (sg == 0u) {
                float tv = (lane < 8u) ? tgVal[lane] : -INFINITY;
                uint ti = (lane < 8u) ? tgIdx[lane] : 0xFFFFFFFFu;
                // 128 threads write all eight; lane l alone reads element l.
                if (lane < 8u) {
                    threadgroup_zero_owned(tgVal, lane);
                    threadgroup_zero_owned(tgIdx, lane);
                }
                #pragma unroll
                for (uint k = 0u; k < 2u; k++) {
                    float bv = tv; uint bi = ti;
                    #pragma unroll
                    for (ushort d = 4; d > 0; d >>= 1) { const float ov = simd_shuffle_xor(bv, d); const uint oi = simd_shuffle_xor(bi, d); if (dspark_better(ov, oi, bv, bi)) { bv = ov; bi = oi; } }
                    if (lane == 0u) { partVal[tgAll * 2u + k] = bv; partIdx[tgAll * 2u + k] = bi; }
                    if (bi != 0xFFFFFFFFu && ti == bi) { tv = -INFINITY; ti = 0xFFFFFFFFu; }
                }
            }
            """, header: metalHeader)

    /// Fused Markov GRU step (`ZERO_STATE` skips state read and halves `rnnStateW` DRAM on step 0).
    private static let markovGruKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_markov_gru",
        inputNames: ["state", "previous", "context", "tokenEmb", "rnnStateW"],
        outputNames: ["nextState", "latent"],
        source: """
            static_assert(!ZERO_STATE || R == 256, "markovGru ZERO_STATE requires R == 256");
            constexpr uint R8 = uint(R / 8), K8 = uint(2 * R / 8), TGS = uint(R / 4);
            const uint tg = threadgroup_position_in_grid.x, b = tg / TGS, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = thread_index_in_threadgroup, c = (tg % TGS) * 4u + sg;
            const int tok = previous[b]; float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            if constexpr (ZERO_STATE) {
                alignas(16) threadgroup float4 inp[R / 4];
                if (tid < R8) { float4 a, d; dspark_u4_bf16(((const device uint4*)(tokenEmb + size_t(tok) * uint(R)))[tid], a, d); inp[2u * tid] = a; inp[2u * tid + 1u] = d; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float4 x0 = inp[2u * lane], x1 = inp[2u * lane + 1u]; float4 w0, w1;
                dspark_u4_bf16(((const device uint4*)(rnnStateW + size_t(c) * uint(2 * R) + uint(R)))[lane], w0, w1); a0 = dot(x0, w0) + dot(x1, w1);
                dspark_u4_bf16(((const device uint4*)(rnnStateW + size_t(c + uint(R)) * uint(2 * R) + uint(R)))[lane], w0, w1); a1 = dot(x0, w0) + dot(x1, w1);
                dspark_u4_bf16(((const device uint4*)(rnnStateW + size_t(c + uint(2 * R)) * uint(2 * R) + uint(R)))[lane], w0, w1); a2 = dot(x0, w0) + dot(x1, w1);
                threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, inp);
            } else {
                alignas(16) threadgroup float4 inp[2 * R / 4];
                if (tid < R8) { float4 a, d; dspark_u4_bf16(((const device uint4*)(state + size_t(b) * uint(R)))[tid], a, d); inp[2u * tid] = a; inp[2u * tid + 1u] = d; }
                else if (tid < K8) { float4 a, d; dspark_u4_bf16(((const device uint4*)(tokenEmb + size_t(tok) * uint(R)))[tid - R8], a, d); inp[2u * tid] = a; inp[2u * tid + 1u] = d; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const device uint4 *r0 = (const device uint4*)(rnnStateW + size_t(c) * uint(2 * R)), *r1 = (const device uint4*)(rnnStateW + size_t(c + uint(R)) * uint(2 * R)), *r2 = (const device uint4*)(rnnStateW + size_t(c + uint(2 * R)) * uint(2 * R));
                for (uint i = lane; i < K8; i += 32u) {
                    const float4 x0 = inp[2u * i], x1 = inp[2u * i + 1u]; float4 w0, w1;
                    dspark_u4_bf16(r0[i], w0, w1); a0 += dot(x0, w0) + dot(x1, w1);
                    dspark_u4_bf16(r1[i], w0, w1); a1 += dot(x0, w0) + dot(x1, w1);
                    dspark_u4_bf16(r2[i], w0, w1); a2 += dot(x0, w0) + dot(x1, w1);
                }
                threadgroup_clear_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, inp);
            }
            const size_t cb = size_t(b) * uint(3 * R) + c;
            const float acc0 = context[cb] + simd_sum(a0), acc1 = context[cb + uint(R)] + simd_sum(a1), acc2 = context[cb + uint(2 * R)] + simd_sum(a2);
            if (lane == 0u) {
                const float g_in = float(static_cast<bfloat16_t>(acc0)), y = 1.0f / (1.0f + exp(abs(g_in))), gate = float(static_cast<bfloat16_t>(g_in < 0.0f ? y : 1.0f - y));
                const float cand = float(static_cast<bfloat16_t>(tanh(float(static_cast<bfloat16_t>(acc1))))), sold = ZERO_STATE ? 0.0f : float(state[size_t(b) * uint(R) + c]);
                nextState[size_t(b) * uint(R) + c] = static_cast<bfloat16_t>(gate * sold + (1.0f - gate) * cand);
                latent[size_t(b) * uint(R) + c] = static_cast<bfloat16_t>(tanh(float(static_cast<bfloat16_t>(acc2))));
            }
            """, header: metalHeader)

    /// Fused Stage-1 Q4/Q8/BF16 `foldWeight` dot + `base` + `foldBias` + per-TG top-`OUT_PER_TG`
    /// over `0 ..< V` (`R = 256`, `group_size = 64`), `TM = 4`, configurable `SG_PER_TG` (`4` or `8`).
    private static let foldArgmaxPartKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_fold_argmax_part",
        inputNames: ["base", "latent", "foldBias", "foldW", "foldScales", "foldBiases"],
        outputNames: ["partVal", "partIdx"],
        source: """
            const uint tg = threadgroup_position_in_grid.x, b = tg / uint(GROUPS), gIdx = tg % uint(GROUPS);
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = thread_index_in_threadgroup;
            float4 xv0, xv1;
            dspark_u4_bf16(*((const device uint4*)(latent + size_t(b) * 256u + lane * 8u)), xv0, xv1);
            const float xsum = ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
            const float xs1 = xv0.y * (1.0f / 16.0f), xs2 = xv0.z * (1.0f / 256.0f), xs3 = xv0.w * (1.0f / 4096.0f);
            const float xs5 = xv1.y * (1.0f / 16.0f), xs6 = xv1.z * (1.0f / 256.0f), xs7 = xv1.w * (1.0f / 4096.0f);
            const uint grp = lane >> 3;
            float bestVal = -INFINITY, secVal = -INFINITY;
            uint bestIdx = 0xFFFFFFFFu, secIdx = 0xFFFFFFFFu;
            const uint totalQuads = (uint(V) + 3u) >> 2;
            uint qStart, qEnd, qStep;
            if constexpr (OUT_PER_TG > 1) {
                qStart = gIdx * uint(SG_PER_TG) + sg; qEnd = totalQuads; qStep = uint(GROUPS) * uint(SG_PER_TG);
            } else {
                const uint quadsPerTg = (totalQuads + uint(GROUPS) - 1u) / uint(GROUPS);
                qStart = gIdx * quadsPerTg + sg; qEnd = min(totalQuads, (gIdx + 1u) * quadsPerTg); qStep = uint(SG_PER_TG);
            }
            const device bfloat16_t* baseRow = base + size_t(b) * N_PAD;
            for (uint qIdx = qStart; qIdx < qEnd; qIdx += qStep) {
                const uint j0 = qIdx << 2;
                const uint r0 = j0, r1 = min(j0 + 1u, uint(V - 1)), r2 = min(j0 + 2u, uint(V - 1)), r3 = min(j0 + 3u, uint(V - 1));
                float p0, p1, p2, p3;
                if constexpr (BITS == 4) {
                    const device uint* fw = (const device uint*)foldW;
                    const uint w0 = fw[size_t(r0) * 32u + lane], w1 = fw[size_t(r1) * 32u + lane];
                    const uint w2 = fw[size_t(r2) * 32u + lane], w3 = fw[size_t(r3) * 32u + lane];
                    #define FQ4(oP, w, r) { \
                        const uint lo = (w) & 0xFFFFu, hi = (w) >> 16; \
                        float qd = fma(float(lo & 0x00F0u), xs1, float(lo & 0x000Fu) * xv0.x); \
                        qd = fma(float(lo & 0x0F00u), xs2, qd); qd = fma(float(lo & 0xF000u), xs3, qd); \
                        qd = fma(float(hi & 0x000Fu), xv1.x, qd); qd = fma(float(hi & 0x00F0u), xs5, qd); \
                        qd = fma(float(hi & 0x0F00u), xs6, qd); qd = fma(float(hi & 0xF000u), xs7, qd); \
                        oP = fma(float(foldScales[size_t(r) * 4u + grp]), qd, float(foldBiases[size_t(r) * 4u + grp]) * xsum); }
                    FQ4(p0, w0, r0) FQ4(p1, w1, r1) FQ4(p2, w2, r2) FQ4(p3, w3, r3)
                    #undef FQ4
                } else if constexpr (BITS == 8) {
                    const device uint2* fw = (const device uint2*)foldW;
                    const uint2 w0 = fw[size_t(r0) * 32u + lane], w1 = fw[size_t(r1) * 32u + lane];
                    const uint2 w2 = fw[size_t(r2) * 32u + lane], w3 = fw[size_t(r3) * 32u + lane];
                    #define FQ8(oP, w, r) oP = fma(float(foldScales[size_t(r) * 4u + grp]), \
                        dot(float4(as_type<uchar4>((w).x)), xv0) + dot(float4(as_type<uchar4>((w).y)), xv1), \
                        float(foldBiases[size_t(r) * 4u + grp]) * xsum);
                    FQ8(p0, w0, r0) FQ8(p1, w1, r1) FQ8(p2, w2, r2) FQ8(p3, w3, r3)
                    #undef FQ8
                } else {
                    const device uint4* fw = (const device uint4*)foldW;
                    const uint4 w0 = fw[size_t(r0) * 32u + lane], w1 = fw[size_t(r1) * 32u + lane];
                    const uint4 w2 = fw[size_t(r2) * 32u + lane], w3 = fw[size_t(r3) * 32u + lane];
                    #define FB(oP, w) { float4 a, c; dspark_u4_bf16(w, a, c); oP = dot(a, xv0) + dot(c, xv1); }
                    FB(p0, w0) FB(p1, w1) FB(p2, w2) FB(p3, w3)
                    #undef FB
                }
                const float t0 = simd_sum(p0), t1 = simd_sum(p1), t2 = simd_sum(p2), t3 = simd_sum(p3);
                if (lane == 0u) {
                    #define FUPD(off, tot) if (j0 + (off) < uint(V)) { \
                        const uint jj = j0 + (off); \
                        const float sc = float(baseRow[jj]) + float(foldBias[jj]) + (tot); \
                        if constexpr (OUT_PER_TG > 1) { \
                            if (dspark_better(sc, jj, bestVal, bestIdx)) { secVal = bestVal; secIdx = bestIdx; bestVal = sc; bestIdx = jj; } \
                            else if (dspark_better(sc, jj, secVal, secIdx)) { secVal = sc; secIdx = jj; } \
                        } else if (dspark_better(sc, jj, bestVal, bestIdx)) { bestVal = sc; bestIdx = jj; } }
                    FUPD(0u, t0) FUPD(1u, t1) FUPD(2u, t2) FUPD(3u, t3)
                    #undef FUPD
                }
            }
            constexpr uint TOT_SM = uint(OUT_PER_TG > 1 ? 2 * SG_PER_TG : SG_PER_TG);
            static_assert(TOT_SM <= 32u, "one simdgroup lane owns each partial");
            alignas(16) threadgroup float tgVal[TOT_SM];
            alignas(16) threadgroup uint tgIdx[TOT_SM];
            if (lane == 0u) {
                if constexpr (OUT_PER_TG > 1) {
                    tgVal[2u * sg] = bestVal; tgIdx[2u * sg] = bestIdx;
                    tgVal[2u * sg + 1u] = secVal; tgIdx[2u * sg + 1u] = secIdx;
                } else {
                    tgVal[sg] = bestVal; tgIdx[sg] = bestIdx;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (OUT_PER_TG > 1) {
                if (sg == 0u) {
                    float v = (lane < TOT_SM) ? tgVal[lane] : -INFINITY;
                    uint idx = (lane < TOT_SM) ? tgIdx[lane] : 0xFFFFFFFFu;
                    // Lane l alone reads element l: zero it after the read.
                    if (lane < TOT_SM) {
                        threadgroup_zero_owned(tgVal, lane);
                        threadgroup_zero_owned(tgIdx, lane);
                    }
                    #pragma unroll
                    for (uint k = 0u; k < uint(OUT_PER_TG); k++) {
                        float bv = v; uint bi = idx;
                        #pragma unroll
                        for (ushort d = ushort(SG_PER_TG); d > 0; d >>= 1) {
                            const float ov = simd_shuffle_xor(bv, d); const uint oi = simd_shuffle_xor(bi, d);
                            if (dspark_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) { partVal[tg * uint(OUT_PER_TG) + k] = bv; partIdx[tg * uint(OUT_PER_TG) + k] = bi; }
                        if (bi != 0xFFFFFFFFu && idx == bi) { v = -INFINITY; idx = 0xFFFFFFFFu; }
                    }
                }
            } else if (tid == 0u) {
                float bv = tgVal[0]; uint bi = tgIdx[0];
                #pragma unroll
                for (uint s = 1u; s < uint(SG_PER_TG); s++) {
                    if (dspark_better(tgVal[s], tgIdx[s], bv, bi)) { bv = tgVal[s]; bi = tgIdx[s]; }
                }
                partVal[tg] = bv; partIdx[tg] = bi;
                // Thread 0 alone reads the partials after the barrier.
                threadgroup_zero_owned_arrays(tgVal, tgIdx);
            }
            """,
        header: metalHeader)

    /// Fused Stage-2 exact BF16 top-K refinement (`512` threads = `16` SGs for `SMALL_M` (`M <= 512`) or
    /// `1024` threads = `32` SGs; `ulong`-packed order-preserving bitonic top-K; supports `APPEND_PREV ∈ 0...3`,
    /// `GATE_STEP` dead-step early-return, and optional `STEP ∈ 0...3` cumulative + marginal + tail-calibrated row-skip gate).
    private static func makeExactTopKSource(rowSkip: Bool) -> String {
        let gatePrefix =
            rowSkip
            ? """
            if constexpr (GATE_STEP > 0) {
                if (previousRowCount[b] <= GATE_STEP || previousProbability[b] < rowSkipParams[GATE_STEP + 1]) {
                    if (tid == 0u) {
                        const float prevP = previousProbability[b];
                        const float p1Gate = rowSkipParams_shape[0] > 12 ? rowSkipParams[12] : 0.0f;
                        const bool lowP1 = (p1Gate > 0.0f && prevP < p1Gate);
                        const float sibMinP = lowP1 ? 0.12f : (rowSkipParams_shape[0] > 10 ? rowSkipParams[10] : 2.0f);
                        const float sibUpT = min(rowSkipParams[2], lowP1 ? 0.24f : (rowSkipParams_shape[0] > 11 ? rowSkipParams[11] : rowSkipParams[2]));
                        // sibIn = [flag, candidate token, candidate p bits, candidate mode]: mode 1 = `d0_top2`
                        // (root fork, compared against `prev0`), mode 2 = `d1_top2` (depth-1 fork, `prev1`).
                        const int sibTok = sibIn[1];
                        const float sibP2 = as_type<float>(sibIn[2]);
                        const bool d1Fork = (sibIn[3] == 2);
                        const float sib3MinP = d1Fork ? (rowSkipParams_shape[0] > 18 ? rowSkipParams[18] : 2.0f)
                            : (rowSkipParams_shape[0] > 13 ? rowSkipParams[13] : 2.0f);
                        const float sib3UpT = min(rowSkipParams[3], d1Fork ? (rowSkipParams_shape[0] > 19 ? rowSkipParams[19] : rowSkipParams[3])
                            : (rowSkipParams_shape[0] > 14 ? rowSkipParams[14] : rowSkipParams[3]));
                        // Three-draft fork threshold by surviving rows: 3 (dead on `cumP < T3`), 2 (`d1` ran,
                        // dropped by RowSkip) or 1 (step 1 dead: `prev1` is the dead step's `0`, a valid id).
                        // The depth-1 fork needs `d1_top1` drafted (rows >= 2) and is uncapped at 2 rows.
                        const int pr3 = previousRowCount[b];
                        const float sib3T = pr3 >= 3 ? sib3UpT
                            : d1Fork ? (pr3 == 2 ? (rowSkipParams_shape[0] > 19 ? rowSkipParams[19] : 2.0f) : 2.0f)
                            : pr3 == 2 ? (rowSkipParams_shape[0] > 16 ? rowSkipParams[16] : 2.0f)
                            : pr3 == 1 ? (rowSkipParams_shape[0] > 17 ? rowSkipParams[17] : 2.0f) : 2.0f;
                        const float forkBias = lowP1 ? 1.25f : 1.0f;
                        const float forkRatio = d1Fork ? (rowSkipParams_shape[0] > 20 ? rowSkipParams[20] : 1.0f)
                            : (rowSkipParams_shape[0] > 15 ? rowSkipParams[15] : 1.0f);
                        if (STEP == 1 && APPEND_PREV == 1 && previousRowCount[b] >= 2 && sibTok >= 0 && sibTok != prev0[b] && sibP2 >= max(sibMinP, sibUpT) && sibP2 * forkBias > prevP * rowSkipParams[2]) {
                            token[2u * b] = prev0[b];
                            token[2u * b + 1u] = sibTok;
                            probability[b] = prevP;
                            rowCount[b] = 3;
                            sibOut[0] = 1; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                        } else if (STEP == 2 && APPEND_PREV == 2 && sibTok >= 0 && sibTok != (d1Fork ? prev1[b] : prev0[b]) && sibP2 >= max(sib3MinP, sib3T) && (pr3 < 3 || sibP2 * forkRatio > prevP * rowSkipParams[3])) {
                            token[3u * b] = prev0[b];
                            token[3u * b + 1u] = prev1[b];
                            token[3u * b + 2u] = sibTok;
                            probability[b] = prevP;
                            rowCount[b] = 4;
                            sibOut[0] = d1Fork ? 2 : 1; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                        } else {
                            if constexpr (APPEND_PREV == 0) { token[b] = 0; }
                            else if constexpr (APPEND_PREV == 1) { token[2u * b] = prev0[b]; token[2u * b + 1u] = 0; }
                            else if constexpr (APPEND_PREV == 2) { token[3u * b] = prev0[b]; token[3u * b + 1u] = prev1[b]; token[3u * b + 2u] = 0; }
                            else { token[4u * b] = prev0[b]; token[4u * b + 1u] = prev1[b]; token[4u * b + 2u] = prev2[b]; token[4u * b + 3u] = 0; }
                            probability[b] = prevP;
                            rowCount[b] = previousRowCount[b];
                            // A dead step 1 keeps the step-0 fork candidate (no `d1_top2` exists).
                            if (STEP == 1 && APPEND_PREV == 0) { sibOut[0] = 0; sibOut[1] = sibIn[1]; sibOut[2] = sibIn[2]; sibOut[3] = sibIn[3]; }
                            else { sibOut[0] = 0; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0; }
                        }
                    }
                    return;
                }
            }
            """ : ""
        let rowSkipBlock16 =
            rowSkip
            ? """
                const float top = dspark_unpack_val(gk);
                const float cap = rowSkipParams[0];
                const float p1Gate = rowSkipParams_shape[0] > 12 ? rowSkipParams[12] : 0.0f;
                const float alpha = rowSkipParams_shape[0] > 9 ? rowSkipParams[9] : 0.0f;
                const float prevP = (STEP == 0) ? 1.0f : previousProbability[b];
                const bool step1Low = (STEP > 0 && p1Gate > 0.0f && prevP < p1Gate);
                const float cappedTop = cap > 0.0f ? metal::precise::tanh(top / cap) * cap : top;
                const bool validCand = (lane < uint(K_LIM) && isfinite(sc));
                const float cappedSc = validCand ? (cap > 0.0f ? metal::precise::tanh(sc / cap) * cap : sc) : INFINITY;
                float effInvT = step1Low ? 0.8f : 1.0f;
                float mass = validCand ? metal::precise::exp((cappedSc - cappedTop) * effInvT) : 0.0f;
                mass = simd_sum(mass);
                const float minSc = simd_min(cappedSc);
                bool lowP1 = step1Low;
                if constexpr (STEP == 0) {
                    if (p1Gate > 0.0f) {
                        float m0 = mass;
                        if (alpha > 0.0f && isfinite(minSc)) m0 += alpha * metal::precise::exp(minSc - cappedTop);
                        const float pRaw = isfinite(top) && m0 >= 1.0f ? min(1.0f, 1.0f / m0) : 1.0f;
                        if (simd_broadcast(uint(pRaw < p1Gate), 0) != 0u) {
                            lowP1 = true;
                            effInvT = 0.8f;
                            mass = simd_sum(validCand ? metal::precise::exp((cappedSc - cappedTop) * 0.8f) : 0.0f);
                        }
                    }
                }
                // Step 1 of a three-draft round also ranks `d1_top2` when the depth-1 fork is on
                // (the step-0 candidate arrives with mode 1; mode 0 = off, zero extra work).
                const bool d1Top2 = (STEP == 1 && APPEND_PREV == 0 && sibIn[3] == 1);
                ulong gk2 = ((STEP == 0 || d1Top2) && validCand && tk != gi) ? dspark_pack_cand(sc, tk) : 0ul;
                if constexpr (STEP == 0) {
                    #pragma unroll
                    for (ushort d = 8; d > 0; d >>= 1) gk2 = max(gk2, dspark_shuf_u64(gk2, d));
                }
                if (d1Top2) {
                    #pragma unroll
                    for (ushort d = 8; d > 0; d >>= 1) gk2 = max(gk2, dspark_shuf_u64(gk2, d));
                }
                if (lane == 0u) {
                    if (alpha > 0.0f && isfinite(minSc)) mass += alpha * metal::precise::exp((minSc - cappedTop) * effInvT);
                    const float p = isfinite(top) && mass >= 1.0f ? min(1.0f, 1.0f / mass) : 1.0f;
                    const float cumP = prevP * p;
                    const int prevRows = (STEP == 0) ? 1 : previousRowCount[b];
                    probability[b] = cumP;
                    if constexpr (STEP == 0) {
                        const uint gi2 = dspark_unpack_idx(gk2);
                        const float sc2 = dspark_unpack_val(gk2);
                        const float c2 = (gi2 != 0xFFFFFFFFu && isfinite(sc2)) ? (cap > 0.0f ? metal::precise::tanh(sc2 / cap) * cap : sc2) : -INFINITY;
                        const float p2 = (gi2 != 0xFFFFFFFFu && isfinite(top) && mass >= 1.0f) ? min(1.0f, metal::precise::exp((c2 - cappedTop) * effInvT) / mass) : 0.0f;
                        sibOut[0] = 0;
                        sibOut[1] = (gi2 != 0xFFFFFFFFu) ? int(gi2) : -1;
                        sibOut[2] = as_type<int>(p2);
                        sibOut[3] = 1;
                        rowCount[b] = (prevRows == 1 && cumP >= rowSkipParams[1] && p >= rowSkipParams[5]) ? 2 : prevRows;
                    } else if constexpr (STEP == 1 && APPEND_PREV == 1) {
                        const float sibMinP = lowP1 ? 0.12f : (rowSkipParams_shape[0] > 10 ? rowSkipParams[10] : 2.0f);
                        const float sibUpT = min(rowSkipParams[2], lowP1 ? 0.24f : (rowSkipParams_shape[0] > 11 ? rowSkipParams[11] : rowSkipParams[2]));
                        const float forkBias = lowP1 ? 1.25f : 1.0f;
                        const int sibTok = sibIn[1];
                        const float sibP2 = as_type<float>(sibIn[2]);
                        const bool linKeep3 = (prevRows == 2 && cumP >= rowSkipParams[2] && p >= rowSkipParams[6]);
                        const float sibThresh = linKeep3 ? sibMinP : max(sibMinP, sibUpT);
                        if (prevRows == 2 && sibTok >= 0 && sibTok != prev0[b] && sibP2 >= sibThresh && sibP2 * forkBias > cumP) {
                            token[2u * b + 1u] = sibTok;
                            rowCount[b] = 3;
                            sibOut[0] = 1; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                        } else {
                            rowCount[b] = linKeep3 ? 3 : prevRows;
                            sibOut[0] = 0; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                        }
                    } else if constexpr (STEP == 2 && APPEND_PREV == 2) {
                        // Candidate mode 1 = root fork `d0_top2` (params 13...17), mode 2 = depth-1 fork
                        // `d1_top2` (params 18...20; needs `d1_top1` drafted, uncapped at 2 rows).
                        const bool d1Fork = (sibIn[3] == 2);
                        const float sibMinP = d1Fork ? (rowSkipParams_shape[0] > 18 ? rowSkipParams[18] : 2.0f)
                            : (rowSkipParams_shape[0] > 13 ? rowSkipParams[13] : 2.0f);
                        const float sibUpT = min(rowSkipParams[3], d1Fork ? (rowSkipParams_shape[0] > 19 ? rowSkipParams[19] : rowSkipParams[3])
                            : (rowSkipParams_shape[0] > 14 ? rowSkipParams[14] : rowSkipParams[3]));
                        const float forkRatio = d1Fork ? (rowSkipParams_shape[0] > 20 ? rowSkipParams[20] : 1.0f)
                            : (rowSkipParams_shape[0] > 15 ? rowSkipParams[15] : 1.0f);
                        const int sibTok = sibIn[1];
                        const float sibP2 = as_type<float>(sibIn[2]);
                        const bool linKeep4 = (prevRows == 3 && cumP >= rowSkipParams[3] && p >= rowSkipParams[7]);
                        const float sibLowT = d1Fork ? (prevRows == 2 ? (rowSkipParams_shape[0] > 19 ? rowSkipParams[19] : 2.0f) : 2.0f)
                            : prevRows == 2 ? (rowSkipParams_shape[0] > 16 ? rowSkipParams[16] : 2.0f)
                            : prevRows == 1 ? (rowSkipParams_shape[0] > 17 ? rowSkipParams[17] : 2.0f) : 2.0f;
                        const float sibThresh = prevRows == 3 ? (linKeep4 ? sibMinP : max(sibMinP, sibUpT)) : max(sibMinP, sibLowT);
                        if (sibTok >= 0 && sibTok != (d1Fork ? prev1[b] : prev0[b]) && sibP2 >= sibThresh && (prevRows != 3 || sibP2 * forkRatio > cumP)) {
                            token[3u * b + 2u] = sibTok;
                            rowCount[b] = 4;
                            sibOut[0] = d1Fork ? 2 : 1; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                        } else {
                            rowCount[b] = linKeep4 ? 4 : prevRows;
                            sibOut[0] = 0; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                        }
                    } else if constexpr (STEP == 1 && APPEND_PREV == 0) {
                        rowCount[b] = (prevRows == STEP + 1 && cumP >= rowSkipParams[STEP + 1] && p >= rowSkipParams[STEP + 5]) ? (STEP + 2) : prevRows;
                        // Fork candidate: `d1_top2` (mode 2, `p(d0) p(d1_top2)`) replaces `d0_top2`
                        // (mode 1, `p(d0_top2)`) when its expected acceptance is higher.
                        int cTok = sibIn[1], cBits = sibIn[2], cMode = sibIn[3];
                        if (d1Top2) {
                            const uint gi2 = dspark_unpack_idx(gk2);
                            const float sc2 = dspark_unpack_val(gk2);
                            const float c2 = (gi2 != 0xFFFFFFFFu && isfinite(sc2)) ? (cap > 0.0f ? metal::precise::tanh(sc2 / cap) * cap : sc2) : -INFINITY;
                            const float p2 = (gi2 != 0xFFFFFFFFu && isfinite(top) && mass >= 1.0f) ? min(1.0f, metal::precise::exp((c2 - cappedTop) * effInvT) / mass) : 0.0f;
                            const float e2 = prevP * p2;
                            if (prevRows >= 2 && gi2 != 0xFFFFFFFFu && e2 > as_type<float>(cBits)) {
                                cTok = int(gi2); cBits = as_type<int>(e2); cMode = 2;
                            }
                        }
                        sibOut[0] = 0; sibOut[1] = cTok; sibOut[2] = cBits; sibOut[3] = cMode;
                    } else {
                        rowCount[b] = (prevRows == STEP + 1 && cumP >= rowSkipParams[STEP + 1] && p >= rowSkipParams[STEP + 5]) ? (STEP + 2) : prevRows;
                        sibOut[0] = 0; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                    }
                }
            """ : ""
        let rowSkipBlockGen =
            rowSkip
            ? """
                const float top = dspark_unpack_val(gk);
                const float cap = rowSkipParams[0];
                const float p1Gate = rowSkipParams_shape[0] > 12 ? rowSkipParams[12] : 0.0f;
                const float alpha = rowSkipParams_shape[0] > 9 ? rowSkipParams[9] : 0.0f;
                const float prevP = (STEP == 0) ? 1.0f : previousProbability[b];
                const bool step1Low = (STEP > 0 && p1Gate > 0.0f && prevP < p1Gate);
                const float cappedTop = cap > 0.0f ? metal::precise::tanh(top / cap) * cap : top;
                float effInvT = step1Low ? 0.8f : 1.0f;
                float mass = 0.0f, minSc = INFINITY;
                // Step 1 of a three-draft round also ranks `d1_top2` when the depth-1 fork is on
                // (the step-0 candidate arrives with mode 1; mode 0 = off, zero extra work).
                const bool d1Top2 = (STEP == 1 && APPEND_PREV == 0 && sibIn[3] == 1);
                ulong gk2 = 0ul;
                for (int k = int(lane); k < K_LIM; k += 32) {
                    const float raw = smScore[k];
                    if (isfinite(raw)) {
                        const float value = cap > 0.0f ? metal::precise::tanh(raw / cap) * cap : raw;
                        mass += metal::precise::exp((value - cappedTop) * effInvT);
                        minSc = min(minSc, value);
                        if (STEP == 0 || d1Top2) {
                            if (candTok[k] != gi) gk2 = max(gk2, dspark_pack_cand(raw, candTok[k]));
                        }
                    }
                }
                mass = simd_sum(mass);
                minSc = simd_min(minSc);
                bool lowP1 = step1Low;
                if constexpr (STEP == 0) {
                    if (p1Gate > 0.0f) {
                        float m0 = mass;
                        if (alpha > 0.0f && isfinite(minSc)) m0 += alpha * metal::precise::exp(minSc - cappedTop);
                        const float pRaw = isfinite(top) && m0 >= 1.0f ? min(1.0f, 1.0f / m0) : 1.0f;
                        if (simd_broadcast(uint(pRaw < p1Gate), 0) != 0u) {
                            lowP1 = true;
                            effInvT = 0.8f;
                            float mLow = 0.0f;
                            for (int k = int(lane); k < K_LIM; k += 32) {
                                const float raw = smScore[k];
                                if (isfinite(raw)) {
                                    const float value = cap > 0.0f ? metal::precise::tanh(raw / cap) * cap : raw;
                                    mLow += metal::precise::exp((value - cappedTop) * 0.8f);
                                }
                            }
                            mass = simd_sum(mLow);
                        }
                    }
                    #pragma unroll
                    for (ushort d = 16; d > 0; d >>= 1) gk2 = max(gk2, dspark_shuf_u64(gk2, d));
                }
                if (d1Top2) {
                    #pragma unroll
                    for (ushort d = 16; d > 0; d >>= 1) gk2 = max(gk2, dspark_shuf_u64(gk2, d));
                }
                if (lane == 0u) {
                    if (alpha > 0.0f && isfinite(minSc)) mass += alpha * metal::precise::exp((minSc - cappedTop) * effInvT);
                    const float p = isfinite(top) && mass >= 1.0f ? min(1.0f, 1.0f / mass) : 1.0f;
                    const float cumP = prevP * p;
                    const int prevRows = (STEP == 0) ? 1 : previousRowCount[b];
                    probability[b] = cumP;
                    if constexpr (STEP == 0) {
                        const uint gi2 = dspark_unpack_idx(gk2);
                        const float sc2 = dspark_unpack_val(gk2);
                        const float c2 = (gi2 != 0xFFFFFFFFu && isfinite(sc2)) ? (cap > 0.0f ? metal::precise::tanh(sc2 / cap) * cap : sc2) : -INFINITY;
                        const float p2 = (gi2 != 0xFFFFFFFFu && isfinite(top) && mass >= 1.0f) ? min(1.0f, metal::precise::exp((c2 - cappedTop) * effInvT) / mass) : 0.0f;
                        sibOut[0] = 0;
                        sibOut[1] = (gi2 != 0xFFFFFFFFu) ? int(gi2) : -1;
                        sibOut[2] = as_type<int>(p2);
                        sibOut[3] = 1;
                        rowCount[b] = (prevRows == 1 && cumP >= rowSkipParams[1] && p >= rowSkipParams[5]) ? 2 : prevRows;
                    } else if constexpr (STEP == 1 && APPEND_PREV == 1) {
                        const float sibMinP = lowP1 ? 0.12f : (rowSkipParams_shape[0] > 10 ? rowSkipParams[10] : 2.0f);
                        const float sibUpT = min(rowSkipParams[2], lowP1 ? 0.24f : (rowSkipParams_shape[0] > 11 ? rowSkipParams[11] : rowSkipParams[2]));
                        const float forkBias = lowP1 ? 1.25f : 1.0f;
                        const int sibTok = sibIn[1];
                        const float sibP2 = as_type<float>(sibIn[2]);
                        const bool linKeep3 = (prevRows == 2 && cumP >= rowSkipParams[2] && p >= rowSkipParams[6]);
                        const float sibThresh = linKeep3 ? sibMinP : max(sibMinP, sibUpT);
                        if (prevRows == 2 && sibTok >= 0 && sibTok != prev0[b] && sibP2 >= sibThresh && sibP2 * forkBias > cumP) {
                            token[2u * b + 1u] = sibTok;
                            rowCount[b] = 3;
                            sibOut[0] = 1; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                        } else {
                            rowCount[b] = linKeep3 ? 3 : prevRows;
                            sibOut[0] = 0; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                        }
                    } else if constexpr (STEP == 2 && APPEND_PREV == 2) {
                        // Candidate mode 1 = root fork `d0_top2` (params 13...17), mode 2 = depth-1 fork
                        // `d1_top2` (params 18...20; needs `d1_top1` drafted, uncapped at 2 rows).
                        const bool d1Fork = (sibIn[3] == 2);
                        const float sibMinP = d1Fork ? (rowSkipParams_shape[0] > 18 ? rowSkipParams[18] : 2.0f)
                            : (rowSkipParams_shape[0] > 13 ? rowSkipParams[13] : 2.0f);
                        const float sibUpT = min(rowSkipParams[3], d1Fork ? (rowSkipParams_shape[0] > 19 ? rowSkipParams[19] : rowSkipParams[3])
                            : (rowSkipParams_shape[0] > 14 ? rowSkipParams[14] : rowSkipParams[3]));
                        const float forkRatio = d1Fork ? (rowSkipParams_shape[0] > 20 ? rowSkipParams[20] : 1.0f)
                            : (rowSkipParams_shape[0] > 15 ? rowSkipParams[15] : 1.0f);
                        const int sibTok = sibIn[1];
                        const float sibP2 = as_type<float>(sibIn[2]);
                        const bool linKeep4 = (prevRows == 3 && cumP >= rowSkipParams[3] && p >= rowSkipParams[7]);
                        const float sibLowT = d1Fork ? (prevRows == 2 ? (rowSkipParams_shape[0] > 19 ? rowSkipParams[19] : 2.0f) : 2.0f)
                            : prevRows == 2 ? (rowSkipParams_shape[0] > 16 ? rowSkipParams[16] : 2.0f)
                            : prevRows == 1 ? (rowSkipParams_shape[0] > 17 ? rowSkipParams[17] : 2.0f) : 2.0f;
                        const float sibThresh = prevRows == 3 ? (linKeep4 ? sibMinP : max(sibMinP, sibUpT)) : max(sibMinP, sibLowT);
                        if (sibTok >= 0 && sibTok != (d1Fork ? prev1[b] : prev0[b]) && sibP2 >= sibThresh && (prevRows != 3 || sibP2 * forkRatio > cumP)) {
                            token[3u * b + 2u] = sibTok;
                            rowCount[b] = 4;
                            sibOut[0] = d1Fork ? 2 : 1; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                        } else {
                            rowCount[b] = linKeep4 ? 4 : prevRows;
                            sibOut[0] = 0; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                        }
                    } else if constexpr (STEP == 1 && APPEND_PREV == 0) {
                        rowCount[b] = (prevRows == STEP + 1 && cumP >= rowSkipParams[STEP + 1] && p >= rowSkipParams[STEP + 5]) ? (STEP + 2) : prevRows;
                        // Fork candidate: `d1_top2` (mode 2, `p(d0) p(d1_top2)`) replaces `d0_top2`
                        // (mode 1, `p(d0_top2)`) when its expected acceptance is higher.
                        int cTok = sibIn[1], cBits = sibIn[2], cMode = sibIn[3];
                        if (d1Top2) {
                            const uint gi2 = dspark_unpack_idx(gk2);
                            const float sc2 = dspark_unpack_val(gk2);
                            const float c2 = (gi2 != 0xFFFFFFFFu && isfinite(sc2)) ? (cap > 0.0f ? metal::precise::tanh(sc2 / cap) * cap : sc2) : -INFINITY;
                            const float p2 = (gi2 != 0xFFFFFFFFu && isfinite(top) && mass >= 1.0f) ? min(1.0f, metal::precise::exp((c2 - cappedTop) * effInvT) / mass) : 0.0f;
                            const float e2 = prevP * p2;
                            if (prevRows >= 2 && gi2 != 0xFFFFFFFFu && e2 > as_type<float>(cBits)) {
                                cTok = int(gi2); cBits = as_type<int>(e2); cMode = 2;
                            }
                        }
                        sibOut[0] = 0; sibOut[1] = cTok; sibOut[2] = cBits; sibOut[3] = cMode;
                    } else {
                        rowCount[b] = (prevRows == STEP + 1 && cumP >= rowSkipParams[STEP + 1] && p >= rowSkipParams[STEP + 5]) ? (STEP + 2) : prevRows;
                        sibOut[0] = 0; sibOut[1] = 0; sibOut[2] = 0; sibOut[3] = 0;
                    }
                }
            """ : ""
        return """
            constexpr bool SMALL_M = (M <= 512);
            constexpr uint THR = SMALL_M ? 512u : 1024u;
            constexpr int ITEMS = SMALL_M ? 1 : ((M + 1023) / 1024);
            constexpr int K_LIM = K_TOP < M ? K_TOP : M;
            const uint b = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            \(gatePrefix)
            alignas(16) threadgroup uint4 tgH[K_DIM / 8];
            alignas(16) threadgroup uint4 tgL[32];
            const device uint4* hSrc = (const device uint4*)(hiddenRow + size_t(b) * uint(K_DIM));
            for (uint i = tid; i < uint(K_DIM / 8); i += THR) tgH[i] = hSrc[i];
            if (tid < 32u) tgL[tid] = ((const device uint4*)(latent + size_t(b) * 256u))[tid];
            alignas(16) threadgroup ulong smKey[SMALL_M ? 64 : 128];
            alignas(16) threadgroup uint candTok[K_LIM];
            alignas(16) threadgroup float smScore[K_LIM <= 16 ? (SMALL_M ? 16 : 32) : K_LIM];
            const size_t pBase = size_t(b) * uint(M);
            if constexpr (SMALL_M) {
                const uint pos = lane * 16u + ((sg + lane) & 15u);
                ulong k = (pos < uint(M)) ? dspark_pack_cand(partVal[pBase + pos], partIdx[pBase + pos]) : 0ul;
                #pragma unroll
                for (uint p = 0u; p < 4u; p++) {
                    ulong m = k;
                    #pragma unroll
                    for (ushort d = 16; d > 0; d >>= 1) m = max(m, dspark_shuf_u64(m, d));
                    if (lane == 0u) smKey[sg * 4u + p] = m;
                    if (p < 3u && k == m) k = 0ul;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg < 2u) {
                    ulong sk = smKey[sg * 32u + lane];
                    dspark_bitonic_sort32_u64(sk, lane, (sg & 1u) == 0u);
                    smKey[sg * 32u + lane] = sk;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if constexpr (K_LIM <= 32) {
                    if (sg == 0u) {
                        ulong a = max(smKey[lane], smKey[32u + lane]);
                        dspark_bitonic_merge32_u64(a, lane, true);
                        if (lane < uint(K_LIM)) {
                            const uint rawIdx = dspark_unpack_idx(a);
                            candTok[lane] = (HAS_MAP && rawIdx != 0xFFFFFFFFu) ? tokenMap[rawIdx] : rawIdx;
                        }
                    }
                } else {
                    if (sg < 2u) {
                        const ulong k0 = smKey[lane], k1 = smKey[32u + lane];
                        ulong a = (sg == 0u) ? max(k0, k1) : min(k0, k1);
                        dspark_bitonic_merge32_u64(a, lane, true);
                        const uint dst = sg * 32u + lane;
                        if (dst < uint(K_LIM)) {
                            const uint rawIdx = dspark_unpack_idx(a);
                            candTok[dst] = (HAS_MAP && rawIdx != 0xFFFFFFFFu) ? tokenMap[rawIdx] : rawIdx;
                        }
                    }
                }
            } else {
                if constexpr (ITEMS == 1) {
                    const uint pos = lane * 32u + ((sg + lane) & 31u);
                    ulong k = (pos < uint(M)) ? dspark_pack_cand(partVal[pBase + pos], partIdx[pBase + pos]) : 0ul;
                    #pragma unroll
                    for (uint p = 0u; p < 4u; p++) {
                        ulong m = k;
                        #pragma unroll
                        for (ushort d = 16; d > 0; d >>= 1) m = max(m, dspark_shuf_u64(m, d));
                        if (lane == 0u) smKey[sg * 4u + p] = m;
                        if (p < 3u && k == m) k = 0ul;
                    }
                } else {
                    ulong t0 = 0ul, t1 = 0ul, t2 = 0ul, t3 = 0ul;
                    for (int it = 0; it < ITEMS; it++) {
                        const uint pos = (lane * 32u + ((sg + lane) & 31u)) + uint(it) * 1024u;
                        const ulong kv = (pos < uint(M)) ? dspark_pack_cand(partVal[pBase + pos], partIdx[pBase + pos]) : 0ul;
                        if (kv > t0) { t3 = t2; t2 = t1; t1 = t0; t0 = kv; }
                        else if (kv > t1) { t3 = t2; t2 = t1; t1 = kv; }
                        else if (kv > t2) { t3 = t2; t2 = kv; }
                        else if (kv > t3) { t3 = kv; }
                    }
                    #pragma unroll
                    for (uint p = 0u; p < 4u; p++) {
                        ulong m = t0;
                        #pragma unroll
                        for (ushort d = 16; d > 0; d >>= 1) m = max(m, dspark_shuf_u64(m, d));
                        if (lane == 0u) smKey[sg * 4u + p] = m;
                        if (p < 3u && t0 == m) { t0 = t1; t1 = t2; t2 = t3; t3 = 0ul; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg < 4u) {
                    ulong sk = smKey[sg * 32u + lane];
                    dspark_bitonic_sort32_u64(sk, lane, (sg & 1u) == 0u);
                    smKey[sg * 32u + lane] = sk;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if constexpr (K_LIM <= 32) {
                    if (sg < 2u) {
                        ulong a = max(smKey[sg * 64u + lane], smKey[sg * 64u + 32u + lane]);
                        dspark_bitonic_merge32_u64(a, lane, sg == 0u);
                        smKey[sg * 32u + lane] = a;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        ulong a = max(smKey[lane], smKey[32u + lane]);
                        dspark_bitonic_merge32_u64(a, lane, true);
                        if (lane < uint(K_LIM)) {
                            const uint rawIdx = dspark_unpack_idx(a);
                            candTok[lane] = (HAS_MAP && rawIdx != 0xFFFFFFFFu) ? tokenMap[rawIdx] : rawIdx;
                        }
                    }
                } else {
                    ulong mVal = 0ul;
                    if (sg < 4u) {
                        const uint base = (sg >> 1) * 64u;
                        const ulong k0 = smKey[base + lane], k1 = smKey[base + 32u + lane];
                        const bool takeHi = (sg == 0u || sg == 3u);
                        mVal = takeHi ? max(k0, k1) : min(k0, k1);
                        dspark_bitonic_merge32_u64(mVal, lane, sg < 2u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 4u) smKey[sg * 32u + lane] = mVal;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < 2u) {
                        const ulong cLo = max(smKey[lane], smKey[64u + lane]);
                        const ulong cHi = max(smKey[32u + lane], smKey[96u + lane]);
                        ulong a = (sg == 0u) ? max(cLo, cHi) : min(cLo, cHi);
                        dspark_bitonic_merge32_u64(a, lane, true);
                        const uint dst = sg * 32u + lane;
                        if (dst < uint(K_LIM)) {
                            const uint rawIdx = dspark_unpack_idx(a);
                            candTok[dst] = (HAS_MAP && rawIdx != 0xFFFFFFFFu) ? tokenMap[rawIdx] : rawIdx;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (K_LIM <= 16) {
                if constexpr (SMALL_M) {
                    float score = -INFINITY;
                    if (sg < uint(K_LIM)) {
                        const uint tok = candTok[sg];
                        if (tok != 0xFFFFFFFFu) {
                            const device uint4* w4 = (const device uint4*)(unembedding + size_t(tok) * uint(K_DIM));
                            float acc = 0.0f;
                            #pragma unroll
                            for (uint i = lane; i < uint(K_DIM / 8); i += 32u) {
                                float4 w0, w1, h0, h1;
                                dspark_u4_bf16(w4[i], w0, w1); dspark_u4_bf16(tgH[i], h0, h1);
                                acc += dot(w0, h0) + dot(w1, h1);
                            }
                            {
                                float4 fw0, fw1, l0, l1;
                                dspark_u4_bf16(((const device uint4*)(foldWeight + size_t(tok) * 256u))[lane], fw0, fw1);
                                dspark_u4_bf16(tgL[lane], l0, l1);
                                acc += dot(fw0, l0) + dot(fw1, l1);
                            }
                            score = simd_sum(acc) + float(foldBias[tok]);
                        }
                        if (lane == 0u) smScore[sg] = score;
                    }
                } else {
                    const uint c = sg >> 1, half_ = sg & 1u;
                    float acc = 0.0f;
                    if (c < uint(K_LIM)) {
                        const uint tok = candTok[c];
                        if (tok != 0xFFFFFFFFu) {
                            const device uint4* w4 = (const device uint4*)(unembedding + size_t(tok) * uint(K_DIM));
                            #pragma unroll
                            for (uint i = half_ * 32u + lane; i < uint(K_DIM / 8); i += 64u) {
                                float4 w0, w1, h0, h1;
                                dspark_u4_bf16(w4[i], w0, w1); dspark_u4_bf16(tgH[i], h0, h1);
                                acc += dot(w0, h0) + dot(w1, h1);
                            }
                            if (half_ == 0u) {
                                float4 fw0, fw1, l0, l1;
                                dspark_u4_bf16(((const device uint4*)(foldWeight + size_t(tok) * 256u))[lane], fw0, fw1);
                                dspark_u4_bf16(tgL[lane], l0, l1);
                                acc += dot(fw0, l0) + dot(fw1, l1);
                            }
                            acc = simd_sum(acc);
                        }
                    }
                    if (lane == 0u) smScore[sg] = acc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint tk = (lane < uint(K_LIM)) ? candTok[lane] : 0xFFFFFFFFu;
                    const float sc = (lane < uint(K_LIM) && tk != 0xFFFFFFFFu)
                        ? (SMALL_M ? smScore[lane] : ((smScore[lane * 2u] + smScore[lane * 2u + 1u]) + float(foldBias[tk])))
                        : -INFINITY;
                    ulong gk = dspark_pack_cand(sc, tk);
                    #pragma unroll
                    for (ushort d = 8; d > 0; d >>= 1) gk = max(gk, dspark_shuf_u64(gk, d));
                    const uint gi = dspark_unpack_idx(gk);
                    if (lane == 0u) {
                        const int tok = int(gi == 0xFFFFFFFFu ? (HAS_MAP ? tokenMap[0] : 0u) : gi);
                        if constexpr (APPEND_PREV == 0) { token[b] = tok; }
                        else if constexpr (APPEND_PREV == 1) { token[2u * b] = prev0[b]; token[2u * b + 1u] = tok; }
                        else if constexpr (APPEND_PREV == 2) { token[3u * b] = prev0[b]; token[3u * b + 1u] = prev1[b]; token[3u * b + 2u] = tok; }
                        else { token[4u * b] = prev0[b]; token[4u * b + 1u] = prev1[b]; token[4u * b + 2u] = prev2[b]; token[4u * b + 3u] = tok; }
                    }
                    \(rowSkipBlock16)
                }
            } else {
                constexpr int SG_STRIDE = SMALL_M ? 16 : 32;
                for (int k = int(sg); k < K_LIM; k += SG_STRIDE) {
                    const uint tok = candTok[k];
                    float score = -INFINITY;
                    if (tok != 0xFFFFFFFFu) {
                        const device uint4* w4 = (const device uint4*)(unembedding + size_t(tok) * uint(K_DIM));
                        float acc = 0.0f;
                        for (uint i = lane; i < uint(K_DIM / 8); i += 32u) {
                            float4 w0, w1, h0, h1;
                            dspark_u4_bf16(w4[i], w0, w1); dspark_u4_bf16(tgH[i], h0, h1);
                            acc += dot(w0, h0) + dot(w1, h1);
                        }
                        {
                            float4 fw0, fw1, l0, l1;
                            dspark_u4_bf16(((const device uint4*)(foldWeight + size_t(tok) * 256u))[lane], fw0, fw1);
                            dspark_u4_bf16(tgL[lane], l0, l1);
                            acc += dot(fw0, l0) + dot(fw1, l1);
                        }
                        score = simd_sum(acc) + float(foldBias[tok]);
                    }
                    if (lane == 0u) smScore[k] = score;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    ulong gk = 0ul;
                    for (int k = int(lane); k < K_LIM; k += 32) gk = max(gk, dspark_pack_cand(smScore[k], candTok[k]));
                    #pragma unroll
                    for (ushort d = 16; d > 0; d >>= 1) gk = max(gk, dspark_shuf_u64(gk, d));
                    const uint gi = dspark_unpack_idx(gk);
                    if (lane == 0u) {
                        const int tok = int(gi == 0xFFFFFFFFu ? (HAS_MAP ? tokenMap[0] : 0u) : gi);
                        if constexpr (APPEND_PREV == 0) { token[b] = tok; }
                        else if constexpr (APPEND_PREV == 1) { token[2u * b] = prev0[b]; token[2u * b + 1u] = tok; }
                        else if constexpr (APPEND_PREV == 2) { token[3u * b] = prev0[b]; token[3u * b + 1u] = prev1[b]; token[3u * b + 2u] = tok; }
                        else { token[4u * b] = prev0[b]; token[4u * b + 1u] = prev1[b]; token[4u * b + 2u] = prev2[b]; token[4u * b + 3u] = tok; }
                    }
                    \(rowSkipBlockGen)
                }
            }
            threadgroup_clear_exit(tid, threads_per_threadgroup.x, tgH, tgL, smKey, candTok, smScore);
            """
    }

    private static let exactTopKArgmaxKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_exact_topk_argmax",
        inputNames: [
            "partVal", "partIdx", "unembedding", "hiddenRow", "foldWeight", "latent", "foldBias",
            "tokenMap", "prev0", "prev1", "prev2",
        ],
        outputNames: ["token"],
        source: makeExactTopKSource(rowSkip: false),
        header: metalHeader)

    private static let rowSkipTopKKernel: MLXFast.MLXFastKernel = {
        var inputs: [String] = ["partVal", "partIdx", "unembedding", "hiddenRow"]
        inputs.append(contentsOf: [
            "foldWeight", "latent", "foldBias", "tokenMap", "prev0", "prev1", "prev2",
        ])
        inputs.append(contentsOf: [
            "previousProbability", "previousRowCount", "rowSkipParams", "sibIn",
        ])
        let outputs: [String] = ["token", "probability", "rowCount", "sibOut"]
        return MLXFast.metalKernel(
            name: "inkling2_dspark_exact_topk_row_limit", inputNames: inputs,
            outputNames: outputs, source: makeExactTopKSource(rowSkip: true), header: metalHeader)
    }()

    /// Fused Stage-2 argmax reduction over `GROUPS` partial `(val, idx)` pairs -> `[B]` int32,
    /// mapping through `tokenMap` when `HAS_MAP == true`.
    private static let foldArgmaxFinalKernel = dsparkNonNAXMetalKernel(
        name: "inkling2_dspark_fold_argmax_final",
        inputNames: ["partVal", "partIdx", "tokenMap"],
        outputNames: ["token"],
        source: """
            const uint b = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const size_t base = size_t(b) * uint(GROUPS);
            float bestVal = -INFINITY; uint bestIdx = 0xFFFFFFFFu;
            for (uint i = tid; i < uint(GROUPS); i += 256u) {
                const float v = partVal[base + i]; const uint idx = partIdx[base + i];
                if (dspark_better(v, idx, bestVal, bestIdx)) { bestVal = v; bestIdx = idx; }
            }
            #pragma unroll
            for (ushort d = 16; d > 0; d >>= 1) {
                const float ov = simd_shuffle_xor(bestVal, d); const uint oi = simd_shuffle_xor(bestIdx, d);
                if (dspark_better(ov, oi, bestVal, bestIdx)) { bestVal = ov; bestIdx = oi; }
            }
            alignas(16) threadgroup float smVal[8]; alignas(16) threadgroup uint smIdx[8];
            if (lane == 0u) { smVal[sg] = bestVal; smIdx[sg] = bestIdx; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float bv = smVal[0]; uint bi = smIdx[0];
                #pragma unroll
                for (uint s = 1u; s < 8u; s++) {
                    if (dspark_better(smVal[s], smIdx[s], bv, bi)) { bv = smVal[s]; bi = smIdx[s]; }
                }
                const uint tok = (bi == 0xFFFFFFFFu) ? (HAS_MAP ? tokenMap[0] : 0u) : (HAS_MAP ? tokenMap[bi] : bi);
                token[b] = int(tok);
                // 256 threads write all eight; thread 0 alone reads them after the barrier.
                threadgroup_zero_owned_arrays(smVal, smIdx);
            }
            """,
        header: metalHeader)

    public init(_ configuration: Inkling2DSparkConfiguration) {
        self.configuration = configuration
        _layers.wrappedValue = (0 ..< configuration.numHiddenLayers).map { _ in
            Inkling2DSparkLayer(configuration)
        }
        _norm.wrappedValue = RMSNorm(
            dimensions: configuration.hiddenSize, eps: configuration.rmsNormEps)
        _markovHead.wrappedValue = Inkling2DSparkMarkovHead(configuration)
        _fuseWeight.wrappedValue = MLXArray.zeros([
            configuration.numHiddenLayers + 1, configuration.featureCount,
        ])
        _maskEmbedding.wrappedValue = MLXArray.zeros([configuration.hiddenSize])
    }

    var eps: Float { configuration.rmsNormEps }
    var dtype: DType { maskEmbedding.dtype }

    private static func quantizeWeight(
        _ w: MLXArray, bits: Int, tiled: Bool = false, nax: Bool = false
    ) -> QuantizedLinearWeights? {
        guard bits == 4 || bits == 5 || bits == 6 || bits == 8, w.ndim == 2, w.dtype == .bfloat16,
            w.dim(1) % 64 == 0
        else { return nil }
        let n = w.dim(0)
        let k = w.dim(1)
        if nax, Self.fusedKernelsEnabled, bits == 4, n % 32 == 0 {
            let ng = k / 64
            let tiles = (n / 32) * ng
            let packed = Self.packAffQ4NaxKernel(
                [w], template: [("K", k), ("N", n)],
                grid: (tiles * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[n / 32, ng * 256], [n / 32, ng, 64]],
                outputDTypes: [.uint32, .float16])
            return QuantizedLinearWeights(
                weight: packed[0], scales: packed[1], biases: packed[1],
                outFeatures: n, inFeatures: k, bits: 4, fastKind: 13)
        }
        if nax, Self.fusedKernelsEnabled, bits == 5, n % 32 == 0 {
            let ng = k / 64
            let tiles = (n / 32) * ng
            let packed = Self.packSymQ5NaxKernel(
                [w], template: [("K", k), ("N", n)],
                grid: (tiles * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[n / 32, ng * 320], [n / 32, ng, 32]],
                outputDTypes: [.uint32, .float16])
            return QuantizedLinearWeights(
                weight: packed[0], scales: packed[1], biases: packed[1],
                outFeatures: n, inFeatures: k, bits: 5, fastKind: 15)
        }
        if Self.fusedKernelsEnabled, bits == 4, n % 8 == 0 {
            let totalG = n * (k / 64)
            let tgs = (totalG + 3) / 4
            let packed = Self.packAffQ4Kernel(
                [w], template: [("K", k), ("N", n), ("TILED", tiled)],
                grid: (tgs * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[n, k / 8], [n, (k / 64) * 2]], outputDTypes: [.uint32, .float16])
            return QuantizedLinearWeights(
                weight: packed[0], scales: packed[1], biases: packed[1],
                outFeatures: n, inFeatures: k, bits: 4, fastKind: tiled ? 3 : 4)
        }
        if Self.fusedKernelsEnabled, bits == 8, n % 8 == 0 {
            let totalG = n * (k / 64)
            let tgs = (totalG + 3) / 4
            let packed = Self.packSymQ8Kernel(
                [w], template: [("K", k), ("N", n), ("TILED", tiled)],
                grid: (tgs * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[n, k / 4], [n, k / 64]], outputDTypes: [.uint32, .float16])
            return QuantizedLinearWeights(
                weight: packed[0], scales: packed[1], biases: packed[1],
                outFeatures: n, inFeatures: k, bits: 8, fastKind: tiled ? 9 : 8)
        }
        if Self.fusedKernelsEnabled, bits == 6, n % 8 == 0 {
            let totalG = n * (k / 64)
            let tgs = (totalG + 3) / 4
            let wShape = tiled ? [n / 8, (k / 64) * 96] : [n, (k / 64) * 12]
            let packed = Self.packSymQ6Kernel(
                [w], template: [("K", k), ("N", n), ("TILED", tiled)],
                grid: (tgs * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [wShape, [n, k / 64]], outputDTypes: [.uint32, .float16])
            return QuantizedLinearWeights(
                weight: packed[0], scales: packed[1], biases: packed[1],
                outFeatures: n, inFeatures: k, bits: 6, fastKind: tiled ? 7 : 6)
        }
        if Self.fusedKernelsEnabled, bits == 5, n % 8 == 0 {
            let totalG = n * (k / 64)
            let tgs = (totalG + 3) / 4
            let wShape = tiled ? [n / 8, (k / 64) * 80] : [n, (k / 64) * 10]
            let packed = Self.packSymQ5Kernel(
                [w], template: [("K", k), ("N", n), ("TILED", tiled)],
                grid: (tgs * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [wShape, [n, k / 64]], outputDTypes: [.uint32, .float16])
            return QuantizedLinearWeights(
                weight: packed[0], scales: packed[1], biases: packed[1],
                outFeatures: n, inFeatures: k, bits: 5, fastKind: tiled ? 11 : 5)
        }
        guard bits == 4 || bits == 6 || bits == 8 else { return nil }
        let (wq, scales, biases) = MLX.quantized(w, groupSize: 64, bits: bits, mode: .affine)
        guard let biases else { return nil }
        return QuantizedLinearWeights(
            weight: wq, scales: scales, biases: biases,
            outFeatures: n, inFeatures: k, bits: bits, fastKind: 0)
    }

    /// Weights derived from loaded parameters. Call after every weight update.
    public func prepareDerivedWeights() {
        seedTable = nil
        rowExactSeedTable = nil
        shortlistTouchWeights = nil
        let c = configuration
        let r = c.markovRank
        let alpha = softmax(fuseWeight.asType(.float32), axis: -1)
        fuseAlpha = alpha
        fuseAlphaRows = (0 ..< (c.numHiddenLayers + 1)).map { alpha[$0] }
        let exponents =
            MLXArray(stride(from: 0, to: c.headDim, by: 2).map { Float($0) })
            / Float(c.headDim)
        ropeFrequencies = pow(MLXArray(c.ropeTheta), exponents)
        let rawRnnW = markovHead.rnnProjection.weight
        rnnBias = markovHead.rnnProjection.bias!.asType(.float32)
        var toEval: [MLXArray] = [alpha, ropeFrequencies!, rnnBias!] + fuseAlphaRows
        if rawRnnW.dtype == .bfloat16 {
            let s = contiguous(rawRnnW[0..., 0 ..< (2 * r)])
            let ctx = contiguous(rawRnnW[0..., (2 * r)...])
            rnnStateWeightBF16 = s
            rnnContextWeightBF16 = ctx
            rnnStateWeight = nil
            rnnContextWeight = nil
            rnnRowWeight = nil
            rnnFeatWeight = nil
            toEval += [s, ctx]
            if Self.fusedKernelsEnabled, Self.dsparkContextBits == 6 || Self.dsparkContextBits == 8,
                Self.dsparkAttnBits == 8 || Self.dsparkAttnBits == 6,
                dtype == .bfloat16, c.hiddenSize >= 512, c.hiddenSize % 64 == 0, (3 * r) % 8 == 0,
                let q = Self.quantizeWeight(ctx, bits: Self.dsparkContextBits)
            {
                rnnContextQ8 = q
                toEval += [q.weight, q.scales]
            } else {
                rnnContextQ8 = nil
            }
            if Self.fusedKernelsEnabled, Self.gruQ8Enabled,
                dtype == .bfloat16, c.hiddenSize >= 512, r == 256,
                let q = Self.quantizeWeight(s, bits: 8)
            {
                rnnStateQ8 = q
                toEval += [q.weight, q.scales]
            } else {
                rnnStateQ8 = nil
            }
        } else {
            let w = rawRnnW.asType(.float32)
            let s = contiguous(w[0..., 0 ..< (2 * r)].transposed())
            let ctx = w[0..., (2 * r)...].transposed()
            let rw = ctx[0 ..< c.hiddenSize, 0...]
            let fw = ctx[c.hiddenSize..., 0...]
            rnnStateWeight = s
            rnnContextWeight = ctx
            rnnRowWeight = rw
            rnnFeatWeight = fw
            rnnStateWeightBF16 = nil
            rnnContextWeightBF16 = nil
            rnnContextQ8 = nil
            rnnStateQ8 = nil
            toEval += [s, ctx, rw, fw]
        }

        // In-memory on-load quantization of the DSpark drafter weights (explicitly permitted by
        // contract §4.4; leaves mtp.safetensors untouched on disk). Engaged only for full-size
        // bf16 models (hidden >= 512, intermediate >= 512) so tiny oracle unit tests keep exact bf16.
        if dtype == .bfloat16, c.hiddenSize >= 512, c.hiddenSize % 64 == 0,
            c.intermediateSize >= 512, c.intermediateSize % 64 == 0,
            Self.dsparkBits != 16 || Self.dsparkDeepMlpBits != 16 || Self.dsparkGateUpBits != nil
                || Self.dsparkAttnBits != 16
        {
            let attnBits = Self.dsparkAttnBits
            var built: [DerivedLayerWeights] = []
            built.reserveCapacity(c.numHiddenLayers)
            var kvCtxBF16List: [MLXArray] = []
            kvCtxBF16List.reserveCapacity(c.numHiddenLayers)
            for (index, layer) in layers.enumerated() {
                let attn = layer.attention
                let isLast = (index == layers.count - 1)
                let mlpBits = (index == 0) ? Self.dsparkBits : Self.dsparkDeepMlpBits
                let guBits = Self.dsparkGateUpBits ?? mlpBits
                let qkvW = concatenated(
                    [attn.qProj.weight, attn.kProj.weight, attn.vProj.weight], axis: 0)
                let qkvQ = Self.quantizeWeight(qkvW, bits: attnBits, tiled: true)
                let qOnlyQ: QuantizedLinearWeights? = nil
                let kvOnlyQ: QuantizedLinearWeights? = nil
                let oQ = Self.quantizeWeight(attn.oProj.weight, bits: attnBits, tiled: !isLast)
                let kvCtxW = concatenated(
                    [attn.kProjContext.weight, attn.vProjContext.weight], axis: 0)
                kvCtxBF16List.append(kvCtxW)
                let kvCtxQ = Self.quantizeWeight(kvCtxW, bits: attnBits, tiled: true)
                // Interleave [gate[0], up[0], gate[1], up[1], ...] for single-pass fused SwiGLU.
                // Pre-tile all M=8 projections (`qkv`, `o` L0/L1, `gateUp` L0/L1, `down` L0..L1, `kvContext` L0..L2)
                // for 100% coalesced 256B MMA bursts; keep L2 `o`, `gateUp`, and (when Q5_OPT>0) `down` row-major for fast M<=4 GEMV.
                let guW = stacked([layer.mlp.gateProj.weight, layer.mlp.upProj.weight], axis: 1)
                    .reshaped(2 * c.intermediateSize, c.hiddenSize)
                let useNaxQ4 =
                    Self.dsparkNaxMlpActive && !isLast && guBits == 4
                    && (2 * c.intermediateSize) % 32 == 0
                let useNaxQ5 =
                    Self.dsparkNaxMlpActive && !isLast && mlpBits == 5 && c.hiddenSize % 32 == 0
                let guQ = Self.quantizeWeight(guW, bits: guBits, tiled: !isLast, nax: useNaxQ4)
                let downQ = Self.quantizeWeight(
                    layer.mlp.downProj.weight, bits: mlpBits, tiled: !isLast, nax: useNaxQ5)
                for q in [qkvQ, qOnlyQ, kvOnlyQ, oQ, guQ, downQ, kvCtxQ].compactMap({ $0 }) {
                    toEval += [q.weight, q.scales, q.biases]
                }
                built.append(
                    DerivedLayerWeights(
                        qkv: qkvQ, q: qOnlyQ, kv: kvOnlyQ, o: oQ, gateUp: guQ, down: downQ,
                        kvContext: kvCtxQ))
            }
            derivedLayers = built
            if c.numHiddenLayers == 3, built.count == 3,
                let kv0 = built[0].kvContext, let kv1 = built[1].kvContext,
                let kv2 = built[2].kvContext,
                kv0.fastKind == 9 || kv0.fastKind == 7 || kv0.fastKind == 6,
                kv1.fastKind == kv0.fastKind, kv2.fastKind == kv0.fastKind,
                layers.allSatisfy({
                    $0.featureNorm.weight.dtype == .bfloat16
                        && $0.attention.kNormContext.weight.dtype == .bfloat16
                }),
                markovHead.featureNorm.weight.dtype == .bfloat16
            {
                let kw = stacked([kv0.weight, kv1.weight, kv2.weight], axis: 0)
                let ks = stacked([kv0.scales, kv1.scales, kv2.scales], axis: 0)
                let kb = stacked(kvCtxBF16List, axis: 0)
                let fn = stacked(
                    [
                        layers[0].featureNorm.weight, layers[1].featureNorm.weight,
                        layers[2].featureNorm.weight, markovHead.featureNorm.weight,
                    ], axis: 0)
                let kn = stacked(
                    [
                        layers[0].attention.kNormContext.weight,
                        layers[1].attention.kNormContext.weight,
                        layers[2].attention.kNormContext.weight,
                    ], axis: 0)
                kvCtxAllWeight = kw
                kvCtxAllScales = ks
                kvCtxAllBF16 = kb
                kvCtxAllKind = kv0.fastKind
                featureNormAll = fn
                kNormCtxAll = kn
                toEval += [kw, ks, kb, fn, kn]
            } else {
                kvCtxAllWeight = nil
                kvCtxAllScales = nil
                kvCtxAllBF16 = nil
                kvCtxAllKind = 0
                featureNormAll = nil
                kNormCtxAll = nil
            }
        } else {
            derivedLayers = []
            kvCtxAllWeight = nil
            kvCtxAllScales = nil
            kvCtxAllBF16 = nil
            kvCtxAllKind = 0
            featureNormAll = nil
            kNormCtxAll = nil
        }
        eval(toEval)
    }

    /// Folds `hidden_out` into the unembedding in fp32 chunks (the reference
    /// folds in fp64; both round once to bf16), and builds in-memory Q4/Q8 `foldWeight`
    /// for the fused Markov argmax kernel when eligible.
    public func foldHead(unembedding: MLXArray, chunk: Int = 16384) -> Inkling2DSparkFoldedHead {
        let projection = markovHead.hiddenOut.weight.asType(.float32)
        let bias = markovHead.hiddenOut.bias!.asType(.float32)
        var weights: [MLXArray] = []
        var biases: [MLXArray] = []
        let rows = unembedding.dim(0)
        for start in stride(from: 0, to: rows, by: chunk) {
            let head = unembedding[start ..< min(start + chunk, rows)].asType(.float32)
            let w = matmul(head, projection).asType(unembedding.dtype)
            let b = matmul(head, bias).asType(unembedding.dtype)
            eval(w, b)
            weights.append(w)
            biases.append(b)
        }
        let foldWeight = concatenated(weights, axis: 0)
        let foldBias = concatenated(biases, axis: 0)
        eval(foldWeight, foldBias)
        let bits = Self.dsparkFoldBits == 2 ? 4 : Self.dsparkFoldBits
        if unembedding.dtype == .bfloat16, configuration.markovRank >= 64,
            configuration.markovRank % 64 == 0, bits == 4 || bits == 8
        {
            let (wq, scales, qBiases) = MLX.quantized(
                foldWeight, groupSize: 64, bits: bits, mode: .affine)
            if let qBiases {
                eval(wq, scales, qBiases)
                return Inkling2DSparkFoldedHead(
                    unembedding: unembedding, foldWeight: foldWeight, foldBias: foldBias,
                    foldWeightQ: wq, foldScalesQ: scales, foldBiasesQ: qBiases, foldBits: bits)
            }
        }
        return Inkling2DSparkFoldedHead(
            unembedding: unembedding, foldWeight: foldWeight, foldBias: foldBias)
    }

    /// Builds fast 1-thread-per-row SWAR packed shortlist `foldWeight` (`SymQ2` or `SymQ4`) on `head`.
    func prepareShortlistFold(_ head: inout Inkling2DSparkFoldedHead) {
        guard Self.fusedKernelsEnabled, Inkling2CertifiedHead.dsparkVQActive,
            configuration.markovRank == 256,
            let shortlist = head.shortlist, shortlist.count >= 8192,
            head.foldWeight.dtype == .bfloat16,
            Self.dsparkFoldBits == 2 || Self.dsparkFoldBits == 4
        else { return }
        let bits = Self.dsparkFoldBits
        let v = shortlist.count
        let blks = (v + 31) / 32
        let listed = take(head.foldWeight, shortlist.rows, axis: 0)
        let wUints = blks * (bits == 2 ? 4 : 8) * 32 * 4
        let packed = Self.packFold1TPRKernel(
            [listed], template: [("V", v), ("BITS", bits)],
            grid: (blks * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[wUints], [blks * 32, 4]], outputDTypes: [.uint32, .float16])
        eval(packed[0], packed[1])
        head.shortlistFoldW = packed[0]
        head.shortlistFoldScales = packed[1]
        head.shortlistFoldBits = bits
        head.shortlistFoldCount = v
    }

    // MARK: Quantized linear helper

    private static func preparedAffQ4(
        _ packed: MLXArray, _ sums: MLXArray, _ q: QuantizedLinearWeights,
        rows: Int, splitK: Int, outputGroups: Int, siluMul: Bool
    ) -> MLXArray {
        precondition(!(siluMul && splitK > 1), "affQ4GemmPrepared SILU_MUL requires SK == 1")
        let k = q.inFeatures
        let n = q.outFeatures
        let threads = 32 * splitK * outputGroups
        let groups = (n + 8 * outputGroups - 1) / (8 * outputGroups)
        let flags = (outputGroups << 6) | (splitK << 2) | (siluMul ? 2 : 0) | 1
        return runCached(123, rows, k, n, flags, [packed, sums, q.weight, q.scales]) {
            affQ4GemmPreparedKernel.prepare(
                template: [
                    ("K", k), ("N", n), ("NSG", outputGroups), ("SK", splitK),
                    ("SILU_MUL", siluMul), ("M_VAL", rows),
                ],
                grid: (groups * threads, (rows + 7) / 8, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[rows, siluMul ? n / 2 : n]], outputDTypes: [.bfloat16])
        }[0]
    }

    private func quantizedLinear(
        _ x: MLXArray, _ q: QuantizedLinearWeights, siluMul: Bool = false, slcDep: MLXArray? = nil
    ) -> MLXArray {
        let shape = x.shape
        let k = q.inFeatures
        let m = shape.dropLast().reduce(1, *)
        let rawFlat = x.reshaped(m, k)
        // Custom-packed DSpark kernels expect bfloat16 activations; convert non-bf16 inputs
        // instead of falling through to MLX's `.affine` `quantizedMM` (layout-incompatible).
        let flat =
            (q.fastKind != 0 && rawFlat.dtype != .bfloat16)
            ? rawFlat.asType(.bfloat16) : rawFlat
        let outCols = siluMul ? q.outFeatures / 2 : q.outFeatures
        let outFlat: MLXArray
        if q.fastKind == 13 || q.fastKind == 15 {
            let xDep = slcDep.map { depends(input: flat, dependencies: [$0]) } ?? flat
            let rem = m % 8
            let mPad = rem == 0 ? m : m + (8 - rem)
            let xIn =
                rem == 0
                ? xDep
                : concatenated([xDep, MLXArray.zeros([8 - rem, k], dtype: .bfloat16)], axis: 0)
            let mTiles = mPad / 8
            let paddedOut: MLXArray
            if q.fastKind == 13 {
                let sg = 2
                let n32 = q.outFeatures / 32
                let blks = (n32 + sg - 1) / sg
                let threads = sg * 32
                let flags = (sg << 2) | (siluMul ? 1 : 0)
                paddedOut =
                    Self.runCached(401, mPad, k, q.outFeatures, flags, [xIn, q.weight, q.scales]) {
                        Self.naxAffQ4GemmKernel.prepare(
                            template: [
                                ("K", k), ("N", q.outFeatures), ("SG", sg), ("SILU_MUL", siluMul),
                            ],
                            grid: (blks * threads, mTiles, 1), threadGroup: (threads, 1, 1),
                            outputShapes: [[mPad, outCols]], outputDTypes: [.bfloat16])
                    }[0]
            } else {
                let sk = k >= 4096 ? 4 : (k >= 2048 ? 2 : 1)
                let blks = q.outFeatures / 32
                let threads = sk * 32
                paddedOut =
                    Self.runCached(402, mPad, k, q.outFeatures, sk, [xIn, q.weight, q.scales]) {
                        Self.naxSymQ5GemmKernel.prepare(
                            template: [("K", k), ("N", q.outFeatures), ("SK", sk)],
                            grid: (blks * threads, mTiles, 1), threadGroup: (threads, 1, 1),
                            outputShapes: [[mPad, outCols]], outputDTypes: [.bfloat16])
                    }[0]
            }
            outFlat = rem == 0 ? paddedOut : paddedOut[0 ..< m, 0...]
        } else if q.fastKind == 3 || q.fastKind == 4 {
            let tiled = (q.fastKind == 3)
            if !tiled {
                let tgs = (q.outFeatures + 7) / 8
                var parts: [MLXArray] = []
                var row = 0
                while row < m {
                    let chunk = min(4, m - row)
                    let sub = (row == 0 && chunk == m) ? flat : flat[row ..< (row + chunk), 0...]
                    let flags = (chunk << 1) | (siluMul ? 1 : 0)
                    let dep = row == 0 ? slcDep : nil
                    let inputs = [sub, q.weight, q.scales] + (dep.map { [$0] } ?? [])
                    parts.append(
                        Self.runCached(
                            15, chunk, k, q.outFeatures, flags | (dep == nil ? 0 : 1 << 16), inputs
                        ) {
                            let kernel =
                                dep == nil ? Self.affQ4GemvKernel : Self.affQ4GemvTouchKernel
                            return kernel.prepare(
                                template: [
                                    ("K", k), ("N", q.outFeatures), ("M_CONST", chunk),
                                    ("SILU_MUL", siluMul),
                                ],
                                grid: (tgs * 128, 1, 1), threadGroup: (128, 1, 1),
                                outputShapes: [[chunk, outCols]], outputDTypes: [.bfloat16])
                        }[0])
                    row += chunk
                }
                outFlat = parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
            } else {
                let sk: Int
                let nsg: Int
                if siluMul || q.outFeatures >= 8192 || m >= 32 {
                    sk = 1
                    nsg = 1
                } else if q.outFeatures >= 4096 {
                    sk = 2
                    nsg = 2
                } else if k >= 4096 {
                    sk = 8
                    nsg = 1
                } else {
                    sk = k >= 2048 ? 4 : 2
                    nsg = 1
                }
                let groups = (q.outFeatures + 8 * nsg - 1) / (8 * nsg)
                let threads = 32 * sk * nsg
                let mTiles = (m + 7) / 8
                let flags = (nsg << 6) | (sk << 2) | (siluMul ? 2 : 0) | 1
                precondition(!(siluMul && sk > 1), "affQ4Gemm SILU_MUL requires SK == 1")
                let flatDep = slcDep.map { depends(input: flat, dependencies: [$0]) } ?? flat
                if Self.prepAffQ4Enabled, q.outFeatures >= 4096, m <= 32, k % 64 == 0 {
                    let ng = k / 64
                    let prepGroups = (ng + 3) / 4
                    let prep = Self.runCached(122, m, k, mTiles, 0, [flatDep]) {
                        Self.prepareAffQ4InputKernel.prepare(
                            template: [("K", k)],
                            grid: (prepGroups * 128, mTiles, 1), threadGroup: (128, 1, 1),
                            outputShapes: [[mTiles * ng * 512], [mTiles * ng * 8]],
                            outputDTypes: [.float16, .float16])
                    }
                    outFlat = Self.preparedAffQ4(
                        prep[0], prep[1], q, rows: m, splitK: sk, outputGroups: nsg,
                        siluMul: siluMul)
                } else {
                    outFlat =
                        Self.runCached(
                            16, m, k, q.outFeatures, flags, [flatDep, q.weight, q.scales]
                        ) {
                            Self.affQ4GemmKernel.prepare(
                                template: [
                                    ("K", k), ("N", q.outFeatures), ("NSG", nsg), ("SK", sk),
                                    ("SILU_MUL", siluMul), ("TILED", true),
                                ],
                                grid: (groups * threads, mTiles, 1), threadGroup: (threads, 1, 1),
                                outputShapes: [[m, outCols]], outputDTypes: [.bfloat16])
                        }[0]
                }
            }
        } else if q.fastKind == 5 || q.fastKind == 11 {
            if q.fastKind == 5 {
                let flatDep = slcDep.map { depends(input: flat, dependencies: [$0]) } ?? flat
                let tgs = (q.outFeatures + 7) / 8
                var parts: [MLXArray] = []
                var row = 0
                while row < m {
                    let chunk = min(4, m - row)
                    let sub =
                        (row == 0 && chunk == m) ? flatDep : flatDep[row ..< (row + chunk), 0...]
                    let flags = (chunk << 1) | (siluMul ? 1 : 0)
                    parts.append(
                        Self.runCached(
                            28, chunk, k, q.outFeatures, flags, [sub, q.weight, q.scales]
                        ) {
                            Self.symQ5GemvKernel.prepare(
                                template: [
                                    ("K", k), ("N", q.outFeatures), ("M_CONST", chunk),
                                    ("SILU_MUL", siluMul),
                                ],
                                grid: (tgs * 128, 1, 1), threadGroup: (128, 1, 1),
                                outputShapes: [[chunk, outCols]], outputDTypes: [.bfloat16])
                        }[0])
                    row += chunk
                }
                outFlat = parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
            } else {
                let sk: Int
                let nsg: Int
                if siluMul || q.outFeatures >= 8192 || m >= 32 {
                    sk = 1
                    nsg = (Self.dsparkGemmNSG1 && m < 32) ? 1 : 8
                } else if q.outFeatures >= 4096 {
                    sk = 2
                    nsg = 2
                } else if k >= 4096 {
                    sk = 4
                    nsg = 1
                } else {
                    sk = k >= 2048 ? 4 : 2
                    nsg = 1
                }
                precondition(!(siluMul && sk > 1), "symQ5Gemm SILU_MUL requires SK == 1")
                let groups = (q.outFeatures + 8 * nsg - 1) / (8 * nsg)
                let threads = 32 * sk * nsg
                let mTiles = (m + 7) / 8
                let flags = (nsg << 6) | (sk << 2) | (siluMul ? 2 : 0)
                let hasTouch = slcDep != nil
                var q5Args = [flat, q.weight, q.scales]
                if let slcDep { q5Args.append(slcDep) }
                outFlat =
                    Self.runCached(hasTouch ? 229 : 29, m, k, q.outFeatures, flags, q5Args) {
                        (hasTouch ? Self.symQ5GemmTouchKernel : Self.symQ5GemmKernel).prepare(
                            template: [
                                ("K", k), ("N", q.outFeatures), ("NSG", nsg), ("SK", sk),
                                ("SILU_MUL", siluMul), ("BATCHED", false),
                            ],
                            grid: (groups * threads, mTiles, 1), threadGroup: (threads, 1, 1),
                            outputShapes: [[m, outCols]], outputDTypes: [.bfloat16])
                    }[0]
            }
        } else if q.fastKind == 6 || q.fastKind == 7 {
            if q.fastKind == 6 {
                let flatDep = slcDep.map { depends(input: flat, dependencies: [$0]) } ?? flat
                let tgs = (q.outFeatures + 7) / 8
                var parts: [MLXArray] = []
                var row = 0
                while row < m {
                    let chunk = min(4, m - row)
                    let sub =
                        (row == 0 && chunk == m) ? flatDep : flatDep[row ..< (row + chunk), 0...]
                    let flags = (chunk << 1) | (siluMul ? 1 : 0)
                    parts.append(
                        Self.runCached(
                            25, chunk, k, q.outFeatures, flags, [sub, q.weight, q.scales]
                        ) {
                            Self.symQ6GemvKernel.prepare(
                                template: [
                                    ("K", k), ("N", q.outFeatures), ("M_CONST", chunk),
                                    ("SILU_MUL", siluMul), ("BATCHED", false),
                                ],
                                grid: (tgs * 128, 1, 1), threadGroup: (128, 1, 1),
                                outputShapes: [[chunk, outCols]], outputDTypes: [.bfloat16])
                        }[0])
                    row += chunk
                }
                outFlat = parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
            } else {
                let sk: Int
                let nsg: Int
                if siluMul || q.outFeatures >= 8192 || m >= 32 {
                    sk = 1
                    nsg = (Self.dsparkGemmNSG1 && m < 32) ? 1 : 8
                } else if q.outFeatures >= 4096 {
                    sk = 2
                    nsg = 2
                } else if k >= 4096 {
                    sk = 8
                    nsg = 1
                } else {
                    sk = k >= 2048 ? 4 : 2
                    nsg = 1
                }
                precondition(!(siluMul && sk > 1), "symQ6Gemm SILU_MUL requires SK == 1")
                let groups = (q.outFeatures + 8 * nsg - 1) / (8 * nsg)
                let threads = 32 * sk * nsg
                let mTiles = (m + 7) / 8
                let flags = (nsg << 6) | (sk << 2) | (siluMul ? 2 : 0)
                let inputs = [flat, q.weight, q.scales] + (slcDep.map { [$0] } ?? [])
                outFlat =
                    Self.runCached(
                        26, m, k, q.outFeatures, flags | (slcDep == nil ? 0 : 1 << 16), inputs
                    ) {
                        let kernel =
                            slcDep == nil ? Self.symQ6GemmKernel : Self.symQ6GemmTouchKernel
                        return kernel.prepare(
                            template: [
                                ("K", k), ("N", q.outFeatures), ("NSG", nsg), ("SK", sk),
                                ("SILU_MUL", siluMul), ("BATCHED", false),
                            ],
                            grid: (groups * threads, mTiles, 1), threadGroup: (threads, 1, 1),
                            outputShapes: [[m, outCols]], outputDTypes: [.bfloat16])
                    }[0]
            }
        } else if q.fastKind >= 8 {
            let flatDep = slcDep.map { depends(input: flat, dependencies: [$0]) } ?? flat
            let tiled = (q.fastKind == 9)
            if !tiled, m >= 1, m <= 4 {
                let tgs = (q.outFeatures + 7) / 8
                let flags = (m << 1) | (siluMul ? 1 : 0)
                outFlat =
                    Self.runCached(17, m, k, q.outFeatures, flags, [flatDep, q.weight, q.scales]) {
                        Self.symQ8GemvKernel.prepare(
                            template: [
                                ("K", k), ("N", q.outFeatures), ("M_CONST", m),
                                ("SILU_MUL", siluMul),
                                ("BATCHED", false),
                            ],
                            grid: (tgs * 128, 1, 1), threadGroup: (128, 1, 1),
                            outputShapes: [[m, outCols]], outputDTypes: [.bfloat16])
                    }[0]
            } else {
                let sk: Int
                let nsg: Int
                if siluMul || q.outFeatures >= 8192 || m >= 32 {
                    sk = 1
                    nsg = 4
                } else if q.outFeatures >= 4096 {
                    sk = 2
                    nsg = 2
                } else if k >= 4096 {
                    sk = 8
                    nsg = 1
                } else {
                    sk = k >= 2048 ? 4 : 2
                    nsg = 1
                }
                precondition(!(siluMul && sk > 1), "symQ8Gemm SILU_MUL requires SK == 1")
                let groups = (q.outFeatures + 8 * nsg - 1) / (8 * nsg)
                let threads = 32 * sk * nsg
                let mTiles = (m + 7) / 8
                let flags = (nsg << 6) | (sk << 2) | (siluMul ? 2 : 0) | (tiled ? 1 : 0)
                outFlat =
                    Self.runCached(18, m, k, q.outFeatures, flags, [flatDep, q.weight, q.scales]) {
                        Self.symQ8GemmKernel.prepare(
                            template: [
                                ("K", k), ("N", q.outFeatures), ("NSG", nsg), ("SK", sk),
                                ("SILU_MUL", siluMul), ("TILED", tiled), ("BATCHED", false),
                            ],
                            grid: (groups * threads, mTiles, 1), threadGroup: (threads, 1, 1),
                            outputShapes: [[m, outCols]], outputDTypes: [.bfloat16])
                    }[0]
            }
        } else {
            precondition(
                q.fastKind == 0,
                "quantizedLinear fallback requires MLX affine weights (fastKind == 0, got \(q.fastKind))"
            )
            let flatDep = slcDep.map { depends(input: flat, dependencies: [$0]) } ?? flat
            let mm = quantizedMM(
                flatDep, q.weight, scales: q.scales, biases: q.biases,
                transpose: true, groupSize: 64, bits: q.bits, mode: .affine)
            if siluMul {
                let gu = mm.reshaped(m, outCols, 2)
                let g = gu[0..., 0..., 0 ..< 1].squeezed(axis: 2).asType(.float32)
                let u = gu[0..., 0..., 1 ..< 2].squeezed(axis: 2).asType(.float32)
                outFlat = (g / (1 + exp(-g)) * u).asType(rawFlat.dtype)
            } else {
                outFlat = mm
            }
        }
        let typed = outFlat.dtype == rawFlat.dtype ? outFlat : outFlat.asType(rawFlat.dtype)
        return typed.reshaped(Array(shape.dropLast()) + [outCols])
    }

    // MARK: Features

    /// RMSNorm of the `fuse_alpha[row]`-weighted sum of the captured target
    /// features. `features` is [N, featureCount * hidden]; returns [N, hidden].
    func mixFeatures(_ features: MLXArray, row: Int, weight: MLXArray) -> MLXArray {
        let c = configuration
        let n = features.dim(0)
        if Self.fusedKernelsEnabled, features.dtype == .bfloat16, weight.dtype == .bfloat16,
            dtype == .bfloat16, c.hiddenSize % 8 == 0, c.hiddenSize <= 4096,
            row < fuseAlphaRows.count, n > 0
        {
            let eb = Int(eps.bitPattern)
            return Self.runCached(
                4, n, c.featureCount, c.hiddenSize, eb, [features, fuseAlphaRows[row], weight]
            ) {
                Self.mixFeaturesKernel.prepare(
                    template: [("F", c.featureCount), ("D", c.hiddenSize), ("EPS_BITS", eb)],
                    grid: (n * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[n, c.hiddenSize]], outputDTypes: [.bfloat16])
            }[0]
        }
        let taps = features.reshaped(n, c.featureCount, c.hiddenSize).asType(.float32)
        let alpha = fuseAlpha![row]
        var mixed = taps[0..., 0, 0...] * alpha[0]
        for tap in 1 ..< c.featureCount {
            mixed = mixed + taps[0..., tap, 0...] * alpha[tap]
        }
        return inkling2DSparkRMS(mixed, weight, eps: eps).asType(dtype)
    }

    func rope(_ x: MLXArray, offset: Int) -> MLXArray {
        MLXFast.RoPE(
            x.asType(.float32), dimensions: configuration.headDim, traditional: false,
            base: nil, scale: 1, offset: offset, freqs: ropeFrequencies!
        ).asType(dtype)
    }

    func rope(_ x: MLXArray, offsets: MLXArray) -> MLXArray {
        MLXFast.RoPE(
            x.asType(.float32), dimensions: configuration.headDim, traditional: false,
            base: nil, scale: 1, offset: offsets, freqs: ropeFrequencies!
        ).asType(dtype)
    }

    /// Context K/V of draft layer `layer` for `features` [N, featureCount *
    /// hidden] at positions `start ..< start + N`: [1, kvHeads, N, headDim].
    public func contextKV(layer index: Int, features: MLXArray, start: Int) -> (
        keys: MLXArray, values: MLXArray
    ) {
        let c = configuration
        let layer = layers[index]
        let n = features.dim(0)
        let context = mixFeatures(features, row: index, weight: layer.featureNorm.weight)
        if index < derivedLayers.count, let kvCtxQ = derivedLayers[index].kvContext {
            let kv = quantizedLinear(context, kvCtxQ)
            if Self.fusedKernelsEnabled, kv.dtype == .bfloat16,
                layer.attention.kNormContext.weight.dtype == .bfloat16,
                c.headDim % 64 == 0, c.headDim <= 256
            {
                let half = c.headDim / 2
                let totalHeads = 2 * c.numKeyValueHeads
                let eb = Int(eps.bitPattern)
                let out = Self.runCached(
                    6, n, c.numKeyValueHeads, c.headDim, eb,
                    [
                        kv, layer.attention.kNormContext.weight, ropeFrequencies!,
                        MLXArray([Int32(start)]),
                    ]
                ) {
                    Self.ctxKVNormRoPEKernel.prepare(
                        template: [
                            ("KVH", c.numKeyValueHeads), ("HD", c.headDim), ("EPS_BITS", eb),
                        ],
                        grid: (n * totalHeads * half, 1, 1), threadGroup: (half, 1, 1),
                        outputShapes: [
                            [1, c.numKeyValueHeads, n, c.headDim],
                            [1, c.numKeyValueHeads, n, c.headDim],
                        ],
                        outputDTypes: [.bfloat16, .bfloat16])
                }
                return (out[0], out[1])
            }
            let kvWidth = c.numKeyValueHeads * c.headDim
            var keys = kv[0..., 0 ..< kvWidth].reshaped(1, n, c.numKeyValueHeads, c.headDim)
            let values = kv[0..., kvWidth...].reshaped(1, n, c.numKeyValueHeads, c.headDim)
                .transposed(0, 2, 1, 3)
            keys = inkling2DSparkRMS(keys, layer.attention.kNormContext.weight, eps: eps)
                .asType(dtype).transposed(0, 2, 1, 3)
            return (rope(keys, offset: start), values)
        }
        var keys = layer.attention.kProjContext(context)
            .reshaped(1, n, c.numKeyValueHeads, c.headDim)
        let values = layer.attention.vProjContext(context)
            .reshaped(1, n, c.numKeyValueHeads, c.headDim).transposed(0, 2, 1, 3)
        keys = inkling2DSparkRMS(keys, layer.attention.kNormContext.weight, eps: eps)
            .asType(dtype).transposed(0, 2, 1, 3)
        return (rope(keys, offset: start), values)
    }

    // MARK: Block

    func initBlockNorm(anchors: MLXArray) -> (h: MLXArray, residual: MLXArray) {
        let c = configuration
        let (batch, block) = (anchors.dim(0), c.blockSize)
        let anc = anchors.dtype == dtype ? anchors : anchors.asType(dtype)
        let nw = layers[0].inputNorm.weight
        if Self.fusedKernelsEnabled, dtype == .bfloat16, anc.dtype == .bfloat16,
            maskEmbedding.dtype == .bfloat16, nw.dtype == .bfloat16, c.hiddenSize % 8 == 0,
            c.hiddenSize <= 4096
        {
            let eb = Int(eps.bitPattern)
            let out = Self.runCached(
                3, batch, block, c.hiddenSize, eb,
                [anc.reshaped(batch, c.hiddenSize), maskEmbedding, nw]
            ) {
                Self.initBlockNormKernel.prepare(
                    template: [("D", c.hiddenSize), ("BLOCK", block), ("EPS_BITS", eb)],
                    grid: (batch * block * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[batch, block, c.hiddenSize], [batch, block, c.hiddenSize]],
                    outputDTypes: [.bfloat16, .bfloat16])
            }
            return (out[0], out[1])
        }
        let masks = broadcast(
            maskEmbedding.reshaped(1, 1, c.hiddenSize), to: [batch, block - 1, c.hiddenSize])
        let residual = concatenated([anc.reshaped(batch, 1, c.hiddenSize), masks], axis: 1)
        return (inkling2DSparkRMS(residual, nw, eps: eps).asType(dtype), residual)
    }

    private func addNorm(
        _ x: MLXArray, _ residual: MLXArray, _ weight: MLXArray, writeSum: Bool = true
    ) -> (MLXArray, MLXArray) {
        let c = configuration
        if Self.fusedKernelsEnabled, x.dtype == .bfloat16, residual.dtype == .bfloat16,
            weight.dtype == .bfloat16, dtype == .bfloat16, c.hiddenSize % 8 == 0,
            c.hiddenSize <= 4096
        {
            let shape = x.shape
            let rows = shape.dropLast().reduce(1, *)
            let eb = Int(eps.bitPattern)
            let out = Self.runCached(
                2, rows, c.hiddenSize, eb, writeSum ? 1 : 0,
                [
                    x.reshaped(rows, c.hiddenSize), residual.reshaped(rows, c.hiddenSize), weight,
                ]
            ) {
                Self.addNormKernel.prepare(
                    template: [("D", c.hiddenSize), ("EPS_BITS", eb), ("WRITE_SUM", writeSum)],
                    grid: (rows * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[rows, c.hiddenSize], writeSum ? [rows, c.hiddenSize] : [1]],
                    outputDTypes: [.bfloat16, .bfloat16])
            }
            return (out[0].reshaped(shape), writeSum ? out[1].reshaped(shape) : out[1])
        }
        let sum = residual.asType(.float32) + x.asType(.float32)
        return (inkling2DSparkRMS(sum, weight, eps: eps).asType(dtype), sum.asType(dtype))
    }

    private func finishQKV(
        _ qRaw: MLXArray, _ kRaw: MLXArray, _ vRaw: MLXArray, attention: Inkling2DSparkAttention,
        qOffset: Int, positions: [Int], offsets: MLXArray, useDeviceOffsets: Bool = false
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray) {
        let batch = qRaw.dim(0)
        var q = inkling2DSparkRMS(qRaw, attention.qNorm.weight, eps: eps).asType(dtype)
            .transposed(0, 2, 1, 3)
        var k = inkling2DSparkRMS(kRaw, attention.kNorm.weight, eps: eps).asType(dtype)
            .transposed(0, 2, 1, 3)
        let v = vRaw.transposed(0, 2, 1, 3)
        if batch == 1 && !useDeviceOffsets {
            q = rope(q, offset: positions[0] + qOffset)
            k = rope(k, offset: positions[0])
        } else {
            q = rope(q, offsets: qOffset == 0 ? offsets : offsets + Int32(qOffset))
            k = rope(k, offsets: offsets)
        }
        return (q, k, v)
    }

    private static let seedTableEnabledFromEnvironment = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_DSPARK_SEED_TABLE", default: false)
    @TaskLocal static var seedTableOverride: Bool? = nil
    private static var seedTableEnabled: Bool {
        seedTableOverride ?? seedTableEnabledFromEnvironment
    }
    private typealias SeedTable = (
        key: Inkling2BytesProjection.ActivationKey, rows: MLXArray,
        qDim: Int, kDim: Int, vDim: Int, residentBytes: Int
    )
    private var seedTable:
        (key: Inkling2BytesProjection.ActivationKey, rows: MLXArray, residentBytes: Int)?
    private var rowExactSeedTable: SeedTable?

    var isSeedTablePopulated: Bool { seedTable != nil || rowExactSeedTable != nil }
    var seedTableResidentBytes: Int {
        (seedTable?.residentBytes ?? 0) + (rowExactSeedTable?.residentBytes ?? 0)
    }

    func invalidateSeedTable() {
        seedTable = nil
        rowExactSeedTable = nil
    }

    /// Evict all derived/quantized weights and cached kernel launches so mutated parameters
    /// are never served stale and transient memory can be reclaimed.
    public func invalidateDerivedWeights() {
        invalidateSeedTable()
        fuseAlpha = nil
        fuseAlphaRows = []
        ropeFrequencies = nil
        rnnStateWeight = nil
        rnnStateWeightBF16 = nil
        rnnStateQ8 = nil
        rnnContextWeight = nil
        rnnContextWeightBF16 = nil
        rnnContextQ8 = nil
        rnnRowWeight = nil
        rnnFeatWeight = nil
        rnnBias = nil
        derivedLayers = []
        kvCtxAllWeight = nil
        kvCtxAllScales = nil
        kvCtxAllBF16 = nil
        kvCtxAllKind = 0
        featureNormAll = nil
        kNormCtxAll = nil
        shortlistTouchWeights = nil
        Self.launchCache.clear()
    }

    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateDerivedWeights()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    private func seedSources(
        _ ep: (weight: MLXArray, normWeight: MLXArray, eps: Float), _ q: QuantizedLinearWeights
    ) -> [MLXArray] {
        [ep.weight, ep.normWeight, maskEmbedding, layers[0].inputNorm.weight, q.weight, q.scales]
    }

    private func rowExactSeedSources(
        _ ep: (weight: MLXArray, normWeight: MLXArray, eps: Float)
    ) -> [MLXArray] {
        let attn = layers[0].attention
        return [
            ep.weight, ep.normWeight, maskEmbedding, layers[0].inputNorm.weight,
            attn.qProj.weight, attn.kProj.weight, attn.vProj.weight,
        ]
    }

    private func projectLayer0QKVRowExact(_ h: MLXArray) -> (q: MLXArray, k: MLXArray, v: MLXArray)
    {
        let attn = layers[0].attention
        let q =
            Inkling2Kernels.rowProduct(h, transposedWeight: attn.qProj.weight)
            ?? attn.qProj(h)
        let k =
            Inkling2Kernels.rowProduct(h, transposedWeight: attn.kProj.weight)
            ?? attn.kProj(h)
        let v =
            Inkling2Kernels.rowProduct(h, transposedWeight: attn.vProj.weight)
            ?? attn.vProj(h)
        return (q, k, v)
    }

    /// Precomputes Layer-0 seed + mask QKV projections `[V + 1, qDim + kDim + vDim]` in `dtype`
    /// (`2,058,496,000 B` / `1.917 GiB` at `V = 201,024, QKV = 5,120`, bf16).
    /// Opt-in via `DARKBLOOM_INKLING2_L0_PRECOMPUTE=1` (default OFF) on hosts with
    /// `physicalMemory >= 96 GiB`, verified bit-exact (`0-ULP`) on GPU against live
    /// `blockHidden` built from `normedEmbedding` (`target.dsparkNormedEmbedding`) before
    /// installation, and evicted on `invalidateSeedTable()`, `prepareDerivedWeights()`,
    /// `update(parameters:...)`, and `deinit`.
    public func prepareSeedTable(
        _ embed: (weight: MLXArray, normWeight: MLXArray, eps: Float)?,
        normedEmbedding: ((MLXArray) -> MLXArray)? = nil,
        chunk: Int = 16384
    ) {
        let c = configuration
        guard Inkling2Layer0Precompute.isActive(table: .seedTable),
            !layers.isEmpty, let ep = embed
        else { return }

        // Production fused symQ6 Layer-0 seed table (`V = 201024, H = 2304, QKV = 5120`).
        let prodV = 201024
        let prodH = 2304
        let prodN = 5120
        if Self.seedTableEnabled, seedTable == nil, canUseFusedSpec3,
            c.hiddenSize == prodH, c.blockSize == 8, c.headDim == 128,
            c.numAttentionHeads == 24, c.numKeyValueHeads == 8,
            ep.weight.shape == [prodV, prodH], ep.weight.dtype == .bfloat16,
            ep.normWeight.shape == [prodH],
            ep.normWeight.dtype == .bfloat16 || ep.normWeight.dtype == .float32,
            maskEmbedding.size == prodH, layers[0].inputNorm.weight.dtype == .bfloat16,
            layers[0].attention.qNorm.weight.dtype == .bfloat16,
            layers[0].attention.kNorm.weight.dtype == .bfloat16,
            let d = derivedLayers.first, d.q == nil, let q = d.qkv, q.fastKind == 7,
            q.inFeatures == prodH, q.outFeatures == prodN
        {
            let m = prodV + 8
            let totalBytes = m * prodN * 2
            guard
                Inkling2Layer0Precompute.hasDeviceHeadroom(
                    bytes: totalBytes, largestBuffer: totalBytes),
                let key = Inkling2BytesProjection.ActivationKey(
                    seedSources(ep, q), eps: [ep.eps, eps])
            else { return }
            let normed = Self.seedNormKernel(
                [ep.weight, ep.normWeight, maskEmbedding, layers[0].inputNorm.weight],
                template: [
                    ("D", prodH), ("EPS_BITS", Int(eps.bitPattern)),
                    ("EMB_EPS_BITS", Int(ep.eps.bitPattern)),
                    ("EMB_W_F32", ep.normWeight.dtype == .float32),
                    ("VOCAB_LIMIT", prodV),
                ],
                grid: (m * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[m, prodH], [m, prodH]], outputDTypes: [.bfloat16, .bfloat16])[0]
            let rows = Self.symQ6GemmKernel(
                [normed, q.weight, q.scales],
                template: [
                    ("K", prodH), ("N", prodN), ("NSG", 2), ("SK", 2),
                    ("SILU_MUL", false), ("BATCHED", false),
                ],
                grid: (prodN / 16 * 128, m / 8, 1), threadGroup: (128, 1, 1),
                outputShapes: [[m, prodN]], outputDTypes: [.bfloat16])[0].reshaped(1, m, prodN)
            eval(rows)
            for id in [0, 7, prodV - 1] {
                let inputs = MLXArray([Int32(id), 0, 0]).reshaped(1, 3)
                let buffers = (0 ..< 6).map { _ in
                    MLXArray.zeros([1, 8, 3, 128], dtype: .bfloat16)
                }
                let p = fusedSpecPreambleAndContextKV(
                    targets: inputs, drafts: MLXArray([Int32(1), 2]).reshaped(1, 2),
                    features: MLXArray.zeros([3, c.featureWidth], dtype: .bfloat16),
                    start: 0, slots: (0, 0, 0), kBufs: Array(buffers.prefix(3)),
                    vBufs: Array(buffers.suffix(3)),
                    depth: 2, embedParams: ep)
                guard let h0 = p.blockInit?.h else { return }
                let ref = projectQKV(layer: 0, h0, positions: [1], offsets: p.position)
                let hit = projectQKV(
                    layer: 0, h0, positions: [1], offsets: p.position,
                    seeded: (rows, p.seedToken))
                let checks = [(ref.q, hit.q), (ref.k, hit.k), (ref.v, hit.v)].map {
                    ($0.0.view(dtype: .uint16) .== $0.1.view(dtype: .uint16)).all()
                }
                eval(checks)
                guard checks.allSatisfy({ $0.item(Bool.self) }) else { return }
            }
            seedTable = (key, rows, totalBytes)
            return
        }

        // General bf16 row-exact Layer-0 seed table for arbitrary vocabulary/dimensions.
        guard rowExactSeedTable == nil,
            ep.weight.ndim == 2, ep.weight.dim(1) == c.hiddenSize,
            ep.weight.dtype == .bfloat16, dtype == .bfloat16,
            ep.normWeight.shape == [c.hiddenSize],
            ep.normWeight.dtype == .bfloat16 || ep.normWeight.dtype == .float32,
            maskEmbedding.size == c.hiddenSize
        else { return }
        let attn = layers[0].attention
        guard attn.qProj.bias == nil, attn.kProj.bias == nil, attn.vProj.bias == nil,
            attn.qProj.weight.dtype == .bfloat16, attn.kProj.weight.dtype == .bfloat16,
            attn.vProj.weight.dtype == .bfloat16
        else { return }
        let v = ep.weight.dim(0)
        let qDim = c.numAttentionHeads * c.headDim
        let kDim = c.numKeyValueHeads * c.headDim
        let vDim = c.numKeyValueHeads * c.headDim
        let qkvDim = qDim + kDim + vDim
        guard v > 0, qkvDim > 0 else { return }
        let totalBytes = (v + 1) * qkvDim * 2
        // Concatenating all chunks into `rows` holds both the chunks and the output table live.
        let peakBytes = totalBytes * 2
        guard
            Inkling2Layer0Precompute.hasDeviceHeadroom(
                bytes: totalBytes, peakBytes: peakBytes, largestBuffer: totalBytes),
            let key = Inkling2BytesProjection.ActivationKey(
                rowExactSeedSources(ep), eps: [ep.eps, eps])
        else { return }

        let normW = layers[0].inputNorm.weight
        let step = max(1, chunk)
        var chunks: [MLXArray] = []
        chunks.reserveCapacity((v + step - 1) / step + 1)
        for start in stride(from: 0, to: v, by: step) {
            let end = min(start + step, v)
            let emb: MLXArray
            if let normedEmbedding {
                let ids = MLXArray((start ..< end).map { Int32($0) }).reshaped(1, end - start)
                emb = normedEmbedding(ids).reshaped(end - start, c.hiddenSize).asType(dtype)
            } else {
                emb = inkling2DSparkRMS(ep.weight[start ..< end], ep.normWeight, eps: ep.eps)
                    .asType(dtype)
            }
            let h = inkling2DSparkRMS(emb, normW, eps: eps).asType(dtype)
            let (q, k, vv) = projectLayer0QKVRowExact(h)
            let packed = concatenated([q, k, vv], axis: -1)
            eval(packed)
            chunks.append(packed)
        }
        let maskH = inkling2DSparkRMS(
            maskEmbedding.reshaped(1, c.hiddenSize), normW, eps: eps
        ).asType(dtype)
        let (mq, mk, mv) = projectLayer0QKVRowExact(maskH)
        let maskRow = concatenated([mq, mk, mv], axis: -1)
        eval(maskRow)
        chunks.append(maskRow)
        let rows = concatenated(chunks, axis: 0)
        eval(rows)

        // Load-time 0-ULP GPU self-check: compare seeded `blockHidden` against live
        // `blockHidden` whose anchors come from `target.dsparkNormedEmbedding`
        // (`Inkling2StageFusion.rmsNormCast`, which takes the fused kernel at H = 2304).
        let probeIds = Array(Set([0, min(7, v - 1), v - 1])).sorted()
        let probe = MLXArray(probeIds.map { Int32($0) })
        let probeBatch = probeIds.count
        let refAnchors: MLXArray
        if let normedEmbedding {
            refAnchors = normedEmbedding(probe.reshaped(probeBatch, 1))
                .reshaped(probeBatch, c.hiddenSize)
                .asType(dtype)
        } else {
            refAnchors = inkling2DSparkRMS(ep.weight[probe], ep.normWeight, eps: ep.eps)
                .asType(dtype)
        }
        let emptyK = MLXArray.zeros(
            [probeBatch, c.numKeyValueHeads, 0, c.headDim], dtype: dtype)
        let emptyV = MLXArray.zeros(
            [probeBatch, c.numKeyValueHeads, 0, c.headDim], dtype: dtype)
        let contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)] = Array(
            repeating: (emptyK, emptyV, nil), count: layers.count)
        let positions = Array(repeating: 0, count: probeBatch)

        let candidate: SeedTable = (key, rows, qDim, kDim, vDim, totalBytes)
        let liveBlock = blockHiddenImpl(
            anchors: refAnchors, positions: positions, contexts: contexts,
            seedTokens: probe, embedParameters: nil, seedTableOverride: nil)
        let seededBlock = blockHiddenImpl(
            anchors: refAnchors, positions: positions, contexts: contexts,
            seedTokens: probe, embedParameters: ep, seedTableOverride: candidate)
        let exact = (liveBlock.view(dtype: .uint16) .== seededBlock.view(dtype: .uint16)).all()
        eval(exact)
        guard exact.item(Bool.self) else { return }
        rowExactSeedTable = candidate
    }

    func seedQKV(_ seed: MLXArray, _ embed: (weight: MLXArray, normWeight: MLXArray, eps: Float)?)
        -> (rows: MLXArray, seed: MLXArray)?
    {
        guard
            Inkling2Layer0Precompute.isActive(table: .seedTable),
            let table = seedTable, let ep = embed, let q = derivedLayers.first?.qkv,
            table.key.matches(seedSources(ep, q), eps: [ep.eps, eps])
        else { return nil }
        return (table.rows, seed)
    }

    func seedQKV(
        seedTokens: MLXArray, block: Int,
        embed: (weight: MLXArray, normWeight: MLXArray, eps: Float)?
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray)? {
        seedQKVImpl(seedTokens: seedTokens, block: block, embed: embed, tableOverride: nil)
    }

    private func seedQKVImpl(
        seedTokens: MLXArray, block: Int,
        embed: (weight: MLXArray, normWeight: MLXArray, eps: Float)?,
        tableOverride: SeedTable?
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray)? {
        guard
            Inkling2Layer0Precompute.isActive(table: .seedTable),
            let table = tableOverride ?? rowExactSeedTable, let ep = embed,
            table.key.matches(rowExactSeedSources(ep), eps: [ep.eps, eps])
        else { return nil }
        let c = configuration
        let flatSeeds = seedTokens.reshaped(-1).asType(.int32)
        let batch = flatSeeds.dim(0)
        let v = table.rows.dim(0) - 1
        let seedRows = table.rows[flatSeeds].reshaped(batch, 1, -1)
        let maskRow = broadcast(
            table.rows[v ..< (v + 1)].reshaped(1, 1, -1),
            to: [batch, block - 1, table.rows.dim(1)])
        let packed = concatenated([seedRows, maskRow], axis: 1)
        let q = packed[0..., 0..., 0 ..< table.qDim]
            .reshaped(batch, block, c.numAttentionHeads, c.headDim)
        let k = packed[0..., 0..., table.qDim ..< (table.qDim + table.kDim)]
            .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
        let val = packed[0..., 0..., (table.qDim + table.kDim)...]
            .reshaped(batch, block, c.numKeyValueHeads, c.headDim)
            .transposed(0, 2, 1, 3)
        return (q, k, val)
    }

    private func projectQKV(
        layer index: Int, _ hFull: MLXArray, hTrim: MLXArray? = nil, qRowsOverride: Int? = nil,
        qOffset: Int = 0, positions: [Int], offsets: MLXArray, useDeviceOffsets: Bool = false,
        slcDep: MLXArray? = nil, seeded: (rows: MLXArray, seed: MLXArray)? = nil
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray) {
        let c = configuration
        let attention = layers[index].attention
        let hQ = hTrim ?? hFull
        let (batch, block) = (hFull.dim(0), hFull.dim(1))
        let qRows = qRowsOverride ?? hQ.dim(1)
        let canFused =
            Self.fusedKernelsEnabled && attention.qNorm.weight.dtype == .bfloat16
            && attention.kNorm.weight.dtype == .bfloat16 && c.headDim % 64 == 0 && c.headDim <= 256
        func launchFused(_ qIn: MLXArray, _ kvIn: MLXArray, split: Bool, seed: MLXArray? = nil) -> (
            MLXArray, MLXArray, MLXArray
        ) {
            let half = c.headDim / 2
            let eb = Int(eps.bitPattern)
            let totalTGs = batch * (qRows * c.numAttentionHeads + block * 2 * c.numKeyValueHeads)
            var inputs = [
                qIn, kvIn, attention.qNorm.weight, attention.kNorm.weight, ropeFrequencies!,
                offsets,
            ]
            if let seed { inputs.append(seed) }
            let vocabLimit = seed == nil ? 0 : max(0, qIn.dim(1) - 8)
            let out = Self.runCached(
                seed == nil ? 5 : 431, (batch << 12) | (qRows << 6) | block,
                (c.numAttentionHeads << 12) | (c.numKeyValueHeads << 6) | (split ? 1 : 0),
                (c.headDim << 8) | qOffset, eb, e: vocabLimit, inputs
            ) {
                if seed != nil {
                    return Self.seedQKVNormRoPEKernel.prepare(
                        template: [
                            ("QH", c.numAttentionHeads), ("KVH", c.numKeyValueHeads),
                            ("HD", c.headDim), ("Q_ROWS", qRows), ("SPLIT", split),
                            ("Q_OFFSET", qOffset), ("EPS_BITS", eb), ("VOCAB_LIMIT", vocabLimit),
                        ],
                        grid: (totalTGs * half, 1, 1), threadGroup: (half, 1, 1),
                        outputShapes: [
                            [batch, c.numAttentionHeads, qRows, c.headDim],
                            [batch, c.numKeyValueHeads, block, c.headDim],
                            [batch, c.numKeyValueHeads, block, c.headDim],
                        ],
                        outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
                }
                return Self.qkvNormRoPEKernel.prepare(
                    template: [
                        ("QH", c.numAttentionHeads), ("KVH", c.numKeyValueHeads),
                        ("HD", c.headDim), ("Q_ROWS", qRows), ("SPLIT", split),
                        ("Q_OFFSET", qOffset), ("EPS_BITS", eb),
                    ],
                    grid: (totalTGs * half, 1, 1), threadGroup: (half, 1, 1),
                    outputShapes: [
                        [batch, c.numAttentionHeads, qRows, c.headDim],
                        [batch, c.numKeyValueHeads, block, c.headDim],
                        [batch, c.numKeyValueHeads, block, c.headDim],
                    ],
                    outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
            }
            return (out[0], out[1], out[2])
        }
        if index < derivedLayers.count {
            let d = derivedLayers[index]
            if let qQ = d.q, let kvQ = d.kv {
                let qRaw = quantizedLinear(hQ, qQ)
                let kvRaw = quantizedLinear(hFull, kvQ)
                if canFused, qRaw.dtype == .bfloat16, kvRaw.dtype == .bfloat16 {
                    return launchFused(qRaw, kvRaw, split: true)
                }
                let kvW = c.numKeyValueHeads * c.headDim
                return finishQKV(
                    qRaw.reshaped(batch, qRows, c.numAttentionHeads, c.headDim),
                    kvRaw[0..., 0..., 0 ..< kvW].reshaped(
                        batch, block, c.numKeyValueHeads, c.headDim),
                    kvRaw[0..., 0..., kvW...].reshaped(batch, block, c.numKeyValueHeads, c.headDim),
                    attention: attention, qOffset: qOffset, positions: positions, offsets: offsets,
                    useDeviceOffsets: useDeviceOffsets)
            }
            if let qkvQ = d.qkv {
                if let seeded, index == 0, canFused, batch == 1, block == 8, qRows == block,
                    qOffset == 0, slcDep == nil, qkvQ.fastKind == 7
                {
                    // q_shape[0] supplies batch=1, kv_shape[1] supplies block=8.
                    return launchFused(seeded.rows, hFull, split: false, seed: seeded.seed)
                }
                let qkv = quantizedLinear(hFull, qkvQ, slcDep: slcDep)
                if canFused, qkv.dtype == .bfloat16 {
                    return launchFused(qkv, qkv, split: false)
                }
                let qW = c.numAttentionHeads * c.headDim
                let kvW = c.numKeyValueHeads * c.headDim
                let (q, k, v) = finishQKV(
                    qkv[0..., 0..., 0 ..< qW].reshaped(
                        batch, block, c.numAttentionHeads, c.headDim),
                    qkv[0..., 0..., qW ..< (qW + kvW)]
                        .reshaped(batch, block, c.numKeyValueHeads, c.headDim),
                    qkv[0..., 0..., (qW + kvW)...]
                        .reshaped(batch, block, c.numKeyValueHeads, c.headDim),
                    attention: attention, qOffset: 0, positions: positions, offsets: offsets,
                    useDeviceOffsets: useDeviceOffsets)
                return (qRows == block && qOffset == 0)
                    ? (q, k, v) : (q[0..., 0..., qOffset ..< (qOffset + qRows), 0...], k, v)
            }
        }
        return finishQKV(
            attention.qProj(hQ).reshaped(batch, qRows, c.numAttentionHeads, c.headDim),
            attention.kProj(hFull).reshaped(batch, block, c.numKeyValueHeads, c.headDim),
            attention.vProj(hFull).reshaped(batch, block, c.numKeyValueHeads, c.headDim),
            attention: attention, qOffset: qOffset, positions: positions, offsets: offsets,
            useDeviceOffsets: useDeviceOffsets)
    }

    private func projectO(layer index: Int, _ attendedFlat: MLXArray, slcDep: MLXArray? = nil)
        -> MLXArray
    {
        if index < derivedLayers.count, let oQ = derivedLayers[index].o {
            return quantizedLinear(attendedFlat, oQ, slcDep: slcDep)
        }
        return layers[index].attention.oProj(attendedFlat)
    }

    private func forwardPostAttentionMLP(
        layer index: Int, attended: MLXArray, residual: MLXArray, dsparkSlcBytes: Int = 0
    ) -> (output: MLXArray, residual: MLXArray) {
        let weight = layers[index].postAttentionNorm.weight
        let k = configuration.hiddenSize
        if Self.fuseAddNormQ4, Self.fusedKernelsEnabled, Self.prepAffQ4Enabled,
            index < 2, index < derivedLayers.count,
            let gateUp = derivedLayers[index].gateUp, let down = derivedLayers[index].down,
            gateUp.fastKind == 3, gateUp.inFeatures == k, gateUp.outFeatures >= 4096,
            dtype == .bfloat16, attended.dtype == .bfloat16, residual.dtype == .bfloat16,
            weight.dtype == .bfloat16, k == 2304, attended.dim(0) == 1, attended.dim(1) == 8
        {
            let m = attended.dim(1)
            let ng = k / 64
            let eb = Int(eps.bitPattern)
            let touchTgs = 16
            let touchStride = 8
            let rawPrep = Self.runCached(
                124, m, k, eb, 0,
                [
                    attended.reshaped(m, k), residual.reshaped(m, k), weight,
                ]
            ) {
                Self.addNormPrepareAffQ4Kernel.prepare(
                    template: [("D", k), ("EPS_BITS", eb), ("WRITE_SUM", true), ("M_VAL", m)],
                    grid: (m * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[ng * 512], [ng * 8], [m, k]],
                    outputDTypes: [.float16, .float16, .bfloat16])
            }
            var p0 = rawPrep[0]
            if dsparkSlcBytes > 0,
                let touch = Inkling2BytesProjection.slcTouch(
                    gateUp.weight, byteCount: dsparkSlcBytes, orderDep: attended,
                    tgsOverride: touchTgs, strideOverride: touchStride)
            {
                p0 = depends(input: p0, dependencies: [touch])
            }
            let prep = [p0, rawPrep[1], rawPrep[2]]
            let mid = Self.preparedAffQ4(
                prep[0], prep[1], gateUp, rows: m, splitK: 1,
                outputGroups: Self.dsparkGemmNSG1 ? 1 : 8, siluMul: true)
            return (
                quantizedLinear(mid.reshaped(1, m, gateUp.outFeatures / 2), down),
                prep[2].reshaped(attended.shape)
            )
        }
        guard index < derivedLayers.count, let gateUp = derivedLayers[index].gateUp,
            let down = derivedLayers[index].down
        else {
            let (h, sum) = addNorm(attended, residual, weight)
            return (layers[index].mlp(h), sum)
        }
        let (h, sum) = addNorm(attended, residual, weight)
        let slcDep: MLXArray?
        if dsparkSlcBytes > 0 {
            slcDep = Inkling2BytesProjection.slcTouch(
                gateUp.weight, byteCount: dsparkSlcBytes, orderDep: attended,
                tgsOverride: 16, strideOverride: 8)
        } else {
            slcDep =
                index == 2 && gateUp.fastKind == 4 && canTouch(attended, rows: 2)
                ? Inkling2BytesProjection.slcTouch(
                    gateUp.weight, byteCount: 415 * 1024, orderDep: attended)
                : nil
        }
        let mid = quantizedLinear(h, gateUp, siluMul: true, slcDep: slcDep)
        return (quantizedLinear(mid, down), sum)
    }

    var hasShortlistTouchWeights: Bool { shortlistTouchWeights != nil }

    func prepareShortlistTouch(approx: Inkling2CertifiedHead, list: MLXArray) {
        guard Self.slcTouch, Inkling2CertifiedHead.dsparkVQActive,
            let weights = approx.prepareDSparkShortlistQ3(
                bits: Self.dsparkBaseBits, list: list)
        else { return }
        shortlistTouchWeights = (approx, weights)
    }

    func prepareShortlistTouch(head: Inkling2DSparkFoldedHead) {
        guard head.certified == nil,
            let shortlist = head.shortlist, let approx = head.approxBaseHead
        else { return }
        prepareShortlistTouch(approx: approx, list: shortlist.rows)
    }

    func clearShortlistTouch() {
        shortlistTouchWeights = nil
    }

    /// Compile-only prewarm of the Q3/VQ shortlist SLC-touch Metal pipeline so
    /// the first speculated decode round does not pay JIT compilation latency.
    /// Returns `true` when the
    /// Metal touch kernel actually executed.
    @discardableResult
    func prewarmShortlistTouch() -> Bool {
        guard CBv2PrewarmAll.enabled, Self.slcTouch, Inkling2CertifiedHead.dsparkVQActive,
            let prepared = shortlistTouchWeights
        else { return false }
        let hidden = configuration.hiddenSize
        guard hidden > 0, hidden <= 8192 else { return false }
        do {
            let dep = MLXArray.zeros([1, 2, hidden], dtype: .bfloat16)
            eval(Inkling2CertifiedHead.touchDSparkShortlist(prepared.weights, after: dep))
        }
        return true
    }

    private func finalNorm(_ down: MLXArray, residual: MLXArray) -> MLXArray {
        let hidden = addNorm(down, residual, norm.weight, writeSum: false).0
        guard canTouch(down, rows: 2), Inkling2CertifiedHead.dsparkVQActive,
            let prepared = shortlistTouchWeights
        else { return hidden }
        let touch = Inkling2CertifiedHead.touchDSparkShortlist(prepared.weights, after: down)
        // The hidden input carries the touch into Q3 without a dispatch. The normal
        // norm-to-consumer buffer barrier covers both producers on the concurrent encoder.
        return depends(input: hidden, dependencies: [touch])
    }

    private func canTouch(_ input: MLXArray, rows: Int) -> Bool {
        Self.slcTouch && Self.fusedKernelsEnabled && !Inkling2PrefillStep.active
            && input.dtype == .bfloat16 && input.shape == [1, rows, 2304]
    }

    private func qkvTouchTarget(layer index: Int, after down: MLXArray) -> MLXArray? {
        guard canTouch(down, rows: 8), Self.slcTouchQKV, (1 ... 2).contains(index),
            index < derivedLayers.count,
            let qkv = derivedLayers[index].qkv, qkv.fastKind == 7, derivedLayers[index].q == nil
        else { return nil }
        return qkv.weight
    }

    private func qkvTouch(layer index: Int, after down: MLXArray) -> MLXArray? {
        guard let weight = qkvTouchTarget(layer: index, after: down) else { return nil }
        return Inkling2BytesProjection.slcTouch(weight, byteCount: 1024 * 1024, orderDep: down)
    }

    /// Final draft hidden (`[B, block, hidden]` when `activeDepth == nil`, or `[B, activeDepth, hidden]`
    /// mask rows `1 ... activeDepth` when non-nil, trimming the final layer for `activeDepth < block - 1`).
    /// `devicePositions` `[B]` int32 replaces `positions` for post-verify device-side speculation.
    /// Optional `seedTokens` + `embedParameters` use the row-exact Layer-0 seed table when populated.
    func blockHidden(
        anchors: MLXArray, positions: [Int],
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        activeDepth: Int? = nil, devicePositions: MLXArray? = nil,
        seedTokens: MLXArray? = nil,
        embedParameters: (weight: MLXArray, normWeight: MLXArray, eps: Float)? = nil
    ) -> MLXArray {
        blockHiddenImpl(
            anchors: anchors, positions: positions, contexts: contexts,
            activeDepth: activeDepth, devicePositions: devicePositions,
            seedTokens: seedTokens, embedParameters: embedParameters, seedTableOverride: nil)
    }

    private func blockHiddenImpl(
        anchors: MLXArray, positions: [Int],
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        activeDepth: Int? = nil, devicePositions: MLXArray? = nil,
        seedTokens: MLXArray?,
        embedParameters: (weight: MLXArray, normWeight: MLXArray, eps: Float)?,
        seedTableOverride: SeedTable?
    ) -> MLXArray {
        let c = configuration
        let (batch, block) = (anchors.dim(0), c.blockSize)
        precondition(activeDepth == nil || (1 ..< block).contains(activeDepth!))
        let trimActive =
            Self.lastLayerTrimEnabled
            ? activeDepth.flatMap { ($0 >= 1 && $0 < block - 1) ? $0 : nil } : nil
        let seeded0 = seedTokens.flatMap {
            seedQKVImpl(
                seedTokens: $0, block: block, embed: embedParameters,
                tableOverride: seedTableOverride)
        }
        var (h, residual) = initBlockNorm(anchors: anchors)
        var x = residual
        let offsets =
            devicePositions?.reshaped(batch).asType(.int32)
            ?? MLXArray(positions.map { Int32($0) })
        let scale = 1 / Float(c.headDim).squareRoot()
        for (index, layer) in layers.enumerated() {
            let slcDep: MLXArray?
            if index > 0 {
                (h, residual) = addNorm(x, residual, layer.inputNorm.weight)
                slcDep = qkvTouch(layer: index, after: x)
            } else {
                slcDep = qkvTouch(layer: index, after: x)
            }
            let context = contexts[index]
            let isTrim = index == layers.count - 1 && trimActive != nil
            let qRows = isTrim ? trimActive! : block
            let q: MLXArray
            let k: MLXArray
            let v: MLXArray
            if index == 0, let s0 = seeded0 {
                let attention = layer.attention
                var sq = inkling2DSparkRMS(s0.q, attention.qNorm.weight, eps: eps).asType(dtype)
                    .transposed(0, 2, 1, 3)
                var sk = inkling2DSparkRMS(s0.k, attention.kNorm.weight, eps: eps).asType(dtype)
                    .transposed(0, 2, 1, 3)
                if batch == 1 && devicePositions == nil {
                    sq = rope(sq, offset: positions[0])
                    sk = rope(sk, offset: positions[0])
                } else {
                    sq = rope(sq, offsets: offsets)
                    sk = rope(sk, offsets: offsets)
                }
                (q, k, v) = (sq, sk, s0.v)
            } else if index == 0, rowExactSeedTable != nil || seedTokens != nil,
                dtype == .bfloat16,
                layer.attention.qProj.bias == nil, layer.attention.kProj.bias == nil,
                layer.attention.vProj.bias == nil,
                !canUseFusedSpec3
            {
                let attention = layer.attention
                let h0 = inkling2DSparkRMS(residual, layer.inputNorm.weight, eps: eps).asType(dtype)
                let (rq, rk, rv) = projectLayer0QKVRowExact(h0)
                var sq = inkling2DSparkRMS(
                    rq.reshaped(batch, block, c.numAttentionHeads, c.headDim),
                    attention.qNorm.weight, eps: eps
                ).asType(dtype).transposed(0, 2, 1, 3)
                var sk = inkling2DSparkRMS(
                    rk.reshaped(batch, block, c.numKeyValueHeads, c.headDim),
                    attention.kNorm.weight, eps: eps
                ).asType(dtype).transposed(0, 2, 1, 3)
                if batch == 1 && devicePositions == nil {
                    sq = rope(sq, offset: positions[0])
                    sk = rope(sk, offset: positions[0])
                } else {
                    sq = rope(sq, offsets: offsets)
                    sk = rope(sk, offsets: offsets)
                }
                (q, k, v) = (
                    sq, sk,
                    rv.reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                        .transposed(0, 2, 1, 3)
                )
            } else {
                (q, k, v) = projectQKV(
                    layer: index, h, hTrim: isTrim ? h[0..., 1 ... qRows, 0...] : nil,
                    qOffset: isTrim ? 1 : 0, positions: positions, offsets: offsets,
                    useDeviceOffsets: devicePositions != nil, slcDep: slcDep)
            }
            let keys = concatenated([context.keys, k], axis: 2)
            let values = concatenated([context.values, v], axis: 2)
            let mask =
                (isTrim && context.mask?.ndim == 4 && context.mask?.dim(2) == block)
                ? context.mask![0..., 0..., 1 ... qRows, 0...] : context.mask
            let output = MLXFast.scaledDotProductAttention(
                queries: q, keys: keys, values: values, scale: scale, mask: mask)
            let attended = projectO(
                layer: index, output.transposed(0, 2, 1, 3).reshaped(batch, qRows, -1))
            let resCur = isTrim ? residual[0..., 1 ... qRows, 0...] : residual
            (x, residual) = forwardPostAttentionMLP(
                layer: index, attended: attended, residual: resCur)
        }
        let out = finalNorm(x, residual: residual)
        return (trimActive == nil && activeDepth != nil) ? out[0..., 1 ... activeDepth!, 0...] : out
    }

    /// Whether this model can run the fused contiguous-KV FlashDecoding SDPA kernels.
    var canUseFusedContiguousSDPA: Bool {
        let c = configuration
        return Self.fusedKernelsEnabled && dtype == .bfloat16 && c.blockSize == 8
            && c.headDim == 128 && c.numAttentionHeads % c.numKeyValueHeads == 0
            && (c.numAttentionHeads / c.numKeyValueHeads) <= 16
    }

    /// Zero-copy `B = 1` block forward reading directly from pre-allocated contiguous context
    /// K/V buffers via fused FlashDecoding. Supports `activeDepth` final-layer row trim and
    /// optional device-side `devicePositions` (`[1]` int32) + per-layer `contextMetas` (`[2]` int32
    /// `[startSlot, ctxLen]`) for post-verify speculation.
    func blockHiddenContiguous(
        anchor: MLXArray, position: Int,
        contexts: [(keys: MLXArray, values: MLXArray, startSlot: Int, ctxLen: Int)],
        activeDepth: Int? = nil, devicePositions: MLXArray? = nil,
        contextMetas: [MLXArray]? = nil,
        preInit: (h: MLXArray, residual: MLXArray)? = nil,
        seeded: (rows: MLXArray, seed: MLXArray)? = nil
    ) -> MLXArray {
        let c = configuration
        let block = c.blockSize
        precondition(activeDepth == nil || (1 ..< block).contains(activeDepth!))
        guard canUseFusedContiguousSDPA else {
            let sliced: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)]
            if let metas = contextMetas, metas.count == contexts.count {
                eval(metas)
                sliced = zip(contexts, metas).map { ctx, meta in
                    let pair = meta.asType(.int32).asArray(Int32.self)
                    let startSlot = max(0, Int(pair[0]))
                    let ctxLen = max(0, Int(pair[1]))
                    let endSlot = min(ctx.keys.dim(2), startSlot + ctxLen)
                    return (
                        keys: ctx.keys[0..., 0..., startSlot ..< endSlot, 0...],
                        values: ctx.values[0..., 0..., startSlot ..< endSlot, 0...],
                        mask: nil
                    )
                }
            } else {
                sliced = contexts.map {
                    ctx -> (keys: MLXArray, values: MLXArray, mask: MLXArray?) in
                    let endSlot = ctx.startSlot + ctx.ctxLen
                    return (
                        keys: ctx.keys[0..., 0..., ctx.startSlot ..< endSlot, 0...],
                        values: ctx.values[0..., 0..., ctx.startSlot ..< endSlot, 0...],
                        mask: nil
                    )
                }
            }
            return blockHidden(
                anchors: anchor, positions: [position], contexts: sliced, activeDepth: activeDepth,
                devicePositions: devicePositions)
        }
        let trimActive =
            Self.lastLayerTrimEnabled
            ? activeDepth.flatMap { ($0 >= 1 && $0 < block - 1) ? $0 : nil } : nil
        let gqa = c.numAttentionHeads / c.numKeyValueHeads
        var (h, residual) = preInit ?? initBlockNorm(anchors: anchor)
        var x = residual
        let offsets = devicePositions?.reshaped(1).asType(.int32) ?? MLXArray([Int32(position)])
        let dsparkSlcBytes = Inkling2BytesProjection.slcDsparkMB * 1024 * 1024
        for (index, layer) in layers.enumerated() {
            let slcDep: MLXArray?
            if index > 0 {
                (h, residual) = addNorm(x, residual, layer.inputNorm.weight)
                slcDep = qkvTouch(layer: index, after: x)
            } else {
                slcDep = qkvTouch(layer: index, after: x)
            }
            let ctx = contexts[index]
            let meta = contextMetas?[index] ?? MLXArray([Int32(ctx.startSlot), Int32(ctx.ctxLen)])
            let isTrim = index == layers.count - 1 && trimActive != nil
            let qRows = isTrim ? trimActive! : block
            let useMMA = !isTrim || qRows >= 2
            let sk =
                useMMA
                ? (ctx.ctxLen >= (isTrim ? 256 : 384) ? 16 : (ctx.ctxLen >= 128 ? 8 : 4))
                : (ctx.ctxLen >= 256 ? 32 : (ctx.ctxLen >= 128 ? 16 : 8))
            let (q, k, v) = projectQKV(
                layer: index, h, hTrim: isTrim ? h[0..., 1 ... qRows, 0...] : nil,
                qRowsOverride: isTrim ? qRows : nil,
                qOffset: isTrim ? 1 : 0, positions: [position], offsets: offsets,
                useDeviceOffsets: devicePositions != nil, slcDep: slcDep,
                seeded: index == 0 && preInit != nil ? seeded : nil)
            let directKV = Self.sdpaDirectKVEnabled
            let separateProbabilities =
                useMMA && directKV && gqa == 3 && Self.sdpaSeparateProbabilitiesEnabled
            let laneOperands = separateProbabilities && Self.sdpaLaneOperandsEnabled
            let noKVStaging = laneOperands && Self.sdpaNoKVStagingEnabled
            let partFlags =
                (sk << 1) | (useMMA && directKV ? 1 : 0)
                | (separateProbabilities ? 256 : 0) | (laneOperands ? 512 : 0)
                | (noKVStaging ? 1024 : 0)
            let part = Self.runCached(
                useMMA ? 7 : 8, c.numAttentionHeads, c.numKeyValueHeads,
                (qRows << 8) | block, partFlags, [q, ctx.keys, ctx.values, k, v, meta]
            ) {
                useMMA
                    ? Self.sdpaPartKernel.prepare(
                        template: [
                            ("GQA", gqa), ("SPLIT_K", sk), ("Q_ROWS", qRows),
                            ("DIRECT_KV", directKV),
                            ("SEPARATE_PROBABILITIES", separateProbabilities),
                            ("LANE_OPERANDS", laneOperands),
                            ("NO_KV_STAGING", noKVStaging),
                        ],
                        grid: (c.numKeyValueHeads * sk * 2 * gqa * 32, 1, 1),
                        threadGroup: (2 * gqa * 32, 1, 1),
                        outputShapes: [
                            [c.numAttentionHeads, sk, qRows, c.headDim],
                            [c.numAttentionHeads, sk, qRows], [c.numAttentionHeads, sk, qRows],
                        ],
                        outputDTypes: [.float32, .float32, .float32])
                    : Self.sdpaPartTrimKernel.prepare(
                        template: [
                            ("GQA", gqa), ("SPLIT_K", sk), ("Q_ROWS", qRows), ("K_BLOCK", block),
                        ],
                        grid: (c.numKeyValueHeads * sk * gqa * 32, 1, 1),
                        threadGroup: (gqa * 32, 1, 1),
                        outputShapes: [
                            [c.numAttentionHeads, sk, qRows, c.headDim],
                            [c.numAttentionHeads, sk, qRows], [c.numAttentionHeads, sk, qRows],
                        ],
                        outputDTypes: [.float32, .float32, .float32])
            }
            let mergeSG = qRows * c.numAttentionHeads
            let o = index < derivedLayers.count ? derivedLayers[index].o : nil
            let touchVectors = min(dsparkSlcBytes, o?.weight.nbytes ?? 0) / 128
            let attendedFlat: MLXArray
            var dsparkODep: MLXArray?
            if touchVectors > 0, let o, o.fastKind == 7, c.headDim == 128 {
                attendedFlat =
                    Self.runCached(
                        209, qRows, c.numAttentionHeads, touchVectors, sk,
                        [part[0], part[1], part[2], o.weight]
                    ) {
                        Self.sdpaMergeTouchKernel.prepare(
                            template: [
                                ("QH", c.numAttentionHeads), ("SPLIT_K", sk),
                                ("NVEC4", touchVectors),
                            ],
                            grid: (((mergeSG + 3) / 4) * 128 + 4096, 1, 1),
                            threadGroup: (128, 1, 1),
                            outputShapes: [[1, qRows, c.numAttentionHeads * c.headDim], [128]],
                            outputDTypes: [.bfloat16, .uint32])
                    }[0]
            } else {
                attendedFlat =
                    Self.runCached(9, qRows, c.numAttentionHeads, c.headDim, sk, part) {
                        Self.sdpaMergeKernel.prepare(
                            template: [("QH", c.numAttentionHeads), ("SPLIT_K", sk)],
                            grid: (((mergeSG + 3) / 4) * 128, 1, 1), threadGroup: (128, 1, 1),
                            outputShapes: [[1, qRows, c.numAttentionHeads * c.headDim]],
                            outputDTypes: [.bfloat16])
                    }[0]
                if touchVectors > 0, let o {
                    dsparkODep = Inkling2BytesProjection.slcTouch(
                        o.weight, byteCount: dsparkSlcBytes, orderDep: part[0],
                        tgsOverride: 16, strideOverride: 8)
                }
            }
            let attended = projectO(layer: index, attendedFlat, slcDep: dsparkODep)
            let resCur = isTrim ? residual[0..., 1 ... qRows, 0...] : residual
            (x, residual) = forwardPostAttentionMLP(
                layer: index, attended: attended, residual: resCur, dsparkSlcBytes: dsparkSlcBytes)
        }
        let out = finalNorm(x, residual: residual)
        return (trimActive == nil && activeDepth != nil) ? out[0..., 1 ... activeDepth!, 0...] : out
    }

    // MARK: Markov head

    /// `f_rnn` from the features of the last committed position [B, featureWidth].
    func markovFeatures(_ features: MLXArray) -> MLXArray {
        mixFeatures(
            features, row: configuration.numHiddenLayers,
            weight: markovHead.featureNorm.weight)
    }

    /// `terminal`: the plan's last row feeds only a terminal `markovStep` whose next state is
    /// discarded (only the latent bank `[2R, 3R)` is read), so the fused kernels zero-fill that
    /// row's gate/candidate columns instead of computing them. Every other row, and the last
    /// row's latent third, is bit-identical to `terminal: false` (ported from `e8cf5e2`).
    func markovContext(rows: MLXArray, markovFeatures: MLXArray, terminal: Bool = false) -> MLXArray
    {
        let (batch, steps, hidden) = (rows.dim(0), rows.dim(1), rows.dim(2))
        let outCols = 3 * configuration.markovRank
        // Bit 0 = TERMINAL; PREFETCH moves to bit 28 so the two never alias.
        let colsKey = (outCols << 1) | (terminal ? 1 : 0)
        if Self.fusedKernelsEnabled, let q = rnnContextQ8, q.fastKind == 6 || q.fastKind == 8,
            rows.dtype == .bfloat16, markovFeatures.dtype == .bfloat16, hidden % 64 == 0,
            hidden > 0, steps > 0
        {
            let tgsPerB = (outCols + 3) / 4
            if q.fastKind == 6 {
                let pf = true
                return Self.runCached(
                    30, batch, steps, hidden, (pf ? 1 << 28 : 0) | colsKey,
                    [rows, markovFeatures, q.weight, q.scales, rnnBias!]
                ) {
                    Self.markovContextSymQ6Kernel.prepare(
                        template: [
                            ("H", hidden), ("C", outCols), ("TERMINAL", terminal), ("PREFETCH", pf),
                        ], grid: (batch * tgsPerB * 128, 1, 1),
                        threadGroup: (128, 1, 1), outputShapes: [[batch, steps, outCols]],
                        outputDTypes: [.float32])
                }[0]
            }
            return Self.runCached(
                24, batch, steps, hidden, colsKey,
                [rows, markovFeatures, q.weight, q.scales, rnnBias!]
            ) {
                Self.markovContextSymQ8Kernel.prepare(
                    template: [("H", hidden), ("C", outCols), ("TERMINAL", terminal)],
                    grid: (batch * tgsPerB * 128, 1, 1),
                    threadGroup: (128, 1, 1), outputShapes: [[batch, steps, outCols]],
                    outputDTypes: [.float32])
            }[0]
        }
        if Self.fusedKernelsEnabled, let ctxW = rnnContextWeightBF16,
            rows.dtype == .bfloat16, markovFeatures.dtype == .bfloat16, hidden % 8 == 0, hidden > 0,
            steps > 0
        {
            let tgsPerB = (outCols + 3) / 4
            return Self.runCached(
                10, batch, steps, hidden, colsKey, [rows, markovFeatures, ctxW, rnnBias!]
            ) {
                Self.markovContextKernel.prepare(
                    template: [("H", hidden), ("C", outCols), ("TERMINAL", terminal)],
                    grid: (batch * tgsPerB * 128, 1, 1),
                    threadGroup: (128, 1, 1), outputShapes: [[batch, steps, outCols]],
                    outputDTypes: [.float32])
            }[0]
        }
        if let rowW = rnnRowWeight, let featW = rnnFeatWeight {
            return (rnnBias! + matmul(markovFeatures.asType(.float32), featW)).expandedDimensions(
                axis: 1)
                + matmul(rows.asType(.float32), rowW)
        }
        let f = broadcast(markovFeatures.reshaped(batch, 1, hidden), to: [batch, steps, hidden])
        let inputs = concatenated([rows, f], axis: -1)
        if let ctxW = rnnContextWeightBF16 {
            return rnnBias!
                + (inputs.dtype == .bfloat16
                    ? matmul(inputs, ctxW.transposed()).asType(.float32)
                    : matmul(inputs.asType(.float32), ctxW.asType(.float32).transposed()))
        }
        return rnnBias! + matmul(inputs.asType(.float32), rnnContextWeight!)
    }

    /// Base logits and recurrent context for the mask rows `rows` [B, S, hidden]. `terminal`
    /// (see `markovContext`) is only for plans whose Markov state is discarded after the last step.
    func markovPlan(
        rows: MLXArray, markovFeatures: MLXArray, head: Inkling2DSparkFoldedHead,
        terminal: Bool = false
    ) -> Inkling2DSparkMarkovPlan {
        let (batch, steps, hidden) = (rows.dim(0), rows.dim(1), rows.dim(2))
        let flat = rows.reshaped(batch * steps, hidden)
        let context = markovContext(rows: rows, markovFeatures: markovFeatures, terminal: terminal)
        if let certified = head.certified, flat.dtype == .bfloat16,
            batch * steps <= Inkling2DSparkCertifiedUnembed.rowLimit,
            certified.head.columns == hidden, certified.head.rows == head.unembedding.dim(0)
        {
            // Exact certified path: one int6 proxy read bounds every mask row's base logits.
            let bounds = certified.head.proxyBounds(
                flat, proxy: .int6, envelope: certified.identity)
            return .init(
                baseLogits: nil, context: context, rows: rows,
                lower: bounds.lower.reshaped(batch, steps, -1),
                upper: bounds.upper.reshaped(batch, steps, -1))
        }
        if Self.approxBaseEnabled, let approx = head.approxBaseHead, flat.dtype == .bfloat16,
            approx.columns == hidden, approx.rows == head.unembedding.dim(0)
        {
            if let shortlist = head.shortlist {
                let listed: MLXArray
                if Inkling2CertifiedHead.dsparkVQActive, batch * steps <= 5,
                    let prepared = shortlistTouchWeights,
                    prepared.head === approx, prepared.weights.list === shortlist.rows
                {
                    listed = approx.dsparkShortlistQ3Logits(flat, weights: prepared.weights)
                } else {
                    listed = approx.approximateBaseLogits(
                        flat, bits: Inkling2CertifiedHead.dsparkVQActive ? Self.dsparkBaseBits : 8,
                        rows: shortlist.rows)
                }
                return .init(
                    baseLogits: nil, context: context, rows: Self.topKRefine > 0 ? rows : nil,
                    listedLogits: listed.reshaped(batch, steps, -1))
            }
            // Fast approximate path: single-pass int6/int8 read over shared codes6/codes8 (zero extra weights).
            let base = approx.approximateBaseLogits(flat, bits: Self.dsparkBaseBits)
                .reshaped(batch, steps, -1)
            return .init(
                baseLogits: base, context: context, rows: Self.topKRefine > 0 ? rows : nil)
        }
        let base = Self.baseProduct(flat, head.unembedding).reshaped(batch, steps, -1)
        return .init(baseLogits: base, context: context)
    }

    /// The base logits' product: the row-exact tile the certified path
    /// reproduces (`Inkling2CertifiedHead.exactProducts`) when the kernels
    /// cover it, else MLX's product.
    static func baseProduct(_ rows: MLXArray, _ unembedding: MLXArray) -> MLXArray {
        Inkling2Kernels.rowProduct(rows, transposedWeight: unembedding)
            ?? matmul(rows, unembedding.transposed())
    }

    /// Whether fused 3-layer prefill batched native-BF16 contextKV + direct KV allocation is eligible.
    var canUseFusedPrefillCtx3: Bool {
        let c = configuration
        return Self.fusedKernelsEnabled && Self.fusedPrefillCtxEnabled && dtype == .bfloat16
            && c.numHiddenLayers == 3 && c.hiddenSize % 8 == 0 && c.hiddenSize <= 4096
            && c.headDim % 64 == 0 && c.headDim <= 256
            && fuseAlpha != nil && ropeFrequencies != nil
            && kvCtxAllBF16 != nil && featureNormAll != nil && kNormCtxAll != nil
    }

    /// Fused 3-layer prefill `contextKV` (`3` dispatches total vs `21` unfused):
    /// `mixAll3Kernel` + batched native BF16 `matmul` + `ctxKVNormRoPEAlloc3Kernel` directly into
    /// `[1, KVH, cap, HD]` contiguous K/V buffers (zero `zeros` fill, zero `sliceUpdate` copies).
    func fusedPrefillContextKV(
        features: MLXArray, start: Int, cap: Int
    ) -> (keys: [MLXArray], values: [MLXArray]) {
        let c = configuration
        let n = features.dim(0)
        let eb = Int(eps.bitPattern)
        let ctxAll = Self.runCached(
            33, n, c.featureCount, c.hiddenSize, eb,
            [features, fuseAlpha!, featureNormAll!]
        ) {
            Self.mixAll3Kernel.prepare(
                template: [("F", c.featureCount), ("D", c.hiddenSize), ("EPS_BITS", eb)],
                grid: (3 * n * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[3, n, c.hiddenSize]], outputDTypes: [.bfloat16])
        }[0]
        let kvAll = matmul(ctxAll, kvCtxAllBF16!.swappedAxes(-1, -2))
        let half = c.headDim / 2
        let totalH = 2 * c.numKeyValueHeads
        let out = Self.runCached(
            34, n, cap, (c.numKeyValueHeads << 10) | c.headDim, eb,
            [kvAll, kNormCtxAll!, ropeFrequencies!, MLXArray([Int32(start), Int32(cap)])]
        ) {
            let s = [1, c.numKeyValueHeads, cap, c.headDim]
            return Self.ctxKVNormRoPEAlloc3Kernel.prepare(
                template: [("KVH", c.numKeyValueHeads), ("HD", c.headDim), ("EPS_BITS", eb)],
                grid: (3 * n * totalH * half, 1, 1), threadGroup: (half, 1, 1),
                outputShapes: [s, s, s, s, s, s],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16])
        }
        return (keys: [out[0], out[2], out[4]], values: [out[1], out[3], out[5]])
    }

    /// Whether fused 3-layer post-verify speculation preamble + batched contextKV + direct KV write is eligible.
    var canUseFusedSpec3: Bool {
        let c = configuration
        return Self.fusedKernelsEnabled && dtype == .bfloat16 && c.numHiddenLayers == 3
            && c.hiddenSize % 8 == 0 && c.hiddenSize <= 4096 && c.headDim % 64 == 0
            && c.headDim <= 256
            && fuseAlpha != nil && ropeFrequencies != nil
            && kvCtxAllWeight != nil && kvCtxAllScales != nil
            && (kvCtxAllKind == 9 || kvCtxAllKind == 7 || kvCtxAllKind == 6)
            && featureNormAll != nil && kNormCtxAll != nil
    }

    /// Lazy read-only projection for a 3- or 4-row verification. The final
    /// target features are available before the certified head picks a token.
    func earlyContextProjection(_ features: MLXArray, k: Int) -> MLXArray? {
        let c = configuration
        let n = k + 1
        guard k == 2 || k == 3, canUseFusedSpec3, canUseFusedContiguousSDPA,
            c.featureCount == 4, c.hiddenSize == 2304, c.headDim == 128,
            c.numKeyValueHeads == 8, kvCtxAllKind == 7 || kvCtxAllKind == 9,
            features.dtype == .bfloat16,
            features.shape == [1, n, c.featureWidth] || features.shape == [n, c.featureWidth]
        else { return nil }
        let rows = features.ndim == 2 ? features : features.reshaped(n, c.featureWidth)
        let eb = Int(eps.bitPattern)
        let mixed = Self.runCached(
            33, n, c.featureCount, c.hiddenSize, eb,
            [rows, fuseAlpha!, featureNormAll!]
        ) {
            Self.mixAll3Kernel.prepare(
                template: [("F", c.featureCount), ("D", c.hiddenSize), ("EPS_BITS", eb)],
                grid: (3 * n * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[3, n, c.hiddenSize]], outputDTypes: [.bfloat16])
        }[0]
        // Expose the writer's [layer, row, K/V head, channel] view at the
        // graph boundary. With MLX's reverse breadth-first evaluation, this
        // queues the packed GEMM earlier relative to the final token kernel.
        return projectContextRows(mixed, n: n).reshaped(3, n, 2 * c.numKeyValueHeads, c.headDim)
    }

    /// Identical packed GEMM for the ordinary and early context paths.
    private func projectContextRows(_ mixed: MLXArray, n: Int) -> MLXArray {
        let c = configuration
        let kvOutCols = 2 * c.numKeyValueHeads * c.headDim
        let kvAll: MLXArray
        if kvCtxAllKind == 7 {
            let nsg = 2
            let sk = 2
            let threads = 32 * sk * nsg
            let groups = (kvOutCols + 8 * nsg - 1) / (8 * nsg)
            let mTiles = (n + 7) / 8
            kvAll =
                Self.runCached(
                    27, n, c.hiddenSize, kvOutCols, 2,
                    [
                        mixed, kvCtxAllWeight!, kvCtxAllScales!,
                    ]
                ) {
                    Self.symQ6GemmKernel.prepare(
                        template: [
                            ("K", c.hiddenSize), ("N", kvOutCols), ("NSG", nsg), ("SK", sk),
                            ("SILU_MUL", false), ("BATCHED", true),
                        ],
                        grid: (groups * threads, mTiles, 3), threadGroup: (threads, 1, 1),
                        outputShapes: [[3, n, kvOutCols]], outputDTypes: [.bfloat16])
                }[0]
        } else {
            let nsg = 2
            let sk = 2
            let threads = 32 * sk * nsg
            let groups = (kvOutCols + 8 * nsg - 1) / (8 * nsg)
            let mTiles = (n + 7) / 8
            kvAll =
                Self.runCached(
                    21, n, c.hiddenSize, kvOutCols, 2,
                    [
                        mixed, kvCtxAllWeight!, kvCtxAllScales!,
                    ]
                ) {
                    Self.symQ8GemmKernel.prepare(
                        template: [
                            ("K", c.hiddenSize), ("N", kvOutCols), ("NSG", nsg), ("SK", sk),
                            ("SILU_MUL", false), ("TILED", true), ("BATCHED", true),
                        ],
                        grid: (groups * threads, mTiles, 3), threadGroup: (threads, 1, 1),
                        outputShapes: [[3, n, kvOutCols]], outputDTypes: [.bfloat16])
                }[0]
        }
        return kvAll
    }

    /// Fused preamble + 4-way mix + 3-layer batched tiled contextKV + direct in-place KV write
    /// (3 dispatches total for any speculative depth `k`, vs 4 at `d=3` / 8 at `d=4` / 36 unfused).
    func fusedSpecPreambleAndContextKV(
        targets: MLXArray, drafts: MLXArray, features: MLXArray,
        start: Int, slots: (Int, Int, Int), kBufs: [MLXArray], vBufs: [MLXArray], depth k: Int,
        embedParams: (weight: MLXArray, normWeight: MLXArray, eps: Float)? = nil,
        siblingFlag: MLXArray? = nil, earlyContext: MLXArray? = nil
    ) -> (
        seedToken: MLXArray, position: MLXArray, metas: [MLXArray], markovFeat: MLXArray,
        blockInit: (h: MLXArray, residual: MLXArray)?
    ) {
        let c = configuration
        let n = k + 1
        let eb = Int(eps.bitPattern)
        let block = c.blockSize
        let projected: MLXArray? = earlyContext.flatMap { kv in
            guard k == 2 || k == 3, canUseFusedSpec3, features.dtype == .bfloat16,
                kv.dtype == .bfloat16, kv.shape == [3, n, 2 * c.numKeyValueHeads, c.headDim]
            else { return nil }
            return kv
        }
        let early = projected != nil
        let contextGroups = early ? 0 : 3 * n
        let contextShape = early ? [1] : [3, n, c.hiddenSize]
        let metaShape = early ? [3] : [2]
        let directSib = (k == 2 || k == 3) && siblingFlag != nil
        let params: MLXArray
        let sibIn: MLXArray
        if directSib {
            params = MLXArray([Int32(start), Int32(slots.0), Int32(slots.1), Int32(slots.2)], [4])
            sibIn = siblingFlag!
        } else {
            params = MLXArray(
                [Int32(start), Int32(slots.0), Int32(slots.1), Int32(slots.2), 0], [5])
            sibIn = Self.dummyI32
        }
        let locMask =
            (c.isLocal(layer: 0) ? 1 : 0) | (c.isLocal(layer: 1) ? 2 : 0)
            | (c.isLocal(layer: 2) ? 4 : 0)
        let epValid: (weight: MLXArray, normWeight: MLXArray, eps: Float)? = {
            guard let ep = embedParams, ep.weight.ndim == 2, ep.weight.dim(1) == c.hiddenSize,
                ep.weight.dtype == .bfloat16, ep.normWeight.ndim == 1,
                ep.normWeight.dim(0) == c.hiddenSize,
                ep.normWeight.dtype == .bfloat16 || ep.normWeight.dtype == .float32,
                maskEmbedding.dtype == .bfloat16, layers[0].inputNorm.weight.dtype == .bfloat16
            else { return nil }
            return ep
        }()
        let pre: [MLXArray]
        let blockInit: (h: MLXArray, residual: MLXArray)?
        if let ep = epValid {
            let embEps = Int(ep.eps.bitPattern)
            let embF32 = (ep.normWeight.dtype == .float32)
            pre = Self.runCached(
                early ? 335 : 35, (k << 16) | c.slidingWindowSize,
                (c.featureCount << 9) | (block << 5) | (directSib ? 16 : 0) | (embF32 ? 8 : 0)
                    | locMask,
                c.hiddenSize, eb, e: embEps,
                [
                    targets, drafts, params, sibIn, features, fuseAlpha!, featureNormAll!,
                    ep.weight, ep.normWeight, maskEmbedding, layers[0].inputNorm.weight,
                ]
            ) {
                (early
                    ? Self.earlySpecPreambleMixAll4EmbedKernel
                    : Self.specPreambleMixAll4EmbedKernel).prepare(
                        template: [
                            ("K", k), ("WIN", c.slidingWindowSize),
                            ("LOC0", c.isLocal(layer: 0)), ("LOC1", c.isLocal(layer: 1)),
                            ("LOC2", c.isLocal(layer: 2)),
                            ("F", c.featureCount), ("D", c.hiddenSize), ("N", n), ("EPS_BITS", eb),
                            ("EMB_EPS_BITS", embEps), ("EMB_W_F32", embF32), ("HAS_SIB", directSib),
                        ],
                        grid: ((contextGroups + 1 + block) * 256, 1, 1), threadGroup: (256, 1, 1),
                        outputShapes: [
                            contextShape, [1, c.hiddenSize], [1, 1], [1], metaShape, [2], [2],
                            [1, block, c.hiddenSize], [1, block, c.hiddenSize],
                        ],
                        outputDTypes: [
                            .bfloat16, .bfloat16, .int32, .int32, .int32, .int32, .int32, .bfloat16,
                            .bfloat16,
                        ])
            }
            blockInit = (pre[7], pre[8])
        } else {
            pre = Self.runCached(
                early ? 320 : 20, (k << 16) | c.slidingWindowSize,
                (c.featureCount << 5) | (directSib ? 16 : 0) | locMask, c.hiddenSize, eb,
                [targets, drafts, params, sibIn, features, fuseAlpha!, featureNormAll!]
            ) {
                (early ? Self.earlySpecPreambleMixAll4Kernel : Self.specPreambleMixAll4Kernel)
                    .prepare(
                        template: [
                            ("K", k), ("WIN", c.slidingWindowSize),
                            ("LOC0", c.isLocal(layer: 0)), ("LOC1", c.isLocal(layer: 1)),
                            ("LOC2", c.isLocal(layer: 2)),
                            ("F", c.featureCount), ("D", c.hiddenSize), ("N", n), ("EPS_BITS", eb),
                            ("HAS_SIB", directSib),
                        ],
                        grid: ((contextGroups + 1) * 256, 1, 1), threadGroup: (256, 1, 1),
                        outputShapes: [
                            contextShape, [1, c.hiddenSize], [1, 1], [1], metaShape, [2], [2],
                        ],
                        outputDTypes: [
                            .bfloat16, .bfloat16, .int32, .int32, .int32, .int32, .int32,
                        ])
            }
            blockInit = nil
        }
        let kvAll = projected ?? projectContextRows(pre[0], n: n)
        let half = c.headDim / 2
        let totalH = 2 * c.numKeyValueHeads
        let mOut = Self.runCached(
            early ? 322 : 22, n, c.numKeyValueHeads, c.headDim, eb,
            [
                kvAll, kNormCtxAll!, ropeFrequencies!, params, pre[4], pre[5], pre[6],
                kBufs[0], vBufs[0], kBufs[1], vBufs[1], kBufs[2], vBufs[2],
            ]
        ) {
            (early ? Self.earlyCtxKVNormRoPEWrite3Kernel : Self.ctxKVNormRoPEWrite3Kernel).prepare(
                template: [("KVH", c.numKeyValueHeads), ("HD", c.headDim), ("EPS_BITS", eb)],
                grid: (3 * n * totalH * half, 1, 1), threadGroup: (half, 1, 1),
                outputShapes: [[2], [2], [2]], outputDTypes: [.int32, .int32, .int32])
        }
        return (
            seedToken: pre[2], position: pre[3], metas: mOut, markovFeat: pre[1],
            blockInit: blockInit
        )
    }

    /// One recurrence step for every row: returns the new state [B, r] and
    /// the latent [B, r]. Set `zeroState = true` on step 0 to skip state reads.
    /// Set `gateStep > 0` with `previousRowCount` to early-return on GPU when `previousRowCount <= gateStep`.
    func markovStep(
        state: MLXArray, previous: MLXArray, context: MLXArray, zeroState: Bool = false,
        gateStep: Int = 0, previousRowCount: MLXArray? = nil,
        previousProbability: MLXArray? = nil, rowSkipParameters: MLXArray? = nil,
        needNextState: Bool = true
    ) -> (state: MLXArray, latent: MLXArray) {
        let r = configuration.markovRank
        let batch = zeroState ? previous.dim(0) : state.dim(0)
        if Self.fusedKernelsEnabled, r == 256, zeroState || state.dtype == .bfloat16,
            dtype == .bfloat16, markovHead.tokenEmbedding.weight.dtype == .bfloat16,
            context.dtype == .float32
        {
            let prev = previous.reshaped(batch).asType(.int32)
            let tgsPerB = r / 4
            if let q = rnnStateQ8, q.fastKind == 8 {
                let stateIn = zeroState ? markovHead.tokenEmbedding.weight : state
                let activeGate =
                    (gateStep > 0 && previousRowCount != nil && previousProbability != nil
                        && rowSkipParameters != nil) ? gateStep : 0
                let rcIn = activeGate > 0 ? previousRowCount! : Self.dummyI32
                let ppIn = activeGate > 0 ? previousProbability! : Self.dummyF32
                let rpIn = activeGate > 0 ? rowSkipParameters! : Self.dummyF32
                if !needNextState && Self.gruLatentOnlyEnabled {
                    let out = Self.runCached(
                        121, batch, r, (zeroState ? 1 : 0) | (activeGate << 1), 0,
                        [
                            stateIn, prev, context, markovHead.tokenEmbedding.weight, q.weight,
                            q.scales, rcIn, ppIn, rpIn,
                        ]
                    ) {
                        Self.markovGruSymQ8LatentOnlyKernel.prepare(
                            template: [
                                ("R", r), ("ZERO_STATE", zeroState), ("GATE_STEP", activeGate),
                            ],
                            grid: (batch * tgsPerB * 128, 1, 1), threadGroup: (128, 1, 1),
                            outputShapes: [[batch, r]], outputDTypes: [.bfloat16])
                    }
                    return (out[0], out[0])
                }
                let out = Self.runCached(
                    31, batch, r, (zeroState ? 1 : 0) | (activeGate << 1), 0,
                    [
                        stateIn, prev, context, markovHead.tokenEmbedding.weight, q.weight,
                        q.scales, rcIn, ppIn, rpIn,
                    ]
                ) {
                    Self.markovGruSymQ8Kernel.prepare(
                        template: [("R", r), ("ZERO_STATE", zeroState), ("GATE_STEP", activeGate)],
                        grid: (batch * tgsPerB * 128, 1, 1), threadGroup: (128, 1, 1),
                        outputShapes: [[batch, r], [batch, r]],
                        outputDTypes: [.bfloat16, .bfloat16])
                }
                return (out[0], out[1])
            }
            if let rnnStateW = rnnStateWeightBF16 {
                let stateIn = zeroState ? rnnStateW : state
                let out = Self.runCached(
                    zeroState ? 23 : 11, batch, r, zeroState ? 1 : 0, 0,
                    [
                        stateIn, prev, context, markovHead.tokenEmbedding.weight, rnnStateW,
                    ]
                ) {
                    Self.markovGruKernel.prepare(
                        template: [("R", r), ("ZERO_STATE", zeroState)],
                        grid: (batch * tgsPerB * 128, 1, 1), threadGroup: (128, 1, 1),
                        outputShapes: [[batch, r], [batch, r]],
                        outputDTypes: [.bfloat16, .bfloat16])
                }
                return (out[0], out[1])
            }
        }
        let st = zeroState ? initialMarkovState(batch: batch) : state
        let embedded = markovHead.tokenEmbedding(previous.reshaped(-1))
        let inputs = concatenated([st, embedded], axis: -1).asType(.float32)
        let stateW = rnnStateWeight ?? rnnStateWeightBF16!.asType(.float32).transposed()
        let raw = context + matmul(inputs, stateW)
        let gate = sigmoid(raw[0..., 0 ..< r].asType(dtype))
        let candidate = tanh(raw[0..., r ..< (2 * r)].asType(dtype))
        let out = raw[0..., (2 * r)...].asType(dtype)
        let next = gate * st + (1 - gate) * candidate
        return (next, tanh(out))
    }

    /// Softcapped draft logits over the unpadded vocabulary [B, vocabulary].
    func draftLogits(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        let c = configuration
        let bias = addMM(head.foldBias, latent, head.foldWeight.transposed())
        var logits = (base + bias).asType(.float32)
        if c.finalLogitSoftcapping > 0 {
            let cap = c.finalLogitSoftcapping
            logits = tanh(logits / cap) * cap
        }
        return logits.asType(dtype)[0..., 0 ..< c.vocabularySize]
    }

    /// Greedy draft ids `[B]` int32 (or `[B, appendPrev.count + 1]` when `appendPrev` holds 1 or 2
    /// earlier step tokens, eliminating the final `stacked` dispatch).
    func draftTokens(
        base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead,
        hiddenRow: MLXArray? = nil, shortlist: Inkling2DSparkShortlist? = nil,
        appendPrev: [MLXArray] = []
    ) -> MLXArray {
        let c = configuration
        if Self.fusedKernelsEnabled, c.markovRank == 256,
            base.dtype == .bfloat16, latent.dtype == .bfloat16
        {
            let batch = base.dim(0)
            let nPad = base.dim(1)
            let vocabCount: Int
            let groups: Int
            let bits: Int
            let wInput: MLXArray
            let sInput: MLXArray
            let bInput: MLXArray
            let biasInput: MLXArray
            let hasMap: Bool
            if let shortlist {
                guard shortlist.foldBias.dtype == .bfloat16, nPad >= shortlist.count else {
                    return shortlist.draftTokens(base: base, latent: latent)
                }
                vocabCount = shortlist.count
                groups = vocabCount >= 8192 ? 256 : max(1, (vocabCount + 31) / 32)
                bits = shortlist.bits
                wInput = shortlist.foldWeight
                sInput = shortlist.foldScales
                bInput = shortlist.foldBiases
                biasInput = shortlist.foldBias
                hasMap = true
            } else if head.foldBias.dtype == .bfloat16 {
                vocabCount = c.vocabularySize
                groups = 512
                biasInput = head.foldBias
                hasMap = false
                if let wq = head.foldWeightQ, let sq = head.foldScalesQ, let bq = head.foldBiasesQ {
                    bits = head.foldBits
                    wInput = wq
                    sInput = sq
                    bInput = bq
                } else if head.foldWeight.dtype == .bfloat16 {
                    bits = 16
                    wInput = head.foldWeight
                    sInput = Self.dummyBF16
                    bInput = Self.dummyBF16
                } else {
                    return argMax(draftLogits(base: base, latent: latent, head: head), axis: -1)
                        .asType(.int32)
                }
            } else {
                return argMax(draftLogits(base: base, latent: latent, head: head), axis: -1)
                    .asType(.int32)
            }
            let topK = Self.topKRefine
            if topK > 0, Self.dsparkBaseBits < 16, let hiddenRow,
                hiddenRow.dtype == .bfloat16, head.unembedding.dtype == .bfloat16,
                head.foldWeight.dtype == .bfloat16, head.foldBias.dtype == .bfloat16,
                hiddenRow.dim(1) == head.unembedding.dim(1),
                hiddenRow.dim(1) % 8 == 0, hiddenRow.dim(1) <= 4096,
                head.unembedding.dim(0) >= c.vocabularySize,
                head.foldWeight.dim(0) >= c.vocabularySize,
                head.foldWeight.dim(1) == 256
            {
                let useFast1TPR =
                    Inkling2CertifiedHead.dsparkVQActive
                    && shortlist != nil && head.shortlistFoldCount == vocabCount
                    && head.shortlistFoldW != nil && head.shortlistFoldScales != nil
                    && (head.shortlistFoldBits == 2 || head.shortlistFoldBits == 4)
                let groupsTopK =
                    useFast1TPR ? 256 : (vocabCount >= 8192 ? 512 : max(1, (vocabCount + 31) / 32))
                let sgPerTg = vocabCount >= 8192 ? 4 : 8
                let outPerTg = useFast1TPR ? 2 : (vocabCount >= 8192 ? 2 : 4)
                let totalCands = groupsTopK * outPerTg
                let tgThreads = sgPerTg * 32
                let part: [MLXArray]
                if useFast1TPR {
                    let fBits = head.shortlistFoldBits
                    part = Self.runCached(
                        32, batch, vocabCount, nPad, (groupsTopK << 8) | (fBits << 4),
                        [
                            base, latent, biasInput, head.shortlistFoldW!,
                            head.shortlistFoldScales!, Self.dummyI32, Self.dummyF32, Self.dummyF32,
                        ]
                    ) {
                        Self.foldArgmax1TPRKernel.prepare(
                            template: [
                                ("V", vocabCount), ("N_PAD", nPad), ("GROUPS", groupsTopK),
                                ("BITS", fBits), ("GATE_STEP", 0), ("HOIST", Self.q2Hoist),
                            ],
                            grid: (batch * groupsTopK * 128, 1, 1), threadGroup: (128, 1, 1),
                            outputShapes: [[batch * totalCands], [batch * totalCands]],
                            outputDTypes: [.float32, .uint32])
                    }
                } else {
                    part = Self.runCached(
                        12, batch, vocabCount, nPad,
                        (groupsTopK << 14) | (sgPerTg << 10) | (bits << 4) | outPerTg,
                        [base, latent, biasInput, wInput, sInput, bInput]
                    ) {
                        Self.foldArgmaxPartKernel.prepare(
                            template: [
                                ("V", vocabCount), ("N_PAD", nPad), ("GROUPS", groupsTopK),
                                ("BITS", bits), ("OUT_PER_TG", outPerTg), ("SG_PER_TG", sgPerTg),
                            ],
                            grid: (batch * groupsTopK * tgThreads, 1, 1),
                            threadGroup: (tgThreads, 1, 1),
                            outputShapes: [[batch * totalCands], [batch * totalCands]],
                            outputDTypes: [.float32, .uint32])
                    }
                }
                let ap = appendPrev.count <= 3 ? appendPrev.count : 0
                let p0 = ap >= 1 ? appendPrev[0].reshaped(batch) : Self.dummyI32
                let p1 = ap >= 2 ? appendPrev[1].reshaped(batch) : Self.dummyI32
                let p2 = ap >= 3 ? appendPrev[2].reshaped(batch) : Self.dummyI32
                let outShape = ap == 0 ? [batch] : [batch, ap + 1]
                let topKThreads = totalCands <= 512 ? 512 : 1024
                let tok = Self.runCached(
                    13, batch, totalCands, (topK << 2) | ap,
                    (hiddenRow.dim(1) << 1) | (hasMap ? 1 : 0),
                    [
                        part[0], part[1], head.unembedding, hiddenRow, head.foldWeight, latent,
                        head.foldBias, shortlist?.rows ?? part[1], p0, p1, p2,
                    ]
                ) {
                    Self.exactTopKArgmaxKernel.prepare(
                        template: [
                            ("M", totalCands), ("K_TOP", topK), ("K_DIM", hiddenRow.dim(1)),
                            ("HAS_MAP", hasMap), ("APPEND_PREV", ap),
                        ],
                        grid: (batch * topKThreads, 1, 1), threadGroup: (topKThreads, 1, 1),
                        outputShapes: [outShape], outputDTypes: [.int32])
                }[0]
                return (appendPrev.count > 3) ? stacked(appendPrev + [tok], axis: 1) : tok
            }
            let part = Self.runCached(
                12, batch, vocabCount, nPad, (groups << 14) | (8 << 10) | (bits << 4) | 1,
                [base, latent, biasInput, wInput, sInput, bInput]
            ) {
                Self.foldArgmaxPartKernel.prepare(
                    template: [
                        ("V", vocabCount), ("N_PAD", nPad), ("GROUPS", groups), ("BITS", bits),
                        ("OUT_PER_TG", 1), ("SG_PER_TG", 8),
                    ],
                    grid: (batch * groups * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[batch * groups], [batch * groups]],
                    outputDTypes: [.float32, .uint32])
            }
            let tok = Self.runCached(
                14, batch, groups, hasMap ? 1 : 0, 0,
                [part[0], part[1], shortlist?.rows ?? part[1]]
            ) {
                Self.foldArgmaxFinalKernel.prepare(
                    template: [("GROUPS", groups), ("HAS_MAP", hasMap)],
                    grid: (batch * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[batch]], outputDTypes: [.int32])
            }[0]
            return appendPrev.isEmpty ? tok : stacked(appendPrev + [tok], axis: 1)
        }
        let tok: MLXArray
        if let shortlist {
            tok = shortlist.draftTokens(base: base, latent: latent)
        } else {
            tok = argMax(draftLogits(base: base, latent: latent, head: head), axis: -1).asType(
                .int32)
        }
        return appendPrev.isEmpty ? tok : stacked(appendPrev + [tok], axis: 1)
    }

    /// Softmax on the already-refined candidates. Omitting other vocabulary
    /// rows overestimates confidence; the scores themselves approximate full draft logits.
    func draftWithRowSkip(
        base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead,
        hiddenRow: MLXArray?, shortlist: Inkling2DSparkShortlist?, step: Int,
        previousProbability: MLXArray, previousRowCount: MLXArray, parameters: MLXArray,
        appendPrev: [MLXArray] = [], gateStep: Int = 0, previousSiblingState: MLXArray? = nil
    ) -> Inkling2DSparkRowSelection {
        let c = configuration
        func fallback() -> Inkling2DSparkRowSelection {
            let ids = draftTokens(
                base: base, latent: latent, head: head, hiddenRow: hiddenRow, shortlist: shortlist,
                appendPrev: appendPrev)
            return .init(
                ids: ids, probability: Inkling2RowSkip.one, rowCount: Inkling2RowSkip.unlimited,
                siblingState: nil)
        }
        guard Self.fusedKernelsEnabled, (0 ... 3).contains(step), c.markovRank == 256,
            base.dim(0) == 1,
            base.dtype == .bfloat16, latent.dtype == .bfloat16, Self.topKRefine > 0,
            Self.dsparkBaseBits < 16, let hiddenRow,
            hiddenRow.dtype == .bfloat16, head.unembedding.dtype == .bfloat16,
            head.foldWeight.dtype == .bfloat16, head.foldBias.dtype == .bfloat16,
            hiddenRow.dim(1) == head.unembedding.dim(1), hiddenRow.dim(1) % 8 == 0,
            hiddenRow.dim(1) <= 4096, head.unembedding.dim(0) >= c.vocabularySize,
            head.foldWeight.dim(0) >= c.vocabularySize, head.foldWeight.dim(1) == 256
        else { return fallback() }
        let nPad = base.dim(1)
        let vocabCount: Int
        let groups: Int
        let bits: Int
        let w: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let foldBias: MLXArray
        let hasMap: Bool
        if let shortlist {
            guard shortlist.foldBias.dtype == .bfloat16, nPad >= shortlist.count else {
                return fallback()
            }
            vocabCount = shortlist.count
            groups = vocabCount >= 8192 ? 512 : max(1, (vocabCount + 31) / 32)
            bits = shortlist.bits
            w = shortlist.foldWeight
            scales = shortlist.foldScales
            biases = shortlist.foldBiases
            foldBias = shortlist.foldBias
            hasMap = true
        } else {
            vocabCount = c.vocabularySize
            groups = 512
            foldBias = head.foldBias
            hasMap = false
            if let wq = head.foldWeightQ, let sq = head.foldScalesQ, let bq = head.foldBiasesQ {
                bits = head.foldBits
                w = wq
                scales = sq
                biases = bq
            } else {
                bits = 16
                w = head.foldWeight
                scales = Self.dummyBF16
                biases = Self.dummyBF16
            }
        }
        let topK = Self.topKRefine
        let activeGate = (gateStep > 0 && step > 0) ? gateStep : 0
        let useFast1TPR =
            Inkling2CertifiedHead.dsparkVQActive
            && shortlist != nil && head.shortlistFoldCount == vocabCount
            && head.shortlistFoldW != nil && head.shortlistFoldScales != nil
            && (head.shortlistFoldBits == 2 || head.shortlistFoldBits == 4)
        let groupsUsed = useFast1TPR ? 256 : groups
        let sgPerTg = vocabCount >= 8192 ? 4 : 8
        let outPerTg = useFast1TPR ? 2 : (vocabCount >= 8192 ? 2 : 4)
        let totalCands = groupsUsed * outPerTg
        let tgThreads = sgPerTg * 32
        let part: [MLXArray]
        if useFast1TPR {
            let fBits = head.shortlistFoldBits
            part = Self.runCached(
                32, 1, vocabCount, nPad, (groupsUsed << 8) | (fBits << 4) | activeGate,
                [
                    base, latent, foldBias, head.shortlistFoldW!, head.shortlistFoldScales!,
                    previousRowCount, previousProbability, parameters,
                ]
            ) {
                Self.foldArgmax1TPRKernel.prepare(
                    template: [
                        ("V", vocabCount), ("N_PAD", nPad), ("GROUPS", groupsUsed),
                        ("BITS", fBits), ("GATE_STEP", activeGate), ("HOIST", Self.q2Hoist),
                    ],
                    grid: (groupsUsed * 128, 1, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[totalCands], [totalCands]], outputDTypes: [.float32, .uint32])
            }
        } else {
            let partInputs: [MLXArray] = [base, latent, foldBias, w, scales, biases]
            part = Self.runCached(
                12, 1, vocabCount, nPad,
                (groupsUsed << 14) | (sgPerTg << 10) | (bits << 4) | outPerTg, partInputs
            ) {
                let template: [(String, any KernelTemplateArg)] = [
                    ("V", vocabCount), ("N_PAD", nPad), ("GROUPS", groupsUsed), ("BITS", bits),
                    ("OUT_PER_TG", outPerTg), ("SG_PER_TG", sgPerTg),
                ]
                return Self.foldArgmaxPartKernel.prepare(
                    template: template, grid: (groupsUsed * tgThreads, 1, 1),
                    threadGroup: (tgThreads, 1, 1),
                    outputShapes: [[totalCands], [totalCands]], outputDTypes: [.float32, .uint32])
            }
        }
        let nPrev = appendPrev.count <= 3 ? appendPrev.count : 0
        let prev0 = nPrev >= 1 ? appendPrev[0].reshaped(1) : Self.dummyI32
        let prev1 = nPrev >= 2 ? appendPrev[1].reshaped(1) : Self.dummyI32
        let prev2 = nPrev >= 3 ? appendPrev[2].reshaped(1) : Self.dummyI32
        var inputs: [MLXArray] = [part[0], part[1], head.unembedding, hiddenRow]
        inputs.append(contentsOf: [
            head.foldWeight, latent, head.foldBias, shortlist?.rows ?? part[1], prev0, prev1, prev2,
        ])
        inputs.append(contentsOf: [
            previousProbability, previousRowCount, parameters,
            previousSiblingState ?? Inkling2RowSkip.emptySibling,
        ])
        let topKThreads = totalCands <= 512 ? 512 : 1024
        let out = Self.runCached(
            115, (step << 4) | activeGate, totalCands, topK,
            (hiddenRow.dim(1) << 3) | (nPrev << 1) | (hasMap ? 1 : 0), inputs
        ) {
            let template: [(String, any KernelTemplateArg)] = [
                ("M", totalCands), ("K_TOP", topK), ("K_DIM", hiddenRow.dim(1)),
                ("HAS_MAP", hasMap),
                ("APPEND_PREV", nPrev), ("STEP", step), ("GATE_STEP", activeGate),
            ]
            let tokShape = nPrev > 0 ? [1, nPrev + 1] : [1]
            let shapes: [[Int]] = [tokShape, [1], [1], [4]]
            let dtypes: [DType] = [.int32, .float32, .int32, .int32]
            return Self.rowSkipTopKKernel.prepare(
                template: template, grid: (topKThreads, 1, 1), threadGroup: (topKThreads, 1, 1),
                outputShapes: shapes, outputDTypes: dtypes)
        }
        let ids = (appendPrev.count > 3) ? stacked(appendPrev + [out[0]], axis: 1) : out[0]
        return .init(ids: ids, probability: out[1], rowCount: out[2], siblingState: out[3])
    }

    func draftWithRowSkip(
        plan: Inkling2DSparkMarkovPlan, step: Int, latent: MLXArray,
        head: Inkling2DSparkFoldedHead, previousProbability: MLXArray, previousRowCount: MLXArray,
        parameters: MLXArray, appendPrev: [MLXArray] = [], gateStep: Int = 0,
        previousSiblingState: MLXArray? = nil
    ) -> Inkling2DSparkRowSelection {
        let stepRange = step ..< (step + 1)
        if let certified = head.certified, let lower = plan.lower, let upper = plan.upper,
            let rows = plan.rows, (0 ... 3).contains(step)
        {
            let bias = addMM(head.foldBias, latent, head.foldWeight.transposed())
            let sel = certified.selectWithRowSkip(
                rows: rows[0..., stepRange, 0...].squeezed(axis: 1),
                lower: lower[0..., stepRange, 0...].squeezed(axis: 1),
                upper: upper[0..., stepRange, 0...].squeezed(axis: 1), bias: bias, step: step,
                previousProbability: previousProbability, previousRowCount: previousRowCount,
                parameters: parameters)
            let ids = appendPrev.isEmpty ? sel.ids : stacked(appendPrev + [sel.ids], axis: 1)
            return .init(
                ids: ids, probability: sel.probability, rowCount: sel.rowCount, siblingState: nil)
        }
        if let base = plan.listedLogits ?? plan.baseLogits {
            let shortlist = plan.listedLogits != nil ? head.shortlist : nil
            return draftWithRowSkip(
                base: base[0..., stepRange, 0...].squeezed(axis: 1), latent: latent, head: head,
                hiddenRow: plan.rows.map { $0[0..., stepRange, 0...].squeezed(axis: 1) },
                shortlist: shortlist, step: step, previousProbability: previousProbability,
                previousRowCount: previousRowCount, parameters: parameters, appendPrev: appendPrev,
                gateStep: gateStep, previousSiblingState: previousSiblingState)
        }
        return .init(
            ids: draftTokens(
                plan: plan, step: step, latent: latent, head: head, appendPrev: appendPrev),
            probability: Inkling2RowSkip.one, rowCount: Inkling2RowSkip.unlimited, siblingState: nil
        )
    }

    /// Greedy draft ids `[B]` int32 (or `[B, appendPrev.count + 1]`) of Markov step `step`: zero-copy
    /// step slicing (avoids `mlx-swift` single-integer `Gather` dispatches).
    func draftTokens(
        plan: Inkling2DSparkMarkovPlan, step: Int, latent: MLXArray,
        head: Inkling2DSparkFoldedHead, appendPrev: [MLXArray] = []
    ) -> MLXArray {
        let stepRange = step ..< (step + 1)
        if let shortlist = head.shortlist, let listed = plan.listedLogits {
            return draftTokens(
                base: listed[0..., stepRange, 0...].squeezed(axis: 1), latent: latent, head: head,
                hiddenRow: plan.rows.map { $0[0..., stepRange, 0...].squeezed(axis: 1) },
                shortlist: shortlist, appendPrev: appendPrev)
        }
        guard let certified = head.certified, let lower = plan.lower, let upper = plan.upper,
            let rows = plan.rows
        else {
            return draftTokens(
                base: plan.baseLogits![0..., stepRange, 0...].squeezed(axis: 1), latent: latent,
                head: head,
                hiddenRow: plan.rows.map { $0[0..., stepRange, 0...].squeezed(axis: 1) },
                appendPrev: appendPrev)
        }
        let bias = addMM(head.foldBias, latent, head.foldWeight.transposed())
        let tok = certified.select(
            rows: rows[0..., stepRange, 0...].squeezed(axis: 1),
            lower: lower[0..., stepRange, 0...].squeezed(axis: 1),
            upper: upper[0..., stepRange, 0...].squeezed(axis: 1), bias: bias)
        return appendPrev.isEmpty ? tok : stacked(appendPrev + [tok], axis: 1)
    }

    /// Zero recurrent state for `batch` rows.
    func initialMarkovState(batch: Int) -> MLXArray {
        MLXArray.zeros([batch, configuration.markovRank], dtype: dtype)
    }

    // MARK: Whole proposal (reference path)

    /// Proposes `depth` tokens for one row whose committed context K/V per
    /// layer is `contexts` (window-limited), anchor token `anchor` [1] at
    /// `position`, with `lastFeatures` [1, featureWidth] of position - 1.
    /// Returns ([depth] int32 drafts, [1, block, hidden] draft hidden).
    func propose(
        anchor: MLXArray, position: Int, lastFeatures: MLXArray,
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        target: any Inkling2DSparkTarget, head: Inkling2DSparkFoldedHead, depth: Int
    ) -> (drafts: MLXArray, hidden: MLXArray) {
        let anchors = target.dsparkNormedEmbedding(anchor.reshaped(1, 1)).reshaped(1, -1)
        let hidden = blockHidden(anchors: anchors, positions: [position], contexts: contexts)
        let plan = markovPlan(
            rows: hidden[0..., 1 ... depth, 0...], markovFeatures: markovFeatures(lastFeatures),
            head: head)
        var state = initialMarkovState(batch: 1)
        var previous = anchor.reshaped(1).asType(.int32)
        var drafts: [MLXArray] = []
        for step in 0 ..< depth {
            let next = markovStep(
                state: state, previous: previous,
                context: plan.context[0..., step ..< (step + 1), 0...].squeezed(axis: 1))
            state = next.state
            previous = draftTokens(plan: plan, step: step, latent: next.latent, head: head)
            drafts.append(previous)
        }
        return (concatenated(drafts, axis: 0), hidden)
    }

    // MARK: Loading

    /// Checkpoint names map one to one onto this module tree.
    public func load(weights: [String: MLXArray]) throws {
        let expected = Set(parameters().flattened().map(\.0))
        let provided = Set(weights.keys)
        let missing = expected.subtracting(provided)
        let unexpected = provided.subtracting(expected)
        guard missing.isEmpty, unexpected.isEmpty else {
            throw Inkling2DSparkError.weights(
                "missing \(missing.sorted().prefix(8)), unexpected \(unexpected.sorted().prefix(8))"
            )
        }
        _ = try update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(self)
        prepareDerivedWeights()
    }

    /// Loads `mtp.safetensors` from an Inkling 2 checkpoint directory.
    public static func load(directory: URL) throws -> Inkling2DSparkModel {
        let configuration = try Inkling2DSparkConfiguration.read(
            configURL: directory.appending(component: "config.json"))
        let model = Inkling2DSparkModel(configuration)
        let weights = try loadArrays(url: directory.appending(component: "mtp.safetensors"))
        try model.load(weights: weights)
        return model
    }
}
