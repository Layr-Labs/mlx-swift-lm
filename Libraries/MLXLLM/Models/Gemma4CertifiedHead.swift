// Certified-exact greedy token selection over Gemma 4's tied affine quantized
// LM head without reading the full 8-bit weight matrix.
//
// Design (all standard MLX ops, no custom Metal kernels):
//
// 1. At build time (lazy, gate-on only, never when the feature is off) the
//    affine 8-bit group-64 tied `QuantizedEmbedding` is dequantized in
//    vocabulary chunks. For every vocabulary row j we build:
//      - a 6-bit affine group-64 proxy of the dequantized row (`MLX.quantized`)
//        stored as packed codes + bf16 scales/biases (~600 MB for the 26B head:
//        554 MB codes + 46 MB scales/biases);
//      - `coef_j = ||w_j - p_j|| + GAMMA_E ||w_j|| + GAMMA_P ||p_j||` (float32,
//        rounded up), where `w_j` is the dequantized full-head row and `p_j`
//        the dequantized proxy row;
//      - `norm_j = ||w_j||` (float32, kept on the host for margins).
//    No dense bf16 weight copy is retained.
//
// 2. At select time for a single decode row (`hidden` [1, K] bf16):
//      a = quantizedMM(hidden, proxy)            (6-bit proxy logits, bf16)
//      M_j = ((coef_j * ||h|| + 0.004 * |a_j|) / (1 - 0.004)) * 1.001 + 1e-6
//    bounds the engine's pre-softcap full-head product:
//      |A_engine_j - a_j| <= M_j.
//    Endpoints a_j +/- M_j are widened by one bf16 ulp and mapped through the
//    monotone lower/upper softcap envelopes (`Inkling2CertifiedHead.Envelope`)
//    to full-logit bounds L_j <= F_j <= U_j.
//
// 3. Candidates: every row with U_j >= max_k L_k; rows below that proven lower
//    bound cannot be the maximum. The list is scanned on the host from the two
//    bound vectors (one sync); the worst-case candidate count is capped, and
//    exceeding the cap returns an uncertified selection.
//
// 4. Exact stage: the original packed 8-bit weight/scales/biases rows of the
//    candidates are gathered (`take`, padded to a multiple of 8 rows) and
//    multiplied by `quantizedMM` in the same M=1, bf16 affine 8-bit, N % 8 == 0
//    layout as the full head's `affine_qmv_fast` (the Metal `qmv_fast_impl`
//    row reduction depends only on the row and hidden vector, not on N).
//    Candidate rows are mapped through the exact softcap table, and the winner
//    must beat both the second-best candidate and the largest upper bound of
//    every excluded row by a strict safety margin. Ties and any uncertainty
//    return an uncertified selection so the caller runs the full product.
//
// 5. Only single-row greedy requests are certified in v1 (`greedy == [true]`,
//    rows == 1). Temperature-only race requests, multi-row batches, untied or
//    plain heads, other quantizations and `softcap <= 0` return an uncertified
//    selection; the caller must then run the full projection.
//
// Gate: the feature switch `DARKBLOOM_GEMMA4_CERTIFIED_HEAD` (default off) and
// `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK` live in `Gemma4Text.swift`
// (`Gemma4CertifiedHeadGate`); the head is only constructed when the gate is
// on, so gate-off never runs any of this code.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class Gemma4CertifiedHead: @unchecked Sendable {
    public struct Selection {
        /// `[1]` int32 token (only meaningful when `certified` is true).
        public let tokens: MLXArray
        /// `[1]` int32: exact engine non-finite flag (0 when certified).
        public let nonFinite: MLXArray
        /// `[2]` uint32: [rows exacted, rows re-bounded]; zeros when uncertified.
        public let candidateCounts: MLXArray
        /// True only when the token is proven equal to the full product's
        /// greedy token. When false the caller must run the full projection.
        public let certified: Bool

        public init(
            tokens: MLXArray, nonFinite: MLXArray, candidateCounts: MLXArray,
            certified: Bool = true
        ) {
            self.tokens = tokens
            self.nonFinite = nonFinite
            self.candidateCounts = candidateCounts
            self.certified = certified
        }
    }

    public struct Statistics: Equatable, Sendable {
        public var selects = 0
        public var certified = 0
        public var fallbacks = 0
        public var lastCandidates = 0
    }

    /// Proxy precision. 6-bit affine keeps the per-row residual bound small
    /// enough that the proven candidate set stays well below the vocabulary.
    public static let proxyBits = 6
    /// Default cap on proven candidates exacted in one step; above this the
    /// step falls back to the full product.
    public static let defaultCandidateCapacity = 65_536

    /// Generous fp32 accumulation/dequantization coefficient for the engine's
    /// affine qmv product and for the proxy product (K + 64 ulps of 2^-22,
    /// the same budget Inkling2CertifiedHead uses for its fp32 proxies).
    public static let gammaEngine: Float = 1e-3
    public static let gammaProxy: Float = 1e-3

    public let vocabularySize: Int
    public let columns: Int
    public let candidateCapacity: Int
    public let softcap: Float
    public let rows: Int

    private let quantizedWeight: MLXArray
    private let quantizedScales: MLXArray
    private let quantizedBiases: MLXArray
    private let proxyWeight: MLXArray
    private let proxyScales: MLXArray
    private let proxyBiases: MLXArray
    private let boundCoefficient: MLXArray
    private let weightNorm: MLXArray
    private let weightNormHost: [Float]
    public let softcapEnvelope: Inkling2CertifiedHead.Envelope
    private let softcapTable: MLXArray
    private let lowerEnvelope: MLXArray
    private let upperEnvelope: MLXArray

    private let statsLock = NSLock()
    private var _selects = 0
    private var _certified = 0
    private var _fallbacks = 0
    private var _lastCandidates = 0
    private let warmLock = NSLock()
    private var _warmed = false

    public var statistics: Statistics {
        statsLock.withLock {
            Statistics(
                selects: _selects, certified: _certified, fallbacks: _fallbacks,
                lastCandidates: _lastCandidates)
        }
    }

    public func resetStatistics() {
        statsLock.withLock {
            _selects = 0
            _certified = 0
            _fallbacks = 0
            _lastCandidates = 0
        }
    }

    /// `embedding`: the tied Gemma 4 head. Only an exact affine 8-bit
    /// group-64 `QuantizedEmbedding` with bf16 scales/biases and packed uint32
    /// weight is supported; anything else throws so the caller stays on the
    /// full projection. `softcap`: `final_logit_softcapping`; must be > 0 in
    /// v1 (0 / disabled is rejected). `candidateCapacity`: cap on proven
    /// candidates exacted per step.
    ///
    /// Builds the 6-bit proxy and bound constants over vocabulary chunks; the
    /// model's full weight arrays are read but not duplicated.
    public init(
        embedding: Embedding, softcap: Float,
        candidateCapacity: Int = Gemma4CertifiedHead.defaultCandidateCapacity
    ) throws {
        guard softcap.isFinite, softcap > 0 else {
            throw Inkling2Bytes.Failure.unsupported("certified head requires softcap > 0")
        }
        guard type(of: embedding) == QuantizedEmbedding.self,
            let packed = embedding as? QuantizedEmbedding
        else {
            throw Inkling2Bytes.Failure.unsupported("certified head needs QuantizedEmbedding")
        }
        guard packed.mode == .affine, packed.bits == 8, packed.groupSize == 64,
            packed.globalScale == nil,
            packed.weight.dtype == .uint32,
            packed.scales.dtype == .bfloat16,
            let biases = packed.biases, biases.dtype == .bfloat16
        else {
            throw Inkling2Bytes.Failure.unsupported(
                "certified head needs affine 8-bit group-64 bf16 embedding")
        }

        let vocab = packed.weight.dim(0)
        let k = packed.weight.dim(1) * 32 / 8
        guard vocab > 0, k > 0, k % 256 == 0, vocab % 8 == 0,
            packed.scales.dim(0) == vocab, packed.scales.dim(1) == k / 64,
            biases.dim(0) == vocab, biases.dim(1) == k / 64
        else {
            throw Inkling2Bytes.Failure.unsupported(
                "certified head needs vocab % 8 == 0 and K % 256 == 0")
        }

        self.vocabularySize = vocab
        self.columns = k
        self.rows = 1
        self.softcap = softcap
        self.quantizedWeight = packed.weight
        self.quantizedScales = packed.scales
        self.quantizedBiases = biases
        self.candidateCapacity = max(8, min(vocab, candidateCapacity))

        // Softcap envelope on all 65,536 bf16 patterns (GPU-evaluated).
        let cap = softcap
        let envelope = Inkling2CertifiedHead.Envelope { grid in
            let x = grid.asType(.float32)
            return tanh(x / cap) * cap
        }
        self.softcapEnvelope = envelope
        self.softcapTable = envelope.table
        self.lowerEnvelope = envelope.lower
        self.upperEnvelope = envelope.upper

        // Chunked proxy build: dequantize the 8-bit head rows, quantize a
        // 6-bit proxy of them, and accumulate per-row residual/norm bounds.
        let chunkRows = 4096
        let proxyBits = Gemma4CertifiedHead.proxyBits
        var proxyWeightChunks: [MLXArray] = []
        var proxyScalesChunks: [MLXArray] = []
        var proxyBiasesChunks: [MLXArray] = []
        var coefValues = [Float](repeating: 0, count: vocab)
        var normValues = [Float](repeating: 0, count: vocab)
        let gammaE = Gemma4CertifiedHead.gammaEngine
        let gammaP = Gemma4CertifiedHead.gammaProxy
        var start = 0
        while start < vocab {
            let end = min(vocab, start + chunkRows)
            let wChunk = packed.weight[start ..< end]
            let sChunk = packed.scales[start ..< end]
            let bChunk = biases[start ..< end]
            let w = dequantized(
                wChunk, scales: sChunk, biases: bChunk,
                groupSize: 64, bits: 8, mode: .affine, dtype: .float32)
            let wb = w.asType(.bfloat16)
            let (pw, ps, pbOpt) = MLX.quantized(
                wb, groupSize: 64, bits: proxyBits, mode: .affine)
            guard let pb = pbOpt else {
                throw Inkling2Bytes.Failure.unsupported("proxy has no biases")
            }
            let p = dequantized(
                pw, scales: ps, biases: pb,
                groupSize: 64, bits: proxyBits, mode: .affine, dtype: .float32)
            let diff = w - p
            let dSq = sum(diff * diff, axis: -1)
            let nwSq = sum(w * w, axis: -1)
            let npSq = sum(p * p, axis: -1)
            let stacked = concatenated([dSq, nwSq, npSq], axis: 0)
            let values = stacked.asArray(Float.self)
            let chunk = end - start
            guard values.count == 3 * chunk else {
                throw Inkling2Bytes.Failure.unsupported("proxy norm shape mismatch")
            }
            for i in 0 ..< chunk {
                let dRaw = values[i]
                let nwRaw = values[chunk + i]
                let npRaw = values[2 * chunk + i]
                guard dRaw.isFinite, nwRaw.isFinite, npRaw.isFinite,
                    dRaw >= 0, nwRaw >= 0, npRaw >= 0
                else {
                    throw Inkling2Bytes.Failure.unsupported(
                        "non-finite weight row in certified head")
                }
                let d = sqrt(Double(dRaw)) * 1.001 + 1e-6
                let nw = sqrt(Double(nwRaw)) * 1.001 + 1e-6
                let np = sqrt(Double(npRaw)) * 1.001 + 1e-6
                let coef = (d + Double(gammaE) * nw + Double(gammaP) * np) * 1.001 + 1e-6
                let coefF = Float(coef)
                let normF = Float(nw)
                guard coefF.isFinite, normF.isFinite else {
                    throw Inkling2Bytes.Failure.unsupported("bound overflow in certified head")
                }
                coefValues[start + i] = coefF.nextUp
                normValues[start + i] = normF.nextUp
            }
            proxyWeightChunks.append(pw)
            proxyScalesChunks.append(ps)
            proxyBiasesChunks.append(pb)
            start = end
        }

        let concatenatedWeight = concatenated(proxyWeightChunks, axis: 0)
        let concatenatedScales = concatenated(proxyScalesChunks, axis: 0)
        let concatenatedBiases = concatenated(proxyBiasesChunks, axis: 0)
        let coefArray = MLXArray(coefValues)
        let normArray = MLXArray(normValues)
        eval(
            concatenatedWeight, concatenatedScales, concatenatedBiases,
            coefArray, normArray)
        self.proxyWeight = concatenatedWeight
        self.proxyScales = concatenatedScales
        self.proxyBiases = concatenatedBiases
        self.boundCoefficient = coefArray
        self.weightNorm = normArray
        self.weightNormHost = normValues
    }

    private func uncertified() -> Selection {
        statsLock.withLock {
            _selects += 1
            _fallbacks += 1
            _lastCandidates = 0
        }
        return Selection(
            tokens: MLXArray.zeros([1], dtype: .int32),
            nonFinite: MLXArray.zeros([1], dtype: .int32),
            candidateCounts: MLXArray.zeros([2], dtype: .uint32),
            certified: false)
    }

    private func certifiedSelection(token: Int, exacted: Int) -> Selection {
        statsLock.withLock {
            _selects += 1
            _certified += 1
            _lastCandidates = exacted
        }
        return Selection(
            tokens: MLXArray([Int32(token)]),
            nonFinite: MLXArray([Int32(0)]),
            candidateCounts: MLXArray([UInt32(exacted), UInt32(0)]),
            certified: true)
    }

    /// Overflow-safe upper bound of `||h||_2`, +inf for non-finite or >1e30
    /// elements (which forces the caller onto the full product).
    static func upperNorm(_ hidden: MLXArray) -> MLXArray {
        let h = hidden.asType(.float32)
        let peak = abs(h).max(axis: -1)
        let scale = which(peak .> 0, peak, MLXArray(Float(1)))
        let norm =
            scale * sqrt(sum(square(h / scale.expandedDimensions(axis: -1)), axis: -1))
            * Float(1.001)
        let bad = logicalOr(logicalOr(isNaN(norm), isInf(norm)), peak .> Float(1e30))
        return which(bad, MLXArray(Float.infinity), norm)
    }

    /// Greedy selection for one decode row. `hidden`: `[1, K]` bf16.
    /// Any unsupported geometry, non-finite hidden, race row, or unproven
    /// margin returns `Selection(certified: false)`.
    public func select(
        _ hidden: MLXArray, greedy: [Bool], temperature: MLXArray?, noise: MLXArray?
    ) -> Selection {
        guard hidden.ndim == 2, hidden.dim(0) == 1, hidden.dim(1) == columns,
            hidden.dtype == .bfloat16, greedy.count == 1, greedy[0]
        else {
            return uncertified()
        }

        let normArr = Self.upperNorm(hidden)
        let normHost = normArr.reshaped([1]).asArray(Float.self)
        guard let hnorm = normHost.first, hnorm.isFinite, hnorm >= 0 else {
            return uncertified()
        }

        let hidden3D = hidden.reshaped([1, 1, columns])
        let proxyBits = Gemma4CertifiedHead.proxyBits

        // Stage 1: proxy logits and full-logit interval bounds.
        let proxyRaw = quantizedMM(
            hidden3D, proxyWeight, scales: proxyScales, biases: proxyBiases,
            transpose: true, groupSize: 64, bits: proxyBits, mode: .affine)
        let a = proxyRaw.reshaped([vocabularySize]).asType(.float32)
        let coef = boundCoefficient
        // Two bf16 roundings (the engine's full product and the proxy
        // product) plus the fp32 accumulations: with r = 2^-8 per rounding,
        // |A_engine - a| <= coef*||h||*(1 + r) + 2r*|a|/(1 - r). Use r' = 0.004.
        let radius =
            (coef * hnorm * Float(1.004) + Float(0.008) * abs(a) / Float(1 - 0.004))
            * Float(1.001) + Float(1e-6)
        let rMin = a - radius
        let rMax = a + radius
        // One extra bf16 ulp outward on both endpoints.
        let pad = maximum(abs(rMin), abs(rMax)) * Float(0.008) + Float(1e-6)
        let rMinW = rMin - pad
        let rMaxW = rMax + pad
        let loBits = rMinW.asType(.bfloat16).view(dtype: .uint16).asType(.int32)
        let hiBits = rMaxW.asType(.bfloat16).view(dtype: .uint16).asType(.int32)
        let lower = lowerEnvelope[loBits]
        let upper = upperEnvelope[hiBits]

        // One host sync for both bound vectors.
        let boundHost = concatenated(
            [upper.reshaped([vocabularySize]), lower.reshaped([vocabularySize])], axis: 0
        ).asArray(Float.self)
        guard boundHost.count == 2 * vocabularySize else { return uncertified() }
        var upperHost = [Float](repeating: 0, count: vocabularySize)
        var lowerHost = [Float](repeating: 0, count: vocabularySize)
        var bestLower = -Float.infinity
        for j in 0 ..< vocabularySize {
            let u = boundHost[j]
            let l = boundHost[vocabularySize + j]
            guard u.isFinite, l.isFinite else { return uncertified() }
            upperHost[j] = u
            lowerHost[j] = l
            if l > bestLower { bestLower = l }
        }
        guard bestLower.isFinite else { return uncertified() }

        // Proven candidates: every row whose upper bound reaches the best
        // proven lower bound. Excluded rows are all at or below `excludedMax`.
        var ids: [Int32] = []
        var excludedMax = -Float.infinity
        ids.reserveCapacity(min(vocabularySize, candidateCapacity))
        for j in 0 ..< vocabularySize {
            if upperHost[j] >= bestLower {
                guard ids.count < candidateCapacity else { return uncertified() }
                ids.append(Int32(j))
            } else if upperHost[j] > excludedMax {
                excludedMax = upperHost[j]
            }
        }
        guard !ids.isEmpty else { return uncertified() }
        let actualCount = ids.count
        // Pad to a multiple of 8 so the gathered product keeps the full head's
        // `affine_qmv_fast` kernel template (N % 8 == 0).
        while ids.count % 8 != 0 { ids.append(ids[0]) }
        let idArray = MLXArray(ids)

        // Exact stage: gather the original packed 8-bit rows and run the same
        // affine bf16 quantizedMM (M=1, N multiple of 8 -> qmv_fast family).
        let wExact = take(quantizedWeight, idArray, axis: 0)
        let sExact = take(quantizedScales, idArray, axis: 0)
        let bExact = take(quantizedBiases, idArray, axis: 0)
        let exactRaw = quantizedMM(
            hidden3D, wExact, scales: sExact, biases: bExact,
            transpose: true, groupSize: 64, bits: 8, mode: .affine)
        let exactBf = exactRaw.reshaped([ids.count])
        let exactBits = exactBf.view(dtype: .uint16).asType(.int32)
        let exactLogit = softcapTable[exactBits]
        let valHost = exactLogit.asArray(Float.self)
        guard valHost.count == ids.count else { return uncertified() }

        // Winner: highest exact logit; ties go to the lowest vocabulary index.
        var win = 0
        var best = valHost[0]
        for j in 1 ..< actualCount {
            let v = valHost[j]
            guard v.isFinite else { return uncertified() }
            if v > best || (v == best && ids[j] < ids[win]) {
                best = v
                win = j
            }
        }
        guard best.isFinite else { return uncertified() }

        // Containment sanity check: the exact candidate logit must lie inside
        // its stage-1 interval; otherwise arithmetic or softcap does not match
        // the envelope and the step falls back.
        for j in 0 ..< actualCount {
            let idx = Int(ids[j])
            let v = valHost[j]
            guard v.isFinite else { return uncertified() }
            let tol = Float(1e-4) + Float(0.002) * max(abs(v), Float(1))
            if v < lowerHost[idx] - tol || v > upperHost[idx] + tol {
                return uncertified()
            }
        }

        // Safety margins in full-logit units.
        let slackWin = Float(1e-4) * weightNormHost[Int(ids[win])] * hnorm + Float(1e-5)
        let softMargin = Float(0.001) * max(abs(best), Float(1)) + Float(1e-4)
        let winnerLower = best - slackWin
        var competitor = excludedMax
        for j in 0 ..< actualCount where j != win {
            let slackJ = Float(1e-4) * weightNormHost[Int(ids[j])] * hnorm + Float(1e-5)
            let bound = valHost[j] + slackJ
            guard bound.isFinite else { return uncertified() }
            if bound > competitor { competitor = bound }
        }
        if competitor.isFinite {
            guard winnerLower - competitor > softMargin else { return uncertified() }
        } else if competitor.isNaN {
            return uncertified()
        }
        return certifiedSelection(token: Int(ids[win]), exacted: actualCount)
    }

    /// Compiles/loads every fixed-shape kernel this head uses with one greedy
    /// selection on a deterministic row. Does no work unless the head was
    /// constructed (gate on).
    public func warm() {
        let already = warmLock.withLock { () -> Bool in
            if _warmed { return true }
            _warmed = true
            return false
        }
        if already { return }
        // Row 0's own dequantized weight is the hidden row: its full-product
        // logit is ||w_0||^2, far above the other rows, so the warm-up walks
        // the proxy, bound, candidate and exact-stage kernels (it is a
        // synthetic warm-up only and its counters are head-local).
        let w0 = dequantized(
            quantizedWeight[0 ..< 1], scales: quantizedScales[0 ..< 1],
            biases: quantizedBiases[0 ..< 1],
            groupSize: 64, bits: 8, mode: .affine, dtype: .float32)
        let hidden = w0.asType(.bfloat16).reshaped([1, columns])
        let greedySel = select(hidden, greedy: [true], temperature: nil, noise: nil)
        eval(greedySel.tokens, greedySel.nonFinite, greedySel.candidateCounts)
        resetStatistics()
    }
}
