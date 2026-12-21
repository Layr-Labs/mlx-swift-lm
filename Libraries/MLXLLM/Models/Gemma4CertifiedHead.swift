// Certified-exact token selection over Gemma 4's tied affine quantized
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
// 2. At select time for one or more decode rows (`hidden` [R, K] bf16, R <= 8
//    and below the MLX qmv row limit for this chip):
//      a = quantizedMM(hidden, proxy)            (6-bit proxy logits, bf16)
//      M_j = (coef_j * ||h|| * 1.004 + 0.008 * |a_j| / (1 - 0.004)) * 1.001 + 1e-6
//    bounds the engine's pre-softcap full-head product:
//      |A_engine_j - a_j| <= M_j.
//    Endpoints a_j +/- M_j are widened outward and mapped through the
//    monotone lower/upper softcap envelopes (`Inkling2CertifiedHead.Envelope`)
//    to full-logit bounds L_j <= F_j <= U_j. Greedy rows score on `F`; a
//    temperature-only sampled row (`greedy == false`) scores on
//    `s = F / T - ln(noise)`, the log of the sampler's `softmax(F / T) / noise`
//    race, with the score-interval widening used by Inkling2's certified race.
//
// 3. Candidates per row: every row with `sHi >= bestLower - margin` (greedy
//    rows have margin 0 and `sHi` is the envelope upper bound; sampled rows add
//    the log-score margin covering exp/softmax/division rounding). Rows below
//    that proven lower bound cannot win. The union of candidates across rows
//    is capped at `candidateCapacity`; exceeding the cap returns an uncertified
//    selection rather than truncating the proof.
//
// 4. Exact stage: the original packed 8-bit weight/scales/biases rows of the
//    candidate union are gathered once (`take`, padded to a multiple of 8
//    rows) and multiplied by `quantizedMM` with the same row count R, hidden
//    layout and affine 8-bit group-64 bf16 layout as the full head, so each
//    (row, vocab row) runs the same kernel template and row reduction. Every
//    candidate's exact logit must lie in its stage-1 interval, every value and
//    bound must be finite, and each row's winner must beat its runner-up and
//    the largest excluded upper bound by its slack/margin. Same-row ties,
//    near-ties, uncertainty or unsupported geometry return an uncertified
//    selection so the caller runs the full projection for the whole step.
//
// 5. v1-compatible default: when the optional multi-row / temperature gates
//    are off, only single-row greedy requests are certified (`greedy ==
//    [true]`, rows == 1); the model's gate checks those flags before calling
//    here. This file accepts the shapes the model offers and validates every
//    numerical precondition itself.
//
// Gate: `DARKBLOOM_GEMMA4_CERTIFIED_HEAD` (default off),
// `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_MULTI_ROW` and
// `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_TEMPERATURE` (default off) and
// `DARKBLOOM_GEMMA4_CERTIFIED_HEAD_FORCE_FALLBACK` live in `Gemma4Text.swift`
// (`Gemma4CertifiedHeadGate`); the head is only constructed when the gate is
// on, so gate-off never runs any of this code.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class Gemma4CertifiedHead: @unchecked Sendable {
    public struct Selection {
        /// `[rows]` int32 tokens (only meaningful when `certified` is true).
        public let tokens: MLXArray
        /// `[rows]` int32: exact engine non-finite flag (zeros when certified).
        public let nonFinite: MLXArray
        /// `[2]` uint32: [distinct candidate rows exacted, padded rows]; zeros
        /// when uncertified.
        public let candidateCounts: MLXArray
        /// True only when every row's token is proven equal to the full
        /// product's draw. When false the caller must run the full projection.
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
    /// Largest decode batch the certified seam can certify (T3-F's batch
    /// decode range). The effective limit is also capped by the device's MLX
    /// qmv row limit for this head geometry; unknown chips stay at one row.
    public static let maximumBatchRows = 8

    /// Containment check slack in full-logit units: the stage-1 interval is a
    /// proven two-sided bound for both the full head and the exact stage, so the
    /// exact table value must lie inside it with only floating-point comparison
    /// room. Kept tiny rather than proportional to the logit.
    public static let containmentTolerance: Double = 1e-5

    /// Higham fp32 dot-product accumulation coefficient for K terms plus the
    /// dequantization/row-reduction allowance: (K + 64) * 2^-22 / (1 - ...),
    /// matching Inkling2CertifiedHead per-K proxy budget. Derived per K instead
    /// of a fixed 1e-3 so larger hidden widths (for example K=5376) stay inside
    /// the proven bound.
    static func gammaValue(columns: Int) -> Double {
        guard columns > 0 else { return .infinity }
        let terms = Double(columns + 64)
        let raw = terms * 0x1p-22
        guard raw > 0, raw < 0.5 else { return .infinity }
        return raw / (1 - raw)
    }

    /// Log-score margin used by Inkling2's certified race: covers `fast::exp`
    /// (`(3 + 2|y|) ulp`) and the product/division/score roundings for
    /// `|y| <= 2 * softcap / T`, plus the 1e-3 log-unit safety floor.
    static func raceMargin(temperature: Double, softcap: Double) -> Double {
        guard temperature.isFinite, temperature > 0, softcap.isFinite, softcap > 0 else {
            return .nan
        }
        return 1e-3 + 4 * 0x1p-23 * (3 + 8 * softcap / temperature)
    }

    public let vocabularySize: Int
    public let columns: Int
    public let candidateCapacity: Int
    public let softcap: Float
    /// Maximum rows this head certifies on the current device (1 on an
    /// unknown chip or geometry, otherwise up to `maximumBatchRows` below the
    /// MLX qmv batch limit for this hidden/vocabulary geometry).
    public let rows: Int

    private let quantizedWeight: MLXArray
    private let quantizedScales: MLXArray
    private let quantizedBiases: MLXArray
    private let proxyWeight: MLXArray
    private let proxyScales: MLXArray
    private let proxyBiases: MLXArray
    private let boundCoefficient: MLXArray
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

    /// Process-cached device architecture and default-device kind, matching
    /// MLX once-per-process environment/device read (device.cpp).
    /// MLX_METAL_GPU_ARCH is honored when set before first use; tests can inject
    /// an architecture through the pure overloads below.
    static let cachedDeviceIsGPU: Bool = Device.defaultDevice().deviceType == .gpu
    static let cachedArchitecture: String = resolvedArchitecture(
        environment: ProcessInfo.processInfo.environment,
        deviceArchitecture: GPU.deviceInfo().architecture)

    static func resolvedArchitecture(
        environment: [String: String], deviceArchitecture: @autoclosure () -> String
    ) -> String {
        let forced = environment["MLX_METAL_GPU_ARCH"] ?? ""
        return forced.isEmpty ? deviceArchitecture() : forced
    }

    /// MLX get_qmv_batch_limit for transposed quantizedMM(x, w) with these
    /// hidden/vocabulary dimensions (backend/metal/quantized.cpp). The full
    /// head runs the vector kernels while M < limit; M >= limit switches to the
    /// matrix-multiply kernels, whose arithmetic differs. MLX parses the last
    /// three characters (two-digit generation + device class letter) and caches
    /// the architecture once per process. Unrecognized architectures return 2
    /// so single-row (M = 1 < 2) stays available while multi-row fails closed.
    static func qmvVectorLimit(columns: Int, vocabulary: Int) -> Int {
        qmvVectorLimit(columns: columns, vocabulary: vocabulary, architecture: cachedArchitecture)
    }

    static func qmvVectorLimit(columns: Int, vocabulary: Int, architecture: String) -> Int {
        guard architecture.hasPrefix("applegpu_g") else { return 2 }
        let chars = Array(architecture)
        guard chars.count >= 3 else { return 2 }
        func digit(_ character: Character) -> Int? {
            guard let ascii = character.asciiValue, ascii >= 48, ascii <= 57 else { return nil }
            return Int(ascii - 48)
        }
        guard let tens = digit(chars[chars.count - 3]),
            let ones = digit(chars[chars.count - 2]),
            chars[chars.count - 1].isLetter
        else { return 2 }
        let generation = tens * 10 + ones
        let deviceClass = chars[chars.count - 1]
        let d = columns
        let o = vocabulary
        if generation >= 17 && deviceClass != "d" {
            if d <= 2048 && o <= 2048 { return 33 }
            if d <= 4096 && o <= 4096 { return 25 }
            return 13
        }
        if generation >= 15 && deviceClass != "d" {
            if d <= 2048 && o <= 2048 { return 13 }
            if d <= 4096 && o <= 4096 { return 15 }
            return 13
        }
        if generation >= 13 {
            if deviceClass == "d" {
                if d <= 2048 && o <= 2048 { return 32 }
                if d <= 4096 && o <= 4096 { return 18 }
                return 12
            }
            if d <= 2048 && o <= 2048 { return 14 }
            if d <= 4096 && o <= 4096 { return 10 }
            return (generation == 13 && deviceClass == "s") ? 7 : 6
        }
        if deviceClass == "d" {
            if d <= 2048 && o <= 2048 { return 32 }
            if d <= 4096 && o <= 4096 { return 18 }
            return 12
        }
        if d <= 2048 && o <= 2048 { return 18 }
        if d <= 4096 && o <= 4096 { return 12 }
        return 10
    }

    /// Rows that keep the full head on the vector kernels (M < qmvVectorLimit):
    /// never above 8; unknown chips or a non-GPU default device stay at 1.
    static func safeBatchRows(columns: Int, vocabulary: Int) -> Int {
        safeBatchRows(
            columns: columns, vocabulary: vocabulary,
            architecture: cachedArchitecture, isGPU: cachedDeviceIsGPU)
    }

    static func safeBatchRows(
        columns: Int, vocabulary: Int, architecture: String, isGPU: Bool
    ) -> Int {
        guard isGPU else { return 1 }
        let limit = qmvVectorLimit(
            columns: columns, vocabulary: vocabulary, architecture: architecture)
        guard limit > 2 else { return 1 }
        var allowed = min(Gemma4CertifiedHead.maximumBatchRows, limit - 1)
        // At M == 8, an aligned output width of 2048...8192 rows makes MLX NAX
        // split-K quantized matmul route eligible (tiles * 2 <= 256,
        // M * N >= 16384) instead of dispatch_qmv; cap this geometry at 7 so the
        // exact stage gathered-row layout stays on the full head kernel.
        if allowed >= 8, columns % 64 == 0, vocabulary % 64 == 0,
            vocabulary >= 2048, vocabulary <= 8192
        {
            allowed = 7
        }
        return allowed
    }

    /// Bound-consistent slack between the exact-stage logit and the full-head
    /// logit for one row: two fp32 products each within gamma*||w||*||h||, and
    /// softcap is 1-Lipschitz. The stage-1 interval already covers either one.
    static func exactSlack(columns: Int, weightNorm: Double, hiddenNorm: Double) -> Double {
        2 * gammaValue(columns: columns) * weightNorm * hiddenNorm
    }

    /// Exact-stage route guard: the gathered product must stay on the vector
    /// kernels for both the full vocabulary and the padded gathered width, and
    /// the padded width must stay off the 64-row NAX split-K route.
    static func exactStageRouteAllowed(
        rowCount: Int, columns: Int, vocabulary: Int, paddedCount: Int,
        architecture: String
    ) -> Bool {
        rowCount
            < qmvVectorLimit(columns: columns, vocabulary: vocabulary, architecture: architecture)
            && rowCount
                < qmvVectorLimit(
                    columns: columns, vocabulary: paddedCount, architecture: architecture)
            && paddedCount % 64 != 0
    }

    /// `embedding`: the tied Gemma 4 head. Only an exact affine 8-bit
    /// group-64 `QuantizedEmbedding` with bf16 scales/biases and packed uint32
    /// weight is supported; anything else throws so the caller stays on the
    /// full projection. `softcap`: `final_logit_softcapping`; must be > 0 in
    /// v1 (0 / disabled is rejected). `candidateCapacity`: cap on proven
    /// candidates exacted per step. `softcapTransform`: the engine's own
    /// softcap closure on a bf16 grid; when nil the raw float32
    /// `tanh(x / cap) * cap` is tabulated (direct-head tests).
    ///
    /// Builds the 6-bit proxy and bound constants over vocabulary chunks; the
    /// model's full weight arrays are read but not duplicated.
    public init(
        embedding: Embedding, softcap: Float,
        candidateCapacity: Int = Gemma4CertifiedHead.defaultCandidateCapacity,
        softcapTransform: ((MLXArray) -> MLXArray)? = nil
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

        guard packed.weight.ndim == 2, packed.scales.ndim == 2, biases.ndim == 2 else {
            throw Inkling2Bytes.Failure.unsupported(
                "certified head needs rank-2 weight/scales/biases")
        }
        let vocab = packed.weight.dim(0)
        let k = packed.weight.dim(1) * 32 / 8
        let gamma = Gemma4CertifiedHead.gammaValue(columns: k)
        guard gamma.isFinite, gamma > 0 else {
            throw Inkling2Bytes.Failure.unsupported(
                "certified head hidden width exceeds bound budget")
        }
        guard vocab > 0, k > 0, k % 256 == 0, vocab % 8 == 0,
            packed.scales.dim(0) == vocab, packed.scales.dim(1) == k / 64,
            biases.dim(0) == vocab, biases.dim(1) == k / 64
        else {
            throw Inkling2Bytes.Failure.unsupported(
                "certified head needs vocab % 8 == 0 and K % 256 == 0")
        }

        self.vocabularySize = vocab
        self.columns = k
        self.rows = Gemma4CertifiedHead.safeBatchRows(columns: k, vocabulary: vocab)
        self.softcap = softcap
        self.quantizedWeight = packed.weight
        self.quantizedScales = packed.scales
        self.quantizedBiases = biases
        self.candidateCapacity = max(8, min(vocab, candidateCapacity))

        // Softcap envelope on all 65,536 bf16 patterns (GPU-evaluated). The
        // model passes its compiled engine transform so the envelope bounds the
        // exact function the full projection applies; direct head construction
        // uses the raw float32 body.
        let cap = softcap
        let transform: (MLXArray) -> MLXArray
        if let softcapTransform {
            transform = softcapTransform
        } else {
            transform = { grid in
                let x = grid.asType(.float32)
                return tanh(x / cap) * cap
            }
        }
        let envelope = Inkling2CertifiedHead.Envelope(transform)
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
        let gammaE = gamma
        let gammaP = gamma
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
                let coef = (d + gammaE * nw + gammaP * np) * 1.001 + 1e-6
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
        eval(concatenatedWeight, concatenatedScales, concatenatedBiases, coefArray)
        self.proxyWeight = concatenatedWeight
        self.proxyScales = concatenatedScales
        self.proxyBiases = concatenatedBiases
        self.boundCoefficient = coefArray
        self.weightNormHost = normValues
    }

    private func uncertified(rows: Int) -> Selection {
        let count = max(1, rows)
        statsLock.withLock {
            _selects += 1
            _fallbacks += 1
            _lastCandidates = 0
        }
        return Selection(
            tokens: MLXArray.zeros([count], dtype: .int32),
            nonFinite: MLXArray.zeros([count], dtype: .int32),
            candidateCounts: MLXArray.zeros([2], dtype: .uint32),
            certified: false)
    }

    private func certifiedSelection(tokens: [Int32], exacted: Int, padded: Int) -> Selection {
        statsLock.withLock {
            _selects += 1
            _certified += 1
            _lastCandidates = exacted
        }
        return Selection(
            tokens: MLXArray(tokens),
            nonFinite: MLXArray.zeros([tokens.count], dtype: .int32),
            candidateCounts: MLXArray([UInt32(exacted), UInt32(padded)]),
            certified: true)
    }

    /// Overflow-safe upper bound of `||h||_2` per row, +inf for non-finite or
    /// >1e30 elements (which forces the caller onto the full product).
    static func upperNorm(_ hidden: MLXArray) -> MLXArray {
        let h = hidden.asType(.float32)
        let rowCount = h.dim(0)
        let peak = abs(h).max(axis: -1)
        let scale = which(peak .> 0, peak, MLXArray.ones([rowCount], dtype: .float32))
        let norm =
            scale * sqrt(sum(square(h / scale.expandedDimensions(axis: -1)), axis: -1))
            * Float(1.001)
        let bad = logicalOr(logicalOr(isNaN(norm), isInf(norm)), peak .> Float(1e30))
        return which(bad, MLXArray(Float.infinity), norm)
    }

    /// Certifies every row of one decode step. `hidden`: `[R, K]` bf16,
    /// `1 <= R <= rows`; `greedy`: one flag per row; sampled rows read the
    /// sampler's own `[R, 1]` temperature divisor (nil means 1) and `[R, V]`
    /// Exp(1) noise (`noise` may be nil only when every row is greedy). Any
    /// unsupported geometry, non-finite value, invalid temperature/noise, cap
    /// overflow or unproven margin returns `Selection(certified: false)` for
    /// the whole step so the caller runs the full projection unchanged.
    public func select(
        _ hidden: MLXArray, greedy: [Bool], temperature: MLXArray?, noise: MLXArray?
    ) -> Selection {
        let rowCount = greedy.count
        guard Self.cachedDeviceIsGPU, rowCount >= 1, rowCount <= rows,
            hidden.ndim == 2, hidden.dim(0) == rowCount, hidden.dim(1) == columns,
            hidden.dtype == .bfloat16, hidden.strides.count == 2,
            hidden.strides[0] == columns, hidden.strides[1] == 1
        else {
            return uncertified(rows: rowCount)
        }

        let sampled = greedy.contains(false)
        let noiseArray: MLXArray?
        if sampled {
            guard let noise else { return uncertified(rows: rowCount) }
            guard noise.dtype == .float32, noise.ndim == 2,
                noise.dim(0) == rowCount, noise.dim(1) == vocabularySize
            else {
                return uncertified(rows: rowCount)
            }
            noiseArray = noise
        } else {
            noiseArray = nil
        }
        if let temperature {
            guard temperature.dtype == .float32, temperature.size == rowCount else {
                return uncertified(rows: rowCount)
            }
        }

        // Row norms (and the sampler's divisor for sampled rows) in one sync.
        let normArr = Self.upperNorm(hidden)
        let temperatureValues: [Float]
        let normValues: [Float]
        if sampled, let temperature {
            let tempFlat = temperature.reshaped([rowCount])
            let host = concatenated([normArr, tempFlat], axis: 0).asArray(Float.self)
            guard host.count == 2 * rowCount else { return uncertified(rows: rowCount) }
            normValues = Array(host[0 ..< rowCount])
            temperatureValues = Array(host[rowCount ..< 2 * rowCount])
        } else {
            let host = normArr.asArray(Float.self)
            guard host.count == rowCount else { return uncertified(rows: rowCount) }
            normValues = host
            temperatureValues = [Float](repeating: 1, count: rowCount)
        }
        for r in 0 ..< rowCount {
            guard normValues[r].isFinite, normValues[r] >= 0 else {
                return uncertified(rows: rowCount)
            }
            if !greedy[r] {
                let t = temperatureValues[r]
                guard t.isFinite, t >= 1e-5,
                    Self.raceMargin(temperature: Double(t), softcap: Double(softcap)).isFinite
                else {
                    return uncertified(rows: rowCount)
                }
            }
        }

        // Stage 1: proxy logits and full-logit interval bounds for every row.
        let hidden3D = hidden.reshaped([rowCount, 1, columns])
        let proxyBits = Gemma4CertifiedHead.proxyBits
        let proxyRaw = quantizedMM(
            hidden3D, proxyWeight, scales: proxyScales, biases: proxyBiases,
            transpose: true, groupSize: 64, bits: proxyBits, mode: .affine)
        let a = proxyRaw.reshaped([rowCount, vocabularySize]).asType(.float32)
        let normColumn = MLXArray(normValues).reshaped([rowCount, 1])
        let coefRow = boundCoefficient.expandedDimensions(axis: 0)
        let radius =
            (coefRow * normColumn * Float(1.004) + Float(0.008) * abs(a) / Float(1 - 0.004))
            * Float(1.001) + Float(1e-6)
        let rMin = a - radius
        let rMax = a + radius
        let pad = maximum(abs(rMin), abs(rMax)) * Float(0.008) + Float(1e-6)
        let loBits = (rMin - pad).asType(.bfloat16).view(dtype: .uint16).asType(.int32)
        let hiBits = (rMax + pad).asType(.bfloat16).view(dtype: .uint16).asType(.int32)
        let lower = lowerEnvelope[loBits]
        let upper = upperEnvelope[hiBits]

        // Score bounds: greedy rows score on F; sampled rows score on
        // F / T - ln(noise) with Inkling2's score-kernel widening.
        var scoreLo = lower
        var scoreHi = upper
        var logNoise: MLXArray?
        if sampled, let noiseArray {
            let ln = log(noiseArray)
            logNoise = ln
            let divisor = MLXArray(temperatureValues).reshaped([rowCount, 1])
            let aDiv = lower / divisor
            let bDiv = upper / divisor
            let raceLo =
                (aDiv - ln)
                - (abs(aDiv) + abs(ln)) * Float(1e-5) - Float(1e-6)
            let raceHiRaw =
                (bDiv - ln)
                + (abs(bDiv) + abs(ln)) * Float(1e-5) + Float(1e-6)
            let negativeInfinity = MLXArray(-Float.infinity)
            let raceHi = which(bDiv .== negativeInfinity, negativeInfinity, raceHiRaw)
            let greedyMask = MLXArray(greedy).reshaped([rowCount, 1])
            scoreLo = which(greedyMask, lower, raceLo)
            scoreHi = which(greedyMask, upper, raceHi)
        }

        // Read the upper-score bounds, per-row best lower score and validity
        // in one sync.
        let bestLoArr = scoreLo.max(axis: -1)
        var badElements = logicalOr(
            logicalOr(isNaN(scoreLo), isNaN(scoreHi)),
            logicalOr(isInf(scoreLo), isInf(scoreHi)))
        let badRange = logicalOr(
            logicalOr(isNaN(rMin), isNaN(rMax)),
            logicalOr(isInf(rMin), isInf(rMax)))
        badElements = logicalOr(badElements, badRange)
        if sampled, let noiseArray {
            // The sampler's Exp(1) noise is floored at 2^-33 and is at most
            // about 16.6; accept a generous [2^-33, 2^24] window so the
            // softmax/noise arithmetic cannot leave the score-margin proof.
            let badNoise = logicalOr(
                logicalOr(isNaN(noiseArray), isInf(noiseArray)),
                logicalOr(
                    noiseArray .< Float(0x1p-33), noiseArray .> Float(0x1p24)))
            badElements = logicalOr(badElements, badNoise)
        }
        let badArr = any(badElements, axis: -1)
        let boundCount = rowCount * vocabularySize
        let scorePacked = concatenated(
            [
                scoreHi.reshaped([-1]), bestLoArr, badArr.asType(.float32),
            ], axis: 0
        ).asArray(Float.self)
        guard scorePacked.count == boundCount + 2 * rowCount else {
            return uncertified(rows: rowCount)
        }
        let scoreHiHost = Array(scorePacked[0 ..< boundCount])
        var bestLowerHost = [Double](repeating: 0, count: rowCount)
        for r in 0 ..< rowCount {
            let value = scorePacked[boundCount + r]
            let bad = scorePacked[boundCount + rowCount + r]
            guard value.isFinite, bad == 0 else { return uncertified(rows: rowCount) }
            bestLowerHost[r] = Double(value)
        }

        // Proven candidates per row, union cap, excluded upper bounds.
        var margins = [Double](repeating: 0, count: rowCount)
        for r in 0 ..< rowCount where !greedy[r] {
            let margin = Self.raceMargin(
                temperature: Double(temperatureValues[r]), softcap: Double(softcap))
            guard margin.isFinite else { return uncertified(rows: rowCount) }
            margins[r] = margin
        }
        var perRowIds: [[Int32]] = []
        perRowIds.reserveCapacity(rowCount)
        var excludedMax = [Double](repeating: -Double.infinity, count: rowCount)
        var unionIndex = [Int32: Int]()
        for r in 0 ..< rowCount {
            let threshold = bestLowerHost[r] - margins[r]
            var ids: [Int32] = []
            var excluded = -Double.infinity
            let base = r * vocabularySize
            for j in 0 ..< vocabularySize {
                let hi = Double(scoreHiHost[base + j])
                guard hi.isFinite else { return uncertified(rows: rowCount) }
                if hi >= threshold {
                    let id = Int32(j)
                    ids.append(id)
                    if unionIndex[id] == nil {
                        guard unionIndex.count < candidateCapacity else {
                            return uncertified(rows: rowCount)
                        }
                        unionIndex[id] = unionIndex.count
                    }
                } else if hi > excluded {
                    excluded = hi
                }
            }
            guard !ids.isEmpty else { return uncertified(rows: rowCount) }
            perRowIds.append(ids)
            excludedMax[r] = excluded
        }
        let unionIds = unionIndex.keys.sorted()
        let actualUnion = unionIds.count
        var position = [Int32: Int](minimumCapacity: unionIds.count)
        for (index, id) in unionIds.enumerated() { position[id] = index }
        var paddedIds = unionIds
        while paddedIds.count % 8 != 0 { paddedIds.append(unionIds[0]) }
        // Keep the gathered width off the 64-row NAX split-K route: with M >= 8
        // a padded N % 64 == 0 and 2048...8192 rows would make the exact stage
        // use qmm_splitk_nax while the full head (N = vocab) stays on qmv_wide.
        // An 8-row pad keeps N % 8 == 0 and makes N % 64 == 8.
        if paddedIds.count % 64 == 0 {
            for _ in 0 ..< 8 { paddedIds.append(unionIds[0]) }
        }
        let paddedCount = paddedIds.count
        guard
            Self.exactStageRouteAllowed(
                rowCount: rowCount, columns: columns, vocabulary: vocabularySize,
                paddedCount: paddedCount, architecture: Self.cachedArchitecture)
        else {
            return uncertified(rows: rowCount)
        }
        let idArray = MLXArray(paddedIds)

        // Exact stage: the same M = rowCount layout as the full head, over the
        // gathered original packed 8-bit rows, padded to a multiple of 8.
        let wExact = take(quantizedWeight, idArray, axis: 0)
        let sExact = take(quantizedScales, idArray, axis: 0)
        let bExact = take(quantizedBiases, idArray, axis: 0)
        let exactRaw = quantizedMM(
            hidden3D, wExact, scales: sExact, biases: bExact,
            transpose: true, groupSize: 64, bits: 8, mode: .affine)
        let exactBits = exactRaw.reshaped([rowCount, paddedCount])
            .view(dtype: .uint16).asType(.int32)
        let exactLogit = softcapTable[exactBits]
        let lowerGathered = take(lower, idArray, axis: 1)
        let upperGathered = take(upper, idArray, axis: 1)
        var gathered: [MLXArray] = [exactLogit, lowerGathered, upperGathered]
        if let logNoise {
            gathered.append(take(logNoise, idArray, axis: 1))
        }
        let packedHost = concatenated(gathered, axis: 0).asArray(Float.self)
        let plane = paddedCount
        let parts = gathered.count
        guard packedHost.count == parts * rowCount * plane else {
            return uncertified(rows: rowCount)
        }
        let lowerOffset = rowCount * plane
        let upperOffset = 2 * rowCount * plane
        let logNoiseOffset = 3 * rowCount * plane

        var tokens = [Int32](repeating: 0, count: rowCount)
        for r in 0 ..< rowCount {
            let ids = perRowIds[r]
            let hn = Double(normValues[r])
            let t = greedy[r] ? 1.0 : Double(temperatureValues[r])
            let margin = margins[r]
            var scores = [Double](repeating: 0, count: ids.count)
            var logWidens = [Double](repeating: 0, count: ids.count)
            var bestIndex = -1
            var bestKey = -Double.infinity
            let rowBase = r * plane
            for (k, id) in ids.enumerated() {
                let pos = position[id]!
                let flat = rowBase + pos
                let exactValue = Double(packedHost[flat])
                guard exactValue.isFinite else { return uncertified(rows: rowCount) }
                let lowerValue = Double(packedHost[lowerOffset + flat])
                let upperValue = Double(packedHost[upperOffset + flat])
                let tol = Gemma4CertifiedHead.containmentTolerance
                guard lowerValue.isFinite, upperValue.isFinite,
                    exactValue >= lowerValue - tol, exactValue <= upperValue + tol
                else {
                    return uncertified(rows: rowCount)
                }
                let key: Double
                if greedy[r] {
                    key = exactValue
                } else {
                    let ln = Double(packedHost[logNoiseOffset + flat])
                    guard ln.isFinite else { return uncertified(rows: rowCount) }
                    key = exactValue / t - ln
                    logWidens[k] = (abs(exactValue / t) + abs(ln)) * 1e-5 + 1e-6
                }
                guard key.isFinite else { return uncertified(rows: rowCount) }
                scores[k] = key
                if bestIndex < 0 || key > bestKey
                    || (key == bestKey && id < ids[bestIndex])
                {
                    bestKey = key
                    bestIndex = k
                }
            }
            guard bestIndex >= 0 else { return uncertified(rows: rowCount) }
            let winnerId = ids[bestIndex]
            let winnerSlack = Gemma4CertifiedHead.exactSlack(
                columns: columns, weightNorm: Double(weightNormHost[Int(winnerId)]), hiddenNorm: hn)
            let winnerLower =
                greedy[r]
                ? bestKey - winnerSlack
                : bestKey - winnerSlack / t - logWidens[bestIndex]
            var competitor = excludedMax[r]
            for (k, id) in ids.enumerated() where k != bestIndex {
                let slack = Gemma4CertifiedHead.exactSlack(
                    columns: columns, weightNorm: Double(weightNormHost[Int(id)]), hiddenNorm: hn)
                let exactUpper =
                    greedy[r]
                    ? scores[k] + slack
                    : scores[k] + slack / t + logWidens[k]
                let stageUpper = Double(scoreHiHost[r * vocabularySize + Int(id)])
                let upperBound = min(exactUpper, stageUpper)
                guard upperBound.isFinite else { return uncertified(rows: rowCount) }
                if upperBound > competitor { competitor = upperBound }
            }
            let required = greedy[r] ? 1e-6 : margin
            if competitor.isFinite {
                guard winnerLower - competitor > required else {
                    return uncertified(rows: rowCount)
                }
            } else if competitor.isNaN {
                return uncertified(rows: rowCount)
            }
            tokens[r] = winnerId
        }
        return certifiedSelection(tokens: tokens, exacted: actualUnion, padded: paddedCount)
    }

    /// Test hook: gather and pad candidates exactly like select stage 4, then
    /// return the raw bf16 exact-stage logits and the padded id layout so tests
    /// can compare bits against the full head projection for every row count.
    func exactStageRawLogitsForTesting(
        _ hidden: MLXArray, ids: [Int32]
    ) -> (raw: MLXArray, paddedIds: [Int32])? {
        guard hidden.ndim == 2, hidden.dtype == .bfloat16,
            hidden.dim(1) == columns, hidden.dim(0) >= 1, hidden.dim(0) <= rows,
            hidden.strides.count == 2, hidden.strides[0] == columns, hidden.strides[1] == 1,
            !ids.isEmpty
        else { return nil }
        var paddedIds = ids
        while paddedIds.count % 8 != 0 { paddedIds.append(ids[0]) }
        if paddedIds.count % 64 == 0 {
            for _ in 0 ..< 8 { paddedIds.append(ids[0]) }
        }
        let idArray = MLXArray(paddedIds)
        let wExact = take(quantizedWeight, idArray, axis: 0)
        let sExact = take(quantizedScales, idArray, axis: 0)
        let bExact = take(quantizedBiases, idArray, axis: 0)
        let hidden3D = hidden.reshaped([hidden.dim(0), 1, columns])
        let exactRaw = quantizedMM(
            hidden3D, wExact, scales: sExact, biases: bExact,
            transpose: true, groupSize: 64, bits: 8, mode: .affine)
        return (exactRaw.reshaped([hidden.dim(0), paddedIds.count]), paddedIds)
    }

    /// Compiles/loads the fixed-shape kernels this head uses with deterministic
    /// selections on row 0's own dequantized weight. Multi-row and sampled
    /// shapes warm only when their gates are on. Does no work unless the head
    /// was constructed (gate on).
    public func warm() {
        let already = warmLock.withLock { _warmed }
        if already { return }
        resetStatistics()
        // Row 0's own dequantized weight is the hidden row: its full-product
        // logit is ||w_0||^2, far above the other rows, so the warm-up walks
        // the proxy, bound, candidate and exact-stage kernels (it is a
        // synthetic warm-up only and its counters are head-local).
        let w0 = dequantized(
            quantizedWeight[0 ..< 1], scales: quantizedScales[0 ..< 1],
            biases: quantizedBiases[0 ..< 1],
            groupSize: 64, bits: 8, mode: .affine, dtype: .float32)
        let hidden = w0.asType(.bfloat16).reshaped([1, columns])
        let warmMaxRows =
            Gemma4CertifiedHeadGate.multiRowEnabled ? rows : 1
        for rowCount in 1 ... warmMaxRows {
            let hiddenRows = concatenated(
                Array(repeating: hidden, count: rowCount), axis: 0)
            let greedySel = select(
                hiddenRows, greedy: Array(repeating: true, count: rowCount),
                temperature: nil, noise: nil)
            eval(greedySel.tokens, greedySel.nonFinite, greedySel.candidateCounts)
        }
        if Gemma4CertifiedHeadGate.temperatureEnabled {
            var raceRowCounts = [1]
            if warmMaxRows > 1 { raceRowCounts.append(warmMaxRows) }
            for rowCount in raceRowCounts {
                let hiddenRows = concatenated(
                    Array(repeating: hidden, count: rowCount), axis: 0)
                let temperature = MLXArray(
                    Array(repeating: Float(1), count: rowCount)
                ).reshaped([rowCount, 1])
                let noise = MLXArray.ones(
                    [rowCount, vocabularySize], dtype: .float32)
                let raceSel = select(
                    hiddenRows, greedy: Array(repeating: false, count: rowCount),
                    temperature: temperature, noise: noise)
                eval(raceSel.tokens, raceSel.nonFinite, raceSel.candidateCounts)
            }
        }
        warmLock.withLock { _warmed = true }
    }
}
