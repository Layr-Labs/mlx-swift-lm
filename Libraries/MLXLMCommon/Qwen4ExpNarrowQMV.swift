// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXFast

/// One-row (decode) affine QMV on a narrow output tile for the Qwen4 A3B
/// (`qwen4_moe`) Gated DeltaNet projections: the fused in-projection
/// (12,352 x 2,048, 8-bit) and `out_proj` (2,048 x 4,096, 8-bit).
///
/// `Qwen4ExpAffineQMV` runs one decode row with MLX `qmv_fast`'s
/// threadgroup: two SIMD groups of four output rows each (8 rows), or, for
/// rows of 16 or more K blocks, the K-split kernel (one 8-row tile on eight
/// SIMD groups). This kernel is the same one-token source with `RPS` output
/// rows per SIMD group (a tile of `2 * RPS` rows), so the call runs on
/// `4 / RPS` times as many threadgroups. An output row's value is its lanes'
/// K-block chain (`qmv_load_vector`, `qmv_qdot`, added in block order) and
/// one `simd_sum`, the same expressions in the same order whichever SIMD
/// group computes it and however many rows that SIMD group owns; the K-split
/// kernel re-adds its blocks in that order too. So every output keeps the
/// bits of today's route (`Qwen4ExpNarrowQMVTests`), and each compiled kind
/// checks itself once per process on the running GPU against that route
/// before it is used (`verified`); a mismatch keeps the kind on today's
/// route.
///
/// Taken only by a `qwen4_moe` GDN mixer for one-row calls of those two
/// banks (`Qwen35GatedDeltaNet.qwen4NarrowTile`); multirow decode, verify
/// windows and every other model keep their routes. An on word extends it to
/// Flash-Next (`applies`). `DARKBLOOM_QWEN4_QMV_NARROW_TILE=0` (also
/// `false/no/off`, read once) keeps today's route.
public enum Qwen4ExpNarrowQMV {
    public static let environmentKey = "DARKBLOOM_QWEN4_QMV_NARROW_TILE"

    /// `environmentKey` as this process started with it.
    public static let enabledInProcess: Bool = enabled(environment: Qwen4ExpEnvironment.snapshot)

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Tests only (nil: the process's choice).
    @TaskLocal public static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledInProcess }

    /// Whether a model of `modelType` opts its GDN projections in: an off
    /// word never; an on word (`1/true/yes/on`) for every Qwen4 family
    /// (Flash-Next too, where only banks of the measured shapes take it,
    /// `covers`); unset for `qwen4_moe` / `qwen4_moe_text` (A3B) only, so
    /// Flash-Next keeps today's routes by default.
    public static func applies(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return false }
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
        if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
        return modelType.hasPrefix("qwen4_moe")
    }

    public enum Role: Sendable { case inProjection, outProjection }

    /// Output rows per SIMD group for each bank (nil keeps today's route).
    /// sd2 sweep (c1 plain, every combination of 1, 2 and today's route per
    /// bank rotated over the GDN layer positions, tokens == ref): one row
    /// for both banks is the fastest GDN command buffer, -5.5 us a layer
    /// position-balanced (in 1 / out today -4.5, in today / out 1 -1.5,
    /// in 2 / out 1 -1.5; two rows on out_proj is slower than the K-split).
    static let inRowsPerSimdgroup: Int? = 1
    static let outRowsPerSimdgroup: Int? = 1

    /// Tests only: `rowsOverride` sets both banks.
    @TaskLocal public static var rowsOverride: Int?

    static func configuredRows(_ role: Role) -> Int? {
        if let rowsOverride { return rowsOverride }
        switch role {
        case .inProjection: return inRowsPerSimdgroup
        case .outProjection: return outRowsPerSimdgroup
        }
    }

    /// The rows per SIMD group of the next call of `role`.
    static func rowsPerSimdgroup(_ role: Role) -> Int? { configuredRows(role) }

    /// The kinds a load-time check covers for `role`.
    static func preCheckRows(_ role: Role) -> [Int] { configuredRows(role).map { [$0] } ?? [] }

    /// The banks this tile was measured on: the A3B GDN projections.
    static func covers(role: Role, bits: Int, inputDim: Int, outputDim: Int) -> Bool {
        switch role {
        case .inProjection: return bits == 8 && inputDim == 2048 && outputDim == 12_352
        case .outProjection: return bits == 8 && inputDim == 4096 && outputDim == 2048
        }
    }

    /// `x` `[..., K]` holding ONE row; nil where the call is not covered,
    /// the kind failed its check, or the tile is off.
    public static func tryApply(
        x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray,
        bits: Int, groupSize: Int, role: Role, rowsPerSimdgroup: Int? = nil
    ) -> MLXArray? {
        guard isEnabled, let rps = rowsPerSimdgroup ?? Self.rowsPerSimdgroup(role),
            let kernel = narrowKernel
        else { return nil }
        guard x.ndim >= 2, weight.ndim == 2, scales.ndim == 2, biases.shape == scales.shape
        else { return nil }
        let compute = scales.dtype
        guard compute == .bfloat16 || compute == .float16, biases.dtype == compute,
            x.dtype == compute, weight.dtype == .uint32
        else { return nil }
        let inputDim = x.dim(-1)
        let outputDim = weight.dim(0)
        guard x.size == inputDim,
            covers(role: role, bits: bits, inputDim: inputDim, outputDim: outputDim),
            [1, 2, 4].contains(rps), outputDim % (2 * rps) == 0,
            Qwen4ExpAffineQMV.matchesDecodeGeometry(
                tokens: 1, inputDim: inputDim, outputDim: outputDim, bits: bits,
                groupSize: groupSize),
            Qwen4ExpAffineQMV.packsPerThread(inputDim: inputDim, outputDim: outputDim, bits: bits)
                == 2,
            weight.dim(1) == inputDim * bits / 32, scales.dim(0) == outputDim,
            scales.dim(1) == inputDim / groupSize
        else { return nil }
        let kind = Kind(
            bits: bits, groupSize: groupSize, inputDim: inputDim, outputDim: outputDim, rps: rps,
            dtype: String(describing: compute))
        guard
            verified(
                kind,
                check: {
                    check(
                        weight: weight, scales: scales, biases: biases, bits: bits,
                        groupSize: groupSize, rps: rps)
                })
        else { return nil }
        let y = launch(
            kernel, x: x, weight: weight, scales: scales, biases: biases, bits: bits,
            groupSize: groupSize, rps: rps)
        Qwen4ExpNarrowQMVInvocation.record(role)
        return Qwen4ExpActivation.nativeOutput(y, matching: x, compute: compute)
    }

    static func launch(
        _ kernel: MLXFast.MLXFastKernel, x: MLXArray, weight: MLXArray, scales: MLXArray,
        biases: MLXArray, bits: Int, groupSize: Int, rps: Int
    ) -> MLXArray {
        let inputDim = x.dim(-1)
        let outputDim = weight.dim(0)
        let template: [(String, any KernelTemplateArg)] = [
            ("T", scales.dtype),
            ("BITS", bits),
            ("GS", groupSize),
            ("K_SIZE", inputDim),
            ("N_SIZE", outputDim),
            (
                "PACKS_PER_THREAD",
                Qwen4ExpAffineQMV.packsPerThread(
                    inputDim: inputDim, outputDim: outputDim, bits: bits)
            ),
            ("RPS", rps),
        ]
        let tiles = outputDim / (2 * rps)
        return kernel(
            [x, weight, scales, biases],
            template: template,
            grid: (Qwen4ExpAffineQMV.simdWidth, 2 * tiles, 1),
            threadGroup: (Qwen4ExpAffineQMV.simdWidth, 2, 1),
            outputShapes: [Array(x.shape.dropLast()) + [outputDim]],
            outputDTypes: [scales.dtype])[0]
    }

    /// Tests only: the tile at `rps` on any one-row affine bank (no role or
    /// shape table, no verdict).
    static func launchForTesting(
        x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int,
        groupSize: Int, rps: Int
    ) -> MLXArray? {
        guard let narrowKernel else { return nil }
        return launch(
            narrowKernel, x: x, weight: weight, scales: scales, biases: biases, bits: bits,
            groupSize: groupSize, rps: rps)
    }

    // MARK: Self-check

    struct Kind: Hashable {
        let bits: Int
        let groupSize: Int
        let inputDim: Int
        let outputDim: Int
        let rps: Int
        let dtype: String
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [Kind: Bool] = [:]

    /// The kind's verdict, checking it first if this process has not.
    static func verified(_ kind: Kind, check: () -> Bool) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if let verdict = verdicts[kind] { return verdict }
        let verdict = check()
        verdicts[kind] = verdict
        if !verdict {
            print(
                "[Qwen4ExpNarrowQMV] narrow tile \(kind) differs from the one-row route on this "
                    + "GPU; that bank keeps the one-row route")
        }
        return verdict
    }

    /// The tile against today's one-row route (`Qwen4ExpAffineQMV.tryMatmul`)
    /// on fixed inputs, bit for bit. False where today's route is not the
    /// Qwen4 QMV (the tile then has nothing to match).
    static func check(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int, rps: Int
    ) -> Bool {
        guard let kernel = narrowKernel else { return false }
        let inputDim = weight.dim(1) * 32 / bits
        let dtype = scales.dtype
        for (seed, magnitude) in [(UInt64(11), Float(0.5)), (UInt64(13), Float(8))] {
            let x = withRandomState(MLXRandom.RandomState(seed: seed)) {
                (MLXRandom.normal([1, 1, inputDim]) * magnitude).asType(dtype)
            }
            guard
                let reference = Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: weight, scales: scales, biases: biases, bits: bits,
                    groupSize: groupSize)
            else { return false }
            let narrow = launch(
                kernel, x: x, weight: weight, scales: scales, biases: biases, bits: bits,
                groupSize: groupSize, rps: rps)
            eval(reference, narrow)
            guard reference.dtype == narrow.dtype, reference.shape == narrow.shape,
                reference.view(dtype: .uint16).asArray(UInt16.self)
                    == narrow.view(dtype: .uint16).asArray(UInt16.self)
            else { return false }
        }
        return true
    }

    /// Load-time self-check of one bank's kind (no serving call checks on
    /// first use). Returns (kinds checked, failed).
    public static func preCheck(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int,
        role: Role
    ) -> (checked: Int, failed: Int) {
        guard isEnabled, scales.ndim == 2, weight.ndim == 2 else { return (0, 0) }
        let inputDim = weight.dim(1) * 32 / bits
        guard covers(role: role, bits: bits, inputDim: inputDim, outputDim: weight.dim(0))
        else { return (0, 0) }
        var failed = 0
        let rows = preCheckRows(role)
        for rps in rows {
            let kind = Kind(
                bits: bits, groupSize: groupSize, inputDim: inputDim, outputDim: weight.dim(0),
                rps: rps, dtype: String(describing: scales.dtype))
            let ok = verified(kind) {
                check(
                    weight: weight, scales: scales, biases: biases, bits: bits,
                    groupSize: groupSize, rps: rps)
            }
            if !ok { failed += 1 }
        }
        return (rows.count, failed)
    }

    /// Tests only: forget every verdict.
    static func resetVerdictsForTesting() {
        lock.lock()
        verdicts = [:]
        lock.unlock()
    }
}

/// One-row GDN projections the narrow tile computed.
public enum Qwen4ExpNarrowQMVInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = (inProjection: 0, outProjection: 0)

    static func record(_ role: Qwen4ExpNarrowQMV.Role) {
        lock.lock()
        switch role {
        case .inProjection: counts.inProjection += 1
        case .outProjection: counts.outProjection += 1
        }
        lock.unlock()
    }

    public static func snapshot() -> (inProjection: Int, outProjection: Int) {
        lock.lock()
        defer { lock.unlock() }
        return counts
    }
}

/// `qwen4AffineQMVSource` (the one-token dense kernel) with `RPS` output rows
/// per SIMD group instead of 4: `out_row`, `result` and the row loops follow
/// `RPS`; every statement of a row's chain is the dense kernel's.
private let narrowKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_narrow_qmv",
    inputNames: ["x", "w", "scales", "biases"],
    outputNames: ["y"],
    source: qwen4NarrowQMVSource,
    header: qwen4AffineQMVHeader,
    ensureRowContiguous: true)

let qwen4NarrowQMVSource = """
    constexpr int PF = qmv_pack_factor<BITS>();
    constexpr int BP = qmv_bytes_per_pack<BITS>();
    constexpr int PPT = PACKS_PER_THREAD;
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int BN = 2 * RPS;
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    int out_row = int(n_tile) * BN + int(sg) * RPS;
    if (out_row >= N_SIZE) {
      return;
    }
    int in_vec_size_w = K_SIZE * BP / PF;
    int in_vec_size_g = K_SIZE / GS;
    const device uint8_t* ws = (const device uint8_t*)w
        + out_row * in_vec_size_w + int(lane) * PPT * BP;
    auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    const device T* x_row = x + int(b_idx) * K_SIZE;
    const device T* xp = x_row + int(lane) * VPT;
    float result[RPS];
    for (int row = 0; row < RPS; ++row) {
      result[row] = 0.0f;
    }
    float xv[VPT];
    int k = 0;
    for (; k + BLOCK <= K_SIZE; k += BLOCK) {
      float sum = qmv_load_vector<T, VPT, BITS>(xp, xv);
      for (int row = 0; row < RPS; ++row) {
        if (out_row + row >= N_SIZE) break;
        result[row] += qmv_qdot<VPT, BITS>(
            ws + row * in_vec_size_w, xv,
            float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
      }
      ws += BLOCK * BP / PF;
      sc += BLOCK / GS;
      bs += BLOCK / GS;
      xp += BLOCK;
    }
    if (k < K_SIZE) {
      const int col = k + int(lane) * VPT;
      if (col < K_SIZE) {
        float sum = qmv_load_vector_bounded<T, VPT, BITS>(x_row, col, K_SIZE, xv);
        for (int row = 0; row < RPS; ++row) {
          if (out_row + row >= N_SIZE) break;
          result[row] += qmv_qdot<VPT, BITS>(
              ws + row * in_vec_size_w, xv,
              float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
        }
      }
    }
    for (int row = 0; row < RPS; ++row) {
      int n = out_row + row;
      float r = simd_sum(result[row]);
      if (lane == 0 && n < N_SIZE) {
        y[int(b_idx) * N_SIZE + n] = T(r);
      }
    }
    """
