// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXFast

/// Exact multi-row affine QMV tile for Qwen4 (`qwen4_moe`) verify windows and
/// batched decode rows: one launch over 2 ... `maxRows` rows in which every
/// SIMD group owns `R` output rows and every threadgroup `TC` window rows
/// (a compile-time count; window chunks on grid y, output tiles on grid z, so
/// the chunks of one weight tile run back to back and share its reads).
///
/// Per K block each SIMD group loads its lanes' x values for the chunk's TC
/// rows once (`qmv_load_vector`, the one-token kernel's call), then unpacks
/// each of its R weight rows once (`qmv_unpack`) and adds
/// `qmv_qdot_unpacked` (`qmv_qdot`'s value, statement for statement) to every
/// (window row, output row) accumulator; then one `simd_sum` and rounding per
/// output. So each output keeps the one-token kernel's lane partition,
/// products and accumulation order: every row has the bits of that row alone
/// (`Qwen4ExpTileQMVTests`). A last chunk with fewer than TC rows predicates
/// its missing rows (`PARTIAL`); full chunks have no predication.
///
/// The multi-token kernel holds every row of the window in one SIMD group
/// with a predicated cap of 2 / 4 / 8 rows (a 5-row window costs 8), and the
/// token-grouped kernel unpacks the weights once per row. Per launch on sd2
/// (dflash/sd2/results/qb-p2.json, qb-p3.json; the real layer-0 banks):
/// GDN in-projection 12,352 x 2,048 8-bit at 8 rows 40 µs (multi-token 60,
/// token-grouped 77); out-projection 2,048 x 4,096 at 8 rows 20 µs (per-row
/// K split 31, token-grouped 37).
///
/// Every compiled tile kind checks itself once per process on the running GPU
/// against the one-row route before it is used (`checkedApply`); a mismatch
/// keeps that kind on the earlier route.
///
/// Selected only by a caller that passes `tile: true` to
/// `Qwen4ExpAffineQMV.tryMatmul` (the `qwen4_moe` GDN projections, QSA o_proj
/// and target head), for the
/// shapes in `geometry(rows:inputDim:outputDim:bits:)`, so no other model's
/// kernel choice changes. `DARKBLOOM_QWEN4_QMV_TILE=0` (also `false/no/off`,
/// read once) keeps the earlier routes.
public enum Qwen4ExpTileQMV {
    public static let environmentKey = "DARKBLOOM_QWEN4_QMV_TILE"

    /// `environmentKey` as this process started with it.
    public static let enabledInProcess: Bool = enabled(
        environment: Qwen4ExpEnvironment.snapshot)

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// `DARKBLOOM_QWEN4_HEAD_TILE_ROWS6`: on (`1`, `true`, `yes`, `on`, trimmed,
    /// case-insensitive) the 6-row `qwen4_moe` target-head call (3 decode rows x
    /// verify width 2) uses one window chunk of 6 rows per threadgroup `(2, 6)`
    /// instead of two chunks of 3 `(4, 3)`, reading the 381.5 MB 6-bit head bank
    /// once instead of twice. Unset or any other value keeps the parent table.
    /// Only the `(bits 6, K 2048, N 248320)` head bank at rows == 6 changes; every
    /// other shape and width returns the parent geometry. Each output keeps the
    /// one-row arithmetic; `checkedApply` self-checks the kind bit for bit on this
    /// GPU and keeps the earlier route on a mismatch.
    public static let headTileRows6Key = "DARKBLOOM_QWEN4_HEAD_TILE_ROWS6"

    static func headTileRows6Enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot)
        -> Bool
    {
        let raw = environment[headTileRows6Key]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    static let headTileRows6InProcess: Bool = headTileRows6Enabled()

    /// `DARKBLOOM_QWEN4_OUT_TILE_ROWS6`: on (`1`, `true`, `yes`, `on`, trimmed,
    /// case-insensitive) the 6-row `qwen4_moe` GDN out-projection / QSA
    /// o-projection call (8-bit 4096 -> 2048, 3 decode rows x verify width 2)
    /// uses one window chunk of 6 rows per threadgroup `(2, 6)` instead of two
    /// chunks of 3 `(2, 3)`, reading the 8.9 MB projection bank once instead of
    /// twice. Unset or any other value keeps the parent table. Only rows == 6
    /// of the `(bits 8, K 4096, N 2048)` shape changes; every other shape and
    /// width returns the parent geometry. Each output keeps the one-row
    /// arithmetic; `checkedApply` self-checks the kind bit for bit on this GPU
    /// and keeps the earlier route on a mismatch.
    public static let outTileRows6Key = "DARKBLOOM_QWEN4_OUT_TILE_ROWS6"

    static func outTileRows6Enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot)
        -> Bool
    {
        let raw = environment[outTileRows6Key]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    static let outTileRows6InProcess: Bool = outTileRows6Enabled()

    /// Whether a model of `modelType` opts its projections in (`qwen4_moe`).
    public static func applies(modelType: String?, enabled: Bool = enabledInProcess) -> Bool {
        guard enabled, let modelType else { return false }
        return modelType.hasPrefix("qwen4_moe")
    }

    /// Widest call the tile takes (up to 4 rows x verify width 4 = 16 rows).
    public static let maxRows = 16

    /// (output rows per SIMD group, window rows per threadgroup) of a call of
    /// `rows` vectors, or nil where the tile does not apply (the caller keeps
    /// its route). Whole K blocks of the fast two-pack layout only.
    public static func geometry(
        rows: Int, inputDim: Int, outputDim: Int, bits: Int, rows6OneChunk: Bool? = nil,
        outRows6OneChunk: Bool? = nil
    ) -> (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)? {
        guard (2 ... maxRows).contains(rows), bits == 8 || bits == 6 else { return nil }
        guard
            Qwen4ExpAffineQMV.packsPerThread(inputDim: inputDim, outputDim: outputDim, bits: bits)
                == 2
        else { return nil }
        let block = Qwen4ExpAffineQMV.packFactor(bits) * 2 * Qwen4ExpAffineQMV.simdWidth
        guard inputDim % block == 0 else { return nil }
        switch (bits, inputDim, outputDim) {
        case (8, 2048, 12_352):
            return inProjectionTiles[rows]
        case (8, 4096, 2048):
            if rows == 6, outRows6OneChunk ?? outTileRows6InProcess {
                return (2, 6)
            }
            return outProjectionTiles[rows]
        case (6, 2048, 248_320):
            if rows == 6, rows6OneChunk ?? headTileRows6InProcess {
                return (2, 6)
            }
            return headTiles[rows]
        default:
            return nil
        }
    }

    /// GDN fused in-projection (qkv | z | b | a), 12,352 x 2,048 at 8 bits:
    /// the whole call in one window chunk to 7 rows, two chunks of 4 at 8
    /// (sd2 per launch, dflash/sd2/results/qb-p4.json: 18.2 / 19.5 / 21.9 /
    /// 25.7 / 28.9 / 32.8 / 34.6 µs at 2 ... 8 rows; oMLX's exact unrolled
    /// tile on the same bank 18.1 / 18.7 / 21.5 / 25.6 / 28.4 / 32.7 / 36.1).
    static let inProjectionTiles: [Int: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)] = [
        2: (2, 2), 3: (2, 3), 4: (2, 4), 5: (2, 5), 6: (2, 6), 7: (2, 7), 8: (4, 4),
        9: (2, 3), 10: (2, 5), 11: (2, 4), 12: (2, 6), 13: (2, 4), 14: (2, 7), 15: (2, 5),
        16: (4, 4),
    ]

    /// GDN out-projection and QSA o-projection, 2,048 x 4,096 at 8 bits
    /// (qb-p3.json / qb-p4.json; oMLX's tuned exact tiles 10.3 -> 16.7 µs).
    static let outProjectionTiles: [Int: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)] = [
        2: (2, 2), 3: (2, 3), 4: (2, 4), 5: (2, 5), 6: (2, 3), 7: (2, 7), 8: (2, 4),
        9: (2, 3), 10: (2, 5), 11: (2, 4), 12: (2, 4), 13: (2, 4), 14: (2, 7), 15: (2, 5),
        16: (2, 4),
    ]

    /// The `qwen4_moe` target head, 248,320 x 2,048 at 6 bits (verify windows
    /// and batched rows). On a 413 MB bank every window chunk is its own pass
    /// over the weights, so every composite width up to 16 uses whole chunks
    /// (`PARTIAL = 0`, zero predication/register spill): e.g. 9 -> 3x3 (4,3),
    /// 12 -> 2x6 (2,6), 16 -> 2x8 (2,8). Prime widths 11/13 use (2,4) partial.
    static let headTiles: [Int: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)] = [
        2: (2, 2), 3: (2, 3), 4: (2, 4), 5: (2, 5), 6: (4, 3), 7: (2, 7), 8: (2, 8),
        9: (4, 3), 10: (2, 5), 11: (2, 4), 12: (2, 6), 13: (2, 4), 14: (2, 7), 15: (2, 5),
        16: (2, 8),
    ]

    /// Fully unrolled tiles keep every accumulator and window row's inputs in
    /// registers; past R x TC = 16 accumulators or TC x values-per-lane = 80
    /// (oMLX's envelope for the same tile on the M5 Ultra compiler) they can
    /// come out wrong, so no launch leaves it. The self-check still runs
    /// inside it.
    static func withinEnvelope(
        bits: Int, packsPerThread: Int, rowsPerSimdgroup: Int,
        rowsPerThreadgroup: Int
    ) -> Bool {
        rowsPerSimdgroup * rowsPerThreadgroup <= 16
            && rowsPerThreadgroup * Qwen4ExpAffineQMV.packFactor(bits) * packsPerThread <= 80
    }

    // MARK: Self-check (at model load, first use as the fallback)

    // Provider Macs span GPU generations and compilers, and only M5 Ultras run
    // the bit tests. oMLX found a code-generation bug (whole rows off, not
    // rounding) in a fully unrolled row-exact tile on an M3 Ultra. So every
    // compiled tile kind is checked on the running GPU before it is used: the
    // tile against the shape's own one-row route (`reference`, the N = 1
    // launch) on a fixed input, bit for bit. A kind that differs in any bit is
    // never used in this process; its calls keep the earlier route.
    //
    // `preCheck` runs every kind of a bank's table at model load
    // (`Qwen4ExpTextModel.prepare`, `qwen4_moe`: 49 kinds across GDN, o_proj,
    // head, and QSA fold, 13 of them the head's), so serving never
    // syncs on a first call. The first-use check in `checkedApply` is only the
    // fallback for a kind that was not pre-checked; it evaluates, so a call
    // site inside an MLX `compile` trace must have been pre-checked (every
    // `qwen4_moe` site is, and the compiled decode traces never carry 2 ...
    // `maxRows` rows through these projections).

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [String: Bool] = [:]

    /// Tests only: forget the verdicts.
    public static func resetForTesting() {
        lock.withLock { verdicts.removeAll() }
    }

    /// Tests only: the verdict of a kind, nil before its first use.
    public static func verdict(_ kind: String) -> Bool? {
        lock.withLock { verdicts[kind] }
    }

    /// Tests only: make every self-check fail (the fallback path).
    @TaskLocal public static var failSelfCheckForTesting = false

    /// A compiled tile and the path a width takes through it: every template
    /// value, then one chunk or several, and how many rows the last chunk
    /// keeps (`widthPath`). Widths on the same path share one verdict.
    static func kind(
        bits: Int, groupSize: Int, inputDim: Int, outputDim: Int, rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int), dtype: DType
    ) -> String {
        let path = widthPath(rows: rows, geometry: geometry)
        return "b\(bits) g\(groupSize) k\(inputDim) n\(outputDim) \(path)"
            + " r\(geometry.rowsPerSimdgroup) tc\(geometry.rowsPerThreadgroup) \(dtype)"
    }

    /// `PARTIAL` and the chunk index are the only things a width changes in
    /// one compiled tile. A partial last chunk predicates on its row count,
    /// so 11 rows (last chunk 3) and 13 rows (last chunk 1) at `TC = 4` take
    /// different branches; a later chunk offsets `x` and `y`. Each path gets
    /// its own self-check.
    static func widthPath(
        rows: Int, geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)
    ) -> String {
        let tc = geometry.rowsPerThreadgroup
        let chunks = (rows + tc - 1) / tc
        let last = rows - (chunks - 1) * tc
        return "\(chunks == 1 ? "one" : "many")-chunk last\(last)"
    }

    /// The tile for `rows` vectors of `x` once its kind has matched
    /// `reference` (one vector `[1, K]` -> its one-row result) bit for bit on
    /// this GPU; nil when it has not (the caller keeps its route).
    static func checkedApply(
        x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray,
        bits: Int, groupSize: Int, rows: Int, outputShape: [Int],
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int),
        reference: (MLXArray) -> MLXArray?
    ) -> MLXArray? {
        let inputDim = x.dim(-1)
        let outputDim = weight.dim(0)
        let key = kind(
            bits: bits, groupSize: groupSize, inputDim: inputDim, outputDim: outputDim,
            rows: rows, geometry: geometry, dtype: scales.dtype)
        guard
            ensureVerdict(
                key: key, weight: weight, scales: scales, biases: biases, bits: bits,
                groupSize: groupSize, rows: rows, inputDim: inputDim, outputDim: outputDim,
                geometry: geometry, when: "first use", reference: reference)
        else { return nil }
        return apply(
            x: x, weight: weight, scales: scales, biases: biases, bits: bits,
            groupSize: groupSize, rows: rows, outputShape: outputShape, geometry: geometry)
    }

    /// The verdict of `key`, running its self-check now if it has none.
    private static func ensureVerdict(
        key: String, weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int,
        groupSize: Int, rows: Int, inputDim: Int, outputDim: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int), when: String,
        reference: (MLXArray) -> MLXArray?
    ) -> Bool {
        if let known = lock.withLock({ verdicts[key] }) { return known }
        let ok =
            !failSelfCheckForTesting
            && selfCheck(
                weight: weight, scales: scales, biases: biases, bits: bits,
                groupSize: groupSize, rows: rows, inputDim: inputDim, outputDim: outputDim,
                geometry: geometry, reference: reference)
        lock.withLock { verdicts[key] = ok }
        log(
            ok
                ? "self-check ok (\(when)) \(key)"
                : "self-check MISMATCH (\(when)) \(key): keeps the earlier route")
        return ok
    }

    /// Self-checks every kind of this bank's table (2 ... `maxRows` rows) that
    /// has no verdict yet; `reference` is the bank's one-row route. Returns
    /// (kinds checked now, of them failed). Call at model load.
    public static func preCheck(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int,
        reference: (MLXArray) -> MLXArray?
    ) -> (checked: Int, failed: Int) {
        guard enabledInProcess, weight.ndim == 2, scales.ndim == 2 else { return (0, 0) }
        let inputDim = scales.dim(1) * groupSize
        let outputDim = weight.dim(0)
        var checked = 0
        var failed = 0
        for rows in 2 ... maxRows {
            guard
                let geometry = geometry(
                    rows: rows, inputDim: inputDim, outputDim: outputDim, bits: bits)
            else { continue }
            let key = kind(
                bits: bits, groupSize: groupSize, inputDim: inputDim, outputDim: outputDim,
                rows: rows, geometry: geometry, dtype: scales.dtype)
            if lock.withLock({ verdicts[key] }) != nil { continue }
            checked += 1
            if !ensureVerdict(
                key: key, weight: weight, scales: scales, biases: biases, bits: bits,
                groupSize: groupSize, rows: rows, inputDim: inputDim, outputDim: outputDim,
                geometry: geometry, when: "load", reference: reference)
            {
                failed += 1
            }
        }
        return (checked, failed)
    }

    /// Logs a model's load-time self-check once.
    public static func logLoad(checked: Int, failed: Int, milliseconds: Double) {
        guard checked > 0 else { return }
        log(
            "load-time self-check: \(checked) kinds, \(checked - failed) ok, \(failed) mismatched"
                + " (those keep the earlier route), \(String(format: "%.0f", milliseconds)) ms")
    }

    /// The tile and the one-row route on a fixed `[rows, K]` input,
    /// evaluated now (graph inputs registered so far are resolved first) and
    /// compared bit for bit.
    private static func selfCheck(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int,
        rows: Int, inputDim: Int, outputDim: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int),
        reference: (MLXArray) -> MLXArray?
    ) -> Bool {
        let probe =
            (MLXRandom.normal([rows, inputDim], key: MLXRandom.key(UInt64(7_919 + rows)))
            * Float(0.5)).asType(scales.dtype)
        guard
            let got = apply(
                x: probe, weight: weight, scales: scales, biases: biases, bits: bits,
                groupSize: groupSize, rows: rows, outputShape: [rows, outputDim],
                geometry: geometry)
        else { return false }
        var wanted: [MLXArray] = []
        for row in 0 ..< rows {
            guard let one = reference(probe[row ..< row + 1]) else { return false }
            wanted.append(one.reshaped(1, outputDim))
        }
        let want = concatenated(wanted, axis: 0)
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(got, want)
        guard got.shape == want.shape, got.dtype == want.dtype, got.dtype.size == 2 else {
            return false
        }
        let differing = notEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
            .asType(.int32).sum().item(Int.self)
        return differing == 0
    }

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-tile-qmv] \(message)\n".utf8))
    }

    /// The tile launch for `rows` flat vectors of `x` (row contiguous, the
    /// compute dtype), with the one-token kernel's lane layout for the shape
    /// (`Qwen4ExpAffineQMV.packsPerThread`). Nil when the kernel is
    /// unavailable or K is not whole blocks of that layout.
    static func apply(
        x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray,
        bits: Int, groupSize: Int, rows: Int, outputShape: [Int],
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)
    ) -> MLXArray? {
        guard let kernel = tileKernel else { return nil }
        let inputDim = x.dim(-1)
        let outputDim = weight.dim(0)
        let packs = Qwen4ExpAffineQMV.packsPerThread(
            inputDim: inputDim, outputDim: outputDim, bits: bits)
        let valuesPerThread = Qwen4ExpAffineQMV.packFactor(bits) * packs
        guard inputDim % (valuesPerThread * Qwen4ExpAffineQMV.simdWidth) == 0,
            groupSize % valuesPerThread == 0,
            withinEnvelope(
                bits: bits, packsPerThread: packs,
                rowsPerSimdgroup: geometry.rowsPerSimdgroup,
                rowsPerThreadgroup: geometry.rowsPerThreadgroup)
        else { return nil }
        let r = geometry.rowsPerSimdgroup
        let tc = geometry.rowsPerThreadgroup
        let chunks = (rows + tc - 1) / tc
        let tiles = (outputDim + 2 * r - 1) / (2 * r)
        return kernel(
            [x, weight, scales, biases, MLXArray(Int32(rows))],
            template: [
                ("T", scales.dtype),
                ("BITS", bits),
                ("GS", groupSize),
                ("K_SIZE", inputDim),
                ("N_SIZE", outputDim),
                ("PACKS_PER_THREAD", packs),
                ("ROWS", r),
                ("TOKENS_PER_TG", tc),
                ("PARTIAL", rows % tc == 0 ? 0 : 1),
            ],
            grid: (Qwen4ExpAffineQMV.simdWidth, 2 * chunks, tiles),
            threadGroup: (Qwen4ExpAffineQMV.simdWidth, 2, 1),
            outputShapes: [outputShape],
            outputDTypes: [scales.dtype]
        ).first
    }
}

private let tileKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_affine_qmv_tile",
    inputNames: ["x", "w", "scales", "biases", "tokens"],
    outputNames: ["y"],
    source: qwen4AffineQMVTileSource,
    header: qwen4AffineQMVHeader + qwen4AffineQMVMultiTokenHeader,
    ensureRowContiguous: true)

/// The tile: `ROWS` output rows per SIMD group (2 SIMD groups per
/// threadgroup), `TOKENS_PER_TG` window rows per threadgroup, the row and
/// window loops fully unrolled. The per-output statements are the
/// multi-token kernel's (`qmv_load_vector`, `qmv_unpack`,
/// `qmv_qdot_unpacked`, `simd_sum`); unrolling repeats each accumulator's
/// steps in the same order. Output tiles past N are compiled in only when N
/// is not whole tiles (`N_TAIL`).
let qwen4AffineQMVTileSource = """
    constexpr int PF = qmv_pack_factor<BITS>();
    constexpr int BP = qmv_bytes_per_pack<BITS>();
    constexpr int PPT = PACKS_PER_THREAD;
    constexpr int VPT = PF * PPT;
    constexpr int WPT = qmv_unpacked_count<VPT, BITS>();
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int R = ROWS;
    constexpr int TC = TOKENS_PER_TG;
    constexpr int BN = 2 * R;
    static_assert(K_SIZE % BLOCK == 0, "whole blocks only");
    constexpr bool N_TAIL = (N_SIZE % BN) != 0;
    uint n_tile = threadgroup_position_in_grid.z;
    uint chunk = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int out_row = int(n_tile) * BN + int(sg) * R;
    if (N_TAIL && out_row >= N_SIZE) {
      return;
    }
    const int rows_here = N_TAIL ? min(R, N_SIZE - out_row) : R;
    int in_vec_size_w = K_SIZE * BP / PF;
    int in_vec_size_g = K_SIZE / GS;
    const device uint8_t* ws = (const device uint8_t*)w
        + out_row * in_vec_size_w + int(lane) * PPT * BP;
    auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
    const device T* xp = x + int(chunk) * TC * K_SIZE + int(lane) * VPT;
    const int count = PARTIAL ? min(TC, int(tokens) - int(chunk) * TC) : TC;
    float result[TC][R];
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < TC; ++t) {
      _Pragma("clang loop unroll(full)")
      for (int row = 0; row < R; ++row) result[t][row] = 0.0f;
    }
    for (int k = 0; k < K_SIZE; k += BLOCK) {
      float xv[TC][VPT];
      float sums[TC];
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < TC; ++t) {
        if (!PARTIAL || t < count) {
          sums[t] = qmv_load_vector<T, VPT, BITS>(xp + t * K_SIZE, xv[t]);
        }
      }
      _Pragma("clang loop unroll(full)")
      for (int row = 0; row < R; ++row) {
        if (row < rows_here) {
          float wf[WPT];
          qmv_unpack<VPT, BITS>(ws + row * in_vec_size_w, wf);
          const float s = float(sc[row * in_vec_size_g]);
          const float b = float(bs[row * in_vec_size_g]);
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            if (!PARTIAL || t < count) {
              result[t][row] += qmv_qdot_unpacked<VPT, BITS>(wf, xv[t], s, b, sums[t]);
            }
          }
        }
      }
      ws += BLOCK * BP / PF;
      sc += BLOCK / GS;
      bs += BLOCK / GS;
      xp += BLOCK;
    }
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < TC; ++t) {
      if (PARTIAL && t >= count) {
        break;
      }
      _Pragma("clang loop unroll(full)")
      for (int row = 0; row < R; ++row) {
        int n = out_row + row;
        float r = simd_sum(result[t][row]);
        if (lane == 0 && row < rows_here) {
          y[(int(chunk) * TC + t) * N_SIZE + n] = T(r);
        }
      }
    }
    """

// MARK: - The QSA projection fold on the tile

/// One projection of `Qwen4ExpAffineQMV.tryMulti` (its packed affine bank).
public typealias Qwen4ExpTileProjection = (
    weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
)

extension Qwen4ExpTileQMV {
    static let qsaFoldEnvironmentKey = "DARKBLOOM_QWEN4_QSA_TILE"

    /// `qsaFoldEnvironmentKey` as this process started with it: the QSA
    /// q / k / v / indexer projection fold's 3 ... `maxRows`-row calls on the
    /// multi-projection tile. On unless `0/false/no/off`.
    public static let qsaFoldEnabledInProcess: Bool = qsaFoldEnabled(
        environment: Qwen4ExpEnvironment.snapshot)

    static func qsaFoldEnabled(environment: [String: String]) -> Bool {
        let raw = environment[qsaFoldEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Whether a model of `modelType` opts its QSA projection fold in
    /// (`qwen4_moe`, both switches on).
    public static func qsaFoldApplies(
        modelType: String?, enabled: Bool = qsaFoldEnabledInProcess
    ) -> Bool {
        enabled && applies(modelType: modelType)
    }

    /// The fold's (rows per SIMD group, window rows per threadgroup) for
    /// `rows` vectors over projections of `outputDims` rows, or nil (the
    /// caller keeps its route). Keyed on the A3B QSA banks: q 8,192 (with
    /// gate), k 512, v 512, indexer q/k 640, K = 2,048 at 8 bits.
    public static func foldGeometry(
        rows: Int, inputDim: Int, outputDims: [Int], bits: Int, groupSize: Int
    ) -> (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)? {
        guard (2 ... maxRows).contains(rows), bits == 8, groupSize == 64, inputDim == 2048,
            outputDims == [8192, 512, 512, 640],
            let geometry = qsaFoldTiles[rows],
            // Every projection whole tiles: no tile straddles two projections.
            outputDims.allSatisfy({ $0 % (2 * geometry.rowsPerSimdgroup) == 0 })
        else { return nil }
        return geometry
    }

    /// The fold's tiles: the whole call in one window chunk to 7 rows, two
    /// chunks of 4 at 8. Per launch on sd2 (dflash/sd2/results/qf-p7.log, all
    /// four banks): 18.7 / 21.5 / 24.7 / 27.0 / 30.2 / 31.4 µs at 3 ... 8
    /// rows, the grouped fold 23.4 ... 46.0. Two rows keep the grouped fold:
    /// in the model (qt2.sh) the tile saved nothing there, at verify width 2
    /// or for two batched rows.
    static let qsaFoldTiles: [Int: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)] = [
        3: (2, 3), 4: (2, 4), 5: (2, 5), 6: (2, 6), 7: (2, 7), 8: (4, 4),
        9: (2, 3), 10: (2, 5), 11: (2, 4), 12: (2, 6), 13: (2, 4), 14: (2, 7), 15: (2, 5),
        16: (4, 4),
    ]

    static func foldKind(
        projections: [Qwen4ExpTileProjection], rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)
    ) -> String {
        let first = projections[0]
        let sizes = projections.map { String($0.weight.dim(0)) }.joined(separator: "/")
        let path = widthPath(rows: rows, geometry: geometry)
        return "fold b\(first.bits) g\(first.groupSize) k\(first.scales.dim(1) * first.groupSize)"
            + " n\(sizes) \(path) r\(geometry.rowsPerSimdgroup)"
            + " tc\(geometry.rowsPerThreadgroup) \(first.scales.dtype)"
    }

    /// The fold on the tile for `rows` vectors of `x` once its kind has
    /// matched `reference(row)` (the one-row fold: every projection's result
    /// for one vector, the launch plain decode runs) bit for bit on this GPU;
    /// nil when it has not (the caller keeps its route).
    static func checkedApplyFold(
        x: MLXArray, projections: [Qwen4ExpTileProjection], rows: Int, leading: [Int],
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int),
        reference: (MLXArray) -> [MLXArray]?
    ) -> [MLXArray]? {
        let key = foldKind(projections: projections, rows: rows, geometry: geometry)
        guard
            ensureFoldVerdict(
                key: key, projections: projections, rows: rows, geometry: geometry,
                when: "first use", reference: reference)
        else { return nil }
        return applyFold(
            x: x, projections: projections, rows: rows, leading: leading, geometry: geometry)
    }

    private static func ensureFoldVerdict(
        key: String, projections: [Qwen4ExpTileProjection], rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int), when: String,
        reference: (MLXArray) -> [MLXArray]?
    ) -> Bool {
        if let known = lock.withLock({ verdicts[key] }) { return known }
        let ok =
            !failSelfCheckForTesting
            && foldSelfCheck(
                projections: projections, rows: rows, geometry: geometry, reference: reference)
        lock.withLock { verdicts[key] = ok }
        log(
            ok
                ? "self-check ok (\(when)) \(key)"
                : "self-check MISMATCH (\(when)) \(key): keeps the earlier route")
        return ok
    }

    /// Self-checks every width of the fold's table for these projections that
    /// has no verdict yet. Returns (kinds checked now, of them failed). Call
    /// at model load.
    public static func preCheckFold(
        projections: [Qwen4ExpTileProjection], reference: (MLXArray) -> [MLXArray]?
    ) -> (checked: Int, failed: Int) {
        guard enabledInProcess, qsaFoldEnabledInProcess, let first = projections.first else {
            return (0, 0)
        }
        let inputDim = first.scales.dim(1) * first.groupSize
        var checked = 0
        var failed = 0
        for rows in 2 ... maxRows {
            guard
                let geometry = foldGeometry(
                    rows: rows, inputDim: inputDim,
                    outputDims: projections.map { $0.weight.dim(0) }, bits: first.bits,
                    groupSize: first.groupSize)
            else { continue }
            let key = foldKind(projections: projections, rows: rows, geometry: geometry)
            if lock.withLock({ verdicts[key] }) != nil { continue }
            checked += 1
            if !ensureFoldVerdict(
                key: key, projections: projections, rows: rows, geometry: geometry,
                when: "load", reference: reference)
            {
                failed += 1
            }
        }
        return (checked, failed)
    }

    /// Every projection of the fold on a fixed `[rows, K]` input against the
    /// one-row fold of each vector, evaluated now and compared bit for bit.
    private static func foldSelfCheck(
        projections: [Qwen4ExpTileProjection], rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int),
        reference: (MLXArray) -> [MLXArray]?
    ) -> Bool {
        let first = projections[0]
        let inputDim = first.scales.dim(1) * first.groupSize
        let probe =
            (MLXRandom.normal([rows, inputDim], key: MLXRandom.key(UInt64(8_111 + rows)))
            * Float(0.5)).asType(first.scales.dtype)
        guard
            let got = applyFold(
                x: probe, projections: projections, rows: rows, leading: [rows],
                geometry: geometry)
        else { return false }
        var perRow: [[MLXArray]] = []
        for row in 0 ..< rows {
            guard let one = reference(probe[row ..< row + 1]), one.count == projections.count
            else { return false }
            perRow.append(one)
        }
        let wanted = projections.indices.map { p in
            concatenated(
                perRow.map { $0[p].reshaped(1, projections[p].weight.dim(0)) }, axis: 0)
        }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(got + wanted)
        for (a, b) in zip(got, wanted) {
            guard a.shape == b.shape, a.dtype == b.dtype, a.dtype.size == 2 else { return false }
            let differing = notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                .asType(.int32).sum().item(Int.self)
            if differing != 0 { return false }
        }
        return true
    }

    /// The fold's tile launch: 1 ... 4 projections of the same `x` (same bits,
    /// group size and packs per lane), each projection's output tiles in
    /// turn on grid z, window chunks on grid y. Nil when the kernel is
    /// unavailable or the layout does not fit.
    static func applyFold(
        x: MLXArray, projections: [Qwen4ExpTileProjection], rows: Int, leading: [Int],
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)
    ) -> [MLXArray]? {
        guard let kernel = tileFoldKernel, (1 ... 4).contains(projections.count) else { return nil }
        let first = projections[0]
        let inputDim = x.dim(-1)
        let packs = Qwen4ExpAffineQMV.packsPerThread(
            inputDim: inputDim, outputDim: first.weight.dim(0), bits: first.bits)
        let valuesPerThread = Qwen4ExpAffineQMV.packFactor(first.bits) * packs
        guard inputDim % (valuesPerThread * Qwen4ExpAffineQMV.simdWidth) == 0,
            first.groupSize % valuesPerThread == 0,
            withinEnvelope(
                bits: first.bits, packsPerThread: packs,
                rowsPerSimdgroup: geometry.rowsPerSimdgroup,
                rowsPerThreadgroup: geometry.rowsPerThreadgroup)
        else { return nil }
        for p in projections {
            guard p.bits == first.bits, p.groupSize == first.groupSize,
                Qwen4ExpAffineQMV.packsPerThread(
                    inputDim: inputDim, outputDim: p.weight.dim(0), bits: p.bits) == packs
            else { return nil }
        }
        let r = geometry.rowsPerSimdgroup
        let tc = geometry.rowsPerThreadgroup
        let chunks = (rows + tc - 1) / tc
        var padded = projections
        while padded.count < 4 { padded.append(first) }
        let sizes = padded.map { $0.weight.dim(0) }
        let tiles = sizes.map { ($0 + 2 * r - 1) / (2 * r) }
        let used = projections.count
        let totalTiles = tiles[0 ..< used].reduce(0, +)
        var inputs: [MLXArray] = [x]
        for p in padded { inputs += [p.weight, p.scales, p.biases] }
        inputs.append(MLXArray(Int32(rows)))
        let outputs = kernel(
            inputs,
            template: [
                ("T", first.scales.dtype),
                ("BITS", first.bits),
                ("GS", first.groupSize),
                ("K_SIZE", inputDim),
                ("N0", sizes[0]), ("N1", sizes[1]), ("N2", sizes[2]), ("N3", sizes[3]),
                ("T1", tiles[0]), ("T2", tiles[0] + tiles[1]),
                ("T3", tiles[0] + tiles[1] + tiles[2]),
                ("PACKS_PER_THREAD", packs),
                ("ROWS", r),
                ("TOKENS_PER_TG", tc),
                ("PARTIAL", rows % tc == 0 ? 0 : 1),
            ],
            grid: (Qwen4ExpAffineQMV.simdWidth, 2 * chunks, totalTiles),
            threadGroup: (Qwen4ExpAffineQMV.simdWidth, 2, 1),
            outputShapes: sizes.map { leading + [$0] },
            outputDTypes: Array(repeating: first.scales.dtype, count: 4))
        guard outputs.count == 4 else { return nil }
        return Array(outputs[0 ..< used])
    }
}

/// Nil when the fold source could not be derived (`applyFold` returns nil and
/// the fold keeps its earlier route).
private let tileFoldKernel: MLXFast.MLXFastKernel? = qwen4AffineQMVTileFoldSource.map {
    MLXFast.metalKernel(
        name: "qwen4_affine_qmv_tile_fold",
        inputNames: [
            "x", "w0", "scales0", "biases0", "w1", "scales1", "biases1", "w2", "scales2",
            "biases2", "w3", "scales3", "biases3", "tokens",
        ],
        outputNames: ["y0", "y1", "y2", "y3"],
        source: $0,
        header: qwen4AffineQMVHeader + qwen4AffineQMVMultiTokenHeader,
        ensureRowContiguous: true)
}

extension Qwen4ExpTileQMV {
    /// Tests only: whether the fold's kernel exists (its source was derived
    /// from the single-bank tile's).
    static var foldKernelAvailable: Bool { tileFoldKernel != nil }
}

/// `qwen4AffineQMVTileSource` for up to four projections of the same input:
/// the output tile on grid z selects the projection (tiles `[0, T1)` the
/// first, `[T1, T2)` the second, ...), whose bank, row count and output the
/// tile then reads under the single-bank source's names. Every other line is
/// the single-bank source's, so every output keeps its per-row arithmetic.
/// Nil unless the single-bank source reads its tile index exactly once.
let qwen4AffineQMVTileFoldSource: String? = qwen4TileFoldSource(qwen4AffineQMVTileSource)

/// `single` (a single-bank tile source) as the fold's source, or nil when it
/// does not read its tile index exactly once.
func qwen4TileFoldSource(_ single: String) -> String? {
    let anchor =
        "constexpr bool N_TAIL = (N_SIZE % BN) != 0;\nuint n_tile = threadgroup_position_in_grid.z;\n"
    guard single.components(separatedBy: anchor).count == 2 else { return nil }
    let prologue = """
        constexpr bool N_TAIL = (N0 % BN) != 0 || (N1 % BN) != 0 || (N2 % BN) != 0
            || (N3 % BN) != 0;
        const uint tile_all = threadgroup_position_in_grid.z;
        const int proj = tile_all < uint(T1) ? 0 : (tile_all < uint(T2) ? 1 : (tile_all < uint(T3) ? 2 : 3));
        const int N_SIZE = proj == 0 ? N0 : (proj == 1 ? N1 : (proj == 2 ? N2 : N3));
        const device uint32_t* w = proj == 0 ? w0 : (proj == 1 ? w1 : (proj == 2 ? w2 : w3));
        const device T* scales = proj == 0 ? scales0 : (proj == 1 ? scales1 : (proj == 2 ? scales2 : scales3));
        const device T* biases = proj == 0 ? biases0 : (proj == 1 ? biases1 : (proj == 2 ? biases2 : biases3));
        device T* y = proj == 0 ? y0 : (proj == 1 ? y1 : (proj == 2 ? y2 : y3));
        uint n_tile = tile_all - uint(proj == 0 ? 0 : (proj == 1 ? T1 : (proj == 2 ? T2 : T3)));

        """
    return single.replacingOccurrences(of: anchor, with: prologue)
}
