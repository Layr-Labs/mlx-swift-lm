// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Local exact multi-projection 8-bit group-64 affine QMV tile fold for
// Qwen4Exp shapes not listed in MLXLMCommon's fixed `Qwen4ExpTileQMV`:
//   1. Dense QSA input fold `[8192, 512, 512, 128]` (skips the 512 dead
//      index-query rows when strictly below the QSA budget, saving ~10.8 MB
//      of 8-bit weight reads per verify round across 10 full-attention layers).
//   2. PLE input fold `[8192, 2048]` (`key_proj` + `value_proj` in one tiled
//      launch instead of two non-tiled launches, reading `embeddings` once).
//
// Arithmetic matches `Qwen4ExpTileQMV` and `Qwen4ExpAffineQMV` statement for
// statement (`qmv_load_vector`, `qmv_unpack`, `qmv_qdot_unpacked`, `simd_sum`).
// Every compiled kind self-checks bit-for-bit against the one-row
// `Qwen4ExpAffineQMV.tryMulti` route (at load time via `preCheck`, or on first
// use as fallback) and falls back cleanly on any mismatch.
//
// Kill switch: `DARKBLOOM_QWEN4_LOCAL_TILE_FOLD=0` (also `false/no/off`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpLocalTileFold {
    static let environmentKey = "DARKBLOOM_QWEN4_LOCAL_TILE_FOLD"

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledInProcess }

    static let maxRows = 8
    static let supportedInputDim = 2048
    static let supportedBits = 8
    static let supportedGroupSize = 64

    static let tileTable: [Int: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)] = [
        3: (2, 3), 4: (2, 4), 5: (2, 5), 6: (2, 6), 7: (2, 7), 8: (4, 4),
    ]

    static func geometry(
        rows: Int, inputDim: Int, outputDims: [Int], bits: Int, groupSize: Int
    ) -> (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)? {
        guard isEnabled,
            Qwen4ExpTileQMV.enabledInProcess,
            (3 ... maxRows).contains(rows),
            inputDim == supportedInputDim,
            bits == supportedBits,
            groupSize == supportedGroupSize,
            outputDims == [8192, 512, 512, 128] || outputDims == [8192, 2048],
            let geom = tileTable[rows],
            outputDims.allSatisfy({ $0 % (2 * geom.rowsPerSimdgroup) == 0 })
        else { return nil }
        return geom
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [String: Bool] = [:]

    private static func kindKey(
        outputDims: [Int], rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int), dtype: DType
    ) -> String {
        let sizes = outputDims.map(String.init).joined(separator: "/")
        return "local_fold b8 g64 k2048 n\(sizes) rows\(rows) r\(geometry.rowsPerSimdgroup) tc\(geometry.rowsPerThreadgroup) \(dtype)"
    }

    /// Project `x` (`[..., 2048]`, `bfloat16`) through 2 or 4 packed 8-bit g64
    /// projections (`[8192, 512, 512, 128]` or `[8192, 2048]`). Uses the exact
    /// local tile fold for `rows in 3...8` when `tile == true`, otherwise
    /// returns nil so the caller falls back to `Qwen4ExpAffineQMV.tryMulti` or
    /// per-linear calls.
    ///
    /// `pair`: the two four-row windows `x` joins. Where the two-input launch
    /// was checked it reads them in place and `x` is never evaluated.
    static func project(
        _ x: MLXArray, _ linears: [Linear], tile: Bool, pair: (MLXArray, MLXArray)? = nil,
        pairSums: MLXArray? = nil
    ) -> [MLXArray]? {
        guard isEnabled, tile,
            Device.defaultDevice().deviceType == .gpu,
            x.ndim >= 2, x.dtype == .bfloat16,
            x.dim(-1) == supportedInputDim,
            linears.count == 2 || linears.count == 4
        else { return nil }
        let rows = x.size / supportedInputDim
        var packed: [Qwen4ExpTileProjection] = []
        packed.reserveCapacity(linears.count)
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: rows == 8 ? 4 : rows) else {
                return nil
            }
            packed.append(p)
        }
        let outputDims = packed.map { $0.weight.dim(0) }
        // Both windows read in place (`Qwen4ExpPairAttention`).
        if rows == 8, let pair,
            let other = Qwen4ExpPairAttention.attention(pair, packed, precomputedSums: pairSums)
        {
            return other
        }
        if ((2 ... 4).contains(rows) || (rows == 8 && outputDims == [8192, 512, 512, 128])),
            outputDims == [8192, 512, 512, 128] || outputDims == [8192, 2048],
            let fast = Qwen4ExpVerifyFold8.projectPacked(x, packed, rows: rows)
        {
            return fast
        }
        guard let geom = geometry(
            rows: rows, inputDim: supportedInputDim, outputDims: outputDims,
            bits: packed[0].bits, groupSize: packed[0].groupSize)
        else { return nil }
        for p in packed {
            guard p.bits == supportedBits, p.groupSize == supportedGroupSize,
                p.weight.dtype == .uint32, p.weight.ndim == 2,
                p.scales.dtype == .bfloat16, p.biases.dtype == .bfloat16,
                p.weight.dim(1) == supportedInputDim * supportedBits / 32,
                p.scales.shape == [p.weight.dim(0), supportedInputDim / supportedGroupSize],
                p.biases.shape == p.scales.shape
            else { return nil }
        }
        let key = kindKey(
            outputDims: outputDims, rows: rows, geometry: geom, dtype: packed[0].scales.dtype)
        guard ensureVerdict(key: key, projections: packed, rows: rows, geometry: geom, when: "first use")
        else { return nil }
        let leading = Array(x.shape.dropLast())
        if let pair, rows == 8, pair.0.size == x.size / 2, pair.1.size == pair.0.size,
            pair.0.dtype == x.dtype, pair.1.dtype == x.dtype,
            lock.withLock({ verdicts[pairKey(key)] }) == true
        {
            return apply(
                x: x, projections: packed, rows: rows, leading: leading, geometry: geom,
                pair: pair)
        }
        return apply(x: x, projections: packed, rows: rows, leading: leading, geometry: geom)
    }

    private static func pairKey(_ key: String) -> String { key + " two inputs" }

    /// Load-time self-check for every supported verify width `3 ... maxRows`.
    static func preCheck(_ linears: [Linear]) -> (checked: Int, failed: Int) {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            linears.count == 2 || linears.count == 4
        else { return (0, 0) }
        var packed: [Qwen4ExpTileProjection] = []
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: 3),
                p.bits == supportedBits, p.groupSize == supportedGroupSize,
                p.weight.dtype == .uint32, p.weight.ndim == 2,
                p.scales.dtype == .bfloat16, p.biases.dtype == .bfloat16,
                p.weight.dim(1) == supportedInputDim * supportedBits / 32,
                p.scales.shape == [p.weight.dim(0), supportedInputDim / supportedGroupSize],
                p.biases.shape == p.scales.shape
            else {
                return (0, 0)
            }
            packed.append(p)
        }
        let outputDims = packed.map { $0.weight.dim(0) }
        if outputDims == [8192, 512, 512, 128] || outputDims == [8192, 2048] {
            _ = Qwen4ExpVerifyFold8.preCheckPacked(
                packed, widths: outputDims.count == 2 ? [1, 2, 3, 4] : [2, 3, 4, 8])
            if outputDims.count == 4 {
                Qwen4ExpPairAttention.prepareAttention(packed) {
                    Qwen4ExpVerifyFold8.projectPacked($0, packed, rows: 8)
                }
            }
        }
        var checked = 0
        var failed = 0
        for rows in 3 ... maxRows {
            guard let geom = geometry(
                rows: rows, inputDim: supportedInputDim, outputDims: outputDims,
                bits: packed[0].bits, groupSize: packed[0].groupSize)
            else { continue }
            let key = kindKey(
                outputDims: outputDims, rows: rows, geometry: geom, dtype: packed[0].scales.dtype)
            if lock.withLock({ verdicts[key] }) != nil { continue }
            checked += 1
            if !ensureVerdict(
                key: key, projections: packed, rows: rows, geometry: geom, when: "load")
            {
                failed += 1
            } else if rows == 8, geom.rowsPerThreadgroup == 4, linears.count == 4,
                Qwen4ExpVerifyTile8.pairSplitEnabled
            {
                let pairChecked = (try? withError { fault -> Bool in
                    let same = selfCheck(
                        projections: packed, rows: rows, geometry: geom, pair: true)
                    try fault.check()
                    return same
                }) ?? false
                lock.withLock { verdicts[pairKey(key)] = pairChecked }
                let msg = "[qwen4-local-tile-fold] two inputs: \(pairChecked ? "ok" : "kept joined")\n"
                FileHandle.standardError.write(Data(msg.utf8))
            }
        }
        return (checked, failed)
    }

    private static func ensureVerdict(
        key: String, projections: [Qwen4ExpTileProjection], rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int), when: String
    ) -> Bool {
        if let known = lock.withLock({ verdicts[key] }) { return known }
        let ok = selfCheck(projections: projections, rows: rows, geometry: geometry)
        lock.withLock { verdicts[key] = ok }
        let msg =
            "[qwen4-local-tile-fold] "
            + (ok ? "self-check ok (\(when)) \(key)\n"
                : "self-check MISMATCH (\(when)) \(key): keeps fallback\n")
        FileHandle.standardError.write(Data(msg.utf8))
        return ok
    }

    private static func selfCheck(
        projections: [Qwen4ExpTileProjection], rows: Int,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int), pair: Bool = false
    ) -> Bool {
        let probe =
            (MLXRandom.normal([rows, supportedInputDim], key: MLXRandom.key(UInt64(9_311 + rows)))
            * Float(0.5)).asType(.bfloat16)
        guard
            let got = apply(
                x: probe, projections: projections, rows: rows, leading: [rows], geometry: geometry,
                pair: pair ? (probe[0 ..< rows / 2], probe[rows / 2 ..< rows]) : nil)
        else { return false }
        var perRow: [[MLXArray]] = []
        for row in 0 ..< rows {
            guard
                let one = Qwen4ExpAffineQMV.tryMulti(
                    x: probe[row ..< row + 1], projections: projections, tile: false),
                one.count == projections.count
            else { return false }
            perRow.append(one)
        }
        let wanted = projections.indices.map { p in
            concatenated(perRow.map { $0[p].reshaped(1, projections[p].weight.dim(0)) }, axis: 0)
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

    private struct LaunchKey: Hashable {
        let dtype: DType
        let rows: Int
        let used: Int
        let n0: Int
        let n1: Int
        let n2: Int
        let n3: Int
        let r: Int
        let tc: Int
        let leading0: Int
        let leading1: Int
        let leadingCount: Int
        let pair: Bool
    }

    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var tokenScalars: [Int: MLXArray] = [:]

    private static func cachedTokenScalar(_ rows: Int) -> MLXArray {
        launchLock.withLock {
            if let hit = tokenScalars[rows] { return hit }
            let arr = MLXArray(Int32(rows))
            eval(arr)
            if tokenScalars.count < 32 { tokenScalars[rows] = arr }
            return arr
        }
    }

    private static func apply(
        x: MLXArray, projections: [Qwen4ExpTileProjection], rows: Int, leading: [Int],
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int),
        pair: (MLXArray, MLXArray)? = nil
    ) -> [MLXArray]? {
        let used = projections.count
        guard used == 2 || used == 4, pair == nil || leading.count <= 2 else { return nil }
        let first = projections[0]
        let r = geometry.rowsPerSimdgroup
        let tc = geometry.rowsPerThreadgroup
        let chunks = (rows + tc - 1) / tc
        var padded = projections
        while padded.count < 4 { padded.append(first) }
        let sizes = padded.map { $0.weight.dim(0) }
        let tiles = sizes.map { ($0 + 2 * r - 1) / (2 * r) }
        let totalTiles = tiles[0 ..< used].reduce(0, +)
        var inputs: [MLXArray] = pair.map { [$0.0, $0.1] } ?? [x]
        for p in padded { inputs += [p.weight, p.scales, p.biases] }
        inputs.append(cachedTokenScalar(rows))
        let outputs: [MLXArray]
        if leading.count <= 2 {
            let key = LaunchKey(
                dtype: first.scales.dtype, rows: rows, used: used,
                n0: sizes[0], n1: sizes[1], n2: sizes[2], n3: sizes[3],
                r: r, tc: tc,
                leading0: leading.count > 0 ? leading[0] : 0,
                leading1: leading.count > 1 ? leading[1] : 0,
                leadingCount: leading.count, pair: pair != nil)
            let launch: MLXFast.MLXFastKernel.Launch = launchLock.withLock {
                if let cached = launchCache[key] { return cached }
                let outputShapes: [[Int]] = (0 ..< 4).map { idx in
                    idx < used ? (leading + [sizes[idx]]) : [1]
                }
                let built = (pair == nil ? kernel : pairKernel).prepare(
                    template: [
                        ("T", first.scales.dtype),
                        ("K_SIZE", supportedInputDim),
                        ("N0", sizes[0]), ("N1", sizes[1]), ("N2", sizes[2]), ("N3", sizes[3]),
                        ("T1", tiles[0]), ("T2", tiles[0] + tiles[1]),
                        ("T3", tiles[0] + tiles[1] + tiles[2]),
                        ("ROWS", r),
                        ("TOKENS_PER_TG", tc),
                        ("PARTIAL", rows % tc == 0 ? 0 : 1),
                    ],
                    grid: (32, 2 * chunks, totalTiles),
                    threadGroup: (32, 2, 1),
                    outputShapes: outputShapes,
                    outputDTypes: Array(repeating: first.scales.dtype, count: 4))
                if launchCache.count < 64 { launchCache[key] = built }
                return built
            }
            outputs = launch(inputs)
        } else {
            let outputShapes: [[Int]] = (0 ..< 4).map { idx in
                idx < used ? (leading + [sizes[idx]]) : [1]
            }
            outputs = kernel(
                inputs,
                template: [
                    ("T", first.scales.dtype),
                    ("K_SIZE", supportedInputDim),
                    ("N0", sizes[0]), ("N1", sizes[1]), ("N2", sizes[2]), ("N3", sizes[3]),
                    ("T1", tiles[0]), ("T2", tiles[0] + tiles[1]),
                    ("T3", tiles[0] + tiles[1] + tiles[2]),
                    ("ROWS", r),
                    ("TOKENS_PER_TG", tc),
                    ("PARTIAL", rows % tc == 0 ? 0 : 1),
                ],
                grid: (32, 2 * chunks, totalTiles),
                threadGroup: (32, 2, 1),
                outputShapes: outputShapes,
                outputDTypes: Array(repeating: first.scales.dtype, count: 4))
        }
        guard outputs.count == 4 else { return nil }
        return Array(outputs[0 ..< used])
    }

    private static let kernelHeader = """
        using namespace metal;

        template <typename T, int N>
        inline float local_qmv8_load_vector(const device T* x, thread float* xt) {
            float sum = 0.0f;
            for (int i = 0; i < N; ++i) {
                sum += x[i];
                xt[i] = x[i];
            }
            return sum;
        }

        template <int N>
        inline void local_qmv8_unpack(const device uint8_t* w, thread float* wf) {
            for (int i = 0; i < N; ++i) {
                wf[i] = w[i];
            }
        }

        template <int N>
        inline float local_qmv8_qdot_unpacked(
            const thread float* wf,
            const thread float* xt,
            float scale,
            float bias,
            float sum) {
            float accum = 0.0f;
            for (int i = 0; i < N; ++i) {
                accum += xt[i] * wf[i];
            }
            return scale * accum + sum * bias;
        }
        """

    private static let kernel = makeKernel(pair: false)
    /// Token group 0 reads `x`, token group 1 reads `x2`.
    private static let pairKernel = makeKernel(pair: true)

    private static func makeKernel(pair: Bool) -> MLXFast.MLXFastKernel {
      MLXFast.metalKernel(
        name: "qwen4_local_affine_qmv8_tile_fold" + (pair ? "_two_inputs" : ""),
        inputNames: (pair ? ["x", "x2"] : ["x"]) + [
            "w0", "scales0", "biases0", "w1", "scales1", "biases1",
            "w2", "scales2", "biases2", "w3", "scales3", "biases3", "tokens",
        ],
        outputNames: ["y0", "y1", "y2", "y3"],
        source: """
            constexpr int PF = 4;
            constexpr int BP = 4;
            constexpr int PPT = 2;
            constexpr int VPT = PF * PPT;
            constexpr int BLOCK = VPT * 32;
            constexpr int GS = 64;
            constexpr int SCALE_STEP = GS / VPT;
            constexpr int R = ROWS;
            constexpr int TC = TOKENS_PER_TG;
            constexpr int BN = 2 * R;
            static_assert(K_SIZE % BLOCK == 0, "whole blocks only");
            constexpr bool N_TAIL = (N0 % BN) != 0 || (N1 % BN) != 0
                || (N2 % BN) != 0 || (N3 % BN) != 0;
            const uint tile_all = threadgroup_position_in_grid.z;
            const int proj = tile_all < uint(T1) ? 0
                : (tile_all < uint(T2) ? 1 : (tile_all < uint(T3) ? 2 : 3));
            const int N_SIZE = proj == 0 ? N0 : (proj == 1 ? N1 : (proj == 2 ? N2 : N3));
            const device uint32_t* w = proj == 0 ? w0 : (proj == 1 ? w1 : (proj == 2 ? w2 : w3));
            const device T* scales = proj == 0 ? scales0
                : (proj == 1 ? scales1 : (proj == 2 ? scales2 : scales3));
            const device T* biases = proj == 0 ? biases0
                : (proj == 1 ? biases1 : (proj == 2 ? biases2 : biases3));
            device T* y = proj == 0 ? y0 : (proj == 1 ? y1 : (proj == 2 ? y2 : y3));
            uint n_tile = tile_all - uint(proj == 0 ? 0 : (proj == 1 ? T1 : (proj == 2 ? T2 : T3)));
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
            const device T* xp = \(pair ? "(chunk == 0u ? x : x2)" : "x + int(chunk) * TC * K_SIZE") + int(lane) * VPT;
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
                  sums[t] = local_qmv8_load_vector<T, VPT>(xp + t * K_SIZE, xv[t]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int row = 0; row < R; ++row) {
                if (row < rows_here) {
                  float wf[VPT];
                  local_qmv8_unpack<VPT>(ws + row * in_vec_size_w, wf);
                  const float s = float(sc[row * in_vec_size_g]);
                  const float b = float(bs[row * in_vec_size_g]);
                  _Pragma("clang loop unroll(full)")
                  for (int t = 0; t < TC; ++t) {
                    if (!PARTIAL || t < count) {
                      result[t][row] += local_qmv8_qdot_unpacked<VPT>(wf, xv[t], s, b, sums[t]);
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
            """,
        header: kernelHeader,
        ensureRowContiguous: true)
    }
}
