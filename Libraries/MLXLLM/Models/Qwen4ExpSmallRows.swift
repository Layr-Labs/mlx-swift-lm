// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Other shapes of the launches of one window of two or three rows, as drafted
/// text uses them. Most of today's shapes were chosen on four rows. Every output keeps its products, its order of
/// additions and its roundings; only the grouping changes.
///
/// `DARKBLOOM_QWEN4_SMALL_<LAUNCH>_<ROWS>`, ROWS 2 or 3, all off by default:
/// - `IN`, `OUT`: `RxS`, the DeltaNet input projection and the output
///   projections. R output rows a SIMD group (R times ROWS at most 16), S SIMD
///   groups a threadgroup (1, 2 or 4).
/// - `FRONT`: `RxS`, R gate and up rows a SIMD group (2 or 4), S of the window's
///   rows in one threadgroup (1, or all of them).
/// - `TAIL`: `RxS`, R output rows a threadgroup (2 or 4) for S of the window's
///   rows (1, or all of them).
/// - `MIXER`: down rows a threadgroup in the mixers' window projection: 1, or
///   4 for two rows; off when unset.
///
/// Each shape is compared bit for bit at load with the launch it replaces, on
/// real banks. A difference or an error keeps today's. None is timed.
enum Qwen4ExpSmallRows {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    private static func numbers(_ launch: String, _ rows: Int, count: Int) -> [Int]? {
        guard rows == 2 || rows == 3 else { return nil }
        let key = "DARKBLOOM_QWEN4_SMALL_\(launch)_\(rows)"
        guard
            let raw = Qwen4ExpEnvironment.snapshot[key]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty, raw != "0"
        else { return nil }
        let parts = raw.split(separator: "x").compactMap { Int($0) }
        return parts.count == count ? parts : nil
    }

    static func projectionShape(k: Int, rows: Int) -> (rows: Int, groups: Int)? {
        guard let n = numbers(k == 2048 ? "IN" : "OUT", rows, count: 2),
            (2 ... 8).contains(n[0]), n[0] * rows <= 16, [1, 2, 4].contains(n[1])
        else { return nil }
        return (n[0], n[1])
    }
    static func frontShape(rows: Int) -> (rows: Int, groups: Int)? {
        guard let n = numbers("FRONT", rows, count: 2), n[0] == 2 || n[0] == 4,
            n[1] == 1 || n[1] == rows, n != [2, 1]
        else { return nil }
        return (n[0], n[1])
    }
    static func tailShape(rows: Int) -> (rows: Int, tokens: Int)? {
        guard let n = numbers("TAIL", rows, count: 2), n[0] == 2 || n[0] == 4,
            n[1] == 1 || n[1] == rows, n != [2, 1]
        else { return nil }
        return (n[0], n[1])
    }
    static func mixerRows(rows: Int) -> Int? {
        guard rows == 2 || rows == 3 else { return nil }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SMALL_MIXER_\(rows)"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, !raw.isEmpty else { return nil }
        guard let n = numbers("MIXER", rows, count: 1)?.first, n == 1 || (n == 4 && rows == 2)
        else { return nil }
        return n
    }

    /// Every output of `got` has the bits of `want`.
    static func same(_ got: [MLXArray], _ want: [MLXArray]) throws -> Bool {
        guard !want.isEmpty, got.count == want.count else { return false }
        var checks = [MLXArray]()
        for (a, b) in zip(got, want) {
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            let bits: DType = a.dtype.size == 2 ? .uint16 : .uint32
            checks.append(all(a.view(dtype: bits) .== b.view(dtype: bits)))
        }
        try checkedEval(checks)
        return checks.allSatisfy { $0.item(Bool.self) }
    }

    /// Runs `body` in its own error scope; false for an error.
    static func passes(_ body: () throws -> Bool) -> Bool {
        (try? withError { fault -> Bool in
            let ok = try body()
            try fault.check()
            return ok
        }) ?? false
    }

    static func report(_ what: String, _ ok: Bool) {
        let result = ok ? "bit-exact, used" : "DIFFERENT or failed, today's shape"
        FileHandle.standardError.write(Data("[qwen4-small-rows] \(what): \(result)\n".utf8))
    }

    /// The projection of `[1, rows, k]` through a bank `[w, scales, biases]` of n
    /// outputs, in another shape. The caller compares it.
    static func projection(k: Int, n: Int, rows: Int, shape: (rows: Int, groups: Int)) -> Launch {
        let span = shape.rows * shape.groups
        return kernel.prepare(
            template: [
                ("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", rows),
                ("ROWS", shape.rows), ("SGS", shape.groups),
            ],
            grid: (32, shape.groups, (n + span - 1) / span), threadGroup: (32, shape.groups, 1),
            outputShapes: [[1, rows, n]], outputDTypes: [.bfloat16])
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_small_rows_q8", inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            const uint unit = threadgroup_position_in_grid.z * SGS + simdgroup_index_in_threadgroup;
            er_project<T, K_SIZE, TC, ROWS, false>(x, x, w, scales, biases, y,
                uint(N_SIZE), unit * uint(ROWS), 0u, thread_index_in_simdgroup);
            """,
        header: projectionHeader, ensureRowContiguous: true)

    /// One SIMD group: TC tokens by R output rows from `start`; a lane loads one
    /// factor pair a row and the owner hands it round (`SHUF`), or every lane loads
    /// its own. The last strip slides back into the bank and masks the rows it repeats.
    private static let projectionHeader = Qwen4ExpLaneSums.header + """
        using namespace metal;
        template <typename T, int K, int TC, int R, bool SHUF>
        inline void er_project(
            const device T* xa, const device T* xb, const device uint* w,
            const device T* scales, const device T* biases, device T* y,
            uint n_size, uint start, uint token0, uint lane) {
          static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                        "packed loads need only scalar alignment");
          static_assert(K % 2048 == 0, "whole factor strips");
          constexpr int NV = TC * R;
          constexpr int NP = NV <= 8 ? 8 : 16;
          static_assert(NV <= 16, "lane sums: at most 16 values");
          if (start >= n_size) return;
          const uint base = min(start, n_size - uint(R));
          float result[TC][R] = {};
          for (uint strip = 0; strip < uint(K); strip += 2048) {
            uint factors[R] = {};
            if (SHUF) {
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                const uint gi = (base + r) * (K / 64) + strip / 64 + lane;
                factors[r] = as_type<uint>(ushort2(
                    as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
              }
            }
            for (uint step = 0; step < 8; ++step) {
              const uint col = strip + step * 256 + lane * 8;
              const ushort owner = ushort(step * 4 + lane / 8);
              uint2 pw[R];
              T s_raw[R], b_raw[R];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                pw[r] = uint2(*(const device packed_uint2*)(w + (base + r) * (K / 4) + col / 4));
                if (!SHUF) {
                  const uint gi = (base + r) * (K / 64) + col / 64;
                  s_raw[r] = scales[gi];
                  b_raw[r] = biases[gi];
                }
              }
              half4 lo[R], hi[R];
              float s[R], b[R];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                lo[r] = half4(as_type<uchar4>(pw[r].x));
                hi[r] = half4(as_type<uchar4>(pw[r].y));
                if (SHUF) {
                  const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
                  s[r] = float(as_type<T>(sb.x));
                  b[r] = float(as_type<T>(sb.y));
                } else {
                  s[r] = float(s_raw[r]);
                  b[r] = float(b_raw[r]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                const device packed_ushort4* a = (const device packed_ushort4*)(
                    (t < 4 ? xa : xb) + (t % 4) * K + col);
                const float4 u = float4(as_type<vec<T, 4>>(ushort4(a[0])));
                const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[1])));
                float sum = 0.0f;
                for (int j = 0; j < 4; ++j) sum += u[j];
                for (int j = 0; j < 4; ++j) sum += v[j];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < R; ++r) {
                  float dot8 = 0.0f;
                  for (int j = 0; j < 4; ++j) dot8 += u[j] * float(lo[r][j]);
                  for (int j = 0; j < 4; ++j) dot8 += v[j] * float(hi[r][j]);
                  const float term = s[r] * dot8 + sum * b[r];
                  result[t][r] += term;
                }
              }
            }
          }
          float flat[NP];
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < NP; ++i) flat[i] = i < NV ? result[i / R][i % R] : 0.0f;
          const float value = qwen4_lane_sum<NP>(flat, lane);
          if (lane < uint(NV)) {
            const uint r = lane % uint(R);
            if (base + r >= start) {
              y[(token0 + lane / uint(R)) * n_size + base + r] = T(value);
            }
          }
        }

        """
}
