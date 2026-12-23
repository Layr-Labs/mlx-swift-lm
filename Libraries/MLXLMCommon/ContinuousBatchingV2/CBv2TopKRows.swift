// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXFast

/// The `k` highest values of every row, best first, in two launches: what
/// `argPartition(-x, kth: k - 1)[..<k]` and the sort of those candidates give.
/// MLX sorts the whole row for that (248,320 values for Qwen4), stably, so its
/// order is value down, then token up, with NaN last. This finds the same
/// tokens in the same order: sixteen pieces of the row each give their own `k`
/// best, and a second launch ranks those. A piece's best:
///   1. 64 parts of the piece each give their maximum. The k-th highest of
///      those maxima is a bar at least `k` values reach.
///   2. The values at or above the bar go into a list (about `k` of them on a
///      model's logits), and each one's rank is counted in it.
///   3. A row that is `-infinity` almost everywhere (a grammar's mask) lists
///      its other values and fills up with the lowest masked tokens.
///   4. Where more values reach the bar than the list holds (long ties), the
///      k-th value and then the last tied token are found by bisection, so the
///      list has exactly `k` entries. No case is left to an estimate.
/// Values are only compared and copied, never calculated with.
public enum CBv2TopKRows {
    /// `DARKBLOOM_CBV2_TOPK_ROWS=1`; off unless it is exactly `1`.
    public static let environmentKey = "DARKBLOOM_CBV2_TOPK_ROWS"
    static let enabledInProcess =
        ProcessInfo.processInfo.environment[environmentKey] == "1"
    /// Tests only (nil: the process's setting).
    @TaskLocal static var override: Bool?

    static let maxWidth = 64
    static let threads = 256
    static let pieces = 16

    /// `(tokens [rows, k] uint32, values [rows, k])`, or nil where not covered
    /// or not checked (`verified`); the caller then sorts as before.
    static func select(_ x: MLXArray, k: Int) -> (indices: MLXArray, values: MLXArray)? {
        guard override ?? enabledInProcess, covers(x, k: k), verified(vocab: x.dim(1)) else {
            return nil
        }
        return launch(x, k: k)
    }

    static func covers(_ x: MLXArray, k: Int) -> Bool {
        x.ndim == 2 && x.dtype == .float32 && x.dim(0) >= 1 && k >= 1 && k <= maxWidth
            && x.dim(1) >= pieces * maxWidth && x.dim(1) <= 1 << 24
            && Device.defaultDevice().deviceType == .gpu
    }

    static func launch(_ x: MLXArray, k: Int) -> (indices: MLXArray, values: MLXArray) {
        let rows = x.dim(0)
        let width = MLXArray(Int32(k))
        let best = piecesKernel(
            [x, width], template: [],
            grid: (threads * pieces, 1, rows), threadGroup: (threads, 1, 1),
            outputShapes: [[rows, pieces * k], [rows, pieces * k]],
            outputDTypes: [.uint32, .float32])
        let out = mergeKernel(
            [best[0], best[1], width], template: [],
            grid: (threads, 1, rows), threadGroup: (threads, 1, 1),
            outputShapes: [[rows, k], [rows, k]], outputDTypes: [.uint32, .float32])
        return (out[0], out[1])
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var checked: [Int: Bool] = [:]

    /// Whether the launch gave MLX's tokens and values at `vocab` (once per
    /// vocabulary and process; call it at load).
    static func verified(vocab: Int) -> Bool {
        if let known = lock.withLock({ checked[vocab] }) { return known }
        let ok = (try? withError { try selfCheck(vocab: vocab, $0) }) ?? false
        lock.withLock { checked[vocab] = ok }
        let result = ok ? "passed" : "FAILED, the full sort stays"
        FileHandle.standardError.write(
            Data("[cbv2-topk-rows] load-time check at vocab \(vocab) \(result)\n".utf8))
        return ok
    }

    /// Rows a model or a grammar can leave behind, each against MLX's sort.
    static func probes(vocab: Int, seed: UInt64) -> MLXArray {
        func normal(_ i: UInt64, _ scale: Float) -> MLXArray {
            (MLXRandom.normal([1, vocab], key: MLXRandom.key(seed + i)) * scale)
                .asType(.bfloat16).asType(.float32)
        }
        func with(_ row: MLXArray, _ change: (inout [Float]) -> Void) -> MLXArray {
            var values = row.asArray(Float.self)
            change(&values)
            return MLXArray(values, [1, vocab])
        }
        let low = -Float.infinity
        var rows = [normal(0, 4), normal(1, 0.05), normal(2, 30) / Float(0.7)]
        rows.append(MLXArray.zeros([1, vocab], dtype: .float32))
        // Both zeros are equal; one value at many tokens.
        rows.append(
            with(normal(3, 1)) { v in for i in 0 ..< vocab { v[i] = i % 3 == 0 ? -0.0 : 0 } })
        rows.append(
            with(normal(4, 1)) { v in for i in stride(from: 3, to: vocab, by: 5) { v[i] = 9 } })
        rows.append(with(normal(5, 2)) { v in for i in 20_000 ..< 23_000 { v[i % vocab] = 7 } })
        // 0, 1, 7, 20 and 2,000 allowed tokens.
        for (n, step) in [(0, 1), (1, 1), (7, 911), (20, 3), (2_000, 2)] {
            rows.append(
                with(normal(6, 3)) { v in
                    var kept = [Int: Float]()
                    for i in 0 ..< n { kept[(77 + i * step) % vocab] = v[(77 + i * step) % vocab] }
                    for i in 0 ..< vocab { v[i] = kept[i] ?? low }
                })
        }
        rows.append(
            with(normal(7, 3)) { v in for i in stride(from: 1, to: vocab, by: 97) { v[i] = .nan } })
        rows.append(
            with(normal(8, 3)) { v in for i in 0 ..< vocab where i % 40_000 > 3 { v[i] = .nan } })
        rows.append(
            with(normal(9, 3)) { v in
                for i in 0 ..< 9 { v[(i * 1_000 + 5) % vocab] = .infinity }
            })
        return concatenated(rows, axis: 0)
    }

    static func selfCheck(vocab: Int, _ error: ErrorBox) throws -> Bool {
        let x = probes(vocab: vocab, seed: 9_300)
        for k in [1, 20, maxWidth] {
            guard covers(x, k: k) else { return false }
            let want = argPartition(-x, kth: k - 1, axis: -1)[0..., ..<k]
            let order = argSort(-takeAlong(x, want, axis: -1), axis: -1)
            let indices = takeAlong(want, order, axis: -1)
            let values = takeAlong(x, indices, axis: -1)
            let got = launch(x, k: k)
            let same = [
                all(got.indices .== indices),
                all(got.values.view(dtype: .uint32) .== values.view(dtype: .uint32)),
            ]
            try error.check()
            try checkedEval(same)
            guard same.allSatisfy({ $0.item(Bool.self) }) else { return false }
        }
        return true
    }

    private static let piecesSource = """
        constexpr uint L = 256;
        constexpr uint N = 4;
        constexpr uint PARTS = 64;
        constexpr uint PIECES = 16;
        constexpr uint CAP = 1024;
        constexpr float LOW = -metal::numeric_limits<float>::infinity();
        alignas(16) threadgroup float part_max[PARTS];
        alignas(16) threadgroup float list_v[CAP];
        alignas(16) threadgroup uint list_i[CAP];
        alignas(16) threadgroup atomic_uint listed[4];
        alignas(16) threadgroup float bar[4];
        alignas(16) threadgroup uint sums[8];
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.z;
        const uint piece = threadgroup_position_in_grid.x;
        const uint all = uint(x_shape[1]);
        const uint K = uint(width);
        const uint span = (all + PIECES - 1u) / PIECES;
        const uint start = metal::min(piece * span, all);
        const uint V = metal::min(span, all - start);
        const device float* in = x + size_t(row) * size_t(all) + start;
        const size_t place = (size_t(row) * PIECES + piece) * size_t(K);
        device uint* out_i = indices + place;
        device float* out_v = values + place;
        // 1. The maxima of 64 parts (four threads each) and their K-th.
        float best = LOW;
        for (uint at = tid * N; at < V; at += L * N) {
          for (uint i = at; i < metal::min(at + N, V); ++i) {
            const float v = in[i];
            best = v > best ? v : best;
          }
        }
        for (ushort s = 1; s < 4; s *= 2) {
          const float other = simd_shuffle_xor(best, s);
          best = other > best ? other : best;
        }
        if ((lane & 3u) == 0u) {
          part_max[group * 8u + lane / 4u] = best;
        }
        if (tid == 0) {
          atomic_store_explicit(&listed[0], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < PARTS) {
          const float mine = part_max[tid];
          uint rank = 0;
          for (uint j = 0; j < PARTS; ++j) {
            const float v = part_max[j];
            rank += uint(v > mine || (v == mine && j < tid));
          }
          if (rank == K - 1u) {
            bar[0] = mine;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 2. The values that reach the bar; above it only where it is -infinity.
        const float reach = bar[0];
        const bool masked = reach == LOW;
        for (uint at = tid * N; at < V; at += L * N) {
          for (uint i = at; i < metal::min(at + N, V); ++i) {
            const float v = in[i];
            if (masked ? v > reach : v >= reach) {
              const uint slot = atomic_fetch_add_explicit(&listed[0], 1u, memory_order_relaxed);
              if (slot < CAP) {
                list_v[slot] = v;
                list_i[slot] = i;
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint count = atomic_load_explicit(&listed[0], memory_order_relaxed);
        if (count > CAP) {
          // 4. The K-th value, then the last tied token that still belongs.
          uint lo = topk_key(reach);
          uint hi = topk_key(metal::numeric_limits<float>::infinity());
          while (lo < hi) {
            const uint mid = lo + (hi - lo + 1u) / 2u;
            uint n = 0;
            for (uint at = tid * N; at < V; at += L * N) {
              for (uint i = at; i < metal::min(at + N, V); ++i) {
                const float v = in[i];
                n += uint(v == v && topk_key(v) >= mid);
              }
            }
            n = simd_sum(n);
            if (lane == 0u) {
              sums[group] = n;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            n = simd_sum(lane < 8u ? sums[lane] : 0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (n >= K) {
              lo = mid;
            } else {
              hi = mid - 1u;
            }
          }
          uint first = 0;
          uint last = V - 1u;
          while (first < last) {
            const uint mid = first + (last - first) / 2u;
            uint n = 0;
            for (uint at = tid * N; at < V; at += L * N) {
              for (uint i = at; i < metal::min(at + N, V); ++i) {
                const float v = in[i];
                const uint key = v == v ? topk_key(v) : 0u;
                n += uint(key > lo || (key == lo && i <= mid));
              }
            }
            n = simd_sum(n);
            if (lane == 0u) {
              sums[group] = n;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            n = simd_sum(lane < 8u ? sums[lane] : 0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (n >= K) {
              last = mid;
            } else {
              first = mid + 1u;
            }
          }
          if (tid == 0) {
            atomic_store_explicit(&listed[0], 0u, memory_order_relaxed);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint at = tid * N; at < V; at += L * N) {
            for (uint i = at; i < metal::min(at + N, V); ++i) {
              const float v = in[i];
              const uint key = v == v ? topk_key(v) : 0u;
              if (key > lo || (key == lo && i <= first)) {
                const uint slot = atomic_fetch_add_explicit(&listed[0], 1u, memory_order_relaxed);
                if (slot < CAP) {
                  list_v[slot] = v;
                  list_i[slot] = i;
                }
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          count = metal::min(atomic_load_explicit(&listed[0], memory_order_relaxed), CAP);
        }
        // Every listed value's place: value down, then token up.
        for (uint at = tid; at < count; at += L) {
          const float v = list_v[at];
          const uint i = list_i[at];
          uint rank = 0;
          for (uint j = 0; j < count; ++j) {
            const float o = list_v[j];
            rank += uint(o > v || (o == v && list_i[j] < i));
          }
          if (rank < K) {
            out_i[rank] = start + i;
            out_v[rank] = v;
          }
        }
        // 3. Fewer than K values above -infinity: the lowest masked tokens, then
        //    the lowest that are not a number, then nothing (a short piece).
        if (tid == 0 && count < K) {
          uint slot = count;
          for (uint i = 0; i < V && slot < K; ++i) {
            if (in[i] == LOW) {
              out_i[slot] = start + i;
              out_v[slot++] = in[i];
            }
          }
          for (uint i = 0; i < V && slot < K; ++i) {
            if (in[i] != in[i]) {
              out_i[slot] = start + i;
              out_v[slot++] = in[i];
            }
          }
          for (; slot < K; ++slot) {
            out_i[slot] = 0xFFFFFFFFu;
            out_v[slot] = metal::numeric_limits<float>::quiet_NaN();
          }
        }
        threadgroup_clear(tid, L, part_max, list_v, list_i, listed, bar, sums);
        """

    /// Each entry's place among all pieces' entries: value down, NaN last, token up.
    private static let mergeSource = """
        const uint row = threadgroup_position_in_grid.z;
        const uint n = uint(ids_shape[1]);
        const uint K = uint(width);
        const device uint* in_i = ids + size_t(row) * size_t(n);
        const device float* in_v = found + size_t(row) * size_t(n);
        for (uint at = thread_position_in_threadgroup.x; at < n; at += threads_per_threadgroup.x) {
          const float v = in_v[at];
          const uint i = in_i[at];
          const bool bad = v != v;
          uint rank = 0;
          for (uint j = 0; j < n; ++j) {
            const float o = in_v[j];
            const bool worse = o != o;
            rank += uint(
                bad ? (!worse || in_i[j] < i) : (!worse && (o > v || (o == v && in_i[j] < i))));
          }
          if (rank < K) {
            indices[size_t(row) * size_t(K) + rank] = i;
            values[size_t(row) * size_t(K) + rank] = v;
          }
        }
        """

    private static let piecesKernel = MLXFast.metalKernel(
        name: "cbv2_topk_rows_pieces", inputNames: ["x", "width"],
        outputNames: ["indices", "values"], source: piecesSource,
        header: ThreadgroupScratch.metalSource + """

            // A float's place among all floats as an unsigned number; both zeros alike.
            inline uint topk_key(float v) {
              const uint bits = as_type<uint>(v == 0.0f ? 0.0f : v);
              return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
            }
            """, ensureRowContiguous: true)

    private static let mergeKernel = MLXFast.metalKernel(
        name: "cbv2_topk_rows_merge", inputNames: ["ids", "found", "width"],
        outputNames: ["indices", "values"], source: mergeSource, ensureRowContiguous: true)
}
