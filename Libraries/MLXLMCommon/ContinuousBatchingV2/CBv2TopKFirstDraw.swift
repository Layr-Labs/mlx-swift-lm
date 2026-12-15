// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXFast

/// The token of each row that the top-k-first tail draws today
/// (`LogitsPipelineV2.applyTopKFirst` + `SamplerV2.sample`), from that tail's
/// own candidate tensors in a few small launches instead of the token-order
/// masked row, its full-vocabulary softmax, the full-vocabulary keyed noise
/// and the argmax over them.
///
/// Today, after the candidates (`argPartition`, their sort, `logSumExp`
/// probabilities and `filterSorted`'s kept mask over `[rows, width]`), the tail
/// scatters the kept logits into a full `-infinity` row (`putAlong`), takes the
/// softmax of that row (MLX's `softmax_looped`), draws Exp(1) noise for every
/// token and takes `argMax(probs / noise)`. For rows of a batch where every
/// sampled row takes the top-k-first path (`TopKFirstPlan.needsFullSort`
/// false):
///   1. `keptKernel`, one threadgroup a row:
///      - the kept candidates' tokens, and for each thread the kept tokens it
///        reads in MLX's `softmax_looped` (1,024 threads, four reads each:
///        token `v` is read by thread `(v mod 4,096) / 4`, in block
///        `v / 4,096`), ascending;
///      - the masked row's normalizer: each thread replays `softmax_looped`
///        statement for statement over only the blocks holding one of its
///        kept tokens, in block order, then the same simdgroup and threadgroup
///        steps and `1 / sum`. A block with no kept token is skipped: in MLX
///        it leaves the max as it is, multiplies the normalizer by
///        `fast::exp(0)` (1) and adds `fast::exp(-inf)` (0), so skipping it
///        changes no bit;
///      - a thread owning more than `ownedLimit` kept tokens (impossible at
///        top-k 16 or less) sends its row through the same replay over a token
///        bitmap and every block in order (the scan; the same statements, so
///        the same bits), with no host sync;
///      - each candidate slot: its token, its masked-row probability
///        `exp(x - max) * (1 / sum)` and `t = -max(u, 2^-33)`, `u` MLX's
///        `uniform` for that token (`rbitsc`'s counters, `float(bits) / 2^32`,
///        `min(., nextafter(1, 0))`, `* 1`, `+ 0`: every step exact). A slot
///        that is not kept: token 0, p 0, t -0.5;
///      - a greedy row (`greedy`) keeps its logits: MLX's argmax over the whole
///        row by MLX's comparator;
///      - `special`: -1 (owner lists) or -2 (the scan) to take the draw, else
///        the row's token (greedy rows; 0 when nothing is kept or the
///        normalizer is not finite, as MLX's masked row is then NaN or
///        -infinity at every token).
///   2. MLX's own ops on `[rows, width]`: `ratio = p / maximum(-log1p(t),
///      2^-33)`. The noise's one inexact op, log, is MLX's prebuilt `Log1p`,
///      the same scalar function as on the full row.
///   3. `pickKernel`, one simdgroup a row: MLX's `ArgMax` comparator over the
///      slots' `(ratio, token)` pairs (a strict total order, so the slot order
///      does not matter), or `special`. A token outside the kept set has ratio
///      0 on the full row and a row with a kept token has a positive maximum,
///      so this is the full row's argmax, ties to the lower token.
/// JIT code does no transcendental but `fast::exp` (this fork's runtime
/// compile does not reproduce the prebuilt kernels' `log`), and its float
/// arithmetic is MLX's own expressions. A load-time self-check (`verified`)
/// compares the tokens, every kept slot's probability and `t`, and the route
/// (owner lists or the scan) with MLX's ops; the caller keeps MLX's ops when it
/// fails or the rows are not covered.
public enum CBv2TopKFirstDraw {
    /// MLX's `softmax_looped` threadgroup on Apple GPUs (the pipeline's
    /// maximum threads) and its reads per thread (`SOFTMAX_N_READS`).
    static let softmaxThreads = 1_024
    static let softmaxReads = 4
    /// The kept tokens one thread replays from its own list; more send the row
    /// through the scan.
    static let ownedLimit = 16
    /// Token-bitmap words (the scan) that fit beside the reduction scratch in
    /// 32 KB of threadgroup memory.
    static let maxBitmapWords = 7_936
    static let maxRows = 65_535
    /// The widest candidate set (`TopKFirstPlan.width`, at most
    /// `LogitsPipelineV2.topKFirstLimit`).
    static let maxWidth = 1_024

    /// Whether `rows` draws over `vocab` from `width` candidates each are
    /// covered.
    static func covers(rows: Int, vocab: Int, width: Int) -> Bool {
        let words = (vocab + 31) / 32
        return rows >= 1 && rows <= maxRows && vocab > MLXLMTopKFirstDrawLimits.softmaxLoopedLimit
            && words <= maxBitmapWords && width >= 1 && width <= maxWidth && width <= words
    }

    /// The tokens `[rows]` (int32) the masked row gives, or nil where not
    /// covered. `x [rows, vocab]` float32 is the logits the candidates came
    /// from; `sortedIndices [rows, width]` uint32 and `keep [rows, width]` bool
    /// are `LogitsPipelineV2.TopKFirstRows`'; `keys [rows, 2]` uint32 the rows'
    /// `MLXRandom.key` words; a row set in `greedy [rows]` (bool) takes its
    /// logits' argmax.
    static func draw(
        x: MLXArray, sortedIndices: MLXArray, keep: MLXArray, greedy: MLXArray? = nil,
        keys: MLXArray
    ) -> MLXArray? {
        guard
            let kept = keptList(
                x: x, sortedIndices: sortedIndices, keep: keep, greedy: greedy, keys: keys)
        else { return nil }
        return pick(kept)
    }

    /// Step 1's outputs, `[rows, width]` and `[rows]`.
    struct KeptList {
        let indices: MLXArray
        let t: MLXArray
        let probabilities: MLXArray
        let special: MLXArray
    }

    static func keptList(
        x: MLXArray, sortedIndices: MLXArray, keep: MLXArray, greedy: MLXArray?, keys: MLXArray
    ) -> KeptList? {
        guard Device.defaultDevice().deviceType == .gpu, x.ndim == 2, x.dtype == .float32,
            sortedIndices.ndim == 2, sortedIndices.dim(0) == x.dim(0),
            sortedIndices.dtype == .uint32, keep.shape == sortedIndices.shape, keep.dtype == .bool,
            keys.shape == [x.dim(0), 2], keys.dtype == .uint32,
            greedy.map({ $0.size == x.dim(0) }) ?? true,
            covers(rows: x.dim(0), vocab: x.dim(1), width: sortedIndices.dim(1))
        else { return nil }
        let rows = x.dim(0)
        let vocab = x.dim(1)
        let width = sortedIndices.dim(1)
        let modes = greedy?.reshaped([rows]).asType(.int32) ?? MLXArray.zeros([rows], dtype: .int32)
        let outputs = keptKernel(
            [x, sortedIndices, keep, keys, modes],
            // The width is read at run time (`sidx_shape`): one compile for every top-k.
            template: [
                ("TPB", softmaxThreads), ("NREADS", softmaxReads), ("OWN_MAX", ownedLimit),
                ("WORDS", (vocab + 31) / 32),
            ],
            grid: (softmaxThreads, 1, rows), threadGroup: (softmaxThreads, 1, 1),
            outputShapes: [[rows, width], [rows, width], [rows, width], [rows]],
            outputDTypes: [.int32, .float32, .float32, .int32])
        return KeptList(
            indices: outputs[0], t: outputs[1], probabilities: outputs[2], special: outputs[3])
    }

    /// Steps 2 and 3.
    static func pick(_ kept: KeptList) -> MLXArray {
        let rows = kept.t.dim(0)
        let noise = maximum(-log1p(kept.t), MLXArray(Float(0x1p-33)))
        let ratio = kept.probabilities / noise
        return pickKernel(
            [ratio, kept.indices, kept.special], template: [],
            grid: (32, 1, rows), threadGroup: (32, 1, 1),
            outputShapes: [[rows]], outputDTypes: [.int32])[0]
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var checked: [Int: Bool] = [:]

    /// Whether the launches matched MLX's ops at `vocab` (`selfCheck`, once per
    /// vocabulary and process; call it at load). A failure keeps MLX's ops and
    /// says so once.
    static func verified(vocab: Int) -> Bool {
        if let known = lock.withLock({ checked[vocab] }) { return known }
        let report = selfCheckReport(vocab: vocab)
        let ok = report?.passed ?? false
        lock.withLock { checked[vocab] = ok }
        if !ok {
            let detail =
                report.map {
                    "tokens \($0.tokens), probabilities \($0.probabilities), uniforms \($0.uniforms), routes \($0.routes)"
                } ?? "not covered"
            FileHandle.standardError.write(
                Data(
                    "[cbv2-topk-first-draw] self-check failed at vocab \(vocab) (\(detail) match); the masked row keeps the draw\n"
                        .utf8))
        }
        return ok
    }

    static func selfCheck(vocab: Int) -> Bool {
        selfCheckReport(vocab: vocab)?.passed ?? false
    }

    struct SelfCheckReport {
        let tokens: Bool
        let probabilities: Bool
        let uniforms: Bool
        /// Each drawn row took the expected route (`special` -1 for the owner
        /// lists, -2 for the scan where one thread owns more than
        /// `ownedLimit` kept tokens).
        let routes: Bool
        var passed: Bool { tokens && probabilities && uniforms && routes }
    }

    /// Kept tokens all read by one thread of MLX's `softmax_looped`: thread
    /// 5's first read of `count` blocks (`count` at most `vocab / 4,096`).
    static func sameThreadTokens(count: Int) -> [Int] {
        let block = softmaxThreads * softmaxReads
        return (0 ..< count).map { $0 * block + 5 * softmaxReads + $0 % softmaxReads }
    }

    /// The launches against MLX's ops (the top-k-first tail's mask, softmax,
    /// keyed Exp(1) noise and argmax; a greedy row's argmax) on synthetic rows:
    /// bf16 values with ties at the top, a flat row, masked tokens, a greedy
    /// row; top-k 1 / 20 / 50 / 1,024 with top-p, min-p and their disabled
    /// sentinels; and two rows whose kept tokens one thread reads more than
    /// `ownedLimit` of (the scan). Every token, every kept slot's probability
    /// and `t`, and every route must be MLX's bit for bit.
    static func selfCheckReport(vocab: Int) -> SelfCheckReport? {
        let n = 7
        let crowded = 24
        guard covers(rows: n, vocab: vocab, width: maxWidth),
            vocab >= crowded * softmaxThreads * softmaxReads,
            Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let owned = sameThreadTokens(count: crowded)
        var rows: [MLXArray] = []
        for r in 0 ..< n {
            let scale: Float = [4, 2, 0.05, 3, 4, 2, 1][r]
            var row = (MLXRandom.normal([1, vocab], key: MLXRandom.key(UInt64(7_100 + r))) * scale)
                .asType(.bfloat16).asType(.float32)
            if r == 1 || r == 4 {
                // Ties at the top: one value at many indices.
                var ties = [Float](repeating: -.infinity, count: vocab)
                for i in stride(from: 5, to: vocab, by: 7_919) { ties[i] = 9 }
                row = maximum(row, MLXArray(ties).reshaped([1, vocab]))
            }
            if r == 3 {
                // Masked tokens, as a grammar or the reserved ids leave them.
                var mask = [Bool](repeating: false, count: vocab)
                for i in 0 ..< 300 { mask[i] = true }
                row = which(MLXArray(mask).reshaped([1, vocab]), MLXArray(-Float.infinity), row)
            }
            if r == 5 || r == 6 {
                // One thread reads every top token: distinct values (row 5) or a
                // tie (row 6).
                var top = [Float](repeating: -.infinity, count: vocab)
                for (i, v) in owned.enumerated() { top[v] = r == 5 ? 20 - 0.25 * Float(i) : 10 }
                row = maximum(row, MLXArray(top).reshaped([1, vocab]))
            }
            rows.append(row)
        }
        let x = concatenated(rows, axis: 0)
        // Row 4 is greedy: the identity sentinels, as `setRows` leaves it.
        let topKs: [Int32] = [20, 1_024, 50, 1, Int32(vocab), 20, 50]
        let greedyRows = [false, false, false, false, true, false, false]
        let scanRows = [false, false, false, false, false, true, true]
        let topK = MLXArray(topKs).reshaped([n, 1])
        let topP = MLXArray([Float(0.95), 0.5, 2, 0.95, 2, 2, 0.95]).reshaped([n, 1])
        let minP = MLXArray([Float(0), 0.05, 0, 0, 0, 0, 0]).reshaped([n, 1])
        let seeds: [UInt64] = [11, 0xDEAD_BEEF_0123, 1 << 40, 42, 5, 77, 0xFFFF_FFFF]
        guard
            let plan = LogitsPipelineV2.TopKFirstPlan(
                topKs: topKs, sampled: greedyRows.map { !$0 }, vocabSize: vocab, enabled: true),
            !plan.needsFullSort
        else { return nil }
        let masked = LogitsPipelineV2.applyTopKTopPMinP(
            x, topK: topK, topP: topP, minP: minP, topKFirst: plan)
        let probs = softmax(masked, axis: -1)
        let uniforms = concatenated(
            seeds.map {
                MLXRandom.uniform(
                    low: Float(0), high: Float(1), [1, vocab], type: Float.self,
                    key: MLXRandom.key($0))
            }, axis: 0)
        let noise = SamplerV2.exponentialNoise(fromUniform: uniforms)
        let expected = which(
            MLXArray(greedyRows), argMax(masked, axis: -1), argMax(probs / noise, axis: -1)
        ).asType(.int32)
        let candidates = LogitsPipelineV2.topKFirstRows(
            x, plan: plan, topK: topK, topP: topP, minP: minP)
        var words: [UInt32] = []
        for seed in seeds {
            let (a, b) = keyWords(seed)
            words += [a, b]
        }
        guard
            let kept = keptList(
                x: x, sortedIndices: candidates.sortedIndices, keep: candidates.keep,
                greedy: MLXArray(greedyRows), keys: MLXArray(words).reshaped([n, 2]))
        else { return nil }
        let drawn = pick(kept)
        // Each slot against MLX's at its candidate (not kept: token 0, p 0,
        // t -0.5).
        let keep = candidates.keep
        let sidx = candidates.sortedIndices
        let wantIndices = which(keep, sidx.asType(.int32), MLXArray(Int32(0)))
        let wantP = which(keep, takeAlong(probs, sidx, axis: -1), MLXArray(Float(0)))
        let wantT = which(
            keep, -maximum(takeAlong(uniforms, sidx, axis: -1), MLXArray(Float(0x1p-33))),
            MLXArray(Float(-0.5)))
        let drawnRows = MLXArray(greedyRows.indices.filter { !greedyRows[$0] }.map { Int32($0) })
        let gotIndices = take(kept.indices, drawnRows, axis: 0)
        let gotP = take(kept.probabilities, drawnRows, axis: 0)
        let gotT = take(kept.t, drawnRows, axis: 0)
        let wI = take(wantIndices, drawnRows, axis: 0)
        let wP = take(wantP, drawnRows, axis: 0)
        let wT = take(wantT, drawnRows, axis: 0)
        eval(expected, drawn, kept.special, gotIndices, gotP, gotT, wI, wP, wT)
        let special = kept.special.asArray(Int32.self)
        let expectedTokens = expected.asArray(Int32.self)
        let routes = (0 ..< n).allSatisfy { r in
            greedyRows[r] ? special[r] == expectedTokens[r] : special[r] == (scanRows[r] ? -2 : -1)
        }
        return SelfCheckReport(
            tokens: expectedTokens == drawn.asArray(Int32.self),
            probabilities: wP.asArray(Float.self) == gotP.asArray(Float.self)
                && wI.asArray(Int32.self) == gotIndices.asArray(Int32.self),
            uniforms: wT.asArray(Float.self) == gotT.asArray(Float.self),
            routes: routes)
    }

    /// `MLXRandom.key(seed)`'s two words.
    static func keyWords(_ seed: UInt64) -> (UInt32, UInt32) {
        (UInt32(truncatingIfNeeded: seed >> 32), UInt32(truncatingIfNeeded: seed))
    }

    static let header = """
        // MLX ArgMax's comparator (arg_reduce.metal): whether `(cv, ci)`
        // replaces the best `(bv, bi)`.
        inline bool cbv2_draw_takes(float bv, uint bi, float cv, uint ci) {
          return (metal::isnan(cv) && (!metal::isnan(bv) || bi > ci))
              || (!metal::isnan(bv) && (bv < cv || (bv == cv && bi > ci)));
        }
        inline void cbv2_draw_simd(thread float& bv, thread uint& bi) {
          for (ushort offset = 16; offset > 0; offset /= 2) {
            const float nv = simd_shuffle_down(bv, offset);
            const uint ni = simd_shuffle_down(bi, offset);
            if (cbv2_draw_takes(bv, bi, nv, ni)) {
              bv = nv;
              bi = ni;
            }
          }
        }
        // MLX's threefry2x32 (random.metal).
        inline uint2 cbv2_threefry(uint2 key, uint2 count) {
          constexpr uint rot[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
          const uint ks[3] = {key.x, key.y, key.x ^ key.y ^ 0x1BD11BDAu};
          uint2 v;
          v.x = count.x + ks[0];
          v.y = count.y + ks[1];
          for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 4; ++j) {
              const uint r = rot[i % 2][j];
              v.x += v.y;
              v.y = (v.y << r) | (v.y >> (32 - r));
              v.y ^= v.x;
            }
            v.x += ks[(i + 1) % 3];
            v.y += ks[(i + 2) % 3] + uint(i) + 1u;
          }
          return v;
        }
        // MLX's Maximum / Minimum for floats (binary_ops.h).
        inline float cbv2_maximum(float x, float y) { return metal::isnan(x) ? x : (x > y ? x : y); }
        inline float cbv2_minimum(float x, float y) { return metal::isnan(x) ? x : (x < y ? x : y); }
        // Element `v` of MLX's `bits([1, V], 4, key)` (rbitsc: threads
        // y < V / 2 (+1 when V is odd) hash (y, y + grid) and write word 0 to
        // element y, word 1 to element y + grid; an odd V's last thread hashes
        // (y, 0) and drops word 1).
        inline uint cbv2_bits(uint2 key, uint v, uint V) {
          const uint half_size = V / 2;
          const bool odd = (V & 1u) != 0u;
          const uint gy = half_size + (odd ? 1u : 0u);
          if (v < gy) {
            return cbv2_threefry(key, uint2(v, (odd && v == half_size) ? 0u : v + gy)).x;
          }
          const uint y = v - gy;
          return cbv2_threefry(key, uint2(y, y + gy)).y;
        }
        // `-maximum(u, 2^-33)` for MLX's `uniform` from those bits:
        // float(bits) / float(UINT32_MAX) (2^32: exact), min with
        // nextafter(1, 0), * 1, + 0, then the noise's first maximum and
        // negation. Every step is exact.
        inline float cbv2_neg_uniform(uint bits) {
          float u = static_cast<float>(bits) / 4294967295.0f;
          u = cbv2_minimum(u, 0x1.fffffep-1f);
          u = 1.0f * u;
          u = u + 0.0f;
          return -cbv2_maximum(u, 0x1p-33f);
        }
        """

    static let keptSource = """
        constexpr uint L = uint(TPB);
        constexpr uint N = uint(NREADS);
        constexpr uint OWNED = uint(OWN_MAX);
        constexpr uint EMPTY = 0xFFFFFFFFu;
        // The kept candidates' tokens (EMPTY where not kept) in the first W
        // words, or the scan's token bitmap over all WORDS words.
        alignas(16) threadgroup atomic_uint scratch[WORDS];
        alignas(16) threadgroup atomic_uint crowded[1];
        alignas(16) threadgroup float local_max[32];
        alignas(16) threadgroup float local_normalizer[32];
        alignas(16) threadgroup uint local_idx[32];
        alignas(16) threadgroup uint local_count[32];
        const uint tid = thread_position_in_threadgroup.x;
        const uint simd_lane_id = thread_index_in_simdgroup;
        const uint simd_group_id = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.z;
        const uint V = uint(x_shape[1]);
        const uint W = uint(sidx_shape[1]);
        const size_t base = size_t(row) * size_t(V);
        const size_t cbase = size_t(row) * size_t(W);
        if (modes[row] != 0) {
          // A greedy row keeps its logits: MLX's argmax over the whole row.
          float bv = -metal::numeric_limits<float>::infinity();
          uint bi = EMPTY;
          for (uint v = tid; v < V; v += L) {
            const float c = x[base + v];
            if (cbv2_draw_takes(bv, bi, c, v)) {
              bv = c;
              bi = v;
            }
          }
          cbv2_draw_simd(bv, bi);
          if (simd_lane_id == 0) {
            local_max[simd_group_id] = bv;
            local_idx[simd_group_id] = bi;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (simd_group_id == 0) {
            bv = local_max[simd_lane_id];
            bi = local_idx[simd_lane_id];
            cbv2_draw_simd(bv, bi);
            if (simd_lane_id == 0) {
              special[row] = (bi == EMPTY) ? 0 : int(bi);
            }
          }
          for (uint j = tid; j < W; j += L) {
            idx[cbase + j] = 0;
            t[cbase + j] = -0.5f;
            p[cbase + j] = 0.0f;
          }
          // The whole threadgroup takes this branch: modes[row] is per row.
          threadgroup_clear(
              tid, L, scratch, crowded, local_max, local_normalizer, local_idx, local_count);
          return;
        }
        // 1. The kept candidates, and each thread's own kept tokens: MLX's
        //    softmax_looped reads token v in thread (v mod L * N) / N.
        if (tid == 0) {
          atomic_store_explicit(&crowded[0], 0u, memory_order_relaxed);
        }
        uint kept_here = 0;
        for (uint j = tid; j < W; j += L) {
          const bool k = keep[cbase + j];
          atomic_store_explicit(&scratch[j], k ? sidx[cbase + j] : EMPTY, memory_order_relaxed);
          kept_here += k ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint mine[OWNED];
        uint count = 0;
        for (uint j = 0; j < W; j++) {
          const uint v = atomic_load_explicit(&scratch[j], memory_order_relaxed);
          if (v != EMPTY && (v % (L * N)) / N == tid) {
            if (count < OWNED) {
              uint at = count;
              while (at > 0 && mine[at - 1] > v) {
                mine[at] = mine[at - 1];
                at--;
              }
              mine[at] = v;
            }
            count++;
          }
        }
        if (count > OWNED) {
          atomic_store_explicit(&crowded[0], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool scan = atomic_load_explicit(&crowded[0], memory_order_relaxed) != 0u;
        // 2. softmax_looped over the masked row, statement for statement; a
        //    block with no kept token is skipped (no bit changes).
        float prevmax;
        float maxval = -metal::numeric_limits<float>::max();
        float normalizer = 0;
        if (!scan) {
          // Only the blocks of this thread's kept tokens, in block order.
          uint at = 0;
          while (at < count) {
            const uint r = mine[at] / (L * N);
            float vals[N];
            for (int i = 0; i < int(N); i++) {
              vals[i] = -metal::numeric_limits<float>::infinity();
            }
            while (at < count && mine[at] / (L * N) == r) {
              vals[mine[at] % N] = x[base + mine[at]];
              at++;
            }
            prevmax = maxval;
            for (int i = 0; i < int(N); i++) {
              maxval = (maxval < vals[i]) ? vals[i] : maxval;
            }
            normalizer *= metal::fast::exp(prevmax - maxval);
            for (int i = 0; i < int(N); i++) {
              normalizer += metal::fast::exp(vals[i] - maxval);
            }
          }
        } else {
          // A thread owns more than OWNED kept tokens: the kept set as a token
          // bitmap, then every block in order.
          for (uint w = tid; w < uint(WORDS); w += L) {
            atomic_store_explicit(&scratch[w], 0u, memory_order_relaxed);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint j = tid; j < W; j += L) {
            if (keep[cbase + j]) {
              const uint v = sidx[cbase + j];
              atomic_fetch_or_explicit(&scratch[v >> 5], 1u << (v & 31u), memory_order_relaxed);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (int r = 0; r < int((V + N * L - 1) / (N * L)); r++) {
            const int offset = r * int(L) * int(N) + int(tid) * int(N);
            float vals[N];
            bool any = false;
            for (int i = 0; i < int(N); i++) {
              const uint v = uint(offset + i);
              const bool in = v < V
                  && ((atomic_load_explicit(&scratch[v >> 5], memory_order_relaxed) >> (v & 31u)) & 1u);
              any = any || in;
              vals[i] = in ? x[base + v] : -metal::numeric_limits<float>::infinity();
            }
            if (!any) {
              continue;
            }
            prevmax = maxval;
            for (int i = 0; i < int(N); i++) {
              maxval = (maxval < vals[i]) ? vals[i] : maxval;
            }
            normalizer *= metal::fast::exp(prevmax - maxval);
            for (int i = 0; i < int(N); i++) {
              normalizer += metal::fast::exp(vals[i] - maxval);
            }
          }
        }
        prevmax = maxval;
        maxval = simd_max(maxval);
        normalizer *= metal::fast::exp(prevmax - maxval);
        normalizer = simd_sum(normalizer);
        prevmax = maxval;
        if (simd_lane_id == 0) {
          local_max[simd_group_id] = maxval;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maxval = simd_max(local_max[simd_lane_id]);
        normalizer *= metal::fast::exp(prevmax - maxval);
        if (simd_lane_id == 0) {
          local_normalizer[simd_group_id] = normalizer;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        normalizer = simd_sum(local_normalizer[simd_lane_id]);
        normalizer = 1 / normalizer;
        // How many are kept, across the threadgroup.
        const uint kept_group = simd_sum(kept_here);
        if (simd_lane_id == 0) {
          local_count[simd_group_id] = kept_group;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint total = simd_sum(simd_lane_id < L / 32 ? local_count[simd_lane_id] : 0u);
        // 3. Each candidate slot: its token, p and t (not kept: 0, 0, -0.5).
        const uint2 key = uint2(keys[2 * row], keys[2 * row + 1]);
        for (uint j = tid; j < W; j += L) {
          if (keep[cbase + j]) {
            const uint v = sidx[cbase + j];
            idx[cbase + j] = int(v);
            t[cbase + j] = cbv2_neg_uniform(cbv2_bits(key, v, V));
            p[cbase + j] = metal::fast::exp(x[base + v] - maxval) * normalizer;
          } else {
            idx[cbase + j] = 0;
            t[cbase + j] = -0.5f;
            p[cbase + j] = 0.0f;
          }
        }
        if (tid == 0) {
          // Nothing kept (non-finite logits) or a normalizer that is not
          // finite: MLX's masked row is NaN or -infinity at every token, so
          // token 0.
          special[row] = (total == 0u || !metal::isfinite(normalizer)) ? 0 : (scan ? -2 : -1);
        }
        threadgroup_clear(
            tid, L, scratch, crowded, local_max, local_normalizer, local_idx, local_count);
        """

    static let pickSource = """
        constexpr uint EMPTY = 0xFFFFFFFFu;
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.z;
        const uint K = uint(ratio_shape[1]);
        const size_t base = size_t(row) * size_t(K);
        float bv = -metal::numeric_limits<float>::infinity();
        uint bi = EMPTY;
        for (uint s = lane; s < K; s += 32) {
          const float r = ratio[base + s];
          const uint v = uint(idx[base + s]);
          if (cbv2_draw_takes(bv, bi, r, v)) {
            bv = r;
            bi = v;
          }
        }
        cbv2_draw_simd(bv, bi);
        if (lane == 0) {
          const int sp = special[row];
          tokens[row] = sp >= 0 ? sp : int(bi);
        }
        """

    private static let keptKernel = MLXFast.metalKernel(
        name: "cbv2_topk_first_draw_kept",
        inputNames: ["x", "sidx", "keep", "keys", "modes"],
        outputNames: ["idx", "t", "p", "special"],
        source: keptSource, header: ThreadgroupScratch.metalSource + header,
        ensureRowContiguous: true)

    private static let pickKernel = MLXFast.metalKernel(
        name: "cbv2_topk_first_draw_pick",
        inputNames: ["ratio", "idx", "special"],
        outputNames: ["tokens"],
        source: pickSource, header: header, ensureRowContiguous: true)
}

extension CBv2TopKFirstDraw {
    /// Tests: `-maximum(u, 2^-33)` for each uint32 `bits` value (`cbv2_neg_uniform`).
    static func negUniformForTesting(bits: MLXArray) -> MLXArray {
        negUniformKernel(
            [bits.asType(.uint32)], template: [], grid: (bits.size, 1, 1),
            threadGroup: (min(256, bits.size), 1, 1), outputShapes: [bits.shape],
            outputDTypes: [.float32])[0]
    }

    /// Tests: `-maximum(u, 2^-33)` at every index of a `[1, vocab]` draw keyed
    /// by `key` (`cbv2_bits` then `cbv2_neg_uniform`).
    static func keyedNegUniformForTesting(key: (UInt32, UInt32), vocab: Int) -> MLXArray {
        keyedNegUniformKernel(
            [MLXArray([key.0, key.1]), MLXArray([Int32(vocab)])], template: [],
            grid: (vocab, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[1, vocab]],
            outputDTypes: [.float32])[0]
    }

    private static let negUniformKernel = MLXFast.metalKernel(
        name: "cbv2_topk_first_draw_neg_uniform_test", inputNames: ["bits"], outputNames: ["t"],
        source: """
            const uint i = thread_position_in_grid.x;
            t[i] = cbv2_neg_uniform(bits[i]);
            """,
        header: header, ensureRowContiguous: true)

    private static let keyedNegUniformKernel = MLXFast.metalKernel(
        name: "cbv2_topk_first_draw_keyed_neg_uniform_test", inputNames: ["key", "dims"],
        outputNames: ["t"],
        source: """
            const uint v = thread_position_in_grid.x;
            const uint V = uint(dims[0]);
            if (v < V) {
              t[v] = cbv2_neg_uniform(cbv2_bits(uint2(key[0], key[1]), v, V));
            }
            """,
        header: header, ensureRowContiguous: true)
}

/// MLX's softmax picks the looped kernel above this axis size
/// (`SOFTMAX_LOOPED_LIMIT`, softmax.cpp); the draw replays that kernel only.
enum MLXLMTopKFirstDrawLimits {
    static let softmaxLoopedLimit = 4_096
}
