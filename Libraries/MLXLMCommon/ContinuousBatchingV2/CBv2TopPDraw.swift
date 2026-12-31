// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXFast

/// The token of each row that stage (4)'s full sort and the masked draw give
/// today (`LogitsPipelineV2.applyFullSort` + `SamplerV2.sample`) for rows with
/// top-p and neither top-k nor min-p, without the sort.
///
/// Top-p keeps a token when what ranks before it (value down, then token up)
/// holds at most `p` of the row's mass, and the draw is the largest
/// `probability / noise` among the kept. So the largest ratio is taken first
/// and only its token is checked: one sum over the row says what ranks before
/// it. A token outside top-p ends the row there and the next round draws among
/// those before it. Noise is made only down to the first of eight depths below
/// the row's maximum that surely holds more than `p`.
///
/// Today's kept set depends on how its sums round. The check decides only where
/// that can't matter: the mass before the token is farther from `p` than
/// `MASS_MARGIN` (2^-12 = 2.4e-4), and no other ratio is within `RATIO_MARGIN`
/// (2^-15 = 3e-5) of the largest. Both sides add the same floats
/// `fast::exp(value - maximum)`, all of them positive, so a sum is off by at most
/// 2^-24 of itself for each rounding on a value's way into it. Today:
/// `softmax_looped`'s sum 385 (64 blocks of a product and four additions, twice a
/// product and a sum over 32, the reciprocal), `contiguous_scan` 257 (three
/// additions in each of 64 blocks, 65 inside one), 3 for the product and the
/// difference. Here: 326 for the row's sum, 318 for the mass before, 2 for the
/// comparison. 1,291 in all, 7.7e-5. `softmax_looped` also reaches a value's
/// exponential in up to three factors; by Metal's stated error of `fast::exp`
/// (3 + |2x| units) that is off by at most (12 + 4.5 d) units at depth d, and the
/// mean depth of a row's mass is at most ln(262,144) = 12.5: 0.8e-5. Together
/// 8.5e-5, about a third of the margin. The ratios differ by a few units in the
/// last place of a product, a quotient and MLX's log1p, under 3e-6. That holds
/// only where the GPU's log is exact near 1 (`noiseFits`).
///
/// Otherwise (about 1 draw in 2,000) the same launch replays today's
/// operations statement for statement: the order as a bitonic sort of
/// `(value, token)` pairs, MLX's `softmax_looped` and `contiguous_scan` over it,
/// the kept mask, `softmax_looped` over the masked row; and every token near the
/// largest ratio goes to MLX's own log1p and argmax comparator
/// (`CBv2TopKFirstDraw.pick`). So no step has to be drawn again.
public enum CBv2TopPDraw {
    /// `DARKBLOOM_CBV2_TOPP_DRAW=1`; off unless it is exactly `1`.
    public static let environmentKey = "DARKBLOOM_CBV2_TOPP_DRAW"
    static let enabledInProcess =
        ProcessInfo.processInfo.environment[environmentKey] == "1"
    /// Tests only (nil: the process's setting).
    @TaskLocal static var override: Bool?
    /// Tests only: every row takes the replay.
    @TaskLocal static var replayForTesting = false

    static var requested: Bool { override ?? enabledInProcess }

    /// `DARKBLOOM_CBV2_TOPP_VERIFY=1`: the same draw for MTP verification's windows; off unless
    /// it is exactly `1`.
    public static let verifyEnvironmentKey = "DARKBLOOM_CBV2_TOPP_VERIFY"
    static let verifyRequested =
        ProcessInfo.processInfo.environment[verifyEnvironmentKey] == "1"

    /// The one width covered: 64 whole blocks of `softmax_looped` and
    /// `contiguous_scan`, and a power of two for the replay's sort.
    static let vocabulary = 262_144
    static let threads = 1_024
    static let slots = 16

    static func covers(_ x: MLXArray) -> Bool {
        x.ndim == 2 && x.dtype == .float32 && x.dim(0) >= 1 && x.dim(1) == vocabulary
            && Device.defaultDevice().deviceType == .gpu
    }

    /// The tokens `[rows]` (int32), and per row -1 where the replay decided.
    /// `x [rows, vocabulary]` float32 is stage (4)'s input; `topP [rows, 1]`
    /// (2: keeps everything); `greedy [rows]` rows take the row's argmax;
    /// `keys [rows, 2]` are the rows' `MLXRandom.key` words.
    static func draw(x: MLXArray, topP: MLXArray, greedy: MLXArray?, keys: MLXArray)
        -> (tokens: MLXArray, route: MLXArray)
    {
        let rows = x.dim(0)
        let modes = greedy?.reshaped([rows]).asType(.int32) ?? MLXArray.zeros([rows], dtype: .int32)
        let out = kernel(
            [x, topP.reshaped([rows]), keys, modes, MLXArray(Int32(replayForTesting ? 1 : 0))],
            template: [], grid: (threads, 1, rows), threadGroup: (threads, 1, 1),
            outputShapes: [
                [rows, slots], [rows, slots], [rows, slots], [rows], [rows, vocabulary, 2],
                [rows, vocabulary],
            ],
            outputDTypes: [.int32, .float32, .float32, .int32, .uint32, .uint8])
        let tokens = CBv2TopKFirstDraw.pick(
            .init(indices: out[0], t: out[1], probabilities: out[2], special: out[3]))
        return (tokens, out[3])
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var checked: Bool?

    /// Whether MLX's log1p is as exact on this GPU as `RATIO_MARGIN` needs. The winners of a flat
    /// row have noise near 1e-6, where log1p takes the log of a number just below 1, and not every
    /// GPU's log keeps its digits there: on a virtual one it changed the order of two tokens whose
    /// ratios are 0.8% apart. The full sort draws with that log, so this draw can't follow it.
    static let noiseFits: Bool = {
        let t = (0 ..< 4_096).map { -Float(exp2(-33 + 33 * Double($0) / 4_096)) }
        let got = try? withError { error -> [Float] in
            let y = log1p(MLXArray(t))
            try error.check()
            try checkedEval([y])
            return y.asArray(Float.self)
        }
        guard let got else { return false }
        return zip(t, got).allSatisfy {
            abs(Double($1) / Foundation.log1p(Double($0)) - 1) <= 0x1p-17
        }
    }()

    /// Whether the launch gave today's tokens (once per process; call it at
    /// load). A failure keeps the full sort, as does a GPU without `noiseFits`.
    static func verified() -> Bool {
        if let known = lock.withLock({ checked }) { return known }
        let start = DispatchTime.now().uptimeNanoseconds
        let ok = noiseFits && ((try? withError { try selfCheck($0) }) ?? false)
        let ms = (DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
        lock.withLock { checked = ok }
        let result = ok ? "passed" : "FAILED, the full sort stays"
        FileHandle.standardError.write(
            Data("[cbv2-topp-draw] load-time check \(result), \(ms) ms\n".utf8))
        return ok
    }

    /// Rows as a model, a penalty or a grammar leaves them.
    static func probes(seed: UInt64) -> MLXArray {
        let n = vocabulary
        func normal(_ i: UInt64, _ scale: Float) -> MLXArray {
            (MLXRandom.normal([1, n], key: MLXRandom.key(seed + i)) * scale)
                .asType(.bfloat16).asType(.float32)
        }
        func some(_ i: UInt64, _ count: Int) -> MLXArray {
            MLXRandom.uniform(
                low: Float(0), high: Float(1), [1, n], key: MLXRandom.key(seed + 50 + i))
                .< MLXArray(Float(count) / Float(n))
        }
        let low = MLXArray(-Float.infinity)
        let place = MLXArray(0 ..< Int32(n)).reshaped([1, n])
        return concatenated(
            [
                which(some(0, 30), normal(0, 3) + 12, normal(1, 2) - 4) / Float(0.75),
                which(some(1, 2_000), normal(2, 2) + 8, normal(3, 2) - 4) / Float(0.75),
                normal(4, 2) / Float(0.75),
                normal(5, 0.05),
                MLXArray.zeros([1, n], dtype: .float32),
                which(place % 7_919 .== 5, MLXArray(Float(9)), normal(6, 2)),
                which(some(2, 40), normal(7, 3), low),
                which(place .== 777, MLXArray(Float(1)), low),
                broadcast(low, to: [1, n]),
                which(place .== 5_000, MLXArray(Float.nan), normal(8, 2)),
                which(place .== 600, MLXArray(Float.infinity), normal(9, 2)),
                normal(10, 30),
            ], axis: 0)
    }

    private static func selfCheck(_ error: ErrorBox) throws -> Bool {
        let x = probes(seed: 8_800)
        let rows = x.dim(0)
        let greedy = MLXArray((0 ..< rows).map { $0 == 2 })
        for (round, p) in [Float(0.95), 0.5].enumerated() {
            let topP = MLXArray([Float](repeating: p, count: rows)).reshaped([rows, 1])
            let seeds = (0 ..< rows).map { UInt64(1 + $0 + 100 * round) << UInt64(3 * round) }
            let want = today(x, topP: topP, greedy: greedy, seeds: seeds)
            let words = seeds.flatMap { seed -> [UInt32] in
                let (a, b) = CBv2TopKFirstDraw.keyWords(seed)
                return [a, b]
            }
            let keys = MLXArray(words).reshaped([rows, 2])
            let got = $replayForTesting.withValue(round == 1) {
                draw(x: x, topP: topP, greedy: greedy, keys: keys).tokens
            }
            let same = all(got .== want)
            try error.check()
            try checkedEval([same])
            guard same.item(Bool.self) else { return false }
        }
        return true
    }

    /// Today's tokens, by today's functions.
    static func today(_ x: MLXArray, topP: MLXArray, greedy: MLXArray, seeds: [UInt64]) -> MLXArray
    {
        let rows = x.dim(0)
        let masked = LogitsPipelineV2.applyFullSort(
            x,
            topK: MLXArray([Int32](repeating: Int32(vocabulary), count: rows)).reshaped([rows, 1]),
            topP: topP, minP: MLXArray.zeros([rows, 1], dtype: .float32))
        let uniforms = concatenated(
            seeds.map {
                MLXRandom.uniform(
                    low: Float(0), high: Float(1), [1, vocabulary], type: Float.self,
                    key: MLXRandom.key($0))
            }, axis: 0)
        let ratio = softmax(masked, axis: -1) / SamplerV2.exponentialNoise(fromUniform: uniforms)
        return which(greedy, argMax(x, axis: -1), argMax(ratio, axis: -1)).asType(.int32)
    }

    static let header = """
        // The largest value and the sum of a threadgroup of 1,024.
        inline float topp_max(float v, threadgroup float* shared, uint lane, uint group) {
          v = simd_max(v);
          if (lane == 0) {
            shared[group] = v;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          v = simd_max(shared[lane]);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          return v;
        }
        inline float topp_sum(float v, threadgroup float* shared, uint lane, uint group) {
          v = simd_sum(v);
          if (lane == 0) {
            shared[group] = v;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          v = simd_sum(shared[lane]);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          return v;
        }
        // The best of a simdgroup, and the best of all others.
        inline void topp_best(thread float& best, thread float& second, thread uint& token) {
          const float top = simd_max(best);
          const uint owner = simd_min(best == top ? token : 0xFFFFFFFFu);
          second = simd_max(best == top && token == owner ? second : best);
          best = top;
          token = owner;
        }
        // Exp(1) noise from `cbv2_neg_uniform`, as MLX's log1p builds it.
        inline float topp_noise(float t) {
          const float a = 1.0f + t;
          const float n = a == 1.0f ? -t : -t * (metal::precise::log(a) / (a - 1.0f));
          return metal::max(n, 0x1p-33f);
        }
        // Ascending keys for descending values; both zeros are equal.
        inline uint topp_key(float v) {
          const uint bits = as_type<uint>(v == 0.0f ? 0.0f : v);
          return (bits & 0x80000000u) != 0u ? bits : ~(bits | 0x80000000u);
        }
        // MLX's softmax_looped: one block of a thread, and the end over all threads.
        inline void topp_softmax_block(thread float (&vals)[4], thread float& prevmax, thread float& maxval, thread float& normalizer) {
          prevmax = maxval;
          for (int i = 0; i < 4; i++) {
            maxval = (maxval < vals[i]) ? vals[i] : maxval;
          }
          normalizer *= metal::fast::exp(prevmax - maxval);
          for (int i = 0; i < 4; i++) {
            normalizer += metal::fast::exp(vals[i] - maxval);
          }
        }
        inline void topp_softmax_end(thread float& prevmax, thread float& maxval, thread float& normalizer, threadgroup float* local_max, threadgroup float* local_normalizer, uint lane, uint group) {
          prevmax = maxval;
          maxval = simd_max(maxval);
          normalizer *= metal::fast::exp(prevmax - maxval);
          normalizer = simd_sum(normalizer);
          prevmax = maxval;
          if (lane == 0) {
            local_max[group] = maxval;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          maxval = simd_max(local_max[lane]);
          normalizer *= metal::fast::exp(prevmax - maxval);
          if (lane == 0) {
            local_normalizer[group] = normalizer;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          normalizer = simd_sum(local_normalizer[lane]);
          normalizer = 1 / normalizer;
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """ + "\n"

    static let source = """
        constexpr uint L = 1024;
        constexpr uint N = 4;
        constexpr uint SLOTS = 16;
        constexpr uint DEPTHS = 8;
        constexpr uint EMPTY = 0xFFFFFFFFu;
        // Both margins are above what the roundings can add up to.
        constexpr float MASS_MARGIN = 0x1p-12f;
        constexpr float RATIO_MARGIN = 0x1p-15f;
        constexpr float LOW = -metal::numeric_limits<float>::infinity();
        alignas(16) threadgroup float shared_a[32];
        alignas(16) threadgroup float shared_b[32];
        alignas(16) threadgroup uint shared_i[32];
        alignas(16) threadgroup atomic_uint listed[4];
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.z;
        const uint V = uint(x_shape[1]);
        const device float* in = x + size_t(row) * size_t(V);
        device int* out_i = idx + size_t(row) * SLOTS;
        device float* out_t = t + size_t(row) * SLOTS;
        device float* out_p = p + size_t(row) * SLOTS;
        for (uint s = tid; s < SLOTS; s += L) {
          out_i[s] = 0;
          out_t[s] = -0.5f;
          out_p[s] = 0.0f;
        }
        if (tid == 0) {
          atomic_store_explicit(&listed[0], 0u, memory_order_relaxed);
        }
        int answer = 0;
        if (modes[row] != 0) {
          // A greedy row: MLX's argmax over the whole row.
          float bv = LOW;
          uint bi = EMPTY;
          for (uint v = tid; v < V; v += L) {
            if (cbv2_draw_takes(bv, bi, in[v], v)) {
              bv = in[v];
              bi = v;
            }
          }
          cbv2_draw_simd(bv, bi);
          if (lane == 0) {
            shared_a[group] = bv;
            shared_i[group] = bi;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          bv = shared_a[lane];
          bi = shared_i[lane];
          cbv2_draw_simd(bv, bi);
          answer = simd_broadcast_first(bi == EMPTY ? 0 : int(bi));
        } else {
          const float limit = top_p[row];
          const uint2 key = uint2(keys[2 * row], keys[2 * row + 1]);
          // 1. The highest value.
          float top = -metal::numeric_limits<float>::max();
          for (uint at = tid * N; at < V; at += L * N) {
            for (uint i = at; i < at + N; ++i) {
              top = top < in[i] ? in[i] : top;
            }
          }
          top = topp_max(top, shared_a, lane, group);
          // 2. The sum of exp(value - top) down to eight depths, and the first depth
          //    that surely holds more than top_p: what lies deeper is never kept.
          const float depths[DEPTHS] = {1.0f, 2.0f, 3.0f, 4.5f, 6.0f, 8.0f, 11.0f, metal::numeric_limits<float>::infinity()};
          float part[DEPTHS] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (uint at = tid * N; at < V; at += L * N) {
            for (uint i = at; i < at + N; ++i) {
              const float d = top - in[i];
              uint k = 0;
              for (uint j = 0; j < DEPTHS - 1; ++j) {
                k += uint(!(d <= depths[j]));
              }
              part[k] += metal::fast::exp(in[i] - top);
            }
          }
          float sum = 0;
          float upto[DEPTHS];
          for (uint k = 0; k < DEPTHS; ++k) {
            sum += topp_sum(part[k], shared_a, lane, group);
            upto[k] = sum;
          }
          if (!(sum > 0.0f && metal::isfinite(sum))) {
            // MLX's probabilities are then not numbers and nothing is kept: token 0.
            answer = 0;
          } else {
            float depth = depths[DEPTHS - 1];
            for (int k = int(DEPTHS) - 1; k >= 0; --k) {
              if (upto[k] > (limit + MASS_MARGIN) * sum) {
                depth = depths[k];
              }
            }
            // 3. Draw among those, then add up what ranks before the winner. A winner
            //    outside top_p ends the row there for the next round.
            float cut_v = metal::numeric_limits<float>::infinity();
            uint cut_i = 0;
            bool cut = false;
            bool replay = force != 0;
            for (uint round = 0; !replay; ++round) {
              float best = -1.0f;
              float second = -1.0f;
              uint bi = EMPTY;
              for (uint at = tid * N; at < V; at += L * N) {
                for (uint i = at; i < at + N; ++i) {
                  const float v = in[i];
                  if (top - v <= depth && (!cut || v > cut_v || (v == cut_v && i < cut_i))) {
                    const float r = metal::fast::exp(v - top) / topp_noise(cbv2_neg_uniform(cbv2_bits(key, i, V)));
                    if (r > best) {
                      second = best;
                      best = r;
                      bi = i;
                    } else if (r > second) {
                      second = r;
                    }
                  }
                }
              }
              topp_best(best, second, bi);
              if (lane == 0) {
                shared_a[group] = best;
                shared_b[group] = second;
                shared_i[group] = bi;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              best = shared_a[lane];
              second = shared_b[lane];
              bi = shared_i[lane];
              threadgroup_barrier(mem_flags::mem_threadgroup);
              topp_best(best, second, bi);
              if (bi == EMPTY || round == 16) {
                replay = true;
                break;
              }
              const float w = in[bi];
              float before = 0;
              for (uint at = tid * N; at < V; at += L * N) {
                for (uint i = at; i < at + N; ++i) {
                  const float v = in[i];
                  if (v > w || (v == w && i < bi)) {
                    before += metal::fast::exp(v - top);
                  }
                }
              }
              before = topp_sum(before, shared_a, lane, group);
              if (before == 0.0f || before <= (limit - MASS_MARGIN) * sum) {
                if (second >= best * (1.0f - RATIO_MARGIN)) {
                  replay = true;
                } else {
                  answer = int(bi);
                  break;
                }
              } else if (before > (limit + MASS_MARGIN) * sum) {
                cut = true;
                cut_v = w;
                cut_i = bi;
              } else {
                replay = true;
              }
            }
            if (replay) {
              // 4. Too close to tell: today's operations, statement for statement.
              //    MLX's order (value down, then token up) as sorted pairs.
              device uint2* pairs = (device uint2*)scratch + size_t(row) * size_t(V);
              device uchar* kept = keep + size_t(row) * size_t(V);
              for (uint i = tid; i < V; i += L) {
                pairs[i] = uint2(topp_key(in[i]), i);
                kept[i] = 0;
              }
              threadgroup_barrier(mem_flags::mem_device);
              for (uint k = 2; k <= V; k *= 2) {
                for (uint j = k / 2; j > 0; j /= 2) {
                  for (uint q = tid; q < V / 2; q += L) {
                    const uint a = ((q & ~(j - 1)) << 1) | (q & (j - 1));
                    const uint b = a + j;
                    const uint2 pa = pairs[a];
                    const uint2 pb = pairs[b];
                    const bool above = pa.x > pb.x || (pa.x == pb.x && pa.y > pb.y);
                    if (above == ((a & k) == 0)) {
                      pairs[a] = pb;
                      pairs[b] = pa;
                    }
                  }
                  threadgroup_barrier(mem_flags::mem_device);
                }
              }
              // softmax_looped over the sorted row.
              float prevmax;
              float maxval = -metal::numeric_limits<float>::max();
              float normalizer = 0;
              for (uint at = tid * N; at < V; at += L * N) {
                float vals[N];
                for (uint i = 0; i < N; ++i) {
                  vals[i] = in[pairs[at + i].y];
                }
                topp_softmax_block(vals, prevmax, maxval, normalizer);
              }
              topp_softmax_end(prevmax, maxval, normalizer, shared_a, shared_b, lane, group);
              // contiguous_scan over its probabilities, and the kept words.
              float prefix = 0;
              for (uint at = tid * N; at < V; at += L * N) {
                float probs[N];
                float values[N];
                for (uint i = 0; i < N; ++i) {
                  probs[i] = metal::fast::exp(in[pairs[at + i].y] - maxval) * normalizer;
                  values[i] = probs[i];
                }
                for (uint i = 1; i < N; ++i) {
                  values[i] = values[i] + values[i - 1];
                }
                const float prev_thread = simd_prefix_exclusive_sum(values[N - 1]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 31) {
                  shared_a[group] = prev_thread + values[N - 1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (group == 0) {
                  shared_a[lane] = simd_prefix_exclusive_sum(shared_a[lane]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = 0; i < N; ++i) {
                  values[i] = values[i] + prefix;
                  values[i] = values[i] + shared_a[group];
                  values[i] = values[i] + prev_thread;
                  if (values[i] - probs[i] <= limit) {
                    kept[pairs[at + i].y] = 1;
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == L - 1) {
                  shared_a[0] = values[N - 1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix = shared_a[0];
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
              threadgroup_barrier(mem_flags::mem_device);
              // softmax_looped over the kept words in token order.
              maxval = -metal::numeric_limits<float>::max();
              normalizer = 0;
              float best = -1.0f;
              for (uint at = tid * N; at < V; at += L * N) {
                float vals[N];
                for (uint i = 0; i < N; ++i) {
                  vals[i] = kept[at + i] != 0 ? in[at + i] : LOW;
                  if (kept[at + i] != 0) {
                    best = metal::max(best, metal::fast::exp(vals[i] - top) / topp_noise(cbv2_neg_uniform(cbv2_bits(key, at + i, V))));
                  }
                }
                topp_softmax_block(vals, prevmax, maxval, normalizer);
              }
              topp_softmax_end(prevmax, maxval, normalizer, shared_a, shared_b, lane, group);
              best = topp_max(best, shared_a, lane, group);
              // Every word near the best goes to MLX's own logarithm.
              for (uint i = tid; i < V; i += L) {
                if (kept[i] != 0) {
                  const float u = cbv2_neg_uniform(cbv2_bits(key, i, V));
                  const float e = metal::fast::exp(in[i] - maxval);
                  if (e / topp_noise(u) >= best * (1.0f - RATIO_MARGIN)) {
                    const uint slot = atomic_fetch_add_explicit(&listed[0], 1u, memory_order_relaxed);
                    if (slot < SLOTS) {
                      out_i[slot] = int(i);
                      out_t[slot] = u;
                      out_p[slot] = e * normalizer;
                    }
                  }
                }
              }
              answer = -1;
            }
          }
        }
        if (tid == 0) {
          special[row] = answer;
        }
        threadgroup_clear(tid, L, shared_a, shared_b, shared_i, listed);
        """

    private static let kernel = MLXFast.metalKernel(
        name: "cbv2_topp_draw",
        inputNames: ["x", "top_p", "keys", "modes", "force"],
        outputNames: ["idx", "t", "p", "special", "scratch", "keep"],
        source: source,
        header: ThreadgroupScratch.metalSource + CBv2TopKFirstDraw.header + "\n" + header,
        ensureRowContiguous: true)
}
