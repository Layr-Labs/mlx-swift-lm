// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Short, single-request deferred GDN windows. Keep the existing five outputs
// and 32 SIMD groups per head. Each group owns four adjacent value rows, so the
// conv, tape, threadgroup exchange and norm can all move four BF16s at once.
// The key lanes, recurrence order and precision boundaries are unchanged.

import Foundation
import MLXLMCommon

enum Qwen4ExpGDNPackedWindow {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PACKED_WINDOW"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// The FP32 state rows load after the conv, gate and norm producers
    /// instead of first: the same loads and values, later in the program.
    /// Loading them first made the producers' own small reads wait behind
    /// 64 KB a head. Bench (us a launch, with the 2 MB warm beside it):
    /// S = 2 / 3 / 4 12.95 / 13.99 / 14.86 -> 12.24 / 12.92 / 13.58, all
    /// five outputs equal on 80 banks. The load-time packed check
    /// (`Qwen4ExpGDNDeferred.preferPacked`) still compares it with the stock
    /// step bit for bit. Kill: `DARKBLOOM_QWEN4_GDN_STATE_LATE=0`.
    static let stateLate: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_STATE_LATE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let stateLoad = """
        float state_rows[RPS][n_per_t];
        for (int r = 0; r < RPS; ++r) {
          const uint dv_row = sg * RPS + uint(r);
          \(Qwen4ExpGDNFusedStep.vecStateLoad)
        }

        """

    static func covers(hk: Int, hv: Int, rps: Int) -> Bool {
        hk == 16 && hv == 32 && rps == 4
    }

    static let carryEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PACKED_PREFIX"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    // Only prepend if *every* possible strict keep fits the existing chain.
    // Otherwise an overflow must still fold just the new window from its SSM.
    static func canCarry(steps: Int, previous: Int) -> Bool {
        carryEnabled && (2 ... 4).contains(steps) && previous > 0
            && previous <= Qwen4ExpGDNDeferred.maxFusedReplayKeep - (steps - 1)
    }

    static let header = Qwen4ExpGDNFusedStep.header + "\n"
        + (Qwen4ExpLaneSums.on("gdn") ? Qwen4ExpLaneSums.header : "") + """
        template <typename U>
        inline metal::vec<U, 4> qwen4_gdn_read4(const device U* p, int64_t stride) {
          if (stride == 1 && (reinterpret_cast<ulong>(p) & 7ul) == 0) {
            return *(const device metal::vec<U, 4>*)p;
          }
          metal::vec<U, 4> v;
          for (int i = 0; i < 4; ++i) v[i] = p[i * stride];
          return v;
        }
        """

    /// `source` (with or without a replayed prefix) with each position's
    /// four `kv_mem` sums and four output sums taken by `Qwen4ExpLaneSums`:
    /// every lane still receives all four `kv_mem` sums, and lane r < 4
    /// stores output row r (lane 0 stored all four). The same bits. The
    /// packed launch is compared with the stock step at load
    /// (`Qwen4ExpGDNDeferred.preferPacked`). Unchanged where a pattern is
    /// not found once per position loop.
    static func laneSummed(_ source: String) -> String {
        guard Qwen4ExpLaneSums.on("gdn") else { return source }
        let loops = source.components(separatedBy: "float kv_mem[RPS];").count - 1
        guard loops >= 1,
            let output = Qwen4ExpLaneSums.replacingMatches(
                source,
                #"V result;\s*for \(int r = 0; r < RPS; \+\+r\) \{\s*result\[r\] = static_cast<T>\(simd_sum\(out\[r\]\)\);\s*\}\s*if \(lane == 0\) ty\[s \* NSG \+ sg\] = result;"#,
                """
                {
                  const float mine = qwen4_lane_sum<4>(out, lane);
                  if (lane < 4u) {
                    reinterpret_cast<threadgroup T*>(ty)[(s * NSG + sg) * 4 + lane] = static_cast<T>(mine);
                  }
                }
                """, count: 1),
            let sums = Qwen4ExpLaneSums.replacingMatches(
                output,
                #"for \(int r = 0; r < RPS; \+\+r\) \{\s*kv_mem\[r\] = simd_sum\(kv_mem\[r\]\);\s*\}"#,
                "qwen4_all_sum4(kv_mem, lane);", count: loops)
        else {
            Qwen4ExpLaneSums.report("packed GDN window (\(loops) loops)", applied: false)
            return source
        }
        Qwen4ExpLaneSums.report("packed GDN window (\(loops) loops)", applied: true)
        return sums
    }

    private static let copyPrefix = """
        // The first 3*S SIMD groups produce the new window. The next
        // 3*PREV_KEEP groups copy only the accepted slots of the old tape.
        // canCarry bounds S + PREV_KEEP by the replay limit plus one.
        static_assert(3 * (\(Qwen4ExpGDNDeferred.maxFusedReplayKeep) + 1) <= 31 - S, "disjoint producers");
        if (sg >= 3 * uint(S) && sg < 3 * uint(S + PREV_KEEP)) {
          const uint offset = ((sg - 3 * S) * HV + hv) * D + 4 * lane;
          *(device V*)(tape + offset) = qwen4_gdn_read4(prev_tape + offset, 1);
        }
        if (sg == NSG - 1 && lane < uint(PREV_KEEP)) {
          const uint offset = (lane * HV + hv) * 2;
          tape_gb[offset] = prev_gb[offset];
          tape_gb[offset + 1] = prev_gb[offset + 1];
        }
        // The current window starts just after the accepted prefix.
        tape += PREV_KEEP * 3 * HV * D;
        tape_gb += PREV_KEEP * HV * 2;
        """

    /// The eight positions of two four-row windows in one launch: only
    /// `state_final` (after step 8) is written to DRAM; the seam state after
    /// step 4 is reconstructed lazily via `fold(keep: 4)` only when window B
    /// is dropped (~60 MiB/round DRAM write savings).
    static func pairSource() -> String? {
        let text = source(carry: false)
        let old = "S >= 2 && S <= 4"
        guard text.components(separatedBy: old).count == 2 else { return nil }
        let base = laneSummed(text.replacingOccurrences(of: old, with: "S == 8"))
        guard Qwen4ExpWave6Gates.pair8SDPA else { return base }
        let store = "*(device V*)(y + (norm_s * HV + hv) * D + 4 * lane) = result;"
        guard text.components(separatedBy: store).count == 2 else { return nil }
        let withSums = text
            .replacingOccurrences(of: old, with: "S == 8")
            .replacingOccurrences(
                of: store,
                with: """
                    *(device V*)(y + (norm_s * HV + hv) * D + 4 * lane) = result;
                    float s0 = 0.0f;
                    for (int i = 0; i < 4; ++i) s0 += static_cast<float>(result[i]);
                    const float v0 = simd_shuffle_down(static_cast<float>(result[0]), 1);
                    const float v1 = simd_shuffle_down(static_cast<float>(result[1]), 1);
                    const float v2 = simd_shuffle_down(static_cast<float>(result[2]), 1);
                    const float v3 = simd_shuffle_down(static_cast<float>(result[3]), 1);
                    if ((lane & 1u) == 0u) {
                      s0 = (((s0 + v0) + v1) + v2) + v3;
                      y_sums[(norm_s * HV + hv) * (D / 8) + (lane >> 1u)] = s0;
                    }
                    """)
        return laneSummed(withSums)
    }

    static func source(carry: Bool) -> String {
        """
        static_assert(HK == 16 && HV == 32 && C == 8192 && RPS == 4 && S >= 2 && S <= 4, "packed window");
        constexpr int D = 128;
        constexpr int n_per_t = 4;
        constexpr uint NSG = 32;
        using V = metal::vec<T, 4>;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint hv = threadgroup_position_in_grid.z;
        const uint hk = hv / uint(HV / HK);
        const uint bb = 0;
        const uint dk_idx = lane;
        alignas(16) threadgroup V tq[S * NSG];
        alignas(16) threadgroup V tk[S * NSG];
        alignas(16) threadgroup V tv[S * NSG];
        alignas(16) threadgroup V ty[S * NSG];
        alignas(16) threadgroup float tg_g[S];
        alignas(16) threadgroup float tg_beta[S];

        \(stateLate ? "" : stateLoad)// Separate SIMD groups for the conv, gates and norm inputs. The last
        // S groups before the decay group can compute z's sigmoid up front.
        const uint norm_s = sg - (NSG - 1 - S);
        V w_pre;
        float gate[4];
        if (norm_s < uint(S)) {
          const V z = qwen4_gdn_read4(zg + norm_s * zg_strides[1] + hv * zg_strides[2]
              + 4 * lane * zg_strides[3], zg_strides[3]);
          w_pre = qwen4_gdn_read4(nw + 4 * lane * nw_strides[0], nw_strides[0]);
          for (int i = 0; i < 4; ++i) {
            gate[i] = Qwen4StepSigmoid()(static_cast<float>(z[i]));
          }
        }
        \(carry ? copyPrefix + "\n" : "")if (sg < 3 * uint(S)) {
          const int s = int(sg / 3);
          const uint which = sg % 3;
          const uint channel = (which == 0 ? hk : (which == 1 ? HK + hk : 2 * HK + hv))
              * D + 4 * lane;
          const bool write_conv = which == 2 || (hv % uint(HV / HK)) == 0;
          V rows[4];
          for (int tap = 0; tap < 4; ++tap) {
            const int j = s + tap;
            rows[tap] = j < 3
                ? qwen4_gdn_read4(st + j * st_strides[1] + channel * st_strides[2], st_strides[2])
                : qwen4_gdn_read4(qkv + (j - 3) * qkv_strides[1] + channel * qkv_strides[2],
                                  qkv_strides[2]);
            // Taps 1, 2 and 3 are exactly the next conv state.
            if (write_conv && tap != 0) {
              *(device V*)(conv_stack + (s * 3 + tap - 1) * C + channel) = rows[tap];
            }
          }
          V x;
          for (int i = 0; i < 4; ++i) {
            const V w = qwen4_gdn_read4(cw + (channel + uint(i)) * cw_strides[0], cw_strides[1]);
            float acc = 0.0;
            for (int tap = 0; tap < 4; ++tap) {
              acc += static_cast<float>(rows[tap][i]) * w[tap];
            }
            const T conv = static_cast<T>(acc);
            const T sig = Qwen4StepConvSigmoid()(conv);
            x[i] = conv * sig;
          }
          if (which != 2) {
            T total = static_cast<T>(0);
            for (int i = 0; i < 4; ++i) {
              const T squared = x[i] * x[i];
              total = squared + total;
            }
            total = static_cast<T>(simd_sum(static_cast<float>(total)));
            total = static_cast<T>(0) + total;
            const T shifted = total + static_cast<T>(1e-6f);
            const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
            const T scale = qs[0];
            for (int i = 0; i < 4; ++i) {
              T yv = x[i] * inv;
              if (which == 0) yv = yv * scale;
              x[i] = yv;
            }
          }
          const uint idx = s * NSG + lane;
          if (which == 0) tq[idx] = x;
          else if (which == 1) tk[idx] = x;
          else tv[idx] = x;
          // Write the tape from its producer, without a post-barrier copy.
          *(device V*)(tape + (sg * HV + hv) * D + 4 * lane) = x;
        }
        if (sg == NSG - 1 && lane < uint(S)) {
          const uint s = lane;
          const T av = ga[s * ga_strides[1] + hv * ga_strides[2]];
          const T bv = gb[s * gb_strides[1] + hv * gb_strides[2]];
          const T sum = av + dtb[hv * dtb_strides[0]];
          const T sp = Qwen4StepLogAddExp()(sum, static_cast<T>(0));
          const float decay = -metal::precise::exp(static_cast<float>(alog[hv * alog_strides[0]]));
          const float scaled = decay * static_cast<float>(sp);
          const float g = metal::precise::exp(scaled);
          const float beta = static_cast<float>(Qwen4StepSigmoid()(bv));
          tg_g[s] = g;
          tg_beta[s] = beta;
          tape_gb[(s * HV + hv) * 2] = g;
          tape_gb[(s * HV + hv) * 2 + 1] = beta;
        }

        // A pending prefix uses only the incoming state and the previous
        // tape. It can start before the new window's producers rendezvous.
        \(stateLate ? stateLoad : "")float state[RPS][n_per_t];
        for (int r = 0; r < RPS; ++r) {
          for (int i = 0; i < n_per_t; ++i) state[r][i] = state_rows[r][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // inputs ready
        for (int s = 0; s < S; ++s) {
          const float g_v = tg_g[s];
          const float beta_v = tg_beta[s];
          const V k_vec = tk[s * NSG + lane];
          const V q_vec = tq[s * NSG + lane];
          const V v_vec = tv[s * NSG + sg];
          float kv_mem[RPS];
          for (int r = 0; r < RPS; ++r) {
            kv_mem[r] = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              float kv_compensation = 0.0f;
              for (int i = 0; i < n_per_t; ++i) {
                state[r][i] = state[r][i] * g_v;
                auto product = state[r][i] * k_vec[i];
                auto corrected = product - kv_compensation;
                auto next_sum = kv_mem[r] + corrected;
                kv_compensation = (next_sum - kv_mem[r]) - corrected;
                kv_mem[r] = next_sum;
              }
            }
          }
          for (int r = 0; r < RPS; ++r) {
            kv_mem[r] = simd_sum(kv_mem[r]);
          }
          float out[RPS];
          for (int r = 0; r < RPS; ++r) {
            auto delta = (v_vec[r] - kv_mem[r]) * beta_v;
            out[r] = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
              state[r][i] = state[r][i] + k_vec[i] * delta;
              out[r] += state[r][i] * q_vec[i];
            }
          }
          V result;
          for (int r = 0; r < RPS; ++r) {
            result[r] = static_cast<T>(simd_sum(out[r]));
          }
          if (lane == 0) ty[s * NSG + sg] = result;
        }
        for (int r = 0; r < RPS; ++r) {
          const uint dv_idx = sg * RPS + uint(r);
          device float* o_state = state_final + (hv * D + dv_idx) * D;
          \(Qwen4ExpGDNFusedStep.vecStateStore)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (norm_s < uint(S)) {
          const V vals = ty[norm_s * NSG + lane];
          float thread_x[4];
          float acc = 0;
          for (int i = 0; i < 4; ++i) {
            thread_x[i] = vals[i];
            acc += thread_x[i] * thread_x[i];
          }
          acc = simd_sum(acc);
          acc = simd_sum(lane == 0 ? acc : 0.0f);
          const float inv_mean = metal::precise::rsqrt(acc / D + eps[0]);
          V result;
          for (int i = 0; i < 4; ++i) {
            const T normed = w_pre[i] * static_cast<T>(thread_x[i] * inv_mean);
            result[i] = static_cast<T>(gate[i] * static_cast<float>(normed));
          }
          *(device V*)(y + (norm_s * HV + hv) * D + 4 * lane) = result;
        }
        \(KernelScratch.clear("tq tk tv ty tg_g tg_beta"))
        """
    }
}
