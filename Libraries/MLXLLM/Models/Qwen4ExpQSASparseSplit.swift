// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Qwen4 A3B (GQA 8) sparse attention for prefill query tiles with both
// simdgroups on the real rows.

import Foundation
import MLX
import MLXLMCommon

/// The GQA 8 prefill tiles of the Steel sparse-GQA kernel
/// (`qwen4SparseGQASteelKeyMajorSource`) with the work split over its two
/// simdgroups. The Steel kernel stages the group's 8 query heads as the rows
/// of a 16-row tile, so its second simdgroup only multiplies padding rows.
/// Here, for every tile of 64 selected keys, simdgroup g computes the score
/// fragments of keys 32g ..< 32g + 32 (each fragment the Steel kernel's chain
/// of 32 multiply-accumulates over the dimensions, in order), the two halves
/// meet in threadgroup memory, and both simdgroups run the Steel online
/// softmax on the whole 8 x 64 tile (the same fragment layout, the same
/// reductions); then simdgroup g accumulates output dimensions
/// 128g ..< 128g + 128 (each fragment the Steel chain over the tile's 8 key
/// fragments, in order). Every score, softmax value and output element is the
/// same computation in the same order, so the output is the same bits.
/// Q and V fragments are read straight from the arrays; K is staged per
/// simdgroup in 64-dimension chunks, the next chunk loaded into registers
/// while the current one multiplies (on M5 Ultra 21-25 % faster than the
/// Steel kernel on real selections at 4K-256K keys).
/// Kill: DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT=0.
enum Qwen4ExpQSASparseSplit {
    static let envFlag = "DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT"
    /// Tests and A/B: `direct` reads K straight instead of staging it.
    static let keyModeEnvFlag = "DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_K"

    static var isEnabled: Bool {
        !["0", "false", "off", "no"].contains(
            Qwen4ExpEnvironment.snapshot[envFlag]?.trimmingCharacters(
                in: .whitespacesAndNewlines
            ).lowercased() ?? "")
    }

    /// 0: K staged per simdgroup (default); 1: K read straight.
    static var keyMode: Int {
        Qwen4ExpEnvironment.snapshot[keyModeEnvFlag]?.lowercased() == "direct" ? 1 : 0
    }

    /// Inputs `[queries, keys, values, blocks, offset]` as the Steel kernel
    /// takes them (blocks `[1, 1, qL, 512]` uint32, offset `[qOffset]`); nil
    /// where off. Every array is read through its strides.
    static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, blocks: MLXArray, offset: MLXArray
    ) -> MLXArray? {
        guard isEnabled, queries.ndim == 4, queries.dim(1) == 16,
            keys.ndim == 4, values.ndim == 4, keys.dim(1) == 2, values.dim(1) == 2,
            queries.dim(3) == 256, keys.dim(3) == 256, values.dim(3) == 256,
            queries.dtype == keys.dtype, keys.dtype == values.dtype,
            [.bfloat16, .float16].contains(queries.dtype)
        else { return nil }
        let q = queries
        let qL = q.dim(2)
        let mode = keyMode
        let w4 = mode == 0 ? w4Choice() : 0
        Qwen4ExpQSASparseSplitInvocation.record(keyMode: mode)
        if w4 > 0 {
            return w4Kernels[w4 - 1](
                [q, keys, values, blocks, offset],
                template: [("T", q.dtype), ("BK", 64)],
                grid: (qL * 32, 2 * 4, 1),
                threadGroup: (32, 4, 1),
                outputShapes: [[1, q.dim(1), qL, 256]],
                outputDTypes: [q.dtype])[0]
        }
        return kernels[mode](
            [q, keys, values, blocks, offset],
            template: [("T", q.dtype), ("BK", 64)],
            grid: (qL * 32, 2 * 2, 1),
            threadGroup: (32, 2, 1),
            outputShapes: [[1, q.dim(1), qL, 256]],
            outputDTypes: [q.dtype])[0]
    }

    // MARK: Zero-spill WM=4 GQA-8 kernels (0-ULP, 79-89 GPR, 0 B spill vs k0's 126 GPR / 80 B spill)

    private static let w4Mode: String = parseW4Mode(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_W4"])
    static func parseW4Mode(_ raw: String?) -> String {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty, !["0", "false", "off", "no"].contains(raw)
        else { return "off" }
        return ["race", "force", "w4k1v1", "w4k1v0", "w4k0v0"].contains(raw) ? raw : "off"
    }
    static var w4OptIn: Bool { w4Mode != "off" }
    private static let w4Labels = ["w4k1v1", "w4k1v0", "w4k0v0"]
    private static let w4Lock = NSLock()
    nonisolated(unsafe) private static var w4Prepared = false
    nonisolated(unsafe) private static var w4Selected = 0
    private static func w4Choice() -> Int { w4Lock.withLock { w4Selected } }

    static func prepare() {
        guard isEnabled, keyMode == 0, w4Mode != "off",
            Device.defaultDevice().deviceType == .gpu
        else { return }
        if w4Lock.withLock({ w4Prepared }) { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var notes = [String]()
        var picked = 0
        do {
            try withError { fault in
                // 0-ULP check against incumbent k0 (aligned + mask/tail edges + strided view)
                var valid = [Int]()
                let q0 =
                    (MLXRandom.normal([1, 16, 128, 256], key: MLXRandom.key(0x5153_0001)) * 0.5)
                    .asType(.bfloat16)
                let k0b =
                    (MLXRandom.normal([1, 2, 4096, 256], key: MLXRandom.key(0x5153_0002)) * 0.5)
                    .asType(.bfloat16)
                let v0b =
                    (MLXRandom.normal([1, 2, 4096, 256], key: MLXRandom.key(0x5153_0003)) * 0.5)
                    .asType(.bfloat16)
                let blk0 =
                    (MLXRandom.randInt(
                        0 ..< 1024, [1, 1, 128, 512], key: MLXRandom.key(0x5153_0004))).asType(
                        .uint32)
                let qStr = MLXRandom.normal([1, 16, 67, 257], key: MLXRandom.key(0x5153_0005))
                    .asType(.bfloat16)[0..., 0..., 0..., ..<256]
                let kStr = MLXRandom.normal([1, 2, 128, 257], key: MLXRandom.key(0x5153_0006))
                    .asType(.bfloat16)[0..., 0..., 0..., ..<256]
                let vStr = MLXRandom.normal([1, 2, 128, 257], key: MLXRandom.key(0x5153_0007))
                    .asType(.bfloat16)[0..., 0..., 0..., ..<256]
                let blkStr = MLXRandom.randInt(
                    0 ..< 40, [1, 1, 67, 512], key: MLXRandom.key(0x5153_0008)
                ).asType(.uint32)
                let cases: [(MLXArray, MLXArray, MLXArray, MLXArray, Int32)] = [
                    (q0, k0b, v0b, blk0, 0),
                    (q0, k0b, v0b, blk0, 17),
                    (q0, k0b, v0b, blk0, 2050),
                    (q0, k0b, v0b, blk0, 3960),
                    (qStr, kStr, vStr, blkStr, 10),
                ]
                var refs = [MLXArray]()
                for (q, k, v, b, off) in cases {
                    refs.append(
                        kernels[0](
                            [q, k, v, b, MLXArray([off])],
                            template: [("T", DType.bfloat16), ("BK", 64)],
                            grid: (q.dim(2) * 32, 4, 1), threadGroup: (32, 2, 1),
                            outputShapes: [[1, 16, q.dim(2), 256]], outputDTypes: [.bfloat16])[0])
                }
                eval(refs)
                try fault.check()
                for ci in 0 ..< w4Kernels.count {
                    let lbl = w4Labels[ci]
                    if w4Mode != "race", w4Mode != "force", w4Mode != lbl { continue }
                    var ok = true
                    for (idx, (q, k, v, b, off)) in cases.enumerated() {
                        let got = w4Kernels[ci](
                            [q, k, v, b, MLXArray([off])],
                            template: [("T", DType.bfloat16), ("BK", 64)],
                            grid: (q.dim(2) * 32, 8, 1), threadGroup: (32, 4, 1),
                            outputShapes: [[1, 16, q.dim(2), 256]], outputDTypes: [.bfloat16])[0]
                        eval(got)
                        try fault.check()
                        if !Qwen4ExpPrefillMoE.sameBits(got, refs[idx]) {
                            ok = false
                            break
                        }
                    }
                    if ok { valid.append(ci) } else { notes.append("\(lbl)=DIFF") }
                }
                guard !valid.isEmpty else { return }
                if let forced = w4Labels.firstIndex(of: w4Mode), valid.contains(forced) {
                    picked = forced + 1
                    notes.append("\(w4Labels[forced])=forced")
                    return
                }
                let answers = valid.map {
                    Qwen4ExpKernelTable.settled("qsa split \(w4Labels[$0]) vs k0")
                }
                if !answers.contains(where: { $0 == nil }) {
                    picked =
                        answers.firstIndex(of: true).map { valid[$0] + 1 }
                        ?? (w4Mode == "force" ? valid[0] + 1 : 0)
                    notes.append("table")
                    return
                }
                // 8-pair cold-DRAM race (64 MiB KV >> 48 MB SLC, cutoff = 0.985)
                let qL = 64
                let kL = 4096
                let pairs = 8
                let qR =
                    (MLXRandom.normal([1, 16, qL, 256], key: MLXRandom.key(0x5153_0100)) * 0.5)
                    .asType(.bfloat16)
                var kPs = [MLXArray]()
                var vPs = [MLXArray]()
                var bPs = [MLXArray]()
                for i in 0 ..< pairs {
                    kPs.append(
                        (MLXRandom.normal(
                            [1, 2, kL, 256], key: MLXRandom.key(UInt64(0x5153_0200 + i))) * 0.5)
                            .asType(.bfloat16))
                    vPs.append(
                        (MLXRandom.normal(
                            [1, 2, kL, 256], key: MLXRandom.key(UInt64(0x5153_0300 + i))) * 0.5)
                            .asType(.bfloat16))
                    bPs.append(
                        MLXRandom.randInt(
                            0 ..< 1024, [1, 1, qL, 512], key: MLXRandom.key(UInt64(0x5153_0400 + i))
                        ).asType(.uint32))
                }
                let offR = MLXArray([Int32(3900)])
                eval(qR)
                eval(offR)
                eval(kPs)
                eval(vPs)
                eval(bPs)
                try fault.check()
                func time(_ idx: Int) -> Double {
                    var best = Double.greatestFiniteMagnitude
                    for r in 0 ..< 3 {
                        let t0 = Qwen4ExpKernelTrialClock.now()
                        var outs = [MLXArray]()
                        for p in 0 ..< pairs {
                            let inp = [qR, kPs[p], vPs[p], bPs[p], offR]
                            let o =
                                idx == 0
                                ? kernels[0](
                                    inp, template: [("T", DType.bfloat16), ("BK", 64)],
                                    grid: (qL * 32, 4, 1), threadGroup: (32, 2, 1),
                                    outputShapes: [[1, 16, qL, 256]], outputDTypes: [.bfloat16])[0]
                                : w4Kernels[idx - 1](
                                    inp, template: [("T", DType.bfloat16), ("BK", 64)],
                                    grid: (qL * 32, 8, 1), threadGroup: (32, 4, 1),
                                    outputShapes: [[1, 16, qL, 256]], outputDTypes: [.bfloat16])[0]
                            outs.append(o)
                        }
                        eval(outs)
                        let dt = Double(Qwen4ExpKernelTrialClock.now() - t0)
                        if r > 0 && dt < best { best = dt }
                    }
                    return best
                }
                let baseNs = time(0)
                var bestRatio = w4Mode == "force" ? Double.greatestFiniteMagnitude : 0.985
                for ci in valid {
                    let ns = time(ci + 1)
                    let ratio = ns / baseNs
                    notes.append(String(format: "%@=%.4f", w4Labels[ci], ratio))
                    if ratio < bestRatio {
                        bestRatio = ratio
                        picked = ci + 1
                    }
                }
            }
        } catch {
            picked = 0
            notes.append("err=\(error)")
        }
        w4Lock.withLock {
            w4Prepared = true
            w4Selected = picked
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let win = picked == 0 ? "k0" : w4Labels[picked - 1]
        FileHandle.standardError.write(
            Data(
                String(
                    format: "[qwen4-qsa-split-w4] %@ [%@], %.0f ms\n", win,
                    notes.joined(separator: " "), ms
                ).utf8))
    }

    private static let w4Kernels: [MLXFast.MLXFastKernel] = [(1, 1), (1, 0), (0, 0)].enumerated()
        .map { idx, cfg in
            let ksDecl =
                (cfg.0 != 0 || cfg.1 != 0)
                ? "alignas(16) threadgroup T Ks[64 * 72];" : "alignas(16) threadgroup T Ks[1];"
            return MLXFast.metalKernel(
                name: "darkbloom_qwen4_qsa_sparse_split_gqa8_w4_\(w4Labels[idx])",
                inputNames: ["queries", "keys", "values", "selected", "q_offset"],
                outputNames: ["output"],
                source: """
                    \(ksDecl)
                    alignas(16) threadgroup float Ss[8 * 68];
                    alignas(16) threadgroup int selected_pos[64];
                    qsa_w4_safe<T, \(cfg.0), \(cfg.1)>(
                        queries, keys, values, selected, int(q_offset[0]), output,
                        uint(queries_shape[2]), uint(keys_shape[2]),
                        int64_t(queries_strides[1]), int64_t(queries_strides[2]), int64_t(queries_strides[3]),
                        int64_t(keys_strides[1]), int64_t(keys_strides[2]), int64_t(keys_strides[3]),
                        int64_t(values_strides[1]), int64_t(values_strides[2]), int64_t(values_strides[3]),
                        size_t(selected_strides[2]), Ks, Ss, selected_pos,
                        threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
                    \(KernelScratch.clear("Ks Ss selected_pos", barrier: false))
                    """,
                header: qwen4SparseGQASteelHeader + "\n" + qwen4SparseGQAStridedLoadHeader + "\n"
                    + w4Header,
                ensureRowContiguous: false, mathMode: .safe)
        }

    private static let w4Header = #"""
        template <typename T, int KSTAGE, int VSTAGE>
        METAL_FUNC void qsa_w4_safe(
            const device T* queries, const device T* keys, const device T* values,
            const device uint* selected, int q_off, device T* output,
            uint qL, uint kL,
            int64_t qs1, int64_t qs2, int64_t qs3,
            int64_t ks1, int64_t k_row, int64_t ks3,
            int64_t vs1, int64_t v_row, int64_t vs3,
            size_t sel_s2,
            threadgroup T* Ks, threadgroup float* Ss, threadgroup int* selected_pos,
            uint3 tid, uint sg, uint simd_lane_id) {
          constexpr int BK = 64, GQA = 8, D = 256, kFrag = 8, TK = 8, TKH = 2;
          constexpr int DSTEPS = 32, OFR = 8, LDS = BK + 4, KC = 64, LDKS = KC + 8;
          constexpr int THREADS = 128, KPG = 16, DC = 64;
          if (tid.x >= qL || tid.y >= 2u || tid.z >= 1u) return;
          const int lane = int(sg * 32u + simd_lane_id), g = int(sg);
          const int q_pos = int(tid.x), kv_head = int(tid.y);
          using Frag = QsaBaseMMAFrag<float>;
          QsaMMATile<float, 1, 1> Qtile;
          QsaMMATile<float, 1, TKH> Khalf;
          QsaMMATile<float, 1, TKH> Shalf;
          QsaMMATile<float, 1, TK> Stile;
          QsaMMATile<float, 1, 1> Vtile;
          QsaMMATile<float, 1, OFR> Otile;
          Otile.clear();
          const short2 sc = Frag::get_coord(ushort(simd_lane_id));
          const short sm = sc.y, sn = sc.x;
          const float scale = (1.0f / 16.0f) * M_LOG2E_F;
          float max_score[1] = {Limits<float>::finite_min}, sum_score[1] = {0};
          const int qhb = kv_head * GQA;
          const device T* q_row = queries + int64_t(qhb + sm) * qs1 + int64_t(q_pos) * qs2 + int64_t(sn) * qs3;
          const device T* k_base = keys + int64_t(kv_head) * ks1;
          const device T* v_base = values + int64_t(kv_head) * vs1;
          const bool q_pairs = qs3 == 1 && (reinterpret_cast<ulong>(q_row) & 3ul) == 0;
          const bool k_words = ks3 == 1 && (reinterpret_cast<ulong>(k_base) & 15ul) == 0 && (k_row & 7) == 0;
          const bool v_words = vs3 == 1 && (reinterpret_cast<ulong>(v_base) & 15ul) == 0 && (v_row & 7) == 0;
          const bool v_pairs = vs3 == 1 && (reinterpret_cast<ulong>(v_base) & 3ul) == 0 && (v_row & 1) == 0;
          const size_t topk_row = size_t(q_pos) * sel_s2;
          const int q_abs = q_off + q_pos;
          constexpr int kR = 4, kTail = 3, kTopk = 512, sel_tok = kTopk * kR + kTail;
          const int complete = (q_abs + 1) / kR, valid = complete < kTopk ? complete : kTopk;
          const int n_tiles = (sel_tok + BK - 1) / BK;
          for (int ktile = 0; ktile < n_tiles; ++ktile) {
            const int topk_off = ktile * BK;
            for (int k = lane; k < BK; k += THREADS) {
              const int slot = topk_off + k; int kp = -1;
              if (slot < kTopk * kR) {
                const int bs = slot / kR;
                if (bs < valid) {
                  const ulong cand = ulong(uint(selected[topk_row + size_t(bs)])) * 4ul + ulong(slot % kR);
                  if (cand < ulong(kL) && cand <= ulong(q_abs)) kp = int(cand);
                }
              } else if (slot < sel_tok) {
                const int cand = complete * 4 + (slot - kTopk * kR);
                if (cand < int(kL) && cand <= q_abs) kp = cand;
              }
              selected_pos[k] = kp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            Shalf.clear();
            if (KSTAGE == 0) {
              int kp[TKH][2];
              for (short j = 0; j < TKH; ++j) for (short e = 0; e < 2; ++e) kp[j][e] = selected_pos[KPG * g + 8 * j + sn + e];
              for (short dd = 0; dd < DSTEPS; ++dd) {
                if (q_pairs) {
                  const vec<T, 2> q2 = *(const device vec<T, 2>*)(q_row + dd * 8);
                  Qtile.frag_at(0, 0)[0] = float(q2[0]); Qtile.frag_at(0, 0)[1] = float(q2[1]);
                } else {
                  Qtile.frag_at(0, 0)[0] = float(q_row[(dd * 8) * qs3]);
                  Qtile.frag_at(0, 0)[1] = float(q_row[(dd * 8 + 1) * qs3]);
                }
                for (short j = 0; j < TKH; ++j) for (short e = 0; e < 2; ++e) {
                  const int p = kp[j][e];
                  Khalf.frag_at(0, j)[e] = p >= 0 ? float(k_base[int64_t(p) * k_row + int64_t(dd * 8 + sm) * ks3]) : 0.0f;
                }
                qsa_tile_matmad<float, 1, TKH, 1>(Shalf, Qtile, Khalf, Shalf);
              }
            } else {
              for (short dchunk = 0; dchunk < D / KC; ++dchunk) {
                for (short i = 0; i < 4; ++i) {
                  const int elem = lane + i * THREADS;
                  const int k = elem / 8, d8 = elem % 8;
                  const int p = selected_pos[k];
                  const uint4 w = p >= 0
                      ? (k_words ? *(const device uint4*)(k_base + int64_t(p) * k_row + dchunk * KC + d8 * 8)
                                 : qsa_load_raw_kv_bits(k_base, int64_t(p) * k_row + int64_t(dchunk * KC + d8 * 8) * ks3, ks3))
                      : uint4(0);
                  *((threadgroup uint4*)(Ks + k * LDKS) + d8) = w;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (short dd = 0; dd < KC / kFrag; ++dd) {
                  if (q_pairs) {
                    const vec<T, 2> q2 = *(const device vec<T, 2>*)(q_row + dchunk * KC + dd * 8);
                    Qtile.frag_at(0, 0)[0] = float(q2[0]); Qtile.frag_at(0, 0)[1] = float(q2[1]);
                  } else {
                    const int d = dchunk * KC + dd * 8;
                    Qtile.frag_at(0, 0)[0] = float(q_row[d * qs3]);
                    Qtile.frag_at(0, 0)[1] = float(q_row[(d + 1) * qs3]);
                  }
                  Khalf.template load<T, 1, 1, 1, LDKS>(&Ks[(KPG * g + sn) * LDKS + sm + dd * 8]);
                  qsa_tile_matmad<float, 1, TKH, 1>(Shalf, Qtile, Khalf, Shalf);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
            }
            for (short j = 0; j < TKH; ++j) {
              Ss[sm * LDS + KPG * g + 8 * j + sn] = Shalf.frag_at(0, j)[0];
              Ss[sm * LDS + KPG * g + 8 * j + sn + 1] = Shalf.frag_at(0, j)[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short j = 0; j < TK; ++j) {
              Stile.frag_at(0, j)[0] = Ss[sm * LDS + 8 * j + sn];
              Stile.frag_at(0, j)[1] = Ss[sm * LDS + 8 * j + sn + 1];
            }
            STEEL_PRAGMA_UNROLL for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) Stile.elems()[i] *= scale;
            {
              constexpr float neg_inf = float(-INFINITY);
              STEEL_PRAGMA_UNROLL for (short j = 0; j < decltype(Stile)::kTileCols; ++j) {
                const short col_pos = sn + j * 8;
                STEEL_PRAGMA_UNROLL for (short e = 0; e < 2; ++e) if (selected_pos[col_pos + e] < 0) Stile.frag_at(0, j)[e] = neg_inf;
              }
            }
            float new_max[1] = {max_score[0]}, factor[1];
            Stile.template row_reduce<QsaMaxOp>(new_max);
            Stile.template row_bin_op<QsaExpSubOp>(new_max);
            factor[0] = metal::fast::exp2(max_score[0] - new_max[0]);
            max_score[0] = new_max[0];
            float sum_tmp[1] = {0};
            Stile.template row_reduce<QsaSumOp>(sum_tmp);
            sum_score[0] = sum_score[0] * factor[0] + sum_tmp[0];
            Otile.template row_bin_op<QsaMulOp>(factor);
            if (VSTAGE == 0) {
              int vp[TK];
              for (short ik = 0; ik < TK; ++ik) vp[ik] = selected_pos[ik * 8 + sm];
              for (short id = 0; id < OFR; ++id) {
                const int dcol = DC * g + id * 8 + sn;
                for (short ik = 0; ik < TK; ++ik) {
                  const int p = vp[ik];
                  if (p >= 0) {
                    if (v_pairs) {
                      const vec<T, 2> v2 = *(const device vec<T, 2>*)(v_base + int64_t(p) * v_row + dcol);
                      Vtile.frag_at(0, 0)[0] = float(v2[0]); Vtile.frag_at(0, 0)[1] = float(v2[1]);
                    } else {
                      const device T* vr = v_base + int64_t(p) * v_row + int64_t(dcol) * vs3;
                      Vtile.frag_at(0, 0)[0] = float(vr[0]); Vtile.frag_at(0, 0)[1] = float(vr[vs3]);
                    }
                  } else Vtile.frag_at(0, 0) = 0.0f;
                  Frag::mma(Otile.frag_at(0, id), Stile.frag_at(0, ik), Vtile.frag_at(0, 0), Otile.frag_at(0, id));
                }
              }
            } else {
              for (short vc = 0; vc < D / 64; ++vc) {
                for (short i = 0; i < 4; ++i) {
                  const int elem = lane + i * THREADS;
                  const int k = elem / 8, d8 = elem % 8;
                  const int p = selected_pos[k];
                  const uint4 w = p >= 0
                      ? (v_words ? *(const device uint4*)(v_base + int64_t(p) * v_row + vc * 64 + d8 * 8)
                                 : qsa_load_raw_kv_bits(v_base, int64_t(p) * v_row + int64_t(vc * 64 + d8 * 8) * vs3, vs3))
                      : uint4(0);
                  *((threadgroup uint4*)(Ks + k * LDKS) + d8) = w;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (g == vc) {
                  for (short id = 0; id < 8; ++id) {
                    for (short ik = 0; ik < TK; ++ik) {
                      Vtile.template load<T, 1, 1, LDKS, 1>(&Ks[(ik * 8 + sm) * LDKS + id * 8 + sn]);
                      Frag::mma(Otile.frag_at(0, id), Stile.frag_at(0, ik), Vtile.frag_at(0, 0), Otile.frag_at(0, id));
                    }
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          Otile.template row_bin_op<QsaDivOp>(sum_score);
          const int o_ld = int(qL) * D;
          device T* out = output + size_t(qhb + sm) * size_t(o_ld) + size_t(q_pos) * size_t(D) + size_t(DC * g) + size_t(sn);
          Otile.template store_safe<T, 1, 1>(out, o_ld, short2(DC - sn, GQA - sm));
        }
        """#

    private static let kernels = [0, 1].map { mode in
        MLXFast.metalKernel(
            name: "darkbloom_qwen4_qsa_sparse_split_gqa8_k\(mode)",
            inputNames: ["queries", "keys", "values", "selected", "q_offset"],
            outputNames: ["output"],
            source: source(keyMode: mode),
            header: qwen4SparseGQASteelHeader + "\n" + qwen4SparseGQAStridedLoadHeader,
            ensureRowContiguous: false)
    }

    /// The kernel source: one tile loop with vector loads where the arrays
    /// allow them (unit-stride rows at aligned addresses: the prefill mirror
    /// and the projections), one through the arrays' strides otherwise; the
    /// same values and the same arithmetic either way.
    static func source(keyMode: Int) -> String {
        prelude(keyMode: keyMode)
            + "    if (q_pairs && v_pairs && k_words) {\n"
            + tileLoop(keyMode: keyMode, fast: true)
            + "    } else {\n"
            + tileLoop(keyMode: keyMode, fast: false)
            + "    }\n"
            + epilogue
            // Direct K reads keys from memory and never uses its one-element `Ks`.
            + "\n    threadgroup_clear(uint(lane), 64u, Ss, selected_pos\(keyMode == 0 ? ", Ks" : ""));\n"
    }

    private static func prelude(keyMode: Int) -> String {
        """
            constexpr int KMODE = \(keyMode);
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;
            uint3 tid = threadgroup_position_in_grid;
            uint qL = uint(queries_shape[2]);
            uint kL = uint(keys_shape[2]);
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (tid.x >= qL || tid.y >= 2u || tid.z >= 1u) {
                return;
            }
            constexpr int GQA = 8;
            constexpr int D = 256;
            constexpr short kFragSize = 8;
            constexpr int TK = BK / kFragSize;         // 8 key fragments a tile
            constexpr int TKH = TK / 2;                // 4 a simdgroup
            constexpr int DSTEPS = D / kFragSize;      // 32 dimension steps
            constexpr int OFR = D / 2 / kFragSize;     // 16 output fragments a simdgroup
            constexpr short LDS = BK + 4;
            constexpr short KC = 64;                   // staged K chunk (dimensions)
            constexpr short LDKS = KC + 16 / sizeof(T);

            const int lane = int(simd_group_id * 32 + simd_lane_id);
            const int g = int(simd_group_id);
            const int q_pos = int(tid.x);
            const int kv_head = int(tid.y);

            alignas(16) threadgroup float Ss[GQA * LDS];
            alignas(16) threadgroup int selected_pos[BK];
            alignas(16) threadgroup T Ks[KMODE == 1 ? 1 : 2 * (BK / 2) * LDKS];

            using Frag = QsaBaseMMAFrag<float>;
            QsaMMATile<float, 1, 1> Qtile;
            QsaMMATile<float, 1, TKH> Khalf;
            QsaMMATile<float, 1, TKH> Shalf;
            QsaMMATile<float, 1, TK> Stile;
            QsaMMATile<float, 1, 1> Vtile;
            QsaMMATile<float, 1, OFR> Otile;
            Otile.clear();

            const short2 simd_coord = Frag::get_coord(ushort(simd_lane_id));
            const short sm = simd_coord.y;
            const short sn = simd_coord.x;

            const float scale = (1.0f / 16.0f) * M_LOG2E_F;
            float max_score[1];
            float sum_score[1] = {0};
            max_score[0] = Limits<float>::finite_min;

            const int query_head_base = kv_head * GQA;
            // Row sm of the group, dimensions sn, sn + 1 (+ 8 a step).
            const int64_t qs3 = queries_strides[3];
            const int64_t ks3 = keys_strides[3];
            const int64_t vs3 = values_strides[3];
            const device T* q_row = queries
                + int64_t(query_head_base + sm) * queries_strides[1]
                + int64_t(q_pos) * queries_strides[2] + int64_t(sn) * qs3;
            const device T* k_base = keys + int64_t(kv_head) * keys_strides[1];
            const device T* v_base = values + int64_t(kv_head) * values_strides[1];
            const int64_t k_row = keys_strides[2];
            const int64_t v_row = values_strides[2];
            const bool q_pairs = qs3 == 1 && (reinterpret_cast<ulong>(q_row) & 3ul) == 0;
            const bool v_pairs = vs3 == 1 && (reinterpret_cast<ulong>(v_base) & 3ul) == 0
                && (v_row & 1) == 0;
            const bool k_words = ks3 == 1 && (reinterpret_cast<ulong>(k_base) & 15ul) == 0
                && (k_row & 7) == 0;
            const size_t topk_row = size_t(q_pos) * size_t(selected_strides[2]);

            const int q_abs = int(q_offset[0]) + q_pos;
            constexpr int kCompressRatio = 4;
            constexpr int kTopk = 512;
            const int selected_tokens = kTopk * kCompressRatio + 3;
            const int complete_blocks = (q_abs + 1) / kCompressRatio;
            const int valid_blocks = complete_blocks < kTopk ? complete_blocks : kTopk;
            const int n_tiles = (selected_tokens + BK - 1) / BK;

        """
    }

    /// Q fragment elements (row sm, dimensions `d` + sn, + sn + 1).
    private static func loadQ(_ d: String, fast: Bool) -> String {
        fast
            ? """
                {
                    const vec<T, 2> q2 = *(const device vec<T, 2>*)(q_row + (\(d)));
                    Qtile.frag_at(0, 0)[0] = static_cast<float>(q2[0]);
                    Qtile.frag_at(0, 0)[1] = static_cast<float>(q2[1]);
                }
            """
            : """
                Qtile.frag_at(0, 0)[0] = static_cast<float>(q_row[(\(d)) * qs3]);
                Qtile.frag_at(0, 0)[1] = static_cast<float>(q_row[((\(d)) + 1) * qs3]);
            """
    }

    /// The 16-byte word of key row `p` at dimension `d` (a multiple of 8).
    private static func keyWord(_ p: String, _ d: String, fast: Bool) -> String {
        fast
            ? "*((const device uint4*)(k_base + int64_t(\(p)) * k_row + (\(d))))"
            : "qsa_load_raw_kv_bits(k_base, int64_t(\(p)) * k_row + int64_t(\(d)) * ks3, ks3)"
    }

    private static func tileLoop(keyMode: Int, fast: Bool) -> String {
        let scores =
            keyMode == 1
            ? """
                    // Lane (sm, sn): K^T elements (dimension sm, keys sn, sn + 1).
                    int kp[TKH][2];
                    for (short j = 0; j < TKH; ++j) {
                        for (short e = 0; e < 2; ++e) {
                            kp[j][e] = selected_pos[32 * g + 8 * j + sn + e];
                        }
                    }
                    for (short dd = 0; dd < DSTEPS; ++dd) {
            \(loadQ("dd * 8", fast: fast))
                        for (short j = 0; j < TKH; ++j) {
                            for (short e = 0; e < 2; ++e) {
                                const int p = kp[j][e];
                                Khalf.frag_at(0, j)[e] = p >= 0
                                    ? static_cast<float>(k_base[int64_t(p) * k_row
                                        + int64_t(dd * 8 + sm) * \(fast ? "1" : "ks3")])
                                    : 0.0f;
                            }
                        }
                        qsa_tile_matmad<float, 1, TKH, 1>(Shalf, Qtile, Khalf, Shalf);
                    }
            """
            : """
                    // This simdgroup's 32 keys staged key-major 64 dimensions at a
                    // time; the next chunk's words (8 a lane) load into registers
                    // while this chunk multiplies.
                    threadgroup T* Kmine = Ks + g * (BK / 2) * LDKS;
                    uint4 kreg[8];
                    int kpos[8];
                    for (short i = 0; i < 8; ++i) {
                        kpos[i] = selected_pos[32 * g + (int(simd_lane_id) + 32 * i) / (KC / 8)];
                    }
                    for (short i = 0; i < 8; ++i) {
                        const int d8 = (int(simd_lane_id) + 32 * i) % (KC / 8);
                        kreg[i] = kpos[i] >= 0
                            ? \(keyWord("kpos[i]", "d8 * 8", fast: fast))
                            : uint4(0);
                    }
                    for (short dchunk = 0; dchunk < D / KC; ++dchunk) {
                        for (short i = 0; i < 8; ++i) {
                            const int elem = int(simd_lane_id) + 32 * i;
                            *((threadgroup uint4*)(Kmine + (elem / (KC / 8)) * LDKS)
                                + elem % (KC / 8)) = kreg[i];
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        if (dchunk + 1 < D / KC) {
                            for (short i = 0; i < 8; ++i) {
                                const int d8 = (int(simd_lane_id) + 32 * i) % (KC / 8);
                                kreg[i] = kpos[i] >= 0
                                    ? \(keyWord("kpos[i]", "(dchunk + 1) * KC + d8 * 8", fast: fast))
                                    : uint4(0);
                            }
                        }
                        for (short dd = 0; dd < KC / kFragSize; ++dd) {
                            const short d = dchunk * KC + dd * kFragSize;
            \(loadQ("d", fast: fast))
                            Khalf.template load<T, 1, 1, 1, LDKS>(
                                &Kmine[sn * LDKS + sm + dd * kFragSize]);
                            qsa_tile_matmad<float, 1, TKH, 1>(Shalf, Qtile, Khalf, Shalf);
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
            """
        let loadV =
            fast
            ? """
                                const vec<T, 2> v2 = *(const device vec<T, 2>*)(
                                    v_base + int64_t(p) * v_row + dcol);
                                Vtile.frag_at(0, 0)[0] = static_cast<float>(v2[0]);
                                Vtile.frag_at(0, 0)[1] = static_cast<float>(v2[1]);
            """
            : """
                                const device T* vr =
                                    v_base + int64_t(p) * v_row + int64_t(dcol) * vs3;
                                Vtile.frag_at(0, 0)[0] = static_cast<float>(vr[0]);
                                Vtile.frag_at(0, 0)[1] = static_cast<float>(vr[vs3]);
            """
        return """
                for (int ktile = 0; ktile < n_tiles; ++ktile) {
                    const int topk_off = ktile * BK;
                    for (int k = lane; k < BK; k += 64) {
                        const int slot = topk_off + k;
                        int k_pos = -1;
                        if (slot < kTopk * kCompressRatio) {
                            const int block_slot = slot / kCompressRatio;
                            if (block_slot < valid_blocks) {
                                const uint raw_block = uint(selected[topk_row + size_t(block_slot)]);
                                const ulong candidate = ulong(raw_block) * 4ul
                                    + ulong(slot % kCompressRatio);
                                if (candidate < ulong(kL) && candidate <= ulong(q_abs)) {
                                    k_pos = int(candidate);
                                }
                            }
                        } else if (slot < selected_tokens) {
                            const int candidate = complete_blocks * 4
                                + (slot - kTopk * kCompressRatio);
                            if (candidate < int(kL) && candidate <= q_abs) {
                                k_pos = candidate;
                            }
                        }
                        selected_pos[k] = k_pos;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    // Scores of this simdgroup's 32 keys.
                    Shalf.clear();
                    {
            \(scores)
                    }
                    for (short j = 0; j < TKH; ++j) {
                        Ss[sm * LDS + 32 * g + 8 * j + sn] = Shalf.frag_at(0, j)[0];
                        Ss[sm * LDS + 32 * g + 8 * j + sn + 1] = Shalf.frag_at(0, j)[1];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (short j = 0; j < TK; ++j) {
                        Stile.frag_at(0, j)[0] = Ss[sm * LDS + 8 * j + sn];
                        Stile.frag_at(0, j)[1] = Ss[sm * LDS + 8 * j + sn + 1];
                    }

                    // The Steel online softmax on the whole tile.
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) {
                        Stile.elems()[i] *= scale;
                    }
                    {
                        constexpr float neg_inf = float(-INFINITY);
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < decltype(Stile)::kTileCols; ++j) {
                            const short col_pos = sn + j * 8;
                            STEEL_PRAGMA_UNROLL
                            for (short e = 0; e < 2; ++e) {
                                if (selected_pos[col_pos + e] < 0) {
                                    Stile.frag_at(0, j)[e] = neg_inf;
                                }
                            }
                        }
                    }
                    float new_max[1];
                    float factor[1];
                    new_max[0] = max_score[0];
                    Stile.template row_reduce<QsaMaxOp>(new_max);
                    Stile.template row_bin_op<QsaExpSubOp>(new_max);
                    factor[0] = metal::fast::exp2(max_score[0] - new_max[0]);
                    max_score[0] = new_max[0];
                    float sum_score_tmp[1] = {0};
                    Stile.template row_reduce<QsaSumOp>(sum_score_tmp);
                    sum_score[0] = sum_score[0] * factor[0] + sum_score_tmp[0];
                    Otile.template row_bin_op<QsaMulOp>(factor);

                    // P . V for this simdgroup's 128 output dimensions; V elements
                    // (key sm of the fragment, dimensions sn, sn + 1).
                    int vp[TK];
                    for (short ik = 0; ik < TK; ++ik) {
                        vp[ik] = selected_pos[ik * 8 + sm];
                    }
                    for (short id = 0; id < OFR; ++id) {
                        const int dcol = 128 * g + id * 8 + sn;
                        for (short ik = 0; ik < TK; ++ik) {
                            const int p = vp[ik];
                            if (p >= 0) {
            \(loadV)
                            } else {
                                Vtile.frag_at(0, 0) = 0.0f;
                            }
                            Frag::mma(
                                Otile.frag_at(0, id),
                                Stile.frag_at(0, ik),
                                Vtile.frag_at(0, 0),
                                Otile.frag_at(0, id));
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

            """
    }

    private static let epilogue = """
            Otile.template row_bin_op<QsaDivOp>(sum_score);
            const int o_ld = int(qL) * D;
            device T* out = output
                + size_t(query_head_base + sm) * size_t(o_ld)
                + size_t(q_pos) * size_t(D)
                + size_t(128 * g)
                + size_t(sn);
            Otile.template store_safe<T, 1, 1>(out, o_ld, short2(128 - sn, GQA - sm));
        """
}

/// Dispatch counts of `Qwen4ExpQSASparseSplit` by K strategy (tests).
enum Qwen4ExpQSASparseSplitInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = [0, 0]

    static func record(keyMode: Int) { lock.withLock { counts[keyMode] += 1 } }
    static func snapshot() -> (staged: Int, direct: Int) {
        lock.withLock { (counts[0], counts[1]) }
    }
}
