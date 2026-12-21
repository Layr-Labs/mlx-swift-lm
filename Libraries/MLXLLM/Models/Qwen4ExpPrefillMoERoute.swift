// Copyright © 2026 Eigen Labs.
//
// Qwen4 A3B MoE prefill glue in two launches (ON by default; kill:
// `DARKBLOOM_QWEN4_PFMOE=0`, parts `DARKBLOOM_QWEN4_PFMOE_ROUTER=0`,
// `DARKBLOOM_QWEN4_PFMOE_SORT=0`):
//
// - Router finalizer: the precise softmax, the top-8 and the normalized BF16
//   scores of every router logit row in one launch. The arithmetic is the
//   decode `Qwen4ExpFusedRouter` kernel's (MLX's `block_softmax_precise` for
//   a 256-wide row, then the row-owned top-8 with argPartition's order and
//   BF16 denominator), lifted past 16 rows: MLX picks its softmax and its
//   argPartition sort by the axis size alone (softmax.cpp, sort.cpp), so a
//   512-row window runs the same per-row arithmetic as a 16-row one.
//   Replaces softmax, argPartition, takeAlong, sum and divide.
// - Route sort: a stable counting sort of the flat route ids (each token's 8
//   ids are distinct, so an expert's rows are its tokens in order) writes the
//   sorted ids, the inverse permutation, each sorted row's token row and the
//   expert-major tile descriptors of the NAX expert GEMMs in one threadgroup.
//   MLX's argSort is a stable merge sort (sort.h: `op(b, a)` takes B only when
//   strictly less), so these are the integers `argSort` + the sort tail + the
//   tile scan produce. Replaces the multi-block argSort (4096 rows: block sort,
//   partition, merge), the sort tail and the per-GEMM tile scans.
//
// Each part checks itself bit for bit against the stock ops on its first
// window in a process (a host sync, in the warmup prefill); a mismatch keeps
// the stock ops for the process (`[qwen4-pfmoe] self-check MISMATCH`).

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPrefillMoE {
    static func flag(_ name: String, _ env: [String: String] = Qwen4ExpEnvironment.snapshot)
        -> Bool
    {
        let raw = env[name]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }
    static let master = flag("DARKBLOOM_QWEN4_PFMOE")
    static let routerByEnvironment = master && flag("DARKBLOOM_QWEN4_PFMOE_ROUTER")
    static let sortByEnvironment = master && flag("DARKBLOOM_QWEN4_PFMOE_SORT")
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var routerEnabled: Bool { enabledOverride ?? routerByEnvironment }
    static var sortEnabled: Bool { enabledOverride ?? sortByEnvironment }

    // MARK: First-use self-check

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [String: Bool] = [:]

    /// nil: not checked yet; true: matched; false: mismatched (stock kept).
    static func verdict(_ kind: String) -> Bool? { lock.withLock { verdicts[kind] } }

    static func record(_ kind: String, _ ok: Bool, _ detail: String) {
        lock.withLock { verdicts[kind] = ok }
        let line = ok ? "self-check ok \(kind) \(detail)" : "self-check MISMATCH \(kind) \(detail); disabled"
        FileHandle.standardError.write(Data("[qwen4-pfmoe] \(line)\n".utf8))
    }

    /// Bitwise equality of evaluated arrays (bf16 compared as uint16).
    static func sameBits(_ a: MLXArray, _ b: MLXArray) -> Bool {
        guard a.shape == b.shape, a.dtype == b.dtype else { return false }
        let (x, y) =
            a.dtype == .bfloat16 ? (a.view(dtype: .uint16), b.view(dtype: .uint16)) : (a, b)
        let diff = notEqual(x, y).asType(.int32).sum()
        guard diff.size == 1 else { return false }
        do {
            try checkedEval(diff)
            return diff.item(Int.self) == 0
        } catch {
            return false
        }
    }

    // MARK: Router finalizer

    typealias Route = (expertIDs: MLXArray, routeScores: MLXArray)

    /// The stock prefill route of BF16 router logits `[..., 256]`: precise
    /// softmax, top-8 ids (argPartition order) and normalized BF16 scores.
    static func route(logits: MLXArray) -> Route {
        let stock = { () -> Route in
            qwen35A3BStockRoute(
                MLX.softmax(logits, axis: -1, precise: true), topK: 8, normalize: true)
        }
        guard routerEnabled, logits.dtype == .bfloat16, logits.ndim >= 1,
            logits.dim(-1) == 256, logits.size / 256 > 0
        else { return stock() }
        let kind = "router"
        switch verdict(kind) {
        case .some(false): return stock()
        case .some(true): return fusedRoute(logits)
        case .none:
            let got = fusedRoute(logits)
            let want = stock()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(got.expertIDs, got.routeScores, want.expertIDs, want.routeScores)
            let ok =
                sameBits(got.expertIDs, want.expertIDs)
                && sameBits(got.routeScores, want.routeScores)
            record(kind, ok, "rows=\(logits.size / 256)")
            return want
        }
    }

    static let routerSGByEnvironment =
        routerByEnvironment && flag("DARKBLOOM_QWEN4_PFMOE_ROUTER_SG")
    nonisolated(unsafe) private static var routerSGSelected = false

    /// Load-time bit-exact verification and timing race of the 0-TG-mem,
    /// 0-barrier 1-simdgroup-per-row `routerSGKernel` against `routerKernel`
    /// and `stock`. Kill: `DARKBLOOM_QWEN4_PFMOE_ROUTER_SG=0`.
    static func preCheckRouter() {
        guard routerSGByEnvironment, Device.defaultDevice().deviceType == .gpu else { return }
        if lock.withLock({ verdicts["router-sg"] != nil }) { return }
        let okAndFast: Bool = (try? withError { fault -> Bool in
            var probes: [MLXArray] = []
            for (idx, (rows, scale)) in [(512, Float(1.0)), (512, Float(3.0)), (512, Float(0.2)), (17, Float(1.5))].enumerated() {
                let x = (MLXRandom.normal([1, rows, 256], key: MLXRandom.key(UInt64(0x5254_5300 + idx)))
                    * scale).asType(.bfloat16)
                let got = fusedRouteSG(x)
                let refK = fusedRouteBase(x)
                let refS = qwen35A3BStockRoute(
                    MLX.softmax(x, axis: -1, precise: true), topK: 8, normalize: true)
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                try fault.check()
                try checkedEval(got.expertIDs, got.routeScores, refK.expertIDs, refK.routeScores, refS.expertIDs, refS.routeScores)
                guard sameBits(got.expertIDs, refK.expertIDs),
                    sameBits(got.routeScores, refK.routeScores),
                    sameBits(got.expertIDs, refS.expertIDs),
                    sameBits(got.routeScores, refS.routeScores)
                else { return false }
                if rows == 512 { probes.append(x) }
            }
            // Exact and BF16-rounded ties.
            for first: Float in [0, 0.001] {
                var ties = [Float](repeating: 0, count: 16 * 256)
                ties[0] = first
                let x = MLXArray(ties).reshaped([1, 16, 256]).asType(.bfloat16)
                let got = fusedRouteSG(x)
                let refS = qwen35A3BStockRoute(
                    MLX.softmax(x, axis: -1, precise: true), topK: 8, normalize: true)
                try fault.check()
                try checkedEval(got.expertIDs, got.routeScores, refS.expertIDs, refS.routeScores)
                guard sameBits(got.expertIDs, refS.expertIDs),
                    sameBits(got.routeScores, refS.routeScores)
                else { return false }
            }
            guard probes.count == 3 else { return false }
            return try Qwen4ExpKernelChoice.preferAlternative(
                "pfmoe router sg vs 64t rows=512", outputs: 2
            ) { alt, i in
                let r = alt ? fusedRouteSG(probes[i]) : fusedRouteBase(probes[i])
                return [r.expertIDs, r.routeScores]
            }
        }) ?? false
        lock.withLock {
            verdicts["router-sg"] = okAndFast
            routerSGSelected = okAndFast
        }
        FileHandle.standardError.write(
            Data("[qwen4-pfmoe] router-sg (0-barrier) \(okAndFast ? "selected" : "kept 64t")\n".utf8))
    }

    static func fusedRoute(_ logits: MLXArray) -> Route {
        if routerSGByEnvironment && lock.withLock({ routerSGSelected }) {
            return fusedRouteSG(logits)
        }
        return fusedRouteBase(logits)
    }

    private static func fusedRouteBase(_ logits: MLXArray) -> Route {
        let rows = logits.size / 256
        let outputs = routerKernel(
            [logits],
            grid: (rows * 64, 1, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[rows, 8], [rows, 8]],
            outputDTypes: [.uint32, .bfloat16])
        let shape = Array(logits.shape.dropLast()) + [8]
        return (outputs[0].reshaped(shape), outputs[1].reshaped(shape))
    }

    static func fusedRouteSG(_ logits: MLXArray) -> Route {
        let rows = logits.size / 256
        let gridY = ((rows + 3) / 4) * 4
        let outputs = routerSGKernel(
            [logits.reshaped(rows, 256)],
            grid: (32, gridY, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[rows, 8], [rows, 8]],
            outputDTypes: [.uint32, .bfloat16])
        let shape = Array(logits.shape.dropLast()) + [8]
        return (outputs[0].reshaped(shape), outputs[1].reshaped(shape))
    }

    /// Line for line the decode `Qwen4ExpFusedRouter` kernel
    /// (Qwen4ExpDecodeRouting.swift), one 64-thread threadgroup per row.
    private static let routerKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_softmax_top8_bf16_exact",
        inputNames: ["logits"],
        outputNames: ["expert_ids", "route_scores"],
        source: """
            constexpr int N = 256;
            constexpr int N_READS = 4;
            constexpr int TOPK = 8;
            uint row = threadgroup_position_in_grid.x;
            uint lid = thread_position_in_threadgroup.x;
            uint simd_gid = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;

            alignas(16) threadgroup float local_max[32];
            alignas(16) threadgroup float local_normalizer[32];
            alignas(16) threadgroup float probs[N];

            float ld[N_READS];
            const device bfloat* in = logits + size_t(row) * N + lid * N_READS;
            for (int i = 0; i < N_READS; i++) {
              ld[i] = float(in[i]);
            }
            if (simd_gid == 0) {
              local_max[lane] = -metal::numeric_limits<float>::infinity();
              local_normalizer[lane] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float maxval = -metal::numeric_limits<float>::max();
            for (int i = 0; i < N_READS; i++) {
              maxval = (maxval < ld[i]) ? ld[i] : maxval;
            }
            maxval = simd_max(maxval);
            if (lane == 0) {
              local_max[simd_gid] = maxval;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_gid == 0) {
              maxval = simd_max(local_max[lane]);
              if (lane == 0) {
                local_max[0] = maxval;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            maxval = local_max[0];
            float normalizer = 0;
            for (int i = 0; i < N_READS; i++) {
              float exp_x = metal::fast::exp(ld[i] - maxval);
              ld[i] = exp_x;
              normalizer += exp_x;
            }
            normalizer = simd_sum(normalizer);
            if (lane == 0) {
              local_normalizer[simd_gid] = normalizer;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_gid == 0) {
              normalizer = simd_sum(local_normalizer[lane]);
              if (lane == 0) {
                local_normalizer[0] = normalizer;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            normalizer = 1 / local_normalizer[0];
            for (int i = 0; i < N_READS; i++) {
              probs[lid * N_READS + i] = float(bfloat(ld[i] * normalizer));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_gid == 0) {
              float cand[8];
              _Pragma("unroll")
              for (int j = 0; j < 8; ++j) {
                cand[j] = probs[j * 32 + int(lane)];
              }
              float merged_probabilities[TOPK];
              int merged_indices[TOPK];
              _Pragma("unroll")
              for (int rank = 0; rank < TOPK; ++rank) {
                float best = -INFINITY;
                int best_index = -1;
                _Pragma("unroll")
                for (int j = 0; j < 8; ++j) {
                  int index = j * 32 + int(lane);
                  if (cand[j] > best || (cand[j] == best && index > best_index)) {
                    best = cand[j];
                    best_index = index;
                  }
                }
                float winner_probability = simd_max(best);
                float winner_index_value = simd_max(
                    best == winner_probability ? float(best_index) : -1.0f);
                int winner_index = int(winner_index_value);
                merged_probabilities[rank] = winner_probability;
                merged_indices[rank] = winner_index;
                if (best_index == winner_index) {
                  _Pragma("unroll")
                  for (int j = 0; j < 8; ++j) {
                    if (j * 32 + int(lane) == winner_index) { cand[j] = -INFINITY; }
                  }
                }
              }
              if (lane == 0) {
                bfloat rounded_denominator = bfloat(0.0f);
                _Pragma("unroll")
                for (int output = 0; output < TOPK; ++output) {
                  rounded_denominator = bfloat(
                      float(rounded_denominator) + merged_probabilities[TOPK - 1 - output]);
                }
                _Pragma("unroll")
                for (int output = 0; output < TOPK; ++output) {
                  int source = TOPK - 1 - output;
                  int destination = int(row) * TOPK + output;
                  expert_ids[destination] = uint(merged_indices[source]);
                  route_scores[destination] = bfloat(
                      merged_probabilities[source] / float(rounded_denominator));
                }
              }
            }
            \(KernelScratch.clear("local_max local_normalizer probs"))
            """,
        ensureRowContiguous: true)

    /// 4 simdgroups/TG, 1 simdgroup/row, 0 TG memory, 0 barriers, coalesced uint2 loads.
    private static let routerSGKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_softmax_top8_bf16_sg",
        inputNames: ["logits"],
        outputNames: ["expert_ids", "route_scores"],
        source: """
            const uint row = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            if (row >= uint(logits_shape[0])) {
              return;
            }
            const uint lane = thread_index_in_simdgroup;
            const device bfloat* in = logits + size_t(row) * 256u + lane * 4u;
            const uint2 v_lo = *((const device uint2*)in);
            const uint2 v_hi = *((const device uint2*)(in + 128u));
            const ushort2 lo0 = as_type<ushort2>(v_lo.x);
            const ushort2 lo1 = as_type<ushort2>(v_lo.y);
            const ushort2 hi0 = as_type<ushort2>(v_hi.x);
            const ushort2 hi1 = as_type<ushort2>(v_hi.y);
            float lo[4] = {
              float(as_type<bfloat>(lo0.x)), float(as_type<bfloat>(lo0.y)),
              float(as_type<bfloat>(lo1.x)), float(as_type<bfloat>(lo1.y))
            };
            float hi[4] = {
              float(as_type<bfloat>(hi0.x)), float(as_type<bfloat>(hi0.y)),
              float(as_type<bfloat>(hi1.x)), float(as_type<bfloat>(hi1.y))
            };
            float m0 = -metal::numeric_limits<float>::max();
            float m1 = -metal::numeric_limits<float>::max();
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i) {
              m0 = m0 < lo[i] ? lo[i] : m0;
              m1 = m1 < hi[i] ? hi[i] : m1;
            }
            m0 = simd_max(m0);
            m1 = simd_max(m1);
            const float m = simd_max(
                lane == 0 ? m0 : (lane == 1 ? m1 : -metal::numeric_limits<float>::infinity()));
            float n0 = 0.0f, n1 = 0.0f;
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i) {
              lo[i] = metal::fast::exp(lo[i] - m);
              n0 += lo[i];
              hi[i] = metal::fast::exp(hi[i] - m);
              n1 += hi[i];
            }
            n0 = simd_sum(n0);
            n1 = simd_sum(n1);
            const float inv = 1.0f / simd_sum(lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));
            uint keys[8];
            _Pragma("unroll")
            for (uint i = 0; i < 4; ++i) {
              const uint id = lane * 4u + i;
              keys[i] = (as_type<uint>(float(bfloat(lo[i] * inv))) | id) + 1u;
              keys[i + 4] = (as_type<uint>(float(bfloat(hi[i] * inv))) | (id + 128u)) + 1u;
            }
            float p[8];
            uint mine = 0u;
            #pragma unroll
            for (int slot = 7; slot >= 0; --slot) {
              uint best = 0u;
              _Pragma("unroll")
              for (int j = 0; j < 8; ++j) {
                best = keys[j] > best ? keys[j] : best;
              }
              const uint winner = simd_max(best);
              const uint w = winner - 1u;
              p[slot] = as_type<float>(w & 0xffff0000u);
              if (lane == uint(slot)) {
                mine = w;
              }
              _Pragma("unroll")
              for (int j = 0; j < 8; ++j) {
                if (keys[j] == winner) {
                  keys[j] = 0u;
                }
              }
            }
            bfloat total = bfloat(0.0f);
            _Pragma("unroll")
            for (int k = 0; k < 8; ++k) {
              total = bfloat(float(total) + p[k]);
            }
            if (lane < 8u) {
              const size_t dst = size_t(row) * 8u + lane;
              expert_ids[dst] = mine & 0xffffu;
              route_scores[dst] = bfloat(as_type<float>(mine & 0xffff0000u) / float(total));
            }
            """,
        ensureRowContiguous: true)

    // MARK: Route sort

    /// The sorted route of `flat` (uint32 `[n]`, n = 8 x tokens, each token's 8
    /// ids distinct and < 256): sorted ids, inverse permutation, each sorted
    /// row's token row, and the `(row_start, expert, rows, 0)` tile descriptors
    /// of at most `tileRows` rows (expert-major) with their count.
    struct Sorted {
        let ids: MLXArray
        let inverse: MLXArray
        let rowMap: MLXArray
        let tiles: MLXArray
        let tileCount: MLXArray
        let tileRows: Int
        let maxTiles: Int
    }

    /// Room for every tile: the bound `Qwen4ExpNAXGateUp.launch` sizes its scan by.
    static func maxTiles(rows: Int, tileRows: Int, experts: Int) -> Int {
        (rows + tileRows - 1) / tileRows + min(experts, rows)
    }

    /// The counting sort, or nil (off, mismatched, or outside its shapes:
    /// 8 ids a token, fewer than 65,536 rows, ushort run bases).
    /// `reference` builds the stock `(ids, inverse, rowMap)` for the first-use
    /// check (argSort and the sort tail).
    static func sort(
        flat: MLXArray, tileRows: Int,
        reference: () -> (ids: MLXArray, inverse: MLXArray, rowMap: MLXArray)
    ) -> Sorted? {
        let n = flat.size
        guard sortEnabled, flat.ndim == 1, flat.dtype == .uint32, n >= 8, n % 8 == 0,
            n < 65_536, tileRows == 32 || tileRows == 64 || tileRows == 128
        else { return nil }
        let kind = "sort bm\(tileRows)"
        if verdict(kind) == false { return nil }
        let bound = maxTiles(rows: n, tileRows: tileRows, experts: 256)
        let out = sortKernel(
            [flat, MLXArray([Int32(n), Int32(bound)])],
            template: [("BM", tileRows)],
            grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
            outputShapes: [[n], [n], [n], [bound * 4], [1]],
            outputDTypes: [.uint32, .uint32, .uint32, .uint32, .uint32])
        let got = Sorted(
            ids: out[0], inverse: out[1], rowMap: out[2], tiles: out[3], tileCount: out[4],
            tileRows: tileRows, maxTiles: bound)
        if verdict(kind) == true { return got }

        let want = reference()
        let scan = scanKernel(
            [want.ids, MLXArray([Int32(n), Int32(256), Int32(bound)])],
            template: [("BM", tileRows), ("MAXE", 256)],
            grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
            outputShapes: [[bound * 4], [1]], outputDTypes: [.uint32, .uint32])
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(got.ids, got.inverse, got.rowMap, got.tiles, got.tileCount)
        eval(want.ids, want.inverse, want.rowMap, scan[0], scan[1])
        var ok =
            sameBits(got.ids, want.ids.asType(.uint32)) && sameBits(got.inverse, want.inverse.asType(.uint32))
            && sameBits(got.rowMap, want.rowMap.asType(.uint32))
        let count = got.tileCount.item(Int.self)
        ok = ok && count == scan[1].item(Int.self) && count > 0 && count <= bound
        if ok {
            ok = sameBits(got.tiles[0 ..< (count * 4)], scan[0][0 ..< (count * 4)])
        }
        record(kind, ok, "rows=\(n) tiles=\(count)")
        return ok ? got : nil
    }

    /// One threadgroup of 1024 threads (32 SIMD groups). Chunk c (SIMD group c)
    /// owns tokens [c * per, (c + 1) * per): (A) per-chunk expert counts, one
    /// token a step on 8 lanes (distinct ids, no write conflicts); (B) thread e
    /// sums its expert's counts, the expert prefix gives its first row and
    /// first tile, its chunk counts become running bases and it writes its
    /// tiles; (C) each chunk places its tokens in token order, so every
    /// expert's rows are its tokens in order: the stable sort.
    private static let sortKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_counting_sort",
        inputNames: ["flat", "params"],
        outputNames: ["ids", "inv", "rm", "tiles", "tile_count"],
        source: """
            constexpr int E = 256;
            constexpr int TOPK = 8;
            constexpr int CHUNKS = 32;
            alignas(16) threadgroup ushort base[CHUNKS * E];
            alignas(16) threadgroup uint sg_rows[CHUNKS];
            alignas(16) threadgroup uint sg_tiles[CHUNKS];
            const uint lid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const int n = params[0];
            const uint max_tiles = uint(params[1]);
            const int tokens = n / TOPK;
            const int per = (tokens + CHUNKS - 1) / CHUNKS;
            const int t0 = min(tokens, int(sg) * per);
            const int t1 = min(tokens, t0 + per);

            for (int i = int(lid); i < CHUNKS * E; i += 1024) {
              base[i] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int t = t0; t < t1; t++) {
              if (lane < uint(TOPK)) {
                const uint e = flat[t * TOPK + int(lane)];
                if (e < uint(E)) {
                  base[sg * E + e] += ushort(1);
                }
              }
              simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint total = 0;
            if (lid < uint(E)) {
              for (int c = 0; c < CHUNKS; c++) {
                total += uint(base[c * E + int(lid)]);
              }
            }
            const uint ntiles = (total + uint(BM) - 1) / uint(BM);
            const uint row_prefix = simd_prefix_exclusive_sum(total);
            const uint tile_prefix = simd_prefix_exclusive_sum(ntiles);
            if (lane == 31) {
              sg_rows[sg] = row_prefix + total;
              sg_tiles[sg] = tile_prefix + ntiles;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid < uint(E)) {
              uint start = row_prefix;
              uint first_tile = tile_prefix;
              for (uint s = 0; s < sg; s++) {
                start += sg_rows[s];
                first_tile += sg_tiles[s];
              }
              uint running = start;
              for (int c = 0; c < CHUNKS; c++) {
                const uint v = uint(base[c * E + int(lid)]);
                base[c * E + int(lid)] = ushort(running);
                running += v;
              }
              for (uint j = 0; j < ntiles && first_tile + j < max_tiles; j++) {
                const uint r = start + j * uint(BM);
                ((device uint4*)tiles)[first_tile + j] =
                    uint4(r, lid, min(uint(BM), start + total - r), 0u);
              }
              if (lid == uint(E - 1)) {
                tile_count[0] = min(first_tile + ntiles, max_tiles);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int t = t0; t < t1; t++) {
              if (lane < uint(TOPK)) {
                const int i = t * TOPK + int(lane);
                const uint e = flat[i];
                if (e < uint(E)) {
                  const uint pos = uint(base[sg * E + e]);
                  base[sg * E + e] = ushort(pos + 1);
                  ids[pos] = e;
                  inv[i] = pos;
                  rm[pos] = uint(t);
                }
              }
              simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            \(KernelScratch.clear("base sg_rows sg_tiles"))
            """,
        ensureRowContiguous: true)

    /// The stock tile scan (the pinned one-threadgroup scan the NAX GEMMs run),
    /// built only for the first-use check of the tile descriptors.
    private static let scanKernel = MLXFast.metalKernel(
        name: "qwen4_pfmoe_tile_scan_reference",
        inputNames: ["idx", "params"], outputNames: ["tiles", "tile_count"],
        source: MiMoV26NAXMetalSources.scanSource,
        header: MiMoV26NAXMetalSources.scanHeader + "\n", ensureRowContiguous: true)
}
