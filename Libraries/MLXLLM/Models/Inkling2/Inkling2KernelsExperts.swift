// Grouped routed experts for Inkling 2 decode and verify steps: each selected
// expert's weights are read once per step for every row routed to it.
import Foundation
import MLX
import MLXLMCommon

/// One expert bank as stored: dense `[E, out, in]`, or the checkpoint's packed
/// NVFP4 / MXFP8 bytes viewed as `uint32` with `uint8` block scales and, for
/// NVFP4, the per-expert global scale in MLX's convention (`global / 2688`).
public struct Inkling2ExpertWeights {
    public let format: Inkling2ExpertFormat
    public let weight: MLXArray
    public let scales: MLXArray?
    public let globalScale: MLXArray?

    public init(
        format: Inkling2ExpertFormat, weight: MLXArray, scales: MLXArray? = nil,
        globalScale: MLXArray? = nil
    ) {
        self.format = format
        self.weight = weight
        self.scales = scales
        self.globalScale = globalScale
    }

    var experts: Int { weight.dim(0) }
    var outputs: Int { weight.dim(1) }
    var inputs: Int {
        switch format {
        case .dense: weight.dim(2)
        case .nvfp4: weight.dim(2) * 8
        case .mxfp8: weight.dim(2) * 4
        }
    }
    var formatCode: Int {
        switch format {
        case .dense: 0
        case .nvfp4: 1
        case .mxfp8: 2
        }
    }
}

extension Inkling2Kernels {
    nonisolated(unsafe) private static let unlimitedLiveRows: MLXArray = {
        let a = MLXArray([Int32(1 << 20)])
        eval(a)
        return a
    }()

    /// Unlimited live-row sentinel (`1 << 20`, never truncating any valid `ROWS` in `1...1024`).
    /// Always passing one scalar keeps a single Metal PSO across all grouped expert kernels.
    static func liveRowsScalar(allowSkip: Bool = true) -> MLXArray {
        _ = allowSkip
        return unlimitedLiveRows
    }

    private static func expertRoutingInputs(_ inputs: [MLXArray]) -> [MLXArray] {
        var result = inputs
        result.append(liveRowsScalar())
        return result
    }

    private static func rowLimitedKernel(
        name: String, inputNames: [String], outputNames: [String], source: String,
        header: String = "", mutableInputs: [String] = [], skipZeroParam: Bool = false
    ) -> MLXFast.MLXFastKernel {
        var names = inputNames
        if let cap = names.firstIndex(of: "caps") {
            names.insert("liveRows", at: cap)
        } else {
            names.append("liveRows")
        }
        var body = source.replacingOccurrences(
            of: "const int assignments = idx_shape[0] * TOPK;",
            with: "const int assignments = min(int(idx_shape[0]), max(1, liveRows[0])) * TOPK;")
        body = body.replacingOccurrences(
            of: "const int _lr = ROWS;",
            with: "const int _lr = min(ROWS, max(1, liveRows[0]));")
        body = body.replacingOccurrences(
            of: "i < PAIRS;",
            with: "i < (min(ROWS, max(1, liveRows[0])) * TOPK);")
        // The register plan: a skipped row's lanes hold no pair, so no work item counts them.
        body = body.replacingOccurrences(
            of: "const int myE = (lane < PAIRS) ?",
            with: "const int myE = (lane < (min(ROWS, max(1, liveRows[0])) * TOPK)) ?")
        if name.contains("_down") {
            // Exactly one y work item initializes omitted pair outputs for rows `_lr ..< ROWS`.
            let zeroInner = """
                const int _lr_z = min(ROWS, max(1, liveRows[0]));
                if (_lr_z < ROWS && threadgroup_position_in_grid.y == 0) {
                    const uint _zOff = uint(_lr_z * TOPK * N);
                    const uint _zTotal = uint((ROWS - _lr_z) * TOPK * N);
                    if constexpr (sizeof(T) == 2 && (N % 8) == 0) {
                        device uint4* _zDst = (device uint4*)(out + _zOff);
                        const uint _zVec = _zTotal >> 3;
                        for (uint z = thread_position_in_grid.x; z < _zVec;
                             z += threads_per_grid.x) {
                            _zDst[z] = uint4(0);
                        }
                    } else {
                        for (uint z = thread_position_in_grid.x; z < _zTotal;
                             z += threads_per_grid.x) {
                            out[_zOff + z] = T(0);
                        }
                    }
                }

                """
            let zero =
                skipZeroParam ? "if constexpr (!SKIP_ZERO) {\n" + zeroInner + "}\n" : zeroInner
            body = zero + body
        }
        return MLXFast.metalKernel(
            name: name + "_row_limited", inputNames: names, outputNames: outputNames,
            source: body, header: header, mutableInputs: mutableInputs)
    }

    /// Most rows (tokens) of one step the grouped kernels take.
    static let maximumExpertRows = 1024
    /// Simdgroups along N (8 outputs each) of the expert products.
    static let expertSimdgroups = 1
    /// Expert products split K eight ways (partials added in order) in every
    /// path: one-row GEMVs give each output eight lanes with short chains, and
    /// the tiles use eight simdgroups per output tile (one arithmetic for all
    /// row counts).
    static let expertSplitK = 8
    static func expertSK(_ k: Int) -> Int { max(1, min(expertSplitK, k / 32)) }

    /// Pairs per work item: each threadgroup takes one (expert, chunk of up to
    /// 64 pairs) work item, eight MMA columns per tile.
    static let pairsPerChunk = 64
    /// NVFP4 decode through a threadgroup byte table (default) or bit
    /// placement; both give the same exact weights (tests compare them).
    /// `DARKBLOOM_INKLING2_NVFP4_TABLE=0` uses the bit placement.
    nonisolated(unsafe) static var nvfp4Table = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_NVFP4_TABLE", default: true)
    /// Steps with more (row, slot) pairs than this use the `plan` launch
    /// (`DARKBLOOM_INKLING2_PLAN_THRESHOLD` overrides; same bits either way).
    static let planThreshold = Inkling2Env.int(
        "DARKBLOOM_INKLING2_PLAN_THRESHOLD", default: 64)

    /// Every threadgroup counts the (row, slot) pairs per expert, takes the
    /// `y`-th work item in ascending (expert, chunk) order and gathers that
    /// chunk's pairs in ascending pair order (deterministic).
    private static let expertPreamble = """
        constexpr int EPL = (E + 31) / 32;
        threadgroup atomic_uint ink2_counts[E];
        threadgroup int ink2_work[3];
        threadgroup uint ink2_scan[32];
        threadgroup ushort ink2_pairs[64];
        const uint tid = thread_index_in_threadgroup;
        const uint nt = threads_per_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint nsg = (nt + 31) / 32;
        const int assignments = idx_shape[0] * TOPK;
        int expert;
        int pairs;
        if (assignments <= 32) {
            if (sg == 0) {
                const int myE = int(lane) < assignments ? int(idx[lane]) : -1;
                bool firstOcc = myE >= 0;
                for (int k = 0; k < assignments; k++) {
                    const int ek = simd_shuffle(myE, ushort(k));
                    if (k < int(lane) && ek == myE) {
                        firstOcc = false;
                    }
                }
                const int uniqE = firstOcc ? myE : -1;
                int rank = 0;
                uint umask = uint(simd_vote::vote_t(simd_ballot(firstOcc)));
                while (umask != 0u) {
                    const uint k = ctz(umask);
                    umask &= umask - 1u;
                    const int ek = simd_shuffle(uniqE, ushort(k));
                    if (ek < myE) {
                        rank++;
                    }
                }
                const int item = int(threadgroup_position_in_grid.y);
                const int chosen = simd_max((firstOcc && rank == item) ? myE : -1);
                const uint hit = (chosen >= 0 && myE == chosen) ? 1u : 0u;
                const uint pos = simd_prefix_exclusive_sum(hit);
                if (hit != 0u) {
                    ink2_pairs[pos] = ushort(lane);
                }
                if (lane == 31) {
                    ink2_work[0] = chosen;
                    ink2_work[2] = int(pos + hit);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            expert = ink2_work[0];
            if (expert < 0) {
                return;
            }
            pairs = ink2_work[2];
        } else {
            for (uint i = tid; i < uint(E); i += nt) {
                atomic_store_explicit(&ink2_counts[i], 0u, memory_order_relaxed);
            }
            if (tid == 0) {
                ink2_work[0] = -1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < assignments; i += int(nt)) {
                atomic_fetch_add_explicit(&ink2_counts[idx[i]], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                int chunks[EPL];
                int mine = 0;
                for (int j = 0; j < EPL; j++) {
                    const int e = int(lane) * EPL + j;
                    const int c = e < E
                        ? int(atomic_load_explicit(&ink2_counts[e], memory_order_relaxed)) : 0;
                    chunks[j] = (c + 63) / 64;
                    mine += chunks[j];
                }
                const int before = simd_prefix_exclusive_sum(mine);
                const int item = int(threadgroup_position_in_grid.y);
                if (item >= before && item < before + mine) {
                    int at = before;
                    for (int j = 0; j < EPL; j++) {
                        if (item < at + chunks[j]) {
                            const int e = int(lane) * EPL + j;
                            ink2_work[0] = e;
                            ink2_work[1] = item - at;
                            ink2_work[2] = int(atomic_load_explicit(&ink2_counts[e], memory_order_relaxed));
                            break;
                        }
                        at += chunks[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            expert = ink2_work[0];
            if (expert < 0) {
                return;
            }
            const int first = ink2_work[1] * 64;
            pairs = min(64, ink2_work[2] - first);
            int base = 0;
            for (int i0 = 0; i0 < assignments; i0 += int(nt)) {
                const int i = i0 + int(tid);
                const uint hit = (i < assignments && idx[i] == uint(expert)) ? 1u : 0u;
                const uint before = simd_prefix_exclusive_sum(hit);
                if (lane == 31) {
                    ink2_scan[sg] = before + hit;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int offset = base;
                int total = 0;
                for (uint s = 0; s < nsg; s++) {
                    offset += s < sg ? int(ink2_scan[s]) : 0;
                    total += int(ink2_scan[s]);
                }
                const int at = offset + int(before) - first;
                if (hit != 0 && at >= 0 && at < 64) {
                    ink2_pairs[at] = ushort(i);
                }
                base += total;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup const ushort* ink2_list = ink2_pairs;
        """

    /// The work item of a planned launch (above `planThreshold` pairs): one
    /// (expert, first pair, count) row of `items`, pairs listed in `order`.
    private static let plannedPreamble = """
        const int item = int(threadgroup_position_in_grid.y);
        const int expert = items[item * 3];
        if (expert < 0) {
            return;
        }
        const device int* ink2_list = order + items[item * 3 + 1];
        const int pairs = items[item * 3 + 2];
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        """

    /// The work item of a planned grouped GEMV: one (expert, first pair, count)
    /// row of `items`; `ink2_list` lists the expert's pairs in ascending order
    /// (`auto`: MLX binds a pair list of fewer than eight entries as `constant`).
    /// `PACK_W4` (packed `W=4` plans): 3-bit count at bits 7..9, pairs from bit 10.
    private static let plannedGroupPreamble = """
        const uint tid = thread_index_in_threadgroup;
        const uint nt = threads_per_threadgroup.x;
        const int ink2_iy = int(threadgroup_position_in_grid.y);
        uint ink2_pw = 0u;
        int expert = -1, pairs = 0, ink2_off = 0;
        if constexpr (PACK_PLAN) {
            (void)order;
            ink2_pw = uint(items[ink2_iy]);
            if constexpr (PACK_W4) {
                pairs = int((ink2_pw >> 7u) & 7u);
            } else {
                pairs = int((ink2_pw >> 7u) & 3u);
            }
            if (pairs == 0) {
                return;
            }
            expert = int(ink2_pw & 127u);
        } else {
            expert = items[ink2_iy * 3];
            if (expert < 0) {
                return;
            }
            ink2_off = items[ink2_iy * 3 + 1];
            pairs = items[ink2_iy * 3 + 2];
        }
        const auto ink2_list = ink2e_make_pair_list<PACK_PLAN, PACK_W4>(order, ink2_pw, ink2_off);
        """

    /// One simdgroup's MMA product of a work item's tile with RB blocks of
    /// eight pair columns, guarded by `if constexpr (MAXRB ...)` so small row
    /// counts never compile or allocate registers for larger RB tiles.
    private static func expertTileDispatch(
        lut: String = "ink2_lut", tbl: String = "FMT == 1 && TBLON"
    ) -> String {
        func call(_ rb: Int) -> String {
            "ink2_mma_tile<T, WT, FMT, K, SK, \(rb), \(tbl), OPT, PF>(x, src, pairs, row0, srow0, ink2_row_stride<FMT, K>(), ink2_scale_stride<FMT, K>(), lane, ks, mine, 8, \(lut));"
        }
        return """
            if constexpr (MAXRB == 1) {
                \(call(1))
            } else if (rb == 1) {
                \(call(1))
            } else if constexpr (MAXRB == 2) {
                \(call(2))
            } else if (rb == 2) {
                \(call(2))
            } else if constexpr (MAXRB == 4) {
                \(call(4))
            } else if (rb == 4) {
                \(call(4))
            } else {
                \(call(8))
            }
            """
    }

    /// The tiles' epilogue: the split-K partials of `buf` added in order, then
    /// gate/up rounded to T and the softcapped SwiGLU, or the down projection
    /// rounded to T.
    private static func expertTileEpilogue(up: Bool) -> String {
        up
            ? """
            for (int e = int(thread_index_in_threadgroup); e < NSG * cols * 4;
                 e += int(threads_per_threadgroup.x)) {
                const int i = e % 4;
                const int c = (e / 4) % cols;
                const int sn = e / (4 * cols);
                if (c >= pairs) {
                    continue;
                }
                const int firstRow = tile * 8 * NSG + sn * 8;
                const int nbs = min(firstRow, N - 8);
                if (nbs + 2 * i < firstRow) {
                    continue;
                }
                const int at = ((c / 8) * 8 + 2 * i) * 8 + (c % 8);
                float g = buf[sn * 64 * MAXRB + at];
                float u = buf[sn * 64 * MAXRB + at + 8];
                for (int s = 1; s < SK; s++) {
                    g += buf[(s * NSG + sn) * 64 * MAXRB + at];
                    u += buf[(s * NSG + sn) * 64 * MAXRB + at + 8];
                }
                g = float(static_cast<T>(g * inv));
                u = float(static_cast<T>(u * inv));
                const float gated = (metal::precise::tanh(g / caps[0]) * caps[0])
                    * (1.0f / (1.0f + metal::precise::exp(-g)));
                const float a = gated * (metal::precise::tanh(u / caps[1]) * caps[1]);
                out[size_t(ink2_list[c]) * (N / 2) + (nbs / 2 + i)] = static_cast<T>(a);
            }
            """
            : """
            for (int e = int(thread_index_in_threadgroup); e < NSG * cols * 8;
                 e += int(threads_per_threadgroup.x)) {
                const int nl = e % 8;
                const int c = (e / 8) % cols;
                const int sn = e / (8 * cols);
                if (c >= pairs) {
                    continue;
                }
                const int firstRow = tile * 8 * NSG + sn * 8;
                const int n = min(firstRow, N - 8) + nl;
                if (n < firstRow) {
                    continue;
                }
                const int at = ((c / 8) * 8 + nl) * 8 + (c % 8);
                float v = buf[sn * 64 * MAXRB + at];
                for (int s = 1; s < SK; s++) {
                    v += buf[(s * NSG + sn) * 64 * MAXRB + at];
                }
                out[size_t(ink2_list[c]) * N + n] = static_cast<T>(v * inv);
            }
            """
    }

    /// The MMA products of one work item and the epilogue: gate/up rounded to
    /// T as projection outputs, softcapped SwiGLU in FP32 rounded to T; or the
    /// down projection rounded to T.
    private static func expertSource(up: Bool, planned: Bool) -> String {
        let listType = planned ? "const device int*" : "threadgroup const ushort*"
        let epilogue = expertTileEpilogue(up: up)
        return (planned ? plannedPreamble : expertPreamble) + """

            const int ks = int(sg) % SK;
            const int ns = int(sg) / SK;
            const int tile = int(threadgroup_position_in_grid.x);
            threadgroup float buf[SK * NSG * 64 * MAXRB];
            threadgroup float2 ink2_lut[FMT == 1 && TBLON ? 256 : 1];
            if (FMT == 1 && TBLON) {
                ink2_fill_e2m1_table(ink2_lut, thread_index_in_threadgroup, threads_per_threadgroup.x);
            }
            threadgroup float* mine = buf + (ks * NSG + ns) * 64 * MAXRB;
            // The last tile of N shifts back to stay inside the expert's rows.
            const int nb = min(tile * 8 * NSG + ns * 8, N - 8);
            const size_t r0 = size_t(expert) * N + size_t(nb);
            const device WT* row0 = w + r0 * ink2_row_stride<FMT, K>();
            const device uchar* srow0 = sc + (FMT == 0 ? size_t(0) : r0 * ink2_scale_stride<FMT, K>());
            const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
            const ink2_rows_pairs<\(listType), \(up ? "TOPK" : "1")> src{ink2_list};
            const int rb = MAXRB == 1 ? 1 : (pairs <= 8 ? 1 : pairs <= 16 ? 2 : pairs <= 32 ? 4 : 8);
            \(expertTileDispatch())
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int cols = rb * 8;
            \(epilogue)
            """
    }

    private static let expertHeader = header

    /// Groups a step's (row, slot) pairs by expert once: `order` lists the pairs
    /// by ascending expert, then ascending pair; `items` has one (expert, first,
    /// count) row per chunk of up to 64 pairs, in that order, and expert -1
    /// past the last chunk. One threadgroup; thread (e, s) owns expert e on the
    /// s-th contiguous slice of the pairs.
    private static let planKernel = rowLimitedKernel(
        name: "inkling2_experts_plan",
        inputNames: ["idx"],
        outputNames: ["items", "order"],
        source: """
            constexpr int S = (1024 / E) > 0 ? (1024 / E) : 1;
            constexpr int EPL = (E + 31) / 32;
            threadgroup int ink2_slice[E * S];
            threadgroup int ink2_total[E];
            threadgroup int ink2_start[E];
            threadgroup int ink2_item[E];
            threadgroup int ink2_items;
            const int tid = int(thread_index_in_threadgroup);
            const int e = tid / S;
            const int s = tid % S;
            const int assignments = idx_shape[0] * TOPK;
            const int lo = (assignments * s) / S;
            const int hi = (assignments * (s + 1)) / S;
            if (e < E) {
                int c = 0;
                for (int i = lo; i < hi; i++) {
                    c += idx[i] == uint(e) ? 1 : 0;
                }
                ink2_slice[tid] = c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e < E && s == 0) {
                int t = 0;
                for (int j = 0; j < S; j++) {
                    t += ink2_slice[e * S + j];
                }
                ink2_total[e] = t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simdgroup_index_in_threadgroup == 0) {
                const int lane = int(thread_index_in_simdgroup);
                int pairs = 0;
                int chunks = 0;
                for (int j = 0; j < EPL; j++) {
                    const int x = lane * EPL + j;
                    const int t = x < E ? ink2_total[x] : 0;
                    pairs += t;
                    chunks += (t + 63) / 64;
                }
                int start = simd_prefix_exclusive_sum(pairs);
                int item = simd_prefix_exclusive_sum(chunks);
                for (int j = 0; j < EPL; j++) {
                    const int x = lane * EPL + j;
                    if (x < E) {
                        ink2_start[x] = start;
                        ink2_item[x] = item;
                        start += ink2_total[x];
                        item += (ink2_total[x] + 63) / 64;
                    }
                }
                if (lane == 31) {
                    ink2_items = item;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e < E) {
                int at = ink2_start[e];
                for (int j = 0; j < s; j++) {
                    at += ink2_slice[e * S + j];
                }
                for (int i = lo; i < hi; i++) {
                    if (idx[i] == uint(e)) {
                        order[at++] = i;
                    }
                }
                if (s == 0) {
                    const int t = ink2_total[e];
                    for (int q = 0; q * 64 < t; q++) {
                        const int row = ink2_item[e] + q;
                        items[row * 3] = e;
                        items[row * 3 + 1] = ink2_start[e] + q * 64;
                        items[row * 3 + 2] = min(64, t - q * 64);
                    }
                }
            }
            for (int row = ink2_items + tid; row < ITEMS; row += int(threads_per_threadgroup.x)) {
                items[row * 3] = -1;
                items[row * 3 + 1] = 0;
                items[row * 3 + 2] = 0;
            }
            """)

    /// Which one-row expert GEMVs run: 2 (default) shares each input load and
    /// decode between two weight rows per lane; 1 keeps one row per chain
    /// call. Same bits either way. `DARKBLOOM_INKLING2_EXPERT_GEMV`.
    nonisolated(unsafe) static var expertGemvVersion = Inkling2Env.int(
        "DARKBLOOM_INKLING2_EXPERT_GEMV", default: 2)
    /// Gate/up rows per lane of the version-2 GEMV: 1 (default: adjacent lane
    /// groups, 47 GPRs on M5 Max vs 99 GPRs for RU=2) or 2 (gate and up in one
    /// lane); same bits. `DARKBLOOM_INKLING2_EXPERT_UP_ROWS`.
    nonisolated(unsafe) static var expertUpRowsPerLane = Inkling2Env.int(
        "DARKBLOOM_INKLING2_EXPERT_UP_ROWS", default: 1)
    /// Steps of 2 to 8 rows run the grouped GEMVs (each selected expert's
    /// weights read once for all its pairs; the one-row bits) instead of the
    /// tiles. `DARKBLOOM_INKLING2_EXPERT_GROUP=0` keeps the tiles.
    nonisolated(unsafe) static var expertGroupGemv = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_EXPERT_GROUP", default: true)
    static let expertGroupMaxRows = 8
    /// Down-projection rows per lane of the version-2 GEMV (1 or 2; same bits).
    /// `DARKBLOOM_INKLING2_EXPERT_DOWN_ROWS`.
    nonisolated(unsafe) static var expertDownRowsPerLane = Inkling2Env.int(
        "DARKBLOOM_INKLING2_EXPERT_DOWN_ROWS", default: 1)

    /// NVFP4 banks of the version-2 one-row GEMVs and of the grouped GEMVs
    /// decode each k-slot pair from its raw byte right before its two FMAs,
    /// so a lane keeps the raw words instead of 32 decoded weights and 32
    /// widened inputs per row: the same products in the same order (tests
    /// compare both forms). `DARKBLOOM_INKLING2_EXPERT_INORDER=0` decodes each
    /// superblock first.
    nonisolated(unsafe) static var expertInOrderDecode = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_EXPERT_INORDER", default: true)
    /// Grouped GEMVs of 2 to 8 rows take their work items from one `plan`
    /// launch instead of gathering the pairs in every threadgroup (same
    /// chains, same bits). `DARKBLOOM_INKLING2_EXPERT_GROUP_PLAN=0` keeps the
    /// gathering in each threadgroup.
    nonisolated(unsafe) static var expertGroupPlanned = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_EXPERT_GROUP_PLAN", default: true)
    /// Gate/up rows per lane of the grouped GEMVs: 1 (gate and up rows in
    /// adjacent lane groups) or 2 (both rows in one lane); same bits. The
    /// one-row GEMV keeps its own choice (`expertUpRowsPerLane`).
    /// `DARKBLOOM_INKLING2_EXPERT_GROUP_UP_ROWS`.
    nonisolated(unsafe) static var expertGroupUpRowsPerLane = expertGroupKnob(
        "DARKBLOOM_INKLING2_EXPERT_GROUP_UP_ROWS", default: 1)
    /// Steps of 9 to 32 rows (a drafter verify window of several streams runs
    /// streams x window rows whose consecutive tokens share experts) run the
    /// mixed launches by default: planned grouped GEMVs that take each
    /// expert's pairs in blocks, with the work items of several pairs as MMA
    /// tiles in the same launch. Smaller steps keep the grouped GEMVs without
    /// blocks and larger ones the tiles. Every form runs the same chains per
    /// output: same bits. The five switches below choose the form.
    ///
    /// Pairs per block (1 to 4, to 8 with block form 1; 0: no blocks, the
    /// grouped GEMVs stop at 8 rows and the tiles take the rest): per block
    /// the lane reads its rows once more and runs the block's chains in the
    /// block form. `DARKBLOOM_INKLING2_EXPERT_GROUP_BLOCK`.
    nonisolated(unsafe) static var expertGroupBlock = Inkling2Env.int(
        "DARKBLOOM_INKLING2_EXPERT_GROUP_BLOCK", default: 4)
    /// How a block of the blocked grouped GEMVs runs NVFP4 weights: 1, every
    /// pair decoding its own weights in order (nothing decoded or widened
    /// kept in the lane); 2, each weight pair decoded once and the block's
    /// chains in turn (the block's input words kept in the lane); 3, a block of
    /// one pair the same way and a block of several pairs decode-first (the
    /// block's chains one after the other); 4 (default), a block of one pair
    /// the same way and a block of several pairs sharing each decoded weight
    /// pair with the inputs read from memory. `DARKBLOOM_INKLING2_EXPERT_GROUP_FORM`.
    nonisolated(unsafe) static var expertGroupBlockForm = Inkling2Env.int(
        "DARKBLOOM_INKLING2_EXPERT_GROUP_FORM", default: 2)
    /// Work items of this many pairs or more of the blocked grouped GEMVs run
    /// as MMA tiles inside the same launch (0: none): default 9 so verify
    /// windows of 2..8 rows (MTP-2 & M4 EcoTree) stay on zero-TG-memory grouped GEMV.
    /// `DARKBLOOM_INKLING2_EXPERT_GROUP_TILE_AT`.
    nonisolated(unsafe) static var expertGroupTileAt = expertGroupKnob(
        "DARKBLOOM_INKLING2_EXPERT_GROUP_TILE_AT", default: 9)
    /// Fewest rows of a step the blocked grouped GEMVs take: 2 (default, so
    /// verify windows of 2 to 8 rows share NVFP4/MXFP8 weight decodes across
    /// colliding pairs and dispatch >= tileAt pairs as MMA tiles).
    /// `DARKBLOOM_INKLING2_EXPERT_GROUP_FROM`.
    nonisolated(unsafe) static var expertGroupBlockFrom = expertGroupKnob(
        "DARKBLOOM_INKLING2_EXPERT_GROUP_FROM", default: 2)
    /// Most rows of a step the blocked grouped GEMVs take (the tiles take
    /// larger steps). `DARKBLOOM_INKLING2_EXPERT_GROUP_ROWS`.
    nonisolated(unsafe) static var expertGroupBlockRows = expertGroupKnob(
        "DARKBLOOM_INKLING2_EXPERT_GROUP_ROWS", default: 32)
    /// Superblock shift-register prefetch depth for 1-pair NVFP4 Sc5 chains
    /// (default 1 for both up and down via `DARKBLOOM_INKLING2_EXPERT_NP1_PF`;
    /// per-projection overrides `DARKBLOOM_INKLING2_NVFP4_SC5_UP_PF` / `_DN_PF`).
    nonisolated(unsafe) static var expertSc5UpPrefetch: Int = {
        let fallback = expertGroupKnob("DARKBLOOM_INKLING2_EXPERT_NP1_PF", default: 1)
        return expertGroupKnob("DARKBLOOM_INKLING2_NVFP4_SC5_UP_PF", default: fallback)
    }()
    nonisolated(unsafe) static var expertSc5DownPrefetch: Int = {
        let fallback = expertGroupKnob("DARKBLOOM_INKLING2_EXPERT_NP1_PF", default: 1)
        return expertGroupKnob(
            "DARKBLOOM_INKLING2_NVFP4_SC5_DN_PF",
            default: ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_EXPERT_NP1_PF"] == nil
                ? 0 : fallback)
    }()
    /// Multi-pair (`np == 2, 3`) direct-`float2` contiguous `uint4` optimization
    /// for NVFP4 Sc5 grouped GEMV (`DARKBLOOM_INKLING2_MOE_SC5_OPT`):
    /// 0 baseline, 1 unrolled interleaved `uint4` (`PF=0`), 2 (default, `PF=1`).
    nonisolated(unsafe) static var expertSc5MultiPairOpt: Int = expertGroupKnob(
        "DARKBLOOM_INKLING2_MOE_SC5_OPT", default: 2)
    /// NVFP4 packed scales: take the raw-scale fallback once per lane, before the K-loop, instead of
    /// testing for it in every iteration (`DARKBLOOM_INKLING2_MOE_SC5_SPLIT`, default 1; 0 = in the loop).
    nonisolated(unsafe) static var expertSc5Split: Bool =
        expertGroupKnob(
            "DARKBLOOM_INKLING2_MOE_SC5_SPLIT", default: 1) != 0
    /// Packed BF16 gate/up epilogues read both activation factors from the prompt pass's exact
    /// 65,536-entry tables instead of evaluating `tanh` twice and `exp` once
    /// (`DARKBLOOM_INKLING2_MOE_ACT_TABLE`, default 1; 0 = evaluate).
    nonisolated(unsafe) static var expertActTable: Bool =
        expertGroupKnob(
            "DARKBLOOM_INKLING2_MOE_ACT_TABLE", default: 1) != 0
    /// Multi-pair (`np == 2, 3`) compile-time decode + contiguous `uint4` load
    /// optimization for MXFP8 grouped GEMV (`DARKBLOOM_INKLING2_MOE_MXFP8_OPT`):
    /// 0 baseline, 1 unrolled interleaved `uint4` (`PF=0`), 2 (default, `PF=1`).
    nonisolated(unsafe) static var expertMxfp8MultiPairOpt: Int = expertGroupKnob(
        "DARKBLOOM_INKLING2_MOE_MXFP8_OPT", default: 2)
    /// Threadgroup size for zero-TG-memory planned grouped MoE GEMVs
    /// (`DARKBLOOM_INKLING2_MOE_GROUP_TG`, per-proj `_UP_TG`/`_DN_TG`: 32, 64, 128;
    /// `_UP_TG` defaults to 64 when `DARKBLOOM_INKLING2_D7_4 != 0`, else 32).
    nonisolated(unsafe) static var expertGroupUpThreads: Int = {
        let d74 = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_D7_4"] != "0"
        let raw = expertGroupKnob("DARKBLOOM_INKLING2_MOE_GROUP_TG", default: d74 ? 64 : 32)
        let val = expertGroupKnob("DARKBLOOM_INKLING2_MOE_UP_TG", default: raw)
        return [32, 64, 128].contains(val) ? val : 32
    }()
    nonisolated(unsafe) static var expertGroupDownThreads: Int = {
        let raw = expertGroupKnob("DARKBLOOM_INKLING2_MOE_GROUP_TG", default: 32)
        let val = expertGroupKnob("DARKBLOOM_INKLING2_MOE_DN_TG", default: raw)
        return [32, 64, 128].contains(val) ? val : 32
    }()
    /// Superblock prefetch depth for 1-pair MXFP8 Sc3 chains (gateUp default 1; down default 0).
    nonisolated(unsafe) static var expertMxSc3UpPrefetch = expertGroupKnob(
        "DARKBLOOM_INKLING2_MXFP8_SC3_UP_PF", default: 1)
    nonisolated(unsafe) static var expertMxSc3DownPrefetch = expertGroupKnob(
        "DARKBLOOM_INKLING2_MXFP8_SC3_DN_PF", default: 0)
    /// `rows == 1` serial NVFP4-sc4/sc5 + MXFP8-sc3/Pair6 decode (default on).
    static let expertGemv2Sc5Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_GEMV2_SC5"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    static let expertGemv2Sc5Threads: Int = {
        let v =
            Int(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_GEMV2_SC5_TG"] ?? "") ?? 64
        return [32, 64, 128].contains(v) ? v : 64
    }()
    /// 0-ULP `MX8-Pair6-CF1B` max active-expert bucket (`0` default off — `UE8M0-3b PF1=1` wins live M5 Max; `1` B<=1, `2` B<=2 opt-in).
    static let expertMxPair6MaxB: Int = {
        let v = Int(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MX8_PAIR6"] ?? "") ?? 0
        return max(0, min(2, v))
    }()
    /// Enable `MX8-Pair6-CF1B` on Down (`K = 1152`) as well as GateUp (`K = 2304`, default off).
    static let expertMxPair6Down: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MX8_PAIR6_DOWN"]?
            .lowercased()
        return raw.map { ["1", "true", "on", "yes"].contains($0) } ?? false
    }()
    /// Low-GPR `fusedDownPostSc5` prefetch override (`DARKBLOOM_INKLING2_FUSED_DOWN_SC5_PF=0|1|2`;
    /// unset defaults to `1` for `DT=16` `Halb-Kachel` [`93-94` GPR, `0 B` spill] and `0` for `DT=32` `TG=768`).
    static let fusedDownSc5PFOverride: Int? = {
        guard
            let v = Int(
                ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_FUSED_DOWN_SC5_PF"] ?? ""),
            (0 ... 2).contains(v)
        else { return nil }
        return v
    }()
    static var fusedDownSc5PF: Int { fusedDownSc5PFOverride ?? 0 }
    /// Low-GPR `fusedDownPostSc5` (`TG=768`) multi-pair opt (`1` default: drops `nwv` prefetch regs).
    static let fusedDownSc5Opt: Int = {
        guard
            let v = Int(
                ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_FUSED_DOWN_SC5_OPT"] ?? ""),
            (0 ... 2).contains(v)
        else { return 1 }
        return v
    }()
    /// `0-ULP` NVFP4 8-weight decode unpack (`DARKBLOOM_INKLING2_DEC_UNPACK=0|1`, default `1`):
    /// - `0`: baseline byte-at-a-time E2M1 pair decode (`b * 0x00200200u`).
    /// - `1`: 12-op shared-bias 8-weight unpack (`h8`) across `np = 1..4`.
    static let expertDecUnpack: Int =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DEC_UNPACK"] == "0" ? 0 : 1
    private static let expertUpPlane3 =
        expertGroupKnob("DARKBLOOM_INKLING2_MOE_UP_PLANE_LOCAL", default: 1) != 0
    /// `0-ULP` plane-streamed activation loads (`DARKBLOOM_INKLING2_MOE_PLANE_STREAM=0|1`, default `1`):
    /// extends `UP_PLANE3` (`np == 3` on `gateUp`) to `np == 1, 2, 3` across all `MAXP >= 2` NVFP4 SC5
    /// grouped experts (`gateUpSc5`, `fusedDownPostSc5`, `plannedDownGroupBlocksSc5`), keeping `MAXP == 1`
    /// (`gemv2Sc5`) and all FP32 FMA order bit-identical.
    private static let expertPlaneStream =
        expertGroupKnob("DARKBLOOM_INKLING2_MOE_PLANE_STREAM", default: 1) != 0

    /// `0-ULP` decode NVFP4 scale-word running right-shift (`INK2_DEC_SW_SHIFT=0|1`, default `1`):
    /// replaces per-iteration `it * 10` variable shifts in `ink2e_sc5_f2` with a running `sw >>= 10` (`8` for mode 2).
    static let expertDecSwShift: Bool = {
        let env = ProcessInfo.processInfo.environment
        let raw = (env["INK2_DEC_SW_SHIFT"] ?? env["DARKBLOOM_INKLING2_DEC_SW_SHIFT"])?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// `0-ULP` decode NVFP4 narrow `half2` weight-scale multiply (`DARKBLOOM_INKLING2_DEC_NARROW_MUL=0|1`, default `1`):
    /// multiplies unpacked `half2` E2M1 weights by exact FP16 `E4M3 * 128` scales (halving scale multiplies via F16x2
    /// and dropping `gateUp`/`fusedDown` register footprint from `108/102 -> 96 GPR` on `applegpu_g17s`) with exact
    /// power-of-2 epilogue `* 128.0f` (`0 B` extra RAM).
    static let expertDecNarrowMul: Bool = {
        let env = ProcessInfo.processInfo.environment
        let raw = (env["DARKBLOOM_INKLING2_DEC_NARROW_MUL"] ?? env["INK2_DEC_NARROW_MUL"])?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// Decode MoE `MX_U4` + `np==4` bitmask (`DARKBLOOM_INKLING2_MOE_R2_OPT`, default `4` = ON;
    /// set `0` for A/B): bit 4 = isolated `MX_U4` on MXFP8 Sc3 + upgraded `np==4` `uint4`/PF1 on NVFP4 & MXFP8.
    nonisolated(unsafe) static var expertMoeR2OptEnv = expertGroupKnob(
        "DARKBLOOM_INKLING2_MOE_R2_OPT", default: 4)
    @TaskLocal static var expertMoeR2OptOverride: Int? = nil
    static var expertMoeR2Opt: Int { expertMoeR2OptOverride ?? expertMoeR2OptEnv }
    /// `0-ULP` decode MoE descending-`cnt` router item ordering (`DARKBLOOM_INKLING2_MOE_R3_OPT`, default `4` = ON; set `0` for A/B).
    nonisolated(unsafe) static var expertMoeR3OptEnv = expertGroupKnob(
        "DARKBLOOM_INKLING2_MOE_R3_OPT", default: 4)
    @TaskLocal static var expertMoeR3OptOverride: Int? = nil
    static var expertMoeR3Opt: Int { expertMoeR3OptOverride ?? expertMoeR3OptEnv }
    /// `DARKBLOOM_INKLING2_MOE_SKIP_ZERO=0` keeps dead-row global zeroing on capture-gated unfused down launches.
    /// Default ON: `postMLPCapture1D/2D` strictly gates on `liveRows[0]` and never reads omitted rows (0-ULP).
    static let expertSkipDeadZeroEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_MOE_SKIP_ZERO"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()

    /// Values the grouped GEMVs' row and pair knobs take: gate/up rows per
    /// lane, the tile threshold (at most a work item's pairs), and the step
    /// rows of the blocks (up to the 64 rows the expert kernel tests run).
    static let expertGroupKnobRanges: [String: ClosedRange<Int>] = [
        "DARKBLOOM_INKLING2_EXPERT_GROUP_UP_ROWS": 1 ... 2,
        "DARKBLOOM_INKLING2_EXPERT_GROUP_TILE_AT": 0 ... pairsPerChunk,
        "DARKBLOOM_INKLING2_EXPERT_GROUP_FROM": 2 ... 64,
        "DARKBLOOM_INKLING2_EXPERT_GROUP_ROWS": expertGroupMaxRows ... 64,
        "DARKBLOOM_INKLING2_EXPERT_NP1_PF": 0 ... 2,
        "DARKBLOOM_INKLING2_NVFP4_SC5_UP_PF": 0 ... 2,
        "DARKBLOOM_INKLING2_NVFP4_SC5_DN_PF": 0 ... 2,
        "DARKBLOOM_INKLING2_MOE_SC5_OPT": 0 ... 2,
        "DARKBLOOM_INKLING2_MOE_SC5_SPLIT": 0 ... 1,
        "DARKBLOOM_INKLING2_MOE_ACT_TABLE": 0 ... 1,
        "DARKBLOOM_INKLING2_MOE_MXFP8_OPT": 0 ... 2,
        "DARKBLOOM_INKLING2_MOE_GROUP_TG": 32 ... 128,
        "DARKBLOOM_INKLING2_MOE_UP_TG": 32 ... 128,
        "DARKBLOOM_INKLING2_MOE_DN_TG": 32 ... 128,
        "DARKBLOOM_INKLING2_MXFP8_SC3_UP_PF": 0 ... 1,
        "DARKBLOOM_INKLING2_MXFP8_SC3_DN_PF": 0 ... 1,
        "DARKBLOOM_INKLING2_MOE_R2_OPT": 0 ... 7,
        "DARKBLOOM_INKLING2_MOE_R3_OPT": 0 ... 15,
    ]

    /// The knob `name` from `environment`, or `fallback` when it is unset,
    /// does not parse or is outside its `expertGroupKnobRanges` range.
    static func expertGroupKnob(
        _ name: String, default fallback: Int,
        environment: [String: String] = Inkling2Env.current
    ) -> Int {
        guard let value = Inkling2Env.int(name, environment: environment),
            expertGroupKnobRanges[name]?.contains(value) ?? false
        else { return fallback }
        return value
    }
    private static let expertPairDecodeEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_EXPERT_PAIR_DECODE"]
        .map { $0 == "1" } ?? false

    /// Helpers of the version-2 one-row kernels. Each lane runs split-K chain
    /// `ks` (superblocks ks, ks + SK, ...) of R weight rows at once: one wide
    /// load per row and superblock, the 32 input values loaded and widened
    /// once for all R rows, and the 32 FMAs per row in the tiles' k-slot
    /// order (`ink2_row_dot`). Operand casts are dropped: every weight and
    /// input value is exact in the operand type, so they are identities.
    static let expertsGemvHeader =
        header + "\n" + Inkling2MXPlane.header + "\n"
        + (expertPairDecodeEnabled ? "\n#define INK2E_FAST_PAIR_DECODE 1\n" : "")
        + (expertPlaneStream ? "\n#define INK2E_PLANE_STREAM 1\n" : "") + """

                        #ifdef INK2E_FAST_PAIR_DECODE
                        // Exact pair bit equations (0 mismatches across all 256 E2M1 / 65,536 E4M3 pairs).
                        inline uint ink2e_e2m1_pair_bits(uint x) {
                            return ((x & 0x1E001E00u) + 0x70007000u) & 0x8E008E00u;
                        }

                        inline float2 ink2e_e4m3_adjacent_pair(uint b) {
                            const uint h = ((((b << 7) | (b << 15)) & 0x7F807F80u) + 0x40004000u)
                                & 0xBF80BF80u;
                            return float2(as_type<half2>(h));
                        }
                        #endif

                        // Superblock s (32 values) of one stored row: NVFP4 16 bytes and
                        // two scale bytes, MXFP8 32 bytes and one, dense 32 elements.
                        template <typename WT, int FMT>
                        struct ink2e_sb {
                            uint4 q[FMT == 1 ? 1 : FMT == 2 ? 2 : int(sizeof(WT)) * 2];
                            uint s;
                        };

                        template <typename WT, int FMT>
                        inline ink2e_sb<WT, FMT> ink2e_load(
                            const device WT* row, const device uchar* srow, int s) {
                            constexpr int NQ = FMT == 1 ? 1 : FMT == 2 ? 2 : int(sizeof(WT)) * 2;
                            ink2e_sb<WT, FMT> r;
                            const device uint4* p = (const device uint4*)row + s * NQ;
                            #pragma unroll
                            for (int i = 0; i < NQ; i++) {
                                r.q[i] = p[i];
                            }
                            if constexpr (FMT == 1) {
                                r.s = uint(((const device ushort*)srow)[s]);
                            } else if constexpr (FMT == 2) {
                                r.s = uint(srow[s]);
                            } else {
                                r.s = 0u;
                            }
                            return r;
                        }

                        // Two E2M1 nibbles at bits 4p and 4p + 16 of t as FP32 times 2^-14
                        // (ink2_e2m1_pair(t >> 4p) without the shift).
                        template <int P>
                        inline float2 ink2e_e2m1_at(uint t) {
                            constexpr uint mag = 0x00070007u << (4 * P);
                            constexpr uint sgn = 0x00080008u << (4 * P);
                            uint h;
                            if constexpr (P == 3) {
                                h = ((t & mag) >> 3) | (t & sgn);
                            } else {
                                h = ((t & mag) << (9 - 4 * P)) | ((t & sgn) << (12 - 4 * P));
                            }
                            return float2(as_type<half2>(h));
                        }

                        // The superblock's 32 exact dequantized values in element order (no
                        // global scale): ink2_dequant8's values.
                        template <typename WT, int FMT>
                        inline void ink2e_decode(thread const ink2e_sb<WT, FMT>& r, thread float* v) {
                            if constexpr (FMT == 1) {
                                const float sa = ink2_e4m3_shifted(r.s & 0xFFu) * 4194304.0f;
                                const float sb = ink2_e4m3_shifted(r.s >> 8) * 4194304.0f;
                                const uint words[4] = {r.q[0].x, r.q[0].y, r.q[0].z, r.q[0].w};
                                #pragma unroll
                                for (int q = 0; q < 4; q++) {
                                    const uint t = words[q];
                                    const float s = q < 2 ? sa : sb;
                                    const float2 p0 = ink2e_e2m1_at<0>(t);
                                    const float2 p1 = ink2e_e2m1_at<1>(t);
                                    const float2 p2 = ink2e_e2m1_at<2>(t);
                                    const float2 p3 = ink2e_e2m1_at<3>(t);
                                    v[q * 8 + 0] = p0.x * s;
                                    v[q * 8 + 1] = p1.x * s;
                                    v[q * 8 + 2] = p2.x * s;
                                    v[q * 8 + 3] = p3.x * s;
                                    v[q * 8 + 4] = p0.y * s;
                                    v[q * 8 + 5] = p1.y * s;
                                    v[q * 8 + 6] = p2.y * s;
                                    v[q * 8 + 7] = p3.y * s;
                                }
                            } else if constexpr (FMT == 2) {
                                const float s = as_type<float>((r.s + 8u) << 23);
                                const uint words[8] = {
                                    r.q[0].x, r.q[0].y, r.q[0].z, r.q[0].w, r.q[1].x, r.q[1].y, r.q[1].z, r.q[1].w};
                                #pragma unroll
                                for (int q = 0; q < 8; q++) {
                                    const float2 a0 = ink2_e4m3_pair(words[q]);
                                    const float2 a1 = ink2_e4m3_pair(words[q] >> 8);
                                    v[q * 4 + 0] = a0.x * s;
                                    v[q * 4 + 1] = a1.x * s;
                                    v[q * 4 + 2] = a0.y * s;
                                    v[q * 4 + 3] = a1.y * s;
                                }
                            } else if constexpr (metal::is_same_v<WT, float>) {
                                #pragma unroll
                                for (int i = 0; i < 8; i++) {
                                    const float4 f = as_type<float4>(r.q[i]);
                                    v[i * 4 + 0] = f.x;
                                    v[i * 4 + 1] = f.y;
                                    v[i * 4 + 2] = f.z;
                                    v[i * 4 + 3] = f.w;
                                }
                            } else if constexpr (metal::is_same_v<WT, half>) {
                                #pragma unroll
                                for (int i = 0; i < 4; i++) {
                                    const float4 a = float4(as_type<half4>(r.q[i].xy));
                                    const float4 b = float4(as_type<half4>(r.q[i].zw));
                                    v[i * 8 + 0] = a.x;
                                    v[i * 8 + 1] = a.y;
                                    v[i * 8 + 2] = a.z;
                                    v[i * 8 + 3] = a.w;
                                    v[i * 8 + 4] = b.x;
                                    v[i * 8 + 5] = b.y;
                                    v[i * 8 + 6] = b.z;
                                    v[i * 8 + 7] = b.w;
                                }
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 4; i++) {
                                    const float4 a = float4(as_type<bfloat4>(r.q[i].xy));
                                    const float4 b = float4(as_type<bfloat4>(r.q[i].zw));
                                    v[i * 8 + 0] = a.x;
                                    v[i * 8 + 1] = a.y;
                                    v[i * 8 + 2] = a.z;
                                    v[i * 8 + 3] = a.w;
                                    v[i * 8 + 4] = b.x;
                                    v[i * 8 + 5] = b.y;
                                    v[i * 8 + 6] = b.z;
                                    v[i * 8 + 7] = b.w;
                                }
                            }
                        }

                        // Input values s * 32 .. s * 32 + 31 of one row as FP32.
                        template <typename T>
                        inline void ink2e_inputs(const device T* xr, int s, thread float* v) {
                            #pragma unroll
                            for (int b = 0; b < 4; b++) {
                                const ink2_v8 u = ink2_load8<T>(xr + s * 32 + b * 8);
                                v[b * 8 + 0] = u.lo.x;
                                v[b * 8 + 1] = u.lo.y;
                                v[b * 8 + 2] = u.lo.z;
                                v[b * 8 + 3] = u.lo.w;
                                v[b * 8 + 4] = u.hi.x;
                                v[b * 8 + 5] = u.hi.y;
                                v[b * 8 + 6] = u.hi.z;
                                v[b * 8 + 7] = u.hi.w;
                            }
                        }

                        // Input loader: one superblock's 32 values of a stored row as FP32
                        // (load32), or its raw words (two-byte T: eight values per uint4).
                        template <typename T>
                        struct ink2e_xdev {
                            const device T* xr;
                            inline void load32(int s, thread float* v) const { ink2e_inputs<T>(xr, s, v); }
                            inline void raw32(int s, thread uint4* u) const {
                                const device uint4* p = (const device uint4*)(xr + s * 32);
                                #pragma unroll
                                for (int b = 0; b < 4; b++) {
                                    u[b] = p[b];
                                }
                            }
                        };

                        // Component Q of a uint4 (Q a constant).
                        template <int Q>
                        inline uint ink2e_word(uint4 v) {
                            return Q == 0 ? v.x : Q == 1 ? v.y : Q == 2 ? v.z : v.w;
                        }

                        // Two two-byte values in one word widened to FP32, as ink2_load8 does.
                        template <typename T>
                        inline float2 ink2e_pair(uint w) {
                            if constexpr (metal::is_same_v<T, half>) {
                                return float2(as_type<half2>(w));
                            } else {
                                return float2(as_type<bfloat2>(w));
                            }
                        }

                        // The two E2M1 nibbles of byte J of t (elements 2J and 2J + 1) as
                        // FP32 times 2^-14 using one 32-bit multiply: x = (b<<21)|(b<<9)
                        // places magnitudes at bits 9..11, 25..27 and signs at bits 12, 28.
                        template <int J>
                        inline float2 ink2e_e2m1_byte(uint t) {
                            const uint b = (t >> (8 * J)) & 0xFFu;
                            const uint x = b * 0x00200200u;
                            #ifdef INK2E_FAST_PAIR_DECODE
                            const uint h = ink2e_e2m1_pair_bits(x);
                            #else
                            const uint h = (x & 0x0E000E00u) | ((x << 3) & 0x80008000u);
                            #endif
                            return float2(as_type<half2>(h));
                        }

                        // K-slot pair (J, Q) of one NVFP4 superblock for R rows against NB
                        // input rows (xr: four raw words per input row): each weight pair is
                        // decoded once into exact FP16 (every E2M1 * E4M3 product is exact in
                        // half), letting Apple GPU fma widen half directly with zero extra GPRs.
                        template <int J, int Q, typename T, typename WT, int R, int NB>
                        inline void ink2e_inorder_pairs(
                            thread const uint4* xr, thread const ink2e_sb<WT, 1>* cur, thread const float* sa,
                            thread const float* sb, thread float* acc) {
                            half2 w[R];
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                w[r] = half2(ink2e_e2m1_byte<J>(ink2e_word<Q>(cur[r].q[0]))
                                    * (Q < 2 ? sa[r] : sb[r]));
                            }
                            #pragma unroll
                            for (int p = 0; p < NB; p++) {
                                const float2 xv = ink2e_pair<T>(ink2e_word<J>(xr[p * 4 + Q]));
                                #pragma unroll
                                for (int r = 0; r < R; r++) {
                                    acc[p * R + r] = fma(float(w[r].x), xv.x, acc[p * R + r]);
                                    acc[p * R + r] = fma(float(w[r].y), xv.y, acc[p * R + r]);
                                }
                            }
                        }

                        // One NVFP4 superblock of R chains for each of NB input rows.
                        template <typename T, typename WT, int R, int NB>
                        inline void ink2e_inorder_block(
                            thread const uint4* xr, thread const ink2e_sb<WT, 1>* cur, thread float* acc) {
                            float sa[R];
                            float sb[R];
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                sa[r] = ink2_e4m3_shifted(cur[r].s & 0xFFu) * 4194304.0f;
                                sb[r] = ink2_e4m3_shifted(cur[r].s >> 8) * 4194304.0f;
                            }
                            ink2e_inorder_pairs<0, 0, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<0, 1, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<0, 2, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<0, 3, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<1, 0, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<1, 1, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<1, 2, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<1, 3, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<2, 0, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<2, 1, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<2, 2, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<2, 3, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<3, 0, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<3, 1, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<3, 2, T, WT, R, NB>(xr, cur, sa, sb, acc);
                            ink2e_inorder_pairs<3, 3, T, WT, R, NB>(xr, cur, sa, sb, acc);
                        }

                        // Two E4M3 bytes for k-slot pair (J, Q) of one MXFP8 superblock as
                        // FP32 times 2^-8 (ink2e_decode's values before the E8M0 block scale).
                        template <int J, int Q, typename WT>
                        inline float2 ink2e_mxfp8_pair(thread const ink2e_sb<WT, 2>& sb) {
                            constexpr int QVEC = Q / 2;
                            constexpr int QCOMP = (Q & 1) * 2 + (J / 2);
                            const uint w = ink2e_word<QCOMP>(sb.q[QVEC]);
                            #ifdef INK2E_FAST_PAIR_DECODE
                            return ink2e_e4m3_adjacent_pair((J & 1) ? w >> 16 : w & 0xFFFFu);
                            #else
                            const uint packed = (J & 1)
                                ? (((w >> 16) & 0x00FFu) | ((w >> 8) & 0xFF0000u))
                                : ((w & 0x00FFu) | ((w & 0xFF00u) << 8));
                            return ink2_e4m3_pair(packed);
                            #endif
                        }

                        // K-slot pair (J, Q) of one MXFP8 superblock for R rows against NB
                        // input rows in registers: each weight pair decoded once.
                        template <int J, int Q, typename T, typename WT, int R, int NB>
                        inline void ink2e_mxfp8_inorder_pairs(
                            thread const uint4* xr, thread const ink2e_sb<WT, 2>* cur, thread const float* sc,
                            thread float* acc) {
                            float2 w[R];
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                w[r] = ink2e_mxfp8_pair<J, Q, WT>(cur[r]) * sc[r];
                            }
                            #pragma unroll
                            for (int p = 0; p < NB; p++) {
                                const float2 xv = ink2e_pair<T>(ink2e_word<J>(xr[p * 4 + Q]));
                                #pragma unroll
                                for (int r = 0; r < R; r++) {
                                    acc[p * R + r] = fma(w[r].x, xv.x, acc[p * R + r]);
                                    acc[p * R + r] = fma(w[r].y, xv.y, acc[p * R + r]);
                                }
                            }
                        }

                        template <typename T, typename WT, int R, int NB>
                        inline void ink2e_mxfp8_inorder_block(
                            thread const uint4* xr, thread const ink2e_sb<WT, 2>* cur, thread float* acc) {
                            float sc[R];
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                sc[r] = as_type<float>((cur[r].s + 8u) << 23);
                            }
                            ink2e_mxfp8_inorder_pairs<0, 0, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<0, 1, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<0, 2, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<0, 3, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<1, 0, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<1, 1, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<1, 2, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<1, 3, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<2, 0, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<2, 1, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<2, 2, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<2, 3, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<3, 0, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<3, 1, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<3, 2, T, WT, R, NB>(xr, cur, sc, acc);
                            ink2e_mxfp8_inorder_pairs<3, 3, T, WT, R, NB>(xr, cur, sc, acc);
                        }

                        // Runtime-j E2M1 byte and MXFP8 pair decoders (bit-identical to the
                        // compile-time-J forms above) for the compact multi-pair loop.
                        inline float2 ink2e_e2m1_byte_j(uint t, int j) {
                            const uint b = (t >> (8 * j)) & 0xFFu;
                            const uint x = b * 0x00200200u;
                            #ifdef INK2E_FAST_PAIR_DECODE
                            const uint h = ink2e_e2m1_pair_bits(x);
                            #else
                            const uint h = (x & 0x0E000E00u) | ((x << 3) & 0x80008000u);
                            #endif
                            return float2(as_type<half2>(h));
                        }

                        template <typename WT>
                        inline float2 ink2e_mxfp8_pair_j(thread const ink2e_sb<WT, 2>& sb, int j, int q) {
                            const uint4 qv = (q < 2) ? sb.q[0] : sb.q[1];
                            const uint w = (j < 2) ? ((q & 1) ? qv.z : qv.x) : ((q & 1) ? qv.w : qv.y);
                            #ifdef INK2E_FAST_PAIR_DECODE
                            return ink2e_e4m3_adjacent_pair((j & 1) ? w >> 16 : w & 0xFFFFu);
                            #else
                            const uint packed = (j & 1)
                                ? (((w >> 16) & 0x00FFu) | ((w >> 8) & 0xFF0000u))
                                : ((w & 0x00FFu) | ((w & 0xFF00u) << 8));
                            return ink2_e4m3_pair(packed);
                            #endif
                        }

                        // Sub-block J of one 16-bit superblock dot product in k-slot order
                        // (matches ink2_row_chain / ink2_mma_tile bit for bit).
                        template <int J, typename T, typename WT>
                        inline float ink2e_router_j(thread const uint4* w4, thread const uint4* x4, float a) {
                            #pragma unroll
                            for (int q = 0; q < 4; q++) {
                                const float2 wv = ink2e_pair<WT>(ink2e_word<J>(w4[q]));
                                const float2 xv = ink2e_pair<T>(ink2e_word<J>(x4[q]));
                                a = fma(wv.x, xv.x, a);
                                a = fma(wv.y, xv.y, a);
                            }
                            return a;
                        }

                        // Chain `ks` of R consecutive stored rows (from `row0`) against one
                        // input row: acc[r] gets ink2_row_chain's value for row r.
                        template <typename T, typename XL, typename WT, int FMT, int K, int SK, int R, int IO>
                        inline void ink2e_chains(
                            XL xl, const device WT* row0, const device uchar* srow0, int ks, thread float* acc) {
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                acc[r] = 0.0f;
                            }
                            if (ks >= K / 32) {
                                return;
                            }
                            const size_t rs = ink2_row_stride<FMT, K>();
                            const size_t ss = FMT == 0 ? size_t(0) : ink2_scale_stride<FMT, K>();
                            ink2e_sb<WT, FMT> cur[R];
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                cur[r] = ink2e_load<WT, FMT>(row0 + r * rs, srow0 + r * ss, ks);
                            }
                            for (int s = ks; s < K / 32; s += SK) {
                                ink2e_sb<WT, FMT> nxt[R];
                                if (s + SK < K / 32) {
                                    #pragma unroll
                                    for (int r = 0; r < R; r++) {
                                        nxt[r] = ink2e_load<WT, FMT>(row0 + r * rs, srow0 + r * ss, s + SK);
                                    }
                                }
                                if constexpr (IO == 1 && FMT == 1 && sizeof(T) == 2) {
                                    uint4 xr[4];
                                    xl.raw32(s, xr);
                                    ink2e_inorder_block<T, WT, R, 1>(xr, cur, acc);
                                } else if constexpr (IO == 1 && FMT == 2 && sizeof(T) == 2) {
                                    uint4 xr[4];
                                    xl.raw32(s, xr);
                                    ink2e_mxfp8_inorder_block<T, WT, R, 1>(xr, cur, acc);
                                } else {
                                    float xv[32];
                                    xl.load32(s, xv);
                                    float wv[R][32];
                                    #pragma unroll
                                    for (int r = 0; r < R; r++) {
                                        ink2e_decode<WT, FMT>(cur[r], wv[r]);
                                    }
                                    #pragma unroll
                                    for (int j = 0; j < 4; j++) {
                                        #pragma unroll
                                        for (int c = 0; c < 8; c++) {
                                            const int k = (c / 2) * 8 + 2 * j + (c & 1);
                                            #pragma unroll
                                            for (int r = 0; r < R; r++) {
                                                acc[r] = fma(wv[r][k], xv[k], acc[r]);
                                            }
                                        }
                                    }
                                }
                                #pragma unroll
                                for (int r = 0; r < R; r++) {
                                    cur[r] = nxt[r];
                                }
                            }
                        }

                        // Compact multi-pair (np = 2..MAXP) K-loop reading inputs from L1
                        // memory (IO 4): keeping j = 0..3 as a rolled loop bounds scheduler
                        // hoisting so both M3 Ultra and M5 Max stay at <= 48 GPRs, 0 spill.
                        template <typename T, typename WT, int FMT, int K, int SK, int R, int MAXP>
                        inline void ink2e_group_mem_loop(
                            const device T* x, thread const uint* xoff, int np, const device WT* row0,
                            const device uchar* srow0, int ks, thread float* acc) {
                            #pragma unroll
                            for (int i = 0; i < MAXP * R; i++) {
                                acc[i] = 0.0f;
                            }
                            if (ks >= K / 32) {
                                return;
                            }
                            const size_t rs = ink2_row_stride<FMT, K>();
                            const size_t ss = ink2_scale_stride<FMT, K>();
                            ink2e_sb<WT, FMT> cur[R];
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                cur[r] = ink2e_load<WT, FMT>(row0 + r * rs, srow0 + r * ss, ks);
                            }
                            const device uint* xb = (const device uint*)x;
                            for (int s = ks; s < K / 32; s += SK) {
                                ink2e_sb<WT, FMT> nxt[R];
                                if (s + SK < K / 32) {
                                    #pragma unroll
                                    for (int r = 0; r < R; r++) {
                                        nxt[r] = ink2e_load<WT, FMT>(row0 + r * rs, srow0 + r * ss, s + SK);
                                    }
                                }
                                const device uint* xu = xb + size_t(s) * 16;
                                if constexpr (FMT == 1) {
                                    float sa[R], sb[R];
                                    #pragma unroll
                                    for (int r = 0; r < R; r++) {
                                        sa[r] = ink2_e4m3_shifted(cur[r].s & 0xFFu) * 4194304.0f;
                                        sb[r] = ink2_e4m3_shifted(cur[r].s >> 8) * 4194304.0f;
                                    }
                                    #pragma clang loop unroll(disable)
                                    for (int j = 0; j < 4; j++) {
                                        #pragma unroll
                                        for (int q = 0; q < 4; q++) {
                                            float2 wr[R];
                                            #pragma unroll
                                            for (int r = 0; r < R; r++) {
                                                const uint qw = q == 0 ? cur[r].q[0].x : q == 1 ? cur[r].q[0].y
                                                              : q == 2 ? cur[r].q[0].z : cur[r].q[0].w;
                                                wr[r] = ink2e_e2m1_byte_j(qw, j) * (q < 2 ? sa[r] : sb[r]);
                                            }
                                            #pragma unroll
                                            for (int p = 0; p < MAXP; p++) {
                                                if (p < np) {
                                                    const float2 xv = ink2e_pair<T>(xu[xoff[p] + q * 4 + j]);
                                                    #pragma unroll
                                                    for (int r = 0; r < R; r++) {
                                                        acc[p * R + r] = fma(wr[r].x, xv.x, acc[p * R + r]);
                                                        acc[p * R + r] = fma(wr[r].y, xv.y, acc[p * R + r]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    float sc[R];
                                    #pragma unroll
                                    for (int r = 0; r < R; r++) {
                                        sc[r] = as_type<float>((cur[r].s + 8u) << 23);
                                    }
                                    #pragma clang loop unroll(disable)
                                    for (int j = 0; j < 4; j++) {
                                        #pragma unroll
                                        for (int q = 0; q < 4; q++) {
                                            float2 wr[R];
                                            #pragma unroll
                                            for (int r = 0; r < R; r++) {
                                                wr[r] = ink2e_mxfp8_pair_j<WT>(cur[r], j, q) * sc[r];
                                            }
                                            #pragma unroll
                                            for (int p = 0; p < MAXP; p++) {
                                                if (p < np) {
                                                    const float2 xv = ink2e_pair<T>(xu[xoff[p] + q * 4 + j]);
                                                    #pragma unroll
                                                    for (int r = 0; r < R; r++) {
                                                        acc[p * R + r] = fma(wr[r].x, xv.x, acc[p * R + r]);
                                                        acc[p * R + r] = fma(wr[r].y, xv.y, acc[p * R + r]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                #pragma unroll
                                for (int r = 0; r < R; r++) {
                                    cur[r] = nxt[r];
                                }
                            }
                        }

                        // Register-lean IO 2 multi-pair K-loops: direct-float2 streaming for
                        // np == 1, interleaved-p direct-float2 for np = 2..4 (rolled-h uint2
                        // for NVFP4 np == 2, rolled-j uint for NVFP4 np = 3..4 and MXFP8
                        // np = 2..3) to maximize FMA ILP without half2 round-trips or p-loop
                        // switch overhead, staying <= 55 GPRs on p3 and <= 64 GPRs on p4.
                        template <typename T>
                        __attribute__((always_inline))
                        inline float ink2e_fma_f2(float2 wf, uint u, float a) {
                            const float2 xv = ink2e_pair<T>(u);
                            return fma(wf.y, xv.y, fma(wf.x, xv.x, a));
                        }

                        template <typename T, typename WT>
                        __attribute__((always_inline))
                        inline float ink2e_dot_nvfp4_stream_u4(
                            ink2e_sb<WT, 1> sb, const device uint4* xp, float a) {
                            const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                            const float sa = ink2_e4m3_shifted(sb.s & 0xFFu) * 4194304.0f;
                            const float sb_ = ink2_e4m3_shifted(sb.s >> 8) * 4194304.0f;
                            const uint q0 = sb.q[0].x, q1 = sb.q[0].y, q2 = sb.q[0].z, q3 = sb.q[0].w;
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<0>(q0) * sa, x0.x, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<0>(q1) * sa, x1.x, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<0>(q2) * sb_, x2.x, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<0>(q3) * sb_, x3.x, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<1>(q0) * sa, x0.y, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<1>(q1) * sa, x1.y, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<1>(q2) * sb_, x2.y, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<1>(q3) * sb_, x3.y, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<2>(q0) * sa, x0.z, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<2>(q1) * sa, x1.z, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<2>(q2) * sb_, x2.z, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<2>(q3) * sb_, x3.z, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<3>(q0) * sa, x0.w, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<3>(q1) * sa, x1.w, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<3>(q2) * sb_, x2.w, a);
                            a = ink2e_fma_f2<T>(ink2e_e2m1_byte<3>(q3) * sb_, x3.w, a);
                            return a;
                        }

                        template <typename T, typename WT, int K, int SK, int MAXP, int DIV, typename PL>
                        __attribute__((always_inline))
                        inline void ink2e_group_nvfp4_r1(
                            const device T* x, PL list, int np, const device WT* row, const device uchar* srow,
                            int ks, thread float* acc, int accStride) {
                            const device uint4* xb = (const device uint4*)x;
                            const uint o0 = (uint(list[0]) / uint(DIV)) * uint(K / 8);
                            if (np == 1) {
                                float a0 = 0.0f;
                                const device uint4* xp0 = xb + o0;
                                for (int s = ks; s < K / 32; s += SK) {
                                    a0 = ink2e_dot_nvfp4_stream_u4<T>(ink2e_load<WT, 1>(row, srow, s), xp0 + s * 4, a0);
                                }
                                acc[0] = a0;
                                return;
                            }
                            const uint o1 = (uint(list[1]) / uint(DIV)) * uint(K / 8);
                            if (MAXP == 2 || np == 2) {
                                float a0 = 0.0f, a1 = 0.0f;
                                const device uint2* x2_0 = (const device uint2*)(xb + o0);
                                const device uint2* x2_1 = (const device uint2*)(xb + o1);
                                for (int s = ks; s < K / 32; s += SK) {
                                    const ink2e_sb<WT, 1> sb0 = ink2e_load<WT, 1>(row, srow, s);
                                    const float sa = ink2_e4m3_shifted(sb0.s & 0xFFu) * 4194304.0f;
                                    const float sb_ = ink2_e4m3_shifted(sb0.s >> 8) * 4194304.0f;
                                    const uint q0 = sb0.q[0].x, q1 = sb0.q[0].y, q2 = sb0.q[0].z, q3 = sb0.q[0].w;
                                    #pragma clang loop unroll(disable)
                                    for (int h = 0; h < 2; h++) {
                                        const uint sh = h * 16;
                                        const uint r0 = q0 >> sh, r1 = q1 >> sh, r2 = q2 >> sh, r3 = q3 >> sh;
                                        const device uint2* p0 = x2_0 + s * 8 + h;
                                        const device uint2* p1 = x2_1 + s * 8 + h;
                                        const uint2 u00 = p0[0], u01 = p0[2], u02 = p0[4], u03 = p0[6];
                                        const uint2 u10 = p1[0], u11 = p1[2], u12 = p1[4], u13 = p1[6];
                                        float2 w;
                                        w = ink2e_e2m1_byte<0>(r0) * sa;  a0 = ink2e_fma_f2<T>(w, u00.x, a0); a1 = ink2e_fma_f2<T>(w, u10.x, a1);
                                        w = ink2e_e2m1_byte<0>(r1) * sa;  a0 = ink2e_fma_f2<T>(w, u01.x, a0); a1 = ink2e_fma_f2<T>(w, u11.x, a1);
                                        w = ink2e_e2m1_byte<0>(r2) * sb_; a0 = ink2e_fma_f2<T>(w, u02.x, a0); a1 = ink2e_fma_f2<T>(w, u12.x, a1);
                                        w = ink2e_e2m1_byte<0>(r3) * sb_; a0 = ink2e_fma_f2<T>(w, u03.x, a0); a1 = ink2e_fma_f2<T>(w, u13.x, a1);
                                        w = ink2e_e2m1_byte<1>(r0) * sa;  a0 = ink2e_fma_f2<T>(w, u00.y, a0); a1 = ink2e_fma_f2<T>(w, u10.y, a1);
                                        w = ink2e_e2m1_byte<1>(r1) * sa;  a0 = ink2e_fma_f2<T>(w, u01.y, a0); a1 = ink2e_fma_f2<T>(w, u11.y, a1);
                                        w = ink2e_e2m1_byte<1>(r2) * sb_; a0 = ink2e_fma_f2<T>(w, u02.y, a0); a1 = ink2e_fma_f2<T>(w, u12.y, a1);
                                        w = ink2e_e2m1_byte<1>(r3) * sb_; a0 = ink2e_fma_f2<T>(w, u03.y, a0); a1 = ink2e_fma_f2<T>(w, u13.y, a1);
                                    }
                                }
                                acc[0] = a0; acc[accStride] = a1;
                                return;
                            }
                            if constexpr (MAXP >= 3) {
                                const uint o2 = (uint(list[2]) / uint(DIV)) * uint(K / 8);
                                if (MAXP == 3 || np == 3) {
                                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                                    const device uint* x1_0 = (const device uint*)(xb + o0);
                                    const device uint* x1_1 = (const device uint*)(xb + o1);
                                    const device uint* x1_2 = (const device uint*)(xb + o2);
                                    for (int s = ks; s < K / 32; s += SK) {
                                        const ink2e_sb<WT, 1> sb0 = ink2e_load<WT, 1>(row, srow, s);
                                        const float sa = ink2_e4m3_shifted(sb0.s & 0xFFu) * 4194304.0f;
                                        const float sb_ = ink2_e4m3_shifted(sb0.s >> 8) * 4194304.0f;
                                        const uint q0 = sb0.q[0].x, q1 = sb0.q[0].y, q2 = sb0.q[0].z, q3 = sb0.q[0].w;
                                        #pragma clang loop unroll(disable)
                                        for (int j = 0; j < 4; j++) {
                                            const uint sh = j * 8;
                                            const device uint* p0 = x1_0 + s * 16 + j;
                                            const device uint* p1 = x1_1 + s * 16 + j;
                                            const device uint* p2 = x1_2 + s * 16 + j;
                                            float2 w;
                                            w = ink2e_e2m1_byte<0>(q0 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[0],  a0); a1 = ink2e_fma_f2<T>(w, p1[0],  a1); a2 = ink2e_fma_f2<T>(w, p2[0],  a2);
                                            w = ink2e_e2m1_byte<0>(q1 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[4],  a0); a1 = ink2e_fma_f2<T>(w, p1[4],  a1); a2 = ink2e_fma_f2<T>(w, p2[4],  a2);
                                            w = ink2e_e2m1_byte<0>(q2 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[8],  a0); a1 = ink2e_fma_f2<T>(w, p1[8],  a1); a2 = ink2e_fma_f2<T>(w, p2[8],  a2);
                                            w = ink2e_e2m1_byte<0>(q3 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[12], a0); a1 = ink2e_fma_f2<T>(w, p1[12], a1); a2 = ink2e_fma_f2<T>(w, p2[12], a2);
                                        }
                                    }
                                    acc[0] = a0; acc[accStride] = a1; acc[2 * accStride] = a2;
                                    return;
                                }
                            }
                            if constexpr (MAXP >= 4) {
                                const uint o2 = (uint(list[2]) / uint(DIV)) * uint(K / 8);
                                const uint o3 = (uint(list[3]) / uint(DIV)) * uint(K / 8);
                                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                                const device uint* x1_0 = (const device uint*)(xb + o0);
                                const device uint* x1_1 = (const device uint*)(xb + o1);
                                const device uint* x1_2 = (const device uint*)(xb + o2);
                                const device uint* x1_3 = (const device uint*)(xb + o3);
                                for (int s = ks; s < K / 32; s += SK) {
                                    const ink2e_sb<WT, 1> sb0 = ink2e_load<WT, 1>(row, srow, s);
                                    const float sa = ink2_e4m3_shifted(sb0.s & 0xFFu) * 4194304.0f;
                                    const float sb_ = ink2_e4m3_shifted(sb0.s >> 8) * 4194304.0f;
                                    const uint q0 = sb0.q[0].x, q1 = sb0.q[0].y, q2 = sb0.q[0].z, q3 = sb0.q[0].w;
                                    #pragma clang loop unroll(disable)
                                    for (int j = 0; j < 4; j++) {
                                        const uint sh = j * 8;
                                        const device uint* p0 = x1_0 + s * 16 + j;
                                        const device uint* p1 = x1_1 + s * 16 + j;
                                        const device uint* p2 = x1_2 + s * 16 + j;
                                        const device uint* p3 = x1_3 + s * 16 + j;
                                        float2 w;
                                        w = ink2e_e2m1_byte<0>(q0 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[0],  a0); a1 = ink2e_fma_f2<T>(w, p1[0],  a1); a2 = ink2e_fma_f2<T>(w, p2[0],  a2); a3 = ink2e_fma_f2<T>(w, p3[0],  a3);
                                        w = ink2e_e2m1_byte<0>(q1 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[4],  a0); a1 = ink2e_fma_f2<T>(w, p1[4],  a1); a2 = ink2e_fma_f2<T>(w, p2[4],  a2); a3 = ink2e_fma_f2<T>(w, p3[4],  a3);
                                        w = ink2e_e2m1_byte<0>(q2 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[8],  a0); a1 = ink2e_fma_f2<T>(w, p1[8],  a1); a2 = ink2e_fma_f2<T>(w, p2[8],  a2); a3 = ink2e_fma_f2<T>(w, p3[8],  a3);
                                        w = ink2e_e2m1_byte<0>(q3 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[12], a0); a1 = ink2e_fma_f2<T>(w, p1[12], a1); a2 = ink2e_fma_f2<T>(w, p2[12], a2); a3 = ink2e_fma_f2<T>(w, p3[12], a3);
                                    }
                                }
                                acc[0] = a0; acc[accStride] = a1; acc[2 * accStride] = a2; acc[3 * accStride] = a3;
                            }
                        }

                        template <int H, typename T, typename WT, int MAXP>
                        __attribute__((always_inline))
                        inline void ink2e_mxfp8_half_r1(
                            const device uint2* xbs, uint o0, uint o1, uint o2, uint o3, int np,
                            thread const ink2e_sb<WT, 2>& cur, float sc,
                            thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
                            constexpr int J0 = H * 2, J1 = H * 2 + 1;
                            const float2 w00 = ink2e_mxfp8_pair<J0, 0, WT>(cur) * sc;
                            const float2 w01 = ink2e_mxfp8_pair<J0, 1, WT>(cur) * sc;
                            const float2 w02 = ink2e_mxfp8_pair<J0, 2, WT>(cur) * sc;
                            const float2 w03 = ink2e_mxfp8_pair<J0, 3, WT>(cur) * sc;
                            const float2 w10 = ink2e_mxfp8_pair<J1, 0, WT>(cur) * sc;
                            const float2 w11 = ink2e_mxfp8_pair<J1, 1, WT>(cur) * sc;
                            const float2 w12 = ink2e_mxfp8_pair<J1, 2, WT>(cur) * sc;
                            const float2 w13 = ink2e_mxfp8_pair<J1, 3, WT>(cur) * sc;
                            #pragma clang loop unroll(disable)
                            for (int p = 0; p < np; p++) {
                                const uint off = (p == 0) ? o0 : (MAXP == 2 || p == 1) ? o1
                                               : (MAXP == 3 || p == 2) ? o2 : o3;
                                const device uint2* xp = xbs + off;
                                const uint2 u0 = xp[0], u1 = xp[2], u2 = xp[4], u3 = xp[6];
                                float a = (p == 0) ? a0 : (MAXP == 2 || p == 1) ? a1
                                        : (MAXP == 3 || p == 2) ? a2 : a3;
                                a = ink2e_fma_f2<T>(w00, u0.x, a); a = ink2e_fma_f2<T>(w01, u1.x, a);
                                a = ink2e_fma_f2<T>(w02, u2.x, a); a = ink2e_fma_f2<T>(w03, u3.x, a);
                                a = ink2e_fma_f2<T>(w10, u0.y, a); a = ink2e_fma_f2<T>(w11, u1.y, a);
                                a = ink2e_fma_f2<T>(w12, u2.y, a); a = ink2e_fma_f2<T>(w13, u3.y, a);
                                if (p == 0) a0 = a;
                                else if (MAXP == 2 || p == 1) a1 = a;
                                else if (MAXP == 3 || p == 2) a2 = a;
                                else a3 = a;
                            }
                        }

                        template <int J, typename T, typename WT>
                        __attribute__((always_inline))
                        inline void ink2e_mxfp8_dot2_j(
                            thread const ink2e_sb<WT, 2>& cur, float sc,
                            uint x00, uint x01, uint x02, uint x03,
                            uint x10, uint x11, uint x12, uint x13,
                            thread float& a0, thread float& a1) {
                            float2 w;
                            w = ink2e_mxfp8_pair<J, 0, WT>(cur) * sc; a0 = ink2e_fma_f2<T>(w, x00, a0); a1 = ink2e_fma_f2<T>(w, x10, a1);
                            w = ink2e_mxfp8_pair<J, 1, WT>(cur) * sc; a0 = ink2e_fma_f2<T>(w, x01, a0); a1 = ink2e_fma_f2<T>(w, x11, a1);
                            w = ink2e_mxfp8_pair<J, 2, WT>(cur) * sc; a0 = ink2e_fma_f2<T>(w, x02, a0); a1 = ink2e_fma_f2<T>(w, x12, a1);
                            w = ink2e_mxfp8_pair<J, 3, WT>(cur) * sc; a0 = ink2e_fma_f2<T>(w, x03, a0); a1 = ink2e_fma_f2<T>(w, x13, a1);
                        }

                        template <int J, typename T, typename WT>
                        __attribute__((always_inline))
                        inline void ink2e_mxfp8_dot3_j(
                            thread const ink2e_sb<WT, 2>& cur, float sc,
                            uint x00, uint x01, uint x02, uint x03,
                            uint x10, uint x11, uint x12, uint x13,
                            uint x20, uint x21, uint x22, uint x23,
                            thread float& a0, thread float& a1, thread float& a2) {
                            float2 w;
                            w = ink2e_mxfp8_pair<J, 0, WT>(cur) * sc; a0 = ink2e_fma_f2<T>(w, x00, a0); a1 = ink2e_fma_f2<T>(w, x10, a1); a2 = ink2e_fma_f2<T>(w, x20, a2);
                            w = ink2e_mxfp8_pair<J, 1, WT>(cur) * sc; a0 = ink2e_fma_f2<T>(w, x01, a0); a1 = ink2e_fma_f2<T>(w, x11, a1); a2 = ink2e_fma_f2<T>(w, x21, a2);
                            w = ink2e_mxfp8_pair<J, 2, WT>(cur) * sc; a0 = ink2e_fma_f2<T>(w, x02, a0); a1 = ink2e_fma_f2<T>(w, x12, a1); a2 = ink2e_fma_f2<T>(w, x22, a2);
                            w = ink2e_mxfp8_pair<J, 3, WT>(cur) * sc; a0 = ink2e_fma_f2<T>(w, x03, a0); a1 = ink2e_fma_f2<T>(w, x13, a1); a2 = ink2e_fma_f2<T>(w, x23, a2);
                        }

                        template <typename T, typename WT, int K, int SK, int MAXP, int DIV, int MXOPT, typename PL>
                        __attribute__((always_inline))
                        inline void ink2e_group_mxfp8_r1(
                            const device T* x, PL list, int np, const device WT* row, const device uchar* srow,
                            int ks, thread float* acc, int accStride) {
                            const device uint2* xb = (const device uint2*)x;
                            const uint o0 = (uint(list[0]) / uint(DIV)) * uint(K / 4);
                            const uint o1 = (uint(list[1]) / uint(DIV)) * uint(K / 4);
                            if (MAXP == 2 || np == 2) {
                                float a0 = 0.0f, a1 = 0.0f;
                                if constexpr (MXOPT >= 1) {
                                    const device uint4* xb4 = (const device uint4*)x;
                                    const uint u0 = (uint(list[0]) / uint(DIV)) * uint(K / 8);
                                    const uint u1 = (uint(list[1]) / uint(DIV)) * uint(K / 8);
                                    ink2e_sb<WT, 2> cur;
                                    if constexpr (MXOPT == 2) {
                                        if (ks < K / 32) { cur = ink2e_load<WT, 2>(row, srow, ks); }
                                    }
                                    for (int s = ks; s < K / 32; s += SK) {
                                        if constexpr (MXOPT == 1) { cur = ink2e_load<WT, 2>(row, srow, s); }
                                        ink2e_sb<WT, 2> nxt;
                                        if constexpr (MXOPT == 2) {
                                            if (s + SK < K / 32) { nxt = ink2e_load<WT, 2>(row, srow, s + SK); }
                                        }
                                        const float sc = as_type<float>((cur.s + 8u) << 23);
                                        const device uint4* p0 = xb4 + u0 + s * 4;
                                        const device uint4* p1 = xb4 + u1 + s * 4;
                                        const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                        const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                        ink2e_mxfp8_dot2_j<0, T, WT>(cur, sc, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, a0, a1);
                                        ink2e_mxfp8_dot2_j<1, T, WT>(cur, sc, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, a0, a1);
                                        ink2e_mxfp8_dot2_j<2, T, WT>(cur, sc, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, a0, a1);
                                        ink2e_mxfp8_dot2_j<3, T, WT>(cur, sc, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, a0, a1);
                                        if constexpr (MXOPT == 2) { cur = nxt; }
                                    }
                                } else {
                                    const device uint* x1_0 = (const device uint*)(xb + o0);
                                    const device uint* x1_1 = (const device uint*)(xb + o1);
                                    for (int s = ks; s < K / 32; s += SK) {
                                        const ink2e_sb<WT, 2> cur = ink2e_load<WT, 2>(row, srow, s);
                                        const float sc = as_type<float>((cur.s + 8u) << 23);
                                        #pragma clang loop unroll(disable)
                                        for (int j = 0; j < 4; j++) {
                                            const device uint* p0 = x1_0 + s * 16 + j;
                                            const device uint* p1 = x1_1 + s * 16 + j;
                                            float2 w;
                                            w = ink2e_mxfp8_pair_j<WT>(cur, j, 0) * sc; a0 = ink2e_fma_f2<T>(w, p0[0],  a0); a1 = ink2e_fma_f2<T>(w, p1[0],  a1);
                                            w = ink2e_mxfp8_pair_j<WT>(cur, j, 1) * sc; a0 = ink2e_fma_f2<T>(w, p0[4],  a0); a1 = ink2e_fma_f2<T>(w, p1[4],  a1);
                                            w = ink2e_mxfp8_pair_j<WT>(cur, j, 2) * sc; a0 = ink2e_fma_f2<T>(w, p0[8],  a0); a1 = ink2e_fma_f2<T>(w, p1[8],  a1);
                                            w = ink2e_mxfp8_pair_j<WT>(cur, j, 3) * sc; a0 = ink2e_fma_f2<T>(w, p0[12], a0); a1 = ink2e_fma_f2<T>(w, p1[12], a1);
                                        }
                                    }
                                }
                                acc[0] = a0; acc[accStride] = a1;
                                return;
                            }
                            if constexpr (MAXP >= 3) {
                                const uint o2 = (uint(list[2]) / uint(DIV)) * uint(K / 4);
                                if (MAXP == 3 || np == 3) {
                                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                                    if constexpr (MXOPT >= 1) {
                                        const device uint4* xb4 = (const device uint4*)x;
                                        const uint u0 = (uint(list[0]) / uint(DIV)) * uint(K / 8);
                                        const uint u1 = (uint(list[1]) / uint(DIV)) * uint(K / 8);
                                        const uint u2 = (uint(list[2]) / uint(DIV)) * uint(K / 8);
                                        ink2e_sb<WT, 2> cur;
                                        if constexpr (MXOPT == 2) {
                                            if (ks < K / 32) { cur = ink2e_load<WT, 2>(row, srow, ks); }
                                        }
                                        for (int s = ks; s < K / 32; s += SK) {
                                            if constexpr (MXOPT == 1) { cur = ink2e_load<WT, 2>(row, srow, s); }
                                            ink2e_sb<WT, 2> nxt;
                                            if constexpr (MXOPT == 2) {
                                                if (s + SK < K / 32) { nxt = ink2e_load<WT, 2>(row, srow, s + SK); }
                                            }
                                            const float sc = as_type<float>((cur.s + 8u) << 23);
                                            const device uint4* p0 = xb4 + u0 + s * 4;
                                            const device uint4* p1 = xb4 + u1 + s * 4;
                                            const device uint4* p2 = xb4 + u2 + s * 4;
                                            const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                            const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                            const uint4 x20 = p2[0], x21 = p2[1], x22 = p2[2], x23 = p2[3];
                                            ink2e_mxfp8_dot3_j<0, T, WT>(cur, sc, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, x20.x, x21.x, x22.x, x23.x, a0, a1, a2);
                                            ink2e_mxfp8_dot3_j<1, T, WT>(cur, sc, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, x20.y, x21.y, x22.y, x23.y, a0, a1, a2);
                                            ink2e_mxfp8_dot3_j<2, T, WT>(cur, sc, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, x20.z, x21.z, x22.z, x23.z, a0, a1, a2);
                                            ink2e_mxfp8_dot3_j<3, T, WT>(cur, sc, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, x20.w, x21.w, x22.w, x23.w, a0, a1, a2);
                                            if constexpr (MXOPT == 2) { cur = nxt; }
                                        }
                                    } else {
                                        const device uint* x1_0 = (const device uint*)(xb + o0);
                                        const device uint* x1_1 = (const device uint*)(xb + o1);
                                        const device uint* x1_2 = (const device uint*)(xb + o2);
                                        for (int s = ks; s < K / 32; s += SK) {
                                            const ink2e_sb<WT, 2> cur = ink2e_load<WT, 2>(row, srow, s);
                                            const float sc = as_type<float>((cur.s + 8u) << 23);
                                            #pragma clang loop unroll(disable)
                                            for (int j = 0; j < 4; j++) {
                                                const device uint* p0 = x1_0 + s * 16 + j;
                                                const device uint* p1 = x1_1 + s * 16 + j;
                                                const device uint* p2 = x1_2 + s * 16 + j;
                                                float2 w;
                                                w = ink2e_mxfp8_pair_j<WT>(cur, j, 0) * sc; a0 = ink2e_fma_f2<T>(w, p0[0],  a0); a1 = ink2e_fma_f2<T>(w, p1[0],  a1); a2 = ink2e_fma_f2<T>(w, p2[0],  a2);
                                                w = ink2e_mxfp8_pair_j<WT>(cur, j, 1) * sc; a0 = ink2e_fma_f2<T>(w, p0[4],  a0); a1 = ink2e_fma_f2<T>(w, p1[4],  a1); a2 = ink2e_fma_f2<T>(w, p2[4],  a2);
                                                w = ink2e_mxfp8_pair_j<WT>(cur, j, 2) * sc; a0 = ink2e_fma_f2<T>(w, p0[8],  a0); a1 = ink2e_fma_f2<T>(w, p1[8],  a1); a2 = ink2e_fma_f2<T>(w, p2[8],  a2);
                                                w = ink2e_mxfp8_pair_j<WT>(cur, j, 3) * sc; a0 = ink2e_fma_f2<T>(w, p0[12], a0); a1 = ink2e_fma_f2<T>(w, p1[12], a1); a2 = ink2e_fma_f2<T>(w, p2[12], a2);
                                            }
                                        }
                                    }
                                    acc[0] = a0; acc[accStride] = a1; acc[2 * accStride] = a2;
                                    return;
                                }
                            }
                            if constexpr (MAXP >= 4) {
                                const uint o2 = (uint(list[2]) / uint(DIV)) * uint(K / 4);
                                const uint o3 = (uint(list[3]) / uint(DIV)) * uint(K / 4);
                                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                                for (int s = ks; s < K / 32; s += SK) {
                                    const ink2e_sb<WT, 2> cur = ink2e_load<WT, 2>(row, srow, s);
                                    const float sc = as_type<float>((cur.s + 8u) << 23);
                                    const device uint2* xbs = xb + s * 8;
                                    ink2e_mxfp8_half_r1<0, T, WT, MAXP>(xbs, o0, o1, o2, o3, np, cur, sc, a0, a1, a2, a3);
                                    ink2e_mxfp8_half_r1<1, T, WT, MAXP>(xbs + 1, o0, o1, o2, o3, np, cur, sc, a0, a1, a2, a3);
                                }
                                acc[0] = a0; acc[accStride] = a1; acc[2 * accStride] = a2; acc[3 * accStride] = a3;
                            }
                        }

                        // One superblock of R chains for each of np input rows (of up to MAXP),
                        // the weights decoded first.
                        template <typename T, typename WT, int FMT, int K, int R, int MAXP, int DIV, typename PL>
                        inline void ink2e_first_block(
                            const device T* x, PL list, int np, int s, thread const ink2e_sb<WT, FMT>* cur,
                            thread float* acc) {
                            float wv[R][32];
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                ink2e_decode<WT, FMT>(cur[r], wv[r]);
                            }
                            #pragma unroll
                            for (int p = 0; p < MAXP; p++) {
                                if (p < np) {
                                    float xv[32];
                                    ink2e_inputs<T>(x + size_t(int(list[p]) / DIV) * K, s, xv);
                                    #pragma unroll
                                    for (int j = 0; j < 4; j++) {
                                        #pragma unroll
                                        for (int c = 0; c < 8; c++) {
                                            const int k = (c / 2) * 8 + 2 * j + (c & 1);
                                            #pragma unroll
                                            for (int r = 0; r < R; r++) {
                                                acc[p * R + r] = fma(wv[r][k], xv[k], acc[p * R + r]);
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Chain `ks` of R consecutive stored rows (from `row0`) against np
                        // pairs (of up to MAXP). np == 1 delegates straight to ink2e_chains;
                        // IO 4 / IO 2 hoist xoff and np outside the K-loop.
                        template <typename T, typename WT, int FMT, int K, int SK, int R, int MAXP, int DIV, int IO, typename PL>
                        inline void ink2e_group_chains(
                            const device T* x, PL list, int np, const device WT* row0, const device uchar* srow0,
                            int ks, thread float* acc) {
                            if constexpr (IO == 2 && FMT == 1 && sizeof(T) == 2 && MAXP >= 2 && MAXP <= 4) {
                                const size_t rs = ink2_row_stride<1, K>();
                                const size_t ss = ink2_scale_stride<1, K>();
                                #pragma unroll
                                for (int r = 0; r < R; r++) {
                                    ink2e_group_nvfp4_r1<T, WT, K, SK, MAXP, DIV>(
                                        x, list, np, row0 + r * rs, srow0 + r * ss, ks, acc + r, R);
                                }
                                return;
                            }
                            if (np == 1) {
                                ink2e_chains<T, ink2e_xdev<T>, WT, FMT, K, SK, R, (IO > 0 ? 1 : 0)>(
                                    ink2e_xdev<T>{x + size_t(int(list[0]) / DIV) * K}, row0, srow0, ks, acc);
                                return;
                            }
                            if constexpr (IO == 4 && (FMT == 1 || FMT == 2) && sizeof(T) == 2) {
                                if constexpr (MAXP >= 2) {
                                    uint xoff[MAXP];
                                    #pragma unroll
                                    for (int p = 0; p < MAXP; p++) {
                                        xoff[p] = uint(int(list[min(p, np - 1)]) / DIV) * uint(K / 2);
                                    }
                                    ink2e_group_mem_loop<T, WT, FMT, K, SK, R, MAXP>(
                                        x, xoff, np, row0, srow0, ks, acc);
                                }
                                return;
                            }
                            if constexpr ((IO == 2 || IO == 5 || IO == 6) && FMT == 2 && sizeof(T) == 2 && MAXP >= 2 && MAXP <= 4) {
                                const size_t rs = ink2_row_stride<2, K>();
                                const size_t ss = ink2_scale_stride<2, K>();
                                #pragma unroll
                                for (int r = 0; r < R; r++) {
                                    ink2e_group_mxfp8_r1<T, WT, K, SK, MAXP, DIV, (IO == 6 ? 2 : IO == 5 ? 1 : 0)>(
                                        x, list, np, row0 + r * rs, srow0 + r * ss, ks, acc + r, R);
                                }
                                return;
                            }
                            #pragma unroll
                            for (int p = 0; p < MAXP; p++) {
                                #pragma unroll
                                for (int r = 0; r < R; r++) {
                                    acc[p * R + r] = 0.0f;
                                }
                            }
                            if (ks >= K / 32) {
                                return;
                            }
                            const size_t rs = ink2_row_stride<FMT, K>();
                            const size_t ss = FMT == 0 ? size_t(0) : ink2_scale_stride<FMT, K>();
                            ink2e_sb<WT, FMT> cur[R];
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                cur[r] = ink2e_load<WT, FMT>(row0 + r * rs, srow0 + r * ss, ks);
                            }
                            for (int s = ks; s < K / 32; s += SK) {
                                ink2e_sb<WT, FMT> nxt[R];
                                if (s + SK < K / 32) {
                                    #pragma unroll
                                    for (int r = 0; r < R; r++) {
                                        nxt[r] = ink2e_load<WT, FMT>(row0 + r * rs, srow0 + r * ss, s + SK);
                                    }
                                }
                                if constexpr (IO == 1 && (FMT == 1 || FMT == 2) && sizeof(T) == 2) {
                                    #pragma unroll
                                    for (int p = 0; p < MAXP; p++) {
                                        if (p < np) {
                                            uint4 xr[4];
                                            ink2e_xdev<T>{x + size_t(int(list[p]) / DIV) * K}.raw32(s, xr);
                                            if constexpr (FMT == 1) {
                                                ink2e_inorder_block<T, WT, R, 1>(xr, cur, acc + p * R);
                                            } else {
                                                ink2e_mxfp8_inorder_block<T, WT, R, 1>(xr, cur, acc + p * R);
                                            }
                                        }
                                    }
                                } else {
                                    ink2e_first_block<T, WT, FMT, K, R, MAXP, DIV>(x, list, np, s, cur, acc);
                                }
                                #pragma unroll
                                for (int r = 0; r < R; r++) {
                                    cur[r] = nxt[r];
                                }
                            }
                        }

                        // Compact pair list: when PACK_PLAN is true, unpacks 3 x 5-bit pairs directly
                        // from one 32-bit expert descriptor word (bits 9..23; W4: 4 x 5-bit, bits 10..29)
                        // with zero `order` loads; otherwise indexes `order[off + i]` identically to the baseline plan.
                        template <bool PACK_PLAN, typename OrdT, bool W4 = false>
                        struct ink2e_pair_list {
                            const device OrdT* ord;
                            uint word;
                            int off;
                            __attribute__((always_inline)) inline int operator[](int i) const {
                                if constexpr (PACK_PLAN) {
                                    return int((word >> uint((W4 ? 10 : 9) + (off + i) * 5)) & 31u);
                                } else {
                                    return int(ord[off + i]);
                                }
                            }
                            __attribute__((always_inline)) inline ink2e_pair_list operator+(int d) const {
                                return { ord, word, off + d };
                            }
                        };
                        template <bool PACK_PLAN, typename OrdT, bool W4 = false>
                        struct ink2e_pair_list_const {
                            const constant OrdT* ord;
                            uint word;
                            int off;
                            __attribute__((always_inline)) inline int operator[](int i) const {
                                if constexpr (PACK_PLAN) {
                                    return int((word >> uint((W4 ? 10 : 9) + (off + i) * 5)) & 31u);
                                } else {
                                    return int(ord[off + i]);
                                }
                            }
                            __attribute__((always_inline)) inline ink2e_pair_list_const operator+(int d) const {
                                return { ord, word, off + d };
                            }
                        };
                        template <bool PACK_PLAN, bool W4 = false, typename OrdT>
                        __attribute__((always_inline)) inline ink2e_pair_list<PACK_PLAN, OrdT, W4> ink2e_make_pair_list(
                            const device OrdT* ord, uint word, int off
                        ) {
                            return { ord, word, off };
                        }
                        template <bool PACK_PLAN, bool W4 = false, typename OrdT>
                        __attribute__((always_inline)) inline ink2e_pair_list_const<PACK_PLAN, OrdT, W4> ink2e_make_pair_list(
                            const constant OrdT* ord, uint word, int off
                        ) {
                            return { ord, word, off };
                        }

                        // The tiles' input-row source for a work item's pair list in any
                        // address space (pair p reads row list[p] / DIV).
                        template <int DIV, typename PS>
                        inline ink2_rows_pairs<PS, DIV> ink2e_pairs_source(PS p) {
                            return ink2_rows_pairs<PS, DIV>{p};
                        }

                        // Lane `sub` == 0 of each group of SK adjacent lanes receives the
                        // chains added in order: ((c0 + c1) + c2) + ...
                        template <int SK>
                        inline float ink2e_chain_total(float v) {
                            float t = v;
                            #pragma unroll
                            for (int i = 1; i < SK; i++) {
                                t += simd_shuffle_down(v, ushort(i));
                            }
                            return t;
                        }

                        inline ushort ink2e_r_shuf_lane(uint baseLane, int r) {
                            return ushort(baseLane | uint(r & 1) | (uint(r & 2) << 2));
                        }

                        template <typename T>
                        inline void ink2e_r_mma_1pair(thread simdgroup_float8x8& acc, uint p, T u, T v) {
                            const vec<T, 2> q = as_type<vec<T, 2>>(p);
                            simdgroup_matrix<T, 8, 8> A, B;
                            A.thread_elements()[0] = q.x;
                            A.thread_elements()[1] = q.y;
                            B.thread_elements()[0] = u;
                            B.thread_elements()[1] = v;
                            simdgroup_multiply_accumulate(acc, A, B, acc);
                        }

                        inline void ink2e_cswap(
                            thread float& sa, thread float& sb, thread int& ea, thread int& eb) {
                            if (sb > sa || (sb == sa && eb < ea)) {
                                const float ts = sa; sa = sb; sb = ts;
                                const int te = ea; ea = eb; eb = te;
                            }
                        }

                        // Preloaded 5-bit packed NVFP4 scales (zero scale loads inside the K-loop).
                        // MODE 1 (K=2304): [E, N/4, 3, 32] uint32; MODE 3 (K=1152): [E, N/4, 48] uint32.
                        // MODE 6 (K=2304): MODE 2 tiles [E, N/4, 80] uint32 + a pool of MODE 1 words; it preloads
                        // the MODE 1 registers, so its K-loop is the MODE 1 loop.
                        struct ink2e_sc5_regs {
                            uint sw0, sw1, sw2, baseP1072;
                        };

                        // Six 4-bit fields (bits 4k..4k+3) to the MODE 1 5-bit positions 5k (k = 0..5).
                        __attribute__((always_inline))
                        inline uint m6_n4to5(uint m6_g) {
                            m6_g = (m6_g & 0x0000FFFFu) | ((m6_g & 0x00FF0000u) << 4);
                            m6_g = (m6_g & 0xFFFF00FFu) | ((m6_g & 0x0000FF00u) << 2);
                            return (m6_g & 0xF0FC3F0Fu) | ((m6_g & 0x0F03C0F0u) << 1);
                        }

                        template <int MODE>
                        __attribute__((always_inline))
                        inline ink2e_sc5_regs ink2e_sc5_preload(
                            const device uint* tileBase, uint rInTile, uint sub) {
                            ink2e_sc5_regs r;
                            const uint lane32 = (rInTile << 3) | sub;
                            if constexpr (MODE == 2) {
                                r.sw0 = tileBase[lane32];
                                r.sw1 = tileBase[32u + lane32];
                                const uint h16 = (tileBase[64u + (lane32 >> 1)] >> ((lane32 & 1u) << 4)) & 0xFFFFu;
                                r.sw2 = h16 & 0xFFu;
                                const uint baseCode = (h16 >> 8) & 0x3Fu;
                                r.baseP1072 = (baseCode == 63u) ? 0u : (baseCode + 64u + 1072u);
                            } else if constexpr (MODE == 1) {
                                const device uint* p = tileBase + lane32;
                                r.sw0 = p[0u];
                                r.sw1 = p[32u];
                                r.sw2 = p[64u];
                                const uint baseCode = (r.sw0 >> 30) | ((r.sw1 >> 28) & 0xCu)
                                    | ((r.sw2 >> 26) & 0x30u);
                                r.baseP1072 = (baseCode == 63u) ? 0u : (baseCode + 64u + 1072u);
                            } else if constexpr (MODE == 6) {
                                // Lane words as MODE 2. A lane with base code 63 holds MODE 1 sw0 in word 0 and, in
                                // word 1, the word offset from its tile to {sw1, sw2}; 0xFFFFFFFF = raw scales.
                                const uint m6_w0 = tileBase[lane32];
                                const uint m6_w1 = tileBase[32u + lane32];
                                const uint m6_h16 = (tileBase[64u + (lane32 >> 1)] >> ((lane32 & 1u) << 4)) & 0xFFFFu;
                                const uint m6_bc = (m6_h16 >> 8) & 0x3Fu;
                                if (m6_bc != 63u) {
                                    r.sw0 = m6_n4to5(m6_w0 & 0x00FFFFFFu);
                                    r.sw1 = m6_n4to5((m6_w0 >> 24) | ((m6_w1 & 0xFFFFu) << 8));
                                    r.sw2 = m6_n4to5((m6_w1 >> 16) | ((m6_h16 & 0xFFu) << 16));
                                    r.baseP1072 = m6_bc + 64u + 1072u;
                                } else if (m6_w1 != 0xFFFFFFFFu) {
                                    const device uint* m6_pool = tileBase + m6_w1;
                                    r.sw0 = m6_w0;
                                    r.sw1 = m6_pool[0];
                                    r.sw2 = m6_pool[1];
                                    const uint m6_code = (r.sw0 >> 30) | ((r.sw1 >> 28) & 0xCu)
                                        | ((r.sw2 >> 26) & 0x30u);
                                    r.baseP1072 = (m6_code == 63u) ? 0u : (m6_code + 64u + 1072u);
                                } else {
                                    r.sw0 = 0u;
                                    r.sw1 = 0u;
                                    r.sw2 = 0u;
                                    r.baseP1072 = 0u;
                                }
                            } else {
                                const uint w0 = tileBase[lane32];
                                const uint w1 = tileBase[32u + (rInTile << 2) + (sub & 3u)];
                                const uint my = (w0 >> 30) | ((w1 >> 28) & 0xCu);
                                const uint other = simd_shuffle_xor(my, 1u);
                                const uint baseCode = (sub & 1u)
                                    ? ((other & 0xFu) | ((my & 3u) << 4))
                                    : ((my & 0xFu) | ((other & 3u) << 4));
                                r.sw0 = w0;
                                r.sw1 = (sub < 4u) ? w1 : (w1 >> 20);
                                r.sw2 = 0u;
                                r.baseP1072 = (baseCode == 63u) ? 0u : (baseCode + 64u + 1072u);
                            }
                            return r;
                        }

                        template <int MODE, bool ALL_FIT = false, bool SW_SHIFT = false>
                        __attribute__((always_inline))
                        inline float2 ink2e_sc5_f2(
                            ink2e_sc5_regs sc, thread uint& sw, const device uchar* srow, int s, uint it) {
                            if constexpr (SW_SHIFT) {
                                if constexpr (!ALL_FIT) {
                                    if (__builtin_expect(sc.baseP1072 == 0u, 0)) {
                                        const uint s16 = uint(((const device ushort*)srow)[s]);
                                        return float2(
                                            ink2_e4m3_shifted(s16 & 0xFFu) * 4194304.0f,
                                            ink2_e4m3_shifted(s16 >> 8) * 4194304.0f);
                                    }
                                }
                                if constexpr (MODE == 2) {
                                    sw = (it == 4u) ? sc.sw1 : ((it == 8u) ? sc.sw2 : sw);
                                    const uint pair = sw;
                                    sw >>= 8u;
                                    return float2(
                                        as_type<float>((sc.baseP1072 + (pair & 15u)) << 20),
                                        as_type<float>((sc.baseP1072 + ((pair >> 4) & 15u)) << 20));
                                }
                                if constexpr (MODE == 1) {
                                    sw = (it == 3u) ? sc.sw1 : ((it == 6u) ? sc.sw2 : sw);
                                } else {
                                    sw = (it == 3u) ? sc.sw1 : sw;
                                }
                                const uint pair = sw;
                                sw >>= 10u;
                                return float2(
                                    as_type<float>((sc.baseP1072 + (pair & 31u)) << 20),
                                    as_type<float>((sc.baseP1072 + ((pair >> 5) & 31u)) << 20));
                            }
                            (void)sw;
                            if constexpr (ALL_FIT) {
                                if constexpr (MODE == 2) {
                                    const uint pair = (it < 4u)
                                        ? (sc.sw0 >> (it * 8u))
                                        : ((it < 8u) ? (sc.sw1 >> ((it - 4u) * 8u)) : sc.sw2);
                                    return float2(
                                        as_type<float>((sc.baseP1072 + (pair & 15u)) << 20),
                                        as_type<float>((sc.baseP1072 + ((pair >> 4) & 15u)) << 20));
                                }
                                uint pair;
                                if constexpr (MODE == 1) {
                                    const uint w = (it < 3u) ? sc.sw0 : (it < 6u) ? sc.sw1 : sc.sw2;
                                    const uint j = (it < 3u) ? it : (it < 6u) ? (it - 3u) : (it - 6u);
                                    pair = w >> (j * 10u);
                                } else {
                                    pair = (it < 3u) ? (sc.sw0 >> (it * 10u)) : (sc.sw1 >> ((it - 3u) * 10u));
                                }
                                return float2(
                                    as_type<float>((sc.baseP1072 + (pair & 31u)) << 20),
                                    as_type<float>((sc.baseP1072 + ((pair >> 5) & 31u)) << 20));
                            }
                            if (__builtin_expect(sc.baseP1072 != 0u, 1)) {
                                if constexpr (MODE == 2) {
                                    const uint pair = (it < 4u)
                                        ? (sc.sw0 >> (it * 8u))
                                        : ((it < 8u) ? (sc.sw1 >> ((it - 4u) * 8u)) : sc.sw2);
                                    return float2(
                                        as_type<float>((sc.baseP1072 + (pair & 15u)) << 20),
                                        as_type<float>((sc.baseP1072 + ((pair >> 4) & 15u)) << 20));
                                }
                                uint pair;
                                if constexpr (MODE == 1) {
                                    const uint w = (it < 3u) ? sc.sw0 : (it < 6u) ? sc.sw1 : sc.sw2;
                                    const uint j = (it < 3u) ? it : (it < 6u) ? (it - 3u) : (it - 6u);
                                    pair = w >> (j * 10u);
                                } else {
                                    pair = (it < 3u) ? (sc.sw0 >> (it * 10u)) : (sc.sw1 >> ((it - 3u) * 10u));
                                }
                                return float2(
                                    as_type<float>((sc.baseP1072 + (pair & 31u)) << 20),
                                    as_type<float>((sc.baseP1072 + ((pair >> 5) & 31u)) << 20));
                            }
                            const uint s16 = uint(((const device ushort*)srow)[s]);
                            return float2(
                                ink2_e4m3_shifted(s16 & 0xFFu) * 4194304.0f,
                                ink2_e4m3_shifted(s16 >> 8) * 4194304.0f);
                        }

                        // 12-op shared-bias (or 7-op bitrev-packed when DEC_BITREV=true) 8-weight E2M1 unpack
                        // per uint32 word (exact same 2^-14 FP16 bits as ink2e_e2m1_byte<0..3>, zero multiplies,
                        // preserves exact FP32 FMA order).
                        struct ink2e_e2m1_h8 {
                            half2 eu, ou, ev, ov;
                        };
                        template <bool DEC_BITREV = false>
                        __attribute__((always_inline))
                        inline ink2e_e2m1_h8 ink2e_unpack_h8(uint t) {
                            if constexpr (DEC_BITREV) {
                                const uint v = metal::reverse_bits(t);
                                return {
                                    as_type<half2>((t << 8) & 0x8e008e00u),
                                    as_type<half2>(t & 0x8e008e00u),
                                    as_type<half2>((v << 8) & 0x8e008e00u),
                                    as_type<half2>(v & 0x8e008e00u)
                                };
                            } else {
                                const uint u = ((t << 1) & 0x1e1e1e1eu) + 0x70707070u;
                                const uint v = ((t >> 3) & 0x1e1e1e1eu) + 0x70707070u;
                                return {
                                    as_type<half2>((u << 8) & 0x8e008e00u),
                                    as_type<half2>(u & 0x8e008e00u),
                                    as_type<half2>((v << 8) & 0x8e008e00u),
                                    as_type<half2>(v & 0x8e008e00u)
                                };
                            }
                        }
                        template <bool DEC_BITREV = false>
                        __attribute__((always_inline))
                        inline ink2e_e2m1_h8 ink2e_unpack_h8_hscale(uint t, half2 hs) {
                            if constexpr (DEC_BITREV) {
                                const uint v = metal::reverse_bits(t);
                                return {
                                    as_type<half2>((t << 8) & 0x8e008e00u) * hs,
                                    as_type<half2>(t & 0x8e008e00u) * hs,
                                    as_type<half2>((v << 8) & 0x8e008e00u) * hs,
                                    as_type<half2>(v & 0x8e008e00u) * hs
                                };
                            } else {
                                const uint u = ((t << 1) & 0x1e1e1e1eu) + 0x70707070u;
                                const uint v = ((t >> 3) & 0x1e1e1e1eu) + 0x70707070u;
                                return {
                                    as_type<half2>((u << 8) & 0x8e008e00u) * hs,
                                    as_type<half2>(u & 0x8e008e00u) * hs,
                                    as_type<half2>((v << 8) & 0x8e008e00u) * hs,
                                    as_type<half2>(v & 0x8e008e00u) * hs
                                };
                            }
                        }
                        __attribute__((always_inline))
                        inline half ink2e_e4m3_h128(uint b) {
                            return as_type<half>(ushort(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8))) * 32768.0h;
                        }
                        template <int MODE, bool ALL_FIT = false, bool SW_SHIFT = false>
                        __attribute__((always_inline))
                        inline half2 ink2e_sc5_h2(
                            ink2e_sc5_regs sc, thread uint& sw, const device uchar* srow, int s, uint it) {
                            if constexpr (!ALL_FIT) {
                                if (__builtin_expect(sc.baseP1072 == 0u, 0)) {
                                    const uint s16 = uint(((const device ushort*)srow)[s]);
                                    return half2(ink2e_e4m3_h128(s16 & 0xFFu), ink2e_e4m3_h128(s16 >> 8));
                                }
                            }
                            const uint baseP184 = sc.baseP1072 - 952u;
                            if constexpr (SW_SHIFT) {
                                if constexpr (MODE == 2) {
                                    sw = (it == 4u) ? sc.sw1 : ((it == 8u) ? sc.sw2 : sw);
                                    const uint pair = sw;
                                    sw >>= 8u;
                                    return half2(
                                        as_type<half>(ushort((baseP184 + (pair & 15u)) << 7)),
                                        as_type<half>(ushort((baseP184 + ((pair >> 4) & 15u)) << 7)));
                                }
                                if constexpr (MODE == 1) {
                                    sw = (it == 3u) ? sc.sw1 : ((it == 6u) ? sc.sw2 : sw);
                                } else {
                                    sw = (it == 3u) ? sc.sw1 : sw;
                                }
                                const uint pair = sw;
                                sw >>= 10u;
                                return half2(
                                    as_type<half>(ushort((baseP184 + (pair & 31u)) << 7)),
                                    as_type<half>(ushort((baseP184 + ((pair >> 5) & 31u)) << 7)));
                            }
                            (void)sw;
                            if constexpr (MODE == 2) {
                                const uint pair = (it < 4u)
                                    ? (sc.sw0 >> (it * 8u))
                                    : ((it < 8u) ? (sc.sw1 >> ((it - 4u) * 8u)) : sc.sw2);
                                return half2(
                                    as_type<half>(ushort((baseP184 + (pair & 15u)) << 7)),
                                    as_type<half>(ushort((baseP184 + ((pair >> 4) & 15u)) << 7)));
                            }
                            uint pair;
                            if constexpr (MODE == 1) {
                                const uint w = (it < 3u) ? sc.sw0 : (it < 6u) ? sc.sw1 : sc.sw2;
                                const uint j = (it < 3u) ? it : (it < 6u) ? (it - 3u) : (it - 6u);
                                pair = w >> (j * 10u);
                            } else {
                                pair = (it < 3u) ? (sc.sw0 >> (it * 10u)) : (sc.sw1 >> ((it - 3u) * 10u));
                            }
                            return half2(
                                as_type<half>(ushort((baseP184 + (pair & 31u)) << 7)),
                                as_type<half>(ushort((baseP184 + ((pair >> 5) & 31u)) << 7)));
                        }
                        template <int J>
                        __attribute__((always_inline))
                        inline float2 ink2e_h8_pair(ink2e_e2m1_h8 h) {
                            if constexpr (J == 0) return float2(float(h.eu.x), float(h.ev.x));
                            else if constexpr (J == 1) return float2(float(h.ou.x), float(h.ov.x));
                            else if constexpr (J == 2) return float2(float(h.eu.y), float(h.ev.y));
                            else return float2(float(h.ou.y), float(h.ov.y));
                        }
                        template <int J>
                        __attribute__((always_inline))
                        inline float2 ink2e_uv_pair(uint uu, uint vv) {
                            if constexpr (J == 0) {
                                return float2(float(as_type<half>(ushort((uu << 8) & 0x8e00u))),
                                              float(as_type<half>(ushort((vv << 8) & 0x8e00u))));
                            } else {
                                return float2(float(as_type<half>(ushort(uu & 0x8e00u))),
                                              float(as_type<half>(ushort(vv & 0x8e00u))));
                            }
                        }

                        template <typename T, int DEC_UNPACK = 0, bool DEC_BITREV = false>
                        __attribute__((always_inline))
                        inline float ink2e_dot_nvfp4_u4_f2(
                            uint4 wv, float2 sab, const device uint4* xp, float a) {
                            const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                            const float sa = sab.x, sb_ = sab.y;
                            if constexpr (DEC_UNPACK >= 1 || DEC_BITREV) {
                                const ink2e_e2m1_h8 h0 = ink2e_unpack_h8<DEC_BITREV>(wv.x), h1 = ink2e_unpack_h8<DEC_BITREV>(wv.y);
                                const ink2e_e2m1_h8 h2 = ink2e_unpack_h8<DEC_BITREV>(wv.z), h3 = ink2e_unpack_h8<DEC_BITREV>(wv.w);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h0) * sa,  x0.x, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h1) * sa,  x1.x, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h2) * sb_, x2.x, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h3) * sb_, x3.x, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h0) * sa,  x0.y, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h1) * sa,  x1.y, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h2) * sb_, x2.y, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h3) * sb_, x3.y, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h0) * sa,  x0.z, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h1) * sa,  x1.z, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h2) * sb_, x2.z, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h3) * sb_, x3.z, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h0) * sa,  x0.w, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h1) * sa,  x1.w, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h2) * sb_, x2.w, a);
                                a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h3) * sb_, x3.w, a);
                            } else {
                                const uint q0 = wv.x, q1 = wv.y, q2 = wv.z, q3 = wv.w;
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<0>(q0) * sa,  x0.x, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<0>(q1) * sa,  x1.x, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<0>(q2) * sb_, x2.x, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<0>(q3) * sb_, x3.x, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<1>(q0) * sa,  x0.y, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<1>(q1) * sa,  x1.y, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<1>(q2) * sb_, x2.y, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<1>(q3) * sb_, x3.y, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<2>(q0) * sa,  x0.z, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<2>(q1) * sa,  x1.z, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<2>(q2) * sb_, x2.z, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<2>(q3) * sb_, x3.z, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<3>(q0) * sa,  x0.w, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<3>(q1) * sa,  x1.w, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<3>(q2) * sb_, x2.w, a);
                                a = ink2e_fma_f2<T>(ink2e_e2m1_byte<3>(q3) * sb_, x3.w, a);
                            }
                            return a;
                        }

                        template <typename T, int DEC_UNPACK = 0, bool DEC_BITREV = false>
                        __attribute__((always_inline))
                        inline float ink2e_dot_nvfp4_plane_f2(
                            uint4 wv, float2 sab, const device uint4* xp, float a) {
                            const device uint* u0 = (const device uint*)xp;
                            const float sa = sab.x, sb_ = sab.y;
                            const ink2e_e2m1_h8 h0 = ink2e_unpack_h8<DEC_BITREV>(wv.x), h1 = ink2e_unpack_h8<DEC_BITREV>(wv.y);
                            const ink2e_e2m1_h8 h2 = ink2e_unpack_h8<DEC_BITREV>(wv.z), h3 = ink2e_unpack_h8<DEC_BITREV>(wv.w);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h0) * sa,  u0[0],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h1) * sa,  u0[4],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h2) * sb_, u0[8],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h3) * sb_, u0[12], a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h0) * sa,  u0[1],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h1) * sa,  u0[5],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h2) * sb_, u0[9],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h3) * sb_, u0[13], a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h0) * sa,  u0[2],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h1) * sa,  u0[6],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h2) * sb_, u0[10], a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h3) * sb_, u0[14], a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h0) * sa,  u0[3],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h1) * sa,  u0[7],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h2) * sb_, u0[11], a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h3) * sb_, u0[15], a);
                            return a;
                        }

                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot2_h8(
                            ink2e_e2m1_h8 h0, ink2e_e2m1_h8 h1, ink2e_e2m1_h8 h2, ink2e_e2m1_h8 h3,
                            float sa, float sb_,
                            uint x00, uint x01, uint x02, uint x03,
                            uint x10, uint x11, uint x12, uint x13,
                            thread float& a0, thread float& a1) {
                            float2 w;
                            w = ink2e_h8_pair<J>(h0) * sa;  a0 = ink2e_fma_f2<T>(w, x00, a0); a1 = ink2e_fma_f2<T>(w, x10, a1);
                            w = ink2e_h8_pair<J>(h1) * sa;  a0 = ink2e_fma_f2<T>(w, x01, a0); a1 = ink2e_fma_f2<T>(w, x11, a1);
                            w = ink2e_h8_pair<J>(h2) * sb_; a0 = ink2e_fma_f2<T>(w, x02, a0); a1 = ink2e_fma_f2<T>(w, x12, a1);
                            w = ink2e_h8_pair<J>(h3) * sb_; a0 = ink2e_fma_f2<T>(w, x03, a0); a1 = ink2e_fma_f2<T>(w, x13, a1);
                        }

                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot2_plane_h8(
                            ink2e_e2m1_h8 h0, ink2e_e2m1_h8 h1, ink2e_e2m1_h8 h2, ink2e_e2m1_h8 h3,
                            float sa, float sb_, const device uint* p0, const device uint* p1,
                            thread float& a0, thread float& a1) {
                            ink2e_nvfp4_dot2_h8<J, T>(h0, h1, h2, h3, sa, sb_,
                                p0[J], p0[J + 4], p0[J + 8], p0[J + 12],
                                p1[J], p1[J + 4], p1[J + 8], p1[J + 12], a0, a1);
                        }

                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot3_h8(
                            ink2e_e2m1_h8 h0, ink2e_e2m1_h8 h1, ink2e_e2m1_h8 h2, ink2e_e2m1_h8 h3,
                            float sa, float sb_,
                            uint x00, uint x01, uint x02, uint x03,
                            uint x10, uint x11, uint x12, uint x13,
                            uint x20, uint x21, uint x22, uint x23,
                            thread float& a0, thread float& a1, thread float& a2) {
                            float2 w;
                            w = ink2e_h8_pair<J>(h0) * sa;  a0 = ink2e_fma_f2<T>(w, x00, a0); a1 = ink2e_fma_f2<T>(w, x10, a1); a2 = ink2e_fma_f2<T>(w, x20, a2);
                            w = ink2e_h8_pair<J>(h1) * sa;  a0 = ink2e_fma_f2<T>(w, x01, a0); a1 = ink2e_fma_f2<T>(w, x11, a1); a2 = ink2e_fma_f2<T>(w, x21, a2);
                            w = ink2e_h8_pair<J>(h2) * sb_; a0 = ink2e_fma_f2<T>(w, x02, a0); a1 = ink2e_fma_f2<T>(w, x12, a1); a2 = ink2e_fma_f2<T>(w, x22, a2);
                            w = ink2e_h8_pair<J>(h3) * sb_; a0 = ink2e_fma_f2<T>(w, x03, a0); a1 = ink2e_fma_f2<T>(w, x13, a1); a2 = ink2e_fma_f2<T>(w, x23, a2);
                        }

                        // Load the three activation streams a plane at a time while keeping the packed weights live.
                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot3_plane_h8(
                            ink2e_e2m1_h8 h0, ink2e_e2m1_h8 h1, ink2e_e2m1_h8 h2, ink2e_e2m1_h8 h3,
                            float sa, float sb, const device uint* p0, const device uint* p1, const device uint* p2,
                            thread float& a0, thread float& a1, thread float& a2) {
                            ink2e_nvfp4_dot3_h8<J, T>(h0, h1, h2, h3, sa, sb,
                                p0[J], p0[J + 4], p0[J + 8], p0[J + 12],
                                p1[J], p1[J + 4], p1[J + 8], p1[J + 12],
                                p2[J], p2[J + 4], p2[J + 8], p2[J + 12], a0, a1, a2);
                        }

                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot4_h8(
                            ink2e_e2m1_h8 h0, ink2e_e2m1_h8 h1, ink2e_e2m1_h8 h2, ink2e_e2m1_h8 h3,
                            float sa, float sb_,
                            uint x00, uint x01, uint x02, uint x03,
                            uint x10, uint x11, uint x12, uint x13,
                            uint x20, uint x21, uint x22, uint x23,
                            uint x30, uint x31, uint x32, uint x33,
                            thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
                            float2 w;
                            w = ink2e_h8_pair<J>(h0) * sa;  a0 = ink2e_fma_f2<T>(w, x00, a0); a1 = ink2e_fma_f2<T>(w, x10, a1); a2 = ink2e_fma_f2<T>(w, x20, a2); a3 = ink2e_fma_f2<T>(w, x30, a3);
                            w = ink2e_h8_pair<J>(h1) * sa;  a0 = ink2e_fma_f2<T>(w, x01, a0); a1 = ink2e_fma_f2<T>(w, x11, a1); a2 = ink2e_fma_f2<T>(w, x21, a2); a3 = ink2e_fma_f2<T>(w, x31, a3);
                            w = ink2e_h8_pair<J>(h2) * sb_; a0 = ink2e_fma_f2<T>(w, x02, a0); a1 = ink2e_fma_f2<T>(w, x12, a1); a2 = ink2e_fma_f2<T>(w, x22, a2); a3 = ink2e_fma_f2<T>(w, x32, a3);
                            w = ink2e_h8_pair<J>(h3) * sb_; a0 = ink2e_fma_f2<T>(w, x03, a0); a1 = ink2e_fma_f2<T>(w, x13, a1); a2 = ink2e_fma_f2<T>(w, x23, a2); a3 = ink2e_fma_f2<T>(w, x33, a3);
                        }

                        template <typename T, bool DEC_BITREV = false>
                        __attribute__((always_inline))
                        inline float ink2e_dot_nvfp4_u4_h2(
                            uint4 wv, half2 hab, const device uint4* xp, float a) {
                            const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                            const half2 hsa = half2(hab.x), hsb = half2(hab.y);
                            const ink2e_e2m1_h8 h0 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.x, hsa);
                            const ink2e_e2m1_h8 h1 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.y, hsa);
                            const ink2e_e2m1_h8 h2 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.z, hsb);
                            const ink2e_e2m1_h8 h3 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.w, hsb);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h0), x0.x, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h1), x1.x, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h2), x2.x, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h3), x3.x, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h0), x0.y, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h1), x1.y, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h2), x2.y, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h3), x3.y, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h0), x0.z, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h1), x1.z, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h2), x2.z, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h3), x3.z, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h0), x0.w, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h1), x1.w, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h2), x2.w, a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h3), x3.w, a);
                            return a;
                        }

                        template <typename T, bool DEC_BITREV = false>
                        __attribute__((always_inline))
                        inline float ink2e_dot_nvfp4_plane_h2(
                            uint4 wv, half2 hab, const device uint4* xp, float a) {
                            const device uint* u0 = (const device uint*)xp;
                            const half2 hsa = half2(hab.x), hsb = half2(hab.y);
                            const ink2e_e2m1_h8 h0 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.x, hsa);
                            const ink2e_e2m1_h8 h1 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.y, hsa);
                            const ink2e_e2m1_h8 h2 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.z, hsb);
                            const ink2e_e2m1_h8 h3 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.w, hsb);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h0), u0[0],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h1), u0[4],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h2), u0[8],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<0>(h3), u0[12], a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h0), u0[1],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h1), u0[5],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h2), u0[9],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<1>(h3), u0[13], a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h0), u0[2],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h1), u0[6],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h2), u0[10], a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<2>(h3), u0[14], a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h0), u0[3],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h1), u0[7],  a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h2), u0[11], a);
                            a = ink2e_fma_f2<T>(ink2e_h8_pair<3>(h3), u0[15], a);
                            return a;
                        }

                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot2_nh8(
                            ink2e_e2m1_h8 h0, ink2e_e2m1_h8 h1, ink2e_e2m1_h8 h2, ink2e_e2m1_h8 h3,
                            uint x00, uint x01, uint x02, uint x03,
                            uint x10, uint x11, uint x12, uint x13,
                            thread float& a0, thread float& a1) {
                            float2 w;
                            w = ink2e_h8_pair<J>(h0); a0 = ink2e_fma_f2<T>(w, x00, a0); a1 = ink2e_fma_f2<T>(w, x10, a1);
                            w = ink2e_h8_pair<J>(h1); a0 = ink2e_fma_f2<T>(w, x01, a0); a1 = ink2e_fma_f2<T>(w, x11, a1);
                            w = ink2e_h8_pair<J>(h2); a0 = ink2e_fma_f2<T>(w, x02, a0); a1 = ink2e_fma_f2<T>(w, x12, a1);
                            w = ink2e_h8_pair<J>(h3); a0 = ink2e_fma_f2<T>(w, x03, a0); a1 = ink2e_fma_f2<T>(w, x13, a1);
                        }

                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot2_plane_nh8(
                            ink2e_e2m1_h8 h0, ink2e_e2m1_h8 h1, ink2e_e2m1_h8 h2, ink2e_e2m1_h8 h3,
                            const device uint* p0, const device uint* p1,
                            thread float& a0, thread float& a1) {
                            ink2e_nvfp4_dot2_nh8<J, T>(h0, h1, h2, h3,
                                p0[J], p0[J + 4], p0[J + 8], p0[J + 12],
                                p1[J], p1[J + 4], p1[J + 8], p1[J + 12], a0, a1);
                        }

                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot3_nh8(
                            ink2e_e2m1_h8 h0, ink2e_e2m1_h8 h1, ink2e_e2m1_h8 h2, ink2e_e2m1_h8 h3,
                            uint x00, uint x01, uint x02, uint x03,
                            uint x10, uint x11, uint x12, uint x13,
                            uint x20, uint x21, uint x22, uint x23,
                            thread float& a0, thread float& a1, thread float& a2) {
                            float2 w;
                            w = ink2e_h8_pair<J>(h0); a0 = ink2e_fma_f2<T>(w, x00, a0); a1 = ink2e_fma_f2<T>(w, x10, a1); a2 = ink2e_fma_f2<T>(w, x20, a2);
                            w = ink2e_h8_pair<J>(h1); a0 = ink2e_fma_f2<T>(w, x01, a0); a1 = ink2e_fma_f2<T>(w, x11, a1); a2 = ink2e_fma_f2<T>(w, x21, a2);
                            w = ink2e_h8_pair<J>(h2); a0 = ink2e_fma_f2<T>(w, x02, a0); a1 = ink2e_fma_f2<T>(w, x12, a1); a2 = ink2e_fma_f2<T>(w, x22, a2);
                            w = ink2e_h8_pair<J>(h3); a0 = ink2e_fma_f2<T>(w, x03, a0); a1 = ink2e_fma_f2<T>(w, x13, a1); a2 = ink2e_fma_f2<T>(w, x23, a2);
                        }

                        // The narrow-multiply 3-row dot with the activations read a plane at a time (as ink2e_nvfp4_dot3_plane_h8).
                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot3_plane_nh8(
                            ink2e_e2m1_h8 h0, ink2e_e2m1_h8 h1, ink2e_e2m1_h8 h2, ink2e_e2m1_h8 h3,
                            const device uint* p0, const device uint* p1, const device uint* p2,
                            thread float& a0, thread float& a1, thread float& a2) {
                            ink2e_nvfp4_dot3_nh8<J, T>(h0, h1, h2, h3,
                                p0[J], p0[J + 4], p0[J + 8], p0[J + 12],
                                p1[J], p1[J + 4], p1[J + 8], p1[J + 12],
                                p2[J], p2[J + 4], p2[J + 8], p2[J + 12], a0, a1, a2);
                        }

                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot4_nh8(
                            ink2e_e2m1_h8 h0, ink2e_e2m1_h8 h1, ink2e_e2m1_h8 h2, ink2e_e2m1_h8 h3,
                            uint x00, uint x01, uint x02, uint x03,
                            uint x10, uint x11, uint x12, uint x13,
                            uint x20, uint x21, uint x22, uint x23,
                            uint x30, uint x31, uint x32, uint x33,
                            thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
                            float2 w;
                            w = ink2e_h8_pair<J>(h0); a0 = ink2e_fma_f2<T>(w, x00, a0); a1 = ink2e_fma_f2<T>(w, x10, a1); a2 = ink2e_fma_f2<T>(w, x20, a2); a3 = ink2e_fma_f2<T>(w, x30, a3);
                            w = ink2e_h8_pair<J>(h1); a0 = ink2e_fma_f2<T>(w, x01, a0); a1 = ink2e_fma_f2<T>(w, x11, a1); a2 = ink2e_fma_f2<T>(w, x21, a2); a3 = ink2e_fma_f2<T>(w, x31, a3);
                            w = ink2e_h8_pair<J>(h2); a0 = ink2e_fma_f2<T>(w, x02, a0); a1 = ink2e_fma_f2<T>(w, x12, a1); a2 = ink2e_fma_f2<T>(w, x22, a2); a3 = ink2e_fma_f2<T>(w, x32, a3);
                            w = ink2e_h8_pair<J>(h3); a0 = ink2e_fma_f2<T>(w, x03, a0); a1 = ink2e_fma_f2<T>(w, x13, a1); a2 = ink2e_fma_f2<T>(w, x23, a2); a3 = ink2e_fma_f2<T>(w, x33, a3);
                        }

                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot2_j(
                            uint4 wv, float sa, float sb_,
                            uint x00, uint x01, uint x02, uint x03,
                            uint x10, uint x11, uint x12, uint x13,
                            thread float& a0, thread float& a1) {
                            float2 w;
                            w = ink2e_e2m1_byte<J>(wv.x) * sa;  a0 = ink2e_fma_f2<T>(w, x00, a0); a1 = ink2e_fma_f2<T>(w, x10, a1);
                            w = ink2e_e2m1_byte<J>(wv.y) * sa;  a0 = ink2e_fma_f2<T>(w, x01, a0); a1 = ink2e_fma_f2<T>(w, x11, a1);
                            w = ink2e_e2m1_byte<J>(wv.z) * sb_; a0 = ink2e_fma_f2<T>(w, x02, a0); a1 = ink2e_fma_f2<T>(w, x12, a1);
                            w = ink2e_e2m1_byte<J>(wv.w) * sb_; a0 = ink2e_fma_f2<T>(w, x03, a0); a1 = ink2e_fma_f2<T>(w, x13, a1);
                        }

                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot3_j(
                            uint4 wv, float sa, float sb_,
                            uint x00, uint x01, uint x02, uint x03,
                            uint x10, uint x11, uint x12, uint x13,
                            uint x20, uint x21, uint x22, uint x23,
                            thread float& a0, thread float& a1, thread float& a2) {
                            float2 w;
                            w = ink2e_e2m1_byte<J>(wv.x) * sa;  a0 = ink2e_fma_f2<T>(w, x00, a0); a1 = ink2e_fma_f2<T>(w, x10, a1); a2 = ink2e_fma_f2<T>(w, x20, a2);
                            w = ink2e_e2m1_byte<J>(wv.y) * sa;  a0 = ink2e_fma_f2<T>(w, x01, a0); a1 = ink2e_fma_f2<T>(w, x11, a1); a2 = ink2e_fma_f2<T>(w, x21, a2);
                            w = ink2e_e2m1_byte<J>(wv.z) * sb_; a0 = ink2e_fma_f2<T>(w, x02, a0); a1 = ink2e_fma_f2<T>(w, x12, a1); a2 = ink2e_fma_f2<T>(w, x22, a2);
                            w = ink2e_e2m1_byte<J>(wv.w) * sb_; a0 = ink2e_fma_f2<T>(w, x03, a0); a1 = ink2e_fma_f2<T>(w, x13, a1); a2 = ink2e_fma_f2<T>(w, x23, a2);
                        }

                        template <int J, typename T>
                        __attribute__((always_inline))
                        inline void ink2e_nvfp4_dot4_j(
                            uint4 wv, float sa, float sb_,
                            uint x00, uint x01, uint x02, uint x03,
                            uint x10, uint x11, uint x12, uint x13,
                            uint x20, uint x21, uint x22, uint x23,
                            uint x30, uint x31, uint x32, uint x33,
                            thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
                            float2 w;
                            w = ink2e_e2m1_byte<J>(wv.x) * sa;  a0 = ink2e_fma_f2<T>(w, x00, a0); a1 = ink2e_fma_f2<T>(w, x10, a1); a2 = ink2e_fma_f2<T>(w, x20, a2); a3 = ink2e_fma_f2<T>(w, x30, a3);
                            w = ink2e_e2m1_byte<J>(wv.y) * sa;  a0 = ink2e_fma_f2<T>(w, x01, a0); a1 = ink2e_fma_f2<T>(w, x11, a1); a2 = ink2e_fma_f2<T>(w, x21, a2); a3 = ink2e_fma_f2<T>(w, x31, a3);
                            w = ink2e_e2m1_byte<J>(wv.z) * sb_; a0 = ink2e_fma_f2<T>(w, x02, a0); a1 = ink2e_fma_f2<T>(w, x12, a1); a2 = ink2e_fma_f2<T>(w, x22, a2); a3 = ink2e_fma_f2<T>(w, x32, a3);
                            w = ink2e_e2m1_byte<J>(wv.w) * sb_; a0 = ink2e_fma_f2<T>(w, x03, a0); a1 = ink2e_fma_f2<T>(w, x13, a1); a2 = ink2e_fma_f2<T>(w, x23, a2); a3 = ink2e_fma_f2<T>(w, x33, a3);
                        }

                        template <int K, bool WTILE, typename WT>
                        __attribute__((always_inline))
                        inline const device WT* ink2e_sc5_weight_base(const device WT* w, size_t row, uint sub) {
                            if constexpr (WTILE) {
                                constexpr uint ROWS = K == 2304 ? 8 : 4;
                                constexpr uint WIDTH = K / 32 < 8 ? K / 32 : 8;
                                if constexpr (WIDTH < 8) sub = min(sub, WIDTH - 1);
                                return w + (row / ROWS) * ROWS * (K / 8) + ((row % ROWS) * WIDTH + sub) * 4;
                            }
                            return w + row * ink2_row_stride<1, K>();
                        }

                        template <int K, bool WTILE>
                        __attribute__((always_inline))
                        inline uint4 ink2e_sc5_weight(const device uint4* w, uint s, uint step, uint rowInTile) {
                            if constexpr (!WTILE) return w[s];
                            constexpr uint STRIDE = (K == 2304 ? 8 : 4) * 8;
                            constexpr uint FULL = (K / 32) / 8;
                            constexpr uint REM = (K / 32) % 8;
                            if constexpr (FULL != 0 && REM != 0) {
                                // The lane base assumes eight vectors per row. Remove the unused slots in the tail.
                                if (step == FULL) return w[FULL * STRIDE - rowInTile * (8 - REM)];
                            }
                            return w[step * STRIDE];
                        }

                        // Bit-identical NVFP4 R=1 grouped GEMV loop using preloaded 5-bit scales.
                        template <
                            typename T, typename WT, int K, int SK, int MAXP, int DIV, int MODE, int PF1,
                            int MPOPT, bool ALL_FIT = false, bool NP4_OPT = false, bool WTILE = false,
                            int DEC_UNPACK = 0, bool DEC_BITREV = false, bool SW_SHIFT = false, bool NARROW_MUL = false, bool UP_PLANE3 = false, typename PL>
                        __attribute__((always_inline))
                        inline void ink2e_group_nvfp4_sc5_loop(
                            const device T* x, PL list, int np, const device WT* row, const device uchar* srow,
                            ink2e_sc5_regs sc, int ks, thread float* acc, int accStride, uint rowInTile, uint4 firstWeight) {
                            const device uint4* xb = (const device uint4*)x;
                            const device uint4* wq = (const device uint4*)row;
                            #ifdef INK2E_PLANE_STREAM
                            constexpr bool PLANE_ALL = (MAXP >= 2);
                            #else
                            constexpr bool PLANE_ALL = false;
                            #endif
                            const uint o0 = (uint(list[0]) / uint(DIV)) * uint(K / 8);
                            if (np == 1) {
                                float a0 = 0.0f;
                                const device uint4* xp0 = xb + o0;
                                uint sw = sc.sw0;
                                if constexpr (PF1 > 0) {
                                    uint4 qw[PF1 + 1];
                                    #pragma unroll
                                    for (int p = 0; p < PF1; p++) {
                                        const int ps = ks + p * SK;
                                        if (ps < K / 32) {
                                            qw[p] = WTILE && p == 0 ? firstWeight : ink2e_sc5_weight<K, WTILE>(wq, ps, p, rowInTile);
                                        }
                                    }
                                    uint it = 0u;
                                    for (int s = ks; s < K / 32; s += SK, it++) {
                                        const int ns = s + PF1 * SK;
                                        if (ns < K / 32) {
                                            qw[PF1] = ink2e_sc5_weight<K, WTILE>(wq, ns, it + PF1, rowInTile);
                                        }
                                        if constexpr (NARROW_MUL && (DEC_UNPACK >= 1 || DEC_BITREV)) {
                                            if constexpr (PLANE_ALL) {
                                                a0 = ink2e_dot_nvfp4_plane_h2<T, DEC_BITREV>(
                                                    qw[0], ink2e_sc5_h2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it), xp0 + s * 4, a0);
                                            } else {
                                                a0 = ink2e_dot_nvfp4_u4_h2<T, DEC_BITREV>(
                                                    qw[0], ink2e_sc5_h2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it), xp0 + s * 4, a0);
                                            }
                                        } else if constexpr (PLANE_ALL && (DEC_UNPACK >= 1 || DEC_BITREV)) {
                                            a0 = ink2e_dot_nvfp4_plane_f2<T, DEC_UNPACK, DEC_BITREV>(
                                                qw[0], ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it), xp0 + s * 4, a0);
                                        } else {
                                            a0 = ink2e_dot_nvfp4_u4_f2<T, DEC_UNPACK, DEC_BITREV>(
                                                qw[0], ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it), xp0 + s * 4, a0);
                                        }
                                        #pragma unroll
                                        for (int p = 0; p < PF1; p++) {
                                            qw[p] = qw[p + 1];
                                        }
                                    }
                                } else {
                                    uint it = 0u;
                                    for (int s = ks; s < K / 32; s += SK, it++) {
                                        if constexpr (NARROW_MUL && (DEC_UNPACK >= 1 || DEC_BITREV)) {
                                            if constexpr (PLANE_ALL) {
                                                a0 = ink2e_dot_nvfp4_plane_h2<T, DEC_BITREV>(
                                                    ink2e_sc5_weight<K, WTILE>(wq, s, it, rowInTile), ink2e_sc5_h2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it), xp0 + s * 4, a0);
                                            } else {
                                                a0 = ink2e_dot_nvfp4_u4_h2<T, DEC_BITREV>(
                                                    ink2e_sc5_weight<K, WTILE>(wq, s, it, rowInTile), ink2e_sc5_h2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it), xp0 + s * 4, a0);
                                            }
                                        } else if constexpr (PLANE_ALL && (DEC_UNPACK >= 1 || DEC_BITREV)) {
                                            a0 = ink2e_dot_nvfp4_plane_f2<T, DEC_UNPACK, DEC_BITREV>(
                                                ink2e_sc5_weight<K, WTILE>(wq, s, it, rowInTile), ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it), xp0 + s * 4, a0);
                                        } else {
                                            a0 = ink2e_dot_nvfp4_u4_f2<T, DEC_UNPACK, DEC_BITREV>(
                                                ink2e_sc5_weight<K, WTILE>(wq, s, it, rowInTile), ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it), xp0 + s * 4, a0);
                                        }
                                    }
                                }
                                acc[0] = a0;
                                return;
                            }
                            const uint o1 = (uint(list[1]) / uint(DIV)) * uint(K / 8);
                            if (MAXP == 2 || np == 2) {
                                float a0 = 0.0f, a1 = 0.0f;
                                uint sw = sc.sw0;
                                if constexpr (MPOPT >= 1) {
                                    uint4 wv = (MPOPT == 2 && ks < K / 32) ? (WTILE ? firstWeight : wq[ks]) : uint4(0);
                                    uint it = 0u;
                                    for (int s = ks; s < K / 32; s += SK, it++) {
                                        if constexpr (MPOPT == 1) { wv = ink2e_sc5_weight<K, WTILE>(wq, s, it, rowInTile); }
                                        uint4 nwv;
                                        if constexpr (MPOPT == 2) {
                                            nwv = (s + SK < K / 32) ? ink2e_sc5_weight<K, WTILE>(wq, s + SK, it + 1, rowInTile) : uint4(0);
                                        }
                                        const device uint4* p0 = xb + o0 + s * 4;
                                        const device uint4* p1 = xb + o1 + s * 4;
                                        if constexpr (NARROW_MUL && (DEC_UNPACK >= 1 || DEC_BITREV)) {
                                            const half2 hab = ink2e_sc5_h2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it);
                                            const half2 hsa = half2(hab.x), hsb = half2(hab.y);
                                            const ink2e_e2m1_h8 h0 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.x, hsa), h1 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.y, hsa);
                                            const ink2e_e2m1_h8 h2 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.z, hsb), h3 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.w, hsb);
                                            if constexpr (PLANE_ALL) {
                                                const device uint* u0 = (const device uint*)p0;
                                                const device uint* u1 = (const device uint*)p1;
                                                ink2e_nvfp4_dot2_plane_nh8<0, T>(h0, h1, h2, h3, u0, u1, a0, a1);
                                                ink2e_nvfp4_dot2_plane_nh8<1, T>(h0, h1, h2, h3, u0, u1, a0, a1);
                                                ink2e_nvfp4_dot2_plane_nh8<2, T>(h0, h1, h2, h3, u0, u1, a0, a1);
                                                ink2e_nvfp4_dot2_plane_nh8<3, T>(h0, h1, h2, h3, u0, u1, a0, a1);
                                            } else {
                                                const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                                const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                                ink2e_nvfp4_dot2_nh8<0, T>(h0, h1, h2, h3, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, a0, a1);
                                                ink2e_nvfp4_dot2_nh8<1, T>(h0, h1, h2, h3, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, a0, a1);
                                                ink2e_nvfp4_dot2_nh8<2, T>(h0, h1, h2, h3, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, a0, a1);
                                                ink2e_nvfp4_dot2_nh8<3, T>(h0, h1, h2, h3, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, a0, a1);
                                            }
                                        } else if constexpr (PLANE_ALL && (DEC_UNPACK >= 1 || DEC_BITREV)) {
                                            const float2 sab = ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it);
                                            const float sa = sab.x, sb_ = sab.y;
                                            const ink2e_e2m1_h8 h0 = ink2e_unpack_h8<DEC_BITREV>(wv.x), h1 = ink2e_unpack_h8<DEC_BITREV>(wv.y);
                                            const ink2e_e2m1_h8 h2 = ink2e_unpack_h8<DEC_BITREV>(wv.z), h3 = ink2e_unpack_h8<DEC_BITREV>(wv.w);
                                            const device uint* u0 = (const device uint*)p0;
                                            const device uint* u1 = (const device uint*)p1;
                                            ink2e_nvfp4_dot2_plane_h8<0, T>(h0, h1, h2, h3, sa, sb_, u0, u1, a0, a1);
                                            ink2e_nvfp4_dot2_plane_h8<1, T>(h0, h1, h2, h3, sa, sb_, u0, u1, a0, a1);
                                            ink2e_nvfp4_dot2_plane_h8<2, T>(h0, h1, h2, h3, sa, sb_, u0, u1, a0, a1);
                                            ink2e_nvfp4_dot2_plane_h8<3, T>(h0, h1, h2, h3, sa, sb_, u0, u1, a0, a1);
                                        } else {
                                            const float2 sab = ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it);
                                            const float sa = sab.x, sb_ = sab.y;
                                            const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                            const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                            if constexpr (DEC_UNPACK >= 1 || DEC_BITREV) {
                                                const ink2e_e2m1_h8 h0 = ink2e_unpack_h8<DEC_BITREV>(wv.x), h1 = ink2e_unpack_h8<DEC_BITREV>(wv.y);
                                                const ink2e_e2m1_h8 h2 = ink2e_unpack_h8<DEC_BITREV>(wv.z), h3 = ink2e_unpack_h8<DEC_BITREV>(wv.w);
                                                ink2e_nvfp4_dot2_h8<0, T>(h0, h1, h2, h3, sa, sb_, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, a0, a1);
                                                ink2e_nvfp4_dot2_h8<1, T>(h0, h1, h2, h3, sa, sb_, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, a0, a1);
                                                ink2e_nvfp4_dot2_h8<2, T>(h0, h1, h2, h3, sa, sb_, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, a0, a1);
                                                ink2e_nvfp4_dot2_h8<3, T>(h0, h1, h2, h3, sa, sb_, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, a0, a1);
                                            } else {
                                                ink2e_nvfp4_dot2_j<0, T>(wv, sa, sb_, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, a0, a1);
                                                ink2e_nvfp4_dot2_j<1, T>(wv, sa, sb_, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, a0, a1);
                                                ink2e_nvfp4_dot2_j<2, T>(wv, sa, sb_, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, a0, a1);
                                                ink2e_nvfp4_dot2_j<3, T>(wv, sa, sb_, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, a0, a1);
                                            }
                                        }
                                        if constexpr (MPOPT == 2) { wv = nwv; }
                                    }
                                } else {
                                    const device uint2* x2_0 = (const device uint2*)(xb + o0);
                                    const device uint2* x2_1 = (const device uint2*)(xb + o1);
                                    uint it = 0u;
                                    for (int s = ks; s < K / 32; s += SK, it++) {
                                        const uint4 wv = ink2e_sc5_weight<K, WTILE>(wq, s, it, rowInTile);
                                        const float2 sab = ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it) * (NARROW_MUL ? (1.0f / 128.0f) : 1.0f);
                                        const float sa = sab.x, sb_ = sab.y;
                                        const uint q0 = wv.x, q1 = wv.y, q2 = wv.z, q3 = wv.w;
                                        const uint v0 = DEC_BITREV ? metal::reverse_bits(q0) : 0u;
                                        const uint v1 = DEC_BITREV ? metal::reverse_bits(q1) : 0u;
                                        const uint v2 = DEC_BITREV ? metal::reverse_bits(q2) : 0u;
                                        const uint v3 = DEC_BITREV ? metal::reverse_bits(q3) : 0u;
                                        #pragma clang loop unroll(disable)
                                        for (int h = 0; h < 2; h++) {
                                            const uint sh = h * 16;
                                            const uint r0 = q0 >> sh, r1 = q1 >> sh, r2 = q2 >> sh, r3 = q3 >> sh;
                                            const device uint2* p0 = x2_0 + s * 8 + h;
                                            const device uint2* p1 = x2_1 + s * 8 + h;
                                            const uint2 u00 = p0[0], u01 = p0[2], u02 = p0[4], u03 = p0[6];
                                            const uint2 u10 = p1[0], u11 = p1[2], u12 = p1[4], u13 = p1[6];
                                            float2 w;
                                            if constexpr (DEC_BITREV) {
                                                const uint rv0 = v0 >> sh, rv1 = v1 >> sh, rv2 = v2 >> sh, rv3 = v3 >> sh;
                                                w = ink2e_uv_pair<0>(r0, rv0) * sa;  a0 = ink2e_fma_f2<T>(w, u00.x, a0); a1 = ink2e_fma_f2<T>(w, u10.x, a1);
                                                w = ink2e_uv_pair<0>(r1, rv1) * sa;  a0 = ink2e_fma_f2<T>(w, u01.x, a0); a1 = ink2e_fma_f2<T>(w, u11.x, a1);
                                                w = ink2e_uv_pair<0>(r2, rv2) * sb_; a0 = ink2e_fma_f2<T>(w, u02.x, a0); a1 = ink2e_fma_f2<T>(w, u12.x, a1);
                                                w = ink2e_uv_pair<0>(r3, rv3) * sb_; a0 = ink2e_fma_f2<T>(w, u03.x, a0); a1 = ink2e_fma_f2<T>(w, u13.x, a1);
                                                w = ink2e_uv_pair<1>(r0, rv0) * sa;  a0 = ink2e_fma_f2<T>(w, u00.y, a0); a1 = ink2e_fma_f2<T>(w, u10.y, a1);
                                                w = ink2e_uv_pair<1>(r1, rv1) * sa;  a0 = ink2e_fma_f2<T>(w, u01.y, a0); a1 = ink2e_fma_f2<T>(w, u11.y, a1);
                                                w = ink2e_uv_pair<1>(r2, rv2) * sb_; a0 = ink2e_fma_f2<T>(w, u02.y, a0); a1 = ink2e_fma_f2<T>(w, u12.y, a1);
                                                w = ink2e_uv_pair<1>(r3, rv3) * sb_; a0 = ink2e_fma_f2<T>(w, u03.y, a0); a1 = ink2e_fma_f2<T>(w, u13.y, a1);
                                            } else {
                                                w = ink2e_e2m1_byte<0>(r0) * sa;  a0 = ink2e_fma_f2<T>(w, u00.x, a0); a1 = ink2e_fma_f2<T>(w, u10.x, a1);
                                                w = ink2e_e2m1_byte<0>(r1) * sa;  a0 = ink2e_fma_f2<T>(w, u01.x, a0); a1 = ink2e_fma_f2<T>(w, u11.x, a1);
                                                w = ink2e_e2m1_byte<0>(r2) * sb_; a0 = ink2e_fma_f2<T>(w, u02.x, a0); a1 = ink2e_fma_f2<T>(w, u12.x, a1);
                                                w = ink2e_e2m1_byte<0>(r3) * sb_; a0 = ink2e_fma_f2<T>(w, u03.x, a0); a1 = ink2e_fma_f2<T>(w, u13.x, a1);
                                                w = ink2e_e2m1_byte<1>(r0) * sa;  a0 = ink2e_fma_f2<T>(w, u00.y, a0); a1 = ink2e_fma_f2<T>(w, u10.y, a1);
                                                w = ink2e_e2m1_byte<1>(r1) * sa;  a0 = ink2e_fma_f2<T>(w, u01.y, a0); a1 = ink2e_fma_f2<T>(w, u11.y, a1);
                                                w = ink2e_e2m1_byte<1>(r2) * sb_; a0 = ink2e_fma_f2<T>(w, u02.y, a0); a1 = ink2e_fma_f2<T>(w, u12.y, a1);
                                                w = ink2e_e2m1_byte<1>(r3) * sb_; a0 = ink2e_fma_f2<T>(w, u03.y, a0); a1 = ink2e_fma_f2<T>(w, u13.y, a1);
                                            }
                                        }
                                    }
                                }
                                acc[0] = a0; acc[accStride] = a1;
                                return;
                            }
                            if constexpr (MAXP >= 3) {
                                const uint o2 = (uint(list[2]) / uint(DIV)) * uint(K / 8);
                                if (MAXP == 3 || np == 3) {
                                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                                    uint sw = sc.sw0;
                                    if constexpr (MPOPT >= 1) {
                                        uint4 wv = (MPOPT == 2 && ks < K / 32) ? (WTILE ? firstWeight : wq[ks]) : uint4(0);
                                        uint it = 0u;
                                        for (int s = ks; s < K / 32; s += SK, it++) {
                                            if constexpr (MPOPT == 1) { wv = ink2e_sc5_weight<K, WTILE>(wq, s, it, rowInTile); }
                                            uint4 nwv;
                                            if constexpr (MPOPT == 2) {
                                                nwv = (s + SK < K / 32) ? ink2e_sc5_weight<K, WTILE>(wq, s + SK, it + 1, rowInTile) : uint4(0);
                                            }
                                            const device uint4* p0 = xb + o0 + s * 4;
                                            const device uint4* p1 = xb + o1 + s * 4;
                                            const device uint4* p2 = xb + o2 + s * 4;
                                            if constexpr (NARROW_MUL && (DEC_UNPACK >= 1 || DEC_BITREV)) {
                                                const half2 hab = ink2e_sc5_h2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it);
                                                const half2 hsa = half2(hab.x), hsb = half2(hab.y);
                                                const ink2e_e2m1_h8 h0 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.x, hsa), h1 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.y, hsa);
                                                const ink2e_e2m1_h8 h2 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.z, hsb), h3 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.w, hsb);
                                                if constexpr (UP_PLANE3 || PLANE_ALL) {
                                                    // Both: the narrow-multiply arithmetic with the activations read a plane at a time (same values, same order).
                                                    const device uint* u0 = (const device uint*)p0;
                                                    const device uint* u1 = (const device uint*)p1;
                                                    const device uint* u2 = (const device uint*)p2;
                                                    ink2e_nvfp4_dot3_plane_nh8<0, T>(h0, h1, h2, h3, u0, u1, u2, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_plane_nh8<1, T>(h0, h1, h2, h3, u0, u1, u2, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_plane_nh8<2, T>(h0, h1, h2, h3, u0, u1, u2, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_plane_nh8<3, T>(h0, h1, h2, h3, u0, u1, u2, a0, a1, a2);
                                                } else {
                                                    const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                                    const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                                    const uint4 x20 = p2[0], x21 = p2[1], x22 = p2[2], x23 = p2[3];
                                                    ink2e_nvfp4_dot3_nh8<0, T>(h0, h1, h2, h3, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, x20.x, x21.x, x22.x, x23.x, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_nh8<1, T>(h0, h1, h2, h3, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, x20.y, x21.y, x22.y, x23.y, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_nh8<2, T>(h0, h1, h2, h3, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, x20.z, x21.z, x22.z, x23.z, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_nh8<3, T>(h0, h1, h2, h3, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, x20.w, x21.w, x22.w, x23.w, a0, a1, a2);
                                                }
                                            } else if constexpr ((UP_PLANE3 || PLANE_ALL) && (DEC_UNPACK >= 1 || DEC_BITREV)) {
                                                const float2 sab = ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it);
                                                const float sa = sab.x, sb_ = sab.y;
                                                const ink2e_e2m1_h8 h0 = ink2e_unpack_h8<DEC_BITREV>(wv.x), h1 = ink2e_unpack_h8<DEC_BITREV>(wv.y);
                                                const ink2e_e2m1_h8 h2 = ink2e_unpack_h8<DEC_BITREV>(wv.z), h3 = ink2e_unpack_h8<DEC_BITREV>(wv.w);
                                                const device uint* u0 = (const device uint*)p0;
                                                const device uint* u1 = (const device uint*)p1;
                                                const device uint* u2 = (const device uint*)p2;
                                                ink2e_nvfp4_dot3_plane_h8<0, T>(h0, h1, h2, h3, sa, sb_, u0, u1, u2, a0, a1, a2);
                                                ink2e_nvfp4_dot3_plane_h8<1, T>(h0, h1, h2, h3, sa, sb_, u0, u1, u2, a0, a1, a2);
                                                ink2e_nvfp4_dot3_plane_h8<2, T>(h0, h1, h2, h3, sa, sb_, u0, u1, u2, a0, a1, a2);
                                                ink2e_nvfp4_dot3_plane_h8<3, T>(h0, h1, h2, h3, sa, sb_, u0, u1, u2, a0, a1, a2);
                                            } else {
                                                const float2 sab = ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it);
                                                const float sa = sab.x, sb_ = sab.y;
                                                const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                                const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                                const uint4 x20 = p2[0], x21 = p2[1], x22 = p2[2], x23 = p2[3];
                                                if constexpr (DEC_UNPACK >= 1 || DEC_BITREV) {
                                                    const ink2e_e2m1_h8 h0 = ink2e_unpack_h8<DEC_BITREV>(wv.x), h1 = ink2e_unpack_h8<DEC_BITREV>(wv.y);
                                                    const ink2e_e2m1_h8 h2 = ink2e_unpack_h8<DEC_BITREV>(wv.z), h3 = ink2e_unpack_h8<DEC_BITREV>(wv.w);
                                                    ink2e_nvfp4_dot3_h8<0, T>(h0, h1, h2, h3, sa, sb_, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, x20.x, x21.x, x22.x, x23.x, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_h8<1, T>(h0, h1, h2, h3, sa, sb_, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, x20.y, x21.y, x22.y, x23.y, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_h8<2, T>(h0, h1, h2, h3, sa, sb_, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, x20.z, x21.z, x22.z, x23.z, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_h8<3, T>(h0, h1, h2, h3, sa, sb_, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, x20.w, x21.w, x22.w, x23.w, a0, a1, a2);
                                                } else {
                                                    ink2e_nvfp4_dot3_j<0, T>(wv, sa, sb_, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, x20.x, x21.x, x22.x, x23.x, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_j<1, T>(wv, sa, sb_, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, x20.y, x21.y, x22.y, x23.y, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_j<2, T>(wv, sa, sb_, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, x20.z, x21.z, x22.z, x23.z, a0, a1, a2);
                                                    ink2e_nvfp4_dot3_j<3, T>(wv, sa, sb_, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, x20.w, x21.w, x22.w, x23.w, a0, a1, a2);
                                                }
                                            }
                                            if constexpr (MPOPT == 2) { wv = nwv; }
                                        }
                                    } else {
                                        const device uint* x1_0 = (const device uint*)(xb + o0);
                                        const device uint* x1_1 = (const device uint*)(xb + o1);
                                        const device uint* x1_2 = (const device uint*)(xb + o2);
                                        uint it = 0u;
                                        for (int s = ks; s < K / 32; s += SK, it++) {
                                            const uint4 wv = ink2e_sc5_weight<K, WTILE>(wq, s, it, rowInTile);
                                            const float2 sab = ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it) * (NARROW_MUL ? (1.0f / 128.0f) : 1.0f);
                                            const float sa = sab.x, sb_ = sab.y;
                                            const uint q0 = wv.x, q1 = wv.y, q2 = wv.z, q3 = wv.w;
                                            const uint v0 = DEC_BITREV ? metal::reverse_bits(q0) : 0u;
                                            const uint v1 = DEC_BITREV ? metal::reverse_bits(q1) : 0u;
                                            const uint v2 = DEC_BITREV ? metal::reverse_bits(q2) : 0u;
                                            const uint v3 = DEC_BITREV ? metal::reverse_bits(q3) : 0u;
                                            #pragma clang loop unroll(disable)
                                            for (int j = 0; j < 4; j++) {
                                                const uint sh = j * 8;
                                                const device uint* p0 = x1_0 + s * 16 + j;
                                                const device uint* p1 = x1_1 + s * 16 + j;
                                                const device uint* p2 = x1_2 + s * 16 + j;
                                                float2 w;
                                                if constexpr (DEC_BITREV) {
                                                    w = ink2e_uv_pair<0>(q0 >> sh, v0 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[0],  a0); a1 = ink2e_fma_f2<T>(w, p1[0],  a1); a2 = ink2e_fma_f2<T>(w, p2[0],  a2);
                                                    w = ink2e_uv_pair<0>(q1 >> sh, v1 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[4],  a0); a1 = ink2e_fma_f2<T>(w, p1[4],  a1); a2 = ink2e_fma_f2<T>(w, p2[4],  a2);
                                                    w = ink2e_uv_pair<0>(q2 >> sh, v2 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[8],  a0); a1 = ink2e_fma_f2<T>(w, p1[8],  a1); a2 = ink2e_fma_f2<T>(w, p2[8],  a2);
                                                    w = ink2e_uv_pair<0>(q3 >> sh, v3 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[12], a0); a1 = ink2e_fma_f2<T>(w, p1[12], a1); a2 = ink2e_fma_f2<T>(w, p2[12], a2);
                                                } else {
                                                    w = ink2e_e2m1_byte<0>(q0 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[0],  a0); a1 = ink2e_fma_f2<T>(w, p1[0],  a1); a2 = ink2e_fma_f2<T>(w, p2[0],  a2);
                                                    w = ink2e_e2m1_byte<0>(q1 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[4],  a0); a1 = ink2e_fma_f2<T>(w, p1[4],  a1); a2 = ink2e_fma_f2<T>(w, p2[4],  a2);
                                                    w = ink2e_e2m1_byte<0>(q2 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[8],  a0); a1 = ink2e_fma_f2<T>(w, p1[8],  a1); a2 = ink2e_fma_f2<T>(w, p2[8],  a2);
                                                    w = ink2e_e2m1_byte<0>(q3 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[12], a0); a1 = ink2e_fma_f2<T>(w, p1[12], a1); a2 = ink2e_fma_f2<T>(w, p2[12], a2);
                                                }
                                            }
                                        }
                                    }
                                    acc[0] = a0; acc[accStride] = a1; acc[2 * accStride] = a2;
                                    return;
                                }
                            }
                            if constexpr (MAXP >= 4) {
                                const uint o2 = (uint(list[2]) / uint(DIV)) * uint(K / 8);
                                const uint o3 = (uint(list[3]) / uint(DIV)) * uint(K / 8);
                                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                                uint sw = sc.sw0;
                                if constexpr (NP4_OPT) {
                                    constexpr int NSB = K / 32;
                                    uint4 wv = (ks < NSB) ? (WTILE ? firstWeight : wq[ks]) : uint4(0);
                                    uint it = 0u;
                                    #pragma clang loop unroll(disable)
                                    for (int s = ks; s < NSB; s += SK, it++) {
                                        const uint4 nwv = (s + SK < NSB) ? ink2e_sc5_weight<K, WTILE>(wq, s + SK, it + 1, rowInTile) : uint4(0);
                                        const device uint4* p0 = xb + o0 + s * 4;
                                        const device uint4* p1 = xb + o1 + s * 4;
                                        const device uint4* p2 = xb + o2 + s * 4;
                                        const device uint4* p3 = xb + o3 + s * 4;
                                        const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                        const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                        const uint4 x20 = p2[0], x21 = p2[1], x22 = p2[2], x23 = p2[3];
                                        const uint4 x30 = p3[0], x31 = p3[1], x32 = p3[2], x33 = p3[3];
                                        if constexpr (NARROW_MUL && (DEC_UNPACK >= 1 || DEC_BITREV)) {
                                            const half2 hab = ink2e_sc5_h2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it);
                                            const half2 hsa = half2(hab.x), hsb = half2(hab.y);
                                            const ink2e_e2m1_h8 h0 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.x, hsa), h1 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.y, hsa);
                                            const ink2e_e2m1_h8 h2 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.z, hsb), h3 = ink2e_unpack_h8_hscale<DEC_BITREV>(wv.w, hsb);
                                            ink2e_nvfp4_dot4_nh8<0, T>(h0, h1, h2, h3, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, x20.x, x21.x, x22.x, x23.x, x30.x, x31.x, x32.x, x33.x, a0, a1, a2, a3);
                                            ink2e_nvfp4_dot4_nh8<1, T>(h0, h1, h2, h3, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, x20.y, x21.y, x22.y, x23.y, x30.y, x31.y, x32.y, x33.y, a0, a1, a2, a3);
                                            ink2e_nvfp4_dot4_nh8<2, T>(h0, h1, h2, h3, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, x20.z, x21.z, x22.z, x23.z, x30.z, x31.z, x32.z, x33.z, a0, a1, a2, a3);
                                            ink2e_nvfp4_dot4_nh8<3, T>(h0, h1, h2, h3, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, x20.w, x21.w, x22.w, x23.w, x30.w, x31.w, x32.w, x33.w, a0, a1, a2, a3);
                                        } else {
                                            const float2 sab = ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it);
                                            const float sa = sab.x, sb_ = sab.y;
                                            if constexpr (DEC_UNPACK >= 1 || DEC_BITREV) {
                                                const ink2e_e2m1_h8 h0 = ink2e_unpack_h8<DEC_BITREV>(wv.x), h1 = ink2e_unpack_h8<DEC_BITREV>(wv.y);
                                                const ink2e_e2m1_h8 h2 = ink2e_unpack_h8<DEC_BITREV>(wv.z), h3 = ink2e_unpack_h8<DEC_BITREV>(wv.w);
                                                ink2e_nvfp4_dot4_h8<0, T>(h0, h1, h2, h3, sa, sb_, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, x20.x, x21.x, x22.x, x23.x, x30.x, x31.x, x32.x, x33.x, a0, a1, a2, a3);
                                                ink2e_nvfp4_dot4_h8<1, T>(h0, h1, h2, h3, sa, sb_, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, x20.y, x21.y, x22.y, x23.y, x30.y, x31.y, x32.y, x33.y, a0, a1, a2, a3);
                                                ink2e_nvfp4_dot4_h8<2, T>(h0, h1, h2, h3, sa, sb_, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, x20.z, x21.z, x22.z, x23.z, x30.z, x31.z, x32.z, x33.z, a0, a1, a2, a3);
                                                ink2e_nvfp4_dot4_h8<3, T>(h0, h1, h2, h3, sa, sb_, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, x20.w, x21.w, x22.w, x23.w, x30.w, x31.w, x32.w, x33.w, a0, a1, a2, a3);
                                            } else {
                                                ink2e_nvfp4_dot4_j<0, T>(wv, sa, sb_, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, x20.x, x21.x, x22.x, x23.x, x30.x, x31.x, x32.x, x33.x, a0, a1, a2, a3);
                                                ink2e_nvfp4_dot4_j<1, T>(wv, sa, sb_, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, x20.y, x21.y, x22.y, x23.y, x30.y, x31.y, x32.y, x33.y, a0, a1, a2, a3);
                                                ink2e_nvfp4_dot4_j<2, T>(wv, sa, sb_, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, x20.z, x21.z, x22.z, x23.z, x30.z, x31.z, x32.z, x33.z, a0, a1, a2, a3);
                                                ink2e_nvfp4_dot4_j<3, T>(wv, sa, sb_, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, x20.w, x21.w, x22.w, x23.w, x30.w, x31.w, x32.w, x33.w, a0, a1, a2, a3);
                                            }
                                        }
                                        wv = nwv;
                                    }
                                } else {
                                    const device uint* x1_0 = (const device uint*)(xb + o0);
                                    const device uint* x1_1 = (const device uint*)(xb + o1);
                                    const device uint* x1_2 = (const device uint*)(xb + o2);
                                    const device uint* x1_3 = (const device uint*)(xb + o3);
                                    uint it = 0u;
                                    for (int s = ks; s < K / 32; s += SK, it++) {
                                        const uint4 wv = ink2e_sc5_weight<K, WTILE>(wq, s, it, rowInTile);
                                        const float2 sab = ink2e_sc5_f2<MODE, ALL_FIT, SW_SHIFT>(sc, sw, srow, s, it) * (NARROW_MUL ? (1.0f / 128.0f) : 1.0f);
                                        const float sa = sab.x, sb_ = sab.y;
                                        const uint q0 = wv.x, q1 = wv.y, q2 = wv.z, q3 = wv.w;
                                        const uint v0 = DEC_BITREV ? metal::reverse_bits(q0) : 0u;
                                        const uint v1 = DEC_BITREV ? metal::reverse_bits(q1) : 0u;
                                        const uint v2 = DEC_BITREV ? metal::reverse_bits(q2) : 0u;
                                        const uint v3 = DEC_BITREV ? metal::reverse_bits(q3) : 0u;
                                        #pragma clang loop unroll(disable)
                                        for (int j = 0; j < 4; j++) {
                                            const uint sh = j * 8;
                                            const device uint* p0 = x1_0 + s * 16 + j;
                                            const device uint* p1 = x1_1 + s * 16 + j;
                                            const device uint* p2 = x1_2 + s * 16 + j;
                                            const device uint* p3 = x1_3 + s * 16 + j;
                                            float2 w;
                                            if constexpr (DEC_BITREV) {
                                                w = ink2e_uv_pair<0>(q0 >> sh, v0 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[0],  a0); a1 = ink2e_fma_f2<T>(w, p1[0],  a1); a2 = ink2e_fma_f2<T>(w, p2[0],  a2); a3 = ink2e_fma_f2<T>(w, p3[0],  a3);
                                                w = ink2e_uv_pair<0>(q1 >> sh, v1 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[4],  a0); a1 = ink2e_fma_f2<T>(w, p1[4],  a1); a2 = ink2e_fma_f2<T>(w, p2[4],  a2); a3 = ink2e_fma_f2<T>(w, p3[4],  a3);
                                                w = ink2e_uv_pair<0>(q2 >> sh, v2 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[8],  a0); a1 = ink2e_fma_f2<T>(w, p1[8],  a1); a2 = ink2e_fma_f2<T>(w, p2[8],  a2); a3 = ink2e_fma_f2<T>(w, p3[8],  a3);
                                                w = ink2e_uv_pair<0>(q3 >> sh, v3 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[12], a0); a1 = ink2e_fma_f2<T>(w, p1[12], a1); a2 = ink2e_fma_f2<T>(w, p2[12], a2); a3 = ink2e_fma_f2<T>(w, p3[12], a3);
                                            } else {
                                                w = ink2e_e2m1_byte<0>(q0 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[0],  a0); a1 = ink2e_fma_f2<T>(w, p1[0],  a1); a2 = ink2e_fma_f2<T>(w, p2[0],  a2); a3 = ink2e_fma_f2<T>(w, p3[0],  a3);
                                                w = ink2e_e2m1_byte<0>(q1 >> sh) * sa;  a0 = ink2e_fma_f2<T>(w, p0[4],  a0); a1 = ink2e_fma_f2<T>(w, p1[4],  a1); a2 = ink2e_fma_f2<T>(w, p2[4],  a2); a3 = ink2e_fma_f2<T>(w, p3[4],  a3);
                                                w = ink2e_e2m1_byte<0>(q2 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[8],  a0); a1 = ink2e_fma_f2<T>(w, p1[8],  a1); a2 = ink2e_fma_f2<T>(w, p2[8],  a2); a3 = ink2e_fma_f2<T>(w, p3[8],  a3);
                                                w = ink2e_e2m1_byte<0>(q3 >> sh) * sb_; a0 = ink2e_fma_f2<T>(w, p0[12], a0); a1 = ink2e_fma_f2<T>(w, p1[12], a1); a2 = ink2e_fma_f2<T>(w, p2[12], a2); a3 = ink2e_fma_f2<T>(w, p3[12], a3);
                                            }
                                        }
                                    }
                                }
                                acc[0] = a0; acc[accStride] = a1; acc[2 * accStride] = a2; acc[3 * accStride] = a3;
                            }
                        }

            // SPLIT: one branch per lane before the K-loop. Lanes whose scales fit the packed code run the
            // loop without the raw-scale fallback, as for an ALL_FIT bank. The rare others add the same terms
            // in the same order, one pair at a time, from the raw scales.
            template <
                typename T, typename WT, int K, int SK, int MAXP, int DIV, int MODE, int PF1,
                int MPOPT, bool ALL_FIT, bool SPLIT, bool NP4_OPT = false, bool WTILE = false,
                int DEC_UNPACK = 0, bool DEC_BITREV = false, bool SW_SHIFT = false, bool NARROW_MUL = false, bool UP_PLANE3 = false, typename PL>
            __attribute__((always_inline))
            inline void ink2e_group_nvfp4_sc5_r1(
                const device T* x, PL list, int np, const device WT* row, const device uchar* srow,
                ink2e_sc5_regs sc, int ks, thread float* acc, int accStride, uint rowInTile = 0, uint4 firstWeight = uint4(0)) {
                if constexpr (SPLIT && !ALL_FIT) {
                    if (__builtin_expect(sc.baseP1072 == 0u, 0)) {
                        const device uint4* wq = (const device uint4*)row;
                        #pragma clang loop unroll(disable)
                        for (int p = 0; p < min(np, MAXP); p++) {
                            const device uint4* xp =
                                (const device uint4*)x + (uint(list[p]) / uint(DIV)) * uint(K / 8);
                            float a = 0.0f;
                            #pragma clang loop unroll(disable)
                            for (int s = ks, it = 0; s < K / 32; s += SK, it++) {
                                const uint s16 = uint(((const device ushort*)srow)[s]);
                                const float rawMul = NARROW_MUL ? 32768.0f : 4194304.0f;
                                const float2 sab = float2(
                                    ink2_e4m3_shifted(s16 & 0xFFu) * rawMul,
                                    ink2_e4m3_shifted(s16 >> 8) * rawMul);
                                a = ink2e_dot_nvfp4_u4_f2<T, DEC_UNPACK, DEC_BITREV>(ink2e_sc5_weight<K, WTILE>(wq, s, it, rowInTile), sab, xp + s * 4, a);
                            }
                            acc[p * accStride] = a;
                        }
                        return;
                    }
                }
                ink2e_group_nvfp4_sc5_loop<T, WT, K, SK, MAXP, DIV, MODE, PF1, MPOPT, ALL_FIT || SPLIT, NP4_OPT, WTILE, DEC_UNPACK, DEC_BITREV, SW_SHIFT, NARROW_MUL, UP_PLANE3>(
                    x, list, np, row, srow, sc, ks, acc, accStride, rowInTile, firstWeight);
            }

            // Preloaded 3-bit packed MXFP8 E8M0 scales (0 K-loop scale loads, -55.6% scale DRAM).
            struct ink2e_mxsc3_regs { uint sw, baseP8; };

            template <int MODE, typename SC3T>
            __attribute__((always_inline))
            inline ink2e_mxsc3_regs ink2e_mxsc3_preload(const device SC3T* tileBase, uint rInTile, uint sub) {
                ink2e_mxsc3_regs r;
                const uint w = uint(tileBase[(rInTile << 3) | sub]);
                uint base;
                if constexpr (MODE == 4) {
                    const uint nib = (w >> 27) & 0xFu, other = simd_shuffle_xor(nib, 1u);
                    base = (sub & 1u) ? (other | (nib << 4)) : (nib | (other << 4));
                } else {
                    const uint nib = w >> 12;
                    base = simd_shuffle(nib, ushort((rInTile << 3) | 4u)) | (simd_shuffle(nib, ushort((rInTile << 3) | 5u)) << 4);
                }
                r.sw = w; r.baseP8 = (base == 255u) ? 0u : (base + 8u);
                return r;
            }

            template <bool ALL_FIT>
            __attribute__((always_inline))
            inline float ink2e_mxsc3_scale(ink2e_mxsc3_regs sc, const device uchar* srow, int s, uint swShift) {
                if constexpr (ALL_FIT) return as_type<float>((sc.baseP8 + (swShift & 7u)) << 23);
                if (__builtin_expect(sc.baseP8 != 0u, 1)) return as_type<float>((sc.baseP8 + (swShift & 7u)) << 23);
                return as_type<float>((uint(srow[s]) + 8u) << 23);
            }

            __attribute__((always_inline))
            inline float2 ink2e_mxfp8_pair_j16(uint4 w0, uint4 w1, int j, int q) {
                const uint4 qv = (q < 2) ? w0 : w1;
                const uint w = (j < 2) ? ((q & 1) ? qv.z : qv.x) : ((q & 1) ? qv.w : qv.y);
                #ifdef INK2E_FAST_PAIR_DECODE
                return ink2e_e4m3_adjacent_pair((j & 1) ? w >> 16 : w & 0xFFFFu);
                #else
                const uchar4 b = as_type<uchar4>(w);
                const ushort2 u = (j & 1) ? ushort2(b.z, b.w) : ushort2(b.x, b.y);
                return float2(as_type<half2>(((u & 0x7Fu) << 7) | ((u & 0x80u) << 8)));
                #endif
            }

            template <typename T>
            __attribute__((always_inline))
            inline float ink2e_dot_mxfp8_stream_u4(uint4 w0, uint4 w1, float sf, const device uint4* xp, float a) {
                const uint4 xv[4] = {xp[0], xp[1], xp[2], xp[3]};
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) a = ink2e_fma_f2<T>(ink2e_mxfp8_pair_j16(w0, w1, j, q) * sf, xv[q][j], a);
                }
                return a;
            }

            template <typename T, int K, int SK, int NP, int DIV, bool ALL_FIT, typename PL>
            __attribute__((always_inline))
            inline void ink2e_mxsc3_multi(
                const device uint* x1, PL list, const device uint4* wq, const device uchar* srow,
                ink2e_mxsc3_regs sc, int ks, thread float* acc, int accStride) {
                uint u[NP]; float a[NP];
                #pragma unroll
                for (int p = 0; p < NP; p++) { u[p] = (uint(list[p]) / uint(DIV)) * uint(K / 2); a[p] = 0.0f; }
                uint sw = sc.sw;
                for (int s = ks; s < K / 32; s += SK, sw >>= 3) {
                    const uint4 w0 = wq[s * 2], w1 = wq[s * 2 + 1];
                    const float sf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, s, sw);
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < 4; j++) {
                        const device uint* xs = x1 + s * 16 + j;
                        #pragma unroll
                        for (int q = 0; q < 4; q++) {
                            const float2 w = ink2e_mxfp8_pair_j16(w0, w1, j, q) * sf;
                            #pragma unroll
                            for (int p = 0; p < NP; p++) a[p] = ink2e_fma_f2<T>(w, xs[u[p] + uint(q * 4)], a[p]);
                        }
                    }
                }
                #pragma unroll
                for (int p = 0; p < NP; p++) acc[p * accStride] = a[p];
            }

            inline float2 ink2e_mxfp8_half_pair(uint w, bool hi) {
                #ifdef INK2E_FAST_PAIR_DECODE
                return ink2e_e4m3_adjacent_pair(hi ? w >> 16 : w & 0xFFFFu);
                #else
                const uchar4 b = as_type<uchar4>(w);
                const ushort2 u = hi ? ushort2(b.z, b.w) : ushort2(b.x, b.y);
                return float2(as_type<half2>(((u & 0x7Fu) << 7) | ((u & 0x80u) << 8)));
                #endif
            }

            // 0-ULP paired E4M3 decode (MXFP8 only; half the bit-ops vs byte extract, zero stack alloca).
            __attribute__((always_inline))
            inline half2 ink2e_e4m3_even(uint w) {
                return as_type<half2>(((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8));
            }
            __attribute__((always_inline))
            inline half2 ink2e_e4m3_odd(uint w) {
                return as_type<half2>(((w & 0x7F007F00u) >> 1) | (w & 0x80008000u));
            }

            template <typename T>
            __attribute__((always_inline))
            inline float ink2e_fma_h2s(half e, half o, float sf, uint u, float a) {
                const float2 xv = ink2e_pair<T>(u);
                return fma(float(o) * sf, xv.y, fma(float(e) * sf, xv.x, a));
            }

            template <typename T>
            __attribute__((always_inline))
            inline float ink2e_dot1_mx_half(
                uint r0, uint r1, uint r2, uint r3, float sf,
                uint2 x0, uint2 x1, uint2 x2, uint2 x3, float a) {
                const half2 e0 = ink2e_e4m3_even(r0), o0 = ink2e_e4m3_odd(r0);
                const half2 e1 = ink2e_e4m3_even(r1), o1 = ink2e_e4m3_odd(r1);
                const half2 e2 = ink2e_e4m3_even(r2), o2 = ink2e_e4m3_odd(r2);
                const half2 e3 = ink2e_e4m3_even(r3), o3 = ink2e_e4m3_odd(r3);
                a = ink2e_fma_h2s<T>(e0.x, o0.x, sf, x0.x, a);
                a = ink2e_fma_h2s<T>(e1.x, o1.x, sf, x1.x, a);
                a = ink2e_fma_h2s<T>(e2.x, o2.x, sf, x2.x, a);
                a = ink2e_fma_h2s<T>(e3.x, o3.x, sf, x3.x, a);
                a = ink2e_fma_h2s<T>(e0.y, o0.y, sf, x0.y, a);
                a = ink2e_fma_h2s<T>(e1.y, o1.y, sf, x1.y, a);
                a = ink2e_fma_h2s<T>(e2.y, o2.y, sf, x2.y, a);
                a = ink2e_fma_h2s<T>(e3.y, o3.y, sf, x3.y, a);
                return a;
            }

            template <typename T>
            __attribute__((always_inline))
            inline float ink2e_dot1_mx_u4(uint4 w0, uint4 w1, float sf, const device uint4* xp, float a) {
                const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                a = ink2e_dot1_mx_half<T>(w0.x, w0.z, w1.x, w1.z, sf, x0.xy, x1.xy, x2.xy, x3.xy, a);
                a = ink2e_dot1_mx_half<T>(w0.y, w0.w, w1.y, w1.w, sf, x0.zw, x1.zw, x2.zw, x3.zw, a);
                return a;
            }

            template <typename T>
            __attribute__((always_inline))
            inline void ink2e_dot2_mx_half(
                uint r0, uint r1, uint r2, uint r3, float sf,
                uint2 x00, uint2 x01, uint2 x02, uint2 x03,
                uint2 x10, uint2 x11, uint2 x12, uint2 x13,
                thread float& a0, thread float& a1) {
                const half2 e0 = ink2e_e4m3_even(r0), o0 = ink2e_e4m3_odd(r0);
                const half2 e1 = ink2e_e4m3_even(r1), o1 = ink2e_e4m3_odd(r1);
                const half2 e2 = ink2e_e4m3_even(r2), o2 = ink2e_e4m3_odd(r2);
                const half2 e3 = ink2e_e4m3_even(r3), o3 = ink2e_e4m3_odd(r3);
                float2 w;
                w = float2(float(e0.x), float(o0.x)) * sf; a0 = ink2e_fma_f2<T>(w, x00.x, a0); a1 = ink2e_fma_f2<T>(w, x10.x, a1);
                w = float2(float(e1.x), float(o1.x)) * sf; a0 = ink2e_fma_f2<T>(w, x01.x, a0); a1 = ink2e_fma_f2<T>(w, x11.x, a1);
                w = float2(float(e2.x), float(o2.x)) * sf; a0 = ink2e_fma_f2<T>(w, x02.x, a0); a1 = ink2e_fma_f2<T>(w, x12.x, a1);
                w = float2(float(e3.x), float(o3.x)) * sf; a0 = ink2e_fma_f2<T>(w, x03.x, a0); a1 = ink2e_fma_f2<T>(w, x13.x, a1);
                w = float2(float(e0.y), float(o0.y)) * sf; a0 = ink2e_fma_f2<T>(w, x00.y, a0); a1 = ink2e_fma_f2<T>(w, x10.y, a1);
                w = float2(float(e1.y), float(o1.y)) * sf; a0 = ink2e_fma_f2<T>(w, x01.y, a0); a1 = ink2e_fma_f2<T>(w, x11.y, a1);
                w = float2(float(e2.y), float(o2.y)) * sf; a0 = ink2e_fma_f2<T>(w, x02.y, a0); a1 = ink2e_fma_f2<T>(w, x12.y, a1);
                w = float2(float(e3.y), float(o3.y)) * sf; a0 = ink2e_fma_f2<T>(w, x03.y, a0); a1 = ink2e_fma_f2<T>(w, x13.y, a1);
            }

            template <typename T>
            __attribute__((always_inline))
            inline void ink2e_dot3_mx_half(
                uint r0, uint r1, uint r2, uint r3, float sf,
                uint2 x00, uint2 x01, uint2 x02, uint2 x03,
                uint2 x10, uint2 x11, uint2 x12, uint2 x13,
                uint2 x20, uint2 x21, uint2 x22, uint2 x23,
                thread float& a0, thread float& a1, thread float& a2) {
                const half2 e0 = ink2e_e4m3_even(r0), o0 = ink2e_e4m3_odd(r0);
                const half2 e1 = ink2e_e4m3_even(r1), o1 = ink2e_e4m3_odd(r1);
                const half2 e2 = ink2e_e4m3_even(r2), o2 = ink2e_e4m3_odd(r2);
                const half2 e3 = ink2e_e4m3_even(r3), o3 = ink2e_e4m3_odd(r3);
                float2 w;
                w = float2(float(e0.x), float(o0.x)) * sf; a0 = ink2e_fma_f2<T>(w, x00.x, a0); a1 = ink2e_fma_f2<T>(w, x10.x, a1); a2 = ink2e_fma_f2<T>(w, x20.x, a2);
                w = float2(float(e1.x), float(o1.x)) * sf; a0 = ink2e_fma_f2<T>(w, x01.x, a0); a1 = ink2e_fma_f2<T>(w, x11.x, a1); a2 = ink2e_fma_f2<T>(w, x21.x, a2);
                w = float2(float(e2.x), float(o2.x)) * sf; a0 = ink2e_fma_f2<T>(w, x02.x, a0); a1 = ink2e_fma_f2<T>(w, x12.x, a1); a2 = ink2e_fma_f2<T>(w, x22.x, a2);
                w = float2(float(e3.x), float(o3.x)) * sf; a0 = ink2e_fma_f2<T>(w, x03.x, a0); a1 = ink2e_fma_f2<T>(w, x13.x, a1); a2 = ink2e_fma_f2<T>(w, x23.x, a2);
                w = float2(float(e0.y), float(o0.y)) * sf; a0 = ink2e_fma_f2<T>(w, x00.y, a0); a1 = ink2e_fma_f2<T>(w, x10.y, a1); a2 = ink2e_fma_f2<T>(w, x20.y, a2);
                w = float2(float(e1.y), float(o1.y)) * sf; a0 = ink2e_fma_f2<T>(w, x01.y, a0); a1 = ink2e_fma_f2<T>(w, x11.y, a1); a2 = ink2e_fma_f2<T>(w, x21.y, a2);
                w = float2(float(e2.y), float(o2.y)) * sf; a0 = ink2e_fma_f2<T>(w, x02.y, a0); a1 = ink2e_fma_f2<T>(w, x12.y, a1); a2 = ink2e_fma_f2<T>(w, x22.y, a2);
                w = float2(float(e3.y), float(o3.y)) * sf; a0 = ink2e_fma_f2<T>(w, x03.y, a0); a1 = ink2e_fma_f2<T>(w, x13.y, a1); a2 = ink2e_fma_f2<T>(w, x23.y, a2);
            }

            template <typename T>
            __attribute__((always_inline))
            inline void ink2e_dot4_mx_half(
                uint r0, uint r1, uint r2, uint r3, float sf,
                uint2 x00, uint2 x01, uint2 x02, uint2 x03,
                uint2 x10, uint2 x11, uint2 x12, uint2 x13,
                uint2 x20, uint2 x21, uint2 x22, uint2 x23,
                uint2 x30, uint2 x31, uint2 x32, uint2 x33,
                thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
                const half2 e0 = ink2e_e4m3_even(r0), o0 = ink2e_e4m3_odd(r0);
                const half2 e1 = ink2e_e4m3_even(r1), o1 = ink2e_e4m3_odd(r1);
                const half2 e2 = ink2e_e4m3_even(r2), o2 = ink2e_e4m3_odd(r2);
                const half2 e3 = ink2e_e4m3_even(r3), o3 = ink2e_e4m3_odd(r3);
                float2 w;
                w = float2(float(e0.x), float(o0.x)) * sf; a0 = ink2e_fma_f2<T>(w, x00.x, a0); a1 = ink2e_fma_f2<T>(w, x10.x, a1); a2 = ink2e_fma_f2<T>(w, x20.x, a2); a3 = ink2e_fma_f2<T>(w, x30.x, a3);
                w = float2(float(e1.x), float(o1.x)) * sf; a0 = ink2e_fma_f2<T>(w, x01.x, a0); a1 = ink2e_fma_f2<T>(w, x11.x, a1); a2 = ink2e_fma_f2<T>(w, x21.x, a2); a3 = ink2e_fma_f2<T>(w, x31.x, a3);
                w = float2(float(e2.x), float(o2.x)) * sf; a0 = ink2e_fma_f2<T>(w, x02.x, a0); a1 = ink2e_fma_f2<T>(w, x12.x, a1); a2 = ink2e_fma_f2<T>(w, x22.x, a2); a3 = ink2e_fma_f2<T>(w, x32.x, a3);
                w = float2(float(e3.x), float(o3.x)) * sf; a0 = ink2e_fma_f2<T>(w, x03.x, a0); a1 = ink2e_fma_f2<T>(w, x13.x, a1); a2 = ink2e_fma_f2<T>(w, x23.x, a2); a3 = ink2e_fma_f2<T>(w, x33.x, a3);
                w = float2(float(e0.y), float(o0.y)) * sf; a0 = ink2e_fma_f2<T>(w, x00.y, a0); a1 = ink2e_fma_f2<T>(w, x10.y, a1); a2 = ink2e_fma_f2<T>(w, x20.y, a2); a3 = ink2e_fma_f2<T>(w, x30.y, a3);
                w = float2(float(e1.y), float(o1.y)) * sf; a0 = ink2e_fma_f2<T>(w, x01.y, a0); a1 = ink2e_fma_f2<T>(w, x11.y, a1); a2 = ink2e_fma_f2<T>(w, x21.y, a2); a3 = ink2e_fma_f2<T>(w, x31.y, a3);
                w = float2(float(e2.y), float(o2.y)) * sf; a0 = ink2e_fma_f2<T>(w, x02.y, a0); a1 = ink2e_fma_f2<T>(w, x12.y, a1); a2 = ink2e_fma_f2<T>(w, x22.y, a2); a3 = ink2e_fma_f2<T>(w, x32.y, a3);
                w = float2(float(e3.y), float(o3.y)) * sf; a0 = ink2e_fma_f2<T>(w, x03.y, a0); a1 = ink2e_fma_f2<T>(w, x13.y, a1); a2 = ink2e_fma_f2<T>(w, x23.y, a2); a3 = ink2e_fma_f2<T>(w, x33.y, a3);
            }

            template <int K, bool PLANE>
            __attribute__((always_inline))
            inline void ink2e_mx_read(const device uint4* wq, uint row4, uint s, thread uint4& lo, thread uint4& hi) {
                if constexpr (PLANE) {
                    const uint sub = s & 7u, perRow = (K == 1152 && s >= 32u) ? 4u : 8u;
                    ink2mx::load<K>(reinterpret_cast<const device uint*>(wq), s >> 3u, row4 * perRow + sub, lo, hi);
                } else {
                    lo = wq[s * 2u]; hi = wq[s * 2u + 1u];
                }
            }

            template <typename T, typename WT, int K, int SK, int MAXP, int DIV, int PF1, bool ALL_FIT, int MXOPT, bool MX_U4 = false, bool PLANE = false, typename PL>
            __attribute__((always_inline))
            inline void ink2e_group_mxfp8_sc3_r1(
                const device T* x, PL list, int np, const device WT* row, const device uchar* srow,
                ink2e_mxsc3_regs sc, int ks, thread float* acc, int accStride, uint row4 = 0u) {
                const device uint* x1 = (const device uint*)x;
                const device uint4* wq = (const device uint4*)row;
                if constexpr (MX_U4) {
                    const device uint4* xb4 = (const device uint4*)x;
                    if (MAXP == 1 || np == 1) {
                        const uint u0 = (uint(list[0]) / uint(DIV)) * uint(K / 8);
                        const device uint4* xp0 = xb4 + u0;
                        float a0 = 0.0f; uint sw = sc.sw;
                        if constexpr (PF1 > 0) {
                            if (ks < K / 32) {
                                uint4 c0, c1;
                                ink2e_mx_read<K, PLANE>(wq, row4, ks, c0, c1);
                                float sf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, ks, sw); sw >>= 3;
                                for (int s = ks; s < K / 32; s += SK, sw >>= 3) {
                                    uint4 n0 = uint4(0), n1 = uint4(0); float nsf = 0.0f;
                                    const int ns = s + SK;
                                    if (ns < K / 32) { ink2e_mx_read<K, PLANE>(wq, row4, ns, n0, n1); nsf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, ns, sw); }
                                    a0 = ink2e_dot1_mx_u4<T>(c0, c1, sf, xp0 + s * 4, a0);
                                    c0 = n0; c1 = n1; sf = nsf;
                                }
                            }
                        } else {
                            for (int s = ks; s < K / 32; s += SK, sw >>= 3) {
                                uint4 c0, c1;
                                ink2e_mx_read<K, PLANE>(wq, row4, s, c0, c1);
                                a0 = ink2e_dot1_mx_u4<T>(
                                    c0, c1, ink2e_mxsc3_scale<ALL_FIT>(sc, srow, s, sw), xp0 + s * 4, a0);
                            }
                        }
                        acc[0] = a0;
                        return;
                    }
                    if constexpr (MAXP >= 2) {
                        const uint u0 = (uint(list[0]) / uint(DIV)) * uint(K / 8);
                        const uint u1 = (uint(list[1]) / uint(DIV)) * uint(K / 8);
                        if (MAXP == 2 || np == 2) {
                            float a0 = 0.0f, a1 = 0.0f;
                            uint4 c0 = uint4(0), c1 = uint4(0);
                            if constexpr (MXOPT >= 2) { if (ks < K / 32) { ink2e_mx_read<K, PLANE>(wq, row4, ks, c0, c1); } }
                            uint sw = sc.sw;
                            for (int s = ks; s < K / 32; s += SK, sw >>= 3) {
                                if constexpr (MXOPT < 2) { ink2e_mx_read<K, PLANE>(wq, row4, s, c0, c1); }
                                uint4 n0 = uint4(0), n1 = uint4(0);
                                if constexpr (MXOPT >= 2) { if (s + SK < K / 32) { ink2e_mx_read<K, PLANE>(wq, row4, s + SK, n0, n1); } }
                                const float sf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, s, sw);
                                const device uint4* p0 = xb4 + u0 + s * 4;
                                const device uint4* p1 = xb4 + u1 + s * 4;
                                const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                ink2e_dot2_mx_half<T>(c0.x, c0.z, c1.x, c1.z, sf, x00.xy, x01.xy, x02.xy, x03.xy, x10.xy, x11.xy, x12.xy, x13.xy, a0, a1);
                                ink2e_dot2_mx_half<T>(c0.y, c0.w, c1.y, c1.w, sf, x00.zw, x01.zw, x02.zw, x03.zw, x10.zw, x11.zw, x12.zw, x13.zw, a0, a1);
                                if constexpr (MXOPT >= 2) { c0 = n0; c1 = n1; }
                            }
                            acc[0] = a0; acc[accStride] = a1;
                            return;
                        }
                        if constexpr (MAXP >= 3) {
                            const uint u2 = (uint(list[2]) / uint(DIV)) * uint(K / 8);
                            if (MAXP == 3 || np == 3) {
                                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                                uint4 c0 = uint4(0), c1 = uint4(0);
                                if constexpr (MXOPT >= 2) { if (ks < K / 32) { ink2e_mx_read<K, PLANE>(wq, row4, ks, c0, c1); } }
                                uint sw = sc.sw;
                                for (int s = ks; s < K / 32; s += SK, sw >>= 3) {
                                    if constexpr (MXOPT < 2) { ink2e_mx_read<K, PLANE>(wq, row4, s, c0, c1); }
                                    uint4 n0 = uint4(0), n1 = uint4(0);
                                    if constexpr (MXOPT >= 2) { if (s + SK < K / 32) { ink2e_mx_read<K, PLANE>(wq, row4, s + SK, n0, n1); } }
                                    const float sf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, s, sw);
                                    const device uint4* p0 = xb4 + u0 + s * 4;
                                    const device uint4* p1 = xb4 + u1 + s * 4;
                                    const device uint4* p2 = xb4 + u2 + s * 4;
                                    const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                    const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                    const uint4 x20 = p2[0], x21 = p2[1], x22 = p2[2], x23 = p2[3];
                                    ink2e_dot3_mx_half<T>(c0.x, c0.z, c1.x, c1.z, sf, x00.xy, x01.xy, x02.xy, x03.xy, x10.xy, x11.xy, x12.xy, x13.xy, x20.xy, x21.xy, x22.xy, x23.xy, a0, a1, a2);
                                    ink2e_dot3_mx_half<T>(c0.y, c0.w, c1.y, c1.w, sf, x00.zw, x01.zw, x02.zw, x03.zw, x10.zw, x11.zw, x12.zw, x13.zw, x20.zw, x21.zw, x22.zw, x23.zw, a0, a1, a2);
                                    if constexpr (MXOPT >= 2) { c0 = n0; c1 = n1; }
                                }
                                acc[0] = a0; acc[accStride] = a1; acc[2 * accStride] = a2;
                                return;
                            }
                            if constexpr (MAXP >= 4) {
                                const uint u3 = (uint(list[3]) / uint(DIV)) * uint(K / 8);
                                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                                uint4 c0 = uint4(0), c1 = uint4(0);
                                if (ks < K / 32) ink2e_mx_read<K, PLANE>(wq, row4, ks, c0, c1);
                                uint sw = sc.sw;
                                #pragma clang loop unroll(disable)
                                for (int s = ks; s < K / 32; s += SK, sw >>= 3) {
                                    uint4 n0 = uint4(0), n1 = uint4(0);
                                    if (s + SK < K / 32) { ink2e_mx_read<K, PLANE>(wq, row4, s + SK, n0, n1); }
                                    const float sf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, s, sw);
                                    const device uint4* p0 = xb4 + u0 + s * 4;
                                    const device uint4* p1 = xb4 + u1 + s * 4;
                                    const device uint4* p2 = xb4 + u2 + s * 4;
                                    const device uint4* p3 = xb4 + u3 + s * 4;
                                    const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                    const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                    const uint4 x20 = p2[0], x21 = p2[1], x22 = p2[2], x23 = p2[3];
                                    const uint4 x30 = p3[0], x31 = p3[1], x32 = p3[2], x33 = p3[3];
                                    ink2e_dot4_mx_half<T>(c0.x, c0.z, c1.x, c1.z, sf, x00.xy, x01.xy, x02.xy, x03.xy, x10.xy, x11.xy, x12.xy, x13.xy, x20.xy, x21.xy, x22.xy, x23.xy, x30.xy, x31.xy, x32.xy, x33.xy, a0, a1, a2, a3);
                                    ink2e_dot4_mx_half<T>(c0.y, c0.w, c1.y, c1.w, sf, x00.zw, x01.zw, x02.zw, x03.zw, x10.zw, x11.zw, x12.zw, x13.zw, x20.zw, x21.zw, x22.zw, x23.zw, x30.zw, x31.zw, x32.zw, x33.zw, a0, a1, a2, a3);
                                    c0 = n0; c1 = n1;
                                }
                                acc[0] = a0; acc[accStride] = a1; acc[2 * accStride] = a2; acc[3 * accStride] = a3;
                            }
                        }
                    }
                    return;
                }
                if (MAXP == 1 || np == 1) {
                    if constexpr (PF1 > 0) {
                        const uint u0 = (uint(list[0]) / uint(DIV)) * uint(K / 2);
                        const device uint4* xp0 = ((const device uint4*)x) + (u0 >> 2);
                        float a0 = 0.0f; uint sw = sc.sw;
                        if (ks < K / 32) {
                            uint4 c0 = wq[ks * 2], c1 = wq[ks * 2 + 1];
                            float sf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, ks, sw); sw >>= 3;
                            for (int s = ks; s < K / 32; s += SK, sw >>= 3) {
                                uint4 n0 = uint4(0), n1 = uint4(0); float nsf = 0.0f;
                                const int ns = s + SK;
                                if (ns < K / 32) { n0 = wq[ns * 2]; n1 = wq[ns * 2 + 1]; nsf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, ns, sw); }
                                a0 = ink2e_dot_mxfp8_stream_u4<T>(c0, c1, sf, xp0 + s * 4, a0);
                                c0 = n0; c1 = n1; sf = nsf;
                            }
                        }
                        acc[0] = a0;
                    } else {
                        ink2e_mxsc3_multi<T, K, SK, 1, DIV, ALL_FIT>(x1, list, wq, srow, sc, ks, acc, accStride);
                    }
                    return;
                }
                if constexpr (MAXP >= 2) {
                    if (MAXP == 2 || np == 2) {
                        float a0 = 0.0f, a1 = 0.0f;
                        if constexpr (MXOPT >= 1) {
                            const device uint4* xb4 = (const device uint4*)x;
                            const uint u0 = (uint(list[0]) / uint(DIV)) * uint(K / 8);
                            const uint u1 = (uint(list[1]) / uint(DIV)) * uint(K / 8);
                            ink2e_sb<WT, 2> cur; cur.s = 0u;
                            if constexpr (MXOPT == 2) {
                                if (ks < K / 32) { cur.q[0] = wq[ks * 2]; cur.q[1] = wq[ks * 2 + 1]; }
                            }
                            uint sw = sc.sw;
                            for (int s = ks; s < K / 32; s += SK, sw >>= 3) {
                                if constexpr (MXOPT == 1) { cur.q[0] = wq[s * 2]; cur.q[1] = wq[s * 2 + 1]; }
                                ink2e_sb<WT, 2> nxt; nxt.s = 0u;
                                if constexpr (MXOPT == 2) {
                                    if (s + SK < K / 32) { nxt.q[0] = wq[(s + SK) * 2]; nxt.q[1] = wq[(s + SK) * 2 + 1]; }
                                }
                                const float sf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, s, sw);
                                const device uint4* p0 = xb4 + u0 + s * 4;
                                const device uint4* p1 = xb4 + u1 + s * 4;
                                const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                ink2e_mxfp8_dot2_j<0, T, WT>(cur, sf, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, a0, a1);
                                ink2e_mxfp8_dot2_j<1, T, WT>(cur, sf, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, a0, a1);
                                ink2e_mxfp8_dot2_j<2, T, WT>(cur, sf, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, a0, a1);
                                ink2e_mxfp8_dot2_j<3, T, WT>(cur, sf, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, a0, a1);
                                if constexpr (MXOPT == 2) { cur = nxt; }
                            }
                        } else {
                            const uint u0 = (uint(list[0]) / uint(DIV)) * uint(K / 2);
                            const uint u1 = (uint(list[1]) / uint(DIV)) * uint(K / 2);
                            const device uint2* x2_0 = (const device uint2*)(x1 + u0);
                            const device uint2* x2_1 = (const device uint2*)(x1 + u1);
                            uint sw = sc.sw;
                            for (int s = ks; s < K / 32; s += SK, sw >>= 3) {
                                const uint4 w0 = wq[s * 2], w1 = wq[s * 2 + 1];
                                const float sf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, s, sw);
                                #pragma clang loop unroll(disable)
                                for (int h = 0; h < 2; h++) {
                                    const uint r0 = (h == 0) ? w0.x : w0.y, r1 = (h == 0) ? w0.z : w0.w;
                                    const uint r2 = (h == 0) ? w1.x : w1.y, r3 = (h == 0) ? w1.z : w1.w;
                                    const device uint2* p0 = x2_0 + s * 8 + h;
                                    const device uint2* p1 = x2_1 + s * 8 + h;
                                    const uint2 u00 = p0[0], u01 = p0[2], u02 = p0[4], u03 = p0[6];
                                    const uint2 u10 = p1[0], u11 = p1[2], u12 = p1[4], u13 = p1[6];
                                    float2 wf;
                                    wf = ink2e_mxfp8_half_pair(r0, false) * sf; a0 = ink2e_fma_f2<T>(wf, u00.x, a0); a1 = ink2e_fma_f2<T>(wf, u10.x, a1);
                                    wf = ink2e_mxfp8_half_pair(r1, false) * sf; a0 = ink2e_fma_f2<T>(wf, u01.x, a0); a1 = ink2e_fma_f2<T>(wf, u11.x, a1);
                                    wf = ink2e_mxfp8_half_pair(r2, false) * sf; a0 = ink2e_fma_f2<T>(wf, u02.x, a0); a1 = ink2e_fma_f2<T>(wf, u12.x, a1);
                                    wf = ink2e_mxfp8_half_pair(r3, false) * sf; a0 = ink2e_fma_f2<T>(wf, u03.x, a0); a1 = ink2e_fma_f2<T>(wf, u13.x, a1);
                                    wf = ink2e_mxfp8_half_pair(r0, true)  * sf; a0 = ink2e_fma_f2<T>(wf, u00.y, a0); a1 = ink2e_fma_f2<T>(wf, u10.y, a1);
                                    wf = ink2e_mxfp8_half_pair(r1, true)  * sf; a0 = ink2e_fma_f2<T>(wf, u01.y, a0); a1 = ink2e_fma_f2<T>(wf, u11.y, a1);
                                    wf = ink2e_mxfp8_half_pair(r2, true)  * sf; a0 = ink2e_fma_f2<T>(wf, u02.y, a0); a1 = ink2e_fma_f2<T>(wf, u12.y, a1);
                                    wf = ink2e_mxfp8_half_pair(r3, true)  * sf; a0 = ink2e_fma_f2<T>(wf, u03.y, a0); a1 = ink2e_fma_f2<T>(wf, u13.y, a1);
                                }
                            }
                        }
                        acc[0] = a0; acc[accStride] = a1;
                        return;
                    }
                    if constexpr (MAXP >= 3) {
                        if (MAXP == 3 || np == 3) {
                            if constexpr (MXOPT >= 1) {
                                const device uint4* xb4 = (const device uint4*)x;
                                const uint u0 = (uint(list[0]) / uint(DIV)) * uint(K / 8);
                                const uint u1 = (uint(list[1]) / uint(DIV)) * uint(K / 8);
                                const uint u2 = (uint(list[2]) / uint(DIV)) * uint(K / 8);
                                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                                ink2e_sb<WT, 2> cur; cur.s = 0u;
                                if constexpr (MXOPT == 2) {
                                    if (ks < K / 32) { cur.q[0] = wq[ks * 2]; cur.q[1] = wq[ks * 2 + 1]; }
                                }
                                uint sw = sc.sw;
                                for (int s = ks; s < K / 32; s += SK, sw >>= 3) {
                                    if constexpr (MXOPT == 1) { cur.q[0] = wq[s * 2]; cur.q[1] = wq[s * 2 + 1]; }
                                    ink2e_sb<WT, 2> nxt; nxt.s = 0u;
                                    if constexpr (MXOPT == 2) {
                                        if (s + SK < K / 32) { nxt.q[0] = wq[(s + SK) * 2]; nxt.q[1] = wq[(s + SK) * 2 + 1]; }
                                    }
                                    const float sf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, s, sw);
                                    const device uint4* p0 = xb4 + u0 + s * 4;
                                    const device uint4* p1 = xb4 + u1 + s * 4;
                                    const device uint4* p2 = xb4 + u2 + s * 4;
                                    const uint4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
                                    const uint4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
                                    const uint4 x20 = p2[0], x21 = p2[1], x22 = p2[2], x23 = p2[3];
                                    ink2e_mxfp8_dot3_j<0, T, WT>(cur, sf, x00.x, x01.x, x02.x, x03.x, x10.x, x11.x, x12.x, x13.x, x20.x, x21.x, x22.x, x23.x, a0, a1, a2);
                                    ink2e_mxfp8_dot3_j<1, T, WT>(cur, sf, x00.y, x01.y, x02.y, x03.y, x10.y, x11.y, x12.y, x13.y, x20.y, x21.y, x22.y, x23.y, a0, a1, a2);
                                    ink2e_mxfp8_dot3_j<2, T, WT>(cur, sf, x00.z, x01.z, x02.z, x03.z, x10.z, x11.z, x12.z, x13.z, x20.z, x21.z, x22.z, x23.z, a0, a1, a2);
                                    ink2e_mxfp8_dot3_j<3, T, WT>(cur, sf, x00.w, x01.w, x02.w, x03.w, x10.w, x11.w, x12.w, x13.w, x20.w, x21.w, x22.w, x23.w, a0, a1, a2);
                                    if constexpr (MXOPT == 2) { cur = nxt; }
                                }
                                acc[0] = a0; acc[accStride] = a1; acc[2 * accStride] = a2;
                            } else {
                                ink2e_mxsc3_multi<T, K, SK, 3, DIV, ALL_FIT>(x1, list, wq, srow, sc, ks, acc, accStride);
                            }
                            return;
                        }
                        if constexpr (MAXP >= 4) { ink2e_mxsc3_multi<T, K, SK, 4, DIV, ALL_FIT>(x1, list, wq, srow, sc, ks, acc, accStride); }
                    }
                }
            }

            // 0-ULP (j,q) 8-lane Direct-half2 MX8-Pair6-CF1B (0B TG, PF=0, 633 GB/s K=2304, 601 GB/s K=1152).
            inline uint ink2e_mxp6_emask(uint c) { const uint x = c & (c >> 3); return x & (x >> 1) & (x >> 2) & 0x00041041u; }
            inline uint ink2e_mxp6_eh2(uchar b) { return ((uint(b) & 15u) << 10) | ((uint(b) >> 4) << 26); }
            template <typename T, int NP>
            __attribute__((always_inline))
            inline void ink2e_mxp6_row(
                uint smw, uint bw, uint em, float sf, const device uint* lut, const device uchar* esc, thread uint& ep,
                const device uint* xs0, const device uint* xs1, thread float& a0, thread float& a1) {
                const uint p0 = bw & 63u, p1 = (bw >> 6) & 63u, p2 = (bw >> 12) & 63u, p3 = (bw >> 18) & 63u;
                uint e0 = lut[p0], e1 = lut[p1], e2 = lut[p2], e3 = lut[p3];
                if (__builtin_expect(em != 0u, 0)) {
                    if (p0 == 63u) e0 = ink2e_mxp6_eh2(esc[ep++]); if (p1 == 63u) e1 = ink2e_mxp6_eh2(esc[ep++]);
                    if (p2 == 63u) e2 = ink2e_mxp6_eh2(esc[ep++]); if (p3 == 63u) e3 = ink2e_mxp6_eh2(esc[ep++]);
                }
                const uint es[4] = {e0, e1, e2, e3};
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    const uint b = (smw >> (q * 8)) & 0xFFu, t = (b & 0x0Fu) | ((b & 0xF0u) << 12);
                    const float2 wf = float2(as_type<half2>(((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 7) | es[q])) * sf;
                    a0 = ink2e_fma_f2<T>(wf, xs0[q * 4], a0);
                    if constexpr (NP == 2) a1 = ink2e_fma_f2<T>(wf, xs1[q * 4], a1);
                }
            }
            template <typename T, typename WT, int K, int SK, int NP, int DIV, bool ALL_FIT, typename PL>
            __attribute__((always_inline))
            inline void ink2e_mxp6_dot_r1(
                const device T* x, PL list, const device WT* row, const device uchar* srow,
                const device uint* p6, const device uint* p6Off, const device uchar* esc, const device uint* lut,
                size_t warpIdx, ink2e_mxsc3_regs sc, int sub, uint lane, thread float* acc) {
                constexpr uint NSB = uint(K / 32), FULL = NSB / 8u, REM = NSB % 8u;
                const device uint* x1 = (const device uint*)x;
                const uint u0 = (uint(list[0]) / uint(DIV)) * uint(K / 2);
                const uint u1 = (NP == 2) ? ((uint(list[1]) / uint(DIV)) * uint(K / 2)) : 0u;
                const device uint* base = p6 + warpIdx * (FULL * 224u);
                uint cursor = p6Off[warpIdx], sw = sc.sw;
                float a0 = 0.0f, a1 = 0.0f;
                #pragma clang loop unroll(disable)
                for (uint it = 0u; it < FULL; it++, sw >>= 3) {
                    const device uint* sp = base + it * 224u;
                    const uint4 sm = ((const device uint4*)sp)[lane];
                    const uint2 c01 = ((const device uint2*)(sp + 128u))[lane];
                    const uint c2 = sp[192u + lane];
                    const uint b0 = c01.x & 0xFFFFFFu, b1 = (c01.x >> 24) | ((c01.y & 0xFFFFu) << 8);
                    const uint b2 = (c01.y >> 16) | ((c2 & 0xFFu) << 16), b3 = c2 >> 8;
                    const uint m0 = ink2e_mxp6_emask(b0), m1 = ink2e_mxp6_emask(b1), m2 = ink2e_mxp6_emask(b2), m3 = ink2e_mxp6_emask(b3);
                    const uint cnt = popcount(m0) + popcount(m1) + popcount(m2) + popcount(m3);
                    const uint ps = simd_prefix_exclusive_sum(cnt);
                    uint ep = cursor + ps; cursor += simd_broadcast(ps + cnt, 31);
                    const uint s = uint(sub) + it * 8u;
                    const float sf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, int(s), sw);
                    const device uint *xs0 = x1 + u0 + s * 16u, *xs1 = x1 + u1 + s * 16u;
                    ink2e_mxp6_row<T, NP>(sm.x, b0, m0, sf, lut, esc, ep, xs0, xs1, a0, a1);
                    ink2e_mxp6_row<T, NP>(sm.y, b1, m1, sf, lut, esc, ep, xs0 + 1, xs1 + 1, a0, a1);
                    ink2e_mxp6_row<T, NP>(sm.z, b2, m2, sf, lut, esc, ep, xs0 + 2, xs1 + 2, a0, a1);
                    ink2e_mxp6_row<T, NP>(sm.w, b3, m3, sf, lut, esc, ep, xs0 + 3, xs1 + 3, a0, a1);
                }
                if constexpr (REM > 0u) {
                    if (uint(sub) < REM) {
                        const uint s = FULL * 8u + uint(sub);
                        const device uint4* wq = (const device uint4*)row;
                        const uint4 w0 = wq[s * 2u], w1 = wq[s * 2u + 1u];
                        const float sf = ink2e_mxsc3_scale<ALL_FIT>(sc, srow, int(s), sw);
                        if constexpr (NP == 1) a0 = ink2e_dot_mxfp8_stream_u4<T>(w0, w1, sf, ((const device uint4*)x) + (u0 >> 2) + s * 4u, a0);
                        else {
                            #pragma unroll
                            for (int j = 0; j < 4; j++) {
                                const device uint *p0 = x1 + u0 + s * 16u + j, *p1 = x1 + u1 + s * 16u + j;
                                #pragma unroll
                                for (int q = 0; q < 4; q++) {
                                    const float2 wf = ink2e_mxfp8_pair_j16(w0, w1, j, q) * sf;
                                    a0 = ink2e_fma_f2<T>(wf, p0[q * 4], a0); a1 = ink2e_fma_f2<T>(wf, p1[q * 4], a1);
                                }
                            }
                        }
                    }
                }
                acc[0] = a0; if constexpr (NP == 2) acc[1] = a1;
            }
            """

    /// Version-2 gate/up: SK adjacent lanes per (pair, gate/up row pair), each
    /// running one chain of both rows; the tiles' SwiGLU epilogue.
    private static let gateUpGemv2Kernel = rowLimitedKernel(
        name: "inkling2_experts_gate_up_gemv2",
        inputNames: ["x", "idx", "w", "sc", "gs", "caps"],
        outputNames: ["out"],
        source: """
            // RU 2: one lane group per (pair, i) runs the gate and up rows; RU 1:
            // the up row's group follows the gate row's (SK lanes later).
            const int g0 = int(thread_position_in_grid.x);
            const int sub = g0 % SK;
            const int hsel = RU == 1 ? (g0 / SK) % 2 : 0;
            const int gid = g0 / (SK * (3 - RU));
            const int pairs = idx_shape[0] * TOPK;
            const bool valid = gid < pairs * (N / 2);
            const int pair = valid ? gid / (N / 2) : 0;
            const int i = valid ? gid % (N / 2) : 0;
            const int expert = int(idx[pair]);
            const size_t r0 = size_t(expert) * N + size_t(2 * i + hsel);
            const device T* xr = x + size_t(pair / TOPK) * K;
            const device WT* row0 = w + r0 * ink2_row_stride<FMT, K>();
            const device uchar* srow0 = sc + (FMT == 0 ? size_t(0) : r0 * ink2_scale_stride<FMT, K>());
            float acc[RU];
            ink2e_chains<T, ink2e_xdev<T>, WT, FMT, K, SK, RU, IO>(
                ink2e_xdev<T>{xr}, row0, srow0, sub, acc);
            float g = ink2e_chain_total<SK>(acc[0]);
            float u = RU == 2 ? ink2e_chain_total<SK>(acc[RU - 1]) : simd_shuffle_down(g, ushort(SK));
            if (valid && sub == 0 && hsel == 0) {
                const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
                g = float(static_cast<T>(g * inv));
                u = float(static_cast<T>(u * inv));
                const float gated = (metal::precise::tanh(g / caps[0]) * caps[0])
                    * (1.0f / (1.0f + metal::precise::exp(-g)));
                const float a = gated * (metal::precise::tanh(u / caps[1]) * caps[1]);
                out[size_t(pair) * (N / 2) + i] = static_cast<T>(a);
            }
            """,
        header: expertsGemvHeader)

    /// Version-2 down: SK adjacent lanes per (pair, RD consecutive outputs).
    private static let downGemv2Kernel = rowLimitedKernel(
        name: "inkling2_experts_down_gemv2",
        inputNames: ["x", "idx", "w", "sc", "gs"],
        outputNames: ["out"],
        source: """
            const int g0 = int(thread_position_in_grid.x);
            const int sub = g0 % SK;
            const int gid = g0 / SK;
            const int pairs = idx_shape[0] * TOPK;
            const bool valid = gid < pairs * (N / RD);
            const int pair = valid ? gid / (N / RD) : 0;
            const int n = valid ? RD * (gid % (N / RD)) : 0;
            const int expert = int(idx[pair]);
            const size_t r0 = size_t(expert) * N + size_t(n);
            const device WT* row0 = w + r0 * ink2_row_stride<FMT, K>();
            const device uchar* srow0 = sc + (FMT == 0 ? size_t(0) : r0 * ink2_scale_stride<FMT, K>());
            float acc[RD];
            ink2e_chains<T, ink2e_xdev<T>, WT, FMT, K, SK, RD, IO>(
                ink2e_xdev<T>{x + size_t(pair) * K}, row0, srow0, sub, acc);
            float v[RD];
            #pragma unroll
            for (int r = 0; r < RD; r++) {
                v[r] = ink2e_chain_total<SK>(acc[r]);
            }
            if (valid && sub == 0) {
                const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
                #pragma unroll
                for (int r = 0; r < RD; r++) {
                    out[size_t(pair) * N + n + r] = static_cast<T>(v[r] * inv);
                }
            }
            """,
        header: expertsGemvHeader)

    /// Steps of 2 to MAXP rows (grouped GEMVs): each threadgroup takes one
    /// selected expert (`expertPreamble`: the work item's expert and its pairs)
    /// and a block of outputs; each lane loads and decodes its rows' weights
    /// once per superblock and runs one chain per pair (the one-row bits).
    /// Gate/up: RU 2 runs the gate and up rows in one lane, RU 1 in adjacent
    /// lane groups; 256 / SK lanes groups per threadgroup.
    private static let gateUpGroupBody = """

        const int sub = int(tid) % SK;
        const int local = int(tid) / SK;
        const int hsel = RU == 1 ? local % 2 : 0;
        const int perTile = int(nt) / SK / (3 - RU);
        const int i = int(threadgroup_position_in_grid.x) * perTile + local / (3 - RU);
        const bool valid = i < N / 2;
        const size_t r0 = size_t(expert) * N + size_t(2 * (valid ? i : 0) + hsel);
        float acc[MAXP * RU];
        ink2e_group_chains<T, WT, FMT, K, SK, RU, MAXP, TOPK, IO>(
            x, ink2_list, pairs, w + r0 * ink2_row_stride<FMT, K>(),
            sc + (FMT == 0 ? size_t(0) : r0 * ink2_scale_stride<FMT, K>()), sub, acc);
        const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
        #pragma unroll
        for (int p = 0; p < MAXP; p++) {
            if (p >= pairs) {
                break;
            }
            float g = ink2e_chain_total<SK>(acc[p * RU]);
            float u = RU == 2 ? ink2e_chain_total<SK>(acc[p * RU + RU - 1])
                : simd_shuffle_down(g, ushort(SK));
            if (valid && sub == 0 && hsel == 0) {
                g = float(static_cast<T>(g * inv));
                u = float(static_cast<T>(u * inv));
                const float gated = (metal::precise::tanh(g / caps[0]) * caps[0])
                    * (1.0f / (1.0f + metal::precise::exp(-g)));
                const float a = gated * (metal::precise::tanh(u / caps[1]) * caps[1]);
                out[size_t(ink2_list[p]) * (N / 2) + i] = static_cast<T>(a);
            }
        }
        """

    private static let gateUpGroupKernel = rowLimitedKernel(
        name: "inkling2_experts_gate_up_group",
        inputNames: ["x", "idx", "w", "sc", "gs", "caps"],
        outputNames: ["out"],
        source: expertPreamble + gateUpGroupBody,
        header: expertsGemvHeader)

    /// The same grouped GEMV with its work item from the `plan` launch.
    private static let plannedGateUpGroupKernel = rowLimitedKernel(
        name: "inkling2_experts_gate_up_group_planned",
        inputNames: ["x", "items", "order", "w", "sc", "gs", "caps"],
        outputNames: ["out"],
        source: plannedGroupPreamble + gateUpGroupBody,
        header: expertsGemvHeader)

    /// The grouped gate/up GEMV with an expert's pairs taken in blocks of up to
    /// MAXP (one to four): every block reads the lane's rows again (cache
    /// resident after the first block), so a step of any row count keeps MAXP
    /// accumulators per row, and NVFP4 weights are decoded once per block.
    private static let gateUpGroupBlocksBody = """

        const int sub = int(tid) % SK;
        const int local = int(tid) / SK;
        const int hsel = RU == 1 ? local % 2 : 0;
        const int perTile = int(nt) / SK / (3 - RU);
        const int i = int(threadgroup_position_in_grid.x) * perTile + local / (3 - RU);
        const bool valid = i < N / 2;
        const size_t r0 = size_t(expert) * N + size_t(2 * (valid ? i : 0) + hsel);
        const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
        for (int first = 0; first < (SINGLE ? 1 : pairs); first += MAXP) {
            const int nb = SINGLE ? pairs : min(MAXP, pairs - first);
            float acc[MAXP * RU];
            ink2e_group_chains<T, WT, FMT, K, SK, RU, MAXP, TOPK, IO>(
                x, ink2_list + first, nb, w + r0 * ink2_row_stride<FMT, K>(),
                sc + (FMT == 0 ? size_t(0) : r0 * ink2_scale_stride<FMT, K>()), sub, acc);
            #pragma unroll
            for (int p = 0; p < MAXP; p++) {
                if (p >= nb) {
                    break;
                }
                float g = ink2e_chain_total<SK>(acc[p * RU]);
                float u = RU == 2 ? ink2e_chain_total<SK>(acc[p * RU + RU - 1])
                    : simd_shuffle_down(g, ushort(SK));
                if (valid && sub == 0 && hsel == 0) {
                    g = float(static_cast<T>(g * inv));
                    u = float(static_cast<T>(u * inv));
                    const float gated = (metal::precise::tanh(g / caps[0]) * caps[0])
                        * (1.0f / (1.0f + metal::precise::exp(-g)));
                    const float a = gated * (metal::precise::tanh(u / caps[1]) * caps[1]);
                    out[size_t(ink2_list[first + p]) * (N / 2) + i] = static_cast<T>(a);
                }
            }
        }
        """

    private static let plannedGateUpGroupBlocksKernel = rowLimitedKernel(
        name: "inkling2_experts_gate_up_group_blocks",
        inputNames: ["x", "items", "order", "w", "sc", "gs", "caps"],
        outputNames: ["out"],
        source: plannedGroupPreamble + gateUpGroupBlocksBody,
        header: expertsGemvHeader)

    /// The grouped down GEMV with an expert's pairs in blocks of up to MAXP.
    private static let downGroupBlocksBody = """

        const int sub = int(tid) % SK;
        const int n = int(threadgroup_position_in_grid.x) * (int(nt) / SK) + int(tid) / SK;
        const bool valid = n < N;
        const size_t r0 = size_t(expert) * N + size_t(valid ? n : 0);
        const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
        for (int first = 0; first < (SINGLE ? 1 : pairs); first += MAXP) {
            const int nb = SINGLE ? pairs : min(MAXP, pairs - first);
            float acc[MAXP];
            ink2e_group_chains<T, WT, FMT, K, SK, 1, MAXP, 1, IO>(
                x, ink2_list + first, nb, w + r0 * ink2_row_stride<FMT, K>(),
                sc + (FMT == 0 ? size_t(0) : r0 * ink2_scale_stride<FMT, K>()), sub, acc);
            #pragma unroll
            for (int p = 0; p < MAXP; p++) {
                if (p >= nb) {
                    break;
                }
                const float v = ink2e_chain_total<SK>(acc[p]);
                if (valid && sub == 0) {
                    out[size_t(ink2_list[first + p]) * N + n] = static_cast<T>(v * inv);
                }
            }
        }
        """

    private static let plannedDownGroupBlocksKernel = rowLimitedKernel(
        name: "inkling2_experts_down_group_blocks",
        inputNames: ["x", "items", "order", "w", "sc", "gs"],
        outputNames: ["out"],
        source: plannedGroupPreamble + downGroupBlocksBody,
        header: expertsGemvHeader)

    /// NVFP4 planned grouped gate/up using preloaded 5-bit warp-coalesced scales (0 K-loop scale loads).
    private static let plannedGateUpGroupBlocksSc5Kernel = makePlannedGateUpSc5Kernel(
        withTouch: false)
    private static let plannedGateUpGroupBlocksSc5TouchKernel = makePlannedGateUpSc5Kernel(
        withTouch: true)
    private static func scaleBlock(_ lines: String) -> String {
        lines.replacingOccurrences(of: "\n", with: "\n" + String(repeating: " ", count: 20))
    }

    private static func packedScaleHeader(_ original: String) -> String? {
        var header = original
        // Two disjoint copies of the ten bits at offsets 7 and 18. Neither half can carry.
        guard
            let pair = header.range(
                of: scaleBlock(
                    """
                    sw >>= 10u;
                    return half2(
                        as_type<half>(ushort((baseP184 + (pair & 31u)) << 7)),
                        as_type<half>(ushort((baseP184 + ((pair >> 5) & 31u)) << 7)));
                    """))
        else { return nil }
        header.replaceSubrange(
            pair,
            with: scaleBlock(
                """
                sw >>= 10u;
                const uint spread = ((pair & 1023u) * 0x40080u) & 0x0F800F80u;
                return as_type<half2>(baseP184 * 0x800080u + spread);
                """))
        return header
    }

    private static func makePlannedGateUpSc5Kernel(withTouch: Bool) -> MLXFast.MLXFastKernel {
        let bits = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_UP_SC5_BITS"] != "0"
        let name = "inkling2_experts_gate_up_group_blocks_sc5" + (withTouch ? "_touch" : "")
        // SK=8, two adjacent halves per output. The 32/64/128-thread
        // launches all tile 1152 outputs exactly. A scale tile spans 32
        // lanes, a weight tile 64. Use the same linear index for both.
        let mapping =
            bits
            ? """
            constexpr bool tiled = WTILE && K == 2304 && N == 2304 && E == 128 && SK == 8;
            const uint u = threadgroup_position_in_grid.x * nt + tid;
            const int sub = int(tid % uint(SK));
            const uint local = tid / uint(SK);
            const int hsel = int(local & 1u);
            const int i = tiled ? int(u >> 4) : int(threadgroup_position_in_grid.x * (nt / uint(SK) / 2u) + (local >> 1u));
            const bool valid = tiled || i < N / 2;
            const uint row = tiled ? u >> 3 : uint(2 * (valid ? i : 0) + hsel);
            const size_t r0 = tiled ? size_t(uint(expert) * uint(N) + row) : size_t(expert) * uint(N) + row;
            const float inv = (gs[expert] / 2688.0f) * (NARROW_MUL ? 128.0f : 1.0f);
            constexpr uint TILE_STRIDE = (MODE == 2 || MODE == 6) ? 80u : ((MODE == 1) ? 96u : 48u);
            const device uint* tileBase = sc5 + (tiled ? (uint(r0) >> 2) * TILE_STRIDE
                : (size_t(expert) * uint(N / 4) + (row >> 2)) * TILE_STRIDE);
            const auto wBase = tiled ? w + ((uint(r0) >> 3) * uint(K) + (u & 63u) * 4u)
                : ink2e_sc5_weight_base<K, WTILE>(w, r0, uint(sub));
            """
            : """
            const int sub = int(tid) % SK;
            const int local = int(tid) / SK;
            const int hsel = local % 2;
            const int perTile = int(nt) / SK / 2;
            const int i = int(threadgroup_position_in_grid.x) * perTile + local / 2;
            const bool valid = i < N / 2;
            const uint row = uint(2 * (valid ? i : 0) + hsel);
            const size_t r0 = size_t(expert) * uint(N) + row;
            const float inv = (gs[expert] / 2688.0f) * (NARROW_MUL ? 128.0f : 1.0f);
            constexpr uint TILE_STRIDE = (MODE == 2 || MODE == 6) ? 80u : ((MODE == 1) ? 96u : 48u);
            const device uint* tileBase = sc5
                + (size_t(expert) * uint(N / 4) + (row >> 2)) * TILE_STRIDE;
            const auto wBase = ink2e_sc5_weight_base<K, WTILE>(w, r0, uint(sub));
            """
        return rowLimitedKernel(
            name: name + (bits ? "_bits" : ""),
            inputNames: (withTouch ? ["slcDep"] : []) + [
                "x", "items", "order", "w", "sc5", "sc", "gs", "caps",
            ],
            outputNames: ["out"],
            source: (withTouch ? "(void)slcDep;\n" : "") + plannedGroupPreamble + """

                \(mapping)
                const uint4 firstWeight = WTILE && sub < K / 32
                    ? *((const device uint4*)wBase) : uint4(0);
                const ink2e_sc5_regs scRegs = ink2e_sc5_preload<MODE>(tileBase, row & 3u, uint(sub));
                for (int first = 0; first < (SINGLE ? 1 : pairs); first += MAXP) {
                    const int nb = SINGLE ? pairs : min(MAXP, pairs - first);
                    float acc[MAXP];
                    ink2e_group_nvfp4_sc5_r1<T, WT, K, SK, MAXP, TOPK, (MODE == 6 ? 1 : MODE), PF1, MPOPT, ALL_FIT, SPLIT, NP4_OPT, WTILE, DEC_UNPACK, DEC_BITREV, SW_SHIFT, NARROW_MUL, UP_PLANE3>(
                        x, ink2_list + first, nb, wBase,
                        sc + r0 * ink2_scale_stride<1, K>(), scRegs, sub, acc, 1, row % (K == 2304 ? 8u : 4u), firstWeight);
                    if constexpr (PACK_PLAN && SINGLE && ACT_TABLE && SK == 8 && MAXP == 3) {
                        // The p-th ordered dot lands on sublane p in both halves.
                        float mine = ink2e_chain_total<SK>(acc[0]);
                        #pragma unroll
                        for (int p = 1; p < MAXP; ++p) {
                            if (p >= nb) break;
                            const float dot = ink2e_chain_total<SK>(acc[p]);
                            const float placed = simd_shuffle_up(dot, ushort(p));
                            if (sub == p) mine = placed;
                        }
                        const bool live = valid && sub < nb;
                        float factor = 0.0f;
                        if (live) {
                            const T value = static_cast<T>(mine * inv);
                            factor = caps[(uint(hsel) << 16u) + uint(as_type<ushort>(value))];
                        }
                        const float up = simd_shuffle_down(factor, ushort(SK));
                        if (live && hsel == 0) {
                            out[size_t(ink2_list[first + sub]) * (N / 2) + i] = static_cast<T>(factor * up);
                        }
                    } else {
                        #pragma unroll
                        for (int p = 0; p < MAXP; p++) {
                            if (p >= nb) {
                                break;
                            }
                            float g = ink2e_chain_total<SK>(acc[p]);
                            float u = simd_shuffle_down(g, ushort(SK));
                            if (valid && sub == 0 && hsel == 0) {
                                const T gT = static_cast<T>(g * inv), uT = static_cast<T>(u * inv);
                                if constexpr (ACT_TABLE) {
                                    out[size_t(ink2_list[first + p]) * (N / 2) + i] = static_cast<T>(
                                        caps[as_type<ushort>(gT)] * caps[65536u + as_type<ushort>(uT)]);
                                } else {
                                    g = float(gT);
                                    u = float(uT);
                                    const float gated = (metal::precise::tanh(g / caps[0]) * caps[0])
                                        * (1.0f / (1.0f + metal::precise::exp(-g)));
                                    const float a = gated * (metal::precise::tanh(u / caps[1]) * caps[1]);
                                    out[size_t(ink2_list[first + p]) * (N / 2) + i] = static_cast<T>(a);
                                }
                            }
                        }
                    }
                }
                """,
            header: bits
                ? (packedScaleHeader(expertsGemvHeader) ?? expertsGemvHeader) : expertsGemvHeader)
    }

    /// NVFP4 planned grouped down using preloaded 5-bit warp-coalesced scales (0 K-loop scale loads).
    private static let plannedDownGroupBlocksSc5Kernel = rowLimitedKernel(
        name: "inkling2_experts_down_group_blocks_sc5",
        inputNames: ["x", "items", "order", "w", "sc5", "sc", "gs"],
        outputNames: ["out"],
        source: plannedGroupPreamble + """

            const int sub = int(tid) % SK;
            const int n = int(threadgroup_position_in_grid.x) * (int(nt) / SK) + int(tid) / SK;
            const bool valid = n < N;
            const uint row = valid ? uint(n) : 0u;
            const size_t r0 = size_t(expert) * uint(N) + row;
            const float inv = (gs[expert] / 2688.0f) * (NARROW_MUL ? 128.0f : 1.0f);
            constexpr uint TILE_STRIDE = (MODE == 2) ? 80u : ((MODE == 1) ? 96u : 48u);
            const device uint* tileBase = sc5
                + (size_t(expert) * uint(N / 4) + (row >> 2)) * TILE_STRIDE;
            const auto wBase = ink2e_sc5_weight_base<K, WTILE>(w, r0, uint(sub));
            const uint4 firstWeight = WTILE && sub < K / 32
                ? *((const device uint4*)wBase) : uint4(0);
            const ink2e_sc5_regs scRegs = ink2e_sc5_preload<MODE>(tileBase, row & 3u, uint(sub));
            for (int first = 0; first < (SINGLE ? 1 : pairs); first += MAXP) {
                const int nb = SINGLE ? pairs : min(MAXP, pairs - first);
                float acc[MAXP];
                ink2e_group_nvfp4_sc5_r1<T, WT, K, SK, MAXP, 1, MODE, PF1, MPOPT, ALL_FIT, SPLIT, NP4_OPT, WTILE, DEC_UNPACK, DEC_BITREV, SW_SHIFT, NARROW_MUL>(
                    x, ink2_list + first, nb, wBase,
                    sc + r0 * ink2_scale_stride<1, K>(), scRegs, sub, acc, 1, row % (K == 2304 ? 8u : 4u), firstWeight);
                #pragma unroll
                for (int p = 0; p < MAXP; p++) {
                    if (p >= nb) {
                        break;
                    }
                    const float v = ink2e_chain_total<SK>(acc[p]);
                    if (valid && sub == 0) {
                        out[size_t(ink2_list[first + p]) * N + n] = static_cast<T>(v * inv);
                    }
                }
            }
            """,
        header: expertsGemvHeader,
        skipZeroParam: true)

    /// NVFP4 sc5 grouped down fused with the 1D capture post-MLP (`inkling2_post_mlp_cap1d`).
    /// One threadgroup per output tile of `PT` elements holds one `DT`-thread simdgroup per work item:
    /// each simdgroup runs `inkling2_experts_down_group_blocks_sc5`'s body for its item unchanged
    /// (same lanes, same chains, same `simd_shuffle` totals, same `T` rounding), writing its pair
    /// outputs to threadgroup memory instead of `y`. After one barrier, `PT` threads run the capture
    /// post-MLP for their element exactly as `inkling2_post_mlp_cap1d` (same sorted combine order,
    /// same conv, residual and captures). Removes one dependent launch and the `y` round-trip per visit.
    private static let fusedDownPostSc5Source = """
        const uint gtid = thread_index_in_threadgroup;
        const uint tid = gtid % uint(DT);
        const uint nt = uint(DT);
        const int item = int(gtid / uint(DT));
        const int live = min(ROWS, max(1, liveRows[0]));
        const bool sib = (ROWS == 3 || ROWS == 4) && (sibFlag[0] != 0);
        threadgroup T ysh[ROWS * TOPK][PT];
        threadgroup int rk_order[PACK_PLAN ? 1 : ROWS][PACK_PLAN ? 1 : TOPK];
        threadgroup float wl_ord[ROWS][TOPK];
        if constexpr (PACK_PLAN) {
            (void)idx;
            (void)order;
            if constexpr (!(PARTAIL && PARTAIL_SHUF && PT * ROWS <= 32 && sizeof(T) == 2)) {
                if (int(gtid) < live * TOPK) {
                    wl_ord[int(gtid) / TOPK][int(gtid) % TOPK] = wts[gtid];
                }
            }
        } else {
            // Ranks of each row's TOPK slots (the 1D kernel's PAR_RANK form: same ranks, same order).
            if (int(gtid) < live * TOPK) {
                const int rr = int(gtid) / TOPK, s = int(gtid) % TOPK;
                const uint mine = idx[gtid];
                int rank = 0;
                for (int u = 0; u < TOPK; u++) {
                    const uint iu = idx[rr * TOPK + u];
                    rank += (iu < mine || (iu == mine && u < s)) ? 1 : 0;
                }
                rk_order[rr][rank] = int(gtid);
                wl_ord[rr][rank] = wts[gtid];
            }
        }
        // The down work item of this simdgroup (the sc5 down kernel's body, y index -> item).
        uint ink2_pw = 0u;
        int expert = -1, pairs = 0, ink2_off = 0;
        if constexpr (PACK_PLAN) {
            ink2_pw = uint(items[item]);
            if constexpr (ROWS == 4) {
                pairs = int((ink2_pw >> 7u) & 7u);
            } else {
                pairs = int((ink2_pw >> 7u) & 3u);
            }
            expert = (pairs > 0) ? int(ink2_pw & 127u) : -1;
        } else {
            expert = items[item * 3];
            if (expert >= 0) {
                ink2_off = items[item * 3 + 1];
                pairs = items[item * 3 + 2];
            }
        }
        // The producer duplicates p0 into spare slots and records the
        // DT16 pair width in bits 24..25 (W4: width - 1 in bits 30..31). Real slots are still
        // bounded by pairs. W4 widens to np == 4 only where np 1..4 run the same per-pair FMA
        // sequence (NP4_OPT + MPOPT >= 1 + NARROW_MUL h8 decode); otherwise each item keeps pairs.
        if (expert >= 0) {
            const int sgPairs = (DT == 16 && PACK_PLAN && SINGLE && ROWS == 3 && TOPK == 8)
                ? int(ink2_pw >> 24u)
                : ((DT == 16 && PACK_PLAN && SINGLE && ROWS == 4 && TOPK == 8 && NP4_OPT && MPOPT >= 1
                    && NARROW_MUL && (DEC_UNPACK >= 1 || DEC_BITREV))
                    ? (int(ink2_pw >> 30u) + 1) : pairs);
            const auto ink2_list = ink2e_make_pair_list<PACK_PLAN, ROWS == 4>(order, ink2_pw, ink2_off);
            const int sub = int(tid) % SK;
            const int nl = int(tid) / SK;
            const int n = int(threadgroup_position_in_grid.x) * (int(nt) / SK) + nl;
            const bool valid = n < N;
            const uint row = valid ? uint(n) : 0u;
            const size_t r0 = size_t(expert) * uint(N) + row;
            const float inv = (gs[expert] / 2688.0f) * (NARROW_MUL ? 128.0f : 1.0f);
            constexpr uint TILE_STRIDE = (MODE == 2) ? 80u : ((MODE == 1) ? 96u : 48u);
            const device uint* tileBase = sc5
                + (size_t(expert) * uint(N / 4) + (row >> 2)) * TILE_STRIDE;
            const auto wBase = ink2e_sc5_weight_base<K, WTILE>(w, r0, uint(sub));
            const uint4 firstWeight = WTILE && sub < K / 32
                ? *((const device uint4*)wBase) : uint4(0);
            const ink2e_sc5_regs scRegs = ink2e_sc5_preload<MODE>(tileBase, row & 3u, uint(sub));
            for (int first = 0; first < (SINGLE ? 1 : pairs); first += MAXP) {
                const int nb = SINGLE ? sgPairs : min(MAXP, pairs - first);
                const int storePairs = SINGLE ? pairs : min(MAXP, pairs - first);
                float acc[MAXP];
                ink2e_group_nvfp4_sc5_r1<T, WT, K, SK, MAXP, 1, MODE, PF1, MPOPT, ALL_FIT, SPLIT, NP4_OPT, WTILE, DEC_UNPACK, DEC_BITREV, SW_SHIFT, NARROW_MUL>(
                    x, ink2_list + first, nb, wBase,
                    sc + r0 * ink2_scale_stride<1, K>(), scRegs, sub, acc, 1, row % (K == 2304 ? 8u : 4u), firstWeight);
                #pragma unroll
                for (int p = 0; p < MAXP; p++) {
                    if (p >= storePairs) {
                        break;
                    }
                    const float v = ink2e_chain_total<SK>(acc[p]);
                    if (valid && sub == 0) {
                        ysh[ink2_list[first + p]][nl] = static_cast<T>(v * inv);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (PARTAIL) {
            // One thread per (live row, element) instead of one thread per element walking the
            // live rows in a chain. Row t convolves entries q0 .. q0 + 2 of the sequence
            // [mp0, mp1, mp2, h3(0), h3(1), h3(2)] with its own h3 (q0 = t, or the sibling's
            // logical slot for a sibling last row: 1, the state after row 0; 2, depth-1 fork, the
            // state after row 1), as the chain's shift and sibling copies do.
            if constexpr (PARTAIL_SHUF && PT * ROWS <= 32 && sizeof(T) == 2) {
                if (gtid >= 32u) return;
                const bool active = int(gtid) < PT * live;
                const int t = active ? (int(gtid) / PT) : 0;
                const int j = active ? (int(gtid) - t * PT) : 0;
                const int e = int(threadgroup_position_in_grid.x) * PT + j;
                const bool valid_lane = active && (e < H);
                T h3 = T(0);
                if (valid_lane) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < TOPK; k++) {
                        const int slot = PACK_PLAN ? (t * TOPK + k) : rk_order[t][k];
                        const float wt = PACK_PLAN ? wts[slot] : wl_ord[t][k];
                        sum += float(ysh[slot][j]) * wt;
                    }
                    h3 = static_cast<T>(sum);
                }
                const ushort h3_bits = as_type<ushort>(h3);
                const int q0 = (sib && t == ROWS - 1) ? min(sibFlag[0], ROWS - 2) : t;
                T hh[3];
                if constexpr (ROWS <= 3) {
                    const T h3_r0 = as_type<T>(simd_shuffle(h3_bits, ushort(j)));
                    const T h3_r1 = as_type<T>(simd_shuffle(h3_bits, ushort(PT + j)));
                    if (!valid_lane) return;
                    const int mps1 = int(mp_strides[1]), mpe = e * int(mp_strides[2]);
                    hh[0] = mp[q0 * mps1 + mpe];
                    hh[1] = (q0 + 1 < 3) ? mp[(q0 + 1) * mps1 + mpe] : h3_r0;
                    hh[2] = (q0 + 2 < 3) ? mp[(q0 + 2) * mps1 + mpe] : ((q0 + 2 == 3) ? h3_r0 : h3_r1);
                } else {
                    ushort shuf[3];
                    #pragma unroll
                    for (int u = 0; u < 3; u++) {
                        const int q = q0 + u;
                        shuf[u] = simd_shuffle(h3_bits, ushort((q >= 3 ? (q - 3) : 0) * PT + j));
                    }
                    if (!valid_lane) return;
                    const int mps1 = int(mp_strides[1]), mpe = e * int(mp_strides[2]);
                    #pragma unroll
                    for (int u = 0; u < 3; u++) {
                        const int q = q0 + u;
                        hh[u] = (q < 3) ? mp[q * mps1 + mpe] : as_type<T>(shuf[u]);
                    }
                }
                const float4 c4 = ((const device float4*)cw)[e];
                const float norm = 1.0f / metal::precise::sqrt(float(5));
                float acc = fma(float(hh[0]), c4.x, 0.0f);
                acc = fma(float(hh[1]), c4.y, acc);
                acc = fma(float(hh[2]), c4.z, acc);
                const float now = float(h3);
                acc = fma(now, c4.w, acc);
                float yv = (acc + now) * norm;
                if (RR) yv = float(static_cast<T>(yv));
                out[size_t(t) * H + e] = static_cast<T>(res[size_t(t) * H + e] + yv);
                if constexpr (WRITE_RT) rt[size_t(t) * H + e] = h3;
                const size_t base = size_t(t) * 3;
                sn[(base + 0) * (2 * H) + e] = an[(base + 0) * H + e]; sn[(base + 0) * (2 * H) + H + e] = hh[1];
                sn[(base + 1) * (2 * H) + e] = an[(base + 1) * H + e]; sn[(base + 1) * (2 * H) + H + e] = hh[2];
                sn[(base + 2) * (2 * H) + e] = an[(base + 2) * H + e]; sn[(base + 2) * (2 * H) + H + e] = h3;
                return;
            }
            if (int(gtid) >= PT * live) return;
            const int t = int(gtid) / PT, j = int(gtid) - t * PT;
            const int e = int(threadgroup_position_in_grid.x) * PT + j;
            if (e >= H) return;
            const int mps1 = int(mp_strides[1]), mpe = e * int(mp_strides[2]);
            const float4 c4 = ((const device float4*)cw)[e];
            const float norm = 1.0f / metal::precise::sqrt(float(5));
            const int q0 = (sib && t == ROWS - 1) ? min(sibFlag[0], ROWS - 2) : t;
            T hh[3];
            #pragma unroll
            for (int u = 0; u < 3; u++) {
                const int q = q0 + u;
                if (q < 3) {
                    hh[u] = mp[q * mps1 + mpe];
                } else {
                    const int tq = q - 3;
                    float sq = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < TOPK; k++) {
                        const int slot = PACK_PLAN ? (tq * TOPK + k) : rk_order[tq][k];
                        sq += float(ysh[slot][j]) * wl_ord[tq][k];
                    }
                    hh[u] = static_cast<T>(sq);
                }
            }
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < TOPK; k++) {
                const int slot = PACK_PLAN ? (t * TOPK + k) : rk_order[t][k];
                sum += float(ysh[slot][j]) * wl_ord[t][k];
            }
            const T h3 = static_cast<T>(sum);
            float acc = fma(float(hh[0]), c4.x, 0.0f);
            acc = fma(float(hh[1]), c4.y, acc);
            acc = fma(float(hh[2]), c4.z, acc);
            const float now = float(h3);
            acc = fma(now, c4.w, acc);
            float yv = (acc + now) * norm;
            if (RR) yv = float(static_cast<T>(yv));
            out[size_t(t) * H + e] = static_cast<T>(res[size_t(t) * H + e] + yv);
            if constexpr (WRITE_RT) rt[size_t(t) * H + e] = h3;
            const size_t base = size_t(t) * 3;
            sn[(base + 0) * (2 * H) + e] = an[(base + 0) * H + e]; sn[(base + 0) * (2 * H) + H + e] = hh[1];
            sn[(base + 1) * (2 * H) + e] = an[(base + 1) * H + e]; sn[(base + 1) * (2 * H) + H + e] = hh[2];
            sn[(base + 2) * (2 * H) + e] = an[(base + 2) * H + e]; sn[(base + 2) * (2 * H) + H + e] = h3;
            return;
        }
        // The 1D capture post-MLP for this tile's elements.
        if (int(gtid) >= PT) return;
        const int e = int(threadgroup_position_in_grid.x) * PT + int(gtid);
        if (e >= H) return;
        const int mps1 = int(mp_strides[1]), mpe = e * int(mp_strides[2]);
        const float4 c4 = ((const device float4*)cw)[e];
        const float norm = 1.0f / metal::precise::sqrt(float(5));
        T h0 = mp[mpe], h1 = mp[mps1 + mpe], h2 = mp[2 * mps1 + mpe];
        T sh0 = h0, sh1 = h1, sh2 = h2;
        for (int t = 0; t < live; t++) {
            if (sib && t == ROWS - 1) { h0 = sh0; h1 = sh1; h2 = sh2; }
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < TOPK; k++) {
                const int slot = PACK_PLAN ? (t * TOPK + k) : rk_order[t][k];
                sum += float(ysh[slot][gtid]) * wl_ord[t][k];
            }
            const T h3 = static_cast<T>(sum);
            float acc = fma(float(h0), c4.x, 0.0f);
            acc = fma(float(h1), c4.y, acc);
            acc = fma(float(h2), c4.z, acc);
            const float now = float(h3);
            acc = fma(now, c4.w, acc);
            float yv = (acc + now) * norm;
            if (RR) yv = float(static_cast<T>(yv));
            out[size_t(t) * H + e] = static_cast<T>(res[size_t(t) * H + e] + yv);
            if constexpr (WRITE_RT) rt[size_t(t) * H + e] = h3;
            const size_t base = size_t(t) * 3;
            sn[(base + 0) * (2 * H) + e] = an[(base + 0) * H + e]; sn[(base + 0) * (2 * H) + H + e] = h1;
            sn[(base + 1) * (2 * H) + e] = an[(base + 1) * H + e]; sn[(base + 1) * (2 * H) + H + e] = h2;
            sn[(base + 2) * (2 * H) + e] = an[(base + 2) * H + e]; sn[(base + 2) * (2 * H) + H + e] = h3;
            h0 = h1; h1 = h2; h2 = h3;
            if (sib && t == min(sibFlag[0], ROWS - 2) - 1) { sh0 = h0; sh1 = h1; sh2 = h2; }
        }
        """

    private static let directDownEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_SC5_DIRECT_DOWN"] != "0"
    private static let fusedDownPostSc5Kernel = makeFusedDownPostSc5Kernel(direct: false)
    private static let directDownPostSc5Kernel = makeFusedDownPostSc5Kernel(direct: true)

    /// `DARKBLOOM_INKLING2_W20_MX_FUSED_DOWN_POST=0` keeps the separate MXFP8 sc3 down and capture
    /// post-MLP launches (default ON). Otherwise MXFP8 verify visits run `fusedDownPostMxSc3Kernel`:
    /// `fusedDownPostSc5Source` with each `DT`-thread simdgroup running
    /// `inkling2_experts_down_group_blocks_mxsc3`'s body for its item unchanged (same `DT`, lanes,
    /// sublane chains, `simd_shuffle` totals, `MX_PLANE` reads and `T` rounding), stored to `ysh`
    /// instead of `y`. The capture tail is the sc5 fused tail (bit-identical to
    /// `inkling2_post_mlp_cap1d`). Same bits; one dependent launch and the `y` round-trip fewer.
    static let w20MxFusedDownPostEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_W20_MX_FUSED_DOWN_POST"] != "0"
    private static let fusedDownPostMxSc3Kernel: MLXFast.MLXFastKernel? = {
        let source = fusedDownPostSc5Source
        guard let start = source.range(of: "if (expert >= 0) {\n    const int sgPairs"),
            let end = source.range(
                of: "threadgroup_barrier(mem_flags::mem_threadgroup);",
                range: start.upperBound ..< source.endIndex)
        else { return nil }
        var mx = source
        mx.replaceSubrange(
            start.lowerBound ..< end.lowerBound,
            with: """
                if (expert >= 0) {
                    const auto ink2_list = ink2e_make_pair_list<PACK_PLAN, ROWS == 4>(order, ink2_pw, ink2_off);
                    const int sub = int(tid) % SK;
                    const int nl = int(tid) / SK;
                    const int n = int(threadgroup_position_in_grid.x) * (int(nt) / SK) + nl;
                    const bool valid = n < N;
                    const uint row = valid ? uint(n) : 0u;
                    const size_t r0 = size_t(expert) * uint(N) + row;
                    const auto tileBase = sc3 + (size_t(expert) * uint(N / 4) + (row >> 2)) * 32u;
                    const ink2e_mxsc3_regs scRegs = ink2e_mxsc3_preload<MODE>(tileBase, row & 3u, uint(sub));
                    for (int first = 0; first < (SINGLE ? 1 : pairs); first += MAXP) {
                        const int nb = SINGLE ? pairs : min(MAXP, pairs - first);
                        float acc[MAXP];
                        ink2e_group_mxfp8_sc3_r1<T, WT, K, SK, MAXP, 1, PF1, ALL_FIT, MXOPT, MX_U4, MX_PLANE>(
                            x, ink2_list + first, nb, w + (MX_PLANE ? (r0 >> 2) * (K + 32) : r0 * ink2_row_stride<2, K>()),
                            sc + r0 * ink2_scale_stride<2, K>(), scRegs, sub, acc, 1, row & 3u);
                        #pragma unroll
                        for (int p = 0; p < MAXP; p++) {
                            if (p >= nb) break;
                            const float v = ink2e_chain_total<SK>(acc[p]);
                            if (valid && sub == 0) ysh[ink2_list[first + p]][nl] = static_cast<T>(v);
                        }
                    }
                }

                """)
        return MLXFast.metalKernel(
            name: "inkling2_experts_down_post_mxsc3",
            inputNames: [
                "x", "items", "order", "w", "sc3", "sc", "liveRows",
                "idx", "wts", "mp", "cw", "res", "an", "sibFlag",
            ],
            outputNames: ["out", "rt", "sn"],
            source: mx, header: expertsGemvHeader, ensureRowContiguous: false)
    }()

    private static func makeFusedDownPostSc5Kernel(direct: Bool) -> MLXFast.MLXFastKernel {
        let tail =
            direct
            && ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DOWN_TAIL_INDEX"] != "0"
        var source = fusedDownPostSc5Source
        var header = expertsGemvHeader
        if direct {
            // Mode 3 stores the low four base bits in even lanes and the high two in odd lanes.
            guard let base = header.range(of: "const uint my = (w0 >> 30)"),
                let endBase = header.range(
                    of: "r.sw0 = w0;", range: base.upperBound ..< header.endIndex)
            else { return fusedDownPostSc5Kernel }
            header.replaceSubrange(
                base.lowerBound ..< endBase.lowerBound,
                with: scaleBlock(
                    """
                    const uint part = (sub & 1u) ? ((w0 >> 30) << 4) : ((w0 >> 30) | ((w1 >> 28) & 12u));
                    const uint baseCode = part | simd_shuffle_xor(part, 1u);

                    """))
            guard let packed = packedScaleHeader(header) else { return fusedDownPostSc5Kernel }
            header = packed

            // Two consecutive DT16 groups cover one four-row scale and weight tile.
            guard let start = source.range(of: "    const int sub = int(tid) % SK;"),
                let end = source.range(
                    of: "    const uint4 firstWeight", range: start.upperBound ..< source.endIndex)
            else { return fusedDownPostSc5Kernel }
            source.replaceSubrange(
                start.lowerBound ..< end.lowerBound,
                with: """
                        const uint sub = tid & 7u, nl = tid >> 3u;
                        const uint group = threadgroup_position_in_grid.x;
                        const uint row = (group << 1) + nl;
                        const bool valid = true;
                        const uint tile = uint(expert) * uint(N / 4) + (group >> 1);
                        const uint lane32 = (group & 1u) * nt + tid;
                        const uint r0 = tile * 4u + (lane32 >> 3);
                        const float inv = (gs[expert] / 2688.0f) * (NARROW_MUL ? 128.0f : 1.0f);
                        const device uint* tileBase = sc5 + tile * 48u;
                        const device WT* wBase = w + (tile * uint(4 * (K / 8)) + lane32 * 4u);

                    """)
            source = source.replacingOccurrences(of: "active && (e < H)", with: "active")
        }
        if tail {
            // Direct requires PT=2, H=2304, ROWS=3 or 4. Inactive lanes
            // participate in the shuffle but never use its result. The
            // largest state index is 4 * 3 * 2 * H - 1. Read the fork once.
            source =
                source
                .replacingOccurrences(
                    of: "active ? (int(gtid) - t * PT) : 0", with: "int(gtid & 1u)"
                )
                .replacingOccurrences(of: "size_t(t) * H + e", with: "uint(t) * H + uint(e)")
                .replacingOccurrences(
                    of: "const size_t base = size_t(t) * 3;", with: "const uint base = uint(t) * 3;"
                )
                .replacingOccurrences(of: "min(sibFlag[0], ROWS - 2)", with: "sibSlot")
                .replacingOccurrences(
                    of: "const bool sib = (ROWS == 3 || ROWS == 4) && (sibFlag[0] != 0);",
                    with:
                        "const int sibSlot = min(sibFlag[0], ROWS - 2); const bool sib = sibSlot != 0;"
                )
        }
        let name =
            direct ? "inkling2_experts_down_post_sc5_direct" : "inkling2_experts_down_post_sc5"
        return MLXFast.metalKernel(
            name: name + (tail ? "_idx" : ""),
            inputNames: [
                "x", "items", "order", "w", "sc5", "sc", "gs", "liveRows",
                "idx", "wts", "mp", "cw", "res", "an", "sibFlag",
            ],
            outputNames: ["out", "rt", "sn"],
            source: source, header: header, ensureRowContiguous: false)
    }

    /// The capture post-MLP's inputs for one verify layer visit. When bound, the NVFP4 sc5 down
    /// launch of `expertsUpDown` runs `fusedDownPostSc5Kernel` instead and stores its three
    /// outputs in `result`; the caller then skips its own post-MLP launch.
    final class FusedPostRequest: @unchecked Sendable {
        let indices: MLXArray, routeWeights: MLXArray, postMLPPrev: MLXArray, convFlat: MLXArray
        let residual: MLXArray, postAttnState: MLXArray, liveRows: MLXArray, sibling: MLXArray
        let rows: Int, writeRT: Bool, referenceRounding: Bool
        var result: [MLXArray]? = nil
        init(
            indices: MLXArray, routeWeights: MLXArray, postMLPPrev: MLXArray, convFlat: MLXArray,
            residual: MLXArray, postAttnState: MLXArray, liveRows: MLXArray, sibling: MLXArray,
            rows: Int, writeRT: Bool, referenceRounding: Bool
        ) {
            self.indices = indices
            self.routeWeights = routeWeights
            self.postMLPPrev = postMLPPrev
            self.convFlat = convFlat
            self.residual = residual
            self.postAttnState = postAttnState
            self.liveRows = liveRows
            self.sibling = sibling
            self.rows = rows
            self.writeRT = writeRT
            self.referenceRounding = referenceRounding
        }
    }
    @TaskLocal static var fusedPostRequest: FusedPostRequest? = nil
    /// `DARKBLOOM_INKLING2_FUSED_DOWN_POST=0` keeps the separate down and capture post-MLP launches.
    static let fusedDownPostEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_FUSED_DOWN_POST"] != "0"
    /// `DARKBLOOM_INKLING2_FUSED_DOWN_POST_PAR_ROWS` (default 1): the fused down + capture post-MLP
    /// tail runs one thread per (live row, element) instead of `PT` threads each walking the live
    /// rows in a chain; each thread re-sums the earlier rows' combines its conv needs from `ysh`.
    /// Same sums, same conv chain, same stores: same bits. 0 = the record's chain.
    static let fusedDownPostParallelRows =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_FUSED_DOWN_POST_PAR_ROWS"] != "0"
    /// `DARKBLOOM_INKLING2_FUSED_DOWN_DT16=0` disables `Halb-Kachel` (`DT=16, PT=2, TG=384, PF1=1`)
    /// on `W=3` (and, with `W12_ROWS4_FAST`, `W=4`: `TG=512`) packed-plan `fusedDownPostSc5` (default ON; `0-ULP`, halves TG size `768 -> 384` for
    /// `2` concurrent TGs/core and `1,152` TGs with zero-divergence `simd_max(pairs)` pairing).
    static let fusedDownPostDT16Enabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_FUSED_DOWN_DT16"] != "0"
    /// `DARKBLOOM_INKLING2_PARTAIL_SHUF=0` disables reusing each live row's rounded `h3` MoE combine
    /// across SIMD group 0 via `simd_shuffle` inside `PARTAIL` when `PT * ROWS <= 32` (default ON; 0-ULP).
    static let fusedDownPostParTailShuf =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PARTAIL_SHUF"] != "0"
    /// `DARKBLOOM_INKLING2_W12_ROWS4_FAST=0` restores the `W<=3` limits of the packed plan and of
    /// `DT16` `fusedDownPostSc5` (default ON): `W=4` plans pack `7-bit expert | 3-bit count |
    /// 4 x 5-bit pair | 2-bit (DT16 pair width - 1)` and run the `DT=16, PT=2, TG=512` fused down.
    static let w12Rows4FastEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_W12_ROWS4_FAST"]?
            .lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) } ?? true
    }()
    /// `DARKBLOOM_INKLING2_PACK_PLAN`: packs each `W<=3` expert plan item into one 32-bit word
    /// (`7-bit expert | 2-bit count | 3 x 5-bit pair`, with `pair = 8*row + ascendingExpertRank`),
    /// scatters exact score-normalized FP32 weights into `pair` order, and removes `order` loads
    /// and rank reconstruction across all 576 `fusedDownPostSc5` / `postMLP*` threadgroups
    /// (default ON when `D7_6` ON, else OFF; `0-ULP`).
    static let packPlanEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_PACK_PLAN"]?.lowercased()
        return raw.map { !["0", "false", "off", "no"].contains($0) }
            ?? Inkling2BytesProjection.d76Enabled
    }()

    static func canUsePackedPlan(
        dtype: DType, rows: Int, experts: Int, topK: Int,
        gateUp: Inkling2ExpertWeights, down: Inkling2ExpertWeights
    ) -> Bool {
        guard packPlanEnabled, Inkling2Diagnostics.section == nil,
            (2 ... 3).contains(rows) || (rows == 4 && w12Rows4FastEnabled), experts == 128,
            topK == 8,
            expertGroupGemv, expertGroupPlanned, narrowOperands,
            gemvSite("up"), gemvSite("down")
        else { return false }
        let blockForm = [1, 3, 4].contains(expertGroupBlockForm) ? expertGroupBlockForm : 2
        let block =
            (1 ... (blockForm == 1 ? 8 : 4)).contains(expertGroupBlock)
                && rows >= expertGroupBlockFrom ? expertGroupBlock : 0
        let groupRows =
            block > 0 ? max(expertGroupMaxRows, expertGroupBlockRows) : expertGroupMaxRows
        guard rows <= groupRows, block > 0 || rows * topK <= pairsPerChunk else { return false }
        let upOp = operandType(
            x: dtype, weight: gateUp.weight.dtype, dense: gateUp.format == .dense)
        let dnOp = operandType(x: dtype, weight: down.weight.dtype, dense: down.format == .dense)
        return upOp != .float32 && dnOp != .float32
    }

    /// MXFP8 planned grouped gate/up using preloaded 3-bit warp-coalesced scales (0 K-loop scale loads).
    private static let plannedGateUpGroupBlocksMxSc3Kernel = makePlannedGateUpMxSc3Kernel(
        withTouch: false)
    private static let plannedGateUpGroupBlocksMxSc3TouchKernel = makePlannedGateUpMxSc3Kernel(
        withTouch: true)
    private static let plannedGateUpGroupBlocksMxSc3SublaneKernel = makePlannedGateUpMxSc3Kernel(
        withTouch: false, sublane: true)
    private static let plannedGateUpGroupBlocksMxSc3SublaneTouchKernel =
        makePlannedGateUpMxSc3Kernel(withTouch: true, sublane: true)
    /// `DARKBLOOM_INKLING2_W8_MX_ACT_SUBLANE=0` keeps the serial per-pair MXFP8 gate/up epilogue.
    /// Default on: packed single-block `MAXP == 3` table epilogues place the p-th dot on sublane p
    /// and read both activation factors in parallel, as the NVFP4 sc5 gate/up does. Same factors,
    /// same product, same BF16 store: same bits.
    static let mxActSublaneEnabled =
        ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_W8_MX_ACT_SUBLANE"] != "0"
    private static let mxSc3SublaneEpilogue = """
            if constexpr (PACK_PLAN && SINGLE && ACT_TABLE && SK == 8 && MAXP == 3) {
                float mine = ink2e_chain_total<SK>(acc[0]);
                #pragma unroll
                for (int p = 1; p < MAXP; ++p) {
                    if (p >= nb) break;
                    const float placed = simd_shuffle_up(ink2e_chain_total<SK>(acc[p]), ushort(p));
                    if (sub == p) mine = placed;
                }
                const bool live = valid && sub < nb;
                float factor = 0.0f;
                if (live) factor = caps[(uint(hsel) << 16u) + uint(as_type<ushort>(static_cast<T>(mine)))];
                const float up = simd_shuffle_down(factor, ushort(SK));
                if (live && hsel == 0) out[size_t(ink2_list[first + sub]) * (N / 2) + i] = static_cast<T>(factor * up);
                continue;
            }

        """
    private static func makePlannedGateUpMxSc3Kernel(withTouch: Bool, sublane: Bool = false)
        -> MLXFast.MLXFastKernel
    {
        let baseName =
            withTouch
            ? "inkling2_experts_gate_up_group_blocks_mxsc3_touch"
            : "inkling2_experts_gate_up_group_blocks_mxsc3"
        let lead: String = (withTouch ? "(void)slcDep;\n" : "") + plannedGroupPreamble
        let epilogue: String = sublane ? mxSc3SublaneEpilogue : ""
        return rowLimitedKernel(
            name: sublane ? baseName + "_sl" : baseName,
            inputNames: (withTouch ? ["slcDep"] : []) + [
                "x", "items", "order", "w", "sc3", "sc", "caps",
            ],
            outputNames: ["out"],
            source: lead + """

                const int sub = int(tid) % SK, local = int(tid) / SK, hsel = local % 2, perTile = int(nt) / SK / 2;
                const int i = int(threadgroup_position_in_grid.x) * perTile + local / 2;
                const bool valid = i < N / 2;
                const uint row = uint(2 * (valid ? i : 0) + hsel);
                const size_t r0 = size_t(expert) * uint(N) + row;
                const auto tileBase = sc3 + (size_t(expert) * uint(N / 4) + (row >> 2)) * 32u;
                const ink2e_mxsc3_regs scRegs = ink2e_mxsc3_preload<MODE>(tileBase, row & 3u, uint(sub));
                for (int first = 0; first < (SINGLE ? 1 : pairs); first += MAXP) {
                    const int nb = SINGLE ? pairs : min(MAXP, pairs - first);
                    float acc[MAXP];
                    ink2e_group_mxfp8_sc3_r1<T, WT, K, SK, MAXP, TOPK, PF1, ALL_FIT, MXOPT, MX_U4, MX_PLANE>(
                        x, ink2_list + first, nb, w + (MX_PLANE ? (r0 >> 2) * (K + 32) : r0 * ink2_row_stride<2, K>()),
                        sc + r0 * ink2_scale_stride<2, K>(), scRegs, sub, acc, 1, row & 3u);

                """ + epilogue + """
                        #pragma unroll
                        for (int p = 0; p < MAXP; p++) {
                            if (p >= nb) break;
                            float g = ink2e_chain_total<SK>(acc[p]), u = simd_shuffle_down(g, ushort(SK));
                            if (valid && sub == 0 && hsel == 0) {
                                if constexpr (ACT_TABLE) {
                                    out[size_t(ink2_list[first + p]) * (N / 2) + i] = static_cast<T>(
                                        caps[as_type<ushort>(static_cast<T>(g))] * caps[65536u + as_type<ushort>(static_cast<T>(u))]);
                                } else {
                                g = float(static_cast<T>(g)); u = float(static_cast<T>(u));
                                const float gated = (metal::precise::tanh(g / caps[0]) * caps[0]) * (1.0f / (1.0f + metal::precise::exp(-g)));
                                out[size_t(ink2_list[first + p]) * (N / 2) + i] = static_cast<T>(gated * (metal::precise::tanh(u / caps[1]) * caps[1]));
                                }
                            }
                        }
                    }
                    """,
            header: expertsGemvHeader)
    }

    /// MXFP8 planned grouped down using preloaded 3-bit warp-coalesced scales (0 K-loop scale loads).
    private static let plannedDownGroupBlocksMxSc3Kernel = rowLimitedKernel(
        name: "inkling2_experts_down_group_blocks_mxsc3",
        inputNames: ["x", "items", "order", "w", "sc3", "sc"],
        outputNames: ["out"],
        source: plannedGroupPreamble + """

            const int sub = int(tid) % SK, n = int(threadgroup_position_in_grid.x) * (int(nt) / SK) + int(tid) / SK;
            const bool valid = n < N;
            const uint row = valid ? uint(n) : 0u;
            const size_t r0 = size_t(expert) * uint(N) + row;
            const auto tileBase = sc3 + (size_t(expert) * uint(N / 4) + (row >> 2)) * 32u;
            const ink2e_mxsc3_regs scRegs = ink2e_mxsc3_preload<MODE>(tileBase, row & 3u, uint(sub));
            for (int first = 0; first < (SINGLE ? 1 : pairs); first += MAXP) {
                const int nb = SINGLE ? pairs : min(MAXP, pairs - first);
                float acc[MAXP];
                ink2e_group_mxfp8_sc3_r1<T, WT, K, SK, MAXP, 1, PF1, ALL_FIT, MXOPT, MX_U4, MX_PLANE>(
                    x, ink2_list + first, nb, w + (MX_PLANE ? (r0 >> 2) * (K + 32) : r0 * ink2_row_stride<2, K>()),
                    sc + r0 * ink2_scale_stride<2, K>(), scRegs, sub, acc, 1, row & 3u);
                #pragma unroll
                for (int p = 0; p < MAXP; p++) {
                    if (p >= nb) break;
                    const float v = ink2e_chain_total<SK>(acc[p]);
                    if (valid && sub == 0) out[size_t(ink2_list[first + p]) * N + n] = static_cast<T>(v);
                }
            }
            """,
        header: expertsGemvHeader,
        skipZeroParam: true)

    private static func gemv2Pre(up: Bool) -> String {
        up
            ? "const int g0 = int(thread_position_in_grid.x), sub = g0 % SK, hsel = (g0 / SK) & 1, gid = g0 / (SK * 2);\nconst bool valid = gid < idx_shape[0] * TOPK * (N / 2);\nconst int pair = valid ? gid / (N / 2) : 0, i = valid ? gid % (N / 2) : 0, expert = int(idx[pair]);\nconst uint row = uint(2 * i + hsel);\n"
            : "const int g0 = int(thread_position_in_grid.x), sub = g0 % SK, gid = g0 / SK;\nconst bool valid = gid < idx_shape[0] * TOPK * N;\nconst int pair = valid ? gid / N : 0, n = valid ? gid % N : 0, expert = int(idx[pair]);\nconst uint row = uint(n);\n"
    }
    private static func gemv2Epi(up: Bool, nvfp4: Bool) -> String {
        if up {
            return
                "float g = ink2e_chain_total<SK>(acc[0]), u = simd_shuffle_down(g, ushort(SK));\nif (valid && sub == 0 && hsel == 0) {\n"
                + (nvfp4
                    ? "const float inv = (gs[expert] / 2688.0f) * (NARROW_MUL ? 128.0f : 1.0f); const T gT = static_cast<T>(g * inv), uT = static_cast<T>(u * inv);\n"
                    : "const T gT = static_cast<T>(g), uT = static_cast<T>(u);\n")
                + "if constexpr (ACT_TABLE) { out[size_t(pair) * (N / 2) + i] = static_cast<T>(caps[as_type<ushort>(gT)] * caps[65536u + as_type<ushort>(uT)]); }\n"
                + "else { g = float(gT); u = float(uT); const float gd = (metal::precise::tanh(g / caps[0]) * caps[0]) * (1.0f / (1.0f + metal::precise::exp(-g)));\nout[size_t(pair) * (N / 2) + i] = static_cast<T>(gd * (metal::precise::tanh(u / caps[1]) * caps[1])); }\n}\n"
        }
        return
            "const float v = ink2e_chain_total<SK>(acc[0]);\nif (valid && sub == 0) out[size_t(pair) * N + n] = static_cast<T>("
            + (nvfp4 ? "v * ((gs[expert] / 2688.0f) * (NARROW_MUL ? 128.0f : 1.0f))" : "v") + ");\n"
    }
    private static func mxP6BlockLoop(div: String) -> String {
        """
        const size_t r0 = size_t(expert) * uint(N) + row, wIdx = size_t(expert) * uint(N / 4) + (row >> 2);
        const ink2e_mxsc3_regs scRegs = ink2e_mxsc3_preload<MODE>(sc3 + wIdx * 32u, row & 3u, uint(sub));
        for (int first = 0; first < (SINGLE ? 1 : pairs); first += MAXP) {
            const int nb = SINGLE ? pairs : min(MAXP, pairs - first); float acc[MAXP];
            if (nb == 1) ink2e_mxp6_dot_r1<T, WT, K, SK, 1, \(div), ALL_FIT>(x, ink2_list + first, w + r0 * ink2_row_stride<2, K>(), sc + r0 * ink2_scale_stride<2, K>(), p6, p6Off, esc, lut32, wIdx, scRegs, sub, lane, acc);
            else if (P6_MAXB >= 2 && nb == 2) ink2e_mxp6_dot_r1<T, WT, K, SK, 2, \(div), ALL_FIT>(x, ink2_list + first, w + r0 * ink2_row_stride<2, K>(), sc + r0 * ink2_scale_stride<2, K>(), p6, p6Off, esc, lut32, wIdx, scRegs, sub, lane, acc);
            else ink2e_group_mxfp8_sc3_r1<T, WT, K, SK, MAXP, \(div), PF1, ALL_FIT, MXOPT>(x, ink2_list + first, nb, w + r0 * ink2_row_stride<2, K>(), sc + r0 * ink2_scale_stride<2, K>(), scRegs, sub, acc, 1);

        """
    }
    private static let gateUpGemv2Sc5Kernel = rowLimitedKernel(
        name: "inkling2_experts_gate_up_gemv2_sc5",
        inputNames: ["x", "idx", "w", "sc5", "sc", "gs", "caps"], outputNames: ["out"],
        source: gemv2Pre(up: true) + """
            const size_t r0 = size_t(expert) * uint(N) + row;
            constexpr uint TS = (MODE == 2 || MODE == 6) ? 80u : ((MODE == 1) ? 96u : 48u);
            const ink2e_sc5_regs scR = ink2e_sc5_preload<MODE>(sc5 + (size_t(expert) * uint(N / 4) + (row >> 2)) * TS, row & 3u, uint(sub));
            int pl[1] = {pair}; float acc[1];
            ink2e_group_nvfp4_sc5_r1<T, WT, K, SK, 1, TOPK, (MODE == 6 ? 1 : MODE), PF1, 0, ALL_FIT, SPLIT, false, false, DEC_UNPACK, DEC_BITREV, SW_SHIFT, NARROW_MUL>(x, pl, 1, w + r0 * ink2_row_stride<1, K>(), sc + r0 * ink2_scale_stride<1, K>(), scR, sub, acc, 1);
            """ + gemv2Epi(up: true, nvfp4: true), header: expertsGemvHeader)

    private static let downGemv2Sc5Kernel = rowLimitedKernel(
        name: "inkling2_experts_down_gemv2_sc5",
        inputNames: ["x", "idx", "w", "sc5", "sc", "gs"], outputNames: ["out"],
        source: gemv2Pre(up: false) + """
            const size_t r0 = size_t(expert) * uint(N) + row;
            constexpr uint TS = (MODE == 2) ? 80u : ((MODE == 1) ? 96u : 48u);
            const ink2e_sc5_regs scR = ink2e_sc5_preload<MODE>(sc5 + (size_t(expert) * uint(N / 4) + (row >> 2)) * TS, row & 3u, uint(sub));
            int pl[1] = {pair}; float acc[1];
            ink2e_group_nvfp4_sc5_r1<T, WT, K, SK, 1, 1, MODE, PF1, 0, ALL_FIT, SPLIT, false, false, DEC_UNPACK, DEC_BITREV, SW_SHIFT, NARROW_MUL>(x, pl, 1, w + r0 * ink2_row_stride<1, K>(), sc + r0 * ink2_scale_stride<1, K>(), scR, sub, acc, 1);
            """ + gemv2Epi(up: false, nvfp4: true), header: expertsGemvHeader)

    private static let gateUpGemv2MxP6Kernel = rowLimitedKernel(
        name: "inkling2_experts_gate_up_gemv2_mxp6",
        inputNames: ["x", "idx", "w", "sc3", "sc", "p6", "p6Off", "esc", "lut32", "caps"],
        outputNames: ["out"],
        source: gemv2Pre(up: true) + """
            const uint lane = thread_index_in_simdgroup;
            const size_t r0 = size_t(expert) * uint(N) + row, wIdx = size_t(expert) * uint(N / 4) + (row >> 2);
            const ink2e_mxsc3_regs scR = ink2e_mxsc3_preload<MODE>(sc3 + wIdx * 32u, row & 3u, uint(sub));
            int pl[1] = {pair}; float acc[1];
            if constexpr (USE_P6) ink2e_mxp6_dot_r1<T, WT, K, SK, 1, TOPK, ALL_FIT>(x, pl, w + r0 * ink2_row_stride<2, K>(), sc + r0 * ink2_scale_stride<2, K>(), p6, p6Off, esc, lut32, wIdx, scR, sub, lane, acc);
            else ink2e_group_mxfp8_sc3_r1<T, WT, K, SK, 1, TOPK, PF1, ALL_FIT, 0>(x, pl, 1, w + r0 * ink2_row_stride<2, K>(), sc + r0 * ink2_scale_stride<2, K>(), scR, sub, acc, 1);
            """ + gemv2Epi(up: true, nvfp4: false), header: expertsGemvHeader)

    private static let downGemv2MxP6Kernel = rowLimitedKernel(
        name: "inkling2_experts_down_gemv2_mxp6",
        inputNames: ["x", "idx", "w", "sc3", "sc", "p6", "p6Off", "esc", "lut32"],
        outputNames: ["out"],
        source: gemv2Pre(up: false) + """
            const uint lane = thread_index_in_simdgroup;
            const size_t r0 = size_t(expert) * uint(N) + row, wIdx = size_t(expert) * uint(N / 4) + (row >> 2);
            const ink2e_mxsc3_regs scR = ink2e_mxsc3_preload<MODE>(sc3 + wIdx * 32u, row & 3u, uint(sub));
            int pl[1] = {pair}; float acc[1];
            if constexpr (USE_P6) ink2e_mxp6_dot_r1<T, WT, K, SK, 1, 1, ALL_FIT>(x, pl, w + r0 * ink2_row_stride<2, K>(), sc + r0 * ink2_scale_stride<2, K>(), p6, p6Off, esc, lut32, wIdx, scR, sub, lane, acc);
            else ink2e_group_mxfp8_sc3_r1<T, WT, K, SK, 1, 1, PF1, ALL_FIT, 0>(x, pl, 1, w + r0 * ink2_row_stride<2, K>(), sc + r0 * ink2_scale_stride<2, K>(), scR, sub, acc, 1);
            """ + gemv2Epi(up: false, nvfp4: false), header: expertsGemvHeader)

    private static let plannedGateUpGroupBlocksMxP6Kernel = makePlannedGateUpMxP6Kernel(
        withTouch: false)
    private static let plannedGateUpGroupBlocksMxP6TouchKernel = makePlannedGateUpMxP6Kernel(
        withTouch: true)
    private static func makePlannedGateUpMxP6Kernel(withTouch: Bool) -> MLXFast.MLXFastKernel {
        rowLimitedKernel(
            name: withTouch
                ? "inkling2_experts_gate_up_group_blocks_mxp6_touch"
                : "inkling2_experts_gate_up_group_blocks_mxp6",
            inputNames: (withTouch ? ["slcDep"] : []) + [
                "x", "items", "order", "w", "sc3", "sc", "p6", "p6Off", "esc", "lut32", "caps",
            ], outputNames: ["out"],
            source: (withTouch ? "(void)slcDep;\n" : "") + plannedGroupPreamble + "\n" + """
                const int sub = int(tid) % SK, local = int(tid) / SK, hsel = local % 2, perTile = int(nt) / SK / 2;
                const uint lane = thread_index_in_simdgroup;
                const int i = int(threadgroup_position_in_grid.x) * perTile + local / 2;
                const bool valid = i < N / 2; const uint row = uint(2 * (valid ? i : 0) + hsel);
                """ + "\n" + mxP6BlockLoop(div: "TOPK") + """
                        #pragma unroll
                        for (int p = 0; p < MAXP; p++) {
                            if (p >= nb) break;
                            float g = ink2e_chain_total<SK>(acc[p]), u = simd_shuffle_down(g, ushort(SK));
                            if (valid && sub == 0 && hsel == 0) {
                                if constexpr (ACT_TABLE) {
                                    out[size_t(ink2_list[first + p]) * (N / 2) + i] = static_cast<T>(
                                        caps[as_type<ushort>(static_cast<T>(g))] * caps[65536u + as_type<ushort>(static_cast<T>(u))]);
                                } else {
                                    g = float(static_cast<T>(g)); u = float(static_cast<T>(u));
                                    const float gd = (metal::precise::tanh(g / caps[0]) * caps[0]) * (1.0f / (1.0f + metal::precise::exp(-g)));
                                    out[size_t(ink2_list[first + p]) * (N / 2) + i] = static_cast<T>(gd * (metal::precise::tanh(u / caps[1]) * caps[1]));
                                }
                            }
                        }
                    }
                    """, header: expertsGemvHeader)
    }

    private static let plannedDownGroupBlocksMxP6Kernel = rowLimitedKernel(
        name: "inkling2_experts_down_group_blocks_mxp6",
        inputNames: ["x", "items", "order", "w", "sc3", "sc", "p6", "p6Off", "esc", "lut32"],
        outputNames: ["out"],
        source: plannedGroupPreamble + "\n" + """
            const int sub = int(tid) % SK, n = int(threadgroup_position_in_grid.x) * (int(nt) / SK) + int(tid) / SK;
            const uint lane = thread_index_in_simdgroup;
            const bool valid = n < N; const uint row = valid ? uint(n) : 0u;
            """ + "\n" + mxP6BlockLoop(div: "1") + """
                    #pragma unroll
                    for (int p = 0; p < MAXP; p++) {
                        if (p >= nb) break;
                        const float v = ink2e_chain_total<SK>(acc[p]);
                        if (valid && sub == 0) out[size_t(ink2_list[first + p]) * N + n] = static_cast<T>(v);
                    }
                }
                """, header: expertsGemvHeader)

    /// Work items of TILEAT pairs or more of the blocked grouped GEMVs run as
    /// MMA tiles instead (eight columns per MMA whatever the pair count): TPT
    /// tiles of eight outputs per threadgroup, one after the other, in the
    /// GEMV's grid. The tiles' bits are the GEMVs' (same chains per output).
    /// Threadgroups of eight simdgroups (SK 8).
    private static func groupTileBranch(up: Bool) -> String {
        """

        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        threadgroup float buf[SK * NSG * 64 * MAXRB];
        if (pairs >= TILEAT) {
            const int ks = int(sg) % SK;
            threadgroup float* mine = buf + ks * NSG * 64 * MAXRB;
            const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
            const auto src = ink2e_pairs_source<\(up ? "TOPK" : "1")>(ink2_list);
            const int rb = MAXRB == 1 ? 1 : (pairs <= 8 ? 1 : pairs <= 16 ? 2 : pairs <= 32 ? 4 : 8);
            const int cols = rb * 8;
            for (int tt = 0; tt < TPT; tt++) {
                const int tile = int(threadgroup_position_in_grid.x) * TPT + tt;
                if (tile * 8 >= N) {
                    break;
                }
                const int nb = min(tile * 8, N - 8);
                const size_t r0 = size_t(expert) * N + size_t(nb);
                const device WT* row0 = w + r0 * ink2_row_stride<FMT, K>();
                const device uchar* srow0 =
                    sc + (FMT == 0 ? size_t(0) : r0 * ink2_scale_stride<FMT, K>());
                \(expertTileDispatch(lut: "nullptr", tbl: "false"))
                threadgroup_barrier(mem_flags::mem_threadgroup);
                \(expertTileEpilogue(up: up))
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            return;
        }
        """
    }

    private static let plannedGateUpGroupMixedKernel = rowLimitedKernel(
        name: "inkling2_experts_gate_up_group_mixed",
        inputNames: ["x", "items", "order", "w", "sc", "gs", "caps"],
        outputNames: ["out"],
        source: plannedGroupPreamble + groupTileBranch(up: true) + gateUpGroupBlocksBody,
        header: expertsGemvHeader)

    private static let plannedDownGroupMixedKernel = rowLimitedKernel(
        name: "inkling2_experts_down_group_mixed",
        inputNames: ["x", "items", "order", "w", "sc", "gs"],
        outputNames: ["out"],
        source: plannedGroupPreamble + groupTileBranch(up: false) + downGroupBlocksBody,
        header: expertsGemvHeader)

    /// Down projection of 2 to MAXP rows: one output row per lane group.
    private static let downGroupBody = """

        const int sub = int(tid) % SK;
        const int n = int(threadgroup_position_in_grid.x) * (int(nt) / SK) + int(tid) / SK;
        const bool valid = n < N;
        const size_t r0 = size_t(expert) * N + size_t(valid ? n : 0);
        float acc[MAXP];
        ink2e_group_chains<T, WT, FMT, K, SK, 1, MAXP, 1, IO>(
            x, ink2_list, pairs, w + r0 * ink2_row_stride<FMT, K>(),
            sc + (FMT == 0 ? size_t(0) : r0 * ink2_scale_stride<FMT, K>()), sub, acc);
        const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
        #pragma unroll
        for (int p = 0; p < MAXP; p++) {
            if (p >= pairs) {
                break;
            }
            const float v = ink2e_chain_total<SK>(acc[p]);
            if (valid && sub == 0) {
                out[size_t(ink2_list[p]) * N + n] = static_cast<T>(v * inv);
            }
        }
        """

    private static let downGroupKernel = rowLimitedKernel(
        name: "inkling2_experts_down_group",
        inputNames: ["x", "idx", "w", "sc", "gs"],
        outputNames: ["out"],
        source: expertPreamble + downGroupBody,
        header: expertsGemvHeader)

    /// The same grouped GEMV with its work item from the `plan` launch.
    private static let plannedDownGroupKernel = rowLimitedKernel(
        name: "inkling2_experts_down_group_planned",
        inputNames: ["x", "items", "order", "w", "sc", "gs"],
        outputNames: ["out"],
        source: plannedGroupPreamble + downGroupBody,
        header: expertsGemvHeader)

    /// One-row steps: one thread per (pair, output) with `ink2_row_dot`, the
    /// tiles' bits without seven idle MMA columns per weight. Gate/up: one
    /// thread per (pair, gate/up row pair) with the tiles' SwiGLU epilogue.
    private static let gateUpGemvKernel = rowLimitedKernel(
        name: "inkling2_experts_gate_up_gemv",
        inputNames: ["x", "idx", "w", "sc", "gs", "caps"],
        outputNames: ["out"],
        source: """
            // SK adjacent lanes per (pair, gate/up row pair): one split-K chain
            // each, added in chain order (the tiles' arithmetic).
            const int g0 = int(thread_position_in_grid.x);
            const int sub = g0 % SK;
            const int gid = g0 / SK;
            const int pairs = idx_shape[0] * TOPK;
            const bool valid = gid < pairs * (N / 2);
            const int pair = valid ? gid / (N / 2) : 0;
            const int i = valid ? gid % (N / 2) : 0;
            const int expert = int(idx[pair]);
            const device T* xr = x + size_t(pair / TOPK) * K;
            const size_t r0 = size_t(expert) * N + size_t(2 * i);
            const device WT* wg = w + r0 * ink2_row_stride<FMT, K>();
            const device uchar* sg = sc + (FMT == 0 ? size_t(0) : r0 * ink2_scale_stride<FMT, K>());
            const device WT* wu = wg + ink2_row_stride<FMT, K>();
            const device uchar* su = sg + (FMT == 0 ? size_t(0) : ink2_scale_stride<FMT, K>());
            const float gp = ink2_row_chain<T, WT, FMT, K, SK, OPT>(xr, wg, sg, sub);
            const float up = ink2_row_chain<T, WT, FMT, K, SK, OPT>(xr, wu, su, sub);
            float g = gp;
            float u = up;
            for (int s = 1; s < SK; s++) {
                g += simd_shuffle_down(gp, ushort(s));
                u += simd_shuffle_down(up, ushort(s));
            }
            if (valid && sub == 0) {
                const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
                g = float(static_cast<T>(g * inv));
                u = float(static_cast<T>(u * inv));
                const float gated = (metal::precise::tanh(g / caps[0]) * caps[0])
                    * (1.0f / (1.0f + metal::precise::exp(-g)));
                const float a = gated * (metal::precise::tanh(u / caps[1]) * caps[1]);
                out[size_t(pair) * (N / 2) + i] = static_cast<T>(a);
            }
            """,
        header: header)

    private static let downGemvKernel = rowLimitedKernel(
        name: "inkling2_experts_down_gemv",
        inputNames: ["x", "idx", "w", "sc", "gs"],
        outputNames: ["out"],
        source: """
            const int g0 = int(thread_position_in_grid.x);
            const int sub = g0 % SK;
            const int gid = g0 / SK;
            const int pairs = idx_shape[0] * TOPK;
            const bool valid = gid < pairs * N;
            const int pair = valid ? gid / N : 0;
            const int n = valid ? gid % N : 0;
            const int expert = int(idx[pair]);
            const size_t r0 = size_t(expert) * N + size_t(n);
            const device WT* wr = w + r0 * ink2_row_stride<FMT, K>();
            const device uchar* sr = sc + (FMT == 0 ? size_t(0) : r0 * ink2_scale_stride<FMT, K>());
            const float vp = ink2_row_chain<T, WT, FMT, K, SK, OPT>(x + size_t(pair) * K, wr, sr, sub);
            float v = vp;
            for (int s = 1; s < SK; s++) {
                v += simd_shuffle_down(vp, ushort(s));
            }
            if (valid && sub == 0) {
                const float inv = FMT == 1 ? gs[expert] / 2688.0f : 1.0f;
                out[size_t(pair) * N + n] = static_cast<T>(v * inv);
            }
            """,
        header: header)

    private static let gateUpKernel = rowLimitedKernel(
        name: "inkling2_experts_gate_up",
        inputNames: ["x", "idx", "w", "sc", "gs", "caps"],
        outputNames: ["out"],
        source: expertSource(up: true, planned: false),
        header: expertHeader)

    private static let downKernel = rowLimitedKernel(
        name: "inkling2_experts_down",
        inputNames: ["x", "idx", "w", "sc", "gs"],
        outputNames: ["out"],
        source: expertSource(up: false, planned: false),
        header: expertHeader)

    private static let plannedGateUpKernel = rowLimitedKernel(
        name: "inkling2_experts_gate_up_planned",
        inputNames: ["x", "items", "order", "w", "sc", "gs", "caps"],
        outputNames: ["out"],
        source: expertSource(up: true, planned: true),
        header: expertHeader)

    private static let plannedDownKernel = rowLimitedKernel(
        name: "inkling2_experts_down_planned",
        inputNames: ["x", "items", "order", "w", "sc", "gs"],
        outputNames: ["out"],
        source: expertSource(up: false, planned: true),
        header: expertHeader)

    /// Each row's `TOPK` expert outputs times their route weights, summed in
    /// FP32 in ascending expert order from zero (the reference's `index_add_`
    /// order), rounded to T.
    private static let combineKernel = MLXFast.metalKernel(
        name: "inkling2_experts_combine",
        inputNames: ["y", "idx", "wts"],
        outputNames: ["out"],
        source: """
            const uint gid = thread_position_in_grid.x;
            const int rows = idx_shape[0];
            if (int(gid) >= rows * N) {
                return;
            }
            const int r = int(gid) / N;
            const int n = int(gid) % N;
            uint e[TOPK];
            int order[TOPK];
            for (int s = 0; s < TOPK; s++) {
                e[s] = idx[r * TOPK + s];
            }
            for (int s = 0; s < TOPK; s++) {
                int rank = 0;
                for (int t = 0; t < TOPK; t++) {
                    rank += (e[t] < e[s] || (e[t] == e[s] && t < s)) ? 1 : 0;
                }
                order[rank] = s;
            }
            float sum = 0.0f;
            for (int k = 0; k < TOPK; k++) {
                const int s = order[k];
                const float c = float(y[size_t(r * TOPK + s) * N + n]) * wts[r * TOPK + s];
                sum = sum + c;
            }
            out[gid] = static_cast<T>(sum);
            """)

    private final class Constants: @unchecked Sendable {
        private let lock = NSLock()
        private var caps: [UInt64: MLXArray] = [:]
        private var route: [UInt32: MLXArray] = [:]
        // Eight elements: smaller inputs bind as `constant`, not `device`.
        let byte = MLXArray([UInt8](repeating: 0, count: 8))
        let one = MLXArray([Float](repeating: 1, count: 8))

        /// `[routeScale, 1e-20, ...]` (eight elements).
        func routeParams(_ scale: Float) -> MLXArray {
            lock.withLock {
                if let a = route[scale.bitPattern] { return a }
                let a = MLXArray([scale, 1e-20, 0, 0, 0, 0, 0, 0] as [Float])
                eval(a)
                route[scale.bitPattern] = a
                return a
            }
        }

        func caps(_ gate: Float, _ up: Float) -> MLXArray {
            lock.withLock {
                let key = UInt64(gate.bitPattern) << 32 | UInt64(up.bitPattern)
                if let a = caps[key] { return a }
                let a = MLXArray([gate, up])
                eval(a)
                caps[key] = a
                return a
            }
        }
    }

    private static let constants = Constants()

    static func covers(_ bank: Inkling2ExpertWeights, dtype: DType, inputs k: Int) -> Bool {
        guard bank.weight.ndim == 3, bank.inputs == k, k % 32 == 0, k >= 32,
            bank.outputs >= 8
        else { return false }
        switch bank.format {
        case .dense:
            return bank.weight.dtype == dtype
        case .nvfp4:
            return bank.weight.dtype == .uint32 && bank.scales?.dtype == .uint8
                && bank.globalScale?.dtype == .float32
        case .mxfp8:
            return bank.weight.dtype == .uint32 && bank.scales?.dtype == .uint8
        }
    }

    /// Whether the grouped kernels take a step of `rows` rows.
    static func covers(
        rows: Int, topK: Int, hidden: Int, dtype: DType, gateUp: Inkling2ExpertWeights,
        down: Inkling2ExpertWeights
    ) -> Bool {
        let intermediate = gateUp.outputs / 2
        return rows > 0 && rows <= maximumExpertRows && rows * topK <= Int(UInt16.max)
            && topK > 0 && topK <= gateUp.experts && gateUp.experts <= 1024
            && supportsActivation(dtype)
            && gateUp.outputs % 2 == 0 && down.experts == gateUp.experts
            && down.outputs == hidden && covers(gateUp, dtype: dtype, inputs: hidden)
            && covers(down, dtype: dtype, inputs: intermediate)
    }

    /// The routed experts of one step: `x` `[R, H]`, `indices` `[R, topK]`
    /// (uint32, distinct per row), `weights` `[R, topK]` FP32. Returns `[R, H]`
    /// in `x.dtype`, or nil when the kernels are off or do not cover the input.
    public static func expertProduct(
        _ x: MLXArray, indices: MLXArray, weights: MLXArray, gateUp: Inkling2ExpertWeights,
        down: Inkling2ExpertWeights, gateCap: Float, upCap: Float
    ) -> MLXArray? {
        guard weights.shape == indices.shape,
            let projected = expertsUpDown(
                x, indices: indices, gateUp: gateUp, down: down, gateCap: gateCap, upCap: upCap)
        else { return nil }
        let (rows, hidden, topK) = (x.dim(0), x.dim(1), indices.dim(1))
        let idx = indices.dtype == .uint32 ? indices : indices.asType(.uint32)
        let total = rows * hidden
        let combineKey = LaunchKey(kernel: 53, dtype: x.dtype, a: hidden, b: topK, c: rows)
        let combineLaunch = launches.launch(combineKey) {
            combineKernel.prepare(
                template: [("T", x.dtype), ("N", hidden), ("TOPK", topK)],
                grid: ((total + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, hidden]], outputDTypes: [x.dtype])
        }
        let w = weights.dtype == .float32 ? weights : weights.asType(.float32)
        return combineLaunch([projected, idx, w])[0]
    }

    struct GateUpPlaneProbe {
        let enabled: Bool
        let items: MLXArray
        let order: MLXArray
    }

    /// Gate/up with the activation and the down projection of every (row,
    /// slot) pair: `[R * topK, H]` in `x.dtype`, pair `r * topK + s` at row
    /// `r * topK + s` (no combine).
    static func expertsUpDown(
        _ x: MLXArray, indices: MLXArray, gateUp: Inkling2ExpertWeights,
        down: Inkling2ExpertWeights, gateCap: Float, upCap: Float,
        skipDeadZero: Bool = false, slcDep: MLXArray? = nil, planeProbe: GateUpPlaneProbe? = nil,
        launchCache: LocalLaunchCache? = nil
    ) -> MLXArray? {
        let localLaunches = launchCache ?? LocalLaunchCache.current
        guard active, x.ndim == 2, indices.ndim == 2, indices.dim(0) == x.dim(0),
            covers(
                rows: x.dim(0), topK: indices.dim(1), hidden: x.dim(1), dtype: x.dtype,
                gateUp: gateUp, down: down)
        else { return nil }
        let (rows, hidden) = (x.dim(0), x.dim(1))
        let topK = indices.dim(1)
        let experts = gateUp.experts
        let intermediate = gateUp.outputs / 2
        let idx = indices.dtype == .uint32 ? indices : indices.asType(.uint32)
        let pairs = rows * topK
        let slots = expertSlots(experts: experts, pairs: pairs)
        let nsg = expertSimdgroups
        let tm = 8
        // Launch keys carry every template flag (table decode, narrow operands,
        // in-order decode).
        let flags =
            (nvfp4Table ? 100 : 0) + (narrowOperands ? 1000 : 0)
            + (expertInOrderDecode ? 100_000 : 0)
        // The in-order NVFP4 / MXFP8 decode reads the inputs as raw words: two-byte types.
        func inOrder(_ bank: Inkling2ExpertWeights) -> Bool {
            expertInOrderDecode && (bank.format == .nvfp4 || bank.format == .mxfp8)
                && (x.dtype == .bfloat16 || x.dtype == .float16)
        }

        let blockForm = [1, 3, 4].contains(expertGroupBlockForm) ? expertGroupBlockForm : 2

        func inputs(_ bank: Inkling2ExpertWeights) -> [MLXArray] {
            expertRoutingInputs(
                [bank.weight, bank.scales ?? constants.byte, bank.globalScale ?? constants.one])
        }
        func sharedForm(for bank: Inkling2ExpertWeights) -> Int {
            guard bank.format == .mxfp8, blockForm == 2 else { return blockForm }
            if expertMxfp8MultiPairOpt == 2 { return 6 }
            if expertMxfp8MultiPairOpt == 1 { return 5 }
            return blockForm
        }
        func template(_ bank: Inkling2ExpertWeights, n: Int, k: Int, pf: Int, shared: Bool = false)
            -> [(String, any KernelTemplateArg)]
        {
            var result: [(String, any KernelTemplateArg)] = [
                ("PF", pf), ("MAXRB", maxRB(rows)),
                ("T", x.dtype), ("WT", bank.weight.dtype), ("FMT", bank.formatCode), ("N", n),
                ("K", k), ("E", experts), ("TOPK", topK), ("NSG", nsg), ("SK", expertSK(k)),
                ("TBLON", nvfp4Table),
                ("IO", inOrder(bank) ? (shared ? sharedForm(for: bank) : 1) : 0),
                (
                    "OPT",
                    operandType(x: x.dtype, weight: bank.weight.dtype, dense: bank.format == .dense)
                ),
            ]
            result.append(("ROWS", rows))
            return result
        }

        // One-row steps: one thread per output (same bits as the tiles).
        let upOperand = operandType(
            x: x.dtype, weight: gateUp.weight.dtype, dense: gateUp.format == .dense)
        let downOperand = operandType(
            x: x.dtype, weight: down.weight.dtype, dense: down.format == .dense)
        let oneRow = rows == 1 && upOperand != .float32 && downOperand != .float32
        let gemvUp = oneRow && gemvSite("up")
        let gemvDown = oneRow && gemvSite("down")
        let rd = expertDownRowsPerLane
        let gemv2Down = expertGemvVersion == 2 && (rd == 1 || rd == 2) && hidden % rd == 0
        func gemv2Packed(_ bank: Inkling2ExpertWeights, n: Int, k: Int) -> Inkling2NVFP4Scales5Bank?
        {
            guard expertGemv2Sc5Enabled, n % 4 == 0, expertSK(k) == 8, inOrder(bank),
                let sc = bank.scales
            else { return nil }
            return Inkling2NVFP4Scales5.lookup(sc, format: bank.format, k: k)
        }
        func launchGemv2Packed(
            _ xIn: MLXArray, _ bank: Inkling2ExpertWeights, ps: Inkling2NVFP4Scales5Bank, up: Bool
        ) -> MLXArray {
            let isMx = ps.isMX
            let tg = expertGemv2Sc5Threads
            let n = up ? gateUp.outputs : hidden
            let k = up ? hidden : intermediate
            let outCols = up ? intermediate : hidden
            let p6 =
                (isMx && expertMxPair6MaxB >= 1 && (up || expertMxPair6Down))
                ? Inkling2MX8Pair6.lookup(bank.weight) : nil
            let wtEntry = !isMx ? Inkling2ExpertWeightTiles.lookupEntry(bank.weight) : nil
            let useBitrev = (wtEntry?.isBitrev == true) && (wtEntry?.isTiled == false)
            let useSwShift = !isMx && expertDecSwShift
            let useNarrow = !isMx && expertDecNarrowMul && (expertDecUnpack >= 1 || useBitrev)
            let weight = useBitrev ? wtEntry!.packed : bank.weight
            let pf =
                isMx
                ? (up ? expertMxSc3UpPrefetch : 1)
                : (up ? expertSc5UpPrefetch : expertSc5DownPrefetch)
            let actTable =
                up && expertActTable && x.dtype == .bfloat16
                && gateCap.isFinite && gateCap > 0 && upCap.isFinite && upCap > 0
            let kid =
                (isMx ? (p6 != nil ? (up ? 86 : 87) : (up ? 84 : 85)) : (up ? 82 : 83)) + flags
            let key = LaunchKey(
                kernel: kid, dtype: x.dtype, weightType: bank.weight.dtype,
                a: ps.mode + 10 * pf + (ps.allFit ? 100 : 0) + (!isMx && expertSc5Split ? 200 : 0)
                    + (actTable ? 400 : 0) + 1000 * tg + (!isMx ? 1_000_000 * expertDecUnpack : 0)
                    + (useBitrev ? 10_000_000 : 0) + (useSwShift ? 20_000_000 : 0)
                    + (useNarrow ? 40_000_000 : 0), b: n, c: k, d: experts, e: topK, f: rows)
            let launch = launches.launch(key) {
                var ex: [(String, any KernelTemplateArg)] = [
                    ("MODE", ps.mode), ("PF1", pf), ("ALL_FIT", ps.allFit),
                ]
                if isMx {
                    ex.append(("USE_P6", p6 != nil))
                } else {
                    ex.append(("SPLIT", expertSc5Split))
                    ex.append(("DEC_UNPACK", expertDecUnpack))
                    ex.append(("DEC_BITREV", useBitrev))
                    ex.append(("SW_SHIFT", useSwShift))
                    ex.append(("NARROW_MUL", useNarrow))
                }
                if up { ex.append(("ACT_TABLE", actTable)) }
                let kern =
                    isMx
                    ? (up ? gateUpGemv2MxP6Kernel : downGemv2MxP6Kernel)
                    : (up ? gateUpGemv2Sc5Kernel : downGemv2Sc5Kernel)
                let threads = pairs * (up ? intermediate * 16 : hidden * 8)
                return kern.prepare(
                    template: template(bank, n: n, k: k, pf: 1) + ex,
                    grid: ((threads + tg - 1) / tg * tg, 1, 1), threadGroup: (tg, 1, 1),
                    outputShapes: [[pairs, outCols]], outputDTypes: [x.dtype])
            }
            let wIn: [MLXArray] =
                isMx
                ? [bank.weight, ps.packed, bank.scales!]
                    + (p6.map { [$0.packed, $0.warpOff, $0.escapes, $0.lut32] }
                        ?? [
                            Inkling2MX8Pair6.dummyU32, Inkling2MX8Pair6.dummyU32,
                            Inkling2MX8Pair6.dummyU8, Inkling2MX8Pair6.dummyU32,
                        ])
                : [weight, ps.packed, bank.scales!, bank.globalScale ?? constants.one]
            let capIn: [MLXArray] =
                up
                ? [
                    actTable
                        ? Inkling2MoEPrefill.constants.activationFactors(gateCap, upCap)
                        : constants.caps(gateCap, upCap)
                ]
                : []
            return launch([xIn, idx] + expertRoutingInputs(wIn) + capIn)[0]
        }
        func gemvDownProjection(_ activated: MLXArray) -> MLXArray {
            if gemv2Down {
                if let ps = gemv2Packed(down, n: hidden, k: intermediate) {
                    return launchGemv2Packed(activated, down, ps: ps, up: false)
                }
                let downKey = LaunchKey(
                    kernel: 51 + flags, dtype: x.dtype, weightType: down.weight.dtype,
                    a: down.formatCode * 10 + rd, b: hidden, c: intermediate, d: experts, e: topK,
                    f: rows)
                let downLaunch = launches.launch(downKey) {
                    downGemv2Kernel.prepare(
                        template: template(down, n: hidden, k: intermediate, pf: 1) + [("RD", rd)],
                        grid: (
                            (pairs * (hidden / rd) * expertSK(intermediate) + 127) / 128 * 128, 1,
                            1
                        ),
                        threadGroup: (128, 1, 1),
                        outputShapes: [[pairs, hidden]], outputDTypes: [x.dtype])
                }
                return downLaunch([activated, idx] + inputs(down))[0]
            }
            let downKey = LaunchKey(
                kernel: 41 + flags, dtype: x.dtype, weightType: down.weight.dtype,
                a: down.formatCode, b: hidden, c: intermediate, d: experts, e: topK, f: rows)
            let downLaunch = launches.launch(downKey) {
                downGemvKernel.prepare(
                    template: template(down, n: hidden, k: intermediate, pf: 1),
                    grid: ((pairs * hidden * expertSK(intermediate) + 255) / 256 * 256, 1, 1),
                    threadGroup: (256, 1, 1),
                    outputShapes: [[pairs, hidden]], outputDTypes: [x.dtype])
            }
            return downLaunch([activated, idx] + inputs(down))[0]
        }
        var gemvActivated: MLXArray?
        let ru = expertUpRowsPerLane == 1 && 2 * expertSK(hidden) <= 32 ? 1 : 2
        if gemvUp, expertGemvVersion == 2 {
            if let ps = gemv2Packed(gateUp, n: gateUp.outputs, k: hidden) {
                gemvActivated = launchGemv2Packed(x, gateUp, ps: ps, up: true)
            } else {
                let upKey = LaunchKey(
                    kernel: 50 + flags, dtype: x.dtype, weightType: gateUp.weight.dtype,
                    a: gateUp.formatCode + 10 * ru, b: gateUp.outputs, c: hidden, d: experts,
                    e: topK, f: rows)
                let upLaunch = localLaunches.launch(upKey) {
                    gateUpGemv2Kernel.prepare(
                        template: template(gateUp, n: gateUp.outputs, k: hidden, pf: 1) + [
                            ("RU", ru)
                        ],
                        grid: (
                            (pairs * intermediate * expertSK(hidden) * (3 - ru) + 127) / 128 * 128,
                            1, 1
                        ),
                        threadGroup: (128, 1, 1),
                        outputShapes: [[pairs, intermediate]], outputDTypes: [x.dtype])
                }
                gemvActivated =
                    upLaunch(
                        [x, idx] + inputs(gateUp) + [constants.caps(gateCap, upCap)])[0]
            }
        } else if gemvUp {
            let upKey = LaunchKey(
                kernel: 40 + flags, dtype: x.dtype, weightType: gateUp.weight.dtype,
                a: gateUp.formatCode, b: gateUp.outputs, c: hidden, d: experts, e: topK, f: rows)
            let upLaunch = launches.launch(upKey) {
                gateUpGemvKernel.prepare(
                    template: template(gateUp, n: gateUp.outputs, k: hidden, pf: 1),
                    grid: ((pairs * intermediate * expertSK(hidden) + 255) / 256 * 256, 1, 1),
                    threadGroup: (256, 1, 1),
                    outputShapes: [[pairs, intermediate]], outputDTypes: [x.dtype])
            }
            gemvActivated =
                upLaunch(
                    [x, idx] + inputs(gateUp) + [constants.caps(gateCap, upCap)])[0]
        }

        // Steps of 2 to 8 rows: grouped GEMVs (same bits as the tiles). Blocks of pairs
        // (planned items only) lift their row limit: the mixed launches of 9 to 32 rows.
        let block =
            expertGroupPlanned && (1 ... (blockForm == 1 ? 8 : 4)).contains(expertGroupBlock)
                && rows >= expertGroupBlockFrom
            ? expertGroupBlock : 0
        let groupRows =
            block > 0 ? max(expertGroupMaxRows, expertGroupBlockRows) : expertGroupMaxRows
        if expertGroupGemv, rows >= 2, rows <= groupRows, block > 0 || pairs <= pairsPerChunk,
            upOperand != .float32, downOperand != .float32, gemvSite("up"), gemvSite("down")
        {
            let gru = expertGroupUpRowsPerLane == 1 && 2 * expertSK(hidden) <= 32 ? 1 : 2
            // Work items: gathered in every threadgroup, or once by the `plan` launch.
            let groupPlanned = expertGroupPlanned
            // Items of `tileAt` pairs or more as MMA tiles (threadgroups of eight simdgroups).
            // Skip the mixed MMA branch when `rows < expertGroupTileAt` (distinct experts per row
            // guarantees every expert has at most `rows` pairs, avoiding dead TG memory & regs).
            let tileAt =
                block > 0 && expertGroupTileAt >= 2 && expertGroupTileAt <= rows
                    && expertSK(hidden) == 8 && expertSK(intermediate) == 8
                ? min(expertGroupTileAt, 99) : 0
            // 64-thread (2-simdgroup) default TGs for zero-TG-memory planned grouped GEMVs;
            // overrideable via DARKBLOOM_INKLING2_MOE_GROUP_TG (32, 64, 128).
            let upThreads = (tileAt > 0 || !groupPlanned) ? 256 : expertGroupUpThreads
            let downThreads = (tileAt > 0 || !groupPlanned) ? 256 : expertGroupDownThreads
            let upPerTile = upThreads / expertSK(hidden) / (3 - gru)
            let downPerTile = downThreads / expertSK(intermediate)
            let maxPairs =
                block > 0 ? min(block, rows, tileAt > 0 ? tileAt - 1 : rows) : rows
            var groupRouting: [MLXArray] = [idx]
            var packedPlan = false
            if groupPlanned {
                if let planeProbe {
                    groupRouting = [planeProbe.items, planeProbe.order]
                    packedPlan = true
                } else if let cached = fusedPlans.lookup(
                    indices: idx, experts: experts, topK: topK, rows: rows, slots: slots)
                {
                    groupRouting = cached.routing
                    packedPlan = cached.packed
                } else {
                    let planThreads = min(1024, (experts * max(1, 1024 / experts) + 31) / 32 * 32)
                    let planKey = LaunchKey(kernel: 3, dtype: .uint32, a: experts, b: topK, c: rows)
                    let planLaunch = launches.launch(planKey) {
                        planKernel.prepare(
                            template: [("E", experts), ("TOPK", topK), ("ITEMS", slots)],
                            grid: (planThreads, 1, 1), threadGroup: (planThreads, 1, 1),
                            outputShapes: [[slots * 3], [pairs]], outputDTypes: [.int32, .int32])
                    }
                    groupRouting = planLaunch(expertRoutingInputs([idx]))
                }
            }
            // Packed `W=4` plans use the 30-bit layout (count bits 7..9, pairs from bit 10).
            let packW4 = packedPlan && rows == 4
            let singleBlock = block > 0 && tileAt == 0 && rows <= maxPairs
            func packedScaleBank(_ bank: Inkling2ExpertWeights, n: Int, k: Int, needGru1: Bool)
                -> Inkling2NVFP4Scales5Bank?
            {
                guard tileAt == 0, block > 0, groupPlanned, !needGru1 || gru == 1, maxPairs <= 4,
                    n % 4 == 0, expertSK(k) == 8, inOrder(bank),
                    let sc = bank.scales
                else { return nil }
                return Inkling2NVFP4Scales5.lookup(sc, format: bank.format, k: k)
            }
            let activated: MLXArray
            if let ps = packedScaleBank(gateUp, n: gateUp.outputs, k: hidden, needGru1: true) {
                let isMx = ps.isMX
                let wtEntry =
                    !isMx && Inkling2ExpertWeightTiles.upEnabled
                    ? Inkling2ExpertWeightTiles.lookupEntry(gateUp.weight) : nil
                let useWTile = wtEntry?.isTiled ?? false
                let useBitrev = wtEntry?.isBitrev ?? false
                let useSwShift = !isMx && expertDecSwShift
                let useNarrow = !isMx && expertDecNarrowMul && (expertDecUnpack >= 1 || useBitrev)
                let moeBit4 = (expertMoeR2Opt & 4) != 0
                let actTable =
                    expertActTable && x.dtype == .bfloat16
                    && gateCap.isFinite && gateCap > 0 && upCap.isFinite && upCap > 0
                let pf = isMx ? expertMxSc3UpPrefetch : expertSc5UpPrefetch
                let mpOpt = isMx ? expertMxfp8MultiPairOpt : expertSc5MultiPairOpt
                let p6 =
                    (isMx && expertMxPair6MaxB >= 1) ? Inkling2MX8Pair6.lookup(gateUp.weight) : nil
                let mxPlane =
                    isMx && moeBit4 && p6 == nil ? Inkling2MXPlane.decode(gateUp.weight) : nil
                let layoutFlags = flags + (mxPlane != nil ? 3_000_000 : 0)
                let weight = mxPlane ?? wtEntry?.packed ?? gateUp.weight
                let p6B = p6 != nil ? expertMxPair6MaxB : 0
                let hasTouch = slcDep != nil
                let usePlane3 =
                    !isMx && rows == 3 && topK == 8 && hidden == 2304
                    && x.dtype == .bfloat16 && packedPlan
                    && (planeProbe?.enabled
                        ?? (ps.plane3Enabled && ps.plane3Weight === gateUp.weight))
                let upKey = LaunchKey(
                    kernel: (p6 != nil
                        ? (hasTouch ? 588 : 88)
                        : (isMx ? (hasTouch ? 580 : 80) : (hasTouch ? 578 : 78))) + layoutFlags,
                    dtype: x.dtype, weightType: gateUp.weight.dtype,
                    a: ps.mode + 10 * maxPairs + (singleBlock ? 100 : 0) + 1000 * pf + 10_000
                        * mpOpt
                        + (ps.allFit ? 100_000 : 0) + (!isMx && expertSc5Split ? 200_000 : 0)
                        + (actTable ? 400_000 : 0) + 1_000_000 * upThreads + 1_000_000_000 * p6B
                        + (moeBit4 ? 4_000_000_000 : 0)
                        + (useWTile ? 16_000_000_000 : 0) + (usePlane3 ? 32_000_000_000 : 0)
                        + (packedPlan ? 1_000_000_000_000 : 0)
                        + (!isMx
                            ? 4_000_000_000_000 * expertDecUnpack
                                + (useBitrev ? 128_000_000_000_000 : 0)
                                + (useSwShift ? 512_000_000_000_000 : 0)
                                + (useNarrow ? 1_024_000_000_000_000 : 0) : 0),
                    b: gateUp.outputs, c: hidden, d: experts, e: topK, f: rows)
                let upLaunch = localLaunches.launch(upKey) {
                    var extra: [(String, any KernelTemplateArg)] =
                        [
                            ("MAXP", maxPairs), ("SINGLE", singleBlock), ("MODE", ps.mode),
                            ("PF1", pf), ("ALL_FIT", ps.allFit),
                            ("ACT_TABLE", actTable), ("PACK_PLAN", packedPlan), ("PACK_W4", packW4),
                        ]
                        + (isMx
                            ? [("MXOPT", mpOpt), ("MX_U4", moeBit4)]
                            : [
                                ("MPOPT", mpOpt), ("SPLIT", expertSc5Split), ("NP4_OPT", moeBit4),
                                ("WTILE", useWTile),
                                ("DEC_UNPACK", expertDecUnpack), ("DEC_BITREV", useBitrev),
                                ("SW_SHIFT", useSwShift),
                                ("NARROW_MUL", useNarrow), ("UP_PLANE3", usePlane3),
                            ])
                    if isMx && p6 == nil { extra.append(("MX_PLANE", mxPlane != nil)) }
                    if p6 != nil { extra.append(("P6_MAXB", p6B)) }
                    let kern =
                        p6 != nil
                        ? (hasTouch
                            ? plannedGateUpGroupBlocksMxP6TouchKernel
                            : plannedGateUpGroupBlocksMxP6Kernel)
                        : (isMx
                            ? (mxActSublaneEnabled
                                ? (hasTouch
                                    ? plannedGateUpGroupBlocksMxSc3SublaneTouchKernel
                                    : plannedGateUpGroupBlocksMxSc3SublaneKernel)
                                : (hasTouch
                                    ? plannedGateUpGroupBlocksMxSc3TouchKernel
                                    : plannedGateUpGroupBlocksMxSc3Kernel))
                            : (hasTouch
                                ? plannedGateUpGroupBlocksSc5TouchKernel
                                : plannedGateUpGroupBlocksSc5Kernel))
                    return kern.prepare(
                        template: template(
                            gateUp, n: gateUp.outputs, k: hidden, pf: 1, shared: true) + extra,
                        grid: ((intermediate + upPerTile - 1) / upPerTile * upThreads, slots, 1),
                        threadGroup: (upThreads, 1, 1), outputShapes: [[pairs, intermediate]],
                        outputDTypes: [x.dtype])
                }
                let pIn = expertRoutingInputs(
                    p6.map {
                        [
                            weight, ps.packed, gateUp.scales!, $0.packed, $0.warpOff, $0.escapes,
                            $0.lut32,
                        ]
                    }
                        ?? (isMx
                            ? [weight, ps.packed, gateUp.scales!]
                            : [
                                weight, ps.packed, gateUp.scales!,
                                gateUp.globalScale ?? constants.one,
                            ]))
                let lead: [MLXArray] = slcDep.map { [$0, x] } ?? [x]
                activated =
                    upLaunch(
                        lead + groupRouting + pIn
                            + [
                                actTable
                                    ? Inkling2MoEPrefill.constants.activationFactors(gateCap, upCap)
                                    : constants.caps(gateCap, upCap)
                            ])[0]
                if planeProbe != nil { return activated }
            } else {
                let upForm = sharedForm(for: gateUp)
                let upKey = LaunchKey(
                    kernel: 54 + flags, dtype: x.dtype, weightType: gateUp.weight.dtype,
                    a: gateUp.formatCode + 10 * gru + (groupPlanned ? 100 : 0) + 1000 * block
                        + 10_000 * tileAt + (block > 0 ? 1_000_000 * upForm : 0)
                        + 10_000_000 * upThreads + (packedPlan ? 10_000_000_000 : 0),
                    b: gateUp.outputs, c: hidden, d: experts, e: topK, f: rows)
                let upLaunch = localLaunches.launch(upKey) {
                    (tileAt > 0
                        ? plannedGateUpGroupMixedKernel
                        : block > 0
                            ? plannedGateUpGroupBlocksKernel
                            : groupPlanned ? plannedGateUpGroupKernel : gateUpGroupKernel).prepare(
                            template: template(
                                gateUp, n: gateUp.outputs, k: hidden, pf: 1, shared: block > 0)
                                + [("RU", gru), ("MAXP", maxPairs)]
                                + (block > 0 ? [("SINGLE", singleBlock)] : [])
                                + (tileAt > 0 ? [("TILEAT", tileAt), ("TPT", upPerTile / 4)] : [])
                                + (groupPlanned
                                    ? [("PACK_PLAN", packedPlan), ("PACK_W4", packW4)] : []),
                            grid: (
                                (intermediate + upPerTile - 1) / upPerTile * upThreads, slots, 1
                            ),
                            threadGroup: (upThreads, 1, 1),
                            outputShapes: [[pairs, intermediate]], outputDTypes: [x.dtype])
                }
                activated =
                    upLaunch(
                        [x] + groupRouting + inputs(gateUp) + [constants.caps(gateCap, upCap)])[0]
            }
            if let ps = packedScaleBank(down, n: hidden, k: intermediate, needGru1: false) {
                let isMx = ps.isMX
                let wtEntry =
                    !isMx
                        && (Inkling2ExpertWeightTiles.downEnabled
                            || Inkling2ExpertWeightTiles.bitrevMode >= 1)
                    ? Inkling2ExpertWeightTiles.lookupEntry(down.weight) : nil
                let useWTile = wtEntry?.isTiled ?? false
                let useBitrev = wtEntry?.isBitrev ?? false
                let useSwShift = !isMx && expertDecSwShift
                let useNarrow = !isMx && expertDecNarrowMul && (expertDecUnpack >= 1 || useBitrev)
                let moeBit4 = (expertMoeR2Opt & 4) != 0
                let pf = isMx ? expertMxSc3DownPrefetch : expertSc5DownPrefetch
                let mpOpt = isMx ? expertMxfp8MultiPairOpt : expertSc5MultiPairOpt
                let p6 =
                    (isMx && expertMxPair6MaxB >= 1 && expertMxPair6Down)
                    ? Inkling2MX8Pair6.lookup(down.weight) : nil
                let mxPlane =
                    isMx && moeBit4 && p6 == nil ? Inkling2MXPlane.decode(down.weight) : nil
                let layoutFlags = flags + (mxPlane != nil ? 3_000_000 : 0)
                let weight = mxPlane ?? wtEntry?.packed ?? down.weight
                let p6B = p6 != nil ? expertMxPair6MaxB : 0
                let skipZ = false
                let downKey = LaunchKey(
                    kernel: (p6 != nil ? 89 : (isMx ? 81 : 79)) + layoutFlags,
                    dtype: x.dtype, weightType: down.weight.dtype,
                    a: ps.mode + 10 * maxPairs + (singleBlock ? 100 : 0) + 1000 * pf + 10_000
                        * mpOpt
                        + (ps.allFit ? 100_000 : 0) + (!isMx && expertSc5Split ? 200_000 : 0)
                        + 1_000_000 * downThreads + 1_000_000_000 * p6B
                        + (moeBit4 ? 4_000_000_000 : 0)
                        + (skipZ ? 8_000_000_000 : 0) + (useWTile ? 16_000_000_000 : 0)
                        + (packedPlan ? 1_000_000_000_000 : 0)
                        + (!isMx
                            ? 4_000_000_000_000 * expertDecUnpack
                                + (useBitrev ? 128_000_000_000_000 : 0)
                                + (useSwShift ? 512_000_000_000_000 : 0)
                                + (useNarrow ? 1_024_000_000_000_000 : 0) : 0),
                    b: hidden, c: intermediate, d: experts, e: topK, f: rows)
                let pIn = expertRoutingInputs(
                    p6.map {
                        [
                            weight, ps.packed, down.scales!, $0.packed, $0.warpOff, $0.escapes,
                            $0.lut32,
                        ]
                    }
                        ?? (isMx
                            ? [weight, ps.packed, down.scales!]
                            : [weight, ps.packed, down.scales!, down.globalScale ?? constants.one]))
                if !isMx, fusedDownPostEnabled, let req = fusedPostRequest,
                    req.rows == rows, groupRouting.count == 2, slots * downThreads <= 1024,
                    downThreads % 32 == 0, hidden % downPerTile == 0
                {
                    let useDT16 =
                        fusedDownPostDT16Enabled
                        && (rows == 3 || (rows == 4 && w12Rows4FastEnabled))
                        && packedPlan && singleBlock
                        && downThreads == 32 && downPerTile == 4 && hidden % 2 == 0
                    let fusedDT = useDT16 ? 16 : downThreads
                    let fusedPT = useDT16 ? 2 : downPerTile
                    let fPf = fusedDownSc5PFOverride ?? (useDT16 ? 1 : 0)
                    let fOpt = fusedDownSc5Opt
                    let parTailShuf =
                        fusedDownPostParallelRows && fusedDownPostParTailShuf
                        && fusedPT * rows <= 32
                    let fusedKey = LaunchKey(
                        kernel: 179 + flags, dtype: x.dtype, weightType: down.weight.dtype,
                        a: downKey.a + 16_000_000_000 * fPf + 64_000_000_000 * fOpt,
                        b: hidden, c: intermediate, d: experts, e: topK,
                        f: rows + 100 * slots + 10_000 * (req.writeRT ? 1 : 0) + 20_000
                            * (req.referenceRounding ? 1 : 0)
                            + 40_000 * (fusedDownPostParallelRows ? 1 : 0)
                            + 80_000 * (parTailShuf ? 1 : 0)
                            + 160_000 * (useDT16 ? 1 : 0))
                    let fusedLaunch = localLaunches.launch(fusedKey) {
                        let extra: [(String, any KernelTemplateArg)] =
                            [
                                ("MAXP", maxPairs), ("SINGLE", singleBlock), ("MODE", ps.mode),
                                ("PF1", fPf),
                                ("ALL_FIT", ps.allFit), ("MPOPT", fOpt), ("SPLIT", expertSc5Split),
                                ("NP4_OPT", moeBit4), ("WTILE", useWTile),
                                ("PACK_PLAN", packedPlan),
                                ("DEC_UNPACK", expertDecUnpack), ("DEC_BITREV", useBitrev),
                                ("SW_SHIFT", useSwShift),
                                ("NARROW_MUL", useNarrow),
                                ("DT", fusedDT), ("PT", fusedPT), ("H", hidden),
                                ("RR", req.referenceRounding), ("WRITE_RT", req.writeRT),
                                ("PARTAIL", fusedDownPostParallelRows),
                                ("PARTAIL_SHUF", parTailShuf),
                            ]
                        let direct =
                            directDownEnabled && useDT16 && useWTile && ps.mode == 3
                            && hidden == 2304 && intermediate == 1152 && experts == 128 && topK == 8
                        let kernel = direct ? directDownPostSc5Kernel : fusedDownPostSc5Kernel
                        return kernel.prepare(
                            template: template(
                                down, n: hidden, k: intermediate, pf: 1, shared: true) + extra,
                            grid: (hidden / fusedPT * slots * fusedDT, 1, 1),
                            threadGroup: (slots * fusedDT, 1, 1),
                            outputShapes: [
                                [rows, hidden], req.writeRT ? [rows, hidden] : [1],
                                [rows, 3, 2 * hidden],
                            ],
                            outputDTypes: [x.dtype, x.dtype, x.dtype])
                    }
                    let outs = fusedLaunch(
                        [activated] + groupRouting + pIn
                            + [
                                req.indices, req.routeWeights, req.postMLPPrev, req.convFlat,
                                req.residual,
                                req.postAttnState, req.sibling,
                            ])
                    req.result = outs
                    return outs[0]
                }
                if isMx, p6 == nil, w20MxFusedDownPostEnabled, fusedDownPostEnabled,
                    let req = fusedPostRequest, let mxFusedKernel = fusedDownPostMxSc3Kernel,
                    req.rows == rows, groupRouting.count == 2, slots * downThreads <= 1024,
                    downThreads % 32 == 0, hidden % downPerTile == 0
                {
                    let parTailShuf =
                        fusedDownPostParallelRows && fusedDownPostParTailShuf
                        && downPerTile * rows <= 32
                    let fusedKey = LaunchKey(
                        kernel: 197 + layoutFlags, dtype: x.dtype, weightType: down.weight.dtype,
                        a: downKey.a, b: hidden, c: intermediate, d: experts, e: topK,
                        f: rows + 100 * slots + 10_000 * (req.writeRT ? 1 : 0) + 20_000
                            * (req.referenceRounding ? 1 : 0)
                            + 40_000 * (fusedDownPostParallelRows ? 1 : 0)
                            + 80_000 * (parTailShuf ? 1 : 0))
                    let fusedLaunch = localLaunches.launch(fusedKey) {
                        let extra: [(String, any KernelTemplateArg)] =
                            [
                                ("MAXP", maxPairs), ("SINGLE", singleBlock), ("MODE", ps.mode),
                                ("PF1", pf),
                                ("ALL_FIT", ps.allFit), ("MXOPT", mpOpt), ("MX_U4", moeBit4),
                                ("MX_PLANE", mxPlane != nil), ("PACK_PLAN", packedPlan),
                                ("DT", downThreads), ("PT", downPerTile), ("H", hidden),
                                ("RR", req.referenceRounding), ("WRITE_RT", req.writeRT),
                                ("PARTAIL", fusedDownPostParallelRows),
                                ("PARTAIL_SHUF", parTailShuf),
                            ]
                        return mxFusedKernel.prepare(
                            template: template(
                                down, n: hidden, k: intermediate, pf: 1, shared: true) + extra,
                            grid: (hidden / downPerTile * slots * downThreads, 1, 1),
                            threadGroup: (slots * downThreads, 1, 1),
                            outputShapes: [
                                [rows, hidden], req.writeRT ? [rows, hidden] : [1],
                                [rows, 3, 2 * hidden],
                            ],
                            outputDTypes: [x.dtype, x.dtype, x.dtype])
                    }
                    let outs = fusedLaunch(
                        [activated] + groupRouting + pIn
                            + [
                                req.indices, req.routeWeights, req.postMLPPrev, req.convFlat,
                                req.residual,
                                req.postAttnState, req.sibling,
                            ])
                    req.result = outs
                    return outs[0]
                }
                let downLaunch = localLaunches.launch(downKey) {
                    var extra: [(String, any KernelTemplateArg)] =
                        [
                            ("MAXP", maxPairs), ("SINGLE", singleBlock), ("MODE", ps.mode),
                            ("PF1", pf), ("ALL_FIT", ps.allFit),
                            ("PACK_PLAN", packedPlan), ("PACK_W4", packW4),
                        ]
                        + (isMx
                            ? [("MXOPT", mpOpt), ("MX_U4", moeBit4)]
                            : [
                                ("MPOPT", mpOpt), ("SPLIT", expertSc5Split), ("NP4_OPT", moeBit4),
                                ("WTILE", useWTile),
                                ("DEC_UNPACK", expertDecUnpack), ("DEC_BITREV", useBitrev),
                                ("SW_SHIFT", useSwShift),
                                ("NARROW_MUL", useNarrow),
                            ])
                    if isMx && p6 == nil { extra.append(("MX_PLANE", mxPlane != nil)) }
                    if p6 != nil {
                        extra.append(("P6_MAXB", p6B))
                    } else {
                        extra.append(("SKIP_ZERO", skipZ))
                    }
                    let kern =
                        p6 != nil
                        ? plannedDownGroupBlocksMxP6Kernel
                        : (isMx
                            ? plannedDownGroupBlocksMxSc3Kernel : plannedDownGroupBlocksSc5Kernel)
                    return kern.prepare(
                        template: template(down, n: hidden, k: intermediate, pf: 1, shared: true)
                            + extra,
                        grid: ((hidden + downPerTile - 1) / downPerTile * downThreads, slots, 1),
                        threadGroup: (downThreads, 1, 1), outputShapes: [[pairs, hidden]],
                        outputDTypes: [x.dtype])
                }
                return downLaunch([activated] + groupRouting + pIn)[0]
            }
            let downForm = sharedForm(for: down)
            let downKey = LaunchKey(
                kernel: 55 + flags, dtype: x.dtype, weightType: down.weight.dtype,
                a: down.formatCode + (groupPlanned ? 100 : 0) + 1000 * block + 10_000 * tileAt
                    + (block > 0 ? 1_000_000 * downForm : 0) + 10_000_000 * downThreads
                    + (packedPlan ? 10_000_000_000 : 0),
                b: hidden, c: intermediate, d: experts, e: topK, f: rows)
            let downLaunch = launches.launch(downKey) {
                (tileAt > 0
                    ? plannedDownGroupMixedKernel
                    : block > 0
                        ? plannedDownGroupBlocksKernel
                        : groupPlanned ? plannedDownGroupKernel : downGroupKernel).prepare(
                        template: template(
                            down, n: hidden, k: intermediate, pf: 1, shared: block > 0)
                            + [("MAXP", maxPairs)]
                            + (block > 0 ? [("SINGLE", singleBlock)] : [])
                            + (tileAt > 0 ? [("TILEAT", tileAt), ("TPT", downPerTile / 8)] : [])
                            + (groupPlanned
                                ? [("PACK_PLAN", packedPlan), ("PACK_W4", packW4)] : []),
                        grid: ((hidden + downPerTile - 1) / downPerTile * downThreads, slots, 1),
                        threadGroup: (downThreads, 1, 1),
                        outputShapes: [[pairs, hidden]], outputDTypes: [x.dtype])
            }
            return downLaunch([activated] + groupRouting + inputs(down))[0]
        }

        // Small steps find their work items inside each threadgroup; larger ones
        // group the pairs once (`plan`) for both projections. Same bits either way.
        let planned = pairs > planThreshold
        var routing: [MLXArray] = [idx]
        if planned {
            let planThreads = min(1024, (experts * max(1, 1024 / experts) + 31) / 32 * 32)
            let planKey = LaunchKey(kernel: 3, dtype: .uint32, a: experts, b: topK, c: rows)
            let planLaunch = launches.launch(planKey) {
                planKernel.prepare(
                    template: [("E", experts), ("TOPK", topK), ("ITEMS", slots)],
                    grid: (planThreads, 1, 1), threadGroup: (planThreads, 1, 1),
                    outputShapes: [[slots * 3], [pairs]], outputDTypes: [.int32, .int32])
            }
            routing = planLaunch(expertRoutingInputs([idx]))
        }

        let upTiles = (gateUp.outputs + tm * nsg - 1) / (tm * nsg)
        let upPF = prefetch(threadgroups: upTiles * slots)
        let upKey = LaunchKey(
            kernel: (planned ? 5 : 4) + (nvfp4Table ? 100 : 0) + (narrowOperands ? 1000 : 0)
                + upPF * 10_000,
            dtype: x.dtype,
            weightType: gateUp.weight.dtype,
            a: gateUp.formatCode, b: gateUp.outputs, c: hidden, d: experts, e: topK, f: rows)
        let upLaunch = launches.launch(upKey) {
            (planned ? plannedGateUpKernel : gateUpKernel).prepare(
                template: template(gateUp, n: gateUp.outputs, k: hidden, pf: upPF),
                grid: (upTiles * 32 * nsg * expertSK(hidden), slots, 1),
                threadGroup: (32 * nsg * expertSK(hidden), 1, 1),
                outputShapes: [[pairs, intermediate]], outputDTypes: [x.dtype])
        }
        let activated =
            gemvActivated
            ?? upLaunch([x] + routing + inputs(gateUp) + [constants.caps(gateCap, upCap)])[0]

        let downTiles = (hidden + tm * nsg - 1) / (tm * nsg)
        let downPF = prefetch(threadgroups: downTiles * slots)
        let downKey = LaunchKey(
            kernel: (planned ? 7 : 6) + (nvfp4Table ? 100 : 0) + (narrowOperands ? 1000 : 0)
                + downPF * 10_000,
            dtype: x.dtype,
            weightType: down.weight.dtype,
            a: down.formatCode, b: hidden, c: intermediate, d: experts, e: topK, f: rows)
        let downLaunch = launches.launch(downKey) {
            (planned ? plannedDownKernel : downKernel).prepare(
                template: template(down, n: hidden, k: intermediate, pf: downPF),
                grid: (downTiles * 32 * nsg * expertSK(intermediate), slots, 1),
                threadGroup: (32 * nsg * expertSK(intermediate), 1, 1),
                outputShapes: [[pairs, hidden]], outputDTypes: [x.dtype])
        }
        if gemvDown, !planned {
            return gemvDownProjection(activated)
        }
        let projected = downLaunch([activated] + routing + inputs(down))[0]

        return projected
    }

    /// The stored arrays of an `Inkling2ExpertBank`.
    static func weights(of bank: Inkling2ExpertBank) -> Inkling2ExpertWeights? {
        if let q = bank as? Inkling2QuantizedExpertBank {
            return Inkling2ExpertWeights(
                format: q.format, weight: q.weight, scales: q.scales, globalScale: q.globalScale)
        }
        if let d = bank as? Inkling2DenseExpertBank {
            return Inkling2ExpertWeights(format: .dense, weight: d.weight)
        }
        return nil
    }

    /// The router after its FP32 logits, one simdgroup per row: sigmoid scores
    /// (MLX's formula), `gate.bias`-corrected selection, the top-k picked in
    /// descending selection order (lowest expert on a tie), scores renormalized
    /// in pick order and scaled. Outputs indices `[R, K]` (rank order), weights
    /// `[R, K]` and the selection scores `[R, E]` (diagnostics).
    /// One-row router: the split GEMV's FP32 logits (the router product's
    /// bits) in one threadgroup, then the select kernel's code on its first
    /// simdgroup. One launch instead of two.
    private static let routerSelectKernel = MLXFast.metalKernel(
        name: "inkling2_router_gemv_select",
        inputNames: ["x", "w", "bias", "params"],
        outputNames: ["indices", "weights", "selection"],
        source: """
            threadgroup float lg[E];
            const int t = int(thread_index_in_threadgroup);
            const int sub = t % SK;
            const int o = t / SK;
            const float v = o < E
                ? ink2_row_chain<T, WT, 0, K, SK, OPT>(x, w + size_t(o) * K, nullptr, sub) : 0.0f;
            float sum = v;
            for (int i = 1; i < SK; i++) {
                sum += simd_shuffle_down(v, ushort(i));
            }
            if (sub == 0 && o < E) {
                lg[o] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t >= 32) {
                return;
            }
            constexpr int EPL = (E + 31) / 32;
            const int row = 0;
            const int lane = t;
            float score[EPL];
            float sel[EPL];
            for (int j = 0; j < EPL; j++) {
                const int e = lane + 32 * j;
                if (e < E) {
                    const float x = lg[e];
                    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                    score[j] = x < 0.0f ? y : 1.0f - y;
                    sel[j] = score[j] + bias[e];
                    selection[size_t(row) * E + e] = sel[j];
                } else {
                    score[j] = 0.0f;
                    sel[j] = -INFINITY;
                }
            }
            float picked[TOPK];
            for (int k = 0; k < TOPK; k++) {
                float best = -INFINITY;
                int bestE = E;
                for (int j = 0; j < EPL; j++) {
                    const int e = lane + 32 * j;
                    if (e < E && (sel[j] > best || (sel[j] == best && e < bestE))) {
                        best = sel[j];
                        bestE = e;
                    }
                }
                const float top = simd_max(best);
                const int winner = simd_min(best == top ? bestE : E);
                float s = 0.0f;
                for (int j = 0; j < EPL; j++) {
                    if (lane + 32 * j == winner) {
                        s = score[j];
                        sel[j] = -INFINITY;
                    }
                }
                picked[k] = simd_sum(s);
                if (lane == 0) {
                    indices[row * TOPK + k] = uint(winner);
                }
            }
            if (lane == 0) {
                float total = 0.0f;
                for (int k = 0; k < TOPK; k++) {
                    total += picked[k];
                }
                total += params[1];
                for (int k = 0; k < TOPK; k++) {
                    weights[row * TOPK + k] = picked[k] / total * params[0];
                }
            }
            """,
        header: header)

    /// The select of `selectKernel` on simdgroup 0 for one row whose FP32
    /// logits are `lg[e]` (same code, same bits).
    private static let selectBody = """

        {
            constexpr int EPL = (E + 31) / 32;
            const int row = 0;
            const int lane = int(thread_index_in_simdgroup);
            float score[EPL];
            float sel[EPL];
            for (int j = 0; j < EPL; j++) {
                const int e = lane + 32 * j;
                if (e < E) {
                    const float x = SELECT_LOGIT(e);
                    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                    score[j] = x < 0.0f ? y : 1.0f - y;
                    sel[j] = score[j] + bias[e];
                    selection[size_t(row) * E + e] = sel[j];
                } else {
                    score[j] = 0.0f;
                    sel[j] = -INFINITY;
                }
            }
            float picked[TOPK];
            for (int k = 0; k < TOPK; k++) {
                float best = -INFINITY;
                int bestE = E;
                for (int j = 0; j < EPL; j++) {
                    const int e = lane + 32 * j;
                    if (e < E && (sel[j] > best || (sel[j] == best && e < bestE))) {
                        best = sel[j];
                        bestE = e;
                    }
                }
                const float top = simd_max(best);
                const int winner = simd_min(best == top ? bestE : E);
                float s = 0.0f;
                for (int j = 0; j < EPL; j++) {
                    if (lane + 32 * j == winner) {
                        s = score[j];
                        sel[j] = -INFINITY;
                    }
                }
                picked[k] = simd_sum(s);
                if (lane == 0) {
                    indices[row * TOPK + k] = uint(winner);
                }
            }
            if (lane == 0) {
                float total = 0.0f;
                for (int k = 0; k < TOPK; k++) {
                    total += picked[k];
                }
                total += params[1];
                for (int k = 0; k < TOPK; k++) {
                    weights[row * TOPK + k] = picked[k] / total * params[0];
                }
            }
        }
        """

    /// One-row router in one launch over E / OPG threadgroups: each stages its
    /// OPG weight rows and the input in threadgroup memory (all loads in
    /// flight at once), runs the SK split-K chains of its outputs (the router
    /// product's bits: `ink2_row_chain`, chains added in order) and publishes
    /// the FP32 logits; the last threadgroup to arrive runs the select. The
    /// arrival counter is slot SLOT of the router's workspace on this stream;
    /// the last threadgroup clears both slots.
    private static let routerFusedKernel = MLXFast.metalKernel(
        name: "inkling2_router_fused",
        inputNames: ["x", "w", "bias", "params", "counters"],
        outputNames: ["indices", "weights", "selection", "logits"],
        source: """
            constexpr int G = E / OPG;
            constexpr int RQ = K * int(sizeof(WT)) / 16;
            constexpr int XQ = K * int(sizeof(T)) / 16;
            threadgroup uint4 ink2_w[OPG * RQ];
            threadgroup uint4 ink2_x[XQ];
            threadgroup uint ink2_arrival[1];
            threadgroup float ink2_sel[RANK ? E : 1];
            threadgroup float ink2_score[RANK ? E : 1];
            threadgroup float ink2_pick[TOPK];
            threadgroup uint ink2_top[TOPK];
            const uint tid = thread_index_in_threadgroup;
            const uint grp = threadgroup_position_in_grid.x;
            const device uint4* wsrc = (const device uint4*)(w + size_t(grp) * OPG * K);
            // Every load of this thread is issued before any store.
            constexpr int WPT = (OPG * RQ + NT - 1) / NT;
            constexpr int XPT = (XQ + NT - 1) / NT;
            uint4 wl[WPT];
            uint4 xl[XPT];
            #pragma unroll
            for (int j = 0; j < WPT; j++) {
                const uint i = tid + uint(j * NT);
                wl[j] = i < uint(OPG * RQ) ? wsrc[i] : uint4(0);
            }
            #pragma unroll
            for (int j = 0; j < XPT; j++) {
                const uint i = tid + uint(j * NT);
                xl[j] = i < uint(XQ) ? ((const device uint4*)x)[i] : uint4(0);
            }
            const float myBias = tid < uint(E) ? bias[tid] : 0.0f;
            #pragma unroll
            for (int j = 0; j < WPT; j++) {
                const uint i = tid + uint(j * NT);
                if (i < uint(OPG * RQ)) {
                    ink2_w[i] = wl[j];
                }
            }
            #pragma unroll
            for (int j = 0; j < XPT; j++) {
                const uint i = tid + uint(j * NT);
                if (i < uint(XQ)) {
                    ink2_x[i] = xl[j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device atomic_float* lg = reinterpret_cast<device atomic_float*>(logits);
            if (tid < uint(OPG * SK)) {
                const int o = int(tid) / SK;
                const int sub = int(tid) % SK;
                const threadgroup uint4* wq = ink2_w + o * RQ;
                float a = 0.0f;
                for (int s = sub; s < K / 32; s += SK) {
                    uint4 w4[4];
                    uint4 x4[4];
                    #pragma unroll
                    for (int b = 0; b < 4; b++) {
                        w4[b] = wq[s * 4 + b];
                        x4[b] = ink2_x[s * 4 + b];
                    }
                    a = ink2e_router_j<0, T, WT>(w4, x4, a);
                    a = ink2e_router_j<1, T, WT>(w4, x4, a);
                    a = ink2e_router_j<2, T, WT>(w4, x4, a);
                    a = ink2e_router_j<3, T, WT>(w4, x4, a);
                }
                const float total = ink2e_chain_total<SK>(a);
                if (sub == 0) {
                    atomic_store_explicit(&lg[grp * OPG + o], total, memory_order_relaxed);
                }
            }
            // Count this threadgroup in; only the last to arrive continues.
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            device atomic_uint* both = reinterpret_cast<device atomic_uint*>(counters);
            if (tid == 0) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                const uint arr = atomic_fetch_add_explicit(&both[SLOT], 1u, memory_order_relaxed);
                ink2_arrival[0] = arr;
                if (arr == uint(G - 1)) {
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    // Every arrival is counted: zero for the next launch on this
                    // workspace (and the other slot, after a launch that never ended).
                    atomic_store_explicit(&both[0], 0u, memory_order_relaxed);
                    atomic_store_explicit(&both[1], 0u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (ink2_arrival[0] != uint(G - 1)) {
                return;
            }
            if (RANK) {
                // Rank select: thread e's rank among (selection desc, expert asc)
                // is its pick position: selectKernel's picks, scores and weights
                // (one thread adds the picked scores in pick order).
                // NT >= E (host check): thread e owns expert e; one round of loads.
                if (tid < uint(E)) {
                    const float x = atomic_load_explicit(&lg[tid], memory_order_relaxed);
                    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                    const float score = x < 0.0f ? y : 1.0f - y;
                    const float sel = score + myBias;
                    selection[tid] = sel;
                    ink2_sel[tid] = metal::isnan(sel) ? -INFINITY : sel;
                    ink2_score[tid] = score;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < uint(E)) {
                    const float v = ink2_sel[tid];
                    int rank = 0;
                    for (int j = 0; j < E; j++) {
                        const float u = ink2_sel[j];
                        rank += (u > v || (u == v && j < int(tid))) ? 1 : 0;
                    }
                    if (rank < TOPK) {
                        ink2_top[rank] = tid;
                        ink2_pick[rank] = ink2_score[tid];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float total = 0.0f;
                    for (int k = 0; k < TOPK; k++) {
                        total += ink2_pick[k];
                    }
                    total += params[1];
                    for (int k = 0; k < TOPK; k++) {
                        indices[k] = ink2_top[k];
                        weights[k] = ink2_pick[k] / total * params[0];
                    }
                }
                return;
            }
            if (tid >= 32) {
                return;
            }
            #define SELECT_LOGIT(e) atomic_load_explicit(&lg[e], memory_order_relaxed)
            """ + selectBody + """

                #undef SELECT_LOGIT
                """,
        header: expertsGemvHeader,
        mutableInputs: ["counters"])

    /// Multi-row router + expert plan (`ROWS = 2..8`) in one launch over `E / OPG`
    /// threadgroups: stages `OPG` weight rows once, runs parallel split-K chains,
    /// and the last arriving threadgroup executes parallel simdgroup top-k select
    /// followed immediately by the expert work-item plan (`items`, `order`),
    /// eliminating the separate `planKernel` launch and GPU barrier.
    private static let routerFusedMultiKernel = rowLimitedKernel(
        name: "inkling2_router_fused_multi",
        inputNames: ["x", "w", "bias", "params", "counters"],
        outputNames: ["indices", "weights", "selection", "logits", "items", "order"],
        source: """
            constexpr int G = E / OPG;
            constexpr int RQ = K * int(sizeof(WT)) / 16;
            constexpr int R_BATCH = MMA_BURST ? 1 : NT / (OPG * SK);
            constexpr int NSG = NT / 32;
            constexpr int PAIRS = ROWS * TOPK;
            constexpr bool BM_PLAN = MMA_BURST && PLAN_ON && PAIRS <= 64 && E <= NT;
            constexpr int NSG_E = (E + 31) / 32;
            threadgroup uint4 ink2_w[MMA_BURST ? 1 : OPG * RQ];
            threadgroup float ink2_mma_buf[MMA_BURST ? SK * 64 : 1];
            threadgroup uint ink2_arrival[1];
            threadgroup uint ink2_pidx[(PLAN_ON && !BM_PLAN) ? PAIRS : 1];
            threadgroup atomic_uint ink2_mlo[BM_PLAN ? E : 1];
            threadgroup atomic_uint ink2_mhi[(BM_PLAN && PAIRS > 32) ? E : 1];
            threadgroup int ink2_sgp[(PLAN_ON && (BM_PLAN || PAIRS > 32)) ? (BM_PLAN ? NSG_E : NSG) : 1];
            threadgroup int ink2_sgi[(PLAN_ON && (BM_PLAN || PAIRS > 32)) ? (BM_PLAN ? NSG_E : NSG) : 1];
            threadgroup float ink2_pick[MMA_BURST ? 1 : NSG * TOPK];
            const uint tid = thread_index_in_threadgroup;
            const uint grp = threadgroup_position_in_grid.x;
            const int sg = int(simdgroup_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int _lr = ROWS;
            if constexpr (MMA_BURST) {
                constexpr int NITER = MMA_BURST ? ((K / 32) / SK) : 1;
                const int ks = sg, nb0 = int(grp) * 8;
                const int qid = lane / 4;
                const int fm = (qid & 4) + ((lane / 2) % 4);
                const int fn = (qid & 2) * 2 + (lane % 2) * 2;
                const uint sh = (fm & 1) ? 16u : 0u;
                const int sub = fn / 2, xoff = (fm / 2) * 8;
                const uint wrow0 = uint(nb0 + fm);
                const device uint4* wp = (const device uint4*)(w + size_t(wrow0) * K + sub * 8);
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                if constexpr (ROWS <= 4) {
                    const uint xBase = uint(min(sub, _lr - 1)) * uint(K) + uint(xoff);
                    const uint baseLane = uint(lane) & ~9u;
                    const ushort s0L = ink2e_r_shuf_lane(baseLane, min(fn, _lr - 1));
                    const ushort s1L = ink2e_r_shuf_lane(baseLane, min(fn + 1, _lr - 1));
                    uint4 wb[NITER];
                    #pragma unroll
                    for (int i = 0; i < NITER; i++) {
                        wb[i] = wp[(ks + i * SK) * 4];
                    }
                    #pragma unroll
                    for (int i = 0; i < NITER; i++) {
                        const int s = ks + i * SK;
                        const uint4 xw = *((const device uint4*)(x + xBase + uint(s) * 32u));
                        const uint2 mr = as_type<uint2>(ushort4(xw >> sh));
                        const vec<T, 4> ub = as_type<vec<T, 4>>(
                            uint2(simd_shuffle(mr.x, s0L), simd_shuffle(mr.y, s0L)));
                        const vec<T, 4> vb = as_type<vec<T, 4>>(
                            uint2(simd_shuffle(mr.x, s1L), simd_shuffle(mr.y, s1L)));
                        ink2e_r_mma_1pair<T>(acc, wb[i].x, ub.x, vb.x);
                        ink2e_r_mma_1pair<T>(acc, wb[i].y, ub.y, vb.y);
                        ink2e_r_mma_1pair<T>(acc, wb[i].z, ub.z, vb.z);
                        ink2e_r_mma_1pair<T>(acc, wb[i].w, ub.w, vb.w);
                    }
                } else {
                    const int r0 = min(fn, _lr - 1), r1 = min(fn + 1, _lr - 1);
                    const device T* xp0 = x + uint(r0) * uint(K) + uint(xoff);
                    const device T* xp1 = x + uint(r1) * uint(K) + uint(xoff);
                    if constexpr (NITER % 3 == 0 && NITER >= 3) {
                        uint4 w0 = wp[(ks + 0 * SK) * 4];
                        uint4 w1 = wp[(ks + 1 * SK) * 4];
                        uint4 w2 = wp[(ks + 2 * SK) * 4];
                        #pragma clang loop unroll(disable)
                        for (int i0 = 0; i0 < NITER; i0 += 3) {
                            const uint4 c0 = w0, c1 = w1, c2 = w2;
                            if (i0 + 3 < NITER) {
                                w0 = wp[(ks + (i0 + 3) * SK) * 4];
                                w1 = wp[(ks + (i0 + 4) * SK) * 4];
                                w2 = wp[(ks + (i0 + 5) * SK) * 4];
                            }
                            const uint4 cw3[3] = {c0, c1, c2};
                            #pragma unroll
                            for (int p = 0; p < 3; p++) {
                                const int s = ks + (i0 + p) * SK;
                                const uint4 xw0 = *((const device uint4*)(xp0 + uint(s) * 32u));
                                const uint4 xw1 = *((const device uint4*)(xp1 + uint(s) * 32u));
                                const vec<T, 4> ub = as_type<vec<T, 4>>(ushort4(xw0 >> sh));
                                const vec<T, 4> vb = as_type<vec<T, 4>>(ushort4(xw1 >> sh));
                                ink2e_r_mma_1pair<T>(acc, cw3[p].x, ub.x, vb.x);
                                ink2e_r_mma_1pair<T>(acc, cw3[p].y, ub.y, vb.y);
                                ink2e_r_mma_1pair<T>(acc, cw3[p].z, ub.z, vb.z);
                                ink2e_r_mma_1pair<T>(acc, cw3[p].w, ub.w, vb.w);
                            }
                        }
                    } else {
                        uint4 wb = wp[ks * 4];
                        #pragma clang loop unroll(disable)
                        for (int i = 0; i < NITER; i++) {
                            const uint4 cur = wb;
                            if (i + 1 < NITER) wb = wp[(ks + (i + 1) * SK) * 4];
                            const int s = ks + i * SK;
                            const uint4 xw0 = *((const device uint4*)(xp0 + uint(s) * 32u));
                            const uint4 xw1 = *((const device uint4*)(xp1 + uint(s) * 32u));
                            const vec<T, 4> ub = as_type<vec<T, 4>>(ushort4(xw0 >> sh));
                            const vec<T, 4> vb = as_type<vec<T, 4>>(ushort4(xw1 >> sh));
                            ink2e_r_mma_1pair<T>(acc, cur.x, ub.x, vb.x);
                            ink2e_r_mma_1pair<T>(acc, cur.y, ub.y, vb.y);
                            ink2e_r_mma_1pair<T>(acc, cur.z, ub.z, vb.z);
                            ink2e_r_mma_1pair<T>(acc, cur.w, ub.w, vb.w);
                        }
                    }
                }
                simdgroup_store(acc, ink2_mma_buf + sg * 64, 8);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                device atomic_float* scOut = reinterpret_cast<device atomic_float*>(logits);
                device atomic_float* selOut = reinterpret_cast<device atomic_float*>(selection);
                if (tid < uint(_lr * 8)) {
                    const int nl = int(tid) % 8, c = int(tid) / 8, at = nl * 8 + c;
                    float xv = ink2_mma_buf[at];
                    #pragma unroll
                    for (int s = 1; s < SK; s++) {
                        xv += ink2_mma_buf[s * 64 + at];
                    }
                    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(xv)));
                    const float sc = xv < 0.0f ? y : 1.0f - y;
                    const int e = nb0 + nl;
                    atomic_store_explicit(&scOut[size_t(c) * E + e], sc, memory_order_relaxed);
                    atomic_store_explicit(
                        &selOut[size_t(c) * E + e], sc + bias[e], memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                device atomic_uint* both = reinterpret_cast<device atomic_uint*>(counters);
                if (tid == 0) {
                    atomic_thread_fence(
                        mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint arr = atomic_fetch_add_explicit(&both[SLOT], 1u, memory_order_relaxed);
                    ink2_arrival[0] = arr;
                    if (arr == uint(G - 1)) {
                        atomic_thread_fence(
                            mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                        atomic_store_explicit(&both[0], 0u, memory_order_relaxed);
                        atomic_store_explicit(&both[1], 0u, memory_order_relaxed);
                    }
                }
                if constexpr (BM_PLAN) {
                    if (tid < uint(E)) {
                        atomic_store_explicit(&ink2_mlo[tid], 0u, memory_order_relaxed);
                        if constexpr (PAIRS > 32) {
                            atomic_store_explicit(&ink2_mhi[tid], 0u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ink2_arrival[0] != uint(G - 1)) {
                    return;
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (sg < _lr) {
                    const int row = sg;
                    int e0 = lane, e1 = lane + 32, e2 = lane + 64, e3 = lane + 96;
                    const size_t base = size_t(row) * E;
                    const float sv0 = atomic_load_explicit(&selOut[base + e0], memory_order_relaxed);
                    const float sv1 = atomic_load_explicit(&selOut[base + e1], memory_order_relaxed);
                    const float sv2 = atomic_load_explicit(&selOut[base + e2], memory_order_relaxed);
                    const float sv3 = atomic_load_explicit(&selOut[base + e3], memory_order_relaxed);
                    float s0 = metal::isnan(sv0) ? -INFINITY : sv0;
                    float s1 = metal::isnan(sv1) ? -INFINITY : sv1;
                    float s2 = metal::isnan(sv2) ? -INFINITY : sv2;
                    float s3 = metal::isnan(sv3) ? -INFINITY : sv3;
                    ink2e_cswap(s0, s2, e0, e2);
                    ink2e_cswap(s1, s3, e1, e3);
                    ink2e_cswap(s0, s1, e0, e1);
                    ink2e_cswap(s2, s3, e2, e3);
                    ink2e_cswap(s1, s2, e1, e2);
                    int myWin = 0;
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < TOPK; k++) {
                        const float top = simd_max(s0);
                        const int winner = simd_min(s0 == top ? e0 : E);
                        if (lane == k) myWin = winner;
                        if (e0 == winner) {
                            s0 = s1; e0 = e1; s1 = s2; e1 = e2;
                            s2 = s3; e2 = e3; s3 = -INFINITY; e3 = E;
                        }
                    }
                    const float myPk = (lane < TOPK)
                        ? atomic_load_explicit(&scOut[base + myWin], memory_order_relaxed) : 0.0f;
                    float total = simd_shuffle(myPk, 0);
                    #pragma unroll
                    for (int k = 1; k < TOPK; k++) {
                        total += simd_shuffle(myPk, ushort(k));
                    }
                    total += params[1];
                    if (lane < TOPK) {
                        indices[row * TOPK + lane] = uint(myWin);
                        if constexpr (BM_PLAN) {
                            const int p = row * TOPK + lane;
                            if constexpr (PAIRS <= 32) {
                                atomic_fetch_or_explicit(
                                    &ink2_mlo[myWin], 1u << uint(p), memory_order_relaxed);
                            } else {
                                if (p < 32) {
                                    atomic_fetch_or_explicit(
                                        &ink2_mlo[myWin], 1u << uint(p), memory_order_relaxed);
                                } else {
                                    atomic_fetch_or_explicit(
                                        &ink2_mhi[myWin], 1u << uint(p - 32), memory_order_relaxed);
                                }
                            }
                        } else if constexpr (PLAN_ON) {
                            ink2_pidx[row * TOPK + lane] = uint(myWin);
                        }
                        weights[row * TOPK + lane] = myPk / total * params[0];
                    }
                } else if (sg < ROWS && lane < TOPK) {
                    indices[sg * TOPK + lane] = 0u;
                    weights[sg * TOPK + lane] = 0.0f;
                }
            } else {
            const device uint4* wsrc = (const device uint4*)(w + size_t(grp) * OPG * K);
            constexpr int WPT = (OPG * RQ + NT - 1) / NT;
            uint4 wl[WPT];
            #pragma unroll
            for (int j = 0; j < WPT; j++) {
                const uint i = tid + uint(j * NT);
                wl[j] = i < uint(OPG * RQ) ? wsrc[i] : uint4(0);
            }
            #pragma unroll
            for (int j = 0; j < WPT; j++) {
                const uint i = tid + uint(j * NT);
                if (i < uint(OPG * RQ)) {
                    ink2_w[i] = wl[j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device atomic_float* lg = reinterpret_cast<device atomic_float*>(logits);
            const int rLocal = int(tid) / (OPG * SK);
            const int o = (int(tid) / SK) % OPG;
            const int sub = int(tid) % SK;
            const threadgroup uint4* wq = ink2_w + o * RQ;
            for (int r0 = 0; r0 < _lr; r0 += R_BATCH) {
                const int r = r0 + rLocal;
                float a = 0.0f;
                if (r < _lr) {
                    const device uint4* xq = (const device uint4*)(x + size_t(r) * K);
                    for (int s = sub; s < K / 32; s += SK) {
                        uint4 w4[4];
                        uint4 x4[4];
                        #pragma unroll
                        for (int b = 0; b < 4; b++) {
                            w4[b] = wq[s * 4 + b];
                            x4[b] = xq[s * 4 + b];
                        }
                        a = ink2e_router_j<0, T, WT>(w4, x4, a);
                        a = ink2e_router_j<1, T, WT>(w4, x4, a);
                        a = ink2e_router_j<2, T, WT>(w4, x4, a);
                        a = ink2e_router_j<3, T, WT>(w4, x4, a);
                    }
                }
                const float total = ink2e_chain_total<SK>(a);
                if (r < _lr && sub == 0) {
                    atomic_store_explicit(
                        &lg[size_t(r) * E + grp * OPG + o], total, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            device atomic_uint* both = reinterpret_cast<device atomic_uint*>(counters);
            if (tid == 0) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                const uint arr = atomic_fetch_add_explicit(&both[SLOT], 1u, memory_order_relaxed);
                ink2_arrival[0] = arr;
                if (arr == uint(G - 1)) {
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    atomic_store_explicit(&both[0], 0u, memory_order_relaxed);
                    atomic_store_explicit(&both[1], 0u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (ink2_arrival[0] != uint(G - 1)) {
                return;
            }
            // Parallel simdgroup top-k select: up to NSG rows simultaneously, zero barriers.
            constexpr int EPL = (E + 31) / 32;
            for (int row = sg; row < ROWS; row += NSG) {
                if (row >= _lr) {
                    if (lane < TOPK) {
                        indices[row * TOPK + lane] = 0u;
                        weights[row * TOPK + lane] = 0.0f;
                    }
                    continue;
                }
                float score[EPL];
                float sel[EPL];
                #pragma unroll
                for (int j = 0; j < EPL; j++) {
                    const int e = lane + 32 * j;
                    if (e < E) {
                        const float xv = atomic_load_explicit(
                            &lg[size_t(row) * E + e], memory_order_relaxed);
                        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(xv)));
                        score[j] = xv < 0.0f ? y : 1.0f - y;
                        const float sv = score[j] + bias[e];
                        selection[size_t(row) * E + e] = sv;
                        sel[j] = metal::isnan(sv) ? -INFINITY : sv;
                    } else {
                        score[j] = 0.0f;
                        sel[j] = -INFINITY;
                    }
                }
                #pragma clang loop unroll(disable)
                for (int k = 0; k < TOPK; k++) {
                    float best = -INFINITY;
                    int bestE = E;
                    #pragma unroll
                    for (int j = 0; j < EPL; j++) {
                        const int e = lane + 32 * j;
                        if (e < E && (sel[j] > best || (sel[j] == best && e < bestE))) {
                            best = sel[j];
                            bestE = e;
                        }
                    }
                    const float top = simd_max(best);
                    const int winner = simd_min(best == top ? bestE : E);
                    float s = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < EPL; j++) {
                        if (lane + 32 * j == winner) {
                            s = score[j];
                            sel[j] = -INFINITY;
                        }
                    }
                    const float pk = simd_sum(s);
                    if (lane == 0) {
                        ink2_pick[sg * TOPK + k] = pk;
                        indices[row * TOPK + k] = uint(winner);
                        if constexpr (PLAN_ON) {
                            ink2_pidx[row * TOPK + k] = uint(winner);
                        }
                    }
                }
                if (lane == 0) {
                    float total = 0.0f;
                    for (int k = 0; k < TOPK; k++) {
                        total += ink2_pick[sg * TOPK + k];
                    }
                    total += params[1];
                    for (int k = 0; k < TOPK; k++) {
                        weights[row * TOPK + k] = ink2_pick[sg * TOPK + k] / total * params[0];
                    }
                }
            }
            }
            if constexpr (PLAN_ON) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if constexpr (BM_PLAN) {
                    const uint m0 = int(tid) < E
                        ? atomic_load_explicit(&ink2_mlo[tid], memory_order_relaxed) : 0u;
                    const uint m1 = (PAIRS > 32 && int(tid) < E)
                        ? atomic_load_explicit(&ink2_mhi[tid], memory_order_relaxed) : 0u;
                    const int cnt = int(popcount(m0)) + int(popcount(m1));
                    const int p_ex = simd_prefix_exclusive_sum(cnt);
                    int p_off = p_ex;
                    int i_off = 0;
                    int nitems = 0;
                    if constexpr (DESC_ITEMS) {
                        const int bkt = (cnt >= 4) ? 0 : (cnt == 3 ? 1 : (cnt == 2 ? 2 : 3));
                        const uint bmask = (int(tid) < E && cnt > 0) ? (1u << uint(bkt * 8)) : 0u;
                        const uint bex = simd_prefix_exclusive_sum(bmask);
                        if (sg < NSG_E && lane == 31) {
                            ink2_sgp[sg] = p_ex + cnt;
                            ink2_sgi[sg] = int(bex + bmask);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint bprev = 0u, btot = 0u;
                        #pragma unroll
                        for (int s = 0; s < NSG_E; s++) {
                            p_off += (s < sg) ? ink2_sgp[s] : 0;
                            const uint sv = uint(ink2_sgi[s]);
                            bprev += (s < sg) ? sv : 0u;
                            btot += sv;
                        }
                        const uint c0 = btot & 0xFFu, c1 = (btot >> 8) & 0xFFu;
                        const uint c2 = (btot >> 16) & 0xFFu, c3 = (btot >> 24) & 0xFFu;
                        nitems = int(c0 + c1 + c2 + c3);
                        const uint bbase = (bkt == 0) ? 0u : (bkt == 1 ? c0 : (bkt == 2 ? (c0 + c1) : (c0 + c1 + c2)));
                        i_off = int(bbase + (((bprev + bex) >> uint(bkt * 8)) & 0xFFu));
                    } else {
                        const int act = cnt > 0 ? 1 : 0;
                        const int i_ex = simd_prefix_exclusive_sum(act);
                        if (sg < NSG_E && lane == 31) {
                            ink2_sgp[sg] = p_ex + cnt;
                            ink2_sgi[sg] = i_ex + act;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        i_off = i_ex;
                        #pragma unroll
                        for (int s = 0; s < NSG_E; s++) {
                            p_off += (s < sg) ? ink2_sgp[s] : 0;
                            i_off += (s < sg) ? ink2_sgi[s] : 0;
                            nitems += ink2_sgi[s];
                        }
                    }
                    if (int(tid) < E && cnt > 0) {
                        items[i_off * 3 + 0] = int(tid);
                        items[i_off * 3 + 1] = p_off;
                        items[i_off * 3 + 2] = cnt;
                        int at = p_off;
                        uint mm = m0;
                        while (mm != 0u) {
                            order[at++] = int(ctz(mm));
                            mm &= mm - 1u;
                        }
                        if constexpr (PAIRS > 32) {
                            uint mh = m1;
                            while (mh != 0u) {
                                order[at++] = 32 + int(ctz(mh));
                                mh &= mh - 1u;
                            }
                        }
                    }
                    for (int row = nitems + int(tid); row < ITEMS; row += NT) {
                        items[row * 3 + 0] = -1;
                        items[row * 3 + 1] = 0;
                        items[row * 3 + 2] = 0;
                    }
                } else if constexpr (PAIRS <= 32) {
                    if (sg == 0) {
                        const int myE = (lane < PAIRS) ? int(ink2_pidx[lane]) : -1;
                        bool firstOcc = myE >= 0;
                        int myCnt = 0;
                        int myPosInE = 0;
                        #pragma clang loop unroll(disable)
                        for (int k = 0; k < _lr * TOPK; k++) {
                            const int ek = simd_shuffle(myE, ushort(k));
                            if (ek == myE) {
                                myCnt++;
                                if (k < lane) {
                                    firstOcc = false;
                                    myPosInE++;
                                }
                            }
                        }
                        const int uniqE = firstOcc ? myE : -1;
                        uint umask = uint(simd_vote::vote_t(simd_ballot(firstOcc)));
                        const int nitems = int(popcount(umask));
                        int rank = 0;
                        int pOff = 0;
                        while (umask != 0u) {
                            const uint k = ctz(umask);
                            umask &= umask - 1u;
                            const int ek = simd_shuffle(uniqE, ushort(k));
                            const int ck = simd_shuffle(myCnt, ushort(k));
                            if (ek < myE) {
                                rank++;
                                pOff += ck;
                            }
                        }
                        if (firstOcc) {
                            items[rank * 3 + 0] = myE;
                            items[rank * 3 + 1] = pOff;
                            items[rank * 3 + 2] = myCnt;
                        }
                        if (myE >= 0) {
                            order[pOff + myPosInE] = lane;
                        }
                        if (lane >= nitems && lane < ITEMS) {
                            items[lane * 3 + 0] = -1;
                            items[lane * 3 + 1] = 0;
                            items[lane * 3 + 2] = 0;
                        }
                    }
                } else {
                    int cnt = 0;
                    if (int(tid) < E) {
                        #pragma clang loop unroll(disable)
                        for (int i = 0; i < PAIRS; i++) {
                            cnt += (ink2_pidx[i] == tid) ? 1 : 0;
                        }
                    }
                    const int act = cnt > 0 ? 1 : 0;
                    const int p_ex = simd_prefix_exclusive_sum(cnt);
                    const int i_ex = simd_prefix_exclusive_sum(act);
                    if (lane == 31) {
                        ink2_sgp[sg] = p_ex + cnt;
                        ink2_sgi[sg] = i_ex + act;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    int p_off = p_ex;
                    int i_off = i_ex;
                    int nitems = 0;
                    #pragma unroll
                    for (int s = 0; s < NSG; s++) {
                        p_off += (s < sg) ? ink2_sgp[s] : 0;
                        i_off += (s < sg) ? ink2_sgi[s] : 0;
                        nitems += ink2_sgi[s];
                    }
                    if (int(tid) < E && cnt > 0) {
                        items[i_off * 3 + 0] = int(tid);
                        items[i_off * 3 + 1] = p_off;
                        items[i_off * 3 + 2] = cnt;
                        int at = p_off;
                        #pragma clang loop unroll(disable)
                        for (int i = 0; i < PAIRS; i++) {
                            if (ink2_pidx[i] == tid) {
                                order[at++] = i;
                            }
                        }
                    }
                    for (int row = nitems + int(tid); row < ITEMS; row += NT) {
                        items[row * 3 + 0] = -1;
                        items[row * 3 + 1] = 0;
                        items[row * 3 + 2] = 0;
                    }
                }
            }
            """,
        header: expertsGemvHeader,
        mutableInputs: ["counters"])

    /// `DARKBLOOM_INKLING2_FUSED_ROUTER=0` keeps the router product plus the
    /// select kernel at one row.
    nonisolated(unsafe) static var fusedRouter = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_FUSED_ROUTER", default: true)
    /// `DARKBLOOM_INKLING2_FUSED_ROUTER_MULTI=0` keeps the two-launch router
    /// for 2..8 rows (A/B runs).
    nonisolated(unsafe) static var fusedRouterMultiRow = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_FUSED_ROUTER_MULTI", default: true)
    /// Router outputs per threadgroup of the fused router (2 or 4; same bits).
    /// `DARKBLOOM_INKLING2_ROUTER_OPG`.
    nonisolated(unsafe) static var fusedRouterOutputsPerGroup = Inkling2Env.int(
        "DARKBLOOM_INKLING2_ROUTER_OPG", default: 2)
    /// The fused router's select: 1 a rank select over the threadgroup, 0 the
    /// select kernel's simdgroup rounds; same results.
    /// `DARKBLOOM_INKLING2_ROUTER_RANK`.
    nonisolated(unsafe) static var fusedRouterRank = Inkling2Env.int(
        "DARKBLOOM_INKLING2_ROUTER_RANK", default: 1)

    /// Arrival counters of the fused router, one workspace per (router module,
    /// MLX stream), passed as a mutable input: MLX orders the launches that
    /// share it on one stream (a barrier within a command buffer, a fence
    /// across command buffers), and launches on other streams (other engines)
    /// use other workspaces, so no two launches ever count on the same words at
    /// once. Two slots alternate per launch; the last threadgroup clears both,
    /// so a launch that never finished is cleared by the next one that does.
    /// No fill dispatch per launch.
    private final class RouterWorkspaces: @unchecked Sendable {
        private struct Key: Hashable {
            let router: ObjectIdentifier
            let stream: ObjectIdentifier
        }
        private struct Entry {
            let counters: MLXArray
            var launches: UInt64
            // Held so the stream's identity is not reused while its entry lives.
            let stream: MLX.Stream
        }
        private let lock = NSLock()
        private var entries: [Key: Entry] = [:]

        func next(_ router: Inkling2Router, stream: MLX.Stream) -> (counters: MLXArray, slot: Int) {
            let key = Key(router: ObjectIdentifier(router), stream: ObjectIdentifier(stream))
            let (counters, slot, fresh): (MLXArray, Int, Bool) = lock.withLock {
                // Bounded: a workspace in use stays alive in its graph.
                if entries.count > 4096, entries[key] == nil { entries.removeAll() }
                if var entry = entries[key] {
                    entry.launches &+= 1
                    entries[key] = entry
                    return (entry.counters, Int(entry.launches & 1), false)
                }
                let c = MLXArray([UInt32](repeating: 0, count: 8))
                entries[key] = Entry(counters: c, launches: 1, stream: stream)
                return (c, 1, true)
            }
            if fresh { eval(counters) }
            return (counters, slot)
        }
    }

    private static let routerWorkspaces = RouterWorkspaces()

    static func expertSlots(experts: Int, pairs: Int) -> Int {
        min(experts, pairs) + (pairs - 1) / pairsPerChunk
    }

    /// Weak-keyed cache passing fused `(items, order)` plans produced by
    /// `routerFusedMultiRow` straight to `expertsUpDown` without changing
    /// layer call signatures or launching `planKernel`.
    private final class FusedPlans: @unchecked Sendable {
        private struct Entry {
            weak var indices: MLXArray?
            let items: MLXArray
            let order: MLXArray
            let experts: Int
            let topK: Int
            let rows: Int
            let slots: Int
            let packed: Bool
        }
        private let lock = NSLock()
        private var entries: [ObjectIdentifier: Entry] = [:]

        func store(
            indices: MLXArray, items: MLXArray, order: MLXArray,
            experts: Int, topK: Int, rows: Int, slots: Int, packed: Bool = false
        ) {
            let id = ObjectIdentifier(indices)
            lock.withLock {
                if entries.count >= 256 {
                    entries = entries.filter { $0.value.indices != nil }
                    if entries.count >= 256 { entries.removeAll(keepingCapacity: true) }
                }
                entries[id] = Entry(
                    indices: indices, items: items, order: order,
                    experts: experts, topK: topK, rows: rows, slots: slots, packed: packed)
            }
        }

        func lookup(indices: MLXArray, experts: Int, topK: Int, rows: Int, slots: Int)
            -> (routing: [MLXArray], packed: Bool)?
        {
            let id = ObjectIdentifier(indices)
            return lock.withLock {
                guard let e = entries[id], e.indices === indices,
                    e.experts == experts, e.topK == topK, e.rows == rows, e.slots == slots
                else { return nil }
                return ([e.items, e.order], e.packed)
            }
        }
    }

    private static let fusedPlans = FusedPlans()

    static func nextRouterWorkspace(_ router: Inkling2Router) -> (counters: MLXArray, slot: Int) {
        routerWorkspaces.next(router, stream: MLX.Stream.defaultStream)
    }

    static func storeFusedPlan(
        indices: MLXArray, items: MLXArray, order: MLXArray,
        experts: Int, topK: Int, rows: Int, slots: Int, packed: Bool = false
    ) {
        fusedPlans.store(
            indices: indices, items: items, order: order,
            experts: experts, topK: topK, rows: rows, slots: slots, packed: packed)
    }

    static func routerParamsArray(_ scale: Float) -> MLXArray {
        constants.routeParams(scale)
    }

    /// Exact threadgroup memory footprint (bytes) of `routerFusedKernel`, matching its
    /// Metal `threadgroup` declarations (`ink2_w`, `ink2_x`, `ink2_arrival`, `ink2_sel`,
    /// `ink2_score`, `ink2_pick`, `ink2_top`).
    static func routerFusedOneRowThreadgroupBytes(
        opg: Int, k: Int, weightItemSize: Int, inputItemSize: Int, experts: Int, topK: Int,
        rank: Bool
    ) -> Int {
        let rq = (k * weightItemSize) / 16
        let xq = (k * inputItemSize) / 16
        let wBytes = opg * rq * 16
        let xBytes = xq * 16
        let arrivalBytes = 4
        let selScoreBytes = (rank ? experts : 1) * 4 * 2
        let pickTopBytes = topK * 4 * 2
        return wBytes + xBytes + arrivalBytes + selScoreBytes + pickTopBytes
    }

    /// Exact threadgroup memory footprint (bytes) of `routerFusedMultiKernel`, matching its
    /// Metal `threadgroup` declarations (`ink2_w`, `ink2_mma_buf`, `ink2_arrival`, `ink2_pidx`,
    /// `ink2_mlo`, `ink2_mhi`, `ink2_sgp`, `ink2_sgi`, `ink2_pick`).
    static func routerFusedMultiRowThreadgroupBytes(
        mmaBurst: Bool, opg: Int, k: Int, weightItemSize: Int, sk: Int, experts: Int, topK: Int,
        rows: Int, threads: Int, planOn: Bool
    ) -> Int {
        let rq = (k * weightItemSize) / 16
        let nsg = threads / 32
        let pairs = rows * topK
        let bmPlan = mmaBurst && planOn && pairs <= 64 && experts <= threads
        let nsgE = (experts + 31) / 32
        let wBytes = (mmaBurst ? 1 : opg * rq) * 16
        let mmaBufBytes = (mmaBurst ? sk * 64 : 1) * 4
        let arrivalBytes = 4
        let pidxBytes = ((planOn && !bmPlan) ? pairs : 1) * 4
        let mloBytes = (bmPlan ? experts : 1) * 4
        let mhiBytes = ((bmPlan && pairs > 32) ? experts : 1) * 4
        let sgCount = (planOn && (bmPlan || pairs > 32)) ? (bmPlan ? nsgE : nsg) : 1
        let sgBytes = sgCount * 4 * 2
        let pickBytes = (mmaBurst ? 1 : nsg * topK) * 4
        return wBytes + mmaBufBytes + arrivalBytes + pidxBytes + mloBytes + mhiBytes + sgBytes
            + pickBytes
    }

    /// The fused one-launch router of one row (`routerFusedKernel`), or nil
    /// when it does not cover the shapes.
    static func routerFusedOneRow(_ router: Inkling2Router, _ x: MLXArray, weight w: MLXArray)
        -> (MLXArray, MLXArray, MLXArray)?
    {
        let (experts, k, topK) = (w.dim(0), w.dim(1), router.topK)
        let sk = segmentedSplitK(k, outputs: experts)
        let exact = x.dtype == w.dtype && (x.dtype == .bfloat16 || x.dtype == .float16)
        let niter = sk > 0 ? k / (32 * sk) : 0
        if narrowOperands && sk == 8 && experts == 128 && k % 256 == 0
            && niter >= 1 && niter <= 9 && topK <= 32 && exact
            && routerFusedMultiRowThreadgroupBytes(
                mmaBurst: true, opg: 8, k: k, weightItemSize: w.itemSize, sk: sk,
                experts: experts, topK: topK, rows: 1, threads: 256, planOn: false)
                <= Inkling2DecodeSwitches.nonNAXThreadgroupLimit
        {
            let (counters, slot) = routerWorkspaces.next(router, stream: MLX.Stream.defaultStream)
            var key = LaunchKey(
                kernel: 56, dtype: x.dtype, weightType: w.dtype, a: experts, b: topK, c: k)
            key.d = 1 + 16 + 100 * slot
            key.e = 1
            let launch = launches.launch(key) {
                routerFusedMultiKernel.prepare(
                    template: [
                        ("T", x.dtype), ("WT", w.dtype), ("K", k), ("SK", sk), ("E", experts),
                        ("TOPK", topK), ("OPG", 8), ("NT", 256), ("SLOT", slot), ("ROWS", 1),
                        ("ITEMS", 1), ("PLAN_ON", false), ("MMA_BURST", true),
                        ("DESC_ITEMS", false),
                    ],
                    grid: (experts / 8 * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[1, topK], [1, topK], [1, experts], [1, experts], [1], [1]],
                    outputDTypes: [.uint32, .float32, .float32, .float32, .int32, .int32])
            }
            let out = launch(
                expertRoutingInputs([
                    x, w, router.bias.asType(.float32), constants.routeParams(router.routeScale),
                    counters,
                ]))
            return (out[0], out[1], out[2])
        }
        let opg = fusedRouterOutputsPerGroup
        let rank = fusedRouterRank != 0
        // Exact 16-bit inputs and weights; independent of `narrowOperands` (a
        // test policy for the MMA operand type, which this kernel does not use).
        let bytes = routerFusedOneRowThreadgroupBytes(
            opg: opg, k: k, weightItemSize: w.itemSize, inputItemSize: x.itemSize,
            experts: experts, topK: topK, rank: rank)
        guard exact, k % 32 == 0, 32 % sk == 0, opg > 0, opg * sk <= 32, experts % opg == 0,
            experts >= topK, experts >= 32, experts <= 256,
            bytes <= Inkling2DecodeSwitches.nonNAXThreadgroupLimit
        else { return nil }
        let threads = max(128, (experts + 31) / 32 * 32)
        let (counters, slot) = routerWorkspaces.next(router, stream: MLX.Stream.defaultStream)
        var key = LaunchKey(
            kernel: 52, dtype: x.dtype, weightType: w.dtype, a: experts, b: topK, c: k)
        key.d = (rank ? 1 : 0) + 2 * opg + 100 * slot
        let launch = launches.launch(key) {
            routerFusedKernel.prepare(
                template: [
                    ("T", x.dtype), ("WT", w.dtype), ("K", k), ("SK", sk), ("E", experts),
                    ("TOPK", topK), ("OPG", opg), ("NT", threads), ("RANK", rank),
                    ("SLOT", slot),
                ],
                grid: (experts / opg * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[1, topK], [1, topK], [1, experts], [1, experts]],
                outputDTypes: [.uint32, .float32, .float32, .float32])
        }
        let out = launch([
            x, w, router.bias.asType(.float32), constants.routeParams(router.routeScale), counters,
        ])
        return (out[0], out[1], out[2])
    }

    /// The fused one-launch router + expert plan of 2..8 rows
    /// (`routerFusedMultiKernel`), or nil when disabled or shapes are not covered.
    static func routerFusedMultiRow(_ router: Inkling2Router, _ x: MLXArray)
        -> (MLXArray, MLXArray, MLXArray)?
    {
        guard fusedRouter, fusedRouterMultiRow else { return nil }
        let w = halfCopiesForRouter(router.weight)
        let (experts, k, topK) = (w.dim(0), w.dim(1), router.topK)
        let rows = x.dim(0)
        let sk = segmentedSplitK(k, outputs: experts)
        let exact = x.dtype == w.dtype && (x.dtype == .bfloat16 || x.dtype == .float16)
        let niter = sk > 0 ? k / (32 * sk) : 0
        let mmaBurst =
            narrowOperands && sk == 8 && experts == 128 && k % 256 == 0
            && niter >= 1 && niter <= 9 && rows >= 2 && rows <= 8 && rows * topK <= 64 && exact
        let opg = mmaBurst ? 8 : fusedRouterOutputsPerGroup
        let threads = mmaBurst ? 256 : max(128, (experts + 31) / 32 * 32)
        let pairs = rows * topK
        let planOn = pairs <= pairsPerChunk
        let bytes = routerFusedMultiRowThreadgroupBytes(
            mmaBurst: mmaBurst, opg: opg, k: k, weightItemSize: w.itemSize, sk: sk,
            experts: experts, topK: topK, rows: rows, threads: threads, planOn: planOn)
        guard x.ndim == 2, rows >= 2, rows <= 8, x.dim(1) == k, exact, k % 32 == 0, 32 % sk == 0,
            opg > 0, bytes <= Inkling2DecodeSwitches.nonNAXThreadgroupLimit,
            mmaBurst || (opg * sk <= 32 && 32 % (opg * sk) == 0),
            experts % opg == 0, experts >= topK, experts >= 32, experts <= 256
        else { return nil }
        let (counters, slot) = routerWorkspaces.next(router, stream: MLX.Stream.defaultStream)
        let slots = expertSlots(experts: experts, pairs: pairs)
        let descItems = mmaBurst && planOn && (expertMoeR3Opt & 4) != 0
        var key = LaunchKey(
            kernel: 56, dtype: x.dtype, weightType: w.dtype, a: experts, b: topK, c: k)
        key.d = (mmaBurst ? 1 : 0) + 2 * opg + 100 * slot + (descItems ? 1000 : 0)
        key.e = rows
        let launch = launches.launch(key) {
            routerFusedMultiKernel.prepare(
                template: [
                    ("T", x.dtype), ("WT", w.dtype), ("K", k), ("SK", sk), ("E", experts),
                    ("TOPK", topK), ("OPG", opg), ("NT", threads), ("SLOT", slot), ("ROWS", rows),
                    ("ITEMS", slots), ("PLAN_ON", planOn), ("MMA_BURST", mmaBurst),
                    ("DESC_ITEMS", descItems),
                ],
                grid: (experts / opg * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [
                    [rows, topK], [rows, topK], [rows, experts], [rows, experts],
                    [planOn ? slots * 3 : 1], [planOn ? pairs : 1],
                ],
                outputDTypes: [.uint32, .float32, .float32, .float32, .int32, .int32])
        }
        var routerInputs: [MLXArray] = [x, w, router.bias.asType(.float32)]
        routerInputs.append(constants.routeParams(router.routeScale))
        routerInputs.append(counters)
        let out = launch(expertRoutingInputs(routerInputs))
        if planOn {
            fusedPlans.store(
                indices: out[0], items: out[4], order: out[5],
                experts: experts, topK: topK, rows: rows, slots: slots)
        }
        return (out[0], out[1], out[2])
    }

    /// The router of one row in one launch: the fused multi-threadgroup router
    /// (default), else the one-threadgroup GEMV + select on the `router` GEMV
    /// site; nil when neither applies.
    static func routerSelectOneRow(_ router: Inkling2Router, _ x: MLXArray)
        -> (MLXArray, MLXArray, MLXArray)?
    {
        let w = halfCopiesForRouter(router.weight)
        let (experts, k, topK) = (w.dim(0), w.dim(1), router.topK)
        guard x.ndim == 2, x.dim(0) == 1, x.dim(1) == k, x.dtype == w.dtype else { return nil }
        if fusedRouter, let fused = routerFusedOneRow(router, x, weight: w) { return fused }
        let sk = segmentedSplitK(k, outputs: experts)
        let opt = operandType(x: x.dtype, weight: w.dtype, dense: true)
        guard gemvSite("router"), x.ndim == 2, x.dim(0) == 1, x.dim(1) == k, x.dtype == w.dtype,
            opt != .float32, k % 32 == 0, experts * sk <= 1024, experts >= topK
        else { return nil }
        let key = LaunchKey(kernel: 42, dtype: x.dtype, weightType: opt, a: experts, b: topK, c: k)
        let threads = (experts * sk + 31) / 32 * 32
        let launch = launches.launch(key) {
            routerSelectKernel.prepare(
                template: [
                    ("T", x.dtype), ("WT", w.dtype), ("K", k), ("SK", sk), ("OPT", opt),
                    ("E", experts), ("TOPK", topK),
                ],
                grid: (threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[1, topK], [1, topK], [1, experts]],
                outputDTypes: [.uint32, .float32, .float32])
        }
        let out = launch([
            x, w, router.bias.asType(.float32), constants.routeParams(router.routeScale),
        ])
        return (out[0], out[1], out[2])
    }

    private static let selectKernel = MLXFast.metalKernel(
        name: "inkling2_router_select",
        inputNames: ["logits", "bias", "params"],
        outputNames: ["indices", "weights", "selection"],
        source: """
            constexpr int EPL = (E + 31) / 32;
            const int row = int(threadgroup_position_in_grid.x);
            const int lane = int(thread_index_in_simdgroup);
            float score[EPL];
            float sel[EPL];
            for (int j = 0; j < EPL; j++) {
                const int e = lane + 32 * j;
                if (e < E) {
                    const float x = logits[size_t(row) * E + e];
                    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                    score[j] = x < 0.0f ? y : 1.0f - y;
                    sel[j] = score[j] + bias[e];
                    selection[size_t(row) * E + e] = sel[j];
                } else {
                    score[j] = 0.0f;
                    sel[j] = -INFINITY;
                }
            }
            float picked[TOPK];
            for (int k = 0; k < TOPK; k++) {
                float best = -INFINITY;
                int bestE = E;
                for (int j = 0; j < EPL; j++) {
                    const int e = lane + 32 * j;
                    if (e < E && (sel[j] > best || (sel[j] == best && e < bestE))) {
                        best = sel[j];
                        bestE = e;
                    }
                }
                const float top = simd_max(best);
                const int winner = simd_min(best == top ? bestE : E);
                float s = 0.0f;
                for (int j = 0; j < EPL; j++) {
                    if (lane + 32 * j == winner) {
                        s = score[j];
                        sel[j] = -INFINITY;
                    }
                }
                picked[k] = simd_sum(s);
                if (lane == 0) {
                    indices[row * TOPK + k] = uint(winner);
                }
            }
            if (lane == 0) {
                float total = 0.0f;
                for (int k = 0; k < TOPK; k++) {
                    total += picked[k];
                }
                total += params[1];
                for (int k = 0; k < TOPK; k++) {
                    weights[row * TOPK + k] = picked[k] / total * params[0];
                }
            }
            """)

    /// Router of a row-exact step: the module's FP32 logits (per-row FP32
    /// products, as in prefill), then the fused select. Returns indices
    /// (rank order), weights and selection scores.
    static func route(_ router: Inkling2Router, _ x: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        select(router, logits: Inkling2RowExact.fp32Rows(x, router.weight))
    }

    /// The fused select over FP32 router logits `[R, E]`.
    static func select(_ router: Inkling2Router, logits: MLXArray) -> (MLXArray, MLXArray, MLXArray)
    {
        let (rows, experts, topK) = (logits.dim(0), router.weight.dim(0), router.topK)
        let key = LaunchKey(kernel: 9, dtype: .float32, a: experts, b: topK, c: rows)
        let launch = launches.launch(key) {
            selectKernel.prepare(
                template: [("E", experts), ("TOPK", topK)], grid: (32 * rows, 1, 1),
                threadGroup: (32, 1, 1),
                outputShapes: [[rows, topK], [rows, topK], [rows, experts]],
                outputDTypes: [.uint32, .float32, .float32])
        }
        let out = launch([
            logits, router.bias.asType(.float32), constants.routeParams(router.routeScale),
        ])
        return (out[0], out[1], out[2])
    }

    /// `Inkling2SparseMoE` through the grouped kernels: the module's FP32 router
    /// logits (per-row FP32 products), the fused select, then gate/up with the
    /// activation, down and the ordered combine.
    static func sparseMoE(_ moe: Inkling2SparseMoE, _ x: MLXArray) -> MLXArray? {
        guard active, let gateUp = weights(of: moe.experts.gateUp),
            let down = weights(of: moe.experts.down)
        else { return nil }
        let shape = x.shape
        let flat = x.reshaped(-1, shape.last!)
        let router = moe.router
        guard
            covers(
                rows: flat.dim(0), topK: router.topK, hidden: flat.dim(1), dtype: x.dtype,
                gateUp: gateUp, down: down)
        else { return nil }
        let (indices, routeWeights, selection) = route(router, flat)
        Inkling2Diagnostics.routerIndices?(indices)
        Inkling2Diagnostics.routerSelection?(selection)
        Inkling2Diagnostics.section?("router", [indices, routeWeights])
        return expertProduct(
            flat, indices: indices, weights: routeWeights, gateUp: gateUp, down: down,
            gateCap: moe.gateSoftcap, upCap: moe.upSoftcap
        )?.reshaped(shape)
    }

    private static let plane3TuneLock = NSLock()

    static func prepareThreeRowGateUp(_ model: Inkling2Model) {
        guard active, expertUpPlane3, !expertPlaneStream, expertDecUnpack == 1, packPlanEnabled,
            Device.defaultDevice().deviceType == .gpu
        else { return }
        plane3TuneLock.withLock {
            for layer in model.model.layers {
                guard let up = weights(of: layer.mlp.experts.gateUp),
                    let down = weights(of: layer.mlp.experts.down),
                    up.format == .nvfp4, up.inputs == 2304, up.outputs == 2304, up.experts == 128,
                    canUsePackedPlan(
                        dtype: .bfloat16, rows: 3, experts: up.experts, topK: 8, gateUp: up,
                        down: down),
                    layer.mlp.router.topK == 8, let scales = up.scales,
                    let bank = Inkling2NVFP4Scales5.lookupNVFP4(scales, k: up.inputs),
                    bank.plane3Weight !== up.weight
                else { continue }
                let chosen = measureThreeRowGateUp(
                    up: up, down: down, gateCap: layer.mlp.gateSoftcap, upCap: layer.mlp.upSoftcap)
                Inkling2NVFP4Scales5.recordPlane3(
                    chosen, weight: up.weight, scales: scales, bank: bank)
            }
        }
    }

    private static func measureThreeRowGateUp(
        up: Inkling2ExpertWeights, down: Inkling2ExpertWeights, gateCap: Float, upCap: Float
    ) -> Bool {
        let features: [Float] = (0 ..< 3 * up.inputs).map { (i: Int) in
            let code: Int = (i * 37 + 13) % 251
            return Float(code - 125) * 0.01
        }
        let x = MLXArray(features, [3, up.inputs]).asType(.bfloat16)
        let order = MLXArray.zeros([1], dtype: .int32)
        let touchToken = MLXArray.zeros([64], dtype: .uint32)
        eval(x, order, touchToken)
        // One or three experts in each plan serve all rows. The other experts cover one or two rows.
        let mixes = [
            [
                [0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 8, 9, 10, 11], [0, 4, 5, 8, 12, 13, 14, 15],
            ],
            [[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 8, 9], [0, 1, 2, 10, 11, 12, 13, 14]],
        ]
        for (mixIndex, mix) in mixes.enumerated() {
            var batches: [(indices: MLXArray, items: MLXArray)] = []
            let slots = expertSlots(experts: up.experts, pairs: 24)
            for band in 0 ..< 4 {
                let ids = mix.flatMap { $0 }.map { $0 + band * (up.experts / 4) }
                var pairs = [[Int]](repeating: [], count: up.experts)
                for (i, e) in ids.enumerated() { pairs[e].append(i) }
                var words = [Int32]()
                var active = pairs.indices.filter { !pairs[$0].isEmpty }
                if (expertMoeR3Opt & 4) != 0 {
                    active.sort { (-pairs[$0].count, $0) < (-pairs[$1].count, $1) }
                }
                for e in active {
                    var word = e | (pairs[e].count << 7)
                    for (i, pair) in pairs[e].enumerated() { word |= pair << (9 + 5 * i) }
                    words.append(Int32(word))
                }
                words += [Int32](repeating: 0, count: slots - words.count)
                let indices = MLXArray(ids.map(UInt32.init), [3, 8])
                let items = MLXArray(words)
                eval(indices, items)
                batches.append((indices, items))
            }
            func project(_ enabled: Bool, _ offset: Int) -> [MLXArray]? {
                var outputs = [MLXArray]()
                for j in batches.indices {
                    let batch = batches[(j + offset) % batches.count]
                    let probe = GateUpPlaneProbe(enabled: enabled, items: batch.items, order: order)
                    guard
                        let y = expertsUpDown(
                            x, indices: batch.indices, gateUp: up, down: down,
                            gateCap: gateCap, upCap: upCap,
                            slcDep: mixIndex == 0 ? nil : touchToken, planeProbe: probe),
                        y.shape == [24, up.outputs / 2], y.dtype == .bfloat16
                    else { return nil }
                    outputs.append(y)
                }
                return outputs
            }
            guard let reference = project(false, 0), let trial = project(true, 0) else {
                return false
            }
            eval(reference + trial)
            for (a, b) in zip(reference, trial) {
                guard all(isFinite(a)).item(Bool.self),
                    all(a.view(dtype: .uint16) .== b.view(dtype: .uint16)).item(Bool.self)
                else { return false }
            }
            var ratios = [Double]()
            for pair in 0 ..< 6 {
                func duration(_ enabled: Bool) -> Double? {
                    let start = DispatchTime.now().uptimeNanoseconds
                    guard let outputs = project(enabled, pair) else { return nil }
                    eval(outputs)
                    let ns = DispatchTime.now().uptimeNanoseconds - start
                    return ns > 0 ? Double(ns) : nil
                }
                let firstPlane = pair % 2 == 1
                guard let a = duration(firstPlane), let b = duration(!firstPlane) else {
                    return false
                }
                ratios.append(firstPlane ? a / b : b / a)
            }
            ratios.sort()
            guard ratios.allSatisfy({ $0.isFinite && $0 > 0 }),
                (ratios[2] + ratios[3]) * 0.5 <= 0.975, ratios[3] < 1
            else { return false }
        }
        return true
    }

    /// Builds & GPU-verifies `MX8-Pair6-CF1B` expert banks (`L20-23`) and pre-warms all decode
    /// expert PSOs (`Sc5`, `MxP6`, `MxSc3`, `planKernel`) for `rows = 1...8` via lazy graph build.
    static func warmExpertDecodeCodecs(_ model: Inkling2Model) {
        guard active else { return }
        if expertMxPair6MaxB >= 1 { Inkling2MX8Pair6.warm(model) }
        var seen = Set<String>()
        var outs: [MLXArray] = []
        for layer in model.model.layers {
            guard let gu = weights(of: layer.mlp.experts.gateUp),
                let dn = weights(of: layer.mlp.experts.down),
                let psU = gu.scales.flatMap({ Inkling2NVFP4Scales5.lookup($0) }),
                let psD = dn.scales.flatMap({ Inkling2NVFP4Scales5.lookup($0) })
            else { continue }
            if !seen.insert("\(psU.mode)_\(psU.allFit)_\(psD.mode)_\(psD.allFit)").inserted {
                continue
            }
            let h = gu.inputs
            let tk = layer.mlp.router.topK
            for rows in 1 ... 8 {
                let x = MLXArray.zeros([rows, h], dtype: .bfloat16)
                let idx = MLXArray((0 ..< rows * tk).map { UInt32($0 % tk) }, [rows, tk])
                if let y = expertsUpDown(
                    x, indices: idx, gateUp: gu, down: dn, gateCap: 4, upCap: 25)
                {
                    outs.append(y)
                }
            }
        }
        if !outs.isEmpty { eval(outs) }
    }
}

/// GPU-verified 100% lossless 0-ULP `MX8-Pair6-CF1B` expert bank (`L20-23`, `K=2304` & `K=1152`).
final class Inkling2MX8Pair6Bank: @unchecked Sendable {
    let packed: MLXArray
    let warpOff: MLXArray
    let escapes: MLXArray
    let lut32: MLXArray
    init(packed: MLXArray, warpOff: MLXArray, escapes: MLXArray, lut32: MLXArray) {
        self.packed = packed
        self.warpOff = warpOff
        self.escapes = escapes
        self.lut32 = lut32
    }
}

enum Inkling2MX8Pair6 {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var banks:
        [ObjectIdentifier: (MLXArray, Inkling2MX8Pair6Bank?)] = [:]
    nonisolated(unsafe) static let dummyU32: MLXArray = {
        let a = MLXArray.zeros([1], dtype: .uint32)
        eval(a)
        return a
    }()
    nonisolated(unsafe) static let dummyU8: MLXArray = {
        let a = MLXArray.zeros([1], dtype: .uint8)
        eval(a)
        return a
    }()

    static func lookup(_ weight: MLXArray) -> Inkling2MX8Pair6Bank? {
        guard Inkling2DecodeSwitches.losslessCodecActive else { return nil }
        return lock.withLock { banks[ObjectIdentifier(weight)]?.1 }
    }

    static func invalidate(weights: [MLXArray]) {
        guard !weights.isEmpty else { return }
        let ids = Set(weights.map { ObjectIdentifier($0) })
        lock.withLock {
            for id in ids { banks.removeValue(forKey: id) }
        }
    }

    static func cachedEntryCount(for weights: [MLXArray]) -> Int {
        guard !weights.isEmpty else { return 0 }
        let ids = Set(weights.map { ObjectIdentifier($0) })
        return lock.withLock { ids.reduce(0) { $0 + (banks[$1] != nil ? 1 : 0) } }
    }

    static func warm(_ model: Inkling2Model) {
        guard Inkling2DecodeSwitches.losslessCodecActive else { return }
        for layer in model.model.layers {
            let list =
                [Inkling2Kernels.weights(of: layer.mlp.experts.gateUp)]
                + (Inkling2Kernels.expertMxPair6Down
                    ? [Inkling2Kernels.weights(of: layer.mlp.experts.down)] : [])
            for bank in list {
                guard let b = bank, b.format == .mxfp8, b.outputs % 4 == 0,
                    b.inputs == 2304 || b.inputs == 1152
                else { continue }
                let id = ObjectIdentifier(b.weight)
                if lock.withLock({ banks[id] != nil }) { continue }
                let built = encodeAndVerify(b.weight, experts: b.experts, n: b.outputs, k: b.inputs)
                lock.withLock { if banks[id] == nil { banks[id] = (b.weight, built) } }
            }
        }
        Memory.clearCache()
    }

    private static let encHeader = """
        inline uchar mxp6_epair(uint b0, uint b1) { return uchar(((b0 >> 3) & 15u) | (((b1 >> 3) & 15u) << 4)); }
        inline uchar mxp6_sm(uint b0, uint b1) { return uchar(((b0 & 0x80u) >> 4) | (b0 & 7u) | (b1 & 0x80u) | ((b1 & 7u) << 4)); }
        inline uint mxp6_pair16(uint4 w0, uint4 w1, int j, int q) {
            const uint4 qv = (q < 2) ? w0 : w1;
            const uint w = (j < 2) ? ((q & 1) ? qv.z : qv.x) : ((q & 1) ? qv.w : qv.y);
            return (j & 1) ? (w >> 16) : (w & 0xFFFFu);
        }
        inline uint mxp6_esc_mask24(uint c24) { const uint x = c24 & (c24 >> 3); return x & (x >> 1) & (x >> 2) & 0x00041041u; }
        """

    private static let histKernel = MLXFast.metalKernel(
        name: "inkling2_mxp6_hist", inputNames: ["w", "prm"], outputNames: ["hist"],
        source: """
            threadgroup atomic_uint lh[256];
            const uint tid = thread_index_in_threadgroup;
            atomic_store_explicit(&lh[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint E = prm[0], N = prm[1], NSB = prm[2], FULL_SB = prm[3] * 8u;
            const size_t total = size_t(E) * N * FULL_SB, stride = size_t(threads_per_grid.x);
            const device uint4* wq = (const device uint4*)w;
            for (size_t idx = size_t(thread_position_in_grid.x); idx < total; idx += stride) {
                const size_t rowAbs = idx / FULL_SB; const uint s = uint(idx % FULL_SB);
                const uint4 q0 = wq[(rowAbs * NSB + s) * 2u], q1 = wq[(rowAbs * NSB + s) * 2u + 1u];
                const uint ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const uint v = ws[i];
                    atomic_fetch_add_explicit(&lh[mxp6_epair(v & 0xFFu, (v >> 8) & 0xFFu)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&lh[mxp6_epair((v >> 16) & 0xFFu, v >> 24)], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint c = atomic_load_explicit(&lh[tid], memory_order_relaxed);
            if (c) atomic_fetch_add_explicit((device atomic_uint*)(hist + tid), c, memory_order_relaxed);
            """, header: encHeader)

    private static let warpPre = """
        const uint E = prm[0], N = prm[1], NSB = prm[2], FULL = prm[3], tpe = N >> 2;
        const uint gtid = thread_position_in_grid.x, warpIdx = gtid >> 5, lane = gtid & 31u;
        if (warpIdx >= E * tpe) return;
        const uint e = warpIdx / tpe, row = (warpIdx % tpe) * 4u + (lane >> 3), sub = lane & 7u;
        const device uint4* wq = ((const device uint4*)w) + (size_t(e) * N + row) * (NSB * 2u);
        """
    private static let countKernel = MLXFast.metalKernel(
        name: "inkling2_mxp6_count", inputNames: ["w", "encLut", "prm"], outputNames: ["counts"],
        source: warpPre + """
            uint tot = 0u;
            for (uint it = 0u; it < FULL; it++) {
                const uint s = sub + it * 8u;
                const uint4 q0 = wq[s * 2u], q1 = wq[s * 2u + 1u];
                const uint ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const uint v = ws[i];
                    tot += uint(encLut[mxp6_epair(v & 0xFFu, (v >> 8) & 0xFFu)] == 63u)
                         + uint(encLut[mxp6_epair((v >> 16) & 0xFFu, v >> 24)] == 63u);
                }
            }
            const uint wsum = simd_sum(tot);
            if (lane == 0u) counts[warpIdx] = wsum;
            """, header: encHeader)

    private static let packKernel = MLXFast.metalKernel(
        name: "inkling2_mxp6_pack", inputNames: ["w", "encLut", "warpOff", "prm"],
        outputNames: ["p6", "esc"],
        source: warpPre + """
            device uint* base = p6 + size_t(warpIdx) * (FULL * 224u); uint cursor = warpOff[warpIdx];
            for (uint it = 0u; it < FULL; it++) {
                const uint s = sub + it * 8u; const uint4 q0 = wq[s * 2u], q1 = wq[s * 2u + 1u];
                uint smArr[4], bArr[4]; uchar epBuf[16]; uint cnt = 0u;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    uint smw = 0u, bw = 0u;
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const uint pr = mxp6_pair16(q0, q1, j, q), b0 = pr & 0xFFu, b1 = pr >> 8;
                        const uchar ep = mxp6_epair(b0, b1); const uint code = uint(encLut[ep]);
                        smw |= uint(mxp6_sm(b0, b1)) << (q * 8); bw |= code << (q * 6);
                        if (code == 63u) epBuf[cnt++] = ep;
                    }
                    smArr[j] = smw; bArr[j] = bw;
                }
                const uint ps = simd_prefix_exclusive_sum(cnt);
                for (uint k = 0u; k < cnt; k++) esc[cursor + ps + k] = epBuf[k];
                cursor += simd_broadcast(ps + cnt, 31);
                device uint* sp = base + it * 224u;
                ((device uint4*)sp)[lane] = uint4(smArr[0], smArr[1], smArr[2], smArr[3]);
                ((device uint2*)(sp + 128u))[lane] = uint2(bArr[0] | ((bArr[1] & 0xFFu) << 24), (bArr[1] >> 8) | ((bArr[2] & 0xFFFFu) << 16));
                sp[192u + lane] = (bArr[2] >> 16) | (bArr[3] << 8);
            }
            """, header: encHeader)

    private static let verifyKernel = MLXFast.metalKernel(
        name: "inkling2_mxp6_verify", inputNames: ["w", "p6", "warpOff", "esc", "lut32", "prm"],
        outputNames: ["mm"],
        source: warpPre + """
            const device uint* base = p6 + size_t(warpIdx) * (FULL * 224u); uint cursor = warpOff[warpIdx], bad = 0u;
            for (uint it = 0u; it < FULL; it++) {
                const device uint* sp = base + it * 224u;
                const uint4 sm = ((const device uint4*)sp)[lane];
                const uint2 c01 = ((const device uint2*)(sp + 128u))[lane]; const uint c2 = sp[192u + lane];
                const uint bArr[4] = {c01.x & 0xFFFFFFu, (c01.x >> 24) | ((c01.y & 0xFFFFu) << 8), (c01.y >> 16) | ((c2 & 0xFFu) << 16), c2 >> 8};
                const uint smArr[4] = {sm.x, sm.y, sm.z, sm.w};
                const uint cnt = popcount(mxp6_esc_mask24(bArr[0])) + popcount(mxp6_esc_mask24(bArr[1]))
                    + popcount(mxp6_esc_mask24(bArr[2])) + popcount(mxp6_esc_mask24(bArr[3]));
                const uint ps = simd_prefix_exclusive_sum(cnt); uint ep = cursor + ps; cursor += simd_broadcast(ps + cnt, 31);
                const uint s = sub + it * 8u; const uint4 q0 = wq[s * 2u], q1 = wq[s * 2u + 1u];
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const uint code = (bArr[j] >> (q * 6)) & 63u;
                        const uint e32 = (code == 63u) ? (((uint(esc[ep]) & 15u) << 10) | ((uint(esc[ep]) >> 4) << 26)) : lut32[code];
                        if (code == 63u) ep++;
                        const uint smB = (smArr[j] >> (q * 8)) & 0xFFu;
                        const uint rb0 = ((smB & 8u) << 4) | (((e32 >> 10) & 15u) << 3) | (smB & 7u);
                        const uint rb1 = (smB & 0x80u) | (((e32 >> 26) & 15u) << 3) | ((smB >> 4) & 7u);
                        if ((rb0 | (rb1 << 8)) != mxp6_pair16(q0, q1, j, q)) bad++;
                    }
                }
            }
            if (bad) atomic_fetch_add_explicit((device atomic_uint*)mm, bad, memory_order_relaxed);
            """, header: encHeader)

    private static func encodeAndVerify(_ w: MLXArray, experts e: Int, n: Int, k: Int)
        -> Inkling2MX8Pair6Bank?
    {
        let nsb = k / 32
        let full = nsb / 8
        let totalWarps = e * (n / 4)
        let prm = MLXArray([UInt32(e), UInt32(n), UInt32(nsb), UInt32(full), 0, 0, 0, 0], [8])
        let hGroups = max(1, min(256, (e * n * full * 8 + 255) / 256))
        let hist = histKernel(
            [w, prm], grid: (hGroups * 256, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[256]],
            outputDTypes: [.uint32], initValue: 0)[0]
        eval(hist)
        let hArr = hist.asArray(UInt32.self)
        let order = (0 ..< 256).sorted { hArr[$0] > hArr[$1] }
        var encHost = [UInt8](repeating: 63, count: 256)
        var lut32Host = [UInt32](repeating: 0, count: 64)
        for rank in 0 ..< 63 {
            let ep = order[rank]
            encHost[ep] = UInt8(rank)
            lut32Host[rank] = (UInt32(ep & 15) << 10) | (UInt32(ep >> 4) << 26)
        }
        let encLut = MLXArray(encHost, [256])
        let lut32 = MLXArray(lut32Host, [64])
        let wGrid = ((totalWarps * 32 + 255) / 256) * 256
        let counts = countKernel(
            [w, encLut, prm], grid: (wGrid, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[totalWarps]], outputDTypes: [.uint32])[0]
        eval(counts)
        var offHost = [UInt32](repeating: 0, count: totalWarps)
        var totalEsc: UInt32 = 0
        for (i, c) in counts.asArray(UInt32.self).enumerated() {
            offHost[i] = totalEsc
            totalEsc &+= c
        }
        let warpOff = MLXArray(offHost, [totalWarps])
        let packedOut = packKernel(
            [w, encLut, warpOff, prm], grid: (wGrid, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[totalWarps, full * 224], [max(1, Int(totalEsc))]],
            outputDTypes: [.uint32, .uint8])
        let mm = verifyKernel(
            [w, packedOut[0], warpOff, packedOut[1], lut32, prm], grid: (wGrid, 1, 1),
            threadGroup: (256, 1, 1), outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
        eval(packedOut[0], packedOut[1], lut32, warpOff, mm)
        let mmVal = mm.item(UInt32.self)
        if Inkling2BytesProjection.codecLogEnabled {
            let bw =
                Double(totalWarps * full * 224 * 4 + Int(totalEsc) + e * n * (nsb % 8) * 32) * 8.0
                / Double(e * n * k)
            let er = Double(totalEsc) * 100.0 / Double(e * n * full * 128)
            fputs(
                String(
                    format: "[p5-m2-codec] MX8-Pair6 [%d,%d,%d] %.3f b/w esc=%.2f%% mm=%u %@\n", e,
                    n, k, bw, er, mmVal, mmVal == 0 ? "OK" : "FAIL"), stderr)
        }
        guard mmVal == 0 else { return nil }
        return Inkling2MX8Pair6Bank(
            packed: packedOut[0], warpOff: warpOff, escapes: packedOut[1], lut32: lut32)
    }
}
