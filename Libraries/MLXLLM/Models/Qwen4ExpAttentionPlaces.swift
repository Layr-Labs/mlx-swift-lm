// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// The sparse attention of Qwen4 with the values' work done once, for one request
/// (`Qwen4ExpParallelQSA`) and for several that read the pages
/// (`Qwen4ExpCacheAttention`).
///
/// Their values kernels run in 32 parts, and each works out again which slots
/// count and where they lie, masks the scores again and searches the largest one
/// again. Here the scores kernel, which knows all of that anyway, leaves it behind: the
/// masked and scaled scores in place, and in the score bank's padding rows each
/// 32 slots' largest score and one word per block, with a bit for each token that
/// counts and, for several requests, the block's address. The values only load and
/// add. The scores kernel also gives both of its SIMD groups real query rows; one
/// of them used to compute the padding.
///
/// The operations on every score and value and their order are the same, and so
/// are the bits (`check`, `checkAlone`). Launches, buffers and shapes don't
/// change, only the values' threadgroups are half as wide. The two kernels belong
/// together: other values kernels don't expect a scaled bank.
///
/// The addresses are the GPU's own, valid while both launches bind the segments.
/// The values kernel therefore still takes all of them as inputs, and names them
/// (`resident`), so they stay bound and ordered if the launches fall into
/// different command buffers. A block starts at a multiple of 512 bytes of its
/// segment, which leaves the address's low bits free.
///
/// Off unless `DARKBLOOM_QWEN4_ATTENTION_PLACES=1`.
enum Qwen4ExpAttentionPlaces {
    static let environmentKey = "DARKBLOOM_QWEN4_ATTENTION_PLACES"
    static let requested = Qwen4ExpEnvironment.processSnapshot[environmentKey] == "1"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var override: Bool?

    typealias Pages = Qwen4ExpCacheAttention
    static let gqa = 8, partitions = 32

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdict: Bool?
    nonisolated(unsafe) private static var aloneVerdict: Bool?
    nonisolated(unsafe) private static var attended = (alone: 0, pages: 0)
    /// Attention calls that took these kernels (graph-path evidence).
    static var calls: (alone: Int, pages: Int) { lock.withLock { attended } }
    static func record(alone: Bool, rows: Int) {
        lock.withLock {
            if alone { attended.alone += 1 } else { attended.pages += 1 }
        }
        CBv2WayCounts.took(.attentionPlaces, rows)
    }
    static func resetForTesting() {
        lock.withLock {
            verdict = nil
            aloneVerdict = nil
        }
    }

    /// The padding rows must be there: not with `H_PAD` 8.
    static func covers(gqa: Int, partitions: Int, depad: Bool) -> Bool {
        gqa == self.gqa && partitions == self.partitions && !depad
    }

    /// Several requests on the pages: requested, covered and equal to the copy's
    /// kernels, checked at load.
    static func active(gqa: Int, partitions: Int, depad: Bool) -> Bool {
        (override ?? requested) && covers(gqa: gqa, partitions: partitions, depad: depad)
            && lock.withLock { verdict } == true
    }

    /// One request: the same against its own pipelined kernels.
    static func activeAlone(gqa: Int, partitions: Int, depad: Bool, dtype: DType) -> Bool {
        (override ?? requested) && covers(gqa: gqa, partitions: partitions, depad: depad)
            && dtype == .bfloat16 && lock.withLock { aloneVerdict } == true
    }

    // MARK: Sources

    /// `base`'s scores with real rows in both SIMD groups; `left` is what stays
    /// behind for the values.
    private static func scores(_ base: String, left: String) -> String {
        Pages.edit(
            base,
            [
                (
                    "constexpr int Q_ELEMS = H_PAD * (DC / 8);",
                    "constexpr int Q_ELEMS = GQA * (DC / 8);\n    constexpr int HALF = TK / 2;"
                ),
                ("threadgroup T Qs[2][H_PAD * LDQ];", "threadgroup T Qs[2][GQA * LDQ];"),
                ("QsaMMATile<float, 1, TK> Ktile;", "QsaMMATile<float, 1, HALF> Ktile;"),
                ("QsaMMATile<float, TQ, TK> Stile;", "QsaMMATile<float, TQ, HALF> Stile;"),
                (
                    "const short tm = kFragSize * TQ * short(simd_group_id);",
                    """
                    const short tm = 0;
                    const short key0 = short(simd_group_id) * HALF * kFragSize + sn;
                    """
                ),
                (
                    "&Ks[buf][sn * LDV + sm + dd * kFragSize]",
                    "&Ks[buf][key0 * LDV + sm + dd * kFragSize]"
                ),
                (
                    "qsa_tile_matmad<float, TQ, TK, 1>(Stile",
                    "qsa_tile_matmad<float, TQ, HALF, 1>(Stile"
                ),
                (
                    "const int padded_tokens = n_tiles * BK;",
                    "const int padded_tokens = n_tiles * BK;\n" + maskedScores + left
                ),
                ("+ size_t(topk_off + sn);", "+ size_t(topk_off + key0);"),
                ("short2(BK - sn, H_PAD - (tm + sm))", "short2(BK - key0, GQA - sm)"),
            ])
    }

    /// Scaled here and not beside the values' subtraction, where the compiler may
    /// fuse the two and round once less.
    private static let maskedScores = """
        float top[1] = {-INFINITY};
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < HALF; ++j) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < 2; ++e) {
                Stile.frag_at(0, j)[e] = selected_pos[key0 + j * 8 + e] < 0
                    ? -INFINITY : Stile.frag_at(0, j)[e] * ((1.0f / 16.0f) * M_LOG2E_F);
            }
        }
        Stile.template row_reduce<QsaMaxOp>(top);

        """

    // Bank rows 0 ..< 8 of a key head hold its scores. Row 10 takes the largest score
    // of every 32 slots for each query head, key head 0's row 8 a word per block.

    static func scoresSource(bindings: Int) -> String {
        let cases = (0 ..< bindings).map { "case \($0): from = segment\($0); break;" }
            .joined(separator: " ")
        return scores(
            Pages.scoresSource(gqa: gqa, depad: false, bindings: bindings),
            left: """
                if (sn == 0) {
                    output[(size_t(kv_head) * H_PAD + 10) * size_t(padded_tokens)
                        + size_t((sm * n_tiles + ktile) * 2 + int(simd_group_id))] =
                        top[0];
                }
                if (kv_head == 0 && lane < BK && (lane & 3) == 0) {
                    const int found = row_segment[lane / 4];
                    const device T* from = nullptr;
                    switch (found) { \(cases) default: break; }
                    ulong at = 0ul;
                    if (from != nullptr) {
                        at = reinterpret_cast<ulong>(from + size_t(value_offsets[found]) + size_t(row_start[lane / 4]) * 256);
                        for (int i = 0; i < 4; ++i) {
                            const int p = selected_pos[lane + i];
                            if (p >= 0 && p < page_length) at |= ulong(1) << i;
                        }
                    }
                    ((device ulong*)(output + size_t(8) * size_t(padded_tokens)))[(topk_off + lane) / 4] = at;
                }
                """)
    }

    static func aloneScoresSource() -> String {
        scores(
            Qwen4ExpDecodePV.scoresSource(gqa: gqa),
            left: """
                device float* bank = output + size_t(q_pos) * size_t(2 * H_PAD * padded_tokens);
                if (sn == 0) {
                    bank[(size_t(kv_head) * H_PAD + 10) * size_t(padded_tokens)
                        + size_t((sm * n_tiles + ktile) * 2 + int(simd_group_id))] = top[0];
                }
                if (kv_head == 0 && (lane & 3) == 0) {
                    uint real = 0u;
                    for (int i = 0; i < 4; ++i) real |= uint(selected_pos[lane + i] >= 0) << i;
                    ((device uint*)(bank + size_t(8) * size_t(padded_tokens)))[(topk_off + lane) / 4] = real;
                }
                """)
    }

    /// `word`: a block's word in the bank; `place`: slot `k`'s value there.
    private static func values(word: String, place: String) -> String {
        """
        QsaMMATile<float, 1, 1> O;
        O.clear();
        float largest = Limits<float>::finite_min;
        float sum = 0.0f;
        \(word) at[8];
        vec<T, 2> v[8];
        float2 s[8];
        float top = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < 8; ++k) at[k] = where[k * 2];
        for (int tile = -1; tile < TILES; ++tile) {
            vec<T, 2> v_now[8];
            float2 s_now[8];
            const float top_now = top;
            _Pragma("clang loop unroll(full)")
            for (int k = 0; k < 8; ++k) { v_now[k] = v[k]; s_now[k] = s[k]; }
            if (tile + 1 < TILES) {
                _Pragma("clang loop unroll(full)")
                for (int k = 0; k < 8; ++k) {
                    const bool real = ((at[k] >> bit) & 1) != 0;
                    const device T* from = real
                        ? \(place) : (const device T*)row;
                    const vec<T, 2> got = *(const device vec<T, 2>*)from;
                    v[k] = real ? got : vec<T, 2>(T(0));
                    s[k] = *(const device packed_float2*)(row + (tile + 1) * BK + k * 8);
                }
                const float2 both = *(const device float2*)(tops + (tile + 1) * 2);
                top = metal::max(both.x, both.y);
                if (tile + 2 < TILES) {
                    _Pragma("clang loop unroll(full)")
                    for (int k = 0; k < 8; ++k) at[k] = where[(tile + 2) * 16 + k * 2];
                }
            }
            if (tile < 0) continue;
            const float now = metal::max(largest, top_now);
            const float factor = metal::fast::exp2(largest - now);
            largest = now;
            float tile_sum = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int k = 0; k < 8; ++k) {
                s_now[k] = metal::fast::exp2(s_now[k] - now);
                Frag::template row_reduce<QsaSumOp>(s_now[k], &tile_sum);
            }
            sum = sum * factor + tile_sum;
            thread float2& o = O.frag_at(0, 0);
            o *= factor;
            _Pragma("clang loop unroll(full)")
            for (int k = 0; k < 8; ++k) {
                float2 b = float2(v_now[k]);
                Frag::mma(o, s_now[k], b, o);
            }
        }
        O.frag_at(0, 0) /= sum;

        """
    }

    static func valuesSource(bindings: Int) -> String {
        let parent = Pages.valuesSource(gqa: gqa, depad: false, bindings: bindings)
        let anchor = "uint simd_lane_id = thread_index_in_simdgroup;"
        let parts = parent.components(separatedBy: anchor)
        precondition(parts.count == 2, "Qwen4 attention places: the values kernel's source moved")
        let resident = (0 ..< bindings).map { "int(segment\($0)[0])" }.joined(separator: " + ")
        return Pages.edit(
            parts[0],
            [
                (
                    "fence[0] = written[0] + 1;",
                    // The width is never 0; the compiler can't know.
                    "fence[0] = written[0] + 1; if (layout[4] <= 0) { fence[0] = \(resident); }"
                )
            ])
                + """
                constexpr int TILES = 33;
                constexpr int PADDED = TILES * BK;
                static_assert(BK == 64 && DC == 8, "one fragment of dimensions a part");
                using Frag = QsaBaseMMAFrag<float>;
                const short2 coord = Frag::get_coord(ushort(thread_index_in_simdgroup));
                const int sm = coord.y;
                const int sn = coord.x;
                const int kv_head = int(threadgroup_position_in_grid.y);
                const int part = int(threadgroup_position_in_grid.z);
                const device float* row = score_bank + size_t((kv_head * 16 + sm) * PADDED + sn);
                const device float* tops = score_bank + size_t((kv_head * 16 + 10) * PADDED + sm * TILES * 2);
                const device ulong* where = (const device ulong*)(score_bank + size_t(8 * PADDED)) + (sm >> 2);
                const ulong own = ulong((kv_head * 16 + (sm & 3)) * 256 + part * DC + sn) * sizeof(T);
                const ushort bit = ushort(sm & 3);

                """
            + values(
                word: "ulong", place: "reinterpret_cast<const device T*>((at[k] & ~15ul) + own)")
                + """
                device T* out = output + size_t(kv_head * 8 + sm) * 256 + size_t(part * DC + sn);
                out[0] = static_cast<T>(O.frag_at(0, 0)[0]);
                out[1] = static_cast<T>(O.frag_at(0, 0)[1]);
                """
    }

    static func aloneValuesSource() -> String {
        """
        constexpr int TILES = 33;
        constexpr int PADDED = TILES * BK;
        static_assert(BK == 64 && DC == 8, "one fragment of dimensions a part");
        using Frag = QsaBaseMMAFrag<float>;
        const short2 coord = Frag::get_coord(ushort(thread_index_in_simdgroup));
        const int sm = coord.y;
        const int sn = coord.x;
        const int kv_head = int(threadgroup_position_in_grid.y);
        const int part = int(threadgroup_position_in_grid.z);
        const int q_pos = int(threadgroup_position_in_grid.x);
        const int M = int(queries_shape[2]);
        if (q_pos >= M || kv_head >= 2 || part >= OPARTS) return;
        score_bank += size_t(q_pos) * size_t(2 * 16 * PADDED);
        const device float* row = score_bank + size_t((kv_head * 16 + sm) * PADDED + sn);
        const device float* tops = score_bank + size_t((kv_head * 16 + 10) * PADDED + sm * TILES * 2);
        const device uint* where = (const device uint*)(score_bank + size_t(8 * PADDED)) + (sm >> 2);
        const device T* own = values + size_t(kv_head) * size_t(values_strides[1])
            + (size_t(q_pos) * 2051 + size_t(sm)) * size_t(values_strides[2]) + size_t(part * DC + sn);
        const ushort bit = ushort(sm & 3);

        """
            + values(
                word: "uint",
                place: "own + size_t((tile + 1) * BK + k * 8) * size_t(values_strides[2])")
                + """
                device T* out = output + (size_t(kv_head * 8 + sm) * size_t(M) + size_t(q_pos)) * 256 + size_t(part * DC + sn);
                out[0] = static_cast<T>(O.frag_at(0, 0)[0]);
                out[1] = static_cast<T>(O.frag_at(0, 0)[1]);
                """
    }

    // MARK: Kernels

    private static let pageKernels: (scores: MLXFast.MLXFastKernel, values: MLXFast.MLXFastKernel) =
        {
            let bindings = PagedJointPages.segmentLimit
            return (
                MLXFast.metalKernel(
                    name: "qwen4_qsa_scores_pages_places_gqa8",
                    inputNames: ["queries", "selected", "q_offset", "written"] + Pages.pageInputs,
                    outputNames: ["output"], source: scoresSource(bindings: bindings),
                    header: qwen4SparseGQASteelHeader, ensureRowContiguous: true),
                MLXFast.metalKernel(
                    name: "qwen4_qsa_values_pages_places_gqa8",
                    inputNames: ["selected", "q_offset", "score_bank", "written"]
                        + Pages.pageInputs,
                    outputNames: ["output", "fence"], source: valuesSource(bindings: bindings),
                    header: qwen4SparseGQASteelHeader, ensureRowContiguous: true)
            )
        }()
    static var scoresKernel: MLXFast.MLXFastKernel { pageKernels.scores }
    static var valuesKernel: MLXFast.MLXFastKernel { pageKernels.values }

    /// Scores, then values, with their entries for the kernel cache.
    private static let alone: [(kernel: MLXFast.MLXFastKernel, identity: MetalKernelIdentity)] = [
        (
            MLXFast.metalKernel(
                name: "qwen4_parallel_qk_scores_places_gqa8",
                inputNames: ["queries", "keys", "selected", "q_offset"],
                outputNames: ["output"], source: aloneScoresSource(),
                header: qwen4SparseGQASteelHeader, ensureRowContiguous: true),
            MetalKernelIdentity(
                name: "qwen4_parallel_qk_scores_places_gqa8",
                inputNames: ["queries", "keys", "selected", "q_offset"],
                outputNames: ["output"], source: aloneScoresSource(),
                header: qwen4SparseGQASteelHeader, ensureRowContiguous: true,
                deviceKey: Qwen4ExpInexactOptIn.gpuName)
        ),
        (
            MLXFast.metalKernel(
                name: "qwen4_ordered_pv_places_gqa8",
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
                outputNames: ["output"], source: aloneValuesSource(),
                header: qwen4SparseGQASteelHeader, ensureRowContiguous: true),
            MetalKernelIdentity(
                name: "qwen4_ordered_pv_places_gqa8",
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
                outputNames: ["output"], source: aloneValuesSource(),
                header: qwen4SparseGQASteelHeader, ensureRowContiguous: true,
                deviceKey: Qwen4ExpInexactOptIn.gpuName)
        ),
    ]

    private static func launch(
        values: Bool, _ inputs: [MLXArray], template: [(String, any KernelTemplateArg)],
        grid: (Int, Int, Int), threadGroup: (Int, Int, Int), shape: [Int], dtype: DType
    ) -> MLXArray {
        let (kernel, identity) = alone[values ? 1 : 0]
        guard Qwen4ExpDecodePV.metalKernelCacheEnabled else {
            return kernel(
                inputs, template: template, grid: grid, threadGroup: threadGroup,
                outputShapes: [shape], outputDTypes: [dtype])[0]
        }
        let handle = MetalKernelRuntime.shared.kernel(identity: identity) { kernel }
        return MetalKernelRuntime.shared.apply(
            handle, inputs: inputs, template: template, grid: grid, threadGroup: threadGroup,
            outputShapes: [shape], outputDTypes: [dtype])[0]
    }

    // MARK: One request

    /// `Qwen4ExpParallelQSA.attend`'s two pipelined launches (compact K/V, 32 parts) for
    /// `inputs` = queries, keys, values, selected blocks and offsets.
    static func attendAlone(
        inputs: [MLXArray], queryTokens: Int, outputShape: [Int], dtype: DType
    ) -> MLXArray {
        let keyTiles = (Qwen4ExpCompactQSA.slotsPerQuery + 63) / 64
        let bank = launch(
            values: false, [inputs[0], inputs[1], inputs[3], inputs[4]],
            template: [("T", dtype), ("BK", 64), ("DC", 64)],
            grid: (queryTokens * 32, 4, keyTiles), threadGroup: (32, 2, 1),
            shape: [queryTokens, 2, 16, keyTiles * 64], dtype: .float32)
        return launch(
            values: true, [inputs[0], inputs[2], inputs[3], inputs[4], bank],
            template: [("T", dtype), ("BK", 64), ("DC", 8), ("OPARTS", partitions)],
            grid: (queryTokens * 32, 2, partitions), threadGroup: (32, 1, 1),
            shape: outputShape, dtype: dtype)
    }

    // MARK: Load checks

    /// `Qwen4ExpCacheAttention.check`'s probes and two with more rows a request on
    /// these kernels against the copy's. Only where the page-reading kernels
    /// themselves passed.
    @discardableResult
    static func check(_ kind: Pages.Rows.Kind) -> Bool {
        let depad = Qwen4ExpQSAGQA8Depad.geometryActive(
            gqa: kind.gqa, kvHeads: Pages.Rows.kvHeads, headDim: Pages.Rows.headDim,
            depad: kind.depad)
        guard covers(gqa: kind.gqa, partitions: kind.partitions, depad: depad), Pages.check(kind)
        else { return false }
        if let known = lock.withLock({ verdict }) { return known }
        let same =
            (try? withError { fault -> Bool in
                for (requests, width, bindings) in [
                    (3, 2, 1), (2, 1, 3), (3, 3, 8), (4, 1, 8), (2, 3, 8), (2, 4, 2), (1, 1, 8),
                    (1, 6, 8),
                ] {
                    guard
                        try Pages.probe(
                            kind, requests: requests, width: width, bindings: bindings,
                            fault: fault,
                            places: true)
                    else { return false }
                }
                return true
            }) ?? false
        lock.withLock { verdict = same }
        say("several requests", same)
        return same
    }

    /// One request's kernels against today's: one to six rows, histories that end
    /// anywhere in a block, and blocks past a row's end.
    @discardableResult
    static func checkAlone() -> Bool {
        if let known = lock.withLock({ aloneVerdict }) { return known }
        guard Device.defaultDevice().deviceType == .gpu else { return false }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let slots = Qwen4ExpCompactQSA.slotsPerQuery
        let same =
            (try? withError { fault -> Bool in
                for (count, width) in [(2_052, 1), (2_055, 3), (4_441, 2), (16_389, 6), (9_002, 4)]
                {
                    let offset = count - width
                    let seed = UInt64(9_700 + count + width)
                    func random(_ shape: [Int], _ part: UInt64) -> MLXArray {
                        MLXRandom.normal(shape, key: MLXRandom.key(seed + part)).asType(.bfloat16)
                    }
                    let blocks = (0 ..< width).flatMap { row -> [Int32] in
                        let complete = (offset + row + 1) / 4
                        // The last ones lie past the row's end.
                        return (0 ..< 512).map {
                            Int32($0 * complete / 512 + ($0 > 508 ? row + 1 : 0))
                        }
                    }
                    let inputs = [
                        random([1, 16, width, 256], 0), random([1, 2, width * slots, 256], 1),
                        random([1, 2, width * slots, 256], 2),
                        MLXArray(blocks, [1, 1, width, 512]),
                        MLXArray([Int32(offset), Int32(count)]),
                    ]
                    let shape = [1, 16, width, 256]
                    let want = $override.withValue(false) {
                        Qwen4ExpParallelQSA.attend(
                            inputs: inputs, queryTokens: width, outputPartitions: 4,
                            valuePartitions: partitions, compactKV: true, outputShape: shape,
                            dtype: .bfloat16, gqa: gqa, pipelinedValues: true, pipelinedScores: true
                        ).output
                    }
                    let got = attendAlone(
                        inputs: inputs, queryTokens: width, outputShape: shape, dtype: .bfloat16)
                    eval(want, got)
                    try fault.check()
                    guard
                        got.view(dtype: .uint16).asArray(UInt16.self)
                            == want.view(dtype: .uint16).asArray(UInt16.self)
                    else { return false }
                }
                return true
            }) ?? false
        lock.withLock { aloneVerdict = same }
        say("one request", same)
        return same
    }

    private static func say(_ what: String, _ same: Bool) {
        FileHandle.standardError.write(
            Data(
                "[qwen4-attention-places] \(what): \(same ? "on" : "off, bits differ")\n".utf8))
    }
}
