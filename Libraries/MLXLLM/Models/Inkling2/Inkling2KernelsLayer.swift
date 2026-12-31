// Fused decode/verify layer application for Inkling 2: the block-residual
// mixes, message gates, norms, clips, short convolutions, output gate and
// expert combine of one layer application in a handful of row-exact kernels.
// FP32 arithmetic, rounded to the model dtype at the module graph's rounding
// points (the reference's), or only at interface tensors with
// DARKBLOOM_INKLING2_REFERENCE_ROUNDING=0.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension Inkling2Kernels {
    /// Threads per row of the row kernels (mixes, gate tails, post-MLP).
    static let rowThreads = 1024
    /// Threads per threadgroup of the split gate tail (1024 / TA groups per row;
    /// `DARKBLOOM_INKLING2_TAIL_TA`: 32, 64, 128 or 256; default 64).
    static let gateTailThreads: Int = {
        let v = Inkling2Env.int("DARKBLOOM_INKLING2_TAIL_TA", default: 64)
        return [32, 64, 128, 256].contains(v) ? v : 64
    }()
    /// Shared-weight multi-row gate tail for 2..8 rows: loads `forget`/`gain`
    /// once across all rows in the step (`DARKBLOOM_INKLING2_TAIL_SHARED=0`
    /// keeps one row per threadgroup). `DARKBLOOM_INKLING2_TAIL_MULTI_TA`
    /// chooses its threadgroup size (32, 64, 128 or 256; default 64 -> 16 TGs
    /// per gate, 48 for attention).
    static let gateTailSharedEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_TAIL_SHARED", default: true)
    static let gateTailMultiThreads: Int = {
        let v = Inkling2Env.int("DARKBLOOM_INKLING2_TAIL_MULTI_TA", default: 64)
        return [32, 64, 128, 256].contains(v) ? v : 64
    }()
    /// `DARKBLOOM_INKLING2_GATE_TAIL_COALESCED=0` keeps the partial+scale path.
    static let gateTailCoalescedEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_GATE_TAIL_COALESCED", default: true)
    /// Threadgroup size of the fused `gate_tail_flat` kernel (`NN = 3`: 256 -> 54 TGs vs 108 TGs at 128).
    static let gateTailFlatThreads = 256

    fileprivate final class LayerConstants: @unchecked Sendable {
        private let lock = NSLock()
        private var dummies: [DType: MLXArray] = [:]
        private var params: [[UInt32]: MLXArray] = [:]
        private let dummyBF16 = LayerConstants.mkDummy(.bfloat16)
        private let dummyFP16 = LayerConstants.mkDummy(.float16)
        private let dummyFP32 = LayerConstants.mkDummy(.float32)
        let zeroInt32: MLXArray = {
            let a = MLXArray([Int32(0)])
            eval(a)
            return a
        }()
        private let zeroP = LayerConstants.mkParams([0])
        private let eps1e6P = LayerConstants.mkParams([1e-6])
        private let tokP: [MLXArray] = (0 ... 16).map { LayerConstants.mkParams([Float($0)]) }

        private static func mkDummy(_ dtype: DType) -> MLXArray {
            let a = MLXArray.zeros([8], dtype: dtype)
            eval(a)
            return a
        }
        private static func mkParams(_ v: [Float]) -> MLXArray {
            let a = MLXArray(v + Array(repeating: 0, count: max(0, 8 - v.count)))
            eval(a)
            return a
        }

        func dummy(_ dtype: DType) -> MLXArray {
            switch dtype {
            case .bfloat16: return dummyBF16
            case .float16: return dummyFP16
            case .float32: return dummyFP32
            default:
                return lock.withLock {
                    if let a = dummies[dtype] { return a }
                    let a = Self.mkDummy(dtype)
                    dummies[dtype] = a
                    return a
                }
            }
        }
        func param(_ v: Float) -> MLXArray { v == 0 ? zeroP : v == 1e-6 ? eps1e6P : params([v]) }
        func tokenCount(_ l: Int) -> MLXArray {
            (0 ... 16).contains(l) ? tokP[l] : params([Float(l)])
        }
        func params(_ values: [Float]) -> MLXArray {
            let p = values + Array(repeating: 0, count: max(0, 8 - values.count))
            let k = p.map(\.bitPattern)
            return lock.withLock {
                if let a = params[k] { return a }
                let a = MLXArray(p)
                eval(a)
                params[k] = a
                return a
            }
        }
    }

    fileprivate static let layerConstants = LayerConstants()

    final class LocalLaunchCache {
        private static let threadKey = "darkbloom.inkling2.layerLaunchCache"
        private var table: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        static var current: LocalLaunchCache {
            let d = Thread.current.threadDictionary
            if let c = d[threadKey] as? LocalLaunchCache { return c }
            let c = LocalLaunchCache()
            d[threadKey] = c
            return c
        }
        @inline(__always)
        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            if let hit = table[key] { return hit }
            let v = Inkling2Kernels.launches.launch(key, make)
            table[key] = v
            return v
        }
    }

    static func plane(_ x: MLXArray, _ i: Int) -> MLXArray {
        (i == 0 && x.dim(0) == 1 ? x : x[i ..< i + 1]).squeezed(axis: 0)
    }

    /// BF16 copies of FP32 weights whose values are BF16 (the checkpoint
    /// stores router and message-gate weights in BF16; the loader widens them):
    /// reading half the bytes gives the same values. Weights that are not
    /// exactly BF16 are used as they are.
    fileprivate final class ExactHalfCopies: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [ObjectIdentifier: (source: MLXArray, copy: MLXArray)] = [:]

        func copy(_ w: MLXArray) -> MLXArray {
            guard w.dtype == .float32 else { return w }
            if let copy = Inkling2WeightCopies.current?.copy(w, requireEvaluated: false) {
                return copy
            }
            let id = ObjectIdentifier(w)
            if let hit = lock.withLock({ entries[id] }) { return hit.copy }
            let half = w.asType(.bfloat16)
            eval(half)
            let exact = arrayEqual(half.asType(.float32), w).item(Bool.self)
            let chosen = exact ? half : w
            lock.withLock { entries[id] = (w, chosen) }
            return chosen
        }

        func cached(_ w: MLXArray) -> MLXArray? {
            lock.withLock { entries[ObjectIdentifier(w)]?.copy }
        }

        func invalidate(weights: [MLXArray]) {
            guard !weights.isEmpty else { return }
            let ids = Set(weights.map { ObjectIdentifier($0) })
            lock.withLock {
                for id in ids { entries.removeValue(forKey: id) }
            }
        }

        func cachedCount(for weights: [MLXArray]) -> Int {
            guard !weights.isEmpty else { return 0 }
            let ids = Set(weights.map { ObjectIdentifier($0) })
            return lock.withLock { ids.reduce(0) { $0 + (entries[$1] != nil ? 1 : 0) } }
        }
    }

    fileprivate static let halfCopies = ExactHalfCopies()

    /// The router weight as read by the kernels (BF16 copy when exact).
    static func halfCopiesForRouter(_ w: MLXArray) -> MLXArray { halfCopies.copy(w) }

    /// Returns a cached BF16 half-copy of `w` if one has been created (for cache invalidation).
    static func cachedHalfCopy(_ w: MLXArray) -> MLXArray? { halfCopies.cached(w) }

    /// Evicts cached BF16 half-copies for all router and message-gate weights in `textModel`.
    static func invalidateHalfCopies(for textModel: Inkling2TextModel) {
        var weights: [MLXArray] = []
        weights.reserveCapacity(textModel.layers.count * 13)
        for layer in textModel.layers {
            weights.append(layer.mlp.router.weight)
            if let controllers = layer.controllers {
                for gate in controllers.gates {
                    weights.append(gate.down)
                    weights.append(gate.forget)
                    weights.append(gate.gain)
                }
            }
        }
        halfCopies.invalidate(weights: weights)
    }

    /// Returns cached half-copy entry count touching `weights` (for tests).
    static func cachedHalfCopyCount(for weights: [MLXArray]) -> Int {
        halfCopies.cachedCount(for: weights)
    }

    /// Row reductions: per-thread partials, the fixed lane ladder, then the
    /// simdgroups in index order. Depends only on the row length.
    static let rowHeader =
        header + """

            template <int NV, int NSG, bool SYNC_OUT = true>
            inline void ink2_row_sums(
                thread float* v, threadgroup float* red, int lane, int sgi) {
                #pragma unroll
                for (int k = 0; k < NV; k++) {
                    v[k] = ink2_simd_total(v[k]);
                }
                if (lane == 0) {
                    #pragma unroll
                    for (int k = 0; k < NV; k++) {
                        red[k * NSG + sgi] = v[k];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Thread k finishes value k (simdgroups in index order) and
                // shares it; `red` holds NV * NSG + NV floats.
                const int tid = sgi * 32 + lane;
                if (tid < NV) {
                    float t = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < NSG; s++) {
                        t += red[tid * NSG + s];
                    }
                    red[NV * NSG + tid] = t;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int k = 0; k < NV; k++) {
                    v[k] = red[NV * NSG + k];
                }
                if constexpr (SYNC_OUT) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            // ink2_row_sums whose finishing thread k also takes precise::rsqrt(sum * mul + add):
            // the same value every thread would compute from the shared sum, computed once.
            template <int NV, int NSG>
            inline void ink2_row_rsqrt(
                thread float* v, threadgroup float* red, int lane, int sgi, float mul, float add) {
                #pragma unroll
                for (int k = 0; k < NV; k++) {
                    v[k] = ink2_simd_total(v[k]);
                }
                if (lane == 0) {
                    #pragma unroll
                    for (int k = 0; k < NV; k++) {
                        red[k * NSG + sgi] = v[k];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int tid = sgi * 32 + lane;
                if (tid < NV) {
                    float t = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < NSG; s++) {
                        t += red[tid * NSG + s];
                    }
                    red[NV * NSG + tid] = metal::precise::rsqrt(t * mul + add);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int k = 0; k < NV; k++) {
                    v[k] = red[NV * NSG + k];
                }
            }

            inline float ink2_sigmoid(float x) {
                const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                return x < 0.0f ? y : 1.0f - y;
            }
            """

    // MARK: Row-state gather

    /// The conv and SSM states of B rows (2 ... 8; each `[1, ...]`, one shape
    /// and dtype per kind, row-contiguous) packed into `[B, ...]` in one launch:
    /// a byte copy (16 bytes per thread), the same values as concatenating them.
    private static let rowStateGatherKernel = MLXFast.metalKernel(
        name: "inkling2_row_state_gather",
        inputNames: [
            "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7",
            "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
        ],
        outputNames: ["conv", "ssm"],
        source: """
            const uint g = thread_position_in_grid.x;
            if (g < uint(ROWS * VC)) {
                const uint r = g / VC;
                const uint i = g % VC;
                const device uint4* src = (const device uint4*)(r == 0 ? c0 : r == 1 ? c1
                    : r == 2 ? c2 : r == 3 ? c3 : r == 4 ? c4 : r == 5 ? c5 : r == 6 ? c6 : c7);
                ((device uint4*)conv)[g] = src[i];
            } else if (g < uint(ROWS * (VC + VS))) {
                const uint h = g - uint(ROWS * VC);
                const uint r = h / VS;
                const uint i = h % VS;
                const device uint4* src = (const device uint4*)(r == 0 ? s0 : r == 1 ? s1
                    : r == 2 ? s2 : r == 3 ? s3 : r == 4 ? s4 : r == 5 ? s5 : r == 6 ? s6 : s7);
                ((device uint4*)ssm)[h] = src[i];
            }
            """)

    /// `DARKBLOOM_INKLING2_STATE_GATHER=0` keeps the concatenation (A/B runs).
    static let rowStateGatherEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_STATE_GATHER", default: true)

    /// `[concatenated(conv, axis: 0), concatenated(ssm, axis: 0)]` in one launch
    /// for 2 ... 8 rows of `[1, ...]` states (one shape and dtype per kind, whole
    /// 16-byte rows); nil when not covered (then concatenate).
    public static func gatherRowStates(conv: [MLXArray], ssm: [MLXArray]) -> [MLXArray]? {
        let rows = conv.count
        guard active, rowStateGatherEnabled, rows >= 2, rows <= 8, ssm.count == rows,
            let c = conv.first, let h = ssm.first, c.ndim >= 2, h.ndim >= 2,
            c.dim(0) == 1, h.dim(0) == 1,
            conv.allSatisfy({ $0.shape == c.shape && $0.dtype == c.dtype }),
            ssm.allSatisfy({ $0.shape == h.shape && $0.dtype == h.dtype })
        else { return nil }
        let convBytes = c.size * c.dtype.size
        let ssmBytes = h.size * h.dtype.size
        guard convBytes % 16 == 0, ssmBytes % 16 == 0, convBytes > 0, ssmBytes > 0 else {
            return nil
        }
        let vc = convBytes / 16
        let vs = ssmBytes / 16
        var key = LaunchKey(kernel: 46, dtype: c.dtype, weightType: h.dtype, a: vc, b: vs, c: rows)
        key.d = c.size
        key.e = h.size
        let launch = launches.launch(key) {
            rowStateGatherKernel.prepare(
                template: [("ROWS", rows), ("VC", vc), ("VS", vs)],
                grid: ((rows * (vc + vs) + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [
                    [rows] + Array(c.shape.dropFirst()), [rows] + Array(h.shape.dropFirst()),
                ],
                outputDTypes: [c.dtype, h.dtype])
        }
        let pad = { (list: [MLXArray]) in (0 ..< 8).map { list[min($0, rows - 1)] } }
        return launch(pad(conv) + pad(ssm))
    }

    // MARK: Segmented products

    /// Several products in one launch: segment `s` multiplies input
    /// `X<s>` by weight `w<s>` (`[N<s>, K]`); the output `[R, NTOT]` holds the
    /// segments side by side. Every output uses the `ink2_mma_tile` sequence
    /// with K split `segmentedSplitK` ways (K only), so a weight's outputs do
    /// not depend on the rows or on the other segments.
    private static let segmentedKernel = MLXFast.metalKernel(
        name: "inkling2_segmented_product",
        inputNames: ["x0", "x1", "x2", "w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7"],
        outputNames: ["out"],
        source: segmentedSource,
        header: header)

    static var segmentedSource: String {
        return """
            const uint lane = thread_index_in_simdgroup;
            const int ks = int(simdgroup_index_in_threadgroup);
            const int rows = x0_shape[0];
            const int groups = (rows + 63) / 64;
            const int group = int(threadgroup_position_in_grid.x) % groups;
            int tile = int(threadgroup_position_in_grid.x) / groups;
            const int sizes[8] = {N0, N1, N2, N3, N4, N5, N6, N7};
            const int sources[8] = {X0, X1, X2, X3, X4, X5, X6, X7};
            int seg = 0;
            int col = 0;
            for (; seg < NSEG - 1; seg++) {
                const int tiles = (sizes[seg] + 7) / 8;
                if (tile < tiles) {
                    break;
                }
                tile -= tiles;
                col += sizes[seg];
            }
            const int nseg = sizes[seg];
            const int first = tile * 8;
            const int nb = nseg >= 8 ? min(first, nseg - 8) : 0;
            const int valid = min(8, nseg);
            const device WT* wsel = seg == 0 ? w0 : seg == 1 ? w1 : seg == 2 ? w2 : seg == 3 ? w3
                : seg == 4 ? w4 : seg == 5 ? w5 : seg == 6 ? w6 : w7;
            const device T* xsel = sources[seg] == 0 ? x0 : sources[seg] == 1 ? x1 : x2;
            const int start = group * 64;
            const int count = min(64, rows - start);
            alignas(16) threadgroup float buf[SK * 64 * MAXRB];
            threadgroup float* mine = buf + ks * 64 * MAXRB;
            const ink2_rows_contiguous src{start};
            const device WT* row0 = wsel + size_t(nb) * K;
            const int rb = MAXRB == 1 ? 1 : (count <= 8 ? 1 : count <= 16 ? 2 : count <= 32 ? 4 : 8);
            if constexpr (MAXRB == 1) {
                ink2_mma_tile<T, WT, 0, K, SK, 1, false, OPT, PF>(xsel, src, count, row0, nullptr, K, 0, lane, ks, mine, valid);
            } else if (rb == 1) {
                ink2_mma_tile<T, WT, 0, K, SK, 1, false, OPT, PF>(xsel, src, count, row0, nullptr, K, 0, lane, ks, mine, valid);
            } else if constexpr (MAXRB == 2) {
                ink2_mma_tile<T, WT, 0, K, SK, 2, false, OPT, PF>(xsel, src, count, row0, nullptr, K, 0, lane, ks, mine, valid);
            } else if (rb == 2) {
                ink2_mma_tile<T, WT, 0, K, SK, 2, false, OPT, PF>(xsel, src, count, row0, nullptr, K, 0, lane, ks, mine, valid);
            } else if constexpr (MAXRB == 4) {
                ink2_mma_tile<T, WT, 0, K, SK, 4, false, OPT, PF>(xsel, src, count, row0, nullptr, K, 0, lane, ks, mine, valid);
            } else if (rb == 4) {
                ink2_mma_tile<T, WT, 0, K, SK, 4, false, OPT, PF>(xsel, src, count, row0, nullptr, K, 0, lane, ks, mine, valid);
            } else {
                ink2_mma_tile<T, WT, 0, K, SK, 8, false, OPT, PF>(xsel, src, count, row0, nullptr, K, 0, lane, ks, mine, valid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int cols = rb * 8;
            for (int e = int(thread_index_in_threadgroup); e < cols * 8;
                 e += int(threads_per_threadgroup.x)) {
                const int nl = e % 8;
                const int c = e / 8;
                const int n = nb + nl;
                if (c >= count || nl >= valid || n < first || n >= nseg) {
                    continue;
                }
                const int at = ((c / 8) * 8 + nl) * 8 + (c % 8);
                float v = buf[at];
                for (int s = 1; s < SK; s++) {
                    v += buf[s * 64 * MAXRB + at];
                }
                out[size_t(start + c) * NTOT + col + n] = static_cast<OT>(v);
            }
            threadgroup_clear(thread_index_in_threadgroup, threads_per_threadgroup.x, buf);
            """
    }

    /// One-row segmented products, one thread per output (`ink2_row_dot`):
    /// the same bits as `segmentedKernel`.
    private static let segmentedGemvKernel = MLXFast.metalKernel(
        name: "inkling2_segmented_gemv",
        inputNames: ["x0", "x1", "x2", "w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7"],
        outputNames: ["out"],
        source: """
            // SPLIT: SK adjacent lanes per output, one split-K chain each, added
            // in chain order (small grids); else one thread per output.
            const int g0 = int(thread_position_in_grid.x);
            const int sub = SPLIT ? g0 % SK : 0;
            const int gid = SPLIT ? g0 / SK : g0;
            const int rows = x0_shape[0];
            const bool valid = gid < rows * NTOT;
            const int r = valid ? gid / NTOT : 0;
            int col = valid ? gid % NTOT : 0;
            const int sizes[8] = {N0, N1, N2, N3, N4, N5, N6, N7};
            const int sources[8] = {X0, X1, X2, X3, X4, X5, X6, X7};
            int seg = 0;
            while (seg < NSEG - 1 && col >= sizes[seg]) {
                col -= sizes[seg];
                seg++;
            }
            const device WT* wsel = seg == 0 ? w0 : seg == 1 ? w1 : seg == 2 ? w2 : seg == 3 ? w3
                : seg == 4 ? w4 : seg == 5 ? w5 : seg == 6 ? w6 : w7;
            const device T* xsel = sources[seg] == 0 ? x0 : sources[seg] == 1 ? x1 : x2;
            if (SPLIT) {
                const float v = ink2_row_chain<T, WT, 0, K, SK, OPT>(
                    xsel + size_t(r) * K, wsel + size_t(col) * K, nullptr, sub);
                float total = v;
                for (int i = 1; i < SK; i++) {
                    total += simd_shuffle_down(v, ushort(i));
                }
                if (valid && sub == 0) {
                    out[size_t(r) * NTOT + (gid % NTOT)] = static_cast<OT>(total);
                }
            } else if (valid) {
                const float v = ink2_row_dot<T, WT, 0, K, SK, OPT>(
                    xsel + size_t(r) * K, wsel + size_t(col) * K, nullptr);
                out[size_t(r) * NTOT + (gid % NTOT)] = static_cast<OT>(v);
            }
            """,
        header: header)

    /// Input values staged in threadgroup memory, read like `ink2_load8`.
    static let stagedLoaderHeader = """

                    // Input values staged in threadgroup memory (T, XPAD elements of
                    // padding after every 32), widened to FP32 like ink2_load8.
                    template <typename T, int XPAD>
                    struct ink2_xl_staged {
                        const threadgroup T* xs;
                        inline ink2_v8 load8(int k0) const {
                            const threadgroup T* p = xs + k0 + (k0 / 32) * XPAD;
                            ink2_v8 r;
                            if constexpr (metal::is_same_v<T, float>) {
                                r.lo = ((const threadgroup float4*)p)[0];
                                r.hi = ((const threadgroup float4*)p)[1];
                            } else if constexpr (metal::is_same_v<T, half>) {
                                r.lo = float4(((const threadgroup half4*)p)[0]);
                                r.hi = float4(((const threadgroup half4*)p)[1]);
                            } else {
                                const uint4 u = *((const threadgroup uint4*)p);
                                r.lo = float4(
                                    as_type<float>(u.x << 16), as_type<float>(u.x & 0xFFFF0000u),
                                    as_type<float>(u.y << 16), as_type<float>(u.y & 0xFFFF0000u));
                                r.hi = float4(
                                    as_type<float>(u.z << 16), as_type<float>(u.z & 0xFFFF0000u),
                                    as_type<float>(u.w << 16), as_type<float>(u.w & 0xFFFF0000u));
                            }
                            return r;
                        }
                    };

        template <typename T, typename WT, int K, int SK, typename OPT, int XPAD>
        inline float ink2_row_chain_staged(const threadgroup T* xs, const device WT* wrow, int ks) {
        if constexpr (metal::is_same_v<T, WT> && metal::is_same_v<WT, OPT> && sizeof(T) == 2) {
        float a = 0.0f; if (ks >= K / 32) return a;
        const device uint4* wp = (const device uint4*)wrow;
        uint4 cw[4];
        #pragma unroll
        for (int b = 0; b < 4; b++) cw[b] = wp[ks * 4 + b];
        for (int s = ks; s < K / 32; s += SK) {
        uint4 nw[4]; const int sn = s + SK;
        if (sn < K / 32) {
        #pragma unroll
        for (int b = 0; b < 4; b++) nw[b] = wp[sn * 4 + b];
        }
        const threadgroup uint4* xp = (const threadgroup uint4*)(xs + s * (32 + XPAD));
        uint4 cx[4];
        #pragma unroll
        for (int b = 0; b < 4; b++) cx[b] = xp[b];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int b = 0; b < 4; b++) {
        const uint ww = j == 0 ? cw[b].x : j == 1 ? cw[b].y : j == 2 ? cw[b].z : cw[b].w;
        const uint xw = j == 0 ? cx[b].x : j == 1 ? cx[b].y : j == 2 ? cx[b].z : cx[b].w;
        const float2 wv = ink2_unpack_pair16<WT>(ww), xv = ink2_unpack_pair16<T>(xw);
        a = fma(wv.x, xv.x, a); a = fma(wv.y, xv.y, a);
        }
        }
        #pragma unroll
        for (int b = 0; b < 4; b++) cw[b] = nw[b];
        }
        return a;
        } else {
        return ink2_row_chain_x<WT, 0, K, SK, OPT>(ink2_xl_staged<T, XPAD>{xs}, wrow, nullptr, ks);
        }
        }
        template <typename WT, int K, int SK, typename OPT, typename XL>
        inline float ink2_row_chain_x_compact(XL xl, const device WT* wrow, int ks) {
        if constexpr (sizeof(WT) == 2 && sizeof(OPT) == 2) {
        float a = 0.0f; if (ks >= K / 32) return a;
        const device uint4* wp = (const device uint4*)wrow;
        #pragma clang loop unroll(disable)
        for (int s = ks; s < K / 32; s += SK) {
        uint4 cw[4], cx[4];
        #pragma unroll
        for (int b = 0; b < 4; b++) {
        cw[b] = wp[s * 4 + b];
        const ink2_v8 u = xl.load8(s * 32 + b * 8);
        cx[b] = uint4(
        uint(as_type<ushort>(OPT(u.lo.x))) | (uint(as_type<ushort>(OPT(u.lo.y))) << 16),
        uint(as_type<ushort>(OPT(u.lo.z))) | (uint(as_type<ushort>(OPT(u.lo.w))) << 16),
        uint(as_type<ushort>(OPT(u.hi.x))) | (uint(as_type<ushort>(OPT(u.hi.y))) << 16),
        uint(as_type<ushort>(OPT(u.hi.z))) | (uint(as_type<ushort>(OPT(u.hi.w))) << 16));
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int b = 0; b < 4; b++) {
        const uint ww = j == 0 ? cw[b].x : j == 1 ? cw[b].y : j == 2 ? cw[b].z : cw[b].w;
        const uint xw = j == 0 ? cx[b].x : j == 1 ? cx[b].y : j == 2 ? cx[b].z : cx[b].w;
        const float2 wv = ink2_unpack_pair16<WT>(ww), xv = ink2_unpack_pair16<OPT>(xw);
        if constexpr (metal::is_same_v<WT, OPT>) { a = fma(wv.x, xv.x, a); a = fma(wv.y, xv.y, a); }
        else { a = fma(float(OPT(wv.x)), xv.x, a); a = fma(float(OPT(wv.y)), xv.y, a); }
        }
        }
        }
        return a;
        } else {
        return ink2_row_chain_x<WT, 0, K, SK, OPT>(xl, wrow, nullptr, ks);
        }
        }
        """

    /// One-row segmented products whose input is computed on load (same
    /// values as the kernels that would have produced it): XMODE 1, a gate
    /// tail's output `T(nw * (vals * scale))` with the scale from its 32
    /// simdgroup totals (input index = gate plane); XMODE 2, the output gate
    /// `T(att * sigmoid(gate))` with the gate at column GO of `prod`. SK lanes
    /// per output, chains added in order. Each threadgroup computes its input
    /// values once into threadgroup memory (in T: the values are T-rounded, so
    /// the chains read the same values; XPAD elements of padding after every
    /// 32 spread the lanes' reads over the banks); a threadgroup whose outputs
    /// read more than one gate plane computes them per lane on load.
    static var transformedGemvSource: String {
        return """
            const int g0 = int(thread_position_in_grid.x), tid = int(thread_position_in_threadgroup.x);
            const int lane = int(thread_index_in_simdgroup), sub = g0 % SK, gid = g0 / SK;
            const bool valid = gid < NTOT;
            int col = valid ? gid : 0, seg = 0;
            const int sizes[8] = {N0, N1, N2, N3, N4, N5, N6, N7}, sources[8] = {X0, X1, X2, X3, X4, X5, X6, X7};
            while (seg < NSEG - 1 && col >= sizes[seg]) { col -= sizes[seg]; seg++; }
            const device WT* wsel = seg == 0 ? w0 : seg == 1 ? w1 : seg == 2 ? w2 : seg == 3 ? w3
                : seg == 4 ? w4 : seg == 5 ? w5 : seg == 6 ? w6 : w7;
            int tgPlane = 0;
            if constexpr (XMODE == 1) {
                const int first = int(threadgroup_position_in_grid.x) * (TG / SK);
                const int last = min(first + TG / SK, NTOT) - 1;
                int lo = -1, start = 0; bool mixed = false;
                for (int s = 0; s < NSEG; s++) {
                    const int end = start + sizes[s];
                    if (first < end && last >= start) { if (lo < 0) lo = sources[s]; else if (sources[s] != lo) mixed = true; }
                    start = end;
                }
                tgPlane = mixed ? -1 : lo;
            }
            const int plane = XMODE == 1 ? (tgPlane >= 0 ? tgPlane : sources[seg]) : 0;
            const device NWT* nw = plane == 0 ? nw0 : plane == 1 ? nw1 : nw2;
            float scale = 0.0f;
            if constexpr (XMODE == 1) {
                if (tgPlane < 0 || lane == 0) {
                    float t = 0.0f;
                    for (int s = 0; s < 32; s++) t += parts[plane * 32 + s];
                    scale = metal::precise::rsqrt(t / float(K) + prm[0]);
                }
                if (tgPlane >= 0) scale = simd_broadcast(scale, 0);
            }
            constexpr int KP = K / 32 * (32 + XPAD);
            alignas(16) threadgroup uint4 xs4[STAGE ? (KP * sizeof(T) + 15) / 16 : 1];
            threadgroup T* xs = (threadgroup T*)xs4;
            float v = 0.0f;
            if constexpr (STAGE) {
                if (XMODE == 2 || tgPlane >= 0) {
                    for (int e = tid * 8; e < K; e += TG * 8) {
                        ink2_v8 u;
                        if constexpr (XMODE == 1) u = ink2_xl_tail<T, NWT>{vals + size_t(plane) * K, nw, scale}.load8(e);
                        else u = ink2_xl_gate<T>{att, prod + GO}.load8(e);
                        threadgroup T* p = xs + e + (e / 32) * XPAD;
                        p[0] = static_cast<T>(u.lo.x); p[1] = static_cast<T>(u.lo.y); p[2] = static_cast<T>(u.lo.z); p[3] = static_cast<T>(u.lo.w);
                        p[4] = static_cast<T>(u.hi.x); p[5] = static_cast<T>(u.hi.y); p[6] = static_cast<T>(u.hi.z); p[7] = static_cast<T>(u.hi.w);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    v = ink2_row_chain_staged<T, WT, K, SK, OPT, XPAD>(xs, wsel + size_t(col) * K, sub);
                    // tgPlane is the same for the whole threadgroup, so every thread is here.
                    threadgroup_clear(tid, TG, xs4);
                } else if constexpr (XMODE == 1) {
                    v = ink2_row_chain_x_compact<WT, K, SK, OPT>(
                        ink2_xl_tail<T, NWT>{vals + size_t(plane) * K, nw, scale}, wsel + size_t(col) * K, sub);
                }
            } else if constexpr (XMODE == 1) {
                v = ink2_row_chain_x_compact<WT, K, SK, OPT>(
                    ink2_xl_tail<T, NWT>{vals + size_t(plane) * K, nw, scale}, wsel + size_t(col) * K, sub);
            } else {
                v = ink2_row_chain_x<WT, 0, K, SK, OPT>(ink2_xl_gate<T>{att, prod + GO}, wsel + size_t(col) * K, nullptr, sub);
            }
            float total = v;
            for (int i = 1; i < SK; i++) total += simd_shuffle_down(v, ushort(i));
            if (valid && sub == 0) out[gid] = static_cast<OT>(total);
            """
    }

    private static let transformedGemvKernel = MLXFast.metalKernel(
        name: "inkling2_segmented_xgemv",
        inputNames: [
            "vals", "parts", "nw0", "nw1", "nw2", "att", "prod", "w0", "w1", "w2", "w3", "w4",
            "w5", "w6", "w7", "prm",
        ],
        outputNames: ["out"],
        source: transformedGemvSource,
        header: rowHeader + stagedLoaderHeader + """

            template <typename T, typename NWT>
            struct ink2_xl_tail {
                const device float* vals;
                const device NWT* nw;
                float scale;
                inline ink2_v8 load8(int k0) const {
                    const ink2_v8 v = ink2_load8<float>(vals + k0);
                    const ink2_v8 w = ink2_load8<NWT>(nw + k0);
                    ink2_v8 r;
                    r.lo = float4(
                        float(static_cast<T>(w.lo.x * (v.lo.x * scale))),
                        float(static_cast<T>(w.lo.y * (v.lo.y * scale))),
                        float(static_cast<T>(w.lo.z * (v.lo.z * scale))),
                        float(static_cast<T>(w.lo.w * (v.lo.w * scale))));
                    r.hi = float4(
                        float(static_cast<T>(w.hi.x * (v.hi.x * scale))),
                        float(static_cast<T>(w.hi.y * (v.hi.y * scale))),
                        float(static_cast<T>(w.hi.z * (v.hi.z * scale))),
                        float(static_cast<T>(w.hi.w * (v.hi.w * scale))));
                    return r;
                }
            };

            template <typename T>
            struct ink2_xl_gate {
                const device T* att;
                const device T* gate;
                inline ink2_v8 load8(int k0) const {
                    const ink2_v8 a = ink2_load8<T>(att + k0);
                    const ink2_v8 g = ink2_load8<T>(gate + k0);
                    ink2_v8 r;
                    r.lo = float4(
                        float(static_cast<T>(a.lo.x * ink2_sigmoid(g.lo.x))),
                        float(static_cast<T>(a.lo.y * ink2_sigmoid(g.lo.y))),
                        float(static_cast<T>(a.lo.z * ink2_sigmoid(g.lo.z))),
                        float(static_cast<T>(a.lo.w * ink2_sigmoid(g.lo.w))));
                    r.hi = float4(
                        float(static_cast<T>(a.hi.x * ink2_sigmoid(g.hi.x))),
                        float(static_cast<T>(a.hi.y * ink2_sigmoid(g.hi.y))),
                        float(static_cast<T>(a.hi.z * ink2_sigmoid(g.hi.z))),
                        float(static_cast<T>(a.hi.w * ink2_sigmoid(g.hi.w))));
                    return r;
                }
            };
            """)

    /// One-row segmented GEMVs with at most this many threads (router logits,
    /// message-gate down) launch `smallGemvThreadgroup`-thread threadgroups
    /// (`DARKBLOOM_INKLING2_SMALL_TG`: 32, 64, 128 or 256; default 32).
    static let smallGemvThreads = 8192
    static let smallGemvThreadgroup: Int = {
        let v = Inkling2Env.int("DARKBLOOM_INKLING2_SMALL_TG", default: 32)
        return [32, 64, 128, 256].contains(v) ? v : 32
    }()

    /// Threads per threadgroup of the post-MLP kernel (one thread per element;
    /// `DARKBLOOM_INKLING2_POST_TG`: 32, 64, 128 or 256; default 64).
    static let postMLPThreadgroup: Int = {
        let v = Inkling2Env.int("DARKBLOOM_INKLING2_POST_TG", default: 64)
        return [32, 64, 128, 256].contains(v) ? v : 64
    }()

    /// `DARKBLOOM_INKLING2_ROUTER_XLOAD=1`: one-row router logits after a
    /// message gate take the gate tail's output on load (off by default
    /// until measured).
    static let routerTailOnLoad = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_ROUTER_XLOAD", default: false)

    /// Threadgroup size of small transformed GEMVs (`DARKBLOOM_INKLING2_SMALL_XTG`:
    /// 64, 128 or 256; default 256).
    static let smallTransformedThreadgroup: Int = {
        let v = Inkling2Env.int("DARKBLOOM_INKLING2_SMALL_XTG", default: 256)
        return [64, 128, 256].contains(v) ? v : 256
    }()
    /// Threadgroup size of transformed GEMVs with fewer than
    /// `transformedMinimumGroups` 256-thread groups (`DARKBLOOM_INKLING2_XTG`:
    /// 64, 128 or 256; default 256 until measured; each group stages K values).
    static let transformedThreadgroup: Int = {
        let v = Inkling2Env.int("DARKBLOOM_INKLING2_XTG", default: 256)
        return [64, 128, 256].contains(v) ? v : 256
    }()
    static let transformedMinimumGroups = 160

    /// Padding (elements after every 32) of the staged inputs of
    /// `transformedGemvKernel`: `DARKBLOOM_INKLING2_XPAD` (0 or 8, default 8).
    static let stagedInputPadding: Int =
        Inkling2Env.int("DARKBLOOM_INKLING2_XPAD") == 0 ? 0 : 8
    /// `DARKBLOOM_INKLING2_XSTAGE=0` computes the inputs per lane on load
    /// instead (the same values).
    static let stagedInputs: Bool = Inkling2Env.bool("DARKBLOOM_INKLING2_XSTAGE", default: true)

    enum TransformedInput {
        case gateTails(vals: MLXArray, parts: MLXArray, norms: [MLXArray], eps: Float)
        case outputGate(attended: MLXArray, products: MLXArray, offset: Int)
    }

    struct PreparedSegments {
        let segments: [Segment]
        let weightsPadded: [MLXArray]
        let weightType: DType
        let k, total, tiles, sk, sizesHash, inputCode: Int
        let sizes: [Int]

        init?(_ segments: [Segment], k: Int, dtype: DType) {
            guard let wt = segments.first?.weight.dtype, Inkling2Kernels.supportsActivation(dtype),
                Inkling2Kernels.supportsActivation(wt), k % 32 == 0, k >= 32, !segments.isEmpty,
                segments.count <= 8,
                segments.allSatisfy({
                    $0.weight.ndim == 2 && $0.weight.dim(1) == k && $0.weight.dtype == wt
                        && $0.weight.dim(0) > 0
                })
            else { return nil }
            self.segments = segments
            self.weightType = wt
            self.k = k
            let sz = segments.map { $0.weight.dim(0) }
            self.sizes = sz
            self.total = sz.reduce(0, +)
            self.tiles = sz.reduce(0) { $0 + ($1 + 7) / 8 }
            self.sk = Inkling2Kernels.segmentedSplitK(k, outputs: total)
            self.sizesHash = sz.enumerated().reduce(0) { $0 &* 131 &+ $1.element &* 7 &+ $1.offset }
            self.inputCode = segments.reduce(0) { $0 * 4 + $1.input }
            let dw = Inkling2Kernels.layerConstants.dummy(wt)
            self.weightsPadded = (0 ..< 8).map { $0 < segments.count ? segments[$0].weight : dw }
        }
        func appendTemplate(to t: inout [(String, any KernelTemplateArg)]) {
            for i in 0 ..< 8 {
                t.append(("N\(i)", i < sizes.count ? sizes[i] : 8))
                t.append(("X\(i)", i < segments.count ? segments[i].input : 0))
            }
        }
    }

    static func transformedProduct(
        _ input: TransformedInput, _ segments: [Segment], k: Int, dtype: DType, outType: DType
    ) -> MLXArray? {
        if let coded = Inkling2BytesProjection.transformedProduct(
            input, segments, k: k, dtype: dtype, outType: outType)
        {
            return coded
        }
        return PreparedSegments(segments, k: k, dtype: dtype).flatMap {
            transformedProduct(input, prepared: $0, dtype: dtype, outType: outType, tryCoded: false)
        }
    }

    static func transformedProduct(
        _ input: TransformedInput, prepared spec: PreparedSegments, dtype: DType, outType: DType,
        epsParams: MLXArray? = nil, launchCache: LocalLaunchCache? = nil, tryCoded: Bool = true
    ) -> MLXArray? {
        if tryCoded,
            let coded = Inkling2BytesProjection.transformedProduct(
                input, spec.segments, k: spec.k, dtype: dtype, outType: outType)
        {
            return coded
        }
        // The caller then scales the tails first and takes the bank's tiles.
        if tryCoded, case .gateTails = input,
            Inkling2BytesProjection.hasTilesOnly(spec.segments.map(\.weight))
        {
            return nil
        }
        let (wt, k, total, sk) = (spec.weightType, spec.k, spec.total, spec.sk)
        let opt = operandType(x: dtype, weight: wt, dense: true)
        guard gemvSite("seg"), opt != .float32, 32 % sk == 0 else { return nil }
        let dummyF = layerConstants.dummy(.float32)
        let dummyT = layerConstants.dummy(dtype)
        let mode: Int
        let go: Int
        let normType: DType
        let eps: Float
        var args: [MLXArray]
        switch input {
        case .gateTails(let vals, let parts, let norms, let e):
            guard vals.dim(1) == 1, vals.dim(2) == k, parts.dim(1) == 1 else { return nil }
            mode = 1
            normType = norms[0].dtype
            go = 0
            eps = e
            let ln = norms.count - 1
            args = [vals, parts, norms[0], norms[min(1, ln)], norms[min(2, ln)], dummyT, dummyT]
        case .outputGate(let attended, let products, let offset):
            guard attended.dim(0) == 1, attended.dim(1) == k, products.dim(0) == 1,
                offset + k <= products.dim(1), offset % 8 == 0
            else { return nil }
            mode = 2
            normType = dtype
            go = offset
            eps = 0
            args = [dummyF, dummyF, dummyT, dummyT, dummyT, attended, products]
        }
        args.reserveCapacity(16)
        args.append(contentsOf: spec.weightsPadded)
        args.append(epsParams ?? layerConstants.param(eps))
        let xpad = stagedInputPadding
        let stage =
            stagedInputs
            && transformedStageThreadgroupBytes(k: k, itemSize: dtype.size, xpad: xpad)
                <= Inkling2DecodeSwitches.nonNAXThreadgroupLimit
        let tg =
            total * sk <= smallGemvThreads
            ? smallTransformedThreadgroup
            : total * sk < 256 * transformedMinimumGroups ? transformedThreadgroup : 256
        var key = LaunchKey(kernel: 44, dtype: dtype, weightType: wt, a: k, b: total, c: mode)
        key.d = spec.sizesHash
        key.e = spec.inputCode &* 31 &+ go
        key.f = (outType == .float32 ? 1 : 0) + (normType == .float32 ? 2 : 0) + (stage ? 4 : 0)
        return (launchCache ?? LocalLaunchCache.current).launch(key) {
            var t: [(String, any KernelTemplateArg)] = [
                ("T", dtype), ("WT", wt), ("OT", outType), ("NWT", normType), ("K", k), ("SK", sk),
                ("NSEG", spec.segments.count), ("NTOT", total), ("OPT", opt), ("XMODE", mode),
                ("GO", go), ("TG", tg), ("XPAD", xpad), ("STAGE", stage),
            ]
            spec.appendTemplate(to: &t)
            return transformedGemvKernel.prepare(
                template: t, grid: ((total * sk + tg - 1) / tg * tg, 1, 1), threadGroup: (tg, 1, 1),
                outputShapes: [[1, total]], outputDTypes: [outType])
        }(args)[0]
    }

    struct Segment {
        let input: Int
        let weight: MLXArray
    }

    static func segmentedProduct(_ inputs: [MLXArray], _ segments: [Segment], outType: DType)
        -> MLXArray?
    {
        if let coded = Inkling2BytesProjection.segmentedProduct(inputs, segments, outType: outType)
        {
            return coded
        }
        guard let x0 = inputs.first, x0.ndim == 2, !segments.isEmpty, segments.count <= 8,
            inputs.count <= 3,
            supportsActivation(x0.dtype), x0.dim(0) > 0,
            inputs.allSatisfy({ $0.shape == x0.shape && $0.dtype == x0.dtype }),
            segments.allSatisfy({ $0.input < inputs.count }),
            let spec = PreparedSegments(segments, k: x0.dim(1), dtype: x0.dtype)
        else { return nil }
        return segmentedProduct(
            inputs, prepared: spec, dtype: x0.dtype, rows: x0.dim(0), outType: outType,
            tryCoded: false)
    }

    static func segmentedProduct(
        _ inputs: [MLXArray], prepared spec: PreparedSegments, dtype: DType, rows: Int,
        outType: DType, launchCache: LocalLaunchCache? = nil, tryCoded: Bool = true,
        projectionPairs: MLXArray? = nil, slcDep: MLXArray? = nil
    ) -> MLXArray {
        if tryCoded,
            let coded = Inkling2BytesProjection.segmentedProduct(
                inputs, spec.segments, outType: outType, projectionPairs: projectionPairs,
                slcDep: slcDep)
        {
            return coded
        }
        let (wt, k, total, sk) = (spec.weightType, spec.k, spec.total, spec.sk)
        let opt = operandType(x: dtype, weight: wt, dense: true)
        let lc = launchCache ?? LocalLaunchCache.current
        let x0 = inputs[0]
        var args = [x0, inputs.count > 1 ? inputs[1] : x0, inputs.count > 2 ? inputs[2] : x0]
        args.reserveCapacity(11)
        args.append(contentsOf: spec.weightsPadded)
        let split =
            gemvSplitCovers(rows: rows, outputs: total, inputs: k, operand: opt)
            || (gemvSite("seg") && gemvCovers(rows: rows, outputs: total, inputs: k, operand: opt)
                && 32 % sk == 0)
        if split {
            var key = LaunchKey(kernel: 21, dtype: dtype, weightType: wt, a: k, b: rows, c: total)
            key.d = spec.sizesHash
            key.e = spec.inputCode
            key.f = (outType == .float32 ? 1 : 0) + (opt == .bfloat16 ? 2 : 4) + 8
            return lc.launch(key) {
                var t: [(String, any KernelTemplateArg)] = [
                    ("T", dtype), ("WT", wt), ("OT", outType), ("K", k), ("SK", sk),
                    ("NSEG", spec.segments.count), ("NTOT", total), ("OPT", opt), ("SPLIT", true),
                ]
                spec.appendTemplate(to: &t)
                let threads = rows * total * sk
                let tg = threads <= smallGemvThreads ? smallGemvThreadgroup : 256
                return segmentedGemvKernel.prepare(
                    template: t, grid: ((threads + tg - 1) / tg * tg, 1, 1),
                    threadGroup: (tg, 1, 1),
                    outputShapes: [[rows, total]], outputDTypes: [outType])
            }(args)[0]
        }
        let groups = (rows + 63) / 64
        let pf = prefetch(threadgroups: spec.tiles * groups)
        var key = LaunchKey(kernel: 20, dtype: dtype, weightType: wt, a: k, b: rows, c: total)
        key.d = spec.sizesHash
        key.e = spec.inputCode
        key.f =
            (outType == .float32 ? 1 : 0) + (opt == .float32 ? 0 : opt == .bfloat16 ? 2 : 4) + pf
            * 8
        return lc.launch(key) {
            var t: [(String, any KernelTemplateArg)] = [
                ("T", dtype), ("WT", wt), ("OT", outType), ("K", k), ("SK", sk),
                ("NSEG", spec.segments.count), ("NTOT", total), ("OPT", opt), ("PF", pf),
                ("MAXRB", maxRB(rows)),
            ]
            spec.appendTemplate(to: &t)
            return segmentedKernel.prepare(
                template: t, grid: (spec.tiles * groups * 32 * sk, 1, 1),
                threadGroup: (32 * sk, 1, 1),
                outputShapes: [[rows, total]], outputDTypes: [outType])
        }(args)[0]
    }
}

// MARK: Row kernels

extension Inkling2Kernels {
    /// The partial state of a mix: given (`p`), or (PRE) the post-attention
    /// convolution of `a` over its carried state `ap` plus `hid` unless the
    /// layer is a block boundary (written to `res`, next state to `an`).
    private static let mixPartial = """
        constexpr int NT = 1024;
        constexpr int NSGP = NT / 32;
        constexpr int EPT = (H + NT - 1) / NT;
        constexpr int RED_OFF = (S > 6 ? S : 6) * (NSGP + 1);
        alignas(16) threadgroup float red[RED_OFF + (NQ > 0 ? NQ : 1) * S * (NSGP + 1)];
        const int tid = int(thread_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int sgi = int(simdgroup_index_in_threadgroup);
        const int r = int(threadgroup_position_in_grid.x);
        const int rowsTotal = int(threadgroups_per_grid.x);
        // The whole threadgroup returns here, before it uses threadgroup memory.
        if (r >= min(rowsTotal, max(1, liveRows[0]))) {
            return;
        }
        const float eps = prm[0];
        const float rinv = 1.0f / float(H);
        float st[S][EPT];
        """

    /// The end of a kernel built on `mixPartial` with no other threadgroup array.
    private static let mixPartialClear = """

        threadgroup_clear(uint(tid), uint(NT), red);
        """

    /// The live-row exit of `mixPartial`; the hoisted variants move it after their first loads.
    private static let mixPartialExit =
        "// The whole threadgroup returns here, before it uses threadgroup memory.\nif (r >= min(rowsTotal, max(1, liveRows[0]))) {\n    return;\n}\n"

    private static let mixPartialGiven = """
        for (int i = 0; i < EPT; i++) {
            const int e = tid + NT * i;
            st[S - 1][i] = e < H ? float(p[size_t(r) * H + e]) : 0.0f;
        }
        """

    private static let mixPartialConvolved = """
        {
            // Tokens per row: compile-time 1 for decode rows (LC = 1), else a
            // runtime value (one library for every verify-window size).
            const int L = LC > 0 ? LC : int(lp[0]);
            const int b = LC == 1 ? r : r / L;
            const int t = LC == 1 ? 0 : r % L;
            const bool sib = (LC != 1 && (L == 3 || L == 4) && lp[1] != 0.0f);
            const int te = (sib && t == L - 1) ? min(int(lp[1]), L - 2) : t;
            const float norm = 1.0f / metal::precise::sqrt(float(KS + 1));
            const int64_t aps0 = ap_strides[0], aps1 = ap_strides[1], aps2 = ap_strides[2];
            const size_t rH = size_t(r) * H;
            const device T* aNow = a + rH;
            const device T* hidR = hid + rH;
            const bool u1 = (LC != 1 && te >= 1), u2 = (LC != 1 && te >= 2), u3 = (LC != 1 && te >= 3);
            const device T* s0 = u3 ? (a + size_t(b * L + te - 3) * H) : (ap + b * aps0 + te * aps1);
            const device T* s1 = u2 ? (a + size_t(b * L + te - 2) * H) : (ap + b * aps0 + (te + 1) * aps1);
            const device T* s2 = u1 ? (a + size_t(b * L + te - 1) * H) : (ap + b * aps0 + (te + 2) * aps1);
            const int64_t st0 = u3 ? 1 : aps2, st1 = u2 ? 1 : aps2, st2 = u1 ? 1 : aps2;
            const device float4* cw4 = (const device float4*)cw;
            #pragma unroll
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                if (e >= H) {
                    st[S - 1][i] = 0.0f;
                    continue;
                }
                T h1 = T(0), h2 = T(0), h3 = T(0);
                T hist[KS == 4 ? 1 : KS];
                float acc = 0.0f;
                float now = 0.0f;
                if constexpr (KS == 4) {
                    const float4 c4 = cw4[e];
                    const T h0 = s0[e * st0];
                    h1 = s1[e * st1];
                    h2 = s2[e * st2];
                    h3 = aNow[e];
                    acc = fma(float(h0), c4.x, 0.0f);
                    acc = fma(float(h1), c4.y, acc);
                    acc = fma(float(h2), c4.z, acc);
                    now = float(h3);
                    acc = fma(now, c4.w, acc);
                } else {
                    for (int j = 0; j < KS; j++) {
                        const int src = (j == KS - 1) ? t : (te - (KS - 1) + j);
                        const T hv = src >= 0 ? a[size_t(b * L + src) * H + e]
                            : ap[b * aps0 + (KS - 1 + src) * aps1 + e * aps2];
                        hist[j] = hv;
                        const float xv = float(hv);
                        acc = fma(xv, cw[size_t(e) * KS + j], acc);
                        now = xv;
                    }
                }
                float y = (acc + now) * norm;
                if (RR) {
                    y = float(static_cast<T>(y));
                }
                const float v = BOUNDARY ? y : float(hidR[e]) + y;
                st[S - 1][i] = v;
                res[size_t(r) * H + e] = v;
                if (CAP || t == L - 1) {
                    const size_t base = size_t(CAP ? r : b) * (KS - 1);
                    if constexpr (KS == 4) {
                        an[(base + 0) * H + e] = h1;
                        an[(base + 1) * H + e] = h2;
                        an[(base + 2) * H + e] = h3;
                    } else {
                        for (int j = 0; j < KS - 1; j++) {
                            an[(base + j) * H + e] = hist[j + 1];
                        }
                    }
                }
            }
        }
        """

    /// The attention residual over the S states (blocks then the partial):
    /// unweighted RMS norm per state, scores with the NQ learned queries
    /// times H^-1/2, softmax over states, weighted sum. NQ 0: the partial.
    private static let mixBody = """
        const size_t mixRowH = size_t(r) * H;
        #pragma unroll
        for (int s = 0; s < S - 1; s++) {
            const device T* bs = (s == 0 ? b0 : s == 1 ? b1 : s == 2 ? b2 : s == 3 ? b3
                : s == 4 ? b4 : b5) + mixRowH;
            #pragma unroll
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                st[s][i] = e < H ? float(bs[e]) : 0.0f;
            }
        }
        constexpr int MQ = NQ > 0 ? NQ : 1;
        float mix[MQ][EPT];
        if (NQ == 0) {
            #pragma unroll
            for (int i = 0; i < EPT; i++) {
                mix[0][i] = st[S - 1][i];
            }
        } else {
            float ss[S];
            #pragma unroll
            for (int s = 0; s < S; s++) {
                float a = 0.0f;
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    a = fma(st[s][i], st[s][i], a);
                }
                ss[s] = a;
            }
            ink2_row_sums<S, NSGP, false>(ss, red, lane, sgi);
            #pragma unroll
            for (int s = 0; s < S; s++) {
                const float scale = metal::precise::rsqrt(ss[s] * rinv + 1e-6f);
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    st[s][i] *= scale;
                }
            }
            float sc[MQ * S];
            #pragma unroll
            for (int q = 0; q < MQ; q++) {
                float qv[EPT];
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    qv[i] = e < H ? qy[q * H + e] : 0.0f;
                }
                #pragma unroll
                for (int s = 0; s < S; s++) {
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < EPT; i++) {
                        d = fma(st[s][i], qv[i], d);
                    }
                    sc[q * S + s] = d;
                }
            }
            ink2_row_sums<MQ * S, NSGP, false>(sc, red + RED_OFF, lane, sgi);
            const float qscale = metal::precise::rsqrt(float(H));
            #pragma unroll
            for (int q = 0; q < MQ; q++) {
                float mx = -INFINITY;
                #pragma unroll
                for (int s = 0; s < S; s++) {
                    sc[q * S + s] *= qscale;
                    mx = max(mx, sc[q * S + s]);
                }
                float total = 0.0f;
                #pragma unroll
                for (int s = 0; s < S; s++) {
                    sc[q * S + s] = metal::precise::exp(sc[q * S + s] - mx);
                    total += sc[q * S + s];
                }
                float ws[S];
                #pragma unroll
                for (int s = 0; s < S; s++) {
                    ws[s] = sc[q * S + s] / total;
                }
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    float v = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < S; s++) {
                        v = fma(ws[s], st[s][i], v);
                    }
                    mix[q][i] = v;
                }
            }
        }
        """

    /// `DARKBLOOM_INKLING2_MIX_ONCE` (default 1; 0 = record): in the generic mix
    /// (`inkling2_layer_mix_*`, `inkling2_loop_messages`) the per-state RMS scales, the softmax
    /// over states and the output norm scales are computed once per threadgroup, one lane per
    /// value in parallel (the lanes that already finish each sum before the barrier), instead of
    /// identically by all 32 simdgroups after it. The record's mix-down and mix-router paths
    /// already do exactly this. Same expressions on the same values: same bits.
    static let mixOnceEnabled = Inkling2Env.bool("DARKBLOOM_INKLING2_MIX_ONCE", default: true)

    private static let mixBodyOnce: String = {
        var s = replacingOnce(
            mixBody,
            """
                ink2_row_sums<S, NSGP, false>(ss, red, lane, sgi);
                #pragma unroll
                for (int s = 0; s < S; s++) {
                    const float scale = metal::precise::rsqrt(ss[s] * rinv + 1e-6f);
            """,
            """
                ink2_row_rsqrt<S, NSGP>(ss, red, lane, sgi, rinv, 1e-6f);
                #pragma unroll
                for (int s = 0; s < S; s++) {
                    const float scale = ss[s];
            """)
        s = replacingOnce(
            s,
            """
                ink2_row_sums<MQ * S, NSGP, false>(sc, red + RED_OFF, lane, sgi);
                const float qscale = metal::precise::rsqrt(float(H));
                #pragma unroll
                for (int q = 0; q < MQ; q++) {
                    float mx = -INFINITY;
                    #pragma unroll
                    for (int s = 0; s < S; s++) {
                        sc[q * S + s] *= qscale;
                        mx = max(mx, sc[q * S + s]);
                    }
                    float total = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < S; s++) {
                        sc[q * S + s] = metal::precise::exp(sc[q * S + s] - mx);
                        total += sc[q * S + s];
                    }
                    float ws[S];
                    #pragma unroll
                    for (int s = 0; s < S; s++) {
                        ws[s] = sc[q * S + s] / total;
                    }
            """,
            """
                // The finishing lanes of simdgroup 0 (one per (q, s), MQ * S <= 24) take the scores,
                // the max, the exps, the in-order total and the weights; all threads read the weights.
                static_assert(MQ * S <= 32, "mix once: one lane per score");
                {
                    threadgroup float* rr = red + RED_OFF;
                    #pragma unroll
                    for (int k = 0; k < MQ * S; k++) {
                        sc[k] = ink2_simd_total(sc[k]);
                    }
                    if (lane == 0) {
                        #pragma unroll
                        for (int k = 0; k < MQ * S; k++) {
                            rr[k * NSGP + sgi] = sc[k];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < MQ * S) {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < NSGP; s++) {
                            t += rr[tid * NSGP + s];
                        }
                        const float qscale = metal::precise::rsqrt(float(H));
                        const int q0 = (tid / S) * S;
                        t *= qscale;
                        float mx = -INFINITY;
                        #pragma unroll
                        for (int s = 0; s < S; s++) {
                            mx = max(mx, simd_shuffle(t, ushort(q0 + s)));
                        }
                        const float ex = metal::precise::exp(t - mx);
                        float total = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < S; s++) {
                            total += simd_shuffle(ex, ushort(q0 + s));
                        }
                        rr[MQ * S * NSGP + tid] = ex / total;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                #pragma unroll
                for (int q = 0; q < MQ; q++) {
                    float ws[S];
                    #pragma unroll
                    for (int s = 0; s < S; s++) {
                        ws[s] = red[RED_OFF + MQ * S * NSGP + q * S + s];
                    }
            """)
        return s
    }()

    private static let mixNormsOnce: String = {
        var s = replacingOnce(
            mixNorms,
            """
            ink2_row_sums<NN, NSGP, false>(nss, red, lane, sgi);
            """,
            """
            ink2_row_rsqrt<NN, NSGP>(nss, red, lane, sgi, rinv, eps);
            """)
        s = replacingOnce(
            s, "const float scale = metal::precise::rsqrt(nss[n] * rinv + eps);",
            "const float scale = nss[n];")
        return s
    }()

    /// NN weighted RMS norms (weights nw0..2) of the mix outputs, in T.
    private static let mixNorms = """
        float nss[NN];
        for (int n = 0; n < NN; n++) {
            const int q = NQ == 3 ? n : 0;
            nss[n] = 0.0f;
            for (int i = 0; i < EPT; i++) {
                nss[n] = fma(mix[q][i], mix[q][i], nss[n]);
            }
        }
        ink2_row_sums<NN, NSGP, false>(nss, red, lane, sgi);
        for (int n = 0; n < NN; n++) {
            const int q = NQ == 3 ? n : 0;
            const device NWT* nw = n == 0 ? nw0 : n == 1 ? nw1 : nw2;
            const float scale = metal::precise::rsqrt(nss[n] * rinv + eps);
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                if (e < H) {
                    out[(size_t(n) * rowsTotal + r) * H + e] =
                        static_cast<T>(float(nw[e]) * (mix[q][i] * scale));
                }
            }
        }
        """

    /// Message-gate inputs of NN gates: [norm(h), norm(m)] (FP32, unweighted
    /// RMS norms, eps 1e-6) with h the gate's mix output and m message
    /// MSG0 + g; h also kept for the gate tail.
    private static let mixGatePrep = """
        float mvs[NN][EPT];
        float gss[2 * NN];
        for (int g = 0; g < NN; g++) {
            const int q = NQ == 3 ? g : 0;
            gss[2 * g] = 0.0f;
            gss[2 * g + 1] = 0.0f;
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                mvs[g][i] = e < H ? float(m[r * m_strides[0] + (MSG0 + g) * m_strides[1] + e * m_strides[2]]) : 0.0f;
                gss[2 * g] = fma(mix[q][i], mix[q][i], gss[2 * g]);
                gss[2 * g + 1] = fma(mvs[g][i], mvs[g][i], gss[2 * g + 1]);
            }
        }
        ink2_row_sums<2 * NN, NSGP, false>(gss, red, lane, sgi);
        for (int g = 0; g < NN; g++) {
            const int q = NQ == 3 ? g : 0;
            const float hs = metal::precise::rsqrt(gss[2 * g] * rinv + 1e-6f);
            const float ms = metal::precise::rsqrt(gss[2 * g + 1] * rinv + 1e-6f);
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                if (e < H) {
                    const size_t row = size_t(g) * rowsTotal + r;
                    pre[row * 2 * H + e] = static_cast<PO>(mix[q][i] * hs);
                    pre[row * 2 * H + H + e] = static_cast<PO>(mvs[g][i] * ms);
                    hg[row * H + e] = mix[q][i];
                }
            }
        }
        """

    /// Loop messages of every loop layer of a pass in one launch: for row r
    /// and layer `l` (grid y), the attention residual of the layer's NQ (4)
    /// learned queries over the previous pass's S states (blocks then the
    /// partial): unweighted RMS norms (eps 1e-6), scores times H^-1/2,
    /// softmax over states, weighted sums; FP32 `[layers, rows, NQ, H]`.
    private static let loopMessagesKernel = MLXFast.metalKernel(
        name: "inkling2_loop_messages",
        inputNames: ["p", "b0", "b1", "b2", "b3", "b4", "b5", "qall", "prm", "liveRows"],
        outputNames: ["out"],
        source: loopMessagesSource,
        header: rowHeader)

    static var loopMessagesSource: String {
        return mixPartial + mixPartialGiven + """
            const int layer = int(threadgroup_position_in_grid.y);
            const device float* qy = qall + size_t(layer) * NQ * H;
            """ + (mixOnceEnabled ? mixBodyOnce : mixBody) + """
                for (int q = 0; q < NQ; q++) {
                    for (int i = 0; i < EPT; i++) {
                        const int e = tid + NT * i;
                        if (e < H) {
                            out[((size_t(layer) * rowsTotal + r) * NQ + q) * H + e] = mix[q][i];
                        }
                    }
                }
                """ + mixPartialClear
    }

    /// `SK_HOIST & 64` Wave-2 `loop_messages`: hoists `qall`, `p`, and `b0..b5` before `liveRows[0]`
    /// and the first state RMS reduction (same reduction order, same arithmetic, 0-ULP).
    private static let loopMessagesHoistKernel = MLXFast.metalKernel(
        name: "inkling2_loop_messages_h",
        inputNames: ["p", "b0", "b1", "b2", "b3", "b4", "b5", "qall", "prm", "liveRows"],
        outputNames: ["out"],
        source: loopMessagesHoistSource,
        header: rowHeader)

    static var loopMessagesHoistSource: String {
        let head = replacingOnce(
            mixPartial, mixPartialExit, "")
        var body = replacingOnce(
            mixOnceEnabled ? mixBodyOnce : mixBody, "qv[i] = e < H ? qy[q * H + e] : 0.0f;",
            "qv[i] = qvh[q][i];")
        body = replacingOnce(
            body, "constexpr int MQ = NQ > 0 ? NQ : 1;",
            "// The whole threadgroup returns here, before it uses threadgroup memory.\nif (r >= min(rowsTotal, max(1, liveRows[0]))) return;\nconstexpr int MQ = NQ > 0 ? NQ : 1;"
        )
        return head + mixPartialGiven + """
            const int layer = int(threadgroup_position_in_grid.y);
            const device float* qy = qall + size_t(layer) * NQ * H;
            constexpr int MQH = NQ > 0 ? NQ : 1;
            float qvh[MQH][EPT];
            #pragma unroll
            for (int q = 0; q < MQH; q++) {
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    qvh[q][i] = (NQ > 0 && e < H) ? qy[q * H + e] : 0.0f;
                }
            }
            """ + body + """
                for (int q = 0; q < NQ; q++) {
                    for (int i = 0; i < EPT; i++) {
                        const int e = tid + NT * i;
                        if (e < H) {
                            out[((size_t(layer) * rowsTotal + r) * NQ + q) * H + e] = mix[q][i];
                        }
                    }
                }
                """ + mixPartialClear
    }

    public static func loopMessages(queries: MLXArray, blocks: [MLXArray], partial: MLXArray)
        -> MLXArray?
    {
        loopMessagesFlat(queries: queries, blocks: blocks, partial: partial)?
            .reshaped(
                queries.dim(0), partial.dim(0), partial.dim(1), queries.dim(1), partial.dim(2))
    }

    static func loopMessagesFlat(
        queries: MLXArray, blocks: [MLXArray], partial: MLXArray,
        launchCache: LocalLaunchCache? = nil
    ) -> MLXArray? {
        guard active, fusedLayerActive, queries.ndim == 3, queries.dtype == .float32,
            partial.ndim == 3, blocks.count <= 6, supportsActivation(partial.dtype),
            blocks.allSatisfy({ $0.shape == partial.shape && $0.dtype == partial.dtype })
        else { return nil }
        let (b, l, h) = (partial.dim(0), partial.dim(1), partial.dim(2))
        let (layers, nq) = (queries.dim(0), queries.dim(1))
        guard queries.dim(2) == h, nq <= 4, l <= 16 else { return nil }
        let rows = b * l
        let s = blocks.count + 1
        let dtype = partial.dtype
        let lmHoist = (skHoist & 64) != 0 && nq > 0
        var key = LaunchKey(kernel: 43, dtype: dtype, a: h, b: rows, c: layers)
        key.d = s * 10 + nq + (lmHoist ? 1000 : 0)
        let launch = (launchCache ?? LocalLaunchCache.current).launch(key) {
            (lmHoist ? loopMessagesHoistKernel : loopMessagesKernel).prepare(
                template: [("T", dtype), ("PT", dtype), ("H", h), ("S", s), ("NQ", nq)],
                grid: (rowThreads * rows, layers, 1), threadGroup: (rowThreads, 1, 1),
                outputShapes: [[layers, rows, nq, h]], outputDTypes: [.float32])
        }
        let d = layerConstants.dummy(dtype)
        var args = [partial.reshaped(rows, h)]
        args.reserveCapacity(10)
        for i in 0 ..< 6 { args.append(i < blocks.count ? blocks[i].reshaped(rows, h) : d) }
        args.append(queries)
        args.append(layerConstants.param(1e-6))
        args.append(liveRowsScalar(allowSkip: b == 1 && l > 1))
        return launch(args)[0]
    }

    /// Packs the four activation pairs consumed by one matrix lane as contiguous words.
    /// Only the last live row fills the clamped columns. At four live rows
    /// the last store repeats the same lane's own fourth slot.
    private static let projectionPairHeader = """
        template<typename T>
        inline void ink2_store_projection_pair(device T* pairs, size_t plane, int k, int row,
                                              int live, int e, T value) {
            const uint position = (uint(e) & ~7u) + ((uint(e) & 1u) << 2) + ((uint(e) >> 1) & 3u);
            device T* base = pairs + plane * 4u * uint(k) + 2u * position;
            base[(uint(row) >> 1) * 2u * uint(k) + (uint(row) & 1u)] = value;
            if (row + 1 == live) {
                if (row == 0) base[1] = value;
                if (row < 2) base[2u * uint(k)] = value;
                base[2u * uint(k) + 1u] = value;
            }
        }
        """

    private static let pairsOnlyEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PAIRS_ONLY", default: true)

    private static func mixKernel(
        convolved: Bool, gates: Bool, projectionPairs: Bool = false, pairsOnly: Bool = false,
        hoist: Bool = false, deferLiveRows: Bool = false
    ) -> MLXFast.MLXFastKernel {
        let partialInputs = convolved ? ["a", "ap", "cw", "hid"] : ["p"]
        let outputs =
            (pairsOnly ? [] : (gates ? ["pre", "hg"] : ["out"])) + (convolved ? ["res", "an"] : [])
            + (projectionPairs ? ["packedX"] : [])
        return MLXFast.metalKernel(
            name: "inkling2_layer_mix_\(convolved ? "conv" : "given")_\(gates ? "gates" : "norms")"
                + (projectionPairs ? (pairsOnly ? "_pairsonly" : "_pairs") : "")
                + (hoist ? (deferLiveRows ? "_h2" : "_h") : ""),
            inputNames: partialInputs + [
                "b0", "b1", "b2", "b3", "b4", "b5", "qy", "nw0", "nw1", "nw2", "m", "prm",
            ] + (convolved ? ["lp", "liveRows"] : ["liveRows"]),
            outputNames: outputs,
            source: mixSource(
                convolved: convolved, gates: gates, projectionPairs: projectionPairs,
                pairsOnly: pairsOnly, hoist: hoist, deferLiveRows: deferLiveRows),
            header: rowHeader + (projectionPairs ? "\n" + projectionPairHeader : ""),
            // The post-attention mix reads its conv state (a column view of the
            // packed state) and the messages through strides; every other input
            // is a kernel output, the layer input or a stored parameter.
            ensureRowContiguous: !convolved)
    }

    static func mixSource(
        convolved: Bool, gates: Bool, projectionPairs: Bool = false, pairsOnly: Bool = false,
        hoist: Bool = false, deferLiveRows: Bool = false
    ) -> String {
        var head = mixPartial
        var body = mixOnceEnabled ? mixBodyOnce : mixBody
        var tail = gates ? mixGatePrep : (mixOnceEnabled ? mixNormsOnce : mixNorms)
        if !convolved && !gates {
            body = replacingOnce(
                body, "qy[q * H + e]",
                "qy[((SPLIT_Q ? int(threadgroup_position_in_grid.y) : 0) + q) * H + e]")
            tail = replacingOnce(
                tail, "const device NWT* nw = n == 0 ? nw0 : n == 1 ? nw1 : nw2;",
                "const int ng = SPLIT_Q ? int(threadgroup_position_in_grid.y) : n;\n            const device NWT* nw = ng == 0 ? nw0 : ng == 1 ? nw1 : nw2;"
            )
            tail = replacingOnce(
                tail, "out[(size_t(n) * rowsTotal + r) * H + e] =",
                "out[(size_t(ng) * rowsTotal + r) * H + e] =")
        }
        if projectionPairs {
            tail = replacingOnce(
                tail, "out[(size_t(ng) * rowsTotal + r) * H + e] =", "const T value =")
            let outStore =
                pairsOnly
                ? "" : "out[(size_t(ng) * rowsTotal + r) * H + e] = value;\n                "
            tail = replacingOnce(
                tail, "static_cast<T>(float(nw[e]) * (mix[q][i] * scale));",
                """
                static_cast<T>(float(nw[e]) * (mix[q][i] * scale));
                \(outStore)ink2_store_projection_pair(packedX, size_t(ng), H, r, \(deferLiveRows ? "lr" : "min(rowsTotal, max(1, liveRows[0]))"), e, value);
                """)
        }
        var pre = ""
        if hoist {
            // `SK_HOIST & 32` (given rows, norms only): queries and norm weights loaded with the
            // first loads instead of after the state reductions (same values, same arithmetic).
            precondition(!convolved && !gates)
            if deferLiveRows {
                // `SK_HOIST & 64` Wave-2: issue qvh, nwh, p, b0..b5, prm[0] before liveRows[0] stall.
                head = replacingOnce(
                    head, mixPartialExit, "")
                body = replacingOnce(
                    body, "constexpr int MQ = NQ > 0 ? NQ : 1;",
                    "const int lr = min(rowsTotal, max(1, liveRows[0]));\n// The whole threadgroup returns here, before it uses threadgroup memory.\nif (r >= lr) return;\nconstexpr int MQ = NQ > 0 ? NQ : 1;"
                )
            }
            body = replacingOnce(
                body,
                "qv[i] = e < H ? qy[((SPLIT_Q ? int(threadgroup_position_in_grid.y) : 0) + q) * H + e] : 0.0f;",
                "qv[i] = qvh[q][i];")
            tail = replacingOnce(
                tail, "static_cast<T>(float(nw[e]) * (mix[q][i] * scale));",
                "static_cast<T>(nwh[n][i] * (mix[q][i] * scale));")
            pre = """
                constexpr int MQH = NQ > 0 ? NQ : 1;
                float qvh[MQH][EPT], nwh[NN][EPT];
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    #pragma unroll
                    for (int q = 0; q < MQH; q++) {
                        qvh[q][i] = 0.0f;
                        if constexpr (NQ != 0) {
                            qvh[q][i] = e < H ? float(qy[((SPLIT_Q ? int(threadgroup_position_in_grid.y) : 0) + q) * H + e]) : 0.0f;
                        }
                    }
                    #pragma unroll
                    for (int n = 0; n < NN; n++) {
                        const int ngh = SPLIT_Q ? int(threadgroup_position_in_grid.y) : n;
                        const device NWT* nwp = ngh == 0 ? nw0 : ngh == 1 ? nw1 : nw2;
                        nwh[n][i] = e < H ? float(nwp[e]) : 0.0f;
                    }
                }

                """
        }
        return head + pre + (convolved ? mixPartialConvolved : mixPartialGiven) + body + tail
            + mixPartialClear
    }

    private static let pairedProjectionMixKernel = mixKernel(
        convolved: false, gates: false, projectionPairs: true)
    private static let pairedProjectionMixHoistKernel = mixKernel(
        convolved: false, gates: false, projectionPairs: true, hoist: true)
    private static let pairedProjectionMixHoistV2Kernel = mixKernel(
        convolved: false, gates: false, projectionPairs: true, hoist: true, deferLiveRows: true)
    private static let pairedProjectionMixOnlyKernel = mixKernel(
        convolved: false, gates: false, projectionPairs: true, pairsOnly: true)
    private static let pairedProjectionMixHoistOnlyKernel = mixKernel(
        convolved: false, gates: false, projectionPairs: true, pairsOnly: true, hoist: true)
    private static let pairedProjectionMixHoistV2OnlyKernel = mixKernel(
        convolved: false, gates: false, projectionPairs: true, pairsOnly: true, hoist: true,
        deferLiveRows: true)
    private static let givenNormsMixHoistKernel = mixKernel(
        convolved: false, gates: false, hoist: true)
    private static let givenNormsMixHoistV2Kernel = mixKernel(
        convolved: false, gates: false, hoist: true, deferLiveRows: true)

    private static let mixKernels: [[MLXFast.MLXFastKernel]] = [
        [mixKernel(convolved: false, gates: false), mixKernel(convolved: false, gates: true)],
        [mixKernel(convolved: true, gates: false), mixKernel(convolved: true, gates: true)],
    ]

    /// `s` with `old` replaced once (the kernel-source variants below).
    private static func replacingOnce(_ s: String, _ old: String, _ new: String) -> String {
        precondition(s.components(separatedBy: old).count == 2, "Inkling2 kernel source changed")
        return s.replacingOccurrences(of: old, with: new)
    }

    /// Mix + message-gate down projections in one launch for 1..8 rows
    /// (including `capture: true`): grid.y indexes the row `r`, grid.x indexes
    /// output groups of `OUTS` down-projection outputs; each threadgroup runs
    /// the row mix for `r`, keeps `gsel`'s gate input in threadgroup memory,
    /// and computes `OUTS` down outputs with `SK` lanes each (exact split-GEMV
    /// bits). Threadgroup `grid.x == 0` writes `hg` (and `res`/`an`).
    private static func mixDownKernel(
        convolved: Bool, hoist: Bool = false, deferLiveRows: Bool = false
    ) -> MLXFast.MLXFastKernel {
        let partialInputs = convolved ? ["a", "ap", "cw", "hid"] : ["p"]
        let outputs = ["hg", "dn"] + (convolved ? ["res", "an"] : [])
        let mmaHelper = """

            template <typename T>
            inline void ink2_md_mma_1pair(thread simdgroup_float8x8& acc, uint p, T u) {
                if constexpr (sizeof(T) == 2) {
                    const vec<T, 2> q = as_type<vec<T, 2>>(p);
                    simdgroup_matrix<T, 8, 8> A, B;
                    A.thread_elements()[0] = q.x;
                    A.thread_elements()[1] = q.y;
                    B.thread_elements()[0] = u;
                    B.thread_elements()[1] = u;
                    simdgroup_multiply_accumulate(acc, A, B, acc);
                }
            }

            template <typename T>
            inline void ink2_md_mma_4pairs(thread simdgroup_float8x8& acc, uint4 cur, ushort4 xu) {
                if constexpr (sizeof(T) == 2) {
                    const vec<T, 4> ub = as_type<vec<T, 4>>(xu);
                    ink2_md_mma_1pair<T>(acc, cur.x, ub.x);
                    ink2_md_mma_1pair<T>(acc, cur.y, ub.y);
                    ink2_md_mma_1pair<T>(acc, cur.z, ub.z);
                    ink2_md_mma_1pair<T>(acc, cur.w, ub.w);
                }
            }

            inline void ink2_r_cswap(thread float& sa, thread float& sb, thread int& ea, thread int& eb) {
                if (sb > sa || (sb == sa && eb < ea)) {
                    const float ts = sa; sa = sb; sb = ts;
                    const int te = ea; ea = eb; eb = te;
                }
            }
            """
        return MLXFast.metalKernel(
            name: "inkling2_layer_mix_down_\(convolved ? "conv" : "given")"
                + (hoist ? (deferLiveRows ? "_h2" : "_h") : ""),
            inputNames: partialInputs + [
                "b0", "b1", "b2", "b3", "b4", "b5", "qy", "nw0", "nw1", "nw2", "m", "prm",
                "dw0", "dw1", "dw2",
            ] + (convolved ? ["lp", "liveRows"] : ["liveRows"]),
            outputNames: outputs,
            source: mixDownSource(convolved: convolved, hoist: hoist, deferLiveRows: deferLiveRows),
            header: rowHeader + stagedLoaderHeader + mmaHelper,
            ensureRowContiguous: !convolved)
    }

    /// Zeroes the fused mix + down projection's threadgroup arrays element by element:
    /// `mixDownThreadgroupBytes` models their exact footprint, so they stay unaligned.
    private static let mixDownZeroing = """
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup_zero_span(xs4, uint(sizeof(xs4) / sizeof(xs4[0])), uint(tid), uint(NT));
        threadgroup_zero_span(red, uint(sizeof(red) / sizeof(red[0])), uint(tid), uint(NT));
        threadgroup_zero_span(mma_out, uint(sizeof(mma_out) / sizeof(mma_out[0])), uint(tid), uint(NT));
        threadgroup_zero_span(
            reinterpret_cast<threadgroup uint*>(done_cnt), uint(sizeof(done_cnt) / sizeof(done_cnt[0])),
            uint(tid), uint(NT));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """

    static func mixDownSource(
        convolved: Bool, hoist: Bool = false, deferLiveRows: Bool = false
    ) -> String {
        var head = replacingOnce(
            mixPartial,
            "alignas(16) threadgroup float red[RED_OFF + (NQ > 0 ? NQ : 1) * S * (NSGP + 1)];",
            """
            constexpr int KD = 2 * H, XPAD = MMA_DOWN ? 0 : 8, KP = (KD / 32) * (32 + XPAD);
                constexpr int RSTR = NSGP + 1;
                constexpr int MRED = (S > 2 ? S : 2) * RSTR + (S > 2 ? S : 2);
                threadgroup uint4 xs4[(KP * sizeof(PO) + 15) / 16];
                threadgroup float red[MMA_DOWN ? MRED : (RED_OFF + (NQ > 0 ? NQ : 1) * S * (NSGP + 1))];
                threadgroup float mma_out[MMA_DOWN ? OUTS * 64 : 1];
                threadgroup atomic_uint done_cnt[MMA_DOWN ? 4 : 1];
                threadgroup PO* xs = (threadgroup PO*)xs4;
            """)
        head = replacingOnce(
            head, "const int r = int(threadgroup_position_in_grid.x);",
            "const int r = int(threadgroup_position_in_grid.y);")
        head = replacingOnce(
            head, "const int rowsTotal = int(threadgroups_per_grid.x);",
            "const int rowsTotal = int(threadgroups_per_grid.y);\n    const bool writer = threadgroup_position_in_grid.x == 0;"
        )
        head += """
            constexpr bool MD_MMA_OK = MMA_DOWN && sizeof(PO) == 2 && metal::is_same_v<PO, DWT> && metal::is_same_v<OPT, PO>;
            constexpr int MD_NITER = MD_MMA_OK ? ((KD / 32) / SK) : 1;
            constexpr int MD_PF = (OUTS == 8 && MD_NITER >= 6) ? 6 : (MD_NITER < 3 ? MD_NITER : 3);
            constexpr int MD_HOIST_PF = (HOIST_DW && MD_MMA_OK) ? (MD_PF < 3 ? MD_PF : 3) : 0;
            const int md_tgi = int(threadgroup_position_in_grid.x), md_nb0 = md_tgi * OUTS;
            const int md_gsel = md_nb0 / RANK, md_nbLocal = md_nb0 % RANK;
            const bool md_isMMA = sgi < OUTS;
            const int md_tileI = sgi / SK, md_ks = sgi % SK;
            const int md_qid = lane / 4, md_fm = (md_qid & 4) + ((lane / 2) % 4), md_fn = (md_qid & 2) * 2 + (lane % 2) * 2;
            const int md_sub = md_fn / 2;
            const device DWT* md_dw = md_gsel == 0 ? dw0 : md_gsel == 1 ? dw1 : dw2;
            const device uint4* md_wp = (MD_MMA_OK && md_isMMA)
                ? (const device uint4*)(md_dw + size_t(md_nbLocal + md_tileI * 8 + md_fm) * KD + md_sub * 8) : nullptr;
            uint4 md_wb[MD_MMA_OK ? MD_PF : 1];
            if constexpr (MD_HOIST_PF > 0) {
                if (md_isMMA) {
                    #pragma unroll
                    for (int p = 0; p < MD_HOIST_PF; p++) md_wb[p] = md_wp[(md_ks + p * SK) * 4];
                }
            }
            """
        var conv = replacingOnce(
            mixPartialConvolved, "res[size_t(r) * H + e] = v;",
            "if (writer) {\n                res[size_t(r) * H + e] = v;\n            }")
        conv = replacingOnce(
            conv, "if (CAP || t == L - 1) {", "if (writer && (CAP || t == L - 1)) {")
        let mmaFastPath = """
            if constexpr (MD_MMA_OK) {
                constexpr int TILES = OUTS / 8, NITER = MD_NITER, PF = MD_PF;
                const int nb0 = md_nb0, gsel = md_gsel, nbLocal = md_nbLocal, qsel = NQ == 3 ? gsel : 0;
                            const bool isMMA = md_isMMA;
                const int tileI = md_tileI, ks = md_ks;
                const int fm = md_fm;
                const uint sh = (fm & 1) ? 16u : 0u;
                const int xoff = (fm / 2) * 8;
                const device uint4* wp = md_wp;
                if (tid < TILES) atomic_store_explicit(&done_cnt[tid], 0u, memory_order_relaxed);
                #pragma unroll
                for (int s = 0; s < S - 1; s++) {
                    const device T* bs = s == 0 ? b0 : s == 1 ? b1 : s == 2 ? b2 : s == 3 ? b3 : s == 4 ? b4 : b5;
                    #pragma unroll
                    for (int i = 0; i < EPT; i++) {
                        const int e = tid + NT * i;
                        st[s][i] = e < H ? float(bs[size_t(r) * H + e]) : 0.0f;
                    }
                }
                float mix_q[EPT];
                if constexpr (NQ == 0) {
                    #pragma unroll
                    for (int i = 0; i < EPT; i++) mix_q[i] = st[S - 1][i];
                } else {
                    #pragma unroll
                    for (int s = 0; s < S; s++) {
                        float a = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < EPT; i++) a = fma(st[s][i], st[s][i], a);
                        a = ink2_simd_total(a);
                        if (lane == 0) red[s * RSTR + sgi] = a;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < S) {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < NSGP; s++) t += red[tid * RSTR + s];
                        red[S * RSTR + tid] = metal::precise::rsqrt(t * rinv + 1e-6f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float qv[EPT];
                    #pragma unroll
                    for (int i = 0; i < EPT; i++) { const int e = tid + NT * i; qv[i] = e < H ? qy[qsel * H + e] : 0.0f; }
                    #pragma unroll
                    for (int s = 0; s < S; s++) {
                        const float scale = red[S * RSTR + s];
                        float d = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < EPT; i++) { st[s][i] *= scale; d = fma(st[s][i], qv[i], d); }
                        d = ink2_simd_total(d);
                        if (lane == 0) red[s * RSTR + sgi] = d;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sgi == 0 && lane < S) {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < NSGP; s++) t += red[lane * RSTR + s];
                        t *= metal::precise::rsqrt(float(H));
                        float mx = t;
                        #pragma unroll
                        for (int k = 0; k < S; k++) mx = max(mx, simd_shuffle(t, ushort(k)));
                        const float ex = metal::precise::exp(t - mx);
                        float tot = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < S; k++) tot += simd_shuffle(ex, ushort(k));
                        red[S * RSTR + lane] = ex / tot;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float ws[S];
                    #pragma unroll
                    for (int s = 0; s < S; s++) ws[s] = red[S * RSTR + s];
                    #pragma unroll
                    for (int i = 0; i < EPT; i++) {
                        float v = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < S; s++) v = fma(ws[s], st[s][i], v);
                        mix_q[i] = v;
                    }
                }
                if (nbLocal == 0) {
                    #pragma unroll
                    for (int i = 0; i < EPT; i++) { const int e = tid + NT * i; if (e < H) hg[(size_t(gsel) * rowsTotal + r) * H + e] = mix_q[i]; }
                }
                float mv[EPT], g0 = 0.0f, g1 = 0.0f;
                const int64_t mBase = r * m_strides[0] + (MSG0 + gsel) * m_strides[1], ms2 = m_strides[2];
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    mv[i] = e < H ? float(m[mBase + e * ms2]) : 0.0f;
                    g0 = fma(mix_q[i], mix_q[i], g0); g1 = fma(mv[i], mv[i], g1);
                }
                const float t0 = ink2_simd_total(g0), t1 = ink2_simd_total(g1);
                if (lane == 0) { red[0 * RSTR + sgi] = t0; red[1 * RSTR + sgi] = t1; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 2) {
                    float t = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < NSGP; s++) t += red[tid * RSTR + s];
                    red[2 * RSTR + tid] = metal::precise::rsqrt(t * rinv + 1e-6f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float hs = red[2 * RSTR], ms = red[2 * RSTR + 1];
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    if (e < H) { xs[e] = static_cast<PO>(mix_q[i] * hs); xs[H + e] = static_cast<PO>(mv[i] * ms); }
                }
                if constexpr (MD_HOIST_PF < PF) {
                    if (isMMA) {
                        #pragma unroll
                        for (int p = MD_HOIST_PF; p < PF; p++) md_wb[p] = wp[(ks + p * SK) * 4];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Only the MMA simdgroups multiply; every thread reaches the zeroing.
                if (isMMA) {
                    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (int i0 = 0; i0 < NITER; i0 += PF) {
                        #pragma unroll
                        for (int p = 0; p < PF; p++) {
                            const int i = i0 + p;
                            if (i < NITER) {
                                const uint4 cur = md_wb[p];
                                if (i + PF < NITER) md_wb[p] = wp[(ks + (i + PF) * SK) * 4];
                                const int s = ks + i * SK;
                                const uint4 xw = *((const threadgroup uint4*)(xs + s * 32 + xoff));
                                ink2_md_mma_4pairs<PO>(acc, cur, ushort4(xw >> sh));
                            }
                        }
                    }
                    simdgroup_store(acc, mma_out + (tileI * SK + ks) * 64, 8);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);
                    uint arrived = 0;
                    if (lane == 0) arrived = atomic_fetch_add_explicit(&done_cnt[tileI], 1u, memory_order_relaxed);
                    arrived = simd_broadcast(arrived, 0);
                    if (arrived == uint(SK - 1)) {
                        atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);
                        if (lane < 8) {
                            threadgroup float* tb = mma_out + tileI * SK * 64;
                            float v = tb[lane * 8];
                            #pragma unroll
                            for (int s = 1; s < SK; s++) v += tb[s * 64 + lane * 8];
                            dn[size_t(r) * (NN * RANK) + nb0 + tileI * 8 + lane] = static_cast<DOT>(v);
                        }
                    }
                }
                \(mixDownZeroing)
                return;
            }
            """
        let body = """
            const int tgi = int(threadgroup_position_in_grid.x), gsel = (tgi * OUTS) / RANK, qsel = NQ == 3 ? gsel : 0;
            if (writer) {
                for (int g = 0; g < NN; g++) {
                    const int q = NQ == 3 ? g : 0;
                    for (int i = 0; i < EPT; i++) { const int e = tid + NT * i; if (e < H) hg[(size_t(g) * rowsTotal + r) * H + e] = mix[q][i]; }
                }
            }
            float mv[EPT], gss[2] = {0.0f, 0.0f};
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                mv[i] = e < H ? float(m[r * m_strides[0] + (MSG0 + gsel) * m_strides[1] + e * m_strides[2]]) : 0.0f;
                gss[0] = fma(mix[qsel][i], mix[qsel][i], gss[0]); gss[1] = fma(mv[i], mv[i], gss[1]);
            }
            ink2_row_sums<2, NSGP, false>(gss, red, lane, sgi);
            const float hs = metal::precise::rsqrt(gss[0] * rinv + 1e-6f), ms = metal::precise::rsqrt(gss[1] * rinv + 1e-6f);
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                if (e < H) {
                    xs[e + (e / 32) * XPAD] = static_cast<PO>(mix[qsel][i] * hs);
                    const int eh = H + e;
                    xs[eh + (eh / 32) * XPAD] = static_cast<PO>(mv[i] * ms);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < OUTS * SK) {
                const int o = tgi * OUTS + tid / SK, sub = tid % SK, ol = o - gsel * RANK;
                const device DWT* w = gsel == 0 ? dw0 : gsel == 1 ? dw1 : dw2;
                const float v = ink2_row_chain_staged<PO, DWT, KD, SK, OPT, XPAD>(xs, w + size_t(ol) * KD, sub);
                float total = v;
                for (int i = 1; i < SK; i++) total += simd_shuffle_down(v, ushort(i));
                if (sub == 0) dn[size_t(r) * (NN * RANK) + o] = static_cast<DOT>(total);
            }
            """
        var mma = mmaFastPath
        var fallbackBody = mixBody
        if hoist {
            // `SK_HOIST & 8`: messages, queries and every prefetched down-weight block issued
            // before the row mix (same values, same arithmetic order).
            head = replacingOnce(
                head,
                "constexpr int MD_HOIST_PF = (HOIST_DW && MD_MMA_OK) ? (MD_PF < 3 ? MD_PF : 3) : 0;",
                "constexpr int MD_HOIST_PF = (HOIST_DW && MD_MMA_OK) ? MD_PF : 0;")
            mma = replacingOnce(
                mma, "    const device uint4* wp = md_wp;\n",
                """
                    const device uint4* wp = md_wp;
                    float mvh[EPT], qvh[EPT];
                    {
                        const int64_t mBaseH = r * m_strides[0] + (MSG0 + gsel) * m_strides[1], ms2H = m_strides[2];
                        #pragma unroll
                        for (int i = 0; i < EPT; i++) {
                            const int e = tid + NT * i;
                            mvh[i] = e < H ? float(m[mBaseH + e * ms2H]) : 0.0f;
                            qvh[i] = 0.0f;
                            if constexpr (NQ != 0) { qvh[i] = e < H ? float(qy[qsel * H + e]) : 0.0f; }
                        }
                    }

                """)
            mma = replacingOnce(
                mma, "mv[i] = e < H ? float(m[mBase + e * ms2]) : 0.0f;", "mv[i] = mvh[i];")
            mma = replacingOnce(mma, "qv[i] = e < H ? qy[qsel * H + e] : 0.0f;", "qv[i] = qvh[i];")
            if deferLiveRows {
                // `SK_HOIST & 64` Wave-2: issue md_wb, p, mvh, qvh before liveRows[0] (stays <=63g on g17s S=5).
                head = replacingOnce(
                    head, mixPartialExit, "")
                mma = replacingOnce(
                    mma, "    if (tid < TILES) atomic_store_explicit(",
                    "    // The whole threadgroup returns here, before it uses threadgroup memory.\n    if (r >= min(rowsTotal, max(1, liveRows[0]))) return;\n    if (tid < TILES) atomic_store_explicit("
                )
                fallbackBody =
                    "// The whole threadgroup returns here, before it uses threadgroup memory.\nif (r >= min(rowsTotal, max(1, liveRows[0]))) return;\n"
                    + fallbackBody
            }
        }
        return head + "\n" + (convolved ? conv : mixPartialGiven) + "\n" + mma + "\n"
            + fallbackBody + "\n" + body + "\n" + mixDownZeroing
    }

    private static let mixDownKernels = [
        mixDownKernel(convolved: false), mixDownKernel(convolved: true),
    ]
    private static let mixDownGivenHoistKernel = mixDownKernel(convolved: false, hoist: true)
    private static let mixDownGivenHoistV2Kernel = mixDownKernel(
        convolved: false, hoist: true, deferLiveRows: true)

    /// Down-projection outputs per threadgroup of the fused mix + down
    /// (`DARKBLOOM_INKLING2_MIXDOWN_OUTS`: 4, 8, 16 or 32; default adaptive
    /// 8/16 for 1-wave 40-core alignment);
    /// `DARKBLOOM_INKLING2_MIXDOWN=0` keeps the separate launches;
    /// `DARKBLOOM_INKLING2_MIXDOWN_MULTI=0` restricts it to 1 row.
    static let mixDownOutputsOverride: Int? = {
        guard let v = Inkling2Env.int("DARKBLOOM_INKLING2_MIXDOWN_OUTS"),
            [4, 8, 16, 32].contains(v)
        else { return nil }
        return v
    }()
    static let mixDownOutputs: Int = mixDownOutputsOverride ?? 8
    /// Threadgroups of 1024 threads that one wave of the ranked machine (40-core M5 Max) holds
    /// (`DARKBLOOM_INKLING2_ONE_WAVE_TGS`).
    static let oneWaveThreadgroups: Int = Inkling2Env.int(
        "DARKBLOOM_INKLING2_ONE_WAVE_TGS", default: 40)
    static let mixDownEnabled = Inkling2Env.bool("DARKBLOOM_INKLING2_MIXDOWN", default: true)
    static let mixDownMultiRowEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_MIXDOWN_MULTI", default: true)

    /// `DARKBLOOM_INKLING2_MIXDOWN_HOIST_DW=0` disables prologue `dw` weight hoisting in
    /// `mixDownKernel` (default ON, 0-ULP).
    static let mixDownHoistDW: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_MIXDOWN_HOIST_DW", default: true)

    /// Exact threadgroup memory footprint (bytes) of staged `xs4` in `transformedGemvKernel`
    /// and `Inkling2BytesProjection.transformedGemvKernel`.
    static func transformedStageThreadgroupBytes(k: Int, itemSize: Int, xpad: Int) -> Int {
        let kp = (k / 32) * (32 + xpad)
        return ((kp * itemSize + 15) / 16) * 16
    }

    /// Exact threadgroup memory footprint (bytes) of `mixDownKernel`, matching its Metal
    /// `threadgroup` declarations (`xs4`, `red`, `mma_out`, `done_cnt`).
    static func mixDownThreadgroupBytes(
        hidden: Int, poItemSize: Int, mmaDown: Bool, outs: Int, s: Int, nq: Int
    ) -> Int {
        let nsgp = rowThreads / 32
        let kd = 2 * hidden
        let xpad = mmaDown ? 0 : 8
        let kp = (kd / 32) * (32 + xpad)
        let xs4Bytes = ((kp * poItemSize + 15) / 16) * 16
        let rstr = nsgp + 1
        let mred = max(s, 2) * rstr + max(s, 2)
        let redOff = max(s, 6) * (nsgp + 1)
        let redCount = mmaDown ? mred : (redOff + max(nq, 1) * s * (nsgp + 1))
        let redBytes = redCount * 4
        let mmaOutBytes = (mmaDown ? outs * 64 : 1) * 4
        let doneCntBytes = (mmaDown ? 4 : 1) * 4
        return xs4Bytes + redBytes + mmaOutBytes + doneCntBytes
    }

    static func rowMixDown(
        partial: MLXArray?,
        convolved: (
            a: MLXArray, state: MLXArray, weight: MLXArray, hidden: MLXArray, boundary: Bool,
            tokens: Int
        )?,
        blocks: [MLXArray], queries: MLXArray?, norms: [MLXArray], gates: [Inkling2MessageGate],
        messages: MLXArray, msg0: Int, eps: Float, dtype: DType, rows: Int, hidden: Int,
        capture: Bool = false, flatWeight: MLXArray? = nil, convKernel: Int? = nil,
        preValidatedDown: (downs3: [MLXArray], rank: Int, dtype: DType)? = nil,
        epsParams: MLXArray? = nil, tokensParams: MLXArray? = nil,
        launchCache: LocalLaunchCache? = nil
    ) -> [MLXArray]? {
        let nn = norms.count
        let maxRows = mixDownMultiRowEnabled ? 8 : 1
        guard mixDownEnabled, rows >= 1, rows <= maxRows, mixDownMultiRowEnabled || !capture,
            gates.count == nn, nn <= 3
        else { return nil }
        let rank: Int
        let dwType: DType
        if let pv = preValidatedDown {
            rank = pv.rank
            dwType = pv.dtype
        } else {
            guard let dw = gates.first?.down, dw.ndim == 2, dw.dim(1) == 2 * hidden,
                gates.allSatisfy({ $0.down.shape == dw.shape && $0.down.dtype == dw.dtype })
            else { return nil }
            rank = dw.dim(0)
            dwType = dw.dtype
        }
        let s = blocks.count + 1
        let nq = queries.map { $0.ndim == 1 ? 1 : $0.dim(0) } ?? 0
        let gateInputType: DType = referenceRounding ? dtype : .float32
        let k = 2 * hidden
        let opt = operandType(x: gateInputType, weight: dwType, dense: true)
        let sk = segmentedSplitK(k, outputs: nn * rank)
        let mmaCapable =
            gateInputType == dwType && opt == gateInputType
            && (gateInputType == .bfloat16 || gateInputType == .float16)
            && sk == 8 && k % 256 == 0 && (nq == 0 || nq == 1 || nq == 3)
        // Unset: 16 outputs per threadgroup when 8 would need more than one wave of the ranked
        // machine (3-gate visits of a 3-row verify: 72 -> 36 threadgroups); each threadgroup
        // repeats the row mix, so this also halves that work. Each output's chain is unchanged.
        let preferredOuts =
            mixDownOutputsOverride
            ?? (mmaCapable && rank % 16 == 0 && (nn * rank / 8) * rows > oneWaveThreadgroups
                ? 16 : 8)
        let outs = rank % preferredOuts == 0 ? preferredOuts : rank
        let mmaDown = mmaCapable && (outs == 8 || outs == 16)
        let tgBytes = mixDownThreadgroupBytes(
            hidden: hidden, poItemSize: gateInputType.size, mmaDown: mmaDown,
            outs: outs, s: s, nq: nq)
        guard rank % outs == 0, (outs * sk) % 32 == 0, outs * sk <= rowThreads,
            tgBytes <= Inkling2DecodeSwitches.nonNAXThreadgroupLimit,
            gemvSplitCovers(rows: 1, outputs: nn * rank, inputs: k, operand: opt)
        else { return nil }
        let normType = norms[0].dtype
        let partialType = partial?.dtype ?? .float32
        let downType: DType = referenceRounding ? dtype : .float32
        let ks = convKernel ?? convolved?.weight.dim(-1) ?? 0
        var key = LaunchKey(kernel: 45, dtype: dtype, weightType: dwType, a: hidden, b: rank)
        key.c = s * 1000 + nq * 100 + nn * 10 + msg0
        key.d =
            (convolved == nil ? 0 : 1) + (capture ? 2 : 0) + (convolved?.boundary == true ? 4 : 0)
            + (partialType == .float32 ? 8 : 0) + (normType == .float32 ? 16 : 0)
            + (messages.dtype == .float32 ? 0 : messages.dtype == .bfloat16 ? 32 : 64)
        key.e = (convolved?.tokens ?? 0) + 1000 * ks
        let hoistDW = mixDownHoistDW
        key.f = outs + 1000 * rows + (mmaDown ? 100_000 : 0) + (hoistDW ? 200_000 : 0)
        let mdHoist = (skHoist & 8) != 0 && convolved == nil && mmaDown && hoistDW
        let mdHoistV2 = mdHoist && (skHoist & 64) != 0
        if mdHoist { key.f += mdHoistV2 ? (2 << 20) : (1 << 20) }
        let kernel =
            mdHoistV2
            ? mixDownGivenHoistV2Kernel
            : (mdHoist ? mixDownGivenHoistKernel : mixDownKernels[convolved == nil ? 0 : 1])
        let launch = (launchCache ?? LocalLaunchCache.current).launch(key) {
            var t: [(String, any KernelTemplateArg)] = [
                ("T", dtype), ("NWT", normType), ("H", hidden), ("S", s), ("NQ", nq), ("NN", nn),
                ("MSG0", msg0), ("MT", messages.dtype), ("PO", gateInputType), ("DWT", dwType),
                ("RANK", rank), ("OUTS", outs), ("SK", sk), ("OPT", opt), ("DOT", downType),
                ("MMA_DOWN", mmaDown), ("HOIST_DW", hoistDW),
            ]
            if let c = convolved {
                t += [
                    ("KS", ks), ("LC", c.tokens == 1 ? 1 : 0), ("RR", referenceRounding),
                    ("BOUNDARY", c.boundary), ("CAP", capture),
                ]
            } else {
                t.append(("PT", partialType))
            }
            let outShapes =
                [[nn, rows, hidden], [rows, nn * rank]]
                + (convolved.map {
                    [
                        [rows, hidden],
                        [capture ? rows : rows / $0.tokens, $0.state.dim(1), hidden],
                    ]
                } ?? [])
            return kernel.prepare(
                template: t, grid: (rowThreads * (nn * rank / outs), rows, 1),
                threadGroup: (rowThreads, 1, 1),
                outputShapes: outShapes,
                outputDTypes: [.float32, downType] + (convolved == nil ? [] : [.float32, dtype]))
        }
        let dT = layerConstants.dummy(dtype)
        let ln = nn - 1
        var inp: [MLXArray] =
            convolved.map { [$0.a, $0.state, flatWeight ?? $0.weight.reshaped(-1), $0.hidden] } ?? [
                partial!
            ]
        inp.reserveCapacity(convolved == nil ? 17 : 21)
        for i in 0 ..< 6 { inp.append(i < blocks.count ? blocks[i] : dT) }
        inp += [
            queries ?? layerConstants.dummy(.float32), norms[0], norms[min(1, ln)],
            norms[min(2, ln)], messages, epsParams ?? layerConstants.param(eps),
        ]
        inp +=
            preValidatedDown?.downs3 ?? [
                gates[0].down, gates[min(1, ln)].down, gates[min(2, ln)].down,
            ]
        if let c = convolved { inp.append(tokensParams ?? layerConstants.tokenCount(c.tokens)) }
        inp.append(liveRowsScalar(allowSkip: rows > 1))
        return launch(inp)
    }

    /// The message-gate tail, `(1 - tanh(d . forget)) * h + tanh(d . gain) * m`
    /// per gate (FP32) and its weighted norm in T, spread over many
    /// threadgroups: each 1024-thread row's logical threads are split into
    /// TA-thread groups; a logical thread computes the same elements and the
    /// same partial as before, each simdgroup writes its ladder total, and
    /// `gateTailScaleKernel` sums the 32 totals in simdgroup order and scales.
    private static let gateTailPartialKernel = MLXFast.metalKernel(
        name: "inkling2_gate_tail_partial",
        inputNames: ["d", "hg", "m", "f0", "g0", "f1", "g1", "f2", "g2"],
        outputNames: ["vals", "parts"],
        source: gateTailPartialSource,
        header: rowHeader)

    static var gateTailPartialSource: String {
        return """
            constexpr int NT = 1024;
            constexpr int P = NT / TA;
            constexpr int EPT = (H + NT - 1) / NT;
            alignas(16) threadgroup float dv[RANK];
            const int local = int(thread_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int part = int(threadgroup_position_in_grid.x) % P;
            const int r = int(threadgroup_position_in_grid.x) / P;
            const int g = int(threadgroup_position_in_grid.y);
            const int rowsTotal = int(threadgroups_per_grid.x) / P;
            const int tid = part * TA + local;
            const device GWT* fw = g == 0 ? f0 : g == 1 ? f1 : f2;
            const device GWT* gw = g == 0 ? g0 : g == 1 ? g1 : g2;
            for (int j = local; j < RANK; j += TA) {
                dv[j] = float(d[size_t(r) * NDT + g * RANK + j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const size_t base = (size_t(g) * rowsTotal + r) * H;
            float ss = 0.0f;
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                if (e >= H) {
                    continue;
                }
                float fl = 0.0f;
                float gl = 0.0f;
                if (RANK % 8 == 0) {
                    // Eight weights per load; the same FMAs in the same order.
                    for (int j0 = 0; j0 < RANK; j0 += 8) {
                        const ink2_v8 fv = ink2_load8<GWT>(fw + size_t(e) * RANK + j0);
                        const ink2_v8 gv = ink2_load8<GWT>(gw + size_t(e) * RANK + j0);
                        const float fa[8] = {fv.lo.x, fv.lo.y, fv.lo.z, fv.lo.w, fv.hi.x, fv.hi.y, fv.hi.z, fv.hi.w};
                        const float ga[8] = {gv.lo.x, gv.lo.y, gv.lo.z, gv.lo.w, gv.hi.x, gv.hi.y, gv.hi.z, gv.hi.w};
                        #pragma unroll
                        for (int j = 0; j < 8; j++) {
                            fl = fma(dv[j0 + j], fa[j], fl);
                            gl = fma(dv[j0 + j], ga[j], gl);
                        }
                    }
                } else {
                    for (int j = 0; j < RANK; j++) {
                        fl = fma(dv[j], float(fw[size_t(e) * RANK + j]), fl);
                        gl = fma(dv[j], float(gw[size_t(e) * RANK + j]), gl);
                    }
                }
                const float h = hg[base + e];
                const float mm = float(m[(size_t(r) * 4 + MSG0 + g) * H + e]);
                const float v = (1.0f - metal::precise::tanh(fl)) * h + metal::precise::tanh(gl) * mm;
                vals[base + e] = v;
                ss = fma(v, v, ss);
            }
            ss = ink2_simd_total(ss);
            if (lane == 0) {
                parts[(size_t(g) * rowsTotal + r) * 32 + tid / 32] = ss;
            }
            threadgroup_clear(uint(local), uint(TA), dv);
            """
    }

    /// Shared-weight multi-row message-gate tail (`ROWS = 2..8`): each
    /// threadgroup `(part, g)` stages `dv[ROWS][RANK]` in threadgroup memory,
    /// reads `fw` and `gw` ONCE per element `e`, and accumulates `fl[r], gl[r]`
    /// and `ss[r]` for all `ROWS` rows in the exact same FMA order.
    private static let gateTailPartialMultiKernel = MLXFast.metalKernel(
        name: "inkling2_gate_tail_partial_multi",
        inputNames: ["d", "hg", "m", "f0", "g0", "f1", "g1", "f2", "g2"],
        outputNames: ["vals", "parts"],
        source: gateTailPartialMultiSource,
        header: rowHeader)

    static var gateTailPartialMultiSource: String {
        return """
            constexpr int NT = 1024;
            constexpr int EPT = (H + NT - 1) / NT;
            alignas(16) threadgroup float dv[ROWS * RANK];
            const int local = int(thread_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int part = int(threadgroup_position_in_grid.x);
            const int g = int(threadgroup_position_in_grid.y);
            const int tid = part * TA + local;
            const device GWT* fw = g == 0 ? f0 : g == 1 ? f1 : f2;
            const device GWT* gw = g == 0 ? g0 : g == 1 ? g1 : g2;
            for (int idx = local; idx < ROWS * RANK; idx += TA) {
                const int r = idx / RANK;
                const int j = idx % RANK;
                dv[idx] = float(d[size_t(r) * NDT + g * RANK + j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float ss[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; r++) {
                ss[r] = 0.0f;
            }
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                if (e >= H) {
                    continue;
                }
                float fl[ROWS];
                float gl[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    fl[r] = 0.0f;
                    gl[r] = 0.0f;
                }
                if (RANK % 8 == 0) {
                    for (int j0 = 0; j0 < RANK; j0 += 8) {
                        const ink2_v8 fv = ink2_load8<GWT>(fw + size_t(e) * RANK + j0);
                        const ink2_v8 gv = ink2_load8<GWT>(gw + size_t(e) * RANK + j0);
                        const float fa[8] = {
                            fv.lo.x, fv.lo.y, fv.lo.z, fv.lo.w, fv.hi.x, fv.hi.y, fv.hi.z, fv.hi.w};
                        const float ga[8] = {
                            gv.lo.x, gv.lo.y, gv.lo.z, gv.lo.w, gv.hi.x, gv.hi.y, gv.hi.z, gv.hi.w};
                        #pragma unroll
                        for (int r = 0; r < ROWS; r++) {
                            #pragma unroll
                            for (int j = 0; j < 8; j++) {
                                const float dval = dv[r * RANK + j0 + j];
                                fl[r] = fma(dval, fa[j], fl[r]);
                                gl[r] = fma(dval, ga[j], gl[r]);
                            }
                        }
                    }
                } else {
                    for (int j = 0; j < RANK; j++) {
                        const float fval = float(fw[size_t(e) * RANK + j]);
                        const float gval = float(gw[size_t(e) * RANK + j]);
                        #pragma unroll
                        for (int r = 0; r < ROWS; r++) {
                            const float dval = dv[r * RANK + j];
                            fl[r] = fma(dval, fval, fl[r]);
                            gl[r] = fma(dval, gval, gl[r]);
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    const size_t base = (size_t(g) * ROWS + r) * H;
                    const float h = hg[base + e];
                    const float mm = float(m[(size_t(r) * 4 + MSG0 + g) * H + e]);
                    const float v =
                        (1.0f - metal::precise::tanh(fl[r])) * h + metal::precise::tanh(gl[r]) * mm;
                    vals[base + e] = v;
                    ss[r] = fma(v, v, ss[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS; r++) {
                const float total = ink2_simd_total(ss[r]);
                if (lane == 0) {
                    parts[(size_t(g) * ROWS + r) * 32 + tid / 32] = total;
                }
            }
            threadgroup_clear(uint(local), uint(TA), dv);
            """
    }

    private static let gateTailFlatKernel = MLXFast.metalKernel(
        name: "inkling2_gate_tail_flat" + gateIndexSuffix,
        inputNames: ["d", "hg", "m", "f0", "g0", "f1", "g1", "f2", "g2", "liveRows"],
        outputNames: ["vals"],
        source: gateIndices(
            gateTailFlatSource(gateTailFlatBaseSource, loadsFirst: gateTailLoadsFirst),
            indexed: !gateIndexSuffix.isEmpty),
        header: rowHeader)

    static var gateTailFlatBaseSource: String {
        """
        alignas(16) threadgroup float dv[ROWS * RANK];
        const int local = int(thread_index_in_threadgroup), gid = int(thread_position_in_grid.x);
        constexpr bool hwLayout = (H % 16 == 0) && (TA % 32 == 0);
        const int e = hwLayout ? (((gid >> 5) << 4) | (gid & 15)) : (gid >> 1);
        const int isG = hwLayout ? ((gid >> 4) & 1) : (gid & 1);
        constexpr ushort xorMask = hwLayout ? ushort(16) : ushort(1);
        const int g = int(threadgroup_position_in_grid.y);
        const int lr = min(ROWS, max(1, liveRows[0]));
        const device GWT* w = isG ? (g == 0 ? g0 : g == 1 ? g1 : g2) : (g == 0 ? f0 : g == 1 ? f1 : f2);
        for (int idx = local; idx < lr * RANK; idx += TA)
            dv[idx] = float(d[size_t(idx / RANK) * NDT + g * RANK + (idx % RANK)]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Padding threads (e >= H) skip the row work but still reach the clear.
        if (e < H) {
            float acc[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; r++) acc[r] = 0.0f;
            if constexpr (RANK % 8 == 0 && sizeof(GWT) == 2) {
                const threadgroup float4* dv4 = (const threadgroup float4*)dv;
                const device uint4* wp = (const device uint4*)(w + size_t(e) * RANK);
                if (lr == ROWS) {
                    if constexpr (ROWS >= 5) {
                        #pragma clang loop unroll(disable)
                        for (int c = 0; c < RANK / 8; c++) {
                            const uint4 wu = wp[c];
                            const float2 p0 = ink2_unpack_pair16<GWT>(wu.x), p1 = ink2_unpack_pair16<GWT>(wu.y);
                            const float2 p2 = ink2_unpack_pair16<GWT>(wu.z), p3 = ink2_unpack_pair16<GWT>(wu.w);
                            #pragma unroll
                            for (int r = 0; r < ROWS; r++) {
                                const float4 d0 = dv4[r * (RANK / 4) + c * 2 + 0], d1 = dv4[r * (RANK / 4) + c * 2 + 1];
                                float a = acc[r];
                                a = fma(d0.x, p0.x, a); a = fma(d0.y, p0.y, a);
                                a = fma(d0.z, p1.x, a); a = fma(d0.w, p1.y, a);
                                a = fma(d1.x, p2.x, a); a = fma(d1.y, p2.y, a);
                                a = fma(d1.z, p3.x, a); a = fma(d1.w, p3.y, a);
                                acc[r] = a;
                            }
                        }
                    } else {
                        uint4 wcur = wp[0];
                        #pragma unroll
                        for (int c = 0; c < RANK / 8; c++) {
                            const uint4 wu = wcur;
                            if (c + 1 < RANK / 8) wcur = wp[c + 1];
                            const float2 p0 = ink2_unpack_pair16<GWT>(wu.x), p1 = ink2_unpack_pair16<GWT>(wu.y);
                            const float2 p2 = ink2_unpack_pair16<GWT>(wu.z), p3 = ink2_unpack_pair16<GWT>(wu.w);
                            #pragma unroll
                            for (int r = 0; r < ROWS; r++) {
                                const float4 d0 = dv4[r * (RANK / 4) + c * 2 + 0], d1 = dv4[r * (RANK / 4) + c * 2 + 1];
                                float a = acc[r];
                                a = fma(d0.x, p0.x, a); a = fma(d0.y, p0.y, a);
                                a = fma(d0.z, p1.x, a); a = fma(d0.w, p1.y, a);
                                a = fma(d1.x, p2.x, a); a = fma(d1.y, p2.y, a);
                                a = fma(d1.z, p3.x, a); a = fma(d1.w, p3.y, a);
                                acc[r] = a;
                            }
                        }
                    }
                } else if (lr == 1) {
                    float a0 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < RANK / 8; c++) {
                        const uint4 wu = wp[c];
                        const float2 p0 = ink2_unpack_pair16<GWT>(wu.x), p1 = ink2_unpack_pair16<GWT>(wu.y);
                        const float2 p2 = ink2_unpack_pair16<GWT>(wu.z), p3 = ink2_unpack_pair16<GWT>(wu.w);
                        const float4 d0 = dv4[c * 2 + 0], d1 = dv4[c * 2 + 1];
                        a0 = fma(d0.x, p0.x, a0); a0 = fma(d0.y, p0.y, a0);
                        a0 = fma(d0.z, p1.x, a0); a0 = fma(d0.w, p1.y, a0);
                        a0 = fma(d1.x, p2.x, a0); a0 = fma(d1.y, p2.y, a0);
                        a0 = fma(d1.z, p3.x, a0); a0 = fma(d1.w, p3.y, a0);
                    }
                    acc[0] = a0;
                } else if (lr == 2 && ROWS > 2) {
                    float a0 = 0.0f, a1 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < RANK / 8; c++) {
                        const uint4 wu = wp[c];
                        const float2 p0 = ink2_unpack_pair16<GWT>(wu.x), p1 = ink2_unpack_pair16<GWT>(wu.y);
                        const float2 p2 = ink2_unpack_pair16<GWT>(wu.z), p3 = ink2_unpack_pair16<GWT>(wu.w);
                        const float4 d00 = dv4[c * 2 + 0], d01 = dv4[c * 2 + 1];
                        a0 = fma(d00.x, p0.x, a0); a0 = fma(d00.y, p0.y, a0);
                        a0 = fma(d00.z, p1.x, a0); a0 = fma(d00.w, p1.y, a0);
                        a0 = fma(d01.x, p2.x, a0); a0 = fma(d01.y, p2.y, a0);
                        a0 = fma(d01.z, p3.x, a0); a0 = fma(d01.w, p3.y, a0);
                        const float4 d10 = dv4[(RANK / 4) + c * 2 + 0], d11 = dv4[(RANK / 4) + c * 2 + 1];
                        a1 = fma(d10.x, p0.x, a1); a1 = fma(d10.y, p0.y, a1);
                        a1 = fma(d10.z, p1.x, a1); a1 = fma(d10.w, p1.y, a1);
                        a1 = fma(d11.x, p2.x, a1); a1 = fma(d11.y, p2.y, a1);
                        a1 = fma(d11.z, p3.x, a1); a1 = fma(d11.w, p3.y, a1);
                    }
                    acc[0] = a0; acc[1] = a1;
                } else {
                    #pragma unroll
                    for (int c = 0; c < RANK / 8; c++) {
                        const uint4 wu = wp[c];
                        const float2 p0 = ink2_unpack_pair16<GWT>(wu.x), p1 = ink2_unpack_pair16<GWT>(wu.y);
                        const float2 p2 = ink2_unpack_pair16<GWT>(wu.z), p3 = ink2_unpack_pair16<GWT>(wu.w);
                        #pragma unroll
                        for (int r = 0; r < ROWS; r++) {
                            if (r < lr) {
                                const float4 d0 = dv4[r * (RANK / 4) + c * 2 + 0], d1 = dv4[r * (RANK / 4) + c * 2 + 1];
                                float a = acc[r];
                                a = fma(d0.x, p0.x, a); a = fma(d0.y, p0.y, a);
                                a = fma(d0.z, p1.x, a); a = fma(d0.w, p1.y, a);
                                a = fma(d1.x, p2.x, a); a = fma(d1.y, p2.y, a);
                                a = fma(d1.z, p3.x, a); a = fma(d1.w, p3.y, a);
                                acc[r] = a;
                            }
                        }
                    }
                }
            } else if constexpr (RANK % 8 == 0) {
                for (int j0 = 0; j0 < RANK; j0 += 8) {
                    const ink2_v8 wv = ink2_load8<GWT>(w + size_t(e) * RANK + j0);
                    const float wa[8] = {wv.lo.x, wv.lo.y, wv.lo.z, wv.lo.w, wv.hi.x, wv.hi.y, wv.hi.z, wv.hi.w};
                    #pragma unroll
                    for (int r = 0; r < ROWS; r++) {
                        if (r < lr) {
                            #pragma unroll
                            for (int j = 0; j < 8; j++) acc[r] = fma(dv[r * RANK + j0 + j], wa[j], acc[r]);
                        }
                    }
                }
            } else {
                for (int j = 0; j < RANK; j++) {
                    const float wv = float(w[size_t(e) * RANK + j]);
                    #pragma unroll
                    for (int r = 0; r < ROWS; r++) if (r < lr) acc[r] = fma(dv[r * RANK + j], wv, acc[r]);
                }
            }
            if constexpr (ROWSPLIT) {
                // Both lanes of a pair finish rows (forget lane: 0, 2, ...; gain lane: 1, 3, ...) with the
                // same expression on the same two tanh values (forget, gain), selected by lane instead of
                // branched: the per-row hg/m loads and vals store chain halves. Same values, same bits.
                float tf[ROWS], tgn[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; r++) { tf[r] = 0.0f; tgn[r] = 0.0f; }
                #pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    if (r >= lr) break;
                    const float tv = metal::precise::tanh(acc[r]), other = simd_shuffle_xor(tv, xorMask);
                    tf[r] = isG ? other : tv;
                    tgn[r] = isG ? tv : other;
                }
                #pragma unroll
                for (int j = 0; j < (ROWS + 1) / 2; j++) {
                    const int r = 2 * j + isG;
                    if (r < lr) {
                        const float fv = isG ? tf[min(2 * j + 1, ROWS - 1)] : tf[2 * j];
                        const float gv = isG ? tgn[min(2 * j + 1, ROWS - 1)] : tgn[2 * j];
                        const size_t base = (size_t(g) * ROWS + r) * H;
                        vals[base + e] = (1.0f - fv) * hg[base + e] + gv * float(m[(size_t(r) * 4 + MSG0 + g) * H + e]);
                    }
                }
            } else {
            #pragma unroll
            for (int r = 0; r < ROWS; r++) {
                if (r >= lr) break;
                const float tv = metal::precise::tanh(acc[r]), other = simd_shuffle_xor(tv, xorMask);
                if (!isG) {
                    const size_t base = (size_t(g) * ROWS + r) * H;
                    vals[base + e] = (1.0f - tv) * hg[base + e] + other * float(m[(size_t(r) * 4 + MSG0 + g) * H + e]);
                }
            }
            }
        }
        threadgroup_clear(uint(local), uint(TA), dv);
        """
    }

    /// `SK_HOIST & 1` Wave-2 `gate_tail_flat` (Vorlauf-Zug): hoists `wp[0..1]`, `ROWSPLIT` epilogue
    /// `hg`/`m`, and unconditional `dv` above `liveRows[0]` & `threadgroup_barrier` with rolled K-loop
    /// (`56 GPR / 0 B spill` on `g17s` + `g16s`, 0-ULP identical to `gateTailFlatKernel`).
    private static let gateTailFlatHoistKernel = MLXFast.metalKernel(
        name: "inkling2_gate_tail_flat_h" + gateIndexSuffix,
        inputNames: ["d", "hg", "m", "f0", "g0", "f1", "g1", "f2", "g2", "liveRows"],
        outputNames: ["vals"],
        source: gateIndices(gateTailFlatHoistBaseSource, indexed: !gateIndexSuffix.isEmpty),
        header: rowHeader)

    static var gateTailFlatHoistBaseSource: String {
        """
        alignas(16) threadgroup float dv[ROWS * RANK];
        const int local = int(thread_index_in_threadgroup), gid = int(thread_position_in_grid.x);
        const int e = (((gid >> 5) << 4) | (gid & 15));
        const int isG = ((gid >> 4) & 1);
        constexpr ushort xorMask = 16;
        const int g = int(threadgroup_position_in_grid.y);
        const device GWT* w = isG ? (g == 0 ? g0 : g == 1 ? g1 : g2) : (g == 0 ? f0 : g == 1 ? f1 : f2);
        const device uint4* wp = (const device uint4*)(w + size_t(e < H ? e : 0) * RANK);
        uint4 w0 = uint4(0u), w1 = uint4(0u);
        if (e < H) {
            w0 = wp[0];
            if constexpr (RANK / 8 > 1) w1 = wp[1];
        }
        float hgh0 = 0.0f, hgh1 = 0.0f, mh0 = 0.0f, mh1 = 0.0f;
        if (e < H) {
            const int r0 = isG, r1 = 2 + isG;
            if (r0 < ROWS) {
                const size_t b0 = (size_t(g) * ROWS + r0) * H;
                hgh0 = hg[b0 + e];
                mh0 = float(m[(size_t(r0) * 4 + MSG0 + g) * H + e]);
            }
            if (r1 < ROWS) {
                const size_t b1 = (size_t(g) * ROWS + r1) * H;
                hgh1 = hg[b1 + e];
                mh1 = float(m[(size_t(r1) * 4 + MSG0 + g) * H + e]);
            }
        }
        for (int idx = local; idx < ROWS * RANK; idx += TA)
            dv[idx] = float(d[size_t(idx / RANK) * NDT + g * RANK + (idx % RANK)]);
        const int lr = min(ROWS, max(1, liveRows[0]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Padding threads (e >= H) skip the row work but still reach the clear.
        if (e < H) {
            float acc[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; r++) acc[r] = 0.0f;
            const threadgroup float4* dv4 = (const threadgroup float4*)dv;
            if (lr == ROWS) {
                uint4 wc0 = w0, wc1 = w1;
                #pragma clang loop unroll(disable)
                for (int c = 0; c < RANK / 8; c++) {
                    const uint4 wu = wc0; wc0 = wc1;
                    if (c + 2 < RANK / 8) wc1 = wp[c + 2];
                    const float2 p0 = ink2_unpack_pair16<GWT>(wu.x), p1 = ink2_unpack_pair16<GWT>(wu.y);
                    const float2 p2 = ink2_unpack_pair16<GWT>(wu.z), p3 = ink2_unpack_pair16<GWT>(wu.w);
                    #pragma unroll
                    for (int r = 0; r < ROWS; r++) {
                        const float4 d0 = dv4[r * (RANK / 4) + c * 2 + 0], d1 = dv4[r * (RANK / 4) + c * 2 + 1];
                        float a = acc[r];
                        a = fma(d0.x, p0.x, a); a = fma(d0.y, p0.y, a);
                        a = fma(d0.z, p1.x, a); a = fma(d0.w, p1.y, a);
                        a = fma(d1.x, p2.x, a); a = fma(d1.y, p2.y, a);
                        a = fma(d1.z, p3.x, a); a = fma(d1.w, p3.y, a);
                        acc[r] = a;
                    }
                }
            } else if (lr == 1) {
                float a0 = 0.0f;
                uint4 wc0 = w0, wc1 = w1;
                #pragma clang loop unroll(disable)
                for (int c = 0; c < RANK / 8; c++) {
                    const uint4 wu = wc0; wc0 = wc1;
                    if (c + 2 < RANK / 8) wc1 = wp[c + 2];
                    const float2 p0 = ink2_unpack_pair16<GWT>(wu.x), p1 = ink2_unpack_pair16<GWT>(wu.y);
                    const float2 p2 = ink2_unpack_pair16<GWT>(wu.z), p3 = ink2_unpack_pair16<GWT>(wu.w);
                    const float4 d0 = dv4[c * 2 + 0], d1 = dv4[c * 2 + 1];
                    a0 = fma(d0.x, p0.x, a0); a0 = fma(d0.y, p0.y, a0);
                    a0 = fma(d0.z, p1.x, a0); a0 = fma(d0.w, p1.y, a0);
                    a0 = fma(d1.x, p2.x, a0); a0 = fma(d1.y, p2.y, a0);
                    a0 = fma(d1.z, p3.x, a0); a0 = fma(d1.w, p3.y, a0);
                }
                acc[0] = a0;
            } else if (lr == 2 && ROWS > 2) {
                float a0 = 0.0f, a1 = 0.0f;
                uint4 wc0 = w0, wc1 = w1;
                #pragma clang loop unroll(disable)
                for (int c = 0; c < RANK / 8; c++) {
                    const uint4 wu = wc0; wc0 = wc1;
                    if (c + 2 < RANK / 8) wc1 = wp[c + 2];
                    const float2 p0 = ink2_unpack_pair16<GWT>(wu.x), p1 = ink2_unpack_pair16<GWT>(wu.y);
                    const float2 p2 = ink2_unpack_pair16<GWT>(wu.z), p3 = ink2_unpack_pair16<GWT>(wu.w);
                    const float4 d00 = dv4[c * 2 + 0], d01 = dv4[c * 2 + 1];
                    a0 = fma(d00.x, p0.x, a0); a0 = fma(d00.y, p0.y, a0);
                    a0 = fma(d00.z, p1.x, a0); a0 = fma(d00.w, p1.y, a0);
                    a0 = fma(d01.x, p2.x, a0); a0 = fma(d01.y, p2.y, a0);
                    a0 = fma(d01.z, p3.x, a0); a0 = fma(d01.w, p3.y, a0);
                    const float4 d10 = dv4[(RANK / 4) + c * 2 + 0], d11 = dv4[(RANK / 4) + c * 2 + 1];
                    a1 = fma(d10.x, p0.x, a1); a1 = fma(d10.y, p0.y, a1);
                    a1 = fma(d10.z, p1.x, a1); a1 = fma(d10.w, p1.y, a1);
                    a1 = fma(d11.x, p2.x, a1); a1 = fma(d11.y, p2.y, a1);
                    a1 = fma(d11.z, p3.x, a1); a1 = fma(d11.w, p3.y, a1);
                }
                acc[0] = a0; acc[1] = a1;
            } else {
                uint4 wc0 = w0, wc1 = w1;
                #pragma clang loop unroll(disable)
                for (int c = 0; c < RANK / 8; c++) {
                    const uint4 wu = wc0; wc0 = wc1;
                    if (c + 2 < RANK / 8) wc1 = wp[c + 2];
                    const float2 p0 = ink2_unpack_pair16<GWT>(wu.x), p1 = ink2_unpack_pair16<GWT>(wu.y);
                    const float2 p2 = ink2_unpack_pair16<GWT>(wu.z), p3 = ink2_unpack_pair16<GWT>(wu.w);
                    #pragma unroll
                    for (int r = 0; r < ROWS; r++) {
                        if (r < lr) {
                            const float4 d0 = dv4[r * (RANK / 4) + c * 2 + 0], d1 = dv4[r * (RANK / 4) + c * 2 + 1];
                            float a = acc[r];
                            a = fma(d0.x, p0.x, a); a = fma(d0.y, p0.y, a);
                            a = fma(d0.z, p1.x, a); a = fma(d0.w, p1.y, a);
                            a = fma(d1.x, p2.x, a); a = fma(d1.y, p2.y, a);
                            a = fma(d1.z, p3.x, a); a = fma(d1.w, p3.y, a);
                            acc[r] = a;
                        }
                    }
                }
            }
            float tf[ROWS], tgn[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; r++) { tf[r] = 0.0f; tgn[r] = 0.0f; }
            #pragma unroll
            for (int r = 0; r < ROWS; r++) {
                if (r >= lr) break;
                const float tv = metal::precise::tanh(acc[r]), other = simd_shuffle_xor(tv, xorMask);
                tf[r] = isG ? other : tv;
                tgn[r] = isG ? tv : other;
            }
            #pragma unroll
            for (int j = 0; j < (ROWS + 1) / 2; j++) {
                const int r = 2 * j + isG;
                if (r < lr) {
                    const float fv = isG ? tf[min(2 * j + 1, ROWS - 1)] : tf[2 * j];
                    const float gv = isG ? tgn[min(2 * j + 1, ROWS - 1)] : tgn[2 * j];
                    const size_t base = (size_t(g) * ROWS + r) * H;
                    vals[base + e] = (1.0f - fv) * (j == 0 ? hgh0 : hgh1) + gv * (j == 0 ? mh0 : mh1);
                }
            }
        }
        threadgroup_clear(uint(local), uint(TA), dv);
        """
    }

    private static let gateIndexSuffix =
        Inkling2Env.bool("DARKBLOOM_INKLING2_GATE_INDEX", default: true) ? "_idx" : ""

    // Both grids round 2*H up to TA. On a whole number of groups
    // both lane mappings cover H exactly. A single gate has g == 0.
    static func gateIndices(_ source: String, indexed: Bool) -> String {
        guard indexed else { return source }
        return
            source
            .replacingOccurrences(of: "idx / RANK", with: "uint(idx) / uint(RANK)")
            .replacingOccurrences(of: "idx % RANK", with: "uint(idx) % uint(RANK)")
            .replacingOccurrences(
                of: "dv[idx] = float(d[", with: "dv[idx] = float(d[NDT == RANK ? idx : "
            )
            .replacingOccurrences(of: "e >= H", with: "(2 * H) % TA != 0 && e >= H")
            .replacingOccurrences(of: "e < H", with: "((2 * H) % TA == 0 || e < H)")
    }

    /// `DARKBLOOM_INKLING2_SK_HOIST` (bitmask, default 110 = 46 | 64; 46 = ec05ac97; 0 = 60eb31b;
    /// opt-in bits 1|16 available via =127). Each set bit swaps one small decode kernel for a copy
    /// that issues its independent global loads before the first threadgroup barrier or dependent
    /// load instead of after it. Same loads, same arithmetic in the same order: same bits (0-ULP).
    /// 1 = gate_tail_flat (rolled 2-ahead weight + ROWSPLIT hg/m + unconditional dv hoist; opt-in),
    /// 2 = gate_tail_scale_router (router weight prefetch and norm weights before the row reduction),
    /// 4 = mix_given_norm_router (router weight prefetch, queries and norm weights before the mix),
    /// 8 = mix_down MMA path (messages, queries and every prefetched down-weight block before the mix),
    /// 16 = gate_tail_scale_reduce(_pairs) (row values, norm weights, eps before barrier; opt-in),
    /// 32 = given-rows mix + norms (queries and norm weights before the state reductions),
    /// 64 = Wave-2 liveRows deferral + router rbias/eps hoist + loop_messages hoist across 2|4|8|32.
    static let skHoist: Int = Inkling2Env.int("DARKBLOOM_INKLING2_SK_HOIST", default: 110)

    /// W27 enables gate_tail_flat_h at width four. Its two epilogue
    /// rows per lane are isG and 2 + isG. Both callers cap dv at 16 KiB.
    /// Widths two and three still require the SK_HOIST bit.
    static let gtfHoist4 = Inkling2Env.bool("DARKBLOOM_INKLING2_W27_GTF_HOIST4", default: true)

    private static func useHoistedGateTail(
        rows: Int, rank: Int, gateType: DType, hidden: Int, threads: Int
    ) -> Bool {
        let eligible = rows == 4 ? gtfHoist4 : ((skHoist & 1) != 0 && (rows == 2 || rows == 3))
        return eligible && gateTailRowSplit && rank > 0 && rank % 8 == 0
            && gateType != .float32 && hidden % 16 == 0 && threads % 32 == 0
    }

    /// `DARKBLOOM_INKLING2_GATE_TAIL_LOADS_FIRST` (default 1): in the `ROWSPLIT` tail of
    /// `inkling2_gate_tail_flat` each lane reads `hg`/`m` (inputs) for all of its rows before its
    /// tanh values and stores, instead of each later row's loads sitting behind the previous
    /// row's `vals` store (`hg` and `vals` are both FP32: may alias). Same values, same expression,
    /// same stores; the loads live only in the tail, after the dot product. 0 = record.
    static let gateTailLoadsFirst = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_GATE_TAIL_LOADS_FIRST", default: true)

    static func gateTailFlatSource(_ src: String, loadsFirst: Bool) -> String {
        guard loadsFirst else { return src }
        var s = replacingOnce(
            src,
            """
                    float tf[ROWS], tgn[ROWS];
            """,
            """
                    constexpr int NJ = (ROWS + 1) / 2;
                    float hgv[NJ], mvv[NJ];
                    #pragma unroll
                    for (int j = 0; j < NJ; j++) {
                        const int r = 2 * j + isG;
                        hgv[j] = 0.0f; mvv[j] = 0.0f;
                        if (r < lr) {
                            const size_t base = (size_t(g) * ROWS + r) * H;
                            hgv[j] = hg[base + e];
                            mvv[j] = float(m[(size_t(r) * 4 + MSG0 + g) * H + e]);
                        }
                    }
                    float tf[ROWS], tgn[ROWS];
            """)
        s = replacingOnce(
            s,
            "vals[base + e] = (1.0f - fv) * hg[base + e] + gv * float(m[(size_t(r) * 4 + MSG0 + g) * H + e]);",
            "vals[base + e] = (1.0f - fv) * hgv[j] + gv * mvv[j];")
        return s
    }

    /// `DARKBLOOM_INKLING2_GATE_TAIL_ROWSPLIT` (default 1): in `inkling2_gate_tail_flat` the gain
    /// lane of each (forget, gain) pair finishes the odd rows instead of idling while the forget lane
    /// finishes every row in a chain. Same expression on the same values: same bits. 0 = record.
    static let gateTailRowSplit = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_GATE_TAIL_ROWSPLIT", default: true)

    /// `DARKBLOOM_INKLING2_FUSED_MLP_ROUTER=0` keeps separate `mix_conv_norms`/`gate_tail_scale` + `router`.
    static let fusedMlpRouterEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_FUSED_MLP_ROUTER", default: true)
    /// Outputs per threadgroup for fused MLP+router kernels (`DARKBLOOM_INKLING2_FUSED_MLP_ROUTER_OPG`,
    /// default `16` -> 24 TGs = 1 wave on 40-core M5 Max vs 48 TGs = 2 waves at `8`, 0-ULP exact).
    static let fusedMlpRouterOPG: Int = {
        guard let v = Inkling2Env.int("DARKBLOOM_INKLING2_FUSED_MLP_ROUTER_OPG"),
            v == 8 || v == 16
        else { return 16 }
        return v
    }()

    private static let fusedMlpRouterHeader =
        rowHeader + """

            template <typename T>
            inline void ink2_fr_mma_1pair(thread simdgroup_float8x8& acc, uint p, T u) {
                if constexpr (sizeof(T) == 2) {
                    const vec<T, 2> q = as_type<vec<T, 2>>(p);
                    simdgroup_matrix<T, 8, 8> A, B;
                    A.thread_elements()[0] = q.x;
                    A.thread_elements()[1] = q.y;
                    B.thread_elements()[0] = u;
                    B.thread_elements()[1] = u;
                    simdgroup_multiply_accumulate(acc, A, B, acc);
                }
            }

            template <typename T>
            inline void ink2_fr_mma_4pairs(thread simdgroup_float8x8& acc, uint4 cur, ushort4 xu) {
                if constexpr (sizeof(T) == 2) {
                    const vec<T, 4> ub = as_type<vec<T, 4>>(xu);
                    ink2_fr_mma_1pair<T>(acc, cur.x, ub.x);
                    ink2_fr_mma_1pair<T>(acc, cur.y, ub.y);
                    ink2_fr_mma_1pair<T>(acc, cur.z, ub.z);
                    ink2_fr_mma_1pair<T>(acc, cur.w, ub.w);
                }
            }

            inline void ink2_fr_cswap(thread float& sa, thread float& sb, thread int& ea, thread int& eb) {
                if (sb > sa || (sb == sa && eb < ea)) {
                    const float ts = sa; sa = sb; sb = ts;
                    const int te = ea; ea = eb; eb = te;
                }
            }
            """

    private static let routerSIMDPlan = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_ROUTER_SIMD_PLAN", default: true)
    private static let routerPlanSuffix = routerSIMDPlan ? "_simdplan" : ""

    /// Zeroes every threadgroup array of the fused MLP router kernels.
    private static let fusedMlpRouterClear =
        "threadgroup_clear(uint(tid), uint(NT), xs4, red, mma_buf, dev_arr, mlo, mhi, sgp, sgi_cnt"
        + (routerSIMDPlan ? ", planIDs" : "") + ");"

    /// The dead-row exit of the hoisted fused router variants. They have only
    /// written zeros to threadgroup memory by then, and clear it before leaving.
    private static let fusedMlpRouterDeadRowExit = """
        if (r >= lr) {
            // The whole threadgroup leaves here and zeroes its arrays first.
            \(fusedMlpRouterClear)
            return;
        }

        """

    private static let wholeGroupReturnNote =
        "// The whole threadgroup returns here, before it uses threadgroup memory."

    private static let routerPackedStore = """
                uint mm = m0;
                const uint p0 = ctz(mm); mm &= mm - 1u;
                if constexpr (ROWS == 4) {
                    // W4: 7-bit expert | 3-bit count | 4 x 5-bit pair (p0 pads) | 2-bit DT16 width - 1.
                    const uint p1 = (mm != 0u) ? ctz(mm) : p0; mm &= mm - 1u;
                    const uint p2 = (mm != 0u) ? ctz(mm) : p0; mm &= mm - 1u;
                    const uint p3 = (mm != 0u) ? ctz(mm) : p0;
                    items[i_off] = int(uint(tid) | (uint(cnt) << 7u) | (p0 << 10u) | (p1 << 15u)
                        | (p2 << 20u) | (p3 << 25u) | ((pairWidth - 1u) << 30u));
                } else {
                    constexpr bool sharedWidth = ROWS == 3 && TOPK == 8;
                    const uint pad = sharedWidth ? p0 : 0u;
                    const uint p1 = (mm != 0u) ? ctz(mm) : pad; mm &= mm - 1u;
                    const uint p2 = (mm != 0u) ? ctz(mm) : pad;
                    items[i_off] = int(uint(tid) | (uint(cnt) << 7u) | (p0 << 9u) | (p1 << 14u)
                        | (p2 << 19u) | (sharedWidth ? (pairWidth << 24u) : 0u));
                }
        """

    // One lane per (row, ascending expert rank). Group equal IDs in seven
    // ID ballots, overwriting the lower-bit comparison at each unequal bit.
    // Only the first slot of each ID writes, in descending count, ascending
    // ID order. Keep the existing descriptor format including DT16 padding.
    private static let routerPlanFinish = """
        if constexpr (SIMD_PLAN) {
            // Simdgroup 0 writes the plan; every thread goes on to the clear.
            if (sgi == 0) {
                const bool active = lane < lr * TOPK;
                const uint expert = active ? planIDs[lane] : 0u;
                uint m0 = uint(simd_vote::vote_t(simd_ballot(active)));
                uint less = 0u;
                #pragma unroll
                for (uint j = 0; j < 7; ++j) {
                    const bool bit = ((expert >> j) & 1u) != 0u;
                    const uint plane = uint(simd_vote::vote_t(simd_ballot(bit)));
                    m0 &= bit ? plane : ~plane;
                    less = bit ? (less | ~plane) : (less & ~plane);
                }
                const int cnt = int(popcount(m0));
                const bool leader = active && ctz(m0) == uint(lane);
                const uint ones = uint(simd_vote::vote_t(simd_ballot(leader && cnt == 1)));
                const uint twos = uint(simd_vote::vote_t(simd_ballot(leader && cnt == 2)));
                const uint threes = uint(simd_vote::vote_t(simd_ballot(leader && cnt == 3)));
                const uint fours = ROWS == 4 ? uint(simd_vote::vote_t(simd_ballot(leader && cnt == 4))) : 0u;
                const int nitems = int(popcount(ones | twos | threes | fours));
                if (leader) {
                    const uint higher = (cnt < 4 ? fours : 0u) | (cnt < 3 ? threes : 0u) | (cnt < 2 ? twos : 0u);
                    const uint same = cnt == 1 ? ones : cnt == 2 ? twos : cnt == 3 ? threes : fours;
                    const int i_off = int(popcount(higher | (same & less)));
                    const uint left = uint(i_off) & ~1u;
                    const uint pairWidth = left < popcount(fours) ? 4u : left < popcount(fours | threes) ? 3u
                        : left < popcount(fours | threes | twos) ? 2u : 1u;
            \(routerPackedStore.replacingOccurrences(of: "uint(tid)", with: "expert"))
                }
                for (int row = nitems + lane; row < ITEMS; row += 32) items[row] = 0;
            }
        } else {

        """

    // Both hardware IDs are nonnegative. Sub is the 0...3 word group.
    private static let routerMapping =
        routerSIMDPlan
        ? """
        const int og = int(uint(sgi) / uint(SK)), ks = int(uint(sgi) % uint(SK)), nb0 = grp * OPG + og * 8;
        const int fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
        const uint sh = (fm & 1) ? 16u : 0u;
        const int sub = (lane & 1) | ((lane >> 2) & 2), xoff = (fm >> 1) * 8;
        """
        : """
        const int og = sgi / SK, ks = sgi % SK, nb0 = grp * OPG + og * 8;
        const int qid = lane / 4, fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
        const uint sh = (fm & 1) ? 16u : 0u;
        const int sub = fn / 2, xoff = (fm / 2) * 8;
        """

    private static let fusedRouterPrefetchDecl =
        (routerSIMDPlan
            ? """
            constexpr bool SIMD_PLAN = PACK_PLAN && DESC_ITEMS && E == 128 && TOPK == 8 && (ROWS == 3 || ROWS == 4);
            alignas(16) threadgroup uint planIDs[SIMD_PLAN ? 32 : 1];
            if constexpr (!SIMD_PLAN)
            """ + "\n" : "") + """
            if (tid < E) {
                atomic_store_explicit(&mlo[tid], 0u, memory_order_relaxed);
                if constexpr (PAIRS > 32) atomic_store_explicit(&mhi[tid], 0u, memory_order_relaxed);
            }
            const bool isMMA = (sgi < NG * SK);
            \(routerMapping)
            const device uint4* wp = isMMA ? (const device uint4*)(rw + size_t(nb0 + fm) * H + sub * 8) : nullptr;
            uint4 wb[PF];
            if (isMMA) {
                #pragma unroll
                for (int p = 0; p < PF; p++) wb[p] = wp[(ks + p * SK) * 4];
            }
            """

    // Each election removes its winner, even on ties. Collect the eight
    // distinct 7-bit IDs in two words. Setting the high bit before each
    // byte subtraction prevents borrows. Cleared high bits count smaller IDs.
    private static let routerRank: String = {
        let scan = """
                    #pragma unroll
                    for (int u = 0; u < TOPK; u++) {
                        const int ew = simd_shuffle(myWin, ushort(u));
                        ascRank += (ew < myWin || (ew == myWin && u < lane)) ? 1 : 0;
                    }
            """
        guard routerSIMDPlan else { return "        int ascRank = 0;\n" + scan }
        return """
                    int ascRank = 0;
                    if constexpr (SIMD_PLAN) {
                        uint ids = uint(myWin) << (uint(lane & 3) * 8u);
                        ids |= simd_shuffle_xor(ids, ushort(1));
                        ids |= simd_shuffle_xor(ids, ushort(2));
                        const uint other = simd_shuffle_xor(ids, ushort(4));
                        const uint mine = uint(myWin) * 0x01010101u;
                        const uint hi = 0x80808080u;
                        ascRank = int(popcount(~((ids | hi) - mine) & hi)
                                    + popcount(~((other | hi) - mine) & hi));
                    } else {
            \(scan)
                    }
            """
    }()

    private static let fusedRouterTail = """
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (isMMA) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int i0 = 0; i0 < NITER; i0 += PF) {
                #pragma unroll
                for (int p = 0; p < PF; p++) {
                    const int i = i0 + p;
                    if (i < NITER) {
                        const uint4 cur = wb[p];
                        if (i + PF < NITER) wb[p] = wp[(ks + (i + PF) * SK) * 4];
                        const int s = ks + i * SK;
                        const uint4 xw = *((const threadgroup uint4*)(xs + s * 32 + xoff));
                        ink2_fr_mma_4pairs<T>(acc, cur, ushort4(xw >> sh));
                    }
                }
            }
            simdgroup_store(acc, mma_buf + (og * SK + ks) * 64, 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device atomic_float* scOut = reinterpret_cast<device atomic_float*>(logits);
        device atomic_float* selOut = reinterpret_cast<device atomic_float*>(selection);
        if (tid < OPG) {
            const int ogOut = tid >> 3, lo = tid & 7;
            float xv = mma_buf[ogOut * SK * 64 + lo * 8];
            #pragma unroll
            for (int s = 1; s < SK; s++) xv += mma_buf[(ogOut * SK + s) * 64 + lo * 8];
            const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(xv)));
            const float sc = xv < 0.0f ? y : 1.0f - y;
            const int e = grp * OPG + tid;
            atomic_store_explicit(&scOut[size_t(r) * E + e], sc, memory_order_relaxed);
            atomic_store_explicit(&selOut[size_t(r) * E + e], sc + rbias[e], memory_order_relaxed);
        }
        if (sgi == 0) simdgroup_barrier(mem_flags::mem_device);
        device atomic_uint* both = reinterpret_cast<device atomic_uint*>(counters);
        const uint totalTGs = uint(G * lr);
        if (tid == 0) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            const uint arr = atomic_fetch_add_explicit(&both[SLOT], 1u, memory_order_relaxed);
            dev_arr[0] = arr;
            if (arr == totalTGs - 1u) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                atomic_store_explicit(&both[0], 0u, memory_order_relaxed);
                atomic_store_explicit(&both[1], 0u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Only the last threadgroup to arrive builds the plan; every one reaches the clear.
        const bool last = dev_arr[0] == totalTGs - 1u;
        if (last) {
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (sgi < lr) {
                const int row = sgi;
                int e0 = lane, e1 = lane + 32, e2 = lane + 64, e3 = lane + 96;
                const size_t base = size_t(row) * E;
                const float sv0 = atomic_load_explicit(&selOut[base + e0], memory_order_relaxed);
                const float sv1 = atomic_load_explicit(&selOut[base + e1], memory_order_relaxed);
                const float sv2 = atomic_load_explicit(&selOut[base + e2], memory_order_relaxed);
                const float sv3 = atomic_load_explicit(&selOut[base + e3], memory_order_relaxed);
                float s0 = metal::isnan(sv0) ? -INFINITY : sv0, s1 = metal::isnan(sv1) ? -INFINITY : sv1;
                float s2 = metal::isnan(sv2) ? -INFINITY : sv2, s3 = metal::isnan(sv3) ? -INFINITY : sv3;
                ink2_fr_cswap(s0, s2, e0, e2); ink2_fr_cswap(s1, s3, e1, e3);
                ink2_fr_cswap(s0, s1, e0, e1); ink2_fr_cswap(s2, s3, e2, e3); ink2_fr_cswap(s1, s2, e1, e2);
                int myWin = 0;
                #pragma clang loop unroll(disable)
                for (int k = 0; k < TOPK; k++) {
                    const float top = simd_max(s0);
                    const int winner = simd_min(s0 == top ? e0 : E);
                    if (lane == k) myWin = winner;
                    if (e0 == winner) { s0 = s1; e0 = e1; s1 = s2; e1 = e2; s2 = s3; e2 = e3; s3 = -INFINITY; e3 = E; }
                }
                const float myPk = (lane < TOPK) ? atomic_load_explicit(&scOut[base + myWin], memory_order_relaxed) : 0.0f;
                float total = simd_shuffle(myPk, 0);
                #pragma unroll
                for (int k = 1; k < TOPK; k++) total += simd_shuffle(myPk, ushort(k));
                total += rparams[1];
                if constexpr (PACK_PLAN) {
            \(routerRank)
                    if (lane < TOPK) {
                        indices[row * TOPK + lane] = uint(myWin);
                        const int pair = row * TOPK + ascRank;
                        weights[pair] = myPk / total * rparams[0];
                        \(routerSIMDPlan ? "if constexpr (SIMD_PLAN) planIDs[pair] = uint(myWin); else " : "")atomic_fetch_or_explicit(&mlo[myWin], 1u << uint(pair), memory_order_relaxed);
                    }
                } else if (lane < TOPK) {
                    indices[row * TOPK + lane] = uint(myWin);
                    const int p = row * TOPK + lane;
                    if constexpr (PAIRS <= 32) {
                        atomic_fetch_or_explicit(&mlo[myWin], 1u << uint(p), memory_order_relaxed);
                    } else {
                        if (p < 32) atomic_fetch_or_explicit(&mlo[myWin], 1u << uint(p), memory_order_relaxed);
                        else atomic_fetch_or_explicit(&mhi[myWin], 1u << uint(p - 32), memory_order_relaxed);
                    }
                    weights[row * TOPK + lane] = myPk / total * rparams[0];
                }
            } else if (sgi < ROWS && lane < TOPK) {
                indices[sgi * TOPK + lane] = 0u; weights[sgi * TOPK + lane] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            \(routerSIMDPlan ? routerPlanFinish : "")const uint m0 = tid < E ? atomic_load_explicit(&mlo[tid], memory_order_relaxed) : 0u;
            const uint m1 = (!PACK_PLAN && PAIRS > 32 && tid < E) ? atomic_load_explicit(&mhi[tid], memory_order_relaxed) : 0u;
            const int cnt = int(popcount(m0)) + ((!PACK_PLAN && PAIRS > 32) ? int(popcount(m1)) : 0);
            const int p_ex = PACK_PLAN ? 0 : simd_prefix_exclusive_sum(cnt);
            int p_off = p_ex, i_off = 0, nitems = 0;
            // Effective number of pairs for a DT16 half. Adjacent active items
            // share a loop count when the list is sorted by decreasing size.
            uint pairWidth = uint(cnt);
            if constexpr (DESC_ITEMS) {
                const int bkt = (cnt >= 4) ? 0 : (cnt == 3 ? 1 : (cnt == 2 ? 2 : 3));
                const uint bmask = (tid < E && cnt > 0) ? (1u << uint(bkt * 8)) : 0u;
                const uint bex = simd_prefix_exclusive_sum(bmask);
                if (sgi < 4 && lane == 31) {
                    if constexpr (!PACK_PLAN) sgp[sgi] = p_ex + cnt;
                    sgi_cnt[sgi] = int(bex + bmask);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint bprev = 0u, btot = 0u;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    if constexpr (!PACK_PLAN) p_off += (s < sgi) ? sgp[s] : 0;
                    const uint sv = uint(sgi_cnt[s]);
                    bprev += (s < sgi) ? sv : 0u;
                    btot += sv;
                }
                const uint c0 = btot & 0xFFu, c1 = (btot >> 8) & 0xFFu;
                const uint c2 = (btot >> 16) & 0xFFu, c3 = (btot >> 24) & 0xFFu;
                nitems = int(c0 + c1 + c2 + c3);
                const uint bbase = (bkt == 0) ? 0u : (bkt == 1 ? c0 : (bkt == 2 ? (c0 + c1) : (c0 + c1 + c2)));
                i_off = int(bbase + (((bprev + bex) >> uint(bkt * 8)) & 0xFFu));
                if constexpr (PACK_PLAN && ROWS == 3 && TOPK == 8) {
                    const uint left = uint(i_off) & ~1u;
                    pairWidth = left < c1 ? 3u : (left < c1 + c2 ? 2u : 1u);
                } else if constexpr (PACK_PLAN && ROWS == 4) {
                    const uint left = uint(i_off) & ~1u;
                    pairWidth = left < c0 ? 4u : (left < c0 + c1 ? 3u : (left < c0 + c1 + c2 ? 2u : 1u));
                }
            } else {
                const int act = cnt > 0 ? 1 : 0;
                const int i_ex = simd_prefix_exclusive_sum(act);
                if (sgi < 4 && lane == 31) {
                    if constexpr (!PACK_PLAN) sgp[sgi] = p_ex + cnt;
                    sgi_cnt[sgi] = i_ex + act;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                i_off = i_ex;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    if constexpr (!PACK_PLAN) p_off += (s < sgi) ? sgp[s] : 0;
                    i_off += (s < sgi) ? sgi_cnt[s] : 0;
                    nitems += sgi_cnt[s];
                }
            }
            if constexpr (PACK_PLAN) {
                (void)order;
                if (tid < E && cnt > 0) {
            \(routerPackedStore)
                }
                for (int row = nitems + tid; row < ITEMS; row += NT) {
                    items[row] = 0;
                }
            } else {
                if (tid < E && cnt > 0) {
                    items[i_off * 3 + 0] = tid; items[i_off * 3 + 1] = p_off; items[i_off * 3 + 2] = cnt;
                    int at = p_off;
                    uint mm = m0;
                    while (mm != 0u) { order[at++] = int(ctz(mm)); mm &= mm - 1u; }
                    if constexpr (PAIRS > 32) {
                        mm = m1;
                        while (mm != 0u) { order[at++] = 32 + int(ctz(mm)); mm &= mm - 1u; }
                    }
                }
                for (int row = nitems + tid; row < ITEMS; row += NT) {
                    items[row * 3 + 0] = -1; items[row * 3 + 1] = 0; items[row * 3 + 2] = 0;
                }
            }
        \(routerSIMDPlan ? "}\n" : "")}
        \(fusedMlpRouterClear)
        """

    /// Fused (post-attention conv or given residual) + block-residual mix + MLP RMSNorm +
    /// multi-row router + expert plan for non-gate visits (`ROWS = 2..8`, `E = 128`, `SK = 8`).
    private static func mixNormRouterKernel(
        convolved: Bool, hoist: Bool = false, deferLiveRows: Bool = false
    ) -> MLXFast.MLXFastKernel {
        let partialInputs = convolved ? ["a", "ap", "cw", "hid"] : ["p"]
        let middleInputs =
            ["b0", "b1", "b2", "b3", "b4", "b5", "qy", "nw0", "prm"]
            + (convolved ? ["lp", "liveRows"] : ["liveRows"])
            + ["rw", "rbias", "rparams", "counters"]
        let outputs =
            ["mlpOut"] + (convolved ? ["res", "an"] : [])
            + ["indices", "weights", "selection", "logits", "items", "order"]
        return MLXFast.metalKernel(
            name: (convolved ? "inkling2_mix_conv_norm_router" : "inkling2_mix_given_norm_router")
                + (hoist ? (deferLiveRows ? "_h2" : "_h") : "") + routerPlanSuffix,
            inputNames: partialInputs + middleInputs,
            outputNames: outputs,
            source: mixNormRouterSource(
                convolved: convolved, hoist: hoist, deferLiveRows: deferLiveRows),
            header: fusedMlpRouterHeader,
            ensureRowContiguous: !convolved,
            mutableInputs: ["counters"])
    }

    static func mixNormRouterSource(convolved: Bool, hoist: Bool, deferLiveRows: Bool) -> String {
        let partialSrc: String
        if convolved {
            var conv = replacingOnce(
                mixPartialConvolved, "res[size_t(r) * H + e] = v;",
                "if (writer) { res[size_t(r) * H + e] = v; }")
            conv = replacingOnce(
                conv, "if (CAP || t == L - 1) {", "if (writer && (CAP || t == L - 1)) {")
            partialSrc = conv
        } else {
            partialSrc = mixPartialGiven
        }
        let head = """
            constexpr int NT = 1024, NSGP = NT / 32, EPT = (H + NT - 1) / NT;
            constexpr int RSTR = NSGP + 1, G = E / OPG, NG = OPG / 8, PAIRS = ROWS * TOPK;
            constexpr int NITER = (H / 32) / SK, PF = NITER < 3 ? NITER : 3;
            alignas(16) threadgroup uint4 xs4[(H * sizeof(T) + 15) / 16];
            alignas(16) threadgroup float red[S * RSTR + S + 4];
            alignas(16) threadgroup float mma_buf[NG * SK * 64];
            alignas(16) threadgroup uint dev_arr[1];
            alignas(16) threadgroup atomic_uint mlo[E];
            alignas(16) threadgroup atomic_uint mhi[PAIRS > 32 ? E : 1];
            alignas(16) threadgroup int sgp[4];
            alignas(16) threadgroup int sgi_cnt[4];
            const int tid = int(thread_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int sgi = int(simdgroup_index_in_threadgroup);
            const int grp = int(threadgroup_position_in_grid.x);
            const int r = int(threadgroup_position_in_grid.y);
            const int lr = min(ROWS, max(1, liveRows[0]));
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (r >= lr) return;
            threadgroup T* xs = (threadgroup T*)xs4;
            const bool writer = (grp == 0);
            const float eps = prm[0], rinv = 1.0f / float(H);
            const size_t rH = size_t(r) * H;
            float st[S][EPT];
            """
        let body = """
            #pragma unroll
            for (int s = 0; s < S - 1; s++) {
                const device T* bs = (s == 0 ? b0 : s == 1 ? b1 : s == 2 ? b2 : s == 3 ? b3
                    : s == 4 ? b4 : b5) + rH;
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    st[s][i] = e < H ? float(bs[e]) : 0.0f;
                }
            }
            float mv[EPT];
            if constexpr (NQ == 0) {
                #pragma unroll
                for (int i = 0; i < EPT; i++) mv[i] = st[S - 1][i];
            } else {
                #pragma unroll
                for (int s = 0; s < S; s++) {
                    float a = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < EPT; i++) a = fma(st[s][i], st[s][i], a);
                    a = ink2_simd_total(a);
                    if (lane == 0) red[s * RSTR + sgi] = a;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < S) {
                    float t = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < NSGP; s++) t += red[tid * RSTR + s];
                    red[S * RSTR + tid] = metal::precise::rsqrt(t * rinv + 1e-6f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float qv[EPT];
                #pragma unroll
                for (int i = 0; i < EPT; i++) { const int e = tid + NT * i; qv[i] = e < H ? qy[e] : 0.0f; }
                #pragma unroll
                for (int s = 0; s < S; s++) {
                    const float scale = red[S * RSTR + s];
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < EPT; i++) { st[s][i] *= scale; d = fma(st[s][i], qv[i], d); }
                    d = ink2_simd_total(d);
                    if (lane == 0) red[s * RSTR + sgi] = d;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sgi == 0 && lane < S) {
                    float t = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < NSGP; s++) t += red[lane * RSTR + s];
                    t *= metal::precise::rsqrt(float(H));
                    float mx = t;
                    #pragma unroll
                    for (int k = 0; k < S; k++) mx = max(mx, simd_shuffle(t, ushort(k)));
                    const float ex = metal::precise::exp(t - mx);
                    float tot = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < S; k++) tot += simd_shuffle(ex, ushort(k));
                    red[S * RSTR + lane] = ex / tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float ws[S];
                #pragma unroll
                for (int s = 0; s < S; s++) ws[s] = red[S * RSTR + s];
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    float v = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < S; s++) v = fma(ws[s], st[s][i], v);
                    mv[i] = v;
                }
            }
            """ + "\n" + fusedRouterPrefetchDecl + "\n" + """
                float ns = 0.0f;
                #pragma unroll
                for (int i = 0; i < EPT; i++) ns = fma(mv[i], mv[i], ns);
                ns = ink2_simd_total(ns);
                if (lane == 0) red[sgi] = ns;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float nscale = 0.0f;
                if (lane == 0) {
                    float t = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < NSGP; s++) t += red[s];
                    nscale = metal::precise::rsqrt(t * rinv + eps);
                }
                nscale = simd_broadcast_first(nscale);
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    if (e < H) {
                        const T xv = static_cast<T>(float(nw0[e]) * (mv[i] * nscale));
                        xs[e] = xv;
                        if (writer) mlpOut[rH + e] = xv;
                    }
                }
                """
        var hd = head
        var bd = body
        var tl = fusedRouterTail
        if hoist {
            // `SK_HOIST & 4`: router weight prefetch, queries and norm weights before the row mix.
            bd = replacingOnce(bd, fusedRouterPrefetchDecl, "")
            bd = replacingOnce(bd, "qv[i] = e < H ? qy[e] : 0.0f;", "qv[i] = qvh[i];")
            bd = replacingOnce(bd, "float(nw0[e])", "nwh[i]")
            hd +=
                "\n" + fusedRouterPrefetchDecl + "\n" + """
                    float qvh[EPT], nwh[EPT];
                    #pragma unroll
                    for (int i = 0; i < EPT; i++) {
                        const int e = tid + NT * i;
                        qvh[i] = 0.0f;
                        if constexpr (NQ != 0) { qvh[i] = e < H ? float(qy[e]) : 0.0f; }
                        nwh[i] = e < H ? float(nw0[e]) : 0.0f;
                    }
                    """
            if deferLiveRows {
                // `SK_HOIST & 64` Wave-2: defer liveRows[0] below wb/qvh/nwh/rbi/p/b0..b5 & hoist rbias.
                hd = replacingOnce(
                    hd,
                    "const int lr = min(ROWS, max(1, liveRows[0]));\n" + wholeGroupReturnNote
                        + "\nif (r >= lr) return;\n", "")
                hd = replacingOnce(
                    hd, "const size_t rH = size_t(r) * H;",
                    "const size_t rH = size_t(r) * H;\nconst float rbi = tid < OPG ? rbias[grp * OPG + tid] : 0.0f;"
                )
                bd = replacingOnce(
                    bd, "float mv[EPT];",
                    "const int lr = min(ROWS, max(1, liveRows[0]));\n" + fusedMlpRouterDeadRowExit
                        + "float mv[EPT];")
                tl = replacingOnce(
                    tl,
                    "atomic_store_explicit(&selOut[size_t(r) * E + e], sc + rbias[e], memory_order_relaxed);",
                    "atomic_store_explicit(&selOut[size_t(r) * E + e], sc + rbi, memory_order_relaxed);"
                )
            }
        }
        return hd + "\n" + partialSrc + "\n" + bd + "\n" + tl
    }

    private static let mixConvNormRouterKernel = mixNormRouterKernel(convolved: true)
    private static let mixGivenNormRouterKernel = mixNormRouterKernel(convolved: false)
    private static let mixGivenNormRouterHoistKernel = mixNormRouterKernel(
        convolved: false, hoist: true)
    private static let mixGivenNormRouterHoistV2Kernel = mixNormRouterKernel(
        convolved: false, hoist: true, deferLiveRows: true)

    /// Fused `gate_tail_scale_reduce` + multi-row router + expert plan for MLP message-gate visits
    /// (`ROWS = 2..8`, `E = 128`, `SK = 8`): eliminates the standalone `gate_tail_scale_reduce`
    /// launch and `mlpInput` DRAM round-trip before the router (`36 GPR g17s, 0 B spill`).
    private static let gateTailScaleRouterKernel = MLXFast.metalKernel(
        name: "inkling2_gate_tail_scale_router" + routerPlanSuffix,
        inputNames: ["vals", "nw", "prm", "liveRows", "rw", "rbias", "rparams", "counters"],
        outputNames: ["mlpOut", "indices", "weights", "selection", "logits", "items", "order"],
        source: gateTailScaleRouterSource,
        header: fusedMlpRouterHeader,
        mutableInputs: ["counters"])

    static var gateTailScaleRouterSource: String {
        gateTailScaleRouterBody + "\n" + fusedRouterPrefetchDecl + "\n" + fusedRouterTail
    }

    /// `SK_HOIST & 2`: router weight prefetch, row values and norm weights issued before the
    /// live-row read and the row reduction (same reduction order, same products).
    private static let gateTailScaleRouterHoistKernel = MLXFast.metalKernel(
        name: "inkling2_gate_tail_scale_router_h" + routerPlanSuffix,
        inputNames: ["vals", "nw", "prm", "liveRows", "rw", "rbias", "rparams", "counters"],
        outputNames: ["mlpOut", "indices", "weights", "selection", "logits", "items", "order"],
        source: gateTailScaleRouterHoistSource,
        header: fusedMlpRouterHeader,
        mutableInputs: ["counters"])

    /// `SK_HOIST & 64` Wave-2 `gate_tail_scale_router`: additionally hoists `rbias[e]` and `prm[0]`
    /// before `liveRows[0]` & barrier (`53 GPR / 0 B spill` on `g17s`, 0-ULP identical).
    private static let gateTailScaleRouterHoistV2Kernel = MLXFast.metalKernel(
        name: "inkling2_gate_tail_scale_router_h2" + routerPlanSuffix,
        inputNames: ["vals", "nw", "prm", "liveRows", "rw", "rbias", "rparams", "counters"],
        outputNames: ["mlpOut", "indices", "weights", "selection", "logits", "items", "order"],
        source: gateTailScaleRouterHoistV2Source,
        header: fusedMlpRouterHeader,
        mutableInputs: ["counters"])

    static var gateTailScaleRouterHoistV2Source: String {
        var s = gateTailScaleRouterHoistSource
        s = replacingOnce(
            s, "const size_t rH = size_t(r) * H;",
            "const size_t rH = size_t(r) * H;\n            const float rbi = tid < OPG ? rbias[grp * OPG + tid] : 0.0f;\n            const float epsH = prm[0];"
        )
        s = replacingOnce(
            s, "red[NSGP] = metal::precise::rsqrt(t / float(H) + prm[0]);",
            "red[NSGP] = metal::precise::rsqrt(t / float(H) + epsH);")
        s = replacingOnce(
            s,
            "atomic_store_explicit(&selOut[size_t(r) * E + e], sc + rbias[e], memory_order_relaxed);",
            "atomic_store_explicit(&selOut[size_t(r) * E + e], sc + rbi, memory_order_relaxed);"
        )
        return s
    }

    static var gateTailScaleRouterHoistSource: String {
        var h = replacingOnce(
            gateTailScaleRouterBody,
            """
            const int lr = min(ROWS, max(1, liveRows[0]));
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (r >= lr) return;
            threadgroup T* xs = (threadgroup T*)xs4;
            const bool writer = (grp == 0);
            const size_t rH = size_t(r) * H;
            float vs[EPT], ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                if (e < H) { const float v = vals[rH + e]; vs[i] = v; ss = fma(v, v, ss); } else vs[i] = 0.0f;
            }
            """,
            """
            threadgroup T* xs = (threadgroup T*)xs4;
            const bool writer = (grp == 0);
            const size_t rH = size_t(r) * H;
            """ + "\n" + fusedRouterPrefetchDecl + "\n" + """
                float vs[EPT], nwv[EPT], ss = 0.0f;
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    vs[i] = e < H ? vals[rH + e] : 0.0f;
                    nwv[i] = e < H ? float(nw[e]) : 0.0f;
                }
                const int lr = min(ROWS, max(1, liveRows[0]));
                """ + "\n" + fusedMlpRouterDeadRowExit + """
                    #pragma unroll
                    for (int i = 0; i < EPT; i++) {
                        const int e = tid + NT * i;
                        if (e < H) ss = fma(vs[i], vs[i], ss);
                    }
                    """)
        h = replacingOnce(
            h, "const T xv = static_cast<T>(float(nw[e]) * (vs[i] * scale));",
            "const T xv = static_cast<T>(nwv[i] * (vs[i] * scale));")
        return h + "\n" + fusedRouterTail
    }

    private static let gateTailScaleRouterBody = """
        constexpr int NT = 1024, NSGP = NT / 32, EPT = (H + NT - 1) / NT;
        constexpr int G = E / OPG, NG = OPG / 8, PAIRS = ROWS * TOPK;
        constexpr int NITER = (H / 32) / SK, PF = NITER < 3 ? NITER : 3;
        alignas(16) threadgroup uint4 xs4[(H * sizeof(T) + 15) / 16];
        alignas(16) threadgroup float red[NSGP + 1];
        alignas(16) threadgroup float mma_buf[NG * SK * 64];
        alignas(16) threadgroup uint dev_arr[1];
        alignas(16) threadgroup atomic_uint mlo[E];
        alignas(16) threadgroup atomic_uint mhi[PAIRS > 32 ? E : 1];
        alignas(16) threadgroup int sgp[4];
        alignas(16) threadgroup int sgi_cnt[4];
        const int tid = int(thread_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int sgi = int(simdgroup_index_in_threadgroup);
        const int grp = int(threadgroup_position_in_grid.x);
        const int r = int(threadgroup_position_in_grid.y);
        const int lr = min(ROWS, max(1, liveRows[0]));
        // The whole threadgroup returns here, before it uses threadgroup memory.
        if (r >= lr) return;
        threadgroup T* xs = (threadgroup T*)xs4;
        const bool writer = (grp == 0);
        const size_t rH = size_t(r) * H;
        float vs[EPT], ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < EPT; i++) {
            const int e = tid + NT * i;
            if (e < H) { const float v = vals[rH + e]; vs[i] = v; ss = fma(v, v, ss); } else vs[i] = 0.0f;
        }
        ss = ink2_simd_total(ss);
        if (lane == 0) red[sgi] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float t = 0.0f;
            #pragma unroll
            for (int s = 0; s < NSGP; s++) t += red[s];
            red[NSGP] = metal::precise::rsqrt(t / float(H) + prm[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float scale = red[NSGP];
        #pragma unroll
        for (int i = 0; i < EPT; i++) {
            const int e = tid + NT * i;
            if (e < H) {
                const T xv = static_cast<T>(float(nw[e]) * (vs[i] * scale));
                xs[e] = xv;
                if (writer) mlpOut[rH + e] = xv;
            }
        }
        """

    private static let gateTailScaleReduceKernel = gateTailScaleReduce(projectionPairs: false)
    private static let pairedProjectionScaleKernel = gateTailScaleReduce(projectionPairs: true)
    private static let gateTailScaleReduceHoistKernel = gateTailScaleReduce(
        projectionPairs: false, hoist: true)
    private static let pairedProjectionScaleHoistKernel = gateTailScaleReduce(
        projectionPairs: true, hoist: true)
    private static let pairedProjectionScaleOnlyKernel = gateTailScaleReduce(
        projectionPairs: true, pairsOnly: true)
    private static let pairedProjectionScaleHoistOnlyKernel = gateTailScaleReduce(
        projectionPairs: true, pairsOnly: true, hoist: true)

    /// `DARKBLOOM_INKLING2_SCALE_NW_FIRST` (default 1): `inkling2_gate_tail_scale_reduce(_pairs)`
    /// reads each thread's norm weights (an input) with its `vals` before the row sum instead of
    /// one at a time behind its own `out`/`packedX` stores (same element type: may alias), a chain
    /// of three dependent load round trips after the sum. Same values, same expressions, same
    /// stores. 0 = record.
    static let scaleReduceNwFirst = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_SCALE_NW_FIRST", default: true)

    private static func gateTailScaleReduce(
        projectionPairs: Bool, pairsOnly: Bool = false, hoist: Bool = false
    ) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: "inkling2_gate_tail_scale_reduce"
                + (projectionPairs ? (pairsOnly ? "_pairsonly" : "_pairs") : "")
                + (hoist ? "_h" : ""),
            inputNames: ["vals", "nw0", "nw1", "nw2", "prm", "liveRows"],
            outputNames: pairsOnly
                ? ["packedX"] : (projectionPairs ? ["out", "packedX"] : ["out"]),
            source: gateTailScaleReduceSource(
                projectionPairs: projectionPairs, pairsOnly: pairsOnly, hoist: hoist,
                nwFirst: scaleReduceNwFirst),
            header: rowHeader + (projectionPairs ? "\n" + projectionPairHeader : ""))
    }

    static func gateTailScaleReduceSource(
        projectionPairs: Bool, pairsOnly: Bool, hoist: Bool, nwFirst: Bool
    ) -> String {
        let outStore = pairsOnly ? "" : "        out[row * H + e] = value;\n"
        let baseSrc = """
            constexpr int NT = 1024, NSGP = NT / 32, EPT = (H + NT - 1) / NT;
            alignas(16) threadgroup float red[NSGP + 1];
            const int tid = int(thread_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
            const int sgi = int(simdgroup_index_in_threadgroup), r = int(threadgroup_position_in_grid.x);
            const int g = int(threadgroup_position_in_grid.y), rowsTotal = int(threadgroups_per_grid.x);
            const int live = min(rowsTotal, max(1, liveRows[0]));
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (r >= live) return;
            const device NWT* nw = g == 0 ? nw0 : g == 1 ? nw1 : nw2;
            const size_t row = size_t(g) * rowsTotal + r;
            float vs[EPT], ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                if (e < H) { const float v = vals[row * H + e]; vs[i] = v; ss = fma(v, v, ss); } else vs[i] = 0.0f;
            }
            ss = ink2_simd_total(ss);
            if (lane == 0) red[sgi] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float scale = 0.0f;
            if (lane == 0) {
                float t = 0.0f;
                #pragma unroll
                for (int s = 0; s < NSGP; s++) t += red[s];
                scale = metal::precise::rsqrt(t / float(H) + prm[0]);
            }
            scale = simd_broadcast_first(scale);
            #pragma unroll
            for (int i = 0; i < EPT; i++) {
                const int e = tid + NT * i;
                if (e < H) {
                    const T value = static_cast<T>(float(nw[e]) * (vs[i] * scale));
            \(outStore)#ifdef INK2_PROJECTION_PAIRS
                    ink2_store_projection_pair(packedX, size_t(g), H, r, live, e, value);
            #endif
                }
            }
            threadgroup_clear(uint(tid), uint(NT), red);
            """
        var bodySrc = baseSrc
        if hoist {
            // `SK_HOIST & 16`: twin of SK_HOIST & 2 — issue vals, nw, prm[0] before liveRows & barrier.
            bodySrc = replacingOnce(
                bodySrc,
                """
                const int live = min(rowsTotal, max(1, liveRows[0]));
                // The whole threadgroup returns here, before it uses threadgroup memory.
                if (r >= live) return;
                const device NWT* nw = g == 0 ? nw0 : g == 1 ? nw1 : nw2;
                const size_t row = size_t(g) * rowsTotal + r;
                float vs[EPT], ss = 0.0f;
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    if (e < H) { const float v = vals[row * H + e]; vs[i] = v; ss = fma(v, v, ss); } else vs[i] = 0.0f;
                }
                """,
                """
                const device NWT* nw = g == 0 ? nw0 : g == 1 ? nw1 : nw2;
                const size_t row = size_t(g) * rowsTotal + r;
                float vs[EPT], nwv[EPT], ss = 0.0f;
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    vs[i] = e < H ? vals[row * H + e] : 0.0f;
                    nwv[i] = e < H ? float(nw[e]) : 0.0f;
                }
                const float eps = prm[0];
                const int live = min(rowsTotal, max(1, liveRows[0]));
                // The whole threadgroup returns here, before it uses threadgroup memory.
                if (r >= live) return;
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    if (e < H) ss = fma(vs[i], vs[i], ss);
                }
                """)
            bodySrc = replacingOnce(
                bodySrc, "scale = metal::precise::rsqrt(t / float(H) + prm[0]);",
                "scale = metal::precise::rsqrt(t / float(H) + eps);")
            bodySrc = replacingOnce(
                bodySrc, "const T value = static_cast<T>(float(nw[e]) * (vs[i] * scale));",
                "const T value = static_cast<T>(nwv[i] * (vs[i] * scale));")
        } else if nwFirst {
            bodySrc = replacingOnce(
                bodySrc,
                """
                float vs[EPT], ss = 0.0f;
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    if (e < H) { const float v = vals[row * H + e]; vs[i] = v; ss = fma(v, v, ss); } else vs[i] = 0.0f;
                }
                """,
                """
                float vs[EPT], ss = 0.0f;
                NWT nv[EPT];
                #pragma unroll
                for (int i = 0; i < EPT; i++) {
                    const int e = tid + NT * i;
                    if (e < H) { const float v = vals[row * H + e]; vs[i] = v; nv[i] = nw[e]; ss = fma(v, v, ss); } else { vs[i] = 0.0f; nv[i] = NWT(0); }
                }
                """)
            bodySrc = replacingOnce(
                bodySrc, "const T value = static_cast<T>(float(nw[e]) * (vs[i] * scale));",
                "const T value = static_cast<T>(float(nv[i]) * (vs[i] * scale));")
        }
        return (projectionPairs ? "#define INK2_PROJECTION_PAIRS 1\n" : "") + bodySrc
    }

    private static let gateTailScaleKernel = MLXFast.metalKernel(
        name: "inkling2_gate_tail_scale",
        inputNames: ["vals", "parts", "nw0", "nw1", "nw2", "prm"],
        outputNames: ["out"],
        source: """
            constexpr int HP = (H + 255) / 256 * 256;
            const int gid = int(thread_position_in_grid.x), r = gid / HP, e = gid % HP;
            const int g = int(thread_position_in_grid.y), rowsTotal = int(threads_per_grid.x) / HP;
            const device NWT* nw = g == 0 ? nw0 : g == 1 ? nw1 : nw2;
            const size_t row = size_t(g) * rowsTotal + r;
            float scale = 0.0f;
            if (thread_index_in_simdgroup == 0) {
                float t = 0.0f;
                for (int s = 0; s < 32; s++) t += parts[row * 32 + s];
                scale = metal::precise::rsqrt(t / float(H) + prm[0]);
            }
            scale = simd_broadcast(scale, 0);
            if (e < H) out[row * H + e] = static_cast<T>(float(nw[e]) * (vals[row * H + e] * scale));
            """,
        header: rowHeader)

    /// Attention inputs of one layer application from its projections `p`
    /// (`[R, NTOT]`): scaled L2-clipped queries and relative states (times
    /// the log scale on full layers), K/V short convolutions (static, or
    /// dynamic with the projected per-token taps) with the key L2 clip and
    /// the value RMS norm per head, sinks, and the K/V conv states after the
    /// step. One simdgroup per (token, unit): query heads, key heads, value
    /// heads, then relative-state heads (the first also copies the sinks).
    static let attentionPrepKernel = MLXFast.metalKernel(
        name: "inkling2_attention_prep",
        inputNames: ["p", "qs", "rsc", "kw", "vw", "kp", "vp", "pos", "prm", "lp", "liveRows"],
        outputNames: ["q", "k", "v", "rs", "sk", "cn"],
        source: """
            constexpr int DPL = (D + 31) / 32;
            constexpr int RPL = (DR + 31) / 32;
            constexpr int C = KVH * D;
            const int lane = int(thread_index_in_simdgroup);
            const int u = int(threadgroup_position_in_grid.y);
            const int r = int(threadgroup_position_in_grid.z);
            if (r >= max(1, liveRows[0])) {
                if (u < HEADS) {
                    for (int i = 0; i < DPL; i++) {
                        const int d = lane + 32 * i;
                        if (d < D) q[(size_t(r) * HEADS + u) * D + d] = T(0);
                    }
                } else if (u < HEADS + 2 * KVH) {
                    const bool isKey = u < HEADS + KVH;
                    const int kh = isKey ? u - HEADS : u - HEADS - KVH;
                    const int L = LC > 0 ? LC : int(lp[0]);
                    const int b = LC == 1 ? r : r / L;
                    const int t = LC == 1 ? 0 : r % L;
                    const bool doCap = CAP || t == L - 1;
                    const size_t cnBase =
                        size_t(CAP ? r : b) * (KS - 1) * (2 * C) + (isKey ? 0 : C) + kh * D;
                    for (int i = 0; i < DPL; i++) {
                        const int d = lane + 32 * i;
                        if (d < D) {
                            const size_t at = (size_t(r) * KVH + kh) * D + d;
                            if (isKey) k[at] = T(0); else v[at] = T(0);
                            if (doCap) {
                                for (int s = 0; s < KS - 1; s++) {
                                    cn[cnBase + size_t(s) * (2 * C) + d] = T(0);
                                }
                            }
                        }
                    }
                } else if constexpr (DR <= 16) {
                    const int pair = u - HEADS - 2 * KVH;
                    const int hl = lane & 15, h = pair * 2 + (lane >> 4);
                    if (h < HEADS && hl < DR) rs[(size_t(r) * HEADS + h) * DR + hl] = T(0);
                    if (pair == 0) { for (int j = lane; j < HEADS; j += 32) sk[size_t(r) * HEADS + j] = T(0); }
                } else {
                    const int h = u - HEADS - 2 * KVH;
                    for (int i = 0; i < RPL; i++) {
                        const int d = lane + 32 * i;
                        if (d < DR) rs[(size_t(r) * HEADS + h) * DR + d] = T(0);
                    }
                    if (h == 0) { for (int j = lane; j < HEADS; j += 32) sk[size_t(r) * HEADS + j] = T(0); }
                }
                return;
            }
            // Tokens per row: compile-time 1 for decode rows (LC = 1), else a
            // runtime value (one library for every verify-window size).
            const int L = LC > 0 ? LC : int(lp[0]);
            const int b = LC == 1 ? r : r / L;
            const int t = LC == 1 ? 0 : r % L;
            const bool sib = (LC != 1 && (L == 3 || L == 4) && lp[1] != 0.0f);
            const int te = (sib && t == L - 1) ? min(int(lp[1]), L - 2) : t;
            const device T* pr = p + size_t(r) * NTOT;
            if (u < HEADS) {
                const int h = u;
                float tau = 1.0f;
                if constexpr (FULL) {
                    const int pr0 = pos_shape[0] == 1 ? 0 : b;
                    const float ratio =
                        (float(pos[pr0 * pos_strides[0] + te * pos_strides[1]]) + 1.0f) / prm[3];
                    tau = 1.0f + prm[4] * metal::precise::log(max(ratio, 1.0f));
                }
                const device T* pq = pr + QO + h * D;
                const device T* pqs = qs + h * D;
                float qv[DPL];
                float ss = 0.0f;
                #pragma unroll
                for (int i = 0; i < DPL; i++) {
                    const int d = lane + 32 * i;
                    qv[i] = d < D ? float(pq[d]) * float(pqs[d]) : 0.0f;
                    ss = fma(qv[i], qv[i], ss);
                }
                ss = simd_shuffle(ink2_simd_total(ss), 0);
                const float f = min(prm[0] / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
                device T* qout = q + (size_t(r) * HEADS + h) * D;
                #pragma unroll
                for (int i = 0; i < DPL; i++) {
                    const int d = lane + 32 * i;
                    if (d < D) {
                        const float c = RR ? float(static_cast<T>(qv[i] * f)) : qv[i] * f;
                        qout[d] = static_cast<T>(c * tau);
                    }
                }
            } else if (u < HEADS + 2 * KVH) {
                const bool isKey = u < HEADS + KVH;
                const int kh = isKey ? u - HEADS : u - HEADS - KVH;
                const int off = isKey ? KO : VO;
                const int doff = isKey ? KDO : VDO;
                const device float* cw = isKey ? kw : vw;
                const device T* prev = isKey ? kp : vp;
                // States may be column views of a packed [B, KS - 1, 2C] array.
                const int64_t ps0 = isKey ? kp_strides[0] : vp_strides[0];
                const int64_t ps1 = isKey ? kp_strides[1] : vp_strides[1];
                const int64_t ps2 = isKey ? kp_strides[2] : vp_strides[2];
                const float denom = metal::precise::sqrt(float(FULL ? (2 * KS + 1) : (KS + 1)));
                const bool doCap = CAP || t == L - 1;
                const int c0 = kh * D;
                const size_t cnBase = size_t(CAP ? r : b) * (KS - 1) * (2 * C) + (isKey ? 0 : C);
                float y[DPL];
                float ss = 0.0f;
                if constexpr (KS == 4) {
                    const device T* pNow = pr + off + c0;
                    const int64_t pb0 = b * ps0 + c0 * ps2;
                    const bool u1 = (LC != 1 && te >= 1), u2 = (LC != 1 && te >= 2), u3 = (LC != 1 && te >= 3);
                    const device T* s1 = u1 ? (p + size_t(b * L + te - 1) * NTOT + off + c0) : (prev + pb0 + (te + 2) * ps1);
                    const device T* s2 = u2 ? (p + size_t(b * L + te - 2) * NTOT + off + c0) : (prev + pb0 + (te + 1) * ps1);
                    const device T* s3 = u3 ? (p + size_t(b * L + te - 3) * NTOT + off + c0) : (prev + pb0 + te * ps1);
                    const int64_t st1 = u1 ? 1 : ps2, st2 = u2 ? 1 : ps2, st3 = u3 ? 1 : ps2;
                    const size_t cnOff = cnBase + c0;
                    if constexpr (FULL) {
                        const float dt0 = float(pr[doff + kh * 4 + 0]);
                        const float dt1 = float(pr[doff + kh * 4 + 1]);
                        const float dt2 = float(pr[doff + kh * 4 + 2]);
                        const float dt3 = float(pr[doff + kh * 4 + 3]);
                        const device float* cw0 = cw + 0 * C + c0;
                        const device float* cw1 = cw + 1 * C + c0;
                        const device float* cw2 = cw + 2 * C + c0;
                        const device float* cw3 = cw + 3 * C + c0;
                        #pragma unroll
                        for (int i = 0; i < DPL; i++) {
                            const int d = lane + 32 * i;
                            if (d >= D) { y[i] = 0.0f; continue; }
                            const T now_t = pNow[d];
                            const T h1 = s1[d * st1];
                            const T h2 = s2[d * st2];
                            const T h3 = s3[d * st3];
                            if (doCap) {
                                cn[cnOff + 2 * (2 * C) + d] = now_t;
                                cn[cnOff + 1 * (2 * C) + d] = h1;
                                cn[cnOff + 0 * (2 * C) + d] = h2;
                            }
                            const float now = float(now_t);
                            float acc = fma(now, cw0[d] + dt0, 0.0f);
                            acc = fma(float(h1), cw1[d] + dt1, acc);
                            acc = fma(float(h2), cw2[d] + dt2, acc);
                            acc = fma(float(h3), cw3[d] + dt3, acc);
                            float yi = (acc + now) / denom;
                            if (RR) yi = float(static_cast<T>(yi));
                            y[i] = yi;
                            ss = fma(yi, yi, ss);
                        }
                    } else {
                        const device float4* cw4 = ((const device float4*)cw) + c0;
                        #pragma unroll
                        for (int i = 0; i < DPL; i++) {
                            const int d = lane + 32 * i;
                            if (d >= D) { y[i] = 0.0f; continue; }
                            const float4 c4 = cw4[d];
                            const T now_t = pNow[d];
                            const T h0 = s3[d * st3];
                            const T h1 = s2[d * st2];
                            const T h2 = s1[d * st1];
                            if (doCap) {
                                cn[cnOff + 0 * (2 * C) + d] = h1;
                                cn[cnOff + 1 * (2 * C) + d] = h2;
                                cn[cnOff + 2 * (2 * C) + d] = now_t;
                            }
                            const float now = float(now_t);
                            float acc = fma(float(h0), c4.x, 0.0f);
                            acc = fma(float(h1), c4.y, acc);
                            acc = fma(float(h2), c4.z, acc);
                            acc = fma(now, c4.w, acc);
                            float yi = (acc + now) / denom;
                            if (RR) yi = float(static_cast<T>(yi));
                            y[i] = yi;
                            ss = fma(yi, yi, ss);
                        }
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (int i = 0; i < DPL; i++) {
                        const int d = lane + 32 * i;
                        if (d >= D) { y[i] = 0.0f; continue; }
                        const int c = c0 + d;
                        const T now_t = pr[off + c];
                        const float now = float(now_t);
                        float acc = 0.0f;
                        if (FULL) {
                            for (int lag = 0; lag < KS; lag++) {
                                const int src = (lag == 0) ? t : (te - lag);
                                const T hv = src >= 0
                                    ? p[size_t(b * L + src) * NTOT + off + c]
                                    : prev[b * ps0 + (KS - 1 + src) * ps1 + c * ps2];
                                if (doCap && lag < KS - 1) {
                                    cn[cnBase + size_t(KS - 2 - lag) * (2 * C) + c] = hv;
                                }
                                const float tap = cw[size_t(lag) * C + c] + float(pr[doff + kh * KS + lag]);
                                acc = fma(float(hv), tap, acc);
                            }
                        } else {
                            for (int j = 0; j < KS; j++) {
                                const int src = (j == KS - 1) ? t : (te - (KS - 1) + j);
                                const T hv = src >= 0
                                    ? p[size_t(b * L + src) * NTOT + off + c]
                                    : prev[b * ps0 + (KS - 1 + src) * ps1 + c * ps2];
                                if (doCap && j > 0) {
                                    cn[cnBase + size_t(j - 1) * (2 * C) + c] = hv;
                                }
                                acc = fma(float(hv), cw[size_t(c) * KS + j], acc);
                            }
                        }
                        float yi = (acc + now) / denom;
                        if (RR) yi = float(static_cast<T>(yi));
                        y[i] = yi;
                        ss = fma(yi, yi, ss);
                    }
                }
                ss = simd_shuffle(ink2_simd_total(ss), 0);
                const float f = isKey
                    ? min(prm[0] / (metal::precise::sqrt(ss) + 1e-6f), 1.0f)
                    : metal::precise::rsqrt(ss / float(D) + prm[2]);
                device T* dst = (isKey ? k : v) + (size_t(r) * KVH + kh) * D;
                #pragma unroll
                for (int i = 0; i < DPL; i++) {
                    const int d = lane + 32 * i;
                    if (d < D) {
                        dst[d] = static_cast<T>(y[i] * f);
                    }
                }
            } else {
                float tau = 1.0f;
                if constexpr (FULL) {
                    const int pr0 = pos_shape[0] == 1 ? 0 : b;
                    const float ratio =
                        (float(pos[pr0 * pos_strides[0] + te * pos_strides[1]]) + 1.0f) / prm[3];
                    tau = 1.0f + prm[4] * metal::precise::log(max(ratio, 1.0f));
                }
                // Relative-state heads: pack 2 heads per simdgroup when DR <= 16 (identical
                // +8,+4,+2,+1 reduction order since upper 16 lanes of 32-lane reduction were 0).
                if constexpr (DR <= 16) {
                    const int pair = u - HEADS - 2 * KVH;
                    const int hl = lane & 15;
                    const int h = pair * 2 + (lane >> 4);
                    const bool validH = h < HEADS;
                    const float rv = (validH && hl < DR)
                        ? float(pr[RO + h * DR + hl]) * float(rsc[h * DR + hl])
                        : 0.0f;
                    float ss = rv * rv;
                    ss += simd_shuffle_down(ss, 8);
                    ss += simd_shuffle_down(ss, 4);
                    ss += simd_shuffle_down(ss, 2);
                    ss += simd_shuffle_down(ss, 1);
                    ss = simd_shuffle(ss, ushort(lane & 16));
                    const float f = min(prm[1] / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
                    if (validH && hl < DR) {
                        const float c = RR ? float(static_cast<T>(rv * f)) : rv * f;
                        rs[(size_t(r) * HEADS + h) * DR + hl] = static_cast<T>(c * tau);
                    }
                    if (pair == 0) {
                        for (int j = lane; j < HEADS; j += 32) {
                            sk[size_t(r) * HEADS + j] = pr[SO + j];
                        }
                    }
                } else {
                    const int h = u - HEADS - 2 * KVH;
                    float rv[RPL];
                    float ss = 0.0f;
                    for (int i = 0; i < RPL; i++) {
                        const int d = lane + 32 * i;
                        rv[i] = d < DR ? float(pr[RO + h * DR + d]) * float(rsc[h * DR + d]) : 0.0f;
                        ss = fma(rv[i], rv[i], ss);
                    }
                    ss = simd_shuffle(ink2_simd_total(ss), 0);
                    const float f = min(prm[1] / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
                    for (int i = 0; i < RPL; i++) {
                        const int d = lane + 32 * i;
                        if (d < DR) {
                            const float c = RR ? float(static_cast<T>(rv[i] * f)) : rv[i] * f;
                            rs[(size_t(r) * HEADS + h) * DR + d] = static_cast<T>(c * tau);
                        }
                    }
                    if (h == 0) {
                        for (int j = lane; j < HEADS; j += 32) {
                            sk[size_t(r) * HEADS + j] = pr[SO + j];
                        }
                    }
                }
            }
            """,
        header: rowHeader,
        // Strided reads for the conv states and positions; every other input is
        // a kernel output or a stored parameter (row-contiguous).
        ensureRowContiguous: false)

    /// `T(attended * sigmoid(gate))` (FP32 product), the output projection's input.
    private static let outputGateKernel = MLXFast.metalKernel(
        name: "inkling2_output_gate",
        inputNames: ["att", "p"],
        outputNames: ["out"],
        source: """
            const uint gid = thread_position_in_grid.x;
            const int rows = att_shape[0];
            if (int(gid) >= rows * W) {
                return;
            }
            const int r = int(gid) / W;
            const int j = int(gid) % W;
            const float g = float(p[size_t(r) * NTOT + GO + j]);
            out[gid] = static_cast<T>(float(att[gid]) * ink2_sigmoid(g));
            """,
        header: rowHeader)

    /// The expert combine (FP32, ascending expert order) of this token and the
    /// three before it in its row, rounded to T (the post-MLP conv input), the
    /// post-MLP conv over them, the residual add, and the conv state after the
    /// step. Recomputing earlier tokens' combines keeps one launch for windows.
    private static let postMLPKernel = MLXFast.metalKernel(
        name: "inkling2_post_mlp",
        inputNames: ["y", "idx", "wts", "mp", "cw", "res", "an", "lp"],
        outputNames: ["out", "rt", "sn"],
        source: postMLPSource,
        header: rowHeader,
        // Strided reads for the conv state; every other input is a kernel output
        // or a stored parameter (row-contiguous).
        ensureRowContiguous: false)

    static var postMLPSource: String {
        return """
            // One thread per (row, element): no reductions, so the work spreads
            // over the whole grid (H padded to whole threadgroups). Because HP
            // is a multiple of 256 and postMLPThreadgroup divides 256 (64/128/256),
            // every thread in a threadgroup shares the same row `r` (and `b`, `t`).
            constexpr int HP = (H + 255) / 256 * 256;
            const int e = int(thread_position_in_grid.x) % HP;
            const int r = int(thread_position_in_grid.x) / HP;
            // Tokens per row: compile-time 1 for decode rows (LC = 1), else a
            // runtime value (one library for every verify-window size).
            const int L = LC > 0 ? LC : int(lp[0]);
            const int b = r / L;
            const int t = r % L;
            const bool sib = (LC != 1 && (L == 3 || L == 4) && lp[1] != 0.0f);
            const int te = (sib && t == L - 1) ? min(int(lp[1]), L - 2) : t;
            const float norm = 1.0f / metal::precise::sqrt(float(KS + 1));
            alignas(16) threadgroup int order[KS][TOPK];
            alignas(16) threadgroup bool live[KS];
            alignas(16) threadgroup float wl_ord[KS][TOPK];
            const int ltid = int(thread_index_in_threadgroup);
            for (int j = ltid; j < KS; j += int(threads_per_threadgroup.x)) {
                const int src = (j == KS - 1) ? t : (te - (KS - 1) + j);
                live[j] = src >= 0;
                if (src >= 0) {
                    const int row = b * L + src;
                    uint ids[TOPK];
                    for (int u = 0; u < TOPK; u++) {
                        ids[u] = idx[row * TOPK + u];
                    }
                    for (int s = 0; s < TOPK; s++) {
                        int rank = 0;
                        for (int u = 0; u < TOPK; u++) {
                            rank += (ids[u] < ids[s] || (ids[u] == ids[s] && u < s)) ? 1 : 0;
                        }
                        order[j][rank] = s;
                        wl_ord[j][rank] = wts[row * TOPK + s];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Padding threads (e >= H) skip the element work but still reach the clear.
            if (e < H) {
                const float4 c4 = KS == 4 ? ((const device float4*)cw)[e] : float4(0.0f);
                T hist[KS];
                float acc = 0.0f;
                float now = 0.0f;
                for (int j = 0; j < KS; j++) {
                    const int src = (j == KS - 1) ? t : (te - (KS - 1) + j);
                    T hv;
                    if (live[j]) {
                        const int row = b * L + src;
                        // Load directly in uniform ascending expert-id order (no dynamic local array).
                        float sum = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < TOPK; k++) {
                            sum += float(y[size_t(row * TOPK + order[j][k]) * H + e]) * wl_ord[j][k];
                        }
                        hv = static_cast<T>(sum);
                    } else {
                        hv = mp[b * mp_strides[0] + (KS - 1 + src) * mp_strides[1] + e * mp_strides[2]];
                    }
                    hist[j] = hv;
                    const float xv = float(hv);
                    const float cwj = KS == 4
                        ? (j == 0 ? c4.x : j == 1 ? c4.y : j == 2 ? c4.z : c4.w)
                        : cw[size_t(e) * KS + j];
                    acc = fma(xv, cwj, acc);
                    now = xv;
                }
                float yv = (acc + now) * norm;
                if (RR) {
                    yv = float(static_cast<T>(yv));
                }
                out[size_t(r) * H + e] = static_cast<T>(res[size_t(r) * H + e] + yv);
                rt[size_t(r) * H + e] = hist[KS - 1];
                // Packed postAttention || postMLP state rows (the last KS - 1 of
                // this token's context): reuse cached `hist[j + 1]` (zero double combine).
                if (CAP || t == L - 1) {
                    const size_t base = size_t(CAP ? r : b) * (KS - 1);
                    for (int j = 0; j < KS - 1; j++) {
                        sn[(base + j) * (2 * H) + e] = an[(base + j) * H + e];
                        sn[(base + j) * (2 * H) + H + e] = hist[j + 1];
                    }
                }
            }
            threadgroup_clear(uint(ltid), threads_per_threadgroup.x, order, live, wl_ord);
            """
    }

    /// Sliding-window `postMLP` for non-capture single-batch steps (`b == 1`, `!capture`,
    /// `ROWS in 1...4`, `KS == 4`): computes each token's `TOPK` expert combine once and reuses
    /// `(mp, cw)` across rows (`0 B` spill); skips unused `rt` writes when `WRITE_RT == false`.
    private static let postMLPSlidingKernel = MLXFast.metalKernel(
        name: "inkling2_post_mlp_sliding",
        inputNames: ["y", "idx", "wts", "mp", "cw", "res", "an"],
        outputNames: ["out", "rt", "sn"],
        source: postMLPSlidingSource,
        header: rowHeader,
        ensureRowContiguous: false)

    static var postMLPSlidingSource: String {
        return """
            const int e = int(thread_position_in_grid.x);
            const int ltid = int(thread_index_in_threadgroup);
            const float norm = 1.0f / metal::precise::sqrt(float(5));
            alignas(16) threadgroup int order[PACK_PLAN ? 1 : ROWS][PACK_PLAN ? 1 : TOPK];
            alignas(16) threadgroup float wl_ord[ROWS][TOPK];
            if constexpr (PACK_PLAN) {
                (void)idx;
                if (ltid < ROWS * TOPK) {
                    wl_ord[ltid / TOPK][ltid % TOPK] = wts[ltid];
                }
            } else if (ltid < ROWS) {
                uint ids[TOPK];
                for (int u = 0; u < TOPK; u++) ids[u] = idx[ltid * TOPK + u];
                for (int s = 0; s < TOPK; s++) {
                    int rank = 0;
                    for (int u = 0; u < TOPK; u++) rank += (ids[u] < ids[s] || (ids[u] == ids[s] && u < s)) ? 1 : 0;
                    order[ltid][rank] = s;
                    wl_ord[ltid][rank] = wts[ltid * TOPK + s];
                }
            }
            if constexpr (TG <= 32) simdgroup_barrier(mem_flags::mem_threadgroup);
            else threadgroup_barrier(mem_flags::mem_threadgroup);
            // Padding threads (e >= H) skip the element work but still reach the clear.
            if (e < H) {
                const float4 c4 = ((const device float4*)cw)[e];
                const int64_t mps1 = mp_strides[1], mpe = e * mp_strides[2];
                T h0 = mp[0 * mps1 + mpe], h1 = mp[1 * mps1 + mpe], h2 = mp[2 * mps1 + mpe];
                #pragma unroll
                for (int t = 0; t < ROWS; t++) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < TOPK; k++) {
                        const int slot = PACK_PLAN ? k : order[t][k];
                        sum += float(y[size_t(t * TOPK + slot) * H + e]) * wl_ord[t][k];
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
                    h0 = h1; h1 = h2; h2 = h3;
                }
                sn[0 * (2 * H) + e] = an[0 * H + e]; sn[0 * (2 * H) + H + e] = h0;
                sn[1 * (2 * H) + e] = an[1 * H + e]; sn[1 * (2 * H) + H + e] = h1;
                sn[2 * (2 * H) + e] = an[2 * H + e]; sn[2 * (2 * H) + H + e] = h2;
            }
            threadgroup_clear(uint(ltid), uint(TG), order, wl_ord);
            """
    }

    /// 2D-parallel capture `postMLP` for single-batch verify (`b == 1`, `capture`, `ROWS in 2...8`,
    /// `KS == 4`): `grid.y` parallelizes across rows `t = 0..<ROWS` with `ROWS`-specialized
    /// branchless combines, sunk `c4` load, and optional `rt` elision (`0 B` spill).
    private static let postMLPCapture2DKernel = MLXFast.metalKernel(
        name: "inkling2_post_mlp_cap2d",
        inputNames: ["y", "idx", "wts", "mp", "cw", "res", "an", "liveRows", "sibFlag"],
        outputNames: ["out", "rt", "sn"],
        source: postMLPCapture2DSource,
        header: rowHeader,
        ensureRowContiguous: false)

    static var postMLPCapture2DSource: String {
        return """
            const int e = int(thread_position_in_grid.x);
            const int t = int(threadgroup_position_in_grid.y);
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (t >= min(ROWS, max(1, liveRows[0]))) return;
            const bool sib = (ROWS == 3 || ROWS == 4) && (sibFlag[0] != 0);
            const int ltid = int(thread_index_in_threadgroup);
            const int startRow = (ROWS <= 4) ? 0 : max(0, t - 3);
            const int nLive = (ROWS <= 4) ? (t + 1) : (t - startRow + 1);
            constexpr int MAXW = ROWS < 4 ? ROWS : 4;
            alignas(16) threadgroup int order[PACK_PLAN ? 1 : MAXW][PACK_PLAN ? 1 : TOPK];
            alignas(16) threadgroup float wl_ord[MAXW][TOPK];
            if constexpr (PACK_PLAN) {
                (void)idx;
                if (ltid < nLive * TOPK) {
                    const int ls = ltid / TOPK, k = ltid % TOPK;
                    wl_ord[ls][k] = wts[(startRow + ls) * TOPK + k];
                }
            } else if (ltid < nLive) {
                const int row = startRow + ltid;
                uint ids[TOPK];
                for (int u = 0; u < TOPK; u++) ids[u] = idx[row * TOPK + u];
                for (int s = 0; s < TOPK; s++) {
                    int rank = 0;
                    for (int u = 0; u < TOPK; u++) rank += (ids[u] < ids[s] || (ids[u] == ids[s] && u < s)) ? 1 : 0;
                    order[ltid][rank] = row * TOPK + s;
                    wl_ord[ltid][rank] = wts[row * TOPK + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Padding threads (e >= H) skip the element work but still reach the clear.
            if (e < H) {
                const int mps1 = int(mp_strides[1]), mpe = e * int(mp_strides[2]);
                const device T* ye = y + e;
                auto combineRow = [&](int slot) -> T {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < TOPK; k++) {
                        const int pslot = PACK_PLAN ? ((startRow + slot) * TOPK + k) : order[slot][k];
                        sum += float(ye[size_t(pslot) * H]) * wl_ord[slot][k];
                    }
                    return static_cast<T>(sum);
                };
                T h0, h1, h2, h3;
                if (t == 0) { h0 = mp[mpe]; h1 = mp[mps1 + mpe]; h2 = mp[2 * mps1 + mpe]; h3 = combineRow(0); }
                else if (ROWS == 2 || t == 1) { h0 = mp[mps1 + mpe]; h1 = mp[2 * mps1 + mpe]; h2 = combineRow(0); h3 = combineRow(1); }
                else if (sib && t == ROWS - 1 && ROWS == 4 && sibFlag[0] == 2) { h0 = mp[2 * mps1 + mpe]; h1 = combineRow(0); h2 = combineRow(1); h3 = combineRow(ROWS - 1); }
                else if (sib && t == ROWS - 1) { h0 = mp[mps1 + mpe]; h1 = mp[2 * mps1 + mpe]; h2 = combineRow(0); h3 = combineRow(ROWS - 1); }
                else if (ROWS == 3 || t == 2) { h0 = mp[2 * mps1 + mpe]; h1 = combineRow(0); h2 = combineRow(1); h3 = combineRow(2); }
                else { h0 = combineRow(0); h1 = combineRow(1); h2 = combineRow(2); h3 = combineRow(3); }
                const float4 c4 = ((const device float4*)cw)[e];
                const float norm = 1.0f / metal::precise::sqrt(float(5));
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
            }
            threadgroup_clear(uint(ltid), threads_per_threadgroup.x, order, wl_ord);
            """
    }

    /// 1D single-pass capture `postMLP` for single-batch verify (`b == 1`, `capture`, `ROWS in 2...8`,
    /// `KS == 4`): `tg = 64` (45 TGs at `H = 2880`), each channel thread computes `combineRow(t)` once
    /// per live row in registers and slides `(h0, h1, h2, h3)` across `t = 0..<live`, eliminating
    /// redundant expert reads (`45 GPR, 0 B spill` on `applegpu_g17s`, 0-ULP exact with 2D).
    private static let postMLPCapture1DKernel = MLXFast.metalKernel(
        name: "inkling2_post_mlp_cap1d",
        inputNames: ["y", "idx", "wts", "mp", "cw", "res", "an", "liveRows", "sibFlag"],
        outputNames: ["out", "rt", "sn"],
        source: capture1DSource(postMLPCapture1DBaseSource, anFirst: capture1DAnFirst),
        header: rowHeader,
        ensureRowContiguous: false)

    static var postMLPCapture1DBaseSource: String {
        return """
            const int e = int(thread_position_in_grid.x);
            const int ltid = int(thread_index_in_threadgroup);
            const int live = min(ROWS, max(1, liveRows[0]));
            const bool sib = (ROWS == 3 || ROWS == 4) && (sibFlag[0] != 0);
            alignas(16) threadgroup int order[PACK_PLAN ? 1 : ROWS][PACK_PLAN ? 1 : TOPK];
            alignas(16) threadgroup float wl_ord[ROWS][TOPK];
            if constexpr (PACK_PLAN) {
                (void)idx;
                if (ltid < live * TOPK) {
                    wl_ord[ltid / TOPK][ltid % TOPK] = wts[ltid];
                }
            } else if constexpr (PAR_RANK) {
                // One thread per (row, slot): the same rank of the same ids, placed in parallel
                // instead of one thread ranking a row's TOPK slots one after another.
                if (ltid < live * TOPK) {
                    const int rr = ltid / TOPK, s = ltid % TOPK;
                    const uint mine = idx[ltid];
                    int rank = 0;
                    for (int u = 0; u < TOPK; u++) {
                        const uint iu = idx[rr * TOPK + u];
                        rank += (iu < mine || (iu == mine && u < s)) ? 1 : 0;
                    }
                    order[rr][rank] = ltid;
                    wl_ord[rr][rank] = wts[ltid];
                }
            } else if (ltid < live) {
                uint ids[TOPK];
                for (int u = 0; u < TOPK; u++) ids[u] = idx[ltid * TOPK + u];
                for (int s = 0; s < TOPK; s++) {
                    int rank = 0;
                    for (int u = 0; u < TOPK; u++) rank += (ids[u] < ids[s] || (ids[u] == ids[s] && u < s)) ? 1 : 0;
                    order[ltid][rank] = ltid * TOPK + s;
                    wl_ord[ltid][rank] = wts[ltid * TOPK + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Padding threads (e >= H) skip the element work but still reach the clear.
            if (e < H) {
                const int mps1 = int(mp_strides[1]), mpe = e * int(mp_strides[2]);
                const device T* ye = y + e;
                const float4 c4 = ((const device float4*)cw)[e];
                const float norm = 1.0f / metal::precise::sqrt(float(5));
                T h0 = mp[mpe], h1 = mp[mps1 + mpe], h2 = mp[2 * mps1 + mpe];
                T sh0 = h0, sh1 = h1, sh2 = h2;
                for (int t = 0; t < live; t++) {
                    if (sib && t == ROWS - 1) { h0 = sh0; h1 = sh1; h2 = sh2; }
                    float sum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < TOPK; k++) {
                        const int slot = PACK_PLAN ? (t * TOPK + k) : order[t][k];
                        sum += float(ye[size_t(slot) * H]) * wl_ord[t][k];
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
            }
            threadgroup_clear(uint(ltid), threads_per_threadgroup.x, order, wl_ord);
            """
    }

    /// `DARKBLOOM_INKLING2_CAP1D_AN_FIRST` (default 1): `inkling2_post_mlp_cap1d` copies the carried
    /// state `an` (an input) into the first half of `sn` for all live rows up front, its loads
    /// issued together with the `mp`/`cw` reads, instead of three loads per row inside the row
    /// chain, each behind that thread's own `out`/`rt`/`sn` stores (same element type: may alias).
    /// The per-row chain keeps one load round trip (`y`, `res`) instead of four. Same values, same
    /// stored words (each `sn` element written once either way). The copied values live only
    /// before the row chain. 0 = record.
    static let capture1DAnFirst = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_CAP1D_AN_FIRST", default: true)

    static func capture1DSource(_ src: String, anFirst: Bool) -> String {
        guard anFirst else { return src }
        var s = replacingOnce(
            src, "T sh0 = h0, sh1 = h1, sh2 = h2;\n",
            """
            T sh0 = h0, sh1 = h1, sh2 = h2;
            T anv[ROWS][3];
            #pragma unroll
            for (int t = 0; t < ROWS; t++) {
                if (t < live) {
                    anv[t][0] = an[(size_t(t) * 3 + 0) * H + e];
                    anv[t][1] = an[(size_t(t) * 3 + 1) * H + e];
                    anv[t][2] = an[(size_t(t) * 3 + 2) * H + e];
                } else {
                    anv[t][0] = T(0); anv[t][1] = T(0); anv[t][2] = T(0);
                }
            }
            #pragma unroll
            for (int t = 0; t < ROWS; t++) {
                if (t < live) {
                    sn[(size_t(t) * 3 + 0) * (2 * H) + e] = anv[t][0];
                    sn[(size_t(t) * 3 + 1) * (2 * H) + e] = anv[t][1];
                    sn[(size_t(t) * 3 + 2) * (2 * H) + e] = anv[t][2];
                }
            }

            """)
        s = replacingOnce(s, "sn[(base + 0) * (2 * H) + e] = an[(base + 0) * H + e]; ", "")
        s = replacingOnce(s, "sn[(base + 1) * (2 * H) + e] = an[(base + 1) * H + e]; ", "")
        s = replacingOnce(s, "sn[(base + 2) * (2 * H) + e] = an[(base + 2) * H + e]; ", "")
        return s
    }
}

// MARK: Layer application

extension Inkling2Kernels {
    /// `DARKBLOOM_INKLING2_FUSED_LAYER=0` keeps the module graph for the layer
    /// application (the projection and expert kernels still apply).
    public static let fusedLayerEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_FUSED_LAYER", default: true)

    /// Round to the model dtype at the module graph's (and the reference's)
    /// rounding points: the default. `DARKBLOOM_INKLING2_REFERENCE_ROUNDING=0`
    /// keeps FP32 intermediates between interface tensors instead.
    static let referenceRounding: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_REFERENCE_ROUNDING", default: true)

    /// `DARKBLOOM_INKLING2_POSTMLP_1D=0` keeps 2D-parallel `postMLPCapture2DKernel`
    /// (default on: 1D single-pass `tg=64`, zero redundant expert combine reads).
    static let postMLPCapture1DEnabled: Bool = Inkling2DecodeSwitches.envFlag(
        "DARKBLOOM_INKLING2_POSTMLP_1D")
    @TaskLocal static var postMLPCapture1DOverride: Bool? = nil
    /// Test-only hook invoked whenever `decoderLayer` executes (never when it falls back to `nil`).
    @TaskLocal static var decoderLayerInvocationHook: (@Sendable () -> Void)? = nil
    /// `DARKBLOOM_INKLING2_POSTMLP_PAR_RANK` (default 1): the 1D capture kernel ranks each row's
    /// TOPK expert slots with one thread per slot (ROWS x TOPK threads, 8 comparisons each) instead
    /// of one thread per row (TOPK x TOPK comparisons in a chain) before its first barrier. Same
    /// ranks, same order: same bits. 0 = the record's per-row loop.
    static let postMLPParallelRank = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_POSTMLP_PAR_RANK", default: true)
    static var postMLPCapture1DActive: Bool { postMLPCapture1DOverride ?? postMLPCapture1DEnabled }

    /// Single-batch verify capture `postMLP` (`KS = 4`, `ROWS in 2...8`): dispatches either
    /// 1D single-pass (`tg = 64`, default) or 2D-parallel (`tg = 128`).
    static func postMLPCapture(
        expertOutputs: MLXArray, indices: MLXArray, routeWeights: MLXArray,
        postMLPPrev: MLXArray, convFlat: MLXArray, residual: MLXArray, postAttnState: MLXArray,
        liveRows: MLXArray, dtype: DType, hidden h: Int, rows l: Int, topK: Int,
        writeRT: Bool, referenceRounding rr: Bool = referenceRounding,
        packedPlan: Bool = false, launchCache: LocalLaunchCache? = nil
    ) -> [MLXArray] {
        let use1D = postMLPCapture1DActive
        let tg = use1D ? 64 : 128
        let parRank = use1D && postMLPParallelRank && l * topK <= tg
        var postKey = LaunchKey(kernel: use1D ? 69 : 64, dtype: dtype, a: h, b: l, c: topK)
        postKey.d = (writeRT ? 1 : 0) | (rr ? 2 : 0) | (parRank ? 4 : 0) | (packedPlan ? 8 : 0)
        let makeLaunch: () -> MLXFast.MLXFastKernel.Launch = {
            (use1D ? postMLPCapture1DKernel : postMLPCapture2DKernel).prepare(
                template: [
                    ("T", dtype), ("H", h), ("TOPK", topK), ("ROWS", l),
                    ("RR", rr), ("WRITE_RT", writeRT), ("PACK_PLAN", packedPlan),
                ] + (use1D ? [("PAR_RANK", parRank)] as [(String, any KernelTemplateArg)] : []),
                grid: ((h + tg - 1) / tg * tg, use1D ? 1 : l, 1),
                threadGroup: (tg, 1, 1),
                outputShapes: [[l, h], writeRT ? [l, h] : [1], [l, 3, 2 * h]],
                outputDTypes: [dtype, dtype, dtype])
        }
        let launch =
            launchCache?.launch(postKey, makeLaunch) ?? Self.launches.launch(postKey, makeLaunch)
        let sibArr =
            (l == 3 || l == 4 ? Inkling2SiblingVerify.current : nil) ?? layerConstants.zeroInt32
        return launch([
            expertOutputs, indices, routeWeights, postMLPPrev, convFlat, residual, postAttnState,
            liveRows, sibArr,
        ])
    }

    /// Overrides `fusedLayerEnabled` for the current task (tests and benchmarks).
    @TaskLocal public static var fusedLayerOverride: Bool? = nil
    static var fusedLayerActive: Bool { active && (fusedLayerOverride ?? fusedLayerEnabled) }

    fileprivate static func plainLinear(_ layer: Linear, dtype: DType) -> MLXArray? {
        guard ObjectIdentifier(type(of: layer)) == ObjectIdentifier(Linear.self), layer.bias == nil,
            layer.weight.dtype == dtype, layer.weight.ndim == 2
        else { return nil }
        return layer.weight
    }

    /// The row mix kernel: block-residual mix over `blocks ++ [partial]`, then
    /// `norms.count` weighted RMS norms (T) or, with `gates`, message-gate
    /// inputs (FP32) for messages `msg0 ..< msg0 + norms.count`.
    static func rowMix(
        partial: MLXArray?,
        convolved: (
            a: MLXArray, state: MLXArray, weight: MLXArray,
            hidden: MLXArray, boundary: Bool, tokens: Int
        )?,
        blocks: [MLXArray], queries: MLXArray?, norms: [MLXArray], gates: Bool,
        messages: MLXArray?, msg0: Int, eps: Float, dtype: DType, rows: Int, hidden: Int,
        capture: Bool = false, flatWeight: MLXArray? = nil, convKernel: Int? = nil,
        epsParams: MLXArray? = nil, tokensParams: MLXArray? = nil,
        launchCache: LocalLaunchCache? = nil,
        onProjectionPairs: ((MLXArray) -> Void)? = nil, pairsOnly: Bool = false
    ) -> [MLXArray] {
        let s = blocks.count + 1
        let nq = queries.map { $0.ndim == 1 ? 1 : $0.dim(0) } ?? 0
        let nn = norms.count
        let splitQ = convolved == nil && !gates && nq == 3 && nn == 3
        let normType = norms[0].dtype
        let partialType = partial?.dtype ?? .float32
        let messageType = messages?.dtype ?? .float32
        let gateInputType: DType = referenceRounding ? dtype : .float32
        let ks = convKernel ?? convolved?.weight.dim(-1) ?? 0
        let pairs =
            onProjectionPairs != nil && convolved == nil && !gates
            && Inkling2BytesProjection.pairedRows(rows) && dtype == .bfloat16 && hidden % 32 == 0
        let onlyPairs = pairs && pairsOnly
        let mixHoist = (skHoist & 32) != 0 && convolved == nil && !gates
        let mixHoistV2 = mixHoist && (skHoist & 64) != 0
        let kernel =
            mixHoistV2
            ? (onlyPairs
                ? pairedProjectionMixHoistV2OnlyKernel
                : pairs ? pairedProjectionMixHoistV2Kernel : givenNormsMixHoistV2Kernel)
            : mixHoist
                ? (onlyPairs
                    ? pairedProjectionMixHoistOnlyKernel
                    : pairs ? pairedProjectionMixHoistKernel : givenNormsMixHoistKernel)
                : onlyPairs
                    ? pairedProjectionMixOnlyKernel
                    : pairs
                        ? pairedProjectionMixKernel
                        : mixKernels[convolved == nil ? 0 : 1][gates ? 1 : 0]
        var key = LaunchKey(kernel: 30, dtype: dtype, weightType: normType, a: hidden, b: rows)
        key.c = s * 1000 + nq * 100 + nn * 10 + msg0
        key.d =
            (convolved == nil ? 0 : 1) + (gates ? 2 : 0) + (convolved?.boundary == true ? 4 : 0)
            + (partialType == .float32 ? 8 : 0) + (capture ? 16 : 0) + (splitQ ? 32 : 0)
            + (pairs ? 64 : 0) + (onlyPairs ? 128 : 0)
        key.e = (convolved?.tokens ?? 0) + 1000 * ks
        key.f =
            (messageType == .float32 ? 0 : messageType == .bfloat16 ? 1 : 2)
            + (mixHoistV2 ? (2 << 20) : (mixHoist ? (1 << 20) : 0))
        let launch = (launchCache ?? LocalLaunchCache.current).launch(key) {
            let outs =
                onlyPairs
                ? [[nn, 4, hidden]]
                : ((gates ? [[nn, rows, 2 * hidden], [nn, rows, hidden]] : [[nn, rows, hidden]])
                    + (convolved.map {
                        [
                            [rows, hidden],
                            [capture ? rows : rows / $0.tokens, $0.state.dim(1), hidden],
                        ]
                    } ?? [])
                    + (pairs ? [[nn, 4, hidden]] : []))
            let oTypes: [DType] =
                onlyPairs
                ? [dtype]
                : ((gates ? [gateInputType, .float32] : [dtype])
                    + (convolved == nil ? [] : [.float32, dtype]) + (pairs ? [dtype] : []))
            var t: [(String, any KernelTemplateArg)] = [
                ("T", dtype), ("NWT", normType), ("H", hidden), ("S", s),
                ("NQ", splitQ ? 1 : nq), ("NN", splitQ ? 1 : nn),
                ("MSG0", msg0), ("MT", messageType), ("PO", gateInputType),
            ]
            if convolved == nil && !gates { t.append(("SPLIT_Q", splitQ)) }
            if let c = convolved {
                t += [
                    ("KS", ks), ("LC", c.tokens == 1 ? 1 : 0), ("RR", referenceRounding),
                    ("BOUNDARY", c.boundary), ("CAP", capture),
                ]
            } else {
                t.append(("PT", partialType))
            }
            return kernel.prepare(
                template: t, grid: (rowThreads * rows, splitQ ? nn : 1, 1),
                threadGroup: (rowThreads, 1, 1), outputShapes: outs, outputDTypes: oTypes)
        }
        let dT = layerConstants.dummy(dtype)
        let dF = layerConstants.dummy(.float32)
        let ln = nn - 1
        var inp: [MLXArray] =
            convolved.map { [$0.a, $0.state, flatWeight ?? $0.weight.reshaped(-1), $0.hidden] } ?? [
                partial!
            ]
        inp.reserveCapacity(convolved == nil ? 14 : 18)
        for i in 0 ..< 6 { inp.append(i < blocks.count ? blocks[i] : dT) }
        inp += [
            queries ?? dF, norms[0], norms[min(1, ln)], norms[min(2, ln)], messages ?? dF,
            epsParams ?? layerConstants.param(eps),
        ]
        if let c = convolved { inp.append(tokensParams ?? layerConstants.tokenCount(c.tokens)) }
        inp.append(liveRowsScalar(allowSkip: rows > 1))
        let values = launch(inp)
        if pairs { onProjectionPairs?(onlyPairs ? values[0] : values[1]) }
        return values
    }

    private static func messageGatesPartial(
        _ gates: [Inkling2MessageGate], pre: MLXArray?, down precomputed: MLXArray? = nil,
        hg: MLXArray, messages: MLXArray, msg0: Int, norms: [MLXArray], dtype: DType, rows: Int,
        hidden: Int,
        precomputedFG: (arrays: [MLXArray], dtype: DType, rank: Int)? = nil,
        launchCache: LocalLaunchCache? = nil
    ) -> [MLXArray]? {
        let nn = gates.count
        let rank: Int
        let fg: [MLXArray]
        let gateType: DType
        if let c = precomputedFG {
            rank = c.rank
            fg = c.arrays
            gateType = c.dtype
        } else {
            rank = gates[0].down.dim(0)
            var list: [MLXArray] = []
            list.reserveCapacity(6)
            for i in 0 ..< 3 {
                let g = gates[min(i, nn - 1)]
                list.append(halfCopies.copy(g.forget))
                list.append(halfCopies.copy(g.gain))
            }
            gateType = list[0].dtype
            guard list.allSatisfy({ $0.dtype == gateType }) else { return nil }
            fg = list
        }
        guard
            let down = precomputed
                ?? pre.flatMap({ pre in
                    gateDownFew(
                        pre, weights: gates.map(\.down),
                        outType: referenceRounding ? dtype : .float32)
                        ?? segmentedProduct(
                            (0 ..< nn).map { plane(pre, $0) },
                            gates.enumerated().map {
                                Segment(input: $0.offset, weight: $0.element.down)
                            }, outType: referenceRounding ? dtype : .float32)
                })
        else { return nil }
        let lc = launchCache ?? LocalLaunchCache.current
        let args = [down, hg, messages] + fg
        let mf = messages.dtype == .float32 ? 0 : messages.dtype == .bfloat16 ? 1 : 2
        if gateTailSharedEnabled, rows >= 2, rows <= 8, rows * rank * 4 <= 16 * 1024 {
            let ta = gateTailMultiThreads
            var key = LaunchKey(
                kernel: 57, dtype: dtype, weightType: down.dtype, a: hidden, b: rows)
            key.c = nn * 100 + msg0
            key.d = rank
            key.e = gateType == .float32 ? 1 : 0
            key.f = mf + 4 * ta
            return lc.launch(key) {
                gateTailPartialMultiKernel.prepare(
                    template: [
                        ("T", dtype), ("GWT", gateType), ("H", hidden), ("RANK", rank),
                        ("NDT", nn * rank), ("MSG0", msg0), ("MT", messages.dtype), ("TA", ta),
                        ("ROWS", rows),
                    ],
                    grid: (1024, nn, 1), threadGroup: (ta, 1, 1),
                    outputShapes: [[nn, rows, hidden], [nn, rows, 32]],
                    outputDTypes: [.float32, .float32])
            }(args)
        }
        let ta = gateTailThreads
        var key = LaunchKey(
            kernel: 31, dtype: dtype, weightType: norms[0].dtype, a: hidden, b: rows)
        key.c = nn * 100 + msg0
        key.d = rank
        key.e = gateType == .float32 ? 1 : 0
        key.f = mf + 4 * ta
        return lc.launch(key) {
            gateTailPartialKernel.prepare(
                template: [
                    ("T", dtype), ("GWT", gateType), ("H", hidden), ("RANK", rank),
                    ("NDT", nn * rank), ("MSG0", msg0), ("MT", messages.dtype), ("TA", ta),
                ],
                grid: (1024 * rows, nn, 1), threadGroup: (ta, 1, 1),
                outputShapes: [[nn, rows, hidden], [nn, rows, 32]],
                outputDTypes: [.float32, .float32])
        }(args)
    }

    private static func messageGatesFlatAndScale(
        _ gates: [Inkling2MessageGate], pre: MLXArray?, down precomputed: MLXArray? = nil,
        hg: MLXArray, messages: MLXArray, msg0: Int, norms: [MLXArray], eps: Float,
        dtype: DType, rows: Int, hidden: Int,
        precomputedFG: (arrays: [MLXArray], dtype: DType, rank: Int)? = nil,
        epsParams: MLXArray? = nil, launchCache: LocalLaunchCache? = nil,
        onProjectionPairs: ((MLXArray) -> Void)? = nil,
        pairsOnly: Bool = false,
        onVals: ((MLXArray) -> Void)? = nil
    ) -> MLXArray? {
        guard gateTailCoalescedEnabled, rows >= 1, rows <= 8, rows == 1 || gateTailSharedEnabled
        else { return nil }
        let nn = gates.count
        let rank: Int
        let fg: [MLXArray]
        let gateType: DType
        if let c = precomputedFG {
            rank = c.rank
            fg = c.arrays
            gateType = c.dtype
        } else {
            rank = gates[0].down.dim(0)
            var list: [MLXArray] = []
            list.reserveCapacity(6)
            for i in 0 ..< 3 {
                let g = gates[min(i, nn - 1)]
                list.append(halfCopies.copy(g.forget))
                list.append(halfCopies.copy(g.gain))
            }
            gateType = list[0].dtype
            guard list.allSatisfy({ $0.dtype == gateType }) else { return nil }
            fg = list
        }
        guard rows * rank * 4 <= 16 * 1024 else { return nil }
        guard
            let down = precomputed
                ?? pre.flatMap({ pre in
                    gateDownFew(
                        pre, weights: gates.map(\.down),
                        outType: referenceRounding ? dtype : .float32)
                        ?? segmentedProduct(
                            (0 ..< nn).map { plane(pre, $0) },
                            gates.enumerated().map {
                                Segment(input: $0.offset, weight: $0.element.down)
                            }, outType: referenceRounding ? dtype : .float32)
                })
        else { return nil }
        let lc = launchCache ?? LocalLaunchCache.current
        let mf = messages.dtype == .float32 ? 0 : messages.dtype == .bfloat16 ? 1 : 2
        let ta = nn == 1 ? 128 : gateTailFlatThreads
        let gtfHoist = useHoistedGateTail(
            rows: rows, rank: rank, gateType: gateType, hidden: hidden, threads: ta)
        var key = LaunchKey(kernel: 61, dtype: dtype, weightType: down.dtype, a: hidden, b: rows)
        key.c = nn * 100 + msg0
        key.d = rank
        key.e = gateType == .float32 ? 1 : gateType == .float16 ? 2 : 0
        key.f = mf + 4 * ta + (gateTailRowSplit ? 1024 : 0) + (gtfHoist ? (1 << 20) : 0)
        let lrScalar = liveRowsScalar(allowSkip: rows > 1)
        let vals = lc.launch(key) {
            (gtfHoist ? gateTailFlatHoistKernel : gateTailFlatKernel).prepare(
                template: [
                    ("T", dtype), ("GWT", gateType), ("H", hidden), ("RANK", rank),
                    ("NDT", nn * rank), ("MSG0", msg0), ("MT", messages.dtype), ("TA", ta),
                    ("ROWS", rows), ("ROWSPLIT", gateTailRowSplit),
                ],
                grid: (((2 * hidden + ta - 1) / ta) * ta, nn, 1), threadGroup: (ta, 1, 1),
                outputShapes: [[nn, rows, hidden]], outputDTypes: [.float32])
        }([down, hg, messages] + fg + [lrScalar])[0]
        onVals?(vals)
        let ln = nn - 1
        var skey = LaunchKey(
            kernel: 62, dtype: dtype, weightType: norms[0].dtype, a: hidden, b: rows)
        skey.c = nn
        let pairs =
            onProjectionPairs != nil && Inkling2BytesProjection.pairedRows(rows)
            && dtype == .bfloat16 && hidden % 32 == 0
        let onlyPairs = pairs && pairsOnly
        let scaleHoist = (skHoist & 16) != 0
        skey.d = (pairs ? 1 : 0) + (scaleHoist ? 2 : 0) + (onlyPairs ? 4 : 0)
        let scaled = lc.launch(skey) {
            (scaleHoist
                ? (onlyPairs
                    ? pairedProjectionScaleHoistOnlyKernel
                    : pairs ? pairedProjectionScaleHoistKernel : gateTailScaleReduceHoistKernel)
                : (onlyPairs
                    ? pairedProjectionScaleOnlyKernel
                    : pairs ? pairedProjectionScaleKernel : gateTailScaleReduceKernel)).prepare(
                    template: [("T", dtype), ("NWT", norms[0].dtype), ("H", hidden)],
                    grid: (rowThreads * rows, nn, 1), threadGroup: (rowThreads, 1, 1),
                    outputShapes: onlyPairs
                        ? [[nn, 4, hidden]]
                        : [[nn, rows, hidden]] + (pairs ? [[nn, 4, hidden]] : []),
                    outputDTypes: onlyPairs ? [dtype] : (pairs ? [dtype, dtype] : [dtype]))
        }([
            vals, norms[0], norms[min(1, ln)], norms[min(2, ln)],
            epsParams ?? layerConstants.param(eps), lrScalar,
        ])
        if pairs { onProjectionPairs?(onlyPairs ? scaled[0] : scaled[1]) }
        return scaled[0]
    }

    private static func rowMixGivenNormRouter(
        partial: MLXArray, blocks: [MLXArray], queries: MLXArray?, norm: MLXArray,
        router: Inkling2Router, routerWeight w: MLXArray, eps: Float,
        dtype: DType, rows: Int, hidden: Int, epsParams: MLXArray,
        packPlan: Bool = false, launchCache: LocalLaunchCache
    ) -> (mlpInput: MLXArray, indices: MLXArray, weights: MLXArray, selection: MLXArray)? {
        guard fusedMlpRouterEnabled, fusedRouter, fusedRouterMultiRow, narrowOperands,
            rows >= 2, rows <= 8, dtype == .bfloat16 || dtype == .float16, w.dtype == dtype
        else { return nil }
        let (experts, topK) = (w.dim(0), router.topK)
        let sk = segmentedSplitK(hidden, outputs: experts)
        let pairs = rows * topK
        guard experts == 128, sk == 8, w.dim(1) == hidden, hidden % 256 == 0,
            hidden / 256 >= 1, hidden / 256 <= 9, topK <= 32, pairs <= pairsPerChunk
        else { return nil }
        let s = blocks.count + 1
        let nq = queries.map { $0.ndim == 1 ? 1 : $0.dim(0) } ?? 0
        guard nq == 0 || nq == 1 else { return nil }
        let (counters, slot) = nextRouterWorkspace(router)
        let slots = expertSlots(experts: experts, pairs: pairs)
        let descItems = (expertMoeR3Opt & 4) != 0
        let opg = fusedMlpRouterOPG
        let packed = packPlan && (rows <= 3 || (rows == 4 && w12Rows4FastEnabled)) && topK == 8
        var key = LaunchKey(
            kernel: 68, dtype: dtype, weightType: norm.dtype, a: hidden, b: rows,
            c: s * 1000 + nq * 100 + topK)
        key.d = slot + (descItems ? 4 : 0) + (packed ? 8 : 0)
        key.e = experts + 1000 * opg
        let routerHoist = (skHoist & 4) != 0
        let routerHoistV2 = routerHoist && (skHoist & 64) != 0
        if routerHoist { key.e += routerHoistV2 ? (2 << 20) : (1 << 20) }
        let launch = launchCache.launch(key) {
            (routerHoistV2
                ? mixGivenNormRouterHoistV2Kernel
                : (routerHoist ? mixGivenNormRouterHoistKernel : mixGivenNormRouterKernel)).prepare(
                    template: [
                        ("T", dtype), ("NWT", norm.dtype), ("H", hidden), ("S", s), ("NQ", nq),
                        ("E", experts), ("TOPK", topK), ("SK", sk), ("OPG", opg), ("ROWS", rows),
                        ("ITEMS", slots), ("SLOT", slot),
                        ("DESC_ITEMS", descItems), ("PACK_PLAN", packed),
                    ],
                    grid: (rowThreads * (experts / opg), rows, 1), threadGroup: (rowThreads, 1, 1),
                    outputShapes: [
                        [rows, hidden], [rows, topK], [rows, topK], [rows, experts],
                        [rows, experts],
                        [packed ? slots : slots * 3], [packed ? 1 : pairs],
                    ],
                    outputDTypes: [dtype, .uint32, .float32, .float32, .float32, .int32, .int32])
        }
        let dT = layerConstants.dummy(dtype)
        let dF = layerConstants.dummy(.float32)
        let bias = router.bias.dtype == .float32 ? router.bias : router.bias.asType(.float32)
        var inp: [MLXArray] = [partial]
        inp.reserveCapacity(15)
        for i in 0 ..< 6 { inp.append(i < blocks.count ? blocks[i] : dT) }
        inp += [
            queries ?? dF, norm, epsParams, liveRowsScalar(allowSkip: true),
            w, bias, routerParamsArray(router.routeScale), counters,
        ]
        let out = launch(inp)
        storeFusedPlan(
            indices: out[1], items: out[5], order: out[6], experts: experts, topK: topK, rows: rows,
            slots: slots, packed: packed)
        return (out[0], out[1], out[2], out[3])
    }

    private static func rowMixConvNormRouter(
        convolved: (
            a: MLXArray, state: MLXArray, weight: MLXArray, hidden: MLXArray, boundary: Bool,
            tokens: Int
        ),
        blocks: [MLXArray], queries: MLXArray?, norm: MLXArray, router: Inkling2Router,
        routerWeight w: MLXArray,
        eps: Float, dtype: DType, rows: Int, hidden: Int, capture: Bool,
        flatWeight: MLXArray, convKernel ks: Int, epsParams: MLXArray, tokensParams: MLXArray,
        packPlan: Bool = false, launchCache: LocalLaunchCache
    ) -> (
        mlpInput: MLXArray, residual: MLXArray, postAttnState: MLXArray,
        indices: MLXArray, weights: MLXArray, selection: MLXArray
    )? {
        guard fusedMlpRouterEnabled, fusedRouter, fusedRouterMultiRow, narrowOperands,
            rows >= 2, rows <= 8, dtype == .bfloat16 || dtype == .float16, w.dtype == dtype
        else { return nil }
        let (experts, topK) = (w.dim(0), router.topK)
        let sk = segmentedSplitK(hidden, outputs: experts)
        let pairs = rows * topK
        guard experts == 128, sk == 8, w.dim(1) == hidden, hidden % 256 == 0,
            hidden / 256 >= 1, hidden / 256 <= 9, topK <= 32, pairs <= pairsPerChunk
        else { return nil }
        let s = blocks.count + 1
        let nq = queries.map { $0.ndim == 1 ? 1 : $0.dim(0) } ?? 0
        guard nq == 0 || nq == 1 else { return nil }
        let (counters, slot) = nextRouterWorkspace(router)
        let slots = expertSlots(experts: experts, pairs: pairs)
        let descItems = (expertMoeR3Opt & 4) != 0
        let opg = fusedMlpRouterOPG
        let packed = packPlan && (rows <= 3 || (rows == 4 && w12Rows4FastEnabled)) && topK == 8
        var key = LaunchKey(
            kernel: 65, dtype: dtype, weightType: norm.dtype, a: hidden, b: rows,
            c: s * 1000 + nq * 100 + topK)
        key.d =
            (convolved.boundary ? 1 : 0) + (capture ? 2 : 0) + (referenceRounding ? 4 : 0)
            + (convolved.tokens == 1 ? 8 : 0) + 16 * slot + (descItems ? 64 : 0)
            + (packed ? 128 : 0)
        key.e = ks + 100 * experts + 100_000 * opg
        let launch = launchCache.launch(key) {
            mixConvNormRouterKernel.prepare(
                template: [
                    ("T", dtype), ("NWT", norm.dtype), ("H", hidden), ("S", s), ("NQ", nq),
                    ("KS", ks), ("LC", convolved.tokens == 1 ? 1 : 0), ("RR", referenceRounding),
                    ("BOUNDARY", convolved.boundary), ("CAP", capture),
                    ("E", experts), ("TOPK", topK), ("SK", sk), ("OPG", opg), ("ROWS", rows),
                    ("ITEMS", slots), ("SLOT", slot),
                    ("DESC_ITEMS", descItems), ("PACK_PLAN", packed),
                ],
                grid: (rowThreads * (experts / opg), rows, 1), threadGroup: (rowThreads, 1, 1),
                outputShapes: [
                    [rows, hidden], [rows, hidden],
                    [capture ? rows : rows / convolved.tokens, convolved.state.dim(1), hidden],
                    [rows, topK], [rows, topK], [rows, experts], [rows, experts],
                    [packed ? slots : slots * 3], [packed ? 1 : pairs],
                ],
                outputDTypes: [
                    dtype, .float32, dtype, .uint32, .float32, .float32, .float32, .int32, .int32,
                ])
        }
        let dT = layerConstants.dummy(dtype)
        let dF = layerConstants.dummy(.float32)
        let bias = router.bias.dtype == .float32 ? router.bias : router.bias.asType(.float32)
        var inp: [MLXArray] = [convolved.a, convolved.state, flatWeight, convolved.hidden]
        inp.reserveCapacity(19)
        for i in 0 ..< 6 { inp.append(i < blocks.count ? blocks[i] : dT) }
        inp += [
            queries ?? dF, norm, epsParams, tokensParams, liveRowsScalar(allowSkip: true),
            w, bias, routerParamsArray(router.routeScale), counters,
        ]
        let out = launch(inp)
        storeFusedPlan(
            indices: out[3], items: out[7], order: out[8], experts: experts, topK: topK, rows: rows,
            slots: slots, packed: packed)
        return (out[0], out[1], out[2], out[3], out[4], out[5])
    }

    private static func messageGatesFlatScaleAndRouter(
        _ gate: Inkling2MessageGate, pre: MLXArray?, down precomputed: MLXArray?,
        hg: MLXArray, messages: MLXArray, msg0: Int, norm: MLXArray,
        router: Inkling2Router, routerWeight w: MLXArray, eps: Float,
        dtype: DType, rows: Int, hidden: Int,
        precomputedFG: (arrays: [MLXArray], dtype: DType, rank: Int)?,
        epsParams: MLXArray, packPlan: Bool = false, launchCache: LocalLaunchCache
    ) -> (mlpInput: MLXArray, indices: MLXArray, weights: MLXArray, selection: MLXArray)? {
        guard fusedMlpRouterEnabled, gateTailCoalescedEnabled, gateTailSharedEnabled,
            fusedRouter, fusedRouterMultiRow, narrowOperands,
            rows >= 2, rows <= 8, dtype == .bfloat16 || dtype == .float16, w.dtype == dtype
        else { return nil }
        let (experts, topK) = (w.dim(0), router.topK)
        let sk = segmentedSplitK(hidden, outputs: experts)
        let pairs = rows * topK
        guard experts == 128, sk == 8, w.dim(1) == hidden, hidden % 256 == 0,
            hidden / 256 >= 1, hidden / 256 <= 9, topK <= 32, pairs <= pairsPerChunk
        else { return nil }
        let rank: Int
        let fg: [MLXArray]
        let gateType: DType
        if let c = precomputedFG {
            rank = c.rank
            fg = c.arrays
            gateType = c.dtype
        } else {
            rank = gate.down.dim(0)
            let f = halfCopies.copy(gate.forget)
            let gn = halfCopies.copy(gate.gain)
            guard f.dtype == gn.dtype else { return nil }
            gateType = f.dtype
            fg = [f, gn, f, gn, f, gn]
        }
        guard rows * rank * 4 <= 16 * 1024 else { return nil }
        guard
            let down = precomputed
                ?? pre.flatMap({ pre in
                    gateDownFew(
                        pre, weights: [gate.down], outType: referenceRounding ? dtype : .float32)
                        ?? segmentedProduct(
                            [plane(pre, 0)], [Segment(input: 0, weight: gate.down)],
                            outType: referenceRounding ? dtype : .float32)
                })
        else { return nil }
        let mf = messages.dtype == .float32 ? 0 : messages.dtype == .bfloat16 ? 1 : 2
        let ta = 128
        let gtfHoist = useHoistedGateTail(
            rows: rows, rank: rank, gateType: gateType, hidden: hidden, threads: ta)
        var key = LaunchKey(kernel: 61, dtype: dtype, weightType: down.dtype, a: hidden, b: rows)
        key.c = 100 + msg0
        key.d = rank
        key.e = gateType == .float32 ? 1 : gateType == .float16 ? 2 : 0
        key.f = mf + 4 * ta + (gateTailRowSplit ? 1024 : 0) + (gtfHoist ? (1 << 20) : 0)
        let lrScalar = liveRowsScalar(allowSkip: true)
        let vals = launchCache.launch(key) {
            (gtfHoist ? gateTailFlatHoistKernel : gateTailFlatKernel).prepare(
                template: [
                    ("T", dtype), ("GWT", gateType), ("H", hidden), ("RANK", rank), ("NDT", rank),
                    ("MSG0", msg0), ("MT", messages.dtype), ("TA", ta), ("ROWS", rows),
                    ("ROWSPLIT", gateTailRowSplit),
                ],
                grid: (((2 * hidden + ta - 1) / ta) * ta, 1, 1), threadGroup: (ta, 1, 1),
                outputShapes: [[1, rows, hidden]], outputDTypes: [.float32])
        }([down, hg, messages] + fg + [lrScalar])[0]
        let (counters, slot) = nextRouterWorkspace(router)
        let slots = expertSlots(experts: experts, pairs: pairs)
        let descItems = (expertMoeR3Opt & 4) != 0
        let opg = fusedMlpRouterOPG
        let packed = packPlan && (rows <= 3 || (rows == 4 && w12Rows4FastEnabled)) && topK == 8
        var rkey = LaunchKey(
            kernel: 66, dtype: dtype, weightType: norm.dtype, a: hidden, b: rows,
            c: experts * 100 + topK)
        rkey.d = slot + (descItems ? 4 : 0) + (packed ? 8 : 0)
        rkey.e = opg
        let routerHoist = (skHoist & 2) != 0
        let routerHoistV2 = routerHoist && (skHoist & 64) != 0
        if routerHoist { rkey.e += routerHoistV2 ? (2 << 20) : (1 << 20) }
        let launch = launchCache.launch(rkey) {
            (routerHoistV2
                ? gateTailScaleRouterHoistV2Kernel
                : (routerHoist ? gateTailScaleRouterHoistKernel : gateTailScaleRouterKernel))
                .prepare(
                    template: [
                        ("T", dtype), ("NWT", norm.dtype), ("H", hidden),
                        ("E", experts), ("TOPK", topK), ("SK", sk), ("OPG", opg), ("ROWS", rows),
                        ("ITEMS", slots), ("SLOT", slot),
                        ("DESC_ITEMS", descItems), ("PACK_PLAN", packed),
                    ],
                    grid: (rowThreads * (experts / opg), rows, 1), threadGroup: (rowThreads, 1, 1),
                    outputShapes: [
                        [rows, hidden], [rows, topK], [rows, topK], [rows, experts],
                        [rows, experts],
                        [packed ? slots : slots * 3], [packed ? 1 : pairs],
                    ],
                    outputDTypes: [dtype, .uint32, .float32, .float32, .float32, .int32, .int32])
        }
        let bias = router.bias.dtype == .float32 ? router.bias : router.bias.asType(.float32)
        let out = launch([
            vals, norm, epsParams, lrScalar, w, bias, routerParamsArray(router.routeScale),
            counters,
        ])
        storeFusedPlan(
            indices: out[1], items: out[5], order: out[6], experts: experts, topK: topK, rows: rows,
            slots: slots, packed: packed)
        return (out[0], out[1], out[2], out[3])
    }

    private static func gateTailScale(
        _ partial: [MLXArray], norms: [MLXArray], eps: Float, dtype: DType, rows: Int, hidden: Int,
        epsParams: MLXArray? = nil, launchCache: LocalLaunchCache? = nil
    ) -> MLXArray {
        let nn = partial[0].dim(0)
        let ln = nn - 1
        var key = LaunchKey(
            kernel: 39, dtype: dtype, weightType: norms[0].dtype, a: hidden, b: rows)
        key.c = nn
        return (launchCache ?? LocalLaunchCache.current).launch(key) {
            gateTailScaleKernel.prepare(
                template: [("T", dtype), ("NWT", norms[0].dtype), ("H", hidden)],
                grid: ((hidden + 255) / 256 * 256 * rows, nn, 1), threadGroup: (256, 1, 1),
                outputShapes: [[nn, rows, hidden]], outputDTypes: [dtype])
        }([
            partial[0], partial[1], norms[0], norms[min(1, ln)], norms[min(2, ln)],
            epsParams ?? layerConstants.param(eps),
        ])[0]
    }

    // Keep the dynamic live-row load in the kernel to avoid thread-invariant spills.
    static let liveRowsLoadHeader = """
        inline int ink2_load_live_rows(const volatile constant int* rows) { return rows[0]; }
        inline int ink2_load_live_rows(const volatile device int* rows) { return rows[0]; }
        """

    private static let tokensParamsOne = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_TOKENS_PARAMS_ONE", default: false)

    /// Token-count params `[rows, sibling flag, 0...]` for a sibling verify window (3 or 4 rows).
    private static func tokensParamsSibKernel(rows: Int) -> MLXFast.MLXFastKernel.Launch {
        MLXFast.metalKernel(
            name: rows == 3 ? "inkling2_tokens_params_sib" : "inkling2_tokens_params_sib\(rows)",
            inputNames: ["sib"],
            outputNames: ["out"],
            source: """
                const uint i = thread_position_in_grid.x;
                // Keep the flag load in the lane that uses it.
                if (i == 1u) out[i] = static_cast<float>(((const volatile constant int*)sib)[0]);
                else if (i < 8u) out[i] = i == 0u ? \(rows).0f : 0.0f;
                """
        ).prepare(
            grid: (32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[8]], outputDTypes: [.float32])
    }

    private static let tokensParamsSib3Launch = tokensParamsSibKernel(rows: 3)
    private static let tokensParamsSib4Launch = tokensParamsSibKernel(rows: 4)

    struct StepContext {
        /// Intra-step pass routing hint (pass `p - 1` -> pass `p` within the same forward step).
        /// Owned by `StepContext` so it is destroyed when the step returns and never crosses requests.
        final class PassRoutingHint: @unchecked Sendable {
            var last: (ids: MLXArray, liveRows: MLXArray)?
        }

        let launchCache: LocalLaunchCache
        let positionsInt32, tokensParams, dummyT: MLXArray
        let needsRelativeLogits, capture: Bool
        let engine: Inkling2EngineStepState?
        let b, l, h, rows: Int
        let dtype: DType
        let passRoutingHint = PassRoutingHint()

        /// Returns a tenant-scoped key for single-sequence (`b == 1`) CBv2 decode steps,
        /// or `nil` for multi-row batches (`b > 1`) and non-engine paths.
        func expertSlotScope(slot: Int) -> PreparedLayer.ExpertSlotScope? {
            guard b == 1, let engine, engine.caches.indices.contains(slot),
                engine.caches[slot].rows.count == 1, engine.rowOffsets.count == 1
            else { return nil }
            let seq = engine.caches[slot].rows[0]
            return PreparedLayer.ExpertSlotScope(
                sequence: seq,
                sequenceID: ObjectIdentifier(seq),
                slot: slot,
                offset: engine.rowOffsets[0],
                length: l)
        }

        init?(inputs: MLXArray, state: Inkling2StepState) {
            guard inputs.ndim == 3 else { return nil }
            let dtype = inputs.dtype
            let (b, l, h) = (inputs.dim(0), inputs.dim(1), inputs.dim(2))
            let rows = b * l
            guard Inkling2Kernels.supportsActivation(dtype), h % 32 == 0, rows > 0 else {
                return nil
            }
            let pos = state.positions
            let eng = state as? Inkling2EngineStepState
            self.launchCache = LocalLaunchCache.current
            self.positionsInt32 = pos.dtype == .int32 ? pos : pos.asType(.int32)
            if b == 1, l == 3 || l == 4, let sib = Inkling2SiblingVerify.current {
                if Inkling2Kernels.tokensParamsOne, sib.ndim == 1, sib.size == 1,
                    sib.dtype == .int32
                {
                    let launch =
                        l == 3
                        ? Inkling2Kernels.tokensParamsSib3Launch
                        : Inkling2Kernels.tokensParamsSib4Launch
                    self.tokensParams = launch([sib])[0]
                } else {
                    self.tokensParams = concatenated(
                        [
                            MLXArray([Float(l)]),
                            sib.asType(.float32).reshaped(1),
                            MLXArray.zeros([6], dtype: .float32),
                        ], axis: 0)
                }
            } else {
                self.tokensParams = Inkling2Kernels.layerConstants.tokenCount(l)
            }
            self.dummyT = Inkling2Kernels.layerConstants.dummy(dtype)
            self.needsRelativeLogits = state.needsRelativeLogits
            self.engine = eng
            self.capture = eng?.capturesPositions ?? false
            self.b = b
            self.l = l
            self.h = h
            self.rows = rows
            self.dtype = dtype
        }
    }

    final class PreparedLayer: @unchecked Sendable {
        struct ExpertSlotScope {
            let sequence: any CBv2SequenceKV
            let sequenceID: ObjectIdentifier
            let slot: Int
            let offset: Int
            let length: Int
        }

        private struct ExpertSlotKey: Hashable {
            let sequenceID: ObjectIdentifier
            let slot: Int
        }

        let dtype, queryClipScaleDType: DType
        let hidden, rel, convKernel, ro, so, go, ko, kdo, vo, vdo, ntot, prepKeyDBase, prepKeyE,
            prepKeyF: Int
        let gateUp, downBank: Inkling2ExpertWeights
        let keyStatic, valueStatic, postAttnConvFlat, postMLPConvFlat, mlpQueryFP32,
            routerHalfWeight: MLXArray
        let attnQueryFP32: MLXArray?
        let inputNorms, tailNorms, mixNorms, mlpNorms, preparedViewsToEval: [MLXArray]
        let attnGateModules: [Inkling2MessageGate]?
        let attnGateDown, mlpGateDown: (downs3: [MLXArray], rank: Int, dtype: DType)?
        let attnGateFG, mlpGateFG: (arrays: [MLXArray], dtype: DType, rank: Int)?
        let projShared, projDistinct, woSpec: PreparedSegments?
        let epsParams, mlpEpsParams, zeroParams, attnPrepParams: MLXArray
        private let anchors:
            (
                wq: MLXArray, wr: MLXArray, ws: MLXArray, wg: MLXArray, wk: MLXArray, wv: MLXArray,
                wo: MLXArray,
                pa: MLXArray, pm: MLXArray, r: MLXArray, aq: MLXArray?, mq: MLXArray,
                kc: MLXArray, vc: MLXArray, qf: MLXArray?, mf: MLXArray?
            )
        let pairedShared, pairedDistinct: Inkling2BytesProjection.PairedProjectionPlan?
        private let slcLock = NSLock()
        private struct ExpertIdRecord {
            weak var sequence: (any CBv2SequenceKV)?
            let ids: MLXArray
            let liveRows: MLXArray
            let recordedOffset: Int
            let recordedLength: Int
        }
        private var prevExpertIdsBySlot: [ExpertSlotKey: ExpertIdRecord] = [:]

        private func pruneReleasedSequencesLocked() {
            prevExpertIdsBySlot = prevExpertIdsBySlot.filter { $0.value.sequence != nil }
        }

        func predictedExpertIds(
            scope: ExpertSlotScope?, preferPrevPass: Bool,
            stepHint: StepContext.PassRoutingHint?
        ) -> (ids: MLXArray, liveRows: MLXArray)? {
            if preferPrevPass, let prev = stepHint?.last {
                return prev
            }
            return slcLock.withLock {
                pruneReleasedSequencesLocked()
                guard let scope else { return nil }
                let key = ExpertSlotKey(sequenceID: scope.sequenceID, slot: scope.slot)
                guard let cur = prevExpertIdsBySlot[key] else { return nil }
                guard cur.sequence === scope.sequence,
                    scope.offset > cur.recordedOffset,
                    scope.offset <= cur.recordedOffset + max(1, cur.recordedLength)
                else {
                    // Rollback, prefix-checkpoint boundary, or sequence identity mismatch:
                    // evict stale metadata immediately so nothing crosses checkpoints or tenants.
                    prevExpertIdsBySlot.removeValue(forKey: key)
                    return nil
                }
                return (cur.ids, cur.liveRows)
            }
        }

        func recordExpertIds(
            _ indices: MLXArray, liveRows: MLXArray, scope: ExpertSlotScope?,
            stepHint: StepContext.PassRoutingHint?
        ) {
            stepHint?.last = (indices, liveRows)
            slcLock.withLock {
                pruneReleasedSequencesLocked()
                guard let scope else { return }
                let key = ExpertSlotKey(sequenceID: scope.sequenceID, slot: scope.slot)
                prevExpertIdsBySlot[key] = ExpertIdRecord(
                    sequence: scope.sequence,
                    ids: indices,
                    liveRows: liveRows,
                    recordedOffset: scope.offset,
                    recordedLength: scope.length)
            }
        }

        /// Evicts all recorded routing hints across every sequence and slot.
        func clearExpertIds() {
            slcLock.withLock { prevExpertIdsBySlot.removeAll() }
        }

        /// Evicts recorded routing hints for one released or checkpoint-reset sequence.
        func clearExpertIds(for sequence: any CBv2SequenceKV) {
            let id = ObjectIdentifier(sequence)
            slcLock.withLock {
                prevExpertIdsBySlot = prevExpertIdsBySlot.filter {
                    $0.key.sequenceID != id && $0.value.sequence != nil
                }
            }
        }

        /// Number of live recorded sequence-slot routing hints (after pruning released sequences).
        var recordedExpertIdCount: Int {
            slcLock.withLock {
                pruneReleasedSequencesLocked()
                return prevExpertIdsBySlot.count
            }
        }

        init?(_ layer: Inkling2DecoderLayer, dtype: DType, hidden h: Int) {
            let a = layer.attention
            let isFull = layer.isFull
            guard Inkling2Kernels.supportsActivation(dtype), h % 32 == 0,
                let wq = Inkling2Kernels.plainLinear(a.queryProjection, dtype: dtype),
                let wr = Inkling2Kernels.plainLinear(a.relativeLinear, dtype: dtype),
                let wsink = Inkling2Kernels.plainLinear(a.sinkProjection, dtype: dtype),
                let wgate = Inkling2Kernels.plainLinear(a.outputGate, dtype: dtype),
                let wk = Inkling2Kernels.plainLinear(a.keyProjection, dtype: dtype),
                let wv = Inkling2Kernels.plainLinear(a.valueProjection, dtype: dtype),
                let wo = Inkling2Kernels.plainLinear(a.outputProjection, dtype: dtype),
                let gateUp = Inkling2Kernels.weights(of: layer.mlp.experts.gateUp),
                let downBank = Inkling2Kernels.weights(of: layer.mlp.experts.down),
                Inkling2Kernels.covers(
                    rows: 1, topK: layer.mlp.router.topK, hidden: h, dtype: dtype, gateUp: gateUp,
                    down: downBank),
                layer.postAttentionConvolution.weight.dtype == .float32,
                layer.postMLPConvolution.weight.dtype == .float32
            else { return nil }
            let ks = layer.postAttentionConvolution.kernel
            guard layer.postMLPConvolution.kernel == ks, ks >= 2 else { return nil }
            var views: [MLXArray] = []
            let dyn: (MLXArray, MLXArray)?
            let keyStatic: MLXArray
            let valueStatic: MLXArray
            let kcSrc: MLXArray
            let vcSrc: MLXArray
            if isFull {
                guard let kc = a.keyConvolution as? Inkling2DynamicShortConvolution,
                    let vc = a.valueConvolution as? Inkling2DynamicShortConvolution,
                    kc.kernel == ks, vc.kernel == ks, kc.weightProjection.dtype == dtype,
                    vc.weightProjection.dtype == dtype,
                    kc.staticWeight.dtype == .float32, vc.staticWeight.dtype == .float32
                else { return nil }
                dyn = (kc.weightProjection, vc.weightProjection)
                keyStatic = kc.staticWeight
                valueStatic = vc.staticWeight
                kcSrc = keyStatic
                vcSrc = valueStatic
            } else {
                guard let kc = a.keyConvolution as? Inkling2ShortConvolution,
                    let vc = a.valueConvolution as? Inkling2ShortConvolution,
                    kc.kernel == ks, vc.kernel == ks, kc.weight.dtype == .float32,
                    vc.weight.dtype == .float32
                else { return nil }
                dyn = nil
                kcSrc = kc.weight
                vcSrc = vc.weight
                keyStatic = kc.weight.reshaped(-1)
                valueStatic = vc.weight.reshaped(-1)
                views += [keyStatic, valueStatic]
            }
            let paFlat = layer.postAttentionConvolution.weight.reshaped(-1)
            let pmFlat = layer.postMLPConvolution.weight.reshaped(-1)
            views += [paFlat, pmFlat]
            let aqSrc = layer.attentionInput?.query
            let aqFP32 = aqSrc.map { $0.dtype == .float32 ? $0 : $0.asType(.float32) }
            if let q = aqFP32, q !== aqSrc { views.append(q) }
            let mqSrc = layer.mlpInput.query
            let mqFP32 = mqSrc.dtype == .float32 ? mqSrc : mqSrc.asType(.float32)
            if mqFP32 !== mqSrc { views.append(mqFP32) }
            self.dtype = dtype
            self.hidden = h
            self.convKernel = ks
            self.rel = wr.dim(0) / a.heads
            self.gateUp = gateUp
            self.downBank = downBank
            self.keyStatic = keyStatic
            self.valueStatic = valueStatic
            self.postAttnConvFlat = paFlat
            self.postMLPConvFlat = pmFlat
            self.attnQueryFP32 = aqFP32
            self.mlpQueryFP32 = mqFP32
            let inNorms =
                isFull
                ? [layer.queryNorm!.weight, layer.keyNorm!.weight, layer.valueNorm!.weight]
                : [layer.inputNorm!.weight]
            self.inputNorms = inNorms
            self.tailNorms = isFull ? inNorms : [inNorms[0], inNorms[0], inNorms[0]]
            self.mixNorms = [inNorms[0], inNorms[0], inNorms[0]]
            self.mlpNorms = [layer.mlpNorm.weight]
            let hc = Inkling2Kernels.halfCopies
            if let c = layer.controllers {
                self.attnGateModules = [c.query, c.key, c.value]
                let d0 = c.query.down
                self.attnGateDown =
                    d0.ndim == 2 && d0.dim(1) == 2 * h && c.key.down.shape == d0.shape
                        && c.key.down.dtype == d0.dtype
                        && c.value.down.shape == d0.shape && c.value.down.dtype == d0.dtype
                    ? ([d0, c.key.down, c.value.down], d0.dim(0), d0.dtype) : nil
                let afg = [
                    hc.copy(c.query.forget), hc.copy(c.query.gain), hc.copy(c.key.forget),
                    hc.copy(c.key.gain), hc.copy(c.value.forget), hc.copy(c.value.gain),
                ]
                self.attnGateFG =
                    afg.allSatisfy({ $0.dtype == afg[0].dtype })
                    ? (afg, afg[0].dtype, d0.dim(0)) : nil
                let mg = c.mlp
                self.mlpGateDown =
                    mg.down.ndim == 2 && mg.down.dim(1) == 2 * h
                    ? ([mg.down, mg.down, mg.down], mg.down.dim(0), mg.down.dtype) : nil
                let mf = hc.copy(mg.forget)
                let mgn = hc.copy(mg.gain)
                self.mlpGateFG =
                    mf.dtype == mgn.dtype
                    ? ([mf, mgn, mf, mgn, mf, mgn], mf.dtype, mg.down.dim(0)) : nil
            } else {
                self.attnGateModules = nil
                self.attnGateDown = nil
                self.attnGateFG = nil
                self.mlpGateDown = nil
                self.mlpGateFG = nil
            }
            self.routerHalfWeight = hc.copy(layer.mlp.router.weight)
            func mkSegs(_ dist: Bool) -> [Segment] {
                var s = [
                    Segment(input: 0, weight: wq), Segment(input: 0, weight: wr),
                    Segment(input: 0, weight: wsink), Segment(input: 0, weight: wgate),
                    Segment(input: dist ? 1 : 0, weight: wk),
                ]
                if let dyn { s.append(Segment(input: dist ? 1 : 0, weight: dyn.0)) }
                s.append(Segment(input: dist ? 2 : 0, weight: wv))
                if let dyn { s.append(Segment(input: dist ? 2 : 0, weight: dyn.1)) }
                return s
            }
            self.projShared = PreparedSegments(mkSegs(false), k: h, dtype: dtype)
            self.projDistinct = PreparedSegments(mkSegs(true), k: h, dtype: dtype)
            self.pairedShared = Inkling2BytesProjection.PairedProjectionPlan(
                spec: projShared, planes: 1)
            self.pairedDistinct = Inkling2BytesProjection.PairedProjectionPlan(
                spec: projDistinct, planes: 3)
            self.woSpec = PreparedSegments(
                [Segment(input: 0, weight: wo)], k: a.heads * a.headDim, dtype: dtype)
            let ro = wq.dim(0)
            let so = ro + wr.dim(0)
            let go = so + wsink.dim(0)
            let ko = go + wgate.dim(0)
            let kdo = ko + wk.dim(0)
            let vo = dyn == nil ? kdo : kdo + dyn!.0.dim(0)
            let vdo = vo + wv.dim(0)
            self.ro = ro
            self.so = so
            self.go = go
            self.ko = ko
            self.kdo = kdo
            self.vo = vo
            self.vdo = vdo
            self.ntot = dyn == nil ? vdo : vdo + dyn!.1.dim(0)
            self.queryClipScaleDType = a.queryClip.scale.dtype
            let lc = Inkling2Kernels.layerConstants
            self.epsParams = lc.param(a.eps)
            self.mlpEpsParams = lc.param(layer.mlpNorm.eps)
            self.zeroParams = lc.param(0)
            self.attnPrepParams = lc.params([
                a.qkThreshold, a.relativeClip.threshold, a.eps, Float(a.logScalingFloor),
                a.logScalingAlpha,
            ])
            self.prepKeyDBase = (isFull ? 1 : 0) + 2 * ro + 1_000_000 * a.heads
            self.prepKeyE = ko * 10_000 + vo
            self.prepKeyF =
                (wr.dim(0) / a.heads) * 1000 + a.headDim + 1_000_000 * a.kvHeads + 1_000_000_000
                * ks
            self.preparedViewsToEval = views
            self.anchors = (
                wq, wr, wsink, wgate, wk, wv, wo, layer.postAttentionConvolution.weight,
                layer.postMLPConvolution.weight,
                layer.mlp.router.weight, aqSrc, mqSrc, kcSrc, vcSrc,
                layer.controllers?.query.forget, layer.controllers?.mlp.forget
            )
        }

        private static func bankMatches(_ bank: Inkling2ExpertBank, _ w: Inkling2ExpertWeights)
            -> Bool
        {
            if let q = bank as? Inkling2QuantizedExpertBank {
                return w.format == q.format && w.weight === q.weight && w.scales === q.scales
                    && w.globalScale === q.globalScale
            }
            if let d = bank as? Inkling2DenseExpertBank {
                return w.format == .dense && w.weight === d.weight
            }
            return false
        }

        func matches(_ layer: Inkling2DecoderLayer, dtype: DType, hidden h: Int) -> Bool {
            let a = layer.attention
            guard self.dtype == dtype, self.hidden == h,
                a.queryProjection.weight === anchors.wq, a.relativeLinear.weight === anchors.wr,
                a.sinkProjection.weight === anchors.ws, a.outputGate.weight === anchors.wg,
                a.keyProjection.weight === anchors.wk, a.valueProjection.weight === anchors.wv,
                a.outputProjection.weight === anchors.wo,
                layer.postAttentionConvolution.weight === anchors.pa,
                layer.postMLPConvolution.weight === anchors.pm,
                layer.mlp.router.weight === anchors.r,
                layer.attentionInput?.query === anchors.aq, layer.mlpInput.query === anchors.mq,
                layer.mlpNorm.weight === mlpNorms[0],
                layer.controllers?.query.forget === anchors.qf,
                layer.controllers?.mlp.forget === anchors.mf,
                Self.bankMatches(layer.mlp.experts.gateUp, gateUp),
                Self.bankMatches(layer.mlp.experts.down, downBank)
            else { return false }
            if layer.isFull {
                return layer.queryNorm?.weight === inputNorms[0]
                    && layer.keyNorm?.weight === inputNorms[1]
                    && layer.valueNorm?.weight === inputNorms[2]
                    && (a.keyConvolution as? Inkling2DynamicShortConvolution)?.staticWeight
                        === anchors.kc
                    && (a.valueConvolution as? Inkling2DynamicShortConvolution)?.staticWeight
                        === anchors.vc
            }
            return layer.inputNorm?.weight === inputNorms[0]
                && (a.keyConvolution as? Inkling2ShortConvolution)?.weight === anchors.kc
                && (a.valueConvolution as? Inkling2ShortConvolution)?.weight === anchors.vc
        }
    }

    static func prepareLayer(_ layer: Inkling2DecoderLayer, dtype: DType, hidden: Int)
        -> PreparedLayer?
    {
        PreparedLayer(layer, dtype: dtype, hidden: hidden)
    }

    static func decoderLayer(
        _ layer: Inkling2DecoderLayer, _ hidden: MLXArray, blocks: [MLXArray],
        messages: MLXArray?, slot: Int, state: Inkling2StepState
    ) -> MLXArray? {
        guard fusedLayerActive, let step = StepContext(inputs: hidden, state: state),
            let prep = PreparedLayer(layer, dtype: step.dtype, hidden: step.h)
        else { return nil }
        return decoderLayer(
            layer, prepared: prep, hidden, blocks: blocks, flatMessages: nil, messages: messages,
            slot: slot, state: state, step: step)
    }

    private static func attentionProducts(
        _ prep: PreparedLayer, flat: MLXArray, blocks: [MLXArray], msg: MLXArray?, eps: Float,
        step: StepContext
    ) -> MLXArray? {
        let (b, h, rows, dtype, lc) = (step.b, step.h, step.rows, step.dtype, step.launchCache)
        let qkvSlcBytes =
            (rows >= 1 && rows <= 4 && Inkling2Diagnostics.section == nil
                && Inkling2BytesProjection.slcTouchQkvMB > 0)
            ? (Inkling2BytesProjection.slcTouchQkvMB * 1024 * 1024) : 0
        var qkvSlcOrderDep: MLXArray? = nil

        var projectionPairs: MLXArray?
        let keepPairs: ((MLXArray) -> Void)?
        if b == 1 && Inkling2BytesProjection.pairedRows(rows) && h % 32 == 0 && dtype == .bfloat16
            && Inkling2BytesProjection.projectionPairsEnabled
        {
            keepPairs = { projectionPairs = $0 }
        } else {
            keepPairs = nil
        }
        let expectedPlanes =
            (prep.attnGateModules != nil && msg != nil)
            ? prep.tailNorms.count : prep.inputNorms.count
        let expectedPairedPlan = (expectedPlanes > 1) ? prep.pairedDistinct : prep.pairedShared
        let usePairsOnly =
            pairsOnlyEnabled && keepPairs != nil && Inkling2Diagnostics.section == nil
            && (expectedPairedPlan?.isReady(planes: expectedPlanes, k: h, rows: rows) ?? false)
        let normed: MLXArray
        var tailInputs: (partial: [MLXArray], norms: [MLXArray])?
        if let gateModules = prep.attnGateModules, let msg {
            let fusedDown = rowMixDown(
                partial: flat, convolved: nil, blocks: blocks, queries: prep.attnQueryFP32,
                norms: prep.mixNorms,
                gates: gateModules, messages: msg, msg0: 0, eps: eps, dtype: dtype, rows: rows,
                hidden: h,
                preValidatedDown: prep.attnGateDown, epsParams: prep.epsParams, launchCache: lc)
            let prepOut =
                fusedDown
                ?? rowMix(
                    partial: flat, convolved: nil, blocks: blocks, queries: prep.attnQueryFP32,
                    norms: prep.mixNorms,
                    gates: true, messages: msg, msg0: 0, eps: eps, dtype: dtype, rows: rows,
                    hidden: h,
                    epsParams: prep.epsParams, launchCache: lc)
            if rows > 1,
                let flatNormed = messageGatesFlatAndScale(
                    gateModules, pre: fusedDown == nil ? prepOut[0] : nil, down: fusedDown?[1],
                    hg: fusedDown?[0] ?? prepOut[1], messages: msg, msg0: 0, norms: prep.tailNorms,
                    eps: eps,
                    dtype: dtype, rows: rows, hidden: h, precomputedFG: prep.attnGateFG,
                    epsParams: prep.epsParams, launchCache: lc, onProjectionPairs: keepPairs,
                    pairsOnly: usePairsOnly,
                    onVals: qkvSlcBytes > 0 ? { qkvSlcOrderDep = $0 } : nil)
            {
                normed = flatNormed
            } else {
                guard
                    let partial = messageGatesPartial(
                        gateModules, pre: fusedDown == nil ? prepOut[0] : nil, down: fusedDown?[1],
                        hg: fusedDown?[0] ?? prepOut[1], messages: msg, msg0: 0,
                        norms: prep.tailNorms,
                        dtype: dtype, rows: rows, hidden: h, precomputedFG: prep.attnGateFG,
                        launchCache: lc)
                else { return nil }
                if rows == 1 {
                    tailInputs = (partial, prep.tailNorms)
                    normed = partial[0]
                } else {
                    normed = gateTailScale(
                        partial, norms: prep.tailNorms, eps: eps, dtype: dtype, rows: rows,
                        hidden: h, epsParams: prep.epsParams, launchCache: lc)
                }
            }
        } else {
            normed =
                rowMix(
                    partial: flat, convolved: nil, blocks: blocks, queries: prep.attnQueryFP32,
                    norms: prep.inputNorms,
                    gates: false, messages: nil, msg0: 0, eps: eps, dtype: dtype, rows: rows,
                    hidden: h,
                    epsParams: prep.epsParams, launchCache: lc, onProjectionPairs: keepPairs,
                    pairsOnly: usePairsOnly)[0]
            if qkvSlcBytes > 0 { qkvSlcOrderDep = flat }
        }
        let distinct = normed.dim(0) > 1
        Inkling2Diagnostics.section?("inputs", [normed])

        let projSpec = distinct ? prep.projDistinct : prep.projShared
        let transformed = tailInputs.flatMap { tail in
            projSpec.flatMap {
                transformedProduct(
                    .gateTails(
                        vals: tail.partial[0], parts: tail.partial[1], norms: tail.norms, eps: eps),
                    prepared: $0, dtype: dtype, outType: dtype, epsParams: prep.epsParams,
                    launchCache: lc)
            }
        }
        let qkvTouch = qkvSlcOrderDep.map { (bytes: qkvSlcBytes, orderDep: $0) }
        let pairedPlan = distinct ? prep.pairedDistinct : prep.pairedShared
        let products: MLXArray
        if let transformed {
            products = transformed
        } else if let projectionPairs,
            let paired = pairedPlan?.product(projectionPairs, rows: rows, touch: qkvTouch)
        {
            products = paired
        } else {
            let viaScale =
                tailInputs.map {
                    gateTailScale(
                        $0.partial, norms: $0.norms, eps: eps, dtype: dtype, rows: rows, hidden: h,
                        epsParams: prep.epsParams, launchCache: lc)
                } ?? normed
            let inputs =
                distinct
                ? [plane(viaScale, 0), plane(viaScale, 1), plane(viaScale, 2)]
                : [plane(viaScale, 0)]
            guard let projSpec else {
                preconditionFailure(
                    "Inkling2 fused layer: projection shapes changed after the check")
            }
            let qkvSlcDep = qkvTouch.flatMap { touch in
                Inkling2BytesProjection.cachedPreTile(projSpec.segments.map(\.weight)).flatMap {
                    Inkling2BytesProjection.slcTouch(
                        $0, byteCount: touch.bytes, orderDep: touch.orderDep)
                }
            }
            products = segmentedProduct(
                inputs, prepared: projSpec, dtype: dtype, rows: rows, outType: dtype,
                launchCache: lc, projectionPairs: projectionPairs, slcDep: qkvSlcDep)
        }
        return products
    }

    static func decoderLayer(
        _ layer: Inkling2DecoderLayer, prepared prep: PreparedLayer, _ hidden: MLXArray,
        blocks: [MLXArray], flatMessages: MLXArray?, messages: MLXArray?, slot: Int,
        state: Inkling2StepState, step: StepContext
    ) -> MLXArray? {
        guard fusedLayerActive else { return nil }
        let (b, l, h, rows, dtype) = (step.b, step.l, step.h, step.rows, step.dtype)
        let attention = layer.attention
        let isFull = layer.isFull
        let topK = layer.mlp.router.topK
        let mlpBlocks = layer.isBlockBoundary ? blocks + [hidden] : blocks
        guard rows <= maximumExpertRows, rows * topK <= Int(UInt16.max), blocks.count <= 6,
            mlpBlocks.count <= 6
        else { return nil }
        let msg: MLXArray?
        if let flatMessages {
            guard flatMessages.shape == [rows, 4, h] else { return nil }
            msg = flatMessages
        } else if let messages {
            guard messages.shape == [b, l, 4, h] else { return nil }
            msg = messages.reshaped(rows, 4, h)
        } else {
            msg = nil
        }
        let lc = step.launchCache
        let eps = attention.eps
        let flat = hidden.reshaped(rows, h)
        let convSlot = step.engine?.packedConvStates(slot: slot)
        let products: MLXArray
        if layer.index == 0, blocks.isEmpty, msg == nil,
            let cached = step.engine?.firstVisitProducts
        {
            products = cached
        } else {
            guard
                let p = attentionProducts(
                    prep, flat: flat, blocks: blocks, msg: msg, eps: eps, step: step)
            else { return nil }
            products = p
        }
        let ntot = prep.ntot
        let engine = step.engine
        let capture = step.capture
        let convKernel = prep.convKernel
        let (heads, kvHeads, headDim, rel) = (
            attention.heads, attention.kvHeads, attention.headDim, prep.rel
        )
        let kvWidth = kvHeads * headDim
        let relProj = attention.relativeProjection.proj
        func runUnfusedPrep() -> [MLXArray] {
            let kv = engine?.keyValueStates(slot: slot)
            let keyPrev =
                kv?.key ?? state.convState(slot: slot, .key)
                ?? MLXArray.zeros([b, convKernel - 1, kvWidth], dtype: dtype)
            let valPrev =
                kv?.value ?? state.convState(slot: slot, .value)
                ?? MLXArray.zeros([b, convKernel - 1, kvWidth], dtype: dtype)
            var prepKey = LaunchKey(
                kernel: 32, dtype: dtype, weightType: prep.queryClipScaleDType, a: ntot, b: rows,
                c: l)
            prepKey.d = prep.prepKeyDBase + (capture ? 1 << 40 : 0)
            prepKey.e = prep.prepKeyE
            prepKey.f = prep.prepKeyF
            return lc.launch(prepKey) {
                attentionPrepKernel.prepare(
                    template: [
                        ("T", dtype), ("HEADS", heads), ("KVH", kvHeads), ("D", headDim),
                        ("DR", rel),
                        ("NTOT", ntot), ("QO", 0), ("RO", prep.ro), ("SO", prep.so),
                        ("KO", prep.ko), ("VO", prep.vo),
                        ("KDO", isFull ? prep.kdo : 0), ("VDO", isFull ? prep.vdo : 0),
                        ("LC", l == 1 ? 1 : 0), ("FULL", isFull), ("KS", convKernel),
                        ("RR", referenceRounding), ("CAP", capture),
                    ],
                    grid: (32, heads + 2 * kvHeads + (rel <= 16 ? (heads + 1) / 2 : heads), rows),
                    threadGroup: (32, 1, 1),
                    outputShapes: [
                        [rows, heads, headDim], [rows, kvHeads, headDim], [rows, kvHeads, headDim],
                        [rows, heads, rel], [rows, heads],
                        [capture ? rows : b, convKernel - 1, 2 * kvWidth],
                    ],
                    outputDTypes: [dtype, dtype, dtype, dtype, dtype, dtype])
            }([
                products, attention.queryClip.scale, attention.relativeClip.scale, prep.keyStatic,
                prep.valueStatic, keyPrev, valPrev, step.positionsInt32, prep.attnPrepParams,
                step.tokensParams, liveRowsScalar(allowSkip: b == 1 && l > 1),
            ])
        }
        let attended: MLXArray
        let convOut: MLXArray
        var attPregated = false
        var attPrepacked = false
        let postAttnPrevEarly =
            convSlot?.postAttention ?? state.convState(slot: slot, .postAttention)
            ?? MLXArray.zeros([b, convKernel - 1, h], dtype: dtype)
        // Pregate only when the fused oProj below is certain to take it (same predicate).
        let cachedOProjBank =
            (engine != nil && Inkling2Diagnostics.section == nil
                && convKernel == 4 && dtype == .bfloat16)
            ? Inkling2BytesProjection.oProjPostAttnConvBank(
                rows: rows, k: heads * headDim, products: products, offset: prep.go,
                weight: attention.outputProjection.weight, convState: postAttnPrevEarly,
                convWeight: prep.postAttnConvFlat, hidden: flat, tokens: l)
            : nil
        let pregateGO: Int? =
            Inkling2BytesProjection.attnPregateEnabled && cachedOProjBank != nil
            ? prep.go : nil
        let oProjPrepack =
            Inkling2BytesProjection.oProjPrepackEnabled
            && pregateGO != nil && b == 1 && (1 ... 4).contains(l)
            && (cachedOProjBank.map {
                Inkling2BytesProjection.oProjPostAttnWillUsePre(
                    bank: $0, k: heads * headDim, n: attention.outputProjection.weight.dim(0))
            } ?? false)
        if Inkling2PagedAttention.fusedAttnPrepActive, let engine, let convSlot,
            !(isFull && engine.hasExplicitPositions),
            convKernel == 4, l <= 4, rel <= Inkling2PagedAttention.maximumRelativeDim,
            Inkling2PagedAttention.supportedHeadDims.contains(headDim),
            b <= Inkling2PagedAttention.fusedMaximumBatch,
            let fusedRes = engine.attendFusedPrep(
                slot: slot, batch: b, queries: l, queryHeads: heads, kvHeads: kvHeads,
                headDim: headDim,
                window: attention.window, scale: attention.scale, relativeProjection: relProj,
                prep: {
                    var fp = Inkling2PagedAttention.FusedPrepInputs(
                        products: products, queryScale: attention.queryClip.scale,
                        relativeScale: attention.relativeClip.scale, keyStatic: prep.keyStatic,
                        valueStatic: prep.valueStatic, convPrev: convSlot.conv,
                        params: prep.attnPrepParams,
                        ntot: ntot, ro: prep.ro, so: prep.so, ko: prep.ko, vo: prep.vo,
                        kdo: prep.kdo, vdo: prep.vdo, isFull: isFull,
                        referenceRounding: referenceRounding, capture: capture)
                    fp.gateOffset = pregateGO
                    fp.prepackOProj = oProjPrepack
                    return fp
                }(),
                fallback: {
                    let prepared = runUnfusedPrep()
                    let relativeStates = prepared[3].reshaped(b, l, heads, rel)
                    let relativeLogits =
                        step.needsRelativeLogits
                        ? Inkling2RowExact.matmul(relativeStates, transposedWeight: relProj.T)
                            .transposed(0, 2, 1, 3)
                        : step.dummyT
                    let inputs = Inkling2AttentionInputs(
                        queries: prepared[0].reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3),
                        keys: prepared[1].reshaped(b, l, kvHeads, headDim).transposed(0, 2, 1, 3),
                        values: prepared[2].reshaped(b, l, kvHeads, headDim).transposed(0, 2, 1, 3),
                        relativeLogits: relativeLogits, relativeStates: relativeStates,
                        relativeProjection: relProj,
                        sinks: prepared[4].reshaped(b, l, heads).transposed(0, 2, 1),
                        positions: state.positions, window: attention.window, scale: attention.scale
                    )
                    return (inputs, prepared[5])
                })
        {
            attended = fusedRes.output
            convOut = fusedRes.convState
            attPregated = fusedRes.gated
            attPrepacked = fusedRes.prepacked
        } else {
            let prepared = runUnfusedPrep()
            if engine == nil {
                state.setConvState(
                    slot: slot, .key, prepared[5][.ellipsis, ..<kvWidth],
                    input: products[0..., prep.ko ..< prep.ko + kvWidth].reshaped(b, l, kvWidth))
                state.setConvState(
                    slot: slot, .value, prepared[5][.ellipsis, kvWidth...],
                    input: products[0..., prep.vo ..< prep.vo + kvWidth].reshaped(b, l, kvWidth))
            }
            let relativeStates = prepared[3].reshaped(b, l, heads, rel)
            let relativeLogits =
                step.needsRelativeLogits
                ? Inkling2RowExact.matmul(relativeStates, transposedWeight: relProj.T).transposed(
                    0, 2, 1, 3) : step.dummyT
            attended = state.attend(
                slot: slot,
                Inkling2AttentionInputs(
                    queries: prepared[0].reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3),
                    keys: prepared[1].reshaped(b, l, kvHeads, headDim).transposed(0, 2, 1, 3),
                    values: prepared[2].reshaped(b, l, kvHeads, headDim).transposed(0, 2, 1, 3),
                    relativeLogits: relativeLogits, relativeStates: relativeStates,
                    relativeProjection: relProj,
                    sinks: prepared[4].reshaped(b, l, heads).transposed(0, 2, 1),
                    positions: state.positions, window: attention.window, scale: attention.scale))
            convOut = prepared[5]
        }

        let width = heads * headDim
        let go = prep.go
        let flatAtt = attPrepacked ? attended : attended.reshaped(rows, width)
        let postAttnPrev = postAttnPrevEarly
        let mlpGate = layer.controllers?.mlp
        let mlpEps = layer.mlpNorm.eps
        let router = layer.mlp.router
        let residual: MLXArray
        let postAttnState: MLXArray
        let mlpInput: MLXArray
        var mlpTail: [MLXArray]?
        var fusedRoute:
            (indices: MLXArray, weights: MLXArray, selection: MLXArray, packedPlan: Bool)?
        let canPackPlan =
            b == 1 && convKernel == 4
            && canUsePackedPlan(
                dtype: dtype, rows: rows, experts: prep.gateUp.experts, topK: router.topK,
                gateUp: prep.gateUp, down: prep.downBank)
        let oProjSlcBytes =
            (rows >= 1 && rows <= 4 && engine != nil && Inkling2Diagnostics.section == nil
                && Inkling2BytesProjection.slcTouchOProjMB > 0)
            ? (Inkling2BytesProjection.slcTouchOProjMB * 1024 * 1024) : 0
        let oProjSlcDep: MLXArray? =
            (oProjSlcBytes > 0)
            ? cachedOProjBank?.packedPreTile.flatMap {
                Inkling2BytesProjection.slcTouch($0, byteCount: oProjSlcBytes, orderDep: products)
            }
            : nil
        var moeSlcDep: MLXArray? = nil
        let moeSlcActive =
            rows >= 2 && rows <= 4 && Inkling2Diagnostics.section == nil
            && Inkling2BytesProjection.slcMoeExp > 0
        if engine != nil, Inkling2Diagnostics.section == nil, convKernel == 4,
            let fusedPost = Inkling2BytesProjection.oProjPostAttnConv(
                attended: flatAtt,
                products: products,
                offset: go,
                weight: attention.outputProjection.weight,
                convState: postAttnPrev,
                convWeight: prep.postAttnConvFlat,
                hidden: flat,
                tokens: l,
                tokensParams: step.tokensParams,
                boundary: layer.isBlockBoundary,
                capture: capture,
                referenceRounding: referenceRounding,
                allowLiveRowsSkip: b == 1 && l > 1,
                pregated: attPregated,
                prepacked: attPrepacked,
                preResolvedBank: cachedOProjBank,
                slcDep: oProjSlcDep)
        {
            residual = fusedPost.residual
            postAttnState = fusedPost.convState
            let expertScope = step.expertSlotScope(slot: slot)
            let prediction =
                moeSlcActive
                ? prep.predictedExpertIds(
                    scope: expertScope, preferPrevPass: msg != nil,
                    stepHint: step.passRoutingHint)
                : nil
            let moeTouchW: MLXArray
            if prediction != nil && prep.gateUp.format == .mxfp8 && (expertMoeR2Opt & 4) != 0 {
                moeTouchW = Inkling2MXPlane.decode(prep.gateUp.weight) ?? prep.gateUp.weight
            } else if prediction != nil && prep.gateUp.format == .nvfp4
                && Inkling2ExpertWeightTiles.upEnabled
            {
                moeTouchW =
                    Inkling2ExpertWeightTiles.lookup(prep.gateUp.weight) ?? prep.gateUp.weight
            } else {
                moeTouchW = prep.gateUp.weight
            }
            func touch(_ dep: MLXArray, _ startKB: Int, _ spanKB: Int) -> MLXArray? {
                guard let prediction else { return nil }
                return Inkling2BytesProjection.slcTouchExpertsRanked(
                    moeTouchW, experts: prep.gateUp.experts, predIds: prediction.ids,
                    predLiveRows: prediction.liveRows, orderDep: dep, startKB: startKB,
                    spanKB: spanKB)
            }
            let waves =
                (b == 1 && ((rows == 3 && canPackPlan) || rows == 4) && mlpGate != nil && msg != nil
                    && prep.gateUp.format == .nvfp4 && moeTouchW.nbytes == 128 * 2304 * 1152)
                ? Inkling2BytesProjection.expertTouchWaves : 1
            if waves == 1 { moeSlcDep = touch(residual, 0, 1024) }
            if let mlpGate, let msg {
                // Depends aliases the original input. The next kernel binds only
                // that buffer. The touch and the mix both read the residual.
                let early = waves > 1 ? touch(residual, 0, 768) : nil
                let mixInput =
                    early.map { depends(input: residual, dependencies: [$0]) } ?? residual
                let postDown = rowMixDown(
                    partial: mixInput, convolved: nil, blocks: mlpBlocks,
                    queries: prep.mlpQueryFP32, norms: prep.mlpNorms,
                    gates: [mlpGate], messages: msg, msg0: 3, eps: mlpEps, dtype: dtype, rows: rows,
                    hidden: h,
                    preValidatedDown: prep.mlpGateDown, epsParams: prep.mlpEpsParams,
                    launchCache: lc)
                let post =
                    postDown
                    ?? rowMix(
                        partial: mixInput, convolved: nil, blocks: mlpBlocks,
                        queries: prep.mlpQueryFP32, norms: prep.mlpNorms,
                        gates: true, messages: msg, msg0: 3, eps: mlpEps, dtype: dtype, rows: rows,
                        hidden: h,
                        epsParams: prep.mlpEpsParams, launchCache: lc)
                let hg = postDown?[0] ?? post[1]
                let middle = waves == 3 ? touch(hg, 768, 384) : nil
                let gateInput = middle.map { depends(input: hg, dependencies: [$0]) } ?? hg
                // The last span retains the existing direct dependency into gate/up.
                // Its predecessor has already crossed a mix or gate buffer barrier.
                if let early {
                    moeSlcDep = touch(middle ?? early, middle == nil ? 768 : 1152, 768)
                }
                if rows >= 2,
                    let fr = messageGatesFlatScaleAndRouter(
                        mlpGate, pre: postDown == nil ? post[0] : nil, down: postDown?[1],
                        hg: gateInput, messages: msg, msg0: 3, norm: prep.mlpNorms[0],
                        router: router, routerWeight: prep.routerHalfWeight, eps: mlpEps,
                        dtype: dtype, rows: rows, hidden: h, precomputedFG: prep.mlpGateFG,
                        epsParams: prep.mlpEpsParams, packPlan: canPackPlan, launchCache: lc)
                {
                    mlpInput = fr.mlpInput
                    fusedRoute = (fr.indices, fr.weights, fr.selection, canPackPlan)
                } else if !(rows == 1 && routerTailOnLoad),
                    let flatMlp = messageGatesFlatAndScale(
                        [mlpGate], pre: postDown == nil ? post[0] : nil, down: postDown?[1],
                        hg: postDown?[0] ?? post[1], messages: msg, msg0: 3, norms: prep.mlpNorms,
                        eps: mlpEps,
                        dtype: dtype, rows: rows, hidden: h, precomputedFG: prep.mlpGateFG,
                        epsParams: prep.mlpEpsParams, launchCache: lc)
                {
                    mlpInput = plane(flatMlp, 0)
                } else {
                    guard
                        let partial = messageGatesPartial(
                            [mlpGate], pre: postDown == nil ? post[0] : nil, down: postDown?[1],
                            hg: postDown?[0] ?? post[1],
                            messages: msg, msg0: 3, norms: prep.mlpNorms, dtype: dtype, rows: rows,
                            hidden: h,
                            precomputedFG: prep.mlpGateFG, launchCache: lc)
                    else { preconditionFailure("Inkling2 fused layer: message gate not covered") }
                    mlpTail = partial
                    mlpInput = plane(
                        gateTailScale(
                            partial, norms: prep.mlpNorms, eps: mlpEps, dtype: dtype, rows: rows,
                            hidden: h, epsParams: prep.mlpEpsParams, launchCache: lc), 0)
                }
            } else if let fr = rowMixGivenNormRouter(
                partial: residual, blocks: mlpBlocks, queries: prep.mlpQueryFP32,
                norm: prep.mlpNorms[0],
                router: router, routerWeight: prep.routerHalfWeight, eps: mlpEps,
                dtype: dtype, rows: rows, hidden: h, epsParams: prep.mlpEpsParams,
                packPlan: canPackPlan, launchCache: lc)
            {
                mlpInput = fr.mlpInput
                fusedRoute = (fr.indices, fr.weights, fr.selection, canPackPlan)
            } else {
                let post = rowMix(
                    partial: residual, convolved: nil, blocks: mlpBlocks,
                    queries: prep.mlpQueryFP32, norms: prep.mlpNorms,
                    gates: false, messages: nil, msg0: 3, eps: mlpEps, dtype: dtype, rows: rows,
                    hidden: h,
                    epsParams: prep.mlpEpsParams, launchCache: lc)
                mlpInput = plane(post[0], 0)
            }
        } else {
            precondition(
                !attPregated, "Inkling2 fused layer: pregated attention without the fused oProj")
            let fusedProjected =
                rows == 1
                ? prep.woSpec.flatMap {
                    transformedProduct(
                        .outputGate(attended: flatAtt, products: products, offset: go),
                        prepared: $0, dtype: dtype, outType: dtype, epsParams: prep.zeroParams,
                        launchCache: lc)
                }
                : Inkling2BytesProjection.outputGateProduct(
                    attended: flatAtt, products: products, offset: go,
                    weight: attention.outputProjection.weight, outType: dtype)
            let projected: MLXArray
            if let fusedProjected {
                projected = fusedProjected
            } else {
                var gateKey = LaunchKey(kernel: 33, dtype: dtype, a: width, b: rows, c: ntot)
                gateKey.d = go
                let gated = lc.launch(gateKey) {
                    outputGateKernel.prepare(
                        template: [("T", dtype), ("W", width), ("NTOT", ntot), ("GO", go)],
                        grid: ((rows * width + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
                        outputShapes: [[rows, width]], outputDTypes: [dtype])
                }([attended.reshaped(rows, width), products])[0]
                if let woSpec = prep.woSpec {
                    projected = segmentedProduct(
                        [gated], prepared: woSpec, dtype: dtype, rows: rows, outType: dtype,
                        launchCache: lc)
                } else {
                    guard
                        let seg = segmentedProduct(
                            [gated], [Segment(input: 0, weight: attention.outputProjection.weight)],
                            outType: dtype)
                    else {
                        preconditionFailure("Inkling2 fused layer: output projection not covered")
                    }
                    projected = seg
                }
            }
            Inkling2Diagnostics.section?("attention", [projected])

            let postConv = (
                a: projected, state: postAttnPrev, weight: layer.postAttentionConvolution.weight,
                hidden: flat, boundary: layer.isBlockBoundary, tokens: l
            )
            if let mlpGate, let msg {
                let postDown = rowMixDown(
                    partial: nil, convolved: postConv, blocks: mlpBlocks,
                    queries: prep.mlpQueryFP32, norms: prep.mlpNorms,
                    gates: [mlpGate], messages: msg, msg0: 3, eps: mlpEps, dtype: dtype, rows: rows,
                    hidden: h,
                    capture: capture, flatWeight: prep.postAttnConvFlat, convKernel: convKernel,
                    preValidatedDown: prep.mlpGateDown, epsParams: prep.mlpEpsParams,
                    tokensParams: step.tokensParams, launchCache: lc)
                let post =
                    postDown
                    ?? rowMix(
                        partial: nil, convolved: postConv, blocks: mlpBlocks,
                        queries: prep.mlpQueryFP32, norms: prep.mlpNorms,
                        gates: true, messages: msg, msg0: 3, eps: mlpEps, dtype: dtype, rows: rows,
                        hidden: h,
                        capture: capture, flatWeight: prep.postAttnConvFlat, convKernel: convKernel,
                        epsParams: prep.mlpEpsParams, tokensParams: step.tokensParams,
                        launchCache: lc)
                residual = post[post.count - 2]
                postAttnState = post[post.count - 1]
                if engine == nil {
                    state.setConvState(
                        slot: slot, .postAttention, postAttnState,
                        input: projected.reshaped(b, l, h))
                }
                if rows >= 2,
                    let fr = messageGatesFlatScaleAndRouter(
                        mlpGate, pre: postDown == nil ? post[0] : nil, down: postDown?[1],
                        hg: postDown?[0] ?? post[1], messages: msg, msg0: 3, norm: prep.mlpNorms[0],
                        router: router, routerWeight: prep.routerHalfWeight, eps: mlpEps,
                        dtype: dtype, rows: rows, hidden: h, precomputedFG: prep.mlpGateFG,
                        epsParams: prep.mlpEpsParams, packPlan: canPackPlan, launchCache: lc)
                {
                    mlpInput = fr.mlpInput
                    fusedRoute = (fr.indices, fr.weights, fr.selection, canPackPlan)
                } else if !(rows == 1 && routerTailOnLoad),
                    let flatMlp = messageGatesFlatAndScale(
                        [mlpGate], pre: postDown == nil ? post[0] : nil, down: postDown?[1],
                        hg: postDown?[0] ?? post[1], messages: msg, msg0: 3, norms: prep.mlpNorms,
                        eps: mlpEps,
                        dtype: dtype, rows: rows, hidden: h, precomputedFG: prep.mlpGateFG,
                        epsParams: prep.mlpEpsParams, launchCache: lc)
                {
                    mlpInput = plane(flatMlp, 0)
                } else {
                    guard
                        let partial = messageGatesPartial(
                            [mlpGate], pre: postDown == nil ? post[0] : nil, down: postDown?[1],
                            hg: postDown?[0] ?? post[1],
                            messages: msg, msg0: 3, norms: prep.mlpNorms, dtype: dtype, rows: rows,
                            hidden: h,
                            precomputedFG: prep.mlpGateFG, launchCache: lc)
                    else { preconditionFailure("Inkling2 fused layer: message gate not covered") }
                    mlpTail = partial
                    mlpInput = plane(
                        gateTailScale(
                            partial, norms: prep.mlpNorms, eps: mlpEps, dtype: dtype, rows: rows,
                            hidden: h, epsParams: prep.mlpEpsParams, launchCache: lc), 0)
                }
            } else if let fr = rowMixConvNormRouter(
                convolved: postConv, blocks: mlpBlocks, queries: prep.mlpQueryFP32,
                norm: prep.mlpNorms[0],
                router: router, routerWeight: prep.routerHalfWeight, eps: mlpEps,
                dtype: dtype, rows: rows, hidden: h, capture: capture,
                flatWeight: prep.postAttnConvFlat, convKernel: convKernel,
                epsParams: prep.mlpEpsParams, tokensParams: step.tokensParams,
                packPlan: canPackPlan, launchCache: lc)
            {
                mlpInput = fr.mlpInput
                residual = fr.residual
                postAttnState = fr.postAttnState
                fusedRoute = (fr.indices, fr.weights, fr.selection, canPackPlan)
                if engine == nil {
                    state.setConvState(
                        slot: slot, .postAttention, postAttnState,
                        input: projected.reshaped(b, l, h))
                }
            } else {
                let post = rowMix(
                    partial: nil, convolved: postConv, blocks: mlpBlocks,
                    queries: prep.mlpQueryFP32, norms: prep.mlpNorms,
                    gates: false, messages: nil, msg0: 3, eps: mlpEps, dtype: dtype, rows: rows,
                    hidden: h,
                    capture: capture, flatWeight: prep.postAttnConvFlat, convKernel: convKernel,
                    epsParams: prep.mlpEpsParams, tokensParams: step.tokensParams, launchCache: lc)
                residual = post[post.count - 2]
                postAttnState = post[post.count - 1]
                if engine == nil {
                    state.setConvState(
                        slot: slot, .postAttention, postAttnState,
                        input: projected.reshaped(b, l, h))
                }
                mlpInput = plane(post[0], 0)
            }
        }
        Inkling2Diagnostics.section?("post-attention", [mlpInput, residual])

        let indices: MLXArray
        let routeWeights: MLXArray
        let selection: MLXArray
        let packedPlan: Bool
        if let fr = fusedRoute {
            (indices, routeWeights, selection, packedPlan) = fr
        } else {
            packedPlan = false
            let routerOnLoad =
                rows == 1 && routerTailOnLoad
                ? mlpTail.flatMap {
                    transformedProduct(
                        .gateTails(vals: $0[0], parts: $0[1], norms: prep.mlpNorms, eps: mlpEps),
                        [Segment(input: 0, weight: prep.routerHalfWeight)], k: h, dtype: dtype,
                        outType: .float32)
                } : nil
            if routerOnLoad == nil, rows == 1, let fused = routerSelectOneRow(router, mlpInput) {
                (indices, routeWeights, selection) = fused
            } else if routerOnLoad == nil, rows >= 2, rows <= 8,
                let fused = routerFusedMultiRow(router, mlpInput)
            {
                (indices, routeWeights, selection) = fused
            } else {
                guard
                    let logits = routerOnLoad
                        ?? routerFew(mlpInput, weight: prep.routerHalfWeight)
                        ?? segmentedProduct(
                            [mlpInput], [Segment(input: 0, weight: prep.routerHalfWeight)],
                            outType: .float32)
                else { preconditionFailure("Inkling2 fused layer: router not covered") }
                (indices, routeWeights, selection) = select(router, logits: logits)
            }
        }
        Inkling2Diagnostics.routerIndices?(indices)
        Inkling2Diagnostics.routerSelection?(selection)
        Inkling2Diagnostics.section?("router", [indices, routeWeights])
        let postMLPPrev =
            convSlot?.postMLP ?? state.convState(slot: slot, .postMLP)
            ?? MLXArray.zeros([b, convKernel - 1, h], dtype: dtype)
        let writeRT = engine == nil || Inkling2Diagnostics.section != nil
        let postMLPGated = (b == 1 && capture && convKernel == 4 && (2 ... 8).contains(l))
        // Capture verify visits: let the NVFP4 down launch fold in the 1D capture post-MLP.
        let fusedPost: FusedPostRequest? =
            fusedDownPostEnabled && postMLPGated && postMLPCapture1DActive
            ? FusedPostRequest(
                indices: indices, routeWeights: routeWeights, postMLPPrev: postMLPPrev,
                convFlat: prep.postMLPConvFlat, residual: residual, postAttnState: postAttnState,
                liveRows: liveRowsScalar(allowSkip: true),
                sibling: (l == 3 || l == 4 ? Inkling2SiblingVerify.current : nil)
                    ?? layerConstants.zeroInt32,
                rows: l, writeRT: writeRT, referenceRounding: referenceRounding)
            : nil
        if moeSlcActive {
            let curLiveRows = liveRowsScalar(allowSkip: true)
            prep.recordExpertIds(
                indices, liveRows: curLiveRows,
                scope: step.expertSlotScope(slot: slot),
                stepHint: step.passRoutingHint)
        }
        guard
            let expertOutputs = Self.$fusedPostRequest.withValue(
                fusedPost,
                operation: {
                    expertsUpDown(
                        mlpInput, indices: indices, gateUp: prep.gateUp, down: prep.downBank,
                        gateCap: layer.mlp.gateSoftcap, upCap: layer.mlp.upSoftcap,
                        skipDeadZero: postMLPGated && Inkling2Diagnostics.section == nil,
                        slcDep: moeSlcDep, launchCache: lc)
                })
        else { preconditionFailure("Inkling2 fused layer: experts not covered") }

        let finished: [MLXArray]
        if b == 1, !capture || l == 1, convKernel == 4, (1 ... 8).contains(l) {
            let tg = l == 1 ? 128 : 32
            var postKey = LaunchKey(kernel: 63, dtype: dtype, a: h, b: l, c: topK)
            postKey.d = (writeRT ? 1 : 0) + (packedPlan ? 2 : 0)
            finished = lc.launch(postKey) {
                postMLPSlidingKernel.prepare(
                    template: [
                        ("T", dtype), ("H", h), ("TOPK", topK), ("ROWS", l),
                        ("RR", referenceRounding), ("TG", tg), ("WRITE_RT", writeRT),
                        ("PACK_PLAN", packedPlan),
                    ],
                    grid: ((h + tg - 1) / tg * tg, 1, 1), threadGroup: (tg, 1, 1),
                    outputShapes: [[rows, h], writeRT ? [rows, h] : [1], [1, 3, 2 * h]],
                    outputDTypes: [dtype, dtype, dtype])
            }([
                expertOutputs, indices, routeWeights, postMLPPrev, prep.postMLPConvFlat, residual,
                postAttnState,
            ])
        } else if let fused = fusedPost?.result {
            finished = fused
        } else if b == 1, capture, convKernel == 4, (2 ... 8).contains(l) {
            finished = postMLPCapture(
                expertOutputs: expertOutputs, indices: indices, routeWeights: routeWeights,
                postMLPPrev: postMLPPrev, convFlat: prep.postMLPConvFlat, residual: residual,
                postAttnState: postAttnState, liveRows: liveRowsScalar(allowSkip: true),
                dtype: dtype, hidden: h, rows: l, topK: topK, writeRT: writeRT,
                packedPlan: packedPlan, launchCache: lc)
        } else {
            var postKey = LaunchKey(kernel: 34, dtype: dtype, a: h, b: rows, c: l)
            postKey.d = topK * 100 + convKernel
            postKey.e = capture ? 1 : 0
            finished = lc.launch(postKey) {
                postMLPKernel.prepare(
                    template: [
                        ("T", dtype), ("H", h), ("TOPK", topK), ("KS", convKernel),
                        ("LC", l == 1 ? 1 : 0), ("RR", referenceRounding), ("CAP", capture),
                    ],
                    grid: ((h + 255) / 256 * 256 * rows, 1, 1),
                    threadGroup: (postMLPThreadgroup, 1, 1),
                    outputShapes: [
                        [rows, h], [rows, h], [capture ? rows : b, convKernel - 1, 2 * h],
                    ], outputDTypes: [dtype, dtype, dtype])
            }([
                expertOutputs, indices, routeWeights, postMLPPrev, prep.postMLPConvFlat, residual,
                postAttnState, step.tokensParams,
            ])
        }
        Inkling2Diagnostics.section?("experts", [finished[1]])
        if let engine {
            engine.stagePackedConvStates(slot: slot, conv: convOut, ssm: finished[2], length: l)
        } else {
            state.setConvState(
                slot: slot, .postMLP, finished[2][.ellipsis, h...],
                input: finished[1].reshaped(b, l, h))
        }
        let output = finished[0].reshaped(b, l, h)
        Inkling2Diagnostics.section?("post-mlp", [output, finished[2]])
        decoderLayerInvocationHook?()
        return output
    }
}
