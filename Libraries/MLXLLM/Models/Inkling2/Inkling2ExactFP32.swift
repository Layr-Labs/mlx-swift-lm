// Full-FP32 products for Inkling 2 prefill (router logits, message gates,
// residual-mix scores): a tiled kernel with no TF32, whose per-row result does
// not depend on how many rows run together or how a prompt is chunked.
import Foundation
import MLX
import MLXLMCommon

enum Inkling2ExactFP32 {
    /// `DARKBLOOM_INKLING2_PREFILL_FP32_KERNEL=0` keeps the per-row gemv in prefill.
    static let enabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PREFILL_FP32_KERNEL", default: true)

    /// Test hook: overrides `enabled` for the current task.
    @TaskLocal static var override: Bool? = nil
    static var active: Bool { override ?? enabled }

    /// Certified NAX top-K screening for prefill `routePrefill` (`DARKBLOOM_INKLING2_CERT_ROUTER`):
    /// - `0`: exact `origin/main` dense FP32 matmul + `routerSelectKernel`
    /// - `1` (default when NAX available): 0-ULP certified Metal 4.0 NAX screen + exact FMA survivor recompute
    /// - `2`: diagnostic verify mode (runs both certified and exact dense on every visit, logs stats & verifies 0 mismatches)
    static let certRouterEnv: Int = {
        if let v = Inkling2Env.int("DARKBLOOM_INKLING2_CERT_ROUTER"), (0 ... 2).contains(v) {
            return v
        }
        return 1
    }()
    @TaskLocal static var certRouterOverride: Int? = nil
    static var certRouterMode: Int {
        guard active, Inkling2PrefillSwitches.naxPrefillActive,
            Inkling2PrefillSwitches.exactRouterActive
        else { return 0 }
        return certRouterOverride ?? certRouterEnv
    }

    /// `DARKBLOOM_INKLING2_EXACT_WEIGHT_CACHE=0` disables caching BF16 copies of FP32 router/gate
    /// weights (and the synchronous `arrayEqual` round-trip check) in `ExactWeightCache`.
    static let exactWeightCacheEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_EXACT_WEIGHT_CACHE", default: true)
    @TaskLocal static var exactWeightCacheOverride: Bool? = nil
    static var exactWeightCacheActive: Bool {
        (exactWeightCacheOverride ?? exactWeightCacheEnabled) && active
    }

    /// Outward safety multiplier on `gamma_K * ||x_r||_2 * ||w_e||_2` (`DARKBLOOM_INKLING2_CERT_ROUTER_CSAFE`, default `2.0`).
    static let certRouterCSafe: Float = {
        guard let v = Inkling2Env.float("DARKBLOOM_INKLING2_CERT_ROUTER_CSAFE"),
            v.isFinite, v >= 1.0
        else { return 2.0 }
        return v
    }()

    // K32 prompt logits and expert-ordered exact recomputation from benbuschmann, Yukon cbfbf882.
    private static let orderedK32Enabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_ORDERED_K32_ROUTER", default: true)

    private static let certNaxHeader = #"""
        #if __METAL_VERSION__ >= 400 && __has_include(<metal_tensor>) && __has_include(<metal_cooperative_tensor>)
        #include <metal_tensor>
        #include <metal_cooperative_tensor>
        #define INK2_ROUTER_TENSOR_INLINE 1
        #else
        #define INK2_ROUTER_TENSOR_INLINE 0
        #endif
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        namespace certnax {
        using namespace metal;
        inline short2 coord(uint lane) {
            const short qid = short(lane >> 2);
            const short fm = (qid & 4) | short((lane >> 1) & 3);
            const short fn = short(((qid & 2) | short(lane & 1)) * 4);
            return short2(fn, fm);
        }
        template <typename T>
        __attribute__((always_inline))
        inline void load_frag(thread vec<T, 8>& out, const device T* base, int o0, int o1) {
            const vec<T, 4> v0 = *(const device vec<T, 4>*)(base + o0);
            const vec<T, 4> v1 = *(const device vec<T, 4>*)(base + o1);
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; j++) { out[j] = v0[j]; out[4 + j] = v1[j]; }
        }
        template <typename T>
        __attribute__((always_inline))
        inline void load_pair(
            thread vec<T, 8>& out0, thread vec<T, 8>& out1,
            const device T* base, int o0, int o1, int o2, int o3) {
            load_frag(out0, base, o0, o1);
            load_frag(out1, base, o2, o3);
        }
        template <typename AT>
        __attribute__((always_inline))
        inline void mma(thread vec<float, 8>& c0, thread vec<float, 8>& c1, thread const vec<AT, 8>& a,
                        thread const vec<AT, 8>& b0, thread const vec<AT, 8>& b1) {
            constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
            auto ta = op.template get_left_input_cooperative_tensor<AT, AT, float>();
            auto tb = op.template get_right_input_cooperative_tensor<AT, AT, float>();
            auto tc = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; i++) { ta[i] = a[i]; tb[i] = b0[i]; tb[8 + i] = b1[i]; tc[i] = c0[i]; tc[8 + i] = c1[i]; }
            op.run(ta, tb, tc);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; i++) { c0[i] = tc[i]; c1[i] = tc[8 + i]; }
        }
        inline float exact_sigmoid(float x) {
            const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
            return x < 0.0f ? y : 1.0f - y;
        }
        }  // namespace certnax

        """#

    /// `y[m, n] = sum_k x[m, k] * w[n, k]`, FP32 in and out. Each thread owns a
    /// 4 x 4 block of outputs and folds k = 0, 1, ..., K - 1 in order with one
    /// `fma` per term, so an output depends only on its own row of `x` and of
    /// `w`: tile placement, the row count and zero padding never enter it.
    private static let kernel = MLXFast.metalKernel(
        name: "inkling2_exact_fp32_matmul_t",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: kernelSource,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: true
    )

    static var kernelSource: String {
        return """
            constexpr int BM = 64;
            constexpr int BN = 64;
            constexpr int BK = 16;
            alignas(16) threadgroup float xs[BK][BM + 1];
            alignas(16) threadgroup float ws[BK][BN + 1];
            const int M = x_shape[0];
            const int K = x_shape[1];
            const int N = w_shape[0];
            const int tx = thread_position_in_threadgroup.x;
            const int ty = thread_position_in_threadgroup.y;
            const int tid = ty * 16 + tx;
            const int m0 = threadgroup_position_in_grid.y * BM;
            const int n0 = threadgroup_position_in_grid.x * BN;
            float acc[4][4];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) {
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) { acc[i][j] = 0.0f; }
            }
            const bool kVec = (K & 3) == 0 && ((reinterpret_cast<ulong>(x) & 15ul) == 0ul)
                && ((reinterpret_cast<ulong>(w) & (sizeof(vec<WT, 4>) - 1ul)) == 0ul);
            for (int k0 = 0; k0 < K; k0 += BK) {
                if (kVec && k0 + BK <= K) {
                    const int r = tid >> 2, c = (tid & 3) << 2;
                    const int gm = m0 + r, gn = n0 + r;
                    const float4 vx = gm < M ? *(const device float4*)(x + size_t(gm) * K + k0 + c) : float4(0.0f);
                    xs[c + 0][r] = vx.x; xs[c + 1][r] = vx.y; xs[c + 2][r] = vx.z; xs[c + 3][r] = vx.w;
                    const vec<WT, 4> vw = gn < N ? *(const device vec<WT, 4>*)(w + size_t(gn) * K + k0 + c) : vec<WT, 4>(WT(0));
                    ws[c + 0][r] = static_cast<float>(vw[0]); ws[c + 1][r] = static_cast<float>(vw[1]);
                    ws[c + 2][r] = static_cast<float>(vw[2]); ws[c + 3][r] = static_cast<float>(vw[3]);
                } else {
                    for (int e = tid; e < BM * BK; e += 256) {
                        const int r = e / BK, c = e % BK, gm = m0 + r, gk = k0 + c;
                        xs[c][r] = (gm < M && gk < K) ? x[size_t(gm) * K + gk] : 0.0f;
                    }
                    for (int e = tid; e < BN * BK; e += 256) {
                        const int r = e / BK, c = e % BK, gn = n0 + r, gk = k0 + c;
                        ws[c][r] = (gn < N && gk < K) ? static_cast<float>(w[size_t(gn) * K + gk]) : 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int kmax = min(BK, K - k0);
                for (int kk = 0; kk < kmax; ++kk) {
                    float a[4], b[4];
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 4; ++i) { a[i] = xs[kk][ty * 4 + i]; b[i] = ws[kk][tx * 4 + i]; }
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 4; ++i)
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
                }
                if (k0 + BK < K) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int i = 0; i < 4; ++i) {
                const int gm = m0 + ty * 4 + i;
                for (int j = 0; j < 4; ++j) {
                    const int gn = n0 + tx * 4 + j;
                    if (gm < M && gn < N) y[size_t(gm) * N + gn] = acc[i][j];
                }
            }
            threadgroup_clear(tid, 256, xs, ws);
            """
    }

    /// `DARKBLOOM_INKLING2_PREFILL_FP32_TILES=0` keeps the 64 x 64 tile with
    /// 4 x 4 outputs a thread for every product.
    static let tilesEnabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PREFILL_FP32_TILES", default: true)

    /// Test hook: overrides `tilesEnabled` for the current task.
    @TaskLocal static var tilesOverride: Bool? = nil
    static var tilesActive: Bool { tilesOverride ?? tilesEnabled }

    /// A threadgroup's share of the product: `rows` x `columns` outputs, with
    /// `depth` columns of K staged per step and `threadRows` x `threadColumns`
    /// outputs folded by each thread. The fold of an output is the same for
    /// every tile, so the tile only sets how full the GPU runs.
    struct Tile: Hashable, Sendable {
        var rows: Int
        var columns: Int
        var depth: Int
        var threadRows: Int
        var threadColumns: Int

        /// Few outputs and a long K (router logits, loop-message scores): the
        /// product is a few thousand long folds, so eight outputs a thread keep
        /// each thread's chain short and put more threads on the GPU.
        static let wide = Tile(rows: 32, columns: 64, depth: 16, threadRows: 2, threadColumns: 4)
        /// High-occupancy low-GPR router tile (128 TGs x 256 threads at M=512, N=128;
        /// BK=128 single-buf uint4 staging cuts barriers 2x and runs directly on BF16 x).
        static let routerWide = Tile(
            rows: 16, columns: 32, depth: 128, threadRows: 2, threadColumns: 1)
        /// Many outputs and a short K (message gates).
        static let tall = Tile(rows: 64, columns: 64, depth: 16, threadRows: 8, threadColumns: 4)

        var threads: (Int, Int) { (columns / threadColumns, rows / threadRows) }

        /// At most 1,024 threads and `maxThreadgroupBytes` of staged operands per threadgroup
        /// (`<= 24 KB` on M1–M4, `32 KB` on M5), at most 32 accumulators per thread.
        func valid(maxThreadgroupBytes: Int) -> Bool {
            guard rows > 0, columns > 0, depth > 0, threadRows > 0, threadColumns > 0,
                rows % threadRows == 0, columns % threadColumns == 0
            else { return false }
            return threads.0 * threads.1 <= 1024
                && (rows + columns) * depth * 4 <= maxThreadgroupBytes
                && threadRows * threadColumns <= 32
        }

        var valid: Bool { valid(maxThreadgroupBytes: Inkling2ExactFP32.threadgroupByteLimit) }

        /// `ROWSxCOLUMNS:DEPTH:THREADROWSxTHREADCOLUMNS`, e.g. `128x128:16:4x8`.
        init?(_ text: String, maxThreadgroupBytes: Int = Inkling2ExactFP32.threadgroupByteLimit) {
            let parts = text.split(separator: ":").map {
                $0.split(separator: "x").compactMap { Int($0) }
            }
            guard parts.count == 3, parts[0].count == 2, parts[1].count == 1, parts[2].count == 2
            else { return nil }
            self.init(
                rows: parts[0][0], columns: parts[0][1], depth: parts[1][0],
                threadRows: parts[2][0], threadColumns: parts[2][1])
            guard valid(maxThreadgroupBytes: maxThreadgroupBytes) else { return nil }
        }

        init(rows: Int, columns: Int, depth: Int, threadRows: Int, threadColumns: Int) {
            (self.rows, self.columns, self.depth) = (rows, columns, depth)
            (self.threadRows, self.threadColumns) = (threadRows, threadColumns)
        }
    }

    /// Bench hook: `DARKBLOOM_INKLING2_PREFILL_FP32_TILE` forces one tile.
    static let environmentTile: Tile? =
        Inkling2Env.raw("DARKBLOOM_INKLING2_PREFILL_FP32_TILE").flatMap { Tile($0) }

    /// Test hook: one tile for every product of the current task.
    @TaskLocal static var tileOverride: Tile? = nil

    /// Maximum threadgroup memory allowed for tiled FP32 matmul on this GPU
    /// (`<= 24 KB` on M1–M4 fallback, `32 KB` on M5+).
    static var threadgroupByteLimit: Int {
        Inkling2PrefillSwitches.isNAXAvailable
            ? 32_768
            : Inkling2PrefillSwitches.nonNAXThreadgroupLimit
    }

    /// Single source of truth for `tiledKernel` threadgroup padding and buffering constants,
    /// interpolated directly into MSL and reused by `estimatedThreadgroupBytes` and `tile(...)`.
    enum TileTGLayout {
        static let u4DepthAlign = 8
        static let u4WeightPad = 8
        static let r1VecAlign = 4
        static let r1EvenBankPad = 4
        static let r1StaticDbufMaxDepth = 64
        static let generalPadRM2 = 2
        static let generalPadRN4 = 4
        static let generalPadDefault = 1
        static let fp32ElementBytes = 4
        static let bf16ElementBytes = 2
        static let doubleBufferStages = 2
        static let singleBufferStages = 1

        static func r1Bytes(tile: Tile, inputType: DType, weightType: DType) -> Int {
            let xtBytes = inputType == .bfloat16 ? bf16ElementBytes : fp32ElementBytes
            let wtBytes = weightType == .bfloat16 ? bf16ElementBytes : fp32ElementBytes
            let u4 =
                inputType == .bfloat16 && weightType == .bfloat16
                && (tile.depth % u4DepthAlign == 0)
            let wstrR1 =
                u4
                ? (tile.depth + u4WeightPad)
                : (((tile.depth / r1VecAlign) % 2 == 0)
                    ? (tile.depth + r1EvenBankPad) : tile.depth)
            return tile.rows * tile.depth * xtBytes + tile.columns * wstrR1 * wtBytes
        }
    }

    /// Exact threadgroup byte footprint of `tiledKernel` for the given tile, operand types,
    /// and threadgroup budget (derived from `TileTGLayout`, shared with MSL).
    static func estimatedThreadgroupBytes(
        tile: Tile, inputType: DType, weightType: DType,
        tgLimit: Int = threadgroupByteLimit, routerDbuf: Bool = routerDbufEnabled
    ) -> Int {
        let bm = tile.rows
        let bn = tile.columns
        let bk = tile.depth
        let rm = tile.threadRows
        let rn = tile.threadColumns
        let u4 =
            inputType == .bfloat16 && weightType == .bfloat16
            && (bk % TileTGLayout.u4DepthAlign == 0)
        let tgR1 = TileTGLayout.r1Bytes(tile: tile, inputType: inputType, weightType: weightType)
        if rn == 1 && bk >= TileTGLayout.r1VecAlign && (bk % TileTGLayout.r1VecAlign == 0)
            && tgR1 <= tgLimit
        {
            let allowDbuf = routerDbuf || !u4 || bk <= TileTGLayout.r1StaticDbufMaxDepth
            let dbuf =
                (tgR1 * TileTGLayout.doubleBufferStages <= tgLimit && allowDbuf)
                ? TileTGLayout.doubleBufferStages : TileTGLayout.singleBufferStages
            return tgR1 * dbuf
        }
        let xpRaw =
            rm == 2 ? (bm + TileTGLayout.generalPadRM2) : (bm + TileTGLayout.generalPadDefault)
        let wpRaw =
            (rn == 4 && bn % 4 == 0)
            ? (bn + TileTGLayout.generalPadRN4) : (bn + TileTGLayout.generalPadDefault)
        let canPad = (xpRaw + wpRaw) * bk * TileTGLayout.fp32ElementBytes <= tgLimit
        let xp = canPad ? xpRaw : bm
        let wp = canPad ? wpRaw : bn
        let single = (xp + wp) * bk * TileTGLayout.fp32ElementBytes
        let dbuf =
            single * TileTGLayout.doubleBufferStages <= tgLimit
            ? TileTGLayout.doubleBufferStages : TileTGLayout.singleBufferStages
        return single * dbuf
    }

    /// The tile for a product with `outputs` columns: wide for the router's
    /// 128 outputs, tall for a gate's 4,608 (measured inside a chunk, where
    /// each product waits for the one before it). On M1–M4 fallback (`<= 24 KB` TG),
    /// non-BF16 small-N products stay on `.wide` (`13 KB`) while BF16×BF16 uses `.routerWide` (`12.8 KB`).
    static func tile(
        outputs: Int, inputType: DType = .bfloat16, weightType: DType = .bfloat16,
        tgLimit: Int = threadgroupByteLimit
    ) -> Tile {
        if let override = tileOverride ?? environmentTile,
            override.valid(maxThreadgroupBytes: tgLimit),
            estimatedThreadgroupBytes(
                tile: override, inputType: inputType, weightType: weightType, tgLimit: tgLimit)
                <= tgLimit
        {
            return override
        }
        guard outputs <= 256 else { return .tall }
        let candidate = Tile.routerWide
        if TileTGLayout.r1Bytes(tile: candidate, inputType: inputType, weightType: weightType)
            <= tgLimit
        {
            return candidate
        }
        return .wide
    }

    /// `DARKBLOOM_INKLING2_PREFILL_ROUTER_DBUF=1` turns on #368's double-buffered `uint4` staging
    /// for BF16 tiles with `BK > 64` (`routerWide`: 25.6 KB TG, M5-only). Default off = 12.8 KB
    /// single-buffered staging. Same bits.
    static let routerDbufEnabled: Bool = {
        guard Inkling2PrefillSwitches.isNAXAvailable else { return false }
        return Inkling2Env.bool("DARKBLOOM_INKLING2_PREFILL_ROUTER_DBUF", default: false)
    }()
    private static let routerDbufGuard =
        routerDbufEnabled ? "" : "&&(!U4||BK<=\(TileTGLayout.r1StaticDbufMaxDepth))"
    /// `DARKBLOOM_INKLING2_PREFILL_ROUTER_F4=1` turns on #368's `float4` `routerSelect` lane mapping
    /// (`e = 4 lane + j`). Default off = 1017714's strided `e = lane + 32 j` scalar loads. Same bits.
    static let routerSelectF4Enabled: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_PREFILL_ROUTER_F4", default: false)
    private static let routerSelectF4Expr = routerSelectF4Enabled ? "(EPL==4)" : "false"

    /// Tiled exact FP32 matmul supporting both BF16 and FP32 `x`/`w` (`XT`, `WT`):
    /// `routerWide` (`RN==1, BK==128, RM==2`) uses double-buffered overlapped `uint4` TG
    /// staging with native `bfloat4` inline FMAs (halves barriers, 0 B spill, 0-ULP exact).
    private static let tiledKernel = MLXFast.metalKernel(
        name: "inkling2_exact_fp32_matmul_tiled",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: tiledSource,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: true
    )

    /// Each `if constexpr` branch keeps the byte layout `estimatedThreadgroupBytes` models, so
    /// its arrays stay unaligned and are zeroed element by element before the branch ends.
    static var tiledSource: String {
        return #"""
            constexpr int TX=BN/RN, TY=BM/RM, NT=TX*TY;
            const int M=x_shape[0], K=x_shape[1], N=w_shape[0];
            const int tx=int(thread_position_in_threadgroup.x), ty=int(thread_position_in_threadgroup.y);
            const int tid=ty*TX+tx, m0=int(threadgroup_position_in_grid.y)*BM, n0=int(threadgroup_position_in_grid.x)*BN;
            float acc[RM][RN];
            _Pragma("clang loop unroll(full)") for (int i=0; i<RM; ++i) _Pragma("clang loop unroll(full)") for (int j=0; j<RN; ++j) acc[i][j]=0.0f;
            constexpr bool U4=(metal::is_same<XT,bfloat>::value&&metal::is_same<WT,bfloat>::value&&(BK%\#(TileTGLayout.u4DepthAlign)==0));
            constexpr int WSTR_R1=U4?(BK+\#(TileTGLayout.u4WeightPad)):(((BK/\#(TileTGLayout.r1VecAlign))%2==0)?(BK+\#(TileTGLayout.r1EvenBankPad)):BK);
            constexpr int TG_R1=BM*BK*int(sizeof(XT))+BN*WSTR_R1*int(sizeof(WT));
            if constexpr (RN==1 && BK>=\#(TileTGLayout.r1VecAlign) && (BK%\#(TileTGLayout.r1VecAlign)==0) && TG_R1<=TG_LIMIT) {
            constexpr int DBUF=(TG_R1*\#(TileTGLayout.doubleBufferStages)<=TG_LIMIT\#(routerDbufGuard))?\#(TileTGLayout.doubleBufferStages):\#(TileTGLayout.singleBufferStages);
            const bool kVec=U4
                ? (((K&7)==0)&&((reinterpret_cast<ulong>(x)&15ul)==0ul)&&((reinterpret_cast<ulong>(w)&15ul)==0ul))
                : (((K&3)==0)&&((reinterpret_cast<ulong>(x)&(sizeof(vec<XT,4>)-1ul))==0ul)&&((reinterpret_cast<ulong>(w)&(sizeof(vec<WT,4>)-1ul))==0ul));
            threadgroup XT xs[DBUF][BM][BK]; threadgroup WT ws[DBUF][BN][WSTR_R1];
            if constexpr (U4 && RM==2 && DBUF==2) {
            if (kVec && (K % BK == 0) && K > 0) {
            constexpr int BK8=BK/8, BK4=BK/4;
            const int nTiles=K/BK;
            auto loadTile=[&](int kb, int buf) {
            const int k0=kb*BK;
            for (int e=tid; e<BM*BK8; e+=NT) { const int r=e/BK8, c=(e-r*BK8)<<3, gm=m0+r; *(threadgroup uint4*)(&xs[buf][r][c])=gm<M?*(const device uint4*)(x+size_t(gm)*K+k0+c):uint4(0); }
            for (int e=tid; e<BN*BK8; e+=NT) { const int r=e/BK8, c=(e-r*BK8)<<3, gn=n0+r; *(threadgroup uint4*)(&ws[buf][r][c])=gn<N?*(const device uint4*)(w+size_t(gn)*K+k0+c):uint4(0); }
            };
            auto compTile=[&](int buf) {
            const threadgroup bfloat4* wp=(const threadgroup bfloat4*)(&ws[buf][tx][0]);
            const threadgroup bfloat4* x0p=(const threadgroup bfloat4*)(&xs[buf][ty*2+0][0]);
            const threadgroup bfloat4* x1p=(const threadgroup bfloat4*)(&xs[buf][ty*2+1][0]);
            float a0=acc[0][0], a1=acc[1][0];
            _Pragma("clang loop unroll_count(4)")
            for (int k4=0; k4<BK4; ++k4) {
            const bfloat4 wv=wp[k4], u0=x0p[k4], u1=x1p[k4];
            a0=fma(float(u0.x),float(wv.x),a0); a1=fma(float(u1.x),float(wv.x),a1);
            a0=fma(float(u0.y),float(wv.y),a0); a1=fma(float(u1.y),float(wv.y),a1);
            a0=fma(float(u0.z),float(wv.z),a0); a1=fma(float(u1.z),float(wv.z),a1);
            a0=fma(float(u0.w),float(wv.w),a0); a1=fma(float(u1.w),float(wv.w),a1);
            }
            acc[0][0]=a0; acc[1][0]=a1;
            };
            loadTile(0,0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kb=0; kb<nTiles; ++kb) {
            const int cur=kb&1;
            if (kb+1<nTiles) loadTile(kb+1,cur^1);
            compTile(cur);
            if (kb+1<nTiles) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            } else {
            for (int kb=0, k0=0; k0<K; ++kb, k0+=BK) {
            const int buf=kb&1; const bool fv=kVec&&(k0+BK<=K);
            if (fv) {
            constexpr int BK8=BK/8;
            for (int e=tid; e<BM*BK8; e+=NT) { const int r=e/BK8, c=(e-r*BK8)<<3, gm=m0+r; *(threadgroup uint4*)(&xs[buf][r][c])=gm<M?*(const device uint4*)(x+size_t(gm)*K+k0+c):uint4(0); }
            for (int e=tid; e<BN*BK8; e+=NT) { const int r=e/BK8, c=(e-r*BK8)<<3, gn=n0+r; *(threadgroup uint4*)(&ws[buf][r][c])=gn<N?*(const device uint4*)(w+size_t(gn)*K+k0+c):uint4(0); }
            } else {
            for (int e=tid; e<BM*BK; e+=NT) { const int r=e/BK, c=e%BK, gm=m0+r, gk=k0+c; xs[buf][r][c]=(gm<M&&gk<K)?x[size_t(gm)*K+gk]:XT(0); }
            for (int e=tid; e<BN*BK; e+=NT) { const int r=e/BK, c=e%BK, gn=n0+r, gk=k0+c; ws[buf][r][c]=(gn<N&&gk<K)?w[size_t(gn)*K+gk]:WT(0); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int kmax=min(BK,K-k0);
            for (int kk=0; kk<kmax; ++kk) { const float b0=float(ws[buf][tx][kk]); _Pragma("clang loop unroll(full)") for (int i=0; i<RM; ++i) acc[i][0]=fma(float(xs[buf][ty*RM+i][kk]),b0,acc[i][0]); }
            }
            }
            } else {
            for (int kb=0, k0=0; k0<K; ++kb, k0+=BK) {
            const int buf=(DBUF==2)?(kb&1):0; const bool fv=kVec&&(k0+BK<=K);
            if (fv) {
            if constexpr (U4) {
            constexpr int BK8=BK/8;
            for (int e=tid; e<BM*BK8; e+=NT) { const int r=e/BK8, c=(e-r*BK8)<<3, gm=m0+r; *(threadgroup uint4*)(&xs[buf][r][c])=gm<M?*(const device uint4*)(x+size_t(gm)*K+k0+c):uint4(0); }
            for (int e=tid; e<BN*BK8; e+=NT) { const int r=e/BK8, c=(e-r*BK8)<<3, gn=n0+r; *(threadgroup uint4*)(&ws[buf][r][c])=gn<N?*(const device uint4*)(w+size_t(gn)*K+k0+c):uint4(0); }
            } else {
            constexpr int BK4=BK/4;
            for (int e=tid; e<BM*BK4; e+=NT) { const int r=e/BK4, c=(e-r*BK4)<<2, gm=m0+r; *(threadgroup vec<XT,4>*)(&xs[buf][r][c])=gm<M?*(const device vec<XT,4>*)(x+size_t(gm)*K+k0+c):vec<XT,4>(XT(0)); }
            for (int e=tid; e<BN*BK4; e+=NT) { const int r=e/BK4, c=(e-r*BK4)<<2, gn=n0+r; *(threadgroup vec<WT,4>*)(&ws[buf][r][c])=gn<N?*(const device vec<WT,4>*)(w+size_t(gn)*K+k0+c):vec<WT,4>(WT(0)); }
            }
            } else {
            for (int e=tid; e<BM*BK; e+=NT) { const int r=e/BK, c=e%BK, gm=m0+r, gk=k0+c; xs[buf][r][c]=(gm<M&&gk<K)?x[size_t(gm)*K+gk]:XT(0); }
            for (int e=tid; e<BN*BK; e+=NT) { const int r=e/BK, c=e%BK, gn=n0+r, gk=k0+c; ws[buf][r][c]=(gn<N&&gk<K)?w[size_t(gn)*K+gk]:WT(0); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (fv) {
            const threadgroup WT* wp=&ws[buf][tx][0];
            if constexpr (U4) {
            _Pragma("clang loop unroll_count(2)")
            for (int kk=0; kk<BK; kk+=8) {
            const uint4 wu=*(const threadgroup uint4*)(wp+kk);
            const float4 blo=float4(as_type<bfloat4>(wu.xy)), bhi=float4(as_type<bfloat4>(wu.zw));
            _Pragma("clang loop unroll(full)") for (int i=0; i<RM; ++i) {
            const uint4 xu=*(const threadgroup uint4*)(&xs[buf][ty*RM+i][kk]);
            const float4 xlo=float4(as_type<bfloat4>(xu.xy)), xhi=float4(as_type<bfloat4>(xu.zw));
            float a=acc[i][0];
            a=fma(xlo.x,blo.x,a); a=fma(xlo.y,blo.y,a); a=fma(xlo.z,blo.z,a); a=fma(xlo.w,blo.w,a);
            a=fma(xhi.x,bhi.x,a); a=fma(xhi.y,bhi.y,a); a=fma(xhi.z,bhi.z,a); a=fma(xhi.w,bhi.w,a);
            acc[i][0]=a;
            }
            }
            } else {
            _Pragma("clang loop unroll_count(2)")
            for (int kk=0; kk<BK; kk+=4) {
            const vec<WT,4> bv=*(const threadgroup vec<WT,4>*)(wp+kk);
            const float b0=float(bv[0]), b1=float(bv[1]), b2=float(bv[2]), b3=float(bv[3]);
            _Pragma("clang loop unroll(full)") for (int i=0; i<RM; ++i) {
            const vec<XT,4> xv=*(const threadgroup vec<XT,4>*)(&xs[buf][ty*RM+i][kk]);
            float a=acc[i][0]; a=fma(float(xv[0]),b0,a); a=fma(float(xv[1]),b1,a); a=fma(float(xv[2]),b2,a); a=fma(float(xv[3]),b3,a); acc[i][0]=a;
            }
            }
            }
            } else {
            const int kmax=min(BK,K-k0);
            for (int kk=0; kk<kmax; ++kk) { const float b0=float(ws[buf][tx][kk]); _Pragma("clang loop unroll(full)") for (int i=0; i<RM; ++i) acc[i][0]=fma(float(xs[buf][ty*RM+i][kk]),b0,acc[i][0]); }
            }
            if (DBUF==1&&k0+BK<K) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup_zero_span(&xs[0][0][0], uint(DBUF*BM*BK), uint(tid), uint(NT));
            threadgroup_zero_span(&ws[0][0][0], uint(DBUF*BN*WSTR_R1), uint(tid), uint(NT));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
            const bool kVec=((K&3)==0)&&((BK&3)==0)&&((reinterpret_cast<ulong>(x)&(sizeof(vec<XT,4>)-1ul))==0ul)&&((reinterpret_cast<ulong>(w)&(sizeof(vec<WT,4>)-1ul))==0ul);
            constexpr int XP_RAW=(RM==2)?(BM+\#(TileTGLayout.generalPadRM2)):(BM+\#(TileTGLayout.generalPadDefault)), WP_RAW=(RN==4&&(BN%4==0))?(BN+\#(TileTGLayout.generalPadRN4)):(BN+\#(TileTGLayout.generalPadDefault));
            constexpr bool CAN_PAD=(XP_RAW+WP_RAW)*BK*\#(TileTGLayout.fp32ElementBytes)<=TG_LIMIT;
            constexpr int XP=CAN_PAD?XP_RAW:BM, WP=CAN_PAD?WP_RAW:BN, DBUF=((XP+WP)*BK*\#(TileTGLayout.fp32ElementBytes)*\#(TileTGLayout.doubleBufferStages)<=TG_LIMIT)?\#(TileTGLayout.doubleBufferStages):\#(TileTGLayout.singleBufferStages);
            threadgroup float xs[DBUF][BK][XP], ws[DBUF][BK][WP];
            for (int kb=0, k0=0; k0<K; ++kb, k0+=BK) {
            const int buf=(DBUF==2)?(kb&1):0; bool lv=false;
            if constexpr (BK>=4&&(BK%4==0)) { if (kVec&&k0+BK<=K) {
            constexpr int BK4=BK/4;
            for (int e=tid; e<BM*BK4; e+=NT) { const int r=e/BK4, c=(e%BK4)<<2, gm=m0+r; const vec<XT,4> vx=gm<M?*(const device vec<XT,4>*)(x+size_t(gm)*K+k0+c):vec<XT,4>(XT(0)); xs[buf][c][r]=float(vx[0]); xs[buf][c+1][r]=float(vx[1]); xs[buf][c+2][r]=float(vx[2]); xs[buf][c+3][r]=float(vx[3]); }
            for (int e=tid; e<BN*BK4; e+=NT) { const int r=e/BK4, c=(e%BK4)<<2, gn=n0+r; const vec<WT,4> vw=gn<N?*(const device vec<WT,4>*)(w+size_t(gn)*K+k0+c):vec<WT,4>(WT(0)); ws[buf][c][r]=float(vw[0]); ws[buf][c+1][r]=float(vw[1]); ws[buf][c+2][r]=float(vw[2]); ws[buf][c+3][r]=float(vw[3]); }
            lv=true;
            } }
            if (!lv) {
            for (int e=tid; e<BM*BK; e+=NT) { const int r=e/BK, c=e%BK, gm=m0+r, gk=k0+c; xs[buf][c][r]=(gm<M&&gk<K)?float(x[size_t(gm)*K+gk]):0.0f; }
            for (int e=tid; e<BN*BK; e+=NT) { const int r=e/BK, c=e%BK, gn=n0+r, gk=k0+c; ws[buf][c][r]=(gn<N&&gk<K)?float(w[size_t(gn)*K+gk]):0.0f; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int kmax=min(BK,K-k0);
            _Pragma("clang loop unroll_count(4)")
            for (int kk=0; kk<kmax; ++kk) {
            float a[RM]; _Pragma("clang loop unroll(full)") for (int i=0; i<RM; ++i) a[i]=xs[buf][kk][ty*RM+i];
            if constexpr (RN==4&&(WP%4==0)) {
            const float4 bv=*(const threadgroup float4*)(&ws[buf][kk][tx*4]);
            _Pragma("clang loop unroll(full)") for (int i=0; i<RM; ++i) { acc[i][0]=fma(a[i],bv.x,acc[i][0]); acc[i][1]=fma(a[i],bv.y,acc[i][1]); acc[i][2]=fma(a[i],bv.z,acc[i][2]); acc[i][3]=fma(a[i],bv.w,acc[i][3]); }
            } else {
            float b[RN]; _Pragma("clang loop unroll(full)") for (int j=0; j<RN; ++j) b[j]=ws[buf][kk][tx*RN+j];
            _Pragma("clang loop unroll(full)") for (int i=0; i<RM; ++i) _Pragma("clang loop unroll(full)") for (int j=0; j<RN; ++j) acc[i][j]=fma(a[i],b[j],acc[i][j]);
            }
            }
            if (DBUF==1&&k0+BK<K) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup_zero_span(&xs[0][0][0], uint(DBUF*BK*XP), uint(tid), uint(NT));
            threadgroup_zero_span(&ws[0][0][0], uint(DBUF*BK*WP), uint(tid), uint(NT));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            _Pragma("clang loop unroll(full)") for (int i=0; i<RM; ++i) {
            const int gm=m0+ty*RM+i; if (gm>=M) continue;
            if constexpr (RN==4) { if (((N&3)==0)&&(n0+tx*4+3<N)&&((reinterpret_cast<ulong>(y)&15ul)==0ul)) { *(device float4*)(y+size_t(gm)*N+n0+tx*4)=float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]); continue; } }
            _Pragma("clang loop unroll(full)") for (int j=0; j<RN; ++j) { const int gn=n0+tx*RN+j; if (gn<N) y[size_t(gm)*N+gn]=acc[i][j]; }
            }
            """#
    }

    /// Multi-SG register-sorted prefill router top-K selection (skips unused `[M, E]`
    /// selection write, preserves exact selection-descending sum order, optionally
    /// pre-sorts `(indices, weights)` ascending by expert ID in registers via `simd_shuffle`).
    private static let routerSelectKernel = MLXFast.metalKernel(
        name: "inkling2_exact_fp32_router_select",
        inputNames: ["logits", "bias", "params"],
        outputNames: ["indices", "weights"],
        source: #"""
            constexpr int EPL=E/32;
            constexpr bool F4=\#(routerSelectF4Expr);
            const int row=int(threadgroup_position_in_grid.x)*NSG+int(simdgroup_index_in_threadgroup);
            if (row>=logits_shape[0]) return;
            const int lane=int(thread_index_in_simdgroup);
            const device float* lp=logits+size_t(row)*E;
            float score[EPL], sel[EPL];
            if constexpr (F4) {
            const bool f4Ok=((reinterpret_cast<ulong>(lp)&15ul)==0ul)&&((reinterpret_cast<ulong>(bias)&15ul)==0ul);
            const float4 xv=f4Ok?*(const device float4*)(lp+lane*4):float4(lp[lane*4],lp[lane*4+1],lp[lane*4+2],lp[lane*4+3]);
            const float4 bv=f4Ok?*(const device float4*)(bias+lane*4):float4(bias[lane*4],bias[lane*4+1],bias[lane*4+2],bias[lane*4+3]);
            _Pragma("clang loop unroll(full)")
            for (int j=0; j<4; ++j) {
            const float x=xv[j], y=1.0f/(1.0f+metal::precise::exp(metal::abs(x)));
            score[j]=x<0.0f?y:1.0f-y; sel[j]=score[j]+bv[j];
            }
            } else {
            _Pragma("clang loop unroll(full)")
            for (int j=0; j<EPL; ++j) {
            const int e=lane+32*j;
            const float x=lp[e], y=1.0f/(1.0f+metal::precise::exp(metal::abs(x)));
            score[j]=x<0.0f?y:1.0f-y; sel[j]=score[j]+bias[e];
            }
            }
            uint myE=0; float myP=0.0f, total=0.0f;
            for (int k=0; k<TOPK; ++k) {
            float best=-INFINITY; int bestE=E;
            _Pragma("clang loop unroll(full)")
            for (int j=0; j<EPL; ++j) {
            const int e=F4?(lane*4+j):(lane+32*j);
            if (sel[j]>best||(sel[j]==best&&e<bestE)) { best=sel[j]; bestE=e; }
            }
            const float top=simd_max(best);
            const int winner=simd_min(best==top?bestE:E);
            float s=0.0f;
            _Pragma("clang loop unroll(full)")
            for (int j=0; j<EPL; ++j) { if ((F4?(lane*4+j):(lane+32*j))==winner) { s=score[j]; sel[j]=-INFINITY; } }
            const float p=simd_sum(s);
            total+=p;
            if (lane==k) { myE=uint(winner); myP=p; }
            }
            if (lane<TOPK) {
            const float wt=myP/(total+params[1])*params[0];
            int dst=lane;
            if constexpr (SORT_ASC) {
            dst=0;
            _Pragma("clang loop unroll(full)")
            for (int q=0; q<TOPK; ++q) dst+=(simd_shuffle(myE,q)<myE)?1:0;
            }
            indices[size_t(row)*TOPK+dst]=myE;
            weights[size_t(row)*TOPK+dst]=wt;
            }
            """#,
        ensureRowContiguous: true
    )

    private static let useUpperAnchors = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_UPPER_ANCHORS", default: true)

    /// `DARKBLOOM_INKLING2_CERT_ROUTER_LAT=0` keeps the record kernel source byte for byte. Default on:
    /// same approximate logits, survivors and exact fma chains, with a two-phase stage-1 partial fold
    /// (K quarters 0..2 store unordered, quarter 3 folds them in the record's order) and an
    /// unpipelined, 36x-unrolled stage-2 chain loop.
    private static let certRouterLat = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_CERT_ROUTER_LAT", default: true)

    private static func makeRouterCertNaxKernel(diag: Bool) -> MLXFast.MLXFastKernel {
        let diagInit =
            diag
            ? "threadgroup atomic_uint tg_badRows;\nif (tid == 0u) atomic_store_explicit(&tg_badRows, 0u, memory_order_relaxed);\n"
            : ""
        let diagBad =
            diag
            ? "if (rowBad && lane == 0u) atomic_fetch_add_explicit(&tg_badRows, 1u, memory_order_relaxed);\n"
            : ""
        let diagEmit =
            diag
            ? """
            if (tid == 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)(diagStats + 0), uint(totalTasks), memory_order_relaxed);
                atomic_fetch_max_explicit((device atomic_uint*)(diagStats + 1), uint(totalTasks), memory_order_relaxed);
                const uint br = atomic_load_explicit(&tg_badRows, memory_order_relaxed);
                if (br != 0u) atomic_fetch_add_explicit((device atomic_uint*)(diagStats + 2), br, memory_order_relaxed);
            }
            """ : ""
        let epilogue =
            certRouterLat
            ? #"""
                threadgroup float tg_part[2][16][E];
                if (ks < 3) {
                    _Pragma("clang loop unroll(full)")
                    for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        if (ks == 2) tg_logits[int(idx[1])][c0 + int(idx[0])] = cT[i];
                        else tg_part[ks][int(idx[1])][c0 + int(idx[0])] = cT[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ks == 3) {
                    _Pragma("clang loop unroll(full)")
                    for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const int rr = int(idx[1]), cc = c0 + int(idx[0]);
                        float z = tg_part[0][rr][cc];
                        z += tg_part[1][rr][cc];
                        z += tg_logits[rr][cc];
                        z += cT[i];
                        tg_logits[rr][cc] = z;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            """#
            : #"""
                _Pragma("clang loop unroll(full)")
                for (int s = 0; s < SK; ++s) {
                    if (ks == s) {
                        _Pragma("clang loop unroll(full)")
                        for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
                            auto idx = cT.get_multidimensional_index(i);
                            if (s == 0) tg_logits[int(idx[1])][c0 + int(idx[0])] = cT[i];
                            else        tg_logits[int(idx[1])][c0 + int(idx[0])] += cT[i];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            """#
        let stage2Chain =
            certRouterLat
            ? #"""
                float acc = 0.0f;
                constexpr int K8 = K / 8;
                if constexpr (orderedK32) {
                    _Pragma("clang loop unroll_count(36)")
                    for (int c = 0; c < K8; ++c) {
                        const uint4 xu = xp[c], wu = wp[c];
                        const float4 xlo = float4(as_type<bfloat4>(xu.xy)), wlo = float4(as_type<bfloat4>(wu.xy));
                        acc = fma(xlo.x, wlo.x, acc); acc = fma(xlo.y, wlo.y, acc);
                        acc = fma(xlo.z, wlo.z, acc); acc = fma(xlo.w, wlo.w, acc);
                        const float4 xhi = float4(as_type<bfloat4>(xu.zw)), whi = float4(as_type<bfloat4>(wu.zw));
                        acc = fma(xhi.x, whi.x, acc); acc = fma(xhi.y, whi.y, acc);
                        acc = fma(xhi.z, whi.z, acc); acc = fma(xhi.w, whi.w, acc);
                    }
                } else {
                    uint4 xu = xp[0], wu = wp[0];
                    _Pragma("clang loop unroll_count(orderedK32 ? 4 : 1)")
                    for (int c = 0; c < K8 - 1; ++c) {
                        const uint4 xn = xp[c + 1], wn_ = wp[c + 1];
                        const float4 xlo = float4(as_type<bfloat4>(xu.xy)), wlo = float4(as_type<bfloat4>(wu.xy));
                        acc = fma(xlo.x, wlo.x, acc); acc = fma(xlo.y, wlo.y, acc);
                        acc = fma(xlo.z, wlo.z, acc); acc = fma(xlo.w, wlo.w, acc);
                        const float4 xhi = float4(as_type<bfloat4>(xu.zw)), whi = float4(as_type<bfloat4>(wu.zw));
                        acc = fma(xhi.x, whi.x, acc); acc = fma(xhi.y, whi.y, acc);
                        acc = fma(xhi.z, whi.z, acc); acc = fma(xhi.w, whi.w, acc);
                        xu = xn; wu = wn_;
                    }
                    const float4 xlo = float4(as_type<bfloat4>(xu.xy)), wlo = float4(as_type<bfloat4>(wu.xy));
                    acc = fma(xlo.x, wlo.x, acc); acc = fma(xlo.y, wlo.y, acc);
                    acc = fma(xlo.z, wlo.z, acc); acc = fma(xlo.w, wlo.w, acc);
                    const float4 xhi = float4(as_type<bfloat4>(xu.zw)), whi = float4(as_type<bfloat4>(wu.zw));
                    acc = fma(xhi.x, whi.x, acc); acc = fma(xhi.y, whi.y, acc);
                    acc = fma(xhi.z, whi.z, acc); acc = fma(xhi.w, whi.w, acc);
                }
            """#
            : #"""
                float acc = 0.0f;
                uint4 xu = xp[0], wu = wp[0];
                constexpr int K8 = K / 8;
                _Pragma("clang loop unroll_count(orderedK32 ? 4 : 1)")
                for (int c = 0; c < K8 - 1; ++c) {
                    const uint4 xn = xp[c + 1], wn_ = wp[c + 1];
                    const float4 xlo = float4(as_type<bfloat4>(xu.xy)), wlo = float4(as_type<bfloat4>(wu.xy));
                    acc = fma(xlo.x, wlo.x, acc); acc = fma(xlo.y, wlo.y, acc);
                    acc = fma(xlo.z, wlo.z, acc); acc = fma(xlo.w, wlo.w, acc);
                    const float4 xhi = float4(as_type<bfloat4>(xu.zw)), whi = float4(as_type<bfloat4>(wu.zw));
                    acc = fma(xhi.x, whi.x, acc); acc = fma(xhi.y, whi.y, acc);
                    acc = fma(xhi.z, whi.z, acc); acc = fma(xhi.w, whi.w, acc);
                    xu = xn; wu = wn_;
                }
                const float4 xlo = float4(as_type<bfloat4>(xu.xy)), wlo = float4(as_type<bfloat4>(wu.xy));
                acc = fma(xlo.x, wlo.x, acc); acc = fma(xlo.y, wlo.y, acc);
                acc = fma(xlo.z, wlo.z, acc); acc = fma(xlo.w, wlo.w, acc);
                const float4 xhi = float4(as_type<bfloat4>(xu.zw)), whi = float4(as_type<bfloat4>(wu.zw));
                acc = fma(xhi.x, whi.x, acc); acc = fma(xhi.y, whi.y, acc);
                acc = fma(xhi.z, whi.z, acc); acc = fma(xhi.w, whi.w, acc);
            """#
        return MLXFast.metalKernel(
            name: diag ? "inkling2_cert_router_nax_diag" : "inkling2_cert_router_nax",
            inputNames: ["x", "w", "bias", "wNorm", "params"],
            outputNames: diag ? ["indices", "weights", "diagStats"] : ["indices", "weights"],
            source: """
                constexpr int NSG = WN * SK;
                constexpr int NT = NSG * 32;
                constexpr int EPL = E / 32;
                constexpr int N_ITERS = (E / 32) / WN;
                constexpr int LSTR = E + 4;
                const int M = x_shape[0];
                const uint tid = thread_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const int r0 = int(threadgroup_position_in_grid.x) * 16;
                if (r0 >= M) return;
                const int ks = int(sg) / WN, wn = int(sg) % WN;
                const short2 fc = certnax::coord(lane);
                const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
                const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
                constexpr int K_STEPS = (K / 32) / SK;
                const int kStart = ks * K_STEPS * 32;
                const int kEnd = (ks + 1 == SK) ? K : (ks + 1) * K_STEPS * 32;

                threadgroup float tg_logits[16][LSTR];
                threadgroup float tg_xnorm[16];
                threadgroup uint tg_survMask[16][EPL];
                threadgroup ushort tg_tasks[16 * E];
                threadgroup int tg_rowOff[17];
                \(diagInit)
                constexpr bool orderedK32 = INK2_ROUTER_TENSOR_INLINE && E == 128 && WN == 4 && SK == 4
                    && ALIGN_M && K % 256 == 0 && \(orderedK32Enabled ? "true" : "false");
                #if INK2_ROUTER_TENSOR_INLINE
                if constexpr (orderedK32) {
                    const int rm = ALIGN_M ? 16 : min(16, M - r0);
                    if (int(sg) < rm) {
                        const int lr = int(sg);
                        const device uint4* xp = (const device uint4*)(x + size_t(r0 + lr) * K);
                        float ss = 0.0f;
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < (K / 8) / 32; ++i) {
                            uint4 u = xp[i * 32 + int(lane)];
                            float4 a = float4(as_type<bfloat4>(u.xy)), b = float4(as_type<bfloat4>(u.zw));
                            ss = fma(a.x, a.x, ss); ss = fma(a.y, a.y, ss); ss = fma(a.z, a.z, ss); ss = fma(a.w, a.w, ss);
                            ss = fma(b.x, b.x, ss); ss = fma(b.y, b.y, ss); ss = fma(b.z, b.z, ss); ss = fma(b.w, b.w, ss);
                        }
                        ss = simd_sum(ss);
                        if (lane == 0u) tg_xnorm[lr] = ss;
                    }
                    const int c0 = wn * 32;
                    metal::tensor<device bfloat, metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>, metal::tensor_inline> tA(
                        const_cast<device bfloat*>(x + size_t(r0) * K),
                        metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>(K, rm));
                    metal::tensor<device bfloat, metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>, metal::tensor_inline> tB(
                        const_cast<device bfloat*>(w + size_t(c0) * K),
                        metal::extents<int, metal::dynamic_extent, metal::dynamic_extent>(K, 32));
                    constexpr auto desc32 = mpp::tensor_ops::matmul2d_descriptor(
                        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
                    mpp::tensor_ops::matmul2d<desc32, metal::execution_simdgroup> op32;
                    auto sA0 = tA.template slice<32, 16>(kStart, 0);
                    auto sB0 = tB.template slice<32, 32>(kStart, 0);
                    auto cT = op32.template get_destination_cooperative_tensor<
                        metal::remove_addrspace_t<decltype(sA0)>, metal::remove_addrspace_t<decltype(sB0)>, float>();
                    _Pragma("clang loop unroll(full)")
                    for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
                    _Pragma("clang loop unroll(disable)")
                    for (int k0 = kStart; k0 < kEnd; k0 += 32) {
                        auto sA = tA.template slice<32, 16>(k0, 0);
                        auto sB = tB.template slice<32, 32>(k0, 0);
                        op32.run(sA, sB, cT);
                    }
                \(epilogue)
                } else
                #endif
                {
                // Stage 1: Metal 4.0 NAX approx logits + exact ||x_r||_2^2 in wn==0 (SK=4, 48 GPR, 0 B spill)
                _Pragma("clang loop unroll(full)")
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    const int c0 = (wn + ni * WN) * 32;
                    const device bfloat* ap = (ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K) : (x + size_t(r0) * K)) + int(fc.x) + kStart;
                    const device bfloat* bp = w + size_t(c0 + int(fc.y)) * K + int(fc.x) + kStart;
                    vec<float, 8> acc0 = 0.0f, acc1 = 0.0f;
                    float sq0 = 0.0f, sq1 = 0.0f;
                    const bool trackNorm = (wn == 0 && ni == 0);
                    _Pragma("clang loop unroll(disable)")
                    for (int k0 = kStart; k0 < kEnd; k0 += 16) {
                        vec<bfloat, 8> a0, b0, b1;
                        certnax::load_frag(a0, ap, ao0, ao1);
                        certnax::load_pair(b0, b1, bp, 0, 8 * K, 16 * K, 24 * K);
                        if (trackNorm) {
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < 4; ++j) {
                                const float u0 = float(a0[j]), u1 = float(a0[4 + j]);
                                sq0 = fma(u0, u0, sq0); sq1 = fma(u1, u1, sq1);
                            }
                        }
                        certnax::mma<bfloat>(acc0, acc1, a0, b0, b1);
                        ap += 16; bp += 16;
                    }
                    if (trackNorm) {
                        sq0 += simd_shuffle_xor(sq0, ushort(1)); sq0 += simd_shuffle_xor(sq0, ushort(8));
                        sq1 += simd_shuffle_xor(sq1, ushort(1)); sq1 += simd_shuffle_xor(sq1, ushort(8));
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int s = 0; s < SK; ++s) {
                        if (ks == s) {
                            _Pragma("clang loop unroll(full)")
                            for (int i = 0; i < 2; ++i) {
                                const int lr = int(fc.y) + i * 8;
                                const float4 v0 = float4(acc0[i * 4], acc0[i * 4 + 1], acc0[i * 4 + 2], acc0[i * 4 + 3]);
                                const float4 v1 = float4(acc1[i * 4], acc1[i * 4 + 1], acc1[i * 4 + 2], acc1[i * 4 + 3]);
                                if (s == 0) {
                                    *(threadgroup float4*)(&tg_logits[lr][c0 + int(fc.x)]) = v0;
                                    *(threadgroup float4*)(&tg_logits[lr][c0 + 16 + int(fc.x)]) = v1;
                                } else {
                                    *(threadgroup float4*)(&tg_logits[lr][c0 + int(fc.x)]) += v0;
                                    *(threadgroup float4*)(&tg_logits[lr][c0 + 16 + int(fc.x)]) += v1;
                                }
                            }
                            if (trackNorm && fc.x == 0) {
                                if (s == 0) { tg_xnorm[int(fc.y)] = sq0; tg_xnorm[int(fc.y) + 8] = sq1; }
                                else { tg_xnorm[int(fc.y)] += sq0; tg_xnorm[int(fc.y) + 8] += sq1; }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                }

                // Stage 1b: Certified outward top-K screening + per-row count (row-grouped 8-way L1 x broadcast)
                const float gammaScale = params[2];
                const float selEps = params[3];
                for (int lr = int(sg); lr < 16; lr += NSG) {
                    if (r0 + lr >= M) {
                        if (lane == 0u) tg_rowOff[lr + 1] = 0;
                        continue;
                    }
                    const float xNorm = metal::sqrt(tg_xnorm[lr]) * 1.001f;
                    const float gScale = gammaScale * xNorm;
                    const threadgroup float* lp = &tg_logits[lr][0];
                    constexpr bool UPPER_ANCHORS = (E == 128 && TOPK == 8 && \(useUpperAnchors ? "true" : "false"));
                    float sLo[EPL], sHi[EPL], lowerArg[EPL];
                    bool anyBad = !isfinite(xNorm) || !isfinite(gScale);
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < EPL; ++j) {
                        const int e = int(lane) + 32 * j;
                        const float z = lp[e], d = gScale * wNorm[e], b = bias[e];
                        if (!isfinite(z) || !isfinite(d) || !isfinite(b)) {
                            anyBad = true;
                            sLo[j] = -INFINITY;
                            sHi[j] = INFINITY;
                        } else {
                            lowerArg[j] = z - d;
                            if constexpr (!UPPER_ANCHORS) sLo[j] = certnax::exact_sigmoid(lowerArg[j]) + b - selEps;
                            sHi[j] = certnax::exact_sigmoid(z + d) + b + selEps;
                        }
                    }
                    const bool rowBad = simd_any(anyBad);
                    \(diagBad)float tau = -INFINITY;
                    bool refine = !rowBad;
                    if constexpr (UPPER_ANCHORS) {
                        if (!rowBad) {
                            uint keys[EPL], remaining[EPL];
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < EPL; ++j) {
                                const uint expert = lane + 32u * uint(j);
                                const uint bits = sHi[j] == 0.0f ? 0u : as_type<uint>(sHi[j]);
                                const uint ordered = bits ^ ((0u - (bits >> 31)) | 0x80000000u);
                                keys[j] = (ordered & 0xffffff80u) | (127u - expert);
                                remaining[j] = keys[j];
                            }
                            uint anchor = 0u, cutoff = 0u;
                            _Pragma("clang loop unroll(full)")
                            for (int k = 0; k < TOPK; ++k) {
                                const uint localMax = max(max(remaining[0], remaining[1]), max(remaining[2], remaining[3]));
                                cutoff = simd_max(localMax);
                                if (lane == uint(k)) anchor = 127u - (cutoff & 127u);
                                _Pragma("clang loop unroll(full)")
                                for (int j = 0; j < EPL; ++j) if (remaining[j] == cutoff) remaining[j] = 0u;
                            }
                            const uint src = anchor & 31u;
                            const uint col = anchor >> 5;
                            float arg = 0.0f;
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < EPL; ++j) {
                                const float v = simd_shuffle(lowerArg[j], ushort(src));
                                if (uint(j) == col) arg = v;
                            }
                            float lower = INFINITY;
                            if (lane < uint(TOPK)) lower = certnax::exact_sigmoid(arg) + bias[anchor] - selEps;
                            tau = simd_min(lower);
                            bool outranks = false;
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < EPL; ++j) {
                                if (keys[j] < cutoff && sHi[j] > tau) {
                                    const uint e = lane + 32u * uint(j);
                                    const float lo = certnax::exact_sigmoid(lowerArg[j]) + bias[e] - selEps;
                                    outranks = outranks || lo > tau;
                                }
                            }
                            // Eight real lower endpoints establish tau. Only a remaining lower
                            // endpoint strictly above tau could change the reference threshold.
                            refine = simd_any(outranks);
                            if (refine) {
                                _Pragma("clang loop unroll(full)")
                                for (int j = 0; j < EPL; ++j) {
                                    const uint e = lane + 32u * uint(j);
                                    sLo[j] = certnax::exact_sigmoid(lowerArg[j]) + bias[e] - selEps;
                                }
                            }
                        }
                    }
                    if (refine) {
                        for (int k = 0; k < TOPK; ++k) {
                            float best = -INFINITY; int bestE = E;
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < EPL; ++j) {
                                const int e = int(lane) + 32 * j;
                                if (sLo[j] > best || (sLo[j] == best && e < bestE)) { best = sLo[j]; bestE = e; }
                            }
                            const float top = simd_max(best);
                            const int winner = simd_min(best == top ? bestE : E);
                            if (k == TOPK - 1) tau = top;
                            _Pragma("clang loop unroll(full)")
                            for (int j = 0; j < EPL; ++j) {
                                if (int(lane) + 32 * j == winner) sLo[j] = -INFINITY;
                            }
                        }
                    }
                    int rowCnt = 0;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < EPL; ++j) {
                        const uint mask = uint(simd_vote::vote_t(simd_ballot(rowBad || (sHi[j] >= tau))));
                        if (lane == 0u) tg_survMask[lr][j] = mask;
                        rowCnt += popcount(mask);
                    }
                    if (lane == 0u) tg_rowOff[lr + 1] = rowCnt;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                threadgroup ushort tg_expOff[orderedK32 ? E + 1 : 1];
                threadgroup int tg_totalExp;
                int totalTasks = 0;
                if constexpr (orderedK32) {
                    if (int(tid) < E) {
                        int c = 0; const int wIdx = int(tid) >> 5; const uint bit = 1u << (int(tid) & 31);
                        _Pragma("clang loop unroll(full)")
                        for (int lr = 0; lr < 16; ++lr) c += ((r0 + lr < M) && ((tg_survMask[lr][wIdx] & bit) != 0u)) ? 1 : 0;
                        tg_expOff[tid] = ushort(c);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        uint c0 = tg_expOff[lane], c1 = tg_expOff[lane + 32u], c2 = tg_expOff[lane + 64u], c3 = tg_expOff[lane + 96u];
                        uint p0 = simd_prefix_exclusive_sum(c0); uint t0 = simd_sum(c0);
                        uint p1 = t0 + simd_prefix_exclusive_sum(c1); uint t1 = t0 + simd_sum(c1);
                        uint p2 = t1 + simd_prefix_exclusive_sum(c2); uint t2 = t1 + simd_sum(c2);
                        uint p3 = t2 + simd_prefix_exclusive_sum(c3); uint t3 = t2 + simd_sum(c3);
                        tg_expOff[lane] = ushort(p0); tg_expOff[lane + 32u] = ushort(p1);
                        tg_expOff[lane + 64u] = ushort(p2); tg_expOff[lane + 96u] = ushort(p3);
                        if (lane == 0u) { tg_expOff[E] = ushort(t3); tg_totalExp = int(t3); }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    totalTasks = tg_totalExp;
                    \(diagEmit)
                    if (int(tid) < E) {
                        int pos = int(tg_expOff[tid]); const int wIdx = int(tid) >> 5; const uint bit = 1u << (int(tid) & 31);
                        _Pragma("clang loop unroll(full)")
                        for (int lr = 0; lr < 16; ++lr) if ((r0 + lr < M) && ((tg_survMask[lr][wIdx] & bit) != 0u)) tg_tasks[pos++] = ushort((lr << 8) | int(tid));
                    }
                } else {
                    if (sg == 0u) {
                        if (lane == 0u) tg_rowOff[0] = 0;
                        const int v = (lane < 16u) ? tg_rowOff[lane + 1] : 0;
                        const int pfx = simd_prefix_inclusive_sum(v);
                        if (lane < 16u) tg_rowOff[lane + 1] = pfx;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    totalTasks = tg_rowOff[16];
                    \(diagEmit)
                    for (int lr = int(sg); lr < 16; lr += NSG) {
                        if (r0 + lr >= M) continue;
                        int dst = tg_rowOff[lr];
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < EPL; ++j) {
                            const uint mask = tg_survMask[lr][j];
                            if ((mask >> lane) & 1u) {
                                const uint loMask = mask & ((1u << lane) - 1u);
                                tg_tasks[dst + popcount(loMask)] = ushort((lr << 8) | (int(lane) + 32 * j));
                            }
                            dst += popcount(mask);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Stage 2: ZERO-BARRIER software-pipelined exact FMA directly from L1/L2 (8-way L1 broadcast on x)
                for (int taskIdx = int(tid); taskIdx < totalTasks; taskIdx += NT) {
                    const ushort pk = tg_tasks[taskIdx];
                    const int tlr = int(pk >> 8), te = int(pk & 0xFFu);
                    const device uint4* xp = (const device uint4*)(x + size_t(r0 + tlr) * K);
                    const device uint4* wp = (const device uint4*)(w + size_t(te) * K);
                \(stage2Chain)
                    tg_logits[tlr][te] = acc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Stage 3: Exact reference top-K selection over exact survivor logits
                for (int lr = int(sg); lr < 16; lr += NSG) {
                    const int row = r0 + lr;
                    if (row >= M) break;
                    const threadgroup float* lp = &tg_logits[lr][0];
                    float score[EPL], sel[EPL];
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < EPL; ++j) {
                        if ((tg_survMask[lr][j] >> lane) & 1u) {
                            const int e = int(lane) + 32 * j;
                            score[j] = certnax::exact_sigmoid(lp[e]);
                            sel[j] = score[j] + bias[e];
                        } else {
                            score[j] = 0.0f;
                            sel[j] = -INFINITY;
                        }
                    }
                    uint myE = 0u; float myP = 0.0f, total = 0.0f;
                    for (int k = 0; k < TOPK; ++k) {
                        float best = -INFINITY; int bestE = E;
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < EPL; ++j) {
                            const int e = int(lane) + 32 * j;
                            if (sel[j] > best || (sel[j] == best && e < bestE)) { best = sel[j]; bestE = e; }
                        }
                        const float top = simd_max(best);
                        const int winner = simd_min(best == top ? bestE : E);
                        float s = 0.0f;
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < EPL; ++j) {
                            if (int(lane) + 32 * j == winner) { s = score[j]; sel[j] = -INFINITY; }
                        }
                        const float p = simd_sum(s);
                        total += p;
                        if (int(lane) == k) { myE = uint(winner); myP = p; }
                    }
                    if (int(lane) < TOPK) {
                        const float wt = myP / (total + params[1]) * params[0];
                        int dst = int(lane);
                        if constexpr (SORT_ASC) {
                            dst = 0;
                            _Pragma("clang loop unroll(full)")
                            for (int q = 0; q < TOPK; ++q) dst += (simd_shuffle(myE, ushort(q)) < myE) ? 1 : 0;
                        }
                        indices[size_t(row) * TOPK + dst] = myE;
                        weights[size_t(row) * TOPK + dst] = wt;
                    }
                }
                """,
            header: certNaxHeader,
            ensureRowContiguous: true)
    }

    private static let routerCertNaxKernel = makeRouterCertNaxKernel(diag: false)
    private static let routerCertNaxDiagKernel = makeRouterCertNaxKernel(diag: true)

    private struct LaunchKey: Hashable {
        let kind: Int
        let tile: Tile
        let rows: Int
        let outputs: Int
        let inputType: DType
        let weightType: DType
    }

    /// BF16 copies of already-evaluated FP32 weights whose values round-trip
    /// through BF16 bit-identically (checkpoint router and message-gate weights
    /// are stored in BF16 and widened at load). Reading BF16 halves weight DRAM
    /// traffic while widening back to the exact same FP32 bits on load.
    private final class ExactWeightCache: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [ObjectIdentifier: (source: MLXArray, copy: MLXArray)] = [:]
        private var norms: [ObjectIdentifier: (source: MLXArray, norms: MLXArray)] = [:]
        private var selectParams: [UInt32: MLXArray] = [:]
        private var certSelectParams: [UInt64: MLXArray] = [:]
        private var diagVisitCount = 0
        static let capacity = 512

        func nextDiagVisit() -> Int {
            lock.withLock {
                diagVisitCount += 1
                return diagVisitCount
            }
        }

        func rowNorms(_ w: MLXArray) -> MLXArray {
            let id = ObjectIdentifier(w)
            if let hit = lock.withLock({ norms[id] }) { return hit.norms }
            let wf = w.dtype == .float32 ? w : w.asType(.float32)
            let n = (sqrt(sum(wf * wf, axis: -1)) * Float(1.001)).asType(.float32)
            eval(n)
            lock.withLock {
                if norms.count >= Self.capacity { norms.removeAll() }
                norms[id] = (w, n)
            }
            return n
        }

        func certParams(routeScale: Float, k: Int, cSafe: Float) -> MLXArray {
            let key =
                (UInt64(routeScale.bitPattern) << 32) ^ UInt64(cSafe.bitPattern)
                ^ (UInt64(k) &* 0x9E37_79B9_7F4A_7C15)
            return lock.withLock {
                if let hit = certSelectParams[key] { return hit }
                let ku = Double(k) * (1.0 / 16_777_216.0)
                let gammaK = ku / max(1e-6, 1.0 - ku)
                let gammaScale = Float(Double(cSafe) * gammaK * 1.001)
                let a = MLXArray([routeScale, 1e-20, gammaScale, 1e-5, 0, 0, 0, 0])
                eval(a)
                certSelectParams[key] = a
                return a
            }
        }

        func copy(_ w: MLXArray) -> MLXArray {
            guard w.dtype == .float32 else { return w }
            let id = ObjectIdentifier(w)
            if let hit = lock.withLock({ entries[id] }) { return hit.copy }
            guard (try? w.evaluatedBufferInfo()) != nil else { return w }
            let half = w.asType(.bfloat16)
            eval(half)
            let exact = arrayEqual(half.asType(.float32), w).item(Bool.self)
            let chosen = exact ? half : w
            lock.withLock {
                if entries.count >= Self.capacity { entries.removeAll() }
                entries[id] = (w, chosen)
            }
            return chosen
        }

        func contains(_ weight: MLXArray) -> Bool {
            lock.withLock { entries[ObjectIdentifier(weight)] != nil }
        }

        func invalidate(_ weights: [MLXArray]) {
            guard !weights.isEmpty else { return }
            lock.withLock {
                for weight in weights {
                    let id = ObjectIdentifier(weight)
                    if let entry = entries.removeValue(forKey: id) {
                        norms.removeValue(forKey: ObjectIdentifier(entry.copy))
                    }
                    norms.removeValue(forKey: id)
                }
            }
        }

        // Eight floats: keeps buffer in device address space (never constant).
        func routerParams(routeScale: Float) -> MLXArray {
            let bits = routeScale.bitPattern
            return lock.withLock {
                if let hit = selectParams[bits] { return hit }
                let a = MLXArray([routeScale, 1e-20, 0, 0, 0, 0, 0, 0])
                eval(a)
                selectParams[bits] = a
                return a
            }
        }
    }

    private static let exactWeights = ExactWeightCache()

    /// Returns a BF16 copy of `w` when `exactWeightCacheActive` is enabled and `w`
    /// is an evaluated FP32 array whose values are exact in BF16; returns `w`
    /// unchanged otherwise (including when `w` is already `.bfloat16` or caching is disabled).
    static func exactWeight(_ w: MLXArray) -> MLXArray {
        guard exactWeightCacheActive else { return w }
        return exactWeights.copy(w)
    }

    static func warmRouterWeight(_ w: MLXArray) {
        guard active, Inkling2PrefillSwitches.exactRouterActive else { return }
        let exact = exactWeight(w)
        if certRouterMode != 0, exact.dtype == .bfloat16 {
            _ = exactWeights.rowNorms(exact)
        }
    }

    static func hasCachedExactWeight(_ w: MLXArray) -> Bool {
        exactWeights.contains(w)
    }

    static func invalidate(weights: [MLXArray]) {
        exactWeights.invalidate(weights)
    }

    static func invalidate(_ textModel: Inkling2TextModel) {
        var weights: [MLXArray] = []
        weights.reserveCapacity(textModel.layers.count * 13)
        for layer in textModel.layers {
            weights.append(layer.mlp.router.weight)
            for gate in layer.controllers?.gates ?? [] {
                weights.append(gate.forget)
                weights.append(gate.gain)
                if let fused = gate.fusedWeight {
                    weights.append(fused)
                }
            }
        }
        exactWeights.invalidate(weights)
    }

    private final class Launches: @unchecked Sendable {
        private let lock = NSLock()
        private var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        /// Chunk lengths vary; start over rather than keep every one.
        static let capacity = 1024

        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let l = launches[key] { return l }
                if launches.count >= Self.capacity { launches.removeAll() }
                let l = make()
                launches[key] = l
                return l
            }
        }
    }

    private static let launches = Launches()

    /// `matmul` on `tile`: the same bits as the 64 x 64 kernel. Accepts `.float32`
    /// or `.bfloat16` `x` and `.float32` or exact `.bfloat16` weights (widened to FP32 on load).
    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray, tile: Tile) -> MLXArray {
        guard active else {
            let xf = x.dtype == .float32 ? x : x.asType(.float32)
            let wf = w.dtype == .float32 ? w : w.asType(.float32)
            return MLX.matmul(xf, wf.T)
        }
        let weight = exactWeight(w)
        let input = (x.dtype == .bfloat16 || x.dtype == .float32) ? x : x.asType(.float32)
        let effectiveTile: Tile
        if tile.valid(maxThreadgroupBytes: threadgroupByteLimit) {
            effectiveTile = tile
        } else {
            effectiveTile = Self.tile(
                outputs: weight.dim(0), inputType: input.dtype, weightType: weight.dtype)
        }
        let m = input.dim(0)
        let n = weight.dim(0)
        let (tx, ty) = effectiveTile.threads
        let launch = launches.launch(
            LaunchKey(
                kind: 0, tile: effectiveTile, rows: m, outputs: n, inputType: input.dtype,
                weightType: weight.dtype)
        ) {
            tiledKernel.prepare(
                template: [
                    ("BM", effectiveTile.rows), ("BN", effectiveTile.columns),
                    ("BK", effectiveTile.depth),
                    ("RM", effectiveTile.threadRows), ("RN", effectiveTile.threadColumns),
                    ("XT", input.dtype), ("WT", weight.dtype),
                    ("TG_LIMIT", threadgroupByteLimit),
                ],
                grid: (
                    ((n + effectiveTile.columns - 1) / effectiveTile.columns) * tx,
                    ((m + effectiveTile.rows - 1) / effectiveTile.rows) * ty, 1
                ),
                threadGroup: (tx, ty, 1), outputShapes: [[m, n]], outputDTypes: [.float32])
        }
        return launch([input, weight])[0]
    }

    /// `x` `[M, K]` FP32 or BF16, `w` `[N, K]` FP32 or exact BF16. Returns `[M, N]` FP32.
    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray {
        guard active else {
            let xf = x.dtype == .float32 ? x : x.asType(.float32)
            let wf = w.dtype == .float32 ? w : w.asType(.float32)
            return MLX.matmul(xf, wf.T)
        }
        let m = x.dim(0)
        let n = w.dim(0)
        if tilesActive {
            let weight = exactWeight(w)
            let inputType: DType =
                (x.dtype == .bfloat16 || x.dtype == .float32) ? x.dtype : .float32
            let chosen = Self.tile(outputs: n, inputType: inputType, weightType: weight.dtype)
            if chosen.valid { return matmul(x, transposedWeight: w, tile: chosen) }
        }
        let weight = exactWeight(w)
        let xf = x.dtype == .float32 ? x : x.asType(.float32)
        return kernel(
            [xf, weight],
            template: [("WT", weight.dtype)],
            grid: (((n + 63) / 64) * 16, ((m + 63) / 64) * 16, 1), threadGroup: (16, 16, 1),
            outputShapes: [[m, n]], outputDTypes: [.float32]
        )[0]
    }

    /// Direct BF16-in prefill router: skips BF16->FP32 input cast and unused `[M, E]`
    /// selection write, optionally pre-sorting `(indices, weights)` ascending by expert ID.
    /// 0-ULP bit-identical to `router(x)` (with identical selection-descending weight sum).
    static func routePrefill(
        _ router: Inkling2Router, _ x: MLXArray, sortAscending: Bool
    ) -> (indices: MLXArray, weights: MLXArray)? {
        guard active, Inkling2PrefillSwitches.exactRouterActive, tilesActive,
            !Inkling2RowExact.active,
            Inkling2Router.selectKernelOverride ?? Inkling2Router.selectKernelEnabled,
            Inkling2Diagnostics.routerSelection == nil,
            !sortAscending || Inkling2Diagnostics.routerIndices == nil,
            x.ndim == 2, x.dtype == .bfloat16 || x.dtype == .float32,
            router.bias.dtype == .float32,
            router.weight.dtype == .float32 || router.weight.dtype == .bfloat16
        else { return nil }
        let m = x.dim(0)
        let k = x.dim(1)
        let experts = router.weight.dim(0)
        let topK = router.topK
        guard m > 0, experts >= 32, experts <= 256, experts % 32 == 0,
            topK > 0, topK <= 32, topK <= experts, router.bias.dim(0) == experts
        else { return nil }
        let certMode = certRouterMode
        if certMode != 0, x.dtype == .bfloat16, k >= 64, k % 64 == 0 {
            let weight = exactWeight(router.weight)
            if weight.dtype == .bfloat16 {
                let nBlocks = experts / 32
                let wn = (nBlocks % 4 == 0) ? 4 : ((nBlocks % 2 == 0) ? 2 : 1)
                let sk = (k >= 128 && k % 128 == 0 && (32 * wn * 4) <= 1024) ? 4 : 2
                let threads = 32 * wn * sk
                if experts <= threads {
                    let wNorm = exactWeights.rowNorms(weight)
                    let cSafe = certRouterCSafe
                    let prm = exactWeights.certParams(
                        routeScale: router.routeScale, k: k, cSafe: cSafe)
                    let diag = (certMode == 2)
                    let key = LaunchKey(
                        kind: (diag ? 22 : 20) + (sortAscending ? 1 : 0),
                        tile: Tile(
                            rows: topK, columns: wn, depth: k, threadRows: sk, threadColumns: 1),
                        rows: m, outputs: experts, inputType: .bfloat16, weightType: .bfloat16)
                    let launch = launches.launch(key) {
                        (diag ? routerCertNaxDiagKernel : routerCertNaxKernel).prepare(
                            template: [
                                ("K", k), ("E", experts), ("TOPK", topK),
                                ("WN", wn), ("SK", sk),
                                ("ALIGN_M", m % 16 == 0), ("SORT_ASC", sortAscending),
                            ],
                            grid: (((m + 15) / 16) * threads, 1, 1),
                            threadGroup: (threads, 1, 1),
                            outputShapes: diag
                                ? [[m, topK], [m, topK], [3]] : [[m, topK], [m, topK]],
                            outputDTypes: diag
                                ? [.uint32, .float32, .uint32] : [.uint32, .float32],
                            initValue: diag ? 0 : nil)
                    }
                    let out = launch([x, weight, router.bias, wNorm, prm])
                    if diag {
                        let refLogits = matmul(x, transposedWeight: router.weight)
                        let nsg = 4
                        let rkey = LaunchKey(
                            kind: sortAscending ? 2 : 1,
                            tile: Tile(
                                rows: topK, columns: nsg, depth: 1, threadRows: 1, threadColumns: 1),
                            rows: m, outputs: experts, inputType: .float32, weightType: .float32)
                        let rlaunch = launches.launch(rkey) {
                            routerSelectKernel.prepare(
                                template: [
                                    ("E", experts), ("TOPK", topK), ("NSG", nsg),
                                    ("SORT_ASC", sortAscending),
                                ],
                                grid: (((m + nsg - 1) / nsg) * nsg * 32, 1, 1),
                                threadGroup: (nsg * 32, 1, 1),
                                outputShapes: [[m, topK], [m, topK]],
                                outputDTypes: [.uint32, .float32])
                        }
                        let refOut = rlaunch([
                            refLogits, router.bias,
                            exactWeights.routerParams(routeScale: router.routeScale),
                        ])
                        let idxOk = arrayEqual(out[0], refOut[0])
                        let wtOk = arrayEqual(out[1], refOut[1])
                        eval(out[2], idxOk, wtOk)
                        let st = out[2].asArray(UInt32.self)
                        let visit = exactWeights.nextDiagVisit()
                        let avgSurv = Double(st[0]) / Double(m)
                        let iOk = idxOk.item(Bool.self)
                        let wOk = wtOk.item(Bool.self)
                        fputs(
                            String(
                                format:
                                    "[CertRouter] visit=%d M=%d E=%d csafe=%.2f avg_surv=%.2f/%d max_tg_tasks=%u bad_rows=%u idx_ok=%@ wt_ok=%@%@\n",
                                visit, m, experts, cSafe, avgSurv, experts, st[1], st[2],
                                iOk ? "true" : "false", wOk ? "true" : "false",
                                (iOk && wOk) ? "" : " MISMATCH!"), stderr)
                    }
                    Inkling2Diagnostics.routerIndices?(out[0])
                    return (out[0], out[1])
                }
            }
        }
        let logits = matmul(x, transposedWeight: router.weight)
        let nsg = 4
        let key = LaunchKey(
            kind: sortAscending ? 2 : 1,
            tile: Tile(rows: topK, columns: nsg, depth: 1, threadRows: 1, threadColumns: 1),
            rows: m, outputs: experts, inputType: .float32, weightType: .float32)
        let launch = launches.launch(key) {
            routerSelectKernel.prepare(
                template: [
                    ("E", experts), ("TOPK", topK), ("NSG", nsg), ("SORT_ASC", sortAscending),
                ],
                grid: (((m + nsg - 1) / nsg) * nsg * 32, 1, 1),
                threadGroup: (nsg * 32, 1, 1),
                outputShapes: [[m, topK], [m, topK]],
                outputDTypes: [.uint32, .float32])
        }
        let out = launch([
            logits, router.bias, exactWeights.routerParams(routeScale: router.routeScale),
        ])
        Inkling2Diagnostics.routerIndices?(out[0])
        return (out[0], out[1])
    }
}
