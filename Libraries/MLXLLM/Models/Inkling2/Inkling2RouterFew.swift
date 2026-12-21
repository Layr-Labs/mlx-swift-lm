import MLX

extension Inkling2Kernels {
    static let gateFewEnabled = Inkling2Env.bool("DARKBLOOM_INKLING2_GATE_FEW", default: true)
    @TaskLocal static var gateFewOverride: Bool? = nil
    static var gateFewActive: Bool {
        active && (gateFewOverride ?? gateFewEnabled)
    }

    private static let fewRowHeader =
        header + """

            template <int SK>
            inline float ink2_chain_total(float v) {
                float t = v;
                for (int i = 1; i < SK; i++) {
                    t += simd_shuffle_down(v, ushort(i));
                }
                return t;
            }

            template <typename T, typename WT, int FMT, int K, int SK, int R, typename OPT>
            inline void ink2_row_chain_few(
                const device T* xbase, size_t xRowStride, const device WT* wrow,
                const device uchar* srow, int ks, thread float* acc) {
                #pragma unroll
                for (int m = 0; m < R; m++) {
                    acc[m] = 0.0f;
                }
                if (ks >= K / 32) {
                    return;
                }
                ink2_raw8<WT, FMT> cw[4];
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    cw[b] = ink2_load_raw8<WT, FMT>(wrow, srow, ks * 32 + b * 8);
                }
                for (int s = ks; s < K / 32; s += SK) {
                    ink2_raw8<WT, FMT> nw[4];
                    const int sn = s + SK;
                    if (sn < K / 32) {
                        #pragma unroll
                        for (int b = 0; b < 4; b++) {
                            nw[b] = ink2_load_raw8<WT, FMT>(wrow, srow, sn * 32 + b * 8);
                        }
                    }
                    float w[32];
                    #pragma unroll
                    for (int b = 0; b < 4; b++) {
                        const ink2_v8 q = ink2_decode_raw8<WT, FMT, false>(cw[b], nullptr);
                        w[b * 8 + 0] = q.lo.x; w[b * 8 + 1] = q.lo.y; w[b * 8 + 2] = q.lo.z; w[b * 8 + 3] = q.lo.w;
                        w[b * 8 + 4] = q.hi.x; w[b * 8 + 5] = q.hi.y; w[b * 8 + 6] = q.hi.z; w[b * 8 + 7] = q.hi.w;
                    }
                    #pragma unroll
                    for (int m = 0; m < R; m++) {
                        float v[32];
                        const device T* xr = xbase + size_t(m) * xRowStride;
                        #pragma unroll
                        for (int b = 0; b < 4; b++) {
                            const ink2_v8 u = ink2_load8<T>(xr + s * 32 + b * 8);
                            v[b * 8 + 0] = u.lo.x; v[b * 8 + 1] = u.lo.y; v[b * 8 + 2] = u.lo.z; v[b * 8 + 3] = u.lo.w;
                            v[b * 8 + 4] = u.hi.x; v[b * 8 + 5] = u.hi.y; v[b * 8 + 6] = u.hi.z; v[b * 8 + 7] = u.hi.w;
                        }
                        float a = acc[m];
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            #pragma unroll
                            for (int c = 0; c < 8; c++) {
                                const int k = (c / 2) * 8 + 2 * j + (c & 1);
                                a = fma(float(OPT(w[k])), float(OPT(v[k])), a);
                            }
                        }
                        acc[m] = a;
                    }
                    #pragma unroll
                    for (int b = 0; b < 4; b++) {
                        if (sn < K / 32) cw[b] = nw[b];
                    }
                }
            }
            """

    private static let gateDownFewKernel = MLXFast.metalKernel(
        name: "inkling2_gate_down_few", inputNames: ["pre", "w0", "w1", "w2"],
        outputNames: ["out"], source: """
            const int tid = int(thread_position_in_grid.x);
            const int sub = tid % SK;
            const int col = tid / SK;
            const bool valid = col < NN * RANK;
            const int j = valid ? col / RANK : 0;
            const device WT* w = j == 0 ? w0 : j == 1 ? w1 : w2;
            float acc[R];
            ink2_row_chain_few<T, WT, 0, K, SK, R, OPT>(
                pre + size_t(j) * R * K, size_t(K), w + size_t(col % RANK) * K, nullptr, sub, acc);
            #pragma unroll
            for (int m = 0; m < R; m++) {
                const float total = ink2_chain_total<SK>(acc[m]);
                if (valid && sub == 0) out[size_t(m) * NN * RANK + col] = OT(total);
            }
            """, header: fewRowHeader)

    static func gateDownFew(_ pre: MLXArray, weights: [MLXArray], outType: DType) -> MLXArray? {
        let n = weights.count
        guard gateFewActive, n == 1 || n == 3, pre.ndim == 3, pre.dim(0) == n,
            let w = weights.first, w.ndim == 2, supportsActivation(w.dtype),
            supportsActivation(pre.dtype), supportsActivation(outType),
            weights.allSatisfy({ $0.shape == w.shape && $0.dtype == w.dtype }) else { return nil }
        let (rows, k, rank) = (pre.dim(1), pre.dim(2), w.dim(0))
        guard (2...8).contains(rows), k >= 32, k % 32 == 0, w.dim(1) == k,
            rank > 0, rank % 4 == 0 else { return nil }
        let opt = operandType(x: pre.dtype, weight: w.dtype, dense: true)
        let sk = segmentedSplitK(k, outputs: rank)
        guard opt != .float32, 32 % sk == 0 else { return nil }
        let key = LaunchKey(kernel: 57758, dtype: pre.dtype, weightType: w.dtype,
            a: k, b: rows, c: rank, d: n, e: outType == .float32 ? 1 : outType == .bfloat16 ? 2 : 3,
            f: opt == .bfloat16 ? 1 : 2)
        let launch = launches.launch(key) {
            gateDownFewKernel.prepare(
                template: [("T", pre.dtype), ("WT", w.dtype), ("OT", outType), ("OPT", opt),
                    ("K", k), ("SK", sk), ("RANK", rank), ("NN", n), ("R", rows)],
                grid: ((n * rank * sk + 127) / 128 * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[rows, n * rank]], outputDTypes: [outType])
        }
        return launch([pre, w, weights[min(1, n - 1)], weights[n - 1]])[0]
    }

    private static let routerFewKernel = MLXFast.metalKernel(
        name: "inkling2_router_few",
        inputNames: ["x", "w"],
        outputNames: ["out"],
        source: """
            const int g0 = int(thread_position_in_grid.x);
            const int sub = g0 % SK;
            const int ex = g0 / SK;
            const bool valid = ex < E;
            const int exSafe = valid ? ex : 0;
            float acc[R];
            ink2_row_chain_few<T, WT, 0, K, SK, R, OPT>(
                x, size_t(K), w + size_t(exSafe) * K, nullptr, sub, acc);
            #pragma unroll
            for (int m = 0; m < R; m++) {
                const float total = ink2_chain_total<SK>(acc[m]);
                if (valid && sub == 0) {
                    out[size_t(m) * E + ex] = total;
                }
            }
            """,
        header: fewRowHeader)

    static func routerFew(_ x: MLXArray, weight w: MLXArray) -> MLXArray? {
        guard gateFewActive, x.ndim == 2, w.ndim == 2, supportsActivation(x.dtype),
            supportsActivation(w.dtype)
        else { return nil }
        let (rows, k) = (x.dim(0), x.dim(1))
        let experts = w.dim(0)
        guard rows >= 2, rows <= 8, experts > 0, w.dim(1) == k, k >= 32, k % 32 == 0 else {
            return nil
        }
        let opt = operandType(x: x.dtype, weight: w.dtype, dense: true)
        let sk = segmentedSplitK(k, outputs: experts)
        guard opt != .float32, 32 % sk == 0 else { return nil }
        var key = LaunchKey(
            kernel: 57760, dtype: x.dtype, weightType: w.dtype, a: k, b: rows, c: experts)
        key.d = opt == .bfloat16 ? 1 : 2
        let tg = 128
        let totalThreads = experts * sk
        let launch = launches.launch(key) {
            routerFewKernel.prepare(
                template: [
                    ("T", x.dtype), ("WT", w.dtype), ("OPT", opt), ("K", k), ("SK", sk),
                    ("E", experts), ("R", rows),
                ],
                grid: ((totalThreads + tg - 1) / tg * tg, 1, 1), threadGroup: (tg, 1, 1),
                outputShapes: [[rows, experts]], outputDTypes: [.float32])
        }
        return launch([x, w])[0]
    }
}
