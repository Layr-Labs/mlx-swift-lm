// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// `Qwen4ExpRMSNorm` (zero-centred weight, no groups) in ONE launch for rows
/// of 128 to 4096 values (QSA q/k norms, the indexer's layer norms, the MTP
/// head's hidden-width norms) of decode, verify and multirow rows. The
/// uncompiled expression is about ten launches (the casts, the square, the
/// row sum, the mean multiply, `+ eps`, `rsqrt`, two multiplies, `1 + w`).
/// Every value takes that expression's FP32 arithmetic in the same order:
///   - the row sum is MLX's `row_reduce_looped` / `row_reduce_simple` with
///     its threadgroup for the row size (`threadgroup_size_from_row_size`):
///     thread t adds the squares of values [4t, 4t + 4) of every
///     4·TG-wide block in order into a total from zero, each 32 threads
///     `simd_sum`, and with several SIMD groups one more `simd_sum` of
///     their partials (the lanes past them add zero). The launch's one SIMD
///     group plays each virtual SIMD group's 32 threads in turn, so every
///     `simd_sum` sees MLX's values in its lane order;
///   - the mean multiplies by MLX's `1 / D` (exact for these widths);
///   - `metal::precise::rsqrt` (MLX's `Rsqrt`), then `y * r`, `1 + w` and
///     `(y * r) * (1 + w)`, each rounded to FP32, and one cast to the
///     input dtype.
/// Grouped norms (the PLE norms: groups of the hidden width over the four
/// streams) take one row per group with that group's weight slice.
/// x is read through its strides (a split or sliced view is not copied).
/// Diagnostic only: `DARKBLOOM_QWEN4_RMSNORM_KERNEL=0`.
///
/// `simdGroups` (`qwen4_moe` rows of 1,024 values or more): the same values
/// on a threadgroup of MLX's real SIMD groups (`simdGroupsKernel`). SIMD
/// group v computes virtual SIMD group v's totals and `simd_sum`, and lane l
/// of the second `simd_sum` reads group l's partial, so every `simd_sum` sees
/// the same values in the same lanes and every output keeps its bits. One
/// SIMD group playing sixteen in turn is a serial chain on the step's
/// critical path (23-33 us per 4 x 2,048 call on sd2).
enum Qwen4ExpRMSNormKernel {
    static let enabledByEnvironment =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_RMSNORM_KERNEL"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    static let simdGroupsEnvironmentKey = "DARKBLOOM_QWEN4_RMSNORM_SG"

    /// `simdGroupsEnvironmentKey` as this process started with it. On unless
    /// `0/false/no/off`.
    static let simdGroupsEnabledInProcess = simdGroupsEnabled(
        environment: Qwen4ExpEnvironment.snapshot)

    static func simdGroupsEnabled(environment: [String: String]) -> Bool {
        let raw = environment[simdGroupsEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Whether a model of `modelType` puts its wide norms on the real SIMD
    /// groups (`qwen4_moe`, the switch on).
    static func simdGroupsApplies(
        modelType: String?, enabled: Bool = simdGroupsEnabledInProcess
    ) -> Bool {
        guard enabled, let modelType else { return false }
        return modelType.hasPrefix("qwen4_moe")
    }

    /// Rows of one call the launch serves: decode, verify windows, multirow
    /// decode, and prompt chunks (within Metal's threadgroup grid limit).
    static let maxRows = 65_535

    /// MLX's `threadgroup_size_from_row_size` (N_READS = 4).
    static func reduceThreads(rowSize: Int) -> Int {
        if rowSize <= 512 { return 32 }
        if rowSize <= 1024 { return 128 }
        return min(1024, ((rowSize + 3) / 4 + 31) / 32 * 32)
    }

    /// Row widths whose reduction this launch reproduces: powers of two from
    /// 128 to 4096 (whole 4·TG blocks, an exact `1 / D`).
    static func covers(_ dimensions: Int) -> Bool {
        guard dimensions >= 128, dimensions <= 4_096, dimensions & (dimensions - 1) == 0
        else { return false }
        return dimensions % (4 * reduceThreads(rowSize: dimensions)) == 0
    }

    private static let scalarLock = NSLock()
    nonisolated(unsafe) private static var scalarCache: [UInt32: MLXArray] = [:]

    static func cachedScalar(_ value: Float) -> MLXArray {
        scalarLock.withLock {
            let key = value.bitPattern
            if let result = scalarCache[key] { return result }
            let result = MLXArray([value])
            if scalarCache.count < 32 {
                scalarCache[key] = result
            }
            return result
        }
    }

    private struct LaunchKey: Hashable {
        let wide: Bool
        let dtype: DType
        let dimensions: Int
        let threads: Int
        let groups: Int
        let rows: Int
        let ndim: Int
        let d0: Int
        let d1: Int
        let d2: Int
        let d3: Int
    }

    private static let launchCacheLimit = 128
    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func cachedLaunch(
        for key: LaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchLock.withLock {
            if let cached = launchCache[key] { return cached }
            let launch = build()
            if launchCache.count < launchCacheLimit {
                launchCache[key] = launch
            }
            return launch
        }
    }

    /// `Qwen4ExpRMSNorm(x)` for `weight [D]` (no groups) or `weight [G·D]`
    /// with `groupSize` D (each D-wide group of the last axis normalized with
    /// its own weight slice, as the module's reshape does), or nil where not
    /// covered. `simdGroups`: rows of 1,024 values or more on the real SIMD
    /// groups (`simdGroupsKernel`, the same bits); the caller passes
    /// `simdGroupsApplies(modelType:)`.
    static func apply(
        _ x: MLXArray, weight: MLXArray, eps: Float, groupSize: Int? = nil,
        simdGroups: Bool = false
    ) -> MLXArray? {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu, x.ndim >= 1 else {
            return nil
        }
        let width = x.dim(-1)
        let dimensions = groupSize ?? width
        guard dimensions > 0, width % dimensions == 0, covers(dimensions),
            weight.ndim == 1, weight.dim(0) == width,
            [.bfloat16, .float16, .float32].contains(x.dtype),
            [.bfloat16, .float16, .float32].contains(weight.dtype)
        else { return nil }
        let rows = x.size / dimensions
        guard rows >= 1, rows <= maxRows else { return nil }
        let threads = reduceThreads(rowSize: dimensions)
        // One SIMD group per row where MLX's reduction has one anyway.
        let wide = simdGroups && threads > 32
        let groups = width / dimensions
        let epsArray = cachedScalar(eps)
        let ndim = x.ndim
        if ndim <= 4 {
            let d0 = x.dim(0)
            let d1 = ndim > 1 ? x.dim(1) : 0
            let d2 = ndim > 2 ? x.dim(2) : 0
            let d3 = ndim > 3 ? x.dim(3) : 0
            let launch = cachedLaunch(
                for: LaunchKey(
                    wide: wide, dtype: x.dtype, dimensions: dimensions, threads: threads,
                    groups: groups, rows: rows, ndim: ndim, d0: d0, d1: d1, d2: d2, d3: d3)
            ) {
                let outputShape: [Int]
                switch ndim {
                case 1: outputShape = [d0]
                case 2: outputShape = [d0, d1]
                case 3: outputShape = [d0, d1, d2]
                default: outputShape = [d0, d1, d2, d3]
                }
                return (wide ? simdGroupsKernel : kernel).prepare(
                    template: [
                        ("T", x.dtype), ("D", dimensions),
                        ("TG", threads), ("G", groups),
                    ],
                    grid: (wide ? threads : 32, 1, rows),
                    threadGroup: (wide ? threads : 32, 1, 1),
                    outputShapes: [outputShape], outputDTypes: [x.dtype])
            }
            return launch([x, weight, epsArray])[0]
        }
        let outputs = (wide ? simdGroupsKernel : kernel)(
            [x, weight, epsArray],
            template: [
                ("T", x.dtype), ("D", dimensions),
                ("TG", threads), ("G", groups),
            ],
            grid: (wide ? threads : 32, 1, rows), threadGroup: (wide ? threads : 32, 1, 1),
            outputShapes: [x.shape], outputDTypes: [x.dtype])
        return outputs[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_exp_rms_norm_rows",
        inputNames: ["x", "w", "eps"],
        outputNames: ["y"],
        source: """
            constexpr int N_READS = 4;
            constexpr int NS = TG / 32;
            constexpr int BLOCKS = D / (TG * N_READS);
            constexpr int PER_LANE = NS * BLOCKS * N_READS;
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.z;
            const int64_t base = elem_to_loc(int64_t(row) * D, x_shape, x_strides, x_ndim);
            const int64_t step = x_strides[x_ndim - 1];
            float values[PER_LANE];
            float mine = 0.0f;
            float sum = 0.0f;
            for (int v = 0; v < NS; ++v) {
              const int t = v * 32 + int(lane);
              float total = 0.0f;
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                for (int blk = 0; blk < BLOCKS; ++blk) {
                  for (int i = 0; i < N_READS; ++i) {
                    const int idx = blk * TG * N_READS + t * N_READS + i;
                    const float xv = static_cast<float>(x[base + idx * step]);
                    values[(v * BLOCKS + blk) * N_READS + i] = xv;
                    const float squared = xv * xv;
                    total = squared + total;
                  }
                }
                // `row_reduce_looped`'s aggregation over its one row.
                total = 0.0f + total;
              }
              const float partial = simd_sum(total);
              if (NS == 1) {
                sum = partial;
              } else if (int(lane) == v) {
                mine = partial;
              }
            }
            if (NS > 1) {
              sum = simd_sum(int(lane) < NS ? mine : 0.0f);
            }
            float inv;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = sum * (1.0f / float(D));
              const float shifted = mean + eps[0];
              inv = metal::precise::rsqrt(shifted);
            }
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int v = 0; v < NS; ++v) {
                const int t = v * 32 + int(lane);
                for (int blk = 0; blk < BLOCKS; ++blk) {
                  for (int i = 0; i < N_READS; ++i) {
                    const int idx = blk * TG * N_READS + t * N_READS + i;
                    const float normed = values[(v * BLOCKS + blk) * N_READS + i] * inv;
                    const float scale = 1.0f
                        + static_cast<float>(w[((row % uint(G)) * D + idx) * w_strides[0]]);
                    y[size_t(row) * D + idx] = static_cast<T>(normed * scale);
                  }
                }
              }
            }
            """,
        ensureRowContiguous: false)

    /// `kernel` on TG threads per row (NS = TG / 32 real SIMD groups): thread
    /// t = 32 v + lane computes `kernel`'s virtual thread t, and the second
    /// `simd_sum` reads SIMD group l's partial in lane l, as `kernel`'s lane l
    /// holds virtual group l's. The same values in every `simd_sum` and the
    /// same per-value arithmetic.
    private static let simdGroupsKernel = MLXFast.metalKernel(
        name: "qwen4_exp_rms_norm_rows_sg",
        inputNames: ["x", "w", "eps"],
        outputNames: ["y"],
        source: simdGroupsSource,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: false)

    static let simdGroupsSource = """
        constexpr int N_READS = 4;
        constexpr int NS = TG / 32;
        constexpr int BLOCKS = D / (TG * N_READS);
        constexpr int PER_THREAD = BLOCKS * N_READS;
        alignas(16) threadgroup float partials[NS];
        const uint lane = thread_index_in_simdgroup;
        const uint v = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.z;
        const int64_t base = elem_to_loc(int64_t(row) * D, x_shape, x_strides, x_ndim);
        const int64_t step = x_strides[x_ndim - 1];
        const int t = int(v) * 32 + int(lane);
        float values[PER_THREAD];
        float total = 0.0f;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          for (int blk = 0; blk < BLOCKS; ++blk) {
            for (int i = 0; i < N_READS; ++i) {
              const int idx = blk * TG * N_READS + t * N_READS + i;
              const float xv = static_cast<float>(x[base + idx * step]);
              values[blk * N_READS + i] = xv;
              const float squared = xv * xv;
              total = squared + total;
            }
          }
          // `row_reduce_looped`'s aggregation over its one row.
          total = 0.0f + total;
        }
        const float partial = simd_sum(total);
        if (lane == 0) {
          partials[v] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Every SIMD group sums the same NS partials in the same lanes.
        const float sum = simd_sum(int(lane) < NS ? partials[lane] : 0.0f);
        float inv;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          const float mean = sum * (1.0f / float(D));
          const float shifted = mean + eps[0];
          inv = metal::precise::rsqrt(shifted);
        }
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          for (int blk = 0; blk < BLOCKS; ++blk) {
            for (int i = 0; i < N_READS; ++i) {
              const int idx = blk * TG * N_READS + t * N_READS + i;
              const float normed = values[blk * N_READS + i] * inv;
              const float scale = 1.0f
                  + static_cast<float>(w[((row % uint(G)) * D + idx) * w_strides[0]]);
              y[size_t(row) * D + idx] = static_cast<T>(normed * scale);
            }
          }
        }
        threadgroup_clear(uint(t), uint(TG), partials);
        """
}

/// The QSA indexer's query prework in ONE launch: `q_layernorm`
/// (`Qwen4ExpRMSNorm`, `Qwen4ExpRMSNormKernel`'s arithmetic) and the default
/// M-RoPE of `Qwen35MRoPE.apply` on text positions (`[P, L]`, P = 1 or B,
/// every plane the same), for heads of 128 or 256 values. The rope keeps
/// the op chain's roundings: angle `float(pos) * inv_freq` in FP32,
/// `precise::cos`/`sin` cast to the activation dtype, then `x * cos` and
/// `rotate_half(x) * sin` each rounded to the dtype and their sum rounded;
/// values past the rotary width pass through. About fifteen launches (norm,
/// angles, the plane gather, cos/sin and casts, the half rotation and its
/// concatenations) become one. Writes `[B, L, H, D]` (the window's
/// `queries`). Diagnostic only: `DARKBLOOM_QWEN4_INDEX_QUERY_KERNEL=0`.
enum Qwen4ExpIndexQueryKernel {
    static let enabledByEnvironment =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_INDEX_QUERY_KERNEL"] != "0"
    static let fastEnabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_INDEX_QUERY_FAST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    private struct LaunchKey: Hashable {
        let fast: Bool
        let dtype: DType
        let batch: Int
        let length: Int
        let dimensions: Int
        let heads: Int
        let rotaryDim: Int
        let sgPerTG: Int
    }

    private static let launchCacheLimit = 64
    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    static let narrowSG1EnvKey = "DARKBLOOM_QWEN4_INDEX_QUERY_NARROW_SG1"
    private enum NarrowMode: Sendable { case off, race, force }
    private static let narrowSG1Mode: NarrowMode = {
        let r = Qwen4ExpEnvironment.snapshot[narrowSG1EnvKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r == "force" { return .force }
        if ["1", "true", "on", "yes", "race", "auto"].contains(r) { return .race }
        return .off
    }()
    nonisolated(unsafe) private static var fastSelected: [DType: Bool] = [:]
    nonisolated(unsafe) private static var narrowSG1Selected: [DType: Bool] = [:]

    private static func cachedLaunch(
        for key: LaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchLock.withLock {
            if let cached = launchCache[key] { return cached }
            let launch = build()
            if launchCache.count < launchCacheLimit {
                launchCache[key] = launch
            }
            return launch
        }
    }

    /// Load-time uint16 bit-exact check and timing race of `fastKernel`
    /// (4 simdgroups/TG, 0 TG mem, 0 barriers, `simd_shuffle_xor`, `uint2` I/O)
    /// against baseline `kernel`. Kill: `DARKBLOOM_QWEN4_INDEX_QUERY_FAST=0`.
    static func preCheck(
        dtype: DType = .bfloat16, dimensions: Int = 128, heads: Int = 4, rotaryDim: Int = 64,
        eps: Float = 1e-6, base: Float = 10_000_000
    ) {
        guard isEnabled, fastEnabledByEnvironment, Qwen4ExpRMSNormKernel.isEnabled,
            Device.defaultDevice().deviceType == .gpu,
            dtype == .bfloat16 || dtype == .float16, dimensions == 128, rotaryDim % 8 == 0
        else { return }
        if launchLock.withLock({ fastSelected[dtype] != nil }) { return }
        let half = rotaryDim / 2
        let freqs = (0 ..< half).map { idx in
            pow(base, -Float(2 * idx) / Float(rotaryDim))
        }
        let invFreq = MLXArray(freqs).asType(.float32)
        let weight = (MLXRandom.normal([dimensions], key: MLXRandom.key(0x4951_5700)) * Float(0.2))
            .asType(dtype)
        let epsArray = Qwen4ExpRMSNormKernel.cachedScalar(eps)

        let won: Bool = (try? withError { fault -> Bool in
            var probes: [(x: MLXArray, pos: MLXArray, len: Int)] = []
            for (i, len) in [1, 4, 512].enumerated() {
                let seed = UInt64(0x4951_0000 + i * 16)
                let proj = (MLXRandom.normal([1, len, heads + 1, dimensions], key: MLXRandom.key(seed))
                    * Float(0.5)).asType(dtype)
                let pos = MLXArray((0 ..< len).map { Int32(1024 + $0) }).reshaped([1, len])
                let refY = kernel(
                    [proj, weight, epsArray, pos, invFreq],
                    template: [("T", dtype), ("D", dimensions), ("H", heads), ("ROT", rotaryDim)],
                    grid: (32, 1, len * heads), threadGroup: (32, 1, 1),
                    outputShapes: [[1, len, heads, dimensions]], outputDTypes: [dtype])[0]
                let sgPerTG = (len * heads) % 4 == 0 ? 4 : 1
                let candY = fastKernel(
                    [proj, weight, epsArray, pos, invFreq],
                    template: [("T", dtype), ("D", dimensions), ("H", heads), ("ROT", rotaryDim)],
                    grid: (32, sgPerTG, (len * heads) / sgPerTG), threadGroup: (32, sgPerTG, 1),
                    outputShapes: [[1, len, heads, dimensions]], outputDTypes: [dtype])[0]
                let same = all(refY.view(dtype: .uint16) .== candY.view(dtype: .uint16))
                try fault.check()
                try checkedEval(same)
                guard same.item(Bool.self) else { return false }
                if len == 512 {
                    for p in 0 ..< 3 {
                        let px = (MLXRandom.normal(
                            [1, len, heads + 1, dimensions], key: MLXRandom.key(seed + 1 + UInt64(p)))
                            * Float(0.5)).asType(dtype)
                        probes.append((px, pos, len))
                    }
                }
            }
            guard probes.count == 3 else { return false }
            return try Qwen4ExpKernelChoice.preferAlternative(
                "index query norm+rope 0-tg fast vs baseline", outputs: 1
            ) { alt, i in
                let p = probes[i]
                if alt {
                    return [fastKernel(
                        [p.x, weight, epsArray, p.pos, invFreq],
                        template: [("T", dtype), ("D", dimensions), ("H", heads), ("ROT", rotaryDim)],
                        grid: (32, 4, (p.len * heads) / 4), threadGroup: (32, 4, 1),
                        outputShapes: [[1, p.len, heads, dimensions]], outputDTypes: [dtype])[0]]
                }
                return [kernel(
                    [p.x, weight, epsArray, p.pos, invFreq],
                    template: [("T", dtype), ("D", dimensions), ("H", heads), ("ROT", rotaryDim)],
                    grid: (32, 1, p.len * heads), threadGroup: (32, 1, 1),
                    outputShapes: [[1, p.len, heads, dimensions]], outputDTypes: [dtype])[0]]
            }
        }) ?? false

        launchLock.withLock { fastSelected[dtype] = won }
        FileHandle.standardError.write(
            Data("[qwen4-index-query] dtype=\(dtype) 0-tg fast \(won ? "selected" : "kept baseline")\n".utf8))
        if won, narrowSG1Mode != .off {
            let sg1: Bool = (try? withError { fault -> Bool in
                let pos4 = MLXArray((0 ..< 4).map { Int32(512 + $0) }).reshaped([1, 4])
                var p4: [MLXArray] = []
                for p in 0 ..< 12 {
                    p4.append((MLXRandom.normal([1, 4, heads + 1, dimensions], key: MLXRandom.key(UInt64(0x4951_8000 + p))) * Float(0.5)).asType(dtype))
                }
                try checkedEval(p4 + [pos4])
                func runIQ(_ x: MLXArray, _ sg: Int) -> MLXArray {
                    fastKernel([x, weight, epsArray, pos4, invFreq], template: [("T", dtype), ("D", dimensions), ("H", heads), ("ROT", rotaryDim)], grid: (32, sg, (4 * heads) / sg), threadGroup: (32, sg, 1), outputShapes: [[1, 4, heads, dimensions]], outputDTypes: [dtype])[0]
                }
                let eq = all(runIQ(p4[0], 4).view(dtype: .uint16) .== runIQ(p4[0], 1).view(dtype: .uint16))
                try checkedEval(eq); try fault.check()
                guard eq.item(Bool.self) else { return false }
                if narrowSG1Mode == .force { return true }
                return try Qwen4ExpKernelChoice.preferAlternative("index query narrow L=4 sg1 vs sg4", outputs: 4, timeGraphConstruction: false, trials: 16, cutoff: 0.985, run: { alt, i in
                    var ys: [MLXArray] = []
                    for j in 0 ..< 4 { ys.append(runIQ(p4[i * 4 + j], alt ? 1 : 4)) }
                    return ys
                })
            }) ?? false
            launchLock.withLock { narrowSG1Selected[dtype] = sg1 }
            FileHandle.standardError.write(Data("[qwen4-index-query] dtype=\(dtype) narrow_sg1=\(sg1)\n".utf8))
        }
    }

    /// `projected [B, L, heads + kv, D]` (the index projection), `positions
    /// [P, L]` integer text positions; nil where not covered.
    static func apply(
        projected: MLXArray, heads: Int, weight: MLXArray, eps: Float,
        positions: MLXArray, invFreq: MLXArray, rotaryDim: Int
    ) -> MLXArray? {
        guard isEnabled, Qwen4ExpRMSNormKernel.isEnabled,
            Device.defaultDevice().deviceType == .gpu, projected.ndim == 4,
            projected.dtype == .bfloat16 || projected.dtype == .float16
        else { return nil }
        let batch = projected.dim(0)
        let length = projected.dim(1)
        let dimensions = projected.dim(3)
        guard [128, 256].contains(dimensions), heads >= 1, heads <= projected.dim(2),
            weight.shape == [dimensions], positions.ndim == 2, positions.dim(1) == length,
            positions.dim(0) == 1 || positions.dim(0) == batch,
            [.int32, .int64, .uint32].contains(positions.dtype),
            invFreq.dtype == .float32, rotaryDim % 2 == 0, rotaryDim >= 2,
            rotaryDim <= dimensions, invFreq.shape == [rotaryDim / 2],
            batch * length * heads <= Qwen4ExpRMSNormKernel.maxRows
        else { return nil }
        let totalRows = batch * length * heads
        let (useFast, useSG1) = launchLock.withLock {
            (fastSelected[projected.dtype] == true, narrowSG1Selected[projected.dtype] == true)
        }
        let activeFast = dimensions == 128 && rotaryDim % 8 == 0 && fastEnabledByEnvironment && useFast
        let sgPerTG = activeFast && !(useSG1 && totalRows <= 32) && totalRows % 4 == 0 ? 4 : 1
        let epsArray = Qwen4ExpRMSNormKernel.cachedScalar(eps)
        let launch = cachedLaunch(
            for: LaunchKey(
                fast: activeFast, dtype: projected.dtype, batch: batch, length: length,
                dimensions: dimensions, heads: heads, rotaryDim: rotaryDim, sgPerTG: sgPerTG)
        ) {
            let chosen = activeFast ? fastKernel : kernel
            return chosen.prepare(
                template: [
                    ("T", projected.dtype), ("D", dimensions), ("H", heads),
                    ("ROT", rotaryDim),
                ],
                grid: (32, sgPerTG, totalRows / sgPerTG),
                threadGroup: (32, sgPerTG, 1),
                outputShapes: [[batch, length, heads, dimensions]], outputDTypes: [projected.dtype])
        }
        return launch([projected, weight, epsArray, positions, invFreq])[0]
    }

    private static let fastKernel = MLXFast.metalKernel(
        name: "qwen4_index_query_norm_rope_fast",
        inputNames: ["x", "w", "eps", "pos", "inv_freq"],
        outputNames: ["y"],
        source: """
            constexpr int N_READS = 4;
            constexpr int HALF = ROT / 2;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint nsg = threads_per_threadgroup.y;
            const uint row = threadgroup_position_in_grid.z * nsg + sg;
            const uint L = uint(x_shape[1]);
            const uint h = row % uint(H);
            const uint bl = row / uint(H);
            const uint l = bl % uint(L);
            const uint b = bl / uint(L);
            const int64_t base = b * x_strides[0] + l * x_strides[1] + h * x_strides[2];
            const int64_t step = x_strides[3];
            float values[N_READS];
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const device T* xp = x + base + int64_t(lane) * N_READS;
              if (step == 1 && (reinterpret_cast<ulong>(xp) & 7ul) == 0ul) {
                const uint2 v2 = *((const device uint2*)xp);
                const ushort2 u0 = as_type<ushort2>(v2.x);
                const ushort2 u1 = as_type<ushort2>(v2.y);
                values[0] = static_cast<float>(as_type<T>(u0.x));
                values[1] = static_cast<float>(as_type<T>(u0.y));
                values[2] = static_cast<float>(as_type<T>(u1.x));
                values[3] = static_cast<float>(as_type<T>(u1.y));
              } else {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = int(lane) * N_READS + i;
                  values[i] = static_cast<float>(x[base + idx * step]);
                }
              }
              for (int i = 0; i < N_READS; ++i) {
                const float squared = values[i] * values[i];
                total = squared + total;
              }
              total = 0.0f + total;
            }
            total = simd_sum(total);
            T norm_reg[N_READS];
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = total * (1.0f / float(D));
              const float shifted = mean + eps[0];
              const float inv = metal::precise::rsqrt(shifted);
              for (int i = 0; i < N_READS; ++i) {
                const int idx = int(lane) * N_READS + i;
                const float n = values[i] * inv;
                const float scale = 1.0f + static_cast<float>(w[idx * w_strides[0]]);
                norm_reg[i] = static_cast<T>(n * scale);
              }
            }
            const uint prow = pos_shape[0] == 1 ? 0 : b;
            const float p = static_cast<float>(pos[prow * pos_strides[0] + l * pos_strides[1]]);
            const ushort xor_mask = ushort(HALF / N_READS);
            T out_reg[N_READS];
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int i = 0; i < N_READS; ++i) {
                const int d = int(lane) * N_READS + i;
                const T value = norm_reg[i];
                const ushort pbits = simd_shuffle_xor(as_type<ushort>(value), xor_mask);
                if (d < ROT) {
                  const int f = d < HALF ? d : d - HALF;
                  const float angle = p * inv_freq[f * inv_freq_strides[0]];
                  const T c = static_cast<T>(metal::precise::cos(angle));
                  const T s = static_cast<T>(metal::precise::sin(angle));
                  const T partner_raw = as_type<T>(pbits);
                  const T partner = d < HALF ? static_cast<T>(-partner_raw) : partner_raw;
                  const T first = value * c;
                  const T second = partner * s;
                  out_reg[i] = first + second;
                } else {
                  out_reg[i] = value;
                }
              }
            }
            const ushort2 o0(as_type<ushort>(out_reg[0]), as_type<ushort>(out_reg[1]));
            const ushort2 o1(as_type<ushort>(out_reg[2]), as_type<ushort>(out_reg[3]));
            *((device uint2*)(y + size_t(row) * D + lane * N_READS)) =
                uint2(as_type<uint>(o0), as_type<uint>(o1));
            """,
        ensureRowContiguous: false)

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_index_query_norm_rope",
        inputNames: ["x", "w", "eps", "pos", "inv_freq"],
        outputNames: ["y"],
        source: source,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: false)

    static let source = """
        constexpr int N_READS = 4;
        constexpr int BLOCKS = D / (32 * N_READS);
        constexpr int HALF = ROT / 2;
        const uint lane = thread_index_in_simdgroup;
        // The window length at run time (a template would compile a
        // kernel per distinct length).
        const uint L = uint(x_shape[1]);
        const uint row = threadgroup_position_in_grid.z;
        const uint h = row % uint(H);
        const uint bl = row / uint(H);
        const uint l = bl % uint(L);
        const uint b = bl / uint(L);
        const int64_t base = b * x_strides[0] + l * x_strides[1] + h * x_strides[2];
        const int64_t step = x_strides[3];
        alignas(16) threadgroup T normed[D];
        float values[BLOCKS * N_READS];
        float total = 0.0f;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          for (int blk = 0; blk < BLOCKS; ++blk) {
            for (int i = 0; i < N_READS; ++i) {
              const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
              const float v = static_cast<float>(x[base + idx * step]);
              values[blk * N_READS + i] = v;
              const float squared = v * v;
              total = squared + total;
            }
          }
          total = 0.0f + total;
        }
        total = simd_sum(total);
        float inv;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          const float mean = total * (1.0f / float(D));
          const float shifted = mean + eps[0];
          inv = metal::precise::rsqrt(shifted);
          for (int blk = 0; blk < BLOCKS; ++blk) {
            for (int i = 0; i < N_READS; ++i) {
              const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
              const float n = values[blk * N_READS + i] * inv;
              const float scale = 1.0f + static_cast<float>(w[idx * w_strides[0]]);
              normed[idx] = static_cast<T>(n * scale);
            }
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint prow = pos_shape[0] == 1 ? 0 : b;
        const float p = static_cast<float>(pos[prow * pos_strides[0] + l * pos_strides[1]]);
        device T* out = y + size_t(row) * D;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          for (int blk = 0; blk < BLOCKS; ++blk) {
            for (int i = 0; i < N_READS; ++i) {
              const int d = blk * 32 * N_READS + int(lane) * N_READS + i;
              const T value = normed[d];
              if (d < ROT) {
                const int f = d < HALF ? d : d - HALF;
                const float angle = p * inv_freq[f * inv_freq_strides[0]];
                const T c = static_cast<T>(metal::precise::cos(angle));
                const T s = static_cast<T>(metal::precise::sin(angle));
                const T partner = d < HALF ? static_cast<T>(-normed[d + HALF]) : normed[d - HALF];
                const T first = value * c;
                const T second = partner * s;
                out[d] = first + second;
              } else {
                out[d] = value;
              }
            }
          }
        }
        threadgroup_clear(lane, 32u, normed);
        """
}

/// The QSA attention's query and key prework for text positions in ONE
/// launch: `q_norm` / `k_norm` (`Qwen4ExpRMSNorm`, `Qwen4ExpRMSNormKernel`'s
/// arithmetic, rounded to the activation dtype) and MLX's fast RoPE
/// (`MLXNN.RoPE`, non-traditional, scale 1, array offsets) on the first
/// `ROT` values of every head. The rope keeps `rope_single` / `rope`'s
/// arithmetic: `inv_freq = exp2(-(i / (ROT / 2)) * log2(base))`, angle
/// `float(offset + l) * inv_freq`, `fast::cos` / `fast::sin`, and
/// `x1 * cos - x2 * sin`, `x1 * sin + x2 * cos` in FP32 written as the stock
/// source writes them, each cast once. Values past `ROT`
/// pass through as the stock copy does. Two norms (one launch each), two
/// copies, two ropes and the offset snapshot become one launch. Writes the
/// `[B, H, L, D]` layouts the attention reads. Diagnostic only:
/// `DARKBLOOM_QWEN4_QSA_QK_KERNEL=0`.
enum Qwen4ExpQSAQKKernel {
    static let enabledByEnvironment =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_QK_KERNEL"] != "0"
    static let pairEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_QK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    static let pairLeadEnabled: Bool = {
        guard pairEnabled else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_QK_LEAD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    nonisolated(unsafe) static var pairVerified = false
    @TaskLocal static var pairOverride: Bool?
    static var pairActive: Bool { pairOverride ?? (pairEnabled && pairVerified) }
    static let prefillWideEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_QK_PREFILL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    static let prefillMaxRows = 16 * 1024
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }
    /// Tests only: the rotation as the stock source writes it (2, the
    /// default: the compiler contracts it as it does the library), with
    /// explicit `fma` (1) or with contraction off (0).
    @TaskLocal static var contractOverride: Int?

    private struct LaunchKey: Hashable {
        let dtype: DType
        let batch: Int
        let length: Int
        let dimensions: Int
        let queryHeads: Int
        let keyHeads: Int
        let rotaryDim: Int
        let contract: Int
        let lanes: Bool
        let fastQG: Int
    }

    private static let launchCacheLimit = 128
    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func cachedLaunch(
        for key: LaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchLock.withLock {
            if let cached = launchCache[key] { return cached }
            let launch = build()
            if launchCache.count < launchCacheLimit {
                launchCache[key] = launch
            }
            return launch
        }
    }

    /// `q [B, L, HQ, D]`, `k [B, L, HK, D]` (projection views), `offsets
    /// [B]` or `[1]` integer rope offsets; nil where not covered.
    static func apply(
        q: MLXArray, k: MLXArray, qWeight: MLXArray, kWeight: MLXArray, eps: Float,
        offsets: MLXArray, rotaryDim: Int, base: Float
    ) -> (queries: MLXArray, keys: MLXArray)? {
        guard isEnabled, Qwen4ExpRMSNormKernel.isEnabled,
            Device.defaultDevice().deviceType == .gpu, q.ndim == 4, k.ndim == 4,
            q.dtype == .bfloat16 || q.dtype == .float16, k.dtype == q.dtype
        else { return nil }
        let batch = q.dim(0)
        let length = q.dim(1)
        let dimensions = q.dim(3)
        let queryHeads = q.dim(2)
        let keyHeads = k.dim(2)
        let rowCap = prefillWideEnabled ? prefillMaxRows : Qwen4ExpRMSNormKernel.maxRows
        guard [128, 256].contains(dimensions), k.dim(0) == batch, k.dim(1) == length,
            k.dim(3) == dimensions,
            qWeight.ndim == 1, qWeight.dim(0) == dimensions,
            kWeight.ndim == 1, kWeight.dim(0) == dimensions, offsets.ndim == 1,
            offsets.dim(0) == 1 || offsets.dim(0) == batch,
            [.int32, .int64, .uint32].contains(offsets.dtype),
            rotaryDim % 2 == 0, rotaryDim >= 2, rotaryDim <= dimensions,
            (rotaryDim / 2) & (rotaryDim / 2 - 1) == 0,
            batch * length * (queryHeads + keyHeads) <= rowCap
        else { return nil }
        let contract = contractOverride ?? 2, lanes = Qwen4ExpQSAQKLanes.active
        let fastQG = Qwen4ExpQSAQKLanes.selectedFastQG(length: length, pair: false, dimensions: dimensions, queryHeads: queryHeads, keyHeads: keyHeads, rotaryDim: rotaryDim, dtype: q.dtype)
        let epsArray = Qwen4ExpRMSNormKernel.cachedScalar(eps), logBaseArray = Qwen4ExpRMSNormKernel.cachedScalar(log2(base))
        let launch = cachedLaunch(for: LaunchKey(dtype: q.dtype, batch: batch, length: length, dimensions: dimensions, queryHeads: queryHeads, keyHeads: keyHeads, rotaryDim: rotaryDim, contract: contract, lanes: lanes, fastQG: fastQG)) {
            let sh = [[batch, queryHeads, length, dimensions], [batch, keyHeads, length, dimensions]]
            let base: [(String, any KernelTemplateArg)] = [("T", q.dtype), ("D", dimensions), ("HQ", queryHeads), ("HK", keyHeads), ("ROT", rotaryDim), ("CONTRACT", contract)]
            if fastQG > 0 {
                return Qwen4ExpQSAQKLanes.fastGrpKernel.prepare(template: base + [("PAIR_OUT", false), ("QG", fastQG)], grid: (32, 1, Qwen4ExpQSAQKLanes.fastGridZ(batch: batch, length: length, queryHeads: queryHeads, keyHeads: keyHeads, qg: fastQG)), threadGroup: (32, 1, 1), outputShapes: sh, outputDTypes: [q.dtype, q.dtype])
            }
            return (lanes ? Qwen4ExpQSAQKLanes.kernel : kernel).prepare(template: base, grid: (32, 1, batch * length * (queryHeads + keyHeads)), threadGroup: (32, 1, 1), outputShapes: sh, outputDTypes: [q.dtype, q.dtype])
        }
        let outputs = launch([q, k, qWeight, kWeight, epsArray, offsets, logBaseArray])
        guard outputs.count == 2 else { return nil }
        return (outputs[0], outputs[1])
    }

    private static let pairLaunchLock = NSLock()
    nonisolated(unsafe) private static var pairLaunchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func cachedPairLaunch(
        for key: LaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        pairLaunchLock.withLock {
            if let cached = pairLaunchCache[key] { return cached }
            let launch = build()
            if pairLaunchCache.count < 32 {
                pairLaunchCache[key] = launch
            }
            return launch
        }
    }

    /// Single 8-row Q/K norm + RoPE launch for two adjacent 4-token windows:
    /// rows `0..<4` rotate at `offsets`, rows `4..<8` at `offsets + 4`, written
    /// into two contiguous `[1, H, 4, D]` slices of `[2, H, 4, D]`. Completely
    /// isolated from single-window `launchCache` and `kernel`.
    static func applyPair(
        q: MLXArray, k: MLXArray, qWeight: MLXArray, kWeight: MLXArray, eps: Float,
        offsets: MLXArray, rotaryDim: Int, base: Float
    ) -> (first: (queries: MLXArray, keys: MLXArray), second: (queries: MLXArray, keys: MLXArray))? {
        guard pairActive, isEnabled, Qwen4ExpRMSNormKernel.isEnabled,
            Device.defaultDevice().deviceType == .gpu, q.ndim == 4, k.ndim == 4,
            q.dim(0) == 1, q.dim(1) == 8, k.dim(0) == 1, k.dim(1) == 8,
            q.dtype == .bfloat16 || q.dtype == .float16, k.dtype == q.dtype
        else { return nil }
        let dimensions = q.dim(3)
        let queryHeads = q.dim(2)
        let keyHeads = k.dim(2)
        let rowCap = prefillWideEnabled ? prefillMaxRows : Qwen4ExpRMSNormKernel.maxRows
        guard [128, 256].contains(dimensions), k.dim(3) == dimensions,
            qWeight.ndim == 1, qWeight.dim(0) == dimensions,
            kWeight.ndim == 1, kWeight.dim(0) == dimensions,
            offsets.ndim == 1, offsets.dim(0) == 1,
            [.int32, .int64, .uint32].contains(offsets.dtype),
            rotaryDim % 2 == 0, rotaryDim >= 2, rotaryDim <= dimensions,
            (rotaryDim / 2) & (rotaryDim / 2 - 1) == 0,
            8 * (queryHeads + keyHeads) <= rowCap
        else { return nil }
        let contract = contractOverride ?? 2, lanes = Qwen4ExpQSAQKLanes.active
        let fastQG = Qwen4ExpQSAQKLanes.selectedFastQG(length: 8, pair: true, dimensions: dimensions, queryHeads: queryHeads, keyHeads: keyHeads, rotaryDim: rotaryDim, dtype: q.dtype)
        let epsArray = Qwen4ExpRMSNormKernel.cachedScalar(eps), logBaseArray = Qwen4ExpRMSNormKernel.cachedScalar(log2(base))
        let launch = cachedPairLaunch(for: LaunchKey(dtype: q.dtype, batch: 1, length: 8, dimensions: dimensions, queryHeads: queryHeads, keyHeads: keyHeads, rotaryDim: rotaryDim, contract: contract, lanes: lanes, fastQG: fastQG)) {
            let sh = [[2, queryHeads, 4, dimensions], [2, keyHeads, 4, dimensions]]
            let base: [(String, any KernelTemplateArg)] = [("T", q.dtype), ("D", dimensions), ("HQ", queryHeads), ("HK", keyHeads), ("ROT", rotaryDim), ("CONTRACT", contract)]
            if fastQG > 0 {
                return Qwen4ExpQSAQKLanes.fastGrpKernel.prepare(template: base + [("PAIR_OUT", true), ("QG", fastQG)], grid: (32, 1, Qwen4ExpQSAQKLanes.fastGridZ(batch: 1, length: 8, queryHeads: queryHeads, keyHeads: keyHeads, qg: fastQG)), threadGroup: (32, 1, 1), outputShapes: sh, outputDTypes: [q.dtype, q.dtype])
            }
            return (lanes ? Qwen4ExpQSAQKLanes.pairKernel : pairKernel).prepare(template: base, grid: (32, 1, 8 * (queryHeads + keyHeads)), threadGroup: (32, 1, 1), outputShapes: sh, outputDTypes: [q.dtype, q.dtype])
        }
        let outputs = launch([q, k, qWeight, kWeight, epsArray, offsets, logBaseArray])
        guard outputs.count == 2 else { return nil }
        return (
            first: (outputs[0][0 ..< 1], outputs[1][0 ..< 1]),
            second: (outputs[0][1 ..< 2], outputs[1][1 ..< 2])
        )
    }

    static func preCheckPair(_ layer: Qwen4ExpAttention?) {
        pairVerified = false
        guard pairEnabled, isEnabled, Qwen4ExpRMSNormKernel.isEnabled,
            let layer, layer.rope is RoPE,
            Device.defaultDevice().deviceType == .gpu
        else { return }
        let heads = layer.attentionHeads
        let kvHeads = layer.kvHeads
        let dimensions = layer.headDim
        let offsets = [0, 37, 1_021, 131_068]
        let scales: [Float] = [0.5, 4, 0.01]
        var raceProbes: [(q8: MLXArray, k8: MLXArray, q0: MLXArray, k0: MLXArray, q1: MLXArray, k1: MLXArray, off0: MLXArray, off1: MLXArray)] = []
        let ok = (try? withError { error -> Bool in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for (oi, offset) in offsets.enumerated() {
                let off0 = MLXArray([Int32(offset)])
                let off1 = MLXArray([Int32(offset + 4)])
                for (si, scale) in scales.enumerated() {
                    let seed = UInt64(0x514b_8000 + oi * 8 + si)
                    let qWide = (MLXRandom.normal(
                        [1, 8, heads, 2 * dimensions], key: MLXRandom.key(seed)) * scale)
                        .asType(layer.qNorm.weight.dtype)
                    let q8 = qWide.split(parts: 2, axis: -1)[0]
                    let k8 = (MLXRandom.normal(
                        [1, 8, kvHeads, dimensions], key: MLXRandom.key(seed + 1)) * scale)
                        .asType(q8.dtype)
                    let q0 = q8[0..., 0 ..< 4, 0..., 0...]
                    let k0 = k8[0..., 0 ..< 4, 0..., 0...]
                    let q1 = q8[0..., 4 ..< 8, 0..., 0...]
                    let k1 = k8[0..., 4 ..< 8, 0..., 0...]
                    try error.check()
                    guard let sep0 = apply(
                        q: q0, k: k0, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                        eps: layer.qNorm.eps, offsets: off0, rotaryDim: layer.ropeDims,
                        base: layer.ropeBase),
                        let sep1 = apply(
                            q: q1, k: k1, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                            eps: layer.qNorm.eps, offsets: off1, rotaryDim: layer.ropeDims,
                            base: layer.ropeBase),
                        let pair = $pairOverride.withValue(true, operation: {
                            applyPair(
                                q: q8, k: k8, qWeight: layer.qNorm.weight,
                                kWeight: layer.kNorm.weight, eps: layer.qNorm.eps, offsets: off0,
                                rotaryDim: layer.ropeDims, base: layer.ropeBase)
                        })
                    else { return false }
                    try error.check()
                    let got = [pair.first.queries, pair.first.keys, pair.second.queries, pair.second.keys]
                    let want = [sep0.queries, sep0.keys, sep1.queries, sep1.keys]
                    let checks = zip(got, want).map { a, b in
                        all(a.view(dtype: .uint16) .== b.view(dtype: .uint16))
                    }
                    try checkedEval(checks)
                    guard checks.allSatisfy({ $0.item(Bool.self) }) else { return false }
                    if si == 1 && raceProbes.count < 3 {
                        raceProbes.append((q8, k8, q0, k0, q1, k1, off0, off1))
                    }
                }
            }
            guard raceProbes.count == 3 else { return false }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "qsa pair qk 8-row", outputs: 4
            ) { alternative, i in
                let p = raceProbes[i]
                if alternative {
                    guard let pair = $pairOverride.withValue(true, operation: {
                        applyPair(
                            q: p.q8, k: p.k8, qWeight: layer.qNorm.weight,
                            kWeight: layer.kNorm.weight, eps: layer.qNorm.eps, offsets: p.off0,
                            rotaryDim: layer.ropeDims, base: layer.ropeBase)
                    }) else { return [] }
                    try error.check()
                    return [pair.first.queries, pair.first.keys, pair.second.queries, pair.second.keys]
                }
                guard let s0 = apply(
                    q: p.q0, k: p.k0, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                    eps: layer.qNorm.eps, offsets: p.off0, rotaryDim: layer.ropeDims,
                    base: layer.ropeBase),
                    let s1 = apply(
                        q: p.q1, k: p.k1, qWeight: layer.qNorm.weight, kWeight: layer.kNorm.weight,
                        eps: layer.qNorm.eps, offsets: p.off1, rotaryDim: layer.ropeDims,
                        base: layer.ropeBase)
                else { return [] }
                try error.check()
                return [s0.queries, s0.keys, s1.queries, s1.keys]
            }
            try error.check()
            return faster
        }) ?? false
        pairVerified = ok
        FileHandle.standardError.write(
            Data("[qwen4-pair-qk] load-time self-check: \(ok ? "bit-exact, faster, used" : "kept 4-row")\n".utf8))
    }

    private static let pairKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qk_norm_rope_pair",
        inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base"],
        outputNames: ["yq", "yk"],
        source: """
            constexpr int N_READS = 4;
            constexpr int BLOCKS = D / (32 * N_READS);
            constexpr int HALF = ROT / 2;
            const uint lane = thread_index_in_simdgroup;
            const uint L = uint(xq_shape[1]);
            uint row = threadgroup_position_in_grid.z;
            const uint total_q = uint(xq_shape[0]) * uint(HQ) * uint(L);
            const bool is_q = row < total_q;
            if (!is_q) { row -= total_q; }
            const uint heads = is_q ? uint(HQ) : uint(HK);
            const uint l = row % uint(L);
            const uint h = (row / uint(L)) % heads;
            const uint b = row / (uint(L) * heads);
            const int64_t base = is_q
                ? b * xq_strides[0] + l * xq_strides[1] + h * xq_strides[2]
                : b * xk_strides[0] + l * xk_strides[1] + h * xk_strides[2];
            const int64_t step = is_q ? xq_strides[3] : xk_strides[3];
            const device T* xr = (is_q ? xq : xk) + base;
            alignas(16) threadgroup T normed[D];
            float values[BLOCKS * N_READS];
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const float v = static_cast<float>(xr[idx * step]);
                  values[blk * N_READS + i] = v;
                  const float squared = v * v;
                  total = squared + total;
                }
              }
              total = 0.0f + total;
            }
            total = simd_sum(total);
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = total * (1.0f / float(D));
              const float shifted = mean + eps[0];
              const float inv = metal::precise::rsqrt(shifted);
              for (int blk = 0; blk < BLOCKS; ++blk) {
                for (int i = 0; i < N_READS; ++i) {
                  const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
                  const float n = values[blk * N_READS + i] * inv;
                  const float wv = static_cast<float>(is_q ? wq[idx * wq_strides[0]] : wk[idx * wk_strides[0]]);
                  const float scale = 1.0f + wv;
                  normed[idx] = static_cast<T>(n * scale);
                }
              }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint orow = (l >> 2) * heads * 4u + h * 4u + (l & 3u);
            device T* out = (is_q ? yq : yk) + size_t(orow) * D;
            const int offset = int(offs[(offs_shape[0] == 1 ? 0 : b) * offs_strides[0]]);
            const float pos_l = static_cast<float>(int(l) + offset);
            for (int blk = 0; blk < BLOCKS; ++blk) {
              for (int i = 0; i < N_READS; ++i) {
                const int d = blk * 32 * N_READS + int(lane) * N_READS + i;
                if (d >= ROT) {
                  out[d] = normed[d];
                } else if (d < HALF) {
                  float dd = static_cast<float>(d) / static_cast<float>(HALF);
                  float inv_freq = metal::precise::exp2(-dd * log_base[0]);
                  float L_ = 1.0f * pos_l;
                  float theta = L_ * inv_freq;
                  float costheta = metal::fast::cos(theta);
                  float sintheta = metal::fast::sin(theta);
                  float x1 = static_cast<float>(normed[d]);
                  float x2 = static_cast<float>(normed[d + HALF]);
                  float rx1;
                  float rx2;
                  if (CONTRACT == 1) {
                    rx1 = metal::fma(x1, costheta, -(x2 * sintheta));
                    rx2 = metal::fma(x1, sintheta, x2 * costheta);
                  } else if (CONTRACT == 0) {
                    #pragma clang fp contract(off)
                    rx1 = x1 * costheta - x2 * sintheta;
                    rx2 = x1 * sintheta + x2 * costheta;
                  } else {
                    rx1 = x1 * costheta - x2 * sintheta;
                    rx2 = x1 * sintheta + x2 * costheta;
                  }
                  out[d] = static_cast<T>(rx1);
                  out[d + HALF] = static_cast<T>(rx2);
                }
              }
            }
            \(KernelScratch.clear("normed"))
            """,
        ensureRowContiguous: false)

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_qk_norm_rope",
        inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base"],
        outputNames: ["yq", "yk"],
        source: source,
        header: ThreadgroupScratch.metalSource,
        ensureRowContiguous: false)

    static let source = """
        constexpr int N_READS = 4;
        constexpr int BLOCKS = D / (32 * N_READS);
        constexpr int HALF = ROT / 2;
        const uint lane = thread_index_in_simdgroup;
        // The window length at run time (a template would compile a
        // kernel per distinct length).
        const uint L = uint(xq_shape[1]);
        uint row = threadgroup_position_in_grid.z;
        const uint total_q = uint(xq_shape[0]) * uint(HQ) * uint(L);
        const bool is_q = row < total_q;
        if (!is_q) { row -= total_q; }
        const uint heads = is_q ? uint(HQ) : uint(HK);
        const uint l = row % uint(L);
        const uint h = (row / uint(L)) % heads;
        const uint b = row / (uint(L) * heads);
        const int64_t base = is_q
            ? b * xq_strides[0] + l * xq_strides[1] + h * xq_strides[2]
            : b * xk_strides[0] + l * xk_strides[1] + h * xk_strides[2];
        const int64_t step = is_q ? xq_strides[3] : xk_strides[3];
        alignas(16) threadgroup T normed[D];
        float values[BLOCKS * N_READS];
        float total = 0.0f;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          for (int blk = 0; blk < BLOCKS; ++blk) {
            for (int i = 0; i < N_READS; ++i) {
              const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
              const float v = static_cast<float>(is_q ? xq[base + idx * step] : xk[base + idx * step]);
              values[blk * N_READS + i] = v;
              const float squared = v * v;
              total = squared + total;
            }
          }
          total = 0.0f + total;
        }
        total = simd_sum(total);
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          const float mean = total * (1.0f / float(D));
          const float shifted = mean + eps[0];
          const float inv = metal::precise::rsqrt(shifted);
          for (int blk = 0; blk < BLOCKS; ++blk) {
            for (int i = 0; i < N_READS; ++i) {
              const int idx = blk * 32 * N_READS + int(lane) * N_READS + i;
              const float n = values[blk * N_READS + i] * inv;
              const float wv = static_cast<float>(is_q ? wq[idx * wq_strides[0]] : wk[idx * wk_strides[0]]);
              const float scale = 1.0f + wv;
              normed[idx] = static_cast<T>(n * scale);
            }
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint orow = b * heads * uint(L) + h * uint(L) + l;
        device T* out = (is_q ? yq : yk) + size_t(orow) * D;
        const int offset = int(offs[(offs_shape[0] == 1 ? 0 : b) * offs_strides[0]]);
        const float pos_l = static_cast<float>(int(l) + offset);
        for (int blk = 0; blk < BLOCKS; ++blk) {
          for (int i = 0; i < N_READS; ++i) {
            const int d = blk * 32 * N_READS + int(lane) * N_READS + i;
            if (d >= ROT) {
              out[d] = normed[d];
            } else if (d < HALF) {
              // rope_single_impl / rope_impl, verbatim.
              float dd = static_cast<float>(d) / static_cast<float>(HALF);
              float inv_freq = metal::precise::exp2(-dd * log_base[0]);
              float L_ = 1.0f * pos_l;
              float theta = L_ * inv_freq;
              float costheta = metal::fast::cos(theta);
              float sintheta = metal::fast::sin(theta);
              float x1 = static_cast<float>(normed[d]);
              float x2 = static_cast<float>(normed[d + HALF]);
              float rx1;
              float rx2;
              if (CONTRACT == 1) {
                rx1 = metal::fma(x1, costheta, -(x2 * sintheta));
                rx2 = metal::fma(x1, sintheta, x2 * costheta);
              } else if (CONTRACT == 0) {
                #pragma clang fp contract(off)
                rx1 = x1 * costheta - x2 * sintheta;
                rx2 = x1 * sintheta + x2 * costheta;
              } else {
                rx1 = x1 * costheta - x2 * sintheta;
                rx2 = x1 * sintheta + x2 * costheta;
              }
              out[d] = static_cast<T>(rx1);
              out[d + HALF] = static_cast<T>(rx2);
            }
          }
        }
        threadgroup_clear(lane, 32u, normed);
        """
}
