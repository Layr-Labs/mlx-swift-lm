// Inkling 2 prefill products on the M5 neural accelerators: barrier-free ping-pong NAX GEMM.
import Foundation
import MLX

/// Shared production kill switches and hardware gates for the Inkling 2 prefill stack.
enum Inkling2PrefillSwitches {
    static let naxPrefillKey = "DARKBLOOM_INKLING2_NAX_PREFILL"
    static let stageFusionKey = "DARKBLOOM_INKLING2_STAGE_FUSION"
    static let exactRouterKey = "DARKBLOOM_INKLING2_EXACT_ROUTER"
    static let regNaxKey = "DARKBLOOM_INKLING2_MOE_PREFILL_REGNAX"
    static let prefillCommandBufferOperationsKey = "DARKBLOOM_INKLING2_PREFILL_CB_OPS"

    /// Maximum threadgroup memory permitted on default-on M1–M4 (non-NAX) fallback kernels.
    static let nonNAXThreadgroupLimit = 24_576

    static func envFlag(
        _ name: String,
        default fallback: Bool = true,
        environment: [String: String] = Inkling2Env.current
    ) -> Bool {
        Inkling2Env.bool(name, default: fallback, environment: environment)
    }

    static func envInt(
        _ name: String,
        environment: [String: String] = Inkling2Env.current
    ) -> Int? {
        Inkling2Env.int(name, environment: environment)
    }

    static func envInt(
        _ name: String,
        default fallback: Int,
        environment: [String: String] = Inkling2Env.current
    ) -> Int {
        Inkling2Env.int(name, default: fallback, environment: environment)
    }

    /// Single definition of `DARKBLOOM_INKLING2_PREFILL_CB_OPS`: unset or `<= 0`
    /// keeps MLX's default command-buffer limits (`nil` -> `(0, 0)`); positive `v`
    /// sets `(operations: v, megabytes: 1 << 20)`.
    static func parsePrefillCommandBufferOperations(
        environment: [String: String] = Inkling2Env.current
    ) -> Int? {
        guard let v = Inkling2Env.int(prefillCommandBufferOperationsKey, environment: environment),
            v > 0
        else { return nil }
        return v
    }

    static let prefillCommandBufferOperations: Int? = parsePrefillCommandBufferOperations()

    static var prefillCommandBufferLimits: GPU.CommandBufferLimits? {
        prefillCommandBufferOperations.map {
            GPU.CommandBufferLimits(operations: $0, megabytes: 1 << 20)
        }
    }

    static func withPrefillCommandBufferLimits<T>(_ body: () -> T) -> T {
        if let limits = prefillCommandBufferLimits {
            return GPU.withCommandBufferLimits(limits, body)
        }
        return GPU.withCommandBufferLimits(
            GPU.CommandBufferLimits(operations: 0, megabytes: 0), body)
    }

    /// Test hook overriding `isNAXAvailable` for deterministic non-NAX unit testing on any host.
    @TaskLocal static var isNAXAvailableOverride: Bool? = nil

    /// True iff the GPU exposes Metal 4 neural accelerators (Apple Silicon M5 / G17+).
    static var isNAXAvailable: Bool {
        isNAXAvailableOverride ?? Inkling2PagedAttention.neuralAcceleratorsAvailable
    }

    /// Master kill switch (`DARKBLOOM_INKLING2_NAX_PREFILL=0`) disabling all Metal 4 NAX
    /// prefill kernels (`Inkling2MoEPrefill`, `Inkling2PrefillGEMM`, certified NAX router).
    static let naxPrefillEnabled: Bool = envFlag(naxPrefillKey)
    @TaskLocal static var naxPrefillOverride: Bool? = nil
    static var naxPrefillActive: Bool {
        (naxPrefillOverride ?? naxPrefillEnabled) && isNAXAvailable
    }

    /// Kill switch (`DARKBLOOM_INKLING2_EXACT_ROUTER=0`) disabling `Inkling2ExactFP32.routePrefill`
    /// (both certified NAX screening and tiled FP32 prefill routing) in favor of the base router graph.
    static let exactRouterEnabled: Bool = envFlag(exactRouterKey)
    @TaskLocal static var exactRouterOverride: Bool? = nil
    static var exactRouterActive: Bool { exactRouterOverride ?? exactRouterEnabled }
}

/// Prefill `x @ w.T` (BF16/F16, FP32 acc) on M5 NAX: chunk-invariant `matmul` and
/// deterministic 0-ULP `fastMatmul` (`pp_32x128_1x4` default: 4 SGs, 0 B spill, 0 TG barriers).
enum Inkling2PrefillGEMM {
    private static func envFlag(_ name: String, default fallback: Bool = true) -> Bool {
        Inkling2PrefillSwitches.envFlag(name, default: fallback)
    }

    static var isNAXAvailable: Bool { Inkling2PrefillSwitches.isNAXAvailable }
    static let enabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GEMM")
    static let fastEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_FAST_GEMM")
    static let alignNPadEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_GEMM_ALIGN_N")
    static let kvSplitEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PREFILL_KVSPLIT")
    static let gate3DownEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_GATE3DOWN")
    /// `DARKBLOOM_INKLING2_PRE_CTRL3_SHARED=0|1`: split shared `rh` plane + `qFast` 3-gate down GEMM
    /// on sliding controlled visits (`-94.4 MB` BF16 stores + L2-shared `rh` reads, `0-ULP` exact, default `1`).
    static let gate3SharedEnabled: Bool = envFlag(
        "DARKBLOOM_INKLING2_PRE_CTRL3_SHARED", default: true)
    /// `DARKBLOOM_INKLING2_PF_GEMM_ALL64=0|1`: use `pp_64x64_2x2` across all dense prefill GEMMs
    /// (`oProj` + QKV, 0-ULP verified on warmup, default `1`).
    static let all64Enabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_GEMM_ALL64", default: true)
    /// `DARKBLOOM_INKLING2_PF_DENSE_TILE=0|1`: `pp_32x64_1x2` for the O-proj (`N 2304, K 3072`); same kernel, same K order.
    static let denseTileEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_DENSE_TILE", default: true)
    /// `DARKBLOOM_INKLING2_PF_REFILL=0` disables K16 refill GEMM specialization (`N=1088, K=2304`, 0-ULP).
    private static let refillEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_REFILL", default: true)
    /// `DARKBLOOM_INKLING2_PF_GROUPED_QKV=0` disables single-launch grouped Q/K/V GEMM on
    /// sliding controller-bearing attention visits (`6592/1024/1024 x 2304`, 0-ULP).
    private static let groupedCtrlQkvEnabled: Bool = envFlag(
        "DARKBLOOM_INKLING2_PF_GROUPED_QKV", default: true)
    /// for single-gate MLP controller down (`[M, 4608] @ [4608, 64]`, boot-checked 0-ULP, default `1`).
    static let gate1DownEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_MLP_GATE1", default: true)
    /// `DARKBLOOM_INKLING2_PF_SPLIT2_REG=0|1`: zero-TG-SRAM, zero-barrier `32x64` `64t` in-register split-K (`PSZ+REM`, 0-ULP, default `1`).
    static let split2RegEnabled: Bool = envFlag("DARKBLOOM_INKLING2_PF_SPLIT2_REG", default: true)
    /// `DARKBLOOM_INKLING2_W14_GEMM_ALT=0` restores the original timed alternates list: otherwise the
    /// same-loop `pp` tile shapes (identical per-SIMD-group K order) also compete, bitwise-checked first.
    static let w14GemmAltEnabled: Bool = envFlag("DARKBLOOM_INKLING2_W14_GEMM_ALT", default: true)
    /// `DARKBLOOM_INKLING2_W14_GROUPED_ALT=0` keeps the grouped Q/K/V launch on its `pp64x64` loop:
    /// otherwise paired (one activation fragment, two panels) and compact K16 grouped loops are
    /// bitwise-checked against it on synthetic input and timed once per shape on G17s.
    static let w14GroupedAltEnabled: Bool = envFlag(
        "DARKBLOOM_INKLING2_W14_GROUPED_ALT", default: true)
    /// N-padding alignment step for `Inkling2Attention.concatPadded`: `64` when M5 NAX `pp_64x64_2x2`
    /// is active (`DARKBLOOM_INKLING2_PF_ALIGN64=0` keeps `128`), saving 64 wasted zero-padded rows on QKV projections.
    private static let align64Enabled: Bool = envFlag(
        "DARKBLOOM_INKLING2_PF_ALIGN64", default: true)
    static var alignNPadStep: Int {
        (fastActive && all64Enabled && !envFastConfig.forced && align64Enabled) ? 64 : 128
    }
    private static var kvSplitActive: Bool { kvSplitEnabled }
    private static let logEnabled: Bool = envFlag(
        "DARKBLOOM_INKLING2_PREFILL_FAST_GEMM_LOG", default: false)
    @TaskLocal static var override: Bool? = nil
    static var active: Bool { (override ?? enabled) && Inkling2PrefillSwitches.naxPrefillActive }
    static var fastActive: Bool { fastEnabled && active }

    static let rowFragments = 2, columnPairs = 1, rowGroups = 2, columnGroups = 4
    static var tileRows: Int { 16 * rowFragments * rowGroups }
    static var tileColumns: Int { 32 * columnPairs * columnGroups }
    static var threads: Int { 32 * rowGroups * columnGroups }

    static func covers(_ x: MLXArray, transposedWeight w: MLXArray) -> Bool {
        guard active, x.ndim >= 1, w.ndim == 2, x.dtype == w.dtype,
            x.dtype == .bfloat16 || x.dtype == .float16
        else { return false }
        let k = x.dim(-1)
        let rows = x.size / max(k, 1)
        let n = w.dim(0)
        return k == w.dim(1) && k >= 32 && k % 32 == 0 && k <= (1 << 24) && rows > 0 && n > 0
            && rows <= Int(Int32.max) / max(tileRows, max(k, n)) && n <= Int(Int32.max) / max(k, 1)
    }

    static func matmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard covers(x, transposedWeight: w),
            !(envFastConfig.forced && envFastConfig.config == nil)
        else { return nil }
        let shape = x.shape
        let k = shape.last!
        let rows = x.size / k
        let n = w.dim(0)
        return runFast(x.reshaped(rows, k), weight: w, config: envFastConfig.config ?? pp64x128)
            .reshaped(Array(shape.dropLast()) + [n])
    }

    struct FastConfig: Hashable, Sendable {
        let name: String
        let bm: Int
        let bn: Int
        let bk: Int
        let wm: Int
        let wn: Int
        let swizMax: Int
        var threads: Int { 32 * wm * wn }
    }

    private static let pp64x128 = FastConfig(
        name: "pp_64x128_2x4", bm: 64, bn: 128, bk: 32, wm: 2, wn: 4, swizMax: 2)
    private static let pp64x64 = FastConfig(
        name: "pp_64x64_2x2", bm: 64, bn: 64, bk: 32, wm: 2, wn: 2, swizMax: 3)
    private static let pp32x128 = FastConfig(
        name: "pp_32x128_1x4", bm: 32, bn: 128, bk: 32, wm: 1, wn: 4, swizMax: 3)
    private static let pp32x64 = FastConfig(
        name: "pp_32x64_1x2", bm: 32, bn: 64, bk: 32, wm: 1, wn: 2, swizMax: 3)
    private static let refillConfig = FastConfig(
        name: "refill_64x64_2x2", bm: 64, bn: 64, bk: 16, wm: 2, wn: 2, swizMax: 3)

    // Same external tile and swizzle. The alternate SIMD loop consumes K in 16-element steps.
    // Three 32-column panels share the two activation fragments.
    private static let wide96 = FastConfig(
        name: "wide_64x96", bm: 64, bn: 96, bk: 32, wm: 2, wn: 1, swizMax: 3)

    private static let paired64 = FastConfig(
        name: "paired_64x64", bm: 64, bn: 64, bk: 32, wm: 2, wn: 1, swizMax: 3)
    private static let paired32 = FastConfig(
        name: "paired_32x64", bm: 32, bn: 64, bk: 32, wm: 1, wn: 1, swizMax: 3)

    private static let compact64 = FastConfig(
        name: "compact_64x64", bm: 64, bn: 64, bk: 32, wm: 2, wn: 2, swizMax: 3)
    private static let compact32 = FastConfig(
        name: "compact_32x64", bm: 32, bn: 64, bk: 32, wm: 1, wn: 2, swizMax: 3)

    /// Proven zero-spill barrier-free ping-pong NAX configs (`pp_32x128_1x4` 4-SG default).
    static let fastCandidates: [FastConfig] = [pp32x128, pp64x64, pp64x128]

    private static let envFastConfig: (forced: Bool, config: FastConfig?) = {
        guard let raw = Inkling2Env.raw("DARKBLOOM_INKLING2_PREFILL_FAST_GEMM_CFG")
        else { return (false, nil) }
        if raw.lowercased() == "mlx" { return (true, nil) }
        if let hit = fastCandidates.first(where: { $0.name == raw }) { return (true, hit) }
        return (false, nil)
    }()

    private struct FastLaunchKey: Hashable {
        let config: FastConfig
        let m: Int
        let n: Int
        let k: Int
        let swiz: Int
        let dtype: DType
    }

    private final class FastLaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [FastLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: FastLaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let hit = cache[key] { return hit }
                if cache.count >= 4096 { cache.removeAll() }
                let built = make()
                cache[key] = built
                return built
            }
        }
    }

    private static let fastLaunches = FastLaunchCache()

    private static func runFast(_ xFlat: MLXArray, weight w: MLXArray, config: FastConfig)
        -> MLXArray
    {
        let m = xFlat.dim(0)
        let k = xFlat.dim(1)
        let n = w.dim(0)
        let tilesM = (m + config.bm - 1) / config.bm
        let tilesN = (n + config.bn - 1) / config.bn
        let swiz: Int
        if config.swizMax >= 3 && tilesM >= 8 && tilesN >= 2 {
            swiz = 3
        } else if tilesM >= 4 && tilesN >= 4 {
            swiz = 2
        } else {
            swiz = 0
        }
        let effConfig: FastConfig =
            (config == refillConfig
                && (swiz == 0 || m < 256 || m % 64 != 0 || n % 64 != 0 || k > 4096))
            ? pp64x64 : config
        let launch = fastLaunches.launch(
            FastLaunchKey(config: effConfig, m: m, n: n, k: k, swiz: swiz, dtype: xFlat.dtype)
        ) {
            let span = 1 << swiz
            let gx = (tilesN * span) * effConfig.threads
            let gy = (tilesM + span - 1) / span
            if effConfig == refillConfig {
                return refillKernel.prepare(
                    template: [("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz)],
                    grid: (gx, gy, 1), threadGroup: (effConfig.threads, 1, 1),
                    outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
            }
            let kernel =
                effConfig == wide96
                ? wideKernel
                : (effConfig == paired64 || effConfig == paired32)
                    ? pairedKernel
                    : ((effConfig == compact64 || effConfig == compact32)
                        ? compactKernel : ppFastKernel)
            return kernel.prepare(
                template: [
                    ("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz),
                    ("WM", effConfig.wm), ("WN", effConfig.wn),
                    ("ALIGN_M", m % effConfig.bm == 0), ("ALIGN_N", n % effConfig.bn == 0),
                ],
                grid: (gx, gy, 1), threadGroup: (effConfig.threads, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
        }
        return launch([xFlat, w])[0]
    }

    /// Select once per shape, using synthetic input and bitwise parity before timing.
    private final class FastResolver: @unchecked Sendable {
        struct ShapeKey: Hashable {
            let n: Int
            let k: Int
            let dtype: DType
            let aligned: Bool
        }
        /// `verified`: the parity-checked pinned config; `chosen`: the timed bit-identical winner.
        struct Resolution {
            let verified: FastConfig
            let chosen: FastConfig
        }
        private let lock = NSLock()
        private let warmupLock = NSLock()
        private var cache: [ShapeKey: Resolution?] = [:]

        func resolve(m: Int, weight w: MLXArray, dtype: DType) -> FastConfig? {
            resolution(m: m, weight: w, dtype: dtype)?.chosen
        }

        /// The pinned config before the alternate-kernel trial (the grouped Q/K/V kernel is pp64x64 math).
        func verified(m: Int, weight w: MLXArray, dtype: DType) -> FastConfig? {
            resolution(m: m, weight: w, dtype: dtype)?.verified
        }

        private func resolution(m: Int, weight w: MLXArray, dtype: DType) -> Resolution? {
            // The alternate kernel is only for complete BF16 tiles. A partial shape must
            // use its own verified fallback, even if an aligned call was warmed first.
            let aligned =
                m % 64 == 0 && w.dim(0) % 64 == 0 && dtype == .bfloat16
                && Inkling2PrefillGEMM.all64Enabled && !Inkling2PrefillGEMM.envFastConfig.forced
            let key = ShapeKey(n: w.dim(0), k: w.dim(1), dtype: dtype, aligned: aligned)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            return warmupLock.withLock {
                if let hit = lock.withLock({ cache[key] }) { return hit }
                let chosen = verifyAndWarm(m: m, weight: w, dtype: dtype, aligned: aligned)
                lock.withLock { cache[key] = chosen }
                return chosen
            }
        }

        private func verifyAndWarm(
            m: Int, weight w: MLXArray, dtype: DType, aligned: Bool
        ) -> Resolution? {
            let n = w.dim(0)
            let k = w.dim(1)
            let max512 = max(512, n)
            let rawBenchM = (k < 3 * max512) ? 512 : m
            let benchM = aligned ? rawBenchM : (rawBenchM % 64 == 0 ? rawBenchM + 1 : rawBenchM)
            let candidate: FastConfig? =
                Inkling2PrefillGEMM.envFastConfig.forced
                ? Inkling2PrefillGEMM.envFastConfig.config
                : (Inkling2PrefillGEMM.denseTileEnabled && Inkling2PrefillGEMM.all64Enabled
                    && n == 2304 && k == 3072
                    ? Inkling2PrefillGEMM.pp32x64
                    : (Inkling2PrefillGEMM.refillEnabled && Inkling2PrefillGEMM.all64Enabled
                        && n == 1088 && k == 2304 && dtype == .bfloat16
                        ? Inkling2PrefillGEMM.refillConfig
                        : (Inkling2PrefillGEMM.all64Enabled
                            ? Inkling2PrefillGEMM.pp64x64
                            : Inkling2PrefillGEMM.pp32x128)))
            guard let original = candidate, k % original.bk == 0 else { return nil }
            let cfg = original
            let xSynth = sin(
                (MLXArray(0 ..< (benchM * k)).asType(.float32) * Float(0.0017)) - Float(0.4)
            )
            .asType(dtype).reshaped(benchM, k)
            eval(xSynth, w)
            let out = Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: cfg)
            let ok: Bool
            if Inkling2PrefillGEMM.envFastConfig.forced {
                eval(out)
                ok = true
            } else {
                let maxBM = max(benchM, n)
                // Batch=2 bypasses MLX's batch_size==1 split-K heuristic so parity verifies exact linear-K NAX.
                let ref =
                    (maxBM <= 1024 && k > 2 * maxBM)
                    ? MLX.matmul(stacked([xSynth, xSynth], axis: 0), w.T)[0]
                    : MLX.matmul(xSynth, w.T)
                eval(out, ref)
                ok = (out.view(dtype: .uint16) .== ref.view(dtype: .uint16)).all().item(Bool.self)
            }
            guard ok else { return nil }
            guard aligned, n >= 96, benchM % 64 == 0,
                GPU.deviceInfo().architecture.hasSuffix("17s"),
                original == Inkling2PrefillGEMM.pp64x64 || original == Inkling2PrefillGEMM.pp32x64
            else { return Resolution(verified: original, chosen: original) }

            // Reuse the same K order and the same weights. Shorter register lifetimes
            // and fewer operand reads compete with the original ping-pong kernel.
            var alternatives =
                original.bm == 64
                ? [
                    Inkling2PrefillGEMM.paired64, Inkling2PrefillGEMM.compact64,
                    Inkling2PrefillGEMM.wide96,
                ]
                : [
                    Inkling2PrefillGEMM.paired32, Inkling2PrefillGEMM.compact32,
                    Inkling2PrefillGEMM.wide96,
                ]
            if Inkling2PrefillGEMM.w14GemmAltEnabled {
                // Same ping-pong SIMD-group loop, other threadgroup shapes and swizzles.
                alternatives +=
                    original.bm == 64
                    ? [
                        Inkling2PrefillGEMM.pp64x128, Inkling2PrefillGEMM.pp32x64,
                        Inkling2PrefillGEMM.pp32x128,
                    ]
                    : [
                        Inkling2PrefillGEMM.pp32x128, Inkling2PrefillGEMM.pp64x64,
                        Inkling2PrefillGEMM.pp64x128,
                    ]
            }
            var winner = original
            var best = 0.975
            func trial(_ c: FastConfig) -> MLXArray {
                Inkling2PrefillGEMM.runFast(xSynth, weight: w, config: c)
            }
            func elapsed(_ c: FastConfig) -> Double {
                let v0 = trial(c)
                let v1 = trial(c)
                let v2 = trial(c)
                let start = DispatchTime.now().uptimeNanoseconds
                eval(v0, v1, v2)
                return Double(DispatchTime.now().uptimeNanoseconds - start)
            }
            for alt in alternatives {
                let y = trial(alt)
                let same = (out.view(dtype: .uint16) .== y.view(dtype: .uint16)).all()
                let finite = all(isFinite(y))
                eval(y, same, finite)
                guard finite.item(Bool.self), same.item(Bool.self) else { continue }
                var ratios = [Double]()
                for i in 0 ..< 6 {
                    let forward = (i & 1) == 0
                    let a = elapsed(forward ? original : alt)
                    let b = elapsed(forward ? alt : original)
                    guard a > 0, b > 0 else {
                        return Resolution(verified: original, chosen: original)
                    }
                    ratios.append(forward ? b / a : a / b)
                }
                ratios.sort()
                let mid = 0.5 * (ratios[2] + ratios[3])
                if mid < best && ratios[4] < 1.0 {
                    best = mid
                    winner = alt
                }
            }
            return Resolution(verified: original, chosen: winner)
        }
    }

    private static let fastResolver = FastResolver()

    private static func matchesRegularNAX(rows: Int, n: Int, k: Int) -> Bool {
        let maxMN = max(rows, n)
        return k >= 32 && k % 32 == 0 && k <= (1 << 24) && rows > 64 && n > 64 && n <= 16384
            && k < 3 * maxMN
            && rows <= Int(Int32.max) / max(k, n) && n <= Int(Int32.max) / max(k, 1)
    }

    static func warmFast(weight w: MLXArray) {
        guard fastActive, w.ndim == 2, w.dtype == .bfloat16 || w.dtype == .float16 else { return }
        guard matchesRegularNAX(rows: 512, n: w.dim(0), k: w.dim(1)) else { return }
        _ = fastResolver.resolve(m: 512, weight: w, dtype: w.dtype)
    }

    static func fastMatmul(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard fastActive, x.ndim >= 2, w.ndim == 2, x.dtype == w.dtype,
            x.dtype == .bfloat16 || x.dtype == .float16
        else { return nil }
        let shape = x.shape
        let k = shape.last!
        let rows = x.size / max(k, 1)
        let n = w.dim(0)
        guard k == w.dim(1) else { return nil }
        if matchesRegularNAX(rows: rows, n: n, k: k),
            let config = fastResolver.resolve(m: rows, weight: w, dtype: x.dtype)
        {
            return runFast(x.reshaped(rows, k), weight: w, config: config)
                .reshaped(Array(shape.dropLast()) + [n])
        }
        // pp parity rejected (MLX uses NAX split-K for this shape): reproduce MLX's split-K bits in one launch.
        if kvSplitActive, let np = splitPartitions(rows: rows, n: n, k: k),
            splitResolver.ok(m: rows, weight: w, dtype: x.dtype, partitions: np)
        {
            return runSplit(x.reshaped(rows, k), weight: w, partitions: np)
                .reshaped(Array(shape.dropLast()) + [n])
        }
        return nil
    }

    private struct Grouped3Key: Hashable {
        let m: Int
        let nq: Int
        let nk: Int
        let nv: Int
        let k: Int
        let swiz: Int
        let dtype: DType
        let variant: Int
    }
    private static let grouped3Lock = NSLock()
    nonisolated(unsafe) private static var grouped3Cache:
        [Grouped3Key: MLXFast.MLXFastKernel.Launch] = [:]

    private struct Grouped3Shape: Hashable {
        let m: Int
        let nq: Int
        let nk: Int
        let nv: Int
        let k: Int
    }
    private static let grouped3PickLock = NSLock()
    nonisolated(unsafe) private static var grouped3Picks: [Grouped3Shape: Int] = [:]

    /// Grouped Q/K/V launch: variant 0 is the original `pp64x64` loop (128 threads), 1 the paired
    /// K16 loop (two 32x64 SIMD groups per 64x64 tile), 2 the compact K16 loop (four 32x32 groups).
    private static func grouped3Launch(
        m: Int, nq: Int, nk: Int, nv: Int, k: Int, variant: Int
    ) -> MLXFast.MLXFastKernel.Launch {
        let tilesM = m / 64
        let tilesTot = (nq + nk + nv) / 64
        let swiz = tilesM >= 8 ? 3 : 2
        return grouped3Lock.withLock {
            let key = Grouped3Key(
                m: m, nq: nq, nk: nk, nv: nv, k: k, swiz: swiz, dtype: .bfloat16, variant: variant)
            if let hit = grouped3Cache[key] { return hit }
            let span = 1 << swiz
            let built: MLXFast.MLXFastKernel.Launch
            if variant == 0 {
                built = ppGrouped3Kernel.prepare(
                    template: [
                        ("T", DType.bfloat16), ("NQ", nq), ("NK", nk), ("NV", nv), ("K", k),
                        ("SWIZ", swiz),
                    ],
                    grid: ((tilesTot * span) * 128, (tilesM + span - 1) / span, 1),
                    threadGroup: (128, 1, 1),
                    outputShapes: [[m, nq], [m, nk], [m, nv]],
                    outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
            } else {
                let threads = variant == 1 ? 64 : 128
                built = grouped3AltKernel.prepare(
                    template: [
                        ("T", DType.bfloat16), ("NQ", nq), ("NK", nk), ("NV", nv), ("K", k),
                        ("SWIZ", swiz),
                        ("VAR", variant),
                    ],
                    grid: ((tilesTot * span) * threads, (tilesM + span - 1) / span, 1),
                    threadGroup: (threads, 1, 1),
                    outputShapes: [[m, nq], [m, nk], [m, nv]],
                    outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
            }
            grouped3Cache[key] = built
            return built
        }
    }

    private static let grouped3WarmupLock = NSLock()

    /// Once per shape: alternate grouped loops must match the original launch bit for bit on all
    /// three outputs (synthetic activations, real weights), then win interleaved timing trials.
    private static func grouped3Variant(
        m: Int, nq: Int, nk: Int, nv: Int, k: Int, qw: MLXArray, wK: MLXArray, wV: MLXArray
    ) -> Int {
        guard w14GroupedAltEnabled && GPU.deviceInfo().architecture.hasSuffix("17s") else {
            return 0
        }
        let shape = Grouped3Shape(m: m, nq: nq, nk: nk, nv: nv, k: k)
        if let hit = grouped3PickLock.withLock({ grouped3Picks[shape] }) { return hit }
        return grouped3WarmupLock.withLock {
            if let hit = grouped3PickLock.withLock({ grouped3Picks[shape] }) { return hit }
            let picked = selectGrouped3(
                m: m, nq: nq, nk: nk, nv: nv, k: k, qw: qw, wK: wK, wV: wV)
            grouped3PickLock.withLock { grouped3Picks[shape] = picked }
            return picked
        }
    }

    private static func selectGrouped3(
        m: Int, nq: Int, nk: Int, nv: Int, k: Int, qw: MLXArray, wK: MLXArray, wV: MLXArray
    ) -> Int {
        func synth(_ phase: Float) -> MLXArray {
            sin((MLXArray(0 ..< (m * k)).asType(.float32) * Float(0.0017)) - phase)
                .asType(.bfloat16).reshaped(m, k)
        }
        let inputs = [synth(0.4), synth(1.3), synth(2.2), qw, wK, wV]
        eval(inputs)
        func run(_ variant: Int) -> [MLXArray] {
            grouped3Launch(m: m, nq: nq, nk: nk, nv: nv, k: k, variant: variant)(inputs)
        }
        func elapsed(_ variant: Int) -> Double {
            let outs = run(variant) + run(variant) + run(variant)
            let start = DispatchTime.now().uptimeNanoseconds
            eval(outs)
            return Double(DispatchTime.now().uptimeNanoseconds - start)
        }
        let base = run(0)
        eval(base)
        var winner = 0
        var best = 0.975
        for alt in [1, 2] {
            let y = run(alt)
            var checks = [MLXArray]()
            for i in 0 ..< 3 {
                checks.append((base[i].view(dtype: .uint16) .== y[i].view(dtype: .uint16)).all())
                checks.append(all(isFinite(y[i])))
            }
            eval(checks)
            guard checks.allSatisfy({ $0.item(Bool.self) }) else { continue }
            var ratios = [Double]()
            for i in 0 ..< 6 {
                let forward = (i & 1) == 0
                let a = elapsed(forward ? 0 : alt)
                let b = elapsed(forward ? alt : 0)
                guard a > 0, b > 0 else { return winner }
                ratios.append(forward ? b / a : a / b)
            }
            ratios.sort()
            let mid = 0.5 * (ratios[2] + ratios[3])
            if mid < best && ratios[4] < 1.0 {
                best = mid
                winner = alt
            }
        }
        return winner
    }

    static func fastMatmul3(
        _ xQ: MLXArray, _ xK: MLXArray, _ xV: MLXArray,
        wQ: MLXArray, pwQ: MLXArray?, wK: MLXArray, wV: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard groupedCtrlQkvEnabled, fastActive, !Inkling2RowExact.active,
            !Inkling2RowExact.invariantPrefill,
            all64Enabled, !envFastConfig.forced,
            xQ.ndim >= 2, xQ.shape == xK.shape, xQ.shape == xV.shape,
            xQ.dtype == .bfloat16, xK.dtype == .bfloat16, xV.dtype == .bfloat16
        else { return nil }
        let shape = xQ.shape
        let k = shape.last!
        let m = xQ.size / max(k, 1)
        let qw = pwQ ?? wQ
        let nq = qw.dim(0)
        let nk = wK.dim(0)
        let nv = wV.dim(0)
        guard k == 2304, m >= 256, m % 64 == 0, nq == 6592, nk == 1024, nv == 1024,
            qw.dim(1) == k, wK.dim(1) == k, wV.dim(1) == k,
            qw.dtype == .bfloat16, wK.dtype == .bfloat16, wV.dtype == .bfloat16
        else { return nil }
        // Trigger boot warmup parity verification on the three shapes so their LaunchKeys stay warm.
        // Gate on the parity-verified pp64x64 pin: a timed alternate is bit-identical to it, and the
        // single grouped launch replaces all three per-shape launches.
        guard fastResolver.verified(m: m, weight: qw, dtype: .bfloat16) == pp64x64,
            fastResolver.verified(m: m, weight: wK, dtype: .bfloat16) == pp64x64,
            fastResolver.verified(m: m, weight: wV, dtype: .bfloat16) == pp64x64
        else { return nil }
        let variant = grouped3Variant(m: m, nq: nq, nk: nk, nv: nv, k: k, qw: qw, wK: wK, wV: wV)
        let launch = grouped3Launch(m: m, nq: nq, nk: nk, nv: nv, k: k, variant: variant)
        let out = launch([xQ.reshaped(m, k), xK.reshaped(m, k), xV.reshaped(m, k), qw, wK, wV])
        let baseShape = Array(shape.dropLast())
        return (
            out[0].reshaped(baseShape + [nq]), out[1].reshaped(baseShape + [nk]),
            out[2].reshaped(baseShape + [nv])
        )
    }

    // MARK: - Exact split-K (mirrors MLX steel_gemm_splitk_nax: bm64 bn64 bk256, 2x2 SGs)

    /// Number of K partitions MLX's NAX split-K uses for batch-1 `x @ w.T`, or nil if not covered here.
    static func splitPartitions(rows: Int, n: Int, k: Int) -> Int? {
        let maxMN = max(rows, n)
        guard rows > 64, n > 64, k % 32 == 0, k <= 4096,
            k >= 3 * maxMN || (maxMN <= 1024 && k > 2 * maxMN)
        else { return nil }
        let psz = splitPartitionSize(k: k)
        let np = (k + psz - 1) / psz
        return (psz % 32 == 0 && np == 2) ? np : nil
    }

    static func splitPartitionSize(k: Int) -> Int { k <= 1024 ? k / 2 : (k <= 2048 ? 1024 : 2048) }

    private struct SplitKey: Hashable {
        let m: Int
        let n: Int
        let k: Int
        let np: Int
        let dtype: DType
    }
    private final class SplitLaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [SplitKey: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: SplitKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let hit = cache[key] { return hit }
                let built = make()
                cache[key] = built
                return built
            }
        }
    }
    private static let splitLaunches = SplitLaunchCache()

    private static func runSplit(_ xFlat: MLXArray, weight w: MLXArray, partitions np: Int)
        -> MLXArray
    {
        let m = xFlat.dim(0)
        let k = xFlat.dim(1)
        let n = w.dim(0)
        let psz = splitPartitionSize(k: k)
        if split2RegEnabled && np == 2 && k - psz >= 32 && (k - psz) % 32 == 0 {
            let tilesM = (m + 31) / 32
            let tilesN = (n + 63) / 64
            let swiz = (tilesM >= 8 && tilesN >= 2) ? 3 : ((tilesM >= 4 && tilesN >= 4) ? 2 : 0)
            let launch = splitLaunches.launch(
                SplitKey(m: m, n: n, k: k, np: np, dtype: xFlat.dtype)
            ) {
                let span = 1 << swiz
                return ppSplit2RegKernel.prepare(
                    template: [
                        ("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz), ("PSZ", psz),
                        ("ALIGN_M", m % 32 == 0), ("ALIGN_N", n % 64 == 0),
                    ],
                    grid: ((tilesN * span) * 64, (tilesM + span - 1) / span, 1),
                    threadGroup: (64, 1, 1),
                    outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
            }
            return launch([xFlat, w])[0]
        }
        let tilesM = (m + 63) / 64
        let tilesN = (n + 63) / 64
        let swiz = (tilesM >= 4 && tilesN >= 4) ? 2 : 0
        let launch = splitLaunches.launch(SplitKey(m: m, n: n, k: k, np: np, dtype: xFlat.dtype)) {
            let span = 1 << swiz
            let threads = 128 * np
            return ppSplitKernel.prepare(
                template: [
                    ("T", xFlat.dtype), ("N", n), ("K", k), ("SWIZ", swiz), ("NP", np),
                    ("PSZ", psz), ("WM", 2), ("WN", 2),
                    ("ALIGN_M", m % 64 == 0), ("ALIGN_N", n % 64 == 0),
                ],
                grid: ((tilesN * span) * threads, (tilesM + span - 1) / span, 1),
                threadGroup: (threads, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [xFlat.dtype])
        }
        return launch([xFlat, w])[0]
    }

    private final class SplitResolver: @unchecked Sendable {
        private let lock = NSLock()
        private let warmupLock = NSLock()
        private var cache: [SplitKey: Bool] = [:]
        func ok(m: Int, weight w: MLXArray, dtype: DType, partitions np: Int) -> Bool {
            let key = SplitKey(m: m, n: w.dim(0), k: w.dim(1), np: np, dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            return warmupLock.withLock {
                if let hit = lock.withLock({ cache[key] }) { return hit }
                let n = key.n
                let k = key.k
                let xSynth = sin(
                    (MLXArray(0 ..< (m * k)).asType(.float32) * Float(0.0017)) - Float(0.4)
                )
                .asType(dtype).reshaped(m, k)
                eval(xSynth, w)
                let out = Inkling2PrefillGEMM.runSplit(xSynth, weight: w, partitions: np)
                let ref = MLX.matmul(xSynth, w.T)
                eval(out, ref)
                let good = (out.view(dtype: .uint16) .== ref.view(dtype: .uint16)).all().item(
                    Bool.self)
                if Inkling2PrefillGEMM.logEnabled || !good {
                    fputs(
                        "[prefill-gemm] splitk \(m)x\(n)x\(k) np=\(np) parity=\(good ? "ok" : "fallback")\n",
                        stderr)
                }
                lock.withLock { cache[key] = good }
                return good
            }
        }
    }
    private static let splitResolver = SplitResolver()

    /// 1-launch 3-gate prefill controller gate-down (`[M, K] x [N, K]^T` x 3 gates in `grid.z = 3`,
    /// preserving MLX thin-NAX 4-group interleaved 64-wide K summation order; boot-checked bit-exact).
    private struct Gate3Key: Hashable {
        let m: Int
        let n: Int
        let k: Int
        let dtype: DType
    }
    private final class Gate3LaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [Gate3Key: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: Gate3Key, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let hit = cache[key] { return hit }
                let built = make()
                cache[key] = built
                return built
            }
        }
    }
    private static let gate3Launches = Gate3LaunchCache()
    private struct Gate3VerifyKey: Hashable {
        let n: Int
        let k: Int
        let alignM: Bool
        let dtype: DType
    }
    private final class Gate3Resolver: @unchecked Sendable {
        private let lock = NSLock()
        private let warmupLock = NSLock()
        private var cache: [Gate3VerifyKey: Bool] = [:]
        func ok(m: Int, n: Int, k: Int, dtype: DType, w0: MLXArray, w1: MLXArray, w2: MLXArray)
            -> Bool
        {
            let alignM = (m % 32 == 0)
            let key = Gate3VerifyKey(n: n, k: k, alignM: alignM, dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            return warmupLock.withLock {
                if let hit = lock.withLock({ cache[key] }) { return hit }
                let vm = alignM ? 64 : 65
                let x0 = sin(
                    (MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0017)) - Float(0.4)
                )
                .asType(dtype).reshaped(vm, k)
                let x1 = cos(
                    (MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0013)) + Float(0.2)
                )
                .asType(dtype).reshaped(vm, k)
                let x2 = sin(
                    (MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0011)) + Float(0.5)
                )
                .asType(dtype).reshaped(vm, k)
                eval(x0, x1, x2, w0, w1, w2)
                let out = Inkling2PrefillGEMM.runGate3(x0, x1, x2, w0, w1, w2)
                let r0 = MLX.matmul(x0, w0.T)
                let r1 = MLX.matmul(x1, w1.T)
                let r2 = MLX.matmul(x2, w2.T)
                eval(out[0], out[1], out[2], r0, r1, r2)
                let good =
                    (out[0].view(dtype: .uint16) .== r0.view(dtype: .uint16)).all().item(Bool.self)
                    && (out[1].view(dtype: .uint16) .== r1.view(dtype: .uint16)).all().item(
                        Bool.self)
                    && (out[2].view(dtype: .uint16) .== r2.view(dtype: .uint16)).all().item(
                        Bool.self)
                lock.withLock { cache[key] = good }
                return good
            }
        }
    }
    private static let gate3Resolver = Gate3Resolver()

    static func warmGate3(_ model: Inkling2Model) {
        guard gate3DownEnabled, fastActive else { return }
        for layer in model.model.layers {
            guard let ctrl = layer.controllers else { continue }
            let (w0, w1, w2) = (ctrl.query.down, ctrl.key.down, ctrl.value.down)
            guard w0.ndim == 2, w0.shape == w1.shape, w0.shape == w2.shape,
                w0.dtype == .bfloat16 || w0.dtype == .float16
            else { continue }
            let n = w0.dim(0)
            let k = w0.dim(1)
            guard k >= 256, k % 64 == 0, n >= 32, n <= 128, n % 32 == 0 else { continue }
            _ = gate3Resolver.ok(m: 64, n: n, k: k, dtype: w0.dtype, w0: w0, w1: w1, w2: w2)
            _ = gate3Resolver.ok(m: 65, n: n, k: k, dtype: w0.dtype, w0: w0, w1: w1, w2: w2)
            if gate3SharedEnabled, k >= 512, k % 512 == 0 {
                _ = gate3SharedResolver.ok(
                    m: 64, n: n, k: k, dtype: w0.dtype, w0: w0, w1: w1, w2: w2)
                _ = gate3SharedResolver.ok(
                    m: 65, n: n, k: k, dtype: w0.dtype, w0: w0, w1: w1, w2: w2)
            }
            if gate1DownEnabled {
                let wm = ctrl.mlp.down
                if wm.ndim == 2, wm.dtype == .bfloat16 || wm.dtype == .float16 {
                    let mn = wm.dim(0)
                    let mk = wm.dim(1)
                    if mk >= 256, mk % 64 == 0, mn >= 32, mn <= 128, mn % 32 == 0 {
                        _ = gate1Resolver.ok(m: 64, n: mn, k: mk, dtype: wm.dtype, w: wm)
                        _ = gate1Resolver.ok(m: 65, n: mn, k: mk, dtype: wm.dtype, w: wm)
                    }
                }
            }
            break
        }
    }

    private static func runGate3(
        _ x0: MLXArray, _ x1: MLXArray, _ x2: MLXArray,
        _ w0: MLXArray, _ w1: MLXArray, _ w2: MLXArray
    ) -> [MLXArray] {
        let m = x0.dim(0)
        let k = x0.dim(1)
        let n = w0.dim(0)
        let tilesM = (m + 31) / 32
        let tilesN = (n + 31) / 32
        let launch = gate3Launches.launch(Gate3Key(m: m, n: n, k: k, dtype: x0.dtype)) {
            ppGate3DownKernel.prepare(
                template: [
                    ("T", x0.dtype), ("N", n), ("K", k),
                    ("ALIGN_M", m % 32 == 0), ("ALIGN_N", n % 32 == 0),
                ],
                grid: (tilesN * 128, tilesM, 3), threadGroup: (128, 1, 1),
                outputShapes: [[m, n], [m, n], [m, n]],
                outputDTypes: [x0.dtype, x0.dtype, x0.dtype])
        }
        return launch([x0, x1, x2, w0, w1, w2])
    }

    static func matmulGate3(
        _ x0: MLXArray, _ x1: MLXArray, _ x2: MLXArray,
        w0: MLXArray, w1: MLXArray, w2: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard gate3DownEnabled, fastActive, !Inkling2RowExact.active,
            x0.ndim >= 2, x0.shape == x1.shape, x0.shape == x2.shape,
            w0.ndim == 2, w0.shape == w1.shape, w0.shape == w2.shape,
            x0.dtype == .bfloat16 || x0.dtype == .float16,
            x0.dtype == x1.dtype, x0.dtype == x2.dtype,
            w0.dtype == x0.dtype, w1.dtype == x0.dtype, w2.dtype == x0.dtype
        else { return nil }
        let shape = x0.shape
        let k = shape.last!
        let m = x0.size / max(k, 1)
        let n = w0.dim(0)
        guard k == w0.dim(1), k >= 256, k % 64 == 0, n >= 32, n <= 128, n % 32 == 0, m >= 32 else {
            return nil
        }
        guard gate3Resolver.ok(m: m, n: n, k: k, dtype: x0.dtype, w0: w0, w1: w1, w2: w2) else {
            return nil
        }
        let out = runGate3(x0.reshaped(m, k), x1.reshaped(m, k), x2.reshaped(m, k), w0, w1, w2)
        let outShape = Array(shape.dropLast()) + [n]
        return (out[0].reshaped(outShape), out[1].reshaped(outShape), out[2].reshaped(outShape))
    }

    private static let gate3SharedLaunches = Gate3LaunchCache()
    private final class Gate3SharedResolver: @unchecked Sendable {
        private let lock = NSLock()
        private let warmupLock = NSLock()
        private var cache: [Gate3VerifyKey: Bool] = [:]
        func ok(m: Int, n: Int, k: Int, dtype: DType, w0: MLXArray, w1: MLXArray, w2: MLXArray)
            -> Bool
        {
            let alignM = (m % 32 == 0)
            let key = Gate3VerifyKey(n: n, k: k, alignM: alignM, dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            return warmupLock.withLock {
                if let hit = lock.withLock({ cache[key] }) { return hit }
                let vm = alignM ? 64 : 65
                let h = k / 2
                let rh = sin(
                    (MLXArray(0 ..< (vm * h)).asType(.float32) * Float(0.0017)) - Float(0.4)
                )
                .asType(dtype).reshaped(vm, h)
                let m0 = cos(
                    (MLXArray(0 ..< (vm * h)).asType(.float32) * Float(0.0013)) + Float(0.2)
                )
                .asType(dtype).reshaped(vm, h)
                let m1 = sin(
                    (MLXArray(0 ..< (vm * h)).asType(.float32) * Float(0.0011)) + Float(0.5)
                )
                .asType(dtype).reshaped(vm, h)
                let m2 = cos(
                    (MLXArray(0 ..< (vm * h)).asType(.float32) * Float(0.0019)) - Float(0.1)
                )
                .asType(dtype).reshaped(vm, h)
                eval(rh, m0, m1, m2, w0, w1, w2)
                let out = Inkling2PrefillGEMM.runGate3Shared(rh, m0, m1, m2, w0, w1, w2)
                let r0 = MLX.matmul(concatenated([rh, m0], axis: 1), w0.T)
                let r1 = MLX.matmul(concatenated([rh, m1], axis: 1), w1.T)
                let r2 = MLX.matmul(concatenated([rh, m2], axis: 1), w2.T)
                eval(out[0], out[1], out[2], r0, r1, r2)
                let good =
                    (out[0].view(dtype: .uint16) .== r0.view(dtype: .uint16)).all().item(Bool.self)
                    && (out[1].view(dtype: .uint16) .== r1.view(dtype: .uint16)).all().item(
                        Bool.self)
                    && (out[2].view(dtype: .uint16) .== r2.view(dtype: .uint16)).all().item(
                        Bool.self)
                lock.withLock { cache[key] = good }
                return good
            }
        }
    }
    private static let gate3SharedResolver = Gate3SharedResolver()

    private static func runGate3Shared(
        _ rh: MLXArray, _ m0: MLXArray, _ m1: MLXArray, _ m2: MLXArray,
        _ w0: MLXArray, _ w1: MLXArray, _ w2: MLXArray
    ) -> [MLXArray] {
        let m = rh.dim(0)
        let h = rh.dim(1)
        let k = 2 * h
        let n = w0.dim(0)
        let tilesM = (m + 31) / 32
        let tilesN = (n + 31) / 32
        let launch = gate3SharedLaunches.launch(Gate3Key(m: m, n: n, k: k, dtype: rh.dtype)) {
            ppGate3DownSharedKernel.prepare(
                template: [
                    ("T", rh.dtype), ("N", n), ("K", k),
                    ("ALIGN_M", m % 32 == 0), ("ALIGN_N", n % 32 == 0),
                ],
                grid: (tilesN * 3 * 128, tilesM, 1), threadGroup: (128, 1, 1),
                outputShapes: [[m, n], [m, n], [m, n]],
                outputDTypes: [rh.dtype, rh.dtype, rh.dtype])
        }
        return launch([rh, m0, m1, m2, w0, w1, w2])
    }

    static func matmulGate3Shared(
        rh: MLXArray, m0: MLXArray, m1: MLXArray, m2: MLXArray,
        w0: MLXArray, w1: MLXArray, w2: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard gate3SharedEnabled, gate3DownEnabled, fastActive, !Inkling2RowExact.active,
            rh.ndim >= 2, rh.shape == m0.shape, rh.shape == m1.shape, rh.shape == m2.shape,
            w0.ndim == 2, w0.shape == w1.shape, w0.shape == w2.shape,
            rh.dtype == .bfloat16 || rh.dtype == .float16,
            rh.dtype == m0.dtype, rh.dtype == m1.dtype, rh.dtype == m2.dtype,
            w0.dtype == rh.dtype, w1.dtype == rh.dtype, w2.dtype == rh.dtype
        else { return nil }
        let shape = rh.shape
        let h = shape.last!
        let m = rh.size / max(h, 1)
        let k = 2 * h
        let n = w0.dim(0)
        guard k == w0.dim(1), k >= 512, k % 512 == 0, n >= 32, n <= 128, n % 32 == 0, m >= 32 else {
            return nil
        }
        guard gate3SharedResolver.ok(m: m, n: n, k: k, dtype: rh.dtype, w0: w0, w1: w1, w2: w2)
        else {
            return nil
        }
        let out = runGate3Shared(
            rh.reshaped(m, h), m0.reshaped(m, h), m1.reshaped(m, h), m2.reshaped(m, h), w0, w1, w2)
        let outShape = Array(shape.dropLast()) + [n]
        return (out[0].reshaped(outShape), out[1].reshaped(outShape), out[2].reshaped(outShape))
    }

    private static let gate1Launches = Gate3LaunchCache()
    private final class Gate1Resolver: @unchecked Sendable {
        private let lock = NSLock()
        private let warmupLock = NSLock()
        private var cache: [Gate3VerifyKey: Bool] = [:]
        func ok(m: Int, n: Int, k: Int, dtype: DType, w: MLXArray) -> Bool {
            let alignM = (m % 32 == 0)
            let key = Gate3VerifyKey(n: n, k: k, alignM: alignM, dtype: dtype)
            if let hit = lock.withLock({ cache[key] }) { return hit }
            return warmupLock.withLock {
                if let hit = lock.withLock({ cache[key] }) { return hit }
                let vm = alignM ? 64 : 65
                let x0 = sin(
                    (MLXArray(0 ..< (vm * k)).asType(.float32) * Float(0.0017)) - Float(0.4)
                )
                .asType(dtype).reshaped(vm, k)
                eval(x0, w)
                let out = Inkling2PrefillGEMM.runGate1(x0, w)
                let ref = MLX.matmul(x0, w.T)
                eval(out, ref)
                let good = (out.view(dtype: .uint16) .== ref.view(dtype: .uint16)).all().item(
                    Bool.self)
                lock.withLock { cache[key] = good }
                return good
            }
        }
    }
    private static let gate1Resolver = Gate1Resolver()

    private static func runGate1(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
        let m = x.dim(0)
        let k = x.dim(1)
        let n = w.dim(0)
        let tilesM = (m + 31) / 32
        let tilesN = (n + 31) / 32
        let launch = gate1Launches.launch(Gate3Key(m: m, n: n, k: k, dtype: x.dtype)) {
            ppGate1DownKernel.prepare(
                template: [
                    ("T", x.dtype), ("N", n), ("K", k),
                    ("ALIGN_M", m % 32 == 0), ("ALIGN_N", n % 32 == 0),
                ],
                grid: (tilesN * 128, tilesM, 1), threadGroup: (128, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [x.dtype])
        }
        return launch([x, w])[0]
    }

    static func matmulGate1(_ x: MLXArray, transposedWeight w: MLXArray) -> MLXArray? {
        guard gate1DownEnabled, fastActive, !Inkling2RowExact.active,
            x.ndim >= 2, w.ndim == 2,
            x.dtype == .bfloat16 || x.dtype == .float16, w.dtype == x.dtype
        else { return nil }
        let shape = x.shape
        let k = shape.last!
        let m = x.size / max(k, 1)
        let n = w.dim(0)
        guard k == w.dim(1), k >= 256, k % 64 == 0, n >= 32, n <= 128, n % 32 == 0, m >= 32 else {
            return nil
        }
        guard gate1Resolver.ok(m: m, n: n, k: k, dtype: x.dtype, w: w) else { return nil }
        return runGate1(x.reshaped(m, k), w).reshaped(Array(shape.dropLast()) + [n])
    }

    private static let ppGate1DownKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gate1_down",
        inputNames: ["x", "w"],
        outputNames: ["y"],
        source: #"""
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int M = int(x_shape[0]);
            const int r0 = int(threadgroup_position_in_grid.y) * 32;
            const int c0 = int(threadgroup_position_in_grid.x) * 32;
            const bool valid = (r0 < M && c0 < N);
            threadgroup float tgbuf[3 * 1024];
            vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
            const short2 fc = dg::coord(lane);
            if (valid) {
                const device T* ap0 = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
                const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
                const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
                const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
                const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
                const device T* bp0 = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
                const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
                const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
                const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
                const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
                _Pragma("clang loop unroll(disable)")
                for (int k0 = int(sg) * 64; k0 < K; k0 += 256) {
                    const device T* ap = ap0 + k0;
                    const device T* bp = bp0 + k0;
                    vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
                    dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
                    dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                    _Pragma("clang loop unroll(full)")
                    for (int s = 0; s < 64; s += 32) {
                        dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
                        dg::mma<T>(c00, c01, a0, b0_0, b0_1);
                        dg::load_frag(a0, ap + 16, ao0, ao1);
                        dg::mma<T>(c10, c11, a1, b0_0, b0_1);
                        dg::load_frag(a1, ap + 16, ao2, ao3);
                        ap += 32; bp += 32;
                        if (s == 0) {
                            dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                            dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                            dg::load_frag(a0, ap, ao0, ao1);
                            dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                            dg::load_frag(a1, ap, ao2, ao3);
                        } else {
                            dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                            dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                        }
                    }
                }
            }
            if (sg > 0u) {
                threadgroup float* dst = tgbuf + (sg - 1u) * 1024u + lane;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 8; i++) {
                    dst[(0 * 8 + i) * 32] = c00[i]; dst[(1 * 8 + i) * 32] = c01[i];
                    dst[(2 * 8 + i) * 32] = c10[i]; dst[(3 * 8 + i) * 32] = c11[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && valid) {
                _Pragma("clang loop unroll(full)")
                for (uint p = 1u; p < 4u; p++) {
                    threadgroup float* src = tgbuf + (p - 1u) * 1024u + lane;
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 8; i++) {
                        c00[i] += src[(0 * 8 + i) * 32]; c01[i] += src[(1 * 8 + i) * 32];
                        c10[i] += src[(2 * 8 + i) * 32]; c11[i] += src[(3 * 8 + i) * 32];
                    }
                }
                dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0, c0, fc, c00, c01);
                dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0, fc, c10, c11);
            }
            """#,
        header: header, ensureRowContiguous: true)

    private static let ppGate3DownSharedKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gate3_down_shared",
        inputNames: ["rh", "m0", "m1", "m2", "w0", "w1", "w2"],
        outputNames: ["y0", "y1", "y2"],
        source: #"""
            constexpr int H = K / 2;
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int gx = int(threadgroup_position_in_grid.x);
            const int g = gx % 3, c0 = (gx / 3) * 32;
            const device T* mg = (g == 0) ? m0 : ((g == 1) ? m1 : m2);
            const device T* w = (g == 0) ? w0 : ((g == 1) ? w1 : w2);
            device T* y = (g == 0) ? y0 : ((g == 1) ? y1 : y2);
            const int M = int(rh_shape[0]);
            const int r0 = int(threadgroup_position_in_grid.y) * 32;
            const bool valid = (r0 < M && c0 < N);
            threadgroup float tgbuf[3 * 1024];
            vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
            const short2 fc = dg::coord(lane);
            if (valid) {
                const device T* rh0 = ALIGN_M ? (rh + size_t(r0 + int(fc.y)) * H + int(fc.x)) : (rh + size_t(r0) * H + int(fc.x));
                const device T* mg0 = ALIGN_M ? (mg + size_t(r0 + int(fc.y)) * H + int(fc.x)) : (mg + size_t(r0) * H + int(fc.x));
                const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * H;
                const int ao1 = ALIGN_M ? 8 * H : (min(r0 + int(fc.y) + 8, M - 1) - r0) * H;
                const int ao2 = ALIGN_M ? 16 * H : (min(r0 + int(fc.y) + 16, M - 1) - r0) * H;
                const int ao3 = ALIGN_M ? 24 * H : (min(r0 + int(fc.y) + 24, M - 1) - r0) * H;
                const device T* bp0 = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
                const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
                const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
                const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
                const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
                _Pragma("clang loop unroll(disable)")
                for (int k0 = int(sg) * 64; k0 < K; k0 += 256) {
                    const device T* ap = (k0 < H) ? (rh0 + k0) : (mg0 + (k0 - H));
                    const device T* bp = bp0 + k0;
                    vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
                    dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
                    dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                    _Pragma("clang loop unroll(full)")
                    for (int s = 0; s < 64; s += 32) {
                        dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
                        dg::mma<T>(c00, c01, a0, b0_0, b0_1);
                        dg::load_frag(a0, ap + 16, ao0, ao1);
                        dg::mma<T>(c10, c11, a1, b0_0, b0_1);
                        dg::load_frag(a1, ap + 16, ao2, ao3);
                        ap += 32; bp += 32;
                        if (s == 0) {
                            dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                            dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                            dg::load_frag(a0, ap, ao0, ao1);
                            dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                            dg::load_frag(a1, ap, ao2, ao3);
                        } else {
                            dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                            dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                        }
                    }
                }
            }
            if (sg > 0u) {
                threadgroup float* dst = tgbuf + (sg - 1u) * 1024u + lane;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 8; i++) {
                    dst[(0 * 8 + i) * 32] = c00[i]; dst[(1 * 8 + i) * 32] = c01[i];
                    dst[(2 * 8 + i) * 32] = c10[i]; dst[(3 * 8 + i) * 32] = c11[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && valid) {
                _Pragma("clang loop unroll(full)")
                for (uint p = 1u; p < 4u; p++) {
                    threadgroup float* src = tgbuf + (p - 1u) * 1024u + lane;
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 8; i++) {
                        c00[i] += src[(0 * 8 + i) * 32]; c01[i] += src[(1 * 8 + i) * 32];
                        c10[i] += src[(2 * 8 + i) * 32]; c11[i] += src[(3 * 8 + i) * 32];
                    }
                }
                dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0, c0, fc, c00, c01);
                dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0, fc, c10, c11);
            }
            """#,
        header: header, ensureRowContiguous: true)

    private static let ppGate3DownKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gate3_down",
        inputNames: ["x0", "x1", "x2", "w0", "w1", "w2"],
        outputNames: ["y0", "y1", "y2"],
        source: #"""
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int g = int(threadgroup_position_in_grid.z);
            const device T* x = (g == 0) ? x0 : ((g == 1) ? x1 : x2);
            const device T* w = (g == 0) ? w0 : ((g == 1) ? w1 : w2);
            device T* y = (g == 0) ? y0 : ((g == 1) ? y1 : y2);
            const int M = int(x0_shape[0]);
            const int r0 = int(threadgroup_position_in_grid.y) * 32;
            const int c0 = int(threadgroup_position_in_grid.x) * 32;
            const bool valid = (r0 < M && c0 < N);
            threadgroup float tgbuf[3 * 1024];
            vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
            const short2 fc = dg::coord(lane);
            if (valid) {
                const device T* ap0 = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
                const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
                const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
                const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
                const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
                const device T* bp0 = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
                const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
                const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
                const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
                const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
                _Pragma("clang loop unroll(disable)")
                for (int k0 = int(sg) * 64; k0 < K; k0 += 256) {
                    const device T* ap = ap0 + k0;
                    const device T* bp = bp0 + k0;
                    vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
                    dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
                    dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                    _Pragma("clang loop unroll(full)")
                    for (int s = 0; s < 64; s += 32) {
                        dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
                        dg::mma<T>(c00, c01, a0, b0_0, b0_1);
                        dg::load_frag(a0, ap + 16, ao0, ao1);
                        dg::mma<T>(c10, c11, a1, b0_0, b0_1);
                        dg::load_frag(a1, ap + 16, ao2, ao3);
                        ap += 32; bp += 32;
                        if (s == 0) {
                            dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                            dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                            dg::load_frag(a0, ap, ao0, ao1);
                            dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                            dg::load_frag(a1, ap, ao2, ao3);
                        } else {
                            dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                            dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                        }
                    }
                }
            }
            if (sg > 0u) {
                threadgroup float* dst = tgbuf + (sg - 1u) * 1024u + lane;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 8; i++) {
                    dst[(0 * 8 + i) * 32] = c00[i]; dst[(1 * 8 + i) * 32] = c01[i];
                    dst[(2 * 8 + i) * 32] = c10[i]; dst[(3 * 8 + i) * 32] = c11[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && valid) {
                _Pragma("clang loop unroll(full)")
                for (uint p = 1u; p < 4u; p++) {
                    threadgroup float* src = tgbuf + (p - 1u) * 1024u + lane;
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 8; i++) {
                        c00[i] += src[(0 * 8 + i) * 32]; c01[i] += src[(1 * 8 + i) * 32];
                        c10[i] += src[(2 * 8 + i) * 32]; c11[i] += src[(3 * 8 + i) * 32];
                    }
                }
                dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0, c0, fc, c00, c01);
                dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0, fc, c10, c11);
            }
            """#,
        header: header, ensureRowContiguous: true)

    private static let ppSplitKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_splitk",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
            const uint lane = thread_index_in_simdgroup, sgAll = simdgroup_index_in_threadgroup;
            const int part = int(sgAll) / (WM * WN), sg = int(sgAll) % (WM * WN);
            const int M = int(x_shape[0]);
            const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
            const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
            if (ty * (WM * 32) >= M || tx * (WN * 32) >= N) return;
            const int r0 = ty * (WM * 32) + (sg / WN) * 32, c0 = tx * (WN * 32) + (sg % WN) * 32;
            const bool valid = (r0 < M && c0 < N);
            threadgroup float tgbuf[(NP - 1) * 4096];
            vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
            const short2 fc = dg::coord(lane);
            if (valid) {
            const device T* ap = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
            const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
            const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
            const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
            const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
            const device T* bp = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
            const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
            const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
            const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
            const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
            ap += part * PSZ; bp += part * PSZ;
            const int plen = min(PSZ, K - part * PSZ);
            vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
            dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
            dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
            _Pragma("clang loop unroll(disable)")
            for (int k0 = 0; k0 < plen - 32; k0 += 32) {
                dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
                dg::mma<T>(c00, c01, a0, b0_0, b0_1);
                dg::load_frag(a0, ap + 16, ao0, ao1);
                dg::mma<T>(c10, c11, a1, b0_0, b0_1);
                dg::load_frag(a1, ap + 16, ao2, ao3);
                ap += 32; bp += 32;
                dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                dg::load_frag(a0, ap, ao0, ao1);
                dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                dg::load_frag(a1, ap, ao2, ao3);
            }
            dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
            dg::mma<T>(c00, c01, a0, b0_0, b0_1);
            dg::load_frag(a0, ap + 16, ao0, ao1);
            dg::mma<T>(c10, c11, a1, b0_0, b0_1);
            dg::load_frag(a1, ap + 16, ao2, ao3);
            dg::mma<T>(c00, c01, a0, b1_0, b1_1);
            dg::mma<T>(c10, c11, a1, b1_0, b1_1);
            }
            if (part > 0) {
                threadgroup float* dst = tgbuf + (part - 1) * 4096 + sg * 1024 + lane;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 8; i++) {
                    dst[(0 * 8 + i) * 32] = c00[i]; dst[(1 * 8 + i) * 32] = c01[i];
                    dst[(2 * 8 + i) * 32] = c10[i]; dst[(3 * 8 + i) * 32] = c11[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (part == 0 && valid) {
                _Pragma("clang loop unroll(disable)")
                for (int p = 1; p < NP; p++) {
                    threadgroup float* src = tgbuf + (p - 1) * 4096 + sg * 1024 + lane;
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 8; i++) {
                        c00[i] += src[(0 * 8 + i) * 32]; c01[i] += src[(1 * 8 + i) * 32];
                        c10[i] += src[(2 * 8 + i) * 32]; c11[i] += src[(3 * 8 + i) * 32];
                    }
                }
                dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0, c0, fc, c00, c01);
                dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0, fc, c10, c11);
            }
            """#,
        header: header, ensureRowContiguous: true)

    private static let ppSplit2RegKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_split2_reg",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int M = int(x_shape[0]);
            const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
            const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
            const int r0 = ty * 32, c0 = tx * 64 + int(sg) * 32;
            if (r0 >= M || c0 >= N) return;
            const short2 fc = dg::coord(lane);
            const device T* ap0 = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
            const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
            const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
            const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
            const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
            const device T* bp0 = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
            const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
            const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
            const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
            const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
            vec<float, 8> p0_00 = 0.0f, p0_01 = 0.0f, p0_10 = 0.0f, p0_11 = 0.0f;
            {
                const device T* ap = ap0;
                const device T* bp = bp0;
                vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
                dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
                dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                _Pragma("clang loop unroll(disable)")
                for (int k0 = 0; k0 < PSZ - 32; k0 += 32) {
                    dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
                    dg::mma<T>(p0_00, p0_01, a0, b0_0, b0_1);
                    dg::load_frag(a0, ap + 16, ao0, ao1);
                    dg::mma<T>(p0_10, p0_11, a1, b0_0, b0_1);
                    dg::load_frag(a1, ap + 16, ao2, ao3);
                    ap += 32; bp += 32;
                    dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                    dg::mma<T>(p0_00, p0_01, a0, b1_0, b1_1);
                    dg::load_frag(a0, ap, ao0, ao1);
                    dg::mma<T>(p0_10, p0_11, a1, b1_0, b1_1);
                    dg::load_frag(a1, ap, ao2, ao3);
                }
                dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
                dg::mma<T>(p0_00, p0_01, a0, b0_0, b0_1);
                dg::load_frag(a0, ap + 16, ao0, ao1);
                dg::mma<T>(p0_10, p0_11, a1, b0_0, b0_1);
                dg::load_frag(a1, ap + 16, ao2, ao3);
                dg::mma<T>(p0_00, p0_01, a0, b1_0, b1_1);
                dg::mma<T>(p0_10, p0_11, a1, b1_0, b1_1);
            }
            vec<float, 8> p1_00 = 0.0f, p1_01 = 0.0f, p1_10 = 0.0f, p1_11 = 0.0f;
            {
                constexpr int REM = K - PSZ;
                const device T* ap = ap0 + PSZ;
                const device T* bp = bp0 + PSZ;
                vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
                dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
                dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                _Pragma("clang loop unroll(disable)")
                for (int k0 = 0; k0 < REM - 32; k0 += 32) {
                    dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
                    dg::mma<T>(p1_00, p1_01, a0, b0_0, b0_1);
                    dg::load_frag(a0, ap + 16, ao0, ao1);
                    dg::mma<T>(p1_10, p1_11, a1, b0_0, b0_1);
                    dg::load_frag(a1, ap + 16, ao2, ao3);
                    ap += 32; bp += 32;
                    dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                    dg::mma<T>(p1_00, p1_01, a0, b1_0, b1_1);
                    dg::load_frag(a0, ap, ao0, ao1);
                    dg::mma<T>(p1_10, p1_11, a1, b1_0, b1_1);
                    dg::load_frag(a1, ap, ao2, ao3);
                }
                dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
                dg::mma<T>(p1_00, p1_01, a0, b0_0, b0_1);
                dg::load_frag(a0, ap + 16, ao0, ao1);
                dg::mma<T>(p1_10, p1_11, a1, b0_0, b0_1);
                dg::load_frag(a1, ap + 16, ao2, ao3);
                dg::mma<T>(p1_00, p1_01, a0, b1_0, b1_1);
                dg::mma<T>(p1_10, p1_11, a1, b1_0, b1_1);
            }
            p0_00 += p1_00; p0_01 += p1_01; p0_10 += p1_10; p0_11 += p1_11;
            dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0, c0, fc, p0_00, p0_01);
            dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0, fc, p0_10, p0_11);
            """#,
        header: header, ensureRowContiguous: true)

    // MARK: - Kernel

    /// Every active SIMD group owns two complete 16-row fragments.
    /// For a short final column panel, slide the reads left but skip all duplicate stores.
    private static let wideKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_three_panels_k16",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int M = int(x_shape[0]);
            const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
            const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
            const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32, start = tx * (WN * 96) + (int(sg) % WN) * 96;
            if (r0 >= M || start >= N) return;
            const int c0 = ALIGN_N ? start : min(start, N - 96);
            const short2 fc = dg::coord(lane);
            const device T* ap = x + size_t(r0 + int(fc.y)) * K + int(fc.x);
            const device T* bp = w + size_t(c0 + int(fc.y)) * K + int(fc.x);
            vec<float, 8> c00a = 0.0f, c00b = 0.0f;
            vec<float, 8> c01a = 0.0f, c01b = 0.0f;
            vec<float, 8> c02a = 0.0f, c02b = 0.0f;
            vec<float, 8> c10a = 0.0f, c10b = 0.0f;
            vec<float, 8> c11a = 0.0f, c11b = 0.0f;
            vec<float, 8> c12a = 0.0f, c12b = 0.0f;
            vec<T, 8> a0;
            vec<T, 8> a1;
            vec<T, 8> b0a, b0b;
            vec<T, 8> b1a, b1b;
            vec<T, 8> b2a, b2b;
            _Pragma("clang loop unroll(disable)")
            for (int k = 0; k < K; k += 16) {
                dg::load_pair(b0a, b0b, bp + 0, 0 * K, 8 * K, 16 * K, 24 * K);
                dg::load_frag(a0, ap + 0, 0 * K, 8 * K);
                dg::mma<T>(c00a, c00b, a0, b0a, b0b);
                dg::load_frag(a1, ap + 0, 16 * K, 24 * K);
                dg::mma<T>(c10a, c10b, a1, b0a, b0b);
                dg::load_pair(b1a, b1b, bp + 0, 32 * K, 40 * K, 48 * K, 56 * K);
                dg::mma<T>(c01a, c01b, a0, b1a, b1b);
                dg::mma<T>(c11a, c11b, a1, b1a, b1b);
                dg::load_pair(b2a, b2b, bp + 0, 64 * K, 72 * K, 80 * K, 88 * K);
                dg::mma<T>(c02a, c02b, a0, b2a, b2b);
                dg::mma<T>(c12a, c12b, a1, b2a, b2b);
                ap += 16; bp += 16;
            }
            if (ALIGN_N || c0 + 0 >= start) dg::store_frag16x32<T, N, true, true>(y, M, r0 + 0, c0 + 0, fc, c00a, c00b);
            if (ALIGN_N || c0 + 32 >= start) dg::store_frag16x32<T, N, true, true>(y, M, r0 + 0, c0 + 32, fc, c01a, c01b);
            dg::store_frag16x32<T, N, true, true>(y, M, r0 + 0, c0 + 64, fc, c02a, c02b);
            if (ALIGN_N || c0 + 0 >= start) dg::store_frag16x32<T, N, true, true>(y, M, r0 + 16, c0 + 0, fc, c10a, c10b);
            if (ALIGN_N || c0 + 32 >= start) dg::store_frag16x32<T, N, true, true>(y, M, r0 + 16, c0 + 32, fc, c11a, c11b);
            dg::store_frag16x32<T, N, true, true>(y, M, r0 + 16, c0 + 64, fc, c12a, c12b);
            """#,
        header: header, ensureRowContiguous: true)

    /// Each SIMD group loads one activation tile and reuses it across two adjacent column tiles.
    /// Each accumulator receives the original 16-wide products in ascending K order.
    private static let pairedKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_paired_k16",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int M = int(x_shape[0]);
            const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
            const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
            const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32, c0 = tx * (WN * 64) + (int(sg) % WN) * 64;
            if (r0 >= M || c0 >= N) return;
            const short2 fc = dg::coord(lane);
            const device T* ap = x + size_t(r0 + int(fc.y)) * K + int(fc.x);
            const device T* bp = w + size_t(c0 + int(fc.y)) * K + int(fc.x);
            vec<float, 8> c00a = 0.0f, c00b = 0.0f;
            vec<float, 8> c01a = 0.0f, c01b = 0.0f;
            vec<float, 8> c10a = 0.0f, c10b = 0.0f;
            vec<float, 8> c11a = 0.0f, c11b = 0.0f;
            vec<T, 8> a0;
            vec<T, 8> a1;
            vec<T, 8> b0a, b0b;
            vec<T, 8> b1a, b1b;
            _Pragma("clang loop unroll(disable)")
            for (int k = 0; k < K; k += 16) {
                dg::load_pair(b0a, b0b, bp + 0, 0 * K, 8 * K, 16 * K, 24 * K);
                dg::load_frag(a0, ap + 0, 0 * K, 8 * K);
                dg::mma<T>(c00a, c00b, a0, b0a, b0b);
                dg::load_frag(a1, ap + 0, 16 * K, 24 * K);
                dg::mma<T>(c10a, c10b, a1, b0a, b0b);
                dg::load_pair(b1a, b1b, bp + 0, 32 * K, 40 * K, 48 * K, 56 * K);
                dg::mma<T>(c01a, c01b, a0, b1a, b1b);
                dg::mma<T>(c11a, c11b, a1, b1a, b1b);
                ap += 16; bp += 16;
            }
            dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 0, c0 + 0, fc, c00a, c00b);
            dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 0, c0 + 32, fc, c01a, c01b);
            dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0 + 0, fc, c10a, c10b);
            dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0 + 32, fc, c11a, c11b);
            """#,
        header: header, ensureRowContiguous: true)

    private static let compactKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_compact_k16",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int M = int(x_shape[0]);
            const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
            const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
            const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32, c0 = tx * (WN * 32) + (int(sg) % WN) * 32;
            if (r0 >= M || c0 >= N) return;
            const short2 fc = dg::coord(lane);
            const device T* ap = x + size_t(r0 + int(fc.y)) * K + int(fc.x);
            const device T* bp = w + size_t(c0 + int(fc.y)) * K + int(fc.x);
            vec<float, 8> c00a = 0.0f, c00b = 0.0f;
            vec<float, 8> c10a = 0.0f, c10b = 0.0f;
            vec<T, 8> a0;
            vec<T, 8> a1;
            vec<T, 8> b0a, b0b;
            dg::load_pair(b0a, b0b, bp + 0, 0 * K, 8 * K, 16 * K, 24 * K);
            dg::load_frag(a0, ap + 0, 0 * K, 8 * K);
            dg::load_frag(a1, ap + 0, 16 * K, 24 * K);
            _Pragma("clang loop unroll(disable)")
            for (int k = 0; k < K - 16; k += 16) {
                dg::mma<T>(c00a, c00b, a0, b0a, b0b);
                dg::load_frag(a0, ap + 16, 0 * K, 8 * K);
                dg::mma<T>(c10a, c10b, a1, b0a, b0b);
                dg::load_frag(a1, ap + 16, 16 * K, 24 * K);
                dg::load_pair(b0a, b0b, bp + 16, 0 * K, 8 * K, 16 * K, 24 * K);
                ap += 16; bp += 16;
            }
            dg::mma<T>(c00a, c00b, a0, b0a, b0b);
            dg::mma<T>(c10a, c10b, a1, b0a, b0b);
            dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 0, c0 + 0, fc, c00a, c00b);
            dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0 + 0, fc, c10a, c10b);
            """#,
        header: header, ensureRowContiguous: true)

    /// Shape-specialized K16-refill 64x64 GEMM for odd-tile full-attention K/V (`N=1088, K=2304`), 0-ULP.
    private static let refillKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_refill",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int M = int(x_shape[0]);
            const int ty = (int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1));
            const int tx = int(threadgroup_position_in_grid.x) >> SWIZ;
            const int r0 = ty * 64 + int(sg / 2) * 32, c0 = tx * 64 + int(sg % 2) * 32;
            if (r0 >= M || c0 >= N) return;
            const short2 fc = dg::coord(lane);
            const size_t x0 = size_t(r0 + int(fc.y)) * K + size_t(fc.x);
            const size_t w0 = size_t(c0 + int(fc.y)) * K + size_t(fc.x);
            vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
            vec<T, 8> a0, a1, b0, b1;
            dg::load_pair(b0, b1, w + w0, 0, 8 * K, 16 * K, 24 * K);
            dg::load_pair(a0, a1, x + x0, 0, 8 * K, 16 * K, 24 * K);
            _Pragma("clang loop unroll(disable)")
            for (ushort k0 = 16; k0 < K; k0 += 16) {
                vec<T, 8> next0, next1;
                dg::load_pair(next0, next1, w + (w0 + k0), 0, 8 * K, 16 * K, 24 * K);
                dg::mma<T>(c00, c01, a0, b0, b1);
                dg::load_frag(a0, x + (x0 + k0), 0, 8 * K);
                dg::mma<T>(c10, c11, a1, b0, b1);
                dg::load_frag(a1, x + (x0 + k0), 16 * K, 24 * K);
                b0 = next0;
                b1 = next1;
            }
            dg::mma<T>(c00, c01, a0, b0, b1);
            dg::mma<T>(c10, c11, a1, b0, b1);
            dg::store_frag16x32<T, N, true, true>(y, M, r0, c0, fc, c00, c01);
            dg::store_frag16x32<T, N, true, true>(y, M, r0 + 16, c0, fc, c10, c11);
            """#,
        header: header, ensureRowContiguous: true)

    /// Single-dispatch grouped pp64x64 GEMM for sliding controller Q/K/V (`6592 + 1024 + 1024`), 0-ULP.
    private static let ppGrouped3Kernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_grouped3",
        inputNames: ["xq", "xk", "xv", "wq", "wk", "wv"], outputNames: ["yq", "yk", "yv"],
        source: #"""
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int M = int(xq_shape[0]);
            const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
            const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
            constexpr int TQ = NQ / 64, TK = NK / 64, TV = NV / 64, TTOT = TQ + TK + TV;
            if (ty * 64 >= M || tx >= TTOT) return;
            const int arm = (tx < TQ) ? 0 : ((tx < TQ + TK) ? 1 : 2);
            const int local_tx = (arm == 0) ? tx : ((arm == 1) ? (tx - TQ) : (tx - TQ - TK));
            const int N_use = (arm == 0) ? NQ : ((arm == 1) ? NK : NV);
            const device T* x = (arm == 0) ? xq : ((arm == 1) ? xk : xv);
            const device T* w = (arm == 0) ? wq : ((arm == 1) ? wk : wv);
            device T* y = (arm == 0) ? yq : ((arm == 1) ? yk : yv);
            const int r0 = ty * 64 + int(sg / 2) * 32, c0 = local_tx * 64 + int(sg % 2) * 32;
            if (r0 >= M || c0 >= N_use) return;
            const short2 fc = dg::coord(lane);
            const device T* ap = x + size_t(r0 + int(fc.y)) * K + int(fc.x);
            const device T* bp = w + size_t(c0 + int(fc.y)) * K + int(fc.x);
            const int ao0 = 0, ao1 = 8 * K, ao2 = 16 * K, ao3 = 24 * K;
            const int bo0 = 0, bo1 = 8 * K, bo2 = 16 * K, bo3 = 24 * K;
            vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
            vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
            dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
            dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
            _Pragma("clang loop unroll(disable)")
            for (int k0 = 0; k0 < K - 32; k0 += 32) {
                dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
                dg::mma<T>(c00, c01, a0, b0_0, b0_1);
                dg::load_frag(a0, ap + 16, ao0, ao1);
                dg::mma<T>(c10, c11, a1, b0_0, b0_1);
                dg::load_frag(a1, ap + 16, ao2, ao3);
                ap += 32; bp += 32;
                dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                dg::load_frag(a0, ap, ao0, ao1);
                dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                dg::load_frag(a1, ap, ao2, ao3);
            }
            dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
            dg::mma<T>(c00, c01, a0, b0_0, b0_1);
            dg::load_frag(a0, ap + 16, ao0, ao1);
            dg::mma<T>(c10, c11, a1, b0_0, b0_1);
            dg::load_frag(a1, ap + 16, ao2, ao3);
            dg::mma<T>(c00, c01, a0, b1_0, b1_1);
            dg::mma<T>(c10, c11, a1, b1_0, b1_1);
            if (arm == 0) {
                dg::store_frag16x32<T, NQ, true, true>(y, M, r0, c0, fc, c00, c01);
                dg::store_frag16x32<T, NQ, true, true>(y, M, r0 + 16, c0, fc, c10, c11);
            } else if (arm == 1) {
                dg::store_frag16x32<T, NK, true, true>(y, M, r0, c0, fc, c00, c01);
                dg::store_frag16x32<T, NK, true, true>(y, M, r0 + 16, c0, fc, c10, c11);
            } else {
                dg::store_frag16x32<T, NV, true, true>(y, M, r0, c0, fc, c00, c01);
                dg::store_frag16x32<T, NV, true, true>(y, M, r0 + 16, c0, fc, c10, c11);
            }
            """#,
        header: header, ensureRowContiguous: true)

    /// Grouped Q/K/V with the paired (`VAR 1`) or compact (`VAR 2`) K16 SIMD-group loops of the
    /// timed dense alternates: every accumulator takes the same 16-wide products in ascending K order.
    private static let grouped3AltKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_grouped3_alt",
        inputNames: ["xq", "xk", "xv", "wq", "wk", "wv"], outputNames: ["yq", "yk", "yv"],
        source: #"""
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int M = int(xq_shape[0]);
            const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
            const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
            constexpr int TQ = NQ / 64, TK = NK / 64, TV = NV / 64, TTOT = TQ + TK + TV;
            if (ty * 64 >= M || tx >= TTOT) return;
            const int arm = (tx < TQ) ? 0 : ((tx < TQ + TK) ? 1 : 2);
            const int local_tx = (arm == 0) ? tx : ((arm == 1) ? (tx - TQ) : (tx - TQ - TK));
            const int N_use = (arm == 0) ? NQ : ((arm == 1) ? NK : NV);
            const device T* x = (arm == 0) ? xq : ((arm == 1) ? xk : xv);
            const device T* w = (arm == 0) ? wq : ((arm == 1) ? wk : wv);
            device T* y = (arm == 0) ? yq : ((arm == 1) ? yk : yv);
            const int r0 = ty * 64 + ((VAR == 1) ? int(sg) : int(sg / 2)) * 32;
            const int c0 = local_tx * 64 + ((VAR == 1) ? 0 : int(sg % 2) * 32);
            if (r0 >= M || c0 >= N_use) return;
            const short2 fc = dg::coord(lane);
            const device T* ap = x + size_t(r0 + int(fc.y)) * K + int(fc.x);
            const device T* bp = w + size_t(c0 + int(fc.y)) * K + int(fc.x);
            #define INK2_G3_STORE(R, C, CA, CB) if (arm == 0) { dg::store_frag16x32<T, NQ, true, true>(y, M, (R), (C), fc, CA, CB); } else if (arm == 1) { dg::store_frag16x32<T, NK, true, true>(y, M, (R), (C), fc, CA, CB); } else { dg::store_frag16x32<T, NV, true, true>(y, M, (R), (C), fc, CA, CB); }
            vec<float, 8> c00a = 0.0f, c00b = 0.0f;
            vec<float, 8> c10a = 0.0f, c10b = 0.0f;
            vec<T, 8> a0;
            vec<T, 8> a1;
            vec<T, 8> b0a, b0b;
            if (VAR == 1) {
                vec<float, 8> c01a = 0.0f, c01b = 0.0f;
                vec<float, 8> c11a = 0.0f, c11b = 0.0f;
                vec<T, 8> b1a, b1b;
                _Pragma("clang loop unroll(disable)")
                for (int k = 0; k < K; k += 16) {
                    dg::load_pair(b0a, b0b, bp + 0, 0 * K, 8 * K, 16 * K, 24 * K);
                    dg::load_frag(a0, ap + 0, 0 * K, 8 * K);
                    dg::mma<T>(c00a, c00b, a0, b0a, b0b);
                    dg::load_frag(a1, ap + 0, 16 * K, 24 * K);
                    dg::mma<T>(c10a, c10b, a1, b0a, b0b);
                    dg::load_pair(b1a, b1b, bp + 0, 32 * K, 40 * K, 48 * K, 56 * K);
                    dg::mma<T>(c01a, c01b, a0, b1a, b1b);
                    dg::mma<T>(c11a, c11b, a1, b1a, b1b);
                    ap += 16; bp += 16;
                }
                INK2_G3_STORE(r0 + 0, c0 + 0, c00a, c00b)
                INK2_G3_STORE(r0 + 0, c0 + 32, c01a, c01b)
                INK2_G3_STORE(r0 + 16, c0 + 0, c10a, c10b)
                INK2_G3_STORE(r0 + 16, c0 + 32, c11a, c11b)
            } else {
                dg::load_pair(b0a, b0b, bp + 0, 0 * K, 8 * K, 16 * K, 24 * K);
                dg::load_frag(a0, ap + 0, 0 * K, 8 * K);
                dg::load_frag(a1, ap + 0, 16 * K, 24 * K);
                _Pragma("clang loop unroll(disable)")
                for (int k = 0; k < K - 16; k += 16) {
                    dg::mma<T>(c00a, c00b, a0, b0a, b0b);
                    dg::load_frag(a0, ap + 16, 0 * K, 8 * K);
                    dg::mma<T>(c10a, c10b, a1, b0a, b0b);
                    dg::load_frag(a1, ap + 16, 16 * K, 24 * K);
                    dg::load_pair(b0a, b0b, bp + 16, 0 * K, 8 * K, 16 * K, 24 * K);
                    ap += 16; bp += 16;
                }
                dg::mma<T>(c00a, c00b, a0, b0a, b0b);
                dg::mma<T>(c10a, c10b, a1, b0a, b0b);
                INK2_G3_STORE(r0 + 0, c0 + 0, c00a, c00b)
                INK2_G3_STORE(r0 + 16, c0 + 0, c10a, c10b)
            }
            #undef INK2_G3_STORE
            """#,
        header: header, ensureRowContiguous: true)

    private static let ppFastKernel = MLXFast.metalKernel(
        name: "inkling2_prefill_gemm_pp64x128",
        inputNames: ["x", "w"], outputNames: ["y"],
        source: #"""
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int M = int(x_shape[0]);
            const int ty = (SWIZ > 0) ? ((int(threadgroup_position_in_grid.y) << SWIZ) + (int(threadgroup_position_in_grid.x) & ((1 << SWIZ) - 1))) : int(threadgroup_position_in_grid.y);
            const int tx = (SWIZ > 0) ? (int(threadgroup_position_in_grid.x) >> SWIZ) : int(threadgroup_position_in_grid.x);
            const int r0 = ty * (WM * 32) + (int(sg) / WN) * 32, c0 = tx * (WN * 32) + (int(sg) % WN) * 32;
            if (r0 >= M || c0 >= N) return;
            const short2 fc = dg::coord(lane);
            const device T* ap = ALIGN_M ? (x + size_t(r0 + int(fc.y)) * K + int(fc.x)) : (x + size_t(r0) * K + int(fc.x));
            const int ao0 = ALIGN_M ? 0 : (min(r0 + int(fc.y), M - 1) - r0) * K;
            const int ao1 = ALIGN_M ? 8 * K : (min(r0 + int(fc.y) + 8, M - 1) - r0) * K;
            const int ao2 = ALIGN_M ? 16 * K : (min(r0 + int(fc.y) + 16, M - 1) - r0) * K;
            const int ao3 = ALIGN_M ? 24 * K : (min(r0 + int(fc.y) + 24, M - 1) - r0) * K;
            const device T* bp = ALIGN_N ? (w + size_t(c0 + int(fc.y)) * K + int(fc.x)) : (w + size_t(c0) * K + int(fc.x));
            const int bo0 = ALIGN_N ? 0 : (min(c0 + int(fc.y), N - 1) - c0) * K;
            const int bo1 = ALIGN_N ? 8 * K : (min(c0 + int(fc.y) + 8, N - 1) - c0) * K;
            const int bo2 = ALIGN_N ? 16 * K : (min(c0 + int(fc.y) + 16, N - 1) - c0) * K;
            const int bo3 = ALIGN_N ? 24 * K : (min(c0 + int(fc.y) + 24, N - 1) - c0) * K;
            vec<float, 8> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
            vec<T, 8> a0, a1, b0_0, b0_1, b1_0, b1_1;
            dg::load_pair(a0, a1, ap, ao0, ao1, ao2, ao3);
            dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
            _Pragma("clang loop unroll(disable)")
            for (int k0 = 0; k0 < K - 32; k0 += 32) {
                dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
                dg::mma<T>(c00, c01, a0, b0_0, b0_1);
                dg::load_frag(a0, ap + 16, ao0, ao1);
                dg::mma<T>(c10, c11, a1, b0_0, b0_1);
                dg::load_frag(a1, ap + 16, ao2, ao3);
                ap += 32; bp += 32;
                dg::load_pair(b0_0, b0_1, bp, bo0, bo1, bo2, bo3);
                dg::mma<T>(c00, c01, a0, b1_0, b1_1);
                dg::load_frag(a0, ap, ao0, ao1);
                dg::mma<T>(c10, c11, a1, b1_0, b1_1);
                dg::load_frag(a1, ap, ao2, ao3);
            }
            dg::load_pair(b1_0, b1_1, bp + 16, bo0, bo1, bo2, bo3);
            dg::mma<T>(c00, c01, a0, b0_0, b0_1);
            dg::load_frag(a0, ap + 16, ao0, ao1);
            dg::mma<T>(c10, c11, a1, b0_0, b0_1);
            dg::load_frag(a1, ap + 16, ao2, ao3);
            dg::mma<T>(c00, c01, a0, b1_0, b1_1);
            dg::mma<T>(c10, c11, a1, b1_0, b1_1);
            dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0, c0, fc, c00, c01);
            dg::store_frag16x32<T, N, ALIGN_M, ALIGN_N>(y, M, r0 + 16, c0, fc, c10, c11);
            """#,
        header: header, ensureRowContiguous: true)

    /// Ends with a newline: MLX appends the kernel signature right after it.
    static let header = #"""
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        namespace dg {
        using namespace metal;
        inline short2 coord(uint lane) {
            const short qid = short(lane >> 2);
            const short fm = (qid & 4) | short((lane >> 1) & 3);
            const short fn = short(((qid & 2) | short(lane & 1)) * 4);
            return short2(fn, fm);
        }
        template <typename T>
        inline void load_frag(thread vec<T, 8>& out, const device T* base, int o0, int o1) {
            const vec<T, 4> v0 = *(const device vec<T, 4>*)(base + o0);
            const vec<T, 4> v1 = *(const device vec<T, 4>*)(base + o1);
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; j++) { out[j] = v0[j]; out[4 + j] = v1[j]; }
        }
        template <typename T>
        inline void load_pair(
            thread vec<T, 8>& out0, thread vec<T, 8>& out1,
            const device T* base, int o0, int o1, int o2, int o3) {
            load_frag(out0, base, o0, o1);
            load_frag(out1, base, o2, o3);
        }
        template <typename AT>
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
        template <typename T, int N, bool ALIGN_M, bool ALIGN_N>
        inline void store_frag16x32(
            device T* y, int M, int r0, int c0, short2 fc,
            thread const vec<float, 8>& c0f, thread const vec<float, 8>& c1f) {
            if (ALIGN_M && ALIGN_N && (N % 4 == 0)) {
                device T* d0 = y + size_t(r0 + int(fc.y)) * N + (c0 + int(fc.x));
                _Pragma("clang loop unroll(full)") for (int i = 0; i < 2; i++) {
                    device T* dr = d0 + size_t(i * 8) * N;
                    vec<T, 4> o0, o1;
                    _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) {
                        o0[j] = static_cast<T>(c0f[i * 4 + j]);
                        o1[j] = static_cast<T>(c1f[i * 4 + j]);
                    }
                    *(device vec<T, 4>*)(dr) = o0;
                    *(device vec<T, 4>*)(dr + 16) = o1;
                }
            } else {
                _Pragma("clang loop unroll(full)") for (int i = 0; i < 2; i++) {
                    const int r = r0 + int(fc.y) + i * 8;
                    if (!ALIGN_M && r >= M) continue;
                    device T* dr = y + size_t(r) * N;
                    const int n0 = c0 + int(fc.x), n1 = n0 + 16;
                    if ((N % 4 == 0) && (ALIGN_N || n0 + 3 < N)) {
                        vec<T, 4> o0;
                        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) o0[j] = static_cast<T>(c0f[i * 4 + j]);
                        *(device vec<T, 4>*)(dr + n0) = o0;
                    } else {
                        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) if (n0 + j < N) dr[n0 + j] = static_cast<T>(c0f[i * 4 + j]);
                    }
                    if ((N % 4 == 0) && (ALIGN_N || n1 + 3 < N)) {
                        vec<T, 4> o1;
                        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) o1[j] = static_cast<T>(c1f[i * 4 + j]);
                        *(device vec<T, 4>*)(dr + n1) = o1;
                    } else {
                        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; j++) if (n1 + j < N) dr[n1 + j] = static_cast<T>(c1f[i * 4 + j]);
                    }
                }
            }
        }
        }  // namespace dg

        """#
}

extension Inkling2Diagnostics {
    /// Bench hook: runs `body` with the fixed-tile prefill GEMM on or off
    /// (when off, prefill products take the padded fixed-row MLX calls).
    public static func withPrefillGEMM<T>(_ enabled: Bool, _ body: () throws -> T) rethrows -> T {
        try Inkling2PrefillGEMM.$override.withValue(enabled, operation: body)
    }
}
