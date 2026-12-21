// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 (qwen4_moe A3B) MoE prefill expert GEMMs on the tensor units, ON by
// default where the GPU has them (kill: `DARKBLOOM_QWEN4_MOE_NAX_GATEUP=0`).
// The sorted gather QMM of the 4-bit g64 affine expert banks with per-element
// arithmetic of our MLX fork's sorted NAX kernel (see
// Qwen4ExpNAXGateUpMetalSources). Kill switches for its parts:
//
//   DARKBLOOM_QWEN4_MOE_NAX_ROWMAP=0   gate/up reads the route sort's replicated token rows
//   DARKBLOOM_QWEN4_MOE_NAX_SWIGLU=0   gate/up writes [rows, 2n]; the compiled SwiGLU runs alone
//   DARKBLOOM_QWEN4_MOE_NAX_DOWN=0     the down projection keeps MLX's sorted gather QMM
//   DARKBLOOM_QWEN4_MOE_NAX_GATEUP_BM128=1   opt in: 128-row gate/up tiles for prompt
//                                       windows of at least 1024 tokens (off by default)
//
// The base schedule's build-time defaults are 64-row tiles, MLX's
// single-buffered K loop and tiles on the grid's x in groups of 32 (the
// measured best on sd2, 32K prefill +3.9 %). The opt-in
// `DARKBLOOM_QWEN4_MOE_NAX_GATEUP_BM128` environment switch selects the
// compiled 128-row schedule for wide gate/up windows; down and narrow
// windows keep 64 rows. A diagnostic build may pick another, with the same
// bits: `-Xswiftc -DQWEN4_NAX_DIAG_BM128` (128-row tiles),
// `-DQWEN4_NAX_DIAG_DB` (double-buffered weight tiles), `-DQWEN4_NAX_DIAG_GX0`
// (MLX's (column, tile) grid).
//
// Every kernel kind checks itself against the stock graph on real inputs
// the first time it runs in a process (every call in a
// `-DQWEN4_NAX_DIAG_CHECK_ALL` build): both are evaluated and compared bit
// for bit, and the stock result is returned; a mismatch disables that kind
// for the process (logged as `[qwen4-nax-moe] self-check MISMATCH`).
// Unavailable without the tensor units.

import Cmlx
import Foundation
import MLX
import MLXFast

public enum Qwen4ExpNAXGateUp {
    public struct Options: Equatable, Sendable, CustomStringConvertible {
        public var tileRows = 64
        public var doubleBuffer = false
        public var gridX = 0
        public var rowMap = false
        public var swiGLU = false
        public var down = false

        public init(
            tileRows: Int = 64, doubleBuffer: Bool = false, gridX: Int = 0,
            rowMap: Bool = false, swiGLU: Bool = false, down: Bool = false
        ) {
            self.tileRows = tileRows
            self.doubleBuffer = doubleBuffer
            self.gridX = gridX
            self.rowMap = rowMap
            self.swiGLU = swiGLU
            self.down = down
        }

        /// The default (sd2 M5 Ultra, A3B, 2048-token chunks, 32K prompt:
        /// 7332 -> 7620 tok/s; seg gx0 7604, db gx32 7577, no down 7538), its
        /// schedule the build's (`buildTileRows`, `buildDoubleBuffer`,
        /// `buildGridX`).
        public static let production = Options(
            tileRows: Qwen4ExpNAXGateUp.buildTileRows,
            doubleBuffer: Qwen4ExpNAXGateUp.buildDoubleBuffer,
            gridX: Qwen4ExpNAXGateUp.buildGridX, rowMap: true, swiGLU: true, down: true)

        public var description: String {
            "bm\(tileRows) \(doubleBuffer ? "db" : "seg") gx\(gridX)"
                + (rowMap ? " rowmap" : "") + (swiGLU ? " swiglu" : "") + (down ? " down" : "")
        }
    }

    /// Gate/up windows of at least this many prompt tokens use 128-row tiles
    /// when opted in (`promptTokens * topK / experts >= 32` at A3B's 8-of-256
    /// routing); narrower windows and the down projection keep
    /// `options.tileRows`.
    public static let wideGateUpMinimumPromptTokens = 1024

    static let wideGateUpEnvironmentFlag = "DARKBLOOM_QWEN4_MOE_NAX_GATEUP_BM128"

    /// Opt-in: only an `on` word enables the wide schedule; unset or an off
    /// word keeps the parent 64-row schedule.
    static func wideGateUpEnabled(environment: [String: String]) -> Bool {
        guard
            let raw = environment[wideGateUpEnvironmentFlag]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    static let wideGateUpEnabledByEnvironment = wideGateUpEnabled(
        environment: ProcessInfo.processInfo.environment)

    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var wideGateUpOverride: Bool?
    static var wideGateUp: Bool { wideGateUpOverride ?? wideGateUpEnabledByEnvironment }

    /// The gate/up schedule for a window of `promptTokens` prompt tokens.
    public static func gateUpOptions(forPromptTokens promptTokens: Int, _ options: Options)
        -> Options
    {
        guard wideGateUp, options.tileRows == 64, promptTokens >= wideGateUpMinimumPromptTokens
        else {
            return options
        }
        var wide = options
        wide.tileRows = 128
        return wide
    }

    // The base schedule constants are fixed at build time. A diagnostic build
    // overrides them with `-Xswiftc -D` flags (same bits).
    #if QWEN4_NAX_DIAG_BM128
    static let buildTileRows = 128
    #else
    static let buildTileRows = 64
    #endif
    #if QWEN4_NAX_DIAG_DB
    static let buildDoubleBuffer = true
    #else
    static let buildDoubleBuffer = false
    #endif
    #if QWEN4_NAX_DIAG_GX0
    static let buildGridX = 0
    #else
    static let buildGridX = 32
    #endif

    /// The self-check: `first` (each kind once per process) in production,
    /// `all` (every call) in a `-DQWEN4_NAX_DIAG_CHECK_ALL` build. `off` (the
    /// kernels' own results, unchecked) only through the tests' `checkOverride`.
    public enum Check: String, Sendable { case off, first, all }

    /// nil: unset; false: `0/false/no/off`; true otherwise.
    private static func flag(_ raw: String?) -> Bool? {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() else {
            return nil
        }
        return !["0", "false", "no", "off"].contains(raw)
    }

    /// The production options unless `DARKBLOOM_QWEN4_MOE_NAX_GATEUP` is
    /// off (nil); each part's kill switch turns off its own part.
    static func parse(_ env: [String: String]) -> Options? {
        if flag(env["DARKBLOOM_QWEN4_MOE_NAX_GATEUP"]) == false { return nil }
        var o = Options.production
        o.rowMap = flag(env["DARKBLOOM_QWEN4_MOE_NAX_ROWMAP"]) ?? o.rowMap
        o.swiGLU = flag(env["DARKBLOOM_QWEN4_MOE_NAX_SWIGLU"]) ?? o.swiGLU
        o.down = flag(env["DARKBLOOM_QWEN4_MOE_NAX_DOWN"]) ?? o.down
        return o
    }

    static let environmentOptions = parse(ProcessInfo.processInfo.environment)
    #if QWEN4_NAX_DIAG_CHECK_ALL
    static let buildCheck = Check.all
    #else
    static let buildCheck = Check.first
    #endif

    /// Tests only (nil: the environment's choice).
    @TaskLocal public static var optionsOverride: Options?
    @TaskLocal public static var checkOverride: Check?

    /// The options of this process (nil: off).
    public static var options: Options? { optionsOverride ?? environmentOptions }
    static var check: Check { checkOverride ?? buildCheck }

    /// The tensor units are there (our MLX fork's own gate: OS, GPU generation,
    /// no NO_NAX build). Test processes (XCTest loaded) use them only with
    /// `DARKBLOOM_QWEN4_NAX_DEVICE_TESTS=1`: unit-test hosts (Mac A) never run
    /// these kernels unless a test session opts in.
    public static let available: Bool = {
        #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        let testProcess = NSClassFromString("XCTestCase") != nil
        if testProcess,
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_NAX_DEVICE_TESTS"] != "1"
        {
            return false
        }
        return GPU.gemma4ExpertQMMDiagnostics().naxAvailable
        #else
        return false
        #endif
    }()

    /// The options when they apply here (switched on, tensor units, GPU
    /// default stream), else nil.
    public static var activeOptions: Options? {
        guard let options, available, NAXKernelEnablement.provenForHost(.qwen4MoEPrefillNAXGateUp),
            gpuStream(.default)
        else { return nil }
        return options
    }

    static func gpuStream(_ stream: StreamOrDevice) -> Bool {
        var device = mlx_device_new()
        defer { mlx_device_free(device) }
        var type = MLX_CPU
        return mlx_stream_get_device(&device, stream.ctx) == 0
            && mlx_device_get_type(&type, device) == 0 && type == MLX_GPU
    }

    // MARK: Self-check bookkeeping

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified = Set<String>()
    nonisolated(unsafe) private static var disabled = Set<String>()
    nonisolated(unsafe) private static var kernelCalls = [String: Int]()

    /// Kernel encodings per kind (graph encodings, not GPU completions).
    public static func calls(_ kind: String) -> Int {
        lock.withLock { kernelCalls[kind, default: 0] }
    }
    public static func isDisabled(_ kind: String) -> Bool {
        lock.withLock { disabled.contains(kind) }
    }

    /// Tests only: forget the verdicts and counters.
    public static func resetForTesting() {
        lock.withLock {
            verified.removeAll()
            disabled.removeAll()
            kernelCalls.removeAll()
        }
    }

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-nax-moe] \(message)\n".utf8))
    }

    /// The route MLX's own `gather_qmm` takes for `rows` sorted rows of
    /// `experts` experts: its sorted NAX kernel, or its gather QMV.
    public enum Route: String, Sendable { case sorted, gather }

    public static func route(rows: Int, experts: Int) -> Route {
        rows >= sortedRouteRows(experts: experts) ? .sorted : .gather
    }

    /// A self-check kind with the route class of its window, so a kind
    /// verified on one route never vouches for a window MLX runs on another.
    public static func key(_ kind: String, rows: Int, experts: Int) -> String {
        "\(kind) route=\(route(rows: rows, experts: experts).rawValue)"
    }

    /// The kernel's result once `kind` (keyed with the route class of `rows`
    /// sorted rows) has matched the stock graph bit for bit; the stock result
    /// while it is being checked, after it failed, and always off MLX's
    /// sorted route (the kernel is not even built there).
    public static func checked(
        _ kind: String, rows: Int, experts: Int, kernel: () -> MLXArray, stock: () -> MLXArray
    ) -> MLXArray {
        guard route(rows: rows, experts: experts) == .sorted else { return stock() }
        let kind = key(kind, rows: rows, experts: experts)
        let mode = check
        let (dead, known) = lock.withLock { (disabled.contains(kind), verified.contains(kind)) }
        if dead { return stock() }
        if mode == .off || (mode == .first && known) {
            lock.withLock { kernelCalls[kind, default: 0] += 1 }
            return kernel()
        }
        let got = kernel()
        let want = stock()
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(got, want)
        var mismatches = -1
        if got.shape == want.shape, got.dtype == want.dtype, got.dtype == .bfloat16 {
            mismatches = notEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
                .asType(.int32).sum().item(Int.self)
        }
        lock.withLock {
            kernelCalls[kind, default: 0] += 1
            if mismatches == 0 {
                verified.insert(kind)
            } else {
                disabled.insert(kind)
            }
        }
        if mismatches == 0 {
            if !known { log("self-check ok \(kind) shape=\(got.shape)") }
        } else {
            log(
                "self-check MISMATCH \(kind): \(mismatches)/\(want.size) elements differ"
                    + " (got \(got.shape) \(got.dtype), want \(want.shape) \(want.dtype)); disabled"
            )
        }
        return want
    }

    // MARK: Kernels

    private static let scan = MLXFast.metalKernel(
        name: "qwen4_moe_nax_tile_scan",
        inputNames: ["idx", "params"], outputNames: ["tiles", "tile_count"],
        source: MiMoV26NAXMetalSources.scanSource,
        header: MiMoV26NAXMetalSources.scanHeader + "\n", ensureRowContiguous: true)

    private static func makeKernel(tileRows: Int) -> MLXFast.MLXFastKernel {
        let header = Qwen4ExpNAXGateUpMetalSources.header
            .replacingOccurrences(
                of: "STEEL_CONST int kBM = 64;", with: "STEEL_CONST int kBM = \(tileRows);"
            )
            .replacingOccurrences(
                of: "STEEL_CONST int kWM = 2;", with: "STEEL_CONST int kWM = \(tileRows / 32);")
        return MLXFast.metalKernel(
            name: "qwen4_moe_nax_affine4_bm\(tileRows)",
            inputNames: ["x", "w", "scales", "biases", "tiles", "tile_count", "params", "row_map"],
            outputNames: ["y"], source: Qwen4ExpNAXGateUpMetalSources.source,
            header: MiMoV26NAXMetalSources.mlxHeader + "\n" + header + "\n",
            ensureRowContiguous: true)
    }

    private static let kernel64 = makeKernel(tileRows: 64)
    private static let kernel128 = makeKernel(tileRows: 128)

    /// The fewest sorted rows for which MLX's own `gather_qmm` takes its sorted
    /// NAX kernel, whose arithmetic these kernels reproduce: our MLX fork's
    /// `takes_sorted_rhs_route` (`M == 1 && B >= 16 && B / E >= 4`), i.e.
    /// `max(16, 4 E)` rows (1024 for A3B's 256 experts: windows of 128 tokens
    /// and more). Below it MLX runs its gather QMV, other arithmetic, so these
    /// kernels are not used there.
    public static func sortedRouteRows(experts: Int) -> Int { max(16, 4 * experts) }

    /// Whether `launch` takes these operands: bf16 activations, a flat uint32
    /// sorted index of at least `sortedRouteRows(experts:)` rows, 4-bit g64
    /// affine banks `[E <= 256, N, K / 8]` with bf16 scales and biases, K and N
    /// multiples of 64.
    public static func supports(
        x: MLXArray, ids: MLXArray, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray
    ) -> Bool {
        guard weight.ndim == 3, weight.dtype == .uint32 else { return false }
        let experts = weight.dim(0)
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        let rows = ids.size
        guard experts > 0, experts <= 256, n % 64 == 0, k % 64 == 0, n > 0, k > 0,
            scales.shape == [experts, n, k / 64], biases.shape == scales.shape,
            scales.dtype == .bfloat16, biases.dtype == .bfloat16,
            x.dtype == .bfloat16, x.dim(-1) == k,
            // MLX's sorted NAX route only (which also keeps every array past
            // the 8 elements that would be passed in constant memory).
            ids.ndim == 1, ids.dtype == .uint32, rows >= sortedRouteRows(experts: experts),
            rows <= Int(Int32.max) / 2
        else { return false }
        if let rowMap {
            return rowMap.shape == [rows] && rowMap.dtype == .uint32
                && x.size / k < Int(UInt32.max) && x.size < Int(Int32.max) * 64
        }
        return x.size == rows * k
    }

    /// `y[i] = x[row(i)] @ dequant(W[ids[i]]).T` for the sorted assignments i
    /// (row(i) = i, or rowMap[i] over token rows), as `[R, 1, N]`; with
    /// `swiGLU`, W is a fused [gate; up] bank of N = 2 n rows and the result is
    /// silu(gate) * up, `[R, 1, n]`. The caller checks `supports` and `available`.
    public static func launch(
        x: MLXArray, ids: MLXArray, rowMap: MLXArray?,
        weight: MLXArray, scales: MLXArray, biases: MLXArray,
        swiGLU: Bool, options: Options, stream: StreamOrDevice = .default
    ) -> MLXArray {
        let bm = options.tileRows
        precondition(bm == 64 || bm == 128)
        let experts = weight.dim(0)
        let n = weight.dim(1)
        let k = weight.dim(2) * 8
        let rows = ids.size
        precondition(!swiGLU || n % 128 == 0)
        let x2d = x.reshaped([-1, k])
        let maxTiles = (rows + bm - 1) / bm + min(experts, rows)
        let descriptors = scan(
            [ids, MLXArray([Int32(rows), Int32(experts), Int32(maxTiles)])],
            template: [("BM", bm), ("MAXE", 256)],
            grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
            outputShapes: [[maxTiles * 4], [1]], outputDTypes: [.uint32, .uint32],
            stream: stream)
        let colBlocks = n / 64
        let gx = options.gridX
        let grid =
            gx > 0
            ? (gx * 32, ((maxTiles + gx - 1) / gx) * colBlocks * 2, bm / 32)
            : (colBlocks * 32, maxTiles * 2, bm / 32)
        let outN = swiGLU ? n / 2 : n
        let kernel = bm == 128 ? kernel128 : kernel64
        let out = kernel(
            [
                x2d, weight, scales, biases, descriptors[0], descriptors[1],
                MLXArray([Int32(n), Int32(k)]), rowMap ?? ids,
            ],
            template: [
                ("T", x.dtype), ("DB", options.doubleBuffer), ("ROW_MAP", rowMap != nil),
                ("EPI", swiGLU), ("GX", gx),
            ],
            grid: grid, threadGroup: (32, 2, bm / 32),
            outputShapes: [[rows, 1, outN]], outputDTypes: [x.dtype], stream: stream)
        return out[0]
    }

    // MARK: Device self-test (diagnostic builds: -DQWEN4_NAX_DIAG_SELFTEST)

    /// Off in production. In a `-Xswiftc -DQWEN4_NAX_DIAG_SELFTEST` build
    /// the first MoE prefill call of a process with tensor units runs every
    /// kernel variant against MLX's sorted gather QMM (and the compiled
    /// SwiGLU) on that layer's real banks, bit for bit, before building its
    /// graph: random A3B routes (128, 300 and 2048 tokens; 300 tokens over 12
    /// experts) and the hand-built expert segments of TESTAUDIT's edge audit
    /// (qwen4-a3b/exactness-audit-batch 28649b08: runs of 63/64/65 ... 255/256/
    /// 257 rows around empty experts, experts 0 and 255, eight-row runs,
    /// 1,000 rows on one expert, four rows on every expert), padded to MLX's
    /// sorted-route minimum (`sortedRouteRows`). Each case logs one
    /// `[qwen4-nax-moe] selftest` line, then a summary. A diagnostic: it
    /// evaluates (a host sync) and its random inputs use their own keys, so the
    /// served outputs and the process random state are untouched.
    /// Tests run `selfTest` directly (`testQwen4MoENAXSelfTestPasses`).
    #if QWEN4_NAX_DIAG_SELFTEST
    public static let selfTestRequested = true
    #else
    public static let selfTestRequested = false
    #endif
    nonisolated(unsafe) private static var selfTestStarted = false

    public typealias SelfTestBank = (weight: MLXArray, scales: MLXArray, biases: MLXArray)

    /// The schedules the switches select, the production options last.
    static let selfTestSchedules: [Options] = [
        Options(), Options(tileRows: 128), Options(doubleBuffer: true), Options(gridX: 32),
        Options(tileRows: 128, doubleBuffer: true, gridX: 32), .production,
    ]

    /// (name, tokens, experts of a random top-8 route) or (name, segments:
    /// (expert, rows) in expert order; the experts not named are empty).
    /// Every case has at least `sortedRouteRows` (1024) rows, the windows
    /// these kernels serve: the segment layouts are padded with filler runs on
    /// unused experts (`padded`).
    enum SelfTestCase {
        case random(String, tokens: Int, experts: Int)
        case segments(String, [(Int, Int)])
    }

    static let selfTestCases: [SelfTestCase] = [
        .random("random T=128", tokens: 128, experts: 256),
        .random("random T=300", tokens: 300, experts: 256),
        .random("skewed T=300 E=12", tokens: 300, experts: 12),
        .random("random T=2048", tokens: 2048, experts: 256),
        .random("random T=4096", tokens: 4096, experts: 256),
        .random("random T=8192", tokens: 8192, experts: 256),
        .segments(
            "tile edges",
            [
                (0, 1), (3, 63), (4, 64), (5, 65), (17, 127), (18, 128), (19, 129),
                (100, 191), (101, 192), (102, 193), (200, 255), (201, 256), (202, 257), (255, 7),
            ]),
        .segments("eight rows", [(7, 8)]),
        .segments("eight rows on eight experts", (0 ..< 8).map { ($0 * 36, 1) }),
        .segments("one expert 1000 rows", [(42, 1_000)]),
        .segments("last expert", [(255, 129)]),
        .segments("every expert four rows", (0 ..< 256).map { ($0, 4) }),
    ]

    /// `segments` with 128-row filler runs on the highest unused experts
    /// (the last one shortened) until there are at least
    /// `sortedRouteRows(experts: 256)` rows, in expert order.
    static func padded(_ segments: [(Int, Int)]) -> [(Int, Int)] {
        let minimum = sortedRouteRows(experts: 256)
        var out = segments
        var total = segments.reduce(0) { $0 + $1.1 }
        let used = Set(segments.map(\.0))
        for expert in (0 ..< 256).reversed() where total < minimum && !used.contains(expert) {
            let rows = min(128, minimum - total)
            out.append((expert, rows))
            total += rows
        }
        return out.sorted { $0.0 < $1.0 }
    }

    /// Runs the self-test once per process when requested and the tensor
    /// units are there; nil when it does not run (now or already done),
    /// else (comparisons, mismatching comparisons).
    @discardableResult
    public static func runSelfTestOnce(
        gateUp: SelfTestBank, down: SelfTestBank, hidden: Int
    ) -> (comparisons: Int, failures: Int)? {
        guard selfTestRequested, available, gpuStream(.default) else { return nil }
        let first = lock.withLock { () -> Bool in
            if selfTestStarted { return false }
            selfTestStarted = true
            return true
        }
        guard first else { return nil }
        return selfTest(gateUp: gateUp, down: down, hidden: hidden)
    }

    static func mismatchCount(_ got: MLXArray, _ want: MLXArray) -> Int {
        guard got.shape == want.shape, got.dtype == want.dtype, got.dtype == .bfloat16 else {
            return -1
        }
        return notEqual(got.view(dtype: .uint16), want.view(dtype: .uint16))
            .asType(.int32).sum().item(Int.self)
    }

    static func selfTest(gateUp: SelfTestBank, down: SelfTestBank, hidden: Int)
        -> (comparisons: Int, failures: Int)
    {
        let started = Date()
        let inputDim = gateUp.weight.dim(2) * 8
        let experts = gateUp.weight.dim(0)
        var comparisons = 0
        var failures = 0
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        for (index, testCase) in selfTestCases.enumerated() {
            let key = MLXRandom.key(UInt64(53_000 + index))
            let keys = MLXRandom.split(key: key, into: 3)
            let name: String
            let tokens: Int
            let ids: MLXArray
            let rowMap: MLXArray
            switch testCase {
            case .random(let label, let count, let routed):
                name = label
                tokens = count
                let scores = MLXRandom.uniform(
                    0 ..< 1, [count, min(routed, experts)], key: keys[0])
                let flat = argSort(scores, axis: -1)[0..., ..<8].flattened()
                let order = argSort(flat)
                ids = flat[order].asType(.uint32)
                rowMap = order.floorDivide(8).asType(.uint32)
            case .segments(let label, let segments):
                name = label
                let expertOfRow = padded(segments).flatMap {
                    Array(repeating: UInt32($0.0), count: $0.1)
                }
                tokens = max(1, expertOfRow.count / 8 + 3)
                ids = MLXArray(expertOfRow)
                rowMap = MLXRandom.randInt(0 ..< Int32(tokens), [expertOfRow.count], key: keys[0])
                    .asType(.uint32)
            }
            let x = (MLXRandom.normal([tokens, inputDim], key: keys[1]) * 0.8).asType(.bfloat16)
            let rows = MLX.expandedDimensions(x[rowMap], axis: -2)
            func stock(_ input: MLXArray, _ bank: SelfTestBank) -> MLXArray {
                MLX.gatherQuantizedMM(
                    input, bank.weight, scales: bank.scales, biases: bank.biases,
                    lhsIndices: nil, rhsIndices: ids, transpose: true, groupSize: 64, bits: 4,
                    mode: .affine, sortedIndices: true)
            }
            let wantGateUp = stock(rows, gateUp)
            let wantActivated = compiledSiluProduct(
                wantGateUp[.ellipsis, ..<hidden], wantGateUp[.ellipsis, hidden...])
            let wantDown = stock(wantActivated, down)
            eval(x, ids, rowMap, rows, wantGateUp, wantActivated, wantDown)
            var caseComparisons = 0
            var bad: [String] = []
            for options in selfTestSchedules {
                var results: [(String, MLXArray, MLXArray)] = []
                for mapped in [false, true] {
                    let input = mapped ? x : rows
                    let map = mapped ? rowMap : nil
                    guard
                        supports(
                            x: input, ids: ids, rowMap: map, weight: gateUp.weight,
                            scales: gateUp.scales, biases: gateUp.biases)
                    else {
                        bad.append("\(options)\(mapped ? " rowmap" : ""): unsupported")
                        continue
                    }
                    for epilogue in [false, true] {
                        let got = launch(
                            x: input, ids: ids, rowMap: map, weight: gateUp.weight,
                            scales: gateUp.scales, biases: gateUp.biases, swiGLU: epilogue,
                            options: options)
                        results.append(
                            (
                                "\(options) gate/up\(mapped ? " rowmap" : "")\(epilogue ? " swiglu" : "")",
                                got, epilogue ? wantActivated : wantGateUp
                            ))
                    }
                }
                let gotDown = launch(
                    x: wantActivated, ids: ids, rowMap: nil, weight: down.weight,
                    scales: down.scales, biases: down.biases, swiGLU: false, options: options)
                results.append(("\(options) down", gotDown, wantDown))
                eval(results.map { $0.1 })
                for (label, got, want) in results {
                    caseComparisons += 1
                    let differing = mismatchCount(got, want)
                    if differing != 0 { bad.append("\(label): \(differing)/\(want.size)") }
                }
            }
            comparisons += caseComparisons
            failures += bad.count
            log(
                "selftest \(name) R=\(ids.size) T=\(tokens): "
                    + (bad.isEmpty
                        ? "\(caseComparisons)/\(caseComparisons) ok"
                        : "MISMATCH \(bad.count)/\(caseComparisons): \(bad.joined(separator: "; "))")
            )
        }
        let ms = Int(Date().timeIntervalSince(started) * 1000)
        log(
            "selftest done: \(selfTestCases.count) cases, \(comparisons) comparisons, "
                + "\(failures) mismatching, \(ms) ms")
        return (comparisons, failures)
    }
}
