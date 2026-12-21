// Copyright © 2026 Eigen Labs Inc.
//
// GPU row gather for a memory-resident Qwen4 n-gram table, ported from oMLX
// `ShardedEmbedding._windowed_lookup` / `_shard_gather_kernel` (jundot/omlx,
// qwen4_exp/language.py). The table is split into 128 row shards. The rows of
// one n-gram head fall in a few consecutive shards, so one kernel launch per
// head column picks each row's shard on the device and copies its packed
// row, scales and biases. One `dequantized` of the copied rows then gives the
// values each shard's own lookup gives, bit for bit, with no host sync.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// `DARKBLOOM_QWEN4_PLE_GPU_GATHER=0` restores the resident gather that
/// reads the n-gram ids on the host (one GPU sync per lookup).
public enum Qwen4ExpPLEGPUGather: Sendable {
    public static let envFlag = "DARKBLOOM_QWEN4_PLE_GPU_GATHER"

    public static func isEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !(raw == "0" || raw == "false" || raw == "no" || raw == "off")
    }
}

/// Process-wide count of resident n-gram lookups by path: the GPU gather or
/// the host-ID gather (kill switch, CPU device, or an unsupported layout).
public enum Qwen4ExpPLEResidentGatherInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var gpu = 0
    nonisolated(unsafe) private static var host = 0

    public struct Snapshot: Sendable, Equatable {
        public var gpu: Int
        public var host: Int

        public init(gpu: Int, host: Int) {
            self.gpu = gpu
            self.host = host
        }

        public var line: String { "pleResident gpu=\(gpu) host=\(host)" }
    }

    static func recordGPU() { lock.withLock { gpu += 1 } }
    static func recordHost() { lock.withLock { host += 1 } }

    public static func snapshot() -> Snapshot {
        lock.withLock { Snapshot(gpu: gpu, host: host) }
    }

    public static func resetForTesting() {
        lock.withLock {
            gpu = 0
            host = 0
        }
    }
}

/// The windowed gather over one sharded affine table.
final class Qwen4ExpPLEShardGather {
    /// Shards one launch may read: 3 buffers each plus the ids, the window
    /// metadata and 2 outputs stay within Metal's 31 buffer arguments.
    static let maxWindow = 9

    /// Fewer elements than this put an input in the constant address space,
    /// which the kernel cannot read past.
    static let minimumBoundElements = 8

    struct Layout: Equatable {
        let words: Int
        let groups: Int
        let groupSize: Int
        let bits: Int
        let scalesDType: DType
    }

    struct Window {
        let start: Int
        let stop: Int
        /// `[column, columns, offsets[start] ... offsets[stop]]`, int64.
        let meta: MLXArray

        var count: Int { stop - start }
    }

    /// The shard module and its weight handle (`Module.update` gives the
    /// weight a new handle), so a reloaded shard is bound again.
    struct Token: Equatable {
        let shard: ObjectIdentifier
        let weight: UnsafeMutableRawPointer?

        init(_ shard: Embedding) {
            self.shard = ObjectIdentifier(shard)
            self.weight = shard.weight.ctx.ctx
        }
    }

    /// Device operands of one shard. Each is the shard's array or a view of
    /// its leading rows at the same address: MLX adds every bound input's
    /// data size to a per-command-buffer count and commits the buffer past
    /// its cap, and a whole shard would end the buffer at every launch.
    struct Bound {
        let token: Token
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
    }

    let shardOffsets: [Int]
    let columnRanges: [Range<Int>]
    let headEmbedDim: Int
    /// nil when a column spans more than `maxWindow` shards.
    let windows: [Window]?

    private var layout: Layout?
    private var bound: [Bound] = []
    /// Pre-assembled `[window.meta, weights..., scales..., biases...]` per window
    /// matching `bound`, avoiding repeated per-column array allocations in `values`.
    private var windowOperandPrefixes: [[MLXArray]] = []
    /// Shards that could not be bound, so a declined table is not rechecked.
    private var declined: [Token]?

    struct Grouped {
        let groups: Int
        let tokens: [Token]
        /// `[meta, w0..., s0..., b0...]`, each group bound via `boundRows`.
        let operands: [MLXArray]
        /// Retaining full group arrays keeps `boundRows` base pointers alive.
        let backing: [(weight: MLXArray, scales: MLXArray, biases: MLXArray)]
    }
    private var grouped: Grouped?
    private(set) var groupedScaledChecked = false

    /// `columnRanges[c]` holds every row id column `c` can produce.
    init(shardOffsets: [Int], columnRanges: [Range<Int>], headEmbedDim: Int) {
        self.shardOffsets = shardOffsets
        self.columnRanges = columnRanges
        self.headEmbedDim = headEmbedDim
        self.windows = Self.makeWindows(shardOffsets: shardOffsets, columnRanges: columnRanges)
    }

    private static func makeWindows(shardOffsets: [Int], columnRanges: [Range<Int>]) -> [Window]? {
        var windows: [Window] = []
        for (column, range) in columnRanges.enumerated() {
            guard !range.isEmpty,
                let start = shard(containing: range.lowerBound, offsets: shardOffsets),
                let last = shard(containing: range.upperBound - 1, offsets: shardOffsets),
                last - start + 1 <= maxWindow
            else { return nil }
            let stop = last + 1
            let meta =
                [Int64(column), Int64(columnRanges.count)]
                + shardOffsets[start ... stop].map { Int64($0) }
            windows.append(Window(start: start, stop: stop, meta: MLXArray(meta)))
        }
        return windows
    }

    convenience init(tables: Qwen4ExpNGramTables) {
        self.init(
            shardOffsets: tables.shardOffsets,
            columnRanges: zip(tables.headOffsets, tables.headVocabSizes).map {
                $0 ..< ($0 + $1)
            },
            headEmbedDim: tables.headEmbedDim)
    }

    static func shard(containing row: Int, offsets: [Int]) -> Int? {
        guard offsets.count >= 2, row >= offsets[0], row < offsets[offsets.count - 1] else {
            return nil
        }
        var low = 0
        var high = offsets.count - 1
        while low + 1 < high {
            let mid = (low + high) / 2
            if offsets[mid] <= row { low = mid } else { high = mid }
        }
        return low
    }

    /// Bind every shard now (load time) so a forward never evaluates them.
    @discardableResult
    func prepare(shards: [Embedding]) -> Bool {
        // One evaluation of the whole table instead of one per bound array.
        eval(
            shards.compactMap { $0 as? QuantizedEmbedding }.flatMap {
                [$0.weight, $0.scales] + ($0.biases.map { [$0] } ?? [])
            })
        let wantGrouped =
            Qwen4ExpPLEGroupedGather.enabledByEnvironment && Self.scaledEnabledByEnvironment
            && windows != nil && Device.defaultDevice().deviceType == .gpu
        if wantGrouped, grouped == nil {
            if !bound.isEmpty || !windowOperandPrefixes.isEmpty || layout != nil || declined != nil {
                bound = []
                windowOperandPrefixes = []
                layout = nil
                scaledChecked = false
                groupedScaledChecked = false
                declined = nil
                Memory.clearCache()
            }
            if let groups = consolidate(shards) {
                let ranges = Qwen4ExpPLEGroupedGather.partition(
                    shards: shards.count, groups: Qwen4ExpPLEGroupedGather.maxGroups)
                if let operands = Self.groupedOperands(
                    groups: groups, shardOffsets: shardOffsets, ranges: ranges)
                {
                    grouped = Grouped(
                        groups: groups.count,
                        tokens: shards.map(Token.init),
                        operands: operands,
                        backing: groups)
                }
            }
        }
        return bindings(shards) != nil
    }

    /// The rows of `ids` (`[..., columns]`), dequantized to bfloat16
    /// `[rows * columns, headEmbedDim]`, or nil when this table or device
    /// cannot use the kernel (the caller then takes the host gather).
    func values(_ ids: MLXArray, shards: [Embedding]) -> MLXArray? {
        guard let windows, !windows.isEmpty, ids.ndim >= 1, ids.dim(-1) == windows.count,
            ids.size > 0, Device.defaultDevice().deviceType == .gpu,
            let binding = bindings(shards)
        else { return nil }
        let (layout, prefixes) = binding
        let columns = windows.count
        let rows = ids.size / columns
        let flat = ids.reshaped(rows * columns)
        var packed: [MLXArray] = []
        var affine: [MLXArray] = []
        packed.reserveCapacity(columns)
        affine.reserveCapacity(columns)
        for (window, prefix) in zip(windows, prefixes) {
            var inputs: [MLXArray] = []
            inputs.reserveCapacity(1 + prefix.count)
            inputs.append(flat)
            inputs.append(contentsOf: prefix)
            let outputs = Self.kernel(window: window.count)(
                inputs,
                template: [
                    ("T", layout.scalesDType), ("WORDS", layout.words),
                    ("GROUPS", layout.groups),
                ],
                grid: (rows, 1, 1),
                threadGroup: (min(rows, 64), 1, 1),
                outputShapes: [[rows, layout.words], [2, rows, layout.groups]],
                outputDTypes: [.uint32, layout.scalesDType])
            packed.append(outputs[0])
            affine.append(outputs[1])
        }
        let weight = stacked(packed, axis: 1).reshaped(rows * columns, layout.words)
        let pair = stacked(affine, axis: 2)
        return dequantized(
            weight,
            scales: pair[0].reshaped(rows * columns, layout.groups),
            biases: pair[1].reshaped(rows * columns, layout.groups),
            groupSize: layout.groupSize, bits: layout.bits, mode: .affine
        ).asType(.bfloat16)
    }

    // MARK: Scaled values (lit-fuse-002)

    /// `DARKBLOOM_QWEN4_PLE_GATHER_DEQUANT=0` keeps the gather, two stacks,
    /// `dequantized` and `* weightScale` as separate launches.
    static let scaledEnabledByEnvironment: Bool = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLE_GATHER_DEQUANT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }()

    /// Set by `prepareScaled` once the load-time probe matched `values * scale`.
    private(set) var scaledChecked = false

    /// `values(ids) * weightScale` reshaped to `[rows * columns, headEmbedDim]`,
    /// with each column's launch writing its dequantized, scaled bf16 rows
    /// directly (`scale * q + bias`, then `* weightScale`: `affine_dequantize`'s
    /// and `Multiply`'s expressions on the same bf16 operands). Nil where the
    /// probe did not pass or the layout is not 4-bit bf16.
    func scaledValues(_ ids: MLXArray, shards: [Embedding], weightScale: MLXArray) -> MLXArray? {
        guard scaledChecked else { return nil }
        if groupedScaledChecked,
            let fast = groupedScaledValues(ids, shards: shards, weightScale: weightScale)
        {
            return fast
        }
        return scaledValuesUnchecked(ids, shards: shards, weightScale: weightScale, probing: false)
    }

    /// One-launch grouped scaled gather for prefill windows when verified.
    func groupedPrefillScaledValues(
        _ ids: MLXArray, shards: [Embedding], weightScale: MLXArray
    ) -> MLXArray? {
        guard scaledChecked, groupedScaledChecked,
            Qwen4ExpPLEGroupedGather.prefillEnabledByEnvironment
        else { return nil }
        return groupedScaledValues(ids, shards: shards, weightScale: weightScale)
    }

    /// Parallel WORDS-strided 1-launch gather over the 9 consolidated groups.
    private func groupedScaledValues(
        _ ids: MLXArray, shards: [Embedding], weightScale: MLXArray
    ) -> MLXArray? {
        guard let grouped, let windows, ids.ndim >= 1, ids.dim(-1) == windows.count,
            ids.size > 0, Device.defaultDevice().deviceType == .gpu,
            weightScale.dtype == .bfloat16, weightScale.size == 1,
            let binding = bindings(shards), grouped.tokens.count == bound.count,
            zip(grouped.tokens, bound).allSatisfy({ $0 == $1.token })
        else { return nil }
        let layout = binding.0
        guard layout.bits == 4, layout.scalesDType == .bfloat16,
            layout.groupSize % 8 == 0,
            layout.words * 32 / layout.bits == headEmbedDim,
            layout.groups * layout.groupSize == headEmbedDim
        else { return nil }
        let flat = ids.reshaped(ids.size)
        let n = flat.dim(0)
        var inputs: [MLXArray] = []
        inputs.reserveCapacity(grouped.operands.count + 2)
        inputs.append(flat)
        inputs.append(grouped.operands[0])
        inputs.append(weightScale.reshaped(1))
        inputs.append(contentsOf: grouped.operands[1...])
        let launch = Qwen4ExpPLEGroupedGather.preparedLaunch(
            groups: grouped.groups, scalesDType: layout.scalesDType,
            words: layout.words, groupsCount: layout.groups, groupSize: layout.groupSize,
            n: n, headEmbedDim: headEmbedDim)
        return launch(inputs)[0]
    }

    private struct ScaledLaunchKey: Hashable {
        let windowCount: Int
        let scalesDType: DType
        let words: Int
        let groups: Int
        let groupSize: Int
        let rows: Int
        let headEmbedDim: Int
    }

    private static let scaledLaunchLock = NSLock()
    nonisolated(unsafe) private static var scaledLaunchCache:
        [ScaledLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private func scaledValuesUnchecked(
        _ ids: MLXArray, shards: [Embedding], weightScale: MLXArray, probing: Bool
    ) -> MLXArray? {
        guard Self.scaledEnabledByEnvironment, let windows, !windows.isEmpty, ids.ndim >= 1,
            ids.dim(-1) == windows.count, ids.size > 0,
            Device.defaultDevice().deviceType == .gpu,
            weightScale.dtype == .bfloat16, weightScale.size == 1,
            let binding = bindings(shards), probing || scaledChecked
        else { return nil }
        let (layout, prefixes) = binding
        guard layout.bits == 4, layout.scalesDType == .bfloat16,
            layout.words * 32 / layout.bits == headEmbedDim,
            layout.groups * layout.groupSize == headEmbedDim
        else { return nil }
        let columns = windows.count
        let rows = ids.size / columns
        let flat = ids.reshaped(rows * columns)
        var scaled: [MLXArray] = []
        scaled.reserveCapacity(columns)
        let scale = weightScale.reshaped(1)
        let tgX = min(layout.words, 64)
        let tgY = max(1, min(rows, 256 / tgX))
        for (window, prefix) in zip(windows, prefixes) {
            // `prefix` is [meta, weights..., scales..., biases...] (`bindings`).
            var inputs: [MLXArray] = []
            inputs.reserveCapacity(prefix.count + 2)
            inputs.append(flat)
            inputs.append(prefix[0])
            inputs.append(scale)
            inputs.append(contentsOf: prefix[1...])
            let key = ScaledLaunchKey(
                windowCount: window.count, scalesDType: layout.scalesDType,
                words: layout.words, groups: layout.groups, groupSize: layout.groupSize,
                rows: rows, headEmbedDim: headEmbedDim)
            let launch: MLXFast.MLXFastKernel.Launch
            if let cached = Self.scaledLaunchLock.withLock({ Self.scaledLaunchCache[key] }) {
                launch = cached
            } else {
                let k = Self.scaledKernel(window: window.count)
                let built = k.prepare(
                    template: [
                        ("T", layout.scalesDType), ("WORDS", layout.words),
                        ("GROUPS", layout.groups), ("GS", layout.groupSize),
                    ],
                    grid: (layout.words, rows, 1),
                    threadGroup: (tgX, tgY, 1),
                    outputShapes: [[rows, headEmbedDim]],
                    outputDTypes: [layout.scalesDType])
                Self.scaledLaunchLock.withLock {
                    if Self.scaledLaunchCache.count < 128 {
                        Self.scaledLaunchCache[key] = built
                    }
                }
                launch = built
            }
            let outputs = launch(inputs)
            scaled.append(outputs[0])
        }
        return stacked(scaled, axis: 1).reshaped(rows * columns, headEmbedDim)
    }

    /// Load time: compare the scaled launch with `values * weightScale` bit for
    /// bit on the first and last row of every column; enable it only on a match.
    @discardableResult
    func prepareScaled(shards: [Embedding], weightScale: MLXArray) -> Bool {
        scaledChecked = false
        groupedScaledChecked = false
        guard Self.scaledEnabledByEnvironment, let windows, !windows.isEmpty else { return false }
        let columns = windows.count
        var probe: [Int64] = []
        for edge in 0 ..< 2 {
            for window in windows {
                // Window meta holds `[column, columns, offsets...]`; take the
                // column's first and last bound rows.
                let offsets = window.meta.asArray(Int64.self)
                probe.append(edge == 0 ? offsets[2] : offsets[offsets.count - 1] - 1)
            }
        }
        let ids = MLXArray(probe).reshaped(2, columns)
        guard let reference = values(ids, shards: shards),
            let candidate = scaledValuesUnchecked(
                ids, shards: shards, weightScale: weightScale, probing: true)
        else { return false }
        let expected = (reference.reshaped(2 * columns, headEmbedDim) * weightScale)
            .view(dtype: .uint16)
        let same = all(expected .== candidate.view(dtype: .uint16)).item(Bool.self)
        scaledChecked = same
        if same, grouped != nil {
            groupedScaledChecked = groupedMatchesScaled(
                probe: probe, shards: shards, weightScale: weightScale)
            let message =
                "[qwen4-ple-grouped-gather] load-time self-check: "
                + (groupedScaledChecked ? "ok" : "mismatched (per-column launches kept)")
                + ", \(grouped?.groups ?? 0) groups\n"
            FileHandle.standardError.write(Data(message.utf8))
            Memory.clearCache()
        }
        return same
    }

    private func groupedMatchesScaled(
        probe: [Int64], shards: [Embedding], weightScale: MLXArray
    ) -> Bool {
        let columns = columnRanges.count
        guard columns > 0, probe.count % columns == 0 else { return false }
        var rows: [Int64] = probe
        var generator = SystemRandomNumberGenerator()
        for _ in 0 ..< 48 {
            rows += columnRanges.map { Int64(Int.random(in: $0, using: &generator)) }
        }
        for shard in 0 ..< (shardOffsets.count - 1) {
            for id in [shardOffsets[shard], shardOffsets[shard + 1] - 1] {
                guard let column = columnRanges.firstIndex(where: { $0.contains(id) }) else {
                    continue
                }
                var row = columnRanges.map { Int64($0.lowerBound) }
                row[column] = Int64(id)
                rows += row
            }
        }
        let ids = MLXArray(rows).reshaped(rows.count / columns, columns)
        guard
            let reference = scaledValuesUnchecked(
                ids, shards: shards, weightScale: weightScale, probing: true),
            let candidate = groupedScaledValues(ids, shards: shards, weightScale: weightScale)
        else { return false }
        eval(reference, candidate)
        return reference.shape == candidate.shape
            && all(reference.view(dtype: .uint16) .== candidate.view(dtype: .uint16))
                .item(Bool.self)
    }

    nonisolated(unsafe) private static var scaledKernels: [Int: MLXFast.MLXFastKernel] = [:]

    static func scaledKernel(window: Int) -> MLXFast.MLXFastKernel {
        precondition(window >= 1 && window <= maxWindow, "PLE shard window \(window)")
        return kernelLock.withLock {
            if let kernel = scaledKernels[window] { return kernel }
            let names = ["w", "s", "b"].flatMap { kind in (0 ..< window).map { "\(kind)\($0)" } }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ple_shard_gather_scaled_\(window)",
                inputNames: ["idx", "meta", "ws"] + names,
                outputNames: ["out"],
                source: scaledSource(window: window),
                ensureRowContiguous: true)
            scaledKernels[window] = kernel
            return kernel
        }
    }

    /// `source(window:)`'s row select, then `affine_dequantize`'s 4-bit loop
    /// (`out[i] = scale * d + bias`) and `Multiply` by the bf16 weight scale.
    /// A row outside the window gets zero scales and biases, as the copy
    /// path's zero rows dequantize to zero.
    static func scaledSource(window: Int) -> String {
        let select = (0 ..< window).map { k in
            let condition = k == window - 1 ? "true" : "row < meta[\(k + 3)]"
            let keyword = k == 0 ? "if" : "else if"
            return
                "    \(keyword) (\(condition)) { w = w\(k); sc = s\(k); bi = b\(k); local = row - meta[\(k + 2)]; }"
        }.joined(separator: "\n")
        return """
                const uint j = thread_position_in_grid.x;
                const uint n = thread_position_in_grid.y;
                const int64_t row = idx[int64_t(n) * meta[1] + meta[0]];
                const bool valid = row >= meta[2] && row < meta[\(window + 2)];
                const device uint32_t* w = w0;
                const device T* sc = s0;
                const device T* bi = b0;
                int64_t local = 0;
                if (valid) {
            \(select)
                }
                const uint32_t word = valid ? w[local * WORDS + int64_t(j)] : 0u;
                const int e0 = int(j) * 8;
                const int g = e0 / GS;
                const T scale = valid ? sc[local * GROUPS + g] : T(0.0f);
                const T bias = valid ? bi[local * GROUPS + g] : T(0.0f);
                const T weight_scale = ws[0];
                device T* dst = out + (size_t(n) * size_t(WORDS) + size_t(j)) * 8;
                {
                    #pragma clang fp reassociate(off)
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 8; ++i) {
                        const uint8_t d = uint8_t((word >> (4 * i)) & 0x0fu);
                        const T v = scale * d + bias;
                        dst[i] = v * weight_scale;
                    }
                }
            """
    }

    // MARK: Binding

    /// The bound shards, rebound in full when any shard changed since the
    /// last call (load time, or a weight update after it).
    private func bindings(_ shards: [Embedding]) -> (Layout, [[MLXArray]])? {
        guard let windows, !shards.isEmpty, shards.count == shardOffsets.count - 1 else {
            return nil
        }
        if let layout, bound.count == shards.count,
            zip(bound, shards).allSatisfy({ $0.token == Token($1) })
        {
            return (layout, windowOperandPrefixes)
        }
        let tokens = shards.map(Token.init)
        if declined == tokens { return nil }
        scaledChecked = false
        groupedScaledChecked = false
        layout = nil
        bound = []
        windowOperandPrefixes = []
        var common: Layout?
        var fresh: [Bound] = []
        fresh.reserveCapacity(shards.count)
        for (index, shard) in shards.enumerated() {
            guard
                let binding = bind(shard, rows: shardOffsets[index + 1] - shardOffsets[index]),
                common == nil || common == binding.0
            else {
                declined = tokens
                return nil
            }
            common = binding.0
            fresh.append(binding.1)
        }
        guard let common else { return nil }
        let prefixes: [[MLXArray]] = windows.map { window in
            let operands = fresh[window.start ..< window.stop]
            var arrays: [MLXArray] = []
            arrays.reserveCapacity(1 + operands.count * 3)
            arrays.append(window.meta)
            for op in operands { arrays.append(op.weight) }
            for op in operands { arrays.append(op.scales) }
            for op in operands { arrays.append(op.biases) }
            return arrays
        }
        layout = common
        bound = fresh
        windowOperandPrefixes = prefixes
        declined = nil
        return (common, prefixes)
    }

    private func bind(_ shard: Embedding, rows: Int) -> (Layout, Bound)? {
        guard let quantized = shard as? QuantizedEmbedding, quantized.mode == .affine,
            quantized.globalScale == nil, let biases = quantized.biases
        else { return nil }
        let weight = quantized.weight
        let scales = quantized.scales
        guard weight.ndim == 2, scales.ndim == 2, biases.shape == scales.shape,
            weight.dtype == .uint32, scales.dtype == biases.dtype,
            [DType.bfloat16, .float16, .float32].contains(scales.dtype),
            weight.dim(0) == rows, scales.dim(0) == rows,
            weight.dim(1) * 32 == headEmbedDim * quantized.bits,
            scales.dim(1) * quantized.groupSize == headEmbedDim
        else { return nil }
        let layout = Layout(
            words: weight.dim(1), groups: scales.dim(1), groupSize: quantized.groupSize,
            bits: quantized.bits, scalesDType: scales.dtype)
        guard let boundWeight = Self.boundRows(weight),
            let boundScales = Self.boundRows(scales),
            let boundBiases = Self.boundRows(biases)
        else { return nil }
        return (
            layout,
            Bound(
                token: Token(shard), weight: boundWeight, scales: boundScales,
                biases: boundBiases)
        )
    }

    /// The leading rows of `array` at its own address, or `array` itself
    /// when such a view would not alias it. nil when `array` is too small to
    /// bind in the device address space or is not row contiguous.
    static func boundRows(_ array: MLXArray) -> MLXArray? {
        guard array.size >= minimumBoundElements else { return nil }
        eval(array)
        guard isRowContiguous(array) else { return nil }
        let rows = (minimumBoundElements + array.dim(1) - 1) / array.dim(1)
        guard rows < array.dim(0) else { return array }
        let view = array[0 ..< rows]
        eval(view)
        guard isRowContiguous(view),
            let viewData = mlx_array_data_uint8(view.ctx),
            viewData == mlx_array_data_uint8(array.ctx)
        else { return array }
        return view
    }

    static func isRowContiguous(_ array: MLXArray) -> Bool {
        var result = false
        return _mlx_array_is_row_contiguous(&result, array.ctx) == 0 && result
    }

    // MARK: Kernel

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var kernels: [Int: MLXFast.MLXFastKernel] = [:]

    static func kernel(window: Int) -> MLXFast.MLXFastKernel {
        precondition(window >= 1 && window <= maxWindow, "PLE shard window \(window)")
        return kernelLock.withLock {
            if let kernel = kernels[window] { return kernel }
            let names = ["w", "s", "b"].flatMap { kind in (0 ..< window).map { "\(kind)\($0)" } }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ple_shard_gather_\(window)",
                inputNames: ["idx", "meta"] + names,
                outputNames: ["packed", "sb"],
                source: source(window: window),
                ensureRowContiguous: true)
            kernels[window] = kernel
            return kernel
        }
    }

    /// One thread per row. `meta` is `[column, columns, offsets...]`; a row
    /// outside the window (impossible for hashed ids) writes zeros.
    static func source(window: Int) -> String {
        let select = (0 ..< window).map { k in
            let condition = k == window - 1 ? "true" : "row < meta[\(k + 3)]"
            let keyword = k == 0 ? "if" : "else if"
            return
                "    \(keyword) (\(condition)) { w = w\(k); sc = s\(k); bi = b\(k); local = row - meta[\(k + 2)]; }"
        }.joined(separator: "\n")
        return """
                const uint n = thread_position_in_grid.x;
                const int64_t rows = threads_per_grid.x;
                const int64_t row = idx[int64_t(n) * meta[1] + meta[0]];
                const bool valid = row >= meta[2] && row < meta[\(window + 2)];
                const device uint32_t* w = w0;
                const device T* sc = s0;
                const device T* bi = b0;
                int64_t local = 0;
                if (valid) {
            \(select)
                }
                for (int j = 0; j < WORDS; ++j) {
                    packed[int64_t(n) * WORDS + j] = valid ? w[local * WORDS + j] : 0u;
                }
                for (int g = 0; g < GROUPS; ++g) {
                    sb[int64_t(n) * GROUPS + g] = valid ? sc[local * GROUPS + g] : T(0.0f);
                    sb[(rows + n) * GROUPS + g] = valid ? bi[local * GROUPS + g] : T(0.0f);
                }
            """
    }
}
