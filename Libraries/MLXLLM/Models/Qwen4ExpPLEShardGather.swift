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
    let headEmbedDim: Int
    /// nil when a column spans more than `maxWindow` shards.
    let windows: [Window]?

    private var layout: Layout?
    private var bound: [Bound] = []
    /// Shards that could not be bound, so a declined table is not rechecked.
    private var declined: [Token]?

    /// `columnRanges[c]` holds every row id column `c` can produce.
    init(shardOffsets: [Int], columnRanges: [Range<Int>], headEmbedDim: Int) {
        self.shardOffsets = shardOffsets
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
        let (layout, bound) = binding
        let columns = windows.count
        let rows = ids.size / columns
        let flat = ids.reshaped(rows * columns)
        var packed: [MLXArray] = []
        var affine: [MLXArray] = []
        packed.reserveCapacity(columns)
        affine.reserveCapacity(columns)
        for window in windows {
            let operands = bound[window.start ..< window.stop]
            let inputs: [MLXArray] =
                [flat, window.meta] + operands.map(\.weight) + operands.map(\.scales)
                + operands.map(\.biases)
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

    // MARK: Binding

    /// The bound shards, rebound in full when any shard changed since the
    /// last call (load time, or a weight update after it).
    private func bindings(_ shards: [Embedding]) -> (Layout, [Bound])? {
        guard !shards.isEmpty, shards.count == shardOffsets.count - 1 else { return nil }
        if let layout, bound.count == shards.count,
            zip(bound, shards).allSatisfy({ $0.token == Token($1) })
        {
            return (layout, bound)
        }
        let tokens = shards.map(Token.init)
        if declined == tokens { return nil }
        layout = nil
        bound = []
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
        layout = common
        bound = fresh
        declined = nil
        return (common, fresh)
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

    private static func isRowContiguous(_ array: MLXArray) -> Bool {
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
