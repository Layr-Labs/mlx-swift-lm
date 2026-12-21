// Copyright © 2026 Eigen Labs.
//
// One-launch parallel WORDS-strided n-gram table gather for every decode,
// verify, and prefill window (`Qwen4ExpPLEShardGather.scaledValues`).
//
// Builds on the 9-group shard consolidation architecture (PR #74): the 128
// resident row shards are consolidated at load time into 9 contiguous groups
// (~1.4 GB each, one group at a time so peak transient overhead is 1 group and
// steady-state footprint is unchanged) and each shard module holds zero-copy
// views into its group. One single Metal launch binds all 9 groups (31 buffers)
// and dispatches `grid = (WORDS, n, 1)` so 32 lanes per row perform coalesced
// 32-bit packed loads and unpack 8 nibbles per thread directly into scaled
// bfloat16 output, with `prepare()` launch caching and bit-exact load-time
// verification against per-column gathers.
//
// Kill switches:
//   DARKBLOOM_QWEN4_PLE_GROUPED_GATHER=0  (disables consolidation + 1-launch)
//   DARKBLOOM_QWEN4_PLE_GROUPED_PREFILL=0 (keeps per-column gather on prefill)

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPLEGroupedGather {
    static let environmentKey = "DARKBLOOM_QWEN4_PLE_GROUPED_GATHER"
    static let prefillEnvironmentKey = "DARKBLOOM_QWEN4_PLE_GROUPED_PREFILL"

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static let prefillEnabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[prefillEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Maximum groups one launch binds: 9 * 3 = 27 buffers + idx + meta + ws + out = 31.
    static let maxGroups = 9

    static func partition(shards: Int, groups: Int) -> [Range<Int>] {
        let count = min(max(groups, 1), shards)
        guard count > 0 else { return [] }
        let base = shards / count
        let extra = shards % count
        var ranges: [Range<Int>] = []
        var start = 0
        for group in 0 ..< count {
            let size = base + (group < extra ? 1 : 0)
            ranges.append(start ..< start + size)
            start += size
        }
        return ranges
    }

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var kernels: [Int: MLXFast.MLXFastKernel] = [:]

    static func scaledKernel(groups: Int) -> MLXFast.MLXFastKernel {
        precondition(groups >= 1 && groups <= maxGroups, "PLE grouped gather \(groups)")
        return kernelLock.withLock {
            if let kernel = kernels[groups] { return kernel }
            let names = ["w", "s", "b"].flatMap { kind in (0 ..< groups).map { "\(kind)\($0)" } }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ple_grouped_gather_scaled_par_\(groups)",
                inputNames: ["idx", "meta", "ws"] + names,
                outputNames: ["out"],
                source: scaledSource(groups: groups),
                ensureRowContiguous: true)
            kernels[groups] = kernel
            return kernel
        }
    }

    struct LaunchKey: Hashable {
        let groups: Int
        let scalesDType: DType
        let words: Int
        let groupsCount: Int
        let groupSize: Int
        let n: Int
        let headEmbedDim: Int
    }

    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache: [LaunchKey: MLXFast.MLXFastKernel.Launch] =
        [:]

    static func preparedLaunch(
        groups: Int, scalesDType: DType, words: Int, groupsCount: Int, groupSize: Int,
        n: Int, headEmbedDim: Int
    ) -> MLXFast.MLXFastKernel.Launch {
        let key = LaunchKey(
            groups: groups, scalesDType: scalesDType, words: words,
            groupsCount: groupsCount, groupSize: groupSize, n: n, headEmbedDim: headEmbedDim)
        if let cached = launchLock.withLock({ launchCache[key] }) {
            return cached
        }
        // Acquire kernel strictly OUTSIDE launchLock to prevent lock nesting.
        let kernel = scaledKernel(groups: groups)
        let tgX = min(words, 64)
        let tgY = max(1, min(n, 256 / tgX))
        let built = kernel.prepare(
            template: [
                ("T", scalesDType), ("WORDS", words),
                ("GROUPS", groupsCount), ("GS", groupSize),
            ],
            grid: (words, n, 1),
            threadGroup: (tgX, tgY, 1),
            outputShapes: [[n, headEmbedDim]],
            outputDTypes: [scalesDType])
        launchLock.withLock {
            if launchCache.count < 128 {
                launchCache[key] = built
            }
        }
        return built
    }

    /// Parallel WORDS-strided 1-launch gather + dequant + weightScale multiply.
    /// `grid = (WORDS, n, 1)` -> 32 coalesced threads per row, each unpacking
    /// one 32-bit word (8 4-bit nibbles) from a single quantization group.
    static func scaledSource(groups: Int) -> String {
        let select = (0 ..< groups).map { k in
            let condition = k == groups - 1 ? "true" : "row < meta[\(k + 1)]"
            let keyword = k == 0 ? "if" : "else if"
            return
                "    \(keyword) (\(condition)) { w = w\(k); sc = s\(k); bi = b\(k); local = row - meta[\(k)]; }"
        }.joined(separator: "\n")
        return """
                const uint j = thread_position_in_grid.x;
                const uint n = thread_position_in_grid.y;
                const int64_t row = idx[int64_t(n)];
                const bool valid = row >= meta[0] && row < meta[\(groups)];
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
}

extension Qwen4ExpPLEShardGather {
    /// Copies resident shards into `Qwen4ExpPLEGroupedGather.maxGroups` contiguous
    /// groups one field at a time (`scales`, `biases`, `weight`), verifies each
    /// merged buffer and zero-copy slice alias before replacing the shard module's
    /// parameter, and clears replaced buffers out of MLX's cache and Metal
    /// residency sets before allocating the next chunk.
    func consolidate(_ shards: [Embedding]) -> [(
        weight: MLXArray, scales: MLXArray, biases: MLXArray
    )]? {
        guard shards.count == shardOffsets.count - 1, !shards.isEmpty, headEmbedDim > 0 else {
            return nil
        }
        var quantized: [QuantizedEmbedding] = []
        quantized.reserveCapacity(shards.count)
        var totalSourceBytes = 0
        for (index, shard) in shards.enumerated() {
            guard let q = shard as? QuantizedEmbedding, q.mode == .affine,
                q.globalScale == nil, let biases = q.biases,
                q.bits == 4, q.groupSize > 0, q.groupSize % 8 == 0,
                q.weight.ndim == 2, q.scales.ndim == 2, biases.shape == q.scales.shape,
                q.weight.dtype == .uint32, q.scales.dtype == .bfloat16,
                biases.dtype == .bfloat16,
                q.weight.dim(0) > 0, q.weight.dim(1) > 0, q.scales.dim(1) > 0,
                q.weight.dim(0) == shardOffsets[index + 1] - shardOffsets[index],
                q.scales.dim(0) == q.weight.dim(0),
                q.weight.dim(1) * 32 == headEmbedDim * q.bits,
                q.scales.dim(1) * q.groupSize == headEmbedDim,
                q.weight.size >= Self.minimumBoundElements,
                q.scales.size >= Self.minimumBoundElements,
                Self.isRowContiguous(q.weight), Self.isRowContiguous(q.scales),
                Self.isRowContiguous(biases)
            else { return nil }
            if let first = quantized.first {
                guard q.groupSize == first.groupSize,
                    q.weight.dim(1) == first.weight.dim(1),
                    q.scales.dim(1) == first.scales.dim(1)
                else { return nil }
            }
            totalSourceBytes += q.weight.nbytes + q.scales.nbytes + biases.nbytes
            quantized.append(q)
        }
        let weightCols = quantized[0].weight.dim(1)
        let scaleCols = quantized[0].scales.dim(1)
        let ranges = Qwen4ExpPLEGroupedGather.partition(
            shards: quantized.count, groups: Qwen4ExpPLEGroupedGather.maxGroups)
        let startedAt = DispatchTime.now().uptimeNanoseconds

        // Temporarily set `cacheLimit = 0` so `MetalAllocator::free` evicts replaced
        // shard buffers from `ResidencySets` immediately instead of pinning all ~12 GiB.
        let previousCacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 0
        Memory.clearCache()
        defer {
            Self.synchronizeDefaultStream()
            Memory.clearCache()
            Memory.cacheLimit = previousCacheLimit
        }

        let baselineActive = Memory.activeMemory
        var maxActive = baselineActive
        var groups: [(weight: MLXArray, scales: MLXArray, biases: MLXArray)] = []
        groups.reserveCapacity(ranges.count)
        for (groupIndex, range) in ranges.enumerated() {
            let members = Array(quantized[range])
            let rowsPerShard = members.map { $0.weight.dim(0) }
            let totalRows = rowsPerShard.reduce(0, +)
            guard
                let scales = Self.consolidateField(
                    group: groupIndex, key: "scales", members: members,
                    rowsPerShard: rowsPerShard, totalRows: totalRows, cols: scaleCols,
                    dtype: .bfloat16, maxActive: &maxActive, read: { $0.scales }),
                let biases = Self.consolidateField(
                    group: groupIndex, key: "biases", members: members,
                    rowsPerShard: rowsPerShard, totalRows: totalRows, cols: scaleCols,
                    dtype: .bfloat16, maxActive: &maxActive, read: { $0.biases! }),
                let weight = Self.consolidateField(
                    group: groupIndex, key: "weight", members: members,
                    rowsPerShard: rowsPerShard, totalRows: totalRows, cols: weightCols,
                    dtype: .uint32, maxActive: &maxActive, read: { $0.weight })
            else { return nil }
            groups.append((weight, scales, biases))
        }
        if totalSourceBytes >= Self.pleTrackedReleaseMinBytes {
            let snap = Memory.snapshot()
            let ms = Double(DispatchTime.now().uptimeNanoseconds - startedAt) / 1e6
            let mib = 1_048_576.0
            let msg = String(
                format: "[qwen4-ple-grouped-gather] consolidated %d groups (%.1f MiB): "
                    + "peakActiveDelta=%+.1f MiB, finalActiveDelta=%+.1f MiB, cache=%.1f MiB, %.0f ms\n",
                groups.count, Double(totalSourceBytes) / mib,
                Double(maxActive - baselineActive) / mib,
                Double(snap.activeMemory - baselineActive) / mib,
                Double(snap.cacheMemory) / mib, ms)
            FileHandle.standardError.write(Data(msg.utf8))
        }
        return groups
    }

    private static let pleTrackedReleaseMinBytes = 16 * 1_024 * 1_024

    private static func synchronizeDefaultStream() {
        _ = try? withError { error in
            Stream.defaultStream.synchronize()
            try error.check()
        }
    }

    private static func consolidateField(
        group: Int, key: String, members: [QuantizedEmbedding],
        rowsPerShard: [Int], totalRows: Int, cols: Int, dtype: DType,
        maxActive: inout Int, read: (QuantizedEmbedding) -> MLXArray
    ) -> MLXArray? {
        if members.count == 1 { return read(members[0]) }
        Memory.clearCache()
        let activeBefore = Memory.activeMemory
        func abort(_ reason: String, chunkBytes: Int = 0, snap: Memory.Snapshot = Memory.snapshot())
            -> MLXArray?
        {
            let mib = 1_048_576.0
            let msg = String(
                format: "[qwen4-ple-grouped-gather] aborted at group %d %@ (%@; chunk=%.1f MiB, "
                    + "activeDelta=%+.1f MiB, cache=%.1f MiB); per-column launches kept\n",
                group, key, reason, Double(chunkBytes) / mib,
                Double(snap.activeMemory - activeBefore) / mib, Double(snap.cacheMemory) / mib)
            FileHandle.standardError.write(Data(msg.utf8))
            return nil
        }

        let merged: MLXArray
        do {
            merged = try withError { error in
                let out = concatenated(members.map(read), axis: 0)
                try checkedEval(out)
                try error.check()
                return out
            }
        } catch {
            Memory.clearCache()
            return abort("eval failed: \(error)")
        }
        let chunkBytes = merged.nbytes
        maxActive = max(maxActive, Memory.activeMemory)
        let (rowBytes, rowOverflow) = cols.multipliedReportingOverflow(by: merged.itemSize)
        guard !rowOverflow, rowBytes > 0,
            merged.shape == [totalRows, cols], merged.dtype == dtype,
            Self.isRowContiguous(merged),
            let mergedBase = mlx_array_data_uint8(merged.ctx)
        else { return abort("merged layout mismatch", chunkBytes: chunkBytes) }

        var starts: [Int] = []
        starts.reserveCapacity(members.count)
        let views: [MLXArray]
        do {
            var cursor = 0
            var slices: [MLXArray] = []
            slices.reserveCapacity(members.count)
            for rows in rowsPerShard {
                starts.append(cursor)
                slices.append(merged[cursor ..< cursor + rows])
                cursor += rows
            }
            guard cursor == totalRows else {
                return abort("row sum mismatch", chunkBytes: chunkBytes)
            }
            try withError { error in
                try checkedEval(slices)
                Stream.defaultStream.synchronize()
                try error.check()
            }
            views = slices
        } catch {
            return abort("view eval failed: \(error)", chunkBytes: chunkBytes)
        }

        var expectedBases: [UnsafePointer<UInt8>] = []
        expectedBases.reserveCapacity(members.count)
        for i in 0 ..< members.count {
            let rows = rowsPerShard[i]
            let src = read(members[i])
            let view = views[i]
            let (byteOffset, overflow) = starts[i].multipliedReportingOverflow(by: rowBytes)
            guard !overflow else { return abort("offset overflow at \(i)", chunkBytes: chunkBytes) }
            let expected = mergedBase.advanced(by: byteOffset)
            guard view.shape == [rows, cols], view.dtype == dtype,
                Self.isRowContiguous(view), Self.isRowContiguous(src),
                let viewBase = mlx_array_data_uint8(view.ctx),
                let srcBase = mlx_array_data_uint8(src.ctx),
                viewBase == expected,
                Self.rowBytesEqual(srcBase, viewBase, row: 0, rowBytes: rowBytes),
                rows <= 2 || Self.rowBytesEqual(srcBase, viewBase, row: rows / 2, rowBytes: rowBytes),
                rows <= 1 || Self.rowBytesEqual(srcBase, viewBase, row: rows - 1, rowBytes: rowBytes)
            else { return abort("view check failed at \(i)", chunkBytes: chunkBytes) }
            expectedBases.append(expected)
        }

        for i in 0 ..< members.count {
            do {
                try members[i].update(
                    parameters: ModuleParameters.unflattened([key: views[i]]),
                    verify: [.noUnusedKeys, .shapeMismatch])
            } catch {
                return abort("update failed at \(i): \(error)", chunkBytes: chunkBytes)
            }
            guard mlx_array_data_uint8(read(members[i]).ctx) == expectedBases[i] else {
                return abort("pointer unchanged at \(i)", chunkBytes: chunkBytes)
            }
        }

        let (released, snap) = Self.drainReleasedShards(
            activeBefore: activeBefore, chunkBytes: chunkBytes)
        guard released else {
            return abort("replaced shards remained active", chunkBytes: chunkBytes, snap: snap)
        }
        return merged
    }

    private static func drainReleasedShards(
        activeBefore: Int, chunkBytes: Int
    ) -> (Bool, Memory.Snapshot) {
        Self.synchronizeDefaultStream()
        Memory.clearCache()
        var snap = Memory.snapshot()
        guard chunkBytes >= Self.pleTrackedReleaseMinBytes else { return (true, snap) }
        let targetActive = activeBefore + 1_048_576
        for attempt in 0 ..< 118 {
            guard snap.activeMemory > targetActive || snap.cacheMemory > 0 else { break }
            Thread.sleep(forTimeInterval: attempt < 20 ? 0.001 : 0.01)
            Memory.clearCache()
            snap = Memory.snapshot()
        }
        let maxExcess = max(chunkBytes / 4, Self.pleTrackedReleaseMinBytes)
        return (snap.activeMemory <= activeBefore + maxExcess && snap.cacheMemory <= maxExcess, snap)
    }

    private static func rowBytesEqual(
        _ lhs: UnsafePointer<UInt8>, _ rhs: UnsafePointer<UInt8>, row: Int, rowBytes: Int
    ) -> Bool {
        let (offset, overflow) = row.multipliedReportingOverflow(by: rowBytes)
        guard !overflow else { return false }
        return UnsafeBufferPointer(start: lhs.advanced(by: offset), count: rowBytes)
            .elementsEqual(UnsafeBufferPointer(start: rhs.advanced(by: offset), count: rowBytes))
    }

    static func groupedOperands(
        groups: [(weight: MLXArray, scales: MLXArray, biases: MLXArray)],
        shardOffsets: [Int],
        ranges: [Range<Int>]
    ) -> [MLXArray]? {
        guard groups.count == ranges.count, !groups.isEmpty,
            groups.count <= Qwen4ExpPLEGroupedGather.maxGroups
        else { return nil }
        var starts = ranges.map { Int64(shardOffsets[$0.lowerBound]) }
        starts.append(Int64(shardOffsets[ranges.last!.upperBound]))
        var w: [MLXArray] = []
        var s: [MLXArray] = []
        var b: [MLXArray] = []
        for group in groups {
            guard let bw = boundRows(group.weight),
                let bs = boundRows(group.scales),
                let bb = boundRows(group.biases)
            else { return nil }
            w.append(bw)
            s.append(bs)
            b.append(bb)
        }
        let meta = MLXArray(starts)
        eval(meta)
        return [meta] + w + s + b
    }
}
