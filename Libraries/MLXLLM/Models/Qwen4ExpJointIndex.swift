import Foundation
import MLX
import MLXLMCommon

/// The index side of a sparse attention layer for one to four requests in ONE
/// launch.
///
/// Request by request a layer norms and rotates the window's index queries,
/// writes its raw index keys and their positions into the request's history
/// and, where the window completes a block of four tokens, pools the block and
/// writes the result into the pooled history: up to five launches each, and the
/// last three one after the other in front of the scores, which read what they
/// write. (An image request keeps three position planes, which
/// `Qwen4ExpPooledKeyKernel` does not take: about fifteen launches there.)
/// Nothing here needs another launch's result: the pooled block takes the
/// window's own keys from the projection and the older ones from the history.
///
/// Every rounding is kept: `Qwen4ExpIndexQueryKernel`'s norm and rotation, and
/// `Qwen4ExpPooledKeyKernel`'s mean, norm and rotation with the plane that owns
/// each frequency. The histories are written in place, at and after each
/// request's committed length only. `matchesOps` compares every number of
/// requests and tokens with the separate operations at load.
///
/// Off unless `DARKBLOOM_QWEN4_JOINT_INDEX=1`.
final class Qwen4ExpJointIndex {
    static let requested =
        Qwen4ExpEnvironment.processSnapshot["DARKBLOOM_QWEN4_JOINT_INDEX"] == "1"

    static let maximumRequests = 4
    /// A window of up to four tokens completes at most one block.
    static let maximumLength = 4
    private static let heads = 4
    private static let headDim = 128
    private static let ratio = 4

    /// One request's histories: `[1, T, 128]`, `[1, T]` or `[3, 1, T]`, and
    /// `[1, T / 4, 128]`, each with room for the window.
    struct History {
        var keys: MLXArray
        var positions: MLXArray
        var pooled: MLXArray
        let offset: Int
    }

    private let norms: MLXArray
    private let eps: MLXArray
    private let invFreq: MLXArray
    private let planeOfFrequency: MLXArray
    private let rotaryDim: Int
    private let lock = NSLock()
    private var launches: [[Int]: MLXFast.MLXFastKernel.Launch] = [:]

    init?(_ attention: Qwen4ExpAttention) {
        let indexer = attention.indexer
        guard indexer.nHeads == Self.heads, indexer.kvHeads == 1,
            indexer.headDim == Self.headDim, indexer.compressRatio == Self.ratio,
            attention.pooledIncrementalDecode, !attention.overlayArmActive,
            Qwen4ExpIndexCapacity.isEnabled(), Device.defaultDevice().deviceType == .gpu,
            let rotation = attention.mrope.defaultRotation, rotation.rotaryDim >= 8,
            rotation.rotaryDim <= Self.headDim,
            rotation.rotaryDim & (rotation.rotaryDim - 1) == 0,
            rotation.invFreq.dtype == .float32,
            rotation.invFreq.shape == [rotation.rotaryDim / 2]
        else { return nil }
        let weights = [indexer.qLayerNorm.weight, indexer.kLayerNorm.weight]
        guard weights.allSatisfy({ $0.shape == [Self.headDim] && $0.dtype == .bfloat16 })
        else { return nil }
        norms = concatenated(weights)
        eps = MLXArray([indexer.qLayerNorm.eps, indexer.kLayerNorm.eps])
        invFreq = contiguous(rotation.invFreq)
        planeOfFrequency = contiguous(attention.mrope.planeOfFrequency)
        rotaryDim = rotation.rotaryDim
        eval(norms, invFreq, planeOfFrequency)
    }

    /// Gives every sparse attention layer its launch where the first layer's
    /// equals the separate operations; otherwise all keep those.
    static func install(_ attentions: [Qwen4ExpAttention]) {
        guard requested, let first = attentions.first else { return }
        let own = attentions.map { Qwen4ExpJointIndex($0) }
        let ok = own.allSatisfy { $0 != nil } && own[0]!.matchesOps(first)
        for (attention, index) in zip(attentions, own) { attention.jointIndex = ok ? index : nil }
        FileHandle.standardError.write(
            Data(
                "[qwen4-joint-index] load-time self-check: \(ok ? "ok" : "mismatched or declined (off)")\n"
                    .utf8))
    }

    // MARK: Append

    /// The index queries `[requests, 4, L, 128]` of every request's window,
    /// with each cache's histories and token count moved past it. `projected`
    /// `[requests, L, 5, 128]`; `positions` `[requests, L]` where a request
    /// carries its own (nil: text, counted from each offset). Nil, with nothing
    /// changed, where a request needs its own path: a history that must grow
    /// first, that is not pooled up to the window, or that is missing.
    func append(
        caches: [PagedLayerCache], offsets: [Int], projected: MLXArray, positions: MLXArray?
    ) -> MLXArray? {
        let length = projected.ndim == 4 ? projected.dim(1) : 0
        guard (1 ... Self.maximumRequests).contains(caches.count),
            (1 ... Self.maximumLength).contains(length), offsets.count == caches.count,
            projected.shape == [caches.count, length, Self.heads + 1, Self.headDim],
            projected.dtype == .bfloat16,
            positions.map({ $0.shape == [caches.count, length] && $0.dtype == .int32 }) ?? true,
            Set(caches.map { ObjectIdentifier($0) }).count == caches.count
        else { return nil }
        var histories: [History] = []
        histories.reserveCapacity(caches.count)
        for (cache, offset) in zip(caches, offsets) {
            guard cache.rows.count == 1, !cache.qwen4HasWriteFault, cache.aheadWindow == nil,
                offset >= Self.ratio
            else { return nil }
            if cache.qwen4IndexKeys == nil {
                _ = CBv2Qwen4IndexerBind.restore(cache, from: cache.rows[0])
            }
            guard
                CBv2Qwen4IndexerFrontier.covers(
                    offset, count: cache.qwen4IndexTokenCount, keys: cache.qwen4IndexKeys,
                    positions: cache.qwen4IndexPositionIds)
            else { return nil }
            Qwen4ExpPooledIndex.reconcileCommittedFrontier(
                cache: cache, committedTokens: offset, compressRatio: Self.ratio)
            let end = offset + length
            guard let keys = cache.qwen4IndexKeys, let stored = cache.qwen4IndexPositionIds,
                let pooled = cache.qwen4PooledIndexKeys,
                cache.qwen4PooledIndexBlocks == offset / Self.ratio,
                keys.ndim == 3, keys.dim(0) == 1, keys.dim(1) >= end,
                keys.dim(2) == Self.headDim, keys.dtype == .bfloat16,
                stored.shape == [1, stored.dim(-1)] || stored.shape == [3, 1, stored.dim(-1)],
                stored.dim(-1) >= end, stored.dtype == .int32,
                pooled.ndim == 3, pooled.dim(0) == 1, pooled.dim(1) >= end / Self.ratio,
                pooled.dim(2) == Self.headDim, pooled.dtype == .bfloat16
            else { return nil }
            histories.append(
                .init(keys: keys, positions: stored, pooled: pooled, offset: offset))
        }
        let (queries, written) = launch(
            histories, projected: projected,
            positions: positions
                ?? MLXArray(
                    offsets.flatMap { offset in (0 ..< length).map { Int32(offset + $0) } },
                    [caches.count, length]))
        Qwen4ExpJointIndexInvocation.record(requests: caches.count)
        CBv2WayCounts.took(.jointIndex, caches.count)
        for (cache, history) in zip(caches, written) {
            let end = history.offset + length
            cache.qwen4IndexKeys = history.keys
            cache.qwen4IndexPositionIds = history.positions
            cache.qwen4IndexTokenCount = end
            cache.qwen4PooledIndexKeys = history.pooled
            cache.qwen4PooledIndexBlocks = end / Self.ratio
        }
        return queries
    }

    private func launch(
        _ histories: [History], projected: MLXArray, positions: MLXArray
    ) -> (queries: MLXArray, histories: [History]) {
        let requests = histories.count
        let length = projected.dim(1)
        var meta: [Int32] = [Int32(length), Int32(requests), 0, 0]
        var pools = false
        for history in histories {
            let block = history.offset / Self.ratio
            let completes = (history.offset + length) / Self.ratio > block
            pools = pools || completes
            meta += [
                Int32(history.offset), completes ? Int32(block) : -1,
                history.positions.ndim == 3 ? 3 : 1, 0,
            ]
        }
        let unused = Self.maximumRequests - requests
        meta += [Int32](repeating: 0, count: 4 * unused)
        let groups = requests * length * (Self.heads + 1) + (pools ? requests : 0)
        let launch = lock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            let key = [requests, length, groups]
            if let cached = launches[key] { return cached }
            let built = Self.kernel.prepare(
                template: [("T", DType.bfloat16), ("ROT", rotaryDim)],
                grid: (32, 1, groups), threadGroup: (32, 1, 1),
                outputShapes: [[requests, Self.heads, length, Self.headDim], [1]],
                outputDTypes: [.bfloat16, .int32])
            launches[key] = built
            return built
        }
        let slots = histories + repeatElement(histories[0], count: unused)
        let results = launch(
            slots.map(\.keys) + slots.map(\.positions) + slots.map(\.pooled)
                + [
                    projected, positions, norms, eps, invFreq, planeOfFrequency, MLXArray(meta),
                ])
        // The launch's own result comes first: `depends` runs on the stream of
        // its first input, and an evaluated history has none. It would then run
        // on the thread's default stream instead of the engine's, and the layer
        // would wait for a switch between two command queues (0.1 ms each).
        let written = depends(
            inputs: [results[0]] + histories.flatMap { [$0.keys, $0.positions, $0.pooled] },
            dependencies: [results[1]])
        return (
            written[0],
            histories.enumerated().map { index, history in
                History(
                    keys: written[3 * index + 1], positions: written[3 * index + 2],
                    pooled: written[3 * index + 3], offset: history.offset)
            }
        )
    }

    // MARK: Load check

    /// Whether the launch gives the bits of the separate operations for one to
    /// four requests of one to four tokens: text and image histories (three
    /// planes that differ), windows that complete a block and that don't, and
    /// keys spread over 2^±12, so the order of a sum shows.
    func matchesOps(_ attention: Qwen4ExpAttention) -> Bool {
        (try? withError { fault -> Bool in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var checks: [MLXArray] = []
            var seed: UInt64 = 0x4a49_0000
            func random(_ shape: [Int]) -> MLXArray {
                seed += 2
                let spread = pow(
                    MLXArray(Float(2)),
                    MLXRandom.uniform(
                        low: Float(-12), high: Float(12), shape, key: MLXRandom.key(seed)))
                return (MLXRandom.normal(shape, key: MLXRandom.key(seed + 1)) * spread)
                    .asType(.bfloat16)
            }
            for requests in 1 ... Self.maximumRequests {
                for length in 1 ... Self.maximumLength {
                    var histories: [History] = []
                    var expected: [MLXArray] = []
                    let projected = random([requests, length, Self.heads + 1, Self.headDim])
                    var window: [Int32] = []
                    for request in 0 ..< requests {
                        let offset = 9 + 4 * request + (3 * request + length) % 4
                        let planes = (request + length) % 2 == 0 ? 3 : 1
                        let first = [131_068, 2_044, 7, 262_100][request]
                        let ids = (0 ..< planes).flatMap { plane in
                            (0 ..< 40).map { Int32(first + $0 * (plane + 1) + plane) }
                        }
                        let history = History(
                            keys: random([1, 40, Self.headDim]),
                            positions: MLXArray(ids, planes == 3 ? [3, 1, 40] : [1, 40]),
                            pooled: random([1, 10, Self.headDim]), offset: offset)
                        let own = (0 ..< length).map { Int32(first + 90 + offset + $0) }
                        window += own
                        expected += Self.reference(
                            history, projected: projected[request ..< request + 1],
                            positions: MLXArray(own, [1, length]), attention: attention)
                        histories.append(
                            .init(
                                keys: history.keys + 0, positions: history.positions + 0,
                                pooled: history.pooled + 0, offset: offset))
                    }
                    try checkedEval(
                        expected + histories.flatMap { [$0.keys, $0.positions, $0.pooled] })
                    let (queries, written) = launch(
                        histories, projected: projected,
                        positions: MLXArray(window, [requests, length]))
                    let got = written.enumerated().flatMap { request, history in
                        [
                            queries[request ..< request + 1], history.keys, history.positions,
                            history.pooled,
                        ]
                    }
                    for (a, b) in zip(got, expected) {
                        guard a.shape == b.shape, a.dtype == b.dtype else { return false }
                        checks.append(
                            a.dtype == .int32
                                ? all(a .== b)
                                : all(a.view(dtype: .uint16) .== b.view(dtype: .uint16)))
                    }
                }
            }
            try fault.check()
            try checkedEval(checks)
            return checks.allSatisfy { $0.item(Bool.self) }
        }) ?? false
    }

    /// One request's window through the separate operations: its queries
    /// `[1, 4, L, 128]`, keys, positions and pooled keys.
    private static func reference(
        _ history: History, projected: MLXArray, positions: MLXArray, attention: Qwen4ExpAttention
    ) -> [MLXArray] {
        let offset = history.offset
        let end = offset + projected.dim(1)
        let window = attention.indexerWindow(projected: projected, positions: positions)
        let keys = Qwen4ExpIndexCapacity.appendTokens(
            buffer: history.keys + 0, offset: offset, rows: window.rawKeys)
        let aligned = Qwen4ExpIndexCapacity.alignPositionRanks(
            stored: history.positions + 0, rows: positions)
        let stored = Qwen4ExpIndexCapacity.appendPositions(
            buffer: aligned.stored, offset: offset, rows: aligned.rows)
        let pooled = history.pooled + 0
        if end / ratio > offset / ratio {
            pooled[0..., offset / ratio ..< end / ratio, 0...] =
                Qwen4ExpGatheredQSA.poolCompletedIndexKeys(
                    indexKeys: keys, indexPositionIds: stored, compressRatio: ratio,
                    indexKeyNorm: { attention.indexer.kLayerNorm($0) },
                    applyIndexRope: { states, positions in
                        attention.mrope.apply(
                            queries: states, keys: states, positionIds: positions
                        ).0
                    }, startBlock: offset / ratio, stopBlock: end / ratio)
        }
        return [window.queries!.transposed(0, 2, 1, 3), keys, stored, pooled]
    }

    // MARK: Kernel

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_joint_index" + Qwen4ExpShortCode.suffix,
        inputNames: ["keys0", "keys1", "keys2", "keys3", "ids0", "ids1", "ids2", "ids3"]
            + ["pooled0", "pooled1", "pooled2", "pooled3"]
            + ["x", "positions", "norms", "eps", "inv_freq", "plane_of", "meta"],
        outputNames: ["y", "fence"],
        source: Qwen4ExpShortCode.rolled(
            """
            constexpr int D = 128;
            constexpr int N_READS = 4;
            constexpr int HALF = ROT / 2;
            const int lane = int(thread_index_in_simdgroup);
            const int z = int(threadgroup_position_in_grid.z);
            const int L = meta[0], window = meta[1] * L * 5;
            // The window's rows (four query heads and the raw key), then a
            // completed block per request.
            const bool pooling = z >= window;
            const int r = pooling ? z - window : z / (5 * L);
            const int l = pooling ? 0 : (z / 5) % L;
            const int h = pooling ? 4 : z % 5;
            const int offset = meta[4 + 4 * r], block = meta[5 + 4 * r];
            const int planes = meta[6 + 4 * r];
            if (z == 0 && lane == 0) fence[0] = 1;
            if (pooling && block < 0) return;
            device T* keys = keys0;
            device T* pooled = pooled0;
            device int* ids = ids0;
            int64_t plane_stride = ids0_strides[0];
            switch (r) {
              case 1: keys = keys1; pooled = pooled1; ids = ids1; plane_stride = ids1_strides[0]; break;
              case 2: keys = keys2; pooled = pooled2; ids = ids2; plane_stride = ids2_strides[0]; break;
              case 3: keys = keys3; pooled = pooled3; ids = ids3; plane_stride = ids3_strides[0]; break;
              default: break;
            }
            const int64_t row = int64_t(r) * x_strides[0] + int64_t(h) * x_strides[2];
            const int64_t own_ids = int64_t(r) * positions_strides[0];
            if (h == 4 && !pooling) {
              for (int i = 0; i < N_READS; ++i) {
                const int d = lane * N_READS + i;
                keys[size_t(offset + l) * D + d] =
                    x[row + int64_t(l) * x_strides[1] + int64_t(d) * x_strides[3]];
              }
              if (lane < planes) {
                ids[int64_t(lane) * plane_stride + offset + l] =
                    positions[own_ids + int64_t(l) * positions_strides[1]];
              }
              return;
            }
            const int first = 4 * block;
            float values[N_READS];
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int i = 0; i < N_READS; ++i) {
                const int d = lane * N_READS + i;
                if (pooling) {
                  float sum = 0.0f;
                  for (int token = first; token < first + 4; ++token) {
                    const T key = token < offset
                        ? keys[size_t(token) * D + d]
                        : x[row + int64_t(token - offset) * x_strides[1]
                            + int64_t(d) * x_strides[3]];
                    sum = static_cast<float>(key) + sum;
                  }
                  values[i] = static_cast<float>(static_cast<T>(sum * 0.25f));
                } else {
                  values[i] = static_cast<float>(
                      x[row + int64_t(l) * x_strides[1] + int64_t(d) * x_strides[3]]);
                }
                const float squared = values[i] * values[i];
                total = squared + total;
              }
              total = 0.0f + total;
            }
            total = simd_sum(total);
            T normed[N_READS];
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const float mean = total * (1.0f / float(D));
              const float shifted = mean + eps[pooling ? 1 : 0];
              const float inv = metal::precise::rsqrt(shifted);
              for (int i = 0; i < N_READS; ++i) {
                const int d = lane * N_READS + i;
                const float n = values[i] * inv;
                const float scale = 1.0f + static_cast<float>(norms[(pooling ? D : 0) + d]);
                normed[i] = static_cast<T>(n * scale);
              }
            }
            const ushort partner_lane = ushort(HALF / N_READS);
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int i = 0; i < N_READS; ++i) {
                const int d = lane * N_READS + i;
                const T value = normed[i];
                const T other =
                    as_type<T>(simd_shuffle_xor(as_type<ushort>(value), partner_lane));
                T result = value;
                if (d < ROT) {
                  const int f = d < HALF ? d : d - HALF;
                  int id;
                  if (pooling && first < offset) {
                    id = ids[int64_t(planes == 3 ? plane_of[f] : 0) * plane_stride + first];
                  } else {
                    const int at = pooling ? first - offset : l;
                    id = positions[own_ids + int64_t(at) * positions_strides[1]];
                  }
                  const float angle = static_cast<float>(id) * inv_freq[f];
                  const T c = static_cast<T>(metal::precise::cos(angle));
                  const T s = static_cast<T>(metal::precise::sin(angle));
                  const T partner = d < HALF ? static_cast<T>(-other) : other;
                  const T first_term = value * c;
                  const T second_term = partner * s;
                  result = first_term + second_term;
                }
                if (pooling) {
                  pooled[size_t(block) * D + d] = result;
                } else {
                  y[size_t((r * 4 + h) * L + l) * D + d] = result;
                }
              }
            }
            """, loops: 5, unrolled: [3]),
        ensureRowContiguous: false,
        mutableInputs: ["keys0", "keys1", "keys2", "keys3", "ids0", "ids1", "ids2", "ids3"]
            + ["pooled0", "pooled1", "pooled2", "pooled3"])
}

/// Launches by number of requests (index 0: none).
enum Qwen4ExpJointIndexInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var launches: [Int] = Array(
        repeating: 0, count: Qwen4ExpJointIndex.maximumRequests + 1)

    static func record(requests: Int) { lock.withLock { launches[requests] += 1 } }
    static func snapshot() -> [Int] { lock.withLock { launches } }
}
