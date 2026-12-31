import Foundation
import MLX
import MLXLMCommon

/// The pooled index key of a completed QSA block in ONE launch. A decode or
/// verify window that completes a four-token block takes the FP32 mean of its
/// raw keys, `k_layernorm` and the default M-RoPE at the block's first
/// position (`Qwen4ExpGatheredQSA.poolCompletedIndexKeys`): about fifteen
/// small launches a layer for every request. This keeps each rounding of that
/// chain: the FP32 sum in token order, the mean cast to the key dtype, then
/// `Qwen4ExpIndexQueryKernel`'s norm and rotation. One text plane, keys of 128
/// values and one to four blocks; prompts keep the op chain. Compared with it
/// at load on the model's own norm.
enum Qwen4ExpPooledKeyKernel {
    /// `1`, `true`, `yes` or `on` takes the kernel; anything else keeps the op chain.
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_POOLED_KEY_KERNEL"

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }

    static let enabledByEnvironment = enabled(environment: Qwen4ExpEnvironment.snapshot)
    nonisolated(unsafe) private static var verified: Set<DType> = []
    /// Tests only (nil: the environment's choice and the load check).
    @TaskLocal static var enabledOverride: Bool?

    static let maximumBlocks = 4

    /// What the op chain's norm and rotation closures read.
    struct Source {
        let weight: MLXArray
        let eps: Float
        let invFreq: MLXArray
        let rotaryDim: Int
    }

    private struct LaunchKey: Hashable {
        let dtype: DType
        let rotaryDim: Int
        let blocks: Int
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    static func isActive(_ dtype: DType) -> Bool {
        if let enabledOverride { return enabledOverride }
        return enabledByEnvironment && lock.withLock { verified.contains(dtype) }
    }

    /// `indexKeys [1, T, 128]`, `positions [1, T]`; nil where not covered.
    static func apply(
        indexKeys: MLXArray, positions: MLXArray, source: Source, compressRatio: Int,
        startBlock: Int, stopBlock: Int
    ) -> MLXArray? {
        let dtype = indexKeys.dtype
        let blocks = stopBlock - startBlock
        guard compressRatio == 4, (1 ... maximumBlocks).contains(blocks), startBlock >= 0,
            indexKeys.ndim == 3, indexKeys.dim(0) == 1, indexKeys.dim(2) == 128,
            stopBlock * 4 <= indexKeys.dim(1),
            // MLX binds arrays under eight values as constants; a history is
            // always longer once a block follows another.
            positions.ndim == 2, positions.dim(0) == 1, positions.dim(1) >= 8,
            stopBlock * 4 <= positions.dim(1),
            [.int32, .int64, .uint32].contains(positions.dtype),
            source.weight.shape == [128], source.invFreq.dtype == .float32,
            source.rotaryDim >= 8, source.rotaryDim <= 128,
            source.rotaryDim & (source.rotaryDim - 1) == 0,
            source.invFreq.shape == [source.rotaryDim / 2],
            dtype == .bfloat16 || dtype == .float16,
            Device.defaultDevice().deviceType == .gpu, isActive(dtype)
        else { return nil }
        let key = LaunchKey(dtype: dtype, rotaryDim: source.rotaryDim, blocks: blocks)
        let launch = lock.withLock {
            if let cached = launches[key] { return cached }
            let built = kernel.prepare(
                template: [("T", dtype), ("ROT", source.rotaryDim)],
                grid: (32, 1, blocks), threadGroup: (32, 1, 1),
                outputShapes: [[1, blocks, 128]], outputDTypes: [dtype])
            launches[key] = built
            return built
        }
        return launch([
            indexKeys, source.weight, Qwen4ExpRMSNormKernel.cachedScalar(source.eps), positions,
            source.invFreq, MLXArray([Int32(startBlock)]),
        ])[0]
    }

    /// Whether the kernel itself gives the op chain's bits on `attention`'s own
    /// norm and rotation, for one to four blocks at positions up to 262K. False
    /// where it declines a case or an evaluation fails: the op chain is never
    /// compared with itself.
    static func matchesOps(_ attention: Qwen4ExpAttention, source: Source) -> Bool {
        let dtype = source.weight.dtype
        return
            (try? withError { error -> Bool in
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                var checks: [MLXArray] = []
                for (index, first) in [0, 2_044, 131_068, 262_112].enumerated() {
                    let seed = UInt64(0x504b_0000 + index * 4)
                    // Magnitudes spread over 2^±12, so the order of the sum shows.
                    let spread = pow(
                        MLXArray(Float(2)),
                        MLXRandom.uniform(
                            low: Float(-12), high: Float(12), [1, 32, 128],
                            key: MLXRandom.key(seed + 1)))
                    let normal = MLXRandom.normal([1, 32, 128], key: MLXRandom.key(seed))
                    let positions = MLXArray((0 ..< 32).map { Int32(first + $0) }, [1, 32])
                    for keys in [normal.asType(dtype), (normal * spread).asType(dtype)] {
                        for (start, stop) in [(0, 1), (5, 6), (6, 8), (1, 4), (4, 8)] {
                            guard
                                let fused = $enabledOverride.withValue(
                                    true,
                                    operation: {
                                        apply(
                                            indexKeys: keys, positions: positions, source: source,
                                            compressRatio: 4, startBlock: start, stopBlock: stop)
                                    })
                            else { return false }
                            let ops = Qwen4ExpGatheredQSA.poolCompletedIndexKeys(
                                indexKeys: keys, indexPositionIds: positions, compressRatio: 4,
                                indexKeyNorm: { attention.indexer.kLayerNorm($0) },
                                applyIndexRope: { states, positions in
                                    attention.mrope.apply(
                                        queries: states, keys: states, positionIds: positions
                                    ).0
                                }, startBlock: start, stopBlock: stop)
                            checks.append(
                                all(fused.view(dtype: .uint16) .== ops.view(dtype: .uint16)))
                        }
                    }
                }
                try error.check()
                try checkedEval(checks)
                return checks.allSatisfy { $0.item(Bool.self) }
            }) ?? false
    }

    /// Load-time bit check (`matchesOps`). A mismatch, a declined case or an
    /// error keeps the op chain.
    static func preCheck(_ attention: Qwen4ExpAttention?) {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu, let attention,
            attention.indexer.compressRatio == 4, let source = attention.pooledKeySource
        else { return }
        let dtype = source.weight.dtype
        if lock.withLock({ verified.contains(dtype) }) { return }
        let ok = matchesOps(attention, source: source)
        if ok { lock.withLock { _ = verified.insert(dtype) } }
        FileHandle.standardError.write(
            Data(
                "[qwen4-qsa-pooled-key] load-time self-check: \(ok ? "ok" : "mismatched or declined (off)")\n"
                    .utf8))
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_pooled_key",
        inputNames: ["x", "w", "eps", "pos", "inv_freq", "start"],
        outputNames: ["y"],
        source: """
            constexpr int D = 128;
            constexpr int N_READS = 4;
            constexpr int HALF = ROT / 2;
            const uint lane = thread_index_in_simdgroup;
            const uint block = threadgroup_position_in_grid.z;
            const int64_t first = (int64_t(start[0]) + int64_t(block)) * 4;
            float values[N_READS];
            float total = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int i = 0; i < N_READS; ++i) {
                const int64_t at = int64_t(int(lane) * N_READS + i) * x_strides[2];
                float sum = 0.0f;
                for (int t = 0; t < 4; ++t) {
                  sum = static_cast<float>(x[(first + t) * x_strides[1] + at]) + sum;
                }
                values[i] = static_cast<float>(static_cast<T>(sum * 0.25f));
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
              const float shifted = mean + eps[0];
              const float inv = metal::precise::rsqrt(shifted);
              for (int i = 0; i < N_READS; ++i) {
                const int idx = int(lane) * N_READS + i;
                const float n = values[i] * inv;
                const float scale = 1.0f + static_cast<float>(w[idx * w_strides[0]]);
                normed[i] = static_cast<T>(n * scale);
              }
            }
            const float p = static_cast<float>(pos[first * pos_strides[1]]);
            const ushort partner_lane = ushort(HALF / N_READS);
            device T* out = y + size_t(block) * D;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              for (int i = 0; i < N_READS; ++i) {
                const int d = int(lane) * N_READS + i;
                const T value = normed[i];
                const T other =
                    as_type<T>(simd_shuffle_xor(as_type<ushort>(value), partner_lane));
                if (d < ROT) {
                  const int f = d < HALF ? d : d - HALF;
                  const float angle = p * inv_freq[f * inv_freq_strides[0]];
                  const T c = static_cast<T>(metal::precise::cos(angle));
                  const T s = static_cast<T>(metal::precise::sin(angle));
                  const T partner = d < HALF ? static_cast<T>(-other) : other;
                  const T first_term = value * c;
                  const T second_term = partner * s;
                  out[d] = first_term + second_term;
                } else {
                  out[d] = value;
                }
              }
            }
            """,
        ensureRowContiguous: false)
}
