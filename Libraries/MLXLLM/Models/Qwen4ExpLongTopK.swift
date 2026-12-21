// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXFast
import MLXLMCommon

/// Replace only the selection from an existing batch of FP32 scores.
final class Qwen4ExpLongTopK: @unchecked Sendable {
    enum Arm: String, CaseIterable, Sendable {
        case wide, p4, simd, both
        var large: Bool { self == .p4 || self == .both }
        var shuffle: Bool { self == .simd || self == .both }
    }
    static let key = "DARKBLOOM_QWEN4_B3_LONG_TOPK"
    static let arm = Qwen4ExpEnvironment.snapshot[key].flatMap(Arm.init(rawValue:))
    @TaskLocal static var current: Window?
    private let lock = NSLock()
    private var generation: UInt = 0
    private var plan: (stream: StreamOrDevice, windows: [Int: Window])?

    static func allowed(
        _ width: Int, _ e: [String: String], wide: Bool, gpu: String, arch: String
    ) -> Bool {
        guard e[key].flatMap(Arm.init(rawValue:)) != nil,
            gpu == "Apple M5 Ultra", arch == "applegpu_g17d",
            e["DARKBLOOM_PREFIX_CACHE"] == "0", e["DARKBLOOM_PREFIX_CACHE_MEMORY"] == "0",
            e["DARKBLOOM_QWEN4_B3_GATEUP_REUSE"] == nil,
            e["DARKBLOOM_QWEN4_MTP_B3_DRAFT_TILE"] == nil,
            e["DARKBLOOM_QWEN4_MTP_B3_DRAFT_ARGMAX"] == nil,
            e["DARKBLOOM_QWEN4_QSA_BLOCK_BITMAP"] == nil,
            e["DARKBLOOM_QWEN4_SPARSE_BATCH_OPT"] == nil,
            e["DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE"] == (wide ? "1" : nil)
        else { return false }
        return width == 1 || (width == 2 && wide
            && e["DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH"] == "1"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] == "1"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"] == "5"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET"] == nil)
    }

    static let adaptiveKey = "DARKBLOOM_QWEN4_B3_ADAPTIVE_TOPK"
    static let traceKey = "DARKBLOOM_QWEN4_B3_ADAPTIVE_TOPK_TRACE"

    // Keep the original eligibility test separate. Only the exact sparse-batch
    // profile may supply implicit wide selection. Never infer it from an alias.
    static func allowedAdaptive(
        _ width: Int, _ e: [String: String], wide: Bool, gpu: String, arch: String
    ) -> Bool {
        guard (1 ... 2).contains(width), wide, gpu == "Apple M5 Ultra", arch == "applegpu_g17d",
            e[adaptiveKey] == "1", e[key] == "p4", e[traceKey] == nil || e[traceKey] == "1",
            e[Qwen4ExpSparseBatchOptimizations.environmentKey] == "all",
            e["DARKBLOOM_PREFIX_CACHE"] == "0", e["DARKBLOOM_PREFIX_CACHE_MEMORY"] == "0",
            e["DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK"] == "1",
            e["DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH"] == "1",
            e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] == "1",
            e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"] == "5"
        else { return false }
        return [
            "B3_GATEUP_REUSE", "MTP_B3_DRAFT_TILE", "MTP_B3_DRAFT_ARGMAX",
            "QSA_BLOCK_BITMAP", "QSA_B3_K_FIRST", "PLAIN_LONGCTX_STACK",
            "SPARSE_SELECT_WIDE", "MTP_COHORT_ROW_BUDGET", "GDN_MULTIROW_DEFERRED",
            "KERNEL_CHOICE_PINS", "HC_FOLD3_WIDTH", "B3_BLOCK_GATHER",
            "QSA_BATCHED_HEADPACK", "QSA_SCORE_STREAM",
        ].allSatisfy { e["DARKBLOOM_QWEN4_" + $0] == nil }
    }

    // A load probe must actually return the replacement arrays. Matching a
    // silent fallback against its own parent would give a vacuous pass.
    final class Witness: @unchecked Sendable {
        private let lock = NSLock()
        private var seen = Set<ObjectIdentifier>()
        private var calls = 0
        private var low = Int.max
        private var high = 0
        private var last: (MLXArray, MLXArray)?
        let probe: Bool
        init(probe: Bool) { self.probe = probe }

        func record(_ bank: ObjectIdentifier, _ p: Int, _ scores: MLXArray, _ ids: MLXArray) {
            lock.withLock {
                calls += 1
                seen.insert(bank)
                low = min(low, p)
                high = max(high, p)
                if probe { last = (scores, ids) }
            }
        }

        func returned(_ bank: ObjectIdentifier, _ p: Int, _ scores: MLXArray, _ ids: MLXArray) -> Bool {
            lock.withLock {
                guard let last else { return false }
                return calls == 1 && seen == [bank] && low == p && high == p
                    && last.0 === scores && last.1 === ids
            }
        }

        // Graph selection only. This gives no credit for gather, execution or commit.
        func summary(_ width: Int, banks: Set<ObjectIdentifier>) -> String {
            lock.withLock {
                let full = banks.count == 10 && calls == 10 && seen == banks
                return "[qwen4-b3-p4-v1] width=\(width) calls=\(calls) banks=\(seen.count)"
                    + " pmin=\(calls == 0 ? 0 : low) pmax=\(high) full=\(full ? 1 : 0)\n"
            }
        }
    }

    // N is a runtime argument. Keep the stage-one register path and the
    // existing 32-partition bound. Exclude ragged short rows and short B3.
    static func partitions(_ blocks: [Int], _ arm: Arm) -> Int? {
        guard blocks.count == 3, blocks.allSatisfy({ (8193 ... 98_304).contains($0) }),
            let n = blocks.max()
        else { return nil }
        let p = arm.large ? (n + 4095) / 4096 : Qwen4ExpDecodeSelector.topKPartitions(blocks: n)
        guard (2 ... 32).contains(p), n <= p * 4096 else { return nil }
        return p
    }

    // Generate fixed shuffle distances. Only rounds that cross a SIMD
    // group publish through threadgroup memory. All 1,024 threads rendezvous.
    static func sortTail() -> String {
        var text = """
            alignas(16) threadgroup uint exchange[512];
            uint value = tid < 512u ? sel_idx[tid] : 0u;

            """
        var spill = false
        var k = 2
        while k <= 512 {
            var j = k / 2
            while j > 0 {
                let peer: String
                if j < 32 {
                    peer = "metal::simd_shuffle(value, ushort(lane ^ \(j)u))"
                } else {
                    let buffer = spill ? "sel_idx" : "exchange"
                    spill.toggle()
                    text += "if (tid < 512u) { \(buffer)[tid] = value; }\n"
                    text += "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                    peer = "(tid < 512u ? \(buffer)[tid ^ \(j)u] : 0u)"
                }
                text += """
                    {
                        const uint other = \(peer);
                        const bool takeMin = ((tid & \(k)u) == 0u) == ((tid & \(j)u) == 0u);
                        value = takeMin ? metal::min(value, other) : metal::max(value, other);
                    }

                    """
                j /= 2
            }
            k *= 2
        }
        text += "if (tid < 512u) { indices[size_t(row) * 512u + tid] = int(value); }\n"
        return text + KernelScratch.clear("exchange hist sel_idx partial_a partial_b state out_count", width: 4)
    }

    static let sortedSource: String? = {
        let base = qwen4TwoStageTopKStage2Source
        let parts = base.components(separatedBy: "qsa_bitonic_sort_512_1024(sel_idx, tid);")
        guard parts.count == 2, parts[1].contains("row_out[tid] = int(sel_idx[tid]);"),
            parts[0].contains("const uint lane = tid & 31u;")
        else { return nil }
        return parts[0] + sortTail()
    }()

    static let sortedKernel: MLXFast.MLXFastKernel? = {
        guard let sortedSource else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_b3_topk_merge_simd",
            inputNames: ["stage1_keys", "stage1_indices"], outputNames: ["indices"],
            source: sortedSource, header: qwen4IndexerScoreHeader + qwen4TopK1024Header,
            ensureRowContiguous: true)
    }()

    static func reduce(
        _ scores: MLXArray, _ lengths: MLXArray, partitions p: Int, shuffle: Bool
    ) -> MLXArray? {
        let rows = scores.dim(1)
        let last = shuffle ? sortedKernel : qwen4TwoStageTopKStage2Kernel
        guard let last else { return nil }
        let local = Qwen4ExpWideSelect.topKStage1Kernel(
            [scores, lengths], grid: (p * 1024, rows, 1), threadGroup: (1024, 1, 1),
            outputShapes: [[1, rows, p * 512], [1, rows, p * 512]],
            outputDTypes: [.uint32, .uint32])
        guard local.count == 2 else { return nil }
        return last(
            [local[0], local[1]], grid: (1024 * rows, 1, 1), threadGroup: (1024, 1, 1),
            outputShapes: [[1, rows, 512]], outputDTypes: [.int32]).first
    }

    struct Window: @unchecked Sendable {
        let width: Int
        let arm: Arm
        let wide: Bool
        let banks: Set<ObjectIdentifier>
        var witness: Witness? = nil
        var live: (@Sendable () -> Bool)? = nil
        var trace = false

        func select(
            _ scores: MLXArray, _ input: Qwen4ExpBatchedSparseSelect.Operands,
            bank: ObjectIdentifier, wide: Bool
        ) -> MLXArray? {
            guard live?() != false, input.rows == 3, input.bindings == 4, input.queryTokens == width,
                input.dtype == .bfloat16, wide == self.wide, banks.contains(bank),
                scores.dtype == .float32, scores.ndim == 3,
                scores.shape3 == (1, 3 * width, input.maxBlocks),
                input.blocks.max() == input.maxBlocks,
                let p = Qwen4ExpLongTopK.partitions(input.blocks, arm),
                let selected = Qwen4ExpLongTopK.reduce(
                    scores, input.rowBlocks, partitions: p, shuffle: arm.shuffle)
            else { return nil }
            witness?.record(bank, p, scores, selected)
            return selected
        }
    }

    func withWindow<R>(_ ids: MLXArray, width: Int, _ body: () -> R) -> R {
        guard Self.arm != nil else { return body() }
        guard (1 ... 2).contains(width), ids.ndim == 2, ids.shape2 == (3, width),
            let prepared = lock.withLock({ plan?.stream == .default ? plan?.windows[width] : nil })
        else { return Self.$current.withValue(nil, operation: body) }
        if prepared.trace {
            var observed = prepared
            let seen = Witness(probe: false)
            observed.witness = seen
            let result = Self.$current.withValue(observed, operation: body)
            let line = seen.summary(width, banks: prepared.banks)
            FileHandle.standardError.write(Data(line.utf8))
            return result
        }
        return Self.$current.withValue(prepared, operation: body)
    }

    func prepare(_ layers: [Qwen4ExpDecoderLayer], _ config: Qwen4ExpTextConfiguration) {
        guard let arm = Self.arm else { return }
        let version = lock.withLock {
            generation &+= 1
            plan = nil
            return generation
        }
        let attention = layers.compactMap { $0.selfAttn }
        let banks = Set(attention.map { ObjectIdentifier($0) })
        guard Self.native(config), layers.count == 40, attention.count == 10,
            banks.count == 10, let wide = attention.first?.wideSparseSelect,
            attention.allSatisfy({ $0.batchedSparseRows && $0.batchedSparseSelect
                && $0.decodeSelector && $0.selectorV2 && $0.wideSparseSelect == wide }),
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpBatchedSparseSelect.verified(dtype: .bfloat16, rows: 3),
            !wide || Qwen4ExpWideSelect.verified(dtype: .bfloat16, bindings: 4)
        else { return }
        let stream = StreamOrDevice.default
        let e = Qwen4ExpEnvironment.snapshot
        let joint = e[Self.adaptiveKey] != nil || e[Self.traceKey] != nil
        if joint {
            guard arm == .p4, wide, config.layerTypes.count == 40,
                config.layerTypes.enumerated().allSatisfy({
                    $0.element == ($0.offset % 4 == 3 ? "qwen_sparse_attention" : "linear_attention")
                }),
                attention.allSatisfy({
                    $0.sparseBatchOptimizations == .all && $0.batchedSparseVerify
                        && Qwen4ExpNativeSparseGQA.activationType($0.qNorm.weight.dtype) == .bfloat16
                })
            else { return }
        }
        var windows = [Int: Window]()
        for width in 1 ... 2 {
            let gpu = Qwen4ExpInexactOptIn.gpuName
            let arch = GPU.deviceInfo().architecture
            let eligible = joint
                ? Self.allowedAdaptive(width, e, wide: wide, gpu: gpu, arch: arch)
                : Self.allowed(width, e, wide: wide, gpu: gpu, arch: arch)
            guard eligible, width == 1 || attention.allSatisfy({ $0.batchedSparseVerify })
            else { continue }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            guard Self.probe(width, arm: arm, wide: wide) else { continue }
            var window = Window(width: width, arm: arm, wide: wide, banks: banks)
            if joint {
                guard Self.adaptiveProbe(width) else { return }
                window.live = { [weak self] in
                    guard let self else { return false }
                    return self.lock.withLock {
                        self.generation == version && self.plan?.stream == .default
                    }
                }
                window.trace = e[Self.traceKey] == "1"
            }
            windows[width] = window
        }
        if joint && windows.count != 2 { return }
        let published = lock.withLock {
            guard generation == version, stream == .default else { return false }
            plan = (stream, windows)
            return true
        }
        if published && joint && e[Self.traceKey] == "1" {
            let line = "[qwen4-b3-p4-v1] load=passed widths=1,2 banks=10\n"
            FileHandle.standardError.write(Data(line.utf8))
        }
    }

    // Replay the real adaptive wide scorer twice on identical BF16 inputs.
    // Exercise ties, causal tails, ragged strides and the 32-partition cap.
    static func adaptiveProbe(_ width: Int) -> Bool {
        guard (1 ... 2).contains(width),
            Qwen4ExpBatchedSparseSelect.verified(dtype: .bfloat16, rows: 3),
            Qwen4ExpWideSelect.verified(dtype: .bfloat16, bindings: 4)
        else { return false }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        return (try? withError { fault -> Bool in
            for counts in [
                [8193, 8195, 8225], [12517, 12509, 12506], [32801, 32780, 32792],
                [75044, 75010, 75005], [98_304, 8193, 65537],
            ] {
                var queries = [MLXArray]()
                var pools = [MLXArray]()
                var offsets = [Int]()
                for (r, n) in counts.enumerated() {
                    let seed = UInt64(n * 17 + width * 5 + r * 2)
                    let shape = [1, width, 4, 128]
                    queries.append(r == 1
                        ? MLXArray.zeros(shape, dtype: .bfloat16)
                        : MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16))
                    let pool = MLXRandom.normal(
                        [1, n + 13, 128], key: MLXRandom.key(seed + 1)
                    ).asType(.bfloat16)
                    pools.append(pool[0..., 0 ..< n, 0...])
                    // The tied row masks two blocks at column zero and one at column one.
                    offsets.append(r == 1 ? n * 4 - 6 : n * 4 - width + r - (r == 2 ? 11 : 0))
                }
                let op = Qwen4ExpBatchedSparseSelect.operands(
                    indexQueries: queries, pooled: pools, maskQOffsets: offsets)
                guard let p = partitions(counts, .p4),
                    p < Qwen4ExpDecodeSelector.topKPartitions(blocks: op.maxBlocks),
                    Qwen4ExpWideSelect.adaptiveSubtilesPerSimdgroup(
                        rows: 3, maxBlocks: op.maxBlocks) == 2
                else { return false }
                let parent = Qwen4ExpBatchedSparseSelect.select(op, wide: true, wideAdaptive: true)
                let seen = Witness(probe: true)
                let bank = ObjectIdentifier(seen)
                let window = Window(width: width, arm: .p4, wide: true, banks: [bank], witness: seen)
                let trial = Self.$current.withValue(window) {
                    Qwen4ExpBatchedSparseSelect.select(
                        op, wide: true, wideAdaptive: true, longBank: bank)
                }
                try fault.check()
                guard seen.returned(bank, p, trial.scores, trial.selected),
                    trial.selected.dtype == .int32, trial.selected.shape == [1, width * 3, 512]
                else { return false }
                try checkedEval(parent.selected)
                try checkedEval(trial.selected)
                for (r, n) in counts.enumerated() {
                    let positions = (r * width) ..< ((r + 1) * width)
                    let a = parent.scores[0, positions, 0 ..< n]
                    let b = trial.scores[0, positions, 0 ..< n]
                    try checkedEval(a)
                    try checkedEval(b)
                    let x = a.asArray(Float.self).map(\.bitPattern)
                    let y = b.asArray(Float.self).map(\.bitPattern)
                    guard x.count == n * width && x == y else { return false }
                }
                let x = parent.selected.asArray(Int32.self)
                let y = trial.selected.asArray(Int32.self)
                try fault.check()
                guard x.count == 3 * width * 512 && x == y else { return false }
                // Independent oracle for ties. Both paths share the Metal merge.
                for column in 0 ..< width {
                    let end = counts[1] - 2 + column
                    let start = (width + column) * 512
                    for j in 0 ..< 512 {
                        guard y[start + j] == Int32(end - 512 + j) else { return false }
                    }
                }
            }
            return true
        }) ?? false
    }

    // Compare exactly the sorted IDs on tied, masked, and continuous rows.
    static func probe(_ width: Int, arm: Arm, wide: Bool) -> Bool {
        guard width == 1 || width == 2 else { return false }
        let checked: Bool? = try? withError { error -> Bool in
            let rows = 3 * width
            for (i, blocks) in [
                [8193, 8195, 12289], [12517, 12509, 12506], [32801, 32780, 32792],
                [75044, 75010, 75005], [98_304, 8193, 65537],
            ].enumerated() {
                let n = blocks.max()!
                let counts = blocks.flatMap { repeatElement(Int32($0), count: width) }
                let lengths = MLXArray(counts)
                let shape = [1, rows, n]
                let random = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(0xB3_5100 + i)))
                var data = [Float](repeating: .greatestFiniteMagnitude, count: rows * n)
                for (row, count) in counts.enumerated() {
                    for j in 0 ..< Int(count) {
                        let tail = j + 2 >= Int(count)
                        data[row * n + j] = tail ? -.greatestFiniteMagnitude
                            : (row % 2 == 0 ? 0 : Float((j * 7) % 23))
                    }
                }
                let tied = MLXArray(data).reshaped(shape)
                guard let p = partitions(blocks, arm) else { return false }
                for scores in [random, tied] {
                    let parent: MLXArray?
                    if wide {
                        parent = reduce(
                            scores, lengths, partitions: Qwen4ExpDecodeSelector.topKPartitions(
                                blocks: n), shuffle: false)
                    } else {
                        parent = Qwen4ExpBatchedSparseSelect.topKKernel(
                            [scores, lengths], grid: (256 * rows, 1, 1), threadGroup: (256, 1, 1),
                            outputShapes: [[1, rows, 512]], outputDTypes: [.int32]).first
                    }
                    guard let parent,
                        let candidate = reduce(scores, lengths, partitions: p, shuffle: arm.shuffle)
                    else { return false }
                    try error.check()
                    guard try Qwen4ExpExpertFront.matches([parent], [candidate]) else { return false }
                    try error.check()
                }
            }
            return true
        }
        return checked == true
    }

    static func native(_ c: Qwen4ExpTextConfiguration) -> Bool {
        guard c.modelType == "qwen4_moe" || c.modelType == "qwen4_moe_text",
            c.hiddenLayers == 40, c.hiddenSize == 2048, c.hcCount == 4,
            c.numExperts == 256, c.numExpertsPerTok == 8, c.moeIntermediateSize == 512,
            c.sharedExpertIntermediateSize == 512, c.mtpNumHiddenLayers == 1,
            c.vocabularySize == 248_320, !c.tieWordEmbeddings,
            c.attentionHeads == 16, c.kvHeads == 2, c.headDim == 256,
            c.indexerNHeads == 4, c.indexerKVHeads == 1, c.indexerHeadDim == 128,
            c.indexerCompressRatio == 4, c.indexerBudget == 2048
        else { return false }
        return true
    }
}
