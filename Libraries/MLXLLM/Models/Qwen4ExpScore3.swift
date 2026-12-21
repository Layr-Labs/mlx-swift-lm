// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXFast
import MLXLMCommon

/// Four index heads per position, at most two positions per request.
/// Each group serves one request and up to 64 keys. The parent reducer
/// consumes just the populated prefix of each maxBlocks-strided score row.
enum Qwen4ExpScore3Kernel {
    typealias Input = Qwen4ExpBatchedSparseSelect.Operands

    private static let kernel: MLXFast.MLXFastKernel? = {
        guard let source = Qwen4ExpDecodeSelector.score3Source() else { return nil }
        return MLXFast.metalKernel(
            name: "darkbloom_qwen4_score3_paired_heads_v1",
            inputNames: ["queries", "pooled0", "pooled1", "pooled2", "row_params"],
            outputNames: ["scores"], source: source, header: qwen4IndexerScoreHeader,
            ensureRowContiguous: true)
    }()

    static func band(_ blocks: [Int]) -> Int? {
        guard blocks.count == 3, let lo = blocks.min(), let hi = blocks.max(),
            lo >= 513, hi <= 98_304
        else { return nil }
        func slot(_ count: Int) -> Int {
            count < 8192 ? 0 : count < 24_576 ? 1 : count < 49_152 ? 2 : 3
        }
        return slot(lo) == slot(hi) ? slot(lo) : nil
    }

    static func run(_ op: Input) -> MLXArray? {
        let width = op.queryTokens
        guard width == 1 || width == 2, op.rows == 3, op.bindings == 4,
            op.dtype == .bfloat16, op.queries.dtype == op.dtype,
            op.queries.shape == [3, 4, width, 128],
            op.params.dtype == .int32, op.params.shape == [7],
            band(op.blocks) != nil, op.maxBlocks == op.blocks.max(),
            op.keys.count == 4, let kernel
        else { return nil }
        for i in 0 ..< 3 {
            guard op.keys[i].dtype == op.dtype,
                op.keys[i].shape == [1, 1, op.blocks[i], 128]
            else { return nil }
        }
        // Binding four is a duplicate of row zero in the parent. Bind only real rows.
        return kernel(
            [op.queries, op.keys[0], op.keys[1], op.keys[2], op.params],
            template: [("T", op.dtype)],
            grid: (((op.maxBlocks + 63) / 64) * 256, 3, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[1, 3 * width, op.maxBlocks]], outputDTypes: [.float32]).first
    }
}

/// A load-time permission belongs to one prepared model and its stream.
/// No scores, block IDs or prompt state survive a call.
final class Qwen4ExpScore3: @unchecked Sendable {
    static let key = "DARKBLOOM_QWEN4_B3_SCORE3"
    static let enabled = Qwen4ExpEnvironment.snapshot[key] == "1" || Qwen4ExpRank3.enabled
    @TaskLocal static var current: Window?
    private let lock = NSLock()
    private var generation: UInt = 0
    private var plan: (lease: Lease, windows: [Int: Window])?

    /// Retire inherited task-local permissions before rebuilding a model.
    /// Changing device or stream also disallows use of an old window.
    final class Lease: @unchecked Sendable {
        private let device = Device.defaultDevice()
        private let stream = StreamOrDevice.default
        private let lock = NSLock()
        private var live = true

        func revoke() { lock.withLock { live = false } }

        func whileCurrent<T>(_ build: () -> T?) -> T? {
            lock.withLock {
                guard live, device == Device.defaultDevice(), device.deviceType == .gpu,
                    stream == .default else { return nil }
                return build()
            }
        }
    }

    static func allowed(
        _ width: Int, _ e: [String: String], gpu: String, arch: String
    ) -> Bool {
        e[key] == "1" && e[Qwen4ExpRank3.key] == nil
            && narrowAllowed(width, e, gpu: gpu, arch: arch)
    }

    static func narrowAllowed(
        _ width: Int, _ e: [String: String], gpu: String, arch: String
    ) -> Bool {
        guard gpu == "Apple M5 Ultra", arch == "applegpu_g17d",
            e["DARKBLOOM_PREFIX_CACHE"] == "0", e["DARKBLOOM_PREFIX_CACHE_MEMORY"] == "0",
            e["DARKBLOOM_QWEN4_B3_LONG_TOPK"] == nil,
            ["B3_ADAPTIVE_TOPK", "QSA_SCORE_STREAM", "QSA_BATCHED_HEADPACK",
                "GDN_MULTIROW_DEFERRED"].allSatisfy({ e["DARKBLOOM_QWEN4_" + $0] == nil }),
            e["DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS"] == nil,
            e["DARKBLOOM_QWEN4_QSA_PACKED_SCORE"] == nil,
            e["DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE"] == nil,
            e["W7F_SCORE_HEADPACK4"] == nil, e["W7F_SCORE_HEADPACK4_64"] == nil,
            e["DARKBLOOM_QWEN4_QSA_B3_K_FIRST"] == nil,
            e["DARKBLOOM_QWEN4_QSA_BLOCK_BITMAP"] == nil,
            e["DARKBLOOM_QWEN4_SPARSE_BATCH_OPT"] == nil,
            e["DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE"] == nil,
            e["DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK"] == nil
        else { return false }
        return width == 1 || (width == 2
            && e["DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH"] == "1"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] == "1"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"] == "5"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET"] == nil)
    }

    struct Window: Sendable {
        let width: Int
        let banks: Set<ObjectIdentifier>
        let lease: Lease
        let bands: Set<Int>
        var rankOnly = false

        func rank(
            _ scores: MLXArray, _ input: Qwen4ExpBatchedSparseSelect.Operands, bank: ObjectIdentifier
        ) -> MLXArray? {
            guard rankOnly, input.rows == 3, input.bindings == 4, input.queryTokens == width,
                input.dtype == .bfloat16, banks.contains(bank), input.blocks.max() == input.maxBlocks
            else { return nil }
            return lease.whileCurrent {
                Qwen4ExpRank3Kernel.run(scores, blocks: input.blocks, width: width)
            }
        }

        func select(
            _ input: Qwen4ExpBatchedSparseSelect.Operands, bank: ObjectIdentifier
        ) -> (scores: MLXArray, selected: MLXArray)? {
            guard !rankOnly, input.queryTokens == width, banks.contains(bank),
                let slot = Qwen4ExpScore3Kernel.band(input.blocks), bands.contains(slot)
            else { return nil }
            return lease.whileCurrent { () -> (scores: MLXArray, selected: MLXArray)? in
                guard let scores = Qwen4ExpScore3Kernel.run(input) else { return nil }
                let selected = Qwen4ExpBatchedSparseSelect.narrowSelection(scores, input)
                return (scores, selected)
            }
        }
    }

    func withWindow<R>(_ ids: MLXArray, width: Int, _ body: () -> R) -> R {
        guard Self.enabled else { return body() }
        guard (1 ... 2).contains(width), ids.ndim == 2, ids.shape2 == (3, width),
            let ready = lock.withLock({ plan?.windows[width] })
        else { return Self.$current.withValue(nil, operation: body) }
        return Self.$current.withValue(ready, operation: body)
    }

    func prepare(_ layers: [Qwen4ExpDecoderLayer], _ config: Qwen4ExpTextConfiguration) {
        guard Self.enabled else { return }
        let version = lock.withLock {
            generation &+= 1
            plan?.lease.revoke()
            plan = nil
            return generation
        }
        let attention = layers.compactMap { $0.selfAttn }
        let banks = Set(attention.map { ObjectIdentifier($0) })
        guard Self.native(config), layers.count == 40, attention.count == 10,
            banks.count == 10, config.layerTypes.count == 40,
            config.layerTypes.enumerated().allSatisfy({
                $0.element == ($0.offset % 4 == 3 ? "qwen_sparse_attention" : "linear_attention")
            }),
            attention.allSatisfy({ $0.batchedSparseRows && $0.batchedSparseSelect
                && $0.decodeSelector && $0.selectorV2 && !$0.wideSparseSelect }),
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpBatchedSparseSelect.verified(dtype: .bfloat16, rows: 3)
        else { return }
        let device = Device.defaultDevice()
        let stream = StreamOrDevice.default
        let lease = Lease()
        var windows = [Int: Window]()
        for width in 1 ... 2 {
            guard width == 1 || attention.allSatisfy({ $0.batchedSparseVerify }) else { continue }
            let gpu = Qwen4ExpInexactOptIn.gpuName
            let arch = GPU.deviceInfo().architecture
            let env = Qwen4ExpEnvironment.snapshot
            if Qwen4ExpRank3.allowed(width, env, gpu: gpu, arch: arch) {
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                if Qwen4ExpRank3.probe(width) {
                    windows[width] = Window(
                        width: width, banks: banks, lease: lease, bands: [], rankOnly: true)
                }
                continue
            }
            guard Self.allowed(width, env, gpu: gpu, arch: arch) else { continue }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var bands = Set<Int>()
            for slot in 0 ... 3 where Self.probe(width, slot: slot, timing: true) {
                bands.insert(slot)
            }
            if !bands.isEmpty {
                windows[width] = Window(width: width, banks: banks, lease: lease, bands: bands)
            }
        }
        lock.withLock {
            guard generation == version, stream == .default, device == Device.defaultDevice()
            else { return }
            plan = (lease, windows)
        }
    }

    /// Select independently per width and size range. Do not compare the
    /// unused padding of ragged rows. The parent never initializes that area.
    static func probe(_ width: Int, slot: Int, timing: Bool) -> Bool {
        guard width == 1 || width == 2, (0 ... 3).contains(slot) else { return false }
        let samples = [
            [1030, 1029, 1024], [12_519, 12_517, 12_480],
            [32_801, 32_768, 32_797], [75_044, 75_008, 75_043],
        ]
        let edges = [
            [width == 1 ? 513 : 514, 577, 8191], [8192, 8193, 24_575],
            [24_576, 24_577, 49_151], [49_152, 49_153, 98_304],
        ]
        typealias Batch = Qwen4ExpBatchedSparseSelect
        let ok: Bool? = try? withError { error -> Bool in
            let cases = [samples[slot], samples[slot], edges[slot], samples[slot]]
            for (i, counts) in cases.enumerated() {
                var q = [MLXArray]()
                var k = [MLXArray]()
                var offsets = [Int]()
                for (r, n) in counts.enumerated() {
                    let seed = UInt64(0x5330 + slot * 300 + i * 30 + r * 3)
                    let query = MLXRandom.normal([1, width, 4, 128], key: MLXRandom.key(seed))
                    if i == 0 && r == 1 {
                        // Positive equal scores span rank 512, including a masked tail.
                        q.append(MLXArray.ones([1, width, 4, 128], dtype: .bfloat16))
                        k.append(MLXArray.ones([1, n, 128], dtype: .bfloat16))
                    } else {
                        q.append((i == 1 && r == 2 ? query * 0 : query).asType(.bfloat16))
                        let cols = i == 0 && r == 0 ? 136 : 128
                        let extra = i == 0 && r == 2 ? 1 : 0
                        let keys = MLXRandom.normal([1, n + extra, cols], key: MLXRandom.key(seed + 1))
                            .asType(.bfloat16)
                        if cols == 136 {
                            k.append(keys[0..., 0..., 8 ..< 136])
                        } else if extra == 1 {
                            k.append(keys[0..., 1 ..< (n + 1), 0...])
                        } else {
                            k.append(keys)
                        }
                    }
                    offsets.append(4 * n - width - (r == 2 || (i == 0 && r == 1) ? 2 : 0))
                }
                guard width == 1 || offsets.allSatisfy({ ($0 + 1) / 4 > 512 })
                else { return false }
                let op = Batch.operands(indexQueries: q, pooled: k, maskQOffsets: offsets)
                guard Qwen4ExpScore3Kernel.band(op.blocks) == slot else { return false }
                let parent = Batch.select(op)
                let bank = ObjectIdentifier(op.queries)
                let trial = Window(width: width, banks: [bank], lease: Lease(), bands: [slot])
                guard let (scores, ids) = trial.select(op, bank: bank) else { return false }
                try error.check()
                try checkedEval([parent.scores, parent.selected, scores, ids])
                guard scores.dtype == .float32, parent.scores.dtype == .float32,
                    scores.shape == [1, 3 * width, op.maxBlocks], scores.shape == parent.scores.shape,
                    ids.dtype == .int32, ids.shape == [1, 3 * width, 512],
                    try Qwen4ExpExpertFront.matches([parent.selected], [ids])
                else { return false }
                for (r, n) in counts.enumerated() {
                    let first = r * width
                    let a = parent.scores[0, first ..< first + width, 0 ..< n]
                    let b = scores[0, first ..< first + width, 0 ..< n]
                    guard try Qwen4ExpExpertFront.matches(
                        [contiguous(a).view(dtype: .uint32)], [contiguous(b).view(dtype: .uint32)])
                    else { return false }
                }
                try error.check()
                if i < 2 {
                    let wrong = ObjectIdentifier(op.params)
                    guard trial.select(op, bank: wrong) == nil else { return false }
                    let rejected = Window(width: width, banks: [bank], lease: Lease(), bands: [])
                    guard rejected.select(op, bank: bank) == nil else { return false }
                    trial.lease.revoke()
                    guard trial.select(op, bank: bank) == nil else { return false }
                    continue
                }
                if timing {
                    let faster = try Qwen4ExpKernelChoice.preferAlternative(
                        "qwen4 B3 packed score v1 width=\(width) slot=\(slot) set=\(i)", outputs: 1,
                        trials: 24, cutoff: 0.98
                    ) { alternative, _ in
                        let result: MLXArray
                        if alternative {
                            guard let packed = trial.select(op, bank: bank) else { return [] }
                            result = packed.selected
                        } else {
                            result = Batch.select(op).selected
                        }
                        try error.check()
                        return [result]
                    }
                    try error.check()
                    guard faster else { return false }
                }
            }
            return true
        }
        return ok == true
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
