import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// W23-02 batched coalesced headpack selector (`DARKBLOOM_QWEN4_QSA_BATCHED_HEADPACK`)
/// and paired pooled-overlay M>1 extension (`DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY_BATCH`):
/// default OFF, exact model/chip/switch gates, per-row bit-exact scores and
/// blocks against the parent wide selection, overlay row wiring and exact
/// merged fallback, and rewind trimming of the overlay state.
@Suite("Qwen4 batched headpack selector", .serialized)
struct Qwen4BatchedHeadpackTests {
    static let headpack = Qwen4ExpDecodeSelector.headpackScoreEnvFlag
    static let overlay = "DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY"
    static let batched = Qwen4ExpBatchedHeadpack.environmentKey
    static let overlayBatch = Qwen4ExpBatchedHeadpack.overlayBatchKey

    static func input(_ shape: [Int], dtype: DType, seed: UInt64) -> MLXArray {
        MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(dtype)
    }

    static func bits(_ array: MLXArray) -> [UInt32] {
        eval(array)
        return array.asType(.float32).asArray(Float.self).map(\.bitPattern)
    }

    static func pairedEnvironment(headpack: String = "32") -> [String: String] {
        [
            Self.headpack: headpack,
            Self.overlay: "1",
            Self.batched: "1",
            Self.overlayBatch: "1",
        ]
    }

    @Test func competingSelectorsKeepTheParentCollector() {
        func collector(bitmap: Bool = false, bank: Int? = nil, long: ObjectIdentifier? = nil)
            -> Qwen4ExpBatchedSparseQSA.Collector
        {
            .init(rows: 3, width: 2, selects: true, wide: true, longBank: long,
                  headpack: 32, overlayBatch: true, keyMajorBank: bank, bitmap: bitmap)
        }
        #expect(collector().headpack == 32)
        #expect(collector().overlayBatch)
        for c in [collector(bitmap: true), collector(bank: 0), collector(long: ObjectIdentifier(Self.self))] {
            #expect(c.headpack == nil)
            #expect(!c.overlayBatch)
        }
        let bitmap = collector(bitmap: true, bank: 0, long: ObjectIdentifier(Self.self))
        #expect(bitmap.bitmap)
        #expect(bitmap.longBank == nil)
        #expect(bitmap.keyMajorBank == nil)
    }

    @Test func switchesAreDefaultOffAndExactlyScoped() {
        #expect(Self.batched == "DARKBLOOM_QWEN4_QSA_BATCHED_HEADPACK")
        #expect(Self.overlayBatch == "DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY_BATCH")
        let m5Ultra = "Apple M5 Ultra"
        let on: [String: String] = [
            Self.batched: "1", Self.headpack: "32",
        ]
        for model in ["qwen4_moe", "qwen4_moe_text"] {
            #expect(
                Qwen4ExpBatchedHeadpack.variant(
                    modelType: model, gpu: m5Ultra, environment: on) == 32)
            #expect(
                Qwen4ExpBatchedHeadpack.variant(
                    modelType: model, gpu: m5Ultra,
                    environment: [Self.batched: "1", Self.headpack: "64"]) == 64)
        }
        for off in ["", "0", "false", "no", "off", " OFF "] {
            #expect(
                Qwen4ExpBatchedHeadpack.variant(
                    modelType: "qwen4_moe", gpu: m5Ultra,
                    environment: [Self.batched: off, Self.headpack: "32"]) == nil)
        }
        #expect(
            Qwen4ExpBatchedHeadpack.variant(
                modelType: "qwen4_moe", gpu: m5Ultra, environment: [Self.headpack: "32"])
                == nil)
        #expect(
            Qwen4ExpBatchedHeadpack.variant(
                modelType: "qwen4_moe", gpu: m5Ultra,
                environment: [Self.batched: "1"]) == nil)
        #expect(
            Qwen4ExpBatchedHeadpack.variant(
                modelType: "qwen4_moe", gpu: "Apple M5 Max", environment: on) == nil)
        #expect(
            Qwen4ExpBatchedHeadpack.variant(
                modelType: "qwen4_exp", gpu: m5Ultra, environment: on) == nil)
        #expect(
            Qwen4ExpBatchedHeadpack.variant(
                modelType: nil, gpu: m5Ultra, environment: on) == nil)
        #expect(
            Qwen4ExpBatchedHeadpack.variant(
                modelType: "qwen4_moe", gpu: m5Ultra,
                environment: on.merging(["DARKBLOOM_QWEN4_QSA_SELECTOR_V2": "0"]) {
                    _, new in new
                }) == nil)
        #expect(
            Qwen4ExpBatchedHeadpack.variant(
                modelType: "qwen4_moe", gpu: m5Ultra,
                environment: on.merging(["DARKBLOOM_QWEN4_QSA_DECODE_SELECTOR": "0"]) {
                    _, new in new
                }) == nil)
        // Paired overlay extension: requires the batched arm plus the exact
        // W12E pair (headpack 32 with overlay 1); headpack 64 never pairs.
        let pair = Self.pairedEnvironment()
        #expect(
            Qwen4ExpBatchedHeadpack.overlayBatchVariant(
                modelType: "qwen4_moe", gpu: m5Ultra, environment: pair) == 32)
        #expect(
            Qwen4ExpBatchedHeadpack.overlayBatchVariant(
                modelType: "qwen4_moe_text", gpu: m5Ultra, environment: pair) == 32)
        #expect(
            Qwen4ExpBatchedHeadpack.overlayBatchVariant(
                modelType: "qwen4_moe", gpu: m5Ultra,
                environment: Self.pairedEnvironment(headpack: "64")) == nil)
        var missingBatch = pair
        missingBatch[Self.batched] = nil
        #expect(
            Qwen4ExpBatchedHeadpack.overlayBatchVariant(
                modelType: "qwen4_moe", gpu: m5Ultra, environment: missingBatch) == nil)
        var missingOverlay = pair
        missingOverlay[Self.overlay] = nil
        #expect(
            Qwen4ExpBatchedHeadpack.overlayBatchVariant(
                modelType: "qwen4_moe", gpu: m5Ultra, environment: missingOverlay) == nil)
        var offPair = pair
        offPair[Self.overlayBatch] = "0"
        #expect(
            Qwen4ExpBatchedHeadpack.overlayBatchVariant(
                modelType: "qwen4_moe", gpu: m5Ultra, environment: offPair) == nil)
        #expect(
            Qwen4ExpBatchedHeadpack.overlayBatchVariant(
                modelType: "qwen4_moe", gpu: "Apple M5 Max", environment: pair) == nil)
        #expect(
            Qwen4ExpBatchedHeadpack.overlayBatchVariant(
                modelType: "qwen4_exp", gpu: m5Ultra, environment: pair) == nil)
    }

    @Test func overlayEligibilityKeepsParentWidthOneRuleWithoutThePair() {
        func eligible(
            width: Int,
            batchedOverlay: Bool = false,
            batchedDeferralActive: Bool = false,
            selectorV2: Bool = true,
            decodeSelector: Bool = true,
            matchesScoreGeometry: Bool = true,
            scoresEnabled: Bool = true,
            steelEnabled: Bool = false,
            packedScoreEnabled: Bool = false
        ) -> Bool {
            Qwen4ExpPooledIndex.overlayEligible(
                width: width, selectorV2: selectorV2, decodeSelector: decodeSelector,
                matchesScoreGeometry: matchesScoreGeometry, scoresEnabled: scoresEnabled,
                steelEnabled: steelEnabled, packedScoreEnabled: packedScoreEnabled,
                batchedDeferralActive: batchedDeferralActive,
                batchedOverlay: batchedOverlay)
        }
        #expect(eligible(width: 1))
        #expect(!eligible(width: 2))
        #expect(!eligible(width: 4))
        #expect(!eligible(width: 1, batchedDeferralActive: true))
        for width in 1 ... 6 {
            #expect(eligible(width: width, batchedOverlay: true), "width \(width)")
            #expect(
                eligible(
                    width: width, batchedOverlay: true, batchedDeferralActive: true),
                "width \(width) deferral")
        }
        #expect(!eligible(width: 0, batchedOverlay: true))
        #expect(!eligible(width: 7, batchedOverlay: true))
        for width in 1 ... 6 {
            #expect(!eligible(width: width, batchedOverlay: true, selectorV2: false))
            #expect(!eligible(width: width, batchedOverlay: true, decodeSelector: false))
            #expect(
                !eligible(width: width, batchedOverlay: true, matchesScoreGeometry: false))
            #expect(!eligible(width: width, batchedOverlay: true, scoresEnabled: false))
            #expect(!eligible(width: width, batchedOverlay: true, steelEnabled: true))
            #expect(
                !eligible(width: width, batchedOverlay: true, packedScoreEnabled: true))
        }
    }

    @Test func batchedHeadpackMatchesParentWideSelectionBitForBit() {
        let counts = [513, 600, 700, 1_024, 1_537, 2_047, 2_049, 4_100]
        for dtype in [DType.bfloat16, .float16] {
            for variant in [32, 64] {
                for rows in [1, 2, 3, 4, 5, 8] {
                    for overlays in [false, true] {
                        let queryTokens = rows == 4 ? 4 : 1
                        #expect(
                            Qwen4ExpBatchedHeadpack.check(
                                dtype: dtype, variant: variant,
                                blocks: Array(counts.prefix(rows)),
                                queryTokens: queryTokens, overlays: overlays,
                                seed: 31
                                    + UInt64(rows * 10 + variant + (overlays ? 1_000 : 0))),
                            "\(dtype) v\(variant) rows \(rows) q \(queryTokens) ov \(overlays)")
                    }
                }
            }
        }
    }

    @Test func verifyOverlayScoresMatchMergedParentAndRejectWithoutPair() throws {
        let dtype = DType.bfloat16
        Qwen4ExpBatchedHeadpack.resetVerdictsForTesting()
        let checked = Qwen4ExpBatchedSparseQSA.$architectureOverride.withValue(
            "applegpu_g17d"
        ) {
            Qwen4ExpBatchedHeadpack.preCheck(
                dtypes: [dtype], variant: 32, verify: false, overlays: true)
        }
        #expect(checked.failed == 0)
        let baseBlocks = 65
        let overlayCount = 33
        let total = baseBlocks + overlayCount
        let queryTokens = 4
        let offset = total * 4 - queryTokens
        let queries = Self.input([1, queryTokens, 4, 128], dtype: dtype, seed: 0xB001)
        let pooled = Self.input([1, baseBlocks, 128], dtype: dtype, seed: 0xB002)
        let overlay = Self.input([1, overlayCount, 128], dtype: dtype, seed: 0xB003)
        let env = Self.pairedEnvironment()
        let gated = try #require(
            Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: pooled, maskQOffset: offset, v2: true,
                modelType: "qwen4_moe", gpu: "Apple M5 Ultra", environment: env,
                overlay: overlay, overlayStart: baseBlocks, totalBlocks: total,
                headpackVariant: 32))
        let merged = concatenated([pooled, overlay], axis: 1)
        let stock = try #require(
            Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: merged, maskQOffset: offset, v2: true,
                environment: [:], headpackVariant: nil))
        #expect(gated.shape == [1, queryTokens, total])
        #expect(Self.bits(gated) == Self.bits(stock))
        // Missing/incorrect prerequisites keep the parent nil fallback so the
        // caller merges base+overlay and scores the exact merged bank.
        var noBatch = env
        noBatch[Self.batched] = nil
        var noOverlay = env
        noOverlay[Self.overlay] = nil
        var headpack64 = env
        headpack64[Self.headpack] = "64"
        for bad in [
            noBatch, noOverlay, headpack64,
        ] {
            #expect(
                Qwen4ExpDecodeSelector.scores(
                    queries: queries, pooledKeys: pooled, maskQOffset: offset, v2: true,
                    modelType: "qwen4_moe", gpu: "Apple M5 Ultra", environment: bad,
                    overlay: overlay, overlayStart: baseBlocks, totalBlocks: total,
                    headpackVariant: 32) == nil)
        }
        #expect(
            Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: pooled, maskQOffset: offset, v2: true,
                modelType: "qwen4_moe", gpu: "Apple M5 Max", environment: env,
                overlay: overlay, overlayStart: baseBlocks, totalBlocks: total,
                headpackVariant: 32) == nil)
        #expect(
            Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: pooled, maskQOffset: offset, v2: true,
                modelType: "qwen4_exp", gpu: "Apple M5 Ultra", environment: env,
                overlay: overlay, overlayStart: baseBlocks, totalBlocks: total,
                headpackVariant: 32) == nil)
    }

    @Test func overlayRowsSelectExactlyAndBatchedHeadpackDispatches() throws {
        let dtype = DType.bfloat16
        let rows = 2
        let queryTokens = 4
        var queries: [MLXArray] = []
        var pooled: [MLXArray] = []
        var overlays: [Qwen4ExpBatchedRowOverlay?] = []
        var mergedKeys: [MLXArray] = []
        var offsets: [Int] = []
        let bases = [513, 700]
        let counts = [21, 17]
        for row in 0 ..< rows {
            let base = bases[row]
            let count = counts[row]
            let total = base + count
            queries.append(
                Self.input(
                    [1, queryTokens, 4, 128], dtype: dtype,
                    seed: 0xC001 + UInt64(row)))
            pooled.append(
                Self.input([1, base, 128], dtype: dtype, seed: 0xC010 + UInt64(row)))
            let ov = Self.input(
                [1, count, 128], dtype: dtype, seed: 0xC020 + UInt64(row))
            overlays.append(
                Qwen4ExpBatchedRowOverlay(
                    overlay: ov, baseBlocks: base, count: count))
            mergedKeys.append(concatenated([pooled[row], ov], axis: 1))
            offsets.append(total * 4 - queryTokens + row % 4)
        }
        let withOverlay = Qwen4ExpBatchedSparseSelect.operands(
            indexQueries: queries, pooled: pooled, maskQOffsets: offsets,
            overlays: overlays)
        #expect(withOverlay.blocks == [534, 717])
        #expect(withOverlay.rowBases == bases)
        #expect(withOverlay.overlays?.count == 2)
        #expect(withOverlay.maskQOffsets == offsets)
        let merged = Qwen4ExpBatchedSparseSelect.operands(
            indexQueries: queries, pooled: mergedKeys, maskQOffsets: offsets)
        Qwen4ExpBatchedHeadpack.resetVerdictsForTesting()
        let fallback = Qwen4ExpBatchedSparseSelect.select(
            withOverlay, wide: true, batchedHeadpack: nil)
        let parent = Qwen4ExpBatchedSparseSelect.select(
            merged, wide: true, batchedHeadpack: nil)
        eval(fallback.scores, fallback.selected, parent.scores, parent.selected)
        // Each query writes only its row's block count. The rectangular tail is uninitialized.
        func validScores(_ scores: MLXArray) -> [UInt32] {
            withOverlay.blocks.enumerated().flatMap { row, blocks in
                let start = row * queryTokens
                return Self.bits(scores[0, start ..< (start + queryTokens), ..<blocks])
            }
        }
        let expectedScores = validScores(parent.scores)
        #expect(validScores(fallback.scores) == expectedScores)
        #expect(
            fallback.selected.asArray(Int32.self) == parent.selected.asArray(Int32.self))
        // Load-time self-check (all binding classes, both overlay kinds),
        // then the same operands dispatch through the batched headpack.
        let checked = Qwen4ExpBatchedSparseQSA.$architectureOverride.withValue(
            "applegpu_g17d"
        ) {
            Qwen4ExpBatchedHeadpack.preCheck(
                dtypes: [dtype], variant: 32, verify: false, overlays: true)
        }
        #expect(checked.checked == Qwen4ExpBatchedSparseSelect.bindingClasses.count * 2)
        #expect(checked.failed == 0)
        Qwen4ExpBatchedHeadpackInvocation.resetForTesting()
        let batched = Qwen4ExpBatchedSparseSelect.select(
            withOverlay, wide: true, batchedHeadpack: 32)
        #expect(Qwen4ExpBatchedHeadpackInvocation.snapshot() == 1)
        eval(batched.scores, batched.selected)
        #expect(validScores(batched.scores) == expectedScores)
        #expect(
            batched.selected.asArray(Int32.self) == parent.selected.asArray(Int32.self))
    }

    @Test func rewindTrimsOverlayStateToCommittedFrontierUnderPairedArm() throws {
        let ratio = 4
        let width = 128
        let total = 1_100
        let raw = (MLXRandom.normal([1, total, width], key: MLXRandom.key(0x0D10)) * 0.7)
            .asType(.bfloat16)
        let positions = MLXArray((0 ..< Int32(total)).map { $0 + 7 }).reshaped([1, total])
        eval(raw, positions)
        let norm: (MLXArray) -> MLXArray = { $0 }
        let rope: (MLXArray, MLXArray) -> MLXArray = { states, _ in states }
        let cache = CBv2LayerCache(
            layerIndex: 0,
            kind: CBv2LayerKind(
                attention: .full, headDim: width, kvHeads: 1, queryHeads: 1))
        let key = W7FDiagnostics.keyGathered(cache)
        let owner = cache as AnyObject
        var written = 0
        func write(to tokens: Int) {
            if tokens > written {
                cache.qwen4IndexKeys = Qwen4ExpIndexCapacity.appendTokens(
                    buffer: cache.qwen4IndexKeys, offset: written,
                    rows: raw[0..., written ..< tokens, 0...])
                cache.qwen4IndexPositionIds = Qwen4ExpIndexCapacity.appendPositions(
                    buffer: cache.qwen4IndexPositionIds, offset: written,
                    rows: positions[0..., written ..< tokens])
                cache.qwen4IndexTokenCount = tokens
                written = tokens
            }
        }
        func reuse(_ tokens: Int) -> MLXArray {
            Qwen4ExpPooledIndex.reuseOrCompute(
                cache: cache, compressRatio: ratio, logicalTokens: tokens,
                indexKeyNorm: norm, applyIndexRope: rope, promptRows: 0,
                incrementalDecode: true, overlayEligible: true, overlayActive: true)
        }
        func merged(_ returned: MLXArray) -> MLXArray {
            guard let args = W7FDiagnostics.overlayArgs(key, owner: owner) else {
                return returned
            }
            return concatenated(
                [returned, args.overlay[0..., 0 ..< args.count, 0...]], axis: 1)
        }
        func expected(_ tokens: Int) -> MLXArray {
            Qwen4ExpGatheredQSA.poolCompletedIndexKeys(
                indexKeys: raw[0..., 0 ..< tokens, 0...],
                indexPositionIds: positions[0..., 0 ..< tokens],
                compressRatio: ratio, indexKeyNorm: norm, applyIndexRope: rope)
        }
        // 64 tokens builds the 16-block base bank; 76 tokens overlays 3 blocks.
        write(to: 64)
        _ = reuse(64)
        write(to: 76)
        let before = reuse(76)
        var state = try #require(W7FDiagnostics.overlayState(key, owner: owner))
        #expect(state.baseBlocks == 16)
        #expect(state.count == 3)
        #expect(merged(before).dim(1) == 19)
        // Rewind the committed frontier to 68 tokens (17 blocks): trim to the
        // one valid overlay block instead of clearing the state.
        Qwen4ExpPooledIndex.reconcileCommittedFrontier(
            cache: cache, committedTokens: 68, compressRatio: ratio,
            overlayActive: true, batchedOverlay: true)
        state = try #require(W7FDiagnostics.overlayState(key, owner: owner))
        #expect(state.baseBlocks == 16)
        #expect(state.count == 1)
        #expect(state.lastLogicalTokens <= 67)
        #expect(W7FDiagnostics.overlayArgs(key, owner: owner)?.count == 1)
        // The next verify window (68 + 4 = 72 tokens, 18 blocks) appends from
        // the trimmed count and matches the fresh full pooled bank.
        write(to: 72)
        let after = reuse(72)
        state = try #require(W7FDiagnostics.overlayState(key, owner: owner))
        #expect(state.baseBlocks == 16)
        #expect(state.count == 2)
        let actual = merged(after)
        let reference = expected(72)
        eval(actual, reference)
        #expect(Self.bits(actual) == Self.bits(reference))
        // Parent behavior without the paired arm still clears on rewind.
        write(to: 84)
        _ = reuse(84)
        Qwen4ExpPooledIndex.reconcileCommittedFrontier(
            cache: cache, committedTokens: 68, compressRatio: ratio,
            overlayActive: true, batchedOverlay: false)
        #expect(W7FDiagnostics.overlayState(key, owner: owner) == nil)
    }
}
