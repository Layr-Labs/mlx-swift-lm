import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// W7F pooled-key overlay (`DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY`, profiling
    /// alias `W7F_POOLED_OVERLAY`): default OFF, clean key overrides its alias,
    /// and the decode score kernel reads base blocks plus overlay blocks with
    /// the same bits as the stock wide kernel over their concatenation.
    @Suite(.serialized)
    struct Qwen4ExpPooledOverlayTests {
        typealias Support = Qwen4ExpKernelSupport
        static let clean = "DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY"
        static let alias = "W7F_POOLED_OVERLAY"
        static let headpack = Qwen4ExpDecodeSelector.headpackScoreEnvFlag
        static let headpackAlias = Qwen4ExpDecodeSelector.w7fHeadpack4EnvFlag

        @Test func pooledOverlayParserIsDefaultOffAndCleanKeyWins() {
            #expect(!W7FDiagnostics.pooledOverlayEnabled(environment: [:]))
            for off in ["", "0", "false", "no", "off", " OFF "] {
                #expect(!W7FDiagnostics.pooledOverlayEnabled(
                    environment: [Self.clean: off]), "clean=\(off)")
            }
            for on in ["1", " 1 ", "true", "yes", "on", " TRUE "] {
                #expect(W7FDiagnostics.pooledOverlayEnabled(
                    environment: [Self.clean: on]), "clean=\(on)")
            }
            #expect(W7FDiagnostics.pooledOverlayEnabled(
                environment: [Self.alias: "1"]))
            #expect(!W7FDiagnostics.pooledOverlayEnabled(
                environment: [Self.clean: "0", Self.alias: "1"]))
            #expect(!W7FDiagnostics.pooledOverlayEnabled(
                environment: [Self.clean: "bogus", Self.alias: "1"]))
            #expect(!W7FDiagnostics.pooledOverlayEnabled(
                environment: [Self.alias: "bogus"]))
        }

        @Test func overlayIsWidthOnePlainDecodeOnly() {
            func eligible(
                width: Int = 1, selectorV2: Bool = true, decodeSelector: Bool = true,
                matchesGeometry: Bool = true, scoresEnabled: Bool = true,
                steelEnabled: Bool = false, packedScoreEnabled: Bool = false,
                batchedDeferralActive: Bool = false
            ) -> Bool {
                Qwen4ExpPooledIndex.overlayEligible(
                    width: width, selectorV2: selectorV2,
                    decodeSelector: decodeSelector,
                    matchesScoreGeometry: matchesGeometry,
                    scoresEnabled: scoresEnabled, steelEnabled: steelEnabled,
                    packedScoreEnabled: packedScoreEnabled,
                    batchedDeferralActive: batchedDeferralActive)
            }
            #expect(eligible())
            // Verify windows (width > 1), batched deferral, non-v2, Steel,
            // packed score and incompatible geometry never use the overlay.
            #expect(!eligible(width: 2))
            #expect(!eligible(width: 4))
            #expect(!eligible(batchedDeferralActive: true))
            #expect(!eligible(selectorV2: false))
            #expect(!eligible(decodeSelector: false))
            #expect(!eligible(matchesGeometry: false))
            #expect(!eligible(scoresEnabled: false))
            #expect(!eligible(steelEnabled: true))
            #expect(!eligible(packedScoreEnabled: true))
        }

        @Test func overlayScoresRejectIncompatiblePathsForMergedFallback() throws {
            let dtype = DType.bfloat16
            let queries = Support.input([1, 1, 4, 128], dtype: dtype, seed: 0x0FA1)
            let pooled = Support.input([1, 65, 128], dtype: dtype, seed: 0x0FA2)
            let overlay = Support.input([1, 33, 128], dtype: dtype, seed: 0x0FA3)
            let offset = 4 * 98 - 1
            // Non-v2, packed-score and mismatched base shape must return nil so
            // decodeSelectedBlocks concatenates base+overlay and recomputes.
            for env in [[String: String](), [Qwen4ExpDecodeSelector.packedScoreEnvFlag: "1"]] {
                #expect(Qwen4ExpDecodeSelector.scores(
                    queries: queries, pooledKeys: pooled, maskQOffset: offset,
                    v2: false, environment: env, overlay: overlay,
                    overlayStart: 65, totalBlocks: 98, headpackVariant: 32) == nil)
            }
            #expect(Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: pooled, maskQOffset: offset,
                v2: true, environment: [Self.headpack: "32"], overlay: overlay,
                overlayStart: 65, totalBlocks: 98, headpackVariant: 32) != nil)
            #expect(Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: pooled, maskQOffset: offset,
                v2: true, environment: [Self.headpack: "32"], overlay: overlay,
                overlayStart: 64, totalBlocks: 98, headpackVariant: 32) == nil)
            let multi = Support.input([1, 4, 4, 128], dtype: dtype, seed: 0x0FA4)
            #expect(Qwen4ExpDecodeSelector.scores(
                queries: multi, pooledKeys: pooled, maskQOffset: offset,
                v2: true, environment: [Self.headpack: "32"], overlay: overlay,
                overlayStart: 65, totalBlocks: 98, headpackVariant: 32) == nil)
            // The merged fallback reproduces stock bits.
            let merged = concatenated([pooled, overlay], axis: 1)
            let stock = try #require(Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: merged, maskQOffset: offset,
                v2: true, environment: [:], headpackVariant: nil))
            let fallback = try #require(Qwen4ExpDecodeSelector.scores(
                queries: queries, pooledKeys: merged, maskQOffset: offset,
                v2: true, environment: [Self.headpack: "32"],
                headpackVariant: 32))
            #expect(Support.bitPatterns(fallback) == Support.bitPatterns(stock))
        }

        @Test func overlayLifecycleGrowsFlushesRewindsAndClears() throws {
            let ratio = 4
            let width = 128
            let total = 1_400
            let raw = (MLXRandom.normal([1, total, width], key: MLXRandom.key(0x0F10)) * 0.7)
                .asType(.bfloat16)
            let positions = MLXArray((0 ..< Int32(total)).map { $0 + 7 }).reshaped([1, total])
            let weight =
                (MLXRandom.uniform(low: 0.5, high: 1.5, [width], key: MLXRandom.key(0x0F11)))
                .asType(.bfloat16)
            let bias =
                (MLXRandom.normal([width], key: MLXRandom.key(0x0F12)) * 0.1)
                .asType(.bfloat16)
            eval(raw, positions, weight, bias)
            let norm: (MLXArray) -> MLXArray = {
                MLXFast.layerNorm($0, weight: weight, bias: bias, eps: 1e-6)
            }
            let rope: (MLXArray, MLXArray) -> MLXArray = { states, pos in
                let angle =
                    pos.asType(.float32).reshaped([1, 1, -1, 1])
                    * MLXArray((0 ..< width).map { Float($0 + 1) * 1e-3 })
                        .reshaped([1, 1, 1, width])
                return (states.asType(.float32) * cos(angle)).asType(states.dtype)
            }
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
            func full(_ tokens: Int) -> MLXArray {
                Qwen4ExpGatheredQSA.poolCompletedIndexKeys(
                    indexKeys: raw[0..., 0 ..< tokens, 0...],
                    indexPositionIds: positions[0..., 0 ..< tokens],
                    compressRatio: ratio, indexKeyNorm: norm, applyIndexRope: rope)
            }
            func merged(_ returned: MLXArray) -> MLXArray {
                guard let args = W7FDiagnostics.overlayArgs(key, owner: owner) else {
                    return returned
                }
                return concatenated(
                    [returned, args.overlay[0..., 0 ..< args.count, 0...]], axis: 1)
            }
            func check(_ tokens: Int, _ label: String) {
                let expected = full(tokens)
                let returned = Qwen4ExpPooledIndex.reuseOrCompute(
                    cache: cache, compressRatio: ratio, logicalTokens: tokens,
                    indexKeyNorm: norm, applyIndexRope: rope,
                    promptRows: 0, incrementalDecode: true,
                    overlayEligible: true, overlayActive: true)
                let actual = merged(returned)
                eval(actual, expected)
                let blocks = cache.qwen4PooledIndexBlocks
                let state = W7FDiagnostics.overlayState(key, owner: owner)
                if let state {
                    if state.count > 0 {
                        let args = W7FDiagnostics.overlayArgs(key, owner: owner)
                        #expect(args?.count == state.count && state.overlay != nil, "\(label)")
                    } else {
                        #expect(W7FDiagnostics.overlayArgs(key, owner: owner) == nil, "\(label)")
                    }
                    #expect(actual.dim(1) == state.baseBlocks + state.count, "\(label)")
                    #expect(expected.dim(1) == state.baseBlocks + state.count, "\(label)")
                } else {
                    #expect(actual.dim(1) == blocks, "\(label)")
                }
                #expect(
                    Qwen4ExpKernelSupport.bitPatterns(actual)
                        == Qwen4ExpKernelSupport.bitPatterns(expected), "\(label)")
            }
            write(to: 42)
            check(42, "prompt base 10 blocks")
            for t in 43 ... 60 {
                write(to: t)
                check(t, "decode \(t)")
            }
            var state = try #require(W7FDiagnostics.overlayState(key, owner: owner))
            #expect(state.baseBlocks == 10)
            #expect(state.count == 60 / ratio - 10)
            #expect(state.overlay != nil)
            // A jump adding >256 blocks flushes the overlay into the grown base.
            write(to: 1_080)
            check(1_080, "flush over 256")
            state = try #require(W7FDiagnostics.overlayState(key, owner: owner))
            #expect(state.baseBlocks == 1_080 / ratio)
            #expect(state.count == 0)
            #expect(state.overlay == nil)
            #expect(W7FDiagnostics.overlayArgs(key, owner: owner) == nil)
            // Normal incremental append resumes after the flush.
            for t in 1_081 ... 1_088 {
                write(to: t)
                check(t, "post-flush \(t)")
            }
            state = try #require(W7FDiagnostics.overlayState(key, owner: owner))
            #expect(state.baseBlocks == 1_080 / ratio)
            #expect(state.count == 1_088 / ratio - 1_080 / ratio)
            // A verify/non-eligible step clears the overlay and rebuilds the
            // original incremental bank exactly.
            write(to: 1_092)
            let nonEligible = Qwen4ExpPooledIndex.reuseOrCompute(
                cache: cache, compressRatio: ratio, logicalTokens: 1_092,
                indexKeyNorm: norm, applyIndexRope: rope,
                promptRows: 0, incrementalDecode: true,
                overlayEligible: false, overlayActive: true)
            let expectedNonEligible = full(1_092)
            eval(nonEligible, expectedNonEligible)
            #expect(W7FDiagnostics.overlayState(key, owner: owner) == nil)
            #expect(cache.qwen4PooledIndexBlocks == 1_092 / ratio)
            #expect(
                Qwen4ExpKernelSupport.bitPatterns(nonEligible)
                    == Qwen4ExpKernelSupport.bitPatterns(expectedNonEligible))
            // Re-enter overlay mode, then rewind: update clears stale state.
            check(1_092, "re-enter overlay")
            check(1_088, "rewind clears overlay")
            #expect(W7FDiagnostics.overlayState(key, owner: owner) == nil)
            // Normal forward reconcile keeps state; rewind helper only clears
            // when committedBlocks is below base+count.
            check(1_092, "rebuild overlay one block")
            state = try #require(W7FDiagnostics.overlayState(key, owner: owner))
            #expect(state.baseBlocks == 1_088 / ratio)
            #expect(state.count == 1)
            Qwen4ExpPooledIndex.reconcileOverlayState(
                cache: cache, committedBlocks: state.baseBlocks + state.count)
            #expect(W7FDiagnostics.overlayState(key, owner: owner) != nil)
            Qwen4ExpPooledIndex.reconcileOverlayState(
                cache: cache, committedBlocks: state.baseBlocks + state.count - 1)
            #expect(W7FDiagnostics.overlayState(key, owner: owner) == nil)
            // Snapshot/MTP reset clears the base cache; next update clears
            // stale overlay state and recomputes the full bank from raw keys.
            check(1_092, "restore overlay before reset")
            cache.qwen4PooledIndexKeys = nil
            cache.qwen4PooledIndexBlocks = 0
            cache.qwen4IndexKeys = nil
            cache.qwen4IndexPositionIds = nil
            cache.qwen4IndexTokenCount = nil
            written = 0
            write(to: 1_096)
            check(1_096, "post-reset full recompute")
            #expect(W7FDiagnostics.overlayState(key, owner: owner) == nil)
            #expect(cache.qwen4PooledIndexBlocks == 1_096 / ratio)
        }

        @Test func overlayScoresKeepTheStockWideKernelBits() throws {
            var mismatches = 0
            let cases: [(base: Int, overlay: Int)] = [
                (1, 1), (7, 7), (31, 31), (32, 32), (33, 64),
                (63, 129), (64, 255), (65, 1), (513, 17), (1109, 128),
                (15_305, 256), (75_001, 128),
            ]
            for dtype in [DType.bfloat16, .float16] {
                for (n, pair) in cases.enumerated() {
                    let seed = UInt64(0x0F00 + 41 * n + (dtype == .float16 ? 1 : 0))
                    let queries = Support.input([1, 1, 4, 128], dtype: dtype, seed: seed)
                    let pooled = Support.input(
                        [1, pair.base, 128], dtype: dtype, seed: seed + 101)
                    let overlay = Support.input(
                        [1, pair.overlay, 128], dtype: dtype, seed: seed + 211)
                    let merged = concatenated([pooled, overlay], axis: 1)
                    let total = pair.base + pair.overlay
                    for offset in [4 * total - 1, max(0, 4 * total - 149)] {
                        let stock = try #require(
                            Qwen4ExpDecodeSelector.scores(
                                queries: queries, pooledKeys: merged, maskQOffset: offset,
                                v2: true, environment: [:], headpackVariant: nil))
                        let overlayed = try #require(
                            Qwen4ExpDecodeSelector.scores(
                                queries: queries, pooledKeys: pooled, maskQOffset: offset,
                                v2: true,
                                environment: [
                                    Self.headpack: "32", Self.clean: "1",
                                ],
                                overlay: overlay, overlayStart: pair.base,
                                totalBlocks: total, headpackVariant: 32))
                        #expect(stock.shape == [1, 1, total])
                        #expect(overlayed.shape == [1, 1, total])
                        if Support.bitPatterns(stock) != Support.bitPatterns(overlayed) {
                            mismatches += 1
                            Issue.record(
                                "overlay dtype=\(dtype) base=\(pair.base) overlay=\(pair.overlay) offset=\(offset): max abs \(Support.maxAbsDifference(overlayed, stock))"
                            )
                        }
                    }
                    Memory.clearCache()
                }
            }
            #expect(mismatches == 0)
        }
    }
}
