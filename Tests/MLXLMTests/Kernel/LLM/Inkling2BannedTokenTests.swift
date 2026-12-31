// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// A `logit_bias` that bans one token (Inkling 2 with thinking off) keeps the certified head in
/// verify rounds: tokens equal the full product with the bias added, whether the banned token
/// wins, comes second, ties or loses, and the engine's answers equal the ones without a drafter.
extension KernelTests {
    @Suite(.serialized)
    struct Inkling2BannedTokenTests {
        typealias Head = Inkling2CertifiedHeadTests
        static let ban: Float = -100

        /// The verify path without the certified head: the bias added to the full logits.
        static func weighted(_ logits: MLXArray, bans: [Int32]) throws -> [Int32] {
            let rows = logits.dim(0)
            let tokens = try #require(
                CBv2DefaultSampler().mtpVerifySample(
                    logits: logits.reshaped([rows, 1, logits.dim(1)]),
                    params: bans.map {
                        .init(temperature: 0, logitBias: $0 < 0 ? [:] : [Int($0): ban])
                    },
                    requestIDs: (0 ..< rows).map { CBv2RequestID(UInt64($0 + 1)) },
                    stepBases: Array(repeating: 0, count: rows)))
            return Head.ints(tokens.reshaped([rows]))
        }

        /// The two highest tokens of a row, first index first.
        static func topTwo(_ row: [Float]) -> [Int32] {
            var order: [Int] = []
            for _ in 0 ..< 2 {
                var best = -1
                for (i, value) in row.enumerated()
                where !order.contains(i) && !value.isNaN && (best < 0 || value > row[best]) {
                    best = i
                }
                if best >= 0 { order.append(best) }
            }
            return order.map(Int32.init)
        }

        @Test(arguments: [1, 2, 3, 5, 8])
        func tokensEqualTheFullProductWithTheBias(size: Int) throws {
            let all = Head.hidden
            var wins = 0
            var seconds = 0
            for start in stride(from: 0, to: all.dim(0), by: size) {
                let x = all[start ..< min(all.dim(0), start + size)]
                let rows = x.dim(0)
                let full = Inkling2Math.softcap(Head.full(x).asType(.float32), Head.cap)
                let flags = Head.ints(CBv2NonFiniteLogits.flags(full))
                let winners = Head.ints(argMax(full, axis: -1))
                let top = (0 ..< rows).flatMap { Self.topTwo(full[$0].asArray(Float.self)) }
                // 5, 10 and 3000 tie on the tie row; the first, the last and a loser besides.
                for banned in Set(top + [0, 5, 10, 777, 3000, Int32(Head.n - 1)]).sorted() {
                    for only in [nil, 0, rows - 1] as [Int?] {
                        let bans = (0 ..< rows).map { only == nil || only == $0 ? banned : -1 }
                        let picked = Head.head.greedy(x, without: bans)
                        let expected = try Self.weighted(full, bans: bans)
                        let tokens = Head.ints(picked.selection.tokens)
                        #expect(Head.ints(picked.selection.nonFinite) == flags)
                        for r in 0 ..< rows where flags[r] == 0 {
                            #expect(
                                tokens[r] == expected[r],
                                "rows \(start)+\(size), row \(r), banned \(banned), \(bans)")
                            if bans[r] == winners[r] { wins += 1 }
                            if bans[r] >= 0, top.contains(banned), bans[r] != winners[r] {
                                seconds += 1
                            }
                        }
                        let won = picked.won.asArray(UInt32.self)
                        if !flags.contains(1) {
                            let hits = zip(bans, winners).filter { $0 == $1 }.count
                            #expect(won == [UInt32(hits)])
                        }
                    }
                }
            }
            #expect(wins > 0 && seconds > 0)
        }

        @Test func aBannedTieGivesTheNextOfTheTie() {
            let tie = Head.hidden[4 ..< 5]
            #expect(Head.ints(Head.head.greedy(tie, without: [5]).selection.tokens) == [10])
            #expect(Head.ints(Head.head.greedy(tie, without: [10]).selection.tokens) == [5])
            #expect(Head.ints(Head.head.greedy(tie, without: [3000]).selection.tokens) == [5])
            #expect(Head.ints(Head.head.greedy(tie, without: [-1]).selection.tokens) == [5])
        }

        /// The first request whose banned token wins compiles nothing.
        @Test func theSecondStageNeedsNoKernelTheWarmUpDidNotBuild() {
            Inkling2CertifiedHead.censusEnabled = true
            defer { Inkling2CertifiedHead.censusEnabled = false }
            Head.head.warm()
            let warmed = Head.censusOfThisHead()
            for rows in 1 ... 8 {
                let x = Head.hidden[0 ..< 4]
                let h = concatenated([x, x], axis: 0)[0 ..< rows]
                let winner = Head.ints(Head.head.greedy(h).tokens)[0]
                let picked = Head.head.greedy(
                    h, without: [winner] + Array(repeating: -1, count: rows - 1))
                #expect(picked.won.asArray(UInt32.self) == [1])
                #expect(Head.ints(picked.selection.tokens)[0] != winner)
            }
            #expect(Head.censusOfThisHead() == warmed)
        }

        private final class Taker: CBv2CertifiedTokenModel {
            let cbv2SupportsCertifiedTokens = true
            let cbv2CertifiedVocabularySize = 100
            var cbv2CertifiedBanCeiling: Float?
            init(_ ceiling: Float?) { cbv2CertifiedBanCeiling = ceiling }
        }
        private final class Refuser: CBv2CertifiedTokenModel {
            let cbv2SupportsCertifiedTokens = true
            let cbv2CertifiedVocabularySize = 100
        }

        @Test func onlyOneBannedTokenIsABan() {
            let taker = Taker(-61)
            #expect(taker.certifiedBans([[7: -100]]) == [7])
            #expect(taker.certifiedBans([[7: -100], [:], [7: -90]]) == [7, -1, 7])
            #expect(taker.certifiedBans([[0: -100], [99: -100]]) == nil)
            #expect(taker.certifiedBans([[:], [:]]) == nil)
            for bias: [Int: Float] in [
                [7: -100, 8: -100], [7: -100, 8: 1], [7: 100], [7: 0], [7: -61], [7: -60],
                [7: -.infinity], [7: .nan], [-1: -100], [100: -100],
            ] {
                #expect(taker.certifiedBans([bias]) == nil, "\(bias)")
                #expect(taker.certifiedBans([[7: -100], bias]) == nil, "\(bias)")
            }
            #expect(Taker(nil).certifiedBans([[7: -100]]) == nil)
            #expect(Refuser().certifiedBans([[7: -100]]) == nil)
        }

        // MARK: Through the engine

        static let vocabulary = 256

        static func target() throws -> Inkling2Model {
            let config: [String: Any] = [
                "model_type": "inkling2_loop",
                "text_config": [
                    "hidden_size": 256, "num_hidden_layers": 6, "vocab_size": vocabulary,
                    "unpadded_vocab_size": 250, "num_attention_heads": 4,
                    "num_key_value_heads": 2, "head_dim": 64, "d_rel": 4, "rel_extent": 24,
                    "log_scaling_n_floor": 8, "log_scaling_alpha": 0.5,
                    "qk_l2_clip_threshold": 8.0, "rel_l2_clip_threshold": 2.0,
                    "local_layer_ids": [0, 2, 4], "sconv_kernel_size": 4,
                    "final_logit_softcapping": 30.0, "sliding_window_size": 24,
                    "n_layers_per_attn_res_block": 2, "n_routed_experts": 8,
                    "num_experts_per_tok": 2, "intermediate_size": 32,
                    "loop_config": [
                        "core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8,
                    ],
                ] as [String: Any],
                "mtp_config": [
                    "hidden_size": 256, "num_hidden_layers": 3, "num_attention_heads": 4,
                    "num_key_value_heads": 2, "head_dim": 64, "intermediate_size": 64,
                    "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0, "local_layer_ids": [0, 2],
                    "sliding_window_size": 16, "block_size": 8, "markov_rank": 16,
                    "markov_head_type": "rnn_hidden", "target_layer_ids": [1, 5, 8, 10],
                ] as [String: Any],
            ]
            let model = Inkling2Model(
                try SyntheticModel.configuration(Inkling2Configuration.self, config))
            SyntheticModel.randomize(model, seed: 41)
            _ = model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map {
                        (
                            $0.0,
                            $0.1.dtype == .float32 && !Inkling2Checkpoint.keepsFP32($0.0)
                                ? $0.1.asType(.bfloat16) : $0.1
                        )
                    }))
            eval(model)
            return model
        }

        static func drafter(_ target: Inkling2Model) throws -> Inkling2DSparkDrafter {
            let configuration = Inkling2DSparkConfiguration(
                hiddenSize: 256, numHiddenLayers: 3, numAttentionHeads: 4, numKeyValueHeads: 2,
                headDim: 64, intermediateSize: 64, localLayerIds: [0, 2], slidingWindowSize: 64,
                blockSize: 8, markovRank: 16, targetLayerIds: [1, 5, 8, 10],
                vocabularySize: 250, paddedVocabularySize: vocabulary,
                finalLogitSoftcapping: 30, targetLayerVisits: 10)
            try configuration.validate()
            let model = Inkling2DSparkModel(configuration)
            SyntheticModel.randomize(model, seed: 19)
            _ = model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            eval(model)
            model.prepareDerivedWeights()
            return Inkling2DSparkDrafter(
                model: model, target: target, requiredVerificationMode: .rectangularExact,
                commitsAcceptedPrefixPerRow: true
            ).withServingLimits()
        }

        struct Served {
            var tokens: [[Int]]
            /// Verify calls with a ban through the certified head, by rows.
            var banned: [Int: UInt64]
            var won: UInt64
            var drafted: Int
        }

        static func serve(
            _ target: Inkling2Model, drafting: Bool, switchedOn: Bool, biases: [[Int: Float]],
            tokens: Int = 24
        ) async throws -> Served {
            let scope: @Sendable (() -> Void) -> Void = { step in
                Inkling2Model.$certifiedBanOverride.withValue(switchedOn) { step() }
            }
            func counts() -> (banned: [Int: UInt64], won: UInt64) {
                Inkling2BanTally.shared.settleForTesting()
                return (
                    CBv2WayCounts.bySize(.bannedToken),
                    CBv2WayCounts.bySize(.bannedTokenWon).reduce(0) {
                        $0 + UInt64($1.key) * $1.value
                    }
                )
            }
            let before = counts()
            var drafted = 0
            let outputs: [[Int]] = try await Inkling2Model.$certifiedBanOverride.withValue(
                switchedOn
            ) {
                try await EngineLoopV2.$stepTaskLocalScopeForTesting.withValue(scope) {
                    let kinds = target.cbv2LayerKinds
                    let paged = try PagedKVBackend(
                        layerKinds: kinds,
                        config: .init(
                            capacityBytes: Inkling2DSparkDrafter.roomForTests(32 << 20),
                            dtype: .bfloat16, maxPrefillChunk: 32, nominalMaxSequenceLength: 256,
                            segmentSizeBytes: 1 << 20,
                            layerDTypes: Array(repeating: .bfloat16, count: kinds.count)))
                    let storage = paged.makeLayerCaches()
                    var config = CBv2MTPConfig()
                    if drafting {
                        config = Inkling2DSparkDrafter.defaultMTPConfig(
                            maxDraftTokens: 3, adaptive: false)
                        config.logitBiasSpeculation = true
                    }
                    let engine = EngineV2(
                        model: CBv2SteppableLanguageModelAdapter(target), layerKinds: kinds,
                        backend: paged,
                        cacheProvider: CBv2LayerCacheBank(
                            caches: target.newCacheV2 { index, _ in storage[index] }),
                        sampler: CBv2DefaultSampler(),
                        schedulerConfig: .init(
                            maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256,
                            prefillChunkSize: 16, maxWaiting: 8, enablePrefixCache: false),
                        admissionConfig: .init(watermarkFraction: 0),
                        mtpDrafter: drafting ? try drafter(target) : nil, mtpConfig: config)
                    let streams = try biases.enumerated().map { index, bias in
                        try engine.submit(
                            .init(
                                id: .init(UInt64(index + 1)),
                                promptTokens: [2, 7, 13, 19, 5, 11, 17, 23, 3, 9 + index],
                                sampling: .init(temperature: 0, logitBias: bias),
                                maxTokens: tokens, prefixCacheEnabled: false))
                    }
                    var outputs: [[Int]] = []
                    for stream in streams {
                        outputs.append(
                            try await cbv2CollectFinished(
                                stream, timeoutSeconds: 180, expectedTokens: tokens
                            ).tokens)
                    }
                    drafted = engine.mtpMetricsSnapshot()?.draftedTokens ?? 0
                    return outputs
                }
            }
            let after = counts()
            return Served(
                tokens: outputs,
                banned: after.banned.merging(before.banned) { $0 - $1 }.filter { $0.value > 0 },
                won: after.won - before.won, drafted: drafted)
        }

        @Test(.timeLimit(.minutes(10)))
        func answersEqualTheOnesWithoutADrafter() async throws {
            let target = try Self.target()
            let plain = try await Self.serve(
                target, drafting: false, switchedOn: false, biases: [[:]]
            ).tokens[0]
            let frequent = Dictionary(plain.map { ($0, 1) }, uniquingKeysWith: +)
                .sorted { ($0.value, $1.key) > ($1.value, $0.key) }.prefix(3).map(\.key)
            let a = try #require(frequent.first)
            let b = frequent.count > 1 ? frequent[1] : (a + 1) % 250
            var won: UInt64 = 0

            // (requests, whether the certified head may take the round)
            let cases: [(biases: [[Int: Float]], certified: Bool)] =
                frequent.map { ([[$0: Self.ban]], true) } + [
                    ([[a: Self.ban], [:]], true), ([[:], [a: Self.ban]], true),
                    ([[a: Self.ban], [a: Self.ban]], true),
                    ([[a: Self.ban, b: 2]], false), ([[a: -60]], false),
                ]
            for (biases, certified) in cases {
                let alone = try await Self.serve(
                    target, drafting: false, switchedOn: true, biases: biases)
                #expect(alone.banned.isEmpty, "\(biases)")
                let off = try await Self.serve(
                    target, drafting: true, switchedOn: false, biases: biases)
                #expect(off.tokens == alone.tokens, "\(biases)")
                #expect(off.drafted > 0 && off.banned.isEmpty, "\(biases)")
                let on = try await Self.serve(
                    target, drafting: true, switchedOn: true, biases: biases)
                #expect(on.tokens == alone.tokens, "\(biases)")
                #expect(on.drafted > 0 && on.banned.isEmpty != certified, "\(biases) \(on.banned)")
                won += on.won
            }
            #expect(won > 0, "no round whose banned token had won")
        }

        /// Three rows of four positions are more than the certified head takes: it declines, and
        /// the bias must still be in the choice. Two different bans never reach it together.
        @Test(.timeLimit(.minutes(10)))
        func aDeclinedOfferKeepsTheBias() async throws {
            let target = try Self.target()
            let plain = try await Self.serve(
                target, drafting: false, switchedOn: false, biases: [[:]]
            ).tokens[0]
            let a = try #require(
                Dictionary(plain.map { ($0, 1) }, uniquingKeysWith: +)
                    .max { ($0.value, $1.key) < ($1.value, $0.key) }?.key)
            let b = plain.first { $0 != a } ?? (a + 1) % 250
            for biases: [[Int: Float]] in [
                [[a: Self.ban], [:], [a: Self.ban]], [[a: Self.ban], [b: Self.ban]],
            ] {
                let alone = try await Self.serve(
                    target, drafting: false, switchedOn: true, biases: biases)
                let on = try await Self.serve(
                    target, drafting: true, switchedOn: true, biases: biases)
                #expect(on.tokens == alone.tokens, "\(biases)")
                #expect(on.drafted > 0)
                #expect(on.banned.keys.allSatisfy { $0 <= 8 }, "\(on.banned)")
                for (row, bias) in biases.enumerated() {
                    for token in bias.keys { #expect(!on.tokens[row].contains(token)) }
                }
            }

            // The head has a row per token the model can write, without the padded tail.
            let vocabulary = target.cbv2CertifiedVocabularySize
            let hidden = MLXRandom.normal([3, 3, 256], key: MLXRandom.key(5)).asType(.bfloat16)
            for (rows, fulfilled) in [(2, true), (3, false)] {
                let offer = CBv2CertifiedTokenRequest(
                    vocabularySize: vocabulary,
                    greedy: Array(repeating: true, count: rows * 3), temperature: nil, noise: nil,
                    bans: Array(repeating: 7, count: rows * 3))
                let out = Inkling2Model.$certifiedBanOverride.withValue(true) {
                    Inkling2RowExact.$active.withValue(true) {
                        CBv2CertifiedTokenRequest.$current.withValue(offer) {
                            target.logits(hidden[0 ..< rows])
                        }
                    }
                }
                #expect(offer.isFulfilled == fulfilled, "\(rows) x 3 rows")
                #expect(out.dim(2) == (fulfilled ? 1 : vocabulary))
            }
        }

        @Test func offByDefaultAndOnlyInklingTakesBans() throws {
            #expect(Inkling2Model.certifiedBanKey == "DARKBLOOM_INKLING2_CERTIFIED_BAN")
            let target = try Self.target()
            let adapter = CBv2SteppableLanguageModelAdapter(target)
            if !Inkling2Env.isSet(Inkling2Model.certifiedBanKey) {
                #expect(target.cbv2CertifiedBanCeiling == nil)
                #expect(adapter.cbv2CertifiedBanCeiling == nil)
            }
            Inkling2Model.$certifiedBanOverride.withValue(true) {
                #expect(target.cbv2CertifiedBanCeiling == -61)
                #expect(adapter.cbv2CertifiedBanCeiling == -61)
            }
        }
    }
}
