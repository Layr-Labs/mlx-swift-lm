// Copyright © 2026 Eigen Labs.
//
// Stage (4) of `LogitsPipelineV2`: a sampled row whose top-k is small sorts
// only its candidates (`applyTopKFirst`) and keeps the full sort's tokens;
// the full sort itself is unchanged; greedy rows are left as they are.
// Synthetic rows on the CPU (a kernel test: MLX needs its Metal library
// loaded); a filter oracle, not a claim about model logits.

import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLMCommon

extension KernelTests {
    @Suite("Top-k-first filtering")
    struct LogitsTopKFirstTests {
        static let vocab = 4_096
        typealias Row = (topK: Int32, topP: Float, minP: Float)

        static func logits(rows: Int, seed: UInt64) -> MLXArray {
            MLXRandom.normal([rows, vocab], key: MLXRandom.key(seed)) * 4
        }

        static func columns(_ rows: [Row]) -> (topK: MLXArray, topP: MLXArray, minP: MLXArray) {
            (
                MLXArray(rows.map { $0.topK }).reshaped([rows.count, 1]),
                MLXArray(rows.map { $0.topP }).reshaped([rows.count, 1]),
                MLXArray(rows.map { $0.minP }).reshaped([rows.count, 1])
            )
        }

        /// Stage (4) as it was: one full sort, scattered back through the
        /// inverse permutation.
        static func reference(_ logits: MLXArray, _ rows: [Row]) -> MLXArray {
            let (topK, topP, minP) = columns(rows)
            let vocab = logits.dim(-1)
            let sortedIndices = argSort(-logits, axis: -1)
            let sortedLogits = takeAlong(logits, sortedIndices, axis: -1)
            let probs = softmax(sortedLogits, axis: -1)
            let cumulative = cumsum(probs, axis: -1)
            let ranks = MLXArray(Array(0 ..< Int32(vocab))).reshaped([1, vocab])
            var keep = ranks .< topK
            keep = keep .&& ((cumulative - probs) .<= topP)
            keep = keep .&& (probs .>= (minP * probs[0..., ..<1]))
            let masked = which(keep, sortedLogits, MLXArray(-Float.infinity))
            let inverse = putAlong(
                MLXArray.zeros(like: sortedIndices), sortedIndices,
                values: broadcast(ranks.asType(sortedIndices.dtype), to: sortedIndices.shape),
                axis: -1)
            return takeAlong(masked, inverse, axis: -1)
        }

        static func filtered(_ logits: MLXArray, _ rows: [Row], sampled: [Bool]? = nil) -> MLXArray
        {
            let (topK, topP, minP) = columns(rows)
            let plan = LogitsPipelineV2.TopKFirstPlan(
                topKs: rows.map { $0.topK }, sampled: sampled ?? rows.map { _ in true },
                vocabSize: vocab, enabled: true)
            return LogitsPipelineV2.applyTopKTopPMinP(
                logits, topK: topK, topP: topP, minP: minP, topKFirst: plan)
        }

        static func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
            all(a .== b).item(Bool.self)
        }

        static let sampledRows: [Row] = [
            (1, 2, 0), (5, 0.9, 0), (40, 0.95, 0), (64, 0.95, 0.05), (300, 0.5, 0),
            (1_024, 2, 0.1), (64, 0, 0), (20, 2, 0),
        ]

        @Test func theFullSortIsUnchanged() {
            Device.withDefaultDevice(.cpu) {
                let disabled = Int32(Self.vocab)
                let rows: [Row] = Self.sampledRows + [(disabled, 0.9, 0), (disabled, 2, 0.05)]
                for seed in UInt64(0) ..< 4 {
                    let logits = Self.logits(rows: rows.count, seed: seed)
                    let (topK, topP, minP) = Self.columns(rows)
                    let full = LogitsPipelineV2.applyFullSort(
                        logits, topK: topK, topP: topP, minP: minP)
                    #expect(Self.same(full, Self.reference(logits, rows)), "seed \(seed)")
                }
            }
        }

        @Test func topKFirstKeepsTheFullSortsTokens() {
            Device.withDefaultDevice(.cpu) {
                for seed in UInt64(10) ..< 18 {
                    let logits = Self.logits(rows: Self.sampledRows.count, seed: seed)
                    #expect(
                        Self.same(
                            Self.filtered(logits, Self.sampledRows),
                            Self.reference(logits, Self.sampledRows)),
                        "seed \(seed)")
                }
            }
        }

        /// Each row's filter depends on its own parameters only: a row gets the
        /// same result alone and beside a full-sort row and a greedy row.
        @Test func mixedBatchesKeepEachRowsOwnFilter() {
            Device.withDefaultDevice(.cpu) {
                let disabled = Int32(Self.vocab)
                let rows: [Row] = [(40, 0.95, 0), (disabled, 0.9, 0), (disabled, 2, 0)]
                let sampled = [true, true, false]
                let logits = Self.logits(rows: rows.count, seed: 21)
                let mixed = Self.filtered(logits, rows, sampled: sampled)
                #expect(Self.same(mixed, Self.reference(logits, rows)))
                let alone = Self.filtered(logits[0 ..< 1], [rows[0]])
                #expect(Self.same(alone, mixed[0 ..< 1]))
            }
        }

        @Test func greedyRowsBesideTopKFirstRowsAreLeftAsTheyAre() {
            Device.withDefaultDevice(.cpu) {
                let rows: [Row] = [(64, 0.95, 0), (Int32(Self.vocab), 2, 0)]
                let plan = LogitsPipelineV2.TopKFirstPlan(
                    topKs: rows.map { $0.topK }, sampled: [true, false], vocabSize: Self.vocab,
                    enabled: true)
                #expect(plan?.needsFullSort == false && plan?.width == 64)
                let logits = Self.logits(rows: 2, seed: 31)
                let result = Self.filtered(logits, rows, sampled: [true, false])
                #expect(Self.same(result[1 ..< 2], logits[1 ..< 2]))
                #expect(Self.same(result, Self.reference(logits, rows)))
            }
        }

        @Test func onlySmallSampledTopKsTakeThePath() {
            let limit = Int32(LogitsPipelineV2.topKFirstLimit)
            func plan(_ topKs: [Int32], sampled: [Bool]? = nil, enabled: Bool = true)
                -> LogitsPipelineV2.TopKFirstPlan?
            {
                LogitsPipelineV2.TopKFirstPlan(
                    topKs: topKs, sampled: sampled ?? topKs.map { _ in true },
                    vocabSize: Self.vocab,
                    enabled: enabled)
            }
            #expect(plan([limit])?.width == Int(limit))
            #expect(plan([limit + 1]) == nil)
            #expect(plan([Int32(Self.vocab)]) == nil)
            #expect(plan([0]) == nil)
            #expect(plan([40], enabled: false) == nil)
            #expect(plan([40, 40], sampled: [false, false]) == nil)
            let mixed = plan([40, limit + 1])
            #expect(mixed?.width == 40 && mixed?.needsFullSort == true)
        }

        @Test func theSwitchIsOnOnlyForOnWords() {
            let key = "DARKBLOOM_CBV2_TOPK_FIRST"
            for on in ["1", "on", "true", "yes", " ON "] {
                #expect(LogitsPipelineV2.topKFirstSwitch(environment: [key: on]), "\(on)")
            }
            for off in ["0", "off", "false", "no", "", "2"] {
                #expect(!LogitsPipelineV2.topKFirstSwitch(environment: [key: off]), "\(off)")
            }
            #expect(!LogitsPipelineV2.topKFirstSwitch(environment: [:]))
        }
    }
}
