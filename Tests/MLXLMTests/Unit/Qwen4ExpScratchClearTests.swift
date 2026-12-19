import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {
    /// Every Qwen4Exp and DiffusionGemma kernel source with threadgroup arrays
    /// zeroes them with one `threadgroup_clear` after their last use. Only a
    /// marked return of the whole threadgroup may come first, before any use. An
    /// array a source never touches stays out of the clear, so it is not allocated.
    @Suite("Qwen4Exp threadgroup scratch clearing")
    struct Qwen4ExpScratchClearTests {
        static let wholeGroupReturn =
            "The whole threadgroup returns here, before it uses threadgroup memory."

        static let sources: [(String, String)] = [
            ("steel QSA", qwen4SparseGQASteelSource(gqa: 12)),
            ("steel QSA GQA 8", qwen4SparseGQASteelSource(gqa: 8)),
            ("steel QSA key-major", qwen4SparseGQASteelKeyMajorSource(gqa: 8)),
            ("parallel QSA scores", Qwen4ExpParallelQSA.scoresSource(gqa: 12)),
            ("parallel QSA values", Qwen4ExpParallelQSA.valuesSource(gqa: 8)),
            (
                "batched QSA scores",
                Qwen4ExpBatchedSparseQSA.rowsSource(
                    Qwen4ExpParallelQSA.scoresSource(gqa: 12), scoreBank: false)
            ),
            (
                "batched QSA values",
                Qwen4ExpBatchedSparseQSA.rowsSource(
                    Qwen4ExpParallelQSA.valuesSource(gqa: 12), scoreBank: true)
            ),
            ("decode PV scores", Qwen4ExpDecodePV.scoresSource(gqa: 12)),
            ("decode PV values", Qwen4ExpDecodePV.valuesSource(gqa: 8)),
            ("sparse split staged K", Qwen4ExpQSASparseSplit.source(keyMode: 0)),
            ("sparse split direct K", Qwen4ExpQSASparseSplit.source(keyMode: 1)),
            ("steel indexer", qwen4SteelIndexerScoreSource),
            ("indexer score", qwen4IndexerScoreSource),
            ("indexer staged score", qwen4IndexerScoreStagedSource),
            ("indexer top-k", qwen4IndexerTopKSource),
            ("indexer compact top-k", qwen4IndexerTopKCompactSource),
            ("legacy indexer top-k", qwen4LegacyTopKSource),
            ("legacy indexer compact top-k", qwen4LegacyTopKCompactSource),
            ("narrow score", qwen4NarrowScoreSource),
            ("ascending top-k", qwen4AscendingTopKSource),
            ("decode wide score", qwen4DecodeWideScoreSource),
            ("wide ascending top-k", qwen4WideAscendingTopKSource),
            ("two-stage top-k stage 1", qwen4TwoStageTopKStage1Source),
            ("two-stage top-k stage 2", qwen4TwoStageTopKStage2Source),
            ("batched select scores", Qwen4ExpBatchedSparseSelect.scoresSource(bindings: 2)),
            ("batched select top-k", Qwen4ExpBatchedSparseSelect.topKSource),
            ("wide select score", Qwen4ExpWideSelect.scoreSource),
            ("wide select scores", Qwen4ExpWideSelect.scoresSource(bindings: 2)),
            ("wide select top-k", Qwen4ExpWideSelect.topKSource),
            ("wide select stage-1 top-k", Qwen4ExpWideSelect.topKStage1Source),
            ("fused router", Qwen4ExpFusedRouter.source),
            ("RMSNorm SIMD groups", Qwen4ExpRMSNormKernel.simdGroupsSource),
            ("index query", Qwen4ExpIndexQueryKernel.source),
            ("QSA QK", Qwen4ExpQSAQKKernel.source),
            ("GDN step", Qwen4ExpGDNFusedStep.source),
            ("GDN step rows", Qwen4ExpGDNFusedStep.rowsSource),
            (
                "GDN step vector state",
                Qwen4ExpGDNFusedStep.vecStateSource(Qwen4ExpGDNFusedStep.source, rows: false)
            ),
            (
                "GDN step rows vector state",
                Qwen4ExpGDNFusedStep.vecStateSource(Qwen4ExpGDNFusedStep.rowsSource, rows: true)
            ),
            ("HC norm", qwen4HCNormSource),
            ("HC split", qwen4HCNormHybridSource(rows: 256)),
            ("HC wide", qwen4HCNormHybridWideSource(rows: 256)),
            ("HC fold", qwen4HCNormHybridFoldSource(rows: 256)),
            (
                "HC wide token-minor",
                qwen4HCNormHybridWideOrderedSource(rows: 256, tokenMinor: true)
            ),
            (
                "HC fold token-minor act",
                qwen4HCNormHybridWideActSource(rows: 256, tokenMinor: true, fold: true) ?? ""
            ),
            ("HC wide act", qwen4HCNormHybridWideActSource(rows: 256, tokenMinor: false) ?? ""),
            ("affine QMM", qwen4AffineQMMSource),
            ("K-split QMV", qwen4AffineQMVSplitSource),
            ("K-split QMV token-minor", qwen4AffineQMVSplitTokenMinorSource),
            (
                "MoE front",
                qwen4MoEFrontSourceTemplate.replacingOccurrences(
                    of: "/*EXPERT*/", with: "const uint expert = idx[slot];")
            ),
            (
                "MoE front routed",
                qwen4MoEFrontSourceTemplate.replacingOccurrences(
                    of: "/*EXPERT*/", with: qwen4FrontRouteSource)
            ),
            ("MoE front expert order", qwen4MoEFrontExpertOrderSource),
            ("MoE tail parallel", qwen4MoETailParallelSource),
            ("gather builder", qwen4GatherBuilderSource(experts: 512)),
            ("gather builder 256", qwen4GatherBuilderSource(experts: 256)),
            ("gather tile", qwen4GatherTileSource),
            ("GDN blocked", gdnBlockedSeqSource(blockT: 32)),
            ("GDN blocked DB 16", gdnBlockedSeqSource(blockT: 16, valueBlock: 16)),
            ("GDN deferred y", gdnDeferredSource(blockT: 32)),
            ("GDN pipelined", gdnPipelinedSource),
            ("DiffusionGemma soft embedding", DiffusionGemmaSoftEmbedding.source),
        ]

        @Test(arguments: sources)
        func kernelClearsEveryArrayAfterItsLastUse(kernel: String, body: String) throws {
            let declared = body.matches(of: /threadgroup [\w<>, ]+ (\w+)\[/).map { String($0.1) }
            #expect(!declared.isEmpty, "\(kernel)")
            let calls = body.matches(of: /threadgroup_clear\(([^;]*)\);/)
            try #require(calls.count == 1, "\(kernel)")
            let clear = calls[0].range
            // The arguments after the thread index and thread count.
            let cleared = calls[0].1.split(separator: ",").dropFirst(2).map {
                $0.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            #expect(Set(cleared).isSubset(of: declared), "\(kernel)")

            let returns = body.matches(of: /\breturn\b/).map(\.range)
            #expect(returns.count == body.ranges(of: Self.wholeGroupReturn).count, "\(kernel)")
            for exit in returns {
                let start =
                    body.index(exit.lowerBound, offsetBy: -200, limitedBy: body.startIndex)
                    ?? body.startIndex
                let window = body[start ..< exit.lowerBound]
                #expect(window.contains(Self.wholeGroupReturn), "\(kernel)")
            }

            for name in declared {
                let declaration = try #require(
                    body.firstMatch(
                        of: try Regex("alignas\\(16\\) threadgroup [\\w<>, ]+ \(name)\\[")),
                    "\(kernel): \(name)")
                let uses = body.matches(of: try Regex("\\b\(name)\\b")).map(\.range)
                    .filter {
                        $0.lowerBound >= declaration.range.upperBound
                            && !clear.contains($0.lowerBound)
                    }
                #expect(cleared.contains(name) == !uses.isEmpty, "\(kernel): \(name)")
                guard let firstUse = uses.first else { continue }
                #expect(uses.last!.upperBound < clear.lowerBound, "\(kernel): \(name)")
                for exit in returns {
                    #expect(exit.upperBound < firstUse.lowerBound, "\(kernel): \(name)")
                }
            }
        }

        @Test func sharedHeadersCarryTheHelper() {
            for header in [qwen4SparseGQASteelHeader, qwen4IndexerScoreHeader] {
                #expect(header.hasPrefix(ThreadgroupScratch.metalSource))
            }
        }
    }
}
