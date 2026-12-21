import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {
    @Suite("Qwen4 sparse batched decode/verify optimization switch")
    struct Qwen4SparseBatchOptParserTests {
        private static let key = "DARKBLOOM_QWEN4_SPARSE_BATCH_OPT"

        @Test func switchIsStrictlyDefaultOff() {
            #expect(Qwen4ExpSparseBatchOptimizations.environmentKey == Self.key)
            #expect(Qwen4ExpSparseBatchOptimizations.parse(nil) == [])
            for raw in ["", " ", "0", "false", "FALSE", "no", "off", " OFF ", "bogus", "16"] {
                #expect(Qwen4ExpSparseBatchOptimizations.parse(raw) == [], "\(raw)")
            }
            #expect(
                Qwen4ExpSparseBatchOptimizations.enabled(modelType: "qwen4_moe", environment: [:])
                    == [])
            #expect(
                Qwen4ExpSparseBatchOptimizations.enabled(
                    modelType: "qwen4_moe_text", environment: [Self.key: "off"]) == [])
        }

        @Test func onWordsSelectEveryPart() {
            for raw in ["1", "true", "TRUE", "yes", "on", " all "] {
                #expect(
                    Qwen4ExpSparseBatchOptimizations.parse(raw) == .all, "\(raw)")
            }
            #expect(
                Qwen4ExpSparseBatchOptimizations.enabled(
                    modelType: "qwen4_moe_text", environment: [Self.key: "all"]) == .all)
        }

        @Test func listsSelectOnlyNamedPartsAndUnknownTokensDisableEverything() {
            #expect(
                Qwen4ExpSparseBatchOptimizations.parse("pipe")
                    == .pipelined)
            #expect(
                Qwen4ExpSparseBatchOptimizations.parse("wide,parts")
                    == [.wideSelect, .adaptivePartitions])
            #expect(
                Qwen4ExpSparseBatchOptimizations.parse("gather+verify")
                    == [.gatherSlots, .verifyBatch])
            #expect(
                Qwen4ExpSparseBatchOptimizations.parse(" pipe , wide , parts , gather , verify ")
                    == .all)
            #expect(
                Qwen4ExpSparseBatchOptimizations.parse("pipe,bogus") == [])
            #expect(
                Qwen4ExpSparseBatchOptimizations.parse("wide,") == [])
            #expect(
                Qwen4ExpSparseBatchOptimizations.parse("all,bogus") == [])
        }

        @Test func scopeIsA3BOnly() {
            let environment = [Self.key: "all"]
            #expect(
                Qwen4ExpSparseBatchOptimizations.enabled(
                    modelType: "qwen4_moe", environment: environment) == .all)
            #expect(
                Qwen4ExpSparseBatchOptimizations.enabled(
                    modelType: "qwen4_moe_text", environment: environment) == .all)
            for modelType in ["qwen4_exp", "qwen4_exp_text", "qwen35_moe", "", nil] {
                #expect(
                    Qwen4ExpSparseBatchOptimizations.enabled(
                        modelType: modelType, environment: environment) == [],
                    "\(modelType ?? "nil")")
            }
            Qwen4ExpSparseBatchOptimizations.$override.withValue(
                Qwen4ExpSparseBatchOptimizations.Flags.all
            ) {
                #expect(
                    Qwen4ExpSparseBatchOptimizations.enabled(
                        modelType: "qwen4_moe", environment: [:]) == .all)
                #expect(
                    Qwen4ExpSparseBatchOptimizations.enabled(
                        modelType: "qwen4_exp", environment: environment) == [])
                Qwen4ExpSparseBatchOptimizations.$override.withValue(
                    Qwen4ExpSparseBatchOptimizations.Flags(rawValue: 0)
                ) {
                    #expect(
                        Qwen4ExpSparseBatchOptimizations.enabled(
                            modelType: "qwen4_moe", environment: environment) == [])
                }
            }
        }

        @Test func adaptivePartitionGeometry() {
            #expect(Qwen4ExpBatchedSparseQSA.adaptivePartitions(rows: 1, width: 1) == 32)
            #expect(Qwen4ExpBatchedSparseQSA.adaptivePartitions(rows: 2, width: 1) == 32)
            #expect(Qwen4ExpBatchedSparseQSA.adaptivePartitions(rows: 3, width: 1) == 32)
            #expect(Qwen4ExpBatchedSparseQSA.adaptivePartitions(rows: 4, width: 1) == 16)
            #expect(Qwen4ExpBatchedSparseQSA.adaptivePartitions(rows: 8, width: 1) == 8)
            #expect(Qwen4ExpBatchedSparseQSA.adaptivePartitions(rows: 2, width: 2) == 16)
            #expect(Qwen4ExpBatchedSparseQSA.adaptivePartitions(rows: 3, width: 4) == 8)
            #expect(Qwen4ExpBatchedSparseQSA.adaptivePartitions(rows: 8, width: 6) == 8)
            #expect(Qwen4ExpBatchedSparseQSA.adaptivePartitions(rows: 4, width: 1, base: 16) == 16)
            #expect(Qwen4ExpBatchedSparseQSA.adaptivePartitions(rows: 4, width: 1, base: 4) == 4)
            #expect(
                Qwen4ExpBatchedSparseQSA.adaptivePartitions(rows: 4, width: 1, kvHeads: 4, base: 32)
                    == 32)
        }

        @Test func b3DecodePartitionTokensAreOutsideAllAndConflictFailsClosed() {
            let all = Qwen4ExpSparseBatchOptimizations.parse("all")
            #expect(all == .all)
            #expect(!all.contains(.decodePartitions16))
            #expect(!all.contains(.decodePartitions8))
            #expect(all.decodePartitions == nil)
            #expect(Qwen4ExpSparseBatchOptimizations.Flags.all.decodePartitions == nil)

            let p16 = Qwen4ExpSparseBatchOptimizations.parse("b3parts16")
            #expect(p16 == [.decodePartitions16])
            #expect(p16.decodePartitions == 16)
            let p8 = Qwen4ExpSparseBatchOptimizations.parse(" b3parts8 ")
            #expect(p8 == [.decodePartitions8])
            #expect(p8.decodePartitions == 8)
            #expect(
                Qwen4ExpSparseBatchOptimizations.parse("pipe,b3parts16")
                    == [.pipelined, .decodePartitions16])
            #expect(
                Qwen4ExpSparseBatchOptimizations.parse("b3parts8+wide")
                    == [.decodePartitions8, .wideSelect])

            for raw in ["all,b3parts16", "b3parts16,all"] {
                let flags = Qwen4ExpSparseBatchOptimizations.parse(raw)
                #expect(flags.contains(.pipelined), "\(raw)")
                #expect(flags.contains(.adaptivePartitions), "\(raw)")
                #expect(flags.contains(.verifyBatch), "\(raw)")
                #expect(flags.contains(.decodePartitions16), "\(raw)")
                #expect(flags.decodePartitions == 16, "\(raw)")
            }

            for raw in [
                "b3parts16,b3parts8", "b3parts8+b3parts16", "pipe,b3parts16,b3parts8",
                "b3parts16,bogus", "b3parts8,", "b3parts32", "b3parts16x", "16",
            ] {
                #expect(Qwen4ExpSparseBatchOptimizations.parse(raw) == [], "\(raw)")
            }
            let both = Qwen4ExpSparseBatchOptimizations.Flags(
                rawValue: Qwen4ExpSparseBatchOptimizations.Flags.decodePartitions16.rawValue
                    | Qwen4ExpSparseBatchOptimizations.Flags.decodePartitions8.rawValue)
            #expect(both.decodePartitions == nil)

            let environment = [Self.key: "b3parts16"]
            #expect(
                Qwen4ExpSparseBatchOptimizations.enabled(
                    modelType: "qwen4_moe", environment: environment) == [.decodePartitions16])
            #expect(
                Qwen4ExpSparseBatchOptimizations.enabled(
                    modelType: "qwen4_moe_text", environment: environment) == [.decodePartitions16])
            #expect(
                Qwen4ExpSparseBatchOptimizations.enabled(
                    modelType: "qwen4_exp", environment: environment) == [])
        }

        @Test func b3DecodePartitionGeometryIsB3PlainDecodeAtBase32() {
            let p16 = Qwen4ExpSparseBatchOptimizations.parse("b3parts16")
            let p8 = Qwen4ExpSparseBatchOptimizations.parse("b3parts8")
            #expect(
                Qwen4ExpBatchedSparseQSA.decodePartitionOverride(
                    rows: 3, width: 1, base: 32, optimizations: p16) == 16)
            #expect(
                Qwen4ExpBatchedSparseQSA.decodePartitionOverride(
                    rows: 3, width: 1, base: 32, optimizations: p8) == 8)
            for (rows, width, base) in [
                (2, 1, 32), (4, 1, 32), (3, 2, 32), (3, 6, 32), (3, 1, 16), (3, 1, 8),
            ] {
                #expect(
                    Qwen4ExpBatchedSparseQSA.decodePartitionOverride(
                        rows: rows, width: width, base: base, optimizations: p16) == nil,
                    "rows \(rows) width \(width) base \(base)")
            }
            #expect(
                Qwen4ExpBatchedSparseQSA.decodePartitionOverride(
                    rows: 3, width: 1, base: 32, optimizations: .all) == nil)
            #expect(
                Qwen4ExpBatchedSparseQSA.decodePartitionOverride(
                    rows: 3, width: 1, base: 32, optimizations: []) == nil)
        }

        @Test func wideAdaptiveGridGeometry() {
            #expect(
                Qwen4ExpWideSelect.adaptiveSubtilesPerSimdgroup(rows: 4, maxBlocks: 4_096) == 2)
            #expect(
                Qwen4ExpWideSelect.adaptiveSubtilesPerSimdgroup(rows: 3, maxBlocks: 4_096) == 1)
            #expect(
                Qwen4ExpWideSelect.adaptiveSubtilesPerSimdgroup(rows: 4, maxBlocks: 513) == 1)
            #expect(
                Qwen4ExpWideSelect.adaptiveSubtilesPerSimdgroup(rows: 1, maxBlocks: 2_051) == 1)
            #expect(
                Qwen4ExpWideSelect.adaptiveSubtilesPerSimdgroup(rows: 8, maxBlocks: 128) == 2)
            #expect(
                Qwen4ExpWideSelect.adaptiveSubtilesPerSimdgroup(rows: 8, maxBlocks: 4_096) == 2)
        }

        @Test func verifyBatchingCoversWidthsTwoToSixOnly() {
            #expect(Qwen4ExpBatchedSparseQSA.batches(width: 1, verify: false))
            #expect(!Qwen4ExpBatchedSparseQSA.batches(width: 2, verify: false))
            for width in 2 ... 6 {
                #expect(Qwen4ExpBatchedSparseQSA.batches(width: width, verify: true), "\(width)")
            }
            #expect(!Qwen4ExpBatchedSparseQSA.batches(width: 7, verify: true))
            #expect(!Qwen4ExpBatchedSparseQSA.batches(width: 8, verify: true))
            let verify = Qwen4ExpSparseBatchOptimizations.parse("verify")
            #expect(verify.contains(.verifyBatch))
            #expect(!verify.contains(.pipelined))
            #expect(!verify.contains(.wideSelect))
        }

        @Test func invocationCountersAreMonotonicAndResettable() {
            Qwen4ExpSparseBatchOptInvocation.resetForTesting()
            #expect(Qwen4ExpSparseBatchOptInvocation.snapshot().pipelinedRows == 0)
            #expect(Qwen4ExpSparseBatchOptInvocation.snapshot().adaptivePartitionRows == 0)
            #expect(Qwen4ExpSparseBatchOptInvocation.snapshot().gatherSlotRows == 0)
            #expect(Qwen4ExpSparseBatchOptInvocation.snapshot().decodePartitionRows == 0)
            Qwen4ExpSparseBatchOptInvocation.recordPipelined(rows: 3)
            Qwen4ExpSparseBatchOptInvocation.recordAdaptivePartitions(rows: 4)
            Qwen4ExpSparseBatchOptInvocation.recordGatherSlots(rows: 5)
            Qwen4ExpSparseBatchOptInvocation.recordDecodePartitions(rows: 6)
            Qwen4ExpSparseBatchOptInvocation.recordPipelined(rows: 0)
            Qwen4ExpSparseBatchOptInvocation.recordDecodePartitions(rows: 0)
            let snapshot = Qwen4ExpSparseBatchOptInvocation.snapshot()
            #expect(snapshot.pipelinedRows == 3)
            #expect(snapshot.adaptivePartitionRows == 4)
            #expect(snapshot.gatherSlotRows == 5)
            #expect(snapshot.decodePartitionRows == 6)
            Qwen4ExpSparseBatchOptInvocation.resetForTesting()
            #expect(Qwen4ExpSparseBatchOptInvocation.snapshot().pipelinedRows == 0)
            #expect(Qwen4ExpSparseBatchOptInvocation.snapshot().decodePartitionRows == 0)
        }
    }
}
