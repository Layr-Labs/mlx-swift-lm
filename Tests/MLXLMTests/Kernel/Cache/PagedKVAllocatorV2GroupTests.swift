import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {

    @Suite struct PagedKVAllocatorV2GroupTests {
        private enum DeviceEvaluation: Error { case refused }

        @Test func groupSwitchSelectsChunkedMetadataAndRollsBackWithParent() throws {
            let pageBytes = 16 << 10
            let key = PagedKVGroupKey(kvHeads: 1, headDim: 256, dtype: .bfloat16)
            func makeGroup(allocatorV2: Bool) throws -> PagedKVGroup {
                let layout = try PagedKVSegmentLayout(
                    pageBytes: pageBytes, targetBytes: pageBytes * 17,
                    maximumBufferBytes: 1 << 30)
                return PagedKVGroup(
                    key: key, pageCount: 0, pageSize: 16, dtype: .bfloat16,
                    segmentLayout: layout, allocatorV2: allocatorV2)
            }
            let parent = try makeGroup(allocatorV2: false)
            let v2 = try makeGroup(allocatorV2: true)
            let fixed = PagedKVGroup(
                key: key, pageCount: 17, pageSize: 16, dtype: .bfloat16, allocatorV2: true)
            #expect(!parent.allocatorV2Enabled && v2.allocatorV2Enabled)
            #expect(!fixed.allocatorV2Enabled)
            #expect(parent.allocatorV2Stats == nil && v2.allocatorV2Stats != nil)
            #expect(!parent.metadataIsChunked && v2.metadataIsChunked)

            for group in [parent, v2] {
                let plan = try group.planGrowth(usablePages: 32)
                #expect(plan.segmentIDs.count == 2)
                let prepared = try group.prepareGrowth(
                    plan, evaluate: { _ in throw DeviceEvaluation.refused }, hostZeroed: true)
                #expect(group.freeList.isEmpty, "prepareGrowth must not publish free pages")
                group.installGrowth(prepared)
            }
            #expect(parent.pageCount == v2.pageCount)
            #expect(parent.freeList == v2.freeList)
            #expect(parent.refCounts == v2.refCounts)
            #expect(parent.generations == v2.generations)

            var parentPages: [Int32] = []
            var v2Pages: [Int32] = []
            var parentHint: Int32?
            var v2Hint: Int32?
            for _ in 0 ..< 20 {
                let p = parent.allocatePage(after: parentHint) { _ in }
                let q = v2.allocatePage(after: v2Hint) { _ in }
                parentPages.append(p)
                v2Pages.append(q)
                parentHint = p
                v2Hint = q
            }
            #expect(parentPages == v2Pages)
            #expect(parent.refCounts == v2.refCounts)
            #expect(parent.generations == v2.generations)
            #expect(v2.allocatorV2Stats?.placements == 20)

            parent.release(parentPages) { _ in false }
            v2.release(v2Pages) { _ in false }
            #expect(parent.freeList == v2.freeList)
            #expect(parent.refCounts == v2.refCounts)

            for group in [parent, v2] {
                group.pagesReserved = 0
                group.trimSegments { _ in }
            }
            #expect(parent.segments.isEmpty && v2.segments.isEmpty)
            #expect(parent.freeList == v2.freeList)
            #expect(parent.refCounts == v2.refCounts)
            #expect(parent.generations == v2.generations)
        }

        @Test func checkpointImportRejectsMismatchedTailPolicyAndAcceptsMatchingEmptyStaging()
            throws
        {
            let key = PagedKVGroupKey(kvHeads: 2, headDim: 64, dtype: .float16)
            let pageSize = 16
            let pageBytes = try key.bytesPerToken() * pageSize
            let target = 1_025 * pageBytes
            let legacy = try PagedKVSegmentLayout(
                pageBytes: pageBytes, targetBytes: target, maximumBufferBytes: 1 << 30)
            let bounded = try PagedKVSegmentLayout(
                pageBytes: pageBytes, targetBytes: target, maximumBufferBytes: 1 << 30,
                tailPolicy: .boundedQuantum)
            let legacyGroup = PagedKVGroup(
                key: key, pageCount: 0, pageSize: pageSize, dtype: .float16,
                segmentLayout: legacy)
            let boundedGroup = PagedKVGroup(
                key: key, pageCount: 0, pageSize: pageSize, dtype: .float16,
                segmentLayout: bounded)
            let legacySource = CBv2PagedCheckpointStorage.Group(
                layout: legacy, segments: [:], pages: [])
            let boundedSource = CBv2PagedCheckpointStorage.Group(
                layout: bounded, segments: [:], pages: [])
            #expect(throws: CBv2CompleteCheckpointError.incompatibleCheckpoint) {
                _ = try legacyGroup.planImport(boundedSource, additionalReservedPages: 0)
            }
            #expect(throws: CBv2CompleteCheckpointError.incompatibleCheckpoint) {
                _ = try boundedGroup.planImport(legacySource, additionalReservedPages: 0)
            }
            let legacyPlan = try legacyGroup.planImport(
                legacySource, additionalReservedPages: 0)
            #expect(legacyPlan.importedIDs.isEmpty)
            #expect(legacyPlan.layout.segmentTailPolicy == .powerOfTwo)
            let boundedPlan = try boundedGroup.planImport(
                boundedSource, additionalReservedPages: 0)
            #expect(boundedPlan.importedIDs.isEmpty)
            #expect(boundedPlan.layout.segmentTailPolicy == .boundedQuantum)
            #expect(boundedPlan.layout.tailQuantumPages == 16)
        }
    }
}
