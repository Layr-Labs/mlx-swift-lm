import Testing
@testable import MLXLMCommon

struct PackedWorkspaceAdmissionTests {
    @Test func onlyOnePhysicalRowPerLease() throws {
        try PagedQuantizedAttentionWorkspace.validateQueryShape([1, 4, 17, 128])
        for shape in [[], [1, 2, 3], [2, 4, 17, 128], [1, 4, 0, 64], [1, -1, 1, 128]] {
            #expect(throws: CBv2KVError.self) {
                try PagedQuantizedAttentionWorkspace.validateQueryShape(shape)
            }
        }
    }
}
