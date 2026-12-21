import MLX
import Testing
@testable import MLXVLM

struct Gemma4RowScatterTests {
    @Test func matchesExpandedMask() throws {
        let mask = MLXArray([false, true, false, true, true, false], [2, 3])
        func run(_ enabled: Bool, count: Int = 3) throws -> MLXArray {
            try gemma4ScatterVisualRows(input: MLXArray.zeros([2, 3, 4]), mask: mask,
                source: MLXArray(0 ..< (count * 4)).asType(.float32).reshaped(count, 4), enabled: enabled)
        }
        let baseline = try run(false)
        let actual = try run(true)
        #expect(actual.asArray(Float.self) == baseline.asArray(Float.self))
        #expect(throws: (any Error).self) { try run(true, count: 2) }
    }
}
