// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `DARKBLOOM_GEMMA4_MTP_WIDE_WINDOWS`: a verify window of 8 to 11 rows gives
/// each row the bits it has in a step of 2 to 7 rows, in Gemma 4's dense banks
/// (their real sizes) and in its routed experts. In the dense banks only as far
/// as the chip's row kernel reaches (`rowKernelEnds`).
@Suite("Gemma 4 wide verify windows", .serialized)
struct Gemma4WideWindowsTests {
    /// Requests x positions of the windows a depth table could ask for.
    static let windows = [(4, 2), (2, 4), (3, 3), (5, 2), (11, 1)]

    /// From how many rows on MLX leaves the row kernel for a view with a leading
    /// dimension too (`get_qmv_batch_limit`, for 2,049 to 4,096 inputs). M3 and
    /// later and every Ultra keep it for all windows here. M1 and M2 leave it
    /// earlier, and so do older families and GitHub's virtual GPU.
    private static func rowKernelEnds(outputs: Int) -> Int {
        let family = AffineQuantizedVectors.family()
        if family >= 15 || AffineQuantizedVectors.architecture.hasSuffix("d") { return 12 }
        if family >= 13 { return outputs > 4096 ? 6 : 10 }
        return outputs > 4096 ? 10 : 12
    }

    private func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
        eval(a, b)
        return a.shape == b.shape && a.dtype == b.dtype
            && a.asData(access: .copy).data == b.asData(access: .copy).data
    }

    private func rows(_ count: Int, _ width: Int, _ seed: UInt64) -> MLXArray {
        MLXRandom.normal([count, 1, width], key: MLXRandom.key(seed)).asType(.bfloat16)
    }

    /// The rows in steps of at most four requests, as they decode without drafts.
    private func inSteps(_ x: MLXArray, _ body: (MLXArray) -> MLXArray) -> MLXArray {
        // Never a step of one: MLX has another kernel for it.
        var parts: [MLXArray] = []
        var at = 0
        while at < x.dim(0) {
            let left = x.dim(0) - at
            let take = left == 5 ? 3 : min(4, left)
            parts.append(body(x[at ..< (at + take)]))
            at += take
        }
        return concatenated(parts, axis: 0)
    }

    /// Outputs of the joint query, key and value bank, the attention's output,
    /// the joint gate and up, and the feed-forward's down.
    @Test(arguments: [(2816, 8192), (2816, 2816), (2816, 4224), (2112, 2816)])
    func denseBanksKeepTheBitsOfSmallSteps(_ inputs: Int, _ outputs: Int) throws {
        let weight = (MLXRandom.normal([outputs, inputs], key: MLXRandom.key(3)) * 0.02)
            .asType(.bfloat16)
        let bank = QuantizedLinear(weight: weight, bias: nil, groupSize: 64, bits: 8)
        eval(bank)
        for (index, (requests, positions)) in Self.windows.enumerated() {
            let count = requests * positions
            let x = rows(count, inputs, UInt64(40 + index))
            let window = SwitchGLUSortScope.$minimumAssignments.withValue(89) {
                Gemma4BatchDecodeProjection.linear(bank, x.reshaped(requests, positions, inputs))
            }
            #expect(window.shape == [requests, positions, outputs])
            // Not claimed from there on: the other kernel rounds differently.
            guard count < Self.rowKernelEnds(outputs: outputs) else { continue }
            let steps = inSteps(x) { bank($0) }
            #expect(
                same(window.reshaped(count, 1, outputs), steps),
                "\(inputs) to \(outputs), \(requests) x \(positions)")
        }
        // Twelve rows are not claimed: the call is the module's own there, and
        // without a scope or below 8 rows.
        let twelve = rows(12, inputs, 59).reshaped(4, 3, inputs)
        let own = SwitchGLUSortScope.$minimumAssignments.withValue(89) {
            Gemma4BatchDecodeProjection.linear(bank, twelve)
        }
        #expect(same(own, bank(twelve)))
        let x = rows(8, inputs, 60).reshaped(4, 2, inputs)
        #expect(same(Gemma4BatchDecodeProjection.linear(bank, x), bank(x)))
        let small = rows(6, inputs, 61).reshaped(2, 3, inputs)
        let scoped = SwitchGLUSortScope.$minimumAssignments.withValue(89) {
            Gemma4BatchDecodeProjection.linear(bank, small)
        }
        #expect(same(scoped, bank(small)))
    }

    @Test func expertsKeepTheBitsOfSmallSteps() throws {
        let experts = SwitchGLU(
            inputDims: 2816, hiddenDims: 704, numExperts: 32, activation: geluApproximate)
        let weights = experts.parameters().flattened().enumerated().map { index, entry in
            (
                entry.0,
                (MLXRandom.normal(entry.1.shape, key: MLXRandom.key(UInt64(70 + index))) * 0.02)
                    .asType(.bfloat16)
            )
        }
        try experts.update(parameters: .unflattened(weights), verify: .all)
        quantize(model: experts, groupSize: 32, bits: 4)
        eval(experts)
        for (index, (requests, positions)) in Self.windows.enumerated() {
            let count = requests * positions
            let x = rows(count, 2816, UInt64(80 + index))
            let picks = argPartition(
                MLXRandom.normal([count, 1, 32], key: MLXRandom.key(UInt64(90 + index))), kth: 8,
                axis: -1)[.ellipsis, ..<8].asType(.uint32)
            func run(_ x: MLXArray, _ picks: MLXArray) -> MLXArray { experts(x, picks) }
            let window = SwitchGLUSortScope.$minimumAssignments.withValue(89) {
                run(x.reshaped(requests, positions, 2816), picks.reshaped(requests, positions, 8))
            }
            var parts: [MLXArray] = []
            for at in 0 ..< count {
                parts.append(run(x[at ..< (at + 1)], picks[at ..< (at + 1)]))
            }
            #expect(
                same(window.reshaped(count, 1, 8, 2816), concatenated(parts, axis: 0)),
                "\(requests) x \(positions)")
        }
    }

    /// Off unless asked for; the scope ends where 11 rows of 8 experts end.
    @Test func theDrafterAsksForItOnlyWhenOn() throws {
        SwitchGLUSortScope.$minimumAssignments.withValue(89) {
            #expect(!SwitchGLU.sorts(assignments: 88) && SwitchGLU.sorts(assignments: 96))
        }
        #expect(SwitchGLU.sorts(assignments: 64) && !SwitchGLU.sorts(assignments: 56))
        #expect(
            ProcessInfo.processInfo.environment[Gemma4CBv2MTPDrafter.wideWindowsKey] == nil)
    }
}
