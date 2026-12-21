// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite(.serialized, .tags(.integration))
struct MuseGlimmerDFlashBatchedRequestTests {
    typealias Fixture = MuseGlimmerDFlashEngineFixture
    @Test func batchedPassesMatchPerStatePasses() throws {
        let target = MuseGlimmerDFlashTinyTarget()
        let model = try Fixture.drafter(target: target).model
        let c = model.configuration
        func rows(_ count: Int, _ key: UInt64) -> MLXArray {
            MLXRandom.normal([count, c.contextWidth], key: MLXRandom.key(key))
        }
        // Per state: (rows, position; nil continues).
        let histories: [[(rows: MLXArray, position: Int?)]] = [
            [(rows(5, 1), 0), (rows(3, 2), nil)],
            [(rows(40, 3), 0), (rows(4, 4), 38), (rows(1, 5), nil)],
            [(rows(4, 6), 0), (rows(6, 7), 10)],
        ]
        let single = histories.map { _ in model.makeContextState() }
        for (state, history) in zip(single, histories) {
            for entry in history {
                model.commit(
                    features: entry.rows, at: entry.position ?? state.nextPosition, to: state)
            }
        }
        let batchedStates = histories.map { _ in model.makeContextState() }
        var commits: [MuseGlimmerDFlashDraftModel.ContextCommit] = []
        for step in 0 ..< 3 {
            for (state, history) in zip(batchedStates, histories) where step < history.count {
                commits.append(
                    .init(features: history[step].rows, at: history[step].position, to: state))
            }
        }
        model.commit(commits)
        eval(single.flatMap(\.arrays) + batchedStates.flatMap(\.arrays))
        for (index, (a, b)) in zip(single, batchedStates).enumerated() {
            #expect(a.nextPosition == b.nextPosition && a.firstPosition == b.firstPosition)
            #expect(a.heldPositions == b.heldPositions, "state \(index)")
            let x = try #require(a.visibleContext())
            let y = try #require(b.visibleContext())
            #expect(allClose(x.keys, y.keys, atol: 1e-5).item(Bool.self), "keys \(index)")
            #expect(allClose(x.values, y.values, atol: 1e-5).item(Bool.self), "values \(index)")
        }
        #expect(single.map(\.nextPosition) == [8, 43, 16])
        #expect(single[1].count == c.slidingWindow)

        let embeddings = (0 ..< 3).map {
            MLXRandom.normal([c.blockSize, c.hiddenSize], key: MLXRandom.key(UInt64(10 + $0)))
        }
        let together = model.draftBlocks(embeddings: embeddings, states: batchedStates)
        for (index, state) in single.enumerated() {
            let alone = model.draftBlock(embeddings: embeddings[index], state: state)
            #expect(allClose(alone, together[index], atol: 1e-4).item(Bool.self), "block \(index)")
            let heads = [alone, together[index]].map {
                argMax(target.dflashHeadProduct($0[1 ..< 8, 0...]), axis: -1).asType(.int32)
                    .asArray(Int32.self)
            }
            #expect(heads[0] == heads[1], "proposals \(index)")
        }
    }
}
