import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

/// `DARKBLOOM_INKLING2_DSPARK_ROW_BLOCKS` (`Inkling2DSparkDrafter.rowBlocksEnabled`):
/// a multi-row round's per-row block forwards draft what each row drafts on
/// its own, with no padded context.
@Suite("Inkling2 DSpark per-row blocks", .serialized)
struct Inkling2DSparkRowBlockTests {
    @Test func theSwitchIsOffUnlessSet() {
        #expect(
            !Inkling2DSparkDrafter.environmentSwitch("DARKBLOOM_INKLING2_DSPARK_ROW_BLOCKS_UNSET"))
        if ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_ROW_BLOCKS"] == nil {
            #expect(!Inkling2DSparkDrafter.rowBlocksEnabled)
        }
        Inkling2DSparkDrafter.$rowBlocksOverride.withValue(true) {
            #expect(Inkling2DSparkDrafter.rowBlocksEnabled)
        }
    }

    @Test func rowBlocksMatchPerRowProposals() throws {
        let f = try Inkling2DSparkTests.fixture()
        let drafter = Inkling2DSparkTests.makeDrafter(f)
        let depth = f.model.configuration.draftTokens
        var states: [any CBv2MTPRequestState] = []
        var tokens: [MLXArray] = []
        var seeds: [MLXArray] = []
        var expected: [[Int32]] = []
        for index in 0 ..< f.cases {
            let features = try #require(f.arrays["case\(index).features"])
            let anchor = try #require(f.arrays["case\(index).anchor"]).item(Int32.self)
            let n = features.dim(0)
            let state = drafter.makeRequestState()
            try drafter.configureRequestState(state, maximumSequenceLength: n + 64)
            drafter.observeCommittedTarget(
                .init(
                    tokens: MLXArray.zeros([1, n], dtype: .int32),
                    hidden: features.reshaped(1, n, -1)),
                requestState: state)
            states.append(state)
            tokens.append(MLXArray([anchor]).reshaped(1, 1))
            seeds.append(features[(n - 1)...].reshaped(1, 1, -1))
            expected.append(
                Inkling2DSparkTests.directProposal(
                    f, features: features, anchor: anchor, depth: depth
                ).drafts)
        }
        #expect(states.count > 1)
        // Other suites run joint rounds at the same time, so only growth is compared.
        let counted = CBv2WayCounts.bySize(.rowBlocks)[states.count] ?? 0
        let drafts = Inkling2DSparkDrafter.$rowBlocksOverride.withValue(true) {
            drafter.draftBlock(
                tokens: tokens, hidden: seeds, requestStates: states, depth: depth)
        }
        #expect((CBv2WayCounts.bySize(.rowBlocks)[states.count] ?? 0) > counted)
        eval([drafts] + states.flatMap { drafter.evaluationTargets(for: $0) })
        // No padding: a row's block is its lone block. Only the batched Markov
        // head may move a draft, and only across a bf16 near-tie.
        var exactRows = 0
        for (index, row) in expected.enumerated() {
            let batched = drafts[index].asArray(Int32.self)
            let margins = try #require(f.arrays["case\(index).trace.margins"]).asArray(Float.self)
            if let step = row.indices.first(where: { batched[$0] != row[$0] }) {
                #expect(
                    margins[step] <= 0.25,
                    "row \(index) step \(step): row blocks \(batched) per-row \(row)")
            } else {
                exactRows += 1
            }
            #expect(states[index].stagedInputCount == depth)
        }
        #expect(exactRows * 2 > expected.count)
        for state in states {
            drafter.finalizeRound(
                requestState: state, confirmedInputTokens: 1,
                committedDraftTokens: MLXArray.zeros([1, 0], dtype: .int32),
                committedTargetHidden: MLXArray.zeros([1, 0, f.model.configuration.featureWidth]))
            drafter.releaseRequestState(state)
        }
    }
}
