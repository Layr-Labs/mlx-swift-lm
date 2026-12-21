import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// W17-14 / W16-05 `refresh2` state machine (`Qwen4ExpSelectorRefresh`):
    /// stride-2 reuse, forward-only successor guards, weak-owner cleanup,
    /// rewind invalidation and activity counters. Runs with synthetic
    /// selections; no selector kernel and no GPU path is exercised here.
    @Suite(.serialized)
    struct Qwen4ExpSelectorRefreshStateTests {
        final class Owner {}

        static let budget = 512

        static func selection(_ value: Int32, width: Int) -> MLXArray {
            MLXArray(
                [Int32](repeating: value, count: width * budget), [1, width, budget])
        }

        static func first(_ array: MLXArray) -> Int32 {
            eval(array)
            return array[0, 0, 0].item(Int32.self)
        }

        static func cleanup() {
            Qwen4ExpSelectorRefresh.resetForTesting()
            Qwen4ExpSelectorRefreshInvocation.reset()
        }

        @Test func widthOneStrideTwoReusesEveryOtherStep() {
            Self.cleanup()
            defer { Self.cleanup() }
            let owner = Owner()
            let key = ObjectIdentifier(owner)
            var computed = 0
            func run(offset: Int) -> (value: Int32, fresh: Bool) {
                let width = 1
                let keyTokens = offset + width
                let maxBlocks = keyTokens / 4
                let result = Qwen4ExpSelectorRefresh.select(
                    owner: owner, key: key, width: width, offset: offset,
                    keyTokens: keyTokens, maxBlocks: maxBlocks, blockBudget: Self.budget
                ) {
                    computed += 1
                    return Self.selection(Int32(computed), width: width)
                }
                return (Self.first(result.selection), result.fresh)
            }
            let first = run(offset: 4096)
            #expect(first.fresh && first.value == 1)
            let reused = run(offset: 4097)
            #expect(!reused.fresh && reused.value == 1)
            #expect(computed == 1)
            let second = run(offset: 4098)
            #expect(second.fresh && second.value == 2)
            #expect(computed == 2)
            let reusedAgain = run(offset: 4099)
            #expect(!reusedAgain.fresh && reusedAgain.value == 2)
            #expect(computed == 2)
            let snapshot = Qwen4ExpSelectorRefreshInvocation.snapshot()
            #expect(snapshot.fresh == 2)
            #expect(snapshot.reused == 2)
            #expect(snapshot.invalidated == 0)
            #expect(Qwen4ExpSelectorRefresh.entryCountForTesting() == 1)
        }

        @Test func verifyWindowReusesAcrossForwardWindows() {
            Self.cleanup()
            defer { Self.cleanup() }
            let owner = Owner()
            let key = ObjectIdentifier(owner)
            var computed = 0
            func run(offset: Int, width: Int) -> (value: Int32, fresh: Bool) {
                let keyTokens = offset + width
                let result = Qwen4ExpSelectorRefresh.select(
                    owner: owner, key: key, width: width, offset: offset,
                    keyTokens: keyTokens, maxBlocks: keyTokens / 4,
                    blockBudget: Self.budget
                ) {
                    computed += 1
                    return Self.selection(Int32(computed), width: width)
                }
                return (Self.first(result.selection), result.fresh)
            }
            let fresh = run(offset: 4096, width: 3)
            #expect(fresh.fresh && fresh.value == 1)
            let reused = run(offset: 4099, width: 3)
            #expect(!reused.fresh && reused.value == 1)
            let next = run(offset: 4102, width: 3)
            #expect(next.fresh && next.value == 2)
            let snapshot = Qwen4ExpSelectorRefreshInvocation.snapshot()
            #expect(snapshot.fresh == 2)
            #expect(snapshot.reused == 1)
            #expect(snapshot.invalidated == 0)
        }

        @Test func nonSuccessorOffsetInvalidatesAndRecomputes() {
            Self.cleanup()
            defer { Self.cleanup() }
            let owner = Owner()
            let key = ObjectIdentifier(owner)
            var computed = 0
            func run(offset: Int) -> Bool {
                let result = Qwen4ExpSelectorRefresh.select(
                    owner: owner, key: key, width: 1, offset: offset,
                    keyTokens: offset + 1, maxBlocks: (offset + 1) / 4,
                    blockBudget: Self.budget
                ) {
                    computed += 1
                    return Self.selection(Int32(computed), width: 1)
                }
                return result.fresh
            }
            #expect(run(offset: 4096))
            #expect(run(offset: 4098))
            #expect(computed == 2)
            let snapshot = Qwen4ExpSelectorRefreshInvocation.snapshot()
            #expect(snapshot.fresh == 2)
            #expect(snapshot.reused == 0)
            #expect(snapshot.invalidated == 1)
        }

        @Test func widthAndBlockGrowthAndShapeGuardsInvalidate() {
            Self.cleanup()
            defer { Self.cleanup() }
            let owner = Owner()
            let key = ObjectIdentifier(owner)
            var computed = 0
            func run(width: Int, offset: Int, maxBlocks: Int? = nil) -> Bool {
                let keyTokens = offset + width
                let result = Qwen4ExpSelectorRefresh.select(
                    owner: owner, key: key, width: width, offset: offset,
                    keyTokens: keyTokens, maxBlocks: maxBlocks ?? keyTokens / 4,
                    blockBudget: Self.budget
                ) {
                    computed += 1
                    return Self.selection(Int32(computed), width: width)
                }
                return result.fresh
            }
            #expect(run(width: 1, offset: 4096, maxBlocks: 1024))
            #expect(run(width: 2, offset: 4096))
            #expect(Qwen4ExpSelectorRefreshInvocation.snapshot().invalidated == 1)
            #expect(run(width: 1, offset: 4097, maxBlocks: 1026))
            #expect(Qwen4ExpSelectorRefreshInvocation.snapshot().invalidated == 2)
            #expect(!run(width: 1, offset: 4098, maxBlocks: 1026))
            #expect(run(width: 1, offset: 4099, maxBlocks: 1026))
            #expect(run(width: 1, offset: 4100, maxBlocks: 1029))
            let snapshot = Qwen4ExpSelectorRefreshInvocation.snapshot()
            #expect(snapshot.fresh == 5)
            #expect(snapshot.reused == 1)
            #expect(snapshot.invalidated == 3)
            #expect(computed == 5)

            let good = Qwen4ExpSelectorRefresh.Entry(
                owner: owner, width: 1, offset: 4096, keyTokens: 4097, maxBlocks: 1024,
                blockBudget: Self.budget, sinceRefresh: 0,
                selection: Self.selection(1, width: 1))
            #expect(
                Qwen4ExpSelectorRefresh.isSuccessor(
                    good, width: 1, offset: 4097, keyTokens: 4098, maxBlocks: 1024,
                    blockBudget: Self.budget))
            var badShape = good
            badShape.selection = MLXArray.zeros([1, 1, Self.budget - 1], dtype: .int32)
            #expect(
                !Qwen4ExpSelectorRefresh.isSuccessor(
                    badShape, width: 1, offset: 4097, keyTokens: 4098, maxBlocks: 1024,
                    blockBudget: Self.budget))
            var badBudget = good
            badBudget.blockBudget = Self.budget + 1
            #expect(
                !Qwen4ExpSelectorRefresh.isSuccessor(
                    badBudget, width: 1, offset: 4097, keyTokens: 4098, maxBlocks: 1024,
                    blockBudget: Self.budget))
        }

        @Test func strideOneNeverReusesAndIsNotAnInvalidation() {
            Self.cleanup()
            defer { Self.cleanup() }
            let owner = Owner()
            let key = ObjectIdentifier(owner)
            var computed = 0
            func run(offset: Int, stride: Int) -> Bool {
                let result = Qwen4ExpSelectorRefresh.select(
                    owner: owner, key: key, width: 1, offset: offset,
                    keyTokens: offset + 1, maxBlocks: (offset + 1) / 4,
                    blockBudget: Self.budget, stride: stride
                ) {
                    computed += 1
                    return Self.selection(Int32(computed), width: 1)
                }
                return result.fresh
            }
            #expect(run(offset: 4096, stride: 2))
            #expect(run(offset: 4097, stride: 1))
            #expect(!run(offset: 4098, stride: 2))
            #expect(computed == 2)
            let snapshot = Qwen4ExpSelectorRefreshInvocation.snapshot()
            #expect(snapshot.fresh == 2)
            #expect(snapshot.reused == 1)
            #expect(snapshot.invalidated == 0)
        }

        @Test func reconcileKeepsForwardFrontierAndDropsRewind() {
            Self.cleanup()
            defer { Self.cleanup() }
            let owner = Owner()
            let key = ObjectIdentifier(owner)
            var computed = 0
            func run(offset: Int) -> (value: Int32, fresh: Bool) {
                let result = Qwen4ExpSelectorRefresh.select(
                    owner: owner, key: key, width: 1, offset: offset,
                    keyTokens: offset + 1, maxBlocks: (offset + 1) / 4,
                    blockBudget: Self.budget
                ) {
                    computed += 1
                    return Self.selection(Int32(computed), width: 1)
                }
                return (Self.first(result.selection), result.fresh)
            }
            let fresh = run(offset: 4096)
            #expect(fresh.fresh && fresh.value == 1)
            Qwen4ExpSelectorRefresh.reconcile(cache: owner, committedTokens: 4097)
            #expect(Qwen4ExpSelectorRefresh.entryCountForTesting() == 1)
            let reused = run(offset: 4097)
            #expect(!reused.fresh && reused.value == 1)

            let next = run(offset: 4098)
            #expect(next.fresh && next.value == 2)
            Qwen4ExpSelectorRefresh.reconcile(cache: owner, committedTokens: 4098)
            #expect(Qwen4ExpSelectorRefresh.entryCountForTesting() == 0)
            let recomputed = run(offset: 4099)
            #expect(recomputed.fresh && recomputed.value == 3)
            let snapshot = Qwen4ExpSelectorRefreshInvocation.snapshot()
            #expect(snapshot.fresh == 3)
            #expect(snapshot.reused == 1)
            #expect(snapshot.invalidated == 1)
        }

        @Test func stageADeferralStaysOnParentSelection() {
            Self.cleanup()
            defer { Self.cleanup() }
            #expect(
                !Qwen4ExpSelectorRefresh.refreshActive(
                    selectorRefresh: true, decodeSelector: true, deferred: true))
            #expect(
                Qwen4ExpSelectorRefresh.refreshActive(
                    selectorRefresh: true, decodeSelector: true, deferred: false))
            #expect(
                !Qwen4ExpSelectorRefresh.refreshActive(
                    selectorRefresh: true, decodeSelector: false, deferred: false))
            #expect(
                !Qwen4ExpSelectorRefresh.refreshActive(
                    selectorRefresh: false, decodeSelector: true, deferred: false))
            let owner = Owner()
            let key = ObjectIdentifier(owner)
            var computed = 0
            func run(offset: Int, deferred: Bool) -> Bool {
                if Qwen4ExpSelectorRefresh.refreshActive(
                    selectorRefresh: true, decodeSelector: true, deferred: deferred)
                {
                    return Qwen4ExpSelectorRefresh.select(
                        owner: owner, key: key, width: 1, offset: offset,
                        keyTokens: offset + 1, maxBlocks: (offset + 1) / 4,
                        blockBudget: Self.budget
                    ) {
                        computed += 1
                        return Self.selection(Int32(computed), width: 1)
                    }.fresh
                }
                computed += 1
                return true
            }
            #expect(run(offset: 4096, deferred: false))
            #expect(run(offset: 4097, deferred: true))
            #expect(computed == 2)
            let snapshot = Qwen4ExpSelectorRefreshInvocation.snapshot()
            #expect(snapshot.fresh == 1)
            #expect(snapshot.reused == 0)
            #expect(snapshot.invalidated == 0)
            #expect(Qwen4ExpSelectorRefresh.entryCountForTesting() == 1)
        }

        @Test func ownerChangeIsNotReusedAndDeadOwnersAreCleaned() {
            Self.cleanup()
            defer { Self.cleanup() }
            var owner: Owner? = Owner()
            var computed = 0
            func run(_ owner: Owner, offset: Int) -> Bool {
                let result = Qwen4ExpSelectorRefresh.select(
                    owner: owner, key: ObjectIdentifier(owner), width: 1, offset: offset,
                    keyTokens: offset + 1, maxBlocks: (offset + 1) / 4,
                    blockBudget: Self.budget
                ) {
                    computed += 1
                    return Self.selection(Int32(computed), width: 1)
                }
                return result.fresh
            }
            #expect(run(owner!, offset: 4096))
            #expect(!run(owner!, offset: 4097))
            let other = Owner()
            #expect(run(other, offset: 4097))
            #expect(computed == 2)
            #expect(Qwen4ExpSelectorRefresh.entryCountForTesting() == 2)
            owner = nil
            #expect(Qwen4ExpSelectorRefresh.entryCountForTesting() == 1)
        }
    }
}
