// Copyright © 2026 Eigen Labs.

import Dispatch
import Foundation
import MLX
import Testing

@testable import MLXLLM

@Suite(.serialized, .tags(.integration))
struct Inkling2WeightCopyTests {
    private static func prefill(_ weight: MLXArray) -> MLXArray {
        Inkling2ExactFP32.$override.withValue(true) {
            Inkling2ExactFP32.$exactWeightCacheOverride.withValue(true) {
                Inkling2ExactFP32.exactWeight(weight)
            }
        }
    }

    @Test(arguments: [true, false])
    func bothOrders(prefillFirst: Bool) throws {
        let weight = MLXArray([Float(1), -2, 0.5, 4], [2, 2])
        eval(weight)
        let owner = Inkling2WeightCopies(weights: [weight])
        try Inkling2WeightCopies.$current.withValue(owner) {
            let first =
                prefillFirst ? Self.prefill(weight) : Inkling2Kernels.halfCopiesForRouter(weight)
            let second =
                prefillFirst ? Inkling2Kernels.halfCopiesForRouter(weight) : Self.prefill(weight)
            let cached = try #require(owner.cached(weight))
            #expect(first === second)
            #expect(first === cached)
            #expect(first.dtype == .bfloat16)
            #expect(first.shape == weight.shape)
            #expect(first.strides == weight.strides)
            #expect(arrayEqual(first.asType(.float32), weight).item(Bool.self))
            let disabled = Inkling2ExactFP32.$exactWeightCacheOverride.withValue(false) {
                Inkling2ExactFP32.exactWeight(weight)
            }
            #expect(disabled === weight)
        }
    }

    @Test func nonExactAndUnevaluated() {
        let precise = MLXArray([Float(1.0001), 2])
        eval(precise)
        let lazyWeight = precise * Float(0)
        let owner = Inkling2WeightCopies(weights: [precise, lazyWeight])
        Inkling2WeightCopies.$current.withValue(owner) {
            let original = Self.prefill(precise)
            #expect(original === precise)
            #expect(Inkling2Kernels.halfCopiesForRouter(precise) === precise)
            #expect(owner.cached(precise) === precise)
            #expect(Self.prefill(lazyWeight) === lazyWeight)
            #expect(owner.cached(lazyWeight) == nil)
            let decoded = Inkling2Kernels.halfCopiesForRouter(lazyWeight)
            #expect(decoded.dtype == .bfloat16)
            #expect(Self.prefill(lazyWeight) === decoded)
        }
    }

    @Test func generationAndSourceIsolation() throws {
        let tower = try Inkling2PagedEngineTests.model(dtype: .bfloat16)
        let text = tower.model
        let router = text.layers[0].mlp.router.weight
        let gate = try #require(text.layers[2].controllers?.mlp.forget)
        tower.invalidateDecodeProjections()
        let previous = try #require(text.withWeightCopies { Inkling2WeightCopies.current })
        for weight in [router, gate] {
            let decoded = text.withWeightCopies { Inkling2Kernels.halfCopiesForRouter(weight) }
            #expect(previous.cached(weight) === decoded)
        }
        let lateRouter = text.layers[1].mlp.router.weight
        #expect(previous.cached(lateRouter) == nil)
        tower.invalidateDecodeProjections()
        let fresh = try #require(text.withWeightCopies { Inkling2WeightCopies.current })
        #expect(previous !== fresh)
        #expect(fresh.cached(router) == nil)
        #expect(fresh.cached(gate) == nil)
        // A late reader can only publish into its detached generation.
        _ = previous.copy(lateRouter, requireEvaluated: false)
        #expect(previous.cached(lateRouter) != nil)
        #expect(fresh.cached(lateRouter) == nil)

        let weight = MLXArray([Float(1), 2])
        let other = MLXArray([Float(1), 2])
        eval(weight, other)
        let a = Inkling2WeightCopies(weights: [weight])
        let b = Inkling2WeightCopies(weights: [weight])
        #expect(a.copy(other, requireEvaluated: false) == nil)
        let x = try #require(a.copy(weight, requireEvaluated: false))
        let y = try #require(b.copy(weight, requireEvaluated: false))
        #expect(x !== y)
    }

    private final class Trial: @unchecked Sendable {
        let weight = MLXArray([Float(1), 2, 3, 4], [2, 2])
        let owner: Inkling2WeightCopies
        private let lock = NSLock()
        private var values: [MLXArray] = []

        init() {
            owner = Inkling2WeightCopies(weights: [weight])
            eval(weight)
        }

        func record(_ value: MLXArray) { lock.withLock { values.append(value) } }

        func allIdentical(to expected: MLXArray, count: Int) -> Bool {
            lock.withLock { values.count == count && values.allSatisfy { $0 === expected } }
        }
    }

    @Test func concurrentFirstUse() throws {
        let trial = Trial()
        DispatchQueue.concurrentPerform(iterations: 16) { index in
            Inkling2WeightCopies.$current.withValue(trial.owner) {
                let value =
                    index.isMultiple(of: 2)
                    ? Self.prefill(trial.weight) : Inkling2Kernels.halfCopiesForRouter(trial.weight)
                trial.record(value)
            }
        }
        let result = try #require(trial.owner.cached(trial.weight))
        #expect(result.dtype == .bfloat16)
        #expect(trial.allIdentical(to: result, count: 16))
    }
}
