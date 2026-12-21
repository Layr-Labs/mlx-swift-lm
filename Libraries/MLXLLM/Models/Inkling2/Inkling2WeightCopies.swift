// Copyright © 2026 Eigen Labs.

import Foundation
import MLX

/// One generation of one text tower's immutable router and gate parameters.
/// A forward binds only these objects. No activations or request state enter the table.
final class Inkling2WeightCopies: @unchecked Sendable {
    @TaskLocal static var current: Inkling2WeightCopies? = nil

    private let entries: [ObjectIdentifier: Entry]

    init(weights: [MLXArray]) {
        var entries: [ObjectIdentifier: Entry] = [:]
        for weight in weights where weight.dtype == .float32 {
            entries[ObjectIdentifier(weight)] = Entry(weight)
        }
        self.entries = entries
    }

    convenience init(layers: [Inkling2DecoderLayer]) {
        var weights: [MLXArray] = []
        for layer in layers {
            weights.append(layer.mlp.router.weight)
            for gate in layer.controllers?.gates ?? [] {
                weights.append(gate.forget)
                weights.append(gate.gain)
            }
        }
        self.init(weights: weights)
    }

    deinit {
        // Invalidation detaches the whole generation. The last reader retires
        // derived entries, including ones built after the detach.
        let copies = entries.values.compactMap { $0.cached }.filter { $0.dtype == .bfloat16 }
        if !copies.isEmpty {
            Inkling2ExactFP32.invalidate(weights: copies)
            Inkling2BytesProjection.invalidate(weights: copies)
        }
    }

    private func entry(_ weight: MLXArray) -> Entry? {
        guard let entry = entries[ObjectIdentifier(weight)], entry.source === weight else {
            return nil
        }
        return entry
    }

    func cached(_ weight: MLXArray) -> MLXArray? {
        entry(weight)?.cached
    }

    func copy(_ weight: MLXArray, requireEvaluated: Bool) -> MLXArray? {
        guard weight.dtype == .float32 else { return nil }
        return entry(weight)?.copy(requireEvaluated: requireEvaluated)
    }

    private final class Entry {
        let source: MLXArray
        private let condition = NSCondition()
        private var building = false
        private var result: MLXArray?

        init(_ source: MLXArray) { self.source = source }

        var cached: MLXArray? {
            condition.lock()
            defer { condition.unlock() }
            return result
        }

        func copy(requireEvaluated: Bool) -> MLXArray {
            condition.lock()
            while building { condition.wait() }
            if let result {
                condition.unlock()
                return result
            }
            building = true
            condition.unlock()

            // No cache or entry mutex across MLX calls. An unevaluated
            // prefill miss must leave decode free to materialize the weight.
            var chosen: MLXArray?
            defer {
                condition.lock()
                result = chosen
                building = false
                condition.broadcast()
                condition.unlock()
            }
            if requireEvaluated, (try? source.evaluatedBufferInfo()) == nil { return source }
            let half = source.asType(.bfloat16)
            eval(half)
            let exact = arrayEqual(half.asType(.float32), source).item(Bool.self)
            let value = exact ? half : source
            chosen = value
            return value
        }
    }
}
