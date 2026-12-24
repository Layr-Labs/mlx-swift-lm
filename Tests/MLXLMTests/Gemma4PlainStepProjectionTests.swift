// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `DARKBLOOM_GEMMA4_MTP_EXACT_JSON`: under `CBv2MTPPlainStepWindow` Gemma 4's
/// dense banks give every position of one request's verify window the bits of
/// its plain step, before and after the check that admits the joint kernel.
@Suite("Gemma 4 plain-step verify windows", .serialized)
struct Gemma4PlainStepProjectionTests {
    /// Joint query, key and value bank, the attention's outputs, the joint gate
    /// and up, the feed-forward's down, the router, and a short head.
    static let sizes = [
        (2816, 8192), (2816, 10240), (4096, 2816), (8192, 2816), (2816, 4224), (2112, 2816),
        (2816, 128), (2816, 4096),
    ]

    private func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
        eval(a, b)
        return a.shape == b.shape && a.dtype == b.dtype
            && a.asData(access: .copy).data == b.asData(access: .copy).data
    }

    private func weight(_ inputs: Int, _ outputs: Int, _ seed: UInt64) -> MLXArray {
        (MLXRandom.normal([outputs, inputs], key: MLXRandom.key(seed)) * 0.02).asType(.bfloat16)
    }

    private func input(_ positions: Int, _ width: Int, _ seed: UInt64) -> MLXArray {
        (MLXRandom.normal([1, positions, width], key: MLXRandom.key(seed)) * 3).asType(.bfloat16)
    }

    private func inPlainSteps(_ x: MLXArray, _ body: (MLXArray) -> MLXArray) -> MLXArray {
        concatenated((0 ..< x.dim(1)).map { body(x[0..., $0 ..< $0 + 1]) }, axis: 1)
    }

    private func window(_ body: () -> MLXArray) -> MLXArray {
        CBv2MTPPlainStepWindow.$active.withValue(true) { body() }
    }

    @Test(arguments: sizes)
    func denseBanksKeepTheBitsOfPlainSteps(_ inputs: Int, _ outputs: Int) throws {
        let bank = QuantizedLinear(
            weight: weight(inputs, outputs, 3), bias: nil, groupSize: 64, bits: 8)
        eval(bank)
        // Unchecked the shape takes MLX's own kernel once per row; checked, the joint one.
        for admitted in [false, true] {
            if admitted { Gemma4PlainStepProjection.check([bank]) }
            for positions in 2 ... 5 {
                let x = input(positions, inputs, UInt64(40 + positions))
                let steps = inPlainSteps(x) { bank($0) }
                let found = window { Gemma4BatchDecodeProjection.linear(bank, x) }
                #expect(same(found, steps), "\(inputs)x\(outputs), \(positions), \(admitted)")
            }
        }
    }

    @Test func headBiasAndOtherWeightsKeepThemToo() throws {
        let head = QuantizedEmbedding(weight: weight(2816, 4096, 5), groupSize: 64, bits: 8)
        let biased = QuantizedLinear(
            weight: weight(2816, 256, 6), bias: MLXRandom.normal([256]).asType(.bfloat16),
            groupSize: 64, bits: 8)
        let fourBits = QuantizedLinear(
            weight: weight(2816, 256, 7), bias: nil, groupSize: 64, bits: 4)
        let plain = Linear(weight: weight(2816, 256, 8), bias: nil)
        eval(head, biased, fourBits, plain)
        Gemma4PlainStepProjection.check([head, biased, fourBits, plain])
        let x = input(3, 2816, 50)
        #expect(
            same(
                window { Gemma4BatchDecodeProjection.embedding(head, x) },
                inPlainSteps(x) { head.asLinear($0) }))
        for bank in [biased, fourBits, plain] as [Linear] {
            #expect(
                same(
                    window { Gemma4BatchDecodeProjection.linear(bank, x) },
                    inPlainSteps(x) { bank($0) }), "\(type(of: bank))")
        }
    }

    /// One position, several requests and calls outside the scope stay the module's own.
    @Test func otherCallsAreUntouched() throws {
        let bank = QuantizedLinear(weight: weight(2816, 256, 9), bias: nil, groupSize: 64, bits: 8)
        eval(bank)
        Gemma4PlainStepProjection.check([bank])
        let x = input(3, 2816, 60)
        #expect(same(Gemma4BatchDecodeProjection.linear(bank, x), bank(x)))
        CBv2MTPPlainStepWindow.$active.withValue(true) {
            #expect(!Gemma4PlainStepProjection.applies(x[0..., ..<1]))
            #expect(!Gemma4PlainStepProjection.applies(x.reshaped(3, 1, 2816)))
        }
        #expect(ProcessInfo.processInfo.environment[Gemma4CBv2MTPDrafter.exactJSONKey] == nil)
    }
}
