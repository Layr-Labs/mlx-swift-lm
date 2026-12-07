// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import XCTest

@testable import MLXLLM

/// `Qwen4ExpReservedTokenMask`: Qwen4-35B-A3B's 243 reserved slots never win,
/// the masked logits stay finite (CBv2's non-finite guard), every other logit
/// is returned bit for bit, and only `qwen4_moe*` heads of the published
/// vocabulary mask.
final class Qwen4ExpReservedTokenMaskTests: XCTestCase {

    func testAppliesOnlyToQwen4MoEWithThePublishedVocabulary() {
        let v = Qwen4ExpReservedTokenMask.vocabularySize
        XCTAssertTrue(
            Qwen4ExpReservedTokenMask.applies(
                modelType: "qwen4_moe", vocabularySize: v, enabled: true))
        XCTAssertTrue(
            Qwen4ExpReservedTokenMask.applies(
                modelType: "qwen4_moe_text", vocabularySize: v, enabled: true))
        XCTAssertFalse(
            Qwen4ExpReservedTokenMask.applies(
                modelType: "qwen4_exp", vocabularySize: v, enabled: true))
        XCTAssertFalse(
            Qwen4ExpReservedTokenMask.applies(
                modelType: "qwen4_exp_text", vocabularySize: v, enabled: true))
        XCTAssertFalse(
            Qwen4ExpReservedTokenMask.applies(
                modelType: "qwen4_moe_text", vocabularySize: 4096, enabled: true))
        XCTAssertFalse(
            Qwen4ExpReservedTokenMask.applies(
                modelType: "qwen4_moe_text", vocabularySize: v, enabled: false))
        XCTAssertEqual(Qwen4ExpReservedTokenMask.reservedIDs.count, 243)
        XCTAssertEqual(Qwen4ExpReservedTokenMask.reservedIDs.upperBound, v - 1)
    }

    func testKillSwitchParsing() {
        let key = Qwen4ExpReservedTokenMask.environmentKey
        XCTAssertTrue(Qwen4ExpReservedTokenMask.enabled(environment: [:]))
        XCTAssertTrue(Qwen4ExpReservedTokenMask.enabled(environment: [key: "1"]))
        for off in ["0", "false", "NO", " off "] {
            XCTAssertFalse(Qwen4ExpReservedTokenMask.enabled(environment: [key: off]), off)
        }
    }

    func testMaskKeepsEveryOtherLogitAndNeverSelectsAReservedID() {
        let v = Qwen4ExpReservedTokenMask.vocabularySize
        let mask = Qwen4ExpReservedTokenMask.makeMask()
        for dtype in [DType.float32, .bfloat16, .float16] {
            MLXRandom.seed(7)
            // Three rows; row 1 puts its maximum on a reserved slot, row 2 on the last ID.
            var logits = MLXRandom.normal([3, v]).asType(dtype)
            var flags = [Float](repeating: 0, count: 3 * v)
            flags[1 * v + 248_100] = 50
            flags[2 * v + (v - 1)] = 50
            logits = logits + MLXArray(flags, [3, v]).asType(dtype)
            let masked = Qwen4ExpReservedTokenMask.apply(logits, mask: mask)
            XCTAssertEqual(masked.dtype, dtype)
            let keep = logicalNot(mask)
            let same = MLX.where(keep, masked .== logits, MLXArray(true)).all().item(Bool.self)
            XCTAssertTrue(same, "non-reserved logits change (\(dtype))")
            let reserved = masked[0..., Qwen4ExpReservedTokenMask.reservedIDs.lowerBound...]
            let lowest = try! XCTUnwrap(Qwen4ExpReservedTokenMask.lowestFinite(dtype))
            XCTAssertTrue((reserved .== lowest).all().item(Bool.self))
            // CBv2 fails a step on any non-finite model logit (CBv2NonFiniteLogits): the mask must stay finite.
            XCTAssertFalse(
                isNaN(sum(masked - masked, axes: [1])).any().item(Bool.self),
                "masked logits must stay finite")
            let winners = argMax(masked, axis: -1).asArray(Int32.self).map(Int.init)
            XCTAssertFalse(winners.contains { Qwen4ExpReservedTokenMask.reservedIDs.contains($0) })
            XCTAssertEqual(
                winners[0], argMax(logits[0], axis: -1).item(Int.self),
                "row 0 had no reserved maximum")
            // Probabilities over the kept IDs still sum to 1.
            let sum = softmax(masked.asType(.float32), axis: -1).sum(axis: -1)
            XCTAssertTrue(allClose(sum, MLXArray.ones([3]), atol: 1e-4).item(Bool.self))
        }
    }

    func testOtherWidthsPassThrough() {
        let mask = Qwen4ExpReservedTokenMask.makeMask()
        let logits = MLXArray.ones([2, 4096])
        let out = Qwen4ExpReservedTokenMask.apply(logits, mask: mask)
        XCTAssertTrue((out .== logits).all().item(Bool.self))
    }
}
