// Copyright © 2026 Eigen Labs.

import XCTest

@testable import MLXLLM

/// `DARKBLOOM_INKLING2_MTP_CB_OPS` (`Inkling2Model.speculativeCommandBufferLimits`):
/// Inkling 2's MTP rounds commit by operation count, as its decode steps do.
final class Inkling2MTPCommandBufferTests: XCTestCase {
    func testTheKeyParsesLikeTheDecodeKey() {
        XCTAssertEqual(Inkling2Model.mtpCommandBufferOperationsKey, "DARKBLOOM_INKLING2_MTP_CB_OPS")
        XCTAssertEqual(Inkling2Model.commandBufferOperations(nil), 400)
        XCTAssertEqual(Inkling2Model.commandBufferOperations("1000"), 1000)
        XCTAssertEqual(Inkling2Model.commandBufferOperations("100"), 100)
        XCTAssertNil(Inkling2Model.commandBufferOperations("0"))
        XCTAssertNil(Inkling2Model.commandBufferOperations("-5"))
        XCTAssertEqual(Inkling2Model.commandBufferOperations("lots"), 400)
    }

    func testIndependentRollback() {
        let decode = "DARKBLOOM_INKLING2_DECODE_CB_OPS"
        let mtp = "DARKBLOOM_INKLING2_MTP_CB_OPS"
        XCTAssertEqual(Inkling2Model.decodeCommandBufferOperationsKey, decode)
        let cases: [([String: String], Int?, Int?)] = [
            ([:], 400, 400), ([decode: " 0\n"], nil, 400), ([mtp: "0"], 400, nil),
            ([decode: "-1", mtp: "0"], nil, nil), ([decode: " 100 ", mtp: "800"], 100, 800),
            ([decode: "off", mtp: ""], 400, 400), ([decode: "99999999999999999999999"], 400, 400),
        ]
        for (values, plain, speculative) in cases {
            var env = values
            env[Inkling2Model.prefillCommandBufferOperationsKey] = "123"
            env[Inkling2DSparkDrafter.mtpMaxDraftTokensKey] = "3"
            XCTAssertEqual(Inkling2Model.resolvedDecodeOperations(environment: env), plain)
            XCTAssertEqual(Inkling2Model.resolvedMTPOperations(environment: env), speculative)
            XCTAssertEqual(Inkling2DSparkDrafter.resolvedMTPMaxDraftTokens(environment: env), 3)
        }
    }

    func testProcessSettings() {
        XCTAssertEqual(Inkling2Model.decodeCommandBufferOperations, Inkling2Model.resolvedDecodeOperations())
        XCTAssertEqual(Inkling2Model.mtpCommandBufferOperations, Inkling2Model.resolvedMTPOperations())
    }
}
