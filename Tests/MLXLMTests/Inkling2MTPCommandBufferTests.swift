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

    func testRoundsAndDecodeShareTheDefault() throws {
        // Unset in CI: both take 400 operations and no input bound.
        guard
            ProcessInfo.processInfo.environment[Inkling2Model.mtpCommandBufferOperationsKey] == nil,
            ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DECODE_CB_OPS"] == nil
        else { throw XCTSkip("an operator value is set") }
        XCTAssertEqual(Inkling2Model.mtpCommandBufferOperations, 400)
        XCTAssertEqual(
            Inkling2Model.mtpCommandBufferOperations, Inkling2Model.decodeCommandBufferOperations)
    }

    func testVerifyFlushEveryParsing() {
        XCTAssertEqual(Inkling2Model.verifyFlushEveryKey, "DARKBLOOM_INKLING2_VERIFY_FLUSH_EVERY")
        XCTAssertEqual(Inkling2Model.parseVerifyFlushEvery(nil), 12)
        XCTAssertEqual(Inkling2Model.parseVerifyFlushEvery("0"), 0)
        XCTAssertEqual(Inkling2Model.parseVerifyFlushEvery("16"), 16)
        XCTAssertEqual(Inkling2Model.parseVerifyFlushEvery("-3"), 0)
        XCTAssertEqual(Inkling2Model.parseVerifyFlushEvery("bad"), 12)
    }

    func testPostPrefillClearCacheParsing() {
        XCTAssertEqual(
            Inkling2Model.postPrefillClearCacheKey,
            "DARKBLOOM_INKLING2_POST_PREFILL_CLEAR_CACHE")
        XCTAssertNil(Inkling2Model.parsePostPrefillClearCache(nil))
        XCTAssertEqual(Inkling2Model.parsePostPrefillClearCache("1"), 4096)
        XCTAssertEqual(Inkling2Model.parsePostPrefillClearCache("true"), 4096)
        XCTAssertEqual(Inkling2Model.parsePostPrefillClearCache("8192"), 8192)
        XCTAssertNil(Inkling2Model.parsePostPrefillClearCache("0"))
        XCTAssertNil(Inkling2Model.parsePostPrefillClearCache("false"))
        XCTAssertNil(Inkling2Model.parsePostPrefillClearCache("-1"))
    }
}
