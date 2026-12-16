import XCTest

@testable import MLXLLM

final class Gemma4MTPBatchedAttentionSwitchTests: XCTestCase {
    func testBatchedAttentionIsOptInDefaultOff() {
        XCTAssertFalse(Gemma4CBv2MTPDrafter.batchedAttentionOptIn(environment: [:]))
        for on in ["1", "true", "yes", "on", " TRUE "] {
            XCTAssertTrue(
                Gemma4CBv2MTPDrafter.batchedAttentionOptIn(
                    environment: [Gemma4CBv2MTPDrafter.batchedAttentionKey: on]))
        }
        for off in ["0", "false", "no", "off", ""] {
            XCTAssertFalse(
                Gemma4CBv2MTPDrafter.batchedAttentionOptIn(
                    environment: [Gemma4CBv2MTPDrafter.batchedAttentionKey: off]))
        }
    }
}
