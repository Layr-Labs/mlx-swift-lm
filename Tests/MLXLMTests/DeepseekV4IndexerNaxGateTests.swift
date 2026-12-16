import XCTest

@testable import MLXLLM

final class DeepseekV4IndexerNaxGateTests: XCTestCase {
    func testIndexerNaxIsOptInDefaultOff() {
        XCTAssertFalse(Indexer.naxIndexScoreOptIn(environment: [:]))
        for on in ["1", "true", "yes", "on", " TRUE "] {
            XCTAssertTrue(
                Indexer.naxIndexScoreOptIn(environment: [Indexer.naxIndexScoreKey: on]))
        }
        for off in ["0", "false", "no", "off", ""] {
            XCTAssertFalse(
                Indexer.naxIndexScoreOptIn(environment: [Indexer.naxIndexScoreKey: off]))
        }
    }
}
