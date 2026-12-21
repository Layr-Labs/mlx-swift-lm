import XCTest

@testable import MLXLLM
import MLXLMCommon

final class Qwen4ExpQSASparseSplitW4PurityTests: XCTestCase {
    func testDefaultOff() throws {
        if let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_W4"], !raw.isEmpty {
            throw XCTSkip("DARKBLOOM_QWEN4_QSA_SPARSE_SPLIT_W4=(raw) set in this environment")
        }
        XCTAssertFalse(Qwen4ExpQSASparseSplit.w4OptIn)
    }

    func testParserDefaultsOffAndRequiresOptInWord() {
        XCTAssertEqual(Qwen4ExpQSASparseSplit.parseW4Mode(nil), "off")
        XCTAssertEqual(Qwen4ExpQSASparseSplit.parseW4Mode(""), "off")
        XCTAssertEqual(Qwen4ExpQSASparseSplit.parseW4Mode("0"), "off")
        XCTAssertEqual(Qwen4ExpQSASparseSplit.parseW4Mode("on"), "off")
        XCTAssertEqual(Qwen4ExpQSASparseSplit.parseW4Mode("unknown"), "off")
        XCTAssertEqual(Qwen4ExpQSASparseSplit.parseW4Mode("race"), "race")
        XCTAssertEqual(Qwen4ExpQSASparseSplit.parseW4Mode("FORCE "), "force")
        XCTAssertEqual(Qwen4ExpQSASparseSplit.parseW4Mode("w4k1v0"), "w4k1v0")
    }
}
