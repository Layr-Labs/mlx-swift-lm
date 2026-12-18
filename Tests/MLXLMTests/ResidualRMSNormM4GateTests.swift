import XCTest

@testable import MLXLMCommon

final class ResidualRMSNormM4GateTests: XCTestCase {
    func testM4FamilyRequiresExplicitOptIn() {
        XCTAssertEqual(ResidualRMSNorm.measuredFamilies, [15, 17])
        XCTAssertEqual(ResidualRMSNorm.families(environment: [:]), [15, 17])
        XCTAssertEqual(
            ResidualRMSNorm.families(environment: [ResidualRMSNorm.m4OptInKey: "0"]), [15, 17])
        XCTAssertEqual(
            ResidualRMSNorm.families(environment: [ResidualRMSNorm.m4OptInKey: "1"]),
            [15, 16, 17])
        XCTAssertEqual(
            ResidualRMSNorm.verifiedFamilies,
            ResidualRMSNorm.families(environment: ProcessInfo.processInfo.environment))
    }
}
