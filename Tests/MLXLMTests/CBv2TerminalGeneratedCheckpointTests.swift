import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

/// `DARKBLOOM_PREFIX_CHECKPOINT_GENERATED` (`CBv2TerminalGeneratedCheckpoint`):
/// opt-in terminal generated-token checkpoint capture and its rolling retention.
final class CBv2TerminalGeneratedCheckpointTests: XCTestCase {
    func testDecodeCannotProveAnAlignedColdGridBoundary() {
        var geometry = CBv2RecurrentCheckpointGeometry()
        XCTAssertFalse(
            geometry.record(
                range: 0 ..< 4095, cap: 4096, promptLength: 4095, packed: false, chunkGrid: 4096))
        XCTAssertTrue(geometry.isArmed)
        XCTAssertFalse(
            geometry.permitsGeneratedBoundary(
                range: 4095 ..< 4096, promptLength: 4095, chunkGrid: 4096))
        XCTAssertTrue(
            geometry.permitsGeneratedBoundary(
                range: 4095 ..< 4096, promptLength: 4095, chunkGrid: nil))

        var cut = CBv2RecurrentCheckpointGeometry()
        XCTAssertFalse(
            cut.record(
                range: 0 ..< 3840, cap: 4096, promptLength: 4095, packed: false, chunkGrid: 4096))
        XCTAssertFalse(cut.isArmed)
        for grid in [4096, nil] as [Int?] {
            XCTAssertFalse(
                cut.permitsGeneratedBoundary(
                    range: 4095 ..< 4096, promptLength: 4095, chunkGrid: grid))
        }
    }

    func testTheKeyParses() {
        XCTAssertEqual(
            CBv2TerminalGeneratedCheckpoint.environmentKey,
            "DARKBLOOM_PREFIX_CHECKPOINT_GENERATED")
        for raw in [nil, "", " ", "0", "false", "FALSE", "no", "off", "2", "maybe"] as [String?] {
            XCTAssertFalse(CBv2TerminalGeneratedCheckpoint.parse(raw), "\(String(describing: raw))")
        }
        for raw in ["1", "true", "TRUE", " yes ", "on", "\nOn\t"] {
            XCTAssertTrue(CBv2TerminalGeneratedCheckpoint.parse(raw), raw)
        }
    }

    func testCaptureKeepsTwoTerminalPositionsBesidePromptRetention() throws {
        try Device.withDefaultDevice(.cpu) {
            let kinds = [
                CBv2LayerKind(
                    attention: .full, headDim: 3, kvHeads: 2, queryHeads: 2, modelLayerIndex: 3)
            ]
            let spec = CBv2RecurrentStateSpec(layers: [
                .init(
                    modelLayerIndex: 0, convShape: [1, 2, 2], convDType: .float32,
                    ssmShape: [1, 1, 2, 2], ssmDType: .float32)
            ])
            let admission = AdmissionV2(
                layerKinds: kinds, bytesCapacity: 64 << 20,
                config: .init(watermarkFraction: 0, elementBytes: 4))
            let codec = CBv2CompleteCheckpointCodec(
                identity: .init(
                    modelAggregateHash: "model", promptContractID: "template",
                    buildID: "build", numericsFingerprint: "fp32"),
                layerKinds: kinds, recurrentSpec: spec,
                kvDTypes: [.float32], assistant: nil, admission: admission)
            let store = CompleteCheckpointFixtureStore()
            let capture = CBv2CompleteCheckpointCapture(codec: codec, store: store)
            let requestID = CBv2RequestID(1)
            let conv = MLXArray([Float(1), 2, 3, 4]).reshaped([1, 2, 2])
            let ssm = MLXArray([Float(5), 6, 7, 8]).reshaped([1, 1, 2, 2])
            eval(conv, ssm)
            let layers = [0: CBv2RecurrentLayerState(conv: conv, ssm: ssm)]
            let promptRoots = capture.capture(
                requestID: requestID, position: 128, chunkSize: 128, layers: layers,
                assistantState: nil,
                prefix: .init(tokens: (0 ..< 128).map { $0 % 31 }, cacheSalt: "tenant"))
            XCTAssertFalse(promptRoots.isEmpty)
            for position in [256, 512, 768] {
                let roots = capture.capture(
                    requestID: requestID, position: position, chunkSize: 256, layers: layers,
                    assistantState: nil,
                    prefix: .init(tokens: (0 ..< position).map { $0 % 31 }, cacheSalt: "tenant"),
                    terminalGenerated: true)
                XCTAssertFalse(roots.isEmpty, "terminal capture at \(position)")
                eval(roots)
            }
            XCTAssertEqual(capture.terminalPositions[requestID], [512, 768])
            XCTAssertEqual(
                (capture.staged[requestID] ?? []).compactMap(\.position).sorted(),
                [128, 512, 768],
                "the oldest terminal retires; the prompt-retained checkpoint stays")
            XCTAssertTrue(capture.hasTerminalCheckpoint(requestID: requestID))
            capture.queue.sync {}
            _ = capture.drop(requestID: requestID, completion: {})
            capture.queue.sync {}
            XCTAssertNil(capture.terminalPositions[requestID])
            XCTAssertNil(capture.staged[requestID])
            store.close()
        }
    }
}
