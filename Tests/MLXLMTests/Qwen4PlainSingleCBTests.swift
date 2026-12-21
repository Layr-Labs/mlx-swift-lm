import Foundation
import Testing

@testable import MLXLLM

@Suite("Qwen4 plain B=1 single-command-buffer scope")
struct Qwen4ExpPlainSingleCBTests {
    static let flag = "DARKBLOOM_QWEN4_PLAIN_SINGLE_CB"

    @Test func flagParsesDefaultOffAndExplicitOn() {
        for raw in [nil, "", " ", "0", "false", "no", "off", "OFF", "2"] {
            var environment: [String: String] = [:]
            if let raw { environment[Self.flag] = raw }
            #expect(!Qwen4ExpLayerSubmission.plainSingleCBEnabled(environment: environment))
            #expect(!Qwen4ExpDecodeCommandBuffers.plainSingleCB(environment[Self.flag]))
        }
        for raw in ["1", " true ", "YES", "On", "\ton\n"] {
            let environment = [Self.flag: raw]
            #expect(Qwen4ExpLayerSubmission.plainSingleCBEnabled(environment: environment))
            #expect(Qwen4ExpDecodeCommandBuffers.plainSingleCB(environment[Self.flag]))
        }
    }

    @Test func planSkipIsPlainWidthOneOnly() {
        let on = [Self.flag: "1"]
        let off: [String: String] = [:]
        #expect(
            Qwen4ExpLayerSubmission.plainSingleCBSkipsPlan(
                batchSize: 1, sequenceWidth: 1, environment: on))
        #expect(
            !Qwen4ExpLayerSubmission.plainSingleCBSkipsPlan(
                batchSize: 1, sequenceWidth: 1, environment: off))
        for width in 2 ... 6 {
            #expect(
                !Qwen4ExpLayerSubmission.plainSingleCBSkipsPlan(
                    batchSize: 1, sequenceWidth: width, environment: on))
        }
        for batchSize in 2 ... 4 {
            #expect(
                !Qwen4ExpLayerSubmission.plainSingleCBSkipsPlan(
                    batchSize: batchSize, sequenceWidth: 1, environment: on))
        }
    }

    @Test func decodeCommandBufferOperationsPrecedence() {
        let flag = Self.flag
        let decode = Qwen4ExpDecodeCommandBuffers.decodeKey
        #expect(Qwen4ExpDecodeCommandBuffers.decodeOperations(environment: [:]) == 400)
        #expect(Qwen4ExpDecodeCommandBuffers.decodeOperations(environment: [flag: "1"]) == 100_000)
        #expect(Qwen4ExpDecodeCommandBuffers.decodeOperations(environment: [flag: "off"]) == 400)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [flag: "1", decode: "50"]) == 50)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [flag: "1", decode: "0"]) == nil)
        #expect(Qwen4ExpDecodeCommandBuffers.decodeOperations(environment: [decode: "0"]) == nil)
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(environment: [decode: "100000"])
                == 100_000)
    }

    @Test func emptyValueIsTreatedAsUnsetForForegroundInstalledParity() {
        let stack = Qwen4ExpPlainLongCtxStack.environmentKey
        let ultra = "Apple M5 Ultra"
        #expect(!Qwen4ExpLayerSubmission.plainSingleCBEnabled(environment: [Self.flag: ""]))
        #expect(!Qwen4ExpDecodeCommandBuffers.plainSingleCB(environment: [Self.flag: ""]))
        for raw in ["", " ", "\t\n"] {
            let unset = [stack: "1", Self.flag: raw]
            #expect(
                Qwen4ExpLayerSubmission.plainSingleCBForModel(
                    "qwen4_moe", gpu: ultra, environment: unset), "\(raw)")
            #expect(
                Qwen4ExpDecodeCommandBuffers.decodeOperations(
                    environment: unset, modelQualified: true) == 100_000, "\(raw)")
        }
        #expect(
            Qwen4ExpLayerSubmission.plainSingleCBForModel(
                "qwen4_moe_text", gpu: ultra, environment: [stack: "1"]))
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: [stack: "1"], modelQualified: true) == 100_000)
        for raw in ["0", "off", "false", "bogus"] {
            let explicit = [stack: "1", Self.flag: raw]
            #expect(
                !Qwen4ExpLayerSubmission.plainSingleCBForModel(
                    "qwen4_moe", gpu: ultra, environment: explicit), "\(raw)")
            #expect(
                Qwen4ExpDecodeCommandBuffers.decodeOperations(
                    environment: explicit, modelQualified: true) == 400, "\(raw)")
        }
        let empty = [stack: "1", Self.flag: ""]
        #expect(
            !Qwen4ExpLayerSubmission.plainSingleCBForModel(
                "qwen4_moe", gpu: "Apple M5 Max", environment: empty))
        #expect(
            Qwen4ExpDecodeCommandBuffers.decodeOperations(
                environment: empty, modelQualified: false) == 400)
    }
}
