import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {
    @Suite struct Qwen4ExpCheckBatchTests {
        @Test func size() {
            for (raw, want) in [
                (nil, 16), ("", 16), ("1", 1), (" 8 ", 8), ("64", 64), ("65", 16), ("0", 16),
                ("-3", 16), ("x", 16),
            ] as [(String?, Int)] {
                #expect(Qwen4ExpCheckBatch.parse(raw) == want, "\(raw ?? "nil")")
            }
        }
    }
}

extension KernelTests {
    @Suite(.serialized) struct Qwen4ExpCheckBatchTests {
        /// Every probe is built once, in order, and any one false verdict fails the check.
        @Test func everyVerdictCounts() throws {
            for size in [1, 4, 16, 64] {
                try Qwen4ExpCheckBatch.$override.withValue(size) {
                    var built = [Int]()
                    let verdicts: (Int, Int?) -> [MLXArray] = { index, wrong in
                        built.append(index)
                        return [MLXArray(true), all(MLXArray([index]) .!= MLXArray([wrong ?? -1]))]
                    }
                    let clean = try Qwen4ExpCheckBatch.allHold(21, check: {}) { verdicts($0, nil) }
                    #expect(clean)
                    #expect(built == Array(0 ..< 21), "\(size)")
                    for wrong in 0 ..< 21 {
                        let held = try Qwen4ExpCheckBatch.allHold(21, check: {}) {
                            verdicts($0, wrong)
                        }
                        #expect(!held, "\(size) \(wrong)")
                    }
                    for missing in [nil, []] as [[MLXArray]?] {
                        let held = try Qwen4ExpCheckBatch.allHold(21, check: {}) {
                            $0 == 20 ? missing : [MLXArray(true)]
                        }
                        #expect(!held, "\(size)")
                    }
                }
            }
        }

        #if DEBUG
        /// The real plane head on a synthetic bank: the same probes and the same result
        /// however many share a wait, and one wrong winner is still caught. Needs the
        /// shipping plane-head switches in the environment, and
        /// `DARKBLOOM_QWEN4_PLANE_HEAD=force`: trials would call the full head too.
        @Test(
            .enabled(
                if: ProcessInfo.processInfo.environment["DARKBLOOM_PLANE_HEAD_DEVICE_TEST"] == "1"))
        func planeHeadChecksEveryProbe() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            try #require(Qwen4ExpPlaneHead.fp16Enabled && Qwen4ExpPlaneHead.v3F16Enabled)
            try #require(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD"] == "force")
            let n = Qwen4ExpPlaneHead.n
            let limit = 248_077
            let high = MLXRandom.randInt(0 ..< Int32(65536), [n, 384], key: MLXRandom.key(6128))
            let low = MLXRandom.randInt(0 ..< Int32(65536), [n, 384], key: MLXRandom.key(6130))
            let w = high.asType(.uint32) * MLXArray(UInt32(65536)) + low.asType(.uint32)
            let scales =
                (abs(MLXRandom.normal([n, 32], key: MLXRandom.key(6131))) * Float(0.002)
                + Float(0.002)).asType(.bfloat16)
            let biases = (scales.asType(.float32) * Float(-32)).asType(.bfloat16)
            try checkedEval([w, scales, biases])
            let linear = QuantizedLinear(
                weight: w, bias: nil, scales: scales, biases: biases, groupSize: 64, bits: 6,
                mode: .affine)
            Qwen4ExpTileQMV.resetForTesting()
            defer { Qwen4ExpTileQMV.resetForTesting() }
            _ = Qwen4ExpAffineQMM.preCheckTiles(linear)

            func prepare(batch: Int, wrong: Int? = nil) -> (
                head: Qwen4ExpPlaneHead, calls: Int, ms: Double
            ) {
                let head = Qwen4ExpPlaneHead()
                var calls = 0
                let start = ContinuousClock.now
                Qwen4ExpCheckBatch.$override.withValue(batch) {
                    head.prepare(linear, limit: limit) { x in
                        let logits = Qwen4ExpMultirowHead.logits(
                            linear, x, multiToken: true, tile: true)
                        defer { calls += 1 }
                        // Another winner in every row of one probe.
                        guard calls == wrong else { return logits }
                        return MLX.where(
                            logits .== logits.max(axis: -1, keepDims: true),
                            MLXArray(Float(-1000)).asType(logits.dtype), logits)
                    }
                }
                return (
                    head, calls, Double((ContinuousClock.now - start) / .microseconds(1)) / 1000
                )
            }
            _ = prepare(batch: 16)
            let one = prepare(batch: 1)
            let many = prepare(batch: 16)
            print(
                "plane head checks: one per wait \(one.ms) ms, sixteen \(many.ms) ms, full-head calls \(one.calls)"
            )
            #expect(one.head.served.widths == [2, 3, 4])
            #expect(one.head.served.pair8)
            #expect(one.head.served == many.head.served)
            #expect(one.calls == many.calls)
            #expect(one.calls == 4 * 104)
            for (width, first) in [(2, 0), (3, 104), (4, 208)] {
                for probe in [0, 15, 16, 77, 98] {
                    let got = prepare(batch: 16, wrong: first + probe).head.served.widths
                    #expect(
                        got == [2, 3, 4].filter { $0 != width }, "\(width) rows, probe \(probe)")
                }
            }
            for probe in [0, 15, 16, 77, 98] {
                let got = prepare(batch: 16, wrong: 312 + probe).head.served
                #expect(got.widths == [2, 3, 4] && !got.pair8, "pair, probe \(probe)")
            }
        }
        #endif
    }
}
