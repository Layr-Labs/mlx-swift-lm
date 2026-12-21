// Copyright © 2026 Eigen Labs.
//
// `DARKBLOOM_QWEN4_ROUTER_PREFETCH`: the exact multi-token router launch
// (`qwen4_router_gemv_mt`) prefetches the next block's weight vec4 while the
// current block's sequential adds run. Every logit must equal the parent route
// and MLX's one-row projection bit for bit for rows 1...8, the load-time check
// must verify both the parent multi-token kernel and the one-row kernel, and a
// failed check or an unregistered shape must keep the parent route.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpRouterPrefetchTests: XCTestCase {
    override func setUp() {
        super.setUp()
        Qwen4ExpRouterPrefetchInvocation.resetForTesting()
        Qwen4ExpRouterGEMV.resetRouterPrefetchForTesting()
    }

    override func tearDown() {
        Qwen4ExpRouterGEMV.resetRouterPrefetchForTesting()
        Qwen4ExpRouterPrefetchInvocation.resetForTesting()
        super.tearDown()
    }

    private func assertBitIdentical(
        _ got: MLXArray, _ want: MLXArray, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(got.dtype, want.dtype, "\(label): dtype", file: file, line: line)
        XCTAssertEqual(got.shape, want.shape, "\(label): shape", file: file, line: line)
        let a = got.asType(.float32).asArray(Float.self)
        let b = want.asType(.float32).asArray(Float.self)
        let mismatches = zip(a, b).lazy.filter { $0.bitPattern != $1.bitPattern }.count
        XCTAssertEqual(
            mismatches, 0, "\(label): \(mismatches)/\(a.count) elements differ bitwise",
            file: file, line: line)
    }

    private func gate(_ outputs: Int, _ inputs: Int, _ dtype: DType, seed: UInt64) -> Linear {
        let linear = withRandomState(MLXRandom.RandomState(seed: seed)) {
            Linear(inputs, outputs, bias: false)
        }
        let weight = (MLXRandom.normal([outputs, inputs], key: MLXRandom.key(seed)) * 3)
            .asType(dtype)
        linear.update(parameters: ModuleParameters.unflattened([("weight", weight)]))
        eval(linear)
        return linear
    }

    func testGateParsesOnWordsOnlyAndScope() {
        let key = Qwen4ExpRouterGEMV.prefetchKey
        XCTAssertEqual(key, "DARKBLOOM_QWEN4_ROUTER_PREFETCH")
        XCTAssertFalse(Qwen4ExpRouterGEMV.prefetchEnabled(environment: [:]), "unset is off")
        for raw in ["1", "true", "TRUE", " yes ", "On"] {
            XCTAssertTrue(
                Qwen4ExpRouterGEMV.prefetchEnabled(environment: [key: raw]), raw)
        }
        for raw in ["", "0", "false", "no", "off", "auto", "force", "2", "onx"] {
            XCTAssertFalse(
                Qwen4ExpRouterGEMV.prefetchEnabled(environment: [key: raw]), raw)
        }
        // Scope: rows 1...8 of a 2048 -> 256 router bank only.
        let linear = gate(256, 2048, .bfloat16, seed: 9_900)
        let w = linear.weight
        for rows in 1 ... 8 {
            XCTAssertTrue(
                Qwen4ExpRouterGEMV.$prefetchOverride.withValue(true) {
                    Qwen4ExpRouterGEMV.prefetchWanted(
                        weight: w, rows: rows, dtype: .bfloat16, inputs: 2048, outputs: 256)
                }, "rows=\(rows)")
        }
        XCTAssertFalse(
            Qwen4ExpRouterGEMV.$prefetchOverride.withValue(true) {
                Qwen4ExpRouterGEMV.prefetchWanted(
                    weight: w, rows: 9, dtype: .bfloat16, inputs: 2048, outputs: 256)
            })
        XCTAssertFalse(
            Qwen4ExpRouterGEMV.$prefetchOverride.withValue(true) {
                Qwen4ExpRouterGEMV.prefetchWanted(
                    weight: w, rows: 3, dtype: .float32, inputs: 2048, outputs: 256)
            })
        let small = gate(128, 1024, .bfloat16, seed: 9_901).weight
        XCTAssertFalse(
            Qwen4ExpRouterGEMV.$prefetchOverride.withValue(true) {
                Qwen4ExpRouterGEMV.prefetchWanted(
                    weight: small, rows: 3, dtype: .bfloat16, inputs: 1024, outputs: 128)
            })
        XCTAssertFalse(
            Qwen4ExpRouterGEMV.$prefetchOverride.withValue(false) {
                Qwen4ExpRouterGEMV.prefetchWanted(
                    weight: w, rows: 3, dtype: .bfloat16, inputs: 2048, outputs: 256)
            })
    }

    func testPrefetchMatchesParentAndOneRowBits() throws {
        try XCTSkipIf(Device.defaultDevice().deviceType != .gpu)
        for (index, dtype) in [DType.bfloat16, .float32].enumerated() {
            let linear = gate(256, 2048, dtype, seed: UInt64(9_910 + index))
            for steps in [1, 2, 3, 4, 5, 6, 7, 8] {
                let x = (MLXRandom.normal(
                    [1, steps, 2048], key: MLXRandom.key(UInt64(9_920 + steps))) * 2)
                    .asType(dtype)
                eval(x)
                let reference = concatenated(
                    (0 ..< steps).map { linear(x[0..., $0 ..< ($0 + 1), 0...]) }, axis: 1)
                eval(reference)
                let parent = try XCTUnwrap(
                    Qwen4ExpRouterGEMV.$enabledOverride.withValue(true) {
                        Qwen4ExpRouterGEMV.apply(linear, x)
                    })
                let before = Qwen4ExpRouterPrefetchInvocation.snapshot()
                let prefetched = try XCTUnwrap(
                    Qwen4ExpRouterGEMV.$enabledOverride.withValue(true) {
                        Qwen4ExpRouterGEMV.$prefetchOverride.withValue(true) {
                            Qwen4ExpRouterGEMV.apply(linear, x)
                        }
                    })
                XCTAssertEqual(
                    Qwen4ExpRouterPrefetchInvocation.snapshot(), before + 1,
                    "\(dtype) S=\(steps): one prefetch launch")
                assertBitIdentical(prefetched, reference, "\(dtype) S=\(steps) reference")
                assertBitIdentical(prefetched, parent, "\(dtype) S=\(steps) parent")
                let offBefore = Qwen4ExpRouterPrefetchInvocation.snapshot()
                let off = try XCTUnwrap(
                    Qwen4ExpRouterGEMV.$enabledOverride.withValue(true) {
                        Qwen4ExpRouterGEMV.$prefetchOverride.withValue(false) {
                            Qwen4ExpRouterGEMV.apply(linear, x)
                        }
                    })
                XCTAssertEqual(
                    Qwen4ExpRouterPrefetchInvocation.snapshot(), offBefore,
                    "\(dtype) S=\(steps): off runs no prefetch launch")
                assertBitIdentical(off, reference, "\(dtype) S=\(steps) off reference")
            }
        }
        // Rows past the checked envelope and other shapes keep the parent route.
        let linear = gate(256, 2048, .bfloat16, seed: 9_930)
        let nine = (MLXRandom.normal([1, 9, 2048], key: MLXRandom.key(9_931)) * 2)
            .asType(.bfloat16)
        eval(nine)
        let before = Qwen4ExpRouterPrefetchInvocation.snapshot()
        let parentNine = try XCTUnwrap(
            Qwen4ExpRouterGEMV.$enabledOverride.withValue(true) {
                Qwen4ExpRouterGEMV.apply(linear, nine)
            })
        let forcedNine = try XCTUnwrap(
            Qwen4ExpRouterGEMV.$enabledOverride.withValue(true) {
                Qwen4ExpRouterGEMV.$prefetchOverride.withValue(true) {
                    Qwen4ExpRouterGEMV.apply(linear, nine)
                }
            })
        XCTAssertEqual(Qwen4ExpRouterPrefetchInvocation.snapshot(), before)
        assertBitIdentical(forcedNine, parentNine, "rows 9 keeps the parent route")
        let other = gate(128, 1024, .bfloat16, seed: 9_932)
        let x = (MLXRandom.normal([1, 3, 1024], key: MLXRandom.key(9_933)) * 2)
            .asType(.bfloat16)
        eval(x)
        let otherBefore = Qwen4ExpRouterPrefetchInvocation.snapshot()
        let otherParent = try XCTUnwrap(
            Qwen4ExpRouterGEMV.$enabledOverride.withValue(true) {
                Qwen4ExpRouterGEMV.apply(other, x)
            })
        let otherPrefetch = try XCTUnwrap(
            Qwen4ExpRouterGEMV.$enabledOverride.withValue(true) {
                Qwen4ExpRouterGEMV.$prefetchOverride.withValue(true) {
                    Qwen4ExpRouterGEMV.apply(other, x)
                }
            })
        XCTAssertEqual(Qwen4ExpRouterPrefetchInvocation.snapshot(), otherBefore)
        assertBitIdentical(otherPrefetch, otherParent, "other shape keeps the parent route")
    }

    func testPreCheckVerifiesBothParentsAndFallsBackOnMismatch() throws {
        try XCTSkipIf(Device.defaultDevice().deviceType != .gpu)
        let gates = [
            gate(256, 2048, .bfloat16, seed: 9_940),
            gate(256, 2048, .bfloat16, seed: 9_941),
            gate(256, 2048, .float32, seed: 9_942),
        ]
        let result = Qwen4ExpRouterGEMV.$enabledOverride.withValue(true) {
            Qwen4ExpRouterGEMV.$prefetchOverride.withValue(true) {
                Qwen4ExpRouterGEMV.preCheckRouterPrefetch(gates: gates)
            }
        }
        XCTAssertEqual(result.checked, 16, "rows 1...8 for bfloat16 and float32")
        XCTAssertEqual(result.failed, 0, "\(result)")
        XCTAssertEqual(
            Qwen4ExpRouterGEMV.prefetchVerified(dtype: .bfloat16, inputs: 2048, outputs: 256),
            true)
        XCTAssertEqual(
            Qwen4ExpRouterGEMV.prefetchVerified(dtype: .float32, inputs: 2048, outputs: 256),
            true)
        // A second check of the same shapes re-checks and agrees; a forced
        // mismatch records a failed verdict and leaves the parent route.
        Qwen4ExpRouterGEMV.resetRouterPrefetchForTesting()
        let failed = Qwen4ExpRouterGEMV.$enabledOverride.withValue(true) {
            Qwen4ExpRouterGEMV.$prefetchOverride.withValue(true) {
                Qwen4ExpRouterGEMV.$failPrefetchSelfCheckForTesting.withValue(true) {
                    Qwen4ExpRouterGEMV.preCheckRouterPrefetch(gates: gates)
                }
            }
        }
        XCTAssertEqual(failed.checked, 16)
        XCTAssertEqual(failed.failed, 16)
        XCTAssertEqual(
            Qwen4ExpRouterGEMV.prefetchVerified(dtype: .bfloat16, inputs: 2048, outputs: 256),
            false)
    }
}
