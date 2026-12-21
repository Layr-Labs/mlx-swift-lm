// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {
    /// `KernelScratch`'s generated wipe declares its own locals inside the kernel. A
    /// threadgroup array with the same name as one of them (the A3B prefill sorts
    /// clear arrays named `base`) made `auto base = ...(&base)`, which Metal rejects
    /// at the kernel's first launch. The locals carry a reserved prefix.
    @Suite("Kernel scratch helper names", .serialized)
    struct KernelScratchNameTests {
        static let locals = [
            "kscratch_id", "kscratch_count", "kscratch_bytes", "kscratch_base", "kscratch_words16",
            "kscratch_i",
        ]

        @Test func everyHelperLocalIsPrefixed() {
            // Through an alias: these names declare no storage, so the scratch checker
            // (scripts/check_threadgroup.py) must not read them as kernel wipes.
            typealias Scratch = KernelScratch
            let text =
                Scratch.clear("a b[4]") + Scratch.clear("c", width: 4)
                + Scratch.clear("d", width: 2) + Scratch.initialize("e")
            for local in Self.locals {
                #expect(text.contains(local), "\(local)")
            }
            for declaration in [
                "auto base ", "uint bytes ", "uint words16 ", "uint i ", "uint scratchID ",
                "uint scratchCount ",
            ] {
                #expect(!text.contains(declaration), "\(declaration)")
            }
        }

        /// Arrays named like the old locals compile, run and are cleared on the GPU,
        /// at every store width and for a prefix.
        @Test func arraysNamedLikeTheLocalsCompileOnTheGPU() throws {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let source = """
                alignas(16) threadgroup uint base[64];
                alignas(16) threadgroup uint bytes[8];
                alignas(16) threadgroup uint words16[4];
                threadgroup float i[32];
                threadgroup ushort scratchID[16];
                threadgroup uint scratchCount[3];
                const uint t = thread_index_in_threadgroup;
                base[t] = t + 1u;
                if (t < 8u) { bytes[t] = 2u; }
                if (t < 4u) { words16[t] = 3u; }
                if (t < 32u) { i[t] = 4.0f; }
                if (t < 16u) { scratchID[t] = ushort(5); }
                if (t < 3u) { scratchCount[t] = 6u; }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                y[t] = x[t] + base[(t + 1u) % 64u] + bytes[t % 8u] + words16[t % 4u]
                    + uint(i[t % 32u]) + uint(scratchID[t % 16u]) + scratchCount[t % 3u];
                \(KernelScratch.clear("base bytes words16"))
                \(KernelScratch.clear("i scratchCount", width: 4))
                \(KernelScratch.clear("scratchID", width: 2))
                """
            let kernel = MLXFast.metalKernel(
                name: "darkbloom_kernel_scratch_name_check", inputNames: ["x"], outputNames: ["y"],
                source: source)
            let x = MLXArray(Array(repeating: UInt32(0), count: 64))
            let y = try withError {
                let out = kernel(
                    [x], grid: (64, 1, 1), threadGroup: (64, 1, 1), outputShapes: [[64]],
                    outputDTypes: [.uint32])[0]
                try checkedEval(out)
                return out
            }
            let values: [UInt32] = y.asArray(UInt32.self)
            // base[t + 1] = t + 2, plus 2 + 3 + 4 + 5 + 6 from the other arrays.
            let expected: [UInt32] = (0 ..< 64).map { (t: Int) -> UInt32 in UInt32((t + 1) % 64 + 21) }
            #expect(values == expected)
        }
    }
}
