import Foundation
import MLX
import MLXFast
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    /// The NAX-gated kernels that hold request data in threadgroup memory zero
    /// it before the threadgroup exits.
    @Suite(.serialized)
    struct NAXScratchClearTests {
        static let kdaPrefillSources: [(String, String)] =
            [("GLM KDA prefill pipelined", GLM5NextKDAPrefillKernel.Pipelined.text())]
            + [true, false].flatMap { fused in
                [GLM5NextKDAPrefillKernel.Order.serving, .paired].flatMap { order in
                    [8, 16].map { block in
                        (
                            "GLM KDA prefill fused \(fused) \(order) tb\(block)",
                            GLM5NextKDAPrefillKernel.Source.text(
                                fused: fused, order: order, block: block)
                        )
                    }
                }
            }

        /// The NAX prefill kernels for Inkling 2's experts, GEMMs and certified router.
        static let inkling2PrefillSources: [(String, String)] =
            [
                ("Inkling2 MoE prefill fast plan", Inkling2MoEPrefill.planFastSource),
                ("Inkling2 MoE prefill dequantization check", Inkling2MoEPrefill.deqCheckSource),
                ("Inkling2 MoE prefill combine", Inkling2MoEPrefill.combineSource),
                ("Inkling2 MoE prefill scale histogram", Inkling2MoEPrefill.scaleHistSource),
                ("Inkling2 prefill gate down", Inkling2PrefillGEMM.gate1DownSource),
                ("Inkling2 prefill three-gate down", Inkling2PrefillGEMM.gate3DownSource),
                (
                    "Inkling2 prefill shared three-gate down",
                    Inkling2PrefillGEMM.gate3DownSharedSource
                ),
                ("Inkling2 prefill split-K GEMM", Inkling2PrefillGEMM.splitKSource),
            ]
            + [false, true].map { diag in
                (
                    "Inkling2 certified router diag \(diag)",
                    Inkling2ExactFP32.routerCertNaxSource(diag: diag)
                )
            }

        static let sources: [(String, String)] =
            [
                ("tile scan", MiMoV26NAXMetalSources.scanSource),
                ("ModelOpt NVFP4 route", ModelOptNVFP4NAXExperts.routeSource),
                ("GLM MoE prefill route", GLM5NextMoEPrefillKernel.routeSource),
                ("Nemotron Super SSD chunked", NemotronSuperSSDChunked.source),
                ("Qwen4 HC prefill", Qwen4ExpHCPrefillNax.source),
                ("Qwen4 QSA indexer", Qwen4ExpQSAIndexerNax.source),
                // The only return there is a lambda's, not the kernel's.
                (
                    "Qwen4 QSA attention",
                    Qwen4ExpQSANax.source.replacing(/\{ return [^;]*; \}/, with: "{}")
                ),
                ("Inkling2 MoE prefill plan", Inkling2MoEPrefill.planSource),
            ] + kdaPrefillSources + inkling2PrefillSources

        @Test(arguments: sources)
        func kernelClearsEveryArrayAfterItsLastUse(kernel: String, body: String) throws {
            try ThreadgroupClearAssertions.expectClearsEveryArray(kernel, body)
        }

        #if os(macOS)
        @Test func sparsePrefillClearsItsArrays() throws {
            try ThreadgroupClearAssertions.expectClearsEveryArray(
                "GLM sparse prefill", GLM5NextSparsePrefillKernel.tensorSource)
        }
        #endif

        /// Headers that other kernels share carry the helper themselves.
        @Test func sharedHeadersCarryTheHelper() {
            for header in [MiMoV26NAXMetalSources.scanHeader, Qwen4ExpHCPrefillNax.header] {
                #expect(header.hasPrefix(ThreadgroupScratch.metalSource))
            }
        }

        /// The plan's tile count is a threadgroup scalar: it is zeroed after its
        /// last read, between barriers, before the arrays are cleared.
        @Test func moePrefillPlanZeroesItsTileCount() throws {
            let body = Inkling2MoEPrefill.planSource
            let lastRead = try #require(body.range(of: "row = ntiles + tid"))
            let zero = try #require(body.range(of: "threadgroup_zero_span(&ntiles, 1u,"))
            let clear = try #require(body.range(of: "threadgroup_clear("))
            let barrier = try #require(
                body.range(
                    of: "threadgroup_barrier(mem_flags::mem_threadgroup);", options: .backwards,
                    range: body.startIndex ..< zero.lowerBound))
            #expect(lastRead.upperBound < barrier.lowerBound)
            #expect(zero.upperBound < clear.lowerBound)
        }

        /// The scan is plain Metal, so it runs on any GPU: its tiles match a CPU
        /// cut of the same sorted rows.
        @Test(arguments: [64, 128])
        func tileScanMatchesCPUTiles(tileRows: Int) {
            let counts = [0, 70, 1, 0, 128, 129, 0, 3]
            let indices = counts.enumerated().flatMap {
                Array(repeating: UInt32($0.offset), count: $0.element)
            }
            var expected: [UInt32] = []
            var start = 0
            for (expert, count) in counts.enumerated() {
                for row in stride(from: start, to: start + count, by: tileRows) {
                    expected += [
                        UInt32(row), UInt32(expert), UInt32(min(tileRows, start + count - row)), 0,
                    ]
                }
                start += count
            }
            let maxTiles = (indices.count + tileRows - 1) / tileRows + counts.count
            let scan = MLXFast.metalKernel(
                name: "nax_scratch_clear_tile_scan",
                inputNames: ["idx", "params"], outputNames: ["tiles", "tile_count"],
                source: MiMoV26NAXMetalSources.scanSource,
                header: MiMoV26NAXMetalSources.scanHeader + "\n", ensureRowContiguous: true)
            let out = scan(
                [
                    MLXArray(indices),
                    MLXArray([Int32(indices.count), Int32(counts.count), Int32(maxTiles)]),
                ],
                template: [("BM", tileRows), ("MAXE", 256)],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[maxTiles * 4], [1]], outputDTypes: [.uint32, .uint32],
                initValue: 0)
            let count = Int(out[1].item(UInt32.self))
            #expect(count * 4 == expected.count)
            #expect(Array(out[0].asArray(UInt32.self).prefix(count * 4)) == expected)
        }
    }
}
