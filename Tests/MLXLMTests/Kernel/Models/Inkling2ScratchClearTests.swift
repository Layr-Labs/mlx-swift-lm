import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

extension KernelTests {
    /// The Inkling 2 kernels zero their threadgroup arrays before the
    /// threadgroup exits.
    @Suite(.serialized)
    struct Inkling2ScratchClearTests {
        static let sources: [(String, String)] =
            [
                ("certified proxy tile", Inkling2CertifiedHead.proxyTileSource),
                ("certified exact", Inkling2CertifiedHead.exactSource),
                ("certified select", Inkling2CertifiedHead.selectSource),
                ("certified race partial", Inkling2CertifiedHead.racePartialSource),
                ("bytes rows product", Inkling2BytesRows.productSource),
                ("rows product", Inkling2Kernels.rowsProductSource),
                ("DSpark certified select", Inkling2DSparkCertifiedUnembed.selectSource),
                ("exact FP32 product", Inkling2ExactFP32.kernelSource),
                ("exact FP32 tiled product", Inkling2ExactFP32.tiledSource),
                ("expert sort count", Inkling2ExpertSort.countSource),
                ("expert sort scatter", Inkling2ExpertSort.scatterSource),
                ("gate input", Inkling2GateInput.source),
                ("stage message gate", Inkling2StageFusion.messageGateSource),
                ("vision layer norm", Inkling2VisionLayerNorm.source),
                ("segmented product", Inkling2Kernels.segmentedSource),
                ("transformed GEMV", Inkling2Kernels.transformedGemvSource),
                ("loop messages", Inkling2Kernels.loopMessagesSource),
                ("gate tail partial", Inkling2Kernels.gateTailPartialSource),
                ("planned gate/up tiles", Inkling2Kernels.expertSource(up: true, planned: true)),
                ("planned down tiles", Inkling2Kernels.expertSource(up: false, planned: true)),
                ("plan", Inkling2Kernels.planSource),
                ("router GEMV select", Inkling2Kernels.routerSelectSource),
                ("fused router", Inkling2Kernels.routerFusedSource),
                ("gate/up group mixed", Inkling2Kernels.gateUpGroupMixedSource),
                ("down group mixed", Inkling2Kernels.downGroupMixedSource),
            ]
            + (1 ... Inkling2ResidualMix.maximumStates).map {
                ("residual mix \($0) states", Inkling2ResidualMix.source(states: $0))
            }
            + [false, true].flatMap { convolved in
                [false, true].map { gates in
                    (
                        "layer mix convolved \(convolved) gates \(gates)",
                        Inkling2Kernels.mixSource(convolved: convolved, gates: gates)
                    )
                } + [
                    (
                        "layer mix down convolved \(convolved)",
                        Inkling2Kernels.mixDownSource(convolved: convolved)
                    )
                ]
            }

        @Test(arguments: sources)
        func kernelClearsEveryArrayAfterItsLastUse(kernel: String, body: String) throws {
            try ThreadgroupClearAssertions.expectClearsEveryArray(kernel, body)
        }

        /// The gathering expert kernels return early when the threadgroup has no
        /// work item, so that exit clears the preamble's arrays first.
        @Test(arguments: [
            ("gate/up tiles", Inkling2Kernels.expertSource(up: true, planned: false)),
            ("down tiles", Inkling2Kernels.expertSource(up: false, planned: false)),
            ("gate/up group", Inkling2Kernels.gateUpGroupSource),
            ("down group", Inkling2Kernels.downGroupSource),
        ])
        func gatheringKernelClearsOnEveryExit(kernel: String, body: String) throws {
            let exit = try #require(body.firstMatch(of: /if \(expert < 0\) \{[^}]*\}/))
            let branch = String(exit.output)
            let clear = try #require(
                branch.range(
                    of: "threadgroup_clear(tid, nt, ink2_counts, ink2_work, ink2_scan, ink2_pairs);"
                ))
            let leave = try #require(branch.range(of: "return;"))
            #expect(clear.upperBound <= leave.lowerBound, "\(kernel)")
            var rest = body
            rest.removeSubrange(exit.range)
            try ThreadgroupClearAssertions.expectClearsEveryArray(kernel, rest)
        }

        /// The transformed GEMV stages its input only on a branch every thread
        /// of the threadgroup takes together, so the clear sits inside it.
        @Test func transformedGemvClearsInsideTheStagedBranch() throws {
            let body = Inkling2Kernels.transformedGemvSource
            let branch = try #require(
                body.range(of: "if (STAGE && (XMODE == 2 || tgPlane >= 0)) {"))
            let otherwise = try #require(
                body.range(
                    of: "} else if (XMODE == 1) {", range: branch.upperBound ..< body.endIndex))
            let clear = try #require(body.range(of: "threadgroup_clear("))
            #expect(branch.upperBound < clear.lowerBound && clear.upperBound < otherwise.lowerBound)
        }

        /// Threadgroup scalars derived from the request are zeroed after their
        /// last use, between two barriers (the clear that follows starts with one).
        @Test(arguments: [
            ("plan", Inkling2Kernels.planSource, "ink2_items"),
            ("fused router", Inkling2Kernels.routerFusedSource, "ink2_arrival"),
        ])
        func kernelZeroesItsThreadgroupScalar(kernel: String, body: String, name: String) throws {
            let code = ThreadgroupClearAssertions.withoutComments(body)
            let zero = try #require(code.range(of: "threadgroup_zero_span(&\(name), 1u,"))
            let mentions = code.matches(of: try Regex("\\b\(name)\\b")).map(\.range)
                .filter { $0.lowerBound < zero.lowerBound || $0.lowerBound >= zero.upperBound }
            #expect(mentions.allSatisfy { $0.upperBound <= zero.lowerBound }, "\(kernel)")
            let before = code[..<zero.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
            #expect(before.hasSuffix(Self.barrier), "\(kernel)")
            let after = code[zero.upperBound...].drop { $0 != ";" }.dropFirst()
            #expect(
                after.trimmingCharacters(in: .whitespacesAndNewlines)
                    .hasPrefix("threadgroup_clear("), "\(kernel)")
        }

        /// The paged attention kernels keep exact threadgroup byte models, so
        /// their arrays stay unaligned and are zeroed element by element.
        @Test(arguments: [
            ("paged split", Inkling2PagedAttentionMetal.splitBody),
            ("paged fused", Inkling2PagedAttentionMetal.fusedBody),
            ("paged sequential", Inkling2PagedAttentionMetal.sequentialBody),
        ])
        func pagedKernelZeroesEveryArrayAfterItsLastUse(kernel: String, body: String) throws {
            let code = ThreadgroupClearAssertions.withoutComments(body)
            let declared = ThreadgroupClearAssertions.declaredArrays(code)
            #expect(!declared.isEmpty, "\(kernel)")
            #expect(!code.contains("alignas"), "\(kernel)")
            var zeroed = code.startIndex
            for name in declared {
                let spans = code.ranges(of: "threadgroup_zero_span(\(name),")
                try #require(spans.count == 1, "\(kernel): \(name) is zeroed \(spans.count) times")
                let span = spans[0]
                zeroed = max(zeroed, span.upperBound)
                let mentions = code.matches(of: try Regex("\\b\(name)\\b")).map(\.range)
                    .filter { $0.lowerBound < span.lowerBound || $0.lowerBound >= span.upperBound }
                #expect(
                    mentions.allSatisfy { $0.upperBound <= span.lowerBound },
                    "\(kernel): \(name) is used after it is zeroed")
                // Every statement between the barriers around it zeroes an array.
                let open = try #require(
                    code[..<span.lowerBound].range(of: Self.barrier, options: .backwards))
                let close = try #require(code[span.upperBound...].range(of: Self.barrier))
                let statements = code[open.upperBound ..< close.lowerBound].split(separator: ";")
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                #expect(
                    statements.allSatisfy { $0.hasPrefix("threadgroup_zero_span(") },
                    "\(kernel): \(name) is not zeroed between two barriers")
            }
            for exit in code.matches(of: /\breturn\b/) {
                #expect(exit.range.lowerBound > zeroed, "\(kernel): a return before the zeroing")
            }
        }

        /// Each simdgroup of the prefill kernel uses its own slice of
        /// `scratch_all`, so each zeroes that slice after its last use. The
        /// only return comes before the array is declared.
        @Test func pagedPrefillZeroesEachSimdgroupSlice() throws {
            let code = ThreadgroupClearAssertions.withoutComments(
                Inkling2PagedAttentionMetal.prefillBody)
            #expect(ThreadgroupClearAssertions.declaredArrays(code) == ["scratch_all"])
            let declaration = try #require(
                code.range(of: "threadgroup float scratch_all[NS * 16 * 64];"))
            #expect(code.contains("threadgroup float* scratch = scratch_all + sg * 16 * 64;"))
            let spans = code.ranges(of: "threadgroup_zero_span(scratch, 16 * 64, lane, 32);")
            try #require(spans.count == 1)
            let span = spans[0]
            #expect(
                code[..<span.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
                    .hasSuffix("simdgroup_barrier(mem_flags::mem_threadgroup);"))
            #expect(
                code[span.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            for exit in code.matches(of: /\breturn\b/) {
                #expect(exit.range.lowerBound < declaration.lowerBound)
            }
        }

        @Test func kernelHeadersCarryTheScratchHelpers() {
            for header in [
                Inkling2Kernels.header, Inkling2Kernels.rowHeader,
                Inkling2Kernels.expertsGemvHeader, Inkling2BytesRows.header,
                Inkling2PagedAttentionMetal.header,
            ] {
                #expect(header.contains(ThreadgroupScratch.metalSource))
            }
        }

        static let barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);"
    }
}
