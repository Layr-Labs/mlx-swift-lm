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
                ("certified exact", Inkling2CertifiedHead.exactSource),
                ("certified select", Inkling2CertifiedHead.selectBody),
                ("certified race partial", Inkling2CertifiedHead.racePartialSource),
                ("bytes rows product", Inkling2BytesRows.productSource),
                ("rows product", Inkling2Kernels.rowsProductSource),
                ("DSpark certified select", Inkling2DSparkCertifiedUnembed.selectSource),
                ("exact FP32 product", Inkling2ExactFP32.kernelSource),
                ("expert sort count", Inkling2ExpertSort.countSource),
                ("expert sort scatter", Inkling2ExpertSort.scatterSource),
                ("gate input", Inkling2GateInput.source),
                ("vision layer norm", Inkling2VisionLayerNorm.source),
                ("segmented product", Inkling2Kernels.segmentedSource),
                ("transformed GEMV", Inkling2Kernels.transformedGemvSource),
                ("loop messages", Inkling2Kernels.loopMessagesSource),
                ("loop messages hoisted", Inkling2Kernels.loopMessagesHoistSource),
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
                }
            }
            // The given-norms mix variants: projection pairs, pairs only, hoisted
            // loads and the deferred live-row exit.
            + [
                (true, false, false, false), (true, false, true, false), (true, false, true, true),
                (true, true, false, false), (true, true, true, false), (true, true, true, true),
                (false, false, true, false), (false, false, true, true),
            ].map { pairs, pairsOnly, hoist, deferLiveRows in
                (
                    "layer mix pairs \(pairs) only \(pairsOnly) hoist \(hoist) defer \(deferLiveRows)",
                    Inkling2Kernels.mixSource(
                        convolved: false, gates: false, projectionPairs: pairs,
                        pairsOnly: pairsOnly, hoist: hoist, deferLiveRows: deferLiveRows)
                )
            }

        @Test(arguments: sources)
        func kernelClearsEveryArrayAfterItsLastUse(kernel: String, body: String) throws {
            try ThreadgroupClearAssertions.expectClearsEveryArray(kernel, body)
        }

        /// The gathering expert kernels return early when the threadgroup has no
        /// work item, so each such exit clears the preamble's arrays first.
        @Test(arguments: [
            ("gate/up tiles", Inkling2Kernels.expertSource(up: true, planned: false)),
            ("down tiles", Inkling2Kernels.expertSource(up: false, planned: false)),
            ("gate/up group", Inkling2Kernels.gateUpGroupSource),
            ("down group", Inkling2Kernels.downGroupSource),
        ])
        func gatheringKernelClearsOnEveryExit(kernel: String, body: String) throws {
            let exits = body.matches(of: /if \(expert < 0\) \{[^}]*\}/)
            #expect(!exits.isEmpty, "\(kernel)")
            for exit in exits {
                let branch = String(exit.output)
                let clear = try #require(
                    branch.range(
                        of:
                            "threadgroup_clear(tid, nt, ink2_counts, ink2_work, ink2_scan, ink2_pairs);"
                    ))
                let leave = try #require(branch.range(of: "return;"))
                #expect(clear.upperBound <= leave.lowerBound, "\(kernel)")
            }
            var rest = body
            for exit in exits.reversed() { rest.removeSubrange(exit.range) }
            try ThreadgroupClearAssertions.expectClearsEveryArray(kernel, rest)
        }

        /// The certified proxy tile's non-list branch clears its own arrays and
        /// returns; the list path clears its arrays at the end.
        @Test func certifiedProxyTileClearsOnEachPath() throws {
            let body = Inkling2CertifiedHead.proxyTileSource
            let open = try #require(body.range(of: "if constexpr (!LIST) {"))
            let exit = try #require(
                body[open.upperBound...].firstMatch(
                    of:
                        /threadgroup_clear\(tid, threads_per_threadgroup\.x, tgMax, tgBest\);\s*return;\s*\}/
                ))
            var branch = String(body[open.lowerBound ..< exit.range.upperBound])
            branch = branch.replacingOccurrences(of: "return;", with: "")
            try ThreadgroupClearAssertions.expectClearsEveryArray("proxy tile, not a list", branch)
            var rest = body
            rest.removeSubrange(open.lowerBound ..< exit.range.upperBound)
            try ThreadgroupClearAssertions.expectClearsEveryArray("proxy tile, list", rest)
        }

        /// The message gate keeps nothing in threadgroup memory.
        @Test func stageMessageGateHasNoThreadgroupMemory() {
            let code = ThreadgroupClearAssertions.withoutComments(
                Inkling2StageFusion.messageGateSource)
            #expect(!code.contains(/\bthreadgroup[ \t]/))
        }

        /// The tiled exact FP32 product keeps the layout `estimatedThreadgroupBytes`
        /// models, so each `if constexpr` branch zeroes its unaligned arrays element
        /// by element, between two barriers, before it ends.
        @Test func exactFP32TiledZeroesEachBranch() throws {
            let code = ThreadgroupClearAssertions.withoutComments(Inkling2ExactFP32.tiledSource)
            #expect(!code.contains("alignas"))
            #expect(!code.contains(/\breturn\b/))
            let blocks = code.matches(
                of:
                    /threadgroup_barrier\(mem_flags::mem_threadgroup\);\s*threadgroup_zero_span\(&xs\[0\]\[0\]\[0\],[^;]*\);\s*threadgroup_zero_span\(&ws\[0\]\[0\]\[0\],[^;]*\);\s*threadgroup_barrier\(mem_flags::mem_threadgroup\);/
            )
            try #require(blocks.count == 2)
            let arrays = /\b(xs|ws)\b/
            // After the first branch's zeroing, the next mention declares the second's arrays.
            let next = code[blocks[0].range.upperBound...]
            let mention = try #require(next.firstMatch(of: arrays))
            #expect(next[..<mention.range.lowerBound].contains("} else {"))
            #expect(
                next[mention.range.lowerBound...].hasPrefix("xs[DBUF][BK][XP], ws[DBUF][BK][WP];"))
            #expect(code[blocks[1].range.upperBound...].firstMatch(of: arrays) == nil)
        }

        static let mixDownSources: [(String, String)] = [
            ("given", Inkling2Kernels.mixDownSource(convolved: false)),
            ("convolved", Inkling2Kernels.mixDownSource(convolved: true)),
            ("given hoisted", Inkling2Kernels.mixDownSource(convolved: false, hoist: true)),
            (
                "given hoisted, deferred exit",
                Inkling2Kernels.mixDownSource(convolved: false, hoist: true, deferLiveRows: true)
            ),
        ]

        /// The fused mix + down projection keeps the exact byte model
        /// `mixDownThreadgroupBytes`, so its arrays stay unaligned and are zeroed
        /// element by element, between two barriers, before each exit. Every
        /// other return is the whole threadgroup's, before its path uses them.
        @Test(arguments: mixDownSources)
        func mixDownZeroesEveryArrayBeforeEachExit(kernel: String, body: String) throws {
            let code = ThreadgroupClearAssertions.withoutComments(body)
            let declared = ThreadgroupClearAssertions.declaredArrays(code)
            #expect(declared == ["xs4", "red", "mma_out", "done_cnt"], "\(kernel)")
            #expect(!code.contains("alignas"), "\(kernel)")
            let barrier = #"threadgroup_barrier\(mem_flags::mem_threadgroup\);"#
            let zeroing = try Regex(
                barrier
                    + declared.map { #"\s*threadgroup_zero_span\([^;]*\b"# + $0 + #"\b[^;]*\);"# }
                    .joined() + #"\s*"# + barrier)
            let blocks = code.matches(of: zeroing)
            try #require(blocks.count == 2, "\(kernel)")
            // The MMA path returns right after the first; nothing follows the second.
            let mmaExit = code[blocks[0].range.upperBound...]
            let leave = try #require(mmaExit.firstMatch(of: /\A\s*return;/))
            #expect(
                code[blocks[1].range.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
                    .isEmpty, "\(kernel)")
            let alias = try #require(code.range(of: "threadgroup PO* xs = (threadgroup PO*)xs4;"))
            let mma = try #require(code.range(of: "if constexpr (MD_MMA_OK) {"))
            let names = try Regex(#"\b("# + declared.joined(separator: "|") + #")\b"#)
            var others = 0
            for exit in code.matches(of: /\breturn\b/)
            where !leave.range.contains(exit.range.lowerBound) {
                let start =
                    exit.range.lowerBound < mma.lowerBound
                    ? alias.upperBound
                    : exit.range.lowerBound < blocks[0].range.lowerBound
                        ? mma.upperBound : leave.range.upperBound
                #expect(
                    code[start ..< exit.range.lowerBound].firstMatch(of: names) == nil,
                    "\(kernel): a return after its path uses an array")
                others += 1
            }
            #expect(
                body.ranges(of: "The whole threadgroup returns here").count == others,
                "\(kernel)")
        }

        /// The transformed GEMV stages its input only on a branch every thread
        /// of the threadgroup takes together, so the clear sits inside it.
        @Test func transformedGemvClearsInsideTheStagedBranch() throws {
            let body = Inkling2Kernels.transformedGemvSource
            let branch = try #require(body.range(of: "if (XMODE == 2 || tgPlane >= 0) {"))
            let otherwise = try #require(
                body.range(
                    of: "} else if constexpr (XMODE == 1) {",
                    range: branch.upperBound ..< body.endIndex))
            let clear = try #require(body.range(of: "threadgroup_clear("))
            #expect(branch.upperBound < clear.lowerBound && clear.upperBound < otherwise.lowerBound)
        }

        /// Threadgroup scalars derived from the request are zeroed after their
        /// last use, between two barriers (the clear that follows starts with one).
        @Test(arguments: [("plan", Inkling2Kernels.planSource, "ink2_items")])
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

        /// Each simdgroup of the prefill kernel uses its own slices of the bias
        /// scratch and `tg_o_all`, so each zeroes those slices after its last use.
        /// The kernel's only return comes before the arrays are declared.
        @Test(arguments: [(false, false), (true, false), (false, true), (true, true)])
        func pagedPrefillZeroesEachSimdgroupSlice(combineValueStages: Bool, ringBias: Bool) throws {
            let code = ThreadgroupClearAssertions.withoutComments(
                Inkling2PagedAttentionMetal.prefillSource(
                    combineValueStages: combineValueStages, ringBias: ringBias))
            let scratch = ringBias ? "rb" : "scratch_all"
            #expect(
                Set(ThreadgroupClearAssertions.declaredArrays(code)) == [scratch, "tg_o_all"])
            #expect(!code.contains("alignas"))
            let zeroing =
                ringBias
                ? "threadgroup_zero_span(rb, 16 * 10, lane, 32);"
                : "threadgroup_zero_span(scratch, 16 * BIAS_STRIDE, lane, 32);"
            let spans = code.ranges(of: zeroing)
            try #require(spans.count == 1)
            let span = spans[0]
            #expect(
                code[..<span.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
                    .hasSuffix("simdgroup_barrier(mem_flags::mem_threadgroup);"))
            let rest = code[span.upperBound...].filter { !$0.isWhitespace }
            #expect(
                rest
                    == "ifconstexpr(STAGE_NF>0){threadgroup_zero_span(tg_o_all+sg*(STAGE_NF*2*32),STAGE_NF*2*32,lane,32);}"
            )
            let declaration = try #require(code.firstMatch(of: /threadgroup float4? \w+\[/))
            for exit in code.matches(of: /\breturn;/) {
                #expect(exit.range.lowerBound < declaration.range.lowerBound)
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
