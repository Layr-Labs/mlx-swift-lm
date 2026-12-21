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
        @Test func registeredDraftScratch() throws {
            _ = Inkling2DSparkModel.nonNAXKernelThreadgroupBytes()
            let sizes = Inkling2CertifiedHead.dsparkNonNAXKernelThreadgroupBytes()
            #expect(sizes["inkling2_dspark_prep_shortlist_fwht"] == 4 * (4096 + 8 + 8 + 1))
            for owner in ["dspark", "certified_dspark"] {
                let names = Inkling2CertifiedHead.nonNAXRegisteredKernelNames(owner: owner)
                #expect(!names.isEmpty)
                for name in names {
                    let source = try #require(Inkling2CertifiedHead.nonNAXKernelSource(named: name))
                    let body = ThreadgroupClearAssertions.withoutComments(source)
                    try ThreadgroupClearAssertions.expectZeroExitsFollowBarriers(name, body)
                    let calls = body.matches(of: ThreadgroupClearAssertions.zeroing)
                    let arrays = ThreadgroupClearAssertions.declaredArrays(body)
                    for array in Set(arrays) {
                        let word = try Regex("\\b\(array)\\b")
                        let clears = calls.filter { $0.1.contains(word) }
                        let count = arrays.filter { $0 == array }.count
                        #expect(clears.count >= count, "\(name): \(array)")
                        let last = try #require(clears.last)
                        #expect(!body[last.range.upperBound...].contains(word), "\(name): \(array)")
                    }
                }
            }
        }

        static let sources: [(String, String)] =
            [
                ("certified exact", Inkling2CertifiedHead.exactSource),
                ("certified upper norm", Inkling2CertifiedHead.upperNormBody),
                ("certified compact", Inkling2CertifiedHead.compactFastU4Source),
                ("certified exact tau", Inkling2CertifiedHead.exactTauSource),
                (
                    "certified exact tau and compact",
                    Inkling2CertifiedHead.fusedExactTauCompactSource
                ),
                ("certified exact select", Inkling2CertifiedHead.exactSelectSource),
                (
                    "certified adaptive exact select",
                    Inkling2CertifiedHead.adaptiveExactSelectSource
                ),
                ("certified NAX build", Inkling2CertifiedHead.naxBuildH256Source),
                ("certified NAX prep", Inkling2CertifiedHead.prepH256SeedNaxSource),
                (
                    "certified NAX exact tau and compact",
                    Inkling2CertifiedHead.fusedExactTauCompactNaxSource
                ),
                (
                    "certified NAX adaptive select",
                    Inkling2CertifiedHead.adaptiveFastSelectNaxSource
                ),
                ("bytes rows product", Inkling2BytesRows.productSource),
                ("rows product", Inkling2Kernels.rowsProductSource),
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
            + layerSources + combinePostMLPSources + prefillFusionSources

        @Test(arguments: sources)
        func kernelClearsEveryArrayAfterItsLastUse(kernel: String, body: String) throws {
            try ThreadgroupClearAssertions.expectClearsEveryArray(kernel, body)
        }

        /// Kernels whose arrays have one reader per element after their last
        /// barrier: each reader zeroes what it read, so no barrier is added.
        static let ownedSources: [(String, String)] = [
            ("certified select", Inkling2CertifiedHead.selectBody),
            ("certified race partial", Inkling2CertifiedHead.racePartialSource),
            ("certified proxy GEMV", Inkling2CertifiedHead.proxyGemvMultiSource),
            ("certified proxy", Inkling2CertifiedHead.proxySource),
            ("certified exact tau fast", Inkling2CertifiedHead.exactTauFastSource),
            ("certified NAX stage 1", Inkling2CertifiedHead.naxSg4TgLutStage1Source),
            ("DSpark certified select", Inkling2DSparkCertifiedUnembed.selectSource),
            ("DSpark row-skip select", Inkling2DSparkCertifiedUnembed.rowSkipSelectSource),
        ]

        /// Every array is zeroed after its last mention, and the owned zeroing
        /// comes after the kernel's last barrier, when each element has one reader.
        @Test(arguments: ownedSources)
        func ownedZeroingFollowsTheLastBarrier(kernel: String, body: String) throws {
            try ThreadgroupClearAssertions.expectZeroesEveryArray(kernel, body)
            let code = ThreadgroupClearAssertions.withoutComments(body)
            let owned = try #require(code.firstRange(of: "threadgroup_zero_owned"), "\(kernel)")
            #expect(
                code[owned.lowerBound...].firstMatch(of: ThreadgroupClearAssertions.barrierOrClear)
                    == nil, "\(kernel): a barrier after the owned zeroing")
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
                            "threadgroup_clear_exit(tid, nt, ink2_counts, ink2_work, ink2_scan, ink2_pairs);"
                    ))
                let leave = try #require(branch.range(of: "return;"))
                #expect(clear.upperBound <= leave.lowerBound, "\(kernel)")
            }
            var rest = body
            for exit in exits.reversed() { rest.removeSubrange(exit.range) }
            try ThreadgroupClearAssertions.expectClearsEveryArray(kernel, rest)
        }

        /// The certified proxy tile's non-list branch zeroes its partials after its
        /// last barrier, with the thread-to-column mapping that read them, and returns.
        /// The list path zeroes `buf` after the tile loop's closing barrier and each
        /// `tgTau` entry as its one reader takes it.
        @Test func certifiedProxyTileZeroesOnEachPath() throws {
            let body = ThreadgroupClearAssertions.withoutComments(
                Inkling2CertifiedHead.proxyTileSource)
            let open = try #require(body.range(of: "if constexpr (!LIST) {"))
            let exit = try #require(body[open.upperBound...].firstMatch(of: /\}\s*return;\s*\}/))
            let branch = String(body[open.lowerBound ..< exit.range.upperBound])
            try ThreadgroupClearAssertions.expectZeroesEveryArray("proxy tile, not a list", branch)
            let loop = "for (int lc = int(tid); lc < %@; lc += int(threads_per_threadgroup.x)) {"
            let read = try #require(
                branch.range(of: loop.replacingOccurrences(of: "%@", with: "mRem")))
            let zero = try #require(
                branch.range(of: loop.replacingOccurrences(of: "%@", with: "RB * 8")))
            #expect(read.upperBound <= zero.lowerBound)
            #expect(
                branch[read.lowerBound...].firstMatch(of: ThreadgroupClearAssertions.barrierOrClear)
                    == nil)
            var rest = body
            rest.removeSubrange(open.lowerBound ..< exit.range.upperBound)
            try ThreadgroupClearAssertions.expectZeroesEveryArray("proxy tile, list", rest)
            #expect(
                rest.contains(
                    /threadgroup_barrier\(mem_flags::mem_threadgroup\);\s*\}\s*threadgroup_zero_exit\(tid, threads_per_threadgroup\.x, buf\);/
                ))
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
            let zeroing = try Self.elementZeroing(declared)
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
        /// last use, after a barrier, with the arrays: `threadgroup_clear`, or
        /// `threadgroup_zero_exit` at a kernel's exit.
        @Test(arguments: [
            ("plan", Inkling2Kernels.planSource, "ink2_items"),
            ("MoE prefill fast plan", Inkling2MoEPrefill.planFastSource, "ntiles"),
            (
                "certified router", Inkling2ExactFP32.routerCertNaxSource(diag: false),
                "tg_totalExp"
            ),
            (
                "certified router, diagnostics",
                Inkling2ExactFP32.routerCertNaxSource(diag: true), "tg_totalExp"
            ),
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
            let next = after.trimmingCharacters(in: .whitespacesAndNewlines)
            #expect(
                next.hasPrefix("threadgroup_clear(") || next.hasPrefix("threadgroup_zero_exit("),
                "\(kernel)")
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

        /// Stage 2 declares `finTau` in each branch of its tile-count split. Each
        /// branch ends the kernel with one clear of its own arrays and the shared ones.
        @Test func certifiedStage2ClearsInEachBranch() throws {
            let source = Inkling2CertifiedHead.stage2FusedSource
            let one = try Self.block(in: source, after: "if (tiles == 1u) {")
            let many = try Self.block(in: source, after: "else {", from: one.range.upperBound)
            let between = source[one.range.upperBound ..< many.range.lowerBound]
            #expect(between.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            #expect(
                source[many.range.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
                    .isEmpty)
            var head = source
            head.removeSubrange(one.range.lowerBound ..< many.range.upperBound)
            #expect(
                Set(ThreadgroupClearAssertions.declaredArrays(head))
                    == ["buf", "tgTau", "tgRows", "tgHi1"])
            try ThreadgroupClearAssertions.expectClearsEveryArray(
                "stage 2, one tile", head + one.inside)
            try ThreadgroupClearAssertions.expectClearsEveryArray(
                "stage 2, tiles", head + many.inside)
        }

        /// The certified NAX prep decides whether to seed from `xMeta`, which thread 0
        /// writes to device memory, so the barrier before that branch orders device
        /// memory too and every thread takes the same branch to the clear.
        @Test func certifiedNaxPrepOrdersTheSeedFlagBeforeItBranches() throws {
            let code = ThreadgroupClearAssertions.withoutComments(
                Inkling2CertifiedHead.prepH256SeedNaxSource)
            let branch = try #require(code.range(of: "bool doSeed=false;"))
            let before = code[..<branch.lowerBound]
            #expect(before.contains("xMeta[r*8u+4u]=isfinite(nt)?nt:INFINITY;"))
            #expect(code[branch.upperBound...].contains("isfinite(xMeta[r*8u+4u])"))
            #expect(
                before.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix(
                    "threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);"))
        }

        /// The braced block that starts with `opening`, searched from `start`: its range,
        /// from `opening` to the matching `}`, and the text inside it.
        static func block(
            in body: String, after opening: String, from start: String.Index? = nil
        ) throws -> (range: Range<String.Index>, inside: String) {
            let open = try #require(
                body.range(of: opening, range: (start ?? body.startIndex) ..< body.endIndex))
            var depth = 1
            var index = open.upperBound
            while depth > 0, index < body.endIndex {
                if body[index] == "{" { depth += 1 } else if body[index] == "}" { depth -= 1 }
                index = body.index(after: index)
            }
            try #require(depth == 0)
            return (
                open.lowerBound ..< index,
                String(body[open.upperBound ..< body.index(before: index)])
            )
        }

        /// The 8-simdgroup paged kernels with every variant that changes their
        /// source: the row-limited dead-tile exit, and the fused prep's merge step
        /// (`bits` 64) with its direct prefix, sliding and short-prefix forms.
        static let pagedSplitPhaseSources: [(String, String)] = {
            let metal = Inkling2PagedAttentionMetal.self
            var sources = [
                ("split 8", metal.split8Body),
                ("fused 8", metal.fused8Body.replacingOccurrences(of: "DEAD_TILE", with: "")),
                (
                    "fused 8 row-limited",
                    metal.fused8Body.replacingOccurrences(of: "DEAD_TILE", with: metal.deadTile)
                ),
                ("sequential 8", metal.sequential8Body),
            ]
            for bits in [0, 64] {
                sources.append(("fused prep bits \(bits)", metal.fusedPrepBodyCS(bits: bits)))
                for length in 2 ... 4 {
                    sources += [
                        (
                            "fused prep bits \(bits) prefix \(length)",
                            metal.fusedPrepBodyCS(bits: bits, directPrefixLength: length)
                        ),
                        (
                            "fused prep bits \(bits) sliding \(length)",
                            metal.fusedPrepBodyCS(
                                bits: bits, directPrefixLength: length, directSliding: true)
                        ),
                        (
                            "fused prep bits \(bits) short prefix \(length)",
                            metal.fusedPrepBodyCS(
                                bits: bits, directPrefixLength: length, shortPrefix: true)
                        ),
                    ]
                }
            }
            return sources
        }()

        /// The 8-simdgroup paged kernels keep exact threadgroup byte models
        /// (`split8ThreadgroupBytes`, `sequential8ThreadgroupBytes`,
        /// `fused8PrepThreadgroupBytes`). Each zeroes every array it declares, element
        /// by element and over its whole declared length, once, between the last two
        /// barriers, where the kernel ends. The only return is the whole threadgroup's,
        /// before it declares any array.
        @Test(arguments: pagedSplitPhaseSources)
        func pagedSplitPhaseKernelZeroesEveryArrayAtItsEnd(kernel: String, body: String) throws {
            let code = ThreadgroupClearAssertions.withoutComments(body)
            let declared = ThreadgroupClearAssertions.declaredArrays(code)
            #expect(!declared.isEmpty, "\(kernel)")
            // Only the fused prep's query and key tiles are `alignas(16)`.
            let aligned = code.matches(of: /alignas\(16\)[ \t]+threadgroup[ \t]+\w+[ \t]+(\w+)/)
                .map { String($0.1) }
            #expect(
                aligned == (kernel.hasPrefix("fused prep") ? ["tg_q", "tg_kn"] : []), "\(kernel)")
            let barriers = code.ranges(of: Self.barrier)
            try #require(barriers.count >= 2, "\(kernel)")
            let open = barriers[barriers.count - 2]
            let close = barriers[barriers.count - 1]
            #expect(
                code[close.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                "\(kernel): code after the zeroing")
            let statements = code[open.upperBound ..< close.lowerBound].split(separator: ";")
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            #expect(statements.count == declared.count, "\(kernel)")
            for name in declared {
                let declarationPattern = try Regex(
                    "threadgroup[ \\t]+[\\w:<>, ]+?[ \\t]+\(name)[ \\t]*\\[([^\\]]+)\\]")
                let declaration = try #require(
                    code.firstMatch(of: declarationPattern), "\(kernel): \(name)")
                let length = try #require(declaration.output[1].substring)
                #expect(
                    statements.contains("threadgroup_zero_span(\(name), \(length), tid, 256)"),
                    "\(kernel): \(name) is not zeroed over its length")
                let laterMentions = code.matches(of: try Regex("\\b\(name)\\b"))
                    .filter { $0.range.lowerBound >= open.upperBound }
                #expect(laterMentions.count == 1, "\(kernel): \(name) is used after it is zeroed")
            }
            let firstDeclaration = try #require(
                code.firstMatch(of: /threadgroup[ \t]+[\w:<>, ]+?[ \t]+\w+[ \t]*\[/))
            let exits = code.matches(of: /\breturn\b/)
            for exit in exits {
                #expect(
                    exit.range.lowerBound < firstDeclaration.range.lowerBound,
                    "\(kernel): a return after the arrays are declared")
            }
            if !exits.isEmpty {
                #expect(
                    body.contains(
                        "The whole threadgroup returns here, before it uses threadgroup memory."),
                    "\(kernel)")
            }
        }

        /// The layer kernels (gate tails, post-MLP) and the coded-bank products that
        /// follow the plain rule: one clear after the last use, no late return.
        static let layerSources: [(String, String)] =
            [
                ("gate tail partial, rows", Inkling2Kernels.gateTailPartialMultiSource),
                ("post MLP", Inkling2Kernels.postMLPSource),
                ("post MLP sliding", Inkling2Kernels.postMLPSlidingSource),
                ("bytes rows histogram", Inkling2BytesRows.histSource),
                ("bytes segmented product", Inkling2BytesRows.segmentedSource),
                ("bytes SLC touch, ranked experts", Inkling2BytesRows.slcTouchExpertsRankedSource),
                ("bytes output gate product", Inkling2BytesRows.outputGateSegmentedSource),
                ("bytes o-proj post-attention conv", Inkling2BytesRows.oProjPostAttnConvSource),
                ("bytes o-proj pre-add", Inkling2BytesRows.makeOProjPreSource(wave4: false)),
                ("bytes o-proj pre-add, 4 rows", Inkling2BytesRows.makeOProjPreSource(wave4: true)),
                ("bytes transformed GEMV", Inkling2BytesRows.transformedGemvSource),
            ]
            // The gate tail flat kernels, with and without the index rewrite and the
            // early tail loads.
            + [false, true].flatMap { indexed in
                [false, true].map { loadsFirst in
                    (
                        "gate tail flat indexed \(indexed) loads first \(loadsFirst)",
                        Inkling2Kernels.gateIndices(
                            Inkling2Kernels.gateTailFlatSource(
                                Inkling2Kernels.gateTailFlatBaseSource, loadsFirst: loadsFirst),
                            indexed: indexed)
                    )
                }
            }
            + [false, true].map { indexed in
                (
                    "gate tail flat hoisted indexed \(indexed)",
                    Inkling2Kernels.gateIndices(
                        Inkling2Kernels.gateTailFlatHoistBaseSource, indexed: indexed)
                )
            }
            + [false, true].map { anFirst in
                (
                    "post MLP capture 1D, state first \(anFirst)",
                    Inkling2Kernels.capture1DSource(
                        Inkling2Kernels.postMLPCapture1DBaseSource, anFirst: anFirst)
                )
            }
            // The scale reduce: plain, with projection pairs, or pairs only; hoisted
            // loads, or (not hoisted) the norm weights read with the values.
            + [(false, false), (true, false), (true, true)].flatMap { pairs, pairsOnly in
                [(false, false), (false, true), (true, false)].map { hoist, nwFirst in
                    (
                        "gate tail scale reduce pairs \(pairs) only \(pairsOnly) hoist \(hoist)"
                            + " norms first \(nwFirst)",
                        Inkling2Kernels.gateTailScaleReduceSource(
                            projectionPairs: pairs, pairsOnly: pairsOnly, hoist: hoist,
                            nwFirst: nwFirst)
                    )
                }
            }

        /// The fused MLP router kernels: only the last threadgroup to arrive builds
        /// the plan, and every threadgroup reaches the one clear at the end. The
        /// hoisted variants read the live rows after zeroing the expert masks, so
        /// their dead-row exit clears every array before it returns.
        @Test(arguments: [
            (
                "mix conv norm router",
                Inkling2Kernels.mixNormRouterSource(
                    convolved: true, hoist: false, deferLiveRows: false),
                false
            ),
            (
                "mix given norm router",
                Inkling2Kernels.mixNormRouterSource(
                    convolved: false, hoist: false, deferLiveRows: false),
                false
            ),
            (
                "mix given norm router, hoisted",
                Inkling2Kernels.mixNormRouterSource(
                    convolved: false, hoist: true, deferLiveRows: false),
                false
            ),
            (
                "mix given norm router, hoisted, deferred live rows",
                Inkling2Kernels.mixNormRouterSource(
                    convolved: false, hoist: true, deferLiveRows: true),
                true
            ),
            ("gate tail scale router", Inkling2Kernels.gateTailScaleRouterSource, false),
            (
                "gate tail scale router, hoisted", Inkling2Kernels.gateTailScaleRouterHoistSource,
                true
            ),
            (
                "gate tail scale router, hoisted v2",
                Inkling2Kernels.gateTailScaleRouterHoistV2Source, true
            ),
        ])
        func fusedMlpRouterClearsOnEveryExit(kernel: String, body: String, deadRowExit: Bool) throws
        {
            let declared = ThreadgroupClearAssertions.declaredArrays(body)
            let exits = body.matches(of: /if \(r >= lr\) \{[^}]*\}/)
            #expect(exits.count == (deadRowExit ? 1 : 0), "\(kernel)")
            for exit in exits {
                let branch = ThreadgroupClearAssertions.withoutComments(String(exit.output))
                let clear = try #require(branch.firstMatch(of: /threadgroup_clear\(([^;]*)\);/))
                let named = clear.1.split(separator: ",").dropFirst(2).map {
                    $0.trimmingCharacters(in: .whitespacesAndNewlines)
                }
                #expect(Set(named) == Set(declared), "\(kernel)")
                let leave = try #require(branch.range(of: "return;"))
                #expect(clear.range.upperBound <= leave.lowerBound, "\(kernel)")
            }
            var rest = body
            for exit in exits.reversed() { rest.removeSubrange(exit.range) }
            #expect(rest.contains("if (last) {"), "\(kernel)")
            try ThreadgroupClearAssertions.expectClearsEveryArray(kernel, rest)
        }

        /// The 2-D capture post-MLP kernel's combine lambda returns a value; that is
        /// not an exit of the kernel.
        @Test func postMLPCapture2DClearsEveryArray() throws {
            let body = Inkling2Kernels.postMLPCapture2DSource
            let lambdaReturn = "return static_cast<T>(sum);"
            #expect(body.ranges(of: lambdaReturn).count == 1)
            try ThreadgroupClearAssertions.expectClearsEveryArray(
                "post MLP capture 2D",
                body.replacingOccurrences(of: lambdaReturn, with: "static_cast<T>(sum);"))
        }

        /// The paired-row tail of the bytes pre-add product finishes inside its own
        /// `if constexpr` branch, so it clears the array before it returns.
        @Test(arguments: [3, 4])
        func bytesSegmentedPreClearsOnEachPath(rows: Int) throws {
            try ThreadgroupClearAssertions.expectClearsEveryArray(
                "bytes segmented pre-add, \(rows) rows",
                Inkling2BytesRows.makeSegmentedPreSource(rows: rows, tail: false))
            let body = Inkling2BytesRows.makeSegmentedPreSource(rows: rows, tail: true)
            let tail = try #require(
                body.firstMatch(
                    of:
                        /if constexpr \(PAIRED_X && SEG_COMPACT == 2[\s\S]*?threadgroup_clear\(([^;]*)\);\s*return;\s*\}/
                ))
            #expect(tail.1.contains("buf"))
            var rest = body
            rest.removeSubrange(tail.range)
            try ThreadgroupClearAssertions.expectClearsEveryArray(
                "bytes segmented pre-add tail, \(rows) rows", rest)
        }

        /// The bytes transformed GEMV stages its inputs only on staged threadgroups,
        /// so only those clear the staging array.
        @Test func bytesTransformedGemvClearsOnlyStagedInputs() throws {
            let body = Inkling2BytesRows.transformedGemvSource
            let staged = try #require(
                body.range(of: "if constexpr (STAGE && (XMODE == 1 || XMODE == 2)) {"))
            let clear = try #require(body.range(of: "threadgroup_clear(uint(tid), uint(TG), xs4);"))
            #expect(staged.upperBound <= clear.lowerBound)
        }

        static let fusedRouterSources: [(String, String, [String], Int)] = [
            (
                "fused router", Inkling2Kernels.routerFusedSource,
                [
                    "ink2_w", "ink2_x", "ink2_arrival", "ink2_sel", "ink2_score", "ink2_pick",
                    "ink2_top",
                ],
                0
            ),
            (
                "fused router, several rows", Inkling2Kernels.routerFusedMultiSource,
                [
                    "ink2_w", "ink2_mma_buf", "ink2_arrival", "ink2_pidx", "ink2_mlo", "ink2_mhi",
                    "ink2_sgp", "ink2_sgi", "ink2_pick",
                ],
                2
            ),
        ]

        /// The fused routers keep the exact byte models `routerFusedOneRowThreadgroupBytes` and
        /// `routerFusedMultiRowThreadgroupBytes`, so their arrays stay unaligned and are zeroed
        /// element by element after one barrier, with nothing after. In the multi-row router,
        /// a threadgroup that is not the last to arrive zeroes them and returns; every other
        /// threadgroup zeroes them at the end.
        @Test(arguments: fusedRouterSources)
        func fusedRouterZeroesEveryArrayBeforeEachExit(
            kernel: String, body: String, arrays: [String], exits: Int
        ) throws {
            let code = ThreadgroupClearAssertions.withoutComments(body)
            #expect(ThreadgroupClearAssertions.declaredArrays(code) == arrays, "\(kernel)")
            #expect(!code.contains("alignas"), "\(kernel)")
            #expect(!code.contains("threadgroup_clear("), "\(kernel)")
            let zeroing = try Self.elementZeroing(arrays, closingBarrier: false)
            let blocks = code.matches(of: zeroing)
            try #require(blocks.count == exits + 1, "\(kernel)")
            #expect(code.matches(of: /\breturn\b/).count == exits, "\(kernel)")
            for block in blocks.dropLast() {
                // Only a threadgroup that is not the last to arrive leaves early, after the zeroing.
                #expect(
                    code[..<block.range.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
                        .hasSuffix("if (ink2_arrival[0] != uint(G - 1)) {"), "\(kernel)")
                #expect(
                    code[block.range.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
                        .hasPrefix("return;"), "\(kernel)")
            }
            let last = try #require(blocks.last)
            #expect(
                code[last.range.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
                    .isEmpty, "\(kernel)")
        }

        static let downPostSources: [(String, String?)] = [
            ("fused down post-MLP", Inkling2Kernels.downPostSc5Source(direct: false, tail: false)),
            (
                "fused down post-MLP, direct",
                Inkling2Kernels.downPostSc5Source(direct: true, tail: false)
            ),
            (
                "fused down post-MLP, direct, indexed tail",
                Inkling2Kernels.downPostSc5Source(direct: true, tail: true)
            ),
            ("fused MXFP8 down post-MLP", Inkling2Kernels.fusedDownPostMxSc3Source),
        ]

        /// The fused down + post-MLP kernels run the post-MLP in a lambda: a thread with no
        /// element returns from the lambda, and every thread then clears the arrays.
        @Test(arguments: downPostSources)
        func fusedDownPostClearsAfterItsPostMLP(kernel: String, body: String?) throws {
            let code = ThreadgroupClearAssertions.withoutComments(try #require(body, "\(kernel)"))
            let open = try #require(code.range(of: "auto ink2_post_mlp = [&]() {"), "\(kernel)")
            let call = try #require(code.firstMatch(of: /\};\s*ink2_post_mlp\(\);/), "\(kernel)")
            #expect(
                !code[open.upperBound ..< call.range.lowerBound].contains("threadgroup_barrier"),
                "\(kernel)")
            for exit in code.matches(of: /\breturn\b/) {
                #expect(
                    exit.range.lowerBound >= open.upperBound
                        && exit.range.upperBound <= call.range.lowerBound,
                    "\(kernel): a return outside the post-MLP lambda")
            }
            #expect(
                code[call.range.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
                    == "threadgroup_clear_exit(gtid, threads_per_threadgroup.x, ysh, rk_order, wl_ord);",
                "\(kernel)")
            try ThreadgroupClearAssertions.expectClearsEveryArray(
                kernel, code.replacing(/\breturn;/, with: ""))
        }

        /// The post-MLP combine kernels. Their closures' `return`s are not the
        /// kernel's, so they are removed before the checks.
        static let combinePostMLPSources: [(String, String)] = {
            var sources: [(String, String)] = []
            for packedSSM in [false, true] {
                for prefetch in [false, true] {
                    sources.append(
                        (
                            "MoE prefill combine post-MLP packed \(packedSSM) prefetch \(prefetch)",
                            Inkling2MoEPrefill.combinePostMLPSource(
                                packedSSM: packedSSM, prefetch: prefetch
                            )
                            .replacing(/\breturn vec<T, 4>\([^;]*\);/, with: "")
                        ))
                }
                for res16 in [false, true] {
                    sources.append(
                        (
                            "MoE prefill combine post-MLP u4 packed \(packedSSM) res16 \(res16)",
                            Inkling2MoEPrefill.combinePostMLPU4Source(
                                packedSSM: packedSSM, res16: res16)
                        ))
                }
            }
            return sources
        }()

        /// The stage-fusion, residual-mix and gate-input prefill kernels, with
        /// every variant whose source differs.
        static let prefillFusionSources: [(String, String)] = {
            var sources: [(String, String)] = [
                ("stage RMS norm cast", Inkling2StageFusion.rmsNormCastSource),
                ("stage RMS norm cast, three gates", Inkling2StageFusion.rmsNormCast3Source),
                ("stage message gate staged", Inkling2StageFusion.messageGateStagedSource),
                (
                    "stage message gate staged, three gates",
                    Inkling2StageFusion.messageGateStaged3Source
                ),
                ("loop message preparation", Inkling2ResidualMix.prepareLoopMessagesSource),
                ("gate input, three gates", Inkling2GateInput.threeGateSource),
                ("gate input factored", Inkling2GateInput.factored1Source),
                ("gate input factored, three gates", Inkling2GateInput.factored3Source),
            ]
            for threeGates in [false, true] {
                for reindex in [false, true] {
                    sources.append(
                        (
                            "stage message gate factored three gates \(threeGates) reindex \(reindex)",
                            Inkling2StageFusion.makeFactoredStagedBody(
                                threeGates: threeGates, reindex: reindex)
                        ))
                }
            }
            for states in 1 ... 5 {
                for res16 in [false, true] {
                    sources.append(
                        (
                            "post-attention MLP norm \(states) states res16 \(res16)",
                            Inkling2ResidualMix.postAttnMlpNormSource(states: states, res16: res16)
                        ))
                    sources.append(
                        (
                            "post-attention MLP gate \(states) states res16 \(res16)",
                            Inkling2ResidualMix.postAttnMlpGateSource(states: states, res16: res16)
                        ))
                }
                sources.append(
                    (
                        "attention mix, three gates, \(states) states",
                        Inkling2ResidualMix.attnMixGate3Source(states: states)
                    ))
                sources.append(
                    (
                        "attention mix, shared gate, \(states) states",
                        Inkling2ResidualMix.attnMixGate3SharedSource(states: states)
                    ))
            }
            return sources
        }()

        /// The norm-cast mix covers every state count and every output count.
        @Test(arguments: 1 ... Inkling2ResidualMix.maximumStates)
        func normCastClearsEveryArrayAfterItsLastUse(states: Int) throws {
            for outputs in 1 ... Inkling2ResidualMix.maximumQueries {
                try ThreadgroupClearAssertions.expectClearsEveryArray(
                    "norm cast \(states) states \(outputs) outputs",
                    Inkling2ResidualMix.normCastSource(states: states, outputs: outputs))
            }
        }

        static let guardedColumnSources: [(String, String, String)] =
            combinePostMLPSources.map { ($0.0, $0.1, "if (n < N) {") }
            + [
                (
                    "stage message gate staged", Inkling2StageFusion.messageGateStagedSource,
                    "if (gn<C) {"
                )
            ]
            + [false, true].flatMap { threeGates in
                [false, true].map { reindex in
                    (
                        "stage message gate factored three gates \(threeGates) reindex \(reindex)",
                        Inkling2StageFusion.makeFactoredStagedBody(
                            threeGates: threeGates, reindex: reindex),
                        "if (gn0<C) {"
                    )
                }
            }

        /// Threads past the last column skip the columns instead of returning, so
        /// no `return` follows the guard and the clear is the kernel's last
        /// statement: every thread of the threadgroup reaches it.
        @Test(arguments: guardedColumnSources)
        func guardedColumnsStillReachTheClear(kernel: String, body: String, guardLine: String)
            throws
        {
            let code = ThreadgroupClearAssertions.withoutComments(body)
            let branch = try #require(code.range(of: guardLine), "\(kernel)")
            #expect(code[branch.upperBound...].firstMatch(of: /\breturn\b/) == nil, "\(kernel)")
            let clear = try #require(
                code.ranges(of: /threadgroup_clear(?:_exit)?\(/).last, "\(kernel)")
            #expect(branch.upperBound <= clear.lowerBound, "\(kernel)")
            let tail = code[clear.lowerBound...].trimmingCharacters(in: .whitespacesAndNewlines)
            #expect(tail.hasSuffix(");") && tail.filter { $0 == ";" }.count == 1, "\(kernel)")
        }

        /// The message-gate norm sizes `sy` by comparing its arrays' exact byte sum
        /// with `messageGateNormSyTgLimit`, so they stay unaligned and are zeroed
        /// element by element, between two barriers, at the end of the kernel. Its
        /// only return is the whole threadgroup's, before the arrays are declared.
        @Test func stageMessageGateNormZeroesItsUnalignedArrays() throws {
            let body = Inkling2StageFusion.messageGateNormSource
            let code = ThreadgroupClearAssertions.withoutComments(body)
            #expect(ThreadgroupClearAssertions.declaredArrays(code) == ["sg", "sh", "sy"])
            #expect(!code.contains("alignas"))
            #expect(!code.contains("threadgroup_clear("))
            let zeroing = try #require(
                code.firstMatch(
                    of:
                        /threadgroup_barrier\(mem_flags::mem_threadgroup\);\s*threadgroup_zero_span\(&sg\[0\]\[0\], uint\(BM\*K\),[^;]*\);\s*threadgroup_zero_span\(&sh\[0\]\[0\], uint\(BM\*32\),[^;]*\);\s*threadgroup_zero_span\(sy, uint\(SY_TG\?\(BM\*SIMDS\*32\):1\),[^;]*\);\s*threadgroup_barrier\(mem_flags::mem_threadgroup\);/
                ))
            #expect(
                code[zeroing.range.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
                    .isEmpty)
            let first = try #require(code.firstMatch(of: /\b(sg|sh|sy)\b/))
            let exits = code.matches(of: /\breturn\b/)
            #expect(exits.count == 1)
            for exit in exits {
                #expect(exit.range.upperBound <= first.range.lowerBound)
            }
            #expect(body.contains("The whole threadgroup returns here"))
        }

        @Test func kernelHeadersCarryTheScratchHelpers() {
            for header in [
                Inkling2Kernels.header, Inkling2Kernels.rowHeader,
                Inkling2Kernels.expertsGemvHeader, Inkling2BytesRows.header,
                Inkling2PagedAttentionMetal.header, Inkling2CertifiedHead.certifiedHeader,
            ] {
                #expect(header.contains(ThreadgroupScratch.metalSource))
            }
            for header in [
                Inkling2Kernels.header, Inkling2Kernels.expertsGemvHeader,
                Inkling2CertifiedHead.certifiedHeader,
            ] {
                #expect(header.contains(Inkling2Scratch.metalSource))
            }
        }

        static let barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);"

        /// A barrier, then one `threadgroup_zero_span` naming each of `arrays` in order,
        /// then a barrier unless the zeroing ends the kernel's path.
        static func elementZeroing(_ arrays: [String], closingBarrier: Bool = true) throws
            -> Regex<AnyRegexOutput>
        {
            let barrier = #"threadgroup_barrier\(mem_flags::mem_threadgroup\);"#
            return try Regex(
                barrier
                    + arrays.map { #"\s*threadgroup_zero_span\([^;]*\b"# + $0 + #"\b[^;]*\);"# }
                    .joined() + (closingBarrier ? #"\s*"# + barrier : ""))
        }
    }
}
