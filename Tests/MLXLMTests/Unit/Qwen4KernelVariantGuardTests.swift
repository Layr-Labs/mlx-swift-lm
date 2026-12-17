import Foundation
import Testing

extension UnitTests {
    /// MLX keys a custom Metal kernel's compiled library by its name, its template
    /// arguments and its source (`KernelKeyScan` has the details). Each new value
    /// of a number in any of those compiles a new Metal library, on the request
    /// that first meets it, once per process (and again after a restart with a cold
    /// system shader cache). A per-request quantity there (a window length, a token
    /// position, a capacity) is a recompile on the serving path: DECODE's stage-B
    /// score kernel took its width as a template, and the QSA prework kernels
    /// (`Qwen4ExpIndexQueryKernel`, `Qwen4ExpQSAQKKernel`) took the window length.
    ///
    /// This guard reads the Qwen4 A3B path's kernel sources: every Qwen4Exp file,
    /// the CBv2 paged kernels and the shared kernels the path calls. Every
    /// template argument, and every value written into a kernel's name or source,
    /// must either not read a per-call quantity (literals, dtypes, statics, model
    /// configuration) or be listed in `boundedKernelVariants`:
    /// - `.perModel`: it reads a shape or a per-call-sounding name, but has one
    ///   value per checkpoint (head counts, widths, the HC low rank);
    /// - `.bounded`: it varies per call within a stated bound, with the owner and
    ///   the source text the bound relies on.
    ///
    /// It reads text, not types (see `KernelKeyScan`), so it cannot see a value
    /// passed in through another function's parameter under an innocent name. No
    /// model is built; it runs without a GPU.
    @Suite("Qwen4 kernel variants: no per-request value keys a Metal kernel compile")
    struct Qwen4KernelVariantGuardTests {
        /// The package root: the first directory above this file with `Package.swift`.
        static var root: URL {
            var url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            while !FileManager.default.fileExists(
                atPath: url.appendingPathComponent("Package.swift").path)
            {
                url.deleteLastPathComponent()
            }
            return url
        }

        /// Kernels outside the Qwen4Exp and CBv2 paged files that the A3B path runs.
        static let sharedKernelFiles = [
            "Libraries/MLXLLM/Models/GatedDeltaConvolution.swift",
            "Libraries/MLXLLM/Models/Qwen35BatchDecodeProjection.swift",
            "Libraries/MLXLMCommon/AffineQuantizedVectors.swift",
            "Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2ParallelArgMax.swift",
            "Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2TopKFirstDraw.swift",
            "Libraries/MLXLMCommon/ContinuousBatchingV2/CBv2TopTwo.swift",
            "Libraries/MLXLMCommon/ExactGeGLU.swift",
            "Libraries/MLXLMCommon/GatedDelta.swift",
            "Libraries/MLXLMCommon/MoERouterTopK.swift",
            "Libraries/MLXLMCommon/RMSNormMeanForm.swift",
            "Libraries/MLXLMCommon/ResidualRMSNorm.swift",
            "Libraries/MLXLMCommon/RoPEForm.swift",
            "Libraries/MLXLMCommon/SoftmaxForm.swift",
            "Libraries/MLXLMCommon/SwitchLayers.swift",
        ]

        /// Kernel sources a scanned kernel names from outside the scanned files.
        static let sourceProviderFiles = [
            "Libraries/MLXLMCommon/Models/MiMo/MiMoV26NAXMetalSources.swift"
        ]

        /// The scanned files: those that build or launch a kernel, and the rest of
        /// the scope as providers of the strings they name.
        static func scope() throws -> (files: [String], providers: [String]) {
            let libraries = root.appendingPathComponent("Libraries")
            let shared = Set(sharedKernelFiles)
            var files: [String] = []
            var providers = sourceProviderFiles
            let enumerator = try #require(
                FileManager.default.enumerator(at: libraries, includingPropertiesForKeys: nil))
            for case let url as URL in enumerator where url.pathExtension == "swift" {
                let path = url.standardizedFileURL.path
                let relative = String(path.dropFirst(root.standardizedFileURL.path.count + 1))
                guard
                    url.lastPathComponent.hasPrefix("Qwen4Exp")
                        || relative.contains("/ContinuousBatchingV2/Paged/")
                        || shared.contains(relative)
                else { continue }
                let text = try String(contentsOf: url, encoding: .utf8)
                if text.contains("metalKernel(") || text.contains("KernelTemplateArg") {
                    files.append(relative)
                } else {
                    providers.append(relative)
                }
            }
            return (files.sorted(), providers.sorted())
        }

        // MARK: - The table

        enum Verdict {
            /// One value per checkpoint (or per process), though it reads a shape
            /// or a per-call-sounding name: why.
            case perModel(String)
            /// Varies per call within `variants`: why, who owns it, and text the
            /// bound relies on (`file name`, `text`), each of which must still be there.
            case bounded(variants: String, String, owner: String, relies: [(String, String)])
        }

        struct Entry {
            /// The file's name.
            let file: String
            /// Template arguments as `NAME` (any value) or `NAME = value` (as
            /// written, whitespace collapsed); interpolations as `\(value)`.
            let keys: [String]
            let verdict: Verdict

            init(_ file: String, _ keys: [String], _ verdict: Verdict) {
                self.file = file
                self.keys = keys
                self.verdict = verdict
            }

            func matches(_ site: KernelKeyScan.Site) -> Bool {
                guard site.fileName == file else { return false }
                switch site.kind {
                case .template:
                    return keys.contains(site.name)
                        || keys.contains("\(site.name) = \(site.expression)")
                case .interpolation:
                    return keys.contains("\\(\(site.expression))")
                }
            }
        }

        static let bindingClasses: (String, String) = (
            "PagedSegmentDispatchPlan.swift", "static let bindingClasses = [1, 4, 8, 17]"
        )
        static let partitionLadder: (String, String) = (
            "PagedAttentionKernel.swift", "public static let partitionTokenLadder = [64, 128, 256]"
        )
        static let valuePartitions: (String, String) = (
            "Qwen4ExpParallelQSA.swift", "[1, 2, 4, 8, 16, 32].contains($0)"
        )
        static let sizeClasses: (String, String) = (
            "PagedKVSegments.swift", "return 1 << (Int.bitWidth - 1 - value.leadingZeroBitCount)"
        )

        /// Every keyed value that reads a per-call-looking quantity, judged. On
        /// integration 97ad2168 the A3B path's per-process total is about 150-200
        /// bounded variants (lanes/TESTAUDIT-KERNEL-VARIANTS.md).
        static let boundedKernelVariants: [Entry] = [
            // The sampler's top-k-first draw: its scan bitmap is one value per vocabulary.
            Entry(
                "CBv2TopKFirstDraw.swift", ["WORDS"],
                .perModel("the vocabulary's token-bitmap words (one value per checkpoint)")),
            // Top-two chunked argmax/second-max reduction: vocab and chunk count are fixed per checkpoint.
            Entry(
                "CBv2TopTwo.swift", ["C_", "V_"],
                .perModel("the vocabulary size and its chunk count (one value per checkpoint)")),
            // Qwen4 projections and norms.
            Entry(
                "Qwen4ExpAffineQMV.swift",
                [
                    "K_SIZE", "PACKS_PER_THREAD", "PACKS_PER_THREAD2", "PPT_S", "PPT_R",
                    "ROWS = rowsPerSimdgroup",
                ],
                .perModel(
                    "the projection's input width (the activation's last axis) and its packing")),
            Entry(
                "Qwen4ExpAffineQMV.swift", ["MAX_TOKENS = rows <= 2 ? 2 : (rows <= 4 ? 4 : 8)"],
                .bounded(
                    variants: "2, 4, 8", "the multi-token window bucket", owner: "DECODE",
                    relies: [])),
            Entry(
                "Qwen4ExpAffineQMV.swift", ["ROWS = rows"],
                .bounded(
                    variants: "1...16", "the MoE front's rows in expert order", owner: "BATCH",
                    relies: [("Qwen4ExpAffineQMV.swift", "rows >= 1, rows <= maxTokens")])),
            Entry(
                "Qwen4ExpNarrowQMV.swift", ["K_SIZE", "PACKS_PER_THREAD"],
                .perModel("the projection's input width and its packing")),
            Entry(
                "Qwen4ExpTileQMV.swift", ["K_SIZE", "PACKS_PER_THREAD"],
                .perModel("the projection's input width and its packing")),
            Entry(
                "Qwen4ExpTileQMV.swift", ["PARTIAL = rows % tc == 0 ? 0 : 1"],
                .bounded(
                    variants: "0, 1", "whether the rows fill the last tile", owner: "BATCH",
                    relies: [])),
            Entry(
                "Qwen4ExpRMSNormKernel.swift",
                [
                    "D = dimensions", "G = width / dimensions", "TG = threads", "HQ = queryHeads",
                    "HK = keyHeads",
                ],
                .perModel("the norm's width and group, and the query / key head counts")),
            Entry(
                "Qwen4ExpDecodeRouting.swift", ["R = rows"],
                .bounded(
                    variants: "1...16", "the call's tokens (decode and verify rows)",
                    owner: "DECODE",
                    relies: [("Qwen4ExpDecodeRouting.swift", "(1 ... 16).contains(x.dim(1))")])),
            Entry(
                "Qwen4ExpNAXGateUp.swift", [#"\(tileRows)"#, "BM = bm"],
                .bounded(
                    variants: "64, 128", "the tensor-unit tile rows (one kernel each)",
                    owner: "BATCH",
                    relies: [("Qwen4ExpNAXGateUp.swift", "makeKernel(tileRows: 128)")])),
            // GDN.
            Entry(
                "GatedDeltaConvolution.swift", ["C = channels"],
                .perModel("the conv's channels (the input's last axis)")),
            Entry(
                "GatedDeltaConvolution.swift", ["S = steps"],
                .bounded(
                    variants: "1...8", "the call's tokens", owner: "DECODE",
                    relies: [
                        ("GatedDeltaConvolution.swift", "inputs.dim(1) >= 1, inputs.dim(1) <= 8")
                    ]
                )),
            Entry(
                "Qwen4ExpGDNDecodeFusions.swift", ["HV = valueHeads", "C = channels"],
                .perModel("the GDN value heads and conv channels")),
            Entry(
                "Qwen4ExpGDNDecodeFusions.swift", ["S = steps"],
                .bounded(
                    variants: "1...16", "the call's tokens", owner: "DECODE",
                    relies: [("Qwen4ExpGDNDecodeFusions.swift", "(1 ... 16).contains(qkv.dim(1))")])
            ),
            Entry(
                "Qwen35BatchDecodeProjection.swift", ["V = perTile"],
                .bounded(
                    variants: "1...8", "vectors per tile (rows x columns over tiles of at most 8)",
                    owner: "base (Qwen tensor batching)",
                    relies: [
                        (
                            "Qwen35BatchDecodeProjection.swift",
                            "(1 ... 8).contains(layout.maximumVectors)"
                        )
                    ])),
            // Hyper-connections.
            Entry(
                "Qwen4ExpHCFused.swift",
                [
                    "K_SIZE = plan.rows", "K = width", #"\(rows)"#, #"\(rows + 4)"#,
                    #"\(rows / 4)"#,
                    #"\(rows / 8)"#,
                ],
                .perModel("the HC low rank (plan.rows / bank.rows) and width (hcCount x hidden)")),
            Entry(
                "Qwen4ExpHCFused.swift", ["SPLIT = split", "IRPT = irpt", "STAGED = staged"],
                .bounded(
                    variants: "2", "the K split: the model's for one token, 16 for several",
                    owner: "base (HC wide launch)",
                    relies: [("Qwen4ExpHCFused.swift", "tokens == 1 ? modelSplit : 16")])),
            Entry(
                "Qwen4ExpHCFused.swift",
                ["RPT = foldRows", "PFW = Qwen4ExpHCFold.prefetch(tokens: tokens)"],
                .bounded(
                    variants:
                        "RPT 2, 4, 8; PFW false, true (one token: 2 + true; several: 4 + false, "
                        + "or 8 + false with DARKBLOOM_QWEN4_HC_RPT8 from minTokens tokens)",
                    "the folded wide HC launch's down rows a threadgroup and weight prefetch per window "
                        + "width (DECODE's L1-S fold; 8 rows: Qwen4ExpHCFoldRPT8)",
                    owner: "DECODE",
                    relies: [
                        ("Qwen4ExpHCFold.swift", "tokens == 1 ? 2 : 4"),
                        (
                            "Qwen4ExpHCFold.swift",
                            "static func prefetch(tokens: Int) -> Bool { tokens == 1 }"
                        ),
                        ("Qwen4ExpHCFold.swift", "static let downRows = 8"),
                        (
                            "Qwen4ExpHCFused.swift",
                            "? Qwen4ExpHCFoldRPT8.downRows : Qwen4ExpHCFold.foldRows"
                        ),
                    ])),
            Entry(
                "Qwen4ExpHCFold.swift", [#"\(rows)"#, #"\(rows + 4)"#],
                .perModel("the HC low rank (the folded wide launch's quads and combined stride)")),
            Entry(
                "Qwen4ExpHCHybrid.swift", [#"\(rows)"#, #"\(rows + 4)"#, #"\(rows / 8)"#],
                .perModel("the HC low rank")),
            Entry(
                "Qwen4ExpHCPrefillNax.swift", ["R = rows"],
                .perModel("the up projection's input rows, the HC low rank (act's last axis)")),
            // PLE.
            Entry(
                "Qwen4ExpPLEShardGather.swift",
                [#"\(window)"#, #"\(window + 2)"#, #"\(condition)"#, #"\(select)"#],
                .bounded(
                    variants: "1...9",
                    "the shards a column spans, fixed by the checkpoint's layout",
                    owner: "base (resident PLE gather)",
                    relies: [("Qwen4ExpPLEShardGather.swift", "window >= 1 && window <= maxWindow")]
                )),
            // QSA.
            Entry(
                "Qwen4ExpParallelQSA.swift", ["DC = valueTile", "OPARTS = partitions"],
                .bounded(
                    variants: "1, 2, 4, 8, 16, 32 (default 32)",
                    "the value partitions (DARKBLOOM_QWEN4_QSA_PARALLEL_VALUE_PARTITIONS)",
                    owner: "DECODE", relies: [valuePartitions])),
            Entry(
                "Qwen4ExpBatchedSparseQSA.swift",
                ["DC = min(64, headDim / partitions)", "OPARTS = partitions"],
                .bounded(
                    variants: "1, 2, 4, 8, 16, 32 (default 32)", "the value partitions",
                    owner: "DECODE", relies: [valuePartitions])),
            Entry(
                "Qwen4ExpBatchedSparseSelect.swift", [#"\(bindings)"#, #"\(select)"#],
                .bounded(
                    variants: "1, 2, 4, 8", "the rows' binding class (stage B's score kernel)",
                    owner: "DECODE",
                    relies: [
                        (
                            "Qwen4ExpBatchedSparseSelect.swift",
                            "static let bindingClasses = [1, 2, 4, 8]"
                        )
                    ])),
            Entry(
                "Qwen4ExpWideSelect.swift", [#"\(bindings)"#],
                .bounded(
                    variants: "1, 2, 4, 8",
                    "the rows' binding class (the wide score kernel, opt-in)",
                    owner: "BATCH",
                    relies: [
                        (
                            "Qwen4ExpBatchedSparseSelect.swift",
                            "static let bindingClasses = [1, 2, 4, 8]"
                        )
                    ])),
            Entry(
                "Qwen4ExpQSAMetal.swift",
                [
                    "OPARTS = outputPartitions", "COMPACT_KV = compactLogicalKeyTokens != nil",
                    "STRIDED_KV = stridedKV",
                ],
                .bounded(
                    variants: "3 x 2 x 2", "output partitions 1, 2, 4; compact and strided K/V",
                    owner: "base (QSA; nearest DECODE)",
                    relies: [
                        ("Qwen4ExpQSAMetal.swift", "guard [1, 2, 4].contains(outputPartitions)")
                    ])),
            Entry(
                "Qwen4ExpQSAIndexerSteel.swift", ["BM = tile.blockM", "WM = tile.warpsM"],
                .bounded(
                    variants: "3", "the tile class for the query tokens: narrow, mid, prefill",
                    owner: "base (QSA indexer; nearest PREFILL)",
                    relies: [
                        ("Qwen4ExpQSAIndexerSteel.swift", "return (prefillBlockM, prefillWarpsM")
                    ])),
            Entry(
                "Qwen4ExpQSANax.swift", ["GQA = queries.dim(1) / keys.dim(1)"],
                .perModel("query heads per key head")),
            // Shared.
            Entry(
                "AffineQuantizedVectors.swift", ["K_SIZE"],
                .perModel("the projection's input width")),
            Entry(
                "AffineQuantizedVectors.swift",
                [
                    "NSG = chosen.simdgroups", "R = chosen.rowsPerSimdgroup",
                    "ALG = chosen.schedule.rawValue", "VT = chosen.vectorsPerTile",
                    "MAGIC = chosen.magicDecode",
                ],
                .bounded(
                    variants: "one layout per vector count up to 5, then tiles of 4",
                    "the layout for the call's vectors (the family table's, else the default)",
                    owner: "base (Qwen tensor batching)",
                    relies: [
                        (
                            "AffineQuantizedVectors.swift",
                            "let tile = vectors <= 5 ? max(1, vectors) : 4"
                        )
                    ])),
            Entry("ResidualRMSNorm.swift", ["D", "LOOPED"], .perModel("the norm's width")),
            Entry("MoERouterTopK.swift", ["E_"], .perModel("the expert count")),
            Entry("SwitchLayers.swift", ["K"], .perModel("the routed experts per token (top k)")),
            // CBv2 paged attention.
            Entry(
                "PagedAttentionKernel.swift", ["D", "GQA", "HPT", "NSG"],
                .perModel("head dim and query heads per KV head, and what they imply")),
            Entry(
                "PagedAttentionKernel.swift", ["PTOK = ptok", #"\(partitionTokens)"#],
                .bounded(
                    variants: "64, 128, 256", "the partition ladder",
                    owner: "base CBv2 paged (nearest BATCH)", relies: [partitionLadder])),
            Entry(
                "PagedOnePassAttention.swift", ["D", "GQA"],
                .perModel("head dim and query heads per KV head")),
            Entry(
                "PagedOnePassAttention.swift", ["PTOK = partitionTokens", #"\(partitionTokens)"#],
                .bounded(
                    variants: "64, 128, 256", "the partition ladder",
                    owner: "base CBv2 paged (nearest BATCH)", relies: [partitionLadder])),
            Entry(
                "PagedOnePassAttention.swift",
                [#"\(pointers)"#, #"\(bindings)"#, "SEGMENTS = bindings"],
                .bounded(
                    variants: "1, 4, 8, 17", "segment binding classes",
                    owner: "base CBv2 paged (nearest BATCH)", relies: [bindingClasses])),
            Entry(
                "PagedSegmentAttention.swift",
                ["D", "GQA", "HPT", "NSG", #"\(d)"#, #"\(gqa)"#, #"\(nsg)"#],
                .perModel("head dim and query heads per KV head, and what they imply")),
            Entry(
                "PagedSegmentAttention.swift", ["PTOK = ptok"],
                .bounded(
                    variants: "64, 128, 256", "the partition ladder (capped by the bindings)",
                    owner: "base CBv2 paged (nearest BATCH)", relies: [partitionLadder])),
            Entry(
                "PagedSegmentAttention.swift",
                [#"\(pointers)"#, #"\(bindings)"#, "SEGMENTS = bindingCount", #"\(bindingCount)"#],
                .bounded(
                    variants: "1, 4, 8, 17", "segment binding classes",
                    owner: "base CBv2 paged (nearest BATCH)", relies: [bindingClasses])),
            Entry(
                "PagedSegmentAttention.swift",
                ["COLS = count", "CPT = cpt", "GROUPS = groups", #"\(count)"#, #"\(cpt)"#],
                .bounded(
                    variants: "2...8", "the multi-query window's columns",
                    owner: "base CBv2 paged (nearest MTP)",
                    relies: [("PagedSegmentAttention.swift", "return (2 ... 8).contains(columns)")])
            ),
            Entry(
                "PagedQuantizedAttention.swift", ["D", "GQA", "HPT", "NSG", "R"],
                .perModel("head dim, query heads per KV head, the rotation block")),
            Entry(
                "PagedQuantizedAttention.swift", ["PTOK = workspace.partitionTokens"],
                .perModel("boundedPartitionTokens(PagedAttentionKernel.partitionTokens, pageSize:)")
            ),
            Entry(
                "PagedQuantizedAttention.swift",
                [#"\(pointers)"#, #"\(bindings)"#, "SEGMENTS = bucket.bindingClass"],
                .bounded(
                    variants: "1, 4, 8, 17", "segment binding classes",
                    owner: "base CBv2 paged (nearest BATCH)", relies: [bindingClasses])),
            Entry(
                "PagedRowsVectorSDPA.swift", ["D", "GQA", "HQ"],
                .perModel("head dim and query heads")),
            // CBv2 paged transfers and gathers.
            Entry(
                "PagedSegmentTransfers.swift", ["VBASE = segment.valueOffset"],
                .bounded(
                    variants: "<= 11 per kernel (A3B: 32 KB pages)",
                    "the segment's value offset, which its power-of-two size class sets. A "
                        + "candidate for a runtime scalar (TESTAUDIT kernel-variant audit, C3)",
                    owner: "base CBv2 paged (nearest BATCH)", relies: [sizeClasses])),
            Entry(
                "PagedAsymmetricTransfers.swift", ["VBASE = segment.valueOffset"],
                .bounded(
                    variants: "<= 11 per kernel", "the segment's size class (C3)",
                    owner: "base CBv2 paged (nearest BATCH)", relies: [sizeClasses])),
            Entry(
                "Qwen4LegacyGather.swift", [#"\(copies)"#, #"\(bindings)"#],
                .bounded(
                    variants: "1, 4, 8, 17", "parent fused gather segment binding classes",
                    owner: "base CBv2 paged (nearest BATCH)", relies: [bindingClasses])),
            Entry(
                "PagedSelectedGather.swift", [#"\(copies)"#, #"\(bindings)"#],
                .bounded(
                    variants: "1, 4, 8, 17", "segment binding classes",
                    owner: "base CBv2 paged (nearest BATCH)", relies: [bindingClasses])),
            Entry(
                "PagedCoveringRangeGather.swift", [#"\(copies)"#, #"\(bindings)"#],
                .bounded(
                    variants: "1, 4, 8, 17", "segment binding classes (DECODE's L3 dense read)",
                    owner: "DECODE", relies: [bindingClasses])),
            Entry(
                "PagedBoundRowsTransfer.swift", [#"\(copies)"#, #"\(bindings)"#],
                .bounded(
                    variants: "1, 4, 8, 17",
                    "segment binding classes (DECODE's A1 multirow write and gather; the slots "
                        + "input adds at most x2 per class, constant/device)",
                    owner: "DECODE", relies: [bindingClasses])),
            Entry(
                "PagedSelectedGather.swift", ["R = count"],
                .bounded(
                    variants: "1...6 windows of 2051 slots",
                    "the selected slots of a window of 1 to 6 columns",
                    owner: "base (QSA selected gather; nearest DECODE)",
                    relies: [("PagedLayerCache.swift", "(1 ... 6).contains(keys.dim(2))")])),
            Entry(
                "PagedSelectedGather.swift",
                [
                    "FIRST = segment.pages.lowerBound", "END = segment.pages.upperBound",
                    "VBASE = segment.valueOffset",
                ],
                .bounded(
                    variants: "one per pool segment",
                    "the segment's pages; only with the bound gather turned off (its kill switch)",
                    owner: "base CBv2 paged (nearest BATCH)",
                    relies: [("PagedSelectedGather.swift", "static func boundEnabled(")])),
            Entry(
                "PagedQuantizedSelectedGather.swift",
                [#"\(bindings)"#, #"\(pointers)"#, "N = bindingCount"],
                .bounded(
                    variants: "1, 4, 8, 17", "segment binding classes",
                    owner: "base CBv2 paged (nearest BATCH)", relies: [bindingClasses])),
        ]

        // MARK: - Messages

        /// What to do about `site`, which reads a per-call quantity and is not listed.
        static func message(_ site: KernelKeyScan.Site, reason: String) -> String {
            let value =
                site.kind == .template
                ? "template argument (\"\(site.name)\", \(site.expression))"
                : "value \\(\(site.expression)) written into a kernel's name or source"
            return "\(site.location): the \(value) \(reason): \(site.resolved). MLX keys a custom "
                + "kernel's compiled library by its template arguments, name and source, so each "
                + "distinct value compiles a new Metal library on the request that first meets it. "
                + "Read it at run time instead (an input's shape, such as x_shape[1], or a scalar "
                + "input), or bound it and list it in Qwen4KernelVariantGuardTests."
                + "boundedKernelVariants with its bound, owner and the text the bound relies on."
        }

        // MARK: - Tests

        static func scan() throws -> (sites: [KernelKeyScan.Site], unread: [String]) {
            let (files, providers) = try scope()
            return try KernelKeyScan.sites(root: root, files: files, providers: providers)
        }

        @Test func everyKeyedValueIsFixedOrListed() throws {
            let (sites, _) = try Self.scan()
            var problems: [String] = []
            for site in sites {
                guard let reason = KernelKeyScan.perCallReason(site),
                    !Self.boundedKernelVariants.contains(where: { $0.matches(site) })
                else { continue }
                problems.append(Self.message(site, reason: reason))
            }
            #expect(problems.isEmpty, Comment(rawValue: problems.joined(separator: "\n")))
        }

        /// Each listed key still names a per-call-looking value in its file, and
        /// the text each bound relies on is still there.
        @Test func everyListedValueIsLiveAndItsBoundHolds() throws {
            let (sites, _) = try Self.scan()
            let flagged = sites.filter { KernelKeyScan.perCallReason($0) != nil }
            let (files, providers) = try Self.scope()
            let paths = Dictionary(
                (files + providers).map { ($0.split(separator: "/").last.map(String.init)!, $0) },
                uniquingKeysWith: { first, _ in first })
            var problems: [String] = []
            for entry in Self.boundedKernelVariants {
                for key in entry.keys {
                    let one = Entry(entry.file, [key], entry.verdict)
                    if !flagged.contains(where: one.matches) {
                        problems.append(
                            "\(entry.file): `\(key)` is listed but no longer read as a per-call "
                                + "value there; drop it from boundedKernelVariants or update it.")
                    }
                }
                guard case .bounded(_, _, _, let relies) = entry.verdict else { continue }
                for (file, text) in relies {
                    let path = try #require(
                        paths[file], "\(file): not a scanned file (bound for \(entry.file))")
                    let source = try String(
                        contentsOf: Self.root.appendingPathComponent(path), encoding: .utf8)
                    if !source.contains(text) {
                        problems.append(
                            "\(entry.file) \(entry.keys): the bound relies on `\(text)` in \(file), "
                                + "which is gone. Recheck the bound and update the entry.")
                    }
                }
            }
            #expect(problems.isEmpty, Comment(rawValue: problems.joined(separator: "\n")))
        }

        /// The scan follows every `template:` argument and every kernel's
        /// `name:` / `source:`, and reads the known kernels.
        @Test func theScanReadsEveryKernel() throws {
            let (files, _) = try Self.scope()
            for shared in Self.sharedKernelFiles + Self.sourceProviderFiles {
                #expect(
                    FileManager.default.fileExists(
                        atPath: Self.root.appendingPathComponent(shared).path),
                    "\(shared) is gone: update the scope")
            }
            for shared in Self.sharedKernelFiles {
                #expect(
                    files.contains(shared), "\(shared) no longer builds a kernel: update the scope")
            }
            let (sites, unread) = try Self.scan()
            #expect(
                unread.isEmpty,
                Comment(
                    rawValue: "the scan cannot follow these (write the template list inline, or "
                        + "extend KernelKeyScan):\n" + unread.joined(separator: "\n")))
            #expect(files.count >= 45, "only \(files.count) kernel files in scope")
            #expect(sites.count >= 500, "only \(sites.count) keyed values found")
            let found = Set(sites.map { "\($0.fileName) \($0.name)" })
            for known in [
                "Qwen4ExpRMSNormKernel.swift ROT", "Qwen4ExpRMSNormKernel.swift HQ",
                "Qwen4ExpDecodeRouting.swift R", "PagedSegmentTransfers.swift VBASE",
                "PagedAttentionKernel.swift PTOK", "Qwen4ExpQSAMetal.swift OPARTS",
                "GatedDelta.swift Dk", "PagedSelectedGather.swift R",
            ] {
                #expect(found.contains(known), "\(known) not found by the scan")
            }
        }

        /// The scanner on a miniature of each pattern: the stage-B shape (a
        /// call's length as a template) is caught, through a local binding, in a
        /// `common + [...]` list and in a kernel name; model-fixed values are not.
        @Test func theScannerCatchesThePerCallPattern() throws {
            let source = #"""
                enum Kernels {
                    static let maxRows = 16
                    static func run(_ x: MLXArray, _ weight: MLXArray, rows: Int) {
                        let (batch, length) = (x.dim(0), x.dim(1))
                        let heads = weight.dim(0)
                        let common: [(String, any KernelTemplateArg)] = [("T", x.dtype), ("H", heads)]
                        let kernel = MLXFast.metalKernel(
                            name: "k_r\(rows)_\(Self.maxRows)", inputNames: ["x"], outputNames: ["y"],
                            source: """
                                const uint n = \(heads * 2);
                                """)
                        _ = kernel(
                            [x], template: common + [("L", length), ("B", batch), ("R", Self.maxRows)],
                            grid: (32, 1, batch * length), threadGroup: (32, 1, 1),
                            outputShapes: [[length]], outputDTypes: [x.dtype])
                        precondition(rows > 0, "rows \(rows)")
                    }
                }
                """#
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
                "kernel-key-scan-\(UUID().uuidString)")
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            try source.write(
                to: directory.appendingPathComponent("Kernels.swift"), atomically: true,
                encoding: .utf8)
            let (sites, unread) = try KernelKeyScan.sites(root: directory, files: ["Kernels.swift"])
            #expect(unread.isEmpty, "\(unread)")
            let flagged = Set(
                sites.filter { KernelKeyScan.perCallReason($0) != nil }.map {
                    $0.kind == .template ? $0.name : "\\(\($0.expression))"
                })
            #expect(flagged == ["L", "B", #"\(rows)"#], "\(flagged)")
            let all = Set(sites.map { $0.kind == .template ? $0.name : "\\(\($0.expression))" })
            #expect(
                all == [
                    "T", "H", "L", "B", "R", #"\(rows)"#, #"\(Self.maxRows)"#, #"\(heads * 2)"#,
                ],
                "\(all)")
            let length = try #require(sites.first { $0.name == "L" })
            #expect(length.resolved == "length ⟨x.dim(1)⟩")
            #expect(length.line == 13)
        }

        /// The failure names the file and line, the value and what it reads, and the fix.
        @Test func theFailureNamesTheValueAndTheFix() {
            let site = KernelKeyScan.Site(
                file: "Libraries/MLXLLM/Models/Qwen4ExpRMSNormKernel.swift", line: 302,
                kind: .template, name: "L", expression: "length",
                resolved: "length ⟨projected.dim(1)⟩", leaf: "(projected.dim(1))")
            let reason = KernelKeyScan.perCallReason(site)
            #expect(reason == "reads `projected.dim(`")
            let text = Self.message(site, reason: reason ?? "")
            #expect(
                text.hasPrefix(
                    "Libraries/MLXLLM/Models/Qwen4ExpRMSNormKernel.swift:302: the template argument "
                        + "(\"L\", length) reads `projected.dim(`: length ⟨projected.dim(1)⟩."))
            #expect(text.contains("x_shape[1]"))
            #expect(text.contains("boundedKernelVariants"))
        }
    }
}
