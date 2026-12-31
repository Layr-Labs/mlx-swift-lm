// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// The sparse attention of two to four requests' decode rows with keys and
/// values read straight from the KV pages.
///
/// Today a joint window copies every query's 2,051 selected keys and values out
/// of the pages (`PagedJointSelectedGather`, about 25 MB a layer for six rows)
/// and the score and value kernels read the copy. Both kernels already know the
/// token position of every slot, so here they look up its page themselves. Only
/// that address differs: the sources are the pipelined row kernels'
/// (`Qwen4ExpBatchedSparseQSA.pipelinedRowsSource`) with the copy's address
/// replaced, so every load brings the same bytes into the same arithmetic.
///
/// A query finds only its own request's page table and length. A block whose page
/// lies in no bound segment reads as zeros, as the copy holds them.
///
/// Off unless `DARKBLOOM_QWEN4_CACHE_ATTENTION=1` (with `JOINT_KV=1`). One request with one
/// to six rows reads the pages the same way with
/// `DARKBLOOM_QWEN4_CACHE_ATTENTION_ALONE=1` on top (`attendAlone`); `=2` also writes them
/// while its blocks are being chosen (`early`).
enum Qwen4ExpCacheAttention {
    static let environmentKey = "DARKBLOOM_QWEN4_CACHE_ATTENTION"
    static let requested = Qwen4ExpEnvironment.processSnapshot[environmentKey] == "1"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var override: Bool?

    static let aloneEnvironmentKey = "DARKBLOOM_QWEN4_CACHE_ATTENTION_ALONE"
    static let earlyRequested = Qwen4ExpEnvironment.processSnapshot[aloneEnvironmentKey] == "2"
    static let aloneRequested =
        earlyRequested || Qwen4ExpEnvironment.processSnapshot[aloneEnvironmentKey] == "1"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var aloneOverride: Bool?
    @TaskLocal static var earlyOverride: Bool?

    typealias Rows = Qwen4ExpBatchedSparseQSA
    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [Rows.Kind: Bool] = [:]
    nonisolated(unsafe) private static var kernels: [Key: Kernels] = [:]
    nonisolated(unsafe) private static var attended = 0
    nonisolated(unsafe) private static var attendedAlone = 0
    /// Attention calls of several requests that read the pages (graph-path evidence).
    static var calls: Int { lock.withLock { attended } }
    /// The same for one request.
    static var aloneCalls: Int { lock.withLock { attendedAlone } }

    private struct Key: Hashable { let gqa: Int, depad: Bool }
    private struct Kernels { let scores, values: MLXFast.MLXFastKernel }

    /// Requested and equal to the kernels on the copy, checked at load.
    static func active(_ kind: Rows.Kind) -> Bool {
        (override ?? requested) && lock.withLock { verdicts[kind] } == true
    }

    static func resetForTesting() {
        lock.withLock {
            verdicts = [:]
            said = []
        }
    }

    nonisolated(unsafe) private static var said: Swift.Set<String> = []

    /// Once for each way a joint window goes: read from the pages, or why not.
    static func notice(_ text: @autoclosure () -> String) {
        guard override ?? requested else { return }
        let line = text()
        guard lock.withLock({ said.count < 16 && said.insert(line).inserted }) else { return }
        FileHandle.standardError.write(Data("[qwen4-cache-attention] \(line)\n".utf8))
    }

    // MARK: Kernels

    static func edit(_ source: String, _ changes: [(String, String)]) -> String {
        changes.reduce(source) { text, change in
            precondition(
                text.components(separatedBy: change.0).count == 2,
                "Qwen4 cache attention: the row kernels' source moved: \(change.0)")
            return text.replacingOccurrences(of: change.0, with: change.1)
        }
    }

    /// Where the block that starts at slot `k` lies: its segment (-1: none) and
    /// the first of its four rows there.
    private static func locate(bindings: Int, segment: String, start: String) -> String {
        """
                    if ((k & 3) == 0) {
                        int found = -1, first = 0;
                        if (k_pos >= 0 && k_pos < page_length) {
                            int page = -1;
                            switch (request) {
                                case 0: page = table0[k_pos / 16]; break;
                                case 1: page = table1[k_pos / 16]; break;
                                case 2: page = table2[k_pos / 16]; break;
                                case 3: page = table3[k_pos / 16]; break;
                                default: break;
                            }
                            for (int s = 0; s < \(bindings); ++s) {
                                const int lo = bounds[2 * s], hi = bounds[2 * s + 1];
                                if (page > lo && page < hi) {
                                    found = s;
                                    first = (page - lo) * 32 + k_pos % 16;
                                    break;
                                }
                            }
                        }
                        \(segment) = found;
                        \(start) = first;
                    }
        """
    }

    /// The row of slot `k`, or null where the copy holds zeros.
    private static func row(
        bindings: Int, segment: String, start: String, position: String, values: Bool
    ) -> String {
        let cases = (0 ..< bindings).map { "case \($0): from = segment\($0); break;" }
            .joined(separator: " ")
        return """
            const device T* from = nullptr;
            if (\(position) >= 0 && \(position) < page_length) {
                switch (\(segment)) { \(cases) default: break; }
                if (from != nullptr) {
                    from += \(values ? "size_t(value_offsets[\(segment)]) + " : "")size_t(\(start) + kv_head * 16 + (k & 3)) * 256;
                }
            }
            """
    }

    private static let request = """
            const int request = int(batch_row) / layout[4];
            const int page_length = layout[request];

        """

    /// The row kernels name strides; without the copy (and, for the values, without
    /// the queries) the layout they stand for is fixed.
    static func scoresSource(gqa: Int, depad: Bool, bindings: Int) -> String {
        let segment = "row_segment[k / 4]"
        let start = "row_start[k / 4]"
        return edit(
            Rows.pipelinedRowsSource(
                Qwen4ExpDecodePV.scoresSource(gqa: gqa, depad: depad), keys: false,
                values: false, scoreBank: false),
            [
                (
                    "size_t(batch_row) * size_t(queries_strides[0]);",
                    "size_t(batch_row) * \(gqa * 2 * 256);"
                ),
                ("size_t(batch_row) * size_t(selected_strides[0]);", "size_t(batch_row) * 512;"),
                ("uint qL = uint(queries_shape[2]);", "const uint qL = 1u;"),
                (
                    "+ size_t(query_head_base) * size_t(queries_strides[1])",
                    "+ size_t(query_head_base) * 256;"
                ),
                ("+ size_t(q_pos) * size_t(queries_strides[2]);", ""),
                ("const device T* k_base = keys + int64_t(kv_head) * keys_strides[1];", request),
                ("size_t(q_pos) * size_t(selected_strides[2]);", "0;"),
                (
                    "alignas(16) threadgroup int selected_pos[BK];",
                    """
                    alignas(16) threadgroup int selected_pos[BK];
                    alignas(16) threadgroup int row_segment[BK / 4];
                    alignas(16) threadgroup int row_start[BK / 4];
                    """
                ),
                (
                    "selected_pos[k] = k_pos;",
                    "selected_pos[k] = k_pos;\n"
                        + locate(bindings: bindings, segment: segment, start: start)
                ),
                (
                    "uint4 qw[QPT];",
                    """
                    const device T* row_at[KPT];
                    for (int i = 0; i < KPT; ++i) {
                        const int k = metal::min((lane + i * tgp_size) / (DC / 8), BK - 1);
                    \(row(bindings: bindings, segment: segment, start: start, position: "selected_pos[k]", values: false))
                        row_at[i] = from;
                    }
                    uint4 qw[QPT];
                    """
                ),
                ("+ size_t(h) * size_t(queries_strides[1])", "+ size_t(h) * 256"),
                ("if (selected_pos[k] >= 0) {", "if (row_at[i] != nullptr) {"),
                ("const size_t physical_row =", ""),
                ("size_t(q_pos) * size_t(selected_tokens) + size_t(topk_off + k);", ""),
                ("(const device uint4*)(k_base", "(const device uint4*)(row_at[i]"),
                ("+ physical_row * size_t(keys_strides[2])", ""),
                ("Qs, Ks, selected_pos);", "Qs, Ks, selected_pos, row_segment, row_start);"),
            ])
    }

    static func valuesSource(gqa: Int, depad: Bool, bindings: Int) -> String {
        let segment = "row_segment[next_buf][k / 4]"
        let start = "row_start[next_buf][k / 4]"
        return edit(
            Rows.pipelinedRowsSource(
                Qwen4ExpDecodePV.valuesTilePosSource(gqa: gqa, depad: depad), keys: false,
                values: false, scoreBank: true),
            [
                (
                    "queries += size_t(batch_row) * size_t(queries_strides[0]);",
                    "if (thread_position_in_grid.x == 0u && thread_position_in_grid.y == 0u && thread_position_in_grid.z == 0u) { fence[0] = written[0] + 1; }"
                ),
                ("size_t(batch_row) * size_t(selected_strides[0]);", "size_t(batch_row) * 512;"),
                ("uint qL = uint(queries_shape[2]);", "const uint qL = 1u;"),
                (
                    "const device T* v_base = values + int64_t(kv_head) * values_strides[1];",
                    request
                ),
                ("size_t(q_pos) * size_t(selected_strides[2]);", "0;"),
                (
                    "alignas(16) threadgroup int selected_pos[3][BK];",
                    """
                    alignas(16) threadgroup int selected_pos[3][BK];
                    alignas(16) threadgroup int row_segment[3][BK / 4];
                    alignas(16) threadgroup int row_start[3][BK / 4];
                    """
                ),
                (
                    "selected_pos[next_buf][k] = k_pos;",
                    "selected_pos[next_buf][k] = k_pos;\n"
                        + locate(bindings: bindings, segment: segment, start: start)
                ),
                (
                    "if (selected_pos[next_buf][k] >= 0) {",
                    row(
                        bindings: bindings, segment: segment, start: start,
                        position: "selected_pos[next_buf][k]", values: true)
                        + "\nif (from != nullptr) {"
                ),
                ("const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)", ""),
                ("+ size_t(next_off + k);", ""),
                ("(const device uint4*)(v_base", "(const device uint4*)(from"),
                ("+ physical_row * size_t(values_strides[2])", ""),
                ("selected_pos, KVs);", "selected_pos, KVs, row_segment, row_start);"),
            ])
    }

    /// The inputs both kernels take after their own.
    static let pageInputs =
        (0 ..< PagedJointPages.segmentLimit).map { "segment\($0)" }
        + (0 ..< PagedJointPages.maximumRequests).map { "table\($0)" }
        + ["bounds", "value_offsets", "layout"]

    private static func kernels(gqa: Int, depad: Bool) -> Kernels {
        let key = Key(gqa: gqa, depad: depad)
        let bindings = PagedJointPages.segmentLimit
        return lock.withLock {
            if let cached = kernels[key] { return cached }
            let suffix = "_gqa\(gqa)" + (depad ? "_depad" : "")
            let made = Kernels(
                scores: MLXFast.metalKernel(
                    name: "qwen4_qsa_scores_pages" + suffix + Qwen4ExpShortCode.suffix,
                    inputNames: ["queries", "selected", "q_offset", "written"] + pageInputs,
                    outputNames: ["output"],
                    source: scoresSource(gqa: gqa, depad: depad, bindings: bindings),
                    header: Qwen4ExpShortCode.header(qwen4SparseGQASteelHeader),
                    ensureRowContiguous: true),
                values: MLXFast.metalKernel(
                    name: "qwen4_qsa_values_pages" + suffix,
                    inputNames: ["selected", "q_offset", "score_bank", "written"] + pageInputs,
                    outputNames: ["output", "fence"],
                    source: valuesSource(gqa: gqa, depad: depad, bindings: bindings),
                    header: qwen4SparseGQASteelHeader, ensureRowContiguous: true))
            kernels[key] = made
            return made
        }
    }

    // MARK: Attention

    /// `Rows.attendRows(pipelined: true)` with the pages in place of the copy. The
    /// scores follow the joint write, the values follow the scores, and the next
    /// write of the group follows the values. `places` (tests and checks; nil: where
    /// active) takes `Qwen4ExpAttentionPlaces`' kernels.
    static func attend(
        queries: MLXArray, blocks: MLXArray, offsets: MLXArray, pages: PagedJointPages,
        gqa: Int, partitions: Int, depad: Bool, places: Bool? = nil, alone: Bool = false
    ) -> MLXArray {
        let rows = queries.dim(0)
        let heads = gqa * Rows.kvHeads
        precondition(
            rows > 0 && queries.shape == [rows, heads, 1, Rows.headDim]
                && queries.dtype == .bfloat16 && blocks.shape == [rows, 1, 1, Rows.blockBudget]
                && blocks.dtype == .uint32 && offsets.shape == [rows, 2] && offsets.dtype == .int32
                && Rows.pipelinedPartitions.contains(partitions))
        let active = Qwen4ExpQSAGQA8Depad.geometryActive(
            gqa: gqa, kvHeads: Rows.kvHeads, headDim: Rows.headDim, depad: depad)
        let hPad = Qwen4ExpQSAGQA8Depad.hPad(gqa: gqa, enabled: active)
        let warps = hPad / 8
        let bankRow = Rows.scoreRowElementsFor(gqa: gqa, depad: active)
        precondition(pages.storage.count == PagedJointPages.segmentLimit)
        let places =
            places
            ?? Qwen4ExpAttentionPlaces.active(gqa: gqa, partitions: partitions, depad: active)
        precondition(
            !places
                || Qwen4ExpAttentionPlaces.covers(
                    gqa: gqa, partitions: partitions, depad: active)
        )
        let kernels =
            places
            ? Kernels(
                scores: Qwen4ExpAttentionPlaces.scoresKernel,
                values: Qwen4ExpAttentionPlaces.valuesKernel)
            : kernels(gqa: gqa, depad: active)
        var from: [MLXArray] = pages.storage
        from += pages.tables
        from += [pages.bounds, pages.valueOffsets, pages.layout]
        let scoreInputs: [MLXArray] = [queries, blocks, offsets, pages.written]
        let scoreTemplate: [(String, any KernelTemplateArg)] = [
            ("T", queries.dtype), ("BK", 64), ("DC", 64), ("ROW_OUT", bankRow),
        ]
        let rowGroups = Rows.kvHeads * warps
        let bankShape = [rows, Rows.kvHeads, hPad, Rows.keyTiles * 64]
        let bank = kernels.scores(
            scoreInputs + from, template: scoreTemplate,
            grid: (rows * 32, rowGroups, Rows.keyTiles), threadGroup: (32, warps, 1),
            outputShapes: [bankShape], outputDTypes: [.float32])[0]
        let valueInputs: [MLXArray] = [blocks, offsets, bank, pages.written]
        let valueTemplate: [(String, any KernelTemplateArg)] = [
            ("T", queries.dtype), ("BK", 64), ("DC", min(64, Rows.headDim / partitions)),
            ("OPARTS", partitions), ("ROW_OUT", heads * Rows.headDim), ("ROW_SCORES", bankRow),
        ]
        let shape = [rows, heads, 1, Rows.headDim]
        let out = kernels.values(
            valueInputs + from, template: valueTemplate,
            grid: (rows * 32, places ? Rows.kvHeads : rowGroups, partitions),
            threadGroup: (32, places ? 1 : warps, 1),
            outputShapes: [shape, [1]], outputDTypes: [queries.dtype, .int32])
        pages.finished(out[1])
        lock.withLock {
            if alone { attendedAlone += 1 } else { attended += 1 }
        }
        if places { Qwen4ExpAttentionPlaces.record(alone: alone, rows: rows) }
        return out[0]
    }

    enum Alone {
        case attended(MLXArray)
        /// Written, but its pages lie in more segments than a launch binds.
        case copied(keys: MLXArray, values: MLXArray)
    }

    private static func rows(of queries: MLXArray) -> MLXArray {
        queries.transposed(0, 2, 1, 3).reshaped([queries.dim(2), queries.dim(1), 1, Rows.headDim])
    }

    /// One request's arrays, ready before its blocks are chosen. MLX encodes a launch as
    /// late as its readers allow: the copies and the write came after the choice and held up
    /// the scores by a step of their own. With the index queries waiting for the copies, the
    /// write runs beside the choice, as it does for several requests. Only the order changes.
    static func early(
        queries: MLXArray, keys: MLXArray, values: MLXArray, indexQueries: MLXArray
    ) -> (keys: MLXArray, values: MLXArray, rows: MLXArray, indexQueries: MLXArray)? {
        guard earlyOverride ?? earlyRequested, aloneOverride ?? aloneRequested,
            queries.ndim == 4, queries.dim(0) == 1, (1 ... 6).contains(queries.dim(2)),
            queries.dim(3) == Rows.headDim
        else { return nil }
        let ready = [keys.contiguous(), values.contiguous(), rows(of: queries)]
        notice("1 request writes beside the choice of its blocks")
        return (
            ready[0], ready[1], ready[2], depends(input: indexQueries, dependencies: ready)
        )
    }

    /// One request's decode or verify rows (`Qwen4ExpCompactQSA`): writes their keys and
    /// values as today, then attends on the pages without copying the selected rows. Nil,
    /// with nothing written, where this isn't on or doesn't fit.
    static func attendAlone(
        queries: MLXArray, rows: MLXArray? = nil, keys: MLXArray, values: MLXArray,
        selected: MLXArray, cache: any CBv2Qwen4SelectedKVCache, offset: Int, depad: Bool
    ) -> Alone? {
        guard aloneOverride ?? aloneRequested, let cache = cache as? PagedLayerCache,
            queries.ndim == 4, queries.dim(0) == 1, queries.dtype == .bfloat16,
            queries.dim(1) % Rows.kvHeads == 0, queries.dim(3) == Rows.headDim
        else { return nil }
        let (heads, width) = (queries.dim(1), queries.dim(2))
        // One request's own default (`Qwen4ExpParallelQSA.attend`).
        let partitions = Qwen4ExpParallelQSA.valuePartitions(requested: nil, fallback: 4)
        let kind = Rows.Kind(
            gqa: heads / Rows.kvHeads, dtype: String(describing: queries.dtype),
            partitions: partitions, depad: depad)
        guard active(kind), (1 ... 6).contains(width),
            selected.shape == [1, width, Rows.blockBudget], selected.dtype == .int32,
            cache.qwen4CanGatherSelectedBlocks(keys: keys, values: values)
        else { return nil }
        var pages: PagedJointPages?
        if let copy = cache.qwen4UpdateAndReadSelectedBlocks(
            keys: keys, values: values, selectedBlocks: selected, queryOffset: offset,
            reading: { pages = $0 })
        {
            notice("1 request keeps the copy")
            return .copied(keys: copy.keys, values: copy.values)
        }
        guard let pages else {
            preconditionFailure("Qwen4 cache attention: written without pages or a copy")
        }
        notice("1 request reads \(pages.storage.count) segments")
        CBv2WayCounts.took(.cacheAttentionAlone, width)
        let output = attend(
            queries: rows ?? self.rows(of: queries),
            blocks: Qwen4ExpHostIndexIntegers.unsigned(selected).reshaped([
                width, 1, 1, Rows.blockBudget,
            ]),
            offsets: MLXArray(
                (0 ..< width).flatMap { [Int32(offset + $0), Int32(offset + width)] }, [width, 2]),
            pages: pages, gqa: kind.gqa, partitions: partitions, depad: depad, alone: true)
        return .attended(output.reshaped([1, width, heads, Rows.headDim]))
    }

    // MARK: Load check

    /// Compares one to eight segments with `Rows.attendRows` on a copy made here from
    /// the pages' definition: requests of different lengths, tails of every length,
    /// pages of all segments, one that lies in none and blocks past a query's end.
    @discardableResult
    static func check(_ kind: Rows.Kind) -> Bool {
        if let known = lock.withLock({ verdicts[kind] }) { return known }
        guard Device.defaultDevice().deviceType == .gpu,
            kind.dtype == String(describing: DType.bfloat16),
            Rows.pipelinedPartitions.contains(kind.partitions),
            Rows.pipelinedVerdict(kind) == true
        else { return false }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let start = DispatchTime.now().uptimeNanoseconds
        let same =
            (try? withError { fault -> Bool in
                let alone =
                    aloneOverride ?? aloneRequested ? [(1, 1, 8), (1, 3, 2), (1, 6, 8)] : []
                for (requests, width, bindings) in [(3, 2, 1), (2, 1, 3), (3, 3, 8), (4, 1, 8)]
                    + alone
                {
                    guard
                        try probe(
                            kind, requests: requests, width: width, bindings: bindings, fault: fault
                        )
                    else { return false }
                }
                return true
            }) ?? false
        lock.withLock { verdicts[kind] = same }
        let ms = (DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
        FileHandle.standardError.write(
            Data(
                "[qwen4-cache-attention] gqa=\(kind.gqa) partitions=\(kind.partitions) \(same ? "on" : "off, bits differ"), \(ms) ms\n"
                    .utf8))
        return same
    }

    static func probe(
        _ kind: Rows.Kind, requests: Int, width: Int, bindings: Int, fault: ErrorBox,
        places: Bool = false
    ) throws -> Bool {
        // A segment's first page is reserved, so page `lower + 1` is its first.
        let perSegment = 5
        let slots = Qwen4ExpCompactQSA.slotsPerQuery
        let halfRows = (perSegment + 1) * 32
        let segmentRows = 2 * halfRows
        let seed = UInt64(9_400 + 100 * requests + 10 * width + bindings)
        let segments: [MLXArray] = (0 ..< bindings).map { i in
            let key = MLXRandom.key(seed + 1_000 + UInt64(i))
            return MLXRandom.normal([segmentRows * 256], key: key).asType(.bfloat16)
        }
        let total = bindings * perSegment
        let heads = kind.gqa * Rows.kvHeads
        // Rows of all segments laid out one after another; one more row holds zeros.
        let zeros = bindings * segmentRows
        var tables: [[Int32]] = []
        var blocks: [UInt32] = []
        var offsets: [Int32] = []
        var lengths: [Int32] = []
        var rowsOf: [Int32] = []
        for r in 0 ..< requests {
            let offset = 2_048 + 518 * r
            let end = offset + width
            // Every 40th page lies in no segment: zeros, as in the copy.
            var table: [Int32] = []
            for i in 0 ..< 400 {
                let page = i % 40 == 11 ? total + 3 : (i * 7 + 3 * r) % total
                table.append(Int32(page))
            }
            tables.append(table)
            lengths.append(Int32(end))
            for q in 0 ..< width {
                let last = offset + q
                let complete = (last + 1) / 4
                let first = complete - 510 + (r + q) % 2
                blocks += (first ..< first + 512).map { UInt32($0) }
                offsets += [Int32(last), Int32(end)]
                for part in 0 ..< 4 {  // keys of both heads, then values
                    let head = part % 2
                    let half = part < 2 ? 0 : halfRows
                    for slot in 0 ..< slots {
                        let token = slot < 2_048 ? first * 4 + slot : complete * 4 + slot - 2_048
                        guard token <= last, token < end, table[token / 16] < Int32(total) else {
                            rowsOf.append(Int32(zeros))
                            continue
                        }
                        let page = Int(table[token / 16])
                        let start = (page / perSegment) * segmentRows + half
                        let row = ((page % perSegment + 1) * 2 + head) * 16 + token % 16
                        rowsOf.append(Int32(start + row))
                    }
                }
            }
        }
        let all = requests * width
        let empty = MLXArray.zeros([256], dtype: .bfloat16)
        let memory = concatenated(segments + [empty]).reshaped([-1, 256])
        let copy = memory[MLXArray(rowsOf)].reshaped([all, 2, 2, slots, 256])
        let queries = MLXRandom.normal([all, heads, 1, 256], key: MLXRandom.key(seed))
            .asType(.bfloat16)
        let blockArray = MLXArray(blocks, [all, 1, 1, Rows.blockBudget])
        let offsetArray = MLXArray(offsets, [all, 2])
        let want = Rows.attendRows(
            queries: queries, keys: copy[0..., 0].contiguous(), values: copy[0..., 1].contiguous(),
            blocks: blockArray, offsets: offsetArray, gqa: kind.gqa, partitions: kind.partitions,
            pipelined: true, qsaGQA8Depad: kind.depad)
        var around: [Int32] = []
        for i in 0 ..< bindings {
            around += [Int32(i * perSegment - 1), Int32((i + 1) * perSegment)]
        }
        var starts = [Int64](repeating: Int64(halfRows * 256), count: bindings)
        let unused = PagedJointPages.segmentLimit - bindings
        around += [Int32](repeating: -1, count: 2 * unused)
        starts += [Int64](repeating: 0, count: unused)
        let bound = segments + [MLXArray](repeating: segments[0], count: unused)
        var fence: MLXArray?
        let pages = PagedJointPages(
            storage: bound, bounds: MLXArray(around), valueOffsets: MLXArray(starts),
            tables: tables.map { MLXArray($0) }, lengths: lengths, width: width,
            written: MLXArray([Int32(0)]), finish: { fence = $0 })
        let got = attend(
            queries: queries, blocks: blockArray, offsets: offsetArray, pages: pages, gqa: kind.gqa,
            partitions: kind.partitions, depad: kind.depad, places: places)
        guard let fence else { return false }
        eval(got, want, fence)
        try fault.check()
        guard got.shape == want.shape, fence.item(Int32.self) == 1 else { return false }
        let bits = got.view(dtype: .uint16).asArray(UInt16.self)
        return bits == want.view(dtype: .uint16).asArray(UInt16.self)
    }
}
