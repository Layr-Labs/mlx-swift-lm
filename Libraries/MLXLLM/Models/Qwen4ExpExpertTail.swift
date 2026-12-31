// Copyright © 2026 Eigen Labs / Darkbloom.
//
// A3B short windows. Both schedules use the original slots from any front.
// DARKBLOOM_QWEN4_MOE_PACKED_TAIL=0 keeps tryMoETail at every width.

import Foundation
import MLX
import MLXLMCommon

struct Qwen4ExpExpertTail {
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
    private typealias Launch = MLXFast.MLXFastKernel.Launch
    private typealias Run = ([MLXArray]) -> [MLXArray]

    let shared: Packed
    let routed: Packed
    let rows: Int

    private enum Method: String {
        case parallel, split, parallelR2, splitR2, dedup4, dedup2, balanced4
        case tgpDedupU8R2, tgpDedupU4R2, tgpDedupU8R1
    }

    private struct Plan {
        let method: Method
        let compact: Launch?
        let launch: Launch
        let stream: StreamOrDevice
        /// The routed down bank is read from the packed copy.
        var packed = false
        /// The routed down bank reads interleaved `(scale, bias)` `uint32` pairs.
        var interleavedSB = false
        /// The routed down bank reads lossless 20-bit `Qwen4ExpSB20Interleaved` packets.
        var sb20i = false
    }

    private final class DownSBBank: @unchecked Sendable {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let sb: MLXArray
        init(weight: MLXArray, scales: MLXArray, biases: MLXArray, sb: MLXArray) {
            self.weight = weight
            self.scales = scales
            self.biases = biases
            self.sb = sb
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Plan]()
    nonisolated(unsafe) private static var downSBBanks = [ObjectIdentifier: DownSBBank]()
    private static let enabled =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_PACKED_TAIL")
        && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_TAIL_LANE_COMBINE")
        && Qwen4ExpAffineQMV.tailParallelEnabled

    /// Vectorized `packed_ushort4` activation loads, `half4` 8-bit shared decode
    /// and hoisted 2-block shared-expert loads in `tail_down_lane`. Bit-checked
    /// against `tryMoETail` at load. Kill: `DARKBLOOM_QWEN4_TAIL_VEC=0`.
    private static let tailVecEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_TAIL_VEC")

    private static func tgpEnvMode(_ key: String) -> (enabled: Bool, force: String?) {
        let raw =
            Qwen4ExpEnvironment.snapshot[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return (false, nil) }
        if ["1", "true", "on", "yes", "race", "auto", "force"].contains(raw) {
            return (true, raw == "1" || raw == "true" || raw == "on" || raw == "yes" ? nil : raw)
        }
        return (false, nil)
    }

    private static let singleTailTgpMode = tgpEnvMode("DARKBLOOM_QWEN4_SINGLE_TAIL_TGP")
    static let downSBMode = tgpEnvMode("DARKBLOOM_QWEN4_MOE_DOWN_SB")

    static func downSB(for bank: Packed) -> MLXArray? {
        guard downSBMode.enabled else { return nil }
        let hit = lock.withLock { downSBBanks[ObjectIdentifier(bank.weight)] }
        guard let hit, hit.weight === bank.weight, hit.scales === bank.scales,
            hit.biases === bank.biases
        else { return nil }
        return hit.sb
    }

    @discardableResult
    static func packDownSB(_ blocks: [Qwen35SparseMoeBlock]) -> Bool {
        guard downSBMode.enabled, Device.defaultDevice().deviceType == .gpu else { return false }
        let dummy = MLXArray.zeros([1, 8], dtype: .uint32)
        var pending = [(w: MLXArray, s: MLXArray, b: MLXArray, sb: MLXArray)]()
        func flush() {
            guard !pending.isEmpty else { return }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var arr = [MLXArray]()
            for p in pending { arr.append(p.sb) }
            eval(arr)
            lock.withLock {
                for p in pending {
                    downSBBanks[ObjectIdentifier(p.w)] = DownSBBank(
                        weight: p.w, scales: p.s, biases: p.b, sb: p.sb)
                }
            }
            pending.removeAll(keepingCapacity: true)
        }
        for blk in blocks {
            guard let b = blk.switchMLP.qwen4DecodeBanks(dummy)?.down,
                b.bits == 4, b.groupSize == 64, b.weight.dtype == .uint32,
                b.weight.shape == [256, 2048, 64],
                b.scales.dtype == .bfloat16, b.biases.dtype == .bfloat16,
                b.scales.shape == [256, 2048, 8], b.biases.shape == [256, 2048, 8]
            else { return false }
            if downSB(for: b) != nil { continue }
            guard
                let sb = packDownSBKernel(
                    [b.scales, b.biases], grid: (256 * 2048 * 8 / 4, 1, 1),
                    threadGroup: (256, 1, 1),
                    outputShapes: [[256, 2048, 8]], outputDTypes: [.uint32]
                ).first
            else { return false }
            pending.append((b.weight, b.scales, b.biases, sb))
            if pending.count >= 8 { flush() }
        }
        flush()
        return true
    }

    @discardableResult
    static func ensureAllDownSB(_ layers: [Qwen4ExpDecoderLayer]) -> Bool {
        var blocks = [Qwen35SparseMoeBlock]()
        blocks.reserveCapacity(layers.count)
        for l in layers { blocks.append(l.mlp) }
        return packDownSB(blocks)
    }

    static func releaseDownSBIfUnused(_ pairUsesDownSB: Bool) {
        lock.withLock {
            var any = pairUsesDownSB
            for p in selected.values where p.interleavedSB { any = true }
            if !any { downSBBanks.removeAll() }
        }
    }

    /// `DARKBLOOM_QWEN4_TAIL_PICK=splitR2` or `dedup4:4` (one width only).
    private static func pick(rows: Int) -> Method? {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_TAIL_PICK"] else {
            return nil
        }
        let parts = raw.split(separator: ":").map(String.init)
        guard let name = parts.first, parts.count < 2 || parts[1] == String(rows) else {
            return nil
        }
        return Method(rawValue: name)
    }

    private static var allowed: Bool {
        enabled && Qwen4ExpAffineQMV.isEnabled() && Qwen4ExpAffineQMV.tailParallelOverride == nil
            && Qwen4ExpAffineQMV.tailLaneCombineOverride == nil
    }

    private var validBanks: Bool {
        shared.bits == 8 && shared.groupSize == 128 && routed.bits == 4 && routed.groupSize == 64
            && shared.weight.dtype == .uint32 && shared.weight.shape == [2048, 128]
            && shared.scales.dtype == .bfloat16 && shared.biases.dtype == .bfloat16
            && shared.scales.shape == [2048, 4] && shared.biases.shape == shared.scales.shape
            && routed.weight.dtype == .uint32 && routed.weight.shape == [256, 2048, 64]
            && routed.scales.dtype == .bfloat16 && routed.biases.dtype == .bfloat16
            && routed.scales.shape == [256, 2048, 8] && routed.biases.shape == routed.scales.shape
    }

    func apply(_ xs: MLXArray, front: Qwen4ExpExpertFront.Output) -> MLXArray? {
        guard Qwen4ExpExpertFront.widths.contains(rows),
            let plan = Self.lock.withLock({ Self.selected[rows] }),
            Self.allowed, plan.stream == .default,
            validBanks, xs.dtype == .bfloat16, xs.shape == [1, rows, 512],
            front.routed.dtype == .bfloat16, front.routed.shape == [rows * 8, 512],
            front.ids.dtype == .uint32, front.ids.shape == [rows, 8],
            front.scores.dtype == .bfloat16, front.scores.shape == [rows, 8],
            front.gateLogit.dtype == .bfloat16, front.gateLogit.shape == [1, rows, 1]
        else { return nil }
        return run(plan, xs, front.routed, front.ids, front.scores, front.gateLogit)
    }

    /// Whether a load checked this many rows of several requests against each row alone.
    static func servesJoint(rows: Int) -> Bool {
        lock.withLock { selected[rows] != nil }
    }

    /// `runner(nil)` row by row, put together: what each row of a joint window gets alone.
    private func alone(_ a: [MLXArray]) -> [MLXArray] {
        let run = Self(shared: shared, routed: routed, rows: 1).runner(nil)
        var out = [MLXArray]()
        for t in 0 ..< rows {
            let (r, slots) = (t ..< t + 1, 8 * t ..< 8 * t + 8)
            guard let y = run([a[0][0..., r], a[1][slots], a[2][r], a[3][r], a[4][0..., r]]).first
            else { return [] }
            out.append(y)
        }
        return [concatenated(out, axis: 0)]
    }

    private func run(
        _ plan: Plan, _ xs: MLXArray, _ xr: MLXArray, _ ids: MLXArray,
        _ scores: MLXArray, _ gate: MLXArray
    ) -> MLXArray? {
        if plan.sb20i {
            guard
                let sb = Qwen4ExpSB20Interleaved.bank(
                    forWeight: routed.weight, scales: routed.scales, biases: routed.biases)
            else { return nil }
            return plan.launch([
                xs, shared.weight, shared.scales, shared.biases, xr, ids,
                routed.weight, sb.pkts, sb.meta, scores, gate,
            ]).first
        }
        if plan.interleavedSB {
            guard let sb = Self.downSB(for: routed) else { return nil }
            return plan.launch([
                xs, shared.weight, shared.scales, shared.biases, xr, ids,
                routed.weight, sb, scores, gate,
            ]).first
        }
        if plan.packed {
            guard let copy = Qwen4ExpPackedScales.bank(for: routed.weight) else { return nil }
            return plan.launch([
                xs, shared.weight, shared.scales, shared.biases, xr, ids,
                routed.weight, copy.p, copy.nibbles, copy.table, copy.params, scores, gate,
            ]).first
        }
        if plan.method == .dedup4 || plan.method == .dedup2 {
            guard let compact = plan.compact else { return nil }
            let c = compact([ids])
            guard c.count == 3 else { return nil }
            let down = plan.launch([
                xs, shared.weight, shared.scales, shared.biases, xr,
                c[0], c[1], c[2], routed.weight, routed.scales, routed.biases,
            ])
            guard down.count == 2 else { return nil }
            return Qwen4ExpMoEDecodeFolds.combine(
                routed: down[1], scores: scores, sharedGate: gate, shared: down[0],
                outputShape: [rows, 2048])
        }
        var inputs = [
            xs, shared.weight, shared.scales, shared.biases, xr, ids,
            routed.weight, routed.scales, routed.biases,
        ]
        if plan.method == .parallel || plan.method == .parallelR2 || plan.method == .balanced4
            || plan.method == .tgpDedupU8R2 || plan.method == .tgpDedupU4R2
            || plan.method == .tgpDedupU8R1
        {
            inputs.append(contentsOf: [scores, gate])
            return plan.launch(inputs).first
        }
        let down = plan.launch(inputs)
        guard down.count == 2 else { return nil }
        return Qwen4ExpMoEDecodeFolds.combine(
            routed: down[1], scores: scores, sharedGate: gate, shared: down[0],
            outputShape: [rows, 2048])
    }

    // MARK: - Preparation

    static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        lock.withLock {
            selected.removeAll()
            downSBBanks.removeAll()
        }
        if Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled {
            Qwen4ExpSB20Interleaved.decodeKeepDown = false
        }
        guard allowed, layers.count >= 3, Device.defaultDevice().deviceType == .gpu,
            Folds.isEnabled, Folds.frontEnabled, Folds.tailEnabled, Folds.combineEnabled,
            Folds.routerFoldOverride ?? Folds.routerFoldEnabled,
            Folds.routedOverride ?? Folds.routedEnabled, Folds.moeRowsAdjacent(multirow: false),
            Qwen4ExpFusedRouter.isEnabled
        else { return }
        let blocks = [layers[0].mlp, layers[layers.count / 2].mlp, layers[layers.count - 1].mlp]
        var coldBlocks = [Qwen35SparseMoeBlock]()
        let coldCount = min(12, layers.count)
        for i in 0 ..< coldCount {
            let idx = coldCount > 1 ? i * (layers.count - 1) / (coldCount - 1) : 0
            coldBlocks.append(layers[idx].mlp)
        }
        if downSBMode.enabled && !Qwen4ExpPackedScales.decodeEnabled {
            _ = packDownSB(blocks + coldBlocks)
        }
        let sb20ColdBlocks =
            Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled ? blocks + coldBlocks : []
        if !sb20ColdBlocks.isEmpty && !Qwen4ExpPackedScales.decodeEnabled {
            _ = Qwen4ExpSB20Interleaved.packDown(sb20ColdBlocks, ignoreEnv: true)
        }
        var anySB = false
        var anySB20 = false
        for rows in Qwen4ExpExpertFront.widths {
            func choose() throws -> Plan? {
                try withError { _ in
                    try select(
                        blocks, coldBlocks: coldBlocks, sb20Blocks: sb20ColdBlocks, rows: rows)
                }
            }
            let plan: Plan? =
                (try? rows > 4 ? Qwen4ExpMultirow.withExperts(rows: rows, choose) : choose()) ?? nil
            if plan?.interleavedSB == true { anySB = true }
            if plan?.sb20i == true { anySB20 = true }
            lock.withLock { selected[rows] = plan }
            let name =
                plan.map {
                    $0.method.rawValue + ($0.sb20i ? "+sb20i" : ($0.interleavedSB ? "+sb" : ""))
                } ?? "stock"
            let message = "[qwen4-expert-tail] rows=\(rows) selected \(name)\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
        if anySB20 {
            if Qwen4ExpSB20Interleaved.ensureAllDown(layers) {
                Qwen4ExpSB20Interleaved.decodeKeepDown = true
            } else {
                lock.withLock {
                    for rows in 2 ... 4 where selected[rows]?.sb20i == true {
                        selected[rows] = nil
                    }
                }
                Qwen4ExpSB20Interleaved.releaseDownIfUnused(false)
            }
        } else if Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled {
            Qwen4ExpSB20Interleaved.releaseDownIfUnused(false)
        }
        if anySB {
            if !ensureAllDownSB(layers) {
                lock.withLock {
                    for rows in 2 ... 4 where selected[rows]?.interleavedSB == true {
                        selected[rows] = nil
                    }
                    downSBBanks.removeAll()
                }
            }
        }
    }

    // The MoE normally replays a compiled graph. Time warmed traces on both
    // sides so the cost of constructing the stock launch cannot skew selection.
    private func runner(_ plan: Plan?) -> Run {
        let run: Run = { a in
            let y: MLXArray?
            if let plan {
                y = self.run(plan, a[0], a[1], a[2], a[3], a[4])
            } else {
                y = Qwen4ExpAffineQMV.tryMoETail(
                    sharedX: a[0], shared: shared, routedX: a[1], indices: a[2], routed: routed,
                    scores: a[3], gate: a[4], rows: rows, topK: 8, maxRows: max(7, rows),
                    rowsAdjacent: true)
            }
            guard let y else { return [] }
            return [y]
        }
        return Qwen4ExpCompiledMoE.isEnabled ? compile(inputs: [], outputs: [], run) : run
    }

    private static func select(
        _ blocks: [Qwen35SparseMoeBlock], coldBlocks: [Qwen35SparseMoeBlock],
        sb20Blocks: [Qwen35SparseMoeBlock], rows: Int
    ) throws -> Plan? {
        var problems = [Self]()
        var best = [Run]()
        var probes = [(bank: Int, args: [MLXArray], reference: MLXArray)]()
        for (i, block) in blocks.enumerated() {
            let args = inputs(rows: rows, common: [0, 2, 4][i])
            guard
                let shared = Qwen4ExpMoEDecodeFolds.qmvPacking(
                    block.sharedExpert.downProj, rows: rows),
                let banks = block.switchMLP.qwen4DecodeBanks(args[2])
            else { return nil }
            let problem = Self(shared: shared, routed: banks.down, rows: rows)
            guard problem.validBanks else { return nil }
            let run = problem.runner(nil)
            guard let reference = (rows > 4 ? problem.alone(args) : run(args)).first
            else { return nil }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(reference)
            problems.append(problem)
            best.append(run)
            probes.append((i, args, reference))
        }

        // Check full overlap with rotated ranks and isolate each projection.
        // A rounding error on a lightly weighted slot can disappear in a mix.
        let overlap = inputs(rows: rows, common: 8)
        for k in -1 ... 8 {
            var args = overlap
            if k >= 0 {
                var weights = [Float](repeating: 0, count: rows * 8)
                if k < 8 {
                    for t in 0 ..< rows { weights[t * 8 + k] = 1 }
                    args[0] = MLXArray.zeros([1, rows, 512], dtype: .bfloat16)
                } else {
                    args[4] = MLXArray([Float](repeating: 32, count: rows))
                        .reshaped(1, rows, 1).asType(.bfloat16)
                }
                args[3] = MLXArray(weights).reshaped(rows, 8).asType(.bfloat16)
            }
            guard let reference = (rows > 4 ? problems[0].alone(args) : best[0](args)).first
            else { return nil }
            try checkedEval(reference)
            probes.append((0, args, reference))
        }

        // Wider than one request's windows: the form three and four rows take, on its bits.
        let forced = pick(rows: rows) ?? (rows > 4 ? .parallelR2 : nil)
        let candidates: [Method] =
            forced.map { [$0] } ?? [.parallel, .split, .parallelR2, .balanced4]
        var winner: Plan?
        for method in candidates {
            let trial = try? withError { error -> (Plan, [Run])? in
                let plan = makePlan(method, rows: rows)
                try error.check()
                let runs = problems.map { $0.runner(plan) }
                for p in probes {
                    guard let result = runs[p.bank](p.args).first else { return nil }
                    try error.check()
                    try checkedEval(result)
                    guard Qwen4ExpPrefillMoE.sameBits(result, p.reference) else { return nil }
                }
                try error.check()
                let name = winner?.method.rawValue ?? "stock"
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "expert tail \(method.rawValue) vs \(name) rows=\(rows)", outputs: 1
                ) { useCandidate, i in
                    (useCandidate ? runs[i] : best[i])(probes[i].args)
                }
                try error.check()
                return faster || forced != nil ? (plan, runs) : nil
            }
            if let trial { (winner, best) = trial }
        }
        if forced == nil, singleTailTgpMode.enabled, Qwen4ExpLaneSums.on("tail"),
            let tgp = try selectSingleTgp(
                problems: problems, probes: probes, coldBlocks: coldBlocks,
                rows: rows, incumbent: winner)
        {
            winner = tgp
        }
        if rows <= 4, downSBMode.enabled, !Qwen4ExpPackedScales.decodeEnabled, let won = winner,
            let sbPlan = try selectDownSB(
                problems: problems, probes: probes, coldBlocks: coldBlocks,
                rows: rows, incumbent: won)
        {
            winner = sbPlan
        }
        if Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled,
            !Qwen4ExpPackedScales.decodeEnabled, let won = winner,
            let sb20Plan = try selectDownSB(
                problems: problems, probes: probes, coldBlocks: sb20Blocks,
                rows: rows, incumbent: won, sb20: true)
        {
            winner = sb20Plan
        }
        // Packed scales and biases (a switch, off by default): the schedule that
        // won, over the packed copy, taken on a bit match on every probe. No timing.
        if Qwen4ExpPackedScales.decodeEnabled, let won = winner,
            problems.allSatisfy({ Qwen4ExpPackedScales.bank(for: $0.routed.weight) != nil }),
            let plan = try? withError({ error -> Plan? in
                guard let made = makePackedPlan(won.method, rows: rows) else { return nil }
                try error.check()
                let runs = problems.map { $0.runner(made) }
                for p in probes {
                    for _ in 0 ..< 2 {
                        guard let result = runs[p.bank](p.args).first else { return nil }
                        try error.check()
                        try checkedEval(result)
                        guard Qwen4ExpPrefillMoE.sameBits(result, p.reference) else { return nil }
                    }
                }
                return made
            })
        {
            return plan
        }
        // An opt-in shape for two or three rows (`Qwen4ExpSmallRows`): every probe
        // above, bit for bit, and no trial.
        if forced == nil, let shape = Qwen4ExpSmallRows.tailShape(rows: rows) {
            var other: Plan?
            if let launch = smallLaunch(rows: rows, shape: shape) {
                let plan = Plan(method: .parallelR2, compact: nil, launch: launch, stream: .default)
                let same = Qwen4ExpSmallRows.passes {
                    let runs = problems.map { $0.runner(plan) }
                    for p in probes {
                        guard let y = runs[p.bank](p.args).first,
                            try Qwen4ExpSmallRows.same([y], [p.reference])
                        else { return false }
                    }
                    return true
                }
                if same { other = plan }
            }
            Qwen4ExpSmallRows.report(
                "expert tail rows=\(rows) \(shape.rows)x\(shape.tokens)", other != nil)
            if let other { return other }
        }
        return winner
    }

    /// `.parallelR2` with R output rows a threadgroup, for one row of the window or
    /// for all of them side by side: nine SIMD groups a row, each row its own
    /// products. The inputs and the output of `.parallelR2`.
    private static func smallLaunch(rows: Int, shape: (rows: Int, tokens: Int))
        -> MLXFast.MLXFastKernel.Launch?
    {
        guard Qwen4ExpLaneSums.on("tail") else { return nil }
        let tokens = shape.tokens
        var source = parallelLaneSource
        let edits = [
            (
                "const uint t = threadgroup_position_in_grid.y;",
                "const uint t = threadgroup_position_in_grid.y * \(tokens) + simdgroup_index_in_threadgroup / 9;"
            ),
            (
                "const uint sg = simdgroup_index_in_threadgroup;",
                "const uint sg = simdgroup_index_in_threadgroup % 9;"
            ),
            (
                "alignas(16) threadgroup T products[8 * R];",
                """
                alignas(16) threadgroup T all_products[\(tokens) * 8 * R];
                  threadgroup T* products = all_products + (t % \(tokens)) * 8 * R;
                """
            ),
        ]
        for (old, new) in edits {
            guard source.components(separatedBy: old).count == 2 else { return nil }
            source = source.replacingOccurrences(of: old, with: new)
        }
        source = source.replacingOccurrences(
            of: KernelScratch.clear("products"), with: KernelScratch.clear("all_products"))
        return MLXFast.metalKernel(
            name: "qwen4_tail_small_r\(shape.rows)_t\(tokens)",
            inputNames: names + ["scores", "gate"], outputNames: ["y"], source: source,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + Qwen4ExpLaneSums.header + "\n"
                + downLaneHeader,
            ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16), ("N", 2048), ("R", shape.rows)],
            grid: (32, 9 * rows, 2048 / shape.rows), threadGroup: (32, 9 * tokens, 1),
            outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
    }

    // Synthetic rows, real banks. Cover disjoint and overlapping expert sets
    // at varying ranks, including the first and last expert. No router work.
    private static func inputs(rows: Int, common: Int) -> [MLXArray] {
        let seed = UInt64(0x5441_494C + 64 * rows + common)
        var ids = [UInt32]()
        var scores = [Float]()
        for t in 0 ..< rows {
            for k in 0 ..< 8 {
                let rank = (k + t * 3) % 8
                let expert = rank < common ? 255 - rank : ((t * 8 + rank) * 37) % 241
                ids.append(UInt32(expert))
                scores.append(Float(k + 1) / 36)
            }
        }
        return [
            MLXRandom.normal([1, rows, 512], key: MLXRandom.key(seed)).asType(.bfloat16),
            MLXRandom.normal([rows * 8, 512], key: MLXRandom.key(seed + 1)).asType(.bfloat16),
            MLXArray(ids).reshaped(rows, 8), MLXArray(scores).reshaped(rows, 8).asType(.bfloat16),
            MLXRandom.normal([1, rows, 1], key: MLXRandom.key(seed + 2)).asType(.bfloat16),
        ]
    }

    private static func coldSamples(
        _ coldBlocks: [Qwen35SparseMoeBlock], rows: Int, requireSB: Bool = false,
        requireSB20: Bool = false
    ) throws -> (probs: [Self], args: [[MLXArray]]) {
        var probs = [Self]()
        var args = [[MLXArray]]()
        for (i, blk) in coldBlocks.enumerated() {
            let a = realisticInputs(rows: rows, layerOffset: i)
            guard let sh = Qwen4ExpMoEDecodeFolds.qmvPacking(blk.sharedExpert.downProj, rows: rows),
                let b = blk.switchMLP.qwen4DecodeBanks(a[2])
            else { continue }
            let p = Self(shared: sh, routed: b.down, rows: rows)
            guard p.validBanks,
                !requireSB || downSB(for: b.down) != nil,
                !requireSB20
                    || Qwen4ExpSB20Interleaved.bank(
                        forWeight: b.down.weight, scales: b.down.scales, biases: b.down.biases)
                        != nil
            else { continue }
            try checkedEval(a)
            probs.append(p)
            args.append(a)
        }
        return (probs, args)
    }

    private static func raceCold(
        _ label: String, alt: [Run], base: [Run], args: [[MLXArray]]
    ) -> Bool {
        let nCold = args.count
        let perStep = min(4, nCold)
        return
            (try? withError { err -> Bool in
                let r = try Qwen4ExpKernelChoice.preferAlternative(
                    label, outputs: perStep, timeGraphConstruction: false, trials: 12, cutoff: 0.985
                ) { useAlt, i in
                    var out = [MLXArray]()
                    out.reserveCapacity(perStep)
                    for step in 0 ..< perStep {
                        let k = (i * perStep + step) % nCold
                        let y = (useAlt ? alt[k] : base[k])(args[k])
                        guard y.count == 1 else { return [] }
                        out.append(y[0])
                    }
                    return out
                }
                try err.check()
                return r
            }) ?? false
    }

    private static func selectSingleTgp(
        problems: [Self], probes: [(bank: Int, args: [MLXArray], reference: MLXArray)],
        coldBlocks: [Qwen35SparseMoeBlock], rows: Int, incumbent: Plan?
    ) throws -> Plan? {
        let (coldProbs, coldArgs) = try coldSamples(coldBlocks, rows: rows)
        guard !coldProbs.isEmpty else { return nil }
        var extra = probes
        let baseRun = problems[0].runner(nil)
        for f in [Float(4), 0.05] {
            var a = probes[0].args
            a[0] = (a[0] * f).asType(.bfloat16)
            a[1] = (a[1] * f).asType(.bfloat16)
            guard let ref = baseRun(a).first else { return nil }
            try checkedEval(ref)
            extra.append((0, a, ref))
        }
        var exact = [(m: Method, plan: Plan, runs: [Run])]()
        var log = [String]()
        for m in [Method.tgpDedupU8R2, .tgpDedupU4R2, .tgpDedupU8R1] {
            let ok: (Plan, [Run])? =
                (try? withError { err -> (Plan, [Run])? in
                    let plan = makePlan(m, rows: rows)
                    try err.check()
                    var r0 = [Run]()
                    for p in problems { r0.append(p.runner(plan)) }
                    for p in extra {
                        guard let y = r0[p.bank](p.args).first else { return nil }
                        try err.check()
                        try checkedEval(y)
                        guard Qwen4ExpPrefillMoE.sameBits(y, p.reference) else { return nil }
                    }
                    var cRuns = [Run]()
                    for p in coldProbs { cRuns.append(p.runner(plan)) }
                    try err.check()
                    return (plan, cRuns)
                }) ?? nil
            log.append("\(m.rawValue)=\(ok != nil ? "exact" : "MISMATCH")")
            if let (plan, cRuns) = ok { exact.append((m, plan, cRuns)) }
        }
        FileHandle.standardError.write(
            Data("[qwen4-single-tail-tgp-check] rows=\(rows) \(log.joined(separator: " "))\n".utf8))
        guard !exact.isEmpty else { return nil }
        if let f = singleTailTgpMode.force {
            return f == "force"
                ? exact[0].plan : exact.first { $0.m.rawValue.lowercased() == f }?.plan
        }
        var bestPlan: Plan?
        var bestName = incumbent?.method.rawValue ?? "stock"
        var bestRuns = [Run]()
        for p in coldProbs { bestRuns.append(p.runner(incumbent)) }
        for e in exact
        where raceCold(
            "expert tail cold \(e.m.rawValue) vs \(bestName) rows=\(rows)", alt: e.runs,
            base: bestRuns, args: coldArgs)
        {
            (bestPlan, bestName, bestRuns) = (e.plan, e.m.rawValue, e.runs)
        }
        return bestPlan
    }

    private static func selectDownSB(
        problems: [Self], probes: [(bank: Int, args: [MLXArray], reference: MLXArray)],
        coldBlocks: [Qwen35SparseMoeBlock], rows: Int, incumbent: Plan, sb20: Bool = false
    ) throws -> Plan? {
        guard Qwen4ExpLaneSums.on("tail"),
            let candPlan =
                sb20
                ? makeSB20iPlan(incumbent.method, rows: rows)
                : makeSBPlan(incumbent.method, rows: rows)
        else { return nil }
        var ok = true
        let runs: [Run] = problems.map { $0.runner(candPlan) }
        for p in probes {
            guard let y = runs[p.bank](p.args).first else {
                ok = false
                break
            }
            try checkedEval(y)
            if !Qwen4ExpPrefillMoE.sameBits(y, p.reference) {
                ok = false
                break
            }
        }
        if ok {
            let baseRun = problems[0].runner(nil)
            for f in [Float(4), 0.05] {
                var a = probes[0].args
                a[0] = (a[0] * f).asType(.bfloat16)
                a[1] = (a[1] * f).asType(.bfloat16)
                guard let ref = baseRun(a).first, let got = runs[0](a).first else {
                    ok = false
                    break
                }
                try checkedEval([ref, got])
                if !Qwen4ExpPrefillMoE.sameBits(got, ref) {
                    ok = false
                    break
                }
            }
        }
        let baseName =
            sb20
            ? incumbent.method.rawValue
                + (incumbent.sb20i ? "+sb20i" : (incumbent.interleavedSB ? "+sb" : ""))
            : incumbent.method.rawValue
        let tag = sb20 ? "sb20i" : "sb"
        func log(_ status: String) {
            FileHandle.standardError.write(
                Data("[qwen4-expert-tail-\(tag)] rows=\(rows) \(baseName): \(status)\n".utf8))
        }
        guard ok else {
            log("MISMATCH")
            return nil
        }
        let forced =
            sb20 ? (Qwen4ExpSB20Interleaved.decodeSB20Mode.force != nil) : (downSBMode.force != nil)
        if forced {
            log("forced")
            return candPlan
        }
        let (coldProbs, coldArgs) = try coldSamples(
            coldBlocks, rows: rows, requireSB: incumbent.interleavedSB, requireSB20: sb20)
        guard !coldProbs.isEmpty else { return nil }
        var baseRuns = [Run]()
        var altRuns = [Run]()
        for p in coldProbs {
            baseRuns.append(p.runner(incumbent))
            altRuns.append(p.runner(candPlan))
        }
        let label =
            sb20
            ? "expert tail cold \(baseName)+sb20i vs \(baseName) rows=\(rows)"
            : "expert tail cold \(incumbent.method.rawValue)+sb vs dense rows=\(rows)"
        let won = raceCold(label, alt: altRuns, base: baseRuns, args: coldArgs)
        log(won ? "on" : "kept \(sb20 ? baseName : "dense")")
        return won ? candPlan : nil
    }

    /// Test/self-check seam: dense `.parallelR2` vs the SB20i tail plan over
    /// the same valid banks. Nil unless the lossless bank exists, so a dense
    /// fallback cannot pass. Requires the reviewed gate to be configured on.
    static func sb20iTailProbe(
        shared: Packed, routed: Packed, rows: Int, xs: MLXArray, xr: MLXArray,
        ids: MLXArray, scores: MLXArray, gate: MLXArray
    ) -> (dense: MLXArray, sb20i: MLXArray)? {
        guard (2 ... 4).contains(rows),
            Qwen4ExpSB20Interleaved.bank(
                forWeight: routed.weight, scales: routed.scales, biases: routed.biases) != nil,
            let sbPlan = makeSB20iPlan(.parallelR2, rows: rows)
        else { return nil }
        let tail = Self(shared: shared, routed: routed, rows: rows)
        guard tail.validBanks else { return nil }
        let densePlan = makePlan(.parallelR2, rows: rows)
        guard let dense = tail.run(densePlan, xs, xr, ids, scores, gate),
            let packed = tail.run(sbPlan, xs, xr, ids, scores, gate)
        else { return nil }
        return (dense, packed)
    }

    // Realistic Pair-1 overlap: 14/16 (W=2), 19/24 (W=3), 25/32 (W=4) unique.
    private static func realisticInputs(rows: Int, layerOffset: Int) -> [MLXArray] {
        let seed = UInt64(0x5441_5200 + 64 * rows + layerOffset)
        let cnts: [Int] =
            rows == 2
            ? [2, 2] + Array(repeating: 1, count: 12)
            : (rows == 3
                ? [3, 2, 2, 2] + Array(repeating: 1, count: 15)
                : [4, 3, 2, 2] + Array(repeating: 1, count: 21))
        var grid = [UInt32](repeating: 0, count: rows * 8)
        var slot = [Int](repeating: 0, count: rows)
        var cur = 0
        for (idx, c) in cnts.enumerated() {
            let eid = UInt32((idx * 37 + layerOffset * 11) & 255)
            for _ in 0 ..< c {
                while slot[cur] >= 8 { cur = (cur + 1) % rows }
                grid[cur * 8 + slot[cur]] = eid
                slot[cur] += 1
                cur = (cur + 1) % rows
            }
        }
        var scores = [Float](repeating: 0, count: rows * 8)
        for t in 0 ..< rows { for k in 0 ..< 8 { scores[t * 8 + k] = Float(k + 1) / 36 } }
        return [
            MLXRandom.normal([1, rows, 512], key: MLXRandom.key(seed)).asType(.bfloat16),
            MLXRandom.normal([rows * 8, 512], key: MLXRandom.key(seed + 1)).asType(.bfloat16),
            MLXArray(grid).reshaped(rows, 8), MLXArray(scores).reshaped(rows, 8).asType(.bfloat16),
            MLXRandom.normal([1, rows, 1], key: MLXRandom.key(seed + 2)).asType(.bfloat16),
        ]
    }

    // MARK: - Kernels

    private static let names = ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r"]
    private static let dedupNames = [
        "xs", "w_s", "s_s", "b_s", "xr", "u_expert", "u_slot_mask", "u_count",
        "w_r", "s_r", "b_r",
    ]
    private static let balanced: MLXFast.MLXFastKernel = {
        let laneSum = Qwen4ExpLaneSums.on("tail")
        if laneSum { Qwen4ExpLaneSums.report("qwen4_tail_balanced_packed_parallel", applied: true) }
        return MLXFast.metalKernel(
            name: "qwen4_tail_balanced_packed_parallel", inputNames: names + ["scores", "gate"],
            outputNames: ["y"],
            source: laneSum ? balancedLaneSource : balancedSource,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader
                + (laneSum
                    ? "\n" + Qwen4ExpLaneSums.header + "\n" + downLaneHeader : "\n" + downHeader),
            ensureRowContiguous: true)
    }()
    private static let parallel: MLXFast.MLXFastKernel = {
        let laneSum = Qwen4ExpLaneSums.on("tail")
        if laneSum { Qwen4ExpLaneSums.report("qwen4_tail_packed_parallel", applied: true) }
        return MLXFast.metalKernel(
            name: "qwen4_tail_packed_parallel", inputNames: names + ["scores", "gate"],
            outputNames: ["y"],
            source: laneSum ? parallelLaneSource : parallelSource,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader
                + (laneSum
                    ? "\n" + Qwen4ExpLaneSums.header + "\n" + downLaneHeader : "\n" + downHeader),
            ensureRowContiguous: true)
    }()
    private static let packedNames = [
        "xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "p_r", "n_r", "t_r", "q_r", "scores", "gate",
    ]

    /// `src` with the routed down call reading `p_r`, `n_r`, `t_r`, `q_r` in place of
    /// `s_r`, `b_r`; nil unless exactly one routed call is found.
    private static func packedTailSource(_ src: String) -> String? {
        let calls = [
            (
                "tail_down<T, 4, 1, R>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);",
                "tail_down_sb20<T, R>(xr + slot * 512, w_r, p_r, n_r, t_r, q_r, first, lane, &quad);"
            ),
            (
                "tail_down_lane<T, 4, R>(xr + slot * 512, w_r, s_r, b_r, first, lane);",
                "tail_down_lane_sb20<T, R>(xr + slot * 512, w_r, p_r, n_r, t_r, q_r, first, lane);"
            ),
        ]
        for (old, new) in calls where src.components(separatedBy: old).count == 2 {
            return src.replacingOccurrences(of: old, with: new)
        }
        return nil
    }

    private static func packedHeader(laneSum: Bool) -> String {
        Qwen4ExpMoEFrontDedup.frontDedupHeader
            + (laneSum ? "\n" + Qwen4ExpLaneSums.header + "\n" + downLaneHeader : "\n" + downHeader)
            + "\n" + Qwen4ExpPackedScales.header + "\n"
            + (laneSum ? Qwen4ExpPackedScales.tailLaneHeader : Qwen4ExpPackedScales.tailHeader)
    }

    private static func packedKernel(source: String, name: String, outputs: [String])
        -> MLXFast.MLXFastKernel?
    {
        guard let text = packedTailSource(source) else { return nil }
        return MLXFast.metalKernel(
            name: name, inputNames: packedNames, outputNames: outputs, source: text,
            header: packedHeader(laneSum: Qwen4ExpLaneSums.on("tail")), ensureRowContiguous: true)
    }
    private static let packedParallel = packedKernel(
        source: Qwen4ExpLaneSums.on("tail") ? parallelLaneSource : parallelSource,
        name: "qwen4_tail_packed_parallel_sb20", outputs: ["y"])
    private static let packedBalanced = packedKernel(
        source: Qwen4ExpLaneSums.on("tail") ? balancedLaneSource : balancedSource,
        name: "qwen4_tail_balanced_packed_parallel_sb20", outputs: ["y"])

    private static let split = MLXFast.metalKernel(
        name: "qwen4_tail_packed_split", inputNames: names,
        outputNames: ["ys", "yr"], source: splitSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)
    private static let compactKernel = MLXFast.metalKernel(
        name: "qwen4_moe_tail_compact", inputNames: ["idx"],
        outputNames: ["u_expert", "u_slot_mask", "u_count"], source: compactSource,
        header: "using namespace metal;\n", ensureRowContiguous: true)
    private static let dedupKernel = MLXFast.metalKernel(
        name: "qwen4_moe_tail_dedup", inputNames: dedupNames,
        outputNames: ["ys", "yr"], source: dedupSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)

    /// spariev (dd7e51a1): the tail of two windows takes the `.balanced4` schedule whatever won for
    /// one window: on an M5 Max it was 1 % faster on copied text for eight rows
    /// and slower for four. `DARKBLOOM_QWEN4_MTP_PAIR_TAIL_BALANCED=0` follows
    /// the four-row choice.
    private static let pairBalanced =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_TAIL_BALANCED")

    /// `.parallelR2` or `.balanced4` over the eight rows of two windows, one output a window.
    /// `packed`: the routed down bank from the packed copy
    /// (`DARKBLOOM_QWEN4_PACKED_SCALES_JOINT`), the same schedule.
    static func pairedWindowsLaunch(
        packed: Bool = false, interleavedSB: Bool = false, compactSB: Bool = false
    ) -> MLXFast.MLXFastKernel.Launch? {
        guard allowed, let method = lock.withLock({ selected[4]?.method }),
            method == .parallelR2 || method == .balanced4
                || method == .tgpDedupU8R2 || method == .tgpDedupU4R2 || method == .tgpDedupU8R1
        else { return nil }
        let laneSum = Qwen4ExpLaneSums.on("tail")
        guard !interleavedSB || (downSBMode.enabled && laneSum && !packed) else { return nil }
        let balancedForm = method == .balanced4 || pairBalanced
        let store = balancedForm ? "y[t * N + n + channel] = " : "y[t * N + n + lane] = "
        var src =
            balancedForm
            ? (laneSum ? balancedLaneSource : balancedSource)
            : (laneSum ? parallelLaneSource : parallelSource)
        var inputs = names + ["scores", "gate"]
        var hdr =
            Qwen4ExpMoEFrontDedup.frontDedupHeader
            + (laneSum ? "\n" + Qwen4ExpLaneSums.header + "\n" + downLaneHeader : "\n" + downHeader)
        var suffix = ""
        if packed {
            guard let rewritten = packedTailSource(src) else { return nil }
            src = rewritten
            inputs = packedNames
            hdr = packedHeader(laneSum: laneSum)
            suffix = "_sb20"
        } else if interleavedSB {
            guard let rewritten = sbTailSource(src) else { return nil }
            src = rewritten
            inputs = sbNames
            hdr = downLaneSBHeader
            suffix = compactSB ? "_sb_c" : "_sb"
        }
        guard src.components(separatedBy: store).count == 2 else { return nil }
        let kernel = MLXFast.metalKernel(
            name: (balancedForm ? "qwen4_tail_paired_balanced4" : "qwen4_tail_paired_windows")
                + suffix,
            inputNames: inputs, outputNames: ["y", "y2"],
            source: src.replacingOccurrences(
                of: store,
                with: balancedForm
                    ? "(t < 4u ? y : y2)[(t % 4u) * N + n + channel] = "
                    : "(t < 4u ? y : y2)[(t % 4u) * N + n + lane] = "),
            header: hdr, ensureRowContiguous: true)
        var tpl: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("N", 2048), ("R", balancedForm ? 4 : 2),
        ]
        if interleavedSB { tpl.append(("COMPACT", balancedForm && compactSB ? 1 : 0)) }
        return kernel.prepare(
            template: tpl,
            grid: balancedForm ? (32, 10 * 8, 512) : (32, 9 * 8, 1024),
            threadGroup: balancedForm ? (32, 10, 1) : (32, 9, 1),
            outputShapes: [[1, 4, 2048], [1, 4, 2048]], outputDTypes: [.bfloat16, .bfloat16])
    }

    private static let sbNames = [
        "xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "sb_r", "scores", "gate",
    ]

    private static let packDownSBKernel = MLXFast.metalKernel(
        name: "qwen4_pack_down_sb", inputNames: ["scales", "biases"], outputNames: ["sb"],
        source: """
            const uint i = thread_position_in_grid.x;
            const ushort4 sv = ((const device ushort4*)scales)[i];
            const ushort4 bv = ((const device ushort4*)biases)[i];
            ((device uint4*)sb)[i] = uint4(
                as_type<uint>(ushort2(sv[0], bv[0])), as_type<uint>(ushort2(sv[1], bv[1])),
                as_type<uint>(ushort2(sv[2], bv[2])), as_type<uint>(ushort2(sv[3], bv[3])));
            """,
        header: "using namespace metal;\n", ensureRowContiguous: true)

    private static let downLaneSBHeader: String = {
        let loadFn = tailVecEnabled ? "tail_load_vector" : "dedup_qmv_load_vector"
        return Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + Qwen4ExpLaneSums.header + "\n"
            + downLaneHeader + """

                template <typename T>
                inline float tail_sb4_dot(const thread uint2& w, uint sb, const thread float* xv, float sum) {
                  const ushort2 p = as_type<ushort2>(sb);
                #if QWEN4_MAGIC_DECODE
                  return tail_qdot4(w, xv, float(as_type<T>(p.x)), float(as_type<T>(p.y)), sum);
                #else
                  return dedup_qmv_qdot_bytes<16, 4>((const thread uint8_t*)&w, xv, float(as_type<T>(p.x)), float(as_type<T>(p.y)), sum);
                #endif
                }
                template <typename T, int R, int COMPACT>
                inline T tail_down_lane_sb4(const device T* x, const device uint* w, const device uint* sb_r, uint first, uint lane) {
                  float xv[16]; float sum = 0.0f; uint2 words[R]; uint sb[R];
                  if (COMPACT != 0) sum = \(loadFn)<T, 16, 4>(x + lane * 16u, xv);
                  _Pragma("clang loop unroll(full)")
                  for (uint r = 0; r < R; ++r) {
                    words[r] = uint2(*(const device packed_uint2*)(w + (first + r) * 64u + lane * 2u));
                    sb[r] = sb_r[(first + r) * 8u + (lane >> 2)];
                  }
                  if (COMPACT == 0) sum = \(loadFn)<T, 16, 4>(x + lane * 16u, xv);
                  float acc[R] = {};
                  if (COMPACT != 0) {
                    #pragma clang loop unroll(disable)
                    for (uint r = 0; r < R; ++r) acc[r] = tail_sb4_dot<T>(words[r], sb[r], xv, sum);
                  } else {
                    _Pragma("clang loop unroll(full)")
                    for (uint r = 0; r < R; ++r) acc[r] = tail_sb4_dot<T>(words[r], sb[r], xv, sum);
                  }
                  return T(qwen4_lane_sum<R>(acc, lane));
                }

                """
    }()

    private static func sbTailSource(_ src: String) -> String? {
        let old = "tail_down_lane<T, 4, R>(xr + slot * 512, w_r, s_r, b_r, first, lane);"
        guard src.components(separatedBy: old).count == 2 else { return nil }
        return src.replacingOccurrences(
            of: old,
            with: "tail_down_lane_sb4<T, R, COMPACT>(xr + slot * 512, w_r, sb_r, first, lane);")
    }

    private static let sbParallel: MLXFast.MLXFastKernel? = sbTailSource(parallelLaneSource).map {
        MLXFast.metalKernel(
            name: "qwen4_tail_packed_parallel_sb", inputNames: sbNames, outputNames: ["y"],
            source: $0, header: downLaneSBHeader, ensureRowContiguous: true)
    }
    private static let sbBalanced: MLXFast.MLXFastKernel? = sbTailSource(balancedLaneSource).map {
        MLXFast.metalKernel(
            name: "qwen4_tail_balanced_packed_parallel_sb", inputNames: sbNames, outputNames: ["y"],
            source: $0, header: downLaneSBHeader, ensureRowContiguous: true)
    }
    private static let sbSingleTgpDedupKernel = MLXFast.metalKernel(
        name: "qwen4_tail_tgp_dedup_sb", inputNames: sbNames, outputNames: ["y"],
        source: singleTgpDedupSource.replacingOccurrences(
            of: "sc[r] = float(s_r[g]); bs[r] = float(b_r[g]);",
            with:
                "const ushort2 pair = as_type<ushort2>(sb_r[g]); sc[r] = float(as_type<T>(pair.x)); bs[r] = float(as_type<T>(pair.y));"
        ),
        header: tgpDedupHeader, ensureRowContiguous: true)

    private static func makeSBPlan(_ method: Method, rows: Int) -> Plan? {
        let launch: Launch
        switch method {
        case .balanced4:
            guard let k = sbBalanced else { return nil }
            launch = k.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4), ("COMPACT", 1)],
                grid: (32, 10 * rows, 512), threadGroup: (32, 10, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .parallel, .parallelR2:
            guard let k = sbParallel else { return nil }
            let r = method == .parallelR2 ? 2 : 4
            launch = k.prepare(
                template: [
                    ("T", DType.bfloat16), ("N", 2048), ("R", r), ("COMPACT", r == 4 ? 1 : 0),
                ],
                grid: (32, 9 * rows, 2048 / r), threadGroup: (32, 9, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .tgpDedupU8R2, .tgpDedupU4R2, .tgpDedupU8R1:
            let s = method == .tgpDedupU4R2 ? 4 : 8
            let r = method == .tgpDedupU8R1 ? 1 : 2
            launch = sbSingleTgpDedupKernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("W", rows), ("S", s), ("R", r)],
                grid: (32, s, 2048 / r), threadGroup: (32, s, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        default:
            return nil
        }
        return Plan(
            method: method, compact: nil, launch: launch, stream: .default, interleavedSB: true)
    }

    private static let sb20iNames = [
        "xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "pk_r", "mt_r", "scores", "gate",
    ]

    private static let downLaneSB20iHeader: String = {
        let loadFn = tailVecEnabled ? "tail_load_vector" : "dedup_qmv_load_vector"
        return downLaneSBHeader + "\n" + Qwen4ExpSB20Interleaved.decodeHeader + """

            template <typename T, int R, int COMPACT>
            inline T tail_down_lane_sb20i(const device T* x, const device uint* w, const device uint* pk_r, const device uint* mt_r, uint first, uint lane, uint lut) {
              float xv[16]; float sum = 0.0f; uint2 words[R];
              if (COMPACT != 0) sum = \(loadFn)<T, 16, 4>(x + lane * 16u, xv);
              const uint pw0 = lane < uint(R * 5) ? pk_r[(first + lane / 5u) * 5u + (lane % 5u)] : 0u;
              _Pragma("clang loop unroll(full)")
              for (uint r = 0; r < R; ++r) words[r] = uint2(*(const device packed_uint2*)(w + (first + r) * 64u + lane * 2u));
              if (COMPACT == 0) sum = \(loadFn)<T, 16, 4>(x + lane * 16u, xv);
              float acc[R] = {};
              if (COMPACT != 0) {
                #pragma clang loop unroll(disable)
                for (uint r = 0; r < R; ++r) {
                  const float2 sb = sb20i_row(pw0, r, lane >> 2, lut, mt_r);
            #if QWEN4_MAGIC_DECODE
                  acc[r] = tail_qdot4(words[r], xv, sb.x, sb.y, sum);
            #else
                  acc[r] = dedup_qmv_qdot_bytes<16, 4>((const thread uint8_t*)&words[r], xv, sb.x, sb.y, sum);
            #endif
                }
              } else {
                _Pragma("clang loop unroll(full)")
                for (uint r = 0; r < R; ++r) {
                  const float2 sb = sb20i_row(pw0, r, lane >> 2, lut, mt_r);
            #if QWEN4_MAGIC_DECODE
                  acc[r] = tail_qdot4(words[r], xv, sb.x, sb.y, sum);
            #else
                  acc[r] = dedup_qmv_qdot_bytes<16, 4>((const thread uint8_t*)&words[r], xv, sb.x, sb.y, sum);
            #endif
                }
              }
              return T(qwen4_lane_sum<R>(acc, lane));
            }

            """
    }()

    private static func sb20iTailSource(_ src: String) -> String? {
        let old = "tail_down_lane<T, 4, R>(xr + slot * 512, w_r, s_r, b_r, first, lane);"
        guard src.components(separatedBy: old).count == 2 else { return nil }
        let body = src.replacingOccurrences(
            of: old,
            with:
                "tail_down_lane_sb20i<T, R, COMPACT>(xr + slot * 512, w_r, pk_r, mt_r, first, lane, lut);"
        )
        let anchor = "const uint lane = thread_index_in_simdgroup;"
        guard body.components(separatedBy: anchor).count == 2 else { return nil }
        return body.replacingOccurrences(
            of: anchor, with: anchor + "\nconst uint lut = mt_r[lane];")
    }

    private static let sb20iParallel: MLXFast.MLXFastKernel? = sb20iTailSource(parallelLaneSource)
        .map {
            MLXFast.metalKernel(
                name: "qwen4_tail_packed_parallel_sb20i", inputNames: sb20iNames,
                outputNames: ["y"],
                source: $0, header: downLaneSB20iHeader, ensureRowContiguous: true)
        }
    private static let sb20iBalanced: MLXFast.MLXFastKernel? = sb20iTailSource(balancedLaneSource)
        .map {
            MLXFast.metalKernel(
                name: "qwen4_tail_balanced_packed_parallel_sb20i", inputNames: sb20iNames,
                outputNames: ["y"],
                source: $0, header: downLaneSB20iHeader, ensureRowContiguous: true)
        }
    private static let sb20iSingleTgpDedupKernel = MLXFast.metalKernel(
        name: "qwen4_tail_tgp_dedup_sb20i", inputNames: sb20iNames, outputNames: ["y"],
        source:
            singleTgpDedupSource
            .replacingOccurrences(
                of: "const uint total_items = u_cnt[0] + 1u;",
                with: "const uint total_items = u_cnt[0] + 1u;\nconst uint lut = mt_r[lane];"
            )
            .replacingOccurrences(
                of: "sc[r] = float(s_r[g]); bs[r] = float(b_r[g]);",
                with:
                    "const float2 sb_v = sb20i_load_f(pk_r, mt_r, size_t(first + uint(r)), lane >> 2, lut); sc[r] = sb_v.x; bs[r] = sb_v.y;"
            ),
        header: tgpDedupHeader + "\n" + Qwen4ExpSB20Interleaved.decodeHeader,
        ensureRowContiguous: true)

    private static func makeSB20iPlan(_ method: Method, rows: Int) -> Plan? {
        let launch: Launch
        switch method {
        case .balanced4:
            guard let k = sb20iBalanced else { return nil }
            launch = k.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4), ("COMPACT", 1)],
                grid: (32, 10 * rows, 512), threadGroup: (32, 10, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .parallel, .parallelR2:
            guard let k = sb20iParallel else { return nil }
            let r = method == .parallelR2 ? 2 : 4
            launch = k.prepare(
                template: [
                    ("T", DType.bfloat16), ("N", 2048), ("R", r), ("COMPACT", r == 4 ? 1 : 0),
                ],
                grid: (32, 9 * rows, 2048 / r), threadGroup: (32, 9, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .tgpDedupU8R2, .tgpDedupU4R2, .tgpDedupU8R1:
            let s = method == .tgpDedupU4R2 ? 4 : 8
            let r = method == .tgpDedupU8R1 ? 1 : 2
            launch = sb20iSingleTgpDedupKernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("W", rows), ("S", s), ("R", r)],
                grid: (32, s, 2048 / r), threadGroup: (32, s, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        default:
            return nil
        }
        return Plan(method: method, compact: nil, launch: launch, stream: .default, sb20i: true)
    }

    private static func makePackedPlan(_ method: Method, rows: Int) -> Plan? {
        let launch: Launch
        switch method {
        case .balanced4:
            guard let kernel = packedBalanced else { return nil }
            launch = kernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4)],
                grid: (32, 10 * rows, 512), threadGroup: (32, 10, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .parallel, .parallelR2:
            guard let kernel = packedParallel else { return nil }
            let r = method == .parallelR2 ? 2 : 4
            launch = kernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", r)],
                grid: (32, 9 * rows, 2048 / r), threadGroup: (32, 9, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        default:
            return nil
        }
        return Plan(method: method, compact: nil, launch: launch, stream: .default, packed: true)
    }

    private static func makePlan(_ method: Method, rows: Int) -> Plan {
        var compact: Launch?
        let launch: Launch
        switch method {
        case .balanced4:
            launch = balanced.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4)],
                grid: (32, 10 * rows, 512), threadGroup: (32, 10, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .parallel, .parallelR2:
            let r = method == .parallelR2 ? 2 : 4
            launch = parallel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", r)],
                grid: (32, 9 * rows, 2048 / r), threadGroup: (32, 9, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .split, .splitR2:
            let r = method == .splitR2 ? 2 : 4
            launch = split.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("W", rows), ("R", r)],
                grid: (32, 2 * (1 + 8 * rows), 2048 / (2 * r)), threadGroup: (32, 2, 1),
                outputShapes: [[rows, 2048], [rows, 8, 2048]],
                outputDTypes: [.bfloat16, .bfloat16])
        case .dedup4, .dedup2:
            let r = method == .dedup2 ? 2 : 4
            compact = compactKernel.prepare(
                template: [("W", rows)],
                grid: (32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows * 8], [rows * 8], [1]],
                outputDTypes: [.uint32, .uint32, .uint32])
            launch = dedupKernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("W", rows), ("R", r)],
                grid: (32, 2 * (1 + 8 * rows), 2048 / (2 * r)), threadGroup: (32, 2, 1),
                outputShapes: [[rows, 2048], [rows, 8, 2048]],
                outputDTypes: [.bfloat16, .bfloat16])
        case .tgpDedupU8R2, .tgpDedupU4R2, .tgpDedupU8R1:
            let s = method == .tgpDedupU4R2 ? 4 : 8
            let r = method == .tgpDedupU8R1 ? 1 : 2
            launch = singleTgpDedupKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("N", 2048), ("W", rows), ("S", s), ("R", r),
                ],
                grid: (32, s, 2048 / r), threadGroup: (32, s, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        }
        return Plan(method: method, compact: compact, launch: launch, stream: .default)
    }

    // Two packed words per lane. Reuse dec6306d's exact QMV helpers for both
    // projections. In particular the 4-bit down path keeps four-term BF16
    // sums before widening, unlike the routed gate/up projection.
    private static let downHeader =
        Qwen4ExpMagicDecode.define + """
            static_assert(alignof(packed_uint2) == 4, "packed weights need scalar alignment");

            #if QWEN4_MAGIC_DECODE
            // `dedup_qmv_qdot_bytes<16, 4>`: the same four 16-bit words (little endian, as
            // the byte form built them), masks, products and sums; the decode is exact
            // (`qwen4_magic_u`) and the words are not rebuilt from bytes.
            inline float tail_qdot4(
                const thread uint2& packed, const thread float* xt, float scale, float bias,
                float sum) {
              const ushort4 ws = as_type<ushort4>(packed);
              float accum = 0.0f;
              for (int i = 0; i < 4; ++i) {
                accum +=
                    (xt[4 * i] * qwen4_magic_u(uint(ws[i]) & 0x000fu)
                     + xt[4 * i + 1] * qwen4_magic_u(uint(ws[i]) & 0x00f0u)
                     + xt[4 * i + 2] * qwen4_magic_u(uint(ws[i]) & 0x0f00u)
                     + xt[4 * i + 3] * qwen4_magic_u(uint(ws[i]) & 0xf000u));
              }
              return scale * accum + sum * bias;
            }
            #endif

            template <typename T, int BITS, int ROWS, int R>
            inline void tail_down(
                const device T* x, const device uint* w, const device T* scales,
                const device T* biases, uint first, uint lane, thread vec<T, R>* out) {
              constexpr int VPT = 64 / BITS;
              constexpr int GS = BITS == 4 ? 64 : 128;
              float acc[ROWS][R] = {};
              #pragma unroll
              for (uint col = 0; col < 512; col += 32 * VPT) {
                uint2 words[R];
                float s[R], b[R];
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                  const uint p = (first + r) * (512 * BITS / 32) + col * BITS / 32 + lane * 2;
                  const uint g = (first + r) * (512 / GS) + (col + lane * VPT) / GS;
                  words[r] = uint2(*(const device packed_uint2*)(w + p));
                  s[r] = float(scales[g]);
                  b[r] = float(biases[g]);
                }
                #pragma unroll
                for (uint t = 0; t < ROWS; ++t) {
                  float xv[VPT];
                  const float sum = dedup_qmv_load_vector<T, VPT, BITS>(
                      x + t * 512 + col + lane * VPT, xv);
                  #pragma unroll
                  for (uint r = 0; r < R; ++r) {
            #if QWEN4_MAGIC_DECODE
                    if constexpr (BITS == 4) {
                      acc[t][r] += tail_qdot4(words[r], xv, s[r], b[r], sum);
                    } else {
                      acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                          (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
                    }
            #else
                    acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                        (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
            #endif
                  }
                }
              }
              #pragma unroll
              for (uint t = 0; t < ROWS; ++t) {
                #pragma unroll
                for (uint r = 0; r < R; ++r) out[t][r] = T(simd_sum(acc[t][r]));
              }
            }
            """

    private static let downLaneHeader: String = {
        let base =
            Qwen4ExpMagicDecode.define + """
                static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                              "packed loads need scalar alignment");

                #if QWEN4_MAGIC_DECODE
                // `dedup_qmv_qdot_bytes<16, 4>`: the same four 16-bit words (little endian, as
                // the byte form built them), masks, products and sums; the decode is exact
                // (`qwen4_magic_u`) and the words are not rebuilt from bytes.
                inline float tail_qdot4(
                    const thread uint2& packed, const thread float* xt, float scale, float bias,
                    float sum) {
                  const ushort4 ws = as_type<ushort4>(packed);
                  float accum = 0.0f;
                  for (int i = 0; i < 4; ++i) {
                    accum +=
                        (xt[4 * i] * qwen4_magic_u(uint(ws[i]) & 0x000fu)
                         + xt[4 * i + 1] * qwen4_magic_u(uint(ws[i]) & 0x00f0u)
                         + xt[4 * i + 2] * qwen4_magic_u(uint(ws[i]) & 0x0f00u)
                         + xt[4 * i + 3] * qwen4_magic_u(uint(ws[i]) & 0xf000u));
                  }
                  return scale * accum + sum * bias;
                }
                #endif

                """
        guard tailVecEnabled else {
            return base + """
                template <typename T, int BITS, int R>
                inline T tail_down_lane(
                    const device T* x, const device uint* w, const device T* scales,
                    const device T* biases, uint first, uint lane) {
                  constexpr int VPT = 64 / BITS;
                  constexpr int GS = BITS == 4 ? 64 : 128;
                  float acc[R] = {};
                  #pragma unroll
                  for (uint col = 0; col < 512; col += 32 * VPT) {
                    uint2 words[R];
                    float s[R], b[R];
                    #pragma unroll
                    for (uint r = 0; r < R; ++r) {
                      const uint p = (first + r) * (512 * BITS / 32) + col * BITS / 32 + lane * 2;
                      const uint g = (first + r) * (512 / GS) + (col + lane * VPT) / GS;
                      words[r] = uint2(*(const device packed_uint2*)(w + p));
                      s[r] = float(scales[g]);
                      b[r] = float(biases[g]);
                    }
                    float xv[VPT];
                    const float sum = dedup_qmv_load_vector<T, VPT, BITS>(
                        x + col + lane * VPT, xv);
                    #pragma unroll
                    for (uint r = 0; r < R; ++r) {
                #if QWEN4_MAGIC_DECODE
                      if constexpr (BITS == 4) {
                        acc[r] += tail_qdot4(words[r], xv, s[r], b[r], sum);
                      } else {
                        acc[r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                            (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
                      }
                #else
                      acc[r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                          (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
                #endif
                    }
                  }
                  return T(qwen4_lane_sum<R>(acc, lane));
                }
                """
        }
        return base + """
            template <typename T, int VPT, int BITS>
            inline float tail_load_vector(const device T* x, thread float* xt) {
              float sum = 0.0f;
              const device packed_ushort4* xa = (const device packed_ushort4*)x;
              if constexpr (BITS == 4) {
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < VPT / 4; ++j) {
                  const vec<T, 4> vx = as_type<vec<T, 4>>(ushort4(xa[j]));
                  const T s4 = ((vx[0] + vx[1]) + vx[2]) + vx[3];
                  sum += float(s4);
                  xt[4 * j] = float(vx[0]);
                  xt[4 * j + 1] = float(vx[1]) / 16.0f;
                  xt[4 * j + 2] = float(vx[2]) / 256.0f;
                  xt[4 * j + 3] = float(vx[3]) / 4096.0f;
                }
              } else {
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < VPT / 4; ++j) {
                  const float4 vx = float4(as_type<vec<T, 4>>(ushort4(xa[j])));
                  sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
                  xt[4 * j] = vx[0];
                  xt[4 * j + 1] = vx[1];
                  xt[4 * j + 2] = vx[2];
                  xt[4 * j + 3] = vx[3];
                }
              }
              return sum;
            }

            inline float tail_qdot8(
                const thread uint2& packed, const thread float* xt, float scale, float bias,
                float sum) {
              const half4 lo = half4(as_type<uchar4>(packed.x));
              const half4 hi = half4(as_type<uchar4>(packed.y));
              float accum = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 4; ++i) accum += xt[i] * float(lo[i]);
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 4; ++i) accum += xt[4 + i] * float(hi[i]);
              return scale * accum + sum * bias;
            }

            template <typename T, int BITS, int R>
            inline T tail_down_lane(
                const device T* x, const device uint* w, const device T* scales,
                const device T* biases, uint first, uint lane) {
              constexpr int VPT = 64 / BITS;
              constexpr int GS = BITS == 4 ? 64 : 128;
              float acc[R] = {};
              if constexpr (BITS == 8) {
                uint2 w0[R], w1[R];
                T s0[R], b0[R], s1[R], b1[R];
                _Pragma("clang loop unroll(full)")
                for (uint r = 0; r < R; ++r) {
                  const uint p0 = (first + r) * 128u + lane * 2u;
                  const uint g0 = (first + r) * 4u + (lane >> 4);
                  w0[r] = uint2(*(const device packed_uint2*)(w + p0));
                  s0[r] = scales[g0];
                  b0[r] = biases[g0];
                  w1[r] = uint2(*(const device packed_uint2*)(w + p0 + 64u));
                  s1[r] = scales[g0 + 2u];
                  b1[r] = biases[g0 + 2u];
                }
                float xv0[8], xv1[8];
                const float sum0 = tail_load_vector<T, 8, 8>(x + lane * 8u, xv0);
                const float sum1 = tail_load_vector<T, 8, 8>(x + 256u + lane * 8u, xv1);
                _Pragma("clang loop unroll(full)")
                for (uint r = 0; r < R; ++r) {
                  acc[r] += tail_qdot8(w0[r], xv0, float(s0[r]), float(b0[r]), sum0);
                  acc[r] += tail_qdot8(w1[r], xv1, float(s1[r]), float(b1[r]), sum1);
                }
              } else {
                #pragma unroll
                for (uint col = 0; col < 512; col += 32 * VPT) {
                  uint2 words[R];
                  float s[R], b[R];
                  #pragma unroll
                  for (uint r = 0; r < R; ++r) {
                    const uint p = (first + r) * (512 * BITS / 32) + col * BITS / 32 + lane * 2;
                    const uint g = (first + r) * (512 / GS) + (col + lane * VPT) / GS;
                    words[r] = uint2(*(const device packed_uint2*)(w + p));
                    s[r] = float(scales[g]);
                    b[r] = float(biases[g]);
                  }
                  float xv[VPT];
                  const float sum = tail_load_vector<T, VPT, BITS>(
                      x + col + lane * VPT, xv);
                  #pragma unroll
                  for (uint r = 0; r < R; ++r) {
            #if QWEN4_MAGIC_DECODE
                    acc[r] += tail_qdot4(words[r], xv, s[r], b[r], sum);
            #else
                    acc[r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                        (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
            #endif
                  }
                }
              }
              return T(qwen4_lane_sum<R>(acc, lane));
            }
            """
    }()

    private static let parallelLaneSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        alignas(16) threadgroup T products[8 * R];
        T value;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          value = tail_down_lane<T, 4, R>(xr + slot * 512, w_r, s_r, b_r, first, lane);
          if (lane < R) products[sg * R + lane] = T(float(value) * float(scores[slot]));
        } else {
          value = tail_down_lane<T, 8, R>(xs + t * 512, w_s, s_s, b_s, n, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 8 && lane < R) {
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + lane]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * value;
          y[t * N + n + lane] = acc + weighted;
        }
        \(KernelScratch.clear("products"))
        """

    private static let balancedLaneSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        alignas(16) threadgroup T products[8 * R];
        T value;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          value = tail_down_lane<T, 4, R>(xr + slot * 512, w_r, s_r, b_r, first, lane);
          if (lane < R) products[sg * R + lane] = T(float(value) * float(scores[slot]));
        } else {
          value = tail_down_lane<T, 8, 2>(xs + t * 512, w_s, s_s, b_s, n + 2 * (sg - 8), lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 8 && lane < 2) {
          const uint channel = 2 * (sg - 8) + lane;
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + channel]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * value;
          y[t * N + n + channel] = acc + weighted;
        }
        \(KernelScratch.clear("products"))
        """

    private static let balancedSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        alignas(16) threadgroup T products[8 * R];
        vec<T, R> quad;
        vec<T, 2> sharedPair;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          tail_down<T, 4, 1, R>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);
          if (lane < R) products[sg * R + lane] = T(float(quad[lane]) * float(scores[slot]));
        } else {
          tail_down<T, 8, 1, 2>(xs + t * 512, w_s, s_s, b_s, n + 2 * (sg - 8), lane, &sharedPair);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 8 && lane < 2) {
          const uint channel = 2 * (sg - 8) + lane;
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + channel]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * sharedPair[lane];
          y[t * N + n + channel] = acc + weighted;
        }
        \(KernelScratch.clear("products"))
        """

    // Round and weight each routed result in its producing SIMD group. Only
    // those products cross the barrier. The shared group keeps its projection
    // in registers and performs the eight sequential BF16 additions.
    private static let parallelSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        alignas(16) threadgroup T products[8 * R];
        vec<T, R> quad;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          tail_down<T, 4, 1, R>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);
          if (lane < R) products[sg * R + lane] = T(float(quad[lane]) * float(scores[slot]));
        } else {
          tail_down<T, 8, 1, R>(xs + t * 512, w_s, s_s, b_s, n, lane, &quad);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 8 && lane < R) {
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + lane]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * quad[lane];
          y[t * N + n + lane] = acc + weighted;
        }
        \(KernelScratch.clear("products"))
        """

    // One shared task for all rows, then one independent task per routed
    // slot. Adjacent groups visit the same channel tile across the window.
    private static let splitSource = """
        const uint job = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * (2 * R)
            + simdgroup_index_in_threadgroup * R;
        const uint lane = thread_index_in_simdgroup;
        if (job == 0) {
          vec<T, R> shared[W];
          tail_down<T, 8, W, R>(xs, w_s, s_s, b_s, n, lane, shared);
          if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < W; ++t) *(device vec<T, R>*)(ys + t * N + n) = shared[t];
          }
        } else {
          const uint slot = job - 1;
          const uint first = idx[slot] * N + n;
          vec<T, R> quad;
          tail_down<T, 4, 1, R>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);
          if (lane == 0) *(device vec<T, R>*)(yr + slot * N + n) = quad;
        }
        """

    // Single-SIMD-group compaction of `idx [W, 8]` into unique experts + slot bitmasks.
    private static let compactSource = """
        constexpr uint total = W * 8;
        static_assert(total <= 32, "one lane per slot");
        const uint lane = thread_index_in_simdgroup;
        const uint e = lane < total ? idx[lane] : 0xFFFFFFFFu;
        uint mask = 0u;
        bool first = lane < total;
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < total; ++j) {
          const bool match = simd_shuffle(e, j) == e;
          first = first && !(match && uint(j) < lane);
          mask |= match ? (1u << uint(j)) : 0u;
        }
        const uint index = simd_prefix_exclusive_sum(uint(first));
        if (first) {
          u_expert[index] = e;
          u_slot_mask[index] = mask;
        }
        if (lane == 31u) {
          u_count[0] = index + uint(first);
        }
        """

    // Stream each unique routed expert's 4-bit w2 weights ONCE across all slots
    // in `u_slot_mask[u]` (K=512 fits in a single 32*16 lane tile).
    private static let dedupSource = """
        const uint job = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * (2 * R)
            + simdgroup_index_in_threadgroup * R;
        const uint lane = thread_index_in_simdgroup;
        if (job == 0) {
          vec<T, R> shared[W];
          tail_down<T, 8, W, R>(xs, w_s, s_s, b_s, n, lane, shared);
          if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < W; ++t) *(device vec<T, R>*)(ys + t * N + n) = shared[t];
          }
          return;
        }
        const uint u = job - 1;
        if (u >= u_count[0]) return;
        const uint first = u_expert[u] * N + n;
        uint2 words[R];
        float s[R], b[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          const uint p = (first + r) * 64 + lane * 2;
          const uint g = (first + r) * 8 + lane / 4;
          words[r] = uint2(*(const device packed_uint2*)(w_r + p));
          s[r] = float(s_r[g]);
          b[r] = float(b_r[g]);
        }
        uint mask = u_slot_mask[u];
        while (mask != 0u) {
          const uint slot = ctz(mask);
          mask &= mask - 1u;
          float xv[16];
          const float sum = dedup_qmv_load_vector<T, 16, 4>(
              xr + slot * 512 + lane * 16, xv);
          vec<T, R> out;
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            float acc = 0.0f;
        #if QWEN4_MAGIC_DECODE
            acc += tail_qdot4(words[r], xv, s[r], b[r], sum);
        #else
            acc += dedup_qmv_qdot_bytes<16, 4>(
                (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
        #endif
            out[r] = T(simd_sum(acc));
          }
          if (lane == 0) *(device vec<T, R>*)(yr + slot * N + n) = out;
        }
        """

    private static let tgpDedupHeader: String =
        Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + Qwen4ExpLaneSums.header + "\n"
        + Qwen4ExpMagicDecode.define + """
            static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2, "align");
            inline void tail_unpack4_half(uint2 packed, thread half4* hw) {
              const ushort4 ws = as_type<ushort4>(packed);
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
            #if QWEN4_MAGIC_DECODE
                hw[j] = half4(half(qwen4_magic_u(uint(ws[j]) & 0xfu)), half(qwen4_magic_u(uint(ws[j]) & 0xf0u)),
                              half(qwen4_magic_u(uint(ws[j]) & 0xf00u)), half(qwen4_magic_u(uint(ws[j]) & 0xf000u)));
            #else
                hw[j] = half4(half(uint(ws[j]) & 0xfu), half(uint(ws[j]) & 0xf0u),
                              half(uint(ws[j]) & 0xf00u), half(uint(ws[j]) & 0xf000u));
            #endif
              }
            }
            template <typename T, int R>
            inline T tail_routed4_dot_half(
                const device T* xp, const thread half4 (*hw)[4], const thread float* sc, const thread float* bs, uint lane) {
              const device packed_ushort4* xa = (const device packed_ushort4*)xp;
              float sum = 0.0f, ag[R] = {};
              _Pragma("clang loop unroll(disable)")
              for (int j = 0; j < 4; ++j) {
                const vec<T, 4> vx = as_type<vec<T, 4>>(ushort4(xa[j]));
                sum += float(((vx[0] + vx[1]) + vx[2]) + vx[3]);
                const float x0 = float(vx[0]), x1 = float(vx[1]) / 16.0f, x2 = float(vx[2]) / 256.0f, x3 = float(vx[3]) / 4096.0f;
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < R; ++r) {
                  const half4 w = hw[r][j];
                  ag[r] += (x0 * float(w[0]) + x1 * float(w[1]) + x2 * float(w[2]) + x3 * float(w[3]));
                }
              }
              float acc[R] = {};
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) acc[r] += sc[r] * ag[r] + sum * bs[r];
              return T(qwen4_lane_sum<R>(acc, lane));
            }
            template <typename T, int R>
            inline void tail_shared8_blk(
                const device T* xp, const thread half4* lo, const thread half4* hi,
                const thread T* sc, const thread T* bs, thread float* acc) {
              const device packed_ushort4* xa = (const device packed_ushort4*)xp;
              const float4 v0 = float4(as_type<vec<T, 4>>(ushort4(xa[0]))), v1 = float4(as_type<vec<T, 4>>(ushort4(xa[1])));
              float sum = 0.0f;
              sum += v0[0]; sum += v0[1]; sum += v0[2]; sum += v0[3];
              sum += v1[0]; sum += v1[1]; sum += v1[2]; sum += v1[3];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                float d = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) d += v0[i] * float(lo[r][i]);
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) d += v1[i] * float(hi[r][i]);
                acc[r] += float(sc[r]) * d + sum * float(bs[r]);
              }
            }
            template <typename T, int R, int W>
            inline void tail_shared8_unpack_once(
                const device T* xs, const device uint* w_s, const device T* s_s, const device T* b_s,
                uint row0, uint lane, threadgroup T* shared_val) {
              half4 lo0[R], hi0[R], lo1[R], hi1[R];
              T s0[R], b0[R], s1[R], b1[R];
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                const uint row = row0 + uint(r), p0 = row * 128u + lane * 2u, g0 = row * 4u + (lane >> 4);
                const uint2 pw0 = uint2(*(const device packed_uint2*)(w_s + p0)), pw1 = uint2(*(const device packed_uint2*)(w_s + p0 + 64u));
                lo0[r] = half4(as_type<uchar4>(pw0.x)); hi0[r] = half4(as_type<uchar4>(pw0.y));
                lo1[r] = half4(as_type<uchar4>(pw1.x)); hi1[r] = half4(as_type<uchar4>(pw1.y));
                s0[r] = s_s[g0]; b0[r] = b_s[g0]; s1[r] = s_s[g0 + 2u]; b1[r] = b_s[g0 + 2u];
              }
              #pragma clang loop unroll(disable)
              for (int t = 0; t < W; ++t) {
                float acc[R] = {};
                const device T* xt = xs + uint(t) * 512u + lane * 8u;
                tail_shared8_blk<T, R>(xt, lo0, hi0, s0, b0, acc);
                tail_shared8_blk<T, R>(xt + 256u, lo1, hi1, s1, b1, acc);
                const T sval = T(qwen4_lane_sum<R>(acc, lane));
                if (lane < uint(R)) shared_val[uint(t) * uint(R) + lane] = sval;
              }
            }

            """

    private static func tgpDedupSource(
        preamble: String, w: String, uLoad: String, slotPop: String, store: String
    ) -> String {
        """
        const uint n = threadgroup_position_in_grid.z * uint(R);
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        alignas(16) threadgroup T slot_val[\(w) * 8 * R];
        alignas(16) threadgroup T shared_val[\(w) * R];
        \(preamble)
        uint base = 0u, phase = 0u;
        #pragma clang loop unroll(disable)
        while (base < total_items) {
          const uint item = base + ((phase & 1u) == 0u ? sg : (uint(S) - 1u - sg));
          base += uint(S); phase += 1u;
          if (item >= total_items) break;
          if (item == 0u) {
            tail_shared8_unpack_once<T, R, \(w)>(xs, w_s, s_s, b_s, n, lane, shared_val);
          } else {
            const uint u = item - 1u;
            \(uLoad)
            const uint first = eid * N + n;
            float sc[R], bs[R]; half4 hw[R][4];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < R; ++r) {
              const uint p = (first + uint(r)) * 64u + lane * 2u, g = (first + uint(r)) * 8u + (lane >> 2);
              tail_unpack4_half(uint2(*(const device packed_uint2*)(w_r + p)), hw[r]);
              sc[r] = float(s_r[g]); bs[r] = float(b_r[g]);
            }
            while (rem != 0u) {
              \(slotPop)
              const T val = tail_routed4_dot_half<T, R>(xr + slot * 512u + lane * 16u, hw, sc, bs, lane);
              if (lane < uint(R)) slot_val[slot * uint(R) + lane] = T(float(val) * float(scores[slot]));
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < uint(\(w) * R)) {
          const uint t = lane / uint(R), r = lane % uint(R);
          T acc = T(0.0f);
          _Pragma("clang loop unroll(full)")
          for (uint k = 0u; k < 8u; ++k) acc = T(float(acc) + float(slot_val[(t * 8u + k) * uint(R) + r]));
          const T weighted = DedupSharedSigmoid()(gate[t]) * shared_val[t * uint(R) + r];
          \(store) = acc + weighted;
        }
        \(KernelScratch.clear("slot_val shared_val"))
        """
    }

    // One group owns two output coordinates for all three requests. Consume
    // the front's token mask and rank nibbles directly, including slots 32...47.
    // The existing reducer always adds the eight contributions in router order.
    private static let batchDownKernel = MLXFast.metalKernel(
        name: "qwen4_b3_expert_down",
        inputNames: [
            "xs", "w_s", "s_s", "b_s", "xr", "u_info", "u_ranks", "u_count",
            "w_r", "s_r", "b_r", "scores", "gate",
        ],
        outputNames: ["y"],
        source: tgpDedupSource(
            preamble: """
                static_assert((W == 3 || W == 6) && W * R <= 32, "B3 down geometry");
                const uint total_items = u_count[0] + 1u;
                """, w: "W",
            uLoad: """
                const uint info = u_info[u], eid = info & 255u, ranks = u_ranks[u];
                uint rem = (info >> 8u) & 255u;
                """,
            slotPop: """
                const uint tok = ctz(rem);
                rem &= rem - 1u;
                const uint slot = tok * 8u + ((ranks >> (4u * tok)) & 15u);
                """,
            store: "y[t * N + n + r]"),
        header: tgpDedupHeader, ensureRowContiguous: true)

    static func batchDownLaunch(rows: Int) -> MLXFast.MLXFastKernel.Launch? {
        guard Qwen4ExpBatchExpertFront.downEnabled, rows == 3 || rows == 6,
            allowed, Qwen4ExpLaneSums.on("tail"), Qwen4ExpAffineQMV.canRunBatchExpertFront
        else { return nil }
        return batchDownKernel.prepare(
            template: [("T", DType.bfloat16), ("N", 2048), ("W", rows), ("S", 8), ("R", 2)],
            grid: (32, 8, 1024), threadGroup: (32, 8, 1),
            outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
    }

    func batchDown(
        _ xs: MLXArray, front: Qwen4ExpExpertFront.Output, routes: Qwen4ExpBatchExpertFront.Routes
    ) -> MLXArray? {
        guard rows == routes.rows, Self.allowed, Qwen4ExpAffineQMV.canRunBatchExpertFront,
            validBanks, xs.dtype == .bfloat16, xs.shape == [3, rows / 3, 512],
            front.routed.dtype == .bfloat16, front.routed.shape == [rows * 8, 512],
            front.scores.dtype == .bfloat16, front.scores.shape == [rows, 8],
            front.gateLogit.dtype == .bfloat16, front.gateLogit.shape == [3, rows / 3, 1],
            let y = routes.launch([
                xs, shared.weight, shared.scales, shared.biases, front.routed,
                routes.info, routes.ranks, routes.count,
                routed.weight, routed.scales, routed.biases, front.scores, front.gateLogit,
            ]).first
        else { return nil }
        Qwen4ExpAffineQMVInvocation.recordGatherNative()
        return y
    }

    private static let singleTgpDedupSource: String =
        tgpDedupSource(
            preamble: """
                constexpr uint TOTAL = uint(W) * 8u;
                static_assert(TOTAL <= 32u, "one SG compacts W*8 slots");
                alignas(16) threadgroup uint u_exp[32];
                alignas(16) threadgroup uint u_mask[32];
                alignas(16) threadgroup uint u_cnt[1];
                if (sg == 0u) {
                  const uint e = lane < TOTAL ? idx[lane] : 0xFFFFFFFFu;
                  uint mask = 0u; bool first = lane < TOTAL;
                  _Pragma("clang loop unroll(full)")
                  for (ushort j = 0; j < TOTAL; ++j) {
                    const bool match = simd_shuffle(e, j) == e;
                    first = first && !(match && uint(j) < lane);
                    mask |= match ? (1u << uint(j)) : 0u;
                  }
                  const uint o = simd_prefix_exclusive_sum(uint(first));
                  if (first) { u_exp[o] = e; u_mask[o] = mask; }
                  if (lane == 31u) u_cnt[0] = o + uint(first);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint total_items = u_cnt[0] + 1u;
                """,
            w: "W", uLoad: "const uint eid = u_exp[u]; uint rem = u_mask[u];",
            slotPop: "const uint slot = ctz(rem); rem &= rem - 1u;",
            store: "y[t * N + n + r]") + KernelScratch.clear("u_exp u_mask u_cnt", barrier: false)

    private static let singleTgpDedupKernel = MLXFast.metalKernel(
        name: "qwen4_tail_tgp_dedup",
        inputNames: names + ["scores", "gate"], outputNames: ["y"],
        source: singleTgpDedupSource,
        header: tgpDedupHeader, ensureRowContiguous: true)
}
