// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Zero-barrier, zero-threadgroup-memory multi-projection 8-bit group-64 affine
// QMV fold for K = 2048 decode/verify windows:
//   - USED = 2 (`[8192, 2048]` PLE `keyProj` + `valueProj`, W = 1...4)
//   - USED = 4 (`[8192, 512, 512, 128]` / `[8192, 512, 512, 640]` QSA, W = 2...4)
//
// Uses `Qwen4ExpVerifyTile8`'s `packed_uint2` weight load, `half4(uchar4)` byte
// expansion, `packed_ushort4` activation load, 32-lane `(scale, bias)`
// `simd_shuffle` strip with per-bank `min(start, n_size - ROWS)` clamping, and
// `Qwen4ExpLaneSums` butterfly reductions (`DARKBLOOM_QWEN4_LANE_SUMS`).
// Arithmetic matches 1-row `Qwen4ExpAffineQMV` bit-for-bit (`uint16` verified).
// Kill switch: `DARKBLOOM_QWEN4_VERIFY_FOLD8=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpVerifyFold8 {
    static let environmentKey = "DARKBLOOM_QWEN4_VERIFY_FOLD8"
    static let rowsEnvironmentKey = "DARKBLOOM_QWEN4_VERIFY_FOLD8_ROWS"
    static let supportedInputDim = 2_048
    static let supportedBits = 8
    static let supportedGroupSize = 64

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Pair QSA `[8192, 512, 512, 128]` across lockstep windows (`TC=8, ROWS=2`).
    /// Kill switch: `DARKBLOOM_QWEN4_PAIR_QSA=0`.
    static let pairQSAEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PAIR_QSA"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let rowsOverride: Int? = {
        guard let raw = Qwen4ExpEnvironment.snapshot[rowsEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            let v = Int(raw), v == 3 || v == 4
        else { return nil }
        return v
    }()

    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledInProcess }

    /// Weight rows per SIMD group for the paired eight-row launch: 3 reads
    /// each eight-token activation strip for three rows instead of two (the
    /// same per-row arithmetic). `DARKBLOOM_QWEN4_VERIFY_FOLD8_PAIR_ROWS=2`
    /// keeps two rows.
    static let pairRows: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_FOLD8_PAIR_ROWS"]?
            .trimmingCharacters(in: .whitespaces)
        return raw == "2" ? 2 : 3
    }()

    private static let pairRowsForced: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_FOLD8_PAIR_ROWS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return !raw.isEmpty
    }()

    /// Single-callsite 1-copy pointer-select compact kernels (3.7-5.7x smaller code,
    /// -17 to -26 GPR, 0 B spill on `applegpu_g17s`), 0-ULP bit-checked & cold-DRAM raced.
    /// Env: `DARKBLOOM_QWEN4_VERIFY_FOLD8_COMPACT=0|race|force|u0|u1|r2u0`.
    static let compactMode: (enabled: Bool, force: String?) = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_VERIFY_FOLD8_COMPACT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r.isEmpty || ["0", "false", "off", "no"].contains(r) { return (false, nil) }
        if ["1", "true", "on", "yes", "auto", "race"].contains(r) { return (true, nil) }
        return (true, r)
    }()

    static func rowsPerSimdgroup(for tokenRows: Int) -> Int {
        if tokenRows == 8 { return pairRows }
        return rowsOverride ?? (tokenRows <= 2 ? 4 : 3)
    }

    private struct VerdictKey: Hashable {
        let sizes: [Int]
        let tokenRows: Int
        let rowsPerSG: Int
    }

    private struct Choice {
        let rows: Int
        /// 0 = stock, 1 = compact u1 (`unroll(full)` t), 2 = compact u0 (`unroll(disable)` t).
        let variant: Int
    }

    private struct MetaKey: Hashable {
        let sizes: [Int]
        let rowsPerSG: Int
    }

    private struct LaunchKey: Hashable {
        let sizes: [Int]
        let tokenRows: Int
        let rowsPerSG: Int
        let variant: Int
        let leading: [Int]
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [VerdictKey: Choice?] = [:]
    nonisolated(unsafe) private static var metaCache: [MetaKey: (meta: MLXArray, totalTiles: Int)] = [:]
    nonisolated(unsafe) private static var launchCache: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    /// Fused 2-bank projection for PLE `keyProj` + `valueProj` at `W = 1...4`.
    static func projectPair(
        _ x: MLXArray, _ first: Linear, _ second: Linear
    ) -> (MLXArray, MLXArray)? {
        guard isEnabled,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMV.isEnabled(),
            x.ndim >= 2, x.dtype == .bfloat16, x.dim(-1) == supportedInputDim
        else { return nil }
        let rows = x.size / supportedInputDim
        guard (1 ... 4).contains(rows),
            let p0 = Qwen4ExpMoEDecodeFolds.qmvPacking(first, rows: rows),
            let p1 = Qwen4ExpMoEDecodeFolds.qmvPacking(second, rows: rows),
            let out = projectPacked(x, [p0, p1], rows: rows, requireTileFlag: false),
            out.count == 2
        else { return nil }
        return (out[0], out[1])
    }

    /// Multi-bank (`2` or `4`) projection for already-unpacked `Qwen4ExpTileProjection`s.
    static func projectPacked(
        _ x: MLXArray, _ projections: [Qwen4ExpTileProjection], rows: Int,
        requireTileFlag: Bool = true
    ) -> [MLXArray]? {
        let used = projections.count
        guard isEnabled,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            !requireTileFlag || Qwen4ExpTileQMV.enabledInProcess,
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMV.isEnabled(),
            x.ndim >= 2, x.dtype == .bfloat16, x.dim(-1) == supportedInputDim,
            x.size == rows * supportedInputDim,
            (used == 2 && (1 ... 4).contains(rows))
                || (used == 4 && ((2 ... 4).contains(rows) || rows == 8))
        else { return nil }
        let r = rowsPerSimdgroup(for: rows)
        guard validate(projections, minRows: r) else { return nil }
        let sizes = projections.map { $0.weight.dim(0) }
        let vKey = VerdictKey(sizes: sizes, tokenRows: rows, rowsPerSG: r)
        guard let choice = ensureVerdict(key: vKey, projections: projections, when: "first use") else {
            return nil
        }
        let leading = Array(x.shape.dropLast())
        return dispatch(
            x: x, projections: projections, sizes: sizes, tokenRows: rows, rowsPerSG: choice.rows,
            variant: choice.variant, leading: leading)
    }

    /// Load-time `0-ULP` `.uint16` self-check across requested widths.
    @discardableResult
    static func preCheck(_ linears: [Linear], widths: [Int]) -> (checked: Int, failed: Int) {
        guard isEnabled, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpAffineQMV.isEnabled(),
            linears.count == 2 || linears.count == 4
        else { return (0, 0) }
        var packed: [Qwen4ExpTileProjection] = []
        packed.reserveCapacity(linears.count)
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: 1) else {
                return (0, 0)
            }
            packed.append(p)
        }
        return preCheckPacked(packed, widths: widths, requireTileFlag: linears.count == 4)
    }

    @discardableResult
    static func preCheckPacked(
        _ projections: [Qwen4ExpTileProjection], widths: [Int], requireTileFlag: Bool = true
    ) -> (checked: Int, failed: Int) {
        let used = projections.count
        guard isEnabled,
            !requireTileFlag || Qwen4ExpTileQMV.enabledInProcess,
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpAffineQMV.isEnabled(),
            used == 2 || used == 4
        else { return (0, 0) }
        let sizes = projections.map { $0.weight.dim(0) }
        var checked = 0
        var failed = 0
        for rows in widths {
            guard (used == 2 && (1 ... 4).contains(rows))
                || (used == 4 && ((2 ... 4).contains(rows) || rows == 8))
            else { continue }
            let r = rowsPerSimdgroup(for: rows)
            guard validate(projections, minRows: r) else { continue }
            let key = VerdictKey(sizes: sizes, tokenRows: rows, rowsPerSG: r)
            if lock.withLock({ verdicts.index(forKey: key) != nil }) { continue }
            checked += 1
            if ensureVerdict(key: key, projections: projections, when: "load") == nil {
                failed += 1
            }
        }
        return (checked, failed)
    }

    private static func validate(_ projections: [Qwen4ExpTileProjection], minRows: Int) -> Bool {
        for p in projections {
            let n = p.weight.dim(0)
            guard p.bits == supportedBits, p.groupSize == supportedGroupSize,
                p.weight.dtype == .uint32, p.weight.ndim == 2,
                n >= minRows,
                p.weight.dim(1) == supportedInputDim / 4,
                p.scales.dtype == .bfloat16, p.biases.dtype == .bfloat16,
                p.scales.shape == [n, supportedInputDim / supportedGroupSize],
                p.biases.shape == p.scales.shape
            else { return false }
        }
        return true
    }

    private static func ensureVerdict(
        key: VerdictKey, projections: [Qwen4ExpTileProjection], when: String
    ) -> Choice? {
        if let known = lock.withLock({ verdicts[key] }) { return known }
        let ok = selfCheck(
            projections: projections, sizes: key.sizes,
            tokenRows: key.tokenRows, rowsPerSG: key.rowsPerSG)
        let label =
            "b8 g64 k2048 n\(key.sizes.map(String.init).joined(separator: "/")) "
            + "rows\(key.tokenRows) r\(key.rowsPerSG)"
        let msg =
            "[qwen4-verify-fold8] "
            + (ok ? "self-check ok (\(when)) \(label)\n"
                : "self-check MISMATCH (\(when)) \(label): keeps fallback\n")
        FileHandle.standardError.write(Data(msg.utf8))
        guard ok else {
            // Cache the failed verdict itself (a `nil` choice), not an absent key.
            lock.withLock { if verdicts.count < 64 { verdicts.updateValue(nil, forKey: key) } }
            return nil
        }
        var chosen = Choice(rows: key.rowsPerSG, variant: 0)
        // Compact variants are chosen only by the load-time pass; a first-use miss keeps stock.
        if compactMode.enabled, useLaneSums, when == "load" {
            // Any MLX error while choosing keeps the stock launch.
            let stock = chosen
            chosen = (try? withError { error -> Choice in
                let c = chooseCompact(
                    projections: projections, sizes: key.sizes,
                    tokenRows: key.tokenRows, rowsPerSG: key.rowsPerSG, label: label)
                try error.check()
                return c
            }) ?? stock
        }
        lock.withLock {
            if verdicts.count < 64 { verdicts[key] = chosen }
        }
        if key.tokenRows == 8, chosen.rows == 3 {
            FileHandle.standardError.write(
                Data("[qwen4-fold8-pair-rows] rows8 r3 on (\(when))\n".utf8))
        }
        return chosen
    }

    private static func chooseCompact(
        projections: [Qwen4ExpTileProjection], sizes: [Int], tokenRows: Int, rowsPerSG: Int,
        label: String
    ) -> Choice {
        let base = Choice(rows: rowsPerSG, variant: 0)
        var cands: [(tag: String, ch: Choice)] = [("u1", Choice(rows: rowsPerSG, variant: 1))]
        if tokenRows > 1 { cands.append(("u0", Choice(rows: rowsPerSG, variant: 2))) }
        if tokenRows == 8, !pairRowsForced, rowsPerSG == 3, validate(projections, minRows: 2) { cands.append(("r2u0", Choice(rows: 2, variant: 2))) }
        var probes = [MLXArray]()
        for (i, sc) in [Float(0.5), 4.0, 0.01].enumerated() {
            probes.append((MLXRandom.normal([1, tokenRows, supportedInputDim], key: MLXRandom.key(UInt64(0x5646_5000 + tokenRows * 16 + i))) * sc).asType(.bfloat16))
        }
        probes.append(makeEdgeProbe(rows: tokenRows))
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        var refs = [[MLXArray]]()
        for pr in probes {
            guard let w = dispatch(x: pr, projections: projections, sizes: sizes, tokenRows: tokenRows, rowsPerSG: rowsPerSG, variant: 0, leading: [1, tokenRows]), w.count == projections.count else { return base }
            guard (try? checkedEval(w)) != nil else { return base }
            refs.append(w)
        }
        var exact = [(tag: String, ch: Choice)]()
        for c in cands {
            var ok = true
            for (pi, pr) in probes.enumerated() where ok {
                guard let got = dispatch(x: pr, projections: projections, sizes: sizes, tokenRows: tokenRows, rowsPerSG: c.ch.rows, variant: c.ch.variant, leading: [1, tokenRows]), got.count == projections.count else { ok = false; break }
                var chk = [MLXArray](); for i in projections.indices { chk.append(all(got[i].view(dtype: .uint16) .== refs[pi][i].view(dtype: .uint16))) }
                guard (try? checkedEval(chk)) != nil else { ok = false; break }
                for v in chk where !v.item(Bool.self) { ok = false }
            }
            if ok { exact.append(c) }
        }
        func log(_ s: String) { FileHandle.standardError.write(Data("[qwen4-verify-fold8-compact] \(label): \(s)\n".utf8)) }
        guard !exact.isEmpty else { log("MISMATCH"); return base }
        if let f = compactMode.force {
            // A named variant that is not bit-exact keeps the stock launch.
            guard let pick = f == "force"
                ? (exact.first { $0.tag == "u0" } ?? exact[0]) : exact.first(where: { $0.tag == f })
            else { log("forced \(f) not bit-exact, stock"); return base }
            log("bit-exact, forced \(pick.tag)"); return pick.ch
        }
        var totalN = 0; for s in sizes { totalN += s }
        let bpb = totalN * (supportedInputDim + (supportedInputDim / 64) * 4)
        let target = max(2, min(8, (116 * 1024 * 1024 + bpb - 1) / max(1, bpb)))
        let z32 = MLXArray(UInt32(0)), z16 = MLXArray(UInt16(0))
        var ring = [projections], evals = [MLXArray]()
        while ring.count < target {
            var cp = [Qwen4ExpTileProjection](); cp.reserveCapacity(projections.count)
            for p in projections {
                let w2 = p.weight ^ z32, s2 = (p.scales.view(dtype: .uint16) ^ z16).view(dtype: .bfloat16), b2 = (p.biases.view(dtype: .uint16) ^ z16).view(dtype: .bfloat16)
                cp.append((w2, s2, b2, p.bits, p.groupSize)); evals += [w2, s2, b2]
            }
            ring.append(cp)
        }
        guard (try? checkedEval(evals + [probes[0]])) != nil else { log("bit-exact, stock (ring eval failed)"); return base }
        let x0 = probes[0]; let per = min(2, ring.count)
        var bestTag = "stock", best = base
        for c in exact {
            var dispatchFailed = false
            let raced = try? withError { err -> Bool in
                let r = try Qwen4ExpKernelChoice.preferAlternative("fold8 cold \(c.tag) vs \(bestTag) \(label)", outputs: per * projections.count, timeGraphConstruction: false, trials: 12, cutoff: 0.985) { alt, si in
                    var o = [MLXArray](); o.reserveCapacity(per * projections.count); let ch = alt ? c.ch : best
                    for s in 0 ..< per {
                        guard let y = dispatch(x: x0, projections: ring[(si * per + s) % ring.count], sizes: sizes, tokenRows: tokenRows, rowsPerSG: ch.rows, variant: ch.variant, leading: [1, tokenRows]) else { dispatchFailed = true; return [] }
                        o += y
                    }
                    return o
                }
                try err.check(); return r
            }
            // A failed race keeps the stock launch, whatever won before.
            guard let won = raced, !dispatchFailed else { log("race failed, stock"); return base }
            if won { (bestTag, best) = (c.tag, c.ch) }
        }
        log("bit-exact, \(bestTag)"); return best
    }

    private static func selfCheck(
        projections: [Qwen4ExpTileProjection], sizes: [Int], tokenRows: Int, rowsPerSG: Int
    ) -> Bool {
        var probes: [MLXArray] = []
        for (i, scale) in [Float(0.5), Float(4.0), Float(0.01)].enumerated() {
            let seed = UInt64(0x5646_3800 + tokenRows * 16 + i)
            let x = (MLXRandom.normal([1, tokenRows, supportedInputDim], key: MLXRandom.key(seed))
                * scale).asType(.bfloat16)
            probes.append(x)
        }
        probes.append(makeEdgeProbe(rows: tokenRows))
        for probe in probes {
            guard let got = dispatch(
                x: probe, projections: projections, sizes: sizes,
                tokenRows: tokenRows, rowsPerSG: rowsPerSG, variant: 0, leading: [1, tokenRows]),
                got.count == projections.count
            else { return false }
            var perRow: [[MLXArray]] = []
            perRow.reserveCapacity(tokenRows)
            for row in 0 ..< tokenRows {
                guard let one = Qwen4ExpAffineQMV.tryMulti(
                    x: probe[0..., row ..< row + 1, 0...], projections: projections, tile: false),
                    one.count == projections.count
                else { return false }
                perRow.append(one)
            }
            let serial = projections.indices.map { idx in
                concatenated(perRow.map { $0[idx].reshaped(1, 1, sizes[idx]) }, axis: 1)
            }
            let multi = Qwen4ExpAffineQMV.tryMulti(
                x: probe, projections: projections,
                tile: projections.count == 4 && tokenRows >= 3 ? true : false)
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(got + serial + (multi ?? []))
            for idx in projections.indices {
                let g = got[idx]
                let s = serial[idx]
                guard g.shape == [1, tokenRows, sizes[idx]], g.dtype == .bfloat16,
                    s.shape == g.shape, s.dtype == .bfloat16
                else { return false }
                let diffSerial = notEqual(g.view(dtype: .uint16), s.view(dtype: .uint16))
                    .asType(.int32).sum().item(Int.self)
                if diffSerial != 0 { return false }
                if let multi, multi.count == projections.count {
                    let m = multi[idx]
                    guard m.shape == g.shape, m.dtype == .bfloat16 else { return false }
                    let diffMulti = notEqual(g.view(dtype: .uint16), m.view(dtype: .uint16))
                        .asType(.int32).sum().item(Int.self)
                    if diffMulti != 0 { return false }
                }
            }
        }
        return true
    }

    private static func makeEdgeProbe(rows: Int) -> MLXArray {
        let minSub = Float(bitPattern: 0x0001_0000)
        let pattern: [Float] = [
            0.0, -0.0, 1.0, -1.0, 0.0625, -0.25, 64.0, -64.0,
            minSub, -minSub, 128.0, -128.0, 0.5, -0.5, 3.75, -3.75,
        ]
        var values = [Float](repeating: 0.0, count: rows * supportedInputDim)
        for row in 0 ..< rows {
            let base = row * supportedInputDim
            for col in 0 ..< supportedInputDim {
                values[base + col] = pattern[(col + row * 5) % pattern.count]
            }
        }
        return MLXArray(values, [1, rows, supportedInputDim]).asType(.bfloat16)
    }

    private static func cachedMeta(sizes: [Int], rowsPerSG: Int) -> (meta: MLXArray, totalTiles: Int) {
        let key = MetaKey(sizes: sizes, rowsPerSG: rowsPerSG)
        return lock.withLock {
            if let hit = metaCache[key] { return hit }
            let span = 2 * rowsPerSG
            let tiles = sizes.map { ($0 + span - 1) / span }
            let total = tiles.reduce(0, +)
            let words: [UInt32]
            if sizes.count == 2 {
                words = [UInt32(sizes[0]), UInt32(sizes[1]), UInt32(tiles[0])]
            } else {
                let t1 = tiles[0]
                let t2 = t1 + tiles[1]
                let t3 = t2 + tiles[2]
                words = [
                    UInt32(sizes[0]), UInt32(sizes[1]), UInt32(sizes[2]), UInt32(sizes[3]),
                    UInt32(t1), UInt32(t2), UInt32(t3),
                ]
            }
            let arr = MLXArray(words)
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(arr)
            let entry = (arr, total)
            if metaCache.count < 64 { metaCache[key] = entry }
            return entry
        }
    }

    private static func dispatch(
        x: MLXArray, projections: [Qwen4ExpTileProjection], sizes: [Int],
        tokenRows: Int, rowsPerSG: Int, variant: Int = 0, leading: [Int]
    ) -> [MLXArray]? {
        let (meta, totalTiles) = cachedMeta(sizes: sizes, rowsPerSG: rowsPerSG)
        let lKey = LaunchKey(sizes: sizes, tokenRows: tokenRows, rowsPerSG: rowsPerSG, variant: variant, leading: leading)
        let launch: MLXFast.MLXFastKernel.Launch? = lock.withLock {
            if let hit = launchCache[lKey] { return hit }
            guard let built = makeLaunch(
                used: projections.count, sizes: sizes, totalTiles: totalTiles,
                tokenRows: tokenRows, rowsPerSG: rowsPerSG, variant: variant, leading: leading)
            else { return nil }
            if launchCache.count < 128 { launchCache[lKey] = built }
            return built
        }
        guard let launch else { return nil }
        var inputs: [MLXArray] = []
        inputs.reserveCapacity(2 + projections.count * 3)
        inputs.append(x)
        for p in projections {
            inputs.append(p.weight)
            inputs.append(p.scales)
            inputs.append(p.biases)
        }
        inputs.append(meta)
        let out = launch(inputs)
        return out.count == projections.count ? out : nil
    }

    private static func makeLaunch(
        used: Int, sizes: [Int], totalTiles: Int, tokenRows: Int, rowsPerSG: Int,
        variant: Int = 0, leading: [Int]
    ) -> MLXFast.MLXFastKernel.Launch? {
        guard ((1 ... 4).contains(tokenRows) && (3 ... 4).contains(rowsPerSG))
            || (tokenRows == 8 && (2 ... 3).contains(rowsPerSG))
        else { return nil }
        let grid = (32, 2, totalTiles), tg = (32, 2, 1), dtypes = Array(repeating: DType.bfloat16, count: used)
        var shapes = [[Int]](); for s in sizes { shapes.append(leading + [s]) }
        if variant > 0 {
            return (used == 2 ? pairCompactKernel : quadCompactKernel).prepare(
                template: [("T", DType.bfloat16), ("TC", tokenRows), ("ROWS", rowsPerSG), ("UT", variant == 2 ? 0 : 1)],
                grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
        }
        return (used == 2 ? pairKernel : quadKernel).prepare(
            template: [("T", DType.bfloat16), ("TC", tokenRows), ("ROWS", rowsPerSG)],
            grid: grid, threadGroup: tg, outputShapes: shapes, outputDTypes: dtypes)
    }

    private static let useLaneSums: Bool = {
        let on = Qwen4ExpLaneSums.on("fold8")
        if on { Qwen4ExpLaneSums.report("qwen4_verify_fold8", applied: true) }
        return on
    }()

    private static let closingReduction: String = useLaneSums
        ? """
            {
                constexpr int NV = TC * ROWS;
                static_assert(NV <= 32, "lane sums: at most 32 values");
                constexpr int NA0 = NV < 16 ? NV : 16;
                constexpr int NP = NA0 <= 2 ? 2 : (NA0 <= 4 ? 4 : (NA0 <= 8 ? 8 : 16));
                constexpr int NR = NV > 16 ? NV - 16 : 0;
                constexpr int NQ = NR <= 2 ? 2 : (NR <= 4 ? 4 : (NR <= 8 ? 8 : 16));
                float flat[NP];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < NP; ++i) {
                    flat[i] = i < NA0 ? result[i / ROWS][i % ROWS] : 0.0f;
                }
                const float value = qwen4_lane_sum<NP>(flat, lane);
                if (lane < uint(NA0)) {
                    const uint t = lane / uint(ROWS);
                    const uint r = lane % uint(ROWS);
                    if (base + r >= start) {
                        y[ulong(t) * ulong(n_size) + ulong(base + r)] = T(value);
                    }
                }
                // Values 16 and up (more than 16 per SIMD group): a second
                // closing sum, again simd_sum's bits for each value.
                if (NR > 0) {
                    float rest[NQ];
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < NQ; ++i) {
                        rest[i] = i < NR ? result[(16 + i) / ROWS][(16 + i) % ROWS] : 0.0f;
                    }
                    const float tail = qwen4_lane_sum<NQ>(rest, lane);
                    if (lane < uint(NR)) {
                        const uint t = (16u + lane) / uint(ROWS);
                        const uint r = (16u + lane) % uint(ROWS);
                        if (base + r >= start) {
                            y[ulong(t) * ulong(n_size) + ulong(base + r)] = T(tail);
                        }
                    }
                }
            }
            """
        : """
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < ROWS; ++r) {
                    const float value = simd_sum(result[t][r]);
                    if (lane == 0u && base + uint(r) >= start) {
                        y[ulong(t) * ulong(n_size) + ulong(base + uint(r))] = T(value);
                    }
                }
            }
            """

    private static let kernelHeader = """
        using namespace metal;
        \(useLaneSums ? Qwen4ExpLaneSums.header : "")
        template <typename T, int TC, int ROWS>
        inline void vf8_project_bank(
            const device T* x,
            const device uint* w,
            const device T* scales,
            const device T* biases,
            device T* y,
            uint n_size,
            uint n_tile,
            uint sg,
            uint lane) {
            static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                          "packed loads need only scalar alignment");
            const uint start = (n_tile * 2u + sg) * uint(ROWS);
            const uint base = min(start, n_size - uint(ROWS));
            uint factors[ROWS];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < ROWS; ++r) {
                const uint gi = (base + uint(r)) * 32u + lane;
                factors[r] = as_type<uint>(ushort2(
                    as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
            }
            float result[TC][ROWS] = {};
            for (uint step = 0u; step < 8u; ++step) {
                const uint col = step * 256u + lane * 8u;
                const ushort owner = ushort(step * 4u + (lane >> 3));
                uint2 pw[ROWS];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < ROWS; ++r) {
                    const uint wi = (base + uint(r)) * 512u + (col >> 2);
                    pw[r] = uint2(*(const device packed_uint2*)(w + wi));
                }
                half4 bytes[ROWS][2];
                float s[ROWS], b[ROWS];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < ROWS; ++r) {
                    bytes[r][0] = half4(as_type<uchar4>(pw[r].x));
                    bytes[r][1] = half4(as_type<uchar4>(pw[r].y));
                    const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
                    s[r] = float(as_type<T>(sb.x));
                    b[r] = float(as_type<T>(sb.y));
                }
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TC; ++t) {
                    const device packed_ushort4* a =
                        (const device packed_ushort4*)(x + ulong(t) * 2048ul + col);
                    float sum = 0.0f;
                    float dots[ROWS] = {};
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < 2; ++h) {
                        const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[h])));
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j) {
                            sum += v[j];
                            _Pragma("clang loop unroll(full)")
                            for (int r = 0; r < ROWS; ++r) {
                                dots[r] += v[j] * float(bytes[r][h][j]);
                            }
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < ROWS; ++r) {
                        const float term = s[r] * dots[r] + sum * b[r];
                        result[t][r] += term;
                    }
                }
            }
            \(closingReduction)
        }
        """

    private static let pairKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_pair",
        inputNames: ["x", "w0", "scales0", "biases0", "w1", "scales1", "biases1", "meta"],
        outputNames: ["y0", "y1"],
        source: """
            const uint z = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint t1 = meta[2];
            if (z < t1) {
                vf8_project_bank<T, TC, ROWS>(x, w0, scales0, biases0, y0, meta[0], z, sg, lane);
            } else {
                vf8_project_bank<T, TC, ROWS>(x, w1, scales1, biases1, y1, meta[1], z - t1, sg, lane);
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)

    private static let quadKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_quad",
        inputNames: [
            "x", "w0", "scales0", "biases0", "w1", "scales1", "biases1",
            "w2", "scales2", "biases2", "w3", "scales3", "biases3", "meta",
        ],
        outputNames: ["y0", "y1", "y2", "y3"],
        source: """
            const uint z = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint t1 = meta[4], t2 = meta[5], t3 = meta[6];
            if (z < t1) {
                vf8_project_bank<T, TC, ROWS>(x, w0, scales0, biases0, y0, meta[0], z, sg, lane);
            } else if (z < t2) {
                vf8_project_bank<T, TC, ROWS>(x, w1, scales1, biases1, y1, meta[1], z - t1, sg, lane);
            } else if (z < t3) {
                vf8_project_bank<T, TC, ROWS>(x, w2, scales2, biases2, y2, meta[2], z - t2, sg, lane);
            } else {
                vf8_project_bank<T, TC, ROWS>(x, w3, scales3, biases3, y3, meta[3], z - t3, sg, lane);
            }
            """,
        header: kernelHeader,
        ensureRowContiguous: true)

    private static let compactHeader: String = {
        let tBody = """
              const device packed_ushort4* a = (const device packed_ushort4*)(x + ulong(t) * 2048ul + col);
              float sum = 0.0f; float dots[ROWS] = {};
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < 2; ++h) {
                const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[h])));
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) {
                  sum += v[j];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < ROWS; ++r) dots[r] += v[j] * float(bytes[r][h][j]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < ROWS; ++r) result[t][r] += s[r] * dots[r] + sum * b[r];
        """
        let stepBody = """
            const uint col = step * 256u + lane * 8u;
            const ushort owner = ushort(step * 4u + (lane >> 3));
            uint2 pw[ROWS];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < ROWS; ++r) pw[r] = uint2(*(const device packed_uint2*)(w + (base + uint(r)) * 512u + (col >> 2)));
            half4 bytes[ROWS][2]; float s[ROWS], b[ROWS];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < ROWS; ++r) {
              bytes[r][0] = half4(as_type<uchar4>(pw[r].x)); bytes[r][1] = half4(as_type<uchar4>(pw[r].y));
              const ushort2 sb = as_type<ushort2>(simd_shuffle(factors[r], owner));
              s[r] = float(as_type<T>(sb.x)); b[r] = float(as_type<T>(sb.y));
            }
            if constexpr (UT == 0) {
              #pragma clang loop unroll(disable)
              for (int t = 0; t < TC; ++t) {
        \(tBody)
              }
            } else {
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
        \(tBody)
              }
            }
        """
        return """
        using namespace metal;
        \(useLaneSums ? Qwen4ExpLaneSums.header : "")
        template <typename T, int TC, int ROWS, int UT = 2>
        inline void vf8_project_bank(
            const device T* x, const device uint* w, const device T* scales, const device T* biases,
            device T* y, uint n_size, uint n_tile, uint sg, uint lane) {
          static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2, "packed loads");
          const uint start = (n_tile * 2u + sg) * uint(ROWS);
          if (UT < 2 && start >= n_size) return;
          const uint base = min(start, n_size - uint(ROWS));
          uint factors[ROWS];
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < ROWS; ++r) {
            const uint gi = (base + uint(r)) * 32u + lane;
            factors[r] = as_type<uint>(ushort2(as_type<ushort>(scales[gi]), as_type<ushort>(biases[gi])));
          }
          float result[TC][ROWS] = {};
          if constexpr (UT < 2) {
            #pragma clang loop unroll(disable)
            for (uint step = 0u; step < 8u; ++step) {
        \(stepBody)
            }
          } else {
            for (uint step = 0u; step < 8u; ++step) {
        \(stepBody)
            }
          }
          \(closingReduction)
        }

        """
    }()

    private static let pairCompactKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_pair_c",
        inputNames: ["x", "w0", "scales0", "biases0", "w1", "scales1", "biases1", "meta"],
        outputNames: ["y0", "y1"],
        source: """
            const uint z = threadgroup_position_in_grid.z, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, t1 = meta[2];
            const bool f = z < t1;
            vf8_project_bank<T, TC, ROWS, UT>(x, f ? w0 : w1, f ? scales0 : scales1, f ? biases0 : biases1, f ? y0 : y1, f ? meta[0] : meta[1], f ? z : z - t1, sg, lane);
            """,
        header: compactHeader, ensureRowContiguous: true)

    private static let quadCompactKernel = MLXFast.metalKernel(
        name: "qwen4_verify_fold8_quad_c",
        inputNames: [
            "x", "w0", "scales0", "biases0", "w1", "scales1", "biases1",
            "w2", "scales2", "biases2", "w3", "scales3", "biases3", "meta",
        ],
        outputNames: ["y0", "y1", "y2", "y3"],
        source: """
            const uint z = threadgroup_position_in_grid.z, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint t1 = meta[4], t2 = meta[5], t3 = meta[6];
            const device uint* w; const device T* sc; const device T* bs; device T* y; uint n_sz, lt;
            if (z < t1) { w = w0; sc = scales0; bs = biases0; y = y0; n_sz = meta[0]; lt = z; }
            else if (z < t2) { w = w1; sc = scales1; bs = biases1; y = y1; n_sz = meta[1]; lt = z - t1; }
            else if (z < t3) { w = w2; sc = scales2; bs = biases2; y = y2; n_sz = meta[2]; lt = z - t2; }
            else { w = w3; sc = scales3; bs = biases3; y = y3; n_sz = meta[3]; lt = z - t3; }
            vf8_project_bank<T, TC, ROWS, UT>(x, w, sc, bs, y, n_sz, lt, sg, lane);
            """,
        header: compactHeader, ensureRowContiguous: true)
}
