// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Launch order of the dense 8-bit prompt projections, in bands of two columns
/// by default; `DARKBLOOM_QWEN4_PREFILL_DENSE_BAND=0` turns it off.
///
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_BAND=n` (1 to 1024): the threadgroups walk
///   all row tiles of n neighbouring 64-row weight blocks before the next n.
///   MLX walks every weight block of one row tile first, so the whole bank (9 to
///   27 MB) is gone through once per row tile. 0: today's path. 1024 is MLX's
///   order from this file's kernel (no bank has that many blocks), a control.
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS`: which banks, a comma list of
///   `gdn_in`, `gdn_out`, `qsa_q`, `qsa_o` (default: the two
///   wide ones, `gdn_in,qsa_q`).
///
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_TALL=0|race|force` (default 0/off): the
///   same kernel at BM = 128 (256 threads); bit-checked per bank, then raced.
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_V2=0|race|force` (default 0/off): swizzled
///   16 KiB threadgroup tiles + `streamA`; bit-checked per bank, then raced.
/// - `DARKBLOOM_QWEN4_PREFILL_DENSE_GDN_IN_TILES=0|BMxSM` (default 0/off):
///   alternate tile for the DeltaNet in-projection (e.g. `128x32`), bit-checked
///   on every served bank and raced at 512 and 256 rows.
///
/// The kernel is MLX's own text (`Qwen4ExpGDNHalfOut.staged`) with MLX's tile
/// sizes. Only the order of the threadgroups (and the gated BM/SM/swizzle
/// variants) changes; each computes and writes what it did. At load every bank
/// is compared bit for bit with today's path, over the whole 512-row window and
/// over its two halves; a bank that differs, or whose launch fails, keeps
/// today's path. Only TALL, V2 and GDN_IN_TILES time at load when enabled.
enum Qwen4ExpPrefillDense {
    static let band: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BAND"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.flatMap { Int($0) }.flatMap { (0 ... 1024).contains($0) ? $0 : nil } ?? 2
    }()
    /// False with `BAND=0`: the only cost of the hooks then.
    static let active = band > 0

    /// Strict mode parser: off unless race/1/true/on/yes/auto or force.
    static func parseMode(_ raw: String?) -> String {
        let r = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r == "force" { return "force" }
        if ["1", "true", "on", "yes", "race", "auto"].contains(r) { return "race" }
        return "off"
    }
    static let tallMode = parseMode(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_TALL"])
    static let v2Mode = parseMode(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_V2"])

    /// Tile shape of the DeltaNet in-projection (N 12352, K 2048).
    struct Tile: Equatable {
        let bm: Int
        let sm: Int
        var threads: Int { bm / sm * 32 }
        var name: String { "\(bm)x\(sm)" }
    }
    static let incumbentTile = Tile(bm: 64, sm: 16)
    private static let tileCandidates = [Tile(bm: 128, sm: 32), Tile(bm: 256, sm: 32)]
    /// `DARKBLOOM_QWEN4_PREFILL_DENSE_GDN_IN_TILES`: unset/off -> off; race/1 ->
    /// race both candidates; `BMxSM` forces that candidate.
    static func parseTileSetting(_ raw: String?) -> String {
        let r = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r == "race" || ["1", "true", "on", "yes", "auto"].contains(r) { return "race" }
        if tileCandidates.contains(where: { $0.name == r }) { return r }
        return "off"
    }
    static let tileSetting = parseTileSetting(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_GDN_IN_TILES"])
    static let tileRace = tileSetting != "off"
    nonisolated(unsafe) private static var gdnInTiles: [Int: Tile] = [:]

    private static let explicitBanks =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"] != nil

    enum Kind: Int, CaseIterable {
        case gdnIn, gdnOut, qsaQ, qsaO

        var name: String { ["gdn_in", "gdn_out", "qsa_q", "qsa_o"][rawValue] }
        var k: Int { [2048, 4096, 2048, 4096][rawValue] }
        var n: Int { [12352, 2048, 8192, 2048][rawValue] }
    }
    private static let kinds: Set<String> = {
        let raw =
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DENSE_BANKS"] ?? "gdn_in,qsa_q"
        let names = raw.lowercased().split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        return names.isEmpty ? Set(Kind.allCases.map(\.name)) : Set(names)
    }()

    /// The whole window and its halves (`Qwen4ExpGDNPrefill`).
    private static let parts = [512, 256]

    enum Form: Equatable {
        case base, tall, v2, tile(Tile)
    }

    /// Pure kernel-form precedence for the served bank: V2 wins over TALL,
    /// TALL over GDN_IN_TILES, and anything unqualified stays on the parent.
    static func formChoice(kind: Kind, tall: Bool, v2: Bool, tile: Tile?) -> Form {
        if tall && !v2 { return .tall }
        if !tall && !v2, kind == .gdnIn, let tile, tile != incumbentTile {
            return .tile(tile)
        }
        return v2 ? .v2 : .base
    }

    static func applyRowsQualified(_ kind: Kind, rows: Int) -> Bool {
        rows == 512 || (kind == .gdnIn && parts.contains(rows))
    }

    static func gdnOutRowsQualified(rows: Int) -> Bool {
        parts.contains(rows)
    }

    private static let lock = NSLock()
    /// The bank object is kept with its entry, so its identity stays its own.
    nonisolated(unsafe) private static var table:
        [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)] = [:]
    nonisolated(unsafe) private static var tallKinds: Set<Kind> = []
    nonisolated(unsafe) private static var v2Kinds: Set<Kind> = []
    nonisolated(unsafe) private static var capturing = false
    nonisolated(unsafe) private static var captured: [Linear] = []

    private static func entry(for bank: AnyObject) -> (kind: Kind, bank: QuantizedLinear)? {
        lock.withLock { table[ObjectIdentifier(bank)] }
    }

    // MARK: Hooks (called only when `active`)

    /// First statement of `Qwen4ExpAffineQMM.apply`. The DeltaNet
    /// out-projection of a part is MLX's split-K product there (other bits), so
    /// only its whole window is served here and the parts in `applyGDNOut`.
    static func apply(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        if capturing {
            captured.append(linear)
            return nil
        }
        guard x.dtype == .bfloat16, x.ndim == 2 || (x.ndim == 3 && x.dim(0) == 1),
            x.dim(-2) >= 64, let e = entry(for: linear), x.dim(-1) == e.kind.k
        else { return nil }
        let rows = x.dim(-2)
        guard applyRowsQualified(e.kind, rows: rows) else { return nil }
        return run(e.kind, e.bank, x.reshaped([rows, e.kind.k]))
            .reshaped(Array(x.shape.dropLast()) + [e.kind.n])
    }

    /// First statement of `Qwen4ExpGDNHalfOut.launch`: `x` `[rows, 4096]`.
    static func applyGDNOut(_ x: MLXArray, _ bank: QuantizedLinear) -> MLXArray? {
        guard let e = entry(for: bank), e.kind == .gdnOut, x.dtype == .bfloat16, x.ndim == 2,
            x.dim(1) == e.kind.k, gdnOutRowsQualified(rows: x.dim(0))
        else { return nil }
        return run(e.kind, e.bank, x)
    }

    /// `x` `[rows, K]` bf16 -> `[rows, N]`. `tall`/`v2` nil: the kind's served form.
    private static func run(
        _ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, tall: Bool? = nil,
        v2: Bool? = nil
    ) -> MLXArray {
        let rows = x.dim(0)
        let useTall = tall ?? lock.withLock { tallKinds.contains(kind) }
        let useV2 = v2 ?? lock.withLock { v2Kinds.contains(kind) }
        let storedTile: Tile? =
            (!useTall && !useV2 && kind == .gdnIn)
            ? lock.withLock { gdnInTiles[rows] } : nil
        switch formChoice(kind: kind, tall: useTall, v2: useV2, tile: storedTile) {
        case .tall:
            let y = tallKernel(
                [x, bank.weight, bank.scales, bank.biases!],
                template: [
                    ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
                ],
                grid: (kind.n / 64 * 256, (rows + 127) / 128, 1),
                threadGroup: (256, 1, 1), outputShapes: [[rows, kind.n]],
                outputDTypes: [x.dtype])[0]
            if tall == nil, v2 == nil {
                Qwen4PrefillSelectorActivation.note(
                    .denseTall, detail: "kind=\(kind.name) rows=\(rows)")
            }
            return y
        case .tile(let tile):
            let y = run(kind, bank, x, tile: tile)
            if tall == nil, v2 == nil {
                Qwen4PrefillSelectorActivation.note(
                    .denseGdnInTiles,
                    detail: "kind=\(kind.name) rows=\(rows) tile=\(tile.name)")
            }
            return y
        case .v2, .base:
            let kObj = useV2 ? kernelV2 : kernel
            let y = kObj(
                [x, bank.weight, bank.scales, bank.biases!],
                template: [
                    ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
                ],
                grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
                threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
                outputDTypes: [x.dtype])[0]
            if useV2, tall == nil, v2 == nil {
                Qwen4PrefillSelectorActivation.note(
                    .denseV2, detail: "kind=\(kind.name) rows=\(rows)")
            }
            return y
        }
    }

    private static func run(_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray, tile: Tile)
        -> MLXArray
    {
        let rows = x.dim(0)
        return tiledKernel(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
                ("TBM", tile.bm), ("TSM", tile.sm),
            ],
            grid: (kind.n / 64 * tile.threads, (rows + tile.bm - 1) / tile.bm, 1),
            threadGroup: (tile.threads, 1, 1), outputShapes: [[rows, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    // MARK: Load

    static func prepare(gdn: [Qwen35GatedDeltaNet], attention: [Qwen4ExpAttention]) {
        guard active else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        // The fused in-projection is private to its layer: a call of
        // `projectInputs` passes it through `apply`. Nothing is evaluated.
        var jobs = [(Kind, Linear)]()
        for layer in gdn {
            // Capture still runs the projection and slices QKV/Z/B/A. Check the
            // probe's input and fused output widths before either operation.
            guard layer.hiddenSize == Kind.gdnIn.k,
                layer.convDim + layer.valueDim + 2 * layer.numVHeads == Kind.gdnIn.n
            else { continue }
            capturing = true
            captured = []
            _ = layer.projectInputs(
                MLXArray.zeros([1, 512, Kind.gdnIn.k], dtype: .bfloat16), B: 1, S: 512)
            capturing = false
            if captured.count == 1 { jobs.append((.gdnIn, captured[0])) }
        }
        captured = []
        jobs += gdn.map { (.gdnOut, $0.outProj) }
        jobs += attention.map { (.qsaQ, $0.qProj) }
        jobs += attention.map { (.qsaO, $0.oProj) }

        lock.withLock {
            tallKinds = []
            v2Kinds = []
            gdnInTiles = [:]
        }
        var next = [ObjectIdentifier: (kind: Kind, bank: QuantizedLinear)]()
        var byKind = [Kind: [(Linear, QuantizedLinear)]]()
        var same = [Kind: Int]()
        var different = [Kind: Int]()
        let raceQsaOV2 = !explicitBanks && v2Mode != "off"
        for (kind, linear) in jobs
        where kinds.contains(kind.name) || (raceQsaOV2 && kind == .qsaO) {
            guard let q = Qwen4ExpGDNHalfOut.supports(linear), q.weight.dim(0) == kind.n,
                q.weight.dim(1) * 4 == kind.k
            else { continue }
            if kinds.contains(kind.name) {
                if verify(kind, linear, q, tall: false, v2: false) {
                    next[ObjectIdentifier(linear)] = (kind, q)
                    byKind[kind, default: []].append((linear, q))
                    same[kind, default: 0] += 1
                } else {
                    different[kind, default: 0] += 1
                }
            } else {
                byKind[kind, default: []].append((linear, q))
            }
        }
        var wonV2 = Set<Kind>()
        var v2Notes = [Kind: String]()
        if v2Mode != "off" {
            for kind in Kind.allCases {
                guard let banks = byKind[kind], !banks.isEmpty else { continue }
                let vsStock = kind == .qsaO && !kinds.contains(kind.name)
                var exact = true
                for (linear, q) in banks
                where !verify(kind, linear, q, tall: false, v2: true) {
                    exact = false
                    break
                }
                guard exact else {
                    v2Notes[kind] = "v2=DIFFERENT"
                    continue
                }
                if Qwen4PrefillSelectorActivation.deterministicSelection(
                    mode: v2Mode, exact: exact, qualified: !banks.isEmpty
                ) {
                    wonV2.insert(kind)
                    v2Notes[kind] = "v2=forced"
                    if vsStock {
                        for (lin, q) in banks { next[ObjectIdentifier(lin)] = (kind, q) }
                        same[kind] = banks.count
                    }
                    continue
                }
                let maxCold = 12
                let step = max(1, banks.count / maxCold)
                var cold = [(Linear, QuantizedLinear)]()
                var idx = 0
                while idx < banks.count && cold.count < maxCold {
                    cold.append(banks[idx])
                    idx += step
                }
                let px = MLXRandom.normal(
                    [512, kind.k], key: MLXRandom.key(UInt64(8340 + kind.rawValue))
                ).asType(.bfloat16)
                let px3 = px.reshaped([1, 512, kind.k])
                let _ = try? checkedEval(px, px3)
                let res = try? withError { err -> Qwen4ExpColdRace in
                    let r = try Qwen4ExpHCPrefillNax.coldRace(
                        "prefill dense \(kind.name) v2 vs \(vsStock ? "stock" : "v1")",
                        pairs: 12, warmup: 2, cutoff: 0.985
                    ) { alt in
                        var outs = [MLXArray]()
                        outs.reserveCapacity(cold.count)
                        for (lin, cq) in cold {
                            if alt {
                                outs.append(run(kind, cq, px, tall: false, v2: true))
                            } else if vsStock {
                                outs.append(
                                    Qwen4ExpAffineQMM.apply(lin, px3).reshaped([512, kind.n]))
                            } else {
                                outs.append(run(kind, cq, px, tall: false, v2: false))
                            }
                        }
                        try err.check()
                        return outs
                    }
                    try err.check()
                    return r
                }
                if let res {
                    if res.won {
                        wonV2.insert(kind)
                        if vsStock {
                            for (lin, q) in banks { next[ObjectIdentifier(lin)] = (kind, q) }
                            same[kind] = banks.count
                        }
                    }
                    v2Notes[kind] =
                        "v2=\(res.won ? "on" : "off")(\(cold.count) cold, \(res.text))"
                }
            }
        }
        let tallChoice = chooseTall(byKind, exclude: wonV2)
        lock.withLock {
            table = next
            v2Kinds = wonV2
            tallKinds = tallChoice.kinds
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        var list = [String]()
        for kind in Kind.allCases {
            let bad = different[kind] ?? 0
            let total = jobs.filter { $0.0 == kind }.count
            var entry = "\(kind.name) \(same[kind] ?? 0) of \(total)"
            if bad > 0 { entry += " (\(bad) DIFFERENT, stock)" }
            if let n = v2Notes[kind] { entry += " [\(n)]" }
            if let n = tallChoice.notes[kind] { entry += " [\(n)]" }
            list.append(entry)
        }
        let msg =
            "[qwen4-prefill-dense] band \(band): bit-identical and served: "
            + list.joined(separator: ", ") + String(format: "; %.0f ms\n", ms)
        FileHandle.standardError.write(Data(msg.utf8))
        if tileRace {
            if wonV2.contains(.gdnIn) || tallChoice.kinds.contains(.gdnIn) {
                let who = wonV2.contains(.gdnIn) ? "V2" : "TALL"
                FileHandle.standardError.write(
                    Data(
                        ("[qwen4-prefill-dense] gdn_in tiles skipped: \(who) already serves "
                            + "gdn_in\n").utf8))
            } else {
                raceTiles(
                    .gdnIn,
                    banks: jobs.compactMap { job in
                        job.0 == .gdnIn ? next[ObjectIdentifier(job.1)]?.bank : nil
                    })
            }
        }
    }

    private static func chooseTall(
        _ served: [Kind: [(Linear, QuantizedLinear)]], exclude: Set<Kind>
    ) -> (kinds: Set<Kind>, notes: [Kind: String]) {
        var chosen = Set<Kind>()
        var notes = [Kind: String]()
        guard tallMode != "off" else { return (chosen, notes) }
        for kind in Kind.allCases where !exclude.contains(kind) {
            guard let banks = served[kind], !banks.isEmpty else { continue }
            var exact = true
            for (linear, q) in banks
            where !verify(kind, linear, q, tall: true, v2: false) {
                exact = false
                break
            }
            guard exact else {
                notes[kind] = "tall DIFFERENT, off"
                continue
            }
            if Qwen4PrefillSelectorActivation.deterministicSelection(
                mode: tallMode, exact: exact, qualified: !banks.isEmpty
            ) {
                chosen.insert(kind)
                notes[kind] = "tall forced"
                continue
            }
            let rows = kind == .gdnIn && Qwen4ExpGDNPrefill.splitRows ? 256 : 512
            let maxCold = 12
            let step = max(1, banks.count / maxCold)
            var cold = [QuantizedLinear]()
            var index = 0
            while index < banks.count && cold.count < maxCold {
                cold.append(banks[index].1)
                index += step
            }
            let px = MLXRandom.normal(
                [rows, kind.k], key: MLXRandom.key(UInt64(8360 + kind.rawValue))
            ).asType(.bfloat16)
            let result = try? withError { error -> Qwen4ExpColdRace in
                try checkedEval(px)
                let r = try Qwen4ExpPrefillMoEAhead.coldRace(
                    "prefill dense \(kind.name) rows=\(rows) tall", pairs: 12, cutoff: 0.985
                ) { alt in
                    var outs = [MLXArray]()
                    outs.reserveCapacity(cold.count)
                    for q in cold {
                        outs.append(run(kind, q, px, tall: alt, v2: false))
                    }
                    try error.check()
                    return outs
                }
                try error.check()
                return r
            }
            if let result {
                if result.won { chosen.insert(kind) }
                notes[kind] =
                    "tall \(result.won ? "on" : "off") (\(cold.count) cold, \(rows) rows, \(result.text))"
            } else {
                notes[kind] = "tall race failed, off"
            }
        }
        return (chosen, notes)
    }

    static func forcedTile(for setting: String) -> Tile? {
        tileCandidates.first { $0.name == setting }
    }

    static func tileChoice(forced: Tile?, verified: [Tile], incumbent: Tile) -> Tile {
        if let forced, verified.contains(forced) { return forced }
        return incumbent
    }

    private static func raceTiles(_ kind: Kind, banks: [QuantizedLinear]) {
        guard !banks.isEmpty else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let forced = forcedTile(for: tileSetting)
        let wanted = forced.map { [$0] } ?? tileCandidates
        var passed = [Tile]()
        var notes = [String]()
        for tile in wanted {
            var ok = true
            for bank in banks where ok {
                ok = verify(kind, bank, tile: tile)
            }
            notes.append("\(tile.name) " + (ok ? "same" : "DIFFERENT or failed"))
            if ok { passed.append(tile) }
        }
        var chosen = [Int: Tile]()
        var input: MLXArray?
        if !passed.isEmpty {
            let flat = (MLXRandom.normal([512, kind.k], key: MLXRandom.key(8400)) * 4)
                .asType(.bfloat16)
            if (try? checkedEval([flat])) != nil { input = flat }
        }
        for rows in parts {
            guard let x = input else { break }
            var best = tileChoice(forced: forced, verified: passed, incumbent: incumbentTile)
            for tile in passed {
                if tile == best { continue }
                let challenger = tile
                let incumbent = best
                let wins =
                    (try? Qwen4ExpKernelChoice.preferAlternative(
                        "prefill dense \(kind.name) rows=\(rows) tile \(challenger.name) vs \(incumbent.name)",
                        outputs: 512 / rows, timeGraphConstruction: false, trials: 16
                    ) { alternative, i in
                        let bank = banks[(i * 10 + 3) % banks.count]
                        let tile = alternative ? challenger : incumbent
                        return stride(from: 0, to: 512, by: rows).map { at in
                            let part = rows == 512 ? x : x[at ..< at + rows]
                            return tile == incumbentTile
                                ? runIncumbent(kind, bank, part)
                                : run(kind, bank, part, tile: tile)
                        }
                    }) ?? false
                if wins { best = challenger }
            }
            chosen[rows] = best
        }
        lock.withLock { gdnInTiles = chosen }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let picks = parts.map { "rows=\($0) -> \((chosen[$0] ?? incumbentTile).name)" }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-prefill-dense] \(kind.name) tiles: checked "
                    + notes.joined(separator: ", ") + "; " + picks.joined(separator: ", ")
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }

    private static func runIncumbent(_ kind: Kind, _ bank: QuantizedLinear, _ x: MLXArray)
        -> MLXArray
    {
        let rows = x.dim(0)
        return kernel(
            [x, bank.weight, bank.scales, bank.biases!],
            template: [
                ("T", x.dtype), ("K", kind.k), ("N", kind.n), ("BAND", band),
            ],
            grid: (kind.n / 64 * 128, (rows + 63) / 64, 1),
            threadGroup: (128, 1, 1), outputShapes: [[rows, kind.n]],
            outputDTypes: [x.dtype])[0]
    }

    private static func verify(_ kind: Kind, _ q: QuantizedLinear, tile: Tile) -> Bool {
        (try? withError { error -> Bool in
            var want = [MLXArray]()
            var got = [MLXArray]()
            let h = 256
            for seed in 0 ..< 2 {
                let flat =
                    (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8300 + seed)))
                    * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                let stock = runIncumbent(kind, q, flat)
                want += [stock, stock]
                got += [
                    run(kind, q, flat, tile: tile),
                    concatenated(
                        [
                            run(kind, q, flat[..<h], tile: tile),
                            run(kind, q, flat[h...], tile: tile),
                        ],
                        axis: 0),
                ]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    /// Today's path against this kernel, whole window and both parts.
    private static func verify(
        _ kind: Kind, _ linear: Linear, _ q: QuantizedLinear, tall: Bool, v2: Bool
    ) -> Bool {
        (try? withError { error -> Bool in
            var want = [MLXArray]()
            var got = [MLXArray]()
            let h = 256
            for seed in 0 ..< 2 {
                let flat =
                    (MLXRandom.normal([512, kind.k], key: MLXRandom.key(UInt64(8300 + seed)))
                    * Float(seed == 0 ? 1 : 24)).asType(.bfloat16)
                let stock = Qwen4ExpAffineQMM.apply(linear, flat.reshaped([1, 512, kind.k]))
                    .reshaped([512, kind.n])
                want += [stock, stock]
                got += [
                    run(kind, q, flat, tall: tall, v2: v2),
                    concatenated(
                        [
                            run(kind, q, flat[..<h], tall: tall, v2: v2),
                            run(kind, q, flat[h...], tall: tall, v2: v2),
                        ], axis: 0),
                ]
            }
            try error.check()
            return try Qwen4ExpGDNPrefill.sameBits(got, want)
        }) ?? false
    }

    private static let bandIndexSource = """
        uint3 tid = threadgroup_position_in_grid;
        // Cell i of the grid, counted along x: bands of `width` columns,
        // row-major inside a band. The last band may be narrower.
        const uint gx = threadgroups_per_grid.x;
        const uint gy = threadgroups_per_grid.y;
        const uint i = tid.y * gx + tid.x;
        const uint first = i / (uint(BAND) * gy) * uint(BAND);
        const uint width = min(uint(BAND), gx - first);
        const uint j = i - first * gy;
        tid.x = first + j % width;
        tid.y = j / width;
        """

    private static let denseHeader =
        MiMoV26NAXMetalSources.mlxHeader
        + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
        + Qwen4ExpGDNHalfOut.staged + "\n"

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: "alignas(16) threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];\n" + bandIndexSource
            + """
            qmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            \(KernelScratch.clear("Ws"))
            """,
        header: denseHeader, ensureRowContiguous: true)

    /// BM = 128: 256 threads, the same 18 KiB weight tiles, the same band order.
    private static let tallKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_tall",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: "alignas(16) threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];\n" + bandIndexSource
            + """
            qmm_t_nax_staged_impl<T, 64, 8, T, 128, 64, 64, 16>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            \(KernelScratch.clear("Ws"))
            """,
        header: denseHeader, ensureRowContiguous: true)

    /// Swizzled 16 KiB tiles + `streamA` (`SWIZ = true`).
    private static let kernelV2 = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_v2",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: "alignas(16) threadgroup T Ws[2 * 64 * 64];\n" + bandIndexSource
            + """
            qmm_t_nax_staged_impl<T, 64, 8, T, 64, 64, 64, 16, true>(
                w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            \(KernelScratch.clear("Ws"))
            """,
        header: denseHeader, ensureRowContiguous: true)

    /// `kernel` with the tile rows as template values (`Tile`).
    private static let tiledKernel = MLXFast.metalKernel(
        name: "qwen4_prefill_dense_tiled",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            alignas(16) threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];
            """ + bandIndexSource + """
                qmm_t_nax_staged_impl<T, 64, 8, T, TBM, 64, 64, TSM>(
                    w, scales, biases, x, y, Ws, K, N, int(x_shape[0]), K,
                    tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
                \(KernelScratch.clear("Ws"))
                """,
        header: denseHeader, ensureRowContiguous: true)
}

extension Qwen4ExpTextModel {
    /// `Qwen4ExpPrefillDense`'s load-time comparison; nothing with it off.
    func preparePrefillDenseBanks() {
        guard Qwen4ExpPrefillDense.active else { return }
        Qwen4ExpPrefillDense.prepare(
            gdn: model.layers.compactMap(\.linearAttn),
            attention: model.layers.compactMap(\.selfAttn))
    }
}
