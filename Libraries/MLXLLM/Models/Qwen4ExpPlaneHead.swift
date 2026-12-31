// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The greedy tokens of a verify window from the 6-bit target head stored in
// two bit planes: the upper four bits of every weight, and the lower two.
//
// The scan reads the upper plane of all rows and stores, per four rows and
// window position, a proven limit `p + E |x|` on the logits the full head
// would give (before and after their rounding to bf16). `E` holds the norm of
// what the lower plane can add and the rounding errors of both sums. The four
// rows with the highest limit are then scored exactly, which sets the bar. Rows
// whose limit is below the bar cannot win. The rescue launch reads the lower
// plane of all others and scores them with the packed head's own terms, order
// and rounding. The token is the first maximum of those logits, which is the
// first maximum of the full head. No draft is needed, so a wrong one costs nothing.
//
// The planes hold the checkpoint's bits, rearranged and nothing else. No
// logit is ever replaced by an estimate: a row is either scored exactly or
// proven to lose. A NaN, an infinity or a huge activation makes every row a
// survivor, so the non-finite flag is the full head's as well.
//
// On by default; `DARKBLOOM_QWEN4_PLANE_HEAD=0` turns it off, and `force`
// skips the timing at load (never the comparison).
// `DARKBLOOM_QWEN4_PLANE_HEAD_BITS=3` splits the weights 3 + 3 instead of 4 + 2:
// fewer bytes in the scan, more tiles in the rescue. The tile that sets the bar
// is then the one with the highest partial logit. The head also stays full
// where a load-time comparison of winners fails, where the timing at load does
// not favour the planes, and for a while after rounds with many survivors.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpPlaneHead: @unchecked Sendable {
    static let n = 248_320
    static let tiles = n / 4
    /// uint32 of one tile in the upper region (1,024 codes, 128 factors, 4
    /// limits, padding to 64 bytes) and in the lower region.
    static let upperStride = 1_168
    /// V3 4-bit tile with 16-bit exact factors (1024 codes, 64 factor uints, 16 bound uints = 4416 B).
    static let upperStrideF16 = 1_104
    static let lowerStride = 512
    /// The same for three upper bits: 768 codes, 128 factors, 4 limits, padding.
    static let upperStride3 = 912
    static let lowerStride3 = 768
    /// Survivor tiles (of 62,020) above which a round counts as wasted. The
    /// 3-bit scan reads less, so it can afford more of them.
    static let busyTiles = bits == 3 ? 12_000 : 9_000
    /// Upper bits: 4 (default) or 3 (`DARKBLOOM_QWEN4_PLANE_HEAD_BITS=3` legacy 2-plane).
    static let bits: Int =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_BITS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines) == "3" ? 3 : 4
    /// V3 4-bit path: drops the 127 MB lower plane (exact rescue reads the
    /// checkpoint directly), pre-scales half2 factors, uses 8-block Cauchy-Schwarz
    /// bounds, qwen4_lane_sum reductions, draft seeding, and fuses part_best
    /// into scan. Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_V3=0`.
    static let v3Enabled: Bool = {
        guard bits == 4 else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_V3"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Exact FP16 `half4` inner-dot for 4-bit V3 scan (raced against FP32 at
    /// load, conservative Higham bound `0x1.4p-8f` + `0x1p-15f`/block subnormal
    /// slack). Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_FP16=0`.
    static let fp16Enabled: Bool = {
        guard v3Enabled else { return false }
        return Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_PLANE_HEAD_FP16")
    }()
    /// Paired 8-row Metal 4.1 NAX `fp4_e2m1` screening scan for adjacent copied
    /// windows (`window A + window B` scored in one ~259 MB `lm_head` pass
    /// instead of two 290 MB 4-row passes, saving ~321 MB DRAM per pair and
    /// eliminating the short round's head work). Kill:
    /// `DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8=0`.
    static let pair8Enabled: Bool = {
        guard v3Enabled else { return false }
        return Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8")
    }()
    /// Pair 1 `rows = 2, 3, 4` fast screening using the shared NAX FP4 bank (0 B extra RAM).
    /// `DARKBLOOM_QWEN4_PLANE_HEAD_ROW24_FAST=auto|nax|0` (default `0`/off; `auto` cold-raced vs V3 4b F16).
    static let row24FastMode: String = {
        guard v3Enabled,
            let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_ROW24_FAST"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return "0" }
        if ["0", "false", "off", "no"].contains(raw) { return "0" }
        if raw == "nax" || raw == "force" { return "nax" }
        if ["1", "true", "on", "yes", "auto", "race"].contains(raw) { return "auto" }
        return "0"
    }()
    /// 16-bit exact factor codec for 4-bit V3 (`274.1 MB`, 0-inexact checked).
    /// `DARKBLOOM_QWEN4_PLANE_V3_F16=0` disables; `=force` forces FP16+F16 post bit-check.
    private static let v3F16Mode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_V3_F16"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let v3F16Enabled =
        v3Enabled
        && Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_PLANE_V3_F16")
    static let v3F16Forced = v3F16Enabled && v3F16Mode == "force"
    /// Tiles one SIMD group of the 3-bit rescue looks at, far apart in the
    /// vocabulary because survivors come in clusters.
    static let rescueSpan3 = 16

    private static let mode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let enabled = !["0", "false", "off", "no"].contains(mode)
    /// `DARKBLOOM_QWEN4_PLANE_HEAD_COHORT=1`: the rows of several requests are searched as
    /// windows of one request with two to four rows; a row's token depends on that row alone.
    static let cohortEnabled =
        Qwen4ExpEnvironment.processSnapshot["DARKBLOOM_QWEN4_PLANE_HEAD_COHORT"] == "1"
    private static let logRounds: Bool =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_LOG"] == "1"

    private struct Route {
        let terms: MLXFast.MLXFastKernel.Launch
        let scan: MLXFast.MLXFastKernel.Launch
        let top: MLXFast.MLXFastKernel.Launch?
        let seeds: MLXFast.MLXFastKernel.Launch
        let rescue: MLXFast.MLXFastKernel.Launch
        let merge: MLXFast.MLXFastKernel.Launch

        private static let noSeedsLock = NSLock()
        nonisolated(unsafe) private static var noSeedsCache: [Int: MLXArray] = [:]

        fileprivate static func normalizedSeeds(_ seedTokens: MLXArray?, rows: Int) -> MLXArray {
            if let seedTokens, seedTokens.dtype == .int32 {
                if seedTokens.ndim == 1, seedTokens.dim(0) == rows { return seedTokens }
                if seedTokens.ndim == 2, seedTokens.dim(0) == 1, seedTokens.dim(1) == rows {
                    return seedTokens.reshaped([rows])
                }
            }
            return noSeedsLock.withLock {
                if let cached = noSeedsCache[rows] { return cached }
                let arr = MLXArray(Array(repeating: Int32(-1), count: rows))
                noSeedsCache[rows] = arr
                return arr
            }
        }

        /// `[tokens, flags, state]`, or empty when a launch is unavailable.
        func run(
            _ x: MLXArray, _ planes: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray? = nil
        ) -> [MLXArray] {
            let prepared = terms([x])
            if let top {
                guard prepared.count == 2,
                    case let scanned = scan([prepared[0], prepared[1], planes]),
                    let limits = scanned.first, let guess = scanned.last,
                    let best = top([guess]).first,
                    let bar = seeds([prepared[0], best, planes]).first,
                    let state = rescue([prepared[0], limits, bar, planes]).first
                else { return [] }
                let out = merge([state])
                return out.count == 2 ? [out[0], out[1], state] : []
            }
            let seedHint = Self.normalizedSeeds(seedTokens, rows: x.dim(1))
            guard prepared.count == 4, sources.count == 3,
                case let scanned = scan([prepared[1], prepared[2], prepared[3], planes]),
                scanned.count == 2,
                let bar = seeds([
                    prepared[0], scanned[1], seedHint, sources[0], sources[1], sources[2],
                ]).first,
                let state = rescue([
                    prepared[0], scanned[0], bar, sources[0], sources[1], sources[2],
                ]).first
            else { return [] }
            let out = merge([state])
            return out.count == 2 ? [out[0], out[1], state] : []
        }
    }

    private struct Pair8 {
        let wNAX: MLXArray
        let rowScale: MLXArray
        let bounds: MLXArray
        let terms: MLXFast.MLXFastKernel.Launch
        let scan: MLXFast.MLXFastKernel.Launch
        let seeds: MLXFast.MLXFastKernel.Launch
        let rescue: MLXFast.MLXFastKernel.Launch
        let merge: MLXFast.MLXFastKernel.Launch

        /// `[tokensA, flagsA, tokensB, flagsB, state]`, or empty on error.
        func run(
            _ a: MLXArray, _ b: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray? = nil
        ) -> [MLXArray] {
            let prepared = terms([a, b])
            let seedHint = Route.normalizedSeeds(seedTokens, rows: 8)
            guard prepared.count == 3, sources.count == 3,
                case let scanned = scan([prepared[1], prepared[2], wNAX, rowScale, bounds]),
                scanned.count == 2,
                let bar = seeds([
                    prepared[0], scanned[1], seedHint, sources[0], sources[1], sources[2],
                ]).first,
                let state = rescue([
                    prepared[0], scanned[0], bar, sources[0], sources[1], sources[2],
                ]).first
            else { return [] }
            let out = merge([state])
            return out.count == 4 ? [out[0], out[1], out[2], out[3], state] : []
        }
    }

    private struct NAXRoute {
        let rows: Int
        let wNAX, rowScale, bounds: MLXArray
        let terms, scan, seeds, rescue, merge: MLXFast.MLXFastKernel.Launch

        func run(_ x: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray? = nil) -> [MLXArray] {
            let prep = terms([x])
            let seedHint = Route.normalizedSeeds(seedTokens, rows: rows)
            guard prep.count == 3, sources.count == 3,
                case let sc = scan([prep[1], prep[2], wNAX, rowScale, bounds]), sc.count == 2,
                let bar = seeds([prep[0], sc[1], seedHint, sources[0], sources[1], sources[2]])
                    .first,
                let st = rescue([prep[0], sc[0], bar, sources[0], sources[1], sources[2]]).first
            else { return [] }
            let out = merge([st])
            return out.count == 2 ? [out[0], out[1], st] : []
        }
    }

    // Kept with one loaded model's qualified bank. Never consume the
    // independent pair-lead path's survivor count or pause budget.
    private final class ThreePairAdmission {
        var last: MLXArray?
        var busy = 0
        var pause = 0

        // Called under the plane head lock. Only inspect completed work.
        func admit() -> Bool {
            if let state = last {
                var ready = false
                if _mlx_array_is_available(&ready, state.ctx) == 0, ready {
                    last = nil
                    let count = Int(state.asArray(UInt32.self)[40])
                    busy = count > Qwen4ExpPlaneHead.busyTiles * 2 ? busy + 1 : 0
                    if busy >= 3 {
                        busy = 0
                        pause = 32
                    }
                }
            }
            guard pause > 0 else { return true }
            pause -= 1
            return false
        }
    }

    /// Reuse a qualified Pair8 without copy-prefix state, draft seeding,
    /// extra weights, or another request's KV. A miss keeps the full head.
    func pickThreePairs(_ linear: Linear?, x: MLXArray, limit: Int)
        -> (tokens: MLXArray, nonFinite: MLXArray)?
    {
        guard let head = linear as? QuantizedLinear, let biases = head.biases,
            let bank = lock.withLock({ checked }), bank.limit == limit,
            bank.stream == .default, let pair = bank.pair8, let admission = bank.threePairs,
            Self.identities([head.weight, head.scales, biases]) == bank.identities,
            let (a, b) = Qwen4ExpThreePairHead.inputs(x),
            lock.withLock({ admission.admit() })
        else { return nil }
        let out = pair.run(a, b, bank.sources)
        guard let result = Qwen4ExpThreePairHead.unpack(out),
            out[4].dtype == .uint32, out[4].size > 40
        else { return nil }
        lock.withLock { admission.last = out[4] }
        if Qwen4ExpThreePairHead.trace {
            CBv2ParallelArgMax.deferredValidVocab?.graphEvents?.markPlane()
        }
        return (result.tokens, result.flags)
    }

    // The old window-8 test does not cover our actual [3, 2, D] full-head
    // reference or the nonzero offset of the second input. Check both.
    private static func qualifyThreePairs(
        _ pair: Pair8, sources: [MLXArray], limit: Int, full: (MLXArray) -> MLXArray
    ) -> Bool {
        let qualified: Bool? = try? withError { fault -> Bool in
            var probes = Self.probes(rows: 6, limit: limit, sources: sources).map {
                $0.reshaped([3, 2, 2048])
            }
            for index in 1 ..< 6 {
                for bad in [Float.nan, .infinity, 1e30] {
                    var values = [Float](repeating: 0.25, count: 6 * 2048)
                    values[2048 * index + 700] = bad
                    probes.append(MLXArray(values, [3, 2, 2048]).asType(.bfloat16))
                }
            }

            func candidate(_ x: MLXArray) -> [MLXArray] {
                guard let (a, b) = Qwen4ExpThreePairHead.inputs(x),
                    let out = Qwen4ExpThreePairHead.unpack(pair.run(a, b, sources))
                else { return [] }
                return [out.tokens, out.flags]
            }
            func reference(_ x: MLXArray) -> [MLXArray] {
                let logits = full(x)
                guard logits.shape == [3, 2, Self.n],
                    let pick = CBv2ParallelArgMax.pick(
                        logits.reshaped([6, Self.n]), validVocab: limit)
                else { return [] }
                return [pick.tokens, pick.nonFinite]
            }
            try fault.check()
            for x in probes {
                let expected = reference(x)
                let actual = candidate(x)
                try fault.check()
                guard expected.count == 2, actual.count == 2 else { return false }
                let checks = [
                    all(actual[1] .== expected[1]),
                    all((actual[0] .== expected[0]) .|| (expected[1] .!= 0)),
                ]
                try checkedEval(checks)
                try fault.check()
                guard checks.allSatisfy({ $0.item(Bool.self) }) else { return false }
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "plane head B3 D1 vs full", outputs: 2
            ) { alternative, i in
                alternative ? candidate(probes[i]) : reference(probes[i])
            }
            try fault.check()
            let message =
                "QWEN4_B3_PLANE_CHECK_V1 probes=\(probes.count) exact=1 selected=\(faster ? 1 : 0)\n"
            FileHandle.standardError.write(Data(message.utf8))
            return faster
        }
        if qualified != true {
            FileHandle.standardError.write(Data("QWEN4_B3_PLANE_FALLBACK_V1\n".utf8))
        }
        return qualified == true
    }

    private struct Bank {
        var threePairs: ThreePairAdmission? = nil
        let sources: [MLXArray]
        let identities: [UInt]
        let stream: StreamOrDevice
        let planes: MLXArray
        let limit: Int
        let routes: [Int: Route]
        let pair8: Pair8?
        let naxRoutes: [Int: NAXRoute]
        let f16Factors: Bool
    }

    private let lock = NSLock()
    private var checked: Bank?
    private var six: Six?
    /// The scan state of the last call, read once it is available.
    private var last: (state: MLXArray, rows: Int)?
    private var busy = 0
    private var pause = 0
    /// Isolated survivor-pause state for the 8-row paired NAX route so a busy
    /// 8-row window never pauses 2/3/4-row routes or double-decrements `pause`.
    private var lastPair8: MLXArray?
    private var pair8Busy = 0
    private var pair8Pause = 0

    private static func identities(_ arrays: [MLXArray]) -> [UInt]? {
        var ids: [UInt] = []
        for array in arrays {
            var id: UInt = 0
            var canCache = false
            guard _mlx_array_constant_cache_identity(&id, &canCache, array.ctx) == 0, canCache
            else { return nil }
            ids.append(id)
        }
        return ids
    }

    /// The widths served after `prepare`, and whether the 8-row pair is.
    var served: (widths: [Int], pair8: Bool) {
        lock.withLock { (checked?.routes.keys.sorted() ?? [], checked?.pair8 != nil) }
    }

    /// Greedy tokens and non-finite flags (`[W]` int32 each) of a verify
    /// window `x [1, W, 2048]`: the values of `CBv2ParallelArgMax.pick` on the full head's logits below
    /// `limit`. nil where the full head must run.
    func pick(_ linear: Linear?, x: MLXArray, limit: Int)
        -> (tokens: MLXArray, nonFinite: MLXArray)?
    {
        pick(linear, x: x, limit: limit, seedTokens: nil)
    }

    /// Draft-seeded overload: `seedTokens` (`[W]` or `[1, W]` int32; `<0` or `>=limit`
    /// ignored) are scored exactly from the 6-bit checkpoint alongside the scan's top
    /// candidate tile to raise `bar[t]` before rescue while staying 100% bit-exact.
    func pick(_ linear: Linear?, x: MLXArray, limit: Int, seedTokens: MLXArray?)
        -> (tokens: MLXArray, nonFinite: MLXArray)?
    {
        guard let head = linear as? QuantizedLinear, let biases = head.biases,
            x.ndim == 3, x.dim(0) == 1, x.dim(2) == 2048, x.dtype == .bfloat16,
            let bank = lock.withLock({ checked }), bank.limit == limit,
            bank.stream == .default,
            Self.identities([head.weight, head.scales, biases]) == bank.identities,
            admitted()
        else { return nil }
        let rows = x.dim(1)
        let out: [MLXArray]
        if let nax = bank.naxRoutes[rows] {
            out = nax.run(x, bank.sources, seedTokens: seedTokens)
        } else if let route = bank.routes[rows] {
            out = route.run(x, bank.planes, bank.sources, seedTokens: seedTokens)
        } else {
            return nil
        }
        guard out.count == 3 else { return nil }
        lock.withLock { last = (out[2], rows) }
        return (out[0], out[1])
    }

    /// Rows of several requests in windows of two to four; with `Qwen4ExpMultirow.largerWindows`
    /// five or more take the eight-row search first, which reads the planes once. nil where one
    /// of the windows must run the full head.
    func pickCohort(_ linear: Linear?, x: MLXArray, limit: Int, seedTokens: MLXArray)
        -> (tokens: MLXArray, nonFinite: MLXArray)?
    {
        let rows = x.dim(1)
        guard rows >= 2, rows <= max(8, Qwen4ExpMultirow.largerWindows.max() ?? 0) else {
            return nil
        }
        if rows <= 4 { return pick(linear, x: x, limit: limit, seedTokens: seedTokens) }
        var found: [(tokens: MLXArray, nonFinite: MLXArray)] = []
        var start = 0
        if !Qwen4ExpMultirow.largerWindows.isEmpty, admitPair8(limit: limit),
            let pair = pickEight(linear, x: x, limit: limit, seedTokens: seedTokens)
        {
            found.append(pair)
            start = min(rows, 8)
        }
        while start < rows {
            let windows = (rows - start + 3) / 4
            let end = start + (rows - start + windows - 1) / windows
            // A single row is searched twice: the narrowest window has two.
            let row = (start ..< end).count == 1 ? [start, start] : Array(start ..< end)
            let at = MLXArray(row.map(Int32.init))
            guard
                let one = pick(
                    linear, x: take(x, at, axis: 1), limit: limit,
                    seedTokens: take(seedTokens, at, axis: 0))
            else { return nil }
            found.append((one.tokens[..<(end - start)], one.nonFinite[..<(end - start)]))
            start = end
        }
        if found.count == 1 { return found[0] }
        return (concatenated(found.map(\.tokens)), concatenated(found.map(\.nonFinite)))
    }

    /// The first five to eight rows in the eight-row search, the last one repeated.
    private func pickEight(_ linear: Linear?, x: MLXArray, limit: Int, seedTokens: MLXArray)
        -> (tokens: MLXArray, nonFinite: MLXArray)?
    {
        let rows = min(x.dim(1), 8)
        func eight(_ range: Range<Int>) -> MLXArray {
            MLXArray(range.map { Int32(min($0, rows - 1)) })
        }
        guard
            let pair = pickPair8(
                linear, a: take(x, eight(0 ..< 4), axis: 1), b: take(x, eight(4 ..< 8), axis: 1),
                limit: limit, seedTokens: take(seedTokens, eight(0 ..< 8), axis: 0))
        else { return nil }
        return (
            concatenated([pair.a.tokens, pair.b.tokens])[..<rows],
            concatenated([pair.a.nonFinite, pair.b.nonFinite])[..<rows]
        )
    }

    /// Checks whether the 8-row paired NAX route is active for `limit` and
    /// admitted by its isolated survivor-count gate (consuming one pause tick
    /// if paused), before the caller constructs Window B's final mixer graph.
    func admitPair8(limit: Int) -> Bool {
        lock.withLock {
            guard let bank = checked, bank.limit == limit, bank.pair8 != nil,
                bank.stream == .default
            else { return false }
            if let state = lastPair8 {
                var ready = false
                if _mlx_array_is_available(&ready, state.ctx) == 0, ready {
                    lastPair8 = nil
                    let count = Int(state.asArray(UInt32.self)[40])
                    pair8Busy = count > Self.busyTiles * 2 ? pair8Busy + 1 : 0
                    if Self.logRounds {
                        FileHandle.standardError.write(
                            Data("[qwen4-plane-head] rows=8 survivor tiles=\(count)\n".utf8))
                    }
                    if pair8Busy >= 3 {
                        pair8Busy = 0
                        pair8Pause = 32
                    }
                }
            }
            guard pair8Pause > 0 else { return true }
            pair8Pause -= 1
            return false
        }
    }

    /// Greedy tokens and non-finite flags (`[4]` int32 each) for two adjacent
    /// 4-row verify windows (`a`, `b`: `[1, 4, 2048]` BF16 each) scored in one
    /// shared 8-row Metal 4.1 NAX screening + exact 6-bit rescue pass.
    /// Caller checks `admitPair8(limit:)` first.
    func pickPair8(
        _ linear: Linear?, a: MLXArray, b: MLXArray, limit: Int, seedTokens: MLXArray? = nil
    ) -> (a: (tokens: MLXArray, nonFinite: MLXArray), b: (tokens: MLXArray, nonFinite: MLXArray))? {
        guard let head = linear as? QuantizedLinear, let biases = head.biases,
            a.ndim == 3, a.dim(0) == 1, a.dim(1) == 4, a.dim(2) == 2048, a.dtype == .bfloat16,
            b.ndim == 3, b.dim(0) == 1, b.dim(1) == 4, b.dim(2) == 2048, b.dtype == .bfloat16,
            let bank = lock.withLock({ checked }), bank.limit == limit,
            let pair8 = bank.pair8, bank.stream == .default,
            Self.identities([head.weight, head.scales, biases]) == bank.identities
        else { return nil }
        let out = pair8.run(a, b, bank.sources, seedTokens: seedTokens)
        guard out.count == 5 else { return nil }
        lock.withLock { lastPair8 = out[4] }
        return ((out[0], out[1]), (out[2], out[3]))
    }

    /// Looks at the last round's survivor count without waiting for it. Three
    /// busy rounds in a row give the next 32 rounds to the full head. This
    /// only chooses between two exact routes.
    private func admitted() -> Bool {
        lock.withLock {
            if let (state, rows) = last {
                var ready = false
                if _mlx_array_is_available(&ready, state.ctx) == 0, ready {
                    last = nil
                    let count = Int(state.asArray(UInt32.self)[5 * rows])
                    busy = count > Self.busyTiles ? busy + 1 : 0
                    if Self.logRounds {
                        FileHandle.standardError.write(
                            Data("[qwen4-plane-head] rows=\(rows) survivor tiles=\(count)\n".utf8))
                    }
                    if busy >= 3 {
                        busy = 0
                        pause = 32
                    }
                }
            }
            guard pause > 0 else { return true }
            pause -= 1
            return false
        }
    }

    /// Builds the planes and publishes the widths whose winners and flags
    /// equal the full head's on every probe and that were faster at load.
    func prepare(
        _ linear: Linear, limit: Int, threePairs: Bool = false,
        cohort: Qwen4ExpTextConfiguration? = nil,
        full: @escaping (MLXArray) -> MLXArray
    ) {
        lock.withLock {
            checked = nil
            six = nil
        }
        guard Self.enabled, Device.defaultDevice().deviceType == .gpu,
            let head = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: head)) == ObjectIdentifier(QuantizedLinear.self),
            head.mode == .affine, head.bits == 6, head.groupSize == 64,
            head.bias == nil, head.globalScale == nil, let biases = head.biases,
            head.weight.dtype == .uint32, head.weight.shape == [Self.n, 384],
            head.scales.dtype == .bfloat16, head.scales.shape == [Self.n, 32],
            biases.dtype == .bfloat16, biases.shape == head.scales.shape,
            limit > 4, limit <= Self.n
        else { return }
        let sources = [head.weight, head.scales, biases].map { array -> MLXArray in
            var copy = mlx_array_new()
            mlx_array_set(&copy, array.ctx)
            return MLXArray(copy)
        }
        guard let ids = Self.identities(sources) else { return }
        let wantSix = Self.requestsSix(cohort, limit: limit)
        var selectedSix: Six?
        let bank: Bank? = try? withError { error -> Bank? in
            let split = Self.bits == 3
            let v3 = !split && Self.v3Enabled
            let useFP16Bank = v3 && Self.fp16Enabled
            let packTemplate: [(String, any KernelTemplateArg)] =
                v3 ? [("FP16", useFP16Bank)] : []
            var useF16Bank = false
            var builtPlanes: MLXArray?
            if v3 && Self.v3F16Enabled {
                let p = Self.packV3F16(
                    sources, template: packTemplate,
                    grid: (32, 8, Self.tiles), threadGroup: (32, 8, 1),
                    outputShapes: [[Self.tiles * Self.upperStrideF16], [Self.tiles]],
                    outputDTypes: [.uint32, .uint32])
                if p.count == 2 {
                    let badSum = p[1].sum()
                    try error.check()
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    try checkedEval(p[0], badSum)
                    let bad = badSum.item(Int.self)
                    if bad == 0 {
                        builtPlanes = p[0]
                        useF16Bank = true
                    }
                    FileHandle.standardError.write(
                        Data(
                            "[qwen4-plane-head-f16] 16-bit factors: \(bad) inexact pairs, \(bad == 0 ? "served (274.1 MB)" : "fallback")\n"
                                .utf8))
                }
            }
            if builtPlanes == nil {
                let packKernel = split ? Self.pack3 : (v3 ? Self.packV3 : Self.pack)
                let stride =
                    split
                    ? Self.upperStride3 + Self.lowerStride3
                    : (v3 ? Self.upperStride : Self.upperStride + Self.lowerStride)
                guard
                    let fb = packKernel(
                        sources, template: packTemplate,
                        grid: (32, 8, Self.tiles), threadGroup: (32, 8, 1),
                        outputShapes: [[Self.tiles * stride]], outputDTypes: [.uint32]
                    ).first
                else { return nil }
                try error.check()
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                try checkedEval(fb)
                builtPlanes = fb
            }
            guard let planes = builtPlanes else { return nil }

            var routes: [Int: Route] = [:]
            for rows in 2 ... 4 {
                var route =
                    split
                    ? Self.route3(rows: rows, limit: limit)
                    : (v3
                        ? Self.routeV3(rows: rows, limit: limit, f16Factors: useF16Bank)
                        : Self.route(rows: rows, limit: limit))
                try error.check()
                let probes = Self.probes(rows: rows, limit: limit, sources: sources)
                // K2: the new seed / rescue launches against today's V3 route,
                // every output (tokens, flags, the whole scan state) bit for bit
                // on every probe; any difference keeps today's route. Two and three
                // rows only: at four rows (copied text) the base's form was faster.
                var useK2 = false
                if v3, rows < 4, Self.k2SeedWide || Self.k2RescueSplit {
                    let k2 = Self.routeV3(
                        rows: rows, limit: limit, k2: true, f16Factors: useF16Bank)
                    try error.check()
                    func matchesToday() throws -> Bool {
                        try Qwen4ExpCheckBatch.allHold(
                            probes.count, check: { try error.check() }
                        ) { i in
                            let a = route.run(probes[i], planes, sources)
                            let b = k2.run(probes[i], planes, sources)
                            guard a.count == 3, b.count == 3 else { return nil }
                            return zip(a, b).map { all($0.0 .== $0.1) }
                        }
                    }
                    let same = try matchesToday()
                    FileHandle.standardError.write(
                        Data(
                            ("[qwen4-k2] plane head v3 rows=\(rows) "
                                + "seed_wide=\(Self.k2SeedWide && Self.seedV3WideKernel != nil) "
                                + "rescue_split=\(Self.k2RescueSplit && Self.rescueV3SplitKernel != nil) "
                                + "\(same ? "bit-exact, served" : "MISMATCH, kept today's route")\n")
                                .utf8))
                    if same {
                        route = k2
                        useK2 = true
                    }
                }
                var refCache: [Int: (tokens: MLXArray, nonFinite: MLXArray)] = [:]
                func verifyAgainstFull(_ candidate: Route) throws -> Bool {
                    try Qwen4ExpCheckBatch.allHold(
                        probes.count, check: { try error.check() }
                    ) { probeIndex in
                        let x = probes[probeIndex]
                        let out = candidate.run(x, planes, sources)
                        let reference: (tokens: MLXArray, nonFinite: MLXArray)
                        if let cached = refCache[probeIndex] {
                            reference = cached
                        } else {
                            guard
                                let picked = CBv2ParallelArgMax.pick(
                                    full(x).reshaped([rows, Self.n]), validVocab: limit)
                            else { return nil }
                            refCache[probeIndex] = picked
                            reference = picked
                        }
                        guard out.count == 3 else { return nil }
                        // A flagged position commits nothing, so its token is not read.
                        var checks = [
                            all(out[1] .== reference.nonFinite),
                            all((out[0] .== reference.tokens) .|| (reference.nonFinite .!= 0)),
                        ]
                        // Also check draft-seeded execution (exact winner, wrong id, -1,
                        // out-of-range) on clear-winner, near-tie, noise, zero, and non-finite probes.
                        if v3,
                            probeIndex < 6 || (probeIndex >= 48 && probeIndex < 54)
                                || probeIndex >= 96
                        {
                            let seedHint: MLXArray
                            if probeIndex % 3 == 0 {
                                seedHint = reference.tokens
                            } else if probeIndex % 3 == 1 {
                                seedHint = MLXArray(
                                    (0 ..< rows).map {
                                        Int32(
                                            $0 == rows - 1
                                                ? -1
                                                : ($0 == 0
                                                    ? limit : (probeIndex * 131 + $0 * 997) % limit)
                                        )
                                    })
                            } else {
                                seedHint = MLXArray(
                                    (0 ..< rows).map {
                                        Int32(
                                            $0 % 2 == 0
                                                ? (Self.n - 1)
                                                : ((probeIndex * 503 + $0 * 17) % limit))
                                    })
                            }
                            let seededOut = candidate.run(x, planes, sources, seedTokens: seedHint)
                            guard seededOut.count == 3 else { return nil }
                            checks.append(all(seededOut[1] .== reference.nonFinite))
                            checks.append(
                                all(
                                    (seededOut[0] .== reference.tokens)
                                        .|| (reference.nonFinite .!= 0)))
                        }
                        return checks
                    }
                }
                let tryFP16 = useFP16Bank && (useF16Bank || rows >= 3)
                let forceFP16 = tryFP16 && useF16Bank && Self.v3F16Forced
                let fp16Tag = useF16Bank ? "fp16+f16" : "fp16"
                var served = false
                if tryFP16 {
                    let fp16Route = Self.routeV3(
                        rows: rows, limit: limit, k2: useK2, fp16: true, f16Factors: useF16Bank)
                    try error.check()
                    if forceFP16 {
                        if try verifyAgainstFull(fp16Route) {
                            route = fp16Route
                            served = true
                            FileHandle.standardError.write(
                                Data(
                                    "[qwen4-plane-head] v3 \(fp16Tag) rows=\(rows) bit-exact, forced\n"
                                        .utf8))
                        } else {
                            FileHandle.standardError.write(
                                Data(
                                    "[qwen4-plane-head] v3 \(fp16Tag) rows=\(rows) MISMATCH, kept fp32\n"
                                        .utf8))
                        }
                    } else {
                        guard try verifyAgainstFull(route) else { continue }
                        served = true
                        if try verifyAgainstFull(fp16Route) {
                            let useFP16 = try Qwen4ExpKernelChoice.preferAlternative(
                                "plane head v3 \(fp16Tag) rows=\(rows)", outputs: 2,
                                trials: 16, cutoff: 0.99
                            ) { alt, i in
                                Array(
                                    (alt ? fp16Route : route).run(probes[i], planes, sources)
                                        .prefix(2))
                            }
                            try error.check()
                            FileHandle.standardError.write(
                                Data(
                                    "[qwen4-plane-head] v3 \(fp16Tag) rows=\(rows) bit-exact, \(useFP16 ? "selected" : "kept fp32")\n"
                                        .utf8))
                            if useFP16 { route = fp16Route }
                        } else {
                            FileHandle.standardError.write(
                                Data(
                                    "[qwen4-plane-head] v3 \(fp16Tag) rows=\(rows) MISMATCH, kept fp32\n"
                                        .utf8))
                        }
                    }
                }
                if !served { guard try verifyAgainstFull(route) else { continue } }
                // The first three probes have a clear winner, as accepted text does.
                let label =
                    split
                    ? "plane head 3 bits rows=\(rows)"
                    : (v3
                        ? (useF16Bank
                            ? "plane head v3 f16 rows=\(rows)" : "plane head v3 rows=\(rows)")
                        : "plane head rows=\(rows)")
                let faster =
                    try Self.mode == "force"
                    || Qwen4ExpKernelChoice.preferAlternative(
                        label, outputs: 2
                    ) { alternative, i in
                        let x = probes[i]
                        if alternative { return Array(route.run(x, planes, sources).prefix(2)) }
                        guard
                            let picked = CBv2ParallelArgMax.pick(
                                full(x).reshaped([rows, Self.n]), validVocab: limit)
                        else { return [] }
                        return [picked.tokens, picked.nonFinite]
                    }
                try error.check()
                if faster { routes[rows] = route }
            }
            guard !routes.isEmpty || wantSix else { return nil }
            var pair8: Pair8? = nil
            var naxRoutes: [Int: NAXRoute] = [:]
            let wantPair8 =
                v3 && Self.pair8Enabled && Qwen4ExpHCPrefillNax.available
                && Qwen4ExpCopyPrefix.enabledByEnvironment
                && Qwen4ExpCopyPrefix.adjacentLayers > 0 && Qwen4ExpCopyPrefix.pairLast
                && routes[4] != nil
            let wantRow24 = v3 && !["0", "false", "off", "no"].contains(Self.row24FastMode)
            if Qwen4ExpHCPrefillNax.available && (wantPair8 || wantRow24 || wantSix),
                let naxPacked = Self.packNAXBank(sources: sources)
            {
                if wantPair8, let route4 = routes[4] {
                    pair8 = Self.preparePair8(
                        packed: naxPacked, sources: sources, planes: planes, route4: route4,
                        limit: limit, full: full)
                }
                if wantRow24 {
                    for r in 2 ... 4 {
                        guard let inc = routes[r] else { continue }
                        if let nr = Self.prepareRow24NAX(
                            rows: r, packed: naxPacked, sources: sources, planes: planes,
                            incumbent: inc, limit: limit, full: full)
                        {
                            naxRoutes[r] = nr
                        }
                    }
                }
                if wantSix {
                    selectedSix = Self.prepareSix(
                        packed: naxPacked, sources: sources, ids: ids, limit: limit, full: full)
                }
            }
            // Publish the six-row plan independently. Release unused V3 planes.
            guard !routes.isEmpty else { return nil }
            return Bank(
                sources: sources, identities: ids, stream: .default,
                planes: planes, limit: limit, routes: routes, pair8: pair8,
                naxRoutes: naxRoutes, f16Factors: useF16Bank)
        }
        var published = bank
        if threePairs, let pair = bank?.pair8, limit > 8,
            Self.qualifyThreePairs(pair, sources: sources, limit: limit, full: full)
        {
            published?.threePairs = ThreePairAdmission()
        }
        lock.withLock {
            checked = published
            six = selectedSix
            last = nil
            busy = 0
            pause = 0
            lastPair8 = nil
            pair8Busy = 0
            pair8Pause = 0
        }
        let tag =
            Self.bits == 3
            ? "3 upper bits, "
            : (Self.v3Enabled ? (bank?.f16Factors == true ? "v3 4-bit f16, " : "v3 4-bit, ") : "")
        FileHandle.standardError.write(
            Data(
                "[qwen4-plane-head] \(tag)selected widths \(bank?.routes.keys.sorted() ?? [])\n"
                    .utf8))
    }

    private static func route(rows: Int, limit: Int) -> Route {
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("TILES", tiles),
        ]
        return Route(
            terms: termsKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 8, 288], [rows]], outputDTypes: [.float32, .float32]),
            scan: scanKernel.prepare(
                template: shape, grid: (32, 2, (limit + 7) / 8), threadGroup: (32, 2, 1),
                outputShapes: [[(limit + 7) / 8 * 2, rows]], outputDTypes: [.uint16]),
            top: topKernel.prepare(
                template: shape, grid: (32, 1, (limit + 127) / 128), threadGroup: (32, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32], initValue: 0),
            seeds: seedKernel.prepare(
                template: shape, grid: (32, 1, rows), threadGroup: (32, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32]),
            rescue: rescueKernel.prepare(
                template: shape, grid: (32, 1, (limit + 127) / 128), threadGroup: (32, 1, 1),
                outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
            merge: mergeKernel.prepare(
                template: [("TC", rows)],
                grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]))
    }

    /// `k2`: the K2 forms where their switch is on and their text was found.
    private static func routeV3(
        rows: Int, limit: Int, k2: Bool = false, fp16: Bool = false, f16Factors: Bool = false
    ) -> Route {
        let partCount = (limit + 15) / 16
        let seedWide = k2 && k2SeedWide ? seedV3WideKernel : nil
        let rescueSplit = k2 && k2RescueSplit ? rescueV3SplitKernel : nil
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("PART_COUNT", partCount),
        ]
        let scanKernelForMode =
            f16Factors
            ? (fp16 ? scanV3FP16F16Kernel : scanV3F16Kernel)
            : (fp16 ? scanV3FP16Kernel : scanV3Kernel)
        return Route(
            terms: termsV3Kernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 8, 288], [rows, 8, 256], [rows, 8, 32], [rows, 16]],
                outputDTypes: [.float32, .float16, .float32, .float32]),
            scan: scanKernelForMode.prepare(
                template: shape, grid: (32, 4, partCount), threadGroup: (32, 4, 1),
                outputShapes: [[partCount * 4, rows], [partCount, rows]],
                outputDTypes: [.uint16, .uint32]),
            top: nil,
            seeds: (seedWide ?? seedV3Kernel).prepare(
                template: shape,
                grid: (seedWide == nil ? 256 : 1024, 1, rows),
                threadGroup: (seedWide == nil ? 256 : 1024, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32]),
            rescue: (rescueSplit ?? rescueV3Kernel).prepare(
                template: [("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit)],
                grid: (32, rescueSplit == nil ? 1 : 4, (limit + 127) / 128),
                threadGroup: (32, rescueSplit == nil ? 1 : 4, 1),
                outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
            merge: mergeKernel.prepare(
                template: [("TC", rows)],
                grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]))
    }

    private static func route3(rows: Int, limit: Int) -> Route {
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("TILES", tiles),
        ]
        let groups = ((limit + 3) / 4 + rescueSpan3 - 1) / rescueSpan3
        return Route(
            terms: termsKernel3.prepare(
                template: [("T", DType.bfloat16), ("TC", rows)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[2, rows, 8, 288], [rows]], outputDTypes: [.float32, .float32]),
            scan: scanKernel3.prepare(
                template: shape, grid: (32, 2, (limit + 7) / 8), threadGroup: (32, 2, 1),
                outputShapes: [[(limit + 7) / 8 * 2, rows], [(limit + 7) / 8 * 2, rows]],
                outputDTypes: [.uint16, .uint16]),
            top: topKernel.prepare(
                template: shape, grid: (32, 1, (limit + 127) / 128), threadGroup: (32, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32], initValue: 0),
            seeds: seedKernel3.prepare(
                template: shape, grid: (32, 1, rows), threadGroup: (32, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32]),
            rescue: rescueKernel3.prepare(
                template: shape + [("SPAN", rescueSpan3), ("GROUPS", groups)],
                grid: (32, 1, groups), threadGroup: (32, 1, 1),
                outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
            merge: mergeKernel.prepare(
                template: [("TC", rows)],
                grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]))
    }

    /// Synthetic windows: clear winners, near ties between two real rows,
    /// noise that certifies nothing, all-equal logits and non-finite input.
    private static func probes(rows: Int, limit: Int, sources: [MLXArray])
        -> [MLXArray]
    {
        func unit(_ v: MLXArray) -> MLXArray {
            v / sqrt(sum(v * v, axis: -1, keepDims: true))
        }
        func vectors(_ ids: [Int]) -> MLXArray {
            let at = MLXArray(ids.map { Int32($0) })
            return unit(
                dequantized(
                    sources[0][at], scales: sources[1][at], biases: sources[2][at],
                    groupSize: 64, bits: 6
                ).asType(.float32))
        }
        func noise(_ key: Int) -> MLXArray {
            unit(MLXRandom.normal([rows, 2048], key: MLXRandom.key(UInt64(0x504C_4100 + key))))
        }
        func window(_ v: MLXArray) -> MLXArray {
            v.asType(.bfloat16).reshaped([1, rows, 2048])
        }
        var out: [MLXArray] = []
        func add(_ x: MLXArray) { out.append(window(x)) }
        for i in 0 ..< 48 {
            let a = (0 ..< rows).map { (i * 7_919 + $0 * 60_013 + 11) % limit }
            // The timed probes should leave about as many tiles as real text.
            let cosine =
                bits == 3 && i < 3
                ? [Float(0.5), 0.48, 0.46][i] : [Float(0.5), 0.4, 0.3, 0.2][i < 3 ? i : i % 4]
            let scale = [Float(60), 100, 20, 300][i % 4]
            add((vectors(a) * cosine + noise(i) * (1 - cosine * cosine).squareRoot()) * scale)
        }
        for i in 0 ..< 48 {
            // Near ties, half of them between neighbours in one tile.
            let a = (0 ..< rows).map { (i * 5_003 + $0 * 41_011 + 3) % (limit - 8) }
            let b = a.map { i % 2 == 0 ? $0 + 1 : ($0 * 31 + 17) % limit }
            add((vectors(a) + vectors(b) + noise(1_000 + i) * 0.05) * 50)
        }
        for i in 0 ..< 4 { add(noise(2_000 + i) * 80) }
        add(MLXArray.zeros([rows, 2048]))
        for bad in [Float.nan, .infinity, 1e30] {
            var values = [Float](repeating: 0.25, count: 2048 * rows)
            values[700] = bad
            add(MLXArray(values, [rows, 2048]))
        }
        return out
    }

    private static let pack = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packSource, ensureRowContiguous: true)
    private static let termsKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_terms",
        inputNames: ["x"], outputNames: ["terms", "norms"],
        source: termsSource, header: header, ensureRowContiguous: true)
    private static let scanKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan",
        inputNames: ["terms", "norms", "bank"], outputNames: ["limits"],
        source: scanSource, header: header, ensureRowContiguous: true)
    private static let topKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_top",
        inputNames: ["limits"], outputNames: ["best"],
        source: topSource, header: header, ensureRowContiguous: true, atomicOutputs: true)
    private static let seedKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_seed",
        inputNames: ["terms", "best", "bank"], outputNames: ["seeds"],
        source: seedSource, header: header, ensureRowContiguous: true)
    private static let rescueKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_rescue",
        inputNames: ["terms", "limits", "seeds", "bank"], outputNames: ["state"],
        source: rescueSource, header: header, ensureRowContiguous: true, atomicOutputs: true)
    private static let mergeKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_merge",
        inputNames: ["state"], outputNames: ["tokens", "flags"],
        source: mergeSource, ensureRowContiguous: true)

    // Upper region, per tile: eight blocks of 32 uint4 (one uint per row:
    // weights 0...3 in the low nibbles, 4...7 in the high ones), 128 bf16 pairs
    // (scale, bias) and one float4 of limits. Lower region: eight blocks of 32
    // ushort4, two bits a weight.
    static let packSource = """
        constexpr uint TILES = 62080;
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint tile = threadgroup_position_in_grid.z;
        alignas(16) threadgroup float4 parts[8];
        alignas(16) threadgroup float4 sizes[8];
        device uint* upper = bank + tile * 1168;
        device uint* lower = bank + TILES * 1168 + tile * 512;
        const device ushort* src = (const device ushort*)w
            + tile * 4 * 768 + block * 96 + lane * 3;
        uint4 high = uint4(0);
        ushort4 low = ushort4(0);
        float4 rest = float4(0.0f);
        float4 size = float4(0.0f);
        for (uint r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768;
          const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
          const uint index = (tile * 4 + r) * 32 + block * 4 + lane / 8;
          const float s = metal::abs(float(scales[index]));
          const float b = metal::abs(float(biases[index]));
          for (uint i = 0; i < 8; ++i) {
            const uint q = uint(bits >> (6 * i)) & 63u;
            high[r] |= (q >> 2) << (8 * (i % 4) + 4 * (i / 4));
            low[r] |= ushort((q & 3u) << (2 * i));
            // 1/64 of 1.5 covers the rounding of the lane sum in bf16.
            const float d = s * (metal::abs(float(q & 3u) - 1.5f) + 0.0234375f);
            rest[r] += d * d;
            const float a = 63.0f * s + b;
            size[r] += a * a;
          }
        }
        ((device uint4*)(upper + block * 128))[lane] = high;
        ((device ushort4*)(lower + block * 64))[lane] = low;
        if (lane < 16) {
          const uint index = (tile * 4 + lane % 4) * 32 + block * 4 + lane / 4;
          upper[1024 + block * 16 + lane] = as_type<uint>(ushort2(
              as_type<ushort>(scales[index]), as_type<ushort>(biases[index])));
        }
        if (lane < 12 && block == 0) upper[1156 + lane] = 0;
        rest = simd_sum(rest);
        size = simd_sum(size);
        if (lane == 0) {
          parts[block] = rest;
          sizes[block] = size;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          for (uint k = 1; k < 8; ++k) {
            rest += parts[k];
            size += sizes[k];
          }
          // 2^-15 of the term sizes is over four times the rounding error of
          // both fp32 sums; the last factor covers this arithmetic itself.
          const float4 limit =
              (metal::sqrt(rest) + metal::sqrt(size) * 0x1p-15f) * (1.0f + 0x1p-10f);
          *(device float4*)(upper + 1152) = limit;
        }
        \(KernelScratch.clear("parts sizes"))
        """

    // `plane_lane_sum` and `plane_dot` are the packed head's `load_head_input`
    // sum and `head_dot` (MLX, Copyright © 2023 Apple Inc., MIT).
    static let header = """
        using namespace metal;

        template <typename T>
        inline float plane_lane_sum(const device T* x) {
            float sum = 0.0f;
            for (int i = 0; i < 8; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
            }
            return sum;
        }

        inline void plane_scale(thread float* xt) {
            for (int i = 0; i < 8; i += 4) {
                xt[i + 1] = xt[i + 1] / 64.0f;
                xt[i + 2] = xt[i + 2] / 16.0f;
                xt[i + 3] = xt[i + 3] / 4.0f;
            }
        }

        // The twelve fragments of eight 6-bit weights, from the two planes.
        inline void plane_fragments(uint high, ushort low, thread float* wf) {
            for (int i = 0; i < 2; ++i) {
                uint q[4];
                for (int j = 0; j < 4; ++j) {
                    q[j] = (((high >> (8 * j + 4 * i)) & 15u) << 2)
                        | ((uint(low) >> (2 * j + 8 * i)) & 3u);
                }
                thread float* w6 = wf + 6 * i;
                w6[0] = q[0];
                w6[1] = (q[1] & 3u) << 6;
                w6[2] = q[1] >> 2;
                w6[3] = (q[2] & 15u) << 4;
                w6[4] = q[2] >> 4;
                w6[5] = q[3] << 2;
            }
        }

        inline float plane_dot(const thread float* wf, const thread float* xt,
                               float scale, float bias, float sum) {
            float accum = 0.0f;
            for (int i = 0; i < 2; ++i) {
                const thread float* x4 = xt + 4 * i;
                const thread float* w6 = wf + 6 * i;
                accum += w6[0] * x4[0];
                accum += w6[1] * x4[1];
                accum += w6[2] * (x4[1] * 256.0f);
                accum += w6[3] * x4[2];
                accum += w6[4] * (x4[2] * 256.0f);
                accum += w6[5] * x4[3];
            }
            return scale * accum + sum * bias;
        }

        // The packed head's partial sums of one lane for the four rows of a
        // tile and the window positions in `open`.
        template <typename T, int TC, int TILES>
        inline void plane_exact(const device uint* bank, const device float* terms, uint tile,
                                uint open, uint lane, thread float (&result)[TC][4]) {
            const device uint* upper = bank + tile * 1168;
            const device uint* lower = bank + uint(TILES) * 1168 + tile * 512;
            const device uint4* factors = (const device uint4*)(upper + 1024);
            for (uint k = 0; k < 8; ++k) {
                const uint4 codes = ((const device uint4*)(upper + k * 128))[lane];
                const ushort4 rest = ((const device ushort4*)(lower + k * 64))[lane];
                const uint4 f = factors[k * 4 + lane / 8];
                float wf[4][12];
                for (int r = 0; r < 4; ++r) plane_fragments(codes[r], rest[r], wf[r]);
                for (int t = 0; t < TC; ++t) {
                    if ((open & (1u << t)) == 0) continue;
                    const device float* p = terms + (uint(t) * 8 + k) * 288;
                    float xt[8];
                    for (uint i = 0; i < 8; ++i) xt[i] = p[8 * lane + i];
                    plane_scale(xt);
                    const float sum = p[256 + lane];
                    for (int r = 0; r < 4; ++r) {
                        const ushort2 pair = as_type<ushort2>(f[r]);
                        result[t][r] += plane_dot(wf[r], xt, float(as_type<T>(pair.x)),
                                                  float(as_type<T>(pair.y)), sum);
                    }
                }
            }
        }

        // Order of bf16 values as integers; -0 equals +0, NaN is above all.
        inline uint plane_key(bfloat v) {
            ushort u = as_type<ushort>(v);
            if ((u & 0x7fff) > 0x7f80) return 0xffffu;
            if ((u & 0x7fff) == 0) u = 0;
            return (u & 0x8000) ? uint(ushort(~u)) : uint(u) | 0x8000u;
        }
        inline bool plane_finite(bfloat v) {
            return (as_type<ushort>(v) & 0x7f80) != 0x7f80;
        }
        """

    static let termsSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint block = simdgroup_index_in_threadgroup;
        alignas(16) threadgroup float parts[8];
        const device T* v = x + (t * 8 + block) * 256 + lane * 8;
        device float* p = terms + (t * 8 + block) * 288;
        const float4 a = float4(v[0], v[1], v[2], v[3]);
        const float4 b = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2 * lane] = a;
        ((device float4*)p)[2 * lane + 1] = b;
        p[256 + lane] = plane_lane_sum(v);
        const float part = simd_sum(dot(a, a) + dot(b, b));
        if (lane == 0) parts[block] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          float total = part;
          for (uint k = 1; k < 8; ++k) total += parts[k];
          const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
          // Huge, infinite or NaN: no row may be dropped. Tiny: squares may
          // have been flushed, so keep a floor far below any useful norm.
          norms[t] = norm < 1.0e15f ? metal::max(norm, 1.0e-15f) : INFINITY;
        }
        \(KernelScratch.clear("parts"))
        """

    /// The best exact logit of the four rows with the highest limit.
    static let seedSource = """
        const uint t = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        const uint tile = 65535u - (best[t] & 65535u);
        uint key = 0;
        if (tile * 4 < uint(LIMIT)) {
          float result[TC][4] = {};
          plane_exact<T, TC, TILES>(bank, terms, tile, 1u << t, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int r = 0; r < ids; ++r) {
            const T value = T(simd_sum(result[t][r]));
            if (plane_finite(value)) key = metal::max(key, plane_key(value));
          }
        }
        if (lane == 0) seeds[t] = key;
        """

    // limits: the highest limit of each tile, as an ordered bf16 key.
    static let scanSource = """
        const uint tile = threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint* upper = bank + tile * 1168;
        const device uint4* factors = (const device uint4*)(upper + 1024);
        float4 partial[TC];
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) partial[t] = float4(0.0f);
        for (uint k = 0; k < 8; ++k) {
          const uint4 codes = ((const device uint4*)(upper + k * 128))[lane];
          const uint4 f = factors[k * 4 + lane / 8];
          float4 a[TC], b[TC];
          float sums[TC];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            const device float* p = terms + (uint(t) * 8 + k) * 288;
            a[t] = ((const device float4*)p)[2 * lane];
            b[t] = ((const device float4*)p)[2 * lane + 1];
            sums[t] = p[256 + lane];
          }
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            const uchar4 c = as_type<uchar4>(codes[r]);
            const float4 lo = float4(c & uchar4(15));
            const float4 hi = float4(c >> uchar4(4));
            const ushort2 pair = as_type<ushort2>(f[r]);
            const float s = float(as_type<T>(pair.x));
            const float s4 = 4.0f * s;
            const float mid = float(as_type<T>(pair.y)) + 1.5f * s;
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              partial[t][r] += s4 * (dot(lo, a[t]) + dot(hi, b[t])) + mid * sums[t];
            }
          }
        }
        const float4 reach = *(const device float4*)(upper + 1152);
        const int ids = metal::min(4, LIMIT - int(tile) * 4);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          const float4 top = simd_sum(partial[t]) + reach * norms[t];
          if (lane != 0) continue;
          uint most = 0;
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            if (r < ids) most = metal::max(most, plane_key(bfloat(top[r])));
          }
          limits[tile * TC + t] = ushort(most);
        }
        """

    /// The tile with the highest limit, the lowest one on a tie.
    static let topSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint tile = threadgroup_position_in_grid.z * 32 + lane;
        for (int t = 0; t < TC; ++t) {
          const uint word = simd_max(tile * 4 < uint(LIMIT)
              ? (uint(limits[tile * TC + t]) << 16) | (65535u - tile) : 0u);
          if (lane == 0) atomic_fetch_max_explicit(&best[t], word, memory_order_relaxed);
        }
        """

    // state: [TC][4] best (key << 16 | inverted low id) per 65,536 ids, [TC]
    // non-finite flags, [1] tiles scored exactly.
    static let rescueSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z * 32;
        uint wanted = 0;
        if ((first + lane) * 4 < uint(LIMIT)) {
          for (int t = 0; t < TC; ++t) {
            if (uint(limits[(first + lane) * TC + t]) >= seeds[t]) wanted |= 1u << t;
          }
        }
        uint hits = simd_or(wanted != 0 ? 1u << lane : 0u);
        if (hits == 0) return;
        if (lane == 0) {
          atomic_fetch_add_explicit(&state[TC * 5], popcount(hits), memory_order_relaxed);
        }
        while (hits != 0) {
          const uint at = ctz(hits);
          hits &= hits - 1;
          const uint tile = first + at;
          const uint open = simd_shuffle(wanted, ushort(at));
          float result[TC][4] = {};
          plane_exact<T, TC, TILES>(bank, terms, tile, open, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int t = 0; t < TC; ++t) {
            if ((open & (1u << t)) == 0) continue;
            for (int r = 0; r < ids; ++r) {
              const T value = T(simd_sum(result[t][r]));
              if (lane != 0) continue;
              if (!plane_finite(value)) {
                atomic_store_explicit(&state[TC * 4 + t], 1u, memory_order_relaxed);
                continue;
              }
              const uint id = tile * 4 + uint(r);
              const uint key = plane_key(value);
              if (key < seeds[t]) continue;
              atomic_fetch_max_explicit(&state[t * 4 + id / 65536u],
                  (key << 16) | (65535u - id % 65536u), memory_order_relaxed);
            }
          }
        }
        """

    static let mergeSource = """
        const uint t = thread_position_in_grid.x;
        uint best = 0, id = 0;
        for (uint s = 0; s < 4; ++s) {
          const uint word = state[t * 4 + s];
          if ((word >> 16) > best) {
            best = word >> 16;
            id = s * 65536u + (65535u - (word & 65535u));
          }
        }
        tokens[t] = int(id);
        flags[t] = int(state[TC * 4 + t]);
        """

    // MARK: Three upper bits. `top` and `merge` are shared.

    private static let pack3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack3",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packSource3, header: header3, ensureRowContiguous: true)
    private static let termsKernel3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_terms3",
        inputNames: ["x"], outputNames: ["terms", "norms"],
        source: termsSource3, header: header3, ensureRowContiguous: true)
    private static let scanKernel3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan3",
        inputNames: ["terms", "norms", "bank"], outputNames: ["limits", "guess"],
        source: scanSource3, header: header3, ensureRowContiguous: true)
    private static let seedKernel3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_seed3",
        inputNames: ["terms", "best", "bank"], outputNames: ["seeds"],
        source: seedSource3, header: header3, ensureRowContiguous: true)
    private static let rescueKernel3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_rescue3",
        inputNames: ["terms", "limits", "seeds", "bank"], outputNames: ["state"],
        source: rescueSource3, header: header3, ensureRowContiguous: true, atomicOutputs: true)
    private static let header3 = header + "\n" + splitHeader

    static let splitHeader = """
        inline uint4 plane_unpack3(const device uint* p) {
            const uint3 w = uint3(p[0], p[1], p[2]);
            return uint4(w, (w.x >> 24) | ((w.y >> 24) << 8) | ((w.z >> 24) << 16));
        }

        // `plane_fragments` for three upper and three lower bits.
        inline void plane_fragments3(uint high, uint low, thread float* wf) {
            for (int i = 0; i < 2; ++i) {
                uint q[4];
                for (int j = 0; j < 4; ++j) {
                    const int at = 3 * (j + 4 * i);
                    q[j] = (((high >> at) & 7u) << 3) | ((low >> at) & 7u);
                }
                thread float* w6 = wf + 6 * i;
                w6[0] = q[0];
                w6[1] = (q[1] & 3u) << 6;
                w6[2] = q[1] >> 2;
                w6[3] = (q[2] & 15u) << 4;
                w6[4] = q[2] >> 4;
                w6[5] = q[3] << 2;
            }
        }

        template <typename T, int TC, int TILES>
        inline void plane_exact3(const device uint* bank, const device float* terms, uint tile,
                                uint open, uint lane, thread float (&result)[TC][4]) {
            const device uint* upper = bank + tile * 912;
            const device uint* lower = bank + uint(TILES) * 912 + tile * 768;
            const device uint4* factors = (const device uint4*)(upper + 768);
            for (uint k = 0; k < 8; ++k) {
                const uint4 codes = plane_unpack3(upper + k * 96 + lane * 3);
                const uint4 rest = plane_unpack3(lower + k * 96 + lane * 3);
                const uint4 f = factors[k * 4 + lane / 8];
                float wf[4][12];
                for (int r = 0; r < 4; ++r) plane_fragments3(codes[r], rest[r], wf[r]);
                for (int t = 0; t < TC; ++t) {
                    if ((open & (1u << t)) == 0) continue;
                    const device float* p = terms + (uint(t) * 8 + k) * 288;
                    float xt[8];
                    for (uint i = 0; i < 8; ++i) xt[i] = p[8 * lane + i];
                    plane_scale(xt);
                    const float sum = p[256 + lane];
                    for (int r = 0; r < 4; ++r) {
                        const ushort2 pair = as_type<ushort2>(f[r]);
                        result[t][r] += plane_dot(wf[r], xt, float(as_type<T>(pair.x)),
                                                  float(as_type<T>(pair.y)), sum);
                    }
                }
            }
        }
        """

    // Upper and lower region alike: eight blocks of 32 x 3 uints, 24 bits a row.
    static let packSource3 = """
        constexpr uint TILES = 62080;
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint tile = threadgroup_position_in_grid.z;
        alignas(16) threadgroup float4 parts[8];
        alignas(16) threadgroup float4 sizes[8];
        device uint* upper = bank + tile * 912;
        device uint* lower = bank + TILES * 912 + tile * 768;
        const device ushort* src = (const device ushort*)w
            + tile * 4 * 768 + block * 96 + lane * 3;
        uint4 high = uint4(0), low = uint4(0);
        float4 rest = float4(0.0f);
        float4 size = float4(0.0f);
        for (uint r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768;
          const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
          const uint index = (tile * 4 + r) * 32 + block * 4 + lane / 8;
          const float s = metal::abs(float(scales[index]));
          const float b = metal::abs(float(biases[index]));
          for (uint i = 0; i < 8; ++i) {
            const uint q = uint(bits >> (6 * i)) & 63u;
            high[r] |= (q >> 3) << (3 * i);
            low[r] |= (q & 7u) << (3 * i);
            // 1/64 of 3.5 covers the rounding of the lane sum in bf16.
            const float d = s * (metal::abs(float(q & 7u) - 3.5f) + 0.0546875f);
            rest[r] += d * d;
            const float a = 63.0f * s + b;
            size[r] += a * a;
          }
        }
        // Rows 0...2 in the low 24 bits of three uints, row 3 in their top bytes.
        for (uint i = 0; i < 3; ++i) {
          upper[block * 96 + lane * 3 + i] = high[i] | (((high.w >> (8 * i)) & 255u) << 24);
          lower[block * 96 + lane * 3 + i] = low[i] | (((low.w >> (8 * i)) & 255u) << 24);
        }
        if (lane < 16) {
          const uint index = (tile * 4 + lane % 4) * 32 + block * 4 + lane / 4;
          upper[768 + block * 16 + lane] = as_type<uint>(ushort2(
              as_type<ushort>(scales[index]), as_type<ushort>(biases[index])));
        }
        if (lane < 12 && block == 0) upper[900 + lane] = 0;
        rest = simd_sum(rest);
        size = simd_sum(size);
        if (lane == 0) {
          parts[block] = rest;
          sizes[block] = size;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          for (uint k = 1; k < 8; ++k) {
            rest += parts[k];
            size += sizes[k];
          }
          // 2^-15 of the term sizes is over four times the rounding error of
          // both fp32 sums; the last factor covers this arithmetic itself.
          const float4 limit =
              (metal::sqrt(rest) + metal::sqrt(size) * 0x1p-15f) * (1.0f + 0x1p-10f);
          *(device float4*)(upper + 896) = limit;
        }
        \(KernelScratch.clear("parts sizes"))
        """

    static let termsSource3 = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint block = simdgroup_index_in_threadgroup;
        alignas(16) threadgroup float parts[8];
        const device T* v = x + (t * 8 + block) * 256 + lane * 8;
        device float* p = terms + (t * 8 + block) * 288;
        const float4 a = float4(v[0], v[1], v[2], v[3]);
        const float4 b = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2 * lane] = a;
        ((device float4*)p)[2 * lane + 1] = b;
        p[256 + lane] = plane_lane_sum(v);
        const float part = simd_sum(dot(a, a) + dot(b, b));
        if (lane == 0) parts[block] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          float total = part;
          for (uint k = 1; k < 8; ++k) total += parts[k];
          const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
          // Huge, infinite or NaN: no row may be dropped. Tiny: squares may
          // have been flushed, so keep a floor far below any useful norm.
          norms[t] = norm < 1.0e15f ? metal::max(norm, 1.0e-15f) : INFINITY;
        }
        // The same for the 3-bit scan: element i of eight divided by 8^i, exactly.
        device float4* scaled = (device float4*)(terms + ((TC + t) * 8 + block) * 288);
        scaled[2 * lane] = a * float4(1.0f, 0x1p-3f, 0x1p-6f, 0x1p-9f);
        scaled[2 * lane + 1] = b * float4(0x1p-12f, 0x1p-15f, 0x1p-18f, 0x1p-21f);
        terms[((TC + t) * 8 + block) * 288 + 256 + lane] = p[256 + lane];
        \(KernelScratch.clear("parts"))
        """

    // guess: the highest partial logit of each tile, as a key.
    static let scanSource3 = """
        const uint tile = threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint* upper = bank + tile * 912;
        const device uint4* factors = (const device uint4*)(upper + 768);
        float4 partial[TC];
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) partial[t] = float4(0.0f);
        for (uint k = 0; k < 8; ++k) {
          const uint4 codes = plane_unpack3(upper + k * 96 + lane * 3);
          const uint4 f = factors[k * 4 + lane / 8];
          float4 a[TC], b[TC];
          float sums[TC];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            const device float* p = terms + (uint(TC + t) * 8 + k) * 288;
            a[t] = ((const device float4*)p)[2 * lane];
            b[t] = ((const device float4*)p)[2 * lane + 1];
            sums[t] = p[256 + lane];
          }
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            // Each field keeps its place: `terms` holds x divided by its power of 8.
            const float4 lo = float4(codes[r] & uint4(7u, 56u, 448u, 3584u));
            const float4 hi = float4(codes[r] & uint4(28672u, 229376u, 1835008u, 14680064u));
            const ushort2 pair = as_type<ushort2>(f[r]);
            const float s = float(as_type<T>(pair.x));
            const float s8 = 8.0f * s;
            const float mid = float(as_type<T>(pair.y)) + 3.5f * s;
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              partial[t][r] += s8 * (dot(lo, a[t]) + dot(hi, b[t])) + mid * sums[t];
            }
          }
        }
        const float4 reach = *(const device float4*)(upper + 896);
        const int ids = metal::min(4, LIMIT - int(tile) * 4);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          const float4 sums = simd_sum(partial[t]);
          const float4 top = sums + reach * norms[t];
          if (lane != 0) continue;
          uint most = 0, likely = 0;
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            if (r < ids) {
              most = metal::max(most, plane_key(bfloat(top[r])));
              likely = metal::max(likely, plane_key(bfloat(sums[r])));
            }
          }
          limits[tile * TC + t] = ushort(most);
          guess[tile * TC + t] = ushort(likely);
        }
        """

    static let seedSource3 = """
        const uint t = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        const uint tile = 65535u - (best[t] & 65535u);
        uint key = 0;
        if (tile * 4 < uint(LIMIT)) {
          float result[TC][4] = {};
          plane_exact3<T, TC, TILES>(bank, terms, tile, 1u << t, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int r = 0; r < ids; ++r) {
            const T value = T(simd_sum(result[t][r]));
            if (plane_finite(value)) key = metal::max(key, plane_key(value));
          }
        }
        if (lane == 0) seeds[t] = key;
        """

    static let rescueSource3 = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z;
        uint wanted = 0;
        const uint mine = first + lane * uint(GROUPS);
        if (lane < uint(SPAN) && mine * 4 < uint(LIMIT)) {
          for (int t = 0; t < TC; ++t) {
            if (uint(limits[mine * TC + t]) >= seeds[t]) wanted |= 1u << t;
          }
        }
        uint hits = simd_or(wanted != 0 ? 1u << lane : 0u);
        if (hits == 0) return;
        if (lane == 0) {
          atomic_fetch_add_explicit(&state[TC * 5], popcount(hits), memory_order_relaxed);
        }
        while (hits != 0) {
          const uint at = ctz(hits);
          hits &= hits - 1;
          const uint tile = first + at * uint(GROUPS);
          const uint open = simd_shuffle(wanted, ushort(at));
          float result[TC][4] = {};
          plane_exact3<T, TC, TILES>(bank, terms, tile, open, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int t = 0; t < TC; ++t) {
            if ((open & (1u << t)) == 0) continue;
            for (int r = 0; r < ids; ++r) {
              const T value = T(simd_sum(result[t][r]));
              if (lane != 0) continue;
              if (!plane_finite(value)) {
                atomic_store_explicit(&state[TC * 4 + t], 1u, memory_order_relaxed);
                continue;
              }
              const uint id = tile * 4 + uint(r);
              const uint key = plane_key(value);
              if (key < seeds[t]) continue;
              atomic_fetch_max_explicit(&state[t * 4 + id / 65536u],
                  (key << 16) | (65535u - id % 65536u), memory_order_relaxed);
            }
          }
        }
        """

    // MARK: V3 4-bit upper-only plane (no lower plane, 8-block CS, FP16 inner-dot, draft-seeded).

    private static let headerV3 = header + "\n" + Qwen4ExpLaneSums.header + "\n" + v3Helpers + "\n"
    private static let headerV3F16 = headerV3 + v3F16Helpers + "\n"
    private static let packV3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack_v3",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: makePackV3Source(f16Factors: false), header: headerV3, ensureRowContiguous: true)
    private static let packV3F16 = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack_v3_f16",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank", "tile_inexact"],
        source: makePackV3Source(f16Factors: true), header: headerV3F16, ensureRowContiguous: true)
    private static let termsV3Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_terms_v3",
        inputNames: ["x"], outputNames: ["terms", "scan_x", "sums_hat", "meta"],
        source: termsV3Source, header: headerV3, ensureRowContiguous: true)
    private static func makeScanV3Kernel(
        _ name: String, fp16: Bool, f16: Bool
    ) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: name, inputNames: ["scan_x", "sums_hat", "meta", "bank"],
            outputNames: ["limits", "part_best"],
            source: makeScanV3Source(fp16: fp16, f16Factors: f16),
            header: f16 ? headerV3F16 : headerV3, ensureRowContiguous: true)
    }
    private static let scanV3Kernel = makeScanV3Kernel(
        "qwen4_plane_head_scan_v3", fp16: false, f16: false)
    private static let scanV3FP16Kernel = makeScanV3Kernel(
        "qwen4_plane_head_scan_v3_fp16", fp16: true, f16: false)
    private static let scanV3F16Kernel = makeScanV3Kernel(
        "qwen4_plane_head_scan_v3_f16", fp16: false, f16: true)
    private static let scanV3FP16F16Kernel = makeScanV3Kernel(
        "qwen4_plane_head_scan_v3_fp16_f16", fp16: true, f16: true)
    private static let seedV3Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_seed_v3",
        inputNames: ["terms", "part_best", "seed_tokens", "w", "scales", "biases"],
        outputNames: ["seeds"],
        source: seedV3Source, header: headerV3, ensureRowContiguous: true)
    private static let rescueV3Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_rescue_v3",
        inputNames: ["terms", "limits", "seeds", "w", "scales", "biases"], outputNames: ["state"],
        source: rescueV3Source, header: headerV3, ensureRowContiguous: true, atomicOutputs: true)

    // MARK: K2 head items (each on by default, `=0` keeps today's launch)

    /// K2-1: the V3 rescue with four SIMD groups per 32 tiles. Every group
    /// finds the same survivors; group g scores the hits whose rank is g mod 4,
    /// so a cluster of survivors is scored four at a time instead of one after
    /// another. Each tile's sums are unchanged and the results meet only in
    /// `atomic_fetch_max` / a constant store, so the state is the same bits.
    /// `DARKBLOOM_QWEN4_K2_RESCUE_SPLIT=0` keeps one SIMD group.
    static let k2RescueSplit = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_K2_RESCUE_SPLIT")
    /// K2-2: the V3 seed reduces `part_best` with 1,024 threads instead of 256
    /// (a max, so any order gives the same word).
    /// `DARKBLOOM_QWEN4_K2_SEED_WIDE=0` keeps 256.
    static let k2SeedWide = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_K2_SEED_WIDE")

    static let rescueV3SplitSource: String? = {
        var text = rescueV3Source
        for (old, new) in [
            (
                "const uint lane = thread_index_in_simdgroup;\n",
                "const uint lane = thread_index_in_simdgroup;\nconst uint k2_sg = simdgroup_index_in_threadgroup;\n"
            ),
            (
                "if (lane == 0u) {\n  atomic_fetch_add_explicit",
                "if (lane == 0u && k2_sg == 0u) {\n  atomic_fetch_add_explicit"
            ),
            ("while (hits != 0u) {\n", "uint k2_rank = 0u;\nwhile (hits != 0u) {\n"),
            (
                "hits &= hits - 1u;\n",
                "hits &= hits - 1u;\nif ((k2_rank++ & 3u) != k2_sg) continue;\n"
            ),
        ] {
            guard text.components(separatedBy: old).count == 2 else { return nil }
            text = text.replacingOccurrences(of: old, with: new)
        }
        return text
    }()

    static let seedV3WideSource: String? = {
        var text = seedV3Source
        for (old, new) in [
            ("threadgroup uint sg_best[8];", "threadgroup uint sg_best[32];"),
            ("i += 256u)", "i += 1024u)"),
            ("simd_max(lane < 8u ? sg_best[lane] : 0u)", "simd_max(sg_best[lane])"),
        ] {
            guard text.components(separatedBy: old).count == 2 else { return nil }
            text = text.replacingOccurrences(of: old, with: new)
        }
        return text
    }()

    private static let rescueV3SplitKernel: MLXFast.MLXFastKernel? = rescueV3SplitSource.map {
        MLXFast.metalKernel(
            name: "qwen4_plane_head_rescue_v3_split4",
            inputNames: ["terms", "limits", "seeds", "w", "scales", "biases"],
            outputNames: ["state"],
            source: $0, header: headerV3, ensureRowContiguous: true, atomicOutputs: true)
    }
    private static let seedV3WideKernel: MLXFast.MLXFastKernel? = seedV3WideSource.map {
        MLXFast.metalKernel(
            name: "qwen4_plane_head_seed_v3_wide",
            inputNames: ["terms", "part_best", "seed_tokens", "w", "scales", "biases"],
            outputNames: ["seeds"],
            source: $0, header: headerV3, ensureRowContiguous: true)
    }

    private static let v3Helpers = """
        inline half plane_half_up(float v) {
            if (!(v > 0.0f)) return half(0.0h);
            if (v >= 65504.0f || !isfinite(v)) return half(INFINITY);
            half h = half(v);
            if (float(h) < v) h = as_type<half>(ushort(as_type<ushort>(h) + 1u));
            return h;
        }

        inline void plane_fragments_raw(ulong bits, thread float* wf) {
            for (int i = 0; i < 2; ++i) {
                uint q[4];
                for (int j = 0; j < 4; ++j) q[j] = uint(bits >> (6 * (4 * i + j))) & 63u;
                thread float* w6 = wf + 6 * i;
                w6[0] = q[0];
                w6[1] = (q[1] & 3u) << 6;
                w6[2] = q[1] >> 2;
                w6[3] = (q[2] & 15u) << 4;
                w6[4] = q[2] >> 4;
                w6[5] = q[3] << 2;
            }
        }

        // Single-token 4-row exact 6-bit tile evaluation (0 B register spill in seed).
        template <typename T>
        inline void plane_exact_tile_1t_raw(
            const device uint* w, const device T* scales, const device T* biases,
            const device float* terms, uint tile, uint t, uint lane,
            thread float (&result)[4]
        ) {
            const device ushort* base_w = (const device ushort*)w + tile * 4u * 768u + lane * 3u;
            for (uint k = 0; k < 8; ++k) {
                const device float* p = terms + (t * 8u + k) * 288u;
                float xt[8];
                for (uint i = 0; i < 8; ++i) xt[i] = p[8u * lane + i];
                plane_scale(xt);
                const float sum = p[256u + lane];
                const device ushort* src = base_w + k * 96u;
                for (uint r = 0; r < 4; ++r) {
                    const device ushort* v = src + r * 768u;
                    const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
                    float wf[12];
                    plane_fragments_raw(bits, wf);
                    const uint idx = (tile * 4u + r) * 32u + k * 4u + lane / 8u;
                    result[r] += plane_dot(wf, xt, float(scales[idx]), float(biases[idx]), sum);
                }
            }
        }

        // Single-row exact 6-bit logit for draft token seeding directly from checkpoint.
        template <typename T>
        inline float plane_exact_row_raw(
            const device uint* w, const device T* scales, const device T* biases,
            const device float* terms, uint row_id, uint t, uint lane
        ) {
            const device ushort* base_w = (const device ushort*)w + row_id * 768u + lane * 3u;
            float acc = 0.0f;
            for (uint k = 0; k < 8; ++k) {
                const device ushort* v = base_w + k * 96u;
                const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
                float wf[12];
                plane_fragments_raw(bits, wf);
                const uint idx = row_id * 32u + k * 4u + lane / 8u;
                const device float* p = terms + (t * 8u + k) * 288u;
                float xt[8];
                for (uint i = 0; i < 8; ++i) xt[i] = p[8u * lane + i];
                plane_scale(xt);
                acc += plane_dot(wf, xt, float(scales[idx]), float(biases[idx]), p[256u + lane]);
            }
            return simd_sum(acc);
        }

        // Exact 6-bit packed-head partials directly from checkpoint weights (zero lower plane).
        template <typename T, int TC>
        inline void plane_exact_raw(
            const device uint* w, const device T* scales, const device T* biases,
            const device float* terms, uint tile, uint open, uint lane,
            thread float (&result)[TC][4]
        ) {
            const device ushort* base_w = (const device ushort*)w + tile * 4u * 768u + lane * 3u;
            for (uint k = 0; k < 8; ++k) {
                const device ushort* src = base_w + k * 96u;
                float wf[4][12], sc[4], bi[4];
                for (uint r = 0; r < 4; ++r) {
                    const device ushort* v = src + r * 768u;
                    const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
                    plane_fragments_raw(bits, wf[r]);
                    const uint idx = (tile * 4u + r) * 32u + k * 4u + lane / 8u;
                    sc[r] = float(scales[idx]);
                    bi[r] = float(biases[idx]);
                }
                for (int t = 0; t < TC; ++t) {
                    if ((open & (1u << t)) == 0) continue;
                    const device float* p = terms + (uint(t) * 8u + k) * 288u;
                    float xt[8];
                    for (uint i = 0; i < 8; ++i) xt[i] = p[8u * lane + i];
                    plane_scale(xt);
                    const float sum = p[256u + lane];
                    for (int r = 0; r < 4; ++r) {
                        result[t][r] += plane_dot(wf[r], xt, sc[r], bi[r], sum);
                    }
                }
            }
        }
        """

    /// 16-bit exact factor codec (`s == bf16(-b / n)`, `n in [29, 60]`).
    private static let v3F16Helpers = """
        constant float kPlaneRcp[32] = {
          1.f/29.f,1.f/30.f,1.f/31.f,1.f/32.f,1.f/33.f,1.f/34.f,1.f/35.f,1.f/36.f,
          1.f/37.f,1.f/38.f,1.f/39.f,1.f/40.f,1.f/41.f,1.f/42.f,1.f/43.f,1.f/44.f,
          1.f/45.f,1.f/46.f,1.f/47.f,1.f/48.f,1.f/49.f,1.f/50.f,1.f/51.f,1.f/52.f,
          1.f/53.f,1.f/54.f,1.f/55.f,1.f/56.f,1.f/57.f,1.f/58.f,1.f/59.f,1.f/60.f
        };
        inline half2 plane_decode_f16(ushort code) {
          const ushort bu = (code & 0x8000u) | (ushort((code >> 5u) & 0x03ffu) + ushort(118u << 7u));
          const float b = as_type<float>(uint(bu) << 16u);
          const float s = float(bfloat(-b * kPlaneRcp[code & 31u]));
          return half2(half(4.0f * s), half(b + 1.5f * s));
        }
        """

    private static func makePackV3Source(f16Factors: Bool) -> String {
        let strideU = f16Factors ? "1104u" : "1168u"
        let reachOff = f16Factors ? "1088u" : "1152u"
        let badDecl = f16Factors ? "alignas(16) threadgroup uint tg_bad[8];" : ""
        let factorStore =
            f16Factors
            ? """
            uint bad = 0u;
            if (lane < 16u) {
              const uint idx = (tile * 4u + lane % 4u) * 32u + block * 4u + lane / 4u;
              const bfloat sb = scales[idx], bb = biases[idx];
              const float s = float(sb), b = float(bb);
              const half h_s4 = half(4.0f * s), h_mid = half(b + 1.5f * s);
              const ushort bu = as_type<ushort>(bb);
              const uint bexp = (uint(bu) >> 7u) & 0xffu;
              ushort code = 0u; bool exact = false;
              if (bexp >= 118u && bexp <= 125u && isfinite(s) && s != 0.0f && isfinite(h_s4) && isfinite(h_mid)
                  && (!FP16 || metal::abs(float(h_s4)) <= 0.03125f)) {
                const int nc = int(metal::rint(-b / s));
                const ushort base_code = (bu & 0x8000u) | ushort((bexp - 118u) << 12u) | ushort((bu & 0x7fu) << 5u);
                const uint want_bits = as_type<uint>(half2(h_s4, h_mid));
                for (int d = 0; d < 3; ++d) {
                  const int cand = nc + (d == 0 ? 0 : (d == 1 ? -1 : 1));
                  if (cand < 29 || cand > 60) continue;
                  const ushort tc = base_code | ushort(cand - 29);
                  if (as_type<uint>(plane_decode_f16(tc)) == want_bits) { code = tc; exact = true; break; }
                }
              }
              ((device ushort*)(upper + 1024u))[block * 16u + lane] = code;
              if (!exact) bad = 1u;
            }
            bad = simd_sum(bad);
            if (lane == 0u) tg_bad[block] = bad;
            """
            : """
            if (lane < 16u) {
              const uint idx = (tile * 4u + lane % 4u) * 32u + block * 4u + lane / 4u;
              const float s = float(scales[idx]), b = float(biases[idx]);
              upper[1024u + block * 16u + lane] = as_type<uint>(half2(half(4.0f * s), half(b + 1.5f * s)));
            }
            """
        let badEpilogue =
            f16Factors
            ? """
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u && block == 0u) {
              uint tot = 0u; for (uint k = 0; k < 8u; ++k) tot += tg_bad[k];
              tile_inexact[tile] = tot;
            }
            """ : ""
        return """
            const uint lane = thread_position_in_threadgroup.x;
            const uint block = thread_position_in_threadgroup.y;
            const uint tile = threadgroup_position_in_grid.z;
            \(badDecl)
            device uint* upper = bank + tile * \(strideU);
            const device ushort* src = (const device ushort*)w + tile * 4u * 768u + block * 96u + lane * 3u;
            uint4 high = uint4(0);
            float4 rest = float4(0.0f), hi_sq = float4(0.0f), size = float4(0.0f);
            for (uint r = 0; r < 4; ++r) {
              const device ushort* v = src + r * 768u;
              const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
              const uint idx = (tile * 4u + r) * 32u + block * 4u + lane / 8u;
              const float s_raw = float(scales[idx]), b_raw = float(biases[idx]);
              const half h_s4 = half(4.0f * s_raw), h_mid = half(b_raw + 1.5f * s_raw);
              const float s4_h = float(h_s4), mid_h = float(h_mid);
              if (!isfinite(h_s4) || !isfinite(h_mid) || (FP16 && metal::abs(s4_h) > 0.03125f)) rest[r] = INFINITY;
              for (uint i = 0; i < 8; ++i) {
                const uint q = uint(bits >> (6 * i)) & 63u, hi = q >> 2;
                high[r] |= hi << (8 * (i % 4) + 4 * (i / 4));
                const float d = metal::abs((float(q) * s_raw + b_raw) - (float(hi) * s4_h + mid_h))
                    + metal::abs(mid_h - b_raw) * 0.015625f;
                rest[r] += d * d;
                const float wh = metal::abs(float(hi) * s4_h);
                hi_sq[r] += wh * wh;
                const float a = 63.0f * metal::abs(s_raw) + metal::abs(b_raw);
                size[r] += a * a;
              }
            }
            ((device uint4*)(upper + block * 128u))[lane] = high;
            \(factorStore)
            rest = simd_sum(rest); hi_sq = simd_sum(hi_sq); size = simd_sum(size);
            if (lane == 0u) {
              const float hi_fac = FP16 ? 0x1.4p-8f : 0x1p-11f;
              const float4 bound = (metal::sqrt(rest) + metal::sqrt(hi_sq) * hi_fac
                  + metal::sqrt(size) * 0x1p-14f) * (1.0f + 0x1p-9f);
              half4 hb; for (uint r = 0; r < 4; ++r) hb[r] = plane_half_up(bound[r]);
              ((device half4*)(upper + \(reachOff)))[block] = hb;
            }
            \(badEpilogue)
            \(f16Factors ? KernelScratch.clear("tg_bad") : "")
            """
    }

    private static let termsV3Source = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint block = simdgroup_index_in_threadgroup;
        alignas(16) threadgroup float parts[8];
        alignas(16) threadgroup float tg_inv[1];
        const device T* v = x + (t * 8u + block) * 256u + lane * 8u;
        device float* p = terms + (t * 8u + block) * 288u;
        const float4 a = float4(v[0], v[1], v[2], v[3]);
        const float4 b = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2u * lane] = a;
        ((device float4*)p)[2u * lane + 1u] = b;
        const float lsum = plane_lane_sum(v);
        p[256u + lane] = lsum;
        const float part = simd_sum(dot(a, a) + dot(b, b));
        if (lane == 0u) parts[block] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float tot = parts[0];
          for (uint k = 1; k < 8; ++k) tot += parts[k];
          const float norm = metal::sqrt(tot) * (1.0f + 0x1p-10f);
          const bool ok = isfinite(norm) && norm < 1.0e15f && tot > 0.0f;
          const float sn = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
          const float inv = ok ? (1.0f / sn) : 0.0f;
          tg_inv[0] = inv;
          for (uint k = 0; k < 8; ++k) {
            meta[t * 16u + k] = ok ? (metal::sqrt(metal::max(parts[k], 0.0f)) * inv + 1.0e-5f) : 1.0f;
          }
          meta[t * 16u + 8u] = sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = tg_inv[0];
        device half4* hx = (device half4*)(scan_x + (t * 8u + block) * 256u);
        hx[2u * lane] = half4(a * inv);
        hx[2u * lane + 1u] = half4(b * inv);
        sums_hat[(t * 8u + block) * 32u + lane] = lsum * inv;
        \(KernelScratch.clear("parts tg_inv"))
        """

    private static func makeScanV3Source(fp16: Bool, f16Factors: Bool) -> String {
        let unpack =
            fp16
            ? """
            const half4 lo = half4(c & uchar4(15));
            const half4 hi = half4(c >> uchar4(4));
            """
            : """
            const float4 lo = float4(c & uchar4(15));
            const float4 hi = float4(c >> uchar4(4));
            """
        let accum =
            fp16
            ? """
            const half d8 = dot(lo, a[t]) + dot(hi, b[t]);
            partial[t][r] = fma(s4, float(d8), fma(mid, sums[t], partial[t][r]));
            """
            : """
            partial[t][r] += s4 * (dot(lo, float4(a[t])) + dot(hi, float4(b[t])))
                + mid * sums[t];
            """
        // Additive subnormal slack: 8 blocks x 0x1p-15f = 0x1p-12f for FP16 inner-dot.
        let errInit = fp16 ? "0x1p-12f" : "0.0f"
        let tgFacDecl = f16Factors ? "alignas(16) threadgroup half2 tg_fac[4][128];" : ""
        let tileSetup =
            f16Factors
            ? """
            const device uint* upper = bank + tile * 1104u;
            const ushort4 c4 = ((const device ushort4*)(upper + 1024u))[lane];
            tg_fac[sg][lane * 4u + 0u] = plane_decode_f16(c4.x);
            tg_fac[sg][lane * 4u + 1u] = plane_decode_f16(c4.y);
            tg_fac[sg][lane * 4u + 2u] = plane_decode_f16(c4.z);
            tg_fac[sg][lane * 4u + 3u] = plane_decode_f16(c4.w);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            """
            : """
            const device uint* upper = bank + tile * 1168u;
            const device uint4* factors = (const device uint4*)(upper + 1024u);
            """
        let factorPrep =
            f16Factors
            ? "const uint fbase = k * 16u + (lane >> 3u) * 4u;"
            : "const uint4 f = factors[k * 4u + lane / 8u];"
        let factorLoad =
            f16Factors
            ? "const half2 sm = tg_fac[sg][fbase + uint(r)];"
            : "const half2 sm = as_type<half2>(f[r]);"
        let reachOffset = f16Factors ? "1088u" : "1152u"
        return """
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tg = threadgroup_position_in_grid.z;
            const uint tile = tg * 4u + sg;
            alignas(16) threadgroup uint tg_words[TC][4];
            \(tgFacDecl)
            if (tile * 4u < uint(LIMIT)) {
              \(tileSetup)
              float partial[TC][4];
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                partial[t][0] = 0.0f; partial[t][1] = 0.0f;
                partial[t][2] = 0.0f; partial[t][3] = 0.0f;
              }
              for (uint k = 0; k < 8; ++k) {
                const uint4 codes = ((const device uint4*)(upper + k * 128u))[lane];
                \(factorPrep)
                half4 a[TC], b[TC];
                float sums[TC];
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TC; ++t) {
                  const device half4* hx = (const device half4*)(scan_x + (uint(t) * 8u + k) * 256u);
                  a[t] = hx[2u * lane];
                  b[t] = hx[2u * lane + 1u];
                  sums[t] = sums_hat[(uint(t) * 8u + k) * 32u + lane];
                }
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < 4; ++r) {
                  const uchar4 c = as_type<uchar4>(codes[r]);
                  \(unpack)
                  \(factorLoad)
                  const float s4 = float(sm.x), mid = float(sm.y);
                  _Pragma("clang loop unroll(full)")
                  for (int t = 0; t < TC; ++t) {
                    \(accum)
                  }
                }
              }
              const device half* reach_h = (const device half*)(upper + \(reachOffset));
              const uint ids = uint(metal::min(4, LIMIT - int(tile) * 4));
              constexpr int LS = (TC <= 2) ? 8 : 16;
              float flat[LS];
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < LS; ++i) flat[i] = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                for (int r = 0; r < 4; ++r) flat[t * 4 + r] = partial[t][r];
              }
              const float val_hat = qwen4_lane_sum<LS>(flat, lane);
              const uint t_me = lane >> 2u, r_me = lane & 3u;
              uint key_r = 0u, seed_r = 0u;
              if (lane < uint(TC * 4) && r_me < ids) {
                const device float* mt = meta + t_me * 16u;
                const float norm_t = mt[8u];
                float top_r;
                if (isfinite(norm_t)) {
                  float err = \(errInit);
                  _Pragma("clang loop unroll(full)")
                  for (uint b = 0; b < 8; ++b) err += float(reach_h[b * 4u + r_me]) * mt[b];
                  top_r = (val_hat + err) * norm_t;
                  seed_r = plane_key(bfloat(val_hat * norm_t));
                } else {
                  top_r = INFINITY;
                }
                key_r = plane_key(bfloat(top_r));
              }
              key_r = metal::max(key_r, simd_shuffle_down(key_r, 2));
              key_r = metal::max(key_r, simd_shuffle_down(key_r, 1));
              seed_r = metal::max(seed_r, simd_shuffle_down(seed_r, 2));
              seed_r = metal::max(seed_r, simd_shuffle_down(seed_r, 1));
              if ((lane & 3u) == 0u && t_me < uint(TC)) {
                limits[tile * uint(TC) + t_me] = ushort(key_r);
                tg_words[t_me][sg] = (seed_r << 16) | (65535u - tile);
              }
            } else if (lane < uint(TC)) {
              limits[tile * uint(TC) + lane] = 0;
              tg_words[lane][sg] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane < uint(TC)) {
              part_best[tg * uint(TC) + lane] = metal::max(
                  metal::max(tg_words[lane][0], tg_words[lane][1]),
                  metal::max(tg_words[lane][2], tg_words[lane][3]));
            }
            \(KernelScratch.clear("tg_words" + (f16Factors ? " tg_fac" : "")))
            """
    }

    private static let seedV3Source = """
        const uint t = threadgroup_position_in_grid.z;
        const uint tid_x = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        alignas(16) threadgroup uint sg_best[8];
        uint bw = 0u;
        for (uint i = tid_x; i < uint(PART_COUNT); i += 256u) {
          bw = metal::max(bw, part_best[i * uint(TC) + t]);
        }
        bw = simd_max(bw);
        if (lane == 0u) sg_best[sg] = bw;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
          const uint tw = simd_max(lane < 8u ? sg_best[lane] : 0u);
          const uint tile = 65535u - (tw & 65535u);
          uint key = 0u;
          if (tile * 4u < uint(LIMIT)) {
            float result[4] = {};
            plane_exact_tile_1t_raw<T>(w, scales, biases, terms, tile, t, lane, result);
            const float val = qwen4_lane_sum<4>(result, lane);
            const int ids = metal::min(4, LIMIT - int(tile) * 4);
            uint k_me = 0u;
            if (int(lane) < ids) {
              const T value = T(val);
              if (plane_finite(value)) k_me = plane_key(value);
            }
            k_me = metal::max(k_me, simd_shuffle_down(k_me, 2));
            k_me = metal::max(k_me, simd_shuffle_down(k_me, 1));
            key = k_me;
          }
          const int draft_id = seed_tokens[t];
          if (draft_id >= 0 && draft_id < LIMIT && (uint(draft_id) >> 2u) != tile) {
            const float dval = plane_exact_row_raw<T>(w, scales, biases, terms, uint(draft_id), t, lane);
            const T dv = T(dval);
            if (plane_finite(dv)) key = metal::max(key, plane_key(dv));
          }
          if (lane == 0u) seeds[t] = key;
        }
        \(KernelScratch.clear("sg_best"))
        """

    private static let rescueV3Source = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z * 32u;
        uint wanted = 0u;
        if ((first + lane) * 4u < uint(LIMIT)) {
          for (int t = 0; t < TC; ++t) {
            if (uint(limits[(first + lane) * uint(TC) + uint(t)]) >= seeds[t]) wanted |= 1u << t;
          }
        }
        uint hits = simd_or(wanted != 0u ? 1u << lane : 0u);
        if (hits == 0u) return;
        if (lane == 0u) {
          atomic_fetch_add_explicit(&state[TC * 5], popcount(hits), memory_order_relaxed);
        }
        while (hits != 0u) {
          const uint at = ctz(hits);
          hits &= hits - 1u;
          const uint tile = first + at;
          const uint open = simd_shuffle(wanted, ushort(at));
          float result[TC][4] = {};
          plane_exact_raw<T, TC>(w, scales, biases, terms, tile, open, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int t = 0; t < TC; ++t) {
            if ((open & (1u << t)) == 0u) continue;
            const float val = qwen4_lane_sum<4>(result[t], lane);
            if (int(lane) < ids) {
              const T value = T(val);
              if (!plane_finite(value)) {
                atomic_store_explicit(&state[TC * 4 + t], 1u, memory_order_relaxed);
                continue;
              }
              const uint id = tile * 4u + lane;
              const uint key = plane_key(value);
              if (key < seeds[t]) continue;
              atomic_fetch_max_explicit(&state[t * 4 + int(id >> 16)],
                  (key << 16) | (65535u - (id & 65535u)), memory_order_relaxed);
            }
          }
        }
        """

    static let naxL2OptEnabled = Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_PLANE_NAX_L2OPT")
    static let rescueTC8NoSpillEnabled = Qwen4ExpWave6Gates.optIn(
        "DARKBLOOM_QWEN4_PLANE_RESCUE_TC8_NOSPILL")

    private static let rescueV3TC8NoSpillKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_rescue_v3_tc8_nospill",
        inputNames: ["terms", "limits", "seeds", "w", "scales", "biases"],
        outputNames: ["state"],
        source: rescueV3TC8NoSpillSource, header: headerV3, ensureRowContiguous: true,
        atomicOutputs: true)

    private static let rescueV3TC8SplitNoSpillKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_rescue_v3_tc8_split4_nospill",
        inputNames: ["terms", "limits", "seeds", "w", "scales", "biases"],
        outputNames: ["state"],
        source: rescueV3TC8NoSpillSource,
        header: "\(headerV3)#define RESCUE_SPLIT4 1\n",
        ensureRowContiguous: true, atomicOutputs: true)

    private static let rescueV3TC8NoSpillSource = """
        const uint lane = thread_index_in_simdgroup;
        #ifdef RESCUE_SPLIT4
        const uint k2_sg = simdgroup_index_in_threadgroup;
        #endif
        const uint first = threadgroup_position_in_grid.z * 32u;
        uint wanted = 0u;
        if ((first + lane) * 4u < uint(LIMIT)) {
          for (int t = 0; t < 8; ++t) {
            if (uint(limits[(first + lane) * 8u + uint(t)]) >= seeds[t]) wanted |= 1u << t;
          }
        }
        uint hits = simd_or(wanted != 0u ? 1u << lane : 0u);
        if (hits == 0u) return;
        #ifdef RESCUE_SPLIT4
        if (lane == 0u && k2_sg == 0u) {
        #else
        if (lane == 0u) {
        #endif
          atomic_fetch_add_explicit(&state[40], popcount(hits), memory_order_relaxed);
        }
        #ifdef RESCUE_SPLIT4
        uint work_rank = 0u;
        #endif
        while (hits != 0u) {
          const uint at = ctz(hits);
          hits &= hits - 1u;
          const uint tile = first + at;
          uint open = simd_shuffle(wanted, ushort(at));
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          const device ushort* base_w = (const device ushort*)w + tile * 4u * 768u + lane * 3u;
          while (open != 0u) {
            const uint t = ctz(open);
            open &= open - 1u;
            #ifdef RESCUE_SPLIT4
            if ((work_rank++ & 3u) != k2_sg) continue;
            #endif
            float res[4] = {};
            for (uint k = 0; k < 8; ++k) {
              const device float* p = terms + (t * 8u + k) * 288u;
              float xt[8];
              for (uint i = 0; i < 8; ++i) xt[i] = p[8u * lane + i];
              plane_scale(xt);
              const float sum = p[256u + lane];
              const device ushort* src = base_w + k * 96u;
              _Pragma("clang loop unroll_count(2)")
              for (uint r = 0; r < 4; ++r) {
                const device ushort* v = src + r * 768u;
                const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
                float wf[12];
                plane_fragments_raw(bits, wf);
                const uint idx = (tile * 4u + r) * 32u + k * 4u + lane / 8u;
                res[r] += plane_dot(wf, xt, float(scales[idx]), float(biases[idx]), sum);
              }
            }
            const float val = qwen4_lane_sum<4>(res, lane);
            if (int(lane) < ids) {
              const T value = T(val);
              if (!plane_finite(value)) {
                atomic_store_explicit(&state[32 + t], 1u, memory_order_relaxed);
                continue;
              }
              const uint id = tile * 4u + lane;
              const uint key = plane_key(value);
              if (key < seeds[t]) continue;
              atomic_fetch_max_explicit(&state[t * 4 + int(id >> 16)],
                  (key << 16) | (65535u - (id & 65535u)), memory_order_relaxed);
            }
          }
        }
        """

    // MARK: Paired 8-row Metal 4.1 NAX fp4_e2m1 screening + exact 6-bit rescue

    private static func packNAXBank(sources: [MLXArray]) -> [MLXArray]? {
        try? withError { error -> [MLXArray]? in
            let packK = Self.naxL2OptEnabled ? packNAXFP4L2OptKernel : packNAXFP4Kernel
            let packed = packK(
                sources,
                grid: (32, 8, Self.n), threadGroup: (32, 8, 1),
                outputShapes: [[Self.n, 1024], [Self.n], [Self.n, 8]],
                outputDTypes: [.uint8, .float32, .float16])
            guard packed.count == 3 else { return nil }
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(packed)
            return packed
        }
    }

    private static func probeSeedHint(index: Int, rows: Int, limit: Int, ref: MLXArray) -> MLXArray
    {
        if index % 3 == 0 { return ref }
        var sv: [Int32] = []
        sv.reserveCapacity(rows)
        for r in 0 ..< rows {
            if index % 3 == 1 {
                sv.append(
                    Int32(r == rows - 1 ? -1 : (r == 0 ? limit : (index * 131 + r * 997) % limit)))
            } else {
                sv.append(Int32(r % 2 == 0 ? (Self.n - 1) : ((index * 503 + r * 17) % limit)))
            }
        }
        return MLXArray(sv)
    }

    private static func prepareRow24NAX(
        rows: Int, packed: [MLXArray], sources: [MLXArray], planes: MLXArray, incumbent: Route,
        limit: Int, full: @escaping (MLXArray) -> MLXArray
    ) -> NAXRoute? {
        try? withError { error -> NAXRoute? in
            let pc = (limit + 63) / 64
            let limTiles = max(Self.tiles, pc * 16)
            let useWide = Self.k2SeedWide && Self.seedV3WideKernel != nil
            let seedK = useWide ? Self.seedV3WideKernel! : seedV3Kernel
            let seedT = useWide ? 1024 : 256
            let useSplit = Self.k2RescueSplit && Self.rescueV3SplitKernel != nil
            let rk = useSplit ? Self.rescueV3SplitKernel! : rescueV3Kernel
            let sgs = useSplit ? 4 : 1
            let cand = NAXRoute(
                rows: rows, wNAX: packed[0], rowScale: packed[1], bounds: packed[2],
                terms: termsMultiNAXKernel.prepare(
                    template: [("T", DType.bfloat16), ("TC", rows)],
                    grid: (256, 8, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[rows, 8, 288], [8, 2048], [rows, 16]],
                    outputDTypes: [.float32, .float16, .float32]),
                scan: scanPair8NAXFP4Kernel.prepare(
                    template: [
                        ("T", DType.bfloat16), ("TC", rows), ("M_NAX", 8), ("LIMIT", limit),
                        ("N_ROWS", Self.n),
                    ],
                    grid: (128, 1, pc), threadGroup: (128, 1, 1),
                    outputShapes: [[limTiles, rows], [pc, rows]], outputDTypes: [.uint16, .uint32]),
                seeds: seedK.prepare(
                    template: [
                        ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("PART_COUNT", pc),
                    ],
                    grid: (seedT, 1, rows), threadGroup: (seedT, 1, 1),
                    outputShapes: [[rows]], outputDTypes: [.uint32]),
                rescue: rk.prepare(
                    template: [("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit)],
                    grid: (32, sgs, (limit + 127) / 128), threadGroup: (32, sgs, 1),
                    outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
                merge: mergeKernel.prepare(
                    template: [("TC", rows)], grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
                    outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]))
            try error.check()
            let ps = Self.probes(rows: rows, limit: limit, sources: sources)
            for (idx, x) in ps.enumerated() {
                let out = cand.run(x, sources)
                guard out.count == 3,
                    let ref = CBv2ParallelArgMax.pick(
                        full(x).reshaped([rows, Self.n]), validVocab: limit)
                else { return nil }
                var checks = [
                    all(out[1] .== ref.nonFinite),
                    all((out[0] .== ref.tokens) .|| (ref.nonFinite .!= 0)),
                ]
                if idx < 6 || (idx >= 48 && idx < 54) || idx >= ps.count - 8 {
                    let s = cand.run(
                        x, sources,
                        seedTokens: probeSeedHint(
                            index: idx, rows: rows, limit: limit, ref: ref.tokens))
                    guard s.count == 3 else { return nil }
                    checks.append(all(s[1] .== ref.nonFinite))
                    checks.append(all((s[0] .== ref.tokens) .|| (ref.nonFinite .!= 0)))
                }
                try checkedEval(checks)
                guard checks.allSatisfy({ $0.item(Bool.self) }) else {
                    FileHandle.standardError.write(
                        Data("[qwen4-plane-head-row24] rows=\(rows) MISMATCH\n".utf8))
                    return nil
                }
            }
            let forced = Self.row24FastMode == "nax"
            let faster: Bool
            if forced {
                faster = true
            } else {
                faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "plane head nax vs v3 f16 rows=\(rows)", outputs: 2, trials: 16, cutoff: 0.985
                ) { alt, i in
                    let x = ps[i % 6]
                    return Array(
                        (alt ? cand.run(x, sources) : incumbent.run(x, planes, sources)).prefix(2))
                }
            }
            try error.check()
            FileHandle.standardError.write(
                Data(
                    "[qwen4-plane-head-row24] rows=\(rows) nax fp4: \(ps.count)/\(ps.count) ok, \(forced ? "forced" : (faster ? "selected" : "kept v3"))\n"
                        .utf8))
            return faster ? cand : nil
        }
    }

    private static func preparePair8(
        packed: [MLXArray], sources: [MLXArray], planes: MLXArray, route4: Route, limit: Int,
        full: @escaping (MLXArray) -> MLXArray
    ) -> Pair8? {
        let built: Pair8? = try? withError { error -> Pair8? in
            let pc = (limit + 63) / 64
            let limTiles = max(Self.tiles, pc * 16)
            let useSeedWide = Self.k2SeedWide && Self.seedV3WideKernel != nil
            let seedK = useSeedWide ? Self.seedV3WideKernel! : seedV3Kernel
            let seedThreads = useSeedWide ? 1024 : 256
            let seedsLaunch = seedK.prepare(
                template: [
                    ("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("PART_COUNT", pc),
                ],
                grid: (seedThreads, 1, 8), threadGroup: (seedThreads, 1, 1),
                outputShapes: [[8]], outputDTypes: [.uint32])
            let useRescueSplit = Self.k2RescueSplit
            let rescueLaunch: MLXFast.MLXFastKernel.Launch
            if Self.rescueTC8NoSpillEnabled {
                let rk = useRescueSplit ? rescueV3TC8SplitNoSpillKernel : rescueV3TC8NoSpillKernel
                let sgs = useRescueSplit ? 4 : 1
                rescueLaunch = rk.prepare(
                    template: [("T", DType.bfloat16), ("LIMIT", limit)],
                    grid: (32, sgs, (limit + 127) / 128), threadGroup: (32, sgs, 1),
                    outputShapes: [[41]], outputDTypes: [.uint32], initValue: 0)
            } else {
                let splitStock = useRescueSplit && Self.rescueV3SplitKernel != nil
                let rk = splitStock ? Self.rescueV3SplitKernel! : rescueV3Kernel
                let sgs = splitStock ? 4 : 1
                rescueLaunch = rk.prepare(
                    template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit)],
                    grid: (32, sgs, (limit + 127) / 128), threadGroup: (32, sgs, 1),
                    outputShapes: [[41]], outputDTypes: [.uint32], initValue: 0)
            }
            let cand = Pair8(
                wNAX: packed[0], rowScale: packed[1], bounds: packed[2],
                terms: termsPair8NAXKernel.prepare(
                    template: [("T", DType.bfloat16)],
                    grid: (256, 8, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[8, 8, 288], [8, 2048], [8, 16]],
                    outputDTypes: [.float32, .float16, .float32]),
                scan: scanPair8NAXFP4Kernel.prepare(
                    template: [
                        ("T", DType.bfloat16), ("TC", 8), ("M_NAX", 8),
                        ("LIMIT", limit), ("N_ROWS", Self.n),
                    ],
                    grid: (128, 1, pc), threadGroup: (128, 1, 1),
                    outputShapes: [[limTiles, 8], [pc, 8]],
                    outputDTypes: [.uint16, .uint32]),
                seeds: seedsLaunch,
                rescue: rescueLaunch,
                merge: mergePair8Kernel.prepare(
                    grid: (8, 1, 1), threadGroup: (8, 1, 1),
                    outputShapes: [[4], [4], [4], [4]],
                    outputDTypes: [.int32, .int32, .int32, .int32]))
            try error.check()

            let probes8 = Self.probes(rows: 8, limit: limit, sources: sources)
            var pairs: [(MLXArray, MLXArray)] = []
            pairs.reserveCapacity(probes8.count)
            var launched = true
            let exact = try Qwen4ExpCheckBatch.allHold(
                probes8.count, check: { try error.check() }
            ) { probeIndex in
                let x = probes8[probeIndex]
                let pa = contiguous(x[0..., 0 ..< 4, 0...])
                let pb = contiguous(x[0..., 4 ..< 8, 0...])
                let out = cand.run(pa, pb, sources)
                guard out.count == 5,
                    let reference = CBv2ParallelArgMax.pick(
                        full(x).reshaped([8, Self.n]), validVocab: limit)
                else {
                    launched = false
                    return nil
                }
                let gotTokens = concatenated([out[0], out[2]], axis: 0)
                let gotFlags = concatenated([out[1], out[3]], axis: 0)
                var checks = [
                    all(gotFlags .== reference.nonFinite),
                    all((gotTokens .== reference.tokens) .|| (reference.nonFinite .!= 0)),
                ]
                if probeIndex < 6 || (probeIndex >= 48 && probeIndex < 54) || probeIndex >= 96 {
                    let seedHint: MLXArray
                    if probeIndex % 3 == 0 {
                        seedHint = reference.tokens
                    } else if probeIndex % 3 == 1 {
                        seedHint = MLXArray(
                            (0 ..< 8).map {
                                Int32(
                                    $0 == 7
                                        ? -1
                                        : ($0 == 0 ? limit : (probeIndex * 131 + $0 * 997) % limit))
                            })
                    } else {
                        seedHint = MLXArray(
                            (0 ..< 8).map {
                                Int32(
                                    $0 % 2 == 0
                                        ? (Self.n - 1) : ((probeIndex * 503 + $0 * 17) % limit))
                            })
                    }
                    let seeded = cand.run(pa, pb, sources, seedTokens: seedHint)
                    guard seeded.count == 5 else {
                        launched = false
                        return nil
                    }
                    let sTokens = concatenated([seeded[0], seeded[2]], axis: 0)
                    let sFlags = concatenated([seeded[1], seeded[3]], axis: 0)
                    checks.append(all(sFlags .== reference.nonFinite))
                    checks.append(
                        all((sTokens .== reference.tokens) .|| (reference.nonFinite .!= 0)))
                }
                pairs.append((pa, pb))
                return checks
            }
            guard exact else {
                let why = launched ? "probe MISMATCH" : "probe execution failed"
                FileHandle.standardError.write(
                    Data("[qwen4-plane-head-pair8] nax fp4: \(why), disabled\n".utf8))
                return nil
            }
            let faster =
                try Self.mode == "force"
                || Qwen4ExpKernelChoice.preferAlternative(
                    "plane head pair8 nax vs 2x4", outputs: 4
                ) { alternative, i in
                    let (pa, pb) = pairs[i % 3]
                    if alternative {
                        return Array(cand.run(pa, pb, sources).prefix(4))
                    }
                    let ra = route4.run(pa, planes, sources)
                    let rb = route4.run(pb, planes, sources)
                    guard ra.count == 3, rb.count == 3 else { return [] }
                    return [ra[0], ra[1], rb[0], rb[1]]
                }
            try error.check()
            let l2s = Self.naxL2OptEnabled ? "on" : "off"
            let rns = Self.rescueTC8NoSpillEnabled ? (useRescueSplit ? "split4" : "on") : "off"
            let sws = useSeedWide ? "1024" : "256"
            let sel = faster ? "yes" : "no"
            let summary =
                "[qwen4-plane-head-pair8] nax fp4: \(probes8.count)/\(probes8.count) probes ok, "
                + "l2opt=\(l2s) seed=\(sws) rescue_nospill=\(rns) selected=\(sel)\n"
            FileHandle.standardError.write(Data(summary.utf8))
            return faster ? cand : nil
        }
        if built == nil {
            FileHandle.standardError.write(
                Data("[qwen4-plane-head-pair8] nax fp4: off\n".utf8))
        }
        return built
    }

    private static let fp4QuantHelper = """
        inline uint fp4_quant_code(float v, thread float& qval) {
            const uint sign = v < 0.0f ? 8u : 0u;
            const float a = metal::abs(v);
            uint c;
            if (a < 0.25f)      { c = 0u; qval = 0.0f; }
            else if (a < 0.75f) { c = 1u; qval = 0.5f; }
            else if (a < 1.25f) { c = 2u; qval = 1.0f; }
            else if (a < 1.75f) { c = 3u; qval = 1.5f; }
            else if (a < 2.5f)  { c = 4u; qval = 2.0f; }
            else if (a < 3.5f)  { c = 5u; qval = 3.0f; }
            else if (a < 5.0f)  { c = 6u; qval = 4.0f; }
            else                { c = 7u; qval = 6.0f; }
            if (sign) qval = -qval;
            return sign | c;
        }
        """

    private static let headerPair8NAX =
        "#include <metal_tensor>\n"
        + "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        + headerV3 + "\n"
        + "using namespace mpp::tensor_ops;\n"

    private static let packNAXFP4Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack_nax_fp4",
        inputNames: ["w", "scales", "biases"],
        outputNames: ["w_out", "row_scale", "bounds"],
        source: packNAXFP4Source,
        header: headerV3 + "\n" + fp4QuantHelper + "\n",
        ensureRowContiguous: true)

    private static let packNAXFP4L2OptKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack_nax_fp4_l2opt",
        inputNames: ["w", "scales", "biases"],
        outputNames: ["w_out", "row_scale", "bounds"],
        source: packNAXFP4Source,
        header: headerV3 + "\n" + fp4QuantHelper + "\n#define PLANE_NAX_L2OPT 1\n",
        ensureRowContiguous: true)

    private static let termsPair8NAXKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_terms_pair8_nax",
        inputNames: ["a", "b"],
        outputNames: ["terms", "scan_x", "meta"],
        source: termsPair8NAXSource,
        header: headerV3,
        ensureRowContiguous: true)

    private static let termsMultiNAXKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_terms_multi_nax",
        inputNames: ["x"],
        outputNames: ["terms", "scan_x", "meta"],
        source: termsPair8NAXSource,
        header: "\(headerV3)\n#define NAX_TERMS_SINGLE 1\n",
        ensureRowContiguous: true)

    private static let scanPair8NAXFP4Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan_pair8_nax_fp4",
        inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
        outputNames: ["limits", "part_best"],
        source: scanPair8NAXFP4Source,
        header: headerPair8NAX,
        ensureRowContiguous: true)

    private static let mergePair8Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_merge_pair8",
        inputNames: ["state"],
        outputNames: ["tokens_a", "flags_a", "tokens_b", "flags_b"],
        source: mergePair8Source,
        ensureRowContiguous: true)

    private static let packNAXFP4Source = """
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint row = threadgroup_position_in_grid.z;
        #ifdef PLANE_NAX_L2OPT
        alignas(16) threadgroup float tg_m[8];
        alignas(16) threadgroup float tg_wc[8];
        alignas(16) threadgroup float tg_cc[8];
        alignas(16) threadgroup float tg_sc[1];
        alignas(16) threadgroup float tg_best[1];
        #else
        alignas(16) threadgroup float tg_m[8];
        alignas(16) threadgroup float tg_wc[8];
        alignas(16) threadgroup float tg_cc[8];
        alignas(16) threadgroup float tg_sc[1];
        #endif
        const device ushort* src = (const device ushort*)w + row * 768u + block * 96u + lane * 3u;
        const ulong bits = ulong(src[0]) | (ulong(src[1]) << 16) | (ulong(src[2]) << 32);
        const uint g = block * 4u + (lane >> 3u);
        const uint idx = row * 32u + g;
        const float s_raw = float(scales[idx]);
        const float b_raw = float(biases[idx]);
        float wx[8];
        float lmax = 0.0f;
        for (uint i = 0; i < 8; ++i) {
          const uint q = uint(bits >> (6 * i)) & 63u;
          wx[i] = float(q) * s_raw + b_raw;
          lmax = metal::max(lmax, metal::abs(wx[i]));
        }
        lmax = simd_max(lmax);
        if (lane == 0u) tg_m[block] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float am = tg_m[0];
          for (uint k = 1; k < 8; ++k) am = metal::max(am, tg_m[k]);
          #ifdef PLANE_NAX_L2OPT
          tg_m[0] = am;
          tg_sc[0] = am / 6.0f + 1.0e-12f;
          tg_best[0] = -1.0f;
          #else
          tg_sc[0] = (am * 0.72f) / 6.0f + 1.0e-12f;
          #endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #ifdef PLANE_NAX_L2OPT
        const float am = tg_m[0];
        for (int pass = 0; pass < 11; ++pass) {
          const float mult = (pass == 8) ? 1.00f : (0.38f + 0.0725f * float(pass));
          const float inv_a = 1.0f / ((pass < 9) ? ((am * mult) / 6.0f + 1.0e-12f) : tg_sc[0]);
        #else
        float alpha = tg_sc[0];
        for (int pass = 0; pass < 2; ++pass) {
          const float inv_a = 1.0f / alpha;
        #endif
          float wc = 0.0f, cc = 0.0f;
          for (uint i = 0; i < 8; ++i) {
            float qv;
            fp4_quant_code(wx[i] * inv_a, qv);
            wc += wx[i] * qv;
            cc += qv * qv;
          }
          wc = simd_sum(wc);
          cc = simd_sum(cc);
          if (lane == 0u) { tg_wc[block] = wc; tg_cc[block] = cc; }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (lane == 0u && block == 0u) {
            float swc = 0.0f, scc = 0.0f;
            for (uint k = 0; k < 8; ++k) { swc += tg_wc[k]; scc += tg_cc[k]; }
            #ifdef PLANE_NAX_L2OPT
            if (scc > 0.0f && swc > 0.0f) {
              const float a_opt = swc / scc;
              const float score = swc * a_opt;
              if (score > tg_best[0]) { tg_best[0] = score; tg_sc[0] = a_opt; }
            }
            #else
            tg_sc[0] = (scc > 0.0f) ? (swc / scc) : 1.0e-12f;
            #endif
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          #ifndef PLANE_NAX_L2OPT
          alpha = tg_sc[0];
          #endif
        }
        #ifdef PLANE_NAX_L2OPT
        const float alpha = tg_sc[0];
        #endif
        const bool alpha_ok = isfinite(alpha) && alpha > 0.0f;
        const float inv_a = alpha_ok ? (1.0f / alpha) : 0.0f;
        float rest = alpha_ok ? 0.0f : INFINITY;
        float hi_sq = 0.0f, size = 0.0f;
        uint packed = 0u;
        for (uint i = 0; i < 8; ++i) {
          float qv;
          const uint c = fp4_quant_code(wx[i] * inv_a, qv);
          packed |= c << (4u * i);
          const float w_ap = qv * alpha;
          const float d = metal::abs(wx[i] - w_ap);
          rest += d * d;
          hi_sq += w_ap * w_ap;
          const float a = 63.0f * metal::abs(s_raw) + metal::abs(b_raw);
          size += a * a;
        }
        ((device uint*)(w_out + row * 1024u + block * 128u))[lane] = packed;
        if (lane == 0u && block == 0u) row_scale[row] = alpha;
        rest = simd_sum(rest);
        hi_sq = simd_sum(hi_sq);
        size = simd_sum(size);
        const float bias_sq = simd_sum(b_raw * b_raw);
        if (lane == 0u) {
          const float hnorm = metal::sqrt(hi_sq);
          const float bound = (metal::sqrt(rest) + hnorm * (0x1p-10f + 0x1p-19f)
              + metal::sqrt(size) * 0x1p-12f) * (1.0f + 0x1p-9f);
          // At least a twelfth of the norm of the 32 lanes' biases: `lost` in the terms rests on it.
          const float least = metal::sqrt(bias_sq) * ((1.0f + 0x1p-9f) / 12.0f);
          bounds[row * 8u + block] = plane_half_up(bound < least ? least : bound);
        }
        \(KernelScratch.clear("tg_m tg_wc tg_cc tg_sc"))
        #ifdef PLANE_NAX_L2OPT
        \(KernelScratch.clear("tg_best"))
        #endif
        """

    /// `meta`: per block the norm of x plus twelve times what the head's lane sums lose. The head
    /// adds a lane's inputs in bf16 and multiplies the sum by the lane's bias; the scan reads x
    /// itself. A block's logits differ by at most |biases| * |lost|, and `bounds` is at least
    /// |biases| / 12. Below a norm of 2^-30 the squares may vanish, so every tile is scored.
    private static let termsPair8NAXSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint block = simdgroup_index_in_threadgroup;
        device half4* hx = (device half4*)(scan_x + (t * 8u + block) * 256u);
        #ifdef NAX_TERMS_SINGLE
        if (t >= uint(TC)) {
          hx[2u * lane] = half4(0.0h);
          hx[2u * lane + 1u] = half4(0.0h);
          return;
        }
        const device T* v = x + (t * 8u + block) * 256u + lane * 8u;
        #else
        const device T* xsrc = (t < 4u) ? a : b;
        const uint tl = t & 3u;
        const device T* v = xsrc + (tl * 8u + block) * 256u + lane * 8u;
        #endif
        alignas(16) threadgroup float parts[8];
        alignas(16) threadgroup float lost[8];
        alignas(16) threadgroup float tg_inv[1];
        device float* p = terms + (t * 8u + block) * 288u;
        const float4 va = float4(v[0], v[1], v[2], v[3]);
        const float4 vb = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2u * lane] = va;
        ((device float4*)p)[2u * lane + 1u] = vb;
        const float lsum = plane_lane_sum(v);
        p[256u + lane] = lsum;
        const float part = simd_sum(dot(va, va) + dot(vb, vb));
        const float off = lsum - ((va.x + va.y + va.z + va.w) + (vb.x + vb.y + vb.z + vb.w));
        const float off_sq = simd_sum(off * off);
        if (lane == 0u) { parts[block] = part; lost[block] = off_sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float tot = parts[0];
          for (uint k = 1; k < 8; ++k) tot += parts[k];
          const float norm = tot >= 0x1p-60f ? metal::sqrt(tot) * (1.0f + 0x1p-10f) : INFINITY;
          const bool ok = isfinite(norm) && norm < 1.0e15f;
          const float sn = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
          const float inv = (ok && tot > 0.0f) ? (1.0f / sn) : 0.0f;
          tg_inv[0] = inv;
          for (uint k = 0; k < 8; ++k) {
            const float size = metal::sqrt(metal::max(parts[k], 0.0f)) + 12.0f * metal::sqrt(lost[k]);
            meta[t * 16u + k] = ok ? (size * inv + 1.0e-5f) : 1.0f;
          }
          meta[t * 16u + 8u] = sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = tg_inv[0];
        hx[2u * lane] = half4(va * inv);
        hx[2u * lane + 1u] = half4(vb * inv);
        \(KernelScratch.clear("parts lost tg_inv"))
        """

    private static let scanPair8NAXFP4Source = """
        const uint tg = threadgroup_position_in_grid.z;
        const uint row0 = tg * 64u;
        constexpr auto desc = matmul2d_descriptor(
            M_NAX, 64, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> X(
            const_cast<device half*>(scan_x), dextents<int32_t, 2>(2048, M_NAX));
        typedef extents<int32_t, 2048, dynamic_extent> wext;
        tensor<device metal_fp4_e2m1_format, wext, tensor_inline> W(
            const_cast<device uchar*>(w_nax), wext(N_ROWS));
        auto mW = W.slice(0, int(row0));
        auto acc = op.template get_destination_cooperative_tensor<decltype(X), decltype(mW), float>();
        op.run(X, mW, acc);
        alignas(16) threadgroup ushort tg_key[TC][64];
        alignas(16) threadgroup ushort tg_seed[TC][64];
        const uint tid = thread_position_in_threadgroup.x;
        for (uint z = tid; z < uint(TC) * 64u; z += 128u) {
          tg_key[z >> 6u][z & 63u] = 0u;
          tg_seed[z >> 6u][z & 63u] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint n = uint(idx[0]);
            const uint m = uint(idx[1]);
            if (m < uint(TC) && (row0 + n) < uint(LIMIT)) {
              const float rs = row_scale[row0 + n];
              const float val_hat = acc[i] * rs;
              const device float* mt = meta + m * 16u;
              const float norm_t = mt[8u];
              uint kr = 0u, sr = 0u;
              if (isfinite(norm_t) && isfinite(rs) && isfinite(val_hat)) {
                const device half4* bd4 = (const device half4*)(bounds + (row0 + n) * 8u);
                const device float4* mt4 = (const device float4*)mt;
                const float4 b0 = float4(bd4[0]), b1 = float4(bd4[1]);
                const float4 m0 = mt4[0], m1 = mt4[1];
                float err = 0x1p-19f;
                err += b0[0] * m0[0]; err += b0[1] * m0[1]; err += b0[2] * m0[2]; err += b0[3] * m0[3];
                err += b1[0] * m1[0]; err += b1[1] * m1[1]; err += b1[2] * m1[2]; err += b1[3] * m1[3];
                kr = plane_key(bfloat((val_hat + err) * norm_t));
                sr = plane_key(bfloat(val_hat * norm_t));
              } else {
                kr = 0xffffu;
              }
              tg_key[m][n] = ushort(kr);
              tg_seed[m][n] = ushort(sr);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint z = tid; z < uint(TC) * 16u; z += 128u) {
          const uint t = z >> 4u;
          const uint lt = z & 15u;
          const uint tile = (row0 >> 2u) + lt;
          if (tile * 4u < uint(LIMIT)) {
            const uint base_n = lt * 4u;
            ushort k0 = metal::max(tg_key[t][base_n], tg_key[t][base_n + 1u]);
            ushort k1 = metal::max(tg_key[t][base_n + 2u], tg_key[t][base_n + 3u]);
            limits[tile * uint(TC) + t] = metal::max(k0, k1);
          } else {
            limits[tile * uint(TC) + t] = 0;
          }
        }
        if (tid < uint(TC)) {
          const uint t = tid;
          uint best_w = 0u;
          for (uint lt = 0; lt < 16u; ++lt) {
            const uint tile = (row0 >> 2u) + lt;
            if (tile * 4u < uint(LIMIT)) {
              const uint base_n = lt * 4u;
              uint s0 = metal::max(uint(tg_seed[t][base_n]), uint(tg_seed[t][base_n + 1u]));
              uint s1 = metal::max(uint(tg_seed[t][base_n + 2u]), uint(tg_seed[t][base_n + 3u]));
              uint sm = metal::max(s0, s1);
              best_w = metal::max(best_w, (sm << 16) | (65535u - tile));
            }
          }
          part_best[tg * uint(TC) + t] = best_w;
        }
        \(KernelScratch.clear("tg_key tg_seed"))
        """

    private static let mergePair8Source = """
        const uint t = thread_position_in_grid.x;
        uint best = 0, id = 0;
        for (uint s = 0; s < 4; ++s) {
          const uint word = state[t * 4 + s];
          if ((word >> 16) > best) {
            best = word >> 16;
            id = s * 65536u + (65535u - (word & 65535u));
          }
        }
        if (t < 4u) {
          tokens_a[t] = int(id);
          flags_a[t] = int(state[32u + t]);
        } else {
          tokens_b[t - 4u] = int(id);
          flags_b[t - 4u] = int(state[32u + t]);
        }
        """
}

/// A depth-one round has three two-position windows. Use two four-position
/// views of the same tensor, overlapping at the middle request. Each lane
/// still runs its own vocabulary reduction. No repeated position is emitted.
enum Qwen4ExpThreePairHead {
    static let trace = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_B3_PLANE_TRACE"] == "1"

    static func matches(_ c: Qwen4ExpTextConfiguration, gpu: String, arch: String) -> Bool {
        (c.modelType == "qwen4_moe" || c.modelType == "qwen4_moe_text")
            && c.hiddenSize == 2048 && c.hiddenLayers == 40
            && c.vocabularySize == 248_320 && !c.tieWordEmbeddings
            && c.numExperts == 256 && c.numExpertsPerTok == 8
            && c.moeIntermediateSize == 512 && c.sharedExpertIntermediateSize == 512
            && gpu == "Apple M5 Ultra" && arch == "applegpu_g17d"
    }

    static func requested(_ c: Qwen4ExpTextConfiguration) -> Bool {
        CBv2ParallelArgMax.threePairHeadEnabled && Device.defaultDevice().deviceType == .gpu
            && matches(c, gpu: Qwen4ExpInexactOptIn.gpuName, arch: GPU.deviceInfo().architecture)
    }

    // The round builder installs an empty adjacent scope even at B3.
    static func idle(_ lane: CBv2MTPCopyPrefixScope.Adjacent?) -> Bool {
        guard let lane else { return true }
        return !lane.started && lane.prediction == nil && lane.prefix == nil
            && lane.leadWindows == nil && lane.views.isEmpty && lane.extraRoots.isEmpty
            && lane.adoptedLead == nil && lane.tail == nil
    }

    static func inputs(_ x: MLXArray) -> (MLXArray, MLXArray)? {
        guard x.dtype == .bfloat16, x.shape == [3, 2, 2048] else { return nil }
        let flat = x.reshaped([1, 6, 2048])
        return (flat[0..., 0 ..< 4, 0...], flat[0..., 2 ..< 6, 0...])
    }

    static func unpack(_ out: [MLXArray]) -> (tokens: MLXArray, flags: MLXArray)? {
        guard out.count == 5, out.prefix(4).allSatisfy({ $0.shape == [4] && $0.dtype == .int32 })
        else { return nil }
        return (
            concatenated([out[0], out[2][2...]], axis: 0),
            concatenated([out[1], out[3][2...]], axis: 0)
        )
    }
}

extension Qwen4ExpPlaneHead {
    static let sixKey = "DARKBLOOM_QWEN4_MTP_HEAD6"

    static func allowsSix(_ env: [String: String], gpu: String, arch: String) -> Bool {
        guard env[sixKey] == "1", gpu == "Apple M5 Ultra", arch == "applegpu_g17d",
            env["DARKBLOOM_PREFIX_CACHE"] == "0", env["DARKBLOOM_PREFIX_CACHE_MEMORY"] == "0",
            env["DARKBLOOM_QWEN4_MTP_FIXED_DEPTH"] == "3",
            env["DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"] == "5",
            env["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] == "1",
            env["DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK"] == "1",
            env["DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8"] == "1",
            env["DARKBLOOM_QWEN4_MTP_B3_PLANE_HEAD"] == nil,
            env["DARKBLOOM_QWEN4_MTP_ACCEPT3"] == nil,
            env["DARKBLOOM_CBV2_MTP_JOIN_PICK"] == nil,
            env["DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED"] == nil,
            env["DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS"] == nil
        else { return false }
        return true
    }

    private static func requestsSix(_ config: Qwen4ExpTextConfiguration?, limit: Int) -> Bool {
        let env = Qwen4ExpEnvironment.snapshot
        guard env[sixKey] == "1", let c = config,
            c.modelType == "qwen4_moe" || c.modelType == "qwen4_moe_text",
            c.hiddenLayers == 40, c.hiddenSize == 2048, c.hcCount == 4,
            c.numExperts == 256, c.numExpertsPerTok == 8, c.moeIntermediateSize == 512,
            c.sharedExpertIntermediateSize == 512, c.mtpNumHiddenLayers == 1,
            c.vocabularySize == n, !c.tieWordEmbeddings, limit == 248_077,
            c.attentionHeads == 16, c.kvHeads == 2, c.headDim == 256,
            c.indexerNHeads == 4, c.indexerKVHeads == 1, c.indexerHeadDim == 128,
            c.indexerCompressRatio == 4, c.indexerBudget == 2048,
            enabled, mode != "force", v3Enabled, Qwen4ExpHCPrefillNax.available
        else { return false }
        return allowsSix(
            env, gpu: Qwen4ExpInexactOptIn.gpuName, arch: GPU.deviceInfo().architecture)
    }

    /// Only model data, dispatch configuration and a constant seed pad
    /// survive a round. The atomic result also encodes IDs and stays local.
    private final class Six {
        let sources: [MLXArray]
        let ids: [UInt]
        let stream = StreamOrDevice.default
        let route: NAXRoute
        let missing = MLXArray([Int32(-1), -1, -1]).reshaped(3, 1)
        init(_ route: NAXRoute, sources: [MLXArray], ids: [UInt]) {
            self.route = route
            self.sources = sources
            self.ids = ids
        }

        func run(_ x: MLXArray, _ tokens: MLXArray) -> [MLXArray] {
            let hints = Qwen4ExpPlaneHead.sixSeeds(tokens, missing: missing)
            return route.run(x.reshaped(1, 6, 2048), sources, seedTokens: hints)
        }
    }

    /// A draft predicts the first target of its own request only.
    static func sixSeeds(_ tokens: MLXArray, missing: MLXArray) -> MLXArray {
        concatenated([tokens[0..., 1...], missing], axis: 1).reshaped(6)
    }

    func pickSix(_ linear: Linear?, mixed: MLXArray, tokens: MLXArray, limit: Int)
        -> (tokens: MLXArray, nonFinite: MLXArray)?
    {
        guard mixed.shape == [3, 2, 2048], mixed.dtype == .bfloat16,
            tokens.shape == [3, 2], tokens.dtype == .int32, limit == 248_077,
            Device.defaultDevice().deviceType == .gpu, let plan = lock.withLock({ six }),
            plan.stream == .default, let head = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: head)) == ObjectIdentifier(QuantizedLinear.self),
            head.mode == .affine, head.bits == 6, head.groupSize == 64,
            head.bias == nil, head.globalScale == nil, let biases = head.biases,
            Self.identities([head.weight, head.scales, biases]) == plan.ids
        else { return nil }
        guard
            let out = try? withError({ error in
                let result = plan.run(mixed, tokens)
                try error.check()
                return result
            }), out.count == 3
        else { return nil }
        return lock.withLock {
            guard six === plan else { return nil }
            return (out[0], out[1])
        }
    }

    /// Force exhaustive rescue if the squared norm underflows. Do not
    /// change the source or launch key of an existing singleton/pair kernel.
    private static let sixTerms: MLXFast.MLXFastKernel? = {
        let predicate = "const bool ok = isfinite(norm) && norm < 1.0e15f;"
        let parts = termsPair8NAXSource.components(separatedBy: predicate)
        guard parts.count == 2 else { return nil }
        let condition = "const bool ok = isfinite(norm) && norm >= 1.0e-14f && norm < 1.0e15f;"
        return MLXFast.metalKernel(
            name: "qwen4_plane_head_terms_six_nax_v1", inputNames: ["x"],
            outputNames: ["terms", "scan_x", "meta"],
            source: parts[0] + condition + parts[1],
            header: "\(headerV3)\n#define NAX_TERMS_SINGLE 1\n", ensureRowContiguous: true)
    }()

    /// Six logical rows, eight physical activation rows. The single-input
    /// terms kernel clears padding and never reads its two inactive rows.
    /// The V3 partial-logit scan remains restricted to widths two to four.
    private static func prepareSix(
        packed: [MLXArray], sources: [MLXArray], ids: [UInt], limit: Int,
        full: @escaping (MLXArray) -> MLXArray, onCompared: (() -> Void)? = nil
    ) -> Six? {
        guard let sixTerms else { return nil }
        return try? withError { error -> Six? in
            let rows = 6
            let pc = (limit + 63) / 64
            let limTiles = max(Self.tiles, pc * 16)
            let seedK = seedV3Kernel
            let seedT = 256
            let rk = rescueV3Kernel
            let sgs = 1
            let cand = NAXRoute(
                rows: rows, wNAX: packed[0], rowScale: packed[1], bounds: packed[2],
                terms: sixTerms.prepare(
                    template: [("T", DType.bfloat16), ("TC", rows)],
                    grid: (256, 8, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[rows, 8, 288], [8, 2048], [rows, 16]],
                    outputDTypes: [.float32, .float16, .float32]),
                scan: scanPair8NAXFP4Kernel.prepare(
                    template: [
                        ("T", DType.bfloat16), ("TC", rows), ("M_NAX", 8), ("LIMIT", limit),
                        ("N_ROWS", Self.n),
                    ],
                    grid: (128, 1, pc), threadGroup: (128, 1, 1),
                    outputShapes: [[limTiles, rows], [pc, rows]], outputDTypes: [.uint16, .uint32]),
                seeds: seedK.prepare(
                    template: [
                        ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("PART_COUNT", pc),
                    ],
                    grid: (seedT, 1, rows), threadGroup: (seedT, 1, 1),
                    outputShapes: [[rows]], outputDTypes: [.uint32]),
                rescue: rk.prepare(
                    template: [("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit)],
                    grid: (32, sgs, (limit + 127) / 128), threadGroup: (32, sgs, 1),
                    outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
                merge: mergeKernel.prepare(
                    template: [("TC", rows)], grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
                    outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]))
            try error.check()
            let plan = Six(cand, sources: sources, ids: ids)
            try checkedEval(plan.missing)
            guard try qualifySix(plan, limit: limit, full: full, onCompared: onCompared) else {
                return nil
            }
            try error.check()
            return plan
        }
    }

    /// Compare with the real target path at [3,2], including its actual
    /// quantized tile choice. A flagged token becomes -1 before acceptance.
    private static func qualifySix(
        _ plan: Six, limit: Int, full: @escaping (MLXArray) -> MLXArray, onCompared: (() -> Void)?
    ) throws -> Bool {
        var samples = probes(rows: 6, limit: limit, sources: plan.sources)
        for i in 0 ..< 6 {
            var values = [Float](repeating: 0.125, count: 6 * 2048)
            let extreme: [Float] = [
                .nan, .infinity, -.infinity, 1e30,
                Float(bitPattern: 0x7f7f_0000), -Float(bitPattern: 0x7f7f_0000),
            ]
            values[i * 2048 + 2047] = extreme[i]
            samples.append(MLXArray(values).asType(.bfloat16).reshaped(3, 2, 2048))
        }
        let tinyStart = samples.count
        for value: Float in [1e-28, 1e-21, 1e-16, 1.0] {
            let flat = [Float](repeating: value, count: 6 * 2048)
            samples.append(MLXArray(flat).asType(.bfloat16).reshaped(3, 2, 2048))
        }
        var zero = [Float](repeating: 0, count: 6 * 2048)
        for i in stride(from: 0, to: zero.count, by: 2) { zero[i] = -0.0 }
        samples.append(MLXArray(zero).asType(.bfloat16).reshaped(3, 2, 2048))
        let edge = MLXArray([Int32(0), 65_535, 65_536, 131_072, 196_608, 248_076])
        samples.append(
            dequantized(
                plan.sources[0][edge], scales: plan.sources[1][edge], biases: plan.sources[2][edge],
                groupSize: 64, bits: 6
            ).asType(.bfloat16).reshaped(3, 2, 2048))

        func reference(_ x: MLXArray) -> [MLXArray] {
            let logits = full(x)
            guard logits.shape == [3, 2, n], logits.dtype == .bfloat16,
                let picked = CBv2ParallelArgMax.pick(logits.reshaped(6, n), validVocab: limit)
            else { return [] }
            return [picked.tokens, picked.nonFinite]
        }
        var timed = [(MLXArray, MLXArray)]()
        for (i, flat) in samples.enumerated() {
            let x = flat.reshaped(3, 2, 2048)
            let ref = reference(x)
            guard ref.count == 2 else { return false }
            try checkedEval(ref)
            let winners = ref[0].asArray(Int32.self)
            let flags = ref[1].asArray(Int32.self)
            guard winners.count == 6, flags.count == 6 else { return false }
            let predicted = MLXArray([Int32(7), winners[0], 8, winners[2], 9, winners[4]])
                .reshaped(3, 2)
            let adversarial = MLXArray([Int32(42), 248_076, 43, 248_077, 44, -1]).reshaped(3, 2)
            if i < 3 { timed.append((x, i == 2 ? adversarial : predicted)) }
            for tokens in [predicted, adversarial] {
                let out = plan.run(x, tokens)
                guard out.count == 3, out[0].shape == [6], out[1].shape == [6],
                    out[0].dtype == .int32, out[1].dtype == .int32,
                    out[2].shape == [31], out[2].dtype == .uint32
                else { return false }
                try checkedEval(out)
                if (tinyStart ..< tinyStart + 3).contains(i) || i == tinyStart + 4 {
                    guard out[2].asArray(UInt32.self)[30] == UInt32((limit + 3) / 4)
                    else { return false }
                }
                guard out[1].asArray(Int32.self) == flags else { return false }
                let ids = out[0].asArray(Int32.self)
                for p in 0 ..< 6 where flags[p] == 0 {
                    guard ids[p] == winners[p] else { return false }
                }
            }
        }
        guard timed.count == 3 else { return false }
        onCompared?()
        return try Qwen4ExpKernelChoice.preferAlternative(
            "qwen4 six-position NAX head vs full b3w2 v1", outputs: 2,
            trials: 16, cutoff: 0.98
        ) { useCandidate, i in
            let (x, tokens) = timed[i % timed.count]
            if useCandidate { return Array(plan.run(x, tokens).prefix(2)) }
            return reference(x)
        }
    }

    #if DEBUG
    /// Reports comparison only. Never publishes a plan or bypasses the race.
    static func compareSixForTesting(
        _ linear: QuantizedLinear, full: @escaping (MLXArray) -> MLXArray
    ) -> Bool {
        guard let biases = linear.biases, linear.weight.shape == [n, 384],
            linear.scales.shape == [n, 32], biases.shape == [n, 32],
            linear.bits == 6, linear.groupSize == 64
        else { return false }
        let sources = [linear.weight, linear.scales, biases]
        guard let packed = packNAXBank(sources: sources) else { return false }
        var compared = false
        _ = prepareSix(packed: packed, sources: sources, ids: [], limit: 248_077, full: full) {
            compared = true
        }
        return compared
    }

    /// The 4-bit bank `[codes, row scales, bounds]` of a head and, for two windows of four
    /// positions, the pair scan's limit on each tile's logits as `plane_key` words `[tiles, 8]`.
    static func pairLimitsForTesting(_ linear: QuantizedLinear, limit: Int)
        -> (bank: [MLXArray], limits: (MLXArray, MLXArray) -> MLXArray?)?
    {
        guard let biases = linear.biases, linear.weight.shape == [n, 384],
            let bank = packNAXBank(sources: [linear.weight, linear.scales, biases])
        else { return nil }
        let parts = (limit + 63) / 64
        return (
            bank,
            { a, b in
                let prepared = termsPair8NAXKernel(
                    [a, b], template: [("T", DType.bfloat16)],
                    grid: (256, 8, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[8, 8, 288], [8, 2048], [8, 16]],
                    outputDTypes: [.float32, .float16, .float32])
                guard prepared.count == 3 else { return nil }
                return scanPair8NAXFP4Kernel(
                    [prepared[1], prepared[2]] + bank,
                    template: [
                        ("T", DType.bfloat16), ("TC", 8), ("M_NAX", 8), ("LIMIT", limit),
                        ("N_ROWS", n),
                    ],
                    grid: (128, 1, parts), threadGroup: (128, 1, 1),
                    outputShapes: [[max(tiles, parts * 16), 8], [parts, 8]],
                    outputDTypes: [.uint16, .uint32]
                ).first
            }
        )
    }
    #endif
}
