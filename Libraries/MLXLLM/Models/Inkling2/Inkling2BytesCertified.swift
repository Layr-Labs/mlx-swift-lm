// Certified-exact greedy token selection over the unembedding.
import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Picks each row's greedy token without the full `[R, vocab]` product, and proves it equal to the
/// token of the full product (`softcap(rowProduct(h, W))`, first index of the maximum).
///
/// 1. A 16-level symmetric Gaussian Lloyd-Max int4 proxy (`G = 32`, `uint8` scales + FP32 `rowScale`)
///    bounds every row's FP32 product `|a_j - q_j·h| <= c_j ‖h‖` with
///    `c_j = ‖w_j - q_j‖ + γ(‖q_j‖ + ‖w_j‖)` through monotone softcap envelopes. Greedy mode tracks
///    proxy argmax `j*` and evaluates `softcap(rowProduct(h, w_{j*}))` exactly (1 MMA tile/row)
///    for a 2x tighter `1×` radius.
/// 2. Rows reaching the best lower bound are re-bounded with int8; remaining rows get exact logits
///    from the `rowProduct` MMA tile and the first maximum is returned.
public final class Inkling2CertifiedHead: @unchecked Sendable {
    public let rows: Int
    public let columns: Int
    let weight: MLXArray
    let codes4: MLXArray
    let scales4: MLXArray
    let codes4WarpBlk: MLXArray?
    let scales4WarpBlk: MLXArray?
    let rowScale4: MLXArray
    let bound4: MLXArray
    let rowMeta4: MLXArray
    let codes8: MLXArray
    let scales8: MLXArray
    let bound8: MLXArray
    /// M5 NAX `BM=8, BN=32, BK=64` Hadamard + `4D-SignSym K=256` (`3.00 bpw`) exact index.
    let nax4dPack: MLXArray?
    let naxRowScale: MLXArray?
    let naxRnorm4: MLXArray?
    let naxWBar: MLXArray?

    private static let certNaxSG = 4

    static let naxSwitchKey = "DARKBLOOM_INKLING2_CERTIFIED_NAX"

    static func parseIntSwitch(
        _ name: String, default fallback: Int, valid: (Int) -> Bool,
        environment: [String: String] = Inkling2Env.current
    ) -> Int {
        guard let v = Inkling2Env.int(name, environment: environment), valid(v) else {
            return fallback
        }
        return v
    }

    /// M5 NAX `H256 + 4D-SignSym` greedy head (`DARKBLOOM_INKLING2_CERTIFIED_NAX=1`, default OFF
    /// until M5 silicon runs verify Stage 1, seed prep, and end-to-end `greedyNax` parity).
    static func parseNaxEnabled(
        environment: [String: String] = Inkling2Env.current
    ) -> Bool {
        Inkling2Env.bool(naxSwitchKey, default: false, environment: environment)
    }

    static let naxEnabled: Bool = parseNaxEnabled()
    @TaskLocal static var naxOverride: Bool? = nil
    static var naxActive: Bool {
        (naxOverride ?? naxEnabled) && Inkling2PagedAttention.neuralAcceleratorsAvailable
    }

    /// Concurrent SLC pre-touch (MB) of `nax4dPack` during `prepH256SeedNaxKernel`
    /// (`DARKBLOOM_INKLING2_NAX_SLC_TOUCH_MB`, default `4`, `0...256`; 0-ULP).
    static func parseNaxSlcTouchMB(
        environment: [String: String] = Inkling2Env.current
    ) -> Int {
        parseIntSwitch(
            "DARKBLOOM_INKLING2_NAX_SLC_TOUCH_MB", default: 4,
            valid: { (0 ... 256).contains($0) }, environment: environment)
    }

    static let naxSlcTouchMB: Int = parseNaxSlcTouchMB()

    /// NAX Stage-1 `rowCand1` overflow threshold (`DARKBLOOM_INKLING2_CERT_RC1_CAP`, default `512`, `0...512`; 0-ULP).
    static func parseNaxRc1Cap(
        environment: [String: String] = Inkling2Env.current
    ) -> Int {
        parseIntSwitch(
            "DARKBLOOM_INKLING2_CERT_RC1_CAP", default: 512,
            valid: { (0 ... 512).contains($0) }, environment: environment)
    }

    static let naxRc1Cap: Int = parseNaxRc1Cap()

    /// NAX draft-token seeding (`DARKBLOOM_INKLING2_DRAFT_SEED_NAX`: 0 = off, 1 = seed only, 2 = seed + L2R abort; default 0 = off).
    static let draftSeedNaxMode: Int = {
        guard let s = Inkling2Env.lowercased("DARKBLOOM_INKLING2_DRAFT_SEED_NAX") else { return 0 }
        if ["0", "false", "off", "no"].contains(s) { return 0 }
        if s == "1" { return 1 }
        if s == "2" { return 2 }
        return 0
    }()

    /// Master opt-in switch for DSpark shortlist Q3 / 2.25-bpw VQ + 1TPR fold kernels
    /// (`DARKBLOOM_INKLING2_DSPARK_VQ=1`, default OFF for SDK safety).
    static let dsparkVQEnabledFromEnvironment: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_DSPARK_VQ", default: false)
    @TaskLocal static var dsparkVQOverride: Bool? = nil

    static var dsparkVQActive: Bool {
        dsparkVQOverride ?? dsparkVQEnabledFromEnvironment
    }

    @TaskLocal static var currentLiveRows: CBv2MTPVerificationRowLimit.Value? = nil

    private final class NonNAXKernelSourceRegistry: @unchecked Sendable {
        private let lock = NSLock()
        private var sources: [String: String] = [:]
        private var owners: [String: String] = [:]

        func register(_ name: String, source: String, owner: String) {
            lock.withLock {
                sources[name] = source
                owners[name] = owner
            }
        }

        func source(for name: String) -> String? {
            lock.withLock { sources[name] }
        }

        func registeredNames(owner: String) -> Set<String> {
            lock.withLock { Set(owners.compactMap { $0.value == owner ? $0.key : nil }) }
        }
    }

    private static let nonNAXKernelRegistry = NonNAXKernelSourceRegistry()

    static func nonNAXKernelSource(named name: String) -> String? {
        nonNAXKernelRegistry.source(for: name)
    }

    internal static func nonNAXMetalKernel(
        name: String,
        inputNames: [String],
        outputNames: [String],
        source: String,
        header: String = "",
        ensureRowContiguous: Bool = true,
        atomicOutputs: Bool = false,
        mutableInputs: [String] = [],
        owner: String? = nil
    ) -> MLXFast.MLXFastKernel {
        let resolvedOwner =
            owner ?? (name.hasPrefix("inkling2_dspark_") ? "certified_dspark" : "certified")
        nonNAXKernelRegistry.register(name, source: source, owner: resolvedOwner)
        return MLXFast.metalKernel(
            name: name,
            inputNames: inputNames,
            outputNames: outputNames,
            source: source,
            header: header,
            ensureRowContiguous: ensureRowContiguous,
            atomicOutputs: atomicOutputs,
            mutableInputs: mutableInputs)
    }

    /// Parses every `threadgroup <type> <decls>;` array declaration in a Metal kernel `source`
    /// string and sums its worst-case byte footprint under `constants`.
    /// Comments and pointer locals (`threadgroup float* ...`) are skipped; any unrecognized type or
    /// expression triggers a precondition failure so ceiling tests cannot silently miss allocations.
    static func threadgroupBytes(inKernelSource source: String, constants: [String: Int]) -> Int {
        let typeSizes: [String: Int] = [
            "uchar": 1, "char": 1,
            "ushort": 2, "short": 2, "half": 2, "bfloat": 2, "bfloat16_t": 2,
            "float": 4, "uint": 4, "int": 4, "atomic_uint": 4,
            "ulong": 8, "long": 8, "half4": 8, "float2": 8, "uint2": 8,
            "float4": 16, "uint4": 16,
        ]
        // Strip /* ... */ block comments and // line comments before parsing declarations.
        var stripped = source
        if let blockRe = try? NSRegularExpression(
            pattern: #"/\*[\s\S]*?\*/|//[^\n]*"#, options: [])
        {
            let range = NSRange(location: 0, length: (stripped as NSString).length)
            stripped = blockRe.stringByReplacingMatches(
                in: stripped, options: [], range: range, withTemplate: " ")
        }
        func evalExpr(_ raw: String) -> Int {
            var trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            while trimmed.hasPrefix("("), trimmed.hasSuffix(")") {
                var depth = 0
                var enclosesAll = true
                for (offset, ch) in trimmed.enumerated() {
                    if ch == "(" { depth += 1 } else if ch == ")" { depth -= 1 }
                    if depth == 0 && offset < trimmed.count - 1 {
                        enclosesAll = false
                        break
                    }
                }
                guard enclosesAll else { break }
                trimmed = String(trimmed.dropFirst().dropLast())
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            }
            // Top-level ternary `cond ? t : f` (respecting nested parentheses & ternaries).
            do {
                var depth = 0
                var qIdx: String.Index? = nil
                var qNested = 0
                var cIdx: String.Index? = nil
                for idx in trimmed.indices {
                    let ch = trimmed[idx]
                    if ch == "(" {
                        depth += 1
                    } else if ch == ")" {
                        depth -= 1
                    } else if depth == 0 {
                        if ch == "?" {
                            if qIdx == nil { qIdx = idx } else { qNested += 1 }
                        } else if ch == ":", qIdx != nil {
                            if qNested == 0 {
                                cIdx = idx
                                break
                            }
                            qNested -= 1
                        }
                    }
                }
                if let qIdx, let cIdx {
                    let cond = evalExpr(String(trimmed[..<qIdx]))
                    let tBranch = evalExpr(String(trimmed[trimmed.index(after: qIdx) ..< cIdx]))
                    let fBranch = evalExpr(String(trimmed[trimmed.index(after: cIdx)...]))
                    return cond != 0 ? tBranch : fBranch
                }
            }
            // Top-level comparisons (<=, >=, ==, !=, <, >).
            for op in ["<=", ">=", "==", "!=", "<", ">"] {
                var depth = 0
                var idx = trimmed.startIndex
                while idx < trimmed.endIndex {
                    let ch = trimmed[idx]
                    if ch == "(" {
                        depth += 1
                    } else if ch == ")" {
                        depth -= 1
                    } else if depth == 0, trimmed[idx...].hasPrefix(op) {
                        let lhs = evalExpr(String(trimmed[..<idx]))
                        let rhsStart = trimmed.index(idx, offsetBy: op.count)
                        let rhs = evalExpr(String(trimmed[rhsStart...]))
                        switch op {
                        case "<=": return lhs <= rhs ? 1 : 0
                        case ">=": return lhs >= rhs ? 1 : 0
                        case "==": return lhs == rhs ? 1 : 0
                        case "!=": return lhs != rhs ? 1 : 0
                        case "<": return lhs < rhs ? 1 : 0
                        default: return lhs > rhs ? 1 : 0
                        }
                    }
                    idx = trimmed.index(after: idx)
                }
            }
            // Split on top-level + / - first, then * / /.
            var depth = 0
            for idx in trimmed.indices.reversed() {
                let ch = trimmed[idx]
                if ch == ")" { depth += 1 } else if ch == "(" { depth -= 1 }
                if depth == 0, idx > trimmed.startIndex, ch == "+" || ch == "-" {
                    let lhs = evalExpr(String(trimmed[..<idx]))
                    let rhs = evalExpr(String(trimmed[trimmed.index(after: idx)...]))
                    return ch == "+" ? lhs + rhs : lhs - rhs
                }
            }
            for idx in trimmed.indices.reversed() {
                let ch = trimmed[idx]
                if ch == ")" { depth += 1 } else if ch == "(" { depth -= 1 }
                if depth == 0, idx > trimmed.startIndex, ch == "*" || ch == "/" {
                    let lhs = evalExpr(String(trimmed[..<idx]))
                    let rhs = evalExpr(String(trimmed[trimmed.index(after: idx)...]))
                    return ch == "*" ? lhs * rhs : lhs / rhs
                }
            }
            if let literal = Int(trimmed) {
                return literal
            }
            if let value = constants[trimmed] {
                return value
            }
            preconditionFailure("Unrecognized threadgroup dimension token '\(trimmed)'")
        }
        let pattern =
            #"\bthreadgroup\s+(?:const\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+([^;*][^;]*);"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else {
            preconditionFailure("Invalid threadgroup regex")
        }
        let nsSource = stripped as NSString
        let matches = regex.matches(
            in: stripped, range: NSRange(location: 0, length: nsSource.length))
        var total = 0
        for match in matches {
            let typeName = nsSource.substring(with: match.range(at: 1))
            let declList = nsSource.substring(with: match.range(at: 2))
            if declList.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("*") {
                continue
            }
            guard let elemSize = typeSizes[typeName] else {
                preconditionFailure("Unrecognized threadgroup type '\(typeName)'")
            }
            for decl in declList.split(separator: ",") {
                let item = decl.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !item.hasPrefix("*") else { continue }
                var elements = 1
                var cursor = item.startIndex
                while let open = item[cursor...].firstIndex(of: "["),
                    let close = item[item.index(after: open)...].firstIndex(of: "]")
                {
                    let dimExpr = String(item[item.index(after: open) ..< close])
                    elements *= evalExpr(dimExpr)
                    cursor = item.index(after: close)
                }
                total += elements * elemSize
            }
        }
        return total
    }

    /// Exact worst-case threadgroup memory (bytes) parsed directly from EVERY non-NAX Metal
    /// kernel source registered in `Inkling2CertifiedHead` (all 23 non-NAX kernels):
    /// - `proxyGemvMulti` / `proxyGemvMultiTouch`: runs for `R <= 5` (checked conservatively at `R_CONST = 8`, `BM = 8`)
    /// - `proxyTile`: runs for `R <= 64` (`RB <= 2`, checked conservatively at `RB = 8`, `SK = 4`, `NSG = 4`, `TAU_MODE = 1`)
    /// - `stage2Fused`: runs for `R <= 64` (`RB <= 8`, hardcoded `SK = 4`)
    /// - `exactKernel` / `exactSelect` / `exactTau` / `exactTauFast` / `adaptiveExactSelect`: `RB <= 8`, `SK <= 8`
    /// Used by unit tests to enforce the `<= 24,576 B` (`24 KB`) M1–M4 ceiling directly against the
    /// live MSL `threadgroup` declarations.
    static func nonNAXRegisteredKernelNames(owner: String) -> Set<String> {
        nonNAXKernelRegistry.registeredNames(owner: owner)
    }

    static func nonNAXKernelThreadgroupBytes() -> [String: Int] {
        // Ensure every non-NAX kernel static is initialized and registered with its live MSL source.
        _ = (
            upperNormKernel, upperNormTauKernel, upperNormTauStateKernel,
            proxyGemvMultiKernel, proxyGemvMultiTouchKernel, proxyKernel,
            compactFastKernel, compactFastU4Kernel, compactKernel,
            proxyTileKernel, exactTauKernel, exactTauFastKernel, fusedExactTauCompactKernel,
            stage2FusedKernel, exactKernel, exactSelectKernel, adaptiveExactSelectKernel,
            selectKernel, selectCountsKernel, scoreKernel, racePartialKernel,
            raceFinalKernel, maskKernel
        )
        let specs: [(name: String, constants: [String: Int])] = [
            ("inkling2_certified_upper_norm", [:]),
            ("inkling2_certified_upper_norm_tau", [:]),
            ("inkling2_certified_upper_norm_tau_state", [:]),
            ("inkling2_certified_proxy_gemv_multi", ["BM": 8, "R_CONST": 8]),
            ("inkling2_certified_proxy_gemv_multi_touch", ["BM": 8, "R_CONST": 8]),
            ("inkling2_certified_proxy", ["BM": 8]),
            ("inkling2_certified_compact_fast", [:]),
            ("inkling2_certified_compact_fast_u4", [:]),
            ("inkling2_certified_compact", [:]),
            (
                "inkling2_certified_proxy_tile",
                ["TAU_MODE": 1, "NSG": 4, "RB": 8, "SK": 4]
            ),
            ("inkling2_certified_exact_tau", ["SK": 8]),
            ("inkling2_certified_exact_tau_fast", ["SK": 8]),
            ("inkling2_certified_fused_exact_tau_compact", [:]),
            ("inkling2_certified_stage2_fused", ["SK": 4, "RB": 8]),
            ("inkling2_certified_exact", ["SK": 8, "RB": 8]),
            ("inkling2_certified_exact_select", ["SK": 8, "RB": 8]),
            ("inkling2_certified_adaptive_exact_select", ["SK": 8]),
            ("inkling2_certified_select", [:]),
            ("inkling2_certified_select_counts", [:]),
            ("inkling2_certified_scores", [:]),
            ("inkling2_certified_race_partial", [:]),
            ("inkling2_certified_race_final", [:]),
            ("inkling2_certified_mask", [:]),
        ]
        let registered = nonNAXRegisteredKernelNames(owner: "certified")
        let audited = Set(specs.map(\.name))
        precondition(
            audited == registered,
            "nonNAXKernelThreadgroupBytes spec mismatch: missing=\(registered.subtracting(audited)) extra=\(audited.subtracting(registered))"
        )
        var result: [String: Int] = [:]
        for spec in specs {
            guard let source = nonNAXKernelRegistry.source(for: spec.name) else {
                preconditionFailure("Missing registered MSL source for \(spec.name)")
            }
            result[spec.name] = threadgroupBytes(
                inKernelSource: source, constants: spec.constants)
        }
        return result
    }

    /// Exact worst-case threadgroup memory (bytes) parsed directly from every PR 4 DSpark
    /// non-NAX Metal kernel source registered in `Inkling2CertifiedHead` (`<= 24,576 B` ceiling).
    static func dsparkNonNAXKernelThreadgroupBytes() -> [String: Int] {
        _ = (
            dsparkBaseGemvKernel, packShortlistQ3Kernel, prepShortlistFWHTKernel,
            packShortlistVQKernel, dsparkShortlistVQGemvKernel, dsparkBaseQ3GemvKernel,
            dsparkBaseTileKernel
        )
        let specs: [(name: String, constants: [String: Int])] = [
            ("inkling2_dspark_base_gemv", [:]),
            ("inkling2_dspark_pack_shortlist_q3", ["K": 4096]),
            ("inkling2_dspark_prep_shortlist_fwht", ["K": 4096]),
            ("inkling2_dspark_pack_shortlist_vq", [:]),
            ("inkling2_dspark_shortlist_vq_gemv", [:]),
            ("inkling2_dspark_base_q3_gemv", [:]),
            ("inkling2_dspark_base", [:]),
        ]
        let registered = nonNAXRegisteredKernelNames(owner: "certified_dspark")
        let audited = Set(specs.map(\.name))
        precondition(
            audited == registered,
            "dsparkNonNAXKernelThreadgroupBytes spec mismatch: missing=\(registered.subtracting(audited)) extra=\(audited.subtracting(registered))"
        )
        var result: [String: Int] = [:]
        for spec in specs {
            guard let source = nonNAXKernelRegistry.source(for: spec.name) else {
                preconditionFailure("Missing registered MSL source for \(spec.name)")
            }
            result[spec.name] = threadgroupBytes(
                inKernelSource: source, constants: spec.constants)
        }
        return result
    }

    private struct ShortlistQ4 {
        let list: MLXArray
        let codes4: MLXArray
        let scales4: MLXArray
        let rowScale4: MLXArray
        var residentBytes: Int { codes4.nbytes + scales4.nbytes + rowScale4.nbytes }
    }

    struct ShortlistQ3 {
        let list: MLXArray
        let codes3: MLXArray
        let scales3: MLXArray
        let rowScale3: MLXArray
        let isVQ225: Bool
        var residentBytes: Int { codes3.nbytes + scales3.nbytes + rowScale3.nbytes }
    }

    private let shortlistQ4Lock = NSLock()
    private var cachedShortlistQ4: ShortlistQ4?
    private var cachedShortlistQ3: ShortlistQ3?

    var shortlistResidentBytes: Int {
        shortlistQ4Lock.withLock {
            (cachedShortlistQ4?.residentBytes ?? 0) + (cachedShortlistQ3?.residentBytes ?? 0)
        }
    }

    func invalidateShortlistCaches() {
        shortlistQ4Lock.withLock {
            cachedShortlistQ4 = nil
            cachedShortlistQ3 = nil
        }
        indicesLock.withLock {
            cachedRowIndices = nil
        }
    }

    deinit {
        invalidateShortlistCaches()
    }

    private static var dsparkShortlistVQEnabled: Bool { dsparkVQActive }
    private static let dsparkQ4EnabledFromEnvironment: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_CERTIFIED_DSPARK_Q4", default: false)
    @TaskLocal static var dsparkQ4Override: Bool? = nil
    private static var dsparkQ4Enabled: Bool {
        dsparkVQActive && (dsparkQ4Override ?? dsparkQ4EnabledFromEnvironment)
    }
    private static let dsparkShortlistBits: Int = parseIntSwitch(
        "DARKBLOOM_INKLING2_CERTIFIED_DSPARK_BITS", default: 3, valid: { $0 == 3 || $0 == 4 })

    public let softcapEnvelope: Envelope
    let softcapTable: MLXArray
    let lowerEnvelope: MLXArray
    let upperEnvelope: MLXArray
    /// Number of bf16 grid steps where the GPU softcap decreases (8 on M5: |x| in 236 ... 249).
    public let softcapDecreasingSteps: Int

    public static let group = 64
    /// Exact-stage threadgroups; tiles beyond them loop (grid stride).
    static let exactThreadgroups = 64
    /// Stage-2 simdgroups; list rows beyond them loop.
    static let listSimdgroups = 1024
    /// Stage-2 threadgroups of the MMA proxy; list tiles beyond them loop.
    static let listTileGroups = 256

    public struct Selection {
        /// `[R]` int32 tokens.
        public let tokens: MLXArray
        /// `[R]` int32: 1 where the row's full logits would hold a NaN (the engine's non-finite rule).
        public let nonFinite: MLXArray
        /// `[2]` uint32: rows re-bounded by the int8 proxy, rows given exact logits (union over R).
        public let candidateCounts: MLXArray
    }

    /// A map of bf16 values tabulated on all 65,536 bf16 bit patterns, with monotone envelopes, so
    /// bounds `l <= x <= u` on a bf16 value become bounds `lower[l] <= map(x) <= upper[u]` even
    /// where the map (as the GPU evaluates it) is not monotone.
    public struct Envelope: @unchecked Sendable {
        /// `[65536]` float32: the map at every bf16 bit pattern.
        public let table: MLXArray
        /// `[65536]` float32, non-decreasing along the bf16 order (±infinity included): the
        /// minimum of the map over every non-NaN value at or above the pattern's value. NaN at
        /// NaN patterns.
        public let lower: MLXArray
        /// `[65536]` float32, non-decreasing: the maximum of the map over every non-NaN value at or
        /// below the pattern's value. NaN at NaN patterns.
        public let upper: MLXArray
        /// Steps along the bf16 order where the map decreases.
        public let decreasingSteps: Int

        /// Tabulates `transform`, which receives all 65,536 bf16 values as one bf16 `[65536]`
        /// array and must apply the consumer's own ops (same dtypes, same order), so the table
        /// holds exactly what the consumer computes. The result is stored as float32 (exact for
        /// bf16, f16 and f32 results).
        public init(_ transform: (MLXArray) -> MLXArray) {
            let grid = MLXArray(Array(UInt16(0) ... UInt16.max), [65536]).view(dtype: .bfloat16)
            let table = transform(grid).asType(.float32)
            eval(table)
            let f = table.asArray(Float.self)
            let values = grid.asType(.float32).asArray(Float.self)
            // Every non-NaN value, ±infinity included: a bound that rounds to ±infinity still
            // gets a finite or infinite envelope value, never NaN.
            let ordered = (0 ..< 65536).filter { !values[$0].isNaN }
                .sorted { values[$0] < values[$1] || (values[$0] == values[$1] && $0 < $1) }
            var down = [Float](repeating: .nan, count: 65536)
            var up = [Float](repeating: .nan, count: 65536)
            var running = -Float.infinity
            var decreasing = 0
            for (i, index) in ordered.enumerated() {
                if i > 0, f[index] < f[ordered[i - 1]] { decreasing += 1 }
                running = max(running, f[index])
                up[index] = running
            }
            running = .infinity
            for index in ordered.reversed() {
                running = min(running, f[index])
                down[index] = running
            }
            self.table = table
            self.lower = MLXArray(down, [65536])
            self.upper = MLXArray(up, [65536])
            self.decreasingSteps = decreasing
            eval(self.lower, self.upper)
        }

        /// The identity on bf16 values: bounds of the bf16-rounded product itself.
        public static func identity() -> Envelope { Envelope { $0 } }
    }

    /// `weight`: the unembedding `[N, K]` bf16 the engine multiplies (K a multiple of 256).
    /// `softcap`: the engine's FP32 logit transform, evaluated here once on every bf16 value.
    public init(weight: MLXArray, softcap: (MLXArray) -> MLXArray) throws {
        guard weight.ndim == 2, weight.dtype == .bfloat16, weight.dim(1) % 256 == 0 else {
            throw Inkling2Bytes.Failure.unsupported(
                "certified head needs bf16 [N, K], K % 256 == 0")
        }
        rows = weight.dim(0)
        columns = weight.dim(1)
        self.weight = weight
        let bits = weight.view(dtype: .uint16).asArray(UInt16.self)
        let buildNax =
            Self.naxActive && weight.dim(1) % 256 == 0 && weight.dim(1) <= 4096
            && weight.dim(0) > 0
        let built = bits.withUnsafeBufferPointer {
            Self.buildProxies(
                $0, rows: weight.dim(0), columns: weight.dim(1),
                warpBlock4: Self.lm16WarpBlkActive && !buildNax)
        }
        (codes4, scales4, rowScale4, bound4, rowMeta4) = built.p4
        codes4WarpBlk = built.wb4?.codes
        scales4WarpBlk = built.wb4?.scales
        (codes8, scales8, bound8) = built.p8

        let envelope = Envelope { softcap($0.asType(.float32)) }
        softcapEnvelope = envelope
        softcapTable = envelope.table
        lowerEnvelope = envelope.lower
        upperEnvelope = envelope.upper
        softcapDecreasingSteps = envelope.decreasingSteps
        var toEval = [
            codes4, scales4, rowScale4, bound4, rowMeta4, codes8, scales8, bound8,
            lowerEnvelope, upperEnvelope,
        ]
        if let cwb = codes4WarpBlk, let swb = scales4WarpBlk {
            toEval.append(cwb)
            toEval.append(swb)
        }
        if buildNax {
            let (pack4d, rowSc, rn4, wBar) = Self.buildNaxH256Index(weight)
            nax4dPack = pack4d
            naxRowScale = rowSc
            naxRnorm4 = rn4
            naxWBar = wBar
            toEval.append(contentsOf: [pack4d, rowSc, rn4, wBar])
            eval(toEval)
            warmNaxGreedy()
        } else {
            nax4dPack = nil
            naxRowScale = nil
            naxRnorm4 = nil
            naxWBar = nil
            eval(toEval)
        }
    }

    // MARK: Proxies

    private struct WarpBlock4Pass: @unchecked Sendable {
        let n: Int
        let cw: Int
        let ni: Int
        let nBlks: Int
        let codes4: UnsafeBufferPointer<UInt32>
        let scales4: UnsafeBufferPointer<UInt32>
        let wbCodes: UnsafeMutableBufferPointer<UInt32>
        let wbScales: UnsafeMutableBufferPointer<UInt32>

        func run(blocksFrom b0: Int, to b1: Int) {
            let cSrc = codes4.baseAddress!
            let sSrc = scales4.baseAddress!
            let cDst = wbCodes.baseAddress!
            let sDst = wbScales.baseAddress!
            for blk in b0 ..< b1 {
                let baseRow = blk * 4
                let cBlkDst = cDst + blk * (ni * 128)
                let sBlkDst = sDst + blk * (ni * 4)
                for i in 0 ..< ni {
                    let cStepDst = cBlkDst + i * 128
                    let sStepDst = sBlkDst + i * 4
                    for t in 0 ..< 4 {
                        let ri = min(baseRow + t, n - 1)
                        (cStepDst + t * 32).update(from: cSrc + ri * cw + i * 32, count: 32)
                        sStepDst[t] = sSrc[ri * ni + i]
                    }
                }
            }
        }
    }

    /// Stage-1 16-level symmetric Gaussian Lloyd-Max int4 (`G = 32`, packed 4-bit LUT scales + FP32
    /// `rowScale`, `4.125 bpw`) and Stage-2 symmetric int8 (`G = 64`, FP16 scales) with per-row bound constants.
    static func buildProxies(
        _ bits: UnsafeBufferPointer<UInt16>, rows n: Int, columns k: Int, warpBlock4: Bool = false
    ) -> (
        p4: (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray),
        p8: (MLXArray, MLXArray, MLXArray),
        wb4: (codes: MLXArray, scales: MLXArray)?
    ) {
        let wordsS4 = k / 256
        let groups8 = k / group
        var codes4 = [UInt32](repeating: 0, count: n * (k / 8))
        var scales4 = [UInt32](repeating: 0, count: n * wordsS4)
        var rowScale4 = [Float](repeating: 0, count: n)
        var bound4 = [Float](repeating: 0, count: n)
        var rowMeta4 = [Float](repeating: 0, count: n * 2)
        var codes8 = [Int8](repeating: 0, count: n * k)
        var scales8 = [Float16](repeating: 1, count: n * groups8)
        var bound8 = [Float](repeating: 0, count: n)
        // Proxy sums: own FMA chains (RNE). Exact sums: MMA accumulation, budgeted at 4 ulp-halves.
        let terms = Double(k + 64)
        let gamma = terms * 0x1p-22 / (1 - terms * 0x1p-22)
        let gammaProxy = gamma
        let gammaExact = gamma
        codes4.withUnsafeMutableBufferPointer { c4 in
            scales4.withUnsafeMutableBufferPointer { s4 in
                rowScale4.withUnsafeMutableBufferPointer { rs4 in
                    bound4.withUnsafeMutableBufferPointer { b4 in
                        rowMeta4.withUnsafeMutableBufferPointer { rm4 in
                            codes8.withUnsafeMutableBufferPointer { c8 in
                                scales8.withUnsafeMutableBufferPointer { s8 in
                                    bound8.withUnsafeMutableBufferPointer { b8 in
                                        let pass = ProxyPass(
                                            bits: bits, rows: n, columns: k, gammaProxy: gammaProxy,
                                            gammaExact: gammaExact, codes4: c4, scales4: s4,
                                            rowScale4: rs4, bound4: b4, rowMeta4: rm4, codes8: c8,
                                            scales8: s8, bound8: b8)
                                        DispatchQueue.concurrentPerform(iterations: (n + 255) / 256)
                                        {
                                            pass.run(rowsFrom: $0 * 256, to: min(n, $0 * 256 + 256))
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        var wb4: (codes: MLXArray, scales: MLXArray)? = nil
        if warpBlock4 {
            let nBlks = (n + 3) / 4
            var wbCodes = [UInt32](repeating: 0, count: nBlks * wordsS4 * 128)
            var wbScales = [UInt32](repeating: 0, count: nBlks * wordsS4 * 4)
            codes4.withUnsafeBufferPointer { c4 in
                scales4.withUnsafeBufferPointer { s4 in
                    wbCodes.withUnsafeMutableBufferPointer { dstC in
                        wbScales.withUnsafeMutableBufferPointer { dstS in
                            let pack = WarpBlock4Pass(
                                n: n, cw: k / 8, ni: wordsS4, nBlks: nBlks,
                                codes4: c4, scales4: s4, wbCodes: dstC, wbScales: dstS)
                            DispatchQueue.concurrentPerform(iterations: (nBlks + 63) / 64) {
                                pack.run(blocksFrom: $0 * 64, to: min(nBlks, $0 * 64 + 64))
                            }
                        }
                    }
                }
            }
            wb4 = (
                MLXArray(wbCodes, [nBlks, wordsS4, 128]), MLXArray(wbScales, [nBlks, wordsS4, 4])
            )
        }
        return (
            (
                MLXArray(codes4, [n, k / 8]), MLXArray(scales4, [n, wordsS4]),
                MLXArray(rowScale4, [n]), MLXArray(bound4, [n]), MLXArray(rowMeta4, [n, 2])
            ),
            (MLXArray(codes8, [n, k]), MLXArray(scales8, [n, groups8]), MLXArray(bound8, [n])),
            wb4
        )
    }

    private struct ProxyPass: @unchecked Sendable {
        let bits: UnsafeBufferPointer<UInt16>
        let rows: Int
        let columns: Int
        let gammaProxy: Double
        let gammaExact: Double
        let codes4: UnsafeMutableBufferPointer<UInt32>
        let scales4: UnsafeMutableBufferPointer<UInt32>
        let rowScale4: UnsafeMutableBufferPointer<Float>
        let bound4: UnsafeMutableBufferPointer<Float>
        let rowMeta4: UnsafeMutableBufferPointer<Float>
        let codes8: UnsafeMutableBufferPointer<Int8>
        let scales8: UnsafeMutableBufferPointer<Float16>
        let bound8: UnsafeMutableBufferPointer<Float>

        @inline(__always)
        private static func lm16Index(_ ax: Double) -> Int {
            if ax < 0.40234375 {
                if ax < 0.19091796875 { return ax < 0.09423828125 ? 0 : 1 }
                return ax < 0.29296875 ? 2 : 3
            }
            if ax < 0.67578125 { return ax < 0.5263671875 ? 4 : 5 }
            return ax < 0.87890625 ? 6 : 7
        }

        private static let s4Lut: [Double] = [
            0.0, 0.2021484375, 0.3232421875, 0.40234375,
            0.458984375, 0.5068359375, 0.5498046875, 0.591796875,
            0.6328125, 0.6748046875, 0.7177734375, 0.76171875,
            0.8095703125, 0.861328125, 0.9228515625, 1.0,
        ]

        @inline(__always)
        private static func s4Index(_ r: Double) -> Int {
            if r < 0.6123046875 {
                if r < 0.4306640625 {
                    if r < 0.2626953125 { return r < 0.10107421875 ? 0 : 1 }
                    return r < 0.36279296875 ? 2 : 3
                }
                if r < 0.5283203125 { return r < 0.48291015625 ? 4 : 5 }
                return r < 0.57080078125 ? 6 : 7
            }
            if r < 0.78564453125 {
                if r < 0.6962890625 { return r < 0.65380859375 ? 8 : 9 }
                return r < 0.73974609375 ? 10 : 11
            }
            if r < 0.89208984375 { return r < 0.83544921875 ? 12 : 13 }
            return r < 0.96142578125 ? 14 : 15
        }

        func run(rowsFrom start: Int, to end: Int) {
            let k = columns
            let groups4 = k / 32
            let groups8 = k / group
            let wordsPerRow4 = k / 8
            let pos: (Double, Double, Double, Double, Double, Double, Double, Double) = (
                0.046875, 0.1416015625, 0.240234375, 0.345703125,
                0.458984375, 0.59375, 0.7578125, 1.0
            )
            @inline(__always)
            func posAt(_ i: Int) -> Double {
                switch i {
                case 0: return pos.0
                case 1: return pos.1
                case 2: return pos.2
                case 3: return pos.3
                case 4: return pos.4
                case 5: return pos.5
                case 6: return pos.6
                default: return pos.7
                }
            }
            var w = [Double](repeating: 0, count: k)
            var gs4 = [Double](repeating: 0, count: groups4)
            for row in start ..< end {
                var wn = 0.0
                for i in 0 ..< k {
                    let value = Double(Float(bitPattern: UInt32(bits[row * k + i]) << 16))
                    w[i] = value
                    wn += value * value
                }
                var maxS4 = 0.0
                for g in 0 ..< groups4 {
                    let gStart = g * 32
                    let gEnd = gStart + 32
                    var amax = 0.0
                    var ss = 0.0
                    for i in gStart ..< gEnd {
                        let a = abs(w[i])
                        amax = max(amax, a)
                        ss += w[i] * w[i]
                    }
                    var bestS = amax
                    var bestE = Double.infinity
                    if amax > 0 && amax.isFinite {
                        for initIdx in 0 ..< 2 {
                            var s = initIdx == 0 ? amax : (ss / 32.0).squareRoot() * 2.7326
                            if !(s > 0) || !s.isFinite { continue }
                            for _ in 0 ..< 2 {
                                let inv = 1.0 / s
                                var num = 0.0
                                var den = 0.0
                                for i in gStart ..< gEnd {
                                    let a = abs(w[i])
                                    let lv = posAt(Self.lm16Index(a * inv))
                                    num += a * lv
                                    den += lv * lv
                                }
                                if den > 0 && num > 0 {
                                    let ns = num / den
                                    if ns.isFinite { s = ns }
                                }
                            }
                            let inv = 1.0 / s
                            var e = 0.0
                            for i in gStart ..< gEnd {
                                let a = abs(w[i])
                                let df = a - posAt(Self.lm16Index(a * inv)) * s
                                e += df * df
                            }
                            if e < bestE {
                                bestE = e
                                bestS = s
                            }
                        }
                    } else {
                        bestS = 0.0
                    }
                    gs4[g] = bestS
                    if bestS.isFinite { maxS4 = max(maxS4, bestS) }
                }
                var rsc: Float = (maxS4 > 0 && maxS4.isFinite) ? Float(maxS4) : 0.0
                if rsc > 0 && rsc.isFinite {
                    var numR = 0.0
                    var denR = 0.0
                    let invMax = 1.0 / maxS4
                    for g in 0 ..< groups4 {
                        let lv = Self.s4Lut[Self.s4Index(gs4[g] * invMax)]
                        numR += gs4[g] * lv
                        denR += lv * lv
                    }
                    if denR > 0 && numR > 0 {
                        let opt = Float(numR / denR)
                        if opt > 0 && opt.isFinite { rsc = opt }
                    }
                }
                rowScale4[row] = rsc
                var err4 = 0.0
                var qn4 = 0.0
                let rowBase4 = row * wordsPerRow4
                let wordsS4 = k / 256
                let sBase4 = row * wordsS4
                for wIdx in 0 ..< wordsS4 { scales4[sBase4 + wIdx] = 0 }
                for g in 0 ..< groups4 {
                    let gStart = g * 32
                    let qi = (rsc > 0 && rsc.isFinite) ? Self.s4Index(gs4[g] / Double(rsc)) : 0
                    scales4[sBase4 + (g >> 3)] |= UInt32(qi) << (4 * (g & 7))
                    let sc = Self.s4Lut[qi] * Double(rsc)
                    if sc > 0 && sc.isFinite {
                        let inv = 1.0 / sc
                        for u in 0 ..< 4 {
                            let b = gStart + u * 8
                            var word: UInt32 = 0
                            for t in 0 ..< 8 {
                                let v = w[b + t]
                                let neg = v < 0
                                let idx = Self.lm16Index(abs(v) * inv)
                                let code = UInt32(idx | (neg ? 8 : 0))
                                word |= code << (4 * t)
                                let d = (neg ? -posAt(idx) : posAt(idx)) * sc
                                err4 += (v - d) * (v - d)
                                qn4 += d * d
                            }
                            codes4[rowBase4 + g * 4 + u] = word
                        }
                    } else {
                        for u in 0 ..< 4 { codes4[rowBase4 + g * 4 + u] = 0 }
                        for i in gStart ..< (gStart + 32) { err4 += w[i] * w[i] }
                    }
                }
                var err8 = 0.0
                var qn8 = 0.0
                for g in 0 ..< groups8 {
                    let gStart = g * group
                    let gEnd = gStart + group
                    var amax = 0.0
                    for i in gStart ..< gEnd { amax = max(amax, abs(w[i])) }
                    var s8 = Float16(Float(amax / 127.0))
                    if !(s8 > 0) || !s8.isFinite { s8 = 1 }
                    let sd8 = Double(s8)
                    let inv8 = 1.0 / sd8
                    for i in gStart ..< gEnd {
                        let q = max(-127.0, min(127.0, (w[i] * inv8).rounded()))
                        let iq = q.isFinite ? Int8(q) : 0
                        let d = Double(iq) * sd8
                        codes8[row * k + i] = iq
                        err8 += (w[i] - d) * (w[i] - d)
                        qn8 += d * d
                    }
                    scales8[row * groups8 + g] = s8
                }
                func constant(_ err: Double, _ qn: Double) -> Float {
                    let c =
                        (err.squareRoot() + gammaProxy * qn.squareRoot()
                            + gammaExact * wn.squareRoot()) * (1 + 1e-6)
                    return c.isFinite ? Float(c).nextUp : .infinity
                }
                let b4Val = constant(err4, qn4)
                bound4[row] = b4Val
                rowMeta4[row * 2] = rsc
                rowMeta4[row * 2 + 1] = b4Val
                bound8[row] = constant(err8, qn8)
            }
        }
    }

    // MARK: Kernels

    static let certifiedHeader = Inkling2Scratch.metalSource + certifiedHelpers

    /// Shared helpers for certified proxy bounds, ordered-uint atomic tau max, and 4-bit LM16 /
    /// 8-bit proxy weight loads.
    private static let certifiedHelpers = """
        #include <metal_simdgroup_matrix>
        constant ushort INK2_LM16_BF16[16] = {
            0x3D40u, 0x3E11u, 0x3E76u, 0x3EB1u, 0x3EEBu, 0x3F18u, 0x3F42u, 0x3F80u,
            0xBD40u, 0xBE11u, 0xBE76u, 0xBEB1u, 0xBEEBu, 0xBF18u, 0xBF42u, 0xBF80u
        };
        constant half INK2_LM16_F16[16] = {
            0.046875h, 0.1416015625h, 0.240234375h, 0.345703125h, 0.458984375h, 0.59375h, 0.7578125h, 1.0h,
           -0.046875h,-0.1416015625h,-0.240234375h,-0.345703125h,-0.458984375h,-0.59375h,-0.7578125h,-1.0h
        };
        constant float INK2_LM16_F32[16] = {
            0.046875f, 0.1416015625f, 0.240234375f, 0.345703125f, 0.458984375f, 0.59375f, 0.7578125f, 1.0f,
           -0.046875f,-0.1416015625f,-0.240234375f,-0.345703125f,-0.458984375f,-0.59375f,-0.7578125f,-1.0f
        };
        constant float INK2_S4_LUT[16] = {
            0.0f, 0.2021484375f, 0.3232421875f, 0.40234375f, 0.458984375f, 0.5068359375f, 0.5498046875f, 0.591796875f,
            0.6328125f, 0.6748046875f, 0.7177734375f, 0.76171875f, 0.8095703125f, 0.861328125f, 0.9228515625f, 1.0f
        };
        constant half INK2_LM8_F16[8] = {
            0.1138916015625h, 0.351318359375h, 0.62451171875h, 1.0h,
           -0.1138916015625h,-0.351318359375h,-0.62451171875h,-1.0h
        };
        // `INK2_LM8_P2[a | b << 3]` = `half2(INK2_LM8_F16[a], INK2_LM8_F16[b])` bits: 1 lookup per 2 3-bit codes.
        constant uint INK2_LM8_P2[64] = {
            0x2F4A2F4Au, 0x2F4A359Fu, 0x2F4A38FFu, 0x2F4A3C00u, 0x2F4AAF4Au, 0x2F4AB59Fu, 0x2F4AB8FFu, 0x2F4ABC00u,
            0x359F2F4Au, 0x359F359Fu, 0x359F38FFu, 0x359F3C00u, 0x359FAF4Au, 0x359FB59Fu, 0x359FB8FFu, 0x359FBC00u,
            0x38FF2F4Au, 0x38FF359Fu, 0x38FF38FFu, 0x38FF3C00u, 0x38FFAF4Au, 0x38FFB59Fu, 0x38FFB8FFu, 0x38FFBC00u,
            0x3C002F4Au, 0x3C00359Fu, 0x3C0038FFu, 0x3C003C00u, 0x3C00AF4Au, 0x3C00B59Fu, 0x3C00B8FFu, 0x3C00BC00u,
            0xAF4A2F4Au, 0xAF4A359Fu, 0xAF4A38FFu, 0xAF4A3C00u, 0xAF4AAF4Au, 0xAF4AB59Fu, 0xAF4AB8FFu, 0xAF4ABC00u,
            0xB59F2F4Au, 0xB59F359Fu, 0xB59F38FFu, 0xB59F3C00u, 0xB59FAF4Au, 0xB59FB59Fu, 0xB59FB8FFu, 0xB59FBC00u,
            0xB8FF2F4Au, 0xB8FF359Fu, 0xB8FF38FFu, 0xB8FF3C00u, 0xB8FFAF4Au, 0xB8FFB59Fu, 0xB8FFB8FFu, 0xB8FFBC00u,
            0xBC002F4Au, 0xBC00359Fu, 0xBC0038FFu, 0xBC003C00u, 0xBC00AF4Au, 0xBC00B59Fu, 0xBC00B8FFu, 0xBC00BC00u
        };
        // `INK2_LM16_P2[a | b << 4]` = `half2(INK2_LM16_F16[a], INK2_LM16_F16[b])` bits: 1 lookup per 2 4-bit codes.
        constant uint INK2_LM16_P2[256] = {
            0x2A002A00u, 0x2A003088u, 0x2A0033B0u, 0x2A003588u, 0x2A003758u, 0x2A0038C0u, 0x2A003A10u, 0x2A003C00u,
            0x2A00AA00u, 0x2A00B088u, 0x2A00B3B0u, 0x2A00B588u, 0x2A00B758u, 0x2A00B8C0u, 0x2A00BA10u, 0x2A00BC00u,
            0x30882A00u, 0x30883088u, 0x308833B0u, 0x30883588u, 0x30883758u, 0x308838C0u, 0x30883A10u, 0x30883C00u,
            0x3088AA00u, 0x3088B088u, 0x3088B3B0u, 0x3088B588u, 0x3088B758u, 0x3088B8C0u, 0x3088BA10u, 0x3088BC00u,
            0x33B02A00u, 0x33B03088u, 0x33B033B0u, 0x33B03588u, 0x33B03758u, 0x33B038C0u, 0x33B03A10u, 0x33B03C00u,
            0x33B0AA00u, 0x33B0B088u, 0x33B0B3B0u, 0x33B0B588u, 0x33B0B758u, 0x33B0B8C0u, 0x33B0BA10u, 0x33B0BC00u,
            0x35882A00u, 0x35883088u, 0x358833B0u, 0x35883588u, 0x35883758u, 0x358838C0u, 0x35883A10u, 0x35883C00u,
            0x3588AA00u, 0x3588B088u, 0x3588B3B0u, 0x3588B588u, 0x3588B758u, 0x3588B8C0u, 0x3588BA10u, 0x3588BC00u,
            0x37582A00u, 0x37583088u, 0x375833B0u, 0x37583588u, 0x37583758u, 0x375838C0u, 0x37583A10u, 0x37583C00u,
            0x3758AA00u, 0x3758B088u, 0x3758B3B0u, 0x3758B588u, 0x3758B758u, 0x3758B8C0u, 0x3758BA10u, 0x3758BC00u,
            0x38C02A00u, 0x38C03088u, 0x38C033B0u, 0x38C03588u, 0x38C03758u, 0x38C038C0u, 0x38C03A10u, 0x38C03C00u,
            0x38C0AA00u, 0x38C0B088u, 0x38C0B3B0u, 0x38C0B588u, 0x38C0B758u, 0x38C0B8C0u, 0x38C0BA10u, 0x38C0BC00u,
            0x3A102A00u, 0x3A103088u, 0x3A1033B0u, 0x3A103588u, 0x3A103758u, 0x3A1038C0u, 0x3A103A10u, 0x3A103C00u,
            0x3A10AA00u, 0x3A10B088u, 0x3A10B3B0u, 0x3A10B588u, 0x3A10B758u, 0x3A10B8C0u, 0x3A10BA10u, 0x3A10BC00u,
            0x3C002A00u, 0x3C003088u, 0x3C0033B0u, 0x3C003588u, 0x3C003758u, 0x3C0038C0u, 0x3C003A10u, 0x3C003C00u,
            0x3C00AA00u, 0x3C00B088u, 0x3C00B3B0u, 0x3C00B588u, 0x3C00B758u, 0x3C00B8C0u, 0x3C00BA10u, 0x3C00BC00u,
            0xAA002A00u, 0xAA003088u, 0xAA0033B0u, 0xAA003588u, 0xAA003758u, 0xAA0038C0u, 0xAA003A10u, 0xAA003C00u,
            0xAA00AA00u, 0xAA00B088u, 0xAA00B3B0u, 0xAA00B588u, 0xAA00B758u, 0xAA00B8C0u, 0xAA00BA10u, 0xAA00BC00u,
            0xB0882A00u, 0xB0883088u, 0xB08833B0u, 0xB0883588u, 0xB0883758u, 0xB08838C0u, 0xB0883A10u, 0xB0883C00u,
            0xB088AA00u, 0xB088B088u, 0xB088B3B0u, 0xB088B588u, 0xB088B758u, 0xB088B8C0u, 0xB088BA10u, 0xB088BC00u,
            0xB3B02A00u, 0xB3B03088u, 0xB3B033B0u, 0xB3B03588u, 0xB3B03758u, 0xB3B038C0u, 0xB3B03A10u, 0xB3B03C00u,
            0xB3B0AA00u, 0xB3B0B088u, 0xB3B0B3B0u, 0xB3B0B588u, 0xB3B0B758u, 0xB3B0B8C0u, 0xB3B0BA10u, 0xB3B0BC00u,
            0xB5882A00u, 0xB5883088u, 0xB58833B0u, 0xB5883588u, 0xB5883758u, 0xB58838C0u, 0xB5883A10u, 0xB5883C00u,
            0xB588AA00u, 0xB588B088u, 0xB588B3B0u, 0xB588B588u, 0xB588B758u, 0xB588B8C0u, 0xB588BA10u, 0xB588BC00u,
            0xB7582A00u, 0xB7583088u, 0xB75833B0u, 0xB7583588u, 0xB7583758u, 0xB75838C0u, 0xB7583A10u, 0xB7583C00u,
            0xB758AA00u, 0xB758B088u, 0xB758B3B0u, 0xB758B588u, 0xB758B758u, 0xB758B8C0u, 0xB758BA10u, 0xB758BC00u,
            0xB8C02A00u, 0xB8C03088u, 0xB8C033B0u, 0xB8C03588u, 0xB8C03758u, 0xB8C038C0u, 0xB8C03A10u, 0xB8C03C00u,
            0xB8C0AA00u, 0xB8C0B088u, 0xB8C0B3B0u, 0xB8C0B588u, 0xB8C0B758u, 0xB8C0B8C0u, 0xB8C0BA10u, 0xB8C0BC00u,
            0xBA102A00u, 0xBA103088u, 0xBA1033B0u, 0xBA103588u, 0xBA103758u, 0xBA1038C0u, 0xBA103A10u, 0xBA103C00u,
            0xBA10AA00u, 0xBA10B088u, 0xBA10B3B0u, 0xBA10B588u, 0xBA10B758u, 0xBA10B8C0u, 0xBA10BA10u, 0xBA10BC00u,
            0xBC002A00u, 0xBC003088u, 0xBC0033B0u, 0xBC003588u, 0xBC003758u, 0xBC0038C0u, 0xBC003A10u, 0xBC003C00u,
            0xBC00AA00u, 0xBC00B088u, 0xBC00B3B0u, 0xBC00B588u, 0xBC00B758u, 0xBC00B8C0u, 0xBC00BA10u, 0xBC00BC00u
        };
        static inline __attribute__((always_inline)) void ink2_u4_f16(
            uint4 u, thread half4& lo, thread half4& hi) {
            lo = half4(float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xFFFF0000u),
                              as_type<float>(u.y << 16), as_type<float>(u.y & 0xFFFF0000u)));
            hi = half4(float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xFFFF0000u),
                              as_type<float>(u.w << 16), as_type<float>(u.w & 0xFFFF0000u)));
        }
        static inline __attribute__((always_inline)) uint ink2_lm8_idx(float ax) {
            if (ax < 0.4879150390625f) return ax < 0.23260498046875f ? 0u : 1u;
            return ax < 0.812255859375f ? 2u : 3u;
        }
        static inline __attribute__((always_inline)) uint ink2_s4_idx(float r) {
            if (r < 0.6123046875f) {
                if (r < 0.4306640625f) {
                    if (r < 0.2626953125f) return r < 0.10107421875f ? 0u : 1u;
                    return r < 0.36279296875f ? 2u : 3u;
                }
                if (r < 0.5283203125f) return r < 0.48291015625f ? 4u : 5u;
                return r < 0.57080078125f ? 6u : 7u;
            }
            if (r < 0.78564453125f) {
                if (r < 0.6962890625f) return r < 0.65380859375f ? 8u : 9u;
                return r < 0.73974609375f ? 10u : 11u;
            }
            if (r < 0.89208984375f) return r < 0.83544921875f ? 12u : 13u;
            return r < 0.96142578125f ? 14u : 15u;
        }
        static inline uint ink2_dep_zero(float v) { return as_type<uint>(v) & 0u; }
        static inline uint ink2_dep_zero(ushort v) { return uint(v) & 0u; }
        static inline uint ink2_bf16_to_ord(uint b) {
            return ((b & 0x7FFFu) == 0u) ? (0x7FFFu + (b >> 15)) : ((b & 0x8000u) ? ((~b) & 0xFFFFu) : (b | 0x8000u));
        }
        static inline uint ink2_ord_to_bf16(uint o) {
            return (o == 0x7FFFu) ? 0x0000u : ((o == 0x8000u) ? 0x8000u : ((o & 0x8000u) ? (o & 0x7FFFu) : ((~o) & 0xFFFFu)));
        }
        static inline uint ink2_float_to_ord(float f) {
            if (isnan(f)) return 0u;
            const uint u = as_type<uint>(f);
            return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        }
        static inline float ink2_read_tau(float v) { return v; }
        static inline float ink2_read_tau(uint o) {
            if (o == 0u) return -INFINITY;
            return as_type<float>((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
        }
        static inline void ink2_bound_bits(
            float a, float bnd, float hn, thread uint& lb, thread uint& hb) {
            float l = -INFINITY, h = INFINITY;
            if (isfinite(hn) && isfinite(a)) {
                const float b = bnd * hn, m = (fabs(a) + b) * 1e-6f + 1e-30f;
                l = (a - b) - m; h = (a + b) + m;
                if (isnan(l)) l = -INFINITY;
                if (isnan(h)) h = INFINITY;
            }
            lb = as_type<uint>(l); hb = as_type<uint>(h);
            lb = (lb + 0x7FFFu + ((lb >> 16) & 1u)) >> 16;
            hb = (hb + 0x7FFFu + ((hb >> 16) & 1u)) >> 16;
        }
        static inline __attribute__((always_inline)) void ink2_u4_bf16(
            uint4 u, thread float4& lo, thread float4& hi) {
            lo = float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xFFFF0000u),
                        as_type<float>(u.y << 16), as_type<float>(u.y & 0xFFFF0000u));
            hi = float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xFFFF0000u),
                        as_type<float>(u.w << 16), as_type<float>(u.w & 0xFFFF0000u));
        }
        static inline __attribute__((always_inline)) void ink2_reduce_best8(thread uint& oa, thread uint& r) {
            #define RB8(d) { uint oo = simd_shuffle_xor(oa, d), rr = simd_shuffle_xor(r, d); if (oo > oa || (oo == oa && rr > r)) { oa = oo; r = rr; } }
            RB8(2) RB8(4) RB8(16)
            #undef RB8
        }
        template <int QB, int K, typename T, typename C>
        static inline __attribute__((always_inline)) void ink2_load_unpack_half(
            const device C* codes, uint row, int grp, int half_, uint q,
            thread simdgroup_matrix<T, 8, 8>& A0, thread simdgroup_matrix<T, 8, 8>& A1,
            thread simdgroup_matrix<T, 8, 8>& A2, thread simdgroup_matrix<T, 8, 8>& A3) {
            if constexpr (QB == 4) {
                const uint u = ((const device uint*)codes)[size_t(row) * (K / 8) + (grp * 2 + half_) * 4 + q];
                A0.thread_elements()[0] = as_type<T>(INK2_LM16_BF16[u & 15u]); A0.thread_elements()[1] = as_type<T>(INK2_LM16_BF16[(u >> 4) & 15u]);
                A1.thread_elements()[0] = as_type<T>(INK2_LM16_BF16[(u >> 8) & 15u]); A1.thread_elements()[1] = as_type<T>(INK2_LM16_BF16[(u >> 12) & 15u]);
                A2.thread_elements()[0] = as_type<T>(INK2_LM16_BF16[(u >> 16) & 15u]); A2.thread_elements()[1] = as_type<T>(INK2_LM16_BF16[(u >> 20) & 15u]);
                A3.thread_elements()[0] = as_type<T>(INK2_LM16_BF16[(u >> 24) & 15u]); A3.thread_elements()[1] = as_type<T>(INK2_LM16_BF16[u >> 28]);
            } else {
                const uint2 u = ((const device uint2*)codes)[size_t(row) * (K / 8) + (grp * 2 + half_) * 4 + q];
                const char4 c0 = as_type<char4>(u.x), c1 = as_type<char4>(u.y);
                A0.thread_elements()[0] = static_cast<T>(c0.x); A0.thread_elements()[1] = static_cast<T>(c0.y);
                A1.thread_elements()[0] = static_cast<T>(c0.z); A1.thread_elements()[1] = static_cast<T>(c0.w);
                A2.thread_elements()[0] = static_cast<T>(c1.x); A2.thread_elements()[1] = static_cast<T>(c1.y);
                A3.thread_elements()[0] = static_cast<T>(c1.z); A3.thread_elements()[1] = static_cast<T>(c1.w);
            }
        }
        template <typename T>
        static inline __attribute__((always_inline)) void ink2_mma_b4(
            thread simdgroup_float8x8& part,
            simdgroup_matrix<T, 8, 8> A0, simdgroup_matrix<T, 8, 8> A1,
            simdgroup_matrix<T, 8, 8> A2, simdgroup_matrix<T, 8, 8> A3,
            uint4 u, uint4 v, uint sh) {
            simdgroup_matrix<T, 8, 8> B0, B1, B2, B3;
            B0.thread_elements()[0] = as_type<T>(ushort(u.x >> sh)); B0.thread_elements()[1] = as_type<T>(ushort(v.x >> sh));
            B1.thread_elements()[0] = as_type<T>(ushort(u.y >> sh)); B1.thread_elements()[1] = as_type<T>(ushort(v.y >> sh));
            B2.thread_elements()[0] = as_type<T>(ushort(u.z >> sh)); B2.thread_elements()[1] = as_type<T>(ushort(v.z >> sh));
            B3.thread_elements()[0] = as_type<T>(ushort(u.w >> sh)); B3.thread_elements()[1] = as_type<T>(ushort(v.w >> sh));
            simdgroup_multiply_accumulate(part, A0, B0, part);
            simdgroup_multiply_accumulate(part, A1, B1, part);
            simdgroup_multiply_accumulate(part, A2, B2, part);
            simdgroup_multiply_accumulate(part, A3, B3, part);
        }
        template <int RC, int TM, int K, int N, int ACC_R, bool P2 = false, bool WARPBLK = false>
        static inline __attribute__((always_inline)) void ink2_lm16_kloop(
            const device uint* codes, const device uint* scales, const device bfloat* x,
            uint base, uint lane, thread float (&acc)[TM][ACC_R]) {
            constexpr int CW = K / 8, SW4 = K / 256;
            const device uint4* x4 = (const device uint4*)x;
            const uint gShift = (lane >> 2) * 4u;
            if constexpr (WARPBLK) {
                static_assert(TM == 4, "WARPBLK requires TM == 4");
                const uint blk = base >> 2;
                const device uint* cBlk = codes + size_t(blk) * (SW4 * 128u) + lane;
                const device uint4* sBlk = ((const device uint4*)scales) + size_t(blk) * SW4;
                uint u0 = cBlk[0], u1 = cBlk[32], u2 = cBlk[64], u3 = cBlk[96];
                uint4 sw = sBlk[0];
                #pragma clang loop unroll(disable)
                for (int i = 0; i < SW4; i++) {
                    uint nu0 = 0u, nu1 = 0u, nu2 = 0u, nu3 = 0u; uint4 nsw = uint4(0u);
                    if (i + 1 < SW4) {
                        cBlk += 128u; sBlk += 1;
                        nu0 = cBlk[0]; nu1 = cBlk[32]; nu2 = cBlk[64]; nu3 = cBlk[96];
                        nsw = sBlk[0];
                    }
                    const uint idx = uint(i) * 32u + lane;
                    const uint us[4] = {u0, u1, u2, u3};
                    const uint sws[4] = {sw.x, sw.y, sw.z, sw.w};
                    if constexpr (RC <= 2 && P2) {
                        float4 xv0[RC], xv1[RC];
                        #pragma unroll
                        for (int r = 0; r < RC; r++) ink2_u4_bf16(x4[size_t(r) * CW + idx], xv0[r], xv1[r]);
                        #pragma unroll
                        for (int t = 0; t < 4; t++) {
                            const uint u = us[t];
                            const float sc = INK2_S4_LUT[(sws[t] >> gShift) & 15u];
                            const half4 w0 = half4(as_type<half2>(INK2_LM16_P2[u & 255u]), as_type<half2>(INK2_LM16_P2[(u >> 8) & 255u]));
                            const half4 w1 = half4(as_type<half2>(INK2_LM16_P2[(u >> 16) & 255u]), as_type<half2>(INK2_LM16_P2[u >> 24]));
                            #pragma unroll
                            for (int r = 0; r < RC; r++) {
                                acc[t][r] = fma(sc, dot(float4(w0), xv0[r]) + dot(float4(w1), xv1[r]), acc[t][r]);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int t = 0; t < 4; t++) {
                            const uint u = us[t];
                            const float sc = INK2_S4_LUT[(sws[t] >> gShift) & 15u];
                            half4 w0, w1;
                            if constexpr (P2) {
                                w0 = half4(as_type<half2>(INK2_LM16_P2[u & 255u]), as_type<half2>(INK2_LM16_P2[(u >> 8) & 255u]));
                                w1 = half4(as_type<half2>(INK2_LM16_P2[(u >> 16) & 255u]), as_type<half2>(INK2_LM16_P2[u >> 24]));
                            } else {
                                w0 = half4(INK2_LM16_F16[u & 15u], INK2_LM16_F16[(u >> 4) & 15u],
                                           INK2_LM16_F16[(u >> 8) & 15u], INK2_LM16_F16[(u >> 12) & 15u]);
                                w1 = half4(INK2_LM16_F16[(u >> 16) & 15u], INK2_LM16_F16[(u >> 20) & 15u],
                                           INK2_LM16_F16[(u >> 24) & 15u], INK2_LM16_F16[u >> 28]);
                            }
                            #pragma unroll
                            for (int r = 0; r < RC; r++) {
                                float4 xv0, xv1; ink2_u4_bf16(x4[size_t(r) * CW + idx], xv0, xv1);
                                acc[t][r] = fma(sc, dot(float4(w0), xv0) + dot(float4(w1), xv1), acc[t][r]);
                            }
                        }
                    }
                    u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3; sw = nsw;
                }
            } else if (base + uint(TM) <= uint(N)) {
                const device uint* cbase = codes + size_t(base) * CW + lane;
                const device uint* sbase = scales + size_t(base) * SW4;
                uint us[TM], sws[TM];
                #pragma unroll
                for (int t = 0; t < TM; t++) { us[t] = cbase[t * CW]; sws[t] = sbase[t * SW4]; }
                #pragma clang loop unroll(disable)
                for (int i = 0; i < K / 256; i++) {
                    uint nus[TM], nsws[TM];
                    if (i + 1 < K / 256) {
                        const uint offC = uint(i + 1) * 32u;
                        #pragma unroll
                        for (int t = 0; t < TM; t++) { nus[t] = cbase[t * CW + offC]; nsws[t] = sbase[t * SW4 + uint(i + 1)]; }
                    }
                    const uint idx = uint(i) * 32u + lane;
                    if constexpr (RC <= 2 && P2) {
                        float4 xv0[RC], xv1[RC];
                        #pragma unroll
                        for (int r = 0; r < RC; r++) ink2_u4_bf16(x4[size_t(r) * CW + idx], xv0[r], xv1[r]);
                        #pragma unroll
                        for (int t = 0; t < TM; t++) {
                            const uint u = us[t];
                            const float sc = INK2_S4_LUT[(sws[t] >> gShift) & 15u];
                            const half4 w0 = half4(as_type<half2>(INK2_LM16_P2[u & 255u]), as_type<half2>(INK2_LM16_P2[(u >> 8) & 255u]));
                            const half4 w1 = half4(as_type<half2>(INK2_LM16_P2[(u >> 16) & 255u]), as_type<half2>(INK2_LM16_P2[u >> 24]));
                            #pragma unroll
                            for (int r = 0; r < RC; r++) {
                                acc[t][r] = fma(sc, dot(float4(w0), xv0[r]) + dot(float4(w1), xv1[r]), acc[t][r]);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int t = 0; t < TM; t++) {
                            const uint u = us[t];
                            const float sc = INK2_S4_LUT[(sws[t] >> gShift) & 15u];
                            half4 w0, w1;
                            if constexpr (P2) {
                                w0 = half4(as_type<half2>(INK2_LM16_P2[u & 255u]), as_type<half2>(INK2_LM16_P2[(u >> 8) & 255u]));
                                w1 = half4(as_type<half2>(INK2_LM16_P2[(u >> 16) & 255u]), as_type<half2>(INK2_LM16_P2[u >> 24]));
                            } else {
                                w0 = half4(INK2_LM16_F16[u & 15u], INK2_LM16_F16[(u >> 4) & 15u],
                                           INK2_LM16_F16[(u >> 8) & 15u], INK2_LM16_F16[(u >> 12) & 15u]);
                                w1 = half4(INK2_LM16_F16[(u >> 16) & 15u], INK2_LM16_F16[(u >> 20) & 15u],
                                           INK2_LM16_F16[(u >> 24) & 15u], INK2_LM16_F16[u >> 28]);
                            }
                            #pragma unroll
                            for (int r = 0; r < RC; r++) {
                                float4 xv0, xv1; ink2_u4_bf16(x4[size_t(r) * CW + idx], xv0, xv1);
                                acc[t][r] = fma(sc, dot(float4(w0), xv0) + dot(float4(w1), xv1), acc[t][r]);
                            }
                        }
                    }
                    if (i + 1 < K / 256) {
                        #pragma unroll
                        for (int t = 0; t < TM; t++) { us[t] = nus[t]; sws[t] = nsws[t]; }
                    }
                }
            } else {
                #pragma clang loop unroll(disable)
                for (int i = 0; i < K / 256; i++) {
                    const uint idx = uint(i) * 32u + lane;
                    uint us[TM], sws[TM];
                    #pragma unroll
                    for (int t = 0; t < TM; t++) {
                        const uint ri = min(base + uint(t), uint(N - 1));
                        us[t] = codes[size_t(ri) * CW + idx];
                        sws[t] = scales[size_t(ri) * SW4 + uint(i)];
                    }
                    #pragma unroll
                    for (int t = 0; t < TM; t++) {
                        const uint u = us[t];
                        const float sc = INK2_S4_LUT[(sws[t] >> gShift) & 15u];
                        half4 w0, w1;
                        if constexpr (P2) {
                            w0 = half4(as_type<half2>(INK2_LM16_P2[u & 255u]), as_type<half2>(INK2_LM16_P2[(u >> 8) & 255u]));
                            w1 = half4(as_type<half2>(INK2_LM16_P2[(u >> 16) & 255u]), as_type<half2>(INK2_LM16_P2[u >> 24]));
                        } else {
                            w0 = half4(INK2_LM16_F16[u & 15u], INK2_LM16_F16[(u >> 4) & 15u],
                                       INK2_LM16_F16[(u >> 8) & 15u], INK2_LM16_F16[(u >> 12) & 15u]);
                            w1 = half4(INK2_LM16_F16[(u >> 16) & 15u], INK2_LM16_F16[(u >> 20) & 15u],
                                       INK2_LM16_F16[(u >> 24) & 15u], INK2_LM16_F16[u >> 28]);
                        }
                        #pragma unroll
                        for (int r = 0; r < RC; r++) {
                            float4 xv0, xv1; ink2_u4_bf16(x4[size_t(r) * CW + idx], xv0, xv1);
                            acc[t][r] = fma(sc, dot(float4(w0), xv0) + dot(float4(w1), xv1), acc[t][r]);
                        }
                    }
                }
            }
        }
        template <int QB, int K, typename C>
        static inline __attribute__((always_inline)) float ink2_dot_gemv8(
            const device C* codes, uint row, int i, uint lane, float4 xv0, float4 xv1) {
            if constexpr (QB == 4) {
                const uint u = ((const device uint*)codes)[size_t(row) * (K / 8) + i * 32 + lane];
                return fma(INK2_LM16_F32[u & 15u], xv0.x, fma(INK2_LM16_F32[(u >> 4) & 15u], xv0.y,
                       fma(INK2_LM16_F32[(u >> 8) & 15u], xv0.z, INK2_LM16_F32[(u >> 12) & 15u] * xv0.w)))
                     + fma(INK2_LM16_F32[(u >> 16) & 15u], xv1.x, fma(INK2_LM16_F32[(u >> 20) & 15u], xv1.y,
                       fma(INK2_LM16_F32[(u >> 24) & 15u], xv1.z, INK2_LM16_F32[u >> 28] * xv1.w)));
            } else {
                const uint2 b = *((const device uint2*)((const device char*)codes + size_t(row) * K + i * 256 + int(lane) * 8));
                return dot(float4(as_type<char4>(b.x)), xv0) + dot(float4(as_type<char4>(b.y)), xv1);
            }
        }
        """ + "\n"

    static let upperNormBody = """
        const uint r = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        // The whole threadgroup returns here, before it uses threadgroup memory.
        if constexpr (HAS_LIVE_ROWS) { if (int(r) >= max(liveRows[0], 1)) { if (tid == 0u) out[r] = 0.0f; return; } }
        const device uint4* row4 = (const device uint4*)(x + size_t(r) * K);
        float peak = 0.0f, ss = 0.0f; uint bad = 0u;
        for (uint i = tid; i < uint(K / 8); i += 256u) {
            float4 v0, v1; ink2_u4_bf16(row4[i], v0, v1);
            const float4 a0 = fabs(v0), a1 = fabs(v1);
            if (any(isnan(v0)) || any(isinf(v0)) || any(a0 > 1e30f) || any(isnan(v1)) || any(isinf(v1)) || any(a1 > 1e30f)) bad = 1u;
            const float4 m = max(a0, a1); peak = max(peak, max(max(m.x, m.y), max(m.z, m.w)));
            ss += dot(v0, v0) + dot(v1, v1);
        }
        peak = simd_max(peak); ss = simd_sum(ss); bad = simd_or(bad);
        alignas(16) threadgroup float smP[8]; alignas(16) threadgroup float smS[16]; alignas(16) threadgroup uint smB[8];
        if (lane == 0u) { smP[sg] = peak; smS[sg] = ss; smB[sg] = bad; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float p = simd_max(lane < 8u ? smP[lane] : 0.0f), s = simd_sum(lane < 8u ? smS[lane] : 0.0f);
            uint b = simd_or(lane < 8u ? smB[lane] : 0u);
            if (lane == 0u) { smP[0] = p; smS[0] = s; smB[0] = b; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The conditions read threadgroup values set before the barrier, so every thread
        // takes the same branch.
        if (smB[0] != 0u) {
            if (tid == 0u) out[r] = INFINITY;
        } else {
            const float pk = smP[0];
            if (pk == 0.0f) {
                if (tid == 0u) out[r] = 0.0f;
            } else if (pk <= 1e15f && pk >= 1e-15f && isfinite(smS[0])) {
                if (tid == 0u) { const float n = sqrt(smS[0]) * 1.001f; out[r] = (isnan(n) || isinf(n)) ? INFINITY : n; }
            } else {
                float ss2 = 0.0f;
                for (uint i = tid; i < uint(K / 8); i += 256u) { float4 v0, v1; ink2_u4_bf16(row4[i], v0, v1); v0 /= pk; v1 /= pk; ss2 += dot(v0, v0) + dot(v1, v1); }
                // Slots 8...15: threads may still read smS[0] for the branch test.
                ss2 = simd_sum(ss2); if (lane == 0u) smS[8u + sg] = ss2;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) { float tot = simd_sum(lane < 8u ? smS[8u + lane] : 0.0f); if (lane == 0u) { const float n = pk * sqrt(tot) * 1.001f; out[r] = (isnan(n) || isinf(n)) ? INFINITY : n; } }
            }
        }
        threadgroup_clear_exit(tid, threads_per_threadgroup.x, smP, smS, smB);
        """

    /// Fused `upperNorm`: single-pass fast path with exact scaled fallback for extreme magnitudes.
    private static let upperNormKernel = nonNAXMetalKernel(
        name: "inkling2_certified_upper_norm", inputNames: ["x", "liveRows"], outputNames: ["out"],
        source: upperNormBody, header: certifiedHeader)

    /// Fused `upperNorm` + GPU-zeroed `tauBits[192]` for `greedyDetailed` (zero host alloc/upload).
    private static let upperNormTauKernel = nonNAXMetalKernel(
        name: "inkling2_certified_upper_norm_tau", inputNames: ["x", "liveRows"],
        outputNames: ["out", "tauBits"],
        source:
            "if (threadgroup_position_in_grid.x == 0u && thread_index_in_threadgroup < 192u) tauBits[thread_index_in_threadgroup] = 0u;\n"
            + upperNormBody,
        header: certifiedHeader)

    private static let upperNormTauStateKernel = nonNAXMetalKernel(
        name: "inkling2_certified_upper_norm_tau_state", inputNames: ["x", "liveRows"],
        outputNames: ["out", "tauBits", "state"],
        source: """
            if (threadgroup_position_in_grid.x == 0u) {
                const uint t0 = thread_index_in_threadgroup;
                if (t0 < 192u) tauBits[t0] = 0u;
                if (t0 < 200u) state[t0] = 0u;
            }
            """ + upperNormBody,
        header: certifiedHeader)

    /// Coalesced LM16-g32 Stage-1 proxy (`R_CONST = 1...5`, `TM = 4, BM = 8`, double-buffered prefetch,
    /// packed `float2(rowScale, bound)`, parallel `lane < lr` epilogue, 0 B spill on g17s & g15d).
    private static let proxyGemvMultiKernel = makeProxyGemvMultiKernel(touch: false)
    private static let proxyGemvMultiTouchKernel = makeProxyGemvMultiKernel(touch: true)

    static var proxyGemvMultiSource: String {
        return """
            const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint base = (threadgroup_position_in_grid.x * uint(BM) + sg) * uint(TM);
            const int lr = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R_CONST) : R_CONST;
            float acc[TM][R_CONST];
            #pragma unroll
            for (int t = 0; t < TM; t++) for (int r = 0; r < R_CONST; r++) acc[t][r] = 0.0f;
            if (base < uint(N)) {
                if (!HAS_LIVE_ROWS || lr == R_CONST) { ink2_lm16_kloop<R_CONST, TM, K, N, R_CONST, P2_LM16, WARPBLK>(codes, scales, x, base, lane, acc); }
                else if (R_CONST >= 5 && lr == 4) { ink2_lm16_kloop<(R_CONST >= 4 ? 4 : 1), TM, K, N, R_CONST, P2_LM16, WARPBLK>(codes, scales, x, base, lane, acc); }
                else if (R_CONST >= 4 && lr == 3) { ink2_lm16_kloop<(R_CONST >= 3 ? 3 : 1), TM, K, N, R_CONST, P2_LM16, WARPBLK>(codes, scales, x, base, lane, acc); }
                else if (R_CONST >= 3 && lr == 2) { ink2_lm16_kloop<(R_CONST >= 2 ? 2 : 1), TM, K, N, R_CONST, P2_LM16, WARPBLK>(codes, scales, x, base, lane, acc); }
                else { ink2_lm16_kloop<1, TM, K, N, R_CONST, P2_LM16, WARPBLK>(codes, scales, x, base, lane, acc); }
                #pragma unroll
                for (int t = 0; t < TM; t++) for (int r = 0; r < R_CONST; r++) if (!HAS_LIVE_ROWS || r < lr) acc[t][r] = simd_sum(acc[t][r]);
            }
            alignas(16) threadgroup uint tgLbOrd[BM * R_CONST]; alignas(16) threadgroup ulong tgBest[BM * R_CONST];
            if (int(lane) < lr) {
                uint bestLb = 0u; ulong bestPair = 0ull;
                const float hn = norm[lane];
                const device float2* meta2 = (const device float2*)meta;
                ushort hOut[TM];
                #pragma unroll
                for (int t = 0; t < TM; t++) {
                    const uint ri = base + uint(t);
                    if (ri < uint(N)) {
                        const float2 mb = meta2[ri];
                        float aSel = acc[t][0];
                        if constexpr (R_CONST >= 2) if (lane == 1u) aSel = acc[t][1];
                        if constexpr (R_CONST >= 3) if (lane == 2u) aSel = acc[t][2];
                        if constexpr (R_CONST >= 4) if (lane == 3u) aSel = acc[t][3];
                        if constexpr (R_CONST >= 5) if (lane == 4u) aSel = acc[t][4];
                        const float ai = aSel * mb.x;
                        uint lb, hb; ink2_bound_bits(ai, mb.y, hn, lb, hb);
                        bestLb = max(bestLb, ink2_bf16_to_ord(lb));
                        const uint oa = ink2_float_to_ord(ai);
                        if (oa != 0u) bestPair = max(bestPair, (ulong(oa) << 32) | ulong(ri));
                        hOut[t] = ushort(ink2_bf16_to_ord(hb));
                    } else { hOut[t] = 0u; }
                }
                if (TM == 4 && (N % 4 == 0 || R_CONST == 1) && base + 4u <= uint(N)) {
                    *((device ushort4*)(hi + size_t(lane) * N + base)) = ushort4(hOut[0], hOut[1], hOut[2], hOut[3]);
                } else {
                    #pragma unroll
                    for (int t = 0; t < TM; t++) if (base + uint(t) < uint(N)) hi[size_t(lane) * N + base + uint(t)] = hOut[t];
                }
                tgLbOrd[sg * uint(R_CONST) + lane] = bestLb;
                tgBest[sg * uint(R_CONST) + lane] = bestPair;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(tid) < lr) {
                uint mxLb = tgLbOrd[tid]; ulong bp = tgBest[tid];
                for (int s = 1; s < BM; s++) { mxLb = max(mxLb, tgLbOrd[s * R_CONST + tid]); bp = max(bp, tgBest[s * R_CONST + tid]); }
                // Lane tid of each simdgroup wrote column tid (only for tid < lr), and only
                // this thread reads it after the barrier: zero it after the reads.
                for (int s = 0; s < BM; s++) {
                    threadgroup_zero_owned(tgLbOrd, uint(s * R_CONST) + tid);
                    threadgroup_zero_owned(tgBest, uint(s * R_CONST) + tid);
                }
                const uint mx = mxLb != 0u ? ink2_float_to_ord(lower[ink2_ord_to_bf16(mxLb)]) : 0u;
                device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
                if (mx > atomic_load_explicit(&tauA[tid], memory_order_relaxed)) atomic_fetch_max_explicit(&tauA[tid], mx, memory_order_relaxed);
                if (bp > reinterpret_cast<const device ulong*>(tauBits + 64)[tid]) atomic_max_explicit(reinterpret_cast<device atomic_ulong*>(tauBits + 64) + tid, bp, memory_order_relaxed);
            }
            """
    }

    private static func makeProxyGemvMultiKernel(touch: Bool) -> MLXFast.MLXFastKernel {
        return nonNAXMetalKernel(
            name: touch
                ? "inkling2_certified_proxy_gemv_multi_touch"
                : "inkling2_certified_proxy_gemv_multi",
            inputNames: ["codes", "scales", "meta", "x", "norm", "lower", "liveRows", "tauBits"]
                + (touch ? ["slcDep"] : []),
            outputNames: ["hi"],
            source: (touch ? "(void)slcDep;\n" : "") + proxyGemvMultiSource,
            header: certifiedHeader, mutableInputs: ["tauBits"])
    }

    /// Bounds from a proxy (`V == 1`): all rows (LIST 0) or device list (LIST 1). When
    /// `tauBits_shape[0] == 64` (greedy path), skips `lo` writes, fuses `tau = max(lo)` via
    /// ordered-uint atomic max, and writes dense `hi` for LIST 1 (zero -inf fill).
    private static let proxyKernel = nonNAXMetalKernel(
        name: "inkling2_certified_proxy",
        inputNames: [
            "codes", "scales", "rowScale", "bound", "x", "norm", "lower", "upper", "list", "count",
            "tauBits",
        ],
        outputNames: ["lo", "hi"],
        source: proxySource,
        header: certifiedHeader,
        mutableInputs: ["tauBits"])

    static var proxySource: String {
        return """
            constexpr int TM = (QB == 4 ? 2 : 4), NI = K / 256;
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const bool tauMode = tauBits_shape[0] >= 64;
            const bool trackBest = !LIST && tauBits_shape[0] >= 192;
            const uint total = LIST ? count[0] : uint(N);
            const uint stride = LIST ? uint(SIMDGROUPS * TM) : uint(N);
            uint bestOrd = 0u;
            ulong bestPair = 0ull;
            for (uint base = (threadgroup_position_in_grid.x * BM + sg) * TM; base < total; base += stride) {
                uint rs[TM]; float acc[TM];
                #pragma unroll
                for (int t = 0; t < TM; t++) {
                    const uint a = min(base + uint(t), total - 1u);
                    rs[t] = LIST ? list[a] : a;
                    acc[t] = 0.0f;
                }
                for (int i = 0; i < NI; i++) {
                    const int k0 = i * 256 + int(lane) * 8;
                    const int gIdx = (QB == 4) ? (k0 / 32) : (k0 / 64);
                    const int nGrp = (QB == 4) ? (K / 32) : (K / 64);
                    float4 xv0, xv1;
                    ink2_u4_bf16(*((const device uint4*)(x + k0)), xv0, xv1);
                    #pragma unroll
                    for (int t = 0; t < TM; t++) {
                        const float sc = (QB == 4)
                            ? INK2_S4_LUT[(((const device uint*)scales)[size_t(rs[t]) * (K / 256) + i] >> ((lane >> 2) * 4u)) & 15u]
                            : float(((const device half*)scales)[size_t(rs[t]) * nGrp + gIdx]);
                        acc[t] = fma(sc, ink2_dot_gemv8<QB, K>(codes, rs[t], i, lane, xv0, xv1), acc[t]);
                    }
                }
                #pragma unroll
                for (int t = 0; t < TM; t++) acc[t] = simd_sum(acc[t]);
                if (lane == 0u) {
                    const float hn = norm[0];
                    #pragma unroll
                    for (int t = 0; t < TM; t++) {
                        if (base + uint(t) < total) {
                            const uint ri = rs[t];
                            const float ai = (QB == 4) ? (acc[t] * rowScale[ri]) : acc[t];
                            uint lb, hb; ink2_bound_bits(ai, bound[ri], hn, lb, hb);
                            const float lv = lower[lb];
                            if (tauMode) {
                                bestOrd = max(bestOrd, ink2_float_to_ord(lv));
                                if (trackBest) { const uint oa = ink2_float_to_ord(ai); if (oa != 0u) bestPair = max(bestPair, (ulong(oa) << 32) | ulong(ri)); }
                                hi[LIST ? (base + uint(t)) : ri] = upper[hb];
                            } else { lo[ri] = lv; hi[ri] = upper[hb]; }
                        }
                    }
                }
            }
            // tauMode comes from an input shape, so the whole threadgroup takes this branch.
            if (tauMode) {
                alignas(16) threadgroup uint tgOrd[BM];
                alignas(16) threadgroup ulong tgBest[BM];
                if (lane == 0u) { tgOrd[sg] = bestOrd; tgBest[sg] = bestPair; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u && lane == 0u) {
                    uint mx = tgOrd[0];
                    ulong bp = tgBest[0];
                    for (int s = 1; s < BM; s++) { mx = max(mx, tgOrd[s]); bp = max(bp, tgBest[s]); }
                    device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
                    if (mx > atomic_load_explicit(&tauA[0], memory_order_relaxed)) {
                        atomic_fetch_max_explicit(&tauA[0], mx, memory_order_relaxed);
                    }
                    if (trackBest && bp > reinterpret_cast<const device ulong*>(tauBits + 64)[0]) {
                        device atomic_ulong* bestA = reinterpret_cast<device atomic_ulong*>(tauBits + 64);
                        atomic_max_explicit(&bestA[0], bp, memory_order_relaxed);
                    }
                    // This thread alone reads the entries after the barrier.
                    threadgroup_zero_owned_arrays(tgOrd, tgBest);
                }
            }
            """
    }

    /// Zero-fill-free compaction for `greedyDetailed`: mutates pre-zeroed `counts[COUNT_IDX]`
    /// directly (eliminating 1.61 MB `list`+`count` `fill_gpu` dispatches/round) and vectorizes
    /// Stage-1 `ushort4` reads (4× fewer threadgroups).
    private static let compactFastKernel = nonNAXMetalKernel(
        name: "inkling2_certified_compact_fast",
        inputNames: ["hi", "tau", "inList", "counts", "liveRows"],
        outputNames: ["list"],
        source: """
            const uint totalIn = FROM_LIST ? counts[0] : uint(N);
            const int R = int(hi_shape[0]), lr = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R) : R;
            device atomic_uint* cntA = reinterpret_cast<device atomic_uint*>(counts) + COUNT_IDX;
            if constexpr (!FROM_LIST && HI16) {
                const uint base4 = thread_position_in_grid.x * 4u;
                if (threadgroup_position_in_grid.x * 1024u >= totalIn) return;
                uint keepMask = 0u;
                if (base4 + 3u < totalIn) {
                    for (int r = 0; r < lr; r++) {
                        const uint thr = tau[r];
                        const device ushort* row = reinterpret_cast<const device ushort*>(hi) + size_t(r) * N + base4;
                        ushort4 v;
                        if constexpr (N % 4 == 0) {
                            v = *reinterpret_cast<const device ushort4*>(row);
                        } else if constexpr (N % 2 == 0) {
                            // An even row stride preserves four-byte alignment.
                            const device ushort2* halves = reinterpret_cast<const device ushort2*>(row);
                            v = ushort4(halves[0], halves[1]);
                        } else {
                            v = ushort4(row[0], row[1], row[2], row[3]);
                        }
                        if (uint(v.x) >= thr) keepMask |= 1u;
                        if (uint(v.y) >= thr) keepMask |= 2u;
                        if (uint(v.z) >= thr) keepMask |= 4u;
                        if (uint(v.w) >= thr) keepMask |= 8u;
                        if (keepMask == 15u) break;
                    }
                } else {
                    for (uint j = 0u; j < 4u && base4 + j < totalIn; j++) {
                        for (int r = 0; r < lr; r++) {
                            if (uint(hi[size_t(r) * N + base4 + j]) >= tau[r]) { keepMask |= (1u << j); break; }
                        }
                    }
                }
                const uint vote = popcount(keepMask), total = simd_sum(vote);
                if (total > 0u) {
                    const uint off = simd_prefix_exclusive_sum(vote);
                    uint base = 0u;
                    if (thread_index_in_simdgroup == 0u) base = atomic_fetch_add_explicit(cntA, total, memory_order_relaxed);
                    base = simd_broadcast_first(base) + off;
                    uint w = 0u;
                    for (uint j = 0u; j < 4u; j++) if (keepMask & (1u << j)) list[base + w++] = base4 + j;
                }
                return;
            }
            if (threadgroup_position_in_grid.x * 256u >= totalIn) return;
            const uint idx = thread_position_in_grid.x;
            bool keep = false;
            if (idx < totalIn) {
                for (int r = 0; r < lr; r++) {
                    if constexpr (HI16) {
                        if (uint(hi[size_t(r) * N + idx]) >= tau[r]) { keep = true; break; }
                    } else {
                        if (hi[size_t(r) * N + idx] >= ink2_read_tau(tau[r])) { keep = true; break; }
                    }
                }
            }
            const uint vote = keep ? 1u : 0u, total = simd_sum(vote);
            if (total > 0u) {
                const uint off = simd_prefix_exclusive_sum(vote);
                uint base = 0u;
                if (thread_index_in_simdgroup == 0u) base = atomic_fetch_add_explicit(cntA, total, memory_order_relaxed);
                base = simd_broadcast_first(base);
                if (keep) list[base + off] = FROM_LIST ? inList[idx] : idx;
            }
            """,
        header: certifiedHeader,
        mutableInputs: ["counts"])

    /// Standalone 128-bit `uint4` Stage-1 compaction (`CERT_TAIL_OPT & 1`).
    private static let compactFastU4Kernel = nonNAXMetalKernel(
        name: "inkling2_certified_compact_fast_u4",
        inputNames: ["hi", "tau", "counts", "liveRows"],
        outputNames: ["list"],
        source: compactFastU4Source,
        header: certifiedHeader,
        mutableInputs: ["counts"])

    static var compactFastU4Source: String {
        return """
            const uint tg = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const int R = int(hi_shape[0]), lr = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R) : R;
            device atomic_uint* cntA = reinterpret_cast<device atomic_uint*>(counts) + COUNT_IDX;
            alignas(16) threadgroup uint tgTau[64]; alignas(16) threadgroup uint sgCnt[8]; alignas(16) threadgroup uint tgBase[1];
            if (tid < uint(lr)) tgTau[tid] = tau[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint chunks = (uint(N) + 2047u) / 2048u;
            for (uint chunk = tg; chunk < chunks; chunk += uint(TILEGROUPS)) {
                const uint base8 = (chunk * 256u + tid) * 8u;
                uint keepMask = 0u;
                if (base8 + 7u < uint(N)) {
                    for (int r = 0; r < lr; r++) {
                        const uint thr = tgTau[r];
                        const device ushort* row = hi + size_t(r) * N + base8;
                        ushort4 lo4, hi4v;
                        if constexpr (N % 8 == 0) {
                            const uint4 raw = *reinterpret_cast<const device uint4*>(row);
                            lo4 = as_type<ushort4>(raw.xy); hi4v = as_type<ushort4>(raw.zw);
                        } else if constexpr (N % 4 == 0) {
                            const device ushort4* p4 = reinterpret_cast<const device ushort4*>(row);
                            lo4 = p4[0]; hi4v = p4[1];
                        } else if constexpr (N % 2 == 0) {
                            const device ushort2* p2 = reinterpret_cast<const device ushort2*>(row);
                            lo4 = ushort4(p2[0], p2[1]); hi4v = ushort4(p2[2], p2[3]);
                        } else {
                            lo4 = ushort4(row[0], row[1], row[2], row[3]); hi4v = ushort4(row[4], row[5], row[6], row[7]);
                        }
                        if (uint(lo4.x) >= thr) keepMask |= 1u;
                        if (uint(lo4.y) >= thr) keepMask |= 2u;
                        if (uint(lo4.z) >= thr) keepMask |= 4u;
                        if (uint(lo4.w) >= thr) keepMask |= 8u;
                        if (uint(hi4v.x) >= thr) keepMask |= 16u;
                        if (uint(hi4v.y) >= thr) keepMask |= 32u;
                        if (uint(hi4v.z) >= thr) keepMask |= 64u;
                        if (uint(hi4v.w) >= thr) keepMask |= 128u;
                        if (keepMask == 255u) break;
                    }
                } else if (base8 < uint(N)) {
                    for (uint j = 0u; j < 8u && base8 + j < uint(N); j++) {
                        for (int r = 0; r < lr; r++) {
                            if (uint(hi[size_t(r) * N + base8 + j]) >= tgTau[r]) { keepMask |= (1u << j); break; }
                        }
                    }
                }
                const uint vote = popcount(keepMask), sgSum = simd_sum(vote), sgOff = simd_prefix_exclusive_sum(vote);
                if (lane == 0u) sgCnt[sg] = sgSum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint v = (lane < 8u) ? sgCnt[lane] : 0u;
                    const uint p = simd_prefix_exclusive_sum(v), tot = simd_sum(v);
                    if (lane < 8u) sgCnt[lane] = p;
                    if (lane == 0u) tgBase[0] = (tot > 0u) ? atomic_fetch_add_explicit(cntA, tot, memory_order_relaxed) : 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (keepMask != 0u) {
                    uint outPos = tgBase[0] + sgCnt[sg] + sgOff, m = keepMask;
                    while (m != 0u) { const uint bit = ctz(m); list[outPos++] = base8 + bit; m &= m - 1u; }
                }
                if (chunk + uint(TILEGROUPS) < chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_clear_exit(tid, threads_per_threadgroup.x, tgTau, sgCnt, tgBase);
            """
    }

    /// Appends every row with `hi[r, idx] >= tau[r]` (or `uint(hi16) >= minHb[r]` when `HI16`) for
    /// some live row `r < lr` to `list` (any order). Supports float32/uint32 `tau`, `HI16`, and `HAS_LIVE_ROWS`.
    private static let compactKernel = nonNAXMetalKernel(
        name: "inkling2_certified_compact",
        inputNames: ["hi", "tau", "inList", "inCount", "liveRows"],
        outputNames: ["list", "count"],
        source: """
            const uint totalIn = FROM_LIST ? inCount[0] : uint(N);
            if (threadgroup_position_in_grid.x * 256u >= totalIn) return;
            const uint idx = thread_position_in_grid.x;
            const int R = int(hi_shape[0]), lr = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R) : R;
            bool keep = false;
            if (idx < totalIn) {
                for (int r = 0; r < lr; r++) {
                    if constexpr (HI16) {
                        if (uint(hi[size_t(r) * N + idx]) >= tau[r]) { keep = true; break; }
                    } else {
                        if (hi[size_t(r) * N + idx] >= ink2_read_tau(tau[r])) { keep = true; break; }
                    }
                }
            }
            const uint vote = keep ? 1u : 0u, total = simd_sum(vote);
            if (total > 0u) {
                const uint off = simd_prefix_exclusive_sum(vote);
                uint base = 0u;
                if (thread_index_in_simdgroup == 0u) {
                    base = atomic_fetch_add_explicit(&count[0], total, memory_order_relaxed);
                }
                base = simd_broadcast_first(base);
                if (keep) {
                    atomic_store_explicit(&list[base + off], FROM_LIST ? inList[idx] : idx, memory_order_relaxed);
                }
            }
            """,
        header: certifiedHeader,
        atomicOutputs: true)

    /// Proxy bounds through 8x8 bfloat MMA tiles with LM16 constant LUT (`33 GPR` on M5M & M3U for
    /// Stage 1, 0 B spill across all R via `RB in {1, 2}` + `tgp.y`).
    private static let proxyTileKernel = nonNAXMetalKernel(
        name: "inkling2_certified_proxy_tile",
        inputNames: [
            "codes", "scales", "rowScale", "bound", "x", "norm", "lower", "upper", "list", "count",
            "liveRows", "tauBits",
        ],
        outputNames: ["lo", "hi"],
        source: proxyTileSource,
        header: certifiedHeader,
        mutableInputs: ["tauBits"])

    static var proxyTileSource: String {
        return """
            constexpr int NSG = LIST ? 1 : 4;
            const int R_raw = int(x_shape[0]), R = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R_raw) : R_raw;
            const int mOff = int(threadgroup_position_in_grid.y) * (RB * 8);
            const int mRem = max(0, min(RB * 8, R - mOff));
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (mRem == 0) return;
            const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup), ks = sg % SK, ns = sg / SK;
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u;
            if constexpr (!LIST) {
                const uint tiles = (uint(N) + 7u) / 8u;
                const uint tile = threadgroup_position_in_grid.x * uint(NSG) + uint(ns);
                const int valid = tile < tiles ? int(min(8u, uint(N) - tile * 8u)) : 0;
                alignas(16) threadgroup float tgMax[TAU_MODE ? NSG * RB * 8 : 1];
                alignas(16) threadgroup ulong tgBest[TAU_MODE ? NSG * RB * 8 : 1];
                if (valid > 0) {
                    uint xo[2 * RB];
                    #pragma unroll
                    for (int t = 0; t < RB; t++) {
                        xo[2 * t] = uint(min(mOff + t * 8 + fn, R - 1) * K);
                        xo[2 * t + 1] = uint(min(mOff + t * 8 + fn + 1, R - 1) * K);
                    }
                    const uint row = tile * 8u + uint(min(fm, valid - 1));
                    simdgroup_float8x8 acc[RB];
                    #pragma unroll
                    for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (int grp = 0; grp < K / 64; grp++) {
                        if constexpr (QB == 4) {
                            const uint sw = ((const device uint*)scales)[size_t(row) * (K / 256) + (grp >> 2)];
                            const uint sByte = (sw >> ((grp & 3) * 8)) & 0xFFu;
                            #pragma unroll
                            for (int half_ = 0; half_ < 2; half_++) {
                                const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                                const float sc = INK2_S4_LUT[half_ ? (sByte >> 4) : (sByte & 15u)];
                                simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                                ink2_load_unpack_half<4, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                                #pragma unroll
                                for (int t = 0; t < RB; t++) {
                                    simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                    ink2_mma_b4(pt, A0, A1, A2, A3,
                                        *((const device uint4*)(x + xo[2 * t] + kx)),
                                        *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                                    acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                                    acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                                }
                            }
                        } else {
                            const float sc = float(((const device half*)scales)[size_t(row) * (K / 64) + grp]);
                            simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                            #pragma unroll
                            for (int half_ = 0; half_ < 2; half_++) {
                                const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                                simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                                ink2_load_unpack_half<QB, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                                if constexpr (RB == 1) {
                                    ink2_mma_b4(part0, A0, A1, A2, A3,
                                        *((const device uint4*)(x + xo[0] + kx)),
                                        *((const device uint4*)(x + xo[1] + kx)), sh);
                                } else {
                                    #pragma unroll
                                    for (int t = 0; t < RB; t++) {
                                        simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                        ink2_mma_b4(pt, A0, A1, A2, A3,
                                            *((const device uint4*)(x + xo[2 * t] + kx)),
                                            *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                                        acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                                        acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                                    }
                                }
                            }
                            if constexpr (RB == 1) {
                                acc[0].thread_elements()[0] = fma(sc, part0.thread_elements()[0], acc[0].thread_elements()[0]);
                                acc[0].thread_elements()[1] = fma(sc, part0.thread_elements()[1], acc[0].thread_elements()[1]);
                            }
                        }
                    }
                    const float bnd = (fm < valid) ? bound[row] : 0.0f;
                    const float rsc = (QB == 4 && fm < valid) ? rowScale[row] : 1.0f;
                    #pragma unroll
                    for (int t = 0; t < RB; t++) {
                        const int lc0 = t * 8 + fn, lc1 = lc0 + 1, c0 = mOff + lc0, c1 = mOff + lc1;
                        float l0 = -INFINITY, l1 = -INFINITY;
                        uint oa0 = 0u, oa1 = 0u, br0 = row, br1 = row;
                        if (fm < valid && c0 < R) {
                            const float a0 = (QB == 4) ? (acc[t].thread_elements()[0] * rsc) : acc[t].thread_elements()[0];
                            uint lb, hb; ink2_bound_bits(a0, bnd, norm[c0], lb, hb);
                            l0 = lower[lb];
                            if constexpr (!TAU_MODE) lo[size_t(c0) * N + row] = l0;
                            hi[size_t(c0) * N + row] = upper[hb];
                            if constexpr (TAU_MODE) oa0 = ink2_float_to_ord(a0);
                        }
                        if (fm < valid && c1 < R) {
                            const float a1 = (QB == 4) ? (acc[t].thread_elements()[1] * rsc) : acc[t].thread_elements()[1];
                            uint lb, hb; ink2_bound_bits(a1, bnd, norm[c1], lb, hb);
                            l1 = lower[lb];
                            if constexpr (!TAU_MODE) lo[size_t(c1) * N + row] = l1;
                            hi[size_t(c1) * N + row] = upper[hb];
                            if constexpr (TAU_MODE) oa1 = ink2_float_to_ord(a1);
                        }
                        if constexpr (TAU_MODE) {
                            l0 = max(l0, simd_shuffle_xor(l0, 2)); l0 = max(l0, simd_shuffle_xor(l0, 4)); l0 = max(l0, simd_shuffle_xor(l0, 16));
                            l1 = max(l1, simd_shuffle_xor(l1, 2)); l1 = max(l1, simd_shuffle_xor(l1, 4)); l1 = max(l1, simd_shuffle_xor(l1, 16));
                            ink2_reduce_best8(oa0, br0);
                            ink2_reduce_best8(oa1, br1);
                            if (fm == 0) {
                                tgMax[ns * (RB * 8) + lc0] = l0;
                                tgMax[ns * (RB * 8) + lc1] = l1;
                                tgBest[ns * (RB * 8) + lc0] = (oa0 != 0u) ? ((ulong(oa0) << 32) | ulong(br0)) : 0ull;
                                tgBest[ns * (RB * 8) + lc1] = (oa1 != 0u) ? ((ulong(oa1) << 32) | ulong(br1)) : 0ull;
                            }
                        }
                    }
                } else if constexpr (TAU_MODE) {
                    if (fm == 0) {
                        #pragma unroll
                        for (int t = 0; t < RB; t++) {
                            tgMax[ns * (RB * 8) + t * 8 + fn] = -INFINITY;
                            tgMax[ns * (RB * 8) + t * 8 + fn + 1] = -INFINITY;
                            tgBest[ns * (RB * 8) + t * 8 + fn] = 0ull;
                            tgBest[ns * (RB * 8) + t * 8 + fn + 1] = 0ull;
                        }
                    }
                }
                if constexpr (TAU_MODE) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
                    const bool trackBest = tauBits_shape[0] >= 192;
                    device atomic_ulong* bestA = reinterpret_cast<device atomic_ulong*>(tauBits + 64);
                    const device ulong* bestCur = reinterpret_cast<const device ulong*>(tauBits + 64);
                    for (int lc = int(tid); lc < mRem; lc += int(threads_per_threadgroup.x)) {
                        const int c = mOff + lc;
                        const float mx = max(
                            max(tgMax[lc], tgMax[RB * 8 + lc]),
                            max(tgMax[2 * RB * 8 + lc], tgMax[3 * RB * 8 + lc]));
                        const uint ord = ink2_float_to_ord(mx);
                        if (ord > atomic_load_explicit(&tauA[c], memory_order_relaxed)) {
                            atomic_fetch_max_explicit(&tauA[c], ord, memory_order_relaxed);
                        }
                        if (trackBest) {
                            const ulong bp = max(
                                max(tgBest[lc], tgBest[RB * 8 + lc]),
                                max(tgBest[2 * RB * 8 + lc], tgBest[3 * RB * 8 + lc]));
                            if (bp > bestCur[c]) {
                                atomic_max_explicit(&bestA[c], bp, memory_order_relaxed);
                            }
                        }
                    }
                    // Same thread-to-column mapping as the loop above: each thread zeroes
                    // the columns it read, and the unread ones past mRem.
                    for (int lc = int(tid); lc < RB * 8; lc += int(threads_per_threadgroup.x)) {
                        #pragma unroll
                        for (int s = 0; s < NSG; s++) {
                            threadgroup_zero_owned(tgMax, uint(s * RB * 8 + lc));
                            threadgroup_zero_owned(tgBest, uint(s * RB * 8 + lc));
                        }
                    }
                }
                return;
            }
            const uint total = count[0], tiles = (total + 7u) / 8u;
            // The whole threadgroup returns here, before it uses buf or tgTau.
            if (threadgroup_position_in_grid.x >= tiles) return;
            alignas(16) threadgroup float buf[SK * RB * 64];
            threadgroup float* mine = buf + ks * RB * 64;
            alignas(16) threadgroup atomic_uint tgTau[TAU_MODE ? RB * 8 : 1];
            if constexpr (TAU_MODE) {
                for (int lc = int(tid); lc < mRem; lc += int(threads_per_threadgroup.x)) {
                    atomic_store_explicit(&tgTau[lc], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            uint xo[2 * RB];
            #pragma unroll
            for (int t = 0; t < RB; t++) {
                xo[2 * t] = uint(min(mOff + t * 8 + fn, R - 1) * K);
                xo[2 * t + 1] = uint(min(mOff + t * 8 + fn + 1, R - 1) * K);
            }
            for (uint tile = threadgroup_position_in_grid.x; tile < tiles; tile += uint(TILEGROUPS)) {
                const int valid = int(min(8u, total - tile * 8u));
                const uint at_row = tile * 8u + uint(min(fm, valid - 1));
                const uint row = list[at_row];
                simdgroup_float8x8 acc[RB];
                #pragma unroll
                for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int grp = ks; grp < K / 64; grp += SK) {
                    if constexpr (QB == 4) {
                        const uint sw = ((const device uint*)scales)[size_t(row) * (K / 256) + (grp >> 2)];
                        const uint sByte = (sw >> ((grp & 3) * 8)) & 0xFFu;
                        #pragma unroll
                        for (int half_ = 0; half_ < 2; half_++) {
                            const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                            const float sc = INK2_S4_LUT[half_ ? (sByte >> 4) : (sByte & 15u)];
                            simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                            ink2_load_unpack_half<4, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                            #pragma unroll
                            for (int t = 0; t < RB; t++) {
                                simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                ink2_mma_b4(pt, A0, A1, A2, A3,
                                    *((const device uint4*)(x + xo[2 * t] + kx)),
                                    *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                                acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                                acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                            }
                        }
                    } else {
                        const float sc = float(((const device half*)scales)[size_t(row) * (K / 64) + grp]);
                        simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        #pragma unroll
                        for (int half_ = 0; half_ < 2; half_++) {
                            const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                            simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                            ink2_load_unpack_half<QB, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                            if constexpr (RB == 1) {
                                ink2_mma_b4(part0, A0, A1, A2, A3,
                                    *((const device uint4*)(x + xo[0] + kx)),
                                    *((const device uint4*)(x + xo[1] + kx)), sh);
                            } else {
                                #pragma unroll
                                for (int t = 0; t < RB; t++) {
                                    simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                    ink2_mma_b4(pt, A0, A1, A2, A3,
                                        *((const device uint4*)(x + xo[2 * t] + kx)),
                                        *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                                    acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                                    acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                                }
                            }
                        }
                        if constexpr (RB == 1) {
                            acc[0].thread_elements()[0] = fma(sc, part0.thread_elements()[0], acc[0].thread_elements()[0]);
                            acc[0].thread_elements()[1] = fma(sc, part0.thread_elements()[1], acc[0].thread_elements()[1]);
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < RB; t++) simdgroup_store(acc[t], mine + t * 64, 8);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int cols = RB * 8;
                for (int e = int(tid); e < cols * 8; e += int(threads_per_threadgroup.x)) {
                    const int nl = e % 8, lc = e / 8, c = mOff + lc;
                    float lv = -INFINITY;
                    if (c < R && nl < valid) {
                        const int at = ((lc / 8) * 8 + nl) * 8 + (lc % 8);
                        float a = buf[at];
                        #pragma unroll
                        for (int s = 1; s < SK; s++) a += buf[s * RB * 64 + at];
                        const uint pos = tile * 8u + uint(nl), orow = list[pos];
                        if constexpr (QB == 4) a *= rowScale[orow];
                        uint lb, hb; ink2_bound_bits(a, bound[orow], norm[c], lb, hb);
                        lv = lower[lb];
                        if constexpr (!TAU_MODE) lo[size_t(c) * N + orow] = lv;
                        hi[size_t(c) * N + (TAU_MODE ? pos : orow)] = upper[hb];
                    }
                    if constexpr (TAU_MODE) {
                        lv = max(lv, simd_shuffle_xor(lv, 1)); lv = max(lv, simd_shuffle_xor(lv, 2)); lv = max(lv, simd_shuffle_xor(lv, 4));
                        if (nl == 0 && lc < mRem) {
                            atomic_fetch_max_explicit(&tgTau[lc], ink2_float_to_ord(lv), memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // The tile loop runs at least once and ends with a barrier after its last
            // buf use.
            threadgroup_zero_exit(tid, threads_per_threadgroup.x, buf);
            if constexpr (TAU_MODE) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
                for (int lc = int(tid); lc < mRem; lc += int(threads_per_threadgroup.x)) {
                    const uint ord = atomic_load_explicit(&tgTau[lc], memory_order_relaxed);
                    // Only entries below mRem are written, each read only here.
                    threadgroup_zero_owned(reinterpret_cast<threadgroup uint*>(tgTau), uint(lc));
                    if (ord > atomic_load_explicit(&tauA[mOff + lc], memory_order_relaxed)) {
                        atomic_fetch_max_explicit(&tauA[mOff + lc], ord, memory_order_relaxed);
                    }
                }
            }
            """
    }

    /// Exact `τ` tightening (1 TG/row): evaluates `softcap(rowProduct(h[r], w[j*]))` bit-equally,
    /// computes exact `minHbOut[r]` threshold on `upper` for `ushort` Stage-1 `compactFastKernel`,
    /// and initializes `countsOut[2] = {0, 0}` on GPU (eliminating 4 `fill_gpu` dispatches/round).
    private static let exactTauKernel = nonNAXMetalKernel(
        name: "inkling2_certified_exact_tau",
        inputNames: ["x", "w", "norm", "table", "upper", "tauBits", "dep", "liveRows"],
        outputNames: ["tauOut", "minHbOut", "countsOut"],
        source: exactTauSource,
        header: certifiedHeader)

    static var exactTauSource: String {
        return """
            const uint r = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const int R = int(x_shape[0]), ks = int(simdgroup_index_in_threadgroup);
            if (r == 0u) {
                if (tid < 2u) countsOut[tid] = 0u;
                for (uint c = tid; c < 64u; c += threads_per_threadgroup.x) if (c >= uint(R)) { tauOut[c] = 0u; minHbOut[c] = 0x10000u; }
            }
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if constexpr (HAS_LIVE_ROWS) { if (int(r) >= max(liveRows[0], 1)) { if (tid == 0u) { tauOut[r] = 0u; minHbOut[r] = 0x10000u; } return; } }
            uint baseOrd = tauBits[r] | ink2_dep_zero(dep[0]);
            const uint jstar = tauBits[64u + 2u * r], ordA = tauBits[64u + 2u * r + 1u];
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (!isfinite(norm[r]) || ordA == 0u || jstar >= uint(N)) {
                if (tid == 0u) {
                    tauOut[r] = baseOrd;
                    const float tau = ink2_read_tau(baseOrd);
                    uint lo_o = 0x007Fu, hi_o = 0xFF81u;
                    while (lo_o < hi_o) { const uint mid = (lo_o + hi_o) >> 1; if (upper[ink2_ord_to_bf16(mid)] >= tau) hi_o = mid; else lo_o = mid + 1u; }
                    minHbOut[r] = lo_o;
                }
                return;
            }
            alignas(16) threadgroup float buf[SK * 64]; threadgroup float* mine = buf + ks * 64;
            const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint sh = uint(fm & 1) * 16u;
            const device T* wrow = w + size_t(jstar) * K; const device T* xrow = x + size_t(r) * K;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int s = ks; s < K / 32; s += SK) {
                const uint4 aw = *((const device uint4*)(wrow + s * 32 + (fn / 2) * 8));
                simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                A0.thread_elements()[0] = as_type<T>(ushort(aw.x)); A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                A1.thread_elements()[0] = as_type<T>(ushort(aw.y)); A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                A2.thread_elements()[0] = as_type<T>(ushort(aw.z)); A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                A3.thread_elements()[0] = as_type<T>(ushort(aw.w)); A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                const uint4 u = *((const device uint4*)(xrow + s * 32 + (fm / 2) * 8));
                ink2_mma_b4(acc, A0, A1, A2, A3, u, u, sh);
            }
            simdgroup_store(acc, mine, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float v = buf[0];
                #pragma unroll
                for (int s = 1; s < SK; s++) v += buf[s * 64];
                const float f = table[as_type<ushort>(static_cast<T>(v))];
                if (!isnan(f)) baseOrd = max(baseOrd, ink2_float_to_ord(f));
                tauOut[r] = baseOrd;
                const float tau = ink2_read_tau(baseOrd);
                uint lo_o = 0x007Fu, hi_o = 0xFF81u;
                while (lo_o < hi_o) { const uint mid = (lo_o + hi_o) >> 1; if (upper[ink2_ord_to_bf16(mid)] >= tau) hi_o = mid; else lo_o = mid + 1u; }
                minHbOut[r] = lo_o;
            }
            threadgroup_clear_exit(tid, threads_per_threadgroup.x, buf);
            """
    }

    /// Exact logits of the listed rows: `rowProduct`'s bfloat MMA tile with rows read through the
    /// list (`ink2_mma_tile` with `OPT = bfloat`), split-K partials added in index order, rounded
    /// to T. Writes `[c, row]`.
    private static let exactKernel = nonNAXMetalKernel(
        name: "inkling2_certified_exact",
        inputNames: ["x", "w", "list", "count", "liveRows"],
        outputNames: ["out"],
        source: exactSource,
        header: Inkling2Scratch.metalSource + "#include <metal_simdgroup_matrix>\n")

    static var exactSource: String {
        return """
            const int R_raw = int(x_shape[0]), R = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R_raw) : R_raw;
            const uint lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup);
            const int ks = sg % SK;
            alignas(16) threadgroup float buf[SK * RB * 64];
            threadgroup float* mine = buf + ks * RB * 64;
            const uint total = count[COUNT_IDX];
            const uint tiles = (total + 7u) / 8u;
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint sh = uint(fm & 1) * 16u;
            uint xo[2 * RB];
            #pragma unroll
            for (int t = 0; t < RB; t++) {
                xo[2 * t] = uint(min(t * 8 + fn, R - 1) * K);
                xo[2 * t + 1] = uint(min(t * 8 + fn + 1, R - 1) * K);
            }
            for (uint tile = threadgroup_position_in_grid.x; tile < tiles; tile += TILEGROUPS) {
                const int valid = int(min(8u, total - tile * 8u));
                simdgroup_float8x8 acc[RB];
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                const int wr = min(fm, valid - 1);
                const device T* wrow = w + size_t(list[tile * 8u + uint(wr)]) * K;
                for (int s = ks; s < K / 32; s += SK) {
                    const uint4 aw = *((const device uint4*)(wrow + s * 32 + (fn / 2) * 8));
                    simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                    A0.thread_elements()[0] = as_type<T>(ushort(aw.x));
                    A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                    A1.thread_elements()[0] = as_type<T>(ushort(aw.y));
                    A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                    A2.thread_elements()[0] = as_type<T>(ushort(aw.z));
                    A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                    A3.thread_elements()[0] = as_type<T>(ushort(aw.w));
                    A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                    const int kx = s * 32 + (fm / 2) * 8;
                    #pragma unroll
                    for (int t = 0; t < RB; t++) {
                        const uint4 u = *((const device uint4*)(x + xo[2 * t] + kx));
                        const uint4 v = *((const device uint4*)(x + xo[2 * t + 1] + kx));
                        simdgroup_matrix<T, 8, 8> B0, B1, B2, B3;
                        B0.thread_elements()[0] = as_type<T>(ushort(u.x >> sh));
                        B0.thread_elements()[1] = as_type<T>(ushort(v.x >> sh));
                        B1.thread_elements()[0] = as_type<T>(ushort(u.y >> sh));
                        B1.thread_elements()[1] = as_type<T>(ushort(v.y >> sh));
                        B2.thread_elements()[0] = as_type<T>(ushort(u.z >> sh));
                        B2.thread_elements()[1] = as_type<T>(ushort(v.z >> sh));
                        B3.thread_elements()[0] = as_type<T>(ushort(u.w >> sh));
                        B3.thread_elements()[1] = as_type<T>(ushort(v.w >> sh));
                        simdgroup_multiply_accumulate(acc[t], A0, B0, acc[t]);
                        simdgroup_multiply_accumulate(acc[t], A1, B1, acc[t]);
                        simdgroup_multiply_accumulate(acc[t], A2, B2, acc[t]);
                        simdgroup_multiply_accumulate(acc[t], A3, B3, acc[t]);
                    }
                }
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    simdgroup_store(acc[t], mine + t * 64, 8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int cols = RB * 8;
                for (int e = int(thread_index_in_threadgroup); e < cols * 8;
                     e += int(threads_per_threadgroup.x)) {
                    const int nl = e % 8;
                    const int c = (e / 8) % cols;
                    if (c >= R || nl >= valid) {
                        continue;
                    }
                    const int at = ((c / 8) * 8 + nl) * 8 + (c % 8);
                    float value = buf[at];
                    for (int s = 1; s < SK; s++) {
                        value += buf[s * RB * 64 + at];
                    }
                    out[size_t(c) * N + list[tile * 8u + uint(nl)]] = static_cast<T>(value);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // Every tile pass ends with a barrier after its last buf use; with no pass,
            // nothing wrote buf.
            threadgroup_zero_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, buf);
            """
    }

    /// Single-pass LM16 int4/int8 DSpark base unembed (`V = 1...4`, coalesced `TM = 4, BM = 4` FP16 LUT, 0 B spill).
    private static let dsparkBaseGemvKernel = nonNAXMetalKernel(
        name: "inkling2_dspark_base_gemv",
        inputNames: ["codes", "scales", "rowScale", "x", "list"], outputNames: ["out"],
        source: """
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, base = (threadgroup_position_in_grid.x * uint(BM) + sg) * uint(TM);
            if (base >= uint(N)) return;
            float acc[TM][R_CONST];
            #pragma unroll
            for (int t = 0; t < TM; t++) for (int r = 0; r < R_CONST; r++) acc[t][r] = 0.0f;
            if constexpr (QB == 4 && !LISTED) {
                ink2_lm16_kloop<R_CONST, TM, K, N>((const device uint*)codes, (const device uint*)scales, x, base, lane, acc);
                #pragma unroll
                for (int t = 0; t < TM; t++) for (int r = 0; r < R_CONST; r++) acc[t][r] = simd_sum(acc[t][r]);
                if (lane == 0u) for (int t = 0; t < TM; t++) if (base + uint(t) < uint(N)) {
                    const uint ri = base + uint(t); const float rsc = rowScale[ri];
                    for (int r = 0; r < R_CONST; r++) out[size_t(r) * N + ri] = static_cast<bfloat16_t>(acc[t][r] * rsc);
                }
            } else {
                uint rs[TM]; for (int t = 0; t < TM; t++) { const uint a = min(base + uint(t), uint(N - 1)); rs[t] = LISTED ? list[a] : a; }
                const device uint4* x4 = (const device uint4*)x;
                for (int i = 0; i < K / 256; i++) {
                    const int k0 = i * 256 + int(lane) * 8, gIdx = (QB == 4) ? (k0 / 32) : (k0 / 64), nGrp = (QB == 4) ? (K / 32) : (K / 64);
                    float sc[TM];
                    for (int t = 0; t < TM; t++) {
                        sc[t] = (QB == 4)
                            ? INK2_S4_LUT[(((const device uint*)scales)[size_t(rs[t]) * (K / 256) + i] >> ((lane >> 2) * 4u)) & 15u]
                            : float(((const device half*)scales)[size_t(rs[t]) * nGrp + gIdx]);
                    }
                    for (int r = 0; r < R_CONST; r++) {
                        float4 xv0, xv1; ink2_u4_bf16(x4[size_t(r) * (K / 8) + i * 32 + int(lane)], xv0, xv1);
                        for (int t = 0; t < TM; t++) acc[t][r] = fma(sc[t], ink2_dot_gemv8<QB, K>(codes, rs[t], i, lane, xv0, xv1), acc[t][r]);
                    }
                }
                for (int t = 0; t < TM; t++) for (int r = 0; r < R_CONST; r++) acc[t][r] = simd_sum(acc[t][r]);
                if (lane == 0u) for (int t = 0; t < TM; t++) if (base + uint(t) < uint(N)) {
                    const float rsc = (QB == 4) ? rowScale[rs[t]] : 1.0f;
                    for (int r = 0; r < R_CONST; r++) out[size_t(r) * N + base + uint(t)] = static_cast<bfloat16_t>(acc[t][r] * rsc);
                }
            }
            """, header: certifiedHeader)

    /// Load-time GPU packer for shortlist-only 3-bit Gaussian Lloyd-Max (`LM8-g32-s4`, `3.125 bpw`,
    /// `58.2 MB` for 64,370 rows, 4-row coalesced 96-uint/chunk layout, 51 GPR / 0 B spill on g17s).
    private static let packShortlistQ3Kernel = nonNAXMetalKernel(
        name: "inkling2_dspark_pack_shortlist_q3",
        inputNames: ["w", "list"],
        outputNames: ["codes3", "scales3", "rowScale3"],
        source: """
            constexpr uint NG = uint(K / 32), NI = uint(K / 256);
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint blk = threadgroup_position_in_grid.x * 4u + sg, base = blk * 4u;
            if (base >= uint(N)) return;
            alignas(16) threadgroup float tgGs[4][4 * (K / 32)];
            threadgroup float* gsAll = tgGs[sg];
            uint rows4[4];
            float rsc4[4];
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                const bool valid = (base + uint(t) < uint(N));
                const uint ri = valid ? list[base + uint(t)] : 0u;
                rows4[t] = ri;
                float maxS = 0.0f;
                if (valid) {
                    const device bfloat* wr = w + size_t(ri) * uint(K);
                    for (uint g = 0u; g < NG; g++) {
                        const float v = float(wr[g * 32u + lane]), av = fabs(v);
                        const float amax = simd_max(av), ss = simd_sum(v * v);
                        float bestS = 0.0f, bestE = INFINITY;
                        if (amax > 0.0f && isfinite(amax)) {
                            for (int initIdx = 0; initIdx < 2; initIdx++) {
                                float s = (initIdx == 0) ? amax : (sqrt(ss * (1.0f / 32.0f)) * 2.1520f);
                                if (!(s > 0.0f) || !isfinite(s)) continue;
                                for (int it = 0; it < 2; it++) {
                                    const float lv = float(INK2_LM8_F16[ink2_lm8_idx(av / s)]);
                                    const float num = simd_sum(av * lv), den = simd_sum(lv * lv);
                                    if (den > 0.0f && num > 0.0f) { const float ns = num / den; if (isfinite(ns)) s = ns; }
                                }
                                const float df = av - float(INK2_LM8_F16[ink2_lm8_idx(av / s)]) * s;
                                const float e = simd_sum(df * df);
                                if (e < bestE) { bestE = e; bestS = s; }
                            }
                        }
                        if (lane == 0u) gsAll[uint(t) * NG + g] = bestS;
                        maxS = max(maxS, bestS);
                    }
                } else {
                    for (uint g = lane; g < NG; g += 32u) gsAll[uint(t) * NG + g] = 0.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float rsc = (maxS > 0.0f && isfinite(maxS)) ? maxS : 0.0f;
                if (rsc > 0.0f) {
                    const float invMax = 1.0f / maxS;
                    float numR = 0.0f, denR = 0.0f;
                    for (uint g = lane; g < NG; g += 32u) {
                        const float gval = gsAll[uint(t) * NG + g];
                        const float lv = INK2_S4_LUT[ink2_s4_idx(gval * invMax)];
                        numR = fma(gval, lv, numR); denR = fma(lv, lv, denR);
                    }
                    numR = simd_sum(numR); denR = simd_sum(denR);
                    if (denR > 0.0f && numR > 0.0f) { const float opt = numR / denR; if (opt > 0.0f && isfinite(opt)) rsc = opt; }
                }
                rsc4[t] = rsc;
            }
            if (lane == 0u) ((device float4*)rowScale3)[blk] = float4(rsc4[0], rsc4[1], rsc4[2], rsc4[3]);
            device uint* cBlk = codes3 + size_t(blk) * (NI * 96u) + lane;
            device uint4* sBlk = (device uint4*)scales3 + size_t(blk) * NI;
            const uint gShift = (lane >> 2) * 4u;
            for (uint i = 0u; i < NI; i++) {
                uint c24[4] = {0u, 0u, 0u, 0u}, sw[4] = {0u, 0u, 0u, 0u};
                const uint g = i * 8u + (lane >> 2);
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    const float rsc = rsc4[t];
                    const uint qi = (rsc > 0.0f && base + uint(t) < uint(N)) ? ink2_s4_idx(gsAll[uint(t) * NG + g] / rsc) : 0u;
                    sw[t] = simd_or(((lane & 3u) == 0u) ? (qi << gShift) : 0u);
                    const float sc = INK2_S4_LUT[qi] * rsc;
                    if (sc > 0.0f && base + uint(t) < uint(N)) {
                        const float inv = 1.0f / sc;
                        const uint4 u = ((const device uint4*)(w + size_t(rows4[t]) * uint(K)))[i * 32u + lane];
                        float4 v0, v1; ink2_u4_bf16(u, v0, v1);
                        const float vs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                        uint word = 0u;
                        #pragma unroll
                        for (uint b = 0u; b < 8u; b++) {
                            const float val = vs[b];
                            word |= (ink2_lm8_idx(fabs(val) * inv) | (val < 0.0f ? 4u : 0u)) << (3u * b);
                        }
                        c24[t] = word;
                    }
                }
                device uint* cd = cBlk + i * 96u;
                cd[0]  = c24[0] | ((c24[3] & 0xFFu) << 24);
                cd[32] = c24[1] | (((c24[3] >> 8) & 0xFFu) << 24);
                cd[64] = c24[2] | (((c24[3] >> 16) & 0xFFu) << 24);
                if (lane == 0u) sBlk[i] = uint4(sw[0], sw[1], sw[2], sw[3]);
            }
            // Tail simdgroups can exit before touching their slice. Each active
            // simdgroup owns exactly one row of tgGs and clears it independently:
            // 4 * NG floats, NG 16-byte stores.
            simdgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup_zero_span(reinterpret_cast<threadgroup uint4*>(tgGs[sg]), NG, lane, 32u);
            """, header: certifiedHeader)

    /// Data-independent Gaussian antipodal 4D-VQ FP16 codebook (`M = 256` pairs -> `512` signed entries).
    private static let dsparkVQ256B64 =
        "wzTdtac5HTU5MY8sFr11tu0xeLtkrb0+v77evT04czeuOVI9KUB0uAy9qTJavK6zQb9Nt7a/0bkmM/vAwTyBtgW1rR63vb29vK/juQU0xb9sQb20jzwkNim0frRjMFE2+TsxQKC1e7y7rU85R8GGOQQ6ezhDNOm4qTlUJY4/hr0tvKw72D2Wn4Evkjh9NhCxEzc9NNQ/L7e+vu85xD0gumw8zL6cujY2kD2aOGm5CDXgOdMu3Lhjs0FAVjsqPCewDqbjvzUxVsDNPPusckANMucsoLwjv5WwA7fruMuyeriJup26EUASO/M1/714uZi9/6lUPMO1OjkIvRqxEDIou5G83zc/OGo0G77XPr4x1T2Kut45bEEFtu0zs7hiOAE8I76MPDC4FihJul0/6j8hurA0dD+3OQSicsDuMTi6Ez1dPN4xBrpEvVYgwj5CPUm537V4u34z6KifuGC5ET7eP5iwU7L5PEC5SjqnPg3AoDjzPGe4rLzkutm9fr4JPiA9OLmwPAI250C0PkC/YL4EtKM96jkaPSg/k8Brue+xDDrTufU5PbzbPLe4wz36PyM8dj19vPs5JjzMt9E9LDyqNoE5ZD30PE81nDnvs+y+9b0cvN26+jNoMh8xk71lPtmmyL9kPnIsp7bjPCI5rTwQMXCqqrAGuNq47bj6tWU4FbmIPaE1/DmWwCEy273kPq49zDrYPKK1ezhlverAyztgsp+4ibAJvGq5szWkviVBRjcINpk9eilzuDw/8rF/tGy80zblM7U6OL6mLsS5O7SxvEnBZ7sQOoYyaLn0PV67Hzi5PjI+57d0OaE6rzxZt/q8djx6ufQ7jre5uQS2FkDRvOElFEF9uHu5AziqrKM1zj8FtKI+IbiQsCqxKDY4QYQ9XbiZvHy3Rr+KPYw1BDl+uCE6HD6zuAq1Ir9ssMg9Kj7FPQW63zEruyC7B7MaKHKxGjsavYIxIzpMPA209zzrQNE407YlNpa6sjfYPnO99bh9JH03DLmPPLKvlcAivl+3IL5otzi/SjjLvlE5Ea9AQNa4uzLbPhW15b0Zso21gbOkPLA0BrpQwaa88aV6u/88GruSPFE1fa9LvpO+d7z3up+7hj4BwKU6OcBdv3+0AT4APj+9KLjCtxU9eToovA+6E7z3tqqwGT1At86/Or2Uvh08bDYDt/U+jraPP+s8tr45OY25KD+it686Bz1nQD475LqVutu7LLyavFBAPbJANLU8v8AYqVo7wj6staCyeCtnPMiyx7t5NKIxWTtbu9u1l720PR+x5L+XtiQ7Yb0Zuj6zr7Pgt2066DSmvPw6DL+ZP8gvyLwGta21KjwOuffAzzD2Oew9z0AquIe7qDTIvKw/IT1bvdo8PjtTtB03BDotwZ88uawcOYg7wbhJNCAyMDj/PTO84TYDP0o7my3dMwg+DbpVPva+WzeNqi+tgzvHuR89w7MIPY44B7S9PSQvJS17vQY5HTwyPy06TrV6vm+08DQzOr8/wzAqvcs/BL9NP7ewY7FnPls3brVTu2k7GkAqumq7Eaw2u/S4+UBlImM5jTB2ORis0bxYvEM9payIseu4y7xDO0m/Nji5tam5k7Hgud66yraYsitByTEMPKo2kr7etBk2arpLunM9Y8BVu0xA6rtLPqc7QLlprqI9Fbq1ND+y8j7dMPa6cLy/P7e+CD6IOgy+7zryvxI7Qj4MwCW7FEDAM824iTpSu1W+5LtOOWU3wj0PtPc6nrMutIw9+zWUvv84G8GVOZo8pjwQMJOpMLosMGIr/7rwvJS8RjIcLXYxCMEkvQcuqrhPvu++AbVWuiO7mr3SOXU27bkuung4vjgawcK/Vz/rvJisNDlitqG1uzY9vKHAWrTQvMu+jjZZQMM0Q700vWW1YTkqLWU5QEGzvuY3bTcjP1k5b0Fxuv23zzoxO9A+b7oDPge83rFrPT42FzvfOoo8Q7lRNkivNbhoPp2+brsRvDc9sDauusm7XjSjtga/1zv0P/qz9bc1veMvKUBFMly6iTkPuvQ7LbuDtMSwAa+DKxQ9UTA3M1C9fj6iPE46ADFfQaI9KLy4Plg1FjgLv9exYrgFuJc1uz97OKq62D+FvOG3tj2NP9M9r7RbvOG5wrQQurilKr9ROEm8Or5GvIqqwb0Ktpa4nzfaPsg5WbwCui48Fz8huD4/6rgfQWU6GTM8PFo46zg+txe66rkJwJO6ZDwIwUws/yOqK0M0uDjHvrwsZLNCP6Yw6bxutqw4FTMrNfM9ezXHtN23gzXErgYvgi6evA01k70svFg4/jRpNzI9GkDSMJq84z8mPIqyfjO5tia/UT1Mu7o7fL1GPBY9yz4GNtA487wBvKO8h74etZSzasCcOhy8cL5kNJA8QDqttpc/GrTVOce0vjOnudM6ybSTOcW7hbcfuqe0ni72OmU8WbyEOqXAL77AtmW8EbjzPJk817iWvgI/P7hJOBo8DjfPOpE7MTgpJ2c6PbDutOe6Ajv2QF01TbN+PLitfruVPHA1UTXMQbMljEDzP+EyGi5iN+o9rDZKO0c6Y7wYNGy1VzaktCI9UMHdpeG00jPxtqS01L8GszxAVKDqvO60W7OCLAg8VL0rO7e6ZrwRtCdA6zUbQJKxUjSpPLfACLzuu6E5K6mAPBq5nrYrOvY+drsxuty8Yb7JPr2yJjdAwPi4fTFmuh6y5To4uw+6SDwtvEi2bkEROri1b7jNuGY7xq4="

    private static let dsparkVQHeader: String = {
        let raw = Data(base64Encoded: dsparkVQ256B64)!
        let entries = raw.withUnsafeBytes { buf -> String in
            let p = buf.bindMemory(to: UInt64.self)
            var items: [String] = []
            items.reserveCapacity(p.count * 2)
            for i in 0 ..< p.count { items.append(String(format: "0x%016llxull", p[i])) }
            for i in 0 ..< p.count {
                items.append(String(format: "0x%016llxull", p[i] ^ 0x8000_8000_8000_8000))
            }
            return items.joined(separator: ",")
        }
        return Inkling2Scratch.metalSource + """
            static inline __attribute__((always_inline)) float dsvq_rsgn(uint k) {
                return (((k * 2654435761u) ^ (k >> 3u)) & 1u) ? -1.0f : 1.0f;
            }
            static inline __attribute__((always_inline)) float4 dsvq_rsgn4(uint k) {
                return float4(dsvq_rsgn(k), dsvq_rsgn(k + 1u), dsvq_rsgn(k + 2u), dsvq_rsgn(k + 3u));
            }
            static inline __attribute__((always_inline)) void dsvq_u4_bf16(uint4 u, thread float4& a, thread float4& b) {
                a = float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xFFFF0000u),
                           as_type<float>(u.y << 16), as_type<float>(u.y & 0xFFFF0000u));
                b = float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xFFFF0000u),
                           as_type<float>(u.w << 16), as_type<float>(u.w & 0xFFFF0000u));
            }
            static inline __attribute__((always_inline)) void dsvq_fwht256(thread float (&v)[8], uint lane) {
            #define DSVQ_BF(a,b) { float t=(a); (a)=t+(b); (b)=t-(b); }
                DSVQ_BF(v[0],v[1]); DSVQ_BF(v[2],v[3]); DSVQ_BF(v[4],v[5]); DSVQ_BF(v[6],v[7]);
                DSVQ_BF(v[0],v[2]); DSVQ_BF(v[1],v[3]); DSVQ_BF(v[4],v[6]); DSVQ_BF(v[5],v[7]);
                DSVQ_BF(v[0],v[4]); DSVQ_BF(v[1],v[5]); DSVQ_BF(v[2],v[6]); DSVQ_BF(v[3],v[7]);
            #undef DSVQ_BF
                #pragma unroll
                for (ushort d = 1u; d <= 16u; d <<= 1u) {
                    const bool hi = (lane & d) != 0u;
                    for (int j = 0; j < 8; ++j) {
                        const float o = simd_shuffle_xor(v[j], d);
                        v[j] = hi ? (o - v[j]) : (v[j] + o);
                    }
                }
                for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
            }
            static constant ulong INK2_DSVQ[512] = { \(entries) };
            """ + "\n"
    }()

    /// Input prep for FWHT-256 4D-VQ shortlist: transforms `[R, K]` bf16 into normalized `[R, K]` half
    /// `xRot` (`|xRot| <= 16`) plus `[R, 2]` float32 `(xScale, xDotWBar)`.
    private static let prepShortlistFWHTKernel = nonNAXMetalKernel(
        name: "inkling2_dspark_prep_shortlist_fwht",
        inputNames: ["x", "wBar"],
        outputNames: ["xRot", "xMeta"],
        source: """
            constexpr uint NI = uint(K / 256);
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            alignas(16) threadgroup float tgRot[K];
            alignas(16) threadgroup float tgDot[8];
            alignas(16) threadgroup float tgMax[8];
            threadgroup float tgInvScale;
            const device uint4* x4 = (const device uint4*)(x + size_t(r) * uint(K));
            const device float4* wb4 = (const device float4*)wBar;
            float dotWB = 0.0f, localMax = 0.0f;
            for (uint b = sg; b < NI; b += 8u) {
                const uint k8 = b * 32u + lane, k0 = k8 * 8u;
                float4 f0, f1; dsvq_u4_bf16(x4[k8], f0, f1);
                dotWB += dot(f0, wb4[k8 * 2u]) + dot(f1, wb4[k8 * 2u + 1u]);
                const float4 c0 = f0 * dsvq_rsgn4(k0), c1 = f1 * dsvq_rsgn4(k0 + 4u);
                float v[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                dsvq_fwht256(v, lane);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    tgRot[k0 + j] = v[j];
                    localMax = max(localMax, fabs(v[j]));
                }
            }
            dotWB = simd_sum(dotWB);
            localMax = simd_max(localMax);
            if (lane == 0u) { tgDot[sg] = dotWB; tgMax[sg] = localMax; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float dSum = 0.0f, mAll = 0.0f;
                for (uint s = 0u; s < 8u; ++s) { dSum += tgDot[s]; mAll = max(mAll, tgMax[s]); }
                xMeta[r * 2u] = (mAll > 0.0f && isfinite(mAll)) ? (mAll * (1.0f / 16.0f)) : 1.0f;
                xMeta[r * 2u + 1u] = dSum;
                tgInvScale = (mAll > 0.0f && isfinite(mAll)) ? (16.0f / mAll) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Thread 0's tgDot and tgMax reads precede this barrier.
            threadgroup_zero_exit(tid, 256u, tgDot, tgMax);
            const float invS = tgInvScale;
            device half* dst = xRot + size_t(r) * uint(K);
            for (uint k = tid; k < uint(K); k += 256u) {
                dst[k] = half(tgRot[k] * invS);
                // Only this thread reads tgRot[k] after the barrier.
                threadgroup_zero_owned(tgRot, k);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup_zero_span(&tgInvScale, 1u, tid, 256u);
            """, header: dsparkVQHeader)

    /// Load-time GPU packer for FWHT-256 antipodal 4D-VQ shortlist (`2.25 bpw`, 256 centroids + 1 sign bit).
    private static let packShortlistVQKernel = nonNAXMetalKernel(
        name: "inkling2_dspark_pack_shortlist_vq",
        inputNames: ["w", "list", "wBar"],
        outputNames: ["codes", "hiBits", "rowScale"],
        source: """
            constexpr uint NI = uint(K / 256);
            const uint blk = threadgroup_position_in_grid.x, base = blk * 4u;
            if (base >= uint(N)) return;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            alignas(16) threadgroup half4 tgC[256];
            alignas(16) threadgroup float tgHalfN2[256];
            alignas(16) threadgroup ushort tgLo[4][32];
            alignas(16) threadgroup uchar tgHi[4][32];
            for (uint i = tid; i < 256u; i += 128u) {
                const half4 c = as_type<half4>(INK2_DSVQ[i]);
                tgC[i] = c;
                tgHalfN2[i] = 0.5f * dot(float4(c), float4(c));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool valid = (base + sg < uint(N));
            const uint ri = valid ? list[base + sg] : 0u;
            const device uint4* w4 = (const device uint4*)(w + size_t(ri) * uint(K));
            const device float4* wb4 = (const device float4*)wBar;
            float ss = 0.0f;
            if (valid) {
                for (uint b = 0u; b < NI; ++b) {
                    const uint k8 = b * 32u + lane;
                    float4 f0, f1; dsvq_u4_bf16(w4[k8], f0, f1);
                    const float4 d0 = f0 - wb4[k8 * 2u], d1 = f1 - wb4[k8 * 2u + 1u];
                    ss += dot(d0, d0) + dot(d1, d1);
                }
                ss = simd_sum(ss);
            }
            const float sigma = (valid && ss > 0.0f && isfinite(ss)) ? sqrt(ss / float(K)) : 0.0f;
            const float invSig = (sigma > 0.0f) ? (1.0f / sigma) : 0.0f;
            float lsNum = 0.0f, lsDen = 0.0f;
            for (uint b = 0u; b < NI; ++b) {
                ushort loPair = 0u;
                uchar hiPair = 0u;
                if (valid && sigma > 0.0f) {
                    const uint k8 = b * 32u + lane, k0 = k8 * 8u;
                    float4 f0, f1; dsvq_u4_bf16(w4[k8], f0, f1);
                    const float4 c0 = (f0 - wb4[k8 * 2u]) * dsvq_rsgn4(k0);
                    const float4 c1 = (f1 - wb4[k8 * 2u + 1u]) * dsvq_rsgn4(k0 + 4u);
                    float v[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                    dsvq_fwht256(v, lane);
                    #pragma unroll
                    for (uint p = 0u; p < 2u; ++p) {
                        const float4 vp(v[p * 4u], v[p * 4u + 1u], v[p * 4u + 2u], v[p * 4u + 3u]);
                        const float4 vn = vp * invSig;
                        uint bestCi = 0u, bestSgn = 0u;
                        float bestSc = -INFINITY;
                        for (uint ci = 0u; ci < 256u; ++ci) {
                            const float d = dot(vn, float4(tgC[ci]));
                            const float sc = fabs(d) - tgHalfN2[ci];
                            if (sc > bestSc) { bestSc = sc; bestCi = ci; bestSgn = (d < 0.0f) ? 1u : 0u; }
                        }
                        const float4 bq = (bestSgn ? -1.0f : 1.0f) * float4(tgC[bestCi]);
                        lsNum += dot(vp, bq);
                        lsDen += dot(bq, bq);
                        loPair |= ushort(bestCi << (p * 8u));
                        hiPair |= uchar(bestSgn << p);
                    }
                }
                tgLo[sg][lane] = loPair;
                tgHi[sg][lane] = hiPair;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint p0 = uint(tgLo[0][lane]) | (uint(tgLo[1][lane]) << 16u);
                    const uint p1 = uint(tgLo[2][lane]) | (uint(tgLo[3][lane]) << 16u);
                    ((device uint2*)codes)[(size_t(blk) * NI + b) * 32u + lane] = uint2(p0, p1);
                    const uchar hb = tgHi[0][lane] | (tgHi[1][lane] << 2u) | (tgHi[2][lane] << 4u) | (tgHi[3][lane] << 6u);
                    ((device uchar*)hiBits)[(size_t(blk) * NI + b) * 32u + lane] = hb;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            lsNum = simd_sum(lsNum);
            lsDen = simd_sum(lsDen);
            if (lane == 0u) {
                const float opt = (valid && lsDen > 0.0f && isfinite(lsNum / lsDen)) ? (lsNum / lsDen) : sigma;
                rowScale[blk * 4u + sg] = valid ? opt : 0.0f;
            }
            threadgroup_clear_exit(tid, 128u, tgC, tgHalfN2, tgLo, tgHi);
            """, header: dsparkVQHeader)

    /// Peak-bandwidth FWHT-256 antipodal 4D-VQ (`2.25 bpw`) shortlist base unembed with split-row
    /// weight decoding (low GPR footprint, pure `half4` FMA accumulation, exact `xDotWBar` epilogue).
    private static let dsparkShortlistVQGemvKernel = nonNAXMetalKernel(
        name: "inkling2_dspark_shortlist_vq_gemv",
        inputNames: ["codes", "hiBits", "rowScale", "xRot", "xMeta"],
        outputNames: ["out"],
        source: """
            constexpr int NI = K / 256;
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const uint blk = threadgroup_position_in_grid.x * uint(BM) + sg, base = blk * 4u;
            if (base >= uint(N)) return;
            const device uint2* cBlk = ((const device uint2*)codes) + size_t(blk) * (NI * 32u) + lane;
            const device uchar* hBlk = ((const device uchar*)hiBits) + size_t(blk) * (NI * 32u) + lane;
            const device half4* x4 = (const device half4*)xRot;
            half4 acc[4][R_CONST];
            #pragma unroll
            for (int t = 0; t < 4; ++t) for (int r = 0; r < R_CONST; ++r) acc[t][r] = half4(0.0h);
            uint2 cur = cBlk[0];
            uint hb = uint(hBlk[0]);
            #pragma clang loop unroll(disable)
            for (int i = 0; i < NI; ++i) {
                const uint2 nxt = (i + 1 < NI) ? cBlk[(i + 1) * 32] : uint2(0u);
                const uint nhb = (i + 1 < NI) ? uint(hBlk[(i + 1) * 32]) : 0u;
                const uint xIdx = uint(i) * 64u + lane * 2u;
                const uint p0 = cur.x, p1 = cur.y;
                if constexpr (R_CONST <= 2) {
                    half4 x0[R_CONST], x1[R_CONST];
                    #pragma unroll
                    for (int r = 0; r < R_CONST; ++r) {
                        x0[r] = x4[size_t(r) * (K / 4) + xIdx];
                        x1[r] = x4[size_t(r) * (K / 4) + xIdx + 1u];
                    }
                    #define DSVQ_ROW_R(T, I0, I1) { \
                        const half4 w0 = as_type<half4>(INK2_DSVQ[(I0)]); \
                        const half4 w1 = as_type<half4>(INK2_DSVQ[(I1)]); \
                        for (int r = 0; r < R_CONST; ++r) acc[T][r] = fma(w0, x0[r], fma(w1, x1[r], acc[T][r])); \
                    }
                    DSVQ_ROW_R(0, (p0 & 255u) | ((hb & 1u) << 8), ((p0 >> 8) & 255u) | ((hb & 2u) << 7))
                    DSVQ_ROW_R(1, ((p0 >> 16) & 255u) | ((hb & 4u) << 6), ((p0 >> 24) & 255u) | ((hb & 8u) << 5))
                    DSVQ_ROW_R(2, (p1 & 255u) | ((hb & 16u) << 4), ((p1 >> 8) & 255u) | ((hb & 32u) << 3))
                    DSVQ_ROW_R(3, ((p1 >> 16) & 255u) | ((hb & 64u) << 2), ((p1 >> 24) & 255u) | ((hb & 128u) << 1))
                    #undef DSVQ_ROW_R
                } else {
                    #define DSVQ_ROW_S(T, I0, I1) { \
                        const half4 w0 = as_type<half4>(INK2_DSVQ[(I0)]); \
                        const half4 w1 = as_type<half4>(INK2_DSVQ[(I1)]); \
                        for (int r = 0; r < R_CONST; ++r) { \
                            const half4 x0 = x4[size_t(r) * (K / 4) + xIdx]; \
                            const half4 x1 = x4[size_t(r) * (K / 4) + xIdx + 1u]; \
                            acc[T][r] = fma(w0, x0, fma(w1, x1, acc[T][r])); \
                        } \
                    }
                    DSVQ_ROW_S(0, (p0 & 255u) | ((hb & 1u) << 8), ((p0 >> 8) & 255u) | ((hb & 2u) << 7))
                    DSVQ_ROW_S(1, ((p0 >> 16) & 255u) | ((hb & 4u) << 6), ((p0 >> 24) & 255u) | ((hb & 8u) << 5))
                    DSVQ_ROW_S(2, (p1 & 255u) | ((hb & 16u) << 4), ((p1 >> 8) & 255u) | ((hb & 32u) << 3))
                    DSVQ_ROW_S(3, ((p1 >> 16) & 255u) | ((hb & 64u) << 2), ((p1 >> 24) & 255u) | ((hb & 128u) << 1))
                    #undef DSVQ_ROW_S
                }
                cur = nxt; hb = nhb;
            }
            float fAcc[4][R_CONST];
            #pragma unroll
            for (int t = 0; t < 4; ++t) for (int r = 0; r < R_CONST; ++r) {
                const half4 a = acc[t][r];
                fAcc[t][r] = simd_sum(float(a.x + a.y) + float(a.z + a.w));
            }
            if (lane == 0u) {
                const float4 rsc = ((const device float4*)rowScale)[blk];
                if (base + 3u < uint(N) && ((uint(N) & 3u) == 0u || R_CONST == 1)) {
                    #pragma unroll
                    for (int r = 0; r < R_CONST; ++r) {
                        const float xSc = xMeta[r * 2], xWB = xMeta[r * 2 + 1];
                        *((device ushort4*)(out + size_t(r) * N + base)) = ushort4(
                            as_type<ushort>(static_cast<bfloat16_t>(fma(fAcc[0][r], rsc.x * xSc, xWB))),
                            as_type<ushort>(static_cast<bfloat16_t>(fma(fAcc[1][r], rsc.y * xSc, xWB))),
                            as_type<ushort>(static_cast<bfloat16_t>(fma(fAcc[2][r], rsc.z * xSc, xWB))),
                            as_type<ushort>(static_cast<bfloat16_t>(fma(fAcc[3][r], rsc.w * xSc, xWB))));
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < R_CONST; ++r) {
                        const float xSc = xMeta[r * 2], xWB = xMeta[r * 2 + 1];
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) if (base + uint(t) < uint(N)) {
                            out[size_t(r) * N + base + uint(t)] =
                                static_cast<bfloat16_t>(fma(fAcc[t][r], rsc[t] * xSc, xWB));
                        }
                    }
                }
            }
            """, header: dsparkVQHeader)

    /// Single-pass 3-bit LM8-g32-s4 DSpark shortlist base unembed (`R_CONST = 1...5`, `BM = 8`,
    /// coalesced 4-row 96-uint/chunk + FP16 FMA; `P2_LUT` decodes 2 codes/lookup, `LOWREG` drops prefetch at R=3/4).
    private static let dsparkQ3P2Lut: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_DSPARK_Q3_P2", default: true)
    private static let dsparkQ3LowReg: Bool = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_DSPARK_Q3_LOWREG", default: true)
    /// Simdgroups per TG for `dsparkBaseQ3GemvKernel` (`DARKBLOOM_INKLING2_DSPARK_Q3_BM=1|2|4|8`, default `2`; 0-ULP).
    /// `BM=2` eliminates `BM=8` register-pressure occupancy collapse (`102 -> 261 GB/s`, `diffs=0`).
    private static let dsparkQ3BM: Int = {
        guard let v = Inkling2Env.int("DARKBLOOM_INKLING2_DSPARK_Q3_BM"),
            v == 1 || v == 2 || v == 4 || v == 8
        else { return 2 }
        return v
    }()

    private static let dsparkBaseQ3GemvKernel = nonNAXMetalKernel(
        name: "inkling2_dspark_base_q3_gemv",
        inputNames: ["codes3", "scales3", "rowScale3", "x"],
        outputNames: ["out"],
        source: """
            constexpr int CW = K / 8, NI = K / 256;
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const uint blk = threadgroup_position_in_grid.x * uint(BM) + sg, base = blk * 4u;
            if (base >= uint(N)) return;
            const device uint* cBlk = codes3 + size_t(blk) * (NI * 96u) + lane;
            const device uint4* sBlk = ((const device uint4*)scales3) + size_t(blk) * NI;
            const device uint4* x4 = (const device uint4*)x;
            const uint gShift = (lane >> 2) * 4u;
            float acc[4][R_CONST];
            #pragma unroll
            for (int t = 0; t < 4; t++) for (int r = 0; r < R_CONST; r++) acc[t][r] = 0.0f;
            uint w0 = LOWREG ? 0u : cBlk[0], w1 = LOWREG ? 0u : cBlk[32], w2 = LOWREG ? 0u : cBlk[64];
            uint4 sw = LOWREG ? uint4(0u) : sBlk[0];
            #pragma clang loop unroll(disable)
            for (int i = 0; i < NI; i++) {
                if constexpr (LOWREG) {
                    const device uint* cc = cBlk + uint(i) * 96u;
                    w0 = cc[0]; w1 = cc[32]; w2 = cc[64]; sw = sBlk[i];
                }
                uint nw0 = 0u, nw1 = 0u, nw2 = 0u; uint4 nsw = uint4(0u);
                if (!LOWREG && i + 1 < NI) {
                    const device uint* cn = cBlk + uint(i + 1) * 96u;
                    nw0 = cn[0]; nw1 = cn[32]; nw2 = cn[64]; nsw = sBlk[i + 1];
                }
                const uint idx = uint(i) * 32u + lane;
                const float sc[4] = {
                    INK2_S4_LUT[(sw.x >> gShift) & 15u], INK2_S4_LUT[(sw.y >> gShift) & 15u],
                    INK2_S4_LUT[(sw.z >> gShift) & 15u], INK2_S4_LUT[(sw.w >> gShift) & 15u]
                };
                const uint cs[4] = {
                    w0 & 0xFFFFFFu, w1 & 0xFFFFFFu, w2 & 0xFFFFFFu,
                    (w0 >> 24) | ((w1 >> 16) & 0xFF00u) | ((w2 >> 8) & 0xFF0000u)
                };
                if constexpr (R_CONST <= 2) {
                    half4 x0[R_CONST], x1[R_CONST];
                    #pragma unroll
                    for (int r = 0; r < R_CONST; r++) ink2_u4_f16(x4[size_t(r) * CW + idx], x0[r], x1[r]);
                    #pragma unroll
                    for (int t = 0; t < 4; t++) {
                        const uint c = cs[t];
                        half4 h0, h1;
                        if constexpr (P2_LUT) {
                            h0 = half4(as_type<half2>(INK2_LM8_P2[c & 63u]), as_type<half2>(INK2_LM8_P2[(c >> 6) & 63u]));
                            h1 = half4(as_type<half2>(INK2_LM8_P2[(c >> 12) & 63u]), as_type<half2>(INK2_LM8_P2[(c >> 18) & 63u]));
                        } else {
                            h0 = half4(INK2_LM8_F16[c & 7u], INK2_LM8_F16[(c >> 3) & 7u],
                                       INK2_LM8_F16[(c >> 6) & 7u], INK2_LM8_F16[(c >> 9) & 7u]);
                            h1 = half4(INK2_LM8_F16[(c >> 12) & 7u], INK2_LM8_F16[(c >> 15) & 7u],
                                       INK2_LM8_F16[(c >> 18) & 7u], INK2_LM8_F16[(c >> 21) & 7u]);
                        }
                        #pragma unroll
                        for (int r = 0; r < R_CONST; r++) {
                            half4 p = fma(h0, x0[r], h1 * x1[r]);
                            acc[t][r] = fma(sc[t], float(p.x + p.y) + float(p.z + p.w), acc[t][r]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int t = 0; t < 4; t++) {
                        const uint c = cs[t];
                        half4 h0, h1;
                        if constexpr (P2_LUT) {
                            h0 = half4(as_type<half2>(INK2_LM8_P2[c & 63u]), as_type<half2>(INK2_LM8_P2[(c >> 6) & 63u]));
                            h1 = half4(as_type<half2>(INK2_LM8_P2[(c >> 12) & 63u]), as_type<half2>(INK2_LM8_P2[(c >> 18) & 63u]));
                        } else {
                            h0 = half4(INK2_LM8_F16[c & 7u], INK2_LM8_F16[(c >> 3) & 7u],
                                       INK2_LM8_F16[(c >> 6) & 7u], INK2_LM8_F16[(c >> 9) & 7u]);
                            h1 = half4(INK2_LM8_F16[(c >> 12) & 7u], INK2_LM8_F16[(c >> 15) & 7u],
                                       INK2_LM8_F16[(c >> 18) & 7u], INK2_LM8_F16[(c >> 21) & 7u]);
                        }
                        #pragma unroll
                        for (int r = 0; r < R_CONST; r++) {
                            half4 x0, x1; ink2_u4_f16(x4[size_t(r) * CW + idx], x0, x1);
                            half4 p = fma(h0, x0, h1 * x1);
                            acc[t][r] = fma(sc[t], float(p.x + p.y) + float(p.z + p.w), acc[t][r]);
                        }
                    }
                }
                if constexpr (!LOWREG) { w0 = nw0; w1 = nw1; w2 = nw2; sw = nsw; }
            }
            #pragma unroll
            for (int t = 0; t < 4; t++) for (int r = 0; r < R_CONST; r++) acc[t][r] = simd_sum(acc[t][r]);
            if (lane == 0u) {
                const float4 rsc = ((const device float4*)rowScale3)[blk];
                if (base + 3u < uint(N) && ((uint(N) & 3u) == 0u || R_CONST == 1)) {
                    #pragma unroll
                    for (int r = 0; r < R_CONST; r++) {
                        ushort4 v(
                            as_type<ushort>(static_cast<bfloat16_t>(acc[0][r] * rsc.x)),
                            as_type<ushort>(static_cast<bfloat16_t>(acc[1][r] * rsc.y)),
                            as_type<ushort>(static_cast<bfloat16_t>(acc[2][r] * rsc.z)),
                            as_type<ushort>(static_cast<bfloat16_t>(acc[3][r] * rsc.w)));
                        *((device ushort4*)(out + size_t(r) * N + base)) = v;
                    }
                } else {
                    #pragma unroll
                    for (int t = 0; t < 4; t++) if (base + uint(t) < uint(N)) {
                        const float s = rsc[t];
                        #pragma unroll
                        for (int r = 0; r < R_CONST; r++) out[size_t(r) * N + base + uint(t)] = static_cast<bfloat16_t>(acc[t][r] * s);
                    }
                }
            }
            """, header: certifiedHeader)

    /// Single-pass LM16 int4 / int8 approximate unembedding for DSpark drafter (`V = 2...64`, bfloat MMA).
    /// `SK = 1, NSG = 4`, `RB in {1, 2}` + `tgp.y` (`<= 48 GPR / 0 B spill` on M5M & M3U), zero TG mem.
    private static let dsparkBaseTileKernel = nonNAXMetalKernel(
        name: "inkling2_dspark_base",
        inputNames: ["codes", "scales", "rowScale", "x", "list"],
        outputNames: ["out"],
        source: """
            constexpr int NSG = 4;
            const int R = int(x_shape[0]), mOff = int(threadgroup_position_in_grid.y) * (RB * 8);
            const uint lane = thread_index_in_simdgroup, ns = simdgroup_index_in_threadgroup;
            const uint tiles = (uint(N) + 7u) / 8u, tile = threadgroup_position_in_grid.x * uint(NSG) + ns;
            if (tile >= tiles) return;
            const int valid = int(min(8u, uint(N) - tile * 8u));
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u;
            uint xo[2 * RB];
            #pragma unroll
            for (int t = 0; t < RB; t++) {
                xo[2 * t] = uint(min(mOff + t * 8 + fn, R - 1) * K);
                xo[2 * t + 1] = uint(min(mOff + t * 8 + fn + 1, R - 1) * K);
            }
            const uint pos = tile * 8u + uint(min(fm, valid - 1));
            const uint row = LISTED ? list[pos] : pos;
            simdgroup_float8x8 acc[RB];
            #pragma unroll
            for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int grp = 0; grp < K / 64; grp++) {
                if constexpr (QB == 4) {
                    const uint sw = ((const device uint*)scales)[size_t(row) * (K / 256) + (grp >> 2)];
                    const uint sByte = (sw >> ((grp & 3) * 8)) & 0xFFu;
                    #pragma unroll
                    for (int half_ = 0; half_ < 2; half_++) {
                        const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                        const float sc = INK2_S4_LUT[half_ ? (sByte >> 4) : (sByte & 15u)];
                        simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                        ink2_load_unpack_half<4, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                        #pragma unroll
                        for (int t = 0; t < RB; t++) {
                            simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                            ink2_mma_b4(pt, A0, A1, A2, A3,
                                *((const device uint4*)(x + xo[2 * t] + kx)),
                                *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                            acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                            acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                        }
                    }
                } else {
                    const float sc = float(((const device half*)scales)[size_t(row) * (K / 64) + grp]);
                    simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    #pragma unroll
                    for (int half_ = 0; half_ < 2; half_++) {
                        const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                        simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                        ink2_load_unpack_half<QB, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                        if constexpr (RB == 1) {
                            ink2_mma_b4(part0, A0, A1, A2, A3,
                                *((const device uint4*)(x + xo[0] + kx)),
                                *((const device uint4*)(x + xo[1] + kx)), sh);
                        } else {
                            #pragma unroll
                            for (int t = 0; t < RB; t++) {
                                simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                ink2_mma_b4(pt, A0, A1, A2, A3,
                                    *((const device uint4*)(x + xo[2 * t] + kx)),
                                    *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                                acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                                acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                            }
                        }
                    }
                    if constexpr (RB == 1) {
                        acc[0].thread_elements()[0] = fma(sc, part0.thread_elements()[0], acc[0].thread_elements()[0]);
                        acc[0].thread_elements()[1] = fma(sc, part0.thread_elements()[1], acc[0].thread_elements()[1]);
                    }
                }
            }
            if (fm < valid) {
                const uint outPos = tile * 8u + uint(fm);
                const float rsc = (QB == 4) ? rowScale[row] : 1.0f;
                #pragma unroll
                for (int t = 0; t < RB; t++) {
                    const int c0 = mOff + t * 8 + fn;
                    if (c0 < R) out[size_t(c0) * N + outPos] = static_cast<T>((QB == 4) ? (acc[t].thread_elements()[0] * rsc) : acc[t].thread_elements()[0]);
                    if (c0 + 1 < R) out[size_t(c0 + 1) * N + outPos] = static_cast<T>((QB == 4) ? (acc[t].thread_elements()[1] * rsc) : acc[t].thread_elements()[1]);
                }
            }
            """,
        header: certifiedHeader)

    /// Per row r over the listed rows: 1-barrier simdgroup reduction (96 B TG, 15 GPR, 0 B spill).
    /// `DARKBLOOM_INKLING2_CERTIFIED_LM16_P2=0/1` (default on).
    static func parseCertifiedLm16P2(
        environment: [String: String] = Inkling2Env.current
    ) -> Bool {
        Inkling2Env.bool(
            "DARKBLOOM_INKLING2_CERTIFIED_LM16_P2", default: true, environment: environment)
    }

    private static let certifiedLm16P2: Bool = parseCertifiedLm16P2()

    static func parseCertifiedBM(
        environment: [String: String] = Inkling2Env.current
    ) -> Int {
        let parsed = Inkling2Env.int(
            "DARKBLOOM_INKLING2_CERTIFIED_BM", default: 8, environment: environment)
        return (parsed == 4 || parsed == 8) ? parsed : 8
    }

    private static let certifiedBM: Int = parseCertifiedBM()
    /// Contiguous `[N/4, K/256, 128]` codes + `[N/4, K/256]` `uint4` scales warp-blocked LM16 layout
    /// (`DARKBLOOM_INKLING2_LM16_WARPBLK=0/1`, default on; 0-ULP).
    static func parseLm16WarpBlkEnabled(
        environment: [String: String] = Inkling2Env.current
    ) -> Bool {
        Inkling2Env.bool("DARKBLOOM_INKLING2_LM16_WARPBLK", default: true, environment: environment)
    }

    private static let lm16WarpBlkEnabled: Bool = parseLm16WarpBlkEnabled()
    @TaskLocal static var lm16WarpBlkOverride: Bool? = nil
    static var lm16WarpBlkActive: Bool { lm16WarpBlkOverride ?? lm16WarpBlkEnabled }

    static func parseLm16SlcTouch(
        environment: [String: String] = Inkling2Env.current
    ) -> Bool {
        Inkling2Env.bool(
            "DARKBLOOM_INKLING2_LM16_SLC_TOUCH", default: false, environment: environment)
    }

    private static let lm16SlcTouch: Bool = parseLm16SlcTouch()

    /// `DARKBLOOM_INKLING2_CERT_TAIL_OPT` (bitmask, default `6`, `0...7`: `fusedExactTauCompact` + `PRE_SEED`; override `0/1/2/6`).
    static func parseCertTailOpt(
        environment: [String: String] = Inkling2Env.current
    ) -> Int {
        parseIntSwitch(
            "DARKBLOOM_INKLING2_CERT_TAIL_OPT", default: 6,
            valid: { (0 ... 7).contains($0) }, environment: environment)
    }

    static let certTailOpt: Int = parseCertTailOpt()
    @TaskLocal static var certTailOptOverride: Int? = nil
    static var certTailOptActive: Int { certTailOptOverride ?? certTailOpt }

    /// `0-ULP` certified `adaptiveExactSelect` slim-GPR bitmask (`DARKBLOOM_INKLING2_CERT_OPT`, default `2`: `UNR=2`, `88->61 GPR`).
    static func parseCertOpt(
        environment: [String: String] = Inkling2Env.current
    ) -> Int {
        parseIntSwitch(
            "DARKBLOOM_INKLING2_CERT_OPT", default: 2,
            valid: { (0 ... 7).contains($0) }, environment: environment)
    }

    private static let certOptEnv: Int = parseCertOpt()
    @TaskLocal static var certOptOverride: Int? = nil
    static var certOpt: Int { certOptOverride ?? certOptEnv }

    static let selectBody = """
        static_assert(THREADS > 0 && THREADS <= 256 && (THREADS % 32) == 0, "selectBody assumes <= 8 simdgroups");
        const uint r = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, total = count[COUNT_IDX];
        // The whole threadgroup returns here, before it uses threadgroup memory.
        if constexpr (HAS_LIVE_ROWS) { if (int(r) >= max(liveRows[0], 1)) { if (tid == 0u) { token[r] = 0; flag[r] = 0; } return; } }
        float best = -INFINITY; uint index = 0xFFFFFFFFu, firstNaN = 0xFFFFFFFFu;
        for (uint i = tid; i < total; i += THREADS) {
            const uint j = list[i]; const float f = table[as_type<ushort>(logits[size_t(r) * N + j])];
            if (isnan(f)) firstNaN = min(firstNaN, j); else if (f > best || (f == best && j < index)) { best = f; index = j; }
        }
        for (ushort d = 16; d > 0; d >>= 1) {
            const float ob = simd_shuffle_xor(best, d); const uint oi = simd_shuffle_xor(index, d);
            if (ob > best || (ob == best && oi < index)) { best = ob; index = oi; }
            firstNaN = min(firstNaN, simd_shuffle_xor(firstNaN, d));
        }
        alignas(16) threadgroup float sb[8];
        alignas(16) threadgroup uint si[8];
        alignas(16) threadgroup uint sn[8];
        if (lane == 0u) { sb[sg] = best; si[sg] = index; sn[sg] = firstNaN; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            constexpr uint SGS = uint(THREADS) / 32u;
            float b = lane < SGS ? sb[lane] : -INFINITY; uint ix = lane < SGS ? si[lane] : 0xFFFFFFFFu, nn = lane < SGS ? sn[lane] : 0xFFFFFFFFu;
            // Simdgroup s wrote entry s; lane l alone reads entry l: zero it after the read.
            if (lane < SGS) { threadgroup_zero_owned(sb, lane); threadgroup_zero_owned(si, lane); threadgroup_zero_owned(sn, lane); }
            for (ushort d = 4; d > 0; d >>= 1) {
                const float ob = simd_shuffle_xor(b, d); const uint oi = simd_shuffle_xor(ix, d);
                if (ob > b || (ob == b && oi < ix)) { b = ob; ix = oi; }
                nn = min(nn, simd_shuffle_xor(nn, d));
            }
            if (lane == 0u) { const bool bad = nn != 0xFFFFFFFFu; token[r] = int(bad ? nn : ix); flag[r] = bad ? 1 : 0; }
        }
        """

    private static let selectKernel = nonNAXMetalKernel(
        name: "inkling2_certified_select",
        inputNames: ["logits", "table", "list", "count", "liveRows"],
        outputNames: ["token", "flag"],
        source: selectBody,
        header: Inkling2Scratch.metalSource)

    /// Exact `τ` tightening + fused Stage-2/3 state zeroing (1 TG of 256T/row): 6× unrolled direct
    /// prefetch `SK`-split MMA (bit-equal to `rowProduct`), 2-burst parallel lower-bound search on
    /// `upper[65536]`, and zeroed `stateOut[200]` (`counts[0..1]`, arrivals, Stage-3 atomic slots).
    private static let exactTauFastKernel = nonNAXMetalKernel(
        name: "inkling2_certified_exact_tau_fast",
        inputNames: ["x", "w", "norm", "table", "upper", "tauBits", "dep", "liveRows"],
        outputNames: ["tauOut", "minHbOut", "stateOut"],
        source: exactTauFastSource,
        header: certifiedHeader)

    static var exactTauFastSource: String {
        return """
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const int R = int(x_shape[0]);
            if (r == 0u) {
                if (tid < 200u) stateOut[tid] = 0u;
                if (tid < 64u && tid >= uint(R)) { tauOut[tid] = 0u; minHbOut[tid] = 0x10000u; }
            }
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if constexpr (HAS_LIVE_ROWS) {
                if (int(r) >= max(liveRows[0], 1)) { if (tid == 0u) { tauOut[r] = 0u; minHbOut[r] = 0x10000u; } return; }
            }
            uint baseOrd = tauBits[r] | ink2_dep_zero(dep[0]);
            const uint jstar = tauBits[64u + 2u * r], ordA = tauBits[64u + 2u * r + 1u];
            const bool doMMA = isfinite(norm[r]) && ordA != 0u && jstar < uint(N);
            alignas(16) threadgroup float buf[SK * 64];
            alignas(16) threadgroup float tgTau[1];
            alignas(16) threadgroup uint tgMin[16];
            if (doMMA) {
                if (int(sg) < SK) {
                    const int ks = int(sg);
                    threadgroup float* mine = buf + ks * 64;
                    const int qid = int(lane) / 4, fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
                    const uint sh = uint(fm & 1) * 16u;
                    const device T* wrow = w + size_t(jstar) * K;
                    const device T* xrow = x + size_t(r) * K;
                    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    constexpr int NS = K / 32, UNR = 6;
                    int s = ks;
                    for (; s + SK * (UNR - 1) < NS; s += SK * UNR) {
                        uint4 aws[UNR], uxs[UNR];
                        #pragma unroll
                        for (int u = 0; u < UNR; u++) {
                            aws[u] = *((const device uint4*)(wrow + (s + u * SK) * 32 + (fn / 2) * 8));
                            uxs[u] = *((const device uint4*)(xrow + (s + u * SK) * 32 + (fm / 2) * 8));
                        }
                        #pragma unroll
                        for (int u = 0; u < UNR; u++) {
                            const uint4 aw = aws[u];
                            simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                            A0.thread_elements()[0] = as_type<T>(ushort(aw.x)); A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                            A1.thread_elements()[0] = as_type<T>(ushort(aw.y)); A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                            A2.thread_elements()[0] = as_type<T>(ushort(aw.z)); A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                            A3.thread_elements()[0] = as_type<T>(ushort(aw.w)); A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                            ink2_mma_b4(acc, A0, A1, A2, A3, uxs[u], uxs[u], sh);
                        }
                    }
                    for (; s < NS; s += SK) {
                        const uint4 aw = *((const device uint4*)(wrow + s * 32 + (fn / 2) * 8));
                        const uint4 ux = *((const device uint4*)(xrow + s * 32 + (fm / 2) * 8));
                        simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                        A0.thread_elements()[0] = as_type<T>(ushort(aw.x)); A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                        A1.thread_elements()[0] = as_type<T>(ushort(aw.y)); A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                        A2.thread_elements()[0] = as_type<T>(ushort(aw.z)); A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                        A3.thread_elements()[0] = as_type<T>(ushort(aw.w)); A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                        ink2_mma_b4(acc, A0, A1, A2, A3, ux, ux, sh);
                    }
                    simdgroup_store(acc, mine, 8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float v = buf[0];
                    #pragma unroll
                    for (int s = 1; s < SK; s++) v += buf[s * 64];
                    const float f = table[as_type<ushort>(static_cast<T>(v))];
                    if (!isnan(f)) baseOrd = max(baseOrd, ink2_float_to_ord(f));
                    tauOut[r] = baseOrd;
                    tgTau[0] = ink2_read_tau(baseOrd);
                }
            } else {
                if (tid == 0u) { tauOut[r] = baseOrd; tgTau[0] = ink2_read_tau(baseOrd); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tau = tgTau[0];
            const uint ord0 = 0x007Fu + tid * 256u;
            uint b = (ord0 < 0xFF81u && upper[ink2_ord_to_bf16(ord0)] >= tau) ? tid : 256u;
            b = simd_min(b);
            if (lane == 0u) tgMin[sg] = b;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint mb = simd_min(lane < 8u ? tgMin[lane] : 256u);
                if (lane == 0u) tgMin[0] = mb;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Every buf and tgTau use precedes this barrier.
            threadgroup_zero_exit(tid, threads_per_threadgroup.x, buf, tgTau);
            const uint b0 = tgMin[0];
            // b0 is zero for every thread or for none, so all take the same branch.
            if (b0 == 0u) {
                if (tid == 0u) minHbOut[r] = 0x007Fu;
                // Every thread read tgMin[0] above.
                threadgroup_clear_exit(tid, threads_per_threadgroup.x, tgMin);
            } else {
                const uint ord1 = 0x007Fu + (b0 - 1u) * 256u + 1u + tid;
                uint c = (ord1 < 0xFF81u && upper[ink2_ord_to_bf16(ord1)] >= tau) ? ord1 : 0xFF81u;
                c = simd_min(c);
                // Slots 8...15: threads may still read tgMin[0] as b0.
                if (lane == 0u) tgMin[8u + sg] = c;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    uint mc = simd_min(lane < 8u ? tgMin[8u + lane] : 0xFF81u);
                    // Every thread read b0 before the barrier; lane l alone reads entry 8 + l.
                    if (lane < 8u) {
                        threadgroup_zero_owned(tgMin, lane);
                        threadgroup_zero_owned(tgMin, 8u + lane);
                    }
                    if (lane == 0u) minHbOut[r] = mc;
                }
            }
            """
    }

    /// Fused `exactTauFast` + 128-bit `uint4` Stage-1 compaction (`CERT_TAIL_OPT & 2`, optional `PRE_SEED` `& 4`).
    private static let fusedExactTauCompactKernel = nonNAXMetalKernel(
        name: "inkling2_certified_fused_exact_tau_compact",
        inputNames: ["x", "w", "norm", "table", "upper", "tauBits", "hi", "state", "liveRows"],
        outputNames: ["tauOut", "list1"],
        source: fusedExactTauCompactSource,
        header: certifiedHeader,
        mutableInputs: ["state"])

    static var fusedExactTauCompactSource: String {
        return """
            static_assert(SK > 0 && SK <= 8 && (8 % SK) == 0, "fusedExactTauCompact requires SK dividing 8");
            const uint tg = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const int R = int(x_shape[0]), lr = min(HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R) : R, 8);
            constexpr int PAR_R = 8 / SK;
            const int slot = int(sg) / SK, ks = int(sg) % SK, qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4), fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint sh = uint(fm & 1) * 16u;
            alignas(16) threadgroup float buf[8 * 64];
            alignas(16) threadgroup uint tgTauOrd[8];
            alignas(16) threadgroup uint tgMinHb[8];
            alignas(16) threadgroup uint tgPreIdx[8];
            alignas(16) threadgroup uint tgPreVal[8];
            alignas(16) threadgroup uint sgCnt[8];
            alignas(16) threadgroup uint tgBase[1];
            for (int rBase = 0; rBase < lr; rBase += PAR_R) {
                const int r = rBase + slot;
                if (r < lr) {
                    const uint jstar = tauBits[64u + 2u * uint(r)], ordA = tauBits[64u + 2u * uint(r) + 1u];
                    if (isfinite(norm[r]) && ordA != 0u && jstar < uint(N)) {
                        threadgroup float* mine = buf + int(sg) * 64;
                        const device T* wrow = w + size_t(jstar) * K;
                        const device T* xrow = x + size_t(r) * K;
                        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        constexpr int NS = K / 32, UNR = 6;
                        int s = ks;
                        for (; s + SK * (UNR - 1) < NS; s += SK * UNR) {
                            uint4 aws[UNR], uxs[UNR];
                            #pragma unroll
                            for (int u = 0; u < UNR; u++) {
                                aws[u] = *((const device uint4*)(wrow + (s + u * SK) * 32 + (fn / 2) * 8));
                                uxs[u] = *((const device uint4*)(xrow + (s + u * SK) * 32 + (fm / 2) * 8));
                            }
                            #pragma unroll
                            for (int u = 0; u < UNR; u++) {
                                const uint4 aw = aws[u];
                                simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                                A0.thread_elements()[0] = as_type<T>(ushort(aw.x)); A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                                A1.thread_elements()[0] = as_type<T>(ushort(aw.y)); A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                                A2.thread_elements()[0] = as_type<T>(ushort(aw.z)); A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                                A3.thread_elements()[0] = as_type<T>(ushort(aw.w)); A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                                ink2_mma_b4(acc, A0, A1, A2, A3, uxs[u], uxs[u], sh);
                            }
                        }
                        for (; s < NS; s += SK) {
                            const uint4 aw = *((const device uint4*)(wrow + s * 32 + (fn / 2) * 8));
                            const uint4 ux = *((const device uint4*)(xrow + s * 32 + (fm / 2) * 8));
                            simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                            A0.thread_elements()[0] = as_type<T>(ushort(aw.x)); A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                            A1.thread_elements()[0] = as_type<T>(ushort(aw.y)); A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                            A2.thread_elements()[0] = as_type<T>(ushort(aw.z)); A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                            A3.thread_elements()[0] = as_type<T>(ushort(aw.w)); A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                            ink2_mma_b4(acc, A0, A1, A2, A3, ux, ux, sh);
                        }
                        simdgroup_store(acc, mine, 8);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (int(tid) < PAR_R && rBase + int(tid) < lr) {
                    const int rr = rBase + int(tid);
                    uint baseOrd = tauBits[rr] | ink2_dep_zero(hi[0]);
                    const uint jstar = tauBits[64u + 2u * uint(rr)], ordA = tauBits[64u + 2u * uint(rr) + 1u];
                    uint preIdx = 0xFFFFFFFFu, preVal = 0u;
                    if (isfinite(norm[rr]) && ordA != 0u && jstar < uint(N)) {
                        float v = buf[int(tid) * SK * 64];
                        #pragma unroll
                        for (int s = 1; s < SK; s++) v += buf[(int(tid) * SK + s) * 64];
                        const float f = table[as_type<ushort>(static_cast<T>(v))];
                        if (!isnan(f)) {
                            baseOrd = max(baseOrd, ink2_float_to_ord(f));
                            if constexpr (PRE_SEED) { preIdx = jstar; preVal = as_type<uint>(f); }
                        }
                    }
                    tgTauOrd[rr] = baseOrd;
                    if constexpr (PRE_SEED) { tgPreIdx[rr] = preIdx; tgPreVal[rr] = preVal; }
                    if constexpr (!SPEC_SEARCH) {
                        const float tau = ink2_read_tau(baseOrd);
                        uint lo_o = 0x007Fu, hi_o = 0xFF81u;
                        while (lo_o < hi_o) {
                            const uint mid = (lo_o + hi_o) >> 1;
                            if (upper[ink2_ord_to_bf16(mid)] >= tau) hi_o = mid; else lo_o = mid + 1u;
                        }
                        tgMinHb[rr] = lo_o;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if constexpr (SPEC_SEARCH) {
                // The same binary search, one simdgroup per live row, all rows at once: each round,
                // lanes 0..30 take the nodes of the next five levels of the search tree (BFS order;
                // the bits of lane + 1 below its leading 1 are the outcomes on the way, 0 = upper >=
                // tau = left), each derives its node's range from those outcomes and reads its probe,
                // then the actual path is walked through the probes by shuffle. Every probe on the
                // path is the probe the serial loop reads, with the same range: same lo_o, same bits.
                // Five dependent reads per round instead of one: 4 rounds instead of 16 reads per row.
                if (int(sg) < lr) {
                    const int rr = int(sg);
                    const float tau = ink2_read_tau(tgTauOrd[rr]);
                    const uint node1 = lane + 1u, lv = 31u - clz(node1);
                    uint lo_o = 0x007Fu, hi_o = 0xFF81u;
                    while (lo_o < hi_o) {
                        uint lo = lo_o, hi = hi_o;
                        for (uint b = lv; b > 0u; b--) {
                            if (lo < hi) {
                                const uint mid = (lo + hi) >> 1;
                                if (((node1 >> (b - 1u)) & 1u) == 0u) hi = mid; else lo = mid + 1u;
                            }
                        }
                        uint pred = 0u;
                        if (lane < 31u && lo < hi) {
                            const uint mid = (lo + hi) >> 1;
                            pred = (upper[ink2_ord_to_bf16(mid)] >= tau) ? 1u : 0u;
                        }
                        uint node = 0u;
                        for (int level = 0; level < 5; level++) {
                            if (lo_o >= hi_o) break;
                            const uint p = simd_shuffle(pred, ushort(node));
                            const uint mid = (lo_o + hi_o) >> 1;
                            if (p != 0u) { hi_o = mid; node = 2u * node + 1u; } else { lo_o = mid + 1u; node = 2u * node + 2u; }
                        }
                    }
                    if (lane == 0u) tgMinHb[rr] = lo_o;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tg == 0u) {
                if (tid < 64u) tauOut[tid] = (int(tid) < lr) ? tgTauOrd[tid] : 0u;
                if constexpr (PRE_SEED) {
                    if (tid < 8u) {
                        state[160u + tid] = (int(tid) < lr) ? tgPreIdx[tid] : 0xFFFFFFFFu;
                        state[168u + tid] = (int(tid) < lr) ? tgPreVal[tid] : 0u;
                    }
                }
            }
            device atomic_uint* cntA = reinterpret_cast<device atomic_uint*>(state);
            const uint chunks = (uint(N) + 2047u) / 2048u;
            for (uint chunk = tg; chunk < chunks; chunk += uint(TILEGROUPS)) {
                const uint base8 = (chunk * 256u + tid) * 8u;
                uint keepMask = 0u;
                if (base8 + 7u < uint(N)) {
                    for (int r = 0; r < lr; r++) {
                        const uint thr = tgMinHb[r];
                        const device ushort* row = hi + size_t(r) * N + base8;
                        ushort4 lo4, hi4v;
                        if constexpr (N % 8 == 0) {
                            const uint4 raw = *reinterpret_cast<const device uint4*>(row);
                            lo4 = as_type<ushort4>(raw.xy); hi4v = as_type<ushort4>(raw.zw);
                        } else if constexpr (N % 4 == 0) {
                            const device ushort4* p4 = reinterpret_cast<const device ushort4*>(row);
                            lo4 = p4[0]; hi4v = p4[1];
                        } else if constexpr (N % 2 == 0) {
                            const device ushort2* p2 = reinterpret_cast<const device ushort2*>(row);
                            lo4 = ushort4(p2[0], p2[1]); hi4v = ushort4(p2[2], p2[3]);
                        } else {
                            lo4 = ushort4(row[0], row[1], row[2], row[3]); hi4v = ushort4(row[4], row[5], row[6], row[7]);
                        }
                        uint rm = 0u;
                        if (uint(lo4.x) >= thr) rm |= 1u;
                        if (uint(lo4.y) >= thr) rm |= 2u;
                        if (uint(lo4.z) >= thr) rm |= 4u;
                        if (uint(lo4.w) >= thr) rm |= 8u;
                        if (uint(hi4v.x) >= thr) rm |= 16u;
                        if (uint(hi4v.y) >= thr) rm |= 32u;
                        if (uint(hi4v.z) >= thr) rm |= 64u;
                        if (uint(hi4v.w) >= thr) rm |= 128u;
                        if constexpr (PRE_SEED) {
                            const uint pIdx = tgPreIdx[r];
                            if (pIdx - base8 < 8u) rm &= ~(1u << (pIdx - base8));
                        }
                        keepMask |= rm;
                        if (keepMask == 255u) break;
                    }
                } else if (base8 < uint(N)) {
                    for (uint j = 0u; j < 8u && base8 + j < uint(N); j++) {
                        for (int r = 0; r < lr; r++) {
                            if (uint(hi[size_t(r) * N + base8 + j]) >= tgMinHb[r]) {
                                if constexpr (PRE_SEED) { if (base8 + j == tgPreIdx[r]) continue; }
                                keepMask |= (1u << j); break;
                            }
                        }
                    }
                }
                const uint vote = popcount(keepMask), sgSum = simd_sum(vote), sgOff = simd_prefix_exclusive_sum(vote);
                if (lane == 0u) sgCnt[sg] = sgSum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint v = (lane < 8u) ? sgCnt[lane] : 0u;
                    const uint p = simd_prefix_exclusive_sum(v), tot = simd_sum(v);
                    if (lane < 8u) sgCnt[lane] = p;
                    if (lane == 0u) tgBase[0] = (tot > 0u) ? atomic_fetch_add_explicit(cntA, tot, memory_order_relaxed) : 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (keepMask != 0u) {
                    uint outPos = tgBase[0] + sgCnt[sg] + sgOff, m = keepMask;
                    while (m != 0u) { const uint bit = ctz(m); list1[outPos++] = base8 + bit; m &= m - 1u; }
                }
                if (chunk + uint(TILEGROUPS) < chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_clear_exit(
                tid, threads_per_threadgroup.x, buf, tgTauOrd, tgMinHb, tgPreIdx, tgPreVal, sgCnt, tgBase);
            """
    }

    /// Fused Stage-2 int8 MMA bounds + compaction into `list2` and `state[1]` (eliminates
    /// `compactFast #2` dispatch & 786 empty TGs; zero `hi8` DRAM writes on `count1 <= 8` fast path).
    private static let stage2FusedKernel = nonNAXMetalKernel(
        name: "inkling2_certified_stage2_fused",
        inputNames: [
            "codes", "scales", "bound", "x", "norm", "lower", "upper", "list1", "state", "liveRows",
            "tauBits",
        ],
        outputNames: ["hi8", "list2"],
        source: stage2FusedSource,
        header: certifiedHeader,
        mutableInputs: ["state", "tauBits"])

    static var stage2FusedSource: String {
        return """
            const uint total = state[0];
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (total == 0u) return;
            const uint tiles = (total + 7u) / 8u;
            const uint tg = threadgroup_position_in_grid.x;
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (tg >= tiles) return;
            const int R_raw = int(x_shape[0]), R = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R_raw) : R_raw;
            const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const int sg = int(simdgroup_index_in_threadgroup), ks = sg % SK;
            constexpr int NT = 32 * SK;
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u;
            alignas(16) threadgroup float buf[SK * RB * 64];
            threadgroup float* mine = buf + ks * RB * 64;
            alignas(16) threadgroup atomic_uint tgTau[RB * 8];
            alignas(16) threadgroup uint tgRows[8];
            alignas(16) threadgroup float tgHi1[RB * 8 * 8];
            for (int lc = int(tid); lc < RB * 8; lc += NT) atomic_store_explicit(&tgTau[lc], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint xo[2 * RB];
            #pragma unroll
            for (int t = 0; t < RB; t++) {
                xo[2 * t] = uint(min(t * 8 + fn, R - 1) * K);
                xo[2 * t + 1] = uint(min(t * 8 + fn + 1, R - 1) * K);
            }
            for (uint tile = tg; tile < tiles; tile += uint(TILEGROUPS)) {
                const int valid = int(min(8u, total - tile * 8u));
                if (tid < uint(valid)) tgRows[tid] = list1[tile * 8u + tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint row = tgRows[min(fm, valid - 1)];
                simdgroup_float8x8 acc[RB];
                #pragma unroll
                for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int grp = ks; grp < K / 64; grp += SK) {
                    const float sc = float(((const device half*)scales)[size_t(row) * (K / 64) + grp]);
                    simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    #pragma unroll
                    for (int half_ = 0; half_ < 2; half_++) {
                        const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                        simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                        ink2_load_unpack_half<8, K, T>(codes, row, grp, half_, q, A0, A1, A2, A3);
                        if constexpr (RB == 1) {
                            ink2_mma_b4(part0, A0, A1, A2, A3,
                                *((const device uint4*)(x + xo[0] + kx)),
                                *((const device uint4*)(x + xo[1] + kx)), sh);
                        } else {
                            #pragma unroll
                            for (int t = 0; t < RB; t++) {
                                simdgroup_float8x8 pt = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                ink2_mma_b4(pt, A0, A1, A2, A3,
                                    *((const device uint4*)(x + xo[2 * t] + kx)),
                                    *((const device uint4*)(x + xo[2 * t + 1] + kx)), sh);
                                acc[t].thread_elements()[0] = fma(sc, pt.thread_elements()[0], acc[t].thread_elements()[0]);
                                acc[t].thread_elements()[1] = fma(sc, pt.thread_elements()[1], acc[t].thread_elements()[1]);
                            }
                        }
                    }
                    if constexpr (RB == 1) {
                        acc[0].thread_elements()[0] = fma(sc, part0.thread_elements()[0], acc[0].thread_elements()[0]);
                        acc[0].thread_elements()[1] = fma(sc, part0.thread_elements()[1], acc[0].thread_elements()[1]);
                    }
                }
                #pragma unroll
                for (int t = 0; t < RB; t++) simdgroup_store(acc[t], mine + t * 64, 8);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int cols = RB * 8;
                for (int e = int(tid); e < cols * 8; e += NT) {
                    const int nl = e & 7, c = e >> 3;
                    float lv = -INFINITY;
                    if (c < R && nl < valid) {
                        const int at = ((c / 8) * 8 + nl) * 8 + (c % 8);
                        float a = buf[at];
                        #pragma unroll
                        for (int s = 1; s < SK; s++) a += buf[s * RB * 64 + at];
                        const uint pos = tile * 8u + uint(nl), orow = tgRows[nl];
                        uint lb, hb; ink2_bound_bits(a, bound[orow], norm[c], lb, hb);
                        lv = lower[lb];
                        const float hv = upper[hb];
                        if (tiles == 1u) tgHi1[c * 8 + nl] = hv;
                        else reinterpret_cast<device coherent(device) float*>(hi8)[size_t(c) * N + pos] = hv;
                    }
                    lv = max(lv, simd_shuffle_xor(lv, 1)); lv = max(lv, simd_shuffle_xor(lv, 2)); lv = max(lv, simd_shuffle_xor(lv, 4));
                    if (nl == 0 && c < R) atomic_fetch_max_explicit(&tgTau[c], ink2_float_to_ord(lv), memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // tiles and isLast[0] are the same for every thread, so the whole threadgroup
            // takes each branch below and reaches its clear; nothing follows either.
            if (tiles == 1u) {
                alignas(16) threadgroup float finTau[RB * 8];
                for (int c = int(tid); c < R; c += NT) {
                    const uint mx = max(tauBits[c], atomic_load_explicit(&tgTau[c], memory_order_relaxed));
                    tauBits[c] = mx;
                    finTau[c] = ink2_read_tau(mx);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    bool keep = false;
                    if (lane < total) {
                        for (int c = 0; c < R; c++) if (tgHi1[c * 8 + int(lane)] >= finTau[c]) { keep = true; break; }
                    }
                    const uint vote = keep ? 1u : 0u;
                    const uint cnt = simd_sum(vote), off = simd_prefix_exclusive_sum(vote);
                    if (keep) list2[off] = tgRows[lane];
                    if (lane == 0u) state[1] = cnt;
                }
                threadgroup_clear_exit(tid, threads_per_threadgroup.x, finTau, buf, tgTau, tgRows, tgHi1);
            } else {
                const uint activeTGs = min(tiles, uint(TILEGROUPS));
                device atomic_uint* tauA = reinterpret_cast<device atomic_uint*>(tauBits);
                for (int c = int(tid); c < R; c += NT) {
                    const uint ord = atomic_load_explicit(&tgTau[c], memory_order_relaxed);
                    if (ord > atomic_load_explicit(&tauA[c], memory_order_relaxed)) {
                        atomic_fetch_max_explicit(&tauA[c], ord, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                alignas(16) threadgroup uint isLast[1];
                alignas(16) threadgroup float finTau[RB * 8];
                alignas(16) threadgroup uint sgBase[SK];
                alignas(16) threadgroup uint runBase[1];
                if (tid == 0u) {
                    device atomic_uint* arr = reinterpret_cast<device atomic_uint*>(state + 2);
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(arr, 1u, memory_order_relaxed);
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    isLast[0] = (prev + 1u == activeTGs) ? 1u : 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (isLast[0] != 0u) {
                    threadgroup_barrier(mem_flags::mem_device);
                    for (int c = int(tid); c < R; c += NT) finTau[c] = ink2_read_tau(atomic_load_explicit(&tauA[c], memory_order_relaxed));
                    if (tid == 0u) runBase[0] = 0u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint blk = 0u; blk < total; blk += uint(NT)) {
                        const uint pos = blk + tid;
                        bool keep = false;
                        if (pos < total) {
                            for (int c = 0; c < R; c++) {
                                if (reinterpret_cast<const device coherent(device) float*>(hi8)[size_t(c) * N + pos] >= finTau[c]) { keep = true; break; }
                            }
                        }
                        const uint vote = keep ? 1u : 0u;
                        const uint sgSum = simd_sum(vote), sgOff = simd_prefix_exclusive_sum(vote);
                        if (lane == 0u) sgBase[sg] = sgSum;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0) {
                            const uint v = lane < uint(SK) ? sgBase[lane] : 0u;
                            const uint p = simd_prefix_exclusive_sum(v), tot = simd_sum(v);
                            if (lane < uint(SK)) sgBase[lane] = runBase[0] + p;
                            if (lane == 0u) runBase[0] += tot;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (keep) list2[sgBase[sg] + sgOff] = list1[pos];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    if (tid == 0u) state[1] = runBase[0];
                }
                threadgroup_clear_exit(
                    tid, threads_per_threadgroup.x, isLast, finTau, sgBase, runBase, buf, tgTau, tgRows,
                    tgHi1);
            }
            """
    }

    /// Fused Stage-3 exact `rowProduct` MMA (`SK`-split, 0-ULP bit-equal) + greedy argmax &
    /// non-finite flag + `countsOut` mirror (eliminates `[R, N]` bf16 `exact` DRAM buffer and
    /// `selectCountsKernel` dispatch; zero-atomic single-TG fast path for `count2 <= 8`).
    private static let exactSelectKernel = nonNAXMetalKernel(
        name: "inkling2_certified_exact_select",
        inputNames: ["x", "w", "table", "list", "state", "liveRows"],
        outputNames: ["token", "flag", "countsOut"],
        source: exactSelectSource,
        header: certifiedHeader,
        mutableInputs: ["state"])

    static var exactSelectSource: String {
        return """
            const uint tg = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const int R_raw = int(x_shape[0]), R = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R_raw) : R_raw;
            constexpr int NT = 32 * SK;
            const uint total = state[1];
            const uint tiles = (total + 7u) / 8u;
            if (tg == 0u && tid < 2u) countsOut[tid] = state[tid];
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (total == 0u) {
                if (tg == 0u) {
                    for (int r = int(tid); r < R_raw; r += NT) { token[r] = (r < R) ? -1 : 0; flag[r] = 0; }
                }
                return;
            }
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (tg >= tiles) return;
            const int cols = RB * 8;
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint sh = uint(fm & 1) * 16u;
            uint xo[2 * RB];
            #pragma unroll
            for (int t = 0; t < RB; t++) {
                xo[2 * t] = uint(min(t * 8 + fn, R - 1) * K);
                xo[2 * t + 1] = uint(min(t * 8 + fn + 1, R - 1) * K);
            }
            alignas(16) threadgroup float buf[SK * RB * 64];
            alignas(16) threadgroup float tgBest[RB * 8];
            alignas(16) threadgroup uint tgIdx[RB * 8];
            alignas(16) threadgroup uint tgNaN[RB * 8];
            alignas(16) threadgroup uint tgRows[8];
            alignas(16) threadgroup uint isLast[1];
            for (int c = int(tid); c < cols; c += NT) { tgBest[c] = -INFINITY; tgIdx[c] = 0xFFFFFFFFu; tgNaN[c] = 0xFFFFFFFFu; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int ks = int(sg);
            threadgroup float* mine = buf + ks * RB * 64;
            for (uint tile = tg; tile < tiles; tile += uint(TILEGROUPS)) {
                const int valid = int(min(8u, total - tile * 8u));
                if (tid < uint(valid)) tgRows[tid] = list[tile * 8u + tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 acc[RB];
                #pragma unroll
                for (int t = 0; t < RB; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                const int wr = min(fm, valid - 1);
                const device T* wrow = w + size_t(tgRows[wr]) * K;
                constexpr int NS = K / 32;
                constexpr int UNR = (RB == 1) ? 4 : 1;
                int s = ks;
                if constexpr (UNR > 1) {
                    for (; s + SK * (UNR - 1) < NS; s += SK * UNR) {
                        uint4 aws[UNR];
                        #pragma unroll
                        for (int u = 0; u < UNR; u++) aws[u] = *((const device uint4*)(wrow + (s + u * SK) * 32 + (fn / 2) * 8));
                        #pragma unroll
                        for (int u = 0; u < UNR; u++) {
                            const uint4 aw = aws[u];
                            simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                            A0.thread_elements()[0] = as_type<T>(ushort(aw.x)); A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                            A1.thread_elements()[0] = as_type<T>(ushort(aw.y)); A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                            A2.thread_elements()[0] = as_type<T>(ushort(aw.z)); A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                            A3.thread_elements()[0] = as_type<T>(ushort(aw.w)); A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                            const int kx = (s + u * SK) * 32 + (fm / 2) * 8;
                            #pragma unroll
                            for (int t = 0; t < RB; t++) {
                                const uint4 ux = *((const device uint4*)(x + xo[2 * t] + kx));
                                const uint4 vx = *((const device uint4*)(x + xo[2 * t + 1] + kx));
                                ink2_mma_b4(acc[t], A0, A1, A2, A3, ux, vx, sh);
                            }
                        }
                    }
                }
                for (; s < NS; s += SK) {
                    const uint4 aw = *((const device uint4*)(wrow + s * 32 + (fn / 2) * 8));
                    simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                    A0.thread_elements()[0] = as_type<T>(ushort(aw.x)); A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                    A1.thread_elements()[0] = as_type<T>(ushort(aw.y)); A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                    A2.thread_elements()[0] = as_type<T>(ushort(aw.z)); A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                    A3.thread_elements()[0] = as_type<T>(ushort(aw.w)); A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                    const int kx = s * 32 + (fm / 2) * 8;
                    #pragma unroll
                    for (int t = 0; t < RB; t++) {
                        const uint4 ux = *((const device uint4*)(x + xo[2 * t] + kx));
                        const uint4 vx = *((const device uint4*)(x + xo[2 * t + 1] + kx));
                        ink2_mma_b4(acc[t], A0, A1, A2, A3, ux, vx, sh);
                    }
                }
                #pragma unroll
                for (int t = 0; t < RB; t++) simdgroup_store(acc[t], mine + t * 64, 8);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int e = int(tid); e < cols * 8; e += NT) {
                    const int nl = e & 7, c = e >> 3;
                    float f = -INFINITY; uint j = 0xFFFFFFFFu, nn = 0xFFFFFFFFu;
                    if (c < R && nl < valid) {
                        const int at = ((c / 8) * 8 + nl) * 8 + (c % 8);
                        float value = buf[at];
                        #pragma unroll
                        for (int sk = 1; sk < SK; sk++) value += buf[sk * RB * 64 + at];
                        const uint ridx = tgRows[nl];
                        const float fv = table[as_type<ushort>(static_cast<T>(value))];
                        if (isnan(fv)) nn = ridx; else { f = fv; j = ridx; }
                    }
                    for (ushort d = 4; d > 0; d >>= 1) {
                        const float of = simd_shuffle_xor(f, d); const uint oj = simd_shuffle_xor(j, d);
                        if (of > f || (of == f && oj < j)) { f = of; j = oj; }
                        nn = min(nn, simd_shuffle_xor(nn, d));
                    }
                    if (nl == 0 && c < R) {
                        if (f > tgBest[c] || (f == tgBest[c] && j < tgIdx[c])) { tgBest[c] = f; tgIdx[c] = j; }
                        tgNaN[c] = min(tgNaN[c], nn);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // tiles and isLast[0] are the same for every thread, so the whole threadgroup
            // takes each branch below and reaches the clear.
            if (tiles == 1u) {
                for (int c = int(tid); c < R_raw; c += NT) {
                    if (c < R) {
                        const bool bad = tgNaN[c] != 0xFFFFFFFFu;
                        token[c] = int(bad ? tgNaN[c] : tgIdx[c]);
                        flag[c] = bad ? 1 : 0;
                    } else { token[c] = 0; flag[c] = 0; }
                }
            } else {
                const uint activeTGs = min(tiles, uint(TILEGROUPS));
                device atomic_ulong* bestA = reinterpret_cast<device atomic_ulong*>(state + 4);
                device atomic_uint* nanA = reinterpret_cast<device atomic_uint*>(state + 132);
                for (int c = int(tid); c < R; c += NT) {
                    if (tgIdx[c] != 0xFFFFFFFFu) {
                        const float f0 = (tgBest[c] == 0.0f) ? 0.0f : tgBest[c];
                        atomic_max_explicit(&bestA[c], (ulong(ink2_float_to_ord(f0)) << 32) | ulong(~tgIdx[c]), memory_order_relaxed);
                    }
                    if (tgNaN[c] != 0xFFFFFFFFu) atomic_fetch_max_explicit(&nanA[c], ~tgNaN[c], memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    device atomic_uint* arr = reinterpret_cast<device atomic_uint*>(state + 3);
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(arr, 1u, memory_order_relaxed);
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    isLast[0] = (prev + 1u == activeTGs) ? 1u : 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (isLast[0] != 0u) {
                    threadgroup_barrier(mem_flags::mem_device);
                    for (int c = int(tid); c < R_raw; c += NT) {
                        if (c < R) {
                            const uint invN = atomic_load_explicit(&nanA[c], memory_order_relaxed);
                            if (invN != 0u) { token[c] = int(~invN); flag[c] = 1; }
                            else {
                                const ulong key = reinterpret_cast<const device coherent(device) ulong*>(state + 4)[c];
                                token[c] = (key != 0ull) ? int(~uint(key & 0xFFFFFFFFull)) : -1;
                                flag[c] = 0;
                            }
                        } else { token[c] = 0; flag[c] = 0; }
                    }
                }
            }
            threadgroup_clear_exit(tid, threads_per_threadgroup.x, buf, tgBest, tgIdx, tgNaN, tgRows, isLast);
            """
    }

    /// Single-launch adaptive Stage-2 + Stage-3 exact select (`R <= 8`, `RB = 1`, `SK`-split,
    /// `52 GPR / 0 B spill` on `applegpu_g17s` & `g15d`): when `count1 <= 64` (99%+ of decode rounds
    /// after `exactTauFast`), skips int8 Stage-2 entirely and runs exact BF16 MMA + argmax directly
    /// (cutting `greedy()` from 6 -> 5 launches and removing `hi8`/`list2` allocations); when
    /// `count1 > 64`, performs inline per-tile int8 screening before exact BF16 MMA with zero
    /// intermediate DRAM writes and 0-ULP certified exact parity.
    private static let adaptiveExactSelectKernel = nonNAXMetalKernel(
        name: "inkling2_certified_adaptive_exact_select",
        inputNames: [
            "x", "w", "table", "list1", "state", "codes8", "scales8", "bound8", "norm", "upper",
            "tau1", "liveRows",
        ],
        outputNames: ["token", "flag", "countsOut"],
        source: adaptiveExactSelectSource,
        header: certifiedHeader,
        mutableInputs: ["state"])

    static var adaptiveExactSelectSource: String {
        return """
            const uint tg = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const int R_raw = int(x_shape[0]), R = HAS_LIVE_ROWS ? min(max(liveRows[0], 1), R_raw) : R_raw;
            constexpr int NT = 32 * SK, S2_THRESH = 64;
            const uint total = state[0];
            const uint tiles = (total + 7u) / 8u;
            if (tg == 0u && tid == 0u) countsOut[0] = total;
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (total == 0u) {
                if (tg == 0u) {
                    if (tid == 0u) countsOut[1] = 0u;
                    for (int r = int(tid); r < R_raw; r += NT) {
                        if (r < R) {
                            if constexpr (PRE_SEED) {
                                const uint pIdx = state[160u + uint(r)];
                                token[r] = (pIdx != 0xFFFFFFFFu) ? int(pIdx) : -1;
                            } else { token[r] = -1; }
                        } else { token[r] = 0; }
                        flag[r] = 0;
                    }
                }
                return;
            }
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (tg >= tiles) return;
            const bool useStage2 = total > uint(S2_THRESH);
            const int qid = int(lane) / 4;
            const int fm = (qid & 4) + ((int(lane) / 2) % 4);
            const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
            const uint q = uint(fn >> 1), sh = uint(fm & 1) * 16u;
            const uint xo0 = uint(min(fn, R - 1) * K), xo1 = uint(min(fn + 1, R - 1) * K);
            alignas(16) threadgroup float buf[SK * 64];
            alignas(16) threadgroup float tgBest[8];
            alignas(16) threadgroup float tauF[8];
            alignas(16) threadgroup uint tgIdx[8];
            alignas(16) threadgroup uint tgNaN[8];
            alignas(16) threadgroup uint tgRows[8];
            alignas(16) threadgroup uint keepMaskTG[1];
            alignas(16) threadgroup uint isLast[1];
            if (int(tid) < 8) {
                if constexpr (PRE_SEED) {
                    const uint pIdx = (int(tid) < R) ? state[160u + tid] : 0xFFFFFFFFu;
                    tgBest[tid] = (pIdx != 0xFFFFFFFFu) ? as_type<float>(state[168u + tid]) : -INFINITY;
                    tgIdx[tid] = pIdx;
                } else {
                    tgBest[tid] = -INFINITY; tgIdx[tid] = 0xFFFFFFFFu;
                }
                tgNaN[tid] = 0xFFFFFFFFu;
                if (int(tid) < R) tauF[tid] = ink2_read_tau(tau1[tid]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int ks = int(sg);
            threadgroup float* mine = buf + ks * 64;
            uint evalCount = 0u;
            for (uint tile = tg; tile < tiles; tile += uint(TILEGROUPS)) {
                const int valid = int(min(8u, total - tile * 8u));
                if (tid < uint(valid)) tgRows[tid] = list1[tile * 8u + tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint row = tgRows[min(fm, valid - 1)];
                if (useStage2) {
                    simdgroup_float8x8 acc8 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    #pragma clang loop unroll(disable)
                    for (int grp = ks; grp < K / 64; grp += SK) {
                        const float sc = float(scales8[size_t(row) * (K / 64) + grp]);
                        simdgroup_float8x8 part0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        #pragma clang loop unroll(disable)
                        for (int half_ = 0; half_ < 2; half_++) {
                            const int kx = (grp * 2 + half_) * 32 + (fm / 2) * 8;
                            const uint2 u = ((const device uint2*)codes8)[size_t(row) * (K / 8) + (grp * 2 + half_) * 4 + q];
                            const char4 c0 = as_type<char4>(u.x), c1 = as_type<char4>(u.y);
                            simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                            A0.thread_elements()[0] = static_cast<T>(c0.x); A0.thread_elements()[1] = static_cast<T>(c0.y);
                            A1.thread_elements()[0] = static_cast<T>(c0.z); A1.thread_elements()[1] = static_cast<T>(c0.w);
                            A2.thread_elements()[0] = static_cast<T>(c1.x); A2.thread_elements()[1] = static_cast<T>(c1.y);
                            A3.thread_elements()[0] = static_cast<T>(c1.z); A3.thread_elements()[1] = static_cast<T>(c1.w);
                            ink2_mma_b4(part0, A0, A1, A2, A3, *((const device uint4*)(x + xo0 + kx)), *((const device uint4*)(x + xo1 + kx)), sh);
                        }
                        acc8.thread_elements()[0] = fma(sc, part0.thread_elements()[0], acc8.thread_elements()[0]);
                        acc8.thread_elements()[1] = fma(sc, part0.thread_elements()[1], acc8.thread_elements()[1]);
                    }
                    simdgroup_store(acc8, mine, 8);
                    if (tid == 0u) keepMaskTG[0] = 0u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int e = int(tid); e < 64; e += NT) {
                        const int nl = e & 7, c = e >> 3;
                        bool keep = false;
                        if (c < R && nl < valid) {
                            const int at = nl * 8 + c; float a = buf[at];
                            #pragma unroll
                            for (int s = 1; s < SK; s++) a += buf[s * 64 + at];
                            uint lb, hb; ink2_bound_bits(a, bound8[tgRows[nl]], norm[c], lb, hb);
                            const float hv = upper[hb];
                            if (isnan(hv) || hv >= tauF[c]) keep = true;
                        }
                        if (simd_or(keep ? 1u : 0u) != 0u && lane == 0u) {
                            atomic_fetch_or_explicit(reinterpret_cast<threadgroup atomic_uint*>(keepMaskTG), 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (keepMaskTG[0] == 0u) continue;
                }
                evalCount += uint(valid);
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                const device T* wrow = w + size_t(row) * K;
                constexpr int NS = K / 32, UNR = SLIM_UNR ? 2 : ((SK <= 2) ? 6 : 4);
                int s = ks;
                #pragma clang loop unroll(disable)
                for (; s + SK * (UNR - 1) < NS; s += SK * UNR) {
                    uint4 aws[UNR];
                    #pragma unroll
                    for (int u = 0; u < UNR; u++) aws[u] = *((const device uint4*)(wrow + (s + u * SK) * 32 + (fn / 2) * 8));
                    #pragma unroll
                    for (int u = 0; u < UNR; u++) {
                        const uint4 aw = aws[u];
                        simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                        A0.thread_elements()[0] = as_type<T>(ushort(aw.x)); A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                        A1.thread_elements()[0] = as_type<T>(ushort(aw.y)); A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                        A2.thread_elements()[0] = as_type<T>(ushort(aw.z)); A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                        A3.thread_elements()[0] = as_type<T>(ushort(aw.w)); A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                        const int kx = (s + u * SK) * 32 + (fm / 2) * 8;
                        ink2_mma_b4(acc, A0, A1, A2, A3, *((const device uint4*)(x + xo0 + kx)), *((const device uint4*)(x + xo1 + kx)), sh);
                    }
                }
                for (; s < NS; s += SK) {
                    const uint4 aw = *((const device uint4*)(wrow + s * 32 + (fn / 2) * 8));
                    simdgroup_matrix<T, 8, 8> A0, A1, A2, A3;
                    A0.thread_elements()[0] = as_type<T>(ushort(aw.x)); A0.thread_elements()[1] = as_type<T>(ushort(aw.x >> 16));
                    A1.thread_elements()[0] = as_type<T>(ushort(aw.y)); A1.thread_elements()[1] = as_type<T>(ushort(aw.y >> 16));
                    A2.thread_elements()[0] = as_type<T>(ushort(aw.z)); A2.thread_elements()[1] = as_type<T>(ushort(aw.z >> 16));
                    A3.thread_elements()[0] = as_type<T>(ushort(aw.w)); A3.thread_elements()[1] = as_type<T>(ushort(aw.w >> 16));
                    const int kx = s * 32 + (fm / 2) * 8;
                    ink2_mma_b4(acc, A0, A1, A2, A3, *((const device uint4*)(x + xo0 + kx)), *((const device uint4*)(x + xo1 + kx)), sh);
                }
                simdgroup_store(acc, mine, 8);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int e = int(tid); e < 64; e += NT) {
                    const int nl = e & 7, c = e >> 3;
                    float f = -INFINITY; uint j = 0xFFFFFFFFu, nn = 0xFFFFFFFFu;
                    if (c < R && nl < valid) {
                        const int at = nl * 8 + c; float value = buf[at];
                        #pragma unroll
                        for (int sk = 1; sk < SK; sk++) value += buf[sk * 64 + at];
                        const uint ridx = tgRows[nl];
                        const float fv = table[as_type<ushort>(static_cast<bfloat>(value))];
                        if (isnan(fv)) nn = ridx; else { f = fv; j = ridx; }
                    }
                    for (ushort d = 4; d > 0; d >>= 1) {
                        const float of = simd_shuffle_xor(f, d); const uint oj = simd_shuffle_xor(j, d);
                        if (of > f || (of == f && oj < j)) { f = of; j = oj; }
                        nn = min(nn, simd_shuffle_xor(nn, d));
                    }
                    if (nl == 0 && c < R) {
                        if (f > tgBest[c] || (f == tgBest[c] && j < tgIdx[c])) { tgBest[c] = f; tgIdx[c] = j; }
                        tgNaN[c] = min(tgNaN[c], nn);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // tiles and isLast[0] are the same for every thread, so the whole threadgroup
            // takes each branch below and reaches the clear.
            if (tiles == 1u) {
                if (tid == 0u) countsOut[1] = evalCount;
                for (int c = int(tid); c < R_raw; c += NT) {
                    if (c < R) {
                        const bool bad = tgNaN[c] != 0xFFFFFFFFu;
                        token[c] = int(bad ? tgNaN[c] : tgIdx[c]);
                        flag[c] = bad ? 1 : 0;
                    } else { token[c] = 0; flag[c] = 0; }
                }
            } else {
                const uint activeTGs = min(tiles, uint(TILEGROUPS));
                device atomic_ulong* bestA = reinterpret_cast<device atomic_ulong*>(state + 4);
                device atomic_uint* nanA = reinterpret_cast<device atomic_uint*>(state + 132);
                if (tid == 0u && evalCount > 0u) {
                    atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(state + 1), evalCount, memory_order_relaxed);
                }
                for (int c = int(tid); c < R; c += NT) {
                    if (tgIdx[c] != 0xFFFFFFFFu) {
                        const float f0 = (tgBest[c] == 0.0f) ? 0.0f : tgBest[c];
                        atomic_max_explicit(&bestA[c], (ulong(ink2_float_to_ord(f0)) << 32) | ulong(~tgIdx[c]), memory_order_relaxed);
                    }
                    if (tgNaN[c] != 0xFFFFFFFFu) atomic_fetch_max_explicit(&nanA[c], ~tgNaN[c], memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    device atomic_uint* arr = reinterpret_cast<device atomic_uint*>(state + 3);
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(arr, 1u, memory_order_relaxed);
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    isLast[0] = (prev + 1u == activeTGs) ? 1u : 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (isLast[0] != 0u) {
                    threadgroup_barrier(mem_flags::mem_device);
                    if (tid == 0u) countsOut[1] = atomic_load_explicit(reinterpret_cast<device atomic_uint*>(state + 1), memory_order_relaxed);
                    for (int c = int(tid); c < R_raw; c += NT) {
                        if (c < R) {
                            const uint invN = atomic_load_explicit(&nanA[c], memory_order_relaxed);
                            if (invN != 0u) { token[c] = int(~invN); flag[c] = 1; }
                            else {
                                const ulong key = reinterpret_cast<const device coherent(device) ulong*>(state + 4)[c];
                                token[c] = (key != 0ull) ? int(~uint(key & 0xFFFFFFFFull)) : -1;
                                flag[c] = 0;
                            }
                        } else { token[c] = 0; flag[c] = 0; }
                    }
                }
            }
            threadgroup_clear_exit(
                tid, threads_per_threadgroup.x, buf, tgBest, tauF, tgIdx, tgNaN, tgRows, keepMaskTG,
                isLast);
            """
    }

    /// Greedy variant that also mirrors `count[0..1]` into `countsOut` (kills `concatenated` dispatch).
    private static let selectCountsKernel = nonNAXMetalKernel(
        name: "inkling2_certified_select_counts",
        inputNames: ["logits", "table", "list", "count", "liveRows"],
        outputNames: ["token", "flag", "countsOut"],
        source:
            "if (threadgroup_position_in_grid.x == 0u && thread_index_in_threadgroup < 2u) countsOut[thread_index_in_threadgroup] = count[thread_index_in_threadgroup];\n"
            + selectBody,
        header: Inkling2Scratch.metalSource)

    private static let lut4DSS256Base64 =
        "eDKiMUMzkzHqMFEyWDKuODY5NTK+MdswzjInOa0wIDIaMbA3YzfwM683zTMxMn03NTAgM/Q5jjP+NvgwVTnmM645gzhTMa4yWjirODI45jGqMYk4DjPwORoylzEFOak5lDomMzY4TTKoN/E5qjNiN7A3+TE+M0Q7hTlRMDY46zhgOyAzrjEiOF4yXzmfOeE3EzHYO5cyAzimN/M2IzliOQgzrztoOGQxCTGaMnsydjwEOVE4STF2OlY3YDhcO/UxVDFEM5k8rjFdNnI80DH8Mb48FTJdMx0yHTq2OwszbjEnOy04CTgsOQs7EjKmOxcynDF2Oh08vjGQPBw5bDL1Mvky+DOkPLQ4zzGROCo6YzttN5Y7MjKkOrQxPTsCOOs6BDwqOfk4XDKGO9EydTKBO3A57DEVPAI5ZTgJNPU8kTOLOSQ8TTm4MtgzkjLVOAM9zjMWOQwz+jwNOv04iDvTN4Axkj2MNNQyZzuOOxE0YziDOlQzADkQPH4zozy9OSw4jTglOT44bjwyOaA7gjmhOVYxpDFjPBU8hzwEM306mTj9Mxg6mDwQOVk9GDSLORoylDiYMqQ7OzwDOYQySjOaPfg4JT1QNNM4Xzy+Ocsy4TqTPdQ3XjJQOIM9OzEGNds5qTKvPCEzdTwAOac7qDw6MxY0Sz2OO6MxBzP4OAc+PzRYPL44czxxMnoz9T1LMqo51jycPBA1ozJNO/s4djIxPQQ6JTwiNHY8Tz0WORg58zioNBUysD4XNJU5TTkoPOs7ODIjOVE6kD0KM0s0nzLJPqQ6Cj4kMg00+jgRPsU40jInO1sy9z03NPAzkDgaPVA80DPLPHo6FTyyPFwyQjQ/PX4+zzmxM2ozVTxlPFY7CDQbP18z7TJoMzQ5ZDPbPU07bjqkONQ9xzgRPTg0CDpxPGQ6pjKWOSA++zJZPbU8bThCM7c79TNkPrc5uj2iOvY4XD2uPDoyaTlEM3c+3jhqOhk8LjvQOZU8vjx8OjQ82DmYPBA0MD2FOk4zuDPZPqQ6ajVDM5Q8Ez53NXM8PTmvPSc5+TiVNc8+izIYPwY6YDQFPns4JTRbPHU0nj9RM3o0PT5nO645SjMqP740wDk+NGQ0FjRqOUE/1T2ZMxk9ijQwOU48hT2GOXIzsTxPPhwzPjRbPB09PzzEPCA9KTkeOm05IzrjPj8z9TkUPlw0RTyMORs5ozsdPkc0IToQP785nz9lNNs07DmqPiM09DsdOuo5Jj7vPHkzkDyYO+s9DzVjOnc8yDOLPnY9aTyWNNY8LjqNP1c0gjk2PE80CD2fPZs0Zj5DNL89iTnwPcI6xDwePU0+Uzo5NPQ+xTrMORo6Yz3HPiU0UDWIPpQ63zxRNPg83jXCMiw/cj+UO40yLzo4NcI0WED9NBA9kjl6OUw+bTwbNa0/jDNUO6w7hj29POw+WTIRNJ89FTQXOws6sD9JPyo91DQ2NGk03jk/M0FA0zTGO/Q8fT77M3MzuD4HPjc8oz33PCc68TXYObw+Qj34OpMz8T+mORE6NDTPNEJAHz42OhQ81Dw+OgdArzrPNMU0Ez/VPB87QDQfQBY0OjwdNE4/7T0jNNY/fDgKOHs8mTSZPRQ/9TlvQCs6vTXVNLQ8qjOZOqw/PDTKNZ88J0DTO1xAqDRvNLs6Aj0AO7w+BjSDO21AYzQcNkFA9TkvOy80JDOWN8xAzEBVM6E2njVUQPw1dzxfNCQ/9zMTO9M9ujtPOrY/nDvsPGw/nTNpPO06uDR+P4c9gz5IOjA+hzqlOsA9dD8hNSk1rz3/NBJAKz8NNeQ+BzU1NfhA0DQhNiw0ET/ROok+wj6BPW88azoRP2k+YzYLO9A9Lz7xPUw0QD4wNB4/QDwkQOU80zsmNMs9qT3vOqg9uTSoNrFAMzzjNPY9WD64PTE6GTcvPrI/GTTLQAc8vDShOyo6iztDQOI9Fj2qNAc/rT3RO+M/MDW+PAZAgTqAO3g/BDpoNdI+iDoLQOk9DjiUPb86FD4pPjA8DzzUNItAAztsOthAjzWmO00/mzQSP6s7Bz+VPfY8YUCqND09xzunP/Y/3zUgNepAODR8Ngo9dDYcPNo5A0HkNsc8rED4O9s6QjQNPP5AazbDOxZArz6kQMA87jSJPM9AtjrYO+w60jzVPZk/CzwRPrA1ijXWQDE+7DXMQEQ3qDe3NKxBWjZ6O0o9bz5XP2U+ekALPJQ2yzhUQcI1jzz+PmI1jT3XPyJBxz1JNnU1SDVqPVw9k0D2Oz1AszqwPqA1JjhWNNpBlDYNP8VAkDWVO19BEzyfNfFB5zdzNX44szUfQag82zxfNc42IT5NQUI9jkHSNLI3UUC+PIk/OjaiNiVAB0CgPO0/OjyqPHU/VjalNppALkAWNuZAZjbBPwE7WDZ6QTw9gkCVNfM3b0D+P54/0zeKPuZBXTi9PCY2tz0FNzNABkAQPcM+rDuwQM5Axj5MPFw89D5fOfBAAj1lNX9BST8aN983KD/ONoRBm0DFP7k9ozZHPLE49TZAQhNBbDZNQNw3/T1SQeU1qj1EPa5ACUBPN5BBYjo/OOE+AT46PlJBIzgGOLBCwjjAN2w2eTyCQpg5Oj/NPv8/Iz6TPoc2mDzNQQBAhz2cNxZBzT0vN1hCUjiFOOg9VUE0PxY3sUBBPltADUEEPO0/Lz36QPlA9DanOZo8OjxVP2ZB0EEtNrw9Yz6OPWJBtz3JPQw3ETpQPA1D1kKiPYQ4lzo="

    private static func makeRegularDecoder(lut: String, param: String) -> String {
        """
        IA void ink2_u4d(\(param)uint W, uint S, thread half4& h0, thread half4& h1, thread half4& h2, thread half4& h3) {
        uchar4 ib=as_type<uchar4>(W); uint s=S&0xFFFFu;
        h0=as_type<half4>(as_type<uint2>(\(lut)[ib.x])^uint2(((s&3u)*0x40008000u)&0x80008000u,((s>>2u)*0x40008000u)&0x80008000u));
        h1=as_type<half4>(as_type<uint2>(\(lut)[ib.y])^uint2(((s>>4u)*0x40008000u)&0x80008000u,((s>>6u)*0x40008000u)&0x80008000u));
        h2=as_type<half4>(as_type<uint2>(\(lut)[ib.z])^uint2(((s>>8u)*0x40008000u)&0x80008000u,((s>>10u)*0x40008000u)&0x80008000u));
        h3=as_type<half4>(as_type<uint2>(\(lut)[ib.w])^uint2(((s>>12u)*0x40008000u)&0x80008000u,((s>>14u)*0x40008000u)&0x80008000u));
        }
        """
    }

    private static let naxRegularDecoder = makeRegularDecoder(lut: "INK2_4D_LUT", param: "")
    private static let naxTgLutDecoder =
        naxRegularDecoder + "\n"
        + makeRegularDecoder(lut: "lut", param: "threadgroup const ulong* lut, ")

    private static let naxH256Header = makeNaxHeader(naxRegularDecoder)

    private static func makeNaxHeader(_ decoder: String) -> String {
        let raw = Data(base64Encoded: lut4DSS256Base64)!
        let lutEntries = raw.withUnsafeBytes { buf -> String in
            let p = buf.bindMemory(to: UInt64.self)
            return (0 ..< 256).map { String(format: "0x%016llxull", p[$0]) }.joined(separator: ",")
        }
        return """
            #include <metal_tensor>
            #include <metal_cooperative_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            using namespace metal; using namespace mpp::tensor_ops;
            #define IA static inline __attribute__((always_inline))
            #define TGB threadgroup_barrier(mem_flags::mem_threadgroup)
            #define MOR memory_order_relaxed
            #define A32(p) reinterpret_cast<device atomic_uint*>(p)
            #define A64(p) reinterpret_cast<device atomic_ulong*>(p)
            #define SXX simd_shuffle_xor
            static constant ulong INK2_4D_LUT[256] = { \(lutEntries) };
            IA float ink2_rsgn(uint k) { return (((k*2654435761u)^(k>>3u))&1u)?-1.0f:1.0f; }
            IA float4 ink2_rsgn4(uint k) { return float4(ink2_rsgn(k),ink2_rsgn(k+1u),ink2_rsgn(k+2u),ink2_rsgn(k+3u)); }
            \(decoder)
            IA void ink2_fwht256(thread float (&v)[8], uint lane) {
            #define IBF(a,b) { float t=(a); (a)=t+(b); (b)=t-(b); }
            IBF(v[0],v[1]); IBF(v[2],v[3]); IBF(v[4],v[5]); IBF(v[6],v[7]);
            IBF(v[0],v[2]); IBF(v[1],v[3]); IBF(v[4],v[6]); IBF(v[5],v[7]);
            IBF(v[0],v[4]); IBF(v[1],v[5]); IBF(v[2],v[6]); IBF(v[3],v[7]);
            #undef IBF
            #pragma unroll
            for (ushort d=1u;d<=16u;d<<=1u) { bool hi=(lane&d)!=0u; for (int j=0;j<8;++j) { float o=SXX(v[j],d); v[j]=hi?(o-v[j]):(v[j]+o); } }
            for (int j=0;j<8;++j) v[j]*=0.0625f;
            }
            IA float ink2_sum8(float v) { v+=SXX(v,1u); v+=SXX(v,2u); return v+SXX(v,4u); }
            IA half ink2_f16c(float v) {
            if (isnan(v)||isinf(v)||v>60000.0f) return as_type<half>(ushort(0x7C00u));
            if (v<=0.0f) return 0.0h;
            half h=half(v); return float(h)<v?as_type<half>(ushort(as_type<ushort>(h)+1u)):h;
            }
            """ + "\n" + certifiedHeader + """
                template <int K, int SK>
                IA void ink2_nax_mma_row(const device bfloat* wrow, const device bfloat* x0, const device bfloat* x1, threadgroup float* mine, int ks, int fm, int fn, uint sh) {
                simdgroup_float8x8 acc=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                constexpr int NS = K / 32, UNR = (SK <= 2) ? 6 : 4;
                int s = ks;
                #pragma clang loop unroll(disable)
                for (; s + SK * (UNR - 1) < NS; s += SK * UNR) {
                uint4 aws[UNR];
                #pragma unroll
                for (int u = 0; u < UNR; ++u) aws[u] = *((const device uint4*)(wrow + (s + u * SK) * 32 + (fn / 2) * 8));
                #pragma unroll
                for (int u = 0; u < UNR; ++u) {
                const uint4 aw = aws[u];
                simdgroup_matrix<bfloat,8,8> A0,A1,A2,A3;
                A0.thread_elements()[0]=as_type<bfloat>(ushort(aw.x)); A0.thread_elements()[1]=as_type<bfloat>(ushort(aw.x>>16));
                A1.thread_elements()[0]=as_type<bfloat>(ushort(aw.y)); A1.thread_elements()[1]=as_type<bfloat>(ushort(aw.y>>16));
                A2.thread_elements()[0]=as_type<bfloat>(ushort(aw.z)); A2.thread_elements()[1]=as_type<bfloat>(ushort(aw.z>>16));
                A3.thread_elements()[0]=as_type<bfloat>(ushort(aw.w)); A3.thread_elements()[1]=as_type<bfloat>(ushort(aw.w>>16));
                int kx = (s + u * SK) * 32 + (fm / 2) * 8;
                ink2_mma_b4(acc,A0,A1,A2,A3,*((const device uint4*)(x0+kx)),*((const device uint4*)(x1+kx)),sh);
                }
                }
                for (; s < NS; s += SK) {
                uint4 aw=*((const device uint4*)(wrow+s*32+(fn/2)*8));
                simdgroup_matrix<bfloat,8,8> A0,A1,A2,A3;
                A0.thread_elements()[0]=as_type<bfloat>(ushort(aw.x)); A0.thread_elements()[1]=as_type<bfloat>(ushort(aw.x>>16));
                A1.thread_elements()[0]=as_type<bfloat>(ushort(aw.y)); A1.thread_elements()[1]=as_type<bfloat>(ushort(aw.y>>16));
                A2.thread_elements()[0]=as_type<bfloat>(ushort(aw.z)); A2.thread_elements()[1]=as_type<bfloat>(ushort(aw.z>>16));
                A3.thread_elements()[0]=as_type<bfloat>(ushort(aw.w)); A3.thread_elements()[1]=as_type<bfloat>(ushort(aw.w>>16));
                int kx=s*32+(fm/2)*8;
                ink2_mma_b4(acc,A0,A1,A2,A3,*((const device uint4*)(x0+kx)),*((const device uint4*)(x1+kx)),sh);
                }
                simdgroup_store(acc,mine,8);
                }
                template <int K, int SK>
                IA void ink2_nax_eval8(const device bfloat* w, const device bfloat* xr, const device float* table,
                threadgroup uint* tgRows, threadgroup float* buf, int valid, uint sg, uint lane, int fm, int fn, uint sh,
                thread float& best, thread uint& bIdx, thread uint& fNaN) {
                if (int(sg)<SK) ink2_nax_mma_row<K,SK>(w+size_t(tgRows[min(fm,valid-1)])*K,xr,xr,buf+int(sg)*64,int(sg),fm,fn,sh);
                TGB;
                if (sg==0u) {
                float f=-INFINITY; uint j=0xFFFFFFFFu, nn=0xFFFFFFFFu;
                if (int(lane)<valid) { float v=buf[lane*8u]; for (int s=1;s<SK;++s) v+=buf[s*64+lane*8u]; uint ri=tgRows[lane]; float fv=table[as_type<ushort>(static_cast<bfloat>(v))]; if (isnan(fv)) nn=ri; else { f=fv; j=ri; } }
                for (ushort d=4;d>0;d>>=1) { float of=SXX(f,d); uint oj=SXX(j,d); if (of>f||(of==f&&oj<j)) { f=of; j=oj; } nn=min(nn,SXX(nn,d)); }
                if (lane==0u) { if (f>best||(f==best&&j<bIdx)) { best=f; bIdx=j; } fNaN=min(fNaN,nn); }
                }
                TGB;
                }
                IA uint ink2_nax_minhb(float tau, const device float* up, threadgroup uint* tgM, uint tid, uint sg, uint lane) {
                uint o0=0x007Fu+tid*256u, b=simd_min((o0<0xFF81u&&up[ink2_ord_to_bf16(o0)]>=tau)?tid:256u);
                if (lane==0u) tgM[sg]=b; TGB;
                if (sg==0u) { uint mb=simd_min(lane<8u?tgM[lane]:256u); if (lane==0u) tgM[0]=mb; }
                TGB;
                uint b0=tgM[0]; if (b0==0u) return 0x007Fu;
                uint o1=0x007Fu+(b0-1u)*256u+1u+tid, c=simd_min((o1<0xFF81u&&up[ink2_ord_to_bf16(o1)]>=tau)?o1:0xFF81u);
                if (lane==0u) tgM[sg]=c; TGB;
                if (sg==0u) { uint mc=simd_min(lane<8u?tgM[lane]:0xFF81u); if (lane==0u) tgM[0]=mc; }
                TGB; return tgM[0];
                }
                IA ushort ink2_nax_s1_row(uint ri, uint r, float dotVal, float xS, float wb, float xN, float xf, float4 xq,
                bool hs, uint st, uint mh, const device half* rowScale, const device half4* rn4,
                device uint* meta, device uint* rowCand1, thread uint& bl, thread ulong& bp, uint rc1Cap = 512u) {
                float rsc=float(rowScale[ri]), ai=fma(dotVal*xS,rsc,wb); half4 rn=rn4[ri];
                float err=(isfinite(xN)&&!any(isnan(rn))&&!any(isinf(rn)))?fma(xf,rsc,dot(float4(rn),xq)):INFINITY;
                uint lb,hb; ink2_bound_bits(ai,err,isfinite(err)?1.0f:INFINITY,lb,hb);
                uint lo=ink2_bf16_to_ord(lb), ho=ink2_bf16_to_ord(hb); bl=max(bl,lo);
                uint oa=ink2_float_to_ord(ai); if (oa!=0u) bp=max(bp,(ulong(oa)<<32)|ulong(ri));
                if (hs&&ri!=st&&ho>=mh&&atomic_load_explicit(A32(meta+40u+r),MOR)==0u) {
                uint sl=atomic_fetch_add_explicit(A32(meta+32u+r),1u,MOR);
                if (sl<rc1Cap) rowCand1[r*512u+sl]=ri; else atomic_store_explicit(A32(meta+40u+r),1u,MOR);
                }
                return ushort(ho);
                }
                IA void ink2_nax_s1_commit(uint ml, ulong bp, uint lane, const device float* lower, device uint* meta) {
                float lf=ml!=0u?lower[ink2_ord_to_bf16(ml)]:0.0f; if (lf==0.0f) lf=0.0f;
                uint mx=ml!=0u?ink2_float_to_ord(lf):0u;
                if (mx>atomic_load_explicit(A32(meta)+lane,MOR)) atomic_fetch_max_explicit(A32(meta)+lane,mx,MOR);
                if (bp>reinterpret_cast<const device ulong*>(meta+48u)[lane]) atomic_max_explicit(A64(meta+48u)+lane,bp,MOR);
                }
                """
    }

    private static let naxBuildH256Kernel = MLXFast.metalKernel(
        name: "inkling2_certified_nax_build_h256",
        inputNames: ["w", "wBar", "wbQNorm"],
        outputNames: ["pack4d", "rowScale", "rnorm4"],
        source: naxBuildH256Source,
        header: naxH256Header)

    static var naxBuildH256Source: String {
        return """
            const uint n32=threadgroup_position_in_grid.x, tid=thread_index_in_threadgroup, sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup, row0=n32*32u;
            constexpr uint nb256=uint(K)>>8u, nblk=uint(K)>>6u, qSize=nblk>>2u;
            constexpr auto desc=matmul2d_descriptor(8,32,64,false,true,true,matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc,execution_simdgroup> op; auto wCT=op.get_right_input_cooperative_tensor<half,half,float>();
            alignas(16) threadgroup half4 tgLut[256]; alignas(16) threadgroup float tgN2[256]; alignas(16) threadgroup float tgAcc[32][12];
            alignas(16) threadgroup uchar tgI[32][64]; alignas(16) threadgroup uchar tgS[32][64];
            alignas(16) threadgroup half tgSc[32]; alignas(16) threadgroup uint tgBad[32];
            { half4 l0=as_type<half4>(INK2_4D_LUT[tid]), l1=as_type<half4>(INK2_4D_LUT[tid+128u]);
              tgLut[tid]=l0; tgN2[tid]=0.5f*dot(float4(l0),float4(l0)); tgLut[tid+128u]=l1; tgN2[tid+128u]=0.5f*dot(float4(l1),float4(l1));
              for (uint i=tid;i<384u;i+=128u) tgAcc[i/12u][i%12u]=0.0f; }
            TGB;
            const device float4* wb4=(const device float4*)wBar;
            for (uint rr=0u;rr<8u;++rr) {
              uint rLoc=sg*8u+rr, myR=row0+rLoc; float ss=0.0f; uint bad=0u;
              if (myR<uint(N)) {
                const device uint4* rw4=(const device uint4*)(w+ulong(myR)*uint(K));
                for (uint b=0u;b<nb256;++b) {
                  uint k8=b*32u+lane; float4 f0,f1; ink2_u4_bf16(rw4[k8],f0,f1);
                  if (any(isnan(f0))||any(isinf(f0))||any(isnan(f1))||any(isinf(f1))) bad=1u;
                  float4 d0=f0-wb4[k8*2u], d1=f1-wb4[k8*2u+1u]; ss+=dot(d0,d0)+dot(d1,d1);
                }
                ss=simd_sum(ss); bad=simd_or(bad);
              }
              if (lane==0u) {
                tgBad[rLoc]=bad;
                if (myR<uint(N)&&bad==0u&&ss>0.0f&&isfinite(ss)) { half h=half(max(sqrt(ss/float(K)),1e-6f)); tgSc[rLoc]=(float(h)>0.0f&&isfinite(float(h)))?h:0.0h; }
                else tgSc[rLoc]=0.0h;
              }
            }
            TGB;
            device uint4* dstBase=(device uint4*)pack4d+ulong(n32)*(ulong(nblk)*48ul);
            for (uint b=0u;b<nb256;++b) {
              uint k8=b*32u+lane, k0=k8*8u; float4 wb0=wb4[k8*2u], wb1=wb4[k8*2u+1u], rs0=ink2_rsgn4(k0), rs1=ink2_rsgn4(k0+4u);
              for (uint rr=0u;rr<8u;++rr) {
                uint rLoc=sg*8u+rr, myR=row0+rLoc;
                if (myR<uint(N)&&tgBad[rLoc]==0u) {
                  float4 f0,f1; ink2_u4_bf16(((const device uint4*)(w+ulong(myR)*uint(K)))[k8],f0,f1);
                  float4 c0=(f0-wb0)*rs0, c1=(f1-wb1)*rs1;
                  float v[8]={c0.x,c0.y,c0.z,c0.w,c1.x,c1.y,c1.z,c1.w}; ink2_fwht256(v,lane);
                  float sc=float(tgSc[rLoc]), inv=(sc>0.0f)?(1.0f/sc):0.0f, r2=0.0f, q2=0.0f, w2=0.0f;
                  #pragma unroll
                  for (uint p=0u;p<2u;++p) {
                    float4 vf(v[p*4u],v[p*4u+1u],v[p*4u+2u],v[p*4u+3u]);
                    uchar sb=(vf.x<0?1u:0u)|(vf.y<0?2u:0u)|(vf.z<0?4u:0u)|(vf.w<0?8u:0u);
                    float4 af=fabs(vf)*inv; uint bc=0u; float bs=-INFINITY;
                    if (sc>0.0f) for (uint ci=0u;ci<256u;++ci) { float s4=dot(af,float4(tgLut[ci]))-tgN2[ci]; if (s4>bs) { bs=s4; bc=ci; } }
                    tgI[rLoc][lane*2u+p]=uchar(bc); tgS[rLoc][lane*2u+p]=sb;
                    float4 qf=float4(as_type<half4>(as_type<uint2>(tgLut[bc])^uint2(((uint(sb)&3u)*0x40008000u)&0x80008000u,((uint(sb)>>2u)*0x40008000u)&0x80008000u)))*sc, df=vf-qf;
                    r2+=dot(df,df); q2+=dot(qf,qf); w2+=dot(vf,vf);
                  }
                  r2=ink2_sum8(r2); q2=ink2_sum8(q2); w2=ink2_sum8(w2);
                  for (uint sub=0u;sub<4u;++sub) {
                    float rs=simd_shuffle(r2,ushort(sub*8u)), qs=simd_shuffle(q2,ushort(sub*8u)), ws=simd_shuffle(w2,ushort(sub*8u));
                    if (lane==0u) { uint qtr=min(3u,(b*4u+sub)/qSize); tgAcc[rLoc][qtr*3u]+=rs; tgAcc[rLoc][qtr*3u+1u]+=qs; tgAcc[rLoc][qtr*3u+2u]+=ws; }
                  }
                } else { tgI[rLoc][lane*2u]=0u; tgI[rLoc][lane*2u+1u]=0u; tgS[rLoc][lane*2u]=0u; tgS[rLoc][lane*2u+1u]=0u; }
              }
              TGB;
              uint g=b*4u+sg, idxW[4]={0,0,0,0}, sgnW[2]={0,0};
              #pragma unroll
              for (ushort p=0u;p<16u;++p) {
                auto ix=wCT.get_multidimensional_index(ushort(p*4u));
                uint rn=uint(ix[1]), k4=sg*16u+(uint(ix[0])>>2u);
                idxW[p>>2u]|=uint(tgI[rn][k4])<<((p&3u)*8u); sgnW[p>>3u]|=uint(tgS[rn][k4])<<((p&7u)*4u);
              }
              device uint4* dstG=dstBase+g*48u; dstG[lane]=uint4(idxW[0],idxW[1],idxW[2],idxW[3]); ((device uint2*)(dstG+32u))[lane]=uint2(sgnW[0],sgnW[1]);
              TGB;
            }
            if (tid<32u) {
              uint myR=row0+tid; bool ok=myR<uint(N), bad=!ok||(tgBad[tid]!=0u);
              rowScale[myR]=bad?0.0h:tgSc[tid]; device half4* rnOut=(device half4*)rnorm4;
              if (!ok) rnOut[myR]=half4(0.0h);
              else if (bad) rnOut[myR]=half4(as_type<half>(ushort(0x7C00u)));
              else { half4 o; for (uint q=0u;q<4u;++q) o[q]=ink2_f16c((sqrt(tgAcc[tid][q*3u])+4e-4f*(sqrt(tgAcc[tid][q*3u+1u])+sqrt(tgAcc[tid][q*3u+2u])+wbQNorm[q]))*1.005f+1e-5f); rnOut[myR]=o; }
            }
            threadgroup_clear_exit(tid, threads_per_threadgroup.x, tgLut, tgN2, tgAcc, tgI, tgS, tgSc, tgBad);
            """
    }

    private static let prepH256SeedNaxKernel = MLXFast.metalKernel(
        name: "inkling2_certified_prep_h256_nax",
        inputNames: ["x", "w", "wBar", "table", "upper", "draftTokens", "liveRows", "disableL2R"],
        outputNames: ["xHalf", "xMeta", "meta"],
        source: prepH256SeedNaxSource,
        header: naxH256Header)

    static var prepH256SeedNaxSource: String {
        return """
            static_assert(K > 0 && K <= 4096 && (K % 256) == 0, "prepH256SeedNax requires K <= 4096 multiple of 256");
            static_assert(SK > 0 && SK <= 8, "prepH256SeedNax requires SK in 1...8");
            const uint r=threadgroup_position_in_grid.x, tid=thread_index_in_threadgroup, sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
            const int R=int(x_shape[0]), lr=min(HAS_LIVE_ROWS?min(max(liveRows[0],1),R):R,8);
            const bool isSib=(disableL2R[0]!=0);
            const int kdRaw=HAS_DRAFT?int(draftTokens_shape[0]):0, kd=isSib?min(kdRaw,1):kdRaw;
            if (r==0u && ((tid>=68u&&tid<72u)||(tid>=80u&&tid<84u)||tid>=116u)) meta[tid]=0u;
            if (r==0u && tid==0u) { meta[64u]=uint(R); meta[65u]=uint(kd); meta[66u]=(!ALLOW_L2R||isSib)?1u:0u; meta[67u]=8u; }
            if (tid==0u) { meta[r]=0u; meta[8u+r]=0x10000u; meta[16u+r]=0u; meta[24u+r]=0xFFFFFFFFu; meta[32u+r]=0u; meta[40u+r]=0u; meta[48u+2u*r]=0u; meta[48u+2u*r+1u]=0u; meta[72u+r]=0u; meta[84u+2u*r]=0u; meta[84u+2u*r+1u]=0u; meta[100u+r]=0u; meta[108u+r]=0u; }
            if (r==0u && tid>=threadgroups_per_grid.x && tid<8u) { meta[tid]=0u; meta[8u+tid]=0x10000u; meta[16u+tid]=0u; meta[24u+tid]=0xFFFFFFFFu; meta[32u+tid]=0u; meta[40u+tid]=0u; meta[48u+2u*tid]=0u; meta[48u+2u*tid+1u]=0u; meta[72u+tid]=0u; meta[84u+2u*tid]=0u; meta[84u+2u*tid+1u]=0u; meta[100u+tid]=0u; meta[108u+tid]=0u; }
            device half4* xhOut=(device half4*)(xHalf+size_t(r)*uint(K));
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (int(r)>=lr) { for (uint i=tid;i<uint(K/4);i+=256u) xhOut[i]=half4(0.0h); if (tid<8u) xMeta[r*8u+tid]=0.0f; return; }
            alignas(16) threadgroup float tgX[K]; alignas(16) threadgroup float smP[8]; alignas(16) threadgroup float smW[8];
            alignas(16) threadgroup float smQ[8][5]; alignas(16) threadgroup uint smB[8];
            alignas(16) threadgroup float buf[SK*64]; alignas(16) threadgroup float tgTau[1]; alignas(16) threadgroup uint tgMin[8];
            const device uint4* row4=(const device uint4*)(x+size_t(r)*uint(K)); const device float4* wb4=(const device float4*)wBar;
            constexpr uint nb256=uint(K)>>8u; float pk=0.0f, wbD=0.0f; uint bad=0u;
            for (uint b=sg;b<nb256;b+=8u) {
              uint k8=b*32u+lane, k0=k8*8u; float4 a0,a1; ink2_u4_bf16(row4[k8],a0,a1);
              if (any(isnan(a0))||any(isinf(a0))||any(fabs(a0)>1e30f)||any(isnan(a1))||any(isinf(a1))||any(fabs(a1)>1e30f)) bad=1u;
              wbD+=dot(a0,wb4[k8*2u])+dot(a1,wb4[k8*2u+1u]);
              float4 c0=a0*ink2_rsgn4(k0), c1=a1*ink2_rsgn4(k0+4u);
              float v[8]={c0.x,c0.y,c0.z,c0.w,c1.x,c1.y,c1.z,c1.w}; ink2_fwht256(v,lane);
              for (int j=0;j<8;++j) { tgX[k0+uint(j)]=v[j]; pk=max(pk,fabs(v[j])); }
            }
            pk=simd_max(pk); wbD=simd_sum(wbD); bad=simd_or(bad);
            if (lane==0u) { smP[sg]=pk; smW[sg]=wbD; smB[sg]=bad; }
            TGB;
            if (sg==0u) { float p=simd_max(lane<8u?smP[lane]:0.0f), wS=simd_sum(lane<8u?smW[lane]:0.0f); uint b=simd_or(lane<8u?smB[lane]:0u); if (lane==0u) { smP[0]=p; smW[0]=wS; smB[0]=(b||!isfinite(wS)||!isfinite(p))?1u:0u; } }
            TGB;
            // smB[0], doSeed and tgTau[0] are the same for every thread, so the whole
            // threadgroup takes each branch below and reaches the clear.
            if (smB[0]!=0u) { for (uint i=tid;i<uint(K/4);i+=256u) xhOut[i]=half4(0.0h); if (tid<8u) xMeta[r*8u+tid]=(tid==5u)?1.0f:((tid==6u)?0.0f:INFINITY); if (tid==0u) { meta[8u+r]=0x007Fu; meta[40u+r]=1u; } }
            else {
              float peak=smP[0], xSc=1.0f, invSc=1.0f;
              if (peak>0.0f) { int ep=0; frexp(peak,ep); xSc=ldexp(1.0f,ep-6); invSc=ldexp(1.0f,6-ep); }
              float qss[4]={0,0,0,0}, qe=0.0f; constexpr uint q4=uint(K)>>4u;
              for (uint i=tid;i<uint(K/4);i+=256u) {
                float4 sf=float4(tgX[i*4u],tgX[i*4u+1u],tgX[i*4u+2u],tgX[i*4u+3u])*invSc; half4 hf=half4(sf); xhOut[i]=hf;
                qss[min(3u,i/q4)]+=dot(sf,sf); float4 df=sf-float4(hf); qe+=dot(df,df);
              }
              for (int q=0;q<4;++q) { float s=simd_sum(qss[q]); if (lane==0u) smQ[sg][q]=s; }
              qe=simd_sum(qe); if (lane==0u) smQ[sg][4]=qe;
              TGB;
              if (sg==0u && lane<5u) { float t=0; for (int s=0;s<8;++s) t+=smQ[s][lane]; smQ[0][lane]=t; }
              TGB;
              if (tid==0u) {
                float tss=0; for (int q=0;q<4;++q) { tss+=smQ[0][q]; float nq=sqrt(smQ[0][q])*xSc*1.001f; xMeta[r*8u+uint(q)]=isfinite(nq)?nq:INFINITY; }
                float nt=sqrt(tss)*xSc*1.002f, fe=sqrt(smQ[0][4])*xSc*(4.0f*sqrt(float(K)*0.25f)*1.005f);
                xMeta[r*8u+4u]=isfinite(nt)?nt:INFINITY; xMeta[r*8u+5u]=xSc; xMeta[r*8u+6u]=smW[0]; xMeta[r*8u+7u]=isfinite(fe)?fe:INFINITY;
              }
              // Device scope: doSeed below reads thread 0's xMeta store.
              threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
              bool doSeed=false; uint dt=0xFFFFFFFFu;
              if constexpr (HAS_DRAFT) { if (int(r)<kd) { int rawDt=draftTokens[r]; if (rawDt>=0&&uint(rawDt)<uint(N)&&isfinite(xMeta[r*8u+4u])) { dt=uint(rawDt); doSeed=true; } } }
              if (!doSeed) { if (tid==0u) { meta[8u+r]=0x007Fu; meta[40u+r]=1u; } }
              else {
                const int qid=int(lane)/4, fm=(qid&4)+((int(lane)/2)%4), fn=(qid&2)*2+(int(lane)%2)*2;
                if (int(sg)<SK) ink2_nax_mma_row<K,SK>(w+size_t(dt)*K,x+size_t(r)*K,x+size_t(r)*K,buf+int(sg)*64,int(sg),fm,fn,uint(fm&1)*16u);
                TGB;
                if (tid==0u) {
                  float v=buf[0]; for (int s=1;s<SK;++s) v+=buf[s*64];
                  float f=table[as_type<ushort>(static_cast<bfloat>(v))];
                  if (!isnan(f)) { const float fn=(f==0.0f)?0.0f:f; const uint ordF=ink2_float_to_ord(fn); meta[r]=ordF; meta[108u+r]=ordF; meta[16u+r]=1u; meta[24u+r]=dt; meta[40u+r]=0u; meta[72u+r]=as_type<uint>(fn); tgTau[0]=fn; }
                  else { meta[8u+r]=0x007Fu; meta[40u+r]=1u; tgTau[0]=NAN; }
                }
                TGB;
                if (!isnan(tgTau[0])) { uint mh=ink2_nax_minhb(tgTau[0],upper,tgMin,tid,sg,lane); if (tid==0u) meta[8u+r]=mh; }
              }
            }
            threadgroup_clear_exit(tid, threads_per_threadgroup.x, tgX, smP, smW, smQ, smB, buf, tgTau, tgMin);
            """
    }

    /// 4-SG M5 NAX Stage-1 on the original `pack4d` bank with a 2 KB threadgroup LUT (`0-ULP`).
    private static let naxSg4TgLutStage1Kernel = MLXFast.metalKernel(
        name: "inkling2_certified_nax_4d_stage1_nax_tglut",
        inputNames: [
            "pack4d", "rowScale", "rnorm4", "xHalf", "xMeta", "lower", "liveRows", "meta",
        ],
        outputNames: ["hi4", "rowCand1"],
        source: naxSg4TgLutStage1Source,
        header: makeNaxHeader(naxTgLutDecoder),
        mutableInputs: ["meta"])

    static var naxSg4TgLutStage1Source: String {
        return """
            const uint blk=threadgroup_position_in_grid.x, sgid=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
            const int R_raw=int(meta[64u]), lr=HAS_LIVE_ROWS?min(max(liveRows[0],1),R_raw):R_raw;
            constexpr uint nblk=uint(K)>>6u, vPad32=(uint(N)+31u)&~31u, totalN32=vPad32>>5u, nStride=(uint(N)+7u)&~7u;
            const uint n32=blk*uint(SG)+sgid, row0=n32*32u;
            const device half4* rn4=(const device half4*)rnorm4;
            alignas(16) threadgroup ulong tgLutN[256];
            for (uint i=sgid*32u+lane;i<256u;i+=uint(SG)*32u) tgLutN[i]=INK2_4D_LUT[i];
            TGB;
            tensor<device half,dextents<int,2>,tensor_inline> tX(const_cast<device half*>(xHalf),dextents<int,2>(K,8));
            constexpr auto desc=matmul2d_descriptor(8,32,64,false,true,true,matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc,execution_simdgroup> op; auto wCT=op.get_right_input_cooperative_tensor<half,half,float>();
            auto cT=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tX)>,metal::remove_addrspace_t<decltype(wCT)>,float>();
            const auto c0=cT.get_multidimensional_index(ushort(0));
            const uint myM=uint(c0[1]), myN0=uint(c0[0]), myN1=uint(cT.get_multidimensional_index(ushort(8))[0]);
            const bool mValid=int(myM)<lr; uint bestLb=0u; ulong bestPair=0ull;
            if (n32<totalN32) {
              for (ushort i=0;i<cT.get_capacity();++i) if (cT.is_valid_element(i)) cT[i]=0.0f;
              const device uint4* rw=(const device uint4*)pack4d+ulong(n32)*(ulong(nblk)*48ul);
              uint4 idx4=rw[lane]; uint2 sgn2=((const device uint2*)(rw+32u))[lane];
              for (uint g=0u;g<nblk;++g) {
                uint4 ni; uint2 ns; if (g+1u<nblk) { const device uint4* nrg=rw+(g+1u)*48u; ni=nrg[lane]; ns=((const device uint2*)(nrg+32u))[lane]; }
                #define U4D_CT(W,S,B) { half4 h0,h1,h2,h3; ink2_u4d(tgLutN,(W),(S),h0,h1,h2,h3); \
                  wCT[(B)+0]=h0.x; wCT[(B)+1]=h0.y; wCT[(B)+2]=h0.z; wCT[(B)+3]=h0.w; wCT[(B)+4]=h1.x; wCT[(B)+5]=h1.y; wCT[(B)+6]=h1.z; wCT[(B)+7]=h1.w; \
                  wCT[(B)+8]=h2.x; wCT[(B)+9]=h2.y; wCT[(B)+10]=h2.z; wCT[(B)+11]=h2.w; wCT[(B)+12]=h3.x; wCT[(B)+13]=h3.y; wCT[(B)+14]=h3.z; wCT[(B)+15]=h3.w; }
                U4D_CT(idx4.x,sgn2.x,0); U4D_CT(idx4.y,sgn2.x>>16u,16); U4D_CT(idx4.z,sgn2.y,32); U4D_CT(idx4.w,sgn2.y>>16u,48);
                #undef U4D_CT
                auto sX=tX.slice<64,8>(int(g*64u),0); op.run(sX,wCT,cT);
                if (g+1u<nblk) { idx4=ni; sgn2=ns; }
              }
              if (mValid) {
                float4 xq(xMeta[myM*8u],xMeta[myM*8u+1u],xMeta[myM*8u+2u],xMeta[myM*8u+3u]);
                float xN=xMeta[myM*8u+4u], xS=xMeta[myM*8u+5u], wb=xMeta[myM*8u+6u], xf=xMeta[myM*8u+7u];
                bool hs=(meta[16u+myM]!=0u)&&(atomic_load_explicit(A32(meta+40u+myM),MOR)==0u); uint st=meta[24u+myM], mh=meta[8u+myM];
                device ushort* hiR=hi4+size_t(myM)*nStride;
                auto emit4=[&](uint nOff, ushort cOff) {
                  uint rB=row0+nOff; ushort hp[4];
                  for (ushort j=0u;j<4u;++j) { uint ri=rB+j; hp[j]=(ri<uint(N))?ink2_nax_s1_row(ri,myM,cT[cOff+j],xS,wb,xN,xf,xq,hs,st,mh,rowScale,rn4,meta,rowCand1,bestLb,bestPair,uint(RC1_CAP)):0u; }
                  if (rB+3u<uint(N)) *((device ushort4*)(hiR+rB))=ushort4(hp[0],hp[1],hp[2],hp[3]);
                  else for (uint j=0u;j<4u&&rB+j<uint(N);++j) hiR[rB+j]=hp[j];
                };
                emit4(myN0,0u); emit4(myN1,8u);
              }
            }
            bestLb=max(bestLb,SXX(bestLb,1u)); bestLb=max(bestLb,SXX(bestLb,8u));
            bestPair=max(bestPair,as_type<ulong>(SXX(as_type<uint2>(bestPair),1u))); bestPair=max(bestPair,as_type<ulong>(SXX(as_type<uint2>(bestPair),8u)));
            alignas(16) threadgroup uint tgLb[SG][8]; alignas(16) threadgroup ulong tgBp[SG][8];
            if (mValid && (lane&9u)==0u) { tgLb[sgid][myM]=bestLb; tgBp[sgid][myM]=bestPair; }
            TGB;
            // Every tgLutN read precedes this barrier.
            threadgroup_zero_exit(thread_index_in_threadgroup, threads_per_threadgroup.x, tgLutN);
            if (sgid==0u && int(lane)<lr) {
              uint ml=tgLb[0][lane]; ulong bp=tgBp[0][lane];
              for (int s=1;s<SG;++s) { ml=max(ml,tgLb[s][lane]); bp=max(bp,tgBp[s][lane]); }
              // Lane l alone reads row l of each simdgroup's partials: zero after the reads.
              for (int s=0;s<SG;++s) { threadgroup_zero_owned(tgLb[s],lane); threadgroup_zero_owned(tgBp[s],lane); }
              ink2_nax_s1_commit(ml,bp,lane,lower,meta);
            }
            """
    }

    /// Fused Stage 1.5+2 for `H256 + 4D-SignSym`: exact `j*` tau tightening (`UNR=6`, `SPEC_SEARCH`,
    /// `PRE_SEED`) + 64-TG `ushort4`-vectorized `hi4` compaction into `unionList` in 1 dispatch.
    private static let fusedExactTauCompactNaxKernel = MLXFast.metalKernel(
        name: "inkling2_certified_fused_exact_tau_compact_nax",
        inputNames: ["x", "w", "xMeta", "table", "upper", "meta", "hi4", "liveRows"],
        outputNames: ["unionList", "tauDep"],
        source: fusedExactTauCompactNaxSource,
        header: naxH256Header,
        mutableInputs: ["meta"])

    static var fusedExactTauCompactNaxSource: String {
        return """
            static_assert(SK > 0 && SK <= 8 && (8 % SK) == 0, "fusedExactTauCompactNax requires SK dividing 8");
            const uint tg=threadgroup_position_in_grid.x, tid=thread_index_in_threadgroup, sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
            const int R=int(x_shape[0]), lr0=min(HAS_LIVE_ROWS?min(max(liveRows[0],1),R):R,8);
            const uint depZ=ink2_dep_zero(hi4[0]);
            int lr=lr0;
            if ((meta[66u]|depZ)==0u) {
              const int kd=min(lr,int(meta[65u]));
              for (int r=0;r<kd;++r) if (meta[16u+uint(r)]!=0u && meta[108u+uint(r)]!=0u && meta[uint(r)]>meta[108u+uint(r)]) { lr=r+1; break; }
            }
            uint am=0u;
            for (int r=0;r<lr;++r) if ((meta[40u+uint(r)]|depZ)!=0u) am|=(1u<<uint(r));
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (am==0u) { if (tg==0u && tid==0u) { meta[68u]=uint(lr); tauDep[0]=depZ; } return; }
            constexpr int PAR_R=8/SK;
            const int slot=int(sg)/SK, ks=int(sg)%SK, qid=int(lane)/4;
            const int fm=(qid&4)+((int(lane)/2)%4), fn=(qid&2)*2+(int(lane)%2)*2;
            const uint sh=uint(fm&1)*16u;
            alignas(16) threadgroup float buf[8*64];
            alignas(16) threadgroup uint tgTauOrd[8]; alignas(16) threadgroup uint tgMinHb[8];
            alignas(16) threadgroup uint tgPreIdx[8]; alignas(16) threadgroup uint tgPreVal[8];
            for (int rBase=0;rBase<lr;rBase+=PAR_R) {
              const int r=rBase+slot;
              if (r<lr && (am&(1u<<uint(r)))!=0u) {
                const uint jstar=meta[48u+2u*uint(r)], ordA=meta[48u+2u*uint(r)+1u];
                if (isfinite(xMeta[uint(r)*8u+4u]) && ordA!=0u && jstar<uint(N)) {
                  ink2_nax_mma_row<K,SK>(w+size_t(jstar)*K,x+size_t(r)*K,x+size_t(r)*K,buf+int(sg)*64,ks,fm,fn,sh);
                }
              }
              TGB;
              if (int(tid)<PAR_R && rBase+int(tid)<lr) {
                const int rr=rBase+int(tid);
                if ((am&(1u<<uint(rr)))!=0u) {
                  uint baseOrd=meta[rr]|depZ;
                  const uint jstar=meta[48u+2u*uint(rr)], ordA=meta[48u+2u*uint(rr)+1u];
                  const bool hadSeed=(meta[16u+uint(rr)]!=0u);
                  uint preIdx=hadSeed?meta[24u+uint(rr)]:0xFFFFFFFFu, preVal=hadSeed?meta[72u+uint(rr)]:0u;
                  if (isfinite(xMeta[uint(rr)*8u+4u]) && ordA!=0u && jstar<uint(N)) {
                    float v=buf[int(tid)*SK*64];
                    #pragma unroll
                    for (int s=1;s<SK;++s) v+=buf[(int(tid)*SK+s)*64];
                    const float f=table[as_type<ushort>(static_cast<bfloat>(v))];
                    if (!isnan(f)) {
                      const float fn=(f==0.0f)?0.0f:f;
                      const uint ordF=ink2_float_to_ord(fn);
                      baseOrd=max(baseOrd,ordF);
                      const float prevF=as_type<float>(preVal);
                      if (preIdx==0xFFFFFFFFu || fn>prevF || (fn==prevF && jstar<preIdx)) { preIdx=jstar; preVal=as_type<uint>(fn); }
                    }
                  }
                  tgTauOrd[rr]=baseOrd; tgPreIdx[rr]=preIdx; tgPreVal[rr]=preVal;
                }
              }
              TGB;
            }
            if (meta[66u]==0u) {
              const int kd=min(lr,int(meta[65u]));
              for (int r=0;r<kd;++r) if (meta[16u+uint(r)]!=0u && meta[108u+uint(r)]!=0u) {
                const uint bo=((am&(1u<<uint(r)))!=0u)?tgTauOrd[r]:meta[uint(r)];
                if (bo>meta[108u+uint(r)]) { lr=r+1; break; }
              }
              am&=(1u<<uint(lr))-1u;
            }
            if (int(sg)<lr && (am&(1u<<sg))!=0u) {
              const int rr=int(sg);
              const float tau=ink2_read_tau(tgTauOrd[rr]);
              const uint node1=lane+1u, lv=31u-clz(node1);
              uint lo_o=0x007Fu, hi_o=0xFF81u;
              while (lo_o<hi_o) {
                uint lo=lo_o, hi=hi_o;
                for (uint b=lv;b>0u;--b) {
                  if (lo<hi) {
                    const uint mid=(lo+hi)>>1;
                    if (((node1>>(b-1u))&1u)==0u) hi=mid; else lo=mid+1u;
                  }
                }
                uint pred=0u;
                if (lane<31u && lo<hi) {
                  const uint mid=(lo+hi)>>1;
                  pred=(upper[ink2_ord_to_bf16(mid)]>=tau)?1u:0u;
                }
                uint node=0u;
                for (int level=0;level<5;++level) {
                  if (lo_o>=hi_o) break;
                  const uint p=simd_shuffle(pred,ushort(node));
                  const uint mid=(lo_o+hi_o)>>1;
                  if (p!=0u) { hi_o=mid; node=2u*node+1u; } else { lo_o=mid+1u; node=2u*node+2u; }
                }
              }
              if (lane==0u) tgMinHb[rr]=lo_o;
            }
            TGB;
            if (tg==0u) {
              if (int(tid)<lr && (am&(1u<<tid))!=0u) {
                meta[116u+tid]=tgTauOrd[tid]; meta[8u+tid]=tgMinHb[tid];
                if (tgPreIdx[tid]!=0xFFFFFFFFu) { meta[16u+tid]=1u; meta[24u+tid]=tgPreIdx[tid]; meta[72u+tid]=tgPreVal[tid]; }
              }
              if (tid==0u) { meta[68u]=uint(lr); tauDep[0]=depZ; }
            }
            constexpr uint nStride=(uint(N)+7u)&~7u;
            const uint chunks=(uint(N)+2047u)/2048u;
            for (uint chunk=tg;chunk<chunks;chunk+=uint(TILEGROUPS)) {
              const uint base8=(chunk*256u+tid)*8u;
              uint um=0u;
              if (base8+7u<uint(N)) {
                for (int r=0;r<lr;++r) {
                  if ((am&(1u<<uint(r)))==0u) continue;
                  const uint t=tgMinHb[r];
                  const uint4 raw=*((const device uint4*)(hi4+size_t(r)*nStride+base8));
                  const ushort2 p0=as_type<ushort2>(raw.x), p1=as_type<ushort2>(raw.y), p2=as_type<ushort2>(raw.z), p3=as_type<ushort2>(raw.w);
                  if (uint(p0.x)>=t) um|=1u; if (uint(p0.y)>=t) um|=2u; if (uint(p1.x)>=t) um|=4u; if (uint(p1.y)>=t) um|=8u;
                  if (uint(p2.x)>=t) um|=16u; if (uint(p2.y)>=t) um|=32u; if (uint(p3.x)>=t) um|=64u; if (uint(p3.y)>=t) um|=128u;
                }
              } else if (base8<uint(N)) {
                for (int r=0;r<lr;++r) {
                  if ((am&(1u<<uint(r)))==0u) continue;
                  const uint t=tgMinHb[r];
                  for (uint j=0u;j<8u&&base8+j<uint(N);++j) if (uint(hi4[size_t(r)*nStride+base8+j])>=t) um|=(1u<<j);
                }
              }
              const uint uv=popcount(um), ut=simd_sum(uv);
              if (ut>0u) {
                const uint uo=simd_prefix_exclusive_sum(uv); uint ub=0u;
                if (lane==0u) ub=atomic_fetch_add_explicit(A32(meta+80u),ut,MOR);
                ub=simd_broadcast_first(ub)+uo; uint wIdx=0u;
                for (uint j=0u;j<8u;++j) if (um&(1u<<j)) unionList[ub+wIdx++]=base8+j;
              }
            }
            threadgroup_clear_exit(tid, threads_per_threadgroup.x, buf, tgTauOrd, tgMinHb, tgPreIdx, tgPreVal);
            """
    }

    /// Fast Stage 2.5/3 for `H256 + 4D-SignSym`: active-TG early return (zero idle-TG atomic barrier),
    /// direct `codes4 -> BF16` (`SK = Inkling2Kernels.splitK(K)`, 1-pass tile, `UNR = (SK <= 2 ? 6 : 4)`,
    /// matching `Inkling2Kernels.rowProduct`'s reduction order `0-ULP`, NO `codes8` cold DRAM pass!).
    private static let adaptiveFastSelectNaxKernel = MLXFast.metalKernel(
        name: "inkling2_certified_adaptive_fast_nax",
        inputNames: [
            "x", "w", "table", "rowCand1", "unionList", "tauDep", "meta",
            "codes4", "scales4", "rowMeta4", "xMeta", "upper", "liveRows",
        ],
        outputNames: ["token", "flag", "countsOut"],
        source: adaptiveFastSelectNaxSource,
        header: naxH256Header,
        mutableInputs: ["meta"])

    static var adaptiveFastSelectNaxSource: String {
        return """
            const uint tg=threadgroup_position_in_grid.x, tid=thread_index_in_threadgroup, sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
            const int R_raw=int(x_shape[0]), lr0=HAS_LIVE_ROWS?min(max(liveRows[0],1),R_raw):R_raw;
            constexpr int NT=32*SK, CW=K/8, SW4=K/256;
            const uint depZ=tauDep[0]&0u;
            const uint lrMeta=meta[68u]|depZ;
            const int lr=(meta[66u]==0u && lrMeta!=0u)?min(lr0,int(lrMeta)):lr0;
            uint needMask=0u, fastMask=0u, fastOffsets[8], fTiles=0u;
            for (int r=0;r<lr;++r) {
              fastOffsets[r]=fTiles;
              if ((meta[40u+uint(r)]|depZ)!=0u) { needMask|=(1u<<uint(r)); }
              else { uint c=meta[32u+uint(r)]; if (c>0u) { fastMask|=(1u<<uint(r)); fTiles+=(c+7u)/8u; } }
            }
            const uint total=(needMask!=0u)?meta[80u]:0u, uTiles=(total+7u)/8u;
            const uint activeTGs=min(max(fTiles,uTiles),uint(TILEGROUPS));
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (activeTGs==0u) {
              if (tg==0u) {
                if (tid==0u) { countsOut[0]=total; countsOut[1]=0u; }
                for (int r=int(tid);r<R_raw;r+=NT) {
                  if (r<lr) { uint pIdx=meta[16u+uint(r)]!=0u?meta[24u+uint(r)]:0xFFFFFFFFu; token[r]=(pIdx!=0xFFFFFFFFu)?int(pIdx):-1; }
                  else token[r]=0;
                  flag[r]=0;
                }
              }
              return;
            }
            // The whole threadgroup returns here, before it uses threadgroup memory.
            if (tg>=activeTGs) return;
            const uint parMask=needMask|fastMask;
            if (tg==0u) {
              for (int r=int(tid);r<R_raw;r+=NT) {
                if (r>=lr) { token[r]=0; flag[r]=0; }
                else if ((parMask&(1u<<uint(r)))==0u) { uint pIdx=meta[16u+uint(r)]!=0u?meta[24u+uint(r)]:0xFFFFFFFFu; token[r]=(pIdx!=0xFFFFFFFFu)?int(pIdx):-1; flag[r]=0; }
              }
            }
            const int qid=int(lane)/4, fm=(qid&4)+((int(lane)/2)%4), fn=(qid&2)*2+(int(lane)%2)*2, ks=int(sg);
            const uint sh=uint(fm&1)*16u;
            alignas(16) threadgroup float buf[SK*64]; alignas(16) threadgroup float tgBest[8]; alignas(16) threadgroup float tauF[8];
            alignas(16) threadgroup uint tgRows[8]; alignas(16) threadgroup uint tgIdx[8]; alignas(16) threadgroup uint tgNaN[8];
            alignas(16) threadgroup uint s3Buf[16]; alignas(16) threadgroup uint s3Cnt[1];
            if (int(tid)<8) {
              bool sd=(int(tid)<lr && meta[16u+tid]!=0u);
              tgBest[tid]=sd?as_type<float>(meta[72u+tid]):-INFINITY;
              tgIdx[tid]=sd?meta[24u+tid]:0xFFFFFFFFu;
              tgNaN[tid]=0xFFFFFFFFu;
              if (int(tid)<lr) tauF[tid]=ink2_read_tau((meta[40u+tid]!=0u)?meta[116u+tid]:meta[tid]);
            }
            if (tid==0u) s3Cnt[0]=0u;
            TGB;
            uint ev=0u;
            if (fTiles>0u) {
              for (uint wt=tg;wt<fTiles;wt+=activeTGs) {
                int rr=0;
                for (int r=0;r<lr;++r) if ((fastMask&(1u<<uint(r)))!=0u && wt>=fastOffsets[r]) rr=r;
                uint tile=wt-fastOffsets[rr], cnt=meta[32u+uint(rr)];
                int v=int(min(8u,cnt-tile*8u));
                if (tid<uint(v)) tgRows[tid]=rowCand1[uint(rr)*512u+tile*8u+tid];
                TGB; ev+=uint(v);
                float b=tgBest[rr]; uint bi=tgIdx[rr], fn2=tgNaN[rr];
                ink2_nax_eval8<K,SK>(w,x+size_t(rr)*K,table,tgRows,buf,v,sg,lane,fm,fn,sh,b,bi,fn2);
                if (tid==0u) { tgBest[rr]=b; tgIdx[rr]=bi; tgNaN[rr]=fn2; }
                TGB;
              }
            }
            if (uTiles>0u) {
              const bool useS2=(total>24u);
              const uint xo0=uint(min(fn,lr-1)*K), xo1=uint(min(fn+1,lr-1)*K), gShift=(lane>>2u)*4u;
              const device uint4* x4=(const device uint4*)x; const device float2* m2=(const device float2*)rowMeta4;
              threadgroup float* mine=buf+ks*64;
              auto flushExact=[&](int valid, threadgroup uint* rowsIn) {
                ev+=uint(valid);
                ink2_nax_mma_row<K,SK>(w+size_t(rowsIn[min(fm,valid-1)])*K,x+xo0,x+xo1,mine,ks,fm,fn,sh);
                TGB;
                for (int e=int(tid);e<64;e+=NT) {
                  int nl=e&7, c=e>>3; float f=-INFINITY; uint j=0xFFFFFFFFu, nn=0xFFFFFFFFu;
                  if (c<lr && (needMask&(1u<<uint(c)))!=0u && nl<valid) {
                    int at=nl*8+c; float v=buf[at];
                    #pragma unroll
                    for (int s=1;s<SK;++s) v+=buf[s*64+at];
                    uint ri=rowsIn[nl]; float fv=table[as_type<ushort>(static_cast<bfloat>(v))];
                    if (isnan(fv)) nn=ri; else { f=fv; j=ri; }
                  }
                  for (ushort d=4;d>0;d>>=1) { float of=SXX(f,d); uint oj=SXX(j,d); if (of>f||(of==f&&oj<j)) { f=of; j=oj; } nn=min(nn,SXX(nn,d)); }
                  if (nl==0 && c<lr && (needMask&(1u<<uint(c)))!=0u) {
                    if (f>tgBest[c]||(f==tgBest[c]&&j<tgIdx[c])) { tgBest[c]=f; tgIdx[c]=j; }
                    tgNaN[c]=min(tgNaN[c],nn);
                  }
                }
                TGB;
              };
              for (uint tile=tg;tile<uTiles;tile+=activeTGs) {
                const int valid=int(min(8u,total-tile*8u));
                if (tid<uint(valid)) tgRows[tid]=unionList[tile*8u+tid];
                TGB;
                if (!useS2) { flushExact(valid, tgRows); continue; }
                for (int base=ks*2;base<valid;base+=SK*2) {
                  uint rs[2], us[2], sws[2]; float acc[2][RC];
                  for (int t=0;t<2;++t) { rs[t]=tgRows[min(base+t,valid-1)]; us[t]=codes4[size_t(rs[t])*CW+lane]; sws[t]=scales4[size_t(rs[t])*SW4]; for (int r=0;r<RC;++r) acc[t][r]=0.0f; }
                  #pragma clang loop unroll(disable)
                  for (int i=0;i<SW4;++i) {
                    uint nus[2], nsws[2];
                    if (i+1<SW4) for (int t=0;t<2;++t) { nus[t]=codes4[size_t(rs[t])*CW+uint(i+1)*32u+lane]; nsws[t]=scales4[size_t(rs[t])*SW4+uint(i+1)]; }
                    uint idx=uint(i)*32u+lane; half4 w0[2], w1[2]; float sc[2];
                    for (int t=0;t<2;++t) {
                      uint u=us[t]; sc[t]=INK2_S4_LUT[(sws[t]>>gShift)&15u];
                      w0[t]=half4(INK2_LM16_F16[u&15u],INK2_LM16_F16[(u>>4)&15u],INK2_LM16_F16[(u>>8)&15u],INK2_LM16_F16[(u>>12)&15u]);
                      w1[t]=half4(INK2_LM16_F16[(u>>16)&15u],INK2_LM16_F16[(u>>20)&15u],INK2_LM16_F16[(u>>24)&15u],INK2_LM16_F16[u>>28]);
                    }
                    for (int r=0;r<RC;++r) if (r<lr && (needMask&(1u<<uint(r)))!=0u) {
                      float4 xv0,xv1; ink2_u4_bf16(x4[size_t(r)*CW+idx],xv0,xv1);
                      for (int t=0;t<2;++t) acc[t][r]=fma(sc[t],dot(float4(w0[t]),xv0)+dot(float4(w1[t]),xv1),acc[t][r]);
                    }
                    if (i+1<SW4) for (int t=0;t<2;++t) { us[t]=nus[t]; sws[t]=nsws[t]; }
                  }
                  for (int t=0;t<2;++t) if (base+t<valid) {
                    uint ri=rs[t]; float2 mb=m2[ri]; uint keep4=0u;
                    for (int r=0;r<RC;++r) if (r<lr && (needMask&(1u<<uint(r)))!=0u) {
                      float a=simd_sum(acc[t][r])*mb.x;
                      if (lane==0u) { uint lb,hb; ink2_bound_bits(a,mb.y,xMeta[r*8+4],lb,hb); float hv=upper[hb]; if (isnan(hv)||hv>=tauF[r]) keep4=1u; }
                    }
                    if (lane==0u && keep4!=0u) { uint sl=atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint*>(s3Cnt),1u,MOR); s3Buf[sl]=ri; }
                  }
                }
                TGB;
                if (s3Cnt[0]>=8u) {
                  flushExact(8, s3Buf);
                  uint rem=s3Cnt[0]-8u;
                  if (tid<rem) s3Buf[tid]=s3Buf[8u+tid];
                  if (tid==0u) s3Cnt[0]=rem;
                  TGB;
                }
              }
              if (useS2 && s3Cnt[0]>0u) flushExact(int(s3Cnt[0]), s3Buf);
            }
            if (tid==0u && ev>0u) atomic_fetch_add_explicit(A32(meta+81u),ev,MOR);
            if (int(tid)<lr && (parMask&(1u<<tid))!=0u) {
              if (tgIdx[tid]!=0xFFFFFFFFu) { float f0=(tgBest[tid]==0.0f)?0.0f:tgBest[tid]; atomic_max_explicit(A64(meta+84u)+tid,(ulong(ink2_float_to_ord(f0))<<32)|ulong(~tgIdx[tid]),MOR); }
              if (tgNaN[tid]!=0xFFFFFFFFu) atomic_fetch_max_explicit(A32(meta+100u)+tid,~tgNaN[tid],MOR);
            }
            threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
            alignas(16) threadgroup uint isLast[1];
            if (tid==0u) {
              atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
              uint prev=atomic_fetch_add_explicit(A32(meta+82u),1u,MOR);
              atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
              isLast[0]=(prev+1u==activeTGs)?1u:0u;
            }
            // Every thread reads the same isLast[0] after the barrier, so all reach the clear.
            TGB;
            if (isLast[0]!=0u) {
              threadgroup_barrier(mem_flags::mem_device);
              if (tid==0u) { countsOut[0]=total; countsOut[1]=atomic_load_explicit(A32(meta+81u),MOR); }
              for (int c=int(tid);c<lr;c+=NT) {
                if ((parMask&(1u<<uint(c)))==0u) continue;
                uint invN=atomic_load_explicit(A32(meta+100u)+c,MOR);
                if (invN!=0u) { token[c]=int(~invN); flag[c]=1; }
                else { ulong k=reinterpret_cast<const device coherent(device) ulong*>(meta+84u)[c]; token[c]=(k!=0ull)?int(~uint(k&0xFFFFFFFFull)):-1; flag[c]=0; }
              }
            }
            threadgroup_clear_exit(tid, threads_per_threadgroup.x, buf, tgBest, tauF, tgRows, tgIdx, tgNaN, s3Buf, s3Cnt, isLast);
            """
    }

    private static func buildNaxH256Index(_ w: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray)
    {
        let n = w.dim(0)
        let k = w.dim(1)
        let nblk = k / 64
        let vPad32 = (n + 31) & ~31
        let numN32 = vPad32 / 32
        let wBar = w.asType(.float32).mean(axis: 0)
        let wbQNorm = sqrt(sum(wBar.reshaped([4, k / 4]) * wBar.reshaped([4, k / 4]), axis: 1))
        let out = Self.naxBuildH256Kernel(
            [w, wBar, wbQNorm], template: [("N", n), ("K", k)],
            grid: (numN32 * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[numN32, nblk, 192], [vPad32], [vPad32, 4]],
            outputDTypes: [.uint32, .float16, .float16])
        return (out[0], out[1], out[2], wBar)
    }

    // MARK: Launches

    /// Research and tests: when true, every launch records the MLX library it needs in
    /// `censusVariants`, keyed the way MLX names a custom kernel library (kernel, template
    /// arguments, each input's dtype and whether it is small enough for the constant address
    /// space, output dtypes). Row counts are runtime values in every kernel, so the set is fixed
    /// for a head: RB (1, 2, 4, 8), QB (6, 8), LIST, the exact stage's two tile-group counts, and
    /// R-sized inputs below or from 8 elements.
    public static var censusEnabled: Bool {
        get { censusLock.withLock { censusOn } }
        set { censusLock.withLock { censusOn = newValue } }
    }
    private static let censusLock = NSLock()
    // Both guarded by `censusLock`: engines on one model launch from several threads while a
    // test may switch the census on or off.
    nonisolated(unsafe) private static var censusOn = false
    nonisolated(unsafe) private static var census = Set<String>()
    public static var censusVariants: Set<String> { censusLock.withLock { census } }

    private static func launch(
        _ kernel: MLXFast.MLXFastKernel, _ name: String, _ inputs: [MLXArray],
        template: [(String, any KernelTemplateArg)], grid: (Int, Int, Int),
        threadGroup: (Int, Int, Int), outputShapes: [[Int]], outputDTypes: [DType],
        initValue: Float? = nil
    ) -> [MLXArray] {
        if censusEnabled {
            var key = name
            for (k, v) in template { key += "_\(k)=\(v)" }
            for a in inputs { key += "_\(a.dtype)" + (a.ndim == 0 ? "s" : a.size < 8 ? "c" : "") }
            for d in outputDTypes { key += "_\(d)" }
            censusLock.withLock { _ = census.insert(key) }
        }
        return kernel(
            inputs, template: template, grid: grid, threadGroup: threadGroup,
            outputShapes: outputShapes, outputDTypes: outputDTypes, initValue: initValue)
    }

    /// Compiles every kernel variant this head can use for 1 ... `maxRows` rows (1 <= maxRows <=
    /// 64), greedy, temperature-only and through the public primitives, so no later call of any
    /// row count builds a library mid-request: row counts 1 (one-row proxy), 2 and 8 (R-sized
    /// inputs in constant and device memory), 9, 17 and 33 (the tile widths RB 2, 4, 8).
    private struct LaunchKey: Hashable { let kind, a, b, c, d: Int }
    private final class LaunchCache: @unchecked Sendable {
        private let lock = NSLock()
        private var cache: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        func launch(_ key: LaunchKey, _ make: () -> MLXFast.MLXFastKernel.Launch)
            -> MLXFast.MLXFastKernel.Launch
        {
            lock.withLock {
                if let hit = cache[key] { return hit }
                if cache.count > 1024 { cache.removeAll() }
                let built = make()
                cache[key] = built
                return built
            }
        }
    }
    private static let launchCache = LaunchCache()
    nonisolated(unsafe) private static let emptyU32: MLXArray = {
        let a = MLXArray([UInt32(0)])
        eval(a)
        return a
    }()
    nonisolated(unsafe) private static let emptyI32: MLXArray = {
        let a = MLXArray([Int32(64)])
        eval(a)
        return a
    }()
    nonisolated(unsafe) private static let zeroI32: MLXArray = {
        let a = MLXArray([Int32(0)])
        eval(a)
        return a
    }()

    /// Pre-compiles NAX H256+4D-SignSym PSOs for common decode widths (`M = 1...4`) at init.
    private func warmNaxGreedy() {
        guard nax4dPack != nil else { return }
        for r in [1, 2, 3, 4] {
            let h = MLXArray.zeros([r, columns], dtype: .bfloat16)
            let g0 = greedy(h)
            eval(g0.tokens)
        }
    }

    public func warm(maxRows: Int = 64) {
        precondition((1 ... 64).contains(maxRows), "warm-up covers 1 ... 64 rows")
        for r in [1, 2, 3, 4, 5, 8, 9, 17, 33] where r <= maxRows {
            let hidden = MLXRandom.normal([r, columns], key: MLXRandom.key(UInt64(r)))
                .asType(.bfloat16)
            let u = MLXRandom.uniform(
                low: Float(0), high: Float(1), [r, rows], key: MLXRandom.key(UInt64(100 + r)))
            let noise = SamplerV2.exponentialNoise(fromUniform: u)
            let greedyRows = (0 ..< r).map { $0 % 2 == 1 }
            let g = greedy(hidden)
            let race = select(
                hidden, greedy: greedyRows,
                temperature: MLXArray.full([r, 1], values: MLXArray(Float(0.8))), noise: noise)
            // The two proxy / list combinations `select` does not use.
            let all = MLXArray(Array(UInt32(0) ..< UInt32(rows)))
            let n = MLXArray([UInt32(rows)])
            let b8 = proxyBounds(hidden, proxy: .int8)
            let b6 = proxyBounds(hidden, proxy: .int6, rows: (all, n))
            eval(g.tokens, g.nonFinite, race.tokens, race.nonFinite, b8.lower, b6.upper)
        }
    }

    // MARK: Selection

    /// `hidden`: `[R, K]` bf16 final-norm rows (1 <= R <= 64). Greedy tokens of the full product.
    /// When `liveRows` (`[1]` int32) is supplied for `R > 1`, rows `r >= max(liveRows[0], 1)` are
    /// dynamically skipped (returning `0`) with zero impact on certified exactness of `r < liveRows[0]`.
    public func greedy(
        _ hidden: MLXArray, liveRows: MLXArray? = nil, draftTokens: MLXArray? = nil,
        allowL2RAbort: Bool = false, disableL2RFlag: MLXArray? = nil
    ) -> Selection {
        if Self.censusEnabled || hidden.dim(0) > 32 {
            return greedyDetailed(hidden, liveRows: liveRows).selection
        }
        precondition(
            hidden.ndim == 2 && hidden.dim(1) == columns && hidden.dtype == .bfloat16
                && (1 ... 64).contains(hidden.dim(0)),
            "certified head needs bf16 [1...64, K]")
        let r = hidden.dim(0)
        let lr = r > 1 ? liveRows : nil
        if r <= 8, nax4dPack != nil, naxRowScale != nil, naxRnorm4 != nil, naxWBar != nil {
            let useDraft = Self.draftSeedNaxMode > 0 ? draftTokens : nil
            let useL2R = Self.draftSeedNaxMode >= 2 && allowL2RAbort && useDraft != nil
            return greedyNax(
                hidden, liveRows: lr, draftTokens: useDraft, allowL2RAbort: useL2R,
                siblingFlag: disableL2RFlag ?? CBv2MTPSiblingVerifyFlag.current?.array)
        }
        let tailOpt = Self.certTailOptActive
        let empty = Self.emptyU32
        if r <= 5 && (tailOpt & 2) != 0 {
            let preSeed = (tailOpt & 4) != 0
            let (norm, tauBits, state) = Self.upperNormWithTauState(hidden, liveRows: lr)
            let slcDep: MLXArray?
            if Self.lm16SlcTouch, Self.lm16WarpBlkActive, !Inkling2PrefillStep.active,
                r <= 3, let codes4WarpBlk, scales4WarpBlk != nil
            {
                slcDep = Inkling2BytesProjection.slcTouch(
                    codes4WarpBlk, byteCount: 1536 * 1024, orderDep: hidden)
            } else {
                slcDep = nil
            }
            let hi4 = boundsTau(
                codes4, scales4, rowScale4, bound4, bits: 4, hidden, norm, list: empty,
                count: empty, listed: false, tauBits: tauBits, liveRows: lr, slcDep: slcDep)
            let (tau1, list1) = fusedExactTauCompact(
                hidden, norm: norm, tauBits: tauBits, hi4: hi4, state: state,
                preSeed: preSeed, liveRows: lr)
            let picked = adaptiveExactSelect(
                hidden, norm: norm, list1: list1, state: state, tau1: tau1,
                preSeed: preSeed, liveRows: lr)
            return Selection(
                tokens: picked.tokens, nonFinite: picked.flags, candidateCounts: picked.countsOut)
        }
        let (norm, tauBits) = Self.upperNormWithTau(hidden, liveRows: lr)
        let hi4 = boundsTau(
            codes4, scales4, rowScale4, bound4, bits: 4, hidden, norm, list: empty, count: empty,
            listed: false, tauBits: tauBits, liveRows: lr)
        let (tau1, minHb1, state) = exactTauFast(
            hidden, norm: norm, tauBits: tauBits, dep: hi4, liveRows: lr)
        let list1 = compactFast(
            hi4, hi4.dtype == .uint16 ? minHb1 : tau1, inList: empty, counts: state,
            countIdx: 0, fromList: false, liveRows: lr)
        if r <= 8 {
            let picked = adaptiveExactSelect(
                hidden, norm: norm, list1: list1, state: state, tau1: tau1, liveRows: lr)
            return Selection(
                tokens: picked.tokens, nonFinite: picked.flags, candidateCounts: picked.countsOut)
        }
        let list2 = stage2Fused(
            hidden, norm: norm, list1: list1, state: state, tau1: tau1, liveRows: lr)
        let picked = exactSelect(hidden, list: list2, state: state, liveRows: lr)
        return Selection(
            tokens: picked.tokens, nonFinite: picked.flags, candidateCounts: picked.countsOut)
    }

    /// `greedy` with at most one token left out per row: `bans[r]` is that token, -1 for none, and
    /// every row that bans names the same one. Taking a loser out changes no maximum, so a row
    /// keeps its winner unless the winner is the banned token; such a row takes the first maximum
    /// of the exact logits of all other tokens. Without such a row that second stage finds an
    /// empty list and returns at once. `won`: `[1]` uint32, the rows whose winner was banned.
    public func greedy(_ hidden: MLXArray, without bans: [Int32], liveRows: MLXArray? = nil)
        -> (selection: Selection, won: MLXArray)
    {
        let first = greedy(hidden, liveRows: liveRows)
        guard rows > 1, let banned = bans.first(where: { $0 >= 0 }) else {
            return (first, Self.emptyU32)
        }
        precondition(
            bans.count == hidden.dim(0) && Int(banned) < rows
                && bans.allSatisfy { $0 < 0 || $0 == banned },
            "one ban entry per hidden row, all naming the same token")
        let hit = first.tokens .== MLXArray(bans)
        let won = hit.asType(.uint32).sum(keepDims: true)
        let others = rowIndices(without: banned)
        let count = which(won .> Self.emptyU32, MLXArray([UInt32(rows - 1)]), Self.emptyU32)
        let exact = exactLogits(hidden, list: others, count: count)
        let next = firstMaximum(exact, list: others, count: count)
        return (
            Selection(
                tokens: which(hit, next.tokens, first.tokens), nonFinite: first.nonFinite,
                candidateCounts: first.candidateCounts), won
        )
    }

    /// Runs the second stage of `greedy(_:without:)` once with a winner banned, so the first
    /// request that needs it compiles nothing.
    func warmBans() {
        let hidden = MLXRandom.normal([2, columns], key: MLXRandom.key(3)).asType(.bfloat16)
        let winner = greedy(hidden).tokens.asArray(Int32.self)[0]
        let picked = greedy(hidden, without: [winner, -1])
        eval(picked.selection.tokens, picked.won)
    }

    /// Split-K factor for `adaptiveFastSelectNaxKernel` (Stage 3 exact evaluation on M5 NAX).
    /// Must equal `Inkling2Kernels.splitK(columns)` so `ink2_nax_eval8` and union-list exact
    /// evaluation match `Inkling2Kernels.rowProduct`, `prepH256SeedNaxKernel`, and
    /// `fusedExactTauCompactNaxKernel` bit-for-bit (`0-ULP`).
    static func naxExactStageSplitK(_ columns: Int) -> Int {
        Inkling2Kernels.splitK(columns)
    }

    /// Runs `adaptiveFastSelectNaxKernel` directly with caller-supplied candidate lists so tests
    /// can verify both `ink2_nax_eval8` (per-row `rowCand1` fast path) and union-list Stage 2.5 /
    /// Stage 3 `flushExact` parity against `Inkling2Kernels.rowProduct` without requiring M5 NAX
    /// Stage 1 hardware. Populates real `upperNorm(hidden)` in `xMeta[:, 4]` unless caller supplies
    /// an explicit `[8, 8]` `xMeta`.
    func runNaxExactStageForTesting(
        _ hidden: MLXArray,
        rowCand1: MLXArray,
        unionList: MLXArray,
        meta: MLXArray,
        xMeta: MLXArray? = nil
    ) -> Selection {
        precondition(
            hidden.ndim == 2 && hidden.dim(1) == columns && hidden.dtype == .bfloat16
                && (1 ... 8).contains(hidden.dim(0)),
            "adaptiveFastSelectNaxKernel requires bf16 [1...8, K]")
        precondition(rowCand1.shape == [8, 512], "rowCand1 must be [8, 512]")
        precondition(meta.dim(0) >= 256, "meta must hold at least 256 uint32 entries")
        let r = hidden.dim(0)
        let s3TGs = 256
        let s3SK = Self.naxExactStageSplitK(columns)
        precondition(
            s3SK > 0 && s3SK <= 8 && 8 % s3SK == 0,
            "adaptiveFastSelectNaxKernel requires SK dividing 8")
        let rcS2 = r <= 4 ? r : 8
        let tauDep = MLXArray([UInt32(0)])
        let resolvedXMeta: MLXArray
        if let xMeta {
            precondition(
                xMeta.shape == [8, 8] && xMeta.dtype == .float32,
                "xMeta must be [8, 8] f32")
            resolvedXMeta = xMeta
        } else {
            let norms = Self.upperNorm(hidden).asArray(Float.self)
            var xm = [Float](repeating: 0, count: 8 * 8)
            for row in 0 ..< r {
                xm[row * 8 + 4] = norms[row]
            }
            resolvedXMeta = MLXArray(xm, [8, 8])
        }
        let picked = Self.launchCache.launch(
            LaunchKey(
                kind: 26, a: r, b: columns, c: rows, d: (s3TGs << 8) | (rcS2 << 4) | (s3SK << 1))
        ) {
            Self.adaptiveFastSelectNaxKernel.prepare(
                template: [
                    ("K", columns), ("SK", s3SK), ("RC", rcS2), ("TILEGROUPS", s3TGs),
                    ("HAS_LIVE_ROWS", false),
                ],
                grid: (s3TGs * 32 * s3SK, 1, 1), threadGroup: (32 * s3SK, 1, 1),
                outputShapes: [[r], [r], [2]], outputDTypes: [.int32, .int32, .uint32])
        }([
            hidden, weight, softcapTable, rowCand1, unionList, tauDep, meta,
            codes4, scales4, rowMeta4, resolvedXMeta, upperEnvelope, Self.emptyI32,
        ])
        return Selection(tokens: picked[0], nonFinite: picked[1], candidateCounts: picked[2])
    }

    /// M5 NAX `H256 + 4D-SignSym K=256` Exact LM Head (`R <= 8`, `3.00 bpw`).
    private func greedyNax(
        _ hidden: MLXArray, liveRows: MLXArray? = nil, draftTokens: MLXArray? = nil,
        allowL2RAbort: Bool = false, siblingFlag: MLXArray? = nil
    ) -> Selection {
        guard let pack4d = nax4dPack, let rowSc = naxRowScale, let rn4 = naxRnorm4,
            let wBar = naxWBar
        else {
            return greedyDetailed(hidden, liveRows: liveRows).selection
        }
        let r = hidden.dim(0)
        let sk = Inkling2Kernels.splitK(columns)
        precondition(
            (1 ... 8).contains(r) && columns <= 4096 && columns % 256 == 0,
            "greedyNax requires R in 1...8 and K <= 4096 multiple of 256")
        precondition(sk > 0 && sk <= 8 && 8 % sk == 0, "greedyNax requires SK dividing 8")
        let hasLR = liveRows != nil
        let hasDraft: Bool
        let draftsIn: MLXArray
        if let dt = draftTokens, dt.ndim == 1, dt.dtype == .int32, dt.dim(0) > 0, dt.dim(0) <= r {
            hasDraft = true
            draftsIn = dt
        } else {
            hasDraft = false
            draftsIn = Self.emptyI32
        }
        let lrIn = liveRows ?? Self.emptyI32
        let sibIn = siblingFlag ?? Self.zeroI32
        let dSmall = (hasDraft && draftsIn.dim(0) < 8) ? 1 : 0
        let prepTGs = 8
        let prep = Self.launchCache.launch(
            LaunchKey(
                kind: 20, a: r, b: columns, c: rows,
                d: (prepTGs << 10) | (sk << 4) | (allowL2RAbort ? 8 : 0) | (hasLR ? 4 : 0)
                    | (hasDraft ? 2 : 0) | dSmall)
        ) {
            Self.prepH256SeedNaxKernel.prepare(
                template: [
                    ("K", columns), ("N", rows), ("SK", sk), ("HAS_DRAFT", hasDraft),
                    ("HAS_LIVE_ROWS", hasLR), ("ALLOW_L2R", allowL2RAbort),
                ],
                grid: (prepTGs * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[8, columns], [8, 8], [256]],
                outputDTypes: [.float16, .float32, .uint32])
        }([hidden, weight, wBar, softcapTable, upperEnvelope, draftsIn, lrIn, sibIn])
        let xHalf = prep[0]
        let xMeta = prep[1]
        let meta = prep[2]
        let s1XHalf: MLXArray
        if Self.naxSlcTouchMB > 0 && !Inkling2PrefillStep.active && r <= 4,
            let slcDep = Inkling2BytesProjection.slcTouch(
                pack4d, byteCount: Self.naxSlcTouchMB * 1024 * 1024, orderDep: hidden)
        {
            s1XHalf = depends(input: xHalf, dependencies: [slcDep])
        } else {
            s1XHalf = xHalf
        }
        let vPad32 = (rows + 31) & ~31
        let hi4Stride = (rows + 7) & ~7
        let s1SG = Self.certNaxSG
        let rc1Cap = Self.naxRc1Cap
        let numBlks = (vPad32 + s1SG * 32 - 1) / (s1SG * 32)
        let s1 = Self.launchCache.launch(
            LaunchKey(
                kind: 71, a: r, b: columns, c: rows,
                d: (rc1Cap << 8) | (s1SG << 3) | (hasLR ? 1 : 0))
        ) {
            Self.naxSg4TgLutStage1Kernel.prepare(
                template: [
                    ("K", columns), ("N", rows), ("HAS_LIVE_ROWS", hasLR),
                    ("SG", s1SG), ("RC1_CAP", rc1Cap),
                ],
                grid: (numBlks * s1SG * 32, 1, 1), threadGroup: (s1SG * 32, 1, 1),
                outputShapes: [[r, hi4Stride], [8, 512]], outputDTypes: [.uint16, .uint32])
        }([pack4d, rowSc, rn4, s1XHalf, xMeta, lowerEnvelope, lrIn, meta])
        let hi4 = s1[0]
        let rowCand1 = s1[1]
        let ftcTGs = 64
        let ftc = Self.launchCache.launch(
            LaunchKey(kind: 25, a: r, b: columns, c: rows, d: (sk << 1) | (hasLR ? 1 : 0))
        ) {
            Self.fusedExactTauCompactNaxKernel.prepare(
                template: [
                    ("K", columns), ("N", rows), ("SK", sk), ("TILEGROUPS", ftcTGs),
                    ("HAS_LIVE_ROWS", hasLR),
                ],
                grid: (ftcTGs * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows], [1]], outputDTypes: [.uint32, .uint32])
        }([hidden, weight, xMeta, softcapTable, upperEnvelope, meta, hi4, lrIn])
        let unionList = ftc[0]
        let tauDep = ftc[1]
        let s3TGs = 256
        let s3SK = Self.naxExactStageSplitK(columns)
        let rcS2 = r <= 4 ? r : 8
        let picked = Self.launchCache.launch(
            LaunchKey(
                kind: 26, a: r, b: columns, c: rows,
                d: (s3TGs << 8) | (rcS2 << 4) | (s3SK << 1) | (hasLR ? 1 : 0))
        ) {
            Self.adaptiveFastSelectNaxKernel.prepare(
                template: [
                    ("K", columns), ("SK", s3SK), ("RC", rcS2), ("TILEGROUPS", s3TGs),
                    ("HAS_LIVE_ROWS", hasLR),
                ],
                grid: (s3TGs * 32 * s3SK, 1, 1), threadGroup: (32 * s3SK, 1, 1),
                outputShapes: [[r], [r], [2]], outputDTypes: [.int32, .int32, .uint32])
        }([
            hidden, weight, softcapTable, rowCand1, unionList, tauDep, meta,
            codes4, scales4, rowMeta4, xMeta, upperEnvelope, lrIn,
        ])
        return Selection(tokens: picked[0], nonFinite: picked[1], candidateCounts: picked[2])
    }

    /// `greedy` plus the exact-stage logits `[R, N]` (valid at the listed rows) and that list.
    func greedyDetailed(_ hidden: MLXArray, liveRows: MLXArray? = nil) -> (
        selection: Selection, exact: MLXArray, list: MLXArray, count: MLXArray
    ) {
        precondition(
            hidden.ndim == 2 && hidden.dim(1) == columns && hidden.dtype == .bfloat16
                && (1 ... 64).contains(hidden.dim(0)),
            "certified head needs bf16 [1...64, K]")
        let census = Self.censusEnabled
        let lr = (hidden.dim(0) > 1 && !census) ? liveRows : nil
        let (norm, tauBits) = Self.upperNormWithTau(hidden, liveRows: lr)
        let empty = Self.emptyU32
        // Stage 1: LM16-g32 int4 bounds + proxy argmax j* -> 1-row exact MMA tau tightening.
        let hi4 = boundsTau(
            codes4, scales4, rowScale4, bound4, bits: 4, hidden, norm, list: empty, count: empty,
            listed: false, tauBits: tauBits, liveRows: lr, allowGemvMulti: !census)
        let (tau1, minHb1, counts) = exactTau(
            hidden, norm: norm, tauBits: tauBits, dep: hi4, liveRows: lr)
        let list1 = compactFast(
            hi4, hi4.dtype == .uint16 ? minHb1 : tau1, inList: empty, counts: counts,
            countIdx: 0, fromList: false, liveRows: lr)
        // Stage 2: int8 bounds over stage-1 survivors (dense hi8, in-place tau1).
        let hi8 = boundsTau(
            codes8, scales8, rowScale4, bound8, bits: 8, hidden, norm, list: list1, count: counts,
            listed: true, tauBits: tau1, liveRows: lr)
        let list2 = compactFast(
            hi8, tau1, inList: list1, counts: counts, countIdx: 1, fromList: true, liveRows: lr)
        // Stage 3: exact logits of remaining rows; first maximum + mirrored countsOut.
        let exact = exactLogits(hidden, list: list2, count: counts, countIdx: 1, liveRows: lr)
        let picked = firstMaximumWithCounts(exact, list: list2, counts: counts, liveRows: lr)
        let selection = Selection(
            tokens: picked.tokens, nonFinite: picked.flags, candidateCounts: picked.countsOut)
        return (selection, exact, list2, picked.countsOut[1 ..< 2])
    }

    private func exactTauFast(
        _ hidden: MLXArray, norm: MLXArray, tauBits: MLXArray, dep: MLXArray,
        liveRows: MLXArray? = nil
    ) -> (MLXArray, MLXArray, MLXArray) {
        let r = hidden.dim(0)
        let sk = Inkling2Kernels.splitK(columns)
        let hasLR = liveRows != nil
        let isU16 = dep.dtype == .uint16
        let out = Self.launchCache.launch(
            LaunchKey(
                kind: 6, a: r, b: columns, c: rows, d: (sk << 2) | (hasLR ? 2 : 0) | (isU16 ? 1 : 0)
            )
        ) {
            Self.exactTauFastKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K", columns), ("N", rows), ("SK", sk),
                    ("HAS_LIVE_ROWS", hasLR),
                ],
                grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[64], [64], [200]], outputDTypes: [.uint32, .uint32, .uint32])
        }([
            hidden, weight, norm, softcapTable, upperEnvelope, tauBits, dep,
            liveRows ?? Self.emptyI32,
        ])
        return (out[0], out[1], out[2])
    }

    private func stage2Fused(
        _ hidden: MLXArray, norm: MLXArray, list1: MLXArray, state: MLXArray, tau1: MLXArray,
        liveRows: MLXArray? = nil
    ) -> MLXArray {
        let r = hidden.dim(0)
        let rb = r <= 8 ? 1 : r <= 16 ? 2 : r <= 32 ? 4 : 8
        let hasLR = liveRows != nil
        return Self.launchCache.launch(
            LaunchKey(kind: 7, a: r, b: columns, c: rows, d: (rb << 1) | (hasLR ? 1 : 0))
        ) {
            Self.stage2FusedKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K", columns), ("N", rows), ("RB", rb),
                    ("SK", 4), ("TILEGROUPS", Self.exactThreadgroups), ("HAS_LIVE_ROWS", hasLR),
                ],
                grid: (Self.exactThreadgroups * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[r, rows], [rows]], outputDTypes: [.float32, .uint32])
        }([
            codes8, scales8, bound8, hidden, norm, lowerEnvelope, upperEnvelope, list1, state,
            liveRows ?? Self.emptyI32, tau1,
        ])[1]
    }

    /// `DARKBLOOM_INKLING2_TAU_SPEC_SEARCH` (default 1): `fused_exact_tau_compact` runs each live
    /// row's threshold binary search on its own simdgroup, all rows at once, five tree levels per
    /// dependent read (lanes probe the next five levels' nodes, the path is walked by shuffle)
    /// instead of one thread per row reading sixteen probes in a chain inside the row loop. Same
    /// probes on the path, same result: same bits. 0 = the record's serial search.
    static func parseTauSpeculativeSearch(
        environment: [String: String] = Inkling2Env.current
    ) -> Bool {
        Inkling2Env.bool(
            "DARKBLOOM_INKLING2_TAU_SPEC_SEARCH", default: true, environment: environment)
    }

    static let tauSpeculativeSearch: Bool = parseTauSpeculativeSearch()

    private func fusedExactTauCompact(
        _ hidden: MLXArray, norm: MLXArray, tauBits: MLXArray, hi4: MLXArray, state: MLXArray,
        preSeed: Bool, liveRows: MLXArray? = nil
    ) -> (tauOut: MLXArray, list1: MLXArray) {
        let r = hidden.dim(0)
        let sk = Inkling2Kernels.splitK(columns)
        precondition((1 ... 8).contains(r), "fusedExactTauCompact requires R in 1...8")
        precondition(
            sk > 0 && sk <= 8 && 8 % sk == 0, "fusedExactTauCompact requires SK dividing 8")
        let hasLR = liveRows != nil
        let tgCount = min(64, max(1, (rows + 2047) / 2048))
        let out = Self.launchCache.launch(
            LaunchKey(
                kind: 13, a: r, b: columns, c: rows,
                d: (tgCount << 5) | (sk << 2) | (hasLR ? 2 : 0) | (preSeed ? 1 : 0)
                    | (Self.tauSpeculativeSearch ? 1 << 16 : 0))
        ) {
            Self.fusedExactTauCompactKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K", columns), ("N", rows), ("SK", sk),
                    ("TILEGROUPS", tgCount), ("HAS_LIVE_ROWS", hasLR), ("PRE_SEED", preSeed),
                    ("SPEC_SEARCH", Self.tauSpeculativeSearch),
                ],
                grid: (tgCount * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[64], [rows]], outputDTypes: [.uint32, .uint32])
        }([
            hidden, weight, norm, softcapTable, upperEnvelope, tauBits, hi4, state,
            liveRows ?? Self.emptyI32,
        ])
        return (out[0], out[1])
    }

    private func adaptiveExactSelect(
        _ hidden: MLXArray, norm: MLXArray, list1: MLXArray, state: MLXArray, tau1: MLXArray,
        preSeed: Bool = false, liveRows: MLXArray? = nil
    ) -> (tokens: MLXArray, flags: MLXArray, countsOut: MLXArray) {
        let r = hidden.dim(0)
        let sk = Inkling2Kernels.splitK(columns)
        let hasLR = liveRows != nil
        let slimUnr = (Self.certOpt & 2) != 0
        let out = Self.launchCache.launch(
            LaunchKey(
                kind: 9, a: r, b: columns, c: rows,
                d: (sk << 2) | (preSeed ? 2 : 0) | (hasLR ? 1 : 0) | (slimUnr ? 128 : 0))
        ) {
            Self.adaptiveExactSelectKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K", columns),
                    ("SK", sk), ("TILEGROUPS", Self.exactThreadgroups),
                    ("HAS_LIVE_ROWS", hasLR), ("PRE_SEED", preSeed), ("SLIM_UNR", slimUnr),
                ],
                grid: (Self.exactThreadgroups * 32 * sk, 1, 1), threadGroup: (32 * sk, 1, 1),
                outputShapes: [[r], [r], [2]], outputDTypes: [.int32, .int32, .uint32])
        }([
            hidden, weight, softcapTable, list1, state, codes8, scales8, bound8, norm,
            upperEnvelope, tau1, liveRows ?? Self.emptyI32,
        ])
        return (out[0], out[1], out[2])
    }

    private func exactSelect(
        _ hidden: MLXArray, list: MLXArray, state: MLXArray, liveRows: MLXArray? = nil
    ) -> (tokens: MLXArray, flags: MLXArray, countsOut: MLXArray) {
        let r = hidden.dim(0)
        let rb = r <= 8 ? 1 : r <= 16 ? 2 : r <= 32 ? 4 : 8
        let sk = Inkling2Kernels.splitK(columns)
        let hasLR = liveRows != nil
        let out = Self.launchCache.launch(
            LaunchKey(
                kind: 8, a: r, b: columns, c: rows, d: (rb << 3) | (sk << 1) | (hasLR ? 1 : 0))
        ) {
            Self.exactSelectKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K", columns), ("N", rows), ("RB", rb),
                    ("SK", sk), ("TILEGROUPS", Self.exactThreadgroups), ("HAS_LIVE_ROWS", hasLR),
                ],
                grid: (Self.exactThreadgroups * 32 * sk, 1, 1), threadGroup: (32 * sk, 1, 1),
                outputShapes: [[r], [r], [2]], outputDTypes: [.int32, .int32, .uint32])
        }([hidden, weight, softcapTable, list, state, liveRows ?? Self.emptyI32])
        return (out[0], out[1], out[2])
    }

    private func exactTau(
        _ hidden: MLXArray, norm: MLXArray, tauBits: MLXArray, dep: MLXArray,
        liveRows: MLXArray? = nil
    ) -> (MLXArray, MLXArray, MLXArray) {
        let r = hidden.dim(0)
        let sk = Inkling2Kernels.splitK(columns)
        let threads = 32 * sk
        let hasLR = liveRows != nil
        let isU16 = dep.dtype == .uint16
        let out = Self.launchCache.launch(
            LaunchKey(
                kind: 4, a: r, b: columns, c: rows, d: (sk << 2) | (hasLR ? 2 : 0) | (isU16 ? 1 : 0)
            )
        ) {
            Self.exactTauKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K", columns), ("N", rows), ("SK", sk),
                    ("HAS_LIVE_ROWS", hasLR),
                ],
                grid: (r * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[64], [64], [2]], outputDTypes: [.uint32, .uint32, .uint32])
        }([
            hidden, weight, norm, softcapTable, upperEnvelope, tauBits, dep,
            liveRows ?? Self.emptyI32,
        ])
        return (out[0], out[1], out[2])
    }

    /// Exact bf16 logits `[R, N]` of the listed rows (other entries are not written).
    private func exactLogits(
        _ hidden: MLXArray, list: MLXArray, count: MLXArray,
        tileGroups: Int = Inkling2CertifiedHead.exactThreadgroups, countIdx: Int = 0,
        liveRows: MLXArray? = nil
    ) -> MLXArray {
        let r = hidden.dim(0)
        let rb = r <= 8 ? 1 : r <= 16 ? 2 : r <= 32 ? 4 : 8
        let sk = Inkling2Kernels.splitK(columns)
        return Self.launch(
            Self.exactKernel, "exactKernel",
            [hidden, weight, list, count, liveRows ?? Self.emptyI32],
            template: [
                ("T", DType.bfloat16), ("K", columns), ("N", rows), ("RB", rb),
                ("SK", sk), ("TILEGROUPS", tileGroups), ("COUNT_IDX", countIdx),
                ("HAS_LIVE_ROWS", liveRows != nil),
            ],
            grid: (tileGroups * 32 * sk, 1, 1), threadGroup: (32 * sk, 1, 1),
            outputShapes: [[r, rows]], outputDTypes: [.bfloat16])[0]
    }

    /// Per row: the first maximum of the softcapped listed logits and the non-finite flag.
    private func firstMaximum(
        _ exact: MLXArray, list: MLXArray, count: MLXArray, liveRows: MLXArray? = nil
    ) -> (tokens: MLXArray, flags: MLXArray) {
        let r = exact.dim(0)
        let out = Self.launch(
            Self.selectKernel, "selectKernel",
            [exact, softcapTable, list, count, liveRows ?? Self.emptyI32],
            template: [
                ("N", rows), ("THREADS", 256), ("COUNT_IDX", 0), ("HAS_LIVE_ROWS", liveRows != nil),
            ],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r], [r]], outputDTypes: [.int32, .int32])
        return (out[0], out[1])
    }

    /// Greedy variant: mirrors `[count1, count2]` into `countsOut` without an extra `concatenated` dispatch.
    private func firstMaximumWithCounts(
        _ exact: MLXArray, list: MLXArray, counts: MLXArray, liveRows: MLXArray? = nil
    ) -> (tokens: MLXArray, flags: MLXArray, countsOut: MLXArray) {
        let r = exact.dim(0)
        let out = Self.launch(
            Self.selectCountsKernel, "selectKernel",
            [exact, softcapTable, list, counts, liveRows ?? Self.emptyI32],
            template: [
                ("N", rows), ("THREADS", 256), ("COUNT_IDX", 1), ("HAS_LIVE_ROWS", liveRows != nil),
            ],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r], [r], [2]], outputDTypes: [.int32, .int32, .uint32])
        return (out[0], out[1], out[2])
    }

    static func upperNormWithTauState(
        _ hidden: MLXArray, liveRows: MLXArray? = nil
    ) -> (MLXArray, MLXArray, MLXArray) {
        if hidden.ndim == 2, hidden.dtype == .bfloat16, hidden.dim(1) % 8 == 0, hidden.dim(0) > 0 {
            let r = hidden.dim(0)
            let k = hidden.dim(1)
            let hasLR = liveRows != nil
            let out = Self.launchCache.launch(
                LaunchKey(kind: 11, a: r, b: k, c: hasLR ? 1 : 0, d: 0)
            ) {
                Self.upperNormTauStateKernel.prepare(
                    template: [("K", k), ("HAS_LIVE_ROWS", hasLR)],
                    grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[r], [192], [200]], outputDTypes: [.float32, .uint32, .uint32])
            }([hidden, liveRows ?? Self.emptyI32])
            return (out[0], out[1], out[2])
        }
        return (
            upperNorm(hidden, liveRows: liveRows),
            MLXArray([UInt32](repeating: 0, count: 192), [192]),
            MLXArray([UInt32](repeating: 0, count: 200), [200])
        )
    }

    /// `‖h‖₂` per row plus GPU-zeroed `tauBits[192]` for `greedyDetailed`.
    static func upperNormWithTau(_ hidden: MLXArray, liveRows: MLXArray? = nil) -> (
        MLXArray, MLXArray
    ) {
        if hidden.ndim == 2, hidden.dtype == .bfloat16, hidden.dim(1) % 8 == 0, hidden.dim(0) > 0 {
            let r = hidden.dim(0)
            let k = hidden.dim(1)
            let hasLR = liveRows != nil
            let out = Self.launchCache.launch(
                LaunchKey(kind: 5, a: r, b: k, c: hasLR ? 1 : 0, d: 0)
            ) {
                Self.upperNormTauKernel.prepare(
                    template: [("K", k), ("HAS_LIVE_ROWS", hasLR)],
                    grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[r], [192]], outputDTypes: [.float32, .uint32])
            }([hidden, liveRows ?? Self.emptyI32])
            return (out[0], out[1])
        }
        return (
            upperNorm(hidden, liveRows: liveRows),
            MLXArray([UInt32](repeating: 0, count: 192), [192])
        )
    }

    /// `‖h‖₂` per row, scaled against overflow and rounded up generously; +inf when a row is
    /// non-finite or larger than 1e30 in magnitude (then every vocabulary row is a candidate).
    static func upperNorm(_ hidden: MLXArray, liveRows: MLXArray? = nil) -> MLXArray {
        if hidden.ndim == 2, hidden.dtype == .bfloat16, hidden.dim(1) % 8 == 0, hidden.dim(0) > 0 {
            let r = hidden.dim(0)
            let k = hidden.dim(1)
            let hasLR = liveRows != nil
            return Self.launchCache.launch(LaunchKey(kind: 1, a: r, b: k, c: hasLR ? 1 : 0, d: 0)) {
                Self.upperNormKernel.prepare(
                    template: [("K", k), ("HAS_LIVE_ROWS", hasLR)],
                    grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[r]], outputDTypes: [.float32])
            }([hidden, liveRows ?? Self.emptyI32])[0]
        }
        let h = hidden.asType(.float32)
        let peak = abs(h).max(axis: -1)
        let scale = which(peak .> 0, peak, MLXArray(Float(1)))
        let norm =
            scale * sqrt(sum(square(h / scale.expandedDimensions(axis: -1)), axis: -1))
            * Float(1.001)
        let bad = logicalOr(logicalOr(isNaN(norm), isInf(norm)), peak .> Float(1e30))
        return which(bad, MLXArray(Float.infinity), norm)
    }

    /// Greedy proxy pass: skips `lo` DRAM writes, fuses `tau = max(lo)` into `tauBits` (size 64),
    /// and writes dense `hi` for Stage 2 (`listed == true`, zero `-inf` fill).
    private func boundsTau(
        _ codes: MLXArray, _ scales: MLXArray, _ rowScale: MLXArray, _ bound: MLXArray, bits: Int,
        _ x: MLXArray, _ norm: MLXArray, list: MLXArray, count: MLXArray, listed: Bool,
        tauBits: MLXArray, liveRows: MLXArray? = nil, slcDep: MLXArray? = nil,
        allowGemvMulti: Bool = true
    ) -> MLXArray {
        let r = x.dim(0)
        if bits == 4 && !listed && (1 ... 5).contains(r) && tauBits.dim(0) >= 192
            && allowGemvMulti
        {
            let bm = Self.certifiedBM
            let tm = 4
            let groups = (rows + tm * bm - 1) / (tm * bm)
            let threads = 32 * bm
            let hasLR = liveRows != nil && r > 1
            let p2 = Self.certifiedLm16P2
            let useWarpBlk =
                Self.lm16WarpBlkActive && codes === codes4 && scales === scales4
                && codes4WarpBlk != nil && scales4WarpBlk != nil
            let cIn = useWarpBlk ? codes4WarpBlk! : codes
            let sIn = useWarpBlk ? scales4WarpBlk! : scales
            let hasTouch = slcDep != nil
            let inputs =
                [cIn, sIn, rowMeta4, x, norm, lowerEnvelope, liveRows ?? Self.emptyI32, tauBits]
                + (slcDep.map { [$0] } ?? [])
            return Self.launchCache.launch(
                LaunchKey(
                    kind: 2, a: r, b: columns, c: rows,
                    d: (bm << 2) | (hasTouch ? 128 : 0) | (useWarpBlk ? 64 : 0) | (hasLR ? 2 : 0)
                        | (p2 ? 1 : 0))
            ) {
                let kernel = hasTouch ? Self.proxyGemvMultiTouchKernel : Self.proxyGemvMultiKernel
                return kernel.prepare(
                    template: [
                        ("R_CONST", r), ("K", columns), ("N", rows), ("TM", tm), ("BM", bm),
                        ("HAS_LIVE_ROWS", hasLR), ("P2_LM16", p2), ("WARPBLK", useWarpBlk),
                    ],
                    grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [[r, rows]], outputDTypes: [.uint16])
            }(inputs)[0]
        }
        if r == 1 {
            return gemvBounds(
                codes, scales, rowScale, bound, bits: bits, x, norm, list: list, count: count,
                listed: listed, lower: lowerEnvelope, upper: upperEnvelope, tauBits: tauBits
            ).1
        }
        let rb = r <= 8 ? 1 : 2
        let mTiles = r <= 8 ? 1 : (r + 15) / 16
        let sk = listed ? 4 : 1
        let nsg = listed ? 1 : 4
        let groups = listed ? Self.listTileGroups : (rows + 8 * nsg - 1) / (8 * nsg)
        let threads = 32 * sk * nsg
        return Self.launch(
            Self.proxyTileKernel, "proxyTileKernel",
            [
                codes, scales, rowScale, bound, x, norm, lowerEnvelope, upperEnvelope, list, count,
                liveRows ?? Self.emptyI32, tauBits,
            ],
            template: [
                ("T", DType.bfloat16), ("QB", bits), ("K", columns), ("N", rows), ("RB", rb),
                ("SK", sk), ("LIST", listed), ("TAU_MODE", true),
                ("TILEGROUPS", Self.listTileGroups), ("HAS_LIVE_ROWS", liveRows != nil),
            ],
            grid: (groups * threads, mTiles, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[1], [r, rows]], outputDTypes: [.float32, .float32])[1]
    }

    /// One row: the gemv-style proxy kernel. Two to 64 rows: the MMA tile kernel, which reads each
    /// proxy row once for all of them.
    private func bounds(
        _ codes: MLXArray, _ scales: MLXArray, _ rowScale: MLXArray, _ bound: MLXArray, bits: Int,
        _ x: MLXArray, _ norm: MLXArray, list: MLXArray, count: MLXArray, listed: Bool,
        envelope: Envelope? = nil
    ) -> (MLXArray, MLXArray) {
        let r = x.dim(0)
        let lowerEnvelope = envelope?.lower ?? self.lowerEnvelope
        let upperEnvelope = envelope?.upper ?? self.upperEnvelope
        let dummyTau = MLXArray([UInt32](repeating: 0, count: 8), [8])
        if r == 1 {
            return gemvBounds(
                codes, scales, rowScale, bound, bits: bits, x, norm, list: list, count: count,
                listed: listed, lower: lowerEnvelope, upper: upperEnvelope, tauBits: dummyTau)
        }
        let rb = r <= 8 ? 1 : 2
        let mTiles = r <= 8 ? 1 : (r + 15) / 16
        let sk = listed ? 4 : 1
        let nsg = listed ? 1 : 4
        let groups = listed ? Self.listTileGroups : (rows + 8 * nsg - 1) / (8 * nsg)
        let threads = 32 * sk * nsg
        let out = Self.launch(
            Self.proxyTileKernel, "proxyTileKernel",
            [
                codes, scales, rowScale, bound, x, norm, lowerEnvelope, upperEnvelope, list, count,
                Self.emptyI32, dummyTau,
            ],
            template: [
                ("T", DType.bfloat16), ("QB", bits), ("K", columns), ("N", rows), ("RB", rb),
                ("SK", sk), ("LIST", listed), ("TAU_MODE", false),
                ("TILEGROUPS", Self.listTileGroups), ("HAS_LIVE_ROWS", false),
            ],
            grid: (groups * threads, mTiles, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[r, rows], [r, rows]], outputDTypes: [.float32, .float32],
            initValue: listed ? -Float.infinity : nil)
        return (out[0], out[1])
    }

    private func gemvBounds(
        _ codes: MLXArray, _ scales: MLXArray, _ rowScale: MLXArray, _ bound: MLXArray, bits: Int,
        _ x: MLXArray, _ norm: MLXArray, list: MLXArray, count: MLXArray, listed: Bool,
        lower: MLXArray, upper: MLXArray, tauBits: MLXArray
    ) -> (MLXArray, MLXArray) {
        let tauMode = tauBits.dim(0) >= 64
        let bm = 4
        let tm = bits == 4 ? 2 : 4
        let groups =
            listed ? Self.listSimdgroups / bm : (rows + tm * bm - 1) / (tm * bm)
        let out = Self.launch(
            Self.proxyKernel, "proxyKernel",
            [codes, scales, rowScale, bound, x, norm, lower, upper, list, count, tauBits],
            template: [
                ("QB", bits), ("V", x.dim(0)), ("K", columns), ("N", rows), ("BM", bm),
                ("LIST", listed), ("SIMDGROUPS", Self.listSimdgroups),
            ],
            grid: (groups * 32, bm, 1), threadGroup: (32, bm, 1),
            outputShapes: [tauMode ? [1] : [x.dim(0), rows], [x.dim(0), rows]],
            outputDTypes: [.float32, .float32],
            initValue: (listed && !tauMode) ? -Float.infinity : nil)
        return (out[0], out[1])
    }

    private func compactFast(
        _ hi: MLXArray, _ tau: MLXArray, inList: MLXArray, counts: MLXArray,
        countIdx: Int, fromList: Bool, liveRows: MLXArray? = nil
    ) -> MLXArray {
        let isHi16 = hi.dtype == .uint16
        let hasLR = liveRows != nil
        if !fromList && isHi16 && !Self.censusEnabled && (Self.certTailOptActive & 1) != 0 {
            let tgCount = min(64, max(1, (rows + 2047) / 2048))
            return Self.launchCache.launch(
                LaunchKey(kind: 12, a: rows, b: countIdx, c: hasLR ? 1 : 0, d: tgCount)
            ) {
                Self.compactFastU4Kernel.prepare(
                    template: [
                        ("N", rows), ("COUNT_IDX", countIdx), ("HAS_LIVE_ROWS", hasLR),
                        ("TILEGROUPS", tgCount),
                    ],
                    grid: (tgCount * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[rows]], outputDTypes: [.uint32])
            }([hi, tau, counts, liveRows ?? Self.emptyI32])[0]
        }
        let threads = !fromList && isHi16 ? (rows + 3) / 4 : rows
        let gridThreads = (threads + 255) / 256 * 256
        return Self.launch(
            Self.compactFastKernel, "compactKernel",
            [hi, tau, inList, counts, liveRows ?? Self.emptyI32],
            template: [
                ("N", rows), ("FROM_LIST", fromList), ("HI16", isHi16),
                ("COUNT_IDX", countIdx), ("HAS_LIVE_ROWS", hasLR),
            ],
            grid: (gridThreads, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows]], outputDTypes: [.uint32])[0]
    }

    private func compact(
        _ hi: MLXArray, _ tau: MLXArray, inList: MLXArray? = nil, inCount: MLXArray? = nil,
        fromList: Bool = false, liveRows: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        let empty = Self.emptyU32
        let isHi16 = hi.dtype == .uint16
        let hasLR = liveRows != nil
        let out = Self.launch(
            Self.compactKernel, "compactKernel",
            [hi, tau, inList ?? empty, inCount ?? empty, liveRows ?? Self.emptyI32],
            template: [
                ("N", rows), ("FROM_LIST", fromList), ("HI16", isHi16), ("HAS_LIVE_ROWS", hasLR),
            ],
            grid: ((rows + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows], [1]], outputDTypes: [.uint32, .uint32], initValue: 0)
        return (out[0], out[1])
    }

    /// Tests only: every temperature-only row takes the full-vocabulary fallback
    /// (`DARKBLOOM_INKLING2_CERTIFIED_FORCE_FALLBACK=1`).
    static func parseForceRaceFallback(
        environment: [String: String] = Inkling2Env.current
    ) -> Bool {
        Inkling2Env.bool(
            "DARKBLOOM_INKLING2_CERTIFIED_FORCE_FALLBACK", default: false, environment: environment)
    }

    static let forceRaceFallback: Bool = parseForceRaceFallback()

    /// Score bounds `F / T - ln(noise)` from F bounds, widened for the float error of this
    /// arithmetic and of the engine's own `F / T` (an upper bound of -inf stays -inf).
    private static let scoreKernel = nonNAXMetalKernel(
        name: "inkling2_certified_scores",
        inputNames: ["lo", "hi", "divisor", "noise"],
        outputNames: ["slo", "shi"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint r = i / uint(N);
            const float t = divisor[r];
            const float ln = log(noise[i]);
            const float a = lo[i] / t;
            const float b = hi[i] / t;
            slo[i] = (a - ln) - (fabs(a) + fabs(ln)) * 1e-5f - 1e-6f;
            shi[i] = hi[i] == -INFINITY
                ? -INFINITY : (b - ln) + (fabs(b) + fabs(ln)) * 1e-5f + 1e-6f;
            """)

    /// Threadgroups per row in the race certification's first pass.
    static let raceGroups = 32

    /// Race certification, first pass (`raceGroups` threadgroups of 256 per row): over its share of
    /// the vocabulary, each threadgroup keeps the best exact candidate score `F / T - ln(noise)`
    /// (first index on ties), the runner-up among candidates, the largest upper bound of every
    /// other row and whether any of those was NaN.
    private static let racePartialKernel = nonNAXMetalKernel(
        name: "inkling2_certified_race_partial",
        inputNames: ["logits", "table", "mask", "noise", "divisor", "shi1", "shi2", "hi8"],
        outputNames: ["pb1", "pi1", "pb2", "pout", "pbad"],
        source: racePartialSource,
        header: Inkling2Scratch.metalSource)

    static var racePartialSource: String {
        return """
            const uint tg = threadgroup_position_in_grid.x;
            const uint r = tg / uint(G);
            const uint g = tg % uint(G);
            const uint tid = thread_index_in_threadgroup;
            const float t = divisor[r];
            float b1 = -INFINITY;
            uint i1 = 0xFFFFFFFFu;
            float b2 = -INFINITY;
            float out = -INFINITY;
            uint bad = 0u;
            for (uint j = g * 256u + tid; j < uint(N); j += uint(G) * 256u) {
                const size_t at = size_t(r) * N + j;
                if (mask[j] != 0u) {
                    const float f = table[as_type<ushort>(logits[at])];
                    const float sc = f / t - log(noise[at]);
                    bad |= isnan(sc) ? 1u : 0u;
                    if (sc > b1) {
                        b2 = max(b2, b1);
                        b1 = sc;
                        i1 = j;
                    } else {
                        b2 = max(b2, sc);
                    }
                } else {
                    const float h = hi8[at] == -INFINITY ? shi1[at] : min(shi1[at], shi2[at]);
                    bad |= isnan(h) ? 1u : 0u;
                    out = max(out, h);
                }
            }
            alignas(16) threadgroup float tb1[256];
            alignas(16) threadgroup uint ti1[256];
            alignas(16) threadgroup float tb2[256];
            alignas(16) threadgroup float tout[256];
            alignas(16) threadgroup uint tbad[256];
            tb1[tid] = b1;
            ti1[tid] = i1;
            tb2[tid] = b2;
            tout[tid] = out;
            tbad[tid] = bad;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint h = 128u; h > 0u; h >>= 1) {
                if (tid < h) {
                    const float ob1 = tb1[tid + h];
                    const uint oi1 = ti1[tid + h];
                    const float ob2 = tb2[tid + h];
                    if (ob1 > tb1[tid] || (ob1 == tb1[tid] && oi1 < ti1[tid])) {
                        tb2[tid] = max(max(tb2[tid], tb1[tid]), ob2);
                        tb1[tid] = ob1;
                        ti1[tid] = oi1;
                    } else {
                        tb2[tid] = max(tb2[tid], max(ob1, ob2));
                    }
                    tout[tid] = max(tout[tid], tout[tid + h]);
                    tbad[tid] |= tbad[tid + h];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                pb1[tg] = tb1[0];
                pi1[tg] = ti1[0];
                pb2[tg] = tb2[0];
                pout[tg] = tout[0];
                pbad[tg] = tbad[0];
            }
            // After the tree's last barrier only thread 0 reads, and only entry 0: each
            // of the 256 threads zeroes its own entry, thread 0 after its reads.
            threadgroup_zero_owned(tb1, tid);
            threadgroup_zero_owned(ti1, tid);
            threadgroup_zero_owned(tb2, tid);
            threadgroup_zero_owned(tout, tid);
            threadgroup_zero_owned(tbad, tid);
            """
    }

    /// Race certification, second pass (one thread per row): merges the row's partials; the row
    /// is certified when no score or bound was NaN, the best score and the row's hidden norm are
    /// finite, and the best beats the runner-up and every other row's upper bound by the margin.
    /// Equal best scores leave the runner-up equal to the best, so ties are never certified.
    private static let raceFinalKernel = nonNAXMetalKernel(
        name: "inkling2_certified_race_final",
        inputNames: ["pb1", "pi1", "pb2", "pout", "pbad", "margin", "norm"],
        outputNames: ["best", "certified"],
        source: """
            const uint r = thread_position_in_grid.x;
            float b1 = -INFINITY;
            uint i1 = 0xFFFFFFFFu;
            float b2 = -INFINITY;
            float out = -INFINITY;
            uint bad = 0u;
            for (uint g = 0; g < uint(G); g++) {
                const uint at = r * uint(G) + g;
                const float ob1 = pb1[at];
                const uint oi1 = pi1[at];
                const float ob2 = pb2[at];
                if (ob1 > b1 || (ob1 == b1 && oi1 < i1)) {
                    b2 = max(max(b2, b1), ob2);
                    b1 = ob1;
                    i1 = oi1;
                } else {
                    b2 = max(b2, max(ob1, ob2));
                }
                out = max(out, pout[at]);
                bad |= pbad[at];
            }
            const float m = margin[r];
            const bool ok = bad == 0u && isfinite(b1) && isfinite(norm[r])
                && b1 - b2 > m && b1 - out > m;
            best[r] = int(i1);
            certified[r] = ok ? 1 : 0;
            """)

    /// Marks the listed rows (`[N]` uint32, 1 = listed).
    private static let maskKernel = nonNAXMetalKernel(
        name: "inkling2_certified_mask",
        inputNames: ["list", "count"],
        outputNames: ["mask"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i < count[0]) {
                mask[list[i]] = 1u;
            }
            """)

    private var cachedRowIndices: MLXArray?
    private let indicesLock = NSLock()
    private var rowIndices: MLXArray {
        indicesLock.withLock {
            if let cachedRowIndices { return cachedRowIndices }
            let indices = MLXArray(Array(UInt32(0) ..< UInt32(rows)), [rows])
            cachedRowIndices = indices
            return indices
        }
    }

    private var cachedOthers: (token: Int32, list: MLXArray)?
    /// Every vocabulary row but `token`, in order; `token` itself fills the last place, which a
    /// count of `rows - 1` never reads.
    private func rowIndices(without token: Int32) -> MLXArray {
        indicesLock.withLock {
            if let cachedOthers, cachedOthers.token == token { return cachedOthers.list }
            var others = Array(UInt32(0) ..< UInt32(rows))
            others.append(others.remove(at: Int(token)))
            let list = MLXArray(others, [rows])
            cachedOthers = (token, list)
            return list
        }
    }

    /// Tokens for `hidden` (`[R, K]` bf16, 1 <= R <= 64) as the default sampler would draw them
    /// from the full product's logits `F = softcap(rowProduct(h, W))`:
    /// - greedy rows: the first maximum of F (always certified);
    /// - other rows: `argmax(softmax(F / temperature) / noise)` with the sampler's own divisor and
    ///   noise. The bounds become score bounds `F / T - ln(noise)`; the exact candidates' best
    ///   score must beat the runner-up and every other row's upper bound by a margin covering
    ///   `fast::exp` and three roundings, because the softmax normalizer is never known. Rows
    ///   that miss the margin take the sampler's own ops over exact logits of every vocabulary
    ///   row, computed in the same graph (a list of all rows when needed, empty otherwise).
    public func select(
        _ hidden: MLXArray, greedy: [Bool], temperature: MLXArray?, noise: MLXArray?,
        liveRows: MLXArray? = nil, draftTokens: MLXArray? = nil, allowL2RAbort: Bool = false,
        disableL2RFlag: MLXArray? = nil
    ) -> Selection {
        precondition(greedy.count == hidden.dim(0), "one row kind per hidden row")
        guard let noise, greedy.contains(false) else {
            return self.greedy(
                hidden, liveRows: liveRows, draftTokens: draftTokens, allowL2RAbort: allowL2RAbort,
                disableL2RFlag: disableL2RFlag)
        }
        let r = hidden.dim(0)
        let norm = Self.upperNorm(hidden)
        let empty = MLXArray([UInt32(0)])
        let divisor = temperature ?? MLXArray.ones([r, 1], dtype: .float32)
        let greedyRows = MLXArray(greedy).reshaped([r, 1])
        // Margin in log units: fast::exp is within (3 + 2|y|) ulp with |y| <= 60 / T, plus the
        // product, the division and the score arithmetic; greedy rows need none.
        let margin = which(
            greedyRows, MLXArray(Float(0)),
            Float(1e-3) + Float(4 * 0x1p-23) * (Float(3) + Float(240) / divisor)
        ).squeezed(axis: -1)
        func scores(_ lo: MLXArray, _ hi: MLXArray) -> (MLXArray, MLXArray) {
            let out = Self.launch(
                Self.scoreKernel, "scoreKernel",
                [lo, hi, divisor, noise], template: [("N", rows)],
                grid: (r * rows, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[r, rows], [r, rows]], outputDTypes: [.float32, .float32])
            return (out[0], out[1])
        }

        // Stage 1: LM16-g32 int4 score bounds for every row.
        let (lo4, hi4) = bounds(
            codes4, scales4, rowScale4, bound4, bits: 4, hidden, norm, list: empty, count: empty,
            listed: false)
        let (sLo1, sHi1) = scores(lo4, hi4)
        let tau1 = sLo1.max(axis: -1)
        let (list1, count1) = compact(sHi1, tau1 - margin)

        // Stage 2: int8 score bounds for the stage-1 rows (-inf elsewhere).
        let (lo8, hi8) = bounds(
            codes8, scales8, rowScale4, bound8, bits: 8, hidden, norm, list: list1, count: count1,
            listed: true)
        let (sLo2, sHi2) = scores(lo8, hi8)
        let tau2 = maximum(tau1, sLo2.max(axis: -1))
        let (list2, count2) = compact(sHi2, tau2 - margin)

        // Stage 3: exact logits of the candidates; greedy rows pick the first maximum of F.
        let exactA = exactLogits(hidden, list: list2, count: count2)
        let picked = firstMaximum(exactA, list: list2, count: count2)

        // Temperature rows: certify the race among exact candidates against every other row.
        let mask = Self.launch(
            Self.maskKernel, "maskKernel",
            [list2, count2], template: [("N", rows)],
            grid: ((rows + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows]], outputDTypes: [.uint32], initValue: 0)[0]
        let groups = Self.raceGroups
        let partial = Self.launch(
            Self.racePartialKernel, "racePartialKernel",
            [exactA, softcapTable, mask, noise, divisor, sHi1, sHi2, hi8],
            template: [("N", rows), ("G", groups)],
            grid: (r * groups * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r * groups], [r * groups], [r * groups], [r * groups], [r * groups]],
            outputDTypes: [.float32, .uint32, .float32, .float32, .uint32])
        let verdict = Self.launch(
            Self.raceFinalKernel, "raceFinalKernel",
            partial + [margin, norm], template: [("G", groups)],
            grid: (r, 1, 1), threadGroup: (r, 1, 1),
            outputShapes: [[r], [r]], outputDTypes: [.int32, .int32])
        let best = verdict[0]
        let certified = verdict[1] .!= Int32(0)
        let resolved = logicalOr(
            greedyRows.squeezed(axis: -1), Self.forceRaceFallback ? MLXArray(false) : certified)

        // Fallback: every vocabulary row exact (only when some row is unresolved), then the
        // sampler's ops: softmax(F / T) / noise, first maximum; non-finite flags of F.
        let fallbackCount = which(
            any(logicalNot(resolved)), MLXArray([UInt32(rows)]), MLXArray([UInt32(0)]))
        // One tile per threadgroup: the full pass runs at rowProduct's parallelism, and an empty
        // list costs one early exit per threadgroup.
        let exactB = exactLogits(
            hidden, list: rowIndices, count: fallbackCount, tileGroups: (rows + 7) / 8)
        let fB = softcapTable[exactB.view(dtype: .uint16).asType(.int32)]
        let xB = temperature.map { fB / $0 } ?? fB
        let fullToken = argMax(softmax(xB, axis: -1) / noise, axis: -1).asType(.int32)
        let fullFlag = isNaN(sum(fB - fB, axes: [1])).asType(.int32)

        let race = which(Self.forceRaceFallback ? MLXArray(false) : certified, best, fullToken)
        let tokens = which(greedyRows.squeezed(axis: -1), picked.tokens, race)
        let flags = which(resolved, picked.flags, fullFlag)
        return Selection(
            tokens: tokens, nonFinite: flags,
            candidateCounts: concatenated([count1, count2, fallbackCount], axis: 0))
    }

    // MARK: Primitives for other readers of the unembedding

    /// Which in-memory proxy of the unembedding bounds the products.
    public enum Proxy: Sendable {
        /// Symmetric int6 codes per 64 columns (0.375 of the bf16 bytes); meant for every row.
        case int6
        /// Symmetric int8 codes per 64 columns (0.5 of the bf16 bytes); tighter, meant for the
        /// rows a first pass left in reach.
        case int8
    }

    /// Bounds of `envelope.table[bf16(a)]` for every listed vocabulary row j, where
    /// `a = hidden[r] · w_j` is accumulated in FP32 in any order (`rowProduct`'s MMA tile, or a
    /// GEMM with FP32 accumulation; products of bf16 values are exact) and rounded to bf16 to
    /// nearest even.
    ///
    /// - `hidden`: `[R, K]` bf16, 1 <= R <= 64. One proxy read serves all R rows.
    /// - `envelope`: nil for the head's softcap (bounds of the engine's logits);
    ///   `Envelope.identity()` for bounds of the bf16 product itself; any other `Envelope` for
    ///   bounds of that map of it.
    /// - `rows`: nil bounds every vocabulary row; otherwise only the first `count[0]` entries of
    ///   the `[N]` uint32 list, and every other entry of both outputs is -inf.
    ///
    /// Returns `[R, N]` float32 `(lower, upper)`. A hidden row that is non-finite or holds a value
    /// above 1e30 in magnitude gets the envelope's extremes (the map's minimum and maximum over
    /// every non-NaN bf16 value: -inf and +inf for the identity), so every vocabulary row stays in
    /// reach of `candidates`.
    public func proxyBounds(
        _ hidden: MLXArray, proxy: Proxy = .int6, envelope: Envelope? = nil,
        rows list: (indices: MLXArray, count: MLXArray)? = nil
    ) -> (lower: MLXArray, upper: MLXArray) {
        precondition(
            hidden.ndim == 2 && hidden.dim(1) == columns && hidden.dtype == .bfloat16
                && (1 ... 64).contains(hidden.dim(0)),
            "proxy bounds need bf16 [1...64, K]")
        let empty = MLXArray([UInt32(0)])
        let (codes, scales, bound, bits) =
            proxy == .int6 ? (codes4, scales4, bound4, 4) : (codes8, scales8, bound8, 8)
        let out = bounds(
            codes, scales, rowScale4, bound, bits: bits, hidden, Self.upperNorm(hidden),
            list: list?.indices ?? empty, count: list?.count ?? empty, listed: list != nil,
            envelope: envelope)
        return (out.0, out.1)
    }

    /// The vocabulary rows j with `upper[r, j] >= threshold[r]` for some row r (`[R, N]` and `[R]`
    /// float32), as a device list: `indices` `[N]` uint32 (any order; the first `count[0]` are
    /// valid) and `count` `[1]` uint32. No host round trip.
    public func candidates(upper: MLXArray, atLeast threshold: MLXArray) -> (
        indices: MLXArray, count: MLXArray
    ) {
        precondition(
            upper.ndim == 2 && upper.dim(1) == rows && threshold.shape == [upper.dim(0)],
            "candidates need [R, N] upper bounds and [R] thresholds")
        let out = compact(upper.asType(.float32), threshold.asType(.float32))
        return (out.0, out.1)
    }

    /// The bf16 products `hidden[r] · w_j` of the listed vocabulary rows (the first `count[0]`
    /// entries of `indices`, `[N]` uint32), bit-equal to
    /// `Inkling2Kernels.rowProduct(hidden, transposedWeight: weight)` at those entries: the same
    /// MMA tile and K order, reading weight rows through the list. `hidden`: `[R, K]` bf16,
    /// 1 <= R <= 64. Returns `[R, N]` bf16; entries off the list are not written (undefined).
    public func exactProducts(_ hidden: MLXArray, indices: MLXArray, count: MLXArray) -> MLXArray {
        precondition(
            hidden.ndim == 2 && hidden.dim(1) == columns && hidden.dtype == .bfloat16
                && (1 ... 64).contains(hidden.dim(0)) && indices.shape == [rows]
                && indices.dtype == .uint32 && count.shape == [1] && count.dtype == .uint32,
            "exact products need bf16 [1...64, K], a [N] uint32 list and a [1] uint32 count")
        return exactLogits(hidden, list: indices, count: count)
    }

    private func shortlistQ4(for list: MLXArray) -> (
        codes: MLXArray, scales: MLXArray, rowScale: MLXArray
    ) {
        if let cached = shortlistQ4Lock.withLock({
            cachedShortlistQ4.flatMap {
                $0.list === list ? ($0.codes4, $0.scales4, $0.rowScale4) : nil
            }
        }) {
            return cached
        }
        let idx = list.asType(.int32)
        let c4 = take(codes4, idx, axis: 0)
        let s4 = take(scales4, idx, axis: 0)
        let rs4 = take(rowScale4, idx, axis: 0)
        eval(c4, s4, rs4)
        return shortlistQ4Lock.withLock {
            if let existing = cachedShortlistQ4, existing.list === list {
                return (existing.codes4, existing.scales4, existing.rowScale4)
            }
            cachedShortlistQ4 = ShortlistQ4(list: list, codes4: c4, scales4: s4, rowScale4: rs4)
            return (c4, s4, rs4)
        }
    }

    /// Caches (by list identity) a GPU-packed shortlist slice directly from `self.weight`:
    /// FWHT-256 antipodal 4D-VQ (`2.25 bpw`, `-15.2 MB/round` vs Q3) when enabled and `naxWBar`
    /// is available, otherwise stock 3-bit LM8-g32-s4.
    private func shortlistQ3(for list: MLXArray) -> ShortlistQ3 {
        if let cached = shortlistQ4Lock.withLock({
            cachedShortlistQ3.flatMap { $0.list === list ? $0 : nil }
        }) {
            return cached
        }
        let n = list.dim(0)
        let blks = (n + 3) / 4
        let ni = columns / 256
        let built: ShortlistQ3
        if Self.dsparkShortlistVQEnabled, columns <= 4096, let wBar = naxWBar {
            let out = Self.packShortlistVQKernel(
                [weight, list, wBar],
                template: [("K", columns), ("N", n)],
                grid: (blks * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[blks, ni * 64], [blks, ni * 8], [blks, 4]],
                outputDTypes: [.uint32, .uint32, .float32])
            eval(out[0], out[1], out[2])
            built = ShortlistQ3(
                list: list, codes3: out[0], scales3: out[1], rowScale3: out[2], isVQ225: true)
        } else {
            let tgs = (blks + 3) / 4
            let out = packShortlistVQEnabledFallback(
                list: list, blks: blks, ni: ni, tgs: tgs, n: n)
            built = ShortlistQ3(
                list: list, codes3: out[0], scales3: out[1], rowScale3: out[2], isVQ225: false)
        }
        return shortlistQ4Lock.withLock {
            if let existing = cachedShortlistQ3, existing.list === list { return existing }
            cachedShortlistQ3 = built
            return built
        }
    }

    private func packShortlistVQEnabledFallback(
        list: MLXArray, blks: Int, ni: Int, tgs: Int, n: Int
    ) -> [MLXArray] {
        let out = Self.packShortlistQ3Kernel(
            [weight, list],
            template: [("K", columns), ("N", n)],
            grid: (tgs * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[blks, ni * 96], [blks, ni * 4], [blks, 4]],
            outputDTypes: [.uint32, .uint32, .float32])
        eval(out[0], out[1], out[2])
        return out
    }

    func prepareDSparkShortlistQ3(bits: Int, list: MLXArray) -> ShortlistQ3? {
        guard bits != 8, Self.dsparkVQActive, Self.dsparkQ4Enabled, Self.dsparkShortlistBits == 3,
            columns % 256 == 0, columns <= 4096
        else { return nil }
        return shortlistQ3(for: list)
    }

    /// Test-only helper to exercise the 2.25 bpw FWHT-256 4D-VQ shortlist Metal kernels directly
    /// on M1-M4 hosts (where `naxWBar` is normally nil) without altering production residency.
    func dsparkShortlistVQLogitsForTesting(_ inputRows: MLXArray, list: MLXArray) -> MLXArray {
        precondition(
            columns % 256 == 0 && columns <= 4096 && inputRows.ndim == 2
                && inputRows.dim(1) == columns && inputRows.dtype == .bfloat16)
        let n = list.dim(0)
        let blks = (n + 3) / 4
        let ni = columns / 256
        let wBar: MLXArray
        if let existing = naxWBar {
            wBar = existing
        } else {
            // Chunked FP32 row mean avoids materializing a full `[rows, columns]` FP32 copy.
            let chunkRows = 4096
            var acc = MLXArray.zeros([columns], dtype: .float32)
            for start in stride(from: 0, to: rows, by: chunkRows) {
                let end = min(start + chunkRows, rows)
                acc = acc + weight[start ..< end].asType(.float32).sum(axis: 0)
            }
            wBar = acc / Float(rows)
        }
        let packed = Self.packShortlistVQKernel(
            [weight, list, wBar],
            template: [("K", columns), ("N", n)],
            grid: (blks * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[blks, ni * 64], [blks, ni * 8], [blks, 4]],
            outputDTypes: [.uint32, .uint32, .float32])
        let v = inputRows.dim(0)
        let bm = Self.dsparkQ3BM
        let groups = (blks + bm - 1) / bm
        let threads = 32 * bm
        let prep = Self.prepShortlistFWHTKernel(
            [inputRows, wBar],
            template: [("K", columns)],
            grid: (v * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[v, columns], [v, 2]], outputDTypes: [.float16, .float32])
        return Self.dsparkShortlistVQGemvKernel(
            [packed[0], packed[1], packed[2], prep[0], prep[1]],
            template: [("K", columns), ("N", n), ("BM", bm), ("R_CONST", v)],
            grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[v, n]], outputDTypes: [.bfloat16])[0]
    }

    private static let shortlistTouchKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_q3_slc_touch",
        inputNames: ["codes", "scales", "orderDep"],
        outputNames: ["out"],
        source: """
            (void)orderDep;
            const bool isScale = threadgroup_position_in_grid.x == 15u;
            const device uint4* src = (const device uint4*)(isScale ? scales : codes);
            const uint stride = (isScale ? 1u : 15u) * 256u;
            const uint end = isScale ? SCALE_VECS : CODE_VECS;
            uint i = isScale ? thread_index_in_threadgroup : thread_position_in_grid.x;
            uint acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
            for (; i + 3u * stride < end; i += 4u * stride) {
                const uint4 v0 = src[i], v1 = src[i + stride];
                const uint4 v2 = src[i + 2u * stride], v3 = src[i + 3u * stride];
                acc0 ^= v0.x ^ v0.y ^ v0.z ^ v0.w;
                acc1 ^= v1.x ^ v1.y ^ v1.z ^ v1.w;
                acc2 ^= v2.x ^ v2.y ^ v2.z ^ v2.w;
                acc3 ^= v3.x ^ v3.y ^ v3.z ^ v3.w;
            }
            for (; i < end; i += stride) {
                const uint4 v = src[i];
                acc0 ^= v.x ^ v.y ^ v.z ^ v.w;
            }
            const uint acc = simd_xor((acc0 ^ acc1) ^ (acc2 ^ acc3));
            if (thread_index_in_simdgroup == 0u) {
                out[threadgroup_position_in_grid.x * 8u + simdgroup_index_in_threadgroup] = acc;
            }
            """, ensureRowContiguous: false)

    static func touchDSparkShortlist(
        _ weights: ShortlistQ3, after down: MLXArray
    ) -> MLXArray {
        let totalVecs = 512 * 1024 / 16
        let scaleDiv = weights.isVQ225 ? 9 : 25
        let scaleVecs = min(weights.scales3.nbytes / 16, totalVecs / scaleDiv)
        let codeVecs = min(weights.codes3.nbytes / 16, totalVecs - scaleVecs)
        return Self.launchCache.launch(LaunchKey(kind: 14, a: codeVecs, b: scaleVecs, c: 0, d: 0)) {
            Self.shortlistTouchKernel.prepare(
                template: [("CODE_VECS", codeVecs), ("SCALE_VECS", scaleVecs)],
                grid: (16 * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[16 * 8]], outputDTypes: [.uint32])
        }([weights.codes3, weights.scales3, down])[0]
    }

    func dsparkShortlistQ3Logits(_ inputRows: MLXArray, weights q3: ShortlistQ3) -> MLXArray {
        let v = inputRows.dim(0)
        let outCols = q3.list.dim(0)
        let blks = (outCols + 3) / 4
        if q3.isVQ225, let wBar = naxWBar {
            let bm = Self.dsparkQ3BM
            let groups = (blks + bm - 1) / bm
            let threads = 32 * bm
            let prep = Self.launchCache.launch(LaunchKey(kind: 61, a: v, b: columns, c: 0, d: 0)) {
                Self.prepShortlistFWHTKernel.prepare(
                    template: [("K", columns)],
                    grid: (v * 256, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[v, columns], [v, 2]], outputDTypes: [.float16, .float32])
            }([inputRows, wBar])
            return Self.launchCache.launch(
                LaunchKey(kind: 62, a: v, b: outCols, c: columns, d: bm)
            ) {
                Self.dsparkShortlistVQGemvKernel.prepare(
                    template: [("K", columns), ("N", outCols), ("BM", bm), ("R_CONST", v)],
                    grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [[v, outCols]], outputDTypes: [.bfloat16])
            }([q3.codes3, q3.scales3, q3.rowScale3, prep[0], prep[1]])[0]
        }
        let p2 = Self.dsparkQ3P2Lut
        let bm = Self.dsparkQ3BM
        let groups = (blks + bm - 1) / bm
        let threads = 32 * bm
        let lowReg = Self.dsparkQ3LowReg && (v == 3 || v == 4)
        return Self.launchCache.launch(
            LaunchKey(
                kind: 10, a: v, b: outCols, c: columns,
                d: (bm << 2) | (p2 ? 2 : 0) | (lowReg ? 1 : 0))
        ) {
            Self.dsparkBaseQ3GemvKernel.prepare(
                template: [
                    ("K", columns), ("N", outCols), ("BM", bm), ("R_CONST", v),
                    ("P2_LUT", p2), ("LOWREG", lowReg),
                ],
                grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[v, outCols]], outputDTypes: [.bfloat16])
        }([q3.codes3, q3.scales3, q3.rowScale3, inputRows])[0]
    }

    /// Single-pass approximate unembedding `rows @ W_q^T` (`[V, N]` or `[V, M]` bf16) for DSpark.
    /// Listed non-8-bit calls default to contiguous 3-bit LM8-g32-s4 (`58.2 MB`, `-24%` DRAM vs Q4)
    /// when `V <= 5`; `INKLING2_CERTIFIED_DSPARK_BITS=4` or `V > 5` uses LM16-g32 int4.
    public func approximateBaseLogits(
        _ inputRows: MLXArray, bits: Int = 6, rows list: MLXArray? = nil
    ) -> MLXArray {
        precondition(
            (bits == 4 || bits == 5 || bits == 6 || bits == 8) && inputRows.ndim == 2
                && inputRows.dim(1) == columns && inputRows.dtype == .bfloat16
                && inputRows.dim(0) > 0,
            "approximateBaseLogits needs bits 4, 5, 6 or 8 and bf16 [V, K]")
        if let list { precondition(list.ndim == 1 && list.dtype == .uint32 && list.dim(0) > 0) }
        let outCols = list?.dim(0) ?? rows
        let v = inputRows.dim(0)
        if bits != 8, let list, Self.dsparkVQActive, Self.dsparkQ4Enabled,
            Self.dsparkShortlistBits == 3, v <= 5, columns % 256 == 0, columns <= 4096
        {
            return dsparkShortlistQ3Logits(inputRows, weights: shortlistQ3(for: list))
        }
        let (codes, scales, rsc, effectiveBits, listed, listInput):
            (MLXArray, MLXArray, MLXArray, Int, Bool, MLXArray)
        let empty = Self.emptyU32
        if bits == 8 || !Self.dsparkVQActive || ((bits == 5 || bits == 6) && list == nil) {
            (codes, scales, rsc, effectiveBits, listed, listInput) = (
                codes8, scales8, rowScale4, 8, list != nil, list ?? empty
            )
        } else if let list, Self.dsparkQ4Enabled {
            let q4 = shortlistQ4(for: list)
            (codes, scales, rsc, effectiveBits, listed, listInput) = (
                q4.codes, q4.scales, q4.rowScale, 4, false, empty
            )
        } else {
            (codes, scales, rsc, effectiveBits, listed, listInput) = (
                codes4, scales4, rowScale4, 4, list != nil, list ?? empty
            )
        }
        if v == 1 || (v <= 5 && effectiveBits == 4 && !listed) {
            let fastQ4 = (effectiveBits == 4 && !listed)
            let bm = fastQ4 ? 8 : 4
            let tm = fastQ4 ? 4 : (effectiveBits == 4 ? 2 : 4)
            let groups = (outCols + tm * bm - 1) / (tm * bm)
            let threads = 32 * bm
            return Self.launchCache.launch(
                LaunchKey(
                    kind: 3, a: v, b: outCols, c: columns,
                    d: (effectiveBits << 9) | (tm << 5) | (bm << 1) | (listed ? 1 : 0))
            ) {
                Self.dsparkBaseGemvKernel.prepare(
                    template: [
                        ("QB", effectiveBits), ("K", columns), ("N", outCols), ("TM", tm),
                        ("BM", bm),
                        ("LISTED", listed), ("R_CONST", v),
                    ],
                    grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
                    outputShapes: [[v, outCols]], outputDTypes: [.bfloat16])
            }([codes, scales, rsc, inputRows, listInput])[0]
        }
        if v <= 64 {
            return approximateBaseLogitsChunk(
                inputRows, codes: codes, scales: scales, rowScale: rsc, bits: effectiveBits,
                list: listInput, outCols: outCols, listed: listed)
        }
        return concatenated(
            stride(from: 0, to: v, by: 64).map { start in
                approximateBaseLogitsChunk(
                    inputRows[start ..< min(start + 64, v)], codes: codes, scales: scales,
                    rowScale: rsc,
                    bits: effectiveBits, list: listInput, outCols: outCols, listed: listed)
            }, axis: 0)
    }

    /// Optional-returning entry point for DSpark base logits (full vocab or listed shortlist rows).
    public func dsparkBaseLogits(_ x: MLXArray, bits: Int = 6, rows: MLXArray? = nil) -> MLXArray? {
        guard bits == 4 || bits == 5 || bits == 6 || bits == 8, x.ndim == 2,
            x.dim(1) == columns, x.dtype == .bfloat16, x.dim(0) > 0
        else { return nil }
        if let rows, !(rows.ndim == 1 && rows.dtype == .uint32 && rows.dim(0) > 0) { return nil }
        return approximateBaseLogits(x, bits: bits, rows: rows)
    }

    /// Single-pass int6 approximate unembedding `rows @ W_int6^T` (`[V, N]` bf16).
    public func approximateBaseLogitsInt6(_ inputRows: MLXArray) -> MLXArray {
        approximateBaseLogits(inputRows, bits: 6)
    }

    /// Single-pass int8 approximate unembedding `rows @ W_int8^T` (`[V, N]` bf16).
    public func approximateBaseLogitsInt8(_ inputRows: MLXArray) -> MLXArray {
        approximateBaseLogits(inputRows, bits: 8)
    }

    private func approximateBaseLogitsChunk(
        _ x: MLXArray, codes: MLXArray, scales: MLXArray, rowScale: MLXArray, bits: Int,
        list: MLXArray, outCols: Int, listed: Bool
    ) -> MLXArray {
        let r = x.dim(0)
        let rb = r <= 8 ? 1 : 2
        let mTiles = r <= 8 ? 1 : (r + 15) / 16
        let nsg = 4
        let groups = (outCols + 8 * nsg - 1) / (8 * nsg)
        let threads = 32 * nsg
        return Self.dsparkBaseTileKernel(
            [codes, scales, rowScale, x, list],
            template: [
                ("T", DType.bfloat16), ("QB", bits), ("K", columns), ("N", outCols), ("RB", rb),
                ("LISTED", listed),
            ],
            grid: (groups * threads, mTiles, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[r, outCols]], outputDTypes: [.bfloat16])[0]
    }

    /// Compares certified tokens with the full product (`softcap(rowProduct(h, W))`, first maximum)
    /// on `hidden` (`[P, K]` bf16), `rowsPerCall` rows at a time, and checks that the softcap table
    /// and the exact-stage logits equal the full product's bits. Returns counters.
    public func selfCheck(_ hidden: MLXArray, rowsPerCall: Int, cap: Float) -> [String: Int] {
        var out = [
            "positions": 0, "token_mismatch": 0, "flag_mismatch": 0, "table_mismatch": 0,
            "exact_bit_mismatch": 0, "exact_rows_checked": 0, "stage2_rows_max": 0,
            "exact_rows_max": 0, "stage2_rows_sum": 0, "exact_rows_sum": 0,
        ]
        let p = hidden.dim(0)
        for start in stride(from: 0, to: p, by: rowsPerCall) {
            let h = hidden[start ..< min(p, start + rowsPerCall)]
            let r = h.dim(0)
            let full = Inkling2Kernels.$override.withValue(true) {
                Inkling2Kernels.rowProduct(h, transposedWeight: weight)!
            }
            let logits = Inkling2Math.softcap(full.asType(.float32), cap)
            let reference = argMax(logits, axis: -1).asType(.int32)
            let referenceFlags = CBv2NonFiniteLogitsMirror.flags(logits)
            let detailed = greedyDetailed(h)
            let viaTable = softcapTable[full.view(dtype: .uint16).asType(.int32)]
            eval(
                reference, referenceFlags, detailed.selection.tokens, detailed.selection.nonFinite,
                detailed.exact, detailed.list, detailed.count, viaTable, logits,
                detailed.selection.candidateCounts)
            out["positions"]! += r
            out["token_mismatch"]! += Int(
                sum((reference .!= detailed.selection.tokens).asType(.int32)).item(Int32.self))
            out["flag_mismatch"]! += Int(
                sum((referenceFlags .!= detailed.selection.nonFinite).asType(.int32)).item(
                    Int32.self))
            out["table_mismatch"]! += Int(
                sum((viaTable.view(dtype: .uint32) .!= logits.view(dtype: .uint32)).asType(.int32))
                    .item(Int32.self))
            let counts = detailed.selection.candidateCounts.asArray(UInt32.self).map(Int.init)
            out["stage2_rows_max"] = max(out["stage2_rows_max"]!, counts[0])
            out["exact_rows_max"] = max(out["exact_rows_max"]!, counts[1])
            out["stage2_rows_sum"]! += counts[0]
            out["exact_rows_sum"]! += counts[1]
            let listed = detailed.list[0 ..< counts[1]].asType(.int32)
            let mine = take(detailed.exact, listed, axis: 1).view(dtype: .uint16)
            let theirs = take(full, listed, axis: 1).view(dtype: .uint16)
            out["exact_bit_mismatch"]! += Int(
                sum((mine .!= theirs).asType(.int32)).item(Int32.self))
            out["exact_rows_checked"]! += counts[1] * r
        }
        return out
    }
}

extension Inkling2CertifiedHead {
    /// Research check for temperature-only rows: `select` against the default sampler's ops on the
    /// full product (`argmax(softmax(F / T) / noise)`, noise from keyed uniforms), `rowsPerCall`
    /// rows at a time. Counts token and flag mismatches and calls that needed the fallback.
    public func selfCheckRace(
        _ hidden: MLXArray, rowsPerCall: Int, cap: Float, temperature: Float, seed: UInt64
    ) -> [String: Int] {
        var out = [
            "positions": 0, "token_mismatch": 0, "flag_mismatch": 0, "fallback_calls": 0,
            "calls": 0, "exact_rows_sum": 0, "exact_rows_max": 0,
        ]
        let p = hidden.dim(0)
        for start in stride(from: 0, to: p, by: rowsPerCall) {
            let h = hidden[start ..< min(p, start + rowsPerCall)]
            let r = h.dim(0)
            let full = Inkling2Kernels.$override.withValue(true) {
                Inkling2Kernels.rowProduct(h, transposedWeight: weight)!
            }
            let f = Inkling2Math.softcap(full.asType(.float32), cap)
            let t = MLXArray.full([r, 1], values: MLXArray(temperature))
            let u = MLXRandom.uniform(
                low: Float(0), high: Float(1), [r, rows], key: MLXRandom.key(seed &+ UInt64(start)))
            let noise = SamplerV2.exponentialNoise(fromUniform: u)
            let reference = argMax(softmax(f / t, axis: -1) / noise, axis: -1).asType(.int32)
            let referenceFlags = CBv2NonFiniteLogitsMirror.flags(f)
            let s = select(
                h, greedy: Array(repeating: false, count: r), temperature: t, noise: noise)
            eval(reference, referenceFlags, s.tokens, s.nonFinite, s.candidateCounts)
            let counts = s.candidateCounts.asArray(UInt32.self).map(Int.init)
            out["positions"]! += r
            out["calls"]! += 1
            out["token_mismatch"]! += Int(
                sum((reference .!= s.tokens).asType(.int32)).item(Int32.self))
            out["flag_mismatch"]! += Int(
                sum((referenceFlags .!= s.nonFinite).asType(.int32)).item(Int32.self))
            out["fallback_calls"]! += counts[2] > 0 ? 1 : 0
            out["exact_rows_sum"]! += counts[1]
            out["exact_rows_max"] = max(out["exact_rows_max"]!, counts[1])
        }
        return out
    }
}

/// The engine's non-finite rule (`CBv2NonFiniteLogits.flags`), for the research check.
enum CBv2NonFiniteLogitsMirror {
    static func flags(_ logits: MLXArray) -> MLXArray {
        isNaN(sum(logits - logits, axes: [1])).asType(.int32)
    }
}

/// Lazily built certified head of one model (built once, under a lock; evicted on invalidation/deinit).
final class Inkling2CertifiedHeadCell: @unchecked Sendable {
    private let lock = NSLock()
    private var head: Inkling2CertifiedHead?
    private var failed = false

    func get(_ make: () throws -> Inkling2CertifiedHead) -> Inkling2CertifiedHead? {
        lock.withLock {
            if let head { return head }
            if failed { return nil }
            do {
                head = try make()
            } catch {
                failed = true
            }
            return head
        }
    }

    var isPopulated: Bool {
        lock.withLock { head != nil }
    }

    func invalidate() {
        lock.withLock {
            head?.invalidateShortlistCaches()
            head = nil
            failed = false
        }
    }
}

extension Inkling2Model: CBv2CertifiedTokenModel {
    static let certifiedHeadKey = "DARKBLOOM_INKLING2_CERTIFIED_HEAD"
    static let certifiedLegacyKey = "DARKBLOOM_INKLING2_CERTIFIED"

    @TaskLocal static var certifiedHeadOverride: Bool? = nil

    static func parseCertifiedEnabled(
        environment: [String: String] = Inkling2Env.current
    ) -> Bool {
        Inkling2Env.bool(certifiedHeadKey, default: true, environment: environment)
            && Inkling2Env.bool(certifiedLegacyKey, default: true, environment: environment)
    }

    /// `DARKBLOOM_INKLING2_CERTIFIED_HEAD=0` (or legacy `DARKBLOOM_INKLING2_CERTIFIED=0`) keeps
    /// every step on the full unembedding product.
    static let certifiedEnabledFromEnvironment: Bool = parseCertifiedEnabled()

    static var certifiedEnabled: Bool {
        certifiedHeadOverride ?? certifiedEnabledFromEnvironment
    }

    /// Largest decode batch that takes the certified path (`DARKBLOOM_INKLING2_CERTIFIED_ROWS`).
    static func parseCertifiedRowLimit(
        environment: [String: String] = Inkling2Env.current
    ) -> Int {
        Inkling2Env.int("DARKBLOOM_INKLING2_CERTIFIED_ROWS", environment: environment)
            .map { max(0, min($0, 64)) } ?? 8
    }

    static let certifiedRowLimit: Int = parseCertifiedRowLimit()

    /// Largest step with temperature-only rows that takes the certified path
    /// (`DARKBLOOM_INKLING2_CERTIFIED_RACE_ROWS`).
    static func parseCertifiedRaceRowLimit(
        environment: [String: String] = Inkling2Env.current
    ) -> Int {
        Inkling2Env.int("DARKBLOOM_INKLING2_CERTIFIED_RACE_ROWS", environment: environment)
            .map { max(0, min($0, 64)) } ?? 8
    }

    static let certifiedRaceRowLimit: Int = parseCertifiedRaceRowLimit()

    public var cbv2SupportsCertifiedTokens: Bool { Self.certifiedEnabled }

    public var cbv2SupportsPrefillCertifiedTokens: Bool { Self.certifiedEnabled }

    public var cbv2CertifiedVocabularySize: Int { lmHead.weight.dim(0) }

    /// The certified head of this model, built from `lm_head` on first use.
    func certifiedHeadIfSupported() -> Inkling2CertifiedHead? {
        guard Self.certifiedEnabled, type(of: lmHead) == Linear.self, lmHead.bias == nil,
            lmHead.weight.dtype == .bfloat16
        else { return nil }
        let cap = configuration.text.finalLogitSoftcap
        return certifiedHead.get({
            try Inkling2CertifiedHead(weight: lmHead.weight) { Inkling2Math.softcap($0, cap) }
        })
    }

    /// Builds the head and compiles every kernel variant it can use for 1 ... 64 rows, so no
    /// request pays the build or a compile.
    public func cbv2WarmCertifiedTokens() {
        guard let head = certifiedHeadIfSupported() else { return }
        head.warm()
        if Self.certifiedBanEnabled { head.warmBans() }
    }

    static let certifiedBanKey = "DARKBLOOM_INKLING2_CERTIFIED_BAN"
    private static let certifiedBanFromEnvironment = Inkling2Env.bool(
        certifiedBanKey, default: false)
    @TaskLocal static var certifiedBanOverride: Bool? = nil
    static var certifiedBanEnabled: Bool { certifiedBanOverride ?? certifiedBanFromEnvironment }

    /// `DARKBLOOM_INKLING2_CERTIFIED_BAN=1`: verify rounds whose `logit_bias` only bans one token
    /// keep the certified head. The softcap holds every logit within its cap, so two are never
    /// further apart than twice that; one more covers the rounding of the map itself.
    public var cbv2CertifiedBanCeiling: Float? {
        let cap = configuration.text.finalLogitSoftcap
        guard Self.certifiedBanEnabled, Self.certifiedEnabled, cap > 0, cap.isFinite else {
            return nil
        }
        return -(2 * cap + 1)
    }

    static let certifiedVerifyEnabled = Inkling2Env.bool(
        "DARKBLOOM_INKLING2_CERTIFIED_VERIFY", default: true)
    @TaskLocal static var certifiedVerifyOverride: Bool? = nil

    /// Flatten only rectangular, greedy, row-exact verification offers.
    func certifiedLogits(_ hidden: MLXArray) -> MLXArray? {
        guard let request = CBv2CertifiedTokenRequest.current, !request.isFulfilled,
            Inkling2RowExact.active, Inkling2Kernels.active,
            hidden.ndim == 3,
            hidden.dim(1) == 1
                || ((Self.certifiedVerifyOverride ?? Self.certifiedVerifyEnabled)
                    && !request.greedy.contains(false)),
            request.rows > 0, hidden.dim(0) * hidden.dim(1) == request.rows,
            request.rows <= Self.certifiedRowLimit, hidden.dtype == .bfloat16,
            !request.greedy.contains(false) || request.rows <= Self.certifiedRaceRowLimit,
            lmHead.weight.dim(1) == hidden.dim(2),
            request.vocabularySize == lmHead.weight.dim(0),
            let head = certifiedHeadIfSupported()
        else { return nil }
        if let bans = request.bans {
            guard !request.greedy.contains(false) else { return nil }
            // No draft tokens here: they let the head stop at the first row that rejects its
            // draft, and a ban can turn that row into one that accepts it.
            let picked = head.greedy(
                hidden.reshaped(request.rows, hidden.dim(2)), without: bans,
                liveRows: Inkling2CertifiedHead.currentLiveRows?.array
                    ?? CBv2MTPVerificationRowLimit.current?.array)
            request.fulfill(
                tokens: picked.selection.tokens, nonFinite: picked.selection.nonFinite,
                candidateCounts: picked.selection.candidateCounts)
            CBv2WayCounts.took(.bannedToken, request.rows)
            Inkling2BanTally.shared.add(picked.won)
            return MLXArray.zeros([hidden.dim(0), hidden.dim(1), 1], dtype: .float32)
        }
        let draftSeedMode = Inkling2CertifiedHead.draftSeedNaxMode
        let verifyDrafts: MLXArray? =
            draftSeedMode > 0 ? CBv2MTPVerificationDraftTokens.current?.array : nil
        let selection = head.select(
            hidden.reshaped(request.rows, hidden.dim(2)),
            greedy: request.greedy, temperature: request.temperature, noise: request.noise,
            liveRows: Inkling2CertifiedHead.currentLiveRows?.array
                ?? CBv2MTPVerificationRowLimit.current?.array,
            draftTokens: verifyDrafts,
            allowL2RAbort: draftSeedMode >= 2 && verifyDrafts != nil)
        request.fulfill(
            tokens: selection.tokens, nonFinite: selection.nonFinite,
            candidateCounts: selection.candidateCounts)
        return MLXArray.zeros([hidden.dim(0), hidden.dim(1), 1], dtype: .float32)
    }
}

/// Counts the rows whose banned token had won (`CBv2WayCounts.Way.bannedTokenWon`). A round's
/// number is read once the round is through, with a later round: nothing here waits for the GPU.
final class Inkling2BanTally: @unchecked Sendable {
    static let shared = Inkling2BanTally()
    private static let kept = 16
    private let lock = NSLock()
    private var open: [MLXArray] = []

    func add(_ won: MLXArray) {
        lock.withLock {
            settle()
            open.append(won)
            if open.count > Self.kept { open.removeFirst() }
        }
    }

    func settleForTesting() { lock.withLock { settle() } }

    private func settle() {
        open.removeAll { won in
            var ready = false
            guard _mlx_array_is_available(&ready, won.ctx) == 0, ready else { return false }
            let rows = won.asArray(UInt32.self)[0]
            if rows > 0 { CBv2WayCounts.took(.bannedTokenWon, Int(rows)) }
            return true
        }
    }
}
