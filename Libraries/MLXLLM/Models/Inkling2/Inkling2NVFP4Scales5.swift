// Zero-escape packed scale codecs for MoE expert banks:
//   - NVFP4 (layers 0..19): 5-bit packed E4M3 scales (-33.3% scale DRAM, 0 K-loop loads).
//     mode 1 (K=2304): [E, N/4, 3, 32] uint32 (96 B/row); mode 3 (K=1152): [E, N/4, 48] uint32 (48 B/row).
//     mode 6 (K=2304): mode 2 tiles [E, N/4, 80] uint32 (80 B/row) followed by a pool of mode 1 words
//     (2 uint32 per lane whose 18 codes span 16..31); built and CPU-verified when mode 2 is refused.
//   - MXFP8 (layers 20..23): 3-bit packed E8M0 exponent scales (-55.6% scale DRAM, 0 K-loop loads).
//     mode 4 (K=2304): [E, N/4, 32] uint32 (32 B/row, 2 cache lines/warp, per-row base in bits 27..30).
//     mode 5 (K=1152): [E, N/4, 32] uint16 (16 B/row, 1 cache line/warp, per-row base in bits 12..15 of sub 4,5).
// All codecs are 100% lossless, GPU bit-exact verified (mismatches == 0), with sentinel raw fallback.
import Cmlx
import Foundation
import MLX

enum Inkling2ExpertWeightTiles {
    static let downEnabled = enabled("DOWN", default: true)
    static let tileUpEnabled = enabled("UP", default: true)
    /// `0-ULP` NVFP4 `BITREV_PACK` (`DARKBLOOM_INKLING2_DEC_BITREV=0|1|2`, default `1`):
    /// - `0`: off (raw NVFP4 words).
    /// - `1`: bitrev-pack both `gateUp` (tiled unless `EXPERT_WTILE_UP=0`, auto `slcTouch` via `upEnabled`)
    ///        and `down` (folded into `WTILE_DOWN` for `0 B` extra RAM).
    /// - `2`: bitrev-pack `down` only (`0 B` extra wired RAM).
    static let bitrevMode: Int = {
        guard
            let v = Int(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DEC_BITREV"] ?? ""),
            (0 ... 2).contains(v)
        else { return 1 }
        return v
    }()
    static var upEnabled: Bool { tileUpEnabled || bitrevMode == 1 }

    struct WeightEntry {
        let packed: MLXArray
        let isTiled: Bool
        let isBitrev: Bool
    }

    private static func enabled(_ projection: String, default fallback: Bool) -> Bool {
        Inkling2DecodeSwitches.envFlag(
            "DARKBLOOM_INKLING2_EXPERT_WTILE_" + projection, default: fallback)
    }

    private struct Entry {
        weak var owner: MLXArray?
        let source: MLXArray  // Retains the descriptor while its identity is a cache key.
        let packed: MLXArray
        let isTiled: Bool
        let isBitrev: Bool
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var entries: [UInt: Entry] = [:]

    fileprivate static func identity(_ weight: MLXArray) -> UInt? {
        var id: UInt = 0
        var cacheable = false
        guard _mlx_array_constant_cache_identity(&id, &cacheable, weight.ctx) == 0, cacheable
        else { return nil }
        return id
    }

    static func lookup(_ weight: MLXArray) -> MLXArray? {
        guard Inkling2DecodeSwitches.losslessCodecActive, let id = identity(weight) else {
            return nil
        }
        return lock.withLock { entries[id]?.packed }
    }

    static func lookupEntry(_ weight: MLXArray) -> WeightEntry? {
        guard Inkling2DecodeSwitches.losslessCodecActive, let id = identity(weight) else {
            return nil
        }
        return lock.withLock {
            entries[id].map {
                WeightEntry(packed: $0.packed, isTiled: $0.isTiled, isBitrev: $0.isBitrev)
            }
        }
    }

    static func invalidate(weights: [MLXArray]) {
        let ids = Set(weights.compactMap { identity($0) })
        guard !ids.isEmpty else { return }
        lock.withLock {
            for id in ids { entries.removeValue(forKey: id) }
        }
    }

    static func cachedEntryCount(for weights: [MLXArray]) -> Int {
        let ids = Set(weights.compactMap { identity($0) })
        guard !ids.isEmpty else { return 0 }
        return lock.withLock { ids.reduce(0) { $0 + (entries[$1] != nil ? 1 : 0) } }
    }

    @discardableResult
    static func warm(_ weight: MLXArray, tiled requestedTiling: Bool = true, bitrev: Bool = false)
        -> MLXArray?
    {
        guard Inkling2DecodeSwitches.losslessCodecActive, weight.ndim == 3 else { return nil }
        let tileRows = weight.dim(2) == 2304 / 8 ? 8 : 4
        let tiled = requestedTiling && weight.dim(1).isMultiple(of: tileRows)
        guard tiled || bitrev,
            Device.defaultDevice().deviceType == .gpu, weight.dtype == .uint32,
            weight.dim(0) > 0, weight.dim(1) > 0,
            weight.dim(2) > 0, weight.dim(2) % 4 == 0, weight.size / 4 <= Int(Int32.max)
        else { return nil }

        // Module.update can replace the descriptor of the same Swift parameter wrapper.
        let source = weight.sharingArray()
        guard let id = identity(source) else { return nil }
        return lock.withLock {
            entries = entries.filter { key, entry in
                entry.owner != nil && (entry.owner !== weight || key == id)
            }
            if let hit = entries[id], hit.isTiled == tiled, hit.isBitrev == bitrev {
                return hit.packed
            }

            let template: [(String, any KernelTemplateArg)] = [
                ("SB", source.dim(2) / 4), ("COUNT", source.size / 4),
                ("TILED", tiled), ("BITREV", bitrev), ("TILE_ROWS", tileRows),
            ]
            let grid = (source.size / 4, 1, 1)
            let packed = packKernel(
                [source], template: template, grid: grid, threadGroup: (256, 1, 1),
                outputShapes: [source.shape], outputDTypes: [.uint32])[0]
            let errors = verifyKernel(
                [source, packed], template: template, grid: grid, threadGroup: (256, 1, 1),
                outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0)[0]
            guard errors.item(UInt32.self) == 0 else { return nil }
            entries[id] = Entry(
                owner: weight, source: source, packed: packed, isTiled: tiled, isBitrev: bitrev)
            return packed
        }
    }

    // An output-row tile stores groups of eight vectors followed by a compact tail.
    // When BITREV is enabled, each uint32 word (8 E2M1 nibbles) is bijectively bitrev-packed
    // via E(t) | reverse_bits(E(t >> 4)) using reverse_bits(0x8E8E8E8Eu) == ~0x8E8E8E8Eu.
    private static let packKernel = MLXFast.metalKernel(
        name: "inkling2_expert_wtile_pack", inputNames: ["raw"], outputNames: ["packed"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i >= COUNT) return;
            uint4 v;
            if constexpr (TILED) {
                constexpr uint STEP = TILE_ROWS * 8;
                constexpr uint FULL = SB / 8 * STEP;
                const uint tile = i / (TILE_ROWS * SB), offset = i % (TILE_ROWS * SB);
                uint row = (offset % STEP) / 8;
                uint s = (offset / STEP) * 8 + offset % 8;
                if constexpr (SB % 8 != 0) {
                    if (offset >= FULL) {
                        row = (offset - FULL) / (SB % 8);
                        s = SB / 8 * 8 + (offset - FULL) % (SB % 8);
                    }
                }
                v = ((const device uint4*)raw)[(tile * TILE_ROWS + row) * SB + s];
            } else {
                v = ((const device uint4*)raw)[i];
            }
            if constexpr (BITREV) {
                const uint4 e_lo = ((v & 0x07070707u) << 1u) | ((v & 0x08080808u) << 4u);
                const uint4 hi = v >> 4u;
                const uint4 e_hi = ((hi & 0x07070707u) << 1u) | ((hi & 0x08080808u) << 4u);
                v = e_lo | metal::reverse_bits(e_hi);
            }
            ((device uint4*)packed)[i] = v;
            """)

    private static let verifyKernel = MLXFast.metalKernel(
        name: "inkling2_expert_wtile_verify", inputNames: ["raw", "packed"],
        outputNames: ["errors"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i >= COUNT) return;
            uint offset = i;
            if constexpr (TILED) {
                const uint row = i / SB, s = i % SB;
                const uint step = s / 8, width = min(8u, uint(SB) - step * 8);
                offset = (row / TILE_ROWS) * (TILE_ROWS * SB) + step * (8 * TILE_ROWS) + (row % TILE_ROWS) * width + s % 8;
            }
            uint4 got = ((const device uint4*)packed)[offset];
            if constexpr (BITREV) {
                const uint4 u = got & 0x8e8e8e8eu;
                const uint4 v = metal::reverse_bits(got) & 0x8e8e8e8eu;
                const uint4 lo = ((u >> 1u) & 0x07070707u) | ((u >> 4u) & 0x08080808u);
                const uint4 hi = ((v >> 1u) & 0x07070707u) | ((v >> 4u) & 0x08080808u);
                got = lo | (hi << 4u);
            }
            if (any(((const device uint4*)raw)[i] != got)) {
                atomic_fetch_or_explicit((device atomic_uint*)errors, 1u, memory_order_relaxed);
            }
            """)
}

final class Inkling2NVFP4Scales5Bank: @unchecked Sendable {
    let experts: Int
    let outputs: Int
    let inputs: Int
    let mode: Int  // 1/2/3/6 = NVFP4 (K=2304/2304/1152/2304), 4/5 = MXFP8 3-bit (K=2304/1152)
    let packed: MLXArray  // uint32 (modes 1, 2, 3, 4, 6) or uint16 (mode 5)
    let allFit: Bool  // true when 0 rows overflowed to raw fallback (verified on GPU)
    let poolWords: Int  // mode 6: mode 1 words appended after the stride-80 tiles (0 otherwise)

    // Each published copy is immutable and keeps the existing packed buffer alive.
    private(set) weak var plane3Weight: MLXArray?
    let plane3Enabled: Bool

    /// MXFP8 banks (modes 4, 5); every other mode is an NVFP4 bank.
    var isMX: Bool { mode == 4 || mode == 5 }

    init(
        experts: Int, outputs: Int, inputs: Int, mode: Int, packed: MLXArray, allFit: Bool = false,
        poolWords: Int = 0, plane3Weight: MLXArray? = nil, plane3Enabled: Bool = false
    ) {
        self.experts = experts
        self.outputs = outputs
        self.inputs = inputs
        self.mode = mode
        self.packed = packed
        self.allFit = allFit
        self.poolWords = poolWords
        self.plane3Weight = plane3Weight
        self.plane3Enabled = plane3Enabled
    }
}

enum Inkling2NVFP4Scales5 {
    static let enabled: Bool = Inkling2DecodeSwitches.envFlag("DARKBLOOM_INKLING2_NVFP4_SC5")
    static let sc4Enabled: Bool = Inkling2DecodeSwitches.envFlag("DARKBLOOM_INKLING2_NVFP4_SC4")
    static let mxSc3Enabled: Bool = Inkling2DecodeSwitches.envFlag("DARKBLOOM_INKLING2_MXFP8_SC3")
    /// Mode 6 for K = 2304 NVFP4 banks that refuse mode 2 (`DARKBLOOM_INKLING2_SC5_MODE6`, default on;
    /// `0` keeps the mode 1 bank): mode 2 tile words at stride 80 plus a pool of mode 1 words for
    /// the lanes whose 18 codes span 16..31. The decode kernels run their mode 1 K-loop on it.
    static let mode6Enabled: Bool = Inkling2DecodeSwitches.envFlag("DARKBLOOM_INKLING2_SC5_MODE6")

    private static let lock = NSLock()
    nonisolated(unsafe) private static var banks: [UInt: (MLXArray, Inkling2NVFP4Scales5Bank?)] =
        [:]

    private static func scaleIdentity(_ scales: MLXArray) -> UInt? {
        var id: UInt = 0
        var cacheable = false
        guard _mlx_array_constant_cache_identity(&id, &cacheable, scales.ctx) == 0, cacheable else {
            return nil
        }
        return id
    }

    static func lookup(_ scales: MLXArray) -> Inkling2NVFP4Scales5Bank? {
        guard Inkling2DecodeSwitches.losslessCodecActive, enabled || mxSc3Enabled,
            let id = scaleIdentity(scales)
        else { return nil }
        guard let bank = lock.withLock({ banks[id]?.1 }) else { return nil }
        return (bank.isMX ? mxSc3Enabled : enabled) ? bank : nil
    }

    static func invalidate(scales: [MLXArray]) {
        let ids = Set(scales.compactMap { scaleIdentity($0) })
        guard !ids.isEmpty else { return }
        lock.withLock {
            for id in ids { banks.removeValue(forKey: id) }
        }
    }

    static func cachedEntryCount(for scales: [MLXArray]) -> Int {
        let ids = Set(scales.compactMap { scaleIdentity($0) })
        guard !ids.isEmpty else { return 0 }
        return lock.withLock { ids.reduce(0) { $0 + (banks[$1] != nil ? 1 : 0) } }
    }

    /// Evicts every expert scale, tiled/bitrev weight, MXFP8 plane, and MX8 pair6 cache entry
    /// belonging to `textModel`.
    static func invalidate(_ textModel: Inkling2TextModel) {
        var weights: [MLXArray] = []
        var scales: [MLXArray] = []
        weights.reserveCapacity(textModel.layers.count * 2)
        scales.reserveCapacity(textModel.layers.count * 2)
        for layer in textModel.layers {
            for bank in [layer.mlp.experts.gateUp, layer.mlp.experts.down] {
                guard let q = bank as? Inkling2QuantizedExpertBank else { continue }
                weights.append(q.weight)
                scales.append(q.scales)
            }
        }
        invalidate(scales: scales)
        Inkling2ExpertWeightTiles.invalidate(weights: weights)
        Inkling2MXPlane.invalidate(weights: weights)
        Inkling2MX8Pair6.invalidate(weights: weights)
    }

    static func recordPlane3(
        _ enabled: Bool, weight: MLXArray, scales: MLXArray, bank: Inkling2NVFP4Scales5Bank
    ) {
        guard let id = scaleIdentity(scales) else { return }
        lock.withLock {
            guard let (owner, current) = banks[id], current === bank else { return }
            let chosen = Inkling2NVFP4Scales5Bank(
                experts: bank.experts, outputs: bank.outputs, inputs: bank.inputs, mode: bank.mode,
                packed: bank.packed, allFit: bank.allFit, poolWords: bank.poolWords,
                plane3Weight: weight, plane3Enabled: enabled)
            banks[id] = (owner, chosen)
        }
    }

    static func lookupNVFP4(_ scales: MLXArray, k: Int? = nil) -> Inkling2NVFP4Scales5Bank? {
        guard enabled, let bank = lookup(scales), bank.mode >= 1, !bank.isMX else { return nil }
        return (k == nil || bank.inputs == k) ? bank : nil
    }

    static func lookupMXFP8(_ scales: MLXArray, k: Int? = nil) -> Inkling2NVFP4Scales5Bank? {
        guard mxSc3Enabled, let bank = lookup(scales), bank.isMX else { return nil }
        return (k == nil || bank.inputs == k) ? bank : nil
    }

    static func lookup(
        _ scales: MLXArray, format: Inkling2ExpertFormat, k: Int
    ) -> Inkling2NVFP4Scales5Bank? {
        switch format {
        case .nvfp4:
            return lookupNVFP4(scales, k: k)
        case .mxfp8:
            guard let b = lookupMXFP8(scales, k: k) else { return nil }
            return ((b.mode == 4 && k == 2304) || (b.mode == 5 && k == 1152)) ? b : nil
        case .dense:
            return nil
        }
    }

    static func lookup(_ bank: Inkling2QuantizedExpertBank) -> Inkling2NVFP4Scales5Bank? {
        lookup(bank.scales, format: bank.format, k: bank.inputDimensions)
    }

    /// Encodes, verifies and registers one bank's scales outside `warm(_:)`
    /// (expert-kernel tests and benchmarks on synthetic banks).
    @discardableResult
    static func warm(
        scales sc: MLXArray, k: Int, format: Inkling2ExpertFormat = .nvfp4
    ) -> Inkling2NVFP4Scales5Bank? {
        guard Inkling2DecodeSwitches.losslessCodecActive,
            format == .mxfp8 ? mxSc3Enabled : enabled
        else { return nil }
        let snapshot = sc.sharingArray()
        guard let id = scaleIdentity(snapshot) else { return nil }
        if let hit = lock.withLock({ banks[id] }) { return hit.1 }
        let built = encodeAndVerify(snapshot, k: k, format: format)
        lock.withLock { if banks[id] == nil { banks[id] = (snapshot, built) } }
        return built
    }

    static func warm(_ model: Inkling2Model) {
        guard Inkling2DecodeSwitches.losslessCodecActive, enabled || mxSc3Enabled else { return }
        let logEnabled = Inkling2DecodeSwitches.envFlag(
            "DARKBLOOM_INKLING2_NVFP4_SC5_LOG", default: false)
        let t0 = logEnabled ? CFAbsoluteTimeGetCurrent() : 0
        var builtCount = 0
        var totalRaw = 0
        var totalPack = 0
        let tileUp = Inkling2ExpertWeightTiles.tileUpEnabled
        let tileDown = Inkling2ExpertWeightTiles.downEnabled
        let bitrevUp = Inkling2ExpertWeightTiles.bitrevMode == 1
        let bitrevDown = Inkling2ExpertWeightTiles.bitrevMode >= 1
        var bitrevCount = 0
        for (li, layer) in model.model.layers.enumerated() {
            for (bi, bank) in [layer.mlp.experts.gateUp, layer.mlp.experts.down].enumerated() {
                guard let q = bank as? Inkling2QuantizedExpertBank,
                    (q.format == .nvfp4 && enabled) || (q.format == .mxfp8 && mxSc3Enabled)
                else { continue }
                if q.format == .nvfp4 {
                    let doTile = bi == 0 ? tileUp : tileDown
                    let doBitrev = bi == 0 ? bitrevUp : bitrevDown
                    if doTile || doBitrev {
                        if Inkling2ExpertWeightTiles.warm(q.weight, tiled: doTile, bitrev: doBitrev)
                            != nil, doBitrev
                        {
                            bitrevCount += 1
                        }
                    }
                }
                let sc = q.scales.sharingArray()
                guard let id = scaleIdentity(sc) else { continue }
                if lock.withLock({ banks[id] != nil }) { continue }
                let built = encodeAndVerify(sc, k: q.inputDimensions, format: q.format)
                lock.withLock {
                    if banks[id] == nil { banks[id] = (sc, built) }
                }
                if built?.isMX == true {
                    Inkling2MXPlane.warmDecode(q.weight, k: q.inputDimensions)
                }
                if bi == 0, logEnabled {
                    // One line per gate/up bank, through the lookup the launch sites use
                    // (mode 0 = no packed bank: decode reads the raw scales).
                    let seen = lookup(sc, format: q.format, k: q.inputDimensions)
                    let msg = "[ExpertSc] mode=\(seen?.mode ?? 0) pool=\(seen?.poolWords ?? 0)\n"
                    FileHandle.standardError.write(Data(msg.utf8))
                }
                if let built {
                    builtCount += 1
                    totalRaw += sc.nbytes
                    totalPack += built.packed.nbytes
                    if logEnabled && (li < 2 || q.format == .mxfp8) {
                        let name = bi == 0 ? "gateUp" : "down"
                        let msg = String(
                            format: "[ExpertSc] L%02d %@ mode=%d allFit=%d %d->%d B ok\n",
                            li, name, built.mode, built.allFit ? 1 : 0, sc.nbytes,
                            built.packed.nbytes)
                        FileHandle.standardError.write(Data(msg.utf8))
                    }
                } else if logEnabled {
                    let name = bi == 0 ? "gateUp" : "down"
                    let msg = "[ExpertSc] L\(li) \(name) FAILED\n"
                    FileHandle.standardError.write(Data(msg.utf8))
                }
            }
            if li % 4 == 3, tileUp || tileDown || bitrevUp || bitrevDown {
                Memory.clearCache()
            }
        }
        Memory.clearCache()
        if builtCount > 0 {
            Inkling2MoEPrefill.warm(model)
            Inkling2PrefillGEMM.warmGate3(model)
        }
        if logEnabled {
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let msg = String(
                format: "[ExpertSc] warmed %d banks %.1f->%.1f MB (%.1f%%) bitrev=%d in %.1f ms\n",
                builtCount, Double(totalRaw) / 1e6, Double(totalPack) / 1e6,
                totalRaw > 0 ? Double(totalPack) * 100.0 / Double(totalRaw) : 0.0, bitrevCount, ms)
            FileHandle.standardError.write(Data(msg.utf8))
        }
    }

    // Mode 2: NVFP4 4-bit K = 2304 (SB = 72, SK = 8, 9 SBs/lane) -> [E, N/4, 80] uint32 (80 B/row, -16.7% vs SC5).
    private static let encodeMode2Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc4_encode_m2",
        inputNames: ["sc", "prm"],
        outputNames: ["packed"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalWarps = E * (N >> 2);
            const uint gtid = thread_position_in_grid.x;
            const uint warpIdx = gtid >> 5;
            const uint lane32 = gtid & 31u;
            if (warpIdx >= totalWarps) return;
            const uint tilesPerE = N >> 2;
            const uint e = warpIdx / tilesPerE;
            const uint row = (warpIdx % tilesPerE) * 4u + (lane32 >> 3);
            const uint ks = lane32 & 7u;
            const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 72u;
            uint vals[18];
            uint mn = 255u, mx = 0u;
            #pragma unroll
            for (uint it = 0u; it < 9u; it++) {
                const uint s16 = uint(srow[ks + it * 8u]);
                const uint a = s16 & 0xFFu;
                const uint b = s16 >> 8;
                vals[it * 2u] = a;
                vals[it * 2u + 1u] = b;
                mn = min(mn, min(a, b));
                mx = max(mx, max(a, b));
            }
            uint w0 = 0u, w1 = 0u, h16 = 63u << 8;
            if (mx - mn <= 15u && mn >= 64u && mx < 127u && mn <= 126u) {
                const uint bc = mn - 64u;
                #pragma unroll
                for (uint i = 0u; i < 8u; i++) {
                    w0 |= ((vals[i] - mn) & 15u) << (i * 4u);
                    w1 |= ((vals[8u + i] - mn) & 15u) << (i * 4u);
                }
                h16 = ((vals[16] - mn) & 15u)
                    | (((vals[17] - mn) & 15u) << 4)
                    | (bc << 8);
            }
            const uint oddH16 = simd_shuffle_xor(h16, 1u);
            device uint* dst = packed + size_t(warpIdx) * 80u;
            dst[lane32] = w0;
            dst[32u + lane32] = w1;
            if ((lane32 & 1u) == 0u) {
                dst[64u + (lane32 >> 1)] = h16 | (oddH16 << 16);
            }
            """)

    private static let verifyMode2Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc4_verify_m2",
        inputNames: ["packed", "sc", "prm"],
        outputNames: ["stats"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalWarps = E * (N >> 2);
            const uint gtid = thread_position_in_grid.x;
            const uint warpIdx = gtid >> 5;
            const uint lane32 = gtid & 31u;
            if (warpIdx >= totalWarps) return;
            const uint tilesPerE = N >> 2;
            const uint e = warpIdx / tilesPerE;
            const uint row = (warpIdx % tilesPerE) * 4u + (lane32 >> 3);
            const uint ks = lane32 & 7u;
            const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 72u;
            const device uint* src = packed + size_t(warpIdx) * 80u;
            const uint w0 = src[lane32];
            const uint w1 = src[32u + lane32];
            const uint h16 = (src[64u + (lane32 >> 1)] >> ((lane32 & 1u) << 4)) & 0xFFFFu;
            const uint bc = (h16 >> 8) & 0x3Fu;
            uint rowOvf = (bc == 63u) ? 1u : 0u;
            rowOvf |= simd_shuffle_xor(rowOvf, 1u);
            rowOvf |= simd_shuffle_xor(rowOvf, 2u);
            rowOvf |= simd_shuffle_xor(rowOvf, 4u);
            if (ks == 0u && rowOvf != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)(stats + 1), 1u, memory_order_relaxed);
            }
            if (bc == 63u) {
                return;
            }
            const uint base = bc + 64u;
            uint bad = 0u;
            #pragma unroll
            for (uint it = 0u; it < 9u; it++) {
                const uint s = ks + it * 8u;
                const uint pair = (it < 4u) ? (w0 >> (it * 8u)) : ((it < 8u) ? (w1 >> ((it - 4u) * 8u)) : h16);
                const uint dec = (base + (pair & 15u)) | ((base + ((pair >> 4) & 15u)) << 8);
                if (dec != uint(srow[s])) bad++;
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)stats, bad, memory_order_relaxed);
            }
            """)

    // Mode 1: K = 2304 (SB = 72, SK = 8, 9 SBs/lane) -> [E, N/4, 3, 32] uint32 (96 B/row).
    private static let encodeMode1Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc5_encode_m1",
        inputNames: ["sc", "prm"],
        outputNames: ["packed"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalWarps = E * (N >> 2);
            const uint gtid = thread_position_in_grid.x;
            const uint warpIdx = gtid >> 5;
            const uint lane32 = gtid & 31u;
            if (warpIdx >= totalWarps) return;
            const uint tilesPerE = N >> 2;
            const uint e = warpIdx / tilesPerE;
            const uint row = (warpIdx % tilesPerE) * 4u + (lane32 >> 3);
            const uint ks = lane32 & 7u;
            const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 72u;
            uint vals[18];
            uint mn = 255u, mx = 0u;
            #pragma unroll
            for (uint it = 0u; it < 9u; it++) {
                const uint p = uint(srow[ks + it * 8u]);
                const uint a = p & 0xFFu;
                const uint b = p >> 8;
                vals[it * 2u + 0u] = a;
                vals[it * 2u + 1u] = b;
                mn = min(mn, min(a, b));
                mx = max(mx, max(a, b));
            }
            const bool fits = (mn >= 64u) && (mx < 127u) && (mx - mn <= 31u) && (mn - 64u < 63u);
            const uint baseCode = fits ? (mn - 64u) : 63u;
            const uint base = fits ? mn : 0u;
            uint w[3] = {0u, 0u, 0u};
            if (fits) {
                #pragma unroll
                for (uint g = 0u; g < 3u; g++) {
                    uint acc = 0u;
                    #pragma unroll
                    for (uint t = 0u; t < 6u; t++) {
                        acc |= ((vals[g * 6u + t] - base) & 31u) << (t * 5u);
                    }
                    w[g] = acc;
                }
            }
            w[0] |= (baseCode & 3u) << 30;
            w[1] |= ((baseCode >> 2) & 3u) << 30;
            w[2] |= ((baseCode >> 4) & 3u) << 30;
            device uint* dst = packed + size_t(warpIdx) * 96u + lane32;
            dst[0u] = w[0];
            dst[32u] = w[1];
            dst[64u] = w[2];
            """)

    private static let verifyMode1Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc5_verify_m1",
        inputNames: ["packed", "sc", "prm"],
        outputNames: ["mismatches"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalWarps = E * (N >> 2);
            const uint gtid = thread_position_in_grid.x;
            const uint warpIdx = gtid >> 5;
            const uint lane32 = gtid & 31u;
            if (warpIdx >= totalWarps) return;
            const uint tilesPerE = N >> 2;
            const uint e = warpIdx / tilesPerE;
            const uint row = (warpIdx % tilesPerE) * 4u + (lane32 >> 3);
            const uint ks = lane32 & 7u;
            const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 72u;
            const device uint* src = packed + size_t(warpIdx) * 96u + lane32;
            const uint sw0 = src[0u], sw1 = src[32u], sw2 = src[64u];
            const uint baseCode = (sw0 >> 30) | ((sw1 >> 28) & 0xCu) | ((sw2 >> 26) & 0x30u);
            if (baseCode == 63u) {
                atomic_fetch_add_explicit((device atomic_uint*)(mismatches + 1), 1u, memory_order_relaxed);
                return;
            }
            const uint base = baseCode + 64u;
            const uint ws[3] = {sw0, sw1, sw2};
            uint bad = 0u;
            #pragma unroll
            for (uint g = 0u; g < 3u; g++) {
                const uint w = ws[g];
                #pragma unroll
                for (uint j = 0u; j < 3u; j++) {
                    const uint it = g * 3u + j;
                    const uint pair = w >> (j * 10u);
                    const uint rec = (base + (pair & 31u)) | ((base + ((pair >> 5) & 31u)) << 8);
                    if (rec != uint(srow[ks + it * 8u])) bad++;
                }
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    // Mode 3: Warp-coalesced K = 1152 (SB = 36, SK = 8) -> [E, N/4, 48] uint32 (48 B/row, 0 K-loop loads).
    private static let encodeMode3Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc5_encode_m3",
        inputNames: ["sc", "prm"],
        outputNames: ["packed"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalWarps = E * (N >> 2);
            const uint gtid = thread_position_in_grid.x;
            const uint warpIdx = gtid >> 5;
            const uint lane32 = gtid & 31u;
            if (warpIdx >= totalWarps) return;
            const uint tilesPerE = N >> 2;
            const uint e = warpIdx / tilesPerE;
            const uint rInTile = lane32 >> 3;
            const uint sub = lane32 & 7u;
            const uint row = (warpIdx % tilesPerE) * 4u + rInTile;
            const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 36u;
            uint mn = 255u, mx = 0u;
            for (uint s = 0u; s < 36u; s++) {
                const uint p = uint(srow[s]);
                const uint a = p & 0xFFu, b = p >> 8;
                mn = min(mn, min(a, b));
                mx = max(mx, max(a, b));
            }
            const bool fits = (mn >= 64u) && (mx < 127u) && (mx - mn <= 31u) && (mn - 64u < 63u);
            const uint baseCode = fits ? (mn - 64u) : 63u;
            const uint base = fits ? mn : 0u;
            uint w0 = 0u;
            if (fits) {
                #pragma unroll
                for (uint it = 0u; it < 3u; it++) {
                    const uint p = uint(srow[sub + it * 8u]);
                    const uint a = (p & 0xFFu) - base, b = (p >> 8) - base;
                    w0 |= ((a & 31u) | ((b & 31u) << 5)) << (it * 10u);
                }
            }
            w0 |= ((sub & 1u) ? ((baseCode >> 4) & 3u) : (baseCode & 3u)) << 30;
            device uint* dst = packed + size_t(warpIdx) * 48u;
            dst[lane32] = w0;
            if (sub < 4u) {
                uint w1 = 0u;
                if (fits) {
                    const uint p3 = uint(srow[sub + 24u]);
                    const uint p4 = uint(srow[sub + 32u]);
                    const uint p3h = uint(srow[sub + 28u]);
                    w1 |= (((p3 & 0xFFu) - base) & 31u) | ((((p3 >> 8) - base) & 31u) << 5);
                    w1 |= ((((p4 & 0xFFu) - base) & 31u) | ((((p4 >> 8) - base) & 31u) << 5)) << 10;
                    w1 |= ((((p3h & 0xFFu) - base) & 31u) | ((((p3h >> 8) - base) & 31u) << 5)) << 20;
                }
                if ((sub & 1u) == 0u) w1 |= ((baseCode >> 2) & 3u) << 30;
                dst[32u + (rInTile << 2) + sub] = w1;
            }
            """)

    private static let verifyMode3Kernel = MLXFast.metalKernel(
        name: "inkling2_nvfp4_sc5_verify_m3",
        inputNames: ["packed", "sc", "prm"],
        outputNames: ["mismatches"],
        source: """
            const uint E = prm[0], N = prm[1];
            const uint totalWarps = E * (N >> 2);
            const uint gtid = thread_position_in_grid.x;
            const uint warpIdx = gtid >> 5;
            const uint lane32 = gtid & 31u;
            if (warpIdx >= totalWarps) return;
            const uint tilesPerE = N >> 2;
            const uint e = warpIdx / tilesPerE;
            const uint rInTile = lane32 >> 3;
            const uint sub = lane32 & 7u;
            const uint row = (warpIdx % tilesPerE) * 4u + rInTile;
            const device ushort* srow = ((const device ushort*)sc) + (size_t(e) * N + row) * 36u;
            const device uint* tile = packed + size_t(warpIdx) * 48u;
            const uint w0 = tile[lane32];
            const uint w1 = tile[32u + (rInTile << 2) + (sub & 3u)];
            const uint my = (w0 >> 30) | ((w1 >> 28) & 0xCu);
            const uint other = simd_shuffle_xor(my, 1u);
            const uint baseCode = (sub & 1u)
                ? ((other & 0xFu) | ((my & 3u) << 4))
                : ((my & 0xFu) | ((other & 3u) << 4));
            if (baseCode == 63u) {
                if (sub == 0u) atomic_fetch_add_explicit((device atomic_uint*)(mismatches + 1), 1u, memory_order_relaxed);
                return;
            }
            const uint base = baseCode + 64u;
            const uint sw1 = (sub < 4u) ? w1 : (w1 >> 20);
            uint bad = 0u;
            for (uint it = 0u; it < 5u; it++) {
                const uint s = sub + it * 8u;
                if (s >= 36u) break;
                const uint pair = (it < 3u) ? (w0 >> (it * 10u)) : (sw1 >> ((it - 3u) * 10u));
                const uint rec = (base + (pair & 31u)) | ((base + ((pair >> 5) & 31u)) << 8);
                if (rec != uint(srow[s])) bad++;
            }
            if (bad != 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)mismatches, bad, memory_order_relaxed);
            }
            """)

    // Modes 4 & 5: MXFP8 3-bit E8M0 scales (K=2304 -> [E,N/4,32] u32; K=1152 -> [E,N/4,32] u16).
    private static let encodeMxSc3Kernel = MLXFast.metalKernel(
        name: "inkling2_mxfp8_sc3_encode",
        inputNames: ["sc", "prm"],
        outputNames: ["packed"],
        source: """
            const uint E = prm[0], N = prm[1], totalWarps = E * (N >> 2);
            const uint gtid = thread_position_in_grid.x, warpIdx = gtid >> 5, lane32 = gtid & 31u;
            if (warpIdx >= totalWarps) return;
            const uint tilesPerE = N >> 2, e = warpIdx / tilesPerE, sub = lane32 & 7u;
            const uint row = (warpIdx % tilesPerE) * 4u + (lane32 >> 3);
            constexpr uint SB = (MODE == 4) ? 72u : 36u, IT = (MODE == 4) ? 9u : 5u;
            const device uchar* srow = sc + (size_t(e) * N + row) * SB;
            uint mn = 255u, mx = 0u, vals[IT];
            #pragma unroll
            for (uint it = 0u; it < IT; it++) {
                const uint s = sub + it * 8u;
                if (MODE == 4 || s < SB) { const uint v = uint(srow[s]); vals[it] = v; mn = min(mn, v); mx = max(mx, v); }
                else vals[it] = 0u;
            }
            mn = min(mn, simd_shuffle_xor(mn, 1u)); mn = min(mn, simd_shuffle_xor(mn, 2u)); mn = min(mn, simd_shuffle_xor(mn, 4u));
            mx = max(mx, simd_shuffle_xor(mx, 1u)); mx = max(mx, simd_shuffle_xor(mx, 2u)); mx = max(mx, simd_shuffle_xor(mx, 4u));
            const bool fits = (mx - mn <= 7u) && (mn < 255u);
            const uint base = fits ? mn : 255u;
            uint w = 0u;
            if (fits) {
                #pragma unroll
                for (uint it = 0u; it < IT; it++) {
                    if (MODE == 4 || sub + it * 8u < SB) w |= ((vals[it] - base) & 7u) << (it * 3u);
                }
            }
            if constexpr (MODE == 4) {
                w |= ((sub & 1u) ? ((base >> 4) & 0xFu) : (base & 0xFu)) << 27;
                packed[size_t(warpIdx) * 32u + lane32] = w;
            } else {
                if (sub == 4u) w |= (base & 0xFu) << 12;
                else if (sub == 5u) w |= ((base >> 4) & 0xFu) << 12;
                packed[size_t(warpIdx) * 32u + lane32] = ushort(w);
            }
            """)

    private static let verifyMxSc3Kernel = MLXFast.metalKernel(
        name: "inkling2_mxfp8_sc3_verify",
        inputNames: ["packed", "sc", "prm"],
        outputNames: ["stats"],
        source: """
            const uint E = prm[0], N = prm[1], totalWarps = E * (N >> 2);
            const uint gtid = thread_position_in_grid.x, warpIdx = gtid >> 5, lane32 = gtid & 31u;
            if (warpIdx >= totalWarps) return;
            const uint tilesPerE = N >> 2, e = warpIdx / tilesPerE, rInTile = lane32 >> 3, sub = lane32 & 7u;
            const uint row = (warpIdx % tilesPerE) * 4u + rInTile;
            constexpr uint SB = (MODE == 4) ? 72u : 36u, IT = (MODE == 4) ? 9u : 5u;
            const device uchar* srow = sc + (size_t(e) * N + row) * SB;
            const uint w = uint(packed[size_t(warpIdx) * 32u + lane32]);
            uint base;
            if constexpr (MODE == 4) {
                const uint nib = (w >> 27) & 0xFu, other = simd_shuffle_xor(nib, 1u);
                base = (sub & 1u) ? (other | (nib << 4)) : (nib | (other << 4));
            } else {
                const uint nib = w >> 12;
                base = simd_shuffle(nib, ushort((rInTile << 3) | 4u)) | (simd_shuffle(nib, ushort((rInTile << 3) | 5u)) << 4);
            }
            if (base == 255u) {
                if (sub == 0u) atomic_fetch_add_explicit((device atomic_uint*)(stats + 1), 1u, memory_order_relaxed);
                return;
            }
            uint bad = 0u, sw = w;
            #pragma unroll
            for (uint it = 0u; it < IT; it++, sw >>= 3) {
                const uint s = sub + it * 8u;
                if ((MODE == 4 || s < SB) && (base + (sw & 7u)) != uint(srow[s])) bad++;
            }
            if (bad != 0u) atomic_fetch_add_explicit((device atomic_uint*)stats, bad, memory_order_relaxed);
            """)

    static func encodeAndVerify(
        _ scales: MLXArray, k: Int, format: Inkling2ExpertFormat = .nvfp4
    ) -> Inkling2NVFP4Scales5Bank? {
        guard scales.ndim == 3, scales.dtype == .uint8 else { return nil }
        let (e, n, sCount) = (scales.dim(0), scales.dim(1), scales.dim(2))
        guard e >= 8, n % 4 == 0 else { return nil }
        let prm = MLXArray([UInt32(e), UInt32(n), UInt32(k), 0, 0, 0, 0, 0], [8])
        let grid = ((e * (n / 4) * 32 + 255) / 256) * 256
        if format == .mxfp8 {
            guard sCount == k / 32, k == 2304 || k == 1152 else { return nil }
            let mode = k == 2304 ? 4 : 5
            let dt: DType = mode == 4 ? .uint32 : .uint16
            let packed = encodeMxSc3Kernel(
                [scales, prm], template: [("MODE", mode)],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[e, n / 4, 32]], outputDTypes: [dt])[0]
            let stats = verifyMxSc3Kernel(
                [packed, scales, prm], template: [("MODE", mode)],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[2]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, stats)
            let st = stats.asArray(UInt32.self)
            guard st[0] == 0 else { return nil }
            return Inkling2NVFP4Scales5Bank(
                experts: e, outputs: n, inputs: k, mode: mode, packed: packed, allFit: st[1] == 0)
        }
        guard sCount == k / 16 else { return nil }
        if k == 2304 {
            // Mode 2 tiles kept for mode 6 when mode 2 itself is refused (nil with MODE6 = 0).
            var mode6Tiles: MLXArray? = nil
            if sc4Enabled || mode6Enabled {
                let p4 = encodeMode2Kernel(
                    [scales, prm],
                    grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[e, n / 4, 80]], outputDTypes: [.uint32])[0]
                let st4 = verifyMode2Kernel(
                    [p4, scales, prm],
                    grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[2]], outputDTypes: [.uint32], initValue: 0)[0]
                eval(p4, st4)
                let arr = st4.asArray(UInt32.self)
                let totalRows = UInt64(e) * UInt64(n)
                if sc4Enabled && arr[0] == 0 && UInt64(arr[1]) * 32 <= totalRows {
                    return Inkling2NVFP4Scales5Bank(
                        experts: e, outputs: n, inputs: k, mode: 2, packed: p4, allFit: arr[1] == 0)
                }
                if mode6Enabled && arr[0] == 0 {
                    mode6Tiles = p4
                }
            }
            let packed = encodeMode1Kernel(
                [scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[e, n / 4, 3, 32]], outputDTypes: [.uint32])[0]
            let mm = verifyMode1Kernel(
                [packed, scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[2]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, mm)
            let st1 = mm.asArray(UInt32.self)
            guard st1[0] == 0 else { return nil }
            if let p4 = mode6Tiles,
                let bank6 = buildMode6(
                    tiles: p4, mode1: packed, scales: scales, e: e, n: n, k: k, allFit: st1[1] == 0)
            {
                return bank6
            }
            return Inkling2NVFP4Scales5Bank(
                experts: e, outputs: n, inputs: k, mode: 1, packed: packed, allFit: st1[1] == 0)
        } else if k == 1152 {
            let packed = encodeMode3Kernel(
                [scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[e, n / 4, 48]], outputDTypes: [.uint32])[0]
            let mm = verifyMode3Kernel(
                [packed, scales, prm],
                grid: (grid, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[2]], outputDTypes: [.uint32], initValue: 0)[0]
            eval(packed, mm)
            let st3 = mm.asArray(UInt32.self)
            guard st3[0] == 0 else { return nil }
            return Inkling2NVFP4Scales5Bank(
                experts: e, outputs: n, inputs: k, mode: 3, packed: packed, allFit: st3[1] == 0)
        }
        return nil
    }

    /// Builds a mode 6 bank on the CPU from the mode 2 tiles (`tiles`, [E, N/4, 80]) and the mode 1
    /// words (`mode1`, [E, N/4, 3, 32]) of the same scales:
    /// - a lane that fits mode 2 keeps its mode 2 words;
    /// - a lane that fits mode 1 only keeps the mode 2 sentinel (base code 63), holds the mode 1 `sw0`
    ///   in word 0 and, in word 1, the word offset from its tile to a pool entry `{sw1, sw2}`;
    /// - a lane that fits neither keeps the sentinel with word 1 = `0xFFFFFFFF` (raw-scale fallback).
    /// The pool follows the E * N/4 tiles, in tile order. Every lane is then decoded the way
    /// `ink2e_sc5_preload<6>` decodes it and must give the `ink2e_sc5_preload<1>` registers (base and
    /// bits 0..29 of the three words) and every raw code; on any mismatch the caller keeps mode 1.
    private static func buildMode6(
        tiles p4: MLXArray, mode1 p1: MLXArray, scales: MLXArray, e: Int, n: Int, k: Int,
        allFit: Bool
    ) -> Inkling2NVFP4Scales5Bank? {
        let tileCount = e * (n / 4)
        let tileWords = tileCount * 80
        // Offsets stay below 144 words per tile, far from the 0xFFFFFFFF marker.
        guard tileCount > 0, tileCount <= Int(UInt32.max) / 160 else { return nil }
        var words = p4.asArray(UInt32.self)
        let m1 = p1.asArray(UInt32.self)
        guard words.count == tileWords, m1.count == tileCount * 96 else { return nil }
        var pool = [UInt32]()
        for t in 0 ..< tileCount {
            let tb = t * 80
            let mb = t * 96
            for lane in 0 ..< 32 {
                let hShift = (lane & 1) << 4
                let hWord: UInt32 = words[tb + 64 + (lane >> 1)]
                let h16: UInt32 = (hWord >> hShift) & 0xFFFF
                let bc: UInt32 = (h16 >> 8) & 0x3F
                if bc != 63 { continue }
                let s0: UInt32 = m1[mb + lane]
                let s1: UInt32 = m1[mb + 32 + lane]
                let s2: UInt32 = m1[mb + 64 + lane]
                let code = mode6Code(s0, s1, s2)
                if code == 63 {
                    words[tb + 32 + lane] = 0xFFFF_FFFF
                    continue
                }
                words[tb + lane] = s0
                words[tb + 32 + lane] = UInt32(tileWords + pool.count - tb)
                pool.append(s1)
                pool.append(s2)
            }
        }
        words.append(contentsOf: pool)
        let raw = scales.asArray(UInt8.self)
        guard mode6Mismatches(words, mode1: m1, scales: raw, e: e, n: n) == 0 else { return nil }
        let packed = MLXArray(words, [words.count])
        eval(packed)
        return Inkling2NVFP4Scales5Bank(
            experts: e, outputs: n, inputs: k, mode: 6, packed: packed, allFit: allFit,
            poolWords: pool.count)
    }

    /// Lanes whose mode 6 decode (as `ink2e_sc5_preload<6>`) differs from the mode 1 registers
    /// (as `ink2e_sc5_preload<1>`: the base and bits 0..29 of sw0..sw2, the only bits the K-loop
    /// reads) or whose 18 decoded codes differ from the raw E4M3 scale bytes.
    private static func mode6Mismatches(
        _ words: [UInt32], mode1 m1: [UInt32], scales raw: [UInt8], e: Int, n: Int
    ) -> Int {
        let tilesPerExpert = n / 4
        let tileCount = e * tilesPerExpert
        guard m1.count == tileCount * 96, words.count >= tileCount * 80, raw.count == e * n * 144
        else { return 1 }
        // The tiles are checked in parallel chunks (each chunk counts into its own slot); same total as one pass.
        let chunkCount = max(1, min(64, tileCount / 256))
        let chunkSize = (tileCount + chunkCount - 1) / chunkCount
        var chunkBad = [Int](repeating: 0, count: chunkCount)
        words.withUnsafeBufferPointer { wp in
            m1.withUnsafeBufferPointer { mp in
                raw.withUnsafeBufferPointer { rp in
                    chunkBad.withUnsafeMutableBufferPointer { cb in
                        let pass = Mode6VerifyPass(
                            wp: wp, mp: mp, rp: rp, counts: cb, tileCount: tileCount,
                            tilesPerExpert: tilesPerExpert, n: n, chunkSize: chunkSize)
                        DispatchQueue.concurrentPerform(iterations: chunkCount) {
                            pass.run(chunk: $0)
                        }
                    }
                }
            }
        }
        return chunkBad.reduce(0, +)
    }

    /// One chunk of tiles of `mode6Mismatches` (unsafe buffers over arrays that outlive the parallel loop).
    private struct Mode6VerifyPass: @unchecked Sendable {
        let wp: UnsafeBufferPointer<UInt32>
        let mp: UnsafeBufferPointer<UInt32>
        let rp: UnsafeBufferPointer<UInt8>
        let counts: UnsafeMutableBufferPointer<Int>
        let tileCount: Int
        let tilesPerExpert: Int
        let n: Int
        let chunkSize: Int

        func run(chunk ci: Int) {
            let low30: UInt32 = 0x3FFF_FFFF
            var bad = 0
            let tBegin = ci * chunkSize
            let tEnd = min(tileCount, tBegin + chunkSize)
            if tBegin < tEnd {
                for t in tBegin ..< tEnd {
                    let tb = t * 80
                    let mb = t * 96
                    let rowBase = ((t / tilesPerExpert) * n + (t % tilesPerExpert) * 4) * 144
                    for lane in 0 ..< 32 {
                        let w0: UInt32 = wp[tb + lane]
                        let w1: UInt32 = wp[tb + 32 + lane]
                        let hShift = (lane & 1) << 4
                        let hWord: UInt32 = wp[tb + 64 + (lane >> 1)]
                        let h16: UInt32 = (hWord >> hShift) & 0xFFFF
                        let bc: UInt32 = (h16 >> 8) & 0x3F
                        var r0: UInt32 = 0
                        var r1: UInt32 = 0
                        var r2: UInt32 = 0
                        var base: UInt32 = 0
                        if bc != 63 {
                            // ink2e_sc5_preload<6>, narrow lane
                            let g0: UInt32 = w0 & 0x00FF_FFFF
                            let g1lo: UInt32 = w0 >> 24
                            let g1hi: UInt32 = (w1 & 0xFFFF) << 8
                            let g2lo: UInt32 = w1 >> 16
                            let g2hi: UInt32 = (h16 & 0xFF) << 16
                            r0 = Inkling2NVFP4Scales5.mode6Spread(g0)
                            r1 = Inkling2NVFP4Scales5.mode6Spread(g1lo | g1hi)
                            r2 = Inkling2NVFP4Scales5.mode6Spread(g2lo | g2hi)
                            base = bc + 1136
                        } else if w1 != 0xFFFF_FFFF {
                            // ink2e_sc5_preload<6>, pooled lane
                            let p = tb + Int(w1)
                            if p + 1 >= wp.count {
                                bad += 1
                                continue
                            }
                            r0 = w0
                            r1 = wp[p]
                            r2 = wp[p + 1]
                            let code = Inkling2NVFP4Scales5.mode6Code(r0, r1, r2)
                            base = code == 63 ? 0 : code + 1136
                        }
                        // ink2e_sc5_preload<1> on the mode 1 words
                        let s0: UInt32 = mp[mb + lane]
                        let s1: UInt32 = mp[mb + 32 + lane]
                        let s2: UInt32 = mp[mb + 64 + lane]
                        let code1 = Inkling2NVFP4Scales5.mode6Code(s0, s1, s2)
                        let base1: UInt32 = code1 == 63 ? 0 : code1 + 1136
                        if base != base1 {
                            bad += 1
                            continue
                        }
                        if base == 0 { continue }
                        let diff: UInt32 = ((r0 ^ s0) | (r1 ^ s1) | (r2 ^ s2)) & low30
                        if diff != 0 {
                            bad += 1
                            continue
                        }
                        // the 18 codes against the raw scale bytes
                        let code0: UInt32 = base - 1072
                        let rb = rowBase + (lane >> 3) * 144 + 2 * (lane & 7)
                        for it in 0 ..< 9 {
                            let w: UInt32 = it < 3 ? r0 : (it < 6 ? r1 : r2)
                            let pair: UInt32 = w >> ((it % 3) * 10)
                            let s = rb + 16 * it
                            let lo: UInt32 = code0 + (pair & 31)
                            let hi: UInt32 = code0 + ((pair >> 5) & 31)
                            if lo != UInt32(rp[s]) || hi != UInt32(rp[s + 1]) {
                                bad += 1
                                break
                            }
                        }
                    }
                }
            }
            counts[ci] = bad
        }
    }

    /// Six 4-bit fields (bits 4k..4k+3, k = 0..5) to the 5-bit positions 5k; same steps as `m6_n4to5`.
    @inline(__always)
    private static func mode6Spread(_ v: UInt32) -> UInt32 {
        let aKeep: UInt32 = v & 0x0000_FFFF
        let aMove: UInt32 = (v & 0x00FF_0000) << 4
        let a: UInt32 = aKeep | aMove
        let bKeep: UInt32 = a & 0xFFFF_00FF
        let bMove: UInt32 = (a & 0x0000_FF00) << 2
        let b: UInt32 = bKeep | bMove
        let cKeep: UInt32 = b & 0xF0FC_3F0F
        let cMove: UInt32 = (b & 0x0F03_C0F0) << 1
        return cKeep | cMove
    }

    /// Mode 1 base code of a lane from its three words (bits 30..31 of sw0, sw1, sw2), as the
    /// MODE 1 branch of `ink2e_sc5_preload` reads it; 63 = raw-scale lane.
    @inline(__always)
    private static func mode6Code(_ w0: UInt32, _ w1: UInt32, _ w2: UInt32) -> UInt32 {
        let c0: UInt32 = w0 >> 30
        let c1: UInt32 = (w1 >> 28) & 0xC
        let c2: UInt32 = (w2 >> 26) & 0x30
        return c0 | c1 | c2
    }
}

/// Bit permutation of native E4M3 bytes. Each SIMD group keeps both the mixed
/// planes and the constant planes, with the latter at the end of the buffer.
enum Inkling2MXPlane {
    static let enabled = Inkling2DecodeSwitches.envFlag("INK2_MX_PLANE")
    static let promptWords = 32 + 2304 + 32

    private struct Entry {
        weak var owner: MLXArray?
        let source: MLXArray
        let layout: MLXArray
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var entries: [UInt: Entry] = [:]

    static func decode(_ weight: MLXArray) -> MLXArray? {
        guard Inkling2DecodeSwitches.losslessCodecActive, enabled,
            let id = Inkling2ExpertWeightTiles.identity(weight)
        else { return nil }
        return lock.withLock { entries[id]?.layout }
    }

    static func invalidate(weights: [MLXArray]) {
        let ids = Set(weights.compactMap { Inkling2ExpertWeightTiles.identity($0) })
        guard !ids.isEmpty else { return }
        lock.withLock {
            for id in ids { entries.removeValue(forKey: id) }
        }
    }

    static func cachedEntryCount(for weights: [MLXArray]) -> Int {
        let ids = Set(weights.compactMap { Inkling2ExpertWeightTiles.identity($0) })
        guard !ids.isEmpty else { return 0 }
        return lock.withLock { ids.reduce(0) { $0 + (entries[$1] != nil ? 1 : 0) } }
    }

    static func warmDecode(_ weight: MLXArray, k: Int) {
        guard Inkling2DecodeSwitches.losslessCodecActive, enabled, weight.ndim == 3,
            weight.dim(1) % 4 == 0, weight.dim(2) * 4 == k
        else {
            return
        }
        let source = weight.sharingArray()
        guard let id = Inkling2ExpertWeightTiles.identity(source) else { return }
        lock.withLock {
            entries = entries.filter { key, entry in
                entry.owner != nil && (entry.owner !== weight || key == id)
            }
            guard entries[id] == nil, let layout = build(source, k: k, prompt: false) else {
                return
            }
            entries[id] = Entry(owner: weight, source: source, layout: layout)
        }
    }

    // K counts words in four decode rows or in the nine weight steps of a prompt chunk.
    static let header = #"""
        namespace ink2mx {
        using namespace metal;

        inline uint spread(uint nibble) {
            return ((nibble & 15u) * 0x08102040u) & 0x40404040u;
        }

        template <uint K>
        __attribute__((always_inline))
        inline void load(const device uint* base, uint step, uint lane, thread uint4& lo, thread uint4& hi) {
            constexpr uint count = K / 8u;
            const uint width = (K == 1152u && step == 4u) ? 16u : 32u;
            const uint2 meta = reinterpret_cast<const device uint2*>(base + K)[step];
            const device uint* body = base + step * 224u;
            const uint4 a = reinterpret_cast<const device uint4*>(body)[lane];
            const uint2 b = reinterpret_cast<const device uint2*>(body + width * 4u)[lane];
            const uint c = body[width * 6u + lane];
            const uint flag = 1u << lane;
            uint plane = 0xffffffffu;
            if (meta.x & flag) {
                plane = base[7u * count + meta.y + popcount(meta.x & (flag - 1u))];
            }
            constexpr uint m = 0x40404040u;
            const uint last = ((a.x & m) >> 6u) | ((a.y & m) >> 5u) | ((a.z & m) >> 4u)
                | ((a.w & m) >> 3u) | ((b.x & m) >> 2u) | ((b.y & m) >> 1u) | ((c & m) << 1u);
            lo = (a & ~m) | uint4(spread(plane), spread(plane >> 4u), spread(plane >> 8u), spread(plane >> 12u));
            hi = (uint4(b, c, last) & ~m) | uint4(spread(plane >> 16u), spread(plane >> 20u),
                                                  spread(plane >> 24u), spread(plane >> 28u));
        }
        }
        """#

    private static let layoutHeader =
        header + #"""

            namespace ink2mx {
            inline uint gather(uint x) {
                return ((x >> 6u) & 1u) | ((x >> 13u) & 2u) | ((x >> 20u) & 4u) | ((x >> 27u) & 8u);
            }
            template <bool PROMPT, uint K>
            inline uint sourceBlock(uint step, uint lane, uint width) {
                if constexpr (PROMPT) return step * 32u + lane;
                const uint perRow = width >> 2u;
                return (lane / perRow) * (K / 32u) + step * 8u + lane % perRow;
            }
            }
            """#

    private static let pack = MLXFast.metalKernel(
        name: "inkling2_mx_plane_permute", inputNames: ["raw"], outputNames: ["dst"],
        source: #"""
            constexpr uint prefix = PROMPT ? 32u : 0u, count = K / 8u;
            const uint group = thread_position_in_grid.x >> 5u, lane = thread_index_in_simdgroup;
            const device uint* src = raw + group * (K + prefix);
            device uint* target = dst + group * (K + prefix + 32u);
            if constexpr (PROMPT) target[lane] = src[lane];
            const device uint4* values = reinterpret_cast<const device uint4*>(src + prefix);
            device uint* base = target + prefix;
            uint hot = 0u;
            #pragma clang loop unroll(disable)
            for (uint step = 0u; step * 32u < count; ++step) {
                const uint width = min(32u, count - step * 32u);
                const bool active = lane < width;
                const uint block = ink2mx::sourceBlock<PROMPT, K>(step, lane, width);
                uint plane = 0xffffffffu;
                if (active) {
                    const uint4 a = values[2u * block], b = values[2u * block + 1u];
                    plane = ink2mx::gather(a.x) | (ink2mx::gather(a.y) << 4u)
                          | (ink2mx::gather(a.z) << 8u) | (ink2mx::gather(a.w) << 12u)
                          | (ink2mx::gather(b.x) << 16u) | (ink2mx::gather(b.y) << 20u)
                          | (ink2mx::gather(b.z) << 24u) | (ink2mx::gather(b.w) << 28u);
                    constexpr uint m = 0x40404040u;
                    device uint* body = base + step * 224u;
                    reinterpret_cast<device uint4*>(body)[lane] = (a & ~m)
                        | (uint4(b.w << 6u, b.w << 5u, b.w << 4u, b.w << 3u) & m);
                    reinterpret_cast<device uint2*>(body + width * 4u)[lane] = (b.xy & ~m)
                        | (uint2(b.w << 2u, b.w << 1u) & m);
                    body[width * 6u + lane] = (b.z & ~m) | ((b.w >> 1u) & m);
                }
                const uint flag = 1u << lane;
                const uint mask = simd_sum(plane != 0xffffffffu ? flag : 0u);
                if (lane == 0u) reinterpret_cast<device uint2*>(base + K)[step] = uint2(mask, hot);
                if (active) {
                    const uint rank = hot + popcount(mask & (flag - 1u));
                    const uint cold = step * 32u + lane - rank;
                    base[7u * count + ((mask & flag) ? rank : count - 1u - cold)] = plane;
                }
                hot += popcount(mask);
            }
            if (lane >= 2u * ((count + 31u) / 32u)) base[K + lane] = 0u;
            """#, header: layoutHeader)

    private static let verify = MLXFast.metalKernel(
        name: "inkling2_mx_plane_check", inputNames: ["raw", "permuted"], outputNames: ["stats"],
        source: #"""
            constexpr uint prefix = PROMPT ? 32u : 0u, count = K / 8u;
            const uint group = thread_position_in_grid.x >> 5u, lane = thread_index_in_simdgroup;
            const device uint* src = raw + group * (K + prefix);
            const device uint* target = permuted + group * (K + prefix + 32u);
            const device uint* base = target + prefix;
            const device uint4* values = reinterpret_cast<const device uint4*>(src + prefix);
            uint bad = 0u, mixed = 0u;
            if constexpr (PROMPT) bad += uint(src[lane] != target[lane]);
            #pragma clang loop unroll(disable)
            for (uint step = 0u; step * 32u < count; ++step) {
                const uint width = min(32u, count - step * 32u);
                const uint2 meta = reinterpret_cast<const device uint2*>(base + K)[step];
                const uint n = popcount(meta.x);
                if (meta.y != mixed || mixed + n > count || (width == 16u && (meta.x >> 16u))) {
                    ++bad;
                    break;
                }
                mixed += n;
                if (lane < width) {
                    const uint block = ink2mx::sourceBlock<PROMPT, K>(step, lane, width);
                    uint4 lo, hi;
                    ink2mx::load<K>(base, step, lane, lo, hi);
                    bad += uint(any(lo != values[2u * block]) || any(hi != values[2u * block + 1u]));
                }
            }
            for (uint i = mixed + lane; i < count; i += 32u) bad += uint(base[7u * count + i] != 0xffffffffu);
            const uint errors = simd_sum(bad);
            if (lane == 0u) {
                if (errors) atomic_fetch_add_explicit((device atomic_uint*)stats, errors, memory_order_relaxed);
                atomic_fetch_add_explicit((device atomic_uint*)(stats + 1), mixed, memory_order_relaxed);
            }
            """#, header: layoutHeader)

    /// Keep the old layout if the bank fails the byte check or averages at least
    /// twelve nonconstant lanes per 32. Count half tiles by their valid lanes.
    static func build(_ raw: MLXArray, k: Int, prompt: Bool) -> MLXArray? {
        guard enabled, raw.dtype == .uint32, Device.defaultDevice().deviceType == .gpu,
            k == 2304 || k == 1152
        else { return nil }
        let words = prompt ? 2304 : k
        let stride = words + (prompt ? 32 : 0)
        guard raw.size > 0, raw.size % stride == 0 else { return nil }
        let groups = raw.size / stride
        guard groups <= Int(Int32.max) / (stride + 32) else { return nil }
        let args: [(String, any KernelTemplateArg)] = [("PROMPT", prompt), ("K", words)]
        let grid = (groups * 32, 1, 1)
        let layout = pack(
            [raw], template: args, grid: grid, threadGroup: (256, 1, 1),
            outputShapes: [[groups, stride + 32]], outputDTypes: [.uint32])[0]
        let stats = verify(
            [raw, layout], template: args, grid: grid, threadGroup: (256, 1, 1),
            outputShapes: [[2]], outputDTypes: [.uint32], initValue: 0)[0]
        eval(layout, stats)
        let result = stats.asArray(UInt32.self)
        let lanes = groups * (words / 8)
        let mixed = Int(result[1])
        let ok = result[0] == 0 && mixed * 32 < lanes * 12
        if Inkling2BytesProjection.codecLogEnabled || result[0] != 0 {
            let stage = prompt ? "prompt" : "decode"
            let rate = Double(mixed * 32) / Double(lanes)
            let msg = "[MXPlane] \(stage) K=\(k) m=\(rate) mismatch=\(result[0]) enabled=\(ok)\n"
            FileHandle.standardError.write(Data(msg.utf8))
        }
        return ok ? layout : nil
    }
}
