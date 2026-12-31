// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Pack the original 6-bit target head bytes at model load. Reuse the four-row
// verification tile from 9c0b7393 and its MLX arithmetic (Apple Inc., MIT).
// Apply benbuschmann's cb073720 activation preparation to cba9deab's packed bank.
// DARKBLOOM_QWEN4_PACKED_HEAD=0 keeps the original layout.
// DARKBLOOM_QWEN4_PACKED_HEAD_PREP=0 keeps the original two-way choice.
// DARKBLOOM_QWEN4_PACKED_HEAD_GROUPS=1 scores windows of several requests, and
// of one request past four rows, from the same bank (`groupTile`). Off by default;
// `force` skips the timing at load (never the comparison).

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpPackedHead: @unchecked Sendable {
    private static let n = 248_320
    private static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PACKED_HEAD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let prepEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PACKED_HEAD_PREP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static func envMode(_ key: String) -> (enabled: Bool, force: Bool) {
        let raw =
            Qwen4ExpEnvironment.snapshot[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if raw == "force" { return (true, true) }
        return (["1", "true", "on", "yes", "auto", "race"].contains(raw), false)
    }
    /// Rows of all requests together that the group tile serves; none when off.
    static let groupRows: [Int] = groupMode.enabled ? groupWidths : []
    /// Not 12: in the app it took 1.8 times the present time in 11 of 12 launches and the
    /// same in one. Not 9 yet: only three requests with two drafts each reach it, which the
    /// served weights never give them, so the app has not shown it.
    static let groupWidths = [4, 6, 8]
    /// The choice's name in `Qwen4ExpKernelTable`, which a listed GPU never times: a width
    /// without an entry there never serves on it.
    static func groupChoice(rows: Int) -> String { "6-bit head group rows=\(rows)" }
    private static let groupMode = envMode("DARKBLOOM_QWEN4_PACKED_HEAD_GROUPS")
    private static let compactMode = envMode("DARKBLOOM_QWEN4_PACKED_HEAD_COMPACT")
    private static let r1Mode = envMode("DARKBLOOM_QWEN4_PACKED_HEAD_R1")

    private struct Route {
        let tile: MLXFast.MLXFastKernel.Launch
        let prep: MLXFast.MLXFastKernel.Launch?
        var compact: Bool = false

        func run(_ x: MLXArray, _ payload: MLXArray) -> [MLXArray] {
            guard let prep else { return tile([x, payload]) }
            guard let terms = prep([x]).first else { return [] }
            return tile([terms, payload])
        }
    }

    private struct Bank {
        // Independent handles pin the original descriptors across parameter updates.
        let sources: [MLXArray]
        let identities: [UInt]
        let stream: StreamOrDevice
        let payload: MLXArray
        let launches: [Int: Route]
        let groups: [Int: Route]
    }

    private let lock = NSLock()
    private var checked: Bank?

    private static func identities(_ arrays: [MLXArray]) -> [UInt]? {
        var ids: [UInt] = []
        for array in arrays {
            var id: UInt = 0
            var canCache = false
            guard _mlx_array_constant_cache_identity(&id, &canCache, array.ctx) == 0,
                canCache
            else { return nil }
            ids.append(id)
        }
        return ids
    }

    func apply(_ head: QuantizedLinear, x: MLXArray, biases: MLXArray) -> MLXArray? {
        guard x.ndim == 3, x.dim(2) == 2048, x.dtype == .bfloat16,
            head.bits == 6, head.groupSize == 64, head.globalScale == nil,
            let bank = lock.withLock({ checked }), bank.stream == .default
        else { return nil }
        let rows = x.dim(0) * x.dim(1)
        let own = x.dim(0) == 1 ? bank.launches[rows] : nil
        guard let launch = own ?? bank.groups[rows],
            Self.identities([head.weight, head.scales, biases]) == bank.identities,
            let y = launch.run(x, bank.payload).first
        else { return nil }
        if own != nil { return y }
        CBv2WayCounts.took(.packedHead, rows)
        return y.reshaped([x.dim(0), x.dim(1), Self.n])
    }

    /// The widths that the group tile serves (tests).
    var servedGroups: [Int] { lock.withLock { checked?.groups.keys.sorted() ?? [] } }

    /// Packed 6-bit payload ready for read-only SLC warming on verify windows
    /// (`rows` in `2...4`), or nil when packed head is inactive for this head.
    func warmablePayload(for linear: Linear?, rows: Int) -> MLXArray? {
        guard let head = linear as? QuantizedLinear,
            head.bits == 6, head.groupSize == 64, head.globalScale == nil,
            let biases = head.biases,
            let bank = lock.withLock({ checked }),
            bank.launches[rows] != nil,
            bank.stream == .default,
            Self.identities([head.weight, head.scales, biases]) == bank.identities
        else { return nil }
        return bank.payload
    }

    /// Compare every unmasked logit with the promoted target projection.
    /// Only publish successful widths, and never evaluate while holding the lock.
    func prepare(_ linear: Linear) {
        lock.withLock { checked = nil }
        guard Self.enabled, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpTileQMV.enabledInProcess,
            !Qwen4ExpTileR4.enabledBanks.contains(.head),
            let head = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: head)) == ObjectIdentifier(QuantizedLinear.self),
            head.mode == .affine, head.bits == 6, head.groupSize == 64,
            head.bias == nil, head.globalScale == nil, let biases = head.biases,
            head.weight.dtype == .uint32, head.weight.shape == [Self.n, 384],
            head.scales.dtype == .bfloat16, head.scales.shape == [Self.n, 32],
            biases.dtype == .bfloat16, biases.shape == head.scales.shape
        else { return }

        let sources = [head.weight, head.scales, biases].map { array -> MLXArray in
            var copy = mlx_array_new()
            mlx_array_set(&copy, array.ctx)
            return MLXArray(copy)
        }
        guard let ids = Self.identities(sources) else { return }
        let stream = StreamOrDevice.default
        let bank: Bank? = try? withError { error -> Bank? in
            guard
                let payload = Self.pack(
                    sources, grid: (32, 8, Self.n / 4), threadGroup: (32, 8, 1),
                    outputShapes: [[Self.n / 4, 1664]], outputDTypes: [.uint32]
                ).first
            else { return nil }
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(payload)
            func stock(_ x: MLXArray, tile: Bool = true) -> MLXArray? {
                Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: sources[0], scales: sources[1], biases: sources[2],
                    bits: 6, groupSize: 64, multiToken: tile,
                    multiTokenRows: Qwen4ExpMultirowHead.rowsPerSimdgroup, tile: tile)
            }
            var launches: [Int: Route] = [:]
            let widthRange = Self.r1Mode.enabled ? (1 ... 4) : (2 ... 4)
            for rows in widthRange {
                let tile = Self.tile.prepare(
                    template: [("T", DType.bfloat16), ("TC", rows), ("N_SIZE", Self.n)],
                    grid: (32, 2, Self.n / 8), threadGroup: (32, 2, 1),
                    outputShapes: [[1, rows, Self.n]], outputDTypes: [.bfloat16])
                try error.check()
                let direct = Route(tile: tile, prep: nil)
                var inputs = [MLXArray]()
                for (i, scale) in [Float(0.5), 4, 0.01].enumerated() {
                    let x =
                        (MLXRandom.normal(
                            [1, rows, 2048], key: MLXRandom.key(UInt64(0x4844_3600 + 16 * rows + i))
                        )
                        * scale).asType(.bfloat16)
                    guard let reference = stock(x), let result = direct.run(x, payload).first,
                        result.shape == reference.shape, result.dtype == reference.dtype
                    else {
                        break
                    }
                    try error.check()
                    let same = all(result.view(dtype: .uint16) .== reference.view(dtype: .uint16))
                    try error.check()
                    try checkedEval(same)
                    guard same.item(Bool.self) else { break }
                    inputs.append(x)
                }
                guard inputs.count == 3 else { continue }
                func wins(
                    _ candidate: Route, over baseline: Route?, _ label: String,
                    trials: Int = 8, cutoff: Double = 0.99
                ) throws -> Bool {
                    try Qwen4ExpKernelChoice.preferAlternative(
                        label, outputs: 1, trials: trials, cutoff: cutoff
                    ) { alternative, i in
                        let x = inputs[i % inputs.count]
                        if alternative { return candidate.run(x, payload) }
                        if let baseline { return baseline.run(x, payload) }
                        guard let ref = stock(x) else { return [] }
                        return [ref]
                    }
                }
                func checkBits(_ cand: Route, _ probe: ErrorBox) throws -> Bool {
                    for x in inputs {
                        guard let y = cand.run(x, payload).first, let ref = stock(x),
                            y.shape == [1, rows, Self.n], y.dtype == .bfloat16,
                            ref.shape == y.shape, ref.dtype == y.dtype
                        else { return false }
                        var singles = [MLXArray]()
                        for t in 0 ..< rows {
                            guard let single = stock(x[0..., t ..< t + 1, 0...], tile: false),
                                single.shape == [1, 1, Self.n], single.dtype == y.dtype
                            else { return false }
                            singles.append(single)
                        }
                        let bits = y.view(dtype: .uint16)
                        let same = all(bits .== ref.view(dtype: .uint16))
                        let serial = all(
                            bits .== concatenated(singles, axis: 1).view(dtype: .uint16))
                        try probe.check()
                        try checkedEval([same, serial])
                        if !same.item(Bool.self) || !serial.item(Bool.self) { return false }
                    }
                    return true
                }
                let label = "6-bit head rows=\(rows)"
                let faster =
                    (rows == 1 && Self.r1Mode.force) ? true : try wins(direct, over: nil, label)
                try error.check()
                if faster { launches[rows] = direct }
                var prepLaunch: MLXFast.MLXFastKernel.Launch?
                if Self.prepEnabled, rows >= 2 {
                    let selected = try? withError { probe -> Route? in
                        let prep = Self.prep.prepare(
                            grid: (32, 8, rows), threadGroup: (32, 1, 1),
                            outputShapes: [[rows, 8, 288]], outputDTypes: [.float32])
                        try probe.check()
                        prepLaunch = prep
                        let candidate = Route(tile: tile, prep: prep)
                        guard try checkBits(candidate, probe) else { return nil }
                        for packed in [faster, !faster] {
                            let opponent = packed ? "packed" : "stock"
                            let won = try wins(
                                candidate, over: packed ? direct : nil,
                                "\(label) prep vs \(opponent)")
                            try probe.check()
                            guard won else { return nil }
                        }
                        return candidate
                    }
                    if let selected { launches[rows] = selected }
                }
                if Self.compactMode.enabled, let compactKernel = Self.compactTile {
                    let chosen: Route? = try? withError { probe -> Route? in
                        let cTile = compactKernel.prepare(
                            template: [("T", DType.bfloat16), ("TC", rows), ("N_SIZE", Self.n)],
                            grid: (32, 2, Self.n / 8), threadGroup: (32, 2, 1),
                            outputShapes: [[1, rows, Self.n]], outputDTypes: [.bfloat16])
                        try probe.check()
                        var cands = [("compact", Route(tile: cTile, prep: nil, compact: true))]
                        if let prepLaunch, rows >= 2 {
                            cands.append(
                                (
                                    "compact_prep",
                                    Route(tile: cTile, prep: prepLaunch, compact: true)
                                ))
                        }
                        var best = launches[rows]
                        var bestIsCompact = false
                        for (tag, cand) in cands {
                            guard try checkBits(cand, probe) else { continue }
                            if Self.compactMode.force {
                                if !bestIsCompact {
                                    best = cand
                                    bestIsCompact = true
                                }
                                continue
                            }
                            let won = try wins(
                                cand, over: best, "\(label) \(tag) vs incumbent", trials: 12,
                                cutoff: 0.985)
                            try probe.check()
                            if won {
                                best = cand
                                bestIsCompact = true
                            }
                        }
                        return bestIsCompact ? best : nil
                    }
                    if let chosen { launches[rows] = chosen }
                }
            }
            var groups: [Int: Route] = [:]
            for rows in Self.groupRows {
                groups[rows] = try? withError { probe in
                    try Self.groupRoute(rows, payload: payload, probe: probe, stock: stock)
                }
            }
            guard !launches.isEmpty || !groups.isEmpty else { return nil }
            return Bank(
                sources: sources, identities: ids, stream: stream,
                payload: payload, launches: launches, groups: groups)
        }
        lock.withLock { checked = bank }
        let widths = bank?.launches.keys.sorted() ?? []
        let prepared = widths.filter { bank?.launches[$0]?.prep != nil }
        let compactW = widths.filter { bank?.launches[$0]?.compact == true }
        FileHandle.standardError.write(
            Data(
                "[qwen4-packed-head] selected widths \(widths), prepared inputs \(prepared), compact \(compactW)\n"
                    .utf8))
        if !Self.groupRows.isEmpty {
            FileHandle.standardError.write(
                Data("[qwen4-packed-head] group rows \(servedGroups) of \(Self.groupRows)\n".utf8))
        }
    }

    /// The group tile for `rows` window rows, nil unless every logit has the bits
    /// of that row scored alone and the launch beats the head's present route.
    private static func groupRoute(
        _ rows: Int, payload: MLXArray, probe: ErrorBox,
        stock: (MLXArray, Bool) -> MLXArray?
    ) throws -> Route? {
        let route = Route(
            tile: groupTile.prepare(
                template: [("T", DType.bfloat16), ("TC", rows), ("N_SIZE", n)],
                grid: (32, 2, n / 8), threadGroup: (32, 2, 1),
                outputShapes: [[1, rows, n]], outputDTypes: [.bfloat16]),
            prep: prep.prepare(
                grid: (32, 8, rows), threadGroup: (32, 1, 1),
                outputShapes: [[rows, 8, 288]], outputDTypes: [.float32]))
        try probe.check()
        var inputs: [MLXArray] = []
        for (i, scale) in [Float(0.5), 4, 0.01, 60].enumerated() {
            let key = MLXRandom.key(UInt64(0x4847_3600 + 16 * rows + i))
            let x = (MLXRandom.normal([1, rows, 2048], key: key) * scale).asType(.bfloat16)
            var alone: [MLXArray] = []
            for row in 0 ..< rows {
                guard let y = stock(x[0..., row ..< row + 1, 0...], false) else { return nil }
                alone.append(y)
            }
            guard let y = route.run(x, payload).first, y.shape == [1, rows, n],
                alone.allSatisfy({ $0.shape == [1, 1, n] && $0.dtype == y.dtype })
            else { return nil }
            let same = all(
                y.view(dtype: .uint16) .== concatenated(alone, axis: 1).view(dtype: .uint16))
            try probe.check()
            try checkedEval(same)
            guard same.item(Bool.self) else {
                FileHandle.standardError.write(
                    Data("[qwen4-packed-head] group rows \(rows): bits differ, not used\n".utf8))
                return nil
            }
            inputs.append(x)
        }
        if groupMode.force { return route }
        let faster = try Qwen4ExpKernelChoice.preferAlternative(
            groupChoice(rows: rows), outputs: 1, trials: 8, cutoff: 0.99
        ) { alternative, i in
            let x = inputs[i % inputs.count]
            if alternative { return route.run(x, payload) }
            return stock(x, true).map { [$0] } ?? []
        }
        try probe.check()
        return faster ? route : nil
    }

    private static let pack = MLXFast.metalKernel(
        name: "qwen4_pack_head_6bit",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packSource, ensureRowContiguous: true)

    private static let prep = MLXFast.metalKernel(
        name: "qwen4_packed_head_prep",
        inputNames: ["x"], outputNames: ["terms"],
        source: prepSource, header: dotHeader, ensureRowContiguous: true)

    private static let summedTileSource: String? =
        Qwen4ExpLaneSums.on("head")
        ? Qwen4ExpLaneSums.replacingMatches(
            tileSource,
            #"_Pragma\("clang loop unroll\(full\)"\)\s*for \(int t = 0; t < TC; \+\+t\) \{\s*"#
                + #"_Pragma\("clang loop unroll\(full\)"\)\s*for \(int r = 0; r < 4; \+\+r\) \{\s*"#
                + #"const float value = simd_sum\(result\[t\]\[r\]\);\s*"#
                + #"if \(lane == 0\) y\[t \* N_SIZE \+ tile \* 4 \+ r\] = T\(value\);\s*\}\s*\}"#,
            """
            {
              constexpr int NV = TC * 4;
              constexpr int NP = NV <= 4 ? 4 : (NV <= 8 ? 8 : 16);
              static_assert(NV <= 16, "lane sums: at most 16 values");
              float flat[NP];
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < NP; ++i) flat[i] = i < NV ? result[i / 4][i % 4] : 0.0f;
              const float value = qwen4_lane_sum<NP>(flat, lane);
              if (lane < uint(NV)) y[(lane / 4u) * N_SIZE + tile * 4 + lane % 4u] = T(value);
            }
            """, count: 1) : nil

    private static let tile: MLXFast.MLXFastKernel = {
        if Qwen4ExpLaneSums.on("head") {
            Qwen4ExpLaneSums.report("qwen4_packed_head_r4", applied: summedTileSource != nil)
        }
        return MLXFast.metalKernel(
            name: "qwen4_packed_head_r4",
            inputNames: ["x", "bank"], outputNames: ["y"],
            source: summedTileSource ?? tileSource,
            header: summedTileSource == nil ? dotHeader : dotHeader + Qwen4ExpLaneSums.header,
            ensureRowContiguous: true)
    }()

    /// Compact 50-61 GPR variant derived from `summedTileSource`: unpack `wf[12]` once per `(k, r)`,
    /// stream `xv[8]` per `t` from L1 (`0 B` spill, `0 B` TGP on `applegpu_g17s`).
    private static let compactTile: MLXFast.MLXFastKernel? = {
        guard let base = summedTileSource else { return nil }
        let oldK = "for (int k = 0; k < 8; ++k) {"
        let oldHoist = """
              float xv[TC][8];
              float sums[TC];
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                sums[t] = load_head_input(x, t * 8 + k, lane, xv[t]);
              }
            """
        let oldDot = """
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TC; ++t) {
                  result[t][r] += head_dot(wf, xv[t], s, bias, sums[t]);
                }
            """
        guard base.contains(oldK), base.contains(oldHoist), base.contains(oldDot) else {
            return nil
        }
        let src =
            base
            .replacingOccurrences(of: oldK, with: "#pragma clang loop unroll(disable)\n" + oldK)
            .replacingOccurrences(of: oldHoist, with: "")
            .replacingOccurrences(
                of: oldDot,
                with: """
                        #pragma clang loop unroll(disable)
                        for (int t = 0; t < TC; ++t) {
                          float xv[8];
                          const float sum = load_head_input(x, t * 8 + k, lane, xv);
                          result[t][r] += head_dot(wf, xv, s, bias, sum);
                        }
                    """)
        return MLXFast.metalKernel(
            name: "qwen4_packed_head_r4_compact", inputNames: ["x", "bank"], outputNames: ["y"],
            source: src, header: dotHeader + "\n" + Qwen4ExpLaneSums.header + "\n",
            ensureRowContiguous: true)
    }()

    private static let groupTile = MLXFast.metalKernel(
        name: "qwen4_packed_head_group",
        inputNames: ["x", "bank"], outputNames: ["y"],
        source: groupTileSource, header: dotHeader, ensureRowContiguous: true)

    // Each four-row tile has eight 768-byte payloads, then 512 bytes of factors.
    // One lane's uint4 and ushort4 contain bytes 0...3 and 4...5 for all four rows.
    // Putting the factors last keeps every payload at a 256-byte offset.
    private static let packSource = """
        const uint lane = thread_position_in_grid.x;
        const uint block = thread_position_in_grid.y;
        const uint tile = thread_position_in_grid.z;
        device uint* base = bank + tile * 1664;
        device uint* p = base + block * 192;
        const device ushort* src = (const device ushort*)w
            + tile * 4 * 768 + block * 96 + lane * 3;
        uint4 first;
        ushort4 last;
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768;
          first[r] = as_type<uint>(ushort2(v[0], v[1]));
          last[r] = v[2];
        }
        ((device uint4*)p)[lane] = first;
        ((device ushort4*)(p + 128))[lane] = last;
        if (lane < 16) {
          const uint index = (tile * 4 + lane % 4) * 32 + block * 4 + lane / 4;
          base[1536 + block * 16 + lane] = as_type<uint>(ushort2(
              as_type<ushort>(scales[index]), as_type<ushort>(biases[index])));
        }
        """

    /// `tileSource` for more window rows than its registers hold (with 32 sums it
    /// returned wrong logits on an M5 Ultra, with 24 right ones). A window row's inputs are
    /// loaded (from `prep`) when its turn comes and used for all four output rows,
    /// and the weights stay in half, which holds every fragment exactly. The terms,
    /// their order and every rounding are `head_dot`'s.
    ///
    /// us a launch on the served head (M5 Ultra), against the head's tile at 4 / 6 /
    /// 8 / 9 rows: 384 / 507 / 678 / 768 and 515 / 700 / 940 / 1,040; reading the bank
    /// alone takes 360. Weights in one flat array instead of
    /// `half4` cost a fifth more.
    private static let groupTileSource = """
        const uint tile = threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint* base = bank + tile * 1664;
        float result[TC][4] = {};
        _Pragma("clang loop unroll(disable)")
        for (int k = 0; k < 8; ++k) {
          const device uint* p = base + k * 192;
          const uint4 first = ((const device uint4*)p)[lane];
          const ushort4 last = ((const device ushort4*)(p + 128))[lane];
          const uint4 factors = ((const device uint4*)(base + 1536))[k * 4 + lane / 8];
          half4 w[4][3];
          float s[4], bias[4];
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            const uchar4 a = as_type<uchar4>(first[r]);
            const uchar2 b = as_type<uchar2>(last[r]);
            w[r][0] = half4(a.x & 0x3f, a.x & 0xc0, a.y & 0x0f, a.y & 0xf0);
            w[r][1] = half4(a.z & 0x03, a.z & 0xfc, a.w & 0x3f, a.w & 0xc0);
            w[r][2] = half4(b.x & 0x0f, b.x & 0xf0, b.y & 0x03, b.y & 0xfc);
            const ushort2 pair = as_type<ushort2>(factors[r]);
            s[r] = float(as_type<T>(pair.x));
            bias[r] = float(as_type<T>(pair.y));
          }
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            const device float* terms = x + (t * 8 + k) * 288;
            const float4 x0 = ((const device float4*)terms)[2 * lane];
            const float4 x1 = ((const device float4*)terms)[2 * lane + 1];
            const float sum = terms[256 + lane];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 4; ++r) {
              float accum = 0.0f;
              accum += w[r][0].x * x0.x;
              accum += w[r][0].y * x0.y;
              accum += w[r][0].z * (x0.y * 256.0f);
              accum += w[r][0].w * x0.z;
              accum += w[r][1].x * (x0.z * 256.0f);
              accum += w[r][1].y * x0.w;
              accum += w[r][1].z * x1.x;
              accum += w[r][1].w * x1.y;
              accum += w[r][2].x * (x1.y * 256.0f);
              accum += w[r][2].y * x1.z;
              accum += w[r][2].z * (x1.z * 256.0f);
              accum += w[r][2].w * x1.w;
              result[t][r] += s[r] * accum + sum * bias[r];
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0) y[t * N_SIZE + tile * 4 + r] = T(value);
          }
        }
        """

    // One 256-column block has 32 pairs of float4 and 32 contiguous lane sums.
    private static let prepSource = """
        const uint lane = thread_position_in_grid.x;
        const uint block = thread_position_in_grid.z * 8 + thread_position_in_grid.y;
        device float* p = terms + block * 288;
        float xt[8];
        p[256 + lane] = load_head_input(x, block, lane, xt);
        device float4* v = (device float4*)p + 2 * lane;
        v[0] = float4(xt[0], xt[1], xt[2], xt[3]);
        v[1] = float4(xt[4], xt[5], xt[6], xt[7]);
        """

    // Qwen4ExpAffineQMV and TileR4 specialized to two 6-bit packs.
    // MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.
    private static let dotHeader = """
        using namespace metal;

        template <typename T>
        inline float load_head_input(const device T* src, uint block, uint lane, thread float* xt) {
            const device T* x = src + block * 256 + lane * 8;
            float sum = 0.0f;
            for (int i = 0; i < 8; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
            return sum;
        }

        // MLX specializes the same tile launch on the input dtype. Only the
        // temporary FP32 buffer uses this overload. Factors and output stay T.
        inline float load_head_input(const device float* src, uint block, uint lane, thread float* xt) {
            const device float* p = src + block * 288;
            const device float4* v = (const device float4*)p + 2 * lane;
            const float4 a = v[0], b = v[1];
            xt[0] = a.x; xt[1] = a.y; xt[2] = a.z; xt[3] = a.w;
            xt[4] = b.x; xt[5] = b.y; xt[6] = b.z; xt[7] = b.w;
            return p[256 + lane];
        }

        inline float head_dot(const thread float* wf, const thread float* xt,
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
        """

    private static let tileSource = """
        const uint tile = threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint* base = bank + tile * 1664;
        float result[TC][4] = {};
        for (int k = 0; k < 8; ++k) {
          const device uint* p = base + k * 192;
          const uint4 first = ((const device uint4*)p)[lane];
          const ushort4 last = ((const device ushort4*)(p + 128))[lane];
          const uint4 factors = ((const device uint4*)(base + 1536))[k * 4 + lane / 8];
          float xv[TC][8];
          float sums[TC];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            sums[t] = load_head_input(x, t * 8 + k, lane, xv[t]);
          }
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            // The twelve original fragments in qmv_unpack<8, 6> order.
            const uchar4 a = as_type<uchar4>(first[r]);
            const uchar2 b = as_type<uchar2>(last[r]);
            float wf[12];
            wf[0] = a.x & 0x3f;
            wf[1] = a.x & 0xc0;
            wf[2] = a.y & 0x0f;
            wf[3] = a.y & 0xf0;
            wf[4] = a.z & 0x03;
            wf[5] = a.z & 0xfc;
            wf[6] = a.w & 0x3f;
            wf[7] = a.w & 0xc0;
            wf[8] = b.x & 0x0f;
            wf[9] = b.x & 0xf0;
            wf[10] = b.y & 0x03;
            wf[11] = b.y & 0xfc;
            const ushort2 pair = as_type<ushort2>(factors[r]);
            const float s = float(as_type<T>(pair.x));
            const float bias = float(as_type<T>(pair.y));
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              result[t][r] += head_dot(wf, xv[t], s, bias, sums[t]);
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0) y[t * N_SIZE + tile * 4 + r] = T(value);
          }
        }
        """
}
