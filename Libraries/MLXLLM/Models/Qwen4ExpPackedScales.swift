// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// A second, smaller copy of the scales and biases of the routed expert banks,
/// made in memory at load. The checkpoint on disk and the dense arrays are not
/// touched; the dense arrays stay for every kernel that does not read the copy.
///
/// Each (scale, bias) pair of bf16 values (32 bits) is held as 20 bits: a
/// `uint16` and a nibble, with the nibbles of eight pairs in one `uint32`.
///
///     p  : [15] fs0  [14] sg  [13:7] bias mantissa  [6:0] scale mantissa
///     n  : [3:1] fd  [0] fs1
///     es = ES_LO + fs          (scale exponent, a window of four values)
///     eb = es + fd + D_LO - 1  (bias exponent, fd 1...7)
///     scale sign = sg, bias sign = !sg
///
/// `fd == 0` marks an escape: the low 17 bits of `p` and `n` index a table of
/// the raw pair (`scale << 16 | bias`), so that no pair is ever approximated.
/// A pair whose signs agree, or whose exponents are outside the windows, is an
/// escape. A bank with more than 8,192 words holding an escape stays dense.
/// Every value is rebuilt by integer operations from the same bf16 bits.
///
/// At load, each bank is packed on the GPU and every pair is rebuilt and
/// compared with the dense array (`bad` count); a bank that fails, or any
/// failed launch, stays dense. Nothing runs unless one of the switches is `1` (judged in 739c4c94: no gain):
///
/// - `DARKBLOOM_QWEN4_PACKED_SCALES` expert front and tail of 2 to 4 rows,
/// - `DARKBLOOM_QWEN4_PACKED_SCALES_JOINT` the paired front (four rows a SIMD group) and
///   tail over two windows,
/// - `DARKBLOOM_QWEN4_PACKED_SCALES_PROMPT` the prompt phase's expert kernel.
///
/// The copy is found by the identity of the bank's `weight` array.
final class Qwen4ExpPackedScalesBank: @unchecked Sendable {
    let source: MLXArray
    let p: MLXArray
    let nibbles: MLXArray
    let table: MLXArray
    /// `[esLo, dLo]` as int32, read by the kernels.
    let params: MLXArray
    let esLo: Int
    let dLo: Int
    /// Words of eight pairs that hold an escape.
    let escapes: Int
    let pairs: Int

    init(
        source: MLXArray, p: MLXArray, nibbles: MLXArray, table: MLXArray, esLo: Int, dLo: Int,
        escapes: Int, pairs: Int
    ) {
        self.source = source
        self.p = p
        self.nibbles = nibbles
        self.table = table
        self.params = MLXArray([Int32(esLo), Int32(dLo)])
        self.esLo = esLo
        self.dLo = dLo
        self.escapes = escapes
        self.pairs = pairs
    }
}

enum Qwen4ExpPackedScales {
    private static func on(_ name: String) -> Bool {
        let raw = Qwen4ExpEnvironment.snapshot[name]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }
    static let decodeEnabled = on("DARKBLOOM_QWEN4_PACKED_SCALES")
    static let jointEnabled = on("DARKBLOOM_QWEN4_PACKED_SCALES_JOINT")
    static let promptEnabled = on("DARKBLOOM_QWEN4_PACKED_SCALES_PROMPT")
    static var anyEnabled: Bool { decodeEnabled || jointEnabled || promptEnabled }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var banks = [ObjectIdentifier: Qwen4ExpPackedScalesBank]()

    /// The checked copy of the bank whose weight array is `weight`; nil when
    /// the bank stays dense (or nothing was packed).
    static func bank(for weight: MLXArray) -> Qwen4ExpPackedScalesBank? {
        guard anyEnabled else { return nil }
        let found = lock.withLock { banks[ObjectIdentifier(weight)] }
        return found?.source === weight ? found : nil
    }

    /// Words (eight pairs) that may hold an escape; the table has 8 entries each.
    static let escapeWordCap = 8192
    static let tableSize = escapeWordCap * 8

    /// Decoder shared by the kernels of every step. Integer work only.
    static let header = """
        inline bool qwen4_sb20_pack(uint s, uint c, int esLo, int dLo, thread uint& p, thread uint& nb) {
          const int es = int((s >> 7) & 255u), ec = int((c >> 7) & 255u);
          const int fs = es - esLo, fd = ec - es - dLo + 1;
          const bool ok = ((s >> 15) != (c >> 15)) && fs >= 0 && fs <= 3 && fd >= 1 && fd <= 7;
          if (!ok) return false;
          p = ((uint(fs) & 1u) << 15) | ((s >> 15) << 14) | ((c & 127u) << 7) | (s & 127u);
          nb = (uint(fd) << 1) | (uint(fs) >> 1);
          return true;
        }

        inline uint2 qwen4_sb20_bits(uint p, uint nib, int esLo, int dLo, const device uint* table) {
          const uint fd = nib >> 1;
          if (fd == 0) {
            const uint idx = (p & 0x3fffu) | (((p >> 15) & 1u) << 14) | ((nib & 1u) << 15);
            const uint t = table[idx];
            return uint2(t >> 16, t & 0xffffu);
          }
          const uint es = uint(esLo) + ((p >> 15) | ((nib & 1u) << 1));
          const uint eb = es + fd + uint(dLo - 1);
          const uint sg = (p >> 14) & 1u;
          return uint2((sg << 15) | (es << 7) | (p & 127u),
              ((sg ^ 1u) << 15) | (eb << 7) | ((p >> 7) & 127u));
        }

        inline float2 qwen4_sb20(uint p, uint nib, int esLo, int dLo, const device uint* table) {
          const uint2 v = qwen4_sb20_bits(p, nib, esLo, dLo, table);
          return float2(as_type<float>(v.x << 16), as_type<float>(v.y << 16));
        }
        """

    /// Routed gate/up pair rows over a packed bank: `pair_rows` with the scale
    /// and bias of each group rebuilt from `pg`/`ng` (and `pu`/`nu`), in the same
    /// order and with the same `qmv_qdot`. `ng` holds a uint32 of nibbles for
    /// every eight pairs; the pointers start at a multiple of eight pairs.
    static let pairHeader = """
        template <typename T, int BITS, int GS, int PPT, int K, int RR>
        inline void pair_rows_sb20(const device T* x_row, const device uint32_t* wg,
            const device uint16_t* pg, const device uint32_t* ng,
            const device uint32_t* wu, const device uint16_t* pu, const device uint32_t* nu,
            int out_row, uint lane, thread float* gate, thread float* up,
            int esLo, int dLo, const device uint32_t* table) {
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int STEP = GS / VPT;
          constexpr int WB = K * BP / PF, WG = K / GS;
          const device uint8_t* g8 = (const device uint8_t*)wg + out_row * WB + int(lane) * PPT * BP;
          const device uint8_t* u8 = (const device uint8_t*)wu + out_row * WB + int(lane) * PPT * BP;
          const int gi = out_row * WG + int(lane) / STEP;
          const device T* xp = x_row + int(lane) * VPT;
          for (int k = 0; k < K; k += BLOCK) {
            float xv[VPT];
            const float sum = stock_load_vector<T, VPT, BITS>(xp + k, xv);
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < RR; ++r) {
              const int o = r * WB + k / PF * BP, q = gi + r * WG + k / GS;
              const uint sh = uint(q & 7) * 4u;
              const float2 sbg = qwen4_sb20(uint(pg[q]), (ng[q >> 3] >> sh) & 15u, esLo, dLo, table);
              const float2 sbu = qwen4_sb20(uint(pu[q]), (nu[q >> 3] >> sh) & 15u, esLo, dLo, table);
              gate[r] += qmv_qdot<VPT, BITS>(g8 + o, xv, sbg.x, sbg.y, sum);
              up[r] += qmv_qdot<VPT, BITS>(u8 + o, xv, sbu.x, sbu.y, sum);
            }
          }
        }
        """

    /// `tail_down<T, 4, 1, R>` (one row of input) over a packed down bank. A row
    /// of the down bank has eight groups, so `nib[row]` is its one word.
    static let tailHeader = """
        template <typename T, int R>
        inline void tail_down_sb20(
            const device T* x, const device uint* w, const device uint16_t* p,
            const device uint32_t* nib, const device uint32_t* table, const device int32_t* prm,
            uint first, uint lane, thread vec<T, R>* out) {
          constexpr int VPT = 16;
          float acc[R] = {};
          uint2 words[R];
          float s[R], b[R];
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            const uint pw = (first + r) * 64 + lane * 2;
            const uint g = (first + r) * 8 + lane / 4;
            words[r] = uint2(*(const device packed_uint2*)(w + pw));
            const float2 sb = qwen4_sb20(
                uint(p[g]), (nib[first + r] >> (4u * (lane / 4u))) & 15u, prm[0], prm[1], table);
            s[r] = sb.x;
            b[r] = sb.y;
          }
          float xv[VPT];
          const float sum = dedup_qmv_load_vector<T, VPT, 4>(x + lane * VPT, xv);
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            acc[r] += dedup_qmv_qdot_bytes<VPT, 4>((const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
          }
          #pragma unroll
          for (uint r = 0; r < R; ++r) out[0][r] = T(simd_sum(acc[r]));
        }
        """

    /// `tail_down_lane<T, 4, R>` over a packed down bank (the lane-sum tail).
    static let tailLaneHeader = """
        template <typename T, int R>
        inline T tail_down_lane_sb20(
            const device T* x, const device uint* w, const device uint16_t* p,
            const device uint32_t* nib, const device uint32_t* table, const device int32_t* prm,
            uint first, uint lane) {
          constexpr int VPT = 16;
          float acc[R] = {};
          uint2 words[R];
          float s[R], b[R];
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            const uint pw = (first + r) * 64 + lane * 2;
            const uint g = (first + r) * 8 + lane / 4;
            words[r] = uint2(*(const device packed_uint2*)(w + pw));
            const float2 sb = qwen4_sb20(
                uint(p[g]), (nib[first + r] >> (4u * (lane / 4u))) & 15u, prm[0], prm[1], table);
            s[r] = sb.x;
            b[r] = sb.y;
          }
          float xv[VPT];
          const float sum = dedup_qmv_load_vector<T, VPT, 4>(x + lane * VPT, xv);
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            acc[r] += dedup_qmv_qdot_bytes<VPT, 4>((const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
          }
          return T(qwen4_lane_sum<R>(acc, lane));
        }
        """

    private static let flagKernel = MLXFast.metalKernel(
        name: "qwen4_sb20_flag", inputNames: ["s", "c", "prm"], outputNames: ["flags"],
        source: """
            const uint w = thread_position_in_grid.x;
            if (w >= uint(prm[2])) return;
            uint anyEscape = 0;
            for (uint j = 0; j < 8; ++j) {
              uint p = 0, nb = 0;
              if (!qwen4_sb20_pack(s[8 * w + j], c[8 * w + j], prm[0], prm[1], p, nb)) anyEscape = 1;
            }
            flags[w] = anyEscape;
            """,
        header: header, ensureRowContiguous: true)

    private static let packKernel = MLXFast.metalKernel(
        name: "qwen4_sb20_pack", inputNames: ["s", "c", "prm", "escmap"],
        outputNames: ["P", "NIB", "table"],
        source: """
            const uint w = thread_position_in_grid.x;
            if (w >= uint(prm[2])) return;
            const uint pos = escmap[w];
            uint word = 0;
            for (uint j = 0; j < 8; ++j) {
              const uint sv = s[8 * w + j], cv = c[8 * w + j];
              uint p = 0, nb = 0;
              if (!qwen4_sb20_pack(sv, cv, prm[0], prm[1], p, nb)) {
                const uint idx = (pos - 1u) * 8u + j;
                p = (idx & 0x3fffu) | (((idx >> 14) & 1u) << 15);
                nb = (idx >> 15) & 1u;
                table[idx] = (sv << 16) | cv;
              }
              P[8 * w + j] = ushort(p);
              word |= nb << (4u * j);
            }
            NIB[w] = word;
            """,
        header: header, ensureRowContiguous: true)

    private static let verifyKernel = MLXFast.metalKernel(
        name: "qwen4_sb20_verify", inputNames: ["s", "c", "prm", "P", "NIB", "table"],
        outputNames: ["bad_words"],
        source: """
            const uint w = thread_position_in_grid.x;
            if (w >= uint(prm[2])) return;
            uint bad = 0;
            const uint word = NIB[w];
            for (uint j = 0; j < 8; ++j) {
              const uint2 v = qwen4_sb20_bits(
                  uint(P[8 * w + j]), (word >> (4u * j)) & 15u, prm[0], prm[1], table);
              bad += (v.x != uint(s[8 * w + j]) || v.y != uint(c[8 * w + j])) ? 1u : 0u;
            }
            bad_words[w] = bad;
            """,
        header: header, ensureRowContiguous: true)

    /// Packs one bank. Returns nil (dense) on any failure or check.
    static func pack(weight: MLXArray, scales: MLXArray, biases: MLXArray)
        -> Qwen4ExpPackedScalesBank?
    {
        guard scales.dtype == .bfloat16, biases.dtype == .bfloat16, scales.shape == biases.shape,
            let groups = scales.shape.last, groups == 32 || groups == 8, scales.size % 8 == 0
        else { return nil }
        let n = scales.size
        let words = n / 8
        let s = scales.view(dtype: .uint16).reshaped(-1)
        let c = biases.view(dtype: .uint16).reshaped(-1)

        // Windows from every 13th pair. They decide how many escapes there are,
        // never whether a value is exact.
        let sample = [s[.stride(by: 13)], c[.stride(by: 13)]]
        guard (try? checkedEval(sample)) != nil else { return nil }
        let ss = sample[0].asArray(UInt16.self), cs = sample[1].asArray(UInt16.self)
        guard ss.count == cs.count, !ss.isEmpty else { return nil }
        var esCount = [Int](repeating: 0, count: 256)
        var dCount = [Int](repeating: 0, count: 64)
        for i in 0 ..< ss.count {
            let es = Int((ss[i] >> 7) & 255)
            let d = Int((cs[i] >> 7) & 255) - es
            esCount[es] += 1
            if d >= -16, d < 48 { dCount[d + 16] += 1 }
        }
        func best(_ count: [Int], _ width: Int) -> Int {
            var lo = 0
            var top = -1
            var sum = count[0 ..< width].reduce(0, +)
            var start = 0
            while true {
                if sum > top {
                    top = sum
                    lo = start
                }
                if start + width >= count.count { break }
                sum += count[start + width] - count[start]
                start += 1
            }
            return lo
        }
        let esLo = best(esCount, 4)
        let dLo = best(dCount, 7) - 16
        let prm = MLXArray([Int32(esLo), Int32(dLo), Int32(words), 0])
        let grid = (words, 1, 1)
        let group = (256, 1, 1)

        let flagged = flagKernel(
            [s, c, prm], grid: grid, threadGroup: group, outputShapes: [[words]],
            outputDTypes: [.uint32])
        guard flagged.count == 1, (try? checkedEval(flagged)) != nil else { return nil }
        let flags = flagged[0].asArray(UInt32.self)
        guard flags.count == words else { return nil }
        var map = [UInt32](repeating: 0, count: words)
        var escWords = 0
        for w in 0 ..< words where flags[w] != 0 {
            escWords += 1
            if escWords > escapeWordCap { return nil }
            map[w] = UInt32(escWords)
        }

        let packed = packKernel(
            [s, c, prm, MLXArray(map)], grid: grid, threadGroup: group,
            outputShapes: [[n], [words], [tableSize]],
            outputDTypes: [.uint16, .uint32, .uint32], initValue: 0)
        guard packed.count == 3, (try? checkedEval(packed)) != nil else { return nil }

        let checked = verifyKernel(
            [s, c, prm, packed[0], packed[1], packed[2]], grid: grid, threadGroup: group,
            outputShapes: [[words]], outputDTypes: [.uint32])
        guard checked.count == 1 else { return nil }
        let bad = checked[0].sum()
        guard (try? checkedEval(bad)) != nil, bad.item(Int.self) == 0 else { return nil }

        let escapes = escWords
        return Qwen4ExpPackedScalesBank(
            source: weight, p: packed[0], nibbles: packed[1], table: packed[2], esLo: esLo,
            dLo: dLo, escapes: escapes, pairs: n)
    }

    /// Packs the gate/up and the down bank of every layer, when a switch is on.
    static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        guard anyEnabled, Device.defaultDevice().deviceType == .gpu else { return }
        lock.withLock { banks.removeAll() }
        let start = DispatchTime.now().uptimeNanoseconds
        var packedBanks = 0
        var denseBanks = 0
        var escapeWords = 0
        var denseBytes = 0
        var packedBytes = 0
        var found = [ObjectIdentifier: Qwen4ExpPackedScalesBank]()
        for layer in layers {
            guard let banks = layer.mlp.switchMLP.qwen4DecodeBanks(
                MLXArray.zeros([4, 8], dtype: .uint32))
            else {
                denseBanks += 2
                continue
            }
            for bank in [banks.gateUp, banks.down] {
                guard bank.bits == 4, bank.groupSize == 64,
                    let result = pack(weight: bank.weight, scales: bank.scales, biases: bank.biases)
                else {
                    denseBanks += 1
                    continue
                }
                found[ObjectIdentifier(bank.weight)] = result
                packedBanks += 1
                escapeWords += result.escapes
                denseBytes += result.pairs * 4
                packedBytes +=
                    result.pairs * 2 + result.pairs / 2 + Self.tableSize * 4
            }
        }
        lock.withLock { banks = found }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-packed-scales] banks packed \(packedBanks) dense \(denseBanks) "
            + "escape-words \(escapeWords) scale+bias MB \(denseBytes >> 20) -> \(packedBytes >> 20) "
            + "load \(Int(ms)) ms decode=\(decodeEnabled) joint=\(jointEnabled) "
            + "prompt=\(promptEnabled)\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}

/// W17-15 SB20 lossless decode bank arm: an explicit default-OFF production
/// gate (`DARKBLOOM_QWEN4_DECODE_MOE_SB20`), reviewed exact `1` only, scoped
/// to `qwen4_moe`/`qwen4_moe_text` on Apple M5 Ultra. The legacy verify-Q8
/// `envMode` parsing shared with `Qwen4ExpVerifyTile8` is unchanged.
enum Qwen4ExpSB20Interleaved {
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed

    static let decodeKey = Qwen4ExpProductionArms.sb20DecodeKey

    static func reviewedDecodeActive(
        modelType: String?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpu: String = Qwen4ExpInexactOptIn.gpuName
    ) -> Bool {
        Qwen4ExpProductionGates.sb20DecodeActive(
            modelType: modelType, environment: environment, gpu: gpu)
    }

    /// Legacy switch parsing shared by the verify Q8 launches: unset/`0|false|off|no` off,
    /// `1|true|on|yes|auto|race` race, any other value forced/named.
    static func envMode(_ key: String) -> (enabled: Bool, force: String?) {
        let r = Qwen4ExpEnvironment.snapshot[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if r.isEmpty || ["0", "false", "off", "no"].contains(r) { return (false, nil) }
        if ["1", "true", "on", "yes", "auto", "race"].contains(r) { return (true, nil) }
        return (true, r)
    }

    private static let sb20Lock = NSLock()
    nonisolated(unsafe) private static var active = false
    nonisolated(unsafe) static var decodeKeepGateUp = false
    nonisolated(unsafe) static var decodeKeepDown = false
    nonisolated(unsafe) private static var banks =
        [ObjectIdentifier: (w: MLXArray, s: MLXArray, b: MLXArray, pkts: MLXArray, meta: MLXArray, gateUp: Bool)]()

    /// Process-wide reviewed gate. When OFF (the default), clears banks and
    /// keep flags without touching the GPU; the parent path runs unchanged.
    @discardableResult
    static func configure(
        modelType: String?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpu: String = Qwen4ExpInexactOptIn.gpuName
    ) -> Bool {
        let enabled = reviewedDecodeActive(
            modelType: modelType, environment: environment, gpu: gpu)
        return sb20Lock.withLock {
            if !enabled {
                banks.removeAll()
                decodeKeepGateUp = false
                decodeKeepDown = false
            }
            active = enabled
            return enabled
        }
    }

    static var decodeSB20Mode: (enabled: Bool, force: String?) {
        sb20Lock.withLock { (active, nil) }
    }

    static var packedBankCount: Int { sb20Lock.withLock { banks.count } }

    static func bank(
        forWeight w: MLXArray, scales s: MLXArray, biases b: MLXArray
    ) -> (pkts: MLXArray, meta: MLXArray)? {
        sb20Lock.withLock {
            guard active, let h = banks[ObjectIdentifier(w)], h.w === w, h.s === s, h.b === b
            else { return nil }
            return (h.pkts, h.meta)
        }
    }

    static func bank(for b: Packed) -> (pkts: MLXArray, meta: MLXArray)? {
        guard decodeSB20Mode.enabled else { return nil }
        return bank(forWeight: b.weight, scales: b.scales, biases: b.biases)
    }

    static func gateUpBank(for b: Packed) -> (pkts: MLXArray, meta: MLXArray)? {
        guard decodeSB20Mode.enabled else { return nil }
        return bank(forWeight: b.weight, scales: b.scales, biases: b.biases)
    }

    static func releaseDownIfUnused(_ decodeKeep: Bool) {
        if !(decodeKeep || decodeKeepDown) {
            sb20Lock.withLock { banks = banks.filter { $0.value.gateUp } }
        }
    }

    static func releaseGateUpIfUnused(_ decodeKeep: Bool) {
        if !(decodeKeep || decodeKeepGateUp) {
            sb20Lock.withLock { banks = banks.filter { !$0.value.gateUp } }
        }
    }

    static let decodeHeader = """
inline uint2 sb20i_bits(uint p, uint nb, uint lut, const device uint* m) {
  const uint lh = simd_shuffle(lut, ushort(((p >> 15u) << 4u) | (nb & 15u)));
  if (nb == 15u) { const uint r = m[32u + p]; return uint2(r >> 16u, r & 0xFFFFu); }
  const uint sg = (p >> 14u) & 1u;
  return uint2((sg << 15u) | (lh & 0xFFFFu) | (p & 0x7Fu), ((sg ^ 1u) << 15u) | (lh >> 16u) | ((p >> 7u) & 0x7Fu));
}
inline float2 sb20i_row(uint pw0, uint r, uint g, uint lut, const device uint* m) {
  const uint pw = simd_shuffle(pw0, ushort(r * 5u + (g >> 1))), nw = simd_shuffle(pw0, ushort(r * 5u + 4u));
  const uint2 v = sb20i_bits((g & 1u) ? (pw >> 16u) : (pw & 0xFFFFu), (nw >> (4u * g)) & 15u, lut, m);
  return float2(as_type<float>(v.x << 16u), as_type<float>(v.y << 16u));
}
inline ushort2 sb20i_load_u2(const device uint* pkts, const device uint* m, size_t pkt, uint g, uint lut) {
  const size_t base = pkt * 5u;
  const uint pw = pkts[base + (g >> 1)], nw = pkts[base + 4u];
  return ushort2(sb20i_bits((g & 1u) ? (pw >> 16u) : (pw & 0xFFFFu), (nw >> (4u * g)) & 15u, lut, m));
}
inline float2 sb20i_load_f(const device uint* pkts, const device uint* m, size_t pkt, uint g, uint lut) {
  const ushort2 u = sb20i_load_u2(pkts, m, pkt, g, lut);
  return float2(as_type<float>(uint(u.x) << 16u), as_type<float>(uint(u.y) << 16u));
}

"""

    private static let packHeader = "using namespace metal;\n" + decodeHeader + """
inline bool sb20i_find(uint sv, uint cv, const threadgroup uint* tl, thread uint& p, thread uint& nb) {
  if (((sv ^ cv) & 0x8000u) == 0u) return false;
  const uint t = ((cv & 0x7F80u) << 16u) | (sv & 0x7F80u);
  for (uint s = 0u; s < 31u; ++s) if ((s & 15u) != 15u && tl[s] == t) {
    p = ((s >> 4u) << 15u) | (((sv >> 15u) & 1u) << 14u) | ((cv & 0x7Fu) << 7u) | (sv & 0x7Fu); nb = s & 15u; return true;
  }
  return false;
}

"""
    private static let tlPre = "alignas(16) threadgroup uint tl[32]; const uint lid = thread_position_in_threadgroup.x, w = thread_position_in_grid.x;\nif (lid < 32u) tl[lid] = lut[lid]; threadgroup_barrier(mem_flags::mem_threadgroup);\nconst size_t b = size_t(w) * 8u;\n"
    private static let flagK = MLXFast.metalKernel(name: "qwen4_sb20i_flag", inputNames: ["s", "c", "lut"], outputNames: ["cnt"], source: tlPre + """
uint e = 0u;
for (uint j = 0u; j < 8u; ++j) { uint p = 0u, nb = 0u; if (!sb20i_find(uint(s[b + j]), uint(c[b + j]), tl, p, nb)) ++e; }
cnt[w] = int(e);
\(KernelScratch.clear("tl"))
""", header: packHeader, ensureRowContiguous: true)
    private static let packK = MLXFast.metalKernel(name: "qwen4_sb20i_pack", inputNames: ["s", "c", "lut", "eb"], outputNames: ["pkts", "meta", "bad"], source: tlPre + """
const uint ln = thread_index_in_simdgroup; if (w < 32u) meta[w] = tl[w];
uint ep = eb[w], pa[8], nw = 0u;
for (uint j = 0u; j < 8u; ++j) {
  const uint sv = uint(s[b + j]), cv = uint(c[b + j]); uint p = 0u, nb = 0u;
  if (!sb20i_find(sv, cv, tl, p, nb)) { meta[32u + ep] = (sv << 16u) | cv; p = ep++; nb = 15u; }
  pa[j] = p; nw |= nb << (4u * j);
}
device uint* d = pkts + size_t(w) * 5u;
for (uint k = 0u; k < 4u; ++k) d[k] = (pa[2u * k] & 0xFFFFu) | (pa[2u * k + 1u] << 16u);
d[4] = nw;
const uint lutv = tl[ln], nw2 = d[4]; uint be = 0u;
for (uint j = 0u; j < 8u; ++j) {
  const uint pw = d[j >> 1];
  const uint2 v = sb20i_bits((j & 1u) ? (pw >> 16u) : (pw & 0xFFFFu), (nw2 >> (4u * j)) & 15u, lutv, meta);
  be += uint(any(v != uint2(s[b + j], c[b + j])));
}
const uint bs = simd_sum(be); if (ln == 0u) bad[w >> 5u] = bs;
\(KernelScratch.clear("tl"))
""", header: packHeader, ensureRowContiguous: true)

    /// Pack bf16 scale+bias arrays into lossless 20-bit packets. The GPU
    /// kernel re-decodes every pair and rejects the bank on any mismatch.
    static func packArrays(scales: MLXArray, biases: MLXArray) -> (pkts: MLXArray, meta: MLXArray)? {
        guard Device.defaultDevice().deviceType == .gpu, scales.dtype == .bfloat16, biases.dtype == .bfloat16,
            biases.shape == scales.shape, scales.size > 0, scales.size % 2048 == 0 else { return nil }
        let nP = scales.size / 8, g = (nP, 1, 1), tg = (256, 1, 1), st = max(1, scales.size / 65536)
        let s = scales.view(dtype: .uint16).reshaped(-1), c = biases.view(dtype: .uint16).reshaped(-1)
        let sS = s[.stride(by: st)], sC = c[.stride(by: st)]
        guard (try? checkedEval([sS, sC])) != nil else { return nil }
        let ss = sS.asArray(UInt16.self), cs = sC.asArray(UInt16.self)
        var h = [UInt32: Int](), lh = [UInt32](repeating: 0xFFFF_FFFF, count: 32)
        for i in 0 ..< ss.count {
            let sv = UInt32(ss[i]), cv = UInt32(cs[i])
            if ((sv ^ cv) & 0x8000) != 0 {
                h[((cv & 0x7F80) << 16) | (sv & 0x7F80), default: 0] += 1
            }
        }
        for sl in 0 ..< 31 where (sl & 15) != 15 && !h.isEmpty {
            var bk: UInt32 = 0, bv = -1
            for (k, v) in h where v > bv || (v == bv && k < bk) { bk = k; bv = v }
            lh[sl] = bk
            h.removeValue(forKey: bk)
        }
        let lut = MLXArray(lh)
        guard let cnt = flagK([s, c, lut], grid: g, threadGroup: tg, outputShapes: [[nP]], outputDTypes: [.int32]).first else { return nil }
        let tot = cnt.sum(), eb = cumsum(cnt, axis: 0, inclusive: false).asType(.uint32)
        guard (try? checkedEval([tot, eb])) != nil else { return nil }
        let nE = tot.item(Int.self)
        guard nE >= 0, nE <= 65536 else { return nil }
        let pk = packK(
            [s, c, lut, eb], grid: g, threadGroup: tg,
            outputShapes: [[nP, 5], [32 + max(1, nE)], [nP / 32]],
            outputDTypes: [.uint32, .uint32, .uint32], initValue: 0)
        guard pk.count == 3 else { return nil }
        let bs = pk[2].sum()
        guard (try? checkedEval([pk[0], pk[1], bs])) != nil, bs.item(Int.self) == 0 else { return nil }
        return (pk[0], pk[1])
    }

    @discardableResult
    static func packBank(weight: MLXArray, scales: MLXArray, biases: MLXArray) -> Bool {
        guard decodeSB20Mode.enabled else { return false }
        if bank(forWeight: weight, scales: scales, biases: biases) != nil { return true }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        guard let pk = packArrays(scales: scales, biases: biases) else { return false }
        sb20Lock.withLock {
            banks[ObjectIdentifier(weight)] = (weight, scales, biases, pk.pkts, pk.meta, scales.dim(-1) == 32)
        }
        return true
    }

    @discardableResult
    static func packDown(_ blocks: [Qwen35SparseMoeBlock], ignoreEnv: Bool = false) -> Bool {
        guard decodeSB20Mode.enabled else { return false }
        let z = MLXArray.zeros([1, 8], dtype: .uint32)
        for blk in blocks {
            guard let b = blk.switchMLP.qwen4DecodeBanks(z)?.down,
                b.bits == 4, b.groupSize == 64,
                b.weight.dtype == .uint32, b.weight.shape == [256, 2048, 64],
                b.scales.dtype == .bfloat16, b.biases.dtype == .bfloat16,
                b.scales.shape == [256, 2048, 8], b.biases.shape == b.scales.shape,
                packBank(weight: b.weight, scales: b.scales, biases: b.biases)
            else { return false }
        }
        return true
    }

    @discardableResult
    static func packGateUp(_ blocks: [Qwen35SparseMoeBlock], ignoreEnv: Bool = false) -> Bool {
        guard decodeSB20Mode.enabled else { return false }
        let z = MLXArray.zeros([1, 8], dtype: .uint32)
        for blk in blocks {
            guard let b = blk.switchMLP.qwen4DecodeBanks(z)?.gateUp,
                b.bits == 4, b.groupSize == 64,
                b.weight.dtype == .uint32, b.weight.shape == [256, 1024, 256],
                b.scales.dtype == .bfloat16, b.biases.dtype == .bfloat16,
                b.scales.shape == [256, 1024, 32], b.biases.shape == b.scales.shape,
                packBank(weight: b.weight, scales: b.scales, biases: b.biases)
            else { return false }
        }
        return true
    }

    @discardableResult
    static func ensureAllDown(_ layers: [Qwen4ExpDecoderLayer]) -> Bool {
        var bs = [Qwen35SparseMoeBlock]()
        bs.reserveCapacity(layers.count)
        for l in layers { bs.append(l.mlp) }
        return packDown(bs, ignoreEnv: true)
    }

    @discardableResult
    static func ensureAllGateUp(_ layers: [Qwen4ExpDecoderLayer]) -> Bool {
        var bs = [Qwen35SparseMoeBlock]()
        bs.reserveCapacity(layers.count)
        for l in layers { bs.append(l.mlp) }
        return packGateUp(bs, ignoreEnv: true)
    }
}
