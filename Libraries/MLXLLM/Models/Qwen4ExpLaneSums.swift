// Copyright © 2026 Eigen Labs.

import Foundation
import MLXLMCommon

/// Several SIMD-group sums finished together, each lane keeping one.
///
/// A SIMD group that ends with four (or eight, sixteen) per-lane partials ran
/// one `simd_sum` per partial: five exchange-and-add steps each, every lane
/// receiving every sum. `simd_sum` on this GPU adds in the order of a
/// butterfly over lane strides 1, 2, 4, 8 and 16. Here the first steps of
/// those butterflies are shared: at stride 1 a lane keeps the partials whose
/// index matches its lane bit 0 and receives its partner's half of them, at
/// stride 2 the same with bit 1, and so on; the remaining strides add whole
/// values. Every sum is still the same butterfly over the same 32 values, so
/// lane `l` ends with the bits of `simd_sum(v[l % N])`. Four sums take six
/// exchanges instead of twenty; where every lane needs all four sums, three
/// more exchanges hand them round.
///
/// Each kernel that uses it is compared bit for bit with its previous form
/// at load (its own check); a mismatch keeps the previous kernel.
///
/// One switch per use, since the whole model decides each (a faster kernel
/// alone was a slower decode elsewhere): `DARKBLOOM_QWEN4_LANE_SUMS` is `0`
/// (none), `1` (all) or a comma list of `gdn` (packed GDN window), `upmix`
/// (stream-gate up-mix), `quad` (reads-first quad up-mix), `head` (packed
/// head tile), `v8s` (8-bit verify, shuffle), `v8` (8-bit verify, packed
/// load), `tail` (parallel expert tail down), `front` (expert front lanes),
/// and `fold8` (multi-bank 8-bit QSA/PLE verify fold). Unset: `defaultUses`.
/// Read once: every use is a kernel text.
enum Qwen4ExpLaneSums {
    static let allUses: Set<String> = [
        "gdn", "upmix", "quad", "head", "v8s", "v8", "tail", "front", "fold8",
    ]
    static let defaultUses: Set<String> = allUses
    static let uses: Set<String> = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LANE_SUMS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty
        else { return defaultUses }
        if ["0", "false", "no", "off", "none"].contains(raw) { return [] }
        if ["1", "true", "yes", "on", "all"].contains(raw) { return allUses }
        return Set(raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) })
            .intersection(allUses)
    }()
    static func on(_ use: String) -> Bool { uses.contains(use) }

    /// One line on stderr per launch family that takes the lane sums.
    static func report(_ name: String, applied: Bool) {
        FileHandle.standardError.write(
            Data("[qwen4-lane-sums] \(name): \(applied ? "on" : "pattern not found, kept")\n".utf8))
    }

    /// Every match of `pattern` replaced by the literal `template` where
    /// there are exactly `count` matches; nil otherwise.
    static func replacingMatches(
        _ text: String, _ pattern: String, _ template: String, count: Int
    ) -> String? {
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
        let range = NSRange(text.startIndex..., in: text)
        guard regex.numberOfMatches(in: text, range: range) == count else { return nil }
        return regex.stringByReplacingMatches(
            in: text, range: range,
            withTemplate: NSRegularExpression.escapedTemplate(for: template))
    }

    static let header = """

        // Lane l ends with simd_sum(v[l % N]): the butterfly over lane strides
        // 1, 2, 4, 8, 16, whose first log2(N) steps each keep half the values.
        template <int M, int STRIDE>
        struct Qwen4LaneHalve {
          static inline float run(const thread float* v, uint lane) {
            const bool upper = (lane & uint(STRIDE)) != 0u;
            float next[M / 2];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < M / 2; ++i) {
              const float keep = upper ? v[2 * i + 1] : v[2 * i];
              const float send = upper ? v[2 * i] : v[2 * i + 1];
              next[i] = keep + simd_shuffle_xor(send, ushort(STRIDE));
            }
            return Qwen4LaneHalve<M / 2, 2 * STRIDE>::run(next, lane);
          }
        };
        template <int STRIDE>
        struct Qwen4LaneHalve<1, STRIDE> {
          static inline float run(const thread float* v, uint) {
            float x = v[0];
            _Pragma("clang loop unroll(full)")
            for (int s = STRIDE; s < 32; s *= 2) x = x + simd_shuffle_xor(x, ushort(s));
            return x;
          }
        };
        template <int N>
        inline float qwen4_lane_sum(const thread float* v, uint lane) {
          static_assert(N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32,
                        "lane sums: N a power of two <= 32");
          return Qwen4LaneHalve<N, 1>::run(v, lane);
        }

        // simd_sum(v[r]) for r < 4 in every lane (the same bits), in place.
        inline void qwen4_all_sum4(thread float* v, uint lane) {
          const bool b0 = (lane & 1u) != 0u;
          const bool b1 = (lane & 2u) != 0u;
          const float x = qwen4_lane_sum<4>(v, lane);
          const float y1 = simd_shuffle_xor(x, ushort(1));
          const float y2 = simd_shuffle_xor(x, ushort(2));
          const float y3 = simd_shuffle_xor(y1, ushort(2));
          const float p = b0 ? y1 : x;
          const float q = b0 ? x : y1;
          const float r = b0 ? y3 : y2;
          const float u = b0 ? y2 : y3;
          v[0] = b1 ? r : p;
          v[1] = b1 ? u : q;
          v[2] = b1 ? p : r;
          v[3] = b1 ? q : u;
        }

        """
}
