// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Switches for the extensions of the exact nibble-to-float form
// (`Qwen4ExpMagicDecode`, from akki-rock05 c2319f01) and for the three-row
// shared-sum eight-row projections. One switch each, read once, logged once.
//
// The form: for 0 <= v < 2^23 the float with bits `0x4B000000 | v` is exactly
// 2^23 + v, so subtracting 2^23 gives exactly `float(v)` (+0 for v = 0). Every
// operand it replaces here is below 2^16 (masked 4-bit words) or below 16
// (nibbles), so the float is the integer-to-float conversion's, and every
// product, sum and rounding after it is the original expression's.
//
//   DARKBLOOM_QWEN4_MAGIC_DRAFT_LIST   (on)  the drafter's Q4 list head
//   DARKBLOOM_QWEN4_MAGIC_PROMPT_EXPERT (off) the 4-bit prompt expert kernels
//   DARKBLOOM_QWEN4_MTP_PAIR_SUMS_ROWS  (2)   `3`: three output rows a SIMD group in
//                                             the shared-sum eight-row launches

import Foundation
import MLXLMCommon

enum Qwen4ExpMagicDecodeExt {
    private static func raw(_ name: String) -> String? {
        Qwen4ExpEnvironment.snapshot[name]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
    }

    private static func switchValue(_ name: String, label: String, defaultOn: Bool) -> Bool {
        let value = raw(name)
        let on =
            defaultOn
            ? !["0", "false", "off", "no"].contains(value ?? "")
            : ["1", "true", "on", "yes"].contains(value ?? "")
        FileHandle.standardError.write(Data("[qwen4-magic-ext] \(label) \(on ? "on" : "off")\n".utf8))
        return on
    }

    static let draftList: Bool = switchValue(
        "DARKBLOOM_QWEN4_MAGIC_DRAFT_LIST", label: "draft list", defaultOn: true)

    static let promptExpert: Bool = switchValue(
        "DARKBLOOM_QWEN4_MAGIC_PROMPT_EXPERT", label: "prompt expert", defaultOn: false)

    /// Output rows a SIMD group in the shared-sum eight-row projections: 2 (the
    /// record's) or 3.
    static let pairSumsRows: Int = {
        let rows = raw("DARKBLOOM_QWEN4_MTP_PAIR_SUMS_ROWS") == "3" ? 3 : 2
        FileHandle.standardError.write(Data("[qwen4-magic-ext] pair sums rows \(rows)\n".utf8))
        return rows
    }()

    /// The function, for a kernel header.
    static let function = """
        inline float qwen4_magic_u(uint v) { return as_type<float>(0x4B000000u | v) - 8388608.0f; }

        """

    /// `text` with each `(ws[i] & 0x000f)`-style masked 4-bit word replaced by
    /// its exact float, where `on`; otherwise `text`.
    static func draftListText(_ text: String, on: Bool) -> String {
        guard on else { return text }
        var out = text
        for mask in ["0x000f", "0x00f0", "0x0f00", "0xf000"] {
            out = out.replacingOccurrences(
                of: "(ws[i] & \(mask))", with: "qwen4_magic_u(uint(ws[i]) & \(mask)u)")
        }
        return out
    }
}
