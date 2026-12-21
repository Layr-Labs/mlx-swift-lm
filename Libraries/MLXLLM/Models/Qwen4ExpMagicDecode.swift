// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Exact nibble-to-float decode for the 4-bit routed expert rows (from
// akki-rock05 c2319f01).
//
// The 4-bit qdot multiplies an activation by `(word & mask)`, an integer below
// 2^16, converted to float. For 0 <= v < 2^23 the float with bits
// `0x4B000000 | v` is exactly 2^23 + v, so subtracting 2^23 gives exactly
// `float(v)` (+0 for v = 0). Every product, sum and rounding after it is the
// original expression's.
//
// Used by the lanes front (`qmv_qdot`, also through the one-group `pair_rows`)
// and by the packed tail (`tail_qdot4`, which takes its four 16-bit words from
// the loaded `uint2`). Both kernels are compared bit for bit with their
// previous forms at load by their own checks. Kill:
// `DARKBLOOM_QWEN4_MAGIC_DECODE=0` (the headers then compile as before).

import Foundation
import MLXLMCommon

enum Qwen4ExpMagicDecode {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MAGIC_DECODE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let on = !["0", "false", "off", "no"].contains(raw ?? "")
        FileHandle.standardError.write(Data("[qwen4-magic] decode \(on ? "on" : "off")\n".utf8))
        return on
    }()

    /// Prepended to a kernel header; the switch is the macro it defines.
    static let define = """
        using namespace metal;
        #define QWEN4_MAGIC_DECODE \(enabled ? 1 : 0)
        inline float qwen4_magic_u(uint v) { return as_type<float>(0x4B000000u | v) - 8388608.0f; }

        """
}
