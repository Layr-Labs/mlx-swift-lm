import Foundation
import MLXLMCommon

/// Shorter machine code for three launches of a sparse attention layer in a
/// decode step: the scores from the pages, the joint index and the index scores.
///
/// A GPU core keeps only a few KB of code. The launches of one layer take turns
/// with far more than that, so each loads its own again, for about 0.5 us per KB.
/// In these three the unrolled loops cost more to load than they save. Only the
/// unroll orders change, never the arithmetic.
///
/// Off unless `DARKBLOOM_QWEN4_SHORT_ATTENTION_CODE=1`.
enum Qwen4ExpShortCode {
    static let environmentKey = "DARKBLOOM_QWEN4_SHORT_ATTENTION_CODE"
    static let requested = Qwen4ExpEnvironment.processSnapshot[environmentKey] == "1"
    /// Ends the name of a kernel built this way, so logs and lists show it.
    static let suffix = requested ? "_short" : ""

    /// A matrix header that leaves unrolling to the compiler.
    static func header(_ text: String, short: Bool = requested) -> String {
        let order = "#define STEEL_PRAGMA_UNROLL _Pragma(\"clang loop unroll(full)\")"
        precondition(
            text.components(separatedBy: order).count == 2,
            "Qwen4 short code: the matrix header's unroll order moved")
        return short
            ? text.replacingOccurrences(of: order, with: "#define STEEL_PRAGMA_UNROLL") : text
    }

    /// A source whose `loops` loops stay loops, except those in `unrolled`.
    static func rolled(
        _ source: String, loops: Int, unrolled: Set<Int>, short: Bool = requested
    ) -> String {
        let parts = source.components(separatedBy: "for (")
        precondition(parts.count == loops + 1, "Qwen4 short code: the source's loops moved")
        guard short else { return source }
        return parts.enumerated().dropFirst().reduce(parts[0]) { text, part in
            text
                + (unrolled.contains(part.offset - 1)
                    ? "" : "_Pragma(\"clang loop unroll(disable)\") ")
                + "for (" + part.element
        }
    }
}
