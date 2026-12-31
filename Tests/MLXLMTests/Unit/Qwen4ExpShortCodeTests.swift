import Foundation
import Testing

@testable import MLXLLM

extension UnitTests {
    /// `DARKBLOOM_QWEN4_SHORT_ATTENTION_CODE` changes unroll orders and nothing else.
    @Suite struct Qwen4ExpShortCodeTests {
        @Test func headersLoseOnlyTheirUnrollOrder() {
            let order = " _Pragma(\"clang loop unroll(full)\")"
            for header in [qwen4SparseGQASteelHeader, qwen4IndexerScoreHeader] {
                #expect(Qwen4ExpShortCode.header(header, short: false) == header)
                let short = Qwen4ExpShortCode.header(header, short: true)
                #expect(short.count == header.count - order.count)
                #expect(short == header.replacingOccurrences(of: order, with: ""))
            }
        }

        @Test func sourcesKeepEveryLoop() {
            let source = "for (a) { for (b) {} }\nfor (c) {}"
            let order = "_Pragma(\"clang loop unroll(disable)\") "
            #expect(
                Qwen4ExpShortCode.rolled(source, loops: 3, unrolled: [1], short: false) == source)
            let short = Qwen4ExpShortCode.rolled(source, loops: 3, unrolled: [1], short: true)
            #expect(short == "\(order)for (a) { for (b) {} }\n\(order)for (c) {}")
            #expect(short.replacingOccurrences(of: order, with: "") == source)
        }

        @Test func namesShowTheSwitch() {
            #expect(Qwen4ExpShortCode.suffix == (Qwen4ExpShortCode.requested ? "_short" : ""))
        }
    }
}
