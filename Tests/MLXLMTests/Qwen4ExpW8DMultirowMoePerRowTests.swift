import Foundation
import Testing

@testable import MLXLLM

/// W8D multirow cohort-verify MoE per-row decomposition
/// (`DARKBLOOM_QWEN4_MULTIROW_MOE_PER_ROW`): off unless explicitly enabled
/// with an on word; applies only to flattened verify windows of 2 ... 8 rows
/// and width 2 ... 6 with no `tailRows`.
struct Qwen4ExpW8DMultirowMoePerRowTests {
    typealias M = Qwen4ExpMultirow
    static let key = "DARKBLOOM_QWEN4_MULTIROW_MOE_PER_ROW"

    @Test func defaultAndUnknownValuesAreOff() {
        #expect(M.moePerRowKey == Self.key)
        for env in [[:], [Self.key: ""], [Self.key: "0"], [Self.key: "false"], [Self.key: "no"], [Self.key: "off"],
            [Self.key: "2"], [Self.key: "on1"], [Self.key: "please"]] {
            #expect(M.moePerRowWanted(environment: env) == false)
        }
    }

    @Test func onWordsEnable() {
        for raw in ["1", "true", "TRUE", "yes", "on", " 1 ", "\ttrue\n"] {
            #expect(M.moePerRowWanted(environment: [Self.key: raw]) == true)
        }
    }

    @Test func eligibleOnlyForVerifyWindowsWithinBounds() {
        for rows in 2 ... M.maximumRows {
            for width in 2 ... M.moePerRowMaxWindow {
                #expect(M.moePerRowEligible(rows: rows, width: width))
            }
        }
        #expect(M.moePerRowEligible(rows: 2, width: 2, tailRows: 1) == false)
        #expect(M.moePerRowEligible(rows: 1, width: 2) == false)
        #expect(M.moePerRowEligible(rows: 9, width: 2) == false)
        #expect(M.moePerRowEligible(rows: 3, width: 1) == false)
        #expect(M.moePerRowEligible(rows: 3, width: 7) == false)
        #expect(M.moePerRowEligible(rows: 3, width: 0) == false)
        #expect(M.moePerRowEligible(rows: 0, width: 2) == false)
    }
}
