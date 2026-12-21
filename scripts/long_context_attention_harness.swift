// CPU oracle: independent scalar causal attention vs streaming groups of full query blocks.
// Build with LongContextAttentionCore.swift. The SDK tests separately run the actual MLX path.
import Foundation

@main
struct LongContextAttentionHarness {
    static func main() {
        let key = CBv2LongContextAttentionArchitecture.environmentKey
        for model in ["gpt_oss", "qwen4_moe", "gemma4"] {
            for value in ["1", "0", "invalid"] {
                let plan = CBv2LongContextAttentionArchitecture.resolve(
                    modelType: model, chipFamily: "applegpu_g17d", environment: [key: value])
                precondition((plan != nil) == (model == "gpt_oss" && value == "1"))
            }
        }
        for length in [1029, 4096, 50_000, 131_072, 300_000] {
            let n = 385
            let start = length - n
            // Equal logits, and a single salient value well outside the former recent window.
            var values = [Double](repeating: 0, count: length)
            values[4] = Double(length)
            let prefix = values.reduce(into: [Double]()) { sums, value in
                sums.append((sums.last ?? 0) + value)
            }
            var groups = 0
            var result = [Double]()
            for offset in stride(from: 0, to: n, by: 128) {
                let end = min(offset + 128, n)
                for q in (start + offset) ..< (start + end) {
                    result.append(prefix[q] / Double(q + 1))
                }
                if CBv2LongContextAttentionPlan.shouldSubmit(
                    completed: offset / 128 + 1, remainingQueries: n - end)
                { groups += 1 }
            }
            let expected = (start ..< length).map { Double(length) / Double($0 + 1) }
            precondition(result == expected && groups == 1 && result.last == 1)
            print("PASS length=\(length) full_keys=\(length) early_groups=\(groups) queries=\(n) last=1")
        }
    }
}
