// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// Load-time bit comparisons, several probes per wait for the GPU.
///
/// Every probe still runs and every verdict is still read. Only the number of
/// waits changes.
enum Qwen4ExpCheckBatch {
    /// Probes per wait. `DARKBLOOM_QWEN4_CHECK_BATCH`: 1 to 64, default 16; `1`
    /// waits after each probe.
    static let configured = parse(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_CHECK_BATCH"])
    /// Tests only.
    @TaskLocal static var override: Int?
    static var size: Int { override ?? configured }

    static func parse(_ raw: String?) -> Int {
        guard let n = Int((raw ?? "").trimmingCharacters(in: .whitespacesAndNewlines)),
            (1 ... 64).contains(n)
        else { return 16 }
        return n
    }

    /// Whether every verdict of every probe holds. `verdicts` builds one probe's
    /// comparisons without evaluating them; nil or none fails the check. `check`
    /// throws a pending MLX error.
    static func allHold(
        _ count: Int, check: () throws -> Void, verdicts: (Int) throws -> [MLXArray]?
    ) throws -> Bool {
        let size = max(1, Self.size)
        for start in stride(from: 0, to: count, by: size) {
            var batch = [MLXArray]()
            for index in start ..< min(count, start + size) {
                guard let built = try verdicts(index), !built.isEmpty else { return false }
                batch += built
            }
            try check()
            try checkedEval(batch)
            guard batch.allSatisfy({ $0.size == 1 && $0.item(Bool.self) }) else { return false }
        }
        return true
    }
}
