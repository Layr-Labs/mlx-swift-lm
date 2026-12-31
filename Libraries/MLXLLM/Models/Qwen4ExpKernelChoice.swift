// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// Compare two already warmed and bit-checked implementations at model load.
/// Both use the same synthetic inputs and real weights. A close result keeps
/// the original layout. No request state or model outputs survive a trial.
/// `Qwen4ExpKernelTable` answers first; a GPU with its own table times nothing.
enum Qwen4ExpKernelChoice {
    /// Balanced pairs a trial runs (default 6). `DARKBLOOM_QWEN4_KERNEL_CHOICE_TRIALS`
    /// raises it to calibrate `Qwen4ExpKernelTable`.
    private static let trials: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_KERNEL_CHOICE_TRIALS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return max(6, min(raw.flatMap { Int($0) } ?? 6, 400))
    }()

    static func preferAlternative(
        _ label: String, outputs: Int, timeGraphConstruction: Bool = true,
        trials customTrials: Int? = nil, cutoff: Double = 0.98,
        run: (Bool, Int) throws -> [MLXArray]
    ) throws -> Bool {
        if let settled = Qwen4ExpKernelTable.settled(label) { return settled }
        let pairCount = customTrials.map { max(trials, min($0, 400)) } ?? trials
        func sample(_ alternative: Bool) throws -> Double? {
            var results = [MLXArray]()
            results.reserveCapacity(3 * outputs)
            // Compiled serving replays a cached graph. For those paths, build
            // fresh lazy graphs first so per-call Swift setup cannot decide a win.
            let beforeBuild = timeGraphConstruction ? Qwen4ExpKernelTrialClock.now() : nil
            for i in 0 ..< 3 {
                let arrays = try run(alternative, i)
                guard arrays.count == outputs else { return nil }
                results.append(contentsOf: arrays)
            }
            let start = beforeBuild ?? Qwen4ExpKernelTrialClock.now()
            try checkedEval(results)
            let elapsed = Qwen4ExpKernelTrialClock.now() - start
            return elapsed == 0 ? nil : Double(elapsed)
        }

        // Balance ordering and require a margin in at least half of pairs.
        var ratios = [Double]()
        for trial in 0 ..< pairCount {
            let alternativeFirst = trial % 2 == 1
            guard let first = try sample(alternativeFirst),
                let second = try sample(!alternativeFirst)
            else { return false }
            ratios.append(alternativeFirst ? first / second : second / first)
        }
        let ratio = ratios.sorted()[pairCount / 2]
        let chosen = ratio < cutoff
        let message =
            "[qwen4-kernel-choice] \(label) upper median relative time "
            + String(format: "%.4f", ratio) + (chosen ? " selected\n" : " kept original\n")
        FileHandle.standardError.write(Data(message.utf8))
        return chosen
    }
}

/// The outcome of a cold race, or the table's answer in its place.
struct Qwen4ExpColdRace {
    let won: Bool
    /// New time / original time; nil when the table settled it.
    var ratio: Double?
    var text: String { ratio.map { String(format: "%.4f", $0) } ?? "table" }
}
