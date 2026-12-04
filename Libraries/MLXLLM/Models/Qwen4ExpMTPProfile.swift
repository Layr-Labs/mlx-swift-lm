// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Lightning MTP draft-step diagnostic. Off unless
// `DARKBLOOM_QWEN4_MTP_DRAFT_PROFILE=1`: every
// `DARKBLOOM_QWEN4_MTP_DRAFT_PROFILE_INTERVAL` (default 16) rounds, after
// `DARKBLOOM_QWEN4_MTP_DRAFT_PROFILE_WARMUP` (default 8), each draft step of
// that round drains the GPU first, then times its own construction (thread
// CPU) and its synchronized evaluation (encode + GPU). The sampled round is a
// diagnostic, not a throughput measurement; drafts and tokens are unchanged.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpMTPDraftProfile {
    /// `1`: per-step build/eval timing. `stages`: also a synchronized
    /// per-stage sample of each timed step (`[qwen4-decode-profile] mtp-draft`).
    static let enabled: Bool = ["1", "stages"].contains(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_DRAFT_PROFILE"] ?? "")
    static let stages: Bool =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_DRAFT_PROFILE"] == "stages"
    private static let warmup = Qwen4ExpDecodeProfile.profileInt(
        "DARKBLOOM_QWEN4_MTP_DRAFT_PROFILE_WARMUP", default: 8, minimum: 0)
    private static let interval = Qwen4ExpDecodeProfile.profileInt(
        "DARKBLOOM_QWEN4_MTP_DRAFT_PROFILE_INTERVAL", default: 16, minimum: 1)

    private static let lock = NSLock()
    nonisolated(unsafe) private static var rounds = 0
    nonisolated(unsafe) private static var sampling = false
    nonisolated(unsafe) private static var steps: [String] = []

    /// Called at a round's first draft step; decides whether the round is sampled.
    static func beginRound() {
        guard enabled else { return }
        lock.lock()
        defer { lock.unlock() }
        if sampling, !steps.isEmpty { flushLocked() }
        rounds += 1
        sampling = Qwen4ExpDecodeProfile.shouldSample(
            callIndex: rounds, warmup: warmup, interval: interval)
        steps.removeAll(keepingCapacity: true)
    }

    static var isSampling: Bool {
        guard enabled else { return false }
        lock.lock()
        defer { lock.unlock() }
        return sampling
    }

    /// Times one draft step: drain, build, then a synchronized evaluation.
    static func time<T>(
        step: Int, feedTokens: Int, _ build: () -> T, targets: (T) -> [MLXArray]
    ) -> T {
        guard isSampling else { return build() }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        Stream().synchronize()
        let start = Qwen4ExpDecodeProfile.now()
        let cpuStart = Qwen4ExpDecodeProfile.cpuNow()
        let sample =
            stages
            ? Qwen4ExpDecodeProfile.beginDraft(width: feedTokens, contextTokens: 0) : nil
        let result = build()
        let built = Qwen4ExpDecodeProfile.now()
        let cpu = Qwen4ExpDecodeProfile.cpuNow() &- cpuStart
        if let sample, let first = targets(result).first {
            // Synchronizes and logs the per-stage line, then the step below.
            Qwen4ExpDecodeProfile.endFine(sample, logits: first, totalStart: start)
        }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(targets(result))
        Stream().synchronize()
        let done = Qwen4ExpDecodeProfile.now()
        let line = String(
            format: "s%d(feed=%d build=%.3f cpu=%.3f eval=%.3f)", step, feedTokens,
            Double(built &- start) / 1e6, Double(cpu) / 1e6, Double(done &- built) / 1e6)
        lock.lock()
        steps.append(line)
        lock.unlock()
        return result
    }

    private static func flushLocked() {
        let line = "[qwen4-mtp-draft] round=\(rounds) " + steps.joined(separator: " ")
        FileHandle.standardError.write((line + "\n").data(using: .utf8)!)
        steps.removeAll(keepingCapacity: true)
    }
}
