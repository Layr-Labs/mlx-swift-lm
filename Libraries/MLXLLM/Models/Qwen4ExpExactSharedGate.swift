// Copyright © 2026 Eigen Labs / Darkbloom.

import MLXLMCommon

/// `DARKBLOOM_QWEN4_EXACT_SHARED_GATE`: the exact affine shared-expert gate and
/// the paths built on it: the decode MoE shared-gate folds, the expert front and
/// tail prepared at load, the MTP assistant's route-once front, B3 gate/up reuse
/// and the A3B sparse MoE prefill.
///
/// On unless exactly `0`, which is what the A3B/Ultra profile sets, so an
/// unprofiled run (Max, multi-model, the profile-off control) takes the same
/// paths as a profiled one. `0` turns every one of them off. Every reader calls
/// `enabled(environment:)`; none reads the key itself, so an unset key cannot
/// mean on to decode and off to prefill.
enum Qwen4ExpExactSharedGate {
    static let flag = "DARKBLOOM_QWEN4_EXACT_SHARED_GATE"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        environment[flag] != "0"
    }
}
