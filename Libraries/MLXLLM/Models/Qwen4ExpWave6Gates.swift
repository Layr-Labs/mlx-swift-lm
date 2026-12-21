// Copyright © 2026 Eigen Labs / Darkbloom.
// Canonical default-OFF gates for the wave-6 upstream 07e90d23 port.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpWave6Gates {
    static func optIn(
        _ key: String, _ env: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard let raw = env[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "on", "yes", "force", "auto", "race"].contains(raw)
    }

    static let prefoldHeadSkip = optIn("DARKBLOOM_QWEN4_WAVE6_PREFOLD_HEAD_SKIP")
    static let pair8SDPA = optIn("DARKBLOOM_QWEN4_QSA_PAIR8_SDPA")
    static let pairQSA8x3x2 = optIn("DARKBLOOM_QWEN4_PAIR_QSA_8X3X2")
    static let kernelPins = optIn("DARKBLOOM_QWEN4_WAVE6_KERNEL_PINS")
    // Wave 7 stage-2 upstream post-main gates (all default OFF).
    static let mtpFullSeqSDPA = optIn("DARKBLOOM_QWEN4_MTP_FULLSEQ_SDPA")
    static let planeNaxL2Opt = optIn("DARKBLOOM_QWEN4_PLANE_NAX_L2OPT")
    static let planeRescueTC8NoSpill = optIn("DARKBLOOM_QWEN4_PLANE_RESCUE_TC8_NOSPILL")
    static let planeHeadRow24Fast = optIn("DARKBLOOM_QWEN4_PLANE_HEAD_ROW24_FAST")
    static let qsaPair8Pipe = optIn("DARKBLOOM_QWEN4_QSA_PAIR8_PIPE")
    static let qsaQKPreworkRace = optIn("DARKBLOOM_QWEN4_QSA_QK_PREWORK_RACE")
    static let qsaIndexInPlace = optIn("DARKBLOOM_QWEN4_QSA_INDEX_INPLACE")
    static let routerBF12 = optIn("DARKBLOOM_QWEN4_ROUTER_BF12")
    static let hcNormProjPair8 = optIn("DARKBLOOM_QWEN4_HC_NORM_PROJ_PAIR8")
    static let hcUpmixSumsPair8 = optIn("DARKBLOOM_QWEN4_HC_UPMIX_SUMS_PAIR8")
    static let mtpReuseTargetMixed = optIn("DARKBLOOM_QWEN4_MTP_REUSE_TARGET_MIXED")
    static let draftListQMVOopt = optIn("DARKBLOOM_QWEN4_DRAFT_LIST_QMV_OPT")
    static let draftMoeRescoreK16 = optIn("DARKBLOOM_QWEN4_DRAFT_MOE_RESCORE_K16")
    static let rescoreConfFlipP4 = optIn("DARKBLOOM_QWEN4_RESCORE_CONF_FLIPP4")
    static let mtpWidthGateHi07 = optIn("DARKBLOOM_QWEN4_MTP_WIDTH_GATE_HI_0P7")
    static let verifyFold8Compact = optIn("DARKBLOOM_QWEN4_VERIFY_FOLD8_COMPACT")
    static let verifyTile8W4Vec = optIn("DARKBLOOM_QWEN4_VERIFY_TILE8_W4_VEC")
    static let pairQ8Strip = optIn("DARKBLOOM_QWEN4_PAIR_Q8_STRIP")
    static let verifyTile8StripVec = optIn("DARKBLOOM_QWEN4_VERIFY_TILE8_STRIP_VEC")
}
