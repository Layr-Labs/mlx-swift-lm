import Foundation

/// Optional Qwen4 fair-share planning inputs. Units are estimates used for admission.
/// A nil policy preserves release scheduling. Changing the assumed depth never changes MTP.
public struct CBv2FairShareDecodePolicy: Sendable, Equatable {
    public let minDecodeTokens: Int
    public let targetRoundUs: Int?
    public let decodeFixedUs: Int
    public let decodeRowUs: Int
    public let assumedDraftDepth: Int
    public let contextNsPerRowToken: Int
    public let prefillTokenUs: Int
    public let sliceOverheadUs: Int
    public let maxStallRounds: Int
    public let shortWorkGraceUs: Int

    init(
        minDecodeTokens: Int = 1,
        targetRoundUs: Int? = nil,
        decodeFixedUs: Int = 3900,
        decodeRowUs: Int = 1530,
        assumedDraftDepth: Int = 1,
        contextNsPerRowToken: Int = 3,
        prefillTokenUs: Int = 103,
        sliceOverheadUs: Int = 0,
        maxStallRounds: Int = 64,
        shortWorkGraceUs: Int = 1000
    ) {
        self.minDecodeTokens = max(1, min(8, minDecodeTokens))
        self.targetRoundUs = targetRoundUs
        self.decodeFixedUs = max(0, decodeFixedUs)
        self.decodeRowUs = max(0, decodeRowUs)
        self.assumedDraftDepth = max(0, min(8, assumedDraftDepth))
        self.contextNsPerRowToken = max(0, min(1000, contextNsPerRowToken))
        self.prefillTokenUs = max(1, min(100_000, prefillTokenUs))
        self.sliceOverheadUs = max(0, min(100_000, sliceOverheadUs))
        self.maxStallRounds = max(1, min(1_000_000, maxStallRounds))
        self.shortWorkGraceUs = max(0, min(100_000, shortWorkGraceUs))
    }

    // MARK: Environment keys

    public static let switchKey = "DARKBLOOM_CBV2_FAIR_SHARE_DECODE"
    public static let minTokensKey = "DARKBLOOM_CBV2_FAIR_SHARE_MIN_TOKENS"
    public static let targetRoundUsKey = "DARKBLOOM_CBV2_FAIR_SHARE_TARGET_ROUND_US"
    public static let decodeFixedUsKey = "DARKBLOOM_CBV2_FAIR_SHARE_DECODE_FIXED_US"
    public static let decodeRowUsKey = "DARKBLOOM_CBV2_FAIR_SHARE_DECODE_ROW_US"
    public static let assumedDepthKey = "DARKBLOOM_CBV2_FAIR_SHARE_DRAFT_DEPTH"
    public static let contextNsKey = "DARKBLOOM_CBV2_FAIR_SHARE_CONTEXT_NS"
    public static let prefillTokenUsKey = "DARKBLOOM_CBV2_FAIR_SHARE_PREFILL_TOKEN_US"
    public static let sliceOverheadUsKey = "DARKBLOOM_CBV2_FAIR_SHARE_SLICE_OVERHEAD_US"
    public static let maxStallRoundsKey = "DARKBLOOM_CBV2_FAIR_SHARE_MAX_STALL_ROUNDS"
    public static let shortGraceUsKey = "DARKBLOOM_CBV2_FAIR_SHARE_SHORT_GRACE_US"

    public static let allKeys: [String] = [
        switchKey, minTokensKey, targetRoundUsKey, decodeFixedUsKey, decodeRowUsKey,
        assumedDepthKey, contextNsKey, prefillTokenUsKey, sliceOverheadUsKey,
        maxStallRoundsKey, shortGraceUsKey,
    ]

    /// Resolve the policy from an environment. The switch must be a trimmed,
    /// case-insensitive `1`, `true`, `yes` or `on`; any other value (or unset)
    /// returns nil and no other key is read. Individual numeric keys fall back
    /// to their documented defaults when unset, malformed or out of range.
    public static func resolve(environment: [String: String]) -> CBv2FairShareDecodePolicy? {
        guard let raw = environment[switchKey] else { return nil }
        let word = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard ["1", "true", "yes", "on"].contains(word) else { return nil }
        func int(_ key: String, _ range: ClosedRange<Int>, _ fallback: Int) -> Int {
            guard let value = trimmedInt(environment[key]), range.contains(value) else {
                return fallback
            }
            return value
        }
        let target = trimmedInt(environment[targetRoundUsKey])
        let targetRound: Int?
        if let target, (1_000 ... 1_000_000).contains(target) {
            targetRound = target
        } else {
            targetRound = nil
        }
        return CBv2FairShareDecodePolicy(
            minDecodeTokens: int(minTokensKey, 1 ... 8, 1),
            targetRoundUs: targetRound,
            decodeFixedUs: int(decodeFixedUsKey, 0 ... 1_000_000, 3900),
            decodeRowUs: int(decodeRowUsKey, 0 ... 1_000_000, 1530),
            assumedDraftDepth: int(assumedDepthKey, 0 ... 8, 1),
            contextNsPerRowToken: int(contextNsKey, 0 ... 1000, 3),
            prefillTokenUs: int(prefillTokenUsKey, 1 ... 100_000, 103),
            sliceOverheadUs: int(sliceOverheadUsKey, 0 ... 100_000, 0),
            maxStallRounds: int(maxStallRoundsKey, 1 ... 1_000_000, 64),
            shortWorkGraceUs: int(shortGraceUsKey, 0 ... 100_000, 1000))
    }

    static func trimmedInt(_ raw: String?) -> Int? {
        guard
            let text = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
            !text.isEmpty
        else { return nil }
        return Int(text)
    }

    // MARK: Deterministic cost model

    /// Verify token rows per plan for `decodeRowCount` streams.
    func verifyRows(decodeRowCount: Int) -> Int {
        max(0, decodeRowCount) * (1 + assumedDraftDepth)
    }

    /// Estimated cost in microseconds of one shared decode round.
    func decodeCostUs(decodeRowCount: Int, maxContextTokens: Int) -> Int {
        let rows = verifyRows(decodeRowCount: decodeRowCount)
        let fixed = decodeFixedUs
        let perRow = decodeRowUs * rows
        let growth = (contextNsPerRowToken * rows * max(0, maxContextTokens)) / 1000
        return fixed + perRow + growth
    }

    /// Estimated microsecond cost of one piece of prompt work: a whole grid
    /// cell, or one layer slice of that cell when layer-sliced prefill runs it
    /// over several steps.
    func workCostUs(
        cellTokens: Int, sliced: Bool, layersPerSlice: Int, modelLayerCount: Int
    ) -> Int {
        let tokens = max(0, min(cellTokens, 1_000_000))
        guard sliced, layersPerSlice > 0, modelLayerCount > layersPerSlice else {
            return tokens * prefillTokenUs
        }
        let scaled = (tokens * prefillTokenUs * layersPerSlice) / modelLayerCount
        return max(1, scaled) + sliceOverheadUs
    }

    /// Keep the W37 credit ceiling tied to 2048 tokens even on a 4096 grid.
    func creditCapUs(targetRoundUs: Int) -> Int {
        2048 * prefillTokenUs + targetRoundUs + shortWorkGraceUs + 1
    }
}
