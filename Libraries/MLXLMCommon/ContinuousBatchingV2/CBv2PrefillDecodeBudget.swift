// Copyright © 2026 Eigen Labs.
//
// CBv2 prefill/decode budget & priority policy helpers (default OFF).
//
// Pure integer math plus one-shot environment parsing. Nothing here reads a
// clock, mutates state, or touches MLX. The scheduler only calls into these
// helpers from ON branches; when every switch is OFF the parent's planning
// path is unchanged.

import Foundation

/// Parsed form of the CBv2 prefill/decode policy switches. The resolver reads
/// the three switch keys first; cost keys are read only when the budget key
/// is on, so an OFF process performs no cost-key lookups.
public struct CBv2PrefillDecodePolicy: Sendable, Equatable {
    public let decodePriorityEnabled: Bool
    public let prefillDecodeMaxRows: Int?
    public let prefillDecodeBudget: Int?
    public let decodeFixedCost: Int?
    public let decodeRowCost: Int?
    public let prefillTokenCost: Int?

    public var anyEnabled: Bool {
        decodePriorityEnabled || prefillDecodeMaxRows != nil || prefillDecodeBudget != nil
    }

    public init(environment: [String: String]) {
        let priority = Self.decodePriorityEnabled(environment: environment)
        let maxRows = Self.prefillDecodeMaxRows(environment: environment)
        let budget = Self.prefillDecodeBudget(environment: environment)
        self.decodePriorityEnabled = priority
        self.prefillDecodeMaxRows = maxRows
        self.prefillDecodeBudget = budget
        if budget != nil {
            self.decodeFixedCost = Self.decodeFixedCost(environment: environment)
            self.decodeRowCost = Self.decodeRowCost(environment: environment)
            self.prefillTokenCost = Self.prefillTokenCost(environment: environment)
        } else {
            self.decodeFixedCost = nil
            self.decodeRowCost = nil
            self.prefillTokenCost = nil
        }
    }

    static func trimmed(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? nil : value
    }

    static func integer(_ raw: String?, in range: ClosedRange<Int>) -> Int? {
        guard let value = trimmed(raw), let parsed = Int(value), range.contains(parsed)
        else { return nil }
        return parsed
    }

    public static func decodePriorityEnabled(environment: [String: String]) -> Bool {
        guard let value = trimmed(environment["DARKBLOOM_CBV2_DECODE_PRIORITY"]) else {
            return false
        }
        return ["1", "true", "yes", "on"].contains(value.lowercased())
    }

    public static func prefillDecodeMaxRows(environment: [String: String]) -> Int? {
        integer(environment["DARKBLOOM_CBV2_PREFILL_DECODE_MAX_ROWS"], in: 1 ... 8)
    }

    public static func prefillDecodeBudget(environment: [String: String]) -> Int? {
        integer(environment["DARKBLOOM_CBV2_PREFILL_DECODE_BUDGET"], in: 1 ... 1_000_000)
    }

    public static func decodeFixedCost(environment: [String: String]) -> Int? {
        integer(environment["DARKBLOOM_CBV2_DECODE_FIXED_COST"], in: 1 ... 10_000)
    }

    public static func decodeRowCost(environment: [String: String]) -> Int? {
        integer(environment["DARKBLOOM_CBV2_DECODE_ROW_COST"], in: 1 ... 10_000)
    }

    public static func prefillTokenCost(environment: [String: String]) -> Int? {
        integer(environment["DARKBLOOM_CBV2_PREFILL_TOKEN_COST"], in: 1 ... 10_000)
    }
}

/// Deterministic work-token-bucket arithmetic for mixed prompt/decode plans.
/// `Inputs` describes one plan: live decode verification rows, cost weights,
/// the per-plan budget, and the prompt work being priced.
public enum CBv2PrefillDecodeBudget {
    public struct Inputs: Sendable, Equatable {
        public var decodeVerifyRows: Int
        public var fixedCost: Int
        public var rowCost: Int
        public var tokenCost: Int
        public var budget: Int
        public var promptTokens: Int
        public var layersPerSlice: Int
        public var layerCount: Int

        public init(
            decodeVerifyRows: Int = 0,
            fixedCost: Int = 41,
            rowCost: Int = 16,
            tokenCost: Int = 1,
            budget: Int = 0,
            promptTokens: Int = 0,
            layersPerSlice: Int = 0,
            layerCount: Int = 0
        ) {
            self.decodeVerifyRows = decodeVerifyRows
            self.fixedCost = fixedCost
            self.rowCost = rowCost
            self.tokenCost = tokenCost
            self.budget = budget
            self.promptTokens = promptTokens
            self.layersPerSlice = layersPerSlice
            self.layerCount = layerCount
        }
    }

    static func clampedAdd(_ lhs: Int, _ rhs: Int) -> Int {
        let (value, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? (rhs >= 0 ? Int.max : Int.min) : value
    }

    static func clampedMul(_ lhs: Int, _ rhs: Int) -> Int {
        let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        return overflow ? (lhs == 0 || rhs == 0 ? 0 : Int.max) : value
    }

    public static func decodeCost(_ inputs: Inputs) -> Int {
        clampedAdd(
            max(0, inputs.fixedCost),
            clampedMul(max(0, inputs.decodeVerifyRows), max(0, inputs.rowCost)))
    }

    public static func slack(_ inputs: Inputs) -> Int {
        max(0, inputs.budget - decodeCost(inputs))
    }

    public static func promptWorkCost(_ inputs: Inputs) -> Int {
        let tokens = max(0, inputs.promptTokens)
        guard tokens > 0 else { return 0 }
        let whole = clampedMul(tokens, max(0, inputs.tokenCost))
        guard inputs.layersPerSlice > 0, inputs.layerCount > 0 else { return whole }
        let scaled = clampedMul(whole, inputs.layersPerSlice)
        return max(1, scaled / inputs.layerCount)
    }

    public static func creditCap(_ inputs: Inputs, maxCellTokens: Int) -> Int {
        var cell = inputs
        cell.promptTokens = max(0, maxCellTokens)
        return clampedAdd(promptWorkCost(cell), inputs.budget)
    }

    public static func accrue(credit: Int, inputs: Inputs, maxCellTokens: Int) -> Int {
        min(creditCap(inputs, maxCellTokens: maxCellTokens), clampedAdd(max(0, credit), slack(inputs)))
    }

    public static func canAdmitPrompt(credit: Int, inputs: Inputs) -> Bool {
        credit >= promptWorkCost(inputs)
    }

    public static func consume(credit: Int, inputs: Inputs) -> Int {
        max(0, credit - promptWorkCost(inputs))
    }
}
