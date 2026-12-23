// Copyright © 2026 Eigen Labs.

import Foundation

/// What Gemma 4's rounds need when several requests draft together, as one
/// choice (`Gemma4CBv2MTPDrafter.groupRounds`). Each part exists on its own;
/// together they let rounds of up to four requests keep the words of the same
/// requests' plain steps and pay for themselves:
/// - every row commits its own accepted drafts (`Gemma4MTPRowWidths`),
/// - the drafted positions attend in one launch (`Gemma4MTPColumnsAsRows`),
/// - windows of 8 and more rows stay with the programs of smaller ones
///   (`Gemma4CBv2MTPDrafter.wideWindowsKey`),
/// - the next drafts run behind the round (`CBv2MTPDraftsAhead`).
public struct Gemma4GroupRounds: Sendable, Equatable {
    public let draftsAhead: Bool
    public let wideWindows: Bool
    let rowWidths: Bool
    let columnsAsRows: Bool

    /// Every part on, except one whose own switch says otherwise. `lone`, the
    /// columns' value for a request that writes alone, says nothing about company.
    public init(environment: [String: String]) {
        func on(_ key: String, _ also: String? = nil) -> Bool {
            let word =
                environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
            return ["", "1", "true", "yes", "on"].contains(word) || word == also
        }
        draftsAhead = on(Gemma4CBv2MTPDrafter.draftsAheadKey)
        wideWindows = on(Gemma4CBv2MTPDrafter.wideWindowsKey)
        rowWidths = on(Gemma4MTPRowWidths.environmentKey)
        columnsAsRows = on(Gemma4MTPColumnsAsRows.environmentKey, "lone")
    }
}
