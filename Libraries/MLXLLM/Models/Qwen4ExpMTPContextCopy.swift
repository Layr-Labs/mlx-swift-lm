// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Context-copy drafts for Lightning MTP (prompt lookup), after omlx
// `mlx_lm_mtp/context_copy.py` (Apache-2.0), itself after TensorFold's
// `SuffixLookupProposer` (MIT). When the newest committed tokens repeat an
// earlier stretch of the request (a quoted document, an edited file, a
// table), the tokens that followed the earlier occurrence are proposed as the
// round's drafts instead of the head's chain. The target verifies every draft
// exactly as before, so committed tokens are unchanged; only how many tokens a
// round accepts changes.
//
// Matching follows omlx: a 3-gram index over the request's committed tokens,
// the longest backward match up to 64 tokens over the 32 newest occurrences of
// the tail's 3-gram, a copy only after a 12-token match, at least two copied
// tokens, and a pause of 8 proposals after 4 rounds whose first copied token
// missed.

import Foundation

final class Qwen4ExpMTPContextCopy {
    static let maximumMatch = 64
    static let enterMatch = 12
    static let minimumCopy = 2
    static let candidates = 32
    static let missesBeforeQuiet = 4
    static let quietProposals = 8

    private(set) var tokens: [Int32] = []
    /// 3-gram key → end positions (index of the 3-gram's last token), ascending.
    private var index: [UInt64: [Int32]] = [:]
    private var misses = 0
    private var quiet = 0

    var count: Int { tokens.count }

    private static func key(_ a: Int32, _ b: Int32, _ c: Int32) -> UInt64 {
        (UInt64(UInt32(bitPattern: a)) << 42) | (UInt64(UInt32(bitPattern: b)) << 21)
            | UInt64(UInt32(bitPattern: c))
    }

    /// Committed host tokens at absolute positions `start...`. Positions only
    /// grow; a repeated position with the same token is ignored, a different
    /// token at an indexed position (never expected: committed tokens are
    /// final) rebuilds the index from that position. A gap leaves the index
    /// unchanged until the missing positions arrive.
    func record<C: Collection>(_ values: C, startingAt start: Int) where C.Element == Int {
        guard start >= 0 else { return }
        var position = start
        for value in values {
            defer { position += 1 }
            guard let token = Int32(exactly: value), token >= 0 else { return }
            if position < tokens.count {
                if tokens[position] == token { continue }
                truncate(to: position)
            }
            guard position == tokens.count else { return }
            tokens.append(token)
            let end = tokens.count - 1
            if end >= 2 {
                index[Self.key(tokens[end - 2], tokens[end - 1], token), default: []]
                    .append(Int32(end))
            }
        }
    }

    private func truncate(to length: Int) {
        tokens.removeSubrange(length...)
        index.removeAll(keepingCapacity: true)
        guard tokens.count >= 3 else { return }
        for end in 2 ..< tokens.count {
            index[Self.key(tokens[end - 2], tokens[end - 1], tokens[end]), default: []]
                .append(Int32(end))
        }
    }

    /// Tokens that followed the longest earlier match of the newest tokens,
    /// at most `limit`; empty when no match reaches `enterMatch`, the copy is
    /// shorter than `minimumCopy`, or proposals are paused. Pure: the same
    /// state gives the same proposal.
    func propose(limit: Int) -> [Int] {
        guard quiet == 0, limit >= Self.minimumCopy, tokens.count > Self.enterMatch else {
            return []
        }
        let tail = tokens.count - 1
        guard let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return [] }
        var bestEnd = -1
        var bestLength = 0
        var examined = 0
        for rawEnd in ends.reversed() {
            let end = Int(rawEnd)
            if end >= tail { continue }
            examined += 1
            if examined > Self.candidates { break }
            var length = 3
            let cap = min(Self.maximumMatch, end + 1)
            while length < cap && tokens[end - length] == tokens[tail - length] {
                length += 1
            }
            if length > bestLength {
                bestEnd = end
                bestLength = length
                if length == Self.maximumMatch { break }
            }
        }
        guard bestLength >= Self.enterMatch else { return [] }
        let first = bestEnd + 1
        let last = min(tokens.count, first + limit)
        guard last - first >= Self.minimumCopy else { return [] }
        return tokens[first ..< last].map(Int.init)
    }

    /// A proposal was skipped because proposals are paused.
    func notePausedProposal() {
        if quiet > 0 { quiet -= 1 }
    }

    /// Outcome of a round that drafted a copy: `accepted` of its drafts.
    func observe(accepted: Int) {
        if accepted > 0 {
            misses = 0
            return
        }
        misses += 1
        if misses >= Self.missesBeforeQuiet {
            misses = 0
            quiet = Self.quietProposals
        }
    }

    var isPaused: Bool { quiet > 0 }
}
