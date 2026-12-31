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
//
// A second, separate source (`proposeRound`) covers the ramp into a repeat:
// while the newest tokens start re-reading an earlier stretch, the backward
// match grows 3, 4, ... 11 tokens before the 12-token rule fires, and those
// rounds draft from the head even though the copy is already right. With
// `shortEnterMatch` (env `DARKBLOOM_QWEN4_MTP_COPY_SHORT_MATCH`, 0 = off) a
// round with no 12-token proposal copies after a shorter match, with its
// own, stricter pause (`shortMissesBeforeQuiet` first-token misses pause it
// for `shortQuietRounds` rounds) so text whose short matches do not continue
// falls back to the head. `propose` keeps the 12-token rule unchanged.
//
// A third source (`realignedProposal`) covers the rounds after a break: a
// substitution, insertion or deletion in a copied stretch leaves the source
// continuing a few positions on, but the backward match restarts at the edit
// and needs 3 to 12 new tokens before any rule above fires. After such a break
// the head's first draft chooses where the source resumes. See
// `DARKBLOOM_QWEN4_MTP_COPY_REALIGN` (on by default; `=0` turns it off).

import Foundation

final class Qwen4ExpMTPContextCopy {
    static let maximumMatch = 64
    static let enterMatch = 12
    static let minimumCopy = 2
    static let candidates = 32
    static let missesBeforeQuiet = 4
    static let quietProposals = 8

    private(set) var tokens: [Int32] = []
    /// Absolute position of `tokens[0]`. A request with pictures is first
    /// observed at its answer; with `startsAtAnswer` the index begins there.
    private var base = 0
    let startsAtAnswer: Bool

    init(startsAtAnswer: Bool = false) { self.startsAtAnswer = startsAtAnswer }

    /// The index misses the prompt: it only serves `proposeStep`.
    var answerOnly: Bool { base > 0 }
    /// 3-gram key → end positions (index of the 3-gram's last token), ascending.
    private var index: [UInt64: [Int32]] = [:]
    private var misses = 0
    private var quiet = 0
    private var shortMisses = 0
    private var shortQuiet = 0

    static let shortMissesBeforeQuiet = 2
    static let shortQuietRounds = 16
    /// `DARKBLOOM_QWEN4_MTP_COPY_SHORT_MATCH`: the shorter backward match
    /// (3 ..< `enterMatch`) after which a round with no 12-token proposal
    /// copies; `0/off` disables the second source. Read once.
    static let shortEnterMatch: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_SHORT_MATCH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let raw else { return defaultShortEnterMatch }
        if ["0", "off", "false", "no"].contains(raw) { return 0 }
        guard let value = Int(raw), value >= 3, value < enterMatch else {
            return defaultShortEnterMatch
        }
        return value
    }()
    static let defaultShortEnterMatch = 6

    /// Short copies gated on the head (`proposeRound(limit:head:)`). Read per
    /// round, so a lab build may change them between requests.
    /// A short-match copy (`shortEnterMatch` ..< `enterMatch` tokens) only
    /// when the head's first draft equals the copy's first token (unknown
    /// head: as before). `DARKBLOOM_QWEN4_MTP_COPY_SHORT_AGREE=0` disables.
    nonisolated(unsafe) static var shortNeedsAgreement = !off(
        "DARKBLOOM_QWEN4_MTP_COPY_SHORT_AGREE")
    /// `DARKBLOOM_QWEN4_MTP_COPY_TINY_MATCH=3..5` (default 3, 0 = off): also copy after a
    /// match this long and shorter than `shortEnterMatch`, when the head's first
    /// draft equals the copy's first token and its probability is at least
    /// `tinyConfidence` (`DARKBLOOM_QWEN4_MTP_COPY_TINY_CONFIDENCE`, default
    /// 0.5). Such a round never pauses a source (`observe` is not called).
    nonisolated(unsafe) static var tinyEnterMatch: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_TINY_MATCH"]
        guard let raw else { return 3 }
        guard let value = Int(raw.trimmingCharacters(in: .whitespaces)), value >= 3 else {
            return 0
        }
        return value
    }()
    nonisolated(unsafe) static var tinyConfidence: Float = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_TINY_CONFIDENCE"]
        return raw.flatMap { Float($0.trimmingCharacters(in: .whitespaces)) } ?? 0.5
    }()
    private static func off(_ name: String) -> Bool {
        let raw = ProcessInfo.processInfo.environment[name]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["0", "off", "false", "no"].contains(raw ?? "")
    }
    /// Realigned copy after a break (`realignedProposal`), on by default.
    /// `DARKBLOOM_QWEN4_MTP_COPY_REALIGN=0/off` keeps the proposals of the
    /// tree without it. Read once.
    nonisolated(unsafe) static var realignEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_REALIGN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "off", "false", "no"].contains(raw ?? "")
    }()
    /// A break is looked for in the newest `realignLookback + 1` tokens; the
    /// head's token is looked for `realignWindow` source positions either side
    /// of where a one-token substitution would put the source.
    static let realignLookback = 8
    static let realignWindow = 8
    /// Resumed match after a confirmed realignment (`Resume`), on by default
    /// (needs `realignEnabled`). `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_RESUME=0/off`
    /// counts the match from the break, as without it. Read once.
    nonisolated(unsafe) static var resumeEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_REALIGN_RESUME"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "off", "false", "no"].contains(raw ?? "")
    }()
    /// The match before the break must be at least this long (the deep-lead
    /// rule's 28 tokens), and resumes are at least `resumeSpacing` tokens apart:
    /// a second break closer than that carries nothing.
    static let resumeMinimum = 28
    static let resumeSpacing = 64

    /// Generalized resumed match after a break (`DARKBLOOM_QWEN4_MTP_COPY_GENERAL_RESUME`,
    /// on by default; `=0/off/false/no` restores the base single-token-realign-only rule).
    /// Needs `resumeEnabled`. Read once.
    nonisolated(unsafe) static var generalResumeEnabled: Bool = !off(
        "DARKBLOOM_QWEN4_MTP_COPY_GENERAL_RESUME")
    /// Maximum non-matching target tokens between a verified `>= resumeMinimum`
    /// verbatim copy and the resumed match (`generalResumeEnabled`).
    static let generalResumeMaxTargetGap = 12
    /// A realigned copy after a tight break (a one-token edit, or a deletion or
    /// short edit within the tight bounds below) counts as a long copy at once:
    /// its round may pair and lead at the carried match, before any of its
    /// drafts is verified. A miss drops that window like any broken pair.
    /// `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG=0/off` keeps the realigned round a
    /// tiny copy that waits for `confirm` verified tokens. Needs
    /// `generalResumeEnabled`. Drafts only. Read once.
    nonisolated(unsafe) static var realignLongEnabled: Bool = !off(
        "DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG")
    /// `realignLongEnabled` only when the realignment rests on at least two
    /// tokens: the token before the resume point is the one the target put at
    /// the break (a deletion or skip), or tokens since the break already follow
    /// the source. A realignment on the head's first draft alone (a substitution,
    /// an insertion, or a chance match after a copy ends) keeps its `confirm`.
    /// `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG_EVIDENCE=0/off`: every tight
    /// realignment counts as long, as without it. Drafts only. Read once.
    nonisolated(unsafe) static var realignLongNeedsEvidence: Bool = !off(
        "DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG_EVIDENCE")
    /// Require contiguous 2-token evidence (`[tail, head] == [q-1, q]`) for
    /// immediate `confirm = 0` long realignment: when `since > 0 && bestBack == 0`,
    /// `tokens[tail]` disagrees with `tokens[q - 1]`, so a disconnected `fits`
    /// token `since + 1` earlier is not contiguous evidence. Kill: `=0`.
    nonisolated(unsafe) static var realignLongContiguousEvidence: Bool =
        Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_MTP_COPY_REALIGN_CONTIGUOUS")
    /// Minimum verbatim match before a break for `realignLongEnabled` to grant
    /// `confirm = 0` (`DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG_MIN`, default `resumeMinimum = 28`).
    nonisolated(unsafe) static var realignLongMinMatch: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_REALIGN_LONG_MIN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, let v = Int(raw), v >= resumeMinimum, v <= maximumMatch else {
            return resumeMinimum
        }
        return v
    }()
    /// Target- and source-gap bounds for local edit confirmation tiers; wider
    /// source jumps require `confirm = 7` consecutive verified tokens.
    static let generalResumeTightTargetGap = 4
    static let generalResumeTightSourceRange = -2 ... 16
    static let generalResumeLocalSourceRange = -4 ... 48

    /// The newest verified raw (un-carried) verbatim copy of at least
    /// `resumeMinimum` tokens: `targetEnd` matched `sourceEnd` over `length`
    /// consecutive tokens.
    private struct Anchor {
        let targetEnd: Int
        let sourceEnd: Int
        let length: Int
    }
    private var lastLongAnchor: Anchor?
    private var lastConfirmedResumeStart = Int.min / 2

    /// A realigned copy whose match may count from before the break. Target
    /// position `p >= start` corresponds to source position `p - delta`. The
    /// carry applies only once `confirm` tokens from `start` on are committed
    /// (verified by the target) and equal to the source, and only while the
    /// backward match at that alignment still reaches back to `start`; any
    /// later break ends it for good.
    private struct Resume {
        let start: Int
        let delta: Int
        let confirm: Int
        let carry: Int
    }
    private var resume: Resume?
    private var lastResumeStart = Int.min / 2

    /// Pair at once after a confirmed realignment (`resumesCopy`), on by default
    /// (needs `resumeEnabled`). `DARKBLOOM_QWEN4_MTP_COPY_REALIGN_PAIR=0/off`:
    /// the round after it runs a single window, as without it. Read once.
    nonisolated(unsafe) static var resumePairsEnabled: Bool = !off(
        "DARKBLOOM_QWEN4_MTP_COPY_REALIGN_PAIR")

    /// The newest tokens continue a confirmed realigned copy: at least
    /// `confirm` committed tokens since the resume, every one equal to the
    /// source. The break before it then no longer holds back the next window
    /// (the one-round cooldown after a dropped window, and `misses` of the
    /// round that broke). Any later break makes this false for good.
    var resumesCopy: Bool {
        guard Self.resumePairsEnabled, let r = resume, r.delta > 0, r.start >= r.delta,
            tokens.count - r.start >= r.confirm
        else { return false }
        for p in r.start ..< tokens.count where tokens[p] != tokens[p - r.delta] { return false }
        return true
    }

    /// `length`, the backward match of the newest token at `tail` against the
    /// source token at `end`, plus the carried pre-break match when this is
    /// the confirmed resumed alignment.
    private func carried(length: Int, end: Int, tail: Int) -> Int {
        guard let r = resume, length < Self.maximumMatch, tail - end == r.delta else {
            return length
        }
        let run = tail + 1 - r.start
        guard run >= r.confirm, length >= run else { return length }
        if Self.generalResumeEnabled, r.start > lastConfirmedResumeStart {
            lastConfirmedResumeStart = r.start
        }
        return min(Self.maximumMatch, length + r.carry)
    }

    private func updateLongAnchor(targetEnd: Int, sourceEnd: Int, length: Int) {
        guard Self.generalResumeEnabled, length >= Self.resumeMinimum else { return }
        if let a = lastLongAnchor,
            targetEnd < a.targetEnd || (targetEnd == a.targetEnd && length <= a.length)
        {
            return
        }
        lastLongAnchor = Anchor(targetEnd: targetEnd, sourceEnd: sourceEnd, length: length)
    }

    private func canResumeAgain(start: Int, anchorEnd: Int) -> Bool {
        guard lastConfirmedResumeStart > Int.min / 4 else { return true }
        return start - lastConfirmedResumeStart >= Self.resumeSpacing
            || anchorEnd >= lastConfirmedResumeStart + Self.resumeMinimum
    }

    /// Evaluate whether a raw (un-carried) backward match of `rawLength` tokens
    /// ending at `(tail, end)` resumes the most recent `>= resumeMinimum` verbatim
    /// copy (`lastLongAnchor`) across a short break (multi-token edit, deletion,
    /// missed realignment, or prompt jump). Pure; never mutates `resume`.
    private func anchorResumeCandidate(
        rawLength: Int, end: Int, tail: Int
    ) -> (resume: Resume, rank: (Int, Int, Int))? {
        guard Self.generalResumeEnabled, Self.resumeEnabled,
            rawLength >= 3, rawLength < Self.resumeMinimum,
            let a = lastLongAnchor, a.length >= Self.resumeMinimum
        else { return nil }
        let runStartTarget = tail - rawLength + 1
        let runStartSource = end - rawLength + 1
        let targetGap = runStartTarget - (a.targetEnd + 1)
        guard targetGap >= 0, targetGap <= Self.generalResumeMaxTargetGap else { return nil }
        let delta = tail - end
        guard delta > 0, runStartTarget >= delta else { return nil }
        if let r = resume, r.start == runStartTarget, r.delta == delta { return nil }
        guard canResumeAgain(start: runStartTarget, anchorEnd: a.targetEnd) else { return nil }
        let sourceGap = runStartSource - (a.sourceEnd + 1)
        let tier: Int
        let confirm: Int
        if targetGap <= Self.generalResumeTightTargetGap,
            Self.generalResumeTightSourceRange.contains(sourceGap)
        {
            tier = 0
            confirm = 4
        } else if Self.generalResumeLocalSourceRange.contains(sourceGap) {
            tier = 1
            confirm = 6
        } else {
            tier = 2
            confirm = 7
        }
        let cand = Resume(start: runStartTarget, delta: delta, confirm: confirm, carry: a.length)
        return (cand, (tier, -rawLength, abs(sourceGap)))
    }

    /// Note a realigned proposal (`realignedProposal`): `start` the target
    /// position of its first draft, `source` the source position of it,
    /// `drafts` its length, `before` the match that ended at the break,
    /// `single` whether the break was a one-token edit; `evidence` whether
    /// more than the head's first draft matched the source there.
    private func noteRealigned(
        start: Int, source: Int, drafts: Int, before: Int, single: Bool,
        prefixEnd: Int, hitEnd: Int, back: Int, evidence: Bool
    ) {
        guard Self.resumeEnabled else { return }
        if !Self.generalResumeEnabled {
            if let r = resume, r.start == start, r.delta == start - source { return }
            guard single, before >= Self.resumeMinimum,
                start - lastResumeStart >= Self.resumeSpacing
            else {
                // A break too close to the last resume, or not a clean one-token
                // edit: no carry, and the last resume (if any) is over.
                resume = nil
                return
            }
            resume = Resume(start: start, delta: start - source, confirm: drafts, carry: before)
            lastResumeStart = start
            return
        }
        let runStart = single ? start : start - back
        let delta = start - source
        if let r = resume, r.start == runStart, r.delta == delta { return }
        guard before >= Self.resumeMinimum, delta > 0, runStart >= delta,
            canResumeAgain(start: runStart, anchorEnd: prefixEnd)
        else {
            resume = nil
            return
        }
        var confirm: Int
        var tight = single
        if single {
            confirm = drafts
        } else {
            let targetGap = runStart - (prefixEnd + 1)
            let sourceGap = (source - back) - (hitEnd + 1)
            if targetGap >= 0, targetGap <= Self.generalResumeTightTargetGap,
                Self.generalResumeTightSourceRange.contains(sourceGap)
            {
                confirm = max(4, drafts + back)
                tight = true
            } else {
                confirm = 6
            }
        }
        if Self.realignLongEnabled, tight, before >= Self.realignLongMinMatch,
            evidence || !Self.realignLongNeedsEvidence
        {
            confirm = 0
        }
        resume = Resume(start: runStart, delta: delta, confirm: confirm, carry: before)
    }
    /// Whether a round's proposal must know the head's first draft.
    static var gatesOnHead: Bool {
        shortNeedsAgreement || (tinyEnterMatch >= 3 && tinyEnterMatch < shortEnterMatch)
    }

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
        if startsAtAnswer, tokens.isEmpty || start < base {
            if !tokens.isEmpty { truncate(to: 0) }
            base = start
        }
        var position = start - base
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
            if Self.generalResumeEnabled, let a = lastLongAnchor, end == a.targetEnd + 1 {
                let nextSource = a.sourceEnd + 1
                if nextSource < end, tokens[nextSource] == token {
                    lastLongAnchor = Anchor(
                        targetEnd: end, sourceEnd: nextSource,
                        length: min(Self.maximumMatch, a.length + 1))
                }
            }
        }
    }

    private func truncate(to length: Int) {
        tokens.removeSubrange(length...)
        resume = nil
        lastLongAnchor = nil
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
        guard quiet == 0 else { return [] }
        return proposal(limit: limit, enter: Self.enterMatch)
    }

    /// A round's copied drafts from either source: the 12-token proposal
    /// (`propose`), else, when that is empty, not paused and the short source
    /// is on and not paused, a proposal after `shortEnterMatch` tokens.
    /// `short` tells `observe` which source the round used. Pure.
    func proposeRound(limit: Int) -> (drafts: [Int], short: Bool) {
        let p = proposeRound(limit: limit, head: nil)
        return (p.drafts, p.short)
    }

    /// `proposeRound(limit:)` with the head gates: `head` gives the head's
    /// first draft and its probability, or nil when unknown; it is called
    /// only when a short or tiny match needs it. `tiny`: the copy came from
    /// a `tinyEnterMatch` match (`short` is true as well).
    /// `consult`, when given, reads the head's first draft even where the
    /// fold skipped it (after a full long copy), at the cost of a host wait; it
    /// is called only when a realigned copy is possible, never twice per round.
    func proposeRound(
        limit: Int, head: (() -> (token: Int, probability: Float)?)?,
        consult: (() -> (token: Int, probability: Float)?)? = nil
    ) -> (drafts: [Int], short: Bool, tiny: Bool) {
        let base = proposeBase(limit: limit, head: head)
        if !base.drafts.isEmpty || quiet > 0 { return base }
        guard Self.realignEnabled, let consult else { return base }
        let drafts = realignedProposal(limit: limit, consult: consult)
        if drafts.isEmpty { return base }
        // A tight realignment (`realignLongEnabled`): a full window, as a long copy.
        if Self.realignLongEnabled, Self.generalResumeEnabled, drafts.count >= limit,
            let r = resume, r.confirm == 0, r.start <= tokens.count
        {
            return (drafts, false, false)
        }
        return (drafts, true, true)
    }

    private func proposeBase(
        limit: Int, head: (() -> (token: Int, probability: Float)?)?
    ) -> (drafts: [Int], short: Bool, tiny: Bool) {
        guard quiet == 0 else { return ([], false, false) }
        let long = proposal(limit: limit, enter: Self.enterMatch)
        if !long.isEmpty { return (long, false, false) }
        guard Self.shortEnterMatch > 0, shortQuiet == 0 else { return ([], false, false) }
        let tinyEnter = Self.tinyEnterMatch
        let tinyOn = head != nil && tinyEnter >= 3 && tinyEnter < Self.shortEnterMatch
        let (drafts, length) = proposalWithLength(
            limit: limit, enter: tinyOn ? tinyEnter : Self.shortEnterMatch)
        guard let first = drafts.first else { return ([], false, false) }
        if length >= Self.shortEnterMatch {
            if Self.shortNeedsAgreement, let known = head?(), known.token != first {
                return ([], false, false)
            }
            return (drafts, true, false)
        }
        guard let known = head?(), known.token == first, known.probability >= Self.tinyConfidence
        else { return ([], false, false) }
        return (drafts, true, true)
    }

    /// Copy after a break. A long match (`enterMatch` tokens) that ended up to
    /// `realignLookback` tokens ago and was followed by a different token
    /// (an edit: substitution, insertion or deletion) usually resumes a few
    /// source positions on. The nominal resume point is the one a one-token
    /// substitution gives; the head's first draft picks the source position
    /// within `realignWindow` of it that holds the same token (most tokens
    /// since the break matched, then the source token before it equal to the
    /// replaced one, then nearest), and the tokens after it are the drafts. The
    /// head must be at least `tinyConfidence` sure, so a round copies only
    /// where the head and a long earlier match agree on the first token.
    /// Pure given `consult`'s answer; never pauses a source.
    private func realignedProposal(
        limit: Int, consult: () -> (token: Int, probability: Float)?
    ) -> [Int] {
        guard limit >= Self.minimumCopy, tokens.count > Self.enterMatch + 3 else { return [] }
        let tail = tokens.count - 1
        var found: (since: Int, end: Int, replaced: Int32, length: Int)?
        for since in 0 ... Self.realignLookback {
            let prefixEnd = tail - since - 1
            guard prefixEnd >= Self.enterMatch + 2 else { break }
            let replaced = tokens[tail - since]
            guard
                let ends = index[
                    Self.key(tokens[prefixEnd - 2], tokens[prefixEnd - 1], tokens[prefixEnd])]
            else { continue }
            var bestEnd = -1
            var bestLength = 0
            var examined = 0
            for rawEnd in ends.reversed() {
                let end = Int(rawEnd)
                if end >= prefixEnd { continue }
                examined += 1
                if examined > Self.candidates { break }
                var length = 3
                let cap = min(Self.maximumMatch, end + 1)
                while length < cap && tokens[end - length] == tokens[prefixEnd - length] {
                    length += 1
                }
                if length >= Self.enterMatch, tokens[end + 1] != replaced, length > bestLength {
                    bestEnd = end
                    bestLength = length
                }
            }
            if bestEnd >= 0 {
                found = (since, bestEnd, replaced, bestLength)
                break
            }
        }
        guard let hit = found else { return [] }
        let nominal = hit.end + 2 + hit.since
        let low = max(1, nominal - Self.realignWindow)
        let high = min(tokens.count - 2, nominal + Self.realignWindow, tail - 1)
        guard low <= high, let head = consult(), head.probability >= Self.tinyConfidence,
            let headToken = Int32(exactly: head.token)
        else { return [] }
        var bestStart = -1
        var bestKey = (0, 0, 0)
        var bestBack = 0
        for q in low ... high where tokens[q] == headToken {
            var back = 0
            while back < hit.since && q - 1 - back >= 0
                && tokens[tail - back] == tokens[q - 1 - back]
            {
                back += 1
            }
            let fits = q - 1 - hit.since >= 0 && tokens[q - 1 - hit.since] == hit.replaced
            let key = (-back, fits ? 0 : 1, abs(q - nominal))
            if bestStart < 0 || key < bestKey {
                bestStart = q
                bestKey = key
                bestBack = back
            }
        }
        guard bestStart >= 0 else { return [] }
        let last = min(tokens.count, bestStart + limit)
        guard last - bestStart >= Self.minimumCopy else { return [] }
        // One-token substitution, insertion or deletion: the source resumes
        // within one position of the nominal point, and every token since the
        // break (after the edited one) already follows it.
        let hasEvidence =
            Self.realignLongContiguousEvidence
            ? (bestBack >= 1 || (hit.since == 0 && bestKey.1 == 0))
            : (bestKey.1 == 0 || bestBack >= 1)
        noteRealigned(
            start: tokens.count, source: bestStart, drafts: last - bestStart,
            before: hit.length,
            single: abs(bestStart - nominal) <= 1 && bestBack == hit.since,
            prefixEnd: tail - hit.since - 1, hitEnd: hit.end, back: bestBack,
            evidence: hasEvidence)
        return tokens[bestStart ..< last].map(Int.init)
    }

    /// A round began with no copied drafts while the short source was
    /// paused: one round of its pause has passed.
    func noteRoundWithoutCopy() {
        if shortQuiet > 0 { shortQuiet -= 1 }
    }

    /// Drafts for a step of the request's own (`DARKBLOOM_QWEN4_MTP_COPY_STEP`):
    /// what followed the longest earlier match of at least `enter` tokens.
    func proposeStep(limit: Int, enter: Int) -> (drafts: [Int], length: Int) {
        guard quiet == 0 else { return ([], 0) }
        return proposalWithLength(limit: limit, enter: enter)
    }

    private func proposal(limit: Int, enter: Int) -> [Int] {
        proposalWithLength(limit: limit, enter: enter).drafts
    }

    private func proposalWithLength(limit: Int, enter: Int) -> (drafts: [Int], length: Int) {
        guard limit >= Self.minimumCopy, tokens.count > enter else {
            return ([], 0)
        }
        let tail = tokens.count - 1
        guard let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return ([], 0) }
        var bestEnd = -1
        var bestLength = 0
        var bestAnchor: (resume: Resume, rank: (Int, Int, Int), end: Int, raw: Int)?
        var examined = 0
        for rawEnd in ends.reversed() {
            let end = Int(rawEnd)
            if end >= tail { continue }
            examined += 1
            if examined > Self.candidates { break }
            var raw = 3
            let cap = min(Self.maximumMatch, end + 1)
            while raw < cap && tokens[end - raw] == tokens[tail - raw] {
                raw += 1
            }
            if raw >= Self.resumeMinimum {
                updateLongAnchor(targetEnd: tail, sourceEnd: end, length: raw)
            } else if let cand = anchorResumeCandidate(rawLength: raw, end: end, tail: tail) {
                if bestAnchor == nil || cand.rank < bestAnchor!.rank {
                    bestAnchor = (cand.resume, cand.rank, end, raw)
                }
            }
            let length = carried(length: raw, end: end, tail: tail)
            if length > bestLength {
                bestEnd = end
                bestLength = length
                if length == Self.maximumMatch { break }
            }
        }
        if bestLength < Self.resumeMinimum, let cand = bestAnchor {
            resume = cand.resume
            let length = carried(length: cand.raw, end: cand.end, tail: tail)
            if length > bestLength {
                bestEnd = cand.end
                bestLength = length
            }
        }
        guard bestLength >= enter else { return ([], 0) }
        let first = bestEnd + 1
        let last = min(tokens.count, first + limit)
        guard last - first >= Self.minimumCopy else { return ([], 0) }
        return (tokens[first ..< last].map(Int.init), bestLength)
    }

    /// Predict the next verify window `[bonus, d_0, ..., d_{depth-1}]` (length
    /// `1 + depth`) when the newest committed tokens have a high-confidence
    /// long match (`>= minimumMatch`, default `enterMatch = 12`), proposals are
    /// neither paused nor recovering from a recent long-copy miss (unless the
    /// copy was found again and confirmed since, `resumesCopy`), the current
    /// round's `depth` drafts match `tokens[bestEnd+1 ..< bestEnd+1+depth]`,
    /// and the matched source stretch extends through the entire next window.
    /// `ahead`: how many windows after the current one (1: the next).
    /// Pure: reads only the already-committed host token index.
    func predictNextLongCopyWindow(
        currentDrafts: [Int],
        depth: Int,
        ahead: Int = 1,
        minimumMatch: Int = Qwen4ExpMTPContextCopy.enterMatch
    ) -> [Int]? {
        guard ahead >= 1, quiet == 0, misses == 0 || resumesCopy, depth >= Self.minimumCopy,
            currentDrafts.count >= depth,
            tokens.count > minimumMatch
        else { return nil }
        let tail = tokens.count - 1
        guard tail >= 2,
            let ends = index[Self.key(tokens[tail - 2], tokens[tail - 1], tokens[tail])]
        else { return nil }
        var bestEnd = -1
        var bestLength = 0
        var examined = 0
        for rawEnd in ends.reversed() {
            let end = Int(rawEnd)
            if end >= tail { continue }
            examined += 1
            if examined > Self.candidates { break }
            var raw = 3
            let cap = min(Self.maximumMatch, end + 1)
            while raw < cap && tokens[end - raw] == tokens[tail - raw] {
                raw += 1
            }
            if raw >= Self.resumeMinimum {
                updateLongAnchor(targetEnd: tail, sourceEnd: end, length: raw)
            }
            let length = carried(length: raw, end: end, tail: tail)
            if length > bestLength {
                bestEnd = end
                bestLength = length
                if length == Self.maximumMatch { break }
            }
        }
        // A tight realignment has no 3-gram at its alignment yet: use the resume's.
        if bestLength < minimumMatch, Self.realignLongEnabled, Self.generalResumeEnabled,
            let r = resume, r.confirm == 0, r.delta > 0, r.start >= r.delta, tail >= r.delta,
            (r.start ..< tokens.count).allSatisfy({ tokens[$0] == tokens[$0 - r.delta] })
        {
            bestEnd = tail - r.delta
            bestLength = min(Self.maximumMatch, r.carry + tokens.count - r.start)
        }
        guard bestLength >= minimumMatch else { return nil }
        let currentFirst = bestEnd + 1
        let nextFirst = currentFirst + depth + (ahead - 1) * (1 + depth)
        let nextLast = nextFirst + 1 + depth
        guard nextLast <= tokens.count else { return nil }
        for i in 0 ..< depth {
            if Int(tokens[currentFirst + i]) != currentDrafts[i] { return nil }
        }
        // A pair lead's windows: its depth may follow the match length.
        if ahead >= 2 { Qwen4ExpCopyPrefix.noteLeadMatch(bestLength) }
        return tokens[nextFirst ..< nextLast].map(Int.init)
    }

    /// A proposal was skipped because proposals are paused.
    func notePausedProposal() {
        if quiet > 0 { quiet -= 1 }
    }

    /// Outcome of a round that drafted a copy: `accepted` of its drafts.
    func observe(accepted: Int, short: Bool = false) {
        if short {
            if accepted > 0 {
                shortMisses = 0
                return
            }
            shortMisses += 1
            if shortMisses >= Self.shortMissesBeforeQuiet {
                shortMisses = 0
                shortQuiet = Self.shortQuietRounds
            }
            return
        }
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
