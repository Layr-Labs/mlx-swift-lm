// Copyright © 2026 Eigen Labs.

import Foundation

/// How often the ways built for several requests were really taken while serving, so a log can
/// prove that an answer came through them. Checks at load don't count. An engine that runs out of
/// work logs one line if something was counted since the last one, at most one a minute.
public enum CBv2WayCounts {
    /// `size` is what tells the calls of a way apart: joint rows, requests or drafts.
    public enum Way: Int, CaseIterable, Sendable {
        case experts, mixers, head, draw, draftLists, drafts, stepMasks, jointWrite, jointCopy
        case splitCopy
        case jointIndex, hostIntegers, cacheAttention, finalMixer
        case imagePipeline, visionLayout, mixedLongRows
        case joinedPrologue, joinedGeGLU, expertFront
        case expertDown, keptLaunches
        case topPDraw, topPVerify, topPReplay
        case draftColumns
        case draftsAhead, draftsAheadDropped
        case promptRoom, stepMasksAside
        case denseHistory, longHistory
        case copyStep
        case attentionPlaces
        case cacheAttentionAlone
        case selectTiles
        case filteredDraw
        case draftsSubmittedOnce
        case historyInTurn
        case denseWindow1K
        case secondDraftFirst
        case packedHead
        case shortAnswerWaits
        case promptPairs, imagePromptPairs
        case wideWindows
        case boundedDraftRows
        case rowBlocks
        case weightReadsLeftOut
        case spacedStep
        case constantRoundCosts
        case scaledRoundCosts
        case exactRounds
        case bannedToken, bannedTokenWon
        case scaledGreedyWindows, scaledDrawnWindows

        var label: String {
            switch self {
            case .experts: "experts(rows)"
            case .mixers: "mixers(rows)"
            case .head: "head(rows)"
            case .draw: "draw(rows)"
            case .draftLists: "draft-lists(requests)"
            case .drafts: "group-rounds(drafts)"
            case .stepMasks: "step-masks(requests)"
            case .jointWrite: "joint-write(requests)"
            case .jointCopy: "joint-copy(requests)"
            case .splitCopy: "split-copy(requests)"
            case .jointIndex: "joint-index(requests)"
            case .hostIntegers: "host-integers(tokens)"
            case .cacheAttention: "cache-attention(rows)"
            case .finalMixer: "final-mixer(rows)"
            case .imagePipeline: "image-pipeline(images)"
            case .visionLayout: "vision-layout(images)"
            case .mixedLongRows: "mixed-long(requests)"
            case .joinedPrologue: "joined-prologue(rows)"
            case .joinedGeGLU: "joined-geglu(rows)"
            case .expertFront: "expert-front(rows)"
            case .expertDown: "expert-down(rows)"
            case .keptLaunches: "kept-launches(words)"
            case .topPDraw: "top-p-draw(rows)"
            case .topPVerify: "top-p-verify(rows)"
            case .topPReplay: "top-p-replay(rows)"
            case .draftColumns: "draft-columns(requests)"
            case .draftsAhead: "drafts-ahead(requests)"
            case .draftsAheadDropped: "drafts-ahead-dropped(requests)"
            case .promptRoom: "prompt-room(prompts)"
            case .stepMasksAside: "step-masks-aside(requests)"
            case .denseHistory: "dense-history(requests)"
            case .longHistory: "long-history(requests)"
            case .copyStep: "copy-step(drafts)"
            case .attentionPlaces: "attention-places(rows)"
            case .cacheAttentionAlone: "cache-attention-alone(rows)"
            case .selectTiles: "select-tiles(rows)"
            case .filteredDraw: "filtered-draw(rows)"
            case .draftsSubmittedOnce: "drafts-submitted-once(requests)"
            case .historyInTurn: "history-in-turn(rows)"
            case .denseWindow1K: "dense-window-1k(words)"
            case .secondDraftFirst: "second-draft-first(requests)"
            case .packedHead: "packed-head(rows)"
            case .shortAnswerWaits: "short-answer-waits(jobs)"
            case .promptPairs: "prompt-pairs(requests)"
            case .imagePromptPairs: "image-prompt-pairs(requests)"
            case .wideWindows: "wide-windows(rows)"
            case .boundedDraftRows: "bounded-draft-rows(64s)"
            case .rowBlocks: "row-blocks(requests)"
            case .weightReadsLeftOut: "weight-reads-left-out(rows)"
            case .spacedStep: "spaced-step(tokens)"
            case .constantRoundCosts: "constant-round-costs(drafts)"
            case .scaledRoundCosts: "scaled-round-costs(drafts)"
            case .exactRounds: "exact-rounds(drafts)"
            case .bannedToken: "banned-token(rows)"
            case .bannedTokenWon: "banned-token-won(rows)"
            case .scaledGreedyWindows: "scaled-greedy-windows(drafts)"
            case .scaledDrawnWindows: "scaled-drawn-windows(drafts)"
            }
        }
    }

    private static let sizes = 17
    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = [UInt64](
        repeating: 0, count: Way.allCases.count * sizes)
    nonisolated(unsafe) private static var changed = false

    /// Sizes past 16 count as 16.
    public static func took(_ way: Way, _ size: Int) {
        lock.withLock {
            counts[way.rawValue * sizes + min(max(size, 0), sizes - 1)] += 1
            changed = true
        }
    }

    /// Calls of `way` by size, without the sizes that never came.
    public static func bySize(_ way: Way) -> [Int: UInt64] {
        lock.withLock {
            (0 ..< sizes).reduce(into: [:]) { found, size in
                let count = counts[way.rawValue * sizes + size]
                if count > 0 { found[size] = count }
            }
        }
    }

    /// `experts(rows) 6:81920 9:120, …` since the start; nil where nothing was counted.
    public static func summary() -> String? {
        let ways = Way.allCases.compactMap { way -> String? in
            let found = bySize(way).sorted { $0.key < $1.key }
            return found.isEmpty
                ? nil : way.label + found.map { " \($0.key):\($0.value)" }.joined()
        }
        return ways.isEmpty ? nil : ways.joined(separator: ", ")
    }

    /// When the next line may come. The counts are the whole process's, so an idle engine beside a
    /// busy one finds news on each of its passes.
    struct LinePace {
        enum Answer: Equatable {
            case nothing, write
            case writeIn(Duration)
        }

        static let interval = Duration.seconds(60)
        private var last: ContinuousClock.Instant?
        private var waiting = false

        /// `writeIn` comes once for each line held back, so the newest counts always follow.
        mutating func answer(news: Bool, now: ContinuousClock.Instant) -> Answer {
            guard news else { return .nothing }
            if let last, now - last < Self.interval {
                guard !waiting else { return .nothing }
                waiting = true
                return .writeIn(Self.interval - (now - last))
            }
            last = now
            waiting = false
            return .write
        }
    }
    nonisolated(unsafe) private static var pace = LinePace()

    static func logWhenIdle() {
        let answer = lock.withLock { () -> LinePace.Answer in
            let answer = pace.answer(news: changed, now: .now)
            if answer == .write { changed = false }
            return answer
        }
        switch answer {
        case .nothing: return
        case .writeIn(let wait):
            let seconds = Double(wait.components.seconds + 1)
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + seconds) {
                logWhenIdle()
            }
        case .write:
            guard let summary = summary() else { return }
            try? FileHandle.standardError.write(contentsOf: Data("[cbv2-ways] \(summary)\n".utf8))
        }
    }
}
