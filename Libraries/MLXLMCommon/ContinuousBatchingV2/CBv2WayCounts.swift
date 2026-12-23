// Copyright © 2026 Eigen Labs.

import Foundation

/// How often the ways built for several requests were really taken while serving, so a log can
/// prove that an answer came through them. Checks at load don't count. The engine logs one line
/// whenever it runs out of work and something was counted since the last one.
public enum CBv2WayCounts {
    /// `size` is what tells the calls of a way apart: joint rows, requests or drafts.
    public enum Way: Int, CaseIterable, Sendable {
        case experts, mixers, head, draw, draftLists, drafts, stepMasks, jointWrite, jointCopy
        case splitCopy
        case jointIndex, hostIntegers, cacheAttention, finalMixer
        case imagePipeline, visionLayout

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

    static func logWhenIdle() {
        let news = lock.withLock { () -> Bool in
            defer { changed = false }
            return changed
        }
        guard news, let summary = summary() else { return }
        try? FileHandle.standardError.write(contentsOf: Data("[cbv2-ways] \(summary)\n".utf8))
    }
}
