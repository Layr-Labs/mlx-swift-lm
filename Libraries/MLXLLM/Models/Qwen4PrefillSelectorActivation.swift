// Copyright © 2026 Eigen Labs.

import Foundation

/// Prefill gate levers whose load-time selectors can keep the parent path.
public enum Qwen4PrefillLever: String, CaseIterable, Hashable, Sendable {
    case moeCombineVec8 = "moe_combine_vec8"
    case gdnHalfOutV2 = "gdn_half_out_v2"
    case gdnSlideV2 = "gdn_slide_v2"
    case gdnPair2FGates = "gdn_pair2_fgates"
    case denseV2 = "dense_v2"
    case denseTall = "dense_tall"
    case denseGdnInTiles = "dense_gdn_in_tiles"
}

/// Dispatch evidence for the default-OFF prefill gate levers above. A count
/// increments only where a lever's alternative kernel is launched while
/// serving, after model preparation finished; load-time probes, races,
/// prechecks and warm-ups do not count. With every lever switch unset/off the
/// serving arm is never taken, no alternative branch calls `note`, the
/// counters stay zero and no line is written. The parent path is unchanged.
public enum Qwen4PrefillSelectorActivation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var serving = false
    nonisolated(unsafe) private static var counts: [Qwen4PrefillLever: Int] = [:]

    public struct Snapshot: Sendable, Equatable {
        public let moeCombineVec8: Int
        public let gdnHalfOutV2: Int
        public let gdnSlideV2: Int
        public let gdnPair2FGates: Int
        public let denseV2: Int
        public let denseTall: Int
        public let denseGdnInTiles: Int

        public init(
            moeCombineVec8: Int, gdnHalfOutV2: Int, gdnSlideV2: Int, gdnPair2FGates: Int,
            denseV2: Int, denseTall: Int, denseGdnInTiles: Int
        ) {
            self.moeCombineVec8 = moeCombineVec8
            self.gdnHalfOutV2 = gdnHalfOutV2
            self.gdnSlideV2 = gdnSlideV2
            self.gdnPair2FGates = gdnPair2FGates
            self.denseV2 = denseV2
            self.denseTall = denseTall
            self.denseGdnInTiles = denseGdnInTiles
        }

        public subscript(_ lever: Qwen4PrefillLever) -> Int {
            switch lever {
            case .moeCombineVec8: return moeCombineVec8
            case .gdnHalfOutV2: return gdnHalfOutV2
            case .gdnSlideV2: return gdnSlideV2
            case .gdnPair2FGates: return gdnPair2FGates
            case .denseV2: return denseV2
            case .denseTall: return denseTall
            case .denseGdnInTiles: return denseGdnInTiles
            }
        }

        public var total: Int {
            Qwen4PrefillLever.allCases.reduce(0) { $0 + self[$1] }
        }

        public var line: String {
            "selectorActivation "
                + Qwen4PrefillLever.allCases.map { "\($0.rawValue)=\(self[$0])" }
                .joined(separator: " ")
        }
    }

    /// True when any tracked lever switch is set to a non-off word. With all
    /// keys unset/off-like this is false and preparation arms nothing.
    static var anyEnabled: Bool {
        Qwen4ExpMoEPrefillCombine.vec8Mode != "off"
            || Qwen4ExpGDNHalfOut.v2Mode != "off"
            || Qwen4ExpGDNPrefillPrework.slideV2Mode != "off"
            || Qwen4ExpGDNPrefillSeq.fgatesMode != "off"
            || Qwen4ExpPrefillDense.v2Mode != "off"
            || Qwen4ExpPrefillDense.tallMode != "off"
            || Qwen4ExpPrefillDense.tileSetting != "off"
    }

    public static func reset() {
        lock.withLock { counts = [:] }
    }

    public static func snapshot() -> Snapshot {
        lock.withLock {
            Snapshot(
                moeCombineVec8: counts[.moeCombineVec8] ?? 0,
                gdnHalfOutV2: counts[.gdnHalfOutV2] ?? 0,
                gdnSlideV2: counts[.gdnSlideV2] ?? 0,
                gdnPair2FGates: counts[.gdnPair2FGates] ?? 0,
                denseV2: counts[.denseV2] ?? 0,
                denseTall: counts[.denseTall] ?? 0,
                denseGdnInTiles: counts[.denseGdnInTiles] ?? 0)
        }
    }

    public static func count(_ lever: Qwen4PrefillLever) -> Int {
        lock.withLock { counts[lever] ?? 0 }
    }

    /// Called once at the end of model preparation. No-op with every tracked
    /// switch unset/off.
    static func beginServingIfEnabled() {
        guard anyEnabled else { return }
        lock.withLock { serving = true }
    }

    /// Tests only: simulate before/after model preparation.
    static func setServing(_ value: Bool) {
        lock.withLock { serving = value }
    }

    static var isServing: Bool {
        lock.withLock { serving }
    }

    static func shouldLog(_ count: Int) -> Bool {
        count > 0 && (count & (count - 1)) == 0
    }

    /// Called at the actual serving launch of the alternative kernel. Bounded
    /// logs at counts 1, 2, 4, ... so activation is visible in stderr while
    /// the hot path does no formatting after the cap.
    static func note(_ lever: Qwen4PrefillLever, detail: @autoclosure () -> String = "") {
        let count: Int = lock.withLock {
            guard serving else { return 0 }
            let next = (counts[lever] ?? 0) + 1
            counts[lever] = next
            return next
        }
        guard shouldLog(count) else { return }
        let suffix = detail()
        let line = "[qwen4-selector-activation] \(lever.rawValue) dispatch=\(count)"
            + (suffix.isEmpty ? "\n" : " \(suffix)\n")
        FileHandle.standardError.write(Data(line.utf8))
    }

    /// Shared by the selectors and their tests: `force` bypasses only the
    /// load-time timing race, and only after the bit-exact load check passed
    /// on a qualified shape/context. Unset/off, race words and failed checks
    /// keep the parent or raced decision.
    static func deterministicSelection(mode: String, exact: Bool, qualified: Bool) -> Bool {
        mode == "force" && exact && qualified
    }
}
