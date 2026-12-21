import Foundation
import MLX
import MLXLMCommon

/// W7F default-OFF profiling switches for attributing plain B1 context taper
/// and the two candidate cuts:
/// - `DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE=32|64` (plus profiling aliases
///   `W7F_SCORE_HEADPACK4=1` / `W7F_SCORE_HEADPACK4_64=1`), parsed by
///   `Qwen4ExpDecodeSelector.headpackScoreVariant(environment:)`;
/// - `DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY=1` (alias `W7F_POOLED_OVERLAY=1`),
///   active only together with a head-packed score variant.
/// Diagnostic switches (`DARKBLOOM_QWEN4_QSA_DIAG_*`, aliases `W7F_DIAG_*` /
/// `W7F_TOPK_*`) require a debug build and explicit opt-in. Every switch
/// is read once from the process environment; when all are unset/OFF no lock,
/// cache, overlay state or key lookup runs on the decode path.
enum W7FDiagnostics {
    static let env = Qwen4ExpEnvironment.snapshot

    #if DEBUG
    private static func normalized(_ key: String) -> String? {
        env[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    /// Clean key wins when present (even an OFF value); otherwise the legacy
    /// profiling alias is consulted.
    private static func flag(_ clean: String, alias: String) -> Bool {
        if let raw = normalized(clean), !raw.isEmpty {
            return ["1", "true", "yes", "on"].contains(raw)
        }
        return ["1", "true", "yes", "on"].contains(normalized(alias) ?? "")
    }

    static let skipSelector = flag(
        "DARKBLOOM_QWEN4_QSA_DIAG_SKIP_SELECTOR", alias: "W7F_DIAG_SKIP_SELECTOR")
    static let skipScore = flag(
        "DARKBLOOM_QWEN4_QSA_DIAG_SKIP_SCORE", alias: "W7F_DIAG_SKIP_SCORE")
    static let skipTopK = flag(
        "DARKBLOOM_QWEN4_QSA_DIAG_SKIP_TOPK", alias: "W7F_DIAG_SKIP_TOPK")
    static let skipAttend = flag(
        "DARKBLOOM_QWEN4_QSA_DIAG_SKIP_ATTEND", alias: "W7F_DIAG_SKIP_ATTEND")
    static let gatherPin = flag(
        "DARKBLOOM_QWEN4_QSA_DIAG_GATHER_PIN", alias: "W7F_DIAG_GATHER_PIN")
    static let diagSelector = skipSelector || skipScore || skipTopK

    static let topkPartsOverride: Int? = {
        let raw = normalized("DARKBLOOM_QWEN4_QSA_DIAG_TOPK_PARTS")
            ?? normalized("W7F_TOPK_PARTS")
        guard let raw, let v = Int(raw), v >= 1 else { return nil }
        return v
    }()
    static let topkSingle = flag(
        "DARKBLOOM_QWEN4_QSA_DIAG_TOPK_SINGLE", alias: "W7F_TOPK_SINGLE")

    #else
    // Profiling shortcuts may skip numerical work. Never read them in a release binary.
    static let skipSelector = false
    static let skipScore = false
    static let skipTopK = false
    static let skipAttend = false
    static let gatherPin = false
    static let diagSelector = false
    static let topkPartsOverride: Int? = nil
    static let topkSingle = false
    #endif

    static let headpackVariant: Int? = Qwen4ExpProductionGates.headpackVariant()

    static func pooledOverlayEnabled(environment: [String: String]) -> Bool {
        func norm(_ key: String) -> String? {
            environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        }
        if let raw = norm("DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY"), !raw.isEmpty {
            return ["1", "true", "yes", "on"].contains(raw)
        }
        return ["1", "true", "yes", "on"].contains(norm("W7F_POOLED_OVERLAY") ?? "")
    }
    static let pooledOverlay = pooledOverlayEnabled(environment: env)
    /// W16-02 reviewed diagnostic pair: exact `QSA_HEADPACK_SCORE=32` with
    /// `QSA_POOLED_OVERLAY=1` on Apple M5 Ultra. Production paths receive the
    /// model-scoped `Qwen4ExpAttention.overlayArmActive` explicitly; legacy
    /// profiling aliases and every other value keep the parent bank.
    static let pooledOverlayActive = Qwen4ExpProductionArms.w12eOverlayActive(
        environment: env, gpu: Qwen4ExpInexactOptIn.gpuName)
    static let pooledOverlayK = 256

    /// True when any profiling/candidate switch can require per-cache keyed
    /// state. With every switch OFF this is a constant false and the decode
    /// paths skip all key computation, lock acquisition and map lookups.
    static let anyDiagnostic =
        skipSelector || skipScore || skipTopK || skipAttend || gatherPin
        || topkPartsOverride != nil || topkSingle

    private static let lock = NSLock()
    final class ArrayEntry {
        weak var owner: AnyObject?
        let array: MLXArray
        init(owner: AnyObject, array: MLXArray) {
            self.owner = owner
            self.array = array
        }
    }
    nonisolated(unsafe) private static var selectedCache: [ObjectIdentifier: ArrayEntry] = [:]
    nonisolated(unsafe) private static var scoreCache: [ObjectIdentifier: ArrayEntry] = [:]

    static func key(_ cache: any CBv2Qwen4SelectedKVCache) -> ObjectIdentifier {
        ObjectIdentifier(cache as AnyObject)
    }
    static func keyGathered(_ cache: any CBv2Qwen4GatheredCache) -> ObjectIdentifier {
        ObjectIdentifier(cache as AnyObject)
    }

    final class OverlayState {
        weak var owner: AnyObject?
        var baseBlocks: Int
        var overlay: MLXArray?
        var count: Int
        var lastLogicalTokens: Int
        init(
            owner: AnyObject, baseBlocks: Int, overlay: MLXArray?, count: Int, last: Int
        ) {
            self.owner = owner
            self.baseBlocks = baseBlocks
            self.overlay = overlay
            self.count = count
            self.lastLogicalTokens = last
        }
    }
    nonisolated(unsafe) private static var overlayStates: [ObjectIdentifier: OverlayState] = [:]

    static func overlayState(_ k: ObjectIdentifier, owner: AnyObject) -> OverlayState? {
        lock.withLock {
            overlayStates = overlayStates.filter { $0.value.owner != nil }
            guard let s = overlayStates[k] else { return nil }
            guard s.owner === owner else {
                overlayStates.removeValue(forKey: k)
                return nil
            }
            return s
        }
    }
    static func setOverlayState(_ k: ObjectIdentifier, _ s: OverlayState) {
        lock.withLock {
            overlayStates = overlayStates.filter { $0.value.owner != nil }
            overlayStates[k] = s
        }
    }
    static func clearOverlayState(_ k: ObjectIdentifier) {
        lock.withLock { _ = overlayStates.removeValue(forKey: k) }
    }
    static func overlayArgs(_ k: ObjectIdentifier?, owner: AnyObject?)
        -> (overlay: MLXArray, baseBlocks: Int, count: Int)?
    {
        guard let k, let owner, let s = overlayState(k, owner: owner),
            let ov = s.overlay, s.count > 0
        else { return nil }
        return (ov, s.baseBlocks, s.count)
    }
    static func cachedSelected(_ k: ObjectIdentifier, owner: AnyObject) -> MLXArray? {
        lock.withLock {
            selectedCache = selectedCache.filter { $0.value.owner != nil }
            guard let e = selectedCache[k] else { return nil }
            guard e.owner === owner else {
                selectedCache.removeValue(forKey: k)
                return nil
            }
            return e.array
        }
    }
    static func storeSelected(_ k: ObjectIdentifier, owner: AnyObject, _ a: MLXArray) {
        lock.withLock {
            selectedCache = selectedCache.filter { $0.value.owner != nil }
            selectedCache[k] = ArrayEntry(owner: owner, array: a)
        }
    }
    static func cachedScores(_ k: ObjectIdentifier, owner: AnyObject) -> MLXArray? {
        lock.withLock {
            scoreCache = scoreCache.filter { $0.value.owner != nil }
            guard let e = scoreCache[k] else { return nil }
            guard e.owner === owner else {
                scoreCache.removeValue(forKey: k)
                return nil
            }
            return e.array
        }
    }
    static func storeScores(_ k: ObjectIdentifier, owner: AnyObject, _ a: MLXArray) {
        lock.withLock {
            scoreCache = scoreCache.filter { $0.value.owner != nil }
            scoreCache[k] = ArrayEntry(owner: owner, array: a)
        }
    }
}
