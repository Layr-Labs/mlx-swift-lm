// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Default-off tuning for DeepSeek V4. The parent attention path evaluates
/// `attn_sink.sum().item(Float.self) != 0` in every attention forward, forcing
/// a host synchronization per layer per token even though `attn_sink` is a
/// loaded parameter. `DARKBLOOM_DEEPSEEK_V4_SINK_FLAG_CACHE=1` caches that
/// boolean per attention module and drops it when a parameter update touches
/// `attn_sink`; the selected branch and all arithmetic are unchanged.
public enum DeepseekV4Tuning {
    public static let attentionSinkFlagCacheKey = "DARKBLOOM_DEEPSEEK_V4_SINK_FLAG_CACHE"

    private static let environmentEnabled = FamilyInferenceTuning.isEnabled(
        ProcessInfo.processInfo.environment[attentionSinkFlagCacheKey])

    /// Tests only: replaces the environment choice while no engine runs. Test
    /// runs that use it must not run in parallel with model forwards (CI runs
    /// shards with `--no-parallel`); restore nil when done.
    nonisolated(unsafe) static var overrideForTesting: Bool?

    public static var attentionSinkFlagCacheEnabled: Bool {
        overrideForTesting ?? environmentEnabled
    }
}

protocol DeepseekV4AttentionSinkFlagCaching: AnyObject {
    var attn_sink: MLXArray { get }
    var attnSinkNonZeroCache: Bool? { get set }
    var attnSinkCacheLock: NSLock { get }
}

extension DeepseekV4AttentionSinkFlagCaching {
    func attnSinkNonZero(
        cacheEnabled: Bool = DeepseekV4Tuning.attentionSinkFlagCacheEnabled
    ) -> Bool {
        guard cacheEnabled else {
            return attn_sink.sum().item(Float.self) != 0
        }
        attnSinkCacheLock.lock()
        defer { attnSinkCacheLock.unlock() }
        if let cached = attnSinkNonZeroCache { return cached }
        let value = attn_sink.sum().item(Float.self) != 0
        attnSinkNonZeroCache = value
        return value
    }

    func invalidateAttnSinkNonZeroCache(
        keys: [String], cacheEnabled: Bool = DeepseekV4Tuning.attentionSinkFlagCacheEnabled
    ) {
        guard cacheEnabled,
            keys.contains(where: { $0 == "attn_sink" || $0.hasPrefix("attn_sink.") })
        else { return }
        attnSinkCacheLock.lock()
        attnSinkNonZeroCache = nil
        attnSinkCacheLock.unlock()
    }
}
