// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX

/// Reuses the tiny `bounds` and `value_offsets` metadata arrays that segmented
/// gather/scatter passes bind on every call. Entries depend only on the exact
/// binding class and the bound segments' page ranges and value offsets; KV
/// storage and fences are always read from the group at dispatch, so an entry
/// never retains a segment backing.
///
/// Default on. `DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE=0` (also `false`,
/// `no`, `off`, trimmed, any case; read once) disables it and keeps every call
/// building fresh metadata arrays; unset, empty, or any other value enables it.
public enum PagedSegmentBindingCache {
    public static let environmentKey = "DARKBLOOM_CBV2_PAGED_SEGMENT_BINDING_CACHE"

    static func enabled(environment: [String: String]) -> Bool {
        guard
            let raw = environment[environmentKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return true }
        return raw != "0" && raw != "false" && raw != "no" && raw != "off"
    }

    static let enabledByEnvironment: Bool = enabled(
        environment: ProcessInfo.processInfo.environment)

    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?

    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    struct Metadata {
        let bounds: MLXArray
        let valueOffsets: MLXArray
    }

    private struct SegmentKey: Hashable {
        let lower: Int
        let upper: Int
        let valueOffset: Int
    }

    private struct Key: Hashable {
        let bindingCount: Int
        let segments: [SegmentKey]
    }

    struct Snapshot {
        let hits: Int
        let misses: Int
        let evictions: Int
        let entries: Int
    }

    static let maximumEntries = 256

    private static let lock = NSLock()
    nonisolated(unsafe) private static var entries: [Key: Metadata] = [:]
    nonisolated(unsafe) private static var order: [Key] = []
    nonisolated(unsafe) private static var hits = 0
    nonisolated(unsafe) private static var misses = 0
    nonisolated(unsafe) private static var evictions = 0

    /// `segments` is the pass's unpadded binding list, in binding order.
    /// Padding repeats the first segment's storage with zero bounds/offsets;
    /// the padded content is fixed by `bindingCount` and these descriptors.
    static func metadata(bindingCount: Int, segments: [PagedKVSegment])
        -> (bounds: MLXArray, valueOffsets: MLXArray)
    {
        precondition(!segments.isEmpty && segments.count <= bindingCount)
        let key = Key(
            bindingCount: bindingCount,
            segments: segments.map {
                SegmentKey(
                    lower: $0.pages.lowerBound, upper: $0.pages.upperBound,
                    valueOffset: $0.valueOffset)
            })
        let cached = lock.withLock { () -> Metadata? in
            if let existing = entries[key] {
                hits += 1
                return existing
            }
            misses += 1
            return nil
        }
        if let cached {
            return (cached.bounds, cached.valueOffsets)
        }
        var bounds = segments.flatMap { [Int32($0.pages.lowerBound), Int32($0.pages.upperBound)] }
        bounds.append(
            contentsOf: repeatElement(Int32(0), count: 2 * (bindingCount - segments.count)))
        var valueOffsets = segments.map { Int64($0.valueOffset) }
        valueOffsets.append(
            contentsOf: repeatElement(Int64(0), count: bindingCount - segments.count))
        let made = Metadata(bounds: MLXArray(bounds), valueOffsets: MLXArray(valueOffsets))
        lock.withLock {
            guard entries[key] == nil else { return }
            if order.count >= maximumEntries {
                entries.removeValue(forKey: order.removeFirst())
                evictions += 1
            }
            entries[key] = made
            order.append(key)
        }
        return (made.bounds, made.valueOffsets)
    }

    static func resetForTesting() {
        lock.withLock {
            entries.removeAll()
            order.removeAll()
            hits = 0
            misses = 0
            evictions = 0
        }
    }

    static func snapshotForTesting() -> Snapshot {
        lock.withLock {
            Snapshot(hits: hits, misses: misses, evictions: evictions, entries: entries.count)
        }
    }
}
