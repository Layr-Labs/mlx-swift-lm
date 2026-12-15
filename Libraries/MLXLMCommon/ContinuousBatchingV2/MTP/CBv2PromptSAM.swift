// CBv2PromptSAM.swift
//
// Strictly intra-request O(1) incremental 4-gram & 8-gram Recency-Indexed Suffix Matcher,
// dynamic sibling/tree verify target capability gate (`CBv2MTPDynamicTreeVerifying`),
// device-resident sibling root-fork flag carrier (`CBv2MTPSiblingVerifyFlag`),
// and post-verify overlap / prompt-SAM rollback switches.

import Foundation
import MLX

/// Target capability gate for dynamic sibling/tree verification rows.
/// Sibling models do not conform (default `false`); only targets whose attention and
/// recurrent kernels explicitly consume `CBv2MTPSiblingVerifyFlag` opt in.
public protocol CBv2MTPDynamicTreeVerifying {
    func supportsDynamicTreeVerify(rows: Int) -> Bool
}

extension CBv2MTPDynamicTreeVerifying {
    public func supportsDynamicTreeVerify(rows: Int) -> Bool { false }
}

/// Drafter opt-in provider for adaptive W=3/W=4 root-fork and depth-1 sibling verification.
public protocol CBv2MTPSiblingFlagProvider {
    func verificationSiblingFlag(for state: any CBv2MTPRequestState) -> MLXArray?
    func speculationSupportsSibling(requestState: any CBv2MTPRequestState) -> Bool
}

extension CBv2MTPSiblingFlagProvider {
    public func speculationSupportsSibling(requestState: any CBv2MTPRequestState) -> Bool { false }
}

/// Device-resident `[1]` int32 flag (`0` = linear `[carry, d0, d1]`, `1` = root-fork sibling
/// `[carry, d0_top1, (d1,) d0_top2]`, `2` = W=4 depth-1 fork `[carry, d0_top1, d1_top1, d1_top2]`).
public enum CBv2MTPSiblingVerifyFlag {
    public struct Value: @unchecked Sendable {
        public let array: MLXArray
        public init(_ array: MLXArray) { self.array = array }
    }
    @TaskLocal public static var current: Value? = nil
}

/// Master rollback switch for Inkling 2 post-verify overlap (`DARKBLOOM_INKLING2_POST_VERIFY_OVERLAP=0`
/// disables deferred post-finalize bookkeeping, early context projection, device-outcome speculation,
/// prebuild, deferred recurrent drop, and prelaunch).
public enum CBv2MTPPostVerifyOverlap {
    static let envKey = "DARKBLOOM_INKLING2_POST_VERIFY_OVERLAP"

    static func parseEnabled(_ raw: String?) -> Bool {
        guard let raw else { return true }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { return true }
        return !["0", "false", "off", "no"].contains(trimmed)
    }

    private static let enabledFromEnvironment: Bool = parseEnabled(
        ProcessInfo.processInfo.environment[envKey])

    private static let overrideLock = NSLock()
    private nonisolated(unsafe) static var _enabledOverrideForTesting: Bool? = nil

    static func withEnabledOverrideForTesting<T>(_ value: Bool?, _ body: () throws -> T) rethrows
        -> T
    {
        let prev = overrideLock.withLock {
            let old = _enabledOverrideForTesting
            _enabledOverrideForTesting = value
            return old
        }
        defer { overrideLock.withLock { _enabledOverrideForTesting = prev } }
        return try body()
    }

    static func withEnabledOverrideForTesting<T>(
        _ value: Bool?, _ body: () async throws -> T
    ) async rethrows -> T {
        let prev = overrideLock.withLock {
            let old = _enabledOverrideForTesting
            _enabledOverrideForTesting = value
            return old
        }
        defer { overrideLock.withLock { _enabledOverrideForTesting = prev } }
        return try await body()
    }

    public static var enabled: Bool {
        overrideLock.withLock { _enabledOverrideForTesting } ?? enabledFromEnvironment
    }
}

/// Rollback switch for intra-request prompt suffix lookup (`DARKBLOOM_INKLING2_PROMPT_SAM=0`
/// disables suffix lookup entirely).
public enum CBv2PromptSAM {
    static let envKey = "DARKBLOOM_INKLING2_PROMPT_SAM"

    static func parseEnabled(_ raw: String?) -> Bool {
        guard let raw else { return true }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { return true }
        return !["0", "false", "off", "no"].contains(trimmed)
    }

    private static let enabledFromEnvironment: Bool = parseEnabled(
        ProcessInfo.processInfo.environment[envKey])

    private static let overrideLock = NSLock()
    private nonisolated(unsafe) static var _enabledOverrideForTesting: Bool? = nil

    static func withEnabledOverrideForTesting<T>(_ value: Bool?, _ body: () throws -> T) rethrows
        -> T
    {
        let prev = overrideLock.withLock {
            let old = _enabledOverrideForTesting
            _enabledOverrideForTesting = value
            return old
        }
        defer { overrideLock.withLock { _enabledOverrideForTesting = prev } }
        return try body()
    }

    static func withEnabledOverrideForTesting<T>(
        _ value: Bool?, _ body: () async throws -> T
    ) async rethrows -> T {
        let prev = overrideLock.withLock {
            let old = _enabledOverrideForTesting
            _enabledOverrideForTesting = value
            return old
        }
        defer { overrideLock.withLock { _enabledOverrideForTesting = prev } }
        return try await body()
    }

    public static var enabled: Bool {
        overrideLock.withLock { _enabledOverrideForTesting } ?? enabledFromEnvironment
    }
}

/// Incremental per-request O(1) 4-gram & 8-gram Recency-Indexed Suffix Matcher.
/// Lazily indexes 4-gram (`minN < 8`) and 8-gram (`minN >= 8`) endpoints into recency-ordered
/// linked lists so any `minN >= 4` longest exact suffix match (`minN ... maxN`, tie-broken by
/// most recent occurrence) is found in O(1) time. Strictly intra-request with bounded memory.
final class CBv2PromptSuffixIndex {
    /// Per-request cap on indexed tokens so pathological prompts never grow unboundedly.
    static let maxIndexedTokens = 32_768
    /// Per-request cap on hash-table entries so high-entropy long streams stay memory-bounded.
    static let maxHashEntries = 32_768

    private var lastOcc8: [UInt64: Int] = [:]
    private var prevOcc8: [Int] = []
    private var indexedCount8: Int = 0
    private var lastOcc4: [UInt64: Int] = [:]
    private var prevOcc4: [Int] = []
    private var indexedCount4: Int = 0
    private var fp0: Int = -1
    private var fp1: Int = -1
    private var fp16: Int = -1
    private var fp64: Int = -1

    @inline(__always)
    private static func mix64(_ x: UInt64) -> UInt64 {
        var z = x &+ 0x9e37_79b9_7f4a_7c15
        z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
        z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
        return z ^ (z >> 31)
    }

    @inline(__always)
    private static func hash4(_ t0: Int, _ t1: Int, _ t2: Int, _ t3: Int) -> UInt64 {
        var h: UInt64 = 0xcbf2_9ce4_8422_2325
        h = (h ^ UInt64(bitPattern: Int64(t0))) &* 0x100_0000_01b3
        h = (h ^ UInt64(bitPattern: Int64(t1))) &* 0x100_0000_01b3
        h = (h ^ UInt64(bitPattern: Int64(t2))) &* 0x100_0000_01b3
        h = (h ^ UInt64(bitPattern: Int64(t3))) &* 0x100_0000_01b3
        return mix64(h)
    }

    @inline(__always)
    private static func hash8(
        _ t0: Int, _ t1: Int, _ t2: Int, _ t3: Int,
        _ t4: Int, _ t5: Int, _ t6: Int, _ t7: Int
    ) -> UInt64 {
        var h: UInt64 = 0xcbf2_9ce4_8422_2325
        h = (h ^ UInt64(bitPattern: Int64(t0))) &* 0x100_0000_01b3
        h = (h ^ UInt64(bitPattern: Int64(t1))) &* 0x100_0000_01b3
        h = (h ^ UInt64(bitPattern: Int64(t2))) &* 0x100_0000_01b3
        h = (h ^ UInt64(bitPattern: Int64(t3))) &* 0x100_0000_01b3
        h = (h ^ UInt64(bitPattern: Int64(t4))) &* 0x100_0000_01b3
        h = (h ^ UInt64(bitPattern: Int64(t5))) &* 0x100_0000_01b3
        h = (h ^ UInt64(bitPattern: Int64(t6))) &* 0x100_0000_01b3
        h = (h ^ UInt64(bitPattern: Int64(t7))) &* 0x100_0000_01b3
        return mix64(h)
    }

    func reset() {
        lastOcc8.removeAll(keepingCapacity: false)
        prevOcc8.removeAll(keepingCapacity: false)
        indexedCount8 = 0
        lastOcc4.removeAll(keepingCapacity: false)
        prevOcc4.removeAll(keepingCapacity: false)
        indexedCount4 = 0
        fp0 = -1
        fp1 = -1
        fp16 = -1
        fp64 = -1
    }

    private func resetIfPrefixChanged(_ confirmed: [Int]) {
        let n = min(confirmed.count, Self.maxIndexedTokens)
        let maxIndexed = max(indexedCount4, indexedCount8)
        if n < maxIndexed
            || (n >= 1 && maxIndexed >= 1 && confirmed[0] != fp0)
            || (n >= 2 && maxIndexed >= 2 && confirmed[1] != fp1)
            || (n >= 17 && maxIndexed >= 17 && confirmed[16] != fp16)
            || (n >= 65 && maxIndexed >= 65 && confirmed[64] != fp64)
        {
            reset()
        }
        let after = max(indexedCount4, indexedCount8)
        if after < 1 && n >= 1 { fp0 = confirmed[0] }
        if after < 2 && n >= 2 { fp1 = confirmed[1] }
        if after < 17 && n >= 17 { fp16 = confirmed[16] }
        if after < 65 && n >= 65 { fp64 = confirmed[64] }
    }

    /// Incrementally index `confirmed` 8-gram endpoints up to `min(confirmed.count, maxIndexedTokens)`.
    private func sync8(_ confirmed: [Int]) {
        resetIfPrefixChanged(confirmed)
        let n = min(confirmed.count, Self.maxIndexedTokens)
        guard n > indexedCount8 else { return }
        if prevOcc8.count < n {
            prevOcc8.append(contentsOf: repeatElement(-1, count: n - prevOcc8.count))
        }
        let startIdx = max(7, indexedCount8)
        if startIdx < n {
            confirmed.withUnsafeBufferPointer { buf in
                for i in startIdx ..< n {
                    let h = Self.hash8(
                        buf[i - 7], buf[i - 6], buf[i - 5], buf[i - 4],
                        buf[i - 3], buf[i - 2], buf[i - 1], buf[i])
                    if let prev = lastOcc8[h] {
                        prevOcc8[i] = prev
                        lastOcc8[h] = i
                    } else if lastOcc8.count < Self.maxHashEntries {
                        prevOcc8[i] = -1
                        lastOcc8[h] = i
                    } else {
                        prevOcc8[i] = -1
                    }
                }
            }
        }
        indexedCount8 = n
    }

    /// Incrementally index `confirmed` 4-gram endpoints up to `min(confirmed.count, maxIndexedTokens)`.
    private func sync4(_ confirmed: [Int]) {
        resetIfPrefixChanged(confirmed)
        let n = min(confirmed.count, Self.maxIndexedTokens)
        guard n > indexedCount4 else { return }
        if prevOcc4.count < n {
            prevOcc4.append(contentsOf: repeatElement(-1, count: n - prevOcc4.count))
        }
        let startIdx = max(3, indexedCount4)
        if startIdx < n {
            confirmed.withUnsafeBufferPointer { buf in
                for i in startIdx ..< n {
                    let h = Self.hash4(buf[i - 3], buf[i - 2], buf[i - 1], buf[i])
                    if let prev = lastOcc4[h] {
                        prevOcc4[i] = prev
                        lastOcc4[h] = i
                    } else if lastOcc4.count < Self.maxHashEntries {
                        prevOcc4[i] = -1
                        lastOcc4[h] = i
                    } else {
                        prevOcc4[i] = -1
                    }
                }
            }
        }
        indexedCount4 = n
    }

    /// Find the longest exact suffix match (`minN ... maxN`, tie-broken by most recent occurrence)
    /// over `confirmed + carry` with at least `minK` following tokens.
    func lookup(
        _ confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int,
        agreeMode: Int = 0, agreeMinUncheckedN: Int = 5
    ) -> [Int]? {
        let needsCarry = confirmed.last != carry
        let confirmedCount = confirmed.count
        let end = confirmedCount + (needsCarry ? 1 : 0)
        guard end >= minN + minK + 1, minN >= 4, maxN >= minN else { return nil }
        let use8 = minN >= 8
        if use8 { sync8(confirmed) } else { sync4(confirmed) }

        return confirmed.withUnsafeBufferPointer { buf in
            @inline(__always)
            func tokenAt(_ i: Int) -> Int {
                i < confirmedCount ? buf[i] : carry
            }

            let maxAllowedEndPos = end - 1 - minK
            let capN = min(maxN, end - minK - 1)
            let agreeFilter = agreeMode > 0
            let agreeCheck2 = agreeMode >= 2 && minK >= 2
            var bestEndPos = -1
            var bestLen = 0
            var bestNext0 = -1
            var bestNext1 = -1
            var bestAmbiguous = false

            if use8 {
                let q0 = tokenAt(end - 8)
                let q1 = tokenAt(end - 7)
                let q2 = tokenAt(end - 6)
                let q3 = tokenAt(end - 5)
                let q4 = tokenAt(end - 4)
                let q5 = tokenAt(end - 3)
                let q6 = tokenAt(end - 2)
                let q7 = tokenAt(end - 1)
                let h8 = Self.hash8(q0, q1, q2, q3, q4, q5, q6, q7)
                guard var endPos = lastOcc8[h8] else { return nil }

                while endPos >= 7 {
                    if endPos <= maxAllowedEndPos {
                        if tokenAt(endPos) == q7 && tokenAt(endPos - 1) == q6
                            && tokenAt(endPos - 2) == q5 && tokenAt(endPos - 3) == q4
                            && tokenAt(endPos - 4) == q3 && tokenAt(endPos - 5) == q2
                            && tokenAt(endPos - 6) == q1 && tokenAt(endPos - 7) == q0
                        {
                            var matchLen = 8
                            let maxExtend = min(capN, endPos + 1)
                            while matchLen < maxExtend {
                                if tokenAt(endPos - matchLen) != tokenAt(end - 1 - matchLen) {
                                    break
                                }
                                matchLen += 1
                            }
                            if matchLen > bestLen {
                                bestLen = matchLen
                                bestEndPos = endPos
                                if agreeFilter {
                                    bestNext0 = tokenAt(endPos + 1)
                                    bestNext1 = agreeCheck2 ? tokenAt(endPos + 2) : -1
                                    bestAmbiguous = false
                                }
                                if bestLen >= capN
                                    && (!agreeFilter || bestLen >= agreeMinUncheckedN)
                                {
                                    break
                                }
                            } else if agreeFilter && matchLen == bestLen
                                && bestLen < agreeMinUncheckedN
                            {
                                if tokenAt(endPos + 1) != bestNext0
                                    || (agreeCheck2 && tokenAt(endPos + 2) != bestNext1)
                                {
                                    bestAmbiguous = true
                                }
                            }
                        }
                    }
                    endPos = prevOcc8[endPos]
                }
            } else {
                let q0 = tokenAt(end - 4)
                let q1 = tokenAt(end - 3)
                let q2 = tokenAt(end - 2)
                let q3 = tokenAt(end - 1)
                let h4 = Self.hash4(q0, q1, q2, q3)
                guard var endPos = lastOcc4[h4] else { return nil }

                while endPos >= 3 {
                    if endPos <= maxAllowedEndPos {
                        if tokenAt(endPos) == q3 && tokenAt(endPos - 1) == q2
                            && tokenAt(endPos - 2) == q1 && tokenAt(endPos - 3) == q0
                        {
                            var matchLen = 4
                            let maxExtend = min(capN, endPos + 1)
                            while matchLen < maxExtend {
                                if tokenAt(endPos - matchLen) != tokenAt(end - 1 - matchLen) {
                                    break
                                }
                                matchLen += 1
                            }
                            if matchLen > bestLen {
                                bestLen = matchLen
                                bestEndPos = endPos
                                if agreeFilter {
                                    bestNext0 = tokenAt(endPos + 1)
                                    bestNext1 = agreeCheck2 ? tokenAt(endPos + 2) : -1
                                    bestAmbiguous = false
                                }
                                if bestLen >= capN
                                    && (!agreeFilter || bestLen >= agreeMinUncheckedN)
                                {
                                    break
                                }
                            } else if agreeFilter && matchLen == bestLen
                                && bestLen < agreeMinUncheckedN
                            {
                                if tokenAt(endPos + 1) != bestNext0
                                    || (agreeCheck2 && tokenAt(endPos + 2) != bestNext1)
                                {
                                    bestAmbiguous = true
                                }
                            }
                        }
                    }
                    endPos = prevOcc4[endPos]
                }
            }

            guard bestEndPos >= (use8 ? 7 : 3), bestLen >= minN else { return nil }
            if agreeFilter && bestLen < agreeMinUncheckedN && bestAmbiguous { return nil }
            let avail = end - (bestEndPos + 1)
            guard avail >= minK else { return nil }
            let take = (bestLen >= extendMinN && maxK > minK && avail >= maxK) ? maxK : minK
            var out: [Int] = []
            out.reserveCapacity(take)
            for i in 0 ..< take {
                out.append(tokenAt(bestEndPos + 1 + i))
            }
            return out
        }
    }
}

/// Strictly engine/driver-owned store of intra-request suffix indices keyed by
/// `CBv2RequestID`. Never shared globally across engines or across requests;
/// entries are explicitly removed on request finish, invalidation, or driver teardown.
final class CBv2PromptSuffixStore {
    static let maxActiveRequests = 32

    private var entries: [CBv2RequestID: CBv2PromptSuffixIndex] = [:]
    private var order: [CBv2RequestID] = []

    var count: Int { entries.count }

    func lookup(
        requestID: CBv2RequestID, confirmed: [Int], carry: Int, minK: Int, maxK: Int,
        minN: Int, maxN: Int, extendMinN: Int,
        agreeMode: Int = 0, agreeMinUncheckedN: Int = 5
    ) -> [Int]? {
        guard CBv2PromptSAM.enabled else { return nil }
        let idx: CBv2PromptSuffixIndex
        if let existing = entries[requestID] {
            idx = existing
        } else {
            if entries.count >= Self.maxActiveRequests, let oldest = order.first {
                order.removeFirst()
                entries.removeValue(forKey: oldest)
            }
            idx = CBv2PromptSuffixIndex()
            entries[requestID] = idx
            order.append(requestID)
        }
        return idx.lookup(
            confirmed, carry: carry, minK: minK, maxK: maxK,
            minN: minN, maxN: maxN, extendMinN: extendMinN,
            agreeMode: agreeMode, agreeMinUncheckedN: agreeMinUncheckedN)
    }

    func remove(requestID: CBv2RequestID) {
        guard let removed = entries.removeValue(forKey: requestID) else { return }
        removed.reset()
        order.removeAll { $0 == requestID }
    }

    func removeAll() {
        for idx in entries.values { idx.reset() }
        entries.removeAll(keepingCapacity: false)
        order.removeAll(keepingCapacity: false)
    }
}
