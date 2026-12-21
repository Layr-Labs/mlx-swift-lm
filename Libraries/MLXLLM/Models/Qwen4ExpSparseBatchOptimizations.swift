// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLXLMCommon

/// The batched sparse decode/verify optimizations for Qwen4 A3B on M5 Ultra
/// (`qwen4_moe` / `qwen4_moe_text`, opt-in, default off): one switch for the
/// exact pipelines the batched-row path leaves on the table.
///
/// - `pipe`: the batched rows run the pipelined QK and ordered-PV tile-pos
///   kernels (the one-row decode core's sources) with each row's arrays
///   offset to its row, instead of the unpipelined kernels the batched rows
///   kept because the decode core's measurements were one-request.
/// - `wide`: the batched selection takes the wide score and top-k kernels
///   with an adaptive score grid (fewer subtiles per SIMD group when a small
///   batch would otherwise leave GPU cores idle).
/// - `parts`: partition the value pass for the batch's query count (8/16/32
///   partitions rather than always 32), keeping every output column's
///   arithmetic unchanged.
/// - `gather`: four selected-block rows per gather threadgroup (one lane-0
///   page/segment lookup per slot, the same copies and fences).
/// - `verify`: batch MTP verify windows of width 2 to 6 whenever the batched
///   sparse rows are verified, without the separate
///   `DARKBLOOM_QWEN4_SPARSE_VERIFY_BATCH` opt-in.
///
/// Two screening tokens are outside `all`: `b3parts16` and `b3parts8` request
/// 16 or 8 value partitions for a B=3 plain-decode (L=1) collector when the
/// base geometry is 32 partitions. They are prechecked at model load like the
/// parts above and fall back to the base partition when their verdict is
/// unchecked or mismatched; `all`, both tokens together and either token with
/// another geometry leave the partition count unchanged. They alter only
/// which output columns a value threadgroup owns, never their arithmetic.
///
/// Every part is bit-identical to the parent path. The pipelined, wide-select
/// and adaptive-partition parts are checked per kind against the one-row
/// kernels at model load and an unchecked or mismatched kind falls back to the
/// parent batched path; the four-slot gather copies the same bytes into the
/// same slots as the one-slot kernel (byte-equality tests, no load-time
/// probe). `DARKBLOOM_QWEN4_SPARSE_BATCH_OPT` takes `0`/`false`/`no`/`off`
/// (or unset) for off, `1`/`true`/`yes`/`on`/`all` for every part, or a
/// comma-separated subset of `pipe`, `wide`, `parts`, `gather`, `verify`; the
/// screening tokens `b3parts16` and `b3parts8` are named individually. An
/// unknown token disables every part; both screening tokens together fail
/// closed to off.
enum Qwen4ExpSparseBatchOptimizations {
    static let environmentKey = "DARKBLOOM_QWEN4_SPARSE_BATCH_OPT"

    struct Flags: OptionSet, Sendable, Hashable {
        let rawValue: Int

        static let pipelined = Flags(rawValue: 1 << 0)
        static let wideSelect = Flags(rawValue: 1 << 1)
        static let adaptivePartitions = Flags(rawValue: 1 << 2)
        static let gatherSlots = Flags(rawValue: 1 << 3)
        static let verifyBatch = Flags(rawValue: 1 << 4)
        static let decodePartitions16 = Flags(rawValue: 1 << 5)
        static let decodePartitions8 = Flags(rawValue: 1 << 6)
        static let all: Flags = [
            .pipelined, .wideSelect, .adaptivePartitions, .gatherSlots, .verifyBatch,
        ]

        /// The B=3 plain-decode screening partition count: 16 or 8 when
        /// exactly one token is set, nil when neither or both (fail closed to
        /// the parent partition choice).
        var decodePartitions: Int? {
            let has16 = contains(.decodePartitions16)
            let has8 = contains(.decodePartitions8)
            if has16 == has8 { return nil }
            return has16 ? 16 : 8
        }
    }

    /// Tests only: the switch for models built in this scope (nil: the
    /// environment's).
    @TaskLocal static var override: Flags?

    /// Parses the switch's value: off words and an empty/unset value select
    /// nothing, on words select every part, a comma or `+` separated list
    /// selects the named parts, and any unknown token disables every part.
    static func parse(_ raw: String?) -> Flags {
        guard let raw else { return [] }
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if text.isEmpty { return [] }
        if ["0", "false", "no", "off"].contains(text) { return [] }
        if ["1", "true", "yes", "on", "all"].contains(text) { return .all }
        var flags: Flags = []
        var tokens: [Substring] = []
        for commaSegment in text.split(separator: ",", omittingEmptySubsequences: false) {
            let plusSegments = commaSegment.split(separator: "+", omittingEmptySubsequences: false)
            guard !plusSegments.isEmpty else { return [] }
            for plusSegment in plusSegments {
                let part = plusSegment.split(whereSeparator: {
                    $0 == " " || $0 == "\t" || $0 == "\n" || $0 == "\r"
                })
                guard !part.isEmpty else { return [] }
                tokens.append(contentsOf: part)
            }
        }
        guard !tokens.isEmpty else { return [] }
        for token in tokens {
            switch token {
            case "pipe", "pipelined": flags.insert(.pipelined)
            case "wide", "wide-select": flags.insert(.wideSelect)
            case "parts", "partitions": flags.insert(.adaptivePartitions)
            case "gather", "gather-slots": flags.insert(.gatherSlots)
            case "verify", "verify-batch": flags.insert(.verifyBatch)
            case "b3parts16": flags.insert(.decodePartitions16)
            case "b3parts8": flags.insert(.decodePartitions8)
            case "all": flags.formUnion(.all)
            default: return []
            }
        }
        if flags.contains(.decodePartitions16), flags.contains(.decodePartitions8) { return [] }
        return flags
    }

    /// Whether a model of `modelType` takes the optimizations: never outside
    /// `qwen4_moe` (A3B); all parts off unless the switch names any.
    static func enabled(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Flags {
        guard let modelType, modelType.hasPrefix("qwen4_moe") else { return [] }
        if let override { return override }
        return parse(environment[environmentKey])
    }
}

/// Activations of the batched sparse decode/verify optimizations (tests and
/// geometry evidence). Each count increases only where an optimized path
/// actually launched or was selected.
public enum Qwen4ExpSparseBatchOptInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var pipelinedRows = 0
    nonisolated(unsafe) private static var adaptivePartitionRows = 0
    nonisolated(unsafe) private static var gatherSlotRows = 0
    nonisolated(unsafe) private static var decodePartitionRows = 0

    static func recordPipelined(rows: Int) {
        guard rows > 0 else { return }
        lock.withLock { pipelinedRows += rows }
    }

    static func recordAdaptivePartitions(rows: Int) {
        guard rows > 0 else { return }
        lock.withLock { adaptivePartitionRows += rows }
    }

    static func recordGatherSlots(rows: Int) {
        guard rows > 0 else { return }
        lock.withLock { gatherSlotRows += rows }
    }

    static func recordDecodePartitions(rows: Int) {
        guard rows > 0 else { return }
        lock.withLock { decodePartitionRows += rows }
    }

    public static func snapshot() -> (
        pipelinedRows: Int, adaptivePartitionRows: Int, gatherSlotRows: Int,
        decodePartitionRows: Int
    ) {
        lock.withLock {
            (pipelinedRows, adaptivePartitionRows, gatherSlotRows, decodePartitionRows)
        }
    }

    public static func resetForTesting() {
        lock.withLock {
            pipelinedRows = 0
            adaptivePartitionRows = 0
            gatherSlotRows = 0
            decodePartitionRows = 0
        }
    }
}
