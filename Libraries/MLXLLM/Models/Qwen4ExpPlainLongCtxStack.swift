// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLXLMCommon

/// Default-OFF gated stack for the plain (non-MTP) long-context decode floor
/// (`DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK`, an on word; read once per process).
///
/// Scope: `qwen4_moe` / `qwen4_moe_text` on `Apple M5 Ultra` only. Every other
/// model type and chip keeps the parent path unchanged; an unknown GPU name
/// fails the scope gate. Unset or an off word restores the parent byte for
/// byte.
///
/// When on, the exact plain long-context levers are selected together:
/// - the v2 decode selector's wide indexer score kernel uses BN=8 subtiles for
///   plain width-1 decode (`QSA_WIDE_BN=8`; an explicit
///   `DARKBLOOM_QWEN4_QSA_WIDE_BN` value of 8/16/32 always wins);
/// - batched sparse rows select on `Qwen4ExpWideSelect` when
///   `DARKBLOOM_QWEN4_SPARSE_SELECT_WIDE` is unset (an explicit off wins);
/// - pooled-bank in-place append stays explicit opt-in only
///   (`DARKBLOOM_QWEN4_QSA_POOLED_INPLACE`); the stack never enables it;
/// - plain B=1 width-1 decode runs one command buffer (`PLAIN_SINGLE_CB`
///   scheduling semantics) when `DARKBLOOM_QWEN4_PLAIN_SINGLE_CB` is unset
///   (explicit value wins), and raises the plain decode command-buffer limit
///   only when `DARKBLOOM_QWEN4_DECODE_CB_OPS` is also unset (explicit value
///   wins);
/// - the two-stage radix top-K accepts `DARKBLOOM_QWEN4_QSA_TOPK_PARTITIONS`
///   (1...32, exact; unset keeps the parent auto `min(32, ceil(N/2048))`).
///
/// The W7F/P1 head-packed score kernel, pooled overlay and pooled-bank in-place
/// append stay explicit keys (`DARKBLOOM_QWEN4_QSA_HEADPACK_SCORE`,
/// `DARKBLOOM_QWEN4_QSA_POOLED_OVERLAY`,
/// `DARKBLOOM_QWEN4_QSA_POOLED_INPLACE`); the stack never enables pooled
/// in-place. With each score key unset the stack picks BN=8.
enum Qwen4ExpPlainLongCtxStack {
    static let environmentKey = "DARKBLOOM_QWEN4_PLAIN_LONGCTX_STACK"
    static let wideBlockEnvFlag = "DARKBLOOM_QWEN4_QSA_WIDE_BN"
    static let topKPartitionsEnvFlag = "DARKBLOOM_QWEN4_QSA_TOPK_PARTITIONS"
    static let supportedGPU = "Apple M5 Ultra"
    static let parentWideBlocks = 32
    static let stackWideBlocks = 8

    static func onWord(_ raw: String?) -> Bool {
        let value = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return value == "1" || value == "true" || value == "yes" || value == "on"
    }

    static func requested(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        onWord(environment[environmentKey])
    }

    /// The process snapshot, read once at load; the default path does no
    /// per-step dictionary lookup or string trimming.
    static let requestedInProcess: Bool = requested()

    static func modelInScope(_ modelType: String) -> Bool {
        modelType == "qwen4_moe" || modelType == "qwen4_moe_text"
    }

    static func qualified(
        modelType: String,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        modelInScope(modelType) && gpu == supportedGPU && requested(environment: environment)
    }

    /// Process-snapshot scope gate; no per-step environment lookup.
    static func qualifiedInProcess(
        modelType: String, gpu: String = Qwen4ExpInexactOptIn.gpuName
    ) -> Bool {
        modelInScope(modelType) && gpu == supportedGPU && requestedInProcess
    }

    /// Explicit `DARKBLOOM_QWEN4_QSA_WIDE_BN`: 8, 16 or 32; anything else is
    /// unset (the parent parser's values).
    static func explicitWideBlocks(environment: [String: String]) -> Int? {
        guard
            let raw = environment[wideBlockEnvFlag]?.trimmingCharacters(
                in: .whitespacesAndNewlines),
            let value = Int(raw), [8, 16, 32].contains(value)
        else { return nil }
        return value
    }

    /// Effective keys per wide selector subtile for the v2 decode selector:
    /// an explicit `QSA_WIDE_BN` wins; otherwise the stack picks 8 only for
    /// plain width-1 decode on exact `qwen4_moe` / `qwen4_moe_text` on Apple
    /// M5 Ultra. MTP verify widths (`queryTokens > 1`), other models/chips and
    /// an off stack keep the parent 32-key kernel.
    static func wideBlocks(
        modelType: String, v2: Bool, queryTokens: Int,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int {
        if let explicit = explicitWideBlocks(environment: environment) { return explicit }
        guard v2, queryTokens == 1,
            qualified(modelType: modelType, gpu: gpu, environment: environment)
        else { return parentWideBlocks }
        return stackWideBlocks
    }

    private static let stackWideBlocksRequestedInProcess: Int? =
        requestedInProcess ? stackWideBlocks : nil

    /// Process-snapshot stack arm: 8 for exact `qwen4_moe` / `qwen4_moe_text`
    /// on Apple M5 Ultra when the stack is on, nil otherwise. Evaluated once at
    /// load; the exact model scope is required here even on a supported GPU.
    static func stackWideBlocksInProcess(
        modelType: String, gpu: String = Qwen4ExpInexactOptIn.gpuName
    ) -> Int? {
        guard qualifiedInProcess(modelType: modelType, gpu: gpu) else { return nil }
        return stackWideBlocksRequestedInProcess
    }

    /// `DARKBLOOM_QWEN4_QSA_TOPK_PARTITIONS` for two-stage radix top-K: nil
    /// keeps the parent auto count (and a caller-supplied `maxPartitions`
    /// keeps precedence). 1...32 caps the partition count exactly: each
    /// partition's local top-512 union still holds the exact global top-512
    /// under the same `(key desc, index desc)` tie rule. Read only inside the
    /// plain long-context stack scope (exact `qwen4_moe` / `qwen4_moe_text`
    /// on Apple M5 Ultra + this switch on).
    static func topKPartitionCap(
        modelType: String,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int? {
        guard qualified(modelType: modelType, gpu: gpu, environment: environment) else {
            return nil
        }
        return topKPartitionCapValue(environment: environment)
    }

    private static func topKPartitionCapValue(environment: [String: String]) -> Int? {
        guard
            let raw = environment[topKPartitionsEnvFlag]?.trimmingCharacters(
                in: .whitespacesAndNewlines),
            let value = Int(raw), (1 ... 32).contains(value)
        else { return nil }
        return value
    }

    /// Process-snapshot partition cap value, evaluated once at load; only the
    /// exact-model-qualified accessor below returns it.
    private static let topKPartitionCapValueInProcess: Int? =
        topKPartitionCapValue(environment: Qwen4ExpEnvironment.snapshot)

    static func topKPartitionCapInProcess(
        modelType: String, gpu: String = Qwen4ExpInexactOptIn.gpuName
    ) -> Int? {
        guard qualifiedInProcess(modelType: modelType, gpu: gpu) else { return nil }
        return topKPartitionCapValueInProcess
    }
}
