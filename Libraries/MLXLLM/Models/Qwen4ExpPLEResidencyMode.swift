// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// Where a Qwen4 n-gram PLE table lives. Both modes produce bit-identical rows.
public enum Qwen4ExpPLEResidencyMode: String, Sendable, Codable, CaseIterable {
    /// The packed table loads into unified memory with the other weights, and
    /// a GPU kernel gathers its rows.
    case memory
    /// The table stays in the checkpoint files. Rows are copied out of file
    /// mappings for each step.
    case ssd
}

/// A model that reports the n-gram residency it was built with, for memory
/// estimates and checkpoint identity.
public protocol Qwen4ExpPLEResidencyReporting: AnyObject {
    var pleResidency: Qwen4ExpPLEResidencyMode { get }
}

extension Qwen4ExpPLEResidency {
    /// `memory` (or `resident`) / `ssd` (or `mmap`). Wins over `mmapFlag`.
    public static let residencyFlag = "DARKBLOOM_QWEN4_PLE_RESIDENCY"

    /// The residency a load in this task asks for. It wins over both
    /// environment variables. Bind it around the model load:
    ///
    /// ```swift
    /// try await Qwen4ExpPLEResidency.$requestedMode.withValue(.ssd) {
    ///     try await LLMModelFactory.shared.loadContainer(from: directory, using: loader)
    /// }
    /// ```
    @TaskLocal public static var requestedMode: Qwen4ExpPLEResidencyMode?

    /// The residency a Qwen4 model of `modelType` gets when it is built in
    /// this task: the requested mode, then `residencyFlag`, then the legacy
    /// `mmapFlag`, then the type's default.
    public static func resolvedMode(forModelType modelType: String?) -> Qwen4ExpPLEResidencyMode {
        resolveMode(
            modelType: modelType,
            requested: requestedMode,
            environment: ProcessInfo.processInfo.environment)
    }

    public static func resolveMode(
        modelType: String?,
        requested: Qwen4ExpPLEResidencyMode?,
        environment: [String: String]
    ) -> Qwen4ExpPLEResidencyMode {
        if let requested { return requested }
        if let mode = parseResidency(environment[residencyFlag]) { return mode }
        if let mode = parseLegacyOffload(environment[mmapFlag]) { return mode }
        return defaultMode(forModelType: modelType)
    }

    /// `qwen4_moe*` checkpoints keep the table in memory; Flash-Next
    /// (`qwen4_exp*`) and unknown types read it from SSD.
    public static func defaultMode(forModelType modelType: String?) -> Qwen4ExpPLEResidencyMode {
        if let modelType, residentByDefaultModelTypes.contains(modelType) {
            return .memory
        }
        return .ssd
    }

    static func parseResidency(_ raw: String?) -> Qwen4ExpPLEResidencyMode? {
        switch raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "memory", "resident": .memory
        case "ssd", "mmap": .ssd
        default: nil
        }
    }

    static func parseLegacyOffload(_ raw: String?) -> Qwen4ExpPLEResidencyMode? {
        switch raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "true", "yes", "on": .ssd
        case "0", "false", "no", "off": .memory
        default: nil
        }
    }
}
