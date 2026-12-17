// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX

/// Per-chip qualification gate for Neural Accelerator (NAX / M5 tensor-unit)
/// kernels.
///
/// The parent gates decide whether a kernel is available (hardware, stream,
/// shape and their kill switches). This system adds the missing proof step:
/// when `DARKBLOOM_NAX_CHIP_ENABLEMENT=1`, a NAX kernel also needs a valid
/// qualification record for this exact GPU architecture and OS major in the
/// ledger at `DARKBLOOM_NAX_PROOF_LEDGER`. Unset or any value other than `1`
/// keeps every parent predicate byte for byte unchanged, so the switch off is
/// the exact rollback.
///
/// A record only covers the chip `applegpu_gNN<variant>` and OS major it was
/// measured on. Unknown architecture strings, another variant of the same
/// generation, another OS major, a malformed ledger and an unknown kernel all
/// fall back to the parent path.
public enum NAXKernelEnablement {
    public static let enforcementEnvironmentKey = "DARKBLOOM_NAX_CHIP_ENABLEMENT"
    public static let ledgerEnvironmentKey = "DARKBLOOM_NAX_PROOF_LEDGER"
    public static let ledgerSchemaVersion = 1

    /// Process-wide enforcement switch. Only the exact value `1` turns it on.
    public static let enforcedInProcess: Bool = {
        ProcessInfo.processInfo.environment[enforcementEnvironmentKey] == "1"
    }()

    /// Whether the parent gate is allowed to run `kernel` on this host.
    ///
    /// With the master switch off this returns `true` without touching the GPU,
    /// the ledger or the environment again, so the parent predicate alone
    /// decides. With the switch on it returns true only for a qualified proof
    /// record matching this exact chip architecture, OS major, kernel and, when
    /// supplied, model type.
    @inline(__always)
    public static func provenForHost(_ kernel: NAXKernel, modelType: String? = nil) -> Bool {
        guard enforcedInProcess else { return true }
        return proofEnabled(
            kernel: kernel, modelType: modelType, host: liveHost, ledger: liveLedger)
    }

    /// Whether the process environment enables enforcement.
    public static func enforcing(environment: [String: String]) -> Bool {
        environment[enforcementEnvironmentKey] == "1"
    }

    private static let liveHost: NAXHostFacts = NAXHostFacts.live

    private static let liveLedger: NAXProofLedger = {
        guard let path = ProcessInfo.processInfo.environment[ledgerEnvironmentKey],
            !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else {
            return NAXProofLedger.missingPath
        }
        return NAXProofLedger.load(path: path)
    }()

    /// Pure proof decision for one kernel on one host. This does not read the
    /// environment, the live GPU or the filesystem.
    public static func proofEnabled(
        kernel: NAXKernel, modelType: String? = nil, host: NAXHostFacts, ledger: NAXProofLedger
    ) -> Bool {
        guard host.chip.isKnown,
            ledger.proof(
                for: kernel, chip: host.chip, osMajor: host.osMajor, modelType: modelType) != nil
        else { return false }
        return true
    }
}

/// Parsed Apple GPU architecture (`applegpu_g17d`), the per-chip identity.
public struct NAXChip: Hashable, Codable, Sendable, CustomStringConvertible {
    /// Lowercased raw architecture string from the Metal device.
    public let architecture: String
    /// `g<generation><variant>` (`g17d`), or nil for an unknown name.
    public let family: String?
    public let generation: Int?
    public let variant: String?

    public init(architecture: String) {
        let raw = architecture.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.architecture = raw
        let prefix = "applegpu_g"
        guard raw.hasPrefix(prefix) else {
            family = nil
            generation = nil
            variant = nil
            return
        }
        let rest = raw.dropFirst(prefix.count)
        let digits = rest.prefix { ("0" ... "9").contains($0) }
        let tail = rest.dropFirst(digits.count)
        guard (1 ... 3).contains(digits.count), !tail.isEmpty,
            tail.allSatisfy({ ("a" ... "z").contains($0) }), let number = Int(digits)
        else {
            family = nil
            generation = nil
            variant = nil
            return
        }
        generation = number
        variant = String(tail)
        family = "g\(digits)\(tail)"
    }

    public var isKnown: Bool { family != nil }

    public var description: String { family ?? "unknown(\(architecture))" }
}

/// Host facts a proof record is matched against.
public struct NAXHostFacts: Equatable, Sendable, Codable {
    public let architecture: String
    public let osMajor: Int

    public init(architecture: String, osMajor: Int) {
        self.architecture = architecture
        self.osMajor = osMajor
    }

    public var chip: NAXChip { NAXChip(architecture: architecture) }

    /// The running GPU and macOS major. Evaluated only when enforcement reads it.
    public static var live: NAXHostFacts {
        #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        return NAXHostFacts(
            architecture: GPU.deviceInfo().architecture,
            osMajor: ProcessInfo.processInfo.operatingSystemVersion.majorVersion)
        #else
        return NAXHostFacts(architecture: "", osMajor: 0)
        #endif
    }
}

/// The NAX kernel families this SDK dispatches, with their parent path and
/// switches. The raw value is the ledger's stable kernel identifier.
public enum NAXKernel: String, CaseIterable, Codable, Sendable {
    case qwen4MoEPrefillNAXGateUp = "qwen4_moe_prefill_nax_gateup"
    case qwen4HCPrefillNAX = "qwen4_hc_prefill_nax"
    case qwen4QSANAX = "qwen4_qsa_nax"
    case qwen4QSAIndexerNAX = "qwen4_qsa_indexer_nax"
    case gemma4RowMappedNAX = "gemma4_row_mapped_nax"
    case glm5NextNAX = "glm5_next_nax"
    case modelOptDenseLinearNAX = "modelopt_dense_linear_nax"
    case modelOptNVFP4ExpertsNAX = "modelopt_nvfp4_experts_nax"
    case mimoV26NAXGather = "mimo_v26_nax_gather"
    case mimoV26NAXGateUp = "mimo_v26_nax_gate_up"
    case mimoV26NAXAttention = "mimo_v26_nax_attention"
    case nemotronSuperSSDChunkedNAX = "nemotron_super_ssd_chunked_nax"
}

public struct NAXKernelDescriptor: Equatable, Sendable {
    public enum ParentDefault: String, Codable, Sendable, Equatable {
        case onWhereAvailable
        case offOptIn
    }

    /// How the parent kernel's environment switch decides enablement.
    public enum ParentSwitch: Equatable, Sendable {
        case always
        /// Unset or any word other than `0`/`false`/`no`/`off` is on.
        case onUnlessOffWord
        /// Unset or `1` is on; any other value is off.
        case defaultOnExactOne
        /// Unset is on; `1`/`true`/`yes`/`on`/`auto` is on; any other value is off.
        case defaultOnOnWordOrAuto
        /// Off unless the value is `1`/`true`/`yes`/`on`.
        case optInOnWord

        func enabled(key: String?, environment: [String: String]) -> Bool {
            guard let key else { return true }
            let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            switch self {
            case .always:
                return true
            case .onUnlessOffWord:
                return !["0", "false", "no", "off"].contains(raw ?? "")
            case .defaultOnExactOne:
                return (raw ?? "1") == "1"
            case .defaultOnOnWordOrAuto:
                guard let raw else { return true }
                return ["1", "true", "yes", "on", "auto"].contains(raw)
            case .optInOnWord:
                return ["1", "true", "yes", "on"].contains(raw ?? "")
            }
        }
    }

    public let kernel: NAXKernel
    public let modelScopes: [String]
    public let environmentSwitches: [String]
    public let enableSwitch: String?
    public let switchPolicy: ParentSwitch
    public let parentPath: String
    public let parentDefault: ParentDefault

    public init(
        kernel: NAXKernel, modelScopes: [String], environmentSwitches: [String],
        enableSwitch: String? = nil, switchPolicy: ParentSwitch = .always,
        parentPath: String, parentDefault: ParentDefault
    ) {
        self.kernel = kernel
        self.modelScopes = modelScopes
        self.environmentSwitches = environmentSwitches
        self.enableSwitch = enableSwitch
        self.switchPolicy = switchPolicy
        self.parentPath = parentPath
        self.parentDefault = parentDefault
    }

    public func parentSwitchEnabled(environment: [String: String]) -> Bool {
        switchPolicy.enabled(key: enableSwitch, environment: environment)
    }
}

extension NAXKernel {
    public var descriptor: NAXKernelDescriptor {
        let qwen4Scopes = ["qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"]
        let mimoScopes = ["mimo_v2_flash"]
        let modelOptScopes = ["nemotron_h", "glm5_next", "glm5_next_text", "muse_glimmer"]
        switch self {
        case .qwen4MoEPrefillNAXGateUp:
            return .init(
                kernel: self, modelScopes: qwen4Scopes,
                environmentSwitches: [
                    "DARKBLOOM_QWEN4_MOE_NAX_GATEUP", "DARKBLOOM_QWEN4_MOE_NAX_ROWMAP",
                    "DARKBLOOM_QWEN4_MOE_NAX_SWIGLU", "DARKBLOOM_QWEN4_MOE_NAX_DOWN",
                ],
                enableSwitch: "DARKBLOOM_QWEN4_MOE_NAX_GATEUP", switchPolicy: .onUnlessOffWord,
                parentPath: "MLX sorted gather QMM", parentDefault: .onWhereAvailable)
        case .qwen4HCPrefillNAX:
            return .init(
                kernel: self, modelScopes: qwen4Scopes,
                environmentSwitches: ["DARKBLOOM_QWEN4_HC_PREFILL_NAX"],
                enableSwitch: "DARKBLOOM_QWEN4_HC_PREFILL_NAX", switchPolicy: .onUnlessOffWord,
                parentPath: "canonical prefill mixer", parentDefault: .onWhereAvailable)
        case .qwen4QSANAX:
            return .init(
                kernel: self, modelScopes: qwen4Scopes,
                environmentSwitches: ["DARKBLOOM_QWEN4_QSA_NAX"],
                enableSwitch: "DARKBLOOM_QWEN4_QSA_NAX", switchPolicy: .onUnlessOffWord,
                parentPath: "legacy sparse attention", parentDefault: .onWhereAvailable)
        case .qwen4QSAIndexerNAX:
            return .init(
                kernel: self, modelScopes: qwen4Scopes,
                environmentSwitches: ["DARKBLOOM_QWEN4_QSA_INDEXER_NAX"],
                enableSwitch: "DARKBLOOM_QWEN4_QSA_INDEXER_NAX", switchPolicy: .onUnlessOffWord,
                parentPath: "legacy MMA indexer", parentDefault: .onWhereAvailable)
        case .gemma4RowMappedNAX:
            return .init(
                kernel: self, modelScopes: ["gemma4", "gemma4_text"],
                environmentSwitches: ["DARKBLOOM_GEMMA4_NAX_ROW_MAP"],
                enableSwitch: "DARKBLOOM_GEMMA4_NAX_ROW_MAP", switchPolicy: .defaultOnExactOne,
                parentPath: "MLX gather QMM", parentDefault: .onWhereAvailable)
        case .glm5NextNAX:
            return .init(
                kernel: self, modelScopes: ["glm5_next", "glm5_next_text"],
                environmentSwitches: [],
                parentPath: "MLX non-NAX GLM5 kernels", parentDefault: .onWhereAvailable)
        case .modelOptDenseLinearNAX:
            return .init(
                kernel: self, modelScopes: modelOptScopes,
                environmentSwitches: [],
                parentPath: "MLX graph path", parentDefault: .onWhereAvailable)
        case .modelOptNVFP4ExpertsNAX:
            return .init(
                kernel: self, modelScopes: modelOptScopes,
                environmentSwitches: [],
                parentPath: "MLX sorted gatherQuantizedMM and scaledCast",
                parentDefault: .onWhereAvailable)
        case .mimoV26NAXGather:
            return .init(
                kernel: self, modelScopes: mimoScopes,
                environmentSwitches: ["DARKBLOOM_MIMO_V26_NAX_GATHER"],
                enableSwitch: "DARKBLOOM_MIMO_V26_NAX_GATHER", switchPolicy: .optInOnWord,
                parentPath: "MLX gatherQuantizedMM", parentDefault: .offOptIn)
        case .mimoV26NAXGateUp:
            return .init(
                kernel: self, modelScopes: mimoScopes,
                environmentSwitches: [
                    "DARKBLOOM_MIMO_V26_NAX_GATE_UP", "DARKBLOOM_MIMO_V26_NAX_SWIGLU",
                    "DARKBLOOM_MIMO_V26_NAX_ROW_MAP",
                ],
                enableSwitch: "DARKBLOOM_MIMO_V26_NAX_GATE_UP", switchPolicy: .optInOnWord,
                parentPath: "MLX gate/up projection", parentDefault: .offOptIn)
        case .mimoV26NAXAttention:
            return .init(
                kernel: self, modelScopes: mimoScopes,
                environmentSwitches: ["DARKBLOOM_MIMO_V26_NAX_ATTENTION"],
                enableSwitch: "DARKBLOOM_MIMO_V26_NAX_ATTENTION",
                switchPolicy: .defaultOnOnWordOrAuto,
                parentPath: "MLX Steel SDPA", parentDefault: .onWhereAvailable)
        case .nemotronSuperSSDChunkedNAX:
            return .init(
                kernel: self, modelScopes: ["nemotron_h"],
                environmentSwitches: [],
                parentPath: "existing non-chunked Nemotron prefill path",
                parentDefault: .onWhereAvailable)
        }
    }
}

/// One proof record as stored in the ledger JSON. The kernel stays a raw string
/// so an unknown kernel is reported by validation; a missing or wrong-typed
/// field still fails the whole ledger closed.
public struct NAXProofRecord: Codable, Equatable, Sendable {
    public let kernel: String
    public let chip: String
    public let osMajor: Int
    public let modelTypes: [String]
    public let verdict: String
    public let deviceTestCommand: String
    public let deviceTestResult: String
    public let exactness: String
    public let receiptSHA256: String

    public init(
        kernel: String, chip: String, osMajor: Int, modelTypes: [String], verdict: String,
        deviceTestCommand: String, deviceTestResult: String, exactness: String,
        receiptSHA256: String
    ) {
        self.kernel = kernel
        self.chip = chip
        self.osMajor = osMajor
        self.modelTypes = modelTypes
        self.verdict = verdict
        self.deviceTestCommand = deviceTestCommand
        self.deviceTestResult = deviceTestResult
        self.exactness = exactness
        self.receiptSHA256 = receiptSHA256
    }
}

public struct NAXProofLedgerDocument: Codable, Equatable, Sendable {
    public let schema: Int
    public let records: [NAXProofRecord]

    public init(schema: Int = NAXKernelEnablement.ledgerSchemaVersion, records: [NAXProofRecord]) {
        self.schema = schema
        self.records = records
    }
}

public struct NAXValidatedProof: Equatable, Sendable, Codable {
    public let kernel: NAXKernel
    public let chip: NAXChip
    public let osMajor: Int
    public let modelTypes: [String]
    public let deviceTestCommand: String
    public let receiptSHA256: String
}

/// A loaded and validated proof ledger. Invalid records are kept out of
/// `proofs`; their reasons are in `issues`. Any parse or schema error yields an
/// empty ledger, which falls back on every kernel.
public struct NAXProofLedger: Equatable, Sendable {
    public let proofs: [NAXValidatedProof]
    public let issues: [String]
    public let error: String?

    public init(proofs: [NAXValidatedProof], issues: [String] = [], error: String? = nil) {
        self.proofs = proofs
        self.issues = issues
        self.error = error
    }

    public static let empty = NAXProofLedger(proofs: [])
    public static let missingPath = NAXProofLedger(
        proofs: [], error: "\(NAXKernelEnablement.ledgerEnvironmentKey) is not set")

    public static func load(path: String) -> NAXProofLedger {
        guard let data = FileManager.default.contents(atPath: path) else {
            return NAXProofLedger(proofs: [], error: "ledger is not readable at \(path)")
        }
        return parse(data)
    }

    public static func parse(_ data: Data) -> NAXProofLedger {
        let document: NAXProofLedgerDocument
        do {
            document = try JSONDecoder().decode(NAXProofLedgerDocument.self, from: data)
        } catch {
            return NAXProofLedger(proofs: [], error: "ledger JSON is invalid: \(error)")
        }
        guard document.schema == NAXKernelEnablement.ledgerSchemaVersion else {
            return NAXProofLedger(
                proofs: [],
                error:
                    "unsupported ledger schema \(document.schema) (expected \(NAXKernelEnablement.ledgerSchemaVersion))"
            )
        }
        var validated: [NAXValidatedProof] = []
        var issues: [String] = []
        var keys: [String: Int] = [:]
        for (index, record) in document.records.enumerated() {
            switch validate(record) {
            case .failure(let reason):
                issues.append("record \(index): \(reason)")
            case .success(let proof):
                let key = "\(proof.kernel.rawValue)|\(proof.chip.architecture)|\(proof.osMajor)"
                keys[key, default: 0] += 1
                validated.append(proof)
            }
        }
        let duplicates = Set(keys.filter { $0.value > 1 }.map(\.key))
        if !duplicates.isEmpty {
            issues.append(
                "duplicate proof records for \(duplicates.sorted().joined(separator: ", ")); duplicates are ignored"
            )
            validated.removeAll { proof in
                duplicates.contains(
                    "\(proof.kernel.rawValue)|\(proof.chip.architecture)|\(proof.osMajor)")
            }
        }
        return NAXProofLedger(proofs: validated, issues: issues, error: nil)
    }

    private enum ValidationResult {
        case success(NAXValidatedProof)
        case failure(String)
    }

    private static func validate(_ record: NAXProofRecord) -> ValidationResult {
        guard let kernel = NAXKernel(rawValue: record.kernel) else {
            return .failure("unknown kernel \(record.kernel)")
        }
        let chip = NAXChip(architecture: record.chip)
        guard chip.isKnown else {
            return .failure("unknown chip architecture \(record.chip)")
        }
        guard (14 ... 99).contains(record.osMajor) else {
            return .failure("invalid osMajor \(record.osMajor)")
        }
        let descriptor = kernel.descriptor
        guard !record.modelTypes.isEmpty else {
            return .failure("modelTypes is empty")
        }
        let uniqueModels = Set(record.modelTypes)
        guard uniqueModels.count == record.modelTypes.count else {
            return .failure("modelTypes contains duplicates")
        }
        for modelType in record.modelTypes
        where modelType.trimmingCharacters(in: .whitespaces).isEmpty {
            return .failure("modelTypes contains an empty value")
        }
        let scope = Set(descriptor.modelScopes)
        guard uniqueModels == scope else {
            return .failure(
                "modelTypes \(record.modelTypes) must equal the full \(kernel.rawValue) scope \(descriptor.modelScopes)"
            )
        }
        guard record.verdict == "qualified" else {
            return .failure("verdict is \(record.verdict), not qualified")
        }
        guard !record.deviceTestCommand.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else {
            return .failure("deviceTestCommand is empty")
        }
        guard record.deviceTestResult == "pass" else {
            return .failure("deviceTestResult is \(record.deviceTestResult), not pass")
        }
        guard !record.exactness.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return .failure("exactness evidence is empty")
        }
        let hex = Set("0123456789abcdef")
        guard record.receiptSHA256.count == 64,
            record.receiptSHA256.allSatisfy({ hex.contains($0) })
        else {
            return .failure("receiptSHA256 must be 64 lowercase hex characters")
        }
        return .success(
            NAXValidatedProof(
                kernel: kernel, chip: chip, osMajor: record.osMajor,
                modelTypes: record.modelTypes,
                deviceTestCommand: record.deviceTestCommand,
                receiptSHA256: record.receiptSHA256))
    }

    /// The qualified proof for this exact kernel, chip architecture, OS major
    /// and optional model type. Only the architecture's own record counts: a
    /// proof for another variant or generation does not cover this chip.
    public func proof(
        for kernel: NAXKernel, chip: NAXChip, osMajor: Int, modelType: String? = nil
    ) -> NAXValidatedProof? {
        guard chip.isKnown else { return nil }
        guard
            let match = proofs.first(where: {
                $0.kernel == kernel && $0.chip.family == chip.family && $0.osMajor == osMajor
            })
        else { return nil }
        if let modelType {
            guard match.modelTypes.contains(modelType) else { return nil }
        } else {
            guard Set(match.modelTypes).isSuperset(of: Set(kernel.descriptor.modelScopes)) else {
                return nil
            }
        }
        return match
    }

    /// Proofs for this kernel and chip on another OS major, for diagnostics.
    public func otherOSProofs(for kernel: NAXKernel, chip: NAXChip, osMajor: Int) -> [Int] {
        guard chip.isKnown else { return [] }
        return proofs.filter {
            $0.kernel == kernel && $0.chip.family == chip.family && $0.osMajor != osMajor
        }.map(\.osMajor)
    }
}

public struct NAXResolution: Equatable, Sendable, Codable {
    public enum Outcome: String, Codable, Sendable {
        case enabledByProof
        case parentDefault
        case parentFallback
    }

    public let kernel: NAXKernel
    public let outcome: Outcome
    public let reason: String
    public let proofFound: Bool

    public var effectiveEnabled: Bool { outcome != .parentFallback }

    public init(kernel: NAXKernel, outcome: Outcome, reason: String, proofFound: Bool) {
        self.kernel = kernel
        self.outcome = outcome
        self.reason = reason
        self.proofFound = proofFound
    }
}

extension NAXKernelEnablement {
    /// Pure decision for the probe and tests. No process state is read.
    public static func resolve(
        kernel: NAXKernel, host: NAXHostFacts, environment: [String: String],
        ledger: NAXProofLedger, modelType: String? = nil, hardwareAvailable: Bool = true
    ) -> NAXResolution {
        let enforcing = enforcing(environment: environment)
        let descriptor = kernel.descriptor
        let proof = ledger.proof(
            for: kernel, chip: host.chip, osMajor: host.osMajor, modelType: modelType)
        let parentSwitch = descriptor.parentSwitchEnabled(environment: environment)
        let switchKey = descriptor.enableSwitch ?? "parent switch"
        guard enforcing else {
            guard hardwareAvailable else {
                return NAXResolution(
                    kernel: kernel, outcome: .parentFallback, reason: "hardware NAX is unavailable",
                    proofFound: proof != nil)
            }
            guard parentSwitch else {
                return NAXResolution(
                    kernel: kernel, outcome: .parentFallback,
                    reason: "\(switchKey) disables the parent kernel; parent path",
                    proofFound: proof != nil)
            }
            return NAXResolution(
                kernel: kernel, outcome: .parentDefault,
                reason:
                    "\(enforcementEnvironmentKey) is unset or not 1: parent \(descriptor.parentPath) predicate decides",
                proofFound: proof != nil)
        }
        guard hardwareAvailable else {
            return NAXResolution(
                kernel: kernel, outcome: .parentFallback, reason: "hardware NAX is unavailable",
                proofFound: proof != nil)
        }
        guard parentSwitch else {
            return NAXResolution(
                kernel: kernel, outcome: .parentFallback,
                reason: "\(switchKey) disables the parent kernel; parent path",
                proofFound: proof != nil)
        }
        guard host.chip.isKnown else {
            return NAXResolution(
                kernel: kernel, outcome: .parentFallback,
                reason: "unknown chip architecture \(host.architecture); parent path",
                proofFound: false)
        }
        if let proof {
            return NAXResolution(
                kernel: kernel, outcome: .enabledByProof,
                reason:
                    "qualified proof \(proof.receiptSHA256.prefix(12)) for \(host.chip.family ?? "") macOS \(host.osMajor)",
                proofFound: true)
        }
        let otherOS = ledger.otherOSProofs(for: kernel, chip: host.chip, osMajor: host.osMajor)
            .sorted()
        if !otherOS.isEmpty {
            return NAXResolution(
                kernel: kernel, outcome: .parentFallback,
                reason:
                    "no proof for macOS \(host.osMajor); proofs exist only for macOS \(otherOS.map(String.init).joined(separator: ",")); parent path",
                proofFound: false)
        }
        return NAXResolution(
            kernel: kernel, outcome: .parentFallback,
            reason:
                "no qualification proof for \(kernel.rawValue) on \(host.chip.family ?? "unknown") macOS \(host.osMajor); parent path",
            proofFound: false)
    }
}
