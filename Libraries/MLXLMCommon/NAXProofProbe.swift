// Copyright © 2026 Eigen Labs.
// SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX

public struct NAXProbeKernelRow: Codable, Equatable, Sendable {
    public let kernel: String
    public let modelScopes: [String]
    public let environmentSwitches: [String]
    public let parentPath: String
    public let parentDefault: String
    public let outcome: NAXResolution.Outcome
    public let effectiveEnabled: Bool
    public let proofFound: Bool
    public let reason: String
}

public struct NAXProbeReport: Codable, Equatable, Sendable {
    public let schema: Int
    public let probeVersion: String
    public let enforcing: Bool
    public let host: NAXHostFacts
    public let hardwareAvailable: Bool
    public let ledgerError: String?
    public let ledgerIssues: [String]
    public let proofCount: Int
    public let kernels: [NAXProbeKernelRow]
}

public struct NAXLedgerValidationReport: Codable, Equatable, Sendable {
    public let schema: Int
    public let valid: Bool
    public let proofCount: Int
    public let error: String?
    public let issues: [String]
}

public enum NAXProofProbe {
    public static let probeVersion = "1"
    public static let reportSchema = 1

    public static func report(
        host: NAXHostFacts, environment: [String: String], ledger: NAXProofLedger,
        hardwareAvailable: Bool = true, modelType: String? = nil
    ) -> NAXProbeReport {
        let rows = NAXKernel.allCases.map { kernel -> NAXProbeKernelRow in
            let descriptor = kernel.descriptor
            let resolution = NAXKernelEnablement.resolve(
                kernel: kernel, host: host, environment: environment, ledger: ledger,
                modelType: modelType, hardwareAvailable: hardwareAvailable)
            return NAXProbeKernelRow(
                kernel: kernel.rawValue, modelScopes: descriptor.modelScopes,
                environmentSwitches: descriptor.environmentSwitches,
                parentPath: descriptor.parentPath, parentDefault: descriptor.parentDefault.rawValue,
                outcome: resolution.outcome, effectiveEnabled: resolution.effectiveEnabled,
                proofFound: resolution.proofFound, reason: resolution.reason)
        }
        return NAXProbeReport(
            schema: reportSchema, probeVersion: probeVersion,
            enforcing: NAXKernelEnablement.enforcing(environment: environment),
            host: host, hardwareAvailable: hardwareAvailable,
            ledgerError: ledger.error, ledgerIssues: ledger.issues, proofCount: ledger.proofs.count,
            kernels: rows)
    }

    /// Kernels without a qualified proof for this exact chip and OS major.
    public static func missingProofs(
        host: NAXHostFacts, ledger: NAXProofLedger, modelType: String? = nil
    ) -> [NAXKernel] {
        NAXKernel.allCases.filter {
            ledger.proof(for: $0, chip: host.chip, osMajor: host.osMajor, modelType: modelType)
                == nil
        }
    }

    /// A ledger skeleton for the host chip. Every record starts unqualified so
    /// copying it to a ledger without filling in evidence cannot enable a path.
    public static func templateLedger(host: NAXHostFacts) -> NAXProofLedgerDocument {
        let chip = host.architecture
        return NAXProofLedgerDocument(
            schema: NAXKernelEnablement.ledgerSchemaVersion,
            records: NAXKernel.allCases.map { kernel in
                NAXProofRecord(
                    kernel: kernel.rawValue, chip: chip, osMajor: host.osMajor,
                    modelTypes: kernel.descriptor.modelScopes, verdict: "unqualified",
                    deviceTestCommand: "", deviceTestResult: "UNRUN", exactness: "",
                    receiptSHA256: String(repeating: "0", count: 64))
            })
    }

    public static func validateLedger(path: String) -> NAXLedgerValidationReport {
        let ledger = NAXProofLedger.load(path: path)
        return NAXLedgerValidationReport(
            schema: reportSchema, valid: ledger.error == nil && ledger.issues.isEmpty,
            proofCount: ledger.proofs.count, error: ledger.error, issues: ledger.issues)
    }

    public static var liveHost: NAXHostFacts { NAXHostFacts.live }

    public static var liveHardwareAvailable: Bool {
        #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        return GPU.gemma4ExpertQMMDiagnostics().naxAvailable
        #else
        return false
        #endif
    }
}

public enum NAXProofProbeCLI {
    public struct Options: Equatable, Sendable {
        public var offline = false
        public var architecture: String?
        public var osMajor: Int?
        public var ledgerPath: String?
        public var hardwareAvailable = true
        public var template = false
        public var validateLedger = false
        public var requireProof = false
        public var outputPath: String?
        public var modelType: String?
        public var help = false
    }

    public static let helpText = """
        nax-proof-probe — M5/NAX per-chip kernel enablement proof probe

        Usage:
          nax-proof-probe [options]

        Default reads the live GPU architecture, macOS major and NAX availability,
        loads the ledger at DARKBLOOM_NAX_PROOF_LEDGER (or --ledger) and prints a
        JSON report of every registered NAX kernel's resolved enablement.
        Hardware probe runs on M5 belong to an assigned T3-HW lane.

        Options:
          --offline                 Do not query the live GPU; requires --architecture and --os-major
          --architecture <arch>     GPU architecture, e.g. applegpu_g17d
          --os-major <n>            macOS major version, e.g. 27
          --no-nax                  Report hardware NAX unavailable (offline reports)
          --ledger <path>           Proof ledger JSON (default: DARKBLOOM_NAX_PROOF_LEDGER)
          --model-type <type>       Require proofs that cover this model type
          --validate-ledger         Validate the ledger and report issues (exit 1 if invalid)
          --template                Print an unqualified ledger skeleton for the host chip
          --require-proof           Exit 1 unless enforcement is on and every kernel has a proof
          --output <path>           Also write the JSON report to this path
          --help                    Show this help
        """

    public static func parse(_ arguments: [String]) -> Options? {
        var options = Options()
        var index = 0
        func nextValue(_ flag: String) -> String? {
            guard index + 1 < arguments.count else { return nil }
            index += 1
            return arguments[index]
        }
        while index < arguments.count {
            let argument = arguments[index]
            switch argument {
            case "--offline": options.offline = true
            case "--architecture":
                guard let value = nextValue(argument) else { return nil }
                options.architecture = value
            case "--os-major":
                guard let value = nextValue(argument), let number = Int(value) else { return nil }
                options.osMajor = number
            case "--no-nax": options.hardwareAvailable = false
            case "--ledger":
                guard let value = nextValue(argument) else { return nil }
                options.ledgerPath = value
            case "--model-type":
                guard let value = nextValue(argument) else { return nil }
                options.modelType = value
            case "--validate-ledger": options.validateLedger = true
            case "--template": options.template = true
            case "--require-proof": options.requireProof = true
            case "--output":
                guard let value = nextValue(argument) else { return nil }
                options.outputPath = value
            case "--help", "-h": options.help = true
            default: return nil
            }
            index += 1
        }
        if options.offline, options.architecture == nil || options.osMajor == nil { return nil }
        return options
    }

    public static func run(
        arguments: [String], environment: [String: String] = ProcessInfo.processInfo.environment,
        emitData: ((Data) -> Void)? = nil
    ) -> Int32 {
        guard let options = parse(arguments) else {
            standardError("nax-proof-probe: invalid arguments\n\(helpText)\n")
            return 2
        }
        if options.help {
            print(helpText)
            return 0
        }
        if options.requireProof && (options.template || options.validateLedger) {
            standardError(
                "nax-proof-probe: --require-proof cannot be combined with --template or --validate-ledger\n"
            )
            return 2
        }
        let ledgerPath =
            options.ledgerPath
            ?? environment[NAXKernelEnablement.ledgerEnvironmentKey]
        if options.validateLedger {
            guard let ledgerPath else {
                standardError(
                    "nax-proof-probe: --validate-ledger needs --ledger or \(NAXKernelEnablement.ledgerEnvironmentKey)\n"
                )
                return 2
            }
            let validation = NAXProofProbe.validateLedger(path: ledgerPath)
            writeJSON(validation, to: options.outputPath, emitData: emitData)
            return validation.valid ? 0 : 1
        }
        let host: NAXHostFacts
        let hardwareAvailable: Bool
        if options.offline {
            host = NAXHostFacts(
                architecture: options.architecture ?? "", osMajor: options.osMajor ?? 0)
            hardwareAvailable = options.hardwareAvailable
        } else {
            host = NAXProofProbe.liveHost
            hardwareAvailable = NAXProofProbe.liveHardwareAvailable
        }
        let ledger: NAXProofLedger
        if options.template {
            guard host.chip.isKnown else {
                standardError("nax-proof-probe: unknown chip architecture \(host.architecture)\n")
                return 2
            }
            writeJSON(
                NAXProofProbe.templateLedger(host: host), to: options.outputPath, emitData: emitData
            )
            return 0
        }
        if let ledgerPath,
            !ledgerPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            ledger = NAXProofLedger.load(path: ledgerPath)
        } else {
            ledger = .missingPath
        }
        let report = NAXProofProbe.report(
            host: host, environment: environment, ledger: ledger,
            hardwareAvailable: hardwareAvailable, modelType: options.modelType)
        writeJSON(report, to: options.outputPath, emitData: emitData)
        if options.requireProof {
            guard report.enforcing else {
                standardError(
                    "nax-proof-probe: enforcement is off (\(NAXKernelEnablement.enforcementEnvironmentKey) != 1)\n"
                )
                return 1
            }
            guard host.chip.isKnown else {
                standardError("nax-proof-probe: unknown chip architecture \(host.architecture)\n")
                return 1
            }
            guard hardwareAvailable else {
                standardError("nax-proof-probe: hardware NAX is unavailable\n")
                return 1
            }
            let missing = NAXProofProbe.missingProofs(
                host: host, ledger: ledger, modelType: options.modelType)
            if !missing.isEmpty || ledger.error != nil || !ledger.issues.isEmpty {
                standardError(
                    "nax-proof-probe: missing proof for \(missing.map(\.rawValue).joined(separator: ", "))\n"
                        + (ledger.error.map { "ledger error: \($0)\n" } ?? "")
                        + (ledger.issues.isEmpty
                            ? "" : "ledger issues: \(ledger.issues.joined(separator: "; "))\n"))
                return 1
            }
        }
        return 0
    }

    private static func writeJSON<T: Encodable>(
        _ value: T, to path: String?, emitData: ((Data) -> Void)?
    ) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = (try? encoder.encode(value)) ?? Data()
        if let path {
            do {
                try data.write(to: URL(fileURLWithPath: path))
            } catch {
                standardError("nax-proof-probe: cannot write \(path): \(error)\n")
            }
        }
        if let emitData {
            emitData(data)
        } else {
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write(Data("\n".utf8))
        }
    }

    private static func standardError(_ text: String) {
        FileHandle.standardError.write(Data(text.utf8))
    }
}
