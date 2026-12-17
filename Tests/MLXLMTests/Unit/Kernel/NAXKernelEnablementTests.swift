import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite("NAX per-chip kernel enablement proof system")
    struct NAXKernelEnablementTests {
        static let chipD = "applegpu_g17d"
        static let hostD = NAXHostFacts(architecture: chipD, osMajor: 27)
        static let receipt = String(repeating: "a", count: 64)

        static func record(
            kernel: NAXKernel = .qwen4QSANAX, chip: String = chipD, osMajor: Int = 27,
            modelTypes: [String] = ["qwen4_moe"], verdict: String = "qualified",
            command: String = "xcodebuild test -only-testing:MLXLMTests/DeviceTests",
            result: String = "pass", exactness: String = "tokens equal 4/4 cases",
            sha: String = receipt
        ) -> NAXProofRecord {
            NAXProofRecord(
                kernel: kernel.rawValue, chip: chip, osMajor: osMajor, modelTypes: modelTypes,
                verdict: verdict, deviceTestCommand: command, deviceTestResult: result,
                exactness: exactness, receiptSHA256: sha)
        }

        static func ledger(_ records: [NAXProofRecord]) -> NAXProofLedger {
            let document = NAXProofLedgerDocument(records: records)
            let data = try! JSONEncoder().encode(document)
            return NAXProofLedger.parse(data)
        }

        // MARK: Chip identity

        @Test func parsesAppleGPUArchitecturePerVariant() throws {
            let chip = NAXChip(architecture: "  AppleGPU_G17D\n")
            #expect(chip.architecture == "applegpu_g17d")
            #expect(chip.family == "g17d")
            #expect(chip.generation == 17)
            #expect(chip.variant == "d")
            #expect(chip.isKnown)
            #expect(NAXChip(architecture: "applegpu_g17c").family == "g17c")
            #expect(
                NAXChip(architecture: "applegpu_g17d").family
                    != NAXChip(architecture: "applegpu_g17c").family)
        }

        @Test(
            arguments: [
                "", "applegpu", "applegpu_g", "applegpu_g17", "applegpu_g1234d",
                "applegpu_g17d2", "applegpu_g17D-extra", "applegpux_g17d", "g17d",
                "Apple M5 Ultra",
            ])
        func rejectsUnknownArchitecture(architecture: String) {
            let chip = NAXChip(architecture: architecture)
            #expect(!chip.isKnown)
            #expect(chip.family == nil)
            #expect(chip.generation == nil)
        }

        // MARK: Ledger validation

        @Test func validRecordCoversOnlyItsExactChipAndOS() throws {
            let ledger = Self.ledger([Self.record()])
            #expect(ledger.error == nil)
            #expect(ledger.issues.isEmpty)
            #expect(ledger.proofs.count == 1)
            #expect(
                ledger.proof(
                    for: .qwen4QSANAX, chip: NAXChip(architecture: Self.chipD), osMajor: 27) != nil)
            #expect(
                ledger.proof(
                    for: .qwen4QSANAX, chip: NAXChip(architecture: "applegpu_g17c"), osMajor: 27)
                    == nil)
            #expect(
                ledger.proof(
                    for: .qwen4QSANAX, chip: NAXChip(architecture: "applegpu_g16d"), osMajor: 27)
                    == nil)
            #expect(
                ledger.proof(
                    for: .qwen4QSANAX, chip: NAXChip(architecture: Self.chipD), osMajor: 26) == nil)
            #expect(
                ledger.proof(
                    for: .gemma4RowMappedNAX, chip: NAXChip(architecture: Self.chipD), osMajor: 27)
                    == nil)
            #expect(
                ledger.proof(
                    for: .qwen4QSANAX, chip: NAXChip(architecture: Self.chipD), osMajor: 27,
                    modelType: "qwen4_moe") != nil)
            #expect(
                ledger.proof(
                    for: .qwen4QSANAX, chip: NAXChip(architecture: Self.chipD), osMajor: 27,
                    modelType: "gemma4_text") == nil)
        }

        @Test func malformedJSONAndWrongSchemaFailClosed() {
            let garbage = NAXProofLedger.parse(Data("not json".utf8))
            #expect(garbage.proofs.isEmpty)
            #expect(garbage.error != nil)

            let wrongSchema = NAXProofLedgerDocument(schema: 2, records: [Self.record()])
            let decoded = NAXProofLedger.parse(try! JSONEncoder().encode(wrongSchema))
            #expect(decoded.proofs.isEmpty)
            #expect(decoded.error?.contains("schema") == true)
        }

        @Test func invalidRecordsAreRejectedIndividually() {
            let invalid: [(String, NAXProofRecord)] = [
                ("unknown kernel", Self.record(kernel: .qwen4QSANAX).withKernel("unknown")),
                ("unknown chip", Self.record(chip: "applegpu_g17")),
                ("bad os", Self.record(osMajor: 0)),
                ("empty models", Self.record(modelTypes: [])),
                ("duplicate models", Self.record(modelTypes: ["qwen4_moe", "qwen4_moe"])),
                ("out of scope model", Self.record(modelTypes: ["gemma4_text"])),
                ("unqualified", Self.record(verdict: "unqualified")),
                ("empty command", Self.record(command: "  ")),
                ("failed test", Self.record(result: "fail")),
                ("empty exactness", Self.record(exactness: "\n")),
                ("short sha", Self.record(sha: "abc")),
                ("uppercase sha", Self.record(sha: String(repeating: "A", count: 64))),
                ("non hex sha", Self.record(sha: String(repeating: "g", count: 64))),
            ]
            for (name, record) in invalid {
                let ledger = Self.ledger([record])
                #expect(ledger.error == nil, "\(name)")
                #expect(ledger.proofs.isEmpty, "\(name)")
                #expect(ledger.issues.count == 1, "\(name)")
            }
        }

        @Test func validRecordSurvivesAnInvalidSibling() {
            let ledger = Self.ledger([
                Self.record(kernel: .qwen4QSANAX),
                Self.record(kernel: .gemma4RowMappedNAX, chip: "bogus"),
            ])
            #expect(ledger.proofs.count == 1)
            #expect(ledger.issues.count == 1)
            #expect(
                ledger.proof(
                    for: .qwen4QSANAX, chip: NAXChip(architecture: Self.chipD), osMajor: 27) != nil)
        }

        @Test func duplicateRecordsAreDroppedTogether() {
            let ledger = Self.ledger([Self.record(), Self.record()])
            #expect(ledger.proofs.isEmpty)
            #expect(ledger.issues.contains { $0.contains("duplicate") })
        }

        @Test func templateRecordsCannotEnableAnyKernel() {
            let template = NAXProofProbe.templateLedger(host: Self.hostD)
            #expect(template.records.count == NAXKernel.allCases.count)
            let ledger = NAXProofLedger.parse(try! JSONEncoder().encode(template))
            #expect(ledger.error == nil)
            #expect(ledger.proofs.isEmpty)
            #expect(ledger.issues.count == NAXKernel.allCases.count)
        }

        // MARK: Enforcement resolution and exact parent rollback

        @Test(arguments: [nil, "", "0", "true", "TRUE", "yes", "on", " 1", "1 ", "2"] as [String?])
        func masterSwitchOffKeepsParentDecision(value: String?) throws {
            var environment: [String: String] = [:]
            if let value { environment[NAXKernelEnablement.enforcementEnvironmentKey] = value }
            #expect(!NAXKernelEnablement.enforcing(environment: environment))
            let ledger = Self.ledger([Self.record()])
            let resolution = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: environment, ledger: ledger)
            #expect(resolution.outcome == .parentDefault)
            #expect(resolution.effectiveEnabled)
            #expect(resolution.proofFound)
            let noHardware = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: environment, ledger: ledger,
                hardwareAvailable: false)
            #expect(noHardware.outcome == .parentFallback)
            #expect(!noHardware.effectiveEnabled)
        }

        @Test func enforcementOnRequiresExactChipProof() {
            let environment = [NAXKernelEnablement.enforcementEnvironmentKey: "1"]
            let ledger = Self.ledger([Self.record()])
            #expect(NAXKernelEnablement.enforcing(environment: environment))
            let enabled = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: environment, ledger: ledger)
            #expect(enabled.outcome == .enabledByProof)
            #expect(enabled.effectiveEnabled)

            let otherVariant = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX,
                host: NAXHostFacts(architecture: "applegpu_g17c", osMajor: 27),
                environment: environment, ledger: ledger)
            #expect(otherVariant.outcome == .parentFallback)
            #expect(!otherVariant.effectiveEnabled)

            let otherOS = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: NAXHostFacts(architecture: Self.chipD, osMajor: 26),
                environment: environment, ledger: ledger)
            #expect(otherOS.outcome == .parentFallback)
            #expect(otherOS.reason.contains("macOS 26"))

            let unknown = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX,
                host: NAXHostFacts(architecture: "Apple M5 Ultra", osMajor: 27),
                environment: environment, ledger: ledger)
            #expect(unknown.outcome == .parentFallback)
            #expect(unknown.reason.contains("unknown chip"))

            let otherKernel = NAXKernelEnablement.resolve(
                kernel: .gemma4RowMappedNAX, host: Self.hostD, environment: environment,
                ledger: ledger)
            #expect(otherKernel.outcome == .parentFallback)

            let noNAX = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: environment, ledger: ledger,
                hardwareAvailable: false)
            #expect(noNAX.outcome == .parentFallback)
            #expect(noNAX.reason.contains("hardware"))
        }

        @Test func modelTypeMustBeCoveredByTheProof() {
            let environment = [NAXKernelEnablement.enforcementEnvironmentKey: "1"]
            let ledger = Self.ledger([Self.record(modelTypes: ["qwen4_moe"])])
            let allowed = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: environment, ledger: ledger,
                modelType: "qwen4_moe")
            #expect(allowed.outcome == .enabledByProof)
            let refused = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: environment, ledger: ledger,
                modelType: "qwen4_moe_text")
            #expect(refused.outcome == .parentFallback)
        }

        @Test func missingLedgerFallsBack() {
            let environment = [NAXKernelEnablement.enforcementEnvironmentKey: "1"]
            let resolution = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: environment, ledger: .empty)
            #expect(resolution.outcome == .parentFallback)
            #expect(NAXProofLedger.missingPath.error != nil)
            #expect(NAXProofLedger.load(path: "/nonexistent/nax-ledger.json").proofs.isEmpty)
        }

        @Test func liveProofGateIsOffWithoutTheEnvironmentSwitch() {
            if !NAXKernelEnablement.enforcedInProcess {
                for kernel in NAXKernel.allCases {
                    #expect(NAXKernelEnablement.provenForHost(kernel))
                }
            }
        }

        // MARK: Registry and probe

        @Test func registryIsUniqueAndScoped() {
            let rawValues = NAXKernel.allCases.map(\.rawValue)
            #expect(Set(rawValues).count == rawValues.count)
            #expect(rawValues.contains("qwen4_qsa_nax"))
            #expect(rawValues.contains("gemma4_row_mapped_nax"))
            for kernel in NAXKernel.allCases {
                let descriptor = kernel.descriptor
                #expect(descriptor.kernel == kernel)
                #expect(!descriptor.modelScopes.isEmpty)
                #expect(!descriptor.parentPath.isEmpty)
            }
        }

        @Test func probeReportsEveryKernelAndProofState() {
            let environment = [NAXKernelEnablement.enforcementEnvironmentKey: "1"]
            let ledger = Self.ledger([
                Self.record(kernel: .qwen4QSANAX),
                Self.record(kernel: .gemma4RowMappedNAX, modelTypes: ["gemma4_text"]),
            ])
            let report = NAXProofProbe.report(
                host: Self.hostD, environment: environment, ledger: ledger, hardwareAvailable: true)
            #expect(report.enforcing)
            #expect(report.kernels.count == NAXKernel.allCases.count)
            #expect(report.proofCount == 2)
            let enabled = report.kernels.filter { $0.outcome == .enabledByProof }
            #expect(Set(enabled.map(\.kernel)) == ["qwen4_qsa_nax", "gemma4_row_mapped_nax"])
            #expect(
                report.kernels.filter { $0.outcome == .parentFallback }.count == NAXKernel.allCases
                    .count - 2)
            let missing = NAXProofProbe.missingProofs(host: Self.hostD, ledger: ledger)
            #expect(missing.count == NAXKernel.allCases.count - 2)
            #expect(!missing.contains(.qwen4QSANAX))
        }

        @Test func probeCLIParsesOfflineModeAndRejectsPartialOffline() {
            let options = NAXProofProbeCLI.parse([
                "--offline", "--architecture", Self.chipD, "--os-major", "27", "--no-nax",
                "--require-proof", "--output", "/tmp/report.json",
            ])
            #expect(options?.offline == true)
            #expect(options?.architecture == Self.chipD)
            #expect(options?.osMajor == 27)
            #expect(options?.hardwareAvailable == false)
            #expect(options?.requireProof == true)
            #expect(options?.outputPath == "/tmp/report.json")
            #expect(NAXProofProbeCLI.parse(["--offline"]) == nil)
            #expect(NAXProofProbeCLI.parse(["--os-major", "x"]) == nil)
            #expect(NAXProofProbeCLI.parse(["--unknown"]) == nil)
        }
    }
}

extension NAXProofRecord {
    fileprivate func withKernel(_ kernel: String) -> NAXProofRecord {
        NAXProofRecord(
            kernel: kernel, chip: chip, osMajor: osMajor, modelTypes: modelTypes, verdict: verdict,
            deviceTestCommand: deviceTestCommand, deviceTestResult: deviceTestResult,
            exactness: exactness, receiptSHA256: receiptSHA256)
    }
}
