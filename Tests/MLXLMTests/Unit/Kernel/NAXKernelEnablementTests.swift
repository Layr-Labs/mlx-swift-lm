import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite("NAX per-chip kernel enablement proof system")
    struct NAXKernelEnablementTests {
        static let chipD = "applegpu_g17d"
        static let hostD = NAXHostFacts(architecture: chipD, osMajor: 27)
        static let receipt = String(repeating: "a", count: 64)
        static let fullQwen4Scope = [
            "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text",
        ]
        static let enforcementOn = [NAXKernelEnablement.enforcementEnvironmentKey: "1"]

        static func record(
            kernel: NAXKernel = .qwen4QSANAX, chip: String = chipD, osMajor: Int = 27,
            modelTypes: [String]? = nil, verdict: String = "qualified",
            command: String = "xcodebuild test -only-testing:MLXLMTests/DeviceTests",
            result: String = "pass", exactness: String = "tokens equal 4/4 cases",
            sha: String = receipt
        ) -> NAXProofRecord {
            NAXProofRecord(
                kernel: kernel.rawValue, chip: chip, osMajor: osMajor,
                modelTypes: modelTypes ?? kernel.descriptor.modelScopes, verdict: verdict,
                deviceTestCommand: command, deviceTestResult: result, exactness: exactness,
                receiptSHA256: sha)
        }

        static func ledger(_ records: [NAXProofRecord]) -> NAXProofLedger {
            let document = NAXProofLedgerDocument(records: records)
            let data = try! JSONEncoder().encode(document)
            return NAXProofLedger.parse(data)
        }

        static func fullQualifiedLedger(host: NAXHostFacts) -> NAXProofLedgerDocument {
            var document = NAXProofProbe.templateLedger(host: host)
            document = NAXProofLedgerDocument(
                schema: document.schema,
                records: document.records.map { record in
                    NAXProofRecord(
                        kernel: record.kernel, chip: record.chip, osMajor: record.osMajor,
                        modelTypes: record.modelTypes, verdict: "qualified",
                        deviceTestCommand: "device test command", deviceTestResult: "pass",
                        exactness: "tokens equal", receiptSHA256: Self.receipt)
                })
            return document
        }

        static func temporaryFile(_ data: Data) throws -> URL {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(
                "nax-proof-test-\(UUID().uuidString).json")
            try data.write(to: url)
            return url
        }

        static var packageRoot: URL {
            var url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            while !FileManager.default.fileExists(
                atPath: url.appendingPathComponent("Package.swift").path)
            {
                url.deleteLastPathComponent()
            }
            return url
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
            for modelType in Self.fullQwen4Scope {
                #expect(
                    ledger.proof(
                        for: .qwen4QSANAX, chip: NAXChip(architecture: Self.chipD), osMajor: 27,
                        modelType: modelType) != nil)
            }
            #expect(
                ledger.proof(
                    for: .qwen4QSANAX, chip: NAXChip(architecture: Self.chipD), osMajor: 27,
                    modelType: "gemma4_text") == nil)
        }

        @Test func osMajorBoundsAre14Through99() {
            for valid in [14, 27, 99] {
                let ledger = Self.ledger([Self.record(osMajor: valid)])
                #expect(ledger.issues.isEmpty, "osMajor \(valid)")
                #expect(ledger.proofs.count == 1, "osMajor \(valid)")
            }
            for invalid in [-1, 0, 13, 100] {
                let ledger = Self.ledger([Self.record(osMajor: invalid)])
                #expect(ledger.issues.count == 1, "osMajor \(invalid)")
                #expect(ledger.proofs.isEmpty, "osMajor \(invalid)")
            }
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
                ("partial model scope", Self.record(modelTypes: ["qwen4_moe"])),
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

        @Test func parentKillAndOptInSwitchesAffectProbeEffectiveEnabled() {
            let proofLedger = Self.ledger([
                Self.record(kernel: .mimoV26NAXGather),
                Self.record(kernel: .mimoV26NAXAttention),
                Self.record(kernel: .qwen4QSANAX),
            ])
            // Enforcement off: opt-in MiMo gather is off while its switch is unset.
            let gatherDefault = NAXKernelEnablement.resolve(
                kernel: .mimoV26NAXGather, host: Self.hostD, environment: [:], ledger: proofLedger)
            #expect(gatherDefault.outcome == .parentFallback)
            #expect(!gatherDefault.effectiveEnabled)
            #expect(gatherDefault.reason.contains("DARKBLOOM_MIMO_V26_NAX_GATHER"))

            let gatherOn = NAXKernelEnablement.resolve(
                kernel: .mimoV26NAXGather, host: Self.hostD,
                environment: ["DARKBLOOM_MIMO_V26_NAX_GATHER": "1"], ledger: proofLedger)
            #expect(gatherOn.outcome == .parentDefault)
            #expect(gatherOn.effectiveEnabled)

            // MiMo attention is default on where NAX; an explicit 0 rolls back.
            let attentionDefault = NAXKernelEnablement.resolve(
                kernel: .mimoV26NAXAttention, host: Self.hostD, environment: [:],
                ledger: proofLedger)
            #expect(attentionDefault.outcome == .parentDefault)
            #expect(attentionDefault.effectiveEnabled)
            let attentionOff = NAXKernelEnablement.resolve(
                kernel: .mimoV26NAXAttention, host: Self.hostD,
                environment: ["DARKBLOOM_MIMO_V26_NAX_ATTENTION": "0"], ledger: proofLedger)
            #expect(attentionOff.outcome == .parentFallback)
            #expect(!attentionOff.effectiveEnabled)

            // Enforcement on: a proof cannot override a parent kill switch.
            var enforcedOff = Self.enforcementOn
            enforcedOff["DARKBLOOM_QWEN4_QSA_NAX"] = "off"
            let qsaOff = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: enforcedOff,
                ledger: proofLedger)
            #expect(qsaOff.proofFound)
            #expect(qsaOff.outcome == .parentFallback)
            #expect(!qsaOff.effectiveEnabled)
            var enforcedGather = Self.enforcementOn
            enforcedGather["DARKBLOOM_MIMO_V26_NAX_GATHER"] = "1"
            let gatherEnforced = NAXKernelEnablement.resolve(
                kernel: .mimoV26NAXGather, host: Self.hostD, environment: enforcedGather,
                ledger: proofLedger)
            #expect(gatherEnforced.outcome == .enabledByProof)
            let gatherProofOnly = NAXKernelEnablement.resolve(
                kernel: .mimoV26NAXGather, host: Self.hostD, environment: Self.enforcementOn,
                ledger: proofLedger)
            #expect(gatherProofOnly.outcome == .parentFallback)
            #expect(!gatherProofOnly.effectiveEnabled)
        }

        @Test func enforcementOnRequiresExactChipProof() {
            let ledger = Self.ledger([Self.record()])
            #expect(NAXKernelEnablement.enforcing(environment: Self.enforcementOn))
            let enabled = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: Self.enforcementOn,
                ledger: ledger)
            #expect(enabled.outcome == .enabledByProof)
            #expect(enabled.effectiveEnabled)

            let otherVariant = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX,
                host: NAXHostFacts(architecture: "applegpu_g17c", osMajor: 27),
                environment: Self.enforcementOn, ledger: ledger)
            #expect(otherVariant.outcome == .parentFallback)
            #expect(!otherVariant.effectiveEnabled)

            let otherOS = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: NAXHostFacts(architecture: Self.chipD, osMajor: 26),
                environment: Self.enforcementOn, ledger: ledger)
            #expect(otherOS.outcome == .parentFallback)
            #expect(otherOS.reason.contains("macOS 26"))

            let unknown = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX,
                host: NAXHostFacts(architecture: "Apple M5 Ultra", osMajor: 27),
                environment: Self.enforcementOn, ledger: ledger)
            #expect(unknown.outcome == .parentFallback)
            #expect(unknown.reason.contains("unknown chip"))

            let otherKernel = NAXKernelEnablement.resolve(
                kernel: .gemma4RowMappedNAX, host: Self.hostD, environment: Self.enforcementOn,
                ledger: ledger)
            #expect(otherKernel.outcome == .parentFallback)

            let noNAX = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: Self.enforcementOn,
                ledger: ledger, hardwareAvailable: false)
            #expect(noNAX.outcome == .parentFallback)
            #expect(noNAX.reason.contains("hardware"))
        }

        @Test func proofMustCoverTheFullKernelModelScope() {
            // Partial-scope records are rejected by validation.
            let partial = Self.ledger([Self.record(modelTypes: ["qwen4_moe"])])
            #expect(partial.proofs.isEmpty)
            #expect(partial.issues.contains { $0.contains("full qwen4_qsa_nax scope") })

            // Even a manually constructed partial proof cannot pass with nil modelType.
            let forged = NAXProofLedger(
                proofs: [
                    NAXValidatedProof(
                        kernel: .qwen4QSANAX, chip: NAXChip(architecture: Self.chipD), osMajor: 27,
                        modelTypes: ["qwen4_moe"], deviceTestCommand: "cmd",
                        receiptSHA256: Self.receipt)
                ])
            #expect(
                forged.proof(
                    for: .qwen4QSANAX, chip: NAXChip(architecture: Self.chipD), osMajor: 27) == nil)
            let forgedResolution = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: Self.enforcementOn,
                ledger: forged)
            #expect(forgedResolution.outcome == .parentFallback)

            // A full-scope proof covers every registered model type; explicit
            // modelType resolution accepts covered types and rejects others.
            let full = Self.ledger([Self.record()])
            for modelType in Self.fullQwen4Scope {
                let resolution = NAXKernelEnablement.resolve(
                    kernel: .qwen4QSANAX, host: Self.hostD, environment: Self.enforcementOn,
                    ledger: full, modelType: modelType)
                #expect(resolution.outcome == .enabledByProof, "\(modelType)")
            }
            let refused = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: Self.enforcementOn,
                ledger: full, modelType: "gemma4_text")
            #expect(refused.outcome == .parentFallback)
        }

        @Test func missingLedgerFallsBack() {
            let resolution = NAXKernelEnablement.resolve(
                kernel: .qwen4QSANAX, host: Self.hostD, environment: Self.enforcementOn,
                ledger: .empty)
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

        // MARK: Registry, dispatch witnesses and probe

        @Test func registryHasExactTwelveKernelsAndCorrectMetadata() {
            let rawValues = NAXKernel.allCases.map(\.rawValue)
            #expect(rawValues.count == 12)
            #expect(
                Set(rawValues)
                    == Set([
                        "qwen4_moe_prefill_nax_gateup", "qwen4_hc_prefill_nax", "qwen4_qsa_nax",
                        "qwen4_qsa_indexer_nax", "gemma4_row_mapped_nax", "glm5_next_nax",
                        "modelopt_dense_linear_nax", "modelopt_nvfp4_experts_nax",
                        "mimo_v26_nax_gather", "mimo_v26_nax_gate_up", "mimo_v26_nax_attention",
                        "nemotron_super_ssd_chunked_nax",
                    ]))
            for kernel in NAXKernel.allCases {
                let descriptor = kernel.descriptor
                #expect(descriptor.kernel == kernel)
                #expect(!descriptor.modelScopes.isEmpty)
                #expect(!descriptor.parentPath.isEmpty)
                let ledger = Self.ledger([Self.record(kernel: kernel)])
                #expect(ledger.proofs.count == 1, "\(kernel.rawValue)")
            }
            #expect(
                Set(NAXKernel.qwen4QSANAX.descriptor.modelScopes) == Set(Self.fullQwen4Scope))
            #expect(NAXKernel.mimoV26NAXGather.descriptor.modelScopes == ["mimo_v2_flash"])
            #expect(NAXKernel.mimoV26NAXAttention.descriptor.modelScopes == ["mimo_v2_flash"])
            #expect(NAXKernel.nemotronSuperSSDChunkedNAX.descriptor.modelScopes == ["nemotron_h"])
            #expect(NAXKernel.mimoV26NAXAttention.descriptor.parentDefault == .onWhereAvailable)
            #expect(NAXKernel.mimoV26NAXGather.descriptor.parentDefault == .offOptIn)
            #expect(NAXKernel.mimoV26NAXGateUp.descriptor.parentDefault == .offOptIn)
            #expect(
                NAXKernel.mimoV26NAXGateUp.descriptor.environmentSwitches.contains(
                    "DARKBLOOM_MIMO_V26_NAX_SWIGLU"))
            #expect(
                NAXKernel.mimoV26NAXGateUp.descriptor.environmentSwitches.contains(
                    "DARKBLOOM_MIMO_V26_NAX_ROW_MAP"))
            #expect(
                NAXKernel.nemotronSuperSSDChunkedNAX.descriptor.parentPath.contains("non-chunked"))
        }

        @Test func everyRegisteredKernelHasItsDispatchWitness() throws {
            let witnesses: [(NAXKernel, String, [String], Int)] = [
                (
                    .qwen4MoEPrefillNAXGateUp, "qwen4MoEPrefillNAXGateUp",
                    ["Libraries/MLXLMCommon/Qwen4ExpNAXGateUp.swift"], 1
                ),
                (
                    .qwen4HCPrefillNAX, "qwen4HCPrefillNAX",
                    ["Libraries/MLXLLM/Models/Qwen4ExpHCPrefillNax.swift"], 1
                ),
                (.qwen4QSANAX, "qwen4QSANAX", ["Libraries/MLXLLM/Models/Qwen4ExpQSANax.swift"], 1),
                (
                    .qwen4QSAIndexerNAX, "qwen4QSAIndexerNAX",
                    ["Libraries/MLXLLM/Models/Qwen4ExpQSAIndexerNax.swift"], 1
                ),
                (
                    .gemma4RowMappedNAX, "gemma4RowMappedNAX",
                    ["Libraries/MLXLMCommon/Gemma4RowMappedNAX.swift"], 1
                ),
                (
                    .glm5NextNAX, "glm5NextNAX",
                    ["Libraries/MLXLLM/Models/GLM5NextExecutionPolicy.swift"], 1
                ),
                (
                    .modelOptDenseLinearNAX, "modelOptDenseLinearNAX",
                    ["Libraries/MLXLMCommon/Quantization/ModelOptNAXDenseLinear.swift"], 1
                ),
                (
                    .modelOptNVFP4ExpertsNAX, "modelOptNVFP4ExpertsNAX",
                    ["Libraries/MLXLMCommon/Quantization/ModelOptNVFP4NAXExperts.swift"], 1
                ),
                (
                    .mimoV26NAXGather, "mimoV26NAXGather",
                    ["Libraries/MLXLMCommon/Models/MiMo/MiMoV26NAXGatherQMM.swift"], 1
                ),
                (
                    .mimoV26NAXGateUp, "mimoV26NAXGateUp",
                    ["Libraries/MLXLMCommon/Models/MiMo/MiMoV26NAXGateUp.swift"], 1
                ),
                (
                    .mimoV26NAXAttention, "mimoV26NAXAttention",
                    ["Libraries/MLXLMCommon/Models/MiMo/MiMoV26NAXAttention.swift"], 1
                ),
                (
                    .nemotronSuperSSDChunkedNAX, "nemotronSuperSSDChunkedNAX",
                    ["Libraries/MLXLLM/Models/NemotronSuperMambaPrefill.swift"], 2
                ),
            ]
            #expect(Set(witnesses.map { $0.0 }) == Set(NAXKernel.allCases))
            let root = Self.packageRoot
            for (kernel, caseName, files, minimumHits) in witnesses {
                let needle = "provenForHost(.\(caseName))"
                var hits = 0
                for file in files {
                    let source = try String(
                        contentsOf: root.appendingPathComponent(file), encoding: .utf8)
                    hits += source.components(separatedBy: needle).count - 1
                }
                #expect(hits >= minimumHits, "\(kernel.rawValue) witness in \(files)")
            }
        }

        @Test func probeReportsEveryKernelAndProofState() {
            let ledger = Self.ledger([
                Self.record(kernel: .qwen4QSANAX),
                Self.record(kernel: .gemma4RowMappedNAX),
            ])
            let report = NAXProofProbe.report(
                host: Self.hostD, environment: Self.enforcementOn, ledger: ledger,
                hardwareAvailable: true)
            #expect(report.enforcing)
            #expect(report.kernels.count == 12)
            #expect(report.proofCount == 2)
            let enabled = report.kernels.filter { $0.outcome == .enabledByProof }
            #expect(Set(enabled.map(\.kernel)) == ["qwen4_qsa_nax", "gemma4_row_mapped_nax"])
            #expect(
                report.kernels.filter { $0.outcome == .parentFallback }.count
                    == NAXKernel.allCases.count - 2)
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

        @Test func probeCLIRunExitsForRequireProofAndValidation() throws {
            let quiet: (Data) -> Void = { _ in }
            // require-proof cannot be combined with template/validate.
            #expect(
                NAXProofProbeCLI.run(
                    arguments: [
                        "--offline", "--architecture", Self.chipD, "--os-major", "27",
                        "--template", "--require-proof",
                    ], environment: [:], emitData: quiet) == 2)
            #expect(
                NAXProofProbeCLI.run(
                    arguments: ["--validate-ledger", "--ledger", "/tmp/definitely-missing.json"],
                    environment: Self.enforcementOn, emitData: quiet) == 1)
            // Enforcement off with hardware present still fails require-proof.
            #expect(
                NAXProofProbeCLI.run(
                    arguments: [
                        "--offline", "--architecture", Self.chipD, "--os-major", "27",
                        "--require-proof",
                    ], environment: [:], emitData: quiet) == 1)
            // Hardware unavailable fails require-proof even with full proof.
            let fullURL = try Self.temporaryFile(
                JSONEncoder().encode(Self.fullQualifiedLedger(host: Self.hostD)))
            defer { try? FileManager.default.removeItem(at: fullURL) }
            let fullEnv = [
                NAXKernelEnablement.enforcementEnvironmentKey: "1",
                NAXKernelEnablement.ledgerEnvironmentKey: fullURL.path,
            ]
            #expect(
                NAXProofProbeCLI.run(
                    arguments: [
                        "--offline", "--architecture", Self.chipD, "--os-major", "27", "--no-nax",
                        "--require-proof",
                    ], environment: fullEnv, emitData: quiet) == 1)
            // Full proof for this exact chip and OS passes require-proof.
            #expect(
                NAXProofProbeCLI.run(
                    arguments: [
                        "--offline", "--architecture", Self.chipD, "--os-major", "27",
                        "--require-proof",
                    ], environment: fullEnv, emitData: quiet) == 0)
            // Other variant fails require-proof.
            #expect(
                NAXProofProbeCLI.run(
                    arguments: [
                        "--offline", "--architecture", "applegpu_g17c", "--os-major", "27",
                        "--require-proof",
                    ], environment: fullEnv, emitData: quiet) == 1)
            // File-only validation never uses the live host path.
            let invalidURL = try Self.temporaryFile(Data("{}".utf8))
            defer { try? FileManager.default.removeItem(at: invalidURL) }
            #expect(
                NAXProofProbeCLI.run(
                    arguments: ["--validate-ledger", "--ledger", invalidURL.path],
                    environment: Self.enforcementOn, emitData: quiet) == 1)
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
