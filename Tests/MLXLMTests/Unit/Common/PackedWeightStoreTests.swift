import CryptoKit
import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    @Suite("Packed quantized weight store: format, residency and fallback")
    struct PackedWeightStoreTests {
        private let page = PackedWeightFormat.pageSize

        private func makeTemporaryDirectory() throws -> URL {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(
                "packed-weights-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            return url
        }

        private func bytes(_ count: Int, seed: UInt8 = 7) -> Data {
            Data((0 ..< count).map { UInt8(truncatingIfNeeded: Int($0) &* 31 &+ Int(seed)) })
        }

        private func payload(
            _ name: String, _ dtype: PackedDType, _ shape: [Int], seed: UInt8 = 7
        ) -> PackedTensorPayload {
            let elements = shape.reduce(1, *)
            return PackedTensorPayload(
                name: name, dtype: dtype, shape: shape,
                data: bytes(elements * dtype.byteWidth, seed: seed))
        }

        private func samplePayloads() -> [PackedTensorPayload] {
            [
                payload("model.layers.0.mlp.switch_mlp.down_proj.scales", .bfloat16, [8, 64, 4]),
                payload("model.embed_tokens.weight", .bfloat16, [128, 128]),
                payload("model.layers.0.mlp.switch_mlp.gate_up_proj.weight", .uint32, [8, 64, 32]),
                payload("model.norm.weight", .bfloat16, [64]),
                payload("lm_head.weight", .bfloat16, [256, 256]),
            ]
        }

        private func writeSample(to url: URL) throws -> PackedHeader {
            try PackedWeightWriter.write(
                to: url, modelType: "qwen4_moe_text", metadata: ["format": "mlx"],
                configDigest: "config-digest",
                sourceFiles: [
                    PackedSourceFile(name: "model.safetensors", byteCount: 4096, headerDigest: "h1")
                ],
                postBF16Conversion: true, payloads: samplePayloads())
        }

        private func writeRawPack(header: PackedHeader, payload: Data, to url: URL) throws {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            let headerData = try encoder.encode(header)
            let dataStart = PackedWeightFormat.align(
                PackedWeightFormat.prefixBytes + headerData.count, to: page)
            var file = Data(PackedWeightFormat.magic)
            var version = PackedWeightFormat.formatVersion.littleEndian
            var headerLength = UInt64(headerData.count).littleEndian
            withUnsafeBytes(of: &version) { file.append(contentsOf: $0) }
            withUnsafeBytes(of: &headerLength) { file.append(contentsOf: $0) }
            file.append(headerData)
            file.append(Data(count: dataStart - file.count))
            file.append(payload)
            file.append(Data(count: page - payload.count % page))
            try file.write(to: url)
        }

        // MARK: Writer / reader layout

        @Test func writerOrdersHotBeforeLazyAndPageAlignsEveryTensor() throws {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appendingPathComponent("model.wpack")
            let header = try writeSample(to: url)
            #expect(header.modelType == "qwen4_moe_text")
            #expect(header.tensors.count == 5)
            #expect(header.tensors.allSatisfy { $0.offset % page == 0 })

            let residencies = header.tensors.map(\.residency)
            let firstLazy = try #require(residencies.firstIndex(of: .lazy))
            #expect(residencies[..<firstLazy].allSatisfy { $0 == .hot })
            #expect(residencies[firstLazy...].allSatisfy { $0 == .lazy })
            #expect(
                header.tensors[firstLazy].name
                    == "model.layers.0.mlp.switch_mlp.down_proj.scales")

            let file = try PackedWeightFile(url: url)
            #expect(file.header == header)
            #expect(file.header.postBF16Conversion)
            #expect(file.layoutSummary.hotBytes == 32_768 + 131_072 + 128)
            #expect(file.layoutSummary.lazyBytes == 65_536 + 4_096)
            #expect(file.layoutSummary.hotTensorCount == 3)
            #expect(file.layoutSummary.lazyTensorCount == 2)
            #expect(file.dataStart % page == 0)

            for entry in header.tensors {
                let expected = bytes(entry.shape.reduce(1, *) * entry.dtype.byteWidth)
                let actual = try file.readData(for: entry)
                #expect(actual == expected, "\(entry.name)")
            }
        }

        @Test func mappingExposesPageAlignedPayloads() throws {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appendingPathComponent("model.wpack")
            let header = try writeSample(to: url)
            let file = try PackedWeightFile(url: url)
            let mapping = try file.map(applyResidencyAdvice: true)
            for entry in header.tensors {
                let pointer = mapping.pointer(for: entry, in: file)
                #expect(Int(bitPattern: pointer) % PackedWeightFormat.runtimePageSize == 0)
                let data = Data(bytes: pointer, count: entry.byteCount)
                #expect(
                    data == bytes(entry.shape.reduce(1, *) * entry.dtype.byteWidth),
                    "\(entry.name)")
            }
        }

        @Test func readerAndMappingKeepValidatedDescriptorAfterPathRemoval() throws {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appendingPathComponent("model.wpack")
            let header = try writeSample(to: url)
            let file = try PackedWeightFile(url: url)
            try FileManager.default.removeItem(at: url)
            for entry in header.tensors {
                let expected = bytes(entry.shape.reduce(1, *) * entry.dtype.byteWidth)
                #expect(try file.readData(for: entry) == expected, "\(entry.name)")
            }
            let mapping = try file.map(applyResidencyAdvice: false)
            let bank = try #require(
                header.tensors.first {
                    $0.name == "model.layers.0.mlp.switch_mlp.gate_up_proj.weight"
                })
            let pointer = mapping.pointer(for: bank, in: file)
            let mapped = Data(bytes: pointer, count: bank.byteCount)
            #expect(mapped == bytes(65_536))
        }

        // MARK: Checksums, verification and parity digest

        @Test func writerRecordsVerifiablePayloadAndCanonicalChecksums() throws {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appendingPathComponent("model.wpack")
            let header = try writeSample(to: url)
            let before = try Data(contentsOf: url)

            let report = try PackedWeightVerifier.verify(url: url, chunkSize: 1024)
            #expect(header.weightsDigest == report.weightsDigest)
            #expect(header.weightsDigest?.count == 64)
            #expect(report.tensorCount == 5)
            #expect(report.payloadBytes == 32_768 + 131_072 + 128 + 65_536 + 4_096)
            #expect(report.payloadBytes == header.tensors.reduce(0) { $0 + $1.byteCount })
            for entry in header.tensors {
                let expected = PackedWeightChecksum.hexDigest(
                    bytes(entry.shape.reduce(1, *) * entry.dtype.byteWidth))
                #expect(entry.payloadDigest == expected, "\(entry.name)")
            }

            // Verification streams read-only over the validated descriptor; it
            // leaves the pack bytes untouched even with an odd chunk size.
            let second = try PackedWeightVerifier.verify(url: url, chunkSize: 7001)
            #expect(second == report)
            #expect(try Data(contentsOf: url) == before)
        }

        @Test func canonicalWeightsDigestMatchesIndependentKnownAnswer() throws {
            typealias Entry = (
                name: String, dtype: PackedDType, shape: [Int], byteCount: Int,
                payloadDigest: String
            )
            let entries: [Entry] = [
                (
                    "model.norm.weight", .bfloat16, [4], 8,
                    String(repeating: "11", count: 32)
                ),
                ("lm_head.weight", .uint32, [2, 3], 24, String(repeating: "22", count: 32)),
                (
                    "model.embed_tokens.weight", .float16, [2, 2], 8,
                    String(repeating: "aa", count: 32)
                ),
            ]
            let expected = "958351cb47416de939ad97f3a2e1dcc776a8c2a019aeb74488841029ddbe0eeb"
            let digest = try PackedWeightChecksum.canonicalWeightsDigest(tensors: entries)
            #expect(digest == expected)
            #expect(
                try PackedWeightChecksum.canonicalWeightsDigest(tensors: Array(entries.reversed()))
                    == expected)
            #expect(
                PackedWeightChecksum.hexDigest(Data("abc".utf8))
                    == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            #expect(!PackedWeightChecksum.isValidHexDigest(String(repeating: "A", count: 64)))
            #expect(throws: PackedWeightFormatError.malformedChecksum("bad")) {
                _ = try PackedWeightChecksum.canonicalWeightsDigest(tensors: [
                    ("bad", .float16, [1], 2, "xyz")
                ])
            }
        }

        @Test func verifierDetectsPayloadAndHeaderTampering() throws {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appendingPathComponent("model.wpack")
            let header = try writeSample(to: url)
            let originalData = try Data(contentsOf: url)
            let file = try PackedWeightFile(url: url)

            let target = try #require(
                file.header.tensors.first { $0.name == "model.norm.weight" })
            var payloadTampered = originalData
            let payloadOffset = file.fileOffset(for: target) + 3
            payloadTampered[payloadOffset] ^= 0xff
            let payloadURL = directory.appendingPathComponent("payload-tampered.wpack")
            try payloadTampered.write(to: payloadURL)
            #expect(throws: PackedWeightFormatError.checksumMismatch(target.name)) {
                _ = try PackedWeightVerifier.verify(url: payloadURL)
            }

            // Padding between page-aligned tensors is not hashed.
            let paddingOffset = file.fileOffset(for: target) + target.byteCount + 1
            #expect(paddingOffset < file.dataStart + file.header.tensors.last!.offset)
            var paddingTampered = originalData
            paddingTampered[paddingOffset] ^= 0xff
            let paddingURL = directory.appendingPathComponent("padding-tampered.wpack")
            try paddingTampered.write(to: paddingURL)
            #expect(try PackedWeightVerifier.verify(url: paddingURL).tensorCount == 5)

            let weightsRange = try #require(
                originalData.range(of: Data("\"weightsDigest\":\"".utf8)))
            var weightsTampered = originalData
            let weightsIndex = weightsRange.upperBound
            weightsTampered[weightsIndex] =
                weightsTampered[weightsIndex] == UInt8(ascii: "0")
                ? UInt8(ascii: "1") : UInt8(ascii: "0")
            let weightsURL = directory.appendingPathComponent("weights-tampered.wpack")
            try weightsTampered.write(to: weightsURL)
            do {
                _ = try PackedWeightVerifier.verify(url: weightsURL)
                Issue.record("expected weights digest mismatch")
            } catch let error as PackedWeightFormatError {
                guard case .weightsDigestMismatch = error else {
                    Issue.record("unexpected error \(error)")
                    return
                }
            }

            let payloadRange = try #require(
                originalData.range(of: Data("\"payloadDigest\":\"".utf8)))
            var entryDigestTampered = originalData
            let digestIndex = payloadRange.upperBound
            entryDigestTampered[digestIndex] =
                entryDigestTampered[digestIndex] == UInt8(ascii: "0")
                ? UInt8(ascii: "1") : UInt8(ascii: "0")
            let entryDigestURL = directory.appendingPathComponent("entry-digest-tampered.wpack")
            try entryDigestTampered.write(to: entryDigestURL)
            #expect(
                throws: PackedWeightFormatError.checksumMismatch(
                    header.tensors[0].name)
            ) {
                _ = try PackedWeightVerifier.verify(url: entryDigestURL)
            }

            let badEntry = PackedTensorEntry(
                name: "a", dtype: .bfloat16, shape: [1], offset: 0, byteCount: 2,
                residency: .hot, payloadDigest: String(repeating: "A", count: 64))
            #expect(throws: PackedWeightFormatError.malformedChecksum("a")) {
                try PackedWeightValidator.validate(
                    header: .init(modelType: "qwen4_moe_text", tensors: [badEntry]),
                    fileSize: page * 2, dataStart: page)
            }
            let goodEntry = PackedTensorEntry(
                name: "a", dtype: .bfloat16, shape: [1], offset: 0, byteCount: 2,
                residency: .hot, payloadDigest: String(repeating: "a", count: 64))
            #expect(throws: PackedWeightFormatError.malformedChecksum("header weightsDigest")) {
                try PackedWeightValidator.validate(
                    header: .init(
                        modelType: "qwen4_moe_text", weightsDigest: "short", tensors: [goodEntry]),
                    fileSize: page * 2, dataStart: page)
            }
        }

        @Test func verifierRequiresChecksumsOnLegacyPacks() throws {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let entry = PackedTensorEntry(
                name: "model.norm.weight", dtype: .bfloat16, shape: [4], offset: 0, byteCount: 8,
                residency: .hot)
            let source = [
                PackedSourceFile(name: "model.safetensors", byteCount: 16, headerDigest: "h")
            ]
            let payload = Data([1, 2, 3, 4, 5, 6, 7, 8])

            let legacyHeader = PackedHeader(
                modelType: "qwen4_moe_text", configDigest: "cfg", sourceFiles: source,
                postBF16Conversion: true, tensors: [entry])
            let legacyURL = directory.appendingPathComponent("legacy.wpack")
            try writeRawPack(header: legacyHeader, payload: payload, to: legacyURL)
            let legacyFile = try PackedWeightFile(url: legacyURL)
            #expect(legacyFile.header.weightsDigest == nil)
            #expect(legacyFile.header.tensors[0].payloadDigest == nil)
            #expect(throws: PackedWeightFormatError.missingChecksum("header weights digest")) {
                _ = try PackedWeightVerifier.verify(url: legacyURL)
            }

            let manifestOnly = PackedHeader(
                modelType: "qwen4_moe_text", configDigest: "cfg", sourceFiles: source,
                postBF16Conversion: true,
                weightsDigest: String(repeating: "0", count: 64), tensors: [entry])
            let manifestURL = directory.appendingPathComponent("manifest-only.wpack")
            try writeRawPack(header: manifestOnly, payload: payload, to: manifestURL)
            #expect(throws: PackedWeightFormatError.missingChecksum("model.norm.weight")) {
                _ = try PackedWeightVerifier.verify(url: manifestURL)
            }
        }

        @Test func writerFailureLeavesNoPackAndVerifySurvivesPathRemoval() throws {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let source = [
                PackedSourceFile(name: "model.safetensors", byteCount: 4096, headerDigest: "h1")
            ]
            let failedURL = directory.appendingPathComponent("failed.wpack")
            let throwing = PackedTensorPayload(
                name: "model.norm.weight", dtype: .bfloat16, shape: [16], byteCount: 32
            ) { _ in
                throw PackedWeightFormatError.io("boom")
            }
            #expect(throws: PackedWeightFormatError.io("boom")) {
                _ = try PackedWeightWriter.write(
                    to: failedURL, modelType: "qwen4_moe_text", configDigest: "cfg",
                    sourceFiles: source, payloads: [throwing])
            }
            #expect(!FileManager.default.fileExists(atPath: failedURL.path))

            let shortURL = directory.appendingPathComponent("short.wpack")
            let short = PackedTensorPayload(
                name: "model.norm.weight", dtype: .bfloat16, shape: [16], byteCount: 32
            ) { sink in
                try sink.write(Data(count: 16))
            }
            #expect(throws: PackedWeightFormatError.payloadMismatch("model.norm.weight")) {
                _ = try PackedWeightWriter.write(
                    to: shortURL, modelType: "qwen4_moe_text", configDigest: "cfg",
                    sourceFiles: source, payloads: [short])
            }
            #expect(!FileManager.default.fileExists(atPath: shortURL.path))
            let leftovers = try FileManager.default.contentsOfDirectory(atPath: directory.path)
                .filter { $0.hasSuffix(".tmp") }
            #expect(leftovers.isEmpty)

            let url = directory.appendingPathComponent("model.wpack")
            let header = try writeSample(to: url)
            let file = try PackedWeightFile(url: url)
            try FileManager.default.removeItem(at: url)
            let report = try PackedWeightVerifier.verify(file: file, chunkSize: 2048)
            #expect(report.weightsDigest == header.weightsDigest)
        }

        // MARK: Validation and fallback

        @Test func readerRejectsCorruptHeadersAndTruncatedFiles() throws {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appendingPathComponent("model.wpack")
            _ = try writeSample(to: url)

            var magic = try Data(contentsOf: url)
            magic[0] = 0
            let badMagic = directory.appendingPathComponent("bad-magic.wpack")
            try magic.write(to: badMagic)
            #expect(throws: PackedWeightFormatError.invalidMagic) {
                _ = try PackedWeightFile(url: badMagic)
            }

            var version = try Data(contentsOf: url)
            version[8] = 2
            let badVersion = directory.appendingPathComponent("bad-version.wpack")
            try version.write(to: badVersion)
            #expect(throws: PackedWeightFormatError.unsupportedVersion(2)) {
                _ = try PackedWeightFile(url: badVersion)
            }

            let data = try Data(contentsOf: url)
            let truncated = directory.appendingPathComponent("truncated.wpack")
            try data.prefix(data.count - 4096).write(to: truncated)
            #expect(throws: (any Error).self) {
                _ = try PackedWeightFile(url: truncated)
            }
        }

        @Test func validatorRejectsBadInventories() {
            let good = PackedTensorEntry(
                name: "a", dtype: .bfloat16, shape: [16], offset: 0, byteCount: 32,
                residency: .hot)
            #expect(throws: PackedWeightFormatError.duplicateTensor("a")) {
                try PackedWeightValidator.validate(
                    header: .init(modelType: "qwen4_moe_text", tensors: [good, good]),
                    fileSize: page * 2, dataStart: page)
            }
            let unaligned = PackedTensorEntry(
                name: "a", dtype: .bfloat16, shape: [16], offset: 16, byteCount: 32,
                residency: .hot)
            #expect(throws: PackedWeightFormatError.unalignedTensor("a")) {
                try PackedWeightValidator.validate(
                    header: .init(modelType: "qwen4_moe_text", tensors: [unaligned]),
                    fileSize: page * 2, dataStart: page)
            }
            let wrongSize = PackedTensorEntry(
                name: "a", dtype: .bfloat16, shape: [16], offset: 0, byteCount: 34,
                residency: .hot)
            #expect(throws: PackedWeightFormatError.invalidTensor("a")) {
                try PackedWeightValidator.validate(
                    header: .init(modelType: "qwen4_moe_text", tensors: [wrongSize]),
                    fileSize: page * 2, dataStart: page)
            }
            let tooBig = PackedTensorEntry(
                name: "a", dtype: .bfloat16, shape: [page], offset: 0, byteCount: page * 2,
                residency: .hot)
            #expect(throws: PackedWeightFormatError.outOfBoundsTensor("a")) {
                try PackedWeightValidator.validate(
                    header: .init(modelType: "qwen4_moe_text", tensors: [tooBig]),
                    fileSize: page * 2, dataStart: page)
            }
            let overlapA = PackedTensorEntry(
                name: "a", dtype: .bfloat16, shape: [16], offset: 0, byteCount: 32,
                residency: .hot)
            let overlapB = PackedTensorEntry(
                name: "b", dtype: .bfloat16, shape: [16], offset: 0, byteCount: 32,
                residency: .hot)
            #expect(throws: PackedWeightFormatError.overlappingTensors) {
                try PackedWeightValidator.validate(
                    header: .init(modelType: "qwen4_moe_text", tensors: [overlapA, overlapB]),
                    fileSize: page * 2, dataStart: page)
            }
            #expect(throws: PackedWeightFormatError.unqualifiedModelType("llama")) {
                try PackedWeightValidator.validate(
                    header: .init(modelType: "llama", tensors: [good]),
                    fileSize: page * 2, dataStart: page)
            }
            #expect(throws: PackedWeightFormatError.emptyTensorInventory) {
                try PackedWeightValidator.validate(
                    header: .init(modelType: "qwen4_moe_text", tensors: []),
                    fileSize: page * 2, dataStart: page)
            }
        }

        @Test func writerRejectsUnqualifiedAndInconsistentPayloads() throws {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appendingPathComponent("model.wpack")
            let payload = payload("model.norm.weight", .bfloat16, [16])
            #expect(throws: PackedWeightFormatError.unqualifiedModelType("llama")) {
                _ = try PackedWeightWriter.write(to: url, modelType: "llama", payloads: [payload])
            }
            #expect(throws: PackedWeightFormatError.invalidTensor("model.norm.weight")) {
                _ = try PackedWeightWriter.write(
                    to: url, modelType: "qwen4_moe_text",
                    payloads: [
                        PackedTensorPayload(
                            name: "model.norm.weight", dtype: .bfloat16, shape: [16], byteCount: 64
                        ) { _ in }
                    ])
            }
            #expect(throws: PackedWeightFormatError.invalidTensor("model.norm.weight")) {
                _ = try PackedWeightWriter.write(
                    to: url, modelType: "qwen4_moe_text", payloads: [payload, payload])
            }
        }

        @Test func identityRejectsChangedModelTypeConfigOrShards() {
            let header = PackedHeader(
                modelType: "qwen4_moe_text", configDigest: "cfg",
                sourceFiles: [
                    PackedSourceFile(name: "model.safetensors", byteCount: 10, headerDigest: "h")
                ],
                tensors: [
                    PackedTensorEntry(
                        name: "a", dtype: .bfloat16, shape: [1], offset: 0, byteCount: 2,
                        residency: .hot)
                ])
            #expect(
                throws: PackedWeightFormatError.identityMismatch(
                    "pack model type 'qwen4_moe_text' != 'gemma4_text'")
            ) {
                try PackedWeightValidator.validateIdentity(
                    header: header, modelType: "gemma4_text", configDigest: "cfg", sourceFiles: [])
            }
            #expect(throws: PackedWeightFormatError.identityMismatch("config.json changed")) {
                try PackedWeightValidator.validateIdentity(
                    header: header, modelType: "qwen4_moe_text", configDigest: "other",
                    sourceFiles: header.sourceFiles)
            }
            let noConfig = PackedHeader(
                modelType: "qwen4_moe_text", configDigest: nil, sourceFiles: header.sourceFiles,
                tensors: header.tensors)
            #expect(throws: PackedWeightFormatError.identityMismatch("config.json digest missing"))
            {
                try PackedWeightValidator.validateIdentity(
                    header: noConfig, modelType: "qwen4_moe_text", configDigest: "cfg",
                    sourceFiles: header.sourceFiles)
            }
            #expect(throws: PackedWeightFormatError.identityMismatch("config.json digest missing"))
            {
                try PackedWeightValidator.validateIdentity(
                    header: header, modelType: "qwen4_moe_text", configDigest: nil,
                    sourceFiles: header.sourceFiles)
            }
            let noShards = PackedHeader(
                modelType: "qwen4_moe_text", configDigest: "cfg", sourceFiles: [],
                tensors: header.tensors)
            #expect(throws: PackedWeightFormatError.identityMismatch("pack lists no source shards"))
            {
                try PackedWeightValidator.validateIdentity(
                    header: noShards, modelType: "qwen4_moe_text", configDigest: "cfg",
                    sourceFiles: header.sourceFiles)
            }
            #expect(
                throws: PackedWeightFormatError.identityMismatch(
                    "safetensors inventory, generation or headers changed")
            ) {
                try PackedWeightValidator.validateIdentity(
                    header: header, modelType: "qwen4_moe_text", configDigest: "cfg",
                    sourceFiles: [
                        PackedSourceFile(
                            name: "model.safetensors", byteCount: 10, headerDigest: "h2")
                    ])
            }
        }

        @Test func inventoryRequiresEveryModelParameterAndAllowsQuantCompanions() {
            let required: Set<String> = [
                "model.norm.weight",
                "model.layers.0.mlp.switch_mlp.gate_up_proj.weight",
            ]
            #expect(throws: Never.self) {
                try PackedWeightValidator.validateInventory(
                    packNames: Array(required), requiredParameterKeys: required)
            }
            #expect(throws: Never.self) {
                try PackedWeightValidator.validateInventory(
                    packNames: [
                        "model.norm.weight",
                        "model.layers.0.mlp.switch_mlp.gate_up_proj.weight",
                        "model.layers.0.mlp.switch_mlp.gate_up_proj.scales",
                        "model.layers.0.mlp.switch_mlp.gate_up_proj.biases",
                    ],
                    requiredParameterKeys: required)
            }
            #expect(
                throws: PackedWeightFormatError.inventoryMismatch(
                    missing: ["model.norm.weight"], unexpected: [])
            ) {
                try PackedWeightValidator.validateInventory(
                    packNames: ["model.layers.0.mlp.switch_mlp.gate_up_proj.weight"],
                    requiredParameterKeys: required)
            }
            #expect(
                throws: PackedWeightFormatError.inventoryMismatch(
                    missing: [], unexpected: ["model.extra.weight"])
            ) {
                try PackedWeightValidator.validateInventory(
                    packNames: Array(required) + ["model.extra.weight"],
                    requiredParameterKeys: required)
            }
            #expect(
                throws: PackedWeightFormatError.inventoryMismatch(
                    missing: [], unexpected: ["model.extra.scales"])
            ) {
                try PackedWeightValidator.validateInventory(
                    packNames: Array(required) + ["model.extra.scales"],
                    requiredParameterKeys: required)
            }
            #expect(
                throws: PackedWeightFormatError.inventoryMismatch(
                    missing: ["model.norm.weight"], unexpected: ["model.extra.weight"])
            ) {
                try PackedWeightValidator.validateInventory(
                    packNames: [
                        "model.layers.0.mlp.switch_mlp.gate_up_proj.weight", "model.extra.weight",
                    ],
                    requiredParameterKeys: required)
            }
        }

        // MARK: Model-specific residency plan

        @Test func residencyPlanKeepsRoutedExpertsLazyAndEverythingElseHot() {
            let cases: [(String, String, [Int], WeightResidency)] = [
                (
                    "language_model.model.layers.0.mlp.switch_mlp.gate_up_proj.weight",
                    "qwen4_moe_text", [256, 1024, 256], .lazy
                ),
                (
                    "language_model.model.layers.0.mlp.switch_mlp.down_proj.scales",
                    "qwen4_moe_text", [256, 2048, 32], .lazy
                ),
                (
                    "language_model.model.layers.0.mlp.gate.weight",
                    "qwen4_moe_text", [256, 2048], .hot
                ),
                (
                    "language_model.model.layers.0.mlp.shared_expert.gate_proj.weight",
                    "qwen4_moe_text", [512, 2048], .hot
                ),
                (
                    "lm_head.weight", "qwen4_moe_text", [248_320, 1024], .hot
                ),
                (
                    "model.layers.3.experts.switch_glu.gate_proj.weight",
                    "gemma4_text", [128, 704, 1408], .lazy
                ),
                (
                    "model.layers.3.experts.switch_glu.down_proj.weight",
                    "gemma4_text", [128, 2816, 352], .lazy
                ),
                (
                    "model.layers.3.mlp.gate_proj.weight",
                    "gemma4_text", [2112, 2816], .hot
                ),
                (
                    "model.layers.3.router.weight",
                    "gemma4_text", [128, 2816], .hot
                ),
                (
                    "model.embed_tokens_per_layer.weight",
                    "gemma4_text", [262_144, 7_680], .lazy
                ),
                (
                    "model.embed_tokens.weight",
                    "gemma4_text", [262_144, 2_816], .hot
                ),
                (
                    "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shards.0.weight",
                    "qwen4_moe_text", [16, 16, 2048], .lazy
                ),
            ]
            for (name, modelType, shape, expected) in cases {
                #expect(
                    PackedWeightLayoutPlanner.residency(
                        for: name, shape: shape, modelType: modelType) == expected,
                    "\(name)")
            }
            #expect(
                PackedWeightLayoutPlanner.residency(
                    for: "model.layers.0.mlp.switch_mlp.gate_up_proj.weight",
                    shape: [256, 1024, 256], modelType: "llama") == nil)
            #expect(
                !PackedWeightLayoutPlanner.isRoutedExpertBank(
                    name: "model.layers.0.mlp.switch_mlp.gate_up_proj.weight",
                    shape: [1024, 256]))
            #expect(
                !PackedWeightLayoutPlanner.isRoutedExpertBank(
                    name: "model.layers.0.mlp.gate.weight",
                    shape: [256, 2048]))
        }

        @Test func eligibilityFallsBackToStockForEveryUnmetCondition() throws {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let on = [PackedWeightFormat.environmentKey: "1"]
            let off = [PackedWeightFormat.environmentKey: "0"]

            #expect(
                PackedWeightEligibility.decide(
                    environment: [:], modelDirectory: directory, configModelType: "qwen4_moe_text",
                    hasExcludedComponents: false, usesDefaultComponentLoading: true)
                    == .stock("switch off"))
            #expect(
                PackedWeightEligibility.decide(
                    environment: off, modelDirectory: directory, configModelType: "qwen4_moe_text",
                    hasExcludedComponents: false, usesDefaultComponentLoading: true)
                    == .stock("switch off"))
            #expect(
                PackedWeightEligibility.decide(
                    environment: on, modelDirectory: directory, configModelType: "llama",
                    hasExcludedComponents: false, usesDefaultComponentLoading: true)
                    == .stock("model type not qualified"))
            #expect(
                PackedWeightEligibility.decide(
                    environment: on, modelDirectory: directory, configModelType: nil,
                    hasExcludedComponents: false, usesDefaultComponentLoading: true)
                    == .stock("model type not qualified"))
            #expect(
                PackedWeightEligibility.decide(
                    environment: on, modelDirectory: directory, configModelType: "qwen4_moe_text",
                    hasExcludedComponents: true, usesDefaultComponentLoading: true)
                    == .stock("excluded components selected"))
            #expect(
                PackedWeightEligibility.decide(
                    environment: on, modelDirectory: directory, configModelType: "qwen4_moe_text",
                    hasExcludedComponents: false, usesDefaultComponentLoading: false)
                    == .stock("component loading is not on first use"))
            #expect(
                PackedWeightEligibility.decide(
                    environment: on, modelDirectory: directory, configModelType: "qwen4_moe_text",
                    hasExcludedComponents: false, usesDefaultComponentLoading: true)
                    == .stock("pack file absent"))

            let defaultURL = directory.appendingPathComponent(PackedWeightFormat.defaultFileName)
            try Data("placeholder".utf8).write(to: defaultURL)
            #expect(
                PackedWeightEligibility.decide(
                    environment: on, modelDirectory: directory, configModelType: "qwen4_moe_text",
                    hasExcludedComponents: false, usesDefaultComponentLoading: true)
                    == .usePack(defaultURL))

            let customURL = directory.appendingPathComponent("custom.wpack")
            try Data("placeholder".utf8).write(to: customURL)
            let pathEnvironment = [
                PackedWeightFormat.environmentKey: "on",
                PackedWeightFormat.pathEnvironmentKey: customURL.path,
            ]
            #expect(
                PackedWeightEligibility.decide(
                    environment: pathEnvironment, modelDirectory: directory,
                    configModelType: "gemma4_text", hasExcludedComponents: false,
                    usesDefaultComponentLoading: true)
                    == .usePack(customURL))
        }

        @Test func switchAcceptsOnlyOnWords() {
            #expect(!PackedWeightFormat.isEnabled(environment: [:]))
            for value in ["0", "false", "no", "off", "", "2", "maybe"] {
                #expect(
                    !PackedWeightFormat.isEnabled(environment: [
                        PackedWeightFormat.environmentKey: value
                    ]))
            }
            for value in ["1", "true", "TRUE", " yes ", "On"] {
                #expect(
                    PackedWeightFormat.isEnabled(environment: [
                        PackedWeightFormat.environmentKey: value
                    ]))
            }
        }

        @Test func bf16ConversionGateMatchesStockOnlyOneSemantics() {
            #expect(PackedWeightFormat.bf16ConversionEnabled(environment: [:]))
            #expect(
                PackedWeightFormat.bf16ConversionEnabled(environment: [
                    "DARKBLOOM_BF16_WEIGHTS": "1"
                ]))
            for value in ["0", "false", "off", "", "01", "true", " 1 "] {
                #expect(
                    !PackedWeightFormat.bf16ConversionEnabled(environment: [
                        "DARKBLOOM_BF16_WEIGHTS": value
                    ]))
            }
        }

        // MARK: Source identity

        @Test func sourceIdentityHashesSafetensorsHeadersAndReadsMetadata() throws {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let header: [String: Any] = [
                "__metadata__": ["format": "mlx", "origin": "test"],
                "a.weight": ["dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]],
            ]
            let headerData = try JSONSerialization.data(
                withJSONObject: header, options: [.sortedKeys])
            var file = withUnsafeBytes(of: UInt64(headerData.count).littleEndian) { Data($0) }
            file.append(headerData)
            file.append(Data(count: 8))
            let shard = directory.appendingPathComponent("model.safetensors")
            try file.write(to: shard)
            let config = directory.appendingPathComponent("config.json")
            try Data(#"{"model_type":"qwen4_moe_text"}"#.utf8).write(to: config)

            #expect(PackedSourceIdentity.modelType(inDirectory: directory) == "qwen4_moe_text")
            #expect(PackedSourceIdentity.configDigest(modelDirectory: directory) != nil)
            let expectedConfigDigest = PackedSourceIdentity.hexDigest(try Data(contentsOf: config))
            #expect(
                PackedSourceIdentity.configDigest(modelDirectory: directory) == expectedConfigDigest
            )
            #expect(
                PackedSourceIdentity.firstMetadata(urls: [shard])
                    == ["format": "mlx", "origin": "test"])

            let first = try PackedSourceIdentity.sourceFiles(urls: [shard])
            #expect(first.count == 1)
            #expect(first[0].name == "model.safetensors")
            #expect(first[0].byteCount == file.count)
            #expect(first[0].headerDigest.count == 64)

            let changedHeader: [String: Any] = [
                "a.weight": ["dtype": "BF16", "shape": [4, 2], "data_offsets": [0, 16]]
            ]
            let changedData = try JSONSerialization.data(
                withJSONObject: changedHeader, options: [.sortedKeys])
            var changed = withUnsafeBytes(of: UInt64(changedData.count).littleEndian) { Data($0) }
            changed.append(changedData)
            changed.append(Data(count: 16))
            try changed.write(to: shard)
            let second = try PackedSourceIdentity.sourceFiles(urls: [shard])
            #expect(second[0].headerDigest != first[0].headerDigest)
            #expect(second[0].byteCount != first[0].byteCount)
        }
    }
}
