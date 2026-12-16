import CryptoKit
import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {

    /// The Metal sources compiled into the binary are the bytes of the
    /// `.metal` files they are generated from (scripts/embed-metal-sources.py).
    @Suite
    struct EmbeddedMetalSourcesTests {

        private static let target = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // Paged
            .deletingLastPathComponent()  // Unit
            .deletingLastPathComponent()  // MLXLMTests
            .deletingLastPathComponent()  // Tests
            .deletingLastPathComponent()  // repository
            .appendingPathComponent("Libraries/MLXLMCommon", isDirectory: true)

        private func file(_ path: String) throws -> Data {
            try Data(contentsOf: Self.target.appendingPathComponent(path))
        }

        private func sha256(_ data: Data) -> String {
            SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        }

        @Test func everySourceIsItsFileByteForByte() throws {
            let sources = [
                (
                    EmbeddedMetalSources.pagedAttention,
                    "ContinuousBatchingV2/Paged/pagedattention.metal"
                ),
                (EmbeddedMetalSources.qwen4Gemm, "Resources/Qwen4Metal/gemm.metal"),
                (
                    EmbeddedMetalSources.qwen4QuantizedUtils,
                    "Resources/Qwen4Metal/quantized_utils.metal"
                ),
                (EmbeddedMetalSources.qwen4Quantized, "Resources/Qwen4Metal/quantized.metal"),
            ]
            for (source, path) in sources {
                #expect(
                    Data(source.utf8) == (try file(path)),
                    "\(path): run scripts/embed-metal-sources.py")
            }
        }

        @Test func pagedAttentionDigestNamesTheCompiledSource() throws {
            let expected = sha256(try file("ContinuousBatchingV2/Paged/pagedattention.metal"))
            #expect(EmbeddedMetalSourceDigests.pagedAttentionSHA256 == expected)
            #expect(
                EmbeddedMetalSourceDigests.pagedAttentionSHA256
                    == sha256(Data(PagedAttentionResources.source.utf8)))
        }

        @Test func runtimeChecksPassWithoutAnyFile() throws {
            try PagedAttentionKernel.validateRuntimeResources()
            try Qwen4ExpMetalHeaders.validateResources()
        }
    }
}
