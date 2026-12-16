import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension UnitTests {

    /// The Metal sources compiled into the binary keep their threadgroup clears.
    /// After a `.metal` file changes, run scripts/embed-metal-sources.py.
    @Suite
    struct EmbeddedScratchClearTests {

        @Test func pagedSourceKeepsItsClears() {
            let source = EmbeddedMetalSources.pagedAttention
            #expect(PagedAttentionResources.source == source)
            #expect(source.contains(ThreadgroupScratch.metalSource))
            for array in ["q_smem", "red_smem", "native_q_smem"] {
                #expect(source.contains("threadgroup_zero_span(\(array),"), "\(array)")
            }
        }

        /// The compiled Qwen4 preambles declare no kernel and no threadgroup array:
        /// the kernels that include them declare and clear the arrays.
        @Test func qwen4PreamblesStageNothingOfTheirOwn() {
            #expect(
                EmbeddedMetalSources.qwen4Quantized.hasPrefix(Qwen4ExpMetalHeaders.quantizedHelpers)
            )
            let preambles = [
                ("gemm", EmbeddedMetalSources.qwen4Gemm),
                ("quantized_utils", EmbeddedMetalSources.qwen4QuantizedUtils),
                ("quantized helpers", Qwen4ExpMetalHeaders.quantizedHelpers),
            ]
            for (name, source) in preambles {
                #expect(!source.contains("[[kernel]]"), "\(name)")
                #expect(
                    source.range(
                        of: #"\bthreadgroup\s+[A-Za-z_][\w:<>]*\s+\w+\s*\["#,
                        options: .regularExpression) == nil, "\(name)")
            }
        }

        @Test func qwen4KernelHeadersCarryTheHelper() throws {
            let headers = [
                ("affine QMM", try #require(qwen4AffineQMMHeader())),
                ("gather QMM", try #require(qwen4GatherQMMHeader())),
                ("DiffusionGemma soft embedding", DiffusionGemmaSoftEmbedding.header),
            ]
            for (name, header) in headers {
                #expect(header.hasPrefix(ThreadgroupScratch.metalSource), "\(name)")
                #expect(header.contains(Qwen4ExpMetalHeaders.quantizedHelpers), "\(name)")
            }
        }
    }
}
