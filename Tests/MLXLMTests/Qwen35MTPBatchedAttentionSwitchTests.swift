import Testing

@testable import MLXLLM

@Suite
struct Qwen35MTPBatchedAttentionSwitchTests {
    @Test func batchedAttentionIsOptInDefaultOff() {
        #expect(!Qwen35InlineMTPAssistant.batchedAttentionEnabled(environment: [:]))
        for on in ["1", "true", "yes", "on"] {
            #expect(
                Qwen35InlineMTPAssistant.batchedAttentionEnabled(
                    environment: ["DARKBLOOM_QWEN_MTP_BATCHED_ATTENTION": on]))
        }
        for off in ["0", "false", "no", "off", ""] {
            #expect(
                !Qwen35InlineMTPAssistant.batchedAttentionEnabled(
                    environment: ["DARKBLOOM_QWEN_MTP_BATCHED_ATTENTION": off]))
        }
    }
}
