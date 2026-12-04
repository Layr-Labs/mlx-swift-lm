import MLXLMCommon
import MLXLLM

extension Qwen4Exp: CBv2Qwen4BatchCapabilityConfiguring {
    public var cbv2Qwen4BatchedAttentionEnabled: Bool {
        qwen4ExpTextTarget.cbv2Qwen4BatchedAttentionEnabled
    }

    public var cbv2Qwen4MaximumBatchRows: Int {
        qwen4ExpTextTarget.cbv2Qwen4MaximumBatchRows
    }

    public var cbv2Qwen4BatchesByDefault: Bool {
        qwen4ExpTextTarget.cbv2Qwen4BatchesByDefault
    }

    public func cbv2ConfigureQwen4BatchedAttention(enabled: Bool) throws {
        try qwen4ExpTextTarget.cbv2ConfigureQwen4BatchedAttention(enabled: enabled)
    }

    public func cbv2InstallQwen4BatchedAttention(enabled: Bool) throws {
        try qwen4ExpTextTarget.cbv2InstallQwen4BatchedAttention(enabled: enabled)
    }
}
