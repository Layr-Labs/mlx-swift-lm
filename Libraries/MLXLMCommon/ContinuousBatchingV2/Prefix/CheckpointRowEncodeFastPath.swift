import Foundation

/// Opt-in vectorized row conversion and quantization for quantized checkpoint
/// export. Read once per process; unset or any value other than 1/true/yes/on
/// keeps the parent row encoder. Bytes and refusals are identical either way.
enum CBv2CheckpointRowEncodeFastPath {
    static let environmentKey = "DARKBLOOM_PREFIX_CACHE_FAST_ROW_ENCODE"

    static func enabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard
            let raw = environment[environmentKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    static let current = enabled()
}
