import Foundation

/// Default-on vectorized row conversion and quantization for quantized
/// checkpoint export. Read once per process; `0`, `false`, `no`, or `off`
/// (trimmed, any case) keep the parent row encoder. Bytes and refusals are
/// identical either way.
enum CBv2CheckpointRowEncodeFastPath {
    static let environmentKey = "DARKBLOOM_PREFIX_CACHE_FAST_ROW_ENCODE"

    static func enabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard
            let raw = environment[environmentKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return true }
        return !["0", "false", "no", "off"].contains(raw)
    }

    static let current = enabled()
}
