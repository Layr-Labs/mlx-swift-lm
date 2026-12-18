// Copyright © 2026 Eigen Labs.

import Foundation

/// Opt-in terminal generated-token checkpoint capture
/// (`DARKBLOOM_PREFIX_CHECKPOINT_GENERATED`).
///
/// The complete-checkpoint donor normally stages only boundaries inside the
/// prompt, so a follow-up turn always re-prefills the assistant reply. When
/// this switch is on, a plain decode step ending on the provider's 256-token
/// block boundary stages that boundary as a terminal checkpoint beside the
/// prompt-retained captures. On a natural `stop`/`length`, publication carries
/// the request's full confirmed token vector (`rec.tokens`), including the last
/// sampled token, so the terminal position is below `tokens.count` and its
/// 256-token block is in the provider's chain hash. At most two terminal
/// positions roll without displacing prompt retention.
///
/// `1`, `true`, `yes` or `on` (trimmed, any case) enables capture. Unset, empty
/// or anything else is off. Read once per process; default off until
/// decode-vs-prefill parity, MTP assistant continuity and verbatim-render
/// adoption are qualified.
public enum CBv2TerminalGeneratedCheckpoint: Sendable {
    public static let environmentKey = "DARKBLOOM_PREFIX_CHECKPOINT_GENERATED"

    public static let enabled = parse(ProcessInfo.processInfo.environment[environmentKey])

    public static func parse(_ value: String?) -> Bool {
        guard let raw = value?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw)
    }
}
