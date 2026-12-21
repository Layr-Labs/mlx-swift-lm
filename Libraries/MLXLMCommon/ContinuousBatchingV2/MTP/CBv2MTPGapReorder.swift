// CBv2MTPGapReorder.swift
//
// Shortens the host's serial path between an MTP round's acceptance readback
// and the first launch of the next verify window. Only host work that the
// next window does not read moves, so every committed token, every target
// value and every recurrent/KV state stay exactly as before.

import Foundation

/// `DARKBLOOM_MTP_GAP_REORDER`: unset or anything but `0/off/false/no` is on.
/// Read once at startup, including in qualification processes.
///
/// When on, arrays dropped on that path are freed after the round is
/// submitted instead (freeing a stale MLX graph costs host time, and no launch
/// reads it):
/// - a verify-window recurrent commit keeps what it drops (the previous
///   transaction's input, staged stacks and replay closures, the older
///   retained window) until the engine step ends
///   (`CBv2RecurrentRequestState.releaseHeldArrays`);
/// - Qwen4's first copied draft step keeps the consumed cache-only prefold and
///   its lazy head tail until `prefoldVerifyWindow` (`heldPrefold`).
public enum CBv2MTPGapReorder {
    public static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_MTP_GAP_REORDER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "off", "false", "no"].contains(raw ?? "")
    }()
}
