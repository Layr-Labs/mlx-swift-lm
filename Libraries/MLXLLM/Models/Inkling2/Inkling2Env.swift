// Copyright © 2026 Eigen Labs.

import Foundation

/// Single owner for reading process environment switches across `Models/Inkling2/`.
///
/// Every Inkling 2 env switch routes through this parser so whitespace trimming,
/// boolean tokens (`0/false/off/no` vs `1/true/on/yes`), and numeric parsing are
/// identical across prefill, decode, certified head, and CBv2 integration.
enum Inkling2Env {
    static var current: [String: String] { ProcessInfo.processInfo.environment }

    private static let falseValues: Set<String> = ["0", "false", "off", "no"]
    private static let trueValues: Set<String> = ["1", "true", "on", "yes"]

    /// Trimmed non-empty string value for `key`, or `nil` when unset or blank.
    static func raw(
        _ key: String,
        environment: [String: String] = current
    ) -> String? {
        guard let value = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines),
            !value.isEmpty
        else { return nil }
        return value
    }

    /// Whether `key` is present with a non-empty value after trimming.
    static func isSet(
        _ key: String,
        environment: [String: String] = current
    ) -> Bool {
        raw(key, environment: environment) != nil
    }

    /// Trimmed string value for `key`, or `fallback` when unset or blank.
    static func string(
        _ key: String,
        default fallback: String,
        environment: [String: String] = current
    ) -> String {
        raw(key, environment: environment) ?? fallback
    }

    /// Trimmed lowercased string value for `key`, or `nil` when unset or blank.
    static func lowercased(
        _ key: String,
        environment: [String: String] = current
    ) -> String? {
        raw(key, environment: environment)?.lowercased()
    }

    /// First trimmed non-empty value found among `keys` in order.
    static func firstRaw(
        _ keys: [String],
        environment: [String: String] = current
    ) -> String? {
        for key in keys {
            if let value = raw(key, environment: environment) {
                return value
            }
        }
        return nil
    }

    /// Unified boolean switch parser for both default-off (`default: false`, opt-in)
    /// and default-on (`default: true`, opt-out) switches.
    ///
    /// Trims whitespace and matches case-insensitively:
    /// - `"0"`, `"false"`, `"off"`, `"no"` -> `false`
    /// - `"1"`, `"true"`, `"on"`, `"yes"` -> `true`
    /// - unset, blank, or unrecognized -> `defaultValue`
    static func bool(
        _ key: String,
        default defaultValue: Bool,
        environment: [String: String] = current
    ) -> Bool {
        guard let token = lowercased(key, environment: environment) else {
            return defaultValue
        }
        if falseValues.contains(token) { return false }
        if trueValues.contains(token) { return true }
        return defaultValue
    }

    /// Trimmed integer value for `key`, or `nil` when unset or non-integer.
    static func int(
        _ key: String,
        environment: [String: String] = current
    ) -> Int? {
        raw(key, environment: environment).flatMap(Int.init)
    }

    /// Trimmed integer value for `key`, or `fallback` when unset or non-integer.
    static func int(
        _ key: String,
        default fallback: Int,
        environment: [String: String] = current
    ) -> Int {
        int(key, environment: environment) ?? fallback
    }

    /// Trimmed `Double` value for `key`, or `nil` when unset or non-numeric.
    static func double(
        _ key: String,
        environment: [String: String] = current
    ) -> Double? {
        raw(key, environment: environment).flatMap(Double.init)
    }

    /// Trimmed `Float` value for `key`, or `nil` when unset or non-numeric.
    static func float(
        _ key: String,
        environment: [String: String] = current
    ) -> Float? {
        raw(key, environment: environment).flatMap(Float.init)
    }
}
