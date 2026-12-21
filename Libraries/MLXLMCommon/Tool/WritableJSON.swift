// Copyright © 2026 Apple Inc.

import Foundation

/// `JSONSerialization` data for a value read with Foundation's JSON parser.
///
/// For a value it cannot write, Foundation's JSON writer raises an Objective-C
/// exception, which `try?` does not catch and which ends the process: a number
/// that is not finite, a value of a type JSON does not have, a dictionary key
/// that is not a string, or a top-level fragment without `.fragmentsAllowed`.
/// Its own parser yields one from text: it reads a negative number past the
/// range of a double, such as `-1e400`, as negative infinity.
package enum WritableJSON {
    /// The writer's data for `value`; nil when it cannot write it, instead of
    /// raising.
    package static func data(
        withJSONObject value: Any, options: JSONSerialization.WritingOptions = []
    ) -> Data? {
        guard isWritable(value, options: options) else { return nil }
        return try? JSONSerialization.data(withJSONObject: value, options: options)
    }

    /// Whether the writer takes `value` without raising:
    /// `JSONSerialization.isValidJSONObject`, which requires an array or object
    /// at the top, of `value`, or of `[value]` when fragments are allowed.
    package static func isWritable(
        _ value: Any, options: JSONSerialization.WritingOptions = []
    ) -> Bool {
        JSONSerialization.isValidJSONObject(options.contains(.fragmentsAllowed) ? [value] : value)
    }
}
