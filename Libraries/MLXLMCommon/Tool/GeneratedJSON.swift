// Copyright © 2026 Apple Inc.

import Foundation

/// JSON read from the model's text, nested at most `maximumDepth` levels.
/// Parsers recurse once per level, and a cooperative thread's 512 KiB stack
/// does not hold the 512 levels `JSONSerialization` accepts.
package enum GeneratedJSON {
    static let maximumDepth = JSONValue.maximumDecodingDepth

    /// Whether `bytes` open more than `limit` arrays and objects at once outside
    /// strings, or hold a NUL: no UTF-8 JSON does, and this count misreads UTF-16 and UTF-32.
    static func nestsTooDeeply(_ bytes: some Sequence<UInt8>, limit: Int = maximumDepth) -> Bool {
        var depth = 0
        var inString = false
        var escaped = false
        for byte in bytes {
            if byte == 0 { return true }
            if inString {
                if escaped {
                    escaped = false
                } else if byte == UInt8(ascii: "\\") {
                    escaped = true
                } else if byte == UInt8(ascii: "\"") {
                    inString = false
                }
                continue
            }
            switch byte {
            case UInt8(ascii: "\""):
                inString = true
            case UInt8(ascii: "["), UInt8(ascii: "{"):
                depth += 1
                if depth > limit { return true }
            case UInt8(ascii: "]"), UInt8(ascii: "}"):
                // A stray closer does not lend levels to the openers after it.
                depth = max(0, depth - 1)
            default:
                break
            }
        }
        return false
    }

    /// The `JSONSerialization` reading of generated text: nil when it nests
    /// too deeply or does not parse.
    package static func object(from data: Data, options: JSONSerialization.ReadingOptions = [])
        -> Any?
    {
        guard !nestsTooDeeply(data) else { return nil }
        return try? JSONSerialization.jsonObject(with: data, options: options)
    }

    /// The `JSONDecoder` reading of generated text: nil when it nests too
    /// deeply or does not decode.
    static func decoded<Value: Decodable>(_ type: Value.Type, from data: Data) -> Value? {
        guard !nestsTooDeeply(data) else { return nil }
        return try? JSONDecoder().decode(type, from: data)
    }
}
