// Copyright © 2026 Eigen Labs Inc.

import Foundation

public enum ServerSentEventEncoder {
    public static let done = "data: [DONE]\n\n"

    private static let threadEncoderKey = "darkbloom.mlx.serverSentEventEncoder"

    /// Per-thread cached encoder for the default `encode(_:)` fast path
    /// (configured once per thread with `[.sortedKeys, .withoutEscapingSlashes]`,
    /// avoiding per-token `JSONEncoder` allocations without sharing a mutable
    /// non-`Sendable` `JSONEncoder` instance across threads).
    static var threadCachedEncoder: JSONEncoder {
        let dictionary = Thread.current.threadDictionary
        if let existing = dictionary[threadEncoderKey] as? JSONEncoder {
            return existing
        }
        let created = JSONEncoder.openAIServer
        dictionary[threadEncoderKey] = created
        return created
    }

    public static func encode<T: Encodable>(_ value: T) throws -> String {
        try encode(value, encoder: threadCachedEncoder)
    }

    public static func encode<T: Encodable>(_ value: T, encoder: JSONEncoder)
        throws -> String
    {
        let data = try encoder.encode(value)
        guard let json = String(data: data, encoding: .utf8) else {
            throw EncodingError.invalidValue(
                value,
                .init(codingPath: [], debugDescription: "Unable to encode SSE frame as UTF-8")
            )
        }
        return "data: \(json)\n\n"
    }
}

extension JSONEncoder {
    public static var openAIServer: JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return encoder
    }
}
