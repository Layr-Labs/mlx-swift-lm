// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// The written order of a JSON call's argument members, which the JSON
/// readers (`JSONSerialization`, `JSONDecoder` into a dictionary) do not keep.
///
/// Only the layout is read here: member names and where each value starts
/// and ends. Values are still decoded by those readers, so this never changes
/// what a call means, only the order its members leave in.
enum JSONMemberOrder {

    /// The argument names of a call object (`{"name": …, "arguments": …}`,
    /// or the same object under `"function"`), in written order, a repeated
    /// name at its first place. Foundation's JSON readers keep the first value
    /// of a repeated name too (`{"a":"x","a":"y"}` reads `a = "x"`), so a JSON
    /// call is first-wins like a Qwen XML call (C9). `arguments` may be
    /// an object or a string holding one. Nil when `data` is not such a call.
    static func argumentNames(inCall data: Data) -> [String]? {
        let bytes = [UInt8](data)
        guard var members = members(of: bytes[...]) else { return nil }
        if let function = members.first(where: { $0.name == "function" }),
            bytes[function.value].first == UInt8(ascii: "{"),
            let inner = Self.members(of: bytes[function.value])
        {
            members = inner
        }
        guard let arguments = members.first(where: { $0.name == "arguments" }) else { return nil }
        let value = bytes[arguments.value]
        switch value.first {
        case UInt8(ascii: "{"):
            return names(of: value)
        case UInt8(ascii: "\""):
            guard let text = try? JSONDecoder().decode(String.self, from: Data(value)) else {
                return nil
            }
            return names(of: Array(text.utf8)[...])
        default:
            return nil
        }
    }

    /// Member names of one JSON object, in written order, first of a repeat kept.
    static func names(of bytes: ArraySlice<UInt8>) -> [String]? {
        guard let members = members(of: bytes) else { return nil }
        var seen = Set<String>()
        return members.compactMap { seen.insert($0.name).inserted ? $0.name : nil }
    }

    /// The members of the JSON object `bytes` holds (surrounding whitespace
    /// allowed): each name, decoded, and the range of its value. Nil when the
    /// text is not one object.
    static func members(of bytes: ArraySlice<UInt8>) -> [(name: String, value: Range<Int>)]? {
        var index = bytes.startIndex
        let end = bytes.endIndex

        func skipSpace() {
            while index < end, [0x20, 0x0A, 0x0D, 0x09].contains(bytes[index]) { index += 1 }
        }
        /// A string starting at `index`; its range, quotes included.
        func string() -> Range<Int>? {
            guard index < end, bytes[index] == UInt8(ascii: "\"") else { return nil }
            let start = index
            index += 1
            while index < end, bytes[index] != UInt8(ascii: "\"") {
                index += bytes[index] == UInt8(ascii: "\\") ? 2 : 1
            }
            guard index < end else { return nil }
            index += 1
            return start ..< index
        }
        /// A value starting at `index`, up to its end at depth 0.
        func value() -> Range<Int>? {
            let start = index
            var depth = 0
            while index < end {
                let byte = bytes[index]
                if byte == UInt8(ascii: "\"") {
                    guard string() != nil else { return nil }
                    continue
                }
                if byte == UInt8(ascii: "{") || byte == UInt8(ascii: "[") {
                    depth += 1
                } else if byte == UInt8(ascii: "}") || byte == UInt8(ascii: "]") {
                    if depth == 0 { break }
                    depth -= 1
                } else if byte == UInt8(ascii: ","), depth == 0 {
                    break
                }
                index += 1
            }
            guard depth == 0, index > start else { return nil }
            var last = index
            while last > start, [0x20, 0x0A, 0x0D, 0x09].contains(bytes[last - 1]) { last -= 1 }
            return start ..< last
        }

        skipSpace()
        guard index < end, bytes[index] == UInt8(ascii: "{") else { return nil }
        index += 1
        var members: [(name: String, value: Range<Int>)] = []
        skipSpace()
        if index < end, bytes[index] == UInt8(ascii: "}") {
            index += 1
        } else {
            while true {
                skipSpace()
                guard let nameRange = string(),
                    let name = try? JSONDecoder().decode(String.self, from: Data(bytes[nameRange]))
                else { return nil }
                skipSpace()
                guard index < end, bytes[index] == UInt8(ascii: ":") else { return nil }
                index += 1
                skipSpace()
                guard let valueRange = value() else { return nil }
                members.append((name, valueRange))
                skipSpace()
                guard index < end else { return nil }
                if bytes[index] == UInt8(ascii: ",") {
                    index += 1
                    continue
                }
                guard bytes[index] == UInt8(ascii: "}") else { return nil }
                index += 1
                break
            }
        }
        skipSpace()
        return index == end ? members : nil
    }

    /// `arguments` as ordered pairs in the order `names` gives, when the
    /// names are exactly its keys; nil otherwise (the call keeps the
    /// dictionary).
    static func pairs(_ arguments: [String: JSONValue], in names: [String]) -> [ToolCall
        .ArgumentPair]?
    {
        guard names.count == arguments.count, Set(names) == Set(arguments.keys) else { return nil }
        return names.map { ToolCall.ArgumentPair(name: $0, value: arguments[$0]!) }
    }
}
