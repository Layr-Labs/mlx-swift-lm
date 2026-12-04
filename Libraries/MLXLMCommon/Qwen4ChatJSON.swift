// Copyright © 2026 Eigen Labs.

import CoreFoundation
import Foundation

/// A JSON value with Python `dict` semantics, for the Qwen4 chat encoder.
///
/// The Qwen4 reference encoder (`encoding_qwen4.py`) prints tool schemas,
/// tool-call arguments and non-string content with `json.dumps`, so the
/// prompt depends on object member order, on the integer/float distinction
/// and on whether a key is present or `null`. Swift dictionaries keep none of
/// these, so the encoder takes its input in this form: objects keep their
/// members in order, integers keep their decimal text, and floats are kept as
/// `Double`.
public indirect enum Qwen4ChatJSON: Sendable, Equatable {
    case null
    case bool(Bool)
    /// A JSON integer as written, without a leading `+`; `-0` is normalised to `0`, as Python's `int` does.
    case integer(String)
    case double(Double)
    case string(String)
    case array([Qwen4ChatJSON])
    case object([Member])

    public struct Member: Sendable, Equatable {
        public var key: String
        public var value: Qwen4ChatJSON

        public init(_ key: String, _ value: Qwen4ChatJSON) {
            self.key = key
            self.value = value
        }
    }

    // MARK: Access with Python dict semantics

    /// `key in dict`.
    public func contains(_ key: String) -> Bool {
        guard case .object(let members) = self else { return false }
        return members.contains { $0.key == key }
    }

    /// `dict.get(key)`: nil when the key is absent (or `self` is not an object).
    public subscript(_ key: String) -> Qwen4ChatJSON? {
        guard case .object(let members) = self else { return nil }
        return members.first { $0.key == key }?.value
    }

    /// Sets or appends a member, keeping the position of an existing key.
    public mutating func set(_ key: String, _ value: Qwen4ChatJSON) {
        guard case .object(var members) = self else { return }
        if let index = members.firstIndex(where: { $0.key == key }) {
            members[index].value = value
        } else {
            members.append(Member(key, value))
        }
        self = .object(members)
    }

    /// `del dict[key]`.
    public mutating func remove(_ key: String) {
        guard case .object(var members) = self else { return }
        members.removeAll { $0.key == key }
        self = .object(members)
    }

    public var isNull: Bool { self == .null }

    public var stringValue: String? {
        if case .string(let text) = self { return text }
        return nil
    }

    public var isObject: Bool {
        if case .object = self { return true }
        return false
    }

    /// Python truthiness.
    public var isTruthy: Bool {
        switch self {
        case .null: return false
        case .bool(let flag): return flag
        case .integer(let digits): return digits != "0"
        case .double(let number): return number != 0
        case .string(let text): return !text.isEmpty
        case .array(let items): return !items.isEmpty
        case .object(let members): return !members.isEmpty
        }
    }

    // MARK: Building

    /// Bridges Foundation values (`JSONSerialization` output or Swift literals).
    /// Swift dictionaries have no order: their members are sorted by key, so
    /// pass ordered data (`parse(_:)`) whenever member order is significant.
    public init(any value: Any?) throws {
        switch value {
        case nil, is NSNull:
            self = .null
        case let json as Qwen4ChatJSON:
            self = json
        case let text as String:
            self = .string(text)
        case let number as NSNumber:
            if CFGetTypeID(number) == CFBooleanGetTypeID() {
                self = .bool(number.boolValue)
            } else if CFNumberIsFloatType(number) {
                self = .double(number.doubleValue)
            } else {
                self = .integer(number.stringValue)
            }
        case let flag as Bool:
            self = .bool(flag)
        case let number as Int:
            self = .integer(String(number))
        case let number as Double:
            self = .double(number)
        case let items as [Any?]:
            self = .array(try items.map { try Qwen4ChatJSON(any: $0) })
        case let dictionary as [String: Any?]:
            self = .object(
                try dictionary.keys.sorted().map {
                    Member($0, try Qwen4ChatJSON(any: dictionary[$0] ?? nil))
                })
        default:
            throw Qwen4ChatEncoderError.invalidInput("unsupported JSON value \(type(of: value!))")
        }
    }

    // MARK: Parsing (Python `json.loads`)

    /// Parses JSON text the way Python's `json.loads` does: member order kept,
    /// a repeated key keeps its first position and its last value, `NaN`,
    /// `Infinity` and `-Infinity` accepted, raw control characters in strings
    /// rejected. A lone surrogate escape becomes U+FFFD (Swift strings cannot
    /// hold one).
    public static func parse(_ text: String) throws -> Qwen4ChatJSON {
        var parser = Parser(Array(text.unicodeScalars))
        parser.skipWhitespace()
        let value = try parser.value()
        parser.skipWhitespace()
        guard parser.index == parser.scalars.count else { throw parser.error("extra data") }
        return value
    }

    public static func parse(_ data: Data) throws -> Qwen4ChatJSON {
        guard let text = String(data: data, encoding: .utf8) else {
            throw Qwen4ChatEncoderError.invalidJSON("not UTF-8")
        }
        return try parse(text)
    }

    private struct Parser {
        let scalars: [Unicode.Scalar]
        var index = 0

        init(_ scalars: [Unicode.Scalar]) { self.scalars = scalars }

        func error(_ message: String) -> Qwen4ChatEncoderError {
            .invalidJSON("\(message) at offset \(index)")
        }

        mutating func skipWhitespace() {
            while index < scalars.count, [" ", "\t", "\n", "\r"].contains(scalars[index]) {
                index += 1
            }
        }

        mutating func literal(_ word: String) -> Bool {
            let wordScalars = Array(word.unicodeScalars)
            guard index + wordScalars.count <= scalars.count,
                Array(scalars[index ..< index + wordScalars.count]) == wordScalars
            else { return false }
            index += wordScalars.count
            return true
        }

        mutating func value() throws -> Qwen4ChatJSON {
            guard index < scalars.count else { throw error("expecting value") }
            switch scalars[index] {
            case "{": return try object()
            case "[": return try array()
            case "\"": return .string(try string())
            case "n" where literal("null"): return .null
            case "t" where literal("true"): return .bool(true)
            case "f" where literal("false"): return .bool(false)
            case "N" where literal("NaN"): return .double(.nan)
            case "I" where literal("Infinity"): return .double(.infinity)
            case "-" where literal("-Infinity"): return .double(-.infinity)
            default: return try number()
            }
        }

        mutating func object() throws -> Qwen4ChatJSON {
            index += 1
            var members: [Member] = []
            skipWhitespace()
            if index < scalars.count, scalars[index] == "}" {
                index += 1
                return .object(members)
            }
            while true {
                skipWhitespace()
                guard index < scalars.count, scalars[index] == "\"" else {
                    throw error("expecting property name")
                }
                let key = try string()
                skipWhitespace()
                guard index < scalars.count, scalars[index] == ":" else {
                    throw error("expecting ':'")
                }
                index += 1
                skipWhitespace()
                let item = try value()
                if let existing = members.firstIndex(where: { $0.key == key }) {
                    members[existing].value = item
                } else {
                    members.append(Member(key, item))
                }
                skipWhitespace()
                guard index < scalars.count else { throw error("unterminated object") }
                if scalars[index] == "," {
                    index += 1
                    continue
                }
                guard scalars[index] == "}" else { throw error("expecting ',' or '}'") }
                index += 1
                return .object(members)
            }
        }

        mutating func array() throws -> Qwen4ChatJSON {
            index += 1
            var items: [Qwen4ChatJSON] = []
            skipWhitespace()
            if index < scalars.count, scalars[index] == "]" {
                index += 1
                return .array(items)
            }
            while true {
                skipWhitespace()
                items.append(try value())
                skipWhitespace()
                guard index < scalars.count else { throw error("unterminated array") }
                if scalars[index] == "," {
                    index += 1
                    continue
                }
                guard scalars[index] == "]" else { throw error("expecting ',' or ']'") }
                index += 1
                return .array(items)
            }
        }

        mutating func hex4() throws -> UInt32 {
            guard index + 4 <= scalars.count else { throw error("invalid \\u escape") }
            var value: UInt32 = 0
            for scalar in scalars[index ..< index + 4] {
                guard let digit = Int(String(scalar), radix: 16) else {
                    throw error("invalid \\u escape")
                }
                value = value * 16 + UInt32(digit)
            }
            index += 4
            return value
        }

        mutating func string() throws -> String {
            index += 1
            var out = String.UnicodeScalarView()
            while true {
                guard index < scalars.count else { throw error("unterminated string") }
                let scalar = scalars[index]
                index += 1
                switch scalar {
                case "\"":
                    return String(out)
                case "\\":
                    guard index < scalars.count else { throw error("unterminated string") }
                    let escape = scalars[index]
                    index += 1
                    switch escape {
                    case "\"": out.append("\"")
                    case "\\": out.append("\\")
                    case "/": out.append("/")
                    case "b": out.append("\u{08}")
                    case "f": out.append("\u{0C}")
                    case "n": out.append("\n")
                    case "r": out.append("\r")
                    case "t": out.append("\t")
                    case "u":
                        var code = try hex4()
                        if (0xD800 ... 0xDBFF).contains(code), index + 1 < scalars.count,
                            scalars[index] == "\\", scalars[index + 1] == "u"
                        {
                            let save = index
                            index += 2
                            let low = try hex4()
                            if (0xDC00 ... 0xDFFF).contains(low) {
                                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                            } else {
                                index = save
                            }
                        }
                        out.append(Unicode.Scalar(code) ?? "\u{FFFD}")
                    default:
                        throw error("invalid escape")
                    }
                default:
                    guard scalar.value >= 0x20 else { throw error("invalid control character") }
                    out.append(scalar)
                }
            }
        }

        mutating func number() throws -> Qwen4ChatJSON {
            let start = index
            var isFloat = false
            if index < scalars.count, scalars[index] == "-" { index += 1 }
            func digits() -> Int {
                let begin = index
                while index < scalars.count, ("0" ... "9").contains(scalars[index]) { index += 1 }
                return index - begin
            }
            guard index < scalars.count else { throw error("expecting value") }
            if scalars[index] == "0" {
                index += 1
            } else if digits() == 0 {
                throw error("expecting value")
            }
            if index < scalars.count, scalars[index] == ".", index + 1 < scalars.count,
                ("0" ... "9").contains(scalars[index + 1])
            {
                index += 1
                _ = digits()
                isFloat = true
            }
            if index < scalars.count, scalars[index] == "e" || scalars[index] == "E" {
                let save = index
                index += 1
                if index < scalars.count, scalars[index] == "+" || scalars[index] == "-" {
                    index += 1
                }
                if digits() == 0 {
                    index = save
                } else {
                    isFloat = true
                }
            }
            let text = String(String.UnicodeScalarView(scalars[start ..< index]))
            if isFloat {
                guard let number = Double(text) else { throw error("invalid number") }
                return .double(number)
            }
            return .integer(text == "-0" ? "0" : text)
        }
    }

    // MARK: Writing (Python `json.dumps(value, ensure_ascii=False)`)

    /// `json.dumps(self, ensure_ascii=False)`: members in order, `", "` and
    /// `": "` separators, non-ASCII text written as is.
    public func pythonJSON() -> String {
        var out = ""
        write(to: &out)
        return out
    }

    private func write(to out: inout String) {
        switch self {
        case .null: out += "null"
        case .bool(let flag): out += flag ? "true" : "false"
        case .integer(let digits): out += digits
        case .double(let number): out += Self.pythonFloat(number, json: true)
        case .string(let text): out += Self.pythonJSONString(text)
        case .array(let items):
            out += "["
            for (offset, item) in items.enumerated() {
                if offset > 0 { out += ", " }
                item.write(to: &out)
            }
            out += "]"
        case .object(let members):
            out += "{"
            for (offset, member) in members.enumerated() {
                if offset > 0 { out += ", " }
                out += Self.pythonJSONString(member.key)
                out += ": "
                member.value.write(to: &out)
            }
            out += "}"
        }
    }

    /// CPython `py_encode_basestring`.
    static func pythonJSONString(_ text: String) -> String {
        var out = String.UnicodeScalarView()
        out.append("\"")
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": out.append(contentsOf: "\\\"".unicodeScalars)
            case "\\": out.append(contentsOf: "\\\\".unicodeScalars)
            case "\n": out.append(contentsOf: "\\n".unicodeScalars)
            case "\r": out.append(contentsOf: "\\r".unicodeScalars)
            case "\t": out.append(contentsOf: "\\t".unicodeScalars)
            case "\u{08}": out.append(contentsOf: "\\b".unicodeScalars)
            case "\u{0C}": out.append(contentsOf: "\\f".unicodeScalars)
            default:
                if scalar.value < 0x20 {
                    let hex = String(scalar.value, radix: 16)
                    out.append(
                        contentsOf: ("\\u" + String(repeating: "0", count: 4 - hex.count) + hex)
                            .unicodeScalars)
                } else {
                    out.append(scalar)
                }
            }
        }
        out.append("\"")
        return String(out)
    }

    /// CPython `float.__repr__` (`json: true` spells non-finite values as `json.dumps` does).
    static func pythonFloat(_ number: Double, json: Bool) -> String {
        if number.isNaN { return json ? "NaN" : "nan" }
        if number.isInfinite {
            return number < 0 ? (json ? "-Infinity" : "-inf") : (json ? "Infinity" : "inf")
        }
        let sign = number.sign == .minus ? "-" : ""
        if number == 0 { return sign + "0.0" }
        // Swift's description is the shortest round-trip digit string, as CPython's repr.
        let text = abs(number).description.lowercased()
        let parts = text.split(separator: "e", maxSplits: 1)
        let exponent = parts.count == 2 ? Int(parts[1]) ?? 0 : 0
        let mantissa = parts[0].split(separator: ".", maxSplits: 1)
        let integral = String(mantissa[0])
        let fraction = mantissa.count == 2 ? String(mantissa[1]) : ""
        var digits = Substring(integral + fraction)
        var point = integral.count + exponent
        while digits.first == "0" {
            digits.removeFirst()
            point -= 1
        }
        while digits.last == "0" { digits.removeLast() }
        let d = String(digits)
        if point <= -4 || point > 16 {
            let e = point - 1
            let m = d.count == 1 ? d : String(d.prefix(1)) + "." + String(d.dropFirst())
            return sign + m + (e < 0 ? "e-" : "e+") + (abs(e) < 10 ? "0" : "") + String(abs(e))
        }
        if point <= 0 { return sign + "0." + String(repeating: "0", count: -point) + d }
        if point >= d.count {
            return sign + d + String(repeating: "0", count: point - d.count) + ".0"
        }
        return sign + String(d.prefix(point)) + "." + String(d.dropFirst(point))
    }

    /// Python `str(value)` for the scalar values tool-call IDs take.
    func pythonStr() -> String {
        switch self {
        case .null: return "None"
        case .bool(let flag): return flag ? "True" : "False"
        case .integer(let digits): return digits
        case .double(let number): return Self.pythonFloat(number, json: false)
        case .string(let text): return text
        // Containers as IDs are not meaningful; JSON keeps them distinct and stable.
        case .array, .object: return pythonJSON()
        }
    }
}

/// Python `str.strip` / `lstrip` / `rstrip` with no argument: the characters
/// for which `str.isspace()` is true. Foundation's `whitespacesAndNewlines`
/// lacks U+001C–U+001F, which Python strips.
enum Qwen4PythonWhitespace {
    static func isSpace(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x09 ... 0x0D, 0x1C ... 0x20, 0x85, 0xA0, 0x1680, 0x2000 ... 0x200A, 0x2028, 0x2029,
            0x202F, 0x205F,
            0x3000:
            return true
        default:
            return false
        }
    }

    static func strip(_ text: String, leading: Bool = true, trailing: Bool = true) -> String {
        let scalars = Array(text.unicodeScalars)
        var start = 0
        var end = scalars.count
        if leading { while start < end, isSpace(scalars[start]) { start += 1 } }
        if trailing { while end > start, isSpace(scalars[end - 1]) { end -= 1 } }
        if start == 0, end == scalars.count { return text }
        return String(String.UnicodeScalarView(scalars[start ..< end]))
    }
}
