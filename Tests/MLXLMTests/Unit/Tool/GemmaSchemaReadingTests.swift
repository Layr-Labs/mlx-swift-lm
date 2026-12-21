import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// The two default Gemma readings: the compatibility reader reads unquoted
    /// scalars by their schema (`DARKBLOOM_GEMMA_COMPAT_SCHEMA_READING`), and a
    /// quoted `true` / `false` / `null` becomes its literal where the declared
    /// type (one, or a list without `string`) demands it
    /// (`DARKBLOOM_GEMMA_QUOTED_LITERALS`). Types change
    /// only from the text the model wrote; nothing is added, dropped or rewritten.
    @Suite(.serialized)
    struct GemmaSchemaReadingTests {
        static func tool(_ properties: [String: any Sendable]) -> [[String: any Sendable]] {
            [
                [
                    "type": "function",
                    "function": [
                        "name": "record",
                        "parameters": [
                            "type": "object",
                            "properties": properties,
                        ] as [String: any Sendable],
                    ] as [String: any Sendable],
                ]
            ]
        }

        static let compatTools = tool([
            "city": ["type": "string"] as [String: any Sendable],
            "version": ["type": "string"] as [String: any Sendable],
            "phone": ["type": "string"] as [String: any Sendable],
            "zip": ["type": "string"] as [String: any Sendable],
            "count": ["type": "integer"] as [String: any Sendable],
            "ratio": ["type": "number"] as [String: any Sendable],
            "flag": ["type": "boolean"] as [String: any Sendable],
            "label": ["type": "string"] as [String: any Sendable],
            "optional": ["type": ["string", "null"]] as [String: any Sendable],
        ])

        /// `city:Paris` has no string markers, so the strict parser refuses
        /// the call and the compatibility reader reads it.
        static let compatCall =
            "<|tool_call>call:record{city:Paris,version:1.10,phone:5551234,zip:02134,count:5.0,"
            + "ratio:0.50,flag:true,label:true,optional:null}<tool_call|>"

        static func arguments(_ content: String, tools: [[String: any Sendable]]) throws -> [String:
            JSONValue]
        {
            try #require(GemmaFunctionParser().parse(content: content, tools: tools)).function
                .arguments
        }

        @Test func ambiguousCompatibilityFieldsKeepTheirText() throws {
            let tools = Self.tool([
                "city": ["type": "string"],
                "count": [
                    "type": "integer", "oneOf": [["type": "string"], ["type": "integer"]],
                ] as [String: any Sendable],
                "flag": ["$ref": "#/$defs/flag", "type": "boolean"],
            ])
            let call = "<|tool_call>call:record{city:Paris,count:5,flag:true}<tool_call|>"
            let fields = try GemmaFunctionParser.$compatSchemaReadingOverride.withValue(true) {
                try Self.arguments(call, tools: tools)
            }
            #expect(fields["count"] == .string("5"))
            #expect(fields["flag"] == .string("true"))
        }

        @Test func theSwitchesDefaultOn() {
            if ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA_COMPAT_SCHEMA_READING"] == nil {
                #expect(GemmaFunctionParser.compatSchemaReadingInProcess)
            }
            if ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA_QUOTED_LITERALS"] == nil {
                #expect(GemmaFunctionParser.quotedLiteralsInProcess)
            }
        }

        /// Off: the compatibility reader keeps each unquoted scalar's text, as
        /// before, whatever its schema says: string fields and typed fields alike
        /// (`deserializeJSON` refuses a top-level scalar).
        @Test func theCompatibilityReaderIsSchemaBlindWhenOff() throws {
            let arguments = try GemmaFunctionParser.$compatSchemaReadingOverride.withValue(false) {
                try Self.arguments(Self.compatCall, tools: Self.compatTools)
            }
            #expect(arguments["version"] == .string("1.10"))
            #expect(arguments["phone"] == .string("5551234"))
            #expect(arguments["label"] == .string("true"))
            #expect(arguments["count"] == .string("5.0"), "a typed field keeps the text too")
            #expect(arguments["flag"] == .string("true"))
            #expect(arguments["optional"] == .string("null"))
        }

        /// On: each unquoted scalar is read by its property's schema. A string
        /// field keeps its exact text (no digit is lost); a typed field keeps
        /// its reading.
        @Test func theCompatibilityReaderKeepsTheExactTextForAStringField() throws {
            let arguments = try GemmaFunctionParser.$compatSchemaReadingOverride.withValue(true) {
                try Self.arguments(Self.compatCall, tools: Self.compatTools)
            }
            #expect(arguments["city"] == .string("Paris"))
            #expect(arguments["version"] == .string("1.10"), "versions keep their trailing zero")
            #expect(arguments["phone"] == .string("5551234"))
            #expect(arguments["zip"] == .string("02134"), "a leading zero is kept")
            #expect(
                arguments["label"] == .string("true"), "a string field keeps the text it was given")
            #expect(
                arguments["count"] == .double(5.0) || arguments["count"] == .int(5),
                "an integer field keeps its JSON reading")
            #expect(arguments["ratio"] == .double(0.5))
            #expect(arguments["flag"] == .bool(true))
            #expect(arguments["optional"] == .null, "a schema that takes null keeps the literal")
            #expect(arguments.count == 9, "nothing is added or dropped")
        }

        static let quotedTools = tool([
            "flag": ["type": "boolean"] as [String: any Sendable],
            "nothing": ["type": "null"] as [String: any Sendable],
            "note": ["type": "string"] as [String: any Sendable],
            "maybe": ["type": ["string", "null"]] as [String: any Sendable],
            "either": ["anyOf": [["type": "boolean"], ["type": "integer"]]]
                as [String: any Sendable],
            "opts": [
                "type": "object",
                "properties": ["verbose": ["type": "boolean"] as [String: any Sendable]],
            ] as [String: any Sendable],
        ])

        static let quotedCall =
            #"<|tool_call>call:record{flag:<|"|>true<|"|>,nothing:<|"|>null<|"|>,note:<|"|>true<|"|>,"#
            + #"maybe:<|"|>null<|"|>,either:<|"|>false<|"|>,opts:{verbose:<|"|>false<|"|>}}<tool_call|>"#

        static let textTools = tool(["text": ["type": "string"] as [String: any Sendable]])
        /// Free text with quotes, braces, an accent and two WRITTEN escapes: in
        /// this raw string `\n` and `\u00e9` are a backslash and their letters,
        /// not a line break and not an accent.
        static let textCall =
            #"<|tool_call>call:record{text:<|"|>line one\nsaid "hi" {x} é \u00e9<|"|>}<tool_call|>"#

        /// Free text keeps its exact spelling with both switches on or off.
        @Test func freeTextKeepsItsSpelling() throws {
            for on in [false, true] {
                let arguments = try GemmaFunctionParser.$quotedLiteralsOverride.withValue(on) {
                    try GemmaFunctionParser.$compatSchemaReadingOverride.withValue(on) {
                        try Self.arguments(Self.textCall, tools: Self.textTools)
                    }
                }
                #expect(
                    arguments == ["text": .string(#"line one\nsaid "hi" {x} é \u00e9"#)], "\(on)")
            }
        }

        /// Free text with a REAL line break (`\#n` in these raw strings), quotes,
        /// braces, a comma and an accent, as the strict parser reads it and, in
        /// a call with one unquoted word (`city:Paris`), as the compatibility
        /// reader reads it.
        static let lineBreakText = "line one\nsaid \"hi\", {x} é"
        static let lineBreakTools = tool([
            "city": ["type": "string"] as [String: any Sendable],
            "text": ["type": "string"] as [String: any Sendable],
        ])
        static let strictLineBreakCall =
            #"<|tool_call>call:record{text:<|"|>line one\#nsaid "hi", {x} é<|"|>}<tool_call|>"#
        static let compatLineBreakCall =
            #"<|tool_call>call:record{city:Paris,text:<|"|>line one\#nsaid "hi", {x} é<|"|>}<tool_call|>"#

        /// A real line break is kept, in both paths, with both switches on or off.
        @Test func aRealLineBreakIsKeptInBothPaths() throws {
            #expect(Self.lineBreakText.contains("\n") && !Self.lineBreakText.contains("\\"))
            #expect(
                Self.strictLineBreakCall.contains("\n") && Self.compatLineBreakCall.contains("\n"))
            for on in [false, true] {
                let (strict, compat) = try GemmaFunctionParser.$quotedLiteralsOverride.withValue(on)
                {
                    try GemmaFunctionParser.$compatSchemaReadingOverride.withValue(on) {
                        try (
                            Self.arguments(Self.strictLineBreakCall, tools: Self.lineBreakTools),
                            Self.arguments(Self.compatLineBreakCall, tools: Self.lineBreakTools)
                        )
                    }
                }
                #expect(strict == ["text": .string(Self.lineBreakText)], "strict, \(on)")
                #expect(
                    compat == ["city": .string("Paris"), "text": .string(Self.lineBreakText)],
                    "compatibility, \(on)")
            }
        }

        /// The compatibility reader leaves a nested value as it read it before,
        /// with the switches on or off: only unquoted scalars are read by schema.
        static let nestedTools = tool([
            "city": ["type": "string"] as [String: any Sendable],
            "opts": [
                "type": "object",
                "properties": [
                    "verbose": ["type": "boolean"] as [String: any Sendable],
                    "name": ["type": "string"] as [String: any Sendable],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ])
        static let compatNestedCall =
            #"<|tool_call>call:record{city:Paris,opts:{"verbose":true,"name":"x"}}<tool_call|>"#

        @Test func theCompatibilityReaderLeavesANestedValueUnchanged() throws {
            let off = try GemmaFunctionParser.$quotedLiteralsOverride.withValue(false) {
                try GemmaFunctionParser.$compatSchemaReadingOverride.withValue(false) {
                    try Self.arguments(Self.compatNestedCall, tools: Self.nestedTools)
                }
            }
            let on = try GemmaFunctionParser.$quotedLiteralsOverride.withValue(true) {
                try GemmaFunctionParser.$compatSchemaReadingOverride.withValue(true) {
                    try Self.arguments(Self.compatNestedCall, tools: Self.nestedTools)
                }
            }
            #expect(on == off, "a nested value reads the same on and off")
            guard case .object(let nested)? = on["opts"] else {
                Issue.record("opts is not an object: \(String(describing: on["opts"]))")
                return
            }
            #expect(nested["name"] == .string("x"))
            #expect(nested.count == 2, "nothing is added or dropped")
            #expect(on.count == 2)
        }

        /// An empty string stays an empty string: quoted in the strict path,
        /// quoted and unquoted (`label:`) in the compatibility reader, with the
        /// switches on or off.
        static let emptyTools = tool([
            "city": ["type": "string"] as [String: any Sendable],
            "note": ["type": "string"] as [String: any Sendable],
            "label": ["type": "string"] as [String: any Sendable],
            "count": ["type": "integer"] as [String: any Sendable],
        ])
        static let strictEmptyCall = #"<|tool_call>call:record{note:<|"|><|"|>}<tool_call|>"#
        static let compatEmptyCall =
            #"<|tool_call>call:record{city:Paris,note:<|"|><|"|>,label:,count:1}<tool_call|>"#

        @Test func anEmptyStringStaysEmpty() throws {
            for on in [false, true] {
                let (strict, compat) = try GemmaFunctionParser.$quotedLiteralsOverride.withValue(on)
                {
                    try GemmaFunctionParser.$compatSchemaReadingOverride.withValue(on) {
                        try (
                            Self.arguments(Self.strictEmptyCall, tools: Self.emptyTools),
                            Self.arguments(Self.compatEmptyCall, tools: Self.emptyTools)
                        )
                    }
                }
                #expect(strict == ["note": .string("")], "strict, \(on)")
                #expect(compat["note"] == .string(""), "compatibility, quoted, \(on)")
                #expect(compat["label"] == .string(""), "compatibility, unquoted, \(on)")
                if on {
                    #expect(compat["count"] == .int(1) || compat["count"] == .double(1), "\(on)")
                } else {
                    #expect(compat["count"] == .string("1"), "off, the text, as before")
                }
                #expect(compat.count == 4, "nothing is added or dropped, \(on)")
            }
        }

        /// Today's rule, unchanged and labelled: where a field's types admit a
        /// number beside a string, an unquoted `1.10` keeps its JSON reading,
        /// 1.1, in the strict path and, with the switch on, in the compatibility
        /// reader (`bareLiteral` keeps the reading when the schema admits its
        /// type). Only a field that does not admit the number keeps the text.
        static let unionTools = tool([
            "city": ["type": "string"] as [String: any Sendable],
            "v": ["type": ["string", "number"]] as [String: any Sendable],
        ])

        @Test func aStringOrNumberFieldKeepsTheJSONReading() throws {
            let strict = try Self.arguments(
                "<|tool_call>call:record{v:1.10}<tool_call|>", tools: Self.unionTools)
            let compat = try GemmaFunctionParser.$compatSchemaReadingOverride.withValue(true) {
                try Self.arguments(
                    "<|tool_call>call:record{city:Paris,v:1.10}<tool_call|>", tools: Self.unionTools
                )
            }
            #expect(strict["v"] == .double(1.1))
            #expect(compat["v"] == .double(1.1))
        }

        /// On: a quoted literal becomes the literal only where the one declared
        /// type demands it; a string field, a union and a combinator keep the text.
        @Test func aQuotedLiteralBecomesItsTypeOnlyWhereTheSchemaDemandsIt() throws {
            let arguments = try GemmaFunctionParser.$quotedLiteralsOverride.withValue(true) {
                try Self.arguments(Self.quotedCall, tools: Self.quotedTools)
            }
            #expect(arguments["flag"] == .bool(true))
            #expect(arguments["nothing"] == .null)
            #expect(arguments["note"] == .string("true"), "a string field never changes")
            #expect(
                arguments["maybe"] == .string("null"), "a type that takes a string keeps the text")
            #expect(arguments["either"] == .string("false"), "no guess inside anyOf")
            #expect(
                arguments["opts"] == .object(["verbose": .bool(false)]), "nested properties too")
            #expect(arguments.count == 6, "nothing is added or dropped")
        }

        /// Off: every quoted value stays a string, as before.
        @Test func quotedLiteralsStayStringsWhenOff() throws {
            let arguments = try GemmaFunctionParser.$quotedLiteralsOverride.withValue(false) {
                try Self.arguments(Self.quotedCall, tools: Self.quotedTools)
            }
            #expect(arguments["flag"] == .string("true"))
            #expect(arguments["nothing"] == .string("null"))
            #expect(arguments["opts"] == .object(["verbose": .string("false")]))
        }

        /// A declared type list without `string` is unambiguous for the three
        /// spellings: each becomes its literal only where its own type is listed.
        @Test func aTypeListWithoutStringIsUnambiguous() {
            GemmaFunctionParser.$quotedLiteralsOverride.withValue(true) {
                let booleanOrNull: [String: any Sendable] = ["type": ["boolean", "null"]]
                #expect(
                    GemmaFunctionParser.quotedLiteralReading("true", schema: booleanOrNull)
                        == .bool(true))
                #expect(
                    GemmaFunctionParser.quotedLiteralReading("null", schema: booleanOrNull) == .null
                )
                let booleanOrInteger: [String: any Sendable] = ["type": ["boolean", "integer"]]
                #expect(
                    GemmaFunctionParser.quotedLiteralReading("false", schema: booleanOrInteger)
                        == .bool(false))
                #expect(
                    GemmaFunctionParser.quotedLiteralReading("null", schema: booleanOrInteger)
                        == nil,
                    "null is not among its types")
                let integerOrNull: [String: any Sendable] = ["type": ["integer", "null"]]
                #expect(
                    GemmaFunctionParser.quotedLiteralReading("true", schema: integerOrNull) == nil,
                    "boolean is not among its types")
            }
        }

        /// The literal reading is exact: other spellings and other texts keep the string.
        @Test func onlyTheExactSpellingConverts() {
            GemmaFunctionParser.$quotedLiteralsOverride.withValue(true) {
                let boolean: [String: any Sendable] = ["type": "boolean"]
                #expect(
                    GemmaFunctionParser.quotedLiteralReading("true", schema: boolean) == .bool(true)
                )
                #expect(GemmaFunctionParser.quotedLiteralReading("True", schema: boolean) == nil)
                #expect(GemmaFunctionParser.quotedLiteralReading(" true", schema: boolean) == nil)
                #expect(GemmaFunctionParser.quotedLiteralReading("yes", schema: boolean) == nil)
                #expect(GemmaFunctionParser.quotedLiteralReading("true", schema: nil) == nil)
                #expect(
                    GemmaFunctionParser.quotedLiteralReading(
                        "true", schema: ["type": ["boolean", "string"]]) == nil)
            }
        }
    }
}
