// Copyright © 2026 Eigen Labs.

import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {

    /// Each tool-parser fix's kill switch restores today's behaviour for every
    /// class the fix covers. With the switch off, the class's one-line repro
    /// (`ToolCallFuzz.Probe`, the same one that decides whether the fuzz
    /// treats the class as a known issue) fails as it did before the fix; with
    /// it on, it passes. The fuzz itself stays green with a switch off: its
    /// known issues follow the repro, so the classes come back as known
    /// issues and nothing else fails.
    ///
    /// The switches are read once per process; tests flip them in-process
    /// through their `@TaskLocal` overrides.
    @Suite
    struct ToolParserFixesKillSwitchTests {
        typealias Format = QwenToolCallFuzzTests.Format
        typealias KnownIssue = ToolCallFuzz.KnownIssue

        /// A fix: its switch, applied for the duration of `body` with every
        /// other switch on, and the classes it covers on each format.
        struct Fix: CustomTestStringConvertible, Sendable {
            let name: String
            let classes: @Sendable (Format) -> [KnownIssue]
            let withSwitch: @Sendable (_ on: Bool, _ body: () -> Void) -> Void
            var testDescription: String { name }

            /// F7, `DARKBLOOM_TOOL_ARGUMENT_ORDER`: arguments keep generation
            /// order (Qwen XML; the JSON dialect also needs the parser fixes).
            static let argumentOrder = Fix(
                name: "DARKBLOOM_TOOL_ARGUMENT_ORDER",
                classes: { format in
                    format == .qwen35
                        ? [.argumentOrderXML, .argumentOrderJSON] : [.argumentOrderXML]
                },
                withSwitch: { on, body in
                    ToolParserFixes.$override.withValue(true) {
                        ToolArgumentOrder.$override.withValue(on) { body() }
                    }
                })

            /// `DARKBLOOM_TOOL_PARSER_FIXES`: every parser fix of the fuzz's classes.
            static let parserFixes = Fix(
                name: "DARKBLOOM_TOOL_PARSER_FIXES",
                classes: { format in
                    var classes: [KnownIssue] = [
                        .heldStart, .repeatedParameter, .carriageReturnBeforeFramingNewline,
                        .byteOrderMarkDropped,
                        .spaceInParameterName, .spaceInFunctionName, .prependMarkInValue,
                        .prependMark,
                    ]
                    // Nemotron read a call cut inside its end tag before.
                    if format != .nemotron { classes.append(.cutInsideEndTag) }
                    // Only .xmlFunction's end-of-generation parse split a frame at a start tag in a value.
                    if format == .xmlFunction { classes.append(.startTagInValueAtEOS) }
                    // .qwen35 closes frames structurally, by scalar already.
                    if format != .qwen35 { classes.append(.combiningMarkAfterCloseTag) }
                    // .qwen35 already kept the text before an open frame; only it reads the JSON dialect.
                    if format != .qwen35 {
                        classes.append(.textBeforeOpenFrame)
                    } else {
                        classes.append(.argumentOrderJSON)
                    }
                    return classes
                },
                withSwitch: { on, body in
                    ToolArgumentOrder.$override.withValue(true) {
                        ToolParserFixes.$override.withValue(on) { body() }
                    }
                })

            static let all = [argumentOrder, parserFixes]
        }

        @Test(arguments: Fix.all, Format.allCases)
        func switchOffRestoresTodaysBehaviour(fix: Fix, format: Format) {
            for issue in fix.classes(format) {
                fix.withSwitch(false) {
                    #expect(
                        issue.isPresent(on: format.toolFormat),
                        "\(fix.name)=0 must restore \(issue.name) on \(format)")
                }
                fix.withSwitch(true) {
                    #expect(
                        !issue.isPresent(on: format.toolFormat),
                        "\(fix.name) on must fix \(issue.name) on \(format)")
                }
            }
        }

        /// With a switch off the fuzz is still green: the classes it covers
        /// come back as known issues, nothing else fails.
        @Test(arguments: Fix.all, Format.allCases)
        func fuzzStaysGreenWithTheSwitchOff(fix: Fix, format: Format) {
            fix.withSwitch(false) {
                let fuzz = QwenToolCallFuzzTests()
                fuzz.parserReadsEveryFrame(format: format)
                fuzz.completeCallsEqualTheGeneratedCalls(format: format)
                fuzz.completeCallsKeepTheGenerationOrder(format: format)
                if format.streams {
                    fuzz.streamedCallsEqualTheGeneratedCalls(format: format)
                    fuzz.streamedArgumentsAreTheSentArgumentsByteForByte(format: format)
                }
            }
        }
    }
}
