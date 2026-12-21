// Copyright © 2026 Eigen Labs Inc.

import XCTest

@testable import MLXLMCommon

/// A `<think>` span that opens only before the answer
/// (`Span.opensOnlyBeforeText`): a `<think>` the answer writes is answer text,
/// so stops still match after it.
final class CBv2StopHoldbackLeadingSpanTests: XCTestCase {

    private func scope(startingInside: Bool = false, leading: Bool = true) -> CBv2StopStringScope {
        CBv2StopStringScope(
            excluding: [
                .init(opener: "<think>", closers: ["</think>"], opensOnlyBeforeText: leading),
                .init(opener: "<tool_call>", closers: ["</tool_call>"]),
            ], startingInside: startingInside)
    }

    private func run(
        _ chunks: [String], stops: [String], scope: CBv2StopStringScope
    ) -> (text: String, stopped: Bool) {
        let holdback = StopHoldback(stopStrings: stops, scope: scope)
        var text = ""
        for chunk in chunks {
            let scan = holdback.ingest(chunk)
            text += scan.text
            if scan.stopped { return (text, true) }
        }
        return (text + holdback.flush(), false)
    }

    private func chunks(_ text: String, size: Int) -> [String] {
        stride(from: 0, to: text.count, by: size).map { String(text.dropFirst($0).prefix(size)) }
    }

    func testAnOpenerAfterAnswerTextIsAnswerText() {
        let output = "Wrap it in <think> tags. END </think> and <think> again END"
        for size in [1, 2, 3, 7, output.count] {
            let result = run(chunks(output, size: size), stops: ["END"], scope: scope())
            XCTAssertTrue(result.stopped, "chunk size \(size)")
            XCTAssertEqual(result.text, "Wrap it in <think> tags. ", "chunk size \(size)")
        }
        let before = run([output], stops: ["END"], scope: scope(leading: false))
        XCTAssertEqual(
            before.text, "Wrap it in <think> tags. END </think> and <think> again END",
            "without the option the opener hides the answer's stops")
        XCTAssertFalse(before.stopped)
    }

    func testAnOpenerBeforeAnyTextStillOpens() {
        for lead in ["", "\n\n", " \t\r\n", "</think>\n", "\n</think></think>"] {
            let output = lead + "<think>a. END b</think>Answer. END x"
            for size in [1, 3, output.count] {
                let result = run(chunks(output, size: size), stops: ["END"], scope: scope())
                XCTAssertTrue(result.stopped, "\(lead.debugDescription) chunk size \(size)")
                XCTAssertEqual(
                    result.text, lead + "<think>a. END b</think>Answer. ",
                    "\(lead.debugDescription) chunk size \(size)")
            }
        }
    }

    func testAfterAThoughtAnOpenerReopens() {
        let thought = "plan</think>Answer <think>more. END</think> done END"
        let inside = run([thought], stops: ["END"], scope: scope(startingInside: true))
        XCTAssertEqual(inside.text, "plan</think>Answer <think>more. END</think> done ")
        XCTAssertTrue(inside.stopped)
        let opened = run(["<think>" + thought], stops: ["END"], scope: scope())
        XCTAssertEqual(opened.text, "<think>" + inside.text)
        XCTAssertTrue(opened.stopped)
    }

    func testACallFrameStartsTheAnswer() {
        let output = "<tool_call>{\"a\":\"END\"}</tool_call>\n<think>x END y"
        let result = run([output], stops: ["END"], scope: scope())
        XCTAssertTrue(result.stopped)
        XCTAssertEqual(result.text, "<tool_call>{\"a\":\"END\"}</tool_call>\n<think>x ")
    }

    func testChunkingNeverChangesTheResult() {
        let outputs = [
            "Answer <think>x END</think> y END",
            "\n<think>a END</think>\n\nB <think>c END</think> END",
            "</think><think>a END</think>B END",
            "ok <thi",
            "<tool_call>END</tool_call><think>END",
        ]
        for output in outputs {
            for startingInside in [false, true] {
                let spans = scope(startingInside: startingInside)
                for stops in [["END"], ["\n\n"], ["k>"]] {
                    let whole = run([output], stops: stops, scope: spans)
                    for size in [1, 2, 3, 7] {
                        let chunked = run(chunks(output, size: size), stops: stops, scope: spans)
                        XCTAssertEqual(chunked.text, whole.text, "\(output) \(stops) \(size)")
                        XCTAssertEqual(chunked.stopped, whole.stopped, "\(output) \(stops) \(size)")
                    }
                }
            }
        }
    }
}
