import Foundation
import Testing

/// Source checks for kernels that zero their threadgroup arrays with
/// `threadgroup_clear` (`ThreadgroupScratch.metalSource`).
enum ThreadgroupClearAssertions {
    /// The names of the threadgroup arrays that `body` declares.
    static func declaredArrays(_ body: String) -> [String] {
        withoutComments(body).matches(of: /threadgroup[ \t]+[\w:<>, ]+?[ \t]+(\w+)[ \t]*\[/)
            .map { String($0.1) }
    }

    /// `body` without its `//` and `/* */` comments.
    static func withoutComments(_ body: String) -> String {
        body.replacing(/\/\*[\s\S]*?\*\//, with: "").replacing(/\/\/[^\n]*/, with: "")
    }

    /// Checks that every threadgroup array in `body` is `alignas(16)`, that one
    /// `threadgroup_clear` names it, and that the call comes after every other
    /// mention of the array. A `return` may only come before the first use of
    /// any array, where a comment says the whole threadgroup exits there.
    static func expectClearsEveryArray(
        _ kernel: String, _ body: String,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let note = body.contains("The whole threadgroup returns here")
        let body = withoutComments(body)
        let declared = declaredArrays(body)
        #expect(!declared.isEmpty, "\(kernel)", sourceLocation: sourceLocation)
        let calls = body.matches(of: /threadgroup_clear\(([^;]*)\);/)
        let inCall = { (range: Range<String.Index>) in
            calls.contains { $0.range.contains(range.lowerBound) }
        }
        var firstUse = body.endIndex
        for name in declared {
            #expect(
                body.contains(
                    try Regex(
                        "alignas\\(16\\)[ \\t]+threadgroup[ \\t]+[\\w:<>, ]+?[ \\t]+\(name)[ \\t]*\\["
                    )),
                "\(kernel): \(name) is not alignas(16)", sourceLocation: sourceLocation)
            let clears = calls.filter { call in
                call.1.split(separator: ",").dropFirst(2).contains {
                    $0.trimmingCharacters(in: .whitespacesAndNewlines) == name
                }
            }
            try #require(
                clears.count == 1, "\(kernel): \(name) is cleared \(clears.count) times",
                sourceLocation: sourceLocation)
            let mentions = body.matches(of: try Regex("\\b\(name)\\b")).map(\.range)
                .filter { !inCall($0) }
            let uses = mentions.dropFirst()
            if let use = uses.first { firstUse = min(firstUse, use.lowerBound) }
            let last = try #require(mentions.last, sourceLocation: sourceLocation)
            #expect(
                last.upperBound <= clears[0].range.lowerBound,
                "\(kernel): \(name) is used after its clear", sourceLocation: sourceLocation)
        }
        let exits = body.matches(of: /\breturn\b/)
        if !exits.isEmpty {
            #expect(
                note,
                "\(kernel): an early return without a whole-threadgroup note",
                sourceLocation: sourceLocation)
        }
        for exit in exits {
            #expect(
                exit.range.lowerBound < firstUse,
                "\(kernel): a return after the arrays are in use", sourceLocation: sourceLocation)
        }
    }
}
