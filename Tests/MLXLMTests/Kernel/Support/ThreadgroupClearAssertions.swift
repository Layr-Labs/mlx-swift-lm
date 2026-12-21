import Foundation
import Testing

/// Source checks for kernels that zero their threadgroup arrays with
/// `threadgroup_clear` (`ThreadgroupScratch.metalSource`).
enum ThreadgroupClearAssertions {
    /// The names of the threadgroup arrays that `body` declares.
    static func declaredArrays(_ body: String) -> [String] {
        withoutComments(body).matches(of: /\bthreadgroup[ \t]+[\w:<>, ]+?[ \t]+(\w+\s*\[[^;]*);/)
            .flatMap { declaration in
                String(declaration.1).matches(of: /(?:^|,)\s*(\w+)\s*\[/).map { String($0.1) }
            }
    }

    /// `body` without its `//` and `/* */` comments.
    static func withoutComments(_ body: String) -> String {
        body.replacing(/\/\*[\s\S]*?\*\//, with: "").replacing(/\/\/[^\n]*/, with: "")
    }

    /// A call that zeroes whole arrays: `threadgroup_clear` (`ThreadgroupScratch`), or
    /// `threadgroup_clear_exit` and `threadgroup_zero_exit` (`Inkling2Scratch`), which
    /// leave out the closing barrier at a kernel's exit.
    static var arrayClear: Regex<(Substring, Substring)> {
        /threadgroup_(?:clear|clear_exit|zero_exit)\(([^;]*)\);/
    }

    /// Any zeroing call, whole arrays or owned elements.
    static var zeroing: Regex<(Substring, Substring)> {
        /threadgroup_(?:clear|clear_exit|zero_span|zero_exit|zero_owned|zero_owned_arrays)\(([^;]*)\);/
    }

    /// A barrier, or a clear that contains one.
    static var barrierOrClear: Regex<Substring> {
        /threadgroup_barrier\([^;]*mem_threadgroup[^;]*\);|\bTGB;|threadgroup_clear(?:_exit)?\(/
    }

    /// Checks that a zeroing call names every threadgroup array in `body`, that no
    /// mention follows the last such call, and that every array zeroed whole (not
    /// element by element) is `alignas(16)`. Each `threadgroup_zero_exit` must
    /// directly follow a barrier.
    static func expectZeroesEveryArray(
        _ kernel: String, _ body: String,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let body = withoutComments(body)
        try expectZeroExitsFollowBarriers(kernel, body, sourceLocation: sourceLocation)
        let declared = declaredArrays(body)
        #expect(!declared.isEmpty, "\(kernel)", sourceLocation: sourceLocation)
        let calls = body.matches(of: zeroing)
        for name in Set(declared) {
            let word = try Regex("\\b\(name)\\b")
            let named = calls.filter { $0.1.contains(word) }
            let last = try #require(
                named.last, "\(kernel): \(name) is never zeroed", sourceLocation: sourceLocation)
            #expect(
                !body[last.range.upperBound...].contains(word),
                "\(kernel): \(name) is used after it is zeroed", sourceLocation: sourceLocation)
            let whole = named.contains {
                !$0.0.hasPrefix("threadgroup_zero_owned(")
                    && !$0.0.hasPrefix("threadgroup_zero_span(")
            }
            if whole {
                #expect(
                    body.contains(
                        try Regex(
                            "alignas\\(16\\)[ \\t]+threadgroup[ \\t]+[\\w:<>, ]+?[ \\t]+\(name)[ \\t]*\\["
                        )),
                    "\(kernel): \(name) is not alignas(16)", sourceLocation: sourceLocation)
            }
        }
    }

    /// A barrier that orders threadgroup memory: an explicit one, the certified NAX
    /// kernels' `TGB` macro, or a `threadgroup_clear_exit`, which starts with one.
    static var zeroExitAnchor: Regex<Substring> {
        /threadgroup_barrier\([^;]*mem_threadgroup[^;]*\);|\bTGB;|threadgroup_clear_exit\([^;]*\);/
    }

    /// Checks that each `threadgroup_zero_exit` in `body`, which has no barrier of
    /// its own, follows a barrier with nothing between them but other zeroing,
    /// closing braces and `if constexpr` branches.
    static func expectZeroExitsFollowBarriers(
        _ kernel: String, _ body: String,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let body = withoutComments(body)
        for call in body.matches(of: /threadgroup_zero_exit\(/) {
            let before = body[..<call.range.lowerBound]
            let barrier = try #require(
                before.ranges(of: zeroExitAnchor).last,
                "\(kernel): threadgroup_zero_exit with no barrier before it",
                sourceLocation: sourceLocation)
            let between = before[barrier.upperBound...]
                .replacing(/threadgroup_zero_(?:span|exit)\([^;]*\);/, with: "")
                .replacing(/if constexpr \([^()]*\)\s*\{|\belse\s*\{/, with: "")
                .filter { !$0.isWhitespace && $0 != "}" }
            #expect(
                between.isEmpty,
                "\(kernel): threadgroup_zero_exit does not directly follow a barrier: \(between)",
                sourceLocation: sourceLocation)
        }
    }

    /// Checks that every threadgroup array in `body` is `alignas(16)`, that one
    /// array clear names it, and that the call comes after every other mention
    /// of the array. A `threadgroup_zero_exit` must directly follow a barrier. A
    /// `return` may only come before the first use of any array, where a comment
    /// says the whole threadgroup exits there.
    static func expectClearsEveryArray(
        _ kernel: String, _ body: String,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let note = body.contains("The whole threadgroup returns here")
        let body = withoutComments(body)
        let declared = declaredArrays(body)
        #expect(!declared.isEmpty, "\(kernel)", sourceLocation: sourceLocation)
        try expectZeroExitsFollowBarriers(kernel, body, sourceLocation: sourceLocation)
        let calls = body.matches(of: arrayClear)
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
