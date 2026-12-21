import Foundation
import Testing

/// Source checks for kernel bodies that zero their threadgroup memory with
/// `threadgroup_clear` and `threadgroup_zero_span` from
/// `ThreadgroupScratch.metalSource`.
enum ThreadgroupScratchSourceCheck {
    /// The threadgroup arrays `body` declares, in order.
    static func arrays(in body: String) -> [String] {
        body.matches(of: /threadgroup \w+ (\w+)\[/).map { String($0.1) }
    }

    /// The threadgroup scalars `body` declares, in order.
    static func scalars(in body: String) -> [String] {
        body.matches(of: /threadgroup \w+ (\w+);/).map { String($0.1) }
    }

    /// Checks that every threadgroup array is `alignas(16)` and named in a
    /// `threadgroup_clear` after its last use; that every scalar is zeroed with
    /// `threadgroup_zero_span` after the last clear; and that any `return`
    /// after the first declaration directly follows a clear of every array.
    static func expectClearsEveryArray(
        _ body: String, kernel: String, sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let declared = arrays(in: body)
        #expect(!declared.isEmpty, "\(kernel)", sourceLocation: sourceLocation)
        let calls = body.matches(of: /threadgroup_clear\(([^;]*)\);/)
        func names(_ call: Substring) -> [String] {
            call.split(separator: ",").dropFirst(2).map {
                $0.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }

        for name in declared {
            #expect(
                body.contains(try Regex("alignas\\(16\\) threadgroup \\w+ \(name)\\[")),
                "\(kernel): \(name) is not alignas(16)", sourceLocation: sourceLocation)
            guard let clear = calls.last(where: { names($0.1).contains(name) }) else {
                Issue.record("\(kernel): no clear names \(name)", sourceLocation: sourceLocation)
                continue
            }
            #expect(
                !body[clear.range.upperBound...].contains(try Regex("\\b\(name)\\b")),
                "\(kernel): \(name) is used after its clear", sourceLocation: sourceLocation)
        }

        let lastClear = calls.last?.range.upperBound ?? body.startIndex
        for name in scalars(in: body) {
            let zeroing = try Regex("threadgroup_zero_span\\(&\(name),[^;]*\\);")
            let last = body.matches(of: zeroing).last
            #expect(
                last.map { $0.range.lowerBound >= lastClear } ?? false,
                "\(kernel): \(name) is not zeroed after the last clear",
                sourceLocation: sourceLocation)
            if let last {
                #expect(
                    !body[last.range.upperBound...].contains(try Regex("\\b\(name)\\b")),
                    "\(kernel): \(name) is used after it is zeroed", sourceLocation: sourceLocation)
            }
        }

        // An exit after the declarations is taken by the whole threadgroup and
        // clears everything first.
        guard let first = body.firstMatch(of: /threadgroup \w+ \w+[\[;]/) else { return }
        for exit in body[first.range.lowerBound...].matches(of: /\breturn\b/) {
            let before = body[..<exit.range.lowerBound]
            let clear = before.firstMatch(
                of: /threadgroup_clear\(([^;]*)\);(\s*threadgroup_zero_span\([^;]*\);)*\s*$/)
            #expect(
                clear.map { Set(names($0.1)).isSuperset(of: declared) } ?? false,
                "\(kernel): a return does not follow a clear of every array",
                sourceLocation: sourceLocation)
        }
    }

    /// `body` without its clears, scalar zeroing and `alignas(16)` qualifiers:
    /// the kernel as it was before it cleared its threadgroup memory, to
    /// compare outputs against.
    static func uncleared(_ body: String) -> String {
        body.replacing(/\n[ \t]*threadgroup_(clear|zero_span)\([^;]*\);/, with: "")
            .replacing("alignas(16) threadgroup ", with: "threadgroup ")
    }
}
