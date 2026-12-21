import Foundation

/// Reads, from the Swift sources, the values that key MLX's custom-kernel
/// cache, for `Qwen4KernelVariantGuardTests`.
///
/// In the pinned MLX (`backend/common/metal_kernel.cpp`, `metal_kernel`) a
/// custom kernel's compiled library is keyed by its name, its template
/// arguments, its inputs' dtypes and passing classes, its output dtypes and
/// the hash of its source. Grids, threadgroups and input / output shapes are
/// not in the key. So a number reaches the key, and a new value of it
/// compiles a new Metal library on the request path, in two ways:
/// - as a template argument, `("NAME", value)` in a `template:` list;
/// - written into a kernel's name or source, `\(value)` in a string that
///   becomes the `name:` or `source:` of `MLXFast.metalKernel`.
///
/// The scan finds both kinds of site and, for each, the local `let` / `var`
/// bindings the value comes from, so a test can ask whether it reads a
/// per-call quantity (a shape, a count, a length, an offset). It reads text,
/// not types, so:
/// - a value passed in through a function's parameter is judged by the
///   parameter's name (`length`, `rows`, `tokens`, `…Count` read as per call);
/// - a function's result is not followed into the function; only its
///   arguments are judged.
/// No model is built and no GPU is needed.
enum KernelKeyScan {
    /// One value that keys a kernel compile.
    struct Site: Hashable, Sendable, CustomStringConvertible {
        enum Kind: String, Sendable { case template, interpolation }
        /// Relative to the package root.
        let file: String
        let line: Int
        let kind: Kind
        /// The template argument's name; empty for an interpolation.
        let name: String
        /// The value as written, whitespace collapsed.
        let expression: String
        /// `expression` followed by the bindings it reads, each `⟨…⟩`.
        let resolved: String
        /// The value's code with its bindings substituted (see `Resolution`).
        let leaf: String
        var literalPrefix: String? = nil

        var fileName: String { String(file.split(separator: "/").last ?? "") }
        var location: String { "\(file):\(line)" }
        var description: String {
            kind == .template
                ? "\(location) template (\"\(name)\", \(expression))"
                : "\(location) \\(\(expression)) in a kernel name or source"
        }
    }

    /// One string literal: where it is, and its interpolations' code.
    struct Literal {
        let range: Range<Int>
        let content: Range<Int>
        let multiline: Bool
        var interpolations: [Range<Int>]
    }

    /// A Swift file with its comments, string literals and interpolations located.
    struct Lexed {
        let bytes: [UInt8]
        /// Per byte: 0 code, 1 comment, 2 string text, 3 code inside an interpolation.
        private(set) var kinds: [UInt8]
        private(set) var literals: [Literal] = []
        let lineStarts: [Int]
        /// The code as ASCII with comments and string text blanked; byte offsets
        /// (and so `NSRange` offsets) are the source's.
        private(set) var masked = ""
        /// `masked` as bytes.
        private(set) var maskedBytes: [UInt8] = []

        init(_ text: String) {
            bytes = Array(text.utf8)
            kinds = Array(repeating: 0, count: bytes.count)
            var starts = [0]
            for (i, b) in bytes.enumerated() where b == 10 { starts.append(i + 1) }
            lineStarts = starts
            var i = 0
            lexCode(&i, interpolated: false)
            literals.sort { $0.range.lowerBound < $1.range.lowerBound }
            var m = bytes
            for k in m.indices {
                if kinds[k] == 1 || kinds[k] == 2 {
                    if m[k] != 10 { m[k] = 32 }
                } else if m[k] >= 0x80 {
                    m[k] = 95
                }
            }
            masked = String(decoding: m, as: UTF8.self)
            maskedBytes = m
        }

        private mutating func lexCode(_ i: inout Int, interpolated: Bool) {
            var depth = 0
            let n = bytes.count
            while i < n {
                let c = bytes[i]
                if c == 47, i + 1 < n, bytes[i + 1] == 47 {
                    while i < n, bytes[i] != 10 {
                        kinds[i] = 1
                        i += 1
                    }
                    continue
                }
                if c == 47, i + 1 < n, bytes[i + 1] == 42 {
                    var nest = 0
                    while i < n {
                        if bytes[i] == 47, i + 1 < n, bytes[i + 1] == 42 {
                            nest += 1
                            kinds[i] = 1
                            kinds[i + 1] = 1
                            i += 2
                            continue
                        }
                        if bytes[i] == 42, i + 1 < n, bytes[i + 1] == 47 {
                            nest -= 1
                            kinds[i] = 1
                            kinds[i + 1] = 1
                            i += 2
                            if nest == 0 { break }
                            continue
                        }
                        kinds[i] = 1
                        i += 1
                    }
                    continue
                }
                if c == 34 || (c == 35 && rawStringStarts(at: i)) {
                    lexString(&i)
                    continue
                }
                if interpolated {
                    kinds[i] = 3
                    if c == 40 {
                        depth += 1
                    } else if c == 41 {
                        if depth == 0 { return }
                        depth -= 1
                    }
                }
                i += 1
            }
        }

        private func rawStringStarts(at i: Int) -> Bool {
            var j = i
            while j < bytes.count, bytes[j] == 35 { j += 1 }
            return j < bytes.count && bytes[j] == 34
        }

        private mutating func lexString(_ i: inout Int) {
            let n = bytes.count
            let start = i
            var hashes = 0
            while i < n, bytes[i] == 35 {
                hashes += 1
                i += 1
            }
            let multiline = i + 2 < n && bytes[i + 1] == 34 && bytes[i + 2] == 34
            let opener = i + (multiline ? 3 : 1)
            for k in start ..< min(opener, n) { kinds[k] = 2 }
            i = opener
            var interpolations: [Range<Int>] = []
            while i < n {
                let c = bytes[i]
                if c == 92 {
                    var j = i + 1
                    var h = 0
                    while h < hashes, j < n, bytes[j] == 35 {
                        h += 1
                        j += 1
                    }
                    if h == hashes, j < n {
                        for k in i ... j { kinds[k] = 2 }
                        if bytes[j] == 40 {
                            i = j + 1
                            let from = i
                            lexCode(&i, interpolated: true)
                            interpolations.append(from ..< i)
                            if i < n {
                                kinds[i] = 2
                                i += 1
                            }
                            continue
                        }
                        i = j + 1
                        continue
                    }
                    kinds[i] = 2
                    i += 1
                    continue
                }
                if c == 34 {
                    let quotes = multiline ? 3 : 1
                    var closes = i + quotes <= n
                    if closes {
                        for q in 0 ..< quotes where bytes[i + q] != 34 { closes = false }
                    }
                    if closes {
                        var j = i + quotes
                        var h = 0
                        while h < hashes, j < n, bytes[j] == 35 {
                            h += 1
                            j += 1
                        }
                        if h == hashes {
                            for k in i ..< j { kinds[k] = 2 }
                            let content = opener ..< i
                            i = j
                            literals.append(
                                Literal(
                                    range: start ..< i, content: content, multiline: multiline,
                                    interpolations: interpolations))
                            return
                        }
                    }
                }
                if !multiline, c == 10 { break }
                kinds[i] = 2
                i += 1
            }
            literals.append(
                Literal(
                    range: start ..< i, content: opener ..< i, multiline: multiline,
                    interpolations: interpolations))
        }

        /// The 1-based line of `offset`.
        func line(of offset: Int) -> Int {
            var low = 0
            var high = lineStarts.count - 1
            while low < high {
                let mid = (low + high + 1) / 2
                if lineStarts[mid] <= offset { low = mid } else { high = mid - 1 }
            }
            return low + 1
        }

        func text(_ range: Range<Int>) -> String {
            String(decoding: bytes[range], as: UTF8.self)
        }

        /// The code in `range` with comments dropped and whitespace collapsed.
        func collapsed(_ range: Range<Int>) -> String {
            var out: [UInt8] = []
            var space = false
            for k in range {
                let b = kinds[k] == 1 ? 32 : bytes[k]
                if b == 32 || b == 10 || b == 9 || b == 13 {
                    space = true
                    continue
                }
                if space, !out.isEmpty { out.append(32) }
                space = false
                out.append(b)
            }
            return String(decoding: out, as: UTF8.self)
        }

        private func isOpen(_ b: UInt8) -> Bool { b == 40 || b == 91 || b == 123 }
        private func isClose(_ b: UInt8) -> Bool { b == 41 || b == 93 || b == 125 }

        /// The bracket closing the one at `open`, counting brackets at its level only.
        func closing(_ open: Int) -> Int? {
            let level = kinds[open]
            var depth = 0
            var i = open
            while i < bytes.count {
                if kinds[i] == level {
                    if isOpen(bytes[i]) {
                        depth += 1
                    } else if isClose(bytes[i]) {
                        depth -= 1
                        if depth == 0 { return i }
                    }
                }
                i += 1
            }
            return nil
        }

        /// The innermost bracket open at `offset`, or nil at the top level.
        func enclosingOpen(_ offset: Int, bracket: UInt8? = nil) -> Int? {
            let level: UInt8 = kinds[offset] == 3 ? 3 : 0
            var depth = 0
            var i = offset - 1
            while i >= 0 {
                if kinds[i] == level {
                    if isClose(bytes[i]) {
                        depth += 1
                    } else if isOpen(bytes[i]) {
                        if depth == 0 {
                            if bracket == nil || bytes[i] == bracket { return i }
                        } else {
                            depth -= 1
                        }
                    }
                }
                i -= 1
            }
            return nil
        }

        /// Where the argument starting at `from` ends: the first top-level
        /// comma or unmatched closing bracket.
        func argumentEnd(_ from: Int) -> Int {
            var depth = 0
            var i = from
            while i < bytes.count {
                if kinds[i] == 0 {
                    let b = bytes[i]
                    if isOpen(b) {
                        depth += 1
                    } else if isClose(b) {
                        if depth == 0 { return i }
                        depth -= 1
                    } else if b == 44, depth == 0 {
                        return i
                    }
                }
                i += 1
            }
            return i
        }

        /// Where the expression starting at `from` (after a declaration's `=`)
        /// ends: a top-level newline that neither ends nor starts on an operator,
        /// a `;`, or an unmatched closing bracket.
        func statementEnd(_ from: Int) -> Int {
            var depth = 0
            var i = from
            while i < bytes.count {
                if kinds[i] == 0 {
                    let b = bytes[i]
                    if isOpen(b) {
                        depth += 1
                    } else if isClose(b) {
                        if depth == 0 { return i }
                        depth -= 1
                    } else if b == 59, depth == 0 {
                        return i
                    } else if b == 10, depth == 0, i > from,
                        !continues(after: significant(before: i), before: significant(after: i))
                    {
                        return i
                    }
                }
                i += 1
            }
            return i
        }

        /// Where an `if` / `guard` / `while` binding's value starting at `from`
        /// ends: the first top-level `{` or `,`.
        func conditionEnd(_ from: Int) -> Int {
            var depth = 0
            var i = from
            while i < bytes.count {
                if kinds[i] == 0 {
                    let b = bytes[i]
                    if b == 123, depth == 0 { return i }
                    if isOpen(b) {
                        depth += 1
                    } else if isClose(b) {
                        if depth == 0 { return i }
                        depth -= 1
                    } else if b == 44, depth == 0 {
                        return i
                    }
                }
                i += 1
            }
            return i
        }

        /// The last non-blank byte before `offset` that is not in a comment
        /// (a string's closing quote counts), with whether it is code.
        func significant(before offset: Int) -> (UInt8, Bool)? {
            var i = offset - 1
            while i >= 0 {
                let b = bytes[i]
                if kinds[i] != 1, b != 32, b != 10, b != 9, b != 13 { return (b, kinds[i] == 0) }
                i -= 1
            }
            return nil
        }

        func significant(after offset: Int) -> (UInt8, Bool)? {
            var i = offset + 1
            while i < bytes.count {
                let b = bytes[i]
                if kinds[i] != 1, b != 32, b != 10, b != 9, b != 13 { return (b, kinds[i] == 0) }
                i += 1
            }
            return nil
        }

        private func continues(after previous: (UInt8, Bool)?, before next: (UInt8, Bool)?) -> Bool
        {
            // = + - * / ( [ { , ? : & | < >
            let trailing: Set<UInt8> = [
                61, 43, 45, 42, 47, 40, 91, 123, 44, 63, 58, 38, 124, 60, 62,
            ]
            // . + - * / ? : & | ) ] }
            let leading: Set<UInt8> = [46, 43, 45, 42, 47, 63, 58, 38, 124, 41, 93, 125]
            if let (b, code) = previous, code, trailing.contains(b) { return true }
            if let (b, code) = next, code, leading.contains(b) { return true }
            return false
        }
    }

    /// Regular-expression matches over `lexed.masked` in `range`, as capture
    /// groups' byte ranges (nil for a group that did not take part).
    static func matches(
        _ pattern: String, in lexed: Lexed, range: Range<Int>? = nil
    ) -> [[Range<Int>?]] {
        guard let regex = try? NSRegularExpression(pattern: pattern) else {
            preconditionFailure("bad pattern \(pattern)")
        }
        let whole = range ?? 0 ..< lexed.bytes.count
        let found = regex.matches(
            in: lexed.masked,
            range: NSRange(location: whole.lowerBound, length: whole.count))
        return found.map { match in
            (0 ..< match.numberOfRanges).map { k in
                let r = match.range(at: k)
                return r.location == NSNotFound ? nil : r.location ..< r.location + r.length
            }
        }
    }

    /// The first capture group (or the whole match) of every match of
    /// `pattern` in `text`.
    static func words(_ pattern: String, in text: String) -> [String] {
        guard let regex = try? NSRegularExpression(pattern: pattern) else {
            preconditionFailure("bad pattern \(pattern)")
        }
        return regex.matches(in: text, range: NSRange(text.startIndex..., in: text)).compactMap {
            let r = $0.numberOfRanges > 1 ? $0.range(at: 1) : $0.range
            return Range(r, in: text).map { String(text[$0]) }
        }
    }

    // MARK: - Templates

    static let templateType =
        #"\[\s*\(\s*String\s*,\s*(?:any\s+)?KernelTemplateArg\s*\)\s*\]"#

    /// A file's template lists: every `template:` argument, every declaration
    /// typed `[(String, any KernelTemplateArg)]` (its initializer or body,
    /// and its `append`s), and every function returning that type.
    struct TemplateLists {
        /// The `template:` arguments.
        var arguments: [Range<Int>] = []
        /// Declarations, function bodies and appends.
        var declared: [Range<Int>] = []
        /// Names of the typed declarations and functions.
        var names: Set<String> = []
    }

    static func templateLists(_ lexed: Lexed) -> TemplateLists {
        var lists = TemplateLists()
        for m in matches(#"\btemplate\s*:"#, in: lexed) {
            guard let whole = m[0] else { continue }
            let end = lexed.argumentEnd(whole.upperBound)
            let argument = whole.upperBound ..< end
            // A parameter declaration, not an argument.
            let typed = matches(#"^\s*"# + templateType, in: lexed, range: argument)
            if !typed.isEmpty { continue }
            lists.arguments.append(argument)
        }
        for m in matches(#"\b([A-Za-z_]\w*)\s*:\s*"# + templateType + #"\s*([={])"#, in: lexed) {
            guard let name = m[1], let sign = m[2] else { continue }
            lists.names.insert(lexed.text(name))
            if lexed.bytes[sign.lowerBound] == 61 {
                lists.declared.append(sign.upperBound ..< lexed.statementEnd(sign.upperBound))
            } else if let close = lexed.closing(sign.lowerBound) {
                lists.declared.append(sign.lowerBound ..< close)
            }
        }
        // Parameters and unassigned declarations still name a template list.
        for m in matches(#"\b([A-Za-z_]\w*)\s*:\s*"# + templateType, in: lexed) {
            if let name = m[1] { lists.names.insert(lexed.text(name)) }
        }
        for m in matches(#"\bfunc\s+([A-Za-z_]\w*)\s*(?:<[^>{]*>)?\s*\("#, in: lexed) {
            guard let name = m[1], let whole = m[0],
                let close = lexed.closing(whole.upperBound - 1)
            else { continue }
            let rest = close + 1 ..< min(lexed.bytes.count, close + 400)
            guard
                let ret = matches(
                    #"^\s*(?:throws\s*)?->\s*"# + templateType + #"\s*\{"#, in: lexed,
                    range: rest
                ).first?[0],
                let body = lexed.closing(ret.upperBound - 1)
            else { continue }
            lists.names.insert(lexed.text(name))
            lists.declared.append(ret.upperBound - 1 ..< body)
        }
        for name in lists.names {
            let escaped = NSRegularExpression.escapedPattern(for: name)
            for m in matches(#"\b"# + escaped + #"\s*\.\s*append\s*\("#, in: lexed) {
                guard let whole = m[0], let close = lexed.closing(whole.upperBound - 1) else {
                    continue
                }
                lists.declared.append(whole.upperBound - 1 ..< close)
            }
            for m in matches(#"\b"# + escaped + #"\s*\+=\s*"#, in: lexed) {
                guard let whole = m[0] else { continue }
                lists.declared.append(whole.upperBound ..< lexed.statementEnd(whole.upperBound))
            }
        }
        return lists
    }

    /// The `("NAME", value)` tuples inside `regions`: each with the tuple's
    /// parentheses, its name and its value's range.
    static func tuples(_ lexed: Lexed, in regions: [Range<Int>]) -> [(
        parens: ClosedRange<Int>, name: String, value: Range<Int>
    )] {
        var out: [(parens: ClosedRange<Int>, name: String, value: Range<Int>)] = []
        var seen = Set<Int>()
        for literal in lexed.literals
        where !literal.multiline && literal.interpolations.isEmpty
            && regions.contains(where: { $0.contains(literal.range.lowerBound) })
        {
            let name = lexed.text(literal.content)
            guard name.range(of: #"^[A-Za-z_][A-Za-z0-9_]*$"#, options: .regularExpression) != nil,
                let open = lexed.enclosingOpen(literal.range.lowerBound, bracket: 40),
                lexed.significant(before: literal.range.lowerBound).map({ $0.0 == 40 }) == true,
                let comma = lexed.significant(after: literal.range.upperBound - 1),
                comma.0 == 44, comma.1,
                let close = lexed.closing(open), !seen.contains(open)
            else { continue }
            var after = literal.range.upperBound
            while lexed.bytes[after] != 44 { after += 1 }
            seen.insert(open)
            out.append((parens: open ... close, name: name, value: after + 1 ..< close))
        }
        return out
    }

    /// `text` with every call's arguments blanked, so only callees remain.
    static func callees(_ text: String) -> String {
        var bytes = Array(text.utf8)
        var i = 0
        while i < bytes.count {
            if bytes[i] == 40 {
                var j = i - 1
                while j >= 0, bytes[j] == 32 { j -= 1 }
                let b = j >= 0 ? bytes[j] : 32
                let callee =
                    (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || (b >= 48 && b <= 57)
                    || b == 95
                if callee {
                    var depth = 0
                    var k = i
                    while k < bytes.count {
                        if bytes[k] == 40 { depth += 1 }
                        if bytes[k] == 41 { depth -= 1 }
                        bytes[k] = 32
                        if depth == 0 { break }
                        k += 1
                    }
                    i = k
                }
            }
            i += 1
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    // MARK: - Names and sources

    /// A string declaration: a `let` / `var` initializer, or the body of a
    /// function or computed property returning `String`.
    struct Declaration {
        let range: Range<Int>
        let isBody: Bool
        /// Declared at column 0, so other files may name it unqualified.
        let topLevel: Bool
    }

    /// A file's string declarations: `let` / `var` whose initializer holds a
    /// string literal or is typed `String`, computed `String` properties, and
    /// functions returning `String` (or `String?`).
    static func stringDeclarations(_ lexed: Lexed) -> [String: [Declaration]] {
        var found: [String: [Declaration]] = [:]
        func topLevel(_ offset: Int) -> Bool {
            let start = lexed.lineStarts[lexed.line(of: offset) - 1]
            return lexed.bytes[start] != 32 && lexed.bytes[start] != 9
        }
        for (name, declaration, typed) in valueDeclarations(lexed)
        where typed
            || lexed.literals.contains(where: { declaration.range.contains($0.range.lowerBound) })
        {
            found[name, default: []].append(declaration)
        }
        for m in matches(#"\bvar\s+([A-Za-z_]\w*)\s*:\s*String\??\s*\{"#, in: lexed) {
            guard let name = m[1], let whole = m[0], let close = lexed.closing(whole.upperBound - 1)
            else { continue }
            found[lexed.text(name), default: []].append(
                Declaration(
                    range: whole.upperBound - 1 ..< close, isBody: true,
                    topLevel: topLevel(whole.lowerBound)))
        }
        for m in matches(#"\bfunc\s+([A-Za-z_]\w*)\s*(?:<[^>{]*>)?\s*\("#, in: lexed) {
            guard let name = m[1], let whole = m[0],
                let close = lexed.closing(whole.upperBound - 1)
            else { continue }
            let rest = close + 1 ..< min(lexed.bytes.count, close + 200)
            guard
                let ret = matches(#"^\s*(?:throws\s*)?->\s*String\??\s*\{"#, in: lexed, range: rest)
                    .first?[0],
                let body = lexed.closing(ret.upperBound - 1)
            else { continue }
            found[lexed.text(name), default: []].append(
                Declaration(
                    range: ret.upperBound - 1 ..< body, isBody: true,
                    topLevel: topLevel(whole.lowerBound)))
        }
        return found
    }

    /// Every `let` / `var` with an initializer: its name, its initializer, and
    /// whether it is typed `String`.
    static func valueDeclarations(_ lexed: Lexed) -> [(String, Declaration, Bool)] {
        matches(
            #"\b(?:let|var)\s+([A-Za-z_]\w*)\s*(:\s*String\??\s*)?(?::[^=\n]+)?=(?!=)"#,
            in: lexed
        ).compactMap { m in
            guard let name = m[1], let whole = m[0] else { return nil }
            let start = lexed.lineStarts[lexed.line(of: whole.lowerBound) - 1]
            let rhs = whole.upperBound ..< lexed.statementEnd(whole.upperBound)
            return (
                lexed.text(name),
                Declaration(
                    range: rhs, isBody: false,
                    topLevel: lexed.bytes[start] != 32 && lexed.bytes[start] != 9),
                m[2] != nil
            )
        }
    }

    /// The types a file declares or extends.
    static func declaredTypes(_ lexed: Lexed) -> Set<String> {
        Set(
            matches(#"\b(?:enum|struct|class|extension|actor)\s+([A-Za-z_]\w*)"#, in: lexed)
                .compactMap { $0[1].map { lexed.text($0) } })
    }

    /// Where a declaration's string comes from: its initializer, or its
    /// body's `return` expressions (the whole body when it has none).
    static func producers(_ lexed: Lexed, _ declaration: Declaration) -> [Range<Int>] {
        guard declaration.isBody else { return [declaration.range] }
        let returns = matches(#"\breturn\b"#, in: lexed, range: declaration.range).compactMap {
            $0[0].map { $0.upperBound ..< lexed.statementEnd($0.upperBound) }
        }
        return returns.isEmpty ? [declaration.range] : returns
    }

    /// The identifiers in `range`'s code (interpolations included): each with
    /// the type it is a static member of (`Type.member`), and whether it is a
    /// member at all.
    static func references(_ lexed: Lexed, in range: Range<Int>) -> [(
        name: String, type: String?, member: Bool
    )] {
        var out: [(name: String, type: String?, member: Bool)] = []
        var previous: String? = nil
        var afterDot = false
        var i = range.lowerBound
        while i < range.upperBound {
            let b = lexed.maskedBytes[i]
            if isWord(b) {
                var j = i
                while j < range.upperBound, isWord(lexed.maskedBytes[j]) { j += 1 }
                let name = String(decoding: lexed.maskedBytes[i ..< j], as: UTF8.self)
                if !(b >= 48 && b <= 57) {
                    let type = afterDot && previous?.first?.isUppercase == true ? previous : nil
                    out.append((name: name, type: type, member: afterDot))
                }
                previous = name
                afterDot = false
                i = j
                continue
            }
            if b == 46 {
                afterDot = true
            } else if b != 32, b != 10, b != 9 {
                afterDot = false
                previous = nil
            }
            i += 1
        }
        return out
    }

    static func isWord(_ b: UInt8) -> Bool {
        (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || (b >= 48 && b <= 57) || b == 95
    }

    /// Calls whose string arguments are diagnostics, not kernel text.
    static let diagnostics: Set<String> = [
        "precondition", "preconditionFailure", "fatalError", "assert", "assertionFailure",
        "print", "debugPrint", "NSLog", "log", "debug", "info", "notice", "warning", "error",
        "fault", "trace", "critical", "logMiss", "logAct", "record", "Comment",
    ]

    /// Whether the literal at `offset` is an argument of a diagnostic call.
    static func isDiagnostic(_ lexed: Lexed, _ offset: Int) -> Bool {
        var at = offset
        while let open = lexed.enclosingOpen(at, bracket: 40) {
            var end = open
            while end > 0, lexed.bytes[end - 1] == 32 { end -= 1 }
            var start = end
            while start > 0, isWord(lexed.bytes[start - 1]) { start -= 1 }
            if diagnostics.contains(lexed.text(start ..< end)) { return true }
            at = open
        }
        return false
    }

    /// Follow the local Metal factories too. Two take an unlabeled name first.
    static func kernelArguments(_ lexed: Lexed) -> [(call: Int, argument: Range<Int>)] {
        var out: [(call: Int, argument: Range<Int>)] = []
        let nax = lexed.masked.contains("func build(name: String, source: String, header: String)")
        let factory = nax ? "build" : #"Qwen4ExpPrefillMoENax\.build"#
        let pattern =
            #"\b(metalKernel|pageKernel|makeScanV3Kernel|makeOneGroupSB20i|"# + factory + #")\s*\("#
        var forwarded: [Range<Int>: Set<String>] = [:]
        let calls = matches(pattern, in: lexed)
        for m in calls {
            guard let whole = m[0], let symbol = m[1] else { continue }
            let name = lexed.text(symbol)
            let start = lexed.lineStarts[lexed.line(of: whole.lowerBound) - 1]
            guard lexed.collapsed(start ..< whole.lowerBound).hasSuffix("func"),
                calls.contains(where: { $0[1].map(lexed.text) == name && $0[1] != symbol }),
                let brace = lexed.maskedBytes[whole.upperBound...].firstIndex(of: 123),
                let end = lexed.closing(brace)
            else { continue }
            forwarded[brace ..< end] =
                name == "pageKernel" || name == "build" ? ["name", "source"] : ["name"]
        }
        for m in calls {
            guard let whole = m[0], let close = lexed.closing(whole.upperBound - 1) else {
                continue
            }
            let start = lexed.lineStarts[lexed.line(of: whole.lowerBound) - 1]
            if lexed.collapsed(start ..< whole.lowerBound).hasSuffix("func") { continue }
            let open = whole.upperBound - 1
            if let symbol = m[1],
                ["makeScanV3Kernel", "makeOneGroupSB20i"].contains(lexed.text(symbol))
            {
                out.append(
                    (whole.lowerBound, whole.upperBound ..< lexed.argumentEnd(whole.upperBound)))
            }
            for label in matches(#"\b(?:name|source)\s*:"#, in: lexed, range: open ..< close) {
                guard let at = label[0], lexed.enclosingOpen(at.lowerBound) == open else {
                    continue
                }
                let value = at.upperBound ..< lexed.argumentEnd(at.upperBound)
                if forwarded.contains(where: {
                    $0.key.contains(open) && $0.value.contains(lexed.collapsed(value))
                }) {
                    continue
                }
                out.append(
                    (
                        call: whole.lowerBound,
                        argument: at.upperBound ..< lexed.argumentEnd(at.upperBound)
                    ))
            }
        }
        return out
    }

    // MARK: - Resolution

    static let keywords: Set<String> = [
        "let", "var", "if", "else", "guard", "return", "true", "false", "nil", "self", "Self",
        "in", "for", "where", "switch", "case", "default", "try", "await", "as", "is", "some",
        "any", "func", "static", "private", "fileprivate", "public", "internal", "while",
        "repeat", "do", "throw", "throws", "rethrows", "init", "inout",
    ]

    /// A value with its local bindings followed.
    struct Resolution {
        /// The value as written, then each binding it reads, `⟨…⟩`, in turn.
        var annotated: String
        /// The value's code with each binding replaced by its own `leaf`; string
        /// text is blanked. Names left in it are parameters or unknown.
        var leaf: String
    }

    /// A file's local bindings by name: each `let` / `var` with an initializer
    /// (an `if` / `guard` / `while` binding's value ends at its `{` or `,`),
    /// each component of a `let (a, b) = (x, y)`, and each `for x in y`.
    typealias Bindings = [String: [(at: Int, value: Range<Int>)]]

    static func bindings(_ lexed: Lexed) -> Bindings {
        var found: Bindings = [:]
        for m in matches(#"\b(?:let|var)\s+([A-Za-z_]\w*)\b\s*(?::[^=\n]+)?=(?!=)"#, in: lexed) {
            guard let whole = m[0], let name = m[1] else { continue }
            let lineStart = lexed.lineStarts[lexed.line(of: whole.lowerBound) - 1]
            let before = lexed.collapsed(lineStart ..< whole.lowerBound)
            let condition =
                before.range(of: #"\b(if|guard|while)\b|,$"#, options: .regularExpression) != nil
                || lexed.significant(before: whole.lowerBound).map { $0 == (44, true) } == true
            let end =
                condition
                ? lexed.conditionEnd(whole.upperBound) : lexed.statementEnd(whole.upperBound)
            found[lexed.text(name), default: []].append(
                (at: whole.lowerBound, value: whole.upperBound ..< end))
        }
        for m in matches(
            #"\b(?:let|var)\s*\(([^()=]*)\)\s*(?::[^=\n]+)?=(?!=)"#, in: lexed)
        {
            guard let whole = m[0], let names = m[1] else { continue }
            let parts = lexed.text(names).split(separator: ",").map {
                $0.split(separator: ":")[0].trimmingCharacters(in: .whitespaces)
            }
            let end = lexed.statementEnd(whole.upperBound)
            // `let (a, b) = (x, y)`: each name its component.
            var pieces: [Range<Int>] = []
            var open = whole.upperBound
            while open < end, lexed.bytes[open] == 32 { open += 1 }
            if open < end, lexed.bytes[open] == 40, let close = lexed.closing(open) {
                var from = open + 1
                while from < close {
                    let stop = lexed.argumentEnd(from)
                    pieces.append(from ..< stop)
                    from = stop + 1
                }
            }
            for (index, part) in parts.enumerated() where !part.isEmpty {
                let value =
                    pieces.count == parts.count ? pieces[index] : whole.upperBound ..< end
                found[part, default: []].append((at: whole.lowerBound, value: value))
            }
        }
        for m in matches(#"\bfor\s+([A-Za-z_]\w*)\s+in\s+"#, in: lexed) {
            guard let whole = m[0], let name = m[1] else { continue }
            var end = whole.upperBound
            while end < lexed.bytes.count, lexed.bytes[end] != 123 || lexed.kinds[end] != 0 {
                end += 1
            }
            found[lexed.text(name), default: []].append(
                (at: whole.lowerBound, value: whole.upperBound ..< end))
        }
        return found
    }

    /// The binding of `identifier` that `offset` sees: the nearest earlier one
    /// whose enclosing scope (`{ … }`) also encloses `offset`. Stored
    /// properties and parameters have none.
    static func binding(
        of identifier: String, at offset: Int, in lexed: Lexed, _ bindings: Bindings
    ) -> Range<Int>? {
        var best: (at: Int, value: Range<Int>)? = nil
        for candidate in bindings[identifier] ?? [] where candidate.at < offset {
            if let best, best.at > candidate.at { continue }
            if let scope = lexed.enclosingOpen(candidate.at, bracket: 123) {
                guard let close = lexed.closing(scope), close > offset else { continue }
            }
            best = candidate
        }
        return best?.value
    }

    /// The code of `range` with comments dropped, string text blanked and
    /// whitespace collapsed.
    static func code(_ lexed: Lexed, _ range: Range<Int>) -> String {
        var out: [UInt8] = []
        var space = false
        for k in range {
            let b = lexed.maskedBytes[k]
            if b == 32 || b == 10 || b == 9 || b == 13 {
                space = true
                continue
            }
            if space, !out.isEmpty { out.append(32) }
            space = false
            out.append(b)
        }
        return String(decoding: out, as: UTF8.self)
    }

    /// The value at `range`, with its bindings followed.
    static func resolve(
        _ range: Range<Int>, in lexed: Lexed, _ bindings: Bindings, depth: Int = 0
    ) -> Resolution {
        var annotated = lexed.collapsed(range)
        var leaf = code(lexed, range)
        // A `guard let`'s value stops at its `else`.
        if let elseRange = leaf.range(of: #"\belse\b"#, options: .regularExpression) {
            leaf = String(leaf[..<elseRange.lowerBound])
        }
        guard depth < 5 else { return Resolution(annotated: annotated, leaf: leaf) }
        let regex = try! NSRegularExpression(pattern: #"(?<![.\w$])([a-z_][A-Za-z0-9_]*)\b"#)
        let found = regex.matches(in: leaf, range: NSRange(leaf.startIndex..., in: leaf))
        var replacements: [(NSRange, String)] = []
        var seen: [String: Resolution?] = [:]
        for match in found.reversed() {
            guard let r = Range(match.range(at: 1), in: leaf) else { continue }
            let identifier = String(leaf[r])
            if keywords.contains(identifier) { continue }
            // A call (`f(`) or an argument label (`(label:` / `, label:`).
            let after = leaf[r.upperBound...].drop(while: { $0 == " " })
            if after.first == "(" { continue }
            let before = leaf[..<r.lowerBound].reversed().drop(while: { $0 == " " })
            if after.first == ":", before.first == "(" || before.first == "," { continue }
            if seen[identifier] == nil {
                if let value = binding(of: identifier, at: range.lowerBound, in: lexed, bindings) {
                    let inner = resolve(value, in: lexed, bindings, depth: depth + 1)
                    annotated += " ⟨" + inner.annotated + "⟩"
                    seen[identifier] = inner
                } else {
                    seen[identifier] = .some(nil)
                }
            }
            if let inner = seen[identifier]!, !inner.leaf.isEmpty {
                replacements.append((match.range(at: 1), "(" + inner.leaf + ")"))
            }
        }
        // Last first, so earlier ranges stay valid.
        let substituted = NSMutableString(string: leaf)
        for (r, text) in replacements { substituted.replaceCharacters(in: r, with: text) }
        return Resolution(annotated: annotated, leaf: substituted as String)
    }

    // MARK: - Sites

    /// Every key site in `files` (paths relative to `root`); `providers` are
    /// further files whose string declarations a kernel's name or source may
    /// name. `unread` lists the `template:` and `name:` / `source:` arguments
    /// the scan could not follow.
    static func sites(root: URL, files: [String], providers: [String] = []) throws -> (
        sites: [Site], unread: [String]
    ) {
        var lexedFiles: [String: Lexed] = [:]
        for file in files + providers where lexedFiles[file] == nil {
            lexedFiles[file] = Lexed(
                try String(contentsOf: root.appendingPathComponent(file), encoding: .utf8))
        }
        var declarations: [String: [String: [Declaration]]] = [:]
        var typeFiles: [String: [String]] = [:]
        var templateNames = Set<String>()
        var lists: [String: TemplateLists] = [:]
        for (file, lexed) in lexedFiles {
            declarations[file] = stringDeclarations(lexed)
            for type in declaredTypes(lexed) { typeFiles[type, default: []].append(file) }
            let found = templateLists(lexed)
            lists[file] = found
            templateNames.formUnion(found.names)
        }
        // A value built from a string declaration (`let source = f(…)`) is one too.
        for _ in 0 ..< 2 {
            let names = Set(declarations.values.flatMap(\.keys))
            for (file, lexed) in lexedFiles {
                for (name, declaration, _) in valueDeclarations(lexed)
                where !(declarations[file]![name] ?? []).contains(where: {
                    $0.range == declaration.range
                })
                    && references(lexed, in: declaration.range).contains(where: {
                        names.contains($0.name)
                    })
                {
                    declarations[file]![name, default: []].append(declaration)
                }
            }
        }
        /// The string declarations `reference`, read in `file`, may name.
        func lookup(_ reference: (name: String, type: String?, member: Bool), from file: String)
            -> [(String, Declaration)]
        {
            if let local = declarations[file]?[reference.name] { return local.map { (file, $0) } }
            if let type = reference.type {
                return (typeFiles[type] ?? []).flatMap { other in
                    (declarations[other]?[reference.name] ?? []).map { (other, $0) }
                }
            }
            if reference.member { return [] }
            return declarations.flatMap { other, decls in
                (decls[reference.name] ?? []).filter(\.topLevel).map { (other, $0) }
            }
        }

        var sites: [Site] = []
        var unread: [String] = []
        var seenSites = Set<String>()
        var fileBindings: [String: Bindings] = [:]
        func add(
            _ file: String, _ lexed: Lexed, _ kind: Site.Kind, _ name: String, _ value: Range<Int>,
            at: Int, literalPrefix: String? = nil
        ) {
            let expression = lexed.collapsed(value)
            let line = lexed.line(of: at)
            guard seenSites.insert("\(file):\(line):\(name):\(expression)").inserted else { return }
            if fileBindings[file] == nil { fileBindings[file] = bindings(lexed) }
            let resolution = resolve(value, in: lexed, fileBindings[file]!)
            sites.append(
                Site(
                    file: file, line: line, kind: kind, name: name, expression: expression,
                    resolved: resolution.annotated, leaf: resolution.leaf,
                    literalPrefix: literalPrefix))
        }

        for file in files {
            let lexed = lexedFiles[file]!
            let found = lists[file]!
            // Template arguments.
            let tuples = tuples(lexed, in: found.arguments + found.declared)
            for tuple in tuples {
                add(file, lexed, .template, tuple.name, tuple.value, at: tuple.parens.lowerBound)
            }
            // A `template:` argument must be tuples, or name a template list.
            for argument in found.arguments {
                var rest = Array(lexed.maskedBytes[argument])
                for tuple in tuples where argument.contains(tuple.parens.lowerBound) {
                    for k in tuple.parens { rest[k - argument.lowerBound] = 32 }
                }
                // A ternary's condition chooses between lists; it is not one.
                let text = String(decoding: rest, as: UTF8.self).replacingOccurrences(
                    of: #"(^|[(\[+:])[^()\[\]+:?]*\?(?=\s)"#, with: "$1",
                    options: .regularExpression)
                for chain in words(#"[A-Za-z_][A-Za-z0-9_.]*"#, in: callees(text))
                where !["nil", "true", "false"].contains(chain) {
                    let last = String(chain.split(separator: ".").last ?? "")
                    if !templateNames.contains(last) {
                        unread.append(
                            "\(file):\(lexed.line(of: argument.lowerBound)) template: "
                                + lexed.collapsed(argument))
                        break
                    }
                }
            }

            // Names and sources: the kernels' `name:` / `source:` arguments and
            // every string declaration they reach, and every multi-line literal.
            var queue: [(String, Range<Int>)] = []
            for (call, argument) in kernelArguments(lexed) {
                var roots = [argument]
                if lexed.text(argument).contains("$0"),
                    let brace = lexed.enclosingOpen(call, bracket: 123)
                {
                    // `X.map { metalKernel(…, source: $0) }`: the source is X.
                    let lineStart = lexed.lineStarts[lexed.line(of: brace) - 1]
                    roots.append(lineStart ..< brace)
                }
                var reached = false
                for root in roots {
                    if lexed.literals.contains(where: { root.contains($0.range.lowerBound) }) {
                        reached = true
                    }
                    for reference in references(lexed, in: root)
                    where !lookup(reference, from: file).isEmpty {
                        reached = true
                    }
                    queue.append((file, root))
                }
                if !reached {
                    unread.append(
                        "\(file):\(lexed.line(of: argument.lowerBound)) "
                            + lexed.collapsed(argument))
                }
            }
            for literal in lexed.literals where literal.multiline {
                queue.append((file, literal.range))
            }
            var visited = Set<String>()
            while let (owner, region) = queue.popLast() {
                guard visited.insert("\(owner):\(region.lowerBound):\(region.upperBound)").inserted
                else { continue }
                let source = lexedFiles[owner]!
                for literal in source.literals
                where region.contains(literal.range.lowerBound)
                    && !literal.interpolations.isEmpty
                    && !isDiagnostic(source, literal.range.lowerBound)
                {
                    let start = literal.content.lowerBound
                    let prefix = source.text(start ..< min(start + 64, literal.content.upperBound))
                    for interpolation in literal.interpolations {
                        add(
                            owner, source, .interpolation, "", interpolation,
                            at: interpolation.lowerBound,
                            literalPrefix: prefix)
                    }
                }
                for reference in references(source, in: region) {
                    for (other, declaration) in lookup(reference, from: owner) {
                        let otherLexed = lexedFiles[other]!
                        queue += producers(otherLexed, declaration).map { (other, $0) }
                    }
                }
            }
        }
        return (sites.sorted { ($0.file, $0.line, $0.name) < ($1.file, $1.line, $1.name) }, unread)
    }

    // MARK: - Per-call values

    /// Reads of an array's shape or size, or of a count, outside the weights.
    static let shapeRead =
        #"([A-Za-z_$][\w$]*|[\])])\s*\.\s*(dim\(|shape\b|size\b|count\b|nbytes\b|endIndex\b)"#
    /// Receivers whose shapes are the checkpoint's.
    static let weightNames: Set<String> = ["weight", "scales", "biases"]

    /// Names that, by convention here, hold a per-call quantity.
    static let perCallNames: Set<String> = [
        "length", "lengths", "tokens", "steps", "rows", "count", "batch", "window", "vectors",
        "offset", "offsets", "position", "positions", "capacity", "blocks", "bindings", "split",
        "partitions", "columns", "perTile", "ptok", "segments", "pages", "context", "slots",
        "used", "lowerBound", "upperBound", "valueOffset", "L", "B",
    ]
    static let perCallSuffixes = [
        "Length", "Lengths", "Tokens", "Steps", "Rows", "Count", "Window", "Offset", "Offsets",
        "Capacity", "Blocks", "Bindings", "Partitions", "Columns", "Positions", "Pages",
        "Segments", "Slots", "Class",
    ]

    /// Why `site` looks like a per-call quantity, or nil when it does not:
    /// its `leaf` reads a shape, size or count (not a weight's), or names a
    /// per-call quantity by convention.
    static func perCallReason(_ site: Site) -> String? {
        let e = site.expression
        if e.range(
            of: #"^-?[0-9][0-9_]*$|^(true|false)$|^"[^"\\]*"$"#, options: .regularExpression)
            != nil
            || e.hasSuffix(".dtype")
            || e.range(
                of: #"^\.[a-z]\w*$|^(Self|[A-Z]\w*)(\.[A-Za-z_]\w*)+$"#,
                options: .regularExpression) != nil
        {
            return nil
        }
        let leaf = site.leaf
        let regex = try! NSRegularExpression(pattern: shapeRead)
        for match in regex.matches(in: leaf, range: NSRange(leaf.startIndex..., in: leaf)) {
            guard let receiver = Range(match.range(at: 1), in: leaf),
                let whole = Range(match.range, in: leaf)
            else { continue }
            var name = String(leaf[receiver])
            if name == ")" {
                // `(linear.weight).dim(1)`: the parenthesized chain's last name.
                var depth = 0
                var open = receiver.lowerBound
                for index in leaf[...receiver.lowerBound].indices.reversed() {
                    if leaf[index] == ")" { depth += 1 }
                    if leaf[index] == "(" {
                        depth -= 1
                        if depth == 0 {
                            open = index
                            break
                        }
                    }
                }
                let inner = leaf[leaf.index(after: open) ..< receiver.lowerBound]
                name = String(
                    inner.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }).last
                        ?? "")
            }
            if weightNames.contains(name) { continue }
            return "reads `\(leaf[whole])`"
        }
        let names = try! NSRegularExpression(pattern: #"(?<![\w$])([A-Za-z_][A-Za-z0-9_]*)\b"#)
        for match in names.matches(in: leaf, range: NSRange(leaf.startIndex..., in: leaf)) {
            guard let r = Range(match.range(at: 1), in: leaf) else { continue }
            let word = String(leaf[r])
            let after = leaf[r.upperBound...].drop(while: { $0 == " " })
            if after.first == "(" { continue }
            let before = leaf[..<r.lowerBound].reversed().drop(while: { $0 == " " })
            if after.first == ":", before.first == "(" || before.first == "," { continue }
            // A static member, `Type.name`.
            if before.first == ".",
                before.dropFirst().prefix(while: { $0.isLetter || $0.isNumber || $0 == "_" })
                    .last?.isUppercase == true
            {
                continue
            }
            if perCallNames.contains(word)
                || perCallSuffixes.contains(where: { word.hasSuffix($0) && word != $0 })
            {
                return "reads `\(word)`"
            }
        }
        return nil
    }
}
