import Foundation
import Testing

extension UnitTests {
    /// `docs/qwen4-kill-switches.md` lists every `DARKBLOOM_QWEN4_*` key the SDK
    /// reads: every such key quoted in a string literal under `Libraries/` must
    /// appear on the page. A key counts when the page spells it out (not as the
    /// prefix of a longer name), or in the page's shorthand: a `` `_SUFFIX` ``
    /// after a full key in the same line appends to it (`…_PROFILE` (`_WARMUP`)) or
    /// replaces its last word (`…_FOLD_FRONT`, `_COMBINE`).
    @Suite("Qwen4 kill switches: every key the SDK reads is documented")
    struct Qwen4KillSwitchDocTests {
        static let keyPattern = try! NSRegularExpression(
            pattern: #"DARKBLOOM_QWEN4_[A-Z0-9_]*[A-Z0-9]"#)
        static let literalPattern = try! NSRegularExpression(pattern: #""([^"\n]*)""#)
        static let codeSpanPattern = try! NSRegularExpression(pattern: #"`([A-Z0-9_\-]+)`"#)

        /// The package root: the first directory above this file with `Package.swift`.
        static var root: URL {
            var url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            while !FileManager.default.fileExists(
                atPath: url.appendingPathComponent("Package.swift").path)
            {
                url.deleteLastPathComponent()
            }
            return url
        }

        static func matches(_ pattern: NSRegularExpression, in text: String, group: Int = 0)
            -> [String]
        {
            let range = NSRange(text.startIndex..., in: text)
            return pattern.matches(in: text, range: range).compactMap {
                Range($0.range(at: group), in: text).map { String(text[$0]) }
            }
        }

        /// Every `DARKBLOOM_QWEN4_*` key in a string literal of a source under `Libraries/`, with its files.
        static func keysQuotedUnderLibraries() throws -> [String: Set<String>] {
            let libraries = root.appendingPathComponent("Libraries")
            var keys: [String: Set<String>] = [:]
            let enumerator = try #require(
                FileManager.default.enumerator(at: libraries, includingPropertiesForKeys: nil))
            for case let url as URL in enumerator
            where ["swift", "metal", "h", "c", "cpp", "m", "mm"].contains(url.pathExtension) {
                let source = try String(contentsOf: url, encoding: .utf8)
                for literal in matches(literalPattern, in: source, group: 1) {
                    for key in matches(keyPattern, in: literal) {
                        keys[key, default: []].insert(
                            String(url.path.dropFirst(libraries.path.count + 1)))
                    }
                }
            }
            return keys
        }

        /// Whether `doc` lists `key`, spelled out or in the shorthand.
        static func documents(_ doc: String, _ key: String) -> Bool {
            var search = doc.startIndex
            while let found = doc.range(of: key, range: search ..< doc.endIndex) {
                let next = found.upperBound == doc.endIndex ? nil : doc[found.upperBound]
                if !(next.map { $0.isUppercase || $0.isNumber || $0 == "_" } ?? false) {
                    return true
                }
                search = found.upperBound
            }
            for line in doc.split(separator: "\n") {
                var base: String?
                for span in matches(codeSpanPattern, in: String(line), group: 1) {
                    if span.hasPrefix("DARKBLOOM_") {
                        base = span
                    } else if span.hasPrefix("_"), let base {
                        let lastWord = base.range(of: "_", options: .backwards).map {
                            String(base[..<$0.lowerBound])
                        }
                        if base + span == key || lastWord.map({ $0 + span }) == key { return true }
                    }
                }
            }
            return false
        }

        static var doc: String {
            get throws {
                try String(
                    contentsOf: root.appendingPathComponent("docs/qwen4-kill-switches.md"),
                    encoding: .utf8)
            }
        }

        /// Where a lane documents the keys it adds (parent, OVERNIGHT.md 04:10Z): the
        /// page's last section, doc-only commits, so lane merges stay conflict-free.
        static let laneSection = "## Added with lane merges"

        /// The failure text: each missing key with the files that read it, and where its row goes.
        static func missingMessage(_ missing: [String], keys: [String: Set<String>]) -> String {
            """
            \(missing.count) DARKBLOOM_QWEN4_* key(s) read under Libraries/ are missing from docs/qwen4-kill-switches.md:
            \(missing.map { "  \($0) (read in \(keys[$0, default: []].sorted().joined(separator: ", ")))" }.joined(separator: "\n"))
            Add one row per key, in a doc-only commit, under "\(laneSection)" at the end of that page (start the \
            section there if it is missing), e.g. | `\(missing.first ?? "DARKBLOOM_QWEN4_…")` | on | off: what it \
            restores | `off` |
            """
        }

        @Test func everyKeyReadUnderLibrariesIsDocumented() throws {
            let doc = try Self.doc
            let keys = try Self.keysQuotedUnderLibraries()
            let missing = keys.keys.filter { !Self.documents(doc, $0) }.sorted()
            #expect(missing.isEmpty, "\(Self.missingMessage(missing, keys: keys))")
        }

        /// The other direction, as warnings: a row whose key no source under
        /// Libraries/ quotes should say "not in the SDK" (a key dropped before
        /// merge keeps its row, since the provider forwards it as inert), and a
        /// row that says so should not be read again. Neither fails the test.
        /// The two keys PREFILL reported are marked.
        @Test func documentedKeysThatNothingReadsAreMarked() throws {
            let doc = try Self.doc
            let read = try Self.keysQuotedUnderLibraries()
            var unmarked: [String] = []
            var readAgain: [String] = []
            for line in doc.split(separator: "\n") where line.hasPrefix("|") {
                let marked = line.contains("not in the SDK")
                for key in Self.matches(Self.codeSpanPattern, in: String(line), group: 1)
                where key.hasPrefix("DARKBLOOM_QWEN4_") {
                    if read[key] == nil, !marked { unmarked.append(key) }
                    if read[key] != nil, marked { readAgain.append(key) }
                }
            }
            for key in unmarked {
                print(
                    "warning: docs/qwen4-kill-switches.md lists \(key), which nothing under Libraries/ reads; mark its row \"not in the SDK\""
                )
            }
            for key in readAgain {
                print(
                    "warning: docs/qwen4-kill-switches.md marks \(key) \"not in the SDK\", but \(read[key]!.sorted().joined(separator: ", ")) reads it"
                )
            }
            for key in ["DARKBLOOM_QWEN4_GDN_PREFILL_FOLD", "DARKBLOOM_QWEN4_QSA_ONE_WARP"] {
                #expect(
                    doc.split(separator: "\n").contains {
                        $0.contains("`\(key)`") && $0.contains("not in the SDK")
                    },
                    "\(key) is marked")
            }
        }

        /// The failure names each missing key and points to the section a lane adds rows to.
        @Test func theFailureNamesTheKeyAndTheSection() {
            let message = Self.missingMessage(
                ["DARKBLOOM_QWEN4_NEW_ARM"],
                keys: ["DARKBLOOM_QWEN4_NEW_ARM": ["MLXLMCommon/Arm.swift"]])
            #expect(message.contains("DARKBLOOM_QWEN4_NEW_ARM (read in MLXLMCommon/Arm.swift)"))
            #expect(message.contains("\"## Added with lane merges\" at the end of that page"))
            #expect(message.contains("| `DARKBLOOM_QWEN4_NEW_ARM` | on |"))
            // A row in that section documents its key like any other row.
            let doc =
                "# Qwen4 kill switches\n\n## Follow-ups\n\n\(Self.laneSection)\n\n| `DARKBLOOM_QWEN4_NEW_ARM` | on |\n"
            #expect(Self.documents(doc, "DARKBLOOM_QWEN4_NEW_ARM"))
        }

        /// The scan finds the switches it must, so an empty result cannot pass.
        @Test func theScanFindsTheKnownSwitches() throws {
            let keys = try Self.keysQuotedUnderLibraries()
            #expect(keys.count > 150, "\(keys.count) keys")
            for key in [
                "DARKBLOOM_QWEN4_MULTIROW", "DARKBLOOM_QWEN4_EXACT_SHARED_GATE",
                "DARKBLOOM_QWEN4_HC_SPLIT",
                "DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_CAP", "DARKBLOOM_QWEN4_PREFILL_MIRROR_GROW",
            ] {
                #expect(keys[key] != nil, "\(key)")
            }
        }

        @Test func theMatcherReadsTheShorthandAndRejectsPrefixes() {
            let doc = """
                | `DARKBLOOM_QWEN4_MOE_FOLD_FRONT`, `_COMBINE` | on |
                | `DARKBLOOM_QWEN4_MTP_DRAFT_PROFILE` (`_WARMUP` 8) | off |
                | `DARKBLOOM_QWEN4_MULTIROW_BANK` | on |
                """
            #expect(Self.documents(doc, "DARKBLOOM_QWEN4_MOE_FOLD_COMBINE"))
            #expect(Self.documents(doc, "DARKBLOOM_QWEN4_MTP_DRAFT_PROFILE_WARMUP"))
            #expect(Self.documents(doc, "DARKBLOOM_QWEN4_MULTIROW_BANK"))
            #expect(
                !Self.documents(doc, "DARKBLOOM_QWEN4_MULTIROW"),
                "a prefix of a documented key is not documented")
            #expect(!Self.documents(doc, "DARKBLOOM_QWEN4_MOE_FOLD_TAIL"))
        }
    }
}
