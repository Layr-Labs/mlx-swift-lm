import Foundation
import Testing

extension UnitTests {
    /// Every Qwen4 checkpoint with a vision config loads through the VLM factory
    /// as `MLXVLM.Qwen4Exp`, and production serves it, like the text wrappers,
    /// through `CBv2SteppableLanguageModelAdapter`, which answers each engine
    /// query with `model as? P`. A capability conformed only by the text wrappers
    /// (`Qwen4ExpModel`, `Qwen4ExpTextModel`) is therefore inert in production
    /// (the certified-token seam was, until be26d45e). This guard reads the
    /// sources: every protocol any of the three wrappers conforms to, in a class
    /// declaration or an extension, must be conformed by all three, apart from
    /// the by-design differences below. No model is built; it runs without a GPU.
    /// `Qwen4VLMServedParityTests` checks the answers themselves on Mac A.
    @Suite("Qwen4 served wrappers: MLXVLM.Qwen4Exp conforms as the text wrappers do")
    struct Qwen4VLMParityGuardTests {
        struct Wrapper: Hashable {
            /// The type as written in declarations and extensions.
            let name: String
            /// Where its declarations live, relative to the package root.
            let directory: String
            /// The type as named in a message.
            let display: String
            /// The file a missing conformance belongs in.
            let home: String
        }

        static let textWrapper = Wrapper(
            name: "Qwen4ExpModel", directory: "Libraries/MLXLLM", display: "MLXLLM.Qwen4ExpModel",
            home: "Libraries/MLXLLM/Models/Qwen4Exp.swift")
        static let textModel = Wrapper(
            name: "Qwen4ExpTextModel", directory: "Libraries/MLXLLM",
            display: "MLXLLM.Qwen4ExpTextModel",
            home: "Libraries/MLXLLM/Models/Qwen4Exp.swift")
        static let vlmWrapper = Wrapper(
            name: "Qwen4Exp", directory: "Libraries/MLXVLM", display: "MLXVLM.Qwen4Exp",
            home: "Libraries/MLXVLM/Models/Qwen4Exp.swift")
        static let wrappers = [textWrapper, textModel, vlmWrapper]

        /// Conformances one wrapper has and the others need not: the factory
        /// protocol, the VLM vision seam and text-only leaf-first eviction.
        static let byDesign: [Wrapper: Set<String>] = [
            textWrapper: ["LLMModel", "CBv2CheckpointStorageModel"],
            textModel: ["LLMModel", "CBv2CheckpointStorageModel"],
            vlmWrapper: ["VLMModel", "QwenVisionSeamModel"],
        ]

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

        /// The protocols `type` conforms to in `source`'s class declarations and
        /// extensions, with the line each first appears on. A conformance list may
        /// span lines and carry attributes, `any`, generic arguments or a `where`
        /// clause; `MLXLLM.` / `MLXVLM.` qualifiers on the type are accepted.
        static func conformances(of type: String, in source: String) -> [String: Int] {
            let declaration = try! NSRegularExpression(
                pattern: #"(?m)^[ \t]*(?:@[A-Za-z_]+(?:\([^)]*\))?\s+)*"#
                    + #"(?:(?:public|internal|package|fileprivate|private|open|final)\s+)*"#
                    + #"(?:class|extension)\s+(?:MLXLLM\.|MLXVLM\.)?"#
                    + NSRegularExpression.escapedPattern(for: type)
                    + #"\s*:\s*([^{]*)\{"#)
            var found: [String: Int] = [:]
            let range = NSRange(source.startIndex..., in: source)
            for match in declaration.matches(in: source, range: range) {
                guard let list = Range(match.range(at: 1), in: source),
                    let whole = Range(match.range, in: source)
                else { continue }
                let line = source[..<whole.lowerBound].reduce(1) { $1 == "\n" ? $0 + 1 : $0 }
                var text = String(source[list])
                // Drop comments, then the `where` clause.
                text = text.split(separator: "\n").map { $0.components(separatedBy: "//")[0] }
                    .joined(
                        separator: " ")
                if let clause = text.range(of: #"\bwhere\b"#, options: .regularExpression) {
                    text = String(text[..<clause.lowerBound])
                }
                for item in text.split(separator: ",") {
                    var name = item.trimmingCharacters(in: .whitespacesAndNewlines)
                    for prefix in ["@unchecked ", "@preconcurrency ", "@retroactive ", "any "]
                    where name.hasPrefix(prefix) {
                        name = String(name.dropFirst(prefix.count)).trimmingCharacters(
                            in: .whitespaces)
                    }
                    if let generic = name.firstIndex(of: "<") { name = String(name[..<generic]) }
                    name = name.split(separator: ".").last.map(String.init) ?? name
                    guard !name.isEmpty, name.first!.isLetter else { continue }
                    if found[name] == nil { found[name] = line }
                }
            }
            return found
        }

        /// Every conformance of `wrapper` under its directory, with where it is declared.
        static func conformances(of wrapper: Wrapper) throws -> [String: String] {
            let directory = root.appendingPathComponent(wrapper.directory)
            var found: [String: String] = [:]
            let enumerator = try #require(
                FileManager.default.enumerator(at: directory, includingPropertiesForKeys: nil))
            for case let url as URL in enumerator where url.pathExtension == "swift" {
                let source = try String(contentsOf: url, encoding: .utf8)
                let relative = String(url.path.dropFirst(root.path.count + 1))
                for (name, line) in conformances(of: wrapper.name, in: source)
                where found[name] == nil {
                    found[name] = "\(relative):\(line)"
                }
            }
            return found
        }

        /// What to do about `proto`, which `missing` lacks while `having` conform.
        static func message(
            missing: Wrapper, proto: String, having: [(Wrapper, String)]
        ) -> String {
            let haves = having.map { "\($0.0.display) (\($0.1))" }.joined(separator: ", ")
            return
                "\(missing.display) does not conform to \(proto), which \(haves) \(having.count == 1 ? "does" : "do"). "
                + "Production serves every Qwen4 checkpoint through CBv2SteppableLanguageModelAdapter, which "
                + "reads `model as? \(proto)`, and every checkpoint with a vision config loads as MLXVLM.Qwen4Exp, "
                + "so the capability is inert or different on the \(missing.display) path. Add "
                + "`extension \(missing.name): \(proto)` in \(missing.home), forwarding to the text tower as "
                + "its other conformances do, or list \(proto) in Qwen4VLMParityGuardTests.byDesign for "
                + "\(missing.display) with the reason."
        }

        @Test func everyWrapperConformsToWhatTheOthersDo() throws {
            let found = try Dictionary(
                uniqueKeysWithValues: Self.wrappers.map { ($0, try Self.conformances(of: $0)) })
            let all = Set(found.values.flatMap(\.keys))
            for wrapper in Self.wrappers {
                let qualifiesForStoragePolicy = found[wrapper]!["CBv2CheckpointStorageModel"] != nil
                #expect(qualifiesForStoragePolicy == (wrapper != Self.vlmWrapper))
            }
            var problems: [String] = []
            for wrapper in Self.wrappers {
                let exempt = Self.byDesign.filter { $0.key != wrapper }.values.reduce(
                    into: Set<String>()
                ) {
                    $0.formUnion($1)
                }
                for proto in all.subtracting(found[wrapper]!.keys).subtracting(exempt).sorted() {
                    let having = Self.wrappers.compactMap { other in
                        found[other]![proto].map { (other, $0) }
                    }
                    problems.append(Self.message(missing: wrapper, proto: proto, having: having))
                }
            }
            let deferred = [
                "CBv2MTPCopyPrefixTargetProviding", "CBv2MTPPolicyTopTwoNonFiniteProviding",
                "CBv2RecurrentLayerSlicedPrefillForwardable",
            ]
            let onlyDeferred = problems.allSatisfy { problem in
                deferred.contains { problem.hasPrefix("\(Self.vlmWrapper.display) does not conform to \($0),") }
            }
            withKnownIssue(
                "A3B VLM lacks copy-prefix, fused top-two and sliced prefill conformances; 0.11.1", isIntermittent: false
            ) {
                #expect(problems.isEmpty, Comment(rawValue: problems.joined(separator: "\n")))
            } matching: { _ in onlyDeferred }
        }

        /// The scan is not vacuous: it reads the conformances the engine and the
        /// provider rely on, on every wrapper, from class lists and multi-line extensions.
        @Test func theScanReadsTheKnownConformances() throws {
            for wrapper in Self.wrappers {
                let found = try Self.conformances(of: wrapper)
                for proto in [
                    "Module", "KVCacheDimensionProvider", "CBv2TargetAuxiliaryAllocationProviding",
                    "CBv2PositionedRecurrentLanguageModelForwardable",
                    "CBv2PositionedRecurrentEmbeddingForwardable",
                    "CBv2RecurrentMTPForwardable", "CBv2Qwen4BatchCapabilityConfiguring",
                    "Qwen4ExpMTPTargeting",
                ] {
                    #expect(
                        found[proto] != nil, "\(wrapper.display): \(proto) not found by the scan")
                }
            }
        }

        @Test func theParserReadsEveryDeclarationShape() {
            let source = """
                public final class Qwen4Exp:
                    Module, VLMModel, // a comment
                    KVCacheDimensionProvider
                {
                }
                extension Qwen4Exp: @unchecked Sendable, any Foo, Bar<Int> where Baz: Qux {}
                extension MLXVLM.Qwen4Exp: CBv2PositionedRecurrentLanguageModelForwardable,
                    CBv2PositionedRecurrentEmbeddingForwardable
                {
                }
                extension Qwen4ExpModel: NotThisOne {}
                extension Qwen4Exp {
                }
                """
            let found = Self.conformances(of: "Qwen4Exp", in: source)
            #expect(
                Set(found.keys)
                    == [
                        "Module", "VLMModel", "KVCacheDimensionProvider", "Sendable", "Foo", "Bar",
                        "CBv2PositionedRecurrentLanguageModelForwardable",
                        "CBv2PositionedRecurrentEmbeddingForwardable",
                    ])
            #expect(found["KVCacheDimensionProvider"] == 1)
            #expect(found["CBv2PositionedRecurrentEmbeddingForwardable"] == 7)
        }

        /// The failure names the protocol, the wrapper that lacks it, where the
        /// others declare it, and where it belongs.
        @Test func theFailureNamesTheProtocolAndTheWrapperToExtend() {
            let text = Self.message(
                missing: Self.vlmWrapper, proto: "CBv2CertifiedTokenModel",
                having: [(Self.textWrapper, "Libraries/MLXLLM/Models/Qwen4ExpGreedyPick.swift:224")]
            )
            #expect(text.hasPrefix("MLXVLM.Qwen4Exp does not conform to CBv2CertifiedTokenModel"))
            #expect(
                text.contains(
                    "MLXLLM.Qwen4ExpModel (Libraries/MLXLLM/Models/Qwen4ExpGreedyPick.swift:224)"))
            #expect(
                text.contains(
                    "`extension Qwen4Exp: CBv2CertifiedTokenModel` in Libraries/MLXVLM/Models/Qwen4Exp.swift"
                ))
            #expect(text.contains("Qwen4VLMParityGuardTests.byDesign"))
        }
    }
}
