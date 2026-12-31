import Foundation
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// The app serves Qwen4 through `MLXVLM.Qwen4Exp`, for texts too, wrapped in
/// `CBv2SteppableLanguageModelAdapter`. The engine asks for a part by protocol. A
/// protocol that only the text models adopt works in every test that builds one and
/// never for a user, so this suite reads the sources: whatever the engine asks for and
/// `Qwen4ExpTextModel` adopts, the served class and the adapter adopt too, or it stands
/// in `notServed` with the reason.
@Suite struct Qwen4ServedModelMarksTests {
    static let notServed = [
        "CBv2MTPCopyPrefixTargetProviding":
            "pre-running copied windows (the pair lead): never measured or compared through the app",
        "CBv2MTPPolicyTopTwoNonFiniteProviding":
            "top two and the non-finite check in one launch: never measured or compared through the app",
        "CBv2RecurrentLayerSlicedPrefillForwardable":
            "prompt chunks sliced by layers: off by default",
        "CBv2CheckpointStorageModel":
            "names the loaded type for the saved prompt states' defaults, which an operator can set",
    ]

    /// Which protocols the engine asks for, and which classes adopt them.
    struct Sources {
        static let adapterFile = "SteppableAdapterV2.swift"
        var parents: [String: Set<String>] = [:]
        var adopted: [String: Set<String>] = [:]
        var askedOfAdapter: Set<String> = []
        var askedOfModel: Set<String> = []

        private let proto = #/\bprotocol\s+(\w+)\s*(?::\s*([^{]*))?\{/#
        private let type = #/\b(?:class|extension)\s+(\w+)\s*:\s*([^{]*)\{/#
        private let cast = #/\b(?:as\?|is)\s*\(?\s*(?:any\s+)?(\w+)/#
        private let word = #/\w+/#

        private func names(_ list: Substring) -> Set<String> {
            let clause = list.firstRange(of: #/\bwhere\b/#).map { list[..<$0.lowerBound] } ?? list
            return Set(clause.matches(of: word).map { String($0.output) })
        }

        mutating func add(_ source: String, file: String, isEngine: Bool) {
            let code = source.split(separator: "\n", omittingEmptySubsequences: false)
                .map { line in line.firstRange(of: "//").map { line[..<$0.lowerBound] } ?? line }
                .joined(separator: "\n")
            for match in code.matches(of: proto) {
                parents[String(match.output.1), default: []].formUnion(names(match.output.2 ?? ""))
            }
            for match in code.matches(of: type) {
                adopted[String(match.output.1), default: []].formUnion(names(match.output.2))
            }
            guard isEngine else { return }
            let asked = Set(code.matches(of: cast).map { String($0.output.1) })
            if file == Self.adapterFile {
                askedOfModel.formUnion(asked)
            } else {
                askedOfAdapter.formUnion(asked)
            }
        }

        /// What a class adopts, with the protocols those refine.
        func marks(_ name: String) -> Set<String> {
            var found: Set<String> = []
            var open = Array(adopted[name] ?? [])
            while let next = open.popLast() {
                if found.insert(next).inserted { open += parents[next] ?? [] }
            }
            return found
        }

        /// What the engine asks for and a text model has, and the served model or its adapter lacks.
        func missing(text: String, served: String, adapter: String) -> Set<String> {
            let text = marks(text)
            let served = marks(served)
            let adapter = marks(adapter)
            let protocols = Set(parents.keys)
            let engine = askedOfAdapter.intersection(protocols).intersection(text)
            let inner = askedOfModel.intersection(protocols).intersection(text)
            return engine.subtracting(adapter).union(engine.union(inner).subtracting(served))
        }
    }

    static func scan() throws -> Sources {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(
                "Libraries")
        var sources = Sources()
        let folders = [
            ("MLXLMCommon/ContinuousBatchingV2", "", true), ("MLXLLM/Models", "Qwen4Exp", false),
            ("MLXVLM/Models", "Qwen4Exp", false),
        ]
        for (folder, prefix, isEngine) in folders {
            let files = try #require(
                FileManager.default.enumerator(
                    at: root.appendingPathComponent(folder), includingPropertiesForKeys: nil))
            var count = 0
            for case let url as URL in files
            where url.pathExtension == "swift" && url.lastPathComponent.hasPrefix(prefix) {
                sources.add(
                    try String(contentsOf: url, encoding: .utf8), file: url.lastPathComponent,
                    isEngine: isEngine)
                count += 1
            }
            #expect(count > 0, "no sources in \(folder)")
        }
        return sources
    }

    @Test func theServedModelHasEveryPartTheEngineAsksFor() throws {
        let sources = try Self.scan()
        #expect(sources.askedOfAdapter.count > 80 && sources.askedOfModel.count > 25)
        #expect(sources.marks("Qwen4ExpTextModel").count > 20)
        for text in ["Qwen4ExpTextModel", "Qwen4ExpModel"] {
            let missing = sources.missing(
                text: text, served: "Qwen4Exp", adapter: "CBv2SteppableLanguageModelAdapter")
            let new = missing.subtracting(Self.notServed.keys).sorted()
            #expect(
                new.isEmpty,
                """
                \(text) has a part the app never runs: let MLXVLM.Qwen4Exp and \
                CBv2SteppableLanguageModelAdapter adopt it, or list it in notServed: \(new)
                """)
            let served = Set(Self.notServed.keys).subtracting(missing).sorted()
            #expect(served.isEmpty, "served now; take it out of notServed: \(served)")
        }
    }

    /// The same at run time, for the two the engine asks the adapter for.
    @Test func theListedPartsAreReallyNotServed() {
        let adapter = CBv2SteppableLanguageModelAdapter.self
        #expect(!(adapter is any CBv2MTPCopyPrefixTargetProviding.Type))
        #expect(!(adapter is any CBv2MTPPolicyTopTwoNonFiniteProviding.Type))
        #expect(Qwen4ExpTextModel.self is any CBv2MTPCopyPrefixTargetProviding.Type)
        #expect(Qwen4ExpTextModel.self is any CBv2MTPPolicyTopTwoNonFiniteProviding.Type)
        #expect(!(MLXVLM.Qwen4Exp.self is any CBv2RecurrentLayerSlicedPrefillForwardable.Type))
        #expect(!(MLXVLM.Qwen4Exp.self is any CBv2CheckpointStorageModel.Type))
        // And one that is served, so the question itself is right.
        #expect(MLXVLM.Qwen4Exp.self is any CBv2RecurrentMTPForwardable.Type)
        #expect(adapter is any CBv2RecurrentMTPSteppableModel.Type)
    }

    /// A part marked on the text model alone, as the uneven rows were.
    @Test func aPartOnTheTextModelAloneIsFound() {
        var sources = Sources()
        sources.add(
            """
            protocol Base {}
            protocol Part: Base {}  // extension Served: Part {}
            protocol Seam {}
            """, file: "Engine.swift", isEngine: true)
        sources.add("let on = mtp.model is any Seam", file: "Loop.swift", isEngine: true)
        sources.add(
            "extension Adapter: Seam { var on: Bool { (model as? any Part) != nil } }",
            file: Sources.adapterFile, isEngine: true)
        sources.add(
            "final class Text: Part {}\nextension Text: Seam {}", file: "Text.swift",
            isEngine: false)
        sources.add("final class Served: Seam {}", file: "Served.swift", isEngine: false)
        #expect(sources.marks("Text") == ["Part", "Base", "Seam"])
        #expect(sources.missing(text: "Text", served: "Served", adapter: "Adapter") == ["Part"])
        sources.add("extension Served: Part {}", file: "Served.swift", isEngine: false)
        #expect(sources.missing(text: "Text", served: "Served", adapter: "Adapter").isEmpty)
        #expect(sources.missing(text: "Text", served: "Served", adapter: "Nobody") == ["Seam"])
    }
}
