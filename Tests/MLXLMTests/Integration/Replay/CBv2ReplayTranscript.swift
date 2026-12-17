import CryptoKit
import Foundation

struct CBv2ReplayRequestTranscript: Codable, Equatable, Sendable {
    var label: String
    var promptTokenCount: Int
    var tokens: [Int]
    var text: String
    var finishReason: String
    var completionTokens: Int
    var promptUsageTokens: Int
    var prefixCacheHitTokens: Int
}

struct CBv2ReplayStepTranscript: Codable, Equatable, Sendable {
    var cycle: Int
    var engineStepsExecuted: Int
    var active: [String]
    var waiting: [String]
    var hasInFlight: Bool
    var prefixEntries: Int
}

/// Canonical, timestamp-free record of one scripted engine replay. Requests
/// are sorted by label and every array carries a fixed order, so equal engine
/// behavior encodes to identical bytes on every run.
struct CBv2ReplayTranscript: Codable, Equatable, Sendable {
    static let currentSchemaVersion = 1

    var schemaVersion: Int
    var scenarioName: String
    var requests: [CBv2ReplayRequestTranscript]
    var steps: [CBv2ReplayStepTranscript]

    init(
        schemaVersion: Int = currentSchemaVersion,
        scenarioName: String,
        requests: [CBv2ReplayRequestTranscript],
        steps: [CBv2ReplayStepTranscript]
    ) {
        self.schemaVersion = schemaVersion
        self.scenarioName = scenarioName
        self.requests = requests.sorted { $0.label < $1.label }
        self.steps = steps
    }

    func canonicalData(pretty: Bool = false) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting =
            pretty
            ? [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes]
            : [.sortedKeys, .withoutEscapingSlashes]
        return try encoder.encode(self)
    }

    func digest() throws -> String {
        let hash = SHA256.hash(data: try canonicalData())
        return hash.map { String(format: "%02x", $0) }.joined()
    }

    static func decode(_ data: Data) throws -> CBv2ReplayTranscript {
        let transcript = try JSONDecoder().decode(CBv2ReplayTranscript.self, from: data)
        guard transcript.schemaVersion == currentSchemaVersion else {
            throw CBv2ReplayError.unsupportedTranscriptSchemaVersion(transcript.schemaVersion)
        }
        return transcript
    }
}

enum CBv2ReplayDifference: Equatable, Sendable, CustomStringConvertible {
    case schemaVersion(expected: Int, actual: Int)
    case scenarioName(expected: String, actual: String)
    case missingRequest(String)
    case unexpectedRequest(String)
    case tokenCount(label: String, expected: Int, actual: Int)
    case tokenDivergence(label: String, index: Int, expected: Int, actual: Int)
    case finishReason(label: String, expected: String, actual: String)
    case textMismatch(label: String)
    case usage(label: String, field: String, expected: Int, actual: Int)
    case stepCount(expected: Int, actual: Int)
    case stepMismatch(cycle: Int, field: String, expected: String, actual: String)

    var description: String {
        switch self {
        case .schemaVersion(let expected, let actual):
            return "schemaVersion expected \(expected), got \(actual)"
        case .scenarioName(let expected, let actual):
            return "scenarioName expected '\(expected)', got '\(actual)'"
        case .missingRequest(let label):
            return "missing request '\(label)'"
        case .unexpectedRequest(let label):
            return "unexpected request '\(label)'"
        case .tokenCount(let label, let expected, let actual):
            return "request '\(label)' token count expected \(expected), got \(actual)"
        case .tokenDivergence(let label, let index, let expected, let actual):
            return "request '\(label)' token[\(index)] expected \(expected), got \(actual)"
        case .finishReason(let label, let expected, let actual):
            return "request '\(label)' finishReason expected '\(expected)', got '\(actual)'"
        case .textMismatch(let label):
            return "request '\(label)' rendered text differs"
        case .usage(let label, let field, let expected, let actual):
            return "request '\(label)' usage.\(field) expected \(expected), got \(actual)"
        case .stepCount(let expected, let actual):
            return "step count expected \(expected), got \(actual)"
        case .stepMismatch(let cycle, let field, let expected, let actual):
            return "step cycle \(cycle) \(field) expected '\(expected)', got '\(actual)'"
        }
    }
}

enum CBv2ReplayComparator {
    /// Full transcript comparison: tokens, finish reasons, text, usage and
    /// step-by-step scheduler snapshots must all agree. An empty result is
    /// exact equality. A missing expected request never compares equal.
    static func compare(
        _ expected: CBv2ReplayTranscript, _ actual: CBv2ReplayTranscript
    ) -> [CBv2ReplayDifference] {
        var differences: [CBv2ReplayDifference] = []
        if expected.schemaVersion != actual.schemaVersion {
            differences.append(
                .schemaVersion(expected: expected.schemaVersion, actual: actual.schemaVersion))
        }
        if expected.scenarioName != actual.scenarioName {
            differences.append(
                .scenarioName(expected: expected.scenarioName, actual: actual.scenarioName))
        }
        differences.append(
            contentsOf: requestDifferences(expected.requests, actual.requests, tokenOnly: false))
        if expected.steps.count != actual.steps.count {
            differences.append(
                .stepCount(expected: expected.steps.count, actual: actual.steps.count))
        }
        for (e, a) in zip(expected.steps, actual.steps) {
            if e.cycle != a.cycle {
                differences.append(
                    .stepMismatch(
                        cycle: e.cycle, field: "cycle", expected: "\(e.cycle)", actual: "\(a.cycle)"
                    ))
            }
            if e.engineStepsExecuted != a.engineStepsExecuted {
                differences.append(
                    .stepMismatch(
                        cycle: e.cycle, field: "engineStepsExecuted",
                        expected: "\(e.engineStepsExecuted)", actual: "\(a.engineStepsExecuted)"))
            }
            if e.active != a.active {
                differences.append(
                    .stepMismatch(
                        cycle: e.cycle, field: "active", expected: "\(e.active)",
                        actual: "\(a.active)"))
            }
            if e.waiting != a.waiting {
                differences.append(
                    .stepMismatch(
                        cycle: e.cycle, field: "waiting", expected: "\(e.waiting)",
                        actual: "\(a.waiting)"))
            }
            if e.hasInFlight != a.hasInFlight {
                differences.append(
                    .stepMismatch(
                        cycle: e.cycle, field: "hasInFlight", expected: "\(e.hasInFlight)",
                        actual: "\(a.hasInFlight)"))
            }
            if e.prefixEntries != a.prefixEntries {
                differences.append(
                    .stepMismatch(
                        cycle: e.cycle, field: "prefixEntries", expected: "\(e.prefixEntries)",
                        actual: "\(a.prefixEntries)"))
            }
        }
        return differences
    }

    /// Token-exactness comparison: per-request emitted token IDs, finish
    /// reason and completion-token count, independent of batch composition,
    /// arrival order, rendered text and step snapshots.
    static func compareTokens(
        _ expected: CBv2ReplayTranscript, _ actual: CBv2ReplayTranscript
    ) -> [CBv2ReplayDifference] {
        requestDifferences(expected.requests, actual.requests, tokenOnly: true)
    }

    private static func requestDifferences(
        _ expected: [CBv2ReplayRequestTranscript],
        _ actual: [CBv2ReplayRequestTranscript],
        tokenOnly: Bool
    ) -> [CBv2ReplayDifference] {
        var differences: [CBv2ReplayDifference] = []
        let expectedByLabel = Dictionary(
            expected.map { ($0.label, $0) }, uniquingKeysWith: { first, _ in first })
        let actualByLabel = Dictionary(
            actual.map { ($0.label, $0) }, uniquingKeysWith: { first, _ in first })
        for label in Set(expectedByLabel.keys).union(actualByLabel.keys).sorted() {
            guard let e = expectedByLabel[label] else {
                differences.append(.unexpectedRequest(label))
                continue
            }
            guard let a = actualByLabel[label] else {
                differences.append(.missingRequest(label))
                continue
            }
            if e.finishReason != a.finishReason {
                differences.append(
                    .finishReason(label: label, expected: e.finishReason, actual: a.finishReason))
            }
            if e.tokens.count != a.tokens.count {
                differences.append(
                    .tokenCount(label: label, expected: e.tokens.count, actual: a.tokens.count))
            } else if e.tokens != a.tokens {
                if let mismatch = zip(e.tokens, a.tokens).enumerated().first(where: {
                    $0.element.0 != $0.element.1
                }) {
                    differences.append(
                        .tokenDivergence(
                            label: label, index: mismatch.offset,
                            expected: mismatch.element.0, actual: mismatch.element.1))
                } else {
                    differences.append(
                        .tokenCount(label: label, expected: e.tokens.count, actual: a.tokens.count))
                }
            }
            if e.completionTokens != a.completionTokens {
                differences.append(
                    .usage(
                        label: label, field: "completionTokens", expected: e.completionTokens,
                        actual: a.completionTokens))
            }
            if tokenOnly { continue }
            if e.text != a.text {
                differences.append(.textMismatch(label: label))
            }
            if e.promptTokenCount != a.promptTokenCount {
                differences.append(
                    .usage(
                        label: label, field: "promptTokenCount", expected: e.promptTokenCount,
                        actual: a.promptTokenCount))
            }
            if e.promptUsageTokens != a.promptUsageTokens {
                differences.append(
                    .usage(
                        label: label, field: "promptUsageTokens", expected: e.promptUsageTokens,
                        actual: a.promptUsageTokens))
            }
            if e.prefixCacheHitTokens != a.prefixCacheHitTokens {
                differences.append(
                    .usage(
                        label: label, field: "prefixCacheHitTokens",
                        expected: e.prefixCacheHitTokens, actual: a.prefixCacheHitTokens))
            }
        }
        return differences
    }
}
