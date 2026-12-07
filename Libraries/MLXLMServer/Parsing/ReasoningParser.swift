// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLMCommon

public enum ReasoningParserFormat: String, Codable, Sendable, CaseIterable {
    case none
    case deepseekR1 = "deepseek_r1"
    case qwen3
    case harmony
    case gemma4
    /// Muse Glimmer's Onyx frames: `to=self` is reasoning, `to=user` and
    /// output without a frame are content. Tool frames are not content.
    case onyx

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")

        switch raw {
        case "none", "off", "disabled":
            self = .none
        case "deepseek_r1", "deepseek", "r1", "think":
            self = .deepseekR1
        case "qwen3", "qwen":
            self = .qwen3
        case "harmony", "gpt_oss", "openai_harmony":
            self = .harmony
        case "gemma4", "gemma_4", "gemma":
            self = .gemma4
        case "onyx", "muse_glimmer", "atem":
            self = .onyx
        default:
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unsupported reasoning parser '\(raw)'"
            )
        }
    }
}

extension ReasoningParserFormat {
    /// The format a model's response protocol fixes, or `nil` when the model
    /// type leaves the choice to the caller.
    ///
    /// - Parameters:
    ///   - modelType: `model_type` of the checkpoint's `config.json`.
    ///   - toolCallFormat: the tool format the loaded model resolved to.
    public static func inferred(
        modelType: String?, toolCallFormat: ToolCallFormat? = nil
    ) -> ReasoningParserFormat? {
        if toolCallFormat == .atem { return .onyx }
        guard let modelType else { return nil }
        return ToolCallFormat.infer(from: modelType) == .atem ? .onyx : nil
    }
}

public struct ParsedReasoning: Sendable, Equatable {
    public var content: String
    public var reasoningContent: String?

    public init(content: String, reasoningContent: String?) {
        self.content = content
        self.reasoningContent = reasoningContent
    }
}

public struct ReasoningParser: Sendable {
    public var format: ReasoningParserFormat

    public init(format: ReasoningParserFormat) {
        self.format = format
    }

    public func parse(_ text: String) -> ParsedReasoning {
        switch format {
        case .none:
            return .init(content: text, reasoningContent: nil)
        case .deepseekR1, .qwen3:
            return parseThinkTags(text)
        case .harmony:
            return parseHarmony(text)
        case .gemma4:
            return parseGemma4(text)
        case .onyx:
            return parseOnyx(text)
        }
    }

    /// Frame bodies are kept as written. A reasoning frame that the token
    /// limit cut off is still reasoning.
    private func parseOnyx(_ text: String) -> ParsedReasoning {
        var parser = StreamingOnyxReasoningParser()
        let pieces = parser.parse(text) + parser.finish()
        let reasoning = pieces.compactMap(\.reasoningContent).joined()
        return .init(
            content: pieces.map(\.content).joined(),
            reasoningContent: reasoning.isEmpty ? nil : reasoning)
    }

    private func parseThinkTags(_ text: String) -> ParsedReasoning {
        var remaining = text
        var reasoning: [String] = []

        while let start = markerRange(of: "<think>", in: remaining) {
            guard
                let end = markerRange(
                    of: "</think>", in: remaining, range: start.upperBound ..< remaining.endIndex)
            else {
                // A length stop can leave a generated or prompt-seeded block
                // open. Its remainder is reasoning, never answer content.
                reasoning.append(String(remaining[start.upperBound...]))
                remaining = String(remaining[..<start.lowerBound])
                break
            }
            reasoning.append(String(remaining[start.upperBound ..< end.lowerBound]))
            remaining =
                String(remaining[..<start.lowerBound]) + String(remaining[end.upperBound...])
        }

        if reasoning.isEmpty, let end = markerRange(of: "</think>", in: remaining) {
            reasoning.append(String(remaining[..<end.lowerBound]))
            remaining = String(remaining[end.upperBound...])
        }

        let reasoningText = reasoning.joined(separator: "\n").trimmedForReasoning
        return .init(
            content: remaining.trimmedForReasoning,
            reasoningContent: reasoningText.isEmpty ? nil : reasoningText
        )
    }

    private func parseGemma4(_ text: String) -> ParsedReasoning {
        if StreamingGemma4ReasoningParser.reopenedThoughtsEnabled {
            var parser = StreamingGemma4ReasoningParser()
            let pieces = parser.parse(text) + parser.finish()
            let reasoning = pieces.compactMap(\.reasoningContent).joined().trimmedForReasoning
            return .init(
                content: pieces.map(\.content).joined().trimmedForReasoning,
                reasoningContent: reasoning.isEmpty ? nil : reasoning)
        }
        let channelOpen = "<|channel>"
        let channelClose = "<channel|>"
        let thoughtPrefix = "thought\n"
        let trailingMarkers = ["<turn|>", "<eos>"]

        guard let closeRange = markerRange(of: channelClose, in: text) else {
            // No close marker -- check for an unclosed thinking block
            var remaining = text
            if let openRange = markerRange(of: channelOpen, in: remaining) {
                var thinking = String(remaining[openRange.upperBound...])
                if startsWithMarker(thinking, thoughtPrefix) {
                    thinking = droppingMarker(thoughtPrefix, from: thinking)
                }
                let r = thinking.trimmedForReasoning
                return .init(content: "", reasoningContent: r.isEmpty ? nil : r)
            }
            // Strip bare thought\n prefix
            if startsWithMarker(remaining, thoughtPrefix) {
                remaining = droppingMarker(thoughtPrefix, from: remaining)
            }
            return .init(content: remaining.trimmedForReasoning, reasoningContent: nil)
        }

        var thinkingBlock = String(text[..<closeRange.lowerBound])
        var answer = String(text[closeRange.upperBound...])

        if let openRange = markerRange(of: channelOpen, in: thinkingBlock) {
            thinkingBlock = String(thinkingBlock[openRange.upperBound...])
        }
        if startsWithMarker(thinkingBlock, thoughtPrefix) {
            thinkingBlock = droppingMarker(thoughtPrefix, from: thinkingBlock)
        }

        for marker in trailingMarkers {
            answer = removingMarker(marker, from: answer)
        }

        let r = thinkingBlock.trimmedForReasoning
        return .init(
            content: answer.trimmedForReasoning,
            reasoningContent: r.isEmpty ? nil : r
        )
    }

    private func parseHarmony(_ text: String) -> ParsedReasoning {
        let channelMarker = "<|channel|>"
        let messageMarker = "<|message|>"
        let endMarkers = ["<|end|>", "<|return|>", "<|call|>"]
        var final: [String] = []
        var analysis: [String] = []
        var cursor = text.startIndex

        while let channelStart = markerRange(
            of: channelMarker, in: text, range: cursor ..< text.endIndex)
        {
            let channelNameStart = channelStart.upperBound
            guard
                let messageStart = markerRange(
                    of: messageMarker,
                    in: text,
                    range: channelNameStart ..< text.endIndex
                )
            else { break }

            let channel = String(text[channelNameStart ..< messageStart.lowerBound])
            let contentStart = messageStart.upperBound
            let contentEnd = firstRange(
                ofAny: endMarkers, in: text, range: contentStart ..< text.endIndex)
            let messageEnd = contentEnd?.lowerBound ?? text.endIndex
            let content = String(text[contentStart ..< messageEnd]).removingHarmonyRoleMarkers

            switch channel {
            case "analysis":
                analysis.append(content)
            case "final":
                final.append(content)
            default:
                break
            }

            cursor = contentEnd?.upperBound ?? text.endIndex
        }

        if final.isEmpty && analysis.isEmpty {
            return .init(content: text, reasoningContent: nil)
        }

        let reasoningText = analysis.joined(separator: "\n").trimmedForReasoning
        return .init(
            content: final.joined(separator: "\n").trimmedForReasoning,
            reasoningContent: reasoningText.isEmpty ? nil : reasoningText
        )
    }
}
