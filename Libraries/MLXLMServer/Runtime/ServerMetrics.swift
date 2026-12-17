// Copyright © 2026 Eigen Labs Inc.

import Foundation
import os

public struct ServerMetricsSnapshot: Codable, Sendable, Equatable {
    public var requestsTotal: Int
    public var chatCompletionsTotal: Int
    public var responsesTotal: Int
    public var errorsTotal: Int
    public var promptTokensTotal: Int
    public var completionTokensTotal: Int
    public var uptimeSeconds: Double

    private enum CodingKeys: String, CodingKey {
        case requestsTotal = "requests_total"
        case chatCompletionsTotal = "chat_completions_total"
        case responsesTotal = "responses_total"
        case errorsTotal = "errors_total"
        case promptTokensTotal = "prompt_tokens_total"
        case completionTokensTotal = "completion_tokens_total"
        case uptimeSeconds = "uptime_seconds"
    }
}

/// Lock-protected server metrics counter (zero actor hop on OpenAI ingress).
public final class ServerMetrics: Sendable {
    private enum RequestKind {
        case chat
        case response
        case other
    }

    private struct Counters: Sendable {
        var requestsTotal = 0
        var chatCompletionsTotal = 0
        var responsesTotal = 0
        var errorsTotal = 0
        var promptTokensTotal = 0
        var completionTokensTotal = 0
    }

    private let startedAt: Date
    private let counters = OSAllocatedUnfairLock(initialState: Counters())

    public init(startedAt: Date = Date()) {
        self.startedAt = startedAt
    }

    func recordChatRequest() {
        record(.chat)
    }

    func recordResponseRequest() {
        record(.response)
    }

    func recordOtherRequest() {
        record(.other)
    }

    private func record(_ kind: RequestKind) {
        counters.withLock { state in
            state.requestsTotal += 1
            switch kind {
            case .chat:
                state.chatCompletionsTotal += 1
            case .response:
                state.responsesTotal += 1
            case .other:
                break
            }
        }
    }

    func recordError() {
        counters.withLock { $0.errorsTotal += 1 }
    }

    func recordUsage(_ usage: OpenAIUsage?) {
        guard let usage else {
            return
        }
        counters.withLock { state in
            state.promptTokensTotal += usage.promptTokens
            state.completionTokensTotal += usage.completionTokens
        }
    }

    public func snapshot(now: Date = Date()) -> ServerMetricsSnapshot {
        let state = counters.withLock { $0 }
        return .init(
            requestsTotal: state.requestsTotal,
            chatCompletionsTotal: state.chatCompletionsTotal,
            responsesTotal: state.responsesTotal,
            errorsTotal: state.errorsTotal,
            promptTokensTotal: state.promptTokensTotal,
            completionTokensTotal: state.completionTokensTotal,
            uptimeSeconds: now.timeIntervalSince(startedAt)
        )
    }

    public func prometheusText(now: Date = Date()) -> String {
        let snapshot = snapshot(now: now)
        return """
            # TYPE mlx_server_requests_total counter
            mlx_server_requests_total \(snapshot.requestsTotal)
            # TYPE mlx_server_chat_completions_total counter
            mlx_server_chat_completions_total \(snapshot.chatCompletionsTotal)
            # TYPE mlx_server_responses_total counter
            mlx_server_responses_total \(snapshot.responsesTotal)
            # TYPE mlx_server_errors_total counter
            mlx_server_errors_total \(snapshot.errorsTotal)
            # TYPE mlx_server_prompt_tokens_total counter
            mlx_server_prompt_tokens_total \(snapshot.promptTokensTotal)
            # TYPE mlx_server_completion_tokens_total counter
            mlx_server_completion_tokens_total \(snapshot.completionTokensTotal)
            # TYPE mlx_server_uptime_seconds gauge
            mlx_server_uptime_seconds \(snapshot.uptimeSeconds)

            """
    }
}
