// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// The class a streamed failure reports: the one the collected response
/// reports for the same error.
///
/// Generated output that breaks the request's own contract is the model's, not
/// the server's. This covers a `response_format` answer that is not the
/// requested JSON (`invalidResponseFormatOutput`) and a second call under
/// `parallel_tool_calls: false` (`multipleToolCallsNotAllowed`). Another sample
/// can comply, and a server that collects the response answers 422. Streamed,
/// the chat failure frame (`ChatStreamFailure`) then carries `type`
/// `invalid_request_error` and `code` `tool_noncompliance`, and the Responses
/// `response.failed` event (`ResponsesStreamWriter`) carries `code`
/// `tool_noncompliance`.
///
/// An engine's own error declares its class by conforming to
/// `StreamFailureClassifying`: a provider's refusal of a call that breaks the
/// request's forced `tool_choice` or tool schema, which its collected response
/// answers 422, is then `invalid_request_error` / `tool_noncompliance` streamed
/// too. A declared `code` must be a closed token (lowercase ASCII letters,
/// digits and `_`, starting with a letter, at most 64 bytes); any other is
/// ignored, since a frame never carries request data. Every other failure
/// stays `server_error`.
///
/// `DARKBLOOM_STREAM_FAILURE_CLASS=0` (or `false`, `no`, `off`; read once per
/// process) restores the earlier frames: `server_error` for everything except
/// `multipleToolCallsNotAllowed`'s `code`, declared classes included.
public enum StreamFailureClass {
    public static let environmentKey = "DARKBLOOM_STREAM_FAILURE_CLASS"

    /// The process's setting.
    public static let enabledInProcess = enabled(in: ProcessInfo.processInfo.environment)

    static func enabled(in environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Tests only (nil: the process's setting).
    @TaskLocal package static var override: Bool?

    package static var isEnabled: Bool { override ?? enabledInProcess }

    static let serverError = "server_error"
    static let outputNoncompliance = "tool_noncompliance"

    /// The class an engine's error declares (`StreamFailureClassifying`).
    public struct Declared: Sendable, Equatable {
        /// The chat frame's error `type`.
        public enum ErrorType: String, Sendable, Equatable {
            case invalidRequestError = "invalid_request_error"
            case serverError = "server_error"
        }

        public let type: ErrorType
        /// A closed token, never request data (see `StreamFailureClass`).
        public let code: String

        public init(type: ErrorType, code: String) {
            self.type = type
            self.code = code
        }

        /// Output that breaks the request's own contract, as a collected 422:
        /// `invalid_request_error` / `tool_noncompliance`.
        public static let outputNoncompliance = Declared(
            type: .invalidRequestError, code: StreamFailureClass.outputNoncompliance)
    }

    /// The failure's `code`.
    static func code(for error: any Error) -> String {
        switch error as? MLXOpenAIServiceError {
        case .multipleToolCallsNotAllowed:
            return outputNoncompliance
        case .invalidResponseFormatOutput where isEnabled:
            return outputNoncompliance
        default:
            return declared(by: error)?.code ?? serverError
        }
    }

    /// The failure's error `type` (chat frames; Responses errors have none).
    static func type(for error: any Error) -> String {
        guard isEnabled else { return serverError }
        if let declared = declared(by: error) { return declared.type.rawValue }
        return code(for: error) == outputNoncompliance ? "invalid_request_error" : serverError
    }

    /// The class `error` declares, when the switch is on and its code is a
    /// closed token.
    static func declared(by error: any Error) -> Declared? {
        guard isEnabled, let classifying = error as? any StreamFailureClassifying,
            let declared = classifying.streamFailureClass, isClosedToken(declared.code)
        else { return nil }
        return declared
    }

    /// Lowercase ASCII letters, digits and `_`, starting with a letter, 1 to 64 bytes.
    static func isClosedToken(_ code: String) -> Bool {
        let bytes = Array(code.utf8)
        guard (1 ... 64).contains(bytes.count), let first = bytes.first,
            (0x61 ... 0x7A).contains(first)
        else {
            return false
        }
        return bytes.allSatisfy {
            (0x61 ... 0x7A).contains($0) || (0x30 ... 0x39).contains($0) || $0 == 0x5F
        }
    }
}

/// An engine error that declares the class its streamed failure reports
/// (`StreamFailureClass`): the class its collected response reports, so the
/// two shapes agree. Conform the error the engine's stream throws itself; a
/// wrapper must conform in its place.
///
/// Example: a refusal of a call whose arguments break the declared schema,
/// collected as a 422, declares `.outputNoncompliance`; the error's other
/// cases declare nil and keep the default class.
public protocol StreamFailureClassifying: Error {
    /// The class to report, or nil for the default; its `code` must be a
    /// closed token.
    var streamFailureClass: StreamFailureClass.Declared? { get }
}
