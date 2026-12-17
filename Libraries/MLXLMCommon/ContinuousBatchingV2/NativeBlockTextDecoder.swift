import Foundation

/// Decode complete committed blocks together, preserving tokenizer cleanup
/// inside a block. Hold trailing whitespace/incomplete UTF-8 until it is stable
/// across the next block; never repair or re-emit already-published bytes.
/// Unexpected non-boundary rewrites are recoverable errors, not corrupted JSON.
public final class CBv2NativeBlockTextDecoder {
    private let tokenizer: any Tokenizer
    private let holdback: StopHoldback
    private let stopScalars: [[Unicode.Scalar]]
    /// With a scope, the stop the holdback matched starts where the released
    /// text ends; without one, at the earliest occurrence (today's search).
    private let scoped: Bool
    private var releasedScalars = 0
    private var tokens = [Int]()
    private var emitted = [UInt8]()
    public private(set) var matchedStopString = false
    /// Original token prefix through the token completing the selected stop.
    /// A final token can contain additional bytes; tokens cannot be split or
    /// recovered by re-encoding the displayed prefix.
    public private(set) var stopTokenCount: Int?

    /// `stopScope` limits where stop strings apply (`CBv2StopStringScope`, as
    /// `DetokenizerBridgeV2` takes it): for example not inside reasoning or a
    /// tool-call frame. nil matches them over the whole output, as before.
    public init(
        tokenizer: any Tokenizer, stopStrings: [String], stopScope: CBv2StopStringScope? = nil
    ) {
        self.tokenizer = tokenizer
        self.holdback = StopHoldback(stopStrings: stopStrings, scope: stopScope)
        self.stopScalars = stopStrings.filter { !$0.isEmpty }.map { Array($0.unicodeScalars) }
        self.scoped = stopScope != nil
    }

    public func append(_ block: [Int], terminal: Bool = false) throws -> String {
        guard !matchedStopString else { return "" }
        tokens.append(contentsOf: block)
        let decoded = tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
        var scalars = Array(decoded.unicodeScalars)
        if !terminal {
            while let last = scalars.last,
                last.value == 0xfffd || last.properties.isWhitespace
            {
                scalars.removeLast()
            }
        }
        let bytes = Array(String(String.UnicodeScalarView(scalars)).utf8)
        guard bytes.starts(with: emitted) else {
            throw CBv2NativeBlockError.tokenizerRewroteCommittedText
        }
        let delta = String(decoding: bytes.dropFirst(emitted.count), as: UTF8.self)
        emitted = bytes
        let scan = holdback.ingest(delta)
        matchedStopString = scan.stopped
        if scan.stopped {
            // The holdback releases everything before the match it stopped on,
            // so with a scope that match starts where the released text ends (an
            // earlier occurrence sits in a span the scope excludes).
            let start = scoped ? releasedScalars + scan.text.unicodeScalars.count : nil
            stopTokenCount = try tokenBoundaryThroughStop(in: scalars, matchStart: start)
        }
        let text = scan.text + (terminal && !scan.stopped ? holdback.flush() : "")
        releasedScalars += text.unicodeScalars.count
        return text
    }

    private func tokenBoundaryThroughStop(in scalars: [Unicode.Scalar], matchStart: Int?) throws
        -> Int
    {
        // Match the holdback's exact scalar semantics, not Foundation's
        // canonically equivalent string search. Earliest start wins (or, scoped,
        // the start the holdback matched at); for overlapping stops at that
        // start, use the first completed delimiter.
        var selected: (start: Int, end: Int)?
        for stop in stopScalars where stop.count <= scalars.count {
            let starts: ClosedRange<Int>
            if let matchStart {
                guard matchStart + stop.count <= scalars.count else { continue }
                starts = matchStart ... matchStart
            } else {
                starts = 0 ... (scalars.count - stop.count)
            }
            for start in starts {
                guard scalars[start ..< (start + stop.count)].elementsEqual(stop) else { continue }
                let end = start + stop.count
                if selected == nil || start < selected!.start
                    || (start == selected!.start && end < selected!.end)
                {
                    selected = (start, end)
                }
                break
            }
        }
        guard let selected, !tokens.isEmpty else {
            throw CBv2NativeBlockError.unsupportedRequest("stop boundary")
        }
        let prefix = Array(String(String.UnicodeScalarView(scalars[..<selected.end])).utf8)
        // Stop-only slow path. Prefix decoding respects cleanup, multi-byte
        // tokens and delimiters inside one token. Do not binary-search a
        // tokenizer whose cleanup is not necessarily monotonic.
        for count in 1 ... tokens.count {
            let decoded = tokenizer.decode(
                tokenIds: Array(tokens.prefix(count)), skipSpecialTokens: false)
            if decoded.utf8.starts(with: prefix) { return count }
        }
        throw CBv2NativeBlockError.unsupportedRequest("stop token boundary")
    }
}
