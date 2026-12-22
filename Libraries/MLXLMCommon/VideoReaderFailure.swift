// Copyright © 2026 Eigen Labs.

#if canImport(AVFoundation)
@preconcurrency import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import VideoToolbox

/// An `AVAssetReader` pass over a video or audio track that ended in a state
/// other than `.completed`.
///
/// Holds the track's medium, the reader's status and the domain and code of its
/// error and of each underlying error. It never holds media bytes, frames,
/// samples or error descriptions.
public struct VideoReaderFailure: Error, Equatable, Sendable, CustomStringConvertible {
    /// The kind of track the reader read.
    public enum Medium: String, Sendable {
        case video, audio
    }

    public struct Code: Equatable, Sendable {
        public let domain: String
        public let code: Int

        public init(domain: String, code: Int) {
            self.domain = domain
            self.code = code
        }
    }

    public let medium: Medium
    /// `AVAssetReader.Status.rawValue` when the pass ended.
    public let status: Int
    /// The reader's error first, then its `NSUnderlyingErrorKey` chain.
    public let codes: [Code]

    static let maximumChainDepth = 4

    public init(status: Int, error: (any Error)?, medium: Medium = .video) {
        self.medium = medium
        self.status = status
        var codes: [Code] = []
        var next = error.map { $0 as NSError }
        while let current = next, codes.count < Self.maximumChainDepth {
            codes.append(Code(domain: current.domain, code: current.code))
            next = current.userInfo[NSUnderlyingErrorKey] as? NSError
        }
        self.codes = codes
    }

    public init(reader: AVAssetReader, medium: Medium = .video) {
        self.init(status: reader.status.rawValue, error: reader.error, medium: medium)
    }

    /// `error` as a reader failure when AVFoundation says why it could not read
    /// the media, such as an image generator's or an asset property's error. Nil
    /// for any other error, a cancelled operation, and an unknown error without a
    /// cause: those say nothing about the media or the decoder.
    public init?(explaining error: any Error, medium: Medium = .video) {
        let native = error as NSError
        guard native.domain == AVFoundationErrorDomain,
            native.code != AVError.Code.operationCancelled.rawValue,
            native.code != AVError.Code.unknown.rawValue
                || native.userInfo[NSUnderlyingErrorKey] != nil
        else { return nil }
        self.init(
            status: AVAssetReader.Status.failed.rawValue, error: native, medium: medium)
    }

    /// The failure of a reader pass over the frame of `track` at `time`. Nil when
    /// the pass reads it, could not run, or failed with an error that explains
    /// nothing. An image generator reports a damaged sample as a
    /// decoder malfunction, which is transient; the reader names the sample. A
    /// generator's transient error is the machine's unless this blames the media.
    package static func readingFrame(
        of asset: AVAsset, track: AVAssetTrack, at time: CMTime, fps: Double
    ) throws -> VideoReaderFailure? {
        guard let reader = try? AVAssetReader(asset: asset) else { return nil }
        let output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { return nil }
        reader.add(output)
        reader.timeRange = CMTimeRange(
            start: time,
            duration: CMTime(seconds: fps > 0 ? 1 / fps : 1, preferredTimescale: 1_000_000))
        defer { reader.cancelReading() }
        if reader.startReading() {
            while VideoReaderRetry.nextSample(output, of: reader) != nil {
                try Task.checkCancellation()
            }
        }
        guard reader.status == .failed, let error = reader.error else { return nil }
        return VideoReaderFailure(explaining: error)
    }

    /// `AVErrorMediaServicesWereReset` and `AVErrorOperationInterrupted`. `AVError.Code`
    /// declares them on iOS only; the codes mean the same in any SDK.
    static let mediaServicesWereReset = -11819
    static let operationInterrupted = -11847
    /// `AVErrorSandboxExtensionDenied`, `AVErrorMediaExtensionDisabled` and
    /// `AVErrorMediaExtensionConflict`, the last two declared for macOS 15.
    static let sandboxExtensionDenied = -11884
    static let mediaExtensionDisabled = -11886
    static let mediaExtensionConflict = -11887
    /// `memFullErr`, which Core Services declares on macOS only.
    static let memoryFull = -108

    /// Decoder, hardware, memory, permission and interruption faults of the
    /// decoding machine. Another provider can decode the same bytes, so these
    /// refuse as retryable. A missing decoder is not one: that is usually a codec
    /// no machine decodes, though AV1 depends on the machine.
    /// Audio and video passes share the table; only video passes raise
    /// VideoToolbox codes.
    static let transientCodes: [String: Set<Int>] = [
        AVFoundationErrorDomain: [
            AVError.Code.outOfMemory.rawValue,
            AVError.Code.decoderTemporarilyUnavailable.rawValue,
            AVError.Code.diskFull.rawValue,
            AVError.Code.rosettaNotInstalled.rawValue,
            mediaServicesWereReset,
            operationInterrupted,
            sandboxExtensionDenied,
            mediaExtensionDisabled,
            mediaExtensionConflict,
        ],
        NSOSStatusErrorDomain: [
            Int(kVTInvalidSessionErr),
            Int(kVTAllocationFailedErr),
            Int(kVTVideoDecoderMalfunctionErr),
            Int(kVTVideoDecoderNotAvailableNowErr),
            Int(kVTVideoDecoderRemovedErr),
            Int(kVTCouldNotCreateInstanceErr),
            Int(kVTSessionMalfunctionErr),
            Int(kVTVideoDecoderNeedsRosettaErr),
            Int(kVTVideoDecoderCallbackMessagingErr),
            Int(kVTVideoDecoderUnknownErr),
            Int(kVTExtensionDisabledErr),
            memoryFull,
            Int(kCMBlockBufferStructureAllocationFailedErr),
            Int(kCMBlockBufferBlockAllocationFailedErr),
            Int(kCMFormatDescriptionError_AllocationFailed),
            Int(kCMSampleBufferError_AllocationFailed),
            Int(kCMSimpleQueueError_AllocationFailed),
            Int(kCMBufferQueueError_AllocationFailed),
            Int(kCMClockError_AllocationFailed),
            Int(kCMTimebaseError_AllocationFailed),
            Int(kCMSyncError_AllocationFailed),
            Int(kCVReturnAllocationFailed),
            Int(kCVReturnPoolAllocationFailed),
            Int(kCVReturnWouldExceedAllocationThreshold),
            Int(kCVReturnRetry),
        ],
        NSPOSIXErrorDomain: [
            Int(ENOMEM), Int(ENFILE), Int(EMFILE), Int(ENOSPC),
        ],
        NSCocoaErrorDomain: [
            CocoaError.Code.xpcConnectionInterrupted.rawValue,
            CocoaError.Code.xpcConnectionInvalid.rawValue,
        ],
    ]

    /// True when any code in the chain is a known decoder, hardware or
    /// interruption fault. Every other failure is a property of the media.
    public var isTransient: Bool {
        codes.contains { Self.transientCodes[$0.domain]?.contains($0.code) == true }
    }

    public var description: String {
        let chain = codes.map { "\($0.domain) \($0.code)" }.joined(separator: " < ")
        return "\(medium.rawValue) reader status \(status): \(chain.isEmpty ? "no error" : chain)"
    }
}

/// Runs a video or audio reader pass a second time, with a new reader over the
/// same asset, when the first pass throws a `VideoReaderFailure`. The second
/// pass decodes the same bytes, so a success returns the same output.
public enum VideoReaderRetry {
    public typealias Observer = @Sendable (_ failure: VideoReaderFailure, _ retrying: Bool) -> Void

    /// Receives every failed pass. `retrying` is true when a second pass follows.
    @TaskLocal public static var failedPassObserver: Observer?

    /// Tests only: runs before each sample read with that reader, on the reading
    /// thread, so a test can end a reader partway.
    @TaskLocal public static var beforeReadForTesting: (@Sendable (AVAssetReader) -> Void)?

    public static func run<Output>(
        isolation: isolated (any Actor)? = #isolation, _ pass: () async throws -> Output
    ) async throws -> Output {
        do {
            return try await pass()
        } catch let failure as VideoReaderFailure {
            // A cancelled task does not retry: the reader failed because it was stopped.
            guard !Task.isCancelled else {
                report(failure, retrying: false)
                throw CancellationError()
            }
            report(failure, retrying: true)
            do {
                return try await pass()
            } catch let failure as VideoReaderFailure {
                report(failure, retrying: false)
                throw failure
            }
        }
    }

    /// Reports `failure` to the task's observer.
    public static func report(_ failure: VideoReaderFailure, retrying: Bool) {
        failedPassObserver?(failure, retrying)
    }

    /// The next sample of `reader`'s `output`, after the task's test hook.
    public static func nextSample(_ output: AVAssetReaderOutput, of reader: AVAssetReader)
        -> CMSampleBuffer?
    {
        beforeReadForTesting?(reader)
        return output.copyNextSampleBuffer()
    }
}
#endif
