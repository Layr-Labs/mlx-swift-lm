#if canImport(AVFoundation)
// Copyright © 2026 Eigen Labs.

@preconcurrency import AVFoundation
import Foundation

/// Errors raised before or while AVFoundation reads an in-memory ISO BMFF video.
public enum MemoryBackedVideoAssetError: Error, Equatable, Sendable {
    case emptyData
    case invalidContainer
    case invalidRange
    case unexpectedResource
}

/// A movie whose bytes are produced on demand, such as one synthesized from
/// frames another process decodes. AVFoundation reads only the ranges it needs.
public protocol MemoryVideoSource: AnyObject, Sendable {
    /// The movie's full length in bytes.
    var byteCount: Int { get }
    /// The length of the encoded movie this one is produced from, which input
    /// limits and memory estimates count instead of `byteCount`.
    var encodedByteCount: Int { get }
    /// `AVFileType.mov` or `AVFileType.mp4`.
    var contentType: AVFileType { get }
    /// The bytes in `range`, which lies within `0 ..< byteCount`. Called on the
    /// asset's resource-loader queue; a thrown error fails that read.
    func bytes(in range: Range<Int>) throws -> Data
}

/// Owns an `AVURLAsset` whose bytes are served directly from memory.
///
/// `AVAssetResourceLoader` keeps its delegate weakly, so returning a bare
/// `AVURLAsset` is unsafe: the delegate (and therefore the bytes) can disappear
/// while AVFoundation is still probing or sampling the video. This owner keeps
/// the asset, loader, data, and delegate queue alive together. The custom URL is
/// never backed by a file or network resource.
public final class MemoryBackedVideoAsset: @unchecked Sendable {
    private let asset: AVURLAsset

    private let loader: MemoryAssetResourceLoader
    private let delegateQueue: DispatchQueue

    public var byteCount: Int { loader.byteCount }

    /// The encoded input's length: the bytes themselves, or what a produced
    /// movie's source reports. Input limits count this, not `byteCount`.
    public var encodedByteCount: Int { loader.encodedByteCount }

    /// Creates an in-memory ISO BMFF MP4 or QuickTime asset.
    ///
    /// The top-level atom table must be structurally complete. Modern files are
    /// identified from `ftyp`; legacy QuickTime files without `ftyp` must contain
    /// both `moov` and `mdat`. This rejects arbitrary bytes before AVFoundation
    /// sees them rather than asking the framework to infer an unrelated format.
    public convenience init(videoData data: Data) throws {
        try self.init(storage: .data(data), contentType: try Self.validatedContentType(data))
    }

    /// Creates an asset whose bytes `source` produces when AVFoundation asks
    /// for them.
    public convenience init(source: any MemoryVideoSource) throws {
        guard source.byteCount > 0 else { throw MemoryBackedVideoAssetError.emptyData }
        guard source.contentType == .mov || source.contentType == .mp4 else {
            throw MemoryBackedVideoAssetError.invalidContainer
        }
        try self.init(storage: .source(source), contentType: source.contentType.rawValue)
    }

    private init(storage: MemoryVideoStorage, contentType: String) throws {
        let token = UUID().uuidString.lowercased()
        // AVFoundation uses the URL extension as well as the resource-loader
        // type hint. A .mp4 URL can hide valid QuickTime PCM audio tracks even
        // when the same bytes and declared UTI correctly identify QuickTime.
        let suffix = contentType == "com.apple.quicktime-movie" ? "mov" : "mp4"
        guard let resourceURL = URL(string: "darkbloom-memory-video://\(token)/asset.\(suffix)")
        else {
            throw MemoryBackedVideoAssetError.invalidContainer
        }
        let loader = MemoryAssetResourceLoader(
            storage: storage,
            resourceURL: resourceURL,
            contentType: contentType,
            fault: VideoDataRequestFault.current)
        let queue = DispatchQueue(
            label: "ai.darkbloom.memory-video.\(token)",
            qos: .userInitiated)
        let asset = AVURLAsset(
            url: resourceURL,
            options: [
                AVURLAssetPreferPreciseDurationAndTimingKey: true,
                AVURLAssetReferenceRestrictionsKey:
                    AVAssetReferenceRestrictions.forbidAll.rawValue,
            ])
        asset.resourceLoader.setDelegate(loader, queue: queue)

        self.asset = asset
        self.loader = loader
        self.delegateQueue = queue
    }

    /// Runs an operation while keeping the asset's resource-loader owner alive.
    ///
    /// This is package-scoped so a bare memory-backed asset cannot escape through
    /// the public API. The explicit lifetime guarantee covers every suspension
    /// and every throwing exit from the operation.
    ///
    /// Once a read of a produced movie has failed, the operation throws a
    /// `VideoReaderFailure` with that read's error, even if it returned.
    package func withAsset<Result>(
        _ operation: (AVURLAsset) async throws -> Result
    ) async throws -> Result {
        defer { withExtendedLifetime(self) {} }
        try loader.throwIfProducedReadFailed()
        let result = try await operation(asset)
        try loader.throwIfProducedReadFailed()
        return result
    }

    package var resourceRequestCount: Int { loader.resourceRequestCount }

    static func validatedContentType(_ data: Data) throws -> String {
        guard !data.isEmpty else { throw MemoryBackedVideoAssetError.emptyData }
        guard data.count >= 8 else { throw MemoryBackedVideoAssetError.invalidContainer }

        let ftyp = UInt64(0x66_74_79_70)
        let moov = UInt64(0x6d_6f_6f_76)
        let mdat = UInt64(0x6d_64_61_74)
        let quickTimeBrand = UInt64(0x71_74_20_20)

        var offset = 0
        var ftypContentType: String?
        var foundMoov = false
        var foundMdat = false

        while offset < data.count {
            let remaining = data.count - offset
            guard remaining >= 8,
                let size32 = unsignedInteger(in: data, at: offset, byteCount: 4),
                let atomType = unsignedInteger(in: data, at: offset + 4, byteCount: 4)
            else { throw MemoryBackedVideoAssetError.invalidContainer }

            let headerSize: Int
            let atomSize: Int
            switch size32 {
            case 0:
                headerSize = 8
                atomSize = remaining
            case 1:
                headerSize = 16
                guard remaining >= headerSize,
                    let extendedSize = unsignedInteger(
                        in: data, at: offset + 8, byteCount: 8),
                    extendedSize >= UInt64(headerSize),
                    extendedSize <= UInt64(remaining)
                else { throw MemoryBackedVideoAssetError.invalidContainer }
                atomSize = Int(extendedSize)
            default:
                headerSize = 8
                guard size32 >= UInt64(headerSize), size32 <= UInt64(remaining) else {
                    throw MemoryBackedVideoAssetError.invalidContainer
                }
                atomSize = Int(size32)
            }

            let (atomEnd, overflow) = offset.addingReportingOverflow(atomSize)
            guard !overflow, atomEnd <= data.count else {
                throw MemoryBackedVideoAssetError.invalidContainer
            }

            switch atomType {
            case ftyp:
                guard ftypContentType == nil, size32 != 0, atomSize >= headerSize + 8,
                    let majorBrand = unsignedInteger(
                        in: data, at: offset + headerSize, byteCount: 4)
                else { throw MemoryBackedVideoAssetError.invalidContainer }
                ftypContentType =
                    majorBrand == quickTimeBrand ? AVFileType.mov.rawValue : AVFileType.mp4.rawValue
            case moov:
                foundMoov = true
            case mdat:
                foundMdat = true
            default:
                break
            }

            offset = atomEnd
        }

        if let ftypContentType {
            return ftypContentType
        }
        guard foundMoov, foundMdat else {
            throw MemoryBackedVideoAssetError.invalidContainer
        }
        return AVFileType.mov.rawValue
    }

    private static func unsignedInteger(
        in data: Data, at offset: Int, byteCount: Int
    ) -> UInt64? {
        guard offset >= 0, byteCount == 4 || byteCount == 8 else { return nil }
        let (end, overflow) = offset.addingReportingOverflow(byteCount)
        guard !overflow, end <= data.count else { return nil }

        var value: UInt64 = 0
        var index = data.index(data.startIndex, offsetBy: offset)
        for _ in 0 ..< byteCount {
            value = (value << 8) | UInt64(data[index])
            data.formIndex(after: &index)
        }
        return value
    }

    /// Computes the safe slice for an AVFoundation data request.
    ///
    /// AVFoundation may ask past EOF; that request is clamped to EOF. Negative,
    /// overflowing, backward, and wholly out-of-resource offsets are rejected.
    /// Kept internal so range semantics can be tested without constructing the
    /// framework-owned `AVAssetResourceLoadingRequest` type.
    static func responseRange(
        resourceLength: Int,
        requestedOffset: Int64,
        requestedLength: Int,
        currentOffset: Int64,
        requestsAllDataToEnd: Bool
    ) throws -> Range<Int> {
        guard resourceLength >= 0, requestedOffset >= 0, requestedLength >= 0,
            currentOffset >= 0
        else { throw MemoryBackedVideoAssetError.invalidRange }

        let length = Int64(resourceLength)
        let start = max(requestedOffset, currentOffset)
        guard start <= length else { throw MemoryBackedVideoAssetError.invalidRange }

        let requestedEnd: Int64
        if requestsAllDataToEnd {
            requestedEnd = length
        } else {
            let (end, overflow) = requestedOffset.addingReportingOverflow(
                Int64(requestedLength))
            guard !overflow, end >= start else {
                throw MemoryBackedVideoAssetError.invalidRange
            }
            requestedEnd = min(end, length)
        }

        return Int(start) ..< Int(requestedEnd)
    }
}

/// Fails data requests of the in-memory video resource loaders, for
/// fault-injection tests. A loader reads `current` when its asset is created;
/// production code never binds it. AVFoundation requests a failed range again,
/// so a reader pass fails only while the fault stays armed.
public final class VideoDataRequestFault: @unchecked Sendable {
    @TaskLocal public static var current: VideoDataRequestFault?

    private let offset: Int
    private let error: any Error & Sendable
    private let lock = NSLock()
    private var armed: Bool
    private var count = 0

    /// While armed, fails every data request whose range holds byte `offset`,
    /// after serving the bytes before it.
    public init(offset: Int, error: any Error & Sendable, armed: Bool = true) {
        self.offset = offset
        self.error = error
        self.armed = armed
    }

    public func arm() { lock.withLock { armed = true } }
    public func disarm() { lock.withLock { armed = false } }

    /// Requests failed so far.
    public var injected: Int { lock.withLock { count } }

    /// The bytes to serve before failing a request for `range`, and the error to
    /// fail it with; nil to serve the request in full.
    public func intercept(_ range: Range<Int>) -> (served: Range<Int>, error: any Error)? {
        guard range.contains(offset) else { return nil }
        return lock.withLock {
            guard armed else { return nil }
            count += 1
            return (range.lowerBound ..< offset, error)
        }
    }
}

private enum MemoryVideoStorage: @unchecked Sendable {
    case data(Data)
    case source(any MemoryVideoSource)

    var byteCount: Int {
        switch self {
        case .data(let data): data.count
        case .source(let source): source.byteCount
        }
    }

    var encodedByteCount: Int {
        switch self {
        case .data(let data): data.count
        case .source(let source): source.encodedByteCount
        }
    }

    func bytes(in range: Range<Int>) throws -> Data {
        switch self {
        case .data(let data):
            let lowerBound = data.index(data.startIndex, offsetBy: range.lowerBound)
            let upperBound = data.index(data.startIndex, offsetBy: range.upperBound)
            return data[lowerBound ..< upperBound]
        case .source(let source):
            let bytes = try source.bytes(in: range)
            guard bytes.count == range.count else { throw MemoryBackedVideoAssetError.invalidRange }
            return bytes
        }
    }

    /// A movie a `MemoryVideoSource` produces rather than bytes held here.
    var isProduced: Bool {
        if case .source = self { return true }
        return false
    }
}

private final class MemoryAssetResourceLoader: NSObject,
    AVAssetResourceLoaderDelegate, @unchecked Sendable
{
    let byteCount: Int
    let encodedByteCount: Int

    var resourceRequestCount: Int {
        stateLock.withLock { _resourceRequestCount }
    }

    private let storage: MemoryVideoStorage
    private let resourceURL: URL
    private let contentType: String
    private let fault: VideoDataRequestFault?
    private let stateLock = NSLock()
    private var _resourceRequestCount = 0
    private var producedReadFailure: (any Error)?

    init(
        storage: MemoryVideoStorage, resourceURL: URL, contentType: String,
        fault: VideoDataRequestFault?
    ) {
        self.storage = storage
        self.byteCount = storage.byteCount
        self.encodedByteCount = storage.encodedByteCount
        self.resourceURL = resourceURL
        self.contentType = contentType
        self.fault = fault
        super.init()
    }

    func resourceLoader(
        _ resourceLoader: AVAssetResourceLoader,
        shouldWaitForLoadingOfRequestedResource loadingRequest: AVAssetResourceLoadingRequest
    ) -> Bool {
        stateLock.withLock {
            _resourceRequestCount += 1
        }
        guard loadingRequest.request.url == resourceURL else {
            loadingRequest.finishLoading(with: MemoryBackedVideoAssetError.unexpectedResource)
            return true
        }

        if let information = loadingRequest.contentInformationRequest {
            information.contentType = contentType
            information.contentLength = Int64(byteCount)
            information.isByteRangeAccessSupported = true
            // A produced movie is read range by range; AVFoundation otherwise
            // asks for everything to the end at once.
            information.isEntireLengthAvailableOnDemand = storage.isProduced
        }

        guard let request = loadingRequest.dataRequest else {
            loadingRequest.finishLoading()
            return true
        }

        do {
            let range = try MemoryBackedVideoAsset.responseRange(
                resourceLength: byteCount,
                requestedOffset: request.requestedOffset,
                requestedLength: request.requestedLength,
                currentOffset: request.currentOffset,
                requestsAllDataToEnd: request.requestsAllDataToEndOfResource)
            if let injected = fault?.intercept(range) {
                try respond(request, of: loadingRequest, with: injected.served)
                recordFailedRead(injected.error)
                loadingRequest.finishLoading(with: injected.error)
                return true
            }
            try respond(request, of: loadingRequest, with: range)
            loadingRequest.finishLoading()
        } catch {
            recordFailedRead(error)
            loadingRequest.finishLoading(with: error)
        }
        return true
    }

    /// AVFoundation fills an uncompressed frame it could not read with blank or
    /// partial bytes and reports success, from a reader and an image generator
    /// alike. A produced movie that failed a read therefore fails every use.
    private func recordFailedRead(_ error: any Error) {
        guard storage.isProduced else { return }
        stateLock.withLock {
            if producedReadFailure == nil { producedReadFailure = error }
        }
    }

    func throwIfProducedReadFailed() throws {
        guard let failure = stateLock.withLock({ producedReadFailure }) else { return }
        throw VideoReaderFailure(status: AVAssetReader.Status.failed.rawValue, error: failure)
    }

    /// A produced movie is served in bounded pieces, so a long read never
    /// materializes at once, and stops producing once AVFoundation cancels it.
    private static let sourceChunkBytes = 8 << 20

    private func respond(
        _ request: AVAssetResourceLoadingDataRequest,
        of loadingRequest: AVAssetResourceLoadingRequest,
        with range: Range<Int>
    ) throws {
        guard !range.isEmpty else { return }
        guard storage.isProduced else {
            request.respond(with: try storage.bytes(in: range))
            return
        }
        var start = range.lowerBound
        while start < range.upperBound, !loadingRequest.isCancelled {
            let end = min(start + Self.sourceChunkBytes, range.upperBound)
            request.respond(with: try storage.bytes(in: start ..< end))
            start = end
        }
    }

    func resourceLoader(
        _ resourceLoader: AVAssetResourceLoader,
        didCancel loadingRequest: AVAssetResourceLoadingRequest
    ) {
        // Cancellation is terminal and owned by AVFoundation. In particular,
        // do not retry, fetch another URL, or materialize a fallback file.
    }
}
#endif
