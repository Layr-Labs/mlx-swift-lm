// Copyright © 2024 Apple Inc.

import AVFoundation
@preconcurrency import CoreImage.CIFilterBuiltins
import MLX
import MLXLMCommon

public typealias VideoFrame = UserInput.VideoFrame
public typealias VideoProcessing = UserInput.VideoProcessing

public struct ProcessedFrames {
    public let frames: [MLXArray]
    public let timestamps: [CMTime]
    public let totalDuration: CMTime
}

/// Metadata needed to bound video decoding without exposing the underlying asset.
public struct VideoMetadata {
    public struct Track {
        /// Dimensions reported by the track's codec format descriptions.
        public let decodedFrameDimensions: [CGSize]
        /// Presentation dimensions, when AVFoundation can load them.
        public let naturalSize: CGSize?
    }

    public let duration: CMTime
    public let tracks: [Track]
    /// Whether every track, of any media type, keeps its samples in the asset's
    /// own bytes. A reference movie's tracks point at other files or URLs, which
    /// a memory-backed asset does not read (`AVAssetReferenceRestrictions.forbidAll`).
    public let isSelfContained: Bool
}

// `.cacheIntermediates: false` prevents CoreImage from holding IOSurface-backed
// GPU textures between frames. With the default (caching) context, a large-library
// scan accumulates thousands of cached intermediate surfaces and hits the
// per-process IOSurface limit of 16384, crashing the render pipeline.
// Batch-processing never re-renders the same frame twice, so the cache buys nothing.
#if compiler(>=6.2)  // proxy check for macOS 26 SDK, where CIContext is Sendable
private let context = CIContext(options: [.cacheIntermediates: false])
#else
nonisolated(unsafe) private let context = CIContext(options: [.cacheIntermediates: false])
#endif

/// Collection of methods for processing media (images, video, etc.).
///
/// A typical image preparation pipeline might look like this:
///
/// ```swift
/// var image: CIImage
/// image = MediaProcessing.inSRGBToneCurveSpace(image)
///
/// // Apply user instructions
/// image = MediaProcessing.apply(image, processing: processing)
///
/// image = MediaProcessing.resampleBicubic(image, to: config.size.cgSize)
/// image = MediaProcessing.normalize(
///     image, mean: config.imageMeanTuple, std: config.imageStdTuple)
///
/// return MediaProcessing.asMLXArray(image)
/// ```
///
/// This is the responsibility of the `UserInputProcessor`.
public enum MediaProcessing {

    /// VLM media processing is normally done without regard to the colorspace. Many,
    /// though not all, images are stored in sRGB and this will be the implicit colorspace
    /// used. This converts to a colorspace with an sRGB tone curve, though not necessarily
    /// sRGB primaries, etc.
    ///
    /// See ``inLinearToneCurveSpace(_:)``
    public static func inSRGBToneCurveSpace(_ image: CIImage) -> CIImage {
        let filter = CIFilter.linearToSRGBToneCurve()
        filter.inputImage = image
        return filter.outputImage!
    }

    /// Inverse of ``inSRGBToneCurveSpace(_:)`` (for completeness).
    public static func inLinearToneCurveSpace(_ image: CIImage) -> CIImage {
        let filter = CIFilter.sRGBToneCurveToLinear()
        filter.inputImage = image
        return filter.outputImage!
    }

    /// Compute the best fit size of one size in another (respecting aspect ratio).
    public static func bestFit(_ size: CGSize, in other: CGSize) -> CGSize {
        let scale = bestFitScale(size, in: other)
        return CGSize(width: round(size.width * scale), height: round(size.height * scale))
    }

    /// Compute the best fit scale of one size in another (respecting aspect ratio).
    public static func bestFitScale(_ size: CGSize, in other: CGSize) -> CGFloat {
        min(other.width / size.width, other.height / size.height)
    }

    static public func aspectRatioForResample(_ image: CIImage, size: CGSize) -> Float {
        let inputAspectRatio = image.extent.width / image.extent.height
        let desiredAspectRatio = size.width / size.height
        return Float(1 / inputAspectRatio * desiredAspectRatio)
    }

    /// Resample the image using Lanczos interpolation.
    static public func resampleLanczos(_ image: CIImage, to size: CGSize) -> CIImage {
        // Create a bicubic scale filter

        let yScale = size.height / image.extent.height
        let xScale = size.width / image.extent.width

        let filter = CIFilter.lanczosScaleTransform()
        filter.inputImage = image
        filter.scale = Float(yScale)
        filter.aspectRatio = Float(xScale / yScale)
        let scaledImage = filter.outputImage!

        // Create a rect with the exact dimensions we want
        let exactRect = CGRect(
            x: 0,
            y: 0,
            width: size.width,
            height: size.height
        )

        // Crop to ensure exact dimensions
        return scaledImage.cropped(to: exactRect)
    }

    /// Resample the image using bicubic interpolation.
    /// - Parameters:
    ///   - image: The image to resample
    ///   - size: The target size
    /// - Returns: The resampled image
    public static func resampleBicubic(_ image: CIImage, to size: CGSize) -> CIImage {
        // Create a bicubic scale filter

        let yScale = size.height / image.extent.height
        let xScale = size.width / image.extent.width

        let filter = CIFilter.bicubicScaleTransform()
        filter.inputImage = image
        filter.scale = Float(yScale)
        filter.aspectRatio = Float(xScale / yScale)
        let scaledImage = filter.outputImage!

        // Create a rect with the exact dimensions we want
        let exactRect = CGRect(
            x: 0,
            y: 0,
            width: size.width,
            height: size.height
        )

        // Crop to ensure exact dimensions
        return scaledImage.cropped(to: exactRect)
    }

    /// Normalize the image using the given mean and standard deviation parameters.
    public static func normalize(
        _ image: CIImage, mean: (CGFloat, CGFloat, CGFloat), std: (CGFloat, CGFloat, CGFloat)
    ) -> CIImage {
        let filter = CIFilter.colorMatrix()
        filter.inputImage = image

        // This should match
        // https://pytorch.org/vision/main/generated/torchvision.transforms.Normalize.html
        //
        // output[channel] = (input[channel] - mean[channel]) / std[channel]
        //
        // The CI filter computes input * factor + bias so we want to do:
        // input * 1 / std - mean / std

        filter.rVector = .init(x: 1 / std.0, y: 0, z: 0, w: 0)
        filter.gVector = .init(x: 0, y: 1 / std.1, z: 0, w: 0)
        filter.bVector = .init(x: 0, y: 0, z: 1 / std.2, w: 0)

        filter.aVector = .init(x: 0, y: 0, z: 0, w: 1)
        filter.biasVector = .init(x: -mean.0 / std.0, y: -mean.1 / std.1, z: -mean.2 / std.2, w: 0)

        return filter.outputImage!
    }

    /// Convert the CIImage into a planar 3 channel MLXArray `[1, C, H, W]`
    /// - Parameters:
    ///   - image: The image to convert
    ///   - colorSpace: Optional color space for rendering
    /// - Returns: The MLXArray representation of the image
    public static func asMLXArray(_ image: CIImage, colorSpace: CGColorSpace? = nil) -> MLXArray {
        planar(bitmap(image, colorSpace: colorSpace))
    }

    /// An image rendered to interleaved RGBA float32, rows top down.
    struct Bitmap: Sendable {
        let data: Data
        let width: Int
        let height: Int
    }

    /// `asMLXArray`'s Core Image half. Safe from several threads at once: a `CIContext` is.
    static func bitmap(
        _ image: CIImage, colorSpace: CGColorSpace? = nil, clearsCaches: Bool = true
    ) -> Bitmap {
        let size = image.extent.size
        let w = Int(size.width.rounded())
        let h = Int(size.height.rounded())

        // probably not strictly necessary, but this is what happens in
        // e.g. image_processing_siglip in transformers (float32)
        let format = CIFormat.RGBAf
        let componentsPerPixel = 4
        let bytesPerPixel = componentsPerPixel * 4
        let bytesPerRow = w * bytesPerPixel

        var data = Data(count: w * h * bytesPerPixel)
        data.withUnsafeMutableBytes { ptr in
            context.render(
                image, toBitmap: ptr.baseAddress!, rowBytes: bytesPerRow, bounds: image.extent,
                format: format, colorSpace: colorSpace)
            if clearsCaches { context.clearCaches() }
        }
        return Bitmap(data: data, width: w, height: h)
    }

    static func clearCaches() { context.clearCaches() }

    /// `asMLXArray`'s MLX half.
    static func planar(_ bitmap: Bitmap) -> MLXArray {
        let (w, h) = (bitmap.width, bitmap.height)
        var array = MLXArray(bitmap.data, [h, w, 4], type: Float32.self)

        // Drop 4th channel
        array = array[0..., 0..., ..<3]

        // Convert to 1, C, H, W
        array = array.reshaped(1, h, w, 3).transposed(0, 3, 1, 2)

        return array
    }

    /// Return `true` if the size is smaller or equal to the size of the `extent`.
    public static func rectSmallerOrEqual(_ extent: CGRect, size: CGSize) -> Bool {
        return extent.width <= size.width && extent.height <= size.height
    }

    /// Given an `extent` and a target `size` produce the `CGRect` that will be a center crop.
    public static func centerCrop(_ extent: CGRect, size: CGSize) -> CGRect {
        let targetWidth = min(extent.width, size.width)
        let targetHeight = min(extent.height, size.height)

        return CGRect(
            x: extent.minX + (extent.width - targetWidth) / 2,
            y: extent.minY + (extent.height - targetHeight) / 2,
            width: targetWidth, height: targetHeight
        )
    }

    /// Given an `image` and a target `size` produce the `CIImage` that will be a center crop.
    public static func centerCrop(_ image: CIImage, size: CGSize) -> CIImage {
        let extent = image.extent
        if rectSmallerOrEqual(extent, size: size) {
            return image
        }

        let crop = centerCrop(extent, size: size)
        return
            image
            .cropped(to: crop)
            .transformed(by: CGAffineTransform(translationX: -crop.minX, y: -crop.minY))
    }

    /// Given a `size` and a target `shortestEdge` compute a new size
    /// that respects the aspect ratio of the original `size` and is
    /// constrained by the `shortestEdge`.
    public static func fitIn(_ size: CGSize, shortestEdge: Int) -> CGSize {
        let floatShortestEdge = CGFloat(shortestEdge)

        let (short, long) =
            size.width <= size.height ? (size.width, size.height) : (size.height, size.width)
        let newShort = floatShortestEdge
        let newLong = floatShortestEdge * long / short

        return size.width <= size.height
            ? CGSize(width: newShort, height: newLong) : CGSize(width: newLong, height: newShort)
    }

    /// Given a `size` and a target `longestEdge` compute a new size
    /// that respects the aspect ratio of the original `size` and is
    /// constrained by the `longestEdge`.
    public static func fitIn(_ size: CGSize, longestEdge: Int) -> CGSize {
        let floatLongestEdge = CGFloat(longestEdge)

        var (newShort, newLong) =
            size.width <= size.height ? (size.width, size.height) : (size.height, size.width)

        if newLong > floatLongestEdge {
            newShort = floatLongestEdge * newShort / newLong
            newLong = floatLongestEdge
        }

        return size.width <= size.height
            ? CGSize(width: newShort, height: newLong) : CGSize(width: newLong, height: newShort)
    }

    /// Enlarge an image by padding to square size.
    /// The original image is centered inside the square.
    public static func padToSquare(_ image: CIImage, backgroundColor: CIColor = .black) -> CIImage {
        let rect = image.extent.integral
        let (w, h) = (rect.width, rect.height)
        let side = max(w, h)

        let background = CIImage(color: backgroundColor).cropped(
            to: CGRect(x: 0, y: 0, width: side, height: side))

        let tx = (side - w) * 0.5 - rect.origin.x
        let ty = (side - h) * 0.5 - rect.origin.y
        let centered = image.transformed(by: CGAffineTransform(translationX: tx, y: ty))

        return centered.composited(over: background)
    }

    /// Apply `UserInput.Processing`, if needed, to the image.
    public static func apply(_ image: CIImage, processing: UserInput.Processing?) -> CIImage {
        var image = image

        if let resize = processing?.resize {
            let scale = bestFitScale(image.extent.size, in: resize)
            image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }

        return image
    }

    private static func loadDuration(_ asset: AVAsset) async throws -> CMTime {
        do {
            return try await asset.load(.duration)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            try Task.checkCancellation()
            throw NSError(
                domain: "MediaProcessing", code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Failed to load the asset's duration"])
        }
    }

    public static func asCIImageSequence(_ asset: AVAsset, samplesPerSecond: Int) async throws
        -> [CIImage]
    {
        try Task.checkCancellation()

        // Use AVAssetImageGenerator to extract frames
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero

        // Calculate the time values we want to sample
        let duration = try await loadDuration(asset)
        try Task.checkCancellation()

        let durationInSeconds = duration.seconds
        let samplesPerSecond = Double(samplesPerSecond)
        let totalFramesToSample = durationInSeconds * samplesPerSecond
        let durationTimeValue = duration.value
        let sampledTimeValues = MLXArray.linspace(
            0, durationTimeValue, count: Int(totalFramesToSample)
        ).asArray(Int64.self)

        // Construct a CMTime using the sampled CMTimeValue's and the asset's timescale
        let timescale = duration.timescale
        let sampledTimes = sampledTimeValues.map { CMTime(value: $0, timescale: timescale) }

        // Collect the frames
        var ciImages: [CIImage] = []
        for await result in generator.images(for: sampledTimes) {
            try Task.checkCancellation()
            switch result {
            case .success(requestedTime: _, let image, actualTime: _):
                let ciImage = CIImage(
                    cgImage: image, options: [.colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!])
                ciImages.append(ciImage)
            case .failure(requestedTime: _, _):
                break
            }
        }
        try Task.checkCancellation()

        return ciImages
    }

    /// Loads duration, per-track decoded dimensions and whether every track is
    /// self-contained, retaining an in-memory asset's resource-loader owner for
    /// the complete metadata probe.
    public static func metadata(for video: MemoryBackedVideoAsset) async throws -> VideoMetadata {
        try Task.checkCancellation()
        return try await video.withAsset { asset in
            try Task.checkCancellation()
            let duration = try await asset.load(.duration)
            try Task.checkCancellation()
            let assetTracks = try await asset.loadTracks(withMediaType: .video)
            try Task.checkCancellation()

            var tracks: [VideoMetadata.Track] = []
            tracks.reserveCapacity(assetTracks.count)
            for track in assetTracks {
                try Task.checkCancellation()
                let formatDescriptions = try await track.load(.formatDescriptions)
                try Task.checkCancellation()
                let naturalSize = try? await track.load(.naturalSize)
                try Task.checkCancellation()
                let decodedFrameDimensions = formatDescriptions.map {
                    let dimensions = CMVideoFormatDescriptionGetDimensions($0)
                    return CGSize(
                        width: CGFloat(dimensions.width), height: CGFloat(dimensions.height))
                }
                tracks.append(
                    .init(
                        decodedFrameDimensions: decodedFrameDimensions,
                        naturalSize: naturalSize))
            }

            var isSelfContained = true
            for track in try await asset.load(.tracks) {
                try Task.checkCancellation()
                isSelfContained = try await track.load(.isSelfContained)
                guard isSelfContained else { break }
            }

            return VideoMetadata(
                duration: duration, tracks: tracks, isSelfContained: isSelfContained)
        }
    }

    private static func validateAsset(_ asset: AVAsset) async throws {
        try Task.checkCancellation()
        let tracks = try await asset.loadTracks(withMediaType: .video)
        try Task.checkCancellation()

        guard !tracks.isEmpty,
            let videoTrack = tracks.first
        else { throw VLMError.noVideoTrackFound }

        let isDecodable = try await videoTrack.load(.isDecodable)
        try Task.checkCancellation()

        if !isDecodable {
            throw VLMError.videoNotDecodable
        }
    }

    private static func convertToArraysCheckingCancellation(_ images: [CIImage]) throws
        -> [MLXArray]
    {
        var arrays: [MLXArray] = []
        arrays.reserveCapacity(images.count)
        for image in images {
            try Task.checkCancellation()
            arrays.append(image.asMLXArray())
            try Task.checkCancellation()
        }
        return arrays
    }

    static internal func sampleTimes(
        duration: CMTime,
        processing: UserInput.VideoProcessing,
        targetFPS: ((CMTime) -> Double)?,
        maxFrames: Int,
        totalAvailableFrames: Int? = nil
    ) -> [CMTime] {
        let timescale = duration.timescale
        let requestedCount: Int

        if let targetFrames = processing.targetFrames {
            requestedCount = targetFrames
        } else {
            let fps: Double
            if let targetFPS = processing.targetFramesPerSecond {
                fps = targetFPS
            } else if let targetFPSClosure = targetFPS {
                fps = targetFPSClosure(duration)
            } else {
                fps = 1.0
            }
            requestedCount = Int(round(duration.seconds * fps))
        }

        var count = max(min(requestedCount, maxFrames), 1)
        if let totalAvailableFrames {
            count = min(count, totalAvailableFrames)
        }

        if count <= 1 {
            return [CMTime(value: 0, timescale: timescale)]
        }

        let step = Double(duration.value) / Double(count - 1)
        return (0 ..< count).map { i in
            let tick = Int64(round(Double(i) * step))
            return CMTime(value: tick, timescale: timescale)
        }
    }

    /// Extract and process a sequence of video frames according to video processing configuration.
    ///
    /// - Parameters:
    ///   - video: The video to extract frames from (`AVAsset`, memory-backed asset, `URL`, or decoded `VideoFrame`s).
    ///   - processing: Video processing configuration (such as `targetFrames` or `targetFramesPerSecond`).
    ///   - targetFPS: Optional closure computing target FPS given duration; used when `processing` has neither `targetFrames` nor `targetFramesPerSecond`.
    ///   - maxFrames: Maximum frame count budget.
    ///   - frameProcessing: Transformation applied to each individual video frame.
    /// - Returns: `ProcessedFrames` containing extracted MLXArray frames, timestamps, and total duration.
    public static func asProcessedSequence(
        _ video: UserInput.Video,
        processing: UserInput.VideoProcessing = .init(),
        targetFPS: ((CMTime) -> Double)? = nil,
        maxFrames: Int = Int.max,
        frameProcessing: (VideoFrame) throws -> VideoFrame = { $0 }
    ) async throws -> ProcessedFrames {
        try Task.checkCancellation()

        switch video.source {
        case .avAsset(let asset):
            try await Self.validateAsset(asset)
            return try await _asProcessedSequence(
                asset,
                processing: processing,
                targetFPS: targetFPS,
                maxFrames: maxFrames,
                frameProcessing: frameProcessing
            )

        case .memoryBacked(let owner):
            return try await owner.withAsset { asset in
                try Task.checkCancellation()
                try await Self.validateAsset(asset)
                try Task.checkCancellation()
                return try await _asProcessedSequence(
                    asset,
                    processing: processing,
                    targetFPS: targetFPS,
                    maxFrames: maxFrames,
                    frameProcessing: frameProcessing
                )
            }

        case .url(let url):
            let asset = AVAsset(url: url)
            try await Self.validateAsset(asset)
            return try await _asProcessedSequence(
                asset,
                processing: processing,
                targetFPS: targetFPS,
                maxFrames: maxFrames,
                frameProcessing: frameProcessing
            )

        case .frames(let videoFrames):
            return try await _asProcessedSequence(
                videoFrames,
                processing: processing,
                targetFPS: targetFPS,
                maxFrames: maxFrames,
                frameProcessing: frameProcessing
            )
        }
    }

    /// Extract and process a sequence of video frames according to `UserInput.Processing` options.
    public static func asProcessedSequence(
        _ video: UserInput.Video,
        userProcessing: UserInput.Processing,
        targetFPS: ((CMTime) -> Double)? = nil,
        maxFrames: Int = Int.max,
        frameProcessing: (VideoFrame) throws -> VideoFrame = { $0 }
    ) async throws -> ProcessedFrames {
        try await asProcessedSequence(
            video,
            processing: userProcessing.video,
            targetFPS: targetFPS,
            maxFrames: maxFrames,
            frameProcessing: frameProcessing
        )
    }

    /// Extract and process a sequence of video frames using a dynamic target FPS function.
    public static func asProcessedSequence(
        _ video: UserInput.Video,
        targetFPS: (CMTime) -> Double,
        maxFrames: Int = Int.max,
        frameProcessing: (VideoFrame) throws -> VideoFrame = { $0 }
    ) async throws -> ProcessedFrames {
        try await withoutActuallyEscaping(targetFPS) { targetFPS in
            try await asProcessedSequence(
                video,
                processing: .init(),
                targetFPS: targetFPS,
                maxFrames: maxFrames,
                frameProcessing: frameProcessing
            )
        }
    }

    /// Extract and process a sequence of video frames at a constant sample rate.
    public static func asProcessedSequence(
        _ video: UserInput.Video,
        samplesPerSecond: Int,
        frameProcessing: (VideoFrame) throws -> VideoFrame = { $0 }
    ) async throws -> ProcessedFrames {
        try await asProcessedSequence(
            video,
            processing: .init(targetFramesPerSecond: Double(samplesPerSecond)),
            targetFPS: nil,
            maxFrames: Int.max,
            frameProcessing: frameProcessing
        )
    }

    @available(
        *, deprecated, message: "Use MediaProcessing.asProcessedSequence() with the Video directly"
    )
    public static func asProcessedSequence(
        _ asset: AVAsset, maxFrames: Int, targetFPS: (CMTime) -> Double,
        frameProcessing: (VideoFrame) throws -> VideoFrame = { $0 }
    ) async throws -> ProcessedFrames {
        try await withoutActuallyEscaping(targetFPS) { targetFPS in
            try await Self._asProcessedSequence(
                asset,
                processing: .init(),
                targetFPS: targetFPS,
                maxFrames: maxFrames,
                frameProcessing: frameProcessing
            )
        }
    }

    @available(
        *, deprecated, message: "Use MediaProcessing.asProcessedSequence() with the Video directly"
    )
    public static func asProcessedSequence(
        _ asset: AVAsset, samplesPerSecond: Int,
        frameProcessing: (VideoFrame) throws -> VideoFrame = { $0 }
    ) async throws -> ProcessedFrames {
        return try await _asProcessedSequence(
            asset,
            processing: .init(targetFramesPerSecond: Double(samplesPerSecond)),
            targetFPS: nil,
            maxFrames: Int.max,
            frameProcessing: frameProcessing
        )
    }

    static private func _asProcessedSequence(
        _ asset: AVAsset,
        processing: UserInput.VideoProcessing,
        targetFPS: ((CMTime) -> Double)?,
        maxFrames: Int,
        frameProcessing: (VideoFrame) throws -> VideoFrame = { $0 }
    ) async throws -> ProcessedFrames {
        try Task.checkCancellation()
        // Use AVAssetImageGenerator to extract frames
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero

        let duration = try await loadDuration(asset)
        try Task.checkCancellation()

        let sampledTimes = sampleTimes(
            duration: duration,
            processing: processing,
            targetFPS: targetFPS,
            maxFrames: maxFrames
        )

        // Collect the frames
        var ciImages: [CIImage] = []
        var timestamps: [CMTime] = []
        var decoderFault: (failure: VideoReaderFailure, time: CMTime)?

        for await result in generator.images(for: sampledTimes) {
            try Task.checkCancellation()
            switch result {
            case .success(requestedTime: _, let image, actualTime: let actual):
                let ciImage = CIImage(
                    cgImage: image, options: [.colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!])
                let frame = try frameProcessing(.init(image: .ciImage(ciImage), timeStamp: actual))
                try Task.checkCancellation()
                ciImages.append(try frame.image.asCIImage())
                timestamps.append(frame.timeStamp)
            case .failure(requestedTime: let requested, let error):
                // The first one: the last time is the clip's end, where a reader
                // has no frame to read.
                if decoderFault == nil, let failure = VideoReaderFailure(explaining: error),
                    failure.isTransient
                {
                    decoderFault = (failure, requested)
                }
            }
        }
        try Task.checkCancellation()
        // No frame, and the generator blames this machine's decoder. That is not
        // an empty clip; a reader tells a damaged clip from a busy decoder.
        if ciImages.isEmpty, let decoderFault,
            let track = try await asset.loadTracks(withMediaType: .video).first
        {
            let rate = Double(try await track.load(.nominalFrameRate))
            throw try VideoReaderFailure.readingFrame(
                of: asset, track: track, at: decoderFault.time, fps: rate) ?? decoderFault.failure
        }

        let framesAsArrays = try convertToArraysCheckingCancellation(ciImages)
        return ProcessedFrames(
            frames: framesAsArrays,
            timestamps: timestamps,
            totalDuration: duration
        )
    }

    static private func _asProcessedSequence(
        _ videoFrames: [VideoFrame],
        processing: UserInput.VideoProcessing,
        targetFPS: ((CMTime) -> Double)?,
        maxFrames: Int,
        frameProcessing: (VideoFrame) throws -> VideoFrame = { $0 }
    ) async throws -> ProcessedFrames {

        try Task.checkCancellation()
        guard !videoFrames.isEmpty else {
            throw VLMError.processing("Video frame input must contain at least one frame.")
        }

        let startTime = videoFrames.first?.timeStamp ?? .zero
        let endTime = videoFrames.last?.timeStamp ?? .zero
        let timeRangeOfVideoFrames = CMTimeRange(start: startTime, end: endTime)

        let duration = timeRangeOfVideoFrames.duration

        let sampledTimes = sampleTimes(
            duration: duration,
            processing: processing,
            targetFPS: targetFPS,
            maxFrames: maxFrames,
            totalAvailableFrames: videoFrames.count
        )
        try Task.checkCancellation()

        // Collect the frames
        var ciImages: [CIImage] = []
        var timestamps: [CMTime] = []

        // See https://github.com/ml-explore/mlx-swift-lm/pull/64#discussion_r2713532157
        // for rationalle for the follwing timing code

        var frameIndex = videoFrames.startIndex
        for sampledTime in sampledTimes {
            try Task.checkCancellation()
            // The sample times count from the first frame, not from time 0.
            let targetTime = CMTimeAdd(startTime, sampledTime)

            // find the last frame <= the targetTime
            var targetIndex: Int?
            while frameIndex < videoFrames.endIndex {
                if videoFrames[frameIndex].timeStamp > targetTime {
                    break
                } else {
                    targetIndex = frameIndex
                    frameIndex += 1
                }
            }

            if let targetIndex {
                let videoFrame = videoFrames[targetIndex]
                let frame = try frameProcessing(
                    .init(image: videoFrame.image, timeStamp: videoFrame.timeStamp))
                try Task.checkCancellation()
                ciImages.append(try frame.image.asCIImage())
                timestamps.append(frame.timeStamp)
            }
        }

        let framesAsArrays = try convertToArraysCheckingCancellation(ciImages)
        return ProcessedFrames(
            frames: framesAsArrays,
            timestamps: timestamps,
            totalDuration: duration
        )
    }
}

// MARK: - Convenience

extension CIImage {
    public enum ResamplingMethod {
        case bicubic
        case lanczos
    }

    public func resampled(to size: CGSize, method: ResamplingMethod = .bicubic) -> CIImage {
        switch method {
        case .bicubic:
            return MediaProcessing.resampleBicubic(self, to: size)
        case .lanczos:
            return MediaProcessing.resampleLanczos(self, to: size)
        }
    }

    public func toSRGB() -> CIImage {
        return MediaProcessing.inSRGBToneCurveSpace(self)
    }

    public func toLinear() -> CIImage {
        return MediaProcessing.inLinearToneCurveSpace(self)
    }

    public func normalized(mean: (CGFloat, CGFloat, CGFloat), std: (CGFloat, CGFloat, CGFloat))
        -> CIImage
    {
        return MediaProcessing.normalize(self, mean: mean, std: std)
    }

    public func paddingToSquare(backgroundColor color: CIColor = .black) -> CIImage {
        MediaProcessing.padToSquare(self, backgroundColor: color)
    }

    public func asMLXArray(colorSpace: CGColorSpace? = nil) -> MLXArray {
        return MediaProcessing.asMLXArray(self, colorSpace: colorSpace)
    }
}
