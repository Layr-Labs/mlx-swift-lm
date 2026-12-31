// Copyright © 2026 Eigen Labs.
// Qwen4's image settings follow its checkpoint and Transformers v5.8.0,
// not the older Darkbloom Qwen3VL serving-resolution policy.

import Foundation
import MLXLMCommon

public struct Qwen4ExpProcessorConfiguration: Codable, Sendable {
    typealias Size = QwenCheckpointImageConfiguration.Size
    private let image: QwenCheckpointImageConfiguration
    var base: Qwen3VLProcessorConfiguration { image.base }
    var minPixels: Int { image.minPixels }
    var maxPixels: Int { image.maxPixels }
    let video: Qwen4ExpVideoConfiguration?

    enum CodingKeys: String, CodingKey {
        case video = "video_processor"
    }

    public init(from decoder: Decoder) throws {
        image = try QwenCheckpointImageConfiguration(from: decoder)
        let container = try decoder.container(keyedBy: CodingKeys.self)
        video = try container.decodeIfPresent(Qwen4ExpVideoConfiguration.self, forKey: .video)
        if let video {
            guard video.patchSize == base.patchSize, video.mergeSize == base.mergeSize,
                video.temporalPatchSize == base.temporalPatchSize
            else {
                throw DecodingError.dataCorrupted(
                    .init(
                        codingPath: decoder.codingPath,
                        debugDescription: "Qwen4 image and video patch geometry disagree"))
            }
        }
    }

    public func encode(to encoder: Encoder) throws {
        try image.encode(to: encoder)
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(video, forKey: .video)
    }
}

public struct Qwen4ExpProcessor: UserInputProcessor {
    private let imageProcessor: Qwen3VLProcessor
    private let videoConfig: Qwen4ExpVideoConfiguration?
    private let tokenizer: any Tokenizer

    public init(_ config: Qwen4ExpProcessorConfiguration, tokenizer: any Tokenizer) {
        imageProcessor = Qwen3VLProcessor(
            config.base, tokenizer: tokenizer,
            checkpointImageBounds: (config.minPixels, config.maxPixels))
        videoConfig = config.video
        self.tokenizer = tokenizer
    }

    /// Whether the checkpoint has video settings. Without them `prepare` refuses
    /// every video.
    public var takesVideo: Bool { videoConfig != nil }

    /// The language-model tokens one still image of `height` x `width` px
    /// renders between its vision delimiters, with the checkpoint's bounds or
    /// `processing.minPixels` / `maxPixels`: what a caller's memory estimate
    /// should charge for it instead of a flat allotment.
    public func imageVisualTokens(
        height: Int, width: Int, processing: UserInput.Processing? = nil
    ) throws -> Int {
        try imageProcessor.imageVisualTokens(height: height, width: width, processing: processing)
    }

    /// `prepare(input:)` for a request with still images and no video, its pixels still on their
    /// way (`QwenImagePipeline`); nil for any other request.
    public func prepareInPieces(input: UserInput) throws -> QwenImagePieces? {
        guard input.videos.isEmpty, !input.images.isEmpty else { return nil }
        return try imageProcessor.prepareInPieces(input: input)
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        guard !input.videos.isEmpty else { return try await imageProcessor.prepare(input: input) }
        guard let videoConfig else {
            throw VLMError.processing("Qwen4 video processor metadata is unavailable")
        }
        // Retain the original rendered video placeholders while processing
        // only images in the common path; videos use their own reference path.
        var imagesOnly = input
        imagesOnly.videos = []
        let imageInput = try await imageProcessor.prepare(input: imagesOnly)
        let caps = try Self.videoCaps(videoConfig, processing: input.processing)
        return try await Qwen4ExpVideoPreparation.prepare(
            input: input, imageInput: imageInput,
            tokenizer: tokenizer, config: caps.config,
            minPixels: caps.minPixels, maxPixels: caps.maxPixels)
    }

    /// The video sampling and clip pixel bounds for one request: the
    /// checkpoint's `video_preprocessor_config.json` under the request's
    /// `processing.video` caps, as `Qwen3VLProcessor` reads them.
    /// - `maxFrames` lowers the checkpoint's `max_frames`;
    /// - a `targetFrames` sampling takes exactly that many frames (at most the clip's), a
    ///   `framesPerSecond` sampling replaces the checkpoint's `fps`;
    /// - `maxPixels` bounds each clip's frames x height x width.
    ///
    /// Without video caps the bounds are what they were before the caps were read:
    /// `processing.minPixels` / `maxPixels`, else the checkpoint's video `size`.
    static func videoCaps(
        _ checkpoint: Qwen4ExpVideoConfiguration, processing: UserInput.Processing
    ) throws -> (config: Qwen4ExpVideoConfiguration, minPixels: Int, maxPixels: Int) {
        let video = processing.video
        let minPixels = processing.minPixels ?? checkpoint.size.shortestEdge
        let maxPixels = processing.maxPixels ?? checkpoint.size.longestEdge
        guard video.maxFrames != nil || video.sampling != nil || video.maxPixels != nil else {
            return (checkpoint, minPixels, maxPixels)
        }
        var maxFrames = min(video.maxFrames ?? checkpoint.maxFrames, checkpoint.maxFrames)
        var minFrames = checkpoint.minFrames
        if let target = video.targetFrames {
            maxFrames = min(maxFrames, target)
            minFrames = maxFrames
        }
        let fps = video.targetFramesPerSecond ?? checkpoint.fps
        let clipPixels = video.maxPixels.map { min($0, maxPixels) } ?? maxPixels
        guard maxFrames > 0, clipPixels > 0, fps.isFinite, fps > 0 else {
            throw VLMError.processing("Qwen video sampling caps must be positive")
        }
        let config = Qwen4ExpVideoConfiguration(
            size: checkpoint.size, patchSize: checkpoint.patchSize,
            mergeSize: checkpoint.mergeSize, temporalPatchSize: checkpoint.temporalPatchSize,
            imageMean: checkpoint.imageMean, imageStd: checkpoint.imageStd,
            fps: fps, minFrames: min(minFrames, maxFrames), maxFrames: maxFrames)
        return (config, min(minPixels, clipPixels), clipPixels)
    }
}
