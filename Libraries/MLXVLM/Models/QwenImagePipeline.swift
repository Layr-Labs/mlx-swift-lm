// Copyright © 2026 Eigen Labs.

import CoreImage
import Foundation
import MLX
import MLXLMCommon

/// `DARKBLOOM_QWEN4_IMAGE_PIPELINE=1` (off by default): a Qwen4 request's still images are
/// decoded and resized side by side, and the vision tower starts on the first one as soon as
/// its pixels are ready. The same Core Image calls and the same tower graph for each image, so
/// the same pixels and features; only what waits for what changes. Read once.
public enum QwenImagePipeline {
    public static let environmentKey = "DARKBLOOM_QWEN4_IMAGE_PIPELINE"
    static let enabledInProcess =
        ProcessInfo.processInfo.environment[environmentKey] == "1"
    /// Tests only (nil: the process's setting).
    @TaskLocal public static var override: Bool?
    public static var enabled: Bool { override ?? enabledInProcess }

    /// Images decoded and resized at the same time.
    static let width = 8
    private static let queue: OperationQueue = {
        let queue = OperationQueue()
        queue.name = "darkbloom.qwen4.images"
        queue.maxConcurrentOperationCount = width
        queue.qualityOfService = .userInitiated
        return queue
    }()

    /// Starts every image, the first ones first, and returns at once. Core Image's caches are
    /// cleared once, behind the last one (`MediaProcessing.asMLXArray` clears them after each).
    static func start(_ images: [(image: CIImage, grid: THW)], patch: Qwen3VLProcessorConfiguration)
        -> [QwenPendingImage]
    {
        let pending = images.map { QwenPendingImage(grid: $0.grid, patch: patch) }
        let left = Countdown(images.count)
        for (image, slot) in zip(images, pending) {
            let picture = Picture(image: image.image)
            queue.addOperation {
                slot.fill(MediaProcessing.bitmap(picture.image, clearsCaches: false))
                if left.reachesZero() { MediaProcessing.clearCaches() }
            }
        }
        return pending
    }

    /// `CIImage` is immutable.
    private struct Picture: @unchecked Sendable { let image: CIImage }

    private final class Countdown: @unchecked Sendable {
        private let lock = NSLock()
        private var count: Int
        init(_ count: Int) { self.count = count }
        func reachesZero() -> Bool {
            lock.withLock {
                count -= 1
                return count == 0
            }
        }
    }
}

/// One still image whose pixels are on their way.
public final class QwenPendingImage: @unchecked Sendable {
    public let grid: THW
    private let patch: Qwen3VLProcessorConfiguration
    private let ready = NSCondition()
    private var bitmap: MediaProcessing.Bitmap?

    init(grid: THW, patch: Qwen3VLProcessorConfiguration) {
        self.grid = grid
        self.patch = patch
    }

    func fill(_ bitmap: MediaProcessing.Bitmap) {
        ready.lock()
        self.bitmap = bitmap
        ready.broadcast()
        ready.unlock()
    }

    /// The image's patch rows, as `Qwen3VLProcessor.preprocess` returns them. Waits for the
    /// pixels and lets go of them, so call it once.
    public func patchRows() throws -> MLXArray {
        ready.lock()
        while bitmap == nil { ready.wait() }
        let pixels = bitmap!
        bitmap = nil
        ready.unlock()
        let (rows, made) = try QwenVL.patchify(
            images: [MediaProcessing.planar(pixels)], mergeSize: patch.mergeSize,
            patchSize: patch.patchSize, temporalPatchSize: patch.temporalPatchSize)
        guard made.t == grid.t, made.h == grid.h, made.w == grid.w else {
            throw VLMError.imageProcessingFailure("Qwen image grid does not match its pixels")
        }
        return rows
    }
}

/// A request's text with every image's placeholders in it, and its images on their way.
public struct QwenImagePieces {
    /// `image.frames` holds the grids; its `pixels` are empty (`images` has them).
    public let input: LMInput
    public let images: [QwenPendingImage]
}
