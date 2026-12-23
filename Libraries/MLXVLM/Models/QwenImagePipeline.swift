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
    /// A picture with more pixels than this in its file is decoded with nothing beside it, as
    /// without the pipeline, so at most `width` pictures of this size are ever unpacked at once.
    static let aloneAbovePixels = 16_000_000
    static let queue: OperationQueue = {
        let queue = OperationQueue()
        queue.name = "darkbloom.qwen4.images"
        queue.maxConcurrentOperationCount = width
        queue.qualityOfService = .userInitiated
        return queue
    }()

    /// What the pipeline has done in this process.
    public struct Counts: Equatable, Sendable {
        public var requests = 0
        public var rendered = 0
        /// Images whose request was refused, failed or cancelled before their turn.
        public var skipped = 0
        /// Images decoded with nothing beside them (`aloneAbovePixels`).
        public var alone = 0
    }
    private static let counter = Counter()
    public static var counts: Counts { counter.read() }

    /// Starts every image, the first ones first, and returns at once. Core Image's caches are
    /// cleared once, behind the last one (`MediaProcessing.asMLXArray` clears them after each).
    /// The caller's images keep their places in the queue: an image nobody holds any more when
    /// its turn comes is skipped.
    static func start(
        _ images: [(image: CIImage, grid: THW, sourcePixels: Int)],
        patch: Qwen3VLProcessorConfiguration
    ) -> [QwenPendingImage] {
        let pending = images.map { QwenPendingImage(grid: $0.grid, patch: patch) }
        let left = Countdown(images.count)
        counter.add { $0.requests += 1 }
        for (image, slot) in zip(images, pending) {
            let picture = Picture(image: image.image)
            let alone = image.sourcePixels > aloneAbovePixels
            let work: @Sendable () -> Void = { [weak slot] in
                autoreleasepool {
                    if let slot {
                        slot.fill(MediaProcessing.bitmap(picture.image, clearsCaches: false))
                        counter.add {
                            $0.rendered += 1
                            if alone { $0.alone += 1 }
                        }
                    } else {
                        counter.add { $0.skipped += 1 }
                    }
                }
                if left.reachesZero() { MediaProcessing.clearCaches() }
            }
            if alone {
                queue.addBarrierBlock(work)
            } else {
                queue.addOperation(work)
            }
        }
        return pending
    }

    private final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        private var counts = Counts()
        func add(_ change: (inout Counts) -> Void) { lock.withLock { change(&counts) } }
        func read() -> Counts { lock.withLock { counts } }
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
