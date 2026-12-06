import Foundation
import MLXLMCommon
import Testing

@testable import MLXVLM

extension UnitTests {

    /// `Qwen4ExpProcessor.videoCaps`: a request's `processing.video` caps over
    /// the checkpoint's video sampling.
    @Suite
    struct Qwen4ExpVideoCapsUnitTests {

        /// The served Qwen4-35B-A3B checkpoint's `video_preprocessor_config.json`.
        private static func checkpoint() throws -> Qwen4ExpVideoConfiguration {
            let object: [String: Any] = [
                "size": ["shortest_edge": 4096, "longest_edge": 25_165_824],
                "patch_size": 16, "merge_size": 2, "temporal_patch_size": 2,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "video_processor_type": "Qwen3VLVideoProcessor",
            ]
            return try JSONDecoder().decode(
                Qwen4ExpVideoConfiguration.self,
                from: JSONSerialization.data(withJSONObject: object))
        }

        private static func summary(_ c: Qwen4ExpVideoConfiguration) -> [Double] {
            [
                c.fps, Double(c.minFrames), Double(c.maxFrames), Double(c.size.shortestEdge),
                Double(c.size.longestEdge),
            ]
        }

        @Test
        func noCapsKeepTheCheckpointAndTheFlatBounds() throws {
            let base = try Self.checkpoint()
            let plain = try Qwen4ExpProcessor.videoCaps(base, processing: .init())
            #expect(Self.summary(plain.config) == Self.summary(base))
            #expect(plain.minPixels == 4096 && plain.maxPixels == 25_165_824)
            // The flat image overrides still bound clips when no video cap is set,
            // as before the caps were read.
            let flat = try Qwen4ExpProcessor.videoCaps(
                base, processing: .init(minPixels: 1024, maxPixels: 1_000_000))
            #expect(Self.summary(flat.config) == Self.summary(base))
            #expect(flat.minPixels == 1024 && flat.maxPixels == 1_000_000)
        }

        @Test
        func servingBudgetCapsFramesAndClipPixels() throws {
            // The provider's Qwen 3.5-family budget: 32 frames, 4,096 visual tokens
            // (32 x 32 px of a temporal pair each).
            let caps = try Qwen4ExpProcessor.videoCaps(
                Self.checkpoint(),
                processing: .init(video: .init(maxFrames: 32, maxPixels: 4096 * 32 * 32 * 2)))
            #expect(caps.config.maxFrames == 32 && caps.config.minFrames == 4)
            #expect(caps.config.fps == 2)
            #expect(caps.maxPixels == 8_388_608 && caps.minPixels == 4096)
        }

        @Test
        func capsNeverRaiseTheCheckpointBounds() throws {
            let caps = try Qwen4ExpProcessor.videoCaps(
                Self.checkpoint(),
                processing: .init(video: .init(maxFrames: 5000, maxPixels: 99_999_999_999)))
            #expect(caps.config.maxFrames == 768)
            #expect(caps.maxPixels == 25_165_824)
        }

        @Test
        func samplingTargets() throws {
            let base = try Self.checkpoint()
            let count = try Qwen4ExpProcessor.videoCaps(
                base, processing: .init(video: .init(targetFrames: 6)))
            #expect(count.config.minFrames == 6 && count.config.maxFrames == 6)
            let rate = try Qwen4ExpProcessor.videoCaps(
                base, processing: .init(video: .init(targetFramesPerSecond: 0.5)))
            #expect(rate.config.fps == 0.5 && rate.config.maxFrames == 768)
            #expect(throws: (any Error).self) {
                try Qwen4ExpProcessor.videoCaps(base, processing: .init(video: .init(maxFrames: 0)))
            }
        }
    }
}
