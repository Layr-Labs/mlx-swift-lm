import CoreImage
import Foundation
import ImageIO
import MLX
import MLXLMCommon
import XCTest

@testable import MLXVLM

final class Qwen4ExpProcessorTests: XCTestCase {
    private var data: Data {
        Data(
            #"""
            {"size":{"shortest_edge":65536,"longest_edge":16777216},
             "patch_size":16,"temporal_patch_size":2,"merge_size":2,
             "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
             "processor_class":"Qwen3VLProcessor","image_processor_type":"Qwen2VLImageProcessorFast"}
            """#.utf8)
    }

    func testCheckpointSizesAndFlatOverridePrecedence() throws {
        let config = try JSONDecoder().decode(Qwen4ExpProcessorConfiguration.self, from: data)
        XCTAssertEqual(config.minPixels, 65536)
        XCTAssertEqual(config.maxPixels, 16_777_216)
        var raw = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        raw["max_pixels"] = 4_194_304
        let overridden = try JSONDecoder().decode(
            Qwen4ExpProcessorConfiguration.self,
            from: JSONSerialization.data(withJSONObject: raw))
        XCTAssertEqual(overridden.maxPixels, 4_194_304)
        let restored = try JSONDecoder().decode(
            Qwen4ExpProcessorConfiguration.self,
            from: JSONEncoder().encode(overridden))
        XCTAssertEqual(restored.minPixels, overridden.minPixels)
        XCTAssertEqual(restored.maxPixels, overridden.maxPixels)
        raw.removeValue(forKey: "size")
        raw.removeValue(forKey: "max_pixels")
        let defaults = try JSONDecoder().decode(
            Qwen4ExpProcessorConfiguration.self,
            from: JSONSerialization.data(withJSONObject: raw))
        XCTAssertEqual(defaults.minPixels, 56 * 56)
        XCTAssertEqual(defaults.maxPixels, 28 * 28 * 1280)
    }

    func testNativeRegistryAndImageGridDoNotInherit1280TokenCap() async throws {
        XCTAssertEqual(
            VLMModelFactory.processorType(
                modelType: "qwen4_exp", declaredClass: "Qwen3VLProcessor"),
            "Qwen4ExpProcessor")
        XCTAssertEqual(
            VLMModelFactory.processorType(modelType: "qwen3_5", declaredClass: "Qwen3VLProcessor"),
            "Qwen3VLProcessor")
        XCTAssertEqual(
            VLMModelFactory.processorType(modelType: "mistral3", declaredClass: "PixtralProcessor"),
            "Mistral3Processor")
        let processor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: data, processorType: "Qwen4ExpProcessor", tokenizer: ImageTokenFixture())
        XCTAssertTrue(processor is Qwen4ExpProcessor)
        let image = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 2240, height: 1120))
        let input = UserInput(prompt: "Read the image", images: [.ciImage(image)])
        let native = try await processor.prepare(input: input)
        let grid = try XCTUnwrap(native.image?.frames?.first)
        XCTAssertEqual(grid.h, 70)
        XCTAssertEqual(grid.w, 140)
        XCTAssertEqual(grid.product / 4, 2450)
        XCTAssertEqual(native.text.tokens.size, 2452)

        let legacyConfig = try JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: data)
        let legacy = try await Qwen3VLProcessor(legacyConfig, tokenizer: ImageTokenFixture())
            .prepare(input: input)
        XCTAssertLessThanOrEqual(
            try XCTUnwrap(legacy.image?.frames?.first).product / 4, 1280,
            "Older model serving policy must not change")
        var explicit = input
        explicit.processing.maxPixels = 1280 * 32 * 32
        let limited = try await processor.prepare(input: explicit)
        XCTAssertLessThanOrEqual(
            try XCTUnwrap(limited.image?.frames?.first).product / 4, 1280,
            "Explicit caller processing choices remain supported")
    }

    func testImageVisualTokensMatchThePreparedGrid() async throws {
        let config = try JSONDecoder().decode(Qwen4ExpProcessorConfiguration.self, from: data)
        let processor = Qwen4ExpProcessor(config, tokenizer: ImageTokenFixture())
        for (width, height) in [(2240, 1120), (1280, 720), (3000, 2000), (16, 16), (2000, 40)] {
            let tokens = try processor.imageVisualTokens(height: height, width: width)
            let image = CIImage(color: .red).cropped(
                to: CGRect(x: 0, y: 0, width: width, height: height))
            let prepared = try await processor.prepare(
                input: UserInput(prompt: "x", images: [.ciImage(image)]))
            XCTAssertEqual(
                tokens, try XCTUnwrap(prepared.image?.frames?.first).product / 4,
                "\(width)x\(height)")
        }
        XCTAssertEqual(try processor.imageVisualTokens(height: 720, width: 1280), 880)
        XCTAssertEqual(try processor.imageVisualTokens(height: 2000, width: 3000), 5828)
        XCTAssertEqual(
            try processor.imageVisualTokens(height: 8000, width: 8000), 16384,
            "the checkpoint ceiling")
        XCTAssertEqual(
            try processor.imageVisualTokens(height: 16, width: 16), 64, "the checkpoint floor")
        var limited = UserInput.Processing()
        limited.maxPixels = 1024 * 32 * 32
        XCTAssertLessThanOrEqual(
            try processor.imageVisualTokens(height: 2000, width: 3000, processing: limited), 1024)
    }

    // MARK: QwenImagePipeline

    /// A JPEG with detail in it, so a wrong pixel shows; a different one for each `seed`.
    private func photo(width: Int, height: Int, seed: Int) throws -> CIImage {
        let context = try XCTUnwrap(
            CGContext(
                data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                space: try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB)),
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        for step in 0 ..< 60 {
            let value = step * 31 + seed * 17
            context.setFillColor(
                red: CGFloat(value % 11) / 10, green: CGFloat(value % 7) / 6,
                blue: CGFloat(value % 5) / 4, alpha: 1)
            context.fill(
                CGRect(
                    x: value * 53 % width, y: value * 37 % height, width: width / 9 + 1,
                    height: height / 8 + 1))
        }
        let data = NSMutableData()
        let file = try XCTUnwrap(
            CGImageDestinationCreateWithData(data, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(file, try XCTUnwrap(context.makeImage()), nil)
        XCTAssertTrue(CGImageDestinationFinalize(file))
        return try XCTUnwrap(CIImage(data: data as Data))
    }

    private func photos(_ count: Int, seed: Int = 0) throws -> UserInput {
        let sizes = [(640, 480), (900, 1200), (333, 512), (1600, 1200), (256, 256)]
        return UserInput(
            prompt: "x",
            images: try (0 ..< count).map {
                let (width, height) = sizes[$0 % sizes.count]
                return .ciImage(try photo(width: width, height: height, seed: seed + $0))
            })
    }

    private func pipelineProcessor() throws -> Qwen4ExpProcessor {
        Qwen4ExpProcessor(
            try JSONDecoder().decode(Qwen4ExpProcessorConfiguration.self, from: data),
            tokenizer: ImagesTokenFixture())
    }

    /// Core Image draws a picture another way until its GPU code is compiled, so wait until
    /// today's path repeats itself.
    private func settledPixels(_ processor: Qwen4ExpProcessor, _ input: UserInput) async throws
        -> (input: LMInput, bytes: Data)
    {
        var last = Data()
        for _ in 0 ..< 40 {
            var same = 0
            while same < 3 {
                let made = try await processor.prepare(input: input)
                let bytes = try XCTUnwrap(made.image).pixels.asData(access: .copy).data
                guard bytes == last else {
                    last = bytes
                    break
                }
                same += 1
                if same == 3 { return (made, bytes) }
            }
            try await Task.sleep(for: .milliseconds(200))
        }
        throw XCTSkip("Core Image never settled")
    }

    func testPipelinedPixelsGridsAndPromptEqualTodaysBitForBit() async throws {
        let processor = try pipelineProcessor()
        for count in [1, 2, 7, 12] {
            let input = try photos(count)
            let today = try await settledPixels(processor, input)
            let before = QwenImagePipeline.counts
            for _ in 0 ..< 3 {
                let pieces = try XCTUnwrap(processor.prepareInPieces(input: input))
                XCTAssertEqual(
                    pieces.input.text.tokens.asArray(Int.self),
                    today.input.text.tokens.asArray(Int.self))
                let frames = try XCTUnwrap(today.input.image?.frames).map { [$0.t, $0.h, $0.w] }
                XCTAssertEqual(pieces.images.map { [$0.grid.t, $0.grid.h, $0.grid.w] }, frames)
                XCTAssertEqual(pieces.input.image?.frames?.map { [$0.t, $0.h, $0.w] }, frames)
                let rows = try concatenated(pieces.images.map { try $0.patchRows() })
                XCTAssertEqual(rows.asData(access: .copy).data, today.bytes, "\(count) images")
            }
            let after = QwenImagePipeline.counts
            XCTAssertEqual(after.requests - before.requests, 3)
            XCTAssertEqual(after.rendered - before.rendered, 3 * count)
            XCTAssertEqual(after.skipped, before.skipped)
        }
    }

    func testTwoPipelinedRequestsAtOnceKeepTheirOwnPixels() async throws {
        let processor = try pipelineProcessor()
        let inputs = [try photos(7), try photos(5, seed: 40)]
        var expected: [Data] = []
        for input in inputs { expected.append(try await settledPixels(processor, input).bytes) }
        for _ in 0 ..< 5 {
            let pieces = try inputs.map { try XCTUnwrap(processor.prepareInPieces(input: $0)) }
            for (index, request) in pieces.enumerated().reversed() {
                let rows = try concatenated(request.images.map { try $0.patchRows() })
                XCTAssertEqual(rows.asData(access: .copy).data, expected[index])
            }
        }
    }

    func testImagesOfARequestThatIsGoneAreSkipped() throws {
        let processor = try pipelineProcessor()
        let (gone, kept) = (try photos(6), try photos(2, seed: 9))
        QwenImagePipeline.queue.waitUntilAllOperationsAreFinished()
        QwenImagePipeline.queue.isSuspended = true
        defer { QwenImagePipeline.queue.isSuspended = false }
        let before = QwenImagePipeline.counts
        var pieces = try processor.prepareInPieces(input: gone)
        let other = try XCTUnwrap(processor.prepareInPieces(input: kept))
        XCTAssertEqual(pieces?.images.count, 6)
        pieces = nil
        QwenImagePipeline.queue.isSuspended = false
        for image in other.images { XCTAssertGreaterThan(try image.patchRows().dim(0), 0) }
        QwenImagePipeline.queue.waitUntilAllOperationsAreFinished()
        let after = QwenImagePipeline.counts
        XCTAssertEqual(after.skipped - before.skipped, 6)
        XCTAssertEqual(after.rendered - before.rendered, 2)
    }

    func testAVeryLargePictureIsDecodedAlone() async throws {
        let processor = try pipelineProcessor()
        var input = UserInput(
            prompt: "x",
            images: [
                .ciImage(try photo(width: 640, height: 480, seed: 1)),
                .ciImage(try photo(width: 5000, height: 3300, seed: 2)),
                .ciImage(try photo(width: 480, height: 640, seed: 3)),
            ])
        input.processing.maxPixels = 1280 * 32 * 32
        let today = try await settledPixels(processor, input)
        let before = QwenImagePipeline.counts
        let pieces = try XCTUnwrap(processor.prepareInPieces(input: input))
        let rows = try concatenated(pieces.images.map { try $0.patchRows() })
        XCTAssertEqual(rows.asData(access: .copy).data, today.bytes)
        XCTAssertEqual(QwenImagePipeline.counts.alone - before.alone, 1)
    }

    func testExpandedPlaceholdersEqualTheEncodedOnes() throws {
        let tokenizer = ImagesTokenFixture()
        let frames = [THW(1, 2, 2), THW(1, 30, 40), THW(1, 64, 80)]
        let prompt = [9, 1, 7, 2, 4, 4, 1, 7, 2, 1, 7, 2, 8]
        XCTAssertEqual(
            try XCTUnwrap(
                QwenImagePipeline.expandingPlaceholders(
                    in: prompt, frames: frames, paddingToken: "<|image_pad|>", mergeSize: 2,
                    tokenizer: tokenizer)),
            try QwenVL.replacePaddingTokens(
                in: prompt, frames: frames, paddingToken: "<|image_pad|>", mergeSize: 2,
                tokenizer: tokenizer))
        XCTAssertNil(
            try QwenImagePipeline.expandingPlaceholders(
                in: [9, 1, 7, 2, 8], frames: frames, paddingToken: "<|image_pad|>", mergeSize: 2,
                tokenizer: tokenizer), "the encoding path reports the mismatch")
        XCTAssertNil(
            try QwenImagePipeline.expandingPlaceholders(
                in: prompt, frames: frames, paddingToken: "<|other|>", mergeSize: 2,
                tokenizer: tokenizer), "not one token a placeholder")
    }

    func testOnlyRequestsWithStillImagesAreTakenApart() throws {
        let processor = try pipelineProcessor()
        XCTAssertNil(try processor.prepareInPieces(input: UserInput(prompt: "x")))
        XCTAssertFalse(QwenImagePipeline.enabled, "off by default")
        XCTAssertTrue(QwenImagePipeline.$override.withValue(true) { QwenImagePipeline.enabled })
    }

    func testMalformedSettingsFailClosed() throws {
        for (key, value): (String, Any) in [
            ("image_std", [0.5, 0.0, 0.5]),
            ("image_mean", [0.5]), ("patch_size", 0), ("max_pixels", 100),
            ("size", ["longest_edge": 16_777_216]), ("image_processor_type", "UnrelatedProcessor"),
        ] {
            var raw = try JSONSerialization.jsonObject(with: data) as! [String: Any]
            raw[key] = value
            XCTAssertThrowsError(
                try JSONDecoder().decode(
                    Qwen4ExpProcessorConfiguration.self,
                    from: JSONSerialization.data(withJSONObject: raw)))
        }
    }
}

/// One placeholder block per image of the message.
private struct ImagesTokenFixture: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        [1] + Array(repeating: 7, count: text.components(separatedBy: "<|image_pad|>").count - 1)
            + [2]
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        let images = messages.flatMap { ($0["content"] as? [[String: any Sendable]]) ?? [] }
            .filter { $0["type"] as? String == "image" }.count
        return [9] + (0 ..< images).flatMap { _ in [1, 7, 2] } + [8]
    }
}

private struct ImageTokenFixture: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        [1] + Array(repeating: 7, count: text.components(separatedBy: "<|image_pad|>").count - 1)
            + [2]
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [1, 7, 2] }
}
