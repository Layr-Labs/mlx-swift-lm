import CoreGraphics
import CoreImage
import CoreText
import CryptoKit
import Darwin
import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Tokenizers

func physFootprintBytes() -> Int {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
        MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Int(info.phys_footprint) : 0
}

func gib(_ bytes: Int) -> Double {
    Double(bytes) / 1_073_741_824.0
}

func thermalLabel() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}

func median(_ xs: [Double]) -> Double {
    let s = xs.sorted()
    guard !s.isEmpty else { return 0 }
    return s.count % 2 == 1 ? s[s.count / 2] : 0.5 * (s[s.count / 2 - 1] + s[s.count / 2])
}

func tokenSHA256(_ tokens: [Int]) -> String {
    let joined = tokens.map(String.init).joined(separator: ",")
    let digest = SHA256.hash(data: Data(joined.utf8))
    return digest.map { String(format: "%02x", $0) }.joined()
}

func runSingleRequestWithConfig(
    model: MuseGlimmerTextModel,
    drafterModel: MuseGlimmerDFlashDraftModel?,
    promptTokens: [Int],
    maxTokens: Int,
    sampling: CBv2SamplingParams = .init(temperature: 0, seed: 0),
    stopTokens: Set<Int> = [],
    chunk: Int = 1024,
    capacityBytes: Int = 2 << 30,
    fixedDraftTokens: Int? = 7,
    enablePrefixCache: Bool = false
) async throws -> RunResult {
    let backend = try PagedKVBackend(
        layerKinds: model.cbv2LayerKinds,
        config: .init(
            capacityBytes: capacityBytes, dtype: .bfloat16, maxPrefillChunk: chunk,
            nominalMaxSequenceLength: 16384, segmentSizeBytes: 8 << 20,
            layerDTypes: model.kvStorageDTypes))
    let caches = backend.makeLayerCaches()
    let drafter: MuseGlimmerDFlashDrafter?
    if let drafterModel {
        drafter = try MuseGlimmerDFlashDrafter(
            target: model, model: drafterModel, settings: .verifying(model))
    } else {
        drafter = nil
    }
    let mtpConfig = CBv2MTPConfig(
        enabled: drafter != nil,
        maxDraftTokens: 7,
        maxSpeculativeBatch: 1,
        fixedDraftTokens: fixedDraftTokens,
        verificationMode: .rectangularExact,
        maxAutomaticRectangularTokens: 16)
    let engine = EngineV2(
        model: MuseGlimmerCBv2Adapter(model),
        layerKinds: model.cbv2LayerKinds,
        backend: backend,
        cacheProvider: CBv2LayerCacheBank(caches: caches),
        schedulerConfig: .init(
            maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
            prefillChunkSize: chunk, soloPrefillStripeTokens: chunk, maxWaiting: 2,
            enablePrefixCache: enablePrefixCache),
        admissionConfig: .init(watermarkFraction: 0),
        mtpDrafter: drafter,
        mtpConfig: mtpConfig)

    var request = CBv2Request(
        id: .init(1), promptTokens: promptTokens,
        sampling: sampling, maxTokens: maxTokens)
    request.stopTokens = stopTokens

    Memory.peakMemory = 0
    let start = Date()
    var stamps: [Double] = []
    var tokens: [Int] = []
    var finishReason: CBv2FinishReason?
    let stream = try engine.submit(request)
    for await event in stream {
        switch event {
        case .delta(_, let newTokens, _):
            let now = Date().timeIntervalSince(start)
            for t in newTokens {
                stamps.append(now)
                tokens.append(t)
            }
        case .finished(let reason, _):
            finishReason = reason
        default:
            break
        }
    }
    let totalSeconds = Date().timeIntervalSince(start)
    let metrics = engine.mtpMetricsSnapshot()
    let peak = Memory.peakMemory
    let active = Memory.activeMemory
    let footprint = physFootprintBytes()
    await engine.shutdown()
    return RunResult(
        tokens: tokens, stamps: stamps, ttft: stamps.first ?? totalSeconds,
        totalSeconds: totalSeconds, finishReason: finishReason,
        mtpMetrics: metrics, peakMemBytes: peak, activeMemBytes: active, footprintBytes: footprint)
}

func runConcurrentBatch(
    model: MuseGlimmerTextModel,
    drafterModel: MuseGlimmerDFlashDraftModel?,
    prompts: [[Int]],
    maxTokens: Int,
    fixedDraftTokens: Int? = nil,
    chunk: Int = 1024,
    capacityBytes: Int = 8 << 30
) async throws -> (
    wallSeconds: Double,
    decodeWallSeconds: Double,
    totalTokens: Int,
    totalDecodeTokens: Int,
    perReqTokS: [Double],
    ttfts: [Double],
    mtpMetrics: CBv2MTPMetrics?,
    peakMemBytes: Int,
    activeMemBytes: Int,
    footprintBytes: Int
) {
    let c = prompts.count
    let backend = try PagedKVBackend(
        layerKinds: model.cbv2LayerKinds,
        config: .init(
            capacityBytes: capacityBytes, dtype: .bfloat16, maxPrefillChunk: chunk,
            nominalMaxSequenceLength: 16384, segmentSizeBytes: 8 << 20,
            layerDTypes: model.kvStorageDTypes))
    let caches = backend.makeLayerCaches()
    let drafter: MuseGlimmerDFlashDrafter?
    if let drafterModel {
        drafter = try MuseGlimmerDFlashDrafter(
            target: model, model: drafterModel, settings: .verifying(model))
    } else {
        drafter = nil
    }
    let mtpConfig = CBv2MTPConfig(
        enabled: drafter != nil,
        maxDraftTokens: 7,
        maxSpeculativeBatch: max(8, c),
        fixedDraftTokens: fixedDraftTokens,
        verificationMode: .rectangularExact,
        maxAutomaticRectangularTokens: max(64, c * 8))
    let engine = EngineV2(
        model: MuseGlimmerCBv2Adapter(model),
        layerKinds: model.cbv2LayerKinds,
        backend: backend,
        cacheProvider: CBv2LayerCacheBank(caches: caches),
        schedulerConfig: .init(
            maxConcurrentRequests: c,
            maxBatchedTokensPerStep: max(chunk, c * 16),
            prefillChunkSize: chunk,
            soloPrefillStripeTokens: chunk,
            maxWaiting: max(4, c * 2),
            enablePrefixCache: false),
        admissionConfig: .init(watermarkFraction: 0),
        mtpDrafter: drafter,
        mtpConfig: mtpConfig)

    Memory.peakMemory = 0
    let start = Date()
    var streams: [AsyncStream<CBv2Event>] = []
    for (idx, p) in prompts.enumerated() {
        let req = CBv2Request(
            id: .init(UInt64(idx + 1)),
            promptTokens: p,
            sampling: .init(temperature: 0, seed: 0),
            maxTokens: maxTokens)
        streams.append(try engine.submit(req))
    }

    struct ReqStat: Sendable {
        let count: Int
        let firstStamp: Double
        let lastStamp: Double
    }

    let stats: [ReqStat] = await withTaskGroup(of: ReqStat.self) { group in
        for stream in streams {
            group.addTask {
                var count = 0
                var first = -1.0
                var last = 0.0
                for await event in stream {
                    if case .delta(_, let newTokens, _) = event {
                        let now = Date().timeIntervalSince(start)
                        if first < 0 && !newTokens.isEmpty { first = now }
                        count += newTokens.count
                        last = now
                    }
                }
                return ReqStat(count: count, firstStamp: first < 0 ? last : first, lastStamp: last)
            }
        }
        var out: [ReqStat] = []
        for await s in group { out.append(s) }
        return out
    }
    let wall = Date().timeIntervalSince(start)
    let minFirst = stats.map(\.firstStamp).min() ?? 0
    let maxLast = stats.map(\.lastStamp).max() ?? wall
    let decodeWall = max(maxLast - minFirst, 1e-6)
    let totalTokens = stats.reduce(0) { $0 + $1.count }
    let totalDecodeTokens = stats.reduce(0) { $0 + max($1.count - 1, 0) }
    let perReqTokS = stats.map { s -> Double in
        Double(max(s.count - 1, 1)) / max(s.lastStamp - s.firstStamp, 1e-6)
    }
    let ttfts = stats.map(\.firstStamp)
    let metrics = engine.mtpMetricsSnapshot()
    let peak = Memory.peakMemory
    let active = Memory.activeMemory
    let footprint = physFootprintBytes()
    await engine.shutdown()
    return (
        wall, decodeWall, totalTokens, totalDecodeTokens, perReqTokS, ttfts, metrics, peak, active,
        footprint
    )
}

func emitJSON(_ dict: [String: Any]) {
    if let data = try? JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys]),
        let str = String(data: data, encoding: .utf8)
    {
        print("JSON_RESULT: \(str)")
        fflush(stdout)
    }
}

enum ProofImages {
    static let receiptLines = [
        "FERN & FOUNDRY MARKET",
        "2026-11-14",
        "Oat milk 1L 3.49",
        "Sourdough loaf 5.25",
        "Free-range eggs x12 6.80",
        "Green apples 1kg 4.10",
        "Dark chocolate 2.95",
        "Coffee beans 250g 11.40",
        "Subtotal 33.99",
        "Tax 8% 2.72",
        "Total 36.71",
    ]
    static let swatches: [(name: String, red: CGFloat, green: CGFloat, blue: CGFloat)] = [
        ("red", 0.86, 0.1, 0.1), ("green", 0.1, 0.62, 0.2), ("blue", 0.1, 0.25, 0.86),
        ("yellow", 0.96, 0.84, 0.1),
    ]
    static let clipNumbers = [3, 7, 1, 9, 4, 6, 2, 8]
    static let clipFPS = 2.0

    static func canvas(width: Int, height: Int, _ draw: (CGContext) -> Void) -> CIImage {
        let space = CGColorSpace(name: CGColorSpace.sRGB)!
        let context = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        draw(context)
        return CIImage(cgImage: context.makeImage()!)
    }

    static func text(_ string: String, x: CGFloat, y: CGFloat, size: CGFloat, in context: CGContext)
    {
        let font = CTFontCreateWithName("Helvetica" as CFString, size, nil)
        let attributes: [NSAttributedString.Key: Any] = [
            NSAttributedString.Key(kCTFontAttributeName as String): font,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(
                red: 0, green: 0, blue: 0, alpha: 1),
        ]
        let line = CTLineCreateWithAttributedString(
            NSAttributedString(string: string, attributes: attributes))
        context.textPosition = CGPoint(x: x, y: y)
        CTLineDraw(line, context)
    }

    static func receipt() -> CIImage {
        canvas(width: 640, height: 900) { context in
            var y: CGFloat = 830
            for (index, line) in receiptLines.enumerated() {
                let size: CGFloat = index == 0 ? 34 : 28
                if let split = line.lastIndex(of: " "), index >= 2 {
                    text(String(line[..<split]), x: 40, y: y, size: size, in: context)
                    text(
                        String(line[line.index(after: split)...]), x: 500, y: y, size: size,
                        in: context)
                } else {
                    text(line, x: 40, y: y, size: size, in: context)
                }
                y -= index == 1 || index == 7 ? 90 : 62
            }
        }
    }

    static func swatchCard() -> CIImage {
        canvas(width: 800, height: 300) { context in
            for (index, swatch) in swatches.enumerated() {
                let x = CGFloat(40 + index * 190)
                context.setFillColor(
                    CGColor(red: swatch.red, green: swatch.green, blue: swatch.blue, alpha: 1))
                context.fill(CGRect(x: x, y: 90, width: 150, height: 170))
                text("\(index + 1)", x: x + 64, y: 30, size: 40, in: context)
            }
        }
    }

    static func circle() -> CIImage {
        canvas(width: 600, height: 600) { context in
            context.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
            context.fillEllipse(in: CGRect(x: 100, y: 100, width: 400, height: 400))
        }
    }

    static func numberClip() -> [CIImage] {
        clipNumbers.flatMap { number in
            (0 ..< 2).map { half in
                canvas(width: 640, height: 360) { context in
                    text("\(number)", x: 250 + 24 * CGFloat(half), y: 70, size: 220, in: context)
                }
            }
        }
    }
}

struct RunResult {
    let tokens: [Int]
    let stamps: [Double]
    let ttft: Double
    let totalSeconds: Double
    let finishReason: CBv2FinishReason?
    let mtpMetrics: CBv2MTPMetrics?
    let peakMemBytes: Int
    let activeMemBytes: Int
    let footprintBytes: Int
}

func runSingleRequest(
    model: MuseGlimmerTextModel,
    drafterModel: MuseGlimmerDFlashDraftModel?,
    promptTokens: [Int],
    maxTokens: Int,
    sampling: CBv2SamplingParams = .init(temperature: 0, seed: 0),
    stopTokens: Set<Int> = [],
    chunk: Int = 1024,
    capacityBytes: Int = 2 << 30,
    multimodal: CBv2MultimodalInput? = nil
) async throws -> RunResult {
    let backend = try PagedKVBackend(
        layerKinds: model.cbv2LayerKinds,
        config: .init(
            capacityBytes: capacityBytes, dtype: .bfloat16, maxPrefillChunk: chunk,
            nominalMaxSequenceLength: 16384, segmentSizeBytes: 8 << 20,
            layerDTypes: model.kvStorageDTypes))
    let caches = backend.makeLayerCaches()
    let drafter: MuseGlimmerDFlashDrafter?
    if let drafterModel {
        drafter = try MuseGlimmerDFlashDrafter(
            target: model, model: drafterModel, settings: .verifying(model))
    } else {
        drafter = nil
    }
    let mtpConfig = CBv2MTPConfig(
        enabled: drafter != nil,
        maxDraftTokens: 7,
        maxSpeculativeBatch: 1,
        fixedDraftTokens: 7,
        verificationMode: .rectangularExact,
        maxAutomaticRectangularTokens: 16)
    let engine = EngineV2(
        model: MuseGlimmerCBv2Adapter(model),
        layerKinds: model.cbv2LayerKinds,
        backend: backend,
        cacheProvider: CBv2LayerCacheBank(caches: caches),
        schedulerConfig: .init(
            maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
            prefillChunkSize: chunk, soloPrefillStripeTokens: chunk, maxWaiting: 2,
            enablePrefixCache: false),
        admissionConfig: .init(watermarkFraction: 0),
        mtpDrafter: drafter,
        mtpConfig: mtpConfig)

    var request = CBv2Request(
        id: .init(1), promptTokens: promptTokens,
        sampling: sampling, maxTokens: maxTokens, multimodal: multimodal)
    request.stopTokens = stopTokens

    Memory.peakMemory = 0
    let start = Date()
    var stamps: [Double] = []
    var tokens: [Int] = []
    var finishReason: CBv2FinishReason?
    let stream = try engine.submit(request)
    for await event in stream {
        switch event {
        case .delta(_, let newTokens, _):
            let now = Date().timeIntervalSince(start)
            for t in newTokens {
                stamps.append(now)
                tokens.append(t)
            }
        case .finished(let reason, _):
            finishReason = reason
        default:
            break
        }
    }
    let totalSeconds = Date().timeIntervalSince(start)
    let metrics = engine.mtpMetricsSnapshot()
    let peak = Memory.peakMemory
    let active = Memory.activeMemory
    let footprint = physFootprintBytes()
    await engine.shutdown()
    return RunResult(
        tokens: tokens, stamps: stamps, ttft: stamps.first ?? totalSeconds,
        totalSeconds: totalSeconds, finishReason: finishReason,
        mtpMetrics: metrics, peakMemBytes: peak, activeMemBytes: active, footprintBytes: footprint)
}

func renderTextPrompt(
    _ question: String, reasoningStrength: String, tokenizer: any MLXLMCommon.Tokenizer
) throws -> [Int] {
    try tokenizer.applyChatTemplate(
        messages: [
            ["role": "system", "content": "You are a helpful AI assistant."],
            ["role": "user", "content": question],
        ],
        tools: nil,
        additionalContext: ["reasoning_strength": reasoningStrength])
}

func renderMediaPrompt(
    _ question: String, images: Int, video: Bool, tokenizer: any MLXLMCommon.Tokenizer
) throws -> [Int] {
    var content: [[String: any Sendable]] = (0 ..< images).map { _ in ["type": "image"] }
    if video { content.append(["type": "video"]) }
    content.append(["type": "text", "text": question])
    return try tokenizer.applyChatTemplate(
        messages: [
            ["role": "system", "content": "You are a helpful AI assistant."],
            ["role": "user", "content": content],
        ],
        tools: nil,
        additionalContext: ["reasoning_strength": "low"])
}

@main
struct MuseGlimmerE2EBench {
    static func main() async throws {
        let args = CommandLine.arguments
        let mode = args.count > 1 ? args[1] : "bench"
        let env = ProcessInfo.processInfo.environment
        let modelDir = URL(fileURLWithPath: env["MUSE_GLIMMER_NVFP4_DIR"]!, isDirectory: true)
        let bf16DrafterDir = env["MUSE_GLIMMER_ASSISTANT_DIR"].map {
            URL(fileURLWithPath: $0, isDirectory: true)
        }
        let quantDrafterDir = env["MUSE_GLIMMER_DFLASH_QUANTIZED_DIR"].map {
            URL(fileURLWithPath: $0, isDirectory: true)
        }
        let label = env["BENCH_LABEL"] ?? "unknown"

        print(
            "=== MuseGlimmerE2EBench mode=\(mode) label=\(label) MLX_NAX_KSPLIT=\(env["MLX_NAX_KSPLIT"] ?? "unset") ==="
        )
        fflush(stdout)

        if mode == "quantize-drafter" {
            let src = bf16DrafterDir!
            let dst = quantDrafterDir!
            try FileManager.default.createDirectory(at: dst, withIntermediateDirectories: true)
            let t0 = Date()
            let drafter = try MuseGlimmerDFlashDraftModel.load(
                directory: src, pin: .museGlimmer30BBF16, maximumBytes: 6 << 30)
            let c = MuseGlimmerDFlashConfiguration.museGlimmer30B
            try drafter.quantize(c.museGlimmer30BQuantizedPlan)
            let source =
                "meta-models/Muse-Glimmer-30B-assistant@c676cce91658f9568aaf264a416211e2782735b7 "
                + "model.safetensors sha256 \(MuseGlimmerDFlashArtifactPin.museGlimmer30BBF16.weightsSHA256); "
                + "MLX affine quantization, variant q5mlp-q8rest"
            let written = try drafter.writeArtifact(to: dst, source: source)
            let dt = Date().timeIntervalSince(t0)
            let expected = MuseGlimmerDFlashArtifactPin.museGlimmer30BQuantized
            let matchesPin = (written.pin == expected)
            emitJSON([
                "kind": "quantize_drafter",
                "seconds": dt,
                "total_bytes": written.manifest.totalBytes,
                "weights_sha256": written.pin.weightsSHA256,
                "config_sha256": written.pin.configurationSHA256,
                "matches_pinned_museGlimmer30BQuantized": matchesPin,
            ])
            guard matchesPin else {
                fatalError(
                    "Quantized drafter SHA-256 mismatch! got \(written.pin.weightsSHA256) expected \(expected.weightsSHA256)"
                )
            }
            let reloaded = try MuseGlimmerDFlashDraftModel.load(
                directory: dst, pin: .museGlimmer30BQuantized, maximumBytes: 2 << 30)
            print("Reloaded quantized drafter OK: \(reloaded.artifactPayloadBytes) bytes")
            return
        }

        // Load main 30B NVFP4 model
        let loadStart = Date()
        let installed = try MuseGlimmerInstallation.stage(directory: modelDir)
        let model = installed.model
        try model.setRowExactWindows(true)
        let modelLoadSec = Date().timeIntervalSince(loadStart)

        let tokStart = Date()
        let tokenizer = try await #huggingFaceTokenizerLoader().load(from: modelDir)
        let tokLoadSec = Date().timeIntervalSince(tokStart)

        let drafterStart = Date()
        var drafterModel: MuseGlimmerDFlashDraftModel?
        if let qDir = quantDrafterDir {
            drafterModel = try MuseGlimmerDFlashDraftModel.load(
                directory: qDir, pin: .museGlimmer30BQuantized, maximumBytes: 2 << 30)
        }
        let drafterLoadSec = Date().timeIntervalSince(drafterStart)

        let activeSwitches: [String: String] = [
            "DARKBLOOM_MUSE_GLIMMER_VERIFY_PROJ": env["DARKBLOOM_MUSE_GLIMMER_VERIFY_PROJ"]
                ?? "<default>",
            "CBV2_TREE_LOW": env["CBV2_TREE_LOW"] ?? "<default>",
            "CBV2_DYN_TREE": env["CBV2_DYN_TREE"] ?? "<default>",
            "DARKBLOOM_CBV2_PAGED_PTOK_TARGET": env["DARKBLOOM_CBV2_PAGED_PTOK_TARGET"]
                ?? "<default>",
            "DARKBLOOM_DFLASH_REQUANT_4BIT": env["DARKBLOOM_DFLASH_REQUANT_4BIT"] ?? "<default>",
            "DARKBLOOM_CBV2_RESIDENCY": env["DARKBLOOM_CBV2_RESIDENCY"] ?? "<default>",
        ]
        emitJSON([
            "kind": "load",
            "label": label,
            "gpu_architecture": GPU.deviceInfo().architecture,
            "model_load_s": modelLoadSec,
            "tokenizer_load_s": tokLoadSec,
            "drafter_load_s": drafterLoadSec,
            "numerics_profile": model.numericsProfile,
            "active_switches": activeSwitches,
            "active_gib": gib(Memory.activeMemory),
            "footprint_gib": gib(physFootprintBytes()),
        ])

        let stopTokens: Set<Int> = [200001, 200008]

        if mode == "e2e-multimodal" {
            // 1. Text + reasoning_strength (low, medium, high)
            let sheepPrompt =
                "A farmer has 17 sheep. All but 9 die. Then 4 more are born. How many sheep does the farmer have now? Answer concisely with the final number."
            for effort in ["low", "medium", "high"] {
                let prompt = try renderTextPrompt(
                    sheepPrompt, reasoningStrength: effort, tokenizer: tokenizer)
                let res = try await runSingleRequest(
                    model: model, drafterModel: nil, promptTokens: prompt, maxTokens: 512,
                    sampling: .init(temperature: 0, seed: 0), stopTokens: stopTokens)
                let text = tokenizer.decode(tokenIds: res.tokens, skipSpecialTokens: false)
                let hasReasoning =
                    text.contains("to=self<|message|>") || text.contains("<|eom|>")
                let decSec = max(res.totalSeconds - res.ttft, 1e-6)
                let tokPerSec = res.tokens.count > 1 ? Double(res.tokens.count - 1) / decSec : 0
                emitJSON([
                    "kind": "e2e_text_reasoning",
                    "effort": effort,
                    "prompt_tokens": prompt.count,
                    "generated_tokens": res.tokens.count,
                    "finish_reason": "\(res.finishReason.map { "\($0)" } ?? "nil")",
                    "has_onyx_reasoning_channel": hasReasoning,
                    "contains_13": text.contains("13"),
                    "ttft_s": res.ttft,
                    "decode_tok_s": tokPerSec,
                    "peak_gib": gib(res.peakMemBytes),
                    "text": text,
                ])
            }

            // 2. Vision encoder load + single-image OCR + multi-image
            let vStart = Date()
            let configData = try ModelOptIndexedCheckpoint.readRegularFile(
                at: modelDir.appendingPathComponent("config.json"), maximumBytes: 1 << 20)
            let encoder = try MuseGlimmerImageEncoder.load(
                installed: installed, checkpointConfiguration: configData)
            let vLoadSec = Date().timeIntervalSince(vStart)
            emitJSON([
                "kind": "vision_load",
                "seconds": vLoadSec,
                "parameter_gib": gib(encoder.parameterBytes),
                "active_gib": gib(Memory.activeMemory),
                "footprint_gib": gib(physFootprintBytes()),
            ])

            let receiptImg = ProofImages.receipt()
            let swatchImg = ProofImages.swatchCard()
            let circleImg = ProofImages.circle()

            let visionCases: [(String, [(String, CIImage)], String)] = [
                (
                    "receipt", [("receipt", receiptImg)],
                    "Transcribe this receipt exactly, one printed line per line, top to bottom. Put each item and its price on one line separated by a single space. Output only the transcription."
                ),
                (
                    "multi-a",
                    [("circle", circleImg), ("receipt", receiptImg), ("swatches", swatchImg)],
                    "Answer in three lines. 1. Which image (first, second or third) shows a receipt? 2. What is the receipt's total? 3. On the card of four numbered colour swatches, what colour is swatch 3?"
                ),
                (
                    "multi-b",
                    [("receipt", receiptImg), ("swatches", swatchImg), ("circle", circleImg)],
                    "Answer in three lines. 1. Which image (first, second or third) shows a receipt? 2. What is the receipt's total? 3. On the card of four numbered colour swatches, what colour is swatch 3?"
                ),
            ]

            for (name, imgs, question) in visionCases {
                let rendered = try renderMediaPrompt(
                    question, images: imgs.count, video: false, tokenizer: tokenizer)
                let tEnc = Date()
                let prepared = try imgs.map { try MuseGlimmerImageEncoder.preprocess(image: $0.1) }
                let expanded = try MuseGlimmerImagePrompt.expand(
                    promptTokens: rendered, grids: prepared.map(\.grid))
                let feats = try prepared.map {
                    try encoder.features(pixels: $0.pixels, grid: $0.grid)
                }
                eval(feats)
                let encSec = Date().timeIntervalSince(tEnc)
                let res = try await runSingleRequest(
                    model: model, drafterModel: nil, promptTokens: expanded.tokens, maxTokens: 512,
                    sampling: .init(temperature: 0, seed: 0), stopTokens: stopTokens,
                    capacityBytes: 4 << 30,
                    multimodal: CBv2MultimodalInput(spans: expanded.spans, attention: .causal) {
                        feats
                    })
                let text = tokenizer.decode(tokenIds: res.tokens, skipSpecialTokens: false)
                let decSec = max(res.totalSeconds - res.ttft, 1e-6)
                let tokPerSec = res.tokens.count > 1 ? Double(res.tokens.count - 1) / decSec : 0
                emitJSON([
                    "kind": "e2e_vision",
                    "case": name,
                    "images": imgs.map(\.0),
                    "grids": prepared.map { [$0.grid.patchRows, $0.grid.patchColumns] },
                    "prompt_tokens": expanded.tokens.count,
                    "generated_tokens": res.tokens.count,
                    "vision_encode_s": encSec,
                    "ttft_s": res.ttft,
                    "decode_tok_s": tokPerSec,
                    "peak_gib": gib(res.peakMemBytes),
                    "footprint_gib": gib(res.footprintBytes),
                    "text": text,
                ])
            }

            // 3. Video multi-frame proof
            let clip = ProofImages.numberClip()
            let indices = try MuseGlimmerVideoGeometry.sampledFrameIndices(
                totalFrames: clip.count, sourceFPS: ProofImages.clipFPS)
            let sampledFrames = indices.map { clip[$0] }
            let videoQ =
                "Answer in two lines. 1. The video shows one large number at a time. List the numbers in the order they appear, separated by spaces. 2. At what time, in seconds, does the number 9 first appear? Give the number only."
            let renderedVid = try renderMediaPrompt(
                videoQ, images: 0, video: true, tokenizer: tokenizer)
            let tVidEnc = Date()
            let preparedVid = try MuseGlimmerImageEncoder.preprocessVideo(frames: sampledFrames)
            let expandedVid = try MuseGlimmerMediaPrompt.expand(
                promptTokens: renderedVid,
                media: [MuseGlimmerMediaPrompt.Item.video(preparedVid.grid)]
            ) { tokenizer.encode(text: $0, addSpecialTokens: false) }
            let vidFeats = try encoder.videoFeatures(
                groups: preparedVid.groups, grid: preparedVid.grid)
            eval(vidFeats)
            let vidEncSec = Date().timeIntervalSince(tVidEnc)
            let vidRes = try await runSingleRequest(
                model: model, drafterModel: nil, promptTokens: expandedVid.tokens, maxTokens: 512,
                sampling: .init(temperature: 0, seed: 0), stopTokens: stopTokens,
                capacityBytes: 4 << 30,
                multimodal: CBv2MultimodalInput(spans: expandedVid.spans, attention: .causal) {
                    vidFeats
                })
            let vidText = tokenizer.decode(tokenIds: vidRes.tokens, skipSpecialTokens: false)
            let vidDecSec = max(vidRes.totalSeconds - vidRes.ttft, 1e-6)
            emitJSON([
                "kind": "e2e_video",
                "case": "video-numbers",
                "frames": sampledFrames.count,
                "video_grid": [
                    preparedVid.grid.groups, preparedVid.grid.frame.patchRows,
                    preparedVid.grid.frame.patchColumns,
                ],
                "prompt_tokens": expandedVid.tokens.count,
                "generated_tokens": vidRes.tokens.count,
                "vision_encode_s": vidEncSec,
                "ttft_s": vidRes.ttft,
                "decode_tok_s": vidRes.tokens.count > 1
                    ? Double(vidRes.tokens.count - 1) / vidDecSec : 0,
                "peak_gib": gib(vidRes.peakMemBytes),
                "footprint_gib": gib(vidRes.footprintBytes),
                "text": vidText,
            ])

            // 4. DFlash exact verification & speculative decode parity (greedy + sampled)
            let parityPrompts: [(String, String, CBv2SamplingParams)] = [
                (
                    "math-greedy",
                    "Prove why there are infinitely many prime numbers, then compute the sum of the first 10 primes step by step.",
                    .init(temperature: 0, seed: 0)
                ),
                (
                    "code-greedy",
                    "Write a concise Python implementation of merge sort with time and space complexity analysis.",
                    .init(temperature: 0, seed: 0)
                ),
                (
                    "math-sampled",
                    "Explain Bayes theorem with a concrete medical testing example showing exact numbers.",
                    .init(temperature: 1.0, topP: 0.95, topK: 64, seed: 99)
                ),
            ]
            for (name, q, sampling) in parityPrompts {
                let prompt = try renderTextPrompt(
                    q, reasoningStrength: "medium", tokenizer: tokenizer)
                let off = try await runSingleRequest(
                    model: model, drafterModel: nil, promptTokens: prompt, maxTokens: 256,
                    sampling: sampling, stopTokens: stopTokens)
                let on = try await runSingleRequest(
                    model: model, drafterModel: drafterModel, promptTokens: prompt, maxTokens: 256,
                    sampling: sampling, stopTokens: stopTokens)
                let m = on.mtpMetrics!
                let accRate =
                    m.draftedTokens > 0 ? Double(m.acceptedTokens) / Double(m.draftedTokens) : 0
                let meanEmit = m.rounds > 0 ? Double(m.emittedTokens) / Double(m.rounds) : 0
                let offDec =
                    Double(max(off.tokens.count - 1, 1)) / max(off.totalSeconds - off.ttft, 1e-6)
                let onDec =
                    Double(max(on.tokens.count - 1, 1)) / max(on.totalSeconds - on.ttft, 1e-6)
                emitJSON([
                    "kind": "e2e_dflash_parity",
                    "case": name,
                    "prompt_tokens": prompt.count,
                    "tokens_off": off.tokens.count,
                    "tokens_on": on.tokens.count,
                    "exact_token_parity": off.tokens == on.tokens,
                    "finish_parity": off.finishReason == on.finishReason,
                    "rounds": m.rounds,
                    "rectangular_rounds": m.rectangularVerificationRounds,
                    "serial_rounds": m.serialVerificationRounds,
                    "drafted": m.draftedTokens,
                    "accepted": m.acceptedTokens,
                    "emitted": m.emittedTokens,
                    "acceptance_rate": accRate,
                    "mean_tokens_per_round": meanEmit,
                    "target_tok_s": offDec,
                    "dflash_tok_s": onDec,
                    "speedup": onDec / max(offDec, 1e-6),
                    "peak_gib_off": gib(off.peakMemBytes),
                    "peak_gib_on": gib(on.peakMemBytes),
                ])
            }
            return
        }

        if mode == "parity-suite" {
            let greedyCases: [(String, String)] = [
                (
                    "code",
                    "Write a complete, well-structured Python implementation of an LRU cache using a doubly linked list and hash map, including get, put, and unit tests."
                ),
                (
                    "math",
                    "Derive the quadratic formula from ax^2 + bx + c = 0 step by step, then solve 3x^2 - 7x + 2 = 0 and verify both roots."
                ),
                (
                    "math-greedy",
                    "Compute the exact value of (17^2 - 13^2) / 15 + 7 * 11. Show your steps briefly and give the final number."
                ),
                (
                    "prose",
                    "Explain how unified memory on Apple Silicon affects KV-cache paging and speculative decoding latency in four concise paragraphs."
                ),
            ]
            for (name, q) in greedyCases {
                let pTokens = try renderTextPrompt(
                    q, reasoningStrength: "medium", tokenizer: tokenizer)
                let targetRef = try await runSingleRequestWithConfig(
                    model: model, drafterModel: nil, promptTokens: pTokens, maxTokens: 256,
                    sampling: .init(temperature: 0, seed: 0), fixedDraftTokens: nil)
                for (dfMode, fixedK) in [("adaptive", nil as Int?), ("fixed7", 7 as Int?)] {
                    let res = try await runSingleRequestWithConfig(
                        model: model, drafterModel: drafterModel, promptTokens: pTokens,
                        maxTokens: 256,
                        sampling: .init(temperature: 0, seed: 0), fixedDraftTokens: fixedK)
                    let parity = (res.tokens == targetRef.tokens)
                    var firstDiff = -1
                    for i in 0 ..< min(res.tokens.count, targetRef.tokens.count) {
                        if res.tokens[i] != targetRef.tokens[i] {
                            firstDiff = i
                            break
                        }
                    }
                    if firstDiff == -1 && res.tokens.count != targetRef.tokens.count {
                        firstDiff = min(res.tokens.count, targetRef.tokens.count)
                    }
                    let m = res.mtpMetrics!
                    let acc =
                        m.draftedTokens > 0 ? Double(m.acceptedTokens) / Double(m.draftedTokens) : 0
                    let targetDec =
                        Double(max(targetRef.tokens.count - 1, 1))
                        / max(targetRef.totalSeconds - targetRef.ttft, 1e-6)
                    let dDec =
                        Double(max(res.tokens.count - 1, 1))
                        / max(res.totalSeconds - res.ttft, 1e-6)
                    emitJSON([
                        "kind": "parity_greedy",
                        "label": label,
                        "case": name,
                        "df_mode": dfMode,
                        "thermal": thermalLabel(),
                        "exact_parity": parity,
                        "first_diff_idx": firstDiff,
                        "target_tokens": targetRef.tokens.count,
                        "dflash_tokens": res.tokens.count,
                        "target_sha256": tokenSHA256(targetRef.tokens),
                        "dflash_sha256": tokenSHA256(res.tokens),
                        "target_tok_s": targetDec,
                        "dflash_tok_s": dDec,
                        "acceptance_rate": acc,
                        "rounds": m.rounds,
                        "rectangular_rounds": m.rectangularVerificationRounds,
                        "serial_rounds": m.serialVerificationRounds,
                        "tree_rounds": m.dynamicTreeVerificationRounds,
                        "tree_branch_hits": m.dynamicTreeBranchHits,
                        "peak_gib": gib(res.peakMemBytes),
                        "active_gib": gib(res.activeMemBytes),
                        "cache_gib": gib(Memory.cacheMemory),
                        "footprint_gib": gib(res.footprintBytes),
                    ])
                }
            }

            let sampledCases: [(String, String, CBv2SamplingParams)] = [
                (
                    "sampled-t06",
                    "Explain the difference between B-trees and LSM-trees for write-heavy workloads.",
                    .init(temperature: 0.6, topP: 0.95, seed: 42)
                ),
                (
                    "sampled-t10",
                    "Explain Bayes theorem with a concrete medical testing example showing exact numbers.",
                    .init(temperature: 1.0, topP: 0.95, topK: 64, seed: 99)
                ),
            ]
            for (name, q, samp) in sampledCases {
                let pTokens = try renderTextPrompt(
                    q, reasoningStrength: "medium", tokenizer: tokenizer)
                let targetRef = try await runSingleRequestWithConfig(
                    model: model, drafterModel: nil, promptTokens: pTokens, maxTokens: 256,
                    sampling: samp, fixedDraftTokens: nil)
                let res = try await runSingleRequestWithConfig(
                    model: model, drafterModel: drafterModel, promptTokens: pTokens, maxTokens: 256,
                    sampling: samp, fixedDraftTokens: 7)
                let parity = (res.tokens == targetRef.tokens)
                var firstDiff = -1
                for i in 0 ..< min(res.tokens.count, targetRef.tokens.count) {
                    if res.tokens[i] != targetRef.tokens[i] {
                        firstDiff = i
                        break
                    }
                }
                let m = res.mtpMetrics!
                let acc =
                    m.draftedTokens > 0 ? Double(m.acceptedTokens) / Double(m.draftedTokens) : 0
                emitJSON([
                    "kind": "parity_sampled",
                    "label": label,
                    "case": name,
                    "thermal": thermalLabel(),
                    "exact_parity": parity,
                    "first_diff_idx": firstDiff,
                    "target_tokens": targetRef.tokens.count,
                    "dflash_tokens": res.tokens.count,
                    "target_sha256": tokenSHA256(targetRef.tokens),
                    "dflash_sha256": tokenSHA256(res.tokens),
                    "acceptance_rate": acc,
                    "rounds": m.rounds,
                    "tree_rounds": m.dynamicTreeVerificationRounds,
                    "tree_branch_hits": m.dynamicTreeBranchHits,
                    "peak_gib": gib(res.peakMemBytes),
                    "footprint_gib": gib(res.footprintBytes),
                ])
            }

            // Prefix-cache hit parity: cold -> warm-same -> warm-branch (target & DFlash)
            let sharedPrefixText = String(
                repeating:
                    "Apple Silicon unified memory enables high-bandwidth local inference for dense and MoE transformers with paged KV caches and speculative verification. ",
                count: 40)
            let pfxA = try renderTextPrompt(
                sharedPrefixText + "Summarize the main memory bottlenecks in 3 bullet points.",
                reasoningStrength: "medium", tokenizer: tokenizer)
            let pfxB = try renderTextPrompt(
                sharedPrefixText
                    + "List 3 strategies to improve speculative verification throughput.",
                reasoningStrength: "medium", tokenizer: tokenizer)

            func runPrefixEngine(useDrafter: Bool, fixedDraftTokens: Int? = 7) async throws
                -> ([Int], [Int], [Int], CBv2MTPMetrics?)
            {
                let backend = try PagedKVBackend(
                    layerKinds: model.cbv2LayerKinds,
                    config: .init(
                        capacityBytes: 4 << 30, dtype: .bfloat16, maxPrefillChunk: 1024,
                        nominalMaxSequenceLength: 16384, segmentSizeBytes: 8 << 20,
                        layerDTypes: model.kvStorageDTypes))
                let caches = backend.makeLayerCaches()
                let drafter: MuseGlimmerDFlashDrafter? =
                    useDrafter && drafterModel != nil
                    ? try MuseGlimmerDFlashDrafter(
                        target: model, model: drafterModel!, settings: .verifying(model))
                    : nil
                let engine = EngineV2(
                    model: MuseGlimmerCBv2Adapter(model),
                    layerKinds: model.cbv2LayerKinds,
                    backend: backend,
                    cacheProvider: CBv2LayerCacheBank(caches: caches),
                    schedulerConfig: .init(
                        maxConcurrentRequests: 1, maxBatchedTokensPerStep: 1024,
                        prefillChunkSize: 1024, soloPrefillStripeTokens: 1024, maxWaiting: 2,
                        enablePrefixCache: true),
                    admissionConfig: .init(watermarkFraction: 0),
                    mtpDrafter: drafter,
                    mtpConfig: CBv2MTPConfig(
                        enabled: drafter != nil, maxDraftTokens: 7, maxSpeculativeBatch: 1,
                        fixedDraftTokens: fixedDraftTokens, verificationMode: .rectangularExact,
                        maxAutomaticRectangularTokens: 16))
                func exec(_ id: UInt64, _ toks: [Int]) async throws -> [Int] {
                    let req = CBv2Request(
                        id: .init(id), promptTokens: toks, sampling: .init(temperature: 0, seed: 0),
                        maxTokens: 192)
                    var out: [Int] = []
                    for await ev in try engine.submit(req) {
                        if case .delta(_, let ts, _) = ev { out.append(contentsOf: ts) }
                    }
                    return out
                }
                let coldA = try await exec(1, pfxA)
                let warmA = try await exec(2, pfxA)
                let warmB = try await exec(3, pfxB)
                let metrics = engine.mtpMetricsSnapshot()
                await engine.shutdown()
                return (coldA, warmA, warmB, metrics)
            }
            let (tColdA, tWarmA, tWarmB, _) = try await runPrefixEngine(useDrafter: false)
            for (dfMode, fixedK) in [("fixed7", 7 as Int?), ("adaptive", nil as Int?)] {
                let (dColdA, dWarmA, dWarmB, m) = try await runPrefixEngine(
                    useDrafter: true, fixedDraftTokens: fixedK)
                let payload: [String: Any] = [
                    "kind": "parity_prefix_cache",
                    "label": label,
                    "df_mode": dfMode,
                    "thermal": thermalLabel(),
                    "prefix_a_tokens": pfxA.count,
                    "prefix_b_tokens": pfxB.count,
                    "target_warm_eq_cold": tWarmA == tColdA,
                    "dflash_cold_eq_target": dColdA == tColdA,
                    "dflash_warm_eq_target": dWarmA == tColdA,
                    "dflash_branch_eq_target": dWarmB == tWarmB,
                    "rounds": m?.rounds ?? 0,
                    "tree_rounds": m?.dynamicTreeVerificationRounds ?? 0,
                    "tree_branch_hits": m?.dynamicTreeBranchHits ?? 0,
                    "target_cold_a_sha256": tokenSHA256(tColdA),
                    "target_warm_a_sha256": tokenSHA256(tWarmA),
                    "dflash_cold_a_sha256": tokenSHA256(dColdA),
                    "dflash_warm_a_sha256": tokenSHA256(dWarmA),
                    "target_warm_b_sha256": tokenSHA256(tWarmB),
                    "dflash_warm_b_sha256": tokenSHA256(dWarmB),
                ]
                emitJSON(payload)
            }
            return
        }

        if mode == "concurrency-sweep" {
            let promptTexts = [
                "Write a Python implementation of an LRU cache using a doubly linked list and hash map, including get, put, and unit tests.",
                "Derive the quadratic formula from ax^2 + bx + c = 0 step by step, then solve 3x^2 - 7x + 2 = 0 and verify both roots.",
                "Explain how paged attention manages KV cache fragmentation across concurrent LLM inference requests.",
                "Write a Swift actor that implements a bounded async semaphore with FIFO waiter ordering and cancellation support.",
                "Compare B-trees, LSM-trees, and hash indexes for point lookups, range scans, and write amplification.",
                "Prove by induction that the sum of the first n odd positive integers equals n^2, then compute the sum for n = 25.",
                "Describe the memory hierarchy of Apple Silicon GPUs including threadgroup memory, L1/L2 caches, and unified RAM.",
                "Implement Dijkstra shortest path algorithm in Rust with a binary heap and explain its time complexity.",
            ]
            let allPrompts = try promptTexts.map {
                try renderTextPrompt($0, reasoningStrength: "medium", tokenizer: tokenizer)
            }
            let levelsStr = env["CONCURRENCY_LEVELS"] ?? "1,2,4,8"
            let levels = levelsStr.split(separator: ",").compactMap { Int($0) }
            let sweepKind = env["SWEEP_KIND"] ?? "both"
            let maxTok = Int(env["SWEEP_MAX_TOKENS"] ?? "192") ?? 192

            // Warmup once
            _ = try await runSingleRequestWithConfig(
                model: model, drafterModel: drafterModel, promptTokens: allPrompts[0],
                maxTokens: 32,
                fixedDraftTokens: nil)

            for c in levels {
                let batch = Array(allPrompts.prefix(c))
                if sweepKind == "both" || sweepKind == "target" {
                    let r = try await runConcurrentBatch(
                        model: model, drafterModel: nil, prompts: batch, maxTokens: maxTok)
                    let aggWallTokS = Double(r.totalTokens) / max(r.wallSeconds, 1e-6)
                    let aggDecodeTokS = Double(r.totalDecodeTokens) / r.decodeWallSeconds
                    let meanPerReqTokS = r.perReqTokS.reduce(0, +) / Double(max(c, 1))
                    let payload: [String: Any] = [
                        "kind": "concurrency_target",
                        "label": label,
                        "concurrency": c,
                        "thermal": thermalLabel(),
                        "wall_s": r.wallSeconds,
                        "decode_wall_s": r.decodeWallSeconds,
                        "total_tokens": r.totalTokens,
                        "agg_wall_tok_s": aggWallTokS,
                        "agg_decode_tok_s": aggDecodeTokS,
                        "mean_per_req_tok_s": meanPerReqTokS,
                        "median_ttft_s": median(r.ttfts),
                        "active_gib": gib(r.activeMemBytes),
                        "cache_gib": gib(Memory.cacheMemory),
                        "peak_gib": gib(r.peakMemBytes),
                        "footprint_gib": gib(r.footprintBytes),
                    ]
                    emitJSON(payload)
                }
                if sweepKind == "both" || sweepKind == "dflash" {
                    let r = try await runConcurrentBatch(
                        model: model, drafterModel: drafterModel, prompts: batch, maxTokens: maxTok,
                        fixedDraftTokens: nil)
                    let m = r.mtpMetrics!
                    let acc =
                        m.draftedTokens > 0 ? Double(m.acceptedTokens) / Double(m.draftedTokens) : 0
                    let emitPerRound = m.rounds > 0 ? Double(m.emittedTokens) / Double(m.rounds) : 0
                    let aggWallTokS = Double(r.totalTokens) / max(r.wallSeconds, 1e-6)
                    let aggDecodeTokS = Double(r.totalDecodeTokens) / r.decodeWallSeconds
                    let meanPerReqTokS = r.perReqTokS.reduce(0, +) / Double(max(c, 1))
                    let payload: [String: Any] = [
                        "kind": "concurrency_dflash",
                        "label": label,
                        "concurrency": c,
                        "thermal": thermalLabel(),
                        "wall_s": r.wallSeconds,
                        "decode_wall_s": r.decodeWallSeconds,
                        "total_tokens": r.totalTokens,
                        "agg_wall_tok_s": aggWallTokS,
                        "agg_decode_tok_s": aggDecodeTokS,
                        "mean_per_req_tok_s": meanPerReqTokS,
                        "median_ttft_s": median(r.ttfts),
                        "acceptance_rate": acc,
                        "mean_tokens_per_round": emitPerRound,
                        "rounds": m.rounds,
                        "rectangular_rounds": m.rectangularVerificationRounds,
                        "serial_rounds": m.serialVerificationRounds,
                        "active_gib": gib(r.activeMemBytes),
                        "cache_gib": gib(Memory.cacheMemory),
                        "peak_gib": gib(r.peakMemBytes),
                        "footprint_gib": gib(r.footprintBytes),
                    ]
                    emitJSON(payload)
                }
            }
            return
        }

        if mode == "diag-parity" {
            let codePromptStr =
                "Write a complete, well-structured Python implementation of an LRU cache using a doubly linked list and hash map, including get, put, and unit tests."
            let mathPromptStr =
                "Derive the quadratic formula from ax^2 + bx + c = 0 step by step, then solve 3x^2 - 7x + 2 = 0 and verify both roots."
            let mathGreedyStr =
                "Compute the exact value of (17^2 - 13^2) / 15 + 7 * 11. Show your steps briefly and give the final number."
            let codePrompt = try renderTextPrompt(
                codePromptStr, reasoningStrength: "medium", tokenizer: tokenizer)
            let mathPrompt = try renderTextPrompt(
                mathPromptStr, reasoningStrength: "medium", tokenizer: tokenizer)
            let mathGreedyPrompt = try renderTextPrompt(
                mathGreedyStr, reasoningStrength: "medium", tokenizer: tokenizer)
            let which = ProcessInfo.processInfo.environment["DIAG_PROMPT"] ?? "code"
            let cases: [(String, [Int])] =
                which == "all"
                ? [("code", codePrompt), ("math", mathPrompt), ("math-greedy", mathGreedyPrompt)]
                : (which == "math"
                    ? [("math", mathPrompt)]
                    : (which == "math-greedy"
                        ? [("math-greedy", mathGreedyPrompt)] : [("code", codePrompt)]))
            for (pName, pTokens) in cases {
                let targetRef = try await runSingleRequest(
                    model: model, drafterModel: nil, promptTokens: pTokens, maxTokens: 256,
                    sampling: .init(temperature: 0, seed: 0))
                let targetDec =
                    Double(max(targetRef.tokens.count - 1, 1))
                    / max(targetRef.totalSeconds - targetRef.ttft, 1e-6)
                let res = try await runSingleRequest(
                    model: model, drafterModel: drafterModel, promptTokens: pTokens, maxTokens: 256,
                    sampling: .init(temperature: 0, seed: 0))
                let parity = (res.tokens == targetRef.tokens)
                var firstDiff = -1
                for i in 0 ..< min(res.tokens.count, targetRef.tokens.count) {
                    if res.tokens[i] != targetRef.tokens[i] {
                        firstDiff = i
                        break
                    }
                }
                if firstDiff == -1 && res.tokens.count != targetRef.tokens.count {
                    firstDiff = min(res.tokens.count, targetRef.tokens.count)
                }
                let m = res.mtpMetrics!
                let acc =
                    m.draftedTokens > 0 ? Double(m.acceptedTokens) / Double(m.draftedTokens) : 0
                let dDec =
                    Double(max(res.tokens.count - 1, 1)) / max(res.totalSeconds - res.ttft, 1e-6)
                emitJSON([
                    "kind": "diag_parity",
                    "label": label,
                    "prompt_name": pName,
                    "thermal": thermalLabel(),
                    "exact_parity": parity,
                    "first_diff_idx": firstDiff,
                    "target_tok_s": targetDec,
                    "dflash_tok_s": dDec,
                    "acceptance_rate": acc,
                    "rounds": m.rounds,
                    "tree_rounds": m.dynamicTreeVerificationRounds,
                    "tree_branch_hits": m.dynamicTreeBranchHits,
                    "target_peak_gib": gib(targetRef.peakMemBytes),
                    "target_footprint_gib": gib(targetRef.footprintBytes),
                    "dflash_peak_gib": gib(res.peakMemBytes),
                    "dflash_active_gib": gib(res.activeMemBytes),
                    "dflash_cache_gib": gib(Memory.cacheMemory),
                    "dflash_footprint_gib": gib(res.footprintBytes),
                ])
            }
            return
        }

        if mode == "bench-single" {
            let codePromptStr =
                "Write a complete, well-structured Python implementation of an LRU cache using a doubly linked list and hash map, including get, put, and unit tests."
            let mathPromptStr =
                "Derive the quadratic formula from ax^2 + bx + c = 0 step by step, then solve 3x^2 - 7x + 2 = 0 and verify both roots."
            let codePrompt = try renderTextPrompt(
                codePromptStr, reasoningStrength: "medium", tokenizer: tokenizer)
            let mathPrompt = try renderTextPrompt(
                mathPromptStr, reasoningStrength: "medium", tokenizer: tokenizer)
            let prose =
                "Apple Silicon unified memory enables high-bandwidth local inference for dense and mixture-of-experts transformers. "
            let proseIds = tokenizer.encode(text: prose, addSpecialTokens: false)
            var long4096 = codePrompt
            while long4096.count < 4096 { long4096.append(contentsOf: proseIds) }
            long4096 = Array(long4096.prefix(4096))
            let short256 = Array(long4096.prefix(256))

            // Warmup short decode
            _ = try await runSingleRequest(
                model: model, drafterModel: nil, promptTokens: short256, maxTokens: 32)
            // 1. Target decode
            let dec = try await runSingleRequest(
                model: model, drafterModel: nil, promptTokens: short256, maxTokens: 264)
            let w = 32
            let mTok = dec.stamps.count - 1 - w
            let decTps = Double(mTok) / (dec.stamps[dec.stamps.count - 1] - dec.stamps[w])
            emitJSON([
                "kind": "single_target_decode",
                "label": label,
                "thermal": thermalLabel(),
                "decode_tok_s": decTps,
                "ttft_s": dec.ttft,
                "active_gib": gib(dec.activeMemBytes),
                "cache_gib": gib(Memory.cacheMemory),
                "peak_gib": gib(dec.peakMemBytes),
                "footprint_gib": gib(dec.footprintBytes),
            ])
            // 2. 4096 prefill
            let pref = try await runSingleRequest(
                model: model, drafterModel: nil, promptTokens: long4096, maxTokens: 4)
            emitJSON([
                "kind": "single_prefill_4096",
                "label": label,
                "thermal": thermalLabel(),
                "prefill_tok_s": Double(long4096.count) / pref.ttft,
                "ttft_s": pref.ttft,
                "active_gib": gib(pref.activeMemBytes),
                "cache_gib": gib(Memory.cacheMemory),
                "peak_gib": gib(pref.peakMemBytes),
                "footprint_gib": gib(pref.footprintBytes),
            ])
            // 3. DFlash code + math
            for (pName, pTokens) in [("code", codePrompt), ("math", mathPrompt)] {
                let targetRef = try await runSingleRequest(
                    model: model, drafterModel: nil, promptTokens: pTokens, maxTokens: 256,
                    sampling: .init(temperature: 0, seed: 0))
                let targetDec =
                    Double(max(targetRef.tokens.count - 1, 1))
                    / max(targetRef.totalSeconds - targetRef.ttft, 1e-6)
                _ = try await runSingleRequest(
                    model: model, drafterModel: drafterModel, promptTokens: pTokens, maxTokens: 32,
                    sampling: .init(temperature: 0, seed: 0))
                let res = try await runSingleRequest(
                    model: model, drafterModel: drafterModel, promptTokens: pTokens, maxTokens: 256,
                    sampling: .init(temperature: 0, seed: 0))
                let parity = (res.tokens == targetRef.tokens)
                let m = res.mtpMetrics!
                let acc =
                    m.draftedTokens > 0 ? Double(m.acceptedTokens) / Double(m.draftedTokens) : 0
                let emitPerRound = m.rounds > 0 ? Double(m.emittedTokens) / Double(m.rounds) : 0
                let dTps =
                    Double(max(res.tokens.count - 1, 1)) / max(res.totalSeconds - res.ttft, 1e-6)
                emitJSON([
                    "kind": "single_dflash",
                    "label": label,
                    "prompt_name": pName,
                    "thermal": thermalLabel(),
                    "exact_parity": parity,
                    "target_tok_s": targetDec,
                    "dflash_tok_s": dTps,
                    "speedup": dTps / max(targetDec, 1e-6),
                    "ttft_s": res.ttft,
                    "acceptance_rate": acc,
                    "mean_tokens_per_round": emitPerRound,
                    "rounds": m.rounds,
                    "tree_rounds": m.dynamicTreeVerificationRounds,
                    "tree_branch_hits": m.dynamicTreeBranchHits,
                    "active_gib": gib(res.activeMemBytes),
                    "cache_gib": gib(Memory.cacheMemory),
                    "peak_gib": gib(res.peakMemBytes),
                    "footprint_gib": gib(res.footprintBytes),
                ])
            }
            return
        }

        if mode == "bench" {
            let codePromptStr =
                "Write a complete, well-structured Python implementation of an LRU cache using a doubly linked list and hash map, including get, put, and unit tests."
            let mathPromptStr =
                "Derive the quadratic formula from ax^2 + bx + c = 0 step by step, then solve 3x^2 - 7x + 2 = 0 and verify both roots."
            let codePrompt = try renderTextPrompt(
                codePromptStr, reasoningStrength: "medium", tokenizer: tokenizer)
            let mathPrompt = try renderTextPrompt(
                mathPromptStr, reasoningStrength: "medium", tokenizer: tokenizer)

            let prose =
                "Apple Silicon unified memory enables high-bandwidth local inference for dense and mixture-of-experts transformers. "
            let proseIds = tokenizer.encode(text: prose, addSpecialTokens: false)
            var long4096 = codePrompt
            while long4096.count < 4096 { long4096.append(contentsOf: proseIds) }
            long4096 = Array(long4096.prefix(4096))
            let short256 = Array(long4096.prefix(256))

            // 1. Target-only short-prompt decode (warmup + 3 trials)
            let _ = try await runSingleRequest(
                model: model, drafterModel: nil, promptTokens: short256, maxTokens: 64)
            var decRates: [Double] = []
            var decTTFTs: [Double] = []
            var decPeaks: [Double] = []
            var decFootprints: [Double] = []
            for trial in 0 ..< 3 {
                let res = try await runSingleRequest(
                    model: model, drafterModel: nil, promptTokens: short256, maxTokens: 264)
                let warmup = 32
                let measured = res.stamps.count - 1 - warmup
                let sec = res.stamps[res.stamps.count - 1] - res.stamps[warmup]
                let tps = Double(measured) / sec
                decRates.append(tps)
                decTTFTs.append(res.ttft)
                decPeaks.append(gib(res.peakMemBytes))
                decFootprints.append(gib(res.footprintBytes))
                emitJSON([
                    "kind": "bench_target_decode_trial",
                    "label": label,
                    "trial": trial,
                    "prompt_tokens": short256.count,
                    "measured_tokens": measured,
                    "decode_tok_s": tps,
                    "ttft_s": res.ttft,
                    "active_gib": gib(res.activeMemBytes),
                    "peak_gib": gib(res.peakMemBytes),
                    "footprint_gib": gib(res.footprintBytes),
                ])
            }
            emitJSON([
                "kind": "bench_target_decode_summary",
                "label": label,
                "median_decode_tok_s": median(decRates),
                "median_ttft_s": median(decTTFTs),
                "max_peak_gib": decPeaks.max() ?? 0,
                "max_footprint_gib": decFootprints.max() ?? 0,
            ])

            // 2. Long-prompt prefill (4096 tokens, chunk=1024, warmup + 3 trials)
            let _ = try await runSingleRequest(
                model: model, drafterModel: nil, promptTokens: long4096, maxTokens: 4)
            var prefRates: [Double] = []
            var prefTTFTs: [Double] = []
            var prefPeaks: [Double] = []
            for trial in 0 ..< 3 {
                let res = try await runSingleRequest(
                    model: model, drafterModel: nil, promptTokens: long4096, maxTokens: 4)
                let pps = Double(long4096.count) / res.ttft
                prefRates.append(pps)
                prefTTFTs.append(res.ttft)
                prefPeaks.append(gib(res.peakMemBytes))
                emitJSON([
                    "kind": "bench_prefill_4096_trial",
                    "label": label,
                    "trial": trial,
                    "prompt_tokens": long4096.count,
                    "ttft_s": res.ttft,
                    "prefill_tok_s": pps,
                    "peak_gib": gib(res.peakMemBytes),
                    "footprint_gib": gib(res.footprintBytes),
                ])
            }
            emitJSON([
                "kind": "bench_prefill_4096_summary",
                "label": label,
                "median_prefill_tok_s": median(prefRates),
                "median_ttft_s": median(prefTTFTs),
                "max_peak_gib": prefPeaks.max() ?? 0,
            ])

            // 3. DFlash speculative decode (code + math prompts, 256 tokens, warmup + 3 trials each)
            for (pName, pTokens) in [("code", codePrompt), ("math", mathPrompt)] {
                let targetRef = try await runSingleRequest(
                    model: model, drafterModel: nil, promptTokens: pTokens, maxTokens: 256,
                    sampling: .init(temperature: 0, seed: 0))
                let targetDec =
                    Double(max(targetRef.tokens.count - 1, 1))
                    / max(targetRef.totalSeconds - targetRef.ttft, 1e-6)
                let _ = try await runSingleRequest(
                    model: model, drafterModel: drafterModel, promptTokens: pTokens, maxTokens: 64,
                    sampling: .init(temperature: 0, seed: 0))
                var dRates: [Double] = []
                var dTTFTs: [Double] = []
                var dPeaks: [Double] = []
                var accRates: [Double] = []
                var meanEmits: [Double] = []
                var allParity = true
                for trial in 0 ..< 3 {
                    let res = try await runSingleRequest(
                        model: model, drafterModel: drafterModel, promptTokens: pTokens,
                        maxTokens: 256, sampling: .init(temperature: 0, seed: 0))
                    let parity = (res.tokens == targetRef.tokens)
                    if !parity { allParity = false }
                    let m = res.mtpMetrics!
                    let acc =
                        m.draftedTokens > 0
                        ? Double(m.acceptedTokens) / Double(m.draftedTokens) : 0
                    let emitPerRound =
                        m.rounds > 0 ? Double(m.emittedTokens) / Double(m.rounds) : 0
                    let tps =
                        Double(max(res.tokens.count - 1, 1))
                        / max(res.totalSeconds - res.ttft, 1e-6)
                    dRates.append(tps)
                    dTTFTs.append(res.ttft)
                    dPeaks.append(gib(res.peakMemBytes))
                    accRates.append(acc)
                    meanEmits.append(emitPerRound)
                    emitJSON([
                        "kind": "bench_dflash_trial",
                        "label": label,
                        "prompt_name": pName,
                        "trial": trial,
                        "tokens": res.tokens.count,
                        "exact_parity": parity,
                        "dflash_tok_s": tps,
                        "target_tok_s": targetDec,
                        "ttft_s": res.ttft,
                        "acceptance_rate": acc,
                        "mean_tokens_per_round": emitPerRound,
                        "rounds": m.rounds,
                        "rectangular_rounds": m.rectangularVerificationRounds,
                        "serial_rounds": m.serialVerificationRounds,
                        "tree_rounds": m.dynamicTreeVerificationRounds,
                        "tree_branch_hits": m.dynamicTreeBranchHits,
                        "peak_gib": gib(res.peakMemBytes),
                        "footprint_gib": gib(res.footprintBytes),
                    ])
                }
                emitJSON([
                    "kind": "bench_dflash_summary",
                    "label": label,
                    "prompt_name": pName,
                    "exact_parity": allParity,
                    "target_tok_s": targetDec,
                    "median_dflash_tok_s": median(dRates),
                    "speedup_vs_target": median(dRates) / max(targetDec, 1e-6),
                    "median_ttft_s": median(dTTFTs),
                    "median_acceptance_rate": median(accRates),
                    "median_tokens_per_round": median(meanEmits),
                    "max_peak_gib": dPeaks.max() ?? 0,
                ])
            }
        }
    }
}
