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

// MARK: - Process & Telemetry Helpers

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

func parseTruthyEnv(_ raw: String?) -> Bool {
    guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
        !trimmed.isEmpty
    else { return false }
    return trimmed == "1" || trimmed == "true" || trimmed == "yes" || trimmed == "on"
}

func elapsedSeconds(since start: ContinuousClock.Instant) -> Double {
    let duration = start.duration(to: ContinuousClock.now)
    return Double(duration.components.seconds) + Double(duration.components.attoseconds) * 1e-18
}

func waitForNominalThermalIfRequested(env: [String: String]) async {
    guard parseTruthyEnv(env["REQUIRE_NOMINAL_THERMAL"]) else { return }
    let maxWaitSeconds = max(0, Int(env["THERMAL_MAX_WAIT_SECONDS"] ?? "180") ?? 180)
    let deadline = ContinuousClock.now.advanced(by: .seconds(maxWaitSeconds))
    while ProcessInfo.processInfo.thermalState != .nominal && ContinuousClock.now < deadline {
        try? await Task.sleep(for: .seconds(2))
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

struct LogprobBitRecord: Equatable, Sendable {
    let token: Int
    let logprobBits: UInt32
    let topTokens: [Int]
    let topBits: [UInt32]

    init(_ value: CBv2TokenLogprob) {
        self.token = value.token
        self.logprobBits = value.logprob.bitPattern
        self.topTokens = value.topLogprobs.map(\.token)
        self.topBits = value.topLogprobs.map(\.logprob.bitPattern)
    }

    var canonicalString: String {
        let top = zip(topTokens, topBits).map { "\($0):\($1)" }.joined(separator: ";")
        return "\(token):\(logprobBits)[\(top)]"
    }
}

func logprobsSHA256(_ records: [LogprobBitRecord]) -> String {
    let joined = records.map(\.canonicalString).joined(separator: "|")
    let digest = SHA256.hash(data: Data(joined.utf8))
    return digest.map { String(format: "%02x", $0) }.joined()
}

func firstDiffIndex(_ a: [Int], _ b: [Int]) -> Int {
    for i in 0 ..< min(a.count, b.count) where a[i] != b[i] {
        return i
    }
    return a.count == b.count ? -1 : min(a.count, b.count)
}

func emitJSON(_ dict: [String: Any]) {
    do {
        let data = try JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys])
        guard let str = String(data: data, encoding: .utf8) else {
            fputs("Error: failed to encode JSON result as UTF-8.\n", stderr)
            Foundation.exit(1)
        }
        print("JSON_RESULT: \(str)")
        fflush(stdout)
    } catch {
        fputs("Error: failed to serialize JSON result: \(error)\n", stderr)
        Foundation.exit(1)
    }
}

func activeInklingEnvSnapshot(_ env: [String: String]) -> [String: String] {
    var out: [String: String] = [:]
    for (k, v) in env
    where k != "INKLING2_MODEL_DIR"
        && (k.hasPrefix("DARKBLOOM_INKLING2_")
            || k.hasPrefix("DARKBLOOM_PREWARM_")
            || k.hasPrefix("INKLING2_")
            || k.hasPrefix("INK2_")
            || k == "DARKBLOOM_TTFT_SHAPE_WARMUP"
            || k == "DARKBLOOM_CBV2_PAGED_PTOK_TARGET"
            || k == "DARKBLOOM_CERTIFIED_TOKENS")
    {
        out[k] = v
    }
    return out
}

func computeDecodeTokS(stamps: [Double], warmSkipLimit: Int = 32) -> Double {
    guard stamps.count >= 2 else { return 0.0 }
    let warmSkip = min(warmSkipLimit, max(0, stamps.count - 2))
    let measuredToks = stamps.count - 1 - warmSkip
    let elapsed = stamps[stamps.count - 1] - stamps[warmSkip]
    guard measuredToks > 0, elapsed > 0 else { return 0.0 }
    return Double(measuredToks) / elapsed
}

func safeRate(count: Int, seconds: Double) -> Double {
    guard count > 0, seconds > 0 else { return 0.0 }
    return Double(count) / seconds
}

// MARK: - Synthetic Proof Images (Vision-Mixed Parity)

enum ProofImages {
    static let receiptLines = [
        "FERN & FOUNDRY MARKET",
        "2026-12-15",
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
        ("red", 0.86, 0.1, 0.1),
        ("green", 0.1, 0.62, 0.2),
        ("blue", 0.1, 0.25, 0.86),
        ("yellow", 0.96, 0.84, 0.1),
    ]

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
}

// MARK: - In-Memory Complete Checkpoint Prefix Store

final class BenchCompleteCheckpointStore: CBv2CompletePrefixCache, @unchecked Sendable {
    struct Chunk: Sendable {
        let tensor: Int
        let offset: Int
        let bytes: Data
    }
    struct Archive: Sendable {
        let manifest: CBv2CompleteCheckpointManifest
        let chunks: [Chunk]
    }

    let identity = CBv2CompleteCheckpointIdentity(
        modelAggregateHash: "inkling2-parity-bench",
        promptContractID: "inkling2-parity-bench-v1",
        buildID: "inkling2-parity-bench",
        numericsFingerprint: "native-bf16")

    private let lock = NSLock()
    private let queue = DispatchQueue(label: "inkling2.parity-bench.prefix-store")
    private var archives: [Archive] = []
    private var tickets: [CBv2RequestID: CBv2StagedCompleteCheckpoint] = [:]
    private var consumedReceipts: Set<CBv2RequestID> = []
    private var closed = false
    let segmentBytes: Int

    init(segmentBytes: Int = 1 << 20) {
        self.segmentBytes = segmentBytes
    }

    var savedCount: Int {
        lock.withLock { archives.count }
    }

    func wasConsumed(receiptID: CBv2RequestID) -> Bool {
        lock.withLock { consumedReceipts.contains(receiptID) }
    }

    func acceptsCheckpoint(position: Int, packedBytes: Int) -> Bool {
        true
    }

    func takeStaged(
        requestID: CBv2RequestID, tokens: [Int], cacheSalt: String?, maximumSequenceLength: Int
    ) -> CBv2StagedCompleteCheckpoint? {
        lock.withLock {
            guard let staged = tickets.removeValue(forKey: requestID) else { return nil }
            consumedReceipts.insert(requestID)
            return staged
        }
    }

    func stage(engine: EngineV2, request: CBv2Request) throws -> Bool {
        guard let receipt = request.prefixCacheReceiptID else { return false }
        let matching = lock.withLock {
            archives.filter {
                $0.manifest.cacheSalt == request.checkpointCacheSalt
                    && $0.manifest.position < request.promptTokens.count
                    && $0.manifest.prefixTokens.elementsEqual(
                        request.promptTokens.prefix($0.manifest.position))
            }.max { $0.manifest.position < $1.manifest.position }
        }
        guard let matching else { return false }
        let plan = try engine.planCompleteCheckpointImport(
            manifest: matching.manifest, request: request)
        let sink = try plan.allocate {}
        defer { sink.close() }
        for chunk in matching.chunks {
            try sink.appendSegment(
                tensorIndex: chunk.tensor, byteOffset: chunk.offset, data: chunk.bytes)
        }
        let ready = try sink.finish()
        lock.withLock { tickets[receipt] = ready }
        return true
    }

    func donate(
        _ source: CBv2CompleteCheckpointExport, requestID: CBv2RequestID?, tokens: [Int],
        cacheSalt: String?, completion: @escaping @Sendable ([Int]) -> Void
    ) {
        queue.async { [self, source] in
            let cancelled = lock.withLock { closed }
            guard !cancelled else {
                source.close()
                completion([])
                return
            }
            do {
                var chunks: [Chunk] = []
                for (index, tensor) in source.manifest.tensors.enumerated() {
                    var offset = 0
                    while offset < tensor.byteCount {
                        let data = try source.readSegment(
                            tensorIndex: index, byteOffset: offset, maximumBytes: segmentBytes)
                        chunks.append(.init(tensor: index, offset: offset, bytes: data))
                        offset += data.count
                    }
                }
                let manifest = try JSONDecoder().decode(
                    CBv2CompleteCheckpointManifest.self,
                    from: JSONEncoder().encode(source.manifest))
                let position = manifest.position
                source.close()
                let committed = lock.withLock { () -> Bool in
                    guard !closed else { return false }
                    archives.append(.init(manifest: manifest, chunks: chunks))
                    return true
                }
                completion(committed ? [position] : [])
            } catch {
                source.close()
                completion([])
            }
        }
    }

    func drainDonations() {
        queue.sync {}
    }

    func close() {
        let old = lock.withLock { () -> [CBv2StagedCompleteCheckpoint] in
            closed = true
            let values = Array(tickets.values)
            tickets.removeAll()
            return values
        }
        for staged in old { staged.close() }
    }
}

// MARK: - Engine Execution Helpers

enum StreamTerminationError: Error, Equatable, CustomStringConvertible {
    case missingFinishEvent(context: String)
    case unexpectedFinishReason(context: String, reason: CBv2FinishReason)

    var description: String {
        switch self {
        case .missingFinishEvent(let context):
            return "Error: \(context) stream ended without a .finished event."
        case .unexpectedFinishReason(let context, let reason):
            return "Error: \(context) terminated unsuccessfully with finish reason \(reason)."
        }
    }
}

struct CollectedEventStream: Sendable {
    let tokens: [Int]
    let logprobs: [LogprobBitRecord]
    let stamps: [Double]
    let finishReason: CBv2FinishReason
}

func validateSuccessfulFinishReason(
    _ finishReason: CBv2FinishReason?, context: String
) throws -> CBv2FinishReason {
    guard let reason = finishReason else {
        throw StreamTerminationError.missingFinishEvent(context: context)
    }
    switch reason {
    case .stop, .length:
        return reason
    case .cancelled, .error, .terminal:
        throw StreamTerminationError.unexpectedFinishReason(context: context, reason: reason)
    }
}

func collectVerifiedEventStream(
    _ stream: AsyncStream<CBv2Event>,
    start: ContinuousClock.Instant,
    context: String,
    captureLogprobs: Bool = false
) async throws -> CollectedEventStream {
    var tokens: [Int] = []
    var logprobs: [LogprobBitRecord] = []
    var stamps: [Double] = []
    var finishReason: CBv2FinishReason?
    for await event in stream {
        switch event {
        case .delta(_, let newTokens, let newLogprobs):
            let now = elapsedSeconds(since: start)
            for t in newTokens {
                stamps.append(now)
                tokens.append(t)
            }
            if captureLogprobs, let newLogprobs {
                logprobs.append(contentsOf: newLogprobs.map(LogprobBitRecord.init))
            }
        case .finished(let reason, _):
            finishReason = reason
        }
    }
    let verified = try validateSuccessfulFinishReason(finishReason, context: context)
    return CollectedEventStream(
        tokens: tokens,
        logprobs: logprobs,
        stamps: stamps,
        finishReason: verified)
}

struct RunResult {
    let tokens: [Int]
    let logprobs: [LogprobBitRecord]
    let stamps: [Double]
    let ttft: Double
    let totalSeconds: Double
    let finishReason: CBv2FinishReason
    let mtpMetrics: CBv2MTPMetrics?
    let peakMemBytes: Int
    let activeMemBytes: Int
    let footprintBytes: Int

    var decodeTokS: Double {
        guard tokens.count >= 2 else { return 0.0 }
        let elapsed = totalSeconds - ttft
        guard elapsed > 0 else { return 0.0 }
        return Double(tokens.count - 1) / elapsed
    }
}

func makeInklingEngine(
    model: Inkling2VLM,
    drafter: Inkling2DSparkDrafter?,
    maxConcurrent: Int,
    chunk: Int = 2048,
    maxSequence: Int = 16_384,
    capacityBytes: Int = 4 << 30,
    segmentBytes: Int = 64 << 20,
    fixedDraftTokens: Int? = nil,
    logprobSpeculation: Bool = false,
    prefixStore: BenchCompleteCheckpointStore? = nil
) throws -> EngineV2 {
    let kinds = model.cbv2LayerKinds
    let layerDTypes = Array(repeating: DType.bfloat16, count: kinds.count)
    let paged = try PagedKVBackend(
        layerKinds: kinds,
        config: .init(
            capacityBytes: capacityBytes,
            dtype: .bfloat16,
            maxPrefillChunk: chunk,
            nominalMaxSequenceLength: maxSequence,
            segmentSizeBytes: segmentBytes,
            layerDTypes: layerDTypes))
    let storage = paged.makeLayerCaches()
    let caches = model.newCacheV2 { index, _ in storage[index] }

    var mtpConfig = CBv2MTPConfig()
    if drafter != nil {
        mtpConfig = Inkling2DSparkDrafter.defaultMTPConfig(adaptive: fixedDraftTokens == nil)
        mtpConfig.maxSpeculativeBatch = max(8, maxConcurrent)
        mtpConfig.maxAutomaticRectangularTokens = max(64, maxConcurrent * 8)
        mtpConfig.logprobSpeculation = logprobSpeculation
        if let fixed = fixedDraftTokens {
            mtpConfig.fixedDraftTokens = fixed
        }
    }

    return EngineV2(
        model: CBv2SteppableLanguageModelAdapter(model),
        layerKinds: kinds,
        backend: paged,
        cacheProvider: CBv2LayerCacheBank(caches: caches, permitsCausalMedia: true),
        sampler: CBv2DefaultSampler(fallbackSeed: 0),
        schedulerConfig: .init(
            maxConcurrentRequests: maxConcurrent,
            maxBatchedTokensPerStep: max(chunk, maxConcurrent * 16),
            prefillChunkSize: chunk,
            soloPrefillStripeTokens: chunk,
            maxWaiting: max(4, maxConcurrent * 2),
            enablePrefixCache: prefixStore != nil),
        admissionConfig: .init(watermarkFraction: 0),
        completePrefixCache: prefixStore,
        completeCheckpointKVDTypes: prefixStore == nil ? nil : layerDTypes,
        mtpDrafter: drafter,
        mtpConfig: mtpConfig)
}

func runSingleRequest(
    model: Inkling2VLM,
    drafter: Inkling2DSparkDrafter?,
    promptTokens: [Int],
    maxTokens: Int,
    sampling: CBv2SamplingParams = .init(temperature: 0, seed: 0),
    stopTokens: Set<Int> = [],
    chunk: Int = 2048,
    maxSequence: Int = 16_384,
    capacityBytes: Int = 4 << 30,
    fixedDraftTokens: Int? = nil,
    logprobSpeculation: Bool = false,
    multimodal: CBv2MultimodalInput? = nil
) async throws -> RunResult {
    let engine = try makeInklingEngine(
        model: model,
        drafter: drafter,
        maxConcurrent: 1,
        chunk: chunk,
        maxSequence: maxSequence,
        capacityBytes: capacityBytes,
        fixedDraftTokens: fixedDraftTokens,
        logprobSpeculation: logprobSpeculation)

    var request = CBv2Request(
        id: .init(1),
        promptTokens: promptTokens,
        sampling: sampling,
        maxTokens: maxTokens,
        prefixCacheEnabled: false,
        multimodal: multimodal)
    request.stopTokens = stopTokens

    Memory.peakMemory = 0
    let start = ContinuousClock.now
    let collected: CollectedEventStream
    do {
        let stream = try engine.submit(request)
        collected = try await collectVerifiedEventStream(
            stream,
            start: start,
            context: "single_request(\(drafter == nil ? "target" : "dspark"))",
            captureLogprobs: true)
    } catch {
        await engine.shutdown()
        throw error
    }
    let totalSeconds = elapsedSeconds(since: start)
    let metrics = engine.mtpMetricsSnapshot()
    let peak = Memory.peakMemory
    let active = Memory.activeMemory
    let footprint = physFootprintBytes()
    await engine.shutdown()
    return RunResult(
        tokens: collected.tokens,
        logprobs: collected.logprobs,
        stamps: collected.stamps,
        ttft: collected.stamps.first ?? totalSeconds,
        totalSeconds: totalSeconds,
        finishReason: collected.finishReason,
        mtpMetrics: metrics,
        peakMemBytes: peak,
        activeMemBytes: active,
        footprintBytes: footprint)
}

struct ConcurrentReqStat: Sendable, Equatable {
    let index: Int
    let tokens: [Int]
    let firstStamp: Double
    let lastStamp: Double
}

func orderConcurrentReqStats(_ stats: [ConcurrentReqStat]) -> [ConcurrentReqStat] {
    stats.sorted { $0.index < $1.index }
}

struct ConcurrentBatchResult {
    let wallSeconds: Double
    let decodeWallSeconds: Double
    let totalTokens: Int
    let totalDecodeTokens: Int
    let perReqTokens: [[Int]]
    let perReqTokS: [Double]
    let ttfts: [Double]
    let mtpMetrics: CBv2MTPMetrics?
    let peakMemBytes: Int
    let activeMemBytes: Int
    let footprintBytes: Int
}

func runConcurrentBatch(
    model: Inkling2VLM,
    drafter: Inkling2DSparkDrafter?,
    prompts: [[Int]],
    maxTokens: Int,
    fixedDraftTokens: Int? = nil,
    chunk: Int = 2048,
    capacityBytes: Int = 8 << 30
) async throws -> ConcurrentBatchResult {
    let c = prompts.count
    let engine = try makeInklingEngine(
        model: model,
        drafter: drafter,
        maxConcurrent: c,
        chunk: chunk,
        maxSequence: 16_384,
        capacityBytes: capacityBytes,
        fixedDraftTokens: fixedDraftTokens)

    Memory.peakMemory = 0
    let start = ContinuousClock.now
    var streams: [AsyncStream<CBv2Event>] = []
    do {
        for (idx, prompt) in prompts.enumerated() {
            let req = CBv2Request(
                id: .init(UInt64(idx + 1)),
                promptTokens: prompt,
                sampling: .init(temperature: 0, seed: 0),
                maxTokens: maxTokens,
                prefixCacheEnabled: false)
            streams.append(try engine.submit(req))
        }
    } catch {
        await engine.shutdown()
        throw error
    }

    let roleLabel = drafter == nil ? "target" : "dspark"
    let rawStats: [ConcurrentReqStat]
    do {
        rawStats = try await withThrowingTaskGroup(of: ConcurrentReqStat.self) { group in
            for (idx, stream) in streams.enumerated() {
                group.addTask {
                    let collected = try await collectVerifiedEventStream(
                        stream,
                        start: start,
                        context: "concurrent_batch(\(roleLabel),c=\(c),req=\(idx + 1))")
                    let first = collected.stamps.first ?? 0.0
                    let last = collected.stamps.last ?? first
                    return ConcurrentReqStat(
                        index: idx, tokens: collected.tokens, firstStamp: first, lastStamp: last)
                }
            }
            var out: [ConcurrentReqStat] = []
            for try await s in group { out.append(s) }
            return out
        }
    } catch {
        await engine.shutdown()
        throw error
    }
    let stats = orderConcurrentReqStats(rawStats)
    let wall = elapsedSeconds(since: start)
    let minFirst = stats.map(\.firstStamp).min() ?? 0
    let maxLast = stats.map(\.lastStamp).max() ?? wall
    let decodeWall = max(maxLast - minFirst, 0.0)
    let perReqTokens = stats.map(\.tokens)
    let totalTokens = stats.reduce(0) { $0 + $1.tokens.count }
    let totalDecodeTokens = stats.reduce(0) { $0 + max($1.tokens.count - 1, 0) }
    let perReqTokS = stats.map { s -> Double in
        safeRate(count: max(s.tokens.count - 1, 0), seconds: s.lastStamp - s.firstStamp)
    }
    let ttfts = stats.map(\.firstStamp)
    let metrics = engine.mtpMetricsSnapshot()
    let peak = Memory.peakMemory
    let active = Memory.activeMemory
    let footprint = physFootprintBytes()
    await engine.shutdown()
    return ConcurrentBatchResult(
        wallSeconds: wall,
        decodeWallSeconds: decodeWall,
        totalTokens: totalTokens,
        totalDecodeTokens: totalDecodeTokens,
        perReqTokens: perReqTokens,
        perReqTokS: perReqTokS,
        ttfts: ttfts,
        mtpMetrics: metrics,
        peakMemBytes: peak,
        activeMemBytes: active,
        footprintBytes: footprint)
}

func renderTextPrompt(_ text: String, tokenizer: any MLXLMCommon.Tokenizer) throws -> [Int] {
    let messages: [[String: any Sendable]] = [
        ["role": "user", "content": text]
    ]
    do {
        return try tokenizer.applyChatTemplate(messages: messages)
    } catch {
        fputs(
            "Warning: applyChatTemplate failed (\(error)); falling back to tokenizer.encode.\n",
            stderr)
        return tokenizer.encode(text: text, addSpecialTokens: true)
    }
}

func makeRepeatedPrompt(base: [Int], filler: [Int], targetLength: Int) -> [Int] {
    var out = base
    while out.count < targetLength {
        out.append(contentsOf: filler)
    }
    return Array(out.prefix(targetLength))
}

func prepareVisionPrompt(
    model: Inkling2VLM,
    processor: Inkling2Processor,
    image: CIImage,
    question: String
) async throws -> (tokens: [Int], multimodal: CBv2MultimodalInput) {
    let input = UserInput(
        chat: [.user(question, images: [.ciImage(image)])])
    let prepared = try await processor.prepare(input: input)
    let tokens = prepared.text.tokens.asType(.int32).asArray(Int32.self).map(Int.init)
    guard let img = prepared.image else {
        throw NSError(
            domain: "Inkling2ParityBench", code: 2,
            userInfo: [NSLocalizedDescriptionKey: "Inkling2Processor returned nil image"])
    }
    let features = try model.perImageVisionFeatures(pixels: img.pixels, frames: img.frames)
    eval(features)
    let placeholder = model.imagePlaceholderTokenId
    guard let start = tokens.firstIndex(of: placeholder) else {
        throw NSError(
            domain: "Inkling2ParityBench", code: 3,
            userInfo: [
                NSLocalizedDescriptionKey:
                    "Image placeholder token \(placeholder) missing from prepared prompt"
            ])
    }
    let span = CBv2ImageSpan(tokenOffset: start, length: features[0].dim(1))
    let multimodal = CBv2MultimodalInput(spans: [span], attention: .causal) {
        [features[0][0]]
    }
    return (tokens, multimodal)
}

// MARK: - CLI Entry Point

@main
struct Inkling2ParityBench {
    static let standardPrompts: [(name: String, text: String)] = [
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
            "Explain how paged attention and sliding-window KV caches cooperate in hybrid recurrent-attention language models."
        ),
    ]

    static let concurrencyPrompts: [String] = [
        "Write a Python implementation of an LRU cache using a doubly linked list and hash map, including get, put, and unit tests.",
        "Derive the quadratic formula from ax^2 + bx + c = 0 step by step, then solve 3x^2 - 7x + 2 = 0 and verify both roots.",
        "Explain how paged attention manages KV cache fragmentation across concurrent LLM inference requests.",
        "Write a Swift actor that implements a bounded async semaphore with FIFO waiter ordering and cancellation support.",
        "Compare B-trees, LSM-trees, and hash indexes for point lookups, range scans, and write amplification.",
        "Prove by induction that the sum of the first n odd positive integers equals n^2, then compute the sum for n = 25.",
        "Describe the memory hierarchy of Apple Silicon GPUs including threadgroup memory, L1/L2 caches, and unified RAM.",
        "Implement Dijkstra shortest path algorithm in Rust with a binary heap and explain its time complexity.",
    ]

    struct CLIOptions: Equatable {
        let mode: String
        let modelDir: String?
        let noDrafter: Bool
        let helpRequested: Bool
        let selfTestRequested: Bool
    }

    enum SweepKind: String, Equatable {
        case both
        case target
        case dspark
    }

    struct ConcurrencySuiteConfig: Equatable {
        let levels: [Int]
        let sweepKind: SweepKind
        let maxTokens: Int
    }

    enum CLIParseError: Error, Equatable, CustomStringConvertible {
        case missingFlagValue(String)
        case unknownFlag(String)
        case unexpectedPositional(String)
        case invalidBenchChunk(String)
        case invalidConcurrencyLevels(String)
        case invalidSweepKind(String)
        case invalidSweepMaxTokens(String)
        case drafterRequiredForConcurrencySuite(String)

        var description: String {
            switch self {
            case .missingFlagValue(let flag):
                return "Error: \(flag) requires a value."
            case .unknownFlag(let flag):
                return "Error: unknown flag '\(flag)'."
            case .unexpectedPositional(let arg):
                return "Error: unexpected positional argument '\(arg)'."
            case .invalidBenchChunk(let raw):
                return "Error: INKLING2_BENCH_CHUNK must be a positive integer (got '\(raw)')."
            case .invalidConcurrencyLevels(let raw):
                return
                    "Error: CONCURRENCY_LEVELS must be a non-empty comma-separated list of positive integers (got '\(raw)')."
            case .invalidSweepKind(let raw):
                return
                    "Error: SWEEP_KIND must be one of 'both', 'target', or 'dspark' (got '\(raw)')."
            case .invalidSweepMaxTokens(let raw):
                return "Error: SWEEP_MAX_TOKENS must be a positive integer (got '\(raw)')."
            case .drafterRequiredForConcurrencySuite(let kind):
                return
                    "Error: concurrency-suite with SWEEP_KIND=\(kind) requires the inline DSpark drafter (unset --no-drafter / INKLING2_NO_DRAFTER, or set SWEEP_KIND=target)."
            }
        }
    }

    struct SpeculationActivity {
        let active: Bool
        let rounds: Int
        let draftedTokens: Int
        let acceptedTokens: Int
        let emittedTokens: Int
        let rectangularRounds: Int
        let serialRounds: Int
        let prefoldWindows: Int

        var acceptanceRate: Double {
            draftedTokens > 0 ? Double(acceptedTokens) / Double(draftedTokens) : 0.0
        }

        var meanTokensPerRound: Double {
            rounds > 0 ? Double(emittedTokens) / Double(rounds) : 0.0
        }

        init(_ metrics: CBv2MTPMetrics?) {
            if let m = metrics {
                self.rounds = m.rounds
                self.draftedTokens = m.draftedTokens
                self.acceptedTokens = m.acceptedTokens
                self.emittedTokens = m.emittedTokens
                self.rectangularRounds = m.rectangularVerificationRounds
                self.serialRounds = m.serialVerificationRounds
                self.prefoldWindows = m.prefoldWindows
                self.active = m.draftedTokens > 0 && m.rounds > 0
            } else {
                self.rounds = 0
                self.draftedTokens = 0
                self.acceptedTokens = 0
                self.emittedTokens = 0
                self.rectangularRounds = 0
                self.serialRounds = 0
                self.prefoldWindows = 0
                self.active = false
            }
        }
    }

    struct ConcurrencyParityOutcome: Equatable {
        let concurrency: Int
        let requestCountMatched: Bool
        let exactParity: Bool
        let matchedRequests: Int
        let perRequestExact: [Bool]
        let firstDiffIndices: [Int]
        let targetSHA256s: [String]
        let dsparkSHA256s: [String]
        let speculationActive: Bool
    }

    static func evaluateConcurrencyParity(
        concurrency: Int,
        targetTokens: [[Int]],
        dsparkTokens: [[Int]],
        metrics: CBv2MTPMetrics?
    ) -> ConcurrencyParityOutcome {
        let countMatched = targetTokens.count == concurrency && dsparkTokens.count == concurrency
        let pairCount = min(targetTokens.count, dsparkTokens.count)
        var perReqExact: [Bool] = []
        var firstDiffs: [Int] = []
        perReqExact.reserveCapacity(pairCount)
        firstDiffs.reserveCapacity(pairCount)
        for idx in 0 ..< pairCount {
            let eq = dsparkTokens[idx] == targetTokens[idx]
            perReqExact.append(eq)
            firstDiffs.append(firstDiffIndex(dsparkTokens[idx], targetTokens[idx]))
        }
        let matchedCount = perReqExact.filter { $0 }.count
        let allExact = countMatched && matchedCount == concurrency
        let act = SpeculationActivity(metrics)
        return ConcurrencyParityOutcome(
            concurrency: concurrency,
            requestCountMatched: countMatched,
            exactParity: allExact,
            matchedRequests: matchedCount,
            perRequestExact: perReqExact,
            firstDiffIndices: firstDiffs,
            targetSHA256s: targetTokens.map(tokenSHA256),
            dsparkSHA256s: dsparkTokens.map(tokenSHA256),
            speculationActive: act.active)
    }

    struct ParityFailureTracker: Equatable {
        private(set) var failures: [String] = []

        var passed: Bool { failures.isEmpty }
        var exitCode: Int32 { passed ? 0 : 1 }

        mutating func record(_ name: String, passed ok: Bool) {
            if !ok {
                failures.append(name)
            }
        }

        mutating func recordExactParity(caseName: String, exactParity: Bool) {
            record("\(caseName):exact_parity=false", passed: exactParity)
        }

        mutating func recordSpeculationActive(caseName: String, metrics: CBv2MTPMetrics?) {
            guard let m = metrics else {
                record("\(caseName):mtp_metrics=nil", passed: false)
                return
            }
            record(
                "\(caseName):speculation_inactive(drafted=\(m.draftedTokens),rounds=\(m.rounds))",
                passed: m.draftedTokens > 0 && m.rounds > 0)
        }

        mutating func recordConcurrencyParity(
            _ outcome: ConcurrencyParityOutcome, metrics: CBv2MTPMetrics?
        ) {
            let prefix = "concurrency/c=\(outcome.concurrency)"
            record(
                "\(prefix):request_count_mismatch(expected=\(outcome.concurrency),target=\(outcome.targetSHA256s.count),dspark=\(outcome.dsparkSHA256s.count))",
                passed: outcome.requestCountMatched)
            for (idx, exact) in outcome.perRequestExact.enumerated() {
                record("\(prefix)/req=\(idx):exact_parity=false", passed: exact)
            }
            recordSpeculationActive(caseName: prefix, metrics: metrics)
        }

        mutating func recordLogprobsParity(
            caseName: String, exactTokens: Bool, exactLogprobsBits: Bool
        ) {
            record("\(caseName):exact_tokens=false", passed: exactTokens)
            record("\(caseName):exact_logprobs_bits=false", passed: exactLogprobsBits)
        }

        mutating func recordPrefixCacheParity(
            targetSaved: Int,
            dsparkSaved: Int,
            targetWarmAStaged: Bool,
            targetWarmBStaged: Bool,
            dsparkWarmAStaged: Bool,
            dsparkWarmBStaged: Bool,
            targetWarmAConsumed: Bool,
            targetWarmBConsumed: Bool,
            dsparkWarmAConsumed: Bool,
            dsparkWarmBConsumed: Bool,
            targetWarmEqCold: Bool,
            dsparkColdEqTarget: Bool,
            dsparkWarmEqTarget: Bool,
            dsparkBranchEqTarget: Bool
        ) {
            record("prefix_cache:target_saved_checkpoints==0", passed: targetSaved > 0)
            record("prefix_cache:dspark_saved_checkpoints==0", passed: dsparkSaved > 0)
            record("prefix_cache:target_warm_a_staged=false", passed: targetWarmAStaged)
            record("prefix_cache:target_warm_b_staged=false", passed: targetWarmBStaged)
            record("prefix_cache:dspark_warm_a_staged=false", passed: dsparkWarmAStaged)
            record("prefix_cache:dspark_warm_b_staged=false", passed: dsparkWarmBStaged)
            record("prefix_cache:target_warm_a_consumed=false", passed: targetWarmAConsumed)
            record("prefix_cache:target_warm_b_consumed=false", passed: targetWarmBConsumed)
            record("prefix_cache:dspark_warm_a_consumed=false", passed: dsparkWarmAConsumed)
            record("prefix_cache:dspark_warm_b_consumed=false", passed: dsparkWarmBConsumed)
            record("prefix_cache:target_warm_eq_cold=false", passed: targetWarmEqCold)
            record("prefix_cache:dspark_cold_eq_target=false", passed: dsparkColdEqTarget)
            record("prefix_cache:dspark_warm_eq_target=false", passed: dsparkWarmEqTarget)
            record("prefix_cache:dspark_branch_eq_target=false", passed: dsparkBranchEqTarget)
        }

        mutating func recordVisionMixedParity(
            textExact: Bool, receiptExact: Bool, swatchExact: Bool
        ) {
            record("vision_mixed:text_exact_parity=false", passed: textExact)
            record("vision_mixed:receipt_image_exact_parity=false", passed: receiptExact)
            record("vision_mixed:swatch_image_exact_parity=false", passed: swatchExact)
        }
    }

    enum VisionParityDisposition: Equatable {
        case run
        case skipped(reason: String)
        case failed(reason: String)
    }

    static func evaluateVisionParityDisposition(
        servesVision: Bool,
        hasProcessor: Bool,
        env: [String: String],
        tracker: inout ParityFailureTracker
    ) -> VisionParityDisposition {
        guard servesVision else {
            return .skipped(reason: "checkpoint has no vision_config")
        }
        if hasProcessor {
            return .run
        }
        let missingReason =
            "neither processor_config.json nor preprocessor_config.json loaded/validated"
        if parseTruthyEnv(env["PARITY_SKIP_VISION"]) {
            return .skipped(reason: "\(missingReason) (skipped via PARITY_SKIP_VISION=1)")
        }
        tracker.record("vision_mixed:processor_config_unavailable", passed: false)
        return .failed(reason: missingReason)
    }

    static func parseBenchChunk(env: [String: String]) throws -> Int {
        guard let raw = env["INKLING2_BENCH_CHUNK"] else { return 2048 }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let value = Int(trimmed), value > 0 else {
            throw CLIParseError.invalidBenchChunk(raw)
        }
        return value
    }

    static func parseConcurrencySuiteConfig(
        env: [String: String], noDrafter: Bool
    ) throws -> ConcurrencySuiteConfig {
        let rawSweepKind = env["SWEEP_KIND"] ?? "both"
        let trimmedSweepKind = rawSweepKind.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let sweepKind = SweepKind(rawValue: trimmedSweepKind) else {
            throw CLIParseError.invalidSweepKind(rawSweepKind)
        }

        if noDrafter, sweepKind != .target {
            throw CLIParseError.drafterRequiredForConcurrencySuite(sweepKind.rawValue)
        }

        let rawLevels = env["CONCURRENCY_LEVELS"] ?? "1,2,4,8"
        let trimmedLevels = rawLevels.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedLevels.isEmpty else {
            throw CLIParseError.invalidConcurrencyLevels(rawLevels)
        }
        var levels: [Int] = []
        for piece in trimmedLevels.split(separator: ",", omittingEmptySubsequences: false) {
            let tok = piece.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let val = Int(tok), val >= 1 else {
                throw CLIParseError.invalidConcurrencyLevels(rawLevels)
            }
            levels.append(val)
        }
        guard !levels.isEmpty else {
            throw CLIParseError.invalidConcurrencyLevels(rawLevels)
        }

        let rawMaxTok = env["SWEEP_MAX_TOKENS"] ?? "192"
        let trimmedMaxTok = rawMaxTok.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let maxTokens = Int(trimmedMaxTok), maxTokens > 0 else {
            throw CLIParseError.invalidSweepMaxTokens(rawMaxTok)
        }

        return ConcurrencySuiteConfig(
            levels: levels, sweepKind: sweepKind, maxTokens: maxTokens)
    }

    static func concurrencySummaryRecord(
        label: String, sweepKind: SweepKind, tracker: ParityFailureTracker
    ) -> [String: Any]? {
        switch sweepKind {
        case .both:
            return [
                "kind": "parity_summary",
                "suite": "concurrency-suite",
                "sweep_kind": sweepKind.rawValue,
                "label": label,
                "token_parity_checked": true,
                "passed": tracker.passed,
                "failed_count": tracker.failures.count,
                "failed_cases": tracker.failures,
            ]
        case .dspark:
            return [
                "kind": "speculation_summary",
                "suite": "concurrency-suite",
                "sweep_kind": sweepKind.rawValue,
                "label": label,
                "token_parity_checked": false,
                "speculation_passed": tracker.passed,
                "failed_count": tracker.failures.count,
                "failed_cases": tracker.failures,
            ]
        case .target:
            return nil
        }
    }

    static func parseCLI(args: [String], env: [String: String]) throws -> CLIOptions {
        var explicitModelDir: String?
        var explicitNoDrafter = false
        var helpRequested = false
        var selfTestRequested = false
        var positionalMode: String?

        var i = 0
        while i < args.count {
            let arg = args[i]
            switch arg {
            case "--help", "-h":
                helpRequested = true
                i += 1
            case "--no-drafter":
                explicitNoDrafter = true
                i += 1
            case "--self-test":
                selfTestRequested = true
                i += 1
            case "--model":
                guard i + 1 < args.count, !args[i + 1].isEmpty, !args[i + 1].hasPrefix("--") else {
                    throw CLIParseError.missingFlagValue("--model")
                }
                explicitModelDir = args[i + 1]
                i += 2
            default:
                if arg.hasPrefix("--model=") {
                    let value = String(arg.dropFirst("--model=".count))
                    guard !value.isEmpty, !value.hasPrefix("--") else {
                        throw CLIParseError.missingFlagValue("--model")
                    }
                    explicitModelDir = value
                    i += 1
                } else if arg.hasPrefix("-") {
                    throw CLIParseError.unknownFlag(arg)
                } else if positionalMode == nil {
                    positionalMode = arg
                    i += 1
                } else {
                    throw CLIParseError.unexpectedPositional(arg)
                }
            }
        }

        let mode = helpRequested ? "describe" : (positionalMode ?? "describe")
        return CLIOptions(
            mode: mode,
            modelDir: explicitModelDir ?? env["INKLING2_MODEL_DIR"],
            noDrafter: explicitNoDrafter || parseTruthyEnv(env["INKLING2_NO_DRAFTER"]),
            helpRequested: helpRequested,
            selfTestRequested: selfTestRequested)
    }

    static func runSelfTest() async -> Bool {
        var failures: [String] = []
        func check(_ cond: Bool, _ msg: String) {
            if !cond { failures.append(msg) }
        }

        // 1. CLI parsing: flag before mode, mode before flag, --model=, missing value, unknown flag.
        do {
            let before = try parseCLI(
                args: ["--model", "/tmp/ckpt", "parity-suite"], env: [:])
            check(before.mode == "parity-suite", "flag-before-mode: expected parity-suite")
            check(before.modelDir == "/tmp/ckpt", "flag-before-mode: expected /tmp/ckpt")

            let after = try parseCLI(
                args: ["diag-parity", "--model", "/tmp/ckpt2", "--no-drafter"], env: [:])
            check(after.mode == "diag-parity", "mode-before-flag: expected diag-parity")
            check(after.modelDir == "/tmp/ckpt2", "mode-before-flag: expected /tmp/ckpt2")
            check(after.noDrafter, "mode-before-flag: expected noDrafter=true")

            let equals = try parseCLI(args: ["--model=/tmp/eq", "describe"], env: [:])
            check(equals.mode == "describe" && equals.modelDir == "/tmp/eq", "--model= failed")

            let envNoDrafter = try parseCLI(
                args: ["describe"], env: ["INKLING2_NO_DRAFTER": "true"])
            check(envNoDrafter.noDrafter, "INKLING2_NO_DRAFTER=true should enable noDrafter")
        } catch {
            failures.append("valid CLI parse threw: \(error)")
        }

        do {
            _ = try parseCLI(args: ["--model"], env: ["INKLING2_MODEL_DIR": "/env/fallback"])
            failures.append("missing --model value should throw instead of falling back to env")
        } catch let err as CLIParseError {
            check(err == .missingFlagValue("--model"), "unexpected error for missing --model")
        } catch {
            failures.append("wrong error type for missing --model: \(error)")
        }

        do {
            _ = try parseCLI(args: ["--model=--bad"], env: [:])
            failures.append("--model=--bad should throw missingFlagValue")
        } catch let err as CLIParseError {
            check(err == .missingFlagValue("--model"), "unexpected error for --model=--bad")
        } catch {
            failures.append("wrong error type for --model=--bad: \(error)")
        }

        do {
            _ = try parseCLI(args: ["--bogus"], env: [:])
            failures.append("unknown flag should throw")
        } catch let err as CLIParseError {
            check(err == .unknownFlag("--bogus"), "unexpected error for unknown flag")
        } catch {
            failures.append("wrong error type for unknown flag: \(error)")
        }

        // 2. INKLING2_BENCH_CHUNK rejects <= 0 and non-integer inputs.
        do {
            check(try parseBenchChunk(env: [:]) == 2048, "default bench chunk must be 2048")
            check(
                try parseBenchChunk(env: ["INKLING2_BENCH_CHUNK": "512"]) == 512,
                "explicit positive bench chunk must parse")
        } catch {
            failures.append("valid INKLING2_BENCH_CHUNK threw: \(error)")
        }
        for bad in ["0", "-64", "abc", ""] {
            do {
                _ = try parseBenchChunk(env: ["INKLING2_BENCH_CHUNK": bad])
                failures.append("INKLING2_BENCH_CHUNK=\(bad) should throw")
            } catch let err as CLIParseError {
                check(
                    err == .invalidBenchChunk(bad),
                    "unexpected error for INKLING2_BENCH_CHUNK=\(bad)")
            } catch {
                failures.append("wrong error type for INKLING2_BENCH_CHUNK=\(bad): \(error)")
            }
        }

        // 3. Parity failure tracker detects exact_parity=false, inactive/nil speculation,
        // exact_logprobs_bits=false, and unstaged/unconsumed prefix cache.
        var tracker = ParityFailureTracker()
        tracker.recordExactParity(caseName: "greedy/code/adaptive", exactParity: true)
        check(tracker.passed, "passing case should keep tracker passed")
        tracker.recordExactParity(caseName: "greedy/math/fixed7", exactParity: false)
        tracker.recordSpeculationActive(caseName: "greedy/nil", metrics: nil)
        tracker.recordSpeculationActive(caseName: "greedy/inactive", metrics: CBv2MTPMetrics())
        tracker.recordLogprobsParity(
            caseName: "logprobs/t=0.6", exactTokens: true, exactLogprobsBits: false)
        tracker.recordPrefixCacheParity(
            targetSaved: 1, dsparkSaved: 1,
            targetWarmAStaged: true, targetWarmBStaged: false,
            dsparkWarmAStaged: true, dsparkWarmBStaged: true,
            targetWarmAConsumed: true, targetWarmBConsumed: true,
            dsparkWarmAConsumed: false, dsparkWarmBConsumed: true,
            targetWarmEqCold: true, dsparkColdEqTarget: true,
            dsparkWarmEqTarget: true, dsparkBranchEqTarget: true)
        check(!tracker.passed, "failing cases must mark tracker failed")
        check(tracker.failures.count == 6, "expected 6 tracked failures, got \(tracker.failures)")

        // 4. 0-token & 1-token throughput guards never divide by zero or report bogus rates.
        check(computeDecodeTokS(stamps: []) == 0.0, "empty stamps must return 0.0")
        check(computeDecodeTokS(stamps: [1.0]) == 0.0, "single stamp must return 0.0")
        check(computeDecodeTokS(stamps: [1.0, 2.0]) > 0.9, "2 stamps must compute positive tok/s")
        let emptyResult = RunResult(
            tokens: [], logprobs: [], stamps: [], ttft: 0.1, totalSeconds: 0.2,
            finishReason: .length, mtpMetrics: nil, peakMemBytes: 0, activeMemBytes: 0,
            footprintBytes: 0)
        let oneTokResult = RunResult(
            tokens: [42], logprobs: [], stamps: [0.1], ttft: 0.1, totalSeconds: 0.2,
            finishReason: .stop, mtpMetrics: nil, peakMemBytes: 0, activeMemBytes: 0,
            footprintBytes: 0)
        check(emptyResult.decodeTokS == 0.0, "0-token RunResult.decodeTokS must be 0.0")
        check(oneTokResult.decodeTokS == 0.0, "1-token RunResult.decodeTokS must be 0.0")
        check(safeRate(count: 0, seconds: 1.0) == 0.0, "safeRate(0, 1.0) must be 0.0")
        check(safeRate(count: 10, seconds: 0.0) == 0.0, "safeRate(10, 0.0) must be 0.0")

        // 5. Stream finish-reason validation accepts .stop/.length and rejects .error/.terminal/.cancelled/missing.
        let sampleUsage = CBv2Usage(promptTokens: 8, completionTokens: 2)
        func makeStream(_ events: [CBv2Event]) -> AsyncStream<CBv2Event> {
            AsyncStream { continuation in
                for ev in events { continuation.yield(ev) }
                continuation.finish()
            }
        }

        for goodReason in [CBv2FinishReason.stop, .length] {
            do {
                let collected = try await collectVerifiedEventStream(
                    makeStream([
                        .delta(text: "hi", tokens: [10, 20], logprobs: nil),
                        .finished(reason: goodReason, usage: sampleUsage),
                    ]),
                    start: ContinuousClock.now,
                    context: "self_test_good")
                check(
                    collected.tokens == [10, 20] && collected.finishReason == goodReason,
                    "valid finish reason \(goodReason) should pass stream collection")
            } catch {
                failures.append("valid finish reason \(goodReason) threw unexpectedly: \(error)")
            }
        }

        let badReasons: [(String, CBv2FinishReason)] = [
            ("error", .error("synthetic failure")),
            ("terminal", .terminal(cause: .decodeStall, message: "synthetic stall")),
            ("cancelled", .cancelled),
        ]
        for (tag, badReason) in badReasons {
            do {
                _ = try await collectVerifiedEventStream(
                    makeStream([
                        .delta(text: "partial", tokens: [10], logprobs: nil),
                        .finished(reason: badReason, usage: sampleUsage),
                    ]),
                    start: ContinuousClock.now,
                    context: "self_test_\(tag)")
                failures.append("unsuccessful finish reason \(tag) must throw")
            } catch let err as StreamTerminationError {
                check(
                    err == .unexpectedFinishReason(context: "self_test_\(tag)", reason: badReason),
                    "unexpected error for \(tag) finish reason: \(err)")
            } catch {
                failures.append("wrong error type for \(tag) finish reason: \(error)")
            }
        }

        do {
            _ = try await collectVerifiedEventStream(
                makeStream([.delta(text: "partial", tokens: [10], logprobs: nil)]),
                start: ContinuousClock.now,
                context: "self_test_missing")
            failures.append("stream ending without .finished event must throw")
        } catch let err as StreamTerminationError {
            check(
                err == .missingFinishEvent(context: "self_test_missing"),
                "unexpected error for missing .finished event: \(err)")
        } catch {
            failures.append("wrong error type for missing .finished event: \(error)")
        }

        // 6. Concurrency c>1 deterministic request ordering, per-request token parity,
        // and failure/inactive-speculation exit-code logic.
        let unorderedStats = [
            ConcurrentReqStat(index: 2, tokens: [30, 31], firstStamp: 0.3, lastStamp: 0.6),
            ConcurrentReqStat(index: 0, tokens: [10, 11], firstStamp: 0.1, lastStamp: 0.4),
            ConcurrentReqStat(index: 3, tokens: [40, 41], firstStamp: 0.4, lastStamp: 0.7),
            ConcurrentReqStat(index: 1, tokens: [20, 21], firstStamp: 0.2, lastStamp: 0.5),
        ]
        let orderedStats = orderConcurrentReqStats(unorderedStats)
        check(
            orderedStats.map(\.index) == [0, 1, 2, 3],
            "orderConcurrentReqStats must restore request submission order")
        check(
            orderedStats.map(\.tokens) == [[10, 11], [20, 21], [30, 31], [40, 41]],
            "orderConcurrentReqStats must keep per-request tokens paired with request index")

        var activeMetrics = CBv2MTPMetrics()
        activeMetrics.rounds = 4
        activeMetrics.draftedTokens = 16
        activeMetrics.acceptedTokens = 12

        let c4Target = [[10, 11, 12], [20, 21, 22], [30, 31, 32], [40, 41, 42]]
        let c4MatchOutcome = evaluateConcurrencyParity(
            concurrency: 4,
            targetTokens: c4Target,
            dsparkTokens: c4Target,
            metrics: activeMetrics)
        var c4PassTracker = ParityFailureTracker()
        c4PassTracker.recordConcurrencyParity(c4MatchOutcome, metrics: activeMetrics)
        check(
            c4MatchOutcome.exactParity && c4MatchOutcome.matchedRequests == 4
                && c4MatchOutcome.speculationActive
                && c4MatchOutcome.firstDiffIndices == [-1, -1, -1, -1],
            "matching c=4 batch with active speculation must report exact parity")
        check(
            c4PassTracker.passed && c4PassTracker.exitCode == 0,
            "matching c=4 batch with active speculation must exit 0")

        let c4MismatchTokens = [[10, 11, 12], [20, 21, 22], [30, 99, 32], [40, 41, 42]]
        let c4MismatchOutcome = evaluateConcurrencyParity(
            concurrency: 4,
            targetTokens: c4Target,
            dsparkTokens: c4MismatchTokens,
            metrics: activeMetrics)
        var c4MismatchTracker = ParityFailureTracker()
        c4MismatchTracker.recordConcurrencyParity(c4MismatchOutcome, metrics: activeMetrics)
        check(
            !c4MismatchOutcome.exactParity && c4MismatchOutcome.matchedRequests == 3
                && c4MismatchOutcome.perRequestExact == [true, true, false, true]
                && c4MismatchOutcome.firstDiffIndices == [-1, -1, 1, -1],
            "single-request divergence in c=4 batch must pinpoint request 2 at token index 1")
        check(
            !c4MismatchTracker.passed && c4MismatchTracker.exitCode == 1
                && c4MismatchTracker.failures == ["concurrency/c=4/req=2:exact_parity=false"],
            "c=4 token mismatch must fail tracker with exit code 1, got \(c4MismatchTracker.failures)"
        )

        let c4CountMismatchOutcome = evaluateConcurrencyParity(
            concurrency: 4,
            targetTokens: c4Target,
            dsparkTokens: Array(c4Target.prefix(3)),
            metrics: activeMetrics)
        var c4CountTracker = ParityFailureTracker()
        c4CountTracker.recordConcurrencyParity(c4CountMismatchOutcome, metrics: activeMetrics)
        check(
            !c4CountMismatchOutcome.requestCountMatched && !c4CountMismatchOutcome.exactParity
                && c4CountTracker.exitCode == 1,
            "c=4 request count mismatch must fail tracker with exit code 1")

        var inactiveMetrics = CBv2MTPMetrics()
        inactiveMetrics.rounds = 2
        inactiveMetrics.draftedTokens = 0
        let c4InactiveOutcome = evaluateConcurrencyParity(
            concurrency: 4,
            targetTokens: c4Target,
            dsparkTokens: c4Target,
            metrics: inactiveMetrics)
        var c4InactiveTracker = ParityFailureTracker()
        c4InactiveTracker.recordConcurrencyParity(c4InactiveOutcome, metrics: inactiveMetrics)
        check(
            c4InactiveOutcome.exactParity && !c4InactiveOutcome.speculationActive
                && !c4InactiveTracker.passed && c4InactiveTracker.exitCode == 1,
            "inactive speculation at c=4 must fail tracker with exit code 1 even when tokens match")

        let c2NilOutcome = evaluateConcurrencyParity(
            concurrency: 2,
            targetTokens: Array(c4Target.prefix(2)),
            dsparkTokens: Array(c4Target.prefix(2)),
            metrics: nil)
        var c2NilTracker = ParityFailureTracker()
        c2NilTracker.recordConcurrencyParity(c2NilOutcome, metrics: nil)
        check(
            !c2NilOutcome.speculationActive && !c2NilTracker.passed && c2NilTracker.exitCode == 1
                && c2NilTracker.failures == ["concurrency/c=2:mtp_metrics=nil"],
            "nil mtpMetrics at c=2 must fail tracker with exit code 1")

        // 7. Concurrency suite config validation & summary contract fail closed.
        do {
            let defaults = try parseConcurrencySuiteConfig(env: [:], noDrafter: false)
            check(
                defaults
                    == ConcurrencySuiteConfig(
                        levels: [1, 2, 4, 8], sweepKind: .both, maxTokens: 192),
                "default concurrency-suite config mismatch: \(defaults)")

            let targetNoDrafter = try parseConcurrencySuiteConfig(
                env: [
                    "SWEEP_KIND": "target", "CONCURRENCY_LEVELS": "2, 4", "SWEEP_MAX_TOKENS": "64",
                ],
                noDrafter: true)
            check(
                targetNoDrafter
                    == ConcurrencySuiteConfig(levels: [2, 4], sweepKind: .target, maxTokens: 64),
                "SWEEP_KIND=target should allow --no-drafter: \(targetNoDrafter)")

            let dsparkOnly = try parseConcurrencySuiteConfig(
                env: ["SWEEP_KIND": "dspark", "CONCURRENCY_LEVELS": "4"],
                noDrafter: false)
            check(
                dsparkOnly
                    == ConcurrencySuiteConfig(levels: [4], sweepKind: .dspark, maxTokens: 192),
                "SWEEP_KIND=dspark with drafter should parse cleanly")
        } catch {
            failures.append("valid concurrency-suite config threw: \(error)")
        }

        for kind in ["both", "dspark"] {
            do {
                _ = try parseConcurrencySuiteConfig(
                    env: ["SWEEP_KIND": kind], noDrafter: true)
                failures.append("SWEEP_KIND=\(kind) with noDrafter=true must throw")
            } catch let err as CLIParseError {
                check(
                    err == .drafterRequiredForConcurrencySuite(kind),
                    "unexpected error for SWEEP_KIND=\(kind) with noDrafter: \(err)")
            } catch {
                failures.append("wrong error type for SWEEP_KIND=\(kind) noDrafter: \(error)")
            }
        }

        for badLevels in ["", "   ", "0", "-2", "abc", "1,foo", "1,,4", "0,4"] {
            do {
                _ = try parseConcurrencySuiteConfig(
                    env: ["CONCURRENCY_LEVELS": badLevels], noDrafter: false)
                failures.append("CONCURRENCY_LEVELS='\(badLevels)' must throw")
            } catch let err as CLIParseError {
                check(
                    err == .invalidConcurrencyLevels(badLevels),
                    "unexpected error for CONCURRENCY_LEVELS='\(badLevels)': \(err)")
            } catch {
                failures.append("wrong error type for CONCURRENCY_LEVELS='\(badLevels)': \(error)")
            }
        }

        for badKind in ["", "dpsark", "all", "BOTH", "none"] {
            do {
                _ = try parseConcurrencySuiteConfig(
                    env: ["SWEEP_KIND": badKind], noDrafter: false)
                failures.append("SWEEP_KIND='\(badKind)' must throw")
            } catch let err as CLIParseError {
                check(
                    err == .invalidSweepKind(badKind),
                    "unexpected error for SWEEP_KIND='\(badKind)': \(err)")
            } catch {
                failures.append("wrong error type for SWEEP_KIND='\(badKind)': \(error)")
            }
        }

        for badMaxTok in ["", "0", "-16", "abc"] {
            do {
                _ = try parseConcurrencySuiteConfig(
                    env: ["SWEEP_MAX_TOKENS": badMaxTok], noDrafter: false)
                failures.append("SWEEP_MAX_TOKENS='\(badMaxTok)' must throw")
            } catch let err as CLIParseError {
                check(
                    err == .invalidSweepMaxTokens(badMaxTok),
                    "unexpected error for SWEEP_MAX_TOKENS='\(badMaxTok)': \(err)")
            } catch {
                failures.append("wrong error type for SWEEP_MAX_TOKENS='\(badMaxTok)': \(error)")
            }
        }

        let bothSummary = concurrencySummaryRecord(
            label: "test", sweepKind: .both, tracker: c4PassTracker)
        check(
            (bothSummary?["kind"] as? String) == "parity_summary"
                && (bothSummary?["token_parity_checked"] as? Bool) == true
                && (bothSummary?["passed"] as? Bool) == true,
            "SWEEP_KIND=both summary must emit parity_summary with token_parity_checked=true")

        let dsparkSummary = concurrencySummaryRecord(
            label: "test", sweepKind: .dspark, tracker: c4PassTracker)
        check(
            (dsparkSummary?["kind"] as? String) == "speculation_summary"
                && (dsparkSummary?["token_parity_checked"] as? Bool) == false
                && (dsparkSummary?["speculation_passed"] as? Bool) == true
                && dsparkSummary?["passed"] == nil,
            "SWEEP_KIND=dspark must emit speculation_summary with token_parity_checked=false, never parity_summary passed:true"
        )

        let targetSummary = concurrencySummaryRecord(
            label: "test", sweepKind: .target, tracker: c4PassTracker)
        check(
            targetSummary == nil,
            "SWEEP_KIND=target must not emit a parity_summary record")

        // 8. Processor config detection supports processor_config.json (real Inkling 2
        // checkpoint) and falls back to preprocessor_config.json.
        do {
            let fm = FileManager.default
            let tmpRoot = fm.temporaryDirectory.appendingPathComponent(
                "inkling2-parity-self-test-\(UUID().uuidString)", isDirectory: true)
            try fm.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
            defer { try? fm.removeItem(at: tmpRoot) }

            let realCheckpointJSON = """
                {
                  "image_processor": {
                    "do_convert_rgb": true,
                    "do_normalize": true,
                    "do_rescale": true,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_processor_type": "Inkling2ImageProcessor",
                    "image_std": [0.5, 0.5, 0.5],
                    "rescale_factor": 0.00392156862745098,
                    "size": {"height": 40, "width": 40}
                  },
                  "image_token": "<|unused_200054|>",
                  "processor_class": "Inkling2Processor"
                }
                """

            // Empty directory -> nil
            check(
                loadInkling2ProcessorConfiguration(in: tmpRoot) == nil,
                "empty model directory must return nil processor configuration")

            // processor_config.json only -> loads cleanly
            let procDir = tmpRoot.appendingPathComponent("proc-only", isDirectory: true)
            try fm.createDirectory(at: procDir, withIntermediateDirectories: true)
            try Data(realCheckpointJSON.utf8).write(
                to: procDir.appendingPathComponent("processor_config.json"))
            let loadedProc = loadInkling2ProcessorConfiguration(in: procDir)
            check(
                loadedProc?.filename == "processor_config.json"
                    && loadedProc?.config.imageToken == "<|unused_200054|>"
                    && loadedProc?.config.imageProcessor.tokenHeight == 40
                    && loadedProc?.config.imageProcessor.tokenWidth == 40,
                "processor_config.json must decode Inkling2ProcessorConfiguration")

            // preprocessor_config.json only -> fallback loads cleanly
            let preprocDir = tmpRoot.appendingPathComponent("preproc-only", isDirectory: true)
            try fm.createDirectory(at: preprocDir, withIntermediateDirectories: true)
            try Data(realCheckpointJSON.utf8).write(
                to: preprocDir.appendingPathComponent("preprocessor_config.json"))
            let loadedPreproc = loadInkling2ProcessorConfiguration(in: preprocDir)
            check(
                loadedPreproc?.filename == "preprocessor_config.json"
                    && loadedPreproc?.config.imageToken == "<|unused_200054|>",
                "preprocessor_config.json fallback must decode Inkling2ProcessorConfiguration")
        } catch {
            failures.append("processor_config.json self-test threw unexpectedly: \(error)")
        }

        // 9. Vision parity disposition fails closed when servesVision is true and no
        // processor config loaded, unless PARITY_SKIP_VISION=1 is explicitly set.
        var visionRunTracker = ParityFailureTracker()
        let visionRun = evaluateVisionParityDisposition(
            servesVision: true, hasProcessor: true, env: [:], tracker: &visionRunTracker)
        check(
            visionRun == .run && visionRunTracker.passed,
            "servesVision + processor must run without failing tracker")

        var visionNoConfigTracker = ParityFailureTracker()
        let visionNoConfig = evaluateVisionParityDisposition(
            servesVision: false, hasProcessor: false, env: [:], tracker: &visionNoConfigTracker)
        check(
            visionNoConfig == .skipped(reason: "checkpoint has no vision_config")
                && visionNoConfigTracker.passed,
            "text-only checkpoint must skip vision parity without failing tracker")

        var visionFailTracker = ParityFailureTracker()
        let visionFail = evaluateVisionParityDisposition(
            servesVision: true, hasProcessor: false, env: [:], tracker: &visionFailTracker)
        if case .failed(let reason) = visionFail {
            check(
                reason.contains("processor_config.json")
                    && reason.contains("preprocessor_config.json"),
                "vision fail reason must mention both processor_config.json and preprocessor_config.json"
            )
        } else {
            failures.append("servesVision without processor must fail closed by default")
        }
        check(
            !visionFailTracker.passed
                && visionFailTracker.failures.contains("vision_mixed:processor_config_unavailable"),
            "missing vision processor must record tracker failure")

        var visionSkipTracker = ParityFailureTracker()
        let visionSkip = evaluateVisionParityDisposition(
            servesVision: true, hasProcessor: false, env: ["PARITY_SKIP_VISION": "1"],
            tracker: &visionSkipTracker)
        if case .skipped(let reason) = visionSkip {
            check(
                reason.contains("processor_config.json")
                    && reason.contains("preprocessor_config.json"),
                "vision skip reason must mention both processor_config.json and preprocessor_config.json"
            )
        } else {
            failures.append("PARITY_SKIP_VISION=1 must explicitly opt out of vision parity")
        }
        check(
            visionSkipTracker.passed,
            "PARITY_SKIP_VISION=1 must not record a tracker failure")

        // 10. Env snapshot captures INKLING2_* and INK2_* while excluding INKLING2_MODEL_DIR.
        let snap = activeInklingEnvSnapshot([
            "INKLING2_MODEL_DIR": "/Users/example/local-weights",
            "INKLING2_DSPARK_BITS": "4",
            "INK2_PREFILL_TUNE_GRID": "1",
            "DARKBLOOM_PREWARM_ALL": "0",
            "UNRELATED_KEY": "ignored",
        ])
        check(
            snap["INKLING2_MODEL_DIR"] == nil,
            "snapshot must omit INKLING2_MODEL_DIR to avoid leaking local paths")
        check(snap["INKLING2_DSPARK_BITS"] == "4", "snapshot missing INKLING2_*")
        check(snap["INK2_PREFILL_TUNE_GRID"] == "1", "snapshot missing INK2_*")
        check(snap["DARKBLOOM_PREWARM_ALL"] == "0", "snapshot missing DARKBLOOM_PREWARM_*")
        check(snap["UNRELATED_KEY"] == nil, "snapshot included unrelated key")

        emitJSON([
            "kind": "self_test",
            "passed": failures.isEmpty,
            "failed_count": failures.count,
            "failures": failures,
        ])
        return failures.isEmpty
    }

    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        let env = ProcessInfo.processInfo.environment
        let cli: CLIOptions
        do {
            cli = try parseCLI(args: args, env: env)
        } catch {
            fputs("\(error)\n", stderr)
            Foundation.exit(2)
        }

        if cli.selfTestRequested {
            Foundation.exit(await runSelfTest() ? 0 : 1)
        }

        let mode = cli.mode
        let label = env["BENCH_LABEL"] ?? "inkling2-pr5"

        if mode == "describe" || cli.helpRequested {
            emitJSON([
                "kind": "describe",
                "label": label,
                "modes": [
                    "describe",
                    "parity-suite",
                    "diag-parity",
                    "bench-single",
                    "concurrency-suite",
                ],
                "default_prefill_chunk": 2048,
                "prewarm_enabled": CBv2PrewarmAll.enabled,
                "prewarm_prompt_rows": CBv2PrewarmAll.promptRows,
                "thermal": thermalLabel(),
                "physical_memory_gib": gib(Int(ProcessInfo.processInfo.physicalMemory)),
                "env_overrides": activeInklingEnvSnapshot(env),
            ])
            return
        }

        guard let modelDirPath = cli.modelDir else {
            fputs(
                "Error: set INKLING2_MODEL_DIR or pass --model <path-to-inkling2-mini-checkpoint>.\n",
                stderr)
            Foundation.exit(2)
        }
        let chunk: Int
        do {
            chunk = try parseBenchChunk(env: env)
        } catch {
            fputs("\(error)\n", stderr)
            Foundation.exit(2)
        }
        let concurrencyConfig: ConcurrencySuiteConfig?
        if mode == "concurrency-suite" {
            do {
                concurrencyConfig = try parseConcurrencySuiteConfig(
                    env: env, noDrafter: cli.noDrafter)
            } catch {
                fputs("\(error)\n", stderr)
                Foundation.exit(2)
            }
        } else {
            concurrencyConfig = nil
        }
        let modelURL = URL(fileURLWithPath: modelDirPath, isDirectory: true)

        let configData = try Data(contentsOf: modelURL.appendingPathComponent("config.json"))
        let loaded = try await VLMTypeRegistry.shared.createModel(
            configuration: configData, modelType: "inkling2_loop")
        guard let model = loaded as? Inkling2VLM else {
            throw NSError(
                domain: "Inkling2ParityBench", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Loaded model is not Inkling2VLM"])
        }
        try await loadWeights(modelDirectory: modelURL, model: model)

        let tokenizer = try await #huggingFaceTokenizerLoader().load(from: modelURL)
        let processor: Inkling2Processor? = loadInkling2ProcessorConfiguration(in: modelURL).map {
            Inkling2Processor($0.config, tokenizer: tokenizer)
        }

        switch mode {
        case "parity-suite":
            try await runParitySuite(
                model: model,
                drafter: try loadDrafterIfNeeded(
                    modelURL: modelURL, model: model, noDrafter: cli.noDrafter, chunk: chunk),
                tokenizer: tokenizer, processor: processor, label: label, chunk: chunk, env: env)
        case "diag-parity":
            try await runDiagParity(
                model: model,
                drafter: try loadDrafterIfNeeded(
                    modelURL: modelURL, model: model, noDrafter: cli.noDrafter, chunk: chunk),
                tokenizer: tokenizer, label: label, chunk: chunk, env: env)
        case "bench-single":
            try await runBenchSingle(
                model: model, modelURL: modelURL, noDrafter: cli.noDrafter, tokenizer: tokenizer,
                label: label, chunk: chunk, env: env)
        case "concurrency-suite":
            let cfg: ConcurrencySuiteConfig
            if let concurrencyConfig {
                cfg = concurrencyConfig
            } else {
                cfg = try parseConcurrencySuiteConfig(env: env, noDrafter: cli.noDrafter)
            }
            try await runConcurrencySuite(
                model: model, modelURL: modelURL, noDrafter: cli.noDrafter, tokenizer: tokenizer,
                label: label, chunk: chunk, config: cfg, env: env)
        default:
            fputs(
                "Unknown mode '\(mode)'. Expected: describe | parity-suite | diag-parity | bench-single | concurrency-suite\n",
                stderr)
            Foundation.exit(2)
        }
    }

    static func loadInkling2ProcessorConfiguration(
        in modelDirectory: URL
    ) -> (config: Inkling2ProcessorConfiguration, filename: String)? {
        let candidates = ["processor_config.json", "preprocessor_config.json"]
        for name in candidates {
            let url = modelDirectory.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            do {
                let data = try Data(contentsOf: url)
                let cfg = try JSONDecoder().decode(Inkling2ProcessorConfiguration.self, from: data)
                try cfg.validate()
                return (cfg, name)
            } catch {
                fputs("Warning: failed to decode \(name): \(error)\n", stderr)
            }
        }
        return nil
    }

    static func loadDrafterIfNeeded(
        modelURL: URL,
        model: Inkling2VLM,
        noDrafter: Bool,
        chunk: Int
    ) throws -> Inkling2DSparkDrafter? {
        guard !noDrafter else { return nil }
        let startNS = DispatchTime.now().uptimeNanoseconds
        let drafter = try Inkling2DSparkDrafter.load(
            directory: modelURL, target: model.languageModel)
        emitJSON([
            "kind": "drafter_load", "elapsed_ns": DispatchTime.now().uptimeNanoseconds - startNS,
            "prewarm_enabled": CBv2PrewarmAll.enabled, "prompt_rows": CBv2PrewarmAll.promptRows,
            "active_bytes": Memory.activeMemory, "peak_bytes": Memory.peakMemory,
        ])
        return drafter
    }

    // MARK: - Mode: parity-suite

    static func runParitySuite(
        model: Inkling2VLM,
        drafter: Inkling2DSparkDrafter?,
        tokenizer: any MLXLMCommon.Tokenizer,
        processor: Inkling2Processor?,
        label: String,
        chunk: Int,
        env: [String: String]
    ) async throws {
        guard let drafter else {
            fputs("Error: parity-suite requires inline DSpark drafter.\n", stderr)
            Foundation.exit(2)
        }
        let maxTok = Int(env["PARITY_MAX_TOKENS"] ?? "192") ?? 192
        let prompts: [(String, [Int])] = try standardPrompts.map {
            ($0.name, try renderTextPrompt($0.text, tokenizer: tokenizer))
        }
        var tracker = ParityFailureTracker()

        // 1. Greedy parity (adaptive + fixed7)
        for (name, pTokens) in prompts {
            let targetRef = try await runSingleRequest(
                model: model, drafter: nil, promptTokens: pTokens, maxTokens: maxTok,
                sampling: .init(temperature: 0, seed: 0), chunk: chunk)

            for (draftMode, fixed) in [("adaptive", nil as Int?), ("fixed7", Optional(7))] {
                let spec = try await runSingleRequest(
                    model: model, drafter: drafter, promptTokens: pTokens, maxTokens: maxTok,
                    sampling: .init(temperature: 0, seed: 0), chunk: chunk,
                    fixedDraftTokens: fixed)
                let caseName = "greedy/\(name)/\(draftMode)"
                let act = SpeculationActivity(spec.mtpMetrics)
                let exactParity = spec.tokens == targetRef.tokens
                tracker.recordExactParity(caseName: caseName, exactParity: exactParity)
                tracker.recordSpeculationActive(caseName: caseName, metrics: spec.mtpMetrics)
                emitJSON([
                    "kind": "parity_greedy",
                    "label": label,
                    "prompt_name": name,
                    "draft_mode": draftMode,
                    "thermal": thermalLabel(),
                    "exact_parity": exactParity,
                    "speculation_active": act.active,
                    "first_diff_idx": firstDiffIndex(spec.tokens, targetRef.tokens),
                    "target_sha256": tokenSHA256(targetRef.tokens),
                    "dspark_sha256": tokenSHA256(spec.tokens),
                    "tokens": spec.tokens.count,
                    "target_tok_s": targetRef.decodeTokS,
                    "dspark_tok_s": spec.decodeTokS,
                    "acceptance_rate": act.acceptanceRate,
                    "drafted_tokens": act.draftedTokens,
                    "accepted_tokens": act.acceptedTokens,
                    "rounds": act.rounds,
                    "rectangular_rounds": act.rectangularRounds,
                    "serial_rounds": act.serialRounds,
                    "prefold_windows": act.prefoldWindows,
                    "peak_gib": gib(spec.peakMemBytes),
                    "active_gib": gib(spec.activeMemBytes),
                    "footprint_gib": gib(spec.footprintBytes),
                ])
            }
        }

        // 2. Sampled parity (t=0.6 and t=1.0)
        for (temp, seed) in [(Float(0.6), UInt64(42)), (Float(1.0), UInt64(1337))] {
            let (_, pTokens) = prompts[0]
            let sampling = CBv2SamplingParams(temperature: temp, seed: seed)
            let targetRef = try await runSingleRequest(
                model: model, drafter: nil, promptTokens: pTokens, maxTokens: maxTok,
                sampling: sampling, chunk: chunk)
            let spec = try await runSingleRequest(
                model: model, drafter: drafter, promptTokens: pTokens, maxTokens: maxTok,
                sampling: sampling, chunk: chunk)
            let caseName = "sampled/t=\(temp)/seed=\(seed)"
            let act = SpeculationActivity(spec.mtpMetrics)
            let exactParity = spec.tokens == targetRef.tokens
            tracker.recordExactParity(caseName: caseName, exactParity: exactParity)
            tracker.recordSpeculationActive(caseName: caseName, metrics: spec.mtpMetrics)
            emitJSON([
                "kind": "parity_sampled",
                "label": label,
                "temperature": temp,
                "seed": seed,
                "thermal": thermalLabel(),
                "exact_parity": exactParity,
                "speculation_active": act.active,
                "first_diff_idx": firstDiffIndex(spec.tokens, targetRef.tokens),
                "target_sha256": tokenSHA256(targetRef.tokens),
                "dspark_sha256": tokenSHA256(spec.tokens),
                "drafted_tokens": act.draftedTokens,
                "accepted_tokens": act.acceptedTokens,
                "rounds": act.rounds,
                "rectangular_rounds": act.rectangularRounds,
                "serial_rounds": act.serialRounds,
            ])
        }

        // 3. Logprobs bit-exact parity (greedy + sampled t=0.6)
        for (temp, seed) in [(Float(0.0), UInt64(0)), (Float(0.6), UInt64(77))] {
            let (_, pTokens) = prompts[1]
            let sampling = CBv2SamplingParams(temperature: temp, seed: seed, topLogprobs: 5)
            let targetRef = try await runSingleRequest(
                model: model, drafter: nil, promptTokens: pTokens, maxTokens: min(maxTok, 64),
                sampling: sampling, chunk: chunk)
            let spec = try await runSingleRequest(
                model: model, drafter: drafter, promptTokens: pTokens, maxTokens: min(maxTok, 64),
                sampling: sampling, chunk: chunk, logprobSpeculation: true)
            let caseName = "logprobs/t=\(temp)/seed=\(seed)"
            let act = SpeculationActivity(spec.mtpMetrics)
            let exactTokens = spec.tokens == targetRef.tokens
            let exactLogprobBits = spec.logprobs == targetRef.logprobs
            tracker.recordLogprobsParity(
                caseName: caseName,
                exactTokens: exactTokens,
                exactLogprobsBits: exactLogprobBits)
            tracker.recordSpeculationActive(caseName: caseName, metrics: spec.mtpMetrics)
            emitJSON([
                "kind": "parity_logprobs",
                "label": label,
                "temperature": temp,
                "top_logprobs": 5,
                "thermal": thermalLabel(),
                "exact_tokens": exactTokens,
                "exact_logprobs_bits": exactLogprobBits,
                "speculation_active": act.active,
                "target_tokens_sha256": tokenSHA256(targetRef.tokens),
                "dspark_tokens_sha256": tokenSHA256(spec.tokens),
                "target_logprobs_sha256": logprobsSHA256(targetRef.logprobs),
                "dspark_logprobs_sha256": logprobsSHA256(spec.logprobs),
                "drafted_tokens": act.draftedTokens,
                "accepted_tokens": act.acceptedTokens,
                "rounds": act.rounds,
            ])
        }

        // 4. Prefix cache parity (cold / warm-same / warm-branch)
        try await runPrefixCacheParity(
            model: model, drafter: drafter, tokenizer: tokenizer, label: label, chunk: chunk,
            maxTok: min(maxTok, 96), tracker: &tracker)

        // 5. Long-context parity (> 1024, > 2048, > 4096) exercising w21RingBias fallback & 2048 grid
        let filler = tokenizer.encode(
            text:
                "Apple Silicon unified memory and hybrid sliding-window attention enable exact long-context inference across chunk boundaries. ",
            addSpecialTokens: false)
        for targetLen in [1152, 2304, 4352] {
            let longPrompt = makeRepeatedPrompt(
                base: prompts[0].1, filler: filler, targetLength: targetLen)
            let targetRef = try await runSingleRequest(
                model: model, drafter: nil, promptTokens: longPrompt, maxTokens: 48,
                sampling: .init(temperature: 0, seed: 0), chunk: chunk, maxSequence: 8192)
            let spec = try await runSingleRequest(
                model: model, drafter: drafter, promptTokens: longPrompt, maxTokens: 48,
                sampling: .init(temperature: 0, seed: 0), chunk: chunk, maxSequence: 8192)
            let caseName = "long_context/\(longPrompt.count)"
            let act = SpeculationActivity(spec.mtpMetrics)
            let exactParity = spec.tokens == targetRef.tokens
            tracker.recordExactParity(caseName: caseName, exactParity: exactParity)
            tracker.recordSpeculationActive(caseName: caseName, metrics: spec.mtpMetrics)
            emitJSON([
                "kind": "parity_long_context",
                "label": label,
                "prompt_tokens": longPrompt.count,
                "chunk_size": chunk,
                "thermal": thermalLabel(),
                "exact_parity": exactParity,
                "speculation_active": act.active,
                "first_diff_idx": firstDiffIndex(spec.tokens, targetRef.tokens),
                "target_sha256": tokenSHA256(targetRef.tokens),
                "dspark_sha256": tokenSHA256(spec.tokens),
                "drafted_tokens": act.draftedTokens,
                "accepted_tokens": act.acceptedTokens,
                "rounds": act.rounds,
                "prefill_tok_s": safeRate(count: longPrompt.count, seconds: spec.ttft),
            ])
        }

        // 6. Vision-mixed batch parity (Inkling2VLM text + image in same EngineV2 batch)
        switch evaluateVisionParityDisposition(
            servesVision: model.servesVision, hasProcessor: processor != nil, env: env,
            tracker: &tracker)
        {
        case .run:
            if let processor {
                try await runVisionMixedParity(
                    model: model, drafter: drafter, processor: processor, textPrompt: prompts[0].1,
                    label: label, chunk: chunk, maxTok: min(maxTok, 64), tracker: &tracker)
            }
        case .skipped(let reason):
            emitJSON([
                "kind": "parity_vision_mixed",
                "label": label,
                "skipped": true,
                "reason": reason,
            ])
        case .failed(let reason):
            emitJSON([
                "kind": "parity_vision_mixed",
                "label": label,
                "skipped": false,
                "failed": true,
                "reason": reason,
            ])
        }

        emitJSON([
            "kind": "parity_summary",
            "label": label,
            "suite": "parity-suite",
            "passed": tracker.passed,
            "failed_count": tracker.failures.count,
            "failed_cases": tracker.failures,
        ])
        if !tracker.passed {
            fputs(
                "Parity suite failed (\(tracker.failures.count) case(s)): \(tracker.failures.joined(separator: ", "))\n",
                stderr)
            Foundation.exit(1)
        }
    }

    static func runPrefixCacheParity(
        model: Inkling2VLM,
        drafter: Inkling2DSparkDrafter,
        tokenizer: any MLXLMCommon.Tokenizer,
        label: String,
        chunk: Int,
        maxTok: Int,
        tracker: inout ParityFailureTracker
    ) async throws {
        let filler = tokenizer.encode(
            text:
                "Deterministic recurrent and paged-KV checkpoints capture sliding windows, full KV pages, convolutional states, and DSpark prompt history. ",
            addSpecialTokens: false)
        let basePrefix = makeRepeatedPrompt(
            base: try renderTextPrompt(
                "Shared system context for prefix cache verification.", tokenizer: tokenizer),
            filler: filler,
            targetLength: chunk)
        let suffixA = tokenizer.encode(
            text: " Now write a short Python function to compute Fibonacci numbers iteratively.",
            addSpecialTokens: false)
        let suffixB = tokenizer.encode(
            text: " Now explain the difference between mutexes and semaphores concisely.",
            addSpecialTokens: false)
        let promptA = basePrefix + suffixA
        let promptB = basePrefix + suffixB

        func execSequence(useDrafter: Bool) async throws -> (
            coldA: [Int],
            warmA: [Int],
            warmAStaged: Bool,
            warmAConsumed: Bool,
            warmB: [Int],
            warmBStaged: Bool,
            warmBConsumed: Bool,
            saved: Int
        ) {
            let store = BenchCompleteCheckpointStore(segmentBytes: 1 << 20)
            defer { store.close() }
            let salt = "inkling2-bench-prefix"

            func submitAndCollect(
                id: UInt64, prompt: [Int], stageFromStore: Bool
            ) async throws -> (tokens: [Int], staged: Bool, consumed: Bool) {
                let receiptID = CBv2RequestID(id + 1000)
                let engine = try makeInklingEngine(
                    model: model,
                    drafter: useDrafter ? drafter : nil,
                    maxConcurrent: 1,
                    chunk: chunk,
                    maxSequence: max(4096, prompt.count + maxTok + 256),
                    capacityBytes: 4 << 30,
                    prefixStore: store)
                let req = CBv2Request(
                    id: .init(id),
                    promptTokens: prompt,
                    sampling: .init(temperature: 0, seed: 0),
                    maxTokens: maxTok,
                    cacheSalt: salt,
                    prefixCacheReceiptID: receiptID,
                    prefixCheckpointTargetTokens: chunk)
                let collected: CollectedEventStream
                let staged: Bool
                do {
                    staged = stageFromStore ? try store.stage(engine: engine, request: req) : false
                    let stream = try engine.submit(req)
                    collected = try await collectVerifiedEventStream(
                        stream,
                        start: ContinuousClock.now,
                        context: "prefix_cache(\(useDrafter ? "dspark" : "target"),req=\(id))")
                } catch {
                    await engine.shutdown()
                    throw error
                }
                await engine.shutdown()
                store.drainDonations()
                return (collected.tokens, staged, store.wasConsumed(receiptID: receiptID))
            }

            let coldA = try await submitAndCollect(id: 1, prompt: promptA, stageFromStore: false)
            let warmA = try await submitAndCollect(id: 2, prompt: promptA, stageFromStore: true)
            let warmB = try await submitAndCollect(id: 3, prompt: promptB, stageFromStore: true)
            return (
                coldA.tokens,
                warmA.tokens, warmA.staged, warmA.consumed,
                warmB.tokens, warmB.staged, warmB.consumed,
                store.savedCount
            )
        }

        let tSeq = try await execSequence(useDrafter: false)
        let dSeq = try await execSequence(useDrafter: true)
        let targetWarmEqCold = tSeq.warmA == tSeq.coldA
        let dsparkColdEqTarget = dSeq.coldA == tSeq.coldA
        let dsparkWarmEqTarget = dSeq.warmA == tSeq.coldA
        let coldB = try await runSingleRequest(
            model: model, drafter: nil, promptTokens: promptB, maxTokens: maxTok,
            sampling: .init(temperature: 0, seed: 0), chunk: chunk)
        let dsparkBranchEqTarget = dSeq.warmB == tSeq.warmB && tSeq.warmB == coldB.tokens
        tracker.recordPrefixCacheParity(
            targetSaved: tSeq.saved,
            dsparkSaved: dSeq.saved,
            targetWarmAStaged: tSeq.warmAStaged,
            targetWarmBStaged: tSeq.warmBStaged,
            dsparkWarmAStaged: dSeq.warmAStaged,
            dsparkWarmBStaged: dSeq.warmBStaged,
            targetWarmAConsumed: tSeq.warmAConsumed,
            targetWarmBConsumed: tSeq.warmBConsumed,
            dsparkWarmAConsumed: dSeq.warmAConsumed,
            dsparkWarmBConsumed: dSeq.warmBConsumed,
            targetWarmEqCold: targetWarmEqCold,
            dsparkColdEqTarget: dsparkColdEqTarget,
            dsparkWarmEqTarget: dsparkWarmEqTarget,
            dsparkBranchEqTarget: dsparkBranchEqTarget)
        emitJSON([
            "kind": "parity_prefix_cache",
            "label": label,
            "thermal": thermalLabel(),
            "checkpoint_target_tokens": chunk,
            "prefix_a_tokens": promptA.count,
            "prefix_b_tokens": promptB.count,
            "target_branch_matches_cold": tSeq.warmB == coldB.tokens,
            "target_saved_checkpoints": tSeq.saved,
            "dspark_saved_checkpoints": dSeq.saved,
            "target_warm_a_staged": tSeq.warmAStaged,
            "target_warm_b_staged": tSeq.warmBStaged,
            "dspark_warm_a_staged": dSeq.warmAStaged,
            "dspark_warm_b_staged": dSeq.warmBStaged,
            "target_warm_a_consumed": tSeq.warmAConsumed,
            "target_warm_b_consumed": tSeq.warmBConsumed,
            "dspark_warm_a_consumed": dSeq.warmAConsumed,
            "dspark_warm_b_consumed": dSeq.warmBConsumed,
            "target_warm_eq_cold": targetWarmEqCold,
            "dspark_cold_eq_target": dsparkColdEqTarget,
            "dspark_warm_eq_target": dsparkWarmEqTarget,
            "dspark_branch_eq_target": dsparkBranchEqTarget,
            "target_cold_a_sha256": tokenSHA256(tSeq.coldA),
            "target_warm_a_sha256": tokenSHA256(tSeq.warmA),
            "dspark_cold_a_sha256": tokenSHA256(dSeq.coldA),
            "dspark_warm_a_sha256": tokenSHA256(dSeq.warmA),
            "target_warm_b_sha256": tokenSHA256(tSeq.warmB),
            "dspark_warm_b_sha256": tokenSHA256(dSeq.warmB),
        ])
    }

    static func runVisionMixedParity(
        model: Inkling2VLM,
        drafter: Inkling2DSparkDrafter,
        processor: Inkling2Processor,
        textPrompt: [Int],
        label: String,
        chunk: Int,
        maxTok: Int,
        tracker: inout ParityFailureTracker
    ) async throws {
        let receipt = try await prepareVisionPrompt(
            model: model, processor: processor, image: ProofImages.receipt(),
            question: "Read the store name and total from this receipt.")
        let swatch = try await prepareVisionPrompt(
            model: model, processor: processor, image: ProofImages.swatchCard(),
            question: "List the numbered color swatches shown in this image.")

        func runMixed(useDrafter: Bool) async throws -> ([[Int]], CBv2MTPMetrics?) {
            let engine = try makeInklingEngine(
                model: model,
                drafter: useDrafter ? drafter : nil,
                maxConcurrent: 3,
                chunk: chunk,
                maxSequence: 8192,
                capacityBytes: 4 << 30)
            let requests: [CBv2Request] = [
                CBv2Request(
                    id: .init(1), promptTokens: textPrompt,
                    sampling: .init(temperature: 0, seed: 0), maxTokens: maxTok,
                    prefixCacheEnabled: false),
                CBv2Request(
                    id: .init(2), promptTokens: receipt.tokens,
                    sampling: .init(temperature: 0, seed: 0), maxTokens: maxTok,
                    prefixCacheEnabled: false, multimodal: receipt.multimodal),
                CBv2Request(
                    id: .init(3), promptTokens: swatch.tokens,
                    sampling: .init(temperature: 0, seed: 0), maxTokens: maxTok,
                    prefixCacheEnabled: false, multimodal: swatch.multimodal),
            ]
            let streams: [AsyncStream<CBv2Event>]
            do {
                streams = try requests.map { try engine.submit($0) }
            } catch {
                await engine.shutdown()
                throw error
            }
            let requestNames = ["text", "receipt", "swatch"]
            let roleLabel = useDrafter ? "dspark" : "target"
            var outputs = Array(repeating: [Int](), count: streams.count)
            do {
                let start = ContinuousClock.now
                try await withThrowingTaskGroup(of: (Int, [Int]).self) { group in
                    for (index, stream) in streams.enumerated() {
                        let reqName = requestNames[index]
                        group.addTask {
                            let collected = try await collectVerifiedEventStream(
                                stream,
                                start: start,
                                context: "vision_mixed(\(roleLabel),\(reqName))")
                            return (index, collected.tokens)
                        }
                    }
                    for try await (index, toks) in group {
                        outputs[index] = toks
                    }
                }
            } catch {
                await engine.shutdown()
                throw error
            }
            let metrics = engine.mtpMetricsSnapshot()
            await engine.shutdown()
            return (outputs, metrics)
        }

        let (off, _) = try await runMixed(useDrafter: false)
        let (on, metrics) = try await runMixed(useDrafter: true)
        let act = SpeculationActivity(metrics)
        let textExact = on[0] == off[0]
        let receiptExact = on[1] == off[1]
        let swatchExact = on[2] == off[2]
        tracker.recordVisionMixedParity(
            textExact: textExact, receiptExact: receiptExact, swatchExact: swatchExact)
        tracker.recordSpeculationActive(caseName: "vision_mixed", metrics: metrics)
        emitJSON([
            "kind": "parity_vision_mixed",
            "label": label,
            "thermal": thermalLabel(),
            "text_exact_parity": textExact,
            "receipt_image_exact_parity": receiptExact,
            "swatch_image_exact_parity": swatchExact,
            "speculation_active": act.active,
            "text_sha256": tokenSHA256(on[0]),
            "receipt_sha256": tokenSHA256(on[1]),
            "swatch_sha256": tokenSHA256(on[2]),
            "drafted_tokens": act.draftedTokens,
            "accepted_tokens": act.acceptedTokens,
            "rounds": act.rounds,
            "rectangular_rounds": act.rectangularRounds,
        ])
    }

    // MARK: - Mode: diag-parity (Kill-Switch Verification)

    static func runDiagParity(
        model: Inkling2VLM,
        drafter: Inkling2DSparkDrafter?,
        tokenizer: any MLXLMCommon.Tokenizer,
        label: String,
        chunk: Int,
        env: [String: String]
    ) async throws {
        guard let drafter else {
            fputs("Error: diag-parity requires inline DSpark drafter.\n", stderr)
            Foundation.exit(2)
        }
        let which = env["DIAG_PROMPT"] ?? "all"
        let maxTok = Int(env["DIAG_MAX_TOKENS"] ?? "192") ?? 192
        let selected =
            which == "all"
            ? Array(standardPrompts.prefix(3))
            : standardPrompts.filter { $0.name == which }
        let cases = selected.isEmpty ? [standardPrompts[0]] : selected
        let overrides = activeInklingEnvSnapshot(env)
        var tracker = ParityFailureTracker()

        for item in cases {
            let pTokens = try renderTextPrompt(item.text, tokenizer: tokenizer)
            let targetRef = try await runSingleRequest(
                model: model, drafter: nil, promptTokens: pTokens, maxTokens: maxTok,
                sampling: .init(temperature: 0, seed: 0), chunk: chunk)
            let spec = try await runSingleRequest(
                model: model, drafter: drafter, promptTokens: pTokens, maxTokens: maxTok,
                sampling: .init(temperature: 0, seed: 0), chunk: chunk)
            let caseName = "diag/\(item.name)"
            let act = SpeculationActivity(spec.mtpMetrics)
            let exactParity = spec.tokens == targetRef.tokens
            tracker.recordExactParity(caseName: caseName, exactParity: exactParity)
            tracker.recordSpeculationActive(caseName: caseName, metrics: spec.mtpMetrics)
            emitJSON([
                "kind": "diag_parity",
                "label": label,
                "prompt_name": item.name,
                "thermal": thermalLabel(),
                "exact_parity": exactParity,
                "speculation_active": act.active,
                "first_diff_idx": firstDiffIndex(spec.tokens, targetRef.tokens),
                "target_sha256": tokenSHA256(targetRef.tokens),
                "dspark_sha256": tokenSHA256(spec.tokens),
                "target_tok_s": targetRef.decodeTokS,
                "dspark_tok_s": spec.decodeTokS,
                "acceptance_rate": act.acceptanceRate,
                "drafted_tokens": act.draftedTokens,
                "accepted_tokens": act.acceptedTokens,
                "rounds": act.rounds,
                "rectangular_rounds": act.rectangularRounds,
                "serial_rounds": act.serialRounds,
                "prefold_windows": act.prefoldWindows,
                "dspark_peak_gib": gib(spec.peakMemBytes),
                "dspark_active_gib": gib(spec.activeMemBytes),
                "dspark_cache_gib": gib(Memory.cacheMemory),
                "dspark_footprint_gib": gib(spec.footprintBytes),
                "env_overrides": overrides,
            ])
        }

        emitJSON([
            "kind": "parity_summary",
            "label": label,
            "suite": "diag-parity",
            "passed": tracker.passed,
            "failed_count": tracker.failures.count,
            "failed_cases": tracker.failures,
        ])
        if !tracker.passed {
            fputs(
                "diag-parity failed (\(tracker.failures.count) case(s)): \(tracker.failures.joined(separator: ", "))\n",
                stderr)
            Foundation.exit(1)
        }
    }

    // MARK: - Mode: bench-single

    static func runBenchSingle(
        model: Inkling2VLM,
        modelURL: URL,
        noDrafter: Bool,
        tokenizer: any MLXLMCommon.Tokenizer,
        label: String,
        chunk: Int,
        env: [String: String]
    ) async throws {
        let codePrompt = try renderTextPrompt(standardPrompts[0].text, tokenizer: tokenizer)
        let mathPrompt = try renderTextPrompt(standardPrompts[1].text, tokenizer: tokenizer)
        let filler = tokenizer.encode(
            text:
                "Apple Silicon unified memory enables high-bandwidth local inference for dense and mixture-of-experts transformers. ",
            addSpecialTokens: false)
        let long2048 = makeRepeatedPrompt(base: codePrompt, filler: filler, targetLength: 2048)
        let long4096 = makeRepeatedPrompt(base: codePrompt, filler: filler, targetLength: 4096)
        let short256 = Array(long2048.prefix(256))

        // Target-only warmup before loading/prewarming drafter so `physFootprintBytes()`
        // reflects the uncontaminated target-only baseline.
        _ = try await runSingleRequest(
            model: model, drafter: nil, promptTokens: short256, maxTokens: 32, chunk: chunk)

        // 1. Target decode
        await waitForNominalThermalIfRequested(env: env)
        let dec = try await runSingleRequest(
            model: model, drafter: nil, promptTokens: short256, maxTokens: 264, chunk: chunk)
        let decTps = computeDecodeTokS(stamps: dec.stamps)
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

        // 2. 2048 & 4096 prefill on fixed chunk grid
        for (len, prompt) in [(2048, long2048), (4096, long4096)] {
            await waitForNominalThermalIfRequested(env: env)
            let pref = try await runSingleRequest(
                model: model, drafter: nil, promptTokens: prompt, maxTokens: 4, chunk: chunk)
            emitJSON([
                "kind": "single_prefill_\(len)",
                "label": label,
                "prompt_tokens": len,
                "chunk_size": chunk,
                "thermal": thermalLabel(),
                "prefill_tok_s": safeRate(count: len, seconds: pref.ttft),
                "ttft_s": pref.ttft,
                "active_gib": gib(pref.activeMemBytes),
                "cache_gib": gib(Memory.cacheMemory),
                "peak_gib": gib(pref.peakMemBytes),
                "footprint_gib": gib(pref.footprintBytes),
            ])
        }

        let matched = [("code", codePrompt), ("math", mathPrompt)]
        var references: [String: [Int]] = [:]
        for (name, prompt) in matched {
            await waitForNominalThermalIfRequested(env: env)
            let run = try await runSingleRequest(
                model: model, drafter: nil, promptTokens: prompt, maxTokens: 256,
                sampling: .init(temperature: 0, seed: 0), chunk: chunk)
            references[name] = run.tokens
            emitJSON(["kind": "single_target_\(name)", "label": label,
                      "decode_tok_s": computeDecodeTokS(stamps: run.stamps), "ttft_s": run.ttft])
        }
        // 3. Load/prewarm DSpark drafter only after target-only baseline finishes.
        if let drafter = try loadDrafterIfNeeded(
            modelURL: modelURL, model: model, noDrafter: noDrafter, chunk: chunk)
        {
            _ = try await runSingleRequest(
                model: model, drafter: drafter, promptTokens: short256, maxTokens: 32, chunk: chunk)
            for (name, pTokens) in matched {
                await waitForNominalThermalIfRequested(env: env)
                let spec = try await runSingleRequest(
                    model: model, drafter: drafter, promptTokens: pTokens, maxTokens: 256,
                    sampling: .init(temperature: 0, seed: 0), chunk: chunk)
                let act = SpeculationActivity(spec.mtpMetrics)
                guard act.active, references[name] == spec.tokens else {
                    fputs("Error: single_dspark_\(name) inactive or token mismatch.\n", stderr)
                    Foundation.exit(1)
                }
                emitJSON([
                    "kind": "single_dspark_\(name)",
                    "label": label,
                    "thermal": thermalLabel(),
                    "dspark_tok_s": computeDecodeTokS(stamps: spec.stamps),
                    "ttft_s": spec.ttft,
                    "speculation_active": act.active,
                    "acceptance_rate": act.acceptanceRate,
                    "mean_tokens_per_round": act.meanTokensPerRound,
                    "drafted_tokens": act.draftedTokens,
                    "accepted_tokens": act.acceptedTokens,
                    "rounds": act.rounds,
                    "rectangular_rounds": act.rectangularRounds,
                    "prefold_windows": act.prefoldWindows,
                    "active_gib": gib(spec.activeMemBytes),
                    "cache_gib": gib(Memory.cacheMemory),
                    "peak_gib": gib(spec.peakMemBytes),
                    "footprint_gib": gib(spec.footprintBytes),
                ])
            }
        }
    }

    // MARK: - Mode: concurrency-suite

    static func runConcurrencySuite(
        model: Inkling2VLM,
        modelURL: URL,
        noDrafter: Bool,
        tokenizer: any MLXLMCommon.Tokenizer,
        label: String,
        chunk: Int,
        config: ConcurrencySuiteConfig,
        env: [String: String]
    ) async throws {
        let allPrompts = try concurrencyPrompts.map {
            try renderTextPrompt($0, tokenizer: tokenizer)
        }
        let levels = config.levels
        let sweepKind = config.sweepKind
        let maxTok = config.maxTokens

        // Run all target-only concurrency levels BEFORE loading/prewarming drafter so
        // `physFootprintBytes()` is uncontaminated by drafter weights/prewarm.
        var targetTokensByLevelIndex: [Int: [[Int]]] = [:]
        if sweepKind == .both || sweepKind == .target {
            _ = try await runSingleRequest(
                model: model, drafter: nil, promptTokens: allPrompts[0], maxTokens: 32,
                chunk: chunk)
            for (levelIdx, c) in levels.enumerated() {
                let batch = (0 ..< c).map { allPrompts[$0 % allPrompts.count] }
                await waitForNominalThermalIfRequested(env: env)
                let r = try await runConcurrentBatch(
                    model: model, drafter: nil, prompts: batch, maxTokens: maxTok, chunk: chunk)
                targetTokensByLevelIndex[levelIdx] = r.perReqTokens
                emitJSON([
                    "kind": "concurrency_target",
                    "label": label,
                    "concurrency": c,
                    "thermal": thermalLabel(),
                    "wall_s": r.wallSeconds,
                    "decode_wall_s": r.decodeWallSeconds,
                    "total_tokens": r.totalTokens,
                    "agg_wall_tok_s": safeRate(count: r.totalTokens, seconds: r.wallSeconds),
                    "agg_decode_tok_s": safeRate(
                        count: r.totalDecodeTokens, seconds: r.decodeWallSeconds),
                    "mean_per_req_tok_s": r.perReqTokS.reduce(0, +) / Double(max(c, 1)),
                    "median_ttft_s": median(r.ttfts),
                    "per_req_sha256": r.perReqTokens.map(tokenSHA256),
                    "active_gib": gib(r.activeMemBytes),
                    "cache_gib": gib(Memory.cacheMemory),
                    "peak_gib": gib(r.peakMemBytes),
                    "footprint_gib": gib(r.footprintBytes),
                ])
            }
        }

        if sweepKind == .both || sweepKind == .dspark {
            guard
                let drafter = try loadDrafterIfNeeded(
                    modelURL: modelURL, model: model, noDrafter: noDrafter, chunk: chunk)
            else {
                fputs(
                    "\(CLIParseError.drafterRequiredForConcurrencySuite(sweepKind.rawValue))\n",
                    stderr)
                Foundation.exit(2)
            }
            var tracker = ParityFailureTracker()
            _ = try await runSingleRequest(
                model: model, drafter: drafter, promptTokens: allPrompts[0], maxTokens: 32,
                chunk: chunk)
            for (levelIdx, c) in levels.enumerated() {
                let batch = (0 ..< c).map { allPrompts[$0 % allPrompts.count] }
                await waitForNominalThermalIfRequested(env: env)
                let r = try await runConcurrentBatch(
                    model: model, drafter: drafter, prompts: batch, maxTokens: maxTok, chunk: chunk)
                let act = SpeculationActivity(r.mtpMetrics)
                var record: [String: Any] = [
                    "kind": "concurrency_dspark",
                    "label": label,
                    "concurrency": c,
                    "thermal": thermalLabel(),
                    "wall_s": r.wallSeconds,
                    "decode_wall_s": r.decodeWallSeconds,
                    "total_tokens": r.totalTokens,
                    "agg_wall_tok_s": safeRate(count: r.totalTokens, seconds: r.wallSeconds),
                    "agg_decode_tok_s": safeRate(
                        count: r.totalDecodeTokens, seconds: r.decodeWallSeconds),
                    "mean_per_req_tok_s": r.perReqTokS.reduce(0, +) / Double(max(c, 1)),
                    "median_ttft_s": median(r.ttfts),
                    "speculation_active": act.active,
                    "acceptance_rate": act.acceptanceRate,
                    "mean_tokens_per_round": act.meanTokensPerRound,
                    "drafted_tokens": act.draftedTokens,
                    "accepted_tokens": act.acceptedTokens,
                    "rounds": act.rounds,
                    "rectangular_rounds": act.rectangularRounds,
                    "serial_rounds": act.serialRounds,
                    "prefold_windows": act.prefoldWindows,
                    "active_gib": gib(r.activeMemBytes),
                    "cache_gib": gib(Memory.cacheMemory),
                    "peak_gib": gib(r.peakMemBytes),
                    "footprint_gib": gib(r.footprintBytes),
                ]
                if sweepKind == .both {
                    let targetTokens = targetTokensByLevelIndex[levelIdx] ?? []
                    let outcome = evaluateConcurrencyParity(
                        concurrency: c,
                        targetTokens: targetTokens,
                        dsparkTokens: r.perReqTokens,
                        metrics: r.mtpMetrics)
                    tracker.recordConcurrencyParity(outcome, metrics: r.mtpMetrics)
                    record["exact_parity"] = outcome.exactParity
                    record["matched_requests"] = outcome.matchedRequests
                    record["per_req_exact_parity"] = outcome.perRequestExact
                    record["per_req_first_diff_idx"] = outcome.firstDiffIndices
                    record["target_per_req_sha256"] = outcome.targetSHA256s
                    record["dspark_per_req_sha256"] = outcome.dsparkSHA256s
                } else {
                    tracker.recordSpeculationActive(
                        caseName: "concurrency/c=\(c)", metrics: r.mtpMetrics)
                    record["per_req_sha256"] = r.perReqTokens.map(tokenSHA256)
                }
                emitJSON(record)
            }
            if let summary = concurrencySummaryRecord(
                label: label, sweepKind: sweepKind, tracker: tracker)
            {
                emitJSON(summary)
            }
            if !tracker.passed {
                fputs(
                    "Concurrency \(sweepKind == .both ? "parity" : "speculation") suite FAILED (\(tracker.failures.count) check(s)): "
                        + tracker.failures.joined(separator: ", ") + "\n",
                    stderr)
                Foundation.exit(tracker.exitCode)
            }
        }
    }
}
