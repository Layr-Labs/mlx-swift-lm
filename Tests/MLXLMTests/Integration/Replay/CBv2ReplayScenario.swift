import Foundation
import MLXLMCommon

/// Errors thrown by the deterministic replay harness. Every case names the
/// invalid input or stalled condition; the harness never repairs a scenario.
enum CBv2ReplayError: Error, Equatable, CustomStringConvertible, Sendable {
    case unsupportedSchemaVersion(Int)
    case unsupportedTranscriptSchemaVersion(Int)
    case emptyScenarioName
    case emptyRequests
    case invalidCycles(Int)
    case duplicateRequestLabel(String)
    case missingPrompt(label: String)
    case ambiguousPrompt(label: String)
    case invalidPromptLength(label: String, length: Int)
    case promptTokenOutOfRange(label: String, token: Int, vocab: Int)
    case invalidStopToken(label: String, token: Int, vocab: Int)
    case invalidMaxTokens(label: String)
    case invalidSampling(label: String, field: String)
    case sampledRequestRequiresSeed(label: String)
    case invalidScheduler(String)
    case invalidFixture(String)
    case unsupportedPrefixCacheForFixture(String)
    case invalidPrefixBlockSize(Int)
    case eventsNotOrdered(atStep: Int, previous: Int)
    case eventOutsideScriptedCycles(atStep: Int, cycles: Int)
    case invalidEvent(String)
    case unknownRequestInEvent(label: String)
    case duplicateSubmit(label: String)
    case missingSubmit(label: String)
    case cancelBeforeSubmit(label: String)
    case duplicateCancel(label: String)
    case waitPrefixEntryRequiresPrefixCache
    case invalidWaitCount(Int)
    case engineStalled(String)
    case unfinishedRequest(label: String)
    case missingUsage(label: String)

    var description: String {
        switch self {
        case .unsupportedSchemaVersion(let version):
            return "unsupported replay scenario schema version \(version)"
        case .unsupportedTranscriptSchemaVersion(let version):
            return "unsupported replay transcript schema version \(version)"
        case .emptyScenarioName:
            return "replay scenario name must not be empty"
        case .emptyRequests:
            return "replay scenario must declare at least one request"
        case .invalidCycles(let cycles):
            return "replay scenario cycles must be in 0...10000, got \(cycles)"
        case .duplicateRequestLabel(let label):
            return "duplicate request label '\(label)'"
        case .missingPrompt(let label):
            return "request '\(label)' has no prompt tokens or prompt length/seed"
        case .ambiguousPrompt(let label):
            return "request '\(label)' sets both explicit prompt tokens and a generated prompt"
        case .invalidPromptLength(let label, let length):
            return "request '\(label)' prompt length must be positive, got \(length)"
        case .promptTokenOutOfRange(let label, let token, let vocab):
            return "request '\(label)' prompt token \(token) is outside 0..<\(vocab)"
        case .invalidStopToken(let label, let token, let vocab):
            return "request '\(label)' stop token \(token) is outside 0..<\(vocab)"
        case .invalidMaxTokens(let label):
            return "request '\(label)' maxTokens must not be negative"
        case .invalidSampling(let label, let field):
            return "request '\(label)' has invalid sampling field \(field)"
        case .sampledRequestRequiresSeed(let label):
            return "request '\(label)' uses temperature > 0 without a fixed seed"
        case .invalidScheduler(let field):
            return "invalid replay scheduler field \(field)"
        case .invalidFixture(let field):
            return "invalid replay fixture field \(field)"
        case .unsupportedPrefixCacheForFixture(let fixture):
            return "prefixCache is not supported for fixture '\(fixture)'"
        case .invalidPrefixBlockSize(let size):
            return "prefixBlockSize must be positive, got \(size)"
        case .eventsNotOrdered(let atStep, let previous):
            return "replay event atStep \(atStep) follows atStep \(previous)"
        case .eventOutsideScriptedCycles(let atStep, let cycles):
            return "replay event atStep \(atStep) is outside the \(cycles) scripted cycles"
        case .invalidEvent(let reason):
            return "invalid replay event: \(reason)"
        case .unknownRequestInEvent(let label):
            return "replay event names unknown request '\(label)'"
        case .duplicateSubmit(let label):
            return "request '\(label)' is submitted more than once"
        case .missingSubmit(let label):
            return "request '\(label)' is never submitted"
        case .cancelBeforeSubmit(let label):
            return "request '\(label)' is cancelled before it is submitted"
        case .duplicateCancel(let label):
            return "request '\(label)' is cancelled more than once"
        case .waitPrefixEntryRequiresPrefixCache:
            return "waitPrefixEntries requires fixture.prefixCache = true"
        case .invalidWaitCount(let count):
            return "waitPrefixEntries count must be at least 1, got \(count)"
        case .engineStalled(let reason):
            return "engine stalled during replay: \(reason)"
        case .unfinishedRequest(let label):
            return "request '\(label)' did not finish"
        case .missingUsage(let label):
            return "request '\(label)' finished without usage"
        }
    }
}

/// Deterministic cross-platform PRNG for generated prompts.
struct CBv2ReplaySplitMix64: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        self.state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

struct CBv2ReplayFixture: Codable, Equatable, Sendable {
    enum Model: String, Codable, Equatable, Sendable {
        case tinyTestModel = "tiny_test_model"
        case scripted
    }

    var model: Model
    var seed: UInt64?
    var headDim: Int?
    var stackedSlidingFull: Bool?
    var vocab: Int?
    var prefixCache: Bool?
    var prefixBlockSize: Int?

    init(
        model: Model = .tinyTestModel,
        seed: UInt64? = nil,
        headDim: Int? = nil,
        stackedSlidingFull: Bool? = nil,
        vocab: Int? = nil,
        prefixCache: Bool? = nil,
        prefixBlockSize: Int? = nil
    ) {
        self.model = model
        self.seed = seed
        self.headDim = headDim
        self.stackedSlidingFull = stackedSlidingFull
        self.vocab = vocab
        self.prefixCache = prefixCache
        self.prefixBlockSize = prefixBlockSize
    }

    private enum CodingKeys: String, CodingKey {
        case model, seed, headDim, stackedSlidingFull, vocab, prefixCache, prefixBlockSize
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        model = try container.decode(Model.self, forKey: .model)
        seed = try container.decodeIfPresent(UInt64.self, forKey: .seed)
        headDim = try container.decodeIfPresent(Int.self, forKey: .headDim)
        stackedSlidingFull = try container.decodeIfPresent(Bool.self, forKey: .stackedSlidingFull)
        vocab = try container.decodeIfPresent(Int.self, forKey: .vocab)
        prefixCache = try container.decodeIfPresent(Bool.self, forKey: .prefixCache)
        prefixBlockSize = try container.decodeIfPresent(Int.self, forKey: .prefixBlockSize)
    }

    var resolvedSeed: UInt64 { seed ?? 0xC0FFEE }
    var resolvedHeadDim: Int { headDim ?? 16 }
    var resolvedStackedSlidingFull: Bool { stackedSlidingFull ?? false }
    var resolvedPrefixCache: Bool { prefixCache ?? false }
    var resolvedPrefixBlockSize: Int { prefixBlockSize ?? 8 }
    var resolvedVocab: Int { model == .scripted ? (vocab ?? 64) : 128 }
}

struct CBv2ReplayScheduler: Codable, Equatable, Sendable {
    var maxConcurrentRequests: Int
    var maxBatchedTokensPerStep: Int
    var prefillChunkSize: Int
    var maxWaiting: Int

    init(
        maxConcurrentRequests: Int = 4,
        maxBatchedTokensPerStep: Int = 256,
        prefillChunkSize: Int = 16,
        maxWaiting: Int = 16
    ) {
        self.maxConcurrentRequests = maxConcurrentRequests
        self.maxBatchedTokensPerStep = maxBatchedTokensPerStep
        self.prefillChunkSize = prefillChunkSize
        self.maxWaiting = maxWaiting
    }

    private enum CodingKeys: String, CodingKey {
        case maxConcurrentRequests, maxBatchedTokensPerStep, prefillChunkSize, maxWaiting
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        maxConcurrentRequests =
            try container.decodeIfPresent(Int.self, forKey: .maxConcurrentRequests) ?? 4
        maxBatchedTokensPerStep =
            try container.decodeIfPresent(Int.self, forKey: .maxBatchedTokensPerStep) ?? 256
        prefillChunkSize =
            try container.decodeIfPresent(Int.self, forKey: .prefillChunkSize) ?? 16
        maxWaiting = try container.decodeIfPresent(Int.self, forKey: .maxWaiting) ?? 16
    }
}

struct CBv2ReplayRequestSpec: Codable, Equatable, Sendable {
    var label: String
    var promptTokens: [Int]?
    var promptLength: Int?
    var promptSeed: UInt64?
    var maxTokens: Int
    var temperature: Float
    var topP: Float
    var topK: Int
    var seed: UInt64?
    var stopTokens: [Int]
    var priority: Int

    init(
        label: String,
        promptTokens: [Int]? = nil,
        promptLength: Int? = nil,
        promptSeed: UInt64? = nil,
        maxTokens: Int,
        temperature: Float = 0,
        topP: Float = 1,
        topK: Int = 0,
        seed: UInt64? = nil,
        stopTokens: [Int] = [],
        priority: Int = 0
    ) {
        self.label = label
        self.promptTokens = promptTokens
        self.promptLength = promptLength
        self.promptSeed = promptSeed
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.seed = seed
        self.stopTokens = stopTokens
        self.priority = priority
    }

    private enum CodingKeys: String, CodingKey {
        case label, promptTokens, promptLength, promptSeed, maxTokens, temperature, topP, topK
        case seed, stopTokens, priority
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        label = try container.decode(String.self, forKey: .label)
        promptTokens = try container.decodeIfPresent([Int].self, forKey: .promptTokens)
        promptLength = try container.decodeIfPresent(Int.self, forKey: .promptLength)
        promptSeed = try container.decodeIfPresent(UInt64.self, forKey: .promptSeed)
        maxTokens = try container.decode(Int.self, forKey: .maxTokens)
        temperature = try container.decodeIfPresent(Float.self, forKey: .temperature) ?? 0
        topP = try container.decodeIfPresent(Float.self, forKey: .topP) ?? 1
        topK = try container.decodeIfPresent(Int.self, forKey: .topK) ?? 0
        seed = try container.decodeIfPresent(UInt64.self, forKey: .seed)
        stopTokens = try container.decodeIfPresent([Int].self, forKey: .stopTokens) ?? []
        priority = try container.decodeIfPresent(Int.self, forKey: .priority) ?? 0
    }
}

struct CBv2ReplayEvent: Codable, Equatable, Sendable {
    enum Kind: String, Codable, Equatable, Sendable {
        case submit
        case cancel
        case waitPrefixEntries = "wait_prefix_entries"
    }

    var atStep: Int
    var kind: Kind
    var request: String?
    var count: Int?

    init(atStep: Int, kind: Kind, request: String? = nil, count: Int? = nil) {
        self.atStep = atStep
        self.kind = kind
        self.request = request
        self.count = count
    }
}

struct CBv2ReplayScenario: Codable, Equatable, Sendable {
    static let currentSchemaVersion = 1

    var schemaVersion: Int
    var name: String
    var fixture: CBv2ReplayFixture
    var scheduler: CBv2ReplayScheduler
    var cycles: Int
    var requests: [CBv2ReplayRequestSpec]
    var events: [CBv2ReplayEvent]

    init(
        schemaVersion: Int = currentSchemaVersion,
        name: String,
        fixture: CBv2ReplayFixture = CBv2ReplayFixture(),
        scheduler: CBv2ReplayScheduler = CBv2ReplayScheduler(),
        cycles: Int,
        requests: [CBv2ReplayRequestSpec],
        events: [CBv2ReplayEvent]
    ) {
        self.schemaVersion = schemaVersion
        self.name = name
        self.fixture = fixture
        self.scheduler = scheduler
        self.cycles = cycles
        self.requests = requests
        self.events = events
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion, name, fixture, scheduler, cycles, requests, events
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        schemaVersion = try container.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        name = try container.decode(String.self, forKey: .name)
        fixture =
            try container.decodeIfPresent(CBv2ReplayFixture.self, forKey: .fixture)
            ?? CBv2ReplayFixture()
        scheduler =
            try container.decodeIfPresent(CBv2ReplayScheduler.self, forKey: .scheduler)
            ?? CBv2ReplayScheduler()
        cycles = try container.decode(Int.self, forKey: .cycles)
        requests = try container.decode([CBv2ReplayRequestSpec].self, forKey: .requests)
        events = try container.decode([CBv2ReplayEvent].self, forKey: .events)
    }

    func validate() throws {
        guard schemaVersion == Self.currentSchemaVersion else {
            throw CBv2ReplayError.unsupportedSchemaVersion(schemaVersion)
        }
        guard !name.isEmpty else { throw CBv2ReplayError.emptyScenarioName }
        guard !requests.isEmpty else { throw CBv2ReplayError.emptyRequests }
        guard cycles >= 0, cycles <= 10_000 else { throw CBv2ReplayError.invalidCycles(cycles) }
        try validateFixture()
        try validateScheduler()

        let vocab = fixture.resolvedVocab
        var specs: [String: CBv2ReplayRequestSpec] = [:]
        for spec in requests {
            guard specs[spec.label] == nil else {
                throw CBv2ReplayError.duplicateRequestLabel(spec.label)
            }
            specs[spec.label] = spec
            guard spec.maxTokens >= 0 else {
                throw CBv2ReplayError.invalidMaxTokens(label: spec.label)
            }
            guard spec.temperature >= 0 else {
                throw CBv2ReplayError.invalidSampling(label: spec.label, field: "temperature")
            }
            guard spec.topP > 0, spec.topP <= 1 else {
                throw CBv2ReplayError.invalidSampling(label: spec.label, field: "topP")
            }
            guard spec.topK >= 0 else {
                throw CBv2ReplayError.invalidSampling(label: spec.label, field: "topK")
            }
            if spec.temperature > 0, spec.seed == nil {
                throw CBv2ReplayError.sampledRequestRequiresSeed(label: spec.label)
            }
            if let tokens = spec.promptTokens {
                if spec.promptLength != nil || spec.promptSeed != nil {
                    throw CBv2ReplayError.ambiguousPrompt(label: spec.label)
                }
                guard !tokens.isEmpty else {
                    throw CBv2ReplayError.missingPrompt(label: spec.label)
                }
                for token in tokens where token < 0 || token >= vocab {
                    throw CBv2ReplayError.promptTokenOutOfRange(
                        label: spec.label, token: token, vocab: vocab)
                }
            } else if let length = spec.promptLength, spec.promptSeed != nil {
                guard length > 0 else {
                    throw CBv2ReplayError.invalidPromptLength(label: spec.label, length: length)
                }
            } else {
                throw CBv2ReplayError.missingPrompt(label: spec.label)
            }
            for token in spec.stopTokens where token < 0 || token >= vocab {
                throw CBv2ReplayError.invalidStopToken(
                    label: spec.label, token: token, vocab: vocab)
            }
        }

        var submittedAt: [String: Int] = [:]
        var cancelled: Set<String> = []
        var previousStep = -1
        for event in events {
            guard event.atStep >= 0 else {
                throw CBv2ReplayError.invalidEvent("negative atStep \(event.atStep)")
            }
            guard event.atStep >= previousStep else {
                throw CBv2ReplayError.eventsNotOrdered(atStep: event.atStep, previous: previousStep)
            }
            previousStep = event.atStep
            guard event.atStep < cycles else {
                throw CBv2ReplayError.eventOutsideScriptedCycles(
                    atStep: event.atStep, cycles: cycles)
            }
            switch event.kind {
            case .submit:
                guard let label = event.request, specs[label] != nil else {
                    throw CBv2ReplayError.unknownRequestInEvent(label: event.request ?? "<nil>")
                }
                guard submittedAt[label] == nil else {
                    throw CBv2ReplayError.duplicateSubmit(label: label)
                }
                guard event.count == nil else {
                    throw CBv2ReplayError.invalidEvent("submit cannot set count")
                }
                submittedAt[label] = event.atStep
            case .cancel:
                guard let label = event.request, specs[label] != nil else {
                    throw CBv2ReplayError.unknownRequestInEvent(label: event.request ?? "<nil>")
                }
                guard !cancelled.contains(label) else {
                    throw CBv2ReplayError.duplicateCancel(label: label)
                }
                guard let submitStep = submittedAt[label], event.atStep > submitStep else {
                    throw CBv2ReplayError.cancelBeforeSubmit(label: label)
                }
                guard event.count == nil else {
                    throw CBv2ReplayError.invalidEvent("cancel cannot set count")
                }
                cancelled.insert(label)
            case .waitPrefixEntries:
                guard fixture.resolvedPrefixCache else {
                    throw CBv2ReplayError.waitPrefixEntryRequiresPrefixCache
                }
                guard event.request == nil else {
                    throw CBv2ReplayError.invalidEvent("waitPrefixEntries cannot name a request")
                }
                guard let count = event.count, count >= 1 else {
                    throw CBv2ReplayError.invalidWaitCount(event.count ?? 0)
                }
            }
        }
        for spec in requests where submittedAt[spec.label] == nil {
            throw CBv2ReplayError.missingSubmit(label: spec.label)
        }
    }

    private func validateFixture() throws {
        switch fixture.model {
        case .tinyTestModel:
            guard fixture.vocab == nil else {
                throw CBv2ReplayError.invalidFixture("vocab is fixed for tiny_test_model")
            }
            guard fixture.resolvedHeadDim > 0 else {
                throw CBv2ReplayError.invalidFixture("headDim")
            }
            guard fixture.headDim == nil || fixture.headDim == 16 || fixture.headDim == 64 else {
                throw CBv2ReplayError.invalidFixture("headDim must be 16 or 64")
            }
            if fixture.resolvedPrefixCache, fixture.resolvedPrefixBlockSize <= 0 {
                throw CBv2ReplayError.invalidPrefixBlockSize(fixture.resolvedPrefixBlockSize)
            }
        case .scripted:
            if fixture.resolvedPrefixCache {
                throw CBv2ReplayError.unsupportedPrefixCacheForFixture(fixture.model.rawValue)
            }
            guard fixture.seed == nil else {
                throw CBv2ReplayError.invalidFixture("seed does not apply to scripted")
            }
            guard fixture.headDim == nil else {
                throw CBv2ReplayError.invalidFixture("headDim does not apply to scripted")
            }
            guard fixture.stackedSlidingFull == nil else {
                throw CBv2ReplayError.invalidFixture(
                    "stackedSlidingFull does not apply to scripted")
            }
            guard fixture.prefixBlockSize == nil else {
                throw CBv2ReplayError.invalidFixture("prefixBlockSize does not apply here")
            }
            let vocab = fixture.resolvedVocab
            guard vocab >= 2, vocab <= 1024 else {
                throw CBv2ReplayError.invalidFixture("scripted vocab must be in 2...1024")
            }
        }
    }

    private func validateScheduler() throws {
        guard scheduler.maxConcurrentRequests >= 1 else {
            throw CBv2ReplayError.invalidScheduler("maxConcurrentRequests")
        }
        guard scheduler.maxBatchedTokensPerStep >= 1 else {
            throw CBv2ReplayError.invalidScheduler("maxBatchedTokensPerStep")
        }
        guard scheduler.prefillChunkSize >= 1 else {
            throw CBv2ReplayError.invalidScheduler("prefillChunkSize")
        }
        guard scheduler.maxWaiting >= 1 else {
            throw CBv2ReplayError.invalidScheduler("maxWaiting")
        }
    }

    func resolvedPrompt(for spec: CBv2ReplayRequestSpec) -> [Int] {
        if let tokens = spec.promptTokens { return tokens }
        var rng = CBv2ReplaySplitMix64(seed: spec.promptSeed ?? 0)
        let length = spec.promptLength ?? 0
        let vocab = fixture.resolvedVocab
        return (0 ..< length).map { _ in Int.random(in: 0 ..< vocab, using: &rng) }
    }

    func makeRequest(for spec: CBv2ReplayRequestSpec, index: Int) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(UInt64(index + 1)),
            promptTokens: resolvedPrompt(for: spec),
            sampling: CBv2SamplingParams(
                temperature: spec.temperature, topP: spec.topP, topK: spec.topK,
                seed: spec.seed),
            maxTokens: spec.maxTokens,
            stopTokens: Set(spec.stopTokens),
            priority: spec.priority)
    }
}
