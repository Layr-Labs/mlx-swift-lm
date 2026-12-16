// scripts/bench-prefix-media-block-keys.swift
//
// Standalone lab-only host CPU microbenchmark for the CBv2BlockHasher v1 and
// v2-media block chains (Libraries/MLXLMCommon/ContinuousBatchingV2/BlockHasher.swift).
// Imports Foundation and CryptoKit only (no MLX, no package build). Compile
// with `swiftc -O` and run on a host; this is not an M5/GPU qualification.
//
// Layout mirrored byte for byte:
//   h_i = SHA256(domain
//                || u32be(len(contract)) || contract
//                || u32be(len(scope)) || scope
//                || parent32
//                || u32be(blockIndex)
//                [|| u32be(36) || identityDigest32 || u32be(firstMediaToken)]
//                || u32be(token_0) || ... || u32be(token_255))
// Blocks with (blockIndex + 1) * blockSize <= firstMediaToken use the v1
// domain and no extra key; later blocks use the v2 media domain and extra key.

import CryptoKit
import Foundation

let blockSize = 256
let tokenCount = 32768  // 128 blocks of 256 tokens
let firstMediaToken = 4096  // block 16 is the first media-overlapping block
let promptContractID = "prompt-contract-bench-v2"
let scopeID = "tenant-bench-scope"
let warmupIterations = 20
let measuredIterations = 100

let domainV1 = Data("darkbloom.prefix-block-chain.v1".utf8)
let domainMedia = Data("darkbloom.prefix-block-chain.v2.media".utf8)
let mediaDigest = Data(SHA256.hash(data: Data("bench-media-identity".utf8)))

let tokens: [UInt32] = (0 ..< tokenCount).map { index in
    UInt32((UInt64(index) &* 2_654_435_761 &+ 12_345) & 0xF_FFFF)
}

@inline(__always)
func appendUInt32BE(_ value: UInt32, to output: inout Data) {
    var bigEndian = value.bigEndian
    withUnsafeBytes(of: &bigEndian) { output.append(contentsOf: $0) }
}

@inline(__always)
func appendLengthPrefixed(_ value: Data, to output: inout Data) {
    appendUInt32BE(UInt32(value.count), to: &output)
    output.append(value)
}

func makeExtraKey(firstMediaToken: Int) -> Data {
    precondition(firstMediaToken >= 0 && UInt64(firstMediaToken) <= UInt64(UInt32.max))
    var data = mediaDigest
    appendUInt32BE(UInt32(firstMediaToken), to: &data)
    return data
}

func blockHash(
    contract: Data = Data(promptContractID.utf8),
    scope: Data = Data(scopeID.utf8),
    parent: Data?,
    blockTokens: ArraySlice<UInt32>,
    blockIndex: UInt32,
    extraKey: Data?,
    domain: Data
) -> Data {
    let extraBytes = extraKey?.count ?? 0
    var input = Data()
    input.reserveCapacity(
        domain.count
            + MemoryLayout<UInt32>.size + contract.count
            + MemoryLayout<UInt32>.size + scope.count
            + SHA256.Digest.byteCount
            + MemoryLayout<UInt32>.size
            + (extraKey == nil ? 0 : MemoryLayout<UInt32>.size + extraBytes)
            + blockTokens.count * MemoryLayout<UInt32>.size)
    input.append(domain)
    appendLengthPrefixed(contract, to: &input)
    appendLengthPrefixed(scope, to: &input)
    if let parent {
        precondition(parent.count == 32)
        input.append(parent)
    } else {
        input.append(Data(repeating: 0, count: 32))
    }
    appendUInt32BE(blockIndex, to: &input)
    if let extraKey {
        appendLengthPrefixed(extraKey, to: &input)
    }
    for token in blockTokens {
        appendUInt32BE(token, to: &input)
    }
    return Data(SHA256.hash(data: input))
}

func chainHashes(mediaFirstToken: Int?, extraKey: Data?) -> [Data] {
    let blocks = tokenCount / blockSize
    var hashes: [Data] = []
    hashes.reserveCapacity(blocks)
    var parent: Data? = nil
    for index in 0 ..< blocks {
        let start = index * blockSize
        let slice = tokens[start ..< start + blockSize]
        let usesMedia: Bool
        if let mediaFirstToken {
            usesMedia = (index + 1) * blockSize > mediaFirstToken
        } else {
            usesMedia = false
        }
        let hash: Data
        if usesMedia {
            hash = blockHash(
                parent: parent, blockTokens: slice, blockIndex: UInt32(index),
                extraKey: extraKey, domain: domainMedia)
        } else {
            hash = blockHash(
                parent: parent, blockTokens: slice, blockIndex: UInt32(index),
                extraKey: nil, domain: domainV1)
        }
        hashes.append(hash)
        parent = hash
    }
    return hashes
}

func hex(_ data: Data) -> String {
    data.map { String(format: "%02x", $0) }.joined()
}

func hashedBytes(mediaFirstToken: Int?, extraKey: Data?) -> Int {
    let contractBytes = promptContractID.utf8.count
    let scopeBytes = scopeID.utf8.count
    let common = 4 + contractBytes + 4 + scopeBytes + 32 + 4 + blockSize * 4
    let v1BlockBytes = domainV1.count + common
    let v2BlockBytes = domainMedia.count + common + 4 + (extraKey?.count ?? 0)
    let blocks = tokenCount / blockSize
    var v2Blocks = 0
    if let mediaFirstToken {
        for index in 0 ..< blocks where (index + 1) * blockSize > mediaFirstToken {
            v2Blocks += 1
        }
    }
    let v1Blocks = blocks - v2Blocks
    return v1Blocks * v1BlockBytes + v2Blocks * v2BlockBytes
}

struct TimingResult {
    let label: String
    let blocks: Int
    let v1Blocks: Int
    let v2Blocks: Int
    let minMicrosPerBlock: Double
    let medianMicrosPerBlock: Double
    let meanMicrosPerBlock: Double
    let medianMBPerSecond: Double
    let maxMBPerSecond: Double
    let firstHex: String
    let lastHex: String
}

func measure(label: String, mediaFirstToken: Int?) -> TimingResult {
    let extraKey = mediaFirstToken.map(makeExtraKey)
    let blocks = tokenCount / blockSize
    var v2Blocks = 0
    if let mediaFirstToken {
        for index in 0 ..< blocks where (index + 1) * blockSize > mediaFirstToken {
            v2Blocks += 1
        }
    }
    let totalBytes = hashedBytes(mediaFirstToken: mediaFirstToken, extraKey: extraKey)

    for _ in 0 ..< warmupIterations {
        _ = chainHashes(mediaFirstToken: mediaFirstToken, extraKey: extraKey)
    }
    var samples: [Double] = []
    samples.reserveCapacity(measuredIterations)
    var first = Data()
    var last = Data()
    for _ in 0 ..< measuredIterations {
        let started = DispatchTime.now().uptimeNanoseconds
        let hashes = chainHashes(mediaFirstToken: mediaFirstToken, extraKey: extraKey)
        let elapsed = DispatchTime.now().uptimeNanoseconds &- started
        precondition(hashes.count == blocks && hashes.allSatisfy { $0.count == 32 })
        first = hashes[0]
        last = hashes[blocks - 1]
        samples.append(Double(elapsed))
    }
    let sorted = samples.sorted()
    let minNanos = sorted[0]
    let medianNanos = sorted[sorted.count / 2]
    let meanNanos = samples.reduce(0, +) / Double(samples.count)
    let minMicrosPerBlock = minNanos / Double(blocks) / 1000
    let medianMicrosPerBlock = medianNanos / Double(blocks) / 1000
    let meanMicrosPerBlock = meanNanos / Double(blocks) / 1000
    let medianMBPerSecond = (Double(totalBytes) / 1_000_000) / (medianNanos / 1e9)
    let maxMBPerSecond = (Double(totalBytes) / 1_000_000) / (minNanos / 1e9)
    print(
        String(
            format: "timing label=%@ blocks=%d v1Blocks=%d v2Blocks=%d warmup=%d iterations=%d "
                + "min_us_per_block=%.3f median_us_per_block=%.3f mean_us_per_block=%.3f "
                + "median_MB_per_s=%.1f max_MB_per_s=%.1f hashed_bytes=%d",
            label, blocks, blocks - v2Blocks, v2Blocks, warmupIterations, measuredIterations,
            minMicrosPerBlock, medianMicrosPerBlock, meanMicrosPerBlock, medianMBPerSecond,
            maxMBPerSecond, totalBytes))
    print("sanity label=\(label) first_block_sha256=\(hex(first)) last_block_sha256=\(hex(last))")
    return TimingResult(
        label: label, blocks: blocks, v1Blocks: blocks - v2Blocks, v2Blocks: v2Blocks,
        minMicrosPerBlock: minMicrosPerBlock, medianMicrosPerBlock: medianMicrosPerBlock,
        meanMicrosPerBlock: meanMicrosPerBlock, medianMBPerSecond: medianMBPerSecond,
        maxMBPerSecond: maxMBPerSecond, firstHex: hex(first), lastHex: hex(last))
}

print(
    "config tokens=\(tokenCount) blockSize=\(blockSize) blocks=\(tokenCount / blockSize) "
        + "promptContractID=\(promptContractID) scopeID=\(scopeID) "
        + "mediaDigest=\(hex(mediaDigest)) firstMediaToken=\(firstMediaToken)")
print(
    "note lab-only host CPU microbenchmark; v1 domain=\(String(data: domainV1, encoding: .utf8)!) "
        + "v2 domain=\(String(data: domainMedia, encoding: .utf8)!)")
print(
    "sanity mixed_boundary block15_end=\((15 + 1) * blockSize) block16_start=\(16 * blockSize) "
        + "block16_uses_media=\((16 + 1) * blockSize > firstMediaToken)")

func fixtureAnchorsPass() -> Bool {
    let v1Contract = Data(String(repeating: "a", count: 64).utf8)
    let v1Scope = Data("scope-fixture".utf8)
    let v1Tokens = (0 ..< 256).map { UInt32($0) }
    let v1Hash = blockHash(
        contract: v1Contract, scope: v1Scope, parent: nil,
        blockTokens: v1Tokens[...], blockIndex: 0, extraKey: nil, domain: domainV1)
    let v1Expected = "894a8814bbf72461b5d58716020e3f487162a4e6b81928f7ddbe134b6051b050"
    let v1OK = hex(v1Hash) == v1Expected

    let v2Contract = Data("agentic/v1".utf8)
    let v2Scope = Data("tenant-golden".utf8)
    let v2Digest = Data([
        0xb6, 0xdd, 0xd5, 0x8f, 0x2d, 0x21, 0xa9, 0x65,
        0x50, 0x6d, 0x89, 0xc3, 0xa4, 0x23, 0x41, 0xa3,
        0x5a, 0x45, 0x29, 0x2f, 0xdb, 0x02, 0x19, 0x72,
        0x1e, 0xb6, 0xe7, 0x7f, 0xe2, 0x0a, 0x89, 0x45,
    ])
    let v2Tokens: [UInt32] = [0, 4_294_967_295, 2, 3, 4, 5, 6, 7]
    let preMedia = blockHash(
        contract: v2Contract, scope: v2Scope, parent: nil,
        blockTokens: v2Tokens[0 ..< 4], blockIndex: 0, extraKey: nil, domain: domainV1)
    var extraKey = v2Digest
    appendUInt32BE(4, to: &extraKey)
    let media = blockHash(
        contract: v2Contract, scope: v2Scope, parent: preMedia,
        blockTokens: v2Tokens[4 ..< 8], blockIndex: 1, extraKey: extraKey, domain: domainMedia)
    let preExpected = "d5528af8d881f44e278379d0b1d0a08f2b8955b3fd5ee0de29e538b46a526bdd"
    let mediaExpected = "fb56194eae80b239fa0da4109a37214c9d7595d49d7bd615ecdc8e80ee8a7177"
    let v2OK = hex(preMedia) == preExpected && hex(media) == mediaExpected
    print(
        "fixture_anchor block_hash_vectors_v1=\(v1OK) prefix_media_block_key_v2=\(v2OK) "
            + "v1_block0=\(hex(v1Hash)) v2_block0=\(hex(preMedia)) v2_block1=\(hex(media))")
    return v1OK && v2OK
}

if !fixtureAnchorsPass() {
    print("fixture_anchor_failed: benchmark layout drifted from committed golden fixtures")
    exit(1)
}

let pureV1 = measure(label: "pure-v1", mediaFirstToken: nil)
let pureV2 = measure(label: "pure-v2", mediaFirstToken: 0)
let mixed = measure(label: "mixed-media-4096", mediaFirstToken: firstMediaToken)

let v1Micros = pureV1.medianMicrosPerBlock
let v2Micros = pureV2.medianMicrosPerBlock
print(
    String(
        format: "ratio median_us_per_block v2_over_v1=%.3f mixed_over_pure_v1=%.3f "
            + "(min-based v2_over_v1=%.3f)",
        v2Micros / v1Micros, mixed.medianMicrosPerBlock / v1Micros,
        pureV2.minMicrosPerBlock / pureV1.minMicrosPerBlock))

let pureV1Hashes = chainHashes(mediaFirstToken: nil, extraKey: nil)
let mixedHashes = chainHashes(
    mediaFirstToken: firstMediaToken, extraKey: makeExtraKey(firstMediaToken: firstMediaToken))
let preMediaBlocks = firstMediaToken / blockSize
let prefixMatchesV1 =
    Array(mixedHashes.prefix(preMediaBlocks))
    == Array(pureV1Hashes.prefix(preMediaBlocks))
let laterBlocksBindMedia = mixedHashes[preMediaBlocks...].enumerated().allSatisfy { offset, value in
    value != pureV1Hashes[preMediaBlocks + offset]
}
print(
    "cross_check pre_media_prefix_matches_v1=\(prefixMatchesV1) "
        + "pre_media_blocks=\(preMediaBlocks) later_blocks_differ_from_v1=\(laterBlocksBindMedia) "
        + "mixed_block15=\(hex(mixedHashes[preMediaBlocks - 1])) "
        + "mixed_block16=\(hex(mixedHashes[preMediaBlocks]))")
