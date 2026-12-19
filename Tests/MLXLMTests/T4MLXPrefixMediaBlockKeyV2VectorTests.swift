import Foundation
import XCTest

@testable import MLXLMCommon

private struct PrefixV2Fixture: Decodable {
    let schemaVersion: Int
    let name: String
    let blockHashVersion: String
    let mediaBlockHashVersion: String
    let v1Domain: String
    let v2MediaDomain: String
    let mediaScopeDomain: String
    let mediaScopePrefix: String
    let chainCases: [PrefixV2ChainCase]
    let mediaScopeBindingCases: [PrefixV2ScopeBindingCase]
    let invalidMediaKeyCases: [PrefixV2InvalidMediaKeyCase]
    let maxBlocksCapCases: [PrefixV2CapCase]
    let crossChecks: [PrefixV2CrossCheck]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case name
        case blockHashVersion = "block_hash_version"
        case mediaBlockHashVersion = "media_block_hash_version"
        case v1Domain = "v1_domain"
        case v2MediaDomain = "v2_media_domain"
        case mediaScopeDomain = "media_scope_domain"
        case mediaScopePrefix = "media_scope_prefix"
        case chainCases = "chain_cases"
        case mediaScopeBindingCases = "media_scope_binding_cases"
        case invalidMediaKeyCases = "invalid_media_key_cases"
        case maxBlocksCapCases = "max_blocks_cap_cases"
        case crossChecks = "cross_checks"
    }
}

private struct PrefixV2ChainCase: Decodable {
    let name: String
    let blockSize: Int
    let contractId: String
    let scopeId: String
    let tokens: [Int]
    let v1ChainHashes: [String]
    let mediaCases: [PrefixV2MediaCase]

    enum CodingKeys: String, CodingKey {
        case name
        case blockSize = "block_size"
        case contractId = "contract_id"
        case scopeId = "scope_id"
        case tokens
        case v1ChainHashes = "v1_chain_hashes"
        case mediaCases = "media_cases"
    }
}

private struct PrefixV2MediaCase: Decodable {
    let name: String
    let identityDigestHex: String
    let firstMediaToken: Int
    let mediaChainHashes: [String]

    enum CodingKeys: String, CodingKey {
        case name
        case identityDigestHex = "identity_digest_hex"
        case firstMediaToken = "first_media_token"
        case mediaChainHashes = "media_chain_hashes"
    }
}

private struct PrefixV2ScopeBindingCase: Decodable {
    let name: String
    let identityDigestHex: String
    let cacheSalt: String?
    let expectedScope: String

    enum CodingKeys: String, CodingKey {
        case name
        case identityDigestHex = "identity_digest_hex"
        case cacheSalt = "cache_salt"
        case expectedScope = "expected_scope"
    }
}

private struct PrefixV2InvalidMediaKeyCase: Decodable {
    let name: String
    let identityDigestHex: String
    let firstMediaToken: Int
    let reason: String

    enum CodingKeys: String, CodingKey {
        case name
        case identityDigestHex = "identity_digest_hex"
        case firstMediaToken = "first_media_token"
        case reason
    }
}

private struct PrefixV2CapCase: Decodable {
    let name: String
    let chainCase: String
    let mediaCase: String?
    let maxBlocks: Int
    let expectedCount: Int
    let expectedHashes: [String]

    enum CodingKeys: String, CodingKey {
        case name
        case chainCase = "chain_case"
        case mediaCase = "media_case"
        case maxBlocks = "max_blocks"
        case expectedCount = "expected_count"
        case expectedHashes = "expected_hashes"
    }
}

private struct PrefixV2CrossCheck: Decodable {
    let name: String
    let leftChain: String
    let leftMedia: String?
    let rightChain: String
    let rightMedia: String?
    let relation: String

    enum CodingKeys: String, CodingKey {
        case name
        case leftChain = "left_chain"
        case leftMedia = "left_media"
        case rightChain = "right_chain"
        case rightMedia = "right_media"
        case relation
    }
}

private func prefixV2Hex(_ data: Data) -> String {
    data.map { String(format: "%02x", $0) }.joined()
}

private func prefixV2HexData(_ value: String) -> Data? {
    guard value.count.isMultiple(of: 2) else { return nil }
    var data = Data()
    var index = value.startIndex
    while index < value.endIndex {
        let next = value.index(index, offsetBy: 2)
        guard let byte = UInt8(String(value[index ..< next]), radix: 16) else { return nil }
        data.append(byte)
        index = next
    }
    return data
}

/// Golden-vector witness for the shared v1 block chain, v2 media-aware block
/// chain and media scope binding contract. Host-only: no model weights, no
/// GPU/Metal backend and no feature-flag environment toggles.
final class T4MLXPrefixMediaBlockKeyV2VectorTests: XCTestCase {
    private func loadFixture() throws -> PrefixV2Fixture {
        let fixture = try XCTUnwrap(
            Bundle.module.url(
                forResource: "prefix_media_block_key_v2_vectors",
                withExtension: "json"))
        return try JSONDecoder().decode(PrefixV2Fixture.self, from: Data(contentsOf: fixture))
    }

    private func chainCase(
        named name: String, in fixture: PrefixV2Fixture
    ) throws -> PrefixV2ChainCase {
        try XCTUnwrap(fixture.chainCases.first { $0.name == name }, "missing chain case \(name)")
    }

    private func mediaCase(
        named name: String, in chain: PrefixV2ChainCase
    ) throws -> PrefixV2MediaCase {
        try XCTUnwrap(chain.mediaCases.first { $0.name == name }, "missing media case \(name)")
    }

    private func mediaKey(_ media: PrefixV2MediaCase) throws -> CBv2PrefixMediaKey {
        let digest = try XCTUnwrap(
            prefixV2HexData(media.identityDigestHex), "invalid digest hex in \(media.name)")
        XCTAssertEqual(digest.count, 32, "fixture digest width for \(media.name)")
        return try XCTUnwrap(
            CBv2PrefixMediaKey(
                identityDigest: digest, firstMediaToken: media.firstMediaToken),
            "valid media key for \(media.name)")
    }

    private func preMediaBlockCount(
        blockSize: Int, firstMediaToken: Int, blockCount: Int
    ) -> Int {
        (0 ..< blockCount).filter { (($0 + 1) * blockSize) <= firstMediaToken }.count
    }

    // MARK: - Contract metadata

    func testFixtureMetadataMatchesProductionConstants() throws {
        let fixture = try loadFixture()
        XCTAssertEqual(fixture.schemaVersion, 2)
        XCTAssertEqual(fixture.name, "prefix-media-block-key-v2")
        XCTAssertEqual(fixture.blockHashVersion, CBv2BlockHasher.version)
        XCTAssertEqual(fixture.mediaBlockHashVersion, CBv2BlockHasher.mediaVersion)
        XCTAssertEqual(CBv2BlockHasher.version, "darkbloom-block-chain-v1")
        XCTAssertEqual(CBv2BlockHasher.mediaVersion, "darkbloom-block-chain-v2-media")
        XCTAssertEqual(fixture.v1Domain, "darkbloom.prefix-block-chain.v1")
        XCTAssertEqual(fixture.v2MediaDomain, "darkbloom.prefix-block-chain.v2.media")
        XCTAssertEqual(fixture.mediaScopeDomain, "darkbloom.hybrid-media-scope.v1")
        XCTAssertEqual(fixture.mediaScopePrefix, "media-v1:")
        XCTAssertEqual(CBv2BlockHasher.domain, Data(fixture.v1Domain.utf8))
        XCTAssertEqual(CBv2BlockHasher.mediaDomain, Data(fixture.v2MediaDomain.utf8))
        XCTAssertEqual(CBv2BlockHasher.defaultBlockSize, 256)
        XCTAssertEqual(Set(fixture.chainCases.map(\.blockSize)), [4, 256])

        let bs4 = try chainCase(named: "bs4-agentic-tenant", in: fixture)
        let bs4FirstTokens = Set(bs4.mediaCases.map(\.firstMediaToken))
        for expected in [0, 3, 4, 5, 8, 11, 12, 15, Int(UInt32.max)] {
            XCTAssertTrue(
                bs4FirstTokens.contains(expected),
                "bs4 fixture must cover firstMediaToken \(expected)")
        }
        let bs256 = try chainCase(named: "bs256-agentic-tenant", in: fixture)
        let bs256FirstTokens = Set(bs256.mediaCases.map(\.firstMediaToken))
        for expected in [0, 255, 256, 257, 512, 767, 768, 800, Int(UInt32.max)] {
            XCTAssertTrue(
                bs256FirstTokens.contains(expected),
                "bs256 fixture must cover firstMediaToken \(expected)")
        }
    }

    // MARK: - v1 chain and media-aware chain vectors

    func testV1AndMediaChainsMatchGoldenVectors() throws {
        let fixture = try loadFixture()
        var mediaCaseCount = 0
        for chain in fixture.chainCases {
            let hasher = CBv2BlockHasher(
                blockSize: chain.blockSize, promptContractID: chain.contractId,
                scopeID: chain.scopeId)
            XCTAssertEqual(
                hasher.fullBlockCount(tokenCount: chain.tokens.count),
                chain.v1ChainHashes.count, "\(chain.name) block count")

            let v1 = hasher.chainHashes(tokens: chain.tokens)
            XCTAssertEqual(v1.map(prefixV2Hex), chain.v1ChainHashes, chain.name)

            let distinctDigests = Set(chain.mediaCases.map(\.identityDigestHex))
            XCTAssertGreaterThanOrEqual(
                distinctDigests.count, 2,
                "\(chain.name) must exercise at least two identity digests")

            for media in chain.mediaCases {
                mediaCaseCount += 1
                let key = try mediaKey(media)
                let actual = hasher.mediaChainHashes(tokens: chain.tokens, mediaKey: key)
                XCTAssertEqual(
                    actual.count, chain.v1ChainHashes.count,
                    "\(chain.name)/\(media.name) chain length")
                XCTAssertEqual(
                    actual.map(prefixV2Hex), media.mediaChainHashes,
                    "\(chain.name)/\(media.name)")

                let preMedia = preMediaBlockCount(
                    blockSize: chain.blockSize, firstMediaToken: media.firstMediaToken,
                    blockCount: actual.count)
                for index in actual.indices {
                    let end = (index + 1) * chain.blockSize
                    if end <= media.firstMediaToken {
                        XCTAssertEqual(
                            actual[index], v1[index],
                            "\(chain.name)/\(media.name) block \(index) pre-media must equal v1")
                    } else {
                        XCTAssertNotEqual(
                            actual[index], v1[index],
                            "\(chain.name)/\(media.name) block \(index) media block must differ from v1"
                        )
                    }
                }
                if preMedia == actual.count {
                    XCTAssertEqual(
                        actual, v1,
                        "\(chain.name)/\(media.name) all blocks end at or before first media token")
                }
            }
        }
        XCTAssertGreaterThan(mediaCaseCount, 0)
    }

    // MARK: - Invalid keys and UInt32.max boundary

    func testMediaKeyValidationRejectsInvalidVectorsAndAcceptsUInt32Max() throws {
        let fixture = try loadFixture()
        for invalid in fixture.invalidMediaKeyCases {
            let digest = try XCTUnwrap(
                prefixV2HexData(invalid.identityDigestHex),
                "invalid vector digest hex \(invalid.name)")
            XCTAssertNil(
                CBv2PrefixMediaKey(
                    identityDigest: digest, firstMediaToken: invalid.firstMediaToken),
                "invalid media key must fail closed: \(invalid.name) (\(invalid.reason))")
        }

        let maxToken = Int(UInt32.max)
        let digest = try XCTUnwrap(
            prefixV2HexData(fixture.chainCases[0].mediaCases[0].identityDigestHex))
        let maxKey = try XCTUnwrap(
            CBv2PrefixMediaKey(identityDigest: digest, firstMediaToken: maxToken),
            "firstMediaToken == UInt32.max must be accepted")
        XCTAssertEqual(maxKey.firstMediaToken, maxToken)
        XCTAssertNil(
            CBv2PrefixMediaKey(identityDigest: digest, firstMediaToken: maxToken + 1),
            "firstMediaToken above UInt32.max must fail closed")

        let chain = try chainCase(named: "bs4-agentic-tenant", in: fixture)
        let media = try mediaCase(named: "first-u32max-digest-a", in: chain)
        let key = try mediaKey(media)
        XCTAssertEqual(key.firstMediaToken, maxToken)
        let hasher = CBv2BlockHasher(
            blockSize: chain.blockSize, promptContractID: chain.contractId, scopeID: chain.scopeId)
        let actual = hasher.mediaChainHashes(tokens: chain.tokens, mediaKey: key)
        XCTAssertEqual(actual.map(prefixV2Hex), chain.v1ChainHashes)
        XCTAssertEqual(actual.map(prefixV2Hex), media.mediaChainHashes)
    }

    // MARK: - maxBlocks cap

    func testMaxBlocksCapGoldenVectors() throws {
        let fixture = try loadFixture()
        for capCase in fixture.maxBlocksCapCases {
            let chain = try chainCase(named: capCase.chainCase, in: fixture)
            let hasher = CBv2BlockHasher(
                blockSize: chain.blockSize, promptContractID: chain.contractId,
                scopeID: chain.scopeId)
            let actual: [Data]
            if let mediaName = capCase.mediaCase {
                let media = try mediaCase(named: mediaName, in: chain)
                actual = hasher.mediaChainHashes(
                    tokens: chain.tokens, mediaKey: try mediaKey(media),
                    maxBlocks: capCase.maxBlocks)
            } else {
                actual = hasher.chainHashes(tokens: chain.tokens, maxBlocks: capCase.maxBlocks)
            }
            XCTAssertEqual(actual.count, capCase.expectedCount, capCase.name)
            XCTAssertEqual(actual.map(prefixV2Hex), capCase.expectedHashes, capCase.name)
        }

        let chain = try chainCase(named: "bs4-agentic-tenant", in: fixture)
        let hasher = CBv2BlockHasher(
            blockSize: chain.blockSize, promptContractID: chain.contractId, scopeID: chain.scopeId)
        XCTAssertEqual(hasher.chainHashes(tokens: chain.tokens, maxBlocks: -1), [])
        let media = try mediaCase(named: "first-4-digest-a", in: chain)
        XCTAssertEqual(
            hasher.mediaChainHashes(
                tokens: chain.tokens, mediaKey: try mediaKey(media), maxBlocks: -1),
            [])
    }

    // MARK: - Media scope binding

    func testMediaScopeBindingGoldenVectorsAndRequestScopes() throws {
        let fixture = try loadFixture()
        var expectedScopes = Set<String>()
        for bindingCase in fixture.mediaScopeBindingCases {
            let digest = try XCTUnwrap(
                prefixV2HexData(bindingCase.identityDigestHex),
                "binding digest hex \(bindingCase.name)")
            XCTAssertEqual(digest.count, 32)
            let identity = try CBv2HybridPrefixIdentity(digest: digest)
            let bound = identity.binding(cacheSalt: bindingCase.cacheSalt)
            XCTAssertEqual(bound, bindingCase.expectedScope, bindingCase.name)
            XCTAssertTrue(bound.hasPrefix(fixture.mediaScopePrefix))
            XCTAssertEqual(bound.count, fixture.mediaScopePrefix.count + 64)
            XCTAssertEqual(bound, bound.lowercased())
            expectedScopes.insert(bound)

            let text = CBv2Request(
                id: CBv2RequestID(1), promptTokens: [1, 2, 3], maxTokens: 1,
                cacheSalt: bindingCase.cacheSalt)
            XCTAssertEqual(
                text.checkpointCacheSalt, bindingCase.cacheSalt,
                "text request keeps original scope byte-for-byte: \(bindingCase.name)")

            let media = CBv2Request(
                id: CBv2RequestID(2), promptTokens: [1, 2, 3], maxTokens: 1,
                cacheSalt: bindingCase.cacheSalt, hybridPrefixIdentity: identity)
            XCTAssertEqual(media.cacheSalt, bindingCase.cacheSalt)
            XCTAssertEqual(media.checkpointCacheSalt, bindingCase.expectedScope, bindingCase.name)
            XCTAssertNotEqual(media.checkpointCacheSalt, media.cacheSalt)
        }
        XCTAssertEqual(
            expectedScopes.count, fixture.mediaScopeBindingCases.count,
            "distinct salts and digests must produce distinct media scopes")

        let digest = try XCTUnwrap(
            prefixV2HexData(fixture.mediaScopeBindingCases[0].identityDigestHex))
        let identity = try CBv2HybridPrefixIdentity(digest: digest)
        XCTAssertNotEqual(
            identity.binding(cacheSalt: nil), identity.binding(cacheSalt: ""),
            "nil and empty cacheSalt differ via the flag byte")
    }

    // MARK: - Cross-case sensitivity

    func testCrossChecksHoldForProductionHashes() throws {
        let fixture = try loadFixture()

        func resolve(_ chainName: String, _ mediaName: String?) throws -> (
            hashes: [Data], firstMediaToken: Int?, blockSize: Int
        ) {
            let chain = try chainCase(named: chainName, in: fixture)
            let hasher = CBv2BlockHasher(
                blockSize: chain.blockSize, promptContractID: chain.contractId,
                scopeID: chain.scopeId)
            guard let mediaName else {
                return (hasher.chainHashes(tokens: chain.tokens), nil, chain.blockSize)
            }
            let media = try mediaCase(named: mediaName, in: chain)
            let hashes = hasher.mediaChainHashes(
                tokens: chain.tokens, mediaKey: try mediaKey(media))
            return (hashes, media.firstMediaToken, chain.blockSize)
        }

        for cross in fixture.crossChecks {
            let left = try resolve(cross.leftChain, cross.leftMedia)
            let right = try resolve(cross.rightChain, cross.rightMedia)
            XCTAssertEqual(left.hashes.count, right.hashes.count, cross.name)
            XCTAssertGreaterThan(left.hashes.count, 0, cross.name)
            switch cross.relation {
            case "all_blocks_differ":
                for index in left.hashes.indices {
                    XCTAssertNotEqual(
                        left.hashes[index], right.hashes[index],
                        "\(cross.name) block \(index)")
                }
            case "same_pre_media_differs_from_media":
                let thresholds = [left.firstMediaToken, right.firstMediaToken].compactMap { $0 }
                let threshold = try XCTUnwrap(thresholds.first, "\(cross.name) needs a media side")
                for value in thresholds {
                    XCTAssertEqual(value, threshold, "\(cross.name) thresholds")
                }
                XCTAssertEqual(left.blockSize, right.blockSize, cross.name)
                var overlapsMedia = false
                for index in left.hashes.indices {
                    let end = (index + 1) * left.blockSize
                    if end <= threshold {
                        XCTAssertEqual(
                            left.hashes[index], right.hashes[index],
                            "\(cross.name) pre-media block \(index)")
                    } else {
                        overlapsMedia = true
                        XCTAssertNotEqual(
                            left.hashes[index], right.hashes[index],
                            "\(cross.name) media block \(index)")
                    }
                }
                XCTAssertTrue(overlapsMedia, "\(cross.name) needs a media-overlapping block")
            default:
                XCTFail("unknown cross-check relation \(cross.relation) in \(cross.name)")
            }
        }
    }
}
