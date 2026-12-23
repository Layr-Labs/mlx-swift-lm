// Copyright © 2026 Eigen Labs Inc.

import CryptoKit
import Foundation
import MLX
import Testing

@testable import MLXLLM

extension KernelTests {
    /// The fingerprint that names an MTP head. It reads array bytes, which needs a Metal library.
    @Suite struct Qwen4ExpDrafterFingerprintTests {
        typealias Drafter = Qwen4ExpDrafter

        static func weights(_ first: Float = 1) -> [String: MLXArray] {
            [
                "pre_fc_norm_embedding.weight": MLXArray([first, 2, 3]).asType(.bfloat16),
                "layers.0.self_attn.k_norm.weight": MLXArray([Float(4)]).asType(.bfloat16),
                "layers.0.self_attn.indexer.k_layernorm.weight":
                    MLXArray([Float(5), 6]).asType(.bfloat16),
                "fc.weight": MLXArray([Float(7)]).asType(.bfloat16),
            ]
        }

        @Test func theFingerprintIsTheBytesOfThreeNorms() throws {
            var hash = SHA256()
            for key in Drafter.fingerprintKeys {
                hash.update(data: try #require(Self.weights()[key]).asData(access: .copy).data)
            }
            let expected = hash.finalize().map { String(format: "%02x", $0) }.joined()
            #expect(Drafter.fingerprint(Self.weights()) == expected)
            #expect(Drafter.fingerprint(Self.weights(1.5)) != expected)
            #expect(Drafter.identify(Self.weights()) == .unknown)
            var other = Self.weights()
            other["fc.weight"] = nil
            #expect(Drafter.fingerprint(other) == expected)
            other[Drafter.fingerprintKeys[1]] = MLXArray([Float(4)])
            #expect(Drafter.fingerprint(other) == nil)
            other[Drafter.fingerprintKeys[1]] = nil
            #expect(Drafter.identify(other) == .unknown)
        }

        /// The two released checkpoints: `DARKBLOOM_QWEN4_DRAFTER_FOLDERS=<first>:<revised>`.
        static let folders =
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_DRAFTER_FOLDERS"]?
            .split(separator: ":").map { URL(fileURLWithPath: String($0)) } ?? []

        @Test(.enabled(if: folders.count == 2))
        func theReleasedHeadsAreRecognized() throws {
            struct Index: Decodable { let weight_map: [String: String] }
            for (folder, drafter) in zip(Self.folders, [Drafter.first, .revised]) {
                let index = try JSONDecoder().decode(
                    Index.self,
                    from: Data(
                        contentsOf: folder.appendingPathComponent("model.safetensors.index.json")))
                var weights: [String: MLXArray] = [:]
                for key in Drafter.fingerprintKeys {
                    let file = try #require(index.weight_map["mtp." + key])
                    weights[key] = try loadArrays(url: folder.appendingPathComponent(file))[
                        "mtp." + key]
                }
                #expect(Drafter.identify(weights) == drafter, "\(folder.lastPathComponent)")
            }
        }
    }
}
