// Copyright © 2026 Eigen Labs Inc.

import CryptoKit
import Foundation
import MLX
import Testing

@testable import MLXLLM

extension UnitTests {
    /// A revised MTP head takes its own draft settings; the first head and any
    /// other keep the process's.
    @Suite struct Qwen4ExpDrafterTests {
        typealias Drafter = Qwen4ExpDrafter
        static let on = [Drafter.environmentKey: "1"]
        static let shipped = Drafter.Settings(
            estimatesNextState: true, secondDraftFloors: [0.8, nil], thirdDraftFloors: nil)

        static func weights(_ first: Float = 1) -> [String: MLXArray] {
            [
                "pre_fc_norm_embedding.weight": MLXArray([first, 2, 3]).asType(.bfloat16),
                "layers.0.self_attn.k_norm.weight": MLXArray([Float(4)]).asType(.bfloat16),
                "layers.0.self_attn.indexer.k_layernorm.weight":
                    MLXArray([Float(5), 6]).asType(.bfloat16),
                "fc.weight": MLXArray([Float(7)]).asType(.bfloat16),
            ]
        }

        @Test func theFirstHeadAndAnUnknownOneKeepTheProcessSettings() {
            for drafter in [Drafter.first, .unknown] {
                for environment in [[:], Self.on] {
                    #expect(
                        drafter.settings(
                            process: Self.shipped, environment: environment, readsCohortDepth: true)
                            == Self.shipped, "\(drafter) \(environment)")
                }
            }
        }

        @Test func theRevisedHeadTakesItsOwnUnderTheSwitch() {
            let own = Drafter.revised.settings(
                process: Self.shipped, environment: Self.on, readsCohortDepth: true)
            #expect(!own.estimatesNextState)
            #expect(own.secondDraftFloor(requests: 2) == 0.65)
            #expect(own.secondDraftFloor(requests: 3) == 0.75)
            #expect(own.thirdDraftFloor(requests: 2) == nil)
            for value in [nil, "0", "", "true"] as [String?] {
                var environment: [String: String] = [:]
                environment[Drafter.environmentKey] = value
                #expect(
                    Drafter.revised.settings(
                        process: Self.shipped, environment: environment, readsCohortDepth: true)
                        == Self.shipped, "\(value ?? "unset")")
            }
        }

        @Test func anOperatorsValueWinsAndAShippedOneDoesNot() {
            let keys = [Drafter.nextStateKey, Drafter.secondDraftKey]
            var environment = Self.on
            environment[Drafter.nextStateKey] = "1"
            environment[Drafter.secondDraftKey] = "0.8,1"
            func own() -> Drafter.Settings {
                Drafter.revised.settings(
                    process: Self.shipped, environment: environment, readsCohortDepth: true)
            }
            #expect(own() == Self.shipped)
            environment[Qwen4ExpMTPDepthPolicy.injectedMarkerKey] = "OTHER, " + keys[0]
            #expect(!own().estimatesNextState)
            #expect(own().secondDraftFloors == Self.shipped.secondDraftFloors)
            environment[Qwen4ExpMTPDepthPolicy.injectedMarkerKey] = keys.joined(separator: ",")
            #expect(own().secondDraftFloors == Drafter.revisedSecondDraftFloors)
        }

        @Test func withoutDraftListsSeveralRequestsKeepOneDraft() {
            let process = Drafter.Settings(
                estimatesNextState: true, secondDraftFloors: nil, thirdDraftFloors: nil)
            let own = Drafter.revised.settings(
                process: process, environment: Self.on, readsCohortDepth: false)
            #expect(!own.estimatesNextState && own.secondDraftFloors == nil)
        }

        @Test func floorsFollowTheNumberOfRequests() {
            let settings = Drafter.Settings(
                estimatesNextState: true, secondDraftFloors: [nil, 0.5],
                thirdDraftFloors: [0.6])
            #expect([1, 2, 3, 4].map(settings.secondDraftFloor) == [nil, nil, 0.5, nil])
            #expect([1, 2, 3, 4].map(settings.thirdDraftFloor) == [nil, nil, 0.6, nil])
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
