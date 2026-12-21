// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// SPDX-License-Identifier: Apache-2.0
//
// Opt-in real-model probe for the inexact-candidate quality-proof harness.
// Runs only on an assigned M5 lane with an explicit owned Qwen4 artifact and
// `DARKBLOOM_QWEN4_QUALITY_PROOF_PROBE=1`. It writes one arm observation
// (teacher-forced NLL/argmax/top-two records plus sampled full-vocabulary
// logits) for scripts/quality-proof/quality_proof.py. No production path,
// default, weight or flag is changed.

import CryptoKit
import Foundation
import MLX
import XCTest
import os

@testable import MLXLLM
@testable import MLXLMCommon

private struct ProbeFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

private struct ProbePlan: Decodable {
    struct Candidate: Decodable {
        let model_type: String
        let flags: [String]
    }
    struct Machine: Decodable {
        let chip: String
    }
    struct Sample: Decodable {
        let doc: String
        let index: Int
    }
    let plan_id: String
    let evidence_kind: String
    let candidate: Candidate
    let machine: Machine
    let logit_samples: [Sample]
}

private struct ProbeTokens: Decodable {
    struct Document: Decodable {
        let name: String
        let kind: String
        let prefix_tokens: Int
        let ids: [Int]
    }
    let schema: String
    let synthetic: Bool
    let documents: [Document]
}

final class Qwen4InexactQualityProofProbeTests: XCTestCase {
    private static let registryFlags = [
        "DARKBLOOM_QWEN4_QSA_NAX",
        "DARKBLOOM_QWEN4_QSA_INDEXER_NAX",
        "DARKBLOOM_QWEN4_GDN_PIPELINED",
    ]
    private static let allowedChips = [
        "Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra",
    ]

    private static func required(_ environment: [String: String], _ key: String) throws -> String {
        guard let value = environment[key], !value.isEmpty else {
            throw ProbeFailure("missing required environment variable \(key)")
        }
        return value
    }

    func testInexactQualityProofProbe() throws {
        let environment = ProcessInfo.processInfo.environment
        try XCTSkipUnless(
            environment["DARKBLOOM_QWEN4_QUALITY_PROOF_PROBE"] == "1",
            "Requires DARKBLOOM_QWEN4_QUALITY_PROOF_PROBE=1 and an assigned T3-HW M5 lane")
        guard environment["DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST"] == "1" else {
            throw ProbeFailure("DARKBLOOM_EXCLUSIVE_NATIVE_GPU_TEST=1 is required for the GPU lane")
        }
        let chip = Qwen4ExpInexactOptIn.gpuName
        guard Self.allowedChips.contains(chip) else {
            throw ProbeFailure("probe requires an M5-family host; observed \(chip)")
        }
        let arm = try Self.required(environment, "DARKBLOOM_QWEN4_QUALITY_PROOF_ARM")
        guard ["candidate", "legacy", "control"].contains(arm) else {
            throw ProbeFailure("unknown quality-proof arm \(arm)")
        }
        let planURL = URL(
            fileURLWithPath: try Self.required(environment, "DARKBLOOM_QWEN4_QUALITY_PROOF_PLAN"))
        let tokensURL = URL(
            fileURLWithPath: try Self.required(environment, "DARKBLOOM_QWEN4_QUALITY_PROOF_TOKENS"))
        let pinsURL = URL(
            fileURLWithPath: try Self.required(environment, "DARKBLOOM_QWEN4_QUALITY_PROOF_PINS"))
        let outURL = URL(
            fileURLWithPath: try Self.required(environment, "DARKBLOOM_QWEN4_QUALITY_PROOF_OUT"))
        let plan = try JSONDecoder().decode(ProbePlan.self, from: Data(contentsOf: planURL))
        let tokens = try JSONDecoder().decode(ProbeTokens.self, from: Data(contentsOf: tokensURL))
        guard tokens.schema == "inexact-quality-proof-tokens-v1" else {
            throw ProbeFailure("unexpected tokens schema \(tokens.schema)")
        }
        guard
            let pins = try JSONSerialization.jsonObject(with: Data(contentsOf: pinsURL))
                as? [String: Any]
        else {
            throw ProbeFailure("pins JSON must be an object")
        }
        guard plan.evidence_kind == "real_model", !tokens.synthetic else {
            throw ProbeFailure("the real-model probe requires a real_model plan and real tokens")
        }
        guard plan.machine.chip == chip else {
            throw ProbeFailure("plan machine chip \(plan.machine.chip) does not match host \(chip)")
        }
        let chunk = Int(environment["DARKBLOOM_QWEN4_QUALITY_PROOF_CHUNK"] ?? "") ?? 128
        let maximumLength =
            Int(environment["DARKBLOOM_QWEN4_QUALITY_PROOF_MAX_LENGTH"] ?? "") ?? 12288
        let capacity = Int(environment["DARKBLOOM_QWEN4_QUALITY_PROOF_KV_BYTES"] ?? "") ?? (4 << 30)
        let samplesByDoc = Dictionary(grouping: plan.logit_samples, by: \.doc)
        let sampleIndexes = Dictionary(
            uniqueKeysWithValues: samplesByDoc.map { ($0.key, Set($0.value.map(\.index))) })
        let documentNames = Set(tokens.documents.map(\.name))
        for (doc, _) in sampleIndexes {
            guard documentNames.contains(doc) else {
                throw ProbeFailure("plan logit sample names unknown document \(doc)")
            }
        }
        for document in tokens.documents {
            guard document.prefix_tokens >= 1, document.ids.count > document.prefix_tokens else {
                throw ProbeFailure("\(document.name) has invalid token bounds")
            }
            guard document.ids.count <= maximumLength else {
                throw ProbeFailure(
                    "\(document.name) has \(document.ids.count) tokens above maximumLength \(maximumLength)"
                )
            }
            for index in sampleIndexes[document.name] ?? [] {
                guard index >= document.prefix_tokens - 1, index <= document.ids.count - 2 else {
                    throw ProbeFailure("sample index \(index) is not scored in \(document.name)")
                }
            }
        }

        let fixture = try Qwen4RealStateFixture(
            chunk: chunk, maximumLength: maximumLength, diagnosticKVCapacityBytes: capacity,
            artifactKind: .moeA3B)
        defer { fixture.close() }
        guard plan.candidate.model_type == fixture.effectiveModelType else {
            throw ProbeFailure(
                "plan model_type \(plan.candidate.model_type) does not match fixture effective model type \(fixture.effectiveModelType)"
            )
        }
        guard Qwen4ExpInexactOptIn.qualified(modelType: fixture.effectiveModelType) else {
            throw ProbeFailure(
                "fixture effective model type \(fixture.effectiveModelType) is not qualified for inexact candidates on \(chip)"
            )
        }
        let qsaBefore = Qwen4ExpQSANaxInvocation.snapshot()
        let indexerBefore = Qwen4ExpQSAIndexerNaxInvocation.snapshot()
        let gdnLock = OSAllocatedUnfairLock(initialState: 0)
        let outDirectory = outURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: outDirectory, withIntermediateDirectories: true)
        let run = try Qwen4ExpGDNPipelined.$invocationCount.withValue(gdnLock) {
            () throws -> (documents: [[String: Any]], vocabularySize: Int, logitDType: String) in
            var documents: [[String: Any]] = []
            var vocabularySize = 0
            var logitDType = ""
            for document in tokens.documents {
                let result = try Self.runDocument(
                    document, planSamples: sampleIndexes[document.name] ?? [],
                    fixture: fixture, arm: arm, outDirectory: outDirectory)
                if vocabularySize == 0 {
                    vocabularySize = result.vocabularySize
                    logitDType = result.logitDType
                } else {
                    guard vocabularySize == result.vocabularySize, logitDType == result.logitDType
                    else {
                        throw ProbeFailure("document logit geometry changed within arm \(arm)")
                    }
                }
                documents.append(result.document)
            }
            return (documents, vocabularySize, logitDType)
        }
        let flags = Dictionary(
            uniqueKeysWithValues: try Self.registryFlags.map { flag in
                (flag, try Self.required(environment, flag))
            })
        let counters: [String: Int] = [
            "qsa_nax": Qwen4ExpQSANaxInvocation.snapshot() - qsaBefore,
            "qsa_indexer_nax": Qwen4ExpQSAIndexerNaxInvocation.snapshot() - indexerBefore,
            "gdn_pipelined": gdnLock.withLock { $0 },
        ]
        let output: [String: Any] = [
            "schema": "inexact-quality-proof-arm-v1",
            "arm": arm,
            "synthetic": tokens.synthetic,
            "host": ["chip": chip, "os": ProcessInfo.processInfo.operatingSystemVersionString],
            "pins": pins,
            "model_type": fixture.effectiveModelType,
            "vocabulary_size": run.vocabularySize,
            "logit_dtype": run.logitDType,
            "flags": flags,
            "route_counters": counters,
            "documents": run.documents,
        ]
        let data = try JSONSerialization.data(withJSONObject: output, options: [.sortedKeys])
        try data.write(to: outURL, options: .atomic)
        print(
            "quality-proof probe arm=\(arm) plan=\(plan.plan_id) model_type=\(fixture.effectiveModelType) docs=\(run.documents.count) vocab=\(run.vocabularySize) counters=\(counters)"
        )
    }

    private static func runDocument(
        _ document: ProbeTokens.Document, planSamples: Set<Int>,
        fixture: Qwen4RealStateFixture, arm: String, outDirectory: URL
    ) throws -> (document: [String: Any], vocabularySize: Int, logitDType: String) {
        let ids = document.ids
        let firstIndex = document.prefix_tokens - 1
        let scored = ids.count - document.prefix_tokens
        let state = try Qwen4RealPagedState(fixture)
        defer { try? state.close() }

        var forcedColumn: [Int] = []
        var argMaxColumn: [Int] = []
        var topTwoColumn: [[Int]] = []
        var argMaxValueBits: [Int] = []
        var topTwoValueBits: [[Int]] = []
        var forcedTokenValueBits: [Int] = []
        var logSumExpBits: [Int] = []
        var forcedLogProbabilityBits: [Int] = []
        var nllBits: [Int] = []
        var topTwoMarginBits: [Int] = []
        var nanColumn: [Int] = []
        var infiniteColumn: [Int] = []
        var logitSamples: [[String: Any]] = []
        var vocabularySize = 0
        var logitDType = ""
        var capturedSamples = Set<Int>()

        for start in stride(from: 0, to: ids.count, by: fixture.chunk) {
            let end = min(ids.count, start + fixture.chunk)
            let output = try state.forward(Array(ids[start ..< end]))
            let vocab = output.logits.dim(2)
            let dtypeName = String(describing: output.logits.dtype)
            if vocabularySize == 0 {
                vocabularySize = vocab
                logitDType = dtypeName
            } else {
                guard vocabularySize == vocab, logitDType == dtypeName else {
                    throw ProbeFailure("logit geometry changed inside document \(document.name)")
                }
            }
            let lower = max(start, firstIndex)
            let upper = min(end, ids.count - 1)
            if lower < upper {
                let rows = upper - lower
                let localLower = lower - start
                let localUpper = upper - start
                let logits3 = output.logits[0..., localLower ..< localUpper, 0...].contiguous()
                let logits2 = logits3.reshaped([rows, vocab])
                let topTwo = cbv2TopTwoRows(logits3)
                let argMaxIDs = argMax(logits2, axis: -1).asType(.int32)
                let targets = MLXArray(ids[(lower + 1) ... upper].map { Int32($0) })
                let forcedValues = takeAlong(
                    logits2, targets.reshaped([rows, 1]), axis: -1
                ).reshaped([rows]).asType(.float32)
                let normalizer = logSumExp(logits2.asType(.float32), axis: -1)
                let nll = normalizer - forcedValues
                let argMaxValues = takeAlong(
                    logits2, argMaxIDs.reshaped([rows, 1]), axis: -1
                ).reshaped([rows]).asType(.float32)
                let topTwoIDs = topTwo.ids.asType(.int32)
                let topTwoValues = topTwo.values
                let topTwoFirst = topTwoValues[0..., 0].reshaped([rows])
                let topTwoSecond = topTwoValues[0..., 1].reshaped([rows])
                let topTwoMargin = topTwoFirst - topTwoSecond
                let forcedLogProbability = forcedValues - normalizer
                let nanCounts = sum(isNaN(logits2).asType(.int32), axis: -1)
                let infiniteCounts = sum(isInf(logits2).asType(.int32), axis: -1)
                eval([
                    argMaxIDs, targets, forcedValues, normalizer, nll, argMaxValues,
                    topTwoIDs, topTwoValues, topTwoMargin, forcedLogProbability,
                    nanCounts, infiniteCounts,
                ])
                let hostArgMax = argMaxIDs.asArray(Int32.self).map(Int.init)
                let hostTargets = targets.asArray(Int32.self).map(Int.init)
                let hostForced = forcedValues.asArray(Float.self)
                let hostNormalizer = normalizer.asArray(Float.self)
                let hostNLL = nll.asArray(Float.self)
                let hostArgMaxValues = argMaxValues.asArray(Float.self)
                let hostTopTwoIDs = topTwoIDs.asArray(Int32.self).map(Int.init)
                let hostTopTwoValues = topTwoValues.asArray(Float.self)
                let hostTopTwoMargin = topTwoMargin.asArray(Float.self)
                let hostForcedLogProbability = forcedLogProbability.asArray(Float.self)
                let hostNanCounts = nanCounts.asArray(Int32.self).map(Int.init)
                let hostInfiniteCounts = infiniteCounts.asArray(Int32.self).map(Int.init)
                guard hostArgMax.count == rows, hostTargets.count == rows, hostForced.count == rows,
                    hostNormalizer.count == rows, hostNLL.count == rows,
                    hostArgMaxValues.count == rows,
                    hostTopTwoIDs.count == rows * 2, hostTopTwoValues.count == rows * 2,
                    hostTopTwoMargin.count == rows, hostForcedLogProbability.count == rows,
                    hostNanCounts.count == rows, hostInfiniteCounts.count == rows
                else {
                    throw ProbeFailure(
                        "unexpected host record shape in \(document.name) rows \(rows)")
                }
                for row in 0 ..< rows {
                    forcedColumn.append(hostTargets[row])
                    argMaxColumn.append(hostArgMax[row])
                    topTwoColumn.append([hostTopTwoIDs[row * 2], hostTopTwoIDs[row * 2 + 1]])
                    argMaxValueBits.append(Int(hostArgMaxValues[row].bitPattern))
                    topTwoValueBits.append([
                        Int(hostTopTwoValues[row * 2].bitPattern),
                        Int(hostTopTwoValues[row * 2 + 1].bitPattern),
                    ])
                    forcedTokenValueBits.append(Int(hostForced[row].bitPattern))
                    logSumExpBits.append(Int(hostNormalizer[row].bitPattern))
                    forcedLogProbabilityBits.append(Int(hostForcedLogProbability[row].bitPattern))
                    nllBits.append(Int(hostNLL[row].bitPattern))
                    topTwoMarginBits.append(Int(hostTopTwoMargin[row].bitPattern))
                    nanColumn.append(hostNanCounts[row])
                    infiniteColumn.append(hostInfiniteCounts[row])
                }
            }
            for sampleIndex in planSamples.sorted()
            where sampleIndex >= lower && sampleIndex < upper {
                let localRow = sampleIndex - start
                let row = output.logits[0..., localRow ..< localRow + 1, 0...]
                    .asType(.float32).reshaped([vocab]).contiguous()
                eval(row)
                let values = row.asArray(Float.self)
                var data = Data(capacity: values.count * 4)
                for value in values {
                    var bits = value.bitPattern.littleEndian
                    withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
                }
                let relativePath = "logits/\(arm)/\(document.name)-\(sampleIndex).f32"
                let fileURL = outDirectory.appendingPathComponent(relativePath)
                try FileManager.default.createDirectory(
                    at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                try data.write(to: fileURL, options: .atomic)
                let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                logitSamples.append([
                    "index": sampleIndex,
                    "context_length": sampleIndex,
                    "forced_token": ids[sampleIndex + 1],
                    "path": relativePath,
                    "sha256": digest,
                    "vocab_size": vocab,
                    "dtype": "float32-le",
                ])
                capturedSamples.insert(sampleIndex)
            }
            Memory.clearCache()
        }
        guard capturedSamples == planSamples else {
            throw ProbeFailure(
                "missing logit samples for \(document.name): \(planSamples.subtracting(capturedSamples))"
            )
        }
        guard forcedColumn.count == scored, argMaxColumn.count == scored else {
            throw ProbeFailure(
                "record count mismatch in \(document.name): \(forcedColumn.count) vs \(scored)")
        }
        let columns: [String: Any] = [
            "first_index": firstIndex,
            "forced_tokens": forcedColumn,
            "arg_max_ids": argMaxColumn,
            "top_two_ids": topTwoColumn,
            "arg_max_value_bits": argMaxValueBits,
            "top_two_value_bits": topTwoValueBits,
            "forced_token_value_bits": forcedTokenValueBits,
            "log_sum_exp_bits": logSumExpBits,
            "forced_log_probability_bits": forcedLogProbabilityBits,
            "nll_bits": nllBits,
            "top_two_margin_bits": topTwoMarginBits,
            "nan_counts": nanColumn,
            "infinite_counts": infiniteColumn,
        ]
        let documentResult: [String: Any] = [
            "name": document.name,
            "kind": document.kind,
            "prefix_tokens": document.prefix_tokens,
            "token_count": ids.count,
            "columns": columns,
            "logit_samples": logitSamples,
        ]
        return (documentResult, vocabularySize, logitDType)
    }
}
