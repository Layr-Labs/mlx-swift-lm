// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLXLMCommon
import Testing

@testable import MLXLLM

/// `DARKBLOOM_QWEN4_EXACT_SHARED_GATE` has one default for every reader: unset
/// and `1` are on (what the A3B/Ultra profile sets), `0` turns every path off.
@Suite("Qwen4 exact shared gate")
struct Qwen4ExpExactSharedGateTests {
    typealias Gate = Qwen4ExpExactSharedGate

    /// The files that read the switch, each through the accessor.
    static let readers = [
        "MLXLLM/Models/Qwen35.swift",  // decode MoE: router front, expert folds, shared gate
        "MLXLLM/Models/Qwen4Exp.swift",  // expert front/tail prepared at load
        "MLXLLM/Models/Qwen4ExpExpertFront.swift",  // MTP assistant route-once front
        "MLXLLM/Models/Qwen4ExpB3ExpertReuse.swift",  // B3 gate/up reuse
        "MLXLLM/Models/Qwen4ExpSparseMoePrefill.swift",  // A3B sparse MoE prefill
        "MLXLLM/Models/Qwen4ExpMoEGroupedPrefill.swift",  // Flash-Next grouped MoE prefill
        "MLXLLM/Models/Qwen4ExpBatchExpertFront.swift",  // B3 batched expert front
    ]

    static var libraries: URL {
        var url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        while !FileManager.default.fileExists(
            atPath: url.appendingPathComponent("Package.swift").path)
        {
            url.deleteLastPathComponent()
        }
        return url.appendingPathComponent("Libraries")
    }

    @Test func unsetAndOneAreOnAndZeroIsTheRollback() {
        #expect(Gate.enabled(environment: [:]))
        #expect(Gate.enabled(environment: [Gate.flag: "1"]))
        #expect(!Gate.enabled(environment: [Gate.flag: "0"]))
        #expect(Gate.enabled() == Gate.enabled(environment: Qwen4ExpEnvironment.snapshot))
    }

    /// B3 reuse takes its environment as an argument: unset agrees with `1`, `0` declines.
    @Test func b3ReuseAgreesForUnsetOneAndZero() {
        func allowed(_ gate: String?) -> Bool {
            var e = [
                Qwen4ExpB3ExpertReuse.key: "1",
                "DARKBLOOM_PREFIX_CACHE": "0", "DARKBLOOM_PREFIX_CACHE_MEMORY": "0",
            ]
            e[Gate.flag] = gate
            return Qwen4ExpB3ExpertReuse.allowed(
                1, e, gpu: "Apple M5 Ultra", arch: "applegpu_g17d")
        }
        #expect(allowed(nil))
        #expect(allowed("1"))
        #expect(!allowed("0"))
    }

    /// The other readers are load- and launch-time guards over the process
    /// snapshot. They agree for unset, `1` and `0` because none reads the key
    /// itself: it is quoted only in the accessor, and every reader calls it.
    @Test func everyReaderGoesThroughTheAccessor() throws {
        let libraries = Self.libraries
        var quoting: Set<String> = []
        let enumerator = try #require(
            FileManager.default.enumerator(at: libraries, includingPropertiesForKeys: nil))
        for case let url as URL in enumerator
        where ["swift", "metal", "h", "c", "cpp", "m", "mm"].contains(url.pathExtension) {
            let source = try String(contentsOf: url, encoding: .utf8)
            if source.contains("\"\(Gate.flag)\"") {
                quoting.insert(String(url.path.dropFirst(libraries.path.count + 1)))
            }
        }
        #expect(quoting == ["MLXLLM/Models/Qwen4ExpExactSharedGate.swift"])
        for reader in Self.readers {
            let source = try String(
                contentsOf: libraries.appendingPathComponent(reader), encoding: .utf8)
            #expect(source.contains("Qwen4ExpExactSharedGate.enabled("), "\(reader)")
        }
    }
}
