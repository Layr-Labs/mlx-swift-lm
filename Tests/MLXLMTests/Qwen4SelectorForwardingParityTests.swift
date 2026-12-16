import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// P1.1 selector-flag forwarding and compact selected-block/page writes.
///
/// The selector flags must be forwarded from every Qwen4 call site into
/// `attendVerify` / `attendDecode` (and through the crossover and canonical
/// verify-column wrappers). The selector's two versions must keep the parent
/// selector's exact blocks and attend outputs; turning the flags on must not
/// change a bit. The compact selected-block/page writers must emit
/// `CBv2LayerSubmission.layerBoundary` before mutating the row and must drop
/// the writing row's prompt mirror (`dropPrefillMirrorsForDecodeCall`).
final class Qwen4SelectorForwardingParityTests: XCTestCase {
    private func assertBitIdentical(
        _ got: MLXArray, _ want: MLXArray, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(got.dtype, want.dtype, "\(label): dtype", file: file, line: line)
        XCTAssertEqual(got.shape, want.shape, "\(label): shape", file: file, line: line)
        let a = got.asType(.float32).asArray(Float.self)
        let b = want.asType(.float32).asArray(Float.self)
        let mismatches = zip(a, b).lazy.filter { $0.bitPattern != $1.bitPattern }.count
        XCTAssertEqual(
            mismatches, 0, "\(label): \(mismatches)/\(a.count) elements differ bitwise",
            file: file, line: line)
    }

    private func assertSameInt32(
        _ got: MLXArray, _ want: MLXArray, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(got.dtype, .int32, "\(label): dtype", file: file, line: line)
        XCTAssertEqual(want.dtype, .int32, "\(label): parent dtype", file: file, line: line)
        XCTAssertEqual(got.shape, want.shape, "\(label): shape", file: file, line: line)
        XCTAssertEqual(
            got.asArray(Int32.self), want.asArray(Int32.self), label, file: file, line: line)
    }

    private func bytes(_ array: MLXArray) -> [UInt8] {
        eval(array)
        return [UInt8](array.asData(access: .copy).data)
    }

    // MARK: Selector block parity across flag combinations

    func testDecodeSelectedBlocksFlagCombinationsMatchParent() throws {
        let ratio = 4
        let tokenBudget = 2_048
        let blockBudget = tokenBudget / ratio
        for (keyTokens, dtype) in [(2_400, DType.bfloat16), (2_403, .float16)] {
            let maxBlocks = keyTokens / ratio
            let seed = UInt64(41_000 + keyTokens)
            let queries = MLXRandom.normal([1, 1, 4, 128], key: MLXRandom.key(seed))
                .asType(dtype)
            let pooled = MLXRandom.normal([1, maxBlocks, 128], key: MLXRandom.key(seed + 1))
                .asType(dtype)
            eval(queries, pooled)
            let parent = Qwen4ExpGatheredQSA.decodeSelectedBlocks(
                indexQueries: queries, pooledIndexKeys: pooled, keyTokens: keyTokens,
                indexerHeadDim: 128, maxBlocks: maxBlocks, blockBudget: blockBudget,
                decodeSelector: false, selectorV2: false)
            eval(parent)
            XCTAssertEqual(parent.shape, [1, 1, blockBudget])
            for (decodeSelector, selectorV2) in [
                (true, false), (true, true), (false, true),
            ] {
                let candidate = Qwen4ExpGatheredQSA.decodeSelectedBlocks(
                    indexQueries: queries, pooledIndexKeys: pooled, keyTokens: keyTokens,
                    indexerHeadDim: 128, maxBlocks: maxBlocks, blockBudget: blockBudget,
                    decodeSelector: decodeSelector, selectorV2: selectorV2)
                eval(candidate)
                assertSameInt32(
                    candidate, parent,
                    "decode keyTokens=\(keyTokens) dtype=\(dtype) decodeSelector=\(decodeSelector) v2=\(selectorV2)"
                )
            }
        }
    }

    func testVerifySelectedBlocksFlagCombinationsMatchParent() throws {
        let ratio = 4
        let tokenBudget = 2_048
        let blockBudget = tokenBudget / ratio
        for offset in [2_049, 4_437] {
            for width in 2 ... 6 {
                let keyTokens = offset + width
                let maxBlocks = keyTokens / ratio
                let seed = UInt64(42_000 + offset * 10 + width)
                let queries = MLXRandom.normal([1, width, 4, 128], key: MLXRandom.key(seed))
                    .asType(.bfloat16)
                let pooled = MLXRandom.normal([1, maxBlocks, 128], key: MLXRandom.key(seed + 1))
                    .asType(.bfloat16)
                eval(queries, pooled)
                let parent = Qwen4ExpGatheredQSA.verifySelectedBlocks(
                    indexQueries: queries, pooledIndexKeys: pooled, keyTokens: keyTokens,
                    indexerHeadDim: 128, maxBlocks: maxBlocks, blockBudget: blockBudget,
                    ratio: ratio, decodeSelector: false, selectorV2: false)
                eval(parent)
                XCTAssertEqual(parent.shape, [1, width, min(maxBlocks, blockBudget)])
                for (decodeSelector, selectorV2) in [
                    (true, false), (true, true), (false, true),
                ] {
                    let candidate = Qwen4ExpGatheredQSA.verifySelectedBlocks(
                        indexQueries: queries, pooledIndexKeys: pooled, keyTokens: keyTokens,
                        indexerHeadDim: 128, maxBlocks: maxBlocks, blockBudget: blockBudget,
                        ratio: ratio, decodeSelector: decodeSelector, selectorV2: selectorV2)
                    eval(candidate)
                    assertSameInt32(
                        candidate, parent,
                        "verify offset=\(offset) width=\(width) decodeSelector=\(decodeSelector) v2=\(selectorV2)"
                    )
                }
            }
            Memory.clearCache()
        }
    }

    // MARK: attendDecode / attendVerify flag parity

    func testAttendDecodeSelectorFlagCombinationsMatchParent() throws {
        let queryHeads = 4
        let kvHeads = 2
        let headDim = 16
        let indexerHeads = 4
        let indexerDim = 128
        let ratio = 4
        let tokenBudget = 2_048
        let keyTokens = 2_403
        let maxBlocks = keyTokens / ratio
        for dtype in [DType.bfloat16, .float16] {
            let seed = UInt64(43_000 + (dtype == .bfloat16 ? 0 : 1))
            func seeded(_ shape: [Int], _ key: UInt64) -> MLXArray {
                let value = MLXRandom.normal(shape, key: MLXRandom.key(key)).asType(dtype)
                eval(value)
                return value
            }
            let queries = seeded([1, queryHeads, 1, headDim], seed)
            let keys = seeded([1, kvHeads, keyTokens, headDim], seed + 1)
            let values = seeded([1, kvHeads, keyTokens, headDim], seed + 2)
            let indexQueries = seeded([1, 1, indexerHeads, indexerDim], seed + 3)
            let pooled = seeded([1, maxBlocks, indexerDim], seed + 4)
            let parent = Qwen4ExpGatheredQSA.attendDecode(
                queries: queries, keys: keys, values: values, indexQueries: indexQueries,
                pooledIndexKeys: pooled, queryHeads: queryHeads, kvHeads: kvHeads,
                headDim: headDim, indexerHeadDim: indexerDim, compressRatio: ratio,
                tokenBudget: tokenBudget, decodeSelector: false, selectorV2: false)
            eval(parent)
            XCTAssertEqual(parent.shape, [1, 1, queryHeads, headDim])
            for (decodeSelector, selectorV2) in [
                (true, false), (true, true), (false, true),
            ] {
                let candidate = Qwen4ExpGatheredQSA.attendDecode(
                    queries: queries, keys: keys, values: values, indexQueries: indexQueries,
                    pooledIndexKeys: pooled, queryHeads: queryHeads, kvHeads: kvHeads,
                    headDim: headDim, indexerHeadDim: indexerDim, compressRatio: ratio,
                    tokenBudget: tokenBudget, decodeSelector: decodeSelector,
                    selectorV2: selectorV2)
                eval(candidate)
                assertBitIdentical(
                    candidate, parent,
                    "attendDecode dtype=\(dtype) decodeSelector=\(decodeSelector) v2=\(selectorV2)")
            }
            Memory.clearCache()
        }
    }

    func testAttendVerifySelectorFlagCombinationsMatchParent() throws {
        let queryHeads = 4
        let kvHeads = 2
        let headDim = 16
        let indexerHeads = 4
        let indexerDim = 128
        let ratio = 4
        let tokenBudget = 2_048
        for (width, keyTokens) in [
            (2, 16_390), (5, 16_390), (6, 16_390), (9, 65_540), (15, 65_540),
        ] {
            let maxBlocks = keyTokens / ratio
            let seed = UInt64(44_000 + width)
            func seeded(_ shape: [Int], _ key: UInt64) -> MLXArray {
                let value = MLXRandom.normal(shape, key: MLXRandom.key(key)).asType(.bfloat16)
                eval(value)
                return value
            }
            let queries = seeded([1, queryHeads, width, headDim], seed)
            let keys = seeded([1, kvHeads, keyTokens, headDim], seed + 1)
            let values = seeded([1, kvHeads, keyTokens, headDim], seed + 2)
            let indexQueries = seeded([1, width, indexerHeads, indexerDim], seed + 3)
            let pooled = seeded([1, maxBlocks, indexerDim], seed + 4)
            let parent = Qwen4ExpGatheredQSA.attendVerify(
                queries: queries, keys: keys, values: values, indexQueries: indexQueries,
                pooledIndexKeys: pooled, queryHeads: queryHeads, kvHeads: kvHeads,
                headDim: headDim, indexerHeadDim: indexerDim, compressRatio: ratio,
                tokenBudget: tokenBudget, minKeyTokens: 64, decodeSelector: false,
                selectorV2: false)
            eval(parent)
            XCTAssertEqual(parent.shape, [1, width, queryHeads, headDim])
            for (decodeSelector, selectorV2) in [
                (true, false), (true, true), (false, true),
            ] {
                let candidate = Qwen4ExpGatheredQSA.attendVerify(
                    queries: queries, keys: keys, values: values, indexQueries: indexQueries,
                    pooledIndexKeys: pooled, queryHeads: queryHeads, kvHeads: kvHeads,
                    headDim: headDim, indexerHeadDim: indexerDim, compressRatio: ratio,
                    tokenBudget: tokenBudget, minKeyTokens: 64, decodeSelector: decodeSelector,
                    selectorV2: selectorV2)
                eval(candidate)
                assertBitIdentical(
                    candidate, parent,
                    "attendVerify width=\(width) decodeSelector=\(decodeSelector) v2=\(selectorV2)")
            }
            Memory.clearCache()
        }
    }

    /// Direct callers that pass only `decodeSelector` keep the parent semantics
    /// (the old implementation derived `selectorV2` from `decodeSelector`);
    /// explicit `selectorV2: false` still selects the legacy narrow path.
    func testAttendDecodeDefaultSelectorV2PreservesParentSemantics() throws {
        let queryHeads = 4
        let kvHeads = 2
        let headDim = 16
        let indexerHeads = 4
        let indexerDim = 128
        let ratio = 4
        let tokenBudget = 2_048
        let keyTokens = 2_403
        let maxBlocks = keyTokens / ratio
        let seed: UInt64 = 43_300
        func seeded(_ shape: [Int], _ key: UInt64) -> MLXArray {
            let value = MLXRandom.normal(shape, key: MLXRandom.key(key)).asType(.bfloat16)
            eval(value)
            return value
        }
        let queries = seeded([1, queryHeads, 1, headDim], seed)
        let keys = seeded([1, kvHeads, keyTokens, headDim], seed + 1)
        let values = seeded([1, kvHeads, keyTokens, headDim], seed + 2)
        let indexQueries = seeded([1, 1, indexerHeads, indexerDim], seed + 3)
        let pooled = seeded([1, maxBlocks, indexerDim], seed + 4)
        func attend(_ decodeSelector: Bool, _ selectorV2: Bool?) -> MLXArray {
            let output = Qwen4ExpGatheredQSA.attendDecode(
                queries: queries, keys: keys, values: values, indexQueries: indexQueries,
                pooledIndexKeys: pooled, queryHeads: queryHeads, kvHeads: kvHeads,
                headDim: headDim, indexerHeadDim: indexerDim, compressRatio: ratio,
                tokenBudget: tokenBudget, decodeSelector: decodeSelector,
                selectorV2: selectorV2)
            eval(output)
            return output
        }
        assertBitIdentical(
            attend(true, nil), attend(true, true),
            "attendDecode default selectorV2 follows decodeSelector")
        assertBitIdentical(
            attend(false, nil), attend(false, false),
            "attendDecode default selectorV2 false")
        assertBitIdentical(
            attend(true, nil), attend(true, false),
            "selectorV2:false keeps the narrow selector path")
    }

    /// `Qwen4ExpAttention.init` resolves the forwarded flags dynamically (off
    /// takes the parent pair; on forwards the model's resolved pair).
    func testQwen4ExpAttentionInitResolvesForwardedFlags() {
        var config = Qwen4ExpTextConfiguration()
        config.modelType = "qwen4_moe_text"
        let off = Qwen4ExpDecodeSelector.$forwardingOverride.withValue(false) {
            Qwen4ExpAttention(config)
        }
        let on = Qwen4ExpDecodeSelector.$forwardingOverride.withValue(true) {
            Qwen4ExpAttention(config)
        }
        XCTAssertTrue(off.decodeSelector)
        XCTAssertFalse(off.forwardedDecodeSelector)
        XCTAssertFalse(off.forwardedSelectorV2)
        XCTAssertEqual(on.forwardedDecodeSelector, on.decodeSelector)
        XCTAssertEqual(on.forwardedSelectorV2, on.selectorV2)
        XCTAssertTrue(
            on.forwardedDecodeSelector != off.forwardedDecodeSelector
                || on.forwardedSelectorV2 != off.forwardedSelectorV2,
            "on must engage at least one forwarded selector flag")
    }

    // MARK: Crossover and canonical verify-column forwarding

    private func crossoverOutput(
        dtype: DType, offset: Int, width: Int, decodeSelector: Bool, selectorV2: Bool
    ) throws -> MLXArray {
        let length = offset + width
        func seeded(_ shape: [Int], _ seed: UInt64) -> MLXArray {
            let value = MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(dtype)
            eval(value)
            return value
        }
        let queries = seeded([1, 24, width, 256], 45_100)
        let keys = seeded([1, 2, length, 256], 45_101)
        let values = seeded([1, 2, length, 256], 45_102)
        let indexKeys = seeded([1, length, 128], 45_103)
        let indexQueries = seeded([1, width, 4, 128], 45_104)
        let positions = MLXArray(0 ..< length).asType(.int32).reshaped([1, length])
        let kind = CBv2LayerKind(
            attention: .full, headDim: 256, kvHeads: 2, queryHeads: 24,
            qwen4IndexerCompressRatio: 4)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 64 << 20, maxPrefillChunk: 4_096,
                nominalMaxSequenceLength: 4_096, segmentSizeBytes: 4 << 20,
                layerDTypes: [dtype]))
        let state = try backend.makeSequenceState(
            layerKinds: [kind], promptLength: length, maxLength: 4_096)
        defer { backend.release(state) }
        let row = try XCTUnwrap(state[0] as? PagedSequenceKV)
        row.write(
            keys: keys[0, 0..., 0 ..< offset, 0...],
            values: values[0, 0..., 0 ..< offset, 0...])
        let cache = backend.makeLayerCaches()[0]
        cache.setRows([row])
        defer {
            Stream.gpu.synchronize()
            cache.setRows([])
        }
        cache.mtpSerializesRectangularAttention = true
        let gathered: CBv2Qwen4GatheredCache = cache
        gathered.qwen4IndexKeys = indexKeys
        gathered.qwen4IndexPositionIds = positions
        let output = Qwen4ExpGatheredQSA.attendCrossover(
            cache: cache, queries: queries,
            keys: keys[0..., 0..., offset ..< length, 0...],
            values: values[0..., 0..., offset ..< length, 0...],
            indexQueries: indexQueries, offset: offset,
            queryHeads: 24, kvHeads: 2, headDim: 256, indexerHeadDim: 128,
            compressRatio: 4, tokenBudget: 2_048, scale: 1.0 / 16.0,
            indexKeyNorm: { $0 }, applyIndexRope: { x, _ in x },
            incrementalDecode: false, decodeSelector: decodeSelector, selectorV2: selectorV2)
        eval(output)
        XCTAssertEqual(row.absoluteOffset, length)
        return output
    }

    func testAttendCrossoverSelectorFlagsKeepParentBits() throws {
        let offset = 2_049
        let width = 4
        for dtype in [DType.bfloat16, .float16] {
            let reference = try crossoverOutput(
                dtype: dtype, offset: offset, width: width, decodeSelector: false,
                selectorV2: false)
            for (decodeSelector, selectorV2) in [
                (true, false), (true, true), (false, true),
            ] {
                let candidate = try crossoverOutput(
                    dtype: dtype, offset: offset, width: width,
                    decodeSelector: decodeSelector, selectorV2: selectorV2)
                for column in 0 ..< width {
                    assertBitIdentical(
                        candidate[0, column], reference[0, column],
                        "crossover dtype=\(dtype) column=\(column) decodeSelector=\(decodeSelector) v2=\(selectorV2)"
                    )
                }
            }
            Memory.clearCache()
        }
    }

    private func canonicalOutput(
        width: Int, decodeSelector: Bool, selectorV2: Bool
    ) throws -> MLXArray {
        let offset = 2_052
        let keyTokens = offset + width
        let queryHeads = 4
        let kvHeads = 2
        let headDim = 16
        let seed = UInt64(46_000 + width)
        func seeded(_ shape: [Int], _ key: UInt64) -> MLXArray {
            let value = MLXRandom.normal(shape, key: MLXRandom.key(key)).asType(.bfloat16)
            eval(value)
            return value
        }
        let queries = seeded([1, queryHeads, width, headDim], seed)
        let keys = seeded([1, kvHeads, keyTokens, headDim], seed + 1)
        let values = seeded([1, kvHeads, keyTokens, headDim], seed + 2)
        let indexKeys = seeded([1, keyTokens, 128], seed + 3)
        let indexQueries = seeded([1, width, 4, 128], seed + 4)
        let positions = MLXArray(0 ..< keyTokens).asType(.int32).reshaped([1, keyTokens])
        let kind = CBv2LayerKind(
            attention: .full, headDim: headDim, kvHeads: kvHeads, queryHeads: queryHeads,
            qwen4IndexerCompressRatio: 4)
        let cache = CBv2LayerCache(layerIndex: 0, kind: kind)
        cache.mtpSerializesRectangularAttention = true
        cache.qwen4IndexKeys = indexKeys
        cache.qwen4IndexPositionIds = positions
        let output = Qwen4ExpGatheredQSA.attendCanonicalSparseColumns(
            cache: cache, queries: queries, keys: keys, values: values,
            indexQueries: indexQueries, queryHeads: queryHeads, kvHeads: kvHeads,
            headDim: headDim, indexerHeadDim: 128, compressRatio: 4, tokenBudget: 2_048,
            indexKeyNorm: { $0 }, applyIndexRope: { x, _ in x },
            incrementalDecode: false, decodeSelector: decodeSelector, selectorV2: selectorV2)
        eval(output)
        return output
    }

    func testAttendCanonicalSparseColumnsSelectorFlagsKeepParentBits() throws {
        for width in [2, 4] {
            let reference = try canonicalOutput(
                width: width, decodeSelector: false, selectorV2: false)
            XCTAssertEqual(reference.shape, [1, width, 4, 16])
            for (decodeSelector, selectorV2) in [
                (true, false), (true, true), (false, true),
            ] {
                let candidate = try canonicalOutput(
                    width: width, decodeSelector: decodeSelector, selectorV2: selectorV2)
                assertBitIdentical(
                    candidate, reference,
                    "canonical width=\(width) decodeSelector=\(decodeSelector) v2=\(selectorV2)")
            }
            Memory.clearCache()
        }
    }

    // MARK: Source guards for selector forwarding

    private static var packageRoot: URL {
        var url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        while !FileManager.default.fileExists(
            atPath: url.appendingPathComponent("Package.swift").path)
        {
            url.deleteLastPathComponent()
        }
        return url
    }

    private func source(_ relative: String) throws -> String {
        try String(
            contentsOf: Self.packageRoot.appendingPathComponent(relative), encoding: .utf8)
    }

    private func normalized(_ text: String) -> String {
        text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    /// The text inside the first call's parentheses after `marker`.
    private func callArguments(_ source: String, marker: String, occurrence: Int = 0) throws
        -> String
    {
        var search = source.startIndex
        var found: Range<String.Index>?
        for _ in 0 ... occurrence {
            found = source.range(of: marker, range: search ..< source.endIndex)
            guard let range = found else { return "" }
            search = range.upperBound
        }
        guard let range = found else { return "" }
        let open: String.Index
        if marker.hasSuffix("(") {
            open = source.index(before: range.upperBound)
        } else if let next = source[range.upperBound...].firstIndex(of: "(") {
            open = next
        } else {
            return ""
        }
        var depth = 0
        var index = open
        while index < source.endIndex {
            let character = source[index]
            if character == "(" { depth += 1 }
            if character == ")" {
                depth -= 1
                if depth == 0 {
                    let inner = source[source.index(after: open) ..< index]
                    return normalized(String(inner))
                }
            }
            index = source.index(after: index)
        }
        return ""
    }

    private func expectForwarded(
        _ sourceName: String, marker: String, occurrence: Int = 0,
        decodeExpression: String = "decodeSelector", v2Expression: String = "selectorV2",
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let text = try source(sourceName)
        let arguments = try callArguments(text, marker: marker, occurrence: occurrence)
        XCTAssertFalse(
            arguments.isEmpty, "\(sourceName): missing call \(marker)", file: file, line: line)
        XCTAssertTrue(
            arguments.contains("decodeSelector: \(decodeExpression)"),
            "\(sourceName): \(marker) must forward decodeSelector: \(decodeExpression); got \(arguments)",
            file: file, line: line)
        XCTAssertTrue(
            arguments.contains("selectorV2: \(v2Expression)"),
            "\(sourceName): \(marker) must forward selectorV2: \(v2Expression); got \(arguments)",
            file: file, line: line)
    }

    func testSelectorForwardingFlagIsDefaultOffAndResolvesParent() {
        XCTAssertEqual(
            Qwen4ExpDecodeSelector.forwardingKey, "DARKBLOOM_QWEN4_QSA_SELECTOR_FORWARD")
        let key = Qwen4ExpDecodeSelector.forwardingKey
        XCTAssertFalse(Qwen4ExpDecodeSelector.forwardingEnabled(environment: [:]))
        XCTAssertTrue(Qwen4ExpDecodeSelector.forwardingEnabled(environment: [key: "1"]))
        for value in ["", "0", "true", "on", "yes", "01", " 1", "1 "] {
            XCTAssertFalse(
                Qwen4ExpDecodeSelector.forwardingEnabled(environment: [key: value]),
                "\(value) must not enable \(key)")
        }
        // Flag off: the verify / crossover / canonical call sites take the
        // parent (false, false), irrespective of the model's resolved flags.
        XCTAssertEqual(
            Qwen4ExpDecodeSelector.forwardedFlags(
                decodeSelector: true, selectorV2: true, forwarding: false
            ).decodeSelector, false)
        XCTAssertEqual(
            Qwen4ExpDecodeSelector.forwardedFlags(
                decodeSelector: true, selectorV2: true, forwarding: false
            ).selectorV2, false)
        // Flag on: pass the resolved flags through.
        let both = Qwen4ExpDecodeSelector.forwardedFlags(
            decodeSelector: true, selectorV2: true, forwarding: true)
        XCTAssertTrue(both.decodeSelector)
        XCTAssertTrue(both.selectorV2)
        let legacy = Qwen4ExpDecodeSelector.forwardedFlags(
            decodeSelector: true, selectorV2: false, forwarding: true)
        XCTAssertTrue(legacy.decodeSelector)
        XCTAssertFalse(legacy.selectorV2)
        if ProcessInfo.processInfo.environment[key] == nil {
            XCTAssertFalse(Qwen4ExpDecodeSelector.forwardingEnabledInProcess)
            XCTAssertFalse(
                Qwen4ExpDecodeSelector.forwardedFlags(
                    decodeSelector: true, selectorV2: true
                ).decodeSelector)
        } else {
            XCTAssertEqual(
                Qwen4ExpDecodeSelector.forwardingEnabledInProcess,
                ProcessInfo.processInfo.environment[key] == "1")
            XCTAssertEqual(
                Qwen4ExpDecodeSelector.forwardedFlags(
                    decodeSelector: true, selectorV2: true
                ).decodeSelector,
                ProcessInfo.processInfo.environment[key] == "1")
        }
        XCTAssertTrue(
            Qwen4ExpDecodeSelector.$forwardingOverride.withValue(true) {
                Qwen4ExpDecodeSelector.forwardedFlags(
                    decodeSelector: true, selectorV2: true)
            }.decodeSelector)
        XCTAssertFalse(
            Qwen4ExpDecodeSelector.$forwardingOverride.withValue(false) {
                Qwen4ExpDecodeSelector.forwardedFlags(
                    decodeSelector: true, selectorV2: true)
            }.decodeSelector)
    }

    func testSelectorFlagsAreForwardedAtEveryQwen4CallSite() throws {
        try expectForwarded(
            "Libraries/MLXLLM/Models/Qwen4Exp.swift",
            marker: "Qwen4ExpGatheredQSA.attendCrossover(",
            decodeExpression: "forwardedDecodeSelector",
            v2Expression: "forwardedSelectorV2")
        try expectForwarded(
            "Libraries/MLXLLM/Models/Qwen4Exp.swift",
            marker: "Qwen4ExpGatheredQSA.attendCanonicalSparseColumns(",
            decodeExpression: "forwardedDecodeSelector",
            v2Expression: "forwardedSelectorV2")
        try expectForwarded(
            "Libraries/MLXLLM/Models/Qwen4Exp.swift",
            marker: "Qwen4ExpGatheredQSA.attendVerify(",
            decodeExpression: "forwardedDecodeSelector",
            v2Expression: "forwardedSelectorV2")
        // The gathered-decode call site keeps its pre-existing parent flags
        // (`decodeSelector: selectorV2`), now with `selectorV2: selectorV2`
        // forwarded; changing decodeSelector to `decodeSelector` would alter
        // non-M5-Ultra behavior and break exact rollback.
        let decodeArguments = try callArguments(
            try source("Libraries/MLXLLM/Models/Qwen4Exp.swift"),
            marker: "Qwen4ExpGatheredQSA.attendDecode(")
        XCTAssertTrue(
            decodeArguments.contains("decodeSelector: selectorV2"),
            "Qwen4Exp decode call must preserve decodeSelector: selectorV2; got \(decodeArguments)")
        XCTAssertTrue(
            decodeArguments.contains("selectorV2: selectorV2"),
            "Qwen4Exp decode call must forward selectorV2: selectorV2; got \(decodeArguments)")
        XCTAssertFalse(
            decodeArguments.contains("decodeSelector: decodeSelector"),
            "Qwen4Exp decode call must preserve the parent decodeSelector flag; got \(decodeArguments)"
        )
        try expectForwarded(
            "Libraries/MLXLLM/Models/Qwen4ExpQSACrossover.swift",
            marker: "attendDecode(")
        try expectForwarded(
            "Libraries/MLXLLM/Models/Qwen4ExpCanonicalVerifyQSA.swift",
            marker: "attendDecode(")
        try expectForwarded(
            "Libraries/MLXLLM/Models/Qwen4ExpQSA.swift",
            marker: "var selectedBlockRows = verifySelectedBlocks(")
        let qsaSource = try source("Libraries/MLXLLM/Models/Qwen4ExpQSA.swift")
        let decodeCall = try callArguments(
            qsaSource, marker: "let selectedBlocks = decodeSelectedBlocks(")
        XCTAssertTrue(
            qsaSource.contains("let resolvedSelectorV2 = selectorV2 ?? decodeSelector"),
            "attendDecode must default selectorV2 to decodeSelector for direct callers")
        XCTAssertTrue(
            decodeCall.contains("decodeSelector: decodeSelector, selectorV2: resolvedSelectorV2"),
            "attendDecode must forward selectorV2 to decodeSelectedBlocks; got \(decodeCall)")
        XCTAssertFalse(
            decodeCall.contains("selectorV2: decodeSelector"),
            "attendDecode must not reuse decodeSelector as selectorV2; got \(decodeCall)")
        let verifyArguments = try callArguments(
            qsaSource, marker: "var selectedBlockRows = verifySelectedBlocks(")
        XCTAssertTrue(
            verifyArguments.contains("decodeSelector: decodeSelector, selectorV2: selectorV2"),
            "attendVerify must forward both selector flags to verifySelectedBlocks; got \(verifyArguments)"
        )
    }

    // MARK: PagedLayerCache compact selected writes (T2-04-F1, T2-07-F2)

    private enum CompactWrite {
        case selectedKV
        case selectedBlocks
        case selectedBlocksBatch
    }

    private func pagedFixture() throws
        -> (
            backend: PagedKVBackend, states: [CBv2SequenceKV?], row: PagedSequenceKV,
            cache: PagedLayerCache
        )
    {
        let kind = CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 1)
        let backend = try PagedKVBackend(
            layerKinds: [kind],
            config: .init(
                capacityBytes: 8 << 20, maxPrefillChunk: 32, nominalMaxSequenceLength: 64,
                segmentSizeBytes: 32_768, layerDTypes: [.bfloat16]))
        let states = try backend.makeSequenceState(
            layerKinds: [kind], promptLength: 0, maxLength: 64)
        let cache = try XCTUnwrap(backend.makeLayerCaches().first)
        let row = try XCTUnwrap(states[0] as? PagedSequenceKV)
        cache.setRetainsChunkForBorrowers(false)
        cache.setRows([row])
        return (backend, states, row, cache)
    }

    private func kv(_ tokens: Int, _ seed: UInt64) -> (MLXArray, MLXArray) {
        let keys = MLXRandom.normal([1, 1, tokens, 64], key: MLXRandom.key(seed))
            .asType(.bfloat16)
        let values = MLXRandom.normal([1, 1, tokens, 64], key: MLXRandom.key(seed + 1))
            .asType(.bfloat16)
        eval(keys, values)
        return (keys, values)
    }

    private func selectedBlocks() -> MLXArray {
        var blocks = [Int32](repeating: 0, count: 512)
        blocks[1] = 1
        return MLXArray(blocks, [1, 1, 512])
    }

    private func compactWrite(
        _ write: CompactWrite, cache: PagedLayerCache, keys: MLXArray, values: MLXArray,
        queryOffset: Int
    ) throws {
        switch write {
        case .selectedKV:
            let indices = MLXArray([Int32(0), 4, 8])
            XCTAssertTrue(cache.qwen4CanGatherSelectedKV(keys: keys, values: values))
            let gathered = cache.qwen4UpdateAndGatherSelectedKV(
                keys: keys, values: values, tokenIndices: indices)
            eval(gathered.keys, gathered.values)
        case .selectedBlocks:
            let blocks = selectedBlocks()
            XCTAssertTrue(cache.qwen4CanGatherSelectedBlocks(keys: keys, values: values))
            let gathered = cache.qwen4UpdateAndGatherSelectedBlocks(
                keys: keys, values: values, selectedBlocks: blocks, queryOffset: queryOffset)
            eval(gathered.keys, gathered.values)
        case .selectedBlocksBatch:
            let blocks = selectedBlocks()
            let batch = PagedSelectedBlockBatch(capacity: 1)
            XCTAssertTrue(
                cache.qwen4CanGatherSelectedBlocks(keys: keys, values: values, into: batch))
            let slot = cache.qwen4UpdateAndGatherSelectedBlocks(
                keys: keys, values: values, selectedBlocks: blocks, queryOffset: queryOffset,
                into: batch)
            XCTAssertEqual(slot, 0)
            if let gathered = batch.gathered() { eval(gathered.keys, gathered.values) }
        }
    }

    /// Each compact selected write drops the writing row's prompt mirror.
    func testCompactSelectedWritesDropThePromptMirror() throws {
        for write in [CompactWrite.selectedKV, .selectedBlocks, .selectedBlocksBatch] {
            let fixture = try pagedFixture()
            defer {
                Stream.gpu.synchronize()
                fixture.cache.setRows([])
                fixture.backend.release(fixture.states)
            }
            let cache = fixture.cache
            cache.prefillMirrorAllowed = true
            let prompt = kv(8, 47_001)
            let views = cache.updateKVAndAdvanceOffsets(keys: prompt.0, values: prompt.1)
            eval(views[0].keys, views[0].values)
            XCTAssertEqual(cache.prefillMirrorChunks, 1, "\(write)")
            XCTAssertGreaterThan(cache.prefillMirrorBytes, 0, "\(write)")

            let step = kv(1, 47_011)
            try compactWrite(
                write, cache: cache, keys: step.0, values: step.1, queryOffset: 8)
            XCTAssertEqual(cache.prefillMirrorBytes, 0, "\(write) must drop the prompt mirror")
            XCTAssertEqual(cache.prefillMirrorChunks, 1, "\(write) did not create a new mirror")
            XCTAssertEqual(fixture.row.absoluteOffset, 9, "\(write) must advance the row once")
        }
    }

    /// Each compact selected write calls `CBv2LayerSubmission.layerBoundary`
    /// for its layer; a fresh scope sees exactly one partial submission.
    func testCompactSelectedWritesEmitLayerBoundaryUnderScope() throws {
        for write in [CompactWrite.selectedKV, .selectedBlocks, .selectedBlocksBatch] {
            let fixture = try pagedFixture()
            defer {
                Stream.gpu.synchronize()
                fixture.cache.setRows([])
                fixture.backend.release(fixture.states)
            }
            let cache = fixture.cache
            let prompt = kv(8, 47_101)
            let views = cache.updateKVAndAdvanceOffsets(keys: prompt.0, values: prompt.1)
            eval(views[0].keys, views[0].values)
            let step = kv(1, 47_111)
            let beforeTotal = CBv2LayerSubmission.submissionCount()
            var scopeSubmissions = -1
            CBv2LayerSubmission.withScope(
                stride: 1, mayEvaluate: { true }, afterFailedSubmission: {}
            ) {
                let before = CBv2LayerSubmission.current?.submissions ?? -1
                try? compactWrite(
                    write, cache: cache, keys: step.0, values: step.1, queryOffset: 8)
                let after = CBv2LayerSubmission.current?.submissions ?? -1
                scopeSubmissions = after - before
            }
            XCTAssertEqual(
                scopeSubmissions, 1, "\(write) must call layerBoundary exactly once per layer")
            XCTAssertGreaterThan(
                CBv2LayerSubmission.submissionCount(), beforeTotal,
                "\(write) must submit early inside a layer-submission scope")
            XCTAssertEqual(fixture.row.absoluteOffset, 9, "\(write) must advance the row once")
        }
    }

    /// Wrapping a compact selected-block write in a layer-submission scope
    /// leaves its gathered bytes and row position identical to the parent call.
    func testLayerSubmissionScopeKeepsCompactSelectedGatherBytes() throws {
        func run(scoped: Bool, seed: UInt64) throws -> (keys: [UInt8], values: [UInt8], offset: Int)
        {
            let fixture = try pagedFixture()
            defer {
                Stream.gpu.synchronize()
                fixture.cache.setRows([])
                fixture.backend.release(fixture.states)
            }
            let prompt = kv(8, seed)
            let views = fixture.cache.updateKVAndAdvanceOffsets(keys: prompt.0, values: prompt.1)
            eval(views[0].keys, views[0].values)
            let step = kv(1, seed + 2)
            let blocks = selectedBlocks()
            var gathered: (keys: MLXArray, values: MLXArray)!
            if scoped {
                CBv2LayerSubmission.withScope(
                    stride: 1, mayEvaluate: { true }, afterFailedSubmission: {}
                ) {
                    gathered = fixture.cache.qwen4UpdateAndGatherSelectedBlocks(
                        keys: step.0, values: step.1, selectedBlocks: blocks, queryOffset: 8)
                }
            } else {
                gathered = fixture.cache.qwen4UpdateAndGatherSelectedBlocks(
                    keys: step.0, values: step.1, selectedBlocks: blocks, queryOffset: 8)
            }
            eval(gathered.keys, gathered.values)
            return (
                bytes(gathered.keys), bytes(gathered.values), fixture.row.absoluteOffset
            )
        }
        let plain = try run(scoped: false, seed: 47_201)
        let scoped = try run(scoped: true, seed: 47_201)
        XCTAssertEqual(plain.offset, scoped.offset)
        XCTAssertEqual(plain.keys, scoped.keys)
        XCTAssertEqual(plain.values, scoped.values)
    }

    private func functionBody(_ source: String, signature: String, occurrence: Int = 0) throws
        -> String
    {
        var search = source.startIndex
        var found: Range<String.Index>?
        for _ in 0 ... occurrence {
            found = source.range(of: signature, range: search ..< source.endIndex)
            guard let range = found else { return "" }
            search = range.upperBound
        }
        guard let range = found,
            let open = source[range.upperBound...].firstIndex(of: "{")
        else { return "" }
        var depth = 0
        var index = open
        while index < source.endIndex {
            let character = source[index]
            if character == "{" { depth += 1 }
            if character == "}" {
                depth -= 1
                if depth == 0 {
                    return normalized(String(source[open ... index]))
                }
            }
            index = source.index(after: index)
        }
        return ""
    }

    private func requireOrdered(
        _ body: String, _ parts: [String], _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        var search = body.startIndex
        for part in parts {
            guard let range = body.range(of: part, range: search ..< body.endIndex) else {
                XCTFail(
                    "\(label): missing or out of order `\(part)` in \(body)", file: file, line: line
                )
                return
            }
            search = range.upperBound
        }
    }

    /// T2-04-F1 ordering: `layerBoundary` runs before the mirror drop and
    /// before any row mutation in all three compact selected writes.
    func testCompactSelectedWritesEmitBoundaryBeforeMirrorDropAndWrite() throws {
        let source = try source(
            "Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/PagedLayerCache.swift")
        let kvBody = try functionBody(
            source, signature: "public func qwen4UpdateAndGatherSelectedKV(")
        XCTAssertFalse(kvBody.isEmpty)
        requireOrdered(
            kvBody,
            [
                "CBv2LayerSubmission.layerBoundary(layer: layerIndex, [keys, values])",
                "dropPrefillMirrorsForDecodeCall()", "row.write(",
            ],
            "qwen4UpdateAndGatherSelectedKV")
        for occurrence in 0 ..< 2 {
            let body = try functionBody(
                source, signature: "public func qwen4UpdateAndGatherSelectedBlocks(",
                occurrence: occurrence)
            XCTAssertFalse(body.isEmpty, "missing selected-blocks overload \(occurrence)")
            requireOrdered(
                body,
                [
                    "CBv2LayerSubmission.layerBoundary(layer: layerIndex, [keys, values])",
                    "dropPrefillMirrorsForDecodeCall()", "row.write(",
                ],
                "qwen4UpdateAndGatherSelectedBlocks[\(occurrence)]")
        }
    }
}
