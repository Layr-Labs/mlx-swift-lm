import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// Tests of the native sparse-GQA attention kernels at both Qwen4
    /// geometries: Flash-Next 24 query heads (GQA 12) and A3B 16 query heads
    /// (GQA 8), each over 2 KV heads of dimension 256 with 512 selected
    /// 4-token blocks.
    ///
    /// The Steel kernel stages one KV head's query group as rows of a
    /// 16-row tile, and each row's scores, softmax and output depend only on
    /// that row. So the GQA 8 kernel must reproduce, bit for bit, the GQA 12
    /// kernel's rows for the same eight queries. The scalar, parallel,
    /// strided and compact variants are checked the same way, and the
    /// result against a float32 masked reference.
    ///
    /// The dispatch counters are process-wide, so run this suite alone.
    @Suite(.serialized)
    struct Qwen4ExpSparseGQATests {
        typealias Support = Qwen4ExpKernelSupport

        /// Flash-Next keeps its kernel names. Without their threadgroup scratch
        /// clear, its sources are those from before GQA became a parameter, byte
        /// for byte (checksums).
        @Test func flashNextKernelSourcesDifferOnlyByTheScratchClear() {
            #expect(
                qwen4SparseGQASteelKernelName(preserveKVStrides: false, gqa: 12)
                    == "darkbloom_qwen4_qsa_sparse_gqa_s64")
            #expect(
                qwen4SparseGQASteelKernelName(preserveKVStrides: true, gqa: 12)
                    == "darkbloom_qwen4_qsa_sparse_gqa_s64_strided")
            #expect(
                qwen4SparseGQASteelKernelName(preserveKVStrides: false, gqa: 8)
                    == "darkbloom_qwen4_qsa_sparse_gqa_s64_gqa8")
            let clear = qwen4SparseGQASteelScratchClear()
            let steel =
                Support.withoutScratchClear(qwen4SparseGQASteelSource(gqa: 12), clear: clear) ?? ""
            #expect(steel.utf8.count == 10727)
            #expect(Support.fnv1a64(steel) == 0x0E1B_19DF_D6A1_9164)
            #expect(qwen4SparseGQASteelSource(gqa: 8).contains("constexpr int GQA = 8;"))

            let scalarHeader = qwen4SparseGQAScalarHeader(gqa: 12)
            let scalarSource = qwen4SparseGQAScalarSource(gqa: 12)
            #expect(scalarHeader.utf8.count == 6215)
            #expect(Support.fnv1a64(scalarHeader) == 0x4868_DF4B_621E_FB39)
            #expect(scalarSource.utf8.count == 3342)
            #expect(Support.fnv1a64(scalarSource) == 0x7814_3B6D_5086_13A3)
            #expect(qwen4SparseGQAScalarSource(gqa: 8).contains("float acc[8][8];"))

            let scores =
                Support.withoutScratchClear(
                    Qwen4ExpParallelQSA.scoresSource(gqa: 12), clear: clear) ?? ""
            let values =
                Support.withoutScratchClear(
                    Qwen4ExpParallelQSA.valuesSource(gqa: 12),
                    clear: qwen4SparseGQASteelScratchClear(stagesQueries: false)) ?? ""
            #expect(scores.utf8.count == 7406)
            #expect(Support.fnv1a64(scores) == 0x4811_C636_0D15_C784)
            #expect(values.utf8.count == 8013)
            #expect(Support.fnv1a64(values) == 0xA9F1_3CDB_D9E5_3B9E)
        }

        @Test func geometryAcceptsBothQueryHeadCounts() {
            for heads in [16, 24] {
                #expect(
                    Qwen4ExpNativeSparseGQA.matchesGeometry(
                        queryHeads: heads, kvHeads: 2, headDim: 256, selectedWidth: 512))
            }
            for heads in [8, 12, 32, 48] {
                #expect(
                    !Qwen4ExpNativeSparseGQA.matchesGeometry(
                        queryHeads: heads, kvHeads: 2, headDim: 256, selectedWidth: 512))
            }
            let queries = MLXArray.zeros([1, 16, 1, 256], dtype: .bfloat16)
            let keys = MLXArray.zeros([1, 2, 8, 256], dtype: .bfloat16)
            #expect(
                Qwen4ExpNativeSparseGQA.canAttend(
                    queries: queries, keys: keys, values: keys, selectedWidth: 512))
        }

        struct Window {
            let queries16: MLXArray
            /// The same queries as 24 heads: heads 0..<8 of each 12-head
            /// group are the 16-head queries, heads 8..<12 are filler.
            let queries24: MLXArray
            let keys: MLXArray
            let values: MLXArray
            let blocks: MLXArray
            let offset: Int
        }

        static func window(width: Int, keyTokens: Int, dtype: DType, seed: UInt64) -> Window {
            let q16 = MLXRandom.normal([1, 2, 8, width, 256], key: MLXRandom.key(seed))
                .asType(dtype)
            let filler = MLXRandom.normal([1, 2, 4, width, 256], key: MLXRandom.key(seed + 1))
                .asType(dtype)
            let queries16 = q16.reshaped([1, 16, width, 256])
            let queries24 = concatenated([q16, filler], axis: 2).reshaped([1, 24, width, 256])
            let keys = MLXRandom.normal([1, 2, keyTokens, 256], key: MLXRandom.key(seed + 2))
                .asType(dtype)
            let values = MLXRandom.normal([1, 2, keyTokens, 256], key: MLXRandom.key(seed + 3))
                .asType(dtype)
            let offset = keyTokens - width
            // Distinct ascending blocks in every slot the query may read.
            let selected = (0 ..< width).flatMap { column -> [Int32] in
                let complete = (offset + column + 1) / 4
                return (0 ..< 512).map {
                    Int32(complete >= 512 ? $0 * complete / 512 : Swift.min($0, complete - 1))
                }
            }
            let blocks = MLXArray(selected, [1, width, 512])
            eval(queries16, queries24, keys, values, blocks)
            return Window(
                queries16: queries16, queries24: queries24, keys: keys, values: values,
                blocks: blocks, offset: offset)
        }

        /// Heads `kv * 12 + h` of a 24-head output for `h < 8`, as 16 heads.
        /// Outputs are `[1, qL, H, 256]`.
        static func sharedRows(_ output24: MLXArray) -> MLXArray {
            let width = output24.dim(1)
            return output24.reshaped([1, width, 2, 12, 256])[0..., 0..., 0..., 0 ..< 8, 0...]
                .reshaped([1, width, 16, 256])
        }

        /// Float32 reference: each query attends its selected blocks' four
        /// tokens plus the causal tail after its last complete block.
        static func reference(_ w: Window) -> MLXArray {
            let width = w.queries16.dim(2)
            let keyTokens = w.keys.dim(2)
            let blocks = w.blocks.asArray(Int32.self)
            var mask = [Float](repeating: -Float.infinity, count: width * keyTokens)
            for column in 0 ..< width {
                let position = w.offset + column
                let complete = (position + 1) / 4
                for slot in 0 ..< Swift.min(complete, 512) {
                    let block = Int(blocks[column * 512 + slot])
                    for t in 0 ..< 4 where block * 4 + t <= position {
                        mask[column * keyTokens + block * 4 + t] = 0
                    }
                }
                for t in 0 ..< 3 where complete * 4 + t <= position {
                    mask[column * keyTokens + complete * 4 + t] = 0
                }
            }
            let q = w.queries16.asType(.float32).reshaped([1, 2, 8, width, 256])
            let k = w.keys.asType(.float32).reshaped([1, 2, 1, keyTokens, 256])
            let v = w.values.asType(.float32).reshaped([1, 2, 1, keyTokens, 256])
            let scores =
                matmul(q, k.swappedAxes(-1, -2)) / 16
                + MLXArray(mask, [1, 1, 1, width, keyTokens])
            let output = matmul(softmax(scores, axis: -1), v)
            return output.reshaped([1, 16, width, 256]).transposed(0, 2, 1, 3)
        }

        static func attend(
            _ queries: MLXArray, _ w: Window, keys: MLXArray? = nil, values: MLXArray? = nil,
            preserveKVStrides: Bool = false, parallelFullKV: Bool = false,
            compactLogicalKeyTokens: Int? = nil
        ) throws -> MLXArray {
            let output = try #require(
                Qwen4ExpNativeSparseGQA.attend(
                    queries: queries, keys: keys ?? w.keys, values: values ?? w.values,
                    selectedBlocks: w.blocks, qOffset: w.offset,
                    compactLogicalKeyTokens: compactLogicalKeyTokens,
                    preserveKVStrides: preserveKVStrides, parallelScores: parallelFullKV,
                    parallelFullKV: parallelFullKV))
            eval(output)
            return output
        }

        /// The default Steel kernel at GQA 8 equals the GQA 12 kernel on the
        /// shared rows and the float32 reference within bfloat16 rounding.
        @Test(arguments: [DType.bfloat16, .float16])
        func steelGQA8MatchesTheGQA12KernelRows(_ dtype: DType) throws {
            for (width, keyTokens) in [(1, 2053), (6, 2053), (3, 4103), (64, 2101)] {
                let w = Self.window(
                    width: width, keyTokens: keyTokens, dtype: dtype,
                    seed: UInt64(9100 + width + keyTokens))
                let gqa8 = try Self.attend(w.queries16, w)
                let gqa12 = try Self.attend(w.queries24, w)
                #expect(gqa8.shape == [1, width, 16, 256])
                #expect(gqa12.shape == [1, width, 24, 256])
                #expect(
                    Support.bitPatterns(gqa8) == Support.bitPatterns(Self.sharedRows(gqa12)),
                    "\(dtype) S=\(width) keys=\(keyTokens)")
                let expected = Self.reference(w)
                #expect(
                    Support.isClose(gqa8, expected, atol: 2e-2, rtol: 2e-2),
                    "\(dtype) S=\(width) reference \(Support.maxAbsDifference(gqa8, expected))")
            }
        }

        /// Parallel full-KV scores (the decode and verify default), the
        /// strided capacity view and the compact selected-row bank keep the
        /// ordered Steel bits at GQA 8, as they do at GQA 12.
        @Test func decodeAndVerifyVariantsKeepTheSteelBitsAtGQA8() throws {
            for width in [1, 2, 6] {
                let keyTokens = 4103
                let w = Self.window(
                    width: width, keyTokens: keyTokens, dtype: .bfloat16,
                    seed: UInt64(9200 + width))
                let steel = try Self.attend(w.queries16, w)
                let steelBits = Support.bitPatterns(steel)

                let priorParallel = Qwen4ExpParallelQSAInvocation.snapshot()
                let parallel8 = try Self.attend(w.queries16, w, parallelFullKV: true)
                let parallel12 = try Self.attend(w.queries24, w, parallelFullKV: true)
                #expect(Qwen4ExpParallelQSAInvocation.snapshot() - priorParallel == 2)
                #expect(Support.bitPatterns(parallel8) == steelBits, "parallel S=\(width)")
                #expect(
                    Support.bitPatterns(parallel8)
                        == Support.bitPatterns(Self.sharedRows(parallel12)),
                    "parallel GQA 12 rows S=\(width)")

                // A capacity view: 16 spare rows past the logical keys.
                let spareKeys = concatenated(
                    [w.keys, MLXArray.zeros([1, 2, 16, 256], dtype: .bfloat16)], axis: 2)
                let spareValues = concatenated(
                    [w.values, MLXArray.zeros([1, 2, 16, 256], dtype: .bfloat16)], axis: 2)
                eval(spareKeys, spareValues)
                let strided = try Self.attend(
                    w.queries16, w, keys: spareKeys[0..., 0..., 0 ..< keyTokens, 0...],
                    values: spareValues[0..., 0..., 0 ..< keyTokens, 0...],
                    preserveKVStrides: true)
                #expect(Support.bitPatterns(strided) == steelBits, "strided S=\(width)")

                // The compact bank holds each query's 2051 selected rows.
                let rows = Qwen4ExpCompactQSA.tokenIndices(
                    selected: w.blocks, offset: w.offset, keyTokens: keyTokens)
                let valid = (rows .>= 0).reshaped([1, 1, -1, 1])
                let safe = maximum(rows, MLXArray(Int32(0)))
                let compactKeys = MLX.where(valid, w.keys[0..., 0..., safe, 0...], MLXArray(0))
                    .asType(.bfloat16)
                let compactValues = MLX.where(
                    valid, w.values[0..., 0..., safe, 0...], MLXArray(0)
                ).asType(.bfloat16)
                eval(compactKeys, compactValues)
                let compact = try Self.attend(
                    w.queries16, w, keys: compactKeys, values: compactValues,
                    compactLogicalKeyTokens: keyTokens)
                #expect(Support.bitPatterns(compact) == steelBits, "compact S=\(width)")
            }
        }

        /// Prefill query tiles read a capacity view in place (no whole-KV
        /// copy) and keep the contiguous Steel bits, at GQA 8 and 12.
        @Test func prefillTilesReadTheCapacityViewInPlace() throws {
            for (width, keyTokens) in [(64, 2101), (300, 4103)] {
                let w = Self.window(
                    width: width, keyTokens: keyTokens, dtype: .bfloat16,
                    seed: UInt64(9250 + width))
                let spareKeys = concatenated(
                    [w.keys, MLXArray.zeros([1, 2, 40, 256], dtype: .bfloat16)], axis: 2)
                let spareValues = concatenated(
                    [w.values, MLXArray.zeros([1, 2, 40, 256], dtype: .bfloat16)], axis: 2)
                eval(spareKeys, spareValues)
                let viewKeys = spareKeys[0..., 0..., 0 ..< keyTokens, 0...]
                let viewValues = spareValues[0..., 0..., 0 ..< keyTokens, 0...]
                for queries in [w.queries16, w.queries24] {
                    let label = "S=\(width) H=\(queries.dim(1))"
                    let steel = try Self.attend(queries, w, preserveKVStrides: false)
                    let before = Qwen4ExpStridedKVInvocation.snapshot().calls
                    // The production call: strides left to the prefill default.
                    let strided = try #require(
                        Qwen4ExpNativeSparseGQA.attend(
                            queries: queries, keys: viewKeys, values: viewValues,
                            selectedBlocks: w.blocks, qOffset: w.offset))
                    eval(strided)
                    #expect(Qwen4ExpStridedKVInvocation.snapshot().calls == before + 1, "\(label)")
                    #expect(Support.bitPatterns(strided) == Support.bitPatterns(steel), "\(label)")
                }
                Support.withEnvironment([Qwen4ExpStridedQSA.prefillEnvFlag: "0"]) {
                    #expect(!Qwen4ExpStridedQSA.prefillEnabled())
                }
            }
        }

        /// GQA 8 prefill tiles stage K key-major with the dimension-major
        /// kernel's bits, contiguous and on a capacity view; decode-width
        /// windows keep the canonical kernel.
        @Test func keyMajorGQA8PrefillKeepsTheBits() throws {
            #expect(Qwen4ExpNativeSparseGQA.keyMajorPrefillEnabled)
            #expect(qwen4SparseGQASteelKeyMajorSource(gqa: 8) != qwen4SparseGQASteelSource(gqa: 8))
            for (width, keyTokens) in [(64, 2101), (300, 4103)] {
                let w = Self.window(
                    width: width, keyTokens: keyTokens, dtype: .bfloat16,
                    seed: UInt64(9380 + width))
                let spareKeys = concatenated(
                    [w.keys, MLXArray.zeros([1, 2, 8, 256], dtype: .bfloat16)], axis: 2)
                let spareValues = concatenated(
                    [w.values, MLXArray.zeros([1, 2, 8, 256], dtype: .bfloat16)], axis: 2)
                eval(spareKeys, spareValues)
                let viewKeys = spareKeys[0..., 0..., 0 ..< keyTokens, 0...]
                let viewValues = spareValues[0..., 0..., 0 ..< keyTokens, 0...]
                for strided in [false, true] {
                    let keys = strided ? viewKeys : w.keys
                    let values = strided ? viewValues : w.values
                    let keyMajor = try Self.attend(
                        w.queries16, w, keys: keys, values: values, preserveKVStrides: strided)
                    let canonical = try Support.withEnvironment([
                        Qwen4ExpNativeSparseGQA.keyMajorEnvFlag: "0"
                    ]) {
                        #expect(!Qwen4ExpNativeSparseGQA.keyMajorPrefillEnabled)
                        return try Self.attend(
                            w.queries16, w, keys: keys, values: values,
                            preserveKVStrides: strided)
                    }
                    #expect(
                        Support.bitPatterns(keyMajor) == Support.bitPatterns(canonical),
                        "S=\(width) strided=\(strided)")
                }
            }
        }

        /// GQA 8 prefill tiles with both simdgroups on the real rows
        /// (`Qwen4ExpQSASparseSplit`) keep the key-major Steel kernel's bits:
        /// K staged (the default) and read straight, contiguous and on a
        /// capacity view, bfloat16 and float16, a history shorter than the
        /// 512-block budget, ragged tails, random (unevenly spaced) selections
        /// and a longer key range.
        @Test func splitGQA8PrefillKeepsTheBits() throws {
            #expect(Qwen4ExpQSASparseSplit.isEnabled)
            #expect(Qwen4ExpQSASparseSplit.keyMode == 0)
            let cases: [(Int, Int, DType, Bool)] = [
                (64, 2101, .bfloat16, false), (300, 4103, .bfloat16, true),
                (40, 1200, .bfloat16, false), (64, 2101, .float16, true),
                (96, 17000, .bfloat16, true),
            ]
            for (width, keyTokens, dtype, randomSelection) in cases {
                var w = Self.window(
                    width: width, keyTokens: keyTokens, dtype: dtype,
                    seed: UInt64(9480 + width + keyTokens))
                if randomSelection {
                    // 512 distinct blocks drawn from each query's complete
                    // blocks, ascending.
                    var rng = UInt64(0x51_9A_7E + keyTokens)
                    let selected = (0 ..< width).flatMap { column -> [Int32] in
                        let complete = (w.offset + column + 1) / 4
                        var picked = Set<Int32>()
                        while picked.count < Swift.min(512, complete) {
                            rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                            picked.insert(Int32((rng >> 33) % UInt64(complete)))
                        }
                        let sorted = picked.sorted()
                        return sorted
                            + [Int32](repeating: sorted.last ?? 0, count: 512 - sorted.count)
                    }
                    let blocks = MLXArray(selected, [1, width, 512])
                    eval(blocks)
                    w = Window(
                        queries16: w.queries16, queries24: w.queries24, keys: w.keys,
                        values: w.values, blocks: blocks, offset: w.offset)
                }
                let spareKeys = concatenated(
                    [w.keys, MLXArray.zeros([1, 2, 24, 256], dtype: dtype)], axis: 2)
                let spareValues = concatenated(
                    [w.values, MLXArray.zeros([1, 2, 24, 256], dtype: dtype)], axis: 2)
                eval(spareKeys, spareValues)
                let viewKeys = spareKeys[0..., 0..., 0 ..< keyTokens, 0...]
                let viewValues = spareValues[0..., 0..., 0 ..< keyTokens, 0...]
                for strided in [false, true] {
                    let label = "S=\(width) keys=\(keyTokens) \(dtype) strided=\(strided)"
                    let keys = strided ? viewKeys : w.keys
                    let values = strided ? viewValues : w.values
                    let steel = try Support.withEnvironment([
                        Qwen4ExpQSASparseSplit.envFlag: "0"
                    ]) {
                        #expect(!Qwen4ExpQSASparseSplit.isEnabled)
                        return try Self.attend(
                            w.queries16, w, keys: keys, values: values, preserveKVStrides: strided)
                    }
                    for mode in ["direct", nil] as [String?] {
                        let before = Qwen4ExpQSASparseSplitInvocation.snapshot()
                        let environment: [String: String?] =
                            mode.map { [Qwen4ExpQSASparseSplit.keyModeEnvFlag: .some($0)] } ?? [:]
                        let split = try Support.withEnvironment(environment) {
                            try Self.attend(
                                w.queries16, w, keys: keys, values: values,
                                preserveKVStrides: strided)
                        }
                        let after = Qwen4ExpQSASparseSplitInvocation.snapshot()
                        let direct = mode == "direct"
                        let tag = "\(label) \(mode ?? "default")"
                        #expect(after.direct - before.direct == (direct ? 1 : 0), "\(tag)")
                        #expect(after.staged - before.staged == (direct ? 0 : 1), "\(tag)")
                        #expect(Support.bitPatterns(split) == Support.bitPatterns(steel), "\(tag)")
                    }
                }
            }
        }

        /// Tensor-unit prefill kernel (GPUs with Neural Accelerators): on by
        /// default for prefill tiles (> 16 rows), killable with
        /// DARKBLOOM_QWEN4_QSA_NAX=0; within bfloat16 rounding of the Steel
        /// kernel and of the float32 reference, on a capacity view, at GQA 8
        /// and 12. Decode and MTP verify widths (<= 16 rows) return nil.
        @Test(
            .enabled(
                if: Qwen4ExpQSANax.available,
                "needs Neural Accelerators"))
        func naxPrefillKernelIsWithinRoundingOfSteel() throws {
            #expect(Qwen4ExpQSANax.isEnabled(environment: [:]))
            #expect(!Qwen4ExpQSANax.isEnabled(environment: [Qwen4ExpQSANax.envFlag: "0"]))
            guard Qwen4ExpQSANax.available else { return }
            let decodeWindow = Self.window(
                width: 4, keyTokens: 2101, dtype: .bfloat16, seed: 9269)
            #expect(
                Qwen4ExpQSANax.attend(
                    queries: decodeWindow.queries16, keys: decodeWindow.keys,
                    values: decodeWindow.values, selectedBlocks: decodeWindow.blocks,
                    qOffset: decodeWindow.offset, scale: 1.0 / 16, compressRatio: 4) == nil,
                "decode and MTP verify widths must stay on bit-exact kernels")
            for (width, keyTokens) in [(64, 2101), (300, 4103)] {
                let w = Self.window(
                    width: width, keyTokens: keyTokens, dtype: .bfloat16,
                    seed: UInt64(9270 + width))
                let spareKeys = concatenated(
                    [w.keys, MLXArray.zeros([1, 2, 24, 256], dtype: .bfloat16)], axis: 2)
                let spareValues = concatenated(
                    [w.values, MLXArray.zeros([1, 2, 24, 256], dtype: .bfloat16)], axis: 2)
                eval(spareKeys, spareValues)
                for queries in [w.queries16, w.queries24] {
                    let label = "S=\(width) H=\(queries.dim(1))"
                    let steel = try Self.attend(queries, w, preserveKVStrides: false)
                    let before = Qwen4ExpQSANaxInvocation.snapshot()
                    let nax = try #require(
                        Qwen4ExpQSANax.attend(
                            queries: queries,
                            keys: spareKeys[0..., 0..., 0 ..< keyTokens, 0...],
                            values: spareValues[0..., 0..., 0 ..< keyTokens, 0...],
                            selectedBlocks: w.blocks, qOffset: w.offset, scale: 1.0 / 16,
                            compressRatio: 4))
                    eval(nax)
                    #expect(Qwen4ExpQSANaxInvocation.snapshot() == before + 1, "\(label)")
                    #expect(nax.shape == steel.shape, "\(label)")
                    #expect(
                        Support.isClose(nax, steel, atol: 1e-2, rtol: 1e-2),
                        "\(label) \(Support.maxAbsDifference(nax, steel))")
                }
                let expected = Self.reference(w)
                let nax16 = try #require(
                    Qwen4ExpQSANax.attend(
                        queries: w.queries16, keys: w.keys, values: w.values,
                        selectedBlocks: w.blocks, qOffset: w.offset, scale: 1.0 / 16,
                        compressRatio: 4))
                #expect(Support.isClose(nax16, expected, atol: 2e-2, rtol: 2e-2))
            }
        }

        /// With Steel switched off the scalar c8s kernel runs. Its GQA 8
        /// instance equals the GQA 12 instance on the shared rows.
        @Test func scalarGQA8MatchesTheGQA12KernelRows() throws {
            try Support.withEnvironment([Qwen4ExpNativeSparseGQA.steelEnvFlag: "0"]) {
                #expect(!Qwen4ExpNativeSparseGQA.steelEnabled())
                for width in [1, 5] {
                    let w = Self.window(
                        width: width, keyTokens: 2061, dtype: .bfloat16,
                        seed: UInt64(9300 + width))
                    let gqa8 = try Self.attend(w.queries16, w)
                    let gqa12 = try Self.attend(w.queries24, w)
                    #expect(
                        Support.bitPatterns(gqa8) == Support.bitPatterns(Self.sharedRows(gqa12)),
                        "scalar S=\(width)")
                    let expected = Self.reference(w)
                    #expect(
                        Support.isClose(gqa8, expected, atol: 2e-2, rtol: 2e-2),
                        "scalar S=\(width) reference \(Support.maxAbsDifference(gqa8, expected))")
                }
            }
        }
    }
}
