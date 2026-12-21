// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// `DARKBLOOM_QWEN4_QSA_ROW_LISTS`: per-row bitmap scatter, per-4-row block
// list builder and the fused list-union prefill attention kernel. CPU
// references mirror the Metal algorithms; the GPU kernel reference compares
// bf16 output against an fp32 per-row attention reference over the exact
// selected blocks plus causal tail. OFF/guard paths return nil with no launch.

import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpQSARowListsTests: XCTestCase {
    override func setUp() {
        super.setUp()
        Qwen4ExpQSARowListsInvocation.resetForTesting()
    }

    override func tearDown() {
        Qwen4ExpQSARowListsInvocation.resetForTesting()
        super.tearDown()
    }

    func testGateParsesOnWordsOnlyAndScope() {
        let key = Qwen4ExpQSARowLists.envFlag
        XCTAssertEqual(key, "DARKBLOOM_QWEN4_QSA_ROW_LISTS")
        XCTAssertFalse(Qwen4ExpQSARowLists.isEnabled(environment: [:]), "unset is off")
        for raw in ["1", "true", "TRUE", " yes ", "On"] {
            XCTAssertTrue(
                Qwen4ExpQSARowLists.isEnabled(environment: [key: raw]), raw)
        }
        for raw in ["", "0", "false", "no", "off", "auto", "2", "onx"] {
            XCTAssertFalse(
                Qwen4ExpQSARowLists.isEnabled(environment: [key: raw]), raw)
        }
        XCTAssertFalse(
            Qwen4ExpQSARowLists.applies(modelType: "qwen4_moe", environment: [:]))
        for modelType in ["qwen4_moe", "qwen4_moe_text"] {
            XCTAssertTrue(
                Qwen4ExpQSARowLists.applies(
                    modelType: modelType, environment: [key: "1"], tensorUnits: true))
            XCTAssertFalse(
                Qwen4ExpQSARowLists.applies(
                    modelType: modelType, environment: [key: "1"], tensorUnits: false))
            XCTAssertFalse(
                Qwen4ExpQSARowLists.applies(
                    modelType: modelType, environment: [key: "0"], tensorUnits: true))
        }
        for modelType in ["qwen4_exp", "qwen4_exp_text", "qwen3_5_moe", ""] {
            XCTAssertFalse(
                Qwen4ExpQSARowLists.applies(
                    modelType: modelType, environment: [key: "1"], tensorUnits: true))
        }
        XCTAssertFalse(
            Qwen4ExpQSARowLists.applies(
                modelType: nil, environment: [key: "1"], tensorUnits: true))
        XCTAssertEqual(Qwen4ExpQSARowLists.listRows, 4)
        XCTAssertEqual(Qwen4ExpQSARowLists.rowBits, 8)
        XCTAssertEqual(Qwen4ExpQSARowLists.blockTokens, 4)
        XCTAssertEqual(Qwen4ExpQSARowLists.topK, 512)
        XCTAssertEqual(Qwen4ExpQSARowLists.listStride, 2053)
        XCTAssertEqual(Qwen4ExpQSARowLists.minimumQueries, 512)
        XCTAssertEqual(Qwen4ExpQSARowLists.headDim, 256)
        XCTAssertEqual(Qwen4ExpQSARowLists.kvHeads, 2)
        XCTAssertEqual(Qwen4ExpQSARowLists.gqa, 8)
        XCTAssertEqual(Qwen4ExpQSARowLists.groupThreads, 256)
        XCTAssertEqual(Qwen4ExpQSARowLists.maxMaskWords, 4096)
        XCTAssertLessThanOrEqual(4 * (Qwen4ExpQSARowLists.topK + 1), Qwen4ExpQSARowLists.listStride)
    }

    private func cpuLists(
        selected: [[Int32]], rows: Int, qOffset: Int, maskWords: Int
    ) -> (lists: [UInt32], counts: [UInt32]) {
        let stride = Qwen4ExpQSARowLists.listStride
        var masks = [[UInt32]](
            repeating: [UInt32](repeating: 0, count: maskWords), count: rows)
        for row in 0..<rows {
            let visible = qOffset + row + 1
            let complete = visible / 4
            let tail = visible % 4
            for id in selected[row] where id >= 0 {
                let block = Int(id)
                if block < complete && block < maskWords * 32 {
                    masks[row][block >> 5] |= 1 << (UInt32(block) & 31)
                }
            }
            if tail > 0 && complete < maskWords * 32 {
                masks[row][complete >> 5] |= 1 << (UInt32(complete) & 31)
            }
        }
        let listCount = (rows + 3) / 4
        var lists = [UInt32](repeating: 0, count: listCount * stride)
        var counts = [UInt32](repeating: 0, count: listCount)
        for list in 0..<listCount {
            let firstRow = list * 4
            let active = min(4, rows - firstRow)
            let historyBlocks = (qOffset + firstRow + active + 3) / 4
            let words = min((historyBlocks + 31) / 32, maskWords)
            var entries = [UInt32]()
            for w in 0..<words {
                let remaining = w * 32 < historyBlocks ? historyBlocks - w * 32 : 0
                let historyBits: UInt32 =
                    remaining >= 32
                    ? 0xffff_ffff
                    : (remaining == 0 ? 0 : ((UInt32(1) << UInt32(remaining)) - 1))
                var rowBits = [UInt32](repeating: 0, count: 4)
                var any: UInt32 = 0
                for r in 0..<4 where r < active {
                    rowBits[r] = masks[firstRow + r][w]
                    any |= rowBits[r]
                }
                any &= historyBits
                for bit in 0..<32 {
                    let mask: UInt32 = UInt32(1) << UInt32(bit)
                    if (any & mask) != 0 {
                        var entry = UInt32(w * 32 + bit) << 8
                        for r in 0..<4 where (rowBits[r] & mask) != 0 {
                            entry |= UInt32(1) << UInt32(r)
                        }
                        entries.append(entry)
                    }
                }
            }
            counts[list] = min(UInt32(entries.count), UInt32(stride))
            for (i, entry) in entries.prefix(stride).enumerated() {
                lists[list * stride + i] = entry
            }
        }
        return (lists, counts)
    }

    private func selectedRows(rows: Int, qOffset: Int) -> [[Int32]] {
        var result = [[Int32]]()
        for row in 0..<rows {
            let complete = max(1, (qOffset + row + 1) / 4)
            let span = min(complete, 512)
            let start = min(row % max(1, complete - span + 1), complete - span)
            var ids = (0..<512).map { Int32((start + ($0 % complete)) % complete) }
            ids.sort()
            result.append(ids)
        }
        return result
    }

    func testBitmapAndListBuilderMatchesCPUReference() throws {
        try XCTSkipIf(Device.defaultDevice().deviceType != .gpu)
        let cases: [(rows: Int, qOffset: Int, maxBlocks: Int)] = [
            (5, 2051, 1024),
            (1, 2048, 1024),
            (3, 2049, 1024),
            (4, 2060, 1024),
            (5, 0, 1024),
        ]
        for (rows, qOffset, maxBlocks) in cases {
            let maskWords = (maxBlocks + 1 + 31) / 32
            let selected = selectedRows(rows: rows, qOffset: qOffset)
            let flat = selected.flatMap { $0 }
            let selectedArray = MLXArray(flat).reshaped([rows, Qwen4ExpQSARowLists.topK])
            let built = try XCTUnwrap(
                Qwen4ExpQSARowLists.buildLists(
                    selected: selectedArray, rows: rows, qOffset: qOffset, maxBlocks: maxBlocks,
                    maskWords: maskWords), "rows=\(rows) qOffset=\(qOffset)")
            eval(built.lists)
            eval(built.counts)
            let gotLists = built.lists.asArray(UInt32.self)
            let gotCounts = built.counts.asArray(UInt32.self)
            let want = cpuLists(selected: selected, rows: rows, qOffset: qOffset, maskWords: maskWords)
            XCTAssertEqual(gotCounts, want.counts, "rows=\(rows) qOffset=\(qOffset) counts")
            let listCount = (rows + 3) / 4
            XCTAssertEqual(gotLists.count, listCount * Qwen4ExpQSARowLists.listStride)
            for list in 0..<listCount {
                let count = Int(want.counts[list])
                let base = list * Qwen4ExpQSARowLists.listStride
                XCTAssertEqual(
                    Array(gotLists[base ..< base + count]),
                    Array(want.lists[base ..< base + count]),
                    "rows=\(rows) qOffset=\(qOffset) list=\(list)")
                var previousBlock: UInt32 = 0
                for i in 0..<count {
                    let entry = gotLists[base + i]
                    let block = entry >> 8
                    if i > 0 {
                        XCTAssertGreaterThan(block, previousBlock, "ascending blocks")
                    }
                    previousBlock = block
                }
            }
        }
        XCTAssertNil(
            Qwen4ExpQSARowLists.buildLists(
                selected: MLXArray([Int32](repeating: 0, count: 512)),
                rows: 1, qOffset: 2048, maxBlocks: 1024, maskWords: 4097))
        XCTAssertNil(
            Qwen4ExpQSARowLists.buildLists(
                selected: MLXArray([Float](repeating: 0, count: 512)),
                rows: 1, qOffset: 2048, maxBlocks: 1024, maskWords: 33))
    }

    private func referenceRow(
        queries: MLXArray, keys: MLXArray, values: MLXArray, selectedRow: [Int32],
        row: Int, qOffset: Int
    ) -> [Float] {
        let qL = queries.dim(2)
        let kL = keys.dim(2)
        let headDim = queries.dim(3)
        let heads = queries.dim(1)
        let visible = qOffset + row + 1
        let complete = visible / 4
        let tail = visible % 4
        var tokens = [Int32]()
        for block in selectedRow where block >= 0 && Int(block) < complete {
            let base = Int(block) * 4
            for t in 0..<4 where base + t < kL { tokens.append(Int32(base + t)) }
        }
        if tail > 0 {
            let base = complete * 4
            for t in 0..<tail where base + t < kL { tokens.append(Int32(base + t)) }
        }
        if tokens.isEmpty { return [Float](repeating: 0, count: heads * headDim) }
        let tokenIndex = MLXArray(tokens)
        let keysKV = keys.reshaped([Qwen4ExpQSARowLists.kvHeads, kL, headDim])
        let valuesKV = values.reshaped([Qwen4ExpQSARowLists.kvHeads, kL, headDim])
        let qAll = queries.reshaped([heads, qL, headDim])
        let qRow = qAll[0..., row ..< row + 1, 0...].reshaped([heads, headDim])
        var out = [Float](repeating: 0, count: heads * headDim)
        for kvh in 0..<Qwen4ExpQSARowLists.kvHeads {
            let kG = keysKV[kvh][tokenIndex]
            let vG = valuesKV[kvh][tokenIndex]
            let scores =
                matmul(
                    qRow.asType(.float32),
                    kG.asType(.float32).swappedAxes(-1, -2))
                / Float(headDim).squareRoot()
            let probs = softmax(scores, axis: -1)
            let value = matmul(probs, vG.asType(.float32))
            eval(value)
            let flat = value.asArray(Float.self)
            let group = heads / Qwen4ExpQSARowLists.kvHeads
            for g in 0..<group {
                let head = kvh * group + g
                for d in 0..<headDim {
                    out[head * headDim + d] = flat[g * headDim + d]
                }
            }
        }
        return out
    }

    func testFusedKernelMatchesReferenceAndIsDeterministic() throws {
        try XCTSkipUnless(
            Device.defaultDevice().deviceType == .gpu && Qwen4ExpQSARowLists.tensorUnitsAvailable,
            "requires Apple10/11 tensor units")
        let qL = 512
        XCTAssertEqual(qL % Qwen4ExpQSARowLists.listRows, 0)
        let qOffset = 2048
        let kL = 2600
        let headDim = Qwen4ExpQSARowLists.headDim
        let heads = Qwen4ExpQSARowLists.kvHeads * Qwen4ExpQSARowLists.gqa
        let queries = (MLXRandom.normal([1, heads, qL, headDim], key: MLXRandom.key(0x515A_0001)) * 0.5)
            .asType(.bfloat16)
        let keys = (MLXRandom.normal([1, 2, kL, headDim], key: MLXRandom.key(0x515A_0002)) * 0.5)
            .asType(.bfloat16)
        let values = (MLXRandom.normal([1, 2, kL, headDim], key: MLXRandom.key(0x515A_0003)) * 0.5)
            .asType(.bfloat16)
        var selected = [Int32]()
        selected.reserveCapacity(qL * Qwen4ExpQSARowLists.topK)
        for row in 0..<qL {
            let complete = (qOffset + row + 1) / 4
            let start = complete - Qwen4ExpQSARowLists.topK
            for i in 0..<Qwen4ExpQSARowLists.topK {
                selected.append(Int32(start + i))
            }
        }
        let selectedArray = MLXArray(selected).reshaped([1, qL, Qwen4ExpQSARowLists.topK])
        eval(queries)
        eval(keys)
        eval(values)
        eval(selectedArray)
        let scale = 1 / Float(headDim).squareRoot()
        let run: () throws -> MLXArray = {
            let output = Qwen4ExpQSARowLists.$enabledOverride.withValue(true) {
                Qwen4ExpQSARowLists.$availableOverride.withValue(true) {
                    Qwen4ExpQSARowLists.attend(
                        queries: queries, keys: keys, values: values,
                        selectedBlocks: selectedArray, qOffset: qOffset, scale: scale,
                        compressRatio: 4)
                }
            }
            return try XCTUnwrap(output)
        }
        let output = try run()
        eval(output)
        XCTAssertEqual(output.shape, [1, qL, heads, headDim])
        XCTAssertEqual(output.dtype, .bfloat16)
        XCTAssertEqual(Qwen4ExpQSARowListsInvocation.snapshot(), 1)
        let output2 = try run()
        eval(output2)
        XCTAssertEqual(Qwen4ExpQSARowListsInvocation.snapshot(), 2)
        let a = output.asType(.float32).asArray(Float.self)
        let b = output2.asType(.float32).asArray(Float.self)
        XCTAssertEqual(a.count, b.count)
        var differing = 0
        for i in 0..<a.count where a[i].bitPattern != b[i].bitPattern { differing += 1 }
        XCTAssertEqual(differing, 0, "deterministic repeated run")
        XCTAssertFalse(a.contains { $0.isNaN || $0.isInfinite }, "no NaN/Inf")

        let checkedRows = [0, 1, 3, 4, 17, 255, 510, 511]
        var maxAbs: Float = 0
        var sumAbs: Float = 0
        var compared = 0
        for row in checkedRows {
            let rowSelected = Array(selected[(row * Qwen4ExpQSARowLists.topK)..<((row + 1) * Qwen4ExpQSARowLists.topK)])
            let want = referenceRow(
                queries: queries, keys: keys, values: values, selectedRow: rowSelected,
                row: row, qOffset: qOffset)
            for head in 0..<heads {
                for d in 0..<headDim {
                    let got = a[(row * heads + head) * headDim + d]
                    let diff = abs(got - want[head * headDim + d])
                    maxAbs = max(maxAbs, diff)
                    sumAbs += diff
                    compared += 1
                }
            }
        }
        XCTAssertGreaterThan(compared, 0)
        XCTAssertLessThan(maxAbs, 0.0625, "max abs \(maxAbs) vs fp32 reference")
        XCTAssertLessThan(sumAbs / Float(compared), 0.004, "mean abs vs fp32 reference")

        let selectedUInt = selectedArray.asType(.uint32)
        let outputUInt = try XCTUnwrap(
            Qwen4ExpQSARowLists.$enabledOverride.withValue(true) {
                Qwen4ExpQSARowLists.$availableOverride.withValue(true) {
                    Qwen4ExpQSARowLists.attend(
                        queries: queries, keys: keys, values: values,
                        selectedBlocks: selectedUInt, qOffset: qOffset, scale: scale,
                        compressRatio: 4)
                }
            })
        eval(outputUInt)
        let c = outputUInt.asType(.float32).asArray(Float.self)
        var uintDiffering = 0
        for i in 0..<a.count where a[i].bitPattern != c[i].bitPattern { uintDiffering += 1 }
        XCTAssertEqual(uintDiffering, 0, "uint32 selected view keeps the bits")
    }

    /// MLX's launch grid counts threads. Each row and each list owns one full
    /// 256-thread group, so every row and list is built, including counts that
    /// aren't multiples of 256.
    func testBuildersCoverEveryRowAndList() throws {
        try XCTSkipIf(Device.defaultDevice().deviceType != .gpu)
        let cases: [(rows: Int, qOffset: Int)] = [
            (1, 2048), (255, 2049), (256, 0), (257, 2051), (600, 2048), (600, 7),
        ]
        let maxBlocks = 1024
        let maskWords = (maxBlocks + 1 + 31) / 32
        for (rows, qOffset) in cases {
            let label = "rows=\(rows) qOffset=\(qOffset)"
            let selected = selectedRows(rows: rows, qOffset: qOffset)
            let selectedArray = MLXArray(selected.flatMap { $0 })
                .reshaped([rows, Qwen4ExpQSARowLists.topK])
            let built = try XCTUnwrap(
                Qwen4ExpQSARowLists.buildLists(
                    selected: selectedArray, rows: rows, qOffset: qOffset, maxBlocks: maxBlocks,
                    maskWords: maskWords), label)
            eval(built.lists, built.counts)
            let want = cpuLists(
                selected: selected, rows: rows, qOffset: qOffset, maskWords: maskWords)
            let gotCounts = built.counts.asArray(UInt32.self)
            let gotLists = built.lists.asArray(UInt32.self)
            XCTAssertEqual(gotCounts.count, (rows + 3) / 4, label)
            XCTAssertEqual(gotCounts, want.counts, "\(label) counts")
            var wrongLists = 0
            for list in 0 ..< gotCounts.count {
                let base = list * Qwen4ExpQSARowLists.listStride
                let count = Int(want.counts[list])
                if gotLists[base ..< base + count] != want.lists[base ..< base + count] {
                    wrongLists += 1
                }
            }
            XCTAssertEqual(wrongLists, 0, "\(label): lists that differ from the CPU reference")
        }
    }

    /// The fused kernel builds every list at 255, 256, 257 and 600 lists. Each
    /// list is computed on its own, so a shorter prompt gives the same bits for
    /// its rows as the 600-list run, and every list matches the reference.
    func testFusedKernelCoversEveryList() throws {
        try XCTSkipUnless(
            Device.defaultDevice().deviceType == .gpu && Qwen4ExpQSARowLists.tensorUnitsAvailable,
            "requires Apple10/11 tensor units")
        let qOffset = 2048
        let longest = 2400
        let kL = qOffset + longest
        let headDim = Qwen4ExpQSARowLists.headDim
        let heads = Qwen4ExpQSARowLists.kvHeads * Qwen4ExpQSARowLists.gqa
        let topK = Qwen4ExpQSARowLists.topK
        let queries =
            (MLXRandom.normal([1, heads, longest, headDim], key: MLXRandom.key(0x515A_0101)) * 0.5)
            .asType(.bfloat16)
        let keys = (MLXRandom.normal([1, 2, kL, headDim], key: MLXRandom.key(0x515A_0102)) * 0.5)
            .asType(.bfloat16)
        let values = (MLXRandom.normal([1, 2, kL, headDim], key: MLXRandom.key(0x515A_0103)) * 0.5)
            .asType(.bfloat16)
        var selected = [Int32]()
        selected.reserveCapacity(longest * topK)
        for row in 0 ..< longest {
            let complete = (qOffset + row + 1) / 4
            // Every other history block once the history allows it, so rows differ.
            let step = complete >= 2 * topK ? 2 : 1
            for i in 0 ..< topK { selected.append(Int32(complete - 1 - step * (topK - 1 - i))) }
        }
        let selectedArray = MLXArray(selected).reshaped([1, longest, topK])
        eval(queries, keys, values, selectedArray)
        let scale = 1 / Float(headDim).squareRoot()
        func run(_ qL: Int) throws -> [Float] {
            let output = try XCTUnwrap(
                Qwen4ExpQSARowLists.$enabledOverride.withValue(true) {
                    Qwen4ExpQSARowLists.$availableOverride.withValue(true) {
                        Qwen4ExpQSARowLists.attend(
                            queries: queries[0..., 0..., 0 ..< qL, 0...], keys: keys,
                            values: values, selectedBlocks: selectedArray[0..., 0 ..< qL, 0...],
                            qOffset: qOffset, scale: scale, compressRatio: 4)
                    }
                }, "qL=\(qL)")
            eval(output)
            XCTAssertEqual(output.shape, [1, qL, heads, headDim])
            return output.asType(.float32).asArray(Float.self)
        }
        let full = try run(longest)
        XCTAssertEqual(try run(longest).map(\.bitPattern), full.map(\.bitPattern), "repeat run")
        XCTAssertFalse(full.contains { !$0.isFinite }, "no NaN/Inf")
        let rowWidth = heads * headDim
        for qL in [1020, 1024, 1028] {
            let part = try run(qL)
            var differing = 0
            for i in 0 ..< qL * rowWidth where part[i].bitPattern != full[i].bitPattern {
                differing += 1
            }
            XCTAssertEqual(differing, 0, "qL=\(qL) (\(qL / 4) lists) vs the 600-list run")
        }
        let lists = longest / 4
        let rows = (0 ..< lists).map { $0 * 4 + $0 % 4 } + [longest - 4, longest - 3, longest - 2]
        var maxAbs: Float = 0
        var sumAbs: Float = 0
        for row in rows {
            let want = referenceRow(
                queries: queries, keys: keys, values: values,
                selectedRow: Array(selected[(row * topK) ..< ((row + 1) * topK)]),
                row: row, qOffset: qOffset)
            for i in 0 ..< rowWidth {
                let diff = abs(full[row * rowWidth + i] - want[i])
                maxAbs = max(maxAbs, diff)
                sumAbs += diff
            }
        }
        XCTAssertLessThan(
            maxAbs, 0.0625, "max abs \(maxAbs) vs fp32 reference over \(rows.count) rows")
        XCTAssertLessThan(
            sumAbs / Float(rows.count * rowWidth), 0.004, "mean abs vs fp32 reference")
    }

    func testGuardsAndOffPathDoNotLaunch() throws {
        let qL = 512
        let headDim = Qwen4ExpQSARowLists.headDim
        let queries = MLXArray.zeros([1, 16, qL, headDim], dtype: .bfloat16)
        let keys = MLXArray.zeros([1, 2, 2600, headDim], dtype: .bfloat16)
        let values = MLXArray.zeros([1, 2, 2600, headDim], dtype: .bfloat16)
        let selected = MLXArray.zeros([1, qL, Qwen4ExpQSARowLists.topK], dtype: .int32)
        let scale = 1 / Float(headDim).squareRoot()
        let before = Qwen4ExpQSARowListsInvocation.snapshot()
        let off = Qwen4ExpQSARowLists.$enabledOverride.withValue(false) {
            Qwen4ExpQSARowLists.$availableOverride.withValue(true) {
                Qwen4ExpQSARowLists.attend(
                    queries: queries, keys: keys, values: values, selectedBlocks: selected,
                    qOffset: 2048, scale: scale, compressRatio: 4)
            }
        }
        XCTAssertNil(off, "off returns nil")
        XCTAssertEqual(Qwen4ExpQSARowListsInvocation.snapshot(), before, "off launches nothing")
        let unavailable = Qwen4ExpQSARowLists.$enabledOverride.withValue(true) {
            Qwen4ExpQSARowLists.$availableOverride.withValue(false) {
                Qwen4ExpQSARowLists.attend(
                    queries: queries, keys: keys, values: values, selectedBlocks: selected,
                    qOffset: 2048, scale: scale, compressRatio: 4)
            }
        }
        XCTAssertNil(unavailable, "non-Apple10/11 returns nil")
        let small = Qwen4ExpQSARowLists.$enabledOverride.withValue(true) {
            Qwen4ExpQSARowLists.$availableOverride.withValue(true) {
                Qwen4ExpQSARowLists.attend(
                    queries: MLXArray.zeros([1, 16, 511, headDim], dtype: .bfloat16),
                    keys: keys, values: values,
                    selectedBlocks: MLXArray.zeros([1, 511, Qwen4ExpQSARowLists.topK], dtype: .int32),
                    qOffset: 2048, scale: scale, compressRatio: 4)
            }
        }
        XCTAssertNil(small, "qL 511 falls back")
        let fp16 = Qwen4ExpQSARowLists.$enabledOverride.withValue(true) {
            Qwen4ExpQSARowLists.$availableOverride.withValue(true) {
                Qwen4ExpQSARowLists.attend(
                    queries: queries.asType(.float16), keys: keys.asType(.float16),
                    values: values.asType(.float16), selectedBlocks: selected,
                    qOffset: 2048, scale: scale, compressRatio: 4)
            }
        }
        XCTAssertNil(fp16, "fp16 KV falls back")
        let ratio = Qwen4ExpQSARowLists.$enabledOverride.withValue(true) {
            Qwen4ExpQSARowLists.$availableOverride.withValue(true) {
                Qwen4ExpQSARowLists.attend(
                    queries: queries, keys: keys, values: values, selectedBlocks: selected,
                    qOffset: 2048, scale: scale, compressRatio: 8)
            }
        }
        XCTAssertNil(ratio, "ratio 8 falls back")
        // MLX strides are stable only after evaluation. Use a packed backing with one pad lane.
        let backing = MLXArray.zeros([1, 2, 2600, 257], dtype: .bfloat16).contiguous()
        let stridedKeys = backing[0..., 0..., 0..., 0..<256]
        eval(stridedKeys)
        XCTAssertEqual(stridedKeys.asData(access: .noCopy).strides[2], 257)
        let strided = Qwen4ExpQSARowLists.$enabledOverride.withValue(true) {
            Qwen4ExpQSARowLists.$availableOverride.withValue(true) {
                Qwen4ExpQSARowLists.attend(
                    queries: queries, keys: stridedKeys, values: stridedKeys,
                    selectedBlocks: selected, qOffset: 2048, scale: scale, compressRatio: 4)
            }
        }
        XCTAssertNil(strided, "unaligned KV stride falls back")
        let badSelection = Qwen4ExpQSARowLists.$enabledOverride.withValue(true) {
            Qwen4ExpQSARowLists.$availableOverride.withValue(true) {
                Qwen4ExpQSARowLists.attend(
                    queries: queries, keys: keys, values: values,
                    selectedBlocks: MLXArray.zeros([1, qL, 256], dtype: .int32),
                    qOffset: 2048, scale: scale, compressRatio: 4)
            }
        }
        XCTAssertNil(badSelection, "wrong selected width falls back")
        XCTAssertEqual(Qwen4ExpQSARowListsInvocation.snapshot(), before, "guard paths launch nothing")
    }

    func testGuardRequiresWholeFourRowLists() throws {
        let headDim = Qwen4ExpQSARowLists.headDim
        let keys = MLXArray.zeros([1, 2, 2600, headDim], dtype: .bfloat16)
        let values = MLXArray.zeros([1, 2, 2600, headDim], dtype: .bfloat16)
        let scale = 1 / Float(headDim).squareRoot()
        let before = Qwen4ExpQSARowListsInvocation.snapshot()
        for qL in [511, 513, 514, 515] {
            let queries = MLXArray.zeros([1, 16, qL, headDim], dtype: .bfloat16)
            let selected = MLXArray.zeros(
                [1, qL, Qwen4ExpQSARowLists.topK], dtype: .int32)
            let out = Qwen4ExpQSARowLists.$enabledOverride.withValue(true) {
                Qwen4ExpQSARowLists.$availableOverride.withValue(true) {
                    Qwen4ExpQSARowLists.attend(
                        queries: queries, keys: keys, values: values,
                        selectedBlocks: selected, qOffset: 2048, scale: scale,
                        compressRatio: 4)
                }
            }
            XCTAssertNil(out, "qL \(qL) requires whole 4-row lists")
        }
        for qL in [511, 513, 514, 515] {
            let grouped = MLXArray.zeros([2, qL, 8, headDim], dtype: .bfloat16)
            let lists = MLXArray.zeros(
                [1, Qwen4ExpQSARowLists.listStride], dtype: .uint32)
            let counts = MLXArray.zeros([1], dtype: .uint32)
            let out = Qwen4ExpQSARowListAttend.attend(
                queries: grouped, keys: keys, values: values, lists: lists,
                counts: counts, qOffset: 2048, kL: 2600, qL: qL, scale: scale,
                stride: Qwen4ExpQSARowLists.listStride)
            XCTAssertNil(out, "direct fused qL \(qL) rejects partial final list")
        }
        XCTAssertEqual(
            Qwen4ExpQSARowListsInvocation.snapshot(), before,
            "partial-list guards launch nothing")
    }
}
