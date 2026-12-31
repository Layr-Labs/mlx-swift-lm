// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// A second candidate checked as the last row of a verify window (`Inkling2SiblingVerify`) must get
/// the bits it would get as the plain last row of a shorter window: the window without the rows it
/// replaces. Its own key lies one or two slots behind its logical position, so on the next page for
/// some starts. Every start over more than one partition of 128 keys, the kernel that serves
/// (`attendFusedPrep`) and its three bodies.
@Suite(.serialized)
struct Inkling2SiblingPageTests {
    typealias Attention = Inkling2PagedAttention
    typealias Fixture = Inkling2PagedAttentionTests

    struct Layer: Sendable, CustomTestStringConvertible {
        let name: String
        let window: Int?
        let starts: Range<Int>
        let ringPages: Int?
        var testDescription: String { name }
    }

    static let layers: [Layer] = [
        .init(name: "full", window: nil, starts: 1100 ..< 1236, ringPages: nil),
        .init(name: "full, short", window: nil, starts: 256 ..< 392, ringPages: nil),
        .init(
            name: "sliding, before its window is full", window: 1024, starts: 256 ..< 392,
            ringPages: nil),
        .init(name: "sliding, ring", window: 1024, starts: 1100 ..< 1236, ringPages: 65),
    ]

    /// Rows of the window, the flag, and the rows a plain window would have for the same candidate.
    static let forks: [(rows: Int, flag: Int32, plain: [Int32])] = [
        (3, 1, [0, 2]), (4, 1, [0, 3]), (4, 2, [0, 1, 3]),
    ]

    static func bits(_ a: MLXArray) -> [UInt16] { a.view(dtype: .uint16).asArray(UInt16.self) }

    @Test(arguments: layers)
    func theSecondCandidateHasTheBitsOfItsPlainRow(_ layer: Layer) throws {
        let (queryHeads, kvHeads, headDim, rel) = (24, 8, 128, 16)
        let (kv, q) = (kvHeads * headDim, queryHeads * headDim)
        let isFull = layer.window == nil
        let (ro, so) = (q, q + queryHeads * rel)
        let ko = so + queryHeads + q
        let (vo, kdo, vdo) = (ko + kv, ko + 2 * kv, ko + 2 * kv + kvHeads * 4)
        let ntot = isFull ? vdo + kvHeads * 4 : kdo
        func normal(_ shape: [Int], _ seed: Int, _ scale: Float, _ dtype: DType) -> MLXArray {
            (MLXRandom.normal(shape, key: MLXRandom.key(UInt64(seed))) * scale).asType(dtype)
        }
        let proj = Fixture.makeProj(seed: 671, dtype: .bfloat16)
        let qScale = (normal([queryHeads, headDim], 672, 0.1, .float32) + 1).asType(.bfloat16)
        let rScale = (normal([queryHeads, rel], 673, 0.1, .float32) + 1).asType(.bfloat16)
        let (keyStatic, valueStatic) = (
            normal([kv, 4], 674, 0.25, .float32), normal([kv, 4], 675, 0.25, .float32)
        )
        let params = MLXArray([Float(4), 2, 1e-6, 128, 0.5, 0, 0, 0])
        let sequence = Fixture.makeSequence(total: 1300, seed: 676, dtype: .bfloat16)
        let (pool, tables, lengths) = Fixture.layout(
            [sequence], history: [layer.starts.lowerBound], ringPages: layer.ringPages ?? 80,
            dtype: .bfloat16, seed: 680)
        // A full row's table must reach past the last start.
        var table = tables
        var length = lengths[0]
        var (keys, values) = (pool.kSlab, pool.vSlab)
        if layer.ringPages == nil {
            let have = (layer.starts.lowerBound + 15) / 16
            let need = (layer.starts.upperBound + 4 + 15) / 16
            let fresh = (have ..< need).map { Int32(pool.pages + $0 - have) }
            let grown = MLXArray.zeros([fresh.count, kvHeads, 16, headDim], dtype: .bfloat16)
            keys = concatenated([keys, grown], axis: 0)
            values = concatenated([values, grown], axis: 0)
            table = MLXArray(tables[0, 0 ..< have].asArray(Int32.self) + fresh, [1, need])
            length = need
        }
        eval(keys, values, table, proj, qScale, rScale, keyStatic, valueStatic, params)

        func attend(_ products: MLXArray, _ convPrev: MLXArray, start: Int, flag: Int32?) throws
            -> (
                rows: MLXArray, state: MLXArray
            )
        {
            let l = products.dim(0)
            let out = try #require(
                Attention.$fusedAttnPrepOverride.withValue(true) {
                    Attention.attendFusedPrep(
                        prep: .init(
                            products: products, queryScale: qScale, relativeScale: rScale,
                            keyStatic: keyStatic, valueStatic: valueStatic, convPrev: convPrev,
                            params: params, ntot: ntot, ro: ro, so: so, ko: ko, vo: vo,
                            kdo: isFull ? kdo : 0, vdo: isFull ? vdo : 0, isFull: isFull,
                            referenceRounding: true, capture: true),
                        proj: proj, queryHeads: queryHeads, kvHeads: kvHeads, headDim: headDim,
                        cache: .init(
                            keys: keys, values: values, tables: table,
                            writeFence: MLXArray.zeros([1], dtype: .int32)),
                        plan: .init(
                            rows: [.init(queryStart: start, base: 0, tableLength: length)],
                            queries: l, window: layer.window, scale: Fixture.scale,
                            siblingFlag: flag.map { MLXArray([$0]) }), write: true)
                }, "start \(start), \(l) rows: not the fused kernel")
            eval(out.output, out.convState, out.writeFence)
            return (out.output.reshaped(l, q), out.convState)
        }

        for fork in Self.forks {
            var seen = [false: 0, true: 0]
            var wrong = [false: 0, true: 0]
            var largest: Float = 0
            var elements = 0
            var examples: [String] = []
            var neighbours: [Int: Int] = [:]
            for start in layer.starts {
                let products = normal(
                    [fork.rows, ntot], 7_000 + start * 8 + fork.rows, 0.35, .bfloat16)
                let convPrev = normal([1, 3, 2 * kv], 9_000 + start, 0.25, .bfloat16)
                let got = try attend(products, convPrev, start: start, flag: fork.flag)
                let want = try attend(
                    take(products, MLXArray(fork.plain), axis: 0), convPrev, start: start, flag: nil
                )
                let others = try attend(
                    products[0 ..< fork.rows - 1], convPrev, start: start, flag: nil)
                for row in 0 ..< fork.rows - 1
                where Self.bits(got.rows[row]) != Self.bits(others.rows[row]) {
                    neighbours[row, default: 0] += 1
                }
                let (a, b) = (got.rows[fork.rows - 1], want.rows[fork.plain.count - 1])
                let logical = start + fork.plain.count - 1
                let own = start + fork.rows - 1
                let crosses = own / 16 != logical / 16
                seen[crosses, default: 0] += 1
                #expect(
                    Self.bits(got.state[fork.rows - 1])
                        == Self.bits(want.state[fork.plain.count - 1]),
                    "\(layer.name), start \(start): conv state")
                #expect(
                    Self.bits(got.state[0 ..< fork.rows - 1]) == Self.bits(others.state),
                    "\(layer.name), start \(start): conv states of the other rows")
                let differ = zip(Self.bits(a), Self.bits(b)).reduce(0) {
                    $0 + ($1.0 != $1.1 ? 1 : 0)
                }
                guard differ > 0 else { continue }
                wrong[crosses, default: 0] += 1
                elements += differ
                let apart =
                    (abs(a.asType(.float32) - b.asType(.float32)).max()
                    / abs(b.asType(.float32)).max()).item(Float.self)
                largest = max(largest, apart)
                if examples.count < 4 { examples.append("\(start): \(differ) of \(q)") }
            }
            print(
                "[ink-sibling] \(layer.name) | \(fork.rows) rows, flag \(fork.flag) | own key on the next page: "
                    + "\(wrong[true]!) of \(seen[true]!) starts differ | on the same page: \(wrong[false]!) of "
                    + "\(seen[false]!) | \(elements) values, at most \(largest) of the largest | \(examples)"
                    + " | OTHER ROWS that differ, by row: \(neighbours.sorted { $0.key < $1.key }.map { "\($0.key): \($0.value)" })"
            )
            #expect(
                neighbours.isEmpty,
                "\(layer.name), \(fork.rows) rows, flag \(fork.flag): other rows")
            #expect(seen[true]! > 0 && seen[false]! > 0)
            #expect(
                wrong[true]! + wrong[false]! == 0,
                "\(layer.name), \(fork.rows) rows, flag \(fork.flag)")
        }
    }

    /// The same with a last row that looks mostly at its own key, as real text does at times. With random
    /// queries that key weighs about a thousandth and the order in which it is added cannot show.
    /// A window of four rows keeps the key one or two slots behind its logical position, so the row's
    /// weights and values are added in another order than for the plain row: rarely one value of the
    /// attention rounds the other way (seen with real weights at token 8,787 of a history, layer 15).
    /// A window may only offer a second candidate if its row keeps the plain row's bits.
    @Test func aSecondCandidateIsOnlyOfferedWhereItsRowIsExact() throws {
        let (queryHeads, kvHeads, headDim, rel) = (24, 8, 128, 16)
        let (kv, q) = (kvHeads * headDim, queryHeads * headDim)
        let (ro, so) = (q, q + queryHeads * rel)
        let ko = so + queryHeads + q
        let (vo, kdo) = (ko + kv, ko + 2 * kv)
        func normal(_ shape: [Int], _ seed: Int, _ scale: Float, _ dtype: DType) -> MLXArray {
            (MLXRandom.normal(shape, key: MLXRandom.key(UInt64(seed))) * scale).asType(dtype)
        }
        let proj = Fixture.makeProj(seed: 671, dtype: .bfloat16)
        let ones = (
            MLXArray.ones([queryHeads, headDim]).asType(.bfloat16),
            MLXArray.ones([queryHeads, rel]).asType(.bfloat16)
        )
        let statics = (normal([kv, 4], 674, 0.05, .float32), normal([kv, 4], 675, 0.05, .float32))
        let params = MLXArray([Float(16), 2, 1e-6, 128, 0.5, 0, 0, 0])
        let starts = 1100 ..< 1356
        let sequence = Fixture.makeSequence(total: 1400, seed: 676, dtype: .bfloat16)
        let (pool, tables, lengths) = Fixture.layout(
            [sequence], history: [starts.lowerBound], ringPages: 65, dtype: .bfloat16, seed: 680)
        eval(pool.kSlab, pool.vSlab, tables, proj, ones.0, ones.1, statics.0, statics.1, params)

        func row(_ products: MLXArray, _ convPrev: MLXArray, start: Int, flag: Int32?) throws
            -> [UInt16]
        {
            let l = products.dim(0)
            let out = try #require(
                Attention.$fusedAttnPrepOverride.withValue(true) {
                    Attention.attendFusedPrep(
                        prep: .init(
                            products: products, queryScale: ones.0, relativeScale: ones.1,
                            keyStatic: statics.0, valueStatic: statics.1, convPrev: convPrev,
                            params: params, ntot: kdo, ro: ro, so: so, ko: ko, vo: vo, kdo: 0,
                            vdo: 0,
                            isFull: false, referenceRounding: true, capture: true),
                        proj: proj, queryHeads: queryHeads, kvHeads: kvHeads, headDim: headDim,
                        cache: .init(
                            keys: pool.kSlab, values: pool.vSlab, tables: tables,
                            writeFence: MLXArray.zeros([1], dtype: .int32)),
                        plan: .init(
                            rows: [.init(queryStart: start, base: 0, tableLength: lengths[0])],
                            queries: l, window: 1024, scale: Fixture.scale,
                            siblingFlag: flag.map { MLXArray([$0]) }), write: true)
                }, "start \(start), \(l) rows: not the fused kernel")
            eval(out.output, out.writeFence)
            return Self.bits(out.output.reshaped(l, q)[l - 1])
        }

        for fork in Self.forks {
            var report: [String] = []
            var wrong = 0
            for own in [Float(0), 1, 2, 4] {
                var (rows, values) = (0, 0)
                for start in starts {
                    let base = normal(
                        [fork.rows, kdo], 7_000 + start * 8 + fork.rows, 0.35, .float32)
                    let keys = base[0..., ko ..< vo].reshaped(fork.rows, kvHeads, 1, headDim)
                    let toward = broadcast(
                        keys, to: [fork.rows, kvHeads, queryHeads / kvHeads, headDim]
                    )
                    .reshaped(fork.rows, q)
                    let products = concatenated(
                        [base[0..., 0 ..< q] + own * toward, base[0..., q...]], axis: 1
                    ).asType(.bfloat16)
                    let convPrev = normal([1, 3, 2 * kv], 9_000 + start, 0.25, .bfloat16)
                    let got = try row(products, convPrev, start: start, flag: fork.flag)
                    let want = try row(
                        take(products, MLXArray(fork.plain), axis: 0), convPrev, start: start,
                        flag: nil)
                    let differ = zip(got, want).reduce(0) { $0 + ($1.0 != $1.1 ? 1 : 0) }
                    rows += differ > 0 ? 1 : 0
                    values += differ
                }
                wrong += rows
                report.append("own key x\(own): \(rows) rows, \(values) values")
            }
            print(
                "[ink-sibling-own] \(fork.rows) rows, flag \(fork.flag), \(starts.count) starts: \(report)"
            )
            #expect(
                wrong == 0 || !Inkling2SiblingVerify.enabled,
                "\(fork.rows) rows, flag \(fork.flag): offered although \(wrong) of \(4 * starts.count) rows are not exact"
            )
        }
    }

    /// The same behind a history of more than 16 partitions (about 2,000 tokens): a full layer then
    /// takes the split kernel and its merge pass, not `attendFusedPrep`.
    @Test(arguments: [2_100 ..< 2_236, 7_000 ..< 7_136])
    func theSecondCandidateHasTheBitsOfItsPlainRowBehindALongHistory(_ starts: Range<Int>) throws {
        let total = starts.upperBound + 8
        let sequence = Fixture.makeSequence(total: total, seed: 811, dtype: .bfloat16)
        let proj = Fixture.makeProj(seed: 671, dtype: .bfloat16)
        let (pool, tables, lengths) = Fixture.layout(
            [sequence], history: [total], ringPages: nil, dtype: .bfloat16, seed: 680)

        func attend(_ positions: [Int], start: Int, flag: Int32?, kernel: Attention.Kernel)
            -> MLXArray
        {
            let index = MLXArray(positions.map(Int32.init))
            func rows(_ x: MLXArray) -> MLXArray {
                take(x, index, axis: 1).expandedDimensions(axis: 0).asType(.bfloat16)
            }
            let out = Attention.attend(
                queries: rows(sequence.queries), newKeys: rows(sequence.keys),
                newValues: rows(sequence.values), relativeStates: rows(sequence.states), proj: proj,
                sinks: take(sequence.sinks, index, axis: 1).expandedDimensions(axis: 0),
                cache: .init(
                    keys: pool.kSlab, values: pool.vSlab, tables: tables,
                    writeFence: MLXArray.zeros([1], dtype: .int32)),
                plan: .init(
                    rows: [.init(queryStart: start, base: 0, tableLength: lengths[0])],
                    queries: positions.count, window: nil, scale: Fixture.scale,
                    siblingFlag: flag.map { MLXArray([$0]) }), kernel: kernel)
            eval(out.output)
            return out.output[0]
        }

        for kernel in [Attention.Kernel.automatic, .sequential] {
            for fork in Self.forks {
                var seen = [false: 0, true: 0]
                var wrong = [false: 0, true: 0]
                var (elements, blind) = (0, 0)
                var largest: Float = 0
                var examples: [String] = []
                var neighbours: [Int: Int] = [:]
                var neighbourLargest: Float = 0
                var neighbourStarts: [String] = []
                for start in starts {
                    let window = (0 ..< fork.rows).map { start + $0 }
                    let plain = fork.plain.map { start + Int($0) }
                    let all = attend(window, start: start, flag: fork.flag, kernel: kernel)
                    let got = all[fork.rows - 1]
                    let want = attend(plain, start: start, flag: nil, kernel: kernel)[
                        fork.plain.count - 1]
                    let others = attend(
                        Array(window.dropLast()), start: start, flag: nil, kernel: kernel)
                    for row in 0 ..< fork.rows - 1
                    where Self.bits(all[row]) != Self.bits(others[row]) {
                        neighbours[row, default: 0] += 1
                        let far =
                            (abs(all[row].asType(.float32) - others[row].asType(.float32)).max()
                            / abs(others[row].asType(.float32)).max()).item(Float.self)
                        neighbourLargest = max(neighbourLargest, far)
                        if neighbourStarts.count < 20 {
                            neighbourStarts.append("\(start) (mod 16 = \(start % 16))")
                        }
                    }
                    // Without the flag the last row sees the rows it replaces: the test can tell.
                    let unflagged = attend(window, start: start, flag: nil, kernel: kernel)[
                        fork.rows - 1]
                    if Self.bits(unflagged) == Self.bits(want) { blind += 1 }
                    let crosses =
                        (start + fork.rows - 1) / 16 != (start + fork.plain.count - 1) / 16
                    seen[crosses, default: 0] += 1
                    let differ = zip(Self.bits(got), Self.bits(want)).reduce(0) {
                        $0 + ($1.0 != $1.1 ? 1 : 0)
                    }
                    guard differ > 0 else { continue }
                    wrong[crosses, default: 0] += 1
                    elements += differ
                    largest = max(
                        largest,
                        (abs(got.asType(.float32) - want.asType(.float32)).max()
                            / abs(want.asType(.float32)).max()).item(Float.self))
                    if examples.count < 6 {
                        examples.append("\(start) (mod 16 = \(start % 16)): \(differ)")
                    }
                }
                print(
                    "[ink-sibling] long \(starts.lowerBound), \(kernel) | \(fork.rows) rows, flag \(fork.flag) | own key "
                        + "on the next page: \(wrong[true]!) of \(seen[true]!) starts differ | on the same page: "
                        + "\(wrong[false]!) of \(seen[false]!) | \(elements) of \(starts.count * 3_072) values, at most "
                        + "\(largest) of the largest | \(examples)"
                        + " | OTHER ROWS that differ, by row: "
                        + "\(neighbours.sorted { $0.key < $1.key }.map { "\($0.key): \($0.value)" }), at most \(neighbourLargest), \(neighbourStarts)"
                )
                #expect(
                    neighbours.isEmpty,
                    "long \(starts.lowerBound), \(kernel), \(fork.rows) rows, flag \(fork.flag): other rows"
                )
                #expect(blind == 0, "the test can't tell the flag from no flag")
                #expect(seen[true]! > 0 && seen[false]! > 0)
                #expect(
                    wrong[true]! + wrong[false]! == 0,
                    "long \(starts.lowerBound), \(kernel), \(fork.rows) rows, flag \(fork.flag)")
            }
        }
    }
}
