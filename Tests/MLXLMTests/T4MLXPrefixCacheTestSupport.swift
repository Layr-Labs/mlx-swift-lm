import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

final class T4MLXPositionKV: CBv2SequenceKV {
    private(set) var absoluteOffset: Int
    var retainedCount: Int { absoluteOffset }
    private let keys: MLXArray
    private let values: MLXArray
    let byteCount: Int

    init(offset: Int) {
        self.absoluteOffset = offset
        self.keys = MLXArray((0 ..< offset).map { Float($0) }).reshaped(
            [1, 1, offset, 1])
        self.values = MLXArray((0 ..< offset).map { Float(1000 + $0) }).reshaped(
            [1, 1, offset, 1])
        self.byteCount = keys.nbytes + values.nbytes
    }

    init(tokens: [Int]) {
        precondition(!tokens.isEmpty)
        self.absoluteOffset = tokens.count
        self.keys = MLXArray(tokens.map { Float($0) }).reshaped(
            [1, 1, tokens.count, 1])
        self.values = MLXArray(tokens.map { Float($0 + 10_000) }).reshaped(
            [1, 1, tokens.count, 1])
        self.byteCount = keys.nbytes + values.nbytes
    }

    init(keys: MLXArray, values: MLXArray, offset: Int) {
        self.absoluteOffset = offset
        self.keys = keys
        self.values = values
        self.byteCount = keys.nbytes + values.nbytes
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    func snapshot() -> (keys: MLXArray, values: MLXArray, offset: Int) {
        (keys, values, absoluteOffset)
    }

    func rollback(_ n: Int) {
        absoluteOffset = max(0, absoluteOffset - n)
    }
}

func t4mlxFullLayer() -> CBv2LayerKind {
    CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
}

func t4mlxWindowedLayer(_ window: Int) -> CBv2LayerKind {
    CBv2LayerKind(attention: .slidingWindow(window), headDim: 1, kvHeads: 1, queryHeads: 1)
}

func t4mlxSharedLayer(source: Int) -> CBv2LayerKind {
    CBv2LayerKind(
        attention: .full, sharesKVWithLayer: source, headDim: 1, kvHeads: 1, queryHeads: 1)
}

func t4mlxMakeCache(
    blockSize: Int = 4, promptContractID: String = "t4-prompt-contract",
    scopeID: String = "", maxBytes: Int? = nil, materializeOnDonate: Bool = true
) -> PrefixCacheV2 {
    PrefixCacheV2(
        config: CBv2PrefixCacheConfig(
            blockSize: blockSize,
            promptContractID: promptContractID,
            scopeID: scopeID,
            maxBytes: maxBytes,
            materializeOnDonate: materializeOnDonate))
}

func t4mlxMockBytes(offset: Int) -> Int { 2 * offset * 4 }

func t4mlxAssertPositionKV(
    _ layer: (keys: MLXArray, values: MLXArray, offset: Int)?,
    tokens: [Int], matched: Int, file: StaticString = #filePath, line: UInt = #line
) {
    guard let layer else {
        XCTFail("expected a cached layer", file: file, line: line)
        return
    }
    XCTAssertEqual(layer.offset, matched, file: file, line: line)
    XCTAssertEqual(layer.keys.shape, [1, 1, matched, 1], file: file, line: line)
    XCTAssertEqual(layer.values.shape, [1, 1, matched, 1], file: file, line: line)
    XCTAssertEqual(
        layer.keys.reshaped([matched]).asArray(Float.self),
        tokens.prefix(matched).map { Float($0) }, file: file, line: line)
    XCTAssertEqual(
        layer.values.reshaped([matched]).asArray(Float.self),
        tokens.prefix(matched).map { Float($0 + 10_000) }, file: file, line: line)
}
