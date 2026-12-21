// SharedKVRadixGeometry.swift
//
// Canonical identity for shared copy-on-write KV chunks. The geometry digest
// binds every physical and logical property that changes what a KV page means:
// page and chunk size, each layer's attention geometry, storage key (dtype,
// window, quantization identity) and KV-sharing map. A shared-radix hasher
// folds this digest, the prompt contract, the owner/model scope and the exact
// token block chain into its node keys, so a node computed for one layout,
// model, contract or tenant scope can never match another.

import CryptoKit
import Foundation

/// Versioned canonical description of a paged KV layout for shared-radix keys.
public struct CBv2SharedKVRadixGeometry: Sendable, Equatable {
    public enum Attention: Sendable, Equatable {
        case full
        case slidingWindow(Int)
    }

    public struct Layer: Sendable, Equatable {
        public var attention: Attention
        public var kvHeads: Int
        public var queryHeads: Int
        public var headDim: Int
        public var valueHeadDim: Int
        public var sharesKVWithLayer: Int?
        /// Canonical storage identity (for example `PagedKVGroupKey.description`):
        /// dtype, window and quantization identity belong here.
        public var storageKey: String
        /// Only storage-owning full-attention layers have immutable shared pages.
        public var cacheable: Bool
        /// Additional semantic properties that change what K/V means or how the
        /// layer attends, so two layouts that differ only here never share keys.
        public var hasSinks: Bool
        public var isBidirectional: Bool
        public var modelLayerIndex: Int?
        public var extraStorageBytesPerToken: Int
        public var qwen4IndexerCompressRatio: Int?

        public init(
            attention: Attention, kvHeads: Int, queryHeads: Int, headDim: Int,
            valueHeadDim: Int, sharesKVWithLayer: Int?, storageKey: String, cacheable: Bool,
            hasSinks: Bool = false, isBidirectional: Bool = false,
            modelLayerIndex: Int? = nil, extraStorageBytesPerToken: Int = 0,
            qwen4IndexerCompressRatio: Int? = nil
        ) {
            self.attention = attention
            self.kvHeads = kvHeads
            self.queryHeads = queryHeads
            self.headDim = headDim
            self.valueHeadDim = valueHeadDim
            self.sharesKVWithLayer = sharesKVWithLayer
            self.storageKey = storageKey
            self.cacheable = cacheable
            self.hasSinks = hasSinks
            self.isBidirectional = isBidirectional
            self.modelLayerIndex = modelLayerIndex
            self.extraStorageBytesPerToken = extraStorageBytesPerToken
            self.qwen4IndexerCompressRatio = qwen4IndexerCompressRatio
        }
    }

    public static let domain = Data("darkbloom.shared-kv-geometry.v1".utf8)
    public let pageSize: Int
    public let blockSize: Int
    public let layers: [Layer]

    public init(pageSize: Int, blockSize: Int, layers: [Layer]) {
        precondition(pageSize > 0, "page size must be positive")
        precondition(
            blockSize > 0 && blockSize % pageSize == 0,
            "block size must be a positive multiple of page size")
        precondition(!layers.isEmpty, "geometry needs at least one layer")
        self.pageSize = pageSize
        self.blockSize = blockSize
        self.layers = layers
    }

    /// Canonical binary encoding, then SHA-256. Length-prefixed UTF-8; fixed
    /// big-endian integers; no member order or default-value ambiguity.
    public var canonicalDigest: Data {
        var output = Data()
        output.append(Self.domain)
        Self.appendUInt32(UInt32(pageSize), to: &output)
        Self.appendUInt32(UInt32(blockSize), to: &output)
        Self.appendUInt32(UInt32(layers.count), to: &output)
        for layer in layers {
            switch layer.attention {
            case .full:
                output.append(0)
            case .slidingWindow(let window):
                output.append(1)
                Self.appendUInt32(UInt32(window), to: &output)
            }
            Self.appendInt32(layer.kvHeads, to: &output)
            Self.appendInt32(layer.queryHeads, to: &output)
            Self.appendInt32(layer.headDim, to: &output)
            Self.appendInt32(layer.valueHeadDim, to: &output)
            Self.appendInt32(layer.sharesKVWithLayer ?? -1, to: &output)
            output.append(layer.cacheable ? 1 : 0)
            output.append(layer.hasSinks ? 1 : 0)
            output.append(layer.isBidirectional ? 1 : 0)
            Self.appendInt32(layer.modelLayerIndex ?? -1, to: &output)
            Self.appendInt32(layer.extraStorageBytesPerToken, to: &output)
            Self.appendInt32(layer.qwen4IndexerCompressRatio ?? -1, to: &output)
            Self.appendLengthPrefixed(Data(layer.storageKey.utf8), to: &output)
        }
        return Data(SHA256.hash(data: output))
    }

    private static func appendInt32(_ value: Int, to output: inout Data) {
        precondition(value >= Int(Int32.min) && value <= Int(Int32.max))
        appendUInt32(UInt32(bitPattern: Int32(value)), to: &output)
    }

    private static func appendLengthPrefixed(_ value: Data, to output: inout Data) {
        precondition(value.count <= Int(UInt32.max))
        appendUInt32(UInt32(value.count), to: &output)
        output.append(value)
    }

    private static func appendUInt32(_ value: UInt32, to output: inout Data) {
        var bigEndian = value.bigEndian
        withUnsafeBytes(of: &bigEndian) { output.append(contentsOf: $0) }
    }
}
