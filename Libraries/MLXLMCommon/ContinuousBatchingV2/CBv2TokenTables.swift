// CBv2TokenTables.swift
//
// Token ids index embedding rows directly, and MLX does not check the index.
// The engine admits a prompt only when every id is below the smallest table
// it indexes, and an id must also fit the `Int32` arrays the engine builds.

import Foundation
import MLX
import MLXNN

/// The tables a loaded model indexes with token ids, read from its weights.
public struct CBv2TokenTables: Equatable, Sendable {
    /// Row counts of the tables a prompt or sampled id indexes without clamping.
    public let directRowCounts: [Int]
    /// Columns of the next-token logits, so the largest id the sampler can draw is one less.
    public let logitsWidth: Int

    public init(directRowCounts: [Int], logitsWidth: Int) {
        self.directRowCounts = directRowCounts
        self.logitsWidth = logitsWidth
    }

    /// Every admitted id must be below this; nil when no table is known.
    public var rowCount: Int? { directRowCounts.min() }

    /// Module keys of input token tables (Hugging Face, Nemotron H and Inkling 2 names).
    public static let inputTableKeys: Set<String> = ["embed_tokens", "embeddings", "embed"]
    /// Module key of an untied output head.
    public static let outputHeadKey = "lm_head"

    /// Reads every `Embedding` keyed in `inputTableKeys` and `Linear` keyed `lm_head`;
    /// no `lm_head` means a tied head. Per-layer, position and hashed n-gram tables
    /// use other keys and do not count. Nil when no input table is found.
    public static func read(from model: Module) -> CBv2TokenTables? {
        var rows: [Int] = []
        var heads: [Int] = []
        for (path, module) in model.namedModules() {
            let key = path.split(separator: ".").last.map(String.init) ?? path
            if inputTableKeys.contains(key), let table = module as? Embedding {
                rows.append(table.weight.dim(0))
            } else if key == outputHeadKey, let head = module as? Linear {
                heads.append(head.weight.dim(0))
            }
        }
        guard let tied = rows.min() else { return nil }
        return CBv2TokenTables(directRowCounts: rows, logitsWidth: heads.max() ?? tied)
    }

    /// `model`'s own statement (`CBv2TokenTableProviding`), else `read(from:)`.
    public static func of(_ model: Module) -> CBv2TokenTables? {
        (model as? any CBv2TokenTableProviding)?.cbv2TokenTables ?? read(from: model)
    }
}

/// A model that states its token tables, where reading them by module key
/// would be wrong or incomplete.
public protocol CBv2TokenTableProviding {
    var cbv2TokenTables: CBv2TokenTables? { get }
}

/// A speculative-decoding assistant that indexes token tables of its own. A
/// round seeds it with the target's sampled token, and each draft is fed back.
/// It never indexes them with prompt ids, so only the target's output counts.
public protocol CBv2MTPAssistantTokenTableProviding: AnyObject {
    /// `directRowCounts`: the tables it indexes with a seed or a draft.
    /// `logitsWidth`: every draft is below it.
    var cbv2AssistantTokenTables: CBv2TokenTables { get }
}

extension CBv2TokenTables {
    /// Whether an assistant with these tables fits a target whose logits are
    /// `targetLogitsWidth` wide: a row for every id the target can sample, and
    /// no draft the target cannot sample, so every draft has a row too.
    public func assistantFits(targetLogitsWidth: Int) -> Bool {
        guard let rows = rowCount else { return false }
        return targetLogitsWidth > 0 && rows >= targetLogitsWidth && logitsWidth > 0
            && logitsWidth <= targetLogitsWidth
    }
}

/// A prompt token id outside the model's tables.
public struct CBv2TokenIDOutOfRange: Error, Equatable, CustomStringConvertible {
    /// Position of the first refused id in the prompt.
    public let position: Int
    /// Exclusive bound the id broke.
    public let limit: Int

    public init(position: Int, limit: Int) {
        self.position = position
        self.limit = limit
    }

    public var description: String {
        "prompt token at position \(position) is outside the model's \(limit) token ids"
    }
}

/// The exclusive token id bound, and the admission check against it.
public enum CBv2TokenIDBounds {
    /// One past the largest id an `Int32` index array can hold.
    public static let int32Limit = Int(Int32.max) + 1

    /// The exclusive id bound for tables of `rowCounts` rows: the smallest
    /// table, never above `int32Limit`.
    public static func limit(rowCounts: [Int]) -> Int {
        guard let smallest = rowCounts.min() else { return int32Limit }
        return min(max(smallest, 0), int32Limit)
    }

    /// Throws for the first id outside `0..<limit`, before anything narrows it.
    public static func validate(_ tokens: [Int], limit: Int) throws {
        if let position = tokens.firstIndex(where: { $0 < 0 || $0 >= limit }) {
            throw CBv2TokenIDOutOfRange(position: position, limit: limit)
        }
    }
}
