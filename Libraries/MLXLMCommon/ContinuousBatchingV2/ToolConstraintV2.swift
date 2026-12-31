// Copyright © 2026 Eigen Labs.
//
// Per-request inference-time token constraints for ContinuousBatchingV2.
// The engine owns only this format-neutral contract. Model families compile
// their actual output grammar (Gemma tool envelopes, JSON schema, and so on)
// before submission and hand the immutable machine to the sampler.

import Foundation

/// Privacy-safe, low-cardinality tool-choice modes.
public enum CBv2TokenConstraintMode: String, Sendable {
    case none
    case auto
    case required
    case named
}

/// Immutable token-level automaton compiled before a request enters CBv2.
///
/// State is held per request by ``CBv2DefaultSampler``. Implementations must
/// be deterministic and row-local: the same `(state, remainingTokens)` must
/// always return the same token set regardless of batch composition.
public protocol CBv2TokenConstraint: AnyObject, Sendable {
    var mode: CBv2TokenConstraintMode { get }
    var initialState: Int { get }
    /// Exact request output budget used to reserve grammar-closing tokens.
    var maxTokens: Int { get }

    /// Token used only if the compiler/runtime reaches an impossible state.
    /// It must be a request stop token, so the engine terminates safely while
    /// surfacing the typed impossible-state failure instead of sampling an
    /// unconstrained token.
    var fallbackTokenID: Int { get }

    /// Sorted, unique allowed token ids for one state. `remainingTokens`
    /// includes the token selected by this call. Returning an empty set is an
    /// impossible state.
    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int]

    /// Whether `allowedTokenIDs(state:remainingTokens:)` holds `tokenID`, for a
    /// constraint that can tell without building the set; nil (the default)
    /// builds it. The answer must be exactly that set's, and as pure.
    func allows(state: Int, remainingTokens: Int, tokenID: Int) -> Bool?

    /// Advance after the engine materializes and confirms one sampled token.
    /// Returning nil means the sampled token was not a valid transition.
    func nextState(state: Int, tokenID: Int) -> Int?

    /// Optional device-mask cache key for `allowedTokenIDs(state:remainingTokens:)`.
    /// Two calls on the SAME constraint instance whose keys are equal and
    /// non-nil MUST return identical token sets; the sampler then reuses the
    /// uploaded mask and skips `allowedTokenIDs` entirely. nil (the default)
    /// disables caching for that call. A constraint whose allowed set ignores
    /// `remainingTokens` while it is positive can return `state` then.
    func maskCacheKey(state: Int, remainingTokens: Int) -> Int?

    /// Opt-in: a row whose confirmed state this returns true for is sampled
    /// with no mask at all, exactly as a row without a constraint (no
    /// `allowedTokenIDs` call, no masking op), in ordinary, chained and MTP
    /// verify draws. `nextState` must then accept every token id from that
    /// state. A pure function of `state`. Default false: every state masked.
    func leavesUnmasked(state: Int) -> Bool

    /// Opt-in to chained (pipelined) decode. The engine then samples step
    /// N+1 before step N's token reaches the host, masking it with the
    /// constraint state confirmed through N-1 and the budget N+1 will have.
    /// When step N's confirmed token leaves that state, the engine redraws
    /// N+1 from the same logits with the correct mask, so the output is
    /// exactly the unchained stream. Requires only the protocol's existing
    /// determinism: `allowedTokenIDs` may be called for a state/budget pair
    /// whose sample is later discarded, and must have no observable effect
    /// beyond its return value. `nextState` is still called only for
    /// host-confirmed tokens, in order. Default false.
    var allowsChainedDecode: Bool { get }

    /// Opt-in to batched grammar-aware MTP verification: the engine may build
    /// the allowed masks for every verified column from the draft prefix
    /// before sampling (at finalize, or inside the verify step), then read all
    /// sampled columns back together. Requires pure transitions:
    /// `previewNextState` must lead to exactly the state `nextState` would
    /// return for that `(state, tokenID)` without changing what any later call
    /// for a confirmed state returns, and
    /// `allowedTokenIDs`, `leavesUnmasked` and `maskCacheKey` must stay pure
    /// for the speculative states and budgets those preview walks reach
    /// (some of which are later discarded on a draft mismatch or failure).
    /// `nextState` is still called only for host-confirmed tokens, in order.
    /// If an admitted draft token has a nil preview transition while a later
    /// column still needs the state, the engine falls back to the serial
    /// walk (fail closed). Default false: the engine keeps the serial
    /// per-column walk.
    var allowsSpeculativeGrammarPreview: Bool { get }

    /// Pure preview of `nextState(state:tokenID:)` for
    /// `allowsSpeculativeGrammarPreview` constraints. Returns exactly what
    /// `nextState(state:tokenID:)` would return for that pair, or, for a state
    /// that no confirmed token has reached yet, an id of its own that stands
    /// for it (the same allowed sets, keys and previews) while the step is
    /// built and is never handed to `nextState`: nil when that
    /// transition has no next state, and a non-nil state whenever `nextState`
    /// would accept the token. nil is not an "unsupported preview" signal;
    /// an implementation that cannot provide pure equality must leave
    /// `allowsSpeculativeGrammarPreview` false.
    func previewNextState(state: Int, tokenID: Int) -> Int?
}

extension CBv2TokenConstraint {
    public func allows(state: Int, remainingTokens: Int, tokenID: Int) -> Bool? { nil }
    public func maskCacheKey(state: Int, remainingTokens: Int) -> Int? { nil }
    public func leavesUnmasked(state: Int) -> Bool { false }
    public var allowsChainedDecode: Bool { false }
    public var allowsSpeculativeGrammarPreview: Bool { false }
    public func previewNextState(state: Int, tokenID: Int) -> Int? { nil }
}

/// A grammar with opaque spans that can use MTP without previewing mutable state.
/// A mask in these spans may depend on the positive remaining budget only when
/// `maskCacheKey` tells the budgets apart: MTP then accepts no draft past the
/// change.
public protocol CBv2FreeSpanTokenConstraint: CBv2TokenConstraint {
    /// Whether this committed state is an opaque span. False keeps ordinary decoding.
    func isFreeSpan(state: Int) -> Bool

    /// Pure, conservative check: true promises that the token is valid, touches no
    /// protected boundary, and `nextState` would return this same state. It must
    /// not intern states or change exhaustion, caches, or subsequent results.
    func isFreeSpanContinuation(state: Int, tokenID: Int) -> Bool
}

enum CBv2TokenConstraintFailure {
    static let impossibleState = "tool_constraint_impossible_state"
}
