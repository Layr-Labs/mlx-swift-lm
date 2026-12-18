// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// Process gate for creating speculative draft models across a multi-model
/// path (several co-resident main models, each optionally paired with an
/// auxiliary draft model).
///
/// Default off. Only the exact value `"1"` enables the coordinator; every
/// other value, including unset, `"0"`, `"true"` and `"yes"`, keeps the parent
/// path: no draft model is loaded, no loader runs and no budget is reserved.
public enum MultiModelSpeculativeDraftPolicy {
    public static let environmentKey = "DARKBLOOM_MULTI_MODEL_SPECULATIVE_DRAFTS"

    public static func isEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        environment[environmentKey] == "1"
    }
}

/// What the coordinator decided for one registered main-model slot.
public enum SpeculativeDraftCreationDecision: Sendable, Equatable {
    /// The process gate is off; the parent path runs without a draft model.
    case disabled
    /// The loader created a draft model within the shared budget.
    case created
    /// A draft model created on an earlier refresh remains accounted.
    case reused
    /// The shared budget (or registration priority) kept the slot on the
    /// parent path.
    case deferredToParent
    /// No draft model loader was supplied for this slot.
    case noLoader
    /// The supplied loader threw; the slot stays on the parent path.
    case loadFailed
    /// The loaded model's measured parameter bytes exceeded the shared budget
    /// (or the existing draft bytes), so its draft model is released.
    case overBudgetAfterLoad
}

/// Per-slot status returned by ``MultiModelSpeculativeDraftCoordinator/refresh()``.
public struct SpeculativeDraftCreationStatus: Sendable, Equatable {
    public let slot: String
    public let decision: SpeculativeDraftCreationDecision
    public let reservedDraftBytes: Int

    public init(
        slot: String,
        decision: SpeculativeDraftCreationDecision,
        reservedDraftBytes: Int
    ) {
        self.slot = slot
        self.decision = decision
        self.reservedDraftBytes = reservedDraftBytes
    }
}

/// Aggregate accounting for the multi-model draft creation path.
public struct SpeculativeDraftCreationSnapshot: Sendable, Equatable {
    public let enabled: Bool
    public let limitBytes: Int?
    public let mainModelBytes: Int
    public let reservedDraftBytes: Int
    public let createdSlotCount: Int

    public init(
        enabled: Bool,
        limitBytes: Int?,
        mainModelBytes: Int,
        reservedDraftBytes: Int,
        createdSlotCount: Int
    ) {
        self.enabled = enabled
        self.limitBytes = limitBytes
        self.mainModelBytes = mainModelBytes
        self.reservedDraftBytes = reservedDraftBytes
        self.createdSlotCount = createdSlotCount
    }

    public var totalBytes: Int {
        mainModelBytes + reservedDraftBytes
    }
}

public struct SpeculativeDraftCreationError: Error, Sendable, Equatable {
    public enum Reason: Sendable, Equatable {
        case disabled
        case noSlot
        case notAdmitted
        case loadFailed
    }

    public let slot: String
    public let reason: Reason

    public init(slot: String, reason: Reason) {
        self.slot = slot
        self.reason = reason
    }
}

/// Creates auxiliary draft models for a multi-model path under one shared
/// resident-memory budget.
///
/// A multi-model provider loads several main models on one Mac. Each main
/// model keeps its parent path; an auxiliary draft model is created only when
/// the process gate is on and the shared budget admits it. Main-model bytes
/// are always accounted first and are never revoked; draft models are granted
/// in priority order (higher `priority` first, then registration order) and a
/// draft that does not fit stays on the parent path. When the gate is off the
/// coordinator never invokes a loader and every slot reports `.disabled`.
///
/// The coordinator is an actor: registration, refresh, budget changes and
/// loader calls are serialized. Existing drafts remain accounted until their
/// slot is unregistered or re-registered.
public actor MultiModelSpeculativeDraftCoordinator {
    private struct Slot {
        let order: Int
        var mainModelBytes: Int
        var estimatedDraftBytes: Int
        var priority: Int
        var loader: (@Sendable () async throws -> ModelContainer)?
        var measureBytes: (@Sendable (ModelContainer) async -> Int)?
        var draft: ModelContainer?
        var reservedDraftBytes: Int
        var decision: SpeculativeDraftCreationDecision
        var loadFailed: Bool
    }

    private let enabled: Bool
    private var limitBytes: Int?
    private var slots: [String: Slot] = [:]
    private var nextOrder = 0
    private var generation = 0

    public init(
        enabled: Bool = MultiModelSpeculativeDraftPolicy.isEnabled(),
        limitBytes: Int? = nil
    ) {
        self.enabled = enabled
        self.limitBytes = limitBytes.map { max(0, $0) }
    }

    public func setLimitBytes(_ limitBytes: Int?) {
        self.limitBytes = limitBytes.map { max(0, $0) }
        generation += 1
    }

    /// Register or replace one main-model slot. Re-registering an existing
    /// slot releases its created draft model so the new estimate and loader
    /// are evaluated from scratch.
    public func register(
        slot: String,
        mainModelBytes: Int,
        estimatedDraftBytes: Int,
        priority: Int = 0,
        measureBytes: (@Sendable (ModelContainer) async -> Int)? = nil,
        loader: (@Sendable () async throws -> ModelContainer)? = nil
    ) {
        let order: Int
        if let existing = slots[slot]?.order {
            order = existing
        } else {
            order = nextOrder
            nextOrder += 1
        }
        slots[slot] = Slot(
            order: order,
            mainModelBytes: max(0, mainModelBytes),
            estimatedDraftBytes: max(0, estimatedDraftBytes),
            priority: priority,
            loader: loader,
            measureBytes: measureBytes,
            draft: nil,
            reservedDraftBytes: 0,
            decision: enabled ? .deferredToParent : .disabled,
            loadFailed: false)
        generation += 1
    }

    public func unregister(slot: String) {
        slots.removeValue(forKey: slot)
        generation += 1
    }

    /// Return the created draft model for `slot`, creating it on demand when
    /// the shared budget admits it.
    ///
    /// With the gate off this throws `.disabled` without invoking the loader.
    public func loadOrCreateDraft(for slot: String) async throws -> ModelContainer {
        guard enabled else {
            throw SpeculativeDraftCreationError(slot: slot, reason: .disabled)
        }
        guard slots[slot] != nil else {
            throw SpeculativeDraftCreationError(slot: slot, reason: .noSlot)
        }
        _ = await refresh()
        guard let current = slots[slot] else {
            throw SpeculativeDraftCreationError(slot: slot, reason: .noSlot)
        }
        if let draft = current.draft {
            return draft
        }
        throw SpeculativeDraftCreationError(
            slot: slot,
            reason: current.loadFailed ? .loadFailed : .notAdmitted)
    }

    public func draftModel(for slot: String) -> ModelContainer? {
        slots[slot]?.draft
    }

    /// Reconcile every registered slot against the shared budget, creating at
    /// most enough draft models (in priority order) to stay within it.
    @discardableResult
    public func refresh() async -> [String: SpeculativeDraftCreationStatus] {
        guard enabled else {
            var result: [String: SpeculativeDraftCreationStatus] = [:]
            for slot in slots.keys {
                result[slot] = SpeculativeDraftCreationStatus(
                    slot: slot, decision: .disabled, reservedDraftBytes: 0)
            }
            return result
        }

        var attempted = Set<String>()
        var createdThisRefresh = Set<String>()
        refreshLoop: while true {
            let capturedGeneration = generation
            let ordered = slots.keys.sorted { lhs, rhs in
                guard let a = slots[lhs], let b = slots[rhs] else { return lhs < rhs }
                if a.priority != b.priority { return a.priority > b.priority }
                if a.order != b.order { return a.order < b.order }
                return lhs < rhs
            }

            var used = slots.values.reduce(0) { $0 + $1.mainModelBytes }
            for slot in ordered {
                guard var state = slots[slot], let draft = state.draft else { continue }
                let measured = await measuredWeightBytes(
                    of: draft, measureOverride: state.measureBytes)
                state.reservedDraftBytes = measured
                state.decision = createdThisRefresh.contains(slot) ? .created : .reused
                slots[slot] = state
                used += measured
            }
            if generation != capturedGeneration {
                continue refreshLoop
            }

            var pending: [String] = []
            for slot in ordered {
                guard var state = slots[slot], state.draft == nil else { continue }
                if attempted.contains(slot) || state.loadFailed {
                    if state.loadFailed { state.decision = .loadFailed }
                    state.reservedDraftBytes = 0
                    slots[slot] = state
                    continue
                }
                guard state.loader != nil else {
                    state.decision = .noLoader
                    state.reservedDraftBytes = 0
                    slots[slot] = state
                    continue
                }
                if let limitBytes, used + state.estimatedDraftBytes > limitBytes {
                    state.decision = .deferredToParent
                    state.reservedDraftBytes = 0
                    slots[slot] = state
                    continue
                }
                used += state.estimatedDraftBytes
                state.reservedDraftBytes = state.estimatedDraftBytes
                state.decision = .deferredToParent
                slots[slot] = state
                pending.append(slot)
            }

            guard let nextSlot = pending.first, let loader = slots[nextSlot]?.loader else {
                return statusesFromSlots()
            }
            attempted.insert(nextSlot)
            do {
                let draft = try await loader()
                let measured = await measuredWeightBytes(
                    of: draft, measureOverride: slots[nextSlot]?.measureBytes)
                if generation != capturedGeneration {
                    if var state = slots[nextSlot] {
                        state.draft = draft
                        state.reservedDraftBytes = measured
                        state.decision = .created
                        slots[nextSlot] = state
                    }
                    continue refreshLoop
                }
                let base = slots.values.reduce(0) { $0 + $1.mainModelBytes }
                let otherDraftBytes = slots.reduce(0) { partial, pair in
                    pair.key == nextSlot ? partial : partial + pair.value.reservedDraftBytes
                }
                if let limitBytes, base + otherDraftBytes + measured > limitBytes {
                    if var state = slots[nextSlot] {
                        state.draft = nil
                        state.reservedDraftBytes = 0
                        state.decision = .overBudgetAfterLoad
                        slots[nextSlot] = state
                    }
                } else if var state = slots[nextSlot] {
                    state.draft = draft
                    state.reservedDraftBytes = measured
                    state.decision = .created
                    slots[nextSlot] = state
                    createdThisRefresh.insert(nextSlot)
                }
            } catch {
                if generation != capturedGeneration {
                    continue refreshLoop
                }
                if var state = slots[nextSlot] {
                    state.draft = nil
                    state.reservedDraftBytes = 0
                    state.decision = .loadFailed
                    state.loadFailed = true
                    slots[nextSlot] = state
                }
            }
        }
    }

    public func snapshot() -> SpeculativeDraftCreationSnapshot {
        let mainBytes = slots.values.reduce(0) { $0 + $1.mainModelBytes }
        let draftBytes = slots.values.reduce(0) { $0 + $1.reservedDraftBytes }
        let created = slots.values.filter { $0.draft != nil }.count
        return SpeculativeDraftCreationSnapshot(
            enabled: enabled,
            limitBytes: limitBytes,
            mainModelBytes: mainBytes,
            reservedDraftBytes: draftBytes,
            createdSlotCount: created)
    }

    private func measuredWeightBytes(
        of container: ModelContainer,
        measureOverride: (@Sendable (ModelContainer) async -> Int)?
    ) async -> Int {
        if let measureOverride {
            return max(0, await measureOverride(container))
        }
        return await container.perform { context in
            SpeculativeDecodingMemoryPolicy.modelWeightBytes(context.model)
        }
    }

    private func statusesFromSlots() -> [String: SpeculativeDraftCreationStatus] {
        var result: [String: SpeculativeDraftCreationStatus] = [:]
        for (slot, state) in slots {
            result[slot] = SpeculativeDraftCreationStatus(
                slot: slot,
                decision: state.decision,
                reservedDraftBytes: state.draft == nil ? 0 : state.reservedDraftBytes)
        }
        return result
    }
}
