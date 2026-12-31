// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Fusion Lightning MTP for `qwen4_exp` (not Qwen 3.5 concat-FC).
// Source of truth: omlx `qwen4_exp/language.py` `Qwen4ExpMTPModule`.
//
// Hidden contract:
//   - Target capture is the pre-mixer residual `[B, T, hc·H]`.
//   - Logits come from the mixed `[B, T, H]` mixer output.
//   - There is no Qwen3.5 `targetFinalNorm` — oQ4e has no final RMSNorm.

import Cmlx
import CoreFoundation
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public protocol Qwen4ExpMTPTargeting: AnyObject {
    var qwen4ExpTextTarget: Qwen4ExpTextModel { get }
}

extension Qwen4ExpTextModel: Qwen4ExpMTPTargeting {
    public var qwen4ExpTextTarget: Qwen4ExpTextModel { self }
}

extension Qwen4ExpModel: Qwen4ExpMTPTargeting {
    public var qwen4ExpTextTarget: Qwen4ExpTextModel { languageModel }
}

public enum Qwen4ExpInlineMTPError: Error, LocalizedError, Sendable, Equatable {
    case invalidConfiguration(String)
    case incompatibleTarget(field: String, artifact: Int, target: Int)
    case invalidWeightIndex(String)
    case missingWeights
    case duplicateWeight(String)
    case missingQuantization(String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration(let detail):
            return "Invalid inline Qwen4 Lightning MTP configuration: \(detail)."
        case .incompatibleTarget(let field, let artifact, let target):
            return
                "Inline Qwen4 Lightning MTP target mismatch at \(field): artifact=\(artifact), target=\(target)."
        case .invalidWeightIndex(let detail):
            return "Invalid inline Qwen4 Lightning MTP weight index: \(detail)."
        case .missingWeights:
            return "The checkpoint declares Lightning MTP but contains no matching tensors."
        case .duplicateWeight(let key):
            return "The Lightning MTP tensor \(key) appears more than once."
        case .missingQuantization(let path):
            return "The quantized Lightning MTP module \(path) has no matching quantization entry."
        }
    }
}

struct Qwen4ExpInlineMTPMetadata: Sendable {
    let textConfiguration: Qwen4ExpTextConfiguration
    let prefix: String
    let blockSize: Int
    let quantization: BaseConfiguration.PerLayerQuantization?

    func resolvedQuantization(
        for path: String
    ) -> BaseConfiguration.Quantization? {
        quantization?.quantization(layer: path)
    }
}

func lightningMTPLayerConfiguration(
    _ args: Qwen4ExpTextConfiguration, denseTokens: Int? = Qwen4ExpDraftHistory.denseTokens
) -> Qwen4ExpTextConfiguration {
    var copy = args
    copy.hiddenLayers = 1
    copy.layerTypes = ["qwen_sparse_attention"]
    copy.fullAttentionInterval = 1
    copy.pleLayerIds = []
    if let denseTokens { copy.indexerBudget = max(args.indexerBudget, denseTokens) }
    return copy
}

/// `DARKBLOOM_QWEN4_MTP_DENSE_HISTORY=N` (2,048 ... 32,768, a multiple of 1,024): the draft
/// layer attends to its whole history up to N tokens instead of selecting 2,048 of them
/// past that length, which costs its passes 0.3 to 0.6 ms a step on an M5 Ultra; looking at
/// everything costs about 0.1. Drafts only: the target verifies every one. Off by default.
enum Qwen4ExpDraftHistory {
    static let denseTokens = tokens(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DENSE_HISTORY"])
    static func tokens(_ raw: String?) -> Int? {
        guard let value = raw.flatMap({ Int($0.trimmingCharacters(in: .whitespaces)) }),
            (2_048 ... 32_768).contains(value), value.isMultiple(of: 1_024)
        else { return nil }
        return value
    }

    /// Counts the requests of one pass of the draft layer whose history is past the 2,048
    /// tokens it would select from without the switch.
    static func count(_ cache: any CBv2AttendingLayerCache) {
        guard let denseTokens else { return }
        let ends = cache.rows.map(\.absoluteOffset).filter { $0 > 2_048 }
        let dense = ends.count { $0 <= denseTokens }
        if dense > 0 { CBv2WayCounts.took(.denseHistory, dense) }
        if dense < ends.count { CBv2WayCounts.took(.longHistory, ends.count - dense) }
    }
}

// MARK: - MTPModule

/// Fusion `Qwen4ExpMTPModule`: project embed and each residual stream,
/// add them, run one QSA decoder layer, mix for logits, keep residual.
final class Qwen4ExpMTPModule: Module {
    let hiddenSize: Int
    let hcCount: Int
    /// The draft's token embedding in one launch (`Qwen4ExpEmbedRows`).
    let embedRows = Qwen4ExpEmbedRows()
    /// Verified at load (`preCheckFinalHCFusion`): fuses `mlp_residual` into
    /// `hyperConnectionMixer` via `cbv2ForwardDeferred` + `Qwen4ExpHCFused`.
    private var finalHCResidualFused = false

    private enum FinalHCFuseMode { case off, auto, force }
    private static let finalHCFuseMode: FinalHCFuseMode = {
        let raw =
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_FUSE_FINAL_HC_RESIDUAL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if raw == "force" { return .force }
        if ["1", "true", "on", "yes", "auto", "race"].contains(raw) { return .auto }
        return .off
    }()

    @ModuleInfo(key: "pre_fc_norm_embedding") var preFcNormEmbedding: Qwen4ExpRMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var preFcNormHidden: Qwen4ExpRMSNorm
    @ModuleInfo(key: "fc_embedding") var fcEmbedding: Linear
    @ModuleInfo(key: "fc_hidden") var fcHidden: Linear
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4ExpGatedResidual

    init(_ args: Qwen4ExpTextConfiguration) throws {
        self.hiddenSize = args.hiddenSize
        self.hcCount = args.hcCount
        let hcHidden = args.hcCount * args.hiddenSize
        _preFcNormEmbedding.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps,
            simdGroups: Qwen4ExpRMSNormKernel.simdGroupsApplies(modelType: args.modelType))
        _preFcNormHidden.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcHidden, eps: args.rmsNormEps)
        _fcEmbedding.wrappedValue = Linear(args.hiddenSize, args.hiddenSize, bias: false)
        _fcHidden.wrappedValue = Linear(args.hiddenSize, args.hiddenSize, bias: false)
        let layerConfig = lightningMTPLayerConfiguration(args)
        let layerCount = max(1, args.mtpNumHiddenLayers)
        _layers.wrappedValue = try (0 ..< layerCount).map { _ in
            try Qwen4ExpDecoderLayer(
                layerConfig, layerIdx: 0, mmapPLE: false, fuseGateUp: true)
        }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(
            layerConfig, useCombine: false)
        super.init()
    }

    func fuseInputs(tokenEmbeddings: MLXArray, hiddenStates: MLXArray) -> MLXArray {
        let expectedWidth = hcCount * hiddenSize
        var hidden = hiddenStates
        if hidden.ndim == 4 {
            let prefix = Array(hidden.shape.dropLast(2))
            hidden = hidden.reshaped(prefix + [expectedWidth])
        }
        precondition(
            hidden.ndim == 3 && hidden.dim(-1) == expectedWidth,
            "Qwen4 Lightning MTP expects hidden shape [batch, tokens, hc_count * hidden_size]")
        if let fast = Qwen4ExpMTPFuseInputs.apply(
            self, tokenEmbeddings: tokenEmbeddings, hidden: hidden)
        {
            return fast
        }
        let projectedEmbedding = fcEmbedding(preFcNormEmbedding(tokenEmbeddings))
        let streams = preFcNormHidden(hidden).reshaped(
            hidden.dim(0), hidden.dim(1), hcCount, hiddenSize)
        let projectedHidden = fcHidden(streams)
        return (projectedEmbedding.expandedDimensions(axis: -2) + projectedHidden)
            .reshaped(hidden.shape)
    }

    func fuseInputs(tokenIds: MLXArray, embedTokens: Embedding, hiddenStates: MLXArray) -> MLXArray
    {
        let expectedWidth = hcCount * hiddenSize
        var hidden = hiddenStates
        if hidden.ndim == 4 {
            let prefix = Array(hidden.shape.dropLast(2))
            hidden = hidden.reshaped(prefix + [expectedWidth])
        }
        precondition(
            hidden.ndim == 3 && hidden.dim(-1) == expectedWidth,
            "Qwen4 Lightning MTP expects hidden shape [batch, tokens, hc_count * hidden_size]")
        if let fast = Qwen4ExpMTPFuseInputs.apply(
            self, tokenIds: tokenIds, embedTokens: embedTokens, hidden: hidden)
        {
            return fast
        }
        return fuseInputs(
            tokenEmbeddings: embedRows.apply(embedTokens, tokenIds) ?? embedTokens(tokenIds),
            hiddenStates: hidden)
    }

    static let selectRowBeforeMoEEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_SELECT_ROW_BEFORE_MOE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private func fusePendingFinalHC(
        branch: MLXArray, hyper: MLXArray, injection: MLXArray
    ) -> (mixed: MLXArray, residual: MLXArray)? {
        let m = hyperConnectionMixer
        if hyper.dim(0) > 1 {
            return Qwen4ExpFinalHCFused.applyRows(m, hyper, pending: (branch, injection))
                .map { ($0.mixed, $0.residual) }
        }
        guard let z = Qwen4ExpFinalHCFused.verifiedInject(for: m),
            let plan = Qwen4ExpHCFused.plan(
                hyper: hyper, norm: m.hcNorm, down: m.inputMixWeightDown, injection: z,
                up: m.inputMixWeightUp, hcCount: m.hcCount, hiddenSize: m.hiddenSize,
                foldedRows: false, wideSplit: m.wideSplit, actOnce: m.hcActOnce,
                fold: m.hcFold, foldRPT8: m.hcFoldRPT8),
            let out = Qwen4ExpHCFused.apply(
                plan, hyper: hyper, pending: (branch, injection), norm: m.hcNorm,
                down: m.inputMixWeightDown, injection: z)
        else { return nil }
        return (out.1, out.0)
    }

    @discardableResult
    func preCheckFinalHCFusion() -> Bool {
        finalHCResidualFused = false
        guard Self.finalHCFuseMode != .off, Device.defaultDevice().deviceType == .gpu,
            layers.count == 1, let layer = layers.first,
            Qwen4ExpFinalHCFused.verifiedInject(for: hyperConnectionMixer) != nil
        else { return false }
        let width = hcCount * hiddenSize
        var ok = true
        for (i, (tokens, scale)) in [(1, Float(0.7)), (2, 2.5), (4, 0.02)].enumerated() where ok {
            let h =
                (MLXRandom.normal(
                    [1, tokens, width], key: MLXRandom.key(UInt64(0x4D46_4800 + i * 3))) * scale)
                .asType(.bfloat16)
            let b =
                (MLXRandom.normal(
                    [1, tokens, hiddenSize], key: MLXRandom.key(UInt64(0x4D46_4801 + i * 3)))
                * scale).asType(.bfloat16)
            let j =
                (MLXRandom.normal(
                    [1, tokens, hcCount], key: MLXRandom.key(UInt64(0x4D46_4802 + i * 3))) * scale)
                .asType(.bfloat16)
            let rr = layer.materialize(.pending(branch: b, hyper: h, injection: j))
            let rm = hyperConnectionMixer.mix(rr)
            guard let c = fusePendingFinalHC(branch: b, hyper: h, injection: j) else {
                ok = false
                break
            }
            eval(rr, rm, c.residual, c.mixed)
            ok =
                all(rr.view(dtype: .uint16) .== c.residual.view(dtype: .uint16)).item(Bool.self)
                && all(rm.view(dtype: .uint16) .== c.mixed.view(dtype: .uint16)).item(Bool.self)
        }
        var won = false
        if ok {
            if Self.finalHCFuseMode == .force {
                won = true
            } else {
                var hs = [MLXArray]()
                var bs = [MLXArray]()
                var js = [MLXArray]()
                for i in 0 ..< 3 {
                    hs.append(
                        MLXRandom.normal(
                            [1, 1, width], key: MLXRandom.key(UInt64(0x4D46_4900 + i * 3))
                        ).asType(.bfloat16))
                    bs.append(
                        MLXRandom.normal(
                            [1, 1, hiddenSize], key: MLXRandom.key(UInt64(0x4D46_4901 + i * 3))
                        ).asType(.bfloat16))
                    js.append(
                        MLXRandom.normal(
                            [1, 1, hcCount], key: MLXRandom.key(UInt64(0x4D46_4902 + i * 3))
                        ).asType(.bfloat16))
                }
                eval(hs + bs + js)
                won =
                    (try? Qwen4ExpKernelChoice.preferAlternative(
                        "mtp fuse mlp_residual+final_hc T=1", outputs: 2
                    ) { alt, i in
                        if alt,
                            let f = self.fusePendingFinalHC(
                                branch: bs[i], hyper: hs[i], injection: js[i])
                        {
                            return [f.mixed, f.residual]
                        }
                        let r = layer.materialize(
                            .pending(branch: bs[i], hyper: hs[i], injection: js[i]))
                        return [self.hyperConnectionMixer.mix(r), r]
                    }) ?? false
            }
            finalHCResidualFused = won
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-mtp-final-hc] load-time self-check: \(ok ? "ok (active=\(won))" : "mismatched (off)")\n"
                    .utf8))
        return ok
    }

    /// Separate load-time gate for the real assistant's mixer, router,
    /// expert weights and final mixer. Use fabricated post-attention inputs,
    /// never a second attention pass or a live cache.
    private(set) var earlyCohortQualified = false

    func qualifyEarlyCohort(_ text: Qwen4ExpTextConfiguration) {
        earlyCohortQualified = false
        guard CBv2ThreeRowPrefold.enabled, Self.selectRowBeforeMoEEnabled,
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpThreePairHead.matches(
                text, gpu: Qwen4ExpInexactOptIn.gpuName, arch: GPU.deviceInfo().architecture),
            hcCount == 4, hiddenSize == 2048, layers.count == 1, let layer = layers.first,
            layer.exactMultirow, layer.ple == nil, layer.selfAttn != nil,
            !Qwen4ExpMultirow.moePerRowEnabled,
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_ROUTER"] != "0",
            Qwen4ExpStageRepeat.spec == nil, Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil,
            !Qwen4ExpDecodeProfile.evaluatingHooksArmed
        else { return }
        var checkedMasks = 0
        let passed: Bool? = try? withError { fault -> Bool in
            let inputIDs = MLXArray.zeros([3, 2], dtype: .int32)
            for mask in 0 ..< 8 {
                let rows = MLXArray((0 ..< 3).map { Int32((mask >> $0) & 1) })
                let index = rows.reshaped([3, 1, 1])
                func sample(_ d: Int, _ salt: Int) -> MLXArray {
                    let seed = UInt64(0x4233_0000 + 8 * mask + salt)
                    return MLXRandom.normal([3, 2, d], key: MLXRandom.key(seed)).asType(.bfloat16)
                }
                let hyper = sample(8192, 1)
                let branch = sample(2048, 2)
                let injection = sample(4, 3)
                let prepared = Qwen4ExpDecoderLayer.PreparedInput(
                    mixer: (hyper, branch, injection), projection: nil)
                func run(_ selected: MLXArray?) -> (MLXArray, MLXArray) {
                    let pending = layer.cbv2ForwardDeferred(
                        .hidden(hyper), inputIds: inputIDs, modelLayerIndex: 0,
                        attentionCache: nil, recurrentState: [], positionIds: nil,
                        cohortOutputRows: selected, preparedInput: prepared, attentionBranch: branch
                    )
                    if finalHCResidualFused,
                        case .pending(let b, let h, let j) = pending,
                        let result = fusePendingFinalHC(branch: b, hyper: h, injection: j)
                    {
                        return (result.mixed, result.residual)
                    }
                    let residual = layer.materialize(pending)
                    return (hyperConnectionMixer.mix(residual), residual)
                }
                let allRows = run(nil)
                let picked = run(rows)
                try fault.check()
                guard allRows.0.shape == [3, 2, 2048], allRows.1.shape == [3, 2, 8192],
                    picked.0.shape == [3, 1, 2048], picked.1.shape == [3, 1, 8192],
                    [allRows.0, allRows.1, picked.0, picked.1].allSatisfy({ $0.dtype == .bfloat16 })
                else { return false }
                let checks = [
                    all(
                        takeAlong(allRows.0, index, axis: 1).view(dtype: .uint16)
                            .== picked.0.view(dtype: .uint16)),
                    all(
                        takeAlong(allRows.1, index, axis: 1).view(dtype: .uint16)
                            .== picked.1.view(dtype: .uint16)),
                ]
                try checkedEval(checks)
                try fault.check()
                guard checks.allSatisfy({ $0.item(Bool.self) }) else { return false }
                checkedMasks += 1
            }
            return true
        }
        earlyCohortQualified = passed == true && checkedMasks == 8
        let result = earlyCohortQualified ? "PASS" : "FAIL use-parent"
        FileHandle.standardError.write(
            Data("QWEN4_B3_EARLY_CHECK_V1 masks=\(checkedMasks) \(result)\n".utf8))
    }

    /// Keep the two attention positions of each request. Only the accepted
    /// position flows through o_proj, the MLP mixer, experts and final HC.
    fileprivate func projectTrio(
        hidden: MLXArray, tokens: MLXArray, embedTokens: Embedding,
        bank: CBv2LayerCache, accepted: MLXArray
    ) -> (mixed: MLXArray, residual: MLXArray, picked: Bool) {
        let choice = Qwen4TrioProjection(accepted: accepted)
        let layer = layers[0]
        Qwen4ExpDraftHistory.count(bank)
        let input = fuseInputs(tokenIds: tokens, embedTokens: embedTokens, hiddenStates: hidden)
        // runLayer only handles B1. Use the parent's B3 offset handling.
        if Qwen4ExpMTPFullSeqSDPA.modeEnabled { Qwen4ExpMTPFullSeqSDPA.syncOffset(bank) }
        let tail = layer.cbv2ForwardDeferred(
            .hidden(input), inputIds: tokens, modelLayerIndex: 0, attentionCache: bank,
            recurrentState: [], positionIds: nil, trioProjection: choice)
        let result: (mixed: MLXArray, residual: MLXArray)
        if finalHCResidualFused, case .pending(let b, let h, let j) = tail,
            let fused = fusePendingFinalHC(branch: b, hyper: h, injection: j)
        {
            result = fused
        } else {
            let residual = layer.materialize(tail)
            result = (hyperConnectionMixer.mix(residual), residual)
        }
        if choice.projected { return (result.mixed, result.residual, true) }
        return (choice.selected(result.mixed), choice.selected(result.residual), false)
    }

    func forwardResidual(
        hidden: MLXArray, nextTokenIds: MLXArray, embedTokens: Embedding,
        cache: [any CBv2AttendingLayerCache], selectOutputRow: MLXArray? = nil,
        cohortOutputRows: MLXArray? = nil, deferCopyQuery: Bool = false
    ) -> MLXArray {
        var residual = Qwen4ExpDecodeProfile.stage("embed+mask") {
            fuseInputs(tokenIds: nextTokenIds, embedTokens: embedTokens, hiddenStates: hidden)
        }
        precondition(cache.count == layers.count, "Qwen4 Lightning MTP cache count mismatch")
        if let bank = cache.first { Qwen4ExpDraftHistory.count(bank) }
        if Qwen4ExpMTPFullSeqSDPA.modeEnabled {
            for lc in cache { Qwen4ExpMTPFullSeqSDPA.syncOffset(lc) }
        }
        let canSelectEarly =
            Self.selectRowBeforeMoEEnabled && selectOutputRow != nil
            && layers.count == 1 && residual.dim(0) == 1 && residual.dim(1) > 1
            && Qwen4ExpStageRepeat.spec == nil && Qwen4ExpDecodeProfile.dumpDirectory == nil
            && Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        for (layer, layerCache) in zip(layers, cache) {
            residual = layer.cbv2Forward(
                residual, inputIds: nextTokenIds, modelLayerIndex: 0, attentionCache: layerCache,
                recurrentState: [], positionIds: nil,
                selectOutputRow: canSelectEarly ? selectOutputRow : nil,
                cohortOutputRows: cohortOutputRows,
                deferCopyQuery: canSelectEarly && deferCopyQuery)
        }
        if let row = selectOutputRow, !canSelectEarly { residual = take(residual, row, axis: 1) }
        return residual
    }

    func forwardMixedAndResidual(
        hidden: MLXArray, nextTokenIds: MLXArray, embedTokens: Embedding,
        cache: [any CBv2AttendingLayerCache], selectOutputRow: MLXArray? = nil,
        cohortOutputRows: MLXArray? = nil, deferCopyQuery: Bool = false,
        isSpeculativeDraft: Bool = false
    ) -> (mixed: MLXArray, residual: MLXArray) {
        if finalHCResidualFused || Qwen4ExpMTPFullSeqSDPA.modeEnabled,
            layers.count == 1, let layer = layers.first,
            layer.ple == nil || !Qwen4ExpMTPFullSeqSDPA.modeEnabled,
            Qwen4ExpStageRepeat.spec == nil, Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        {
            precondition(cache.count == 1, "Qwen4 Lightning MTP cache count mismatch")
            let input = Qwen4ExpDecodeProfile.stage("embed+mask") {
                fuseInputs(tokenIds: nextTokenIds, embedTokens: embedTokens, hiddenStates: hidden)
            }
            let canSelectEarly =
                Self.selectRowBeforeMoEEnabled && selectOutputRow != nil
                && input.dim(0) == 1 && input.dim(1) > 1
            if selectOutputRow == nil || canSelectEarly {
                let direct =
                    (Qwen4ExpMTPFullSeqSDPA.modeEnabled && !deferCopyQuery
                        && !Qwen4ExpPrimeQueryFree.active)
                    ? Qwen4ExpMTPFullSeqSDPA.runLayer(
                        layer, input: input, cache: cache[0],
                        selectOutputRow: canSelectEarly ? selectOutputRow : nil,
                        skipIndexer: isSpeculativeDraft)
                    : nil
                if direct == nil, Qwen4ExpMTPFullSeqSDPA.modeEnabled {
                    Qwen4ExpMTPFullSeqSDPA.syncOffset(cache[0])
                }
                if finalHCResidualFused || direct != nil {
                    Qwen4ExpDraftHistory.count(cache[0])
                    let deferred = layer.cbv2ForwardDeferred(
                        .hidden(input), inputIds: nextTokenIds, modelLayerIndex: 0,
                        attentionCache: cache[0], recurrentState: [], positionIds: nil,
                        selectOutputRow: canSelectEarly ? selectOutputRow : nil,
                        cohortOutputRows: cohortOutputRows,
                        deferCopyQuery: canSelectEarly && deferCopyQuery,
                        preparedInput: direct?.prepared, attentionBranch: direct?.branch)
                    if finalHCResidualFused,
                        case .pending(let b, let h, let j) = deferred,
                        let fused = fusePendingFinalHC(branch: b, hyper: h, injection: j)
                    {
                        return fused
                    }
                    let residual = layer.materialize(deferred)
                    return (
                        Qwen4ExpDecodeProfile.stage("final_hc") {
                            hyperConnectionMixer.mix(residual)
                        }, residual
                    )
                }
            }
        }
        let residual = forwardResidual(
            hidden: hidden, nextTokenIds: nextTokenIds, embedTokens: embedTokens, cache: cache,
            selectOutputRow: selectOutputRow, cohortOutputRows: cohortOutputRows,
            deferCopyQuery: deferCopyQuery)
        return (
            Qwen4ExpDecodeProfile.stage("final_hc") { hyperConnectionMixer.mix(residual) }, residual
        )
    }

    func callAsFunction(
        hidden: MLXArray,
        nextTokenIds: MLXArray,
        embedTokens: Embedding,
        cache: [any CBv2AttendingLayerCache]
    ) -> (mixed: MLXArray, residual: MLXArray) {
        forwardMixedAndResidual(
            hidden: hidden, nextTokenIds: nextTokenIds, embedTokens: embedTokens, cache: cache)
    }
}

// MARK: - Artifact-scoped assistant

public final class Qwen4ExpInlineMTPAssistant: Module, @unchecked Sendable {
    static let cacheAllocationStep = 256
    /// `DARKBLOOM_QWEN4_MTP_HISTORY_IN_TURN=1`: the head's K/V rows are kept twice and appended to
    /// in turn (`CBv2FullSequenceKV.appendsInTurn`); `stateAllocationSpecs` prices two copies
    /// either way.
    private static let historyInTurn =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_HISTORY_IN_TURN"] == "1"
    /// Tests only (nil: the process's setting).
    nonisolated(unsafe) static var historyInTurnForTesting: Bool?
    static var appendsHistoryInTurn: Bool { historyInTurnForTesting ?? historyInTurn }

    private let mtp: Qwen4ExpMTPModule
    private let target: Qwen4ExpTextModel
    // Assigned once by the loader before publication.
    private var accept3: CBv2ParallelArgMax.Accept3?
    /// The draft settings of this head, assigned once by the loader before anything reads them.
    private(set) var draftSettings = Qwen4ExpInlineMTPAssistant.processDraftSettings

    static let processDraftSettings = Qwen4ExpDrafter.Settings(
        estimatesNextState: Qwen4ExpMTPNextState.strength != nil,
        secondDraftFloors: secondDraftFloors, thirdDraftFloors: thirdDraftFloors)

    private func takeSettings(of drafter: Qwen4ExpDrafter) {
        draftSettings = drafter.settings(
            process: Self.processDraftSettings,
            environment: ProcessInfo.processInfo.environment,
            readsCohortDepth: Self.readsCohortDepth)
        let floors = (draftSettings.secondDraftFloors ?? []).map { $0.map { "\($0)" } ?? "off" }
        let nextState = draftSettings.estimatesNextState ? "estimated" : "its own"
        let second = floors.isEmpty ? "off" : "from " + floors.joined(separator: ", ")
        let line =
            "[qwen4-drafter] \(drafter.rawValue) head: next state \(nextState), second draft for several requests \(second)\n"
        FileHandle.standardError.write(Data(line.utf8))
    }
    /// The draft-only low-bit head rows (`draftHeadBits`) and whether making
    /// them was refused; guarded by `draftHeadLock`.
    private final class DraftHeadStorage: @unchecked Sendable {
        var rows: DraftHeadRows?
        var refused = false
    }
    private let draftHeadStorage = DraftHeadStorage()
    private let draftHeadLock = NSLock()
    // One decision for this loaded assistant. Never reuse a result from
    // another model, device or process. No request state participates.
    private var trioProjectionReady = false
    private var coldTrioReady = false
    private var parallelTrioReady = false

    private func prepareTrioDrafts() {
        let e = Qwen4ExpEnvironment.snapshot
        guard e[Qwen4TrioProjection.coldKey] == "1" || e[Qwen4TrioProjection.parallelKey] == "1",
            Device.defaultDevice().deviceType == .gpu, target.model.exactMultirow,
            commitsAcceptedPrefixPerRow, Self.cohortDrafts, !Self.forceDoubleForward,
            Self.shortlistSize == nil, !skipColdPromptReplay,
            primeTokenLimit == Self.qwen4MoEPrimeTokens, mtp.layers.count == 1,
            mtp.layers[0].exactMultirow, mtp.layers[0].selfAttn?.batchedQSAEnabled == true,
            !mtp.layers[0].isLinear, !mtp.layers[0].hasPLE,
            installedVerificationMode != .serialTarget,
            (maximumSpeculativeBatch ?? 1) >= 3, cohortMaximumDraftRows == 5,
            cohortMaximumDraftDepth(decodeRows: 3) == 1,
            Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens) == .bfloat16,
            Qwen4TrioProjection.allowsTrioDrafts(
                target.configuration, environment: e, gpu: Qwen4ExpInexactOptIn.gpuName,
                arch: GPU.deviceInfo().architecture)
        else { return }
        coldTrioReady = e[Qwen4TrioProjection.coldKey] == "1"
        parallelTrioReady = Self.draftPickEnabled && e[Qwen4TrioProjection.parallelKey] == "1"
    }

    // A cold prompt can retain exactly the bound before the first carry.
    // The carry displaces one pair. That pair is still owned by the round
    // for discard. Only finalizeRound may advance the logical base.
    private func coldTrioHistory(_ states: [RequestState], width: Int) -> Bool {
        var enabled = coldTrioReady
        #if DEBUG
        if let override = prefoldStorage.coldForTesting { enabled = override }
        #endif
        guard enabled, states.count == 3, width == 2, !skipColdPromptReplay,
            primeTokenLimit > 1, primeTokenLimit < Int.max
        else { return false }
        for state in states {
            guard state.roundSkippedColdInputCount == 1, state.roundBaseOffset == 0,
                state.roundValidHistoryOffset == primeTokenLimit,
                state.cacheOffset == primeTokenLimit,
                state.roundDraftSteps == 1, state.roundCopy.isEmpty, !state.roundStepCopied,
                state.primedPrompt == nil, state.heldPrefold == nil,
                state.targetHiddenFrontier == nil, state.backlogTokens.isEmpty,
                state.backlogHidden.isEmpty,
                state.logicalInputBase > 0, state.logicalInputBase < Int.max - primeTokenLimit - 2,
                state.roundTrustedHidden.count == state.roundTrustedTokens.count,
                state.roundTrustedTokens.last?.shape == [1, 1]
            else { return false }
            var remaining = primeTokenLimit + 1
            for (tokens, hidden) in zip(state.roundTrustedTokens, state.roundTrustedHidden) {
                guard tokens.ndim == 2, tokens.dim(0) == 1, hidden.ndim == 3,
                    hidden.dim(0) == 1, tokens.dim(1) == hidden.dim(1),
                    hidden.dim(2) == target.configuration.hcCount * target.configuration.hiddenSize,
                    tokens.dim(1) > 0, tokens.dim(1) <= remaining
                else { return false }
                remaining -= tokens.dim(1)
            }
            guard remaining == 0 else { return false }
        }
        return true
    }

    private func prepareTrioProjection(artifact: Qwen4ExpTextConfiguration) {
        let e = Qwen4ExpEnvironment.snapshot
        guard e[Qwen4TrioProjection.key] == "1" else { return }
        func deny(_ reason: String) {
            let line = "[qwen4-trio-projection-v1] load=ineligible reason=\(reason)\n"
            try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
        }
        guard Device.defaultDevice().deviceType == .gpu else { return deny("device") }
        let gpu = Qwen4ExpInexactOptIn.gpuName
        let arch = GPU.deviceInfo().architecture
        guard gpu == "Apple M5 Ultra", arch == "applegpu_g17d" else { return deny("chip") }
        guard
            Qwen4TrioProjection.requested(
                target.configuration, environment: e, gpu: gpu, arch: arch)
        else { return deny("configuration") }
        guard artifact.modelType == "qwen4_moe" || artifact.modelType == "qwen4_moe_text"
        else { return deny("assistant_type") }
        guard target.model.exactMultirow, commitsAcceptedPrefixPerRow, Self.cohortDrafts,
            (maximumSpeculativeBatch ?? 1) >= 3, installedVerificationMode != .serialTarget,
            cohortMaximumDraftRows == 5, cohortMaximumDraftDepth(decodeRows: 3) == 1
        else { return deny("cohort") }
        guard Qwen4ExpMTPModule.selectRowBeforeMoEEnabled, !Self.forceDoubleForward,
            Self.shortlistSize == nil,
            prefoldStorage.forTesting
                ?? Self.resolvedPrefold(
                    modelType: target.configuration.modelType, override: Self.prefoldOverride)
        else { return deny("prefold") }
        guard mtp.layers.count == 1, mtp.layers[0].exactMultirow,
            mtp.layers[0].selfAttn?.batchedQSAEnabled == true,
            !mtp.layers[0].isLinear, !mtp.layers[0].hasPLE
        else { return deny("assistant_multirow") }
        guard Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens) == .bfloat16,
            Qwen4ExpStageRepeat.spec == nil, Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpDecodeProfile.dumpStagesPosition == nil,
            !Qwen4ExpDecodeProfile.evaluatingHooksArmed
        else { return deny("activation_or_profile") }
        trioProjectionReady =
            (try? withError { fault in
                let ok = try self.checkTrioProjection()
                try fault.check()
                return ok
            }) == true
        let status = trioProjectionReady ? "passed" : "failed"
        let line = "[qwen4-trio-projection-v1] load=\(status)\n"
        try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
    }

    // Exercise the loaded assistant with its selected final-HC path.
    // Compare the kept vectors and *all* live K/V positions on independent
    // cache banks, with unequal initial offsets and all eight D1 masks.
    private func checkTrioProjection() throws -> Bool {
        // All masks on short histories. Then straddle the sparse boundary
        // and repeat all masks once every history exceeds the index budget.
        guard try checkTrioProjection(prefixes: [16, 18, 20], sparse: false)
        else { return false }
        // At 2047, row 1 accepts both under mask 6 and row 0 keeps one
        // under mask 4. Exercise both outcomes before the second pass.
        return try checkTrioProjection(prefixes: [2040, 2042, 2048], sparse: true)
    }

    private func checkTrioProjection(prefixes: [Int], sparse: Bool) throws -> Bool {
        let c = target.configuration
        let kind = CBv2LayerKind(
            attention: .full, headDim: c.headDim, kvHeads: c.kvHeads,
            queryHeads: c.attentionHeads, modelLayerIndex: 0)
        let embedding = target.model.embedTokens
        func makeBank() throws -> CBv2LayerCache {
            var rows = [CBv2FullSequenceKV]()
            for r in 0 ..< 3 {
                let n = prefixes[r]
                let row = CBv2FullSequenceKV(
                    promptLength: n, maxLength: n + 64, kvHeads: c.kvHeads,
                    headDim: c.headDim, growthStep: 64)
                let cache = CBv2LayerCache(layerIndex: 0, kind: kind, rows: [row])
                for start in stride(from: 0, to: n, by: 128) {
                    let length = min(n - start, 128)
                    let seed = UInt64(0x4120_0000 + 8192 * r + start)
                    let input = MLXRandom.normal(
                        [1, length, 8192], key: MLXRandom.key(seed)
                    ).asType(.bfloat16)
                    let ids = (0 ..< length).map { Int32(1 + 4096 * r + start + $0) }
                    let prime = mtp(
                        hidden: input, nextTokenIds: MLXArray(ids).reshaped([1, length]),
                        embedTokens: embedding, cache: [cache])
                    try checkedEval([prime.mixed, prime.residual])
                    if Qwen4ExpMTPFullSeqSDPA.modeEnabled {
                        Qwen4ExpMTPFullSeqSDPA.syncOffset(cache)
                    }
                }
                CBv2Qwen4IndexerBind.harvest(cache, into: row)
                rows.append(row)
            }
            return CBv2LayerCache(layerIndex: 0, kind: kind, rows: rows)
        }
        let parent = try makeBank()
        let candidate = try makeBank()
        var frontiers = prefixes
        let masks = [0, 5, 2, 1, 6, 4, 3, 7]
        let steps = sparse ? masks + masks : masks
        for (step, mask) in steps.enumerated() {
            // A missing dense history cannot seed a sparse verify. Validate
            // priming as well as each restored frontier before attention.
            for bank in [parent, candidate] {
                for r in 0 ..< 3 {
                    guard let row = bank.rows[r] as? CBv2FullSequenceKV,
                        row.absoluteOffset == frontiers[r],
                        try row.snapshotQwen4Indexer().tokenCount == frontiers[r]
                    else { return false }
                }
            }
            if step == masks.count, !frontiers.allSatisfy({ $0 > c.indexerBudget }) {
                return false
            }
            let hidden = MLXRandom.normal(
                [3, 2, 8192], key: MLXRandom.key(UInt64(0xE412_0000 + step))
            ).asType(.bfloat16)
            let tokens = MLXArray([Int32(17), 31, 43, 53, 71, 83]).reshaped([3, 2])
            let ids: [Int32] = [17, 43, 71]
            let drafts = (0 ..< 3).map { (mask & (1 << $0)) == 0 ? Int32(7) : ids[$0] }
            let accepted = Self.acceptedDrafts(
                draftTokens: MLXArray(drafts).reshaped([3, 1]), targetTokens: tokens)
            try checkedEval([accepted])
            let expected = (0 ..< 3).map { Int32((mask >> $0) & 1) }
            guard accepted.asArray(Int32.self) == expected else { return false }
            let index = accepted.reshaped([3, 1, 1])
            let ref = mtp(
                hidden: hidden, nextTokenIds: tokens, embedTokens: embedding, cache: [parent])
            let alt = mtp.projectTrio(
                hidden: hidden, tokens: tokens, embedTokens: embedding,
                bank: candidate, accepted: accepted)
            guard alt.picked, alt.mixed.dtype == .bfloat16, alt.residual.dtype == .bfloat16,
                alt.mixed.shape == [3, 1, 2048], alt.residual.shape == [3, 1, 8192]
            else { return false }
            var lhs = [
                takeAlong(ref.mixed, index, axis: 1), takeAlong(ref.residual, index, axis: 1),
            ]
            var rhs = [alt.mixed, alt.residual]
            var expectedLive: [[MLXArray]] = []
            for r in 0 ..< 3 {
                guard let a = parent.rows[r] as? CBv2FullSequenceKV,
                    let b = candidate.rows[r] as? CBv2FullSequenceKV
                else { return false }
                let ak = a.snapshot()
                let bk = b.snapshot()
                guard ak.offset == frontiers[r] + 2, bk.offset == ak.offset,
                    ak.keys.dtype == .bfloat16, ak.values.dtype == .bfloat16
                else { return false }
                let keep = frontiers[r] + 1 + ((mask >> r) & 1)
                expectedLive.append([
                    ak.keys[.ellipsis, ..<keep, 0...], ak.values[.ellipsis, ..<keep, 0...],
                ])
                lhs.append(contentsOf: [ak.keys, ak.values])
                rhs.append(contentsOf: [bk.keys, bk.values])
            }
            guard try Qwen4ExpExpertFront.matches(lhs, rhs) else { return false }
            // Commit independently and exercise the rejected tail on the next
            // attention call. Use the assistant's actual per-request rollback.
            let next = (0 ..< 3).map { frontiers[$0] + 1 + ((mask >> $0) & 1) }
            for bank in [parent, candidate] {
                let owners = bank.rows
                bank.setRows([])
                for (r, row) in owners.enumerated() {
                    let layer = CBv2LayerCache(layerIndex: 0, kind: kind, rows: [row])
                    guard CBv2Qwen4IndexerBind.restore(layer, from: row) else { return false }
                    layer.setRows(layer.rows)
                    let scratch = RequestState(
                        owner: ObjectIdentifier(self), caches: [layer],
                        coldPromptReplayEligible: false)
                    guard scratch.cacheOffset == frontiers[r] + 2,
                        row.absoluteOffset == scratch.cacheOffset, next[r] <= scratch.cacheOffset
                    else { return false }
                    trim(state: scratch, to: next[r])
                    guard scratch.cacheOffset == next[r], row.absoluteOffset == next[r]
                    else { return false }
                    CBv2Qwen4IndexerBind.harvest(layer, into: row)
                }
                bank.setRows(owners)
            }
            for r in 0 ..< 3 {
                guard let a = parent.rows[r] as? CBv2FullSequenceKV,
                    let b = candidate.rows[r] as? CBv2FullSequenceKV
                else { return false }
                let ak = a.snapshot()
                let bk = b.snapshot()
                let ai = try a.snapshotQwen4Indexer()
                let bi = try b.snapshotQwen4Indexer()
                guard ak.offset == next[r], bk.offset == next[r],
                    ai.tokenCount == next[r], bi.tokenCount == next[r],
                    ai.pooledIndexBlocks == bi.pooledIndexBlocks,
                    try Qwen4ExpExpertFront.matches(expectedLive[r], [ak.keys, ak.values]),
                    try Qwen4ExpExpertFront.matches(expectedLive[r], [bk.keys, bk.values]),
                    try Qwen4ExpExpertFront.matches(ai.arrays, bi.arrays)
                else { return false }
            }
            frontiers = next
        }
        return true
    }
    /// Tests: this assistant's prefold choice (nil: `resolvedPrefold`).
    final class PrefoldStorage: @unchecked Sendable {
        var forTesting: Bool?
        var secondDraftFirstForTesting: Bool?
        #if DEBUG
        var coldForTesting: Bool?
        #endif
    }
    let prefoldStorage = PrefoldStorage()
    /// Tests: this assistant's step-history choices (nil: the resolved
    /// switches, `resolvedStepCompact` / `resolvedStepHistoryStorage`).
    final class StepHistoryStorage: @unchecked Sendable {
        var compactForTesting: Bool?
        var storageForTesting: Bool?
    }
    let stepHistoryStorage = StepHistoryStorage()
    /// Witness only: this assistant's history-maintenance calls.
    final class HistoryMaintenanceWitness: @unchecked Sendable {
        private let lock = NSLock()
        private var calls = 0
        private var compactions = 0
        private var maxTrailingViews = 0
        func record(trailingViews: Int, compacted: Bool) {
            lock.withLock {
                calls += 1
                if compacted { compactions += 1 }
                maxTrailingViews = max(maxTrailingViews, trailingViews)
            }
        }
        /// Calls, compactions, and the most trailing views a call found.
        var snapshot: (calls: Int, compactions: Int, maxTrailingViews: Int) {
            lock.withLock { (calls, compactions, maxTrailingViews) }
        }
    }
    let historyMaintenanceWitness = HistoryMaintenanceWitness()
    private let installedVerificationMode: CBv2MTPVerificationMode
    private let primeChunkTokens: Int
    /// Newest trusted pairs a cold head replays (0 = whole history).
    let primeTokenLimit: Int
    let checkpointPolicy: Qwen4CheckpointPolicy
    private let skipColdPromptReplay: Bool
    let skipUnprimedRestoredReplay: Bool

    public let blockSize: Int
    public var targetIdentity: ObjectIdentifier { ObjectIdentifier(target) }

    var prefixCheckpointGeometry:
        (width: Int, dtype: DType, vocabulary: Int, maximumLength: Int, verification: String)
    {
        (
            target.configuration.hcCount * target.configuration.hiddenSize,
            Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens),
            target.vocabularySize, target.configuration.maxPositionEmbeddings,
            installedVerificationMode.rawValue
        )
    }

    init(
        configuration: Qwen4ExpTextConfiguration,
        blockSize: Int,
        target: Qwen4ExpTextModel,
        verificationMode: CBv2MTPVerificationMode?,
        primeChunkTokens: Int? = nil,
        skipColdPromptReplay: Bool? = nil,
        primeTokenLimit: Int? = nil,
        checkpointGPU: String = Qwen4ExpInexactOptIn.gpuName,
        checkpointEnvironment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) throws {
        precondition(
            Self.maximumChainedDraftTokens <= CBv2MTPConfig.testedMaxDraftTokens,
            "Qwen4 Lightning draft depth exceeds CBv2's verified rectangle")
        self.mtp = try Qwen4ExpMTPModule(configuration)
        self.blockSize = blockSize
        self.target = target
        let policy = Qwen4CheckpointPolicy(
            modelType: target.configuration.modelType, gpu: checkpointGPU,
            environment: checkpointEnvironment)
        self.checkpointPolicy = policy
        self.primeTokenLimit = max(
            0,
            primeTokenLimit
                ?? Self.resolvedPrimeTokens(
                    modelType: target.configuration.modelType,
                    override: Self.primeTokensOverride, shortPrime: policy.shortPrime))
        self.primeChunkTokens = Qwen4ExpMTPPriming.validatedChunkTokens(
            primeChunkTokens ?? Qwen4ExpMTPPriming.environmentChunkTokens())
        let replayPolicy =
            skipColdPromptReplay.map {
                $0 ? Qwen4ExpMTPPriming.ReplayPolicy.coldOnly : .full
            }
            ?? Qwen4ExpMTPPriming.replayPolicy(
                defaultPolicy: Qwen4ExpMTPPriming.defaultReplayPolicy(target.configuration))
        self.skipColdPromptReplay = replayPolicy != .full
        self.skipUnprimedRestoredReplay = replayPolicy == .unprimed
        self.installedVerificationMode = Self.resolvedVerificationMode(
            requested: verificationMode,
            forceSerialEnvironment: Self.forceSerialVerification)
        super.init()
    }

    static func resolvedVerificationMode(
        requested: CBv2MTPVerificationMode?, forceSerialEnvironment: Bool
    ) -> CBv2MTPVerificationMode {
        if forceSerialEnvironment { return .serialTarget }
        return requested ?? .rectangular
    }

    public func makeCache() -> [any KVCache] {
        mtp.layers.enumerated().map { index, _ in
            let kind = CBv2LayerKind(
                attention: .full,
                headDim: target.configuration.headDim,
                kvHeads: target.configuration.kvHeads,
                queryHeads: target.configuration.attentionHeads,
                modelLayerIndex: 0,
                extraStorageBytesPerToken: Qwen4ExpPrefillMemory.qsaSidecarBytesPerToken(
                    indexerHeadDim: target.configuration.indexerHeadDim,
                    compressRatio: target.configuration.indexerCompressRatio))
            let row = CBv2FullSequenceKV(
                promptLength: 0,
                maxLength: target.configuration.maxPositionEmbeddings,
                kvHeads: target.configuration.kvHeads,
                headDim: target.configuration.headDim,
                growthStep: compactsHistory ? Self.cacheAllocationStep : nil)
            row.appendsInTurn = Self.appendsHistoryInTurn
            return CBv2LayerCache(layerIndex: index, kind: kind, rows: [row])
        }
    }

    public func forward(
        hidden: MLXArray,
        tokens: MLXArray,
        cache: [any KVCache]
    ) -> (logits: MLXArray, hidden: MLXArray) {
        let output = moduleForward(hidden: hidden, tokens: tokens, cache: cache)
        return (headLogits(output.mixed), output.residual)
    }

    func headLogits(_ mixed: MLXArray) -> MLXArray {
        // Draft rows see the target's reserved-token mask, so a draft never
        // proposes a token the verifier can't sample.
        if target.configuration.tieWordEmbeddings {
            return target.maskReserved(target.model.embedTokens.asLinear(mixed))
        }
        return target.maskReserved(target.lmHead!(mixed))
    }

    func moduleForwardLast(
        hidden: MLXArray,
        tokens: MLXArray,
        cache: [any KVCache],
        isSpeculativeDraft: Bool = false
    ) -> (mixed: MLXArray, residual: MLXArray) {
        let selectLast: MLXArray? =
            hidden.dim(0) == 1 && hidden.dim(1) > 1
            ? MLXArray([Int32(hidden.dim(1) - 1)]) : nil
        if hidden.dim(0) == 1 {
            return mtp.forwardMixedAndResidual(
                hidden: hidden,
                nextTokenIds: tokens,
                embedTokens: target.model.embedTokens,
                cache: attendingCaches(cache),
                selectOutputRow: selectLast,
                isSpeculativeDraft: isSpeculativeDraft)
        }
        let residual = mtp.forwardResidual(
            hidden: hidden,
            nextTokenIds: tokens,
            embedTokens: target.model.embedTokens,
            cache: attendingCaches(cache),
            selectOutputRow: selectLast)
        let lastResidual =
            residual.dim(1) == 1
            ? residual : residual[0..., (residual.dim(1) - 1)..., 0...]
        let lastMixed = Qwen4ExpDecodeProfile.stage("final_hc") {
            mtp.hyperConnectionMixer.mix(lastResidual)
        }
        return (lastMixed, lastResidual)
    }

    func moduleForward(
        hidden: MLXArray,
        tokens: MLXArray,
        cache: [any KVCache]
    ) -> (mixed: MLXArray, residual: MLXArray) {
        mtp(
            hidden: hidden,
            nextTokenIds: tokens,
            embedTokens: target.model.embedTokens,
            cache: attendingCaches(cache))
    }

    func shortlistLogits(hidden: MLXArray, ids: MLXArray) -> MLXArray {
        if target.configuration.tieWordEmbeddings {
            let embed = target.model.embedTokens
            if let quantized = embed as? QuantizedEmbedding {
                return quantizedMM(
                    hidden, quantized.weight[ids],
                    scales: quantized.scales[ids],
                    biases: quantized.biases.map { $0[ids] },
                    transpose: true,
                    groupSize: quantized.groupSize, bits: quantized.bits,
                    mode: quantized.mode)
            }
            return matmul(hidden, embed.weight[ids].transposed(1, 0))
        }
        let head = target.lmHead!
        if let quantized = head as? QuantizedLinear {
            var logits = quantizedMM(
                hidden, quantized.weight[ids],
                scales: quantized.scales[ids],
                biases: quantized.biases.map { $0[ids] },
                transpose: true,
                groupSize: quantized.groupSize, bits: quantized.bits,
                mode: quantized.mode)
            if let bias = quantized.bias { logits = logits + bias[ids] }
            return logits
        }
        var logits = matmul(hidden, head.weight[ids].transposed(1, 0))
        if let bias = head.bias { logits = logits + bias[ids] }
        return logits
    }

    public static func load(
        from modelDirectory: URL,
        target: any LanguageModel,
        verificationMode: CBv2MTPVerificationMode? = nil
    ) throws -> Qwen4ExpInlineMTPAssistant {
        let target = try qwen4TextTarget(target)
        let metadata = try loadMetadata(from: modelDirectory)
        try validate(metadata.textConfiguration, against: target.configuration)

        var indexed: [String: MLXArray]
        if metadata.prefix.isEmpty {
            indexed = try loadStandaloneWeights(from: modelDirectory)
        } else {
            indexed = try loadIndexedWeights(
                from: modelDirectory, prefix: metadata.prefix)
        }
        let assistant = try Qwen4ExpInlineMTPAssistant(
            configuration: metadata.textConfiguration,
            blockSize: metadata.blockSize,
            target: target,
            verificationMode: verificationMode)

        assistant.takeSettings(of: Qwen4ExpDrafter.identify(indexed))

        // Prefix-stripped official Q4 assistant experts retain their stacked
        // gate/up layout. Re-key the packed tensors with their scales/biases;
        // split compatible checkpoints use the same checked fusion helper.
        if metadata.textConfiguration.numExperts > 0 {
            indexed = qwen35FuseSwitchMLPGateUp(
                weights: indexed,
                perLayerQuantization: metadata.quantization,
                setFused: { qwen35SetSwitchGLUGateUpFused($1, at: $0, in: assistant.mtp) })
        }

        let scaledPaths = Set(
            indexed.keys.compactMap { key -> String? in
                guard key.hasSuffix(".scales") else { return nil }
                return String(key.dropLast(".scales".count))
            })
        for path in scaledPaths
        where metadata.resolvedQuantization(for: path) == nil {
            throw Qwen4ExpInlineMTPError.missingQuantization(path)
        }
        if !scaledPaths.isEmpty {
            quantize(model: assistant.mtp) { path, _ in
                guard scaledPaths.contains(path) else { return nil }
                return metadata.resolvedQuantization(for: path)?.asTuple
            }
        }

        try assistant.mtp.update(
            parameters: ModuleParameters.unflattened(indexed), verify: [.all])
        eval(assistant.mtp)
        Qwen4ExpWideRMSNorm.preCheck(
            assistant.mtp.preFcNormHidden,
            dtype: Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens))
        if Qwen4ExpDenseIndexKeyOnly.enabledInProcess {
            Qwen4ExpDenseIndexKeyOnly.warmKeyOnlySlices(in: assistant.mtp.layers)
        }
        for layer in assistant.mtp.layers {
            _ = layer.selfAttn?.prepareTile3()
        }
        Qwen4ExpFinalHCFused.preCheck(assistant.mtp.hyperConnectionMixer)
        assistant.mtp.preCheckFinalHCFusion()
        assistant.mtp.embedRows.prepare(assistant.target.model.embedTokens)
        Qwen4ExpMTPFuseInputs.preCheck(
            assistant.mtp, embedTokens: assistant.target.model.embedTokens)
        if Qwen4ExpMTPFullSeqSDPA.modeEnabled {
            Qwen4ExpMTPFullSeqSDPA.preCheck(assistant.mtp.layers.first?.selfAttn)
        }
        if Qwen4ExpIndexCapacity.inPlaceEnabled {
            _ = Qwen4ExpIndexCapacity.preCheckInPlace()
        }
        if Qwen4ExpTextModel.preparesSharedKernels(modelType: target.configuration.modelType) {
            Qwen4ExpPrimeQueryFree.preCheck(assistant.mtp.layers.first?.selfAttn)
            Qwen4ExpExpertFront.prepareAssistant(assistant.mtp.layers)
        }
        assistant.prepareDraftHeadRows()
        if Self.isMoETarget(modelType: target.configuration.modelType),
            assistant.mtp.layers.count == 1, let attention = assistant.mtp.layers.first?.selfAttn
        {
            attention.projectionRows = .prepare(attention, assistant: true)
            attention.copyCache = .prepare(attention)
        }
        assistant.prepareTrioProjection(artifact: metadata.textConfiguration)
        assistant.prepareMTPModuleKernels()
        assistant.prepareAccept3()
        assistant.prepareTrioDrafts()
        let history = Qwen4ExpHistoryTail.historyRows(
            limit: assistant.primeTokenLimit, trims: assistant.checkpointPolicy.trim)
        target.mtpHistory.adopt(
            Qwen4ExpHistoryTail.preCheck(target.model.layers.last, history: history) ? history : nil
        )
        return assistant
    }

    /// Pre-compiles the MTP module's bounded forward shapes (B = 1 ... 4 x
    /// W = 1 ... 4 on both empty and offset > 0 caches, the cohort prefold's
    /// acceptance selection, plus prefix/full draft head logits) so cold
    /// Metal pipeline caches do not stall solo or concurrent rounds.
    func prepareMTPModuleKernels(envelope: Bool? = nil) {
        if Qwen4MetalKernelCache.enabled(modelType: target.configuration.modelType) {
            MetalKernelWarmupRegistry.shared.runOnce(
                plan:
                    "qwen4-mtp-module:\(target.configuration.modelType):\(target.configuration.hiddenSize):\(Qwen4ExpInexactOptIn.gpuName):\(String(describing: envelope))",
                cacheSummary: { MetalKernelRuntime.shared.summaryLine() },
                work: { self.prepareMTPModuleKernelsBody(envelope: envelope) })
            return
        }
        _ = prepareMTPModuleKernelsBody(envelope: envelope)
    }

    func prepareMTPModuleKernelsBody(envelope: Bool?) -> Int {
        guard Qwen4ExpTextModel.prepareMTPKernelsEnabled,
            target.configuration.modelType.hasPrefix("qwen4_moe"),
            Device.defaultDevice().deviceType == .gpu
        else { return 0 }
        let start = DispatchTime.now().uptimeNanoseconds
        let dtype = Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens)
        let h = target.configuration.hiddenSize
        let hcHidden = target.configuration.hcCount * h
        var warmed: [MLXArray] = []
        let cohortRows =
            (maximumSpeculativeBatch ?? 1) > 1 ? Qwen4ExpTextModel.preparedCohortRows : 1
        // Tests only: `envelope` overrides the environment/architecture gate.
        // Exact multirow scopes solo widths 5/6 (even with cohorts off); the
        // cohort bank shapes below run only where `cohortRows > 1`.
        let envelopeActive =
            target.model.exactMultirow
            && (envelope
                ?? Qwen4ExpMTPPrewarm.applies(
                    modelType: target.configuration.modelType,
                    architectureVerified: Qwen4ExpBatchedSparseQSA.architectureVerified))
        let kind = CBv2LayerKind(
            attention: .full,
            headDim: target.configuration.headDim,
            kvHeads: target.configuration.kvHeads,
            queryHeads: target.configuration.attentionHeads,
            modelLayerIndex: 0)
        func makeSingleRowCaches() -> [CBv2LayerCache] {
            mtp.layers.enumerated().map { idx, _ in
                let row = CBv2FullSequenceKV(
                    promptLength: 0,
                    maxLength: 128,
                    kvHeads: target.configuration.kvHeads,
                    headDim: target.configuration.headDim,
                    growthStep: 64)
                return CBv2LayerCache(layerIndex: idx, kind: kind, rows: [row])
            }
        }
        // Warm B=1 (offset=16 -> widths 1...4) and B=2 with unequal per-row
        // offsets (16 vs 18 -> widths 1...4) so both solo and mixed-length
        // concurrent QSA decode/prefold paths compile at load time.
        let soloCaches = makeSingleRowCaches()
        let soloPrime = mtp(
            hidden: MLXArray.zeros([1, 16, hcHidden], dtype: dtype),
            nextTokenIds: MLXArray.zeros([1, 16], dtype: .int32),
            embedTokens: target.model.embedTokens, cache: soloCaches)
        warmed.append(soloPrime.mixed)
        for width in 1 ... 4 {
            let out = mtp(
                hidden: MLXArray.zeros([1, width, hcHidden], dtype: dtype),
                nextTokenIds: MLXArray.zeros([1, width], dtype: .int32),
                embedTokens: target.model.embedTokens, cache: soloCaches)
            warmed.append(out.mixed)
        }
        if envelopeActive {
            for width in Qwen4ExpMTPPrewarm.extraWidths(decodeRows: 1) {
                let out = mtp(
                    hidden: MLXArray.zeros([1, width, hcHidden], dtype: dtype),
                    nextTokenIds: MLXArray.zeros([1, width], dtype: .int32),
                    embedTokens: target.model.embedTokens, cache: soloCaches)
                warmed.append(out.mixed)
                Qwen4ExpMTPPrewarmInvocation.record(.mtpModule)
            }
        }
        // Cohort banks of B = 2 ... 4 rows (the default cap's drafting
        // cohorts) at unequal offsets (16, 18, ...), widths 1 ... 4: the
        // chained draft steps and the cohort prefold with its acceptance
        // selection (`acceptedDrafts`, then each row's accepted column).
        // Only where cohorts exist: without exact multirow
        // (`DARKBLOOM_QWEN4_MULTIROW=0`) a multi-row bank traps in QSA.
        for batch in stride(from: 2, through: cohortRows, by: 1) {
            let rowCaches = (0 ..< batch).map { row -> [CBv2LayerCache] in
                let caches = makeSingleRowCaches()
                let prime = mtp(
                    hidden: MLXArray.zeros([1, 16 + 2 * row, hcHidden], dtype: dtype),
                    nextTokenIds: MLXArray.zeros([1, 16 + 2 * row], dtype: .int32),
                    embedTokens: target.model.embedTokens, cache: caches)
                warmed.append(prime.mixed)
                return caches
            }
            let bank: [CBv2LayerCache] = mtp.layers.indices.map { index in
                for caches in rowCaches {
                    CBv2Qwen4IndexerBind.harvest(caches[index], into: caches[index].rows[0])
                }
                return CBv2LayerCache(
                    layerIndex: index, kind: kind, rows: rowCaches.map { $0[index].rows[0] })
            }
            for width in 1 ... 4 {
                let out = mtp(
                    hidden: MLXArray.zeros([batch, width, hcHidden], dtype: dtype),
                    nextTokenIds: MLXArray.zeros([batch, width], dtype: .int32),
                    embedTokens: target.model.embedTokens, cache: bank)
                let accepted = Self.acceptedDrafts(
                    draftTokens: MLXArray.zeros([batch, width - 1], dtype: .int32),
                    targetTokens: MLXArray.zeros([batch, width], dtype: .int32)
                ).reshaped([batch, 1, 1])
                warmed.append(takeAlong(out.residual, accepted, axis: 1))
                warmed.append(takeAlong(out.mixed, accepted, axis: 1))
            }
            if envelopeActive {
                for width in Qwen4ExpMTPPrewarm.extraWidths(decodeRows: batch) {
                    let out = mtp(
                        hidden: MLXArray.zeros([batch, width, hcHidden], dtype: dtype),
                        nextTokenIds: MLXArray.zeros([batch, width], dtype: .int32),
                        embedTokens: target.model.embedTokens, cache: bank)
                    let accepted = Self.acceptedDrafts(
                        draftTokens: MLXArray.zeros([batch, width - 1], dtype: .int32),
                        targetTokens: MLXArray.zeros([batch, width], dtype: .int32)
                    ).reshaped([batch, 1, 1])
                    warmed.append(takeAlong(out.residual, accepted, axis: 1))
                    warmed.append(takeAlong(out.mixed, accepted, axis: 1))
                    Qwen4ExpMTPPrewarmInvocation.record(.mtpModule)
                }
            }
        }
        // Warm solo quantizedMM prefix tiers and full-head multirow draft logits
        // (hit when a row's maximumHostToken crosses 151,680).
        for tier in Self.qwen4MoEDraftVocabularyTiers {
            if let y1 = leadingRowLogits(
                hidden: MLXArray.zeros([1, 1, h], dtype: dtype), rows: tier)
            {
                warmed.append(argMax(y1[0..., -1, 0...], axis: -1).asType(.int32))
            }
        }
        for rows in 1 ... cohortRows {
            let full = batchedHeadLogits(MLXArray.zeros([rows, 1, h], dtype: dtype))
            warmed.append(argMax(full[0..., -1, 0...], axis: -1).asType(.int32))
        }
        if !warmed.isEmpty {
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(warmed)
            if cohortRows >= 3, target.model.exactMultirow {
                mtp.qualifyEarlyCohort(target.configuration)
            }
            let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            let message =
                "[qwen4-mtp-prepare] pre-warmed \(warmed.count) MTP module/head shapes,"
                + " \(String(format: "%.0f", ms)) ms"
                + (envelopeActive
                    ? " envelope=on \(Qwen4ExpMTPPrewarm.summary(cohortRows: cohortRows))\n"
                    : "\n")
            FileHandle.standardError.write(Data(message.utf8))
        }
        return warmed.count
    }

    private static func qwen4TextTarget(
        _ target: any LanguageModel
    ) throws -> Qwen4ExpTextModel {
        if let targeting = target as? any Qwen4ExpMTPTargeting {
            return targeting.qwen4ExpTextTarget
        }
        throw Qwen4ExpInlineMTPError.invalidConfiguration(
            "target type \(String(describing: type(of: target))) is not Qwen4 Lightning")
    }

    private static let globalQuantizationKeys: Set<String> = [
        "group_size", "bits", "mode",
    ]

    private static let quantizationMetadataKeys =
        globalQuantizationKeys.union([
            "quant_method", "linear_class", "quantization_mode",
        ])

    private static func selectedJSONObject(
        in root: [String: Any],
        primaryKey: String,
        fallbackKey: String
    ) throws -> [String: Any]? {
        for key in [primaryKey, fallbackKey] {
            guard let raw = root[key], !(raw is NSNull) else { continue }
            guard let object = raw as? [String: Any] else {
                throw Qwen4ExpInlineMTPError.invalidConfiguration(
                    "Lightning MTP quantization must be an object")
            }
            return object
        }
        return nil
    }

    private static func decodeQuantization(
        _ rawQuantization: [String: Any]
    ) throws -> BaseConfiguration.PerLayerQuantization {
        var perLayer = [String: BaseConfiguration.QuantizationOption]()
        for (path, raw) in rawQuantization
        where !quantizationMetadataKeys.contains(path) {
            if CFGetTypeID(raw as CFTypeRef) == CFBooleanGetTypeID() {
                guard (raw as? Bool) == false else {
                    throw Qwen4ExpInlineMTPError.invalidConfiguration(
                        "quantization entry \(path) must be false or an object")
                }
                perLayer[path] = .skip
            } else {
                guard let object = raw as? [String: Any] else {
                    throw Qwen4ExpInlineMTPError.invalidConfiguration(
                        "quantization entry \(path) must be false or an object")
                }
                let data = try JSONSerialization.data(withJSONObject: object)
                perLayer[path] = .quantize(
                    try JSONDecoder().decode(
                        BaseConfiguration.Quantization.self, from: data))
            }
        }

        let hasGlobalQuantization = rawQuantization.keys.contains {
            globalQuantizationKeys.contains($0)
        }
        let global: BaseConfiguration.Quantization?
        if hasGlobalQuantization {
            let data = try JSONSerialization.data(withJSONObject: rawQuantization)
            global = try JSONDecoder().decode(
                BaseConfiguration.Quantization.self, from: data)
        } else {
            global = nil
        }
        return BaseConfiguration.PerLayerQuantization(
            quantization: global, perLayerQuantization: perLayer)
    }

    static func loadMetadata(from directory: URL) throws -> Qwen4ExpInlineMTPMetadata {
        let data = try weightFileContents(of: directory.appendingPathComponent("config.json"))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration("config.json is not an object")
        }
        guard let text = root["text_config"] as? [String: Any] else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration("text_config is required")
        }

        let prefix: String
        let blockSize: Int
        let rawQuantization: [String: Any]?
        if let inline = root["mtplx_mtp"] as? [String: Any],
            inline["included"] as? Bool == true
        {
            prefix = (inline["prefix"] as? String) ?? "mtp."
            guard prefix == "mtp." else {
                throw Qwen4ExpInlineMTPError.invalidConfiguration(
                    "only the mtp. prefix is supported")
            }
            blockSize = (inline["block_size"] as? NSNumber)?.intValue ?? 3
            guard let quantization = root["mtplx_mtp_quantization"] as? [String: Any]
            else {
                throw Qwen4ExpInlineMTPError.invalidConfiguration(
                    "mtplx_mtp_quantization is required")
            }
            rawQuantization = quantization
        } else if let inTree = try huggingFaceInTreeMTP(root: root, directory: directory) {
            prefix = inTree.prefix
            blockSize = inTree.blockSize
            rawQuantization = inTree.quantization
        } else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration(
                "Fusion in-tree mtp.* tensors or mtplx_mtp.included=true is required")
        }
        guard (2 ... 8).contains(blockSize) else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration(
                "block_size \(blockSize) is outside 2...8")
        }
        let textData = try JSONSerialization.data(withJSONObject: text)
        let configuration = try JSONDecoder.json5().decode(
            Qwen4ExpTextConfiguration.self, from: textData)
        guard configuration.mtpNumHiddenLayers > 0,
            configuration.mtpNumHiddenLayers <= 4
        else {
            throw Qwen4ExpInlineMTPError.invalidConfiguration(
                "mtp_num_hidden_layers must be within 1...4")
        }

        let quantization: BaseConfiguration.PerLayerQuantization?
        if let rawQuantization, !rawQuantization.isEmpty {
            quantization = try decodeQuantization(rawQuantization)
        } else {
            quantization = nil
        }
        return Qwen4ExpInlineMTPMetadata(
            textConfiguration: configuration,
            prefix: prefix,
            blockSize: blockSize,
            quantization: quantization)
    }

    private static func huggingFaceInTreeMTP(
        root: [String: Any], directory: URL
    ) throws -> (prefix: String, blockSize: Int, quantization: [String: Any]?)? {
        let text = root["text_config"] as? [String: Any]
        let layers =
            (text?["mtp_num_hidden_layers"] as? NSNumber)?.intValue
            ?? (root["mtp_num_hidden_layers"] as? NSNumber)?.intValue
            ?? 0
        guard (1 ... 4).contains(layers) else { return nil }

        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        guard FileManager.default.fileExists(atPath: indexURL.path),
            let indexData = try? weightFileContents(of: indexURL),
            let index = try? JSONDecoder().decode(WeightIndex.self, from: indexData)
        else { return nil }

        let prefix: String
        if index.weightMap.keys.contains(where: { $0.hasPrefix("language_model.mtp.") }) {
            prefix = "language_model.mtp."
        } else if index.weightMap.keys.contains(where: { $0.hasPrefix("mtp.") }) {
            prefix = "mtp."
        } else {
            return nil
        }

        let blockSize =
            (root["block_size"] as? NSNumber)?.intValue
            ?? (text?["block_size"] as? NSNumber)?.intValue
            ?? 3
        var quantization = try selectedJSONObject(
            in: root, primaryKey: "mtplx_mtp_quantization", fallbackKey: "quantization")
        if quantization == nil {
            quantization = try selectedJSONObject(
                in: root, primaryKey: "quantization_config", fallbackKey: "quantization_config")
        }
        if let raw = quantization {
            var global: [String: Any] = [:]
            for key in globalQuantizationKeys where raw[key] != nil {
                global[key] = raw[key]
            }
            for (key, value) in raw
            where key.hasPrefix("language_model.mtp.") || key.hasPrefix("mtp.") {
                let stripped =
                    key.hasPrefix("language_model.mtp.")
                    ? String(key.dropFirst("language_model.mtp.".count))
                    : String(key.dropFirst("mtp.".count))
                global[stripped] = value
            }
            quantization = global.isEmpty ? nil : global
        }
        return (prefix, blockSize, quantization)
    }

    private struct WeightIndex: Decodable {
        let weightMap: [String: String]
        enum CodingKeys: String, CodingKey { case weightMap = "weight_map" }
    }

    private static func loadIndexedWeights(
        from directory: URL,
        prefix: String
    ) throws -> [String: MLXArray] {
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        let index: WeightIndex
        do {
            index = try JSONDecoder().decode(
                WeightIndex.self, from: weightFileContents(of: indexURL))
        } catch {
            throw Qwen4ExpInlineMTPError.invalidWeightIndex(String(describing: error))
        }

        var byFile: [String: [(source: String, destination: String)]] = [:]
        for (key, file) in index.weightMap where key.hasPrefix(prefix) {
            guard file == URL(fileURLWithPath: file).lastPathComponent,
                file.hasSuffix(".safetensors")
            else {
                throw Qwen4ExpInlineMTPError.invalidWeightIndex(
                    "unsafe shard path for \(key)")
            }
            let destination = String(key.dropFirst(prefix.count))
            guard !destination.isEmpty else {
                throw Qwen4ExpInlineMTPError.invalidWeightIndex("empty stripped key")
            }
            byFile[file, default: []].append((key, destination))
        }
        guard !byFile.isEmpty else { throw Qwen4ExpInlineMTPError.missingWeights }

        var weights: [String: MLXArray] = [:]
        for file in byFile.keys.sorted() {
            let url = directory.appendingPathComponent(file)
            let (shard, _) = try loadArraysAndMetadata(url: url)
            for entry in byFile[file]! {
                guard let value = shard[entry.source] else {
                    throw Qwen4ExpInlineMTPError.invalidWeightIndex(
                        "indexed tensor \(entry.source) is absent from \(file)")
                }
                guard weights.updateValue(value, forKey: entry.destination) == nil else {
                    throw Qwen4ExpInlineMTPError.duplicateWeight(entry.destination)
                }
            }
        }
        return weights
    }

    static func loadStandaloneWeights(
        from directory: URL
    ) throws -> [String: MLXArray] {
        // A verified snapshot of the directory gives the files and their bytes.
        let files: [CheckpointFile]
        do {
            files =
                try verifiedTopLevelSafetensorFiles(in: directory)
                ?? FileManager.default.contentsOfDirectory(
                    at: directory, includingPropertiesForKeys: [.isRegularFileKey],
                    options: [.skipsHiddenFiles]
                )
                .filter { $0.pathExtension == "safetensors" }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
                .map { CheckpointFile(url: $0) }
        } catch {
            throw Qwen4ExpInlineMTPError.invalidWeightIndex(String(describing: error))
        }
        guard !files.isEmpty, files.count <= 64 else {
            throw Qwen4ExpInlineMTPError.missingWeights
        }

        var weights: [String: MLXArray] = [:]
        for file in files {
            let (shard, _) = try file.loadArraysAndMetadata()
            for (key, value) in shard {
                guard !key.isEmpty, key.utf8.count <= 1024 else {
                    throw Qwen4ExpInlineMTPError.invalidWeightIndex(
                        "standalone tensor key is empty or oversized")
                }
                guard weights.updateValue(value, forKey: key) == nil else {
                    throw Qwen4ExpInlineMTPError.duplicateWeight(key)
                }
            }
        }
        guard !weights.isEmpty else { throw Qwen4ExpInlineMTPError.missingWeights }
        return weights
    }

    private static func validate(
        _ artifact: Qwen4ExpTextConfiguration,
        against target: Qwen4ExpTextConfiguration
    ) throws {
        let fields: [(String, Int, Int)] = [
            ("hidden_size", artifact.hiddenSize, target.hiddenSize),
            ("vocab_size", artifact.vocabularySize, target.vocabularySize),
            ("num_attention_heads", artifact.attentionHeads, target.attentionHeads),
            ("num_key_value_heads", artifact.kvHeads, target.kvHeads),
            ("head_dim", artifact.headDim, target.headDim),
            ("num_experts", artifact.numExperts, target.numExperts),
            ("num_experts_per_tok", artifact.numExpertsPerTok, target.numExpertsPerTok),
            ("hc_count", artifact.hcCount, target.hcCount),
        ]
        for (field, artifactValue, targetValue) in fields
        where artifactValue != targetValue {
            throw Qwen4ExpInlineMTPError.incompatibleTarget(
                field: field, artifact: artifactValue, target: targetValue)
        }
    }

    private func attendingCaches(_ cache: [any KVCache]) -> [any CBv2AttendingLayerCache] {
        cache.map { entry in
            guard let attending = entry as? any CBv2AttendingLayerCache else {
                preconditionFailure("Qwen4 Lightning MTP requires CBv2 QSA caches")
            }
            return attending
        }
    }
}

extension Qwen4ExpInlineMTPAssistant: CBv2SubmittedPrefolds {
    static func supportsJoinedPrefolds(
        _ text: Qwen4ExpTextConfiguration, gpu: String, architecture: String
    ) -> Bool {
        gpu == "Apple M5 Ultra" && architecture == "applegpu_g17d"
            && (text.modelType == "qwen4_moe" || text.modelType == "qwen4_moe_text")
            && text.hiddenLayers == 40 && text.hiddenSize == 2048
            && text.numExperts == 256 && text.numExpertsPerTok == 8
            && text.moeIntermediateSize == 512 && text.sharedExpertIntermediateSize == 512
    }

    private static let prefoldArchitecture = GPU.deviceInfo().architecture

    package func acknowledgeSubmittedPrefolds(_ states: [any CBv2MTPRequestState]) {
        guard states.count == 3, target.model.exactMultirow,
            Device.defaultDevice().deviceType == .gpu,
            Self.supportsJoinedPrefolds(
                target.configuration, gpu: Qwen4ExpInexactOptIn.gpuName,
                architecture: Self.prefoldArchitecture)
        else { return }
        for case let state as RequestState in states {
            state.prefold?.acknowledgeCohortSubmission()
        }
    }

    package func hasSubmittedPrefolds(_ states: [any CBv2MTPRequestState]) -> Bool {
        states.count == 3
            && states.allSatisfy { value in
                guard let state = value as? RequestState, !state.isReleased,
                    let fold = consumablePrefold(for: state), fold.submittedWithCohort
                else { return false }
                return fold.draft != nil && !fold.cacheOnly && fold.mixed == nil
            }
    }
}

extension Qwen4ExpInlineMTPAssistant: CBv2Qwen4MTPActivationSource {
    package var hasExactMultirowTarget: Bool { target.model.exactMultirow }
}

extension Qwen4ExpInlineMTPAssistant: CBv2MTPRequestStatefulDrafter, CBv2MTPSelectedPrefolding {
    /// A verify window's target rows folded into the head behind the
    /// verification (`prefoldVerifyWindow`).
    final class Prefold {
        /// Head rows before the fold: the round's valid history.
        let baseOffset: Int
        /// Window columns folded (the seed and every draft).
        let width: Int
        /// The next round's first proposal and head residual at the accepted
        /// row, selected on the device. `draft` is nil when the fold skipped
        /// the head because the next round was predicted to copy its drafts
        /// (`prefoldSkipsHeadOnCopy`); `mixed` then holds the head input so
        /// `consumePrefold` can score it if no copy comes.
        var draft: MLXArray?
        let mixed: MLXArray?
        let residual: MLXArray
        /// Only cache writes were submitted. The unchanged output graph is
        /// available until the next round chooses its actual proposal source.
        let cacheOnly: Bool
        private(set) var submittedWithCohort = false

        func acknowledgeCohortSubmission() {
            submittedWithCohort = width == 2 && !cacheOnly && draft != nil && mixed == nil
        }

        /// Set by `finalizeRound`: rows kept (the committed drafts' and the
        /// carry's), and the committed pairs the ordinary state would queue.
        var keptRows: Int?
        var committedTokens: MLXArray?
        var committedHidden: MLXArray?
        /// The proposal's probability under the rows it was scored on
        /// (`draftWidthGate`).
        var confidence: MLXArray?
        /// The next round's second proposal, where it was submitted as soon as this round was
        /// read (`secondDraftTargets`). Its head row follows the kept ones in the cache until
        /// that round takes it over or drops it.
        var second: SecondDraft?

        init(
            baseOffset: Int, width: Int, draft: MLXArray?, mixed: MLXArray? = nil,
            residual: MLXArray, cacheOnly: Bool = false
        ) {
            precondition(draft != nil || mixed != nil, "Lightning MTP prefold holds no head input")
            self.baseOffset = baseOffset
            self.width = width
            self.draft = draft
            self.mixed = mixed
            self.residual = residual
            self.cacheOnly = cacheOnly
        }

        var arrays: [MLXArray] {
            (cacheOnly ? [] : [draft, mixed].compactMap { $0 } + [residual])
                + [committedTokens, committedHidden, confidence].compactMap { $0 }
                + (second?.arrays ?? [])
        }
    }

    struct SecondDraft {
        let draft, residual, mixed: MLXArray
        var arrays: [MLXArray] { [residual, mixed, draft] }
    }

    final class RequestState: CBv2MTPCopyWindowState, CBv2MTPRequestResidencyReporting {
        let owner: ObjectIdentifier
        var caches: [any KVCache]
        var backlogHidden: [MLXArray] = []
        var backlogTokens: [MLXArray] = []
        var targetHiddenFrontier: MLXArray?
        /// Newly detached `MLX.where` slices created by `trimColdBacklogIfNeeded`,
        /// drained by `historyMaintenanceTargets(requestState:)` so the engine's
        /// step `asyncEval` materializes them and releases old chunk buffers
        /// without any synchronous `eval()`.
        var pendingTrimDetaches: [MLXArray] = []
        var roundBaseOffset = 0
        var roundValidHistoryOffset = 0
        var roundDraftSteps = 0
        /// The second proposal this round took over from its prefold and hasn't used yet.
        var roundSecond: SecondDraft?
        /// The last round was planned with more than one draft.
        var plansSecondDraft = false
        var roundSkippedColdInputCount = 0
        var roundInFlight = false
        var isReleased = false
        /// Logical target inputs deliberately absent from the cold assistant
        /// cache. They remain part of the target-authoritative request cursor.
        var logicalInputBase = 0
        /// True only for a process-local, newly-created request state. Restored
        /// prefix/state checkpoints explicitly keep the established replay path.
        var coldPromptReplayEligible: Bool
        var roundTrustedHidden: [MLXArray] = []
        var roundTrustedTokens: [MLXArray] = []
        var roundRoots: [MLXArray] = []
        /// Largest committed target token id seen on the host
        /// (`observeCommittedHostTokens`); -1 before any.
        var maximumHostToken = -1
        /// Absolute position of the newest committed non-control token past
        /// the last draft tier (-1: none) and the committed host count.
        var lastHighHostToken = -1
        var committedHostEnd = 0
        /// True while such a token is among the newest `recentHighWindow`
        /// committed tokens: the request is writing in ids the tiered head
        /// rows cannot propose.
        var recentHighTokens: Bool {
            lastHighHostToken >= 0
                && committedHostEnd - lastHighHostToken
                    <= Qwen4ExpInlineMTPAssistant.recentHighWindow
        }
        /// Committed host tokens for context-copy drafts; nil when disabled.
        let contextCopy: Qwen4ExpMTPContextCopy?
        /// This round's copied drafts (empty: the head drafts).
        var roundCopy: [Int] = []
        /// True when `roundCopy` came from the short-match context-copy source.
        var roundCopyShort = false
        /// `roundCopy` came from a tiny (3..5-token) match: no source pauses on it.
        var roundCopyTiny = false
        /// The head's first draft and probability as the copy gates read them
        /// for the round whose newest committed token is at `count - 1`.
        var copyHead: (count: Int, head: (token: Int, probability: Float)?)?
        var cachedCopyProposal:
            (
                count: Int, limit: Int, hasPrefold: Bool,
                proposal: (drafts: [Int], short: Bool, tiny: Bool)
            )?
        var singleRequestCopyDepth: Int?
        /// The next round's drafts when it is a step of the request's own
        /// (`copyStep`), and the chances it sits out after such steps failed.
        var copyStepDrafts: [Int] = []
        var copyStepShort = false
        var copyStepRound = false
        var copyStepMisses = 0
        var copyStepQuiet = 0
        var copiesFullLongWindow: Bool {
            guard let depth = singleRequestCopyDepth, depth > 0,
                depth <= Qwen4ExpInlineMTPAssistant.qwen4MoEMaximumDraftTokens
            else { return false }
            return !roundCopyShort && roundCopy.count >= depth
        }
        /// The round's newest draft step was a copy that ran no head row.
        var roundStepCopied = false
        /// Adaptive cooldown after a speculative copy-prefix miss; decrements
        /// on a confirmed full-accept long-copy round.
        var copyPrefixMissCooldown = 0
        /// Lockstep gate (`pairArmStreak`): confirmed full-depth long-copy
        /// rounds in a row, and paired next windows this request discarded.
        var fullCopyStreak = 0
        var pairMisses = 0
        /// This request's full-depth long-copy windows that held, and those
        /// that broke (`pairPays`). `copyBreakCounted`: the newest finalized
        /// round is already counted as broken.
        var copyWindowsHeld = 0
        var copyWindowsBroken = 0
        var copyBreakCounted = false
        /// Whether a paired window is expected to pay (`pairRate`). A pair
        /// saves time when the next four tokens follow the copy and wastes up
        /// to 39 layers when they do not; with the estimated costs it beats
        /// the ordinary early start from a chance of about 0.7 to 0.8 on. The
        /// chance is estimated from this request's own long-copy windows,
        /// starting from nine in ten:
        /// `(4.5 + held) / (5 + held + broken) >= 0.8`, in integers. So a
        /// request pairs from its first long copy, and each broken window has
        /// to be outweighed by about four that held. `ahead`: windows in
        /// flight that are taken to hold.
        func pairPays(ahead: Int = 0) -> Bool {
            2 * (copyWindowsHeld + ahead) + 5 >= 8 * copyWindowsBroken
        }
        /// Pairing (and the head work it defers) runs only inside a run of
        /// confirmed full copies, and much later again after a paired miss.
        var pairingArmed: Bool {
            let arm: Int = Qwen4ExpInlineMTPAssistant.pairArmStreak
            guard arm > 0 else { return true }
            if Qwen4ExpInlineMTPAssistant.pairRate { return pairPays() }
            let needed: Int = pairMisses == 0 ? arm : Qwen4ExpInlineMTPAssistant.pairRearmStreak
            return fullCopyStreak >= needed
        }
        /// `DARKBLOOM_QWEN4_MTP_ROUND_LOG`: this round's carry and drafts.
        var roundLogTokens: [MLXArray] = []
        /// Committed ids (prompt and output) at or past the draft list's
        /// leading rows and below the low-bit draft rows
        /// (`draftListLeadingRows`), and the draft rows gathered for them.
        var draftListIDs = Set<Int>()
        var draftListStale = false
        var draftListReady = false
        var draftListPrefix: (weight: MLXArray, scales: MLXArray, biases: MLXArray)?
        var draftListRows:
            (weight: MLXArray, scales: MLXArray, biases: MLXArray, entries: MLXArray)?
        var draftListColumns: MLXArray?
        /// This round's first proposal's probability when it came from the
        /// fold ahead (`draftWidthGate`).
        var roundFirstConfidence: MLXArray?
        /// The same with several requests, until their fold ahead holds it.
        var cohortConfidence: MLXArray?
        /// Scored columns of the listed rows without the repeats of the last
        /// id that fill their last 64-row block (`draftWidthGate`).
        var draftListDistinctColumns = 0
        /// Lists per leading size (`Qwen4ExpDraftDepthList`), rebuilt when
        /// `draftListVersion` moves (a newly committed id past the leading rows).
        var draftListCaches: [Int: Qwen4ExpDraftListCache] = [:]
        var draftListVersion = 0
        /// `DARKBLOOM_QWEN4_MTP_LIST_PRUNE`: committed high-id recency and
        /// counts used to prune the compact draft list to its listed rows.
        /// Empty while the switch is off.
        var draftListRecent: [Int] = []
        var draftListCounts: [Int: Int] = [:]
        /// First absolute committed position not yet counted in `draftListCounts`
        /// (re-observed carry/suffix tokens at earlier positions are skipped).
        var draftListCountedEnd = 0
        /// The verify window folded into the head behind its verification
        /// (`prefoldVerifyWindow`), until the next round consumes it or any
        /// other use of the state reverts it (`revertPrefold`).
        var prefold: Prefold?
        /// A full copy round's consumed cache-only prefold (`CBv2MTPGapReorder`):
        /// dropping its lazy head tail is host work the verify window does not
        /// need. Dropped at the next `prefoldVerifyWindow` (the round is
        /// submitted), before any later head step, at discard or release.
        /// Never read.
        var heldPrefold: Prefold?
        /// The prompt pairs folded into the head by `primeObservedPromptHistory`
        /// (kept until the first round finalizes, for prefix checkpoints).
        var primedPrompt: (hidden: MLXArray, tokens: MLXArray, frontier: MLXArray)?

        var cacheOffset: Int {
            guard let first = caches.first else { return 0 }
            precondition(
                caches.dropFirst().allSatisfy { $0.offset == first.offset },
                "Lightning MTP cache offsets diverged")
            return first.offset
        }

        var backlogInputCount: Int {
            backlogTokens.reduce(0) { total, tokens in
                let (next, overflow) = total.addingReportingOverflow(tokens.dim(1))
                return overflow ? Int.max : next
            }
        }

        var committedInputCount: Int {
            // A finalized prefold also holds the next carry's row, which the
            // ordinary state keeps out of the head until the next round, and maybe
            // the row of that round's second draft.
            let prefoldCarry =
                !roundInFlight && prefold?.keptRows != nil ? (prefold?.second == nil ? 1 : 2) : 0
            let committedCache =
                roundInFlight ? roundValidHistoryOffset : cacheOffset - prefoldCarry
            let inFlightColdBase = roundInFlight ? roundSkippedColdInputCount : 0
            let (base, baseOverflow) = logicalInputBase.addingReportingOverflow(
                inFlightColdBase)
            let (withCache, cacheOverflow) = base.addingReportingOverflow(
                committedCache)
            let (total, backlogOverflow) = withCache.addingReportingOverflow(
                backlogInputCount)
            return baseOverflow || cacheOverflow || backlogOverflow ? Int.max : total
        }

        /// Also true before a round whose drafts will be copied from the
        /// context: that round runs no head chain, so its wall time is not a
        /// sample of an ordinary round at its depth
        /// (`DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES=1` counts them again).
        var hasPendingPrefillForCostAccounting: Bool {
            Qwen4ExpMTPPriming.isPrefillCost(
                cacheTokens: cacheOffset, backlogTokens: backlogInputCount)
                || (!Qwen4ExpInlineMTPAssistant.copyRoundsAsSamples && !roundInFlight
                    && contextCopy.map {
                        !$0.isPaused
                            && !$0.proposeRound(
                                limit: Qwen4ExpInlineMTPAssistant.defaultMaximumDraftTokens
                            )
                            .drafts.isEmpty
                    } == true)
        }

        var stagedInputCount: Int {
            guard roundInFlight else { return 0 }
            return max(0, cacheOffset - roundValidHistoryOffset)
        }

        /// `cacheAppends` when a fold ahead last handed out the caches for submission.
        var submittedCacheAppends: [Int]?
        /// The appends to each layer's row; nil where a layer keeps no such row.
        var cacheAppends: [Int]? {
            let appends = caches.compactMap {
                (($0 as? CBv2LayerCache)?.rows.first as? CBv2FullSequenceKV)?.appends
            }
            return appends.count == caches.count ? appends : nil
        }
        /// `cacheRoots` for a fold ahead, which the engine submits on their own.
        func handOutCacheRoots() -> [MLXArray] {
            submittedCacheAppends = cacheAppends
            return cacheRoots
        }

        /// Legacy B1 caches omit the sidecars from innerState. V2 includes them.
        var cacheRoots: [MLXArray] {
            let roots = caches.flatMap { $0.innerState() }
            return roots + sidecars(omittedOnly: true)
        }

        var qwen4Sidecars: [MLXArray] {
            sidecars(omittedOnly: false)
        }

        private func sidecars(omittedOnly: Bool) -> [MLXArray] {
            if Qwen4ExpQsaBankRoots.skip() { return [] }
            return caches.compactMap { $0 as? CBv2LayerCache }.flatMap { layer -> [MLXArray] in
                if omittedOnly && layer.qwen4IndexCapacityV2 { return [] }
                return [
                    layer.qwen4IndexKeys, layer.qwen4IndexPositionIds,
                    layer.qwen4PooledIndexKeys,
                ].compactMap { $0 }
            }
        }

        private var accountingSidecars: [MLXArray] {
            guard Qwen4ExpQsaBankRoots.skip() else { return [] }
            return caches.compactMap { $0 as? CBv2LayerCache }.flatMap { layer -> [MLXArray] in
                [
                    layer.qwen4IndexKeys, layer.qwen4IndexPositionIds,
                    layer.qwen4PooledIndexKeys,
                ].compactMap { $0 }
            }
        }

        // A lazy tail can retain shared projections and views of the KV.
        // Priming and the gathered shortlist can also retain buffers beyond
        // the measured roots. Keep the partial-byte flag until release.
        var hasUnmeasuredResidency: Bool {
            prefold?.cacheOnly == true || heldPrefold != nil || primedPrompt != nil
                || draftListRows != nil || draftListColumns != nil || !draftListCaches.isEmpty
        }

        var materializedBytes: Int {
            let arrays =
                cacheRoots + accountingSidecars
                + backlogHidden + backlogTokens
                + [targetHiddenFrontier].compactMap { $0 }
                + roundTrustedHidden + roundTrustedTokens + roundRoots
                + (prefold?.arrays ?? [])
            let nextCopies = caches.compactMap {
                (($0 as? CBv2LayerCache)?.rows.first as? CBv2FullSequenceKV)?.nextCopyBytes
            }.reduce(0, +)
            return arrays.reduce(nextCopies) { total, array in
                let (next, overflow) = total.addingReportingOverflow(array.nbytes)
                return overflow ? Int.max : next
            }
        }

        init(
            owner: ObjectIdentifier, caches: [any KVCache],
            coldPromptReplayEligible: Bool, contextCopy: Bool = false
        ) {
            self.contextCopy =
                contextCopy
                ? Qwen4ExpMTPContextCopy(startsAtAnswer: Qwen4ExpInlineMTPAssistant.copyStep > 0)
                : nil
            self.owner = owner
            self.caches = caches
            self.coldPromptReplayEligible = coldPromptReplayEligible
        }

        func clearRound() {
            roundBaseOffset = cacheOffset
            roundValidHistoryOffset = cacheOffset
            roundDraftSteps = 0
            roundSkippedColdInputCount = 0
            roundInFlight = false
            pendingTrimDetaches.removeAll(keepingCapacity: true)
            roundTrustedHidden.removeAll(keepingCapacity: true)
            roundTrustedTokens.removeAll(keepingCapacity: true)
            roundRoots.removeAll(keepingCapacity: true)
            roundCopy.removeAll(keepingCapacity: true)
            roundCopyShort = false
            roundCopyTiny = false
            singleRequestCopyDepth = nil
            copyStepDrafts = []
            copyStepRound = false
            roundStepCopied = false
            roundLogTokens.removeAll(keepingCapacity: true)
            roundFirstConfidence = nil
            roundSecond = nil
            cachedCopyProposal = nil
        }

        func clearAll() {
            prefold = nil
            roundSecond = nil
            heldPrefold = nil
            primedPrompt = nil
            caches.removeAll(keepingCapacity: false)
            backlogHidden.removeAll(keepingCapacity: false)
            backlogTokens.removeAll(keepingCapacity: false)
            targetHiddenFrontier = nil
            pendingTrimDetaches.removeAll(keepingCapacity: false)
            roundTrustedHidden.removeAll(keepingCapacity: false)
            roundTrustedTokens.removeAll(keepingCapacity: false)
            roundRoots.removeAll(keepingCapacity: false)
            roundCopy.removeAll(keepingCapacity: false)
            roundCopyShort = false
            roundCopyTiny = false
            singleRequestCopyDepth = nil
            roundStepCopied = false
            copyPrefixMissCooldown = 0
            fullCopyStreak = 0
            pairMisses = 0
            copyWindowsHeld = 0
            copyWindowsBroken = 0
            copyBreakCounted = false
            roundLogTokens.removeAll(keepingCapacity: false)
            cachedCopyProposal = nil
            draftListIDs.removeAll(keepingCapacity: false)
            draftListStale = false
            draftListReady = false
            draftListPrefix = nil
            draftListRows = nil
            draftListColumns = nil
            draftListDistinctColumns = 0
            draftListCaches.removeAll(keepingCapacity: false)
            draftListRecent.removeAll(keepingCapacity: false)
            draftListCounts.removeAll(keepingCapacity: false)
            draftListCountedEnd = 0
            roundFirstConfidence = nil
            roundBaseOffset = 0
            roundValidHistoryOffset = 0
            roundDraftSteps = 0
            roundSkippedColdInputCount = 0
            logicalInputBase = 0
            coldPromptReplayEligible = false
            roundInFlight = false
            isReleased = true
        }
    }

    private final class UnusedPreparedCapture: CBv2MTPPreparedCapture {}

    public var mtpTargetIdentity: ObjectIdentifier? { targetIdentity }
    public var requiredVerificationMode: CBv2MTPVerificationMode? {
        installedVerificationMode
    }
    /// Seven-step-capable Lightning chain (G4b depth-unclamp). Production stays at the measured
    /// four-draft ceiling, three for `qwen4_moe` targets (the reference
    /// runtime's Lightning MTP default depth for Qwen4);
    /// `DARKBLOOM_QWEN_MTP_MAX_DRAFT=1...7` is the explicit
    /// qualification/rollback control. Verify columns past the accepted
    /// prefix are pure GPU cost on low-acceptance prose.
    static let maximumChainedDraftTokens = 7
    /// FixedD7/qL8 target-plan parity: cap chain depth at 6 (verify width <=7)
    /// until the wide strict-prefix target-state issue is fixed.
    static let parityMaximumDraftTokens = 6
    /// W7M scratch default-OFF opt-in: allow depth 7 / verify width 8.
    /// Unset keeps the frozen g9h cap (depth <=6, width <=7).
    static let allowDepth7Key = "DARKBLOOM_QWEN4_MTP_ALLOW_DEPTH7"
    static func allowWidth8OptIn(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[allowDepth7Key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }
    static func parityDraftCap(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int {
        allowWidth8OptIn(environment: environment)
            ? maximumChainedDraftTokens : parityMaximumDraftTokens
    }
    static let defaultMaximumDraftTokens = 4
    static let qwen4MoEMaximumDraftTokens = 3

    static func validatedMaxDraftOverride(
        environment: [String: String]
    ) -> Int? {
        guard let raw = environment["DARKBLOOM_QWEN_MTP_MAX_DRAFT"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            (1 ... min(maximumChainedDraftTokens, parityDraftCap(environment: environment)))
                .contains(value)
        else { return nil }
        return value
    }

    static let maxDraftOverride: Int? = {
        validatedMaxDraftOverride(environment: ProcessInfo.processInfo.environment)
    }()

    static func resolvedMaximumDraftTokens(
        forceDoubleForward: Bool, maxDraftOverride: Int?, modelType: String = "",
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int {
        if forceDoubleForward { return 1 }
        if let maxDraftOverride {
            return min(maxDraftOverride, Self.parityDraftCap(environment: environment))
        }
        return isMoETarget(modelType: modelType)
            ? qwen4MoEMaximumDraftTokens : defaultMaximumDraftTokens
    }

    public var maximumDraftTokens: Int? {
        Self.resolvedMaximumDraftTokens(
            forceDoubleForward: Self.forceDoubleForward,
            maxDraftOverride: Self.maxDraftOverride,
            modelType: target.configuration.modelType)
    }
    /// Cohorts: on an exact multirow target (`Qwen4ExpMultirow`) up to eight
    /// decode rows speculate together. Each row drafts on its own history
    /// and one captured `[B, 1 + k]` verification scores every row's window
    /// with the bits of that row's own window, so each row commits its own
    /// accepted prefix. `DARKBLOOM_QWEN4_MTP_COHORTS=0` keeps one speculating
    /// row (any multirow plan then decodes target-only, as before);
    /// `DARKBLOOM_QWEN4_MTP_ROW_WIDTHS=0` keeps one common committed width.
    /// Flash-Next keeps one row.
    public var maximumSpeculativeBatch: Int? {
        target.model.exactMultirow && Self.cohorts ? Qwen4ExpMultirow.maximumRows : 1
    }
    public var commitsAcceptedPrefixPerRow: Bool {
        Self.rowWidths && (maximumSpeculativeBatch ?? 1) > 1
    }
    static let cohorts = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COHORTS")
    static let rowWidths = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_ROW_WIDTHS")
    /// Observation only queues lazy views of target rows (`backlogHidden`),
    /// and every committed position, prompt row, seed step or ordinary
    /// decode, hands over the same pre-mixer residual from the same target
    /// forward. So on an exact multirow target a plan the controller holds at
    /// depth zero runs as ordinary chained decode that feeds this history
    /// (instead of a synchronous seed step), and the final prompt row seeds
    /// the first carry. Committed tokens are the target's either way.
    /// `DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY=0` keeps seed steps; Flash-Next
    /// keeps them too.
    public var supportsOrdinaryDecodeHistory: Bool {
        target.model.exactMultirow && Self.ordinaryHistory
    }
    /// A request with images drafts from its first answer token. The head
    /// already starts a long text prompt from its last `primeTokenLimit` rows,
    /// so its history needs no prompt row, and the target checks every draft.
    /// Exact multirow targets only: image rows then verify beside text rows
    /// with their own bits. Flash-Next never takes it.
    /// On by default on an M5 Ultra only (`Qwen4ExpImageRowDefault`).
    /// `DARKBLOOM_QWEN4_MTP_IMAGE_REQUESTS=0` keeps requests with images, and
    /// every row decoding beside one, without drafts.
    public var mediaHistoryStartsAtAnswer: Bool {
        target.model.exactMultirow && Self.imageRequests
    }
    static let imageRequestsKey = "DARKBLOOM_QWEN4_MTP_IMAGE_REQUESTS"
    static let imageRequestsByEnvironment = Qwen4ExpImageRowDefault.isOn(
        ProcessInfo.processInfo.environment[imageRequestsKey])
    /// Tests only (nil: the environment's choice). Read when an engine is built.
    @TaskLocal static var imageRequestsOverride: Bool?
    static var imageRequests: Bool { imageRequestsOverride ?? imageRequestsByEnvironment }
    /// Keep a request with images from drafting while another request runs. Off:
    /// with the shared path for rows with their own positions
    /// (`Qwen4ExpBatchedQSA.rowPositionsKey`), such groups write faster with
    /// drafts than without. `DARKBLOOM_QWEN4_MTP_IMAGE_ALONE=1` turns it on, and
    /// so does switching that path off: such groups are slower with drafts then.
    public var mediaRowsDraftOnlyAlone: Bool { Self.imageAlone }
    static let imageAloneKey = "DARKBLOOM_QWEN4_MTP_IMAGE_ALONE"
    static let imageAloneSetting = ProcessInfo.processInfo.environment[imageAloneKey]
    static func draftsImagesOnlyAlone(_ setting: String?, sharedPath: Bool) -> Bool {
        Qwen4ExpImageRowDefault.isAsked(setting) || !sharedPath
    }
    /// Tests only (nil: the environment's choice). Read when an engine is built.
    @TaskLocal static var imageAloneOverride: Bool?
    static var imageAlone: Bool {
        imageAloneOverride
            ?? draftsImagesOnlyAlone(imageAloneSetting, sharedPath: Qwen4ExpMultirow.rowPositions)
    }
    public var supportsDepthZeroChaining: Bool { supportsOrdinaryDecodeHistory }
    static let ordinaryHistory = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY")
    /// A cohort's plain step is priced at its chained commit cadence for the
    /// marginal depth policy, so a cohort drafts only when a round beats the
    /// chained target-only steps it displaces.
    /// `DARKBLOOM_QWEN4_MTP_CHAINED_BASELINE=0` keeps the isolated probe.
    public var pricesCohortPlainStepsAsChained: Bool {
        supportsDepthZeroChaining && Self.chainedBaseline
    }
    static let chainedBaseline = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_CHAINED_BASELINE")
    /// Exact multirow cohorts of `cohortMaximumRows` or more decode rows run
    /// plain (depth zero): measured on sd2, a cohort round at c5/c8 costs
    /// about two plain steps, so drafting there runs slower than plain at any
    /// acceptance. Five for every Qwen4 target (one to four rows draft).
    /// `qwen4_moe` capped at four until its cohorts folded their verify
    /// windows ahead (`prefoldVerifyWindows`) and kept the exact tile past
    /// eight verify rows. Policy only (tokens are the target's at any depth).
    /// `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS=N` sets the cap for every Qwen4
    /// target (`4` restores the earlier A3B cap, `2` drafts single rows
    /// only); `0` removes it (cohorts draft at every size). Read once. With the
    /// depth policy on, an explicit operator value is respected; only the
    /// marked provider-injected default `2` is superseded by the policy's five.
    public var cohortMaximumDraftRows: Int? {
        let base = Self.cohortMaximumRows(
            modelType: target.configuration.modelType,
            environment: Self.cohortMaximumRowsEnvironment)
        guard Self.mtpDepthPolicyActive else { return base }
        return Self.resolvedCohortMaximumDraftRows(
            base: base, modelType: target.configuration.modelType,
            policyEnvironment: Self.mtpDepthPolicyEnvironment)
    }
    /// Pure resolution of the cohort row cap for tests and the drafter: the
    /// environment cap with the policy off or for unqualified models/chips;
    /// with the policy on, the policy's five replaces only an unset cap or the
    /// marked provider-injected default
    /// `DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS=2` (so B3/B4 can draft), while an
    /// explicit operator `COHORT_MAX_ROWS` value is respected.
    static func resolvedCohortMaximumDraftRows(
        base: Int?, modelType: String, gpu: String = Qwen4ExpInexactOptIn.gpuName,
        policyEnvironment: [String: String]
    ) -> Int? {
        Qwen4ExpMTPDepthPolicy.resolvedCohortMaximumRows(
            base: base, modelType: modelType, gpu: gpu, environment: policyEnvironment)
    }
    /// `DARKBLOOM_QWEN4_MTP_DEPTH_POLICY=1` (off by default, read once): the
    /// qualified M5 `qwen4_moe`/`qwen4_moe_text` width policy
    /// (`Qwen4ExpMTPDepthPolicy`). Off, every cap and metric below follows the
    /// existing path unchanged; on, the depth caps combine with the
    /// environment caps by the tighter value and the row cap supersedes only
    /// the marked provider-injected default `2`.
    static let mtpDepthPolicyEnvironment: [String: String] = Qwen4ExpEnvironment.snapshot
    static let mtpDepthPolicyActive: Bool = Qwen4ExpMTPDepthPolicy.isEnabled(
        environment: mtpDepthPolicyEnvironment)
    var mtpDepthPolicyApplies: Bool {
        Self.mtpDepthPolicyActive
            && Qwen4ExpInexactOptIn.qualified(modelType: target.configuration.modelType)
    }
    static let defaultCohortMaximumRows = 5
    /// Qwen4-35B-A3B (`qwen4_moe*`): batched prefold, prefix-tiered multirow
    /// draft logits, and exact-divisor TileQMV up to 16 rows keep MTP a net
    /// win through 4 concurrent decode rows (`rows < 5`).
    static let moeDefaultCohortMaximumRows = 5
    static let cohortMaximumRowsKey = Qwen4ExpMTPDepthPolicy.cohortMaximumRowsKey
    static let cohortMaximumRowsEnvironment: [String: String] =
        ProcessInfo.processInfo.environment[cohortMaximumRowsKey].map { [cohortMaximumRowsKey: $0] }
        ?? [:]
    static func cohortMaximumRows(modelType: String = "", environment: [String: String]) -> Int? {
        guard
            let raw = environment[cohortMaximumRowsKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw)
        else {
            return isMoETarget(modelType: modelType)
                ? moeDefaultCohortMaximumRows : defaultCohortMaximumRows
        }
        return value > 0 ? value : nil
    }

    /// `DARKBLOOM_QWEN4_MTP_FIXED_DEPTH=1...6` (off by default): qualification
    /// switch forcing a fixed step-global draft depth for Qwen4 MoE stateful
    /// rows only. Non-MoE Qwen4 (`qwen4_exp`) and every other drafter keep
    /// their configured depth policy. The round driver clamps the value to
    /// this drafter's `maximumDraftTokens` (`qwen4_moe` default 3; raise
    /// `DARKBLOOM_QWEN_MTP_MAX_DRAFT` up to 6 for depths 4...6; depth 7 is rejected
    /// by the g9h width-7 parity cap). Policy only: tokens are the target's
    /// at any depth. Unset, `0`, negative, out of range or not a number: no
    /// override. Read once.
    static let fixedDepthKey = "DARKBLOOM_QWEN4_MTP_FIXED_DEPTH"
    static let fixedDepthEnvironment: [String: String] = {
        let env = ProcessInfo.processInfo.environment
        var selected: [String: String] = [:]
        if let value = env[fixedDepthKey] { selected[fixedDepthKey] = value }
        if let value = env[allowDepth7Key] { selected[allowDepth7Key] = value }
        return selected
    }()
    static func resolvedFixedDraftDepth(
        modelType: String, environment: [String: String]
    ) -> Int? {
        guard isMoETarget(modelType: modelType),
            let raw = environment[fixedDepthKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw),
            (1 ... min(CBv2MTPConfig.testedMaxDraftTokens, parityDraftCap(environment: environment)))
                .contains(value)
        else { return nil }
        return value
    }
    public var fixedDraftTokensOverride: Int? {
        Self.resolvedFixedDraftDepth(
            modelType: target.configuration.modelType, environment: Self.fixedDepthEnvironment)
    }

    /// `DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH=D` (off by default): exact
    /// multirow plans of `cohortDepthMinimumRows` or more decode rows draft
    /// at most D tokens per row, and the depth controller never offers,
    /// explores or probes deeper for them. Measured on sd2 (A3B, every row
    /// equal to plain): a c3/c4 depth-2 round or a c5+ depth-1 round runs
    /// past the eight-row verify kernels and costs more than the plain steps
    /// it displaces, while a c4 depth-1 round fits them. Policy only (tokens
    /// are the target's at any depth). Unset, `0`, negative or not a number:
    /// no cap. Applies to every Qwen4 target when set. Read once.
    ///
    /// `DARKBLOOM_QWEN4_MTP_COHORT_SMALL_PLAN_CAP` (off by default): an on
    /// word (`1`, `true`, `yes`, `on`) on exact `qwen4_moe`/`qwen4_moe_text`
    /// targets on the M5 family (`Apple M5`, `Apple M5 Pro`, `Apple M5 Max`,
    /// `Apple M5 Ultra`) caps 1-row plans at depth 2 and 2-row plans at
    /// depth 1, min'd with explicit `COHORT_MAX_DEPTH` and
    /// `COHORT_ROW_BUDGET`. Under this opt-in an explicit valid
    /// `COHORT_MAX_DEPTH` and `COHORT_ROW_BUDGET` are also honoured for
    /// rows >= 3, including on M5 Max; with the switch off the parent path,
    /// including the Ultra production gate, runs byte for byte. Policy only
    /// (tokens are the target's at any depth). Read once per process.
    public func cohortMaximumDraftDepth(decodeRows: Int) -> Int? {
        let modelType = target.configuration.modelType
        let productionDepth: [String: String] =
            Qwen4ExpProductionGates.cohortDepthOneActive(
                modelType: modelType,
                environment: Qwen4ExpEnvironment.snapshot)
            ? [Self.cohortMaximumDepthKey: "1"] : [:]
        let cappedDepth = Self.resolvedCohortMaximumDraftDepth(
            decodeRows: decodeRows,
            modelType: modelType,
            environment: Self.cohortSmallPlanCapEnvironment,
            productionDepthEnvironment: productionDepth,
            maximumDepthEnvironment: Self.cohortMaximumDepthEnvironment,
            rowBudgetEnvironment: Self.cohortRowBudgetEnvironment)
        let cap = Qwen4ExpMTPDepthPolicy.resolvedDepthCap(
            decodeRows: decodeRows, environmentCap: cappedDepth,
            policyActive: mtpDepthPolicyApplies)
        // The caps hold several requests at one draft; `narrowedCohortDepth` then picks per round.
        if cap == 1, draftSettings.secondDraftFloor(requests: decodeRows) != nil,
            Self.isMoETarget(modelType: modelType)
        {
            return draftSettings.thirdDraftFloor(requests: decodeRows) == nil ? 2 : 3
        }
        return cap
    }
    /// Whether the round driver records a width-gate-narrowed round's executed
    /// depth against the controller instead of rejecting the sample. True only
    /// while the opt-in Qwen4 MTP depth policy applies; defaults false for
    /// every other drafter, leaving the controller's sampling unchanged.
    public var recordsExecutedDraftDepth: Bool { mtpDepthPolicyApplies }
    static let cohortDepthMinimumRows = 3
    static let cohortMaximumDepthKey = "DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"
    static let cohortMaximumDepthEnvironment: [String: String] =
        ProcessInfo.processInfo.environment[cohortMaximumDepthKey].map {
            [cohortMaximumDepthKey: $0]
        } ?? [:]
    static func cohortMaximumDepthRaw(environment: [String: String]) -> Int? {
        guard
            let raw = environment[cohortMaximumDepthKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw), value > 0
        else { return nil }
        return value
    }
    static func cohortMaximumDepth(decodeRows: Int, environment: [String: String]) -> Int? {
        guard decodeRows >= cohortDepthMinimumRows else { return nil }
        return cohortMaximumDepthRaw(environment: environment)
    }
    /// `DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET=N` (off by default): the
    /// cohort verify-row budget, a per-row decode budget expressed in the
    /// verify geometry's token rows. Plans of `cohortDepthMinimumRows` or
    /// more decode rows draft so every round fits at most N token rows,
    /// `decodeRows * (1 + depth) <= N`; a larger cohort sheds draft depth
    /// before it sheds rows. Policy only (tokens are the target's at any
    /// depth): the controller never offers, explores or probes deeper. Unset,
    /// `0`, negative or not a number: no cap. Applies to every Qwen4 target
    /// when set. Read once.
    static let cohortRowBudgetKey = "DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET"
    static let cohortRowBudgetEnvironment: [String: String] =
        ProcessInfo.processInfo.environment[cohortRowBudgetKey].map {
            [cohortRowBudgetKey: $0]
        } ?? [:]
    static func cohortRowBudgetRaw(decodeRows: Int, environment: [String: String]) -> Int? {
        guard decodeRows > 0,
            let raw = environment[cohortRowBudgetKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Int(raw), value > 0
        else { return nil }
        return max(0, value / decodeRows - 1)
    }
    static func cohortRowBudget(decodeRows: Int, environment: [String: String]) -> Int? {
        guard decodeRows >= cohortDepthMinimumRows else { return nil }
        return cohortRowBudgetRaw(decodeRows: decodeRows, environment: environment)
    }
    /// The tightest cap from the explicit cohort depth cap and the cohort
    /// row budget. Nil when neither limits the plan.
    static func cohortMaximumDraftDepth(
        decodeRows: Int, maximumDepthEnvironment: [String: String],
        rowBudgetEnvironment: [String: String]
    ) -> Int? {
        let depth = cohortMaximumDepth(decodeRows: decodeRows, environment: maximumDepthEnvironment)
        let budget = cohortRowBudget(decodeRows: decodeRows, environment: rowBudgetEnvironment)
        switch (depth, budget) {
        case (let depth?, let budget?): return min(depth, budget)
        case (let depth?, nil): return depth
        case (nil, let budget?): return budget
        case (nil, nil): return nil
        }
    }
    /// `DARKBLOOM_QWEN4_MTP_COHORT_SMALL_PLAN_CAP` (off by default): an on
    /// word (`1`, `true`, `yes`, `on`, trimmed, case-insensitive) on exact
    /// `qwen4_moe`/`qwen4_moe_text` targets and the M5-family GPU allowlist
    /// (`Apple M5`, `Apple M5 Pro`, `Apple M5 Max`, `Apple M5 Ultra`) caps
    /// 1-row plans at depth 2 and 2-row plans at depth 1. Unset, empty, off
    /// words, malformed values and every other model or chip return false.
    static let cohortSmallPlanCapKey = "DARKBLOOM_QWEN4_MTP_COHORT_SMALL_PLAN_CAP"
    static let cohortSmallPlanCapEnvironment: [String: String] =
        ProcessInfo.processInfo.environment[cohortSmallPlanCapKey].map {
            [cohortSmallPlanCapKey: $0]
        } ?? [:]
    static let cohortSmallPlanCapRows: [Int: Int] = [1: 2, 2: 1]
    static func cohortSmallPlanCapEnabled(
        modelType: String?, environment: [String: String],
        gpu: String = Qwen4ExpInexactOptIn.gpuName
    ) -> Bool {
        guard
            let raw = environment[cohortSmallPlanCapKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            ["1", "true", "yes", "on"].contains(raw),
            let modelType,
            Qwen4ExpInexactOptIn.qualified(modelType: modelType, gpu: gpu)
        else { return false }
        return true
    }
    /// Resolves the shared `cohortMaximumDraftDepth(decodeRows:)` hook. Off
    /// runs the exact parent computation (production depth gate and raw
    /// row budget, three or more decode rows only). On trusts explicit
    /// `COHORT_MAX_DEPTH` at any row count under the qualified scope and
    /// min's the 1-row (2) and 2-row (1) caps with explicit depth and row
    /// budget. Policy only: no target arithmetic or token change.
    static func resolvedCohortMaximumDraftDepth(
        decodeRows: Int, modelType: String?,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        environment: [String: String],
        productionDepthEnvironment: [String: String],
        maximumDepthEnvironment: [String: String],
        rowBudgetEnvironment: [String: String]
    ) -> Int? {
        guard
            cohortSmallPlanCapEnabled(
                modelType: modelType, environment: environment, gpu: gpu)
        else {
            return cohortMaximumDraftDepth(
                decodeRows: decodeRows,
                maximumDepthEnvironment: productionDepthEnvironment,
                rowBudgetEnvironment: rowBudgetEnvironment)
        }
        let explicitDepth: [String: String] =
            cohortMaximumDepthRaw(environment: maximumDepthEnvironment) == nil
            ? [:] : maximumDepthEnvironment
        let depthEnvironment = productionDepthEnvironment.merging(explicitDepth) {
            existing, _ in existing
        }
        let existing = cohortMaximumDraftDepth(
            decodeRows: decodeRows,
            maximumDepthEnvironment: depthEnvironment,
            rowBudgetEnvironment: rowBudgetEnvironment)
        guard let smallPlan = cohortSmallPlanCapRows[decodeRows] else { return existing }
        var cap = smallPlan
        if let explicit = cohortMaximumDepthRaw(environment: maximumDepthEnvironment) {
            cap = min(cap, explicit)
        }
        if let budget = cohortRowBudgetRaw(
            decodeRows: decodeRows, environment: rowBudgetEnvironment)
        {
            cap = min(cap, budget)
        }
        return existing.map { min($0, cap) } ?? cap
    }

    /// `qwen4_moe`: a grammar-verified row (held tool-call frame, constrained
    /// answer) drafts only in a plan of at most `constrainedRowsMaximumDraftRows`
    /// decode rows (alone, or beside one neighbour); a larger cohort holding
    /// one runs plain, as with grammar-aware MTP off. Measured on sd2, a c3/c4
    /// cohort drafting with such a row cost its neighbours 3-10 % of their
    /// decode speed, while the row alone ran 22-24 % faster. Policy only
    /// (tokens are the target's at any depth).
    /// `DARKBLOOM_QWEN4_MTP_GRAMMAR_GROUPS=1` lets such rows draft in cohorts
    /// of any size, and so does the older `DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE=0`,
    /// which wins if set; Flash-Next never takes the rule. Read once.
    public var constrainedRowsDraftOnlyAlone: Bool {
        Self.grammarAloneApplies(
            modelType: target.configuration.modelType, enabled: Self.grammarAlone)
    }
    static let grammarAlone = grammarAlone(ProcessInfo.processInfo.environment)
    static func grammarAlone(_ environment: [String: String]) -> Bool {
        let alone = "DARKBLOOM_QWEN4_MTP_GRAMMAR_ALONE"
        guard environment[alone]?.isEmpty ?? true else {
            return enabledUnlessOff(alone, environment: environment)
        }
        return environment["DARKBLOOM_QWEN4_MTP_GRAMMAR_GROUPS"] != "1"
    }
    static func grammarAloneApplies(modelType: String, enabled: Bool) -> Bool {
        enabled && isMoETarget(modelType: modelType)
    }

    /// `qwen4_moe`, with the alone rule: a grammar-verified row also drafts
    /// beside exactly one decoding neighbour; three or more rows still run
    /// plain. Measured on sd2 (warm), drafting at c2 beside a forced
    /// tool-call frame, a constrained JSON answer or an auto call left the
    /// neighbour as fast or faster and the cohort 2-13 % faster.
    /// `DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR=0` restores alone only. Read once.
    public var constrainedRowsMaximumDraftRows: Int {
        Self.grammarPairApplies(
            modelType: target.configuration.modelType, enabled: Self.grammarPair) ? 2 : 1
    }
    static let grammarPair = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_GRAMMAR_PAIR")
    static func grammarPairApplies(modelType: String, enabled: Bool) -> Bool {
        enabled && isMoETarget(modelType: modelType)
    }

    /// `qwen4_moe`: a greedy constrained row is verified by the target's own
    /// token wherever its grammar allows it (`CBv2MTPNaturalGrammarSource`).
    /// `DARKBLOOM_QWEN4_MTP_GRAMMAR_NATURAL=1`; off by default. Read once.
    static let grammarNatural =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_GRAMMAR_NATURAL"] == "1"

    /// `qwen4_moe`: constrained rows are drawn inside the verify step, under
    /// masks built from the step's own drafts (`CBv2MTPStepGrammarSource`).
    /// `DARKBLOOM_QWEN4_MTP_GRAMMAR_STEP_MASKS=1`; off by default. Read once.
    static let grammarStepMasks =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_GRAMMAR_STEP_MASKS"] == "1"

    static func enabledUnlessOff(
        _ key: String,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines)
        else { return true }
        return !["0", "false", "no", "off"].contains(raw.lowercased())
    }
    public var supportsTargetPrefixAcceptance: Bool { true }

    static let forceSerialVerification: Bool = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN_MTP_SERIAL"]
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }()
    static let forceDoubleForward: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment[
                "DARKBLOOM_QWEN_MTP_DOUBLE_FORWARD"]
        else { return false }
        return ["1", "true", "yes", "on"].contains(raw.lowercased())
    }()
    static let shortlistSize: Int? = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN_MTP_SHORTLIST"],
            let value = Int(raw), value > 0
        else { return nil }
        return value
    }()

    public var draftShortlistSize: Int? {
        Self.forceDoubleForward ? nil : Self.shortlistSize
    }

    /// `DARKBLOOM_QWEN4_MTP_EARLY_DRAFTS`: submit every chained draft step's
    /// graph as soon as it is built (`submitsEveryDraftStepEarly`), not only
    /// the first, so the GPU runs step k while the host builds step k + 1 and
    /// the target window. The graphs are the same; outputs and drafts are
    /// unchanged. With the prefold (`DARKBLOOM_QWEN4_MTP_PREFOLD`) a round's
    /// first draft step is already on the GPU behind the previous
    /// verification, so the chained step was the round's first new GPU work,
    /// and it waited for the target window's first commit (~0.3 ms of host
    /// build) while the GPU idled once the fold finished (~0.25 ms a round on
    /// sd2). Unset: on for `qwen4_moe` targets, off for Flash-Next; `1` on,
    /// `0` only the first step (the old timing), for any target. Read once.
    static let earlyDraftsOverride: Bool? =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_EARLY_DRAFTS"])

    static func resolvedEarlyDrafts(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var submitsEveryDraftStepEarly: Bool {
        Self.resolvedEarlyDrafts(
            modelType: target.configuration.modelType, override: Self.earlyDraftsOverride)
    }

    /// `DARKBLOOM_QWEN4_MTP_COST_REFRESH`: whether the depth policy keeps
    /// its measured round costs fresh (`refreshesColdCostEstimates`). Without
    /// it one cold sample decides the depth for the engine's life: the first
    /// isolated plain step is the engine's first decode (92-120 ms against a
    /// warm 12 ms for Qwen4-35B-A3B on an M5 Ultra), so every round looked
    /// cheap and the policy drafted at the maximum depth; and a window
    /// width's first kernel compiles (56 ms against a warm 18 ms) can leave
    /// it never drafting. Unset: on for `qwen4_moe` targets, off (the previous
    /// behavior) for `qwen4_exp`; `1/true/yes/on` or `0/false/no/off` sets it
    /// for every Qwen4 target. Read once per process; tokens are unaffected.
    static let costRefreshOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COST_REFRESH"])

    static func parseSwitch(_ raw: String?) -> Bool? {
        guard let raw else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["1", "true", "yes", "on"].contains(value) { return true }
        if ["0", "false", "no", "off"].contains(value) { return false }
        return nil
    }

    /// The Qwen4 MoE family (`qwen4_moe`, `qwen4_moe_text`) whose serving
    /// defaults this assistant may differ in from Flash-Next (`qwen4_exp`).
    static func isMoETarget(modelType: String) -> Bool {
        modelType.hasPrefix("qwen4_moe")
    }

    static func resolvedCostRefresh(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var refreshesColdCostEstimates: Bool {
        Self.resolvedCostRefresh(
            modelType: target.configuration.modelType, override: Self.costRefreshOverride)
    }

    /// `qwen4_moe`: a fully accepted two-draft round does not raise the third
    /// draft's acceptance estimate (`fullAcceptanceOptimismLimit` 2). On the
    /// bench text the third draft is accepted 24-44 % of the times it is
    /// reached against 57-80 % for the first two, and the optimism kept its
    /// estimate high enough to draft three in about half the rounds.
    /// `DARKBLOOM_QWEN4_MTP_D3_BUMP=1` restores the bump; Flash-Next keeps it.
    /// Read once.
    static let thirdDraftBumpOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_D3_BUMP"])

    static func resolvedOptimismLimit(modelType: String, thirdDraftBump: Bool?) -> Int? {
        if thirdDraftBump ?? !isMoETarget(modelType: modelType) { return nil }
        return 2
    }

    public var fullAcceptanceOptimismLimit: Int? {
        Self.resolvedOptimismLimit(
            modelType: target.configuration.modelType, thirdDraftBump: Self.thirdDraftBumpOverride)
    }
    public var requestStateBytesPerToken: Int {
        if let specs = requestStateAllocationSpecs {
            return Self.declaredBytesPerToken(specs)
        }
        return Self.stateBytesPerToken(
            configuration: target.configuration,
            layerCount: mtp.layers.count,
            cacheElementBytes: mtp.hyperConnectionMixer.hcNorm.weight.dtype.size,
            hiddenElementBytes: mtp.hyperConnectionMixer.hcNorm.weight.dtype.size)
    }

    /// `DARKBLOOM_QWEN4_MTP_STATE_SPECS`: the request state declares its
    /// buffer families (`requestStateAllocationSpecs`, built by
    /// `stateAllocationSpecs`), so admission prices each at its own growth
    /// and live copies. Undeclared, admission prices
    /// `requestStateBytesPerToken` as that many one-byte allocations, each
    /// at the allocator's worst ratio (×4 under 16 KiB pages). Unset: on for
    /// `qwen4_moe` targets, off for Flash-Next; `0/off` or `1/on` sets it for
    /// every Qwen4 target. Admission only: tokens and allocations are
    /// unchanged. Read once.
    static let stateSpecsOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_STATE_SPECS"])

    static func resolvedStateSpecs(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    /// Declared only where `stateAllocationSpecs` bounds the state: the
    /// chained drafter with a chunked cold-head replay (an unchunked replay
    /// holds a whole-backlog head output until the round settles) and its
    /// history compacted (`compactsHistory`; without it a queued decode row
    /// keeps its whole batch's buffer alive after the batch's other requests
    /// finish, which no per-request rate bounds). Element
    /// bytes: the wider of the head's norm weights and the target's
    /// activation dtype, four when `DARKBLOOM_QWEN4_BF16_HIDDEN=0` lets the
    /// residual widen to float32.
    public var requestStateAllocationSpecs: [CBv2AuxiliaryAllocationSpec]? {
        guard
            Self.resolvedStateSpecs(
                modelType: target.configuration.modelType, override: Self.stateSpecsOverride),
            !Self.forceDoubleForward, primeChunkTokens > 0, compactsHistory
        else { return nil }
        let elementBytes =
            Qwen4ExpActivation.isEnabled()
            ? max(
                mtp.hyperConnectionMixer.hcNorm.weight.dtype.size,
                Qwen4ExpActivation.hiddenDType(from: target.model.embedTokens).size)
            : max(4, mtp.hyperConnectionMixer.hcNorm.weight.dtype.size)
        let index =
            Self.resolvedDeclareNative(
                modelType: target.configuration.modelType, override: Self.declareNativeOverride)
            ? headIndexPricing(activationBytes: elementBytes) : .envelope
        return Self.stateAllocationSpecs(
            configuration: target.configuration, layerCount: mtp.layers.count,
            elementBytes: elementBytes, contextCopy: usesContextCopy, index: index,
            backlog: backlogPricing)
    }

    /// `DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT`: the trusted hidden backlog is
    /// declared at what its buffers can hold (`BacklogPricing.tight`) instead
    /// of as a partitioned family at the allocator's worst ratio per row (2×
    /// for a 16 KiB row). Only where that bound holds: history compacted
    /// (`compactsHistory`, required by `requestStateAllocationSpecs`), every
    /// prompt cut on the target's fixed chunk grid
    /// (`CBv2ModelCapabilities.prefillPartitionIgnoresCompany`), and the decode
    /// rows of MTP steps compacted as well (`compactsStepObservedHistory`,
    /// which also requires `compactsHistory`). Unset: on
    /// for `qwen4_moe` targets, off for Flash-Next; `0/off` or `1/on` sets it
    /// for every Qwen4 target. Admission only: tokens and allocations are
    /// unchanged. Read once.
    static let backlogTightOverride: Bool? = parseSwitch(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT"])

    /// The allocator's bound on one buffer (`AllocationFootprintPolicy`):
    /// what a buffer of n bytes can occupy, at most n + `maximumExtraBytes`.
    struct BufferBound: Sendable {
        let upperBound: @Sendable (Int) -> Int?
        let maximumExtraBytes: Int

        init(upperBound: @escaping @Sendable (Int) -> Int?, maximumExtraBytes: Int) {
            self.upperBound = upperBound
            self.maximumExtraBytes = maximumExtraBytes
        }

        init?(policy: AllocationFootprintPolicy?) {
            guard let policy, let extra = policy.maximumExtraBytes, extra >= 0 else { return nil }
            self.init(upperBound: { policy.upperBound(byteCount: $0) }, maximumExtraBytes: extra)
        }
    }

    /// How `stateAllocationSpecs` declares the trusted hidden backlog.
    enum BacklogPricing: Sendable {
        /// A partitioned family: each row at the allocator's worst ratio for
        /// one row's bytes, padded by the queued views' foreign rows.
        case partitioned
        /// One family at what the backlog's buffers can hold under `bound`
        /// (`tightBacklogSpec`).
        case tight(BufferBound)
    }

    /// `DARKBLOOM_QWEN4_MTP_BACKLOG_MIRROR_COUPLED`: the tight backlog
    /// (`DARKBLOOM_QWEN4_MTP_BACKLOG_TIGHT`) only while the target's prompt
    /// mirror keeps its bytes inside admission
    /// (`Qwen4ExpPrefillMirror.reservesItsBytes`: charged, or off). A3B's
    /// tighter line leaves a mirrored prompt's 2,048 B a token per QSA layer
    /// to the charged mirror's own reservation (PROVIDER, b1 + b3 build: held
    /// memory 0.65 GiB above the line for one 128K prompt, 1.8 GiB at a 72 GiB
    /// cap, 8.0 GiB at 1M, each covered by that reservation). The charge's
    /// `off` rollback (`DARKBLOOM_QWEN4_PREFILL_MIRROR_CHARGED=0`, an uncharged
    /// mirror of up to 1/8 of memory across the 10 QSA layers) then declares
    /// the partitioned backlog again, the line before the tight backlog,
    /// instead of leaving that margin to a runbook pairing. Unset or an `on`
    /// word: wherever the tight backlog applies (it only ever narrows it);
    /// `0/off`: the tight backlog regardless of the mirror. Admission only:
    /// tokens and allocations are unchanged. Read once.
    static let backlogMirrorCoupledOverride: Bool? = parseSwitch(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_BACKLOG_MIRROR_COUPLED"])

    /// `.tight` when the switch (`override`, else the target family), the
    /// fixed prompt grid and both history compactions hold, the allocator's
    /// bound is known and, coupled (`mirrorCoupled`), the target's prompt
    /// mirror reserves its own bytes; otherwise `.partitioned`.
    static func resolvedBacklogPricing(
        modelType: String, override: Bool?, fixedPrefillGrid: Bool,
        stepHistoryCompacts: Bool, bufferBound: BufferBound?,
        mirrorCoupled: Bool = true, mirrorReservesItsBytes: Bool = true
    ) -> BacklogPricing {
        guard override ?? isMoETarget(modelType: modelType), fixedPrefillGrid,
            stepHistoryCompacts, let bufferBound,
            !mirrorCoupled || mirrorReservesItsBytes
        else { return .partitioned }
        return .tight(bufferBound)
    }

    var backlogPricing: BacklogPricing {
        Self.resolvedBacklogPricing(
            modelType: target.configuration.modelType, override: Self.backlogTightOverride,
            fixedPrefillGrid: target.configuration.cbv2Capabilities.prefillPartitionIgnoresCompany,
            stepHistoryCompacts: compactsStepObservedHistory,
            bufferBound: BufferBound(policy: Memory.allocationFootprintPolicy()),
            mirrorCoupled: Self.backlogMirrorCoupledOverride ?? true,
            mirrorReservesItsBytes: Qwen4ExpPrefillMirror.reservesItsBytes(
                modelType: target.configuration.modelType))
    }

    /// `DARKBLOOM_QWEN4_MTP_DECLARE_NATIVE`: the head's QSA index side-state
    /// is declared at the dtypes it stores (`headIndexPricing`), as the
    /// target's is (`Qwen4ExpQSAStateDeclaration`); off, at float32 keys and
    /// three int64 position planes (`IndexPricing.envelope`). Unset: on for
    /// `qwen4_moe` targets, off for Flash-Next; `0/off` or `1/on` sets it for
    /// every Qwen4 target. Admission only: tokens and allocations are
    /// unchanged. Read once.
    static let declareNativeOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DECLARE_NATIVE"])

    static func resolvedDeclareNative(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    /// Per-token bytes one head QSA layer's index side-state is priced at.
    struct IndexPricing: Equatable, Sendable {
        /// One raw index key value.
        var rawElementBytes: Int
        /// One pooled index value.
        var pooledElementBytes: Int
        /// A token's position ids.
        var positionBytes: Int

        /// Float32 keys and three int64 position planes, whatever the build
        /// stores.
        static let envelope = IndexPricing(
            rawElementBytes: 4, pooledElementBytes: 4,
            positionBytes: Qwen4ExpPrefillMemory.mropeCoordinateBytes)
    }

    /// The dtypes the head's QSA layers store (`Qwen4ExpQSAStateDeclaration`):
    /// raw keys at the wider of the head's activations (`activationBytes`)
    /// and each indexer projection's output dtype, the pooled bank also at
    /// the k-LayerNorm weights' dtype (a quantized module counts its scales,
    /// non-float scales count as float32), and positions at three int32
    /// planes, whatever the request.
    func headIndexPricing(activationBytes: Int) -> IndexPricing {
        let floor = max(DType.bfloat16.size, activationBytes)
        var raw = floor
        var pooled = floor
        for layer in mtp.layers {
            guard let indexer = layer.selfAttn?.indexer else { continue }
            let projection = Qwen4ExpQSAStateDeclaration.dtypeSources(indexer.indexQKProj)
            let keys = max(floor, Qwen4ExpQSAStateDeclaration.elementBytes(projection))
            raw = max(raw, keys)
            pooled = max(
                pooled, keys,
                Qwen4ExpQSAStateDeclaration.elementBytes(projection + [indexer.kLayerNorm.weight]))
        }
        return IndexPricing(
            rawElementBytes: raw, pooledElementBytes: pooled,
            positionBytes: Qwen4ExpQSAStateDeclaration.positionBytesPerToken)
    }

    /// `DARKBLOOM_QWEN4_MTP_HISTORY_COMPACT`: keep the request state within
    /// its own rows. (1) Ordinary-decode history queues each row as a view of
    /// its step's whole `[B, 1, W]` hidden, and a cohort round's committed
    /// rows as a view of its whole verify output: while a row goes without a
    /// round (a held grammar frame, depth zero, or any plan at the cohort cap)
    /// those views keep every batch neighbour's rows alive, also after the
    /// neighbours finish. Every `historyCompactViews` queued views are copied
    /// into one buffer of their own (`historyMaintenanceTargets`; the same
    /// rows in the same order, so drafts and tokens are unchanged). (2) The
    /// head's K/V rows grow in `cacheAllocationStep` steps instead of
    /// doubling. Unset: on for `qwen4_moe` targets, off for Flash-Next;
    /// `0/off` or `1/on` sets it for every Qwen4 target. Read once.
    static let historyCompactOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_HISTORY_COMPACT"])

    static func resolvedHistoryCompact(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    var compactsHistory: Bool {
        Self.resolvedHistoryCompact(
            modelType: target.configuration.modelType, override: Self.historyCompactOverride)
    }

    /// `DARKBLOOM_QWEN4_MTP_STEP_COMPACT`: the engine also compacts the queued
    /// history of rows an MTP step observed outside a round
    /// (`compactsStepObservedHistory`): seeds, non-drafting decode neighbours
    /// and prompt chunks. A seed or neighbour's row is a one-row view of the
    /// step's shared decode buffer, which it keeps alive; a row that seeds
    /// step after step queued one such view a step until its next round,
    /// beyond the declared backlog. With ordinary-decode history off
    /// (`DARKBLOOM_TTFT_QWEN_MTP_CHAINED=0`, `DARKBLOOM_QWEN4_MTP_ORDINARY_HISTORY=0`)
    /// every row of a cohort held at depth zero does (cohort cap, a protected
    /// span with grammar-aware MTP off: a Qwen4 target decodes no ineligible
    /// row beside speculation); with it on, decode rows of mixed prefill
    /// steps held at depth zero, until the next ordinary step. With it, those
    /// views are copied together every `historyCompactViews` as ordinary-decode
    /// history's are. Same rows in the same order; drafts are unchanged.
    /// Needs `compactsHistory`. Unset: on for `qwen4_moe` targets, off for
    /// Flash-Next; `1/on` any Qwen4 target, `0/off` off. Read once.
    static let stepCompactOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_STEP_COMPACT"])

    static func resolvedStepCompact(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var compactsStepObservedHistory: Bool {
        compactsHistory
            && (stepHistoryStorage.compactForTesting
                ?? Self.resolvedStepCompact(
                    modelType: target.configuration.modelType, override: Self.stepCompactOverride))
    }

    /// `DARKBLOOM_QWEN4_MTP_STEP_HISTORY_STORAGE`: a decode row inside an MTP
    /// step feeds history only when its KV takes speculative writes
    /// (`stepHistoryRequiresSpeculativeStorage`), as ordinary-decode history
    /// requires: such a row never drafts, so its history would only queue.
    /// Unset: on for `qwen4_moe` targets, off for Flash-Next; `1/on` any
    /// Qwen4 target, `0/off` off. Read once.
    static let stepHistoryStorageOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_STEP_HISTORY_STORAGE"])

    static func resolvedStepHistoryStorage(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    public var stepHistoryRequiresSpeculativeStorage: Bool {
        stepHistoryStorage.storageForTesting
            ?? Self.resolvedStepHistoryStorage(
                modelType: target.configuration.modelType,
                override: Self.stepHistoryStorageOverride)
    }

    /// Queued history fragments of at most this many rows are views a target
    /// step handed over (one decode row, or a round's committed rows).
    static let historyViewRows = maximumChainedDraftTokens + 1
    /// Queued views copied together into one buffer (`historyMaintenanceTargets`).
    static let historyCompactViews = 8
    /// Rows of one target buffer a queued view can keep alive: a decode batch
    /// (the provider qualifies at most 16 rows) or a cohort round's verify
    /// output (at most 8 rows of 6 columns).
    static let historySharedRowsBound = 48

    public func historyMaintenanceTargets(requestState: any CBv2MTPRequestState) -> [MLXArray] {
        guard let state = requestState as? RequestState, !state.isReleased, !state.roundInFlight
        else { return [] }
        var targets: [MLXArray] = []
        if !state.pendingTrimDetaches.isEmpty {
            targets.append(contentsOf: state.pendingTrimDetaches)
            state.pendingTrimDetaches.removeAll(keepingCapacity: true)
        }
        guard compactsHistory else { return targets }
        let views = Self.trailingHistoryViews(state.backlogTokens)
        let compacts =
            views >= Self.historyCompactViews
            && state.backlogHidden.count == state.backlogTokens.count
        historyMaintenanceWitness.record(trailingViews: views, compacted: compacts)
        guard compacts else { return targets }
        let start = state.backlogTokens.count - views
        let hidden = concatenated(Array(state.backlogHidden[start...]), axis: 1)
        let tokens = concatenated(Array(state.backlogTokens[start...]), axis: 1)
        state.backlogHidden.replaceSubrange(start..., with: [hidden])
        state.backlogTokens.replaceSubrange(start..., with: [tokens])
        Qwen4ExpHistoryCompaction.record(views: views)
        targets.append(contentsOf: [hidden, tokens])
        return targets
    }

    /// Trailing queued fragments short enough to be a step's views.
    static func trailingHistoryViews(_ tokens: [MLXArray]) -> Int {
        var count = 0
        for fragment in tokens.reversed() {
            guard fragment.dim(1) <= historyViewRows else { break }
            count += 1
        }
        return count
    }

    /// Host bytes a token can cost the context-copy index
    /// (`Qwen4ExpMTPContextCopy`) at worst: its token (4) and one end position
    /// (4), each in an array grown by doubling (16), and, when every 3-gram is
    /// new, a dictionary slot (16 at a load under 0.75 in a power-of-two
    /// table, 43), an array object (32 bytes of header, 48 allocated) and the
    /// table's growth copy (43): 150, rounded up.
    static let contextCopyBytesPerToken = 160

    /// The request state's buffer families, per request, with its history
    /// compacted (`compactsHistory`):
    /// - K and V of each head layer (`CBv2FullSequenceKV`): one allocation
    ///   each, grown in `cacheAllocationStep` steps, so it stays within the
    ///   rows held rounded up to a step plus one step; a growth keeps the old
    ///   and the new buffer live, and an append that cannot donate its buffer
    ///   copies it. Two allocations of `kvHeads × headDim` elements a token
    ///   in those steps, padded by a step and the in-flight drafts.
    /// - The QSA index side-state of each head layer: raw keys and position
    ///   ids grow in `Qwen4ExpPooledIndex.tokenStep` steps with at most one
    ///   step of headroom (`Qwen4ExpIndexCapacity.growthCapacity`), and a
    ///   rollback leaves a logical view whose next append rebuilds the bank:
    ///   current, successor and a non-donated copy. Pooled keys double from
    ///   one step of blocks: four. Priced at `index`: the dtypes the head
    ///   stores (`headIndexPricing`), or float32 keys and three int64
    ///   position planes (`IndexPricing.envelope`).
    /// - The trusted hidden backlog: committed target residual rows
    ///   (`hcCount × hiddenSize`) queued for the head as views of the
    ///   target's prefill-chunk, decode and verify outputs. Each committed row
    ///   is held at most once. `backlog`:
    ///   - `.partitioned`: independent buffers of any size, each row at the
    ///     allocator's worst ratio for its bytes. The padding covers the
    ///     target buffers still behind views: up to `historyCompactViews`
    ///     queued views, the frontier, the carry and a round's committed rows,
    ///     each at most `historySharedRowsBound` rows.
    ///   - `.tight(bound)` (`backlogPricing`): what the buffers hold. Prompt
    ///     rows are views of their own `[1, c, W]` chunk residual, and on the
    ///     fixed grid every chunk is whole (at least `historyCompactViews`
    ///     rows) but the prompt's last and a restore's first. Decode rows of
    ///     ordinary and MTP steps are copied into buffers of at least
    ///     `historyCompactViews` rows once that many queue
    ///     (`historyMaintenanceTargets`), and a restored prefix is one buffer.
    ///     So a row costs at most what a row of a buffer of at least
    ///     `historyCompactViews` rows can occupy (`tightBacklogSpec`). The
    ///     padding covers the rest: `historyCompactViews + 3` buffers behind
    ///     views (queued views, one being compacted, the frontier, the carry,
    ///     a round's committed rows), each of at most `historySharedRowsBound`
    ///     rows, and three short buffers' extra (the two partial chunks and a
    ///     restored prefix). One allocation. An MTP step can queue two views
    ///     for a row (a pending history carry, then the step's own row), so a
    ///     maintenance call can find `historyCompactViews + 1`: the extra one
    ///     is the carry moved into the backlog, which takes the carry's place
    ///     among the three rather than adding a buffer. The bound needs every
    ///     step that observes a row outside a round to compact it
    ///     (`compactsStepObservedHistory`).
    /// - Their token ids (int32), partitioned.
    /// - With `contextCopy`, the host context-copy index
    ///   (`contextCopyBytesPerToken`).
    /// Excluded, as the round's activations: the round's head outputs (at
    /// most one replay chunk of residual and mixed rows until the round
    /// settles) and a cold replay's feed (one chunk of at most
    /// `primeChunkTokens` rows joined at a time, freed before the next).
    static func stateAllocationSpecs(
        configuration c: Qwen4ExpTextConfiguration, layerCount: Int, elementBytes: Int,
        contextCopy: Bool, index: IndexPricing = .envelope, backlog: BacklogPricing = .partitioned
    ) -> [CBv2AuxiliaryAllocationSpec]? {
        let drafts = maximumChainedDraftTokens
        let step = Qwen4ExpPooledIndex.tokenStep
        let (kvElements, kvOverflow) = c.kvHeads.multipliedReportingOverflow(by: c.headDim)
        let (kvRow, kvRowOverflow) = kvElements.multipliedReportingOverflow(by: elementBytes)
        let (indexElements, indexOverflow) = max(1, c.indexerKVHeads)
            .multipliedReportingOverflow(by: c.indexerHeadDim)
        let (indexRow, indexRowOverflow) = indexElements.multipliedReportingOverflow(
            by: index.rawElementBytes)
        let (pooledValues, pooledOverflow) = indexElements.multipliedReportingOverflow(
            by: index.pooledElementBytes)
        let ratio = max(1, c.indexerCompressRatio)
        let (width, widthOverflow) = c.hcCount.multipliedReportingOverflow(by: c.hiddenSize)
        let (hiddenRow, hiddenRowOverflow) = width.multipliedReportingOverflow(by: elementBytes)
        guard layerCount > 0, elementBytes > 0, kvRow > 0, indexRow > 0, pooledValues > 0,
            hiddenRow > 0, index.positionBytes > 0,
            !kvOverflow, !kvRowOverflow, !indexOverflow, !indexRowOverflow, !pooledOverflow,
            !widthOverflow, !hiddenRowOverflow
        else { return nil }
        let pooledRow = (pooledValues + ratio - 1) / ratio
        let historyPadding = (historyCompactViews + 3) * historySharedRowsBound
        var specs: [CBv2AuxiliaryAllocationSpec] = []
        for _ in 0 ..< layerCount {
            for _ in 0 ..< 2 {
                specs.append(
                    .init(
                        bytesPerToken: kvRow, allocationCount: 2,
                        tokenGranularity: cacheAllocationStep,
                        tokenPadding: cacheAllocationStep + drafts))
            }
            specs.append(
                .init(
                    bytesPerToken: indexRow, allocationCount: 3, tokenGranularity: step,
                    tokenPadding: step + drafts))
            specs.append(
                .init(
                    bytesPerToken: index.positionBytes,
                    allocationCount: 3, tokenGranularity: step, tokenPadding: step + drafts))
            specs.append(
                .init(
                    bytesPerToken: pooledRow, allocationCount: 4, tokenGranularity: step,
                    tokenPadding: step + drafts))
        }
        switch backlog {
        case .partitioned:
            specs.append(
                .init(bytesPerToken: hiddenRow, tokenPadding: historyPadding, partitioned: true))
        case .tight(let bound):
            guard let backlog = tightBacklogSpec(hiddenRow: hiddenRow, bound: bound)
            else { return nil }
            specs.append(backlog)
        }
        specs.append(
            .init(
                bytesPerToken: MemoryLayout<Int32>.stride, tokenPadding: historyPadding,
                partitioned: true))
        if contextCopy {
            specs.append(.init(bytesPerToken: contextCopyBytesPerToken))
        }
        return declaredBytesPerToken(specs) == Int.max ? nil : specs
    }

    /// The backlog family under `.tight` (see `stateAllocationSpecs`). Rate:
    /// the most a row costs in a buffer of at least `historyCompactViews`
    /// rows under `bound`, scanned until `B(n) <= n + extra` rules out any
    /// larger buffer. Padding: `historyCompactViews + 3` buffers of
    /// `historySharedRowsBound` rows plus three buffers' extra, in rows of the
    /// rate. nil on overflow or an unknown bound.
    static func tightBacklogSpec(hiddenRow: Int, bound: BufferBound) -> CBv2AuxiliaryAllocationSpec?
    {
        let extra = bound.maximumExtraBytes
        guard hiddenRow > 0, extra >= 0 else { return nil }
        func ceilDiv(_ a: Int, _ b: Int) -> Int { a / b + (a % b == 0 ? 0 : 1) }
        var rate = hiddenRow
        var rows = historyCompactViews
        while true {
            let (bytes, overflow) = rows.multipliedReportingOverflow(by: hiddenRow)
            guard !overflow, let held = bound.upperBound(bytes) else { return nil }
            rate = max(rate, ceilDiv(held, rows))
            if hiddenRow + ceilDiv(extra, rows) <= rate { break }
            if rows > extra {
                // Every larger buffer costs at most one byte a row more.
                rate = max(rate, hiddenRow + 1)
                break
            }
            rows += 1
        }
        let (shared, sharedOverflow) = hiddenRow.multipliedReportingOverflow(
            by: historySharedRowsBound)
        guard !sharedOverflow, let buffer = bound.upperBound(shared) else { return nil }
        let (views, viewsOverflow) = buffer.multipliedReportingOverflow(by: historyCompactViews + 3)
        let (short, shortOverflow) = extra.multipliedReportingOverflow(by: 3)
        let (fixed, fixedOverflow) = views.addingReportingOverflow(short)
        guard !(viewsOverflow || shortOverflow || fixedOverflow) else { return nil }
        return .init(bytesPerToken: rate, tokenPadding: ceilDiv(fixed, rate))
    }

    /// Σ bytesPerToken × allocationCount: the linear rate beside the
    /// declared families. `Int.max` on overflow.
    static func declaredBytesPerToken(_ specs: [CBv2AuxiliaryAllocationSpec]) -> Int {
        var total = 0
        for spec in specs {
            let (bytes, overflow) = spec.bytesPerToken.multipliedReportingOverflow(
                by: spec.allocationCount)
            let (sum, sumOverflow) = total.addingReportingOverflow(bytes)
            if overflow || sumOverflow { return Int.max }
            total = sum
        }
        return total
    }
    public var requestStateTokenGranularity: Int { Self.cacheAllocationStep }
    public var requestStateTokenAllocationPadding: Int {
        Self.maximumChainedDraftTokens
    }

    static func cacheBytesPerToken(
        configuration: Qwen4ExpTextConfiguration,
        layerCount: Int,
        elementBytes: Int
    ) -> Int {
        let (headsByDimension, geometryOverflow) = configuration.kvHeads
            .multipliedReportingOverflow(by: configuration.headDim)
        let (kvElements, kvOverflow) = headsByDimension.multipliedReportingOverflow(by: 2)
        let (layerElements, layerOverflow) = kvElements.multipliedReportingOverflow(
            by: layerCount)
        let (bytes, byteOverflow) = layerElements.multipliedReportingOverflow(
            by: elementBytes)
        guard !geometryOverflow, !kvOverflow, !layerOverflow, !byteOverflow else {
            return Int.max
        }
        let sidecar = Qwen4ExpPrefillMemory.qsaSidecarBytesPerToken(
            indexerHeadDim: configuration.indexerHeadDim,
            compressRatio: configuration.indexerCompressRatio)
        let (withSidecar, sidecarOverflow) = bytes.addingReportingOverflow(
            sidecar * layerCount)
        return sidecarOverflow ? Int.max : withSidecar
    }

    static func stateBytesPerToken(
        configuration: Qwen4ExpTextConfiguration,
        layerCount: Int,
        cacheElementBytes: Int,
        hiddenElementBytes: Int
    ) -> Int {
        let cacheBytes = cacheBytesPerToken(
            configuration: configuration, layerCount: layerCount,
            elementBytes: cacheElementBytes)
        let residualWidth = configuration.hcCount * configuration.hiddenSize
        let (hiddenBytes, hiddenOverflow) =
            residualWidth
            .multipliedReportingOverflow(by: hiddenElementBytes)
        guard cacheBytes != Int.max, !hiddenOverflow else { return Int.max }
        let (withHidden, hiddenAdditionOverflow) = cacheBytes.addingReportingOverflow(
            hiddenBytes)
        let (withToken, tokenAdditionOverflow) = withHidden.addingReportingOverflow(
            MemoryLayout<Int32>.stride)
        return hiddenAdditionOverflow || tokenAdditionOverflow ? Int.max : withToken
    }

    public func makeRequestState() -> any CBv2MTPRequestState {
        RequestState(
            owner: ObjectIdentifier(self), caches: makeCache(),
            coldPromptReplayEligible: skipColdPromptReplay,
            contextCopy: usesContextCopy)
    }

    public func snapshotRequestState(
        _ requestState: any CBv2MTPRequestState
    ) throws -> Qwen4ExpMTPStateSnapshot {
        guard let state = requestState as? RequestState else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning received foreign request state")
        }
        guard !state.isReleased, !state.roundInFlight else {
            throw Qwen4ExpMTPStateError.lifecycle(
                "Qwen4 Lightning snapshot requires settled live state")
        }
        revertPrefold(state)
        guard state.backlogHidden.count == state.backlogTokens.count else {
            throw Qwen4ExpMTPStateError.lifecycle(
                "Qwen4 Lightning backlog arrays diverged")
        }
        var layers: [Qwen4ExpMTPSequenceSnapshot] = []
        layers.reserveCapacity(state.caches.count)
        for (index, cache) in state.caches.enumerated() {
            guard let layer = cache as? CBv2LayerCache, layer.rows.count == 1,
                let row = layer.rows[0] as? CBv2Qwen4IndexerRow
            else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning cache layer \(index) is not snapshot-capable")
            }
            if Qwen4ExpMTPFullSeqSDPA.modeEnabled { Qwen4ExpMTPFullSeqSDPA.syncOffset(layer) }
            CBv2Qwen4IndexerBind.harvest(layer, into: row)
            let kv = row.snapshot()
            let qsa = kv.offset > 0 ? try row.snapshotQwen4Indexer() : nil
            layers.append(
                Qwen4ExpMTPSequenceSnapshot(
                    layerIndex: index,
                    keys: kv.keys,
                    values: kv.values,
                    offset: kv.offset,
                    qwen4Indexer: qsa))
        }
        try validateBacklog(
            hidden: state.backlogHidden,
            tokens: state.backlogTokens,
            frontier: state.targetHiddenFrontier)
        let snapshot = Qwen4ExpMTPStateSnapshot(
            cacheLayers: layers,
            backlogHidden: state.backlogHidden,
            backlogTokens: state.backlogTokens,
            targetHiddenFrontier: state.targetHiddenFrontier,
            committedInputCount: state.committedInputCount,
            logicalInputBase: state.logicalInputBase)
        guard snapshot.committedInputCount >= 0 else {
            throw Qwen4ExpMTPStateError.lifecycle(
                "Qwen4 Lightning committed frontier overflowed")
        }
        return snapshot
    }

    public func restoreRequestState(
        from snapshot: Qwen4ExpMTPStateSnapshot
    ) throws -> any CBv2MTPRequestState {
        guard snapshot.cacheLayers.count == mtp.layers.count,
            snapshot.cacheLayers.enumerated().allSatisfy({ $0.offset == $0.element.layerIndex })
        else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning cache layer layout changed")
        }
        try validateBacklog(
            hidden: snapshot.backlogHidden,
            tokens: snapshot.backlogTokens,
            frontier: snapshot.targetHiddenFrontier)

        let caches = makeCache()
        var commonOffset: Int?
        for (layerSnapshot, cache) in zip(snapshot.cacheLayers, caches) {
            guard layerSnapshot.offset >= 0,
                layerSnapshot.offset <= target.configuration.maxPositionEmbeddings,
                layerSnapshot.keys.ndim == 4,
                layerSnapshot.values.ndim == 4,
                layerSnapshot.keys.shape == layerSnapshot.values.shape,
                layerSnapshot.keys.dim(0) == 1,
                layerSnapshot.keys.dim(1) == target.configuration.kvHeads,
                layerSnapshot.keys.dim(2) == layerSnapshot.offset,
                layerSnapshot.keys.dim(3) == target.configuration.headDim,
                let layer = cache as? CBv2LayerCache,
                layer.rows.count == 1,
                let row = layer.rows[0] as? CBv2Qwen4IndexerRow
            else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning cache tensor geometry changed")
            }
            if let existing = commonOffset, existing != layerSnapshot.offset {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning cache offsets diverged")
            }
            commonOffset = layerSnapshot.offset
            if layerSnapshot.offset > 0 {
                guard let qsa = layerSnapshot.qwen4Indexer else {
                    throw Qwen4ExpMTPStateError.incompatible(
                        "Qwen4 Lightning QSA side-state is missing")
                }
                _ = row.update(keys: layerSnapshot.keys, values: layerSnapshot.values)
                // Direct row rehydration advances the row's host offset but
                // not the layer cache's device-side RoPE offset. Recompose
                // while the QSA sidecar is still empty, then install it.
                layer.setRows(layer.rows)
                try row.restoreQwen4Indexer(qsa)
                guard CBv2Qwen4IndexerBind.restore(layer, from: row) else {
                    throw Qwen4ExpMTPStateError.incompatible(
                        "Qwen4 Lightning QSA side-state could not be rebound")
                }
            } else if layerSnapshot.qwen4Indexer != nil {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning empty cache has QSA side-state")
            }
        }
        let state = RequestState(
            owner: ObjectIdentifier(self), caches: caches,
            coldPromptReplayEligible: skipUnprimedRestoredReplay && commonOffset == 0
                && (checkpointPolicy.tailCodec || snapshot.logicalInputBase == 0),
            contextCopy: usesContextCopy)
        state.backlogHidden = snapshot.backlogHidden
        state.backlogTokens = snapshot.backlogTokens
        state.targetHiddenFrontier = snapshot.targetHiddenFrontier
        guard snapshot.logicalInputBase >= 0,
            snapshot.logicalInputBase <= snapshot.committedInputCount,
            snapshot.committedInputCount <= target.configuration.maxPositionEmbeddings
        else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning logical input frontier is invalid")
        }
        state.logicalInputBase = snapshot.logicalInputBase
        guard state.committedInputCount == snapshot.committedInputCount else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning committed input frontier changed")
        }
        return state
    }

    private func validateBacklog(
        hidden: [MLXArray],
        tokens: [MLXArray],
        frontier: MLXArray?
    ) throws {
        let width = target.configuration.hcCount * target.configuration.hiddenSize
        guard hidden.count == tokens.count else {
            throw Qwen4ExpMTPStateError.incompatible(
                "Qwen4 Lightning backlog pair count changed")
        }
        for (hiddenRows, tokenRows) in zip(hidden, tokens) {
            guard hiddenRows.ndim == 3, tokenRows.ndim == 2,
                hiddenRows.dim(0) == 1, tokenRows.dim(0) == 1,
                hiddenRows.dim(1) == tokenRows.dim(1),
                hiddenRows.dim(1) > 0,
                hiddenRows.dim(2) == width
            else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning backlog tensor geometry changed")
            }
        }
        if let frontier {
            guard frontier.shape == [1, 1, width] else {
                throw Qwen4ExpMTPStateError.incompatible(
                    "Qwen4 Lightning hidden frontier geometry changed")
            }
        }
    }

    public func observeCommittedTarget(
        _ observation: CBv2MTPCommittedTargetObservation,
        requestState: any CBv2MTPRequestState
    ) {
        guard let state = requestState as? RequestState else {
            preconditionFailure("Lightning MTP received foreign request state")
        }
        precondition(!state.isReleased, "Lightning MTP observed released request state")
        precondition(!state.roundInFlight, "Lightning MTP observed target during a round")
        revertPrefold(state)
        precondition(
            observation.tokens.ndim == 2 && observation.hidden.ndim == 3
                && observation.tokens.dim(0) == 1 && observation.hidden.dim(0) == 1
                && observation.tokens.dim(1) == observation.hidden.dim(1),
            "Lightning MTP target observation shape mismatch")
        precondition(
            observation.hidden.dim(-1) == target.configuration.hcCount
                * target.configuration.hiddenSize,
            "Lightning MTP target hidden must be the pre-mixer residual")

        let count = observation.tokens.dim(1)
        guard count > 0 else { return }

        if let frontier = state.targetHiddenFrontier {
            state.backlogHidden.append(frontier)
            state.backlogTokens.append(observation.tokens[0..., 0 ..< 1])
        }
        if count > 1 {
            state.backlogHidden.append(observation.hidden[0..., 0 ..< count - 1, 0...])
            state.backlogTokens.append(observation.tokens[0..., 1 ..< count])
        }
        state.targetHiddenFrontier =
            observation.hidden[0..., (count - 1) ..< count, 0...]
        if checkpointPolicy.trim { trimColdBacklogIfNeeded(state, observationCount: count) }
    }

    /// Trims a cold (`cacheOffset == 0`) request's backlog past `primeTokenLimit`
    /// as prompt chunks commit, advancing `logicalInputBase` by the dropped count
    /// so `committedInputCount` stays exact while releasing old prefill chunk
    /// residual buffers immediately instead of pinning full-prompt history.
    private func trimColdBacklogIfNeeded(_ state: RequestState, observationCount: Int) {
        let limit = primeTokenLimit
        guard limit > 0, state.cacheOffset == 0 else { return }
        let backlogCount = state.backlogInputCount
        let drop = backlogCount - limit
        guard drop > 0 else { return }
        let (nextBase, overflow) = state.logicalInputBase.addingReportingOverflow(drop)
        precondition(!overflow, "Lightning MTP logical input frontier overflowed")
        var remaining = drop
        var hiddenParts: [MLXArray] = []
        var tokenParts: [MLXArray] = []
        var detached: [MLXArray] = []
        for (hiddenRows, tokenRows) in zip(state.backlogHidden, state.backlogTokens) {
            let count = tokenRows.dim(1)
            if remaining >= count {
                remaining -= count
                continue
            }
            if remaining > 0 {
                // Detach the partial leading slice so it cannot pin an entire
                // multi-thousand-token prefill chunk residual buffer.
                let slicedHidden = hiddenRows[0..., remaining..., 0...]
                let slicedTokens = tokenRows[0..., remaining...]
                let detachedHidden = MLX.where(MLXArray(true), slicedHidden, slicedHidden)
                let detachedTokens = MLX.where(MLXArray(true), slicedTokens, slicedTokens)
                hiddenParts.append(detachedHidden)
                tokenParts.append(detachedTokens)
                detached.append(contentsOf: [detachedHidden, detachedTokens])
                remaining = 0
            } else {
                hiddenParts.append(hiddenRows)
                tokenParts.append(tokenRows)
            }
        }
        state.backlogHidden = hiddenParts
        state.backlogTokens = tokenParts
        state.logicalInputBase = nextBase
        if observationCount > 1, let frontier = state.targetHiddenFrontier {
            // Detach the 1-row frontier slice so it does not keep the chunk
            // residual buffer alive after the leading rows were dropped.
            let detachedFrontier = MLX.where(MLXArray(true), frontier, frontier)
            state.targetHiddenFrontier = detachedFrontier
            detached.append(detachedFrontier)
        }
        if !detached.isEmpty {
            state.pendingTrimDetaches = detached
        }
    }

    /// `DARKBLOOM_QWEN4_MTP_PRIME_AHEAD`: fold the observed prompt into the
    /// empty head inside the prompt's own step (`primeObservedPromptHistory`),
    /// so the first draft round feeds only its carry. Unset: on;
    /// `0/false/no/off`: the first round replays the prompt. Read once.
    static let primeAhead = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_PRIME_AHEAD")
    /// Shorter prompt histories stay with the first round.
    static let primeAheadMinimumTokens = 16

    /// The final prompt chunk was observed: run the head over the queued
    /// prompt pairs now (the same `moduleForward` the first round would run
    /// over them, without the carry, whose token is not sampled yet) and
    /// return the head's cache arrays, which join the prompt step's
    /// evaluation. Only the head's KV and index rows are needed; its outputs
    /// for these rows are never read (the first round drafts from the carry's
    /// row), so they are not evaluated. Applies only to an empty head whose
    /// policy replays the whole prompt (`Qwen4ExpMTPPriming`) within one
    /// replay chunk and the priming bound; otherwise nothing changes and the
    /// first round replays as before. Drafter state only: the target verifies
    /// every proposal, so committed tokens are unchanged.
    public func primeObservedPromptHistory(requestState: any CBv2MTPRequestState)
        -> [MLXArray]
    {
        guard Self.primeAhead, !Self.forceDoubleForward,
            let state = requestState as? RequestState, !state.isReleased,
            !state.roundInFlight, state.prefold == nil, state.primedPrompt == nil,
            state.cacheOffset == 0, state.logicalInputBase == 0,
            !state.backlogTokens.isEmpty,
            state.backlogHidden.count == state.backlogTokens.count,
            let frontier = state.targetHiddenFrontier,
            !shouldSkipColdPromptReplay(state), boundedPrimingDrop(state) == 0,
            !Qwen4ExpMTPPriming.needsChunking(
                backlog: state.backlogTokens, chunkTokens: primeChunkTokens),
            state.backlogInputCount >= Self.primeAheadMinimumTokens
        else { return [] }
        let hidden =
            state.backlogHidden.count == 1
            ? state.backlogHidden[0] : concatenated(state.backlogHidden, axis: 1)
        let tokens =
            state.backlogTokens.count == 1
            ? state.backlogTokens[0] : concatenated(state.backlogTokens, axis: 1)
        // Only the cache arrays below are evaluated: no Q projection
        // (`Qwen4ExpPrimeQueryFree`, checked at load).
        _ = Qwen4ExpPrimeQueryFree.$active.withValue(Qwen4ExpPrimeQueryFree.enabled) {
            moduleForward(hidden: hidden, tokens: tokens, cache: state.caches)
        }
        state.primedPrompt = (hidden, tokens, frontier)
        state.backlogHidden.removeAll(keepingCapacity: true)
        state.backlogTokens.removeAll(keepingCapacity: true)
        state.roundBaseOffset = state.cacheOffset
        state.roundValidHistoryOffset = state.cacheOffset
        state.coldPromptReplayEligible = false
        Qwen4ExpPrimeAheadInvocation.record(rows: tokens.dim(1))
        return state.caches.flatMap { $0.innerState() } + state.qwen4Sidecars
    }

    public func observeCommittedHostTokens(
        _ tokens: ArraySlice<Int>, startingAt start: Int,
        requestState: any CBv2MTPRequestState
    ) {
        guard let state = requestState as? RequestState, !state.isReleased else { return }
        if let maximum = tokens.lazy.filter({ $0 < Self.qwen4ControlTokenStart }).max() {
            state.maximumHostToken = max(state.maximumHostToken, maximum)
        }
        let lastTier = Self.qwen4MoEDraftVocabularyTiers.last!
        for (offset, token) in tokens.enumerated()
        where token >= lastTier && token < Self.qwen4ControlTokenStart {
            state.lastHighHostToken = max(state.lastHighHostToken, start + offset)
        }
        state.committedHostEnd = max(state.committedHostEnd, start + tokens.count)
        if let leading = Self.draftListLeadingRows {
            let listLimit = Self.draftListHighEnabled ? Self.qwen4ControlTokenStart : lastTier
            let prune = Self.draftListPruneMode != .off
            for (offset, token) in tokens.enumerated() where token >= leading && token < listLimit {
                if state.draftListIDs.insert(token).inserted {
                    state.draftListStale = true
                    state.draftListVersion &+= 1
                }
                if prune, start + offset >= state.draftListCountedEnd {
                    state.draftListCounts[token, default: 0] += 1
                    if let at = state.draftListRecent.firstIndex(of: token) {
                        state.draftListRecent.remove(at: at)
                    }
                    state.draftListRecent.append(token)
                    let keep = Self.draftListMaximumIDs * 2
                    if state.draftListRecent.count > keep {
                        state.draftListRecent.removeFirst(state.draftListRecent.count - keep)
                    }
                    state.draftListStale = true
                    state.draftListVersion &+= 1
                }
            }
            if prune {
                state.draftListCountedEnd = max(
                    state.draftListCountedEnd, start + tokens.count)
            }
        }
        state.contextCopy?.record(tokens, startingAt: start)
        state.cachedCopyProposal = nil
    }

    /// `DARKBLOOM_QWEN4_MTP_COPY_VS_HEAD=0` disables. When a short-match copy
    /// (6..11 tokens) is proposed and the prefolded head's first draft and its
    /// confidence are already finished (non-blocking check), let a confident
    /// head (`>= draftWidthGate.lo`) outvote a disagreeing short copy.
    static let copyVersusHead: Bool = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COPY_VS_HEAD")

    private static func isAvailableNow(_ array: MLXArray) -> Bool {
        var available = false
        return _mlx_array_is_available(&available, array.ctx) == 0 && available
    }

    private func headOutvotesShortCopy(_ state: RequestState, copyFirst: Int) -> Bool {
        guard Self.copyVersusHead, let prefold = state.prefold, prefold.keptRows != nil,
            let head = prefold.draft, let confidence = prefold.confidence,
            Self.isAvailableNow(head), Self.isAvailableNow(confidence)
        else { return false }
        let line = Self.draftWidthGate?.lo ?? Self.draftWidthGateDefaultLo
        return confidence.item(Float.self) >= line && head.item(Int32.self) != Int32(copyFirst)
    }

    public func copiedDraftCount(requestState: any CBv2MTPRequestState, limit: Int) -> Int {
        guard let state = requestState as? RequestState, !state.isReleased,
            !state.roundInFlight, let copy = state.contextCopy, !copy.isPaused, !copy.answerOnly
        else { return 0 }
        return gatedCopyProposal(state, copy: copy, limit: min(limit, maximumDraftTokens ?? limit))
            .drafts.count
    }

    /// `DARKBLOOM_QWEN4_MTP_COPY_STEP=N` (3 to 6; off by default): a request whose newest tokens
    /// repeat an earlier stretch of its own text, a JSON answer its thoughts already hold for
    /// one, gets a step of its own with up to `N` copied drafts while its neighbours sit that
    /// step out; never two such steps in a row in company. Requests with pictures then index
    /// their answer. Drafts only: the target verifies every one. Read once.
    static let copyStep: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_STEP"]
        guard let raw, let value = Int(raw.trimmingCharacters(in: .whitespaces)),
            (3 ... parityMaximumDraftTokens).contains(value)
        else { return 0 }
        return value
    }()
    /// The match such a step needs (`DARKBLOOM_QWEN4_MTP_COPY_STEP_MATCH`, 4 to 32, default 6)
    /// and the fewest drafts it is worth.
    static let copyStepMatch: Int = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_STEP_MATCH"]
        guard let raw, let value = Int(raw.trimmingCharacters(in: .whitespaces)),
            (4 ... 32).contains(value)
        else { return 6 }
        return value
    }()
    static let copyStepMinimum = 3

    /// The chances a request sits out after `misses` failed steps in a row: 4, 8, 16, then 32.
    /// The shift is capped, not its result: `2 << 62` is `Int.min`.
    static func copyStepPause(misses: Int) -> Int { 2 << min(max(misses, 0), 4) }

    public func planCopyStep(requestState: any CBv2MTPRequestState, limit: Int) -> Int {
        guard Self.copyStep > 0, let state = requestState as? RequestState, !state.isReleased,
            !state.roundInFlight, let copy = state.contextCopy
        else { return 0 }
        state.copyStepDrafts = []
        let (drafts, length) = copy.proposeStep(
            limit: min(limit, Self.copyStep), enter: Self.copyStepMatch)
        guard drafts.count >= Self.copyStepMinimum else { return 0 }
        guard state.copyStepQuiet == 0 else {
            state.copyStepQuiet -= 1
            return 0
        }
        state.copyStepDrafts = drafts
        state.copyStepShort = length < Qwen4ExpMTPContextCopy.enterMatch
        return drafts.count
    }

    public func dropCopyStep(requestState: any CBv2MTPRequestState) {
        (requestState as? RequestState)?.copyStepDrafts = []
    }

    public var plansCopySteps: Bool { Self.copyStep > 0 }

    /// `DARKBLOOM_QWEN4_MTP_COPY_STEP_ALONE=1`: only a request that writes alone takes them.
    /// Up to 6 rows (5 copied drafts) its window runs on the launches of its ordinary steps.
    public var copyStepsOnlyAlone: Bool { Self.copyStepAlone }
    static let copyStepAlone =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_STEP_ALONE"] == "1"

    /// Opt-in only: `DARKBLOOM_QWEN4_MTP_COPY_HEAD_WAIT=1` waits for the
    /// prefolded first draft; unset or `0` reads it only when already finished.
    /// Read per round.
    nonisolated(unsafe) static var copyHeadWaits: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_HEAD_WAIT"] == "1"
    /// Lab counters: head reads finished already / waited for / unknown
    /// (no prefolded draft, or not finished without waiting); copies opened
    /// from a tiny match; short copies the agreement gate closed.
    nonisolated(unsafe) static var copyHeadReady = 0
    nonisolated(unsafe) static var copyHeadWaited = 0
    nonisolated(unsafe) static var copyHeadUnknown = 0
    nonisolated(unsafe) static var copyHeadWaitSeconds = 0.0
    nonisolated(unsafe) static var copyTinyOpened = 0
    nonisolated(unsafe) static var copyShortClosed = 0

    /// The round's copy proposal with the head gates
    /// (`Qwen4ExpMTPContextCopy.proposeRound(limit:head:)`); the head is read
    /// at most once per round and the depth policy and the first draft step
    /// see the same answer.
    private func gatedCopyProposal(
        _ state: RequestState, copy: Qwen4ExpMTPContextCopy, limit: Int
    ) -> (drafts: [Int], short: Bool, tiny: Bool) {
        let hasPrefold = state.prefold?.keptRows != nil
        if let hit = state.cachedCopyProposal,
            hit.count == copy.count, hit.limit == limit, hit.hasPrefold == hasPrefold
        {
            return hit.proposal
        }
        let result: (drafts: [Int], short: Bool, tiny: Bool)
        if !Qwen4ExpMTPContextCopy.gatesOnHead {
            let p = copy.proposeRound(limit: limit)
            result = (p.drafts, p.short, false)
        } else {
            result = copy.proposeRound(
                limit: limit,
                head: { [self] in
                    if let cached = state.copyHead, cached.count == copy.count {
                        return cached.head
                    }
                    let head = prefoldedHead(state)
                    state.copyHead = (copy.count, head)
                    return head
                },
                consult: { [self] in consultedHead(state) })
        }
        state.cachedCopyProposal = (copy.count, limit, hasPrefold, result)
        return result
    }

    /// The head's first draft for a realigned copy (`realignedProposal`).
    /// After a full long copy the fold skipped the head (`Prefold.draft` is
    /// nil, `mixed` holds its input): score it now, as `consumePrefold` would
    /// if no copy came, and keep the result on the prefold so that it is not
    /// scored twice and the width gate sees its confidence. The host waits for
    /// the result (the cost of this source).
    private func consultedHead(_ state: RequestState) -> (token: Int, probability: Float)? {
        guard let prefold = state.prefold, prefold.keptRows != nil else { return nil }
        if prefold.draft == nil {
            guard let mixed = prefold.mixed else { return nil }
            let (draft, confidence) = draftToken(
                hidden: mixed, shortlist: nil, chained: true,
                maximumHostToken: state.maximumHostToken,
                recentHighTokens: state.recentHighTokens, requestState: state,
                captureConfidence: Self.draftWidthGate != nil)
            eval([draft] + [confidence].compactMap { $0 })
            prefold.draft = draft
            prefold.confidence = confidence
        }
        return prefoldedHead(state)
    }

    /// The prefolded first draft and its probability, read on the host.
    private func prefoldedHead(_ state: RequestState) -> (token: Int, probability: Float)? {
        guard let prefold = state.prefold, prefold.keptRows != nil,
            let head = prefold.draft, let confidence = prefold.confidence
        else {
            Self.copyHeadUnknown += 1
            return nil
        }
        if Self.isAvailableNow(head), Self.isAvailableNow(confidence) {
            Self.copyHeadReady += 1
        } else if Self.copyHeadWaits {
            let t0 = lmWallTimeNow()
            CBv2ReadbackSpin.spinUntilAvailable([head, confidence])
            Self.copyHeadWaitSeconds += lmWallTimeNow() - t0
            Self.copyHeadWaited += 1
        } else {
            Self.copyHeadUnknown += 1
            return nil
        }
        return (Int(head.item(Int32.self)), confidence.item(Float.self))
    }

    public func roundUsesCopiedDrafts(_ requestState: any CBv2MTPRequestState) -> Bool {
        guard let state = requestState as? RequestState else { return false }
        return state.roundInFlight && !state.roundCopy.isEmpty
    }

    /// `DARKBLOOM_QWEN4_MTP_COPY_STEP_DIRECT`: in a round copied to its full
    /// depth, a step that ran no head row has no GPU work to overlap, so the
    /// engine does not submit it on its own ahead of the target window.
    /// Submission only; `0/off` submits every step. Read once.
    static let copyStepDirect = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COPY_STEP_DIRECT")

    public func draftStepHasNoDeviceWork(
        _ requestState: any CBv2MTPRequestState, planned: Int
    ) -> Bool {
        guard Self.copyStepDirect, let state = requestState as? RequestState else { return false }
        return state.roundInFlight && state.roundStepCopied && state.roundCopy.count >= planned
    }

    /// `DARKBLOOM_QWEN4_MTP_CONTEXT_COPY`: propose a round's drafts by
    /// copying from the request's own committed tokens when its newest tokens
    /// repeat an earlier stretch (`Qwen4ExpMTPContextCopy`). Unset: on for
    /// `qwen4_moe` targets, off for Flash-Next; `1/true/yes/on` or
    /// `0/false/no/off` sets it for every Qwen4 target. Read once.
    /// `DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES=1`: rounds whose drafts
    /// are copied from the context count as depth cost samples again (the
    /// behaviour before they were excluded). Read once.
    static let copyRoundsAsSamples: Bool =
        parseSwitch(
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COPY_ROUNDS_AS_SAMPLES"])
        ?? false

    static let contextCopyOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_CONTEXT_COPY"])

    var usesContextCopy: Bool {
        Self.contextCopyOverride ?? Self.isMoETarget(modelType: target.configuration.modelType)
    }

    public func prepare(rows: [CBv2MTPRowCapture]) -> CBv2MTPPreparedCapture {
        UnusedPreparedCapture()
    }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, prepared: CBv2MTPPreparedCapture
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        preconditionFailure("Lightning MTP requires request-owned assistant state")
    }

    public func draftStep(
        tokens: MLXArray, hidden: MLXArray, shortlist: MLXArray?,
        requestState: any CBv2MTPRequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        guard let state = requestState as? RequestState else {
            preconditionFailure("Lightning MTP received foreign request state")
        }
        precondition(!state.isReleased, "Lightning MTP drafted with released request state")
        precondition(
            tokens.ndim == 2 && hidden.ndim == 3
                && tokens.dim(0) == 1 && tokens.dim(1) == 1
                && hidden.dim(0) == 1 && hidden.dim(1) == 1,
            "Lightning MTP draft input shape mismatch")

        if Self.forceDoubleForward {
            return legacyDoubleForwardDraftStep(tokens: tokens, hidden: hidden, state: state)
        }

        let isFirstStep = !state.roundInFlight
        if isFirstStep {
            // The same proposal the depth policy saw (`copiedDraftCount`).
            prepareRoundCopyIfNeeded(state)
        } else if state.roundDraftSteps < state.roundCopy.count {
            // A copied draft: the head's chain is not needed this round.
            precondition(
                state.roundDraftSteps < Self.maximumChainedDraftTokens,
                "Lightning MTP exceeded its five-step draft chain")
            let draft = MLXArray([Int32(state.roundCopy[state.roundDraftSteps])])
            state.roundRoots.append(draft)
            state.roundStepCopied = true
            if Self.roundLog { state.roundLogTokens.append(draft) }
            state.roundDraftSteps += 1
            return (draft, hidden)
        } else if state.roundDraftSteps == 1, let second = state.roundSecond {
            // On the device since the previous round was read.
            state.roundSecond = nil
            state.roundRoots.append(contentsOf: second.arrays)
            if Self.roundLog { state.roundLogTokens.append(second.draft) }
            state.roundDraftSteps = 2
            return (second.draft, second.residual)
        }
        if isFirstStep { state.heldPrefold = nil }
        if isFirstStep, state.prefold != nil {
            if let consumed = consumePrefold(tokens: tokens, hidden: hidden, state: state) {
                return consumed
            }
            revertPrefold(state)
        }
        if isFirstStep { Qwen4ExpMTPDraftProfile.beginRound() }
        let profiledStep = isFirstStep ? 0 : state.roundDraftSteps
        let profiledFeed = isFirstStep ? state.backlogInputCount + 1 : 1
        let (draft, lastResidual) = Qwen4ExpMTPDraftProfile.time(
            step: profiledStep, feedTokens: profiledFeed,
            {
                let output: (mixed: MLXArray, residual: MLXArray)
                if isFirstStep {
                    let skipsColdHistory = shouldSkipColdPromptReplay(state)
                    let dropped = skipsColdHistory ? 0 : boundedPrimingDrop(state)
                    if !skipsColdHistory
                        && (dropped > 0
                            || Qwen4ExpMTPPriming.needsChunking(
                                backlog: state.backlogTokens, chunkTokens: primeChunkTokens))
                    {
                        prepareRound(
                            tokens: tokens, hidden: hidden, state: state,
                            skippedColdInputCount: dropped)
                        let feed = Self.trustedSuffix(
                            hidden: state.roundTrustedHidden, tokens: state.roundTrustedTokens,
                            dropping: dropped)
                        let feedCount = feed.tokens.reduce(0) { $0 + $1.dim(1) }
                        if Qwen4ExpMTPPriming.validatedChunkTokens(primeChunkTokens) > 0,
                            feedCount > primeChunkTokens
                        {
                            output = Qwen4ExpMTPPriming.forward(
                                hidden: feed.hidden, tokens: feed.tokens,
                                chunkTokens: primeChunkTokens,
                                forward: { hidden, tokens in
                                    self.moduleForward(
                                        hidden: hidden, tokens: tokens, cache: state.caches)
                                },
                                materialize: { output in
                                    // Drain the graph including B1 sidecars at chunk boundaries.
                                    // Original trusted observations stay owned until settlement.
                                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                                    eval(
                                        [output.mixed, output.residual]
                                            + state.cacheRoots)
                                })
                        } else {
                            output = moduleForwardLast(
                                hidden: feed.hidden.count == 1
                                    ? feed.hidden[0] : concatenated(feed.hidden, axis: 1),
                                tokens: feed.tokens.count == 1
                                    ? feed.tokens[0] : concatenated(feed.tokens, axis: 1),
                                cache: state.caches)
                        }
                    } else {
                        let feed = beginRound(
                            tokens: tokens, hidden: hidden, state: state,
                            skipColdPromptReplay: skipsColdHistory)
                        output = moduleForwardLast(
                            hidden: feed.hidden, tokens: feed.tokens, cache: state.caches)
                    }
                } else {
                    precondition(
                        state.roundDraftSteps < Self.maximumChainedDraftTokens,
                        "Lightning MTP exceeded its five-step draft chain")
                    output = moduleForwardLast(
                        hidden: hidden, tokens: tokens, cache: state.caches,
                        isSpeculativeDraft: true)
                }
                let lastResidual = output.residual[0..., (output.residual.dim(1) - 1)..., 0...]
                let lastMixed = output.mixed[0..., (output.mixed.dim(1) - 1)..., 0...]
                let draft =
                    isFirstStep && !state.roundCopy.isEmpty
                    ? MLXArray([Int32(state.roundCopy[0])])
                    : draftToken(
                        hidden: lastMixed, shortlist: shortlist, chained: !isFirstStep,
                        maximumHostToken: state.maximumHostToken,
                        recentHighTokens: state.recentHighTokens, requestState: state,
                        depth: isFirstStep ? 1 : state.roundDraftSteps + 1
                    ).token
                state.roundRoots.append(contentsOf: [lastResidual, lastMixed, draft])
                if Self.roundLog {
                    if isFirstStep { state.roundLogTokens.append(tokens.reshaped([-1])) }
                    state.roundLogTokens.append(draft)
                }
                state.roundDraftSteps += 1
                return (draft, lastResidual)
            },
            targets: { result in
                [result.0, result.1] + state.cacheRoots
            })

        if isFirstStep {
            state.roundValidHistoryOffset = state.cacheOffset
        }
        return (draft, lastResidual)
    }

    /// A cohort draft step (`maximumSpeculativeBatch` > 1): on step 0, when
    /// every row holds a finalized prefold from the prior round's verify
    /// window, consumes all prefolds in place (zero new GPU work); otherwise
    /// falls back to per-row `draftStep` without reverting any row's prefold.
    /// On later steps, runs the head's decoder layer once for every row over a
    /// transient bank of the rows' own caches and scores proposals through the
    /// shared draft vocabulary prefix (or multi-row target head) instead of the
    /// full-vocab stock linear.
    /// `DARKBLOOM_QWEN4_MTP_COHORT_DRAFTS=0` drafts row by row.
    public func draftRowsStep(
        tokens: [MLXArray], hiddens: [MLXArray], shortlists: [MLXArray?],
        requestStates: [any CBv2MTPRequestState]
    ) -> (tokens: [MLXArray], hiddens: [MLXArray])? {
        let rows = tokens.count
        guard Self.cohortDrafts, !Self.forceDoubleForward, rows > 1,
            rows <= Qwen4ExpMultirow.maximumRows, target.model.exactMultirow,
            mtp.layers.count == 1, hiddens.count == rows, shortlists.count == rows,
            requestStates.count == rows
        else { return nil }
        var states: [RequestState] = []
        var layers: [CBv2LayerCache] = []
        states.reserveCapacity(rows)
        layers.reserveCapacity(rows)
        for requestState in requestStates {
            guard let state = requestState as? RequestState, !state.isReleased,
                state.caches.count == 1,
                let layer = state.caches[0] as? CBv2LayerCache, layer.rows.count == 1
            else { return nil }
            states.append(state)
            layers.append(layer)
        }
        guard Set(states.map { ObjectIdentifier($0) }).count == rows else { return nil }
        for (token, hidden) in zip(tokens, hiddens) {
            guard token.shape == [1, 1], hidden.ndim == 3, hidden.dim(0) == 1, hidden.dim(1) == 1
            else { return nil }
        }

        // Step 0 fast path: consume every row's finalized prefold together so
        // concurrent cohorts skip serial backlog replay and step-0 head reads.
        if states.allSatisfy({ !$0.roundInFlight }) {
            guard
                zip(states, shortlists).allSatisfy({ state, shortlist in
                    shortlist == nil && consumablePrefold(for: state) != nil
                })
            else { return nil }
            var drafts: [MLXArray] = []
            var residuals: [MLXArray] = []
            drafts.reserveCapacity(rows)
            residuals.reserveCapacity(rows)
            for row in 0 ..< rows {
                let state = states[row]
                prepareRoundCopyIfNeeded(state)
                guard
                    let consumed = consumePrefold(
                        tokens: tokens[row], hidden: hiddens[row], state: state)
                else {
                    preconditionFailure(
                        "Lightning MTP cohort prefold consumption failed after precheck")
                }
                // Several requests draft their second step together.
                dropSecondDraft(state)
                drafts.append(consumed.tokens)
                residuals.append(consumed.hidden)
            }
            Qwen4ExpMTPCohortDraftInvocation.record(rows: rows)
            return (drafts, residuals)
        }

        for state in states {
            guard state.roundInFlight,
                state.roundDraftSteps < Self.maximumChainedDraftTokens
            else { return nil }
        }
        // If every row is covered by its context-copy sequence, emit directly
        // without running the MTP layer or LM head.
        if states.allSatisfy({ $0.roundDraftSteps < $0.roundCopy.count }) {
            var drafts: [MLXArray] = []
            drafts.reserveCapacity(rows)
            for state in states {
                let draft = MLXArray([Int32(state.roundCopy[state.roundDraftSteps])])
                state.roundRoots.append(draft)
                if Self.roundLog { state.roundLogTokens.append(draft) }
                state.roundDraftSteps += 1
                drafts.append(draft)
            }
            Qwen4ExpMTPCohortDraftInvocation.record(rows: rows)
            return (drafts, hiddens)
        }
        // Each request cache's index side-state lives on its row between calls.
        for layer in layers {
            if Qwen4ExpMTPFullSeqSDPA.modeEnabled { Qwen4ExpMTPFullSeqSDPA.syncOffset(layer) }
            CBv2Qwen4IndexerBind.harvest(layer, into: layer.rows[0])
        }
        let bank = CBv2LayerCache(
            layerIndex: layers[0].layerIndex, kind: layers[0].kind,
            rows: layers.map { $0.rows[0] })
        let output = mtp(
            hidden: concatenated(hiddens, axis: 0),
            nextTokenIds: concatenated(tokens, axis: 0),
            embedTokens: target.model.embedTokens,
            cache: [bank])
        bank.setRows([])
        // The rows advanced through the transient bank: rebuild each request
        // cache's offsets and index side-state from its own row.
        for layer in layers {
            _ = CBv2Qwen4IndexerBind.restore(layer, from: layer.rows[0])
            layer.setRows(layer.rows)
        }
        let drafts = draftRowsTokens(
            mixed: output.mixed, shortlists: shortlists, states: states, chained: true)
        var residuals: [MLXArray] = []
        residuals.reserveCapacity(rows)
        for (row, state) in states.enumerated() {
            let residual = output.residual[row ..< row + 1]
            let mixed = output.mixed[row ..< row + 1]
            state.roundRoots.append(contentsOf: [residual, mixed, drafts[row]])
            if Self.roundLog { state.roundLogTokens.append(drafts[row]) }
            state.roundDraftSteps += 1
            residuals.append(residual)
        }
        Qwen4ExpMTPCohortDraftInvocation.record(rows: rows)
        return (drafts, residuals)
    }

    private func prepareRoundCopyIfNeeded(_ state: RequestState) {
        guard let copy = state.contextCopy else { return }
        if !state.copyStepDrafts.isEmpty {
            state.roundCopy = state.copyStepDrafts
            state.roundCopyShort = state.copyStepShort
            state.copyStepRound = true
        } else if copy.answerOnly {
            state.roundCopy = []
        } else if copy.isPaused {
            copy.notePausedProposal()
            state.roundCopy = []
        } else {
            state.roundCopy = copy.propose(
                limit: maximumDraftTokens ?? Self.defaultMaximumDraftTokens)
        }
    }

    private func consumablePrefold(for state: RequestState) -> Prefold? {
        guard let prefold = state.prefold, let kept = prefold.keptRows,
            !state.roundInFlight, state.backlogTokens.isEmpty, state.backlogHidden.isEmpty,
            state.targetHiddenFrontier == nil,
            state.cacheOffset == prefold.baseOffset + kept + (prefold.second == nil ? 0 : 1),
            (prefold.committedTokens?.dim(1) ?? 0) == kept - 1
        else { return nil }
        return prefold
    }

    private func batchedHeadLogits(_ mixed: MLXArray) -> MLXArray {
        if target.configuration.tieWordEmbeddings {
            return target.maskReserved(target.model.embedTokens.asLinear(mixed))
        }
        if let head = target.lmHead {
            if Qwen4ExpMultirowHead.applies(modelType: target.configuration.modelType) {
                return target.maskReserved(
                    Qwen4ExpMultirowHead.logits(head, mixed, multiToken: true))
            }
            return target.maskReserved(head(mixed))
        }
        return headLogits(mixed)
    }

    private func draftRowsTokens(
        mixed: MLXArray, shortlists: [MLXArray?], states: [RequestState], chained: Bool,
        parallelPick: Bool = false
    ) -> [MLXArray] {
        let rows = states.count
        var drafts = [MLXArray?](repeating: nil, count: rows)
        var headRows: [Int] = []
        headRows.reserveCapacity(rows)
        let ownLists = Self.cohortDraftLists && rows <= 4 && !parallelPick
        if ownLists { CBv2WayCounts.took(.draftLists, rows) }
        for row in 0 ..< rows {
            let state = states[row]
            if chained && state.roundDraftSteps < state.roundCopy.count {
                drafts[row] = MLXArray([Int32(state.roundCopy[state.roundDraftSteps])])
            } else if ownLists, shortlists[row] == nil {
                let proposal = draftToken(
                    hidden: mixed[row ..< row + 1], shortlist: nil, chained: true,
                    maximumHostToken: state.maximumHostToken,
                    recentHighTokens: state.recentHighTokens, requestState: state,
                    captureConfidence: !chained
                        && draftSettings.secondDraftFloor(requests: rows) != nil,
                    depth: chained ? state.roundDraftSteps + 1 : 1)
                drafts[row] = proposal.token
                if !chained { state.cohortConfidence = proposal.confidence }
            } else if let shortlist = shortlists[row] {
                drafts[row] =
                    draftToken(
                        hidden: mixed[row ..< row + 1], shortlist: shortlist, chained: chained,
                        maximumHostToken: state.maximumHostToken
                    ).token
            } else {
                headRows.append(row)
            }
        }
        if !headRows.isEmpty {
            let subMixed =
                headRows.count == rows
                ? mixed : concatenated(headRows.map { mixed[$0 ..< $0 + 1] }, axis: 0)
            let tiers = headRows.map {
                draftVocabularyRows(
                    maximumHostToken: states[$0].maximumHostToken,
                    recentHighTokens: states[$0].recentHighTokens)
            }
            let logits: MLXArray
            if chained || draftsEveryStepFromPrefix,
                tiers.allSatisfy({ $0 != nil }),
                let sharedRows = tiers.compactMap({ $0 }).max(),
                let prefix = leadingRowLogits(hidden: subMixed, rows: sharedRows)
            {
                logits = prefix
            } else {
                logits = batchedHeadLogits(subMixed)
            }
            let scores = logits[0..., -1, 0...]
            let ids: MLXArray
            if parallelPick, !chained, rows == 3, headRows.count == rows,
                let picked = Self.parallelTrioPick(scores)
            {
                ids = picked
            } else {
                ids = argMax(scores, axis: -1).asType(.int32)
            }
            for (index, row) in headRows.enumerated() {
                drafts[row] = ids[index ..< index + 1]
            }
        }
        return drafts.map { draft in
            guard let draft else {
                preconditionFailure("Lightning MTP cohort draft missing token for row")
            }
            return draft
        }
    }

    // Identical vocabulary, mask and tie break. Never reduce the scored tier.
    static func parallelTrioPick(_ scores: MLXArray) -> MLXArray? {
        guard scores.ndim == 2, scores.dim(0) == 3, scores.dim(1) >= 8192,
            scores.dim(1) <= 248_320,
            scores.dtype == .bfloat16 || scores.dtype == .float32
                || scores.dtype == .float16
        else { return nil }
        return CBv2ParallelArgMax.pick(scores)?.tokens
    }

    static let cohortDrafts = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_COHORT_DRAFTS")

    /// `DARKBLOOM_QWEN4_MTP_COHORT_DRAFT_LISTS=1`: two to four requests score their drafts on
    /// their own compact lists, as one request does, not together on the wide prefix. Drafts only.
    static let cohortDraftLists =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COHORT_DRAFT_LISTS"] == "1"

    /// `DARKBLOOM_QWEN4_MTP_COHORT_SECOND_DRAFT=P` or `P2,P3`: two (P2) or three (P3) requests
    /// draft a second token in the rounds where their first drafts' probabilities average at
    /// least this value. Needs `COHORT_DRAFT_LISTS`. Drafts only: the target verifies every one.
    /// `COHORT_THIRD_DRAFT`: the same for a third one, on top of the second.
    /// A head with floors of its own replaces them (`Qwen4ExpDrafter`).
    static func draftFloors(_ raw: String?) -> [Float?]? {
        let values = (raw ?? "").split(separator: ",", omittingEmptySubsequences: false).map {
            Float($0.trimmingCharacters(in: .whitespaces)).flatMap { $0 > 0 && $0 <= 1 ? $0 : nil }
        }
        return values.count > 2 || values.allSatisfy { $0 == nil } ? nil : values
    }

    private static let secondDraftFloors =
        readsCohortDepth
        ? draftFloors(
            ProcessInfo.processInfo.environment[Qwen4ExpDrafter.secondDraftKey]) : nil
    private static let thirdDraftFloors =
        readsCohortDepth
        ? draftFloors(
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_COHORT_THIRD_DRAFT"]) : nil
    private static var readsCohortDepth: Bool { cohortDraftLists && draftWidthGate != nil }

    private func beginRound(
        tokens: MLXArray, hidden: MLXArray, state: RequestState,
        skipColdPromptReplay: Bool
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        let skipped = skipColdPromptReplay ? state.backlogInputCount : 0
        prepareRound(
            tokens: tokens, hidden: hidden, state: state,
            skippedColdInputCount: skipped)
        // Match the unprimed cold behavior: seed the empty assistant head with
        // only the current trusted carry. The full backlog remains round-owned
        // until commit so discard can restore it byte-for-byte.
        if skipped > 0 { return (tokens, hidden) }
        if state.roundTrustedTokens.count == 1 {
            return (state.roundTrustedTokens[0], state.roundTrustedHidden[0])
        }
        let feedTokens = concatenated(state.roundTrustedTokens, axis: 1)
        let feedHidden = concatenated(state.roundTrustedHidden, axis: 1)
        return (feedTokens, feedHidden)
    }

    private func prepareRound(
        tokens: MLXArray, hidden: MLXArray, state: RequestState,
        skippedColdInputCount: Int
    ) {
        precondition(!state.roundInFlight, "Lightning MTP round already in flight")
        precondition(
            state.backlogHidden.count == state.backlogTokens.count,
            "Lightning MTP trusted backlog diverged")

        state.roundBaseOffset = state.cacheOffset
        state.roundValidHistoryOffset = state.cacheOffset
        state.roundDraftSteps = 0
        state.roundSkippedColdInputCount = skippedColdInputCount
        state.roundInFlight = true
        state.roundTrustedHidden = state.backlogHidden
        state.roundTrustedTokens = state.backlogTokens
        state.backlogHidden.removeAll(keepingCapacity: true)
        state.backlogTokens.removeAll(keepingCapacity: true)

        state.roundTrustedHidden.append(hidden)
        state.roundTrustedTokens.append(tokens)
        state.targetHiddenFrontier = nil
    }

    /// `DARKBLOOM_QWEN4_MTP_PRIME_TOKENS=<n>`: an empty (cold) assistant head
    /// replays at most the newest `n` trusted pairs; older ones count as
    /// skipped cold inputs exactly like the carry-only policy's. Bounds the
    /// head's one-time catch-up after a long prompt or a restored prefix (one
    /// head layer over the history, in `primeChunkTokens` chunks, delays the
    /// first round). `0` replays the whole history. Read once.
    static let primeTokensOverride: Int? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PRIME_TOKENS"],
            let value = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)), value >= 0
        else { return nil }
        return value
    }()
    static let qwen4MoEPrimeTokens = 512

    static func resolvedPrimeTokens(
        modelType: String, override: Int?, shortPrime: Bool = false
    ) -> Int {
        override
            ?? (isMoETarget(modelType: modelType) ? (shortPrime ? qwen4MoEPrimeTokens : 4096) : 0)
    }

    /// Oldest trusted pairs a cold head skips under the priming bound.
    private func boundedPrimingDrop(_ state: RequestState) -> Int {
        let limit = primeTokenLimit
        guard limit > 0, state.cacheOffset == 0 else { return 0 }
        let (total, overflow) = state.backlogInputCount.addingReportingOverflow(1)
        guard !overflow, total > limit else { return 0 }
        return total - limit
    }

    /// The trusted fragments without their first `dropping` pairs.
    static func trustedSuffix(
        hidden: [MLXArray], tokens: [MLXArray], dropping: Int
    ) -> (hidden: [MLXArray], tokens: [MLXArray]) {
        var remaining = max(0, dropping)
        var hiddenParts: [MLXArray] = []
        var tokenParts: [MLXArray] = []
        for (hiddenRows, tokenRows) in zip(hidden, tokens) {
            let count = tokenRows.dim(1)
            if remaining >= count {
                remaining -= count
                continue
            }
            if remaining > 0 {
                hiddenParts.append(hiddenRows[0..., remaining..., 0...])
                tokenParts.append(tokenRows[0..., remaining...])
                remaining = 0
            } else {
                hiddenParts.append(hiddenRows)
                tokenParts.append(tokenRows)
            }
        }
        return (hiddenParts, tokenParts)
    }

    private func shouldSkipColdPromptReplay(_ state: RequestState) -> Bool {
        skipColdPromptReplay
            && state.coldPromptReplayEligible
            && state.cacheOffset == 0
            && state.backlogInputCount > 0
    }

    private typealias DraftProposal = (token: MLXArray, confidence: MLXArray?)

    private static func draftConfidence(_ row: MLXArray) -> MLXArray {
        let scored = row.asType(.float32)
        return exp(scored.max(axis: -1) - logSumExp(scored, axis: -1)).reshaped([1])
    }

    private func draftToken(
        hidden: MLXArray, shortlist: MLXArray?, chained: Bool = false,
        maximumHostToken: Int = -1, recentHighTokens: Bool = false,
        requestState: RequestState? = nil, captureConfidence: Bool = false, depth: Int = 1
    ) -> DraftProposal {
        if let shortlist {
            let logits = shortlistLogits(hidden: hidden, ids: shortlist)
            let token = shortlist[argMax(logits[0..., -1, 0...], axis: -1)].asType(.int32)
            return (token, nil)
        }
        if let rows = draftVocabularyRows(
            maximumHostToken: maximumHostToken, recentHighTokens: recentHighTokens),
            chained || draftsEveryStepFromPrefix
        {
            if let state = requestState,
                let proposal = draftListProposal(
                    state, hidden: hidden, prefixRows: rows, captureConfidence: captureConfidence,
                    depth: depth)
            {
                return proposal
            }
            if let logits = leadingRowLogits(hidden: hidden, rows: rows) {
                let row = logits[0..., -1, 0...]
                let k = Qwen4ExpDraftDepthList.rescores(
                    depth: depth, modelType: target.configuration.modelType)
                let token =
                    k != 0
                    ? rescoredDraft(hidden: hidden, row: row, columns: nil, k: k, leading: rows)
                    : nil
                Qwen4ExpDraftDepthList.record(
                    depth: depth, leading: rows, rescoredStep: token != nil)
                return (
                    token ?? Self.draftPick(row),
                    captureConfidence ? Self.draftConfidence(row) : nil
                )
            }
        } else if Self.draftListHighEnabled, Self.draftVocabularyOverride == nil,
            Self.isMoETarget(modelType: target.configuration.modelType),
            chained || draftsEveryStepFromPrefix
        {
            // Recent ordinary token in [151,680, 248,044): keep the compact
            // draft list whenever it fits, else fall back to the 4-bit 248,044-
            // row bank (272.5 MiB) instead of the 6-bit full head (394.1 MiB).
            let highRows = Self.qwen4ControlTokenStart
            if let state = requestState,
                let proposal = draftListProposal(
                    state, hidden: hidden, prefixRows: highRows,
                    captureConfidence: captureConfidence, depth: depth)
            {
                return proposal
            }
            if let logits = leadingRowLogits(hidden: hidden, rows: highRows) {
                let row = logits[0..., -1, 0...]
                let k = Qwen4ExpDraftDepthList.rescores(
                    depth: depth, modelType: target.configuration.modelType)
                let token =
                    k != 0
                    ? rescoredDraft(hidden: hidden, row: row, columns: nil, k: k, leading: highRows)
                    : nil
                Qwen4ExpDraftDepthList.record(
                    depth: depth, leading: highRows, rescoredStep: token != nil)
                return (
                    token ?? Self.draftPick(row),
                    captureConfidence ? Self.draftConfidence(row) : nil
                )
            }
        }
        let row = headLogits(hidden)[0..., -1, 0...]
        return (Self.draftPick(row), captureConfidence ? Self.draftConfidence(row) : nil)
    }

    /// `argMax(rows, axis: -1)` as int32 for draft logits `[B, V]`, split over
    /// many threadgroups (`CBv2ParallelArgMax`, MLX's ArgMax comparator, so the
    /// same ids). MLX's argmax reduces each row in one threadgroup.
    /// Opt-in only: `DARKBLOOM_QWEN4_MTP_DRAFT_PICK=1`; unset keeps MLX's argmax.
    static func draftPick(_ rows: MLXArray) -> MLXArray {
        if draftPickEnabled, let picked = CBv2ParallelArgMax.pick(rows) {
            return picked.tokens
        }
        return argMax(rows, axis: -1).asType(.int32)
    }

    static let draftPickEnabled: Bool =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_PICK"]) ?? false

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB`: a round's chained draft steps
    /// score only the first rows of the quantized head (a contiguous view:
    /// that share of the bytes a full-head draft reads) while every committed
    /// target token of the request so far is below that row count. A request
    /// that commits a later id moves to a larger prefix, then the whole head
    /// (control tokens, `qwen4ControlTokenStart...`, do not count).
    /// Committed tokens remain target tokens; only which drafts are proposed
    /// can change. Unset: the smallest of `qwen4MoEDraftVocabularyTiers`
    /// above every committed token, for `qwen4_moe` targets (token ids follow
    /// BPE merge order: the 151,643-id Qwen2-era vocabulary carries English,
    /// code and CJK, later ids other scripts); off for Flash-Next. `<n>`
    /// (>= 1024) sets one prefix; `0/off` disables it.
    /// The first draft step of a round scores the same prefix for `qwen4_moe`
    /// targets (`DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_ALL=0` keeps the whole head
    /// for it; `=1` applies the prefix to the first step of any target).
    /// Read once.
    static let draftVocabularyOverride: Int?? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB"]
        else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["0", "off", "false", "no"].contains(value) { return .some(nil) }
        guard let rows = Int(value), rows >= 1024 else { return nil }
        return .some(rows)
    }()
    static let draftVocabularyEveryStepOverride: Bool? = parseSwitch(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_ALL"])

    static func resolvedDraftVocabularyEveryStep(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    var draftsEveryStepFromPrefix: Bool {
        Self.resolvedDraftVocabularyEveryStep(
            modelType: target.configuration.modelType,
            override: Self.draftVocabularyEveryStepOverride)
    }
    /// Head-row prefixes (64-row multiples) a `qwen4_moe` draft may score.
    static let qwen4MoEDraftVocabularyTiers = [65_536, 98_304, 131_072, 151_680]
    /// First control-token id of the Qwen3.5/Qwen4 tokenizer (248,044
    /// `<|endoftext|>` ... 248,076; ordinary BPE ids end at 248,043). Chat
    /// templates put `<|im_start|>` and friends in every prompt, so control
    /// tokens never select a head-row prefix (a draft scored on a prefix then
    /// cannot propose one; the target still commits it).
    static let qwen4ControlTokenStart = 248_044

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_CAP`: once a `qwen4_moe` request
    /// commits an id past the last tier (151,680: the Qwen2-era vocabulary),
    /// its drafts keep scoring that tier instead of all 248,320 head rows, so
    /// one rare token does not raise every later draft step's head read from
    /// 310 MB to 508 MB for the rest of the request. Drafts cannot propose
    /// those later ids; the target still commits them. On unless
    /// `0/false/no/off` (the whole head, the old rule). Read once.
    static let draftVocabularyCap: Bool =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_VOCAB_CAP"])
        ?? true

    static func resolvedDraftVocabularyRows(
        modelType: String, override: Int??, maximumHostToken: Int, capped: Bool = false,
        recentHighTokens: Bool = false
    ) -> Int? {
        if let override {
            guard let rows = override, maximumHostToken < rows else { return nil }
            return rows
        }
        guard isMoETarget(modelType: modelType) else { return nil }
        return qwen4MoEDraftVocabularyTiers.first { maximumHostToken < $0 }
            ?? (capped && !recentHighTokens ? qwen4MoEDraftVocabularyTiers.last : nil)
    }

    /// A request that committed a token past the last tier within this many
    /// committed tokens scores the whole head (`DRAFT_VOCAB_CAP` otherwise
    /// pins it to the last tier for the rest of the request, so text living
    /// in ids above it could never be proposed). Drafts only.
    static let recentHighWindow = 32

    private func draftVocabularyRows(maximumHostToken: Int, recentHighTokens: Bool) -> Int? {
        Self.resolvedDraftVocabularyRows(
            modelType: target.configuration.modelType, override: Self.draftVocabularyOverride,
            maximumHostToken: maximumHostToken, capped: Self.draftVocabularyCap,
            recentHighTokens: recentHighTokens)
    }

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_HEAD_BITS`: draft steps that score a
    /// head-row prefix read a 4-bit (affine, group 64) copy of the head's
    /// first `qwen4MoEDraftVocabularyTiers.last` rows, made once from the
    /// quantized head (dequantize, requantize), instead of the head's own
    /// (6/8-bit) rows. Only drafts read it; the target verifies with its own
    /// head, so outputs are unchanged and only which drafts are proposed can
    /// change. Unset: built for `qwen4_moe` targets and read by the compact
    /// draft list only (a head-row prefix draft reads them only with `4`:
    /// `draftHeadBits`), off for Flash-Next; `4` enables for any target;
    /// `0/off/false/no` disables it. Read once.
    static let draftHeadBitsOverride: Int?? = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_HEAD_BITS"]
        else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["0", "off", "false", "no"].contains(value) { return .some(nil) }
        guard let bits = Int(value), bits == 4 else { return nil }
        return .some(bits)
    }()

    static func resolvedDraftHeadBits(modelType: String, override: Int??) -> Int? {
        if let override { return override }
        return isMoETarget(modelType: modelType) ? 4 : nil
    }

    static let draftHeadBits: Int? = draftHeadBitsOverride ?? nil
    static let draftHeadGroupSize = 64

    /// The draft-only low-bit head rows (`draftHeadBits`), built eagerly at
    /// assistant load (or lazily on first use for direct initializers).
    final class DraftHeadRows: @unchecked Sendable {
        let rows: Int
        let bits: Int
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
        let leadingSlices: [Int: (weight: MLXArray, scales: MLXArray, biases: MLXArray?)]
        // Set only during load, before this assistant is published.
        fileprivate var listQMV: Qwen4ExpDraftListQMV?

        init(rows: Int, bits: Int, weight: MLXArray, scales: MLXArray, biases: MLXArray?) {
            self.rows = rows
            self.bits = bits
            self.weight = weight
            self.scales = scales
            self.biases = biases
            var slices: [Int: (weight: MLXArray, scales: MLXArray, biases: MLXArray?)] = [:]
            var toEval: [MLXArray] = []
            for prefix in Set(
                [Qwen4ExpInlineMTPAssistant.draftListDefaultRows]
                    + Qwen4ExpInlineMTPAssistant.qwen4MoEDraftVocabularyTiers)
            where prefix > 0 && prefix < rows {
                let sw = weight[0 ..< prefix]
                let ss = scales[0 ..< prefix]
                let sb = biases.map { $0[0 ..< prefix] }
                slices[prefix] = (sw, ss, sb)
                toEval.append(sw)
                toEval.append(ss)
                if let sb { toEval.append(sb) }
            }
            if !toEval.isEmpty { eval(toEval) }
            self.leadingSlices = slices
        }
    }

    /// Requantizes the head's first rows to `bits` once (chunked, evaluated
    /// before returning); nil when the head cannot be requantized (it is not
    /// affine-quantized, its width is not a multiple of the group).
    static func makeDraftHeadRows(_ head: QuantizedLinear, rows requested: Int, bits: Int)
        -> DraftHeadRows?
    {
        let rows = min(requested, head.weight.dim(0))
        let width = head.weight.dim(1) * 32 / head.bits
        guard rows > 0, head.mode == .affine, head.bias == nil, bits < head.bits,
            width % draftHeadGroupSize == 0
        else { return nil }
        var weights: [MLXArray] = []
        var scales: [MLXArray] = []
        var biases: [MLXArray] = []
        let chunk = 16 * 1024
        var start = 0
        while start < rows {
            let end = min(start + chunk, rows)
            let dense = dequantized(
                head.weight[start ..< end], scales: head.scales[start ..< end],
                biases: head.biases.map { $0[start ..< end] },
                groupSize: head.groupSize, bits: head.bits, mode: head.mode)
            let q = quantized(dense, groupSize: draftHeadGroupSize, bits: bits, mode: .affine)
            guard let b = q.biases else { return nil }
            eval(q.wq, q.scales, b)
            weights.append(q.wq)
            scales.append(q.scales)
            biases.append(b)
            start = end
        }
        let w = concatenated(weights, axis: 0)
        let sc = concatenated(scales, axis: 0)
        let bi = concatenated(biases, axis: 0)
        eval(w, sc, bi)
        return DraftHeadRows(rows: rows, bits: bits, weight: w, scales: sc, biases: bi)
    }

    private func prepareDraftHeadRows() {
        guard !target.configuration.tieWordEmbeddings,
            let head = target.lmHead as? QuantizedLinear,
            head.bias == nil
        else { return }
        if let low = draftHeadRows(head), low.scales.dtype == .bfloat16,
            let leading = Self.draftListLeadingRows, leading == 49_152, low.rows >= leading,
            let prefix = draftVocabularyRows(maximumHostToken: 0, recentHighTokens: false),
            prefix > leading, prefix < head.weight.dim(0)
        {
            Qwen4ExpDraftListPick.preCheck()
            low.listQMV = Qwen4ExpDraftListQMV.prepare(
                low, confidenceGate: Self.draftWidthGate != nil,
                rescoreHead: head,
                rescoreK: Qwen4ExpDraftDepthList.resolvedRescoreK(
                    modelType: target.configuration.modelType))
        }
    }

    private func draftHeadRows(_ head: QuantizedLinear) -> DraftHeadRows? {
        guard
            let bits = Self.resolvedDraftHeadBits(
                modelType: target.configuration.modelType, override: Self.draftHeadBitsOverride)
        else { return nil }
        draftHeadLock.lock()
        defer { draftHeadLock.unlock() }
        if let made = draftHeadStorage.rows { return made }
        if draftHeadStorage.refused { return nil }
        let requestedRows =
            Self.draftListHighEnabled
            ? Self.qwen4ControlTokenStart : Self.qwen4MoEDraftVocabularyTiers.last!
        let made = Self.makeDraftHeadRows(head, rows: requestedRows, bits: bits)
        draftHeadStorage.rows = made
        draftHeadStorage.refused = made == nil
        return made
    }

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_LIST_HIGH=0` limits the 4-bit draft head and
    /// compact draft list to 151,680 rows (falling back to the 6-bit full head
    /// on recent ordinary tokens in `[151_680, 248_044)`).
    static let draftListHighEnabled = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_DRAFT_LIST_HIGH")

    /// `DARKBLOOM_QWEN4_MTP_LIST_CAP_PER_DEPTH=0` applies the draft-list cap
    /// (`draftListMaximumIDs`) before filtering against each depth's `leading` rows.
    static let draftListCapPerDepthEnabled = enabledUnlessOff(
        "DARKBLOOM_QWEN4_MTP_LIST_CAP_PER_DEPTH")

    private static let draftListDefaultRows = 49_152

    /// `DARKBLOOM_QWEN4_MTP_DRAFT_LIST`: a one-row draft step scores the
    /// low-bit draft rows' first 49,152 rows plus the rows of
    /// every id the request has committed (prompt and output) at or past
    /// them, instead of the whole head-row prefix, whenever that list is the
    /// smaller. Each listed row is the same QMV as in the prefix and the
    /// columns keep ascending id order, so the draft equals the prefix draft
    /// whenever that id is listed; ids outside the list cannot be proposed.
    /// Committed tokens remain target tokens. `0/off/false/no` keeps the
    /// prefix. Read once.
    static let draftListLeadingRows: Int? = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_DRAFT_LIST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let raw, ["0", "off", "false", "no"].contains(raw) { return nil }
        return draftListDefaultRows
    }()

    /// Committed ids past the leading rows a request may list (4,096 unless
    /// `DARKBLOOM_QWEN4_MTP_LIST_IDS` or pruning sets it); beyond that its
    /// drafts score the head-row prefix.
    static let draftListMaximumIDs = Qwen4ExpDraftDepthList.maximumIDs

    /// `DARKBLOOM_QWEN4_MTP_LIST_PRUNE` (default off): when a request has
    /// committed more distinct ids past the leading rows than the compact
    /// list can carry, select at most `draftListMaximumIDs` committed high ids
    /// (by recency, frequency, or half frequency + half recency) and keep the
    /// compact 4-bit 49,152 + 64-row list instead of abandoning it and
    /// scoring the whole head-row prefix. Drafts only: the target verifies
    /// every draft, so committed tokens and target values are unchanged.
    /// `1/true/yes/on/mix`: half frequency + half recency; `recent`: most
    /// recently committed distinct ids; `freq`: most committed occurrences.
    /// Unset, `0`, `off`: exact deployed behavior. Read once.
    enum DraftListPruneMode: String {
        case off
        case recent
        case freq
        case mix
    }

    static func parsedDraftListPruneMode(_ raw: String?) -> DraftListPruneMode {
        let value = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch value {
        case "1", "true", "yes", "on", "mix": return .mix
        case "recent": return .recent
        case "freq": return .freq
        default: return .off
        }
    }

    static let draftListPruneMode: DraftListPruneMode = parsedDraftListPruneMode(
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_LIST_PRUNE"])

    /// The ids a pruned compact draft list carries, ascending: at most
    /// `limit` committed ids in `[leading, rows)`. Pure and deterministic.
    static func prunedDraftListIDs(
        mode: DraftListPruneMode, leading: Int, rows: Int, limit: Int,
        recent: [Int], counts: [Int: Int]
    ) -> [Int] {
        guard mode != .off, limit > 0 else { return [] }
        func eligible(_ token: Int) -> Bool { token >= leading && token < rows }
        var recencyRank: [Int: Int] = [:]
        recencyRank.reserveCapacity(recent.count)
        for (index, token) in recent.enumerated() { recencyRank[token] = index }
        let byFrequency = counts.keys.filter(eligible).sorted { lhs, rhs in
            let lc = counts[lhs] ?? 0
            let rc = counts[rhs] ?? 0
            if lc != rc { return lc > rc }
            let lr = recencyRank[lhs] ?? -1
            let rr = recencyRank[rhs] ?? -1
            if lr != rr { return lr > rr }
            return lhs < rhs
        }
        var selected: [Int] = []
        var seen = Set<Int>()
        func add(_ token: Int) {
            guard selected.count < limit, eligible(token), seen.insert(token).inserted else {
                return
            }
            selected.append(token)
        }
        switch mode {
        case .off:
            return []
        case .recent:
            for token in recent.reversed() { add(token) }
        case .freq:
            for token in byFrequency { add(token) }
        case .mix:
            let half = max(1, (limit + 1) / 2)
            for token in byFrequency {
                if selected.count >= half { break }
                add(token)
            }
            for token in recent.reversed() { add(token) }
        }
        return selected.sorted()
    }

    private nonisolated(unsafe) static let draftListDefaultBase: MLXArray = {
        let base = MLXArray(Array(Int32(0) ..< Int32(draftListDefaultRows)))
        eval(base)
        return base
    }()

    private static func draftListBase(_ leading: Int) -> MLXArray {
        if leading == draftListDefaultRows { return draftListDefaultBase }
        return MLXArray(Array(Int32(0) ..< Int32(leading)))
    }

    private func draftListProposal(
        _ state: RequestState, hidden: MLXArray, prefixRows: Int, captureConfidence: Bool,
        depth: Int = 1
    ) -> DraftProposal? {
        guard let leadingDefault = Self.draftListLeadingRows,
            hidden.dim(-1) > 0, hidden.size == hidden.dim(-1),
            !target.configuration.tieWordEmbeddings,
            let head = target.lmHead as? QuantizedLinear, head.bias == nil,
            prefixRows < head.weight.dim(0),
            let low = draftHeadRows(head),
            let lowBiases = low.biases
        else { return nil }
        let leading = min(
            Qwen4ExpDraftDepthList.leading(depth: depth, default: leadingDefault), low.rows)
        let pruneMode = Self.draftListPruneMode
        // Text that keeps committing new ids past the leading rows (other
        // scripts) drafts from the whole prefix again, unless the compact list
        // is pruned to its listed rows.
        if !Self.draftListCapPerDepthEnabled, pruneMode == .off {
            guard state.draftListIDs.count <= Self.draftListMaximumIDs else { return nil }
        }
        let list =
            state.draftListCaches[leading]
            ?? {
                let made = Qwen4ExpDraftListCache()
                state.draftListCaches[leading] = made
                return made
            }()
        if list.version != state.draftListVersion {
            // Sorted only once it fits: a request past the cap pays one pass.
            var ids: [Int] = state.draftListIDs.filter { $0 >= leading && $0 < low.rows }
            if ids.count > Self.draftListMaximumIDs, pruneMode != .off {
                ids = Self.prunedDraftListIDs(
                    mode: pruneMode, leading: leading, rows: low.rows,
                    limit: Self.draftListMaximumIDs, recent: state.draftListRecent,
                    counts: state.draftListCounts)
            } else if Self.draftListCapPerDepthEnabled, ids.count > Self.draftListMaximumIDs {
                list.exceededCap = true
                list.rows = nil
                list.columns = nil
                list.distinctColumns = 0
                list.listedIDs = nil
                list.version = state.draftListVersion
                return nil
            } else {
                ids.sort()
            }
            let listedIDs = ids
            if pruneMode != .off, !list.exceededCap, list.listedIDs == listedIDs,
                list.rows != nil || listedIDs.isEmpty
            {
                list.version = state.draftListVersion
            } else {
                list.exceededCap = false
                list.distinctColumns = leading + ids.count
                // Whole 64-row blocks: the last id repeats (a later column with
                // the same logit never wins the first-index argmax).
                if let last = ids.last {
                    let padded = Qwen4ExpDraftDepthList.paddedRows(distinct: ids.count)
                    ids += repeatElement(last, count: padded - ids.count)
                }
                list.columns = nil
                if ids.isEmpty {
                    list.rows = nil
                } else {
                    let distinct = list.distinctColumns - leading
                    let entries = MLXArray([Int32(distinct)] + ids.map { Int32($0) })
                    let index = entries[1...]
                    list.rows = (
                        take(low.weight, index, axis: 0), take(low.scales, index, axis: 0),
                        take(lowBiases, index, axis: 0), entries
                    )
                }
                list.listedIDs = listedIDs
                list.version = state.draftListVersion
            }
        }
        guard !list.exceededCap else { return nil }
        let padded = list.rows?.weight.dim(0) ?? 0
        guard leading + padded < prefixRows else { return nil }
        let k = Qwen4ExpDraftDepthList.rescores(
            depth: depth, modelType: target.configuration.modelType)
        // The three lazy gathers above are needed only on the stock path.
        if k == 0, leading == 49_152, padded == 0 || padded == 64,
            let result = low.listQMV?.apply(
                hidden, entries: list.rows?.entries, confidence: captureConfidence)
        {
            Qwen4ExpDraftDepthList.record(depth: depth, leading: leading, rescoredStep: false)
            return result
        }
        // Single-TG fused finish + Top-K + exact 6-bit pinned-head rescore
        // (2 launches total instead of 18+ launches). Falls through to the
        // multi-launch path below when disabled or declined at load.
        if k > 0, leading == 49_152, padded == 0 || padded == 64,
            let rescored = low.listQMV?.applyRescored(
                hidden, entries: list.rows?.entries, confidence: captureConfidence, k: k)
        {
            Qwen4ExpDraftDepthList.record(depth: depth, leading: leading, rescoredStep: true)
            return rescored
        }
        // Exact rescoring inside the fused DraftListQMV path: keep the fused
        // single-pass pick and its confidence, and rescore the per-SIMD-group
        // best candidates with the pinned head's own rows. The fused QMV and
        // pick are not bypassed; only the candidate rescore is added.
        if k > 0, leading == 49_152, padded == 0 || padded == 64,
            let fused = low.listQMV?.applyWithCandidates(
                hidden, entries: list.rows?.entries, confidence: captureConfidence)
        {
            if let ids = fusedTopCandidateIDs(
                peak: fused.candidatePeak, best: fused.candidateBest,
                entries: list.rows?.entries, k: k),
                let rescored = rescoredCandidates(
                    hidden: hidden,
                    ids: concatenated(
                        [fused.token.reshaped([1]).asType(.int32), ids], axis: 0))
            {
                Qwen4ExpDraftDepthList.record(
                    depth: depth, leading: leading, rescoredStep: true)
                return (rescored, fused.confidence)
            }
            Qwen4ExpDraftDepthList.record(depth: depth, leading: leading, rescoredStep: false)
            return (fused.token, fused.confidence)
        }
        // Only cache immutable views. Each call projects the current hidden row.
        let bank =
            list.prefix
            ?? {
                if let slice = low.leadingSlices[leading], let sb = slice.biases {
                    return (weight: slice.weight, scales: slice.scales, biases: sb)
                }
                return (
                    weight: low.weight[0 ..< leading], scales: low.scales[0 ..< leading],
                    biases: lowBiases[0 ..< leading]
                )
            }()
        if list.prefix == nil { list.prefix = bank }
        let logits = quantizedMM(
            hidden, bank.weight, scales: bank.scales, biases: bank.biases,
            transpose: true, groupSize: Self.draftHeadGroupSize, bits: low.bits, mode: .affine)
        let tail = list.rows.map { listed in
            quantizedMM(
                hidden, listed.weight, scales: listed.scales, biases: listed.biases,
                transpose: true, groupSize: Self.draftHeadGroupSize, bits: low.bits, mode: .affine)
        }
        if k == 0,
            let picked = Qwen4ExpDraftListPick.apply(
                logits, tail: tail, entries: list.rows?.entries, confidence: captureConfidence)
        {
            Qwen4ExpDraftDepthList.record(depth: depth, leading: leading, rescoredStep: false)
            return picked
        }
        let row = (tail.map { concatenated([logits, $0], axis: -1) } ?? logits).reshaped([1, -1])
        if let listed = list.rows, list.columns == nil {
            list.columns = concatenated(
                [Self.draftListBase(leading), listed.entries[1...]], axis: 0)
        }
        let rescored =
            k != 0
            ? rescoredDraft(hidden: hidden, row: row, columns: list.columns, k: k, leading: leading)
            : nil
        Qwen4ExpDraftDepthList.record(depth: depth, leading: leading, rescoredStep: rescored != nil)
        let token =
            rescored
            ?? {
                let picked = Self.draftPick(row)
                return list.columns.map { take($0, picked).asType(.int32) } ?? picked
            }()
        guard captureConfidence else { return (token, nil) }
        let n = list.distinctColumns
        return (token, Self.draftConfidence(n < row.dim(-1) ? row[0..., 0 ..< n] : row))
    }

    /// The ids of the `k` highest per-SIMD-group candidates from the fused
    /// DraftListQMV partial kernel. `best` encodes a finite winner as
    /// `0x80000000 | column`, a NaN as its column, and none as `0xffffffff`.
    private func fusedTopCandidateIDs(
        peak: MLXArray, best: MLXArray, entries: MLXArray?, k: Int
    ) -> MLXArray? {
        let count = peak.size
        guard count > 0, k > 0, best.size == count else { return nil }
        let valid = best .!= MLXArray(UInt32.max)
        let peaks = MLX.where(valid, peak, MLXArray(-Float.infinity))
        let takeK = min(k, count)
        let top = argPartition(-peaks, kth: takeK - 1)[0 ..< takeK]
        let encoded = take(best, top)
        let cols = encoded & MLXArray(UInt32(0x7fff_ffff))
        let ids: MLXArray
        if let entries {
            let isPrefix = cols .< MLXArray(UInt32(49_152))
            let tailIndex = MLX.where(
                isPrefix, MLXArray(UInt32(0)),
                cols - UInt32(49_152) + UInt32(1))
            let safeTail = MLX.where(
                tailIndex .< MLXArray(UInt32(entries.size)), tailIndex, MLXArray(UInt32(0)))
            let tailIDs = take(entries, safeTail.asType(DType.int32))
            ids = MLX.where(isPrefix, cols, tailIDs).asType(DType.int32)
        } else {
            ids = cols.asType(DType.int32)
        }
        return ids
    }

    /// The pinned head's exact argmax over the given candidate ids.
    private func rescoredCandidates(hidden: MLXArray, ids: MLXArray) -> MLXArray? {
        guard let head = target.lmHead as? QuantizedLinear, head.bias == nil,
            !target.configuration.tieWordEmbeddings, ids.size > 0
        else { return nil }
        let exact = quantizedMM(
            hidden.reshaped([1, -1]), take(head.weight, ids, axis: 0),
            scales: take(head.scales, ids, axis: 0),
            biases: head.biases.map { take($0, ids, axis: 0) },
            transpose: true, groupSize: head.groupSize, bits: head.bits, mode: head.mode)
        let best = argMax(exact.reshaped([-1]), axis: 0)
        return take(ids, best).reshaped([1])
    }

    /// The pinned head's exact argmax over the `k` best 4-bit candidates of
    /// `row` (`columns` maps a row position to its id; nil: position = id).
    /// `k == Qwen4ExpDraftDepthList.blockMode`: the best of every 1,024-row
    /// block of the `leading` rows plus every later column.
    private func rescoredDraft(
        hidden: MLXArray, row: MLXArray, columns: MLXArray?, k: Int, leading: Int
    ) -> MLXArray? {
        guard let head = target.lmHead as? QuantizedLinear, head.bias == nil,
            !target.configuration.tieWordEmbeddings, k != 0
        else { return nil }
        let flat = row.reshaped([-1])
        let positions: MLXArray
        if k == Qwen4ExpDraftDepthList.blockMode {
            guard leading % 1024 == 0, leading <= flat.dim(0) else { return nil }
            let blocks = leading / 1024
            let winners =
                argMax(flat[0 ..< leading].reshaped([blocks, 1024]), axis: -1).asType(.int32)
                + MLXArray(Int32(0) ..< Int32(blocks)) * 1024
            positions =
                flat.dim(0) > leading
                ? concatenated([winners, MLXArray(Int32(leading) ..< Int32(flat.dim(0)))])
                : winners
        } else {
            let count = min(k, flat.dim(0))
            positions = argPartition(-flat.asType(.float32), kth: count - 1)[0 ..< count]
        }
        let ids = (columns.map { take($0, positions) } ?? positions).asType(.int32)
        let exact = quantizedMM(
            hidden.reshaped([1, -1]), take(head.weight, ids, axis: 0),
            scales: take(head.scales, ids, axis: 0),
            biases: head.biases.map { take($0, ids, axis: 0) },
            transpose: true, groupSize: head.groupSize, bits: head.bits, mode: head.mode)
        let best = argMax(exact.reshaped([-1]), axis: 0)
        return take(ids, best).reshaped([1])
    }

    private func leadingRowLogits(hidden: MLXArray, rows: Int) -> MLXArray? {
        guard !target.configuration.tieWordEmbeddings,
            let head = target.lmHead as? QuantizedLinear,
            head.bias == nil, rows < head.weight.dim(0)
        else { return nil }
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
        let bits: Int
        let groupSize: Int
        let mode: QuantizationMode
        if let low = draftHeadRows(head), let draftBits = Self.draftHeadBits, rows <= low.rows {
            weight = low.weight[0 ..< rows]
            scales = low.scales[0 ..< rows]
            biases = low.biases.map { $0[0 ..< rows] }
            bits = draftBits
            groupSize = Self.draftHeadGroupSize
            mode = .affine
        } else {
            weight = head.weight[0 ..< rows]
            scales = head.scales[0 ..< rows]
            biases = head.biases.map { $0[0 ..< rows] }
            bits = head.bits
            groupSize = head.groupSize
            mode = head.mode
        }
        let vectorCount = hidden.dim(-1) > 0 ? hidden.size / hidden.dim(-1) : 0
        if vectorCount >= 2, mode == .affine, let biases,
            let fast = Qwen4ExpAffineQMV.tryMatmul(
                x: hidden, weight: weight, scales: scales, biases: biases,
                bits: bits, groupSize: groupSize,
                multiToken: true,
                multiTokenRows: Qwen4ExpMultirowHead.rowsPerSimdgroup,
                tile: false)
        {
            return fast
        }
        return quantizedMM(
            hidden, weight, scales: scales, biases: biases,
            transpose: true, groupSize: groupSize, bits: bits, mode: mode)
    }

    private func legacyDoubleForwardDraftStep(
        tokens: MLXArray, hidden: MLXArray, state: RequestState
    ) -> (tokens: MLXArray, hidden: MLXArray) {
        precondition(!state.roundInFlight, "Lightning MTP round already in flight")
        let feed = beginRound(
            tokens: tokens, hidden: hidden, state: state,
            skipColdPromptReplay: shouldSkipColdPromptReplay(state))
        let output = moduleForward(
            hidden: feed.hidden, tokens: feed.tokens, cache: state.caches)
        let lastResidual = output.residual[0..., (output.residual.dim(1) - 1)..., 0...]
        let lastMixed = output.mixed[0..., (output.mixed.dim(1) - 1)..., 0...]
        let draft = argMax(headLogits(lastMixed)[0..., -1, 0...], axis: -1).asType(.int32)
        state.roundRoots.append(contentsOf: [lastResidual, lastMixed, draft])
        state.roundDraftSteps = 1
        state.roundValidHistoryOffset = state.cacheOffset

        eval([draft, lastResidual] + state.cacheRoots)
        _ = forward(
            hidden: lastResidual, tokens: draft.reshaped([1, 1]), cache: state.caches)
        return (draft, lastResidual)
    }

    public func evaluationTargets(
        for requestState: any CBv2MTPRequestState
    ) -> [MLXArray] {
        guard let state = requestState as? RequestState, !state.isReleased else {
            return []
        }
        // A full copy's window reads the stored keys from these targets.
        let submitted =
            CBv2MTPDraftsSubmittedOnce.active && !state.copiesFullLongWindow
            && state.cacheAppends.map { $0 == state.submittedCacheAppends } == true
        return (submitted ? [] : state.cacheRoots)
            + state.backlogHidden + state.backlogTokens
            + [state.targetHiddenFrontier].compactMap { $0 }
            + state.roundTrustedHidden + state.roundTrustedTokens + state.roundRoots
    }

    public func finalizeRound(
        requestState: any CBv2MTPRequestState,
        confirmedInputTokens: Int,
        committedDraftTokens: MLXArray,
        committedTargetHidden: MLXArray
    ) {
        if Qwen4ExpMTPNextState.reuseTargetMixedEnabled {
            Qwen4ExpMTPNextState.clearCachedTargetMixed()
        }
        guard let state = requestState as? RequestState else {
            preconditionFailure("Lightning MTP received foreign request state")
        }
        precondition(!state.isReleased, "Lightning MTP finalized released request state")
        precondition(state.roundInFlight, "Lightning MTP finalized without a round")
        precondition(
            (0 ... state.roundDraftSteps + 1).contains(confirmedInputTokens),
            "Lightning MTP confirmed prefix exceeds the draft round")
        precondition(
            committedDraftTokens.ndim == 2 && committedTargetHidden.ndim == 3
                && committedDraftTokens.dim(0) == 1
                && committedTargetHidden.dim(0) == 1
                && committedDraftTokens.dim(1) == committedTargetHidden.dim(1),
            "Lightning MTP committed target rows mismatch")
        let committedDraftCount = committedDraftTokens.dim(1)
        precondition(
            committedDraftCount <= state.roundDraftSteps
                && committedDraftCount <= max(0, confirmedInputTokens - 1),
            "Lightning MTP committed drafts exceed confirmed target inputs")

        let (logicalInputBase, overflow) = state.logicalInputBase
            .addingReportingOverflow(state.roundSkippedColdInputCount)
        precondition(!overflow, "Lightning MTP logical input frontier overflowed")
        if let prefold = state.prefold, prefold.keptRows == nil,
            committedDraftCount + 1 <= prefold.width,
            state.cacheOffset == prefold.baseOffset + prefold.width
        {
            // The fold already holds the committed drafts' rows and the next
            // carry's: keep exactly those.
            let kept = committedDraftCount + 1
            trim(state: state, to: prefold.baseOffset + kept)
            prefold.keptRows = kept
            if committedDraftCount > 0 {
                prefold.committedTokens = committedDraftTokens
                prefold.committedHidden = committedTargetHidden
            }
        } else {
            state.prefold = nil
            trim(state: state, to: state.roundValidHistoryOffset)
            if committedDraftCount > 0 {
                state.backlogTokens.append(committedDraftTokens)
                state.backlogHidden.append(committedTargetHidden)
            }
        }
        let fullLongCopy: Bool =
            state.copiesFullLongWindow && state.roundDraftSteps > 0
            && state.singleRequestCopyDepth == state.roundDraftSteps
            && committedDraftCount == state.roundDraftSteps
        state.fullCopyStreak = fullLongCopy ? state.fullCopyStreak + 1 : 0
        state.copyBreakCounted = false
        if fullLongCopy {
            state.copyWindowsHeld += 1
        } else if state.copiesFullLongWindow, state.roundDraftSteps > 0,
            state.singleRequestCopyDepth == state.roundDraftSteps
        {
            state.copyWindowsBroken += 1
            state.copyBreakCounted = true
        }
        if state.copyStepRound {
            if committedDraftCount * 2 >= state.roundDraftSteps {
                state.copyStepMisses = 0
            } else {
                state.copyStepMisses += 1
                state.copyStepQuiet = Self.copyStepPause(misses: state.copyStepMisses)
            }
        }
        if !state.roundCopy.isEmpty, !state.roundCopyTiny {
            state.contextCopy?.observe(accepted: committedDraftCount, short: state.roundCopyShort)
            if !state.roundCopyShort, state.roundDraftSteps > 0,
                committedDraftCount == state.roundDraftSteps,
                state.copyPrefixMissCooldown > 0
            {
                state.copyPrefixMissCooldown -= 1
            }
        }
        if Self.roundLog { logRound(state, kept: committedDraftCount, outcome: "final") }
        state.coldPromptReplayEligible = false
        state.primedPrompt = nil
        state.clearRound()
        state.logicalInputBase = logicalInputBase
    }

    /// `DARKBLOOM_QWEN4_MTP_ROUND_LOG=1` (diagnostic, DEBUG builds only): one
    /// stderr line per finalized or discarded round with its carry token, its
    /// drafts and how many drafts it kept, so drafting can be compared token by
    /// token with another runtime on the same text. Reads only arrays the
    /// round already evaluated. The lines carry generated token ids, so a
    /// release build refuses the variable (one stderr line) and never logs.
    /// Read once.
    static let roundLog: Bool = {
        let requested =
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_ROUND_LOG"] == "1"
        #if DEBUG
        return requested
        #else
        if requested {
            FileHandle.standardError.write(
                Data(
                    ("[qwen4-mtp-round] DARKBLOOM_QWEN4_MTP_ROUND_LOG refused: "
                        + "DEBUG-only diagnostic (it logs generated token ids)\n").utf8))
        }
        return false
        #endif
    }()

    private func logRound(_ state: RequestState, kept: Int, outcome: String) {
        let ids = state.roundLogTokens.map {
            $0.asArray(Int32.self).map(String.init).joined(separator: ",")
        }
        guard let carry = ids.first else { return }
        let line =
            "[qwen4-mtp-round] \(outcome) carry=\(carry) drafts=[\(ids.dropFirst().joined(separator: ","))]"
            + " kept=\(kept) copied=\(!state.roundCopy.isEmpty)\n"
        FileHandle.standardError.write(line.data(using: .utf8)!)
    }

    public func discardRound(requestState: any CBv2MTPRequestState) {
        if Qwen4ExpMTPNextState.reuseTargetMixedEnabled {
            Qwen4ExpMTPNextState.clearCachedTargetMixed()
        }
        guard let state = requestState as? RequestState,
            !state.isReleased, state.roundInFlight
        else { return }
        if Self.roundLog { logRound(state, kept: 0, outcome: "discard") }

        state.prefold = nil
        state.heldPrefold = nil
        trim(state: state, to: state.roundBaseOffset)
        state.backlogHidden =
            state.roundTrustedHidden + state.backlogHidden
        state.backlogTokens =
            state.roundTrustedTokens + state.backlogTokens
        state.clearRound()
    }

    /// `DARKBLOOM_QWEN4_MTP_PREFOLD`: fold each one-request verify window
    /// into the head behind its verification (`prefoldVerifyWindow`), so the
    /// next round's first proposal is on the GPU before the engine has read
    /// the acceptance back; the next round starts drafting from it instead of
    /// folding its committed rows then. Unset: on for `qwen4_moe` targets,
    /// off for Flash-Next; `1` on, `0` the ordinary fold at the next round's
    /// first draft step, for any target. Read once.
    static let prefoldOverride: Bool? =
        parseSwitch(ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PREFOLD"])

    /// `DARKBLOOM_QWEN4_MTP_PREFOLD_COPY_HEAD_SKIP`: a prefold behind a
    /// round that verifies a full 12-token context copy skips the draft head
    /// (the next round most likely copies too) and keeps the head input instead.
    /// Unset/`1`: on; `0/off/false/no`: always score the head, as before.
    static let prefoldSkipsShortCopies: Bool =
        parseSwitch(
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PREFOLD_SKIP_SHORT"])
        ?? false

    /// Lockstep gate (`DARKBLOOM_QWEN4_MTP_PAIR_GATE`, default 0; 0 leaves
    /// pairing ungated): a paired next window, and the head work deferred
    /// for it, only after this many confirmed full-depth long-copy rounds in
    /// a row; after a paired window is discarded, `pairRearmStreak`.
    /// Elsewhere the request runs as before lockstep (the 20-layer early
    /// start behind readback). Changes no target value.
    static let pairArmStreak: Int = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_GATE"]
        else { return 0 }
        guard let count = Int(raw), (0 ... 64).contains(count) else { return 0 }
        return count
    }()
    static let pairRearmStreak: Int = 8
    /// `DARKBLOOM_QWEN4_MTP_PAIR_RATE=0/false/no/off`: the fixed streaks above.
    /// Unset: pair by expected value (`RequestState.pairPays`). With
    /// `DARKBLOOM_QWEN4_MTP_PAIR_GATE=0` pairing stays ungated. Read once.
    static let pairRate: Bool = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_PAIR_RATE")

    static let prefoldSkipsHeadOnCopy: Bool =
        parseSwitch(
            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_MTP_PREFOLD_COPY_HEAD_SKIP"])
        ?? true

    /// Keep a full long-copy prefold's last-layer output lazy. KV, RoPE
    /// offsets and the QSA banks are independent of this layer's SDPA and MoE.
    static let cacheOnlyOnCopy =
        enabledUnlessOff("DARKBLOOM_QWEN4_MTP_PREFOLD_COPY_CACHE_ONLY")
        && !Qwen4ExpDecodeProfile.evaluatingHooksArmed && !Qwen4ExpDecodeProfile.coarseEnabled()
        && Qwen4ExpDecodeProfile.dumpDirectory == nil
        && Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        && Qwen4ExpStageRepeat.spec == nil && !roundLog

    private func canPrefoldCacheOnly(_ state: RequestState, base: Int, width: Int) -> Bool {
        guard Self.cacheOnlyOnCopy, state.copiesFullLongWindow,
            state.singleRequestCopyDepth == width - 1, state.cacheOffset == base,
            Self.isMoETarget(modelType: target.configuration.modelType),
            mtp.layers.count == 1, let attention = mtp.layers[0].selfAttn,
            !mtp.layers[0].hasPLE, width <= attention.indexer.tokenBudget,
            base <= attention.indexer.tokenBudget - width,
            state.caches.count == 1, let layer = state.caches[0] as? CBv2LayerCache,
            layer.rows.count == 1, layer.rows[0] is CBv2FullSequenceKV,
            !layer.qwen4SerializesRectangularAttention,
            let positions = layer.qwen4IndexPositionIds, positions.ndim == 2, positions.dim(0) == 1
        else { return false }
        return CBv2Qwen4IndexerFrontier.covers(
            base, count: layer.qwen4IndexTokenCount, keys: layer.qwen4IndexKeys,
            positions: positions)
    }

    nonisolated(unsafe) private static let firstMismatchTables: [(k: MLXArray, indices: MLXArray)] =
        (0 ... maximumChainedDraftTokens).map { k in
            let kArr = MLXArray(Int32(k))
            let idx = MLXArray((0 ..< max(k, 1)).map(Int32.init)).reshaped([1, max(k, 1)])
            eval(kArr, idx)
            return (kArr, idx)
        }

    private static let firstMismatchEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_FIRST_MISMATCH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static let earlyWidthGateEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_EARLY_WIDTH_GATE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static func resolvedPrefold(modelType: String, override: Bool?) -> Bool {
        override ?? isMoETarget(modelType: modelType)
    }

    /// G4 fixedD7/qL8 parity: the prefold fold is parity-safe on windows up to
    /// D6 (width 7); keep width 8 on the ordinary draft path until the fold
    /// mechanism is fixed.
    static let prefoldMaximumWindow = 7

    public func prefoldVerifyWindow(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestState: any CBv2MTPRequestState
    ) -> [MLXArray]? {
        prefoldSelectedVerifyWindow(
            targetHidden: targetHidden, targetTokens: targetTokens, draftTokens: draftTokens,
            requestState: requestState, selection: nil)
    }

    package func prefoldSelectedVerifyWindow(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestState: any CBv2MTPRequestState, selection: CBv2MTPPrefoldSelection?
    ) -> [MLXArray]? {
        // The round is submitted: drop the prefold it consumed.
        (requestState as? RequestState)?.heldPrefold = nil
        guard
            prefoldStorage.forTesting
                ?? Self.resolvedPrefold(
                    modelType: target.configuration.modelType, override: Self.prefoldOverride),
            !Self.forceDoubleForward,
            Self.shortlistSize == nil,
            let state = requestState as? RequestState, !state.isReleased, state.roundInFlight,
            state.prefold == nil, state.roundSkippedColdInputCount == 0,
            targetHidden.ndim == 3, targetHidden.dim(0) == 1,
            targetHidden.dim(-1) == target.configuration.hcCount * target.configuration.hiddenSize,
            targetTokens.ndim == 2, targetTokens.dim(0) == 1,
            targetTokens.dim(1) == targetHidden.dim(1),
            draftTokens.ndim == 2, draftTokens.dim(0) == 1,
            draftTokens.dim(1) == targetTokens.dim(1) - 1,
            draftTokens.dim(1) == state.roundDraftSteps,
            targetHidden.dim(1) <= Self.maximumChainedDraftTokens + 1,
            targetHidden.dim(1) <= Self.prefoldMaximumWindow,
            state.cacheOffset >= state.roundValidHistoryOffset
        else { return nil }
        let width = targetHidden.dim(1)
        let base = state.roundValidHistoryOffset
        let skipHead =
            Self.prefoldSkipsHeadOnCopy && !state.roundCopy.isEmpty
            && state.roundCopy.count >= width - 1
            && (!state.roundCopyShort || Self.prefoldSkipsShortCopies)
        let cacheOnly = skipHead && canPrefoldCacheOnly(state, base: base, width: width)
        // This round's chained proposals' rows go; the window's target rows
        // take their place (the verification read them already).
        trim(state: state, to: base)
        // An invalidated target column (non-finite logits) fails the step;
        // keep its embedding lookup in range regardless.
        let tokens: MLXArray
        let accepted: MLXArray
        if Self.firstMismatchEnabled, width > 1,
            let prepared = selection?.inputs(matching: targetTokens, drafts: draftTokens)
        {
            tokens = prepared.tokens
            accepted = prepared.position
        } else {
            tokens = maximum(targetTokens.asType(.int32), MLXArray(Int32(0)))
            if width == 1 {
                accepted = MLXArray([Int32(0)])
            } else {
                let k = width - 1
                let matches = draftTokens.asType(.int32) .== tokens[0..., 0 ..< k]
                if Self.firstMismatchEnabled, k <= Self.maximumChainedDraftTokens {
                    let table = Self.firstMismatchTables[k]
                    accepted = MLX.where(matches, table.k, table.indices).min(axis: 1).asType(
                        .int32)
                } else {
                    accepted = cumprod(matches.asType(.int32), axis: 1).sum(axis: 1).asType(.int32)
                }
            }
        }
        let (mixed, residual) = mtp.forwardMixedAndResidual(
            hidden: targetHidden, nextTokenIds: tokens,
            embedTokens: target.model.embedTokens, cache: attendingCaches(state.caches),
            selectOutputRow: width > 1 ? accepted : nil, deferCopyQuery: cacheOnly)
        // A round that verifies a full 12-token context copy is very likely
        // followed by another copy round, whose first draft is the copy. Skip
        // the head GEMV over the draft tier then; `consumePrefold` scores
        // `mixed` if the prediction misses.
        if skipHead, Qwen4ExpWave6Gates.prefoldHeadSkip {
            if Qwen4ExpMTPNextState.reuseTargetMixedEnabled {
                Qwen4ExpMTPNextState.clearCachedTargetMixed()
            }
            state.prefold = Prefold(
                baseOffset: base, width: width, draft: nil, mixed: mixed, residual: residual,
                cacheOnly: cacheOnly)
            Qwen4ExpPrefoldHeadSkip.record(skipped: true)
            return (cacheOnly ? [] : [mixed, residual]) + state.handOutCacheRoots()
        }
        let captureGate = Self.draftWidthGate != nil
        let (draft, confidence) = draftToken(
            hidden: mixed, shortlist: nil, chained: true,
            maximumHostToken: state.maximumHostToken,
            recentHighTokens: state.recentHighTokens, requestState: state,
            captureConfidence: captureGate)
        // The second draft reads an estimate of the target's next residual.
        let chained =
            (draftSettings.estimatesNextState
                ? Qwen4ExpMTPNextState.estimate(
                    window: targetHidden, row: accepted, headMixed: mixed,
                    targetMixer: target.model.hyperConnectionMixer) : nil) ?? residual
        state.prefold = Prefold(baseOffset: base, width: width, draft: draft, residual: chained)
        if let confidence {
            state.prefold?.confidence = confidence
        }
        return [draft, chained] + [confidence].compactMap { $0 } + state.handOutCacheRoots()
    }

    /// Cohort prefold (`B > 1`): folds all `B` rows' verify windows through the
    /// MTP head in one batched call behind verification readback and computes
    /// every row's next-round step-0 proposal in one batched prefix-head call.
    public func prefoldVerifyWindows(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestStates: [any CBv2MTPRequestState]
    ) -> [MLXArray]? {
        prefoldAccept3(
            targetHidden: targetHidden, targetTokens: targetTokens, draftTokens: draftTokens,
            requestStates: requestStates, selection: nil)
    }

    package func prefoldAccept3(
        targetHidden: MLXArray, targetTokens: MLXArray, draftTokens: MLXArray,
        requestStates: [any CBv2MTPRequestState], selection: CBv2MTPPrefoldSelection?
    ) -> [MLXArray]? {
        let rows = requestStates.count
        guard
            prefoldStorage.forTesting
                ?? Self.resolvedPrefold(
                    modelType: target.configuration.modelType, override: Self.prefoldOverride),
            Self.cohortDrafts, !Self.forceDoubleForward, Self.shortlistSize == nil,
            rows > 1, rows <= Qwen4ExpMultirow.maximumRows, target.model.exactMultirow,
            mtp.layers.count == 1,
            targetHidden.ndim == 3, targetHidden.dim(0) == rows,
            targetHidden.dim(-1) == target.configuration.hcCount * target.configuration.hiddenSize,
            targetTokens.ndim == 2, targetTokens.dim(0) == rows,
            targetTokens.dim(1) == targetHidden.dim(1),
            draftTokens.ndim == 2, draftTokens.dim(0) == rows,
            draftTokens.dim(1) == targetTokens.dim(1) - 1,
            targetHidden.dim(1) <= Self.maximumChainedDraftTokens + 1,
            targetHidden.dim(1) <= Self.prefoldMaximumWindow
        else { return nil }
        let width = targetHidden.dim(1)
        let prepared =
            rows == 3 && width == 2 && accept3 != nil
            ? selection?.inputs(matching: targetTokens, drafts: draftTokens) : nil
        var states: [RequestState] = []
        var layers: [CBv2LayerCache] = []
        states.reserveCapacity(rows)
        layers.reserveCapacity(rows)
        for requestState in requestStates {
            guard let state = requestState as? RequestState, !state.isReleased,
                state.roundInFlight, state.prefold == nil,
                draftTokens.dim(1) == state.roundDraftSteps,
                state.cacheOffset >= state.roundValidHistoryOffset,
                state.caches.count == 1,
                let layer = state.caches[0] as? CBv2LayerCache, layer.rows.count == 1
            else { return nil }
            states.append(state)
            layers.append(layer)
        }
        guard Set(states.map { ObjectIdentifier($0) }).count == rows else { return nil }
        let early =
            CBv2ThreeRowPrefold.enabled && CBv2ThreeRowPrefold.active
            && mtp.earlyCohortQualified && rows == 3 && width == 2
            && commitsAcceptedPrefixPerRow && targetHidden.dtype == .bfloat16
            && states.allSatisfy { $0.roundCopy.isEmpty }
            && Qwen4ExpStageRepeat.spec == nil && Qwen4ExpDecodeProfile.dumpDirectory == nil
            && Qwen4ExpDecodeProfile.dumpStagesPosition == nil
            && !Qwen4ExpDecodeProfile.evaluatingHooksArmed
        let cold = states.contains { $0.roundSkippedColdInputCount != 0 }
        if cold && !coldTrioHistory(states, width: width) { return nil }
        let parallel =
            parallelTrioReady && rows == 3 && width == 2
            && targetHidden.shape == [3, 2, 8192] && targetHidden.dtype == .bfloat16
            && targetTokens.dtype == .int32 && draftTokens.dtype == .int32
        let useTrio =
            !early && trioProjectionReady && rows == 3 && width == 2
            && targetHidden.shape == [3, 2, 8192] && targetHidden.dtype == .bfloat16
            && targetTokens.dtype == .int32 && draftTokens.dtype == .int32
        let accelerated = cold || parallel || useTrio || prepared != nil
        if accelerated {
            // Refuse malformed cohorts before trimming or detaching any history.
            guard states.allSatisfy({ $0.owner == ObjectIdentifier(self) }),
                Set(layers.map { ObjectIdentifier($0) }).count == 3,
                Set(layers.map { ObjectIdentifier($0.rows[0]) }).count == 3
            else { return nil }
        }
        var bases: [Int] = []
        bases.reserveCapacity(rows)
        for state in states {
            let base = state.roundValidHistoryOffset
            bases.append(base)
            trim(state: state, to: base)
        }
        for layer in layers {
            if Qwen4ExpMTPFullSeqSDPA.modeEnabled { Qwen4ExpMTPFullSeqSDPA.syncOffset(layer) }
            CBv2Qwen4IndexerBind.harvest(layer, into: layer.rows[0])
        }
        let bank = CBv2LayerCache(
            layerIndex: layers[0].layerIndex, kind: layers[0].kind,
            rows: layers.map { $0.rows[0] })
        let tokens =
            prepared?.tokens
            ?? maximum(targetTokens.asType(.int32), MLXArray(Int32(0)))
        // Select the accepted column once. The B3 path narrows after o_proj,
        // while the qualified trio path can narrow before it.
        let earlyPositions = early ? Self.threeRowPositions(drafts: draftTokens, safe: tokens) : nil
        let trioPosition =
            useTrio
            ? (prepared?.position
                ?? Self.acceptedDrafts(draftTokens: draftTokens, targetTokens: tokens)) : nil
        let output: (mixed: MLXArray, residual: MLXArray)
        if let trioPosition {
            let projected = mtp.projectTrio(
                hidden: targetHidden, tokens: tokens, embedTokens: target.model.embedTokens,
                bank: bank, accepted: trioPosition)
            output = (projected.mixed, projected.residual)
        } else {
            output = mtp.forwardMixedAndResidual(
                hidden: targetHidden, nextTokenIds: tokens,
                embedTokens: target.model.embedTokens, cache: [bank],
                cohortOutputRows: earlyPositions)
        }
        bank.setRows([])
        var restored = true
        for layer in layers {
            if !CBv2Qwen4IndexerBind.restore(layer, from: layer.rows[0]) { restored = false }
            layer.setRows(layer.rows)
        }
        if accelerated {
            // Reattach every row before declining. Never append twice. With
            // no published prefold, finalizeRound trims to trusted history.
            guard restored else { return nil }
            for (row, state) in states.enumerated() {
                guard state.cacheOffset == bases[row] + width else { return nil }
            }
        }
        let accepted =
            earlyPositions ?? trioPosition ?? prepared?.position
            ?? Self.acceptedDrafts(
                draftTokens: draftTokens, targetTokens: tokens)
        let pickedResidual: MLXArray
        let pickedMixed: MLXArray
        if trioPosition != nil {
            // projectTrio also selects both outputs on a safe decline.
            pickedResidual = output.residual
            pickedMixed = output.mixed
        } else if earlyPositions != nil, output.residual.dim(1) == 1, output.mixed.dim(1) == 1 {
            pickedResidual = output.residual
            pickedMixed = output.mixed
            if Self.earlyTrace {
                CBv2ThreeRowPrefold.scope?.graphEvents?.markEarly()
            }
        } else {
            let gatherIndex = accepted.reshaped([rows, 1, 1])
            // A future mixer may narrow just one output. Never apply a
            // width-two column index to a tensor already narrowed to one.
            pickedResidual =
                earlyPositions != nil && output.residual.dim(1) == 1
                ? output.residual : takeAlong(output.residual, gatherIndex, axis: 1)
            pickedMixed =
                earlyPositions != nil && output.mixed.dim(1) == 1
                ? output.mixed : takeAlong(output.mixed, gatherIndex, axis: 1)
        }
        let drafts = draftRowsTokens(
            mixed: pickedMixed, shortlists: Array(repeating: nil, count: rows),
            states: states, chained: false, parallelPick: parallel)
        let chainedResidual =
            (draftSettings.estimatesNextState
                ? Qwen4ExpMTPNextState.estimateRows(
                    window: targetHidden, rows: accepted, headMixed: pickedMixed,
                    targetMixer: target.model.hyperConnectionMixer,
                    secondDraft: draftSettings.secondDraftFloor(requests: rows) != nil) : nil)
            ?? pickedResidual
        var targets: [MLXArray] = drafts + [chainedResidual]
        for (row, state) in states.enumerated() {
            state.prefold = Prefold(
                baseOffset: bases[row], width: width,
                draft: drafts[row], residual: chainedResidual[row ..< row + 1])
            if let confidence = state.cohortConfidence {
                state.prefold?.confidence = confidence
                state.cohortConfidence = nil
                targets.append(confidence)
            }
            targets.append(contentsOf: state.handOutCacheRoots())
        }
        return targets
    }

    private static let earlyTrace =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_B3_EARLY_TRACE"] == "1"

    static func threeRowPositions(drafts: MLXArray, safe: MLXArray) -> MLXArray? {
        guard drafts.shape == [3, 1], safe.shape == [3, 2], safe.dtype == .int32
        else { return nil }
        return (drafts.asType(.int32) .== safe[0..., 0 ..< 1]).asType(.int32).reshaped([3])
    }

    /// Each row's accepted drafts `[B]` (int32, on the device): the leading
    /// drafts (`[B, W - 1]`) equal to the window's target tokens (`[B, W]`).
    /// The cohort prefold and its load-time warm-up share it.
    static func acceptedDrafts(draftTokens: MLXArray, targetTokens: MLXArray) -> MLXArray {
        let rows = targetTokens.dim(0)
        let width = targetTokens.dim(1)
        guard width > 1 else { return MLXArray.zeros([rows], dtype: .int32) }
        let matches = (draftTokens.asType(.int32) .== targetTokens[0..., 0 ..< (width - 1)])
            .asType(.int32)
        return cumprod(matches, axis: 1).sum(axis: 1).asType(.int32)
    }

    /// The first draft step of a round that follows a finalized prefold: the
    /// committed rows and this carry's are in the head already, so the
    /// round's state is set as `prepareRound` plus the fold would have left
    /// it (a discard restores the same trusted pairs) and the folded
    /// proposal is returned. nil when the state does not match (the caller
    /// reverts the prefold and folds as usual).
    private func consumePrefold(
        tokens: MLXArray, hidden: MLXArray, state: RequestState
    ) -> (tokens: MLXArray, hidden: MLXArray)? {
        guard let prefold = consumablePrefold(for: state) else { return nil }
        state.prefold = nil
        state.roundBaseOffset = prefold.baseOffset
        state.roundValidHistoryOffset = state.cacheOffset - (prefold.second == nil ? 0 : 1)
        state.plansSecondDraft = false
        state.roundSkippedColdInputCount = 0
        state.roundInFlight = true
        state.roundTrustedHidden = [prefold.committedHidden].compactMap { $0 } + [hidden]
        state.roundTrustedTokens = [prefold.committedTokens].compactMap { $0 } + [tokens]
        state.targetHiddenFrontier = nil
        let draft: MLXArray
        if !state.roundCopy.isEmpty {
            draft = MLXArray([Int32(state.roundCopy[0])])
        } else if let folded = prefold.draft {
            draft = folded
        } else if let mixed = prefold.mixed {
            draft =
                draftToken(
                    hidden: mixed, shortlist: nil, chained: true,
                    maximumHostToken: state.maximumHostToken,
                    recentHighTokens: state.recentHighTokens, requestState: state
                ).token
            Qwen4ExpPrefoldHeadSkip.record(skipped: false)
        } else {
            preconditionFailure("Lightning MTP prefold holds no head input")
        }
        // The engine evaluates both roundRoots and the returned hidden. A
        // full copy consumes neither output, so pass the trusted carry through
        // the copy steps. A partial copy can still chain into a model step.
        let copyOnly = prefold.cacheOnly && state.copiesFullLongWindow
        if copyOnly, CBv2MTPGapReorder.enabled { state.heldPrefold = prefold }
        if copyOnly {
            state.roundRoots.append(draft)
        } else {
            state.roundRoots.append(contentsOf: [prefold.residual, draft])
        }
        // Even a short copy may have to submit a previously lazy residual.
        state.roundStepCopied = copyOnly || (!prefold.cacheOnly && !state.roundCopy.isEmpty)
        if Self.roundLog {
            state.roundLogTokens.append(tokens.reshaped([-1]))
            state.roundLogTokens.append(draft)
        }
        state.roundDraftSteps = 1
        state.roundSecond = prefold.second
        if !state.roundCopy.isEmpty { dropSecondDraft(state) }
        state.roundFirstConfidence = state.roundCopy.isEmpty ? prefold.confidence : nil
        Qwen4ExpPrefoldInvocation.record(consumed: true)
        return (draft, copyOnly ? hidden : prefold.residual)
    }

    /// A second draft the round won't use: its head row goes.
    private func dropSecondDraft(_ state: RequestState) {
        guard state.roundSecond != nil else { return }
        state.roundSecond = nil
        trim(state: state, to: state.roundValidHistoryOffset)
    }

    /// Undo a finalized prefold: the head drops the folded rows and the
    /// committed pairs return to the backlog, exactly the state an ordinary
    /// finalize leaves. A prefold still in its round is left to the round.
    func revertPrefold(_ state: RequestState) {
        guard let prefold = state.prefold, prefold.keptRows != nil, !state.roundInFlight else {
            return
        }
        state.prefold = nil
        trim(state: state, to: prefold.baseOffset)
        if let tokens = prefold.committedTokens, let hidden = prefold.committedHidden {
            state.backlogTokens.append(tokens)
            state.backlogHidden.append(hidden)
        }
        state.roundBaseOffset = state.cacheOffset
        state.roundValidHistoryOffset = state.cacheOffset
        Qwen4ExpPrefoldInvocation.record(consumed: false)
    }

    /// In a round that starts from the fold ahead, after the second draft
    /// step was submitted, the first proposal's probability under its scored
    /// rows (computed behind the previous verification) picks the window:
    /// below 0.6 one draft (the second proposal and its head row are
    /// dropped), else two: a head round never builds a third draft (`hi` is
    /// infinite). Copied rounds (no gate) keep their planned depth.
    /// `DARKBLOOM_QWEN4_MTP_WIDTH_GATE=0/off/false/no`: every round at its
    /// planned depth. Read once.
    static let draftWidthGateDefaultLo: Float =
        Qwen4ExpWave6Gates.optIn("DARKBLOOM_QWEN4_MTP_WIDTH_GATE_HI_0P7") ? 0.7 : 0.6
    static let draftWidthGate: (lo: Float, hi: Float)? = {
        let env = ProcessInfo.processInfo.environment
        let raw = env["DARKBLOOM_QWEN4_MTP_WIDTH_GATE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let raw, ["0", "off", "false", "no"].contains(raw) { return nil }
        let lo =
            env["DARKBLOOM_QWEN4_MTP_WIDTH_GATE_LO"]
            .flatMap { Float($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
            .flatMap { $0 >= 0 && $0 <= 1 ? $0 : nil }
            ?? Qwen4ExpInlineMTPAssistant.draftWidthGateDefaultLo
        let hi =
            env["DARKBLOOM_QWEN4_MTP_WIDTH_GATE_HI"]
            .flatMap { Float($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
            .flatMap { $0 >= lo ? $0 : nil } ?? .infinity
        return (lo, hi)
    }()

    /// `DARKBLOOM_QWEN4_MTP_BLIND_ROUND_CAP=0/off/false/no` disables. A head
    /// round whose first proposal has no probability to read (the request's
    /// first round, or the round after a copied window whose fold ahead
    /// skipped the head) used to draft the whole planned depth. The width
    /// gate keeps a third head draft only at `hi`; with nothing to read
    /// there, such a round now stops at two. Drafts only: the target
    /// verifies every one, so committed tokens are unchanged. Read once.
    static let blindRoundCap = enabledUnlessOff("DARKBLOOM_QWEN4_MTP_BLIND_ROUND_CAP")

    public func narrowedDraftDepth(
        requestState: any CBv2MTPRequestState, drafted: Int, planned: Int
    ) -> Int? {
        if planned > 1 { (requestState as? RequestState)?.plansSecondDraft = true }
        guard planned > 1, drafted == 1 || drafted == 2, let gate = Self.draftWidthGate,
            let state = requestState as? RequestState, !state.isReleased, state.roundInFlight,
            state.roundCopy.isEmpty, state.roundDraftSteps == drafted
        else { return nil }
        guard let confidence = state.roundFirstConfidence else {
            // Two drafts are built and no third yet: nothing to trim.
            return Self.blindRoundCap && drafted == 2 && planned > 2 ? 2 : nil
        }
        if drafted == 1 {
            guard Self.earlyWidthGateEnabled else { return nil }
            // Nonblocking probe: if the prefolded confidence is already ready
            // and below `gate.lo`, stop at 1 draft without building/discarding step 2.
            var ready = false
            guard _mlx_array_is_available(&ready, confidence.ctx) == 0, ready else { return nil }
            return confidence.item(Float.self) < gate.lo ? 1 : nil
        }
        // Already submitted: poll, so the GPU does not wait on a thread wake-up.
        CBv2ReadbackSpin.spinUntilAvailable([confidence])
        let p = confidence.item(Float.self)
        if p >= gate.hi, planned > 2 { return nil }
        if p >= gate.lo { return 2 }
        // One draft: the second step added one head row past the round's
        // valid history.
        let offset = state.roundValidHistoryOffset
        guard state.cacheOffset >= offset else { return 2 }
        trim(state: state, to: offset)
        state.roundDraftSteps = 1
        return 1
    }

    /// Several requests: one draft each unless their first drafts are likely right. Their
    /// probabilities come from the folds ahead; where they aren't ready yet, the second draft is
    /// built meanwhile and dropped if it isn't wanted, as with one request.
    public func narrowedCohortDepth(
        requestStates: [any CBv2MTPRequestState], drafted: Int, planned: Int
    ) -> Int? {
        let requests = requestStates.count
        guard let second = draftSettings.secondDraftFloor(requests: requests), planned > 1,
            drafted == 1 || drafted == 2
        else { return nil }
        var states: [RequestState] = []
        for requestState in requestStates {
            guard let state = requestState as? RequestState, !state.isReleased,
                state.roundInFlight, state.roundDraftSteps == drafted
            else { return nil }
            states.append(state)
        }
        let copied = states.allSatisfy { $0.roundCopy.count >= drafted }
        if copied { return nil }
        let known = states.compactMap(\.roundFirstConfidence)
        guard known.count == requests else { return drop(states, drafted: drafted) }
        if drafted == 1 {
            guard known.allSatisfy(Self.isAvailableNow) else { return nil }
        } else {
            CBv2ReadbackSpin.spinUntilAvailable(known)
        }
        let wanted = Self.cohortDepth(
            known.map { $0.item(Float.self) }, second: second,
            third: draftSettings.thirdDraftFloor(requests: requests))
        if wanted == 1 { return drop(states, drafted: drafted) }
        return wanted == drafted ? wanted : nil
    }

    /// Drafts a round of several requests takes. A probability that isn't a number never asks
    /// for more than one.
    static func cohortDepth(_ probabilities: [Float], second: Float, third: Float?) -> Int {
        let mean = probabilities.reduce(0, +) / Float(probabilities.count)
        guard mean >= second else { return 1 }
        return third.map { mean >= $0 } == true ? 3 : 2
    }

    private func drop(_ states: [RequestState], drafted: Int) -> Int? {
        guard drafted == 2 else { return 1 }
        guard states.allSatisfy({ $0.cacheOffset >= $0.roundValidHistoryOffset }) else { return 2 }
        for state in states {
            trim(state: state, to: state.roundValidHistoryOffset)
            state.roundDraftSteps = 1
        }
        return 1
    }

    private func trim(state: RequestState, to offset: Int) {
        let preRollbackOffset = state.cacheOffset
        let rollback = preRollbackOffset - offset
        precondition(rollback >= 0, "Lightning MTP cache checkpoint moved forward")
        guard rollback > 0 else { return }
        let ratio = max(1, target.configuration.indexerCompressRatio)
        for cache in state.caches {
            guard let layer = cache as? CBv2LayerCache else {
                preconditionFailure("Lightning MTP trim requires CBv2LayerCache")
            }
            let keys = layer.qwen4IndexKeys
            let positions = layer.qwen4IndexPositionIds
            let previousTokenCount = layer.qwen4IndexTokenCount
            let pooled = layer.qwen4PooledIndexKeys
            let pooledBlocks = layer.qwen4PooledIndexBlocks
            for row in layer.rows {
                row.rollback(rollback)
                if Qwen4ExpMTPFullSeqSDPA.modeEnabled {
                    (row as? CBv2FullSequenceKV)?.directOffsetNeedsSync = false
                }
            }
            layer.setRows(layer.rows)
            if !layer.qwen4IndexCapacityV2 {
                if Qwen4ExpPooledBankPolicy.keepCapacity, offset > 0 {
                    let effectiveCount: Int? =
                        previousTokenCount
                        ?? (keys?.dim(1) == preRollbackOffset
                            && positions?.dim(-1) == preRollbackOffset
                            ? preRollbackOffset : nil)
                    let hasCapacity = CBv2Qwen4IndexerFrontier.covers(
                        offset, count: effectiveCount, keys: keys, positions: positions)
                    let committedBlocks = min(pooledBlocks, offset / ratio)
                    let pooledFits =
                        committedBlocks == 0
                        || (pooled?.ndim == 3 && (pooled?.dim(1) ?? 0) >= committedBlocks)
                    if hasCapacity, pooledFits {
                        layer.qwen4IndexKeys = keys
                        layer.qwen4IndexPositionIds = positions
                        layer.qwen4IndexTokenCount = offset
                        if committedBlocks > 0, let pooled {
                            layer.qwen4PooledIndexKeys = pooled
                            layer.qwen4PooledIndexBlocks = committedBlocks
                        } else {
                            layer.qwen4PooledIndexKeys = nil
                            layer.qwen4PooledIndexBlocks = 0
                        }
                        if layer.rows.count == 1 {
                            CBv2Qwen4IndexerBind.harvest(layer, into: layer.rows[0])
                        }
                        continue
                    }
                }
                if offset > 0 {
                    layer.qwen4IndexKeys = Qwen4ExpIndexCapacity.logicalTokens(keys, length: offset)
                    layer.qwen4IndexPositionIds = Qwen4ExpIndexCapacity.logicalPositions(
                        positions, length: offset)
                }
                continue
            }
            if offset > 0 {
                // Keep capacity buffers intact on rollback only when the
                // pre-rollback initialized frontier already covers `offset`
                // (never promoting uninitialized tail slots); clear pooled
                // keys whenever raw sidecars cannot be retained.
                let effectiveCount: Int? =
                    previousTokenCount
                    ?? (keys?.dim(1) == preRollbackOffset
                        && positions?.dim(-1) == preRollbackOffset
                        ? preRollbackOffset : nil)
                let hasCapacity = CBv2Qwen4IndexerFrontier.covers(
                    offset, count: effectiveCount, keys: keys, positions: positions)
                if hasCapacity {
                    layer.qwen4IndexKeys = keys
                    layer.qwen4IndexPositionIds = positions
                    layer.qwen4IndexTokenCount = offset
                    let committedBlocks = min(pooledBlocks, offset / ratio)
                    if committedBlocks > 0, let pooled, pooled.ndim == 3,
                        pooled.dim(1) >= committedBlocks
                    {
                        layer.qwen4PooledIndexKeys = pooled
                        layer.qwen4PooledIndexBlocks = committedBlocks
                    } else {
                        layer.qwen4PooledIndexKeys = nil
                        layer.qwen4PooledIndexBlocks = 0
                    }
                } else {
                    layer.qwen4IndexKeys = nil
                    layer.qwen4IndexPositionIds = nil
                    layer.qwen4IndexTokenCount = nil
                    layer.qwen4PooledIndexKeys = nil
                    layer.qwen4PooledIndexBlocks = 0
                }
            } else {
                layer.qwen4IndexKeys = nil
                layer.qwen4IndexPositionIds = nil
                layer.qwen4IndexTokenCount = nil
                layer.qwen4PooledIndexKeys = nil
                layer.qwen4PooledIndexBlocks = 0
            }
            if layer.rows.count == 1 {
                CBv2Qwen4IndexerBind.harvest(layer, into: layer.rows[0])
            }
        }
    }

    public func releaseRequestState(_ requestState: any CBv2MTPRequestState) {
        if Qwen4ExpMTPNextState.reuseTargetMixedEnabled {
            Qwen4ExpMTPNextState.clearCachedTargetMixed()
        }
        guard let state = requestState as? RequestState, !state.isReleased else {
            return
        }
        state.clearAll()
    }
}

extension Qwen4ExpInlineMTPAssistant: CBv2MTPStepGrammarSource {
    public var masksGrammarInStep: Bool {
        Self.grammarStepMasks && Self.isMoETarget(modelType: target.configuration.modelType)
    }
}

extension Qwen4ExpInlineMTPAssistant: CBv2MTPNaturalGrammarSource {
    public var verifiesGrammarNaturally: Bool {
        Self.grammarNatural && Self.isMoETarget(modelType: target.configuration.modelType)
    }

    public var verifiedVocabularySize: Int { target.configuration.vocabularySize }

    public func verifiedLogits(hidden: MLXArray) -> MLXArray {
        target.verifiedLogits(residual: hidden)
    }

    /// The round then finalizes as one without a fold.
    public func dropPrefold(requestState: any CBv2MTPRequestState) {
        guard let state = requestState as? RequestState, let prefold = state.prefold,
            prefold.keptRows == nil
        else { return }
        state.prefold = nil
        Qwen4ExpPrefoldInvocation.record(consumed: false)
    }
}

extension Qwen4ExpInlineMTPAssistant: CBv2MTPSecondDraftFirst {
    /// `DARKBLOOM_QWEN4_MTP_SECOND_DRAFT_FIRST=1`: one request's second draft goes to the device
    /// as soon as the round before is read, ahead of the engine's own work between two rounds.
    /// That work outlasts the first draft, which the device already has, so it stood still.
    /// The same graph on the same head rows: the drafts are the ordinary second step's.
    /// Off by default; read once.
    static let secondDraftFirst =
        Qwen4ExpEnvironment.processSnapshot["DARKBLOOM_QWEN4_MTP_SECOND_DRAFT_FIRST"] == "1"

    package var submitsSecondDraftFirst: Bool {
        prefoldStorage.secondDraftFirstForTesting ?? Self.secondDraftFirst
    }

    package func secondDraftTargets(requestState: any CBv2MTPRequestState) -> [MLXArray]? {
        guard submitsSecondDraftFirst, !Self.forceDoubleForward,
            let state = requestState as? RequestState, !state.isReleased, state.plansSecondDraft,
            let prefold = consumablePrefold(for: state), prefold.second == nil,
            !prefold.cacheOnly, let first = prefold.draft, !expectsCopiedRound(state)
        else { return nil }
        let output = moduleForwardLast(
            hidden: prefold.residual, tokens: first.reshaped([1, 1]), cache: state.caches,
            isSpeculativeDraft: true)
        let mixed = output.mixed[0..., (output.mixed.dim(1) - 1)..., 0...]
        let second = SecondDraft(
            draft: draftToken(
                hidden: mixed, shortlist: nil, chained: true,
                maximumHostToken: state.maximumHostToken,
                recentHighTokens: state.recentHighTokens, requestState: state, depth: 2
            ).token,
            residual: output.residual[0..., (output.residual.dim(1) - 1)..., 0...], mixed: mixed)
        prefold.second = second
        return second.arrays + state.handOutCacheRoots()
    }

    /// The next round will most likely copy its drafts and has no use for the head's.
    private func expectsCopiedRound(_ state: RequestState) -> Bool {
        guard let copy = state.contextCopy else { return false }
        if Self.copyStep > 0, state.copyStepQuiet == 0,
            copy.proposeStep(limit: Self.copyStep, enter: Self.copyStepMatch).drafts.count
                >= Self.copyStepMinimum
        {
            return true
        }
        return !copy.isPaused && !copy.answerOnly
            && !copy.proposeRound(limit: maximumDraftTokens ?? Self.defaultMaximumDraftTokens)
                .drafts.isEmpty
    }
}

extension Qwen4ExpInlineMTPAssistant: CBv2MTPCopyPrefixPredicting {
    package func predictNextCopyVerifyWindow(
        requestState: any CBv2MTPRequestState,
        depth: Int
    ) -> [Int]? {
        predictCopyVerifyWindow(requestState: requestState, depth: depth, ahead: 1)
    }

    package func predictCopyVerifyWindow(
        requestState: any CBv2MTPRequestState,
        depth: Int,
        ahead: Int
    ) -> [Int]? {
        guard !Self.forceDoubleForward,
            let state = requestState as? RequestState,
            !state.isReleased, state.roundInFlight,
            state.copiesFullLongWindow,
            state.singleRequestCopyDepth == depth,
            state.roundDraftSteps == depth,
            let copy = state.contextCopy,
            state.copyPrefixMissCooldown == 0 || copy.resumesCopy
        else { return nil }
        return copy.predictNextLongCopyWindow(
            currentDrafts: state.roundCopy, depth: depth, ahead: ahead)
    }

    package func roundCopiedHostDrafts(
        requestState: any CBv2MTPRequestState,
        depth: Int
    ) -> [Int]? {
        guard !Self.forceDoubleForward,
            let state = requestState as? RequestState,
            !state.isReleased, state.roundInFlight,
            depth > 0,
            state.roundDraftSteps == depth,
            state.roundCopy.count >= depth
        else { return nil }
        return Array(state.roundCopy.prefix(depth))
    }

    package func recordCopyPrefixOutcome(
        requestState: any CBv2MTPRequestState,
        hit: Bool
    ) {
        guard let state = requestState as? RequestState, !state.isReleased else { return }
        state.copyPrefixMissCooldown = hit ? 0 : 1
        if !hit, !state.copyBreakCounted {
            // Every draft was accepted but the predicted bonus token was not
            // the target's: that window did not hold either.
            state.copyWindowsHeld = max(0, state.copyWindowsHeld - 1)
            state.copyWindowsBroken += 1
            state.copyBreakCounted = true
        }
    }

    package func releaseCopyPrefixHold(requestState: any CBv2MTPRequestState) {
        guard let state = requestState as? RequestState, !state.isReleased else { return }
        state.copyPrefixMissCooldown = 0
    }

    package func copyPairingArmed(requestState: any CBv2MTPRequestState) -> Bool {
        guard let state = requestState as? RequestState, !state.isReleased else { return false }
        return state.pairingArmed
    }

    package func copyPairingArmsNext(requestState: any CBv2MTPRequestState) -> Bool {
        guard Qwen4ExpCopyPrefix.adjacentLayers > 0,
            let state = requestState as? RequestState
        else { return false }
        if Self.pairArmStreak == 0 { return true }
        if Self.pairRate { return state.pairPays(ahead: 1) }
        let needed: Int = state.pairMisses == 0 ? Self.pairArmStreak : Self.pairRearmStreak
        return state.fullCopyStreak + 1 >= needed
    }

    package func recordCopyPairOutcome(
        requestState: any CBv2MTPRequestState,
        hit: Bool
    ) {
        guard let state = requestState as? RequestState, !state.isReleased, !hit else { return }
        state.pairMisses += 1
        state.fullCopyStreak = 0
    }
}

/// Prompt histories folded into the head inside the prompt's step
/// (`primeObservedPromptHistory`). Witness only.
public enum Qwen4ExpPrimeAheadInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var rowCount = 0
    static func record(rows: Int) {
        lock.withLock {
            calls += 1
            rowCount += rows
        }
    }
    public static func snapshot() -> (calls: Int, rows: Int) {
        lock.withLock { (calls, rowCount) }
    }
}

/// Queued history views compacted (`historyMaintenanceTargets`). Witness only.
public enum Qwen4ExpHistoryCompaction {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var compactions = 0
    nonisolated(unsafe) private static var viewCount = 0
    static func record(views: Int) {
        lock.withLock {
            compactions += 1
            viewCount += views
        }
    }
    public static func snapshot() -> (compactions: Int, views: Int) {
        lock.withLock { (compactions, viewCount) }
    }
}

/// Cohort draft steps built as shared launches (`draftRowsStep`). Witness only.
public enum Qwen4ExpMTPCohortDraftInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var rowCount = 0
    static func record(rows: Int) {
        lock.withLock {
            calls += 1
            rowCount += rows
        }
    }
    public static func snapshot() -> (calls: Int, rows: Int) { lock.withLock { (calls, rowCount) } }
}

/// Prefold head skips on predicted copy rounds (`skipped`) and the misses
/// that scored the head at the next round's first step (`lateScored`).
/// Witness only.
public enum Qwen4ExpPrefoldHeadSkip {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var skipped = 0
    nonisolated(unsafe) private static var lateScored = 0
    static func record(skipped wasSkipped: Bool) {
        lock.withLock {
            if wasSkipped { skipped += 1 } else { lateScored += 1 }
        }
    }
    public static func snapshot() -> (skipped: Int, lateScored: Int) {
        lock.withLock { (skipped, lateScored) }
    }
}

/// Prefolded verify windows the next round consumed or reverted.
public enum Qwen4ExpPrefoldInvocation {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var consumed = 0
    nonisolated(unsafe) private static var reverted = 0

    static func record(consumed wasConsumed: Bool) {
        lock.withLock {
            if wasConsumed { consumed += 1 } else { reverted += 1 }
        }
    }

    public static func snapshot() -> (consumed: Int, reverted: Int) {
        lock.withLock { (consumed, reverted) }
    }
}

// Fused flat-contiguous MTP QSA (`Q/K RMSNorm+RoPE+KV write+sdpa_vector+Sigmoid`) for L=1..4 below budget 2048.
// Switch: `DARKBLOOM_QWEN4_MTP_FULLSEQ_SDPA=0|race|force`.
enum Qwen4ExpMTPFullSeqSDPA {
    private enum Mode { case off, race, force }
    static var modeEnabled: Bool { mode != .off }
    private static let mode: Mode = {
        let r =
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_FULLSEQ_SDPA"]?.trimmingCharacters(
                in: .whitespacesAndNewlines
            ).lowercased() ?? ""
        if r == "force" { return .force }
        return ["1", "true", "on", "yes", "auto", "race"].contains(r) ? .race : .off
    }()
    private struct Key: Hashable {
        let wt: DType
        let outL: Int
        let sel: Bool
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var active = false
    nonisolated(unsafe) private static var checked = false
    nonisolated(unsafe) private static var launches: [Key: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static let zeroI32: MLXArray = {
        let z = MLXArray([Int32(0)])
        eval(z)
        return z
    }()

    static func syncOffset(_ c: any CBv2AttendingLayerCache) {
        guard modeEnabled else { return }
        if let lc = c as? CBv2LayerCache, lc.rows.count == 1,
            let f = lc.rows[0] as? CBv2FullSequenceKV, f.directOffsetNeedsSync
        {
            lc.setRows(lc.rows)
            f.directOffsetNeedsSync = false
        }
    }
    private static func okAttn(_ a: Qwen4ExpAttention) -> Bool {
        Device.defaultDevice().deviceType == .gpu && a.attentionHeads == 16 && a.kvHeads == 2
            && a.headDim == 256
            && a.ropeDims == 64 && a.rope is RoPE && a.qNorm.groupSize == nil
            && a.kNorm.groupSize == nil
            && a.qNorm.eps == a.kNorm.eps && a.qNorm.weight.shape == [256]
            && a.kNorm.weight.shape == [256]
            && a.qNorm.weight.dtype == a.kNorm.weight.dtype
            && [.bfloat16, .float32].contains(a.qNorm.weight.dtype)
    }
    private static func launch(
        _ xq: MLXArray, _ xk: MLXArray, _ xv: MLXArray, _ g: MLXArray, _ kb: MLXArray,
        _ vb: MLXArray,
        fr: Int, qL: Int, cap: Int, sel: MLXArray?, prev: MLXArray?, a: Qwen4ExpAttention
    ) -> (out: MLXArray, fence: MLXArray) {
        let hs = sel != nil
        let outL = hs ? 1 : qL
        let wt = a.qNorm.weight.dtype
        let k = Key(wt: wt, outL: outL, sel: hs)
        let fn: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = launches[k] { return hit }
            let b = sdpaKernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("WT", wt), ("UNR", 2), ("RB", 3), ("HAS_SELECT", hs),
                ],
                grid: (16_384, outL, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[1, outL, 4_096], [1]], outputDTypes: [.bfloat16, .int32])
            if launches.count < 16 { launches[k] = b }
            return b
        }
        let cs = Qwen4ExpRMSNormKernel.cachedScalar
        let r = fn([
            xq, xk, xv, g, kb, vb, MLXArray([Int32(fr), Int32(qL), Int32(cap)]), sel ?? zeroI32,
            prev ?? zeroI32,
            cs(a.scale), a.qNorm.weight, a.kNorm.weight, cs(a.qNorm.eps), cs(log2(a.ropeBase)),
        ])
        return (r[0], r[1])
    }
    static func runLayer(
        _ layer: Qwen4ExpDecoderLayer, input: MLXArray, cache: any CBv2AttendingLayerCache,
        selectOutputRow: MLXArray?, skipIndexer: Bool
    ) -> (prepared: Qwen4ExpDecoderLayer.PreparedInput, branch: MLXArray)? {
        guard modeEnabled else { return nil }
        let L = input.dim(1)
        guard input.dtype == .bfloat16, lock.withLock({ active }),
            input.ndim == 3, input.dim(0) == 1, (1 ... 4).contains(L),
            let a = layer.selfAttn, okAttn(a), let lc = cache as? CBv2LayerCache,
            lc.rows.count == 1,
            let row = lc.rows[0] as? CBv2FullSequenceKV,
            row.absoluteOffset + L <= a.indexer.tokenBudget
        else { return nil }
        if let s = selectOutputRow, !(s.dtype == .int32 && s.ndim == 1 && s.dim(0) == 1) {
            return nil
        }
        let keyOnly: Linear? =
            skipIndexer
            ? nil
            : (Qwen4ExpDenseIndexKeyOnly.isEnabled && a.indexer.kvHeads == 1
                && Qwen4ExpIndexCapacity.isEnabled()
                ? a.indexer.denseKeyOnlyLinear() : nil)
        if !skipIndexer && keyOnly == nil { return nil }
        guard let d = row.prepareDirectWrite(count: L, dtype: .bfloat16) else { return nil }
        let (xm, xh, xi) = Qwen4ExpDecodeProfile.stage3("attn_hc") {
            layer.attnHyperConnection(input)
        }
        let bs: [Linear] =
            keyOnly.map { [a.qProj, a.kProj, a.vProj, $0] } ?? [a.qProj, a.kProj, a.vProj]
        let proj: [MLXArray]
        if let p =
            (keyOnly != nil && L >= 3 && a.tileProjectionFold
                ? Qwen4ExpLocalTileFold.project(xm, bs, tile: true) : nil)
            ?? Qwen4ExpQSAProjectionFold.project(xm, bs, tile: a.tileProjectionFold)
        {
            proj = p
        } else {
            var tmp = [MLXArray]()
            tmp.reserveCapacity(bs.count)
            for lin in bs { tmp.append(lin(xm)) }
            proj = tmp
        }
        if keyOnly != nil {
            let fr = d.frontier
            if lc.qwen4IndexKeys == nil { _ = CBv2Qwen4IndexerBind.restore(lc, from: row) }
            if CBv2Qwen4IndexerFrontier.covers(
                fr, count: lc.qwen4IndexTokenCount, keys: lc.qwen4IndexKeys,
                positions: lc.qwen4IndexPositionIds),
                fr == 0
                    || ((lc.qwen4IndexKeys?.dim(1) ?? 0) >= fr
                        && (lc.qwen4IndexPositionIds?.dim(-1) ?? 0) >= fr)
            {
                let pos = Qwen4ExpTextPositions.indexerPositions(
                    positionIds: nil, textPositions: nil, offset: fr, length: L)
                if fr > 0, let stored = lc.qwen4IndexKeys, let storedPos = lc.qwen4IndexPositionIds
                {
                    let al = Qwen4ExpIndexCapacity.alignPositionRanks(stored: storedPos, rows: pos)
                    let app = Qwen4ExpIndexCapacity.appendInPlaceOrCopy(
                        keysBuffer: stored, posBuffer: al.stored, offset: fr, keysRows: proj[3],
                        posRows: al.rows)
                    lc.qwen4IndexKeys = app.keys
                    lc.qwen4IndexPositionIds = app.positions
                } else {
                    lc.qwen4IndexKeys = Qwen4ExpIndexCapacity.appendTokens(
                        buffer: nil, offset: fr, rows: proj[3])
                    lc.qwen4IndexPositionIds = Qwen4ExpIndexCapacity.appendPositions(
                        buffer: nil, offset: fr, rows: pos)
                }
                lc.qwen4IndexTokenCount = fr + L
                CBv2Qwen4IndexerBind.harvest(lc, into: row)
            } else {
                lc.clearQwen4IndexerState()
            }
        }
        let qs = proj[0].reshaped(1, L, 16, 512).split(parts: 2, axis: -1)
        let r = launch(
            qs[0], proj[1].reshaped(1, L, 2, 256), proj[2].reshaped(1, L, 2, 256), qs[1],
            d.keys, d.values, fr: d.frontier, qL: L, cap: d.capacity, sel: selectOutputRow,
            prev: d.prev, a: a)
        row.commitDirectWrite(count: L, fence: r.fence)
        return (
            .init(mixer: (xh, xm, xi), projection: nil),
            Qwen4ExpAffineQMM.apply(a.oProj, r.out, tile: a.tileOutProjection ? true : nil)
        )
    }

    @discardableResult
    static func preCheck(_ a: Qwen4ExpAttention?) -> Bool {
        guard modeEnabled else { return false }
        guard let a, okAttn(a) else { return false }
        if lock.withLock({ checked }) { return lock.withLock { active } }
        func eq(_ x: MLXArray, _ y: MLXArray) -> Bool {
            eval(x, y)
            return all(x.view(dtype: .uint16) .== y.view(dtype: .uint16)).item(Bool.self)
        }
        func rnd(_ sh: [Int], _ s: UInt64, _ sc: Float = 0.6) -> MLXArray {
            (MLXRandom.normal(sh, key: MLXRandom.key(s)) * sc).asType(.bfloat16)
        }
        var ok = true
        var failTag = ""
        for (p, (fr, qL, si)) in [(0, 1, nil), (17, 1, nil), (65, 4, nil), (65, 4, 2 as Int?)]
            .enumerated() where ok
        {
            let cap = max(128, fr + qL + 16)
            let s = UInt64(0x4D53_4400 + p * 8)
            let qP = rnd([1, qL, 8_192], s)
            let kR = rnd([1, qL, 2, 256], s + 1)
            let vR = rnd([1, qL, 2, 256], s + 2)
            let kH = rnd([1, 2, max(1, fr), 256], s + 3, 0.4)
            let vH = rnd([1, 2, max(1, fr), 256], s + 4, 0.4)
            let selA = si.map { MLXArray([Int32($0)]) }
            let qs = qP.reshaped(1, qL, 16, 512).split(parts: 2, axis: -1)
            guard
                let qk = Qwen4ExpQSAQKKernel.apply(
                    q: qs[0], k: kR, qWeight: a.qNorm.weight, kWeight: a.kNorm.weight,
                    eps: a.qNorm.eps, offsets: MLXArray([Int32(fr)]), rotaryDim: 64,
                    base: a.ropeBase)
            else {
                ok = false
                failTag = "p\(p) qk=nil"
                break
            }
            let vT = vR.transposed(0, 2, 1, 3)
            let sd = MLXFast.scaledDotProductAttention(
                queries: qk.queries, keys: fr > 0 ? concatenated([kH, qk.keys], axis: 2) : qk.keys,
                values: fr > 0 ? concatenated([vH, vT], axis: 2) : vT, scale: a.scale,
                mask: qL == 1 ? .none : .causal)
            let refG = Qwen35DecodeFusions.sigmoidGate(sd.transposed(0, 2, 1, 3), qs[1]).reshaped(
                1, qL, 4_096)
            let kb = MLXArray(Data(count: 2 * cap * 256 * 2), [1, 2, cap, 256], dtype: .bfloat16)
            let vb = MLXArray(Data(count: 2 * cap * 256 * 2), [1, 2, cap, 256], dtype: .bfloat16)
            if fr > 0 {
                kb[.ellipsis, 0 ..< fr, 0...] = kH
                vb[.ellipsis, 0 ..< fr, 0...] = vH
            }
            eval(kb, vb)
            let c = launch(
                qs[0], kR, vR, qs[1], kb, vb, fr: fr, qL: qL, cap: cap, sel: selA, prev: nil, a: a)
            eval(c.out, c.fence)
            let oOk = eq(selA.map { take(refG, $0, axis: 1) } ?? refG, c.out)
            let kOk = eq(qk.keys, kb[.ellipsis, fr ..< (fr + qL), 0...])
            let vOk = eq(vT, vb[.ellipsis, fr ..< (fr + qL), 0...])
            ok = oOk && kOk && vOk
            if !ok { failTag = "p\(p)(fr=\(fr),qL=\(qL),o=\(oOk),k=\(kOk),v=\(vOk))" }
        }
        var won = false
        if ok {
            if mode == .force {
                won = true
            } else {
                let fr = 512
                let cap = 528
                let kb = rnd([1, 2, cap, 256], 0x4D53_4500, 0.4)
                let vb = rnd([1, 2, cap, 256], 0x4D53_4501, 0.4)
                let kS = kb + MLXArray(0, dtype: .bfloat16)
                let vS = vb + MLXArray(0, dtype: .bfloat16)
                let offA = MLXArray([Int32(fr)])
                var qs = [MLXArray]()
                var ks = [MLXArray]()
                var vs = [MLXArray]()
                for i in 0 ..< 3 {
                    qs.append(rnd([1, 1, 8_192], UInt64(0x4D53_4510 + i), 1))
                    ks.append(rnd([1, 1, 2, 256], UInt64(0x4D53_4520 + i), 1))
                    vs.append(rnd([1, 1, 2, 256], UInt64(0x4D53_4530 + i), 1))
                }
                eval([kb, vb, kS, vS, offA] + qs + ks + vs)
                won =
                    (try? Qwen4ExpKernelChoice.preferAlternative(
                        "mtp fullseq direct sdpa W=1", outputs: 1
                    ) { alt, i in
                        let sp = qs[i].reshaped(1, 1, 16, 512).split(parts: 2, axis: -1)
                        if alt {
                            return [
                                launch(
                                    sp[0], ks[i], vs[i], sp[1], kb, vb, fr: fr, qL: 1, cap: cap,
                                    sel: nil, prev: nil, a: a
                                ).out
                            ]
                        }
                        let qk = Qwen4ExpQSAQKKernel.apply(
                            q: sp[0], k: ks[i], qWeight: a.qNorm.weight, kWeight: a.kNorm.weight,
                            eps: a.qNorm.eps, offsets: offA, rotaryDim: 64, base: a.ropeBase)!
                        kS[.ellipsis, fr ..< (fr + 1), 0...] = qk.keys
                        vS[.ellipsis, fr ..< (fr + 1), 0...] = vs[i].transposed(0, 2, 1, 3)
                        let sd = MLXFast.scaledDotProductAttention(
                            queries: qk.queries, keys: kS[.ellipsis, 0 ..< (fr + 1), 0...],
                            values: vS[.ellipsis, 0 ..< (fr + 1), 0...], scale: a.scale, mask: .none
                        )
                        return [
                            Qwen35DecodeFusions.sigmoidGate(sd.transposed(0, 2, 1, 3), sp[1])
                                .reshaped(1, 1, 4_096)
                        ]
                    }) ?? false
            }
        }
        lock.withLock {
            checked = true
            active = ok && won
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-mtp-fullseq-sdpa] load-time self-check: \(ok ? "ok (active=\(won))" : "mismatched \(failTag) (off)")\n"
                    .utf8))
        return ok
    }

    private static let sdpaHeader = """
        struct MTPFSSig {
          template <typename U> U operator()(U x) thread { auto y = 1/(1+metal::precise::exp(metal::abs(x))); return x<0?y:1-y; }
        };
        template <typename T> inline void fs_u8(uint4 p, thread float* o) {
          ushort2 a=as_type<ushort2>(p.x),b=as_type<ushort2>(p.y),c=as_type<ushort2>(p.z),d=as_type<ushort2>(p.w);
          o[0]=float(as_type<T>(a.x)); o[1]=float(as_type<T>(a.y)); o[2]=float(as_type<T>(b.x)); o[3]=float(as_type<T>(b.y));
          o[4]=float(as_type<T>(c.x)); o[5]=float(as_type<T>(c.y)); o[6]=float(as_type<T>(d.x)); o[7]=float(as_type<T>(d.y));
        }
        template <typename T> inline void fs_c8(device T* d, const device T* s, int64_t b, int64_t st) {
          uint4 p;
          p.x=as_type<uint>(ushort2(as_type<ushort>(s[b]),as_type<ushort>(s[b+st])));
          p.y=as_type<uint>(ushort2(as_type<ushort>(s[b+2*st]),as_type<ushort>(s[b+3*st])));
          p.z=as_type<uint>(ushort2(as_type<ushort>(s[b+4*st]),as_type<ushort>(s[b+5*st])));
          p.w=as_type<uint>(ushort2(as_type<ushort>(s[b+6*st]),as_type<ushort>(s[b+7*st])));
          *((device uint4*)d)=p;
        }
        inline float fs_d8(const thread float* a, const thread float* b) {
          float s=0; _Pragma("clang loop unroll(full)") for(int j=0;j<8;++j) s+=a[j]*b[j]; return simd_sum(s);
        }
        inline void fs_upd(float sc, const thread float* v, thread float& ms, thread float& se, thread float* o) {
          float nm=max(ms,sc), f=metal::fast::exp(ms-nm), e=metal::fast::exp(sc-nm);
          ms=nm; se=se*f+e; _Pragma("clang loop unroll(full)") for(int j=0;j<8;++j) o[j]=o[j]*f+e*v[j];
        }
        """ + "\n"

    private static let sdpaKernel = MLXFast.metalKernel(
        name: "qwen4_mtp_fullseq_direct_sdpa",
        inputNames: [
            "xq", "xk", "xv", "gate", "k_buf", "v_buf", "meta", "sel_row", "previous", "scale",
            "wq", "wk", "eps", "log_base",
        ],
        outputNames: ["out", "fence"],
        source: """
            constexpr int BN=32, BDP=33, D=256, HQ=16, GQA=8, ROT=64, HALF=32;
            alignas(16) threadgroup float outputs[RB][BN*BDP];
            alignas(16) threadgroup float max_s[BN];
            alignas(16) threadgroup float sum_s[BN];
            alignas(16) threadgroup T qrow[D];
            alignas(16) threadgroup T krow[4][D];
            const int qh=int(threadgroup_position_in_grid.x), gy=int(threadgroup_position_in_grid.y);
            const int qs=HAS_SELECT?int(sel_row[0]):gy, os=HAS_SELECT?0:gy;
            const uint lin=thread_index_in_threadgroup, sg=simdgroup_index_in_threadgroup, lid=thread_index_in_simdgroup;
            const int fr=meta[0], qL=meta[1], cap=meta[2], kvh=qh/GQA, d0=int(lid)*8, jl=int(lid&7u);
            if (int(sg)<=qL) {
              const bool isq=(sg==0); const int l=isq?qs:(int(sg)-1);
              const int64_t base=isq?int64_t(l)*xq_strides[1]+int64_t(qh)*xq_strides[2]:int64_t(l)*xk_strides[1]+int64_t(kvh)*xk_strides[2];
              const int64_t step=isq?xq_strides[3]:xk_strides[3];
              const float pos=float(l+fr); float ct[4], st[4], vals[8], wvs[8], tot=0;
              for (int i2=0;i2<4;++i2) { float th=pos*metal::precise::exp2(-(float(int(lid)*4+i2)/32.0f)*log_base[0]); ct[i2]=metal::fast::cos(th); st[i2]=metal::fast::sin(th); }
              for (int blk=0;blk<2;++blk) for (int i2=0;i2<4;++i2) { int idx=blk*128+int(lid)*4+i2; wvs[blk*4+i2]=float(isq?wq[idx]:wk[idx]); }
              {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
                for (int blk=0;blk<2;++blk) for (int i2=0;i2<4;++i2) { int idx=blk*128+int(lid)*4+i2; float v0=float(isq?xq[base+idx*step]:xk[base+idx*step]); vals[blk*4+i2]=v0; tot=(v0*v0)+tot; }
                tot=0.0f+tot;
              }
              tot=simd_sum(tot); T nrm[8], pt[4];
              {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
                float inv=metal::precise::rsqrt(tot*(1.0f/256.0f)+eps[0]);
                for (int e=0;e<8;++e) nrm[e]=static_cast<T>((vals[e]*inv)*(1.0f+wvs[e]));
              }
              threadgroup T* row=isq?qrow:krow[sg-1];
              for (int i2=0;i2<4;++i2) pt[i2]=as_type<T>(simd_shuffle_down(as_type<ushort>(nrm[i2]),ushort(8)));
              for (int blk=0;blk<2;++blk) for (int i2=0;i2<4;++i2) {
                int d=blk*128+int(lid)*4+i2;
                if (d>=ROT) row[d]=nrm[blk*4+i2];
                else if (d<HALF) { float x1=float(nrm[i2]), x2=float(pt[i2]); row[d]=static_cast<T>(x1*ct[i2]-x2*st[i2]); row[d+HALF]=static_cast<T>(x1*st[i2]+x2*ct[i2]); }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (gy==0 && (qh%GQA)==0) {
              int64_t vs1=xv_strides[1], vs2=xv_strides[2], vs3=xv_strides[3];
              for (int vi=int(lin);vi<qL*32;vi+=1024) {
                int vd=vi&31, wt=vi>>5; size_t dst=(size_t(kvh)*size_t(cap)+size_t(fr+wt))*D+size_t(vd)*8;
                *((device uint4*)(k_buf+dst))=*((const threadgroup uint4*)(&krow[wt][vd*8]));
                fs_c8<T>(v_buf+dst,xv,int64_t(wt)*vs1+int64_t(kvh)*vs2+int64_t(vd*8)*vs3,vs3);
              }
              if (qh==0 && lin==0) fence[0]=previous[0]+1;
            }
            float qv[8], o[8], kv[8], vv[8], qsc=scale[0], ms=-metal::numeric_limits<float>::max(), se=0;
            _Pragma("clang loop unroll(full)") for (int j=0;j<8;++j) { qv[j]=qsc*float(qrow[d0+j]); o[j]=0; }
            const device T* kb=k_buf+size_t(kvh)*size_t(cap)*D+size_t(d0);
            const device T* vb=v_buf+size_t(kvh)*size_t(cap)*D+size_t(d0);
            int i=int(sg);
            for (;i+BN*(UNR-1)<fr;i+=BN*UNR) {
              uint4 kp[UNR], vp[UNR]; float sc[UNR];
              _Pragma("clang loop unroll(full)") for (int u=0;u<UNR;++u) { size_t src=size_t(i+BN*u)*D; kp[u]=*((const device uint4*)(kb+src)); vp[u]=*((const device uint4*)(vb+src)); }
              _Pragma("clang loop unroll(full)") for (int u=0;u<UNR;++u) { fs_u8<T>(kp[u],kv); sc[u]=fs_d8(qv,kv); }
              _Pragma("clang loop unroll(full)") for (int u=0;u<UNR;++u) { fs_u8<T>(vp[u],vv); fs_upd(sc[u],vv,ms,se,o); }
            }
            for (;i<fr;i+=BN) { size_t src=size_t(i)*D; fs_u8<T>(*((const device uint4*)(kb+src)),kv); fs_u8<T>(*((const device uint4*)(vb+src)),vv); fs_upd(fs_d8(qv,kv),vv,ms,se,o); }
            if (i<fr+qs+1) {
              int wt=i-fr; int64_t v0=int64_t(wt)*xv_strides[1]+int64_t(kvh)*xv_strides[2]+int64_t(d0)*xv_strides[3], vs=xv_strides[3];
              _Pragma("clang loop unroll(full)") for (int j=0;j<8;++j) { kv[j]=float(krow[wt][d0+j]); vv[j]=float(xv[v0+int64_t(j)*vs]); }
              fs_upd(fs_d8(qv,kv),vv,ms,se,o);
            }
            const int od0=int(sg)*8; constexpr int ROUNDS=(8+RB-1)/RB; float x[8], fac=0, tsum=0;
            _Pragma("clang loop unroll(full)") for (int r=0;r<ROUNDS;++r) {
              if (r>0) threadgroup_barrier(mem_flags::mem_threadgroup);
              if (r==0 && lid==0) { max_s[sg]=ms; sum_s[sg]=se; }
              _Pragma("clang loop unroll(full)") for (int b=0;b<RB;++b) { int f=r*RB+b; if (f<8) outputs[b][lid*BDP+sg]=o[f]; }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (r==0) { float m=max_s[lid], nm=simd_max(m); fac=metal::fast::exp(m-nm); tsum=simd_sum(sum_s[lid]*fac); }
              _Pragma("clang loop unroll(full)") for (int b=0;b<RB;++b) { int f=r*RB+b; if (f<8) x[f]=outputs[b][sg*BDP+lid]*fac; }
            }
            float acc=0; _Pragma("clang loop unroll(full)") for (int j=0;j<8;++j) { float t=simd_sum(x[j]); acc=(jl==j)?t:acc; }
            const float val=tsum==0.0f?acc:metal::precise::divide(acc,tsum);
            if (lid<8) {
              T gv=gate[int64_t(qs)*gate_strides[1]+int64_t(qh)*gate_strides[2]+int64_t(od0+int(lid))*gate_strides[3]];
              MTPFSSig sig; out[(size_t(os)*size_t(HQ)+size_t(qh))*D+size_t(od0)+size_t(lid)]=static_cast<T>(val)*sig(gv);
            }
            \(KernelScratch.clear("outputs max_s sum_s qrow krow"))
            """,
        header: sdpaHeader, ensureRowContiguous: false, mutableInputs: ["k_buf", "v_buf"])
}

/// Private to one assistant call. The D1 mask comes from acceptedDrafts
/// on this exact three-row window, so each index is either zero or one.
/// Use axis 1 for all gathers. Never flatten the batch into the time axis.
final class Qwen4TrioProjection {
    private let index: MLXArray
    private(set) var projected = false

    init(accepted: MLXArray) {
        precondition(accepted.dtype == .int32 && accepted.shape == [3])
        self.index = accepted.reshaped([3, 1, 1])
    }

    func supports(_ hyper: MLXArray, _ injection: MLXArray) -> Bool {
        !projected && hyper.shape == [3, 2, 8192] && injection.shape == [3, 2, 4]
            && hyper.dtype == .bfloat16 && injection.dtype == .bfloat16
    }

    func selected(_ tensor: MLXArray) -> MLXArray {
        takeAlong(tensor, index, axis: 1)
    }

    /// Refuse before changing output geometry. The full attention and KV
    /// append have already run, so a refusal must finish this same forward.
    func selectAttention(_ gated: MLXArray) -> MLXArray? {
        guard !projected, gated.dtype == .bfloat16, gated.shape == [3, 2, 4096]
        else { return nil }
        projected = true
        return selected(gated)
    }

    static let key = "DARKBLOOM_QWEN4_MTP_B3_PROJECT_ONE"

    static func requested(
        _ c: Qwen4ExpTextConfiguration, environment e: [String: String], gpu: String, arch: String
    ) -> Bool {
        e[key] == "1" && eligible(c, environment: e, gpu: gpu, arch: arch)
    }

    static let coldKey = "DARKBLOOM_QWEN4_MTP_B3_COLD_PREFOLD"
    static let parallelKey = "DARKBLOOM_QWEN4_MTP_B3_PARALLEL_IDS"

    static func allowsTrioDrafts(
        _ c: Qwen4ExpTextConfiguration, environment e: [String: String], gpu: String, arch: String
    ) -> Bool {
        guard e[coldKey] == "1" || e[parallelKey] == "1",
            e[coldKey] == nil || e[coldKey] == "1",
            e[parallelKey] == nil
                || (e[parallelKey] == "1" && e["DARKBLOOM_QWEN4_MTP_DRAFT_PICK"] == "1"),
            e["DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK"] == "1",
            e["DARKBLOOM_QWEN4_MTP_FIXED_DEPTH"] == "3",
            e["DARKBLOOM_QWEN4_MTP_PRIME_TOKENS"] == nil,
            e["DARKBLOOM_QWEN4_MTP_SKIP_PROMPT_REPLAY"] == nil,
            e["DARKBLOOM_QWEN4_MTP_SKIP_COLD_PROMPT_REPLAY"] == nil,
            e["DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED"] == nil,
            e["DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS"] == nil,
            e["DARKBLOOM_CBV2_MTP_JOIN_PICK"] == nil,
            e["DARKBLOOM_QWEN4_MTP_HEAD6"] == nil || e["DARKBLOOM_QWEN4_MTP_ACCEPT3"] == nil
        else { return false }
        return eligible(c, environment: e, gpu: gpu, arch: arch)
    }

    private static func eligible(
        _ c: Qwen4ExpTextConfiguration, environment e: [String: String], gpu: String, arch: String
    ) -> Bool {
        e["DARKBLOOM_PREFIX_CACHE"] == "0"
            && e["DARKBLOOM_PREFIX_CACHE_MEMORY"] == "0"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"] == "5"
            && e["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] == "1"
            && e["DARKBLOOM_QWEN4_FAIR_TAIL_TRIO"] == "1"
            && e["DARKBLOOM_QWEN4_MTP_B3_EARLY_MOE"] == nil
            && e["DARKBLOOM_QWEN4_JOIN_B3_PREFOLD"] == nil
            && e["DARKBLOOM_QWEN4_MTP_B3_EARLY_PICK"] == nil
            && e["DARKBLOOM_QWEN4_MTP_B3_JOIN"] == nil
            && e["DARKBLOOM_QWEN4_MTP_COHORT_ROW_BUDGET"] == nil
            && e["DARKBLOOM_QWEN4_MTP_B3_PREFOLD_PICK"] == nil
            && e["DARKBLOOM_QWEN4_MTP_COHORT_NEXT_STATE"] == nil
            && gpu == "Apple M5 Ultra" && arch == "applegpu_g17d"
            && (c.modelType == "qwen4_moe" || c.modelType == "qwen4_moe_text")
            && c.hiddenLayers == 40 && c.hiddenSize == 2048 && c.hcCount == 4
            && c.mtpNumHiddenLayers == 1 && c.vocabularySize == 248_320
            && !c.tieWordEmbeddings && c.numExperts == 256 && c.numExpertsPerTok == 8
            && c.moeIntermediateSize == 512 && c.sharedExpertIntermediateSize == 512
            && c.attentionHeads == 16 && c.kvHeads == 2 && c.headDim == 256
            && c.indexerNHeads == 4 && c.indexerKVHeads == 1 && c.indexerHeadDim == 128
            && c.indexerCompressRatio == 4 && c.indexerBudget == 2048
    }
}

extension Qwen4ExpInlineMTPAssistant: CBv2Accept3Source {
    static func allowsAccept3(_ env: [String: String], gpu: String, arch: String) -> Bool {
        env["DARKBLOOM_QWEN4_MTP_ACCEPT3"] == "1"
            && env["DARKBLOOM_QWEN4_MTP_B3_EARLY_MOE"] == nil
            && env["DARKBLOOM_QWEN4_JOIN_B3_PREFOLD"] == nil
            && env["DARKBLOOM_QWEN4_MTP_B3_PLANE_HEAD"] == nil
            && env["DARKBLOOM_QWEN4_MTP_HEAD6"] == nil
            && env["DARKBLOOM_QWEN4_GDN_MULTIROW_DEFERRED"] == nil
            && env["DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS"] == nil
            && env["DARKBLOOM_CBV2_MTP_JOIN_PICK"] == nil
            && env["DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK"] == "1"
            && env["DARKBLOOM_QWEN4_MTP_FIXED_DEPTH"] == "3"
            && env["DARKBLOOM_QWEN4_MTP_COHORT_MAX_DEPTH"] == "1"
            && env["DARKBLOOM_QWEN4_MTP_COHORT_MAX_ROWS"] == "5"
            && env["DARKBLOOM_PREFIX_CACHE"] == "0"
            && env["DARKBLOOM_PREFIX_CACHE_MEMORY"] == "0"
            && gpu == "Apple M5 Ultra" && arch == "applegpu_g17d"
    }

    private func prepareAccept3() {
        let env = Qwen4ExpEnvironment.snapshot
        guard env["DARKBLOOM_QWEN4_MTP_ACCEPT3"] == "1",
            Device.defaultDevice().deviceType == .gpu,
            Self.allowsAccept3(
                env, gpu: Qwen4ExpInexactOptIn.gpuName, arch: GPU.deviceInfo().architecture),
            installedVerificationMode == .rectangular, Self.cohortDrafts,
            !Self.forceDoubleForward, Self.shortlistSize == nil, mtp.layers.count == 1,
            target.model.exactMultirow
        else { return }
        let c = target.configuration
        guard c.modelType == "qwen4_moe" || c.modelType == "qwen4_moe_text",
            c.hiddenLayers == 40, c.hiddenSize == 2048, c.hcCount == 4,
            c.numExperts == 256, c.numExpertsPerTok == 8, c.moeIntermediateSize == 512,
            c.sharedExpertIntermediateSize == 512, c.mtpNumHiddenLayers == 1,
            c.vocabularySize == 248_320, !c.tieWordEmbeddings,
            c.attentionHeads == 16, c.kvHeads == 2, c.headDim == 256,
            c.indexerNHeads == 4, c.indexerKVHeads == 1, c.indexerHeadDim == 128,
            c.indexerCompressRatio == 4, c.indexerBudget == 2048
        else { return }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        accept3 = CBv2ParallelArgMax.Accept3.prepare()
    }

    package func accept3Plan(for model: any CBv2MTPSteppableModel) -> CBv2ParallelArgMax.Accept3? {
        guard let accept3, let identity = model.mtpTargetIdentity,
            identity == targetIdentity
        else { return nil }
        return accept3
    }
}
