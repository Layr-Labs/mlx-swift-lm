// Copyright © 2026 Eigen Labs.
//
// Fused Lightning MTP input fusion (`Qwen4ExpMTPModule.fuseInputs`) for 1...16
// token windows (chained draft steps, prefold verify windows, copy catch-ups).
// Launch A: `qwen4_mtp_fuse_embed_norms` (fused 8-bit embed + dual RMSNorm) or
// `qwen4_mtp_fuse_norms`. Launch B (`T = 1`): `qwen4_mtp_fuse_fc_r1` (low-GPR
// `GPR=56`, 4 SGs/TG) or `qwen4_mtp_fuse_fc` (`R=2`). Bit-checked at load.
// Switches: `DARKBLOOM_QWEN4_MTP_FUSE_INPUTS=0`,
// `DARKBLOOM_QWEN4_MTP_FUSE_FC_LOWGPR=0|1|force`,
// `DARKBLOOM_QWEN4_MTP_FUSE_EMBED_NORMS=0|1|force`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpMTPFuseInputs {
    static let envFlag = "DARKBLOOM_QWEN4_MTP_FUSE_INPUTS"
    static let maxTokens = 16
    static let rowsPerSimdgroup = 2

    private enum SwitchMode { case off, auto, force }
    private static func switchMode(_ key: String) -> SwitchMode {
        let raw = Qwen4ExpEnvironment.snapshot[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(raw) { return .off }
        return raw == "force" ? .force : .auto
    }

    private static func optInSwitchMode(_ key: String) -> SwitchMode {
        let raw = Qwen4ExpEnvironment.snapshot[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if raw == "force" { return .force }
        return ["1", "true", "on", "yes", "auto", "race"].contains(raw) ? .auto : .off
    }

    static let enabledByEnvironment: Bool = switchMode(envFlag) != .off
    private static let fcLowGPRMode = optInSwitchMode("DARKBLOOM_QWEN4_MTP_FUSE_FC_LOWGPR")
    private static let embedNormsMode = optInSwitchMode("DARKBLOOM_QWEN4_MTP_FUSE_EMBED_NORMS")

    private struct NormKey: Hashable {
        let dtype: DType; let weightDType: DType; let batch: Int; let tokens: Int
    }
    private struct EmbedNormKey: Hashable {
        let dtype: DType; let weightDType: DType
        let vocab: Int; let groups: Int; let groupSize: Int; let batch: Int; let tokens: Int
    }
    private struct FCKey: Hashable {
        let dtype: DType; let lowGPR: Bool; let batch: Int; let tokens: Int
    }
    private struct EmbedBound {
        let embedId: ObjectIdentifier
        let wPtr: UnsafeMutableRawPointer?; let sPtr: UnsafeMutableRawPointer?; let bPtr: UnsafeMutableRawPointer?
        let weight: MLXArray; let scales: MLXArray; let biases: MLXArray
        let vocab: Int; let groups: Int; let groupSize: Int
    }
    private struct Selection {
        let single: Bool; let multi: Bool; let fcLowGPR: Bool
        let embedSingle: Bool; let embedMulti: Bool; let embed: EmbedBound?
    }
    private typealias Banks = (fcE: QuantizedLinear, bE: MLXArray, fcH: QuantizedLinear, bH: MLXArray)

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verifiedModules: [ObjectIdentifier: Selection] = [:]
    nonisolated(unsafe) private static var normLaunches: [NormKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var embedNormLaunches: [EmbedNormKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var fcLaunches: [FCKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var countScalars: [Int: MLXArray] = [:]

    private static func cachedCount(_ count: Int) -> MLXArray {
        lock.withLock {
            if let hit = countScalars[count] { return hit }
            let arr = MLXArray([Int32(count)])
            eval(arr)
            if countScalars.count < 32 { countScalars[count] = arr }
            return arr
        }
    }

    private static func compatible(_ module: Qwen4ExpMTPModule) -> Banks? {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            module.hiddenSize == 2_048, module.hcCount == 4,
            module.preFcNormEmbedding.groupSize == nil, module.preFcNormEmbedding.dimensions == 2_048,
            module.preFcNormHidden.groupSize == nil, module.preFcNormHidden.dimensions == 8_192,
            module.preFcNormEmbedding.eps == module.preFcNormHidden.eps,
            module.preFcNormEmbedding.weight.shape == [2_048],
            module.preFcNormHidden.weight.shape == [8_192],
            module.preFcNormEmbedding.weight.dtype == module.preFcNormHidden.weight.dtype,
            [.bfloat16, .float32].contains(module.preFcNormEmbedding.weight.dtype),
            let fcE = module.fcEmbedding as? QuantizedLinear,
            let fcH = module.fcHidden as? QuantizedLinear,
            ObjectIdentifier(type(of: fcE)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: fcH)) == ObjectIdentifier(QuantizedLinear.self),
            fcE.bias == nil, fcH.bias == nil, fcE.mode == .affine, fcH.mode == .affine,
            fcE.bits == 8, fcH.bits == 8, fcE.groupSize == 64, fcH.groupSize == 64,
            let bE = fcE.biases, let bH = fcH.biases,
            fcE.weight.shape == [2_048, 512], fcH.weight.shape == [2_048, 512],
            fcE.scales.shape == [2_048, 32], fcH.scales.shape == [2_048, 32],
            bE.shape == [2_048, 32], bH.shape == [2_048, 32],
            fcE.weight.dtype == .uint32, fcH.weight.dtype == .uint32,
            fcE.scales.dtype == .bfloat16, fcH.scales.dtype == .bfloat16,
            bE.dtype == .bfloat16, bH.dtype == .bfloat16
        else { return nil }
        return (fcE, bE, fcH, bH)
    }

    private static func bindEmbed(_ embed: Embedding) -> EmbedBound? {
        guard let q = embed as? QuantizedEmbedding,
            q.mode == .affine, q.bits == 8, q.globalScale == nil,
            q.groupSize > 0, q.groupSize % 4 == 0,
            q.weight.dtype == .uint32, q.weight.ndim == 2, q.weight.dim(1) == 512,
            q.scales.dtype == .bfloat16, q.scales.ndim == 2,
            let biases = q.biases, biases.dtype == .bfloat16, biases.shape == q.scales.shape,
            q.scales.dim(0) == q.weight.dim(0), q.scales.dim(1) * q.groupSize == 2_048,
            let bw = Qwen4ExpPLEShardGather.boundRows(q.weight),
            let bs = Qwen4ExpPLEShardGather.boundRows(q.scales),
            let bb = Qwen4ExpPLEShardGather.boundRows(biases)
        else { return nil }
        return EmbedBound(
            embedId: ObjectIdentifier(q), wPtr: q.weight.ctx.ctx,
            sPtr: q.scales.ctx.ctx, bPtr: biases.ctx.ctx,
            weight: bw, scales: bs, biases: bb,
            vocab: q.weight.dim(0), groups: q.scales.dim(1), groupSize: q.groupSize)
    }

    static func apply(
        _ module: Qwen4ExpMTPModule, tokenEmbeddings: MLXArray, hidden: MLXArray
    ) -> MLXArray? {
        let id = ObjectIdentifier(module)
        guard tokenEmbeddings.ndim == 3, hidden.ndim == 3,
            tokenEmbeddings.dim(0) == hidden.dim(0), tokenEmbeddings.dim(1) == hidden.dim(1),
            tokenEmbeddings.dim(2) == 2_048, hidden.dim(2) == 8_192,
            tokenEmbeddings.dtype == .bfloat16, hidden.dtype == .bfloat16,
            let total = Optional(tokenEmbeddings.dim(0) * tokenEmbeddings.dim(1)),
            (1 ... maxTokens).contains(total),
            let sel = lock.withLock({ verifiedModules[id] }),
            total == 1 ? sel.single : sel.multi,
            let banks = compatible(module)
        else { return nil }
        return launchUnchecked(module, banks: banks, tokenEmbeddings: tokenEmbeddings, hidden: hidden, lowGPR: sel.fcLowGPR)
    }

    static func apply(
        _ module: Qwen4ExpMTPModule, tokenIds: MLXArray, embedTokens: Embedding, hidden: MLXArray
    ) -> MLXArray? {
        let id = ObjectIdentifier(module)
        guard tokenIds.ndim == 2, hidden.ndim == 3,
            tokenIds.dim(0) == hidden.dim(0), tokenIds.dim(1) == hidden.dim(1),
            hidden.dim(2) == 8_192, hidden.dtype == .bfloat16,
            let total = Optional(tokenIds.dim(0) * tokenIds.dim(1)),
            (1 ... maxTokens).contains(total),
            let sel = lock.withLock({ verifiedModules[id] }),
            total == 1 ? sel.embedSingle : sel.embedMulti,
            let eb = sel.embed, let q = embedTokens as? QuantizedEmbedding,
            eb.embedId == ObjectIdentifier(q),
            eb.wPtr == q.weight.ctx.ctx, eb.sPtr == q.scales.ctx.ctx, eb.bPtr == q.biases?.ctx.ctx,
            let banks = compatible(module)
        else { return nil }
        return launchEmbedUnchecked(module, banks: banks, embed: eb, tokenIds: tokenIds, hidden: hidden, lowGPR: sel.fcLowGPR)
    }

    private static func finishFC(
        _ module: Qwen4ExpMTPModule, banks: Banks, normed: [MLXArray],
        batch: Int, tokens: Int, total: Int, countArr: MLXArray, lowGPR: Bool
    ) -> MLXArray {
        if total > 1 {
            let pe = module.fcEmbedding(normed[0].reshaped(batch, tokens, 2_048))
            let ph = module.fcHidden(normed[1].reshaped(batch, tokens, 4, 2_048))
            return (pe.expandedDimensions(axis: -2) + ph).reshaped(batch, tokens, 8_192)
        }
        let fKey = FCKey(dtype: .bfloat16, lowGPR: lowGPR, batch: batch, tokens: tokens)
        let fLaunch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = fcLaunches[fKey] { return hit }
            let built: MLXFast.MLXFastKernel.Launch
            if lowGPR {
                built = fcR1Kernel.prepare(
                    template: [("T", DType.bfloat16), ("K_SIZE", 2_048), ("N_SIZE", 2_048), ("GS", 64)],
                    grid: (32, 4, 512), threadGroup: (32, 4, 1),
                    outputShapes: [[batch, tokens, 8_192]], outputDTypes: [.bfloat16])
            } else {
                let r = rowsPerSimdgroup
                built = fcKernel.prepare(
                    template: [("T", DType.bfloat16), ("K_SIZE", 2_048), ("N_SIZE", 2_048), ("GS", 64), ("ROWS", r), ("MAX_T", 1)],
                    grid: (32, 2, 2_048 / (2 * r)), threadGroup: (32, 2, 1),
                    outputShapes: [[batch, tokens, 8_192]], outputDTypes: [.bfloat16])
            }
            if fcLaunches.count < 32 { fcLaunches[fKey] = built }
            return built
        }
        var ins = [normed[0], normed[1], banks.fcE.weight, banks.fcE.scales, banks.bE, banks.fcH.weight, banks.fcH.scales, banks.bH]
        if !lowGPR { ins.append(countArr) }
        return fLaunch(ins)[0]
    }

    private static func launchUnchecked(
        _ module: Qwen4ExpMTPModule, banks: Banks,
        tokenEmbeddings: MLXArray, hidden: MLXArray, lowGPR: Bool
    ) -> MLXArray {
        let batch = tokenEmbeddings.dim(0), tokens = tokenEmbeddings.dim(1), total = batch * tokens
        let eps = Qwen4ExpRMSNormKernel.cachedScalar(module.preFcNormEmbedding.eps)
        let countArr = cachedCount(total)
        let nKey = NormKey(dtype: .bfloat16, weightDType: module.preFcNormEmbedding.weight.dtype, batch: batch, tokens: tokens)
        let nLaunch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = normLaunches[nKey] { return hit }
            let built = normsKernel.prepare(
                template: [("T", DType.bfloat16), ("WT", module.preFcNormEmbedding.weight.dtype)],
                grid: (1_024, 1, total * 2), threadGroup: (1_024, 1, 1),
                outputShapes: [[total, 2_048], [total, 8_192]], outputDTypes: [.bfloat16, .bfloat16])
            if normLaunches.count < 32 { normLaunches[nKey] = built }
            return built
        }
        let normed = nLaunch([tokenEmbeddings, hidden, module.preFcNormEmbedding.weight, module.preFcNormHidden.weight, eps, countArr])
        return finishFC(module, banks: banks, normed: normed, batch: batch, tokens: tokens, total: total, countArr: countArr, lowGPR: lowGPR)
    }

    private static func launchEmbedUnchecked(
        _ module: Qwen4ExpMTPModule, banks: Banks, embed: EmbedBound,
        tokenIds: MLXArray, hidden: MLXArray, lowGPR: Bool
    ) -> MLXArray {
        let batch = tokenIds.dim(0), tokens = tokenIds.dim(1), total = batch * tokens
        let eps = Qwen4ExpRMSNormKernel.cachedScalar(module.preFcNormEmbedding.eps)
        let countArr = cachedCount(total)
        let flatIds = tokenIds.dtype == .int32 ? tokenIds.reshaped(total) : tokenIds.reshaped(total).asType(.int32)
        let eKey = EmbedNormKey(
            dtype: .bfloat16, weightDType: module.preFcNormEmbedding.weight.dtype,
            vocab: embed.vocab, groups: embed.groups, groupSize: embed.groupSize, batch: batch, tokens: tokens)
        let eLaunch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let hit = embedNormLaunches[eKey] { return hit }
            let built = embedNormsKernel.prepare(
                template: [("T", DType.bfloat16), ("WT", module.preFcNormEmbedding.weight.dtype),
                           ("VOCAB", embed.vocab), ("GROUPS", embed.groups), ("GS", embed.groupSize)],
                grid: (1_024, 1, total * 2), threadGroup: (1_024, 1, 1),
                outputShapes: [[total, 2_048], [total, 8_192]], outputDTypes: [.bfloat16, .bfloat16])
            if embedNormLaunches.count < 32 { embedNormLaunches[eKey] = built }
            return built
        }
        let normed = eLaunch([flatIds, embed.weight, embed.scales, embed.biases, hidden,
                              module.preFcNormEmbedding.weight, module.preFcNormHidden.weight, eps, countArr])
        return finishFC(module, banks: banks, normed: normed, batch: batch, tokens: tokens, total: total, countArr: countArr, lowGPR: lowGPR)
    }

    @discardableResult
    static func preCheck(_ module: Qwen4ExpMTPModule, embedTokens: Embedding? = nil) -> Bool {
        guard let banks = compatible(module) else { return false }
        let id = ObjectIdentifier(module)
        if lock.withLock({ verifiedModules[id] != nil }) { return true }
        func stockGraph(_ e: MLXArray, _ h: MLXArray, tokens: Int) -> MLXArray {
            (module.fcEmbedding(module.preFcNormEmbedding(e)).expandedDimensions(axis: -2)
                + module.fcHidden(module.preFcNormHidden(h).reshaped(1, tokens, 4, 2_048))).reshaped(1, tokens, 8_192)
        }
        func bitsMatch(_ a: MLXArray, _ b: MLXArray) -> Bool {
            eval(a, b)
            return all(a.view(dtype: .uint16) .== b.view(dtype: .uint16)).item(Bool.self)
        }
        let probes: [(Int, Float)] = [(1, 0.8), (2, 2.5), (4, 0.05), (13, 0.4)]
        var ok = true
        for (p, (tokens, scale)) in probes.enumerated() where ok {
            let e = (MLXRandom.normal([1, tokens, 2_048], key: MLXRandom.key(UInt64(0x4D54_5030 + p * 2))) * scale).asType(.bfloat16)
            let h = (MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5031 + p * 2))) * scale).asType(.bfloat16)
            ok = bitsMatch(stockGraph(e, h, tokens: tokens), launchUnchecked(module, banks: banks, tokenEmbeddings: e, hidden: h, lowGPR: false))
        }
        var r1Ok = ok && fcLowGPRMode != .off
        for (p, scale) in [Float(0.8), 2.5, 0.05].enumerated() where r1Ok {
            let e = (MLXRandom.normal([1, 1, 2_048], key: MLXRandom.key(UInt64(0x4D54_5060 + p * 2))) * scale).asType(.bfloat16)
            let h = (MLXRandom.normal([1, 1, 8_192], key: MLXRandom.key(UInt64(0x4D54_5061 + p * 2))) * scale).asType(.bfloat16)
            r1Ok = bitsMatch(stockGraph(e, h, tokens: 1), launchUnchecked(module, banks: banks, tokenEmbeddings: e, hidden: h, lowGPR: true))
        }
        var useSingle = false, useMulti = false, useLowGPR = false
        var useEmbedSingle = false, useEmbedMulti = false, eOk = false
        var embedBound: EmbedBound? = nil
        if ok {
            func makeInputs(tokens: Int) -> ([MLXArray], [MLXArray]) {
                var es = [MLXArray](), hs = [MLXArray]()
                for i in 0 ..< 3 {
                    es.append(MLXRandom.normal([1, tokens, 2_048], key: MLXRandom.key(UInt64(0x4D54_5100 + tokens * 8 + i))).asType(.bfloat16))
                    hs.append(MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5200 + tokens * 8 + i))).asType(.bfloat16))
                }
                eval(es + hs)
                return (es, hs)
            }
            let (es1, hs1) = makeInputs(tokens: 1)
            useSingle = (try? Qwen4ExpKernelChoice.preferAlternative("mtp fuse inputs T=1", outputs: 1) { alt, i in
                [alt ? launchUnchecked(module, banks: banks, tokenEmbeddings: es1[i], hidden: hs1[i], lowGPR: false)
                     : stockGraph(es1[i], hs1[i], tokens: 1)]
            }) ?? false
            if r1Ok {
                let r1Won = fcLowGPRMode == .force || ((try? Qwen4ExpKernelChoice.preferAlternative(
                    "mtp fuse inputs T=1 lowGPR vs " + (useSingle ? "R2" : "stock"), outputs: 1) { alt, i in
                    if alt { return [launchUnchecked(module, banks: banks, tokenEmbeddings: es1[i], hidden: hs1[i], lowGPR: true)] }
                    return [useSingle ? launchUnchecked(module, banks: banks, tokenEmbeddings: es1[i], hidden: hs1[i], lowGPR: false)
                                      : stockGraph(es1[i], hs1[i], tokens: 1)]
                }) ?? false)
                if r1Won { useSingle = true; useLowGPR = true }
            }
            let (es4, hs4) = makeInputs(tokens: 4)
            useMulti = (try? Qwen4ExpKernelChoice.preferAlternative("mtp fuse inputs T=4", outputs: 1) { alt, i in
                [alt ? launchUnchecked(module, banks: banks, tokenEmbeddings: es4[i], hidden: hs4[i], lowGPR: false)
                     : stockGraph(es4[i], hs4[i], tokens: 4)]
            }) ?? false

            if let embedTokens, embedNormsMode != .off, let eb = bindEmbed(embedTokens) {
                eOk = true
                for (p, (tokens, scale)) in probes.enumerated() where eOk {
                    var rawIds = [Int32]()
                    for j in 0 ..< tokens {
                        let pick = j == 0 ? (p == 0 ? 0 : eb.vocab / 2)
                            : (j == tokens - 1 ? eb.vocab - 1 : (j * 19_391 + p * 7_919) % eb.vocab)
                        rawIds.append(Int32(pick))
                    }
                    let idArr = MLXArray(rawIds, [1, tokens])
                    let h = (MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5300 + p))) * scale).asType(.bfloat16)
                    eOk = bitsMatch(
                        stockGraph(embedTokens(idArr), h, tokens: tokens),
                        launchEmbedUnchecked(module, banks: banks, embed: eb, tokenIds: idArr, hidden: h, lowGPR: useLowGPR))
                }
                if eOk {
                    embedBound = eb
                    func chooseEmbed(tokens: Int, label: String, hasInc: Bool) -> Bool {
                        if embedNormsMode == .force { return true }
                        var idBatches = [MLXArray](), hs = [MLXArray]()
                        for i in 0 ..< 3 {
                            var vals = [Int32]()
                            for j in 0 ..< tokens { vals.append(Int32((i * 97 + j * 13_109) % eb.vocab)) }
                            idBatches.append(MLXArray(vals, [1, tokens]))
                            hs.append(MLXRandom.normal([1, tokens, 8_192], key: MLXRandom.key(UInt64(0x4D54_5400 + tokens * 8 + i))).asType(.bfloat16))
                        }
                        eval(idBatches + hs)
                        return (try? Qwen4ExpKernelChoice.preferAlternative(label, outputs: 1) { alt, i in
                            if alt {
                                return [launchEmbedUnchecked(module, banks: banks, embed: eb, tokenIds: idBatches[i], hidden: hs[i], lowGPR: useLowGPR)]
                            }
                            let emb = module.embedRows.apply(embedTokens, idBatches[i]) ?? embedTokens(idBatches[i])
                            return [hasInc ? launchUnchecked(module, banks: banks, tokenEmbeddings: emb, hidden: hs[i], lowGPR: useLowGPR)
                                           : stockGraph(emb, hs[i], tokens: tokens)]
                        }) ?? false
                    }
                    useEmbedSingle = chooseEmbed(tokens: 1, label: "mtp fuse embed+inputs T=1", hasInc: useSingle)
                    useEmbedMulti = chooseEmbed(tokens: 4, label: "mtp fuse embed+inputs T=4", hasInc: useMulti)
                }
            }
            lock.withLock {
                verifiedModules[id] = Selection(
                    single: useSingle, multi: useMulti, fcLowGPR: useLowGPR,
                    embedSingle: useEmbedSingle, embedMulti: useEmbedMulti,
                    embed: (useEmbedSingle || useEmbedMulti) ? embedBound : nil)
            }
        }
        FileHandle.standardError.write(Data(
            "[qwen4-mtp-fuse-inputs] load-time self-check: \(ok ? "ok (single=\(useSingle), multi=\(useMulti), fcLowGPR=\(useLowGPR), embedSingle=\(useEmbedSingle), embedMulti=\(useEmbedMulti), r1Ok=\(r1Ok), eOk=\(eOk))" : "mismatched (off)")\n".utf8))
        return ok
    }

    private static func normSource(embed: Bool) -> String {
        let loadEmb = embed ? """
int64_t r = int64_t(ids[row]);
if (r < 0) r += int64_t(VOCAB);
const bool valid = (r >= 0 && r < int64_t(VOCAB));
const device uint8_t* wb = (const device uint8_t*)ew;
const int base = t * N_READS, grp = base / GS;
const T scale = valid ? es[r * GROUPS + grp] : T(0);
const T bias = valid ? eb[r * GROUPS + grp] : T(0);
T evs[N_READS];
for (int i = 0; i < N_READS; ++i) {
  const uint8_t d = valid ? wb[r * D + base + i] : uint8_t(0);
  evs[i] = valid ? (scale * d + bias) : T(0);
}
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  for (int i = 0; i < N_READS; ++i) {
    const float xv = static_cast<float>(evs[i]);
    vals[i] = xv; tot = (xv * xv) + tot;
  }
  tot = 0.0f + tot;
}
""" : """
const device T* x_row = e + size_t(row) * D;
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  for (int i = 0; i < N_READS; ++i) {
    const float xv = static_cast<float>(x_row[t * N_READS + i]);
    vals[i] = xv; tot = (xv * xv) + tot;
  }
  tot = 0.0f + tot;
}
"""
        return """
constexpr int N_READS = 4;
alignas(16) threadgroup float partials[32];
const uint lane = thread_index_in_simdgroup, v = simdgroup_index_in_threadgroup, z = threadgroup_position_in_grid.z;
const uint total = uint(count[0]);
const int t = int(v) * 32 + int(lane);
if (z < total) {
  constexpr int D = 8192, TG = 1024, BLOCKS = 2;
  const device T* x_row = h + size_t(z) * D;
  device T* y_row = nh + size_t(z) * D;
  float vals[BLOCKS * N_READS], tot = 0.0f;
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    for (int blk = 0; blk < BLOCKS; ++blk) {
      for (int i = 0; i < N_READS; ++i) {
        const float xv = static_cast<float>(x_row[blk * TG * N_READS + t * N_READS + i]);
        vals[blk * N_READS + i] = xv; tot = (xv * xv) + tot;
      }
    }
    tot = 0.0f + tot;
  }
  const float part = simd_sum(tot);
  if (lane == 0) partials[v] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sum = simd_sum(partials[lane]);
  float inv;
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    inv = metal::precise::rsqrt(sum * (1.0f / float(D)) + eps[0]);
  }
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    for (int blk = 0; blk < BLOCKS; ++blk) {
      for (int i = 0; i < N_READS; ++i) {
        const int idx = blk * TG * N_READS + t * N_READS + i;
        y_row[idx] = static_cast<T>((vals[blk * N_READS + i] * inv) * (1.0f + static_cast<float>(wh[idx])));
      }
    }
  }
} else {
  constexpr int D = 2048, NS = 16;
  const uint row = z - total;
  float vals[N_READS], tot = 0.0f;
  if (v < uint(NS)) {
    \(loadEmb)
    const float part = simd_sum(tot);
    if (lane == 0) partials[v] = part;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (v < uint(NS)) {
    device T* y_row = ne + size_t(row) * D;
    const float sum = simd_sum(int(lane) < NS ? partials[lane] : 0.0f);
    float inv;
    {
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      inv = metal::precise::rsqrt(sum * (1.0f / float(D)) + eps[0]);
    }
    {
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      for (int i = 0; i < N_READS; ++i) {
        const int idx = t * N_READS + i;
        y_row[idx] = static_cast<T>((vals[i] * inv) * (1.0f + static_cast<float>(we[idx])));
      }
    }
  }
}
\(KernelScratch.clear("partials"))
"""
    }

    private static let normsKernel = MLXFast.metalKernel(
        name: "qwen4_mtp_fuse_norms",
        inputNames: ["e", "h", "we", "wh", "eps", "count"],
        outputNames: ["ne", "nh"],
        source: normSource(embed: false),
        ensureRowContiguous: true)

    private static let embedNormsKernel = MLXFast.metalKernel(
        name: "qwen4_mtp_fuse_embed_norms",
        inputNames: ["ids", "ew", "es", "eb", "h", "we", "wh", "eps", "count"],
        outputNames: ["ne", "nh"],
        source: normSource(embed: true),
        ensureRowContiguous: true)

    private static let fcR1Kernel = MLXFast.metalKernel(
        name: "qwen4_mtp_fuse_fc_r1",
        inputNames: ["ne", "nh", "we", "se", "be", "wh", "sh", "bh"],
        outputNames: ["y"],
        source: """
constexpr int VPT = 8, BLOCK = VPT * 32, SCALE_STEP = GS / VPT;
const uint n_tile = threadgroup_position_in_grid.z, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const int out_row = int(n_tile) * 4 + int(sg);
if (out_row >= N_SIZE) return;
const int in_vec_size_w = K_SIZE, in_vec_size_g = K_SIZE / GS;
const device uint8_t* wse = (const device uint8_t*)we + out_row * in_vec_size_w + int(lane) * VPT;
auto sce = se + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
auto bse = be + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
const device uint8_t* wsh = (const device uint8_t*)wh + out_row * in_vec_size_w + int(lane) * VPT;
auto sch = sh + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
auto bsh = bh + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
const device T* xpe = ne + int(lane) * VPT;
const device T* xph = nh + int(lane) * VPT;
float res[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
for (int k = 0; k < K_SIZE; k += BLOCK) {
  float wf[VPT], xv[VPT];
  float sc_v = 0.0f, bs_v = 0.0f;
  _Pragma("clang loop unroll(disable)")
  for (int s = 0; s < 5; ++s) {
    if (s == 0) {
      qmv_unpack_h<VPT, 8>(wse, wf);
      sc_v = float(sce[0]); bs_v = float(bse[0]);
    } else if (s == 1) {
      qmv_unpack_h<VPT, 8>(wsh, wf);
      sc_v = float(sch[0]); bs_v = float(bsh[0]);
    }
    const device T* xp = (s == 0) ? xpe : (xph + (s - 1) * K_SIZE);
    const float sum = qmv_load_vector<T, VPT, 8>(xp, xv);
    res[s] += qmv_qdot_unpacked<VPT, 8>(wf, xv, sc_v, bs_v, sum);
  }
  wse += BLOCK; sce += BLOCK / GS; bse += BLOCK / GS;
  wsh += BLOCK; sch += BLOCK / GS; bsh += BLOCK / GS;
  xpe += BLOCK; xph += BLOCK;
}
const T pe = T(simd_sum(res[0]));
for (int s = 0; s < 4; ++s) {
  const T ph = T(simd_sum(res[1 + s]));
  if (lane == 0) y[size_t(s) * N_SIZE + out_row] = pe + ph;
}
""",
        header: aluCopyAffineQMVHeader + aluCopyMultiTokenHeader + "\n",
        ensureRowContiguous: true)

    private static let fcKernel = MLXFast.metalKernel(
        name: "qwen4_mtp_fuse_fc",
        inputNames: ["ne", "nh", "we", "se", "be", "wh", "sh", "bh", "tokens"],
        outputNames: ["y"],
        source: """
constexpr int VPT = 8, BLOCK = VPT * 32, SCALE_STEP = GS / VPT, R = ROWS, BN = 2 * R;
const uint n_tile = threadgroup_position_in_grid.z, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const int out_row = int(n_tile) * BN + int(sg) * R;
if (out_row >= N_SIZE) return;
const int count = min(MAX_T, int(tokens[0])), in_vec_size_w = K_SIZE, in_vec_size_g = K_SIZE / GS;
const device uint8_t* wse = (const device uint8_t*)we + out_row * in_vec_size_w + int(lane) * VPT;
auto sce = se + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
auto bse = be + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
const device uint8_t* wsh = (const device uint8_t*)wh + out_row * in_vec_size_w + int(lane) * VPT;
auto sch = sh + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
auto bsh = bh + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
const device T* xpe = ne + int(lane) * VPT;
const device T* xph = nh + int(lane) * VPT;
float res_e[MAX_T][R], res_h[MAX_T][4][R];
_Pragma("clang loop unroll(full)")
for (int t = 0; t < MAX_T; ++t) {
  _Pragma("clang loop unroll(full)")
  for (int row = 0; row < R; ++row) {
    res_e[t][row] = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < 4; ++s) res_h[t][s][row] = 0.0f;
  }
}
for (int k = 0; k < K_SIZE; k += BLOCK) {
  float xve[MAX_T][VPT], sume[MAX_T], xvh[MAX_T][4][VPT], sumh[MAX_T][4];
  _Pragma("clang loop unroll(full)")
  for (int t = 0; t < MAX_T; ++t) {
    if (MAX_T == 1 || t < count) {
      sume[t] = qmv_load_vector<T, VPT, 8>(xpe + t * K_SIZE, xve[t]);
      _Pragma("clang loop unroll(full)")
      for (int s = 0; s < 4; ++s) sumh[t][s] = qmv_load_vector<T, VPT, 8>(xph + (t * 4 + s) * K_SIZE, xvh[t][s]);
    }
  }
  _Pragma("clang loop unroll(full)")
  for (int row = 0; row < R; ++row) {
    float wfe[VPT], wfh[VPT];
    qmv_unpack_h<VPT, 8>(wse + row * in_vec_size_w, wfe);
    const float se_v = float(sce[row * in_vec_size_g]), be_v = float(bse[row * in_vec_size_g]);
    qmv_unpack_h<VPT, 8>(wsh + row * in_vec_size_w, wfh);
    const float sh_v = float(sch[row * in_vec_size_g]), bh_v = float(bsh[row * in_vec_size_g]);
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < MAX_T; ++t) {
      if (MAX_T == 1 || t < count) {
        res_e[t][row] += qmv_qdot_unpacked<VPT, 8>(wfe, xve[t], se_v, be_v, sume[t]);
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < 4; ++s) res_h[t][s][row] += qmv_qdot_unpacked<VPT, 8>(wfh, xvh[t][s], sh_v, bh_v, sumh[t][s]);
      }
    }
  }
  wse += BLOCK; sce += BLOCK / GS; bse += BLOCK / GS;
  wsh += BLOCK; sch += BLOCK / GS; bsh += BLOCK / GS;
  xpe += BLOCK; xph += BLOCK;
}
_Pragma("clang loop unroll(full)")
for (int t = 0; t < MAX_T; ++t) {
  if (MAX_T > 1 && t >= count) break;
  _Pragma("clang loop unroll(full)")
  for (int row = 0; row < R; ++row) {
    const int n = out_row + row;
    const T pe = T(simd_sum(res_e[t][row]));
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < 4; ++s) {
      const T ph = T(simd_sum(res_h[t][s][row]));
      if (lane == 0) y[(size_t(t) * 4 + size_t(s)) * N_SIZE + n] = pe + ph;
    }
  }
}
""",
        header: aluCopyAffineQMVHeader + aluCopyMultiTokenHeader + "\n",
        ensureRowContiguous: true)
}
