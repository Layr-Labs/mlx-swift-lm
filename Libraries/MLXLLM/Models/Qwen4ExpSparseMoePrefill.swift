// Copyright © 2026 Eigen Labs.
//
// Qwen4 (qwen4_moe) MoE prefill: the routed experts and the sigmoid-gated
// shared expert of one prompt window `[1, T, 2048]` (T > 32: more than 256
// sorted assignments, past the per-assignment QMV), as a
// Qwen4-owned dispatch from `Qwen4ExpDecoderLayer.routedMLP`. Qwen4 A3B's
// MoE: a dense bf16 router 2048 -> 256, a precise softmax and the top-8 with
// normalized scores, 256 experts of 4-bit g64 affine fused gate/up
// (2048 -> 2 x 512) and down (512 -> 2048), SwiGLU, a slot-order weighted
// combine, and a shared expert (8-bit g128, 512 wide) gated by
// sigmoid(shared_expert_gate(x)).
//
// This first version is the same graph the shared `Qwen35SparseMoeBlock`
// builds for these windows, op for op (so the same bits), split into named
// prefill profile stages (`DARKBLOOM_QWEN4_PREFILL_PROFILE=1`):
//   moe.router   gate(x), precise softmax, top-8 (argpartition), normalize
//   moe.sort     the route sort: order, its inverse, the replicated rows
//   moe.gateup   sorted gather QMM over the fused gate/up bank
//   moe.swiglu   silu(gate) * up
//   moe.down     sorted gather QMM over the down bank
//   moe.combine  the inverse-order slot-order weighted sum
//   moe.shared   the shared expert; moe.sgate its N = 1 gate; the combine
// Faster exact kernels replace stages one at a time behind their own
// switches. `DARKBLOOM_QWEN4_MOE_PREFILL=0` keeps the shared block.
// Where the GPU has tensor units the expert GEMMs run on Qwen4ExpNAXGateUp
// (MLX's sorted NAX arithmetic per element; row map, SwiGLU epilogue and
// down projection behind their own switches; kill
// `DARKBLOOM_QWEN4_MOE_NAX_GATEUP=0`), each kernel kind checked bit for bit
// against this graph before it is used.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSparseMoePrefill {
    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_PREFILL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// Sorted windows of up to this many expert assignments take the
    /// per-assignment QMV in the shared block (`Qwen4ExpAffineQMV.maxAssignments`,
    /// asserted equal in the tests); this dispatch covers the windows past it,
    /// where the expert GEMMs are MLX's sorted gather QMM.
    static let qmvSortedAssignmentLimit = 256

    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    static func snapshot() -> Int { lock.withLock { calls } }

    typealias Bank = (
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
    )

    /// The block's routed gate/up and down banks (4-bit g64 affine, no bias,
    /// no global scales), or nil.
    static func expertBanks(_ switchMLP: SwitchGLU) -> (gateUp: Bank, down: Bank)? {
        guard let (gateUp, down) = switchMLP.qwen4PrefillProjections else { return nil }
        func bank(_ q: QuantizedSwitchLinear) -> Bank? {
            guard q.mode == .affine, let biases = q.biases, q.bits == 4, q.groupSize == 64,
                q.weight.dtype == .uint32, q.weight.ndim == 3,
                q.scales.dtype == .bfloat16, biases.dtype == .bfloat16
            else { return nil }
            return (q.weight, q.scales, biases, q.bits, q.groupSize)
        }
        guard let g = bank(gateUp), let d = bank(down) else { return nil }
        return (g, d)
    }

    /// The block's banks where this dispatch covers a window whose routed
    /// experts read `rows` of its tokens, or nil.
    private static func coveredBanks(_ block: Qwen35SparseMoeBlock, _ x: MLXArray, rows: Int)
        -> (gateUp: Bank, down: Bank)?
    {
        let env = Qwen4ExpEnvironment.snapshot
        guard isEnabled, x.ndim == 3, x.dim(0) == 1, rows * 8 > qmvSortedAssignmentLimit,
            x.dtype == .bfloat16, x.dim(2) == 2048,
            block.numExperts == 256, block.topK == 8, block.normTopkProb,
            Qwen4ExpFusions.isEnabled, Qwen4ExpRowOwnedRouter.enabled(),
            Qwen4WeightedExpertUnsort.isEnabled(),
            Qwen4ExpExactSharedGate.enabled(environment: env),
            env["DARKBLOOM_QWEN4_A3B_PREFILL_TILES"] != "1",
            SwitchGLUSortScope.minimumAssignments == nil,
            !Qwen35BatchDecodeProjection.applies(x),
            let banks = expertBanks(block.switchMLP)
        else { return nil }
        return banks
    }

    /// Router: dense bf16 gate, precise softmax, top-8, normalized scores.
    /// `early`: the shared expert encoded among the router's small launches.
    private static func route(
        _ block: Qwen35SparseMoeBlock, _ x: MLXArray,
        early: (act: MLXArray, output: MLXArray, gate: MLXArray)?
    ) -> (expertIDs: MLXArray, routeScores: MLXArray) {
        var logits = block.gate(x)
        if let early { logits = depends(input: logits, dependencies: [early.act]) }
        if Qwen4ExpFusedRouter.isPrefillEnabled, Qwen4ExpFusedRouter.isEnabled {
            let routed = Qwen4ExpPrefillRouter.route(logits)
            guard let early else { return routed }
            return (
                depends(input: routed.expertIDs, dependencies: [early.output, early.gate]),
                routed.routeScores
            )
        }
        if Qwen4ExpPrefillMoE.routerEnabled, Qwen4ExpSparseMoeRowRouter.enabledOverride == nil {
            let routed = Qwen4ExpPrefillMoE.route(logits: logits)
            guard let early else { return routed }
            // Sorting consumes IDs. Connect the early projections to
            // that input so they are scheduled before the expert sort.
            return (
                depends(input: routed.expertIDs, dependencies: [early.output, early.gate]),
                routed.routeScores
            )
        }
        var probabilities = MLX.softmax(logits, axis: -1, precise: true)
        if let early {
            probabilities = depends(
                input: probabilities, dependencies: [early.output, early.gate])
        }
        if Qwen4ExpSparseMoeRowRouter.isEnabled,
            Qwen4ExpPrefillRowOwnedRoute.enabled
                || Qwen4ExpSparseMoeRowRouter.enabledOverride == true,
            Qwen4ExpSparseMoeRowRouter.applies(probabilities: probabilities, rows: x.dim(1))
        {
            return Qwen4ExpSparseMoeRowRouter.route(probabilities: probabilities, rows: x.dim(1))
        }
        if Qwen4ExpSparseMoeRowRouter.enabledOverride == nil,
            Qwen4ExpPrefillRowOwnedRoute.enabled, probabilities.dtype == .bfloat16,
            probabilities.dim(-1) == 256
        {
            return qwen35A3BRowOwnedRoute(probabilities, rows: probabilities.size / 256)
        }
        return qwen35A3BStockRoute(probabilities, topK: 8, normalize: true)
    }

    /// One routed projection on the route sort's own tiles: the register
    /// kernel (`regFast`) or the tensor-unit GEMM of `schedule`, each checked
    /// on first use against `fallback`, which also serves what they decline.
    private static func projectOwned(
        _ kind: String, _ input: MLXArray, _ bank: Bank, owned: Qwen4ExpPrefillMoE.Sorted?,
        rowMap: MLXArray?, swiGLU: Bool, regFast: Bool, schedule: Qwen4ExpPrefillMoENax.Schedule,
        experts: Int, panels: Qwen4ExpPrefillMoEAhead.Panels?, fallback: () -> MLXArray
    ) -> MLXArray {
        if regFast {
            return Qwen4ExpPrefillMoERegFast.project(
                kind, input, owned: owned, rowMap: rowMap, bank: bank, swiGLU: swiGLU,
                experts: experts, panel: swiGLU ? panels?.up : panels?.down,
                fallback: fallback)
        }
        guard let owned,
            Qwen4ExpPrefillMoENax.supports(
                x: input, sorted: owned, rowMap: rowMap, weight: bank.weight,
                scales: bank.scales, biases: bank.biases, swiGLU: swiGLU, schedule: schedule)
        else { return fallback() }
        return Qwen4ExpNAXGateUp.checked(
            "pfmoe \(kind) \(schedule)", rows: owned.ids.size, experts: experts,
            kernel: {
                Qwen4ExpPrefillMoENax.launch(
                    x: input, sorted: owned, rowMap: rowMap, weight: bank.weight,
                    scales: bank.scales, biases: bank.biases, swiGLU: swiGLU,
                    schedule: schedule)
            },
            stock: fallback)
    }

    /// The block's output for a prompt window, or nil (the caller keeps the
    /// shared block). When `tailRows > 0 && tailRows < x.dim(1)`, router and
    /// shared expert still run on the full window (keeping identical split-K
    /// reduction order on M5 Max), while routed MoE sort/GEMMs/combine run on
    /// only the last `tailRows` rows and leading unread rows are zero-padded.
    /// `replicateLastRow` (narrow tail only): the routed rows are the last row
    /// `tailRows` times (its input, expert ids and scores), so the window keeps
    /// its row count, schedule and kernels, but streams only that row's eight
    /// experts. Only the last output row is then meaningful
    /// (`Qwen4ExpLastLayerTail.preCheckOneRowMoE`).
    static func apply(
        _ block: Qwen35SparseMoeBlock, _ x: MLXArray, tailRows: Int = 0,
        replicateLastRow: Bool = false, panels: Qwen4ExpPrefillMoEAhead.Panels? = nil
    ) -> MLXArray? {
        let length = x.ndim == 3 ? x.dim(1) : 0
        let narrowTail = tailRows > 0 && tailRows < length
        let activeLength = narrowTail ? tailRows : length
        guard let banks = coveredBanks(block, x, rows: activeLength) else { return nil }
        typealias P = Qwen4ExpDecodeProfile
        let tailStart = narrowTail ? (length - tailRows) : 0
        let activeShape = [x.dim(0), activeLength, x.dim(2)]
        let hidden = 512
        // Diagnostic builds only (`-DQWEN4_NAX_DIAG_SELFTEST`): the once-per-
        // process device self-test of the tensor-unit kernels on these banks.
        if Qwen4ExpNAXGateUp.selfTestRequested {
            Qwen4ExpNAXGateUp.runSelfTestOnce(
                gateUp: (banks.gateUp.weight, banks.gateUp.scales, banks.gateUp.biases),
                down: (banks.down.weight, banks.down.scales, banks.down.biases), hidden: hidden)
        }

        // Router: dense bf16 gate, precise softmax, top-8, normalized scores.
        // The row-owned top-8 kernel (the decode route) computes each row
        // exactly as the stock route does, in one launch.
        // The shared expert reads only `x`: encoded among the router's small
        // launches, it runs beside them instead of behind the routed experts
        // (`Qwen4ExpPrefillShared`).
        // BESIDE_EXPERTS: the shared expert is encoded after the route sort, in
        // the barrier epochs of the routed gate/up and down, instead of beside
        // the router's small launches. Encoding order only (MLX depends).
        let besideExperts = Qwen4ExpPrefillShared.besideExperts && Qwen4ExpPrefillShared.runsEarly
        let routerEarly = besideExperts ? nil : Qwen4ExpPrefillShared.early(block, x)
        let route = P.substage(
            "moe.router",
            { Self.route(block, x, early: routerEarly) },
            arrays: { [$0.expertIDs, $0.routeScores] })
        let routedX: MLXArray
        let routedIDs: MLXArray
        let routedScores: MLXArray
        if narrowTail && replicateLastRow {
            let lastRow: Int = length - 1
            let xShape: [Int] = [x.dim(0), tailRows, x.dim(2)]
            let idShape: [Int] = [x.dim(0), tailRows, route.expertIDs.dim(2)]
            let scoreShape: [Int] = [x.dim(0), tailRows, route.routeScores.dim(2)]
            let lastX: MLXArray = x[0..., lastRow..., 0...]
            let lastIDs: MLXArray = route.expertIDs[0..., lastRow..., 0...]
            let lastScores: MLXArray = route.routeScores[0..., lastRow..., 0...]
            // Materialized rows (no stride-0 views reach the custom kernels).
            let repeatedX: MLXArray = broadcast(lastX, to: xShape)
            let repeatedIDs: MLXArray = broadcast(lastIDs, to: idShape)
            let repeatedScores: MLXArray = broadcast(lastScores, to: scoreShape)
            routedX = contiguous(repeatedX)
            routedIDs = contiguous(repeatedIDs)
            routedScores = contiguous(repeatedScores)
        } else if narrowTail {
            routedX = x[0..., tailStart..., 0...]
            routedIDs = route.expertIDs[0..., tailStart..., 0...]
            routedScores = route.routeScores[0..., tailStart..., 0...]
        } else {
            routedX = x
            routedIDs = route.expertIDs
            routedScores = route.routeScores
        }
        let flatX = routedX.reshaped([-1, routedX.dim(-1)])
        let flatIndices = routedIDs.reshaped([-1, 8])
        let weights = routedScores.reshaped([-1, 8]).asType(x.dtype)

        // The tensor-unit expert GEMMs (Qwen4ExpNAXGateUp; nil without tensor
        // units or with the kill), each checked against the stock graph below
        // before it is used.
        // Only windows MLX itself sends to its sorted NAX kernel (at least
        // 1024 sorted rows: 128 tokens); shorter ones keep the stock graph,
        // whose gather QMV these kernels do not reproduce.
        let nax =
            activeLength * 8 >= Qwen4ExpNAXGateUp.sortedRouteRows(experts: block.numExperts)
            ? Qwen4ExpNAXGateUp.activeOptions : nil
        let rowMapped = nax?.rowMap == true

        // Route sort (stable by expert, then route), its inverse, and the
        // replicated token rows (or, row-mapped, each sorted row's token row:
        // the replicated copy is then only built by the self-check).
        // Row-mapped, the counting sort (Qwen4ExpPrefillMoE.sort) writes the
        // same integers plus the NAX GEMMs' tile descriptors in one launch.
        // REG_FAST: 32-row tiles for windows the register kernel serves.
        let regFast = Qwen4ExpPrefillMoERegFast.applies(tokens: activeLength)
        let sorted = P.substage(
            "moe.sort",
            {
                () -> (
                    rows: MLXArray?, ids: MLXArray, inverse: MLXArray, rowMap: MLXArray?,
                    counted: Qwen4ExpPrefillMoE.Sorted?
                ) in
                if rowMapped {
                    let flat = flatIndices.flattened()
                    func stockSort() -> (ids: MLXArray, inverse: MLXArray, rowMap: MLXArray) {
                        let order = argSort(flat)
                        if let tail = Qwen4ExpMoESortTail.apply(flat: flat, order: order, topK: 8) {
                            return (tail.ids, tail.inverse, tail.rowMap)
                        }
                        return (flat[order], argSort(order), order.floorDivide(8).asType(.uint32))
                    }
                    if !Qwen4ExpPrefillMoENax.gemmEnabled,
                        let counted = Qwen4ExpMoECountSort.apply(
                            flat: flat, experts: block.numExperts, topK: 8)
                    {
                        return (nil, counted.ids, counted.inverse, counted.rowMap, nil)
                    }
                    if let counted = Qwen4ExpPrefillMoE.sort(
                        flat: flat,
                        tileRows: regFast
                            ? Qwen4ExpPrefillMoERegFast.tileRows
                            : Qwen4ExpPrefillMoENax.tileRows(tokens: activeLength),
                        reference: stockSort)
                    {
                        return (nil, counted.ids, counted.inverse, counted.rowMap, counted)
                    }
                    let stock = stockSort()
                    return (nil, stock.ids, stock.inverse, stock.rowMap, nil)
                }
                let (rows, ids, inverse) = gatherSort(
                    x: MLX.expandedDimensions(flatX, axes: [-2, -3]), indices: flatIndices)
                return (rows, ids, inverse, nil, nil)
            },
            arrays: { sort in
                [sort.ids, sort.inverse] + [sort.rows, sort.rowMap].compactMap { $0 }
            })
        let ids = sorted.ids
        // Opt-in (`Qwen4ExpPromptExpertForms.sharedLast`): the shared expert behind the
        // routed launch of each stage, where it runs while that one drains.
        let sharedLast = besideExperts && Qwen4ExpPromptExpertForms.sharedLast
        var early =
            routerEarly
            ?? (besideExperts && !sharedLast
                ? Qwen4ExpPrefillShared.early(block, depends(input: x, dependencies: [ids])) : nil)
        let inverseOrder = sorted.inverse
        let rows: () -> MLXArray = {
            sorted.rows ?? MLX.expandedDimensions(flatX[sorted.rowMap!], axis: -2)
        }

        func gatherQMM(_ input: MLXArray, _ bank: Bank) -> MLXArray {
            Qwen4ExpActivation.keep(
                MLX.gatherQuantizedMM(
                    input, bank.weight, scales: bank.scales, biases: bank.biases,
                    lhsIndices: nil, rhsIndices: ids, transpose: true,
                    groupSize: bank.groupSize, bits: bank.bits, mode: .affine,
                    sortedIndices: true))
        }
        func swiGLU(_ gateUp: MLXArray) -> MLXArray {
            compiledSiluProduct(gateUp[.ellipsis, ..<hidden], gateUp[.ellipsis, hidden...])
        }
        let naxIDs = ids.dtype == .uint32 ? ids : ids.asType(.uint32)
        let naxGateUpInputPlain = rowMapped ? flatX : (sorted.rows ?? flatX)
        // Beside the experts: the shared gate/up and gate are encoded just before
        // the routed gate/up, in its epoch (no buffer of theirs is read by it).
        let naxGateUpInput =
            besideExperts && routerEarly == nil && early != nil
            ? depends(input: naxGateUpInputPlain, dependencies: [early!.act, early!.gate])
            : naxGateUpInputPlain
        let naxGateUpOptions = nax.map {
            Qwen4ExpNAXGateUp.gateUpOptions(forPromptTokens: x.dim(1), $0)
        }
        let naxGateUp =
            nax.map {
                Qwen4ExpNAXGateUp.supports(
                    x: naxGateUpInput, ids: naxIDs, rowMap: sorted.rowMap,
                    weight: banks.gateUp.weight, scales: banks.gateUp.scales,
                    biases: banks.gateUp.biases)
                    && (!$0.swiGLU || banks.gateUp.weight.dim(1) == 2 * hidden)
            } ?? false
        func naxProject(
            _ input: MLXArray, _ bank: Bank, rowMap: MLXArray?, swiGLU: Bool,
            options: Qwen4ExpNAXGateUp.Options
        ) -> MLXArray {
            Qwen4ExpNAXGateUp.launch(
                x: input, ids: naxIDs, rowMap: rowMap, weight: bank.weight, scales: bank.scales,
                biases: bank.biases, swiGLU: swiGLU, options: options)
        }

        let owned = sorted.counted
        let schedule = Qwen4ExpPrefillMoENax.schedule(tokens: activeLength)
        func ownedChecked(
            _ kind: String, _ input: MLXArray, _ bank: Bank, rowMap: MLXArray?, swiGLU: Bool,
            fallback: () -> MLXArray
        ) -> MLXArray {
            projectOwned(
                kind, input, bank, owned: owned, rowMap: rowMap, swiGLU: swiGLU, regFast: regFast,
                schedule: schedule, experts: block.numExperts, panels: panels, fallback: fallback)
        }

        var activated: MLXArray
        if let nax, let gateUpOptions = naxGateUpOptions, naxGateUp, nax.swiGLU {
            activated = P.substage("moe.gateup") {
                ownedChecked(
                    "gateup+swiglu", naxGateUpInput, banks.gateUp, rowMap: sorted.rowMap,
                    swiGLU: true
                ) {
                    Qwen4ExpNAXGateUp.checked(
                        "gateup+swiglu \(gateUpOptions)", rows: naxIDs.size,
                        experts: block.numExperts,
                        kernel: {
                            naxProject(
                                naxGateUpInput, banks.gateUp, rowMap: sorted.rowMap, swiGLU: true,
                                options: gateUpOptions)
                        },
                        stock: { swiGLU(gatherQMM(rows(), banks.gateUp)) })
                }
            }
        } else if let gateUpOptions = naxGateUpOptions, naxGateUp {
            let gateUp = P.substage("moe.gateup") {
                ownedChecked(
                    "gateup", naxGateUpInput, banks.gateUp, rowMap: sorted.rowMap,
                    swiGLU: false
                ) {
                    Qwen4ExpNAXGateUp.checked(
                        "gateup \(gateUpOptions)", rows: naxIDs.size, experts: block.numExperts,
                        kernel: {
                            naxProject(
                                naxGateUpInput, banks.gateUp, rowMap: sorted.rowMap, swiGLU: false,
                                options: gateUpOptions)
                        },
                        stock: { gatherQMM(rows(), banks.gateUp) })
                }
            }
            activated = P.substage("moe.swiglu") { swiGLU(gateUp) }
        } else {
            let gateUp = P.substage("moe.gateup") { gatherQMM(rows(), banks.gateUp) }
            activated = P.substage("moe.swiglu") { swiGLU(gateUp) }
        }
        // Beside the experts: the shared down projection in the routed down's epoch.
        if besideExperts, routerEarly == nil, !sharedLast, let early {
            activated = depends(input: activated, dependencies: [early.output])
        }
        if sharedLast {
            early = Qwen4ExpPrefillShared.early(
                block, depends(input: x, dependencies: [activated]))
            // The routed down waits for this stage, the shared down for the routed one.
            if let early {
                activated = depends(input: activated, dependencies: [early.act, early.gate])
            }
        }
        let down: MLXArray
        if let nax, nax.down,
            Qwen4ExpNAXGateUp.supports(
                x: activated, ids: naxIDs, rowMap: nil, weight: banks.down.weight,
                scales: banks.down.scales, biases: banks.down.biases)
        {
            down = P.substage("moe.down") {
                ownedChecked("down", activated, banks.down, rowMap: nil, swiGLU: false) {
                    Qwen4ExpNAXGateUp.checked(
                        "down \(nax)", rows: naxIDs.size, experts: block.numExperts,
                        kernel: {
                            naxProject(
                                activated, banks.down, rowMap: nil, swiGLU: false, options: nax)
                        },
                        stock: { gatherQMM(activated, banks.down) })
                }
            }
        } else {
            down = P.substage("moe.down") { gatherQMM(activated, banks.down) }
        }
        if sharedLast, let first = early {
            early = (
                first.act,
                Qwen4ExpPrefillShared.down(
                    block.sharedExpert, depends(input: first.act, dependencies: [down])),
                first.gate
            )
        }
        // Shared expert, its N = 1 gate (kept on full x so split-K matches
        // bit-for-bit, then sliced to the active tail), and the gated combine.
        let sharedYFull = P.substage("moe.shared") {
            early?.output ?? Qwen4ExpPrefillShared.output(block.sharedExpert, x)
        }
        let sharedGateFull = P.substage("moe.sgate") {
            early?.gate ?? Qwen4ExpAffineQMM.apply(block.sharedExpertGate, x)
        }
        let sharedY = narrowTail ? sharedYFull[0..., tailStart..., 0...] : sharedYFull
        let sharedGate = narrowTail ? sharedGateFull[0..., tailStart..., 0...] : sharedGateFull
        func finish(_ activeY: MLXArray) -> MLXArray {
            lock.withLock { calls += 1 }
            guard narrowTail else { return activeY }
            let zeros = MLXArray.zeros(
                [x.dim(0), tailStart, activeY.dim(2)], dtype: activeY.dtype)
            return concatenated([zeros, activeY], axis: 1)
        }
        if let fused = Qwen4ExpMoEPrefillCombine.apply(
            sortedOutputs: MLX.squeezed(down, axis: -2), inverseOrder: inverseOrder,
            weights: weights, sharedGate: sharedGate, sharedY: sharedY, outputShape: activeShape)
        {
            return finish(fused)
        }
        let combined = P.substage("moe.combine") {
            weightedExpertUnsort(
                sortedOutputs: MLX.squeezed(down, axis: -2), inverseOrder: inverseOrder,
                weights: weights
            ).reshaped(activeShape)
        }

        let y = P.substage("moe.mix") {
            Qwen4ExpFusions.sharedExpertCombine(combined, sharedGate, sharedY)
        }
        return finish(y)
    }

    /// The block's outputs for two neighbouring windows of one prompt, with the
    /// routed experts' weights read once for both; nil where a window or the
    /// sum is not covered (the caller runs the two apart). Router, shared
    /// expert and combine stay each window's own launches, because MLX splits
    /// their reductions by the window's rows. An expert tile computes a row the
    /// same whatever rows stand beside it, so the sort and the two expert
    /// launches take the rows of both. Both windows must be long enough for the
    /// sorted expert route they take alone. Checked at load
    /// (`Qwen4ExpPromptPair.preCheck`).
    static func applyPair(
        _ block: Qwen35SparseMoeBlock, _ first: MLXArray, _ second: MLXArray,
        panels: Qwen4ExpPrefillMoEAhead.Panels? = nil
    ) -> (first: MLXArray, second: MLXArray)? {
        let experts = block.numExperts
        let windows = [first, second]
        guard windows.allSatisfy({ $0.ndim == 3 }) else { return nil }
        let rows = windows.map { $0.dim(1) }
        let total = rows[0] + rows[1]
        guard let banks = coveredBanks(block, first, rows: rows[0]),
            coveredBanks(block, second, rows: rows[1]) != nil,
            rows.allSatisfy({ $0 * 8 >= Qwen4ExpNAXGateUp.sortedRouteRows(experts: experts) }),
            Qwen4ExpPrefillMoENax.gemmEnabled,
            let nax = Qwen4ExpNAXGateUp.activeOptions, nax.rowMap, nax.swiGLU, nax.down,
            Qwen4ExpPrefillShared.besideExperts, Qwen4ExpPrefillShared.runsEarly,
            Qwen4ExpPromptExpertForms.sharedLast,
            Qwen4ExpMoEPrefillCombine.enabledByEnvironment, Qwen4ExpMoEPrefillCombine.verified
        else { return nil }
        let routes = windows.map { route(block, $0, early: nil) }
        let x = concatenated(windows.map { $0.reshaped([-1, $0.dim(2)]) }, axis: 0)
        let flat = concatenated(routes.map { $0.expertIDs.flattened() }, axis: 0)
        let regFast = Qwen4ExpPrefillMoERegFast.applies(tokens: total)
        let schedule = Qwen4ExpPrefillMoENax.schedule(tokens: total)
        guard
            let sorted = Qwen4ExpPrefillMoE.sort(
                flat: flat,
                tileRows: regFast ? Qwen4ExpPrefillMoERegFast.tileRows : schedule.tileRows,
                reference: {
                    let order = argSort(flat)
                    return (flat[order], argSort(order), order.floorDivide(8).asType(.uint32))
                })
        else { return nil }
        func project(
            _ kind: String, _ input: MLXArray, _ bank: Bank, rowMap: MLXArray?, swiGLU: Bool,
            fallback: () -> MLXArray
        ) -> MLXArray {
            projectOwned(
                kind, input, bank, owned: sorted, rowMap: rowMap, swiGLU: swiGLU, regFast: regFast,
                schedule: schedule, experts: experts, panels: panels, fallback: fallback)
        }
        func stock(_ input: MLXArray, _ bank: Bank) -> MLXArray {
            Qwen4ExpActivation.keep(
                MLX.gatherQuantizedMM(
                    input, bank.weight, scales: bank.scales, biases: bank.biases,
                    lhsIndices: nil, rhsIndices: sorted.ids, transpose: true,
                    groupSize: bank.groupSize, bits: bank.bits, mode: .affine,
                    sortedIndices: true))
        }
        var activated = project(
            "gateup+swiglu", x, banks.gateUp, rowMap: sorted.rowMap, swiGLU: true
        ) {
            let gateUp = stock(
                MLX.expandedDimensions(x[sorted.rowMap], axis: -2), banks.gateUp)
            return compiledSiluProduct(gateUp[.ellipsis, ..<512], gateUp[.ellipsis, 512...])
        }
        // As in `apply`: each stage of the shared experts behind the routed launch.
        let shared = windows.compactMap {
            Qwen4ExpPrefillShared.early(block, depends(input: $0, dependencies: [activated]))
        }
        guard shared.count == 2 else { return nil }
        activated = depends(
            input: activated, dependencies: shared.flatMap { [$0.act, $0.gate] })
        let down = project("down", activated, banks.down, rowMap: nil, swiGLU: false) {
            stock(activated, banks.down)
        }
        let sharedY = shared.map {
            Qwen4ExpPrefillShared.down(
                block.sharedExpert, depends(input: $0.act, dependencies: [down]))
        }
        let outputs = MLX.squeezed(down, axis: -2)
        let parts = [0 ..< rows[0] * 8, rows[0] * 8 ..< total * 8]
        let combined = windows.indices.compactMap { index in
            Qwen4ExpMoEPrefillCombine.apply(
                sortedOutputs: outputs, inverseOrder: sorted.inverse[parts[index]],
                weights: routes[index].routeScores.reshaped([-1, 8]).asType(first.dtype),
                sharedGate: shared[index].gate, sharedY: sharedY[index],
                outputShape: windows[index].shape, partial: true)
        }
        guard combined.count == 2 else { return nil }
        lock.withLock { calls += 1 }
        return (combined[0], combined[1])
    }
}

/// The row-mapped route sort's integer tail in one launch: from `order =
/// argSort(flat)` it writes the sorted expert ids `flat[order]`, the inverse
/// permutation (the scatter `inverse[order[i]] = i`, which equals
/// `argSort(order)` because `order` is a permutation) and each sorted row's
/// token row `order / topK`. Integer copies and one integer division only, so
/// the results equal the four launches it replaces. Kill:
/// DARKBLOOM_QWEN4_MOE_SORT_TAIL=0.
enum Qwen4ExpMoESortTail {
    static let envFlag = "DARKBLOOM_QWEN4_MOE_SORT_TAIL"
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct LaunchKey: Hashable {
        let n: Int
        let topK: Int
    }

    private static let launchCacheLimit = 64
    private static let launchCacheLock = NSLock()
    nonisolated(unsafe) private static var launchCache: [LaunchKey: MLXFast.MLXFastKernel.Launch] =
        [:]

    private static func cachedLaunch(
        for key: LaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchCacheLock.withLock {
            if let cached = launchCache[key] { return cached }
            let launch = build()
            if launchCache.count < launchCacheLimit {
                launchCache[key] = launch
            }
            return launch
        }
    }

    static func apply(flat: MLXArray, order: MLXArray, topK: Int)
        -> (ids: MLXArray, inverse: MLXArray, rowMap: MLXArray)?
    {
        guard enabled, flat.ndim == 1, order.ndim == 1, flat.dtype == .uint32,
            order.dtype == .uint32, flat.size == order.size, flat.size > 0, topK > 0
        else { return nil }
        let n = flat.size
        let launch = cachedLaunch(for: LaunchKey(n: n, topK: topK)) {
            kernel.prepare(
                template: [("K", topK)],
                grid: (n, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[n], [n], [n]],
                outputDTypes: [.uint32, .uint32, .uint32])
        }
        let out = launch([flat, order])
        return (out[0], out[1], out[2])
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_moe_sort_tail",
        inputNames: ["flat", "order"],
        outputNames: ["ids", "inv", "rm"],
        source: """
            const uint i = thread_position_in_grid.x;
            if (i >= uint(order_shape[0])) { return; }
            const uint o = order[i];
            ids[i] = flat[o];
            inv[o] = i;
            rm[i] = o / uint(K);
            """)
}

/// Prompt windows route with the row-owned top-8 kernel
/// (`qwen35A3BRowOwnedRoute`, the decode route for 1...16 rows) in place of
/// argpartition, gather, sum and divide. Each row is computed independently
/// and MLX's sort and 8-wide row sum do not depend on the row count, so the
/// ids and scores are the same bits. Kill:
/// DARKBLOOM_QWEN4_PREFILL_ROW_OWNED_ROUTE=0.
enum Qwen4ExpPrefillRowOwnedRoute {
    static let envFlag = "DARKBLOOM_QWEN4_PREFILL_ROW_OWNED_ROUTE"
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
}

/// The row-mapped route sort in one launch: a stable counting sort of the
/// expert ids. Element j with id e lands at rank (ids < e) + (earlier
/// elements with id e), which is its position in MLX's stable `argSort(flat)`
/// (a merge sort that keeps equal keys in index order). It writes the same
/// three integer arrays as `Qwen4ExpMoESortTail` after that sort. Every
/// threadgroup counts all ids, so it is limited to `maxAssignments`. Kill:
/// DARKBLOOM_QWEN4_MOE_COUNT_SORT=0.
enum Qwen4ExpMoECountSort {
    static let envFlag = "DARKBLOOM_QWEN4_MOE_COUNT_SORT"
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    static let maxAssignments = 16 * 1024
    static let threadsPerGroup = 256

    private struct LaunchKey: Hashable {
        let n: Int
        let experts: Int
        let topK: Int
    }

    private static let launchCacheLimit = 64
    private static let launchCacheLock = NSLock()
    nonisolated(unsafe) private static var launchCache: [LaunchKey: MLXFast.MLXFastKernel.Launch] =
        [:]

    private static func cachedLaunch(
        for key: LaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchCacheLock.withLock {
            if let cached = launchCache[key] { return cached }
            let launch = build()
            if launchCache.count < launchCacheLimit {
                launchCache[key] = launch
            }
            return launch
        }
    }

    static func apply(flat: MLXArray, experts: Int, topK: Int)
        -> (ids: MLXArray, inverse: MLXArray, rowMap: MLXArray)?
    {
        guard enabled, flat.ndim == 1, flat.dtype == .uint32, flat.size > 0,
            flat.size <= maxAssignments, experts == 256, topK > 0
        else { return nil }
        let n = flat.size
        let groups = (n + threadsPerGroup - 1) / threadsPerGroup
        let launch = cachedLaunch(for: LaunchKey(n: n, experts: experts, topK: topK)) {
            kernel.prepare(
                template: [("K", topK), ("E", experts)],
                grid: (groups * threadsPerGroup, 1, 1), threadGroup: (threadsPerGroup, 1, 1),
                outputShapes: [[n], [n], [n]],
                outputDTypes: [.uint32, .uint32, .uint32])
        }
        let out = launch([flat])
        return (out[0], out[1], out[2])
    }

    // Ids >= E (none from a finite route) share the last bucket, so the
    // outputs stay a permutation.
    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_moe_count_sort",
        inputNames: ["flat"],
        outputNames: ["ids", "inv", "rm"],
        source: """
            constexpr uint TPG = 256;
            const uint tid = thread_position_in_threadgroup.x;
            const uint i0 = threadgroup_position_in_grid.x * TPG;
            const uint n = uint(flat_shape[0]);
            const uint i = i0 + tid;
            alignas(16) threadgroup uint total[E + 1];
            alignas(16) threadgroup uint before[E + 1];
            alignas(16) threadgroup uint base[E + 1];
            alignas(16) threadgroup uint keys[TPG];
            for (uint b = tid; b <= uint(E); b += TPG) {
              total[b] = 0;
              before[b] = 0;
            }
            keys[tid] = i < n ? min(uint(flat[i]), uint(E)) : uint(E);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = tid; j < n; j += TPG) {
              const uint key = min(uint(flat[j]), uint(E));
              atomic_fetch_add_explicit(
                  (threadgroup atomic_uint*)&total[key], 1u, memory_order_relaxed);
              if (j < i0) {
                atomic_fetch_add_explicit(
                    (threadgroup atomic_uint*)&before[key], 1u, memory_order_relaxed);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = tid; b <= uint(E); b += TPG) {
              uint s = before[b];
              for (uint k = 0; k < b; ++k) {
                s += total[k];
              }
              base[b] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (i < n) {
              const uint mine = keys[tid];
              uint r = base[mine];
              for (uint t = 0; t < tid; ++t) {
                r += keys[t] == mine ? 1u : 0u;
              }
              ids[r] = flat[i];
              inv[i] = r;
              rm[r] = i / uint(K);
            }
            \(KernelScratch.clear("total before base keys"))
            """)
}
