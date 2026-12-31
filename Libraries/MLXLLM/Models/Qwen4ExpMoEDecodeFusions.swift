// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Qwen4 MoE decode launches folded with exact arithmetic (B1 decode and
// short verify columns). Each fold reproduces the unfused launches' values:
//
// - shared expert front: gate, up, the compiled SwiGLU and the N=1 shared
//   gate logit in one launch (`Qwen4ExpAffineQMV.trySharedExpertFront`);
// - expert combine: the routed rows' BF16 weighted sum (MLX's sequential
//   reduction order over the 8 slots, `qwen35_a3b_combine_bf16_exact`) and
//   the shared-expert combine `combined + sigmoid(gate) * shared` in one
//   launch, for one or two token rows at the A3B geometry.
//
// Diagnostic only: `DARKBLOOM_QWEN4_MOE_DECODE_FOLDS=0` keeps the separate
// launches.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpMoEDecodeFolds {
    static let flag = "DARKBLOOM_QWEN4_MOE_DECODE_FOLDS"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    static let enabledByEnvironment = enabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// Token rows the tail and combine folds serve: decode and MTP verify
    /// windows below the 64-assignment sort threshold (top-8). Each row's
    /// weighted sum keeps MLX's per-output sequential slot order
    /// (`col_reduce_small` over the 8 slots) at every such width
    /// (`testQwen4CombineMatchesWeightedSumAtVerifyWidths`).
    static let maxRows = 7

    /// `DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS=1` (exact `1`): Flash-Next
    /// (`qwen4_exp*`, hidden 2560, routed/shared intermediate 640, E512, top-K
    /// 10) routed and shared MoE folds for `flatIndices.size < 64` (rows 1...6
    /// where the parent uses `weightedExpertSum`). Default off; any other value
    /// keeps the parent launches byte for byte. The top-10 weighted sum follows
    /// MLX `col_reduce_small`'s lane order for 10 slots.
    static let flashNextFlag = "DARKBLOOM_QWEN4_MOE_FLASHNEXT_FOLDS"

    static func flashNextEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        environment[flashNextFlag] == "1"
    }

    static let flashNextEnabledByEnvironment = flashNextEnabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var flashNextOverride: Bool?
    static var isFlashNextEnabled: Bool { flashNextOverride ?? flashNextEnabledByEnvironment }

    /// Flash-Next geometry qualification: `qwen4_exp*` geometry (hidden 2560,
    /// routed intermediate 640, shared intermediate 640, E512, top-K 10) on
    /// family 17. `family` is resolved lazily inside this function (the
    /// hardware lookup is skipped when the opt-in is off, because
    /// `flashNextQualified` short-circuits before calling it).
    static func flashNextGeometryQualified(
        modelType: String?, hidden: Int, intermediate: Int, experts: Int, topK: Int,
        sharedIntermediate: Int = 640,
        family: Int? = nil
    ) -> Bool {
        let resolvedFamily: Int
        if let override = flashNextFamilyOverride {
            resolvedFamily = override
        } else if let family {
            resolvedFamily = family
        } else if let probe = familyLookupProbe {
            resolvedFamily = probe()
        } else {
            resolvedFamily = AffineQuantizedVectors.family()
        }
        return resolvedFamily == 17
            && modelType?.hasPrefix("qwen4_exp") == true
            && hidden == 2_560 && intermediate == 640 && sharedIntermediate == 640
            && experts == 512 && topK == 10
    }

    /// Flash-Next MoE fold qualification: the geometry above with the opt-in on.
    static func flashNextQualified(
        modelType: String?, hidden: Int, intermediate: Int, experts: Int, topK: Int,
        sharedIntermediate: Int = 640,
        family: Int? = nil
    ) -> Bool {
        isFlashNextEnabled
            && flashNextGeometryQualified(
                modelType: modelType, hidden: hidden, intermediate: intermediate,
                experts: experts, topK: topK, sharedIntermediate: sharedIntermediate,
                family: family)
    }

    /// Tests only (nil: the GPU family's).
    @TaskLocal static var flashNextFamilyOverride: Int?
    /// Tests only: observes/drives the hardware-family lookup and proves it is
    /// skipped when the opt-in is off.
    @TaskLocal static var familyLookupProbe: (@Sendable () -> Int)?
    /// Tests only: injects qualification for a block-level wiring test without
    /// materializing a 512-expert checkpoint.
    @TaskLocal static var flashNextQualificationOverride: Bool?

    private static let flashNextLock = NSLock()
    nonisolated(unsafe) private static var flashNextFrontCalls = 0
    nonisolated(unsafe) private static var flashNextTailCalls = 0
    nonisolated(unsafe) private static var flashNextCombineCalls = 0

    static func resetFlashNextInvocations() {
        flashNextLock.lock()
        flashNextFrontCalls = 0
        flashNextTailCalls = 0
        flashNextCombineCalls = 0
        flashNextLock.unlock()
    }

    static var flashNextInvocationCount: Int {
        flashNextLock.lock()
        defer { flashNextLock.unlock() }
        return flashNextFrontCalls + flashNextTailCalls + flashNextCombineCalls
    }

    static func flashNextInvocationCounts() -> (front: Int, tail: Int, combine: Int) {
        flashNextLock.lock()
        defer { flashNextLock.unlock() }
        return (flashNextFrontCalls, flashNextTailCalls, flashNextCombineCalls)
    }

    private static func recordFlashNextFront() {
        flashNextLock.lock()
        flashNextFrontCalls += 1
        flashNextLock.unlock()
    }

    private static func recordFlashNextTail() {
        flashNextLock.lock()
        flashNextTailCalls += 1
        flashNextLock.unlock()
    }

    private static func recordFlashNextCombine() {
        flashNextLock.lock()
        flashNextCombineCalls += 1
        flashNextLock.unlock()
    }

    /// Exact multirow calls (`[B, T, H]`, B > 1: decode rows or MTP cohort
    /// verify windows): every fold launch runs each token row on its own
    /// grid slice with the one-token arithmetic, so up to sixteen token rows
    /// keep each request's one-request bits (the sort threshold that bounds
    /// `maxRows` is a one-request window's).
    /// `DARKBLOOM_QWEN4_MULTIROW_MOE_FOLDS=0` keeps `maxRows`.
    static let multirowRows = 16
    static let multirowFolds: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_MOE_FOLDS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Multirow calls keep the router folded into the front at every row
    /// count: every routed threadgroup recomputes its row's softmax and top-8
    /// from the router logits (the same ids and scores as the router's own
    /// launch). On A3B decode rows the fold measured faster than a separate
    /// routing launch at 4-8 rows (plain and MTP, c4 +0.9...+5 %, c8 +0.6...
    /// +2.9 % on short, diverse and long-prompt rows). With
    /// `DARKBLOOM_QWEN4_MULTIROW_MOE_ROUTER_LAUNCH=1` (or `true`, `on`, `yes`)
    /// calls of `routerLaunchRows` or more token rows route in their own
    /// launch (`Qwen4ExpFusedRouter`) and the front takes the selected ids, as
    /// before; `0`, `false`, `off`, `no` keep the fold.
    static let routerLaunchRows = 4
    static let multirowRouterLaunch = routerLaunchRequested(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_MOE_ROUTER_LAUNCH"])
    /// `1`, `true`, `on`, `yes` (any case, trimmed): the separate routing
    /// launch; anything else (unset, `0`, `false`, `off`, `no`): the fold.
    static func routerLaunchRequested(_ raw: String?) -> Bool {
        let value = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return ["1", "true", "on", "yes"].contains(value)
    }
    /// Multirow calls run the front and tail with rows on grid y and weight
    /// tiles on z, every row's threadgroup of one tile back to back (the
    /// shared expert's and a common expert's tiles read once for the rows).
    /// `DARKBLOOM_QWEN4_MULTIROW_MOE_ROWS_ADJACENT=0` keeps tiles on y.
    static let multirowRowsAdjacent: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_MOE_ROWS_ADJACENT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var rowsAdjacentOverride: Bool?
    static func rowsAdjacent(multirow: Bool) -> Bool {
        multirow && (rowsAdjacentOverride ?? multirowRowsAdjacent)
    }

    /// One-request MoE calls of 2 ... `maxRows` token rows (MTP verify
    /// windows `[1, W, H]`, short prefill / suffix chunks, the MTP head's
    /// first-step catch-up) run the MoE front and tail on the same
    /// rows-adjacent grid, so the shared expert's tiles and an expert two of
    /// the call's tokens chose are read once for the call instead of once per
    /// token (the tiles-on-y grid dispatches each token's tiles after the
    /// previous token's). The rows-adjacent kernels are the same source with
    /// the grid indices swapped, so each token row keeps its one-token decode
    /// bits. `DARKBLOOM_QWEN4_MOE_WINDOW_ROWS_ADJACENT=0` keeps tiles on y.
    static let windowRowsAdjacent: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_WINDOW_ROWS_ADJACENT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var windowRowsAdjacentOverride: Bool?
    /// The MoE front and tail grid: rows adjacent for multirow calls
    /// (`rowsAdjacent`) and for one-request calls of several token rows
    /// (`windowRowsAdjacent`);
    /// one-row calls never take it (the launches need two rows).
    static func moeRowsAdjacent(multirow: Bool) -> Bool {
        multirow
            ? rowsAdjacent(multirow: true)
            : (windowRowsAdjacentOverride ?? windowRowsAdjacent)
    }

    /// Tests only (nil: the environment's choice).
    @TaskLocal static var routerLaunchOverride: Bool?
    static func routesInOwnLaunch(multirow: Bool, tokenRows: Int) -> Bool {
        multirow && multirowFolds && (routerLaunchOverride ?? multirowRouterLaunch)
            && tokenRows >= routerLaunchRows
    }

    /// Rows the folds serve for this call: `multirowRows` for exact multirow
    /// decode rows, `maxRows` otherwise.
    static func rowLimit(multirow: Bool) -> Int {
        multirow && multirowFolds
            ? multirowRows : max(maxRows, Qwen4ExpMultirow.largerWindowRows ?? 0)
    }

    /// Per-fold diagnostic switches under the main one:
    /// `DARKBLOOM_QWEN4_MOE_FOLD_FRONT=0`, `DARKBLOOM_QWEN4_MOE_FOLD_COMBINE=0`.
    static let frontEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FOLD_FRONT"] != "0"
    static let combineEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FOLD_COMBINE"] != "0"
    /// `DARKBLOOM_QWEN4_MOE_FOLD_TAIL=0`: keep the down projections and the
    /// combine as separate launches.
    static let tailEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FOLD_TAIL"] != "0"

    /// `DARKBLOOM_QWEN4_MOE_FOLD_ROUTED=0`: the routed gate/up and SwiGLU keep
    /// the stock gather launch and the compiled SwiGLU.
    static let routedEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FOLD_ROUTED"] != "0"
    @TaskLocal static var routedOverride: Bool?

    /// Shared front plus the routed experts' gate/up and SwiGLU in one launch
    /// (`tryMoEFront`), or nil.
    static func moeFront(
        _ x: MLXArray, gate: Linear, up: Linear, sharedGate: Linear,
        switchMLP: SwitchGLU, flatIndices: MLXArray, multirow: Bool = false,
        allowFlashNext: Bool = false
    ) -> (
        swiglu: MLXArray, gateLogit: MLXArray, routed: MLXArray,
        down: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int)
    )? {
        guard isEnabled, frontEnabled, routedOverride ?? routedEnabled, x.ndim >= 2,
            flatIndices.ndim == 2
        else { return nil }
        let indices: MLXArray
        if flatIndices.dtype == .uint32 {
            indices = flatIndices
        } else if allowFlashNext, flatIndices.dtype == .int32 {
            indices = flatIndices.asType(.uint32)
        } else {
            return nil
        }
        let rows = x.size / x.dim(-1)
        guard flatIndices.dim(0) == rows,
            !allowFlashNext || flatIndices.dim(1) == 8 || flatIndices.dim(1) == 10,
            let g = qmvPacking(gate, rows: rows), let u = qmvPacking(up, rows: rows),
            let l = qmvPacking(sharedGate, rows: rows),
            let banks = switchMLP.qwen4DecodeBanks(indices),
            let front = Qwen4ExpAffineQMV.tryMoEFront(
                x: x, gate: g, up: u, gateLogit: l, routedGateUp: banks.gateUp,
                indices: indices, topK: indices.dim(1),
                rowsAdjacent: moeRowsAdjacent(multirow: multirow))
        else { return nil }
        if allowFlashNext { recordFlashNextFront() }
        return (front.swiglu, front.gateLogit, front.routed, banks.down)
    }

    /// `DARKBLOOM_QWEN4_MOE_FOLD_ROUTER=0`: keep the router's softmax/top-8 as
    /// its own launch ahead of the front.
    static let routerFoldEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FOLD_ROUTER"] != "0"
    @TaskLocal static var routerFoldOverride: Bool?

    /// Short windows use the front selected for this width at model load.
    /// Other shapes and any declined launch keep the folded front.
    static func routedBlock(
        _ x: MLXArray, routerLogits: MLXArray, gate: Linear, up: Linear, sharedGate: Linear,
        sharedDown: Linear, switchMLP: SwitchGLU, outputShape: [Int], multirow: Bool = false
    ) -> MLXArray? {
        guard isEnabled, frontEnabled, routedOverride ?? routedEnabled,
            routerFoldOverride ?? routerFoldEnabled, tailEnabled, combineEnabled,
            x.ndim >= 2, routerLogits.dtype == .bfloat16, routerLogits.dim(-1) == 256
        else { return nil }
        let rows = x.size / x.dim(-1)
        let limit = rowLimit(multirow: multirow)
        guard (1 ... limit).contains(rows), routerLogits.size == rows * 256,
            let g = qmvPacking(gate, rows: rows), let u = qmvPacking(up, rows: rows),
            let l = qmvPacking(sharedGate, rows: rows),
            let shared = qmvPacking(sharedDown, rows: rows),
            let banks = switchMLP.qwen4DecodeBanks(MLXArray.zeros([rows, 8], dtype: .uint32))
        else { return nil }
        let problem = Qwen4ExpExpertFront(
            gate: g, up: u, gateLogit: l, routed: banks.gateUp, logits: routerLogits,
            adjacent: moeRowsAdjacent(multirow: multirow))
        let method = multirow ? Qwen4ExpExpertFront.Method.folded : problem.method(for: x)
        let route = multirow && Qwen4ExpB3ExpertReuse.enabled ? Qwen4ExpB3ExpertReuse.current : nil
        func runFront(_ input: MLXArray) -> Qwen4ExpExpertFront.Output? {
            if let result = route?.apply(problem, input) {
                return result
            }
            if let result = problem.run(method, input) { return result }
            return method == .folded ? nil : problem.run(.folded, input)
        }
        let frontInput = Qwen4ExpStageRepeat.chained("moe.front", x) { runFront($0)?.routed ?? $0 }
        let window =
            multirow && Qwen4ExpBatchExpertFront.enabled && route == nil
            ? Qwen4ExpBatchExpertFront.current : nil
        let products = window?.products(problem, frontInput)
        guard let front = products?.output ?? runFront(frontInput) else { return nil }
        let tail = Qwen4ExpExpertTail(shared: shared, routed: banks.down, rows: rows)
        func runTail(_ input: MLXArray) -> MLXArray? {
            if !multirow, problem.adjacent, x.dim(-1) == 2048,
                let y = tail.apply(input, front: front)
            {
                return y
            }
            return Qwen4ExpAffineQMV.tryMoETail(
                sharedX: input, shared: shared, routedX: front.routed,
                indices: front.ids, routed: banks.down, scores: front.scores,
                gate: front.gateLogit, rows: rows, topK: 8, maxRows: limit,
                rowsAdjacent: problem.adjacent)
        }
        let tailInput = Qwen4ExpStageRepeat.chained("moe.tail", front.swiglu) { runTail($0) ?? $0 }
        let down = products?.routes.flatMap { tail.batchDown(tailInput, front: front, routes: $0) }
        guard let y = down ?? runTail(tailInput) else { return nil }
        if products != nil { window?.witness?.complete(downUsed: down != nil) }
        return y.reshaped(outputShape)
    }

    /// `tryMoETail` with routed activations from `moeFront`, or nil.
    static func tail(
        swiglu: MLXArray, sharedDown: Linear, routed: MLXArray,
        down: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        flatIndices: MLXArray, weights: MLXArray, gateLogit: MLXArray, outputShape: [Int],
        multirow: Bool = false,
        allowFlashNext: Bool = false
    ) -> MLXArray? {
        guard isEnabled, tailEnabled, combineEnabled, flatIndices.ndim == 2
        else { return nil }
        let indices: MLXArray
        if flatIndices.dtype == .uint32 {
            indices = flatIndices
        } else if allowFlashNext, flatIndices.dtype == .int32 {
            indices = flatIndices.asType(.uint32)
        } else {
            return nil
        }
        let topK = indices.dim(1)
        guard topK == 8 || (allowFlashNext && topK == 10) else { return nil }
        let rows = indices.dim(0)
        let limit = rowLimit(multirow: multirow)
        guard (1 ... limit).contains(rows), let shared = qmvPacking(sharedDown, rows: rows),
            let y = Qwen4ExpAffineQMV.tryMoETail(
                sharedX: swiglu, shared: shared, routedX: routed,
                indices: indices, routed: down, scores: weights, gate: gateLogit,
                rows: rows, topK: topK, maxRows: limit,
                rowsAdjacent: moeRowsAdjacent(multirow: multirow),
                allowFlashNextGeometry: allowFlashNext)
        else { return nil }
        if allowFlashNext, topK == 10 { recordFlashNextTail() }
        return y.reshaped(outputShape)
    }

    /// The shared down projection, the routed down projections, the weighted
    /// sum and the shared combine in one launch (`tryMoETail`) for one or two
    /// token rows; nil otherwise.
    static func tail(
        swiglu: MLXArray, sharedDown: Linear, switchMLP: SwitchGLU, flatX: MLXArray,
        flatIndices: MLXArray, weights: MLXArray, gateLogit: MLXArray, outputShape: [Int],
        allowFlashNext: Bool = false
    ) -> MLXArray? {
        guard isEnabled, tailEnabled, combineEnabled, flatIndices.ndim == 2
        else { return nil }
        let indices: MLXArray
        if flatIndices.dtype == .uint32 {
            indices = flatIndices
        } else if allowFlashNext, flatIndices.dtype == .int32 {
            indices = flatIndices.asType(.uint32)
        } else {
            return nil
        }
        let topK = indices.dim(1)
        guard topK == 8 || (allowFlashNext && topK == 10) else { return nil }
        let rows = indices.dim(0)
        guard (1 ... maxRows).contains(rows), let shared = qmvPacking(sharedDown, rows: rows),
            let routed = switchMLP.qwen4UnsortedActivatedRows(flatX, indices),
            let y = Qwen4ExpAffineQMV.tryMoETail(
                sharedX: swiglu, shared: shared, routedX: routed.activated,
                indices: indices, routed: routed.down, scores: weights, gate: gateLogit,
                rows: rows, topK: topK, allowFlashNextGeometry: allowFlashNext)
        else { return nil }
        if allowFlashNext, topK == 10 { recordFlashNextTail() }
        return y.reshaped(outputShape)
    }

    typealias Packed = (
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
    )

    /// The projection's packing when `Qwen4ExpAffineQMM.apply` would take
    /// the dense QMV for `rows` vectors (exact `QuantizedLinear`, affine, no
    /// bias, below the QMM token floor); nil otherwise.
    static func qmvPacking(_ linear: Linear, rows: Int) -> Packed? {
        guard let quantized = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: quantized)) == ObjectIdentifier(QuantizedLinear.self),
            quantized.bias == nil, quantized.mode == .affine,
            let biases = quantized.biases,
            Qwen4ExpAffineQMM.isEnabled(),
            rows < Qwen4ExpAffineQMM.tokenFloor(bits: quantized.bits)
                || rows == Qwen4ExpMultirow.largerWindowRows
        else { return nil }
        return (quantized.weight, quantized.scales, biases, quantized.bits, quantized.groupSize)
    }

    /// `(silu(x Wg^T) * x Wu^T, x Wsg^T)` in one launch, or nil.
    static func sharedExpertFront(
        _ x: MLXArray, gate: Linear, up: Linear, sharedGate: Linear,
        allowFlashNext: Bool = false
    ) -> (swiglu: MLXArray, gateLogit: MLXArray)? {
        guard isEnabled, frontEnabled, x.ndim >= 2 else { return nil }
        let rows = x.size / x.dim(-1)
        guard let g = qmvPacking(gate, rows: rows), let u = qmvPacking(up, rows: rows),
            let l = qmvPacking(sharedGate, rows: rows),
            let front = Qwen4ExpAffineQMV.trySharedExpertFront(
                x: x, gate: g, up: u, gateLogit: l),
            let logit = front.gateLogit
        else { return nil }
        if allowFlashNext { recordFlashNextFront() }
        return (front.swiglu, logit)
    }

    /// `sharedExpertCombine(weightedExpertSum(routed, scores), gate, shared)`
    /// in one launch for `routed [rows, 8, 2048]`, rows 1 or 2; nil otherwise.
    static func combine(
        routed: MLXArray, scores: MLXArray, sharedGate: MLXArray, shared: MLXArray,
        outputShape: [Int], allowFlashNext: Bool = false
    ) -> MLXArray? {
        guard isEnabled, combineEnabled, routed.ndim == 3,
            routed.dtype == .bfloat16, scores.dtype == .bfloat16,
            sharedGate.dtype == .bfloat16, shared.dtype == .bfloat16
        else { return nil }
        let rows = routed.dim(0)
        if allowFlashNext, routed.dim(1) == 10, routed.dim(2) == 2_560 {
            guard (1 ... maxRows).contains(rows), scores.size == rows * 10,
                sharedGate.size == rows, shared.size == rows * 2_560
            else { return nil }
            let output = flashNextCombineKernel(
                [routed, scores, sharedGate, shared],
                grid: (rows * 2_560, 1, 1),
                threadGroup: (rows == 1 ? 128 : 64, 1, 1),
                outputShapes: [[rows, 2_560]],
                outputDTypes: [.bfloat16])[0]
            recordFlashNextCombine()
            return output.reshaped(outputShape)
        }
        guard routed.dim(1) == 8, routed.dim(2) == 2_048
        else { return nil }
        guard (1 ... maxRows).contains(rows), scores.size == rows * 8, sharedGate.size == rows,
            shared.size == rows * 2_048
        else { return nil }
        let output = combineKernel(
            [routed, scores, sharedGate, shared],
            grid: (rows * 2_048, 1, 1),
            threadGroup: (rows == 1 ? 128 : 64, 1, 1),
            outputShapes: [[rows, 2_048]],
            outputDTypes: [.bfloat16]
        ).first
        return output?.reshaped(outputShape)
    }

    /// Top-10 weighted sum in MLX's `col_reduce_small` lane order for
    /// `reduction_size == 10`, `threadgroup_y == 8`: lane 0 sums slots 0 and 8,
    /// lane 1 sums slots 1 and 9, lane 0 then folds lane 1 and slots 2...7.
    /// The A3B top-8 kernel keeps its sequential slot order (which matches the
    /// same reduction for 8 slots).
    private static let flashNextCombineKernel = MLXFast.metalKernel(
        name: "qwen4_moe_flashnext_combine_shared_bf16_exact",
        inputNames: ["routed", "scores", "gate", "shared"],
        outputNames: ["combined"],
        source: """
            constexpr int TOPK = 10;
            constexpr int HIDDEN = 2560;
            uint output_index = thread_position_in_grid.x;
            uint row = output_index / HIDDEN;
            uint column = output_index - row * HIDDEN;
            bfloat products[TOPK];
            _Pragma("unroll")
            for (int expert = 0; expert < TOPK; ++expert) {
                uint routed_index = (row * TOPK + uint(expert)) * HIDDEN + column;
                uint score_index = row * TOPK + uint(expert);
                products[expert] = bfloat(
                    float(routed[routed_index]) * float(scores[score_index]));
            }
            bfloat t0 = bfloat(0.0f);
            t0 = bfloat(float(products[0]) + float(t0));
            t0 = bfloat(float(products[8]) + float(t0));
            bfloat t1 = bfloat(0.0f);
            t1 = bfloat(float(products[1]) + float(t1));
            t1 = bfloat(float(products[9]) + float(t1));
            bfloat accumulator = bfloat(float(t1) + float(t0));
            _Pragma("unroll")
            for (int expert = 2; expert < 8; ++expert) {
                const bfloat slot = bfloat(float(products[expert]) + 0.0f);
                accumulator = bfloat(float(slot) + float(accumulator));
            }
            const bfloat g = gate[row];
            const bfloat s = Qwen4CombineSigmoid()(g);
            const bfloat weighted = s * shared[output_index];
            combined[output_index] = accumulator + weighted;
            """,
        header: """
            struct Qwen4CombineSigmoid {
              template <typename U>
              U operator()(U x) thread {
                auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                return (x < 0) ? y : 1 - y;
              }
            };
            """,
        ensureRowContiguous: true)

    private static let combineKernel = MLXFast.metalKernel(
        name: "qwen4_a3b_combine_shared_bf16_exact",
        inputNames: ["routed", "scores", "gate", "shared"],
        outputNames: ["combined"],
        source: """
            constexpr int TOPK = 8;
            constexpr int HIDDEN = 2048;
            uint output_index = thread_position_in_grid.x;
            uint row = output_index / HIDDEN;
            uint column = output_index - row * HIDDEN;
            bfloat accumulator = bfloat(0.0f);
            _Pragma("unroll")
            for (int expert = 0; expert < TOPK; ++expert) {
                uint routed_index = (row * TOPK + uint(expert)) * HIDDEN + column;
                uint score_index = row * TOPK + uint(expert);
                bfloat product = bfloat(
                    float(routed[routed_index]) * float(scores[score_index]));
                accumulator = bfloat(float(accumulator) + float(product));
            }
            const bfloat g = gate[row];
            const bfloat s = Qwen4CombineSigmoid()(g);
            const bfloat weighted = s * shared[output_index];
            combined[output_index] = accumulator + weighted;
            """,
        header: """
            struct Qwen4CombineSigmoid {
              template <typename U>
              U operator()(U x) thread {
                auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                return (x < 0) ? y : 1 - y;
              }
            };
            """,
        ensureRowContiguous: true)
}

/// The Qwen4 sparse-attention layer's query, key, value and indexer
/// projections of one decode / verify input in one launch
/// (`Qwen4ExpAffineQMV.tryMulti`: each projection's rows run the dense QMV
/// kernel's own per-row loop). Diagnostic only:
/// `DARKBLOOM_QWEN4_QSA_PROJECTION_FOLD=0` keeps four launches.
enum Qwen4ExpQSAProjectionFold {
    static let enabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_PROJECTION_FOLD"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabled }

    /// `rowsAdjacent`: several requests' rows (exact multirow). Two to eight
    /// rows take the grouped tile (`Qwen4ExpAffineQMV.multiGrouped`); past
    /// it (cohort verify windows of more than eight token rows, or with the
    /// grouped tile off) every row's threadgroup of one weight tile runs back
    /// to back (`Qwen4ExpMoEDecodeFolds.rowsAdjacent`).
    /// `tile`: the table's rows (3 ... 8) on the exact multi-projection tile
    /// (`Qwen4ExpTileQMV`, the `qwen4_moe` QSA banks); false keeps today's
    /// routes.
    static func project(
        _ x: MLXArray, _ linears: [Linear], rowsAdjacent: Bool = false, tile: Bool = false
    ) -> [MLXArray]? {
        guard isEnabled, x.ndim >= 2, x.dtype == .bfloat16 else { return nil }
        let rows = x.size / x.dim(-1)
        var packed: [Qwen4ExpMoEDecodeFolds.Packed] = []
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: rows) else {
                return nil
            }
            packed.append(p)
        }
        if tile, !rowsAdjacent, rows == 2, packed.count == 4,
            let fast = Qwen4ExpVerifyFold8.projectPacked(x, packed, rows: rows)
        {
            return fast
        }
        return Qwen4ExpAffineQMV.tryMulti(
            x: x, projections: packed,
            rowsAdjacent: Qwen4ExpMoEDecodeFolds.rowsAdjacent(multirow: rowsAdjacent),
            tile: tile ? true : nil)
    }

    /// Load-time self-check of the fold's tile kinds for these projections
    /// (`Qwen4ExpTileQMV.preCheckFold`); (0, 0) when they do not fold.
    static func preCheckTiles(_ linears: [Linear]) -> (checked: Int, failed: Int) {
        guard isEnabled else { return (0, 0) }
        var packed: [Qwen4ExpMoEDecodeFolds.Packed] = []
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: 2) else { return (0, 0) }
            packed.append(p)
        }
        if packed.count == 4 {
            _ = Qwen4ExpVerifyFold8.preCheckPacked(packed, widths: [2])
        }
        return Qwen4ExpAffineQMV.preCheckFoldTiles(projections: packed)
    }
}
