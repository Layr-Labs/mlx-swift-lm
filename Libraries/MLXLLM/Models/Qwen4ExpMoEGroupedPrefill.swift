// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Qwen4 Flash-Next (`qwen4_exp`, E512/K10, hidden 2560, expert width 640)
// MoE prompt-window dispatch: one stable counting-sort route launch, then
// grouped expert GEMM tiles that read token rows through the sort order
// instead of materializing the `[T * K, hidden]` replicated rows, and the
// same compiled SwiGLU, weighted unsort and shared-expert combine as the
// shared `Qwen35SparseMoeBlock` path.
//
// The route launch is `GLM5NextMoEPrefillKernel.route` (one threadgroup,
// stable counting sort, inverse permutation and height-32 expert tile list),
// called with the Flash-Next geometry (`E = 512`, `K = 10`, `BM = 32`). The
// tile kernels are the Qwen4 gather-QMM steel tiles (`qwen4_qmm_t_i32`
// arithmetic, 4-bit g64 affine BF16, dense output rounded once) with the
// activation block read from `x[order[row] / 10]` for gate/up and the
// contiguous sorted activation rows for down. Both projections share the
// route's one tile list, so one descriptor build serves the whole MoE layer.
//
// Default off: `DARKBLOOM_QWEN4_MOE_PREFILL_GROUPED=1` (trimmed, lowercased,
// exact `1`). Every other value, including unset, returns nil immediately
// after the switch check (a TaskLocal override or one-time environment
// snapshot); no route, header, kernel build or self-check runs and the parent
// MLX graph is unchanged. With `1`, the dispatch still requires the
// Flash-Next E512/K10 geometry, fused gate/up and down banks,
// `Qwen4ExpGatherQMM` enabled (its tile route is the arithmetic this path
// reproduces), `Qwen4WeightedExpertUnsort`, `Qwen4ExpFusions`, the exact
// shared gate and a default GPU stream; anything else returns nil and the
// parent block runs unchanged. Bit-exact parity with the parent GPU path is
// UNRUN; keep the switch off until the device qualification proves it. This
// numeric opt-in is not wired into cache/checkpoint identity, so do not restore
// state produced under one switch value with the other.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpMoEGroupedPrefill {
    static let flag = "DARKBLOOM_QWEN4_MOE_PREFILL_GROUPED"
    static let experts = 512
    static let topK = 10
    static let hidden = 2560
    static let intermediate = 640
    static let blockM = 32
    /// The Qwen4 gather-QMM tiles start at 2048 sorted assignments
    /// (`Qwen4ExpGatherQMM.minAssignments`); 205 Flash-Next tokens route
    /// 2050 assignments.
    static let minAssignments = 2048

    /// Exact `1` opt-in: unset, `0`, `true`, `on` and everything else is off.
    static func requested(_ raw: String?) -> Bool {
        raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "1"
    }

    static let enabledByEnvironment = requested(Qwen4ExpEnvironment.snapshot[flag])
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// The Qwen4 gather-QMM kill switch: when it is off the parent path uses
    /// the stock sorted gather, whose arithmetic these tiles do not reproduce.
    static func gatherQMMEnabled(environment: [String: String]) -> Bool {
        let raw = environment["DARKBLOOM_QWEN4_GATHER_QMM"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0
    nonisolated(unsafe) private static var routeGroups = 0
    nonisolated(unsafe) private static var tileLaunches = 0

    static func snapshot() -> (calls: Int, routeGroups: Int, tileLaunches: Int) {
        lock.withLock { (calls, routeGroups, tileLaunches) }
    }

    static func resetForTesting() {
        lock.withLock {
            calls = 0
            routeGroups = 0
            tileLaunches = 0
        }
    }

    // MARK: Grammar and guards

    struct Plan: Equatable, Sendable, CustomStringConvertible {
        let tokens: Int
        let assignments: Int
        let maximumTiles: Int

        var description: String {
            "T=\(tokens) M=\(assignments) maxTiles=\(maximumTiles)"
        }
    }

    /// Pure geometry guard: a single-request Flash-Next prompt window whose
    /// sorted assignments reach the Qwen4 gather-QMM tile floor.
    static func plan(
        batch: Int, tokens: Int, hidden: Int, dtype: DType, experts: Int, topK: Int,
        normTopkProb: Bool, hasFusedGateUp: Bool
    ) -> Plan? {
        guard batch == 1, tokens > 0, hidden == Self.hidden, dtype == .bfloat16,
            experts == Self.experts, topK == Self.topK, normTopkProb, hasFusedGateUp
        else { return nil }
        let (assignments, overflow) = tokens.multipliedReportingOverflow(by: topK)
        guard !overflow, assignments >= Self.minAssignments,
            assignments <= Int(Int32.max) / 2
        else { return nil }
        let maximumTiles = (assignments + Self.blockM - 1) / Self.blockM + experts - 1
        guard maximumTiles > 0, maximumTiles <= Int(Int32.max) / 8 else { return nil }
        return Plan(tokens: tokens, assignments: assignments, maximumTiles: maximumTiles)
    }

    typealias Bank = (
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
    )

    struct Banks {
        let gateUp: Bank
        let down: Bank
    }

    /// The routed experts' 4-bit g64 affine Flash-Next banks (fused gate/up
    /// 512 x 1280 x 2560 and down 512 x 2560 x 640), or nil.
    static func expertBanks(_ switchMLP: SwitchGLU) -> Banks? {
        guard switchMLP.hasFusedGateUp else { return nil }
        var gateUp: Bank?
        var down: Bank?
        for (path, module) in switchMLP.leafModules().flattened() {
            guard let q = module as? QuantizedSwitchLinear,
                ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedSwitchLinear.self),
                q.mode == .affine, let biases = q.biases, q.bits == 4, q.groupSize == 64,
                q.weight.dtype == .uint32, q.weight.ndim == 3,
                q.scales.dtype == .bfloat16, biases.dtype == .bfloat16
            else { continue }
            let names = Set(q.parameters().flattened().map(\.0))
            guard names == ["weight", "scales", "biases"] else { continue }
            if path == "gate_up_proj" {
                guard q.weight.dim(0) == experts, q.weight.dim(1) == 2 * intermediate,
                    q.weight.dim(2) == hidden * 4 / 32,
                    q.scales.shape == [experts, 2 * intermediate, hidden / 64],
                    biases.shape == q.scales.shape
                else { continue }
                gateUp = (q.weight, q.scales, biases, q.bits, q.groupSize)
            }
            if path == "down_proj" {
                guard q.weight.dim(0) == experts, q.weight.dim(1) == hidden,
                    q.weight.dim(2) == intermediate * 4 / 32,
                    q.scales.shape == [experts, hidden, intermediate / 64],
                    biases.shape == q.scales.shape
                else { continue }
                down = (q.weight, q.scales, biases, q.bits, q.groupSize)
            }
        }
        guard let gateUp, let down else { return nil }
        return Banks(gateUp: gateUp, down: down)
    }

    // MARK: Route grouping

    struct Prepared {
        let order: MLXArray
        let inverse: MLXArray
        let tiles: GLM5NextMoEPrefillKernel.Tiles
    }

    /// One stable counting-sort launch: `order` (route index per sorted
    /// position), `inverse` (sorted position per route index) and the height-32
    /// expert tile list, for Flash-Next assignments `[T, 10]` uint32.
    static func prepare(indices: MLXArray, experts: Int, topK: Int) -> Prepared? {
        guard topK == Self.topK, indices.ndim == 2, indices.dim(1) == topK,
            indices.dtype == .uint32, indices.size >= 8,
            indices.size >= minAssignments, experts == Self.experts
        else { return nil }
        let sorted = GLM5NextMoEPrefillKernel.route(
            indices, experts: experts, sharedRows: 0, gateUpRows: blockM, downRows: blockM)
        lock.withLock { routeGroups += 1 }
        return Prepared(order: sorted.order, inverse: sorted.inverse, tiles: sorted.gateUp)
    }

    // MARK: Grouped expert tiles

    /// The 128-thread steel tile shared with `Qwen4ExpGatherQMM` arithmetic:
    /// gate/up reads token rows through `order[row] / 10` (`rowMap`), down
    /// reads the contiguous sorted activation rows. `descriptors` are the
    /// route kernel's `uint4(first, expert, count, 0)` tiles.
    private static let groupedHeader: String = {
        let gemm = Qwen4ExpMetalHeaders.gemm
        let quantizedUtils = Qwen4ExpMetalHeaders.quantizedUtils
        var quantized = Qwen4ExpMetalHeaders.quantized
        if let kernel = quantized.range(
            of: "\ntemplate <typename T, int group_size, int bits, int D, bool batched>\n[[kernel]]"
        )
            ?? quantized.range(of: "\n[[kernel]]")
        {
            quantized = String(quantized[..<kernel.lowerBound])
        }
        return gemm + "\n" + quantizedUtils + "\n" + quantized
            + qwen4MoEGroupedTileValueWrapper
    }()

    static func tileSource(rowMap: Bool) -> String {
        """
        constexpr int BM_MAX = 32;
        constexpr int BK = 32;
        constexpr int BN = 32;
        constexpr int group_size = 64;
        constexpr int bits = 4;
        constexpr bool ROW_MAP = \(rowMap ? "true" : "false");
        constexpr int TOPK = 10;
        using T = bfloat16_t;
        constexpr int pack_factor = get_pack_factor<bits, 8>();
        constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
        constexpr int BK_padded = BK + 16 / sizeof(T);
        alignas(16) threadgroup T Xs[BM_MAX * BK_padded];
        alignas(16) threadgroup T Ws[BN * BK_padded];

        const uint descriptor_count = count[0];
        const uint slot = threadgroup_position_in_grid.y;
        if (slot >= descriptor_count) {
          return;
        }

        const int K_i = (int)K;
        const int N_i = (int)N;
        const uint4 desc = *((const device uint4*)descriptors + slot);
        const uint row = desc.x;
        const uint expert = desc.y;
        const int row_count = int(desc.z);
        const int K_w = K_i * bytes_per_pack / pack_factor;
        const int K_g = K_i / group_size;
        const size_t expert_w_stride = size_t(N_i) * size_t(K_w);
        const size_t expert_sb_stride = size_t(N_i) * size_t(K_g);

        const device uint32_t* w_e =
            reinterpret_cast<const device uint32_t*>(
                reinterpret_cast<const device uint8_t*>(w) + size_t(expert) * expert_w_stride);
        const device T* scales_e = scales + size_t(expert) * expert_sb_stride;
        const device T* biases_e = biases + size_t(expert) * expert_sb_stride;
        const device T* x_e = ROW_MAP ? x : (x + size_t(row) * size_t(K_i));
        device T* y_e = y + size_t(row) * size_t(N_i);
        const uint3 local_tid = uint3(threadgroup_position_in_grid.x, 0, 0);

        if (row_count <= 16) {
          qwen4_moe_grouped_tile_qmm<T, group_size, bits, 16, BK, BN, ROW_MAP, TOPK>(
              w_e, scales_e, biases_e, x_e, order, row, y_e, Xs, Ws, K_i, N_i, row_count,
              local_tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        } else {
          qwen4_moe_grouped_tile_qmm<T, group_size, bits, 32, BK, BN, ROW_MAP, TOPK>(
              w_e, scales_e, biases_e, x_e, order, row, y_e, Xs, Ws, K_i, N_i, row_count,
              local_tid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        }
        \(KernelScratch.clear("Xs Ws"))
        """
    }

    static var tileValueSource: String { qwen4MoEGroupedTileValueWrapper }

    private static let rowMapTileKernel = MLXFast.metalKernel(
        name: "qwen4_moe_grouped_tiles_rowmap",
        inputNames: ["x", "w", "scales", "biases", "descriptors", "count", "order", "K", "N"],
        outputNames: ["y"],
        source: tileSource(rowMap: true),
        header: groupedHeader,
        ensureRowContiguous: true)

    private static let contiguousTileKernel = MLXFast.metalKernel(
        name: "qwen4_moe_grouped_tiles_contiguous",
        inputNames: ["x", "w", "scales", "biases", "descriptors", "count", "order", "K", "N"],
        outputNames: ["y"],
        source: tileSource(rowMap: false),
        header: groupedHeader,
        ensureRowContiguous: true)

    /// One grouped tile projection over `assignments` sorted rows. `x` is
    /// `[tokens, inputDim]` when `rowMap` is true (token rows read through
    /// `order`) and `[assignments, inputDim]` otherwise.
    static func tileMatmul(
        x: MLXArray, order: MLXArray, assignments: Int, tiles: GLM5NextMoEPrefillKernel.Tiles,
        weight: MLXArray, scales: MLXArray, biases: MLXArray, inputDim: Int, outputDim: Int,
        rowMap: Bool
    ) -> MLXArray? {
        guard x.dtype == .bfloat16, x.ndim == 2, weight.dtype == .uint32,
            scales.dtype == .bfloat16, biases.dtype == .bfloat16, weight.ndim == 3,
            scales.ndim == 3, biases.ndim == 3, assignments > 0,
            assignments == order.size,
            rowMap ? x.dim(0) > 0 : x.dim(0) == assignments,
            inputDim > 0, outputDim > 0, inputDim % 64 == 0, inputDim % 32 == 0,
            outputDim % 32 == 0, x.dim(-1) == inputDim,
            order.ndim == 1, order.dtype == .uint32,
            weight.dim(0) == experts, weight.dim(1) == outputDim,
            weight.dim(2) == inputDim * 4 / 32,
            scales.shape == [experts, outputDim, inputDim / 64],
            biases.shape == scales.shape,
            tiles.list.dtype == .uint32, tiles.count.dtype == .uint32,
            tiles.list.size >= tiles.maximum * 4, tiles.count.size >= 1
        else { return nil }
        let nTiles = outputDim / 32
        let kernel = rowMap ? rowMapTileKernel : contiguousTileKernel
        let outputs = kernel(
            [
                x, weight, scales, biases, tiles.list, tiles.count, order,
                MLXArray(Int32(inputDim)), MLXArray(Int32(outputDim)),
            ],
            grid: (nTiles * 32, tiles.maximum * 2, 2),
            threadGroup: (32, 2, 2),
            outputShapes: [[assignments, outputDim]],
            outputDTypes: [.bfloat16])
        guard let y = outputs.first else { return nil }
        lock.withLock { tileLaunches += 1 }
        return y
    }

    /// Routed experts `[T, hidden]` for a window: route group, row-mapped
    /// gate/up tiles, compiled SwiGLU, contiguous down tiles and weighted
    /// unsort. Internal so the kernel tests exercise the same pipeline at a
    /// small synthetic width.
    static func routed(
        x: MLXArray, routeIDs: MLXArray, weights: MLXArray, banks: Banks,
        experts: Int, topK: Int, hidden: Int, intermediate: Int
    ) -> MLXArray? {
        guard x.ndim == 2, x.dtype == .bfloat16, x.dim(1) == hidden,
            routeIDs.ndim == 2, routeIDs.dim(1) == topK, routeIDs.dtype == .uint32,
            weights.shape == routeIDs.shape, weights.dtype == .bfloat16,
            hidden % 64 == 0, hidden % 32 == 0, intermediate % 64 == 0,
            intermediate % 32 == 0
        else { return nil }
        guard let prepared = prepare(indices: routeIDs, experts: experts, topK: topK)
        else { return nil }
        let assignments = routeIDs.size
        guard assignments == prepared.order.size,
            let gateUp = tileMatmul(
                x: x, order: prepared.order, assignments: assignments, tiles: prepared.tiles,
                weight: banks.gateUp.weight, scales: banks.gateUp.scales,
                biases: banks.gateUp.biases, inputDim: hidden, outputDim: 2 * intermediate,
                rowMap: true)
        else { return nil }
        let activated = compiledSiluProduct(
            gateUp[.ellipsis, ..<intermediate], gateUp[.ellipsis, intermediate...])
        guard
            let down = tileMatmul(
                x: activated, order: prepared.order, assignments: assignments,
                tiles: prepared.tiles,
                weight: banks.down.weight, scales: banks.down.scales, biases: banks.down.biases,
                inputDim: intermediate, outputDim: hidden, rowMap: false)
        else { return nil }
        return weightedExpertUnsort(
            sortedOutputs: down, inverseOrder: prepared.inverse, weights: weights)
    }

    // MARK: Dispatch

    /// The Flash-Next MoE output for a prompt window, or nil (the caller keeps
    /// the shared block). With the switch off this returns after the enabled
    /// check: no header, kernel build, precheck or self-check runs.
    static func apply(_ block: Qwen35SparseMoeBlock, _ x: MLXArray) -> MLXArray? {
        guard isEnabled else { return nil }
        let env = Qwen4ExpEnvironment.snapshot
        guard x.ndim == 3, x.dim(0) == 1, x.dtype == .bfloat16,
            let plan = plan(
                batch: x.dim(0), tokens: x.dim(1), hidden: x.dim(2), dtype: x.dtype,
                experts: block.numExperts, topK: block.topK, normTopkProb: block.normTopkProb,
                hasFusedGateUp: block.switchMLP.hasFusedGateUp),
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpFusions.isEnabled,
            Qwen4WeightedExpertUnsort.isEnabled(),
            Qwen4ExpExactSharedGate.enabled(environment: env),
            SwitchGLUSortScope.minimumAssignments == nil,
            !Qwen35BatchDecodeProjection.applies(x),
            ObjectIdentifier(type(of: block.switchMLP)) == ObjectIdentifier(SwitchGLU.self),
            gatherQMMEnabled(environment: env),
            let banks = expertBanks(block.switchMLP)
        else { return nil }
        typealias P = Qwen4ExpDecodeProfile
        let tokenShape = x.shape
        let route = P.substage(
            "moe.router",
            {
                let probabilities = MLX.softmax(block.gate(x), axis: -1, precise: true)
                return qwen35A3BStockRoute(probabilities, topK: 10, normalize: true)
            }, arrays: { [$0.expertIDs, $0.routeScores] })
        let flatX = x.reshaped([-1, x.dim(-1)])
        let routeIDs = route.expertIDs.reshaped([-1, 10]).asType(.uint32)
        let weights = route.routeScores.reshaped([-1, 10]).asType(x.dtype)
        guard
            let prepared = P.substage(
                "moe.route_group",
                { () -> Prepared? in prepare(indices: routeIDs, experts: experts, topK: topK) },
                arrays: { prepared in prepared.map { [$0.order, $0.inverse] } ?? [] })
        else { return nil }
        let assignments = plan.assignments
        guard
            let gateUp = P.substage(
                "moe.gateup",
                {
                    tileMatmul(
                        x: flatX, order: prepared.order, assignments: assignments,
                        tiles: prepared.tiles, weight: banks.gateUp.weight,
                        scales: banks.gateUp.scales, biases: banks.gateUp.biases,
                        inputDim: hidden, outputDim: 2 * intermediate, rowMap: true)
                }, arrays: { result in result.map { [$0] } ?? [] })
        else { return nil }
        let activated = P.substage(
            "moe.swiglu",
            {
                compiledSiluProduct(
                    gateUp[.ellipsis, ..<intermediate], gateUp[.ellipsis, intermediate...])
            }, arrays: { [$0] })
        guard
            let down = P.substage(
                "moe.down",
                {
                    tileMatmul(
                        x: activated, order: prepared.order, assignments: assignments,
                        tiles: prepared.tiles, weight: banks.down.weight,
                        scales: banks.down.scales, biases: banks.down.biases,
                        inputDim: intermediate, outputDim: hidden, rowMap: false)
                }, arrays: { result in result.map { [$0] } ?? [] })
        else { return nil }
        let combined = P.substage(
            "moe.combine",
            {
                weightedExpertUnsort(
                    sortedOutputs: down, inverseOrder: prepared.inverse, weights: weights
                ).reshaped(tokenShape)
            })
        let sharedY = P.substage("moe.shared") { block.sharedExpert.qwen4AffinePrefill(x) }
        let sharedGate = P.substage("moe.sgate") {
            Qwen4ExpAffineQMM.apply(block.sharedExpertGate, x)
        }
        let y = P.substage("moe.mix") {
            Qwen4ExpFusions.sharedExpertCombine(combined, sharedGate, sharedY)
        }
        lock.withLock { calls += 1 }
        return y
    }
}

/// The `qwen4_qmm_t_i32` steel tile with the activation block read directly
/// from token rows (`ROW_MAP`, through `order[row] / TOPK`) or contiguous
/// sorted rows, and the same `BlockMMA` accumulation and single BF16 store as
/// `Qwen4ExpGatherQMM`'s tile kernel. Xs is filled in `BlockLoader`'s
/// `(BM, BK, BK_padded)` thread layout (BM*BK / 128 reads per thread).
private let qwen4MoEGroupedTileValueWrapper = """

    template <
        typename T,
        const int group_size,
        const int bits,
        const int BM,
        const int BK,
        const int BN,
        const bool ROW_MAP,
        const int TOPK>
    METAL_FUNC void qwen4_moe_grouped_tile_qmm(
        const device uint32_t* w,
        const device T* scales,
        const device T* biases,
        const device T* x,
        const device uint32_t* order,
        const uint sorted_row_base,
        device T* y,
        threadgroup T* Xs,
        threadgroup T* Ws,
        const int K,
        const int N,
        const int M,
        uint3 tid,
        uint simd_gid,
        uint simd_lid) {
      constexpr int WM = 2;
      constexpr int WN = 2;
      constexpr int pack_factor = get_pack_factor<bits, 8>();
      constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
      constexpr int BK_padded = (BK + 16 / sizeof(T));

      using mma_t = mlx::steel::
          BlockMMA<T, T, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
      using loader_w_t = QuantizedBlockLoader<
          T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE, group_size, bits>;

      constexpr int n_reads = (BM * BK) / (WM * WN * SIMD_SIZE);
      constexpr int TCOLS = BK / n_reads;
      const short thread_idx = short(simd_gid * 32 + simd_lid);
      const short bi = thread_idx / TCOLS;
      const short bj = short(n_reads * (thread_idx % TCOLS));

      const int K_w = K * bytes_per_pack / pack_factor;
      const int K_g = K / group_size;
      const int y_row = tid.y * BM;
      const int y_col = tid.x * BN;

      auto wl = (const device uint8_t*)w;
      wl += y_col * K_w;
      scales += y_col * K_g;
      biases += y_col * K_g;
      y += y_row * static_cast<int64_t>(N) + y_col;

      const short num_els = min(BM, M - y_row);
      const short num_outs = min(BN, N - y_col);
      loader_w_t loader_w(wl, scales, biases, K, Ws, simd_gid, simd_lid);
      mma_t mma_op(simd_gid, simd_lid);

      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bi < num_els) {
          size_t src_row;
          if constexpr (ROW_MAP) {
            src_row = size_t(order[sorted_row_base + uint(bi)] / uint32_t(TOPK));
          } else {
            src_row = size_t(bi);
          }
          const device T* xp = x + src_row * static_cast<size_t>(K) + size_t(k + bj);
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < n_reads; j++) {
            Xs[bi * BK_padded + bj + j] = xp[j];
          }
        } else {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < n_reads; j++) {
            Xs[bi * BK_padded + bj + j] = T(0);
          }
        }
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_w.next();
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (num_els < BM || num_outs < BN) {
        mma_op.store_result_safe(y, N, short2(num_outs, num_els));
      } else {
        mma_op.store_result(y, N);
      }
    }

    """
