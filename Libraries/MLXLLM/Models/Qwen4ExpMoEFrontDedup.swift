// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The two-pass expert front from dec6306d, with parallel first-occurrence
// compaction and fixed accumulator indices. The only caller is the checked
// front selector for A3B. It compares all five outputs with the folded front.
// DARKBLOOM_QWEN4_MOE_FRONT_DEDUP=0 excludes this candidate at preparation.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

enum Qwen4ExpMoEFrontDedup {
    static let environmentKey = "DARKBLOOM_QWEN4_MOE_FRONT_DEDUP"

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static let maxRows = 4
    static let topK = 8
    static let numExperts = 256

    private static let routerDedupKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
        name: "qwen4_router_topk_dedup",
        inputNames: ["logits"],
        outputNames: ["ids_out", "scores_out", "u_expert", "u_packed", "u_count"],
        source: routerDedupSource,
        header: "using namespace metal;\n",
        ensureRowContiguous: true)

    private static let frontDedupKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
        name: "qwen4_moe_front_dedup",
        inputNames: [
            "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
            "w_r", "s_r", "b_r", "u_expert", "u_packed", "u_count",
        ],
        outputNames: ["y", "yl", "yr"],
        source: frontDedupSource,
        header: frontDedupHeader,
        ensureRowContiguous: true)

    private static let routerLaunchLock = NSLock()
    nonisolated(unsafe) private static var routerLaunchCache: [Int: MLXFast.MLXFastKernel.Launch] =
        [:]

    private struct FrontLaunchKey: Hashable {
        let rows: Int
        let leading: [Int]
        let sharedBits: Int
        let sharedGroup: Int
        let pptShared: Int
        let logitBits: Int
        let logitGroup: Int
        let pptLogit: Int
        let routedBits: Int
        let routedGroup: Int
        let inputDim: Int
        let sharedN: Int
        let logitN: Int
        let intermediate: Int
    }

    private static let frontLaunchLock = NSLock()
    nonisolated(unsafe) private static var frontLaunchCache:
        [FrontLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func preparedRouterLaunch(rows: Int) -> MLXFast.MLXFastKernel.Launch? {
        if let cached = routerLaunchLock.withLock({ routerLaunchCache[rows] }) {
            return cached
        }
        guard let routerKernel = routerDedupKernel else { return nil }
        let maxUnique = rows * topK
        let built = routerKernel.prepare(
            template: [("T", MLX.DType.bfloat16), ("W", rows)],
            grid: (32, rows, 1),
            threadGroup: (32, rows, 1),
            outputShapes: [
                [rows, topK],
                [rows, topK],
                [maxUnique],
                [maxUnique],
                [1],
            ],
            outputDTypes: [.uint32, .bfloat16, .uint32, .uint32, .uint32]
        )
        routerLaunchLock.withLock {
            if routerLaunchCache.count < 16 {
                routerLaunchCache[rows] = built
            }
        }
        return built
    }

    private static func preparedFrontLaunch(key: FrontLaunchKey) -> MLXFast.MLXFastKernel.Launch? {
        if let cached = frontLaunchLock.withLock({ frontLaunchCache[key] }) {
            return cached
        }
        guard let frontKernel = frontDedupKernel else { return nil }
        let sharedTiles = (key.sharedN + 3) / 4
        let routedTiles = key.intermediate / 4
        let maxUnique = key.rows * topK
        let totalTiles = sharedTiles + 1 + maxUnique * routedTiles
        let built = frontKernel.prepare(
            template: [
                ("T", MLX.DType.bfloat16),
                ("W", key.rows),
                ("BITS", key.sharedBits),
                ("GS", key.sharedGroup),
                ("PACKS_PER_THREAD", key.pptShared),
                ("BITS2", key.logitBits),
                ("GS2", key.logitGroup),
                ("PACKS_PER_THREAD2", key.pptLogit),
                ("BITS_R", key.routedBits),
                ("GS_R", key.routedGroup),
                ("K_SIZE", key.inputDim),
                ("N_SIZE", key.sharedN),
                ("N2_SIZE", key.logitN),
                ("N_TILES", sharedTiles),
                ("I_SIZE", key.intermediate),
                ("R_TILES", routedTiles),
                ("TOPK", topK),
            ],
            grid: (32, 2, totalTiles),
            threadGroup: (32, 2, 1),
            outputShapes: [
                key.leading + [key.sharedN],
                key.leading + [key.logitN],
                [key.rows * topK, key.intermediate],
            ],
            outputDTypes: [.bfloat16, .bfloat16, .bfloat16]
        )
        frontLaunchLock.withLock {
            if frontLaunchCache.count < 64 {
                frontLaunchCache[key] = built
            }
        }
        return built
    }

    static func project(
        x: MLXArray,
        gate: Qwen4ExpMoEDecodeFolds.Packed,
        up: Qwen4ExpMoEDecodeFolds.Packed,
        gateLogit: Qwen4ExpMoEDecodeFolds.Packed,
        routedGateUp: Qwen4ExpMoEDecodeFolds.Packed,
        routerLogits: MLXArray
    ) -> (
        swiglu: MLXArray, gateLogit: MLXArray, routed: MLXArray,
        ids: MLXArray, scores: MLXArray
    )? {
        let compute = MLX.DType.bfloat16
        guard x.dtype == compute, x.ndim >= 2,
            routerLogits.dtype == compute,
            gate.weight.shape == up.weight.shape, gate.bits == up.bits,
            gate.groupSize == up.groupSize,
            [
                gate.scales, gate.biases, up.scales, up.biases, gateLogit.scales,
                gateLogit.biases, routedGateUp.scales, routedGateUp.biases,
            ].allSatisfy({ $0.dtype == compute }),
            [gate.weight, up.weight, gateLogit.weight, routedGateUp.weight]
                .allSatisfy({ $0.dtype == .uint32 }),
            gate.weight.ndim == 2, gateLogit.weight.ndim == 2, routedGateUp.weight.ndim == 3
        else { return nil }

        let inputDim = x.dim(-1)
        let rows = x.size / inputDim
        let sharedN = gate.weight.dim(0)
        let logitN = gateLogit.weight.dim(0)
        let experts = routedGateUp.weight.dim(0)
        let routedRows = routedGateUp.weight.dim(1)
        let intermediate = routedRows / 2
        let rBits = routedGateUp.bits
        let rGroup = routedGateUp.groupSize
        guard (2 ... maxRows).contains(rows), routerLogits.size == rows * numExperts,
            experts == numExperts,
            rBits == 4, [32, 64, 128].contains(rGroup),
            routedRows % 2 == 0, intermediate % 4 == 0, inputDim % 512 == 0,
            sharedN % 4 == 0, logitN >= 1, logitN <= 8,
            [4, 5, 6, 8].contains(gate.bits), [4, 5, 6, 8].contains(gateLogit.bits),
            routedGateUp.weight.dim(2) == inputDim * rBits / 32,
            routedGateUp.scales.shape == [experts, routedRows, inputDim / rGroup],
            routedGateUp.biases.shape == routedGateUp.scales.shape,
            gate.weight.dim(1) == inputDim * gate.bits / 32,
            gate.scales.shape == [sharedN, inputDim / gate.groupSize],
            gate.biases.shape == gate.scales.shape,
            up.scales.shape == gate.scales.shape, up.biases.shape == gate.scales.shape,
            gateLogit.weight.dim(1) == inputDim * gateLogit.bits / 32,
            gateLogit.scales.shape == [logitN, inputDim / gateLogit.groupSize],
            gateLogit.biases.shape == gateLogit.scales.shape
        else { return nil }

        let pptShared = Qwen4ExpAffineQMV.packsPerThread(
            inputDim: inputDim, outputDim: sharedN, bits: gate.bits)
        let pptLogit = Qwen4ExpAffineQMV.packsPerThread(
            inputDim: inputDim, outputDim: logitN, bits: gateLogit.bits)
        guard (1 ... 2).contains(pptShared), (1 ... 2).contains(pptLogit) else { return nil }

        let leading = Array(x.shape.dropLast())
        let frontKey = FrontLaunchKey(
            rows: rows, leading: leading,
            sharedBits: gate.bits, sharedGroup: gate.groupSize, pptShared: pptShared,
            logitBits: gateLogit.bits, logitGroup: gateLogit.groupSize, pptLogit: pptLogit,
            routedBits: rBits, routedGroup: rGroup,
            inputDim: inputDim, sharedN: sharedN, logitN: logitN, intermediate: intermediate)
        guard let routerLaunch = preparedRouterLaunch(rows: rows),
            let frontLaunch = preparedFrontLaunch(key: frontKey)
        else { return nil }

        let flatLogits = routerLogits.reshaped(rows, numExperts)
        let routedOutputs = routerLaunch([flatLogits])
        guard routedOutputs.count == 5 else { return nil }
        let idsOut = routedOutputs[0]
        let scoresOut = routedOutputs[1]
        let uExpert = routedOutputs[2]
        let uPacked = routedOutputs[3]
        let uCount = routedOutputs[4]

        let frontOutputs = frontLaunch([
            x.reshaped(rows, inputDim),
            gate.weight, gate.scales, gate.biases,
            up.weight, up.scales, up.biases,
            gateLogit.weight, gateLogit.scales, gateLogit.biases,
            routedGateUp.weight, routedGateUp.scales, routedGateUp.biases,
            uExpert, uPacked, uCount,
        ])
        guard frontOutputs.count == 3 else { return nil }
        return (frontOutputs[0], frontOutputs[1], frontOutputs[2], idsOut, scoresOut)
    }

    // MARK: - Metal Kernels

    /// Single-threadgroup (`W` SIMD groups) exact router softmax + top-8 +
    /// cross-token unique expert deduplication.
    static let routerDedupSource = """
        uint b_idx = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        alignas(16) threadgroup uint tg_ids[W * 8];

        if (int(b_idx) < W) {
            float v0[4];
            float v1[4];
            const device T* in = logits + size_t(b_idx) * 256;
            for (int i = 0; i < 4; ++i) {
                v0[i] = float(in[int(lane) * 4 + i]);
                v1[i] = float(in[(32 + int(lane)) * 4 + i]);
            }
            float m0 = -metal::numeric_limits<float>::max();
            float m1 = -metal::numeric_limits<float>::max();
            for (int i = 0; i < 4; ++i) {
                m0 = (m0 < v0[i]) ? v0[i] : m0;
                m1 = (m1 < v1[i]) ? v1[i] : m1;
            }
            m0 = simd_max(m0);
            m1 = simd_max(m1);
            const float maxval = simd_max(
                lane == 0 ? m0 : (lane == 1 ? m1 : -metal::numeric_limits<float>::infinity()));
            float n0 = 0.0f;
            float n1 = 0.0f;
            for (int i = 0; i < 4; ++i) {
                float e0 = metal::fast::exp(v0[i] - maxval);
                v0[i] = e0;
                n0 += e0;
                float e1 = metal::fast::exp(v1[i] - maxval);
                v1[i] = e1;
                n1 += e1;
            }
            n0 = simd_sum(n0);
            n1 = simd_sum(n1);
            const float normalizer = 1.0f / simd_sum(lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));

            uint keys[8];
            for (int i = 0; i < 4; ++i) {
                const float p0 = float(bfloat(v0[i] * normalizer));
                const float p1 = float(bfloat(v1[i] * normalizer));
                keys[i] = (as_type<uint>(p0) | uint(int(lane) * 4 + i)) + 1u;
                keys[4 + i] = (as_type<uint>(p1) | uint((32 + int(lane)) * 4 + i)) + 1u;
            }
            float merged_probabilities[8];
            int merged_indices[8];
            for (int rank = 0; rank < 8; ++rank) {
                uint best = 0u;
                for (int j = 0; j < 8; ++j) {
                    best = keys[j] > best ? keys[j] : best;
                }
                const uint winner = simd_max(best);
                const uint w = winner - 1u;
                merged_probabilities[rank] = as_type<float>(w & 0xFFFF0000u);
                merged_indices[rank] = int(w & 0xFFFFu);
                for (int j = 0; j < 8; ++j) {
                    if (keys[j] == winner) { keys[j] = 0u; }
                }
            }
            bfloat rounded_denominator = bfloat(0.0f);
            for (int output = 0; output < 8; ++output) {
                rounded_denominator = bfloat(
                    float(rounded_denominator) + merged_probabilities[8 - 1 - output]);
            }
            if (lane < 8) {
                int output = int(lane);
                int source = 8 - 1 - output;
                uint eid = uint(merged_indices[source]);
                bfloat sc = bfloat(merged_probabilities[source] / float(rounded_denominator));
                ids_out[int(b_idx) * 8 + output] = eid;
                scores_out[int(b_idx) * 8 + output] = sc;
                tg_ids[int(b_idx) * 8 + output] = eid;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // A window has at most 32 (token, slot) pairs. Each lane gathers
        // all occurrences of its expert. Only its first lane writes, with
        // the prefix sum preserving the serial first-occurrence order.
        if (b_idx == 0) {
            constexpr uint total = W * 8;
            static_assert(total <= 32, "one lane per assignment");
            const uint e = lane < total ? tg_ids[lane] : 256u;
            uint packed = 0u;
            bool first = lane < total;
            _Pragma("clang loop unroll(full)")
            for (ushort j = 0; j < total; ++j) {
                const uint token = uint(j) / 8u;
                const uint slot = uint(j) % 8u;
                const uint member = (1u << token) | (slot << (4u + token * 4u));
                const bool match = simd_shuffle(e, j) == e;
                first = first && !(match && uint(j) < lane);
                packed |= match ? member : 0u;
            }
            const uint index = simd_prefix_exclusive_sum(uint(first));
            if (first) {
                u_expert[index] = e;
                u_packed[index] = packed;
            }
            if (lane == 31u) {
                u_count[0] = index + uint(first);
            }
        }
        \(KernelScratch.clear("tg_ids"))
        """

    static let frontDedupHeader = """
        using namespace metal;

        template <int bits>
        inline constexpr short dedup_pack_factor() {
            return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
        }

        template <int bits>
        inline constexpr short dedup_bytes_per_pack() {
            constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
            return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
        }

        struct DedupSharedSigmoid {
            template <typename U>
            U operator()(U x) thread {
                auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                return (x < 0) ? y : 1 - y;
            }
        };

        // Exact `qmv_load_vector` from Qwen4ExpAffineQMV.swift (shared expert path).
        template <typename T, int N, int bits>
        inline float dedup_qmv_load_vector(const device T* x, thread float* xt) {
            float sum = 0.0f;
            if (bits == 4) {
                for (int i = 0; i < N; i += 4) {
                    sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                    xt[i] = x[i];
                    xt[i + 1] = x[i + 1] / 16.0f;
                    xt[i + 2] = x[i + 2] / 256.0f;
                    xt[i + 3] = x[i + 3] / 4096.0f;
                }
            } else if (bits == 5) {
                for (int i = 0; i < N; i += 8) {
                    sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3]
                        + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7];
                    xt[i] = x[i];
                    xt[i + 1] = x[i + 1] / 32.0f;
                    xt[i + 2] = x[i + 2] / 4.0f;
                    xt[i + 3] = x[i + 3] / 128.0f;
                    xt[i + 4] = x[i + 4] / 16.0f;
                    xt[i + 5] = x[i + 5] / 2.0f;
                    xt[i + 6] = x[i + 6] / 64.0f;
                    xt[i + 7] = x[i + 7] / 8.0f;
                }
            } else if (bits == 6) {
                for (int i = 0; i < N; i += 4) {
                    sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                    xt[i] = x[i];
                    xt[i + 1] = x[i + 1] / 64.0f;
                    xt[i + 2] = x[i + 2] / 16.0f;
                    xt[i + 3] = x[i + 3] / 4.0f;
                }
            } else if (bits == 8) {
                for (int i = 0; i < N; ++i) {
                    sum += x[i];
                    xt[i] = x[i];
                }
            }
            return sum;
        }

        template <typename T, int N, int bits>
        inline float dedup_qmv_load_vector_bounded(
            const device T* x_row, int col, int K, thread float* xt) {
            T tmp[N];
            for (int i = 0; i < N; ++i) {
                tmp[i] = (col + i < K) ? x_row[col + i] : T(0);
            }
            float sum = 0.0f;
            if (bits == 4) {
                for (int i = 0; i < N; i += 4) {
                    sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3];
                    xt[i] = tmp[i];
                    xt[i + 1] = tmp[i + 1] / 16.0f;
                    xt[i + 2] = tmp[i + 2] / 256.0f;
                    xt[i + 3] = tmp[i + 3] / 4096.0f;
                }
            } else if (bits == 5) {
                for (int i = 0; i < N; i += 8) {
                    sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3]
                        + tmp[i + 4] + tmp[i + 5] + tmp[i + 6] + tmp[i + 7];
                    xt[i] = tmp[i];
                    xt[i + 1] = tmp[i + 1] / 32.0f;
                    xt[i + 2] = tmp[i + 2] / 4.0f;
                    xt[i + 3] = tmp[i + 3] / 128.0f;
                    xt[i + 4] = tmp[i + 4] / 16.0f;
                    xt[i + 5] = tmp[i + 5] / 2.0f;
                    xt[i + 6] = tmp[i + 6] / 64.0f;
                    xt[i + 7] = tmp[i + 7] / 8.0f;
                }
            } else if (bits == 6) {
                for (int i = 0; i < N; i += 4) {
                    sum += tmp[i] + tmp[i + 1] + tmp[i + 2] + tmp[i + 3];
                    xt[i] = tmp[i];
                    xt[i + 1] = tmp[i + 1] / 64.0f;
                    xt[i + 2] = tmp[i + 2] / 16.0f;
                    xt[i + 3] = tmp[i + 3] / 4.0f;
                }
            } else if (bits == 8) {
                for (int i = 0; i < N; ++i) {
                    sum += tmp[i];
                    xt[i] = tmp[i];
                }
            }
            return sum;
        }

        // Exact `stock_load_vector` for 4-bit routed experts (float sum widening).
        template <typename T, int N>
        inline float dedup_stock_load_vector_4(const device T* x, thread float* xt) {
            float sum = 0.0f;
            for (int i = 0; i < N; i += 4) {
                sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 16.0f;
                xt[i + 2] = x[i + 2] / 256.0f;
                xt[i + 3] = x[i + 3] / 4096.0f;
            }
            return sum;
        }

        // Raw-byte thread-space qdot: exact `qmv_qdot` arithmetic while caching
        // only <= 10 packed weight bytes per row in registers across all W tokens.
        template <int N, int bits>
        inline float dedup_qmv_qdot_bytes(
            const thread uint8_t* w,
            const thread float* xt,
            float scale,
            float bias,
            float sum) {
            float accum = 0.0f;
            if (bits == 4) {
                for (int i = 0; i < N / 4; ++i) {
                    const uint16_t wv = uint16_t(w[2 * i]) | (uint16_t(w[2 * i + 1]) << 8);
                    accum +=
                        (xt[4 * i] * (wv & 0x000f)
                         + xt[4 * i + 1] * (wv & 0x00f0)
                         + xt[4 * i + 2] * (wv & 0x0f00)
                         + xt[4 * i + 3] * (wv & 0xf000));
                }
            } else if (bits == 5) {
                for (int i = 0; i < N / 8; ++i) {
                    const thread float* x8 = xt + 8 * i;
                    const thread uint8_t* wb = w + 5 * i;
                    accum += (wb[0] & 0x1f) * x8[0];
                    accum += (wb[0] & 0xe0) * x8[1];
                    accum += (wb[1] & 0x3) * (x8[1] * 256.0f);
                    accum += (wb[1] & 0x7c) * x8[2];
                    accum += (wb[1] & 0x80) * x8[3];
                    accum += (wb[2] & 0xf) * (x8[3] * 256.0f);
                    accum += (wb[2] & 0xf0) * x8[4];
                    accum += (wb[3] & 0x1) * (x8[4] * 256.0f);
                    accum += (wb[3] & 0x3e) * x8[5];
                    accum += (wb[3] & 0xc0) * x8[6];
                    accum += (wb[4] & 0x7) * (x8[6] * 256.0f);
                    accum += (wb[4] & 0xf8) * x8[7];
                }
            } else if (bits == 6) {
                for (int i = 0; i < N / 4; ++i) {
                    const thread float* x4 = xt + 4 * i;
                    const thread uint8_t* wb = w + 3 * i;
                    accum += (wb[0] & 0x3f) * x4[0];
                    accum += (wb[0] & 0xc0) * x4[1];
                    accum += (wb[1] & 0x0f) * (x4[1] * 256.0f);
                    accum += (wb[1] & 0xf0) * x4[2];
                    accum += (wb[2] & 0x03) * (x4[2] * 256.0f);
                    accum += (wb[2] & 0xfc) * x4[3];
                }
            } else if (bits == 8) {
                for (int i = 0; i < N; ++i) {
                    accum += xt[i] * w[i];
                }
            }
            return scale * accum + sum * bias;
        }
        """

    static let frontDedupSource = """
        uint n_tile = threadgroup_position_in_grid.z;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;

        if (int(n_tile) < N_TILES) {
            // Shared expert gate + up paired (2 gate + 2 up rows per SIMD group),
            // reading weights ONCE across all W tokens. Zero TG memory, zero barrier.
            constexpr int PF = dedup_pack_factor<BITS>();
            constexpr int BP = dedup_bytes_per_pack<BITS>();
            constexpr int VPT = PF * PACKS_PER_THREAD;
            constexpr int BLOCK = VPT * 32;
            constexpr int SCALE_STEP = GS / VPT;
            constexpr int BYTES_LANE = PACKS_PER_THREAD * BP;
            const int pair_row = int(n_tile) * 4 + int(sg) * 2;
            if (pair_row >= N_SIZE) {
                return;
            }
            const int rows_here = min(2, N_SIZE - pair_row);
            const int in_vec_size_w = K_SIZE * BP / PF;
            const int in_vec_size_g = K_SIZE / GS;
            const device uint8_t* wsg = (const device uint8_t*)w_g
                + pair_row * in_vec_size_w + int(lane) * BYTES_LANE;
            const device T* scg = s_g + pair_row * in_vec_size_g + int(lane) / SCALE_STEP;
            const device T* bsg = b_g + pair_row * in_vec_size_g + int(lane) / SCALE_STEP;
            const device uint8_t* wsu = (const device uint8_t*)w_u
                + pair_row * in_vec_size_w + int(lane) * BYTES_LANE;
            const device T* scu = s_u + pair_row * in_vec_size_g + int(lane) / SCALE_STEP;
            const device T* bsu = b_u + pair_row * in_vec_size_g + int(lane) / SCALE_STEP;

            float gate_acc[W][2];
            float up_acc[W][2];
            #pragma unroll
            for (int t = 0; t < W; ++t) {
                gate_acc[t][0] = 0.0f; gate_acc[t][1] = 0.0f;
                up_acc[t][0] = 0.0f; up_acc[t][1] = 0.0f;
            }

            uint8_t wg_raw[2][12];
            uint8_t wu_raw[2][12];
            float sg_c[2], bg_c[2], su_c[2], bu_c[2];
            float xv[VPT];

            int k = 0;
            for (; k + BLOCK <= K_SIZE; k += BLOCK) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (r < rows_here) {
                        const device uint8_t* pg = wsg + r * in_vec_size_w;
                        const device uint8_t* pu = wsu + r * in_vec_size_w;
                        #pragma unroll
                        for (int b = 0; b < BYTES_LANE; ++b) {
                            wg_raw[r][b] = pg[b];
                            wu_raw[r][b] = pu[b];
                        }
                        sg_c[r] = float(scg[r * in_vec_size_g]);
                        bg_c[r] = float(bsg[r * in_vec_size_g]);
                        su_c[r] = float(scu[r * in_vec_size_g]);
                        bu_c[r] = float(bsu[r * in_vec_size_g]);
                    }
                }
                #pragma unroll
                for (int t = 0; t < W; ++t) {
                    float sum = dedup_qmv_load_vector<T, VPT, BITS>(
                        x + t * K_SIZE + k + int(lane) * VPT, xv);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        if (r < rows_here) {
                            gate_acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                                wg_raw[r], xv, sg_c[r], bg_c[r], sum);
                            up_acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                                wu_raw[r], xv, su_c[r], bu_c[r], sum);
                        }
                    }
                }
                wsg += BLOCK * BP / PF; scg += BLOCK / GS; bsg += BLOCK / GS;
                wsu += BLOCK * BP / PF; scu += BLOCK / GS; bsu += BLOCK / GS;
            }
            if (k < K_SIZE) {
                const int col = k + int(lane) * VPT;
                if (col < K_SIZE) {
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        if (r < rows_here) {
                            const device uint8_t* pg = wsg + r * in_vec_size_w;
                            const device uint8_t* pu = wsu + r * in_vec_size_w;
                            #pragma unroll
                            for (int b = 0; b < BYTES_LANE; ++b) {
                                wg_raw[r][b] = pg[b];
                                wu_raw[r][b] = pu[b];
                            }
                            sg_c[r] = float(scg[r * in_vec_size_g]);
                            bg_c[r] = float(bsg[r * in_vec_size_g]);
                            su_c[r] = float(scu[r * in_vec_size_g]);
                            bu_c[r] = float(bsu[r * in_vec_size_g]);
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < W; ++t) {
                        float sum = dedup_qmv_load_vector_bounded<T, VPT, BITS>(
                            x + t * K_SIZE, col, K_SIZE, xv);
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            if (r < rows_here) {
                                gate_acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                                    wg_raw[r], xv, sg_c[r], bg_c[r], sum);
                                up_acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                                    wu_raw[r], xv, su_c[r], bu_c[r], sum);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < W; ++t) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (r < rows_here) {
                        T g = T(simd_sum(gate_acc[t][r]));
                        T u = T(simd_sum(up_acc[t][r]));
                        if (lane == 0) {
                            const T s = DedupSharedSigmoid()(g);
                            const T a = g * s;
                            y[t * N_SIZE + pair_row + r] = a * u;
                        }
                    }
                }
            }
            return;
        }

        if (int(n_tile) == N_TILES) {
            // Shared expert gateLogit (N2_SIZE <= 8), reading weights ONCE across W tokens.
            constexpr int PF2 = dedup_pack_factor<BITS2>();
            constexpr int BP2 = dedup_bytes_per_pack<BITS2>();
            constexpr int VPT2 = PF2 * PACKS_PER_THREAD2;
            constexpr int BLOCK2 = VPT2 * 32;
            constexpr int SCALE_STEP2 = GS2 / VPT2;
            constexpr int BYTES_LANE2 = PACKS_PER_THREAD2 * BP2;
            const int out_row = int(sg) * 4;
            if (out_row >= N2_SIZE) {
                return;
            }
            const int rows_here = min(4, N2_SIZE - out_row);
            const int in_vec_size_w = K_SIZE * BP2 / PF2;
            const int in_vec_size_g = K_SIZE / GS2;
            const device uint8_t* wsl = (const device uint8_t*)w_l
                + out_row * in_vec_size_w + int(lane) * BYTES_LANE2;
            const device T* scl = s_l + out_row * in_vec_size_g + int(lane) / SCALE_STEP2;
            const device T* bsl = b_l + out_row * in_vec_size_g + int(lane) / SCALE_STEP2;

            float logit_acc[W][4];
            #pragma unroll
            for (int t = 0; t < W; ++t) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) { logit_acc[t][r] = 0.0f; }
            }

            uint8_t wl_raw[4][12];
            float sl_c[4], bl_c[4];
            float xv[VPT2];

            int k = 0;
            for (; k + BLOCK2 <= K_SIZE; k += BLOCK2) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r < rows_here) {
                        const device uint8_t* pl = wsl + r * in_vec_size_w;
                        #pragma unroll
                        for (int b = 0; b < BYTES_LANE2; ++b) { wl_raw[r][b] = pl[b]; }
                        sl_c[r] = float(scl[r * in_vec_size_g]);
                        bl_c[r] = float(bsl[r * in_vec_size_g]);
                    }
                }
                #pragma unroll
                for (int t = 0; t < W; ++t) {
                    float sum = dedup_qmv_load_vector<T, VPT2, BITS2>(
                        x + t * K_SIZE + k + int(lane) * VPT2, xv);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (r < rows_here) {
                            logit_acc[t][r] += dedup_qmv_qdot_bytes<VPT2, BITS2>(
                                wl_raw[r], xv, sl_c[r], bl_c[r], sum);
                        }
                    }
                }
                wsl += BLOCK2 * BP2 / PF2; scl += BLOCK2 / GS2; bsl += BLOCK2 / GS2;
            }
            if (k < K_SIZE) {
                const int col = k + int(lane) * VPT2;
                if (col < K_SIZE) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (r < rows_here) {
                            const device uint8_t* pl = wsl + r * in_vec_size_w;
                            #pragma unroll
                            for (int b = 0; b < BYTES_LANE2; ++b) { wl_raw[r][b] = pl[b]; }
                            sl_c[r] = float(scl[r * in_vec_size_g]);
                            bl_c[r] = float(bsl[r * in_vec_size_g]);
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < W; ++t) {
                        float sum = dedup_qmv_load_vector_bounded<T, VPT2, BITS2>(
                            x + t * K_SIZE, col, K_SIZE, xv);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            if (r < rows_here) {
                                logit_acc[t][r] += dedup_qmv_qdot_bytes<VPT2, BITS2>(
                                    wl_raw[r], xv, sl_c[r], bl_c[r], sum);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < W; ++t) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r < rows_here) {
                        float v = simd_sum(logit_acc[t][r]);
                        if (lane == 0) {
                            yl[t * N2_SIZE + out_row + r] = T(v);
                        }
                    }
                }
            }
            return;
        }

        // Routed experts: unique expert u across all W tokens, 4-bit paired gate+up.
        const int t_idx = int(n_tile) - N_TILES - 1;
        const int u = t_idx / R_TILES;
        if (uint(u) >= u_count[0]) {
            return;
        }
        const int quad = t_idx % R_TILES;
        const uint expert = u_expert[u];
        const uint packed = u_packed[u];
        const uint mask = packed & 0xFu;

        // A routed tile has one mask for all its lanes. Use the actual token
        // as a compile-time accumulator index instead of indexing private
        // arrays through a variable-length list of participating tokens.
        constexpr int PPT_R = 2;
        constexpr int PF_R = 8;
        constexpr int BP_R = 4;
        constexpr int VPT_R = 16;
        constexpr int BLOCK_R = 512;
        constexpr int SCALE_STEP_R = GS_R / VPT_R;
        const size_t row_w = size_t(K_SIZE * BP_R / PF_R);
        const size_t row_g = size_t(K_SIZE / GS_R);
        const size_t expert_rows = size_t(2 * I_SIZE);
        const int pair_row = quad * 4 + int(sg) * 2;

        const device uint8_t* ws = (const device uint8_t*)w_r
            + size_t(expert) * expert_rows * row_w
            + size_t(pair_row) * row_w + size_t(lane) * (PPT_R * BP_R);
        const device T* sc = s_r + size_t(expert) * expert_rows * row_g
            + size_t(pair_row) * row_g + size_t(lane / SCALE_STEP_R);
        const device T* bs = b_r + size_t(expert) * expert_rows * row_g
            + size_t(pair_row) * row_g + size_t(lane / SCALE_STEP_R);

        float gu[W][4];
        #pragma unroll
        for (int ti = 0; ti < W; ++ti) {
            gu[ti][0] = 0.0f; gu[ti][1] = 0.0f; gu[ti][2] = 0.0f; gu[ti][3] = 0.0f;
        }

        uint16_t wc[4][4];
        float sc_c[4];
        float bs_c[4];
        float xv[VPT_R];

        for (int k = 0; k < K_SIZE; k += BLOCK_R) {
            // Reuse the two gate and two up rows across selected tokens.
            #pragma unroll
            for (int row = 0; row < 4; ++row) {
                const size_t rr = (row < 2) ? size_t(row) : size_t(I_SIZE + row - 2);
                const device uint16_t* wl = (const device uint16_t*)(ws + rr * row_w);
                wc[row][0] = wl[0];
                wc[row][1] = wl[1];
                wc[row][2] = wl[2];
                wc[row][3] = wl[3];
                sc_c[row] = float(sc[rr * row_g]);
                bs_c[row] = float(bs[rr * row_g]);
            }
            _Pragma("clang loop unroll(full)")
            for (int ti = 0; ti < W; ++ti) {
                if ((mask & (1u << ti)) == 0u) { continue; }
                const device T* xp = x + size_t(ti) * K_SIZE + k + int(lane) * VPT_R;
                float sum = dedup_stock_load_vector_4<T, VPT_R>(xp, xv);
                #pragma unroll
                for (int row = 0; row < 4; ++row) {
                    float accum = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint16_t wv = wc[row][i];
                        accum +=
                            (xv[4 * i] * (wv & 0x000f)
                             + xv[4 * i + 1] * (wv & 0x00f0)
                             + xv[4 * i + 2] * (wv & 0x0f00)
                             + xv[4 * i + 3] * (wv & 0xf000));
                    }
                    gu[ti][row] += sc_c[row] * accum + sum * bs_c[row];
                }
            }
            ws += size_t(BLOCK_R * BP_R / PF_R);
            sc += size_t(BLOCK_R / GS_R);
            bs += size_t(BLOCK_R / GS_R);
        }

        _Pragma("clang loop unroll(full)")
        for (int ti = 0; ti < W; ++ti) {
            if ((mask & (1u << ti)) == 0u) { continue; }
            const uint rank = (packed >> (4u + uint(ti) * 4u)) & 0xFu;
            const size_t slot = size_t(ti * TOPK) + rank;
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                T g = T(simd_sum(gu[ti][row]));
                T u_v = T(simd_sum(gu[ti][2 + row]));
                if (lane == 0) {
                    const T s = DedupSharedSigmoid()(g);
                    const T a = g * s;
                    yr[slot * size_t(I_SIZE) + size_t(pair_row + row)] = a * u_v;
                }
            }
        }
        """
}
