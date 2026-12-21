// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Fusion `gated_delta_blocked_seq` (omlx/custom_kernels/qwen35_prefill/gdn.py)
// for Qwen4 GDN prefill. Same sequential recurrence as mlx-lm, restructured
// for Apple GPUs: TB-token threadgroup staging of k/q/v, register-resident
// fp32 state, Dv/32 split. Fusion measured ~2× vs the stock T-loop kernel
// at 16K per layer. Qwen4-only (`qwen4L2`); the other GDN families take
// the four-row prompt kernels of `GatedDeltaPrefill` (GatedDelta.swift).
//
// Geometry: Dk == 128, Dv % 32 == 0, T >= 64, no mask.
// TB=32 for bf16 (default Flash-Next), TB=16 for float32 (32 KiB limit).
// Kill: DARKBLOOM_QWEN4_GDN_BLOCKED=0.

import Foundation
import MLX
#if canImport(os)
import os
#endif

package enum Qwen4ExpGDNBlockedSeq: Sendable {
    package static let envFlag = "DARKBLOOM_QWEN4_GDN_BLOCKED"
    package static let minT = 64
    package static let keyHeadDim = 128
    package static let valueBlock = 32
    package static let threads = 256

    package static func isEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if raw == "0" || raw == "false" || raw == "no" || raw == "off" {
            return false
        }
        return true
    }

    package static func matchesGeometry(T: Int, keyHeadDim: Int, valueHeadDim: Int) -> Bool {
        T >= minT && keyHeadDim == Self.keyHeadDim && valueHeadDim > 0
            && valueHeadDim % valueBlock == 0
    }

    package static func shouldDispatch(
        T: Int, keyHeadDim: Int, valueHeadDim: Int, hasMask: Bool,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        !hasMask && isEnabled(environment: environment)
            && matchesGeometry(T: T, keyHeadDim: keyHeadDim, valueHeadDim: valueHeadDim)
    }

    package static func blockT(for dtype: DType) -> Int {
        dtype == .float32 ? 16 : 32
    }

    /// Value rows per threadgroup (`DB`): 32 (four per simdgroup) by
    /// default. `DARKBLOOM_QWEN4_GDN_VALUE_BLOCK=8|16` spreads the rows over
    /// four or two times as many threadgroups (one or two per simdgroup).
    /// Every row keeps its own lanes, order and reductions, so the bits are
    /// the same; only the parallelism changes.
    /// `DARKBLOOM_QWEN4_GDN_DEFER_Y=1`: each step's y reduction runs during
    /// the next step and y is written per block from threadgroup memory. The
    /// same lane values are reduced, so the bits are the same.
    package static let deferYEnvFlag = "DARKBLOOM_QWEN4_GDN_DEFER_Y"

    package static func deferY(environment: [String: String] = Qwen4ExpEnvironment.snapshot)
        -> Bool
    {
        ["1", "true", "yes", "on"].contains(
            environment[deferYEnvFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased() ?? "")
    }

    package static let valueBlockEnvFlag = "DARKBLOOM_QWEN4_GDN_VALUE_BLOCK"

    package static func resolvedValueBlock(
        valueHeadDim: Int, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Int {
        guard let raw = environment[valueBlockEnvFlag].flatMap({ Int($0) }),
            [8, 16].contains(raw), valueHeadDim % raw == 0
        else { return valueBlock }
        return raw
    }
}

private let gdnBlockedHeader = ThreadgroupScratch.metalSource + gdnBlockedIncludes

private let gdnBlockedIncludes = """
    #include <metal_stdlib>
    using namespace metal;
    """

func gdnBlockedSeqSource(blockT: Int, valueBlock: Int = 32) -> String {
    """
        constexpr int TB = \(blockT);
        constexpr int DB = \(valueBlock);
        const int tid = thread_position_in_threadgroup.x;
        const int blk = threadgroup_position_in_grid.x;
        const int hv  = threadgroup_position_in_grid.y;
        const int b   = threadgroup_position_in_grid.z;
        const int hk  = hv / (Hv / Hk);
        const int dv0 = blk * DB;

        // Preserve the canonical gated_delta_step reduction exactly: one
        // 32-lane SIMD group per value row, with each lane owning four
        // contiguous Dk values. Eight SIMD groups cover four value rows each
        // so the threadgroup still processes the same DB=32 block. The old
        // 8-lane/16-value partition was mathematically close but rounded
        // differently, making a long blocked prefill diverge when a restored
        // suffix fell through to the canonical short-window kernel.
        constexpr int SIMD_GROUPS = 8;
        constexpr int DV_PER_SIMD = DB / SIMD_GROUPS;
        const int simd = tid / 32;
        const int lane = tid % 32;
        const int d0 = lane * 4;

        alignas(16) threadgroup InT k_s[TB][Dk + 8];
        alignas(16) threadgroup InT q_s[TB][Dk + 8];
        alignas(16) threadgroup InT v_s[TB][DB + 8];
        alignas(16) threadgroup float g_s[TB];
        alignas(16) threadgroup float b_s[TB];

        const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
        const size_t krow = (size_t)Hk * Dk;

        float st[DV_PER_SIMD][4];
        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            const device float* S_in =
                state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) st[j][i] = S_in[i];
        }

        device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

        for (int t0 = 0; t0 < T; t0 += TB) {
            const int tt = min(TB, T - t0);
            for (int p = tid; p < tt * Dk; p += 256) {
                const int r = p / Dk, d = p % Dk;
                k_s[r][d] = k_base[(size_t)(t0 + r) * krow + d];
                q_s[r][d] = q_base[(size_t)(t0 + r) * krow + d];
            }
            for (int p = tid; p < tt * DB; p += 256) {
                const int r = p / DB, d = p % DB;
                v_s[r][d] = v_base[(size_t)(t0 + r) * Hv * Dv + d];
            }
            for (int p = tid; p < tt; p += 256) {
                g_s[p] = g[((size_t)b * T + t0 + p) * Hv + hv];
                b_s[p] = beta[((size_t)b * T + t0 + p) * Hv + hv];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int t = 0; t < tt; ++t) {
                const float gt = g_s[t];
                const float bt = b_s[t];
                for (int j = 0; j < DV_PER_SIMD; ++j) {
                    const int dv = simd * DV_PER_SIMD + j;
                    float kv_mem = 0.0f;
                    {
                        #pragma clang fp reassociate(off)
                        #pragma clang fp contract(off)
                        float kv_compensation = 0.0f;
                        for (int i = 0; i < 4; ++i) {
                            st[j][i] = st[j][i] * gt;
                            const float product =
                                st[j][i] * (float)k_s[t][d0 + i];
                            const float corrected = product - kv_compensation;
                            const float next_sum = kv_mem + corrected;
                            kv_compensation = (next_sum - kv_mem) - corrected;
                            kv_mem = next_sum;
                        }
                    }
                    kv_mem = simd_sum(kv_mem);
                    const float delta =
                        ((float)v_s[t][dv] - kv_mem) * bt;

                    float out = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        st[j][i] =
                            st[j][i] + (float)k_s[t][d0 + i] * delta;
                        out += st[j][i] * (float)q_s[t][d0 + i];
                    }
                    out = simd_sum(out);
                    if (lane == 0) {
                        y_base[(size_t)(t0 + t) * Hv * Dv + dv] =
                            (InT)out;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            device float* S_out =
                state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) S_out[i] = st[j][i];
        }
        threadgroup_clear(uint(tid), 256u, k_s, q_s, v_s, g_s, b_s);
    """
}

func gdnDeferredSource(blockT: Int, valueBlock: Int = 32) -> String {
    """
        constexpr int TB = \(blockT);
        constexpr int DB = \(valueBlock);
        const int tid = thread_position_in_threadgroup.x;
        const int blk = threadgroup_position_in_grid.x;
        const int hv  = threadgroup_position_in_grid.y;
        const int b   = threadgroup_position_in_grid.z;
        const int hk  = hv / (Hv / Hk);
        const int dv0 = blk * DB;

        // Preserve the canonical gated_delta_step reduction exactly: one
        // 32-lane SIMD group per value row, with each lane owning four
        // contiguous Dk values. Eight SIMD groups cover four value rows each
        // so the threadgroup still processes the same DB=32 block. The old
        // 8-lane/16-value partition was mathematically close but rounded
        // differently, making a long blocked prefill diverge when a restored
        // suffix fell through to the canonical short-window kernel.
        constexpr int SIMD_GROUPS = 8;
        constexpr int DV_PER_SIMD = DB / SIMD_GROUPS;
        const int simd = tid / 32;
        const int lane = tid % 32;
        const int d0 = lane * 4;

        alignas(16) threadgroup InT k_s[TB][Dk + 8];
        alignas(16) threadgroup InT q_s[TB][Dk + 8];
        alignas(16) threadgroup InT v_s[TB][DB + 8];
        alignas(16) threadgroup float g_s[TB];
        alignas(16) threadgroup float b_s[TB];
        alignas(16) threadgroup InT y_s[TB][DB];

        const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
        const size_t krow = (size_t)Hk * Dk;

        float st[DV_PER_SIMD][4];
        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            const device float* S_in =
                state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) st[j][i] = S_in[i];
        }

        device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

        for (int t0 = 0; t0 < T; t0 += TB) {
            const int tt = min(TB, T - t0);
            for (int p = tid; p < tt * Dk; p += 256) {
                const int r = p / Dk, d = p % Dk;
                k_s[r][d] = k_base[(size_t)(t0 + r) * krow + d];
                q_s[r][d] = q_base[(size_t)(t0 + r) * krow + d];
            }
            for (int p = tid; p < tt * DB; p += 256) {
                const int r = p / DB, d = p % DB;
                v_s[r][d] = v_base[(size_t)(t0 + r) * Hv * Dv + d];
            }
            for (int p = tid; p < tt; p += 256) {
                g_s[p] = g[((size_t)b * T + t0 + p) * Hv + hv];
                b_s[p] = beta[((size_t)b * T + t0 + p) * Hv + hv];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float pend[DV_PER_SIMD];
            for (int t = 0; t < tt; ++t) {
                const float gt = g_s[t];
                const float bt = b_s[t];
                for (int j = 0; j < DV_PER_SIMD; ++j) {
                    const int dv = simd * DV_PER_SIMD + j;
                    float kv_mem = 0.0f;
                    {
                        #pragma clang fp reassociate(off)
                        #pragma clang fp contract(off)
                        float kv_compensation = 0.0f;
                        for (int i = 0; i < 4; ++i) {
                            st[j][i] = st[j][i] * gt;
                            const float product =
                                st[j][i] * (float)k_s[t][d0 + i];
                            const float corrected = product - kv_compensation;
                            const float next_sum = kv_mem + corrected;
                            kv_compensation = (next_sum - kv_mem) - corrected;
                            kv_mem = next_sum;
                        }
                    }
                    // The previous step's y reduction, off the recurrence's
                    // critical path (the same lane values, so the same sum).
                    if (t > 0) {
                        const float yprev = simd_sum(pend[j]);
                        if (lane == 0) {
                            y_s[t - 1][dv] = (InT)yprev;
                        }
                    }
                    kv_mem = simd_sum(kv_mem);
                    const float delta =
                        ((float)v_s[t][dv] - kv_mem) * bt;

                    float out = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        st[j][i] =
                            st[j][i] + (float)k_s[t][d0 + i] * delta;
                        out += st[j][i] * (float)q_s[t][d0 + i];
                    }
                    pend[j] = out;
                }
            }
            for (int j = 0; j < DV_PER_SIMD; ++j) {
                const float ylast = simd_sum(pend[j]);
                if (lane == 0) {
                    y_s[tt - 1][simd * DV_PER_SIMD + j] = (InT)ylast;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int p = tid; p < tt * DB; p += 256) {
                const int r = p / DB, c = p % DB;
                y_base[(size_t)(t0 + r) * Hv * Dv + c] = y_s[r][c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int j = 0; j < DV_PER_SIMD; ++j) {
            const int dv = simd * DV_PER_SIMD + j;
            device float* S_out =
                state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0;
            for (int i = 0; i < 4; ++i) S_out[i] = st[j][i];
        }
        threadgroup_clear(uint(tid), 256u, k_s, q_s, v_s, g_s, b_s, y_s);
    """
}

private final class Qwen4ExpGDNBlockedKernelManager: Sendable {
    static let shared = Qwen4ExpGDNBlockedKernelManager()

    private let lock = NSLock()
    nonisolated(unsafe) private var kernels: [Int: MLXFast.MLXFastKernel] = [:]

    func kernel(blockT: Int, valueBlock: Int = 32, deferY: Bool = false) -> MLXFast.MLXFastKernel {
        lock.lock()
        defer { lock.unlock() }
        let key = blockT * 1000 + valueBlock + (deferY ? 100_000 : 0)
        if let existing = kernels[key] { return existing }
        let base = "darkbloom_qwen4_gdn_blocked_seq_tb\(blockT)"
        let name =
            (valueBlock == 32 ? base : base + "_db\(valueBlock)") + (deferY ? "_dy" : "")
        let source =
            deferY
            ? gdnDeferredSource(blockT: blockT, valueBlock: valueBlock)
            : (valueBlock == 32
                ? gdnBlockedSeqSource(blockT: blockT)
                : gdnBlockedSeqSource(blockT: blockT, valueBlock: valueBlock))
        let built = MLXFast.metalKernel(
            name: name,
            inputNames: ["q", "k", "v", "g", "beta", "state_in", "T"],
            outputNames: ["y", "state_out"],
            source: source,
            header: gdnBlockedHeader)
        kernels[key] = built
        return built
    }
}

package func gatedDeltaBlockedSeq(
    q: MLXArray,
    k: MLXArray,
    v: MLXArray,
    g: MLXArray,
    beta: MLXArray,
    state: MLXArray
) -> (MLXArray, MLXArray) {
    let B = q.dim(0)
    let T = q.dim(1)
    let Hk = q.dim(2)
    let Dk = q.dim(3)
    let Hv = v.dim(2)
    let Dv = v.dim(3)
    let blockT = Qwen4ExpGDNBlockedSeq.blockT(for: q.dtype)
    let valueBlock = Qwen4ExpGDNBlockedSeq.resolvedValueBlock(valueHeadDim: Dv)
    let dvBlocks = Dv / valueBlock
    let kernel = Qwen4ExpGDNBlockedKernelManager.shared.kernel(
        blockT: blockT, valueBlock: valueBlock, deferY: Qwen4ExpGDNBlockedSeq.deferY())
    let outputs = kernel(
        [q, k, v, g, beta, state, MLXArray(T)],
        template: [
            ("InT", q.dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid: (Qwen4ExpGDNBlockedSeq.threads * dvBlocks, Hv, B),
        threadGroup: (Qwen4ExpGDNBlockedSeq.threads, 1, 1),
        outputShapes: [[B, T, Hv, Dv], state.shape],
        outputDTypes: [q.dtype, .float32])
    return (outputs[0], outputs[1])
}

// MARK: - Opt-in software-pipelined prefill (oMLX `gated_delta_pipelined`)

/// Qwen4 prompt windows on `gated_delta_step_packed` (`GatedDeltaPrefill`):
/// eight lanes own a value row, four rows per SIMD group. Each lane runs
/// four of the stock kernel's 32 lanes (its four contiguous Dk values each,
/// with the stock per-element Kahan source), then combines the four
/// chains and the eight lanes in `simd_sum`'s ascending butterfly order:
/// the chain pairs (xor 1, 2) inside the lane, then xor 4, 8 and 16 as
/// xor 1, 2 and 4 shuffles within the row group. Where `simd_sum` lowers
/// to that butterfly (Apple M5), each row's two dots, and so `y` and the
/// state, are the stock `gated_delta_step`'s, which the blocked kernel
/// also reproduces (32 lanes, four values each, Kahan dot, `simd_sum`).
/// The first prompt window of each geometry runs `GatedDeltaPrefill`'s
/// probe (a 32-position window against the stock kernel) as a guard and
/// logs one line with the outcome and its cost; on a mismatch the blocked
/// kernel runs. Kill: DARKBLOOM_QWEN4_GDN_PACKED=0.
package enum Qwen4ExpGDNPacked: Sendable {
    package static let envFlag = "DARKBLOOM_QWEN4_GDN_PACKED"

    package static func isEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        let raw = environment[envFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var decided: [GatedDeltaPrefill.Geometry: Bool] = [:]
    #if canImport(os)
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4GDNPacked")
    #else
    private static let logger = LinuxLogger(subsystem: "darkbloom", category: "Qwen4GDNPacked")
    #endif

    /// Whether `geometry` takes the packed kernel. The first call per
    /// geometry runs the probe and logs the outcome and its duration.
    static func selected(_ geometry: GatedDeltaPrefill.Geometry) -> Bool {
        if let known = lock.withLock({ decided[geometry] }) { return known }
        let start = DispatchTime.now().uptimeNanoseconds
        let packed =
            GatedDeltaPrefill.kernel(
                T: Qwen4ExpGDNBlockedSeq.minT, keyHeadDim: GatedDeltaPrefill.keyHeadDim,
                hasMask: false, geometry: geometry) == .packed
        let milliseconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        lock.withLock { decided[geometry] = packed }
        logger.notice(
            "qwen4_gdn_packed dtype=\(String(describing: geometry.dtype), privacy: .public) hk=\(geometry.keyHeads, privacy: .public) hv=\(geometry.valueHeads, privacy: .public) dv=\(geometry.valueHeadDim, privacy: .public) \(packed ? "packed" : "fallback: blocked kernel (probe mismatch or packed off)", privacy: .public) probe_ms=\(String(format: "%.1f", milliseconds), privacy: .public)"
        )
        return packed
    }

    /// The packed kernel's result for an unmasked Qwen4 prompt window, or
    /// nil (kill switch, geometry, or the probe's mismatch on this GPU).
    package static func update(
        q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard isEnabled(), q.dim(3) == GatedDeltaPrefill.keyHeadDim,
            GatedDeltaPrefill.matchesGeometry(
                T: q.dim(1), keyHeadDim: q.dim(3), valueHeadDim: v.dim(3)),
            selected(
                .init(
                    dtype: q.dtype, keyHeads: q.dim(2), valueHeads: v.dim(2),
                    valueHeadDim: v.dim(3)))
        else { return nil }
        return gatedDeltaKernelPrefill(.packed, q: q, k: k, v: v, g: g, beta: beta, state: state)
    }
}

/// oMLX's `gated_delta_pipelined` kernel (jundot/omlx v0.8.5, Apache-2.0),
/// generated for 12-token blocks: 8 lanes own a value row (16 fp32 state
/// channels each), 16 rows per threadgroup, the next block prefetched into
/// registers and the 12 steps unrolled and software pipelined. The per-step
/// math is the recurrence's, but the two 128-wide dots sum in a different
/// fp32 order (8-lane float2 partials and fused multiply-adds instead of the
/// canonical 32-lane Kahan dot), so outputs and states differ from the
/// canonical kernel in the last bits. Enabled by default for unmasked Qwen4
/// prefill (T >= 64); decode and MTP verification keep the bit-exact kernels.
/// Kill with DARKBLOOM_QWEN4_GDN_PIPELINED=0.
package enum Qwen4ExpGDNPipelined: Sendable {
    #if canImport(os)
    @TaskLocal package static var invocationCount: OSAllocatedUnfairLock<Int>?
    #endif
    package static let envFlag = "DARKBLOOM_QWEN4_GDN_PIPELINED"
    package static let valueBlock = 16
    package static let threads = 128

    package static func isEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        Qwen4ExpInexactOptIn.isEnabled(envFlag, environment: environment)
    }

    package static func matchesGeometry(keyHeadDim: Int, valueHeadDim: Int) -> Bool {
        keyHeadDim == 128 && valueHeadDim % valueBlock == 0
    }
}

private let gdnPipelinedKernel = MLXFast.metalKernel(
    name: "darkbloom_qwen4_gdn_pipelined_tb12",
    inputNames: ["q", "k", "v", "g", "beta", "state_in", "T"],
    outputNames: ["y", "state_out"],
    source: gdnPipelinedSource,
    header: gdnBlockedHeader + "\n")

package func gatedDeltaPipelined(
    q: MLXArray,
    k: MLXArray,
    v: MLXArray,
    g: MLXArray,
    beta: MLXArray,
    state: MLXArray
) -> (MLXArray, MLXArray) {
    let B = q.dim(0)
    let T = q.dim(1)
    let Hk = q.dim(2)
    let Dk = q.dim(3)
    let Hv = v.dim(2)
    let Dv = v.dim(3)
    #if canImport(os)
    Qwen4ExpGDNPipelined.invocationCount?.withLock { $0 += 1 }
    #endif
    let outputs = gdnPipelinedKernel(
        [q, k, v, g.asType(.float32), beta.asType(.float32), state, MLXArray(T)],
        template: [
            ("InT", q.dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid: (Qwen4ExpGDNPipelined.threads * (Dv / Qwen4ExpGDNPipelined.valueBlock), Hv, B),
        threadGroup: (Qwen4ExpGDNPipelined.threads, 1, 1),
        outputShapes: [[B, T, Hv, Dv], state.shape],
        outputDTypes: [q.dtype, .float32])
    return (outputs[0], outputs[1])
}

let gdnPipelinedSource = #"""
        constexpr int TB = 12;
        constexpr int DB = 16;
        constexpr int NT = 128;
        const int tid = thread_position_in_threadgroup.x;
        const int hv = threadgroup_position_in_grid.y;
        const int b = threadgroup_position_in_grid.z;
        const int hk = hv / (Hv / Hk);
        const int dv0 = threadgroup_position_in_grid.x * DB;
        const int rg = tid / 8;   // value row within the threadgroup
        const int seg = tid % 8;  // lane within the row

        alignas(16) threadgroup InT k_s[TB][Dk];
        alignas(16) threadgroup InT q_s[TB][Dk];
        alignas(16) threadgroup float v_s[TB][DB];
        alignas(16) threadgroup float g_s[TB];
        alignas(16) threadgroup float b_s[TB];
        alignas(16) threadgroup InT y_s[TB][DB];

        const size_t krow = (size_t)Hk * Dk;
        const size_t vrow = (size_t)Hv * Dv;
        const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
        const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
        device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

        // fp32 state row fragment: channels 4*(seg + 8*i) .. +3, i = 0..3
        float4 st[4];
        {
            const device float4* S_in = (const device float4*)(
                state_in + (((size_t)b * Hv + hv) * Dv + dv0 + rg) * Dk);
            for (int i = 0; i < 4; ++i) st[i] = S_in[seg + 8 * i];
        }

        // register prefetch of one block (k/q rows, v slice, g, beta)
        constexpr int KQ4 = TB * Dk / 4;
        constexpr int NKQ = (KQ4 + NT - 1) / NT;
        constexpr int V4 = TB * DB / 4;
        constexpr int NV = (V4 + NT - 1) / NT;
        vec<InT, 4> pk[NKQ];
        vec<InT, 4> pq[NKQ];
        vec<InT, 4> pv[NV];
        float pg = 0.0f, pb = 0.0f;
    #define GDN_PIPE_FETCH(T0N) { \
            const int ttn = min(TB, T - (T0N)); \
            for (int j = 0; j < NKQ; ++j) { \
                const int p = tid + j * NT; \
                if (p < ttn * (Dk / 4)) { \
                    const int r = p / (Dk / 4), c4 = p % (Dk / 4); \
                    const size_t off = (size_t)((T0N) + r) * krow + 4 * c4; \
                    pk[j] = *(const device vec<InT, 4>*)(k_base + off); \
                    pq[j] = *(const device vec<InT, 4>*)(q_base + off); \
                } \
            } \
            for (int j = 0; j < NV; ++j) { \
                const int p = tid + j * NT; \
                if (p < ttn * (DB / 4)) { \
                    const int r = p / (DB / 4), c4 = p % (DB / 4); \
                    pv[j] = *(const device vec<InT, 4>*)( \
                        v_base + (size_t)((T0N) + r) * vrow + 4 * c4); \
                } \
            } \
            if (tid < ttn) { \
                pg = g[((size_t)b * T + (T0N) + tid) * Hv + hv]; \
                pb = beta[((size_t)b * T + (T0N) + tid) * Hv + hv]; \
            } \
        }
        GDN_PIPE_FETCH(0)

        float4 k_next[4];
        float g_next = 0.0f, b_next = 0.0f, v_next = 0.0f;
        float pq_prev = 0.0f;
        float pq4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int t0 = 0; t0 < T; t0 += TB) {
            const int tt = min(TB, T - t0);
            for (int j = 0; j < NKQ; ++j) {
                const int p = tid + j * NT;
                if (p < tt * (Dk / 4)) {
                    const int r = p / (Dk / 4), c4 = p % (Dk / 4);
                    *(threadgroup vec<InT, 4>*)(&k_s[r][4 * c4]) = pk[j];
                    *(threadgroup vec<InT, 4>*)(&q_s[r][4 * c4]) = pq[j];
                }
            }
            for (int j = 0; j < NV; ++j) {
                const int p = tid + j * NT;
                if (p < tt * (DB / 4)) {
                    const int r = p / (DB / 4), c4 = p % (DB / 4);
                    *(threadgroup float4*)(&v_s[r][4 * c4]) = float4(pv[j]);
                }
            }
            if (tid < tt) {
                g_s[tid] = pg;
                b_s[tid] = pb;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t0 + TB < T) GDN_PIPE_FETCH(t0 + TB)
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[0][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[0][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[0][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[0][4 * (seg + 8 * 3)]));
    g_next = g_s[0]; b_next = b_s[0]; v_next = v_s[0][rg];

            if (tt == TB) {
    // step 0
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(0) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(0) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(0) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(0) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(0) + 1]; b_next = b_s[(0) + 1]; v_next = v_s[(0) + 1][rg];
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[0][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[0][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[0][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[0][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[0] = o2.x + o2.y;
    }
    // step 1
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(1) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(1) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(1) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(1) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(1) + 1]; b_next = b_s[(1) + 1]; v_next = v_s[(1) + 1][rg];
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[1][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[1][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[1][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[1][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[1] = o2.x + o2.y;
    }
    // step 2
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(2) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(2) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(2) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(2) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(2) + 1]; b_next = b_s[(2) + 1]; v_next = v_s[(2) + 1][rg];
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[2][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[2][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[2][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[2][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[2] = o2.x + o2.y;
    }
    // step 3
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(3) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(3) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(3) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(3) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(3) + 1]; b_next = b_s[(3) + 1]; v_next = v_s[(3) + 1][rg];
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[3][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[3][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[3][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[3][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[3] = o2.x + o2.y;
    }
    // step 4
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(4) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(4) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(4) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(4) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(4) + 1]; b_next = b_s[(4) + 1]; v_next = v_s[(4) + 1][rg];
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    {
    const bool qb2 = (seg & 4) != 0, qb1 = (seg & 2) != 0;
    float qa = qb2 ? pq4[2] : pq4[0];
    float qb = qb2 ? pq4[3] : pq4[1];
    qa += simd_shuffle_xor(qb2 ? pq4[0] : pq4[2], 4);
    qb += simd_shuffle_xor(qb2 ? pq4[1] : pq4[3], 4);
    float qx = qb1 ? qb : qa;
    qx += simd_shuffle_xor(qb1 ? qa : qb, 2);
    qx += simd_shuffle_xor(qx, 1);
    if ((seg & 1) == 0) y_s[0 + (qb2 ? 2 : 0) + (qb1 ? 1 : 0)][rg] = static_cast<InT>(qx);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[4][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[4][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[4][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[4][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[0] = o2.x + o2.y;
    }
    // step 5
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(5) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(5) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(5) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(5) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(5) + 1]; b_next = b_s[(5) + 1]; v_next = v_s[(5) + 1][rg];
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[5][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[5][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[5][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[5][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[1] = o2.x + o2.y;
    }
    // step 6
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(6) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(6) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(6) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(6) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(6) + 1]; b_next = b_s[(6) + 1]; v_next = v_s[(6) + 1][rg];
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[6][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[6][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[6][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[6][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[2] = o2.x + o2.y;
    }
    // step 7
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(7) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(7) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(7) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(7) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(7) + 1]; b_next = b_s[(7) + 1]; v_next = v_s[(7) + 1][rg];
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[7][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[7][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[7][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[7][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[3] = o2.x + o2.y;
    }
    // step 8
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(8) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(8) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(8) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(8) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(8) + 1]; b_next = b_s[(8) + 1]; v_next = v_s[(8) + 1][rg];
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    {
    const bool qb2 = (seg & 4) != 0, qb1 = (seg & 2) != 0;
    float qa = qb2 ? pq4[2] : pq4[0];
    float qb = qb2 ? pq4[3] : pq4[1];
    qa += simd_shuffle_xor(qb2 ? pq4[0] : pq4[2], 4);
    qb += simd_shuffle_xor(qb2 ? pq4[1] : pq4[3], 4);
    float qx = qb1 ? qb : qa;
    qx += simd_shuffle_xor(qb1 ? qa : qb, 2);
    qx += simd_shuffle_xor(qx, 1);
    if ((seg & 1) == 0) y_s[4 + (qb2 ? 2 : 0) + (qb1 ? 1 : 0)][rg] = static_cast<InT>(qx);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[8][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[8][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[8][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[8][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[0] = o2.x + o2.y;
    }
    // step 9
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(9) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(9) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(9) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(9) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(9) + 1]; b_next = b_s[(9) + 1]; v_next = v_s[(9) + 1][rg];
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[9][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[9][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[9][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[9][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[1] = o2.x + o2.y;
    }
    // step 10
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(10) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(10) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(10) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(10) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(10) + 1]; b_next = b_s[(10) + 1]; v_next = v_s[(10) + 1][rg];
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[10][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[10][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[10][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[10][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[2] = o2.x + o2.y;
    }
    // step 11
    {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[11][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[11][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[11][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[11][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq4[3] = o2.x + o2.y;
    }
    {
    const bool qb2 = (seg & 4) != 0, qb1 = (seg & 2) != 0;
    float qa = qb2 ? pq4[2] : pq4[0];
    float qb = qb2 ? pq4[3] : pq4[1];
    qa += simd_shuffle_xor(qb2 ? pq4[0] : pq4[2], 4);
    qb += simd_shuffle_xor(qb2 ? pq4[1] : pq4[3], 4);
    float qx = qb1 ? qb : qa;
    qx += simd_shuffle_xor(qb1 ? qa : qb, 2);
    qx += simd_shuffle_xor(qx, 1);
    if ((seg & 1) == 0) y_s[8 + (qb2 ? 2 : 0) + (qb1 ? 1 : 0)][rg] = static_cast<InT>(qx);
    }

            } else {
    for (int t = 0; t < tt; ++t) {
    float4 kc[4];
    for (int i = 0; i < 4; ++i) kc[i] = k_next[i];
    const float gc = g_next, bc = b_next, vc = v_next;
    if (t + 1 < tt) {
    k_next[0] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(t) + 1][4 * (seg + 8 * 0)]));
    k_next[1] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(t) + 1][4 * (seg + 8 * 1)]));
    k_next[2] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(t) + 1][4 * (seg + 8 * 2)]));
    k_next[3] = float4(*(const threadgroup vec<InT, 4>*)(&k_s[(t) + 1][4 * (seg + 8 * 3)]));
    g_next = g_s[(t) + 1]; b_next = b_s[(t) + 1]; v_next = v_s[(t) + 1][rg];
    }
    float2 a2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = st[i] * gc;
        a2 = fma(st[i].xy, kc[i].xy, a2);
        a2 = fma(st[i].zw, kc[i].zw, a2);
    }
    if ((t) > 0) {
    float yq = pq_prev;
    yq += simd_shuffle_down(yq, 4);
    yq += simd_shuffle_down(yq, 2);
    yq += simd_shuffle_down(yq, 1);
    if (seg == 0) y_s[(t) - 1][rg] = static_cast<InT>(yq);
    }
    float p = a2.x + a2.y;
    p += simd_shuffle_xor(p, 4);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 1);
    float4 qc[4];
    qc[0] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[t][4 * (seg + 8 * 0)]));
    qc[1] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[t][4 * (seg + 8 * 1)]));
    qc[2] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[t][4 * (seg + 8 * 2)]));
    qc[3] = float4(*(const threadgroup vec<InT, 4>*)(&q_s[t][4 * (seg + 8 * 3)]));
    const float delta = (vc - p) * bc;
    float2 o2 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        st[i] = fma(kc[i], float4(delta), st[i]);
        o2 = fma(st[i].xy, qc[i].xy, o2);
        o2 = fma(st[i].zw, qc[i].zw, o2);
    }
    pq_prev = o2.x + o2.y;
    }
    {
    float yq = pq_prev;
    yq += simd_shuffle_down(yq, 4);
    yq += simd_shuffle_down(yq, 2);
    yq += simd_shuffle_down(yq, 1);
    if (seg == 0) y_s[tt - 1][rg] = static_cast<InT>(yq);
    }

            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int p = tid; p < tt * (DB / 4); p += NT) {
                const int r = p / (DB / 4), c4 = p % (DB / 4);
                *(device vec<InT, 4>*)(y_base + (size_t)(t0 + r) * vrow + 4 * c4) =
                    *(threadgroup vec<InT, 4>*)(&y_s[r][4 * c4]);
            }
        }
    #undef GDN_PIPE_FETCH

        {
            device float4* S_out = (device float4*)(
                state_out + (((size_t)b * Hv + hv) * Dv + dv0 + rg) * Dk);
            for (int i = 0; i < 4; ++i) S_out[seg + 8 * i] = st[i];
        }
        threadgroup_clear(uint(tid), uint(NT), k_s, q_s, v_s, g_s, b_s, y_s);
    """#
