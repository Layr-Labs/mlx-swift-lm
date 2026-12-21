#!/usr/bin/env python3
"""Lab parity and ABBA harness for Gemma 4 multi-row quantized projections.

This Python MLX harness mirrors the Metal source and launch geometry of
Libraries/MLXLLM/Models/Gemma4MultiRowQMV.swift. It does not import or modify
the Swift package: the product route's parity is checked by the Swift readiness
probe and Gemma4MultiRowQMVTests on the running GPU.

Usage (M3 Ultra / M5 lab, one GPU job):

  python3 scripts/gemma4_multirow_qmv_lab.py --parity --bench \\
      --mlx-header <mlx-swift>/Source/Cmlx/mlx/mlx/backend/metal/kernels/quantized.h

--mlx-header builds the parent reference qmv/qmv_fast kernel from the pinned
MLX Metal source (Apple MLX, MIT) so parity and timing are against the exact
parent route. Without it, --parity/--bench use Python MLX's quantized_matmul
as the parent; run with the pinned source before reporting product parity.
"""

import argparse
import re
import sys
import time

import numpy as np
import mlx.core as mx

HEADER = r"""
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

template <typename T, int bits>
inline float gemma4_qmv_load8(const device T* x, thread float* xt) {
  float sum = 0;
  if (bits == 4) {
    for (int i = 0; i < 8; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      xt[i] = x[i];
      xt[i + 1] = x[i + 1] / 16.0f;
      xt[i + 2] = x[i + 2] / 256.0f;
      xt[i + 3] = x[i + 3] / 4096.0f;
    }
  } else {
    for (int i = 0; i < 8; i++) {
      sum += x[i];
      xt[i] = x[i];
    }
  }
  return sum;
}

template <int bits>
inline float gemma4_qmv_dot(
    const thread float* xt, uint32_t w0, uint32_t w1,
    float scale, float bias, float sum) {
  float accum = 0;
  if (bits == 4) {
    const uint16_t h0 = uint16_t(w0 & 0xffff);
    const uint16_t h1 = uint16_t((w0 >> 16) & 0xffff);
    accum +=
        (xt[0] * (h0 & 0x000f) +
         xt[1] * (h0 & 0x00f0) +
         xt[2] * (h0 & 0x0f00) +
         xt[3] * (h0 & 0xf000));
    accum +=
        (xt[4] * (h1 & 0x000f) +
         xt[5] * (h1 & 0x00f0) +
         xt[6] * (h1 & 0x0f00) +
         xt[7] * (h1 & 0xf000));
  } else {
    accum += xt[0] * float(w0 & 0xff);
    accum += xt[1] * float((w0 >> 8) & 0xff);
    accum += xt[2] * float((w0 >> 16) & 0xff);
    accum += xt[3] * float((w0 >> 24) & 0xff);
    accum += xt[4] * float(w1 & 0xff);
    accum += xt[5] * float((w1 >> 8) & 0xff);
    accum += xt[6] * float((w1 >> 16) & 0xff);
    accum += xt[7] * float((w1 >> 24) & 0xff);
  }
  return scale * accum + sum * bias;
}
"""


def kernel_source(bits, rows_per_simdgroup, vectors_per_tile):
    threadgroup_rows = rows_per_simdgroup * 2
    lines = [f"""
  const int M = params[0];
  const int N = params[1];
  const int K = params[2];
  const int GROUP = params[3];
  const int BITS = {bits};
  const int tg_y = int(threadgroup_position_in_grid.y);
  const int tg_z = int(threadgroup_position_in_grid.z);
  const int simd_gid = int(simdgroup_index_in_threadgroup);
  const int simd_lid = int(thread_index_in_simdgroup);
  const int out_row = tg_y * {threadgroup_rows} + simd_gid * {rows_per_simdgroup};
  const int b_base = tg_z * {vectors_per_tile};
  if (out_row >= N || b_base >= M) {{ return; }}
  const int in_vec_size_w = K * BITS / 8;
  const int in_vec_size_g = K / GROUP;
  const int scale_step = GROUP / 8;
  const int bytes_per_thread_block = 8 * BITS / 8;
"""]
    for row in range(rows_per_simdgroup):
        lines.append(f"""
  const int row{row} = min(out_row + {row}, N - 1);
  const device uint8_t* wp{row} = reinterpret_cast<const device uint8_t*>(w) + size_t(row{row}) * in_vec_size_w + simd_lid * bytes_per_thread_block;
  const device T* sp{row} = scales + size_t(row{row}) * in_vec_size_g + (simd_lid / scale_step);
  const device T* bp{row} = biases + size_t(row{row}) * in_vec_size_g + (simd_lid / scale_step);
""")
    for row in range(rows_per_simdgroup):
        for vector in range(vectors_per_tile):
            lines.append(f"  float res{row}_{vector} = 0.0f;\n")
    for vector in range(vectors_per_tile):
        lines.append(
            f"  const device T* xp{vector} = x + size_t(b_base + min({vector}, max(0, min({vectors_per_tile}, M - b_base) - 1))) * K + simd_lid * 8;\n")
    lines.append("  const int blocks = K / 256;\n  for (int blk = 0; blk < blocks; blk++) {\n")
    for row in range(rows_per_simdgroup):
        lines.append(
            f"    const uint32_t w{row}_0 = reinterpret_cast<const device uint32_t*>(wp{row})[0];\n")
        if bits == 8:
            lines.append(
                f"    const uint32_t w{row}_1 = reinterpret_cast<const device uint32_t*>(wp{row})[1];\n")
        lines.append(f"    const float s{row} = sp{row}[0];\n")
        lines.append(f"    const float b{row} = bp{row}[0];\n")
    for vector in range(vectors_per_tile):
        lines.append(f"    float xt{vector}[8];\n")
        lines.append(
            f"    const float sum{vector} = gemma4_qmv_load8<T, BITS>(xp{vector}, xt{vector});\n")
        lines.append(f"    xp{vector} += 256;\n")
        for row in range(rows_per_simdgroup):
            high = "0u" if bits == 4 else f"w{row}_1"
            lines.append(
                f"    res{row}_{vector} += gemma4_qmv_dot<BITS>(xt{vector}, w{row}_0, {high}, s{row}, b{row}, sum{vector});\n")
    for row in range(rows_per_simdgroup):
        lines.append(f"    wp{row} += 256 * BITS / 8;\n")
        lines.append(f"    sp{row} += 256 / GROUP;\n")
        lines.append(f"    bp{row} += 256 / GROUP;\n")
    lines.append("  }\n")
    lines.append(f"  const int b_count = min({vectors_per_tile}, M - b_base);\n")
    for row in range(rows_per_simdgroup):
        for vector in range(vectors_per_tile):
            lines.append(f"""  {{ const float rv = simd_sum(res{row}_{vector});
    if (simd_lid == 0 && out_row + {row} < N && {vector} < b_count) {{
      y[size_t(b_base + {vector}) * N + out_row + {row}] = static_cast<T>(rv);
    }} }}
""")
    return "".join(lines)


def extract_reference_header(path):
    """Extract parent qmv/qmv_fast source from pinned quantized.h with ref_ names."""
    text_lines = open(path).read().splitlines()

    def extract(marker):
        for i, line in enumerate(text_lines):
            if line.startswith(marker):
                start = i
                j = i - 1
                while j >= 0 and (text_lines[j].startswith("template") or text_lines[j].strip().startswith("METAL_FUNC")):
                    start = j
                    j -= 1
                end = None
                for k in range(i, len(text_lines)):
                    if text_lines[k] == "}":
                        end = k
                        break
                if end is None:
                    raise RuntimeError(f"unterminated {marker}")
                return "\n".join(text_lines[start:end + 1])
        raise RuntimeError(f"pinned quantized.h lacks {marker!r}")

    parts = [
        "#define MLX_MTL_CONST static constant constexpr const",
        "MLX_MTL_CONST int SIMD_SIZE = 32;",
        extract("inline constexpr short get_affine_pack_factor("),
        extract("inline constexpr short get_bytes_per_pack("),
        extract("inline U load_vector("),
        extract("inline U load_vector_safe("),
        extract("inline U qdot("),
        extract("inline U qdot_safe("),
        extract("METAL_FUNC void qmv_fast_impl("),
        extract("METAL_FUNC void qmv_impl("),
    ]
    body = "\n\n".join(parts)
    for name in [
        "load_vector_safe", "load_vector", "qdot_safe", "qdot",
        "qmv_fast_impl", "qmv_impl", "get_affine_pack_factor",
        "get_bytes_per_pack", "SIMD_SIZE",
    ]:
        body = re.sub(r"\b" + name + r"\b", "ref_" + name, body)
    body = body.replace(
        "    const constant int& in_vec_size,\n    const constant int& out_vec_size,",
        "    const int in_vec_size,\n    const int out_vec_size,")
    return "#include <metal_simdgroup>\n#include <metal_stdlib>\nusing namespace metal;\n\n" + body


REF_BODY = r"""
  const int M = dims[0];
  const int N = dims[1];
  const int K = dims[2];
  const int tg_y = int(threadgroup_position_in_grid.y);
  const int b = int(threadgroup_position_in_grid.z);
  if (b >= M) { return; }
  const device T* xb = x + size_t(b) * K;
  device T* yb = y + size_t(b) * N;
  const device uint32_t* wp = reinterpret_cast<const device uint32_t*>(w);
  const uint simd_gid = uint(simdgroup_index_in_threadgroup);
  const uint simd_lid = uint(thread_index_in_simdgroup);
  if (FAST) {
    ref_qmv_fast_impl<T, GROUP, BITS, false>(
        wp, scales, biases, xb, yb, K, N, uint3(0, uint(tg_y), 0), simd_gid, simd_lid);
  } else {
    ref_qmv_impl<T, GROUP, BITS>(
        wp, scales, biases, xb, yb, K, N, uint3(0, uint(tg_y), 0), simd_gid, simd_lid);
  }
"""


def fast_for(bits, k):
    return (k % 512 == 0) if bits == 4 else (k % 256 == 0)


def make_reference(bits, group, dtype, k, header):
    fast = fast_for(bits, k)
    kernel = mx.fast.metal_kernel(
        name=f"gemma4_multirow_ref_b{bits}_g{group}_f{int(fast)}",
        input_names=["x", "w", "scales", "biases", "dims"],
        output_names=["y"], source=REF_BODY, header=header)

    def run(x2d, w, s, b):
        m, kk = x2d.shape
        n = w.shape[0]
        dims = mx.array([m, n, kk], dtype=mx.int32)
        return kernel(
            inputs=[x2d, w, s, b, dims],
            template=[("T", dtype), ("BITS", bits), ("GROUP", group), ("FAST", fast)],
            grid=(32, 2 * (n // 8), m), threadgroup=(32, 2, 1),
            output_shapes=[(m, n)], output_dtypes=[dtype])[0]
    return run


def make_multi(bits, group, dtype):
    rows_per_simdgroup, vectors_per_tile = (4, 2) if bits == 4 else (2, 4)
    kernel = mx.fast.metal_kernel(
        name=f"gemma4_multirow_b{bits}_g{group}",
        input_names=["x", "w", "scales", "biases", "params"],
        output_names=["y"],
        source=kernel_source(bits, rows_per_simdgroup, vectors_per_tile), header=HEADER)

    def run(x2d, w, s, b):
        m, k = x2d.shape
        n = w.shape[0]
        params = mx.array([m, n, k, group], dtype=mx.int32)
        tiles = (m + vectors_per_tile - 1) // vectors_per_tile
        return kernel(
            inputs=[x2d, w, s, b, params],
            template=[("T", dtype)],
            grid=(32, 2 * (n // (rows_per_simdgroup * 2)), tiles),
            threadgroup=(32, 2, 1),
            output_shapes=[(m, n)], output_dtypes=[dtype])[0]
    return run


def make_parent(bits, group, dtype, k, header):
    if header is None:
        def parent(x2d, w, s, b):
            m, _ = x2d.shape
            n = w.shape[0]
            x = mx.reshape(x2d, (m, 1, k))
            return mx.quantized_matmul(
                x, mx.expand_dims(w, 0), scales=mx.expand_dims(s, 0),
                biases=mx.expand_dims(b, 0), transpose=True,
                group_size=group, bits=bits)[:, 0, :]
        return parent, None
    ref_header = HEADER + "\n" + extract_reference_header(header)
    return make_reference(bits, group, dtype, k, ref_header), ref_header


def as_bytes(array):
    mx.eval(array)
    return np.array(array.view(mx.uint16)).tobytes()


def run_parity(header):
    ok = True
    cases = 0
    for bits in (4, 8):
        for group in (64, 32):
            for dtype in (mx.bfloat16, mx.float16):
                for n, k in ((4096, 2816), (704, 2816), (512, 2560), (512, 5376), (64, 256)):
                    if bits == 4 and k % 512 == 0:
                        continue
                    if bits == 8 and k % 256 != 0:
                        continue
                    mx.random.seed(3)
                    w0 = (mx.random.normal((n, k)) * 0.05).astype(dtype)
                    qw, scales, biases = mx.quantize(w0, group_size=group, bits=bits)
                    mx.eval(qw, scales, biases)
                    parent, _ = make_parent(bits, group, dtype, k, header)
                    candidate = make_multi(bits, group, dtype)
                    for m in (1, 2, 3, 4, 5, 8, 13):
                        x = (mx.random.normal((m, k)) * 0.1).astype(dtype)
                        expected = parent(x, qw, scales, biases)
                        actual = candidate(x, qw, scales, biases)
                        mx.eval(expected, actual)
                        cases += 1
                        if as_bytes(expected) != as_bytes(actual):
                            print(
                                f"MISMATCH bits={bits} group={group} dtype={dtype} "
                                f"N={n} K={k} M={m}", flush=True)
                            ok = False
    print(f"PARITY {'OK' if ok else 'FAIL'} cases={cases}", flush=True)
    return ok


def run_bench(header, rounds=8, batch=10):
    def bench_batch(fn):
        mx.synchronize()
        start = time.perf_counter()
        for _ in range(batch):
            mx.eval(fn())
        mx.synchronize()
        return (time.perf_counter() - start) * 1e3 / batch

    def abba(parent_fn, new_fn):
        parent_times, new_times = [], []
        for index in range(rounds):
            if index % 2 == 0:
                parent_times.append(bench_batch(parent_fn))
                new_times.append(bench_batch(new_fn))
            else:
                new_times.append(bench_batch(new_fn))
                parent_times.append(bench_batch(parent_fn))
        return min(parent_times), min(new_times)

    for bits, group in ((4, 64), (4, 32), (8, 64)):
        for n, k, batches in ((262144, 2816, (2, 4, 8)), (262144, 5376, (2, 4, 8))):
            mx.random.seed(5)
            w0 = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
            qw, scales, biases = mx.quantize(w0, group_size=group, bits=bits)
            mx.eval(qw, scales, biases)
            parent, _ = make_parent(bits, group, mx.bfloat16, k, header)
            candidate = make_multi(bits, group, mx.bfloat16)
            weight_mb = (qw.nbytes + scales.nbytes + biases.nbytes) / 1e6
            print(
                f"bits={bits} group={group} N={n} K={k} weightMB={weight_mb:.1f}", flush=True)
            for m in batches:
                x = (mx.random.normal((m, k)) * 0.1).astype(mx.bfloat16)
                mx.eval(x)
                parent_ms, new_ms = abba(
                    lambda: parent(x, qw, scales, biases),
                    lambda: candidate(x, qw, scales, biases))
                print(
                    f"  M={m}: parent={parent_ms:.3f} ms new={new_ms:.3f} ms "
                    f"speedup={parent_ms / new_ms:.2f}x", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlx-header", help="pinned mlx/backend/metal/kernels/quantized.h")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    if not args.parity and not args.bench:
        args.parity = args.bench = True
    mx.set_default_device(mx.gpu)
    if args.parity and not run_parity(args.mlx_header):
        sys.exit(1)
    if args.bench:
        run_bench(args.mlx_header)


if __name__ == "__main__":
    main()
