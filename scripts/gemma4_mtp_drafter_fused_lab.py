#!/usr/bin/env python3
"""Synthetic lab parity and timing for Gemma 4's fused MTP drafter path.

This mirrors the four dense shared-KV layers of Gemma 4's MTP assistant
drafter (hidden 256, heads 4, sliding head_dim 256 on three layers and full
head_dim 512 on one, shared KV length 512). The parent path runs the unfused
norm chains; the fused path runs `Gemma4FusedNorms`'s dense attentionTail and
feedforwardTail(next) Metal kernels through the same order as
`Gemma4MTPDrafterFused`. Attention, MLP, weights and shared KV are identical
between the two paths.

This is a synthetic lab harness, not the Swift model or an M5 measurement. It
reports bit parity and Python wall time for one synthetic draft step; graph
construction is on the host and is included in the timing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass

import mlx.core as mx


HIDDEN = 256
INTERMEDIATE = 2048
HEADS = 4
KV_HEADS = 1
KV_LENGTH = 512
EPS = 1e-6
LAYER_TYPES = ("sliding_attention", "sliding_attention", "sliding_attention", "full_attention")
HEAD_DIMS = tuple(512 if kind == "full_attention" else 256 for kind in LAYER_TYPES)


def prologue_source() -> str:
    return """
        constexpr int N_READS = 4;
        constexpr int SIMD_SIZE = 32;
        const uint gid = threadgroup_position_in_grid.x;
        const uint lid = thread_position_in_threadgroup.x;
        const uint simd_lane_id = thread_index_in_simdgroup;
        const uint simd_group_id = simdgroup_index_in_threadgroup;
        const uint axis_size = D;
        threadgroup float local_inv_mean[1];
        threadgroup float local_sums[SIMD_SIZE];
        const size_t row = gid * size_t(axis_size);
        const uint base = lid * N_READS;
        const bool full = base + N_READS <= axis_size;
        float acc = 0;
"""


def reduce_source(into: str) -> str:
    return f"""
          acc = simd_sum(acc);
          if (simd_group_id == 0) {{ local_sums[simd_lane_id] = 0; }}
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (simd_lane_id == 0) {{ local_sums[simd_group_id] = acc; }}
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (simd_group_id == 0) {{
            acc = simd_sum(local_sums[simd_lane_id]);
            if (simd_lane_id == 0) {{
              local_inv_mean[0] = (MEAN_FORM == 1
                ? metal::precise::rsqrt(metal::fma(acc, 1.0f / axis_size, eps[0]))
                : metal::precise::rsqrt(acc / axis_size + eps[0]));
            }}
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const float {into} = local_inv_mean[0];
          threadgroup_barrier(mem_flags::mem_threadgroup);
"""


def squares_source(values: str) -> str:
    return f"""
          acc = 0;
          for (int i = 0; i < N_READS; i++) {{ acc += {values}[i] * {values}[i]; }}
"""


def load_source(name: str, into: str) -> str:
    return f"""
          float {into}[N_READS];
          for (int i = 0; i < N_READS; i++) {{
            {into}[i] = (full || base + i < axis_size)
              ? static_cast<float>({name}[row + base + i]) : 0;
          }}
"""


def attention_tail_source() -> str:
    return (
        prologue_source()
        + load_source("attn", "av")
        + squares_source("av")
        + reduce_source("inv_a")
        + """
          float hv[N_READS];
          for (int i = 0; i < N_READS; i++) {
            if (full || base + i < axis_size) {
              const T post = wpa[base + i] * static_cast<T>(av[i] * inv_a);
              const T sum = res[row + base + i] + post;
              h[row + base + i] = sum;
              hv[i] = sum;
            } else {
              hv[i] = 0;
            }
          }
"""
        + squares_source("hv")
        + reduce_source("inv_h")
        + """
          for (int i = 0; i < N_READS; i++) {
            if (full || base + i < axis_size) {
              n1[row + base + i] = w1[base + i] * static_cast<T>(hv[i] * inv_h);
            }
          }
"""
    )


def feedforward_tail_dense_next_source() -> str:
    return (
        prologue_source()
        + load_source("dense", "dv")
        + """
          float sv[N_READS];
          for (int i = 0; i < N_READS; i++) { sv[i] = dv[i]; }
"""
        + squares_source("sv")
        + reduce_source("inv_s")
        + """
          float ov[N_READS];
          for (int i = 0; i < N_READS; i++) {
            if (full || base + i < axis_size) {
              const T post = wp[base + i] * static_cast<T>(sv[i] * inv_s);
              const T sum = res[row + base + i] + post;
              const T scaled = sum * ls[0];
              out[row + base + i] = scaled;
              ov[i] = scaled;
            } else {
              ov[i] = 0;
            }
          }
"""
        + squares_source("ov")
        + reduce_source("inv_o")
        + """
          for (int i = 0; i < N_READS; i++) {
            if (full || base + i < axis_size) {
              nn[row + base + i] = wn[base + i] * static_cast<T>(ov[i] * inv_o);
            }
          }
"""
    )


ATTENTION_TAIL_ONE = mx.fast.metal_kernel(
    name="lab_gemma4_attention_tail_dense",
    input_names=["attn", "res", "wpa", "w1", "eps"],
    output_names=["h", "n1"],
    source=attention_tail_source(),
)
FF_TAIL_DENSE_NEXT = mx.fast.metal_kernel(
    name="lab_gemma4_feedforward_tail_dense_next",
    input_names=["dense", "res", "wp", "ls", "wn", "eps"],
    output_names=["out", "nn"],
    source=feedforward_tail_dense_next_source(),
)


def threads(width: int) -> int:
    return 32 * (((width + 3) // 4 + 31) // 32)


def run_attention_tail(mx_dtype, attn, residual, post_attn, pre_ff, eps, form):
    width = attn.shape[-1]
    rows = attn.size // width
    flat = [rows, width]
    outputs = ATTENTION_TAIL_ONE(
        inputs=[attn.reshape(flat), residual.reshape(flat), post_attn, pre_ff, mx.array([eps], dtype=mx.float32)],
        template=[("T", mx_dtype), ("D", width), ("MEAN_FORM", form)],
        grid=(rows * threads(width), 1, 1),
        threadgroup=(threads(width), 1, 1),
        output_shapes=[flat, flat],
        output_dtypes=[mx_dtype, mx_dtype],
    )
    return outputs[0].reshape(attn.shape), outputs[1].reshape(attn.shape)


def run_feedforward_tail_next(mx_dtype, dense, residual, post, scalar, next_norm, eps, form):
    width = dense.shape[-1]
    rows = dense.size // width
    flat = [rows, width]
    outputs = FF_TAIL_DENSE_NEXT(
        inputs=[
            dense.reshape(flat), residual.reshape(flat), post,
            mx.array(scalar, dtype=mx_dtype).reshape(1), next_norm,
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T", mx_dtype), ("D", width), ("MEAN_FORM", form)],
        grid=(rows * threads(width), 1, 1),
        threadgroup=(threads(width), 1, 1),
        output_shapes=[flat, flat],
        output_dtypes=[mx_dtype, mx_dtype],
    )
    return outputs[0].reshape(dense.shape), outputs[1].reshape(dense.shape)


def rms(x, weight, eps=EPS):
    return mx.fast.rms_norm(x, weight, eps)


def gelu_product(x):
    return 0.5 * x * (1.0 + mx.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


@dataclass
class Layer:
    kind: str
    head_dim: int
    q_weight: mx.array
    q_norm: mx.array
    o_weight: mx.array
    input_norm: mx.array
    post_attn_norm: mx.array
    pre_ff_norm: mx.array
    post_ff_norm: mx.array
    layer_scalar: float
    gate_weight: mx.array
    up_weight: mx.array
    down_weight: mx.array
    shared_k: mx.array
    shared_v: mx.array


@dataclass
class Drafter:
    layers: list[Layer]
    final_norm: mx.array


def make_drafter(dtype, batch: int, width: int, seed_base: int = 1000) -> Drafter:
    key = mx.random.key(seed_base)
    def randn(shape, scale=1.0):
        nonlocal key
        key, sub = mx.random.split(key)
        return (mx.random.normal(shape, key=sub) * scale).astype(dtype)

    layers = []
    for index, (kind, head_dim) in enumerate(zip(LAYER_TYPES, HEAD_DIMS)):
        layers.append(
            Layer(
                kind=kind,
                head_dim=head_dim,
                q_weight=randn((HEADS * head_dim, width), 0.02),
                q_norm=(randn((head_dim,), 0.02) + 1.0).astype(dtype),
                o_weight=randn((width, HEADS * head_dim), 0.02),
                input_norm=(randn((width,), 0.02) + 1.0).astype(dtype),
                post_attn_norm=(randn((width,), 0.02) + 1.0).astype(dtype),
                pre_ff_norm=(randn((width,), 0.02) + 1.0).astype(dtype),
                post_ff_norm=(randn((width,), 0.02) + 1.0).astype(dtype),
                layer_scalar=0.5 + 0.01 * index,
                gate_weight=randn((INTERMEDIATE, width), 0.02),
                up_weight=randn((INTERMEDIATE, width), 0.02),
                down_weight=randn((width, INTERMEDIATE), 0.02),
                shared_k=randn((batch, KV_HEADS, KV_LENGTH, head_dim), 0.2),
                shared_v=randn((batch, KV_HEADS, KV_LENGTH, head_dim), 0.2),
            )
        )
    return Drafter(layers=layers, final_norm=(randn((width,), 0.02) + 1.0).astype(dtype))


def apply_rope(q, offset: int):
    # Only the attention input differs from the parent when it must; both
    # paths call this same function.
    dims = q.shape[-1]
    half = dims // 2
    positions = mx.arange(offset, offset + 1, dtype=mx.float32)
    freqs = mx.power(mx.array(10000.0, dtype=mx.float32), mx.arange(0, half, dtype=mx.float32) * (-2.0 / dims))
    angles = positions[:, None] * freqs[None, :]
    cos = mx.cos(angles).astype(q.dtype)
    sin = mx.sin(angles).astype(q.dtype)
    cos = mx.concatenate([cos, cos], axis=-1)[None, None, :, :]
    sin = mx.concatenate([sin, sin], axis=-1)[None, None, :, :]
    first = q[..., :half]
    second = q[..., half:]
    rotated = mx.concatenate([-second, first], axis=-1)
    return q * cos + rotated * sin


def attention(layer: Layer, h_norm, offset: int):
    b, length, _ = h_norm.shape
    q = h_norm @ layer.q_weight.T
    q = q.reshape(b, length, HEADS, layer.head_dim)
    q = rms(q, layer.q_norm)
    q = q.transpose(0, 2, 1, 3)
    q = apply_rope(q, offset)
    out = mx.fast.scaled_dot_product_attention(
        q, layer.shared_k, layer.shared_v, scale=1.0)
    out = out.transpose(0, 2, 1, 3).reshape(b, length, HEADS * layer.head_dim)
    return out @ layer.o_weight.T


def mlp(layer: Layer, normed):
    gate = normed @ layer.gate_weight.T
    up = normed @ layer.up_weight.T
    return (gelu_product(gate) * up) @ layer.down_weight.T


def parent_forward(drafter: Drafter, projected, offset: int):
    h = projected
    for layer in drafter.layers:
        h_norm = rms(h, layer.input_norm)
        attn = attention(layer, h_norm, offset)
        residual = h + rms(attn, layer.post_attn_norm)
        dense = mlp(layer, rms(residual, layer.pre_ff_norm))
        h = (residual + rms(dense, layer.post_ff_norm)) * layer.layer_scalar
    return rms(h, drafter.final_norm)


def fused_forward(drafter: Drafter, projected, offset: int, form: int = 0):
    dtype = projected.dtype
    h = projected
    pending = None
    for index, layer in enumerate(drafter.layers):
        h_norm = pending if pending is not None else rms(h, layer.input_norm)
        attn = attention(layer, h_norm, offset)
        residual, normed = run_attention_tail(
            dtype, attn, h, layer.post_attn_norm, layer.pre_ff_norm, EPS, form)
        dense = mlp(layer, normed)
        next_norm = (
            drafter.layers[index + 1].input_norm
            if index + 1 < len(drafter.layers)
            else drafter.final_norm
        )
        h, pending = run_feedforward_tail_next(
            dtype, dense, residual, layer.post_ff_norm, layer.layer_scalar,
            next_norm, EPS, form)
    return pending


def bytes_of(x):
    mx.eval(x)
    return bytes(x)


def parity_cases(dtype, batch: int, width: int, form: int = 0):
    drafter = make_drafter(dtype, batch, width, seed_base=4000 + batch)
    key = mx.random.key(9000 + batch)
    projected = mx.random.normal((batch, 1, width), key=key).astype(dtype)
    offset = 17
    ref = parent_forward(drafter, projected, offset)
    got = fused_forward(drafter, projected, offset, form)
    return bytes_of(ref) == bytes_of(got), bytes_of(ref), bytes_of(got)


def timed_step(fn, drafter, projected, offset, form=None):
    start = time.perf_counter_ns()
    if form is None:
        out = fn(drafter, projected, offset)
    else:
        out = fn(drafter, projected, offset, form)
    mx.eval(out)
    return (time.perf_counter_ns() - start) / 1e6


def bench_abba(dtype, batch: int, width: int, iters: int, warmup: int = 5):
    drafter = make_drafter(dtype, batch, width, seed_base=5000 + batch)
    key = mx.random.key(9100 + batch)
    projected = mx.random.normal((batch, 1, width), key=key).astype(dtype)
    for _ in range(warmup):
        timed_step(parent_forward, drafter, projected, 17)
        timed_step(fused_forward, drafter, projected, 17, 0)
    samples = {"parent": [], "fused": []}
    orders = [("parent", "fused"), ("fused", "parent")]
    for index in range(iters):
        order = orders[index % 2]
        for name in order:
            if name == "parent":
                samples[name].append(timed_step(parent_forward, drafter, projected, 17))
            else:
                samples[name].append(timed_step(fused_forward, drafter, projected, 17, 0))
    return {
        "parent_ms": statistics.median(samples["parent"]),
        "fused_ms": statistics.median(samples["fused"]),
        "speedup": statistics.median(samples["parent"]) / statistics.median(samples["fused"]),
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--json-out")
    args = parser.parse_args()

    dtypes = [("float32", mx.float32), ("float16", mx.float16), ("bfloat16", mx.bfloat16)]
    batches = [1, 2, 4]
    total = 0
    matched = 0
    parity = []
    for dtype_name, dtype in dtypes:
        for batch in batches:
            ok, ref, got = parity_cases(dtype, batch, HIDDEN)
            total += 1
            matched += int(ok)
            parity.append({"dtype": dtype_name, "batch": batch, "width": HIDDEN, "exact": ok})
            if not ok:
                print(f"PARITY MISMATCH dtype={dtype_name} batch={batch} ref={ref[:16].hex()} got={got[:16].hex()}")
    print(f"PARITY {matched}/{total}")

    result = {
        "kind": "synthetic-python-lab",
        "width": HIDDEN,
        "intermediate": INTERMEDIATE,
        "heads": HEADS,
        "kv_heads": KV_HEADS,
        "kv_length": KV_LENGTH,
        "layer_types": list(LAYER_TYPES),
        "head_dims": list(HEAD_DIMS),
        "parity": parity,
        "parity_matched": matched,
        "parity_total": total,
        "norm_chain_ops_parent": 29,
        "norm_chain_ops_fused": 8,
        "norm_chain_ops_saved": 21,
    }
    if not args.skip_bench and matched == total:
        timing = {}
        for dtype_name, dtype in dtypes:
            batched = {}
            for batch in batches:
                batched[str(batch)] = bench_abba(dtype, batch, HIDDEN, args.iters)
                print(
                    f"BENCH dtype={dtype_name} batch={batch} parent={batched[str(batch)]['parent_ms']:.3f}ms "
                    f"fused={batched[str(batch)]['fused_ms']:.3f}ms speedup={batched[str(batch)]['speedup']:.3f}x"
                )
            timing[dtype_name] = batched
        result["timing"] = timing
    if args.json_out:
        with open(args.json_out, "w") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")
    print("RESULT " + json.dumps({k: v for k, v in result.items() if k not in ("parity", "timing")}))


if __name__ == "__main__":
    main()
