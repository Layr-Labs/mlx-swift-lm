# NAX per-chip kernel enablement proof system

Last updated: 2026-12-16

Neural Accelerator (NAX / M5 tensor-unit) kernels are selected by the parent
gates from hardware availability (`GPU.gemma4ExpertQMMDiagnostics().naxAvailable`),
shape and a kernel's own kill switch. That says the GPU exposes tensor units; it
does not say a particular kernel was qualified on this chip.

`NAXKernelEnablement` adds the per-chip proof gate. It is **default off**.

## Rollback and enforcement switch

| variable | default | effect |
|---|---|---|
| `DARKBLOOM_NAX_CHIP_ENABLEMENT` | unset (off) | Only the exact value `1` enforces the proof ledger. Off keeps every parent predicate byte for byte: no GPU query, no ledger read, no proof check. |
| `DARKBLOOM_NAX_PROOF_LEDGER` | unset | Path to the JSON proof ledger read once when enforcement is on. Missing, unreadable, malformed or wrong-schema ledgers provide no proofs, so every NAX kernel falls back to its parent path. |

With enforcement on, every gated NAX dispatch site requires a qualified proof
record for this exact GPU architecture (`applegpu_g17d`, not merely "M5") and
this exact macOS major. Unknown architecture strings, another variant or
generation of the same family, another OS major, another kernel, an uncovered
model type and invalid/duplicate records all fall back to the parent path. The
existing kernel kill switches still work as before; the ledger can only add a
requirement, never enable a kernel the parent gate disabled.

Turning the switch back off (`unset` or any value other than `1`) is the exact
rollback to the parent dispatch.

## Gated kernel families

The registry (`NAXKernel`) covers each NAX dispatch family:

| kernel id | model scope | parent path | parent default |
|---|---|---|---|
| `qwen4_moe_prefill_nax_gateup` | `qwen4_moe`, `qwen4_moe_text` | MLX sorted gather QMM | on where NAX |
| `qwen4_hc_prefill_nax` | `qwen4_moe`, `qwen4_moe_text` | canonical prefill mixer | on where NAX |
| `qwen4_qsa_nax` | `qwen4_moe`, `qwen4_moe_text` | legacy sparse attention | on where NAX |
| `qwen4_qsa_indexer_nax` | `qwen4_moe`, `qwen4_moe_text` | legacy MMA indexer | on where NAX |
| `gemma4_row_mapped_nax` | `gemma4`, `gemma4_text` | MLX gather QMM | on where NAX |
| `glm5_next_nax` | `glm5_next`, `glm5_next_text` | MLX non-NAX GLM5 kernels | on where NAX |
| `modelopt_dense_linear_nax` | `nemotron_h`, `glm5_next`, `muse_glimmer` | MLX graph path | on where NAX |
| `modelopt_nvfp4_experts_nax` | `nemotron_h`, `glm5_next`, `muse_glimmer` | MLX sorted gather and scaledCast | on where NAX |
| `mimo_v26_nax_gather` | `mimo_v2_flash`, `mimo_v26` | MLX gatherQuantizedMM | off opt-in |
| `mimo_v26_nax_gate_up` | `mimo_v2_flash`, `mimo_v26` | MLX gate/up projection | off opt-in |
| `mimo_v26_nax_attention` | `mimo_v2_flash`, `mimo_v26` | MLX Steel SDPA | off opt-in |
| `nemotron_super_ssd_chunked_nax` | `nemotron_h`, `nemotron_super` | generic SSD chunked layout | on where NAX |

Each gated site calls `NAXKernelEnablement.provenForHost(.kernel)` alongside its
existing predicate. Every other model and chip runs the parent path unchanged.

## Ledger format

Schema version 1 (`DARKBLOOM_NAX_PROOF_LEDGER`):

```json
{
  "schema": 1,
  "records": [
    {
      "kernel": "qwen4_qsa_nax",
      "chip": "applegpu_g17d",
      "osMajor": 27,
      "modelTypes": ["qwen4_moe"],
      "verdict": "qualified",
      "deviceTestCommand": "xcodebuild test -scheme mlx-swift-lm-Package -destination 'platform=macOS' -only-testing:MLXLMTests/<DeviceSuite>",
      "deviceTestResult": "pass",
      "exactness": "plain vs NAX tokens equal on 4 cases; first divergence none",
      "receiptSHA256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    }
  ]
}
```

Validation requires:

- known `kernel` and known `applegpu_gNN<variant>` `chip`;
- `osMajor` in 14...99;
- non-empty unique `modelTypes` inside the kernel's model scope;
- `verdict == "qualified"` and `deviceTestResult == "pass"`;
- non-empty `deviceTestCommand` and `exactness`;
- `receiptSHA256` is 64 lowercase hex characters;
- no duplicate `(kernel, chip, osMajor)` records; duplicates are dropped together.

One proof covers one `(kernel, chip, osMajor, modelTypes)` tuple. It does not
transfer to another chip variant, generation or OS major.

## Probe

`nax-proof-probe` is the CPU-safe proof/probe CLI (`Executables/nax-proof-probe`).
Its offline mode is safe on any machine and never queries the GPU:

```sh
swift build --product nax-proof-probe
.build/debug/nax-proof-probe --offline --architecture applegpu_g17d --os-major 27 --no-nax
.build/debug/nax-proof-probe --ledger /path/ledger.json --validate-ledger
.build/debug/nax-proof-probe --offline --architecture applegpu_g17d --os-major 27 --template
```

- Default run reads the live GPU architecture, macOS major and NAX availability
  and prints a JSON report for every registered kernel: outcome
  (`enabledByProof`, `parentDefault`, `parentFallback`), reason, proof found,
  switches and parent path.
- `--require-proof` exits 1 unless enforcement is on, the chip is known and
  every registered kernel has a valid proof for this chip and OS major. Use it
  as the qualification gate on an assigned T3-HW lane.
- `--template` prints an unqualified ledger skeleton for the host chip. Its
  records are intentionally rejected until the hardware lane fills in real
  device test commands, results, exactness evidence, receipt hashes and
  `verdict: qualified`.
- `--validate-ledger` reports invalid records and exits 1 when anything fails.

Hardware proof runs (device test suites and live probes on an M5) belong to an
assigned T3-HW lane. Static/offline probe output and unit tests run without a
GPU lane; hardware receipts are labelled UNRUN until that lane runs them.
