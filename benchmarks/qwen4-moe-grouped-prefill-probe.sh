#!/usr/bin/env bash
# Hardware lane runner for the W2-72 grouped MoE prefill probes.
#
# Run only with an assigned T3-HW lane on the qualified GPU host; it executes
# the GPU device tests in Qwen4ExpMoEGroupedPrefillTests behind the opt-in
# DARKBLOOM_QWEN4_MOE_GROUPED_DEVICE_TESTS=1. Without a lane, leave UNRUN.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 benchmarks/qwen4-moe-grouped-prefill-probe.py
MLX_ENABLE_TF32=0 DARKBLOOM_QWEN4_MOE_GROUPED_DEVICE_TESTS=1 \
  taskpolicy -b nice -n 19 swift test --build-system native --jobs 4 \
  --disable-automatic-resolution \
  --filter 'Qwen4ExpMoEGroupedPrefillTests'
