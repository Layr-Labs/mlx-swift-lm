### Preserve cluster histories, numerical paths and media ownership

- Keep per-request Qwen, Gemma, Nemotron and GPT-OSS batch histories independent,
  preserve singleton projection/expert arithmetic, and retain complete MiMo
  paged histories through rollback and supported transfer seams.
- Preserve FP32 Qwen expert partials across tensor collectives and expose
  independent tensor batch positions with explicit per-row arithmetic ownership.
- Prepare Qwen image/video inputs through the actual processor and expose
  request-owned vision/MRoPE interfaces. The optional encoded cluster carrier
  fails closed on ordinary local engines; native readiness remains authoritative.
- Bind captured logprob metadata to ordered generation events so producer-ahead
  execution cannot drain future metadata into an earlier stream frame.
- Keep registered geometry and admission regressions meaningful on CI without
  requiring full model-sized allocations, and pin the matching native Swift
  arithmetic changes for standalone SDK builds.
- Tiny fixtures and CPU/module checks do not qualify a complete model, RDMA,
  automatic topology, every supported modality or production throughput. Native
  capture support, tool/JSON constraints, MTP owner integration and full-artifact
  tensor qualification remain separate gates.
- Preserve request-owned Qwen tensor MTP assistant histories in charged paged
  storage, with bounded capture, restore, transactional rollback and retirement.
- Bound the inline Qwen assistant's trusted-history flushes to evaluated blocks
  (`historyFlushRows`), so a first draft never builds a whole-history rectangle
  and an ordinary decode stretch cannot keep one root per committed token.
- Under `Qwen35BatchDecodeScope.verifyRows`, a batched target-verify rectangle
  projects every row as its own single-request window: one `[B·S, H]` quantized
  product changes kernel and reduction order once B·S reaches the device's vector
  limit, which let concurrent speculative requests emit different near-tie tokens.
- Let those verify rows share a quantized call while their combined vector count
  stays below MLX's vector-kernel limit for the device (`Qwen35QuantizedVectorLimit`,
  which mirrors `get_qmv_batch_limit`): below it each vector's arithmetic does not
  depend on how many vectors share the call, so the rows keep their single-request
  results with fewer launches (qmv_wide reads the weights once per tile of up to five
  vectors). CPU work, other quantizers, overridden forwards and the 64/128-wide quad
  kernel keep one call per row.
- Where it measured faster and byte-equal, project a cohort's verify rows with one
  four-bit kernel (`Qwen35WideQuantizedKernel`, a port of `qmv_wide_impl` that keeps
  each vector's lanes, sub-chunk sums and shuffle ladder) instead of MLX's calls: up
  to eight vectors share a weight read instead of five. The layout follows the GPU
  family (`Qwen35WideQuantizedKernel.layout`): one output row per thread on Apple
  family 17 (M5 Max); two per thread for float32 inputs on family 15 (M3 Ultra), whose
  bfloat16 projections keep MLX's calls; other families keep MLX's calls.
- Pack a Qwen 3.5 sparse block's shared-expert float32 partial behind its expert
  rows in one tensor collective (`Qwen35TensorParallelSwitchLinear.carrying`) when
  the shared expert's down projection is a `Qwen35TensorParallelPackedPartial`;
  every value is unchanged and other models keep their path.
- Under a batched decode or verify scope, run each row's router, shared expert and
  selected experts as that row's own call computes them and sum every row's packed
  float32 partials in one collective (`withoutCollective`, `sum`) instead of one
  per row. Each element is still summed on its own, so every rounded value equals
  the row's own call.
- Let a CBv2 forward submit its decoder layers in strides
  (`Qwen35LayerSubmission.stride`, task-local, 0 by default): `asyncEval` on the
  hidden rows lets the GPU and a tensor rank's collectives run the layers already
  built while the host builds the rest. Evaluation order only.
- Remove the Qwen tensor shards' own attention page pool (`PagedAttentionKVPool`,
  `PagedAttentionKVCache`), its in-place decode kernel (`PagedAttentionDecode`) and
  the `KVCacheStepAttending` seam of `attentionWithCacheUpdate`: the cluster's
  tensor shards keep keys and values in the continuous-batching paged host.
- Share the live/checkpoint KV precision selection (`PagedKVQuantizationSelection`,
  `PagedKVQuantizationPolicy`), the segmented serving pool builder
  (`PagedKVBackend.segmented`) and the kernel preflight core (`PagedKernelSmokePlan`)
  in MLXLMCommon, so every owner builds a paged pool one way; owners that drive
  their own steps check refused writes, finish and discard each step through
  `PagedKVBackend` as `EngineV2` does. Engine behavior and pool configurations are
  unchanged.
- Multiply any number of vectors by an affine 2/4/8-bit weight with one fixed
  arithmetic (`AffineQuantizedVectors`): every vector gets the bits it gets alone,
  whatever the call's vector count, position or kernel layout, and the arithmetic
  is a function of the GPU family and weight packing only. A scoped Qwen 3.5
  decode step or verify window (`Qwen35BatchDecodeScope.exactVectors`) routes its
  affine projections through it, so a verify window's position equals the plain
  step that computes the same token. Decode-shaped forwards also fuse launches
  without changing any value (`ResidualRMSNorm`, the Gated DeltaNet convolution
  step and q/k normalization, SwiGLU and the attention output gate), each enabled
  only on GPU families measured byte-equal to the unfused operations. A residual
  stream narrower than its norms (the Prism/Bonsai packed embedding's FP16 rows
  under FP32 norms and projections) keeps the unfused sum that promotes it, so it
  stays FP32 exactly as in the unfused forward.
- Let one `AffineQuantizedVectors` weight read serve up to 32 vectors
  (`Layout.maximumVectorsPerTile`): on the M3 Ultra and M5 Max families a call
  of six to eight vectors takes one tile of eight and a call of nine or more
  takes tiles of sixteen, so a batched verify cohort or batched draft step reads
  each weight once or twice instead of up to eight times. A last tile past the
  call's end skips its missing vectors. Every vector keeps the bits it gets
  alone; a layout decides only which threads compute it and how often the
  weights are read. Constant-trip loops are unrolled and helpers inlined.
- Draft steps 2..depth of a tensor cohort run every row through one assistant
  forward (`Qwen35MTP.draftHiddens`, `Qwen35MTPDraftRows`) whose projections use
  `AffineQuantizedVectors` with one vector per row; each row's attention reads
  its own pages, so every row proposes what it proposes alone. Standalone
  drafting (`draftStep`, `draftHidden`) is unchanged.
- A Gemma 4 tensor-parallel rank's registered prompt chunk computes every
  token's expert rows in one shared dispatch per projection
  (`SwitchGLU.expertRowsByRow`) instead of one expert forward per token, then
  sums them in the same single collective. Every row's bytes are unchanged.
  On two M5 Ultras over JACCL, prefill of a 9,651-token prompt went from 569
  to 1,066 tok/s with identical tokens.
- A Gemma 4 tensor-parallel rank can run a registered prompt chunk's work after
  attention in row parts (`Gemma4TensorParallelPromptParts.parts`, 1 by
  default): every part's attention sum and feed-forward collective is issued as
  soon as it is built, so one part's sum crosses the link while the next part
  computes. The attention core still runs the whole chunk. The parts are
  bit-identical to the whole chunk on the GPU for two ranks while every op after
  attention computes each row alone (today's kernels do); not on the CPU backend
  (RMSNorm's fallback), not with more than two ranks (the collective's sum order
  depends on its size), and nothing enforces it, so it stays off. On two M5
  Ultras, 4 parts measured best: 9,651-token prefill 1,064 -> 1,196-1,208 tok/s
  (+13 %), identical tokens.
- `Qwen35PromptWavefront.prefillWithHidden` returns, beside `prefill`'s
  outputs, each prompt chunk's last decoder layer rows (before the final norm)
  from the same graph, so an assisted tensor-parallel lane can merge prompt
  frames and still give its assistant every frame's rows. `prefill` builds the
  same operations as before.
- Each Gated DeltaNet decode forward checks that its four input projections
  are still frozen from those projections and the layer's own frozen keys
  only, instead of walking the layer's whole module tree. Outputs and freezing
  behaviour are unchanged. A cleanup: a Qwen 3.8 27B tensor-parallel step is
  under 1 % faster (the removed host work mostly overlapped GPU time).
