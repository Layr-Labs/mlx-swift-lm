### GPT-OSS 120B fused gate-up and compiled expert decode

- Extended `GPTOSSModel` fused `gate_up` projection (`useFusedGateUp`) and opt-in compiled expert decode (`GPTOSSCompiledExpertsPolicy.eligible`) from 32-expert `gpt-oss-20b` only to include 128-expert `gpt-oss-120b` (`hiddenSize=2880`, `intermediateSize=2880`, `topK=4`).
