### Grammar masks in the step make way for another engine

`CBv2EngineLoopConfig.stepMasksMakeWay` (default off): while an engine of the
same process that sets `announcesRequests` has a request, MTP rounds sample
constrained rows at finalize instead of under masks built in the step
(`CBv2MTPStepGrammarSource`). Same answers; between this engine's steps the GPU
is then free for the other. `[cbv2-ways]` counts those rounds
(`step-masks-aside`).
