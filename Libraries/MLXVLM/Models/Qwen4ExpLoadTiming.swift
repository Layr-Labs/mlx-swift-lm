// Copyright © 2026 Eigen Labs / Darkbloom.

import MLXLLM
import MLXLMCommon

extension Qwen4Exp: LoadTimeKernelTiming {
    public var timesKernelsAtLoad: Bool { languageModel.timesKernelsAtLoad }
}
