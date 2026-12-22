// Copyright © 2026 Eigen Labs / Darkbloom.

import MLXLMCommon

// `Qwen4ExpKernelChoice` times checked kernels against each other while a Qwen4 model prepares
// its inference state.
extension Qwen4ExpTextModel: LoadTimeKernelTiming {
    public var timesKernelsAtLoad: Bool { true }
}

extension Qwen4ExpModel: LoadTimeKernelTiming {
    public var timesKernelsAtLoad: Bool { languageModel.timesKernelsAtLoad }
}
