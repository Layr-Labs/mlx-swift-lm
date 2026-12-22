// Copyright © 2026 Eigen Labs / Darkbloom.

import MLXLMCommon

// `Qwen4ExpKernelChoice` times checked kernels against each other while a Qwen4 model prepares
// its inference state.
extension Qwen4ExpTextModel: LoadTimeKernelTiming {
    /// False where `Qwen4ExpKernelTable` settles every choice, as on an M5 Ultra.
    public var timesKernelsAtLoad: Bool { Qwen4ExpKernelTable.timesAtLoad }
}

extension Qwen4ExpModel: LoadTimeKernelTiming {
    public var timesKernelsAtLoad: Bool { languageModel.timesKernelsAtLoad }
}
