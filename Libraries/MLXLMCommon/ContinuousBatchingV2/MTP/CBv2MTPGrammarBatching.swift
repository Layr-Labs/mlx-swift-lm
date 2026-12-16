// Copyright © 2026 Eigen Labs.

import MLX

struct CBv2BatchedConstrainedVerification {
    let tokens: MLXArray
    let maskFailures: [[String?]]
}

/// A step sampler that can draw every column of a grammar-aware MTP
/// verification window before one host readback. `CBv2DefaultSampler` adopts
/// it; any other sampler keeps the serial per-column walk.
protocol CBv2BatchedConstrainedMTPSampler: CBv2StepSampler {
    func mtpBatchedConstrainedColumns(
        logits: MLXArray, rows: [CBv2SamplerRow], sourceRows: [Int], drafts: [Int], depth: Int,
        limit: Int, stepIndex: Int
    ) -> CBv2BatchedConstrainedVerification?
    func confirmBatchedConstrainedColumns(
        _ tokens: [Int], requestIDs: [CBv2RequestID], maskFailures: [String?])
}

extension CBv2DefaultSampler: CBv2BatchedConstrainedMTPSampler {}
