// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLXLMCommon

/// Production wiring for the explicit default-OFF W16-02 arms
/// (`Qwen4ExpProductionArms`): exact model type (`qwen4_moe`, `qwen4_moe_text`),
/// chip (`Apple M5 Ultra`), reviewed values and prerequisites. The parent path
/// is unchanged when any gate is off.
enum Qwen4ExpProductionGates {
    static func cohortDepthOneActive(
        modelType: String?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpu: String = Qwen4ExpInexactOptIn.gpuName
    ) -> Bool {
        Qwen4ExpProductionArms.cohortDepthOneActive(
            environment: environment, modelType: modelType, gpu: gpu)
    }

    static func sparseVerifyBatchActive(
        modelType: String?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpu: String = Qwen4ExpInexactOptIn.gpuName
    ) -> Bool {
        if Qwen4ExpProductionArms.sparseVerifyBatchActive(
            environment: environment, modelType: modelType, gpu: gpu) { return true }
        guard let modelType else { return false }
        return Qwen4ExpBatchedSparseQSA.policyVerifyEnabled(
            forModelType: modelType, gpu: gpu, environment: environment)
    }

    static func sparseSelectWideActive(
        modelType: String?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpu: String = Qwen4ExpInexactOptIn.gpuName
    ) -> Bool {
        Qwen4ExpProductionArms.sparseSelectWideActive(
            environment: environment, modelType: modelType, gpu: gpu)
    }

    static func headpackVariant(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpu: String? = nil
    ) -> Int? {
        guard Qwen4ExpProductionArms.reviewedOnValue(
            key: Qwen4ExpProductionArms.headpackScoreKey,
            raw: environment[Qwen4ExpProductionArms.headpackScoreKey]) != nil
        else { return nil }
        return Qwen4ExpProductionArms.headpackVariant(
            environment: environment, gpu: gpu ?? Qwen4ExpInexactOptIn.gpuName)
    }

    static func w12eOverlayActive(
        modelType: String?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpu: String = Qwen4ExpInexactOptIn.gpuName
    ) -> Bool {
        Qwen4ExpProductionArms.w12eOverlayActive(
            environment: environment, modelType: modelType, gpu: gpu)
    }

    static func sb20DecodeActive(
        modelType: String?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpu: String = Qwen4ExpInexactOptIn.gpuName
    ) -> Bool {
        Qwen4ExpProductionArms.sb20DecodeActive(
            environment: environment, modelType: modelType, gpu: gpu)
    }

    static func qsaGQA8DepadActive(
        modelType: String?,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot,
        gpu: String = Qwen4ExpInexactOptIn.gpuName,
        architecture: String = Qwen4ExpQSAGQA8Depad.currentArchitecture
    ) -> Bool {
        Qwen4ExpProductionArms.qsaGQA8DepadActive(
            environment: environment, modelType: modelType, gpu: gpu, architecture: architecture)
    }

    /// The strict production headpack variant (used by the decode selector
    /// default); W7F profiling aliases and non-M5-Ultra chips stay off.
    static let headpackVariantInProcess: Int? = headpackVariant()
}
