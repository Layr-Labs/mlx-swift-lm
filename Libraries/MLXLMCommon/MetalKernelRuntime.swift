import Foundation
import MLX
import MLXFast

/// Process-level switch helpers for the Qwen4 Metal kernel cache. The switch
/// is default off and requires an explicit on word, a qualified model type
/// (`qwen4_moe`, `qwen4_moe_text`) and an M5-family GPU.
package enum Qwen4MetalKernelCache {
    package static let environmentKey = MetalKernelCacheGate.environmentKey

    package static func isRequested(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        MetalKernelCacheGate.isRequested(environment: environment)
    }

    package static func enabled(
        modelType: String,
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard MetalKernelCacheGate.requests(environment: environment, modelType: modelType) else {
            return false
        }
        return MetalKernelCacheGate.qualifiedGPUs.contains(Qwen4ExpInexactOptIn.gpuName)
    }

    package static func applies(
        modelType: String, gpu: String, environment: [String: String]
    ) -> Bool {
        MetalKernelCacheGate.applies(modelType: modelType, gpu: gpu, environment: environment)
    }

    /// For Qwen4-only kernel dispatches (`Qwen4ExpDecodePV`) that are already
    /// reached only under the model-type gate: requests the switch and the
    /// M5 GPU gate without touching the Metal device when the switch is off.
    package static let requestedOnQualifiedGPUInProcess: Bool = {
        guard MetalKernelCacheGate.isRequested(environment: Qwen4ExpEnvironment.snapshot) else {
            return false
        }
        return MetalKernelCacheGate.qualifiedGPUs.contains(Qwen4ExpInexactOptIn.gpuName)
    }()
}

/// Shared bounded cache of compiled custom Metal kernels and prepared launch
/// configurations. With the switch off callers keep their parent path and
/// never reach this runtime.
package final class MetalKernelRuntime: @unchecked Sendable {
    package static let shared = MetalKernelRuntime()

    package struct Handle: @unchecked Sendable {
        package let kernel: MLXFast.MLXFastKernel
        package let identity: MetalKernelIdentity
    }

    private let kernelCache: MetalKernelCompileCache<MetalKernelIdentity, Handle>
    private let launchCache:
        MetalKernelCompileCache<
            MetalKernelLaunchKey, MLXFast.MLXFastKernel.Launch
        >

    package init(kernelCapacity: Int = 64, launchCapacity: Int = 512) {
        self.kernelCache = MetalKernelCompileCache(capacity: kernelCapacity)
        self.launchCache = MetalKernelCompileCache(capacity: launchCapacity)
    }

    package var kernelStats: MetalKernelCacheStats { kernelCache.statsSnapshot }
    package var launchStats: MetalKernelCacheStats { launchCache.statsSnapshot }

    package func kernel(
        identity: MetalKernelIdentity,
        build: () -> MLXFast.MLXFastKernel
    ) -> Handle {
        kernelCache.value(for: identity) {
            Handle(kernel: build(), identity: identity)
        }
    }

    package func apply(
        _ handle: Handle,
        inputs: [MLXArray],
        template: [(String, any KernelTemplateArg)]? = nil,
        grid: (Int, Int, Int),
        threadGroup: (Int, Int, Int),
        outputShapes: [[Int]],
        outputDTypes: [DType],
        initValue: Float? = nil,
        verbose: Bool = false,
        stream: StreamOrDevice = .default
    ) -> [MLXArray] {
        let key = MetalKernelLaunchKey(
            kernel: handle.identity,
            template: Self.canonicalTemplate(template),
            grid: [grid.0, grid.1, grid.2],
            threadGroup: [threadGroup.0, threadGroup.1, threadGroup.2],
            outputShapes: outputShapes,
            outputDTypes: outputDTypes.map(Self.canonicalDType),
            initValue: initValue,
            verbose: verbose)
        let launch = launchCache.value(for: key) {
            handle.kernel.prepare(
                template: template, grid: grid, threadGroup: threadGroup,
                outputShapes: outputShapes, outputDTypes: outputDTypes,
                initValue: initValue, verbose: verbose)
        }
        return launch(inputs, stream: stream)
    }

    package func summaryLine() -> String {
        "cache " + kernelStats.receiptFields("kernel") + " "
            + launchStats.receiptFields("launch")
    }

    private static func canonicalTemplate(
        _ template: [(String, any KernelTemplateArg)]?
    ) -> [MetalKernelTemplateEntry] {
        guard let template else { return [] }
        return template.map { name, argument in
            if let value = argument as? Int {
                return MetalKernelTemplateEntry(name: name, value: .int(value))
            }
            if let value = argument as? Bool {
                return MetalKernelTemplateEntry(name: name, value: .bool(value))
            }
            if let value = argument as? DType {
                return MetalKernelTemplateEntry(name: name, value: .dtype(canonicalDType(value)))
            }
            preconditionFailure(
                "Unsupported Metal kernel template argument \(type(of: argument)) for \(name)")
        }
    }

    private static func canonicalDType(_ dtype: DType) -> String {
        String(describing: dtype)
    }

    package static func mathModeName(_ mathMode: MLXFast.KernelMathMode) -> String {
        switch mathMode {
        case .safe: return "safe"
        case .relaxed: return "relaxed"
        case .fast: return "fast"
        }
    }
}
