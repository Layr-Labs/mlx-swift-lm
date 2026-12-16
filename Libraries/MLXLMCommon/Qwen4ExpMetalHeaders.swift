import Foundation

/// Native Qwen4 kernels use the exact generated MLX preambles compiled into
/// this binary (`EmbeddedMetalSources`).
/// Sources: mlx-swift 6d6796d7a81b656d2749d39067e0a6bea2bc2986,
/// `Source/Cmlx/mlx-generated/{gemm,quantized_utils,quantized}.cpp`.
/// These preambles are byte-identical to the qualified private dependency.
/// Their Apple copyright notices and MIT license accompany the `.metal` files.
public enum Qwen4ExpMetalHeaders {
    public static let gemm = Qwen4ExpMetalResources.load("gemm")
    public static let quantizedUtils = Qwen4ExpMetalResources.load("quantized_utils")
    public static let quantized = Qwen4ExpMetalResources.load("quantized")
    /// `quantized` up to its first kernel: the helpers native kernels compile.
    /// The MLX template kernels after it are never instantiated.
    public static let quantizedHelpers: String = {
        let firstKernel =
            quantized.range(
                of:
                    "\ntemplate <typename T, int group_size, int bits, int D, bool batched>\n[[kernel]]"
            )
            ?? quantized.range(of: "\n[[kernel]]")
        return firstKernel.map { String(quantized[..<$0.lowerBound]) } ?? quantized
    }()

    public enum ResourceError: Error, CustomStringConvertible {
        case missing(String)

        public var description: String {
            switch self {
            case .missing(let name): "Required Qwen4 Metal source is missing or empty: \(name)"
            }
        }
    }

    /// Release/installer smoke: every preamble is compiled into this binary.
    public static func validateResources() throws {
        for name in Qwen4ExpMetalResources.names where Qwen4ExpMetalResources.load(name).isEmpty {
            throw ResourceError.missing(name)
        }
    }
}
