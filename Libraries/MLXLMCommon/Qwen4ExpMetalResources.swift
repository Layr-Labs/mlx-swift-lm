/// The native Qwen4 Metal preambles, compiled into this binary
/// (`EmbeddedMetalSources`). No process reads them from a file.
enum Qwen4ExpMetalResources {
    static let names = ["gemm", "quantized_utils", "quantized"]

    static func load(_ name: String) -> String {
        switch name {
        case "gemm": EmbeddedMetalSources.qwen4Gemm
        case "quantized_utils": EmbeddedMetalSources.qwen4QuantizedUtils
        case "quantized": EmbeddedMetalSources.qwen4Quantized
        default: preconditionFailure("Unknown Qwen4 Metal source \(name)")
        }
    }
}
