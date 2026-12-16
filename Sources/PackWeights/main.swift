// PackWeights — offline converter and inspector for the packed quantized
// weight store (`.wpack`). Conversion loads the model through the stock
// loader, then writes its final parameter tensors.

import BenchmarkHelpers
import Foundation
import MLXLLM
import MLXLMCommon
import MLXVLM

@main
struct PackWeights {
    static func main() async {
        let args = CommandLine.arguments
        guard args.count >= 2 else {
            print("usage: PackWeights <model-directory> <output.wpack>")
            print("       PackWeights --summary <model.wpack>")
            exit(64)
        }
        if args[1] == "--summary" {
            guard args.count == 3 else {
                print("usage: PackWeights --summary <model.wpack>")
                exit(64)
            }
            do {
                let file = try PackedWeightFile(url: URL(fileURLWithPath: args[2]))
                let summary = file.layoutSummary
                print("model_type=\(file.header.modelType)")
                print("page_size=\(file.header.pageSize) tensors=\(file.header.tensors.count)")
                print(
                    "total_bytes=\(summary.totalTensorBytes) file_bytes=\(summary.fileBytes) overhead_bytes=\(summary.overheadBytes)"
                )
                print(
                    "hot_bytes=\(summary.hotBytes) lazy_bytes=\(summary.lazyBytes) hot_tensors=\(summary.hotTensorCount) lazy_tensors=\(summary.lazyTensorCount)"
                )
                print(
                    "zero_copy_tensors=\(summary.zeroCopyTensorCount) copied_tensors=\(summary.copiedTensorCount)"
                )
            } catch {
                print("error: \(error)")
                exit(70)
            }
            return
        }
        guard args.count == 3 else {
            print("usage: PackWeights <model-directory> <output.wpack>")
            exit(64)
        }
        if PackedWeightFormat.isEnabled(environment: ProcessInfo.processInfo.environment) {
            print("error: unset DARKBLOOM_PACKED_WEIGHTS during conversion")
            exit(64)
        }
        let directory = URL(fileURLWithPath: args[1], isDirectory: true)
        let output = URL(fileURLWithPath: args[2])
        let tokenizerLoader = NoOpTokenizerLoader()
        do {
            let container = try await loadModelContainer(from: directory, using: tokenizerLoader)
            let result: (PackedHeader, Int) = try await container.perform { context in
                let header = try PackedWeightConverter.write(
                    model: context.model, modelDirectory: directory, to: output)
                let attributes = try FileManager.default.attributesOfItem(atPath: output.path)
                let fileSize = (attributes[.size] as? NSNumber)?.intValue ?? 0
                return (header, fileSize)
            }
            let summary = PackedWeightLayoutSummary(header: result.0, fileSize: result.1)
            print("wrote \(output.path)")
            print(
                "model_type=\(result.0.modelType) tensors=\(result.0.tensors.count) file_bytes=\(summary.fileBytes)"
            )
            print(
                "hot_bytes=\(summary.hotBytes) lazy_bytes=\(summary.lazyBytes) zero_copy_tensors=\(summary.zeroCopyTensorCount) copied_tensors=\(summary.copiedTensorCount)"
            )
        } catch {
            print("error: \(error)")
            exit(70)
        }
    }
}
