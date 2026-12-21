// PackWeights — offline converter, verifier and parity probe for the packed
// quantized weight store (`.wpack`). Conversion loads the model through the
// stock loader, then writes its final parameter tensors with per-tensor and
// canonical SHA-256 checksums. `--verify` re-hashes a pack read-only;
// `--digest` prints a pack's canonical digest; `--checksum` loads a model
// through the standard loader (honoring `DARKBLOOM_PACKED_WEIGHTS`) and prints
// the same byte-exact canonical digest for stock-vs-pack parity proofs.

import BenchmarkHelpers
import Foundation
import MLXLLM
import MLXLMCommon
import MLXVLM

@main
struct PackWeights {
    static func printUsage() {
        print("usage: PackWeights <model-directory> <output.wpack>")
        print("       PackWeights --summary <model.wpack>")
        print("       PackWeights --verify <model.wpack>")
        print("       PackWeights --digest <model.wpack>")
        print("       PackWeights --checksum <model-directory>")
    }

    static func fail(_ error: Error) -> Never {
        print("error: \(error)")
        exit(70)
    }

    static func main() async {
        let args = CommandLine.arguments
        guard args.count >= 2 else {
            printUsage()
            exit(64)
        }
        if args[1] == "--summary" {
            guard args.count == 3 else {
                printUsage()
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
                if let digest = file.header.weightsDigest {
                    print("checksums=present weights_digest=\(digest)")
                } else {
                    print("checksums=missing")
                }
            } catch {
                fail(error)
            }
            return
        }
        if args[1] == "--verify" {
            guard args.count == 3 else {
                printUsage()
                exit(64)
            }
            do {
                let file = try PackedWeightFile(url: URL(fileURLWithPath: args[2]))
                let report = try PackedWeightVerifier.verify(file: file)
                print(
                    "verified=true weights_digest=\(report.weightsDigest) tensors=\(report.tensorCount) payload_bytes=\(report.payloadBytes) file_bytes=\(file.fileSize)"
                )
            } catch {
                print("verified=false error: \(error)")
                exit(70)
            }
            return
        }
        if args[1] == "--digest" {
            guard args.count == 3 else {
                printUsage()
                exit(64)
            }
            do {
                let file = try PackedWeightFile(url: URL(fileURLWithPath: args[2]))
                guard let digest = file.header.weightsDigest else {
                    throw PackedWeightFormatError.missingChecksum("header weights digest")
                }
                let summary = file.layoutSummary
                print("weights_digest=\(digest)")
                print(
                    "tensors=\(file.header.tensors.count) payload_bytes=\(summary.totalTensorBytes)"
                )
            } catch {
                fail(error)
            }
            return
        }
        if args[1] == "--checksum" {
            guard args.count == 3 else {
                printUsage()
                exit(64)
            }
            await runChecksum(
                directory: URL(fileURLWithPath: args[2], isDirectory: true))
            return
        }
        guard args.count == 3 else {
            printUsage()
            exit(64)
        }
        if PackedWeightFormat.isEnabled(environment: ProcessInfo.processInfo.environment) {
            print("error: unset DARKBLOOM_PACKED_WEIGHTS during conversion")
            exit(64)
        }
        let directory = URL(fileURLWithPath: args[1], isDirectory: true)
        let output = URL(fileURLWithPath: args[2])
        guard output.pathExtension == "wpack" else {
            print("error: output must have the .wpack extension")
            exit(64)
        }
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
            print("weights_digest=\(result.0.weightsDigest ?? "")")
            print("payload_bytes=\(summary.totalTensorBytes)")
        } catch {
            fail(error)
        }
    }

    static func runChecksum(directory: URL) async {
        let tokenizerLoader = NoOpTokenizerLoader()
        do {
            let started = ContinuousClock.now
            let container = try await loadModelContainer(from: directory, using: tokenizerLoader)
            print("load_time=\(started.duration(to: .now))")
            let report: PackedWeightModelDigestReport = try await container.perform { context in
                try PackedWeightModelDigest.compute(model: context.model)
            }
            print("weights_digest=\(report.weightsDigest)")
            print(
                "tensors=\(report.tensorCount) elements=\(report.elementCount) payload_bytes=\(report.payloadBytes)"
            )
        } catch {
            fail(error)
        }
    }
}
