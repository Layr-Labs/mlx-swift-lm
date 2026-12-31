import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// The shared, Gemma 4 and Qwen 3.5 kernels zero their threadgroup memory
    /// before they return, and their outputs keep the uncleared kernels' bytes.
    @Suite("Shared kernels clear threadgroup scratch", .serialized)
    struct ThreadgroupScratchSharedKernelTests {
        static let feedforwardTails = [
            (true, true, true), (true, false, true), (true, true, false), (true, false, false),
            (false, true, false), (false, false, false),
        ]

        static let sources: [(String, String)] =
            [
                ("router top-k", routerTopKSource),
                ("residual RMS norm", ResidualRMSNorm.source),
                ("affine quantized vectors", AffineQuantizedVectors.source),
                ("parallel argmax partial", CBv2ParallelArgMax.partialSource),
                ("top-k first draw kept", CBv2TopKFirstDraw.keptSource),
                ("top-p draw", CBv2TopPDraw.source),
                ("Qwen 3.5 A3B router", qwen35A3BRowOwnedRouterSource),
                ("Gemma 4 attention prologue", Gemma4FusedNorms.attentionPrologueSource),
                (
                    "Gemma 4 joined attention prologue",
                    Gemma4FusedNorms.joinedAttentionPrologueSource
                ),
                ("Gemma 4 route", Gemma4FusedNorms.routeSource),
                ("Gemma 4 attention tail, 3 norms", Gemma4FusedNorms.attentionTailSource(norms: 3)),
                ("Gemma 4 attention tail, 1 norm", Gemma4FusedNorms.attentionTailSource(norms: 1)),
            ]
            + feedforwardTails.map { experts, next, rows in
                (
                    "Gemma 4 feed-forward tail, experts \(experts) next \(next) rows \(rows)",
                    Gemma4FusedNorms.feedforwardTailSource(experts: experts, next: next, rows: rows)
                )
            }

        @Test(arguments: sources)
        func kernelClearsItsScratchAfterItsLastUse(kernel: String, body: String) throws {
            try ThreadgroupScratchSourceCheck.expectClearsEveryArray(body, kernel: kernel)
        }

        /// Runs `source` with its clears and without them on the same inputs and
        /// expects the same output bytes. Returns the cleared kernel's outputs.
        @discardableResult
        private func expectSameOutputs(
            _ name: String, inputNames: [String], outputNames: [String], source: String,
            header: String = "", fencedInputs: [String] = [], inputs: [MLXArray],
            template: [(String, any KernelTemplateArg)], grid: (Int, Int, Int),
            threadGroup: (Int, Int, Int), outputShapes: [[Int]], outputDTypes: [DType],
            sourceLocation: SourceLocation = #_sourceLocation
        ) -> [MLXArray] {
            func run(_ variant: String, _ body: String, _ header: String) -> [MLXArray] {
                let kernel = MLXFast.metalKernel(
                    name: "\(name)_\(variant)", inputNames: inputNames, outputNames: outputNames,
                    source: body, header: header, fencedInputs: fencedInputs)
                return kernel(
                    inputs, template: template, grid: grid, threadGroup: threadGroup,
                    outputShapes: outputShapes, outputDTypes: outputDTypes)
            }
            let cleared = run("cleared", source, ThreadgroupScratch.metalSource + header)
            let uncleared = run(
                "uncleared", ThreadgroupScratchSourceCheck.uncleared(source), header)
            eval(cleared + uncleared)
            for (index, (new, old)) in zip(cleared, uncleared).enumerated() {
                #expect(
                    new.asData(access: .copy).data == old.asData(access: .copy).data,
                    "\(name) output \(index)", sourceLocation: sourceLocation)
            }
            return cleared
        }

        private func normal(_ shape: [Int], seed: UInt64, dtype: DType = .bfloat16) -> MLXArray {
            MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(dtype)
        }

        @Test(arguments: [DType.float32, .bfloat16], [0, 1])
        func routerTopKKeepsItsOutputs(dtype: DType, descending: Int) {
            let (rows, experts, k) = (3, 128, 8)
            // Rounded scores tie often; the values are another tensor, as for Qwen 3.
            let selection = MLX.round(normal([rows, experts], seed: 1, dtype: .float32) * 4)
            expectSameOutputs(
                "router_topk_norm", inputNames: ["selection", "values"],
                outputNames: ["inds", "scores"], source: routerTopKSource,
                inputs: [selection.asType(dtype), normal([rows, experts], seed: 2, dtype: dtype)],
                template: [
                    ("T", dtype), ("E_", experts), ("K_", k), ("NORMALIZE_", 1),
                    ("DESCENDING_", descending),
                ],
                grid: (experts, rows, 1), threadGroup: (experts, 1, 1),
                outputShapes: [[rows, k], [rows, k]], outputDTypes: [.uint32, dtype])
        }

        @Test(arguments: [2_048, 5_120], [DType.float32, .bfloat16])
        func residualNormKeepsItsOutputs(width: Int, residualType: DType) {
            let rows = 3
            let looped = width > 4096
            let threads = looped ? 1024 : 32 * (((width + 3) / 4 + 31) / 32)
            expectSameOutputs(
                "residual_rms_norm", inputNames: ["x", "res", "w", "eps"], outputNames: ["h", "n"],
                source: ResidualRMSNorm.source, fencedInputs: ["res"],
                inputs: [
                    normal([rows, width], seed: 3),
                    normal([rows, width], seed: 4, dtype: residualType),
                    normal([width], seed: 5), MLXArray([Float(1e-6)]),
                ],
                // CP measures MLX's norm rounding forms; either pair compiles and checks the wipe.
                template: [
                    ("T", DType.bfloat16), ("RT", residualType), ("D", width), ("LOOPED", looped),
                    ("MEAN_FORM", 0), ("PRODUCT_FORM", 0),
                ],
                grid: (rows * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[rows, width], [rows, width]], outputDTypes: [.bfloat16, .bfloat16])
        }

        @Test(arguments: [DType.float32, .bfloat16])
        func parallelArgMaxKeepsItsPartials(dtype: DType) {
            let (rows, vocab) = (2, 248_320)
            let chunk = CBv2ParallelArgMax.chunk
            let parts = (vocab + chunk - 1) / chunk
            let index = MLXArray(Array(Int32(0) ..< Int32(vocab)))
            var values = MLX.round(normal([rows, vocab], seed: 6, dtype: .float32) * 3)
            // Ties and non-finite values across several chunks.
            values = which(index % 40_009 .== 7, MLXArray(Float.nan), values)
            values = which(index % 70_001 .== 3, MLXArray(Float.infinity), values)
            expectSameOutputs(
                "qwen4_greedy_pick_partial", inputNames: ["x", "dims"],
                outputNames: ["pidx", "pval", "pbad"], source: CBv2ParallelArgMax.partialSource,
                header: CBv2ParallelArgMax.header,
                inputs: [values.asType(dtype), MLXArray([Int32(vocab)])],
                template: [("T", dtype), ("TPB", CBv2ParallelArgMax.threads), ("CHUNK", chunk)],
                grid: (CBv2ParallelArgMax.threads, parts, rows),
                threadGroup: (CBv2ParallelArgMax.threads, 1, 1),
                outputShapes: [[rows, parts], [rows, parts], [rows, parts]],
                outputDTypes: [.uint32, .float32, .int32])
        }

        @Test func topKFirstDrawKeepsItsKeptList() {
            // Row 0 takes the owner lists, row 1 is greedy and row 2 takes the scan
            // (one thread owns more than `ownedLimit` kept tokens).
            let (vocab, width) = (131_072, 64)
            let crowded = CBv2TopKFirstDraw.sameThreadTokens(count: 24)
            let spread = (0 ..< width).map { ($0 * 2_053 + 17) % vocab }
            let candidates = [spread, spread, crowded + spread.prefix(width - crowded.count)]
            let sidx = MLXArray(candidates.joined().map { UInt32($0) }).reshaped([3, width])
            let keep = MLXArray(
                (0 ..< 3).flatMap { row in (0 ..< width).map { row == 0 ? $0 < 40 : true } }
            ).reshaped([3, width])
            let threads = CBv2TopKFirstDraw.softmaxThreads
            let outputs = expectSameOutputs(
                "cbv2_topk_first_draw_kept", inputNames: ["x", "sidx", "keep", "keys", "modes"],
                outputNames: ["idx", "t", "p", "special"], source: CBv2TopKFirstDraw.keptSource,
                header: CBv2TopKFirstDraw.header,
                inputs: [
                    normal([3, vocab], seed: 7, dtype: .float32), sidx, keep,
                    MLXArray([UInt32(1), 2, 3, 4, 5, 6]).reshaped([3, 2]),
                    MLXArray([Int32(0), 1, 0]),
                ],
                template: [
                    ("TPB", threads), ("NREADS", CBv2TopKFirstDraw.softmaxReads),
                    ("OWN_MAX", CBv2TopKFirstDraw.ownedLimit), ("WORDS", (vocab + 31) / 32),
                ],
                grid: (threads, 1, 3), threadGroup: (threads, 1, 1),
                outputShapes: [[3, width], [3, width], [3, width], [3]],
                outputDTypes: [.int32, .float32, .float32, .int32])
            let special = outputs[3].asArray(Int32.self)
            #expect(special[0] == -1 && special[1] >= 0 && special[2] == -2)
        }

        @Test func qwen35A3BRouterKeepsItsOutputs() {
            let rows = 4
            let probabilities = softmax(normal([rows, 256], seed: 8, dtype: .float32), axis: -1)
            expectSameOutputs(
                "qwen35_a3b_row_owned_top8_bf16_exact", inputNames: ["probabilities"],
                outputNames: ["expert_ids", "route_scores"], source: qwen35A3BRowOwnedRouterSource,
                inputs: [probabilities.asType(.bfloat16)], template: [],
                grid: (rows * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 8], [rows, 8]], outputDTypes: [.uint32, .bfloat16])
        }

        /// Only the shared-input schedule uses threadgroup memory. Every layout
        /// gives the same bits, so it must still equal the register schedule.
        @Test func affineSharedInputsKeepTheRegisterSchedulesBits() throws {
            let (vectors, inputs, outputs) = (6, 512, 256)
            let (weight, scales, biases) = MLX.quantized(
                normal([outputs, inputs], seed: 9), groupSize: 64, bits: 4)
            let x = normal([vectors, inputs], seed: 10)
            func project(_ schedule: AffineQuantizedVectors.Layout.Schedule) throws -> MLXArray {
                try #require(
                    AffineQuantizedVectors.project(
                        x, weight: weight, scales: scales, biases: biases, groupSize: 64, bits: 4,
                        layout: .init(
                            rowsPerSimdgroup: 2, simdgroups: 4, vectorsPerTile: 4,
                            schedule: schedule)))
            }
            let shared = try project(.sharedInputs)
            let registers = try project(.vectorsInRegisters)
            eval(shared, registers)
            #expect(shared.asData(access: .copy).data == registers.asData(access: .copy).data)
        }

        @Test(arguments: [0, 1])
        func gemma4RouteKeepsItsOutputs(softmaxForm: Int) {
            let (rows, experts, topK) = (3, 128, 8)
            expectSameOutputs(
                "gemma4_route", inputNames: ["scores", "scale"],
                outputNames: ["indices", "weights"],
                source: Gemma4FusedNorms.routeSource,
                inputs: [
                    MLX.round(normal([rows, experts], seed: 11) * 4), normal([experts], seed: 12),
                ],
                template: [
                    ("T", DType.bfloat16), ("E", experts), ("AXIS", topK), ("TPG", experts),
                    ("SOFTMAX_FORM", softmaxForm),
                ],
                grid: (rows * experts, 1, 1), threadGroup: (experts, 1, 1),
                outputShapes: [[rows, topK], [rows, topK]], outputDTypes: [.uint32, .bfloat16])
        }

        /// Inputs named as the tail kernels name them: rows of `width`, the
        /// experts' unsummed rows and weights, per-channel weights and scalars.
        private func tailInputs(_ names: [String], rows: Int, width: Int, experts: Int)
            -> [MLXArray]
        {
            names.enumerated().map { index, name in
                let seed = UInt64(20 + index)
                switch name {
                case "attn", "res", "dense", "experts": return normal([rows, width], seed: seed)
                case "rows": return normal([rows, experts, width], seed: seed)
                case "rw": return normal([rows, experts], seed: seed)
                case "ls": return normal([1], seed: seed)
                case "eps": return MLXArray([Float(1e-6)])
                default: return normal([width], seed: seed)
                }
            }
        }

        @Test(arguments: [1, 3])
        func gemma4AttentionTailKeepsItsOutputs(norms: Int) {
            let (rows, width) = (3, 2_816)
            let threads = 32 * (((width + 3) / 4 + 31) / 32)
            let weights = norms == 3 ? ["w1", "w2", "w3"] : ["w1"]
            let names = ["attn", "res", "wpa"] + weights + ["eps"]
            expectSameOutputs(
                "gemma4_attention_tail_\(norms)", inputNames: names,
                outputNames: ["h"] + weights.map { "n" + $0.dropFirst() },
                source: Gemma4FusedNorms.attentionTailSource(norms: norms),
                inputs: tailInputs(names, rows: rows, width: width, experts: 1),
                template: [("T", DType.bfloat16), ("D", width), ("MEAN_FORM", 1)],
                grid: (rows * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: Array(repeating: [rows, width], count: 1 + norms),
                outputDTypes: Array(repeating: .bfloat16, count: 1 + norms))
        }

        @Test(arguments: feedforwardTails.indices)
        func gemma4FeedforwardTailKeepsItsOutputs(variant: Int) {
            let (experts, next, expertRows) = Self.feedforwardTails[variant]
            let (rows, width, expertCount) = (3, 2_816, expertRows ? 8 : 1)
            let threads = 32 * (((width + 3) / 4 + 31) / 32)
            var names = ["dense"]
            if experts { names += (expertRows ? ["rows", "rw"] : ["experts"]) + ["wd", "we"] }
            names += ["res", "wp", "ls"] + (next ? ["wn"] : []) + ["eps"]
            let outputs = next ? 2 : 1
            expectSameOutputs(
                "gemma4_feedforward_tail_\(variant)", inputNames: names,
                outputNames: next ? ["out", "nn"] : ["out"],
                source: Gemma4FusedNorms.feedforwardTailSource(
                    experts: experts, next: next, rows: expertRows),
                inputs: tailInputs(names, rows: rows, width: width, experts: expertCount),
                template: [
                    ("T", DType.bfloat16), ("D", width), ("MEAN_FORM", 0), ("KE", expertCount),
                ],
                grid: (rows * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: Array(repeating: [rows, width], count: outputs),
                outputDTypes: Array(repeating: .bfloat16, count: outputs))
        }
    }
}
