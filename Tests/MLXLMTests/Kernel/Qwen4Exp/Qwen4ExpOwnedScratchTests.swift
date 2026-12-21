// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    /// Decode kernels whose last readers zero their own scratch (`KernelScratch.owned`)
    /// instead of a cooperative clear behind another threadgroup barrier. Every element
    /// the kernel writes is still zeroed after its last use, before the threadgroup exits.
    @Suite("Qwen4Exp owned scratch wipes", .serialized)
    struct Qwen4ExpOwnedScratchTests {
        @Test func ownedEmitsOneVolatileElementStore() {
            typealias Scratch = KernelScratch
            #expect(
                Scratch.owned("a", at: "k * 4 + row", as: "T")
                    == "reinterpret_cast<volatile threadgroup T*>(&a)[k * 4 + row] = T(0);\n")
        }

        /// The text after the last wipe never names the storage again, and no cooperative
        /// clear (with its barrier) remains.
        static func expectWipedLast(_ body: String, _ name: String, wipes: [String], _ label: String) {
            #expect(!body.contains("threadgroup_clear("), "\(label)")
            var last = body.startIndex
            for wipe in wipes {
                let ranges = body.ranges(of: wipe)
                #expect(!ranges.isEmpty, "\(label): \(wipe)")
                if let end = ranges.last?.upperBound, end > last { last = end }
            }
            let after = body[last...]
            #expect(after.firstMatch(of: try! Regex("\\b\(name)\\b")) == nil, "\(label): \(name) after its wipe")
        }

        @Test(arguments: [
            qwen4MoEFrontSourceTemplate.replacingOccurrences(
                of: "/*EXPERT*/", with: "const uint expert = idx[slot];"),
            qwen4MoEFrontSourceTemplate.replacingOccurrences(
                of: "/*EXPERT*/", with: qwen4FrontRouteSource),
            qwen4MoEFrontExpertOrderSource,
        ])
        func moeFrontSplitUpIsWipedByItsLastReaders(body: String) {
            let wipe = "reinterpret_cast<volatile threadgroup T*>(&split_up)[lane] = T(0);"
            let wipes = body.ranges(of: wipe)
            // The shared rows and the routed rows each read split_up once.
            #expect(wipes.count == 2)
            for range in wipes {
                let start = body.index(range.lowerBound, offsetBy: -480, limitedBy: body.startIndex)
                    ?? body.startIndex
                let window = body[start ..< range.lowerBound]
                #expect(window.contains("if (SPLIT) {"))
                #expect(window.contains("simdgroup_barrier(mem_flags::mem_threadgroup);"))
                #expect(window.contains("if (lane < 4) {"))
            }
            // Lanes 0...3 cover the four elements SIMD group 1 wrote.
            #expect(body.contains("alignas(16) threadgroup T split_up[4];"))
            #expect(body.ranges(of: "split_up[row] = u;").count == 2)
            Self.expectWipedLast(body, "split_up", wipes: [wipe], "MoE front")
        }

        @Test func moeTailParallelWipesEveryElementItsReadersRead() {
            let body = qwen4MoETailParallelSource
            let column = "reinterpret_cast<volatile threadgroup T*>(&routed_tg)[k * 4 + row] = T(0);"
            let all = "reinterpret_cast<volatile threadgroup T*>(&routed_tg)[i] = T(0);"
            let shared = "reinterpret_cast<volatile threadgroup T*>(&shared_tg)[row] = T(0);"
            #expect(body.ranges(of: column).count == 1)
            #expect(body.ranges(of: all).count == 1)
            #expect(body.ranges(of: shared).count == 2)
            // LANE_COMBINE: lane `row` < 4 owns column `row` for every slot; else lane 0
            // reads and zeroes all TOPK * 4 routed and 4 shared elements.
            #expect(body.contains("for (int k = 0; k < TOPK; ++k) {"))
            #expect(body.contains("for (int i = 0; i < TOPK * 4; ++i) {"))
            #expect(body.contains("if (sg == 0 && lane < 4) {"))
            #expect(body.contains("} else if (sg == 0 && lane == 0) {"))
            Self.expectWipedLast(body, "routed_tg", wipes: [column, all], "MoE tail")
            Self.expectWipedLast(body, "shared_tg", wipes: [shared], "MoE tail")
        }

        @Test(arguments: [
            qwen4HCNormHybridFoldStockSource(rows: 256),
            qwen4HCNormHybridFoldOptSource(rows: 256),
            qwen4HCNormHybridWideActSource(rows: 256, tokenMinor: true, fold: true) ?? "",
            qwen4HCNormHybridWideActSource(rows: 256, tokenMinor: false, fold: true) ?? "",
        ])
        func hcFoldWipesFromItsLastReaders(body: String) {
            let lead = "reinterpret_cast<volatile threadgroup float*>(&lead_q)[row * 32 + int(lane)] = float(0);"
            let downStaged =
                "reinterpret_cast<volatile threadgroup float*>(&staged_q)[(row * (NB - NQ) + (b - NQ)) * 32 + int(lane)] = float(0);"
            let injectStaged =
                "reinterpret_cast<volatile threadgroup float*>(&staged_q)[(row * (NB - NE) + (b - NE)) * 32 + int(lane)] = float(0);"
            // Through an alias: this names no storage, so the scratch checker must not read it as a wipe.
            typealias Scratch = KernelScratch
            let part = Scratch.clear("hc_part", barrier: false)
            #expect(body.ranges(of: lead).count == 2)
            #expect(body.ranges(of: downStaged).count == 1)
            #expect(body.ranges(of: injectStaged).count == 1)
            #expect(body.ranges(of: part).count == 1)
            // The cooperative hc_part wipe has no barrier: the kernel's second barrier
            // follows its last read in both branches.
            #expect(!part.contains("threadgroup_barrier"))
            #expect(body.ranges(of: "threadgroup_barrier(mem_flags::mem_threadgroup);").count >= 4)
            Self.expectWipedLast(body, "lead_q", wipes: [lead], "HC fold")
            Self.expectWipedLast(body, "staged_q", wipes: [downStaged, injectStaged], "HC fold")
            Self.expectWipedLast(body, "hc_part", wipes: [part], "HC fold")
        }

        /// An owned wipe compiles and runs on the GPU: one SIMD group writes, the threadgroup
        /// meets one barrier, another SIMD group reads and zeroes what it read.
        @Test func ownedWipeCompilesAndRunsOnTheGPU() throws {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let source = """
                alignas(16) threadgroup float shared_v[4];
                const uint sg = simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                if (sg == 1 && lane < 4) { shared_v[lane] = x[lane] * 2.0f; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                  float acc = 0.0f;
                  for (int r = 0; r < 4; ++r) acc += shared_v[r];
                  if (lane == 0) { y[0] = acc; }
                  simdgroup_barrier(mem_flags::mem_threadgroup);
                  if (lane < 4) {
                    \(KernelScratch.owned("shared_v", at: "lane", as: "float"))
                  }
                }
                """
            let kernel = MLXFast.metalKernel(
                name: "op3_owned_scratch_probe", inputNames: ["x"], outputNames: ["y"],
                source: source)
            let x = MLXArray([1, 2, 3, 4] as [Float])
            let y = kernel(
                [x], grid: (64, 1, 1), threadGroup: (64, 1, 1), outputShapes: [[1]],
                outputDTypes: [.float32])[0]
            #expect(y.item(Float.self) == 20)
        }
    }
}
