import Foundation
import MLX
import MLXFast
import Testing

@testable import MLXLMCommon

@Suite("Paged threadgroup scratch clearing", .serialized)
struct PagedScratchClearTests {
    @Test(arguments: [1, 7, 16, 33, 256])
    func threadgroupClearZeroesWholeArrays(threads: Int) {
        // Odd sizes and thread counts cover the 16-byte stores, the byte tail and
        // a partial last pass. The header is given twice to check its guard.
        let kernel = MLXFast.metalKernel(
            name: "threadgroup_clear_probe",
            inputNames: ["seed"],
            outputNames: ["out"],
            source: """
                const uint lid = thread_position_in_threadgroup.x;
                const uint n = threads_per_threadgroup.x;
                alignas(16) threadgroup float a[37];
                alignas(16) threadgroup half b[5];
                alignas(16) threadgroup uchar c[3];
                alignas(16) threadgroup float4 d[9];
                alignas(16) threadgroup float e[11];
                for (uint i = lid; i < 37; i += n) a[i] = seed[0];
                for (uint i = lid; i < 5; i += n) b[i] = half(seed[0]);
                for (uint i = lid; i < 3; i += n) c[i] = uchar(seed[0]);
                for (uint i = lid; i < 9; i += n) d[i] = float4(seed[0]);
                for (uint i = lid; i < 11; i += n) e[i] = seed[0];
                threadgroup_clear(lid, n, a, b, c, d);
                threadgroup_zero_span(&e[2], 7u, lid, n);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint base = threadgroup_position_in_grid.x * 65;
                for (uint i = lid; i < 37; i += n) out[base + i] = a[i];
                for (uint i = lid; i < 5; i += n) out[base + 37 + i] = float(b[i]);
                for (uint i = lid; i < 3; i += n) out[base + 42 + i] = float(c[i]);
                for (uint i = lid; i < 9; i += n) out[base + 45 + i] = dot(d[i], float4(1));
                for (uint i = lid; i < 11; i += n) out[base + 54 + i] = e[i];
                """,
            header: ThreadgroupScratch.metalSource + "\n" + ThreadgroupScratch.metalSource)
        let groups = 3
        let out = kernel(
            [MLXArray([Float(5)])],
            grid: (threads * groups, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[groups * 65]], outputDTypes: [.float32], initValue: -1)[0]
        // e[0], e[1], e[9] and e[10] lie outside the zeroed span.
        var group = [Float](repeating: 0, count: 65)
        for index in [54, 55, 63, 64] { group[index] = 5 }
        #expect(
            out.asArray(Float.self) == Array([[Float]](repeating: group, count: groups).joined()))
    }

    @Test func pagedSourceCarriesTheSharedHelper() {
        let source = PagedAttentionResources.source
        #expect(source.contains(ThreadgroupScratch.metalSource))
        #expect(PagedQuantizedMetal.header.contains(ThreadgroupScratch.metalSource))
    }

    @Test func partitionPassClearsScratchAfterItsLastStore() throws {
        let source = PagedAttentionResources.source
        let start = try #require(source.range(of: "inline void paged_attention_part_cached_impl("))
        // The next function's template header ends this one (#420 put the
        // side-by-side pass between the cached and plain forms).
        let end = try #require(
            source.range(of: "\ntemplate <", range: start.upperBound ..< source.endIndex))
        let body = String(source[start.lowerBound ..< end.lowerBound])

        // The only return exits the whole threadgroup before it stages queries.
        #expect(body.components(separatedBy: "return;").count == 2)
        let exit = try #require(body.range(of: "return;"))
        let staging = try #require(body.range(of: "q_smem[i] ="))
        #expect(exit.lowerBound < staging.lowerBound)

        let lastStore = try #require(body.range(of: "meta[slot * 2 + 1] = pl;"))
        for scratch in ["q_smem", "red_smem", "native_q_smem"] {
            let clear = try #require(body.range(of: "threadgroup_zero_span(\(scratch),"))
            #expect(lastStore.upperBound < clear.lowerBound)
        }
    }

    @Test(arguments: [
        ("packed write", PagedQuantizedTransfers.writeBody),
        ("packed read", PagedQuantizedTransfers.readBody),
        ("selected gather", PagedQuantizedSelectedGather.source(bindings: 2)),
        ("rows vector SDPA", PagedRowsVectorSDPA.source),
    ])
    func kernelClearsEveryArrayAfterItsLastUse(kernel: String, body: String) throws {
        #expect(!body.contains("return"), "\(kernel)")
        let declared = body.matches(of: /threadgroup \w+ (\w+)\[/).map { String($0.1) }
        #expect(!declared.isEmpty, "\(kernel)")
        // One threadgroup_clear names every array, after the last use of each.
        let calls = body.matches(of: /threadgroup_clear\(([^;]*)\);/)
        try #require(calls.count == 1, "\(kernel)")
        let arguments = calls[0].1.split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        for name in declared {
            #expect(
                body.contains(try Regex("alignas\\(16\\) threadgroup \\w+ \(name)\\[")),
                "\(kernel): \(name)")
            #expect(arguments.dropFirst(2).contains(name), "\(kernel): \(name)")
            let lastUse = try #require(body.matches(of: try Regex("\\b\(name)\\[")).last)
            #expect(lastUse.range.upperBound < calls[0].range.lowerBound, "\(kernel): \(name)")
        }
    }

    /// Every binding class with each first-pass, later-pass and batched variant.
    static let selectedBlockGatherSources: [(String, String)] =
        [("selected block gather", PagedSelectedBlockGather.monolithicSource)]
        + PagedSegmentDispatchPlan.bindingClasses.flatMap { bindings in
            [(true, false), (false, false), (true, true), (false, true)].map { zeroElse, batched in
                (
                    "segment selected block gather, \(bindings) bindings, zero \(zeroElse), batched \(batched)",
                    PagedSelectedBlockGather.segmentCopies(
                        bindings: bindings, zeroElse: zeroElse, batched: batched)
                )
            }
        }

    /// Lane 0 of a selected-block gather broadcasts the slot's row lookup through
    /// threadgroup scalars. The kernel has no return, so every thread ends by
    /// zeroing each scalar, between two barriers.
    @Test(arguments: selectedBlockGatherSources)
    func selectedBlockGatherZeroesItsBroadcastLookup(kernel: String, body: String) {
        let code = ThreadgroupClearAssertions.withoutComments(body)
        #expect(!code.contains(/\breturn\b/), "\(kernel)")
        #expect(ThreadgroupClearAssertions.declaredArrays(code).isEmpty, "\(kernel)")
        let scalars = ThreadgroupScratchSourceCheck.scalars(in: code)
        #expect(scalars.count >= 2, "\(kernel)")
        let barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);"
        let zeroing =
            [barrier]
            + scalars.map { "threadgroup_zero_span(&\($0), 1u, uint(tid), uint(tgx));" }
            + [barrier]
        let compact = { (text: String) in text.filter { !$0.isWhitespace } }
        #expect(compact(code).hasSuffix(compact(zeroing.joined())), "\(kernel)")
    }
}
