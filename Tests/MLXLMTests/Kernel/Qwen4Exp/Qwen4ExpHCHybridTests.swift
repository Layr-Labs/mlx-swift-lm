import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// Tests of the one-dispatch hyper-connection input projection in
    /// `Qwen4ExpHCHybrid.swift` at both Qwen4 geometries: Flash-Next
    /// (hidden 2560, low rank 320, K 10240) and A3B (hidden 2048, low rank
    /// 256, K 8192).
    ///
    /// The canonical path is two `Qwen4ExpAffineQMM.apply` dispatches, the
    /// down bank and the 4-row inject bank. The hybrid must give the same
    /// bits as both, and each column of a verify window the bits of its own
    /// single-token launch.
    ///
    /// The dispatch counters are process-wide, so run this suite alone.
    @Suite(.serialized)
    struct Qwen4ExpHCHybridTests {
        typealias Support = Qwen4ExpKernelSupport

        static func bank(rows: Int, width: Int, bits: Int, seed: UInt64) -> QuantizedLinear {
            let packed = Support.packed([rows, width], bits: bits, groupSize: 64, seed: seed)
            return QuantizedLinear(
                weight: packed.weight, scales: packed.scales, biases: packed.biases,
                groupSize: 64, bits: bits)
        }

        /// Flash-Next keeps its kernel name and its exact source text. The
        /// checksum is that of the source before the low rank became a
        /// parameter (3195 bytes).
        @Test func flashNextKernelSourceIsUnchanged() {
            #expect(Qwen4ExpHCHybrid.kernelName(rows: 320) == "qwen4_hc_hybrid_qmv")
            let flashNext = qwen4HCHybridSource(rows: 320)
            #expect(flashNext.utf8.count == 3195)
            #expect(Support.fnv1a64(flashNext) == 0x1F64_C375_B350_F189)

            #expect(Qwen4ExpHCHybrid.kernelName(rows: 256) == "qwen4_hc_hybrid_qmv_r256")
            let a3b = qwen4HCHybridSource(rows: 256)
            #expect(a3b.contains("combined += tok * 260;"))
            #expect(a3b.contains("if (tg < 32) {"))
            #expect(a3b.contains("combined[256 + row]"))
        }

        struct Case: CustomStringConvertible, Sendable {
            let hidden: Int
            let rows: Int
            let downBits: Int
            let injectBits: Int

            var width: Int { Qwen4ExpHCHybrid.hcCount * hidden }
            var description: String {
                "hidden=\(hidden) rows=\(rows) down=\(downBits)b inject=\(injectBits)b"
            }
        }

        /// Both geometries with the bit pairs the checkpoints carry: 4/4 and
        /// 4/5 (Flash-Next oQ4e) and 8/8 (A3B oQ4e).
        static let cases: [Case] = {
            var cases: [Case] = []
            for (hidden, rows) in [(2560, 320), (2048, 256)] {
                for (downBits, injectBits) in [(4, 4), (4, 5), (8, 8)] {
                    cases.append(
                        Case(hidden: hidden, rows: rows, downBits: downBits, injectBits: injectBits)
                    )
                }
            }
            return cases
        }()

        @Test(arguments: cases)
        func hybridMatchesTheCanonicalDispatches(_ c: Case) throws {
            let down = Self.bank(
                rows: c.rows, width: c.width, bits: c.downBits, seed: UInt64(8100 + c.rows))
            let inject = Self.bank(
                rows: Qwen4ExpHCHybrid.hcCount, width: c.width, bits: c.injectBits,
                seed: UInt64(8200 + c.rows))
            let x = Support.input([1, 3, c.width], seed: UInt64(8300 + c.rows))
            let before = Qwen4ExpHCHybridInvocation.snapshot()
            let window = try #require(
                Qwen4ExpHCHybrid.apply(x, down: down, injection: inject, environment: [:]), "\(c)")
            let singles = try (0 ..< 3).map { column in
                try #require(
                    Qwen4ExpHCHybrid.apply(
                        x[0..., column ..< column + 1, 0...], down: down, injection: inject,
                        environment: [:]))
            }
            let after = Qwen4ExpHCHybridInvocation.snapshot()
            #expect(after.native - before.native == 4, "\(c)")
            #expect(after.fallback == before.fallback, "\(c)")
            #expect(window.shape == [1, 3, c.rows + 4])
            #expect(window.dtype == .bfloat16)

            let canonicalDown = Qwen4ExpAffineQMM.apply(down, x)
            let canonicalInject = Qwen4ExpAffineQMM.apply(inject, x)
            eval(window, canonicalDown, canonicalInject)
            #expect(
                Support.bitPatterns(window[.ellipsis, 0 ..< c.rows])
                    == Support.bitPatterns(canonicalDown), "\(c) down")
            #expect(
                Support.bitPatterns(window[.ellipsis, c.rows...])
                    == Support.bitPatterns(canonicalInject), "\(c) inject")
            for (column, single) in singles.enumerated() {
                #expect(
                    Support.bitPatterns(window[0..., column ..< column + 1, 0...])
                        == Support.bitPatterns(single), "\(c) column \(column)")
            }

            // Tolerance against the stock quantized matmul, which may add the
            // input values in another order: `5e-2 + 2e-2 * |stock|`.
            let stock = quantizedMM(
                x, down.weight, scales: down.scales, biases: down.biases, transpose: true,
                groupSize: 64, bits: c.downBits, mode: .affine)
            #expect(
                Support.isClose(window[.ellipsis, 0 ..< c.rows], stock, atol: 5e-2, rtol: 2e-2),
                "\(c) stock difference \(Support.maxAbsDifference(window[.ellipsis, 0 ..< c.rows], stock))"
            )
        }

        /// Token-grouped threadgroups give every window width 2...8 the bits
        /// of the per-token grid, and every column its single-token launch.
        @Test(arguments: [8, 4])
        func tokenGroupedWindowsKeepTheirBits(_ bits: Int) throws {
            let width = 4 * 2048
            let down = Self.bank(rows: 256, width: width, bits: bits, seed: UInt64(8500 + bits))
            let inject = Self.bank(rows: 4, width: width, bits: 8, seed: UInt64(8510 + bits))
            let x = Support.input([1, Qwen4ExpHCHybrid.maxGroupedTokens, width], seed: 8520)
            let singles = try (0 ..< Qwen4ExpHCHybrid.maxGroupedTokens).map { column in
                try #require(
                    Qwen4ExpHCHybrid.apply(
                        x[0..., column ..< column + 1], down: down, injection: inject,
                        environment: [:]))
            }
            for tokens in 2 ... Qwen4ExpHCHybrid.maxGroupedTokens {
                let window = x[0..., 0 ..< tokens]
                let grouped = try #require(
                    Qwen4ExpHCHybrid.apply(
                        window, down: down, injection: inject, environment: [:],
                        tokenGrouped: true))
                let perToken = try #require(
                    Qwen4ExpHCHybrid.apply(
                        window, down: down, injection: inject, environment: [:],
                        tokenGrouped: false))
                eval(grouped, perToken)
                #expect(
                    Support.bitPatterns(grouped) == Support.bitPatterns(perToken),
                    "bits=\(bits) T=\(tokens)")
                for column in 0 ..< tokens {
                    #expect(
                        Support.bitPatterns(grouped[0..., column ..< column + 1, 0...])
                            == Support.bitPatterns(singles[column]),
                        "bits=\(bits) T=\(tokens) column \(column)")
                }
            }
        }

        /// Banks and inputs outside the kernel contract return nil and count
        /// a fallback, so the caller keeps the two canonical dispatches.
        @Test func ineligibleBanksAndInputsFallBack() {
            let width = 4 * 2048
            let down = Self.bank(rows: 256, width: width, bits: 8, seed: 8400)
            let inject = Self.bank(rows: 4, width: width, bits: 8, seed: 8401)
            let x = Support.input([1, 1, width], seed: 8402)
            let before = Qwen4ExpHCHybridInvocation.snapshot()
            // 12 rows: not a whole number of 8-row threadgroups.
            let rows12 = Self.bank(rows: 12, width: width, bits: 8, seed: 8403)
            #expect(
                Support.isNil(
                    Qwen4ExpHCHybrid.apply(x, down: rows12, injection: inject, environment: [:])))
            // K 640 is not a multiple of the 512-value fast block.
            let narrowX = Support.input([1, 1, 640], seed: 8404)
            let narrowDown = Self.bank(rows: 256, width: 640, bits: 8, seed: 8405)
            let narrowInject = Self.bank(rows: 4, width: 640, bits: 8, seed: 8406)
            #expect(
                Support.isNil(
                    Qwen4ExpHCHybrid.apply(
                        narrowX, down: narrowDown, injection: narrowInject, environment: [:])))
            // 17 tokens, two rows, float16 input, the kill switch.
            #expect(
                Support.isNil(
                    Qwen4ExpHCHybrid.apply(
                        Support.input([1, 17, width], seed: 8407), down: down, injection: inject,
                        environment: [:])))
            #expect(
                Support.isNil(
                    Qwen4ExpHCHybrid.apply(
                        Support.input([2, 1, width], seed: 8408), down: down, injection: inject,
                        environment: [:])))
            #expect(
                Support.isNil(
                    Qwen4ExpHCHybrid.apply(
                        x.asType(.float16), down: down, injection: inject, environment: [:])))
            #expect(
                Support.isNil(
                    Qwen4ExpHCHybrid.apply(
                        x, down: down, injection: inject,
                        environment: [Qwen4ExpHCHybrid.envFlag: "0"])))
            let after = Qwen4ExpHCHybridInvocation.snapshot()
            #expect(after.fallback - before.fallback == 6)
            #expect(after.native == before.native)
        }
    }
}
