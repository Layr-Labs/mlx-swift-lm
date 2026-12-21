import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {

    /// W17-15: the default-OFF single-window decode SB20 lossless 20-bit
    /// scale+bias bank arm (`DARKBLOOM_QWEN4_DECODE_MOE_SB20=1`).
    ///
    /// The pack kernel re-decodes every pair and rejects on any mismatch. The
    /// tests independently decode the packets and compare the original bf16
    /// bits, then compare the dense and SB20i single-window front/tail kernels
    /// bit for bit on every width and activation-prep form. The process-wide
    /// gate is serialized because the arm owns process state.
    @Suite(.serialized)
    struct Qwen4ExpSB20InterleavedTests {
        typealias Support = Qwen4ExpKernelSupport
        static let key = Qwen4ExpProductionArms.sb20DecodeKey
        static let ultra = "Apple M5 Ultra"

        static func enable() {
            #expect(
                Qwen4ExpSB20Interleaved.configure(
                    modelType: "qwen4_moe", environment: [key: "1"], gpu: ultra))
        }

        static func disable() {
            #expect(
                !Qwen4ExpSB20Interleaved.configure(
                    modelType: "qwen4_moe", environment: [:], gpu: ultra))
        }

        @Test func gateIsDefaultOffExactReviewedAndScoped() {
            Self.disable()
            #expect(!Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled)
            #expect(Qwen4ExpSB20Interleaved.decodeSB20Mode.force == nil)
            #expect(Qwen4ExpSB20Interleaved.packedBankCount == 0)
            for raw in ["0", "false", "no", "off", " OFF ", "true", "on", "yes", "race", "force", "2", ""] {
                #expect(
                    !Qwen4ExpSB20Interleaved.configure(
                        modelType: "qwen4_moe", environment: [Self.key: raw], gpu: Self.ultra),
                    "\(raw)")
            }
            for (model, gpu) in [
                ("qwen4_exp", Self.ultra), ("qwen4_moe_mtp", Self.ultra),
                ("qwen4_moe", "Apple M5 Max"), ("qwen4_moe_text", "Apple M5 Pro"),
                ("qwen4_moe", "applegpu_g17d"), ("qwen4_moe", ""),
            ] {
                #expect(
                    !Qwen4ExpSB20Interleaved.configure(
                        modelType: model, environment: [Self.key: "1"], gpu: gpu),
                    "\(model) \(gpu)")
            }
            #expect(
                !Qwen4ExpSB20Interleaved.configure(
                    modelType: nil, environment: [Self.key: "1"], gpu: Self.ultra))
            #expect(
                Qwen4ExpSB20Interleaved.configure(
                    modelType: "qwen4_moe", environment: [Self.key: " 1 "], gpu: Self.ultra))
            #expect(Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled)
            #expect(Qwen4ExpSB20Interleaved.decodeSB20Mode.force == nil)
            #expect(
                Qwen4ExpSB20Interleaved.configure(
                    modelType: "qwen4_moe_text", environment: [Self.key: "1"], gpu: Self.ultra))
            Self.disable()
            #expect(!Qwen4ExpSB20Interleaved.decodeSB20Mode.enabled)
            #expect(Qwen4ExpSB20Interleaved.packedBankCount == 0)
        }

        @Test func packRoundTripsExactBitsAndReportsEscapes() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            Self.enable()
            defer { Self.disable() }

            let n = 4096
            var svals = [UInt16](repeating: 0, count: n)
            var cvals = [UInt16](repeating: 0, count: n)
            var state: UInt32 = 0x51B2_0F17
            func next() -> UInt16 {
                state = state &* 1_664_525 &+ 1_013_904_223
                return UInt16(state >> 16)
            }
            for i in 0 ..< n {
                let sign = UInt16((i & 1) << 15)
                let exponent = UInt16((120 + (i % 29)) << 7)
                let sMantissa = UInt16((i * 37) & 0x7F)
                let cMantissa = UInt16((i * 53) & 0x7F)
                if i < 96 {
                    // Same-sign pairs cannot use the shared exponent table:
                    // every one is an escape raw pair in `meta[32...]`.
                    svals[i] = sign | exponent | sMantissa
                    cvals[i] = sign | exponent | cMantissa
                } else if i % 7 == 0 {
                    svals[i] = UInt16(next() & 0x7F7F) | exponent | sign
                    cvals[i] = UInt16(next() & 0x7F7F) | exponent
                } else {
                    svals[i] = sign | exponent | sMantissa
                    cvals[i] = (sign ^ 0x8000) | UInt16((126 + (i % 11)) << 7) | cMantissa
                }
            }
            let scales = MLXArray(svals).reshaped(1, 64, 64).view(dtype: .bfloat16)
            let biases = MLXArray(cvals).reshaped(1, 64, 64).view(dtype: .bfloat16)
            eval(scales, biases)
            let packed = try #require(
                Qwen4ExpSB20Interleaved.packArrays(scales: scales, biases: biases))
            let nP = n / 8
            #expect(packed.pkts.shape == [nP, 5])
            #expect(packed.pkts.dtype == .uint32)
            #expect(packed.meta.dtype == .uint32)
            #expect(packed.meta.shape.count == 1)
            #expect(packed.meta.dim(0) >= 33)

            let pkts = packed.pkts.asArray(UInt32.self)
            let meta = packed.meta.asArray(UInt32.self)
            #expect(pkts.count == nP * 5)
            var reconS = [UInt16](repeating: 0, count: n)
            var reconC = [UInt16](repeating: 0, count: n)
            var escapes = 0
            var maxEscape = -1
            for i in 0 ..< n {
                let p = i / 8
                let j = i % 8
                let packedWord = pkts[p * 5 + (j >> 1)]
                let word = (j & 1) == 0 ? packedWord : (packedWord >> 16)
                let pval = word & 0xFFFF
                let nb = (pkts[p * 5 + 4] >> UInt32(4 * j)) & 15
                let sv: UInt32
                let cv: UInt32
                if nb == 15 {
                    escapes += 1
                    let index = Int(pval)
                    maxEscape = max(maxEscape, index)
                    #expect(index + 32 < meta.count)
                    let raw = meta[32 + index]
                    sv = raw >> 16
                    cv = raw & 0xFFFF
                } else {
                    let lutIndex = Int(((pval >> 15) << 4) | (nb & 15))
                    #expect(lutIndex < 32)
                    let lh = meta[lutIndex]
                    let sg = (pval >> 14) & 1
                    sv = ((sg << 15) | (lh & 0xFFFF) | (pval & 0x7F)) & 0xFFFF
                    cv = (((sg ^ 1) << 15) | (lh >> 16) | ((pval >> 7) & 0x7F)) & 0xFFFF
                }
                reconS[i] = UInt16(sv)
                reconC[i] = UInt16(cv)
            }
            #expect(escapes > 0)
            #expect(meta.count == 32 + max(1, maxEscape + 1))
            #expect(reconS == svals)
            #expect(reconC == cvals)

            // Guard failures keep the bank dense (nil).
            let short = MLXArray.zeros([1, 3], dtype: .bfloat16)
            #expect(Qwen4ExpSB20Interleaved.packArrays(scales: short, biases: short) == nil)
            let wrongDtype = MLXArray.zeros([256, 8], dtype: .float16)
            #expect(Qwen4ExpSB20Interleaved.packArrays(scales: wrongDtype, biases: wrongDtype) == nil)
            let a = MLXArray.zeros([256, 8], dtype: .bfloat16)
            let b = MLXArray.zeros([128, 16], dtype: .bfloat16)
            #expect(Qwen4ExpSB20Interleaved.packArrays(scales: a, biases: b) == nil)
        }

        @Test func bankLifecycleAndReleaseBoundMemory() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            Self.enable()
            defer { Self.disable() }

            let gateUpWeight = MLXArray.zeros([1], dtype: .uint32)
            let downWeight = MLXArray.zeros([2], dtype: .uint32)
            let gateUpScales = MLXArray.zeros([64, 32], dtype: .bfloat16)
            let gateUpBiases = MLXArray.zeros([64, 32], dtype: .bfloat16)
            let downScales = MLXArray.zeros([256, 8], dtype: .bfloat16)
            let downBiases = MLXArray.zeros([256, 8], dtype: .bfloat16)
            #expect(
                Qwen4ExpSB20Interleaved.packBank(
                    weight: gateUpWeight, scales: gateUpScales, biases: gateUpBiases))
            #expect(
                Qwen4ExpSB20Interleaved.packBank(
                    weight: downWeight, scales: downScales, biases: downBiases))
            #expect(Qwen4ExpSB20Interleaved.packedBankCount == 2)
            #expect(
                Qwen4ExpSB20Interleaved.bank(
                    forWeight: gateUpWeight, scales: gateUpScales, biases: gateUpBiases) != nil)
            #expect(
                Qwen4ExpSB20Interleaved.bank(
                    forWeight: downWeight, scales: downScales, biases: downBiases) != nil)

            Qwen4ExpSB20Interleaved.releaseDownIfUnused(false)
            #expect(Qwen4ExpSB20Interleaved.packedBankCount == 1)
            #expect(
                Qwen4ExpSB20Interleaved.bank(
                    forWeight: gateUpWeight, scales: gateUpScales, biases: gateUpBiases) != nil)
            #expect(
                Qwen4ExpSB20Interleaved.bank(
                    forWeight: downWeight, scales: downScales, biases: downBiases) == nil)

            Qwen4ExpSB20Interleaved.releaseGateUpIfUnused(false)
            #expect(Qwen4ExpSB20Interleaved.packedBankCount == 0)
            Self.disable()
            #expect(Qwen4ExpSB20Interleaved.packedBankCount == 0)
        }

        @Test func frontParityAcrossSingleWindowWidthsAndPreps() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            Self.enable()
            defer { Self.disable() }

            let g = Support.packed([512, 2048], bits: 8, groupSize: 128, seed: 0x5342_1001)
            let u = Support.packed([512, 2048], bits: 8, groupSize: 128, seed: 0x5342_1002)
            let l = Support.packed([1, 2048], bits: 8, groupSize: 64, seed: 0x5342_1003)
            let r = Support.expertBank(
                experts: 256, outputs: 1024, inputs: 2048, seed: 0x5342_1004)
            #expect(
                Qwen4ExpSB20Interleaved.packBank(
                    weight: r.weight, scales: r.scales, biases: r.biases))
            let gate: Qwen4ExpExpertFront.Packed = (
                weight: g.weight, scales: g.scales, biases: g.biases, bits: 8, groupSize: 128
            )
            let up: Qwen4ExpExpertFront.Packed = (
                weight: u.weight, scales: u.scales, biases: u.biases, bits: 8, groupSize: 128
            )
            let gateLogit: Qwen4ExpExpertFront.Packed = (
                weight: l.weight, scales: l.scales, biases: l.biases, bits: 8, groupSize: 64
            )
            let routed: Qwen4ExpExpertFront.Packed = (
                weight: r.weight, scales: r.scales, biases: r.biases, bits: 4, groupSize: 64
            )
            for rows in 2 ... 4 {
                let x = Support.input([1, rows, 2048], seed: UInt64(0x5342_2000 + rows))
                let logits = MLXRandom.normal(
                    [rows, 256], key: MLXRandom.key(UInt64(0x5342_3000 + rows))
                ).asType(.bfloat16)
                eval(logits)
                for prep in [
                    Qwen4ExpExpertFront.ActivationPrep.none, .sums, .prepared,
                ] {
                    let got = try #require(
                        Qwen4ExpExpertFront.sb20iFrontProbe(
                            rows: rows, prep: prep, x: x, gate: gate, up: up,
                            gateLogit: gateLogit, routed: routed, logits: logits),
                        "rows=\(rows) prep=\(prep) SB20i bank unavailable")
                    #expect(got.dense.count == 5)
                    #expect(got.sb20i.count == 5)
                    for i in 0 ..< 5 {
                        #expect(
                            Support.bitPatterns(got.dense[i]) == Support.bitPatterns(got.sb20i[i]),
                            "front rows=\(rows) prep=\(prep) output=\(i)")
                    }
                }
            }
            Memory.clearCache()
        }

        @Test func tailParityAcrossSingleWindowWidths() throws {
            try #require(Device.defaultDevice().deviceType == .gpu)
            Self.enable()
            defer { Self.disable() }

            let shared = Support.packed(
                [2048, 512], bits: 8, groupSize: 128, seed: 0x5342_4001)
            let routed = Support.expertBank(
                experts: 256, outputs: 2048, inputs: 512, seed: 0x5342_4002)
            #expect(
                Qwen4ExpSB20Interleaved.packBank(
                    weight: routed.weight, scales: routed.scales, biases: routed.biases))
            let sharedPacked: Qwen4ExpExpertTail.Packed = (
                weight: shared.weight, scales: shared.scales, biases: shared.biases,
                bits: 8, groupSize: 128
            )
            let routedPacked: Qwen4ExpExpertTail.Packed = (
                weight: routed.weight, scales: routed.scales, biases: routed.biases,
                bits: 4, groupSize: 64
            )
            for rows in 2 ... 4 {
                let xs = Support.input([1, rows, 512], seed: UInt64(0x5342_5000 + rows))
                let xr = Support.input([rows * 8, 512], seed: UInt64(0x5342_5100 + rows))
                let ids = MLXArray((0 ..< rows * 8).map { UInt32(($0 * 37) % 256) })
                    .reshaped(rows, 8)
                let scores = MLXArray(
                    (0 ..< rows * 8).map { Float($0 + 1) / Float(rows * 8 + 1) }
                ).reshaped(rows, 8).asType(.bfloat16)
                let gate = Support.input([1, rows, 1], seed: UInt64(0x5342_5200 + rows))
                eval(ids, scores, gate)
                let got = try #require(
                    Qwen4ExpExpertTail.sb20iTailProbe(
                        shared: sharedPacked, routed: routedPacked, rows: rows,
                        xs: xs, xr: xr, ids: ids, scores: scores, gate: gate),
                    "rows=\(rows) SB20i bank unavailable")
                #expect(got.dense.shape == [rows, 2048])
                #expect(got.sb20i.shape == [rows, 2048])
                #expect(got.sb20i.dtype == .bfloat16)
                #expect(Support.bitPatterns(got.dense) == Support.bitPatterns(got.sb20i),
                    "tail rows=\(rows)")
            }
            Memory.clearCache()
        }
    }
}
