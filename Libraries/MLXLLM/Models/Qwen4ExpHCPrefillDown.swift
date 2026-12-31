// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// The hyper-connection mixer's low-rank down rows and raw inject rows of a
// prompt window (481 to 512 rows) in one launch, then the partition sum and
// silu(x / 4) in a second.
//
// MLX runs the down bank (8,192 -> 256, 8-bit g64) as its NAX split-K
// matmul: four K partitions of 64 x 64 output tiles (`qmm_t_nax_staged_impl`,
// 16 rows per SIMD group, 16x32x16 tensor ops over 16-deep K slices in
// ascending order, fp32), then a launch that sums the partitions in order
// and rounds once. The first launch here runs those tiles with the same
// loads, dequantization and multiply order, and after them, in the same
// grid, the inject row groups of `CBv2Qwen4HCInjectDirect` (the same 8 x 8
// matrix chains per partition, with each partition's operands loaded before
// its chain). The second launch sums the partitions in order from zero in
// fp32, rounds once, and applies `scaledSilu`'s ops on bfloat16. The tile
// loop is transcribed from Apple MLX (`quantized_nax.h`; MIT, Copyright ©
// 2023-2025 Apple Inc.).
//
// Both outputs are compared bit for bit with MLX and `scaledSilu` at load
// on the checkpoint's banks; a difference keeps the original launches.
// The other widths from 449 to 2,048 rows take the streamed injection loop
// with MLX's partitions at that width. Kill:
// DARKBLOOM_QWEN4_HC_PREFILL_DOWN_WIDE=0 (those widths),
// DARKBLOOM_QWEN4_HC_DOWN_INJECT=0 (all widths).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpHCPrefillDown {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_DOWN_INJECT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private enum Mode16K { case off, race, force16k, forcePref, force8k }

    private static let mode16K: Mode16K = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_DOWN_16K"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "forcepref" { return .forcePref }
        if raw == "force8k" { return .force8k }
        if raw == "force" || raw == "force16k" { return .force16k }
        if ["1", "true", "on", "yes", "race", "auto"].contains(raw ?? "") { return .race }
        return .off
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified = false
    nonisolated(unsafe) private static var jointMode = 0
    nonisolated(unsafe) private static var useVecSilu = false

    private typealias Bank = (weight: MLXArray, scales: MLXArray, biases: MLXArray)

    private static func bank(_ linear: Linear, outputs: Int) -> Bank? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.groupSize == 64, q.bits == 8,
            q.globalScale == nil, let biases = q.biases, q.weight.dtype == .uint32,
            q.scales.dtype == .bfloat16, biases.dtype == .bfloat16,
            q.weight.shape == [outputs, 2048], q.scales.shape == [outputs, 128],
            biases.shape == q.scales.shape
        else { return nil }
        return (q.weight, q.scales, biases)
    }

    /// `qmm_nax_k_partitions` (`quantized.cpp`) for `rows` x 256 x 8,192, g64.
    static func partitions(rows: Int) -> Int {
        let tiles = (256 / 64) * ((rows + 63) / 64)
        let align = 64
        var split = 1
        while split < 4, tiles * split * 2 <= 256, 8192 % (split * 2 * align) == 0,
            8192 / (split * 2) >= 256
        {
            split *= 2
        }
        return split
    }

    /// `(act, raw)`: silu(down(normed) / 4) `[1, T, 256]` and the raw inject
    /// rows `[1, T, 4]`, or nil when the launch does not serve this window.
    static func project(
        _ normed: MLXArray, down: Linear, inject: Linear, wide: Bool = false
    ) -> (MLXArray, MLXArray)? {
        guard enabled else { return nil }
        if normed.ndim == 3, !(481 ... 512).contains(normed.dim(1)) {
            return wide ? launchWide(normed, down: down, inject: inject) : nil
        }
        let state = lock.withLock { (verified, jointMode, useVecSilu) }
        guard state.0 else { return nil }
        return launch(normed, down: down, inject: inject, mode: state.1, vecSilu: state.2)
    }

    static let wideFlag = "DARKBLOOM_QWEN4_HC_PREFILL_DOWN_WIDE"

    static func wideEnabled(modelType: String, gpu: String, environment: [String: String]) -> Bool {
        Qwen4ExpInexactOptIn.onM5Ultra(
            wideFlag, modelType: modelType, gpu: gpu, environment: environment)
    }

    /// The K partitions MLX gives the two banks at `rows`: 4 and 32 to 512
    /// rows, 4 and 16 to 1,024, 2 and 8 to a whole 2,048-row block. Narrower
    /// windows keep two launches: at 290 to 384 rows they are as fast or
    /// faster on an M5 Ultra.
    static func widePlan(rows: Int) -> (down: Int, inject: Int)? {
        guard (449 ... 2048).contains(rows) else { return nil }
        return (
            partitions(rows: rows), CBv2Qwen4HCInjectDirect.partitions(rows: rows, inputs: 8192)
        )
    }

    private static func availablePlan(rows: Int) -> (down: Int, inject: Int)? {
        guard Qwen4ExpHCPrefillNax.available,
            !Qwen4ExpAffineQMM.isEnabled() || rows < Qwen4ExpAffineQMM.q8Floor()
        else { return nil }
        return widePlan(rows: rows)
    }

    private static func launchWide(_ x: MLXArray, down: Linear, inject: Linear)
        -> (MLXArray, MLXArray)?
    {
        guard x.ndim == 3, x.dim(0) == 1, x.dim(2) == 8192, x.dtype == .bfloat16,
            let plan = availablePlan(rows: x.dim(1)),
            let d = bank(down, outputs: 256), let i = bank(inject, outputs: 4)
        else { return nil }
        let rows = x.dim(1)
        let tiles = ((rows + 63) / 64) * 4 * plan.down
        // Stream the injection operands in groups of 64 even for deeper partitions.
        let out = jointBCF(
            [
                x.reshaped([rows, 8192]), d.weight, d.scales, d.biases, i.weight, i.scales,
                i.biases,
            ],
            template: [
                ("T", x.dtype), ("P", plan.down), ("IP", plan.inject), ("S", 4), ("KI", 8192),
                ("DB", true), ("PREF_A", true),
            ],
            grid: ((tiles + (rows + 7) / 8) * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[plan.down, rows, 256], [rows, 4]],
            outputDTypes: [.float32, .bfloat16])
        guard out.count == 2,
            let act = runSumSilu(out[0], rows: rows, vecSilu: true).first
        else { return nil }
        return (act.reshaped([1, rows, 256]), out[1].reshaped([1, rows, 4]))
    }

    static func wideProbe(rows: Int, seed: UInt64) -> MLXArray {
        // Keep exceptional values on separate rows and preserve their BF16 encodings.
        let bits: [UInt16] = [0x7fc1, 0x7f80, 0xff80, 1, 0x8001, 0, 0x8000]
        var values = [UInt16](repeating: 0, count: bits.count * 8192)
        for (row, pattern) in bits.enumerated() {
            let count = row < 3 ? 1 : 8192
            for k in 0 ..< count { values[row * 8192 + k] = pattern }
        }
        let special = MLXArray(values).reshaped([1, bits.count, 8192])
        let random = MLXRandom.normal([1, rows - bits.count, 8192], key: MLXRandom.key(seed))
        return concatenated([special.view(dtype: .bfloat16), random.asType(.bfloat16)], axis: 1)
    }

    private static func reference(_ x: MLXArray, down: Linear, inject: Linear) -> [MLXArray] {
        let mix = Qwen4ExpAffineQMM.apply(down, x)
        let raw = Qwen4ExpAffineQMM.apply(inject, x)
        return [Qwen4ExpHCPrefillNax.scaledSilu(mix, hcCount: 4), raw]
    }

    /// Both ends of every partition plan, and widths between them.
    static let wideChecks = [449, 480, 513, 700, 1024, 1025, 1601, 2048]

    /// Compares the launch with MLX's two at `wideChecks`, on the first and
    /// last mixers' banks in turn. One difference keeps the two launches.
    static func prepareWide(modelType: String, mixers: [Qwen4ExpGatedResidual]) {
        for mixer in mixers { mixer.wideDown = false }
        guard enabled,
            wideEnabled(
                modelType: modelType, gpu: Qwen4ExpInexactOptIn.gpuName,
                environment: Qwen4ExpEnvironment.snapshot),
            Qwen4ExpHCPrefillNax.available, Device.defaultDevice().deviceType == .gpu,
            mixers.count >= 4
        else { return }
        let ends = Array(mixers.prefix(2)) + Array(mixers.suffix(2))
        let same =
            (try? withError { fault -> Bool in
                for (index, rows) in wideChecks.enumerated() {
                    let mixer = ends[index % ends.count]
                    let probe = wideProbe(rows: rows, seed: UInt64(8800 + rows))
                    guard let inject = mixer.blockInjectWeight,
                        let got = launchWide(probe, down: mixer.inputMixWeightDown, inject: inject)
                    else { return false }
                    let want = reference(probe, down: mixer.inputMixWeightDown, inject: inject)
                    try fault.check()
                    try checkedEval(got.0, got.1, want[0], want[1])
                    guard Qwen4ExpPrefillMoE.sameBits(got.0, want[0]),
                        Qwen4ExpPrefillMoE.sameBits(got.1, want[1])
                    else { return false }
                }
                return true
            }) ?? false
        for mixer in mixers { mixer.wideDown = same }
        FileHandle.standardError.write(
            Data(
                "[qwen4-hc-down-wide] load-time comparison \(same ? "passed" : "declined")\n".utf8))
    }

    private static func runJoint(
        _ x2d: MLXArray, down d: Bank, inject i: Bank, rows: Int, mode: Int
    ) -> [MLXArray] {
        let tiles = (256 / 64) * ((rows + 63) / 64) * 4
        let groups = (rows + 7) / 8
        let inputs = [x2d, d.weight, d.scales, d.biases, i.weight, i.scales, i.biases]
        let baseTpl: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("P", 4), ("IP", 32), ("S", 4), ("KI", 8192),
        ]
        let tpl = mode == 0 ? baseTpl : baseTpl + [("DB", mode != 3), ("PREF_A", mode == 2)]
        return (mode == 0 ? joint : jointBCF)(
            inputs, template: tpl, grid: ((tiles + groups) * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[4, rows, 256], [rows, 4]], outputDTypes: [.float32, .bfloat16])
    }

    private static func runSumSilu(_ part: MLXArray, rows: Int, vecSilu: Bool) -> [MLXArray] {
        (vecSilu ? sumSiluVec4 : sumSilu)(
            [part], template: [("T", DType.bfloat16)],
            grid: (rows * (vecSilu ? 64 : 256), 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows, 256]], outputDTypes: [.bfloat16])
    }

    private static func launch(
        _ normed: MLXArray, down: Linear, inject: Linear, mode: Int = 0, vecSilu: Bool = false
    ) -> (MLXArray, MLXArray)? {
        guard normed.ndim == 3, normed.dim(0) == 1, normed.dim(2) == 8192,
            normed.dtype == .bfloat16, (481 ... 512).contains(normed.dim(1)),
            Qwen4ExpHCPrefillNax.available,
            CBv2Qwen4HCInjectDirect.partitions(rows: normed.dim(1), inputs: 8192) == 32,
            partitions(rows: normed.dim(1)) == 4,
            let d = bank(down, outputs: 256), let i = bank(inject, outputs: 4)
        else { return nil }
        // MLX's floor for its own affine tile would take the down bank instead.
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: normed.dim(1), inputDim: 8192, outputDim: 256, bits: 8, groupSize: 64)
        {
            return nil
        }
        let rows = normed.dim(1)
        let first = runJoint(
            normed.reshaped([rows, 8192]), down: d, inject: i, rows: rows, mode: mode)
        guard first.count == 2 else { return nil }
        let second = runSumSilu(first[0], rows: rows, vecSilu: vecSilu)
        guard let act = second.first else { return nil }
        return (act.reshaped([1, rows, 256]), first[1].reshaped([1, rows, 4]))
    }

    /// Load-time comparison vs MLX + cold multi-layer races (`> 200 MB >> SLC`, cutoff `0.985`).
    static func preCheck(_ mixer: Qwen4ExpGatedResidual?) {
        guard enabled, let mixer, let inject = mixer.blockInjectWeight, mixer.hcCount == 4 else {
            return
        }
        let down = mixer.inputMixWeightDown
        var pickMode = 0
        var pickVecSilu = false
        var raceInfo = ""
        let labels = ["stock", "bcf16k", "bcf16k_pref", "bcf8k"]
        let ok =
            (try? withError { fault -> Bool in
                var xs: [MLXArray] = []
                var wantActs: [MLXArray] = []
                var wantRaws: [MLXArray] = []
                for (seed, rows) in [481, 496, 512, 512].enumerated() {
                    let x =
                        (MLXRandom.normal([1, rows, 8192], key: MLXRandom.key(UInt64(8700 + seed)))
                        * Float(1 + 7 * (seed % 2))).asType(.bfloat16)
                    guard let got = launch(x, down: down, inject: inject) else { return false }
                    let wa = Qwen4ExpHCPrefillNax.scaledSilu(
                        Qwen4ExpAffineQMM.apply(down, x), hcCount: 4)
                    let wr = Qwen4ExpAffineQMM.apply(inject, x)
                    try fault.check()
                    try checkedEval(got.0, got.1, wa, wr)
                    guard Qwen4ExpPrefillMoE.sameBits(got.0, wa),
                        Qwen4ExpPrefillMoE.sameBits(got.1, wr)
                    else { return false }
                    xs.append(x)
                    wantActs.append(wa)
                    wantRaws.append(wr)
                }
                if mode16K != .off, let dB = bank(down, outputs: 256),
                    let iB = bank(inject, outputs: 4)
                {
                    var mOK: [Bool] = [true, true, true, true]
                    var siluOK = true
                    for m in 1 ... 3 {
                        for idx in 0 ..< xs.count {
                            guard let g = launch(xs[idx], down: down, inject: inject, mode: m)
                            else {
                                mOK[m] = false
                                break
                            }
                            try fault.check()
                            try checkedEval(g.0, g.1)
                            if !Qwen4ExpPrefillMoE.sameBits(g.0, wantActs[idx])
                                || !Qwen4ExpPrefillMoE.sameBits(g.1, wantRaws[idx])
                            {
                                mOK[m] = false
                                break
                            }
                        }
                    }
                    for idx in 0 ..< xs.count {
                        guard let g = launch(xs[idx], down: down, inject: inject, vecSilu: true)
                        else {
                            siluOK = false
                            break
                        }
                        try fault.check()
                        try checkedEval(g.0)
                        if !Qwen4ExpPrefillMoE.sameBits(g.0, wantActs[idx]) {
                            siluOK = false
                            break
                        }
                    }
                    switch mode16K {
                    case .force16k:
                        pickMode = mOK[1] ? 1 : 0
                        pickVecSilu = siluOK
                        raceInfo = "forced=16k"
                    case .forcePref:
                        pickMode = mOK[2] ? 2 : 0
                        pickVecSilu = siluOK
                        raceInfo = "forced=16k_pref"
                    case .force8k:
                        pickMode = mOK[3] ? 3 : 0
                        pickVecSilu = siluOK
                        raceInfo = "forced=8k"
                    case .off: break
                    case .race:
                        var notes: [String] = []
                        if mOK[1] || mOK[2] || mOK[3] {
                            let n = 16
                            let zU = MLXArray(UInt32(0))
                            let zB = MLXArray(Float(0)).asType(.bfloat16)
                            try checkedEval(zU, zB)
                            var cX: [MLXArray] = []
                            var cD: [Bank] = []
                            var cI: [Bank] = []
                            // Built by the first warm-up run, so a settled choice copies nothing.
                            func prepareCold() throws {
                                for idx in cX.count ..< n {
                                    let xC =
                                        (MLXRandom.normal(
                                            [512, 8192], key: MLXRandom.key(UInt64(8720 + idx)))
                                        * Float(1 + 3 * (idx % 2))).asType(.bfloat16)
                                    try checkedEval(xC)
                                    cX.append(xC)
                                    cD.append(
                                        try Qwen4ExpHCPrefillNax.cloneBank(
                                            dB.weight, dB.scales, dB.biases, zeroU: zU, zeroB: zB))
                                    cI.append(
                                        try Qwen4ExpHCPrefillNax.cloneBank(
                                            iB.weight, iB.scales, iB.biases, zeroU: zU, zeroB: zB))
                                }
                            }
                            for m in 1 ... 3 where mOK[m] {
                                let r = try Qwen4ExpHCPrefillNax.coldRace(
                                    "hc down inject \(labels[m]) vs \(labels[pickMode])",
                                    pairs: 10, warmup: 2, cutoff: 0.985
                                ) { alt in
                                    try prepareCold()
                                    var outs: [MLXArray] = []
                                    for idx in 0 ..< n {
                                        outs.append(
                                            contentsOf: runJoint(
                                                cX[idx], down: cD[idx], inject: cI[idx], rows: 512,
                                                mode: alt ? m : pickMode))
                                    }
                                    return outs
                                }
                                notes.append("\(labels[m])=\(r.text)")
                                if r.won { pickMode = m }
                            }
                        }
                        if siluOK {
                            var cP: [MLXArray] = []
                            func prepareCold() throws {
                                guard cP.isEmpty else { return }
                                let baseP = runJoint(
                                    xs[3].reshaped([512, 8192]), down: dB, inject: iB, rows: 512,
                                    mode: pickMode)[0]
                                try checkedEval(baseP)
                                for idx in 0 ..< 32 {
                                    let pC = baseP + MLXArray(Float(idx) * 0.001)
                                    try checkedEval(pC)
                                    cP.append(pC)
                                }
                            }
                            let r = try Qwen4ExpHCPrefillNax.coldRace(
                                "hc down vec silu", pairs: 10, warmup: 2, cutoff: 0.985
                            ) { alt in
                                try prepareCold()
                                var outs: [MLXArray] = []
                                for p in cP {
                                    outs.append(contentsOf: runSumSilu(p, rows: 512, vecSilu: alt))
                                }
                                return outs
                            }
                            notes.append("silu4=\(r.text)")
                            if r.won { pickVecSilu = true }
                        }
                        raceInfo = notes.joined(separator: ", ")
                    }
                }
                return true
            }) ?? false
        lock.withLock {
            verified = ok
            jointMode = ok ? pickMode : 0
            useVecSilu = ok && pickVecSilu
        }
        FileHandle.standardError.write(
            Data(
                ("[qwen4-hc-down-inject] load-time comparison \(ok ? "passed" : "declined")"
                    + (ok
                        ? " (joint=\(labels[pickMode]), vecSilu=\(pickVecSilu ? "on" : "off")\(raceInfo.isEmpty ? "" : "; \(raceInfo)"))"
                        : "")
                    + "\n").utf8))
    }

    // MLX quantized_nax.h, QuantizedBlockLoaderStaged for 8-bit 64 x 64 tiles
    // and 128 threads (Apple, MIT): 32 bytes of one weight row per thread.
    private static let loaderHeader = """
        #include <metal_simdgroup_matrix>

        template <typename T>
        struct HcdLoad8 {
          uint32_t raw[8];
          T scale;
          T bias;
          void fetch(const device uint8_t* src, const device T* sc, const device T* bs, int k) thread {
            auto p = (const device uint32_t*)(src + k);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; i++) raw[i] = p[i];
            const int g = k / 64;
            scale = sc[g];
            bias = bs[g];
          }
          void store(threadgroup T* dst) const thread {
            T v[32];
            uint8_t b[32];
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 32; i++) b[i] = uint8_t(raw[i / 4] >> (8 * (i % 4)));
            const float s = float(scale);
            const float bb = float(bias);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 32; i++) v[i] = static_cast<T>(s * b[i] + bb);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 32; i += 8) {
              *(threadgroup vec<T, 8>*)(dst + i) = *(thread vec<T, 8>*)(v + i);
            }
          }
        };

        """

    private static let joint = MLXFast.metalKernel(
        name: "qwen4_hc_down_inject",
        inputNames: ["x", "w", "scales", "biases", "iw", "iscales", "ibiases"],
        outputNames: ["part", "raw"],
        source: jointSource,
        header: Qwen4ExpHCPrefillNax.header + loaderHeader,
        ensureRowContiguous: true)

    private static let jointBCF = MLXFast.metalKernel(
        name: "qwen4_hc_down_inject_bcf",
        inputNames: ["x", "w", "scales", "biases", "iw", "iscales", "ibiases"],
        outputNames: ["part", "raw"],
        source: jointBCFSource,
        header: Qwen4ExpHCPrefillNax.header + Qwen4ExpHCPrefillNax.stagedHeader
            + "#include <metal_simdgroup_matrix>\n",
        ensureRowContiguous: true)

    private static let sumSilu = MLXFast.metalKernel(
        name: "qwen4_hc_down_sum_silu",
        inputNames: ["part"],
        outputNames: ["act"],
        source: """
            const uint i = thread_position_in_grid.x;
            const int MN = int(part_shape[1]) * int(part_shape[2]);
            if (int(i) < MN) {
                float o = 0;
                for (int p = 0; p < int(part_shape[0]); p++) {
                    o += part[size_t(p) * MN + i];
                }
                T d = static_cast<T>(o);
                T s = d / T(4.0f);
                T g = hcn_sigmoid(s);
                act[i] = s * g;
            }
            """,
        header: Qwen4ExpHCPrefillNax.header,
        ensureRowContiguous: true)

    private static let sumSiluVec4 = MLXFast.metalKernel(
        name: "qwen4_hc_down_sum_silu_vec4",
        inputNames: ["part"],
        outputNames: ["act"],
        source: """
            const uint i = thread_position_in_grid.x;
            const int MN4 = (int(part_shape[1]) * int(part_shape[2])) >> 2;
            if (int(i) < MN4) {
              const int P = int(part_shape[0]);
              const device float4* p4 = (const device float4*)part;
              float4 o = float4(0.0f);
              for (int p = 0; p < P; p++) o += p4[size_t(p)*size_t(MN4) + i];
              vec<T, 4> out;
              _Pragma("clang loop unroll(full)")
              for (short c = 0; c < 4; c++) { T s = static_cast<T>(o[c]) / T(4.0f); out[c] = s * hcn_sigmoid(s); }
              ((device vec<T, 4>*)act)[i] = out;
            }
            """,
        header: Qwen4ExpHCPrefillNax.header,
        ensureRowContiguous: true)

    // BCF `r4_xor` staging + tight group-streamed inject tail (0 B spill, 85-89 GPR, <=16KiB TGP).
    private static let jointBCFSource = """
        constexpr int TS = 64*64;
        alignas(16) threadgroup T Ws[(DB ? 2 : 1)*TS];
        const int M = int(x_shape[0]), K = int(x_shape[1]), N = int(scales_shape[0]);
        const int mt = (M+63)/64, tiles = (N/64)*mt*P, tg = int(threadgroup_position_in_grid.x);
        const uint sg = simdgroup_index_in_threadgroup;
        if (tg < tiles) {
          const int KP = K/P, pz = tg/((N/64)*mt), y_row = ((tg/(N/64))%mt)*64, y_col = (tg%(N/64))*64;
          const ushort lane = ushort(thread_index_in_simdgroup);
          const int k0 = pz*KP, tix = int(sg)*32+int(lane), bi = tix>>1, bj = tix&1;
          const device uint32_t* lsrc = w + size_t(y_col+bi)*(K/4) + (k0/4) + bj*8;
          const device T* lsc = scales + size_t(y_col+bi)*(K/64) + k0/64;
          const device T* lbs = biases + size_t(y_col+bi)*(K/64) + k0/64;
          const int off0 = ((bi>>2)&1)*32, off1 = off0^32;
          threadgroup T* ldst = Ws + bj*2048 + (bi>>2)*64 + (bi&3)*8;
          HcnStage8BCF ld;
          const int tile_rows = min(64, M-y_row), sm = 16*int(sg), rows = min(16, tile_rows-sm);
          const short2 sc = hcn_frag_coord(lane);
          const int lane_off = hcn_bcf_lane_off(sc);
          const int r0 = min(sm+int(sc.y), tile_rows-1), r1 = min(sm+int(sc.y)+8, tile_rows-1);
          const device T* x0 = x + size_t(y_row+r0)*K + k0 + sc.x;
          const device T* x1 = x + size_t(y_row+r1)*K + k0 + sc.x;
          auto ldA = [&](int off) -> vec<T, 8> {
            const vec<T, 4> a0 = *(const device vec<T, 4>*)(x0+off), a1 = *(const device vec<T, 4>*)(x1+off);
            return vec<T, 8>(a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]);
          };
          hcn_acc D[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
          ld.fetch(lsrc, float(lsc[0]), float(lbs[0]));
          if (DB) ld.store(ldst, off0, off1);
          vec<T, 8> a_next;
          if (PREF_A && rows > 0) a_next = ldA(0);
          if (DB) threadgroup_barrier(mem_flags::mem_threadgroup);
          _Pragma("clang loop unroll(disable)")
          for (int k = 0, it = 0; k < KP; k += 64, it++) {
            if (!DB) { ld.store(ldst, off0, off1); threadgroup_barrier(mem_flags::mem_threadgroup); }
            const bool more = k+64 < KP;
            if (more) ld.fetch(lsrc+(it+1)*16, float(lsc[it+1]), float(lbs[it+1]));
            if (rows > 0) {
              const threadgroup T* ws = Ws + (DB ? (it&1)*TS : 0) + lane_off;
              _Pragma("clang loop unroll(disable)")
              for (short s = 0; s < 4; s++) {
                vec<T, 8> a;
                if (PREF_A) { a = a_next; const int nk = k+(s+1)*16; if (nk < KP) a_next = ldA(nk); }
                else { a = ldA(k+s*16); }
                const threadgroup T* ps = ws + s*1024;
                hcn_mma<T>(D[0], D[1], a, hcn_load_b_bcf<T>(ps), hcn_load_b_bcf<T>(ps+256));
                hcn_mma<T>(D[2], D[3], a, hcn_load_b_bcf<T>(ps+512), hcn_load_b_bcf<T>(ps+768));
              }
            }
            if (more) { if (DB) ld.store(ldst+((it+1)&1)*TS, off0, off1); threadgroup_barrier(mem_flags::mem_threadgroup); }
          }
          if (rows > 0) {
            device float* yp = part + size_t(pz)*M*N + size_t(y_row+sm)*N + y_col;
            const bool ok0 = int(sc.y) < rows, ok1 = int(sc.y)+8 < rows;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 4; j++) {
              const int c = j*16+int(sc.x);
              if (ok0) *(device float4*)(yp+int(sc.y)*N+c) = float4(D[j][0], D[j][1], D[j][2], D[j][3]);
              if (ok1) *(device float4*)(yp+(int(sc.y)+8)*N+c) = float4(D[j][4], D[j][5], D[j][6], D[j][7]);
            }
          }
        } else {
          typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
          const int row0 = (tg-tiles)*8;
          const short lane = short(thread_index_in_simdgroup), qid = lane/4;
          const short fm = (qid&4)+((lane/2)%4), fn = (qid&2)*2+(lane%2)*2;
          constexpr int KP = KI/IP, EACH = IP/S, NG = KP/64;
          threadgroup float (*park)[32] = (threadgroup float (*)[32])(Ws);
          const int row = row0+fm; const bool live = row < M;
          const device T* xr = x + size_t(live ? row : 0)*size_t(KI) + fn;
          const device uint8_t* wb = (const device uint8_t*)iw;
          for (int e = 0; e < EACH; e++) {
            const int ip = int(sg)*EACH+e, k0 = ip*KP;
            float2 C = float2(0.0f);
            _Pragma("clang loop unroll(disable)")
            for (int g = 0; g < NG; g++) {
              const int kg = k0+g*64, gi = k0/64+g;
              float sv0 = fn<4 ? float(iscales[fn*(KI/64)+gi]) : 0.0f, bv0 = fn<4 ? float(ibiases[fn*(KI/64)+gi]) : 0.0f;
              float sv1 = fn+1<4 ? float(iscales[(fn+1)*(KI/64)+gi]) : 0.0f, bv1 = fn+1<4 ? float(ibiases[(fn+1)*(KI/64)+gi]) : 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int bi = 0; bi < 8; bi++) {
                const uint pr = live ? *(const device uint*)(xr+kg+8*bi) : 0u;
                float2 A(float(as_type<T>(ushort(pr&0xffffu))), float(as_type<T>(ushort(pr>>16)))), B(0.0f);
                if (fn < 4) {
                  B[0] = float(static_cast<T>(sv0*float(wb[fn*KI+kg+8*bi+fm])+bv0));
                  if (fn+1 < 4) B[1] = float(static_cast<T>(sv1*float(wb[(fn+1)*KI+kg+8*bi+fm])+bv1));
                }
                mat_t Am, Bm, Cm, Dm;
                reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
                reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
                reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
                simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
                C = reinterpret_cast<thread float2&>(Dm.thread_elements());
              }
            }
            if (fn < 4) { park[ip][fm*4+fn] = C[0]; park[ip][fm*4+fn+1] = C[1]; }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg == 0) {
            const int r = row0+lane/4;
            if (r < M) { float tot = 0; for (int p = 0; p < IP; p++) tot += park[p][lane]; raw[r*4+lane%4] = static_cast<T>(tot); }
          }
        }
        \(KernelScratch.clear("Ws"))
        """

    // Threadgroups [0, tiles): MLX's split-K tiles in its grid order (64-column
    // tile, then 64-row tile, then partition). Threadgroups [tiles, ...): the
    // inject row groups, 8 rows each, four SIMD groups of 8 partitions.
    private static let jointSource = """
        constexpr int BKP = 64 + 8;
        constexpr int TS = 64 * BKP;
        alignas(16) threadgroup T Ws[2 * TS];
        const int M = int(x_shape[0]);
        const int K = int(x_shape[1]);
        const int N = int(scales_shape[0]);
        const int mt = (M + 63) / 64;
        const int tiles = (N / 64) * mt * P;
        const int tg = int(threadgroup_position_in_grid.x);
        const uint sg = simdgroup_index_in_threadgroup;
        if (tg < tiles) {
            const int KP = K / P;
            const int pz = tg / ((N / 64) * mt);
            const int y_row = ((tg / (N / 64)) % mt) * 64;
            const int y_col = (tg % (N / 64)) * 64;
            const ushort lane = ushort(thread_index_in_simdgroup);
            const int k0 = pz * KP;
            const int tix = int(sg) * 32 + int(lane);
            const int bi = (32 * tix) / 64;
            const int bj = (32 * tix) % 64;
            const device uint8_t* lsrc = (const device uint8_t*)w + size_t(y_col + bi) * K + k0 + bj;
            const device T* lsc = scales + size_t(y_col + bi) * (K / 64) + k0 / 64;
            const device T* lbs = biases + size_t(y_col + bi) * (K / 64) + k0 / 64;
            HcdLoad8<T> ld;
            threadgroup T* ldst = Ws + bi * BKP + bj;
            const int tile_rows = min(64, M - y_row);
            const int sm = 16 * int(sg);
            const int rows = min(16, tile_rows - sm);
            const short2 sc = hcn_frag_coord(lane);
            const int r0 = min(sm + int(sc.y), tile_rows - 1);
            const int r1 = min(sm + int(sc.y) + 8, tile_rows - 1);
            const device T* x0 = x + size_t(y_row + r0) * K + k0 + sc.x;
            const device T* x1 = x + size_t(y_row + r1) * K + k0 + sc.x;
            hcn_acc D[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
            vec<T, 4> a_cur[4][2];
            vec<T, 4> a_next[4][2];
            ld.fetch(lsrc, lsc, lbs, 0);
            ld.store(ldst);
            if (rows > 0) {
                for (short s = 0; s < 4; s++) {
                    a_cur[s][0] = *(const device vec<T, 4>*)(x0 + s * 16);
                    a_cur[s][1] = *(const device vec<T, 4>*)(x1 + s * 16);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int k = 0, it = 0; k < KP; k += 64, it++) {
                const bool more = k + 64 < KP;
                if (more) ld.fetch(lsrc, lsc, lbs, k + 64);
                if (rows > 0) {
                    const int kn = more ? k + 64 : k;
                    _Pragma("clang loop unroll(full)")
                    for (short s = 0; s < 4; s++) {
                        a_next[s][0] = *(const device vec<T, 4>*)(x0 + kn + s * 16);
                        a_next[s][1] = *(const device vec<T, 4>*)(x1 + kn + s * 16);
                    }
                    const threadgroup T* ws = Ws + (it & 1) * TS + sc.y * BKP + sc.x;
                    _Pragma("clang loop unroll(full)")
                    for (short s = 0; s < 4; s++) {
                        _Pragma("clang loop unroll(full)")
                        for (short j = 0; j < 4; j += 2) {
                            const threadgroup T* p0 = ws + (j * 16) * BKP + s * 16;
                            const threadgroup T* p1 = p0 + 16 * BKP;
                            vec<T, 8> b0, b1, a;
                            _Pragma("clang loop unroll(full)")
                            for (short h = 0; h < 2; h++) {
                                const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p0 + h * 8 * BKP);
                                const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(p1 + h * 8 * BKP);
                                for (short c = 0; c < 4; c++) {
                                    b0[h * 4 + c] = u0[c];
                                    b1[h * 4 + c] = u1[c];
                                }
                            }
                            for (short c = 0; c < 4; c++) {
                                a[c] = a_cur[s][0][c];
                                a[4 + c] = a_cur[s][1][c];
                            }
                            hcn_mma<T>(D[j], D[j + 1], a, b0, b1);
                        }
                    }
                    for (short s = 0; s < 4; s++) {
                        a_cur[s][0] = a_next[s][0];
                        a_cur[s][1] = a_next[s][1];
                    }
                }
                if (more) ld.store(ldst + ((it + 1) & 1) * TS);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (rows > 0) {
                device float* yp = part + size_t(pz) * M * N + size_t(y_row + sm) * N + y_col;
                for (short j = 0; j < 4; j++) {
                    for (short i = 0; i < 8; i++) {
                        const int r = sc.y + (i / 4) * 8;
                        const int c = j * 16 + sc.x + (i % 4);
                        if (r < rows) yp[r * N + c] = D[j][i];
                    }
                }
            }
        } else {
            typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
            const int row0 = (tg - tiles) * 8;
            const short lane = short(thread_index_in_simdgroup);
            const short qid = lane / 4;
            const short fm = (qid & 4) + ((lane / 2) % 4);
            const short fn = (qid & 2) * 2 + (lane % 2) * 2;
            constexpr int KP = KI / IP;
            constexpr int EACH = IP / S;
            constexpr int NB = KP / 8;
            threadgroup float (*park)[32] = (threadgroup float (*)[32])(Ws);
            const int row = row0 + fm;
            const bool live = row < M;
            const device T* xr = x + size_t(live ? row : 0) * size_t(KI) + fn;
            const device uint8_t* wb = (const device uint8_t*)iw;
            for (int e = 0; e < EACH; e++) {
                const int ip = int(sg) * EACH + e;
                const int k0 = ip * KP;
                uint xa[NB];
                uchar wq[2][NB];
                float sv[2][KP / 64];
                float bv[2][KP / 64];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < NB; i++) {
                    xa[i] = live ? *(const device uint*)(xr + k0 + 8 * i) : 0u;
                }
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 2; j++) {
                    const bool on = fn + j < 4;
                    const int wr = on ? fn + j : 0;
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < NB; i++) {
                        wq[j][i] = on ? wb[wr * KI + k0 + 8 * i + fm] : uchar(0);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int g = 0; g < KP / 64; g++) {
                        sv[j][g] = on ? float(iscales[wr * (KI / 64) + k0 / 64 + g]) : 0.0f;
                        bv[j][g] = on ? float(ibiases[wr * (KI / 64) + k0 / 64 + g]) : 0.0f;
                    }
                }
                float2 C = float2(0.0f);
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < NB; i++) {
                    const int g = i / 8;
                    const uint pr = xa[i];
                    float2 A = float2(
                        float(as_type<T>(ushort(pr & 0xffffu))), float(as_type<T>(ushort(pr >> 16))));
                    float2 B = float2(0.0f);
                    if (fn < 4) {
                        for (short j = 0; j < 2; j++) {
                            B[j] = float(static_cast<T>(sv[j][g] * float(wq[j][i]) + bv[j][g]));
                        }
                    }
                    mat_t Am, Bm, Cm, Dm;
                    reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
                    reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
                    reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
                    simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
                    C = reinterpret_cast<thread float2&>(Dm.thread_elements());
                }
                if (fn < 4) {
                    park[ip][fm * 4 + fn] = C[0];
                    park[ip][fm * 4 + fn + 1] = C[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const int r = row0 + lane / 4;
                if (r < M) {
                    float total = 0;
                    for (int p = 0; p < IP; p++) {
                        total += park[p][lane];
                    }
                    raw[r * 4 + lane % 4] = static_cast<T>(total);
                }
            }
        }
        \(KernelScratch.clear("Ws"))
        """
}
