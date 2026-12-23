// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The front of 4-bit GeGLU experts as one launch: for each selected expert of
// each row, `geglu(gate(x), up(x))`. MLX runs two `affine_gather_qmv` launches
// and a product that waits for both. Here a SIMD group reduces two gate rows and
// the two up rows of the same outputs with that kernel's arithmetic (one packed
// word per lane, blocks of 256 inputs), so it can form both products itself.

import Foundation
import MLX
import MLXFast
import MLXNN

public enum GeGLUExpertFront {
    /// Opt in with `DARKBLOOM_GEMMA4_EXPERT_FRONT=1`.
    static let enabledByEnvironment: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_GEMMA4_EXPERT_FRONT"] == "1"
    /// A test or bench's own choice (nil: the environment's).
    @TaskLocal public static var enabledOverride: Bool?
    public static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// Set by a caller whose forward may use the kernel, after `prepare`.
    @TaskLocal public static var inScope = false
    /// Tests only: observes every launch built for a forward (not the load check).
    @TaskLocal static var launchObserverForTesting: (@Sendable () -> Void)?

    struct Geometry: Hashable {
        let inputs: Int
        let outputs: Int
        let groupSize: Int
        let dtype: DType

        /// Inputs MLX's `affine_gather_qmv` reduces one word per lane, without a
        /// tail; a multiple of 512 takes its two-word form, which rounds differently.
        var isCovered: Bool {
            inputs % 256 == 0 && inputs % 512 != 0 && outputs % 8 == 0
                && [32, 64].contains(groupSize) && [.bfloat16, .float16].contains(dtype)
        }
    }

    /// The geometry two banks share, nil where the kernel doesn't cover them.
    static func geometry(gate: SwitchLinear?, up: SwitchLinear?, dtype: DType) -> Geometry? {
        guard let gate = gate as? QuantizedSwitchLinear, let up = up as? QuantizedSwitchLinear
        else { return nil }
        for bank in [gate, up] {
            guard type(of: bank) == QuantizedSwitchLinear.self, bank.mode == .affine,
                bank.bits == 4, bank.weight.dtype == .uint32, bank.weight.ndim == 3,
                bank.scales.dtype == dtype, bank.biases?.dtype == dtype,
                bank.linearBias == nil, bank.globalScales == nil
            else { return nil }
        }
        guard gate.weight.shape == up.weight.shape, gate.groupSize == up.groupSize else {
            return nil
        }
        let geometry = Geometry(
            inputs: gate.weight.dim(2) * 8, outputs: gate.weight.dim(1),
            groupSize: gate.groupSize, dtype: dtype)
        return geometry.isCovered ? geometry : nil
    }

    /// Whether `glu` takes the kernel for so many (row, expert) `assignments` in
    /// `dtype`: few enough to stay unsorted, banks it covers, and the bytes of
    /// today's three launches. Runs both once per geometry, so callers ask outside
    /// any compiled trace.
    public static func prepare(_ glu: SwitchGLU, assignments: Int, dtype: DType) -> Bool {
        guard isEnabled, !SwitchGLU.sorts(assignments: assignments), Device.defaultDevice().deviceType == .gpu, ExactGeGLU.prepare(dtype),
            glu.gateUpProj == nil, glu.activationProduct == nil, glu.isGeluActivation,
            let geometry = geometry(gate: glu.gateProj, up: glu.upProj, dtype: dtype)
        else { return false }
        return Verification.shared.verified(geometry)
    }

    /// `geglu(gate, up)` `[rows, K, 1, outputs]` for `x` `[rows, 1, 1, inputs]` and
    /// `indices` `[rows, K]`; nil keeps the separate launches.
    static func apply(
        _ x: MLXArray, _ indices: MLXArray, gate: SwitchLinear?, up: SwitchLinear?
    ) -> MLXArray? {
        guard inScope, let geometry = geometry(gate: gate, up: up, dtype: x.dtype),
            Verification.shared.known(geometry) == true,
            let gate = gate as? QuantizedSwitchLinear, let up = up as? QuantizedSwitchLinear,
            let gateBiases = gate.biases, let upBiases = up.biases,
            indices.ndim == 2, indices.dtype == .uint32,
            x.shape == [indices.dim(0), 1, 1, geometry.inputs]
        else { return nil }
        launchObserverForTesting?()
        return run(
            x, indices, geometry, [gate.weight, gate.scales, gateBiases],
            [up.weight, up.scales, upBiases])
    }

    private static func run(
        _ x: MLXArray, _ indices: MLXArray, _ geometry: Geometry, _ gate: [MLXArray],
        _ up: [MLXArray]
    ) -> MLXArray {
        kernel(
            [x, indices] + gate + up + [ExactGeGLU.Constants.shared.values],
            template: [
                ("T", geometry.dtype), ("H", geometry.inputs), ("O", geometry.outputs),
                ("GS", geometry.groupSize), ("K", indices.dim(1)),
            ],
            grid: (64, geometry.outputs / 4, indices.size), threadGroup: (64, 1, 1),
            outputShapes: [indices.shape + [1, geometry.outputs]],
            outputDTypes: [geometry.dtype])[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "geglu_expert_front",
        inputNames: ["x", "indices", "gw", "gs", "gb", "uw", "us", "ub", "c"],
        outputNames: ["out"],
        source: """
            constexpr int LANE = 8;
            constexpr int BLOCK = LANE * 32;
            constexpr int ROW_BYTES = H / 2;
            constexpr int ROW_GROUPS = H / GS;
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup * 2;
            const uint assignment = threadgroup_position_in_grid.z;
            const size_t bank_row = size_t(indices[assignment]) * O + row;
            const size_t byte = bank_row * ROW_BYTES + lane * 4;
            const size_t group = bank_row * ROW_GROUPS + lane / (GS / LANE);
            const device T* xs = x + size_t(assignment / K) * H + lane * LANE;
            const device uint8_t* w[2] = {
              (const device uint8_t*)gw + byte, (const device uint8_t*)uw + byte};
            const device T* s[2] = {gs + group, us + group};
            const device T* b[2] = {gb + group, ub + group};
            float result[4] = {0};
            for (int k = 0; k < H; k += BLOCK) {
              float xt[LANE];
              float sum = 0;
              for (int i = 0; i < LANE; i += 4) {
                sum += float(xs[i]) + float(xs[i + 1]) + float(xs[i + 2]) + float(xs[i + 3]);
                xt[i] = xs[i];
                xt[i + 1] = xs[i + 1] / 16.0f;
                xt[i + 2] = xs[i + 2] / 256.0f;
                xt[i + 3] = xs[i + 3] / 4096.0f;
              }
              for (int r = 0; r < 4; r++) {
                const int bank = r / 2;
                const device uint16_t* q =
                    (const device uint16_t*)(w[bank] + (r % 2) * ROW_BYTES);
                const float scale = s[bank][(r % 2) * ROW_GROUPS];
                const float bias = b[bank][(r % 2) * ROW_GROUPS];
                float accum = 0;
                for (int i = 0; i < LANE / 4; i++) {
                  accum +=
                      (xt[4 * i] * (q[i] & 0x000f) + xt[4 * i + 1] * (q[i] & 0x00f0) +
                       xt[4 * i + 2] * (q[i] & 0x0f00) + xt[4 * i + 3] * (q[i] & 0xf000));
                }
                result[r] += scale * accum + sum * bias;
              }
              for (int bank = 0; bank < 2; bank++) {
                w[bank] += BLOCK / 2;
                s[bank] += BLOCK / GS;
                b[bank] += BLOCK / GS;
              }
              xs += BLOCK;
            }
            T value[4];
            for (int r = 0; r < 4; r++) {
              value[r] = static_cast<T>(simd_sum(result[r]));
            }
            if (lane < 2) {
              const T c_half = static_cast<T>(c[0]);
              const T c_one = static_cast<T>(c[1]);
              const T c_k = static_cast<T>(c[2]);
              const T c_cubic = static_cast<T>(c[3]);
              const T g = value[lane];
              const T t1 = c_cubic * g;
              const T t2 = t1 * g;
              const T t3 = t2 * g;
              const T sum3 = g + t3;
              const T u = c_k * sum3;
              const T th = static_cast<T>(metal::precise::tanh(static_cast<float>(u)));
              const T v = c_one + th;
              const T y = c_half * g;
              const T z = y * v;
              out[size_t(assignment) * O + row + lane] = z * value[2 + lane];
            }
            """)

    private final class Verification: @unchecked Sendable {
        static let shared = Verification()
        private let lock = NSLock()
        private var results: [Geometry: Bool] = [:]

        func known(_ geometry: Geometry) -> Bool? { lock.withLock { results[geometry] } }

        func verified(_ geometry: Geometry) -> Bool {
            if let known = known(geometry) { return known }
            let ok = (try? withError { try Self.check(geometry, error: $0) }) ?? false
            lock.withLock { results[geometry] = ok }
            return ok
        }

        /// Random banks of three experts and rows of several magnitudes against the
        /// two gathers and `compiledGeGLU`.
        static func check(_ geometry: Geometry, error: ErrorBox) throws -> Bool {
            let (rows, experts, count) = (4, 3, 2)
            var state: UInt64 = 0xA076_1D64_78BD_642F
            func next() -> UInt64 {
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return state >> 32
            }
            func values(_ shape: [Int], _ scale: Float) -> MLXArray {
                MLXArray(
                    (0 ..< shape.reduce(1, *)).map { _ in
                        (Float(next() % 65_537) / 32_768 - 1) * scale
                    }, shape
                ).asType(geometry.dtype)
            }
            func bank() -> [MLXArray] {
                let shape = [experts, geometry.outputs]
                let words = shape + [geometry.inputs / 8]
                let groups = shape + [geometry.inputs / geometry.groupSize]
                return [
                    MLXArray((0 ..< words.reduce(1, *)).map { _ in UInt32(next()) }, words),
                    values(groups, 0.01), values(groups, 0.08),
                ]
            }
            let (gate, up) = (bank(), bank())
            let x = concatenated(
                (0 ..< rows).map { values([1, 1, 1, geometry.inputs], [0.1, 1, 8, 60][$0]) })
            let indices = MLXArray([2, 0, 1, 2, 0, 1, 1, 0].map(UInt32.init), [rows, count])
            func gather(_ bank: [MLXArray]) -> MLXArray {
                MLX.gatherQuantizedMM(
                    x, bank[0], scales: bank[1], biases: bank[2], rhsIndices: indices,
                    transpose: true, groupSize: geometry.groupSize, bits: 4, mode: .affine)
            }
            let expected = compiledGeGLU(gather(gate), gather(up))
            let actual = run(x, indices, geometry, gate, up)
            eval(expected, actual)
            try error.check()
            return expected.shape == actual.shape && expected.dtype == actual.dtype
                && expected.asData(access: .copy).data == actual.asData(access: .copy).data
        }
    }
}
