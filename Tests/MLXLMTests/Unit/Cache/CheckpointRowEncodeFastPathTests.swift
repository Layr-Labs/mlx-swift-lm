import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// `DARKBLOOM_PREFIX_CACHE_FAST_ROW_ENCODE` selects a vectorized row
    /// conversion and quantization for quantized checkpoint export. Its bytes
    /// and refusals must equal the parent row encoder for every profile.
    @Suite("Checkpoint row export fast path keeps parent bytes")
    struct CheckpointRowEncodeFastPathTests {
        private let bitPairs = [(4, 4), (4, 8), (8, 4), (8, 8)]

        private func role(
            dtype: DType, width: Int, values: Bool, keyBits: Int, valueBits: Int,
            groupSize: Int = 64, rotation: Int = 128
        ) throws -> CBv2CheckpointPagedRoleLayout {
            try CBv2CheckpointPagedRoleLayout(
                key: PagedKVGroupKey(
                    kvHeads: 1, headDim: width, dtype: dtype, valueHeadDim: width,
                    quantization: PagedKVQuantizationConfig(
                        keyBits: keyBits, valueBits: valueBits, groupSize: groupSize,
                        rotationBlockSize: rotation, recentTokenCount: 128)),
                position: 300, values: values, preservePackedRecent: false)
        }

        private func nativeRow(_ values: [Float], dtype: DType) -> Data {
            var data = Data(count: values.count * dtype.size)
            data.withUnsafeMutableBytes { bytes in
                for (index, value) in values.enumerated() {
                    switch dtype {
                    case .float16:
                        bytes.storeBytes(
                            of: Float16(value).bitPattern.littleEndian, toByteOffset: index * 2,
                            as: UInt16.self)
                    case .bfloat16:
                        let raw = value.bitPattern
                        let rounded = UInt16(
                            truncatingIfNeeded: (raw &+ 0x7fff &+ ((raw >> 16) & 1)) >> 16)
                        bytes.storeBytes(
                            of: rounded.littleEndian, toByteOffset: index * 2, as: UInt16.self)
                    default:
                        bytes.storeBytes(
                            of: value.bitPattern.littleEndian, toByteOffset: index * 4,
                            as: UInt32.self)
                    }
                }
            }
            return data
        }

        /// Rows covering signed zeros, rounding ties, tiny groups, near-max
        /// finite values and constant groups, in a deterministic order.
        private func rows(
            count: Int, width: Int, dtype: DType, keyBits: Int, valueBits: Int,
            groupSize: Int = 64
        ) -> [Data] {
            let limit: Float
            switch dtype {
            case .float16: limit = 60000
            case .bfloat16: limit = 1.0e30
            default: limit = 1.0e30
            }
            let tiny: Float = dtype == .float16 ? 6.2e-5 : 1.2e-38
            var state: UInt64 = 0x9E37_79B9_7F4A_7C15
            func next() -> UInt64 {
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return state
            }
            return (0 ..< count).map { row in
                var values = [Float](repeating: 0, count: width)
                switch row % 7 {
                case 0:
                    for index in 0 ..< width {
                        values[index] =
                            Float(Int(next() >> 40) % 4001 - 2000) / 1000
                            * Float(1 + row % 5)
                    }
                case 1:
                    for index in 0 ..< width {
                        let pick = Int(next() % 6)
                        values[index] =
                            pick == 0
                            ? 0 : (pick == 1 ? -0.0 : Float(Int(next() % 401) - 200) / 100)
                    }
                case 2:
                    for index in 0 ..< width {
                        values[index] = row % 2 == 0 ? 0 : -0.0
                    }
                case 3:
                    for index in 0 ..< width {
                        values[index] = Float(Int(next() % 31) - 15) / 2
                    }
                case 4:
                    for index in 0 ..< width {
                        values[index] = Float(Int(next() % 2001) - 1000) / 1000 * tiny
                    }
                case 5:
                    for index in 0 ..< width {
                        values[index] =
                            (index % 2 == 0 ? 1 : -1) * limit
                            * Float(index % 5 == 0 ? 1 : 0.0001)
                    }
                default:
                    let constant =
                        Float(Int(next() % 801) - 400)
                        / Float(groupSize / 32)
                    for index in 0 ..< width {
                        values[index] = Float(index / groupSize) * constant
                    }
                }
                if row % 7 == 1, width >= 2 {
                    values[0] = 0
                    values[1] = -0.0
                }
                return nativeRow(values, dtype: dtype)
            }
        }

        @Test("switch parser defaults on and honors kill-switch")
        func switchParser() {
            let key = CBv2CheckpointRowEncodeFastPath.environmentKey
            #expect(CBv2CheckpointRowEncodeFastPath.enabled(environment: [:]))
            for raw in ["0", "false", "no", "off", " FALSE ", "Off\n"] {
                #expect(!CBv2CheckpointRowEncodeFastPath.enabled(environment: [key: raw]))
            }
            for raw in [
                "", " ", "1", "true", "yes", "on", " TRUE ", "Yes", "ON", " 1 ", "on ", "on\n",
            ] {
                #expect(CBv2CheckpointRowEncodeFastPath.enabled(environment: [key: raw]))
            }
        }

        private func assertBatch(
            role: CBv2CheckpointPagedRoleLayout, native: [Data], workers: Int, fast: Bool,
            equals reference: Data, label: String
        ) throws {
            var coded = Data(count: native.count * role.packedRowBytes)
            try CBv2NativeCheckpointBatchCoding(
                role: role, workers: workers, fastEncode: fast
            ).code(native.reduce(Data(), +), rows: native.count, into: &coded)
            #expect(coded == reference, "\(label) workers \(workers) fast \(fast)")
        }

        /// Rows the production codec refuses stay refused on the fast path;
        /// accepted rows must match the reference bytes.
        private func assertRows(
            role: CBv2CheckpointPagedRoleLayout, native: [Data], workers: [Int], label: String
        ) throws {
            var accepted: [Data] = []
            var acceptedReference = Data()
            var refused = 0
            for row in native {
                do {
                    let expected = try CBv2NativeCheckpointRowCodec.encode(row, role: role)
                    accepted.append(row)
                    acceptedReference.append(expected)
                } catch {
                    refused += 1
                    #expect(error as? CBv2CompleteCheckpointError == .incompatibleCheckpoint)
                    for fast in [false, true] {
                        var coded = Data(count: role.packedRowBytes)
                        #expect {
                            try CBv2NativeCheckpointBatchCoding(
                                role: role, workers: 1, fastEncode: fast
                            ).code(row, rows: 1, into: &coded)
                        } throws: { error in
                            error as? CBv2CompleteCheckpointError == .incompatibleCheckpoint
                        }
                    }
                }
            }
            #expect(!accepted.isEmpty, "\(label) produced no accepted rows")
            guard !accepted.isEmpty else { return }
            for workerCount in workers {
                for fast in [false, true] {
                    try assertBatch(
                        role: role, native: accepted, workers: workerCount, fast: fast,
                        equals: acceptedReference, label: "\(label) refused \(refused)")
                }
            }
        }

        @Test("fast batch equals reference bytes across profiles and workers")
        func fastBatchMatchesReference() throws {
            for (keyBits, valueBits) in bitPairs {
                for dtype: DType in [.bfloat16, .float16, .float32] {
                    for width in [64, 128, 192, 256, 512] {
                        for values in [false, true] {
                            let role = try role(
                                dtype: dtype, width: width, values: values,
                                keyBits: keyBits, valueBits: valueBits)
                            let native = rows(
                                count: 72, width: width, dtype: dtype, keyBits: keyBits,
                                valueBits: valueBits)
                            try assertRows(
                                role: role, native: native, workers: [1, 2, 4],
                                label:
                                    "\(keyBits)/\(valueBits) \(dtype) width \(width) values \(values)"
                            )
                        }
                    }
                }
            }
        }

        @Test("fast batch equals reference across group sizes and rotations")
        func fastBatchMatchesGroupAndRotationGeometry() throws {
            for groupSize in [32, 64, 128] {
                for rotation in [0, 32, 64, 128] {
                    for (keyBits, valueBits) in bitPairs {
                        for dtype: DType in [.bfloat16, .float16, .float32] {
                            for values in [false, true] {
                                let role = try role(
                                    dtype: dtype, width: 128, values: values, keyBits: keyBits,
                                    valueBits: valueBits, groupSize: groupSize, rotation: rotation)
                                let native = rows(
                                    count: 40, width: 128, dtype: dtype, keyBits: keyBits,
                                    valueBits: valueBits, groupSize: groupSize)
                                try assertRows(
                                    role: role, native: native, workers: [1, 4],
                                    label:
                                        "g\(groupSize) r\(rotation) \(keyBits)/\(valueBits) \(dtype) values \(values)"
                                )
                            }
                        }
                    }
                }
            }
        }

        @Test("fast encoder refuses the same rows with the same errors")
        func fastRefusalParity() throws {
            for dtype: DType in [.bfloat16, .float16, .float32] {
                let role = try role(
                    dtype: dtype, width: 128, values: false, keyBits: 4, valueBits: 4)
                let parent = try CBv2PreparedNativeCheckpointRowEncoder(role: role)
                let fast = try CBv2PreparedNativeCheckpointRowEncoder(role: role)
                var valid = [Float](repeating: 0.5, count: 128)
                var candidates: [[Float]] = []
                for special: Float in [.nan, .infinity, -.infinity] {
                    valid[17] = special
                    candidates.append(valid)
                }
                valid = (0 ..< 128).map { $0 % 2 == 0 ? 65_504 : -65_504 }
                candidates.append(valid)
                valid = (0 ..< 128).map { $0.isMultiple(of: 2) ? 1.0 : -1.0 }
                candidates.append(valid)
                for candidate in candidates {
                    let native = nativeRow(candidate, dtype: dtype)
                    let parentResult = Result {
                        var output = Data(count: role.packedRowBytes)
                        try native.withUnsafeBytes { source in
                            try output.withUnsafeMutableBytes { destination in
                                try parent.encode(source, into: destination)
                            }
                        }
                        return output
                    }
                    let fastResult = Result {
                        var output = Data(count: role.packedRowBytes)
                        try native.withUnsafeBytes { source in
                            try output.withUnsafeMutableBytes { destination in
                                try fast.encodeFast(source, into: destination)
                            }
                        }
                        return output
                    }
                    switch (parentResult, fastResult) {
                    case (.success(let expected), .success(let actual)):
                        #expect(actual == expected)
                    case (.failure(let expected), .failure(let actual)):
                        #expect(
                            expected as? CBv2CompleteCheckpointError
                                == actual as? CBv2CompleteCheckpointError)
                    default:
                        Issue.record("fast encoder outcome differs from parent for \(dtype)")
                    }
                }
                for size in [0, role.nativeRowBytes - 1, role.nativeRowBytes + 1] {
                    let native = Data(count: max(0, size))
                    var output = Data(count: role.packedRowBytes)
                    #expect {
                        try native.withUnsafeBytes { source in
                            try output.withUnsafeMutableBytes { destination in
                                try fast.encodeFast(source, into: destination)
                            }
                        }
                    } throws: { error in
                        error as? CBv2CompleteCheckpointError == .invalidSegment
                    }
                }
                let native = Data(count: role.nativeRowBytes)
                for size in [0, role.packedRowBytes - 1, role.packedRowBytes + 1] {
                    var output = Data(count: max(0, size))
                    #expect {
                        try native.withUnsafeBytes { source in
                            try output.withUnsafeMutableBytes { destination in
                                try fast.encodeFast(source, into: destination)
                            }
                        }
                    } throws: { error in
                        error as? CBv2CompleteCheckpointError == .invalidSegment
                    }
                }
            }
        }
    }
}
