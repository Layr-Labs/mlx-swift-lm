import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {
    /// Bit-exact parity of the opt-in DARKBLOOM_MMAP_WEIGHTS loader with the
    /// stock safetensors loader, plus parked-mapping warm reuse and fallback.
    @Suite(.serialized)
    struct MappedWeightLoadingTests {
        private static let envKey = "DARKBLOOM_MMAP_WEIGHTS"

        private static func withEnv(_ value: String?, _ body: () throws -> Void) rethrows {
            let previous = ProcessInfo.processInfo.environment[envKey]
            if let value { setenv(envKey, value, 1) } else { unsetenv(envKey) }
            defer {
                if let previous { setenv(envKey, previous, 1) } else { unsetenv(envKey) }
            }
            try body()
        }

        private func makeTempDir() throws -> URL {
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("mapped-weights-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            return dir
        }

        private struct TensorFixture {
            let name: String
            let dtype: String
            let shape: [Int]
            let bytes: Data
        }

        private func writeSafetensors(
            _ tensors: [TensorFixture], metadata: [String: String] = ["format": "pt"],
            to url: URL
        ) throws {
            var payload = Data()
            var header: [String: Any] = [:]
            if !metadata.isEmpty { header["__metadata__"] = metadata }
            for tensor in tensors {
                let start = payload.count
                payload.append(tensor.bytes)
                header[tensor.name] = [
                    "dtype": tensor.dtype, "shape": tensor.shape,
                    "data_offsets": [start, payload.count],
                ]
            }
            let headerData = try JSONSerialization.data(withJSONObject: header)
            var data = Data()
            var length = UInt64(headerData.count).littleEndian
            withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
            data.append(headerData)
            data.append(payload)
            try data.write(to: url)
        }

        private func fixtures() -> [TensorFixture] {
            func le16(_ values: [UInt16]) -> Data {
                var data = Data()
                for v in values {
                    var x = v.littleEndian
                    withUnsafeBytes(of: &x) { data.append(contentsOf: $0) }
                }
                return data
            }
            func le32(_ values: [UInt32]) -> Data {
                var data = Data()
                for v in values {
                    var x = v.littleEndian
                    withUnsafeBytes(of: &x) { data.append(contentsOf: $0) }
                }
                return data
            }
            func le64(_ values: [UInt64]) -> Data {
                var data = Data()
                for v in values {
                    var x = v.littleEndian
                    withUnsafeBytes(of: &x) { data.append(contentsOf: $0) }
                }
                return data
            }
            return [
                TensorFixture(
                    name: "f32.weight", dtype: "F32", shape: [2, 2],
                    bytes: le32([
                        Float(1.0).bitPattern, Float(2.0).bitPattern, Float(3.0).bitPattern,
                        Float(4.0).bitPattern,
                    ])),
                TensorFixture(
                    name: "bf16.weight", dtype: "BF16", shape: [3],
                    bytes: le16([0x3F80, 0x4000, 0xC040])),
                TensorFixture(
                    name: "f16.weight", dtype: "F16", shape: [2],
                    bytes: le16([Float16(1.5).bitPattern, Float16(-2.25).bitPattern])),
                TensorFixture(
                    name: "u32.weight", dtype: "U32", shape: [2],
                    bytes: le32([0x1122_3344, 0x5566_7788])),
                TensorFixture(
                    name: "i32.weight", dtype: "I32", shape: [2],
                    bytes: le32([0xFFFF_FFFF, 7])),
                TensorFixture(
                    name: "u8.weight", dtype: "U8", shape: [5], bytes: Data([9, 8, 7, 6, 5])),
                TensorFixture(
                    name: "i64.weight", dtype: "I64", shape: [1],
                    bytes: le64([123_456_789])),
                TensorFixture(
                    name: "bool.weight", dtype: "BOOL", shape: [2], bytes: Data([0, 1])),
            ]
        }

        private func assertParity(
            _ stock: ModelCheckpoint, _ mapped: ModelCheckpoint
        ) {
            #expect(Set(stock.weights.keys) == Set(mapped.weights.keys))
            for name in stock.weights.keys.sorted() {
                guard let a = stock.weights[name], let b = mapped.weights[name] else {
                    Issue.record("missing tensor \(name)")
                    continue
                }
                #expect(a.shape == b.shape, "\(name) shape")
                #expect(a.dtype == b.dtype, "\(name) dtype")
                eval(a, b)
                #expect(a.asData() == b.asData(), "\(name) bytes")
                #expect(stock.metadata(forWeight: name) == mapped.metadata(forWeight: name))
            }
            #expect(stock.metadata == mapped.metadata)
        }

        @Test func mappedLoaderMatchesStockBytesAndReusesParkedMappings() throws {
            let dir = try makeTempDir()
            defer { try? FileManager.default.removeItem(at: dir) }
            let url = dir.appendingPathComponent("model.safetensors")
            try writeSafetensors(fixtures(), to: url)

            var stock: ModelCheckpoint!
            try Self.withEnv(nil) {
                stock = try loadModelCheckpoint(urls: [url], isRead: { _ in true })
            }

            let before = MappedWeightResidency.snapshot()
            var first: ModelCheckpoint!
            try Self.withEnv("1") {
                first = try MappedWeightLoading.loadModelCheckpoint(
                    urls: [url], isRead: { _ in true })!
            }
            assertParity(stock, first)
            let afterFirst = MappedWeightResidency.snapshot()
            let totalTensorBytes = fixtures().reduce(0) { $0 + $1.bytes.count }
            #expect(afterFirst.mappedRangesCreated > before.mappedRangesCreated)
            #expect(afterFirst.mappedTensorBytes - before.mappedTensorBytes == totalTensorBytes)
            #expect(
                (afterFirst.zeroCopyCandidateBytes - before.zeroCopyCandidateBytes)
                    + (afterFirst.copyFallbackBytes - before.copyFallbackBytes) == totalTensorBytes)
            #expect(afterFirst.activeRanges >= 1)

            // Drop the first checkpoint's arrays: its mapping parks.
            first = nil
            var parked = MappedWeightResidency.snapshot()
            for _ in 0 ..< 200 where parked.parkedRanges == 0 {
                Thread.sleep(forTimeInterval: 0.005)
                parked = MappedWeightResidency.snapshot()
            }
            #expect(parked.parkedRanges >= 1, "dropped mapping should park: \(parked)")

            // Warm re-entry reuses the parked mapping without creating a new one.
            let beforeSecond = MappedWeightResidency.snapshot()
            var second: ModelCheckpoint!
            try Self.withEnv("1") {
                second = try MappedWeightLoading.loadModelCheckpoint(
                    urls: [url], isRead: { _ in true })!
            }
            assertParity(stock, second)
            let afterSecond = MappedWeightResidency.snapshot()
            #expect(afterSecond.mapReuses > beforeSecond.mapReuses)
            #expect(afterSecond.mappedRangesCreated == beforeSecond.mappedRangesCreated)
            second = nil
            _ = stock
        }

        @Test func excludedTensorsAreNotMappedOrCharged() throws {
            let dir = try makeTempDir()
            defer { try? FileManager.default.removeItem(at: dir) }
            let url = dir.appendingPathComponent("excluded.safetensors")
            var tensors = fixtures()
            tensors.insert(
                TensorFixture(
                    name: "excluded.ple", dtype: "U8", shape: [16_384],
                    bytes: Data(repeating: 0xAB, count: 16_384)),
                at: 1)
            try writeSafetensors(tensors, to: url)
            let isRead: @Sendable (String) -> Bool = { $0 != "excluded.ple" }

            var stock: ModelCheckpoint!
            try Self.withEnv(nil) {
                stock = try loadModelCheckpoint(urls: [url], isRead: isRead)
            }
            let before = MappedWeightResidency.snapshot()
            var mapped: ModelCheckpoint!
            try Self.withEnv("1") {
                mapped = try MappedWeightLoading.loadModelCheckpoint(
                    urls: [url], isRead: isRead)!
            }
            assertParity(stock, mapped)
            let after = MappedWeightResidency.snapshot()
            let readBytes = fixtures().reduce(0) { $0 + $1.bytes.count }
            #expect(after.mappedTensorBytes - before.mappedTensorBytes == readBytes)
            #expect(!mapped.weights.keys.contains("excluded.ple"))
        }

        @Test func malformedAndEmptyTensorFilesFallBack() throws {
            let dir = try makeTempDir()
            defer { try? FileManager.default.removeItem(at: dir) }
            let corrupt = dir.appendingPathComponent("corrupt.safetensors")
            try Data(repeating: 0, count: 32).write(to: corrupt)
            try Self.withEnv("1") {
                #expect(throws: MappedSafetensorsError.self) {
                    _ = try MappedWeightLoading.loadModelCheckpoint(
                        urls: [corrupt], isRead: { _ in true })
                }
                #expect(throws: Error.self) {
                    _ = try loadModelCheckpoint(urls: [corrupt], isRead: { _ in true })
                }
            }
            let empty = dir.appendingPathComponent("empty.safetensors")
            try writeSafetensors(
                [
                    TensorFixture(name: "e", dtype: "F32", shape: [0], bytes: Data()),
                    TensorFixture(
                        name: "v", dtype: "F32", shape: [1], bytes: Data([0, 0, 128, 63])),
                ], to: empty)
            try Self.withEnv("1") {
                let mapped = try MappedWeightLoading.loadModelCheckpoint(
                    urls: [empty], isRead: { _ in true })
                #expect(mapped == nil)
                let stock = try loadModelCheckpoint(urls: [empty], isRead: { _ in true })
                #expect(stock.weights["v"]?.shape == [1])
            }
        }
    }
}
