import Foundation
import MLX
import Testing

@testable import MLXLMCommon

extension KernelTests {
    /// Bit-exact parity of the DARKBLOOM_MMAP_WEIGHTS loader with the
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
            try Self.withEnv("0") {
                stock = try loadModelCheckpoint(urls: [url], isRead: { _ in true })
                #expect(stock.mappedRangeHolders.isEmpty)
            }

            let before = MappedWeightResidency.snapshot()
            var first: ModelCheckpoint!
            try Self.withEnv("1") {
                first = try loadModelCheckpoint(urls: [url], isRead: { _ in true })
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
            try Self.withEnv("0") {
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

        private func writePageAlignedSingleTensorSafetensors(
            name: String, dtype: String, shape: [Int], bytes: Data, to url: URL,
            extraPadding: Int = 0
        ) throws {
            let pageSize = MappedSafetensorsIndex.defaultPageSize
            let header: [String: Any] = [
                "__metadata__": ["format": "pt"],
                name: [
                    "dtype": dtype, "shape": shape, "data_offsets": [0, bytes.count],
                ],
            ]
            var headerData = try JSONSerialization.data(withJSONObject: header)
            precondition(8 + headerData.count <= pageSize)
            let pad = pageSize - (8 + headerData.count) + extraPadding
            if pad > 0 {
                headerData.append(Data(repeating: 0x20, count: pad))
            }
            var data = Data()
            var length = UInt64(headerData.count).littleEndian
            withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
            data.append(headerData)
            data.append(bytes)
            try data.write(to: url)
        }

        @Test func gemmaLayerScalarAtHalfwordOffsetUsesOwnedStorage() throws {
            let dir = try makeTempDir()
            defer { try? FileManager.default.removeItem(at: dir) }
            let url = dir.appendingPathComponent("scalar.safetensors")
            let key = "language_model.model.layers.10.layer_scalar"
            try writePageAlignedSingleTensorSafetensors(
                name: key, dtype: "BF16", shape: [1], bytes: Data([0x80, 0x3F]),
                to: url, extraPadding: 14)
            try Self.withEnv("1") {
                let before = MappedWeightResidency.snapshot()
                let checkpoint = try loadModelCheckpoint(urls: [url], isRead: { _ in true })
                let scalar = try #require(checkpoint.weights[key])
                #expect(MappedWeightResidency.snapshot().copyFallbackBytes == before.copyFallbackBytes + 2)
                #expect(scalar.asType(.float32).item(Float.self) == 1)
                #if canImport(Metal)
                if Device.defaultDevice().deviceType == .gpu {
                    let read = MLXFast.metalKernel(
                        name: "mapped_gemma_scalar", inputNames: ["ls"], outputNames: ["y"],
                        source: "y[0] = float(ls[0]);")
                    let result = read(
                        [scalar], grid: (1, 1, 1), threadGroup: (1, 1, 1),
                        outputShapes: [[1]], outputDTypes: [.float32])
                    #expect(result[0].item(Float.self) == 1)
                }
                #endif
            }
        }

        @Test func mappedBackingSurvivesSanitizeBF16AndMaterialization() throws {
            let dir = try makeTempDir()
            defer {
                MappedWeightResidency.releaseParkedMappings()
                try? FileManager.default.removeItem(at: dir)
            }
            let url = dir.appendingPathComponent("tied.safetensors")
            try writePageAlignedSingleTensorSafetensors(
                name: "model.embed_tokens.weight", dtype: "F16", shape: [2, 4],
                bytes: Data([0, 60, 0, 64, 0, 66, 0, 68, 0, 60, 0, 64, 0, 66, 0, 68]), to: url)
            try Self.withEnv("1") {
                func prepare() throws -> (MLXArray, MLXArray) {
                    var checkpoint = try loadModelCheckpoint(urls: [url], isRead: { _ in true })
                    weak var holder = checkpoint.mappedRangeHolders.first
                    #expect(holder != nil)
                    checkpoint = try checkpoint.mapNames { _ in "embed_tokens.weight" }
                    let tied = try #require(checkpoint.weights["embed_tokens.weight"])
                    let converted = (tied * Float16(2)).asType(.bfloat16)
                    checkpoint.weights.removeAll()
                    withExtendedLifetime(checkpoint.mappedRangeHolders) {
                        eval(tied, converted)
                        #expect(holder != nil)
                    }
                    return (tied, converted)
                }
                let (tied, converted) = try prepare()
                MappedWeightResidency.releaseParkedMappings()
                #expect(tied.asType(.float32).asArray(Float.self) == [1, 2, 3, 4, 1, 2, 3, 4])
                #expect(converted.asType(.float32).asArray(Float.self) == [2, 4, 6, 8, 2, 4, 6, 8])
            }
        }

        /// Regression test for `[CARBON-P1-2]`: a single page-aligned full-range
        /// tensor transformed in place (`sanitize(weights:)` arithmetic) must
        /// never donate or mutate the cached `MappedRange` bytes across warm
        /// reloads or concurrent loaders.
        @Test func inPlaceSanitizeOnFullRangeTensorDoesNotMutateCachedMapping() throws {
            let dir = try makeTempDir()
            defer {
                _ = MappedWeightResidency.releaseParkedMappings()
                try? FileManager.default.removeItem(at: dir)
            }
            _ = MappedWeightResidency.releaseParkedMappings()

            let pageSize = MappedSafetensorsIndex.defaultPageSize
            let elementCount = pageSize / MemoryLayout<Float>.size
            var rawBytes = Data(capacity: pageSize)
            for i in 0 ..< elementCount {
                var bits = Float(i + 1).bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { rawBytes.append(contentsOf: $0) }
            }
            let url = dir.appendingPathComponent("solo-full-range.safetensors")
            try writePageAlignedSingleTensorSafetensors(
                name: "solo.weight", dtype: "F32", shape: [elementCount], bytes: rawBytes, to: url)

            let index = try MappedSafetensorsIndex.parse(fileURL: url)
            let ranges = index.pageAlignedRanges(for: index.tensors)
            #expect(ranges.count == 1)
            let soloTensor = try #require(index.tensors.first)
            #expect(ranges[0].offsetInRange(of: soloTensor, dataStart: index.dataStart) == 0)
            #expect(soloTensor.byteCount == ranges[0].length)

            var stock: ModelCheckpoint!
            try Self.withEnv("0") {
                stock = try loadModelCheckpoint(urls: [url], isRead: { _ in true })
            }
            let stockWeight = try #require(stock.weights["solo.weight"])
            eval(stockWeight)
            let originalBytes: Data = stockWeight.asData().data
            let expectedScaled = stockWeight * Float(3.0)
            eval(expectedScaled)
            let expectedScaledBytes: Data = expectedScaled.asData().data

            var first: ModelCheckpoint!
            var concurrent: ModelCheckpoint!
            try Self.withEnv("1") {
                first = try MappedWeightLoading.loadModelCheckpoint(
                    urls: [url], isRead: { _ in true })!
                #expect(first.mappedRangeHolders.count == 1)

                // Simulate `sanitize(weights:)` replacing the sole full-range
                // tensor with a same-itemsize arithmetic transform in place,
                // dropping the original view before `eval`.
                do {
                    let original = try #require(first.weights["solo.weight"])
                    first.weights["solo.weight"] = original * Float(3.0)
                }
                let transformed = try #require(first.weights["solo.weight"])
                eval(transformed)
                #expect(transformed.asData().data == expectedScaledBytes)

                // Concurrent load while `first` is active shares the active
                // base buffer and must observe the original unmutated bytes.
                let beforeConcurrent = MappedWeightResidency.snapshot()
                concurrent = try MappedWeightLoading.loadModelCheckpoint(
                    urls: [url], isRead: { _ in true })!
                let afterConcurrent = MappedWeightResidency.snapshot()
                #expect(afterConcurrent.mapReuses > beforeConcurrent.mapReuses)
                #expect(afterConcurrent.mappedRangesCreated == beforeConcurrent.mappedRangesCreated)
                let concurrentWeight = try #require(concurrent.weights["solo.weight"])
                eval(concurrentWeight)
                #expect(concurrentWeight.asData().data == originalBytes)
            }

            // Drop both active checkpoints so the mapping parks, then warm-reload
            // and verify the parked `MappedRange` bytes were never mutated.
            first = nil
            concurrent = nil
            var parked = MappedWeightResidency.snapshot()
            for _ in 0 ..< 200 where parked.parkedRanges == 0 {
                Thread.sleep(forTimeInterval: 0.005)
                parked = MappedWeightResidency.snapshot()
            }
            #expect(parked.parkedRanges >= 1, "dropped mapping should park: \(parked)")

            let beforeWarm = MappedWeightResidency.snapshot()
            var reloaded: ModelCheckpoint!
            try Self.withEnv("1") {
                reloaded = try MappedWeightLoading.loadModelCheckpoint(
                    urls: [url], isRead: { _ in true })!
            }
            let afterWarm = MappedWeightResidency.snapshot()
            #expect(afterWarm.mapReuses > beforeWarm.mapReuses)
            #expect(afterWarm.mappedRangesCreated == beforeWarm.mappedRangesCreated)
            let reloadedWeight = try #require(reloaded.weights["solo.weight"])
            eval(reloadedWeight)
            #expect(reloadedWeight.asData().data == originalBytes)

            // Drop `reloaded` (dropping its `activeBase`) while keeping one
            // evaluated tensor alive (`activeOwnerCount == 1`, `activeBase == nil`).
            // A concurrent loader must NOT wrap the same raw pointer a second
            // time; it gets an isolated private mapping instead.
            var liveTensor: MLXArray? = reloadedWeight
            reloaded = nil
            let beforeIsolated = MappedWeightResidency.snapshot()
            var isolated: ModelCheckpoint!
            try Self.withEnv("1") {
                isolated = try MappedWeightLoading.loadModelCheckpoint(
                    urls: [url], isRead: { _ in true })!
            }
            let afterIsolated = MappedWeightResidency.snapshot()
            #expect(afterIsolated.mappedRangesCreated > beforeIsolated.mappedRangesCreated)
            let isolatedTransformed = try #require(isolated.weights["solo.weight"]) * Float(5.0)
            isolated.weights["solo.weight"] = isolatedTransformed
            eval(isolatedTransformed)
            #expect(liveTensor?.asData().data == originalBytes)
            isolated = nil
            liveTensor = nil
            _ = stock
        }
    }
}
