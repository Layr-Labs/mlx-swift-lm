// Copyright © 2026 Eigen Labs.
//
// Header/range reader for a memory-mapped safetensors weight loader.
//
// Foundation only so it is unit-testable without MLX or a GPU and so the
// MLX-dependent mapping wrapper can fall back to the stock loader on any
// malformed or unsupported file without changing load errors.

import Foundation

#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

public enum MappedSafetensorsError: Error, Equatable, Sendable {
    case malformedHeader(String)
    case unsupportedDType(String)
    case emptyTensor(String)
    case outOfBounds(String)
    case fileUnreadable(String)
}

/// Parsed safetensors header: tensor byte ranges relative to the file's data
/// start, metadata, and page-aligned read ranges for mmap.
public struct MappedSafetensorsIndex: Equatable, Sendable {
    public enum DType: String, Equatable, Sendable, CaseIterable {
        case F32, F16, BF16, I64, I32, I16, I8, U64, U32, U16, U8, BOOL, C64,
            F8_E4M3, F8_E8M0

        public var byteSize: Int {
            switch self {
            case .F32, .I32, .U32: 4
            case .F16, .BF16, .I16, .U16: 2
            case .I64, .U64, .C64: 8
            case .I8, .U8, .BOOL, .F8_E4M3, .F8_E8M0: 1
            }
        }
    }

    public struct Tensor: Equatable, Sendable {
        public let name: String
        public let dtype: DType
        public let shape: [Int]
        /// Byte offset relative to the data section (8 + headerLength).
        public let dataOffset: Int
        public let byteCount: Int

        public func absoluteOffset(dataStart: Int) -> Int {
            dataStart + dataOffset
        }

        /// True when a zero-copy dtype view of the mapped bytes keeps a
        /// whole-element offset (MLX's View eval shares the buffer only then).
        public var isZeroCopyAligned: Bool {
            dataOffset % dtype.byteSize == 0
        }
    }

    public struct MappedRange: Equatable, Sendable {
        /// Page-aligned file offset of this mapping.
        public let fileOffset: Int
        /// Page-multiple mapped length.
        public let length: Int
        public let tensors: [Tensor]

        public func offsetInRange(of tensor: Tensor, dataStart: Int) -> Int {
            tensor.absoluteOffset(dataStart: dataStart) - fileOffset
        }
    }

    public static let maximumHeaderLength = 100_000_000
    public let headerLength: Int
    public let dataStart: Int
    public let fileSize: Int
    public let metadata: [String: String]
    public let tensors: [Tensor]
    public let tensorByName: [String: Tensor]

    static func isJSONBoolean(_ number: NSNumber) -> Bool {
        let type = String(cString: number.objCType)
        return type == "c" || type == "B"
    }

    /// True when MLX's Swift shape conversion (Int32) can represent this
    /// tensor. The mapped loader returns nil and lets the stock loader run
    /// otherwise, before constructing any Swift MLX shape.
    public static func fitsMLXShape(_ tensor: Tensor) -> Bool {
        tensor.byteCount <= Int(Int32.max)
            && tensor.shape.allSatisfy { $0 <= Int(Int32.max) }
    }

    /// Parse the complete header from a file without mapping its payload.
    public static func parse(fileURL: URL) throws -> MappedSafetensorsIndex {
        let fileSize: Int
        do {
            let handle = try FileHandle(forReadingFrom: fileURL)
            defer { try? handle.close() }
            let lengthData = try handle.read(upToCount: 8) ?? Data()
            guard lengthData.count == 8 else {
                throw MappedSafetensorsError.malformedHeader(
                    "file shorter than 8-byte header length")
            }
            let rawHeaderLength = lengthData.withUnsafeBytes {
                $0.loadUnaligned(as: UInt64.self)
            }.littleEndian
            guard rawHeaderLength > 0,
                rawHeaderLength < UInt64(maximumHeaderLength)
            else {
                throw MappedSafetensorsError.malformedHeader(
                    "invalid header length \(rawHeaderLength)")
            }
            var sb = stat()
            guard fstat(handle.fileDescriptor, &sb) == 0 else {
                throw MappedSafetensorsError.fileUnreadable(
                    "fstat failed: \(String(cString: strerror(errno)))")
            }
            guard (sb.st_mode & S_IFMT) == S_IFREG else {
                throw MappedSafetensorsError.fileUnreadable(
                    "safetensors path is not a regular file")
            }
            guard sb.st_size >= 0, let size = Int(exactly: sb.st_size) else {
                throw MappedSafetensorsError.fileUnreadable("invalid file size")
            }
            fileSize = size
            guard fileSize >= 8, rawHeaderLength <= UInt64(fileSize - 8) else {
                throw MappedSafetensorsError.malformedHeader(
                    "header length \(rawHeaderLength) exceeds file size \(fileSize)")
            }
            let headerLength = Int(rawHeaderLength)
            let headerData = try handle.read(upToCount: headerLength) ?? Data()
            guard headerData.count == headerLength else {
                throw MappedSafetensorsError.malformedHeader("short header read")
            }
            return try parse(headerJSON: headerData, fileSize: fileSize)
        } catch let error as MappedSafetensorsError {
            throw error
        } catch {
            throw MappedSafetensorsError.fileUnreadable(String(describing: error))
        }
    }

    /// Parse JSON header bytes (without the 8-byte prefix) against a file size.
    public static func parse(headerJSON: Data, fileSize: Int) throws -> MappedSafetensorsIndex {
        guard headerJSON.count > 0, headerJSON.count < maximumHeaderLength else {
            throw MappedSafetensorsError.malformedHeader(
                "invalid header length \(headerJSON.count)")
        }
        let dataStart = 8 + headerJSON.count
        guard fileSize >= dataStart else {
            throw MappedSafetensorsError.malformedHeader(
                "header length \(headerJSON.count) exceeds file size \(fileSize)")
        }
        let object: Any
        do {
            object = try JSONSerialization.jsonObject(with: headerJSON)
        } catch {
            throw MappedSafetensorsError.malformedHeader("header is not JSON: \(error)")
        }
        guard let header = object as? [String: Any] else {
            throw MappedSafetensorsError.malformedHeader("header is not an object")
        }
        var metadata: [String: String] = [:]
        var tensors: [Tensor] = []
        for (name, rawValue) in header {
            if name == "__metadata__" {
                guard let rawMetadata = rawValue as? [String: Any] else {
                    throw MappedSafetensorsError.malformedHeader("__metadata__ is not an object")
                }
                for (key, value) in rawMetadata {
                    guard let string = value as? String else {
                        throw MappedSafetensorsError.malformedHeader(
                            "__metadata__[\(key)] is not a string")
                    }
                    metadata[key] = string
                }
                continue
            }
            guard let entry = rawValue as? [String: Any] else {
                throw MappedSafetensorsError.malformedHeader("tensor \(name) is not an object")
            }
            guard let dtypeString = entry["dtype"] as? String else {
                throw MappedSafetensorsError.malformedHeader("tensor \(name) has no dtype")
            }
            guard let dtype = DType(rawValue: dtypeString) else {
                throw MappedSafetensorsError.unsupportedDType(dtypeString)
            }
            guard let rawShape = entry["shape"] as? [Any] else {
                throw MappedSafetensorsError.malformedHeader("tensor \(name) has no shape")
            }
            var shape: [Int] = []
            for dimValue in rawShape {
                guard let number = dimValue as? NSNumber, !Self.isJSONBoolean(number),
                    number.intValue >= 0,
                    Double(number.intValue) == number.doubleValue
                else {
                    throw MappedSafetensorsError.malformedHeader(
                        "tensor \(name) has an invalid shape dimension")
                }
                shape.append(number.intValue)
            }
            guard let rawOffsets = entry["data_offsets"] as? [Any],
                rawOffsets.count == 2,
                let startNumber = rawOffsets[0] as? NSNumber,
                let endNumber = rawOffsets[1] as? NSNumber,
                !Self.isJSONBoolean(startNumber), !Self.isJSONBoolean(endNumber),
                Double(startNumber.intValue) == startNumber.doubleValue,
                Double(endNumber.intValue) == endNumber.doubleValue
            else {
                throw MappedSafetensorsError.malformedHeader(
                    "tensor \(name) has invalid data_offsets")
            }
            let start = startNumber.intValue
            let end = endNumber.intValue
            guard start >= 0, end >= start else {
                throw MappedSafetensorsError.malformedHeader(
                    "tensor \(name) has negative or reversed data_offsets")
            }
            var expectedBytes = dtype.byteSize
            for dim in shape {
                let (product, overflow) = expectedBytes.multipliedReportingOverflow(by: dim)
                guard !overflow else {
                    throw MappedSafetensorsError.malformedHeader(
                        "tensor \(name) byte size overflows")
                }
                expectedBytes = product
            }
            guard end - start == expectedBytes else {
                throw MappedSafetensorsError.malformedHeader(
                    "tensor \(name) data_offsets span \(end - start) bytes, expected \(expectedBytes)"
                )
            }
            let (absoluteEnd, overflow) = dataStart.addingReportingOverflow(end)
            guard !overflow, absoluteEnd <= fileSize else {
                throw MappedSafetensorsError.outOfBounds(
                    "tensor \(name) ends at \(absoluteEnd), file is \(fileSize) bytes")
            }
            tensors.append(
                Tensor(
                    name: name, dtype: dtype, shape: shape, dataOffset: start,
                    byteCount: expectedBytes))
        }
        tensors.sort { $0.name < $1.name }
        let byName = Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, $0) })
        return MappedSafetensorsIndex(
            headerLength: headerJSON.count, dataStart: dataStart, fileSize: fileSize,
            metadata: metadata, tensors: tensors, tensorByName: byName)
    }

    /// Group read tensors into the fewest page-aligned ranges that cover only
    /// the selected tensors' bytes (and at most one page of slack at each end
    /// of a run). Adjacent runs merge. Excluded tensors (for example Qwen4's
    /// SSD-backed PLE table) are not mapped or charged.
    public static let defaultMaxRangeBytes = 1 << 30

    public func pageAlignedRanges(
        for tensors: [Tensor],
        pageSize: Int = MappedSafetensorsIndex.defaultPageSize,
        maxRangeBytes: Int = MappedSafetensorsIndex.defaultMaxRangeBytes
    ) -> [MappedRange] {
        let page = max(1, pageSize)
        let nonEmpty = tensors.filter { $0.byteCount > 0 }
            .sorted { lhs, rhs in
                let l = lhs.absoluteOffset(dataStart: dataStart)
                let r = rhs.absoluteOffset(dataStart: dataStart)
                if l != r { return l < r }
                return lhs.name < rhs.name
            }
        var ranges: [MappedRange] = []
        var runStart = 0
        var runEnd = 0
        var runTensors: [Tensor] = []
        func alignDown(_ value: Int) -> Int { value - value % page }
        func alignUp(_ value: Int) -> Int {
            let rem = value % page
            return rem == 0 ? value : value + (page - rem)
        }
        func flush() {
            guard !runTensors.isEmpty, runEnd > runStart else { return }
            ranges.append(
                MappedRange(fileOffset: runStart, length: runEnd - runStart, tensors: runTensors))
            runTensors = []
        }
        let maxBytes = max(alignUp(maxRangeBytes), page)
        for tensor in nonEmpty {
            let absoluteStart = tensor.absoluteOffset(dataStart: dataStart)
            let absoluteEnd = absoluteStart + tensor.byteCount
            let start = alignDown(absoluteStart)
            let end = alignUp(absoluteEnd)
            if runTensors.isEmpty {
                runStart = start
                runEnd = end
                runTensors = [tensor]
            } else if start <= runEnd, max(runEnd, end) - runStart <= maxBytes {
                runEnd = max(runEnd, end)
                runTensors.append(tensor)
            } else {
                flush()
                runStart = start
                runEnd = end
                runTensors = [tensor]
            }
        }
        flush()
        return ranges
    }

    public static let defaultPageSize: Int = {
        #if canImport(Darwin)
        return Int(getpagesize())
        #elseif canImport(Glibc)
        return Int(sysconf(Int32(_SC_PAGESIZE)))
        #else
        return 16_384
        #endif
    }()
}

/// Stat identity used to invalidate a cached mapping when a shard is replaced
/// or rewritten in place. A mapping is never reused across a different inode,
/// size or mtime.
public struct MappedFileFingerprint: Hashable, Sendable {
    public let device: UInt64
    public let inode: UInt64
    public let size: Int64
    public let mtimeSeconds: Int64
    public let mtimeNanoseconds: Int64

    public static func current(of url: URL) throws -> MappedFileFingerprint {
        #if canImport(Darwin)
        var info = stat()
        guard stat(url.path, &info) == 0 else {
            throw MappedSafetensorsError.fileUnreadable("stat failed for \(url.path)")
        }
        return MappedFileFingerprint(
            device: UInt64(info.st_dev), inode: UInt64(info.st_ino),
            size: Int64(info.st_size), mtimeSeconds: Int64(info.st_mtimespec.tv_sec),
            mtimeNanoseconds: Int64(info.st_mtimespec.tv_nsec))
        #elseif canImport(Glibc)
        var info = stat()
        guard stat(url.path, &info) == 0 else {
            throw MappedSafetensorsError.fileUnreadable("stat failed for \(url.path)")
        }
        return MappedFileFingerprint(
            device: UInt64(info.st_dev), inode: UInt64(info.st_ino),
            size: Int64(info.st_size), mtimeSeconds: Int64(info.st_mtim.tv_sec),
            mtimeNanoseconds: Int64(info.st_mtim.tv_nsec))
        #else
        throw MappedSafetensorsError.fileUnreadable("stat unavailable")
        #endif
    }
}
