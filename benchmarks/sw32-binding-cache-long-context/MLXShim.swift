// Minimal host-only MLXArray shim for the SW-32 long-context harness.
//
// The real `PagedSegmentBindingCache` constructs `MLXArray(bounds)` and
// `MLXArray(valueOffsets)` from host arrays. This module keeps those arrays in
// host memory so the production cache source compiles and runs unchanged
// without MLX/Metal. It deliberately does not model GPU upload or kernel work;
// `host-receipt.json` labels every measurement as host-only.

public struct MLXArray: Sendable {
    public enum Storage: Sendable {
        case int32([Int32])
        case int64([Int64])
    }

    public let storage: Storage

    public init(_ values: [Int32]) {
        storage = .int32(values)
    }

    public init(_ values: [Int64]) {
        storage = .int64(values)
    }

    public var int32Values: [Int32]? {
        if case .int32(let values) = storage { return values }
        return nil
    }

    public var int64Values: [Int64]? {
        if case .int64(let values) = storage { return values }
        return nil
    }
}
