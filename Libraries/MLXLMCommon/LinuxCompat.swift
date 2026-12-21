// Copyright © 2026 Eigen Labs.
//
// Minimal shims for APIs absent from swift-corelibs-foundation on Linux.

import Foundation
import MLX

#if !canImport(os)

    /// No-op logger for systems without os.Logger.
    /// Messages are dropped. `LinuxLogMessage` accepts the same
    /// `\(value, privacy: .public)` interpolation as `OSLogMessage`, so the call
    /// sites are the same on every platform.
    public struct LinuxLogger: Sendable {
        public init(subsystem: String, category: String) {}

        public func info(_ message: LinuxLogMessage) {}
        public func debug(_ message: LinuxLogMessage) {}
        public func notice(_ message: LinuxLogMessage) {}
        public func warning(_ message: LinuxLogMessage) {}
        public func error(_ message: LinuxLogMessage) {}
    }

    /// Stand-in for `OSLogPrivacy`.
    public enum LinuxLogPrivacy: Sendable {
        case `public`
        case `private`
    }

    /// Stand-in for `OSLogMessage`. It keeps no text.
    public struct LinuxLogMessage: ExpressibleByStringInterpolation, Sendable {
        public struct StringInterpolation: StringInterpolationProtocol {
            public init(literalCapacity: Int, interpolationCount: Int) {}
            public mutating func appendLiteral(_ literal: String) {}
            public mutating func appendInterpolation<T>(
                _ value: T, privacy: LinuxLogPrivacy = .private
            ) {}
        }

        public init(stringLiteral value: String) {}
        public init(stringInterpolation: StringInterpolation) {}
    }

    /// Drop-in for `OSSignposter` (signposts disabled on Linux).
    public struct LinuxSignposter: Sendable {
        public init(subsystem: String, category: String) {}

        public var isEnabled: Bool { false }

        public func beginInterval(_ name: StaticString) -> LinuxSignpostIntervalState? { nil }

        public func endInterval(_ name: StaticString, _ state: LinuxSignpostIntervalState?) {}
    }

    public struct LinuxSignpostIntervalState: Sendable {}

#endif

#if os(Linux)
    import Dispatch
    package final class LinuxMutex: Sendable {
        private let lock = NSLock()
        package init() {}
        package func withLock<T>(_ body: () throws -> T) rethrows -> T {
            try lock.withLock(body)
        }
        package func withLockUnchecked<T>(_ body: () throws -> T) rethrows -> T {
            try lock.withLock(body)
        }
    }

    // Linux MLX does not expose Metal device queries or command buffer controls.
    extension GPU {
        public struct CommandBufferLimits: Sendable, Equatable {
            public var operations: Int
            public var megabytes: Int
            public init(operations: Int, megabytes: Int) {
                self.operations = operations
                self.megabytes = megabytes
            }
        }

        package static func withCommandBufferLimits<T>(
            _ limits: CommandBufferLimits, _ body: () throws -> T
        ) rethrows -> T {
            try body()
        }

        package struct DeviceInfo: Sendable {
            package let architecture = ""
            package let maxBufferSize = LMPlatformCompat.defaultMaxBufferSize
            package let maxRecommendedWorkingSetSize = 0
            package let memorySize = 0
        }

        package static func deviceInfo() -> DeviceInfo { DeviceInfo() }
    }

    @inline(__always)
    public func lmWallTimeNow() -> Double {
        Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000_000
    }

    public enum LMPlatformCompat {
        /// Conservative cap when `GPU.deviceInfo()` is unavailable (CUDA Linux).
        public static let defaultMaxBufferSize = 1_073_741_824

        /// Distinguish JSON booleans from integer 0/1 without CoreFoundation.
        public static func nsNumberIsBoolean(_ number: NSNumber) -> Bool {
            String(cString: number.objCType) == "c"
        }

    }
#else
    import CoreFoundation

    @inline(__always)
    public func lmWallTimeNow() -> CFAbsoluteTime {
        CFAbsoluteTimeGetCurrent()
    }

    public enum LMPlatformCompat {
        public static var defaultMaxBufferSize: Int {
            MLX.GPU.deviceInfo().maxBufferSize
        }

        public static func nsNumberIsBoolean(_ number: NSNumber) -> Bool {
            CFGetTypeID(number) == CFBooleanGetTypeID()
        }

    }
#endif

#if os(Linux)
    /// mlx-swift excludes GPU+Metal.swift on Linux, and that file owns the
    /// Gemma 4 expert-QMM route counters. The route is Metal-only, so on CUDA
    /// every snapshot reports an unrequested route with zero counts. `armed`
    /// follows clear-and-arm / snapshot-and-disarm so the armed-cell guard holds.
    extension GPU {
        package struct Gemma4ExpertQMMDiagnostics: Equatable, Sendable {
            package var requested = false
            package var aotAvailable = false
            package var naxAvailable = false
            package var armed = false
            package var attempts: UInt64 = 0
            package var hits: UInt64 = 0
            package var fallbackNAX: UInt64 = 0
            package var fallbackOuterRoute: UInt64 = 0
            package var fallbackQuantization: UInt64 = 0
            package var fallbackTopology: UInt64 = 0
            package var fallbackAssignmentCount: UInt64 = 0
            package var fallbackGeometry: UInt64 = 0
            package var fallbackMetallibUnavailable: UInt64 = 0
            package var fallbacks: UInt64 { 0 }
        }

        private static let diagnosticLock = NSLock()
        nonisolated(unsafe) private static var gemma4ExpertQMMArmed = false

        package static func gemma4ExpertQMMDiagnostics() -> Gemma4ExpertQMMDiagnostics {
            diagnosticLock.withLock { Gemma4ExpertQMMDiagnostics(armed: gemma4ExpertQMMArmed) }
        }

        package static func clearAndArmGemma4ExpertQMMDiagnostics() {
            diagnosticLock.withLock { gemma4ExpertQMMArmed = true }
        }

        package static func snapshotAndDisarmGemma4ExpertQMMDiagnostics() -> Gemma4ExpertQMMDiagnostics {
            diagnosticLock.lock()
            defer { gemma4ExpertQMMArmed = false; diagnosticLock.unlock() }
            return Gemma4ExpertQMMDiagnostics(armed: gemma4ExpertQMMArmed)
        }
    }
#endif
