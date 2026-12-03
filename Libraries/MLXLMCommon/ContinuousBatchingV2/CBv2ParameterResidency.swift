// Copyright © 2026 Eigen Labs.
//
// Model-lifetime GPU residency (`MTLResidencySet` + `mlock`) of a model's or
// drafter's parameter buffers, with explicit release on model unload / deinit.

import Cmlx
import Darwin
import Foundation
import MLX
import Metal
import os

/// A steppable model or drafter whose parameter buffers stay resident while
/// the owning storage is loaded. `residentParameterKey` names the storage, not
/// the wrapper, so adapters rebuilt per engine share one registration, and the
/// storage's `deinit` calls `CBv2ParameterResidency.release(key:)` to end
/// residency and `munlock` every pinned range.
public protocol CBv2ResidentParametersProviding: AnyObject {
    var residentParameterKey: ObjectIdentifier { get }
    /// Evaluated parameter arrays. Unevaluated arrays are skipped.
    func residentParameterArrays() -> [MLXArray]
}

/// The parameter buffers of each provider are added once to committed Metal
/// residency sets, locked in memory (`mlock`), and requested resident while the
/// provider's backing storage is loaded. Every later engine build requests the
/// same sets again on a background queue, before its first step, so residency
/// the OS dropped while idle is restored off the step path. When the owning
/// model or drafter unloads (`deinit`), `release(key:)` ends residency,
/// removes all allocations, commits the empty sets, calls `munlock` on every
/// locked range, and drops retained buffer references so reloads never leak
/// pinned memory. `CBV2_PARAMETER_RESIDENCY=0` turns it off.
public enum CBv2ParameterResidency {
    static let enabled =
        ProcessInfo.processInfo.environment["CBV2_PARAMETER_RESIDENCY"] != "0"

    private typealias BackingLookup =
        @convention(c) (UnsafeMutableRawPointer) -> UnsafeMutableRawPointer?

    /// Optional runtime lookup for `cbv2_array_backing` if the linked Cmlx
    /// exports it; when absent, `CBv2ParameterResidency` uses Cmlx's public
    /// `mlx_array_get_buffer_info` + `mlx_array_data_uint8` with zero-copy
    /// `MTLBuffer` aliasing (`makeBuffer(bytesNoCopy:...)`) + `mlock`/`munlock`.
    private static let backingLookup: BackingLookup? = {
        guard let sym = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "cbv2_array_backing")
        else { return nil }
        return unsafeBitCast(sym, to: BackingLookup.self)
    }()

    private struct LockedRange {
        let base: UnsafeMutableRawPointer
        let length: Int
    }

    private final class Registration: @unchecked Sendable {
        let arrays: [MLXArray]
        /// Retain any wrapper `MTLBuffer` objects until `endResidency` completes.
        let buffers: [AnyObject]
        /// `MTLResidencySet` values (macOS 15+), held untyped so the type does
        /// not need an availability annotation; used only behind `#available`.
        let sets: [AnyObject]
        let lockedRanges: [LockedRange]
        var engineLeases = 0
        var released = false

        var lockedBytes: Int {
            lockedRanges.reduce(0) { $0 + $1.length }
        }

        init(
            arrays: [MLXArray], buffers: [AnyObject], sets: [AnyObject],
            lockedRanges: [LockedRange]
        ) {
            self.arrays = arrays
            self.buffers = buffers
            self.sets = sets
            self.lockedRanges = lockedRanges
        }

        func teardown() {
            guard !released else { return }
            released = true
            if #available(macOS 15.0, iOS 18.0, *) {
                for setObj in sets {
                    let set = setObj as! any MTLResidencySet
                    set.endResidency()
                    set.removeAllAllocations()
                    set.commit()
                }
            }
            for range in lockedRanges {
                _ = munlock(range.base, range.length)
            }
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var registrations: [ObjectIdentifier: Registration] = [:]
    nonisolated(unsafe) private static var totalReleases = 0
    private static let queue = DispatchQueue(
        label: "cbv2.parameter.residency", qos: .userInitiated)

    /// Test hooks inspecting live residency state.
    public static var activeRegistrationCount: Int {
        lock.withLock { registrations.count }
    }

    public static var activeResidencySetCount: Int {
        lock.withLock { registrations.values.reduce(0) { $0 + $1.sets.count } }
    }

    public static var lockedByteCount: Int {
        lock.withLock { registrations.values.reduce(0) { $0 + $1.lockedBytes } }
    }

    public static var releaseCount: Int {
        lock.withLock { totalReleases }
    }

    /// Registers each provider among `owners` once, then (re)requests every
    /// registered set of those owners.
    public static func prepare(_ owners: [AnyObject]) {
        _ = acquire(owners, trackLease: false)
    }

    /// Registers each provider among `owners` (or reuses an existing registration),
    /// increments its engine lease count, and returns the leased keys so the
    /// owning `EngineV2` can call `releaseLeases(_:)` on shutdown / deinit.
    @discardableResult
    public static func acquire(_ owners: [AnyObject], trackLease: Bool = true) -> [ObjectIdentifier]
    {
        guard enabled else { return [] }
        guard #available(macOS 15.0, iOS 18.0, *) else { return [] }
        var acquiredKeys: [ObjectIdentifier] = []
        for owner in owners {
            guard let provider = owner as? any CBv2ResidentParametersProviding else { continue }
            let key = provider.residentParameterKey
            let existing: Registration? = lock.withLock {
                guard let reg = registrations[key] else { return nil }
                if trackLease { reg.engineLeases += 1 }
                return reg
            }
            if let existing {
                if trackLease { acquiredKeys.append(key) }
                queue.async {
                    lock.withLock {
                        guard !existing.released else { return }
                        for set in existing.sets {
                            (set as! any MTLResidencySet).requestResidency()
                        }
                    }
                }
                continue
            }
            guard let registration = register(provider.residentParameterArrays()) else {
                continue
            }
            if trackLease { registration.engineLeases = 1 }
            let duplicate: Registration? = lock.withLock {
                if let current = registrations[key] {
                    if trackLease { current.engineLeases += 1 }
                    return registration
                }
                registrations[key] = registration
                return nil
            }
            duplicate?.teardown()
            if trackLease { acquiredKeys.append(key) }
        }
        return acquiredKeys
    }

    /// Decrements the engine lease count for each key and tears down residency
    /// (`endResidency` + `removeAllAllocations` + `commit` + `munlock`) as soon
    /// as the last engine lease for that key is released.
    public static func releaseLeases(_ keys: [ObjectIdentifier]) {
        guard !keys.isEmpty else { return }
        var toDrop: [Registration] = []
        lock.withLock {
            for key in keys {
                guard let existing = registrations[key] else { continue }
                existing.engineLeases = max(0, existing.engineLeases - 1)
                if existing.engineLeases == 0 {
                    registrations.removeValue(forKey: key)
                    existing.teardown()
                    totalReleases &+= 1
                    toDrop.append(existing)
                }
            }
        }
        _ = toDrop
    }

    /// Releases residency sets and unlocks (`munlock`) all pinned pages for
    /// `key`. Idempotent; safe to call from a model or drafter `deinit`.
    public static func release(key: ObjectIdentifier) {
        let removed: Registration? = lock.withLock {
            guard let existing = registrations.removeValue(forKey: key) else { return nil }
            existing.teardown()
            totalReleases &+= 1
            return existing
        }
        _ = removed
    }

    /// Convenience release accepting a provider instance.
    public static func release(_ provider: any CBv2ResidentParametersProviding) {
        release(key: provider.residentParameterKey)
    }

    @available(macOS 15.0, iOS 18.0, *)
    private static func register(_ arrays: [MLXArray]) -> Registration? {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        let pageSize = max(Int(sysconf(_SC_PAGESIZE)), 4096)
        // Bounded sets, as MLX bounds its own (a 5% share of the working set).
        let cap = max(Int(device.recommendedMaxWorkingSetSize / 20), 64 << 20)
        var seenPointers = Set<UInt>()
        var seenObjects = Set<ObjectIdentifier>()
        var groups: [[any MTLBuffer]] = [[]]
        var groupBytes = 0
        var kept: [MLXArray] = []
        var retainedBuffers: [AnyObject] = []
        var lockedRanges: [LockedRange] = []

        for array in arrays {
            if let backingLookup, let opaque = array.ctx.ctx, let pointer = backingLookup(opaque),
                let buffer = Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue()
                    as? any MTLBuffer,
                buffer.length > 0, buffer.heap == nil,
                seenObjects.insert(ObjectIdentifier(buffer)).inserted
            {
                kept.append(array)
                retainedBuffers.append(buffer)
                if groupBytes + buffer.length > cap, !groups[groups.count - 1].isEmpty {
                    groups.append([])
                    groupBytes = 0
                }
                groups[groups.count - 1].append(buffer)
                groupBytes += buffer.length
                if buffer.storageMode == .shared {
                    let base = buffer.contents()
                    if mlock(base, buffer.length) == 0 {
                        lockedRanges.append(LockedRange(base: base, length: buffer.length))
                    }
                }
                continue
            }

            var available = false
            var allocatedBytes = 0
            var dataOffset = 0
            var dataElements = 0
            var rowContiguous = false
            var unique = false
            guard
                mlx_array_get_buffer_info(
                    &available, &allocatedBytes, &dataOffset, &dataElements,
                    &rowContiguous, &unique, array.ctx) == 0,
                available, allocatedBytes >= pageSize,
                let rawData = mlx_array_data_uint8(array.ctx)
            else { continue }

            let baseAddr = UInt(bitPattern: rawData) &- UInt(dataOffset)
            guard baseAddr != 0, baseAddr % UInt(pageSize) == 0 else { continue }
            let alignedLength = (allocatedBytes / pageSize) * pageSize
            guard alignedLength >= pageSize, seenPointers.insert(baseAddr).inserted else {
                continue
            }
            guard let basePtr = UnsafeMutableRawPointer(bitPattern: baseAddr) else { continue }
            guard
                let aliasBuffer = device.makeBuffer(
                    bytesNoCopy: basePtr, length: alignedLength,
                    options: .storageModeShared, deallocator: nil)
            else { continue }

            kept.append(array)
            retainedBuffers.append(aliasBuffer)
            if groupBytes + alignedLength > cap, !groups[groups.count - 1].isEmpty {
                groups.append([])
                groupBytes = 0
            }
            groups[groups.count - 1].append(aliasBuffer)
            groupBytes += alignedLength
            if mlock(basePtr, alignedLength) == 0 {
                lockedRanges.append(LockedRange(base: basePtr, length: alignedLength))
            }
        }

        guard !kept.isEmpty else { return nil }
        var sets: [any MTLResidencySet] = []
        for group in groups where !group.isEmpty {
            let descriptor = MTLResidencySetDescriptor()
            descriptor.initialCapacity = group.count
            guard let set = try? device.makeResidencySet(descriptor: descriptor) else { break }
            for buffer in group {
                set.addAllocation(buffer)
            }
            set.commit()
            set.requestResidency()
            sets.append(set)
        }
        guard !sets.isEmpty else {
            for range in lockedRanges {
                _ = munlock(range.base, range.length)
            }
            return nil
        }
        return Registration(
            arrays: kept, buffers: retainedBuffers, sets: sets.map { $0 as AnyObject },
            lockedRanges: lockedRanges)
    }
}

// MARK: - Engine work interval

/// Opt-in scheduling hint (`CBV2_ENGINE_WORK_INTERVAL=1`) keeping each round's
/// host work on a performance core via macOS's public `AudioWorkIntervalCreate`
/// workgroup API. Off by default so shared daemon / multi-tenant thread
/// scheduling is unchanged unless explicitly opted in.
final class CBv2EngineWorkInterval: @unchecked Sendable {
    static let enabled: Bool = {
        let value = ProcessInfo.processInfo.environment["CBV2_ENGINE_WORK_INTERVAL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(value ?? "")
    }()

    /// The interval's deadline after the readback (4 ms), in mach absolute time.
    private static let deadlineTicks: UInt64 = {
        var info = mach_timebase_info_data_t()
        guard mach_timebase_info(&info) == KERN_SUCCESS, info.numer > 0 else { return 96_000 }
        return 4_000_000 * UInt64(info.denom) / UInt64(info.numer)
    }()

    private typealias Create =
        @convention(c) (UnsafePointer<CChar>, UInt32, UnsafeMutableRawPointer?) ->
        UnsafeMutableRawPointer?

    private static let create: Create? = {
        guard enabled else { return nil }
        _ = dlopen("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", RTLD_NOW)
        guard let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "AudioWorkIntervalCreate")
        else { return nil }
        return unsafeBitCast(symbol, to: Create.self)
    }()

    /// `OS_CLOCK_MACH_ABSOLUTE_TIME` from <os/clock.h>.
    private static let machAbsoluteClock: UInt32 = 32

    private let interval: WorkGroup?
    private var token: WorkGroup.JoinToken?
    private var joinedThread: pthread_t?
    private var started = false

    init() {
        interval = Self.create
            .flatMap { $0("com.eigen.cbv2.engine", Self.machAbsoluteClock, nil) }
            .map { Unmanaged<WorkGroup>.fromOpaque($0).takeRetainedValue() }
    }

    /// Joins the calling thread for one engine step. Returns whether it joined;
    /// only a step that joined calls `stepEnded`.
    func stepBegan() -> Bool {
        guard let interval, token == nil else { return false }
        token = interval.join()
        joinedThread = pthread_self()
        return true
    }

    /// The readback returned (or the step has none): the host work starts now.
    /// A no-op once this step's interval has started.
    func hostWorkBegan() {
        guard let interval, token != nil, !started, let joinedThread,
            pthread_equal(joinedThread, pthread_self()) != 0
        else { return }
        let now = mach_absolute_time()
        interval.start(at: now, deadline: now &+ Self.deadlineTicks)
        started = true
    }

    func stepEnded() {
        guard let interval, let token else { return }
        if started {
            interval.finish()
            started = false
        }
        interval.leave(token: token)
        self.token = nil
        joinedThread = nil
    }
}
