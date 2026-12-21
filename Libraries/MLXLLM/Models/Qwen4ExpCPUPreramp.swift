// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLXLMCommon

/// Qwen4 CPU pre-ramp (`DARKBLOOM_QWEN4_CPU_PRERAMP`, `first` by default for `qwen4_moe`): the
/// first step after the engine idles >= 0.1 s runs its single-threaded graph
/// build and encode on a CPU complex that has dropped its performance state
/// (QUAL bhp: +8 / +14 / +21 ms at 0.2 / 0.5 / 2 s idle; one core kept busy in
/// the gap removes it, QoS tiers don't). A parked helper thread keeps one core
/// busy at those moments:
/// - `first`: from the start of the first forward after >= 0.1 s idle until the
///   next forward starts (which follows that step's encode) or 60 ms;
/// - `linger[:W]` (W ms, default 1000, 100-5000): `first`, plus once no forward
///   has started for 50 ms after the last one ended (the engine idles), spin
///   until W ms after that end or until a forward starts.
/// It touches only its own state (no MLX, no cache, no tensor), so every step
/// computes exactly what it did: tokens are unchanged. Power is bounded: <= 60 ms
/// of one core per post-idle request (`first`), <= W per idle period (`linger`);
/// nothing while steps run back to back.
final class Qwen4ExpCPUPreramp: @unchecked Sendable {
    enum Mode: Equatable {
        case off
        case first
        case linger(milliseconds: Int)
    }

    static let environmentKey = "DARKBLOOM_QWEN4_CPU_PRERAMP"
    static let idleNanos: UInt64 = 100_000_000
    static let firstCapNanos: UInt64 = 60_000_000
    static let lingerArmNanos: UInt64 = 50_000_000

    /// Tests only: the mode for models built in this scope.
    @TaskLocal static var modeOverride: Mode?

    /// `first` by default for `qwen4_moe`, `off` for other Qwen4 models unless
    /// the switch names a mode (`0/off/false/no` disables on any model).
    static func mode(
        modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Mode {
        guard let modelType, modelType.hasPrefix("qwen4_") else { return .off }
        if let modeOverride { return modeOverride }
        let raw =
            environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""
        switch raw {
        case "0", "off", "false", "no": return .off
        case "first", "1", "on", "true", "yes": return .first
        case "linger": return .linger(milliseconds: 1000)
        default:
            if raw.hasPrefix("linger:"), let ms = Int(raw.dropFirst("linger:".count)) {
                return .linger(milliseconds: min(5000, max(100, ms)))
            }
            return modelType.hasPrefix("qwen4_moe") ? .first : .off
        }
    }

    /// Nil when the mode is off (the forward then calls nothing).
    static func make(modelType: String?) -> Qwen4ExpCPUPreramp? {
        let mode = mode(modelType: modelType)
        guard mode != .off else { return nil }
        log(
            "enabled mode=\(mode) model=\(modelType ?? "?") (idle >= 100 ms; first cap 60 ms; linger arms 50 ms after the last forward)"
        )
        return Qwen4ExpCPUPreramp(mode: mode)
    }

    /// One serve-log line (stderr, as the provider's serve log captures it).
    static func log(_ message: String) {
        FileHandle.standardError.write(Data("darkbloom.qwen4.cpu_preramp: \(message)\n".utf8))
    }

    let mode: Mode
    private let worker: Worker

    init(mode: Mode) {
        self.mode = mode
        self.worker = Worker(
            lingerNanos: {
                if case .linger(let milliseconds) = mode { return UInt64(milliseconds) * 1_000_000 }
                return nil
            }())
    }

    /// The helper thread holds only the worker, so a released model stops it.
    deinit { worker.stop() }

    static func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

    /// The Qwen4 forward is starting (the engine's step graph build).
    func forwardBegan() { worker.forwardBegan(at: Self.now()) }

    /// The Qwen4 forward returned (its graph is built; the engine encodes it next).
    func forwardEnded() { worker.forwardEnded(at: Self.now()) }

    /// Tests: spins so far and their total time.
    func spinsSnapshotForTesting() -> (spins: Int, nanos: UInt64) { worker.snapshot() }

    private final class Worker: @unchecked Sendable {
        let lingerNanos: UInt64?
        private let condition = NSCondition()
        /// Forwards begun; a spin stops as soon as this moves past the forward
        /// it served.
        private var generation: UInt64 = 0
        /// Uptime of the last forward's end (0: none yet).
        private var lastEnd: UInt64 = 0
        private var firstRequest: (until: UInt64, generation: UInt64)?
        private var lingerRequest: (start: UInt64, until: UInt64, generation: UInt64)?
        private var started = false
        private var stopped = false
        private var spinSink: UInt64 = 0
        private var spins = 0
        private var spunNanos: UInt64 = 0

        init(lingerNanos: UInt64?) { self.lingerNanos = lingerNanos }

        func forwardBegan(at now: UInt64) {
            condition.lock()
            defer { condition.unlock() }
            generation &+= 1
            lingerRequest = nil
            if lastEnd != 0, now &- lastEnd >= Qwen4ExpCPUPreramp.idleNanos {
                firstRequest = (now &+ Qwen4ExpCPUPreramp.firstCapNanos, generation)
                startIfNeeded()
                condition.signal()
            }
        }

        func forwardEnded(at now: UInt64) {
            condition.lock()
            defer { condition.unlock() }
            lastEnd = now
            if let lingerNanos {
                lingerRequest = (
                    now &+ Qwen4ExpCPUPreramp.lingerArmNanos, now &+ lingerNanos, generation
                )
                startIfNeeded()
                condition.signal()
            }
        }

        func snapshot() -> (spins: Int, nanos: UInt64) {
            condition.lock()
            defer { condition.unlock() }
            return (spins, spunNanos)
        }

        func stop() {
            condition.lock()
            stopped = true
            condition.signal()
            condition.unlock()
        }

        // Called with the condition locked.
        private func startIfNeeded() {
            guard !started else { return }
            started = true
            let thread = Thread { [self] in run() }
            thread.name = "qwen4.cpu-preramp"
            thread.qualityOfService = .userInitiated
            thread.start()
        }

        private func run() {
            condition.lock()
            while !stopped {
                let now = Qwen4ExpCPUPreramp.now()
                if let r = firstRequest, generation != r.generation || now >= r.until {
                    firstRequest = nil
                }
                if let r = lingerRequest, generation != r.generation || now >= r.until {
                    lingerRequest = nil
                }
                var until: UInt64 = 0
                var served: UInt64 = 0
                if let r = firstRequest {
                    until = r.until
                    served = r.generation
                }
                if let r = lingerRequest, now >= r.start, r.until > until {
                    until = r.until
                    served = r.generation
                }
                if until > now {
                    condition.unlock()
                    spin(until: until, generation: served)
                    condition.lock()
                    continue
                }
                if let r = lingerRequest {
                    _ = condition.wait(
                        until: Date(timeIntervalSinceNow: Double(r.start &- now) / 1e9))
                } else {
                    condition.wait()
                }
            }
            condition.unlock()
        }

        /// Integer work in ~10 µs chunks until `until`, or until a forward newer
        /// than `served` starts, or the worker stops.
        private func spin(until: UInt64, generation served: UInt64) {
            let begin = Qwen4ExpCPUPreramp.now()
            var x: UInt64 = 0x9E37_79B9_7F4A_7C15
            while true {
                for _ in 0 ..< 4_000 {
                    x = x &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                }
                if Qwen4ExpCPUPreramp.now() >= until { break }
                condition.lock()
                let moved = generation != served || stopped
                condition.unlock()
                if moved { break }
            }
            condition.lock()
            spinSink ^= x
            spins += 1
            let spun = Qwen4ExpCPUPreramp.now() &- begin
            spunNanos &+= spun
            let total = (spins, spunNanos)
            condition.unlock()
            Qwen4ExpCPUPreramp.log(
                "spun \(spun / 1_000_000) ms (spins \(total.0), total \(total.1 / 1_000_000) ms)")
        }
    }
}
