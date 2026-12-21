import Cmlx
import Foundation
import MLX

// CBv2ReadbackSpin.swift
//
// Low-latency host readback. A step's blocking read (`asArray`) of arrays that
// `asyncEval` already scheduled sleeps in `MTLSharedEvent`'s
// `waitUntilSignaledValue` until the GPU signals, and the thread's wake-up
// after the signal lands on every decode step's and MTP round's critical path.
// This polls the arrays' completion events first (`_mlx_array_is_available`:
// the event's `signaledValue`), as qwen4-metal4's `CompletionSync` polls its
// command buffers' status (MIT, github.com/filliptm/qwen4-35b-a3b-metal-inference,
// `src/core/compute_pass.hpp`), and falls back to the blocking read after a
// budget. Scheduling only: the read that follows returns the same values.
//
// `DARKBLOOM_CBV2_READBACK_SPIN_US=<n>`: the spin budget in microseconds
// (default 25,000); `0` keeps the sleeping wait. Read once.
public enum CBv2ReadbackSpin {
    static let environmentKey = "DARKBLOOM_CBV2_READBACK_SPIN_US"

    static func budgetNanos(_ raw: String?) -> UInt64 {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
            let micros = UInt64(raw)
        else { return 25_000_000 }
        // A malformed duration must never turn a blocking read into a
        // practically unbounded busy wait. Bound it by the reviewed default.
        return min(micros, 25_000) * 1_000
    }

    static let budget = budgetNanos(ProcessInfo.processInfo.environment[environmentKey])

    /// Polls until every array of `arrays` is available or `budget` runs out.
    /// Only for arrays `asyncEval` already scheduled (an unscheduled array
    /// never becomes available here: it costs the budget, never a value), on
    /// the thread that owns them.
    public static func spinUntilAvailable(_ arrays: [MLXArray]) {
        guard budget > 0, !arrays.isEmpty else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var next = 0
        var polls: UInt32 = 0
        while next < arrays.count {
            var available = false
            guard _mlx_array_is_available(&available, arrays[next].ctx) == 0 else { return }
            if available {
                next += 1
                continue
            }
            polls &+= 1
            if polls & 1023 == 0,
                DispatchTime.now().uptimeNanoseconds &- start >= budget
            {
                return
            }
        }
    }
}
