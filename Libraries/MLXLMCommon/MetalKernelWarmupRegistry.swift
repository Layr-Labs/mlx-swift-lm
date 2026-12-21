import Foundation

package struct MetalKernelWarmupReceipt: Equatable, Sendable {
    package let plan: String
    package let status: String
    package let entries: Int
    package let elapsedNanos: UInt64
    package let cacheSummary: String
    package let errorDescription: String?

    package func line() -> String {
        let milliseconds = String(format: "%.2f", Double(elapsedNanos) / 1_000_000)
        var fields = [
            "[qwen4-metal-kernel-cache]",
            "plan=\(plan)",
            "status=\(status)",
            "entries=\(entries)",
            "elapsed_ms=\(milliseconds)",
        ]
        let summary = cacheSummary.trimmingCharacters(in: .whitespacesAndNewlines)
        if !summary.isEmpty {
            fields.append(summary)
        }
        if let errorDescription {
            let singleLine =
                errorDescription.replacingOccurrences(of: "\n", with: " ")
                .replacingOccurrences(of: "\r", with: " ")
            fields.append("error=\(singleLine)")
        }
        return fields.joined(separator: " ") + "\n"
    }
}

package struct MetalKernelWarmupStats: Equatable, Sendable {
    package var completedPlans = 0
    package var failedPlans = 0
    package var duplicateSkips = 0
    package var totalElapsedNanos: UInt64 = 0
    package var receipts: [MetalKernelWarmupReceipt] = []

    package init() {}
}

/// Runs named load-time warm-up plans at most once per process and records a
/// bounded receipt. A warm-up failure is contained to its plan.
package final class MetalKernelWarmupRegistry: @unchecked Sendable {
    package static let shared = MetalKernelWarmupRegistry()

    private let lock = NSLock()
    private let receiptSink: @Sendable (String) -> Void
    private let maxReceipts: Int
    private var finishedPlans: [String: String] = [:]
    private var runningPlans: Set<String> = []
    private var stats = MetalKernelWarmupStats()

    package init(
        maxReceipts: Int = 32,
        receiptSink: @escaping @Sendable (String) -> Void = { line in
            FileHandle.standardError.write(Data(line.utf8))
        }
    ) {
        self.maxReceipts = max(1, maxReceipts)
        self.receiptSink = receiptSink
    }

    package var statsSnapshot: MetalKernelWarmupStats {
        lock.lock()
        defer { lock.unlock() }
        return stats
    }

    /// Returns `true` only when this call ran `work`. Calls after a plan is
    /// running or finished are skipped and counted.
    @discardableResult
    package func runOnce(
        plan: String,
        cacheSummary: @escaping @Sendable () -> String = { "" },
        work: () throws -> Int
    ) -> Bool {
        lock.lock()
        if finishedPlans[plan] != nil || runningPlans.contains(plan) {
            stats.duplicateSkips += 1
            lock.unlock()
            return false
        }
        runningPlans.insert(plan)
        lock.unlock()

        let started = DispatchTime.now().uptimeNanoseconds
        do {
            let entries = try work()
            let elapsed = DispatchTime.now().uptimeNanoseconds - started
            let summary = cacheSummary()
            let receipt = MetalKernelWarmupReceipt(
                plan: plan, status: "completed", entries: entries,
                elapsedNanos: elapsed, cacheSummary: summary, errorDescription: nil)
            finish(plan: plan, status: "completed", elapsed: elapsed, receipt: receipt)
            receiptSink(receipt.line())
            return true
        } catch {
            let elapsed = DispatchTime.now().uptimeNanoseconds - started
            let summary = cacheSummary()
            let receipt = MetalKernelWarmupReceipt(
                plan: plan, status: "failed", entries: 0,
                elapsedNanos: elapsed, cacheSummary: summary,
                errorDescription: String(describing: error))
            finish(plan: plan, status: "failed", elapsed: elapsed, receipt: receipt)
            receiptSink(receipt.line())
            return false
        }
    }

    private func finish(
        plan: String, status: String, elapsed: UInt64, receipt: MetalKernelWarmupReceipt
    ) {
        lock.lock()
        runningPlans.remove(plan)
        finishedPlans[plan] = status
        if status == "completed" {
            stats.completedPlans += 1
        } else {
            stats.failedPlans += 1
        }
        stats.totalElapsedNanos += elapsed
        stats.receipts.append(receipt)
        if stats.receipts.count > maxReceipts {
            stats.receipts.removeFirst(stats.receipts.count - maxReceipts)
        }
        lock.unlock()
    }
}
