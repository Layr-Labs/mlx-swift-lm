import Foundation
import Testing

@testable import MLXLLM

/// `Qwen4ExpCPUPreramp` (`DARKBLOOM_QWEN4_CPU_PRERAMP`): the switch's modes; the
/// helper spins only for a forward that follows >= 0.1 s of idle and stops when
/// the next forward starts (`first`), lingers for W ms once the engine idles and
/// stops when a forward starts (`linger:W`), and never spins while forwards run
/// back to back. Timing bounds are loose (the helper runs on a real thread).
@Suite("Qwen4 CPU pre-ramp", .serialized)
struct Qwen4CPUPrerampTests {
    @Test func modesParse() {
        let key = Qwen4ExpCPUPreramp.environmentKey
        func mode(_ raw: String?, _ type: String = "qwen4_moe_text") -> Qwen4ExpCPUPreramp.Mode {
            Qwen4ExpCPUPreramp.mode(modelType: type, environment: raw.map { [key: $0] } ?? [:])
        }
        // RC3 (3e8a9678) made `first` the qwen4_moe default; other Qwen4 targets stay off.
        #expect(mode(nil) == .first)
        #expect(mode(nil, "qwen4_exp_text") == .off)
        #expect(mode("first", "qwen4_exp_text") == .first)
        #expect(mode("0") == .off)
        #expect(mode("off") == .off)
        #expect(mode("first") == .first)
        #expect(mode(" On ") == .first)
        #expect(mode("linger") == .linger(milliseconds: 1000))
        #expect(mode("linger:500") == .linger(milliseconds: 500))
        #expect(mode("linger:20") == .linger(milliseconds: 100))
        #expect(mode("linger:90000") == .linger(milliseconds: 5000))
        #expect(mode("first", "qwen3_moe") == .off)
        let processMode = Qwen4ExpCPUPreramp.mode(modelType: "qwen4_moe_text")
        #expect((Qwen4ExpCPUPreramp.make(modelType: "qwen4_moe_text") == nil) == (processMode == .off))
        #expect(Qwen4ExpCPUPreramp.mode(modelType: "qwen4_exp_text", environment: [:]) == .off)
    }

    private func sleep(_ milliseconds: UInt32) { usleep(milliseconds * 1000) }

    /// `first`: back-to-back forwards never spin; the first forward after
    /// 150 ms of idle starts a spin, which stops when the next forward starts.
    @Test func firstSpinsOnlyAfterIdleAndStopsAtTheNextForward() {
        let preramp = Qwen4ExpCPUPreramp(mode: .first)
        for _ in 0 ..< 5 {
            preramp.forwardBegan()
            preramp.forwardEnded()
            sleep(5)
        }
        sleep(80)
        #expect(preramp.spinsSnapshotForTesting().spins == 0)
        sleep(70)
        preramp.forwardBegan()
        preramp.forwardEnded()
        sleep(20)
        preramp.forwardBegan()
        preramp.forwardEnded()
        sleep(80)
        let snapshot = preramp.spinsSnapshotForTesting()
        #expect(snapshot.spins == 1)
        #expect(snapshot.nanos > 5_000_000 && snapshot.nanos < 45_000_000, "\(snapshot.nanos) ns")
    }

    /// `first`'s cap: with no next forward the spin ends after 60 ms.
    @Test func firstSpinIsCapped() {
        let preramp = Qwen4ExpCPUPreramp(mode: .first)
        preramp.forwardBegan()
        preramp.forwardEnded()
        sleep(150)
        preramp.forwardBegan()
        preramp.forwardEnded()
        sleep(200)
        let snapshot = preramp.spinsSnapshotForTesting()
        #expect(snapshot.spins == 1)
        #expect(snapshot.nanos > 40_000_000 && snapshot.nanos < 90_000_000, "\(snapshot.nanos) ns")
    }

    /// `linger:300`: once forwards stop, the helper spins from 50 ms to 300 ms
    /// after the last end; a forward inside that window stops it at once.
    @Test func lingerSpinsAfterTheLastForwardAndStopsWhenOneStarts() {
        let preramp = Qwen4ExpCPUPreramp(mode: .linger(milliseconds: 300))
        preramp.forwardBegan()
        preramp.forwardEnded()
        sleep(450)
        let full = preramp.spinsSnapshotForTesting()
        #expect(full.spins >= 1)
        #expect(full.nanos > 180_000_000 && full.nanos < 300_000_000, "\(full.nanos) ns")
        preramp.forwardBegan()
        preramp.forwardEnded()
        sleep(120)
        preramp.forwardBegan()
        preramp.forwardEnded()
        sleep(20)
        let cut = preramp.spinsSnapshotForTesting()
        // The second linger ran ~70 ms before the forward stopped it.
        #expect(cut.nanos - full.nanos < 150_000_000, "\(cut.nanos - full.nanos) ns")
    }
}
