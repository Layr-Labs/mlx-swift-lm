import Foundation
import Testing

@testable import MLXLLM

/// W8B compact draft-list pruning (`DARKBLOOM_QWEN4_MTP_LIST_PRUNE`): off
/// unless set; when on, the listed high-id rows are selected by recency,
/// frequency, or half frequency + half recency, bounded by the list cap and
/// the scored row range, returned ascending and deterministic. Drafts only:
/// the target verifier is untouched.
struct Qwen4ExpW8BListPruneTests {
    typealias A = Qwen4ExpInlineMTPAssistant

    @Test func modeParsesOffByDefaultAndExplicitModes() {
        for raw in [nil, "", "0", "off", "false", "no", "bogus"] as [String?] {
            #expect(A.parsedDraftListPruneMode(raw) == .off)
        }
        for raw in ["1", "true", "yes", "on", "mix", " MIX "] {
            #expect(A.parsedDraftListPruneMode(raw) == .mix)
        }
        #expect(A.parsedDraftListPruneMode("recent") == .recent)
        #expect(A.parsedDraftListPruneMode("freq") == .freq)
    }

    @Test func offReturnsNothing() {
        #expect(A.prunedDraftListIDs(
            mode: .off, leading: 49_152, rows: 248_044, limit: 64,
            recent: [50_000, 60_000], counts: [50_000: 3, 60_000: 7]).isEmpty)
        #expect(A.prunedDraftListIDs(
            mode: .mix, leading: 49_152, rows: 248_044, limit: 0,
            recent: [50_000], counts: [50_000: 1]).isEmpty)
    }

    @Test func recentKeepsNewestDistinctEligibleIDsAscending() {
        // 50_000 and 70_000 are eligible; 40_000 is below leading and 250_000
        // is past the scored rows.
        let recent = [50_000, 40_000, 70_000, 60_000, 50_000, 250_000]
        let ids = A.prunedDraftListIDs(
            mode: .recent, leading: 49_152, rows: 248_044, limit: 3,
            recent: recent, counts: [:])
        #expect(ids == [50_000, 60_000, 70_000])
        let ids2 = A.prunedDraftListIDs(
            mode: .recent, leading: 49_152, rows: 248_044, limit: 2,
            recent: recent, counts: [:])
        #expect(ids2 == [50_000, 60_000])
    }

    @Test func freqOrdersByCountThenRecencyThenID() {
        let counts = [50_000: 2, 55_000: 5, 60_000: 5, 65_000: 1, 70_000: 1]
        let recent = [65_000, 55_000, 70_000, 60_000, 50_000]
        let ids = A.prunedDraftListIDs(
            mode: .freq, leading: 49_152, rows: 248_044, limit: 3,
            recent: recent, counts: counts)
        // Count 5: 55_000 (more recent) then 60_000; count 2: 50_000.
        #expect(ids == [50_000, 55_000, 60_000])
    }

    @Test func mixTakesHalfFrequencyThenRecentAndCaps() {
        var counts: [Int: Int] = [:]
        var recent: [Int] = []
        for offset in 0 ..< 10 {
            let token = 50_000 + offset * 10
            counts[token] = 100 - offset
            recent.append(token)
        }
        // Newest are 50_090, 50_080, ...; frequency top half (limit 4 -> 2)
        // is 50_000 and 50_010; recency fills 50_090, 50_080.
        let ids = A.prunedDraftListIDs(
            mode: .mix, leading: 49_152, rows: 248_044, limit: 4,
            recent: recent, counts: counts)
        #expect(ids == [50_000, 50_010, 50_080, 50_090])
        // Distinct, bounded, sorted for a larger pool.
        let all = A.prunedDraftListIDs(
            mode: .mix, leading: 49_152, rows: 248_044, limit: 64,
            recent: recent, counts: counts)
        #expect(all.count == 10)
        #expect(all == all.sorted())
        #expect(Set(all).count == all.count)
    }
}
