import Foundation
import Testing

@testable import MLXLMCommon

extension UnitTests {
    /// `CBv2ModelCapabilities.prefillPartitionIgnoresCompany`: a prompt is cut
    /// into the same chunks alone and beside decoding rows (exact multirow
    /// serving), on the grid of the stripe a lone request took.
    struct CBv2CompanyInvariantPrefillTests {
        static func scheduler(invariant: Bool) -> SchedulerV2 {
            var config = CBv2SchedulerConfig(
                maxConcurrentRequests: 8, maxBatchedTokensPerStep: 64,
                prefillChunkSize: 16, maxWaiting: 16)
            config.soloPrefillStripeTokens = 48
            let scheduler = SchedulerV2(config: config)
            if invariant {
                scheduler.fixedPrefillChunkGrid =
                    config.resolvedSoloPrefillStripeTokens(isMultimodal: false)
                    ?? config.prefillChunkSize
                scheduler.disarmsSoloStripe = true
            }
            return scheduler
        }

        static func request(_ id: UInt64, prompt: Int, maxTokens: Int = 64) -> CBv2Request {
            CBv2Request(
                id: CBv2RequestID(id), promptTokens: Array(repeating: 3, count: prompt),
                maxTokens: maxTokens)
        }

        static func confirm(_ scheduler: SchedulerV2, _ plan: CBv2StepPlan) {
            for (id, _) in plan.assignments {
                guard let rec = scheduler.record(for: id),
                    rec.numComputedTokens == rec.effectiveTokenCount
                else { continue }
                scheduler.markPendingSamples(ids: [id])
                scheduler.recordSampled(id: id, token: 5)
            }
        }

        /// The prompt chunks of `long` (150 tokens), alone or after a short
        /// request is already decoding.
        static func partition(invariant: Bool, company: Bool) throws -> [Int] {
            let scheduler = Self.scheduler(invariant: invariant)
            if company {
                try scheduler.enqueue(Self.request(1, prompt: 5))
                for _ in 0 ..< 3 { Self.confirm(scheduler, scheduler.plan()) }
                #expect(scheduler.record(for: CBv2RequestID(1))?.isDecodeReady == true)
            }
            let long = CBv2RequestID(2)
            try scheduler.enqueue(Self.request(2, prompt: 150))
            var chunks: [Int] = []
            for _ in 0 ..< 40 {
                let before = scheduler.record(for: long)?.numComputedTokens ?? 0
                let plan = scheduler.plan()
                if let count = plan.assignments.first(where: { $0.id == long })?.numTokens,
                    before < 150
                {
                    chunks.append(count)
                }
                Self.confirm(scheduler, plan)
                if let rec = scheduler.record(for: long), rec.numComputedTokens >= 150 { break }
            }
            return chunks
        }

        @Test func invariantPartitionMatchesAloneAndInCompany() throws {
            let alone = try Self.partition(invariant: true, company: false)
            let company = try Self.partition(invariant: true, company: true)
            #expect(alone == [48, 48, 48, 6])
            #expect(company == alone)
        }

        /// The historical planning cuts a lone prompt on its stripe and a
        /// prompt in company on the plain chunk: two partitions.
        @Test func historicalPartitionDependsOnCompany() throws {
            let alone = try Self.partition(invariant: false, company: false)
            let company = try Self.partition(invariant: false, company: true)
            #expect(alone == [48, 48, 48, 6])
            #expect(company != alone)
        }
    }
}
