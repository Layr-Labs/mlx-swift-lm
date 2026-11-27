import Foundation
import Testing

@testable import MLXLMCommon

/// A host that derives a re-slice floor needs the ledger's ceiling and its
/// admissible ceiling as ONE read. Pairing the step-published capacity gauge
/// with a live ledger value can mix a pre-resize number with a post-resize one.
struct CBv2AdmissionCeilingsTests {
    // Single full layer, kvHeads 1, headDim 4: 16 B/token.
    private let kinds = [CBv2LayerKind(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 2)]

    @Test("the ledger's ceiling pair moves together across a resize and a refund")
    func ceilingPairMovesTogether() {
        let admission = AdmissionV2(
            layerKinds: kinds, bytesCapacity: 10_000,
            config: .init(watermarkFraction: 0.05),
            externalReserveBytes: 800)

        let before = admission.ceilings
        #expect(before.bytesCapacity == 10_000, "the pair carries the ledger capacity")
        #expect(
            before.admissibleBytesCapacity == 10_000 - 800 - 500,
            "the pair carries capacity minus the carve minus the watermark")
        #expect(
            before.admissibleBytesCapacity == admission.admissibleBytesCapacity,
            "the pair matches the ledger's admissible ceiling before a resize")

        admission.updateBytesCapacity(4_000)
        let shrunk = admission.ceilings
        #expect(shrunk.bytesCapacity == 4_000, "a resize moves the capacity member")
        #expect(
            shrunk.admissibleBytesCapacity == 4_000 - 800 - 200,
            "the admissible member follows the same resize")
        #expect(
            shrunk.admissibleBytesCapacity == admission.admissibleBytesCapacity,
            "the pair matches the ledger's admissible ceiling after a resize")

        admission.refundExternalReserve()
        let refunded = admission.ceilings
        #expect(refunded.bytesCapacity == 4_000, "a refund leaves the capacity member")
        #expect(
            refunded.admissibleBytesCapacity == 4_000 - 200,
            "a refunded carve shows in the same pair")
    }

    @Test("a zero grant reads as a zero pair, never a negative admissible ceiling")
    func zeroGrantPair() {
        let admission = AdmissionV2(
            layerKinds: kinds, bytesCapacity: 1_000,
            config: .init(watermarkFraction: 0),
            externalReserveBytes: 300)
        admission.updateBytesCapacity(0)
        let pair = admission.ceilings
        #expect(pair.bytesCapacity == 0, "a zero grant zeroes the capacity member")
        #expect(pair.admissibleBytesCapacity == 0, "the admissible member is clamped at zero")
    }
}
