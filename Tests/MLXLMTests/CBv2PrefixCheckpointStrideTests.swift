import XCTest

@testable import MLXLMCommon

/// `DARKBLOOM_PREFIX_CHECKPOINT_STRIDE` (`CBv2PrefixCheckpointStride`): which
/// chunk boundaries of a prefill take a complete prefix checkpoint.
final class CBv2PrefixCheckpointStrideTests: XCTestCase {
    /// The boundaries a prefill of `prompt` tokens in `chunk`-token chunks
    /// offers below its end, and those `policy` keeps.
    private func kept(
        _ policy: CBv2PrefixCheckpointStride, prompt: Int, chunk: Int, forkTarget: Int? = nil
    ) -> [Int] {
        Swift.stride(from: chunk, to: prompt, by: chunk).filter {
            policy.admits(
                boundary: $0, chunk: chunk, promptLength: prompt, forkTarget: forkTarget)
        }
    }

    func testTheKeyParses() {
        XCTAssertEqual(
            CBv2PrefixCheckpointStride.environmentKey, "DARKBLOOM_PREFIX_CHECKPOINT_STRIDE")
        XCTAssertEqual(CBv2PrefixCheckpointStride.parse(nil), .all)
        XCTAssertEqual(CBv2PrefixCheckpointStride.parse(""), .all)
        XCTAssertEqual(CBv2PrefixCheckpointStride.parse(" ALL "), .all)
        XCTAssertEqual(CBv2PrefixCheckpointStride.parse("last"), .last)
        XCTAssertEqual(CBv2PrefixCheckpointStride.parse(" Last\n"), .last)
        XCTAssertEqual(CBv2PrefixCheckpointStride.parse("3"), .every(3))
        XCTAssertEqual(CBv2PrefixCheckpointStride.parse("1"), .all)
        XCTAssertEqual(CBv2PrefixCheckpointStride.parse("0"), .all)
        XCTAssertEqual(CBv2PrefixCheckpointStride.parse("-2"), .all)
        XCTAssertEqual(CBv2PrefixCheckpointStride.parse("sometimes"), .all)
    }

    func testLastTakesExactlyOneCheckpointForAMultiChunkPrefill() {
        // 8,000 tokens in 2,048-token chunks: boundaries 2,048, 4,096, 6,144.
        XCTAssertEqual(kept(.all, prompt: 8_000, chunk: 2_048), [2_048, 4_096, 6_144])
        XCTAssertEqual(kept(.last, prompt: 8_000, chunk: 2_048), [6_144])
        XCTAssertEqual(kept(.every(2), prompt: 8_000, chunk: 2_048), [4_096, 6_144])
        // A prompt that ends on a boundary: the deepest is the one below it.
        XCTAssertEqual(kept(.last, prompt: 8_192, chunk: 2_048), [6_144])
        // One chunk or less: no boundary below the end, so nothing either way.
        XCTAssertEqual(kept(.last, prompt: 2_048, chunk: 2_048), [])
        XCTAssertEqual(kept(.all, prompt: 1_500, chunk: 2_048), [])
    }

    func testALaterTurnStillFindsItsFullPrefix() {
        // A follow-up turn restores the deepest checkpoint below the prior
        // prompt's end; every stride keeps that one, so the hit is the same.
        for prompt in [4_100, 8_000, 8_192, 30_000, 131_072] {
            let deepest = kept(.all, prompt: prompt, chunk: 2_048).last
            for policy: CBv2PrefixCheckpointStride in [.all, .last, .every(3)] {
                XCTAssertEqual(
                    kept(policy, prompt: prompt, chunk: 2_048).last, deepest,
                    "\(policy) \(prompt)")
            }
        }
    }

    func testTheForkTargetIsKeptToo() {
        // 12,000 tokens: boundaries 2,048 … 10,240. The coordinator says other
        // prompts share the first 4,500 tokens: 4,096 stays, so they still hit.
        let all = kept(.all, prompt: 12_000, chunk: 2_048, forkTarget: 4_500)
        XCTAssertEqual(all, [2_048, 4_096, 6_144, 8_192, 10_240])
        XCTAssertEqual(
            kept(.last, prompt: 12_000, chunk: 2_048, forkTarget: 4_500), [4_096, 10_240])
        // A fleet-novel prompt (0), a target below the first boundary or in
        // the last chunk: the deepest alone.
        for target in [0, 1_000, 11_000] {
            XCTAssertEqual(
                kept(.last, prompt: 12_000, chunk: 2_048, forkTarget: target), [10_240])
        }
    }
}
