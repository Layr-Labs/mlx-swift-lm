// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation

/// Which of two bit-checked Qwen4 kernels serves, where a calibration settled it.
///
/// Every caller checks both kernels' outputs before it asks, on every load, so a
/// wrong entry can only pick the slower of two checked kernels.
///
/// - A GPU with its own table (`complete`) never times kernels at load. A choice
///   the table doesn't list keeps the original kernel. **A new kernel for such a
///   GPU needs a `true` line in its table, or it never serves there.**
/// - Any other GPU uses the shared M5 Max entries and times every choice they
///   don't list.
///
/// An entry needs a clear winner: at least 10 launches timed it, at least 95 % of
/// them agree, and the median of the launches' ratios (new time / original time)
/// is at most 0.98 (`true`) or at least 1.02 (`false`). Launches also agree when the
/// new kernel was faster in every one of them, however little. A choice without a
/// winner is left out. Where a whole-model speed test disagrees with the trials, the
/// entry follows the speed test and says so.
package struct Qwen4ExpKernelTable: Equatable, Sendable {
    package var choices: [String: Bool]
    package var complete: Bool

    package init(choices: [String: Bool], complete: Bool) {
        self.choices = choices
        self.complete = complete
    }

    /// Nil when the choice has to be timed.
    package func answer(_ label: String) -> Bool? {
        choices[label] ?? (complete ? false : nil)
    }

    package static let current = resolve(
        gpu: Qwen4ExpInexactOptIn.gpuName, environment: Qwen4ExpEnvironment.snapshot)
    /// Tests only.
    @TaskLocal package static var override: Self?

    /// Whether a Qwen4 load on this GPU may time kernels.
    package static var timesAtLoad: Bool { !(override ?? current).complete }

    /// The answer for `label` on this GPU, logged, or nil when the caller has to
    /// time it. Ask only after the bit comparison passed.
    package static func settled(_ label: String) -> Bool? {
        let table = override ?? current
        guard let answer = table.answer(label) else { return nil }
        let how = table.choices[label] == nil ? "not listed, kept" : "pinned"
        FileHandle.standardError.write(
            Data("[qwen4-kernel-choice] \(label) \(how) \(answer ? "selected" : "original")\n".utf8))
        return answer
    }

    /// `DARKBLOOM_QWEN4_KERNEL_CHOICE_TABLE=0` drops the per-GPU tables: the shared
    /// entries apply and the rest is timed, as on a GPU without a table.
    /// `DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS` replaces everything: `0` with nothing,
    /// `label=1;label=0` with that list. Either way every other choice is timed.
    package static func resolve(gpu: String, environment: [String: String]) -> Self {
        func value(_ key: String) -> String {
            (environment[key] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let pins = value("DARKBLOOM_QWEN4_KERNEL_CHOICE_PINS")
        guard pins.isEmpty else {
            var given = [String: Bool]()
            for entry in pins.split(separator: ";") {
                guard let at = entry.lastIndex(of: "=") else { continue }
                given[String(entry[..<at])] = entry[entry.index(after: at)...] == "1"
            }
            return Self(choices: given, complete: false)
        }
        var shared = m5Max
        if ["1", "true", "on", "yes", "force", "auto", "race"].contains(
            value("DARKBLOOM_QWEN4_WAVE6_KERNEL_PINS").lowercased())
        {
            shared.merge(wave6) { $1 }
        }
        let off = ["0", "false", "off", "no"].contains(
            value("DARKBLOOM_QWEN4_KERNEL_CHOICE_TABLE").lowercased())
        guard !off, let own = tables[gpu] else { return Self(choices: shared, complete: false) }
        return Self(choices: shared.merging(own) { $1 }, complete: true)
    }

    /// The GPUs that never time a kernel at load, by Metal device name.
    package static let tables: [String: [String: Bool]] = [
        "Apple M5 Ultra": m5Ultra, "Apple M5 Max": m5MaxOwn,
    ]

    /// M5 Ultra, measured on 80-core GPUs: 12 launches with 120 balanced pairs per
    /// choice, and 23 launches with 6 to 24 pairs for what those didn't reach. The
    /// 64-core model reports the same name and uses this table too; it hasn't been
    /// measured. The M5 Max entries below also apply. Of the 24 with a clear winner
    /// here, 21 agree.
    private static let m5Ultra: [String: Bool] = [
        // Faster.
        "6-bit head rows=1": true,
        // 12 launches of the app with 120 pairs each: 0.76, 0.76, 0.75 and 0.84 of the
        // present time, faster in every launch.
        "6-bit head group rows=4": true,
        "6-bit head group rows=6": true,
        "6-bit head group rows=8": true,
        "6-bit head group rows=9": true,
        "hc fold opt T=1 RPT=2 PFW": true,
        "hc fold opt T=2 RPT=4 guard": true,
        "hc up tail 16k vs late": true,
        "plane head pair8 nax vs 2x4": true,
        "plane head v3 f16 rows=2": true,
        "plane head v3 f16 rows=3": true,
        "plane head v3 f16 rows=4": true,
        "plane head v3 fp16+f16 rows=4": true,
        "prompt tail 1-row head (coalesced)": true,
        "qsa prefill ascending topk vs topk+sort rows=512": true,
        "qsa split w4k1v1 vs k0": true,
        // The M5 Max has the other answer. Here the first two are 7 % faster and
        // the last one is 2 % slower.
        "draft Q4 tail=true confidence=false": true,
        "draft Q4 tail=true confidence=true": true,
        "6-bit head rows=3 prep vs packed": false,
        // Forced on in the whole model, one request at 4K and 131K tokens, this
        // front was 0.7 % slower for two rows and 2.5 to 3 % for three. The three
        // folded-lanes forms were level, so the first one stays.
        "expert front single-dedup vs folded-lanes rows=2": false,
        "expert front single-dedup vs folded-lanes-sums rows=2": false,
        "expert front single-dedup vs folded-lanes-prep-x rows=2": false,
        "expert front single-dedup vs folded-lanes rows=3": false,
        "expert front single-dedup vs folded-lanes-sums rows=3": false,
        "expert front single-dedup vs folded-lanes-prep-x rows=3": false,
        // Slower.
        "expert front single-dedup vs folded-lanes rows=4": false,
        "6-bit head rows=2 compact vs incumbent": false,
        "6-bit head rows=2 compact_prep vs incumbent": false,
        "6-bit head rows=3 compact vs incumbent": false,
        "6-bit head rows=3 compact_prep vs incumbent": false,
        "6-bit head rows=4 compact vs incumbent": false,
        "6-bit head rows=4 compact_prep vs incumbent": false,
        "draft Q4 fused panel t1 tail=false confidence=false": false,
        "draft Q4 fused panel t1 tail=false confidence=true": false,
        "draft Q4 fused panel t1 tail=true confidence=false": false,
        "draft Q4 fused panel t1 tail=true confidence=true": false,
        "draft Q4 fused tail=false confidence=false vs stock": false,
        "draft Q4 fused tail=false confidence=true vs stock": false,
        "draft Q4 fused tail=true confidence=false vs custom": false,
        "draft Q4 fused tail=true confidence=true vs custom": false,
        "draft Q4 fused tail=true confidence=true vs stock": false,
        "draft Q4 staged tail=false confidence=false vs stock": false,
        "draft Q4 staged tail=false confidence=true vs stock": false,
        "draft Q4 staged tail=true confidence=false vs unstaged": false,
        "draft Q4 staged tail=true confidence=true vs unstaged": false,
        "expert tail cold tgpDedupU4R2 vs parallelR2 rows=2": false,
        "expert tail cold tgpDedupU4R2 vs parallelR2 rows=3": false,
        "expert tail cold tgpDedupU4R2 vs parallelR2 rows=4": false,
        "expert tail cold tgpDedupU4R2 vs stock rows=2": false,
        "expert tail cold tgpDedupU8R1 vs parallelR2 rows=2": false,
        "expert tail cold tgpDedupU8R1 vs parallelR2 rows=3": false,
        "expert tail cold tgpDedupU8R1 vs parallelR2 rows=4": false,
        "expert tail cold tgpDedupU8R1 vs stock rows=2": false,
        "expert tail cold tgpDedupU8R2 vs parallelR2 rows=2": false,
        "expert tail cold tgpDedupU8R2 vs parallelR2 rows=3": false,
        "expert tail cold tgpDedupU8R2 vs parallelR2 rows=4": false,
        "expert tail cold tgpDedupU8R2 vs stock rows=2": false,
        "hc down inject bcf16k vs stock": false,
        "hc down inject bcf16k_pref vs stock": false,
        "hc down inject bcf8k vs stock": false,
        "index query narrow L=4 sg1 vs sg4": false,
        "prompt expert down 1ec-gx64 vs incumbent": false,
        "prompt expert down bn128-2ec-gx64 vs incumbent": false,
        "prompt expert down bn128-reg vs incumbent": false,
        "prompt expert down bn128-reg-gx64 vs incumbent": false,
        "prompt expert down bn128-tgpx vs incumbent": false,
        "prompt expert down bn128-tgpx-gx64 vs incumbent": false,
        "prompt expert down split early vs registers": false,
        "prompt expert up 3ec-gx64 vs incumbent": false,
        "prompt expert up bn128-3ec-gx64 vs incumbent": false,
        "prompt expert up bn128-reg vs incumbent": false,
        "prompt expert up bn128-reg-gx64 vs incumbent": false,
        "prompt expert up bn128-tgpx vs incumbent": false,
        "prompt expert up bn128-tgpx-gx64 vs incumbent": false,
        "prompt expert up split early vs registers": false,
    ]

    /// M5 Max on top of the entries further down, measured on a 40-core GPU: 42
    /// loads on Dec 21 and 22, 2026, 15 of them with the M5 Max settings on, 6 to
    /// 24 pairs per choice and load. The 32-core model reports
    /// the same name and hasn't been measured. Choices without a clear winner stay
    /// out, so they keep the original kernel.
    private static let m5MaxOwn: [String: Bool] = [
        // Faster.
        "hc fold opt T=1 RPT=2 PFW": true,
        "plane head pair8 nax vs 2x4": true,
        "plane head v3 f16 rows=2": true,
        "plane head v3 f16 rows=3": true,
        "plane head v3 f16 rows=4": true,
        "plane head v3 fp16+f16 rows=3": true,
        "plane head v3 fp16+f16 rows=4": true,
        "plane head v3 rows=2": true,
        "plane head v3 rows=3": true,
        "plane head v3 rows=4": true,
        "prompt tail 1-row head (coalesced)": true,
        "prompt tail 1-row head (legacy)": true,
        "qsa prefill ascending topk vs topk+sort rows=512": true,
        // Faster in every one of 14 loads, by less than 2 % in some of them.
        "hc fold opt T=2 RPT=4 guard": true,
        "mtp fuse mlp_residual+final_hc T=1": true,
        "plane head v3 fp16+f16 rows=2": true,
        // An exception from the rule: only 3 loads with the settings recorded these
        // two cold trials (ratios 0.80 to 0.90 and 0.82). Every one had a clear
        // winner, the same as on the M5 Ultra.
        "hc up tail 16k vs late": true,
        "qsa split w4k1v1 vs k0": true,
        // Slower.
        "6-bit head rows=2 compact vs incumbent": false,
        "6-bit head rows=2 compact_prep vs incumbent": false,
        "6-bit head rows=3 compact vs incumbent": false,
        "6-bit head rows=3 compact_prep vs incumbent": false,
        "6-bit head rows=4 compact vs incumbent": false,
        "6-bit head rows=4 compact_prep vs incumbent": false,
        "8-bit verify K=4096 N=2048 rows=2 vec_r2 vs incumbent": false,
        "8-bit verify K=4096 N=2048 rows=3 vec_r2 vs incumbent": false,
        "draft Q4 fused panel t1 tail=false confidence=false": false,
        "draft Q4 fused panel t1 tail=false confidence=true": false,
        "draft Q4 fused panel t1 tail=true confidence=false": false,
        "draft Q4 fused panel t1 tail=true confidence=true": false,
        "draft Q4 fused tail=false confidence=false vs stock": false,
        "draft Q4 fused tail=false confidence=true vs stock": false,
        "draft Q4 fused tail=true confidence=false vs stock": false,
        "expert front single-dedup vs folded-lanes rows=4": false,
        "expert tail cold tgpDedupU4R2 vs parallelR2 rows=2": false,
        "expert tail cold tgpDedupU4R2 vs parallelR2 rows=3": false,
        "expert tail cold tgpDedupU4R2 vs parallelR2 rows=4": false,
        "expert tail cold tgpDedupU8R1 vs parallelR2 rows=2": false,
        "expert tail cold tgpDedupU8R1 vs parallelR2 rows=3": false,
        "expert tail cold tgpDedupU8R1 vs parallelR2 rows=4": false,
        "expert tail cold tgpDedupU8R2 vs parallelR2 rows=2": false,
        "expert tail cold tgpDedupU8R2 vs parallelR2 rows=3": false,
        "expert tail cold tgpDedupU8R2 vs parallelR2 rows=4": false,
    ]

    /// Shared by every GPU. M5 Max (40-core GPU), 120 balanced pairs per choice in
    /// each of two model loads; `true` where the mean of the two medians is below 0.985.
    /// Two entries follow the median over 40 further M5 Max loads instead,
    /// where that differed by more than 1.5 %: the packed GDN windows that
    /// keep six of two or four rows. The double-inject, prompt tail and
    /// weight warm entries follow the medians of nine such loads.
    private static let m5Max: [String: Bool] = [
        "8-bit verify K=2048 N=12352 rows=2": false,
        "8-bit verify K=2048 N=12352 rows=2 shuffle vs stock": false,
        "8-bit verify K=2048 N=12352 rows=3": false,
        "8-bit verify K=2048 N=12352 rows=3 shuffle vs stock": false,
        "8-bit verify K=2048 N=12352 rows=4": false,
        "8-bit verify K=2048 N=12352 rows=4 shuffle vs stock": true,
        "8-bit verify K=2048 N=12352 rows=4 shuffle vs W8": true,
        "8-bit verify K=4096 N=2048 rows=2": true,
        "8-bit verify K=4096 N=2048 rows=2 shuffle vs W8": false,
        "8-bit verify K=4096 N=2048 rows=3": true,
        "8-bit verify K=4096 N=2048 rows=3 shuffle vs stock": false,
        "8-bit verify K=4096 N=2048 rows=4": true,
        "8-bit verify K=4096 N=2048 rows=4 shuffle vs W8": false,
        "6-bit head rows=2": true,
        "6-bit head rows=2 prep vs packed": false,
        "6-bit head rows=3": true,
        "6-bit head rows=3 prep vs packed": true,
        "6-bit head rows=3 prep vs stock": true,
        "6-bit head rows=4": true,
        "6-bit head rows=4 prep vs packed": true,
        "6-bit head rows=4 prep vs stock": true,
        "registers expert n1024 k2048 rows=4096 vs staged": true,
        "stripes expert n1024 k2048 rows=4096 vs registers": false,
        "registers expert n2048 k512 rows=4096 vs staged": true,
        "stripes expert n2048 k512 rows=4096 vs registers": false,
        "registers expert n1024 k2048 rows=1024 vs staged": true,
        "stripes expert n1024 k2048 rows=1024 vs registers": true,
        "registers expert n2048 k512 rows=1024 vs staged": true,
        "stripes expert n2048 k512 rows=1024 vs registers": true,
        "prompt q rows=512->128": true,
        "prompt o rows=512->320": true,
        "packed GDN width=2 keep=0 carry=false": true,
        "packed GDN width=3 keep=0 carry=false": true,
        "packed GDN width=4 keep=0 carry=false": true,
        "packed GDN width=2 keep=1 carry=true": true,
        "packed GDN width=2 keep=2 carry=true": true,
        "packed GDN width=2 keep=3 carry=true": true,
        "packed GDN width=2 keep=4 carry=true": true,
        "packed GDN width=2 keep=5 carry=true": true,
        "packed GDN width=2 keep=6 carry=false": false,
        "packed GDN width=3 keep=1 carry=true": true,
        "packed GDN width=3 keep=2 carry=true": true,
        "packed GDN width=3 keep=3 carry=true": true,
        "packed GDN width=3 keep=4 carry=true": true,
        "packed GDN width=3 keep=5 carry=false": true,
        "packed GDN width=3 keep=6 carry=false": true,
        "packed GDN width=4 keep=1 carry=true": true,
        "packed GDN width=4 keep=2 carry=true": true,
        "packed GDN width=4 keep=3 carry=true": true,
        "packed GDN width=4 keep=4 carry=false": true,
        "packed GDN width=4 keep=5 carry=false": true,
        "packed GDN width=4 keep=6 carry=false": true,
        "GDN paired prefill": false,
        "GDN sliding prework": true,
        "HC window projection rows=2": true,
        "HC window projection rows=3": true,
        "HC window projection rows=4": true,
        "paired HC upmix rows=2": false,
        "paired HC upmix rows=3": false,
        "paired HC upmix rows=4": false,
        "staged up projection": false,
        "shared residual norm": false,
        "expert front separate vs folded rows=2": false,
        "expert front deduplicated vs folded rows=2": false,
        "expert front words vs folded rows=2": false,
        "expert front shuffled vs folded rows=2": false,
        "expert front separate vs folded rows=3": false,
        "expert front deduplicated vs folded rows=3": false,
        "expert front words vs folded rows=3": false,
        "expert front shuffled vs folded rows=3": false,
        "expert front separate vs folded rows=4": true,
        "expert front deduplicated vs separate rows=4": false,
        "expert front words vs separate rows=4": false,
        "expert front shuffled vs separate rows=4": false,
        "expert tail parallel vs stock rows=2": false,
        "expert tail split vs stock rows=2": true,
        "expert tail parallel vs stock rows=3": false,
        "expert tail split vs stock rows=3": true,
        "expert tail parallel vs stock rows=4": false,
        "expert tail split vs stock rows=4": true,
        // Two-row tiles, timed in the whole model: decode about -0.4 %.
        "expert tail parallelR2 vs split rows=2": true,
        "expert tail parallelR2 vs split rows=3": true,
        "expert tail parallelR2 vs split rows=4": true,
        "mtp fuse inputs T=1": true,
        "mtp fuse inputs T=4": true,
        "assistant MoE separate vs folded rows=1": true,
        "draft Q4 tail=true confidence=false": false,
        "draft Q4 tail=true confidence=true": false,
        "draft Q4 tail=false confidence=false": false,
        "draft Q4 tail=false confidence=true": false,
        "assistant o rows=2->1": false,
        "assistant o rows=3->1": true,
        "assistant o rows=4->1": true,
        "copy KV and raw index width=2": true,
        "copy KV and raw index width=3": true,
        "copy KV and raw index width=4": true,
        "double-inject residual norm": true,
        "prompt tail 1-row head": true,
        "attn mixer up warm (W=4)": false,
        "warm packed head (8MB, W=4)": false,
        "warm ple key_proj (4MB, W=4)": false,
        "8-bit verify K=4096 N=2048 rows=3 shuffle vs W8": false,
        "expert front words vs deduplicated rows=3": false,
        "expert front shuffled vs deduplicated rows=3": false,
        "expert front deduplicated vs folded rows=4": false,
        // The balanced tail is for the eight rows of a pair. Forced on for one
        // window too, drafted text was 0.2 to 0.3 % slower (spariev, dd7e51a1);
        // a short trial at load took it or not from start to start.
        "expert tail balanced4 vs parallelR2 rows=2": false,
        "expert tail balanced4 vs parallelR2 rows=3": false,
        "expert tail balanced4 vs parallelR2 rows=4": false,
        // One launch for both windows' routers; its bits are still compared.
        "pair router two inputs": true,
        // The joint mixers of a pair: 2 and 4 of 21 loads on an M5 Max picked
        // them by chance; their median time was above the separate launches'.
        "HC window pair rows=8": false,
        "HC upmix pair rows=8": false,
        // Over 45 M5 Max loads the four-row form of the first won its trial in
        // about four of ten loads, and those loads decoded fully copied text
        // about 2 % slower.
        "8-bit pair K=2048 N=12352 four rows": false,
        "8-bit pair K=4096 N=2048 four rows": false,
    ]

    /// Added by `DARKBLOOM_QWEN4_WAVE6_KERNEL_PINS`.
    private static let wave6: [String: Bool] = [
        "8-bit verify K=2048 N=12352 rows=2 vec_r2": true,
        "8-bit verify K=2048 N=12352 rows=3 vec_r2": true,
        "HC window pair rows=8": true,
        "HC upmix pair rows=8": true,
        "GDN prompt XOR T=256 lanes=8 vs incumbent": true,
        "GDN prompt XOR T=512 lanes=8 vs incumbent": true,
        "GDN prompt XOR T=256 lanes=16 vs 8": false,
        "GDN prompt XOR T=512 lanes=16 vs 8": false,
        "pfmoe router sg vs 64t rows=512": true,
    ]
}

/// The clock of every load-time kernel trial. Reading it anywhere else in the
/// Qwen4 kernel files fails `Qwen4ExpKernelTableTests`, so no trial can bypass
/// the table.
package enum Qwen4ExpKernelTrialClock {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var count = 0

    package static func now() -> UInt64 {
        lock.withLock { count += 1 }
        return DispatchTime.now().uptimeNanoseconds
    }

    /// Clock reads so far in this process.
    package static var reads: Int { lock.withLock { count } }
}
