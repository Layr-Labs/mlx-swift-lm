// Copyright © 2026 Eigen Labs / Darkbloom.

import Testing

@testable import MLXLLM
@testable import MLXLMCommon

struct Qwen4ExpKernelProfileTests {
    typealias Profile = Qwen4ExpKernelProfile
    let prefix = "DARKBLOOM_QWEN4_"

    func settings(_ name: String, _ input: [String: String] = [:]) -> [String: String] {
        var e = input
        e[Profile.key] = name
        return Profile.defaults(e, gpu: "Apple M5 Ultra", architecture: "applegpu_g17d") ?? [:]
    }

    @Test func onlyNativeTargetsEnableReplay() {
        var c = Qwen4ExpTextConfiguration()
        c.modelType = "qwen4_moe"
        c.layerTypes = (0 ..< 40).map { $0 % 4 == 3 ? "qwen_sparse_attention" : "linear_attention" }
        c.hiddenLayers = 40
        c.hiddenSize = 2048
        c.attentionHeads = 16
        c.numExperts = 256
        c.numExpertsPerTok = 8
        c.moeIntermediateSize = 512
        c.sharedExpertIntermediateSize = 512
        c.mtpNumHiddenLayers = 0
        #expect(!Profile.matches(c))
        #expect(!Qwen4ExpLongTopK.native(c))
        c.mtpNumHiddenLayers = 1
        #expect(Profile.matches(c))
        #expect(Qwen4ExpLongTopK.native(c))
        c.mtpNumHiddenLayers = 2
        #expect(!Profile.matches(c))
        c.mtpNumHiddenLayers = 1
        c.modelType = "qwen4_moe_other"
        #expect(!Profile.matches(c))
        c.modelType = "qwen4_moe_text"
        #expect(Profile.matches(c))
        c.layerTypes.swapAt(0, 3)
        #expect(!Profile.matches(c))
        c.layerTypes.swapAt(0, 3)
        c.hiddenSize = 4096
        #expect(!Profile.matches(c))
    }

    @Test func chipAndRollback() {
        for name in ["0", "", "p3", "P3 ", "unknown"] { #expect(settings(name).isEmpty) }
        for (gpu, arch) in [("Apple M5 Max", "applegpu_g17s"), ("Apple M5 Pro", "applegpu_g17d"),
                            ("Apple M5 Ultra", "applegpu_g17s"), ("", "")] {
            #expect(Profile.defaults([:], gpu: gpu, architecture: arch) == nil)
        }
        #expect(Profile.defaults([:], gpu: "Apple M5 Ultra", architecture: "applegpu_g17d") == nil)
        #expect(Profile.defaults([Profile.key: "P3:gdn"], gpu: "Apple M5 Max", architecture: "applegpu_g17s") == nil)
        let off = Profile.defaults([Profile.key: "P3:gdn-off"], gpu: "", architecture: "")
        #expect(off?[prefix + "GDN_MULTIROW_DEFERRED"] == "0")
    }

    @Test func deferredReplayArmsDoNotLeakAcrossModelScopes() {
        let state = prefix + "GDN_DEFERRED_STATE"
        let multi = prefix + "GDN_MULTIROW_DEFERRED"
        for (arm, single, batch) in [("P3:gdn-off", false, false), ("P3:gdn", true, true),
                                     ("P3:gdn-parent", true, false)] {
            let values = settings(arm)
            #expect(values[prefix + "B3_BLOCK_GATHER"] == nil)
            Qwen4ExpEnvironment.$modelSnapshot.withValue(.init(values)) {
                #expect(Qwen4ExpGDNDeferred.enabledByEnvironment == single)
                #expect(Qwen4ExpGDNMultirowDeferred.enabledByEnvironment == batch)
            }
        }
        let killed = settings("P3:gdn", [Profile.disableKey: "GDN_DEFERRED_STATE"])
        #expect(killed[state] == "0")
        #expect(killed[multi] == nil)
        #expect(settings("P3:gdn", [multi: "0"])[multi] == "0")
        #expect(settings("P3:gdn", [state: "0"])[multi] == nil)
        #expect(settings("P3:gdn", [prefix + "B3_BLOCK_GATHER": "pair"])[multi] == nil)
    }

    @Test func deferredRollbackOverridesSelectorsAndInheritedEnables() {
        let state = prefix + "GDN_DEFERRED_STATE"
        let multi = prefix + "GDN_MULTIROW_DEFERRED"
        for selector in ["QSA_B3_K_FIRST", "B3_BLOCK_GATHER", "B3_GATEUP_REUSE", "KERNEL_CHOICE_PINS"] {
            for token in ["0", "1", "pair", ""] {
                let input = [Profile.key: "P3:gdn-off", prefix + selector: token, state: "1", multi: "1"]
                for values in [input, Qwen4ExpEnvironment.applyingGDNKill(input), settings("P3:gdn-off", input)] {
                    Qwen4ExpEnvironment.$modelSnapshot.withValue(.init(values)) {
                        #expect(Qwen4ExpEnvironment.snapshot[prefix + selector] == token)
                        #expect(Qwen4ExpEnvironment.snapshot[state] == "0")
                        #expect(Qwen4ExpEnvironment.snapshot[multi] == "0")
                        #expect(!Qwen4ExpGDNDeferred.enabledByEnvironment)
                        #expect(!Qwen4ExpGDNMultirowDeferred.enabledByEnvironment)
                    }
                }
            }
        }
        #expect(settings("P3:gdn-off", [prefix + "QSA_B3_K_FIRST": "0"])[state] == "0")
    }
}
