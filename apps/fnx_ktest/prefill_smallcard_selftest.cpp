// apps/fnx_ktest/prefill_smallcard_selftest.cpp - port of the small-card
// prompt-path blocks of Strata's src/core/arch_defaults_test.cpp (lines
// 648-672, 673-700 and 719-747; row 1.3 A3). Their prefill::small_card_
// kernels_on / pf_fused_env_effective / own_only_user_named checks are
// dropped: this engine has no FNX_PF_FUSED layout switch (the grouped MMQ
// pipeline is the only, unfused, prompt layout), so those parts have no
// counterpart here. Everything that decides the rule itself is kept with
// every CHECK body and comment unchanged (namespace strata -> fnx).
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../../src/core/prefill/small_card_rule.hpp"

namespace prules3 {

// one CHECK macro; the test declares its own `failed`
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

bool small_card_rule_test() {
    int failed = 0;
    {
        using namespace fnx;
        // the small-card prompt path: one CUDA card, a native pack, a default prompt chunk below 8,192 tokens
        auto sc = [](long long chunk, bool hip = false, int stages = 1, bool native = true, bool v026 = false, bool fe = false, bool le = false) {
            return small_card_prompt_path(chunk, hip, stages, native, v026, fe, le);
        };
        CHECK(sc(2048).fused_off && sc(2048).layer_major);                  // ~1.3K engine slots (measured -29% / -44% / -50%)
        CHECK(sc(3840).fused_off && sc(3840).layer_major);
        CHECK(sc(5888).fused_off && sc(5888).layer_major);                  // ~1.9K slots: still a win (-9..-16%)
        CHECK(sc(8191).any());                                              // the boundary: below 8,192 ...
        CHECK(!sc(8192).any());                                             // ... and not at it (the default is the faster path from there: +7..+25%)
        CHECK(!sc(16384).any());
        CHECK(!sc(0).any());                                                // no chunk (no borrowing, or an explicit --prefill): nothing to decide on
        CHECK(!sc(-1).any());
        CHECK(!sc(2048, true).any());                                       // a HIP build: no layer-major, the fused experts differ
        CHECK(!sc(2048, false, 2).any());                                   // a layer split: the owner has not decided that one
        CHECK(!sc(2048, false, 4).any());
        CHECK(sc(2048, false, 0).any());                                    // (stages 0 = not counted: one card)
        CHECK(!sc(2048, false, 1, false).any());                            // a non-native (Q2_0) pack: not measured
        CHECK(!sc(2048, false, 1, true, true).any());                       // STRATA_DEFAULTS=026
        CHECK(!sc(2048, false, 1, true, false, true).any());                // STRATA_PF_FUSED named by the user (either value): the user's path
        CHECK(sc(2048, false, 1, true, false, false, true).fused_off);      // STRATA_PREFILL_LAYER_MAJOR named: the walk is theirs ...
        CHECK(!sc(2048, false, 1, true, false, false, true).layer_major);   // ... the expert path still follows the rule
        CHECK(!sc(2048, false, 1, true, false, true, true).any());          // both named: nothing changes
    }
    {
        using namespace fnx;
        // the small-card path over the card sizes of the measured grid (RTX A4000 held to N MiB free, IQ2_XS, no MTP; default chunk the rule sees):
        // where it fires (their fused-kernel-override checks dropped: no layout switch in this engine)
        struct Row { long long mib, dflt; bool fires; };
        const Row rows[] = {{7000, 2048, true}, {8000, 4096, true}, {8500, 5120, true}, {9000, 6144, true}, {9500, 7168, true},
                            {10000, 8192, false}, {12000, 12288, false}, {16376, 20480, false}};
        for (const Row& r : rows) {
            const SmallCardPromptPath pp = small_card_prompt_path(r.dflt, false, 1, true, false, false, false);
            CHECK(pp.any() == r.fires);
            CHECK(pp.fused_off == r.fires && pp.layer_major == r.fires);
        }
        CHECK(small_card_prompt_path(2048, false, 1, true, false, true, false).any() == false);   // STRATA_PF_FUSED named by hand: the user's path, no rule
        CHECK(small_card_prompt_path(2048, true, 1, true, false, false, false).any() == false);   // HIP: unchanged
    }
    {
        using namespace fnx;
        // the layer-major prompt walk (#3976): off by default on every build (owner's yes 2026-11-02: a layer split reads 32K 37-55% sooner chunk-major on
        // 2x A6000, 8K level); it was on for a CUDA layer split
        CHECK(!prefill_layer_major_default(false, 2));                      // 2x RTX A4000 / A6000 (was on)
        CHECK(!prefill_layer_major_default(false, 4));
        CHECK(!prefill_layer_major_default(false, 1));                      // one GPU: opt-in only
        CHECK(!prefill_layer_major_default(false, 0));
        CHECK(!prefill_layer_major_default(true, 2));                       // HIP builds
        CHECK(!prefill_layer_major_default(false, 2, true));                // STRATA_DEFAULTS=026
        CHECK(!prefill_layer_major_default(true, 1, true));
        // the variable wins both ways, whatever the rule says
        CHECK(!prefill_layer_major_resolve("0", false, 2));                 // the off switch
        CHECK(prefill_layer_major_resolve("1", false, 1));                  // the opt-in of the first ports: one GPU too
        CHECK(prefill_layer_major_resolve("1", false, 2, true));            // explicit beats STRATA_DEFAULTS=026
        CHECK(!prefill_layer_major_resolve("0", false, 2, false));
        CHECK(!prefill_layer_major_resolve("0", true, 2));
        CHECK(prefill_layer_major_resolve("2", false, 1));                  // any non-zero number is on
        CHECK(!prefill_layer_major_resolve("off", false, 2));               // text that reads as 0 is off (atoi), as before this rule existed
        // unset: the rule
        CHECK(!prefill_layer_major_resolve(nullptr, false, 2));             // unset on a layer split: chunk-major
        CHECK(!prefill_layer_major_resolve("", false, 2));                  // (empty text is unset)
        CHECK(prefill_layer_major_resolve("1", false, 2));                  // by hand it still turns it on on a split
        CHECK(prefill_layer_major_resolve("1", false, 4, true));            // and beats STRATA_DEFAULTS=026
        CHECK(!prefill_layer_major_resolve("0", false, 3));
        CHECK(!prefill_layer_major_resolve(nullptr, false, 1));
        CHECK(!prefill_layer_major_resolve(nullptr, false, 2, true));
        CHECK(!prefill_layer_major_resolve(nullptr, true, 2));
    }
    if (failed) { std::fprintf(stderr, "small_card_rule_test: %d check(s) failed\n", failed); return false; }
    std::printf("small_card_rule_test: all checks passed\n");
    return true;
}

}  // namespace prules3
