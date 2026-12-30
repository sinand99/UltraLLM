// apps/fnx_ktest/prefill_rules_selftest.cpp - VERBATIM ports of Strata's
// pure-C++ rule tests tests/prefill/stream_floor_rule_test.cpp and
// tests/prefill/switch_point_rule_test.cpp (row 1.3, §20: "port test +
// rule together"). Their main()s became functions called from fnx_ktest;
// every CHECK body and comment is unchanged (namespace strata -> fnx).
// Zero GPU, zero model.
//
// NOTE (owner 2026-12-30, Progress.md "R1.3 NOTE"): the switch_point
// constants are an RTX A6000 fit carried to other cards by constants_for();
// after the A3 gate run we measure OUR card's real crossing and re-fit the
// constants locally if the scaled model is off by more than one grid step.
// These tests pin the MECHANISM, not the fitted values.
#include <cmath>
#include <cstdio>
#include <cstdint>

#include "../../src/core/prefill/stream_floor_rule.hpp"
#include "../../src/core/prefill/switch_point_rule.hpp"

namespace prules {

// ---- stream_floor_rule_test.cpp (tests/prefill, verbatim) ----
bool stream_floor_rule_test() {
    using fnx::prefill::kStreamFloorDefault;
    using fnx::prefill::kFusedOnlyFloor;
    using fnx::prefill::kTrellisCudaFloor;
    using fnx::prefill::stream_floor_default;
    static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
    static_assert(kStreamFloorDefault == 1024, "the default floor is the discrete cards' measured 1,024");
    static_assert(kFusedOnlyFloor >= 1 && kFusedOnlyFloor < kStreamFloorDefault, "the fused-only floor is below the default");
    // the staged fused entry off (STRATA_PF_STAGED_FO=0, or its prerequisites missing): step one's rule
    CHECK(stream_floor_default(true, true, false) == kFusedOnlyFloor);
    CHECK(stream_floor_default(true, false, false) == kStreamFloorDefault);   // a layer on MMQ or the FP16 path: unchanged
    CHECK(stream_floor_default(false, true, false) == kStreamFloorDefault);   // another class (not measured): unchanged
    CHECK(stream_floor_default(false, false, false) == kStreamFloorDefault);
    // the entry on: pieces below 1,024 take it, the long path from 1,024 up, on every class
    CHECK(stream_floor_default(true, true, true) == kStreamFloorDefault);
    CHECK(stream_floor_default(true, false, true) == kStreamFloorDefault);
    CHECK(stream_floor_default(false, true, true) == kStreamFloorDefault);    // the entry on another class: stays
    CHECK(stream_floor_default(false, false, true) == kStreamFloorDefault);
    // a build without MMQ with a non-native pack on the fused kernels (the Q2_0 pack): the floor is 64 on every class, whatever the other flags
    CHECK(stream_floor_default(false, false, false, true) == kFusedOnlyFloor);
    CHECK(stream_floor_default(true, true, true, true) == kFusedOnlyFloor);
    CHECK(stream_floor_default(false, true, true, true) == kFusedOnlyFloor);
    // a build with MMQ, or a pack that is not plain-and-fused: false there, the rows above unchanged
    CHECK(stream_floor_default(false, false, false, false) == kStreamFloorDefault);
    CHECK(stream_floor_default(true, true, true, false) == kStreamFloorDefault);
    // a build without MMQ on a gfx12 card with a native pack of trellis pairs on the fused kernels (Gyro-S on the R9700): 64 whatever the entry and the class
    CHECK(stream_floor_default(false, false, true, false, true) == kFusedOnlyFloor);
    CHECK(stream_floor_default(false, false, false, false, true) == kFusedOnlyFloor);
    CHECK(stream_floor_default(true, true, true, false, true) == kFusedOnlyFloor);
    // a build without MMQ on a CUDA card where the fused trellis kernels run (Gyro-S on an RTX A6000, sm_86 with 84 SMs): kTrellisCudaFloor whatever the entry and the class
    CHECK(stream_floor_default(false, false, false, false, false, true) == kTrellisCudaFloor);
    CHECK(stream_floor_default(false, false, true, false, false, true) == kTrellisCudaFloor);
    CHECK(stream_floor_default(true, true, true, false, false, true) == kTrellisCudaFloor);
    CHECK(kTrellisCudaFloor >= 1 && kTrellisCudaFloor <= kStreamFloorDefault);
    // the gfx12 rows stay as gated: the CUDA flag adds nothing to them (the two flags are never both true in one build)
    CHECK(stream_floor_default(false, false, false, false, true, false) == kFusedOnlyFloor);
    CHECK(stream_floor_default(false, false, false, false, true, true) == kFusedOnlyFloor);
    // no CUDA flag (a build with MMQ, another card, another format set): the rows above stand
    CHECK(stream_floor_default(false, false, true, false, false, false) == kStreamFloorDefault);
    CHECK(stream_floor_default(true, false, false, false, false, false) == kStreamFloorDefault);
    CHECK(stream_floor_default(false, false, true, false, false) == kStreamFloorDefault);
    CHECK(stream_floor_default(false, true, true, false, false) == kStreamFloorDefault);
    // Windows gfx1151, an all-trellis set on the fused kernels (STRATA_PF_TQ_G1151 on, a build without MMQ): the gfx12 floor, entry on or off
    CHECK(stream_floor_default(true, true, true, false, false, false, true) == kFusedOnlyFloor);
    CHECK(stream_floor_default(true, true, false, false, false, false, true) == kFusedOnlyFloor);
    // the same set with the flag false (switch off, Linux, a build with MMQ, another format set): the rows above stand
    CHECK(stream_floor_default(true, true, true, false, false, false, false) == kStreamFloorDefault);
    CHECK(stream_floor_default(true, false, false, false, false, false, false) == kStreamFloorDefault);
    CHECK(stream_floor_default(false, false, false, false, false, false, false) == kStreamFloorDefault);
    // the gfx12 and CUDA rows are not changed by the new flag's default
    CHECK(stream_floor_default(false, false, false, false, true, false, false) == kFusedOnlyFloor);
    CHECK(stream_floor_default(false, false, false, false, false, true, false) == kTrellisCudaFloor);
    if (failed) {
        std::fprintf(stderr, "stream_floor_rule_test: %d check(s) failed\n", failed);
        return false;
    }
    std::printf("stream_floor_rule_test: OK\n");
    return true;
}

// ---- switch_point_rule_test.cpp (tests/prefill, verbatim) ----
bool switch_point_rule_test() {
    namespace sp = fnx::prefill::switch_point;
    static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
    static_assert(sp::kFloorDefault == 1024, "the default floor is 1,024");
    const sp::Constants k;
    const int64_t total = 24576;   // 48 layers x 512 experts (Flash-Next)

    // every expert resident (or an unknown card): exactly the default
    CHECK(sp::floor_for(total, total) == 1024);
    CHECK(sp::floor_for(total + 5, total) == 1024);
    CHECK(sp::floor_for(0, 0) == 1024);
    CHECK(sp::floor_for(-1, total) == 1024);
    CHECK(sp::floor_for(5000, 0) == 1024);

    // the floor is a multiple of the chunk grid, within [1024, kFloorMax], for every resident count
    int64_t prev = 0;
    bool seen_move = false;
    for (int64_t res = 0; res <= total; res += 64) {
        const int64_t f = sp::floor_for(res, total);
        CHECK(f >= 1024 && f <= sp::kFloorMax);
        CHECK((f - 1024) % sp::kGrid == 0);
        if (f != 1024) seen_move = true;
        (void) prev;
        prev = f;
    }
    CHECK(seen_move);

    // the A6000 / UD-Q4_K_XL card: between the measured 2,049 (staged 1.28x faster) and 8,193 (staged 26% slower), about the measured crossing at 4,097
    {
        const int64_t res = (int64_t) (0.55 * total);   // 55% resident, as fitted
        const int64_t f = sp::floor_for(res, total);
        CHECK(f > 2049 && f < 8193);
    }
    // the same card with the measured X (about 12,097 non-resident): the model's own crossing is 4,0xx
    {
        const double X = 12097.0;
        CHECK(sp::advantage_ms(1100, X, k) > 0.0);
        CHECK(sp::advantage_ms(2049, X, k) > 0.0);
        CHECK(sp::advantage_ms(8193, X, k) < 0.0);
        const int64_t f = sp::floor_for(total - (int64_t) X, total);
        CHECK(f >= 4096 && f <= 4608);   // the fit's own crossing, on the grid
    }
    // more resident experts never raise the floor
    {
        int64_t prevf = 0;
        for (int64_t res = total / 2; res <= total; res += 512) {
            const int64_t f = sp::floor_for(res, total);
            CHECK(prevf == 0 || f <= prevf);
            prevf = f;
        }
    }
    // the uncovered share: 1 below t0, falling, never above 1
    CHECK(sp::uncovered(100, k) == 1.0);
    CHECK(sp::uncovered(1100, k) > sp::uncovered(4097, k));
    CHECK(sp::uncovered(8193, k) < 0.2);
    CHECK(sp::uncovered(0, k) == 1.0);

    // the per-card scaling (SWITCH-POINT-2): copy terms x blob/link, compute terms x 84/SMs
    {
        const sp::Card base;   // the fit card itself: 3.19 MB, 12.2 GB/s, 84 SMs
        const sp::Constants kb = sp::constants_for(base);
        CHECK(kb.c_p == k.c_p && kb.c_s == k.c_s && kb.a_p == k.a_p && kb.a_s == k.a_s);   // base = identity
        const sp::Card half_link{3.19, 6.1, 84};
        const sp::Constants kh = sp::constants_for(half_link);
        CHECK(std::abs(kh.c_p - k.c_p * 2.0) < 1e-12 && std::abs(kh.c_s - k.c_s * 2.0) < 1e-12);
        CHECK(kh.a_p == k.a_p && kh.a_s == k.a_s);                       // compute unchanged
        const sp::Card half_sm{3.19, 12.2, 42};
        const sp::Constants kf = sp::constants_for(half_sm);
        CHECK(std::abs(kf.a_p - k.a_p * 2.0) < 1e-12 && std::abs(kf.a_s - k.a_s * 2.0) < 1e-12);
        CHECK(kf.c_p == k.c_p && kf.c_s == k.c_s);                       // copy unchanged
        CHECK(sp::card_known(half_sm));
        CHECK(!sp::card_known(sp::Card{0.0, 12.2, 84}));
        CHECK(!sp::card_known(sp::Card{3.19, 0.0, 84}));
        CHECK(!sp::card_known(sp::Card{3.19, 12.2, 0}));
        // an unknown card: the default
        CHECK(sp::floor_for_card(12479, total, sp::Card{0.0, 12.2, 84}) == 1024);
        // an A4000-class card (1.44 MB, 10.5 GB/s, 48 SMs): a real floor, on the grid, never below the default
        const int64_t f4 = sp::floor_for_card(total - 12097, total, sp::Card{1.44, 10.5, 48});
        CHECK(f4 >= 1024 && f4 <= sp::kFloorMax && f4 % sp::kGrid == 0);
        CHECK(f4 > 1024);
    }
    // the share's limit: 1.6x on the grid; 0 (the share's own default stays) when the floor did not move
    CHECK(sp::share_limit_for(1024) == 0);
    CHECK(sp::share_limit_for(2048) == 3072);                        // A4000: measured break-even about 2,900
    CHECK(sp::share_limit_for(3840) % sp::kGrid == 0 && sp::share_limit_for(3840) > 3840);

    // the class the rule is on for by default: CUDA, discrete, one GPU, the probe ran, cc 8.6; the env: unset = class, "1" = any CUDA card, anything else = off
    {
        sp::DeviceClass d;
        d.cuda = true; d.discrete = true; d.single_gpu = true; d.link_probed = true;
        d.cc_major = 8; d.cc_minor = 6;
        CHECK(sp::in_default_class(d) && sp::enabled(d, -1));
        CHECK(sp::enabled(d, 1));
        CHECK(!sp::enabled(d, 0));
        d.cc_minor = 9;
        CHECK(!sp::in_default_class(d));
        CHECK(!sp::enabled(d, -1));
        CHECK(sp::enabled(d, 1));                                // the explicit opt-in on an unmeasured CUDA card
        d.cc_minor = 6; d.single_gpu = false;
        CHECK(!sp::enabled(d, -1));                              // two cards / a layer split: out
        d.single_gpu = true; d.link_probed = false;
        CHECK(!sp::enabled(d, -1));                              // no probe: out
        d.link_probed = true; d.discrete = false;
        CHECK(!sp::enabled(d, -1));                              // integrated: out
        d.discrete = true; d.cuda = false;
        CHECK(!sp::enabled(d, -1));                              // HIP: never, even opt-in
        CHECK(!sp::enabled(d, 1));
    }
    CHECK(sp::env_state(nullptr) == -1);
    CHECK(sp::env_state("") == -1);
    CHECK(sp::env_state("1") == 1);
    CHECK(sp::env_state("0") == 0);
    CHECK(sp::env_state("auto") == 0);
    CHECK(sp::env_state("10") == 0);

    if (failed) {
        std::fprintf(stderr, "switch_point_rule_test: %d check(s) failed\n", failed);
        return false;
    }
    std::printf("switch_point_rule_test: OK\n");
    return true;
}

}  // namespace prules
