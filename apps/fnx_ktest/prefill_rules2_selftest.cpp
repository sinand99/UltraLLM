// apps/fnx_ktest/prefill_rules2_selftest.cpp - VERBATIM ports of Strata's
// tests/prefill/{equal_cut,fit_out,loan,plain_floor,share_own,staged_fo,staged_group}_rule(s)_test.cpp
// (row 1.3, §20). main() -> a bool function per test; every CHECK body and
// comment unchanged (namespace strata -> fnx; their env-var names in the
// comments are kept as written there). Zero GPU, zero model.
//
// NOTE (owner 2026-12-30, Progress.md "R1.3 NOTE #3"): several rules carry
// other cards' measured constants (equal_cut's kEqualMin* are RTX 4090 /
// RTX 5070 rows; plain_floor 1,536 is an RTX 5070 row; the fit_out scan
// model is an RTX 5070 loan curve). These tests pin the MECHANISM with
// their measured values as the model reference; our own card's constants
// are re-fit after the A3 gate run, in the .hpp, marked as local.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>

#include "../../src/core/prefill/equal_cut_rule.hpp"
#include "../../src/core/prefill/fit_out_rule.hpp"
#include "../../src/core/prefill/loan_rules.hpp"
#include "../../src/core/prefill/plain_floor_rule.hpp"
#include "../../src/core/prefill/share_own_rule.hpp"
#include "../../src/core/prefill/staged_fo_rule.hpp"
#include "../../src/core/prefill/staged_group_rule.hpp"

namespace prules2 {

// one CHECK macro for all ports; each test declares its own `failed`
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

// ---------------------------------------------------------------- equal_cut
bool equal_cut_rule_test() {
    int failed = 0;
    namespace ec = fnx::prefill::equal_cut;

// How a long prompt segment is cut into chunks (equal_cut_rule.hpp): no GPU, no model.

// the older opt-in's lambda as it stands in generate.cpp (STRATA_PREFILL_EQUAL=1), kept here as the reference
    auto old_request_chunk = [](int64_t tokens, int64_t max_chunk) {
        if (tokens <= 0 || max_chunk <= 0) return int64_t(0);
        const int64_t rounded = tokens > std::numeric_limits<int64_t>::max() - 255 ? tokens : ((tokens + 255) / 256) * 256;
        return std::min(max_chunk, rounded);
    };
    auto old_equal_chunk = [&](int64_t tokens, int64_t max_chunk, int64_t floor) -> int64_t {
        const int64_t plain = old_request_chunk(tokens, max_chunk);
        if (tokens <= 0 || max_chunk <= 0) return int64_t(0);
        const int64_t n = tokens / max_chunk + (tokens % max_chunk != 0);
        const int64_t last = tokens - (n - 1) * max_chunk;
        if (n <= 1 || last < floor) return plain;
        const int64_t per = tokens / n + (tokens % n != 0);
        const int64_t rounded = per > std::numeric_limits<int64_t>::max() - 255 ? per : ((per + 255) / 256) * 256;
        return std::min(max_chunk, rounded);
    };

    // the chunks the reading loop makes of `tokens` at chunk `c` (prefill.cpp run_impl: T = min(C, n - c0)): count, smallest, largest
    struct Cutout { int64_t n, lo, hi, last; };
    auto cut_of = [&](int64_t tokens, int64_t c) {
        Cutout r{0, std::numeric_limits<int64_t>::max(), 0, 0};
        for (int64_t c0 = 0; c0 < tokens; c0 += c) {
            const int64_t t = std::min(c, tokens - c0);
            ++r.n;
            r.lo = std::min(r.lo, t);
            r.hi = std::max(r.hi, t);
            r.last = t;
        }
        return r;
    };

    const int64_t F = 1536;   // the plain pack's floor on a discrete card in a build without MMQ
    // ---- the switch
    CHECK(ec::pick(nullptr, true) == ec::Cut::equal);     // unset, one GPU: the equal cut
    CHECK(ec::pick("1", true) == ec::Cut::equal);
    CHECK(ec::pick("0", true) == ec::Cut::today);         // the way back
    CHECK(ec::pick("0", false) == ec::Cut::today);
    CHECK(ec::pick(nullptr, false) == ec::Cut::today);    // a layer split: today's cut
    CHECK(ec::pick("1", false) == ec::Cut::opt_in);       // a layer split that asks for the older opt-in keeps it
    CHECK(ec::pick("", true) == ec::Cut::equal);
    CHECK(ec::pick("", false) == ec::Cut::today);

    // ---- the examples measured on the RTX 5070 (auto chunk 10,240 without MMQ, 9,984 with it)
    {
        const int64_t c = ec::equal_chunk(20932, 10240, F);   // today 10,240 x 2 + 452
        CHECK(c == 6978);
        const auto k = cut_of(20932, c);
        CHECK(k.n == 3 && k.hi == 6978 && k.last == 6976);
    }
    CHECK(ec::equal_chunk(32000, 10240, F) == 8000 && cut_of(32000, 8000).n == 4 && cut_of(32000, 8000).lo == 8000);
    CHECK(ec::equal_chunk(14000, 10240, F) == 7000 && cut_of(14000, 7000).n == 2);
    CHECK(ec::equal_chunk(20000, 9984, F) == 6667 && cut_of(20000, 6667).n == 3 && cut_of(20000, 6667).last == 6666);
    CHECK(ec::equal_chunk(20000, 10240, F) == 10000);
    CHECK(ec::equal_chunk(20931, 10240, F) == 6977 && cut_of(20931, 6977).lo == 6977 && cut_of(20931, 6977).n == 3);
    CHECK(ec::equal_chunk(14001, 10240, F) == 7001 && cut_of(14001, 7001).n == 2);
    CHECK(ec::equal_chunk(22980, 10240, F) == 7660);
    CHECK(ec::equal_chunk(18932, 10240, F) == 9466);
    // a segment that fits one chunk is unchanged (today's chunk: rounded up to 256, at most the chunk)
    for (int64_t t : {1, 255, 256, 300, 999, 1000, 1536, 8000, 10239, 10240})
        CHECK(ec::equal_chunk(t, 10240, F) == ec::today_chunk(t, 10240));
    CHECK(ec::equal_chunk(10241, 10240, F) == 10240);        // 10,240 + 1: today's cut, the last chunk is not short
    // kEqualMinChunk2 / kEqualMinChunk (RTX 4090 24 GB, IQ3_S, chunk 8,192): with a configured chunk of 8,192 or more,
    // two equal chunks under 5,400 (a segment under 10,800, a prompt under 10,801) or three under 6,144 keep today's cut
    CHECK(ec::equal_chunk(8279, 8192, 3072) == 8192 && ec::declined_equal(8279, 8192, 3072) == 4140);    // 8,192 + 87
    CHECK(ec::equal_chunk(10799, 8192, 3072) == 5400 && ec::declined_equal(10799, 8192, 3072) == 0);     // a 10,800-token prompt: 2 x 5,400
    CHECK(ec::equal_chunk(10800, 8192, 3072) == 5400 && ec::declined_equal(10800, 8192, 3072) == 0);     // 2 x 5,400
    CHECK(ec::equal_chunk(11000, 8192, 3072) == 5500 && ec::declined_equal(11000, 8192, 3072) == 0);     // 2 x 5,500
    CHECK(ec::equal_chunk(12286, 8192, 3072) == 6143);      // two: 6,143 is above 5,400, equal (before: today's 8,192 + 4,094)
    CHECK(ec::equal_chunk(12287, 8192, 3072) == 6144);
    CHECK(ec::equal_chunk(12288, 8192, 3072) == 6144 && ec::declined_equal(12288, 8192, 3072) == 0);
    CHECK(ec::equal_chunk(18430, 8192, 3072) == 6144);      // 3 x 6,144: at the limit, equal
    CHECK(ec::equal_chunk(18431, 8192, 3072) == 6144 && ec::declined_equal(18431, 8192, 3072) == 0);      // ceil(18,431 / 3) = 6,144: accepted
    CHECK(ec::equal_chunk(20000, 8192, 3072) == 6667 && ec::declined_equal(20000, 8192, 3072) == 0);     // 3 x 6,667 stays
    CHECK(ec::equal_chunk(32000, 8192, 3072) == 8000 && ec::declined_equal(32000, 8192, 3072) == 0);     // 4 x 8,000 stays
    CHECK(ec::equal_chunk(10500, 10496, F) == 10496 && ec::declined_equal(10500, 10496, F) == 5250);     // 10,496 + 4: two: 5,250 is short, today's cut
    CHECK(ec::equal_chunk(11000, 10496, F) == 5500 && ec::declined_equal(11000, 10496, F) == 0);
    CHECK(ec::equal_chunk(7000, 4096, 3072) == 3500 && ec::declined_equal(7000, 4096, 3072) == 0);       // a configured chunk under 8,192: the old rule stands
    CHECK(ec::equal_min_chunk(2) == 5400 && ec::equal_min_chunk(3) == 6144 && ec::equal_min_chunk(4) == 6144);
    CHECK(ec::short_equal(5399, 2, 8192) && !ec::short_equal(5400, 2, 8192));
    CHECK(ec::short_equal(6143, 3, 8192) && !ec::short_equal(6144, 3, 8192));
    // the cases the change is for: today's cut leaves a short tail under the floor, the equal cut evens it out
    CHECK(ec::today_chunk(20932, 10240) == 10240 && cut_of(20932, 10240).last == 452);   // today: 10,240 x 2 + 452
    CHECK(cut_of(20932, ec::equal_chunk(20932, 10240, F)).n == 3 && cut_of(20932, ec::equal_chunk(20932, 10240, F)).lo >= 6976);
    CHECK(cut_of(32000, 10240).last == 1280);                                            // today: 10,240 x 3 + 1,280
    CHECK(ec::equal_chunk(32000, 10240, F) == 8000);                                     // 4 x 8,000
    CHECK(ec::equal_chunk(32000, 10240, 3072) == 8000);                                  // the CPU share's floor too
    // a small chunk: the EQUAL chunk itself would fall under the floor (auto chunk 4,096, CPU share floor 3,072):
    // today's 4,096 + 904 keeps a streamed chunk; 2 x 2,500 would put both under the floor
    CHECK(ec::equal_chunk(5000, 4096, 3072) == 4096);
    CHECK(ec::equal_chunk(5000, 4096, F) == 2500);                                       // a 1,536 floor: 2 x 2,500 streams
    CHECK(ec::equal_chunk(7000, 4096, 3072) == 3500);                                    // 2 x 3,500: both at or above the floor
    CHECK(ec::equal_chunk(6100, 4096, 3072) == 4096);                                    // 2 x 3,050: under the floor, today's cut
    // a cut whose chunks would fall under the floor keeps today's cut (a small chunk)
    CHECK(ec::equal_chunk(2100, 2048, F) == 2048);                                       // 2 x 1,050 would both walk staged
    CHECK(ec::equal_chunk(3100, 2048, F) == 1550);                                       // 2 x 1,550: the last chunk at or above the floor, equal
    // the loan guard
    CHECK(ec::loan_ok(100, 120) && ec::loan_ok(120, 120));
    CHECK(!ec::loan_ok(121, 120));
    CHECK(ec::keep_equal(900, 700, 800));                     // today's loan does not fit, the equal one does
    CHECK(!ec::keep_equal(700, 600, 800));                    // today's fits: keep today's cut
    CHECK(!ec::keep_equal(900, 850, 800));                    // neither fits: keep today's (the caller halves it)
    // the three cuts
    CHECK(ec::chunk(ec::Cut::today, 20932, 10240, F) == 10240);
    CHECK(ec::chunk(ec::Cut::equal, 20932, 10240, F) == 6978);
    CHECK(ec::chunk(ec::Cut::opt_in, 20932, 10240, F) == 10240);   // the opt-in keeps the 452-token last chunk under the floor
    CHECK(ec::chunk(ec::Cut::opt_in, 22980, 10240, F) == 7680);    // the opt-in's 256-grid even
    CHECK(ec::chunk(ec::Cut::equal, 22980, 10240, F) == 7660);
    // constexpr: the rules are compile-time functions
    static_assert(ec::equal_chunk(32000, 10240, 1536) == 8000, "constexpr equal chunk");
    static_assert(ec::pick("0", true) == ec::Cut::today, "constexpr switch");

    // ---- the properties, over a sweep of segment lengths and chunks (non-multiples of 256 too: a numeric --prefill N)
    long long cases = 0;
    for (int64_t mc : {1024, 2048, 3072, 4096, 6144, 8192, 9216, 10240, 10496, 16384, 32768}) {
        for (int64_t floor : {64, 1024, 1536, 3072}) {
            for (int64_t t = 1; t <= 14000; t += (t < 4 * mc ? 7 : 997)) {
                ++cases;
                const int64_t c = ec::chunk(ec::Cut::equal, t, mc, floor);
                const Cutout k = cut_of(t, c);
                CHECK(c > 0 && c <= mc);                                   // a real chunk, at most the configured one
                CHECK(k.n <= cut_of(t, mc).n);                             // never more chunks than today's cut
                if (c == ec::today_chunk(t, mc)) continue;                 // kept today's cut (a chunk would be short): unchanged
                CHECK(k.lo >= floor || k.n == 1);                          // every chunk streams, or it is one chunk
                CHECK(k.hi - k.lo <= k.n - 1);                             // equal: the chunks differ by at most the remainder
            }
        }
    }
    // the older opt-in lambda equals the rule's opt_in path (value for value)
    for (int64_t mc : {1024, 2048, 3072, 4096, 6144, 8192, 10240}) {
        for (int64_t floor : {1024, 1536, 3072}) {
            for (int64_t t = 0; t <= 14000; t += 7)
                CHECK(ec::opt_in_chunk(t, mc, floor) == old_equal_chunk(t, mc, floor));
        }
    }
    if (failed) { std::fprintf(stderr, "equal_cut_rule_test: %d check(s) failed\n", failed); return false; }
    std::printf("equal_cut_rule_test: all checks passed (%lld cases)\n", cases);
    return true;
}

// ---------------------------------------------------------------- fit_out
bool fit_out_rule_test() {
    int failed = 0;
    namespace fo = fnx::prefill::fit_out;

// Which tail the serve auto chunk scan counts in a build without MMQ (fit_out_rule.hpp): no GPU, no model.
// The scan modelled with the loans measured on an RTX 5070 12 GB (Q2_0 plain pack, build without MMQ, 2026-11-14,
// RESULTS-CHUNK-BALANCE job cb4k): 3,572 slots at 9,984 tokens with today's tail (the start-up borrow), 3,391 at 9,984
// with tail 0 (a request's own layout), 3,417 at 9,216 with today's tail; 0.2018 slots per token between 9,216 and 9,984.
// Cache slots from the auto sizing (1.3175 MiB a slot): 3,851 on the 12 GB card, about 6,960 for 16 GB.

    auto loan = [](int64_t t, int64_t tail) {
        return tail < 0 ? 1558 + t * 2018 / 10000 : 1377 + t * 2018 / 10000;
    };
    auto scan = [&](int64_t slots, int64_t tail) {
        return fo::biggest_chunk(32768, [&](int64_t c) { return fo::loan_fits(loan(c, tail), slots, 128, 90, true); });
    };

    // the model reproduces the measured loans and today's chunk
    CHECK(loan(9984, -1) == 3572);
    CHECK(loan(9984, 0) == 3391);
    CHECK(loan(9216, -1) == 3416 || loan(9216, -1) == 3417);

    // which tail: 0 only in the case where no layout above small_max can carry a short tail
    fo::ScanCase on; on.auto_chunk = on.one_gpu = on.tail_loan = on.equal_cut = on.fused_at_chunk = true;
    CHECK(fo::scan_tail(on) == 0);
    {
        fo::ScanCase c = on; c.auto_chunk = false; CHECK(fo::scan_tail(c) == -1);      // an explicit chunk
        c = on; c.one_gpu = false; CHECK(fo::scan_tail(c) == -1);                      // a split, a peer card, slots, head alias
        c = on; c.tail_loan = false; CHECK(fo::scan_tail(c) == -1);                    // the tail-loan switch off
        c = on; c.equal_cut = false; CHECK(fo::scan_tail(c) == -1);                    // the equal cut off: today's count
        c = on; c.small_path = true; CHECK(fo::scan_tail(c) == -1);                    // the small-card prompt path
        c = on; c.fused_at_chunk = false; CHECK(fo::scan_tail(c) == -1);               // no fused layout: no tail is carved
    }
    // with the equal cut off the chunk is today's whatever the tail-0 scan would find
    CHECK(fo::pick(9216, 10240, -1) == 9216);
    CHECK(fo::pick(9216, 10240, 0) == 10240);
    CHECK(fo::pick(9216, 8960, 0) == 9216);            // never smaller than today's

    // 12 GB (3,851 slots): today 9,216 (measured), tail 0 10,240 (the build with MMQ takes 9,984 there)
    CHECK(scan(3851, -1) == 9216);
    CHECK(scan(3851, 0) == 10240);
    CHECK(fo::pick(scan(3851, -1), scan(3851, 0), fo::scan_tail(on)) == 10240);
    // the start-up loan of 10,240 with today's tail keeps the 128-slot floor (the engine checks it before taking the chunk)
    CHECK(fo::loan_fits(loan(10240, -1), 3851, 128, 90, false));
    // 16 GB (about 6,960 slots): 23,296 today, 24,064 with tail 0
    CHECK(scan(6960, -1) == 23296);
    CHECK(scan(6960, 0) == 24064);
    // 24 GB (about 13,178 slots): the 32,768 ceiling either way
    CHECK(scan(13178, -1) == 32768 && scan(13178, 0) == 32768);

    // the band where a tail-0 count would cross the small-card line (chunk 8,192): 3,409-3,566 slots.  The small-card decision is
    // taken on today's count (the tail-0 scan runs after it, and only when the path was not taken), so a card there keeps the
    // path it takes today.
    for (int64_t slots : {3409, 3480, 3566}) {
        const int64_t today = scan(slots, -1);
        CHECK(today < 8192);              // today: the small-card path is chosen
        CHECK(scan(slots, 0) >= 8192);    // a tail-0 count would have left it
        fo::ScanCase c = on;
        c.small_path = today < 8192;      // decided on today's count
        CHECK(fo::scan_tail(c) == -1);
        CHECK(fo::pick(today, scan(slots, 0), fo::scan_tail(c)) == today);
    }
    // just above the band the small-card path is not chosen today and the tail-0 count applies
    CHECK(scan(3567, -1) >= 8192 || scan(3600, -1) >= 8192);

    // the request path's today's-cut fallback after a tail-0 scan: only at or below small_max (today's chunk, 8,192 here)
    CHECK(fo::today_cut_ok(-1, 10240, 8192));
    CHECK(fo::today_cut_ok(0, 8192, 8192));
    CHECK(!fo::today_cut_ok(0, 10240, 8192));

    // the region: sized before the scan; the scan takes the tail-0 chunk only when the region holds its start-up loan
    CHECK(fo::region_slots(3417, 0, 0) == 3417);       // no tail-0 chunk above today's: today's region
    CHECK(fo::region_slots(3417, 3624, -1) == 3417);   // today's count: today's region
    CHECK(fo::region_holds(3624, -1) && fo::region_holds(3624, 3624) && !fo::region_holds(3624, 3623));
    {
        // the 12 GB card, equal cut on and off: the region holds the larger start-up loan; a short region falls back to today's
        struct Card { int64_t slots, today, tail0, extra; };
        for (const Card cd : {Card{3851, 9216, 10240, 207}, Card{6960, 23296, 24064, 155}}) {
            for (const bool eq : {true, false}) {
                fo::ScanCase c = on;
                c.equal_cut = eq;
                const int64_t tail = fo::scan_tail(c);
                const int64_t today = scan(cd.slots, -1);
                CHECK(today == cd.today);
                const int64_t k_today = loan(today, -1);
                const int64_t c0 = scan(cd.slots, 0);
                CHECK(c0 == cd.tail0);
                int64_t k0 = c0 > today ? loan(c0, -1) : 0;
                if (!fo::loan_fits(k0, cd.slots, 128, 90, false)) k0 = 0;   // the start-up layout keeps the 128-slot floor
                const int64_t region = fo::region_slots(k_today, k0, tail);
                CHECK(region == (eq ? std::max(k0, k_today) : k_today));
                for (const int64_t kept : {region, region - 1, k_today, k_today - 1, int64_t(-1)}) {
                    int64_t chunk = fo::pick(today, c0, tail);
                    if (chunk != today && !fo::region_holds(loan(chunk, -1), kept)) chunk = today;   // the scan's guard
                    const int64_t startup = loan(chunk, -1);
                    CHECK(startup <= region);                     // the serve loan never outgrows the region
                    if (kept >= k_today) CHECK(startup <= kept);  // every lent expert kept in RAM wherever today's were
                    CHECK(loan(chunk, 0) <= startup);             // a request's layout needs no more than the start-up
                    if (kept < 0 || kept >= region) CHECK(chunk == (eq ? cd.tail0 : cd.today));
                    else CHECK(chunk == cd.today);                // RAM short of the region: today's chunk
                }
            }
        }
    }
    if (failed) { std::fprintf(stderr, "fit_out_rule_test: %d check(s) failed\n", failed); return false; }
    std::printf("fit_out_rule_test: all checks passed\n");
    return true;
}

// ---------------------------------------------------------------- loan_rules
bool loan_rules_test() {
    int failed = 0;
    using fnx::prefill::loan_rules::walk_chunk;
    using fnx::prefill::loan_rules::tail_need;
    using fnx::prefill::loan_rules::tail_layout;
    using fnx::prefill::loan_rules::segment_tail;
    using fnx::prefill::loan_rules::next_tail;
    using fnx::prefill::loan_rules::reuse_ok;

// A prompt piece below the stream floor is lent the layout of the walk it takes (loan_rules.hpp): no GPU, no model.

    // the default floor 1,024: a piece that rounds UP to the floor is lent the staged layout instead
    CHECK(walk_chunk(999, 1024, 1024) == 1023);        // 999 rounds to 1,024: below the floor, the staged layout
    CHECK(walk_chunk(1024, 1024, 1024) == 1024);   // at the floor: the streamed walk, the chunk stays
    CHECK(walk_chunk(1023, 1024, 1024) == 1023);   // the floor minus one: the staged layout
    CHECK(walk_chunk(768, 1024, 1024) == 1023);    // the first piece that rounds UP to the floor: 1,023
    CHECK(walk_chunk(767, 768, 1024) == 768);      // a chunk already under the floor: stays, it is the staged size
    CHECK(walk_chunk(1025, 1280, 1024) == 1280);   // at or above the floor: the rounded chunk stays
    CHECK(walk_chunk(2048, 2048, 1024) == 2048);   // a full chunk at or above the floor: unchanged
    CHECK(walk_chunk(5000, 1024, 1024) == 1024);   // a chunk below the configured chunk stays
    // the CPU share's limit
    CHECK(walk_chunk(3071, 3072, 3072) == 3071);   // 3,072 rounds to the share's limit: the staged layout
    CHECK(walk_chunk(3072, 3072, 3072) == 3072);
    CHECK(walk_chunk(2000, 2048, 3072) == 2048);   // a grid below the floor: stays (the staged layout already)
    CHECK(walk_chunk(2048, 2048, 3072) == 2048);   // a 2,048 layout under the floor: unchanged
    // a floor of 0 or 1: everything streams, nothing to correct
    CHECK(walk_chunk(999, 1024, 0) == 1024);
    CHECK(walk_chunk(999, 1024, 1) == 1024);
    // a floor of 64 (a fused-only pack): the pieces at or above it keep the grid
    CHECK(walk_chunk(63, 256, 64) == 63);          // 63 rounds to 256, below the floor: the piece
    CHECK(walk_chunk(64, 256, 64) == 256);         // at the floor: the grid
    // the pieces between the grid and the floor, over a sweep: never above the chunk, at or above the piece, below the floor
    for (int64_t floor : {64, 1024, 1536, 3072}) {
        for (int64_t t = 1; t <= 9000; t += 11) {
            const int64_t chunk = (t + 255) / 256 * 256;
            const int64_t c = walk_chunk(t, chunk, floor);
            CHECK(c <= chunk && c >= t);
            if (t < floor) CHECK(c < floor);       // a piece below the floor is never lent a at-or-above-the-floor layout
            if (t >= floor) CHECK(c == chunk);     // at or above it: the chunk
        }
    }
    static_assert(walk_chunk(999, 1024, 1024) == 1023, "constexpr walk_chunk");

    // ---- the tail of a layout: a segment read in `chunk`-token chunks puts only its last chunk under the floor
    CHECK(tail_need(20932, 10240, 1536) == 452);        // 10,240 x 2 + 452: the last chunk, under the floor
    CHECK(tail_need(20932, 6978, 1536) == 0);           // an equal cut: every chunk at or above the floor
    CHECK(tail_need(5000, 4096, 3072) == 904);          // 4,096 + 904
    CHECK(tail_need(4097, 4096, 3072) == 1);
    CHECK(tail_need(4096, 4096, 3072) == 0);            // a full chunk at or above the floor
    CHECK(tail_need(2000, 4096, 3072) == 2000);         // one chunk, under the floor: the whole piece
    CHECK(tail_need(2000, 4096, 1024) == 0);            // one chunk, at or above the floor: nothing
    CHECK(tail_need(0, 4096, 3072) == 0 && tail_need(4096, 0, 3072) == 0);
    // the layout tail: rounded UP to the grid, at most floor - 1
    CHECK(tail_layout(452, 1536) == 512 && tail_layout(1, 1536) == 256);
    CHECK(tail_layout(904, 1024) == 1023);              // the grid (1,024) lands above floor - 1: clamped to floor - 1
    CHECK(tail_layout(1200, 1024) == 1023);             // clamped to floor - 1
    CHECK(tail_layout(0, 1024) == 0);
    // segment_tail: the two composed
    CHECK(segment_tail(20932, 10240, 1536) == 512);     // the 452-token last chunk, on the grid
    CHECK(segment_tail(5000, 4096, 3072) == 1024);      // the 904 last chunk rounds to 1,024 (at most 3,071)
    CHECK(segment_tail(20932, 6978, 1536) == 0);        // an equal cut has no short tail
    // next_tail: grow-only while the layout's chunk stays
    CHECK(next_tail(10240, -1, 10240, 512, 1536) == 512);     // a start-up layout (tail -1): this segment's need
    CHECK(next_tail(10240, 512, 10240, 512, 1536) == 512);    // same need: unchanged
    CHECK(next_tail(10240, 512, 10240, 256, 1536) == 512);    // a smaller need: keeps the bigger tail (no relayout)
    CHECK(next_tail(10240, 512, 10240, 700, 1536) == 1535);   // a bigger one: straight to floor - 1, once
    CHECK(next_tail(10240, 1535, 10240, 700, 1536) == 1535);  // already at today's size: stays
    CHECK(next_tail(10240, 512, 9984, 512, 1536) == 512);     // another chunk: a new layout starts from this segment's need
    // reuse_ok: a loan serves a later segment without a new layout
    CHECK(reuse_ok(10240, 20932, 10240, 512, 1536));          // the same segment: its own loan covers it
    CHECK(!reuse_ok(10240, 20932, 10240, 448, 1536));         // 452 > 448: not covered
    CHECK(reuse_ok(2000, 2000, 10240, 0, 1536));              // one 2,000-token chunk at or above the floor: no tail, serves
    CHECK(!reuse_ok(2000, 2000, 10240, 512, 3072));           // under a 3,072 floor that piece is short: it needs 2,000 > 512
    CHECK(reuse_ok(2000, 2000, 10240, 2048, 3072));           // with room for the short chunk it serves
    // the properties, over a sweep: need <= floor - 1, layout >= need and <= floor - 1, reuse matches the walk
    for (int64_t floor : {64, 1024, 1536, 3072}) {
        for (int64_t mc : {2048, 4096, 4097, 8192, 10240}) {
            for (int64_t t = 1; t <= 30000; t += 13) {
                const int64_t need = tail_need(t, mc, floor);
                CHECK(need <= (floor > 0 ? floor - 1 : 0));
                const int64_t lay = tail_layout(need, floor);
                CHECK(lay >= need && lay <= (floor > 1 ? floor - 1 : 0));
                CHECK(segment_tail(t, mc, floor) == lay);
                CHECK(reuse_ok(mc, t, mc, lay, floor));       // the segment reuses its own layout
            }
        }
    }
    if (failed) { std::fprintf(stderr, "loan_rules_test: %d check(s) failed\n", failed); return false; }
    std::printf("loan_rules_test: all checks passed\n");
    return true;
}

// ---------------------------------------------------------------- plain_floor
bool plain_floor_rule_test() {
    int failed = 0;
    using fnx::prefill::plain_floor_off;
    using fnx::prefill::plain_takes_discrete_floor;
    using fnx::prefill::floor_with_share;
    using fnx::prefill::kPlainDiscreteFloor;

// the long-prompt floor of the plain pack by card class (plain_floor_rule.hpp): no GPU, no model.

    // the way back: only "0"
    CHECK(plain_floor_off("0"));
    CHECK(!plain_floor_off(nullptr));
    CHECK(!plain_floor_off(""));
    CHECK(!plain_floor_off("00"));
    CHECK(!plain_floor_off("1"));
    // only a build without MMQ on a non-native pack, on a discrete CUDA card, takes the discrete floor
    for (const char* env : {(const char*) nullptr, "", "1", "1x"}) {
        CHECK(plain_takes_discrete_floor(true, true, env));
        CHECK(!plain_takes_discrete_floor(false, true, env));    // a native pack or a build with MMQ: unchanged
        CHECK(!plain_takes_discrete_floor(true, false, env));    // an integrated card, a card not asked, another backend
    }
    for (const bool plain : {false, true})
        for (const bool disc : {false, true}) CHECK(!plain_takes_discrete_floor(plain, disc, "0"));   // the way back
    // the answer: the discrete floor for the plain pack on a discrete card, share armed or not; the old answer everywhere else
    CHECK(kPlainDiscreteFloor == 1536);
    CHECK(floor_with_share(true, 0, 1024) == kPlainDiscreteFloor);      // the share unarmed: 1,536
    CHECK(floor_with_share(true, 3072, 1024) == kPlainDiscreteFloor);   // the share armed: still 1,536, not 3,072
    CHECK(floor_with_share(false, 0, 1024) == 1024);                    // every other class: the old answer
    CHECK(floor_with_share(false, 3072, 1024) == 3072);                 // the share's limit when armed
    CHECK(floor_with_share(true, 0, 64) == kPlainDiscreteFloor);       // the rule's std::max raises even the fused-only floor here
    CHECK(floor_with_share(true, 0, 4096) == 4096);                    // a default floor above the constant is never lowered
    if (failed) { std::fprintf(stderr, "plain_floor_rule_test: %d check(s) failed\n", failed); return false; }
    std::printf("plain_floor_rule_test: all checks passed\n");
    return true;
}

// ---------------------------------------------------------------- share_own
bool share_own_rule_test() {
    int failed = 0;
    using fnx::prefill::share_own_switch;
    using fnx::prefill::share_own_off;
    using fnx::prefill::share_layer_keeps_own_kernels;

// a prompt layer with a CPU share keeps the GPU's own kernels in a build without MMQ (share_own_rule.hpp): no GPU, no model.

    // the switch: only "1" / only "0"
    CHECK(share_own_switch("1"));
    CHECK(!share_own_switch(nullptr));
    CHECK(!share_own_switch(""));
    CHECK(!share_own_switch("0"));
    CHECK(share_own_off("0"));
    CHECK(!share_own_off(nullptr));
    CHECK(!share_own_off("1"));
    // rows_cpu == 0: the rule never blocks
    CHECK(share_layer_keeps_own_kernels(true, nullptr, 0));
    CHECK(share_layer_keeps_own_kernels(false, nullptr, 0));
    // a build without MMQ keeps the staged entry and the int8 kernels for its own experts on a shared layer
    CHECK(share_layer_keeps_own_kernels(true, nullptr, 5));
    CHECK(share_layer_keeps_own_kernels(true, "1", 5));
    // a build with MMQ keeps the old rule: the layer leaves the entry and the int8 kernels
    CHECK(!share_layer_keeps_own_kernels(false, nullptr, 5));
    CHECK(!share_layer_keeps_own_kernels(false, "", 5));
    // the way back "0" and the research A/B "1" in a build with MMQ
    CHECK(!share_layer_keeps_own_kernels(true, "0", 5));
    CHECK(share_layer_keeps_own_kernels(false, "1", 5));
    if (failed) { std::fprintf(stderr, "share_own_rule_test: %d check(s) failed\n", failed); return false; }
    std::printf("share_own_rule_test: all checks passed\n");
    return true;
}

// ---------------------------------------------------------------- staged_fo
bool staged_fo_rule_test() {
    int failed = 0;
    using fnx::prefill::staged_fo_switch;
    using fnx::prefill::staged_fo_off;
    using fnx::prefill::staged_fo_decide;
    using fnx::prefill::staged_fo_class_default;
    using fnx::prefill::kStagedEntryShortRead;
    using fnx::prefill::short_read_default;
    using fnx::prefill::staged_entry_layer;

// the staged group entry for a layer with no MMQ tile (staged_fo_rule.hpp): no GPU, no model.

    // the switch: only "1" / only "0"
    CHECK(staged_fo_switch("1"));
    CHECK(!staged_fo_switch(nullptr));
    CHECK(!staged_fo_switch(""));
    CHECK(!staged_fo_switch("0"));
    CHECK(staged_fo_off("0"));
    CHECK(!staged_fo_off(nullptr));
    // the decision: the environment over the class default
    CHECK(staged_fo_decide("1", false));
    CHECK(!staged_fo_decide("0", true));
    CHECK(staged_fo_decide(nullptr, true));
    CHECK(!staged_fo_decide(nullptr, false));
    // the class default: a build without MMQ with the prerequisites takes it; a build with MMQ only the measured class
    CHECK(staged_fo_class_default(true, false, true));
    CHECK(!staged_fo_class_default(true, false, false));   // prerequisites missing
    CHECK(staged_fo_class_default(false, true, true));     // the measured class, every layer fused-only
    CHECK(!staged_fo_class_default(false, false, true));
    // the short-read default: the entry's 24 only on that class with the entry on and no folded set; else the base
    CHECK(short_read_default(64, true, true, true) == kStagedEntryShortRead);
    CHECK(short_read_default(64, true, true, false) == 64);
    CHECK(short_read_default(64, false, true, true) == 64);
    CHECK(short_read_default(64, true, true, true, true) == 64);   // a folded set: the base
    CHECK(kStagedEntryShortRead == 24);
    // the layer rule: an MMQ tile, or fused-only with the entry on
    CHECK(fnx::prefill::staged_entry_layer(true, false, false));
    CHECK(fnx::prefill::staged_entry_layer(false, true, true));
    CHECK(!fnx::prefill::staged_entry_layer(false, true, false));
    CHECK(!fnx::prefill::staged_entry_layer(false, false, true));
    if (failed) { std::fprintf(stderr, "staged_fo_rule_test: %d check(s) failed\n", failed); return false; }
    std::printf("staged_fo_rule_test: all checks passed\n");
    return true;
}

// ---------------------------------------------------------------- staged_group
bool staged_group_rule_test() {
    int failed = 0;
    using fnx::prefill::staged_group_entry_default;

// whether the staged walk takes the batched group entry (staged_group_rule.hpp): no GPU, no model.

    // a CUDA build: on by default; a HIP build: off
    CHECK(staged_group_entry_default(false, nullptr) == true);
    CHECK(staged_group_entry_default(true, nullptr) == false);
    CHECK(staged_group_entry_default(false, "") == true);      // an empty variable is unset
    // the switch: "1" on, anything else (set) off, in both builds
    CHECK(staged_group_entry_default(true, "1") == true);
    CHECK(staged_group_entry_default(false, "0") == false);
    CHECK(staged_group_entry_default(true, "0") == false);
    CHECK(staged_group_entry_default(false, "0") == false);
    CHECK(staged_group_entry_default(true, "yes") == false);
    if (failed) { std::fprintf(stderr, "staged_group_rule_test: %d check(s) failed\n", failed); return false; }
    std::printf("staged_group_rule_test: all checks passed\n");
    return true;
}

}  // namespace prules2
