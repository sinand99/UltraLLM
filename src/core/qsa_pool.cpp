#include "qsa_pool.h"
#include <cstring>
#include <vector>
#include <cstdio>

namespace fnx {
namespace qsa {

void fill_mask(const Grouping& g, int64_t rank,
               const uint32_t* pick, uint32_t n_pick, uint8_t* mask) {
    const size_t n = (size_t)(rank + 1);
    std::memset(mask, 0, n);
    if (g.kpool == 0) { std::memset(mask, 1, n); return; }

    const uint32_t nv = g.n_visible(rank);
    if (nv <= g.top_pool()) {
        // Every visible pool survives top-k. Their cells are the contiguous
        // prefix [0, nv*kpool), and nv*kpool == (rank+1) - n_tail.
        std::memset(mask, 1, (size_t)nv * g.kpool);
    } else {
        for (uint32_t i = 0; i < n_pick; ++i) {
            const size_t base = (size_t)pick[i] * g.kpool;
            for (uint32_t k = 0; k < g.kpool; ++k) mask[base + k] = 1;
        }
    }
    // The query's own open block, backwards from the query itself.
    const uint32_t nt = g.n_tail(rank);
    for (uint32_t j = 0; j < nt; ++j) mask[(size_t)(rank - j)] = 1;
}

bool selftest(uint32_t kpool, uint32_t top_cells, int64_t n_cells,
              std::string& why) {
    char buf[256];
    if (kpool < 2 || top_cells == 0 || top_cells % kpool != 0) {
        why = "geometry: kpool must be >1 and divide top_cells";
        return false;
    }
    Grouping g{ kpool, top_cells };
    const uint32_t np = g.top_pool();
    std::vector<uint8_t>  mask((size_t)n_cells, 0);
    std::vector<uint32_t> pick(np);
    // Deterministic stand-in for ggml_top_k: the first np visible pools.
    // This tests STRUCTURE only; the real choice is by score, and any
    // np distinct visible pools give the same counts.
    for (uint32_t i = 0; i < np; ++i) pick[i] = i;

    int64_t last_exact = -1;
    for (int64_t r = 0; r < n_cells; ++r) {
        const uint32_t nv = g.n_visible(r);
        const uint32_t nt = g.n_tail(r);
        const bool dense  = nv <= np;
        fill_mask(g, r, pick.data(), dense ? 0 : np, mask.data());

        int64_t kept = 0;
        for (int64_t c = 0; c <= r; ++c) kept += mask[(size_t)c];
        const int64_t want = dense ? (r + 1)
                                   : (int64_t)np * kpool + nt;
        if (kept != want) {
            snprintf(buf, sizeof buf,
                     "rank %lld: kept %lld want %lld (nv=%u nt=%u dense=%d)",
                     (long long)r, (long long)kept, (long long)want, nv, nt, (int)dense);
            why = buf; return false;
        }
        for (int64_t c = r + 1; c < n_cells; ++c) {
            if (mask[(size_t)c]) {
                snprintf(buf, sizeof buf, "rank %lld keeps future cell %lld",
                         (long long)r, (long long)c);
                why = buf; return false;
            }
        }
        if (dense) last_exact = r;
    }
    snprintf(buf, sizeof buf,
             "kpool=%u top=%u cells: OK over %lld ranks, dense-exact through rank %lld",
             kpool, top_cells, (long long)n_cells, (long long)last_exact);
    why = buf;
    return true;
}

} // namespace qsa
} // namespace fnx