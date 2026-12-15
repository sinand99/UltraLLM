#include "qsa_pool.h"
#include <cstring>
#include <vector>
#include <cstdio>
#include <algorithm>
#include <cmath>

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

void fill_cells(const Grouping& g, int64_t rank,
    const uint32_t* pick, uint32_t n_pick,
    std::vector<uint32_t>& out) {
    out.clear();
    const uint32_t nt = g.n_tail(rank);
    if (g.kpool == 0) {                       // no indexer: [0, rank]
        out.resize((size_t)rank + 1);
        for (int64_t c = 0; c <= rank; ++c) out[(size_t)c] = (uint32_t)c;
        return;
    }
    const uint32_t nv = g.n_visible(rank);
    if (nv <= g.top_pool()) {
        // fill_mask sets [0, nv*kpool) then the tail [rank-nt+1, rank].
        // nv*kpool == rank+1-nt, so the union is [0, rank] -- already ascending.
        const size_t n = (size_t)nv * g.kpool;
        out.resize(n + nt);
        for (size_t i = 0; i < n; ++i) out[i] = (uint32_t)i;
        for (uint32_t j = 0; j < nt; ++j) out[n + j] = (uint32_t)(rank - nt + 1 + j);
        return;
    }
    out.reserve((size_t)n_pick * g.kpool + nt);
    for (uint32_t i = 0; i < n_pick; ++i) {
        const uint32_t base = pick[i] * g.kpool;
        for (uint32_t k = 0; k < g.kpool; ++k) out.push_back(base + k);
    }
    // The query's own open block. Disjoint from every picked pool: those
    // cover [0, nv*kpool) and the tail starts exactly at nv*kpool.
    for (uint32_t j = 0; j < nt; ++j) out.push_back((uint32_t)(rank - nt + 1 + j));
    std::sort(out.begin(), out.end());        // pick is unordered (score order)
}

bool cells_selftest(uint32_t kpool, uint32_t top_cells, int64_t n_cells,
    std::string& why) {
    Grouping g{ kpool, top_cells };
    const uint32_t np = g.top_pool();
    if (np == 0 || n_cells <= 0) { why = "cells: geometry"; return false; }
    std::vector<uint8_t>  mask((size_t)n_cells, 0);
    std::vector<uint32_t> pick(np), cells, want;
    // REVERSED pool order: fill_mask is order-independent, fill_cells must sort.
    for (uint32_t i = 0; i < np; ++i) pick[i] = np - 1 - i;
    for (int64_t r = 0; r < n_cells; ++r) {
        const bool dense = g.dense_exact(r);
        fill_mask(g, r, pick.data(), dense ? 0 : np, mask.data());
        fill_cells(g, r, pick.data(), dense ? 0 : np, cells);
        want.clear();
        for (int64_t c = 0; c <= r; ++c)
            if (mask[(size_t)c]) want.push_back((uint32_t)c);
        if (cells != want) {
            char buf[192];
            std::snprintf(buf, sizeof buf,
                "cells: rank %lld mismatch (%zu vs %zu cells)",
                (long long)r, cells.size(), want.size());
            why = buf;
            return false;
        }
    }
    return true;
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

void score_pick(const float* q, const float* pooled,
    int64_t n_vis, uint32_t n_head, uint32_t dim,
    uint32_t np, uint32_t* pick, ScoreScratch& sc) {
    if (n_vis <= 0 || np == 0) return;
    sc.s.resize((size_t)n_vis);
    sc.idx.resize((size_t)n_vis);
    const float scale = 1.0f / std::sqrt((float)dim);
    for (int64_t p = 0; p < n_vis; ++p) {
        const float* k = pooled + (size_t)p * dim;
        float acc = 0.0f;
        for (uint32_t h = 0; h < n_head; ++h) {
            const float* qh = q + (size_t)h * dim;
            float d = 0.0f;
            for (uint32_t i = 0; i < dim; ++i) d += qh[i] * k[i];
            const float r = d > 0.0f ? d : 0.0f;   // ReLU on the full head dot
            acc += r * scale;                      // then scale, then sum
        }
        sc.s[(size_t)p] = acc;
        sc.idx[(size_t)p] = (uint32_t)p;
    }
    const size_t n = (size_t)std::min<int64_t>(n_vis, (int64_t)np);
    // Total order (score desc, index asc) -> no comparator ties, so the
    // result is deterministic regardless of partial_sort's instability.
    std::partial_sort(sc.idx.begin(), sc.idx.begin() + n,
        sc.idx.begin() + (size_t)n_vis,
        [&](uint32_t a, uint32_t b) {
            const float sa = sc.s[(size_t)a], sb = sc.s[(size_t)b];
            if (sa != sb) return sa > sb;
            return a < b;
        });
    for (size_t i = 0; i < n; ++i) pick[i] = sc.idx[i];
}

bool score_selftest(std::string& why) {
    // dim=2, 2 heads. q_h0=(1,0), q_h1=(0,1). scale = 1/sqrt(2).
    const float q[4] = { 1, 0, 0, 1 };
    const float kp[8] = { 1, 1,    // p0: h0=1, h1=1   -> 2/sqrt2
                          -1,-1,   // p1: both negative -> 0   (ReLU)
                          1,-1,    // p2: h0=1, h1=0   -> 1/sqrt2
                         -1, 1 };  // p3: h0=0, h1=1   -> 1/sqrt2 (tie with p2)
    ScoreScratch sc;
    uint32_t pick[4] = { 9, 9, 9, 9 };
    score_pick(q, kp, 4, 2, 2, 2, pick, sc);
    const float r2 = 1.0f / std::sqrt(2.0f);
    if (std::fabs(sc.s[0] - 2.0f * r2) > 1e-6f ||
        std::fabs(sc.s[1] - 0.0f) > 1e-6f ||
        std::fabs(sc.s[2] - r2) > 1e-6f ||
        std::fabs(sc.s[3] - r2) > 1e-6f) {
        why = "score values wrong (ReLU placement or scale)";
        return false;
    }
    if (pick[0] != 0 || pick[1] != 2) {
        why = "top-2 wrong: expected {0,2}, p2 must win the tie over p3 by index";
        return false;
    }
    // All-negative keys -> every score 0 -> selection falls back to index order.
    const float kn[8] = { -1,-1, -2,-2, -3,-3, -4,-4 };
    score_pick(q, kn, 4, 2, 2, 2, pick, sc);
    if (pick[0] != 0 || pick[1] != 1) {
        why = "all-zero scores must select the lowest indices";
        return false;
    }
    why = "score_pick: ReLU, 1/sqrt(dim) scale, lowest-index tie-break all OK";
    return true;
}

} // namespace qsa
} // namespace fnx