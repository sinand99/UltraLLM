// ============================================================================
// fnx_dumpcmp — offline comparator for fnx_dump.h capture files.
//
// Purpose: P2a/P2b are bit-exact by construction, so their gate is "the raw
// logits must be IDENTICAL", not "close". fnx_fwd --compare-logits does that
// but needs a full model load. This tool diffs two saved captures with no
// model, no arena, no CUDA — milliseconds instead of ~40 s.
//
//   fnx_fwd ... --dump-logits before.fnxd     (once, before the change)
//   <apply change, rebuild>
//   fnx_fwd ... --dump-logits after.fnxd      (once, after)
//   fnx_dumpcmp before.fnxd after.fnxd        (instant, repeatable)
//
// Deliberately depends only on dump::Reader and dump::Record's four fields.
// Comparison, tag naming and keying are local so this file cannot break if
// fnx_dump.h's helper spellings differ.
//
// exit: 0 identical | 8 differ | 2/3 load failure | 1 usage
// ============================================================================

#include "fnx_dump.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>

using namespace fnx;

static const char* tagstr(uint32_t t) {
    switch (t) {
    case 0:  return "res_in";   case 1:  return "res_out";
    case 2:  return "cur";      case 3:  return "blk";
    case 4:  return "inj";      case 5:  return "xn";
    case 6:  return "lo";       case 7:  return "up";
    case 8:  return "qkv";      case 9:  return "conv";
    case 10: return "qn";       case 11: return "kn";
    case 12: return "o";        case 13: return "z";
    case 14: return "qsa_q";    case 15: return "qsa_k";
    case 16: return "qsa_v";    case 17: return "ao";
    case 18: return "moe_acc";  case 19: return "head";
    case 20: return "logits";
    default: return "?";
    }
}

// Same field packing as fnx_dump.h: layer<2^24, tag<2^8, pos<2^24.
static uint64_t kof(int32_t L, uint32_t T, int32_t P) {
    return ((uint64_t)(uint32_t)L << 32)
         | ((uint64_t)(T & 0xFFu) << 24)
         |  (uint64_t)((uint32_t)P & 0xFFFFFFu);
}

struct Stat {
    bool   size_mismatch = false;
    double max_abs = 0.0, rel_rms = 0.0, cosv = 1.0;
    size_t worst = 0;
    double wa = 0.0, wb = 0.0;
};

static Stat stat_of(const std::vector<double>& a, const std::vector<double>& b) {
    Stat s;
    if (a.size() != b.size()) { s.size_mismatch = true; return s; }
    double se = 0.0, sr = 0.0, num = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i], d = std::fabs(x - y);
        if (d > s.max_abs) { s.max_abs = d; s.worst = i; s.wa = x; s.wb = y; }
        se += d * d; sr += y * y;
        num += x * y; na += x * x; nb += y * y;
    }
    const double n = (double)a.size();
    const double den = std::sqrt(sr / n);
    s.rel_rms = std::sqrt(se / n) / ((den > 1e-30) ? den : 1e-30);
    const double nn = std::sqrt(na) * std::sqrt(nb);
    s.cosv = (nn > 1e-300) ? (num / nn) : 1.0;
    return s;
}

struct Row {
    int32_t  L, P;
    uint32_t T;
    size_t   n;
    Stat     s;
};

static void usage() {
    printf("usage: fnx_dumpcmp A.fnxd B.fnxd [--tol F] [--top N]\n"
           "       fnx_dumpcmp --list A.fnxd\n"
           "  --tol F   max_abs tolerance (default 0 = bit-exact)\n"
           "  --top N   show N worst records (default 20)\n");
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }

    bool list = false;
    double tol = 0.0;
    int top = 20;
    std::vector<std::string> paths;

    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "--list")) list = true;
        else if (!strcmp(argv[i], "--tol"))  tol = atof(argv[++i]);
        else if (!strcmp(argv[i], "--top"))  top = atoi(argv[++i]);
        else paths.push_back(argv[i]);
    }
    if (top < 1) top = 1;

    dump::Reader A;
    if (paths.empty() || !A.load(paths[0])) {
        printf("cannot read %s\n", paths.empty() ? "(none)" : paths[0].c_str());
        return 2;
    }

    if (list) {
        printf("%zu records in %s\n", A.recs.size(), paths[0].c_str());
        printf("%-5s %-9s %-8s %-10s %s\n", "layer", "tag", "pos", "n", "first value");
        size_t elems = 0;
        for (const auto& r : A.recs) {
            elems += r.v.size();
            printf("%-5d %-9s %-8d %-10zu %.9g\n",
                   (int)r.layer, tagstr(r.tag), (int)r.pos, r.v.size(),
                   r.v.empty() ? 0.0 : r.v[0]);
        }
        printf("total elements=%zu (%.2f MB as float64)\n",
               elems, (double)elems * 8.0 / 1e6);
        return 0;
    }

    if (paths.size() < 2) { usage(); return 1; }
    dump::Reader B;
    if (!B.load(paths[1])) { printf("cannot read %s\n", paths[1].c_str()); return 3; }

    std::unordered_map<uint64_t, size_t> ib;
    for (size_t i = 0; i < B.recs.size(); ++i) {
        const auto& r = B.recs[i];
        ib[kof(r.layer, r.tag, r.pos)] = i;
    }
    std::unordered_map<uint64_t, size_t> ia;
    for (size_t i = 0; i < A.recs.size(); ++i) {
        const auto& r = A.recs[i];
        ia[kof(r.layer, r.tag, r.pos)] = i;
    }

    std::vector<Row> rows;
    size_t missing = 0, bad = 0, elems = 0;
    double worst_rel = 0.0, worst_abs = 0.0;

    for (const auto& r : A.recs) {
        auto it = ib.find(kof(r.layer, r.tag, r.pos));
        if (it == ib.end()) {
            ++missing;
            printf("MISSING in B: L%d %s p%d (n=%zu)\n",
                   (int)r.layer, tagstr(r.tag), (int)r.pos, r.v.size());
            continue;
        }
        const auto& s = B.recs[it->second];
        Row row; row.L = r.layer; row.T = r.tag; row.P = r.pos; row.n = r.v.size();
        row.s = stat_of(r.v, s.v);
        elems += r.v.size();
        if (row.s.size_mismatch) {
            ++bad;
            printf("SIZE MISMATCH: L%d %s p%d  A=%zu B=%zu\n",
                   (int)r.layer, tagstr(r.tag), (int)r.pos, r.v.size(), s.v.size());
            continue;
        }
        if (row.s.rel_rms > worst_rel) worst_rel = row.s.rel_rms;
        if (row.s.max_abs > worst_abs) worst_abs = row.s.max_abs;
        if (row.s.max_abs > tol) ++bad;
        rows.push_back(row);
    }

    size_t extra = 0;
    for (const auto& r : B.recs)
        if (ia.find(kof(r.layer, r.tag, r.pos)) == ia.end()) ++extra;

    std::sort(rows.begin(), rows.end(), [](const Row& x, const Row& y) {
        return x.s.max_abs > y.s.max_abs;
    });

    printf("\n%-5s %-9s %-8s %-9s %-12s %-12s %-11s %s\n",
           "layer", "tag", "pos", "n", "max_abs", "rel_rms", "cos", "worst");
    const int show = (int)rows.size() < top ? (int)rows.size() : top;
    for (int i = 0; i < show; ++i) {
        const Row& r = rows[i];
        char w[96];
        snprintf(w, sizeof w, "[%zu] %.9g -> %.9g", r.s.worst, r.s.wa, r.s.wb);
        printf("%-5d %-9s %-8d %-9zu %-12.5e %-12.5e %-11.9f %s\n",
               (int)r.L, tagstr(r.T), (int)r.P, r.n,
               r.s.max_abs, r.s.rel_rms, r.s.cosv, w);
    }

    // For a single full-vocab logits record, the largest individual diffs are
    // the most actionable output, so print them explicitly.
    if (A.recs.size() == 1 && B.recs.size() == 1 &&
        A.recs[0].tag == 20 && !rows.empty() && !rows[0].s.size_mismatch) {
        const auto& a = A.recs[0].v;
        const auto& b = B.recs[0].v;
        std::vector<size_t> idx(a.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
        const size_t k = idx.size() < 8 ? idx.size() : 8;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](size_t x, size_t y) {
                              return std::fabs(a[x] - b[x]) > std::fabs(a[y] - b[y]);
                          });
        printf("\nlargest element diffs (token id):\n");
        for (size_t i = 0; i < k; ++i) {
            const size_t j = idx[i];
            printf("  id=%-7zu A=%-13.9g B=%-13.9g delta=%+.6e\n",
                   j, a[j], b[j], a[j] - b[j]);
        }
    }

    const bool same = (missing == 0 && extra == 0 && bad == 0);
    printf("\nrecords A=%zu B=%zu  missing=%zu extra=%zu differing=%zu\n",
           A.recs.size(), B.recs.size(), missing, extra, bad);
    printf("elements compared=%zu  worst_abs=%.6e  worst_rel_rms=%.6e  tol=%.1e\n",
           elems, worst_abs, worst_rel, tol);
    printf("VERDICT: %s\n", same ? "IDENTICAL" : "DIFFER");
    return same ? 0 : 8;
}