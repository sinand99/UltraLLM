#pragma once
// ============================================================================
// fnx_dump.h — P1a / P1b
//
// Per-layer residual capture with a fixed binary format, plus a comparator.
// Two uses:
//   1. regression: diff two builds of our own engine bit-for-bit (P2a/P2b must
//      produce IDENTICAL records, not "close" ones).
//   2. bisect: diff against an external per-layer golden if we obtain one.
//
// Payload is stored as float64. Widening float32 -> float64 is exact, so a
// cross-build comparison of fp32 values is exact, with no tolerance argument.
//
// Header-only. No ModelSpec, no CUDA, no Win32.
//
// Format (little-endian, native):
//   char magic[8] = "FNXDUMP1"
//   uint32 version = 1
//   then records until EOF:
//     int32 layer, uint32 tag, int32 pos, uint64 n, double v[n]
// ============================================================================

#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>

namespace fnx {
namespace dump {

enum Tag : uint32_t {
    RES_IN = 0, RES_OUT, CUR, BLK, INJ, XN, LO, UP,
    QKV, CONV, QN, KN, O, Z, QSA_Q, QSA_K, QSA_V, AO,
    MOE_ACC, HEAD, LOGITS
};

inline const char* tag_name(uint32_t t) {
    switch (t) {
    case RES_IN:  return "res_in";   case RES_OUT: return "res_out";
    case CUR:     return "cur";      case BLK:     return "blk";
    case INJ:     return "inj";      case XN:      return "xn";
    case LO:      return "lo";       case UP:      return "up";
    case QKV:     return "qkv";      case CONV:    return "conv";
    case QN:      return "qn";       case KN:      return "kn";
    case O:       return "o";        case Z:       return "z";
    case QSA_Q:   return "qsa_q";    case QSA_K:   return "qsa_k";
    case QSA_V:   return "qsa_v";    case AO:      return "ao";
    case MOE_ACC: return "moe_acc";  case HEAD:    return "head";
    case LOGITS:  return "logits";
    default:      return "?";
    }
}

struct Record {
    int32_t  layer = -1;
    uint32_t tag   = 0;
    int32_t  pos   = 0;
    std::vector<double> v;
};

// layer < 2^24, tag < 2^8, pos < 2^24  => no field overlap.
inline uint64_t key(int32_t layer, uint32_t tag, int32_t pos) {
    return ((uint64_t)(uint32_t)layer << 32)
         | ((uint64_t)(tag & 0xFFu) << 24)
         |  (uint64_t)((uint32_t)pos & 0xFFFFFFu);
}

// Which records to capture. Keeps a 53-token probe file small.
struct Filter {
    bool enabled = false;
    std::vector<int> layers;   // empty = every layer
    int  max_pos  = 1;         // capture positions [0, max_pos)
    bool last_pos = true;      // also capture position T-1

    bool want(int layer, int pos, int T) const {
        if (!enabled) return false;
        if (pos >= 0 && pos < max_pos) { /* ok */ }
        else if (!(last_pos && pos == T - 1)) return false;
        if (layers.empty()) return true;
        for (size_t i = 0; i < layers.size(); ++i)
            if (layers[i] == layer) return true;
        return false;
    }
};

class Writer {
public:
    Writer() {}
    ~Writer() { close(); }
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    bool open(const std::string& path) {
        close();
#if defined(_MSC_VER)
        if (fopen_s(&m_f, path.c_str(), "wb") != 0) m_f = nullptr;
#else
        m_f = std::fopen(path.c_str(), "wb");
#endif
        if (!m_f) return false;
        const char magic[8] = { 'F','N','X','D','U','M','P','1' };
        std::fwrite(magic, 1, 8, m_f);
        const uint32_t ver = 1;
        std::fwrite(&ver, sizeof ver, 1, m_f);
        m_path = path;
        return true;
    }

    void add(int32_t layer, uint32_t tag, int32_t pos,
             const float* v, size_t n) {
        if (!m_f || !v || n == 0) return;
        const uint64_t N = (uint64_t)n;
        std::fwrite(&layer, sizeof layer, 1, m_f);
        std::fwrite(&tag,   sizeof tag,   1, m_f);
        std::fwrite(&pos,   sizeof pos,   1, m_f);
        std::fwrite(&N,     sizeof N,     1, m_f);
        if (m_buf.size() < n) m_buf.resize(n);
        for (size_t i = 0; i < n; ++i) m_buf[i] = (double)v[i];
        std::fwrite(m_buf.data(), sizeof(double), n, m_f);
        ++m_records;
    }

    void close() {
        if (m_f) { std::fclose(m_f); m_f = nullptr; }
    }

    uint64_t records() const { return m_records; }
    const std::string& path() const { return m_path; }

private:
    std::FILE* m_f = nullptr;
    uint64_t   m_records = 0;
    std::string m_path;
    std::vector<double> m_buf;
};

class Reader {
public:
    std::vector<Record> recs;
    std::unordered_map<uint64_t, size_t> index;

    bool load(const std::string& path) {
        recs.clear(); index.clear();
        std::FILE* f = nullptr;
#if defined(_MSC_VER)
        if (fopen_s(&f, path.c_str(), "rb") != 0) f = nullptr;
#else
        f = std::fopen(path.c_str(), "rb");
#endif
        if (!f) return false;

        char magic[8];
        uint32_t ver = 0;
        if (std::fread(magic, 1, 8, f) != 8 ||
            std::memcmp(magic, "FNXDUMP1", 8) != 0 ||
            std::fread(&ver, sizeof ver, 1, f) != 1 || ver != 1) {
            std::fclose(f); return false;
        }

        for (;;) {
            int32_t L = 0, P = 0; uint32_t T = 0; uint64_t N = 0;
            if (std::fread(&L, sizeof L, 1, f) != 1) break;
            if (std::fread(&T, sizeof T, 1, f) != 1) break;
            if (std::fread(&P, sizeof P, 1, f) != 1) break;
            if (std::fread(&N, sizeof N, 1, f) != 1) break;
            if (N == 0 || N > (64ull << 20)) { std::fclose(f); return false; }
            Record r;
            r.layer = L; r.tag = T; r.pos = P;
            r.v.resize((size_t)N);
            if (std::fread(r.v.data(), sizeof(double), (size_t)N, f) != (size_t)N) {
                std::fclose(f); return false;
            }
            index[key(L, T, P)] = recs.size();
            recs.push_back(std::move(r));
        }
        std::fclose(f);
        return true;
    }
};

struct Cmp {
    double max_abs = 0.0, rel_rms = 0.0, cosv = 1.0;
    size_t worst = 0;
    double worst_a = 0.0, worst_b = 0.0;
    bool   size_mismatch = false;
};

inline Cmp compare_vec(const std::vector<double>& a,
                       const std::vector<double>& b) {
    Cmp c;
    if (a.size() != b.size()) { c.size_mismatch = true; return c; }
    double se = 0.0, sr = 0.0, num = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i], d = std::fabs(x - y);
        if (d > c.max_abs) { c.max_abs = d; c.worst = i; c.worst_a = x; c.worst_b = y; }
        se += d * d; sr += y * y;
        num += x * y; na += x * x; nb += y * y;
    }
    const double n = (double)a.size();
    const double denom = std::sqrt(sr / n);
    c.rel_rms = std::sqrt(se / n) / ((denom > 1e-30) ? denom : 1e-30);
    const double nn = std::sqrt(na) * std::sqrt(nb);
    c.cosv = (nn > 1e-300) ? (num / nn) : 1.0;
    return c;
}

// Exact-identity check by default (tol = 0). Returns true when every record in
// `a` is present in `b`, same length, and within tol.
inline bool compare(const Reader& a, const Reader& b, double tol,
                    std::string& report) {
    size_t missing = 0, bad = 0;
    double worst_rel = 0.0;
    char line[512];
    report.clear();

    for (size_t i = 0; i < a.recs.size(); ++i) {
        const Record& r = a.recs[i];
        auto it = b.index.find(key(r.layer, r.tag, r.pos));
        if (it == b.index.end()) { ++missing; continue; }
        const Record& s = b.recs[it->second];
        const Cmp c = compare_vec(r.v, s.v);
        if (c.size_mismatch) { ++bad; continue; }
        if (c.rel_rms > worst_rel) worst_rel = c.rel_rms;
        if (c.max_abs > tol) {
            ++bad;
            if (bad <= 12) {
                std::snprintf(line, sizeof line,
                    "DIFF L%-3d %-8s p%-6d n=%-7zu max_abs=%.6e rel_rms=%.6e "
                    "cos=%.9f worst[%zu] a=%.9g b=%.9g\n",
                    (int)r.layer, tag_name(r.tag), (int)r.pos, r.v.size(),
                    c.max_abs, c.rel_rms, c.cosv, c.worst, c.worst_a, c.worst_b);
                report += line;
            }
        }
    }
    std::snprintf(line, sizeof line,
        "records a=%zu b=%zu missing=%zu differing=%zu worst_rel_rms=%.6e tol=%.1e -> %s\n",
        a.recs.size(), b.recs.size(), missing, bad, worst_rel, tol,
        (missing == 0 && bad == 0) ? "IDENTICAL" : "DIFFER");
    report += line;
    return missing == 0 && bad == 0;
}

} // namespace dump
} // namespace fnx