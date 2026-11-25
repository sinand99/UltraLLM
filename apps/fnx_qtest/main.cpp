#include "model_spec.h"
#include "quant_ref.h"
#include "log.h"
#include "../cuda/gemv_quant.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstdarg>
#include <cmath>
#include <string>
#include <vector>
#include <random>
#include <algorithm>

using namespace fnx;

static void out(const char* fmt, ...) {
    char buf[1024];
    va_list ap; va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    printf("%s\n", buf);
    LOGI("%s", buf);
}

struct Cmp {
    double max_abs = 0, rel_rms = 0, cosv = 1, max_rel = 0;
    int worst_i = -1; double worst_ref = 0, worst_got = 0;
};

static Cmp compare(const std::vector<float>& got, const std::vector<float>& ref) {
    Cmp c; double se = 0, sr = 0, num = 0, na = 0, nb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = got[i], b = ref[i], d = std::fabs(a - b);
        if (d > c.max_abs) c.max_abs = d;
        const double rel = d / std::max(1e-30, std::fabs(b));
        if (rel > c.max_rel) { c.max_rel = rel; c.worst_i = (int)i; c.worst_ref = b; c.worst_got = a; }
        se += d * d; sr += b * b; num += a * b; na += a * a; nb += b * b;
    }
    const double n = (double)ref.size();
    c.rel_rms = std::sqrt(se / n) / std::max(1e-30, std::sqrt(sr / n));
    c.cosv = num / (std::sqrt(na) * std::sqrt(nb) + 1e-300);
    return c;
}

static void cpu_gemv(const float* W, const float* x, float* y, int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; ++r) {
        const float* w = W + (size_t)r * cols;
        double s = 0.0;
        for (int64_t c = 0; c < cols; ++c) s += (double)w[c] * (double)x[c];
        y[r] = (float)s;
    }
}

int main(int argc, char** argv) {
    Log::inst().open("qtest");
    if (argc < 3) {
        printf("usage: fnx_qtest <shard1> <shard2> [tensor_name | layer]\n"
            "  default: blk.0.attn_gate.weight\n"
            "  numeric N -> blk.N.ffn_down_exps.weight (IQ4_NL)\n");
        return 1;
    }
    std::string sel = (argc > 3) ? argv[3] : "blk.0.attn_gate.weight";
    const bool numeric = !sel.empty() && sel.find_first_not_of("0123456789") == std::string::npos;
    const std::string tname = numeric ? ("blk." + sel + ".ffn_down_exps.weight") : sel;

    ModelSpec m; std::string err;
    std::vector<std::string> paths = { argv[1], argv[2] };
    if (!m.load(paths, err)) { out("spec: %s", err.c_str()); return 2; }

    const ModelSpec::Tensor* t = m.find(tname.c_str());
    if (!t) { out("missing %s", tname.c_str()); return 3; }

    const int64_t rows = t->ne[1], cols = t->ne[0];
    const int64_t nsl = (t->n_dims >= 3) ? t->ne[2] : 1;

    // 0=Q6_K 1=BF16 2=Q4_K 3=IQ4_XS 4=IQ4_NL
    int kind = -1;
    switch (t->type) {
    case 14: kind = 0; break;
    case 30: kind = 1; break;
    case 12: kind = 2; break;
    case 23: kind = 3; break;
    case 20: kind = 4; break;
    default: break;
    }
    if (kind < 0) {
        out("%s type %u (%s) has no native kernel yet -- CPU path",
            tname.c_str(), t->type, spec_type_name(t->type));
        Log::inst().close(); return 3;
    }
    const int64_t expect =
        (kind == 0) ? cuda::q6k_row_bytes(cols) :
        (kind == 1) ? cuda::bf16_row_bytes(cols) :
        (kind == 2) ? cuda::q4k_row_bytes(cols) :
        (kind == 3) ? cuda::iq4xs_row_bytes(cols) : (cols / 32) * 18;
    if (expect < 0 || (int64_t)t->row_bytes != expect) {
        out("STRIDE MISMATCH %s: row_bytes=%llu expected=%lld",
            tname.c_str(), (unsigned long long)t->row_bytes, (long long)expect);
        Log::inst().close(); return 4;
    }
    out("%s  type=%s rows=%lld cols=%lld slices=%lld row_bytes=%llu (stride OK)",
        tname.c_str(), spec_type_name(t->type),
        (long long)rows, (long long)cols, (long long)nsl,
        (unsigned long long)t->row_bytes);

    const bool avail = (kind == 4) ? cuda::iq4_nl_available() : cuda::native_available();
    if (!avail) { out("CUDA unavailable"); return 5; }

    auto upload = [&](int64_t s) {
        const void* p = m.row(*t, 0, s);
        if (!p) return false;
        switch (kind) {
        case 0: return cuda::q6k_upload(0, p, rows, cols);
        case 1: return cuda::bf16_upload(0, p, rows, cols);
        case 2: return cuda::q4k_upload(0, p, rows, cols);
        case 3: return cuda::iq4xs_upload(0, p, rows, cols);
        default: return cuda::iq4_nl_upload(0, p, rows, cols);
        }
        };
    auto gemv = [&](const float* x, float* y) {
        switch (kind) {
        case 0: return cuda::q6k_gemv(0, x, y, rows, cols);
        case 1: return cuda::bf16_gemv(0, x, y, rows, cols);
        case 2: return cuda::q4k_gemv(0, x, y, rows, cols);
        case 3: return cuda::iq4xs_gemv(0, x, y, rows, cols);
        default: return cuda::iq4_nl_gemv(0, x, y, rows, cols);
        }
        };

    std::vector<float> W((size_t)rows * (size_t)cols);
    std::vector<float> x((size_t)cols), yg((size_t)rows), yc((size_t)rows);
    int fails = 0, cases = 0;

    std::vector<int64_t> slices;
    if (nsl == 1) slices.push_back(0);
    else for (int64_t e : {0, 7, 63, 123, 255, 383, 448, (int)nsl - 1})
        if (e >= 0 && e < nsl) slices.push_back(e);

    auto load_slice = [&](int64_t s) {
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t* p = m.row(*t, r, s);
            if (!p || !dequantize_row(t->type, p, W.data() + (size_t)r * cols, cols)) {
                out("cpu dequant failed s=%lld r=%lld", (long long)s, (long long)r); return false;
            }
        }
        if (!upload(s)) { out("upload failed s=%lld", (long long)s); return false; }
        return true;
        };

    // TEST 1: unit spikes -> single product, must be bit-exact.
    // Covers nibble halves (15/16), Q4_K group + scale-index edges (31/32, 63/64,
    // 127/128, 191/192), IQ4_XS sub-blocks (47/48, 159/160, 223/224), super-block (255/256).
    const std::vector<int64_t> spikes = {
        0, 1, 2, 15, 16, 17, 30, 31, 32, 33, 47, 48, 63, 64, 95, 96,
        127, 128, 129, 159, 160, 191, 192, 223, 224, 255, 256,
        cols / 2, cols - 2, cols - 1 };
    out("");
    out("=== TEST 1: unit-spike probes (layout / scales, must be exact) ===");
    for (int64_t s : { slices.front(), slices.back() }) {
        if (!load_slice(s)) { ++fails; continue; }
        double worst = 0; int bad = 0, nprobe = 0;
        for (int64_t j : spikes) {
            if (j < 0 || j >= cols) continue;
            std::fill(x.begin(), x.end(), 0.0f);
            x[(size_t)j] = 1.0f;
            cpu_gemv(W.data(), x.data(), yc.data(), rows, cols);
            if (!gemv(x.data(), yg.data())) {
                out("  gemv failed s=%lld j=%lld", (long long)s, (long long)j); ++bad; continue;
            }
            Cmp c = compare(yg, yc);
            worst = std::max(worst, c.max_abs);
            ++nprobe; ++cases;
            if (c.max_abs > 1e-7) {
                ++bad;
                out("  MISMATCH s=%lld j=%lld row=%d ref=%.9g got=%.9g",
                    (long long)s, (long long)j, c.worst_i, c.worst_ref, c.worst_got);
            }
        }
        out("  s=%4lld probes=%d worst_abs=%.3e  %s",
            (long long)s, nprobe, worst, bad ? "FAIL" : "EXACT");
        fails += bad;
    }

    // TEST 2: random vectors, scale-relative gate (immune to cancellation).
    out("");
    out("=== TEST 2: random vectors (accumulation tolerance) ===");
    std::mt19937 rng(12345);
    double w_rel = 0, w_cos = 1, w_abs = 0;
    for (int64_t s : slices) {
        if (!load_slice(s)) { ++fails; continue; }
        for (double sd : { 1.0, 0.02 }) {
            std::normal_distribution<float> nd(0.0f, (float)sd);
            for (int rep = 0; rep < 2; ++rep) {
                for (int64_t c = 0; c < cols; ++c) x[(size_t)c] = nd(rng);
                cpu_gemv(W.data(), x.data(), yc.data(), rows, cols);
                if (!gemv(x.data(), yg.data())) {
                    out("  gemv failed s=%lld", (long long)s); ++fails; ++cases; continue;
                }
                Cmp c = compare(yg, yc);
                w_rel = std::max(w_rel, c.rel_rms);
                w_cos = std::min(w_cos, c.cosv);
                w_abs = std::max(w_abs, c.max_abs);
                const bool ok = (c.cosv > 0.9999999) && (c.rel_rms < 1e-5);
                if (!ok) ++fails;
                ++cases;
                out("  s=%4lld sd=%.3g rep=%d abs=%.3e rel_rms=%.3e cos=%.9f "
                    "max_rel=%.3e @row%d(ref=%.3g) %s",
                    (long long)s, sd, rep, c.max_abs, c.rel_rms, c.cosv,
                    c.max_rel, c.worst_i, c.worst_ref, ok ? "OK" : "FAIL");
            }
        }
    }

    cuda::iq4_nl_shutdown();
    cuda::native_shutdown();
    out("");
    out("cases=%d failures=%d", cases, fails);
    out("worst: abs=%.3e rel_rms=%.3e cos=%.9f", w_abs, w_rel, w_cos);
    out("VERDICT: %s", fails == 0 ? "PASS" : "FAIL");
    Log::inst().close();
    return fails == 0 ? 0 : 8;
}