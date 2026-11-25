#include "model_spec.h"
#include "quant_ref.h"
#include "log.h"
#include "../cpu/vec_dot_avx2.h"
#include <cstdio>
#include <cstdlib>
#include <cstdarg>
#include <cmath>
#include <string>
#include <vector>
#include <random>
#include <algorithm>
#include <map>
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

static void usage() {
    printf("usage: fnx_vtest <shard1> [shard2] [options]\n");
    printf("  --type N       auto-pick a tensor of GGML type N\n");
    printf("                 18=IQ3_XXS 22=IQ2_S 21=IQ3_S 42=Q2_0 20=IQ4_NL 14=Q6_K 23=IQ4_XS\n");
    printf("  --type all     one representative tensor per fused MoE type (18,22,21,42)\n");
    printf("  --tensor NAME  test this tensor (also accepted as 3rd positional arg)\n");
    printf("  --list         list fused-capable types present, then exit\n");
    printf("examples:\n");
    printf("  fnx_vtest.exe \"<s1>\" --type 18\n");
    printf("  fnx_vtest.exe \"<s1>\" --type all\n");
    printf("  fnx_vtest.exe \"<s1>\" \"<s2>\" blk.0.ffn_gate_exps.weight\n");
}

// Prefer routed-expert tensors (the actual MoE path), then smallest row count
// so the test stays fast. Deterministic tie-break on name.
static std::string pick_type(const ModelSpec& m, int want, int& ncand) {
    struct Cand { int prio; int64_t rows; std::string name; };
    std::vector<Cand> c;
    for (const auto& t : m.tensors) {
        if ((int)t.type != want) continue;
        if (!vec_dot_fused_supported(t.type, t.ne[0])) continue;
        int prio = 4;
        if (t.name.find("ffn_gate_exps") != std::string::npos) prio = 0;
        else if (t.name.find("ffn_up_exps") != std::string::npos) prio = 1;
        else if (t.name.find("ffn_down_exps") != std::string::npos) prio = 2;
        else if (t.name.find("shexp") != std::string::npos) prio = 3;
        c.push_back(Cand{ prio, t.ne[1], t.name });
    }
    ncand = (int)c.size();
    if (c.empty()) return std::string();
    std::sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) {
        if (a.prio != b.prio) return a.prio < b.prio;
        if (a.rows != b.rows) return a.rows < b.rows;
        return a.name < b.name;
        });
    return c[0].name;
}

// returns: >=0 failure count, -1 missing/unsupported, -2 dequant failed
static int test_tensor(const ModelSpec& m, const std::string& tname, int& cases_out) {
    cases_out = 0;
    const ModelSpec::Tensor* t = m.find(tname);
    if (!t) { out("missing %s", tname.c_str()); return -1; }

    const int64_t cols = t->ne[0];   // input dim (dot length)
    const int64_t rows = t->ne[1];   // output dim
    const int64_t nsl = (t->n_dims >= 3) ? t->ne[2] : 1;

    if (!vec_dot_fused_supported(t->type, cols)) {
        out("%s type=%u cols=%lld: no fused kernel supported",
            tname.c_str(), t->type, (long long)cols);
        out("Supported: Q6_K(14) IQ3_XXS(18) IQ4_NL(20) IQ3_S(21) IQ2_S(22) IQ4_XS(23) Q2_0(42)");
        return -1;
    }

    out("%s type=%u(%s) rows=%lld cols=%lld slices=%lld row_bytes=%llu",
        tname.c_str(), t->type, spec_type_name(t->type),
        (long long)rows, (long long)cols, (long long)nsl,
        (unsigned long long)t->row_bytes);

    std::vector<float> W((size_t)rows * cols);
    std::vector<float> x((size_t)cols), yg((size_t)rows), yc((size_t)rows);
    std::mt19937 rng(12345);
    int fails = 0, cases = 0;

    std::vector<int64_t> slices;
    if (nsl == 1) slices.push_back(0);
    else for (int64_t e : {0, 7, 123, (int)nsl - 1}) if (e < nsl) slices.push_back(e);

    for (int64_t s : slices) {
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t* p = m.row(*t, r, s);
            if (!p || !dequantize_row(t->type, p, W.data() + (size_t)r * cols, cols)) {
                out("cpu dequant failed s=%lld r=%lld", (long long)s, (long long)r);
                return -2;
            }
        }

        // TEST 1: unit spikes -- isolates single grid entries and sign bits
        const std::vector<int64_t> spikes = {
            0, 1, 2, 15, 16, 17, 30, 31, 32, 33, 47, 48, 63, 64,
            95, 96, 127, 128, 129, 159, 160, 191, 192, 223, 224, 255, 256,
            cols / 2, cols - 2, cols - 1
        };
        double worst_sp = 0; int bad_sp = 0;
        for (int64_t j : spikes) {
            if (j < 0 || j >= cols) continue;
            std::fill(x.begin(), x.end(), 0.0f);
            x[(size_t)j] = 1.0f;
            cpu_gemv(W.data(), x.data(), yc.data(), rows, cols);
            bool fused_ok = true;
            for (int64_t r = 0; r < rows; ++r) {
                const uint8_t* rp = m.row(*t, r, s);
                float got = 0;
                if (!vec_dot_fused(t->type, rp, x.data(), cols, got)) { fused_ok = false; break; }
                yg[r] = got;
            }
            if (!fused_ok) { out("  fused failed s=%lld j=%lld", (long long)s, (long long)j); ++bad_sp; continue; }
            Cmp c = compare(yg, yc);
            worst_sp = std::max(worst_sp, c.max_abs);
            if (c.max_abs > 1e-7) {
                ++bad_sp;
                out("  SPIKE MISMATCH s=%lld j=%lld row=%d ref=%.9g got=%.9g",
                    (long long)s, (long long)j, c.worst_i, c.worst_ref, c.worst_got);
            }
        }
        out("  s=%4lld spikes worst_abs=%.3e %s", (long long)s, worst_sp, bad_sp ? "FAIL" : "EXACT");
        fails += bad_sp;

        // TEST 2: random vectors
        for (double sd : {1.0, 0.02}) {
            std::normal_distribution<float> nd(0.0f, (float)sd);
            for (int rep = 0; rep < 2; ++rep) {
                for (int64_t c = 0; c < cols; ++c) x[(size_t)c] = nd(rng);
                cpu_gemv(W.data(), x.data(), yc.data(), rows, cols);
                bool fused_ok = true;
                for (int64_t r = 0; r < rows; ++r) {
                    const uint8_t* rp = m.row(*t, r, s);
                    float got = 0;
                    if (!vec_dot_fused(t->type, rp, x.data(), cols, got)) { fused_ok = false; break; }
                    yg[r] = got;
                }
                if (!fused_ok) { out("  fused failed s=%lld", (long long)s); ++fails; ++cases; continue; }
                Cmp c = compare(yg, yc);
                const bool ok = (c.rel_rms < 1e-5);
                if (!ok) ++fails;
                ++cases;
                out("  s=%4lld sd=%.3g rep=%d abs=%.3e rel_rms=%.3e cos=%.9f %s",
                    (long long)s, sd, rep, c.max_abs, c.rel_rms, c.cosv, ok ? "OK" : "FAIL");
            }
        }
    }
    out("cases=%d failures=%d VERDICT: %s", cases, fails, fails ? "FAIL" : "PASS");
    cases_out = cases;
    return fails;
}

int main(int argc, char** argv) {
    Log::inst().open("vtest");

    std::vector<std::string> paths;
    std::string tname;
    int  want_type = -1;
    bool have_type = false, want_all = false, want_list = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--type" || a == "-t") {
            if (i + 1 >= argc) { printf("--type needs a value\n"); Log::inst().close(); return 1; }
            const std::string v = argv[++i];
            if (v == "all") want_all = true;
            else { want_type = atoi(v.c_str()); have_type = true; }
        }
        else if (a.rfind("--type=", 0) == 0) {
            const std::string v = a.substr(7);
            if (v == "all") want_all = true;
            else { want_type = atoi(v.c_str()); have_type = true; }
        }
        else if (a == "--tensor" || a == "-n") {
            if (i + 1 >= argc) { printf("--tensor needs a name\n"); Log::inst().close(); return 1; }
            tname = argv[++i];
        }
        else if (a.rfind("--tensor=", 0) == 0) { tname = a.substr(9); }
        else if (a == "--list") { want_list = true; }
        else if (a == "--help" || a == "-h") { usage(); Log::inst().close(); return 0; }
        else if (!a.empty() && a[0] == '-') {
            printf("unknown option: %s\n", a.c_str()); usage(); Log::inst().close(); return 1;
        }
        else {
            if (paths.size() < 2) paths.push_back(a);
            else if (tname.empty()) tname = a;
            else { printf("unexpected argument: %s\n", a.c_str()); Log::inst().close(); return 1; }
        }
    }

    if (paths.empty()) { usage(); Log::inst().close(); return 1; }

    ModelSpec m; std::string err;
    if (!m.load(paths, err)) { out("spec: %s", err.c_str()); Log::inst().close(); return 2; }

    if (want_list) {
        std::map<uint32_t, int> census;
        for (const auto& t : m.tensors)
            if (vec_dot_fused_supported(t.type, t.ne[0])) census[t.type]++;
        out("fused-capable types present:");
        for (const auto& kv : census) {
            int nc = 0;
            const std::string rep = pick_type(m, (int)kv.first, nc);
            out("  type %2u (%-8s) x%-4d  e.g. %s",
                kv.first, spec_type_name(kv.first), kv.second, rep.c_str());
        }
        Log::inst().close();
        return 0;
    }

    std::vector<std::string> names;
    if (want_all) {
        for (int ty : {18, 22, 21, 42}) {
            int nc = 0;
            const std::string n = pick_type(m, ty, nc);
            if (n.empty()) { out("--type all: no fused tensor of type %d present", ty); continue; }
            out("--type %d -> %s (%d candidates)", ty, n.c_str(), nc);
            names.push_back(n);
        }
        if (names.empty()) { Log::inst().close(); return 3; }
    }
    else if (have_type) {
        int nc = 0;
        const std::string n = pick_type(m, want_type, nc);
        if (n.empty()) {
            out("--type %d: no tensor of that type with a fused kernel", want_type);
            std::map<uint32_t, int> census;
            for (const auto& t : m.tensors)
                if (vec_dot_fused_supported(t.type, t.ne[0])) census[t.type]++;
            for (const auto& kv : census)
                out("  available: type %u (%s) x%d", kv.first, spec_type_name(kv.first), kv.second);
            Log::inst().close();
            return 3;
        }
        out("--type %d -> %s (%d candidates)", want_type, n.c_str(), nc);
        names.push_back(n);
    }
    else {
        names.push_back(tname.empty() ? std::string("blk.0.ffn_gate_exps.weight") : tname);
    }

    int total_fails = 0, total_cases = 0, tested = 0;
    for (const auto& n : names) {
        int cs = 0;
        const int r = test_tensor(m, n, cs);
        if (r == -1) { Log::inst().close(); return 3; }
        if (r == -2) { Log::inst().close(); return 4; }
        total_fails += r; total_cases += cs; ++tested;
    }
    if (tested > 1)
        out("TOTAL tensors=%d cases=%d failures=%d VERDICT: %s",
            tested, total_cases, total_fails, total_fails ? "FAIL" : "PASS");

    Log::inst().close();
    return total_fails ? 8 : 0;
}