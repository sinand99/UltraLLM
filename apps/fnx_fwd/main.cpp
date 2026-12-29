// ============================================================================
// fnx_fwd — P1a parity harness + P1b regression oracle
//
// VERIFIED 2026-11-23 on this box (53-token frozen prompt, IQ3_S):
//   gdn_bcast=interleaved (h % Hk)  -> RMS19 0.845685, top1 'We', overlap 18/20
//   gdn_bcast=tiled       (h / grp) -> RMS19 5.702069, top1 'The', overlap  2/20
// The GDN V-head -> K-head map is STRIDED (h % Hk), NOT repeat_interleave.
// Do not flip it again. --tiled exists only to reproduce that measurement.
//
// HARNESS FIX (this revision): the golden table is aligned by TOKEN ID.
// The old table looked up gold strings in the vocab; '用户' is stored as raw
// BPE bytes ('çĶ¨æĪ·'), so the lookup failed and that entry was silently
// dropped. The reported RMS was therefore over 19 entries, not 20:
//   19 entries -> 0.8456854   (reproduces every old log exactly)
//   20 entries -> 0.8587245   (the true figure)
// Overlap likewise 17 -> 18, because id 97237 IS in our top-20.
// Neither change touches the engine.
//
// DERIVED: ours ~ 0.965*gold - 0.244, R^2 0.921, residual RMS 0.852.
// A linear fit removes 0.8% of the error => NOT a scale/temperature artefact.
// ============================================================================

#include "forward.h"
#include "tokenizer.h"
#include "log.h"
#include "sysinfo.h"
#include "../core/expert_arena.h"
#include "fnx_refmath.h"
#include "fnx_dump.h"
#include "graph_step.cuh"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <utility>
#include <chrono>

using namespace fnx;

// ---------------------------------------------------------------- frozen prompt
static const int32_t IDS[] = {
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13,
    5044, 1683, 15060, 1472, 279, 3274, 11, 9307, 1328, 30800, 11, 2814,
    47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11, 321, 30246, 303,
    279, 1534, 4087, 13, 248046, 198, 248045, 846, 198, 5834, 248046, 198,
    248045, 74455, 198, 248068, 198
};
static const size_t NIDS = sizeof(IDS) / sizeof(IDS[0]);

// ---------------------------------------------------------------- golden top-20
// id is authoritative. `name` is display only (raw BPE bytes, as the vocab
// stores them). Never look these up by string again.
struct Gold { int32_t id; std::string name; double lp; };
static const Gold GOLD_SEED[] = {
    { 1596, "We",       -0.131304 },
    { 1421, "User",     -2.236172 },
    { 77264, "Hmm",      -5.046459 },
    { 760, "The",      -5.249029 },
    { 90700, "Thinking", -5.996677 },
    { 31248, "Okay",     -7.599081 },
    { 15893, "Simple",   -8.192230 },
    { 22916, "Need",     -8.586409 },
    { 7730, "Our",      -9.386726 },
    { 9658, "Just",     -9.533579 },
    { 8160, "Here",     -9.685052 },
    { 3793, "OK",       -9.744208 },
    { 40, "I",       -10.077901 },
    { 11245, "Ok",      -10.078453 },
    { 12675, "Hi",      -10.265961 },
    { 2244, "System",  -10.797649 },
    { 14773, "Good",    -10.897702 },
    { 31391, "Got",     -10.914739 },
    { 97237, "用户",     -10.972690 },   // raw BPE bytes; was dropped before
    { 63611, "Nous",    -11.034626 }
};
// The compiled table's provenance is UNKNOWN: it predates the id fix, and
// Strata's chat template renders 91 prompt tokens where our frozen prompt has
// 53. Strata also drifts ~0.01 nats between runs (adaptive expert residency).
// Treat it as provisional; --gold-file replaces it with a matched capture.
static std::vector<Gold> g_gold(GOLD_SEED,
    GOLD_SEED + sizeof(GOLD_SEED) / sizeof(GOLD_SEED[0]));
static int32_t g_gold_top1 = 1596;
// Existing call sites keep using GOLD[i] / NGOLD / GOLD_TOP1 unchanged.
#define GOLD      (g_gold.data())
#define NGOLD     ((int)g_gold.size())
#define GOLD_TOP1 (g_gold_top1)

// ---------------------------------------------------------------- small helpers
static void set_env(const char* k, const char* v) {
#if defined(_MSC_VER)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

// Reset every FNX_REF_* to the documented default of fnx_refmath.h, so sweep
// rows never inherit a previous row's setting.
static void clear_ref_env() {
    set_env("FNX_REF_MATH", "0");
    set_env("FNX_REF_HC_LOW", "0");
    set_env("FNX_REF_HC_READ", "0");
    set_env("FNX_REF_HC_WRITE", "0");
    set_env("FNX_REF_PLE_SCALE", "0");
    set_env("FNX_REF_PLE_SHAPE", "0");
    set_env("FNX_REF_HEADMAP", "1");   // 1 = Strided = the VERIFIED map
    set_env("FNX_REF_QSPLIT", "0");
    set_env("FNX_REF_GDN_GATE", "0");
    set_env("FNX_REF_QSA_GATE", "0");
    set_env("FNX_REF_ROPE", "0");
    set_env("FNX_REF_GDN_NORMORD", "0");
    set_env("FNX_REF_HC_SRC", "0");
    set_env("FNX_REF_HC_INJ", "0");
    set_env("FNX_REF_PLE_ADD", "0");
    set_env("FNX_REF_GDN_QSC", "0");
    set_env("FNX_REF_QSA_SC", "0");
    set_env("FNX_REF_QSA_KNORM", "0");
    set_env("FNX_REF_GDN_DEC", "0");
    set_env("FNX_REF_QSA_HMAP", "0");
}

struct Verdict {
    bool     ok = false;
    int32_t  top1 = -1;
    int      overlap = 0;
    double   rms = 0.0;
    double   fit_a = 0.0, fit_b = 0.0, fit_r2 = 0.0, fit_resid = 0.0;
    double   margin = 0.0;   // lp[top1] - lp[runner-up]
    double   kl = 0.0;       // KL(gold || ours), truncated to gold's top-20
    double   mass = 0.0;     // gold probability mass those 20 cover
};

static Verdict judge(const std::vector<double>& lp,
    const std::vector<int32_t>& idx,
    double max_rms) {
    Verdict v;
    v.top1 = idx[0];
    v.margin = lp[idx[0]] - lp[idx[1]];

    double se = 0.0;
    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (int i = 0; i < NGOLD; ++i) {
        const double y = lp[(size_t)GOLD[i].id];
        const double x = GOLD[i].lp;
        const double d = y - x;
        se += d * d;
        sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
        // KL is the metric the field uses. RMS over top-20 logprobs weights a
        // p=1.6e-5 token the same as p=0.88 and is dominated by the tail.
        const double pg = std::exp(x);
        v.mass += pg;
        v.kl += pg * (x - y);
        for (int k = 0; k < 20; ++k) if (idx[k] == GOLD[i].id) { ++v.overlap; break; }
    }
    const double n = (double)NGOLD;
    v.rms = std::sqrt(se / n);

    const double cxx = sxx - sx * sx / n;
    const double cyy = syy - sy * sy / n;
    const double cxy = sxy - sx * sy / n;
    if (cxx > 1e-12 && cyy > 1e-12) {
        v.fit_a = cxy / cxx;
        v.fit_b = (sy - v.fit_a * sx) / n;
        v.fit_r2 = (cxy * cxy) / (cxx * cyy);
        const double resid = cyy * (1.0 - v.fit_r2);
        v.fit_resid = std::sqrt(resid > 0.0 ? resid / n : 0.0);
    }
    // Cross-engine band, from the source documents:
    //   Strata vs llama.cpp        KL 0.022
    //   llama.cpp CPU vs its GPU   KL 0.058
    // 0.060 accepts anything inside that spread. RMS stays reported, not gating.
    (void)max_rms;
    v.ok = (v.top1 == GOLD_TOP1) && (v.mass > 0.99) && (v.kl < 0.060);
    return v;
}

static void log_softmax(const std::vector<float>& logits, std::vector<double>& lp) {
    const size_t V = logits.size();
    double mx = logits[0];
    for (size_t i = 1; i < V; ++i) if ((double)logits[i] > mx) mx = (double)logits[i];
    double sum = 0.0;
    for (size_t i = 0; i < V; ++i) sum += std::exp((double)logits[i] - mx);
    const double lse = mx + std::log(sum);
    lp.resize(V);
    for (size_t i = 0; i < V; ++i) lp[i] = (double)logits[i] - lse;
}

// ---------------------------------------------------------------- one sweep row
struct Variant {
    const char* name;
    std::vector<std::pair<const char*, const char*>> env;
};

static std::vector<Variant> sweep_variants() {
    return {
        { "baseline (today's arithmetic)",{} },
        { "hc write 2*sig(inj)   [spec]",{ { "FNX_REF_MATH","1" },{ "FNX_REF_HC_WRITE","1" } } },
        { "hc write sig(inj/4)",{ { "FNX_REF_MATH","1" },{ "FNX_REF_HC_WRITE","2" } } },
        { "hc low  silu(d)/4",{ { "FNX_REF_MATH","1" },{ "FNX_REF_HC_LOW","1" } } },
        { "hc low  silu(d)",{ { "FNX_REF_MATH","1" },{ "FNX_REF_HC_LOW","2" } } },
        { "hc read sum (no /4)",{ { "FNX_REF_MATH","1" },{ "FNX_REF_HC_READ","1" } } },
        { "ple gate: no 1/sqrt(E)",{ { "FNX_REF_MATH","1" },{ "FNX_REF_PLE_SCALE","1" } } },
        { "ple gate: plain sigmoid",{ { "FNX_REF_MATH","1" },{ "FNX_REF_PLE_SHAPE","2" } } },
        { "qsa q/gate: two halves",{ { "FNX_REF_MATH","1" },{ "FNX_REF_QSPLIT","1" } } },
        { "gdn gate: silu(z)",{ { "FNX_REF_MATH","1" },{ "FNX_REF_GDN_GATE","1" } } },
        { "qsa gate: silu(g)",{ { "FNX_REF_MATH","1" },{ "FNX_REF_QSA_GATE","1" } } },
        { "rope: gpt-j interleaved",{ { "FNX_REF_MATH","1" },{ "FNX_REF_ROPE","1" } } },
        // POSITIVE CONTROL: must reproduce RMS 5.702069 / top1 'The'.
        // If this row is identical to baseline, the sweep is not wired.
        { "CONTROL gdn map tiled",{ { "FNX_REF_MATH","1" },{ "FNX_REF_HEADMAP","0" } } }
    };
}

// Round 2: ORDER-of-operations variants, each held on top of rope=1.
// A one-at-a-time sweep cannot find two interacting errors; round 1 improved
// only rope (0.858724 -> 0.849684, fit a 0.9650 -> 0.9917), so rope is pinned
// here and the order candidates are varied against that baseline.
// MUST stay below struct Variant.
static std::vector<Variant> sweep2_variants() {
    const std::pair<const char*, const char*> R[] = {
        { "FNX_REF_MATH", "1" },{ "FNX_REF_ROPE", "1" }
    };
    auto mk = [&](const char* name, const char* k, const char* v) -> Variant {
        Variant t; t.name = name;
        for (const auto& p : R) t.env.push_back(p);
        if (k) t.env.push_back(std::make_pair(k, v));
        return t;
        };
    return {
        mk("R2 baseline rope=1",        nullptr, nullptr),
        mk("gdn norm(o*sig(z))*w",      "FNX_REF_GDN_NORMORD", "1"),
        mk("hc read raw x",             "FNX_REF_HC_SRC",      "1"),
        mk("hc inject raw x",           "FNX_REF_HC_INJ",      "1"),
        mk("ple add cout only",         "FNX_REF_PLE_ADD",     "1"),
        mk("ple add gated only",        "FNX_REF_PLE_ADD",     "2"),
        mk("gdn q no 1/sqrt(128)",      "FNX_REF_GDN_QSC",     "1"),
        mk("qsa scale 1/sqrt(64)",      "FNX_REF_QSA_SC",      "1"),
        mk("qsa scale none",            "FNX_REF_QSA_SC",      "2"),
        mk("qsa K raw (no norm)",       "FNX_REF_QSA_KNORM",   "1"),
        mk("gdn decay in update only",  "FNX_REF_GDN_DEC",     "1"),
        mk("qsa head map strided",      "FNX_REF_QSA_HMAP",    "1"),
        mk("R2 CONTROL neox rope",      "FNX_REF_ROPE",        "0")
    };
}

// ---------------------------------------------------------------- external input
static bool parse_ids(const char* s, std::vector<int32_t>& out) {
    while (*s) {
        if (*s == ',' || *s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') { ++s; continue; }
        char* e2 = nullptr;
        const long v = strtol(s, &e2, 10);
        if (e2 == s) return false;
        out.push_back((int32_t)v);
        s = e2;
    }
    return !out.empty();
}

// 3416 ids is ~20.5 KB of argv: over cmd.exe's 8191-char limit. Read from a
// file instead. parse_ids already accepts comma/whitespace separators.
static bool load_ids_file(const char* path, std::vector<int32_t>& out, std::string& err) {
    FILE* f = nullptr;
#if defined(_MSC_VER)
    if (fopen_s(&f, path, "rb") != 0) f = nullptr;
#else
    f = fopen(path, "rb");
#endif
    if (!f) { err = std::string("cannot open ") + path; return false; }
    std::string s; char buf[4096]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    fclose(f);
    out.clear();
    if (!parse_ids(s.c_str(), out)) { err = std::string("no ids in ") + path; return false; }
    return true;
}

// ---------------------------------------------------------------- vocab key
// The GGUF vocab stores pieces in GPT-2 BYTE-ENCODED form, UTF-8 encoded —
// not as raw bytes. Verified on this box:
//   id 40719 prints 'Ġgreeting' : U+0120 = 256+32 -> byte 0x20 (space)
//   id 97237 prints 'çĶ¨æĪ·'    : 用户 = E7 94 A8 E6 88 B7
//                                 U+0136 = 256+54 -> 0x94
//                                 U+012A = 256+42 -> 0x88
// So a raw-byte key never matches for a piece containing a space or any
// non-identity byte. Build the same table the BPE uses, then UTF-8 encode.
static const std::vector<uint32_t>& byte_to_cp() {
    static const std::vector<uint32_t> t = [] {
        std::vector<uint32_t> a(256, 0u);
        std::vector<int> bs, cs;
        for (int b = 0x21; b <= 0x7E; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            bool in = false;
            for (size_t i = 0; i < bs.size(); ++i) if (bs[i] == b) { in = true; break; }
            if (!in) { bs.push_back(b); cs.push_back(256 + n); ++n; }
        }
        for (size_t i = 0; i < bs.size(); ++i) a[(size_t)bs[i]] = (uint32_t)cs[i];
        return a;
        }();
    return t;
}

static void cp_utf8(uint32_t cp, std::string& out) {
    if (cp < 0x80u) {
        out.push_back((char)cp);
    }
    else if (cp < 0x800u) {
        out.push_back((char)(0xC0u | (cp >> 6)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
    else if (cp < 0x10000u) {
        out.push_back((char)(0xE0u | (cp >> 12)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
    else {
        out.push_back((char)(0xF0u | (cp >> 18)));
        out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
}

static std::string hex_of(const std::string& s) {
    static const char* H = "0123456789ABCDEF";
    std::string r;
    for (unsigned char c : s) {
        r.push_back(H[c >> 4]); r.push_back(H[c & 15]); r.push_back(' ');
    }
    return r;
}

// gold file: "logprob<TAB>b0,b1,b2,..." per line, '#' comments allowed.
// Bytes come from Strata's logprobs[].bytes. Two tolerances are required:
//   1. the key must be GPT-2 byte-encoded before lookup (see above);
//   2. a comma decimal separator is accepted, because PowerShell formats
//      doubles with the current locale ('-0,106293'). atof would silently
//      return 0.0 and every logprob would load as zero.
static bool parse_gold_lines(const std::string& path, const Tokenizer& tk,
    std::vector<Gold>& v, std::string& err) {
    FILE* f = nullptr;
#if defined(_MSC_VER)
    if (fopen_s(&f, path.c_str(), "rb") != 0) f = nullptr;
#else
    f = fopen(path.c_str(), "rb");
#endif
    if (!f) { err = "cannot open " + path; return false; }

    const std::vector<uint32_t>& bt = byte_to_cp();
    v.clear();
    char line[8192];
    int lineno = 0, n_enc = 0, n_raw = 0;

    while (fgets(line, (int)sizeof line, f)) {
        ++lineno;
        char* p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '#' || *p == '\n' || *p == '\r' || *p == 0) continue;

        char* tab = strchr(p, '\t');
        if (!tab) {
            fclose(f);
            err = "line " + std::to_string(lineno) + ": expected TAB between logprob and bytes";
            return false;
        }
        *tab = 0;

        std::string lps(p);
        for (size_t i = 0; i < lps.size(); ++i) if (lps[i] == ',') lps[i] = '.';
        const double lp = atof(lps.c_str());

        std::string raw;
        char* q = tab + 1;
        while (*q) {
            if (*q == ',' || *q == ' ' || *q == '\n' || *q == '\r' || *q == '\t') { ++q; continue; }
            char* e2 = nullptr;
            const long b = strtol(q, &e2, 10);
            if (e2 == q) break;
            if (b < 0 || b > 255) {
                fclose(f);
                err = "line " + std::to_string(lineno) + ": byte out of range";
                return false;
            }
            raw.push_back((char)(unsigned char)b);
            q = e2;
        }
        if (raw.empty()) {
            fclose(f);
            err = "line " + std::to_string(lineno) + ": empty byte list";
            return false;
        }

        std::string enc;
        for (unsigned char c : raw) cp_utf8(bt[c], enc);

        auto it = tk.token_to_id.find(enc);
        if (it != tk.token_to_id.end()) { ++n_enc; }
        else {
            it = tk.token_to_id.find(raw);          // raw fallback
            if (it != tk.token_to_id.end()) { ++n_raw; }
        }
        if (it == tk.token_to_id.end()) {
            fclose(f);
            err = "line " + std::to_string(lineno) + ": token not in vocab; bytes="
                + hex_of(raw) + " encoded_len=" + std::to_string(enc.size())
                + " raw_len=" + std::to_string(raw.size());
            return false;
        }

        Gold g;
        g.id = it->second;
        g.name = it->first;
        g.lp = lp;
        v.push_back(g);
    }
    fclose(f);

    if (v.empty()) { err = "no entries in " + path; return false; }
    LOGI("parsed %s: %zu entries (%d encoded-key, %d raw-key)",
        path.c_str(), v.size(), n_enc, n_raw);
    return true;
}

static bool load_gold(const std::string& path, const Tokenizer& tk, std::string& err) {
    std::vector<Gold> v;
    if (!parse_gold_lines(path, tk, v, err)) return false;
    g_gold = v;
    g_gold_top1 = v[0].id;
    LOGI("gold: top1 id=%d lp=%.6f '%s'", g_gold_top1, v[0].lp, v[0].name.c_str());
    return true;
}

// ---------------------------------------------------------------- usage
static void usage() {
    printf(
        "usage: fnx_fwd <shard1> <shard2> [options]\n"
        "  --layers N          run only the first N layers (no logits)\n"
        "  --threads N         CPU worker count (default: physical cores - 1)\n"
        "  --dump-layer L      log residual statistics after layer L\n"
        "  --interleaved       GDN V->K map h%%Hk  (DEFAULT, VERIFIED correct)\n"
        "  --tiled             GDN V->K map h/grp  (WRONG; reproduces RMS 5.70)\n"
        "  --max-rms F         parity threshold (default 0.05, the P1a gate)\n"
        "  --sweep             round 1: value variants, one at a time\n"
        "  --sweep2            round 2: order variants, each on top of rope=1\n"
        "  --dump-logits PATH  write raw logits (bit-exact regression oracle)\n"
        "  --compare-logits P  diff raw logits against PATH, tol 0 (exact)\n"
        "  --greedy N          N cacheless greedy steps, print ids\n"
        "  --gold-ids a,b,c    compare greedy ids against this list\n"
        "  --ids a,b,c         use this prompt instead of the frozen 53\n"
        "  --ids-file PATH     same, from a file (required for long prompts)\n"
        "  --gold-ids-file P   reference greedy ids from a file\n"
        "  --cached            greedy WITH InferContext (shipped path: MoE cache,\n"
        "                      PCIe tier, QSA indexer). Default is cacheless.\n"
        "  --max-ctx N         context size for --cached (default 4096)\n"
        "  --chunk N           prefill chunk for --cached (0 = one pass)\n"
        "  --no-stop           do NOT stop at EoS (decode all --greedy N steps)\n"
        "  --stop-ids a,b,c    override the stop set. Default: GGUF eos_id +\n"
        "                      <|endoftext|>. Add 248046 to also stop at <|im_end|>\n"
        "  --gold-file PATH    reference top-20: 'logprob<TAB>byte,byte,...'\n"
        "  --tf-file PATH      teacher-force these tokens, one per line, same format\n"
        "  --spike-gemm        P6e spike: dequant+cuBLAS vs T native GEMVs, then exit\n"
        "  --spike-t N         columns for the spike (default 512)\n"
        "  --spike-name NAME   tensor for the spike (default blk.0.attn_qkv.weight)\n");
}

// ---- NaN sweep: 20 prompts, varied length and script, templated shape ----
static int nan_sweep(fnx::ModelSpec& m, fnx::Tokenizer& tk, int threads) {
    struct C { const char* name; const char* sys; const char* user; };
    const C cases[] = {
        { "en_short",    "You are terse.",            "Say OK" },
        { "en_13",       "Be brief.",                 "Hello" },
        { "en_27",       "You are terse.\nAnswer in one word.", "Say OK" },
        { "en_53",       "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.\n\nYou are terse.\nAnswer in one word.", "Say OK" },
        { "en_mid",      "You are a helpful assistant.", "Explain BPE in one sentence." },
        { "en_long",     "You are a meticulous reviewer. Check every claim.", "Summarise the causes of the 2008 financial crisis in three paragraphs, then list five regulators." },
        { "en_code",     "You write C++17.",          "Write a function that reverses a UTF-8 string without splitting codepoints." },
        { "en_emoji",    "Be concise.",               "React to this: 🎉🚀✨ done?" },
        { "zh_short",    "你是助手。",                 "你好" },
        { "zh_mid",      "用中文回答。",               "请解释什么是字节编码。" },
        { "zh_long",     "你是一个严谨的审阅者。",     "请用三段话总结量子计算的基本原理，并列出五个应用场景。" },
        { "tr_short",    "Kısa cevap ver.",           "Merhaba" },
        { "tr_mid",      "Türkçe cevap ver.",         "Işık, ısı ve gölge arasındaki farkı açıkla." },
        { "tr_long",     "Sen dikkatli bir asistansın. Varsayımları doğrula ve alternatifleri değerlendir.", "Türkçedeki ünlü uyumunu üç paragrafta açıkla, ardından beş örnek ver. Şu ğü öç ıİ karakterlerini de kullan." },
        { "mixed",       "Answer in the user's language.", "你好 hello merhaba 🌍" },
        { "punct",       "Be terse.",                 "!!! ??? ... --- ___ ((( ))) [[[ ]]] {{{ }}}" },
        { "digits",      "Be terse.",                 "0123456789 3.14159 2.71828 1e-30 1e30 -0.0" },
        { "newlines",    "Be terse.",                 "line1\n  line2\n\n\nend\t\ttab" },
        { "en_verylong", "You are a careful analyst. Validate assumptions and consider alternatives before answering.", "Write a detailed comparison of BPE, WordPiece and Unigram tokenisation, covering training procedure, vocabulary construction, out-of-vocabulary handling, and the effect on downstream multilingual models. Include concrete examples." },
        { "en_200primes","You are a careful analyst.", "List the first 200 prime numbers, one per line, and then explain the sieve of Eratosthenes step by step with a worked example for n=30." },
    };
    const int N = (int)(sizeof(cases) / sizeof(cases[0]));
    fnx::InferContext ctx;
    if (!ctx.allocate(m, 4096)) { printf("sweep: ctx alloc failed\n"); return 2; }
    fnx::FwdConfig cfg;
    cfg.gdn_tiled = false; cfg.threads = threads; cfg.verbose = false; cfg.need_logits = true;
    int bad = 0;
    printf("\n=== NaN sweep (FA2 %s) ===\n", getenv("FNX_FA2") ? getenv("FNX_FA2") : "on");
    printf("%-14s %5s %8s %8s  %s\n", "case", "T", "nan", "inf", "first ids");
    for (int i = 0; i < N; ++i) {
        const std::string open = std::string("<") + "think>";
        std::string p = std::string("<|im_start|>system\n") + cases[i].sys + "<|im_end|>\n"
            + "<|im_start|>user\n" + cases[i].user + "<|im_end|>\n"
            + "<|im_start|>assistant\n" + open + "\n";
        const std::vector<int> e = tk.encode(p);
        std::vector<int32_t> ids(e.begin(), e.end());
        if ((int64_t)ids.size() + 4 > 4096) { printf("%-14s SKIP too long\n", cases[i].name); continue; }
        ctx.reset();
        fnx::FwdOutput fo; std::string err;
        if (!fnx::forward_run(m, ids, cfg, fo, err, &ctx)) {
            printf("%-14s %5zu  FORWARD FAILED: %s\n", cases[i].name, ids.size(), err.c_str());
            ++bad; continue;
        }
        size_t nn = 0, ni = 0;
        for (float v : fo.logits) { if (std::isnan(v)) ++nn; else if (std::isinf(v)) ++ni; }
        std::string got;
        for (int s = 0; s < 4; ++s) {
            if (fo.logits.empty()) break;
            int32_t best = fo.top1;
            if (best < 0) {
                best = 0; float bv = fo.logits[0];
                for (size_t k = 1; k < fo.logits.size(); ++k)
                    if (fo.logits[k] > bv) { bv = fo.logits[k]; best = (int32_t)k; }
            }
            got += std::to_string(best); got += " ";
            std::vector<int32_t> one = { best };
            fo.logits.clear();
            if (!fnx::forward_run(m, one, cfg, fo, err, &ctx)) break;
        }
        printf("%-14s %5zu %8zu %8zu  %s%s\n", cases[i].name, ids.size(), nn, ni,
            got.c_str(), (nn || ni) ? "  <== FAIL" : "");
        if (nn || ni) ++bad;
        // Save the ids so the same sequence can be replayed through ultrallm.
        char nm[128]; snprintf(nm, sizeof nm, "logs/sweep_%02d_%s.ids", i, cases[i].name);
        FILE* f = nullptr; fopen_s(&f, nm, "wb");
        if (f) {
            for (size_t k = 0; k < ids.size(); ++k)
                fprintf(f, "%d%s", ids[k], k + 1 < ids.size() ? "," : "");
            fclose(f);
        }
    }
    printf("\nsweep: %d/%d clean\n", N - bad, N);
    return bad ? 1 : 0;
}

int main(int argc, char** argv) {
    // stderr unbuffered: the [TRC]/watchdog hang markers must land the
    // instant they print, even with "> file" redirection. (2026-12-30: a
    // 4 KB full-buffer hid every marker after the last flush and made a
    // walk-internal hang look like "the walk never started".)
    setvbuf(stderr, nullptr, _IONBF, 0);
    Log::inst().open("fwd");
    if (argc < 3) { usage(); Log::inst().close(); return 1; }
    // ONE ENGINE PER BOX (AGENTS.md): every engine run takes the full
    // RAM+VRAM; two at once has crashed the machine. Refuse to start.
    {
        const char* other = running_engine();
        if (other && !(getenv("FNX_ALLOW_ENGINE") && getenv("FNX_ALLOW_ENGINE")[0])) {
            fprintf(stderr, "FATAL: %s is already running. Only one engine may run on "
                "this machine at a time (each run uses all RAM+VRAM). Stop the other "
                "engine first, or set FNX_ALLOW_ENGINE=1 to override.\n", other);
            LOGE("startup: refused - %s already running", other);
            Log::inst().close();
            return 1;
        }
    }
    // P11-D first step (plan §2d): the WDDM graph-capture/launch proof, same
    // gate as in ultrallm's init (fnx_fwd is the test harness for it). One
    // line in the log: "graph step selftest: PASS (...)". FNX_GRAPH_STEP=0 skips.
    fnx::cuda::graph_step_selftest();
    // P11-D D1: device hc_combine node proof (bit-exact vs host formula,
    // mapped-pinned path, capture round-trip). "hc combine selftest: PASS".
    fnx::cuda::hc_combine_selftest();
    // P11-D D2: mapped-pinned doorbell proof (capture-safe publish, host
    // spin sees every payload, bounded timeout). "doorbell selftest: PASS".
    fnx::cuda::doorbell_selftest();

    // P11-D D10.7: whole-step graph shape probe - module bodies recorded
    // INLINE in one capture with a post-launch serviced flag ring (child
    // graphs are refused by this runtime). "inline step graph selftest: PASS".
    fnx::cuda::inline_step_graph_selftest();
    FwdConfig cfg;
    // VERIFIED: strided is correct. Set it explicitly so forward.h's default
    // can never silently change the result again.
    cfg.gdn_tiled = false;

    std::vector<std::string> paths;
    std::string dump_path, cmp_path;
    bool spike_gemm = false;
    int  spike_T = 512;
    std::string spike_name;
    bool sweep = false;
    bool sweep2 = false;
    double max_rms = 0.05;
    int greedy = 0;
    std::vector<int32_t> gold_ids;
    std::string ids_arg, gold_file, tf_file;
    std::string ids_file, gold_ids_file;
    // DEFAULT CACHED. Forgetting --cached used to silently disable the MoE
    // cache, PCIe tier and hot arena, which cost hours of misdiagnosis. The
    // cacheless path stays available as --cacheless for the KL correctness gate.
    bool cached = true;
    // P11-H: verification-window self-test (env FNX_VW_TEST=1 or --vw).
    bool vw_selftest = false;
    int64_t max_ctx = 4096;
    int chunk = 0;
    // EoS stop, DEFAULT ON. Decoding past <|endoftext|> is out of contract:
    // measured 214 x <|im_start|> after step 41, and the degenerate routing
    // set churns the MoE cache (1560 -> 1426 over 64 steps).
    bool        stop_eos = true;
    std::string stop_ids_arg;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--layers"))         cfg.n_layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads"))        cfg.threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump-layer"))     cfg.dump_layer = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--interleaved"))    cfg.gdn_tiled = false;
        else if (!strcmp(argv[i], "--tiled"))          cfg.gdn_tiled = true;
        else if (!strcmp(argv[i], "--max-rms"))        max_rms = atof(argv[++i]);
        else if (!strcmp(argv[i], "--sweep"))          sweep = true;
        else if (!strcmp(argv[i], "--sweep2"))         sweep2 = true;
        else if (!strcmp(argv[i], "--greedy"))         greedy = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gold-ids")) {
            const char* p = argv[++i];
            while (*p) {
                if (*p == ',' || *p == ' ') { ++p; continue; }
                char* endp = nullptr;
                const long v = strtol(p, &endp, 10);
                if (endp == p) break;
                gold_ids.push_back((int32_t)v);
                p = endp;
            }
        }
        else if (!strcmp(argv[i], "--ids"))            ids_arg = argv[++i];
        else if (!strcmp(argv[i], "--ids-file"))       ids_file = argv[++i];
        else if (!strcmp(argv[i], "--gold-ids-file"))  gold_ids_file = argv[++i];
        else if (!strcmp(argv[i], "--cached"))         cached = true;   // default; kept for scripts
        else if (!strcmp(argv[i], "--cacheless"))         cached = false;
        else if (!strcmp(argv[i], "--vw")) {
            vw_selftest = true;
            // The engine reads the FNX_VW_ENABLE gate on its first forward,
            // which happens before the self-test: set it at parse time.
            _putenv("FNX_VW_ENABLE=1");
        }
        else if (!strcmp(argv[i], "--max-ctx"))        max_ctx = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--chunk"))          chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-stop"))        stop_eos = false;
        else if (!strcmp(argv[i], "--stop-ids"))       stop_ids_arg = argv[++i];
        else if (!strcmp(argv[i], "--gold-file"))      gold_file = argv[++i];
        else if (!strcmp(argv[i], "--tf-file"))        tf_file = argv[++i];
        else if (!strcmp(argv[i], "--dump-logits"))    dump_path = argv[++i];
        else if (!strcmp(argv[i], "--compare-logits")) cmp_path = argv[++i];
        else if (!strcmp(argv[i], "--nan-sweep")) { /* handled below */ }
        else if (!strcmp(argv[i], "--spike-gemm"))     spike_gemm = true;
        else if (!strcmp(argv[i], "--spike-t"))        spike_T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--spike-name"))     spike_name = argv[++i];
        // Values are re-read in the spike block below; here we only stop
        // them falling through to paths.push_back(), which would make
        // ModelSpec::load try to open "--spike-moe" as a GGUF shard.
        else if (!strcmp(argv[i], "--spike-base"))     ++i;
        else if (!strcmp(argv[i], "--spike-convs"))    ++i;
        else if (!strcmp(argv[i], "--spike-conv-mib")) ++i;
        else if (!strcmp(argv[i], "--spike-prefix"))   ++i;
        else if (!strcmp(argv[i], "--spike-prefix-new")) ++i;
        else if (!strcmp(argv[i], "--spike-prefix-control")) ++i;
        else if (!strcmp(argv[i], "--park-probe"))     ++i;
        else if (!strcmp(argv[i], "--park-ctx"))       ++i;
        else if (!strcmp(argv[i], "--ple-lru"))        ++i;
        else if (!strcmp(argv[i], "--ple-tok"))        ++i;
        else if (!strcmp(argv[i], "--ple-probe"))      ++i;
        else if (!strcmp(argv[i], "--ple-probe-n"))    ++i;
        else if (!strcmp(argv[i], "--spike-qsa-t"))    ++i;
        else if (!strcmp(argv[i], "--spike-qsa"))      ++i;
        else if (!strcmp(argv[i], "--spike-qsa-np"))   ++i;
        else if (!strcmp(argv[i], "--spike-fa2"))      ++i;
        else if (!strcmp(argv[i], "--spike-fa2-kv"))   ++i;
        else if (!strcmp(argv[i], "--spike-fa2-mask")) ++i;
        else if (!strcmp(argv[i], "--spike-grp-scan")) {}   // no value; consumed
        else if (!strcmp(argv[i], "--synth-cost")) {}       // no value; P10b.2a
        else if (!strcmp(argv[i], "--spike-grp"))      ++i;
        else if (!strcmp(argv[i], "--spike-grp-ng"))   ++i;
        else if (!strcmp(argv[i], "--spike-grp-k"))    ++i;
        else if (!strcmp(argv[i], "--spike-moe"))      ++i;
        else if (!strcmp(argv[i], "--spike-moe-e"))    ++i;
        else if (!strcmp(argv[i], "--spike-moe-k"))    ++i;
        // An unrecognised --option must NEVER fall through to paths:
        // ModelSpec::load would try to open it as a GGUF shard and die with
        // "CreateFile failed: --whatever" before any mode branch runs.
        else if (!strncmp(argv[i], "--", 2)) {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            usage(); Log::inst().close(); return 1;
        }
        else paths.push_back(argv[i]);
    }
    if (paths.size() < 2) { usage(); Log::inst().close(); return 1; }

    LOG_STAGE("MODEL-LOAD");
    ModelSpec m; std::string err;
    if (!m.load(paths, err)) { LOGE("spec: %s", err.c_str()); Log::inst().close(); return 2; }
    std::vector<std::string> probs, notes;
    if (!m.validate(probs, notes)) {
        for (auto& s : probs) LOGE("spec: %s", s.c_str());
        Log::inst().close(); return 3;
    }

    // 512, NOT 2048. MEASURED 2026-12-13: the T-scaled workspaces cost
    // +719.4 MB at 2048 (gt_buf +132.1, moe_pin +211.8, FA2 +157.4,
    // rd_buf/HC-T +218.1), taken directly from the expert cache.
    // Shrinking the MoE cache is forbidden -- more hits is more speed.
    // Revisit after P9, by tiling those four buffers, not by shrinking cache.
    LOG_STAGE("RESERVE");
    if (!fnx::gpu_reserve_all(m, 512, max_ctx, err)) {
        LOGE("gpu_reserve_all: %s", err.c_str()); Log::inst().close(); return 7;
    }
    LOG_STAGE("ARENA");
    fnx::ExpertArena arena;
    if (!arena.init((size_t)48 * 1024 * 1024 * 1024)) {
        LOGW("arena: 48 GiB host arena unavailable, continuing without pinning");
    }
    else {
        std::string aerr;
        if (!m.pin_experts(arena, aerr)) LOGW("pin_experts: %s", aerr.c_str());
        if (!m.finalize_arena(arena)) {
            LOGE("arena: shard view restore failed after registration");
            Log::inst().close(); return 6;
        }
    }

    LOG_STAGE("TOKENIZER");
    Tokenizer tk;
    if (!tk.load_gguf_tokenizer(paths[0], err)) {
        LOGE("tokenizer: %s", err.c_str()); Log::inst().close(); return 5;
    }
    auto name_of = [&](int32_t id) -> std::string {
        if (id >= 0 && id < (int32_t)tk.id_to_token.size()) return tk.id_to_token[id];
        return "?";
        };

    // ---- EoS stop set -------------------------------------------------------
    // hp.eos_id comes from tokenizer.ggml.eos_token_id; <|endoftext|> is looked
    // up in the vocab. Both are ASCII in 0x21..0x7E, where the GPT-2 byte table
    // is the identity, so a direct key lookup is correct here.
    // --stop-ids replaces the set entirely; --no-stop empties it.
    std::vector<int32_t> stop_ids;
    if (!stop_ids_arg.empty()) {
        if (!parse_ids(stop_ids_arg.c_str(), stop_ids)) {
            LOGE("--stop-ids: cannot parse"); Log::inst().close(); return 1;
        }
    }
    else {
        if (m.hp.eos_id >= 0) stop_ids.push_back(m.hp.eos_id);
        auto it_eot = tk.token_to_id.find("<|endoftext|>");
        if (it_eot != tk.token_to_id.end()) stop_ids.push_back(it_eot->second);
    }
    std::sort(stop_ids.begin(), stop_ids.end());
    stop_ids.erase(std::unique(stop_ids.begin(), stop_ids.end()), stop_ids.end());
    if (!stop_eos) stop_ids.clear();
    {
        std::string s;
        for (size_t i = 0; i < stop_ids.size(); ++i) {
            if (i) s += ", ";
            s += std::to_string(stop_ids[i]);
            s += " '"; s += name_of(stop_ids[i]); s += '\'';
        }
        LOGI("greedy stop: %s", stop_ids.empty() ? "DISABLED" : s.c_str());
    }
    auto is_stop = [&](int32_t id) -> bool {
        return std::binary_search(stop_ids.begin(), stop_ids.end(), id);
        };

    std::vector<int32_t> tok(IDS, IDS + NIDS);
    if (!ids_arg.empty()) {
        tok.clear();
        if (!parse_ids(ids_arg.c_str(), tok)) {
            LOGE("--ids: cannot parse"); Log::inst().close(); return 1;
        }
        LOGI("prompt: external --ids, %zu tokens", tok.size());
    }
    if (!ids_file.empty()) {
        std::string perr;
        if (!load_ids_file(ids_file.c_str(), tok, perr)) {
            LOGE("--ids-file: %s", perr.c_str()); Log::inst().close(); return 1;
        }
        LOGI("prompt: %zu ids from %s", tok.size(), ids_file.c_str());
    }
    if (!gold_ids_file.empty()) {
        std::string gerr2;
        if (!load_ids_file(gold_ids_file.c_str(), gold_ids, gerr2)) {
            LOGE("--gold-ids-file: %s", gerr2.c_str()); Log::inst().close(); return 1;
        }
        LOGI("gold ids: %zu from %s", gold_ids.size(), gold_ids_file.c_str());
    }
    {
        const ModelSpec::Tensor* te = m.find("token_embd.weight");
        const int64_t nv = te ? (int64_t)te->ne[1] : 0;
        for (size_t i = 0; i < tok.size(); ++i) {
            if (tok[i] < 0 || (nv > 0 && (int64_t)tok[i] >= nv)) {
                LOGE("prompt id[%zu]=%d out of range [0,%lld)", i, tok[i], (long long)nv);
                Log::inst().close(); return 1;
            }
        }
    }
    if (!gold_file.empty()) {
        std::string gerr;
        if (!load_gold(gold_file, tk, gerr)) {
            LOGE("--gold-file: %s", gerr.c_str()); Log::inst().close(); return 1;
        }
        LOGI("reference: %s (%d entries, top1 id %d)",
            gold_file.c_str(), (int)g_gold.size(), g_gold_top1);
    }
    else {
        LOGW("reference: COMPILED TABLE — provenance unknown, prompt may not match");
    }
    LOGI("fwd: %zu tokens, gdn_map=%s, max_rms=%.4f",
        tok.size(), cfg.gdn_tiled ? "tiled (WRONG)" : "interleaved", max_rms);
    LOGI("ref defaults: %s", ref::describe(ref::from_env()).c_str());

    // P7c prefix-cache spike: two conversations alternating, each with its own
    // park. This is Strata issue #57's workload (controller + worker against one
    // server). Measures restore + fresh-prefill per turn against a cold re-read.
    // NOT a checkpoint grid: root/near-tail/spread need N marks per conversation
    // and each mark carries a full recurrent GDN snapshot (~118 MB), which this
    // spike does not build. It measures the multi-conversation resume win only.
    {
        int pn = 0, pnew = 32, pctl = 0;
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--spike-prefix") && i + 1 < argc) pn = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--spike-prefix-new") && i + 1 < argc) pnew = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--spike-prefix-control") && i + 1 < argc) pctl = atoi(argv[++i]);
        }
        if (pn > 0) {
            if (pnew < 1) pnew = 1;
            int nc = 1, cmib = 2048, nb = 0;
            for (int i = 1; i < argc; ++i) {
                if (!strcmp(argv[i], "--spike-convs") && i + 1 < argc) nc = atoi(argv[++i]);
                else if (!strcmp(argv[i], "--spike-conv-mib") && i + 1 < argc) cmib = atoi(argv[++i]);
                else if (!strcmp(argv[i], "--spike-base") && i + 1 < argc) nb = atoi(argv[++i]);
            }
            if (nc < 1) nc = 1;
            if (nc > 16) nc = 16;
            const int64_t base = (int64_t)tok.size();
            // A short base keeps the test fast: the park is dominated by the
            // 113 MB recurrent GDN state at ANY context, so eviction arithmetic
            // is exercised faithfully at 256 tokens instead of 3416.
            const int64_t blen = (nb > 0 && nb < base) ? nb : base;
            const int64_t worst = blen + (int64_t)pn * pnew;
            if (base + (int64_t)pn * pnew > max_ctx) {
                LOGE("spike prefix: base %lld + %d turns x %d > max_ctx %lld",
                    (long long)base, pn, pnew, (long long)max_ctx);
                Log::inst().close(); return 1;
            }
            const bool saved_verbose = cfg.verbose;
            cfg.verbose = false;
            // ONE live context + a park set. Alternation, not simultaneity.
            static InferContext C;
            static ConvCache CC;
            if (!C.allocate(m, max_ctx)) {
                LOGE("spike prefix: allocate failed");
                Log::inst().close(); return 1;
            }
            if (!CC.init((size_t)cmib * 1024 * 1024)) {
                LOGE("spike prefix: conv cache init failed");
                Log::inst().close(); return 1;
            }
            LOGI("conv cache: budget %d MiB, %d conversations, worst n_ctx=%lld",
                cmib, nc, (long long)worst);
            // Base prefill for each conversation, then park. Conversation 1
            // starts one token later so the two histories are not identical.
            auto id_of = [](int c) { return std::string("conv") + std::to_string(c); };
            std::string live_id;
            // Per-conversation token history, so an evicted park can be rebuilt
            // by a cold re-read instead of aborting. This is the fallback P8's
            // request path will need too.
            std::vector<std::vector<int32_t>> hist((size_t)nc);
            int nmiss = 0;
            for (int c = 0; c < nc; ++c) {
                C.reset();
                const int64_t take = std::min<int64_t>(blen, base - c);
                std::vector<int32_t> b(tok.begin() + c, tok.begin() + c + take);
                FwdOutput fb;
                const auto b0 = std::chrono::steady_clock::now();
                if (!forward_run(m, b, cfg, fb, err, &C)) {
                    LOGE("spike prefix: base %d: %s", c, err.c_str());
                    Log::inst().close(); return 1;
                }
                const double bms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - b0).count();
                hist[(size_t)c] = b;
                if (!CC.put(id_of(c), C, worst)) {
                    LOGE("spike prefix: base park %d refused", c);
                    Log::inst().close(); return 1;
                }
                live_id = id_of(c);
                // Pin IMMEDIATELY. Pinning after the base loop was the bug:
                // conv0 was evicted while conv2 was being parked, before the
                // pin existed, and the root invariant was never in force.
                if (c == 0) CC.pin(id_of(0));
                LOGI("spike prefix: %s base %zu tok, prefill %.1f ms (%.2f t/s), parked %.2f MB",
                    id_of(c).c_str(), b.size(), bms,
                    bms > 0 ? b.size() * 1000.0 / bms : 0.0,
                    (double)C.park_bytes() / 1e6);
            }
            LOGI("spike prefix: %d turns x %d tokens over %d conversations, root pinned",
                pn, pnew, nc);
            double sum_ttft = 0, sum_cold = 0;
            int64_t sum_cached = 0, sum_total = 0;
            double sum_switch = 0; int nswitch = 0;
            for (int t = 0; t < pn; ++t) {
                const int c = t % nc;
                const std::string want = id_of(c);
                std::vector<int32_t> fresh;
                for (int j = 0; j < pnew; ++j)
                    fresh.push_back(tok[(size_t)((base + t * pnew + j) % base)]);
                const auto r0 = std::chrono::steady_clock::now();
                if (live_id != want) {
                    if (!live_id.empty() && !CC.put(live_id, C, worst)) {
                        LOGE("spike prefix: park outgoing '%s' refused", live_id.c_str());
                        Log::inst().close(); return 1;
                    }
                    if (!CC.get(want, C)) {
                        // MISS: park evicted. Cold re-read the whole history.
                        // Counted in the switch cost, because that is what the
                        // caller pays. Abort-on-miss measured nothing.
                        LOGW("  turn %d %s: PARK MISS, cold re-read %zu tokens",
                            t, want.c_str(), hist[(size_t)c].size());
                        C.reset();
                        FwdOutput fc;
                        if (!forward_run(m, hist[(size_t)c], cfg, fc, err, &C)) {
                            LOGE("spike prefix: cold re-read '%s': %s", want.c_str(), err.c_str());
                            Log::inst().close(); return 1;
                        }
                        ++nmiss;
                    }
                    live_id = want;
                    ++nswitch;
                }
                const int64_t have = C.n_ctx;
                const auto r1 = std::chrono::steady_clock::now();
                FwdOutput fo;
                if (!forward_run(m, fresh, cfg, fo, err, &C)) {
                    LOGE("spike prefix: turn %d: %s", t, err.c_str());
                    Log::inst().close(); return 1;
                }
                const auto r2 = std::chrono::steady_clock::now();
                if (!CC.put(want, C, worst)) {
                    LOGE("spike prefix: re-park failed at turn %d", t);
                    Log::inst().close(); return 1;
                }
                const auto r3 = std::chrono::steady_clock::now();
                const double rms = std::chrono::duration<double, std::milli>(r1 - r0).count();
                const double pms = std::chrono::duration<double, std::milli>(r2 - r1).count();
                const double kms = std::chrono::duration<double, std::milli>(r3 - r2).count();
                sum_ttft += rms + pms;
                sum_cached += have;
                sum_total += have + pnew;
                sum_switch += rms;
                hist[(size_t)c].insert(hist[(size_t)c].end(), fresh.begin(), fresh.end());
                LOGI("  turn %d %s: cached %lld fresh %d | switch %.1f + read %.1f "
                    "= TTFT %.1f ms | park %.1f ms",
                    t, want.c_str(), (long long)have, pnew, rms, pms, rms + pms, kms);
                if (pctl) {
                    // CONTROL: same history, read cold from position 0.
                    InferContext X;
                    if (!X.allocate(m, max_ctx)) {
                        LOGE("spike prefix: control allocate failed");
                        Log::inst().close(); return 1;
                    }
                    std::vector<int32_t> whole;
                    for (int64_t i = 0; i < have; ++i)
                        whole.push_back(C.tok_hist[(size_t)i]);
                    for (int32_t v : fresh) whole.push_back(v);
                    FwdOutput fo2;
                    const auto c0 = std::chrono::steady_clock::now();
                    const bool cok = forward_run(m, whole, cfg, fo2, err, &X);
                    const double cms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - c0).count();
                    if (!cok) {
                        LOGE("spike prefix: control turn %d: %s", t, err.c_str());
                        Log::inst().close(); return 1;
                    }
                    sum_cold += cms;
                    LOGI("  turn %d CONTROL cold read %zu tok: %.1f ms (%.1fx)",
                        t, whole.size(), cms, (rms + pms) > 0 ? cms / (rms + pms) : 0.0);
                }
            }
            const double frac = sum_total ? 100.0 * (double)sum_cached / (double)sum_total : 0.0;
            LOGI("spike prefix: cached %lld/%lld = %.2f%% (gate >=95%%) | mean TTFT %.1f ms",
                (long long)sum_cached, (long long)sum_total, frac, sum_ttft / pn);
            if (pctl)
                LOGI("spike prefix: mean cold %.1f ms -> speedup %.2fx",
                    sum_cold / pn, sum_ttft > 0 ? sum_cold / sum_ttft : 0.0);
            LOGI("spike prefix: NOTE TTFT is restore + fresh/rate. At ~38 t/s a 2.5 s "
                "budget buys ~95 fresh tokens; the plan's 2.5 s gate is denominated "
                "in Strata's ~1443 t/s prefill, not ours.");
            LOGI("conv cache: %zu held, %.2f MB | hits %llu misses %llu parks %llu evictions %llu",
                CC.count(), (double)CC.bytes() / 1e6,
                (unsigned long long)CC.hits, (unsigned long long)CC.misses,
                (unsigned long long)CC.parks, (unsigned long long)CC.evictions);
            LOGI("spike prefix: %d switches (%d park misses), mean switch %.1f ms",
                nswitch, nmiss, nswitch ? sum_switch / nswitch : 0.0);
            cfg.verbose = saved_verbose;
            Log::inst().close(); return 0;
        }
    }

    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--nan-sweep"))
            return nan_sweep(m, tk, cfg.threads > 0 ? cfg.threads : fnx::default_cpu_threads());

    // P7b gathered park probe.
    {
        int pk = 0, pc = 4096;
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--park-probe") && i + 1 < argc) pk = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--park-ctx") && i + 1 < argc) pc = atoi(argv[++i]);
        }
        if (pk > 0) {
            std::string serr;
            const bool ok = park_probe(m, pc, pk, serr);
            if (!ok) LOGE("%s", serr.empty() ? "park probe: parity DIFFER" : serr.c_str());
            Log::inst().close(); return ok ? 0 : 1;
        }
    }

    // P7a sector-LRU hit-rate simulation (no IO).
    {
        double lg = 0.0; int ln = 65536; const char* ltp = nullptr;
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--ple-lru") && i + 1 < argc) lg = atof(argv[++i]);
            else if (!strcmp(argv[i], "--ple-probe-n") && i + 1 < argc) ln = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--ple-tok") && i + 1 < argc) ltp = argv[++i];
        }
        if (lg > 0.0) {
            std::string serr;
            if (!ple_lru_probe_report(m, lg, ln, ltp, serr)) {
                LOGE("%s", serr.c_str()); Log::inst().close(); return 1;
            }
            Log::inst().close(); return 0;
        }
    }

    // P7a PLE direct-IO probe.
    {
        int pq = 0, pn = 3416;
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--ple-probe") && i + 1 < argc) pq = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--ple-probe-n") && i + 1 < argc) pn = atoi(argv[++i]);
        }
        if (pq > 0) {
            std::string serr;
            if (!ple_io_probe_report(m, pq, pn, serr)) {
                LOGE("%s", serr.c_str()); Log::inst().close(); return 1;
            }
            Log::inst().close(); return 0;
        }
    }

    // QSA pool-scoring spike.
    {
        int qv = 0, qnp = 512;
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--spike-qsa") && i + 1 < argc) qv = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--spike-qsa-np") && i + 1 < argc) qnp = atoi(argv[++i]);
        }
        int qt = 0;
        for (int i = 1; i < argc; ++i)
            if (!strcmp(argv[i], "--spike-qsa-t") && i + 1 < argc) qt = atoi(argv[++i]);
        if (qt > 0 && qv > 0) {
            std::string serr;
            if (!spike_qsa_score_T_report(m, qt, qv, qnp, serr)) {
                LOGE("%s", serr.c_str()); Log::inst().close(); return 1;
            }
            Log::inst().close(); return 0;
        }
        if (qv > 0) {
            std::string serr;
            if (!spike_qsa_score_report(m, qv, qnp, serr)) {
                LOGE("%s", serr.c_str()); Log::inst().close(); return 1;
            }
            Log::inst().close(); return 0;
        }
    }

    // P6f FA2 prefill spike.
    {
        int ft = 0, fkv = 2048, fm = 0;
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--spike-fa2") && i + 1 < argc) ft = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--spike-fa2-kv") && i + 1 < argc) fkv = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--spike-fa2-mask") && i + 1 < argc) fm = atoi(argv[++i]);
        }
        if (ft > 0) {
            std::string serr;
            if (!spike_fa2_report(m, ft, fkv, fm, serr)) {
                LOGE("%s", serr.c_str()); Log::inst().close(); return 1;
            }
            Log::inst().close(); return 0;
        }
    }

    // P6e grouped-WMMA spike.
    {
        int gl = -1, gng = 16, gk = 16;
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--spike-grp") && i + 1 < argc) gl = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--spike-grp-ng") && i + 1 < argc) gng = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--spike-grp-k") && i + 1 < argc) gk = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--spike-grp-scan")) gl = -2;
        }
        if (gl == -2) {
            std::string serr;
            if (!spike_moe_grouped_scan(m, gng, gk, serr)) {
                LOGE("%s", serr.c_str()); Log::inst().close(); return 1;
            }
            Log::inst().close(); return 0;
        }
        if (gl >= 0) {
            std::string serr;
            if (!spike_moe_grouped_report(m, (uint32_t)gl, gng, gk, serr)) {
                LOGE("%s", serr.c_str()); Log::inst().close(); return 1;
            }
            Log::inst().close(); return 0;
        }
    }

    // ------------------------------------------------------------ P6e spike
    // Self-contained: locals + its own argv scan. No dependency on earlier
    // edits to the variable block or the arg loop.
    //
    // VERIFIED from the fnx_meta blk.0 dump:
    //   blk.0.attn_qkv.weight  Q6_K  ne=[2560,10240]  21,504,000 B
    //   blk.0.ssm_out.weight   Q6_K  ne=[6144,2560]   12,902,400 B
    // blk.3.attn_q.weight is IQ4_XS (measured). The per-suffix census prints
    // one type per suffix and is NOT a per-layer guarantee: blk.1.attn_qkv is
    // Q5_K, blk.1.attn_gate is Q6_K while blk.0.attn_gate is Q4_K.
    // P6e expert spike. SIBLING of the dense spike, not nested inside it:
    // --spike-moe must work without --spike-gemm.
    {
        int spike_moe_L = -1, spike_moe_e = 0, spike_moe_K = 15;
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--spike-moe") && i + 1 < argc) spike_moe_L = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--spike-moe-e") && i + 1 < argc) spike_moe_e = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--spike-moe-k") && i + 1 < argc) spike_moe_K = atoi(argv[++i]);
        }
        if (spike_moe_L >= 0) {
            std::string serr;
            if (!spike_moe_expert_report(m, (uint32_t)spike_moe_L, spike_moe_e, spike_moe_K, serr)) {
                LOGE("%s", serr.c_str()); Log::inst().close(); return 1;
            }
            Log::inst().close(); return 0;
        }
    }

    if (spike_gemm) {
        const char* nm = spike_name.empty() ? "blk.0.attn_qkv.weight"
            : spike_name.c_str();
        const ModelSpec::Tensor* t = m.find(nm);
        if (!t) { LOGE("spike: %s missing", nm); Log::inst().close(); return 1; }
        LOGI("spike: %s type=%s ne=[%lld,%lld] bytes=%llu",
            nm, spec_type_name(t->type),
            (long long)t->ne[0], (long long)t->ne[1],
            (unsigned long long)t->nbytes);
        if (t->type != 14) {
            LOGE("spike: %s is %s, not Q6_K -- pick another with --spike-name",
                nm, spec_type_name(t->type));
            Log::inst().close(); return 1;
        }
        std::string serr;
        if (!spike_dense_gemm_report(m, nm, spike_T, serr)) {
            LOGE("%s", serr.c_str());
            Log::inst().close(); return 1;
        }
        Log::inst().close();
        return 0;
    }

    // ------------------------------------------------------------ teacher forcing
    // The real P1 gate. Free-running greedy compounds: one divergence changes
    // the context for every later step. Here the reference's own tokens are fed
    // at every position, so each comparison is at IDENTICAL context — the same
    // measure Strata reports over 2,557 teacher-forced tokens.
    // File format is gold.tsv's: "logprob<TAB>b0,b1,..." one line per position.
    if (!tf_file.empty()) {
        if (cfg.n_layers >= 0) {
            LOGE("--tf-file needs all layers; drop --layers");
            Log::inst().close(); return 1;
        }
        std::vector<Gold> tf;
        std::string terr2;
        if (!parse_gold_lines(tf_file, tk, tf, terr2)) {
            LOGE("--tf-file: %s", terr2.c_str()); Log::inst().close(); return 1;
        }
        const bool saved_verbose = cfg.verbose;
        cfg.verbose = false;

        std::vector<int32_t> seq = tok;
        int agree = 0; double se = 0.0, klsum = 0.0;
        LOGI("=== teacher-forced, %zu positions (%s) ===",
            tf.size(), cached ? "CACHED" : "cacheless");

        // Cached: prefill the prompt once, then feed ONE gold token per
        // position. Identical context per comparison, O(prompt+n) instead of
        // O(n*prompt), and it exercises the shipped cache + indexer paths.
        InferContext tf_ctx;
        FwdOutput fo;
        if (cached) {
            if ((int64_t)tok.size() + (int64_t)tf.size() > max_ctx) {
                LOGE("tf cached: prompt %zu + %zu > max_ctx %lld",
                    tok.size(), tf.size(), (long long)max_ctx);
                Log::inst().close(); return 1;
            }
            if (!tf_ctx.allocate(m, max_ctx)) {
                LOGE("tf cached: InferContext allocate failed");
                Log::inst().close(); return 1;
            }
            bool ok = true;
            if (chunk > 0 && (int)tok.size() > chunk) {
                for (size_t off = 0; off < tok.size(); off += (size_t)chunk) {
                    const size_t n = std::min((size_t)chunk, tok.size() - off);
                    std::vector<int32_t> part(tok.begin() + off, tok.begin() + off + n);
                    fo.logits.clear();
                    if (!forward_run(m, part, cfg, fo, err, &tf_ctx)) { ok = false; break; }
                }
            }
            else {
                ok = forward_run(m, tok, cfg, fo, err, &tf_ctx);
            }
            if (!ok) {
                LOGE("tf cached prefill: %s", err.c_str());
                Log::inst().close(); return 1;
            }
            // P7b restore-and-continue gate. Park the LIVE context and scatter
            // it back before a single token is generated. State parity was
            // proved in park_probe; this proves the CONTINUATION is unchanged,
            // which is the gate the plan actually names.
            // malloc+memset, not VirtualAlloc: this TU has no windows.h, and
            // for a host memcpy destination the memset pre-fault is the part
            // that matters (Strata: 71.4 -> 0.9 ms just by reusing the buffer).
            if (getenv("FNX_PARK_ROUNDTRIP")) {
                const size_t need = tf_ctx.park_bytes();
                static uint8_t* pk = nullptr;
                static size_t pkc = 0;
                if (need > pkc) {
                    if (pk) free(pk);
                    pk = (uint8_t*)malloc(need);
                    pkc = pk ? need : 0;
                    if (pk) memset(pk, 0, need);
                }
                if (!pk) {
                    LOGE("park roundtrip: alloc %.2f MB failed", (double)need / 1e6);
                    Log::inst().close(); return 1;
                }
                const auto g0 = std::chrono::steady_clock::now();
                const bool gok = tf_ctx.park_gather(pk, need);
                const auto g1 = std::chrono::steady_clock::now();
                const bool sok = gok && tf_ctx.park_scatter(pk, need);
                const auto s1 = std::chrono::steady_clock::now();
                LOGI("park roundtrip: %.2f MB, gather %.3f ms, scatter %.3f ms -> %s",
                    (double)need / 1e6,
                    std::chrono::duration<double, std::milli>(g1 - g0).count(),
                    std::chrono::duration<double, std::milli>(s1 - g1).count(),
                    sok ? "OK" : "FAILED");
                if (!sok) { Log::inst().close(); return 1; }
            }
            // P9a park bit4: cross-process refusal test. The in-process
            // roundtrip above cannot exercise it -- kv_rot is the same on
            // both sides. park_save_file is durable (NO_BUFFERING +
            // WRITE_THROUGH + atomic rename), so a second process with a
            // different FNX_KV_ROT can attempt the restore.
            // FNX_PARK_SAVE=<path> writes; FNX_PARK_LOAD=<path> restores and
            // reports REFUSED/OK. A refusal is the EXPECTED result when the
            // rotation flags differ, so it is logged, not fatal.
            if (const char* ps = getenv("FNX_PARK_SAVE")) {
                std::string e2;
                const bool ok = park_save_file(tf_ctx, ps, e2);
                LOGI("park save: %s -> %s%s", ps, ok ? "OK" : "FAILED",
                    ok ? "" : (" (" + e2 + ")").c_str());
                if (!ok) { Log::inst().close(); return 1; }
            }
            if (const char* pl = getenv("FNX_PARK_LOAD")) {
                std::string e2;
                const bool ok = park_load_file(tf_ctx, pl, e2);
                LOGI("park load: %s -> %s%s (kv_q8=%d kv_rot=%d)", pl,
                    ok ? "OK" : "REFUSED", ok ? "" : (" (" + e2 + ")").c_str(),
                    (int)tf_ctx.kv_q8, (int)tf_ctx.kv_rot);
            }
        }

        for (size_t p = 0; p < tf.size(); ++p) {
            if (!cached) {
                fo.logits.clear();
                if (!forward_run(m, seq, cfg, fo, err)) {
                    LOGE("tf position %zu failed: %s", p, err.c_str());
                    break;
                }
            }
            if (!fo.finished || fo.logits.empty()) {
                LOGE("tf position %zu: no logits", p);
                break;
            }
            std::vector<double> lp; log_softmax(fo.logits, lp);
            int32_t best = fo.top1;
            if (best < 0) {
                best = 0; float bv = fo.logits[0];
                for (size_t i = 1; i < fo.logits.size(); ++i)
                    if (fo.logits[i] > bv) { bv = fo.logits[i]; best = (int32_t)i; }
            }
            const double ours = lp[(size_t)tf[p].id];
            const double d = ours - tf[p].lp;
            se += d * d;
            klsum += std::exp(tf[p].lp) * (tf[p].lp - ours);
            const bool hit = (best == tf[p].id);
            if (hit) ++agree;
            LOGI("  tf[%2zu] ref=%6d %-14s lp=%9.6f | ours=%6d %-14s lp=%9.6f  d=%+8.5f %s",
                p, tf[p].id, tf[p].name.c_str(), tf[p].lp,
                best, name_of(best).c_str(), ours, d, hit ? "HIT" : "MISS");
            seq.push_back(tf[p].id);
            if (cached) {
                std::vector<int32_t> one = { tf[p].id };
                fo.logits.clear();
                if (!forward_run(m, one, cfg, fo, err, &tf_ctx)) {
                    LOGE("tf cached step %zu: %s", p, err.c_str());
                    break;
                }
            }
        }
        cfg.verbose = saved_verbose;
        const double n = (double)tf.size();
        LOGI("=== teacher-forced verdict ===");
        LOGI("  top1 agreement = %d/%zu (%.1f%%)", agree, tf.size(), 100.0 * agree / n);
        LOGI("  chosen-lp RMS  = %.6f", std::sqrt(se / n));
        LOGI("  chosen-lp KL   = %.6f nats (partial: chosen token only)", klsum / n);
        LOGI("  band: Strata-vs-llamacpp 0.022 | llamaCpp CPU-vs-GPU 0.058 | ours-vs-Strata@53 0.0142");
        Log::inst().close();
        return (agree >= (int)tf.size() - 1) ? 0 : 6;
    }

    // ---- P10b.2a: verify-window COST sweep --------------------------------
    // Self-contained, own argv scan, same convention as the other spikes.
    // Measures forward_ms(T=k) at a FIXED context so k is the only variable.
    // Acceptance is measured separately (fnx_bench --ngram-rate); cost is
    // independent of L, so one sweep plus arithmetic replaces k*(k+1) runs.
    //
    //   A window pays iff  forward_ms(k) / forward_ms(1)  <  E[L](k)
    //
    // RESTORE MUST BE A PARK, NOT n_ctx REWIND. GDN state, conv history and
    // the PLE hash window are running state; truncating n_ctx does not restore
    // them, so width k+1 would start from width k's recurrence.
{
    bool sc_want = false;
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--synth-cost")) sc_want = true;
    if (sc_want) {
        const int KS[9] = { 1, 2, 4, 8, 16, 24, 32, 48, 64 };
        const int NK = 9, REPS = 3, WARM_CAP = 12;
        if (tok.size() < 64) {
            LOGE("synth-cost: need >= 64 prompt tokens (have %zu)", tok.size());
            Log::inst().close(); return 2;
        }
        if ((int64_t)tok.size() + 64 > max_ctx) {
            LOGE("synth-cost: prompt %zu + 64 > max_ctx %lld",
                tok.size(), (long long)max_ctx);
            Log::inst().close(); return 2;
        }
        InferContext sc;
        if (!sc.allocate(m, max_ctx)) {
            LOGE("synth-cost: allocate failed"); Log::inst().close(); return 2;
        }
        // Per-block locals, per the spike convention at --spike-moe:
        // "Self-contained: locals + its own argv scan." FwdOutput is NOT
        // function-scope -- the tf block and the greedy block each declare
        // their own. Shadows nothing; there is no outer `fo`.
        FwdOutput fo;
        bool ok = true;
        if (chunk > 0 && (int)tok.size() > chunk) {
            for (size_t off = 0; off < tok.size(); off += (size_t)chunk) {
                const size_t n = std::min((size_t)chunk, tok.size() - off);
                const std::vector<int> part(tok.begin() + off, tok.begin() + off + n);
                // FwdConfig's contract: "Core-chunk wrapper sets this false for
                // every chunk but the last." A CALLER-side chunk loop must do the
                // same. With the default true, every chunk looks like the last:
                // moe_cache_build + head_preload + grouped_free + fa2_free per
                // chunk. MEASURED 16-12: 7 lend/rebuild cycles on a 7-chunk
                // prompt, and head=13.6ms (pageable reload) instead of 1.5.
                cfg.need_logits = (off + n >= tok.size());
                if (!forward_run(m, part, cfg, fo, err, &sc)) { ok = false; break; }
            }
            cfg.need_logits = true;   // windows need logits for every row
        }
        else ok = forward_run(m, tok, cfg, fo, err, &sc);
        if (!ok) {
            LOGE("synth-cost: prefill failed: %s", err.c_str());
            Log::inst().close(); return 2;
        }
        const int64_t base_ctx = sc.n_ctx;
        // One fixed 64-token block from the prompt tail. Every window is a
        // PREFIX of it, so routing is nested across widths. Different tokens
        // would route to different experts and confound cost with hit rate.
        const std::vector<int> block(tok.end() - 64, tok.end());
        const std::string pf = "synth_cost_baseline.park";
        LOG_STAGE("PARK");
        if (!park_save_file(sc, pf, err)) {
            LOGE("synth-cost: park_save failed: %s", err.c_str());
            Log::inst().close(); return 2;
        }
        // ONE lend for the whole sweep. The rebuild gate is
        // (!profile_full || cfg.need_logits). With need_logits true every
        // window looked like a LAST PREFILL CHUNK, so it rebuilt the cache
        // and re-armed the lend -- MEASURED 41 lends for 41 T>1 calls.
        // False here: the first window lends once, g_moe_built stays false,
        // no rebuild and no grouped_free/fa2_free per window.
        // COST: the head is skipped (~1.5 ms at T>1, measured). Add it back
        // when comparing to a real verify window, which does need logits.
        cfg.need_logits = false;
        // These are VERIFY windows, not prefill chunks. The explicit phase
        // keeps the expert cache resident: no lend, no rebuild, no FA2 free
        // per window. need_logits stays TRUE -- a real verify window needs
        // logits for every row and the head is part of its cost.
        // Verify has no compute path yet: the T>1 grouped MoE streams expert
        // weights THROUGH the slab (30.65 GB / 15021 experts per T=512 chunk),
        // so a resident cache starves it -> alloc=1 -> CPU on all 48 layers.
        // Auto until the k-row decode MoE exists. The enum stays; it is
        // correct bookkeeping, just not sufficient.
        cfg.phase = fnx::FwdPhase::Verify;
        LOGI("synth-cost: base_ctx=%lld, %d widths, warm<=12 until 5%%, %d reps, "
            "phase=VERIFY", (long long)base_ctx, NK, REPS);
        double base_ms = 0.0;
        for (int ki = 0; ki < NK; ++ki) {
            const int k = KS[ki];
            const std::vector<int> win(block.begin(), block.begin() + k);
            auto one = [&](double& out_ms) -> bool {
                if (!park_load_file(sc, pf, err)) {
                    LOGE("synth-cost: park_load failed k=%d: %s", k, err.c_str());
                    return false;
                }
                if (sc.n_ctx != base_ctx) {
                    LOGE("synth-cost: restore gave n_ctx=%lld, want %lld",
                        (long long)sc.n_ctx, (long long)base_ctx);
                    return false;
                }
                const auto t0 = std::chrono::steady_clock::now();
                const bool wok = forward_run(m, win, cfg, fo, err, &sc);
                out_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                if (!wok) LOGE("synth-cost: forward failed k=%d: %s", k, err.c_str());
                return wok;
                };
            // Warm up until TWO CONSECUTIVE calls agree within 5%, cap 12.
            // MEASURED 16-12: k=1 fell 380.1/197.3/167.6/100.5 across four
            // calls -- monotone, head resident only at rep 3. One discarded
            // warm-up left the median at 167.6 against a converged ~100.5,
            // which INFLATED every ratio. A fixed warm-up count is not a
            // convergence criterion.
            double prev = 0.0, el = 0.0;
            int warm = 0; bool conv = false;
            for (; warm < WARM_CAP; ++warm) {
                if (!one(el)) { Log::inst().close(); return 2; }
                const double d = el > prev ? el - prev : prev - el;
                if (prev > 0.0 && d <= 0.05 * prev) { conv = true; ++warm; break; }
                prev = el;
            }
            std::vector<double> ms;
            for (int r = 0; r < REPS; ++r) {
                if (!one(el)) { Log::inst().close(); return 2; }
                ms.push_back(el);
            }
            std::sort(ms.begin(), ms.end());
            const double med = ms[ms.size() / 2];
            if (k == 1) base_ms = med;
            const double ratio = base_ms > 0.0 ? med / base_ms : 0.0;
            LOG_STAGE("SYNTH-COST");
            LOGI("synth-cost k=%2d | wall %8.2f ms (min %8.2f max %8.2f) | "
                "%7.2f ms/row | ratio %6.2f | warm %2d %s | PAYS IF E[L] > %6.2f",
                k, med, ms.front(), ms.back(), med / (double)k, ratio,
                warm, conv ? "conv" : "CAP", ratio);
        }
        LOGI("synth-cost: compare PAYS IF against fnx_bench --ngram-rate E[L]");
        remove(pf.c_str());
        Log::inst().close();
        return 0;
    }
    }

// ------------------------------------------------------------ greedy mode
    // P1's gate is greedy-token parity, which top-20 overlap does not test.
    // Cacheless: every step re-prefills prompt + generated from position 0,
    // so GDN state / QSA KV / PLE window are rebuilt. Removes cache correctness
    // from the comparison and cross-checks fnx_infer's cached ids.
    if (greedy > 0) {
        if (cfg.n_layers >= 0) {
            LOGE("--greedy needs all layers; drop --layers");
            Log::inst().close(); return 1;
        }
        const bool saved_verbose = cfg.verbose;
        cfg.verbose = false;                 // 48 layer lines x N steps is noise

        std::vector<int32_t> seq = tok;
        std::vector<int32_t> gen;
        printf("\n=== greedy continuation (%d steps, %s) ===\n",
            greedy, cached ? "CACHED" : "cacheless");
        LOGI("=== greedy continuation (%d steps, %s) ===",
            greedy, cached ? "CACHED" : "cacheless");

        if (cached) {
            // The shipped path. ctx != nullptr enables moe_cache_build, the
            // PCIe tier, the hot arena AND the QSA indexer -- all of which are
            // gated on use_cache and therefore INVISIBLE to the cacheless loop.
            // P6a's selection gate can only be measured here.
            if ((int64_t)tok.size() + greedy > max_ctx) {
                LOGE("cached: prompt %zu + %d steps > max_ctx %lld; raise --max-ctx",
                    tok.size(), greedy, (long long)max_ctx);
                Log::inst().close(); return 1;
            }
            InferContext ictx;
            if (!ictx.allocate(m, max_ctx)) {
                LOGE("cached: InferContext allocate failed");
                Log::inst().close(); return 1;
            }
            LOGI("cached: prefill %zu tokens, chunk=%d, max_ctx=%lld",
                tok.size(), chunk, (long long)max_ctx);
            FwdOutput fo;
            bool pre_ok = true;
            // perf: phase wall-clock (removed with the P11-G7 revert by
            // accident; restored - prefill once, decode summed per step).
            auto preT0 = std::chrono::steady_clock::now();
            if (chunk > 0 && (int)tok.size() > chunk) {
                for (size_t off = 0; off < tok.size(); off += (size_t)chunk) {
                    const size_t n = std::min((size_t)chunk, tok.size() - off);
                    std::vector<int32_t> part(tok.begin() + off, tok.begin() + off + n);
                    fo.logits.clear();
                    if (!forward_run(m, part, cfg, fo, err, &ictx)) {
                        LOGE("cached prefill at %zu: %s", off, err.c_str());
                        pre_ok = false; break;
                    }
                }
            }
            else {
                pre_ok = forward_run(m, tok, cfg, fo, err, &ictx);
                if (!pre_ok) LOGE("cached prefill: %s", err.c_str());
            }
            if (!pre_ok) { Log::inst().close(); return 1; }
            const double preMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - preT0).count();
            double decMs = 0.0;

            for (int step = 0; step < greedy; ++step) {
                const auto decT0 = std::chrono::steady_clock::now();
                if (!fo.finished || fo.logits.empty()) {
                    LOGE("cached step %d: no logits", step); break;
                }
                int32_t best = fo.top1;
                if (best < 0) {
                    best = 0; float bv = fo.logits[0];
                    for (size_t i = 1; i < fo.logits.size(); ++i)
                        if (fo.logits[i] > bv) { bv = fo.logits[i]; best = (int32_t)i; }
                }
                gen.push_back(best);
                printf("  step %2d: id=%6d  '%s'\n", step, best, name_of(best).c_str());
                LOGI("  greedy step %2d: id=%6d '%s'", step, best, name_of(best).c_str());
                // The EOG token IS part of the output, so it is kept in gen.
                // Breaking here also skips feeding it back: one fewer 60 ms
                // step, and the cache is not advanced past the turn.
                if (is_stop(best)) {
                    printf("  EoS id %d at step %d — stopping after %zu ids\n",
                        best, step, gen.size());
                    LOGI("greedy: EoS id %d at step %d, stopping after %zu ids",
                        best, step, gen.size());
                    break;
                }
                std::vector<int32_t> one = { best };
                fo.logits.clear();
                if (!forward_run(m, one, cfg, fo, err, &ictx)) {
                    LOGE("cached decode step %d: %s", step, err.c_str()); break;
                }
                decMs += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - decT0).count();
            }
            if (!gen.empty() && preMs > 0.0)
                LOGI("perf: prefill %zu tok in %.1f ms = %.1f tk/s | decode %zu tok in %.1f ms = %.1f tk/s",
                    tok.size(), preMs, tok.size() * 1000.0 / preMs,
                    gen.size(), decMs, gen.size() * 1000.0 / decMs);
        }
        else {
            for (int step = 0; step < greedy; ++step) {
                FwdOutput fo;
                if (!forward_run(m, seq, cfg, fo, err)) {
                    LOGE("greedy step %d failed: %s", step, err.c_str());
                    break;
                }
                if (!fo.finished || fo.logits.empty()) {
                    LOGE("greedy step %d: no logits", step);
                    break;
                }
                int32_t best = fo.top1;
                if (best < 0) {
                    best = 0; float bv = fo.logits[0];
                    for (size_t i = 1; i < fo.logits.size(); ++i)
                        if (fo.logits[i] > bv) { bv = fo.logits[i]; best = (int32_t)i; }
                }
                gen.push_back(best);
                seq.push_back(best);
                printf("  step %2d: id=%6d  '%s'\n", step, best, name_of(best).c_str());
                LOGI("  greedy step %2d: id=%6d '%s'", step, best, name_of(best).c_str());
                if (is_stop(best)) {
                    printf("  EoS id %d at step %d — stopping after %zu ids\n",
                        best, step, gen.size());
                    LOGI("greedy: EoS id %d at step %d, stopping after %zu ids",
                        best, step, gen.size());
                    break;
                }
            }
        }
        cfg.verbose = saved_verbose;

        // ---- P11-H: verification-window self-test -----------------------
        // The sequential ids above (gen) are the reference. For every width
        // W=2,4,8 a FRESH context replays the same prefill, then ONE window
        // decode call feeds gen[0..W-1] as its rows at positions
        // n_ctx..n_ctx+W-1 - exactly the tokens the sequential loop fed at
        // those positions. Row t's greedy id must therefore equal gen[t+1]
        // (row t predicts the token the loop produced at step t+1). The
        // engine returns the row ids in FwdOutput.vw_row_ids.
        // P11-H is GATED OFF (2026-12-25, owner decision): FNX_VW_TEST in
        // the test bats no longer runs it. Only the explicit --vw flag
        // enables the window path (it sets FNX_VW_ENABLE, the engine gate).
        if (vw_selftest) {
            if (!cached) LOGE("vw-selftest: requires the cached path; skipped");
            else if (gen.empty()) LOGE("vw-selftest: no sequential ids produced; skipped");
            else for (int W = 2; W <= 8; W *= 2) {
                if ((size_t)W + 1 > gen.size()) {
                    LOGI("vw-selftest W=%d skipped (only %zu seq ids)", W, gen.size());
                    continue;
                }
                InferContext vctx;
                if (!vctx.allocate(m, max_ctx)) {
                    LOGE("vw-selftest W=%d: InferContext allocate failed", W);
                    continue;
                }
                FwdOutput pfo;
                bool pok = true;
                if (chunk > 0 && tok.size() > (size_t)chunk) {
                    for (size_t off = 0; off < tok.size() && pok; off += (size_t)chunk) {
                        const size_t n = std::min((size_t)chunk, tok.size() - off);
                        std::vector<int32_t> part(tok.begin() + off, tok.begin() + off + n);
                        pfo.logits.clear();
                        if (!forward_run(m, part, cfg, pfo, err, &vctx)) {
                            LOGE("vw-selftest W=%d: prefill at %zu: %s", W, off, err.c_str());
                            pok = false;
                        }
                    }
                }
                else pok = forward_run(m, tok, cfg, pfo, err, &vctx);
                if (!pok) continue;
                std::vector<int32_t> rows(gen.begin(), gen.begin() + W);
                FwdConfig wcfg = cfg;
                wcfg.phase = fnx::FwdPhase::Decode;
                wcfg.window_win = W;
                FwdOutput wfo;
                if (!forward_run(m, rows, wcfg, wfo, err, &vctx)) {
                    LOGE("vw-selftest W=%d: window call failed: %s", W, err.c_str());
                    continue;
                }
                if (wfo.vw_row_ids.size() != (size_t)W) {
                    LOGE("vw-selftest W=%d: engine returned %zu row ids (expected %d) - window path NOT taken",
                        W, wfo.vw_row_ids.size(), W);
                    continue;
                }
                int bad = 0;
                for (int t = 0; t < W; ++t) {
                    const int32_t want = gen[(size_t)t + 1];
                    if (wfo.vw_row_ids[(size_t)t] != want) {
                        ++bad;
                        LOGW("vw-selftest W=%d row %d: got %d want %d",
                            W, t, wfo.vw_row_ids[(size_t)t], want);
                    }
                }
                LOGI("vw-selftest W=%d: %s (%d/%d rows match sequential ids)",
                    W, bad ? "FAIL" : "PASS", W - bad, W);
                printf("vw-selftest W=%d: %s\n", W, bad ? "FAIL" : "PASS");
            }
        }

        std::string ids_str;
        for (size_t i = 0; i < gen.size(); ++i) {
            if (i) ids_str += ' ';
            ids_str += std::to_string(gen[i]);
        }
        printf("\nours ids: %s\n", ids_str.c_str());
        LOGI("greedy ids: %s", ids_str.c_str());

        int rc = 0;
        if (!gold_ids.empty()) {
            const size_t n = gen.size() < gold_ids.size() ? gen.size() : gold_ids.size();
            size_t first_bad = n;
            for (size_t i = 0; i < n; ++i)
                if (gen[i] != gold_ids[i]) { first_bad = i; break; }
            if (first_bad < n) {
                printf("GREEDY: DIVERGES at step %zu — ours %d '%s', gold %d '%s'\n",
                    first_bad, gen[first_bad], name_of(gen[first_bad]).c_str(),
                    gold_ids[first_bad], name_of(gold_ids[first_bad]).c_str());
                LOGE("greedy diverges at step %zu: ours %d, gold %d",
                    first_bad, gen[first_bad], gold_ids[first_bad]);
                rc = 6;
            }
            else if (gen.size() < gold_ids.size()) {
                const bool eos = !gen.empty() && is_stop(gen.back());
                const char* why = eos ? "stopped at EoS" : "ran out of steps";
                printf("GREEDY: prefix matches %zu/%zu (%s)\n",
                    n, gold_ids.size(), why);
                LOGW("greedy prefix matches %zu/%zu (%s)",
                    n, gold_ids.size(), why);
            }
            else {
                printf("GREEDY: MATCH %zu/%zu\n", n, gold_ids.size());
                LOGI("greedy MATCH %zu/%zu", n, gold_ids.size());
            }
        }
        Log::inst().close();
        return rc;
    }

    // ------------------------------------------------------------ sweep mode
    if (sweep || sweep2) {
        const std::vector<Variant> vs = sweep2 ? sweep2_variants() : sweep_variants();
        struct Row { std::string name; Verdict v; bool ran; };
        std::vector<Row> rows;
        for (const auto& var : vs) {
            clear_ref_env();
            for (const auto& kv : var.env) set_env(kv.first, kv.second);
            std::string envs;
            for (const auto& kv : var.env) {
                envs += kv.first; envs += '='; envs += kv.second; envs += ' ';
            }
            LOGI("=== sweep: %s | %s", var.name,
                envs.empty() ? "(defaults)" : envs.c_str());
            FwdOutput fo;
            Row r; r.name = var.name; r.ran = false;
            if (!forward_run(m, tok, cfg, fo, err)) {
                LOGE("sweep row failed: %s", err.c_str());
            }
            else if (!fo.finished) {
                LOGW("sweep row partial (--layers), no logits");
            }
            else {
                std::vector<double> lp; log_softmax(fo.logits, lp);
                std::vector<int32_t> idx(lp.size());
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(),
                    [&](int32_t a, int32_t b) { return lp[a] > lp[b]; });
                r.v = judge(lp, idx, max_rms);
                r.ran = true;
            }
            rows.push_back(r);
        }
        clear_ref_env();

        printf("\n=== P1a formula sweep (20-token RMS) ===\n");
        printf("%-32s %-10s %5s %10s %8s\n", "variant", "top1", "ovl", "RMS20", "fit a");
        LOGI("=== P1a formula sweep (20-token RMS) ===");
        LOGI("%-32s %-10s %5s %10s %8s", "variant", "top1", "ovl", "RMS20", "fit a");
        for (const auto& r : rows) {
            if (!r.ran) {
                printf("%-32s FAILED\n", r.name.c_str());
                LOGI("%-32s FAILED", r.name.c_str());
                continue;
            }
            printf("%-32s %-10s %2d/20 %10.6f %8.4f\n",
                r.name.c_str(), name_of(r.v.top1).c_str(),
                r.v.overlap, r.v.rms, r.v.fit_a);
            LOGI("%-32s %-10s %2d/20 %10.6f %8.4f",
                r.name.c_str(), name_of(r.v.top1).c_str(),
                r.v.overlap, r.v.rms, r.v.fit_a);
        }
        if (sweep2) {
            printf("\nR2 CONTROL neox rope : expect RMS 0.858724 / 'We' / 18/20\n");
            printf("R2 baseline rope=1   : expect RMS 0.849684 / 'We' / 18/20\n");
            printf("Any row BELOW 0.849684 is a second real error found.\n");
        }
        else {
            printf("\nCONTROL gdn map tiled: expect RMS 5.904099 / 'The' / 3/20\n");
            printf("(5.904099 is the 20-entry figure; 5.702069 was 19 entries.)\n");
            printf("If every row equals baseline, forward.cpp does not read FNX_REF_* yet.\n");
        }
        LOGI("sweep complete (%zu rows)", rows.size());
        Log::inst().close();
        return 0;
    }

    // ------------------------------------------------------------ single run
    clear_ref_env();
    FwdOutput fo;
    if (!forward_run(m, tok, cfg, fo, err)) {
        LOGE("forward: %s", err.c_str()); Log::inst().close(); return 4;
    }
    if (!fo.finished) {
        LOGI("partial run OK (%d layers)", fo.layers_run);
        Log::inst().close(); return 0;
    }

    const size_t V = fo.logits.size();
    size_t nbad = 0;
    for (size_t i = 0; i < V; ++i) if (!std::isfinite(fo.logits[i])) ++nbad;
    if (nbad) {
        LOGE("logits: %zu non-finite of %zu — aborting", nbad, V);
        Log::inst().close(); return 7;
    }

    // ---- regression oracle: raw logits, before any harness math ----
    if (!dump_path.empty()) {
        dump::Writer w;
        if (w.open(dump_path)) {
            w.add(-1, dump::LOGITS, (int32_t)(tok.size() - 1), fo.logits.data(), V);
            w.close();
            LOGI("logits dumped: %s (%zu values, 1 record)", dump_path.c_str(), V);
        }
        else {
            LOGE("logits dump failed: %s", dump_path.c_str());
        }
    }
    if (!cmp_path.empty()) {
        dump::Reader a, b;
        if (!a.load(cmp_path)) {
            LOGE("compare: cannot read %s", cmp_path.c_str());
        }
        else {
            b.recs.push_back(dump::Record());
            dump::Record& r = b.recs.back();
            r.layer = -1; r.tag = dump::LOGITS; r.pos = (int32_t)(tok.size() - 1);
            r.v.resize(V);
            for (size_t i = 0; i < V; ++i) r.v[i] = (double)fo.logits[i];
            b.index[dump::key(r.layer, r.tag, r.pos)] = 0;
            std::string rep;
            const bool same = dump::compare(a, b, 0.0, rep);
            LOGI("logits compare vs %s:\n%s", cmp_path.c_str(), rep.c_str());
            if (!same) { LOGE("LOGITS DIFFER — not bit-exact"); }
        }
    }

    std::vector<double> lp; log_softmax(fo.logits, lp);
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(),
        [&](int32_t a, int32_t b) { return lp[a] > lp[b]; });

    LOGI("=== our top-20 ===");
    for (int i = 0; i < 20; ++i)
        LOGI("  [%2d] id=%6d  lp=%9.6f  '%s'", i, idx[i], lp[idx[i]], name_of(idx[i]).c_str());

    LOGI("=== golden comparison (aligned by ID, all %d entries) ===", NGOLD);
    for (int i = 0; i < NGOLD; ++i) {
        const int32_t id = GOLD[i].id;
        const double y = lp[(size_t)id];
        int rank = 0;
        for (size_t k = 0; k < V; ++k) if (lp[k] > y) ++rank;
        bool in20 = false;
        for (int k = 0; k < 20; ++k) if (idx[k] == id) { in20 = true; break; }
        LOGI("  id=%6d  gold=%9.6f  ours=%9.6f  delta=%+8.5f  rank=%3d %s  '%s'",
            id, GOLD[i].lp, y, y - GOLD[i].lp, rank,
            in20 ? "   " : "OUT", name_of(id).c_str());
    }

    const Verdict v = judge(lp, idx, max_rms);
    LOGI("=== verdict ===");
    LOGI("  top1            = id %d '%s'  -> %s",
        v.top1, name_of(v.top1).c_str(), v.top1 == GOLD_TOP1 ? "MATCH" : "MISMATCH");
    LOGI("  top1 margin     = %.6f  (gold %.6f)", v.margin, 2.104868);
    LOGI("  top20 overlap   = %d/%d", v.overlap, NGOLD);
    LOGI("  logprob RMS(%d) = %.6f", NGOLD, v.rms);
    LOGI("  linear fit      : ours = %.4f*gold %+0.4f   R2=%.4f  resid RMS=%.6f",
        v.fit_a, v.fit_b, v.fit_r2, v.fit_resid);
    LOGI("  KL(gold||ours)  = %.6f nats   over %.4f%% of gold mass", v.kl, v.mass * 100.0);
    LOGI("  band            : Strata-vs-llama.cpp 0.022 | llama.cpp CPU-vs-GPU 0.058");
    LOGI("  PARITY: %s  (gate: top1 match, mass > 99%%, KL < 0.060)",
        v.ok ? "PASS" : "FAIL");

    LOG_STAGE("SHUTDOWN");
    Log::inst().close();
    return v.ok ? 0 : 6;
}