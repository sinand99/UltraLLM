#pragma once
// ============================================================================
// fnx_refmath.h — P1a
//
// Authoritative double-precision reference for the GLUE math around the GEMVs.
// The GEMVs themselves are validated (unit spikes exact, rel_rms ~1.3e-7);
// what is suspect is the scaling / gating / indexing / layout around them.
//
// Header-only. No ModelSpec, no CUDA, no Win32, no intrinsics.
// Nothing here is on the hot path. It exists so the fast path can be A/B'd
// against ONE explicit alternative at a time, selected by environment.
//
// If you mix this into a /fp:fast TU, compile this TU with /fp:precise.
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace fnx {
namespace ref {

// ---------------------------------------------------------------- scalar math
inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu(double x)    { return x * sigmoid(x); }
inline double softplus(double x) {
    return x > 20.0 ? x : std::log1p(std::exp(x));
}

inline void rms_norm(const double* x, double* y, int n, double eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const double sc = 1.0 / std::sqrt(ss / (double)n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * sc;
}

inline void l2_norm(const double* x, double* y, int n, double eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const double sc = 1.0 / std::sqrt(ss + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * sc;
}

// --------------------------------------------------------------------- variants
// Where the 1/hc factor sits on the low-rank path.
// Fast path today: ScaleThenSilu.
enum class HcLowAct : int {
    ScaleThenSilu = 0,   // silu(down / hc)
    SiluThenScale = 1,   // silu(down) / hc
    SiluOnly      = 2    // silu(down)
};

// How the read gate combines the streams. Fast path today: MeanOfGated.
enum class HcRead : int {
    MeanOfGated        = 0,  // (1/hc) * sum_h xn_h * sigmoid(up_h)
    SumOfGated         = 1,  //          sum_h xn_h * sigmoid(up_h)
    MeanXnTimesMeanGate= 2   // mean(xn) * mean(sigmoid(up))
};

// The write (combine) weight. Fast path today: TwoSigInvHc.
enum class HcWrite : int {
    TwoSigInvHc  = 0,   // 2 * sigmoid(inj / hc)
    TwoSig       = 1,   // 2 * sigmoid(inj)
    SigInvHc     = 2,   //     sigmoid(inj / hc)
    TwoSiluInvHc = 3    // 2 * silu(inj / hc)
};

// PLE gate: dot scale, then shape. Fast path today: InvSqrtE + SignedSqrtFloor.
enum class PleScale : int { InvSqrtE = 0, None = 1, InvSqrtHE = 2, InvE = 3 };
enum class PleShape : int {
    SignedSqrtFloor   = 0,   // sigmoid(sign(s) * sqrt(max(|s|,1e-6)))
    SignedSqrtNoFloor = 1,   // sigmoid(sign(s) * sqrt(|s|))
    Plain             = 2,   // sigmoid(s)
    SqrtAbs           = 3    // sigmoid(sqrt(|s|))
};

// GDN V-head -> K-head assignment. Fast path today: Strided (h % Hk).
// HF Qwen3-Next uses repeat_interleave => Consecutive (h / grp).
enum class HeadMap : int { Consecutive = 0, Strided = 1 };

// attn_q produces q and gate. Fast path today: PerHeadInterleaved.
enum class QGateSplit : int { PerHeadInterleaved = 0, TwoHalves = 1 };

// Output-gate activation. Fast path today: Sigmoid on both mixers.
enum class GateAct : int { Sigmoid = 0, Silu = 1 };

// Partial RoPE pairing. Fast path today: NeoxSplitHalf.
enum class RopeStyle : int { NeoxSplitHalf = 0, GptjInterleaved = 1 };

// ------------------------------------------------------------------- HC pieces
// x, w, xn are hc*E. Mirrors hc_mix's norm stage exactly.
inline void hc_norm(const double* x, const double* w, double* xn,
                    int E, int hc, double eps) {
    for (int h = 0; h < hc; ++h) {
        const size_t o = (size_t)h * (size_t)E;
        rms_norm(x + o, xn + o, E, eps);
        const double* g = w + o;
        double* y = xn + o;
        for (int i = 0; i < E; ++i) y[i] *= g[i];
    }
}

// down: LR values already projected from xn. lo: LR scratch for the up GEMV.
inline void hc_low_act(const double* down, double* lo, int LR, int hc,
                       HcLowAct v) {
    const double s = 1.0 / (double)hc;
    for (int i = 0; i < LR; ++i) {
        const double d = down[i];
        if (v == HcLowAct::ScaleThenSilu)      lo[i] = silu(d * s);
        else if (v == HcLowAct::SiluThenScale) lo[i] = silu(d) * s;
        else                                   lo[i] = silu(d);
    }
}

// up: hc*E already projected from lo. out: E.
inline void hc_read(const double* xn, const double* up, double* out,
                    int E, int hc, HcRead v) {
    const double s = 1.0 / (double)hc;
    for (int i = 0; i < E; ++i) out[i] = 0.0;

    if (v == HcRead::MeanXnTimesMeanGate) {
        for (int i = 0; i < E; ++i) {
            double mx = 0.0, mg = 0.0;
            for (int h = 0; h < hc; ++h) {
                const size_t o = (size_t)h * (size_t)E + (size_t)i;
                mx += xn[o];
                mg += sigmoid(up[o]);
            }
            out[i] = (mx * s) * (mg * s);
        }
        return;
    }

    for (int h = 0; h < hc; ++h) {
        const double* xs = xn + (size_t)h * (size_t)E;
        const double* gs = up + (size_t)h * (size_t)E;
        for (int i = 0; i < E; ++i) out[i] += xs[i] * sigmoid(gs[i]);
    }
    if (v == HcRead::MeanOfGated)
        for (int i = 0; i < E; ++i) out[i] *= s;
}

// res: hc*E, blk: E, inj: hc.
inline void hc_write(double* res, const double* blk, const double* inj,
                     int E, int hc, HcWrite v) {
    const double s = 1.0 / (double)hc;
    for (int h = 0; h < hc; ++h) {
        double w;
        if (v == HcWrite::TwoSigInvHc)       w = 2.0 * sigmoid(inj[h] * s);
        else if (v == HcWrite::TwoSig)       w = 2.0 * sigmoid(inj[h]);
        else if (v == HcWrite::SigInvHc)     w =       sigmoid(inj[h] * s);
        else                                 w = 2.0 * silu(inj[h] * s);
        double* r = res + (size_t)h * (size_t)E;
        for (int i = 0; i < E; ++i) r[i] += blk[i] * w;
    }
}

// ------------------------------------------------------------------- PLE gate
// One head's gate scalar. keyn_h and query_h are E-long, already norm+weighted.
inline double ple_gate(const double* keyn_h, const double* query_h,
                       int E, int hc, PleScale sc, PleShape sh) {
    double d = 0.0;
    for (int i = 0; i < E; ++i) d += keyn_h[i] * query_h[i];

    double s;
    if (sc == PleScale::InvSqrtE)       s = d / std::sqrt((double)E);
    else if (sc == PleScale::None)      s = d;
    else if (sc == PleScale::InvSqrtHE) s = d / std::sqrt((double)E * (double)hc);
    else                                s = d / (double)E;

    const double a    = std::fabs(s);
    const double af   = (a > 1e-6) ? a : 1e-6;
    const double sign = (s < 0.0) ? -1.0 : ((s > 0.0) ? 1.0 : 0.0);

    if (sh == PleShape::SignedSqrtFloor)   return sigmoid(sign * std::sqrt(af));
    if (sh == PleShape::SignedSqrtNoFloor) return sigmoid(sign * std::sqrt(a));
    if (sh == PleShape::Plain)             return sigmoid(s);
    return sigmoid(std::sqrt(a));
}

// ------------------------------------------------------------- indexing / layout
inline int gdn_head_map(int h, int Hk, int Hv, HeadMap v) {
    const int grp = (Hk > 0) ? (Hv / Hk) : 1;
    if (grp <= 0) return 0;
    return (v == HeadMap::Consecutive) ? (h / grp) : (h % Hk);
}

// Qf: Hq*2*Dh. q, g: Hq*Dh each.
inline void split_q_gate(const double* Qf, double* q, double* g,
                         int Hq, int Dh, QGateSplit v) {
    const size_t n = (size_t)Hq * (size_t)Dh;
    if (v == QGateSplit::TwoHalves) {
        std::memcpy(q, Qf,     n * sizeof(double));
        std::memcpy(g, Qf + n, n * sizeof(double));
        return;
    }
    for (int h = 0; h < Hq; ++h) {
        const double* src = Qf + (size_t)h * 2 * (size_t)Dh;
        std::memcpy(q + (size_t)h * Dh, src,      (size_t)Dh * sizeof(double));
        std::memcpy(g + (size_t)h * Dh, src + Dh, (size_t)Dh * sizeof(double));
    }
}

// ------------------------------------------------------------------ gated norm
// out may alias o: the scale is computed first and each element is read before
// it is written, so in-place use is safe.
inline void gated_norm(const double* o, const double* z, const double* w,
                       double* out, int n, double eps, GateAct v) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += o[i] * o[i];
    const double sc = 1.0 / std::sqrt(ss / (double)n + eps);
    for (int i = 0; i < n; ++i) {
        const double gate = (v == GateAct::Sigmoid) ? sigmoid(z[i]) : silu(z[i]);
        out[i] = (o[i] * sc) * w[i] * gate;
    }
}

// --------------------------------------------------------------- partial RoPE
// x: one head, only the first n_rot entries are touched.
inline void rope_partial(double* x, double pos, int n_rot, double base,
                         RopeStyle v) {
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        const double th = pos * std::pow(base, -(double)(2 * i) / (double)n_rot);
        const double c = std::cos(th), s = std::sin(th);
        const int ia = (v == RopeStyle::NeoxSplitHalf) ? i        : 2 * i;
        const int ib = (v == RopeStyle::NeoxSplitHalf) ? i + half : 2 * i + 1;
        const double a = x[ia], b = x[ib];
        x[ia] = a * c - b * s;
        x[ib] = a * s + b * c;
    }
}

// ------------------------------------------------- GDN recurrence, one (h,t)
// Same operation order as the fast path, in double. S is Sk*Sk row-major.
// kv_work and d_work are Sk-long per-thread scratch.
inline void gdn_step(double* S, const double* k, const double* q,
                     const double* v, double dec, double bet,
                     double* o, int Sk, double* kv_work, double* d_work) {
    for (int j = 0; j < Sk; ++j) {
        const double* r = S + (size_t)j * (size_t)Sk;
        double dot = 0.0;
        for (int i = 0; i < Sk; ++i) dot += r[i] * k[i];
        kv_work[j] = dot * dec;
        d_work[j]  = (v[j] - kv_work[j]) * bet;
    }
    for (int j = 0; j < Sk; ++j) {
        double* r = S + (size_t)j * (size_t)Sk;
        const double dj = d_work[j];
        double acc = 0.0;
        for (int i = 0; i < Sk; ++i) {
            const double nv = dec * r[i] + k[i] * dj;
            r[i] = nv;
            acc += nv * q[i];
        }
        o[j] = acc;
    }
}

// ------------------------------------------------------------------- selection
struct Variant {
    bool       use_ref   = false;                          // FNX_REF_MATH
    HcLowAct   hc_low    = HcLowAct::ScaleThenSilu;
    HcRead     hc_rd     = HcRead::MeanOfGated;
    HcWrite    hc_wr     = HcWrite::TwoSigInvHc;
    PleScale   ple_sc    = PleScale::InvSqrtE;
    PleShape   ple_sh    = PleShape::SignedSqrtFloor;
    HeadMap    hmap      = HeadMap::Strided;                // today's default
    QGateSplit qsplit    = QGateSplit::PerHeadInterleaved;
    GateAct    gdn_gate  = GateAct::Sigmoid;
    GateAct    qsa_gate  = GateAct::Sigmoid;
    RopeStyle  rope_style= RopeStyle::NeoxSplitHalf;
};

inline int env_pick(const char* name, int def, int lo, int hi) {
    const char* e = std::getenv(name);
    if (!e || !*e) return def;
    int v = std::atoi(e);
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return v;
}

inline Variant from_env() {
    Variant v;
    v.use_ref    = env_pick("FNX_REF_MATH",     0, 0, 1) != 0;
    v.hc_low     = static_cast<HcLowAct>  (env_pick("FNX_REF_HC_LOW",   (int)v.hc_low,     0, 2));
    v.hc_rd      = static_cast<HcRead>    (env_pick("FNX_REF_HC_READ",  (int)v.hc_rd,      0, 2));
    v.hc_wr      = static_cast<HcWrite>   (env_pick("FNX_REF_HC_WRITE", (int)v.hc_wr,      0, 3));
    v.ple_sc     = static_cast<PleScale>  (env_pick("FNX_REF_PLE_SCALE",(int)v.ple_sc,     0, 3));
    v.ple_sh     = static_cast<PleShape>  (env_pick("FNX_REF_PLE_SHAPE",(int)v.ple_sh,     0, 3));
    v.hmap       = static_cast<HeadMap>   (env_pick("FNX_REF_HEADMAP",  (int)v.hmap,       0, 1));
    v.qsplit     = static_cast<QGateSplit>(env_pick("FNX_REF_QSPLIT",   (int)v.qsplit,     0, 1));
    v.gdn_gate   = static_cast<GateAct>   (env_pick("FNX_REF_GDN_GATE", (int)v.gdn_gate,   0, 1));
    v.qsa_gate   = static_cast<GateAct>   (env_pick("FNX_REF_QSA_GATE", (int)v.qsa_gate,   0, 1));
    v.rope_style = static_cast<RopeStyle> (env_pick("FNX_REF_ROPE",     (int)v.rope_style, 0, 1));
    return v;
}

inline std::string describe(const Variant& v) {
    char buf[256];
    std::snprintf(buf, sizeof buf,
        "ref=%d hc_low=%d hc_rd=%d hc_wr=%d ple_sc=%d ple_sh=%d "
        "hmap=%d qsplit=%d gdn_gate=%d qsa_gate=%d rope=%d",
        (int)v.use_ref, (int)v.hc_low, (int)v.hc_rd, (int)v.hc_wr,
        (int)v.ple_sc, (int)v.ple_sh, (int)v.hmap, (int)v.qsplit,
        (int)v.gdn_gate, (int)v.qsa_gate, (int)v.rope_style);
    return std::string(buf);
}

} // namespace ref
} // namespace fnx