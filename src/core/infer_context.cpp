#include "infer_context.h"
#include "log.h"
#include <cstring>
#include <chrono>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <string>
#include <sys/stat.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace fnx {

    // P10a.4: GDN device-state hooks. This TU is CUDA-free by design (see the
    // kv_epoch comment), so it cannot call cuda:: directly. forward.cpp
    // registers these when the device chain is reserved; they stay null otherwise.
    //   pull: mirror device -> host before park_gather serialises the blocks
    //   push: host became authoritative (scatter / reset) -- drop device ownership
    void (*gdn_park_pull)(const InferContext*) = nullptr;
    void (*gdn_park_push)(const InferContext*) = nullptr;

    // ---------------- SHA256 (FIPS 180-4), one-shot --------------------------
    static const uint32_t SHA_K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    static inline uint32_t ror32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    static void sha256_block(uint32_t h[8], const uint8_t* p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16)
            | ((uint32_t)p[i * 4 + 2] << 8) | (uint32_t)p[i * 4 + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror32(w[i - 15], 7) ^ ror32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = ror32(w[i - 2], 17) ^ ror32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + SHA_K[i] + w[i];
            const uint32_t S0 = ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    static void sha256_raw(const std::string& in, uint8_t out[32]) {
        uint32_t h[8] = { 0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                          0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u };
        const uint64_t bits = (uint64_t)in.size() * 8;
        std::string msg = in;
        msg.push_back((char)0x80);
        while (msg.size() % 64 != 56) msg.push_back('\0');
        for (int i = 7; i >= 0; --i) msg.push_back((char)((bits >> (i * 8)) & 0xFF));
        for (size_t o = 0; o < msg.size(); o += 64)
            sha256_block(h, (const uint8_t*)msg.data() + o);
        for (int i = 0; i < 8; ++i) {
            out[i * 4] = (uint8_t)(h[i] >> 24);
            out[i * 4 + 1] = (uint8_t)(h[i] >> 16);
            out[i * 4 + 2] = (uint8_t)(h[i] >> 8);
            out[i * 4 + 3] = (uint8_t)h[i];
        }
    }

    std::string sha256_hex(const std::string& in) {
        uint8_t d[32]; sha256_raw(in, d);
        static const char* hx = "0123456789abcdef";
        std::string s; s.reserve(64);
        for (int i = 0; i < 32; ++i) { s += hx[d[i] >> 4]; s += hx[d[i] & 15]; }
        return s;
    }

    uint32_t crc32_buf(const void* p, size_t n, uint32_t seed) {
        static uint32_t T[256];
        static bool init = false;
        if (!init) {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                T[i] = c;
            }
            init = true;
        }
        const uint8_t* b = (const uint8_t*)p;
        uint32_t c = ~seed;
        for (size_t i = 0; i < n; ++i) c = T[(c ^ b[i]) & 0xFF] ^ (c >> 8);
        return ~c;
    }

    bool crc32_selftest() {
        const uint32_t v = crc32_buf("123456789", 9);
        const bool ok = (v == 0xCBF43926u);
        LOGI("crc32 selftest: 123456789=%08X %s", v, ok ? "PASS" : "FAIL");
        return ok;
    }

    bool sha256_selftest() {
        const std::string a = sha256_hex("abc");
        const std::string b = sha256_hex("");
        const bool ok =
            a == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" &&
            b == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        LOGI("sha256 selftest: abc=%s %s", a.c_str(), ok ? "PASS" : "FAIL");
        return ok;
    }

    void InferContext::set_model_fp(const std::vector<std::string>& paths,
        const std::string& quant) {
        std::string acc = quant;
        for (const auto& p : paths) {
            struct _stat64 st;
            if (_stat64(p.c_str(), &st) != 0) {
                LOGW("model_fp: cannot stat %s -- fingerprint excludes it", p.c_str());
                acc += "|" + p + "|MISSING";
                continue;
            }
            char b[160];
            snprintf(b, sizeof b, "|%s|%lld|%lld", p.c_str(),
                (long long)st.st_size, (long long)st.st_mtime);
            acc += b;
        }
        sha256_raw(acc, model_fp);
        LOGI("model_fp: %s", sha256_hex(acc).c_str());
    }

    // ---------------- P9a: Q8_0 KV codec -----------------------------------
    // fp32 -> fp16, round-to-nearest-even. Written out rather than pulled from
    // an intrinsic so the storage format is identical on every build.
    static uint16_t kv_f32_to_f16(float f) {
        uint32_t x; memcpy(&x, &f, 4);
        const uint32_t sign = (x >> 16) & 0x8000u;
        const uint32_t be = (x >> 23) & 0xFFu;
        uint32_t mant = x & 0x7FFFFFu;
        if (be == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
        const int32_t exp = (int32_t)be - 127 + 15;
        if (be != 0 && exp >= 0x1F) return (uint16_t)(sign | 0x7C00u);
        if (exp <= 0) {
            if (exp < -10) return (uint16_t)sign;
            mant |= 0x800000u;
            const uint32_t shift = (uint32_t)(14 - exp);   // 14..24, never 32
            uint32_t half = mant >> shift;
            const uint32_t rem = mant & ((1u << shift) - 1u);
            const uint32_t tie = 1u << (shift - 1);
            if (rem > tie || (rem == tie && (half & 1u))) ++half;
            return (uint16_t)(sign | half);
        }
        uint32_t half = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        int32_t e2 = exp;
        if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
            ++half;
            if (half == 0x400u) { half = 0; ++e2; if (e2 >= 0x1F) return (uint16_t)(sign | 0x7C00u); }
        }
        return (uint16_t)(sign | ((uint32_t)e2 << 10) | half);
    }

    static float kv_f16_to_f32(uint16_t h) {
        const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        uint32_t out;
        if (exp == 0) {
            if (mant == 0) out = sign;
            else {
                exp = 127 - 15 + 1;
                while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
                mant &= 0x3FFu;
                out = sign | (exp << 23) | (mant << 13);
            }
        }
        else if (exp == 0x1Fu) out = sign | 0x7F800000u | (mant << 13);
        else out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
        float f; memcpy(&f, &out, 4); return f;
    }

    size_t q8_row_bytes(int64_t n) { return (size_t)(n / 32) * 34; }

    void q8_quant_row(const float* src, uint8_t* dst, int64_t n) {
        for (int64_t b = 0; b < n / 32; ++b) {
            const float* x = src + b * 32;
            float amax = 0.0f, max = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float a = fabsf(x[j]);
                if (a > amax) { amax = a; max = x[j]; }
            }
            // ggml's sign convention: the largest-magnitude element maps to -127.
            const float d = max / -127.0f;
            const uint16_t dh = kv_f32_to_f16(d);
            uint8_t* p = dst + b * 34;
            p[0] = (uint8_t)(dh & 0xFFu);
            p[1] = (uint8_t)(dh >> 8);
            // Quantize against the STORED fp16 scale, not the fp32 one: the
            // reader only ever sees the stored scale, so this is strictly
            // closer than ggml's own ref, which uses the pre-rounding d.
            const float ds = kv_f16_to_f32(dh);
            const float id = (ds != 0.0f) ? 1.0f / ds : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int q = (int)roundf(x[j] * id);
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                p[2 + j] = (uint8_t)(int8_t)q;
            }
        }
    }

    void q8_dequant_row(const uint8_t* src, float* dst, int64_t n) {
        for (int64_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + b * 34;
            const uint16_t dh = (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8));
            const float d = kv_f16_to_f32(dh);
            for (int j = 0; j < 32; ++j)
                dst[b * 32 + j] = (float)(int8_t)p[2 + j] * d;
        }
    }

    bool kv_q8_selftest() {
        int bad = 0;
        struct F { float f; uint16_t h; };
        const F cases[] = {
            { 1.0f, 0x3C00u },{ -2.0f, 0xC000u },{ 0.0f, 0x0000u },
            { 0.5f, 0x3800u },{ 65504.0f, 0x7BFFu },{ 6.103515625e-5f, 0x0400u },
        };
        for (const auto& c : cases) {
            const uint16_t g = kv_f32_to_f16(c.f);
            if (g != c.h) { LOGE("kv_q8: f16(%g)=%04X want %04X", c.f, g, c.h); ++bad; }
            const float r = kv_f16_to_f32(g);
            if (r != c.f) { LOGE("kv_q8: f16 roundtrip %g -> %g", c.f, r); ++bad; }
        }
        // 512-value row: a ramp plus a zero block plus a sign flip.
        float src[512], dec[512];
        for (int i = 0; i < 512; ++i) src[i] = (i < 32) ? 0.0f : (float)((i % 64) - 32) * 0.03125f;
        uint8_t enc[544];
        q8_quant_row(src, enc, 512);
        q8_dequant_row(enc, dec, 512);
        double worst = 0.0;
        for (int b = 0; b < 16; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, fabsf(src[b * 32 + j]));
            for (int j = 0; j < 32; ++j) {
                const double e = fabs((double)dec[b * 32 + j] - src[b * 32 + j]);
                // half a quantization step, plus fp16 scale rounding slack
                const double bound = (double)amax / 127.0 * 0.5 + (double)amax * 1e-3;
                if (e > bound) { LOGE("kv_q8: block %d lane %d err %.6g > %.6g", b, j, e, bound); ++bad; }
                if (e > worst) worst = e;
            }
        }
        for (int j = 0; j < 32; ++j) if (dec[j] != 0.0f) { LOGE("kv_q8: zero block nonzero"); ++bad; break; }
        LOGI("kv_q8 selftest: worst_abs=%.6g row_bytes=%zu %s",
            worst, q8_row_bytes(512), bad ? "FAIL" : "PASS");
        return bad == 0;
    }

    bool InferContext::allocate(const ModelSpec& m, int64_t max_ctx) {
    n_max_ctx = max_ctx;
    n_ctx = 0;
    
    const auto& hp = m.hp;
    const int64_t Hv = hp.ssm_dt_rank;      // 48
    const int64_t Sk = hp.ssm_state;       // 128
    const int64_t qkv_dim = hp.gdn_qkv();  // 10240
    const int64_t kern = hp.ssm_conv;      // 4
    const int64_t kv_dim = (int64_t)hp.n_head_kv * (int64_t)hp.head_dim;  // 512
    const int64_t hc_dim = hp.hc_width();  // 10240
    const int64_t ple_kern = hp.ple_conv;  // 4
    const int64_t ple_ngram = hp.ple_ngram; // 3
    
    gdn_layer_idx.assign(hp.n_layers, -1);
    qsa_layer_idx.assign(hp.n_layers, -1);
    
    int gdn_count = 0, qsa_count = 0;
    for (uint32_t L = 0; L < hp.n_layers; ++L) {
        if (hp.is_full_attn(L)) {
            qsa_layer_idx[L] = qsa_count++;
        } else {
            gdn_layer_idx[L] = gdn_count++;
        }
    }
    
    // Allocate GDN caches
    gdn_state.resize(gdn_count);
    gdn_conv.resize(gdn_count);
    for (int i = 0; i < gdn_count; ++i) {
        gdn_state[i].assign((size_t)(Hv * Sk * Sk), 0.0f);
        gdn_conv[i].assign((size_t)((kern - 1) * qkv_dim), 0.0f);
    }
    
    // Allocate QSA caches. Q8_0 stores 544 B/row against 2048 B F32 at
    // kv_dim 512; kv_dim must be a multiple of the 32-value block.
    kv_dim_ = kv_dim;
    {
        // DEFAULT ON 2026-12-13, P9a complete. 544 B/row vs 2048 F32 = 3.76x
        // less KV: 427.8 MB @32K, 3.42 GB @262K (fp32 12.88 GB does not fit).
        // KL 0.009122 with rotation vs fp32 0.009870 at this build; top-1
        // 31/32 vs 30/32. FNX_KV_Q8=0 restores F32.
        const char* e = getenv("FNX_KV_Q8");
        kv_q8 = (!(e && e[0] == '0') && (kv_dim % 32) == 0);
        {   // DEFAULT ON 2026-12-13. Recovers the Q8 rounding loss and more:
            // KL 0.011989 -> 0.009122 (-23.9%), RMS 0.061787 -> 0.051949
            // (-15.9%), top-1 unchanged. FWHT parity T1/T2 2.384e-07,
            // T4 4.260e-07; nan-sweep 20/20 with fa2 fallbacks 0.
            // FNX_KV_ROT=0 disables.
            const char* r = getenv("FNX_KV_ROT");
            kv_rot = (!(r && r[0] == '0') && hp.head_dim == 256 &&
                (hp.v_head_dim == 256 || hp.v_head_dim == 0));
            if (kv_rot) LOGI("kv_rot: V rotated by FWHT-256 (K and q unrotated)");
        }
        if (e && e[0] == '1' && (kv_dim % 32) != 0)
            LOGW("kv_q8: kv_dim=%lld not a multiple of 32 -- staying F32", (long long)kv_dim);
    }
    if (kv_q8) {
        qsa_k.clear(); qsa_v.clear();
        qsa_k8.resize(qsa_count);
        qsa_v8.resize(qsa_count);
        const size_t rb = q8_row_bytes(kv_dim);
        for (int i = 0; i < qsa_count; ++i) {
            qsa_k8[i].assign((size_t)max_ctx * rb, 0);
            qsa_v8[i].assign((size_t)max_ctx * rb, 0);
        }
    }
    else {
        qsa_k8.clear(); qsa_v8.clear();
        qsa_k.resize(qsa_count);
        qsa_v.resize(qsa_count);
        for (int i = 0; i < qsa_count; ++i) {
            qsa_k[i].assign((size_t)(max_ctx * kv_dim), 0.0f);
            qsa_v[i].assign((size_t)(max_ctx * kv_dim), 0.0f);
        }
    }
    
    // P6a: QSA indexer k-pool storage. Block b covers cells [b*kpool,
    // b*kpool+kpool), so its RoPE position (the FIRST member) is b*kpool.
    // Append-only means cell index == position, so no position array is
    // needed -- confirmed against kpool_layout_update(), which groups
    // "consecutive cells in sequence order, whatever their positions".
    const int64_t kpool = hp.idx_kpool;      // 4; 0 = no indexer
    const int64_t idim = hp.idx_head_dim;   // 128
    int64_t n_pool_cap = 0;
    if (kpool > 0 && idim > 0 && qsa_count > 0) {
        n_pool_cap = max_ctx / kpool + 1;    // +1 slack row
        idx_pooled.resize(qsa_count);
        idx_raw.resize(qsa_count);
        for (int i = 0; i < qsa_count; ++i) {
            idx_pooled[i].assign((size_t)(n_pool_cap * idim), 0.0f);
            idx_raw[i].assign((size_t)(kpool * idim), 0.0f);
        }
    }
    else {
        idx_pooled.clear();
        idx_raw.clear();
    }

    // Allocate PLE conv history
    ple_conv.assign((size_t)((ple_kern - 1) * ple_ngram * hc_dim), 0.0f);
    
    LOGI("InferContext: allocated for max_ctx=%lld, %d GDN layers, %d QSA layers",
         (long long)max_ctx, gdn_count, qsa_count);
    LOGI("  GDN state: %d x %lld floats (%.1f MB)",
         gdn_count, (long long)(Hv*Sk*Sk), gdn_count * Hv * Sk * Sk * 4.0 / 1e6);
    LOGI("  GDN conv:  %d x %lld floats (%.1f MB)",
         gdn_count, (long long)((kern-1)*qkv_dim), gdn_count * (kern-1) * qkv_dim * 4.0 / 1e6);
    if (kv_q8)
        LOGI("  QSA KV:    %d x 2 x %lld rows x %zu B Q8_0 (%.1f MB)",
            qsa_count, (long long)max_ctx, q8_row_bytes(kv_dim),
            qsa_count * 2.0 * max_ctx * q8_row_bytes(kv_dim) / 1e6);
    else
        LOGI("  QSA KV:    %d x 2 x %lld floats (%.1f MB)",
            qsa_count, (long long)(max_ctx * kv_dim), qsa_count * 2 * max_ctx * kv_dim * 4.0 / 1e6);
    LOGI("  PLE conv:  %lld floats (%.1f MB)",
        (long long)ple_conv.size(), ple_conv.size() * 4.0 / 1e6);
    if (n_pool_cap > 0) {
        const double mb = (double)qsa_count * (double)(n_pool_cap + kpool)
            * (double)idim * 4.0 / 1e6;
        LOGI("  QSA index: %d x (%lld pools + %lld open) x %lld floats (%.1f MB), kpool=%lld",
            qsa_count, (long long)n_pool_cap, (long long)kpool,
            (long long)idim, mb, (long long)kpool);
    }
    
    return true;
}

void InferContext::reset() {
    n_ctx = 0;
    // tok_hist MUST be cleared with n_ctx. PLE hashes ABSOLUTE positions
    // into it (forward.cpp: ptok = ctx->tok_hist, ple_rows(..., pos_start)),
    // so a stale history makes the next run read the previous sequence's
    // tokens as predecessors while n_ctx claims 0.
    tok_hist.clear();

    for (auto& v : idx_pooled) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : idx_raw)    std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : gdn_state) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : gdn_conv) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : qsa_k) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : qsa_v) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : qsa_k8) std::fill(v.begin(), v.end(), (uint8_t)0);
    for (auto& v : qsa_v8) std::fill(v.begin(), v.end(), (uint8_t)0);
    std::fill(ple_conv.begin(), ple_conv.end(), 0.0f);
    // P10a.4: gdn_state/gdn_conv were just zeroed on the host. Same invalidation
    // as a scatter, or the next sequence would resume from the old device state.
    if (gdn_park_push) gdn_park_push(this);
}

// ---------------- P7b: gathered state park ------------------------------
// Block order is fixed: gdn_state, gdn_conv, qsa_k, qsa_v, idx_pooled,
// idx_raw, ple_conv, tok_hist. Only the LIVE prefix of the ctx-scaled blocks
// is saved; scatter zeroes the remainder so a restore equals a fresh build.
uint64_t InferContext::park_geom() const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) {
        h ^= v; h *= 1099511628211ull;
        };
    mix((uint64_t)n_max_ctx);
    mix((uint64_t)gdn_state.size());
    mix(gdn_state.empty() ? 0 : (uint64_t)gdn_state[0].size());
    mix(gdn_conv.empty() ? 0 : (uint64_t)gdn_conv[0].size());
    // Under Q8 qsa_k is EMPTY, so the pair below hashes (0,0) for every Q8
    // geometry and cannot tell 544 B/row from 2048 B/row. Mix what is live.
    mix((uint64_t)(kv_q8 ? 1 : 0));
    mix((uint64_t)(kv_rot ? 1 : 0));
    mix((uint64_t)kv_row_bytes());
    mix((uint64_t)(kv_q8 ? qsa_k8.size() : qsa_k.size()));
    mix((uint64_t)qsa_k.size());
    mix(qsa_k.empty() ? 0 : (uint64_t)qsa_k[0].size());
    mix((uint64_t)idx_pooled.size());
    mix(idx_pooled.empty() ? 0 : (uint64_t)idx_pooled[0].size());
    mix(idx_raw.empty() ? 0 : (uint64_t)idx_raw[0].size());
    mix((uint64_t)ple_conv.size());
    return h;
}

size_t InferContext::park_payload_for(int64_t nc) const {
    size_t n = 0;
    for (const auto& v : gdn_state) n += v.size() * 4;
    for (const auto& v : gdn_conv)  n += v.size() * 4;
    // One row is kv_row_bytes() in whichever format is live: 2048 B F32,
    // 544 B Q8_0 at kv_dim 512. Arithmetically identical to the old term
    // for F32, so existing F32 park sizes do not move.
    const size_t nq = kv_q8 ? qsa_k8.size() : qsa_k.size();
    n += 2 * nq * (size_t)nc * kv_row_bytes();
    // idx_pooled is saved IN FULL, not just its live prefix. kpool and idim
    // cannot be recovered from the vectors without hp, and a restore must not
    // depend on a guessed stride. Costs 1.1 MB of 292 (0.9 ms) at ctx 4096.
    for (const auto& v : idx_pooled) n += v.size() * 4;
    for (const auto& v : idx_raw)    n += v.size() * 4;
    n += ple_conv.size() * 4;
    n += (size_t)nc * 4;                 // tok_hist has n_ctx entries
    return n;
}

bool InferContext::park_gather(uint8_t* dst, size_t dst_bytes, bool with_crc) const {
    if (!dst) return false;
    // qsa_k is EMPTY under Q8, so park_payload_for would compute a zero KV
    // term and silently park a context with no KV. Refuse until the format
    // carries kv_row_bytes (flags bit3).
    // Q8 KV is carried natively as of header v4 (flags bit3).
    const size_t need = park_bytes();
    if (dst_bytes < need) {
        LOGE("park_gather: buffer %.2f MB < needed %.2f MB (n_ctx=%lld) -- REFUSED",
            (double)dst_bytes / 1e6, (double)need / 1e6, (long long)n_ctx);
        return false;
    }
    ParkHeader hdr{};
    hdr.magic = 0x50584E46u;            // 'FNXP' little-endian
    hdr.version = 4;
    hdr.n_ctx = n_ctx;
    hdr.n_max_ctx = n_max_ctx;
    hdr.geom = park_geom();
    hdr.payload = (uint64_t)park_payload();
    hdr.n_gdn = (uint32_t)gdn_state.size();
    hdr.n_qsa = (uint32_t)(kv_q8 ? qsa_k8.size() : qsa_k.size());
    hdr.flags = 0;                      // bit0 device blocks: none until P9c
    memcpy(hdr.model_fp, model_fp, 32);
    hdr.rng_state = rng_state;
    hdr.n_regions = (uint32_t)R_COUNT;
    for (int i = 0; i < 3; ++i) {
        const size_t k = tok_hist.size();
        hdr.last_tokens[i] = (k >= (size_t)(3 - i)) ? tok_hist[k - (size_t)(3 - i)] : -1;
    }
    memset(dst, 0, HDR_BYTES);          // deterministic header padding
    uint8_t* p = dst + HDR_BYTES;
    uint32_t ri = 0;

    // One region per block TYPE, so a crc failure names the block.
    auto put_raw = [&](const void* s, size_t b) {
        hdr.regions[ri].off = (uint64_t)(p - (dst + HDR_BYTES));
        hdr.regions[ri].bytes = (uint64_t)b;
        hdr.regions[ri].crc = (with_crc && b && s) ? crc32_buf(s, b) : 0u;
        hdr.regions[ri].pad = 0u;
        ++ri;
        if (b && s) { memcpy(p, s, b); p += b; }
        };
    auto put_vec = [&](const std::vector<std::vector<float>>& vv, size_t each) {
        hdr.regions[ri].off = (uint64_t)(p - (dst + HDR_BYTES));
        hdr.regions[ri].bytes = (uint64_t)(vv.size() * each * 4);
        hdr.regions[ri].pad = 0u;
        const uint8_t* base = p;
        for (size_t i = 0; i < vv.size(); ++i) {
            if (each) { memcpy(p, vv[i].data(), each * 4); p += each * 4; }
        }
        hdr.regions[ri].crc = (with_crc && p > base) ? crc32_buf(base, (size_t)(p - base)) : 0u;
        ++ri;
        };

    // Byte-vector writer: `each` is BYTES, not floats. Q8 rows are opaque
    // 34-byte blocks, so they move as bytes and are never reinterpreted.
    auto put_vec8 = [&](const std::vector<std::vector<uint8_t>>& vv, size_t each) {
        hdr.regions[ri].off = (uint64_t)(p - (dst + HDR_BYTES));
        hdr.regions[ri].bytes = (uint64_t)(vv.size() * each);
        hdr.regions[ri].pad = 0u;
        const uint8_t* base = p;
        for (size_t i = 0; i < vv.size(); ++i) {
            if (each) { memcpy(p, vv[i].data(), each); p += each; }
        }
        hdr.regions[ri].crc = (with_crc && p > base) ? crc32_buf(base, (size_t)(p - base)) : 0u;
        ++ri;
        };

    const size_t kvdim = qsa_k.empty() ? 0
        : qsa_k[0].size() / (size_t)(n_max_ctx ? n_max_ctx : 1);
    const size_t kvlive = (size_t)n_ctx * kvdim;
    const size_t krb = kv_row_bytes();

    // P10a.4: the device owns these once the GDN chain has run. Mirror them
    // back before serialising, or the park writes a stale host copy.
    if (gdn_park_pull) gdn_park_pull(this);
    put_vec(gdn_state, gdn_state.empty() ? 0 : gdn_state[0].size());
    put_vec(gdn_conv, gdn_conv.empty() ? 0 : gdn_conv[0].size());
    // `each` is BYTES PER LAYER: the whole live prefix, not one row. Passing
    // krb wrote 544 B/layer against a payload claiming n_ctx*544, so the
    // length check failed, gather returned false, and every park was left
    // with n_ctx=0 -- invisible to the candidate scan.
    if (kv_q8) {
        put_vec8(qsa_k8, (size_t)n_ctx * krb);
        put_vec8(qsa_v8, (size_t)n_ctx * krb);
    }
    else { put_vec(qsa_k, kvlive); put_vec(qsa_v, kvlive); }
    put_vec(idx_pooled, idx_pooled.empty() ? 0 : idx_pooled[0].size());
    put_vec(idx_raw, idx_raw.empty() ? 0 : idx_raw[0].size());
    put_raw(ple_conv.data(), ple_conv.size() * 4);
    put_raw(tok_hist.data(), tok_hist.size() * 4);

    if (ri != (uint32_t)R_COUNT) return false;
    if ((size_t)(p - dst) != HDR_BYTES + hdr.payload) return false;

    hdr.flags |= 2u;                    // SEALED: payload complete
    if (with_crc) hdr.flags |= 4u;      // bit2: per-region crcs present
    if (kv_q8) hdr.flags |= 8u;         // bit3: KV rows are Q8_0 blocks
    if (kv_rot) hdr.flags |= 16u;       // bit4: V rows are FWHT-256 rotated
    hdr.hdr_crc = 0u;
    hdr.hdr_crc = crc32_buf(&hdr, sizeof hdr);
    memcpy(dst, &hdr, sizeof hdr);

    if (ri != (uint32_t)R_COUNT) return false;
    // P10a.4: the host copies were just overwritten. The device copies are now
    // stale -- drop ownership so the next acquire re-uploads from the host.
    if (gdn_park_push) gdn_park_push(this);
    return true;
}

bool InferContext::park_scatter(const uint8_t* src, size_t bytes) {
    // P9c: invalidate the device KV window BEFORE any validation. A scatter
    // rewrites the host KV vectors and the device copy is then stale. Bumping
    // on refusal too is deliberate: over-invalidation costs a re-mirror,
    // under-invalidation attends over stale KV silently.
    ++kv_epoch;
    if (!src || bytes < sizeof(ParkHeader)) return false;
    ParkHeader hdr{};
    memcpy(&hdr, src, sizeof hdr);
    if (hdr.magic != 0x50584E46u || hdr.version != 4) return false;
    if (!(hdr.flags & 2u)) { LOGE("park_scatter: not SEALED -- refused"); return false; }
    {
        uint32_t save = hdr.hdr_crc; hdr.hdr_crc = 0;
        if (crc32_buf(&hdr, sizeof hdr) != save) {
            LOGE("park_scatter: header crc MISMATCH -- refused"); return false;
        }
        hdr.hdr_crc = save;
    }
    if (hdr.n_regions != R_COUNT) return false;
    for (uint32_t i = 0; i < hdr.n_regions; ++i) {
        const auto& r = hdr.regions[i];
        if (r.off + r.bytes > hdr.payload) return false;
        if ((hdr.flags & 4u) &&
            crc32_buf(src + HDR_BYTES + r.off, (size_t)r.bytes) != r.crc) {
            LOGE("park_scatter: region %u crc MISMATCH -- refused", i);
            return false;
        }
    }
    if (memcmp(hdr.model_fp, model_fp, 32) != 0) {
        LOGE("park_scatter: model fingerprint MISMATCH -- refused");
        return false;
    }
    if (hdr.n_max_ctx != n_max_ctx) return false;
    // Named refusal BEFORE the geom hash: the hash also mixes kv_rot, so it
    // would refuse first and silently. MEASURED 2026-12-13 -- the both-direction
    // test passed but printed no diagnostic.
    if (((hdr.flags & 16u) != 0) != kv_rot) {
        LOGE("park_scatter: KV rotation MISMATCH (park rot=%d, live rot=%d) -- refused",
            (int)((hdr.flags & 16u) != 0), (int)kv_rot);
        return false;
    }
    if (hdr.geom != park_geom()) return false;
    if (hdr.n_gdn != gdn_state.size()) return false;
    if (hdr.n_qsa != (kv_q8 ? qsa_k8.size() : qsa_k.size())) return false;
    if (((hdr.flags & 8u) != 0) != kv_q8) {
        LOGE("park_scatter: KV format MISMATCH (park q8=%d, live q8=%d) -- refused",
            (int)((hdr.flags & 8u) != 0), (int)kv_q8);
        return false;
    }
    if (bytes < HDR_BYTES + hdr.payload) return false;
    if (hdr.flags & 1u) return false;   // P9c device blocks: not yet supported
    const uint8_t* p = src + HDR_BYTES;
    auto get = [&p](void* d, size_t b) {
        if (b) { memcpy(d, p, b); p += b; }
        };
    for (auto& v : gdn_state) get(v.data(), v.size() * 4);
    for (auto& v : gdn_conv)  get(v.data(), v.size() * 4);
    const size_t kvdim = qsa_k.empty() ? 0 : qsa_k[0].size() / (size_t)(n_max_ctx ? n_max_ctx : 1);
    const size_t kvlive = (size_t)hdr.n_ctx * kvdim;
    if (kv_q8) {
        // Zero the untouched tail so a restore equals a freshly built context,
        // exactly as the F32 path does.
        const size_t live = (size_t)hdr.n_ctx * kv_row_bytes();
        auto get8 = [&p, live](std::vector<std::vector<uint8_t>>& vv) {
            for (size_t i = 0; i < vv.size(); ++i) {
                if (live) { memcpy(vv[i].data(), p, live); p += live; }
                if (vv[i].size() > live)
                    std::fill(vv[i].begin() + live, vv[i].end(), (uint8_t)0);
            }
            };
        get8(qsa_k8);
        get8(qsa_v8);
    }
    else {
        for (auto& v : qsa_k) {
            get(v.data(), kvlive * 4);
            if (v.size() > kvlive) std::fill(v.begin() + kvlive, v.end(), 0.0f);
        }
        for (auto& v : qsa_v) {
            get(v.data(), kvlive * 4);
            if (v.size() > kvlive) std::fill(v.begin() + kvlive, v.end(), 0.0f);
        }
    }
    for (auto& v : idx_pooled) get(v.data(), v.size() * 4);
    for (auto& v : idx_raw)    get(v.data(), v.size() * 4);
    get(ple_conv.data(), ple_conv.size() * 4);
    tok_hist.resize((size_t)hdr.n_ctx);
    get(tok_hist.data(), tok_hist.size() * 4);
    n_ctx = hdr.n_ctx;
    rng_state = hdr.rng_state;
    return (size_t)(p - src) == HDR_BYTES + hdr.payload;
}

// ---------------- P7d piece 6: durable park file -------------------------
static size_t park_round4k(size_t n) { return (n + 4095) / 4096 * 4096; }

bool park_save_file(const InferContext& ctx, const std::string& path, std::string& err) {
    const size_t need = ctx.park_bytes();
    const size_t fsz = park_round4k(need);
    // VirtualAlloc is page-aligned, which NO_BUFFERING requires for the buffer.
    uint8_t* buf = (uint8_t*)VirtualAlloc(nullptr, fsz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!buf) { err = "park_save: VirtualAlloc failed"; return false; }
    memset(buf, 0, fsz);
    if (!ctx.park_gather(buf, fsz, true)) {
        VirtualFree(buf, 0, MEM_RELEASE);
        err = "park_save: gather refused"; return false;
    }
    const std::string tmp = path + ".tmp";
    HANDLE h = CreateFileA(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        VirtualFree(buf, 0, MEM_RELEASE);
        err = "park_save: cannot create " + tmp; return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    size_t off = 0;
    bool ok = true;
    while (off < fsz) {
        const size_t remain = fsz - off;
        const size_t want = remain < (size_t)(16u << 20) ? remain : (size_t)(16u << 20);
        const DWORD chunk = (DWORD)want;
        if ((size_t)chunk > fsz - off) { ok = false; break; }   // unreachable; proves the bound
        DWORD wrote = 0;
        if (!WriteFile(h, buf + off, chunk, &wrote, nullptr) || wrote != chunk) { ok = false; break; }
        off += wrote;
    }
    if (ok) FlushFileBuffers(h);
    CloseHandle(h);
    VirtualFree(buf, 0, MEM_RELEASE);
    if (!ok) { DeleteFileA(tmp.c_str()); err = "park_save: WriteFile failed"; return false; }
    if (!MoveFileExA(tmp.c_str(), path.c_str(),
        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileA(tmp.c_str());
        err = "park_save: rename failed"; return false;
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    LOGI("park_save: %.2f MB -> %s in %.1f ms (%.2f GB/s), n_ctx=%lld",
        (double)fsz / 1e6, path.c_str(), ms, ms > 0 ? (double)fsz / 1e6 / ms : 0.0,
        (long long)ctx.n_ctx);
    return true;
}

bool park_load_file(InferContext& ctx, const std::string& path, std::string& err) {
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "park_load: cannot open " + path; return false; }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(h, &li) || li.QuadPart < (LONGLONG)InferContext::HDR_BYTES ||
        (li.QuadPart % 4096) != 0) {
        CloseHandle(h); err = "park_load: bad file size"; return false;
    }
    const size_t fsz = (size_t)li.QuadPart;
    uint8_t* buf = (uint8_t*)VirtualAlloc(nullptr, fsz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!buf) { CloseHandle(h); err = "park_load: VirtualAlloc failed"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    size_t off = 0; bool ok = true;
    while (off < fsz) {
        const size_t remain = fsz - off;
        const size_t want = remain < (size_t)(16u << 20) ? remain : (size_t)(16u << 20);
        const DWORD chunk = (DWORD)want;
        DWORD got = 0;
        if (!ReadFile(h, buf + off, chunk, &got, nullptr) || got != chunk) { ok = false; break; }
        off += got;
    }
    CloseHandle(h);
    if (!ok) { VirtualFree(buf, 0, MEM_RELEASE); err = "park_load: ReadFile failed"; return false; }
    // scatter validates magic, version, SEAL, header crc, every region crc,
    // model fingerprint, geometry and n_max_ctx before touching the context.
    const bool sc = ctx.park_scatter(buf, fsz);
    VirtualFree(buf, 0, MEM_RELEASE);
    if (!sc) { err = "park_load: scatter refused (see log)"; return false; }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    LOGI("park_load: %s %.2f MB in %.1f ms (%.2f GB/s), n_ctx=%lld",
        path.c_str(), (double)fsz / 1e6, ms, ms > 0 ? (double)fsz / 1e6 / ms : 0.0,
        (long long)ctx.n_ctx);
    return true;
}

// ---------------- P7b spike ---------------------------------------------
bool park_probe(const ModelSpec& m, int64_t max_ctx, int64_t n_ctx,
    std::string& err) {
    if (n_ctx < 1 || n_ctx > max_ctx) { err = "park probe: need 1 <= n_ctx <= max_ctx"; return false; }
    static InferContext A, B;
    if (!A.allocate(m, max_ctx) || !B.allocate(m, max_ctx)) {
        err = "park probe: allocate failed"; return false;
    }
    // Fill the LIVE portions with deterministic non-zero data so parity is
    // meaningful. Tails stay zero in both, so a whole-vector memcmp is valid.
    const auto& hp = m.hp;
    const size_t kvdim = (size_t)(hp.n_head_kv * hp.head_dim);
    const size_t kvlive = (size_t)n_ctx * kvdim;
    uint64_t seed = 0x1234567ull;
    auto nxt = [&seed]() {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return (float)((int)((seed >> 33) % 20001u) - 10000) * 1e-4f;
        };
    for (auto& v : A.gdn_state) for (auto& x : v) x = nxt();
    for (auto& v : A.gdn_conv)  for (auto& x : v) x = nxt();
    for (auto& v : A.qsa_k) for (size_t i = 0; i < kvlive && i < v.size(); ++i) v[i] = nxt();
    for (auto& v : A.qsa_v) for (size_t i = 0; i < kvlive && i < v.size(); ++i) v[i] = nxt();
    for (auto& v : A.idx_pooled) for (auto& x : v) x = nxt();
    for (auto& v : A.idx_raw)    for (auto& x : v) x = nxt();
    for (auto& x : A.ple_conv) x = nxt();
    A.tok_hist.resize((size_t)n_ctx);
    for (int64_t i = 0; i < n_ctx; ++i) A.tok_hist[(size_t)i] = (int32_t)(i % 200000);
    A.n_ctx = n_ctx;

    const size_t need = A.park_bytes();
    // ONE persistent pre-faulted buffer. This is the whole point: Strata
    // measured 71.4 -> 0.9 ms just by reusing the destination.
    static uint8_t* park = nullptr;
    static size_t park_cap = 0;
    if (need > park_cap) {
        if (park) VirtualFree(park, 0, MEM_RELEASE);
        park = (uint8_t*)VirtualAlloc(nullptr, need, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        park_cap = park ? need : 0;
        if (park) memset(park, 0, need);      // fault every page in ONCE
    }
    if (!park) { err = "park probe: VirtualAlloc failed"; return false; }
    LOGI("park probe: n_ctx=%lld max_ctx=%lld payload %.2f MB (header %zu B)",
        (long long)n_ctx, (long long)max_ctx,
        (double)A.park_payload() / 1e6, sizeof(InferContext::ParkHeader));

    double gms = 0, sms = 0;
    for (int rep = 0; rep < 3; ++rep) {
        const auto g0 = std::chrono::steady_clock::now();
        if (!A.park_gather(park, need)) { err = "park probe: gather failed"; return false; }
        const auto g1 = std::chrono::steady_clock::now();
        if (!B.park_scatter(park, need)) { err = "park probe: scatter refused"; return false; }
        const auto s1 = std::chrono::steady_clock::now();
        if (rep == 2) {
            gms = std::chrono::duration<double, std::milli>(g1 - g0).count();
            sms = std::chrono::duration<double, std::milli>(s1 - g1).count();
        }
    }
    int bad = 0;
    auto cmp = [&bad](const char* nm, const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size() || (a.size() && memcmp(a.data(), b.data(), a.size() * 4) != 0)) {
            LOGW("park probe: DIFFER %s", nm); ++bad;
        }
        };
    for (size_t i = 0; i < A.gdn_state.size(); ++i) cmp("gdn_state", A.gdn_state[i], B.gdn_state[i]);
    for (size_t i = 0; i < A.gdn_conv.size(); ++i)  cmp("gdn_conv", A.gdn_conv[i], B.gdn_conv[i]);
    for (size_t i = 0; i < A.qsa_k.size(); ++i) { cmp("qsa_k", A.qsa_k[i], B.qsa_k[i]); cmp("qsa_v", A.qsa_v[i], B.qsa_v[i]); }
    for (size_t i = 0; i < A.idx_pooled.size(); ++i) cmp("idx_pooled", A.idx_pooled[i], B.idx_pooled[i]);
    for (size_t i = 0; i < A.idx_raw.size(); ++i) cmp("idx_raw", A.idx_raw[i], B.idx_raw[i]);
    cmp("ple_conv", A.ple_conv, B.ple_conv);
    const bool tok_ok = A.tok_hist == B.tok_hist;
    const bool ctx_ok = A.n_ctx == B.n_ctx;
    if (!tok_ok) { LOGW("park probe: DIFFER tok_hist"); ++bad; }
    if (!ctx_ok) { LOGW("park probe: DIFFER n_ctx"); ++bad; }
    const double mb = (double)A.park_payload() / 1e6;
    LOGI("park probe: gather %.3f ms (%.2f GB/s) | scatter %.3f ms (%.2f GB/s)",
        gms, gms > 0 ? mb / gms : 0.0, sms, sms > 0 ? mb / sms : 0.0);
    LOGI("park probe: gates gather<35 %s, scatter<30 %s | parity %s (%d diffs)",
        gms < 35.0 ? "PASS" : "FAIL", sms < 30.0 ? "PASS" : "FAIL",
        bad == 0 ? "IDENTICAL" : "DIFFER", bad);

    // ---- P7d piece 6: durable file round-trip, A -> file -> B ----
    {
        char tp[MAX_PATH] = { 0 };
        GetTempPathA(MAX_PATH, tp);
        const std::string fp = std::string(tp) + "fnx_park_probe.bin";
        std::string ferr;
        if (!park_save_file(A, fp, ferr)) { LOGE("park file: save FAILED: %s", ferr.c_str()); ++bad; }
        else if (!park_load_file(B, fp, ferr)) { LOGE("park file: load FAILED: %s", ferr.c_str()); ++bad; }
        else {
            int fbad = 0;
            for (size_t i = 0; i < A.gdn_state.size(); ++i)
                if (A.gdn_state[i] != B.gdn_state[i]) { LOGW("park file: DIFFER gdn_state[%zu]", i); ++fbad; }
            for (size_t i = 0; i < A.gdn_conv.size(); ++i)
                if (A.gdn_conv[i] != B.gdn_conv[i]) { LOGW("park file: DIFFER gdn_conv[%zu]", i); ++fbad; }
            for (size_t i = 0; i < A.qsa_k.size(); ++i) {
                if (A.qsa_k[i] != B.qsa_k[i]) { LOGW("park file: DIFFER qsa_k[%zu]", i); ++fbad; }
                if (A.qsa_v[i] != B.qsa_v[i]) { LOGW("park file: DIFFER qsa_v[%zu]", i); ++fbad; }
            }
            for (size_t i = 0; i < A.idx_pooled.size(); ++i)
                if (A.idx_pooled[i] != B.idx_pooled[i]) { LOGW("park file: DIFFER idx_pooled[%zu]", i); ++fbad; }
            for (size_t i = 0; i < A.idx_raw.size(); ++i)
                if (A.idx_raw[i] != B.idx_raw[i]) { LOGW("park file: DIFFER idx_raw[%zu]", i); ++fbad; }
            if (A.ple_conv != B.ple_conv) { LOGW("park file: DIFFER ple_conv"); ++fbad; }
            if (A.tok_hist != B.tok_hist) { LOGW("park file: DIFFER tok_hist"); ++fbad; }
            if (A.n_ctx != B.n_ctx) { LOGW("park file: DIFFER n_ctx"); ++fbad; }
            LOGI("park file: round-trip %s (%d diffs)", fbad ? "DIFFER" : "IDENTICAL", fbad);
            bad += fbad;
            DeleteFileA(fp.c_str());
        }
    }
    return bad == 0;
}



// ---------------- P7c: multi-conversation park set ------------------------
bool ConvCache::init(size_t budget_bytes) {
    m.clear();
    budget = budget_bytes;
    tick = 0;
    hits = misses = parks = evictions = 0;
    return budget > 0;
}

void ConvCache::set_budget(size_t b) {
    budget = b;
    while (bytes() > budget) {
        auto victim = m.end();
        uint64_t best = UINT64_MAX;
        for (auto v = m.begin(); v != m.end(); ++v) {
            if (v->second.pinned) continue;
            if (v->second.use < best) { best = v->second.use; victim = v; }
        }
        if (victim == m.end()) break;
        LOGI("conv cache: budget evict '%s' (%.2f MB)",
            victim->first.c_str(), (double)victim->second.buf.size() / 1e6);
        m.erase(victim);
        ++evictions;
    }
}

size_t ConvCache::bytes() const {
    size_t n = 0;
    for (const auto& kv : m) n += kv.second.buf.size();
    return n;
}

bool ConvCache::has(const std::string& id) const {
    return m.find(id) != m.end();
}

std::vector<std::string> ConvCache::keys() const {
    std::vector<std::string> v;
    v.reserve(m.size());
    for (const auto& kv : m) v.push_back(kv.first);
    return v;
}

int64_t ConvCache::parked_n_ctx(const std::string& id) const {
    auto it = m.find(id);
    return it == m.end() ? -1 : it->second.n_ctx;
}

void ConvCache::pin(const std::string& id) {
    auto it = m.find(id);
    if (it != m.end()) it->second.pinned = true;
}

bool ConvCache::put(const std::string& id, const InferContext& ctx, int64_t worst_n) {
    if (budget == 0) return false;
    if (worst_n < ctx.n_ctx) worst_n = ctx.n_ctx;
    const size_t need = ctx.park_bytes_for(worst_n);
    auto it = m.find(id);
    const size_t have = (it == m.end()) ? 0 : it->second.buf.size();
    // LRU eviction, root never dropped. Bounded scan: the set is small.
    while (bytes() - have + need > budget) {
        auto victim = m.end();
        uint64_t best = UINT64_MAX;
        for (auto v = m.begin(); v != m.end(); ++v) {
            if (v->first == id || v->second.pinned) continue;
            if (v->second.use < best) { best = v->second.use; victim = v; }
        }
        if (victim == m.end()) break;
        LOGI("conv cache: evict '%s' (%.2f MB, n_ctx=%lld)",
            victim->first.c_str(), (double)victim->second.buf.size() / 1e6,
            (long long)victim->second.n_ctx);
        m.erase(victim);
        ++evictions;
    }
    if (bytes() - have + need > budget) {
        LOGW("conv cache: REFUSED '%s' %.2f MB, budget %.2f MB, %zu held",
            id.c_str(), (double)need / 1e6, (double)budget / 1e6, m.size());
        return false;
    }
    it = m.find(id);
    if (it == m.end()) it = m.emplace(id, Entry()).first;
    Entry& e = it->second;
    if (e.buf.size() < need) e.buf.resize(need);   // resize zeroes => pre-faults
    if (!ctx.park_gather(e.buf.data(), e.buf.size())) return false;
    e.n_ctx = ctx.n_ctx;
    e.use = ++tick;
    ++parks;
    return true;
}

bool ConvCache::get(const std::string& id, InferContext& ctx) {
    auto it = m.find(id);
    if (it == m.end()) { ++misses; return false; }
    if (!ctx.park_scatter(it->second.buf.data(), it->second.buf.size())) {
        ++misses;
        return false;
    }
    it->second.use = ++tick;
    ++hits;
    return true;
}

} // namespace fnx