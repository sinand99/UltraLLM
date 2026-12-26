// act_q81_parity.cu - row 1.1: q8_1 activation contract selftest (§23 row 1.1).
//
// The single activation format for every MMQ dot in the engine is the
// block_q8_1_mmq that quantize_mmq_q8_1 produces (src/cuda/mmq_port/
// quantize_mmq.cuh). This test pins that contract with a host reference and
// requires the GPU kernel to match BYTE-FOR-BYTE:
//
//   d_inv = 127.0f / amax            (amax per 32 values; per 64 for D2S6)
//   q     = (signed char) roundf(x * d_inv)   [implicit float->char store]
//   d     = 1.0f / d_inv
//   union storage per 128-value block (all 16 union bytes always written):
//     D4   : float d4[4]                       (fp32 d per 32 values)
//     DS4  : half2 ds4[4] = RNE(d), RNE(sum32) (per 32 values)
//     D2S6 : half d2s6[8]: d0,d1 per 64 values, RNE(sum16) for first 96
//   fp32 addition is not associative, so the reference reproduces the
//   kernel's shuffle butterfly trees exactly: per-thread sum4=((x0+x1)+x2)+x3,
//   sum16 = ((s0+s2)+(s1+s3)), sum32 = ((s0+s4)+(s2+s6))+((s1+s5)+(s3+s7)).
//
// Index math under test - normal path: x row t at t*s01, ids[t] selects the
// SOURCE row for output row t, output block index = k*ne1 + t.
// Scatter path: one physical row per token (stride s02 floats) fanned out to
// ids[token*n_expert_used + slot]; output block index = k*n_rows + slot-row;
// rows no slot points at must be left exactly as initialized.
//
// Coverage: all three ds-layouts through the x types that select them
// (IQ3_S/IQ3_XXS -> D4, Q5_K/Q4_K -> DS4, Q2_K -> D2S6); input rows of
// powers of two, gaussian values, all-zero sub-blocks, denormals; identity
// and permuted id maps; scatter permutation and duplicated fan-out.
//
// Compile-flag contract: this rule holds ONLY with IEEE division and FTZ off.
// The solution-wide FastMath=true (fnx.common.props) lowers "127.0f/amax"
// and "1.0f/d_inv" to bare MUFU.RCP (SASS-verified 2026-12-27) and flushes
// denormals, changing D4's stored d by an ulp and the zero/denormal paths.
// Both TUs that instantiate quantize_mmq_q8_1 therefore carry
// -prec-div=true -prec-sqrt=true -ftz=false in fnx_ktest.vcxproj (same
// override gdn_ab uses). Any future engine TU that compiles this port MUST
// carry the same options or this contract is void.
#include "act_q81_parity.cuh"

#include "../../src/cuda/mmq_port/mmq.cuh"
#include "../../src/cuda/mmq_port/quantize_mmq.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <cuda_fp16.h>

namespace ktest {
namespace {

constexpr int K    = 512;              // multiple of QK8_1_MMQ and of 4*128
constexpr int T    = 3;                // rows on the normal path
constexpr int NBLK = K / QK8_1_MMQ;   // q8_1 blocks per row (4)
constexpr int NSC  = 10;              // compact rows on the scatter path

const char* type_name(ggml_type t){
    switch(t){
        case GGML_TYPE_IQ3_S:   return "IQ3_S/D4";
        case GGML_TYPE_IQ3_XXS: return "IQ3_XXS/D4";
        case GGML_TYPE_Q5_K:    return "Q5_K/DS4";
        case GGML_TYPE_Q4_K:    return "Q4_K/DS4";
        case GGML_TYPE_Q2_K:    return "Q2_K/D2S6";
        default:                return "?";
    }
}

float sum4_ref(const float* x){
    float s = x[0] + x[1];
    s = s + x[2];
    s = s + x[3];
    return s;
}
float sum16_ref(const float* x){ // offsets 2,1 over 4 lanes
    const float s0 = sum4_ref(x), s1 = sum4_ref(x+4),
                s2 = sum4_ref(x+8), s3 = sum4_ref(x+12);
    return ((s0 + s2) + (s1 + s3));
}
float sum32_ref(const float* x){ // offsets 4,2,1 over 8 lanes
    float s[8];
    for(int l=0;l<8;l++) s[l] = sum4_ref(x + 4*l);
    return (((s[0]+s[4]) + (s[2]+s[6])) + ((s[1]+s[5]) + (s[3]+s[7])));
}
float amax_range(const float* x, int n){
    float m = 0.0f;
    for(int i=0;i<n;i++){ const float a = std::fabs(x[i]); m = (a > m) ? a : m; }
    return m;
}
signed char q_ref(float v){
    // kernel: roundf then implicit float->char store. For finite |r| <= 127
    // every path agrees. If host and device ever disagree on inf/NaN here the
    // test prints the bytes and the engine must add an explicit guard - that
    // disagreement would be a real cross-tier bug, not a test artifact.
    return (signed char)(int)roundf(v);
}

void ref_block(mmq_q8_1_ds_layout lay, const float* x, block_q8_1_mmq* out){
    std::memset(out, 0, sizeof(*out));
    if(lay == MMQ_Q8_1_DS_LAYOUT_D4 || lay == MMQ_Q8_1_DS_LAYOUT_DS4){
        for(int j=0;j<4;j++){
            const float* xb = x + j*32;
            const float amax  = amax_range(xb, 32);
            const float d_inv = 127.0f / amax;
            const float d     = 1.0f / d_inv;
            for(int i=0;i<32;i++) out->qs[j*32+i] = q_ref(xb[i]*d_inv);
            if(lay == MMQ_Q8_1_DS_LAYOUT_D4) out->d4[j] = d;
            else out->ds4[j] = __floats2half2_rn(d, sum32_ref(xb));
        }
    } else { // D2S6
        for(int g=0;g<2;g++){
            const float* xb = x + g*64;
            const float amax  = amax_range(xb, 64);
            const float d_inv = 127.0f / amax;
            const float d     = 1.0f / d_inv;
            for(int i=0;i<64;i++) out->qs[g*64+i] = q_ref(xb[i]*d_inv);
            out->d2s6[g] = __float2half_rn(d);
            for(int h=0;h<4;h++){ // sums per 16; stored only while iqs < 96
                const int gi = g*4 + h;
                if(gi >= 6) continue;
                out->d2s6[2+gi] = __float2half_rn(sum16_ref(x + g*64 + h*16));
            }
        }
    }
}

void report(const char* what, const block_q8_1_mmq& e, const block_q8_1_mmq& g,
            const float* x, int& budget){
    if(std::memcmp(&e, &g, sizeof(e)) == 0) return;
    if(budget > 0){
        printf("act_q81: %s MISMATCH x=[%.6g %.6g %.6g %.6g]\n", what,
               (double)x[0], (double)x[1], (double)x[2], (double)x[3]);
        for(int i=0;i<QK8_1_MMQ;i++) if(e.qs[i] != g.qs[i]){
            printf("  qs[%d] ref=%d got=%d\n", i, (int)e.qs[i], (int)g.qs[i]);
            break;
        }
        const unsigned char* ue = (const unsigned char*)&e;
        const unsigned char* ug = (const unsigned char*)&g;
        for(int i=0;i<(int)sizeof(e)-QK8_1_MMQ;i++) if(ue[i] != ug[i]){
            printf("  union byte %d ref=%02x got=%02x\n", i, ue[i], ug[i]);
            break;
        }
        --budget;
    }
}

bool run_normal(ggml_type type, const std::vector<std::vector<float>>& rows,
                const char* tag, const std::vector<int32_t>& ids, int& show){
    const mmq_q8_1_ds_layout lay = mmq_get_q8_1_ds_layout(type);
    std::vector<float> hx((size_t)K*T);
    for(int t=0;t<T;t++)
        std::memcpy(&hx[(size_t)K*t], rows[(size_t)t].data(), K*sizeof(float));
    std::vector<block_q8_1_mmq> ref((size_t)T*NBLK);
    for(int t=0;t<T;t++)
        for(int k=0;k<NBLK;k++)
            // block k of a row covers the row slice [k*QK8_1_MMQ, ...):
            ref_block(lay, rows[(size_t)ids[t]].data() + (size_t)k*QK8_1_MMQ,
                      &ref[(size_t)k*T + t]);

    float* dx = nullptr; int32_t* dids = nullptr; block_q8_1_mmq* dy = nullptr;
    const size_t yb = sizeof(block_q8_1_mmq)*(size_t)T*NBLK;
    if(cudaMalloc((void**)&dx, hx.size()*sizeof(float)) != cudaSuccess ||
       cudaMalloc((void**)&dids, ids.size()*sizeof(int32_t)) != cudaSuccess ||
       cudaMalloc((void**)&dy, yb) != cudaSuccess){
        printf("act_q81: %s normal/%s: cudaMalloc failed\n", type_name(type), tag);
        cudaFree(dx); cudaFree(dids); cudaFree(dy);
        return false;
    }
    cudaMemcpy(dx, hx.data(), hx.size()*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dids, ids.data(), ids.size()*sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(dy, 0xAA, yb);
    quantize_mmq_q8_1_cuda(dx, dids, dy, type,
                           /*ne00=*/K, /*s01=*/K, /*s02=*/0, /*s03=*/0,
                           /*ne0=*/K, /*ne1=*/T, /*ne2=*/1, /*ne3=*/1,
                           /*stream=*/0);
    std::vector<block_q8_1_mmq> got((size_t)T*NBLK);
    cudaMemcpy(got.data(), dy, yb, cudaMemcpyDeviceToHost);
    const cudaError_t err = cudaGetLastError();
    cudaDeviceSynchronize();
    cudaFree(dx); cudaFree(dids); cudaFree(dy);
    if(err != cudaSuccess){
        printf("act_q81: %s normal/%s: launch error %s\n",
               type_name(type), tag, cudaGetErrorString(err));
        return false;
    }
    bool bad = false;
    for(int t=0;t<T;t++)
        for(int k=0;k<NBLK;k++){
            const size_t i = (size_t)k*T + t;
            if(std::memcmp(&ref[i], &got[i], sizeof(ref[i])) != 0) bad = true;
            report("normal", ref[i], got[i],
                   rows[(size_t)ids[t]].data() + (size_t)k*QK8_1_MMQ, show);
        }
    printf("act_q81: %s normal %-8s: %s\n", type_name(type), tag, bad?"FAIL":"ok");
    return !bad;
}

bool run_scatter(ggml_type type, const std::vector<std::vector<float>>& rows,
                 const char* tag, const std::vector<int32_t>& ids, int& show){
    // single token, NS compact rows; ids maps slot -> compact row
    const mmq_q8_1_ds_layout lay = mmq_get_q8_1_ds_layout(type);
    std::vector<float> hx(rows[0].begin(), rows[0].end()); // one token row
    std::vector<block_q8_1_mmq> ref((size_t)NSC*NBLK);
    for(size_t i=0;i<ref.size();i++)
        std::memset(&ref[i], 0xAA, sizeof(ref[i]));        // untouched rows
    for(int s=0;s<NSC;s++)
        for(int k=0;k<NBLK;k++)
            ref_block(lay, rows[0].data() + (size_t)k*QK8_1_MMQ,
                      &ref[(size_t)k*NSC + ids[s]]);

    float* dx = nullptr; int32_t* dids = nullptr; block_q8_1_mmq* dy = nullptr;
    const size_t yb = sizeof(block_q8_1_mmq)*(size_t)NSC*NBLK;
    if(cudaMalloc((void**)&dx, hx.size()*sizeof(float)) != cudaSuccess ||
       cudaMalloc((void**)&dids, ids.size()*sizeof(int32_t)) != cudaSuccess ||
       cudaMalloc((void**)&dy, yb) != cudaSuccess){
        printf("act_q81: %s scatter/%s: cudaMalloc failed\n", type_name(type), tag);
        cudaFree(dx); cudaFree(dids); cudaFree(dy);
        return false;
    }
    cudaMemcpy(dx, hx.data(), hx.size()*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dids, ids.data(), ids.size()*sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(dy, 0xAA, yb);
    quantize_scatter_mmq_q8_1_cuda(dx, dids, dy, type,
                                   /*ne00=*/K, /*stride_token=*/K, /*ne0=*/K,
                                   /*n_tokens=*/1, /*n_rows=*/NSC,
                                   /*n_expert_used=*/(int)ids.size(), /*stream=*/0);
    std::vector<block_q8_1_mmq> got((size_t)NSC*NBLK);
    cudaMemcpy(got.data(), dy, yb, cudaMemcpyDeviceToHost);
    const cudaError_t err = cudaGetLastError();
    cudaDeviceSynchronize();
    cudaFree(dx); cudaFree(dids); cudaFree(dy);
    if(err != cudaSuccess){
        printf("act_q81: %s scatter/%s: launch error %s\n",
               type_name(type), tag, cudaGetErrorString(err));
        return false;
    }
    bool bad = false;
    for(int k=0;k<NBLK;k++)
        for(int s=0;s<NSC;s++){
            const size_t i = (size_t)k*NSC + s;
            if(std::memcmp(&ref[i], &got[i], sizeof(ref[i])) != 0) bad = true;
            report("scatter", ref[i], got[i], rows[0].data() + (size_t)k*QK8_1_MMQ, show);
        }
    printf("act_q81: %s scatter/%s: %s\n", type_name(type), tag, bad?"FAIL":"ok");
    return !bad;
}

} // namespace

bool act_q81_selftest(){
    const ggml_type types[] = { GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS,
                                GGML_TYPE_Q5_K,  GGML_TYPE_Q4_K,
                                GGML_TYPE_Q2_K };
    std::vector<std::vector<float>> rows;
    std::vector<float> r(K);
    std::mt19937 rng(0xC0FFEEu);
    for(int i=0;i<K;i++){                         // powers of two: exact d
        const int e = (int)(i%25) - 12;
        r[i] = std::ldexp((float)((int)(i%7) - 3), e);
    }
    rows.push_back(r);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for(int i=0;i<K;i++) r[i] = nd(rng);          // gaussian
    rows.push_back(r);
    for(int i=0;i<K;i++)                          // all-zero sub-blocks
        r[i] = ((i/32)%3 == 0) ? 0.0f : ((i&1) ? 1e-2f : -4.0e5f);
    rows.push_back(r);
    for(int i=0;i<K;i++)                          // denormals
        r[i] = std::nextafter(0.0f, 1.0f) * (float)(1 + (int)(i%13));
    rows.push_back(r);

    bool ok = true;
    int show = 4;
    for(ggml_type t : types){
        if(!run_normal(t, rows, "identity", { 0, 1, 2 }, show)) ok = false;
        if(!run_normal(t, rows, "perm",     { 2, 0, 0 }, show)) ok = false;
        if(!run_scatter(t, rows, "perm",
                        { 0,1,2,3,4,5,6,7,8,9 }, show)) ok = false;
        if(!run_scatter(t, rows, "dup",
                        { 4,4,4,4,4,4,4,4,4,4 }, show)) ok = false;
    }
    printf("act_q81: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace ktest
