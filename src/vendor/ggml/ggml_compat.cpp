#include "ggml_compat.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include <string.h>

// Cast a typed ggml dequantizer (const block_X* -> void) to the generic
// ggml_to_float_t (const void* -> void) signature used by ggml_type_traits.
#define TOF(fn) ((ggml_to_float_t)(fn))

size_t ggml_type_size(enum ggml_type type) {
    switch (type) {
    case GGML_TYPE_F32:     return sizeof(float);
    case GGML_TYPE_F16:     return sizeof(ggml_fp16_t);
    case GGML_TYPE_BF16:    return sizeof(ggml_bf16_t);
    case GGML_TYPE_Q1_0:    return sizeof(block_q1_0);
    case GGML_TYPE_Q2_0:    return sizeof(block_q2_0);
    case GGML_TYPE_Q4_0:    return sizeof(block_q4_0);
    case GGML_TYPE_Q4_1:    return sizeof(block_q4_1);
    case GGML_TYPE_Q5_0:    return sizeof(block_q5_0);
    case GGML_TYPE_Q5_1:    return sizeof(block_q5_1);
    case GGML_TYPE_Q8_0:    return sizeof(block_q8_0);
    case GGML_TYPE_Q8_1:    return sizeof(block_q8_1);
    case GGML_TYPE_MXFP4:   return sizeof(block_mxfp4);
    case GGML_TYPE_NVFP4:   return sizeof(block_nvfp4);
    case GGML_TYPE_F8_E4M3: return sizeof(ggml_fp8_e4m3_t);
    case GGML_TYPE_Q2_K:    return sizeof(block_q2_K);
    case GGML_TYPE_Q3_K:    return sizeof(block_q3_K);
    case GGML_TYPE_Q4_K:    return sizeof(block_q4_K);
    case GGML_TYPE_Q5_K:    return sizeof(block_q5_K);
    case GGML_TYPE_Q6_K:    return sizeof(block_q6_K);
    case GGML_TYPE_Q8_K:    return sizeof(block_q8_K);
    case GGML_TYPE_TQ1_0:   return sizeof(block_tq1_0);
    case GGML_TYPE_TQ2_0:   return sizeof(block_tq2_0);
    case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
    case GGML_TYPE_IQ2_XS:  return sizeof(block_iq2_xs);
    case GGML_TYPE_IQ2_S:   return sizeof(block_iq2_s);
    case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
    case GGML_TYPE_IQ3_S:   return sizeof(block_iq3_s);
    case GGML_TYPE_IQ1_S:   return sizeof(block_iq1_s);
    case GGML_TYPE_IQ1_M:   return sizeof(block_iq1_m);
    case GGML_TYPE_IQ4_NL:  return sizeof(block_iq4_nl);
    case GGML_TYPE_IQ4_XS:  return sizeof(block_iq4_xs);
    case GGML_TYPE_I8:      return sizeof(int8_t);
    case GGML_TYPE_I16:     return sizeof(int16_t);
    case GGML_TYPE_I32:     return sizeof(int32_t);
    case GGML_TYPE_I64:     return sizeof(int64_t);
    case GGML_TYPE_F64:     return sizeof(double);
    default:                return 0;
    }
}

int64_t ggml_blck_size(enum ggml_type type) {
    switch (type) {
    case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
    case GGML_TYPE_I8: case GGML_TYPE_I16: case GGML_TYPE_I32:
    case GGML_TYPE_I64: case GGML_TYPE_F64: case GGML_TYPE_F8_E4M3:
        return 1;
    case GGML_TYPE_Q1_0:  return QK1_0;
    case GGML_TYPE_Q2_0:  return QK2_0;
    case GGML_TYPE_Q4_0:  return QK4_0;
    case GGML_TYPE_Q4_1:  return QK4_1;
    case GGML_TYPE_Q5_0:  return QK5_0;
    case GGML_TYPE_Q5_1:  return QK5_1;
    case GGML_TYPE_Q8_0:  return QK8_0;
    case GGML_TYPE_Q8_1:  return QK8_1;
    case GGML_TYPE_MXFP4: return QK_MXFP4;
    case GGML_TYPE_NVFP4: return QK_NVFP4;
    case GGML_TYPE_IQ4_NL: return QK4_NL;
    default:              return QK_K; /* all K & IQ super-blocks */
    }
}

size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    int64_t bs = ggml_blck_size(type);
    if (bs <= 0) return 0;
    return (size_t)(ne / bs) * ggml_type_size(type);
}

void ggml_quantize_init(enum ggml_type type) {
    switch (type) {
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ1_S:
    case GGML_TYPE_IQ1_M:  iq2xs_init_impl(type); break;
    case GGML_TYPE_IQ3_XXS: iq3xs_init_impl(256); break;
    case GGML_TYPE_IQ3_S:   iq3xs_init_impl(512); break;
    default: break;
    }
}

void ggml_quantize_free(void) {
    iq2xs_free_impl(GGML_TYPE_IQ2_XXS);
    iq2xs_free_impl(GGML_TYPE_IQ2_XS);
    iq2xs_free_impl(GGML_TYPE_IQ2_S);
    iq2xs_free_impl(GGML_TYPE_IQ1_S);
    iq2xs_free_impl(GGML_TYPE_IQ1_M);
    iq3xs_free_impl(256);
    iq3xs_free_impl(512);
}

bool ggml_quantize_requires_imatrix(enum ggml_type type) {
    return type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
        type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M;
}

size_t ggml_quantize_chunk(enum ggml_type type, const float* src, void* dst,
    int64_t start, int64_t nrows, int64_t n_per_row,
    const float* imatrix) {
    const float* s = src + start * n_per_row;
    char* d = (char*)dst + start * ggml_row_size(type, n_per_row);
    switch (type) {
    case GGML_TYPE_Q1_0:  return quantize_q1_0(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_Q2_0:  return quantize_q2_0(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_Q4_0:  return quantize_q4_0(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_Q4_1:  return quantize_q4_1(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_Q5_0:  return quantize_q5_0(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_Q5_1:  return quantize_q5_1(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_Q8_0:  return quantize_q8_0(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_MXFP4: return quantize_mxfp4(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_NVFP4: return quantize_nvfp4(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_F8_E4M3: return quantize_f8_e4m3(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_Q2_K:  return quantize_q2_K(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_Q3_K:  return quantize_q3_K(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_Q4_K:  return quantize_q4_K(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_Q5_K:  return quantize_q5_K(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_Q6_K:  return quantize_q6_K(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_TQ1_0: return quantize_tq1_0(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_TQ2_0: return quantize_tq2_0(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_IQ2_XXS: return quantize_iq2_xxs(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_IQ2_XS:  return quantize_iq2_xs(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_IQ2_S:   return quantize_iq2_s(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_IQ3_XXS: return quantize_iq3_xxs(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_IQ3_S:   return quantize_iq3_s(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_IQ1_S:   return quantize_iq1_s(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_IQ1_M:   return quantize_iq1_m(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_IQ4_NL:  return quantize_iq4_nl(s, d, nrows, n_per_row, imatrix);
    case GGML_TYPE_IQ4_XS:  return quantize_iq4_xs(s, d, nrows, n_per_row, imatrix);
    default: return 0;
    }
}

// ---- local FP32/FP16/BF16 dequantizers (ggml keeps these in ggml.c) ----

static void dequant_f32_row(const void* x, float* y, int64_t k) {
    memcpy(y, x, (size_t)k * sizeof(float));
}
static void dequant_f16_row(const void* x, float* y, int64_t k) {
    const ggml_fp16_t* s = (const ggml_fp16_t*)x;
    for (int64_t i = 0; i < k; ++i) y[i] = GGML_FP16_TO_FP32(s[i]);
}
static void dequant_bf16_row(const void* x, float* y, int64_t k) {
    const ggml_bf16_t* s = (const ggml_bf16_t*)x;
    for (int64_t i = 0; i < k; ++i) y[i] = GGML_BF16_TO_FP32(s[i]);
}

// ---- type traits table (runtime-initialized, no C99 array designators) ----

static struct ggml_type_traits type_traits[GGML_TYPE_COUNT];
static bool type_traits_ready = false;

static void set_trait(int idx, const char* name, int64_t bs, size_t ts,
    bool quant, ggml_to_float_t tof, ggml_from_float_t ffr) {
    type_traits[idx].type_name = name;
    type_traits[idx].blck_size = bs;
    type_traits[idx].blck_size_interleave = bs;
    type_traits[idx].type_size = ts;
    type_traits[idx].is_quantized = quant;
    type_traits[idx].to_float = tof;
    type_traits[idx].from_float_ref = ffr;
}

static void init_type_traits() {
    if (type_traits_ready) return;
    memset(type_traits, 0, sizeof(type_traits));

    set_trait(GGML_TYPE_F32, "f32", 1, sizeof(float), false, dequant_f32_row, nullptr);
    set_trait(GGML_TYPE_F16, "f16", 1, sizeof(ggml_fp16_t), false, dequant_f16_row, nullptr);
    set_trait(GGML_TYPE_BF16, "bf16", 1, sizeof(ggml_bf16_t), false, dequant_bf16_row, nullptr);
    set_trait(GGML_TYPE_Q1_0, "q1_0", QK1_0, sizeof(block_q1_0), true, TOF(dequantize_row_q1_0), nullptr);
    set_trait(GGML_TYPE_Q2_0, "q2_0", QK2_0, sizeof(block_q2_0), true, TOF(dequantize_row_q2_0), nullptr);
    set_trait(GGML_TYPE_Q4_0, "q4_0", QK4_0, sizeof(block_q4_0), true, TOF(dequantize_row_q4_0), nullptr);
    set_trait(GGML_TYPE_Q4_1, "q4_1", QK4_1, sizeof(block_q4_1), true, TOF(dequantize_row_q4_1), nullptr);
    set_trait(GGML_TYPE_Q5_0, "q5_0", QK5_0, sizeof(block_q5_0), true, TOF(dequantize_row_q5_0), nullptr);
    set_trait(GGML_TYPE_Q5_1, "q5_1", QK5_1, sizeof(block_q5_1), true, TOF(dequantize_row_q5_1), nullptr);
    set_trait(GGML_TYPE_Q8_0, "q8_0", QK8_0, sizeof(block_q8_0), true, TOF(dequantize_row_q8_0), nullptr);
    set_trait(GGML_TYPE_MXFP4, "mxfp4", QK_MXFP4, sizeof(block_mxfp4), true, TOF(dequantize_row_mxfp4), nullptr);
    set_trait(GGML_TYPE_NVFP4, "nvfp4", QK_NVFP4, sizeof(block_nvfp4), true, TOF(dequantize_row_nvfp4), nullptr);
    set_trait(GGML_TYPE_F8_E4M3, "f8_e4m3", 1, sizeof(ggml_fp8_e4m3_t), true, TOF(dequantize_row_f8_e4m3), nullptr);
    set_trait(GGML_TYPE_Q2_K, "q2_K", QK_K, sizeof(block_q2_K), true, TOF(dequantize_row_q2_K), nullptr);
    set_trait(GGML_TYPE_Q3_K, "q3_K", QK_K, sizeof(block_q3_K), true, TOF(dequantize_row_q3_K), nullptr);
    set_trait(GGML_TYPE_Q4_K, "q4_K", QK_K, sizeof(block_q4_K), true, TOF(dequantize_row_q4_K), nullptr);
    set_trait(GGML_TYPE_Q5_K, "q5_K", QK_K, sizeof(block_q5_K), true, TOF(dequantize_row_q5_K), nullptr);
    set_trait(GGML_TYPE_Q6_K, "q6_K", QK_K, sizeof(block_q6_K), true, TOF(dequantize_row_q6_K), nullptr);
    set_trait(GGML_TYPE_Q8_K, "q8_K", QK_K, sizeof(block_q8_K), true, TOF(dequantize_row_q8_K), nullptr);
    set_trait(GGML_TYPE_TQ1_0, "tq1_0", QK_K, sizeof(block_tq1_0), true, TOF(dequantize_row_tq1_0), nullptr);
    set_trait(GGML_TYPE_TQ2_0, "tq2_0", QK_K, sizeof(block_tq2_0), true, TOF(dequantize_row_tq2_0), nullptr);
    set_trait(GGML_TYPE_IQ2_XXS, "iq2_xxs", QK_K, sizeof(block_iq2_xxs), true, TOF(dequantize_row_iq2_xxs), nullptr);
    set_trait(GGML_TYPE_IQ2_XS, "iq2_xs", QK_K, sizeof(block_iq2_xs), true, TOF(dequantize_row_iq2_xs), nullptr);
    set_trait(GGML_TYPE_IQ2_S, "iq2_s", QK_K, sizeof(block_iq2_s), true, TOF(dequantize_row_iq2_s), nullptr);
    set_trait(GGML_TYPE_IQ3_XXS, "iq3_xxs", QK_K, sizeof(block_iq3_xxs), true, TOF(dequantize_row_iq3_xxs), nullptr);
    set_trait(GGML_TYPE_IQ3_S, "iq3_s", QK_K, sizeof(block_iq3_s), true, TOF(dequantize_row_iq3_s), nullptr);
    set_trait(GGML_TYPE_IQ1_S, "iq1_s", QK_K, sizeof(block_iq1_s), true, TOF(dequantize_row_iq1_s), nullptr);
    set_trait(GGML_TYPE_IQ1_M, "iq1_m", QK_K, sizeof(block_iq1_m), true, TOF(dequantize_row_iq1_m), nullptr);
    set_trait(GGML_TYPE_IQ4_NL, "iq4_nl", QK4_NL, sizeof(block_iq4_nl), true, TOF(dequantize_row_iq4_nl), nullptr);
    set_trait(GGML_TYPE_IQ4_XS, "iq4_xs", QK_K, sizeof(block_iq4_xs), true, TOF(dequantize_row_iq4_xs), nullptr);

    type_traits_ready = true;
}

const struct ggml_type_traits* ggml_get_type_traits(enum ggml_type type) {
    init_type_traits();
    if (type <= GGML_TYPE_F32 || type >= GGML_TYPE_COUNT) return nullptr;
    return &type_traits[type];
}