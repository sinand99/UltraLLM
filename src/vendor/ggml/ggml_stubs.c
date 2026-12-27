/* fnx: ggml_stubs.c
 * ggml.c API symbols needed by the MMQ port (P11-E): ggml_abort plus the type
 * size tables. The size functions are case-for-case identical to
 * src/vendor/ggml/ggml_compat.cpp. Compiled as C.
 */
#include "ggml.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>

size_t ggml_type_size(enum ggml_type type) {
    switch (type) {
    case GGML_TYPE_F32:     return sizeof(float);
    case GGML_TYPE_F16:     return sizeof(ggml_fp16_t);
    case GGML_TYPE_BF16:    return sizeof(ggml_bf16_t);
    case GGML_TYPE_Q1_0:    return sizeof(block_q1_0);
    case GGML_TYPE_Q2_0:    return sizeof(block_q2_0);
    case GGML_TYPE_TQ1_0:   return sizeof(block_tq1_0);
    case GGML_TYPE_TQ2_0:   return sizeof(block_tq2_0);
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
    case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
    case GGML_TYPE_IQ2_XS:  return sizeof(block_iq2_xs);
    case GGML_TYPE_IQ2_S:   return sizeof(block_iq2_s);
    case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
    case GGML_TYPE_IQ3_S:   return sizeof(block_iq3_s);
    case GGML_TYPE_IQ1_S:   return sizeof(block_iq1_s);
    case GGML_TYPE_IQ1_M:   return sizeof(block_iq1_m);
    case GGML_TYPE_IQ4_NL:  return sizeof(block_iq4_nl);
    case GGML_TYPE_IQ4_XS:  return sizeof(block_iq4_xs);
    default: GGML_ABORT("invalid type %d", (int)type);
    }
}

int64_t ggml_blck_size(enum ggml_type type) {
    switch (type) {
    case GGML_TYPE_F32:
    case GGML_TYPE_F16:
    case GGML_TYPE_BF16:
        return 1;
    case GGML_TYPE_Q1_0:    return QK1_0;
    case GGML_TYPE_Q2_0:    return QK2_0;
    case GGML_TYPE_MXFP4:   return QK_MXFP4;
    case GGML_TYPE_NVFP4:   return QK_NVFP4;
    case GGML_TYPE_IQ4_NL:  return QK4_NL;
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q8_1:
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_Q8_K:
    case GGML_TYPE_TQ1_0:
    case GGML_TYPE_TQ2_0:
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ1_S:
    case GGML_TYPE_IQ1_M:
    case GGML_TYPE_IQ4_XS:
        return QK_K;
    default: GGML_ABORT("invalid type %d", (int)type);
    }
}

GGML_NORETURN void ggml_abort(const char * file, int line, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "GGML abort: %s:%d: ", file, line);
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
    abort();
}

/* Names for the type-name printer in the MMQ port (moe_mmq.cu error paths).
 * Only the types this build can reach get real names; everything else prints
 * as its numeric id (the caller prints "(int)type" alongside). */
const char * ggml_type_name(enum ggml_type type) {
    switch (type) {
    case GGML_TYPE_F32:    return "f32";
    case GGML_TYPE_F16:    return "f16";
    case GGML_TYPE_BF16:   return "bf16";
    case GGML_TYPE_Q2_0:   return "q2_0";
    case GGML_TYPE_Q8_0:   return "q8_0";
    case GGML_TYPE_Q8_1:   return "q8_1";
    case GGML_TYPE_IQ2_S:  return "iq2_s";
    case GGML_TYPE_IQ3_XXS: return "iq3_xxs";
    case GGML_TYPE_IQ3_S:  return "iq3_s";
    case GGML_TYPE_IQ4_NL: return "iq4_nl";
    case GGML_TYPE_IQ4_XS: return "iq4_xs";
    default: return "unknown";
    }
}