#pragma once
/* fnx glue: implements the handful of ggml API symbols that ggml-quants.c
   references but that normally live in ggml.c (which we do not compile). */
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

size_t ggml_type_size(enum ggml_type type);
int64_t ggml_blck_size(enum ggml_type type);
size_t ggml_row_size(enum ggml_type type, int64_t ne);

void ggml_quantize_init(enum ggml_type type);
void ggml_quantize_free(void);
bool ggml_quantize_requires_imatrix(enum ggml_type type);

size_t ggml_quantize_chunk(enum ggml_type type,
                           const float *src, void *dst,
                           int64_t start, int64_t nrows,
                           int64_t n_per_row, const float *imatrix);

const struct ggml_type_traits *ggml_get_type_traits(enum ggml_type type);

#ifdef __cplusplus
}
#endif