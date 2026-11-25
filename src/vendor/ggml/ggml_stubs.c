/* fnx: ggml_stubs.c
 * Supplies ggml_abort, the one ggml.c symbol that ggml-quants.c requires and
 * that ggml_compat.cpp does not already provide. Compiled as C.
 */
#include "ggml.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>

GGML_NORETURN void ggml_abort(const char * file, int line, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "GGML abort: %s:%d: ", file, line);
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
    abort();
}