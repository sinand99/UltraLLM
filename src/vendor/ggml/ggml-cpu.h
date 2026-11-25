#pragma once
/* fnx shim for ggml-cpu.h.
 * The vendored ggml-quants.c is the scalar reference implementation; it needs
 * nothing from the real CPU-backend header. Keeping this empty avoids pulling
 * CPU-backend (C++) internals into the C build. */