// verify.h - P11-D D10b: whole-step Verifier for T=1 decode (plan v8 §2d).
// Strata counterpart: src/core/verify.cpp + src/kernels/cuda/verify_kernels.cu.
//
// D10b structure (locked in Progress.md, D10 ledger):
//   per token: host eager seeds (embedding dequant+H2D, PLE rows, mapped
//   step block) -> ONE graph replay covering all 48 layers on the native
//   stream; MoE boundaries are in-graph wait_flag_ge nodes + host service
//   loop on the experts stream; head top1 writes the id into the mapped
//   block and publishes. Zero streamSync per token (doorbell spins only).
//
// C1 (this commit): step-shape harness selftest only - capture,
// instantiate, helper-thread launch, ring service, payload verify.
// C2: capture-aware inline recording in the existing module chains.
// C3: the engine walk + token loop behind FNX_GRAPH_DECODE (default off).
#pragma once

namespace fnx {
    namespace verify {

        // FNX_GRAPH_DECODE=1 opts in; default OFF until the engine gate
        // (ids 16/16 vs eager + KL band) is green.
        bool enabled();

        // Selftest of the step plumbing (no engine state touched).
        // Prints one "verify step graph:" line. Latched: runs once.
        bool step_graph_selftest();

    } // namespace verify
} // namespace fnx
