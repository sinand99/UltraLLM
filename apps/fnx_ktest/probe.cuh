// apps/ktest/probe.cuh - fast-math accuracy probes for this box's sm_86.
// Compiled with the SAME flags the engine uses (fnx.common.props: FastMath,
// compute_86/sm_86), so what this prints is what the engine kernels compute.
#pragma once

namespace ktest {

    // Prints max error of the project-configured expf() and the explicit
    // __expf()/exp2f-rewrite sigmoid paths vs a host double reference, over
    // x in [-40, 40] (the hc mix gate range is |x| < ~50).
    // Returns 0 always - it is a measurement, not a gate.
    int probe_fastmath();

} // namespace ktest
