// src/core/prefill/staged_group_rule.hpp - VERBATIM port of Strata
// include/strata/prefill/staged_group_rule.hpp (row 1.3; namespace strata
// -> fnx). Rule + test only per the §11/§14 opt-in rule; our engine is
// the MMQ-equivalent path with no fused staged entry, so no call site.
//
// Whether the staged walk (prompt chunks below stream_all_min()) runs a layer's MMQ groups through
// the batched group entry (fused::group_bounds + experts_native, prefill.cpp fz_staged) in place of MMQ's per-row quantize / gather / gate-up / SwiGLU / down.
//
// On NVIDIA the entry is the default wherever the card's own fused rule takes the expert formats (native_supported: the 80-SM rule); on AMD (a HIP build) it is not yet: a HIP build keeps
// MMQ's staged walk unless the fused switch is named. The fused switch set to anything else non-empty turns it off in both builds (native_supported answers false then as well).
// Pure function: no GPU, no environment read here (the caller passes getenv's answer).
#pragma once

namespace fnx::prefill {

inline bool staged_group_entry_default(bool hip_build, const char* pf_fused) {
    if (pf_fused != nullptr && pf_fused[0] != '\0') return pf_fused[0] == '1';
    return !hip_build;
}

}  // namespace fnx::prefill
