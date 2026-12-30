// src/core/prefill/small_card_rule.hpp - VERBATIM port of Strata's
// small-card prompt-path rule from include/strata/core/sm120_series.hpp
// (lines 124-166; row 1.3 A3, owner 2026-12-30: "port the same
// STRATA_PF_SMALL env var to our engine"). namespace strata -> fnx; the
// env-var names in the comments are Strata's; our engine reads
// FNX_PF_SMALL / FNX_PREFILL_LAYER_MAJOR with the same semantics.
// Pure: no GPU, no environment read here (the caller passes getenv's answer).
#pragma once

#include <cstdlib>

namespace fnx {

/// STRATA_PREFILL_LAYER_MAJOR (#3976: the layer-major prompt walk, which reads each layer's streamed experts once per super-chunk instead of once
/// per chunk; another summation order of the routed experts, so KL-checked, not bitwise) when the user set nothing: OFF everywhere (owner's yes 2026-11-02).
/// It was ON for a CUDA layer split (`stages` = the number of GPUs the prompt path runs on, 2 or more; measured 2026-10-24 on 2x RTX A4000 with IQ3_XXS and
/// streamed experts only), but on 2x RTX A6000 (IQ3_S, MTP, three residency levels) the chunk-major path reads a 32K prompt 37-55% sooner and is level at 8K
/// (DF2-MGPU, boston).  The one place the walk wins by default is the single-card small-cache rule (small_card_prompt_path below), which sets
/// STRATA_PREFILL_LAYER_MAJOR=1 itself.  STRATA_PREFILL_LAYER_MAJOR=1 still turns it on, "0" off, by hand, on any build that has it.  The parameters stay so that
/// the callers and the resolve rule below keep their shape.  The engine adds its own per-prompt declines (image prompts, KVA, a batch read that yields,
/// a peer GPU, no VRAM for a super-chunk): those read the chunk-major path as before.
inline bool prefill_layer_major_default(bool /*hip*/, int /*stages*/, bool /*v026*/ = false) { return false; }

/// The answer for STRATA_PREFILL_LAYER_MAJOR given the variable's text (nullptr = unset): any text that starts a number other than 0 is on, "0" (or any
/// text that reads as 0) is off, both win over everything; unset or empty is the rule above.  An explicit "1" is honoured on one GPU too (the
/// opt-in of the first ports); a HIP build still declines at run time.
inline bool prefill_layer_major_resolve(const char* env, bool hip, int stages, bool v026 = false) {
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return prefill_layer_major_default(hip, stages, v026);
}

/// The small-card prompt path (owner's yes 2026-11-02; DF2-MEM, phaseA-tests/blackwell/RESULTS-DF2MEM.md sections 5-10).  On one CUDA card whose expert
/// cache is small, the default prompt path has to read prompts in chunks below 8,192 tokens and streams every expert again for every chunk; reading them
/// with the unfused experts (STRATA_PF_FUSED=0) and, from two chunks on, with the layer-major walk (each layer read once per super-chunk) is faster:
/// IQ3_S on an RTX PRO 5000 with the cache held to ~1.3K / ~1.6K / ~1.9K engine slots (default chunks 2048 / 3840 / 5888): time to first token of a 20K / 32K
/// prompt -44% / -50%, -41% / -42%, -14% / -12%; from a default chunk of 8,192 on (2.3K slots and up) the default
/// path wins and the same change costs +1..+25%.  Not bitwise (first-token KL against the FP16 prompt path 0.012-0.018 for every path including the default;
/// top-1 47 of 48), hence the owner's yes.  `default_chunk` is the chunk the DEFAULT path got from the cache sizing (0: none, e.g. no borrowing or an
/// explicit --prefill).  One GPU, CUDA, a native (IQ) pack only (what was measured), not under STRATA_DEFAULTS=026.  The user's own variables win both ways:
/// `fused_env_set` (STRATA_PF_FUSED named, either value) leaves the expert path alone and with it the walk (a fused layout declines it anyway);
/// `lm_env_set` (STRATA_PREFILL_LAYER_MAJOR named) leaves the walk alone.
struct SmallCardPromptPath {
    bool fused_off = false;     ///< read the prompt with the unfused experts (STRATA_PF_FUSED=0 as far as the engine is concerned)
    bool layer_major = false;   ///< and take the layer-major walk for a prompt of two chunks or more (STRATA_PREFILL_LAYER_MAJOR=1)
    bool any() const { return fused_off || layer_major; }
};
inline constexpr long long kSmallCardChunkBelow = 8192;
inline SmallCardPromptPath small_card_prompt_path(long long default_chunk, bool hip, int stages, bool native_pack, bool v026, bool fused_env_set,
                                                  bool lm_env_set) {
    SmallCardPromptPath r;
    if (hip || v026 || !native_pack || stages > 1 || default_chunk <= 0 || default_chunk >= kSmallCardChunkBelow) return r;
    if (fused_env_set) return r;
    r.fused_off = true;
    r.layer_major = !lm_env_set;
    return r;
}

}  // namespace fnx
