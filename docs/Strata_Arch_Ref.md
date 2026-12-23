# Strata device-residency pattern (extracted for UltraLLM P11-D D2)

## Summary

Strata's verify/decode path keeps the **entire layer chain in one device arena** allocated once at init, then captures the whole window (all layers) as a single CUDA graph (`record_window` per token-count T). There is **no host elementwise and no pageable memcpy inside the step**: every crossing of the CPU/MoE boundary is either (a) a device kernel writing into **device-mapped pinned host memory** (`cudaHostAlloc(Mapped)`, device pointer obtained), or (b) a device kernel reading mapped host memory back into the arena, gated by device-side flag-spin kernels. Residual/hc combine is **in-place on the device residual** (`a.R = a.R_out = Rt(t)`).

## 1. Where the chain tensors live — one device arena, fixed addresses

`third-party/Strata/src/core/verify.cpp:1078-1123` — the whole chain is a bump-carve of **one `cudaMalloc`**:

```cpp
// verify.cpp:1078  ---- the device arena: the same sequence counted, then carved
auto carve = [&](Bump& b) {
    ... R_ = b.take<float>(T * HC * N);
    mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
    inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
    lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
    ... attn_ = b.take<float>(T * NH * HD); ... shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); ...
};
Bump count; carve(count);
if (cudaMalloc(&arena_, count.used) != cudaSuccess) { ... }   // verify.cpp:1119
```

Every intermediate is a device pointer into that arena: residual `R_` (row helper `Rt(t)` at `verify.cpp:1366`), hc-mixed `mixed_` (FFN/attn input `xm = mixed_ + tb*N` at `verify.cpp:1636`), block out `bo_`, injects `inj_/inj2_`, per-layer projections `qkv_L_/h_L_/gate_L_…`, MoE parts `parts_/hit_out_/shared_`. Nothing host-resident.

Graph capture wraps the layer loop: `verify.cpp:2775` `cudaStreamBeginCapture(cs_, ...)` → `record_window(T, cs_, rerr)` (`:2785`) → instantiate (`:2897`, `cudaGraphInstantiateFlagUseNodePriority`) → replay `cudaGraphLaunch(exec_t, cs_)` (`:3233`, `:3390`). Because the arena is allocated **once in init** and never reallocated, every captured node keeps a fixed address; per-token offsets are compile-time pointer arithmetic (`Rt(t)`, `bo_ + t*N`).

Chain function signatures take device pointers directly — e.g. the hc read (`third-party/Strata/include/strata/kernels/fused_gr.hpp:26-56`):

```cpp
struct FusedGrArgs {
    const float* R = nullptr;   // (hc, n_embd), read by `down`; `up` updates it in place when apply
    float* R_out = nullptr;     // == R for the in-place update
    ...
    float* inject_out = nullptr; ///< hc floats
    float* mixed = nullptr;      ///< n_embd
```

and `bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, ...)` (`fused_gr.hpp:78-79`; kernel in `src/kernels/cuda/fused_gr.cu:3033`). The older one-launch form is `void hc_read(float* R, const float* bo_prev, const float* inj_prev, const float* w_norm, const Q8S& w_down, const Q8S& w_up, const uint16_t* w_inj, float eps, float* mixed, float* inject, float* scratch, unsigned* err, int T, void* st, void* q8 = nullptr)` (`src/split/src/kernels.hpp:69`, impl `src/split/src/kernels.cu:1193`, device code `src/split/src/hc.cuh`). Call sites in the decode engine pass arena/device pointers: `third-party/Strata/src/split/src/engine.cu:934` `hc_read(R, b.bo_a, b.inj_a, L.hc_norm[1], ..., b.mixed, b.inj_f, b.hcs, b.ring.err, T, ...)`.

## 2. CPU MoE experts: how bytes cross PCIe, and what's graph-visible

All host-visible buffers come from a `mapped()` helper — `cudaHostAlloc(Mapped|Portable)` + device pointer — allocated once at init (`verify.cpp:511-521`; the whole set at `verify.cpp:972-988`, incl. `h_x_/m_x_` = T×N activation window and `h_ymiss_/m_ymiss_` = T×K×N expert-output window).

**D2H (no memcpy — a kernel):** after routing, a device kernel writes the mixed activation + ids + weights **into mapped host memory** and rings a host-visible flag:
```cpp
// verify.cpp:2277
doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                 m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
```
(kernel: `src/kernels/cuda/elementwise.cu:311 doorbell_publish_kernel`; residency-aware variant `doorbell_publish_res` `:385`, used at `verify.cpp:2281`). The CPU pool then works from `h_x_ + tb*N` / `h_ids_` and writes its expert rows into `h_ymiss_` (`verify.cpp:3507`, `:4797`, `:5364` — `pool(user, h_x_ + tb*N, h_ids_ + tb*K, n, ss.k, h_ymiss_, l)`).

**H2D re-inject (also a kernel):** the graph waits on a device spin kernel for the pool's ring flag, then a device copy kernel pulls only the CPU rows back into the arena's `parts_`:
```cpp
// verify.cpp:2441-2442
wait_flag_ge(m_flag_, ring, cs);           // the CPU's share is in the mapped rows
// verify.cpp:2454
copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                      p_dst, p_counts + 1, cs);
```
(`copy_rows_from_mapped` = `__global__ copy_rows_from_mapped_kernel` reading `volatile float4*` from mapped host, `src/kernels/cuda/elementwise.cu:238,279`; fused wait+copy variant `copy_rows_from_mapped_after` used at `:2451`; `copy_or_zero_from_mapped` at `:2437`.) `parts_out` is `parts_ + tb*K*N` (`verify.cpp:2375`), i.e. straight back into the device arena. The GPU-computed "hit" rows never cross PCIe — they're added by the combine (`moe_hit_add` `:2467`, or folded into `native_moe_combine_multi_hits_*` `:2474-2487`).

The only plain `cudaMemcpyAsync` inside the step is the **expert-weights** DMA on a separate copy stream (`Verifier::fetch_dma`, `verify.cpp:3770-3791`, `cudaMemcpyAsync(..., cudaMemcpyHostToDevice, v->copy_)`), which lands into the device `staging_` arena (`carve` at `:1108`) and is released to the graph by flag-B host-function ordering (`:3793 publish_plan` raises `h_flagA_`). Expert *activations/results* never use memcpy. (Split-stage hand-off of the residual itself also uses mapped copies: `copy_from_mapped(hout, R_, T*HC*N)` at `verify.cpp:2537-2539` and the matching `copy_from_mapped(R_, hin, ...)` at `:1455-1457` — mapped host, still graph-safe.)

## 3. hc/residual combine: in-place on the device residual

The combine is the fused gated-residual read, called once per layer half with **R == R_out**:
```cpp
// verify.cpp:1602-1622  (gr_read_group)
a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
...
return fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs, ...);
```
Its contract (`include/strata/kernels/fused_gr.hpp:9-12`): `fused_gr_down` computes `R' = R + bo_prev * 2 sigmoid(inj_prev / hc)` + norm/down/inject; `fused_gr_up` does "`R <- R' in place for this block's columns (when apply)`" and emits `mixed`. So the previous half's residual write is **folded into the next read**, in-place, device-only. Call sites: `gr_read_group(0, pending, inj2_, inj_)` (`:1626`), `gr_read_group(1, true, inj_, inj2_)` (`:2191`). The standalone write is `gr_write(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out, void* stream)` (`src/kernels/cuda/gr.cu:512`, native kernel `native_gr_post`), invoked with `R_out == R` at `verify.cpp:2513-2514`: `gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs)`. The MoE/attn outputs land in `bo_` via `native_moe_combine_multi(parts, w_, shared_, bo_ + tb*N, ...)` (`verify.cpp:2486`), which the *next* `fused_gr_read_multi` folds in — so no combine ever runs on the host.

## Pattern to copy (acceptance)

1. **Buffer ownership:** one bump-carved `cudaMalloc` arena per window shape, allocated once at init, never reallocated; residual/act/expert-part pointers are fixed offsets in it (`verify.cpp:1078-1123`).
2. **Crossings:** host-visible state is only `cudaHostAlloc(Mapped)` buffers + flags; every D2H/H2D inside the captured step is a **device kernel** touching mapped host memory (`doorbell_publish_kernel`, `copy_rows_from_mapped_kernel`), never a host-side memcpy or host compute.
3. **Graph:** whole layer loop captured per T, replayed by `cudaGraphLaunch`; correctness across replays comes solely from arena address stability + device-side flag spin kernels (`wait_flag_ge`) instead of host sync.
4. **Combine:** hc/residual merge is a device kernel that updates R in place (`R_out == R`) with the previous block output folded into the next read — the chain never materializes a merged residual off-device.