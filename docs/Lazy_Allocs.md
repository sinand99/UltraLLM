## Summary

I enumerated every `cudaMalloc` / `cudaMallocHost` / `cudaHostAlloc` / `cudaHostRegister` in `src/cuda/gemv_quant.cu` (14,033 lines), mapped each to its enclosing function, and traced reachability against the two reserve roots:

- **`reserve_workspaces` (gemv_quant.cu:13390-13600)** — calls: `nat_init`, `ev_pool_init`, `fwht256_selftest`, `probe_buf(2 MiB)`, `tune_buf`, `as_ensure`, `ag_ensure`, `hd_ensure`, `rc_ensure`, `db_init_all`, `step_mapped_init`, `step_go_init`, `step_out_init`, `pin_xy(NAT_PREALLOC,NAT_PREALLOC)`, `rc_inj_pin_ensure`, `top1_ready`, `router_ensure`, `step_moe_init`, `mt_buf(64*10240, 64*16384)` + `mt_stage(64*16384*2)`, `gt_buf(maxT-scaled)` + `cublasCreate`, `moe_pin_ensure(E,FE,maxT,maxT*NU)`, inline `g_moe_bx/by` at `MOE_MAX_BATCH`, `fa_buf`×8 + `fa_host`, `fa2_decode_reserve(24,64)`, inline `g_dCur` at `maxT*E*4`, `kv_dev_reserve`, `kv_stage_reserve`, `fa2_sel_reserve`, `qsa_pool_reserve`, `qs_buf`×3 + `qs_host`, `ht_dev`/`ht_host` (HC chain).
- **`gpu_reserve_all` (forward.cpp:1392-1568)** — `dense_prewarm`, `head_preload`, then `reserve_rung`: `reserve_workspaces`, `gdn_dev_reserve(9-arg)`, `rd_buf_reserve`, then `moe_down_init(slab)`, `gl_pool_reserve(pool)`.

**Six sites can still fire post-pin.** The strongest is `hd_norm_dev` (6829) — a per-tensor-key lazy `cudaMalloc` on the HC inference path that nothing reserves; second is `probe_buf` (2606) and the grow-branches of `mt_buf`/`gt_buf`/`moe_pin_ensure`, whose reserve sizes are keyed to the *planned chunk* (maxT), not to any request a runtime caller can exceed.

Note: `gl_pool_reserve` (gemv_quant.cu:9390) is a **no-op stub** — `gpu_reserve_all`'s `gl_pool_reserve(pool)` reserves nothing; the real grouped-launch regions come from `moe_scratch_alloc` (5785), a bump allocator over the pre-pinned slab segments, which is fail-closed with no `cudaMalloc`.

## Table

| Line | Global(s) | Size guard | Runtime-only? | Runtime caller chain / verdict |
|---|---|---|---|---|
| 722/727/732 | `g_iq[slot].dM/dX/dY` (IQ4_NL) | grows: `need > s.capM`, `cols > s.capX`, `rows > s.capY` | uncertain | `iq4_nl_upload` ← `iq4nl_upload` ← forward `native_upload` at forward.cpp:979 (load/admit) and :1166 (admit-then-gemv path). ⚑ if any tensor is admitted after the pin |
| 1316-1321 | `g_gdState/Hist/WT/Const/gdBuf[9]` | fixed (n_layers, Hv, Sk, qkvD) | **NO — dead** | 6-arg `gdn_dev_reserve` has no caller in gemv_quant.cu or forward.cpp (only the 9-arg overload is used). Declared at gemv_quant.cuh:269 |
| 1427 | `g_rcInjPin` (2 KB pinned) | fixed | NO | `rc_inj_pin_ensure` ← `reserve_workspaces` (13435), `gdn_dev_reserve` (1526), `rc_inj_pin` (6802). Already reserved ⚠ lazy retry at 6802 is now a no-op |
| 1507-1518, 1531 | `g_gd.state/hist/wT/cons/scr`, `g_gd.pin_in/pin_out`, `g_gd.wab` | T-scaled by `maxT`; `wab` guarded by `wcols>0` | NO | `gdn_dev_reserve` ← forward.cpp:1473 (pre-pin). Only other caller: :7816 (selftest) |
| 1992/1999 | `g_natX`, `g_natY` | grows: `cols > g_natXcap`, `rows > g_natYcap`; floor `NAT_PREALLOC = 262144` | NO in practice | `nat_xy` ← `nat_init` (1936, pre-sizes to 248320×10240 → both caps become 262144) and runtime 3570/3842/3952/4056/4180. Grow needs rows or cols > 262144 |
| 2010/2017 | `g_pinX`, `g_pinY` | same, floor 262144 | NO | `pin_xy` ← `reserve_workspaces`:13430 pre-arms both at `NAT_PREALLOC`; runtime 3848/3863 can't exceed it |
| 2028 | `g_nat[slot].dM` (per-tensor weight mirror) | grows: `need > s.capM`, per slot | **uncertain ⚑** | `nat_upload` ← `q6k/bf16/q4k/iq4xs/q5k/q8_0_upload` ← forward `native_upload` (forward.cpp:979, :1166). Full-tensor-size post-pin `cudaMalloc` if any tensor is admitted lazily during inference; failure prints once then is suppressed |
| 2580 | `g_tuneY` (2×NAT_PREALLOC) | fixed, once | NO | `tune_buf` ← `reserve_workspaces`:13411; runtime autotune sites 2937/2980/3023/3323/4903 hit the `if (g_tuneY) return true` latch |
| 2606 | `g_probeD` | **grows: `g_probeDc >= bytes`** (any `bytes`) | **YES ⚑** | `probe_buf(bytes)` ← `h2d_bandwidth` (6604). Reserve only pins 2 MiB (13411); any bandwidth probe with `bytes > 2 MiB` does `cudaFree` + `cudaMalloc` post-pin — and the `cudaFree` is itself the failure mode the reserve comment warns about |
| 3440/3441 | `g_asX`, `g_asY` (pinned) | fixed `NAT_PREALLOC` | NO | `as_ensure` ← reserve:13412; runtime caller 3570 latches on non-null |
| 3507/3529 | `g_goMap`, `g_stepOutH` (mapped) | fixed (4 B, `HD_WR`) | NO | `step_go_init`/`step_out_init` ← reserve:13425-13426 |
| 3622 | `cudaHostRegister` on `land` / `s_land` vectors | grows with `rows` (`v.size()*4`) | **YES ⚑** | `land_pin` ← `nat_run` (3962) and `native_gemv_group` (4070) — pure decode/prefill paths. Gated by `FNX_LAND_PINNED=1` (default OFF), so it does not fire today, but it is a post-pin *registration* of an arbitrarily large host buffer |
| 3650 | `g_dCur` | grows: `maxT*E*4`, `if (g_dCur) return true` | NO | `d_cur_reserve` (3646) has **no caller**; `reserve_workspaces`:13538 allocates `g_dCur` inline at `maxT*E`. Dead path |
| 3803 | `g_pinTopH` (16 B) | fixed | NO | `top1_ready` ← reserve:13437; runtime 3852/3886 see non-null |
| 4152/4155 | `g_agX`, `g_agY` (pinned) | fixed `NAT_PREALLOC` | NO | `ag_ensure` ← reserve:13413; runtime caller 4180 latches |
| 4341-4345 | locals `Wf/X32/Xf/Y/Yref` | per call | NO (bench) | `spike_dense_gemm` — no caller in the engine |
| 4492 | `g_mtYP` (pinned sink) | **grows: `nyp > g_mtYPcap`** | **YES ⚑** | `mt_stage(2*yper)` ← `native_gemv_multi` (~5085), `yper = TILE*sumrows`, `TILE = gemv_t_tile() ≤ 64`. Reserve: `mt_stage(64*16384*2)` → fires if `sumrows > 16384`. Failure silently sets `pipe = false` (pipelining quietly off) |
| 4501/4507 | `g_mtX`, `g_mtY` | **grows: `nx > g_mtXcap` / `ny > g_mtYcap`**, `nx = TILE*C`, `ny = TILE*sumrows` | **YES ⚑** | same chain (`native_gemv_multi`:5086). Reserve: `mt_buf(64*10240, 64*16384)` → fires if any multi-GEMV has `C > 10240` or `sumrows > 16384`. Failure is a hard `return false` → the fused multi-column GEMV is refused |
| 4556-4558 / 4634-4636 / 4718-4720 | locals | per call | NO (selftest) | `q6kMC_case` / `q8MC_case` / `q5MC_case` ← `gemv_q*MC_selftest` ← reserve:13560 |
| 5293-5317 | `g_gtW`, `g_gtX32`, `g_gtXf`, `g_gtY`, `g_gtHy` (pinned) | **grows: `nw/nx/ny/nh` vs `g_gt*cap`**, floors `31457280 / 3145728 / 6291456 / 8388608` | **YES ⚑** | `gt_buf` ← runtime call sites **5380** and **7290** with live `rows/C/T`. Reserve sizes `nx = maxT*10240`, `ny = 12288*maxT`, `nh = 16384*maxT` — i.e. keyed to the *planned chunk*. Any T above the planned chunk, or `rows > 12288`, or `C > 10240`, re-allocates (incl. `cudaFree`) post-pin |
| 5749 | `g_moe_segs[i].ptr` (256 MiB each) | fixed `MOE_SEG_SIZE` | NO | `moe_seg_malloc` ← `moe_down_init` (5840) ← forward.cpp:1558/1906 only. `moe_down_alloc` (5867) never grows the slab (`if (seg_idx < 0) return -1`) |
| 5854 | `g_moe_boff` | fixed `MOE_MAX_BATCH*sizeof(size_t)` | NO | `moe_down_init` ← forward.cpp:1558 (pre-pin) |
| 5952/5957 | `g_moe_bx`, `g_moe_by` | grows: `nx=n*cols`, `ny=n*rows`, bounded `n ≤ MOE_MAX_BATCH` | NO | `moe_down_batch` (5936) — runtime, but reserve:13500-13502 pre-sizes both at `MOE_MAX_BATCH*E` / `*FE`, the hard ceiling. Guard can never fire again |
| 6259-6260, 6268, 6274, 6279 | `g_mx_stgd`, `g_mx_stgh` (pinned), `g_mx_h`, `g_mx_o`, `g_mx_y` (pinned) | **grows: `need > g_mx_stgcap`, `nh > g_mx_hcap`, `no > g_mx_ocap/ycap`**; `g_mx_cap` is monotone (never shrinks) | **YES ⚑** | `moe_pin_ensure(E,FE,nx,n)` ← `moe_gu_batch_submit` (6478), the MoE GU+down batch submit — pure prefill/verify. Reserve: `moe_pin_ensure(E,FE,maxT,maxT*NU)` → fires if any batch arrives with `n > maxT*NU` **or** `nx > maxT`. Failure kills the whole batch submit (silent fallback to the per-expert path) |
| 6592 | (none) | `cudaHostRegister(ptr,bytes)` — **the 44 GiB arena pin itself** | NO (load) | `host_register` ← forward/runtime arena setup; this is the budget-consuming call the task describes |
| 6730-6733 | `g_rcRes`, `g_rcCur`, `g_rcBlk`, `g_rcInj` | fixed (`HD_WR`, `HD_E`, 8) | NO | `rc_ensure` ← reserve:13417 and `step_out_init` (3528) |
| 6816-6820 | `g_hdX`, `g_hdY`, `g_hdO`, `g_hdHx`, `g_hdHy` | fixed (`HD_UP/HD_WR/HD_E`) | NO | `hd_ensure` ← reserve:13416 and `native_hc_mix_impl` (6901) |
| **6829** | **per-key HC norm-weight device copy `g_hcnw[key]`** | **grows with `Wr` — allocated on the FIRST call per `key`, one allocation per HC tensor** | **YES ⚑ (highest risk)** | `hd_norm_dev(key, nw_host, Wr)` ← `native_hc_mix_impl` (6903) ← the HC mix chain, i.e. every layer's HC boundary at decode *and* prefill. **Nothing reserves it** — reserve calls only `hd_ensure` (fixed buffers). The keys are runtime tensor names, so the first HC call post-pin does a fresh `cudaMalloc`; on failure it returns `nullptr` and `native_hc_mix_impl` does `if (!nw) return false` → HC device chain silently off. Also leaks one live allocation per key (never freed by `release_grown_workspaces`) |
| 7471 | `g_stepPin` (StepParams) | fixed | NO | `step_upload` ← reserve-covered via `step_mapped_init`/`step_out_init`; single `if (!g_stepPin)` latch |
| 7492 | `g_stepMapH` (mapped) | fixed | NO | `step_mapped_init` ← reserve:13424 |
| 7571/7572 | locals | per call | NO (selftest) | `rope_dev_selftest` |
| 8583-8613 | `g_smQ/W/X/Xf/Y/Hf/Hy` | grows per call | NO (bench) | `sm_buf` ← "spike moe" path (8661) only |
| 9173/9179 | `g_grPool`, `g_grHy` | grows | NO (bench) | `gr_pool` ← 9227 ("spike grp") only. `gl_pool_reserve` (9390) is a no-op stub |
| 9367/9378 | `g_rdA`, `g_rdR`, `g_rdW`, `g_rdH` (pinned) | grows vs `g_rd*cap` | NO | `rd_buf`/`rd_host` ← `rd_buf_reserve(na=T*E, ns=T*NU)` ← forward.cpp:1482 (pre-pin, at the planned chunk) |
| 9770/9779 | `g_faH` (pinned), `g_faQ/K/V/O/K8/V8/M` | grows vs `g_fa*cap` | NO | `fa_host`/`fa_buf` ← reserve:13522-13527 at `maxT`/`max_kv` geometry |
| 10125/10126, 10268/10269, 12125-12127, 13041-13048, 11530/11531 | locals | per call | NO (selftests: `qsa_pick_selftest`, `fwht256_selftest`, `qsa_dev_selftest`, `fa2_dev_selftest`, and the pre-pin selftest at 10125) | all invoked from `reserve_workspaces` |
| 10482 | `g_kvDev` | fixed (`n_layers*n_cells*row_bytes`) | NO | `kv_dev_reserve` ← reserve:13545 |
| 11185/11196 | `g_qs*` dev + `g_qsH` (pinned) | grows vs caps | NO | `qs_buf`/`qs_host` ← reserve:13571 |
| 11210/11216 | `g_csPin` (pinned), `g_qplDev` | fixed (`poolRows`-derived) | NO | `qsa_pool_reserve` ← reserve:13552 |
| 11258 | `g_kvStgH` (pinned) | fixed | NO | `kv_stage_reserve` ← reserve:13546 |
| 11295 | `g_fdPO/…` (FA2 split partials) | grows vs `g_fd*cap` | NO | `fd_buf` ← `fa2_decode_reserve(Hq,nsplit)` ← reserve:13534 with the bounded `24/64` |
| 11325 | pinned FA2 decode source | grows vs cap | uncertain | `fd_pin`/`fd_pin_src` (11321/11330); reserve path reaches them via `fa2_decode_reserve`. I did not enumerate every `fd_pin*` caller |
| 13233/13240 | `g_ht*` dev + `g_htHx/g_htHy` (pinned) | grows vs caps | NO | `ht_dev`/`ht_host` ← reserve:13585-13590 (`maxT`-scaled HC chain) |
| 13491/13496, 13538 | `g_moe_bx/by`, `g_dCur` | inline in `reserve_workspaces` | NO | the reserve block itself |
| 13742-13748 | `g_rt_d_logits/ids/weights`, `g_rtHx`, `g_rtHy` | fixed `RT_N`/`RT_K` | NO | `router_ensure` ← reserve:13441 |
| 13947-13954 | `g_stepLogits/ShG/ShU/ShH/ShD`, `g_shOutH`, `g_stepBlkH`, `g_stepInjH` | fixed | NO | `step_moe_init` ← reserve:13445 |

## Flagged sites (not covered by the reserve block, and reachable during inference)

| Line | Guard that would make it fire post-pin | Consequence when it fails |
|---|---|---|
| 6829 `hd_norm_dev` | first HC call for any `key` (norm weights are runtime tensor names); size `Wr*4` | `native_hc_mix_impl` returns false → device HC chain disabled; one leaked per-key alloc |
| 2606 `probe_buf` | `h2d_bandwidth(bytes)` with `bytes > 2 MiB` (reserve pre-sizes exactly 2 MiB); also a post-pin `cudaFree` of the old buffer | bandwidth probe returns 0 and latches sticky OOM into later launches |
| 5085 `mt_stage` | `sumrows > 16384` (reserve sizes `64*16384*2`) | `pipe = false` — 2-deep GEMV pipeline silently off |
| 5086 `mt_buf` | `C > 10240` or `sumrows > 16384`, or a T/chunk above the planned rung | hard `return false` — fused multi-column GEMV refused |
| 5380 / 7290 `gt_buf` | runtime `rows > 12288`, `C > 10240`, or `T` above the planned chunk's `maxT` | cublas GEMV-T path fails; `cudaFree`+`cudaMalloc` after the pin |
| 6478 `moe_pin_ensure` | `n > maxT*NU` or `nx > maxT` (verify/beam widths above the planned chunk) | whole MoE GU+down batch submit refused → per-expert fallback |
| 2028 `nat_upload` / 722-732 `iq4_nl_upload` | any tensor admitted via forward `native_upload` (forward.cpp:979 / :1166) after the arena pin | weight never enters the native cache; that tensor runs on the CPU/FP32 path |
| 3622 `land_pin` | `FNX_LAND_PINNED=1`; registers `rows*4` bytes of already-allocated host memory post-pin | pageable D2H kept (silent perf loss), extra driver memobj |

Not flagged, verified safe: `g_moe_bx/by` (hard ceiling `MOE_MAX_BATCH`, reserved at 13491/13496), `nat_xy`/`pin_xy` grow-branches (`NAT_PREALLOC = 262144` > model max 248320×10240), `moe_down_alloc`/`moe_scratch_alloc` (bump allocator over pre-reserved segments, fail-closed, no `cudaMalloc`), and `d_cur_reserve` (3646) — dead; `g_dCur` is allocated inline by `reserve_workspaces`.