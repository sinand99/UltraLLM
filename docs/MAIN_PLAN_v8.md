# MAIN_PLAN_v8 — the executable plan
**Written:** 2026-12-19 · **Box:** Ryzen 9 5900X (12c/24t, AVX2, no AVX-512) · 64 GB DDR4 · RTX 3070 Ti 8 GB (sm_86, 48 SM, unlocked: FP16/BF16 68 TF, TF32 37 TF, INT8 ~136 TOPS [E]) · Windows/WDDM
**Model:** Qwen3.8-Flash-Next GSQ-RCO IQ3_S · 48 layers (36 GDN + 12 QSA) · E=2560 hc=4 W=10240 · 512 experts top-10 · FE=640 · vocab 248320 · 101.71 GiB

## 0. What this document is

* **MAIN_PLAN_v8 REPLACES MAIN_PLAN_v7 as the executable plan.** v7 stays as the archive of original goals, the P0–P9 history, and the quant/format decisions. Its P-numbers through P9 are history; nothing in v8 renumbers them.
* **docs/ARCHITECTURE_ANALYSIS.md is the evidence base**, not a schedule. Every phase here cites its §-number. Read §5–§10 before touching any phase.
* **docs/P10_plan.md is closed as a plan.** Its P10b (acceptance probes) and P10d (multi-column verify GEMV, MC kernels) are built and shipped; its P10a (graph) is superseded and re-scoped as **P11-D** here; its P10c (ngram) becomes **P11-F**. §0's ceiling model ("graph alone = 7 t/s") is falsified — do not price anything from it.
* **Progress.md is the running ledger.** All new findings, numbers, and failed assumptions go there; this file only carries decisions, order, and gates.
* **Ordering is final.** The rule that sets the order (§1) is: *decide every core, cross-cutting invariant before any consumer of it is built*, so no phase is written twice. If a future result forces a core change, it is a plan amendment with owner approval, not a silent one.

**Owner goals (unchanged from AGENTS.md):** decode 45+ tk/s (60–70+ with MTP/DFlash2), prefill 2000+ tk/s at 262K-class use. Honest reachable line from ARCHITECTURE_ANALYSIS §2 [E]: prefill 900–1800, base decode 30–37, served 45–60 with speculation. v8 targets that line; 2000+ stays a stretch goal after P12.

## 1. Locked core decisions (the no-rework list)

These are the decisions that would force a rewrite if changed late. Locked now, with the reason. Amending any of them needs owner approval.

| # | Decision | Choice | Why (evidence) |
|---|---|---|---|
| L1 | Activation contract: **device-resident FP16 activation image** per chunk; scalar paths keep fp32 where they already are (GDN chain, QSA scores) | Strata `native_proj` (D1); our FNX_GEMM_T dequant+FP16+cublasLt-32F-accum path is already ON by default for ssm_out/attn_out/shexp — P11-A extends the existing plumbing, it is not a new engine | ARCH §5 D1, §6.1 |
| L2 | **Dense weights stay resident** in their GGUF quant (Q6_K/Q8_0 class, ~4.5 GB); dense decode = instruction-budget GEMV, prefill/verify = TC GEMM over the fp16 image. No dense→fp16 dequant arena (bloats 4.5 GB→9 GB, no TC win at T=1) | DECISION A as written: "not q8_1-dense+dp4a"; TinyInfer §8.2 covers the T=1 side | §7.1, §8.2 |
| L3 | **Expert weights are never dequantized for compute.** GPU experts run MMQ-style int8 TC (q8_1 activations, weights in GGUF block form); CPU tier uses the same q8_1 activation contract. Grouped submission, id-ordered | §5 D3: int8 IMMA m16n8k32 = 2× fp16 MMA on GA10x (68→~136 TOPS [E]); confirmed by llamAmpere q8tc/q8a16moe on sm_86 (§9.4) and Strata PF_FUSED | §5 D3, §9.4 |
| L4 | **KV = Q8 + FWHT rotation only.** No quant below Q8 for the live KV path. The region-tiered sealed-KV scheme (llamAmpere "K4V4", 2.125–4.125 bpw sealed records + hi-bit sink/edge) is a **future optional phase (P13-KV4)** and NOT the default — it was never part of our KV design and stays out of every core decision until then | Owner: "for accuracy we will use Q8 only. Nothing below." Our Q8+rot KL 0.0091 [M] | §9.2 |
| L4b | KV budget and expert-cache budget are **one fungible VRAM negotiation** (Strata ladder + llamAmpere auto-fit). Decided before KV sizing and cache sizing are built out; P11-B owns the allocator | §5 D9, §9.1 (kvtail/elastic), AGENTS.md VRAM-load-order item | §9.1 |
| L5 | **Decode control flow ends on-device**: device token/pos/argmax ints in one per-verify-width CUDA graph per step family; MoE residency is a **device slot table**; CPU expert rows land in graph-visible buffers | Strata D6/D10 + §8.1 device-int pattern + §9.1 ONEGRAPH slot table | §5 D6, §8.2, §9.1 |
| L6 | **Parity discipline unchanged**: fail-closed CPU reference + ids/KL gates. From P11-A on, "bit-exact vs reference" is no longer the gate for TC/int8 paths — the gate becomes **top-1 match + top-20 overlap ≥18/20 + mass >99% + KL < 0.060** (band: Strata-vs-llama.cpp 0.022, llama.cpp CPU-vs-GPU 0.058). Every gated path keeps its env-OFF fallback arm until its phase closes | §5 D14, owner ruling 12-19 ("KL is the decisive one") | — |
| L7 | GGUF-driven geometry stays (no compiled-in geometry). CPU reference paths (i-quant AVX2) stay maintained as the gate reference | §5 D13 (we win here) | — |
| L5b | Speculation is **exact-acceptance only**. Draft vocab shortlist rides the existing resident head (no new tensor). Any verify kernel must be width-invariant bit-wise (llamAmpere WSTABLE discipline) or the drafter's acceptance wobbles | §9.3 | — |

## 1a. Phase order (the whole plan in one line)

**P11-Q → P11-A → P11-B → P11-C → P11-D → P11-E → P11-F → P12 → P13.**

Why this order and no other:
* A before B: a bigger chunk only pays once the chunk's GEMMs hide under DMA (§6.1 — chunking first just exposes the dense cost).
* C before D: the whole-step graph's MoE doorbell presumes a host that mostly does not wait; graphing a step where 48 layers stall on cache misses converts a host stall into a graph stall and proves nothing (ARCH §7.4 rationale, kept).
* D before E: MMQ kernels need the slot-table/slot-map device structure from C+D; building MMQ before the graph would re-do its launch plumbing twice.
* F last among P11: the drafter needs D's graph (in-graph verify argmax) and C (verify width changes the cache economics — the cost model is the point). P10d's MC kernels are already built, so verify GEMV is NOT on the critical path.
* P12 (MTP/DFlash2) after P11-F: same verify machinery, +0.9 GB must come from the L4 negotiation that P11-B builds.
* P13 (KV4, 262K extras) after the speed plan, per its own "only after the speed plan" rule (§9.7).

Targets per stage (cumulative, [E] from §2 unless noted):

| Stage | Prefill | Decode base | Served |
|---|---|---|---|
| today (12-19) | ~140 s → ~60–300 t/s varies | ~93 ms → 10.8 t/s | — |
| +A | ceiling 500–700 | ~85 | — |
| +B | **900–1000** | — | — |
| +C | — | **−15…−20 ms** | — |
| +D | — | **30+ t/s** | — |
| +E | +~30% MoE | +3–5 | — |
| +F | — | served **45–60** | 45–60 |
| P12 | — | 60–70 with MTP/DFlash2 | 60–70 |

## 2. Phase P11-Q — instruction budget & graph mechanics (no architectural risk)

The cheap half lifted from TinyInfer §8.2–§8.4 and llamAmpere §9.5. Independent of everything else; lands first and every later phase inherits it.

1. **Per-group scale in the scalar/MC GEMV paths** — apply the block scale once per group, not per weight (`gemv_quant.cu` q8/q5/q6 scalar: `acc += (d*s_x)*qs[lane]*s_w` → accumulate raw, one `fmaf(acc, s_w, out)`). TinyInfer measured 7–30 % per matrix from this + load pipelining. Bit-wise identical only if fp reassociation holds — gate by KL (L6). [Tik §8.2: `kernels.cu:118-152`]
2. **R autotune at load** — replace the static `FNX_MC_R` with TinyInfer's `tune_gemv()` table: per (rows, cols, quant), warm 3 + timed 3 on {1,2,4}, choices logged in the census. Our p10d2 A/B found R=1 best for MC at T≥2 *without* this recipe; re-measure after (1) changes the x-traffic balance.
3. **In-graph argmax + 4-byte readback is already built** (P10-T4 device argmax, FNX_TOP1); keep it, it is the L5 proof point. Extend to the Verify path in F.
4. **%-of-peak bench harness** in fnx bench tools: runtime-probe `2·memclk·buswidth` like TinyInfer `gpu_info`, print every GEMV/GEMM class against it — turns "dense 19.3 ms ≈ 2.6× floor" into per-class instruction-vs-traffic verdicts. [Tik §8.4]
5. **Single-thread submit for glue regions** (llamAmpere HOSTOVL lesson: a 24-thread pool barrier costs 9–14 ms on a trivial region): regions whose real work is ≤64 rows or pure copies bypass the pool. [§9.5]
*Gates:* ids 32/32 expected (reassociation aside) + KL band; bench numbers in Progress.md. No env-gate needed for the bench tool itself.

## 2a. Phase P11-A — DECISION A: full dense TC path over the once-built input image (ARCH §7.1)

**Change:** the whole dense projection set (qkv/gate/up/down per GDN+QSA layer, HC mixes, shared expert, head) consumes the **device-resident fp16 activation image** for T>1 via the existing cublasLt path (already used for ssm_out/attnto/shexp — default ON today). Finish what's partial:
* QKV/qsa-indexer projections today use `FNX_IDX_T` GEMV_T tiles — move them onto the GEMM_T dequant path (weights dequant per tile into the reusable fp16 scratch, `native_proj` shape `gemm.hpp:4-7`). Tile re-reads are why tile cost is 10× unique bytes (§6.1): the dequant scratch is per-half-layer, reused across the chunk's tiles — one dequant per half-layer per chunk, not per tile.
* Same for GDN projections, HC projections, router projections at T>1 (router already batched FNX_ROUTER_T).
* T=1 stays quantized GEMV on resident quant weights (L2); T=2..8 verify uses MC kernels (already shipped).
* The activation image itself is P11-B's, but the GEMM side must accept fp16 input at the image base from day one; until B lands, feed it per chunk exactly as today's tiles do.
**Do NOT:** q8_1-dense arena (L1/L2), bf16 (same rate, no benefit), TF32 (37 < 68 TF [M]).
**Gate:** this is where bit-exactness ends by design. Gate = top-1 + top-20 overlap ≥18/20 + KL < 0.060 @53 and @long probe, plus the long-ids comparison (`p10_fix_idcmp` style). A/B arm FNX_GEMM_T_T=all vs per-class. Keep the old tiles behind the per-class flags until the phase closes.
**Expected:** dense 4.7 s/chunk → ~2× faster wall (fp32 SIMT 1.1 TF [M] → TC path bounded by dequant+DMA, ceiling ~500–700 t/s [E]). This is what makes B's chunk worth building.

## 2b. Phase P11-B — DECISION B: fungible VRAM budget + streamed expert walk (ARCH §7.2)

**Change 1 — one budget.** Prompt scratch and expert cache slots are one VRAM pool with a priority floor: ≥128 cache slots, then chunk scratch = max that fits, chosen from a 256-grid (256→4096 grid like Strata's 256-chunk ladder). Startup follows AGENTS.md load order (weights → head → hot experts → KV → scratch); implement Strata's `relayout`/degradation-ladder style (`fit_out_rule`, `generate.cpp:5622-8760` [V]) and llamAmpere's explicit reserve line (`900 MiB + 2 KiB/cell + row terms` shape, §9.1) into our `FNX_VRAMCENSUS` output. `FNX_CORE_CHUNK`/`FNX_CORE_LADDER` become the override knobs for the auto choice.
**Change 2 — streamed-walk expert supply for prefill.** At chunk ≥1024: per-layer all-experts in id order through pinned-ring → copy stream → device ring, events only, no per-token residency decisions, no per-pair f-split (Strata §4.4; law: expert bytes/token = totals/T, so at T=4096 streaming IS the floor [E]). Our per-pair resident/stream/CPU split (P3c/ADAPT) stays for decode — decode keeps using it.
**Gates:** ids character-identical between chunk sizes (this is arithmetic-neutral; any id change = bug, not drift), VRAM census printed, peak VRAM under guard. 53-token and long-prompt runs.
**Expected:** prefill 900–1000 t/s [E]. Also builds the fungible allocator P12 needs for the MTP head.

## 2c. Phase P11-C — DECISION C: expert cache policy + CPU tier (ARCH §7.3)

**Cache policy** (§9.1 is the menu, Strata D7 is the baseline):
1. Offline profile corpus: harvest our own prefill routing profiles (we already write full-prompt profiles, `FNX_MOE_PROFILE_FULL`); persist/load learned profiles (Strata `--expert-profile-save`; llamAmpere heat persistence: per-key rates, half-life 128 tokens, warm start).
2. Fill 100 % of slots at startup from the profile (our current 1565-slot set comes from a chunk-0 ranking — the 5.6 % hit rate is a ranking failure, not a size failure: Strata gets 40 % on ~200 slots).
3. Runtime: gain-based swaps every round — CRF-decay counters (half-life 128), recency classes, victim = max(age/2^class) [§9.1 llamAmpere], batched gap-bridged DMA uploads (address-run coalescing — our Q8 interleave makes runs per-plane), incremental device-table patch + byte-compare guard (Strata `res_patch` discipline), in-flight slot guard.
4. Device slot table (expert→slot) as the single residency truth — built here, consumed by D's graph.
**CPU tier:** pinned pool on physical cores (we have FNX_HOST_CORE/CORE_PIN — adopt default single-socket-core layout), main thread participates, warm `cpu_now` re-probe instead of cold 10–12 GB/s assumption, and replace the static `FNX_PCIE_F` with the llamAmpere online cost fit (`a + d·n_pcie` vs `g + g·n_pcie`, minimize the max, EWMA, ≥8 samples, clamp [0.10,0.60]) [§9.1].
**Miss = decision, not stall:** adopt FEWROW_CPU (misses routed to ≤R CPU rows, lowest-CRF first) and zero-slot CPU fallback [§9.1].
**Gate:** decode hit-rate report (slots, hits, streamed bytes) in the census; ≥35 % hits on current 2.5 GB is the pass bar [E]; ids unchanged (cache policy must be bit-neutral: same experts, same order — if a hit changes order, that is a bug); KL inside band only if CPU/GPU expert paths diverge (they don't today).
**Expected:** decode −15…20 ms [E] (595 MB/token stream+CPU share → ~0.4×bytes at 40 % hits).

## 2d. Phase P11-D — whole-step graph (re-scoped P10a; ARCH §7.4)

Prerequisites (all real now): L5 device-int state pattern proven (T4), C's device slot table, GDN/QSA/HC/router device chains already exist and self-test.
**Change:** capture dense+GDN+QSA+router+head for one token in per-width graph families (T=1, verify widths 2/4/8; capture-at-width, no `cudaGraphExecUpdate` — Strata's per-width family, 109.5 MiB total [V]). MoE splits the graph: MoE plans publish through a **mapped-pinned doorbell** (host pool + device read their own plan rows), CPU expert rows written into graph-visible buffers; one sync per token (or zero with mapped doorbell readback). Host CUDA calls per step → O(width).
Keep the P10a.0 cost-probe result (already run) as the design doc; P10a.1–6 items map directly: device GDN state+recurrence (done, FNX_GDN_DEV), spin-flag handshake → now the doorbell, device sampler (done, FNX_TOP1), device pos/n_kv (done — FNX_ATTN_DEV device args at forward.cpp:4729, fa2_dev_selftest).
**Feasibility audit (2026-12-21, step 4b).** The layer body is host-cursor with pinned staging: every dense op is already a device chain that H2D/D2Hs through pinned host buffers, and several chains ALREADY capture+replay internal graphs (`graph_cpt` per-tensor `gemv_quant.cu:3161`, `native_hc_mix` graph `:6434` with `use_graph`, `native_gemm_t_dev` graph `:6526+`, which is capture-aware via `cudaStreamIsCapturing`). Because data flows through pinned host buffers, capture CAN span wrapper boundaries — graph nodes re-read the fixed staging addresses at launch. What blocks a whole-layer capture is the host elementwise code between chains (`hc_combine`, forward.cpp:4831 and :5805) plus a second fact found while building that kernel (2026-12-21): Act buffers are PAGEABLE host memory (`act_pinned_wanted` DEFAULT OFF, forward.cpp:2622, stale-registration corruption bisect), so UVA nodes over them are illegal and pageable cudaMemcpyAsync does not record as a graph node - a node over res/blk needs the residual chain DEVICE-RESIDENT. Revised P11-D work list: (1) device-resident residual/act scratch for T=1 decode (permanent device buffers for res/cur/blk/inj/xn; the native_* chains accept device in/out instead of host x/out, dropping their H2D/D2H+land pattern - this is also the byte-movement win: ~2.6 MB less PCIe per token); (1b) epilogues become kernels over those device buffers (`hc_combine_dev` implemented + self-tested in graph_step.cu, deliberately unwired until (1)); enumerate any other epilogues by capture dry-run, fail-closed; (2) `verify.{h,cpp}` per-layer pre-graph (layer start → after `native_hc_mix` publishes `cur`; the router+MoE block stays eager exactly as Strata's host-served window), instantiate-once per layer, chain launches with NO sync between layers (stream order carries the pinned-staging data); (3) capture-safety guards on the remaining wrapper syncs (`sync-or-capture` pattern like `gemv_quant.cu:6526`); (4) ids-bit-exact gate vs eager, then wall measurement; (5) verify-width families for P11-F. Zero per-layer host CUDA calls target stays as written above.
Clarification 2026-12-21 (owner): the graph keeps Strata's exact window shape — MoE experts already run on the GPU when resident or streamed into slots; the CPU pool stays Strata's fallback tier (the whole MoE does not fit in 8 GB). "MoE on the GPU" is served by P11-C's hit-rate work and P11-E's device MMQ, not by a different graph architecture. Do not restructure this phase.
**File shape (mimic Strata, per the §file-layout convention):** `src/core/verify.{h,cpp}` = our `Verifier` (window buffers, `capture(T)`, `record_step(T)` capture body, `run()` = 1 graph launch + doorbell service loop + commit); `src/core/graph_capture.{h,cpp}` stays the counterpart of `graph.cpp` (already keyed `(phase,n_tokens)`, `wait_ms` event-poll — extend with their discipline); `src/cuda/graph_step.cu` = in-graph boundary kernels (`copy_i32_from_mapped` for step ints/pos → writes `g_step` so proven consumers are untouched, `wait_flag_ge`, doorbell publish, commit copies). `forward.cpp`'s decode loop delegates to `Verifier` when the graph is enabled; the eager path stays as the fallback arm. No batch/MTP/DFlash2 graphs, no PDL/priority nodes, no zero-doorbell variant in P11-D.
**Design facts read from source (verified 2026-12-20, `third-party/Strata` == `G:\AI\Text\Apps\Strata`, verify.cpp 5476 ln):**
* Window graph = `Verifier::capture(T)` capturing `record_window(T)` (`verify.cpp:2763,1351`), one `cudaGraphLaunch` (`:3390`), all 48 layers; two families — doorbell `exec_[sel][T]` vs zero-doorbell `exec_nr_[sel][T]` — selected per window by `refresh_ar()` reading the host mirror of the device residency table (`:2746`). Graph split per layer `pre[l]` (ends at route+doorbell) / `post[l]` = `moe_finish` — the L100 bug fix, verbatim at `layer.hpp:149-176`.
* Inputs cross into the graph as kernels: host writes mapped-pinned `m_tok_/m_step_/m_pos_` before launch; first nodes are `copy_i32_from_mapped` (`:1447`). Per-row position ARRAYS, never kernel args.
* Doorbell: GPU publishes rows/ids/weights + `seq++` to mapped memory (`:2270-2282`, `doorbell_publish{,_value,_res}`); host spins `*h_seq_`, and **every ~2 ms pokes the driver with `cudaStreamQuery` — a pure memory spin never runs the work under WDDM** (`graph.hpp` NOTE 1, measured 5.9M spins/500 ms with zero progress; loop at `:3440-3520`). Host serves the CPU pool, then raises `h_flagA_` (plan) + ordered `h_flagB_` (copy gate) + `*flag=want`; GPU waits with in-graph `wait_flag_ge` spin kernels. 20 s timeout → `release_gpu_waits()` raises every flag so no spin kernel outlives a failed window (`#267`).
* T=1 windows SELF-COMMIT (GDN conv/recurrence advance inside the graph; no commit graph, `:408`); T≥2 needs the separate `commit_exec_` graph (`capture_commit`, `:2921`).
* Overlap inside the graph: event fork/join side streams (shared expert on its own stream, default ON on CUDA, `:347-367`); two token groups G=2 so the CPU serves group A's experts while the GPU runs group B's mixer (`:1363`, the split-window design). Two-group is the CPU-tier hiding mechanism — candidate for us after single-group works.
* Capture discipline: check `cudaGetLastError()` BEFORE `EndCapture` (`graph.cpp:96-103`); zero-node capture = hard error; instantiate then `cudaGraphUpload`+sync, on OOM evict other widths and retry (`:4556`); all window buffers pre-reserved at init ("fixed addresses are the caller's responsibility", `graph.hpp` NOTE 3). `cudaGraphLaunch` itself can BLOCK under TDR (`:3344` probe) — `HostGraphLaunch` (helper-thread launch, `host_graph_launch.hpp`) exists for that; its test `tests/core/host_graph_launch_test.cu` (4096-node graph + in-graph CPU-flag wait + no-launch-deadlock check) is the WDDM proof we should clone as our first step.
**Gate:** one decode step wall (FNX_DIAG deep, discard cold step, ≥10 steps), graph-replay count > 0, `graph_replay` census line, ids character-identical T=1 vs eager (same buffers, so any change = capture bug), 34K re-measure rule applies.
**Expected:** host overhead 19 ms + sync cost removed [E]; with C's cache this is the 30+ t/s step.

## 2e. Phase P11-E — DECISION E: device MMQ for experts (ARCH §7.5)

q8_1 activations quantized once/token/device; expert weights consumed in GGUF block form by MMQ-style INT8 TC kernels (`mma.sync m16n8k32`, cp.async tile staging, redux warp reduce — §9.4 llamAmpere q8pf shape; Strata PF_FUSED [V]). Same q8_1 contract on the CPU tier so CPU/GPU experts stay interchangeable (ARCH §10 note: port both sides or accept asymmetric KL). Replaces the WMMA fp16 grouped prefill path and the GPU-resident decode expert path; grouped launch per expert-run like Strata.
**Gate:** KL band (both tiers), grouped-identical selftest (reuse the qtest infra), 34K decode + prefill re-measure. Do last of the speed core because prefill is DMA-bound by then — this buys the last ~30 % plus decode-resident expert rate.

## 2f. Phase P11-F — DECISION F: speculation, suffix first (ARCH §7.6)

1. **Suffix/ngram drafter** (free, weightless): n-match window like Strata `ngram.cpp` + our P10c spec; prompt-window + session-window. llamAmpere's n-gram cache +16.4 % at IQ3_S is third confirmation [§9.3].
2. **Verify with exact acceptance:** FwdPhase::Verify exists; MC verify GEMVs exist (P10d); in-graph argmax per verify row (L5b); rollback = KV/GDN state rollback (park/restore already built for tests). Width-invariant verify bit-wise (WSTABLE discipline).
3. **Round cost model** (Strata §4.6 economics): accept-window size chosen from measured per-token cost + hit rate, not fixed depth.
4. **Draft-vocab shortlist** for any draft head later (P12): indexed-row reads over the resident head, 0.19 ms vs 1.1–1.5 ms [§9.3].
**Gate:** served tk/s (not base), acceptance-rate log, ids parity under exact acceptance = base ids exactly. PARITY note: with spec on, the 53-token prefix must still reproduce.
**Expected:** 30+ base → 45–60 served [E].

## 2g. Phase P12 — MTP + DFlash2 (plan v7 §spec items, unchanged intent)

MTP head (+~0.9 GB — paid from L4 negotiation), DFlash2 taps (needs prefill-loop taps — the P11-B chunked loop is the place), adaptive depth controller with hysteresis [§9.3], shortlist head read (P11-F.4). Targets: 60–70+ served [owner].

## 2h. Phase P13 — long-context & options (after the speed plan, per §9.7)

P13-KV4 region-tiered QSA KV (opt-in, KL-gated; ~1.4 GiB back to cache at 262K [R]) — **off by default, Q8 stays the product setting (L4)**; KV↔cache elastic funding extended to 262K; PLE DirectIO store hardening (exists: FNX_PLE_*); Windows large-page (2 MiB) arena pages for the arena to attack page-table churn (§9.1 THP analogue); session/conversation management parity (Strata §4.5).

## 2i. Phase P14 — MATCH STRATA: MoE transport re-architecture (owner revision 2026-12-26)

Why v8's P11 sequence does not reach Strata, measured (this box, 2026-12-25):
- Strata right now: prefill 922–934 t/s (chunks auto-cut 1765–2035 tok), served decode with
  `--spec 4`; decode cache hits 36–48%, only 16–20% of picks read by the GPU over PCIe, rest served
  from the resident set + CPU tail (`strata-iq3_s.log`, Progress 127/135).
- Ours (53-tok): prefill 18.6 t/s, MoE section 982 ms of 2849 ms — `copy=267.5` (issue) + `SYNC=669.5`
  + `gemm=9.5`: gather and compute SERIAL, CPU tier splits rows. Decode 6.9 t/s: `arrive=81.0 ms/tok =
  stage 60.7 + work 23.3`, tiers res/stg/cpu = 303/177/177 picks — every miss is STAGED (uploaded)
  before compute. Graphs (P11-D/G/H) cut host overhead but the MoE transport stayed copy-bound → net regression.
- Strata's design (source, to port/match): prefill = MMQ q8_1 over gathered/direct experts with
  gather-ahead overlap (`prefill.cpp` group callback, `STRATA_PREFILL_STREAM_AHEAD` default on,
  `moe_mmq.cu` run_tab; direct mode = zero-copy through the pointer table when the expert is in the
  cache `m.cache`); decode = GPU reads miss experts host-resident over PCIe (`expert_source.cpp`,
  `pcie-frac 0.35`, `i8_expert.cuh`/`native_mmvq.cu`), no per-pick staging.

P14-A — Prefill MoE = Strata's streaming pipeline (absorbs P11-E.3/E.4 as its kernel layer):
  1. MMQ q8_1 launches replace `moe_grouped_gemm` (port verified P11-E.2/E.3a/E.3b); q8_1 activation
     planes via `quantize_mmq_q8_1` (ids = row→token), fused-then-plain swiglu path per Strata.
  2. Gather-ahead double buffer: H2D of expert-group g+1 overlaps compute of group g; the section
     becomes max(copy, compute), not copy+compute+sync.
  3. NO CPU-tier split for prefill rows (all GPU; CPU tier remains decode-only).
  4. Expert-cache sharing: direct pointer-table launches against cached device experts (`g_moe_off`),
     zero gather; LRU admission of hot misses (their expert-profile policy is already ours: STRP load).
  Acceptance: `grp ms` census — `gemm_gu+gemm_dn < 5 ms` (the 2× proof) AND `copy` hidden (SUBMIT ≈
  compute time); parity gates of §4; prefill ≥ 56 t/s @53-tok (pre-graph baseline), then ≥ 400 t/s on
  long form; target band 900+ (link-bound ceiling: ~19 MB expert traffic/tok ÷ 25–30 GB/s ≈ 1.3–1.5k).

P14-B — Prefill chunk policy: `g_planned_chunk` 512 → Strata-like auto (1.7k–2k at 262K ctx);
  verify KV/QSA residency and PLE behavior at that width; fewer chunk boundaries amortize the fixed
  per-chunk costs. Acceptance: no correctness drift at 2K chunks; per-chunk census clean.

P14-C — Decode GPU-first (port `i8_expert.cuh`/`native_mmvq.cu`): q8_1-activation expert GEMV kernels
  read cached weights from VRAM and the miss fraction host-resident directly over PCIe at the tuned
  `f=0.35`; the 60.7 ms/tok staging path is deleted; CPU tier becomes the small tail.
  Acceptance: decode `arrive` ≈ `work` (no stage term); ≥ 20 t/s unspec'd; with P11-F suffix spec
  ×1.5–2.5 → 45–70 t/s served.

Order: P14-A → P14-B → P14-C; P11-F (suffix spec) executes after P14-C as the multiplier; P11-E is
closed into P14-A; P11-D close-out remains as the eager-parity condition for dense (unchanged).

## 3. What v8 replaces (nothing disappears silently)

| v7/P10 item | v8 disposition |
|---|---|
| P10a.1–6 whole-step graph | → P11-D, re-scoped after C; parts already built (GDN dev, device argmax, GDN graph) |
| P10c ngram drafter | → P11-F.1 |
| P10d multi-column verify GEMV | **built** (MC kernels, shipped, default on) |
| P10b acceptance/cost probes | done (T1/T2, T4 probes in Progress.md) |
| P10b "device GDN state + recurrence" | already shipped (FNX_GDN_DEV default on) |
| v7 P8/P9 KV stream, KVA, QSA design | kept as built; kv-stream reuse idea parked into P13 (P9 note: not built) |
| P10 §0 ceiling model | falsified (ARCH §10) — do not price from it |
| FNX_GEMV_R autotune tables, MC row-guard etc. | keep; C's R-autotune (P11-Q.2) supersedes the fixed FNX_MC_R default |
| P11-E.3/E.4 (MMQ engine integration + gates) | → P14-A (same work, re-gated on the streaming pipeline) |

## 4. Gates & method (standing rules, restated so no phase skips them)

1. **Bit-exactness is no longer the universal gate** (L6): top-1 match + top-20 overlap ≥18/20 + mass >99% + KL <0.060 @53 tokens AND @long probe; PARITY line keeps its 20/20 gate — KL is the verdict, per owner. Band refs: Strata-vs-llama 0.022, llama CPU-vs-GPU 0.058.
2. A phase gate **must be re-measured at ≥34K context** before the phase closes (three-session rule).
3. Ids parity requires the same prompt; `parity_check.txt` + `ssmout_gemm_gate.txt` are the reference lines; never delete user files.
4. `FNX_DIAG=1`, discard the cold first decode step; one sample is not a measurement; report sub-timer vs wall separately.
5. **NEVER run the engine** (fnx_fwd/ultrallm) — the user runs every test; build only (see build.md). The startup engine-guard aborts if one is already running.
6. Every new behavior lands behind an `FNX_*` env gate, default OFF, flip default ON only after its gate passes, keep the OFF arm until the phase closes.
7. Build via the saved VS2026 command in build.md; commit with detailed review text (no push); Progress.md updated before each commit.
8. **Source files: task-based, Strata-style, need-basis only.**
   `src/cuda/gemv_quant.cu` (~10.6k lines) stays as-is — splitting existing
   code loses cross-function inlining in the hot host dispatch (nat_run →
   launch_kind → r_pick) for no correctness gain. Instead, each new body of
   subsystem code lands in its own file, named like Strata's:
   `native_gdn.cu`, `native_moe.cu`, `qsa.cu`, `fa.cu`, `rope.cu`,
   `hc.cu`, `router.cu`, `gemm_t.cu`, `graph_step.cu` (whole-step graph
   capture/replay, P11-D), `native_spec.cu` (P11-F ngram/suffix).
   A new file is created when a phase writes a new subsystem or a new
   kernel family, not for small additions to existing families. Shared
   device symbols (g_step, block layouts) are declared extern in
   `gemv_quant.cuh` when a new file must read them. Never refactor
   existing code into these files during a perf phase.

## 5. Optimization Notes

Research inputs: docs/ARCHITECTURE_ANALYSIS.md §8–§9 (TinyInfer, llamAmpere), docs/Strata_* docs, NVIDIA docs in `docs/` (Ampere Tuning Guide, CUDA C++ Best Practices, C++ Language/Best Practices, CUBLAS Library 13.5, CUDA Runtime/Math API), targeted web searches (2026-12), llamAmpere docs (`G:/AI/Text/Apps/llamAmpere/docs/*`), TinyInfer source (`G:/AI/Text/Apps/tinyinfer`).

### 5.1 sm_86 facts we will use (Ampere Tuning Guide §1.4, our copy)
* **INT8 MMA `mma.sync m16n8k32` = 2× FP16 MMA rate** — the whole reason L3 (MMQ) is ~136 TOPS vs 68 TF [E]. §1.4.1.5.
* `redux.sync` warp-level int/fp min/max — one instruction replaces shuffle-reduce chains: use in router top-k, MMQ reductions, argmax. §1.4.1.5-6.
* **Split arrive/wait barriers (`bar.arrive`/`bar.sync`)** — producer/consumer overlap inside a block: MMQ tile load vs mma pipeline; split-K attention. §1.4.1.3.
* **`cp.async`** (L2→shared, register-bypass, double/triple buffering): stage expert/KV tiles in MMQ + attention kernels; llamAmpere picks pipeline depth via the occupancy API at load [V §9.4] — copy that: autotune stage depth per kernel at startup, not a compile constant. §1.4.1.2.
* **sm_86 budgets:** 48 warps/SM, 16 blocks/SM, 64K registers/SM, **100 KB unified L1/shared, up to 99 KB dynamic per block** — the TinyInfer G≥2 tiled attention tile (≈45 KB) and our MMQ half-tiles both fit without occupancy loss. §1.4.1.1.
* **L2 residency control** (`cudaStreamSetAttribute` access-policy window): pin the device slot table + hot activation image rows in L2 while expert streaming blasts through — cheap experiment at D/C. §1.4.2.2.

### 5.2 CUDA runtime & host (CUDA Best Practices 13.5 + web)
* Pinned host memory + async DMA is the only way to hit near-link rates on Windows; our pinned arena/RD_PIN_SRC already do it. Never launch from pageable pages. [BPG §3.2/§8.2 analogue; our own + Strata measurements confirm the effect.]
* **WDDM is command-submission-bound**: batch submits, never per-op sync; `FNX_SPIN_SYNC` (spin-wait bounded by clock) already recovers dispatch latency — the graph (P11-D) is the structural fix. [BPG WDDM guidance; our 124-sync/token measurement §3.2.]
* **Graphs:** CUDA ≥12.3 has constant-time graph launch for straight-line graphs (NVIDIA blog, 2023) — replay cost is no longer O(nodes); per-width families beat `cudaGraphExecUpdate` on WDDM (vLLM/NVIDIA practice; Strata uses families [V]). Node *arguments* are baked at capture; buffers are re-read — so all per-token state must be device memory (L5). Device-graph-launch / conditional nodes: skip, host replay is already O(1).
* Stream-ordered allocation inside capture is legal (our grouped driver's fixed-pool discipline stays simpler — keep fixed pools under graphs).
* cuBLASLt: plan/algorithm objects are created once and reused across calls with new pointers ("create a plan and reuse" — cuBLAS Library 13.5 §1 intro [V local PDF]); `cublasLtMatmulAlgoGetHeuristic` per shape at load, cache the algo — our FNX_GEMM_T already does this; extend per-shape Lt plan cache to every new GEMM_T call site in P11-A. Lt matmuls are graph-capturable.
* **Grouped GEMM**: cuBLAS/cuBLASLt gained grouped-GEMM APIs (NVIDIA blog, cuBLAS 12.9+/13.x, docs/CUBLAS_Library.pdf ch.2–3) — for P11-E verify availability in the installed toolkit before choosing between it and hand-written grouped MMQ launches; llama.cpp MMQ + Strata PF_FUSED prove hand-written is fine on Ampere.

### 5.3 Prefill / attention
* Auto-chunk + chunked pipeline is the proven structure (Strata §4.4; every modern engine does it). [E] 1/T byte law: 251 t/s @512 → 2008 t/s @4096 [E] — the ceiling is arithmetic, no trick beats it; that is why B is a budget decision, not a kernel decision.
* FA2-style tiled attention for our prefill (already shipped) stays; no sm_86 flash-next rewrite worth doing (FA3 features are Hopper-only).
* llamAmpere split-K G≥2 tiled decode attention [§8.3] — flagged experiment inside P11-D (device-window path only), gate: existing fa2_decode timings at 34K.

### 5.4 MoE (beyond C/E)
* Research (PreScope, SP-MoE, Cross-Layer Gate, fMoE, Klotski, KTransformers SOSP'25, HybriMoE) converges on: **prefetch experts ahead of routing using prediction** (previous-layer or cross-layer routing prediction), and **speculation doubles as routing prediction** — a draft token tells layer-L experts for the next step early. Adoption: C's runtime swap loop takes a prefetch hint from (a) the current round's remaining layers and (b) after F, the accepted-draft tail. No separate predictor model — the literature's standalone predictors only help when the cache is tiny; ours runs at 40 %+ hits. [R]
* Klotski-style cross-request expert batching: not applicable (single-session engine today); revisit only if we ever serve concurrent sessions. [R]

### 5.5 Rejected, with reasons (keep this list growing)
* q8_1 dense arena (L2), TF32/BF16 paths (L1 note), TF32 rate < FP16 rate on this unlocked card [M].
* KV quantization below Q8 (L4, owner); PolarQuant/TurboQuant sealed KV = P13-KV4 only.
* AVX-512/AMX paths (KTransformers' AMX expert kernels): 5900X has neither [M].
* Compiled-in geometry, pack formats, GGUF rewrite (L5/GGUF stays).
* Standalone routing-prediction model (5.4), device-side graph launch, `cudaGraphExecUpdate`-per-step (5.2), nvJPEG/whatever-unrelated.
* TinyInfer's "everything resident" premise — impossible for 101.7 GB on 8 GB (§8.5).

## 6. Environment variables (107 today; all `FNX_`)

Format follows docs/Strata_SETTINGS.md: switches are off-once-flipped unless marked DEFAULT ON; numbers are plain values. **Rule for v8:** every new phase ships its behavior default-OFF behind one variable; the default flips ON only when the phase gate passes, and the OFF arm is kept until the phase closes. Variables below marked ⚠ are the ones the user should ever need; others are measurement/diagnostic.

### 6.1 VRAM, arenas, pinning
| Var | Default | Meaning |
|---|---|---|
| ⚠`FNX_ARENA_PIN_GIB` | auto (WDDM-aware) | hard-cap GPU-registration of the expert arena; 0 disables |
| FNX_ARENA_MONOLITHIC | ON | one big registration vs sliced; =0 restores slices |
| FNX_ARENA_PREFAULT | OFF | 1 GiB-step pre-fault on registration (Windows: costs 2 MiB/copy, off) |
| FNX_ARENA_THREADS | 4 | parallel readers for the arena build (NVMe queue depth) |
| FNX_HOT_GIB | 2.0 | hot-arena target size |
| FNX_HOT_RESERVE_GIB | 2.5 | free-RAM reserve before sizing the hot arena |
| FNX_HOT_ELASTIC | OFF | grow the hot arena to the ceiling when RAM is plentiful |
| FNX_PIN_RESERVE_MIB | 800 | reserve kept out of page-locking |
| FNX_PIN_CEILING_MIB | none | hard ceiling on page-locked bytes |
| FNX_PIN_HEADROOM_GIB | off (clamp only if set) | clamp pinning to availPhys−N GiB |
| FNX_VRAM_RESERVE_MIB | 768 | VRAM left for KV/scratch after expert arena (256–4096) |
| FNX_PLE_IO_CTX / FNX_PLE_GIB | 32768 / 1.5 | above this ctx, PLE rows use the DirectIO LRU store of this size |
| FNX_HEAD_RELOAD_PROBE | off | diag: time head re-upload |

### 6.2 MoE tiering, cache, PCIe split
| Var | Default | Meaning |
|---|---|---|
| FNX_MOE_GPU | ON | routed experts use the GPU hot/cache path |
| FNX_PCIE_TIER | ON | allow the PCIe-streaming tier for uncached experts |
| FNX_PCIE_F | fixed 0.35 | stream fraction. Unset = pinned 0.35 (Strata's tuned value for this box, strata-iq3_s.json; p11d6 A/B: 0.35 beat 0.523 ~2%). FNX_PCIE_F=<v> pins v; FNX_PCIE_F=-1 opts into the balance autotune (currently biased high: R measured as bytes/moe-wall, not pool rate — see §9.1 llamAmpere fit for the fix) |
| FNX_ADAPT / FNX_ADAPT_INTERVAL / FNX_ADAPT_SWAPS / FNX_ADAPT_DECAY | ON / 1 / 160 / 0.97 | cache adaptation tick = Strata machine json (adapt-every/swaps/decay); A/B seams only |
| FNX_HOT_PROFILE | ON | 0 = rank the pinned hot arena by prompt histogram instead of the calibration profile |
| FNX_EXPERT_PROFILE | auto | prefill routing profile seeding cache ranking; data\expert-profile.bin is found automatically (integrated 12-20) - do NOT set this in test scripts
| FNX_MOE_PROFILE_FULL | ON | rank the full-prompt profile (0 = legacy chunk-0) |
| FNX_MOE_FUSED | 7 | bitmask gate/up/down CPU fused-dot selection |
| FNX_MOE_PF_GPU | ON | prefill streaming experts on GPU |
| FNX_MOE_X4 / FNX_MOE_DN4 | ON | 4-token batched gate/up and down CPU kernels |
| FNX_MOE_DOWN_ONCE | OFF | single-pass down (measured neutral, not bit-exact) |
| FNX_MOE_GRID_SMEM | ON | expert grid per-launch shared block |
| FNX_MOE_GATE_TEST | off | cache fault-injection selftest |
| FNX_MOE_MALLOC_FAIL / FNX_MOE_FREE_FAIL | off | fail expert alloc/free call #N (fault injection) |

### 6.3 Dense GEMV / GEMM kernels
| Var | Default | Meaning |
|---|---|---|
| FNX_GEMM_T | ON | all dense T>1 paths: dequant+cuBLASLt FP16 TC. Per-class: FNX_GEMM_T_SSMOUT / _ATTNO / _SHEXP (same default) |
| FNX_SSMOUT_MT / FNX_SHEXP_MT | ON | multi-tile grouped GEMM submission for ssm_out / shared-expert |
| FNX_GEMV_T | ON | tiled multi-token GEMV (non-T-class projections) |
| FNX_GEMV_PIPE | ON | pipeline tile H2D/launch/D2H instead of per-tile sync |
| FNX_GEMV_TILE | 8 | rows-tile width for tiled GEMV (2/4/8) |
| FNX_GEMV_MULTI | ON | merged multi-tensor single-launch GEMV (T=1 dense) |
| FNX_MC_Q8 / FNX_MC_Q5 | ON | multi-column verify GEMV (P10d) |
| FNX_MC_R | unset | P11-Q.2 live: unset = per-shape measured autotune (fnx_gemv_mc_r_table.txt, one census line per shape); 1/2/4 force that R |
| FNX_MC_ROWGUARD | ON | bit-identical row guard in MC kernels |
| FNX_GEMV_R | auto-tune | force rows-per-warp (1/2/4) instead of runtime table |
| FNX_GEMV_R_TABLE / FNX_GEMV_R_RETUNE | fnx_gemv_r_table / OFF | tune-table path / force re-tune |
| FNX_GEMV_PEAK_GBS | 0 | override the runtime-probed theoretical peak (memclk x bus x2) used for the "% of peak" suffix |
| FNX_RD_PIN_SRC / FNX_LAND_PINNED / FNX_PINNED_XY / FNX_ACT_PINNED | ON/OFF/OFF/OFF | pinned read/dst staging variants |
| FNX_MAIN_STREAM | ON | use the main stream for grouped launches |
| FNX_GRP_EVENTS / FNX_GPU_BUSY / FNX_GT_SPLIT | OFF | per-kernel event timing probes |

### 6.3a Graphs (P10a remnants → P11-D)
| Var | Default | Meaning |
|---|---|---|
| FNX_GRAPH_CAPTURE / FNX_GRAPH_REPLAY | OFF | P10a whole-step capture+replay (live until P11-D replaces them) |
| FNX_CUDA_GRAPH | OFF | legacy single-GEMV graph experiment |
| FNX_RT_GRAPH | ON | device-router graph |
| FNX_HC_DEV_GRAPH | ON | HC-chain graph |
| FNX_RT_PROBE | off | diag: graph-launch overhead probe |

### 6.4 QSA / attention / KV
| Var | Default | Meaning |
|---|---|---|
| FNX_FA2 | ON | FA2 prefill (T>1) + fa2_decode (≥FNX_FA2_DEC_MIN, default 512 cells) |
| FNX_QSA_GPU / FNX_QSA_FUSED / FNX_QSA_HOIST | ON | device indexer scores / fused score+top-k / hoisted selection |
| FNX_QSA_IDX | ON | sparse selection (0 = dense, inert below 2051) |
| FNX_QSA_TILE | ON | tiled multi-head indexer batch |
| FNX_QSA_FP32 | OFF | fp32 QSA scoring (experiment arm) |
| FNX_IDX_T / FNX_IDX_F16 | ON | batched indexer projections / f16 index dot |
| FNX_QSA_ROPE_DEV | ON | rope on device with the GDN chain |
| FNX_POS_DEV | ON | P11-D: rope reads pos_start from the device g_step block (gated bit-exact by rope_dev selftest) |
| FNX_QSA_DEV | ON | P11-D: QSA score/tau/pick chain reads c/n_vis from g_step (gated bit-exact by qsa_dev selftest) |
| FNX_ATTN_DEV | ON | P11-D: fa2_decode graph-safe args (n_kv/nsplit via g_step, fixed slot stride 24); gated bit-exact by fa2_dev selftest |
| FNX_QSA_PAR_MIN | 512 | min cells before parallel-for for attention heads |
| FNX_FA2_PIN_SRC | OFF | pinned staging for fa2 inputs |
| FNX_KV_Q8 | ON | int8 QSA KV (Q8 interleaved) |
| FNX_KV_ROT | ON | V rotated by FWHT-256 (recovers Q8 rounding loss); FNX_FWHT_CHECK ON validates |
| FNX_KV_F16 | OFF | fp16 KV debug path |

### 6.5 GDN / HC / router / head
| Var | Default | Meaning |
|---|---|---|
| FNX_GDN_DEV | ON | device GDN conv/norm/recurrence chain |
| FNX_GDN_OVERLAP | ON | overlap chain stages across tokens |
| FNX_GDN_SELFTEST | ON (gate) | =0 skips the one-time chain verification (not recommended) |
| FNX_GDN_GATE_DEV | ON | GDN head (dots+sigmoid+softplus) on device; no AB D2H; graphs skip the H2D node; =0 = raw-dot A-phase (p11dgate) |
| FNX_HC_DEV / FNX_HC_FUSED / FNX_HC_T | ON | device HC mix / fused down+inject+silu+up / T-batched HC |
| FNX_HC_Q8 | ON | HC weights in Q8 |
| FNX_HC_T_CHECK | OFF | diag: device-vs-host HC compare (doubles the call) |
| FNX_DEV_ROUTER | ON | device softmax+top-10 (T=1) |
| FNX_ROUTER_T | ON | batched router projection tiles |
| FNX_TOP1 | ON | device argmax fused with head GEMV (fail-closed self-check) |
| FNX_FAST_SIG | ON | vectorized sigmoid |
| FNX_ROPE_GPTJ | OFF | 1 = GPT-J interleaved rope (0 = split-half, correct for this model) |

### 6.6 Threads, pools
| Var | Default | Meaning |
|---|---|---|
| FNX_CORE_PIN | ON | pin pool threads to cores |
| FNX_HOST_CORE | last | host-side worker placement (off/first/last/sibling) |
| FNX_POOL_SPIN | 20000 | worker spin before parking (~150 µs; measured default) |
| FNX_SPIN_SYNC | ON | spin-wait CUDA syncs (dispatch latency on WDDM) |

### 6.7 Speculation (P11-F/P12 — names reserved, not implemented yet)
`FNX_SPEC` (OFF until P11-F), `FNX_SPEC_WINDOW`, `FNX_SPEC_NGRAM`, `FNX_MTP`, `FNX_SHORTLIST`. They will land with this table updated; the reserved names are documented so tests can already set them harmlessly.

### 6.8 Diagnostics & safety
| Var | Default | Meaning |
|---|---|---|
| ⚠ FNX_ALLOW_ENGINE | OFF | allow startup when another engine is running (the guard otherwise refuses — one-engine rule) |
| FNX_ALLOW_CPU_FALLBACK | OFF | allow the ~9-minute CPU path if CUDA init fails (refuses by default, fatal instead) |
| FNX_DIAG | 10 | deep per-step decode diagnostics every N steps |
| FNX_VERBOSE | OFF | per-tensor requant/decision logs |
| FNX_CUDA_PROBE | OFF | cudaMemGetInfo segments at each phase |
| FNX_WRITE_PROBE / FNX_PARK_ROUNDTRIP / FNX_PARK_SAVE / FNX_PARK_LOAD | off | arena-write, park-restore latency probes; park state save/restore to a file |
| FNX_ALLOW_CPU_FALLBACK | OFF | allow the ~9-minute CPU path when CUDA init fails (default: fatal refusal) |

---
*End of MAIN_PLAN_v8. Phases are owner-gated: after each phase's gate passes and the owner approves, the next starts. Progress.md records every number.*
