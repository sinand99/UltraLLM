# ARCHITECTURE ANALYSIS — UltraLLM vs Strata vs TinyInfer vs llamAmpere

**Date:** 2026-12-19 · **Box:** Ryzen 9 5900X (12c/24t, AVX2) · 64 GB DDR4 · RTX 3070 Ti 8 GB (sm_86, 48 SM, unlocked: FP16/BF16 68 TF, TF32 37 TF, fp32 ~2.17 TF, pinned DMA 26.3 GB/s measured)
**Model:** Qwen3.8-Flash-Next GSQ-RCO IQ3_S · 101.71 GiB · 48 layers (36 GDN + 12 QSA) · n_embd 2560, hc=4 (W=10240) · 512 experts top-10, FE=640 · PLE table [160, 320001536] IQ4_NL 28.8 GB · expert blob IQ3_S ≈ 2.18 MB [E, from Strata `generate.cpp:5928`: full IQ3_S expert arena = 51 GiB / 24576]

**Sources.**
- Our engine: `src/core/forward.cpp` (full read), `src/cuda/gemv_quant.cu`, `docs/STATUS_15-12-2026.md`, `docs/P10_plan.md`, `Progress.md`, `logs/p10e_on.txt`, `logs/p10d2_*.txt`.
- Strata engine (`G:\AI\Text\Apps\Strata`, vendored copy): full-architecture maps of `src/program/generate.cpp` (17.4k lines), `src/core/verify.cpp` (6.6k), `src/prefill/prefill.cpp` (9k), `src/core/session.cpp`, `expert_cache.hpp`, `auto_cache.hpp`, `spec/*`, `mtp.hpp`, `dflash2.hpp`, `kernels/cpu/pool.hpp`, `core/vmm.cpp`. All Strata claims below carry their file:line.
- TinyInfer engine (`G:\AI\Text\Apps\tinyinfer`): whole engine read (~3.4k lines): `src/cuda/kernels.cu` (714), `src/cuda/gpu_engine.cu` (334), `src/cuda/kernels.cuh`, `src/model_file.cpp`, headers, README benchmark tables, `docs/FORMAT.md`. Cross-checked against our `src/cuda/gemv_quant.cu` / `forward.cpp` to mark what we already have vs. lack.
- llamAmpere engine (`G:\AI\Text\Apps\llamAmpere`, llama.cpp fork tuned for sm_86): docs read in full (`QWEN_AMPERE.md`, `docs/KV-cache-quantization.md`, `docs/kv-stream.md`, `docs/speculative.md`, `docs/mtp-vocabulary-shortlist.md`, `docs/flash-next-mtp-quants.md`), release-notes/CHANGELOG mined by scout, key custom kernel files existence-verified in `ggml/src/ggml-cuda`. Plus `docs/NVIDIA_Ampere_Architecture_Tuning_Guide.pdf` (ours) read in full for sm_86 facts.
- Ground truth runs: `strata-iq3_s.log` + `strata-iq3_s.json` (same machine), our `p10d2/p10e` logs.
- Tags: **[M]** measured in our logs, **[V]** verified in code, **[E]** arithmetic/estimate, **[R]** stated with numbers in llamAmpere's own docs/release notes (their box, not ours).

---

## 0. Executive summary

1. **The AGENTS.md targets are exactly what Strata achieves on this machine.** Its own log on this box: prefill **922–934 tok/s** (81–90k-token prompts, chunks auto-cut at 1765–2035 tokens), decode **37.6–39.2 tok/s** with `--spec 4` drafts. Base decode without drafts is lower (≈25–30 [E] from the draft-acceptance rates 154/333 etc.). Our current measured: prefill **~61 t/s**, decode **~11 t/s**.

2. **The gap is not one bug; it is three orthogonal architecture gaps.** Ranked by measured cost:
   - **G1 Arithmetic.** Our dense path is fp32 CUDA-core GEMV at 1.1 TFLOP/s (50 % of this GPU's fp32 peak) [M]. Prefill dense phase = 4.7 s of 8.3 s/chunk [M]. A pure-fp32-GEMV prefill can **never** exceed ~150 t/s here; Strata runs tensor cores (dequant→FP16/BF16 cuBLAS for dense, int8 MMQ for experts). This alone caps every other optimization.
   - **G2 Expert supply (decode).** Our resident hit rate is **5.6 %** streamed 37.5 % CPU 56.9 % [M, `moe split:` line]; the CPU tier runs at 10–12 GB/s cold. Strata holds only ~200–600 expert slots on this 8 GB card yet sustains **36.9–48 % lookup hits + 16.6–21.5 % GPU-streamed** because the cache is pre-filled from an **offline profile ranking all 24576 pairs** and continuously **gain-swapped** (`--adapt-every 1 --adapt-swaps 160`), and its CPU pool is a first-class tier measured at **33.7 GB/s on 6 cores** with a measured PCIe split (`--pcie-frac 0.35`).
   - **G3 Orchestration.** Our decode is host-driven per-op: ~124 launches+syncs per token, 15–17 ms "gap" outside phase timers [M], 0 CUDA-graph replays active in the reference run [M `graph: builds=0 replays=0`]. Strata's whole token window is **one CUDA graph across all 48 layers**; host↔device coupling is a **mapped-pinned doorbell**, not a sync; steady-state decode = **1 graph launch + 1 stream sync per token** (0 host CUDA calls when experts are all-resident).

3. **Reachability verdict.**
   - **Prefill 900–1800 t/s: reachable, and the arithmetic forces it.** The expert-streaming byte floor per chunk is ~53.6 GB (48×512 experts ≈ all-distinct once T ≥ 512) *independent of chunk size*; per-token cost falls 1/T. At our measured 26.3 GB/s the ceiling is 248 t/s at chunk 512, 992 at 2048, 1988 at 4096 — Strata's measured 922–934 lands exactly on the 2048 row at 93 % efficiency [E]. **Chunk 512 can never reach the target at any speed of compute.** Reaching the ceiling also requires G1 fixed (dense and MoE on tensor cores), which is what lets Strata spend 90 %+ of chunk wall-time on pure DMA.
   - **Decode 30–37 t/s: reachable only with all four of: G1 (device-resident dense on TC), G2 (profile-ranked + persistently-adapting expert cache + faster CPU tier at its claimed 24 GB/s AVX2 rate), G3 (step graph + doorbell), and device-resident attention already in place (ours works).** Numbers in §2.2. Without G2's hit rate and G3, the byte floor (1046 MB experts/token at 26.3 GB/s = 40 ms) caps decode at ~25 t/s even before adding dense.
   - Speculative decoding (suffix drafter = free, MTP = +0.9 GB VRAM) is how Strata converts a ~25–30 t/s base into 37.6–39.2 [E]; our 60–70 t/s stretch target needs it.

4. **What we keep.** Bit-exact reference discipline, fail-closed fallbacks, GGUF-driven geometry (Strata's is **compiled-in** — `geometry.hpp:24-54`; it runs exactly one model shape), and our existing device-KV/QSA/GDN kernels, which are architecturally comparable to Strata's already.
5. **TinyInfer (§8) supplies the cheap, proven half of G1/G3.** A 3.4k-line dense engine runs its entire decode step inside one CUDA graph at **77 % of peak bandwidth on Windows/WDDM** — the concrete existence proof for P10a mechanics — and its GEMV instruction budget (per-group single scale-multiply, padded shared-x, autotuned rows-per-warp) plus its per-shape "% of peak" bench harness lift directly onto our code. Several fixes are half-built on our side already: we have the 2^23 exponent trick (`gemv_quant.cu:214`) but still multiply the q8 scale **per element**, and we host-scan ~1 MB of logits per token instead of argmaxing in-graph.
6. **llamAmpere (§9) is the same-model-family proof on the same GPU generation.** A llama.cpp fork tuned **exclusively for sm_86 8–24 GB cards** runs the Qwen3.8 family (GDN + QSA + hc=4 + MTP — our architecture; their artifacts even name `Swift-Qwen3.8-Flash-Next-GSQ-RCO`): it fuses hyper-connection mixing to **2 kernels at 1–8 token widths** (`hc-fused.cu:1-13 [V]`), reads packed **4-bit KV records directly as MMA operands**, keeps experts behind a **profile-seeded cache with device-published address tables** resolved on-card (`topk-moe-device.cuh [V]`), drafts over a **65K-row vocabulary shortlist read straight out of `output.weight`** (0.19 ms vs 1.1–1.5 ms full head, +8.45 % E2E [R]), argmaxes verify rows **on-GPU**, and runs whole-step CUDA graphs when wanted (`whole-graph.cu [V]`). It independently confirms DECISIONS C/D/E/F and contributes concrete additions to F (draft-vocab shortlist, GPU verify, a bit-identical **width-stable verify** trick, `wstable.cu [V]`).

---

## 1. Ground truth on this machine (the calibration table)

| Metric | UltraLLM (measured, `logs/p10d2_*`, `p10e_on`) | Strata (measured, `strata-iq3_s.log`) |
|---|---|---|
| Prefill 512-chunk wall | 8.3–8.5 s (≈61 t/s) | — |
| Prefill chunk policy | 512 default (`forward.cpp:2876`); ladder off; rungs 1536/2048 "do not fit" (comment `:2867-2870`) | **auto: 1765–2035 tokens**, borrowed from expert-cache slots |
| Prefill | 922.5 / 930.8 / 934.2 t/s on 82–90k prompts |
| Decode t/s | ~11 (wall 88–93 ms/token) [M] | 37.6–39.2 with `--spec 4`; base ≈25–30 [E] |
| Decode phase split | dense 19.3, moe 45–53, gdn 4.8, head 1.5, **gap 17 ms** [M] | — |
| Decode expert supply | resident **5.6 %** / streamed 37.5 % / CPU 56.9 % of 480 rows; `f_eff=0.397` "coverage-bound" [M] | cache hits **36.9–48 %** + GPU-PCIe 16.6–21.5 %; rest CPU pool |
| Expert cache size | 1565 slots / 2.6 GB (bigger than theirs) | ~112–212 slots cited for 8 GB/128K (`generate.cpp:8669-8673`); this box: a few hundred |
| CPU expert rate | 10–12 GB/s measured (cold), ~24 GB/s claimed | **33.7 GB/s on 6 cores** (`kernels/cpu/pool.hpp:183-235`, AVX-512 box; ours AVX2) |
| Dense weights in VRAM | 3.57 GB of quantized copies chosen per census [M]; rest streamed from mmap each forward | **4.522 GiB dense arena, always resident, written once at load** (`generate.cpp:5622-5676`) |
| CUDA graphs | infrastructure for GDN/HC/router chains; **replays=0** in reference run [M] | one graph per (window-type, T); 1 launch + 1 sync per token |
| KV | Q8 interleaved 544 B/row, selection-staged ≤2051 cells or device window ≥512 | int8/Q4_0/K8V4; 32768-of-98304 cells resident + pinned-RAM authority; VMM elastic |
| Speculation | verify-phase plumbing exists in `forward.cpp` (FwdPhase::Verify), no drafter/scheduler live | MTP (0.9 GB, all 512 drafter experts resident) + DFlash2 + suffix lookup, chosen per round by a measured cost model |

Strata's serving config on this box (`strata-iq3_s.json`): `--expert-cache auto --prefill auto --spec 4 --max-context 131072 --kv int8 --kv-resident 4096 --pcie-frac 0.35 --adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97 --vram-reserve-mib 768`.

---

## 2. Byte-rate physics — why the targets have the shape they do

### 2.1 Prefill ceilings (expert streaming is the floor)

Per chunk of T tokens (T ≥ 512), essentially **all 512 experts of each layer are routed at least once**, so each chunk must read 48 × 512 expert blobs ≈ **53.6 GB** of expert weights over PCIe (if not resident) — *constant per chunk, so cost per token falls as 1/T* [E]:

| chunk T | expert MB/token | PCIe ceiling @26.3 GB/s | our dense fp32-GEMV ceiling |
|---|---|---|---|
| 512 | 104.7 | **251 t/s** | ~150 t/s [M, Progress.md] |
| 1024 | 52.3 | 502 t/s | — |
| 2048 | 26.2 | **1003 t/s** | Strata measured here: 922–934 (93 %) [M] |
| 4096 | 13.1 | 2007 t/s | ← AGENTS.md target 900–1800 lives here |

Dense unique bytes/chunk ≈ 4.5–5.3 GB (Strata's arena size [V]) — streaming that per chunk is only ~0.19 s; **our measured 4.7 s is compute-bound, not byte-bound** (250 GB of tile re-reads at 1.1 TFLOP/s [M, Progress.md P10d.2]). G1 is the binding constraint at T=512; at T≥2048 with TC arithmetic, the chunk wall approaches pure DMA and ~1 s.

### 2.2 Decode arithmetic (T=1)

Per token the model must touch **480 expert rows = 1046 MB** + ~4.5 GB dense (already resident — free if cached) + KV reads (windowed).

- All-streamed: 1046 MB / 26.3 GB/s = **40 ms → 25 t/s ceiling.** So >30 t/s *requires* VRAM hits or a fast CPU tier.
- Strata's actual mix on this box: ~40 % hits (no transfer) + ~18 % PCIe (~190 MB → 7 ms, pipelined) + ~42 % CPU (~440 MB at ~30 GB/s → 15 ms, **executed concurrently** with GPU work via the doorbell). Layer wall ≈ max(GPU stream+compute, CPU tier) ≈ 25–30 ms/token → their base decode. Then `--spec 4` at ~46 % acceptance → 37.6–39.2 [E].
- Us at the same mix: CPU tier at 10–12 GB/s makes their 15 ms into 37–44 ms [M cold]; dense 19.3 ms launch-bound adds instead of overlapping; +17 ms gap. Fixing only G3 → ~45 ms → 22 t/s. Fixing G1+G3 but not G2 (5.6 % hits) → stream 917 MB = 35 ms + dense 6 → ~23 t/s. **All three are required for 30–37.**

---

## 3. UltraLLM — architecture as built

Single forward path `forward_run` (`src/core/forward.cpp:2840`) serves prefill (T=512 chunks), decode (T=1) and a Verify phase with the same layer loop (`:3147`). All statements [V] unless tagged.

### 3.1 Startup & residency (VRAM budget)
Order (per AGENTS.md/open_issues.txt and code): weights mmap/arena (44 GiB registered pinned main arena + hot arena ranked by prefill routing profile) → output head **fixed 521 MB** → MoE resident cache (`moe_context.cu`: `FNX_MOE_CACHE_GB` default 2.6, ranked by in-run prefill route profile, built once at last prefill chunk, `forward.cpp:5544-5570`) → KV hot cache/decode scratch shrink-to-fit. Dense GEMV weights: per-tensor **upload-on-demand** into a native quantized cache (Q6_K/Q5_K/Q4_K/IQ4_XS/IQ8_0-requant/Q8_0/IQ4_NL) — census on this run: **3.57 GB resident** across 737 tensors [M `vram census`]. PLE stays host-side (mmap rows; host RMS/dot/conv per token).

### 3.2 Decode step (T=1), measured wall 88–93 ms [M]
Per layer, strictly sequential host orchestration:
- **PLE**: grouped GEMV + host RMS/dot/conv (AVX2, bit-exact to reference) — host work between launches.
- **HC mix**: `hc_mix/hc_mix_T` via merged multi-tensor GEMV (`gemv_gpu_multi_t`, P4c/P5b merge paths).
- **GDN**: qkv/gate GEMV (grouped); alpha/beta dots **on CPU** (`P_GDN_AB`); conv+recurrence+epilogue run as a per-layer **CUDA-graph chain** (`native_gdn_chain` at T=1, `:3424-3445`) — the only graphed component; RoPE device-staged.
- **QSA**: indexer projections BF16 GEMV → device indexer scoring → selection (device top-k) → attention: `fa2_decode` over a **device-resident KV window** (≥512 cells) or `fa2_decode_sel` staging ≤2051 selected cells; CPU AVX2 fallback; gate + un-rotation on host; attn_output via `gemv_gpu_group_t`. This whole area is architecturally comparable to Strata's (Q8 interleave vs their int8/Q4_0; our STATUS P9 work).
- **MoE**: router GEMV + `native_router_top10` on device (T=1) [V]; host buckets 10 pairs/expert; **resident** experts (5.6 %!) → `moe_gu_batch_submit` (fp16 WMMA grouped, ≤MOE_MAX_BATCH pairs); **misses** split by measured ratio `g_pcie_f` (seed 0.523, autotuned): share `k` → pinned ring DMA (`moe_down_upload_async`, hot-arena-first, main-arena fallback) then GPU; rest → **CPU AVX2 fused i-quant** (`fused_dot`, x4/dn4 multi-x kernels, default ON with bit-exact self-checks); host reduce of 10 rows; shared expert async GEMV [T=1] on native stream.
- **Head**: 521 MB resident; argmax host-side.
- Measured sub-timers [M]: moe A (gate+up CPU) 38.1, moe B 18.4, gap 15.5, dense 19.3, `graph: builds=0 replays=0 direct=909216`.

### 3.3 Prefill chunk (T=512), measured wall 8.3 s [M]
Same loop at T=512. Dense = **multi-column GEMV tiles** (`kind_t`, 11040 calls/chunk, 0 fallbacks [M]) — fp32 CUDA cores, 1.1 TFLOP/s achieved (≈50 % fp32 peak) → dense 4.7 s = 56 % of wall. MoE = **`moe_grouped_layer`**: all active experts uploaded per chunk into the grouped driver's own pool, WMMA fp16 grouped GEMM — gpu=245760 = all pairs [M], moe 2.2–2.3 s (≈ PCIe-bound at 22 GB/s effective, i.e. already near its floor). GDN chunked device chain, GSA fa2_prefill sparse/Q8 [V]. P10d.2 (row-blocked MC kernels R=1/2/4) **neutral** [M] → x-traffic not the wall; the wall is arithmetic [M, Progress.md].

### 3.4 Graphs, speculation
- Graph infra: GDN chain (T=1 and _T), HC device chain, device router — but the reference run shows **0 replays** in the GEMV path (`graph_wanted` gate `gemv_quant.cu:1631`); whole-step graph not implemented (P10a).
- `FwdPhase::Verify` exists (MoE skips the grouped path in Verify, `:4980`), PLE/spec plumbing partially present — **no drafter, no scheduler, no cost model live** (P10b pending).
- Numerics: bit-exact CPU reference (`g_ref`), bit-exact gates for every CPU kernel change, KL/top-1 gates for GPU-path numerics. This is a real, enforced discipline.

---

## 4. Strata — architecture as built (all [V] at the cited file)

### 4.1 Startup VRAM budget — strict priority + degradation ladder (`generate.cpp:5622-8760`)
1. Dense weight arena **first**: one `cudaMalloc(4.522 GiB)` plane-segment arena, always resident (`weights.hpp:18-22`). Optional `NativeDense` (GGUF-native projections — prefill **requires** native weights) and `STRATA_HC_REQ8` (HC→int8, freed VRAM goes to the expert cache).
2. Session state for the **whole** `--max_context`: QSA KV pools + indexer pools + GDN recurrences/conv + PLE history (`session.cpp:38-72`); int8 KV at 262K ≈ 3.24 GiB [E]. Elastic mode (`--kv-grow`): pools are **CUDA VMM ranges**, 2 MiB chunks committed only for reached cells, grown by stealing the expert cache's coldest slots down to a 128-slot floor — *addresses never move, captured graphs stay valid* (`generate.cpp:10785-10950`, `vmm.cpp`).
3. Head + drafter (MTP ≈ 0.9 GB incl. **all 512 drafter experts resident**, 708 MB) — head may fall back to mapped host RAM as last resort (3× slower decode, "12.7 against 36.1 tok/s" [V in-code measurement]).
4. **Expert VRAM cache LAST**: `slots = (free − reserve)/blob`, WDDM auto-reserve 2560 MiB, escalation ladder down to "prompt path takes its own buffers"; then **pre-filled 100 % from the offline profile** ranking all 24576 pairs (`make_profile.py`, `expert_cache.hpp:5-16` — measured hit h: first-touch 0.4864 → profile 0.6447; no cache 0.0456). One slot is byte-compared at startup (wrong residency yields a plausible token, never an error).

### 4.2 Expert cache: never evicts; static plan + gain swaps
Unit = one expert blob (gate|up|down). No LRU: "the cache is full from the first token; the profile is the policy, not a hint" (`generate.cpp:9068-9072`). Runtime adaptation (`generate.cpp:14185-14330`): every `--adapt-every` **verify rounds**, ≤`--adapt-swaps` swaps ranked by decayed usage gain, copies on a dedicated `adapt_stream` (batched `cudaMemcpyBatchAsync`), **device residency table patched incrementally** (`res_patch`), and an `AdaptGate` doorbell tells the window "an expert of layer *l* is in flight — wait here before serving it". Learned profile saved on exit. Host tier = full pinned arena (`pin_blobs` locks source pages); `--mmap-experts` alternative.

### 4.3 Decode — one CUDA graph per token window
`cudaGraphLaunch(exec_[…][T])` — **all 48 layers in one graph** (`verify.cpp:3386`). Per layer inside the graph: attn → mixer → norm → moe_route → **doorbell** → shared expert → (device copy of the CPU's outputs) → combine → HC write; the graph is deliberately split at each layer (`layer.hpp:149-176`, the "L100 bug": a delayed CPU answer mixes layer l+1 weights with layer l's experts). Device→host = **mapped pinned memory**: graph kernel writes rows+ids+weights and increments a seq counter; the host *spins*, runs the CPU expert pool for that layer, sets the flag back (`verify.cpp:2270-2281, 3447-3539`). Zero doorbell if the device residency table says all-resident — the graph plans the hits itself and the host does nothing (`verify.cpp:2261-2266`). Head argmax on device into mapped `h_out_` — greedy needs no sync. Acceptance exact by construction (every window kernel is bit-identical per token, `verify.hpp:1-16`). Commit = a replayed commit-graph for GDN/indexer tails on the kept prefix. **Steady state: 1 graph launch + 1 stream sync per window** (+ copy-stream event if PCIe share used), 48 doorbell hand-offs (CPU tier in-graph) or zero.
The CPU expert pool: workers pinned to every physical core, **the main thread also drains**; measured 33.7 GB/s = 663.6 MB in 19.71 ms/token on 6 cores (`pool.hpp:183-235`). CPU/GPU miss split = measured `--pcie-frac` (0.55 native default, scaled from a PCIe probe, auto-refined in the first decode windows, per-layer rebalance option).

### 4.4 Prefill — chunked pipeline borrowing the cache's VRAM
- Chunk = "largest on a 256-token grid (cap 8192) whose buffers the expert cache can lend" (`generate.cpp:950-955` + `fit_out_rule.hpp`); measured chunks on this box: **1765–2035 tokens**. Prompt scratch and expert slots **trade the same memory** (`prefill.hpp:76-83`, `relayout`).
- Per chunk: one arena carved in a fixed order (`carve:2649`, `bytes_needed_impl:3560+`); token ids/PLE rows/routing tables uploaded through a pinned `up_ring`; embeddings gathered on device.
- Per layer (× 2 halves): norm+row-scale **fused into one image** (`xn16` BF16/FP16) written **once**; every dense GEMM reads that image (`:4880-4901`). Dense projections = **cuBLAS tensor cores**, weights BF16 or **dequantized on the fly into a reusable scratch** (optionally on a side stream — `gemm.hpp:4-7,74-78,96-101`).
- GDN: device-resident state across chunks; chunked scan = 3 kernels (cumsum/kkt/fwd), fp32, chunk=64 (`gdn_chunk.cu`). QSA: device TC block-scores + top-k selection, whole-chunk tensor-core gated attention, KV stored **Q4_0/int8** in VRAM/host/staging three tiers.
- MoE: router TC GEMM → **device top-K** → ids D2H via pinned ring → **exactly one `cudaStreamSynchronize` per MoE layer** (`:5582`, the sync also orders the grouping tables); host grouping of 5K ints is the only host work. Shared expert **deferred** to overlap grouping (`:5399-5401`).
- Expert supply: at chunks ≥ `stream_all_min()` (floor 1024, card-refined — `stream_floor_rule.hpp:20`) a **streamed walk**: every non-resident expert of the layer streamed **once in id order** through a device ring (`stage_dev[0..ring)`) — entries not routed just release their slot. A **Stager thread pool** (`:1077`) fills a 16-deep pinned ring; a copy stream + per-slot CUDA events order DMA against kernels with **zero per-layer host involvement**; resident experts are read **in place** (zero copies), optionally MMQ directly from cache slots. Below the floor: measured **CPU share** of experts (`arm_cpu_share:3633`, auto ON, same int8 contract on both sides).
- Expert math: **MMQ — weights stay quantized, activations→q8_1 once per token** and shared across all 10 slots; int8 tensor cores; **16 experts per grouped launch** (`moe_mmq.hpp:2-6,39`, `prefill.cpp:1855`); fused int8 (IQ3_S→int8 in smem, mma m16n8k32) as `STRATA_PF_FUSED` opt-in. Combine = one device kernel incl. shared-expert gate (`moe_combine:7121`).
- **Prefill never runs the LM head.** The prompt tail is merged into the first decode window (`generate.cpp:20305`, `verify.cpp:2618`); head VRAM is *lent to prompt buffers* meanwhile (`prefill_head_alias:7898-7919`). DFlash2 taps are written inside the layer loop (`df2_tap_rows:7394`). A **layer-major multi-prompt pass** (`run_layer_major:7817`) shares streamed experts across several prompts.

### 4.5 Conversation/multi-session
Positional KV is never copied (rewind = overwrite); running state (GDN + tails + PLE hist ≈ **118 MB**) is the checkpoint budget; parked conversations' VRAM yields to live KV under KV-grow. Multi-session serving batches S sessions' rows into the same window graph (`verify.hpp:252-298`); `--pipeline-windows 2` alternates two graphs on one session.

### 4.6 Speculation = economics, not a bolt-on
Three drafters: **suffix/prompt-lookup** (trigram hash, ~0 cost, on by default), **MTP** (model's own layer, own graphs + KV ring, all 512 drafter experts resident, 0.9 GB), **DFlash2** (5-layer block drafter reading HC hidden-state taps, 7 drafts/pass, int8 lineage log). Per round the controller maximizes `E[committed]/T(round)` over {none, lookup-k, MTP-k≤8} with per-position acceptance EMAs and **measured** cost tables (`spec/controller.hpp:1-45`). Prefill pre-builds the drafter's KV in batches (`prefill.cpp:2880-2960`).

---

## 5. Deltas, with pros and cons

| # | Dimension | UltraLLM | Strata | Why Strata's choice wins on this HW | Cost / our counter |
|---|---|---|---|---|---|
| D1 | Dense arithmetic (prefill) | fp32 SIMT GEMV, 1.1 TF [M] | dequant→FP16/BF16 scratch + cuBLAS TC (68 TF) | prefill is byte-bound only if GEMMs hide under DMA; fp32 GEMV caps at 150 t/s [M] | numerics no longer bit-exact → must move to KL+top-1 gates (we already gate GPU paths that way). VRAM: reusable scratch only |
| D2 | Dense arithmetic (decode) | GEMV per tensor, 124 launches, 19.3 ms | all dense resident (4.522 GiB arena), MMVQ multi-column / TC inside one graph | dense bytes/token ≈ 4.5 GB resident — no transfer, graphed, overlaps | their dense arena *permanently* eats 56 % of an 8 GB card — possible only because KV is int8/Q4 and elastic; forces their whole memory design |
| D3 | MoE arithmetic | WMMA fp16 grouped (prefill), WMMA per-batch (decode) | **MMQ int8 TC**, weights never dequantized, activations q8_1 once/token, 16-expert group launches | ~2× TC throughput of fp16 WMMA on Ampere, no dequant pass, half the activation traffic | int8 activation contract changes numerics on BOTH sides (they keep CPU/GPU parity by using the same int8 contract — we could do the same and keep CPU reference clean) |
| D4 | Prefill expert supply | per-pair resident/stream/CPU split with autotuned f; upload per chunk | **streamed walk**: all layer experts once per chunk in id order through pinned-ring→copy-stream→device-ring, events only; CPU share only below chunk floor | with T≥1024 the walk is provably cheaper than per-miss decisions and runs at raw PCIe; matches the 1/T byte law | needs chunk ≥1024 + the ring machinery; useless (and wrong) at small T — keep our split for decode |
| D5 | Chunk policy | fixed 512; ladder max 2048 "does not fit" | **auto = largest chunk the cache can lend** (256 grid); prompt scratch and expert slots are one fungible budget | the prefill ceiling is 1/T — chunk size is the single biggest prefill lever (§2.1) | long-chunk latency granularity; VRAM accounting must be exact (their degradation ladder is the model to copy) |
| D6 | Decode orchestration | host per-op, 124 syncs/token, gap 15–17 ms [M], graphs idle | **one graph per window**, mapped-pinned **doorbells**, CPU experts *inside* the graph, device sampler, commit graph | removes launch+sync cost entirely; enables CPU/GPU tiers to overlap exactly; 0 host CUDA calls when resident | capture complexity under WDDM (they keep per-width graph families, `host_graph_launch_test.cu`), split-graph correctness traps (L100 bug) — but the payoff is ~15–20 ms/token |
| D7 | Expert cache policy | rank from in-run prefill profile, build once, P3d adapt ticks weak; 1565 slots → 5.6 % hits | **offline profile over 24576 pairs + learned save-on-exit + gain-based swaps every round, batched DMA, incremental device-table patch, adapt doorbell** | their 40 % hits from ~200 slots vs our 5.6 % from 1565: ranking + continuous adaptation dominates raw size | profile corpus/learned-profile files; swap bookkeeping; must keep device/host tables consistent (their byte-compare + `res_patch` discipline) |
| D8 | CPU tier | i-quant AVX2 fused_dot (claimed 24, measured 10–12 cold GB/s), main thread idle between | dedicated pinned pool, all physical cores, main thread works too, 33.7 GB/s, split auto-tuned against link probe | at 480 rows/token the CPU tier is a *third of decode* — its rate and overlap decide t/s | none — this is free performance; we have the kernels, not the pool discipline |
| D9 | KV/context | Q8 interleaved, window/staged selection (P9 work) | int8/Q4_0/K8V4 + **VMM elastic pools sharing one arena with the expert cache**; 32768 cells resident + pinned authority | at 262K, KV is 3.2–6.3 GiB — only a shared fungible arena makes both KV and cache viable at once | VMM = CUDA driver complexity; our Q8 is bigger than their Q4 — headroom for cache if we adopt Q4/K8V4 |
| D10 | Selection | device indexer scores/top-k already; some host sort paths | fully device top-k in-graph | necessary for zero-host decode | mostly done already |
| D11 | Head | resident 521 MB, runs in prefill too, host argmax | never in prefill (merged into first window); device argmax → mapped memory; can fall back to host-RAM head to buy cache | saves a prefill pass + one sync/token + up to 0.41 GB for cache | small but cheap to take |
| D12 | Speculation | Verify phase exists; no drafters/controller | suffix (free) + MTP + DFlash2, per-round cost model, exact acceptance | 1.3–1.5× on decode; the suffix drafter is essentially free and weightless | MTP = +0.9 GB VRAM (must come out of cache — same fungible-budget problem); DFlash2 needs taps in the prefill loop |
| D13 | Model generality | GGUF-driven geometry, any shape the loader accepts | geometry **compiled in** (`geometry.hpp:24-54`), pack format, one model | (ours wins) | — |
| D14 | Numerics discipline | bit-exact reference + gates everywhere | bit-identical *within* their contract only; TC/int8 everywhere; KL ~0.004 accepted | (ours wins for correctness assurance; theirs is a deliberate product decision — verified exact acceptance still holds inside their engine) | we already gate GPU numerics by KL; D1/D3 just move more of the engine onto that yardstick |

---

## 6. Root causes of the performance gap — linked to evidence

1. **Prefill, 16× gap:** dense arithmetic (D1/D3): 4.7 s/chunk fp32 SIMT at 50 % of fp32 peak, cap 150 t/s [M Progress.md]; chunk 512 puts the expert-DMA ceiling at 251 t/s [E §2.1] and we're at 61 because tile re-reads (250 GB [M]) add 10× the unique bytes. Fix order: TC arithmetic → chunk auto-borrow → streamed-walk supply. MoE grouped WMMA is already near its DMA floor at 512 (2.2 s of a theoretical 2.0 [M/E]) — do NOT redesign prefill MoE first; it only *becomes* the floor after dense is fixed.
2. **Decode, 3× base gap:** (a) CPU+stream tiers dominated by a **5.6 % cache hit rate** — 595 MB/token on a 10–12 GB/s CPU path [M] (D7/D8); (b) 15–17 ms pure gap + 19.3 ms launch-bound dense on 124 host round-trips (D6/D2); (c) graph infra exists but replays 0 (D6). Their 40 % hits from fewer slots proves it is the policy, not the size.
3. **Not root causes:** QSA attention (our device-window/staged path is at parity by P9 design), GDN decode chain (already graphed; 4.8 ms), router (device top-10 exists), MoE plan overheads (plan=0.20 ms [M]).

---

## 7. What has to change — ordered, with the decision points

The P10 sequence (P10b → P10d+P6d → P10c+P10a) already maps onto G3 (orchestration) and part of G1. This analysis adds the missing halves. Proposed order (each step independently gated by our ids/KL discipline):

1. **DECISION A (prefill arithmetic) — recommend: Strata's D1.** Dequantize dense weights per half-layer into a reusable FP16/BF16 device scratch + cublasLt GEMM over the once-built input image (their `native_proj` pattern, `gemm.hpp:4-7`); *not* q8_1-dense+dp4a (bloats VRAM without a TC win on Ampere for dense). The existing P6e WMMA grouped path stays for experts for now. Gate: KL + top-1 (bit-exactness ends at this boundary).
2. **DECISION B (chunk auto-borrow).** Implement the fungible budget: prompt scratch borrows MoE-cache slots (their `relayout`/`fit_out_rule` model), auto-pick the largest 256-grid chunk that keeps ≥128 cache slots; prefill MoE switches to **streamed-walk** supply at chunk ≥1024 (per-layer id-order streaming, pinned-ring + copy-stream + events, no per-layer decisions). This is the 900–1000 t/s step. Expect: dense fixed (step 1) first, or the chunk just exposes it.
3. **DECISION C (expert cache policy, decode).** Offline profile (ranked from real routing corpora; we can harvest our own prefill profiles + persist learned profiles like `--expert-profile-save`), fill 100 % of slots at startup, gain-based swaps every decode round with batched DMA + incremental device-table patch + in-flight gate. Target: ≥35 % hits on 2.5 GB, matching their ~200-slot box result. Also raise the CPU tier: pool discipline (pin physical cores, main thread drains), re-probe `cpu_now` warm; adopt their measured `--pcie-frac`-style auto-split (ours exists but is coverage-bound [M]).
4. **DECISION D (P10a whole-step graph + doorbell).** Capture the dense+GDN+QSA+router chain for one token as a graph; publish per-layer MoE plans through mapped pinned memory; CPU expert rows written into graph-visible buffers (their split-graph structure `layer.hpp:149-176`). Only after C — the doorbell design assumes a planning host that mostly *doesn't* wait.
5. **DECISION E (device MMQ for experts — D3).** int8 tensor-core expert kernels with activations quantized once per token, same int8 contract on the CPU tier. Big prefill-MoE and decode-resident win; numerics gated by KL. Do after 1–2 so prefill is already DMA-bound (then MMQ only buys the last ~30 %).
6. **DECISION F (speculation).** Suffix/prompt-lookup drafter first (no weights, no VRAM), verify-window cost model second (our FwdPhase::Verify exists), MTP last (0.9 GB from the cache budget — needs the fungible allocator from B). This is how 25–30 base becomes 37+ served.
7. Head: device argmax into mapped memory; drop the head pass from prefill (merge the tail row into the first decode/verify window later; interim: run head only on the final row — already near-free at 7.1 ms [M], low priority).

**Suggested P10 re-ordering:** A (dense TC) → B (chunk+walk) → C (cache policy+CPU pool) → D (graph+doorbell) → E (MMQ) → F (suffix spec). A+B target: prefill 900+. C+D target: decode base 30+. F target: 45–60 served. This replaces the P10 plan's §0 ceiling assumption (which priced 7 t/s for the graph alone without C).

---

## 8. TinyInfer — second reference engine: architecture and the liftable subset

:::note What this engine is, honestly
Dense-Llama engine from scratch: no MoE, no KV streaming, no expert cache, **no prefill at all** (roadmap item), fp16 KV, all weights resident, one CUDA graph per step, no cuBLAS. Its box is an RTX 3050 6 GB laptop GPU (20 SM, 168 GB/s) — different hardware, so its absolute numbers are context, not comparison (235.2 tk/s TinyLlama-q4 = 77 % of that card's peak, `README` bench table; 200→212→235 over three documented kernel rounds). Its value is that at 2,200 lines it demonstrates the **lower bound of G3 architecture** and a measured GEMV recipe — i.e., the cheap low-risk half of our plan. All claims [V] at file:line.
:::

### 8.1 Its architecture in one paragraph
`forward(token,pos)` = one 8-byte pinned H2D + `cudaGraphLaunch` + read-back of a 4-byte argmax (`gpu_engine.cu:150-161`). Every kernel reads `token`/`pos` **from device memory** (`kernels.cuh:47-64`), so the graph is captured once at load and never re-instantiated; the attention grid is sized statically from cache capacity and blocks past `pos` exit uniformly (`attn_split_kernel`, `kernels.cu:334-337`). Weights upload once; `wq|wk|wv` and `w1|w3` are row-concatenated at load into single GEMVs — payload *and* quant scales concatenate as plain bytes (`upload_concat`, `gpu_engine.cu:240-275`). Residuals fold into the GEMV epilogue (`accumulate` flag). Before capture, `tune_gemv()` autotunes rows-per-warp per shape (3 warm + 20 timed per R ∈ {1,2,4}; requires ≥2 % to prefer a bigger R, `gpu_engine.cu:203-212`, `kernels.cu:668-687`) and the choice is printed in `memory_summary()`.

### 8.2 The GEMV instruction budget — the directly liftable core
`gemv_kernel<Q,R>` (`kernels.cu:52-168`): one warp per R rows with R independent 128-bit `__ldg` loads in flight per lane; x staged once in shared with the **padded conflict-free layout `pidx(i) = i + (i>>5)`** (conflict-free for the 8/16/32-float lane strides the kernel creates); integer→float via the **2^23 exponent trick** (`__uint_as_float(0x4B000000|v) − bias`, no I2F); and critically the **group scale is applied exactly once per group**: the inner loop accumulates raw integer dots (`fmaf(u4_to_float(nib), xv[…], sum)`), closed by one `fmaf(sum, scale, acc[r])` (`kernels.cu:118-124,145-152`). Measured 71–97 % of card peak across f16/q8/q4, and the README gives the 1-row/warp baseline in parentheses — the recipe alone is worth 7–30 % per matrix.
**Our status (checked just now):** exponent trick — have it (`gemv_quant.cu:214,274-279,2907`); row blocking — have it (P10d.2) but **static** via `FNX_MC_R` (`gemv_quant.cu:4244-4248`), no per-shape autotune; per-group scale — **missing**: the q8 scalar path does `acc += (d * (float)bk->qs[lane]) * s_x[eidx]` (`gemv_quant.cu:112-115`), one extra multiply **per weight**. Decode dense is 19.3 ms against a ~7.4 ms floor (4.5 GB resident @ 608 GB/s [E]) — that gap is instruction-bound, so this recipe is the cheapest decode-side lever and is **orthogonal to DECISION A**: TC for the prefill chunk, instruction budget for resident-weight decode. Also liftable: the load-time autotune replacing `FNX_MC_R` (per-(rows,cols,quant) table, choices logged like the census).

### 8.3 Attention: GQA split-K with a shared K/V tile
`attn_split_kernel` (`kernels.cu:324-467`): grid = (kv_head, ctx/CH); the block copies its CH×HD K/V tile into shared memory **once** for all G query heads of the group; scoring is **one lane per timestep** from padded K rows (odd stride `KS = HD/2 + 1` makes the column walk conflict-free — **zero shuffles per step, two warp reductions per whole tile**), P·V runs with lanes over head dims, and per-block `(m,l,acc)` partials merge in `attn_combine_kernel`. Graph-safe by static grid. Measured 3.6× at ctx 2048 vs their old per-head kernel; the same table records the negative result: for G=1 (MHA) the tiled kernel is **slower**, so they gate on `G ≥ 2` (`attention_split_supported`, `kernels.cu:692-701`).
**Our status:** QSA decode groups are G=12 @ HD=256 — beyond their static-smem config (`GM*HD ≤ 1024`), but the tile itself is fine: HD≥256 → CH=32 (`attn_chunk`, `kernels.cu:322`) → ~33 KB tile + 12×256 q-floats ≈ 45 KB, inside sm_86 dynamic optin. Candidate for the **`fa2_decode` device-window path** only (the ≤2051-cell selection path has a different structure); our 308 µs/layer @ 34K window is a different shape, so this is a flagged experiment with their numbers as existence proof, not a claimed win.

### 8.4 Sampling, I/O, measurement culture
- **Argmax in-graph into `d_ints_`** (`argmax_kernel`, `kernels.cu:520-545`; host reads 4 bytes). We D2H ~993 KB of logits and host-scan them (fnx tool head phase; head=1.5 ms/token [M]). Direct fix, and a prerequisite for DECISION D — a graph whose tail is argmax leaves the host with nothing to scan per token.
- **The graph-state pattern itself** (token/pos/argmax as device ints; one graph for all positions) is the minimal working example of P10a under WDDM, shipped as a Windows release. Re-instantiation is only needed for multi-token verify windows, not T=1.
- **Per-shape bench harness**: `bench_kernels.exe` prints GB/s **and % of runtime-probed peak** per matrix (`gpu_info` computes 2×memclk×buswidth, `gpu_engine.cu:14-32`). Adding this to our fnx tools against the VRAM census turns "dense 19.3 ms ≈ 3× floor" into a per-class instruction-vs-traffic verdict before any rewrite — pure upside, our own measurement culture already demands it.
- Their docs keep the discipline we use: the README/CHANGELOG publish the optimization that made things **slower** (v0.2 split-K at short ctx) with the numbers.

### 8.5 What TinyInfer does NOT give us
No prefill/chunking/pipeline → zero lessons for G1-prefill or the 900 t/s problem; no MoE/streaming/cache → nothing for G2; fp16 KV (worse than our int8); model shape hardcoded in a 128-byte header (`docs/FORMAT.md`) vs our GGUF loading. And its "everything resident" premise is impossible for this model on this card — Strata's 4.5 GiB dense arena is exactly what TinyInfer's premise looks like when forced to fit, and even Strata still tiers the experts. Use TinyInfer for the *kernel and graph mechanics*, Strata for the *architecture at 101 GB on 8 GB*.

### 8.6 Best-of-both synthesis (update to §7)
The three engines partition the work cleanly:
- **From TinyInfer (cheap, no architecture risk):** GEMV per-group scale + padded shared-x audit (`gemv_quant.cu` q8/q5/q6 scalar + MC kernels), load-time autotune of R per shape, in-graph argmax + 4-byte readback, per-shape % -of-peak bench tool, G≥2 split-K tiled window-attention experiment. Add these as **P10a prerequisites/augments** — DECISION D's graph becomes strictly easier when the token/pos/argmax device-int pattern and single-graph-for-all-positions are already proven in our codebase by the time we wire the step graph.
- **From Strata (the actual architecture for our memory regime):** DECISIONS A–F unchanged.
- **From neither:** our G2 ranking/adaptation must beat Strata's on our own profile data — that remains the one place we are behind on *implementation*, not design. (§9 adds the third reference's concrete policy mechanisms for exactly that gap.)

## 9. llamAmpere — third reference engine: our model family, our GPU generation

A llama.cpp fork (upstream + the TurboQuant/PolarQuant KV work) tuned **only for sm_86 8–24 GB cards** [R QWEN_AMPERE.md]. Two facts make it uniquely valuable: (1) it runs **our model family** — GDN + QSA + hc=4 + MTP; their own artifacts name `mtp-Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS` [R flash-next-mtp-quants.md], a sibling of our exact GGUF recipe — and their kernels for QSA/GDN/hyper-connection/MTP target our architecture on our GPU generation; (2) it is Ampere-only, so every measured number in its docs is sm_86 hardware evidence. It is **not** a single-model handwritten engine: llama.cpp compute-graph scheduler + ggml-cuda backend, ~40 env-var-gated forks (`LLAMA_*`, fork ids `#196`, `GS9`, `R4`… in `fork (NAME)` comments) [V]. **Headline numbers are not comparable**: their 100+ t/s figures are on 3090/3090 Ti (82–84 SM, 936 GB/s, 24 GB) running models that fit resident, or 3070-preset numbers on a *different* MoE (Qwen4-35B-A3B active-3B). Our case — 101.7 GB IQ3_S on 8 GB — they do not run. Transfer value = mechanisms + format evidence. All file claims below existence-verified [V]; internals read by scout (`agent://MoeKvCode`).

### 9.1 MoE expert cache — the production-grade version of DECISION C
Their cache is the most battle-tested instance of the Strata pattern we already chose, and it adds policy machinery we do not have:
- **In-graph lookup, no host round trip per layer**: per-layer device **bank** tensors + a host-resident **slot map** (expert id → device slot); the graph does `GET_ROWS` on the slot-map tensor and the scheduler's copy *is* the upload trigger (`llama-moe-cache.h:6-9`, `docs/moe-cache.md:1-20` [V]). ONEGRAPH mode goes further: slot table lives **in a device tensor**, a worker thread plans against a pinned mirror, zero scheduler splits, zero compute-stream syncs, zero per-layer upload ops (`llama-moe-cache.cpp:2034-2060` [V]) — exactly the shape DECISION D's device-resident residency table needs.
- **Ranking**: key `il*n_expert+e`; CRF (capped recurrent counter) with **half-life 128 tokens**, ~8 recency classes `class = floor(log2(crf))`, victim = **max(age / 2^class)** scanning class heads, skipping this-token's selections and in-flight slots (`llama-moe-cache.cpp:42-245` [V]). Plus **heat persistence**: per-key use rates saved at exit / every 60 s, warm-start at boot (`llama-moe-cache-policy.h:13-17` [V]). Our G2 must match this class of policy — size parity we already have (4.6 GiB vs their 4.2; Strata 4.5 [V]).
- **Miss handling is a decision, not a stall**: *zero slots* let a miss be **CPU-computed from the host expert** instead of uploaded, ≤1 use/token; `FEWROW_CPU` CPU-computes misses routed to ≤R tokens, lowest-CRF first (`:246-256` [V]). The CPU-vs-PCIE split is chosen by an **online cost fit** (`a + c·n_cpu + d·n_pcie` vs `g0 + g·n_pcie`, minimize the max, EWMA 0.995, ≥8 samples before routing, PCIe fraction clamped [0.10, 0.60]) (`llama-moe-cache-policy.h:118-171` [V]) — directly relevant since our MoE is 88 % CPU-executed *by accident*, not by policy.
- **Uploads coalesced by address runs**: consecutive experts → one async copy of `n*expert_size`; RAM/NVMe tiers first batch-pull (`ensure_many`) then upload (`:2959-3010` [V]); a gap-bridge cost table decides when to upload unused experts in between (pageable vs pinned host rows, ~20 µs/copy call model) (`llama-moe-copy-dense.h:1-25` [V]).
- **Auto-sizing from live free VRAM, not static caps**: `reserve = 900 MiB + 256 margin + 2 KiB/ctx-cell + per-ubatch-row terms + kv_tier_extra`; `cache = min(free − reserve, host_expert_bytes + 64 MiB)`, on only if ≥256 MiB (`llama-context.cpp:2762-2918` [V]). `kvtail` **retires tail expert slots to fund KV** and `elastic KV` unmaps record groups past the live context to fund the expert cache (`llama-moe-cache.cpp:673-712`, `llama-kv-elastic.cpp:1-70` [V]) — the two budgets are one negotiation, which is exactly our AGENTS.md VRAM-loading-order item.
- **Host tiers under it**: bounded fixed-slot **RAM tier** (pools sized per expert-bytes class, one-time host-pin so misses are zero-copy DMA, cold misses read `O_DIRECT` on a reader pool — HMM-safe, no page-cache churn) (`llama-moe-ram-tier.cpp:118-168, 238-258, 1250-1345` [V]); **NVMe tier** = per-expert shadow regions filled `O_DIRECT` (4 GiB RAM default) [V]. Their note: page-locked host experts + 2 MiB huge-page arena (`LLAMA_INK_HOST_PIN`, `INK_HOST_THPOOL`) — our arena is already pinned; the THP idea maps to Windows large-pages and targets our ~60K page-faults/token problem.

### 9.2 KV / QSA memory — beyond our P9, a menu for a future phase
- **Region-aware KV** (`llama-memory.h:49-84` [V]): F16/**hi-bit sink = 128 positions + hi-bit *edge layers* (first/last N attention layers) + low-bit **sealed 128-token records** + never-sealed tail ring. Block formats: PolarQuant/TurboQuant at **2.125 / 3.125 / 4.125 / 5 / 6 bpw** (`ggml-common.h:348-436` [V]); decode reads packed K4/V4 **directly as MMA operands** (K scale folded into Q, V scale into P·V) [R KV-cache-quantization.md]. At 262K: 1446 MiB less whole-card KV for the 12 QSA layers [R kv-stream.md, 3090 Ti] — VRAM that goes straight back to the expert cache.
- **Adaptive resident-vs-streaming split**: page pool partitioned into resident pages + ring slots, adjusted from miss-ratio (>1 % + copy-engine ≥80 % busy → grow; ≤1 % + <50 % busy → shrink) with hysteresis + repartition cooldown (`llama-kv-stream-plan.cpp:62-113` [V]); a 3-stage VRAM→cutover→hybrid **pure-function controller** (`llama_kv_tier_step()`, unit-tested) with host-RAM floor vetoes, 32 MiB evacuation quanta, explicit cutover-peak accounting (`llama-kv-tier.{h,cpp}` [V]).
- **Indexer KV is a separate, independently-tiered pool** (`max(n_ctx*2, 2048)` rows, compact-vs-raw switch, own low-bit codec) — `llama-memory-hybrid-idx.{h,cpp}` [V]. Structurally the same split as our kpool/QSA staging, but tiered independently.
Our QSA KV is Q8 (544 B/row interleaved) — **4–8× their sealed-body bits**. Not a regression vs them today (we keep top-k=2048 selected cells, they keep everything at 4 bpw), but at 262K context a low-bit sealed body is the known route to give ~1.4 GiB back to the expert cache. Park as **candidate P11-KV4** — after the speed plan, with KL gates (C30/C31).

### 9.3 Speculative decoding — strongest direct transfer to our DECISION F
- **Draft-vocabulary shortlist**: an indexed-row MMVQ reads only ~65K shortlist rows of `output.weight` (their `MUL_MAT_ID`-equivalent `mul_mat_vec_q_indexed_rows`, `mmvq.cu:2916` [V]) — draft head cost **0.19 ms vs 1.1–1.5 ms** for the full head, **+8.45 % ± 0.94 % E2E** on the coding/agent corpus [R mtp-vocabulary-shortlist.md]. Shortlist = MTP-context-restricted output rows, hot-slot adaptive tail (recency, half-life ~8 requests) to 99.95 % coverage; no new tensor, reads the *same* resident head buffer. Our head is a fixed 521 MB resident `Q6_K`/`Q5_K` [V our gguf] — the draft pass can read shortlist rows from the same buffer; this is a drop-in component of F.
- **GPU verify**: argmax over verify rows **in-graph**, only token IDs cross the bus; strict sampler-chain eligibility for the fast path; `ggml_set_rows` logit bias for the shortlist restriction [R speculative.md] = our T4/D-tail work.
- **WSTABLE width-stable verify** (`wstable.cu [V]`): verify of *any* draft width 9–64 through ≤8-column slices is **bit-identical** across widths — so acceptance IDs don't wobble with width; fits our ids-parity discipline for F.
- **N-gram cache drafter +16.4 % at IQ3_S**, adaptive MTP depth controller with hysteresis, optional mode-biased acceptance (+acceptance at depth 3–5, +0.049 KL) [R speculative.md] — third independent confirmation that a cheap suffix/lookup drafter is worth building (Strata's ngram, our F).

### 9.4 sm_86 arithmetic evidence (the Ampere-specific ask)
- Their quant ladder for our family: **IQ4_XS is the fastest format on SM86 at speculative verification width**, with per-tensor upgrades for structural tensors (KV proj, ssm_out, output head, GDN alpha/beta) to Q8_K/Q6_K, 4.56 bpw total [R flash-next-mtp-quants.md]. Lesson: format choice is a *per-tensor measurement at verify width*, not a global recipe. Our GSQ-RCO IQ3_S is a different recipe — but if P200/KL experiments ever revisit it, this is the method.
- Q8-activation + weight→int8 **tensor-core** paths exist for dense and MoE at verify/prefill width (`q8tc.cu`, `q8a16moe.cu`, `mmq-q8pf.cu`, `dense-tc.cu` [V]); on Ampere IMMA `m16n8k32` = 2× FP16 MMA throughput (NVIDIA guide §1.4.1 [V our docs]; unlocked 68→~136 TOPS [E]) — independent confirmation of DECISION E (Strata MMQ), in the same int8 shape (q8_1 activations + int8 block weights).
- **HC fused to 2 kernels at 1–8 token widths** (`hc-fused.cu:1-13` [V]): pre-down_partial splits the K=5120 matmul into W_down/W_up dot products with shared `xn`, gated `up_gate` + sigmoid computed per-stream in registers, then a second kernel applies the mix + layer_norm for decode — a **whole hyper-connection round-trip in two launches** on our exact hc=4 topology (their header comment names Flash-Next). Our HC is a multi-kernel host-mixed path; ~19 ms of decode dense includes HC. This is the concrete shape for our HC-mix graph node.
- Occupancy-API-guided kernel config (cp.async pipeline depth 2/4/6 chosen at load via CUDA occupancy API, plus measured per-shape autotune tables) [R + V] — middle path between TinyInfer's load-time autotune and nothing; composes with our P10d R-choice.
- redux.async / split arrive-wait barriers / cp.async usage throughout their MoE-attention overlap (`mmvq` "attention overlap", `moe-device-dispatch`) [V] — same mechanics our MoE ring already uses.

### 9.5 Host-overhead evidence that backs G3
Their `HOSTOVL` fork measured an OpenMP region-end barrier costing **9–14 ms per call** for a "lite" graph whose only CPU work is a `GET_ROWS` of token embeddings, 13.1 ms of 16.5 ms GPU idle per draft-decode round on 24K context [R llama-host-pipe.h:1-30]. Fix: detect light subgraphs (views/copies/GET_ROWS ≤64 rows) and run them on **one thread** (`LLAMA_HOST_LITE1=1`) instead of the full 24-thread pool [V]. Our dense phase carries ~19 ms host overhead and 124 syncs/token [M]; the lesson: per-operation host threading costs wake latency that dwarfs the work — the graph (D) plus single-thread submit for glue is the fix, not more CPU threads.

### 9.6 What llamAmpere does NOT give us
Generic llama.cpp scheduler = hundreds of launches per step — their whole-graph mode (`GGML_CUDA_WHOLE_GRAPH`, `whole-graph.cu [V]`) is opt-in and less integrated than Strata's; per-node graph-builder overhead is our G1, not their solved feature. No prefill throughput anywhere near our target regime for a 101 GB model (they never run this model size on 8 GB). No GSQ-RCO quant. Their GDN/QSA/MTP kernels are ggml-shaped (generic shapes, masking, scheduler contracts) — porting costs more than writing ours against fixed geometry.

### 9.7 What the third engine changes in §7
- **DECISION C (cached set)**: §9.1 is the implementation menu — CRF-decay + class-bucket LRU, heat persistence, cost-fit CPU/PCIe split, run-coalesced uploads, profile seeding (Strata) + online adaptation (this). Our "beat Strata on our own profile data" gap now has a concrete design.
- **DECISION D (graph)**: ONEGRAPH device-slot-table pattern [V] is the reference for device-resident MoE residency under capture; `hc-fused.cu` gives the 2-kernel HC node shape.
- **DECISION F (spec decode)**: add draft-vocab shortlist over the resident head (0.19 vs 1.1–1.5 ms [R]), in-graph verify argmax, WSTABLE bit-identical-width verify, n-gram drafter (3rd corroboration).
- **DECISION E**: int8-TC dense/MoE at verify width on sm_86, independently present in a second engine — confidence up, form unchanged (q8_1-style activations both sides).
- **New candidate P11-KV4**: region-tiered low-bit QSA KV (2.125–4.125 bpw sealed records + hi-bit sink/edge) → ~1.4 GiB back to expert cache at 262K [R, their card]. Only after the speed plan; KL-gated.
- **VRAM budget**: their auto-size fit line (ctx-cells, ubatch-rows, draft-reserve terms) and elastic KV ↔ expert-cache mutual funding are the reference for our AGENTS.md load-order item; our `FNX_VRAMCENSUS` should adopt the same explicit-reserve style.

## 10. What we keep and what this report falsifies

- Keep: GGUF-driven geometry, fail-closed fallbacks, bit-exact CPU reference and gate discipline, device-KV/QSA/GDN kernels (at parity), grouped-MMA prefill MoE (near DMA floor), multi-tensor GEMV merging (correct idea at T=1, wrong engine for T>1).
- TinyInfer cross-check (this session): we already have the exponent-decode trick, row blocking, and concat-equivalent grouped GEMVs; we lack per-group scale application, R autotune, in-graph argmax, and a %-of-peak bench. Nothing TinyInfer has contradicts the §7 plan; it prices parts of P10a down.
- llamAmpere cross-check: independently present in our tree already — device-side MoE residency tables (their ONEGRAPH [V]) vs our planned device residency table; a 2-kernel hc=4 HC fusion on our exact topology (`hc-fused.cu` [V]) vs our multi-launch HC; shortlist-row head reads possible on our fixed 521 MB resident head. Nothing contradicts the §7 plan; it adds components to F (draft-vocab shortlist, GPU verify, WSTABLE) and a concrete policy menu to C.
- Falsified by this analysis: P10 §3c "bandwidth bound at 720 ms" for prefill dense (already falsified by measurement in Progress.md — repeated here so it stays dead); "our cache is bigger, so hits should be better" (5.6 % vs 40 % proves policy > size); "graph first, cache later" (the doorbell design depends on C).
- Open correctness notes for implementers: Strata's numeric contract is int8 activations end-to-end — if we adopt MMQ (E), we must port **both** sides (GPU MMQ + CPU q8_1 contract) or accept asymmetric KL; their exact-acceptance property depends on bit-identical per-token kernels, so a window graph must not introduce multi-token shortcuts that change per-token order.
