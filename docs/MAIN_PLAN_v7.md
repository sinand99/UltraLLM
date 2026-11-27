# MAIN_PLAN.md — fnx: a Qwen3.8-Flash-Next engine for OMP
# v7 FINAL · execution-ordered · gain-ranked · dependency-complete
# Supersedes plan1.md, plan2_updated.md, MAIN_PLAN v3 / v4 / v5 / v6
# 2026-11-23

GOAL
  Exceed Strata's decode and prefill on this exact machine, losslessly, and
  ship an engine OMP can drive at 262K. Every number in this document is
  tagged VERIFIED (measured here), DERIVED (from our own logs), VENDOR
  (measured on their hardware, labelled), or ESTIMATE.

READING ORDER
  §0 corrections → §3 what the machine actually does → §14 what to build
  first → §15 the phase table. Everything between is reference.

---

## 0. Corrections carried forward

This section exists so no stale number gets trusted. Each entry was a claim
made in an earlier plan and later falsified by measurement.

| # | Claim | Status | Evidence |
|---|---|---|---|
| 1 | 24.7 GB/s is this machine's expert bandwidth | **WRONG** | It is our kernel's achieved rate, not a hardware ceiling |
| 2 | CPU and GPU cannot overlap within a layer | **TOO BROAD** | CPU-computed and PCIe-streamed experts do overlap |
| 3 | `cudaHostRegister` is catastrophic here | **MIS-ATTRIBUTED** | 22:45 log: `resident=0.00 GB, fallback=33816`. Dense VRAM allocation failed *after* pinning. Sliced pinning with a reserve, ordered after dense upload, is a prerequisite |
| 4 | The whole-step graph takes dense from 27 to 8–11 ms | **WRONG** | Dense kernel is ~18 ms for 3.49 GB = 194 GB/s = 34% of peak. The graph removes only the ~8 ms of submit |
| 5 | Strata's CPU hits 94–100% of RAM, so we have 2× headroom | **WRONG FOR OUR FORMAT** | That table (`kq_cpu_bench`) is **K-quants only**. Paper Finding 7: i-quants are **arithmetic-bound at ~5 GB/s/core**. We are at 2.25 GB/s/core on AVX2 ≈ 90% of their width-normalised rate. Accumulators buy 15–25%, not 2× |
| 6 | HC Q8 is a bandwidth win | **WRONG** | Their HC: 0.67 GB, 1.0 ms bound, **4.0 ms measured**. Latency-bound. HC Q8's value is the **593 MB of VRAM it frees** |
| 7 | Prefill is transfer-bound | **WRONG** | At chunk 8192 a chunk needs 50 GB in ~12 s of compute = 4.2 GB/s against 25 available. Their Finding 11: "only about 7 GB/s of the 26 GB/s PCIe link". Prefill is **launch-bound, then compute-bound** |
| 8 | ubatch 16384 is reachable on an 8 GB card | **WRONG** | Measured on an 8151 MiB Windows AVX2 card: chunk **2048** with head-alias; every chunk above 768 without it needed 0 MiB free. Autotune the ladder, do not predict |
| 9 | Speculation depth guidance is universal | **CONFLATED** | MTP on prose wants 2–4; ngram on copy-heavy wants 24–64 |
| 10 | The QSA indexer is a 262K optimization | **WRONG** | It is a **correctness requirement**. Above 2048 + tail, dense attention is not the model. Moved ahead of prefill and the server (P6a) |
| 11 | RMS<0.05 on top-20 logprobs is a valid cross-engine correctness gate | WRONG | llama.cpp vs Strata = RMS 0.743293 / KL 0.031438 / 17/20 on the same 53-token capture — two correct implementations cannot meet 0.05. Metric is tail-dominated (73% of ours-vs-Strata RMS² sat in four p≈1e-5 tokens contributing −0.0056 to KL). Re-specify P1a on §19b metrics: top-1 + KL + greedy + teacher-forced; RMS reported, not gating.
| 12 | cudaHostRegister on heap-owned activation buffers is safe | WRONG | FNX_ACT_PINNED=1 corrupted generation from the 2nd forward_run call (greedy step 1 → garbage; tf 1/16). Cause: registered heap ranges never unregistered; Act growth reallocates+frees the old block; the heap reuses it (S_local = 3.1 MB × 36 layers/cacheless call); AlreadyRegistered was treated as success. Defaulted OFF 2026-11-26. Single-call runs were unaffected, which masked it.
| 13 | The fused HC CUDA kernel lacks a Q8_0 (kind=5) code path | **WRONG** | `launch_kind` has `case 5: gemv_q8_0_kernel`; `nat_kind_cols_ok` accepts kind 5 when `cols % QK8_0 == 0`. `native_hc_fused` is format-agnostic. The guard added on this false assumption cost **~4 ms/step** across several runs before removal |
| 14 | ggml `block_q8_0` carries a 4-byte float scale | **WRONG** | It is `uint16_t` FP16 → **34 bytes/block**, not 36. Writing 36-byte blocks misaligns every subsequent weight read → total model collapse |
| 15 | Forcing `kind=5` in the resolver is equivalent to requantizing | **WRONG** | The quantization block is gated on `kind == 1`. Forcing 5 upstream **skips quantization** and uploads raw BF16 labelled as Q8_0 → garbage |
| 16 | Chunked `cudaHostRegister` + one-copy-per-expert is safe | **WRONG (F13)** | Each registration is a separate driver memobj. A copy spanning two is rejected by compute-sanitizer even though WDDM tolerates it |
| 17 | Freeing VRAM automatically grows the MoE cache | **WRONG** | `moe_cache_build` had a hard `cap = 2200 MiB`, silently absorbing any VRAM freed elsewhere |
| 18 | A 24 ms dense step is the new normal | **WRONG** | Standing baseline is d2h ≈ 19–20 ms (plan §3a: 20.3 ms). The 24 ms runs were favorable clock states with d2h ≈ 16 ms. ±3 ms is WDDM fence-poll noise |
| 19 | Tuning the PCIe split fraction `f` shrinks MoE wall time | **NOT ESTABLISHED** | Wall is `submit` (~1.5 ms) + `wait` (~1–5 ms) bound, not split-bound. A/B showed no gain |
| 20 | Adaptive admission shrinking the cache is a leak | **WRONG** | 1029 → 1006 → 977 is evict-now correctly pruning cold experts faster than the admit threshold replaces them |
| 21 | Defeating the Windows Standby list reclaims 4–5 GB for the hot arena | **WRONG** | `ullAvailPhys` ALREADY includes Standby. It reads 2.03 GB at decode, so free+standby combined is 2.03 GB — there is no 4–5 GB to reclaim. Accounting: ~6.1 OS + 54.7 process ws + 2.03 avail ≈ 64. The arena is `VirtualAlloc` (private committed), i.e. already equivalent to llama.cpp `--load mode none`. The reserve is the ONLY lever on hot-arena size |
| 22 | The CPU can run ahead to layer N+1's routing while the GPU finishes layer N | **WRONG** | HC-attn(N+1) consumes MoE(N). Strictly autoregressive; no cross-layer run-ahead exists. The reachable overlap is dense-GEMV ∥ CPU-only work WITHIN a layer, plus the MoE spin-flag handshake |
| 23 | Q6_K dense GEMV is bandwidth-bound; R-rows can reach 400 GB/s | **WRONG** | Same 10240×2560 shape: BF16 537 GB/s vs Q6_K 332 GB/s. Q6_K reads 2.4× fewer bytes in only 1.5× less time — the 6-bit unpack on the INT pipe is the limiter. R-rows gave 7–14%, the I2F exponent trick 2–5%. Only the head (420) and two BF16 shapes clear 400 |
| 24 | The ~20 ms "d2h" is copy/staging overhead | **WRONG** | Our own `land_pin_wanted()` comment records it: pinning conserved d2h+sync to 0.01 ms. That time is **GPU kernel execution**, billed to d2h because the pageable copy blocks until the kernels finish. P4a/P4b attack it directly; it is not a P5-only item |

**Consequence of #5.** Because the i-quant CPU is arithmetic-bound it leaves
RAM bandwidth free, so DMA and CPU compute are *independent* resources. The
optimal PCIe fraction rises from 0.385 to **≈0.51** and the gain from −4.5 ms
to **−11.9 ms**. This makes the expert tier (P3) the largest single lever,
ahead of the dense kernels (P4). Strata Finding 9 confirms 0.55 for i-quants
against 0.20 for Q2_0.

**Retired targets.** 38 t/s ceiling (v1), 60–75 t/s (v2), the 2× CPU claim (v4).

---

## 1. Scope and constraints

| Item | Value |
|---|---|
| Model | Qwen3.8-Flash-Next · 125B total / ~6B active · 48 layers · 512 experts (top-10 + 1 shared) |
| Pack | GSQ-RCO IQ3_S · shard 1 54.8 GB (1223 tensors) · shard 2 Q8_0 n-gram 54.4 GB |
| CPU | Ryzen 9 5900X · 12C/24T · 2 CCDs × 6 cores × 32 MB L3 · AVX2 · no AVX-512, no VNNI · **no iGPU** |
| RAM | 64 GB DDR4 dual-channel (XMP 3600 / FCLK 1800 target — verify by probe) |
| GPU | RTX 3070 Ti 8 GB · sm_86 GA104 · **48 SMs** · GDDR6X **608 GB/s peak** · WDDM · drives the display |
| OS / toolchain | Windows · VS2026 + CUDA 13.4 · C++20 · no CMake, WSL or Docker |
| Runtime deps | CUDA runtime + Win32 only. No cuBLAS/cuDNN/ggml/TensorRT/Python (one decision point in P6e) |
| Context | 262,144 |
| Quality floor | No quality sacrifice. Q8_0 K minimum · FP32 accumulation · **exact routing** |
| Client | OMP — OpenAI Chat Completions + Anthropic Messages, SSE, tools, thinking budget |

**Out of scope.** Multi-user batching · training/LoRA · quantization tooling ·
GGUF writing · a Jinja engine · non-sm_86 targets · Linux.

**Unavailable free wins**, recorded so we do not chase them: monitor on the
motherboard output (no iGPU on the 5900X); Linux's lower per-launch driver
overhead (we pay WDDM's ~5.8 µs/call against ~2 µs).

---

## 2. Verified model facts

Source: GGUF metadata, the RCO allocation file, `fnx_meta`, and llama.cpp's
`qwen4exp.cpp` as the formula reference.

```
hidden 2560 · layers 48 · vocab 248,320 · ctx_train 262,144
pattern 12 × (3 × GDN → MoE, 1 × QSA → MoE); QSA at L3,7,…,47. L47 is QSA and last.

GDN   16 QK heads × 128 · 48 V heads × 128 · conv k=4 · state 128×128 F32
      qkv 10240 (2048 q + 2048 k + 6144 v) · inner 6144 · dt_rank 48
QSA   24 Q / 2 KV heads × 256 dim  ⇒ GQA group 12
      partial RoPE 64 (θ=1e7) · per-head Q/K RMSNorm · sigmoid output gate
      indexer 4 Q heads × 128, 1 shared K head, top_k 2048
MoE   512 experts · top-10 softmax + renormalize · SwiGLU FE=640 · shared 640
HC    4 streams (W=10240) · low-rank 320
PLE   layer 1 only · ngram 3 · 16 heads × 160 = 2560 · conv k=4 dilation 3
```

**Format census (13 types).** F32×292 · F16×1 · BF16×484 · Q8_0×1 · Q4_K×47 ·
Q5_K×35 · Q6_K×129 · IQ3_XXS×34 · IQ4_NL×86 · IQ3_S×20 · IQ2_S×40 · IQ4_XS×45 ·
Q2_0×9.

Routed gate/up: IQ2_S ×20 layers, IQ3_XXS ×17, IQ3_S ×10, IQ4_XS ×1.
Routed down: IQ4_NL ×39, Q2_0 ×9.

### 2a. Expert size classes — DERIVED, cross-checked against Strata

| gate/up | down | g+u bytes | down bytes | total |
|---|---|---|---|---|
| IQ2_S | Q2_0 | 1,049,600 | 460,800 | **1,510,400** |
| IQ3_XXS | Q2_0 | 1,254,400 | 460,800 | 1,715,200 |
| IQ3_S | Q2_0 | 1,408,000 | 460,800 | 1,868,800 |
| IQ2_S | IQ4_NL | 1,049,600 | 921,600 | 1,971,200 |
| IQ3_XXS | IQ4_NL | 1,254,400 | 921,600 | 2,176,000 |
| IQ3_S | IQ4_NL | 1,408,000 | 921,600 | 2,329,600 |
| IQ4_XS | IQ4_NL | 1,740,800 | 921,600 | **2,662,400** |

**Seven distinct sizes, 1,510,400 → 2,662,400 B** — exactly matches
`EXCHANGE_ROTATION.md`'s "Swift 1.5 IQ3_S has seven sizes (1,510,400 to
2,662,400 bytes)". Sum of distinct sizes **14.24 MB**; used to budget
exchange-rotation spares (§7e.3). Average expert **2.0465 MB — VERIFIED**
(982.3 MB / 480 slots).

### 2b. Per-token dense VRAM traffic — DERIVED from tensor shapes

| Block | MB/token | share | bound class |
|---|---|---|---|
| output.weight Q6_K | 521 | 13% | bandwidth (83% in Strata) |
| 36 GDN (qkv + gate + ssm_out + alpha/beta) | 1573 | 39% | bandwidth |
| 12 QSA (q + k + v + output) | 332 | 8% | bandwidth |
| **HC: 96 × (down 6.55 + up 6.55 + inject 0.08) BF16** | **1265** | **31%** | **LATENCY** |
| 48 routers BF16 | 126 | 3% | **LATENCY** |
| 48 shared experts | 130 | 3% | **LATENCY** |
| PLE key/value | 65 | 2% | latency |
| **total** | **~4012** | | matches 4.11 GB resident |

Dense rows/token ≈ 2,356,608 (head 248,320). D2H ≈ 9.4 MB/token.
**~480 small launches/token** (288 HC + 48 router + 144 shexp) at ~5.8 µs
fixed cost = 2.8 ms of pure submit overhead before any kernel latency.

---

## 3. Measured and derived machine facts

### 3a. Ours — VERIFIED unless marked

| Quantity | Value | Source |
|---|---|---|
| Expert bytes per routed slot | 2.0465 MB | 982.3 MB / 480 |
| CPU expert bandwidth | **24.7 GB/s = 2.25 GB/s/core** | 982.3 MB / 39.7 ms, 11 threads |
| Dense GEMV bandwidth | **184–205 GB/s = ~34% of peak** | DERIVED §3d |
| Output head bandwidth | ~326 GB/s = 54% of peak | 521 MB / 1.6 ms |
| Dense resident | 4.11 GB, 641 tensors | measured |
| Dense stages | h2d 3.7 · launch 4.1 · d2h 20.3 · sync 0.2 ms | measured |
| Dense fixed per-call overhead | ~5.8 µs | isolated by coalescing D2H |
| MoE GPU submit+finish | ~1.9 ms/token (48 × 40 µs) | rest 2.11 ON vs 0.2 OFF |
| GDN recurrence | 4.7–4.9 ms/token | CPU-clock tell |
| Expert cache | 1062 / 2.15 GB / **43% slot hit** | measured |
| Arena load | 3.3–3.6 GB/s, 4 readers, 14–15 s | measured |
| Arena pinning cost | **~116 s for 50 GB** | 22:45 log |
| Large pages | REFUSED (err 1450) | both engines, this box |
| **Decode wall (8-step mean, 22:30)** | **69.6 ms = 14.4 t/s** | dense 26.9 · moe 26.2 · gdn 4.8 · head 1.6 · gap ~10 |
| Prefill, 53 tokens | 4471 ms = **11.9 t/s** | decode path, T=53 inner loops |
| Forward parity | top-1 MATCH · top-20 **17/20** · RMS **0.845685** | **GATE NOT MET** |

### 3b. The unattributed gap — DERIVED, and it picks the first work

Sub-timers account for 60.5 ms of a 69.6 ms token. The remaining ~9.5 ms is
three loops we never instrumented:

```
GDN conv, 36 layers, SINGLE-THREADED
  for c in 0..10240: for t: for k in 0..4
    reads qkv[src][c]; stride between taps = 10240*4 = 40,960 B
  40,960 cache lines/layer × 36 = 1.47M lines/token
  working set 4 × 40 KB = 160 KB/layer → L2 hits ~12 cycles
  1.47M × 12 / 4.5e9                                    = 3.9 ms

silu inside that loop: 10240 scalar expf × 36 = 369K
  ~25 cycles each = 9.2M cycles                         = 2.0 ms

Act allocations: v.assign(n, 0.0f) per layer for every buffer
  GDN 131 KB × 36 + QSA 129 KB × 12 + MoE part/hb 128 KB × 48
  ~12 MB malloc+memset/token, ~2000 allocations          = 1.6 ms

PLE conv (L1, dil 3, hist 9)                            = 0.5 ms
misc (embed dequant, logits assign, logging)            = 1.5 ms
                                                  total ≈ 9.5 ms  ✓
```

Transposing `ssm_conv1d` / `ple_conv1d` to `[k][c]` **once at load** turns the
inner loop into 4 contiguous 8-wide mul+add per channel block:
**184K ops/token ≈ 0.04 ms instead of 3.9 ms.** Same k-ascending order,
mul+add not FMA ⇒ **bit-exact**. This is the cheapest large win on the board
and needs no benchmark to justify. → **P2a**.

### 3c. Strata on THIS box — VENDOR, `strata_log.txt`

496 native projections 2656.38 MiB · HC Q8_0 0.62 GiB · head Q5_K 521,472,000 B ·
expert cache **911 slots / 1.76 GiB / 39.9% hit** · PCIe 698 of 3840 = 18.2% ·
CPU-computed 236 slots/token = 483 MB · 742 MiB free loaded, **610 at request
start** · 11 workers on logical 2..22, host on 0 · 36 tasks/phase · 46 slices
pinned (44 GiB), whole-arena register FAILED · verify widths 1,2,3,4,5,6,12 =
109.5 MiB, capture 9.4–18.1 ms · warm-up 1:32 2:35 3:35 4:35 5:37 6:41 12:86 ms ·
prefill 53 tok 933 ms = 56.8 t/s · decode 8 tok 213 ms = **37.6 t/s** ·
**`conversation cache off: not enough free RAM to park conversations`**.

That last line is the product opening: their installed configuration on this
machine has no prefix cache. Ours will (§10).

### 3d. Derivation — dense GEMV bandwidth

```
22:30 step 0: dense phase 26.9 ms
gemv stages: h2d 3.68 launch 4.08 d2h 20.28 sync 0.21  (sum 28.25)
gemv stages include the head; the dense phase does not. Head ≈ 1.6 ms.
⇒ dense-only stages ≈ 26.65, matches dense phase 26.9   [consistency check]
dense d2h ≈ 20.28 − 1.58 = 18.70 ms
D2H payload (2,356,608 − 248,320) rows × 4 B = 8.43 MB, pageable
⇒ dense KERNEL time ≈ 17–19 ms for 3.49 GB ⇒ 194 GB/s (184–205)
peak 608 ⇒ 32–34%
```

Reference points: TinyInfer **77%** of 168 GB/s; Strata's big Q8_0 projections
394 GB/s = **61%** of 644; their HC 168 GB/s = 26%; their router+shared
135 GB/s = 21%; their head **83%**. Target **400 GB/s (66%) on the big
matrices**; the small ones stay latency-bound until the graph.

### 3e. Strata-Paper Table 5 — the calibration table

RTX 5070 12 GB · Ryzen 5 7600 (6C, AVX-512) · 64 GB DDR5-5200 (EXPO off) ·
4K context · one verify window.

| Model | round ms | GPU | CPU experts | draft | other | tok/round | hit | **CPU GB/s** |
|---|---|---|---|---|---|---|---|---|
| Q2_0 | 34.3 | 14.6 | 13.4 | 2.0 | 4.3 | 3.23 | 0.72 | **41** |
| IQ2_XS | 42.0 | 14.7 | 21.1 | 2.2 | 4.0 | 3.28 | 0.78 | **20** |
| IQ3_XXS | 49.4 | 15.3 | 27.1 | 2.1 | 4.9 | 3.24 | 0.71 | **24** |

Their measured bandwidths: VRAM 672 GB/s · PCIe 4.0 x16 ~26 GB/s · RAM
41–52 GB/s concurrent (52 alone).

**Per-core normalisation — the key comparison.** Theirs 5 GB/s/core at
512-bit; ours 2.25 GB/s/core at 256-bit ⇒ 2.5 vs 2.25 width-normalised ⇒
**we are at ~90% of their per-core efficiency already.**

Q2_0 byte census (their Table 1): experts 34.0 GB stored / **0.66 GB read per
token**; mixers+routers+shared 1.8 GB; **HC 1.3 GB**; head 0.44 GB;
GPU-resident ≈ 3.5 GB.

### 3f. Other vendor facts worth carrying

| Finding | Fact |
|---|---|
| Paper F7 | i-quants ~5 GB/s/core, 23–26 GB/s on six cores. Multi-token decode helps 2.0–2.4× at three tokens, but most experts serve one token. ggml has **no SIMD Q2_0 kernel on x86 at all** |
| Paper F9 | i-quants take **55%** of misses over PCIe (IQ2_XS 70→78, IQ3_XXS 56→65 t/s); Q2_0 keeps **20%**. Issued as DMA from the CPU thread the moment it plans the layer, **not** as a copy kernel — a copy kernel sat on the GPU critical path and >20% of misses made decoding slower |
| Paper F10 | Evict at once, admit only when the copy lands: Q2_0 4K **91.7 → 94.4 t/s** |
| Paper Fig 3 | Profile-filled cache 0.50 hit → **0.72** with adaptive swapping (**+22 pp**) |
| Paper F5 | Splitting a window into two token groups to overlap CPU/GPU is exact but **7% slower** (85.8 vs 91.8 t/s) |
| Paper F8 | Byte-sized slots fit 3,556 experts vs 2,673 slot-sized, **+13% decode**. We already do byte sizing |
| Paper F11 | Prompt speed flat with context; bound by per-expert launches + FP16 dequant; **~7 GB/s of the 26 GB/s link used** |
| Paper F13 | Page-locking 34–43 GB as one range fails on Windows; per-layer ranges + working-set lock work, and **a PCIe read of a missed expert must never span two ranges** |
| `FS_SLOTS` | Foresight swap slots — "the smaller cache cost more than the slots returned in every box measured" |
| QUANTS breakdown | dense Q8_0 2.84 GB: 4.4 bound / 7.2 measured · **HC 0.67 GB: 1.0 bound / 4.0 measured** · **router+shared 0.5 GB: 0.8 bound / 3.7 measured** · head 1.05 / 1.26 · VRAM experts ~70% · CPU pool 84–97% of RAM (K-quants) |
| HEAD_ALIAS | 8151 MiB Windows AVX2 card, 29,854-token prompt: chunk 256→185.5, 512→292.5, 1024→442.9, 1792→631.4, **2048→667.1 t/s with head-alias**. Port check: cold 29,842 tokens **276.5 → 643.1 t/s (2.33×)**. Head reload median **255 ms** (pageable), relayout 20 ms. Costs 0.6–0.75 s on reads ≤512 fresh tokens; **614 of 2,717 agent requests read ≤64** |
| MMVQ_IL | rows/warp ∈ {0,1,2,4}, table `[type][tokens][row-class]`, classes `<2048 / 4096 / 8192 / 12288 / >12288`. sm_86 uses `kIlRowsShared`, non-zero only if the **worse** of a 3060 and a 5070 gains **3%**. Hoisted-load exact-integer variants: **Q6_K only**. Q5_K head at 5 tokens **899 → 491 µs**. Ada's table flipped **10–14 of 20 entries between runs of the same card** |
| BATCHED_DMA | 16 × 2 MiB: host submission 0.0936 → 0.0162 ms (**−83%**), total transfer 2.5589 → 2.5248 (**−1.3%**). Full-model screen **30.3 vs 30.0 t/s — no gain established** |
| DISJOINT | Two-GPU only; ~1,900–2,000 duplicate slots observed between helper and primary caches |
| EXCHANGE_ROTATE | RTX 5090 + 13700K, Swift IQ3_S 128K, 31.4 GiB pinned (44% of experts in VRAM): 163.4 → 187.4 t/s forced; 23 agent turns faster on **23/23**. ~30 swaps/window moved ~50 MiB RAM/window on the decode thread; rotated the tier's part is **0.06 ms**. Second box: 104.90 → 113.44 (+8.1%), 3,802 exchanges, 5.26 GB avoided, **1,024 identical output IDs**. Spares: 7 sizes × 80 swaps = **1.06 GiB** page-locked |
| VRAM_ELASTIC | RTX 5070 Q2_0 decode 44 → 33 t/s with 4.3 GiB given back; call took 78 ms. Elastic *encoder*: 99.7–102.9 vs 96.8–99.8 t/s, **median ratio 0.978, slower in 4 of 5 pairs** — not the default |
| QSA_ROWS | 131K, 2080 Ti multi 47.2/56.9/78.2/101.2 µs (T=1..4, **+18.0/row**) → rows 36.2/38.0/49.2/54.6 (**+6.1/row**). 3060: 73.4/109.4/151.9/193.5 (+40/row) → 63.3/75.5/98.0/130.2 (+22.3/row). Registers 44/63/78/94, no stack. **Bit-exact** |
| KVA | split 24: agents **0/10**, extraction 556 vs 585 facts, dropped records, invented row. split 36: agents 6/10 (exact 4 and 7), extraction 585/606, prompt +11% @14K / +18% @30K. First-token KL **0.018 @5.6K / 0.020 @30K** vs a 0.0013–0.0032 control floor. Residual error 0.357–0.451. **QSA-only 0.153 error at 1.08×; GDN-only 0.339 at 1.18×** |
| TinyInfer | 77% of 168 GB/s. R autotune picked R=2 down, R=1 most. GQA tiled **3.6× @2048** but **worse at 128 ctx** (8.0→12.6 µs) and for group=1 (219→269) |
| llamAmpere | streamed KV F16 fallback **8.7× slower at 39K**, O(n^1.7) · draft compute **0.8 MiB/row** on Flash-Next (1,672 MiB at 2048) · SJ-KVaRN 4/4 pinned body 1,617 MiB @262K, **+626 MiB to the expert allocator** · stack-limit 0 saves **112 MiB on 84 SMs** |

---

## 4. Memory map — 262K preset

### VRAM (8 GB, ~7.4 usable after WDDM/desktop)

| Component | GB | Status |
|---|---|---|
| Dense weights, native format | 4.11 → **3.52** after HC Q8 | done / P3e |
| GDN F32 states + conv + PLE history | 0.118 | host today → VRAM in P10a |
| Indexer pools FP16, full 262K | 0.201 | **not built** (P6a) |
| KV resident tail (4096 × 12 × 1088 B) | 0.054 | not built (P9) |
| Workspace + graphs + DMA ring | 0.40 | partial |
| **Expert cache (segmented, remainder, reserve ≥ 1024 MiB)** | **2.15 → ~2.66** | 1062 → ~1300 |

Free VRAM to reclaim: `cudaDeviceSetLimit(cudaLimitStackSize, 0)` at init
(1024 B × 1536 threads × 48 SM = 75.5 MB reserved, regrows to actual) ⇒
**+67 MB**; shared scratch pool between trunk and draft; in-place output
transform where there is no split-K.

**Reserve 1024 MiB, not their 768.** Their log hit 610 MiB free at request
start on this box, and the driver pages below that. NVIDIA panel:
`CUDA – Sysmem Fallback Policy = Prefer No Sysmem Fallback`.

**Prefill loan (P6b/P6c).** Overlay prompt scratch into the head's 497 MiB
allocation, shrink the cache to ~0.3 GB, add group scratch ⇒ ring ~2.9 GB ⇒
chunk **2048 baseline, 4096 stretch**. Restore the full cache before decode.
Their ladder rule: pick the largest of 2048/1536/1024/512 whose buffers fit
in the borrowed slots plus free VRAM **with 512 MiB to spare**.

### RAM (64 GB)

| Component | GB |
|---|---|
| Routed experts, 4 KB pages, working-set raised | 50.3 |
| — of which **sliced-pinned by need** | **~6** |
| **Pinned head host source (P6b)** | **0.52** |
| Full Q8_0 KV + Hadamard, 262K | 3.42 |
| PLE row cache (raw 170 B Q8 blocks) | 1.5 |
| Session checkpoints | 0.3 |
| Prefill staging ring (pinned, borrowed) | 1.6 |
| Vision Q8 weights (optional, P11a) | 0.6 |
| Engine + IO + HTTP | 0.5 |
| Windows minimal | ~4 |
| **Total** | **~62.2** |

Tight. If the probe shows pressure, drop the PLE cache to 1.0 GB.
**Windows commit:** every WDDM `cudaMalloc` and every pinned byte is charged
against RAM + pagefile. Fixed pagefile ≥ 16 GB. Check commit *before* pinning.

**Disk.** shard 1 (54.8) + shard 2 (54.4) + mmproj (0.59) + repacked arena
(~50) ≈ 165 GB. Keep ≥ 200 GB free.

---

## 5. Architecture

```
                    ┌──────────────── RTX 3070 Ti (sm_86) ─────────────────┐
 token → embed →    │ HC mix → GDN/QSA → HC combine → HC mix → router      │
   ×48 layers       │            ↓                                         │
                    │   resident expert batch (fused gate+up+SwiGLU+down)  │
   CPU pool (11) ←──┼── spin-flag handshake ──→        ↑                   │
   AVX2 fused rows  │                                  │                   │
   task-granular    └── PCIe miss stream (f≈0.51) ─────┘                   │
                        pinned-by-need ring, 3 copies/expert              │
                                                                          │
 Expert cache: SEGMENTED (cudaMalloc × N) + per-expert pointer table       │
 PLE:  IOCP direct-IO row cache ←── NVMe Q8 shard 2                        │
 State: KV + pools + GDN + conv + PLE + token window, async checkpoints    │
 Spec:  ngram (24–64) on copy-heavy · MTP/DFlash (2–4) on prose  [optional]│
```

**Core decisions.**

1. **Three tiers.** VRAM = dense + hot-expert cache. RAM = all 24,576 experts.
   NVMe = the n-gram table. Nothing else streams.
2. **Task-granular CPU parallelism** (3 tasks/thread) inside row-granular
   phases A/B. Expert-granular caps a layer at 10 experts against 11 threads.
3. **Weights stay in on-disk quant format in VRAM**; dequant fused into GEMV.
   No FP32 dense upload path (measured +2.5 GB VRAM, RMS 2.527).
4. **FP64 accumulation in CPU `dot()`**, FP32 on GPU. `float × float` is exact
   in double, so products are bit-identical to the scalar reference; only
   summation order differs (~1e-14 relative).
5. **Deterministic reduction** over router slots, in router order.
   **Deterministic kernel-variant selection**: measure once at load, persist
   the table. Their span tuner picks by wall-clock trial and changes results
   run-to-run; ours must not.
6. **EXACT routing, always.** No tail skip, no route prior, no mb-MTP, no KVA.
7. **Streamed attention reads quantized KV directly.** Never F16-expand
   (8.7× penalty at 39K).
8. **One expert tensor = one pinned range.** A DMA never spans two ranges;
   an expert is three copies.
9. **Fail-closed on every resize and every missing device copy.** Their two
   unrepaired elastic failure paths are the model for what not to do.
10. **One graph per verify width**, not per n_kv. Device-side `pos` / `n_kv`.

---

## 6. Kernel inventory

### Built and validated

`gemv_quant` Q6_K / BF16 / Q4_K / IQ4_XS / Q5_K / Q8_0 / IQ4_NL ·
`native_gemv_group` · `moe_gu_swiglu_kernel` (IQ3_XXS / IQ2_S / IQ3_S) ·
`moe_down_kernel` (IQ4_NL / Q2_0) · `moe_gu_batch_submit/finish` (async,
pinned) · CPU `vec_dot_fused` ×7 · GDN recurrence + conv · QSA dense
attention · HC mix/combine · PLE hash/gather/conv · GPU output head.

### Not built

| Kernel | Phase | Why |
|---|---|---|
| Transposed + vectorized GDN/PLE conv | **P2a** | −4 ms, bit-exact |
| Vectorized silu/sigmoid on all hot loops | **P2b** | −2 ms |
| Grow-only scratch arenas | **P2b** | −1.4 ms |
| Vectorized GDN inner loop (4 fp64 acc) | P2c | −2.8 ms |
| Sliced pin-by-need ranker | **P3a** | prerequisite for the ring |
| Segmented cache + per-expert pointer table | **P3b** | enables rotation + prefill loan |
| PCIe miss ring (f≈0.51, 3 copies/expert) | **P3c** | **−12 ms, largest single lever** |
| Adaptive admission (evict-now / admit-landed) | **P3d** | +22 pp hit ⇒ −3.4 ms |
| HC Q8_0 requant + GEMV | P3e | +593 MB VRAM |
| R-rows GEMV + autotune table | **P4a** | 34% → 66% of peak |
| Hoisted 16 B loads + I2F exponent trick | P4b | dense arithmetic |
| Merged group kernel (`blockIdx.y`) | P4c | ~641 launches → ~193 |
| Device HC/GDN/router/sampler arithmetic | P5a | fixes latency-bound small kernels |
| Section graph capture | P5b | −5 ms |
| **QSA indexer + exact top-2048** | **P6a** | **correctness above 2 K** |
| Head alias (overlay + pinned source) | **P6b** | **2.33× prefill, VENDOR** |
| Chunk ladder + elastic prefill lending | P6c | bigger chunk |
| Multi-column dense GEMV over a chunk | P6d | prefill dense 53× → ~1× |
| Grouped expert GEMM (int8 MMA or cuBLASLt) | **P6e** | **11.9 → 400–600 t/s** |
| FA2 prefill (dense causal ≤32K) + liveness | P6f | prefill attention |
| PLE IOCP direct-IO + row LRU | P7a | unblocks 262K |
| Checkpoint format + async/gathered copies | P7b | TTFT |
| Prefix-cache policies (root/tail/spread/rewind) | **P7c** | **minutes → seconds** |
| Server: OpenAI + Anthropic + SSE + tools | P8 | OMP deliverable |
| Q8_0 KV + Hadamard WHT256 | P9a | FP32 KV is 12.9 GB @262K |
| `flash_decode` (group-12 tile, Q8 direct) | P9b | 3.6× attention |
| KV streaming arena + strip staging | P9c | 262K VRAM |
| Block-major sparse FA + two-pass top-k | P9d | 262K prefill |
| Whole-step graph + spin-flag handshake | P10a | −8 ms, optional |
| Synthetic-acceptance harness | P10b | gates all speculation |
| ngram drafter | P10c | 2.5–3.5× on copy-heavy |
| Multi-column q8_1 verify GEMV | P10d | **prerequisite for neural drafting** |
| MTP / DFlash2 drafter | P10e | needs pack details |
| CPU vision Q8 + mrope | P11a | feature |
| Gated requant / K8V4 / SJ-KVaRN | P11b | quality-gated |
| Exchange rotation / batched DMA | P11d | only if measured need |

---

## 7. Derived optimizations

### 7a. Strata-derived

**7a.1 — PCIe miss-streaming at f ≈ 0.51.** P3c. −11.9 ms. EXACT.
Because the i-quant CPU is arithmetic-bound it leaves RAM bandwidth free, so
DMA and CPU compute are independent:

```
274 misses/token × 2.0465 MB   (1062 cache, 43% hit)
CPU   274(1−f) × 2.0465 / 24 GB/s     (arithmetic-bound)
PCIe  274f     × 2.0465 / 25 GB/s     (independent resource)
equal at f = 25/49 = 0.51  →  both 11.5 ms   (CPU-only: 23.4 ms)
```

Strata measured **0.55 for i-quants**, 0.20 for Q2_0. Autotune from measured
rates; their rule `L/(L+kR)` with k = 1.85 at 30 GB/s falling to 0.8 at
12 GB/s. **Issue as DMA copies from the CPU thread the moment it plans the
layer, not as a copy kernel.** GPU computes cached experts first, streamed
ones when they land. **Three copies per expert** (gate/up/down), never one
spanning ranges.

**7a.2 — Adaptive admission.** P3d. +22 pp hit. EXACT.
Their Figure 3: profile-filled 0.50 → **0.72** with adaptive swapping. Our
43% at 1062 slots matches their curve; adaptive should reach ~58–60%.
Misses 274 → ~200 ⇒ split time 11.5 → 8.5 ms.
`ADAPT_FETCH=2` policy: admit a streamed miss routed ≥ 1.00 times and 0.50
more than the least-routed resident expert the window did not route. Start
every 4 windows / 64 swaps / decay 0.97; their config is every window / 160.
Apply two windows late (`ADAPT_LAG=2`, sm_86 default).

**7a.3 — Evict immediately, admit only when the copy lands.** P3d. +3%. EXACT.
Their F10: the cache used to copy up to 96 experts (130–200 MB) between
rounds and the next round waited. Q2_0 4K **91.7 → 94.4 t/s**.

**7a.4 — HC BF16 → Q8_0.** P3e. **+593 MB VRAM**, not a bandwidth win.
HC is 1265 MB/token but latency-bound (§0.6). Halving bytes saves ~0.3 ms.
The real value: 593 MB freed ⇒ ~290 more experts ⇒ +7 pp hit ⇒ ~35 fewer CPU
slots ⇒ **−3 ms**. Rounding change; gate with the KL yardstick (§19b).

**7a.5 — Whole-step graph, device counters.** P10a. EXACT.
Per-width graphs (theirs: 1,2,3,4,5,6,12; 109.5 MiB; 9–18 ms capture), not
per-n_kv. `pos`/`n_kv` in device memory. This is the fix for the ~480 small
launches/token. Our edge: everything inside **one** graph per width with a
spin-flag handshake; 4 bytes back per token.

**7a.6 — Vectorize the GDN inner loop.** P2c. −2.8 ms.
`for i in 0..128: nv = dec*r[i] + k[i]*dj; r[i]=nv; acc += nv*q[i];`
Scalar, serial fp64 accumulator 128 deep ⇒ 512 cycles per (j,h,t).
Four fp64 accumulators + one hsum. Order change → re-baseline.

**7a.7 — Transpose the GDN/PLE conv.** P2a. −4 ms. **BIT-EXACT.**
`for c: for t: for k:` ⇒ 4 loads/channel with 40 KB stride between taps.
Transpose the weight to `[k][c]` at load; t outer, c inner, 8-wide over c,
taps in registers. mul+add in k-ascending order preserves the scalar
rounding exactly.

**7a.8 — Sliced pinning by need.** P3a. EXACT. See §7b.1.

**7a.9 — Two-pass exact top-k.** P9d. EXACT SELECTION.
Single-pass TF32 with a per-block error bound; re-score in 3xTF32 only where
the bound reaches the query's cut-off. +5.2% @256K on a 3090. Copy their
`SELECT_TWO_PASS_CHECK=1` diagnostic (assert zero differing ids).

**7a.10 — Async checkpoint / park.** P7b. EXACT.
Card-to-card into a VRAM stage, host copy on a background thread; gather the
37 small D2H into one. Their figures: checkpoint 104→34 ms, restore 114→28,
park 212→64.

**7a.11 — Prefill VRAM borrowing.** P6c. EXACT.
`PF_GROUP_SCRATCH` (one expert group's rows), `PF_HC_REGION` (HC scratch
shares the attention/MoE region), `--prefill-head-alias`. Freed 0.3–0.5 GiB
for them. Combined with segmented-cache lending ⇒ chunk 2048–4096.

**7a.12 — sm_86 defaults worth copying.**
`SIDE_MIXER=2` · `ATTN_DAILY=1` · `QSA_ROWS=1` (§7f) · `GR_UP75` / `HC_UPMIX`
(fuse up-GEMV + sigmoid gate + stream mean) · `GU_SWIGLU` (done) ·
`B6_MMVQ_ROWS` (activation-fragment reuse across rows) · `PROMPT_ATTN_IMMA`
(int8-KV prompt attention, rounding level) · `PLE_COMPACT` + `PLE_COPY_STREAM`
+ `EMBED_VRAM` + `DEQUANT_SIDE` (all bitwise, +2.2–2.6% prompt for the four).

**7a.13 — Not applicable.** AVX-512/VNNI (Zen3 has neither) · `PF_FUSED`
defaults only on sm_120 with ≥80 SMs (we have 48 on sm_86) · `GDN_CHUNKED` /
`GDN_TC` need 122 KB smem and 128+ SMs · Intel/AMD/Metal paths · monitor on
motherboard (no iGPU) · Linux launch overhead.

### 7b. TinyInfer-derived

**7b.1 — Pin by need, not pin everything.** P3a. EXACT.
Their 44 GiB pin works on this box, but our log shows **116 s for 50 GB**.
The PCIe tier only streams the hot miss set: with ~1300 resident and
profile-ranked, the next ~2900 cover ~99% of streamed misses.

```
pin ~6 GB (~2900 profile-ranked non-resident experts) → +15 s startup
misses outside the pinned set → CPU (no DMA attempt)
```

Mandatory order:
1. Upload dense weights, **verify `resident > 0`**.
2. Size the segmented cache with ≥ 1024 MiB reserve.
3. Check Windows commit (fixed pagefile ≥ 16 GB).
4. Pin slices ranked by profile, holding 640 MiB then 160 MiB back.
5. On slice failure: stop pinning, report, continue smaller — never continue
   with a failed dense path.

**Each expert tensor is its own range; an expert is three ranges, so three
DMA copies. Never one copy spanning ranges** (Paper F13).

**7b.2 — R rows per warp, autotuned.** P4a. EXACT per row.
Our GEMV is at 34% of peak. Their fix: down 54→79%, Llama-2-7B down 45→81%,
Q 63→82%. A lane issues R independent loads per step; staged x shared across
8×R rows. **Autotune R ∈ {1,2,4} per shape at load.** Their choices were
counter-intuitive (R=2 down, R=1 most). Per-row accumulation order unchanged.
Also unroll the `b` loop by 2–4. **Applies to the big matrices**; the small
ones are latency-bound and need the graph.

**Autotune discipline, copied verbatim from `MMVQ_IL_TABLE.md`:**
table indexed by `[type][row-class]`, classes `<2048 / 4096 / 8192 / 12288 /
>12288`. Interleaved rounds, medians, **≥3% to switch, disagreeing shapes → 0,
an unmeasured class copies its neighbour below.** Their Ada table flipped
10–14 of 20 entries between runs of the same card — the noise is real.
~20 distinct shapes × 3 R × 2 variants × 100 calls ≈ 0.3 s at load. Persist
the table; deterministic across runs.

**7b.3 — 16-byte loads, the bit-exact route.** P4b.
(a) NOT exact: `uchar4` at `lane*4` permutes the shuffle-reduction tree.
(b) **EXACT (do this):** stage the block header into shared with `uint4`
    (128 B of ql = 8 lanes × 16 B), then read from shared with the existing
    per-lane byte pattern. Global loads become 16 B/lane; the reduction order
    is untouched.

Their `MMVQ_IL_PF` hoisted-load variants issue every weight load of a group
before its dots and form **exact-integer** dots. **Only Q6_K has cells** —
which is 1.75 GiB of our pack including the 521 MB head. Concentrate there.

**7b.4 — Exponent-trick int→float.** P4b. EXACT.
I2F is quarter-rate on Ampere. For q6 ∈ [0,63] wanting q6−32:
`f = bitcast(0x4B000000u | q6) − 8388640.0f` (LOP3+FADD), then
`w = dsc*f − dsc32` (one FMA). Two ops replace I2F+SUB+MUL+MUL.
Applies to Q4_K / Q5_K / Q6_K. **Not** to IQ4_NL / IQ4_XS (non-uniform grid).

**7b.5 — Merge grouped tensors into one kernel.** P4c. EXACT.
`blockIdx.y` selects the tensor; format uniform per block ⇒ no divergence.
Merges GDN qkv+gate (same format), QSA k+v, HC down+inject (320+4 — the 4-row
inject wastes half a block and a whole launch), router+shexp, PLE key+value.
~641 launches → ~193.

**7b.6 — GQA tiled attention.** P9b. 3.6× theirs. Order change.
Our group is **12**. Block copies a K/V tile into shared once; each warp one
query head; each lane scores one timestep; two warp reductions per tile
instead of twelve. **Worse at 128 ctx (8.0→12.6 µs) and for group=1
(219→269)** — keep the simple path for short context, guard on group > 1.
See §7d for the bank-conflict trap and Q8 tile sizing.

**7b.7 — Correctness harness additions.**
Non-multiple-of-8 row counts (the 333×11008 class), GQA groups 1/2/3/12,
contexts crossing tile boundaries, every autotuned R value.

### 7c. llamAmpere-derived

**7c.1 — Synthetic acceptance benchmarking.** P10b. Do this first. ~50 lines.
`--spec-synth-rates P0,P1,…` / `--spec-synth-len L` replace verification with
synthetic decisions. Output is not valid model output — it is a cost
measurement. Ours: `fnx_infer --synth-width k --synth-accept L`. Sweep
k = 1..12, L = 1..k+1. Also support a constant conditional p from a target
mean length (solve `p + p² + … + p^k = L−1`). **Gates all of P10c–P10e.**

**7c.2 — Draft microbatch cap.** P10e. **MANDATORY.**
"The draft's compute buffer grows with its microbatch (on Flash-Next about
**0.8 MiB per row**: 1,672 MiB at 2,048, 6,634 MiB at 8,192)." Their default
caps at 2048 ⇒ 1.67 GB, our entire expert cache. **Hard cap 64 rows ⇒ ~51 MB.**

**7c.3 — Draft vocabulary shortlist.** P10e. −160 MB.
`auto:24576 + hot 2048` for the Qwen3.8 tokenizer / qwen35 arch
(`atxr_24576_h2048.txt`, SHA-256 `effc628f…`). Our MTP head 178 MB → 17.6 MB.
Needs a d2t map. Every draft token is still verified against the **full**
vocabulary. **Do not apply `logit_bias` inside a shortlist draft graph** —
the columns are shortlist positions, not token ids.

**7c.4 — GPU verification.** P5a / P10e.
`=greedy`: argmax on device, ids only. Eligibility: `temp ≤ 0`, no dynamic
temp, no mirostat, `n_probs = 0`, no grammar, penalties/DRY inactive,
`typical_p ≥ 1`, `top_n_sigma < 0`, `xtc_probability 0`, truncation disabled.
**Both sides break ties on the lowest token id.**
`=1` (sampled): removes (k+1) × 0.99 MB D2H + CPU sampling ≈ 0.5 ms/window.
RNG caveat: CPU draws per row as consumed, backend draws n_rows up front.
**Compare acceptance and throughput, not content hashes.**

**7c.5 — DFlash / DSpark.** P10e evaluation.
DFlash: block diffusion, whole block per forward pass, injects target hidden
states, several layers. DSpark adds a semi-autoregressive Markov head plus
`--spec-draft-p-min P` confidence truncation. **Not draft-free** ⇒ competes
for VRAM. Still needed: layer count, hidden width, trained block size,
confidence-head presence, selector table layout.

**7c.6 — MTP hidden-state buffer.** P10e.
`GGML_MTP_PREFILL_DEVICE=1` retains (n_batch + n_seq_max) FP32 rows.
**Ours reads the WIDE 10240 residual: 4096 × 10240 × 4 = 168 MB**, not 42.

**7c.7 — KV quantization policy.** P9a / P11b.
`TURBO_AUTO_ASYMMETRIC=1` rewrites symmetric low-bit K to q8_0 on GQA ≥ 6.
**Ours is 12.** Floor is Q8_0 K.

| scheme | bits/value | RAM @262K | verdict |
|---|---|---|---|
| Q8_0 K + Q8_0 V | 8.5 | 3.42 GB | **baseline** |
| Q8_0 K + WHT Q4 V | ~6.4 | 2.57 GB | gated; 23% less, prompts 2–5% slower |
| SJ-KVaRN 4/4 | 4.28 | **1.72 GB** | gated; +626 MiB to the expert allocator |
| turbo2 / turbo3 K | 2.1 / 3.1 | — | **REJECT** |

**7c.8 — Free VRAM: stack limit.** P3e.
`cudaDeviceSetLimit(cudaLimitStackSize, 0)` at init: **+67 MB** on 48 SMs.
One API call.

**7c.9 — Split-cost model for streamed decode attention.** P9c.
`GGML_CUDA_SJ_FILL` is explicitly sm_80/sm_86. SM count + occupancy balance
attention against partial-reduction at widths 1–8, enough blocks to cover
every SM. Changing splits changes FP reduction order ⇒ **measure once,
persist.**

**7c.10 — Strip staging, fail-closed.** P9c.
Copy the union of needed 16-token strips over query rows and heads.
**"Attention stops if a needed strip lacks a device copy."** Copy that
behaviour exactly.

**7c.11 — Determinism improvement over their design.** P4a / P9c.
Their span tuner picks a variant by wall-clock trial ⇒ different results
run-to-run. **Ours measures once at load and persists the choice.**

**7c.12 — Phase classification for verify windows.** P9c.
Their server never calls `llama_set_decode_phase()`, so every verify batch is
classified "prompt" and **zero decode deadline feedback is collected**
(`samples 0, copy busy 0.0%`). **Ours sizes the generation-phase layout for
MAX VERIFY WIDTH and collects feedback on every window.** Their own doc
notes this needs the reservation resized, not just the guard relaxed.

**7c.13 — Speculative rollback is bookkeeping-only.** P10c–e.
`seq_rm` only edits cell bookkeeping ⇒ turnover, slot reuse and draft
rollback all work with a streamed cache. Prompt caching and state
save/restore work (the host buffer is full-size and authoritative).
**Context shift and `seq_cp` do not** — we need neither.

### 7d. FlashAttention — pure C++/CUDA, no Python

**FA is an algorithm, not a library.** llama.cpp's `fattn.cu` is hand-written
CUDA with `mma.sync`, zero Python. FA4's CuTeDSL is a Python code *generator*,
not a runtime dependency.

| FA | Features | sm_86 |
|---|---|---|
| FA1 | tiling, online softmax, never materialize S | the core idea |
| **FA2** | split-Q across warps, fewer non-matmul FLOPs, 2 reductions/tile | **our target** |
| FA3 | warp specialization, TMA, async MMA | Hopper only |
| FA4 | tensor memory, 2-CTA MMA, emulated exp, CuTeDSL | Blackwell only |

```
m_new = max(m_old, rowmax(S_tile))
l_new = l_old·exp(m_old−m_new) + rowsum(exp(S_tile−m_new))
O_new = O_old·exp(m_old−m_new) + exp(S_tile−m_new) @ V_tile
final: O /= l
```

**Scope.** Dh = 256, Hq = 24, Hkv = 2 (group 12), causal, Q8_0 + Hadamard,
selected-cell gather, widths 1–12. ~800–1200 lines.

**Four traps.**

1. **Bank conflicts.** Dh = 256 floats ⇒ stride 256 ⇒ bank = (r·256 + i) % 32
   = i for every r. Thirty-two lanes walking their own rows at the same i
   collide **32-way**. Pad the stride to 257 (or Q8 272+4). Our GEMV is
   conflict-free because its stride is exactly 32 — **do not carry that
   assumption over.**
2. **Q8 KV makes the tile fit.** An FP32 64-step tile is 128 KB > 100 KB
   smem/SM. Q8_0: 64 × 272 × 2 = 34.8 KB ⇒ 128-step tiles fit.
   **Q8 KV before the tile kernel.**
3. **Hadamard is self-inverse.** H·H = n·I ⇒ H⁻¹ = H/n. One butterfly,
   8 stages × 128 adds. K/V write 48 vectors/token, output inverse 288.
   Trivial.
4. **The SFU is not our bottleneck.** 24,576 exps/token decode; ~201M per
   8192-token chunk ⇒ 0.15 ms. Use `__expf`, skip the polynomial.

**Hard invariant.** Streamed attention reads Q8_0 directly. The F16 fallback
is **8.7× slower at 39K**, O(n^1.7).

**Do not build multi-row K/V sharing at decode widths.** Strata measured the
bound at ~0.1–0.2 ms/row on 8 layers and called it not worth it: every row
must keep its own chunk partition to stay bit-exact, and at cap 2051 cells
with T ≤ 4 all rows fit in one wave, so the kernel is bound by its block's
latency chain.

### 7e. Segmented cache, elastic lending, exchange rotation

**7e.1 — Segmented cache with a per-expert pointer table.** P3b. EXACT.
Strata uses CUDA VMM (512 MiB segments, min 64) and `POST /v1/vram` to
map/unmap trailing segments. **Our simpler design: multiple `cudaMalloc`
segments, no VMM.**

- Replace `size_t* boff` with a device array of per-expert pointers
  (24,576 × 8 B = 196 KB). Kernels dereference `ptrs[e]` instead of
  `base + boff[e]`. Same arithmetic, same bits.
- Segment size 256 MiB (finer than theirs; our cache is only 2.66 GB).
- Removes their "driver refused to release a segment" failure mode entirely:
  `cudaFree` either succeeds or we detect it via `cudaMemGetInfo`.
- Floor: enough segments for 128 experts plus the smallest prompt loan.

**Fail-closed, unlike theirs.** They document two untested failure paths:
release refused ⇒ *"the slot count is already updated; the residency table of
the experts is not repaired in this path"*; refill failed ⇒ *"segments are
mapped, some experts are not back in them."* Both answer 400 and keep
serving; their own advice is *"I would not trust its cache table any more."*
**Ours: on any release or refill failure, mark the table invalid and rebuild
it, or refuse to serve. Never serve with holes.**

**Resize only at a request boundary with the stream idle.** No in-flight
batch may reference a freed segment. Their guards ("a prompt's loan is still
out", "not while batch slots are decoding") are exactly this.

**7e.2 — Prefill-only elastic lending.** P6c. EXACT.
Shrink the cache to ~0.3 GB during a cold prompt, overlay the head's 497 MiB,
grow the ring ⇒ chunk 2048–4096. Restore the full cache before decode.
**Their 0.978 objection does not apply:** they measured the elastic *encoder*
path (slower in 4 of 5 pairs) because the cache stayed smaller during decode.
Ours restores fully, and we use CPU vision, so the encoder case does not
exist for us. Note `--vram-elastic` turns `--kv-grow` off in their engine;
ours streams KV independently, so no conflict.

**7e.3 — Exchange rotation, per-block-size spares.** P11d. EXACT. LOW.
On an adaptive swap the evicted expert lands in a temp host buffer, then is
memcpy'd into the promoted expert's old RAM slot. **Rotation hands buffer
ownership over instead: the temp becomes resident, the old RAM slot becomes
the next temp.** No host copy.

**Worth more to us than to them:** their cache held 44% of experts, ours
5.3%. At 64 swaps/window the copy path moves **131 MB/window** on the decode
thread (~6.5 ms single-threaded). Their measurement: rotated, the tier's part
of a window is **0.06 ms**.

**Budget, derived from §2a:** 7 distinct sizes, sum 14.24 MB.
`64 swaps × 14.24 MB = 911 MB page-locked.` Affordable at 64; their 160 would
need 2.28 GB, which we do not have. **Cap swaps at 64.**

Requirements: the RAM complement pinned *and* GPU-mapped, and the spares
pinned + mapped. Our pin-by-need subset (~6 GB) covers exactly the hot miss
set the swaps draw from. Spares are kept **per size class**; an exchange
takes a spare of its layer's size and hands back one of the same size. Their
first version required one size for all layers and could not rotate IQ3_S at
all. Reserve the maximum exchange capacity up front — growing a live
exchange arena is refused because it can hold resident experts.

**Test plan (copy theirs):** byte preservation, pointer/alias ownership,
guards, invalid operations, concurrent residency queries across >10,000
exchanges; a CUDA fixture in three modes (copy+pinned, rotation+pinned,
rotation requested with pageable RAM ⇒ fallback); compute-sanitizer.
Their evidence: 1,024 identical output IDs, 5.26 GB avoided, +8.1%.

**7e.4 — Batched DMA submission.** P11d. LOW.
`cudaMemcpyBatchAsync` (CUDA 13.0+), `=2` adds
`cudaMemcpyFlagPreferOverlapWithCompute` on 13.4. Group >128 falls back to
individual copies. **Sources must be immutable pinned blobs, destinations
disjoint.** Trap: *"Windows registered host pointers need not equal their GPU
aliases"* — we use `VirtualAlloc + cudaHostRegister`, so resolve aliases via
`cudaHostGetDevicePointer`. Submission error must fail the engine, never
signal readiness for stale weights.
Their numbers: −83% submission, **−1.3% transfer**, full-model screen 30.3 vs
30.0 t/s. Our estimate: 48 per-layer batches × ~18 copies replaces ~411
individual submissions ⇒ −0.5 to −1.5 ms/token. Cheap (~40 lines) but
unproven; do it only if P3c's measured submission cost is high.

**7e.5 — Ring/cache disjointness.** P3d. Hygiene, not a phase.
Their two-GPU change kept helper-owned experts out of primary promotion
candidates (1,900–2,000 duplicate slots observed). Our analogue: the PCIe
ring and the resident cache holding the same expert twice. At 64
admissions/window × 2.05 MB that is up to 131 MB = 64 slots wasted.
**Admission must MOVE the ring pointer into the cache slot, not copy**, and
must ask a live `holds()` — a mask copied at load goes stale.

### 7f. QSA_ROWS — the 6-shuffle scatter reduction

**P9d. BIT-EXACT.** Our indexer has 4 Q heads × 128 dim ⇒ per lane 4 heads ×
4 floats = 16 floats per query, held in registers for the whole kernel (their
register counts: 44/63/78/94 for NQ = 1..4, no stack).

Naive: 4 independent warp sums = 4 × 5 = **20 shuffles** per (key block,
query). Their scatter:

- **xor 16, then xor 8** — these early butterfly steps also *permute* the four
  heads into disjoint 8-lane groups, so each lane ends up holding one head's
  running sum.
- **xor 4, 2, 1** — completes all four reductions in parallel across the
  disjoint groups.
- Three shuffles to gather on lane 0 in head order.

**Six shuffles instead of twenty.** Bit-exact because every addition adds the
same two operands at the same `warp_sum` level (float addition commutes), the
product expression is unchanged, and the relus are summed in head order.
Tail block and the `+1e9` sentinel unchanged.

**Why it matters for us.** Their 131K per-row cost: +18.0 µs (2080 Ti) /
+40.0 µs (3060) naive → **+6.1 / +22.3 µs**. At 262K our indexer would be ~2×
their 131K cost. 12 QSA layers × 4 rows × ~40 µs = 1.9 ms/window naive vs
0.6 ms with the trick ⇒ **~1.3 ms/window saved at 262K.**

Cap NQ at 4; beyond that, with `active_blocks`, or on the prompt path, fall
back to the multi kernel.

**Test plan (copy theirs).** `fnx_bench --qsa-rows`: synthetic data at the
real geometry (24 Q heads × 256, 2 KV heads, indexer 4 × 128, blocks of 4
cells, top-k 2048), int8 pools, no model. Compare scores **and** top-k ids
bit for bit (`memcmp`) at T = 1..4 at 131K and at a short context (cells
100–103, a full tail block). Exit non-zero on any parity failure.

### 7g. KVA — why it cannot be lossless, and what beats it

**What it does.** Reads early layers exactly; for layers ≥ split (36 of 48)
builds **only their recurrent state** — GDN recurrence + conv history, QSA
K/V + indexer keys — skipping attention output, output projection, and the
whole MoE half. The last `suffix` (2048) positions are read fully. `identity`
mode reuses the residual entering the split layer as every late layer's
input.

**Why it is fundamentally lossy — proof.** The hyper-connection residual is a
**single shared chain**. Layer L's MoE output at position t feeds layer L+1's
input at t, which produces that layer's K/V and state. Skip any MoE and every
downstream input is wrong. Their `oracle` mode (capture the real per-layer
inputs, replay them) reproduces the exact answer — **confirming the only
missing piece is the correct per-layer input.** Their fitted rank-256
projector was **worse than identity**, never below 0.80 relative error:
*"the residual is moved by routing and attention decisions a linear map
cannot follow."*

**The half that CAN be made bit-exact — DERIVED.** GDN error contracts. With
`S_t = dec_t·S_{t−1} + k_t ⊗ d_t` and `d_t = (v_t − dec_t·S_{t−1}k_t)·bet_t`:

```
ΔS_t = dec_t · (I − bet_t·k_t·k_tᵀ) · ΔS_{t−1}
‖I − bet·k·kᵀ‖ ≤ 1     (bet ∈ (0,1), k L2-normalised)
⇒ ‖ΔS_t‖ ≤ dec_t · ‖ΔS_{t−1}‖
```

A wrong starting state washes out at least as fast as the state itself.
**After H tokens where the product of decays underflows fp32, the GDN state
is bit-exact regardless of what came before.** H is measurable (§19d). This
also proves the GDN state is **self-healing** against a corrupted value — the
failure class Strata documents in their Metal port.

**Why that does not rescue KVA.** **QSA has no decay.** A K/V cell written
from a wrong input stays wrong for all 262K positions; no tail length fixes
it. Making the QSA layers exact requires their inputs exact, which requires
the GDN MoE outputs we skipped. **Circular. There is no lossless KVA.**

Their split-24 evidence: agents **0/10**, extraction 556 vs 585 facts, records
silently dropped, an invented row. Split-36 is within noise (6/10 vs exact's
4 and 7) but still KL 0.018–0.020 against a 0.0013–0.0032 control floor.
**REJECT, no env override** — same class as tail-skip, route-prior, mb-MTP.

**Four lossless levers that dominate it.**

1. **Prefix cache + document-boundary pinning (§10).** KVA only helps *cold*
   prompts. An OMP turn is system prompt + growing conversation + a 200–2000
   token suffix. With the prefix cache, cold 262K happens once per project.
   Their `strata_prefix` measurement: a question after a long document
   re-reads up to 16K tokens (55 s at 262K) without it.
2. **Exact dead-code elimination (P6f).** L47 is the last layer and is QSA.
   Its K/V write comes from `cur[t]` *before* attention. Its attention output
   → attn_output → hc_combine → res[t] → hc_ffn → MoE → head. **During
   prefill the head is computed only at T−1, so at every t < T−1 layer 47's
   attention, indexer q_proj + scoring, attn_output, hc_ffn mix, MoE and
   final combine are provably dead.** ≈2% of prefill compute, 2.1% of expert
   traffic. Cannot extend to L46: its output feeds L47's K/V, which is live.
   **The deliverable is the liveness analysis, not the specific 2%.** Run a
   backward liveness pass with roots = {final residual at T−1, all GDN
   states/conv at T−1, all QSA K/V + indexer keys at every t}.
3. **int8 MMA for prefill compute (P6e).** 2× rate on sm_86. Their fused int8
   prompt path measured KL **0.009 at 32K vs 0.012 for the FP16 path it
   replaced** — quality-neutral or better. Gate with the KL yardstick.
4. **Bigger chunks, with the §0.7 correction.** Prefill is launch-bound then
   compute-bound, not transfer-bound. Chunk growth amortises per-chunk fixed
   costs. Chunk-boundary rounding is ~1e-4 KL — **200× smaller than KVA's
   0.02** for a comparable-or-better speedup on transfer-bound boxes.

---

## 8. Long-context design

**KV format.** Q8_0 + Hadamard (WHT256) baseline; K stays 8-bit (the GQA-12
policy, §7c.7). K8V4 and SJ-KVaRN 4/4 are gated upgrades (P11b). Allocate
lazily, lending expert-cache segments as context grows.

**Decode attention.** Resident 4096-cell tail in VRAM + gather selected older
4-token micro-blocks from pinned host KV. `12 × 2048 × 1088 B = 26 MB/token`
≈ **1.05 ms at 25 GB/s**. Group-12 tile kernel, split-K over tiles, native Q8
reads, padded row stride (§7d trap 1). Selection in 4-token micro-blocks ⇒
contiguous 4 KB reads, coalesced. No DMA descriptor lists, no extra kernel.

**Indexer pools.** FP16, fully VRAM-resident (201 MB), ~0.4 ms/token of VRAM
reads. **Never stream pools** (~8 ms). QSA_ROWS scatter (§7f).

**Prefill attention.** ≤32K: dense causal FA2. >64K: block-major block-sparse
FA — invert the selection (block → query-tile lists), stream each K/V block
once per batch, accumulate into every query that selected it. This bounds
K/V traffic by context size per batch (~3.2 GB), not by queries × budget
(~200 GB/batch). **Never materialize a mask.** Two-pass exact top-k for the
scorer (§7a.9).

**Arena discipline.** Compute the streamed kernel's transient scratch worst
case from head count/dim and ubatch, and **refuse construction** if it does
not fit. Size the generation-phase layout for **max verify width**, not for
one token (§7c.12).

**Rollback.** Ring-buffer KV + pools truncate (`seq_rm` is bookkeeping-only,
§7c.13); recurrent state comes from checkpoints. The GDN decay horizon
(§19d) bounds how much history any state reconstruction needs.

**What streaming rules out.** Context shift and `seq_cp`. We need neither.
Prompt caching and state save/restore work because the host buffer is
full-size and authoritative.

---

## 9. Expert cache and scheduler

- **Segmented** (§7e.1), auto-sized from free VRAM minus fixed allocations
  minus **1024 MiB**. 2.15 GB / 1062 / 43% now → ~2.66 GB / ~1300 / ~50% after
  HC Q8 and the free-VRAM reclaims → **~58–60% with adaptive admission.**
- **Byte-sized slabs**, 256 B alignment. Their Finding 8 confirms this is
  worth +13% against slot sizing — we already do it.
- Residency ranked by the prefill routing profile; persist per-project
  profiles, warm-start on launch. Coding sessions reactivate the same expert
  population.
- **Admission from the PCIe stream, applied two windows late; evict
  immediately, admit only when the copy lands; move the ring pointer, never
  duplicate.**
- GPU batch submitted **before** the CPU phases, finished after.
- **PCIe miss tier at f ≈ 0.51**, autotuned; pinned-by-need subset only;
  three DMA copies per expert.
- CPU work: multi-accumulator rows, `_mm_prefetch`, **vectorized i-quant grid
  lookup (the real lever)**, task-granular partitioning, lossless repack
  interleaving gate/up per row-block, CCD-pinned assignment.
- **Do not reserve foresight slots** — their `FS_SLOTS` lost on every box
  measured. Predictive prefetch into the *existing* ring is unproven; try
  later if P3 measures a stall.

---

## 10. Session prefix cache

```
Checkpoint = { QSA KV length + cells, indexer pool length,
               GDN states (113 MB), conv states (4.4 MB),
               PLE conv history (0.37 MB), last-3-token window, token count }
```

Rolling-hash the prompt in 1K blocks → longest checkpointed prefix → restore
→ prefill only the suffix.

**Four placement/eviction policies, all cheap and exact:**

| Policy | Rule | Evidence |
|---|---|---|
| **Root pin** | The system-prompt checkpoint is never dropped | their `--prompt-cache-root` |
| **Near-tail** | One extra mark at the first chunk boundary within one chunk of the prompt end; **evicted first**; never splits chunks; skips the short final suffix | `PROMPT_CACHE_TAIL.md` |
| **Spread** | Evict the mark whose removal leaves the smallest gap, so kept points thin geometrically back from the end | measured **40.0 s → 10.2 s** on a rewritten-turn resume |
| **Rewind-keep N** | Client strips reasoning and resumes ≤ N tokens back → rewind the live session, do not park; avoids a full KV copy | **OMP strips reasoning. Written for our client.** |

Checkpoints at turn boundaries (last 2), document boundaries (pinned), and
assistant-turn start (= the rewind target, and the draft-start rollback
point). Async/gathered copies once state is on device (§7a.10).

**`--prompt-cache-every` is not a piece-size dial.** A periodic mark is saved
at a chunk boundary and the read carries on; no piece ends at it. What cuts a
read into runs: a re-read, the system-prompt root, a message boundary, and the
start of the last turn.

Report `usage.prompt_tokens_details.cached_tokens`; target **≥95%** on
append-only conversations. Log invalidation loudly.

**Suffix cost, honestly.** A 200-token suffix touches ~98% of experts once
(~31 GB of union reads before cache hits). With cache hits and the CPU/GPU
split, expect **0.8–2.5 s TTFT** — but only once P6 makes prefill fast enough.
At today's 11.9 t/s a 200-token suffix is 17 s. **P7's gate depends on P6.**

**This is the lossless answer to KVA for our workload (§7g).**

---

## 11. Speculative decoding — optional, two regimes

| regime | window | union growth | E[acc] | ESTIMATE gain |
|---|---|---|---|---|
| MTP / DFlash, novel prose | **2–4** | ~10·k^0.82 | 2.4–3.2 | 1.2–1.35× |
| ngram, copy-heavy text | **24–64** | ~10+2k, saturating | 30–50 | **2.5–3.5×** |

A verify window reads each **distinct** expert's weights once. ngram only
fires on a 24-token exact match, i.e. repeated text, where the union
saturates — hence "MoEs require long drafts" applies to ngram, not MTP.
Vendor cross-check (dense 27B): MTP 1.6× short, 1.87× at 9748 resident,
**1.28× actively streaming**.

**Hard prerequisite.** Without multi-column dense GEMV, a k=3 window costs
3× the dense read and speculation gains nothing. Their Q5_K head at 5 tokens
899 → 491 µs is what reuse buys. **P10d before P10e.**

**Do not split a window into sub-groups to overlap CPU/GPU** — exact but 7%
slower (Paper F5).

**Gate: measure with the synthetic-acceptance harness (P10b) before writing
any drafter.**

- **Option A — ngram (P10c).** ~16 MB pool, no VRAM, exact. +11–14% on file
  rewrites and agent edit turns at max-t 12; 16 gains 1–3 points more and
  costs 3–4% on some prose. Windows past 8 run as two groups of 8; each width
  is its own graph (~20–35 MiB).
- **Option B — MTP (P10e).** ubatch ≤ 64, vocab shortlist, hidden buffer
  budgeted for the 10240 residual. Adaptive depth floor 2, ceiling 4.
- **Option C — DFlash2 / DSpark (P10e).** Needs pack details (§22).
- **Rejected — mb-MTP.** "Mode-biased acceptance can change output."

---

## 12. CPU vision (optional, P11a)

mmproj Q8_0, 588 MB. ViT 27 × 1152, 16 heads, FFN 4304, `gelu_pytorch_tanh`,
patch 16 / temporal 2, 2×2 merge → 2560, 2304 interpolated positions, no
deepstack.

AVX2 Q8_0 GEMM (`maddubs`, FP32 accum), 11 threads, normal RAM (0.6 GB).
**1–3 s per 1024² image**, once before prefill. **Zero VRAM** — so the
elastic-encoder trade-off (§7e.2) does not exist for us.

mrope (t,y,x) interleaved [11,11,10]; image tokens hash as id 248056;
`<|vision_start|><|image_pad|><|vision_end|>`.

**Gate:** image→caption greedy match vs llama.cpp on 10 screenshots/diagrams.

---

## 13. OMP integration — core deliverable

**Endpoints.** OpenAI Chat Completions + Anthropic Messages · `GET /v1/models`
· SSE with `reasoning_content` deltas · tool-call parsing · `thinking_token_budget`
· `reasoning_effort` low/medium/xhigh · abort-on-disconnect with state rollback
· `cached_tokens` · token-healing SSE + keep-alive.

**Tool-parsing hardening** (their 98.3% vs 92.9% on 1,462 agent turns):
recover a **declared** tool's call written as `<parameter=NAME>`, as JSON
inside a tool call, as a bare function block, or with a drifted envelope
(`<=NAME>`, `<function:NAME>`, `<NAME>`). **Never guess names.** Never run an
undeclared tool — return it as text with `rejected_tool_calls`. Repair only
array/object arguments (trailing or doubled comma, single quotes,
`True/False/None`, a bare string between members, brackets left open). A
string argument that quotes a whole tool call stays exact.

`~/.omp/agent/models.yml`:

```yaml
providers:
  fnx:
    baseUrl: http://127.0.0.1:8080/v1
    api: openai-completions
    auth: none
    models:
      - id: qwen3.8-flash-next
        name: Qwen3.8 Flash Next (fnx)
        contextWindow: 262144
        maxTokens: 32768
        reasoning: true
        input: [text, image]
        tokenizer: qwen3
        thinking:
          mode: effort
          efforts: [low, medium, xhigh]
          defaultLevel: medium
        compat:
          extraBody:
            thinking_token_budget: 7500
```

`config.yml`: roles `default: medium`, `plan/slow: xhigh`,
`task/smol/tiny/commit: low` · `task.maxConcurrency: 1` ·
`tools.artifactSpillThreshold: 10` · `compaction.thresholdTokens: 200000` ·
`provider.appendOnlyContext: "on"` · stream timeouts 900 s.

`maxTokens: 32768` matters: with a 7.5K thinking budget the old 8192 default
truncated file writes mid-tool-call.

**Optional, gated:** `env_to_user`-style normalization — move OMP's volatile
system-prompt block (cwd, date) to the first user message so the system turn
is identical across sessions. Their measurement: 14,073 tokens with 13,693
cached, **1.1 s vs 11.9 s**. It changes what the model sees, so default off
and documented. Check whether OMP's `appendOnlyContext` already handles it.

---

## 14. Ranked optimization index

Gain × confidence. **LOW** = uncertain magnitude or <2 ms; do last or never.
Days are focused work.

| # | Optimization | Gain | Conf | Days | Phase |
|---|---|---|---|---|---|
| 1 | Transposed + vectorized GDN/PLE conv | **−4 ms** | HIGH | 0.5 | **P2a** |
| 2 | Vectorized silu/sigmoid on hot loops | **−2 ms** | HIGH | 0.5 | **P2b** |
| 3 | Grow-only scratch, no per-token malloc | **−1.4 ms** | HIGH | 0.5 | **P2b** |
| 4 | PCIe miss tier f≈0.51 + pin-by-need | **−12 ms** | HIGH | 2.5 | **P3a/c** |
| 5 | Adaptive admission + evict-now/admit-landed | **−4 ms** | HIGH | 1.5 | **P3d** |
| 6 | R-rows + hoisted 16 B loads + I2F trick | **−9 ms** | MED-HIGH | 3.5 | **P4a/b** |
| 7 | Vectorized GDN inner loop | −2.8 ms | HIGH | 0.5 | P2c |
| 8 | Head alias, overlaid + pinned source | **2.33× prefill** | HIGH | 1.5 | **P6b** |
| 9 | Grouped expert + dense GEMM | **11.9 → 400–600 t/s** | HIGH | 1–5 | **P6d/e** |
| 10 | Prefix cache: root+tail+spread+rewind | **TTFT min → s** | HIGH | 2.5 | **P7b/c** |
| 11 | HC Q8_0 (+593 MB → +290 experts) | −3 ms | HIGH | 1 | P3e |
| 12 | Device fusion + section graphs | −5 ms | MED-HIGH | 3 | P5a/b |
| 13 | **QSA indexer + exact top-2048** | **correctness >2K** | HIGH | 3 | **P6a** |
| 14 | PLE direct-IO + row LRU | −0.3 ms, unblocks 262K | HIGH | 1.5 | P7a |
| 15 | Q8 KV + Hadamard + FA-decode | enables 262K | HIGH | 3 | P9a/b |
| 16 | Merged group kernel | −0.5 ms | HIGH | 0.5 | P4c |
| 17 | OMP server | required | HIGH | 3.5 | P8 |
| 18 | KV streaming arena + strip staging | enables 262K | HIGH | 1.5 | P9c |
| 19 | Whole-step graph + device GDN + handshake | −8 ms | HIGH | **8** | **P10a** |
| 20 | Multi-column dense GEMV over a chunk | prefill dense 53×→1× | HIGH | 1.5 | P6d |
| 21 | Chunk ladder + elastic prefill lending | bigger chunk | MED | 0.5 | P6c |
| 22 | FA2 prefill + liveness analysis | prefill attention + 2% | HIGH | 2 | P6f |
| 23 | Block-major sparse FA + two-pass top-k | 262K prefill | MED | 2 | P9d |
| 24 | Synthetic acceptance harness | gates speculation | HIGH | 0.3 | P10b |
| 25 | ngram drafter (24–64) | 2.5–3.5× on copy | MED-HIGH | 1.5 | P10c |
| 26 | Multi-column q8_1 verify GEMV | spec prerequisite | HIGH | 2.5 | P10d |
| 27 | MTP / DFlash2 drafter | 1.2–1.35× | **LOW** | 4 | P10e |
| 28 | CPU vision | feature | HIGH | 2 | P11a |
| 29 | Exchange rotation (7 sizes, 64 swaps) | −1.5 ms | **LOW** | 1.5 | P11d |
| 30 | Batched DMA | −0.8 ms | **LOW** | 0.3 | P11d |
| 31 | QSA_ROWS 6-shuffle scatter | −1.3 ms @262K | **LOW** | 1 | P9d |
| 32 | Gated requant / K8V4 / SJ-KVaRN | −2 ms + VRAM | **LOW** | 2 | P11b |
| 33 | UEFI tensor unlock | +10–25% prefill | **LOW** | 1 | P11c |
| 34 | GDN decay-horizon probe | knowledge only | **LOW** | 0.3 | P11d |

**Why 29/30/33 are LOW despite good writeups.** Rotation was measured on a
44%-cache card (ours is 5.3%) and costs 911 MB of the pinned budget
pin-by-need wants. Batched DMA's own full-model screen showed 30.3 vs 30.0.
The unlock has never been measured on a 3070 Ti. Direction is plausible;
magnitude is not established. Do them only if a measurement asks.

**#19 is the honest trade-off.** Items 1–18 land ~36 t/s. #19 lands ~43.
Eight days for seven tokens per second. **Ship at P5, measure, then decide.**

---

## 15. Phase plan

Ordered by dependency. Cheap guaranteed wins first; uncertain and optional
work last. Every phase has a hard acceptance gate. Days are focused work.

| Phase | Deliverable | Gate | Days | Depends |
|---|---|---|---|---|
| **P1a** | Per-layer residual dumps at L0, L1 (PLE), L3 (first QSA), L47; bisect the divergence. Candidates: HC ¼ scaling / inject order, PLE signed-sqrt gate, GDN head↔group mapping, partial-RoPE layout, golden config | RMS **< 0.05**, top-20 **20/20** at ≤2K | 1 | — |
| **P1b** | Instrumentation completion: conv / silu / alloc sub-timers; GB/s per dense shape split BIG vs SMALL; c/elem per expert format; launches/token; pinned GiB; PCIe GB/s and f; cache hit; segment map. `fnx_bench --gemv --rows --ram` | The 9.5 ms gap attributed to named loops; per-shape bandwidth table printed | 0.5 | — |
| **P1c** | Greedy parity harness vs pinned llama.cpp at ≤2K; needle-test scaffolding; document the >2K correctness ceiling | **100% greedy at ≤2K**; ceiling written into README | 1 | P1a |
| **P2a** | Transpose `ssm_conv1d` / `ple_conv1d` to `[k][c]` at load; one 8-wide mul+add conv routine for GDN (dil 1) and PLE (dil 3); `parallel_for` over channel blocks when T>1 | vtest spikes EXACT; fwd RMS **0.845685 unchanged**; conv sub-timer 3.9 → <0.1 ms | 0.5 | P1b |
| **P2b** | Vectorized silu/sigmoid on every hot loop; grow-only scratch arenas (only MoE `acc` zeroed) | RMS unchanged; 8 generated ids identical; silu+alloc sub-timers 3.6 → <0.5 ms; **16 t/s** | 1 | P2a |
| **P2c** | Vectorized GDN inner loop: four fp64 accumulators + one hsum | RMS re-baselined and recorded; gdn_recur 4.8 → ~2 ms; **17 t/s** | 0.5 | P2b |
| **P3a** | Sliced pin-by-need: dense upload first, **verify `resident > 0`**, commit check, ~6 GB profile-ranked slices holding 640 then 160 MiB back. One range per expert tensor | `resident > 0` after every allocation phase; pinned GiB logged; startup **< 40 s** | 1 | P2c |
| **P3b** | Segmented cache (N × 256 MiB `cudaMalloc`) + per-expert pointer table; **fail-closed** resize at request boundaries only | Fault-injection test: release failure and refill failure both invalidate the table or refuse service; compute-sanitizer clean | 1 | P3a |
| **P3c** | PCIe miss ring, f autotuned ≈0.51, **three DMA copies per expert**, issued from the CPU thread when it plans the layer | PCIe GB/s and f logged; moe A+B 23.6 → **11.5 ms**; **21 t/s** | 1.5 | P3b |
| **P3d** | Adaptive admission (`ADAPT_FETCH=2`, lag 2, decay 0.97, 64 swaps); evict-now / admit-on-landing; ring→cache pointer move + live `holds()` | Hit rate **≥55%**; moe → 8.5 ms; no duplicate slots; **23 t/s** | 1.5 | P3c |
| **P3e** | HC BF16 → Q8_0 requant + GEMV; `cudaDeviceSetLimit(cudaLimitStackSize, 0)`; shared scratch pool | +593 MB VRAM, cache ~1300; KL yardstick: **>99% top-1, KL <0.005** vs P2 build | 1 | P3d |
| **P4a** | R rows/warp (R ∈ {1,2,4}), FP32 x; autotune table `[type][row-class]` with their **≥3% rule, interleaved medians, disagreeing shapes → 0**; persist | Per-shape GB/s table; big shapes **≥400 GB/s**; vtest EXACT for every R | 2 | P3e |
| **P4b** | Hoisted 16 B loads via `uint4` smem staging (bit-exact route); I2F exponent trick for Q4_K/Q5_K/Q6_K | vtest spikes EXACT; dense kernel 18 → **9 ms**; **29 t/s** | 1.5 | P4a |
| **P4c** | Merged group kernel (`blockIdx.y` selects tensor, uniform format per block) | Launches/token ~641 → ~193; bit-identical output | 0.5 | P4b |
| **P5a** | Move small CPU arithmetic to CUDA: hc norm/silu/combine, GDN prologue/epilogue, router softmax+top-10, shexp silu | Kernel-vs-CPU parity per op; RMS re-baselined | 2 | P4c |
| **P5b** | Section graph capture (hc_mix = 5 nodes, GDN dense = 3, QSA dense = 4) | Gap **≤2.5 ms**; launches/token ~150; **~36 t/s** | 1 | P5a |
| **P6a** | **QSA indexer**: pool-key update (mean of 4 → RMSNorm → RoPE), ReLU-sum scoring, **exact top-2048** + incomplete tail; FP16 pools resident | Selection ids bit-identical to a CPU reference at 4K/32K; **greedy parity at 4K** | 3 | P5b |
| **P6b** | Head alias: **overlay scratch into the head's allocation** (no free/realloc, no graph invalidation); **pin the 521 MB host source**; threshold on fresh tokens (~384) | Head reload **< 40 ms**; verify graphs never invalidated; free VRAM ≥ 512 MiB during decode | 1.5 | P6a |
| **P6c** | Chunk ladder 2048/1536/1024/512 picked by actual allocation with 512 MiB spare; elastic prefill lending; group scratch + HC region | Ladder logged with free VRAM at each step; chunk **≥2048**; full cache restored before decode | 0.5 | P6b |
| **P6d** | Multi-column dense GEMV over the chunk (one weight read, T dots) | Prefill dense 53× → ~1×; per-column parity vs the T=1 kernel | 1.5 | P6c |
| **P6e** | Grouped expert GEMM. **Decision point:** (A) FP16 dequant + cuBLASLt, ~1 day, breaks the no-cuBLAS rule; (B) hand `mma.m16n8k16` + `cp.async` fused dequant, ~5 days, pure. Same interface behind one function pointer | **400–600 t/s @32K**; KL yardstick within budget | 1–5 | P6d |
| **P6f** | FA2 prefill (dense causal ≤32K); backward liveness analysis on the prefill graph | Attention parity vs dense reference; **~2% dead-code gain verified bit-exact** | 2 | P6e |
| **P7a** | PLE Q8 direct-IO (IOCP, `FILE_FLAG_NO_BUFFERING`) + row LRU + hot-set preload | 16 rows/token, no page-fault stalls; row cache ≤1.5 GB | 1.5 | P6f |
| **P7b** | Checkpoint format (KV + pools + GDN + conv + PLE + token window); async card-to-card staging; gathered D2H | Restore-and-continue parity; checkpoint <35 ms, restore <30 ms | 1 | P7a |
| **P7c** | Prefix-cache policies: root pin, near-tail, spread eviction, **rewind-keep**; `cached_tokens` reporting | **Cached-turn TTFT < 2.5 s** on a 100K conversation; ≥95% hits append-only | 1.5 | P7b |
| **P8a** | Server: OpenAI Chat Completions, SSE with `reasoning_content`, `/v1/models`, keep-alive | Streaming request end to end | 1.5 | P7c |
| **P8b** | Tool-call parsing + recovery (declared tools only), `thinking_token_budget`, `reasoning_effort` | Tool corpus: ≥98% read as intended; no undeclared tool ever runs | 1 | P8a |
| **P8c** | Anthropic Messages; abort-on-disconnect with rollback; token-healing SSE | **Full OMP coding session**; both APIs; abort leaves state consistent | 1 | P8b |
| **P9a** | Q8_0 KV + Hadamard WHT256 (self-inverse, one butterfly) | Rotated-path parity; KV ≤3.42 GB @262K | 1 | P8c |
| **P9b** | `flash_decode`: group-12 shared K/V tile, **stride padded to 257**, native Q8 reads, split-K, online softmax | Parity incl. tile boundaries and group=1 fallback; **≥3× scalar @2K** | 2 | P9a |
| **P9c** | KV streaming arena sized for **max verify width**; strip staging with **fail-closed** on a missing device copy; deterministic split selection | Needle pass @262K; cold 262K **< 8 min**; arena refuses construction when scratch does not fit | 1.5 | P9b |
| **P9d** | Block-major sparse FA prefill; two-pass exact top-k; **QSA_ROWS 6-shuffle scatter** | `--qsa-rows` memcmp 0 differ at T=1..4; `SELECT_TWO_PASS_CHECK` 0 differing ids; sparse-vs-dense fuzz clean | 2 | P9c |
| **P10a** | Whole-step graph per verify width; device GDN state + recurrence; spin-flag MoE handshake; device sampler; device `pos`/`n_kv` | **ONE sync per token**; gap ≤1.5 ms; **~43 t/s**; greedy ids identical | 8 | P9d |
| **P10b** | Synthetic-acceptance harness (`--synth-width k --synth-accept L`) | ms/accepted-token table for k=1..12, L=1..k+1. **Gates P10c–e** | 0.3 | P5b |
| **P10c** | ngram drafter (n-match 24, window 24–64), exact verification, rollback | **2.5–3.5×** on a file-reproduction task; greedy ids identical | 1.5 | P10b |
| **P10d** | Multi-column q8_1 interleaved verify GEMV (T=2..8), autotuned per `[type][tokens][row-class]` | Bit-parity per variant; head at T=5 **≥1.8×** vs T=1×5 | 2.5 | P10b |
| **P10e** | Neural drafter (MTP or DFlash2). ubatch **≤64**, vocab shortlist, hidden buffer budgeted for the 10240 residual | Exact at temp 0; net **≥1.15×** after VRAM displacement | 4 | P10d |
| **P11a** | CPU vision Q8 + mrope + image API (OpenAI `image_url`, Anthropic image blocks) | Image→caption greedy match vs llama.cpp on 10 images | 2 | P8c |
| **P11b** | Gated requant: dense Q8, K8V4, SJ-KVaRN 4/4 | Each independently reversible; KL yardstick within budget | 2 | P9d |
| **P11c** | UEFI tensor unlock A/B (`fnx_bench --gemm`), 1 h thermal soak, stock-rate fallback | ~2× FP16 rate confirmed or documented as absent; no clock/thermal regression | 1 | P6e |
| **P11d** | Only if measured need: exchange rotation (7 sizes, 64 swaps, 911 MB), batched DMA, GDN decay-horizon probe | Rotation: >10,000-exchange ownership test + compute-sanitizer; DMA: submission cost measured first | 2 | P3d |
| **P11e** | Profile persistence, README, OMP configs, benchmark report vs Strata and llama.cpp | Documented comparison on the same IQ3_S files, same machine, tail-skip and route-prior OFF in both | 1 | all |

**Cut lines.**
- **P1 → P8 ≈ 31 days (~6 weeks).** An OMP-usable engine, correct to 32K,
  ~36 t/s decode, 400–600 t/s prefill, cached turns in 0.8–2.5 s.
- **+ P9 ≈ 36 days (~7 weeks).** Full 262K.
- **P10 / P11 are optional.** P10a buys 7 t/s for 8 days. P10c buys 2.5–3.5×
  on copy-heavy work for 1.5 days and is the best value in the optional set.
- **P6e Option A** (cuBLASLt) saves 4 days and breaks the no-cuBLAS rule.
  Decide explicitly; the interface makes A→B a clean swap later.

---

## 16. Rejected approaches — do not re-attempt

| Approach | Evidence | Verdict |
|---|---|---|
| **`ROUTE_TAIL_SKIP`** (any rank) | KL 0.0126 vs 0, top-1 97.3%; **user saw looping in OMP** | HARD REJECT |
| **`ROUTE_PRIOR`** (any weight) | 4.5/10 agent tasks vs 5.6/10; owner reverted the default | HARD REJECT |
| **KVA** (any split) | split-24 agents **0/10**, dropped records, invented row; split-36 KL 0.018–0.020 vs a 0.0013–0.0032 floor. **§7g proves no lossless form exists** | **HARD REJECT.** Use §7g's four levers |
| KVA linear projector | rank-256 fit worse than identity, never below 0.80 rel error | REJECT |
| **mb-MTP** | "mode-biased acceptance can change output" | HARD REJECT |
| LSA / D-LSA selection | "do not establish a validated superiority claim"; all Holm-adjusted p = 1 | REJECT the mechanism, keep the engineering |
| Checkpoint-grid patch | "changes chunk boundaries… failed its local paired numerical gate" | REJECT |
| Splitting a verify window into token sub-groups | exact but **7% slower** (85.8 vs 91.8 t/s); dense read twice | REJECT (Paper F5) |
| `FS_SLOTS` foresight reservation | "the smaller cache cost more than the slots returned in every box measured" | REJECT |
| Multi-row K/V sharing at decode widths | bound ~0.1–0.2 ms/row on 8 layers, latency-chain-bound | REJECT (QSA_ROWS "Not done") |
| Copy-kernel PCIe reads | sat on the GPU critical path; >20% of misses made decoding slower | REJECT — use DMA from the CPU thread |
| F16-expanded streamed attention | **8.7× slower at 39K**, O(n^1.7) | REJECT |
| turbo2 K / low-bit K on GQA ≥ 6 | refused in their own code; our GQA is 12 | REJECT |
| Draft ubatch > 64 rows | 0.8 MiB/row; 1,672 MiB at the 2048 default | HARD CAP 64 |
| Exchange rotation at 160 swaps | 7 sizes × 160 = 2.28 GB pinned; we have ~2.2 GB headroom | CAP AT 64 (911 MB) |
| Per-GEMV CUDA graphs | **+9 ms/token measured here** | Whole-step only |
| Pinned x/y staging for dense GEMV | **+5.3 ms/token measured here** | Default OFF |
| MoE **down-only** VRAM cache | **+6 ms/token measured here** | Superseded by the full-expert cache |
| Expert-granular CPU parallelism | caps a layer at 10 experts against 11 threads | Row/task-granular |
| FP32 dense upload path | +2.5 GB VRAM, RMS 2.527 | Native residency |
| `VirtualLock` the whole arena | 13–28 s, no gain | Working-set raise + sliced pin-by-need |
| `MEM_LARGE_PAGES` | err 1450, both engines, this box | Unavailable |
| **Whole-arena `cudaHostRegister`** | our 22:45 log: `resident=0.00 GB, fallback=33816` | CORRECTED: VRAM alloc failed after pinning. Sliced + reserve + verify-resident REQUIRED |
| **Pinning all 50 GB** | our log: 116 s; their port check needed `ARENA_PIN_GIB=auto` | Pin by need (~6 GB) |
| **A DMA spanning two pinned ranges** | Paper F13 | Three copies per expert |
| HC norms/sigmoid on GPU as standalone kernels | HC CPU total 1.41 ms | Goes to device for the round-trips, not the arithmetic |
| **HC Q8 as a bandwidth win** | their HC: 1.0 ms bound / 4.0 measured ⇒ latency-bound | Do it for the **593 MB VRAM** |
| **Multi-accumulator CPU rows as a 2× win** | i-quants arithmetic-bound at ~5 GB/s/core; we are at ~90% of their normalised rate | 15–25%, not 2× |
| Deep MTP windows (k ≥ 6) on prose | 0.74× at k=12; width-12 warm-up 2.7× width-1 | Cap prose at 2–4 |
| Non-deterministic variant selection | their span tuner changes results run-to-run | Measure once, persist |
| AVX-512 / VNNI / `PF_FUSED` / `GDN_TC` | Zen3 has neither; 48 SMs on sm_86 | N/A |
| Arena load with 1 reader | 24.5 s vs 14 s | 4 readers |

---

## 17. Performance targets

### 17a. The ladder

Baseline: **69.6 ms/token = 14.4 t/s** (22:30, 8-step mean, 4K, 53-token prompt).

| block | now | P2a/b | P2c | P3 | P4 | P5 | P10a |
|---|---|---|---|---|---|---|---|
| dense | 27.0 | 27.0 | 27.0 | 27.0 | 18.0 | 14.0 | 10.3 |
| moe CPU | 23.6 | 23.6 | 23.6 | 8.5 | 8.5 | 8.5 | 8.5 |
| moe rest | 2.6 | 2.6 | 2.6 | 2.6 | 2.6 | 0.5 | 0.5 |
| gdn | 4.8 | 4.8 | 2.0 | 2.0 | 2.0 | 2.0 | 1.0 |
| head | 1.6 | 1.6 | 1.6 | 1.6 | 1.2 | 1.2 | 1.2 |
| gap | 10.0 | 2.6 | 2.6 | 2.6 | 2.6 | 2.1 | 1.3 |
| **total ms** | **69.6** | **62.2** | **59.4** | **44.3** | **34.9** | **28.3** | **22.8** |
| **t/s** | **14.4** | **16.1** | **16.8** | **22.6** | **28.7** | **35.3** | **43.9** |

### 17b. Targets

| Metric | Target | Basis |
|---|---|---|
| Decode @4K after P5 | **34–38 t/s** | ladder |
| Decode @4K after P10a | 41–45 t/s | ladder, optional |
| Decode @128K | 32–36 | +0.7 ms KV gather |
| Decode @262K | 30–35 | +1.05 ms KV + 0.4 ms indexer |
| Copy/edit-heavy + ngram | **85–130 t/s effective** | 2.5–3.5×, P10c |
| **TTFT, cached OMP turn** | **0.8–2.5 s** | suffix-only + async restore |
| Cold prefill @32K | **400–600 t/s** | head alias + grouped GEMM |
| Cold prefill @262K | 5–8 min | 3.15 PFLOP / ~8 TFLOP/s |
| Vision 1024² | 1–3 s (CPU) | 0.55B Q8, AVX2 int8 |
| Startup | **< 40 s** | 50 GB @ 3.5 GB/s + ~15 s pin-by-need |

**Prefill compute check.** 262,144 × 12 GFLOP = **3.15 PFLOP**. 3070 Ti FP16
tensor with FP32 accum: 48 SM × 128 FMA/cycle × 2 × 1.7 GHz = 20.9 TFLOP/s
peak. Their 5070 achieves 15.6 = ~39% of its peak. At 39% of ours:
8.2 TFLOP/s ⇒ **680 t/s ⇒ 385 s**. Transfer at chunk 8192 is 64 s.
**Compute dominates 6:1.**

### 17c. The ship decision

Strata measured **37.6 t/s** on this box (the user reports up to 45 in the
monitor). P5 lands ~36 — parity. P10a lands ~43 — ahead. Eight days for
seven tokens per second.

**Recommendation: ship at P5 + P6 + P7 + P8 + P9 and win on TTFT instead of
decode.** Their installed configuration on this machine logged
`conversation cache off: not enough free RAM to park conversations`. Ours
gives cached OMP turns in 0.8–2.5 s where theirs re-reads. For an agent loop
that is worth more than 7 t/s of decode. Then measure, and buy P10a only if
the decode gap actually bothers you.

**Conditions for beating Strata's 45 t/s lossless:**
1. Big dense matrices ≥ 400 GB/s (currently 194).
2. Section graphs remove the ~480 small launches and the HC/router latency.
3. Adaptive admission reaches ~58% hit (their curve says +22 pp is available).
4. Gap ≤ 2.5 ms.

If all four land we are at ~28 ms = 36 t/s; P10a takes it to ~23 ms = 43 t/s.
If adaptive underdelivers we are at ~32 and behind. **This is the honest
statement of the risk.**

**Structural edges we keep regardless.**
- Their cache here is 911 / 39.9% (MTP + vision + reserve eat the card). Ours
  can be ~1300 / ~58%.
- `CPU_IQ_ALL_EXACT1` (their sm_86 default) deliberately uses a slower
  exact-float-order row kernel (−11%/row on a 5600X). Our fp64 accumulation
  frees us to use the fastest kernel shape.
- We fix four of their known issues by design: deterministic variant
  selection, verify-width phase classification, fail-closed cache resize, and
  head alias that cannot invalidate a graph.
- One model, one pack, no format dispatch, no server baggage, no Python.

---

## 18. Risks, ranked

1. **Parity gate not met (HIGHEST).** RMS **0.845685**, top-20 17/20, stable
   across every run. P1a bisects it. **Nothing that changes rounding ships
   before it closes.**
2. **QSA indexer absent.** Current attention is dense; correct only while
   n_kv ≤ 2048 + tail. **Any test beyond ~2K is silently wrong until P6a.**
   P2–P5 speed A/Bs are valid against our own stable baseline, but absolute
   correctness above 2K is not established.
3. **Adaptive admission may underdeliver.** The ladder assumes 43 → 58%.
   Their +22 pp was at 4500 slots (18% of experts); ours is 1300 (5.3%), where
   churn is higher and the marginal hit may be lower. **Measure the hit-rate
   curve on our own routing traces before P4.**
4. **Dense 400 GB/s is a target, not a measurement.** If P4 lands 300, we
   finish at ~32 t/s not 36. The small matrices will not improve until the
   graph — do not mistake that for a kernel failure.
5. **The i-quant CPU ceiling is real.** ~90% of Strata's per-core rate
   already. The remaining lever is the grid lookup's instruction count, not
   accumulators. If pshufb-page lookup does not help, P4's CPU term stays at
   ~23 ms and P3 carries the whole MoE gain.
6. **P6e decision breaks a stated constraint.** cuBLASLt saves 4 days and adds
   a DLL. Choose explicitly; the interface keeps A→B swappable.
7. **Segmented-cache resize hazards.** Their two unrepaired failure paths are
   the model for what not to do. Ours must be fail-closed and tested with
   fault injection, not just the happy path.
8. **FA bank conflicts and tile sizing.** Dh=256 unpadded is a 32-way
   conflict; FP32 K/V tiles do not fit smem. Both designed around, both need
   a kernel-level test.
9. **Streamed attention must read Q8 directly.** 8.7× penalty otherwise.
10. **Block-major sparse FA is the hardest kernel.** ≤32K dense fallback plus
    a correctness fuzz against dense attention.
11. **Prefix-cache invalidation.** Recurrent state + conv + PLE hash window
    must checkpoint together. Restore-and-continue parity test.
12. **VRAM paging cliff.** Their log hit 610 MiB free at request start here.
    Reserve ≥ 1024 MiB + `Prefer No Sysmem Fallback`.
13. **Windows commit + pinning startup.** 116 s for 50 GB measured;
    pin-by-need caps it at ~15 s. Fixed pagefile ≥ 16 GB.
14. **Lossy steps may not pass the gate** (HC Q8, dense requant, K8V4,
    SJ-KVaRN, int8 prefill MMA). Each independently reversible and gated.
15. **Speculation may not pay.** P10b measures before P10c–e build.
16. **Unlock stability.** P11c soak; stock-rate fallback automatic.

---

## 19. Gates and benchmark protocol

### 19a. Protocol

- Warm-up discarded, ≥2 measured runs, report **mean and spread**.
- `gdn_recur` is the CPU-clock tell; recalibrate the reject threshold after
  P2c. The `cpu probe` is noise (731–1788 ns within one run) — **do not gate
  on it**.
- Every round: `fnx_vtest --type all` spikes EXACT; `fnx_fwd` RMS and top-20;
  `fnx_infer` greedy ids.
- Kernel tests: non-multiple-of-8 rows, GQA groups 1/2/3/12, contexts crossing
  tile boundaries, every autotuned R, **QSA_ROWS memcmp at T=1..4**,
  **rotation ownership >10,000 exchanges + fault injection**.
- Diagnostics to keep: phase ms; **sub ms incl. conv/silu/alloc**; gemv stage
  ms + groups; **GB/s per dense shape split BIG vs SMALL**; moe cpu traffic +
  GB/s + c/elem; **pinned GiB**; **PCIe GB/s and f**; **cache hit rate**;
  **launches/token**; **swaps/window and rotated bytes avoided**;
  **segment map/free**; KV copy busy %.
- Compare against Strata and llama.cpp on the same IQ3_S files, same machine,
  **tail skip and route prior OFF in both**.

### 19b. The KL yardstick

Fixed set: 5 × 1000 tokens (code, docs, English prose, multilingual, agent
transcript). Teacher-forced through the real verify windows, experts on CPU
(one VRAM slot), no adaptation, no PCIe share, FP16 K/V. Per position record
the next token's logprob and the top-64 distribution. Report top-1 agreement,
mean KL(ref‖test), KL p99, perplexity.

Calibration: Q6_K_XL 94.6% / 0.033 · Q4_K_XL 93.1% / 0.056 · IQ3_S 87.7% /
0.144 · tail-skip 97.3% / 0.0126 · **KVA 0.018–0.020 vs a 0.0013–0.0032 floor**.

**Budget: HC Q8 above 99% top-1 and below KL 0.005 against the current build.**

### 19c. Synthetic acceptance

`fnx_infer --synth-width k --synth-accept L`. Also support a constant
conditional p from a target mean length (solve `p + p² + … + p^k = L−1`).
**Gates P10c–P10e.**

### 19d. GDN decay-horizon probe

`fnx_bench --decay`. Dump `gg[L][h][t] = softplus(alpha + dt) · ssm_a` for a
real 32K prompt, all 36 GDN layers × 48 heads. Compute the cumulative
log-decay `Λ(t,T) = Σ_{s=t+1..T} gg[s]` (gg is negative). Report **H**, the
smallest horizon where `exp(Λ) < 2^−149` (the fp32 subnormal floor), per
layer/head and the max.

Why it matters (§7g): `‖ΔS_t‖ ≤ dec_t · ‖ΔS_{t−1}‖`, so a wrong starting state
converges to the identical fp32 state after H tokens.

- If H is small (< ~16K): the GDN state is **exactly reconstructible from H
  tokens of history**, and it is **self-healing** against a corrupted value.
  Bounds any future prompt approximation's GDN error to zero.
- If H is large (> 100K): neither property is useful; record it and move on.

**This tells us how much of KVA could ever have been made exact. It does not
make KVA lossless — QSA has no decay.**

---

## 20. Windows / machine checklist

- BIOS: XMP DDR4-3600, FCLK 1800 (1:1). **Verify with `fnx_bench --ram`.**
- Ultimate Performance power plan; `HIGH_PRIORITY_CLASS`.
- NVIDIA panel: CUDA – Sysmem Fallback Policy = **Prefer No Sysmem Fallback**;
  Power = Prefer maximum performance.
- Defender exclusion + indexing off for the model folder.
- **Fixed pagefile ≥ 16 GB.** Check commit before pinning.
- Close GPU apps; refuse to start if free VRAM < preset.
- TDR: decode graphs ~25 ms safe; prefill kernels chunked < 100 ms.
- Do **not** enable "Lock pages in memory" expecting large pages (err 1450).
- `cudaDeviceSetLimit(cudaLimitStackSize, 0)` at init: **+67 MB**.
- Arena: `VirtualAlloc` + working-set raise, 4 KB pages, 4 readers. Then
  sliced pin-by-need **after** dense upload. One range per expert tensor.
- Threads: 11 workers on logical 2,4,…,22; host on 0.
- Task Scheduler: Priority = Normal, "Run with highest privileges" (their
  measurement: 0.05 GiB/s load with the defaults vs 1.42 with both).
- Unavailable: monitor on the motherboard (no iGPU on the 5900X).

---

## 21. Source layout

```
src/core/    model_spec · quant_ref · log · config
             expert_arena        (sliced pin-by-need)
             thread_pool         (CCD-pinned, task-granular)
             autotune_profile    (persisted, deterministic)
src/cpu/     vec_dot_avx2        (7 formats, multi-acc, pshufb grid pages)
             iq_grids · conv_simd · scratch_pool
             tokenizer · bpe · unicode (vendored)
src/cuda/    gemv_quant.cu       (dense pool + groups + MoE cache/kernels)
             gpu_mat
   [P3]      expert_segments.cu  (N × cudaMalloc + per-expert ptr table,
                                  fail-closed resize)
             pin_ranker · dma_ring (3 copies/expert) · pcie_tier
             admission.cu        (evict-now / admit-landed / moves ring ptr)
             hc_q8
   [P4]      gemv_rows.cu        (R rows/warp, hoisted 16 B, I2F trick,
                                  merged group kernel)
             gemv_autotune
   [P5]      hc_fused.cu · gdn_prologue.cu · router.cu · section_graphs.cu
   [P6]      qsa_indexer.cu · qsa_topk.cu
             head_alias.cu       (overlay + pinned source)
             chunk_ladder · prefill_scratch
             gemm_prefill        (cuBLASLt OR mma.m16n8k16 + cp.async)
             flash_prefill.cu    (FA2) · prefill_liveness.cpp
   [P9]      hadamard.cu         (WHT256, self-inverse)
             flash_decode.cu     (group-12, stride 257, Q8 direct)
             kv_arena.cu · strip_stage.cu
             flash_sparse.cu · qsa_rows.cu · qsa_topk2.cu
   [P10]     graphs.cu · gdn_recurrent.cu · sampler.cu · handshake.cu
             dev_counters.cu · gemv_il.cu (multi-column q8_1)
src/engine/  forward.cpp · infer_context
   [P7]      state.cpp           (root / tail / spread / rewind-keep)
             ple_io.cpp          (IOCP direct-IO + row LRU)
   [P8]      server.cpp · chat_template.cpp · tool_parse.cpp
   [P10]     spec_ngram.cpp · spec_mtp.cpp
apps/        fnx_fwd · fnx_infer (+ --synth-width / --synth-accept)
             fnx_vtest · fnx_meta · fnx_pack
             fnx_bench (--gemv --rows --ram --gemm --decay --qsa-rows)
             fnx_quality (KL yardstick)
```

Vendored MIT with attribution: ggml block structs + grid tables, scalar
reference dequant, llama.cpp `unicode.cpp/.h`. **Everything on the hot path
hand-written. No Python at build time or run time.**

Build: nvcc `-arch=sm_86 -O3 -use_fast_math -std=c++20 -lineinfo
-Xptxas=-v,-O3`; MSVC `/std:c++20 /O2 /arch:AVX2 /GL /fp:fast`
(parity/reference `/fp:precise`), `/LTCG`, `/STACK:8388608`.

---

## 22. Documents received / still needed

**Received and mined.**
Strata: `Engine_DETAILS` · `HOW_IT_WORKS` · `QUANTS` · `SETTINGS` ·
`Paper.pdf` · `KVA` · `QSAROWS` · `EXCHANGE_ROTATION` · `VRAM_ELASTIC` ·
`BATCHED_DMA` · `DISJOINT_EXPERT_CACHE` · `MMVQ_IL_TABLE` ·
`PREFILL_HEAD_ALIAS` · `PROMPT_CACHE_TAIL` · `strata-iq3_s.json` ·
`strata_log.txt`.
Other: `Tiny_infer.pdf` · `llamAmpere_speculative` ·
`llamAmpere_KV-cache-quantization` · `llamAmpere_kv-stream` ·
`Flash_Attention.pdf`.
Ours: `forward.cpp` (5 revisions) · `gemv_quant.cu/.cuh` (4 revisions) ·
`vec_dot_avx2.cpp` · `model_spec.cpp/.h` · `quant_ref.cpp` ·
`expert_arena.h` · `main.cpp` (vtest) · ~60 infer/fwd/vtest logs.

**Nothing further is needed to execute P1 → P9.**

**Needed only if a deferred item is revived:**
- **DFlash2 pack details** (P10e): layer count, hidden width, trained block
  size, confidence-head presence, selector table layout.
- Per-phase source, on request:
  - P3: the pin-by-need ranker; the PCIe ring's DMA issue path;
    `ADAPT_FETCH` admission; `exchange_storage_test.cpp` and
    `file_expert_source_test.cpp --rotation-gpu`.
  - P4: TinyInfer's R-rows kernel + autotuner; Strata's `B6_MMVQ_ROWS` and
    `native_mmvq_il`; ggml's AVX2 IQ3_XXS grid lookup (to beat).
  - P5/P10a: `nv_defaults.hpp`, verify-window capture, device pos/n_kv plumbing.
  - P6: the fused grouped prompt kernel; `--prefill-head-alias`;
    `ngram-mod` hasher.
  - P9: `qsa_select.cu`'s `block_scores_rows_kernel<NQ>` (the scatter);
    `qsa_two_pass.hpp` (the bound and re-score rule); `qsa_rows_bench`;
    strip staging; `SJ_FILL`.
  - P10e: `spec-draft-vocab-map` d2t construction + `atxr_24576_h2048.txt`;
    the adaptive-depth hysteresis controller.