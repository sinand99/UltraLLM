# MAIN_PLAN.md — fnx: Qwen3.8-Flash-Next engine for OMP
# v5: + Strata paper, KVA, QSA_ROWS, EXCHANGE_ROTATION, VRAM_ELASTIC
# Supersedes plan1.md, plan2_updated.md, MAIN_PLAN.md v3/v4
# Last updated: 2026-11-23

GOAL: exceed Strata's decode AND prefill on this exact box, losslessly.
Every claim is VERIFIED (measured here), DERIVED (from our own logs),
VENDOR-MEASURED (their hardware, labelled), or ESTIMATE.

---

## 0. Corrections carried forward — read this before trusting any number

1. **"24.7 GB/s is this machine's expert bandwidth" — WRONG.** It is our
   kernel's achieved rate, not a hardware ceiling.
2. **"Decode floor is a sum; CPU and GPU cannot overlap" — TOO BROAD.**
   CPU-computed and PCIe-streamed experts DO overlap.
3. **"cudaHostRegister is catastrophic" — MIS-ATTRIBUTED.** The 22:45 log
   shows `resident=0.00 GB, fallback=33816`: dense VRAM allocation failed
   AFTER pinning. Sliced pinning with a reserve, ordered after dense
   upload, is a PREREQUISITE (P4c).
4. **"The whole-step graph gets dense from 27 to 8-11 ms" — WRONG.** Dense
   kernel time is ~17-19 ms for 3.49 GB = 184-205 GB/s = ~34% of the
   608 GB/s peak. The graph removes only h2d+launch+sync ~= 8 ms.
5. **Speculation window guidance was workload-conflated.** MTP on prose
   wants 2-4; ngram on copy-heavy wants 24-64.
6. **NEW — "Strata's CPU hits 94-100% of RAM, so we have 2x headroom" —
   WRONG FOR OUR FORMAT.** That table (`kq_cpu_bench`, Strata_QUANTS.md)
   measures **K-quants only** (Q4_K/Q5_1, Q5_K/Q8_0, Q6_K/Q8_0, Q8_0/Q8_0)
   — the Unsloth UD files. Our pack is **i-quants**. Strata-Paper Table 5
   and Finding 7 give the format-specific truth:
   > The i-quants are limited by CPU arithmetic, not by RAM... both
   > ggml's AVX2 kernels and our AVX-512 ones run at about 5 GB/s per
   > core, 23-26 GB/s on six cores.
   Their IQ3_XXS: **24 GB/s on 6 AVX-512 cores with DDR5-5200**.
   Ours: **24.7 GB/s on 11 AVX2 cores with DDR4-3600** = 2.25 GB/s/core.
   Vector-width-normalised: 2.5 (theirs) vs 2.25 (ours) = **~90% of their
   per-core efficiency already**. The multi-accumulator rewrite is worth
   15-25%, NOT 2x. The limit is codebook-lookup + sign-handling
   instruction count, which accumulators do not fix.
7. **NEW — small dense kernels are LATENCY-bound, even in Strata.**
   Their window breakdown: HC 0.67 GB = 1.0 ms bound / **4.0 measured**;
   router+shared 0.5 GB = 0.8 bound / **3.7 measured**; head 1.05 bound /
   1.26 measured (83%). "Decode runs at ~35-40% of that bound for every
   file... the rest is the per-window latency of the small kernels."
   => **HC Q8's value is the 593 MB of VRAM it frees, not the bytes it
   saves. The graph is what fixes HC.**
8. **NEW — prefill is NOT transfer-bound.** DERIVED: at ubatch 8192 a
   chunk needs 50 GB in the ~12 s of compute => 4.2 GB/s against 25
   available, 6x overprovisioned. Their Finding 11 agrees: "bound by
   per-expert kernel launches and half-precision dequantization, using
   only about 7 GB/s of the 26 GB/s PCIe link." Priority is fused
   grouped GEMM -> MMA efficiency -> unlock.

**Consequence of 6:** because the i-quant CPU is arithmetic-bound it
leaves RAM bandwidth free, so DMA and CPU compute are INDEPENDENT
resources. The optimal PCIe fraction rises to ~0.51 and the gain to
-11.9 ms. **P4c is now the largest MoE lever, ahead of P4b's kernels.**
Strata Finding 9 confirms 0.55 for i-quants vs 0.20 for Q2_0.

Retired targets: 38 t/s ceiling, 60-75 t/s (v2), the 2x CPU claim (v4).

---

## 1. Scope and constraints

| Item | Value |
|---|---|
| Model | Qwen3.8-Flash-Next, 125B total / ~6B active, 48 layers, 512 experts (top-10 + 1 shared) |
| Pack | GSQ-RCO IQ3_S, shard1 54.8 GB (1223 tensors), shard2 Q8_0 n-gram 54.4 GB |
| CPU | Ryzen 9 5900X, 12C/24T, 2 CCDs x 6 cores x 32 MB L3, AVX2, no AVX-512, no VNNI, **no iGPU** |
| RAM | 64 GB DDR4 dual-channel (XMP 3600 / FCLK 1800 target — VERIFY by probe) |
| GPU | RTX 3070 Ti 8 GB, sm_86 GA104, **48 SMs**, GDDR6X **608 GB/s peak**, WDDM, **drives the display** |
| OS / toolchain | Windows, VS2026 + CUDA 13.4, C++20, no CMake / WSL / Docker |
| Runtime deps | CUDA runtime + Win32 only. No cuBLAS/cuDNN/ggml/TensorRT/Python |
| Context | 262,144 |
| Quality floor | No quality sacrifice. Q8_0 K minimum, FP32 accumulation, EXACT routing |
| Client | OMP (OpenAI Chat Completions + Anthropic Messages, SSE, tools, thinking budget) |

Out of scope: multi-user batching, training/LoRA, quantization tooling,
GGUF writing, Jinja engine, non-sm_86 targets, Linux.

Unavailable free wins (documented so we do not chase them): monitor on
the motherboard output (5900X has no iGPU), Linux's lower per-launch
driver overhead (we pay WDDM's ~5.8 us/call vs Linux ~2 us).

---

## 2. Verified model facts

- hidden 2560, layers 48, vocab 248,320, ctx_train 262,144
- 12 x (3x GDN -> MoE, 1x QSA -> MoE); QSA at L3,7,...,47. **L47 is QSA.**
- GDN: 16 QK heads x 128, 48 V heads x 128, conv k=4, state 128x128/V-head F32
  qkv width 10240 (2048 q + 2048 k + 6144 v), inner 6144, dt_rank 48
- QSA: **24 Q / 2 KV heads x 256 dim => GQA group 12**, partial RoPE 64
  (theta 1e7), per-head Q/K RMSNorm, sigmoid output gate
  Indexer: 4 Q heads x 128, 1 shared K head, top_k 2048
- MoE: 512 experts, top-10 softmax + renormalize, SwiGLU FE=640; shared 640
- HC: 4 streams (W=10240), low-rank 320
- PLE: layer 1 only, ngram 3, 16 heads x 160 = 2560, conv k=4 dilation 3
- Formats (13): F32x292 F16x1 BF16x484 Q8_0x1 Q4_Kx47 Q5_Kx35 Q6_Kx129
  IQ3_XXSx34 IQ4_NLx86 IQ3_Sx20 IQ2_Sx40 IQ4_XSx45 Q2_0x9
- Routed gate/up: IQ2_S x20 layers, IQ3_XXS x17, IQ3_S x10, IQ4_XS x1
- Routed down: IQ4_NL x39, Q2_0 x9
- **Average expert = 2.0465 MB — MEASURED** (982.3 MB / 480 slots)

### 2b. Expert size classes — DERIVED, cross-checked against Strata

| gate/up | down | g+u bytes | down bytes | total |
|---|---|---|---|---|
| IQ2_S | Q2_0 | 1,049,600 | 460,800 | **1,510,400** |
| IQ3_XXS | Q2_0 | 1,254,400 | 460,800 | 1,715,200 |
| IQ3_S | Q2_0 | 1,408,000 | 460,800 | 1,868,800 |
| IQ2_S | IQ4_NL | 1,049,600 | 921,600 | 1,971,200 |
| IQ3_XXS | IQ4_NL | 1,254,400 | 921,600 | 2,176,000 |
| IQ3_S | IQ4_NL | 1,408,000 | 921,600 | 2,329,600 |
| IQ4_XS | IQ4_NL | 1,740,800 | 921,600 | **2,662,400** |

**7 distinct sizes, 1,510,400 to 2,662,400 B — exactly matches
EXCHANGE_ROTATION.md's "Swift 1.5 IQ3_S has seven sizes (1,510,400 to
2,662,400 bytes)".** Sum of distinct sizes = 14.24 MB. Used to budget
exchange-rotation spares (§6f.3).

### 2c. Per-token dense VRAM traffic (derived from tensor shapes)

| Block | MB/token | share | bound class |
|---|---|---|---|
| output.weight Q6_K | 521 | 13% | bandwidth (83% in Strata) |
| 36 GDN (qkv + gate + ssm_out + alpha/beta) | 1573 | 39% | bandwidth |
| 12 QSA (q + k + v + output) | 332 | 8% | bandwidth |
| **HC: 96 x (down 6.55 + up 6.55 + inject 0.08) BF16** | **1265** | **31%** | **LATENCY** |
| 48 routers BF16 | 126 | 3% | **LATENCY** |
| 48 shared experts | 130 | 3% | **LATENCY** |
| PLE key/value | 65 | 2% | latency |
| **total** | **~4012** | | matches 4.11 GB resident |

Dense rows/token ~2,356,608 (head 248,320). D2H ~9.4 MB/token.
~480 small launches/token (288 HC + 48 router + 144 shexp) at ~5.8 us
fixed cost = 2.8 ms of pure submit overhead before any kernel latency.

---

## 3. Measured and derived machine facts

### 3a. Ours

| Quantity | Value | Source |
|---|---|---|
| Expert bytes per routed slot | 2.0465 MB | measured |
| CPU expert bandwidth | **24.7 GB/s = 2.25 GB/s/core** | 982.3 MB / 39.7 ms, 11 threads |
| **Dense GEMV bandwidth** | **184-205 GB/s = ~34% of peak** | DERIVED §3d |
| Output head bandwidth | ~326 GB/s = 54% of peak | 521 MB / 1.6 ms |
| Dense resident | 4.11 GB, 641 tensors | measured |
| Dense stages | h2d 3.7, launch 4.1, d2h 20.3, sync 0.2 ms | measured |
| Dense fixed per-call overhead | ~5.8 us | isolated by coalescing D2H |
| MoE GPU submit+finish | ~1.9 ms/token (48 x 40 us) | rest 2.11 ON vs 0.2 OFF |
| GDN recurrence | 4.7-4.9 ms/token | CPU-clock tell |
| Expert cache | 1062 / 2.15 GB / **43% slot hit** | measured |
| Arena load | 3.3-3.6 GB/s, 4 readers, 14-15 s | measured |
| Arena pinning cost | **~116 s for 50 GB** | 22:45 log |
| Large pages | REFUSED (err 1450) | both engines, this box |
| Decode wall (8-step mean, 22:30) | **69.6 ms = 14.4 t/s** | dense 26.9 moe 26.2 gdn 4.8 head 1.6, gap ~10 |

### 3b. Strata on THIS box (strata_log.txt)

496 native projections 2656.38 MiB; HC Q8_0 0.62 GiB; head Q5_K 521472000 B;
expert cache **911 slots / 1.76 GiB / 39.9% hit**; PCIe 698 of 3840 = 18.2%;
CPU-computed 236 slots/token = 483 MB; 742 MiB free loaded, **610 at request
start**; 11 workers on logical 2..22, host on 0; 36 tasks/phase; 46 slices
pinned (44 GiB), whole-arena register FAILED; verify widths 1,2,3,4,5,6,12 =
109.5 MiB, capture 9.4-18.1 ms; warm-up 1:32 2:35 3:35 4:35 5:37 6:41 12:86 ms;
prefill 53 tok 933 ms = 56.8 t/s; decode 8 tok 213 ms = 37.6 t/s.

### 3c. Strata-Paper Table 5 — THE calibration table (RTX 5070 12 GB,
### Ryzen 5 7600 6C AVX-512, 64 GB DDR5-5200 EXPO off, 4K, one verify window)

| Model | round ms | GPU | CPU experts | draft | other | tok/round | hit | **CPU GB/s** |
|---|---|---|---|---|---|---|---|---|
| Q2_0 | 34.3 | 14.6 | 13.4 | 2.0 | 4.3 | 3.23 | 0.72 | **41** |
| IQ2_XS | 42.0 | 14.7 | 21.1 | 2.2 | 4.0 | 3.28 | 0.78 | **20** |
| IQ3_XXS | 49.4 | 15.3 | 27.1 | 2.1 | 4.9 | 3.24 | 0.71 | **24** |

Their measured bandwidths: VRAM 672 GB/s, PCIe 4.0 x16 ~26 GB/s,
RAM 41-52 GB/s concurrent (52 alone). Q2_0 byte census: experts 34.0 GB
stored / **0.66 GB read per token**; mixers+routers+shared 1.8 GB;
**HC 1.3 GB**; head 0.44 GB; GPU-resident ~3.5 GB.

**Per-core normalisation (the key comparison):**
theirs 5 GB/s/core @ 512-bit; ours 2.25 GB/s/core @ 256-bit
=> 2.5 vs 2.25 width-normalised => **we are at ~90% of their efficiency.**

### 3d. DERIVATION — dense GEMV bandwidth

```
22:30 step 0: dense phase 26.9 ms
gemv stages: h2d 3.68 launch 4.08 d2h 20.28 sync 0.21 (sum 28.25)
gemv stages include the head; dense phase does not. Head ~1.6 ms.
=> dense-only stages ~26.65, matches dense phase 26.9  [consistency check]
dense d2h ~= 20.28 - 1.58 = 18.70 ms
D2H payload (2,356,608 - 248,320) rows x 4 B = 8.43 MB, pageable
=> dense KERNEL time ~= 17-19 ms for 3.49 GB => 194 GB/s (184-205)
peak 608 => 32-34%
```
Reference points: TinyInfer 77% of 168; Strata's big Q8_0 projections
394 GB/s = 61% of 644; their HC 168 GB/s = 26%; their router+shared
135 GB/s = 21%; their head 83%. **Target 400 GB/s (66%) on the BIG
matrices; the SMALL ones stay latency-bound until the graph.**

### 3e. Other vendor-measured facts (labelled, their hardware)

- **Finding 7:** i-quants ~5 GB/s/core, 23-26 GB/s on 6 cores. Multi-token
  decode helps 2.0-2.4x at three tokens, but most experts serve one token.
  ggml has **no SIMD Q2_0 kernel on x86 at all**; their IQ files' Q2_0 down
  needed their own (7x faster than scalar).
- **Finding 9:** i-quants take **55%** of misses over PCIe (IQ2_XS 70->78,
  IQ3_XXS 56->65 t/s); Q2_0 keeps **20%** because its CPU already saturates
  RAM. Issued as DMA from the CPU thread the moment it plans the layer,
  NOT as a copy kernel (a copy kernel sat on the GPU critical path and
  >20% of misses made decoding slower).
- **Finding 10:** evict at once, admit only when the copy lands:
  Q2_0 4K **91.7 -> 94.4 t/s**.
- **Figure 3:** profile-filled cache at ~4500 slots gives 0.50 hit;
  adaptive swapping raises it to **0.72 (+22 pp)**.
- **Finding 5 (REJECTION):** splitting a window into two token groups to
  overlap CPU/GPU is exact but **7% slower** (85.8 vs 91.8 t/s) — dense
  read twice, fewer shared experts per group.
- **Finding 8:** byte-sized slots fit 3,556 experts vs 2,673 slot-sized,
  **+13% decode at 1K**. We already do byte sizing.
- **Finding 11:** prompt speed flat with context; bound by per-expert
  launches + FP16 dequant; **only ~7 GB/s of the 26 GB/s link used**.
- **Finding 13:** page-locking 34-43 GB as one range fails on Windows;
  per-layer ranges + working-set lock work, and **a PCIe read of a missed
  expert must never span two ranges**.
- **FS_SLOTS (REJECTION):** foresight swap slots — "the smaller cache cost
  more than the slots returned in every box measured."
- **EXCHANGE_ROTATION:** RTX 5090 + 13700K, Swift IQ3_S 128K, 31.4 GiB
  pinned (~10,800 of 24,576 in VRAM, 44%): forced tokens 163.4 -> 187.4;
  23 agent turns 147.8->175.2, 159.2->184.9, 158.4->172.8, **faster on
  23/23**. ~30 swaps/window, copy path moved ~50 MiB RAM/window on the
  decode thread; with async the thread still lost ~1 ms/window; rotated
  the tier's part is **0.06 ms**. Second box (RTX PRO 6000, Q2_0, 12,000
  slots): 104.90 -> 113.44 (+8.1%), 3,802 exchanges, 5.26 GB avoided,
  **1,024 identical output IDs**. Spares: 7 sizes x 80 swaps = **1.06 GiB**
  page-locked (1.26 with async) vs 0.20/0.40 for the copy path.
- **QSA_ROWS:** 131K, RTX 2080 Ti multi 47.2/56.9/78.2/101.2 us (T=1..4,
  +18.0/row) -> rows 36.2/38.0/49.2/54.6 (**+6.1/row**). RTX 3060
  73.4/109.4/151.9/193.5 (+40/row) -> 63.3/75.5/98.0/130.2 (+22.3/row).
  Registers 44/63/78/94, no stack; T=4 on 3060 = 94 regs = 2 CTAs/SM.
  End-to-end +3.2% / +0.1%. **Bit-exact** (`qsa_rows_bench --rows` memcmp).
- **VRAM_ELASTIC:** RTX 5070 Q2_0 decode 44 -> 33 t/s with 4.3 GiB given
  back; the call took 78 ms. Elastic *encoder*: reader-on-card 8079 slots
  / 99.7-102.9 t/s vs on-demand-shrinking-cache 8766 slots / 96.8-99.8,
  **median ratio 0.978, slower in 4 of 5 pairs** — not the default.
- **KVA:** split 24 agents **0/10**, extraction 556 vs 585 facts, dropped
  records, invented row. Split 36 agents 6/10 (exact 4 and 7), extraction
  585/606 = exact's 585, prompt +11% @14K / +18% @30K. First-token KL
  **0.018 @5.6K / 0.020 @30K** against a 0.0013-0.0032 control floor.
  Residual error 0.357-0.451. **QSA-only approximation: 0.153 error at
  1.08x; GDN-only: 0.339 at 1.18x.** Rank-256 linear projector worse than
  identity, never below 0.80 relative error.
- **Strata_QUANTS window breakdown (UD-Q4_K_XL):** dense Q8_0 2.84 GB
  4.4 bound / 7.2 measured; **HC 0.67 GB 1.0 bound / 4.0 measured**;
  **router+shared 0.5 GB 0.8 bound / 3.7 measured**; head 1.05 / 1.26;
  VRAM experts ~70%; CPU pool 84-97% of RAM (K-quants).
- **TinyInfer:** 77% of 168 GB/s; R autotune picked R=2 down, R=1 most;
  GQA tiled 3.6x @2048 but WORSE at 128 ctx and for group=1.
- **llamAmpere:** streamed KV F16 fallback **8.7x slower at 39K**,
  O(n^1.7); draft compute **0.8 MiB/row** on Flash-Next; SJ-KVaRN 4/4
  pinned body 1,617 MiB @262K, +626 MiB to the expert allocator;
  stack-limit 0 saves 112 MiB on 84 SMs.

---

## 4. Memory map — 262K preset

**VRAM (8 GB, ~7.4 usable):**

| Component | GB | Status |
|---|---|---|
| Dense weights, native format | 4.11 -> **3.52** after HC Q8 | DONE / P5 |
| GDN F32 states + conv + PLE history | 0.118 | host today -> VRAM in P5 |
| Indexer pools FP16, full 262K | 0.201 | NOT BUILT |
| KV resident tail (4096 x 12 x 1088 B) | 0.054 | NOT BUILT |
| Workspace + one graph per verify width + DMA ring | 0.40 | partial |
| **Expert cache (SEGMENTED, remainder, reserve >= 1024 MiB)** | **2.15 -> ~2.66** | 1062 -> ~1300 |

Free VRAM to reclaim: `cudaDeviceSetLimit(cudaLimitStackSize, 0)` at init
(1024 B x 1536 x 48 SM = 75.5 MB reserved, regrows to actual) => **+67 MB**;
shared scratch pool between trunk and draft; in-place output transform
where there is no split-K.

**Prefill loan (P8, via segments):** shrink the cache to ~0.3 GB, add the
head's 0.52 GB via alias => ring up to ~3.3 GB => **ubatch ~16384**.
Restore the full cache before decode. Ring sizing rule from their log:
ring_slots ~= chunk/10 (2048->199, 8192->776).

**RAM (64 GB):**

| Component | GB |
|---|---|
| Routed experts, 4 KB pages, working-set raised | 50.3 |
| — of which **sliced-pinned by need** | **~6** (P4c) |
| **Exchange-rotation spares (7 sizes x 64 swaps)** | **0.91** |
| Full Q8_0 KV + Hadamard, 262K | 3.42 |
| PLE row cache (raw 170 B Q8 blocks) | 1.5 |
| Vision Q8 weights | 0.6 |
| Session checkpoints | 0.3 |
| Prefill staging ring (pinned, borrowed) | 1.6 |
| Engine + IO + HTTP | 0.5 |
| Windows minimal | ~4 |
| **Total** | **~63.1** |

Tight. If the probe shows RAM pressure, drop the PLE cache to 1.0 GB.
Windows commit: every WDDM cudaMalloc and every pinned byte is charged.
Fixed pagefile >= 16 GB. Check commit BEFORE pinning.

Disk: ~165 GB. Keep >= 200 GB free.

---

## 5. Architecture

```
                    +---------------- RTX 3070 Ti (sm_86) ----------------+
 token -> embed -> [HC mix -> GDN/QSA -> HC combine -> HC mix -> router]  |
   x48 layers, ONE graph per verify width, device-side pos/n_kv counters  |
                    |                                            v        |
                    |                     resident expert batch (fused)   |
   CPU pool (11) <--+-- spin-flag handshake -->            |              |
   AVX2 fused rows, TASK-granular (3/thread)               |              |
                    +-- PCIe miss stream (f~0.51) ---------+              |
                        pinned-by-need ring, 3 copies/expert              |
 Expert cache: SEGMENTED (cudaMalloc x N) + per-expert pointer table      |
 PLE: IOCP direct-IO row cache <-- NVMe Q8 shard 2
 Prefix cache: KV + pools + GDN + conv + PLE + token window, async ckpt
 Speculation: ngram (24-64) on copy-heavy, MTP/DFlash (2-4) on prose
```

**Core decisions:**
- Three tiers: VRAM dense + hot-expert cache; RAM all 24,576; NVMe n-gram.
- **Task-granular** CPU parallelism (3 tasks/thread) inside row-granular
  phases A/B.
- Weights stay in on-disk quant format in VRAM; dequant fused into GEMV.
- FP64 accumulation in CPU `dot()`. FP32 on GPU.
- Deterministic reduction over router slots; deterministic kernel-variant
  selection (measure once at load, persist).
- **EXACT routing, always.** No tail skip, no route prior, no mb-MTP, no KVA.
- **Streamed attention reads quantized KV directly. Never F16-expand.**
- **One expert tensor = one pinned range. A DMA never spans two ranges.**

---

## 6. Kernel inventory

### Built and validated
`gemv_quant` Q6_K/BF16/Q4_K/IQ4_XS/Q5_K/Q8_0/IQ4_NL; `native_gemv_group`;
`moe_gu_swiglu_kernel` (IQ3_XXS/IQ2_S/IQ3_S); `moe_down_kernel`
(IQ4_NL/Q2_0); `moe_gu_batch_submit/finish` (async, pinned); CPU
`vec_dot_fused` x7; GDN recurrence + conv; QSA dense attention; HC
mix/combine; PLE hash/gather/conv; GPU output head.

### Not built

| Kernel | Phase | Why |
|---|---|---|
| **Sliced pin-by-need + PCIe miss ring (f~0.51)** | **P4c** | **-11.9 ms, top MoE lever** |
| **Adaptive admission + evict-now/admit-on-landing** | **P4c** | **+22 pp hit => -3.4 ms** |
| **Segmented cache + per-expert pointer table** | **P4c** | enables rotation + prefill loan |
| **Exchange rotation (7 size classes)** | **P4c** | removes 131 MB/window host memcpy |
| R-rows GEMV autotune + 16B loads + I2F trick | P4b | big matrices 34% -> 66% |
| Multi-accumulator CPU rows + prefetch | P4b | 15-25%, NOT 2x (see §0.6) |
| Vectorized i-quant grid lookup (pshufb pages) | P4b | the real i-quant lever |
| Vectorized GDN inner loop; transposed conv | P4b | -2.8 / -3 ms |
| Merged group kernel (1 launch, blockIdx.y) | P4b | N launches -> 1 |
| **Whole-step graph + device HC/GDN/router/sampler** | P5 | fixes the LATENCY-bound small kernels |
| HC Q8_0 requant + GEMV | P5 | +593 MB VRAM (not bandwidth) |
| FA-decode: group-12 tile, Q8 direct, padded stride | P3b | 3.6x attention; enables Q8 KV |
| Q8_0 KV + Hadamard WHT256 | P3b | FP32 KV is 12.9 GB @262K |
| **Fused grouped prefill GEMM (int8 MMA option)** | P8 | prefill is LAUNCH-bound |
| FA-prefill FA2 tiled mma + cp.async | P8 | |
| QSA indexer + **QSA_ROWS 6-shuffle scatter** + exact top-2048 | P9 | +18 -> +6 us/row |
| Block-major sparse FA-prefill | P9 | never materialize masks |
| PLE IOCP direct-IO + row LRU | P6 | |
| Device sampler; spin-flag handshake | P5 | |
| Synthetic-acceptance harness | P8a | measure speculation first |
| **Prefill liveness analysis** | P8 | ~2% provably dead code |
| **GDN decay-horizon probe** | P4a | bounds any future approximation |

---

## 6b. Strata-derived optimizations (core)

### 6b.1 PCIe miss-streaming at f ~= 0.51 — P4c, -11.9 ms, EXACT
Because the i-quant CPU is **arithmetic**-bound it leaves RAM bandwidth
free, so DMA and CPU compute are independent:
```
274 misses/token x 2.0465 MB (1062 cache, 43% hit)
CPU  274(1-f)*2.0465/24 GB/s   (arithmetic-bound)
PCIe 274f*2.0465/25 GB/s       (independent)
equal at f = 25/49 = 0.51 -> both 11.5 ms  (CPU-only 23.4 ms)
```
Strata Finding 9 measured **0.55 for i-quants**, 0.20 for Q2_0. Autotune
from measured rates; their rule `L/(L+kR)` with k 1.85 at 30 GB/s falling
to 0.8 at 12 GB/s.
**Issue as DMA copies from the CPU thread the moment it plans the layer,
NOT as a copy kernel** — a copy kernel sat on the GPU critical path and
>20% of misses made decoding slower (their Finding 9).
GPU computes cached experts first, streamed ones when they land.
**3 copies per expert (gate/up/down), never one spanning ranges.**

### 6b.2 Adaptive admission — P4c, +22 pp hit rate, EXACT
Their Figure 3: profile-filled cache 0.50 -> **0.72** with adaptive
swapping. Our 43% at 1062 slots matches their curve; adaptive should take
us to ~58-60%. Misses 274 -> ~200 => split time 11.5 -> 8.5 ms.
`ADAPT_FETCH=2` policy: admit a streamed miss routed >= 1.00 times and
0.50 more than the least-routed resident expert the window did not route.
Start every 4 windows / 64 swaps / decay 0.97; their config is every
window / 160. Apply 2 windows late (`ADAPT_LAG=2`, sm_86 default).

### 6b.3 Evict immediately, admit only when the copy lands — P4c, +3%, EXACT
Their Finding 10: the cache used to copy up to 96 experts (130-200 MB)
between rounds and the next round waited. Evicting at once and admitting
on landing: Q2_0 4K **91.7 -> 94.4 t/s**. Combine with ADAPT_LAG.

### 6b.4 HC BF16 -> Q8_0 — P5, +593 MB VRAM (NOT a bandwidth win)
HC is 1265 MB/token but **latency-bound** (§0.7): their HC reads 0.67 GB
with a 1.0 ms bound in 4.0 ms. Halving bytes saves ~0.3 ms, not 1.3.
**The real value: 593 MB freed => ~290 more experts => +7 pp hit =>
~35 fewer CPU slots => -3 ms.** Rounding change; gate with the KL yardstick.

### 6b.5 Whole-step graph, device counters — P5, EXACT
Per-width graphs (theirs: 1,2,3,4,5,6,12; 109.5 MiB; 9-18 ms capture),
NOT per-n_kv. `pos`/`n_kv` in device memory. **This is the fix for the
~480 small launches/token and the latency-bound HC/router/shared path.**
Our edge: everything inside ONE graph per width with a spin-flag
handshake; 4 bytes back per token.

### 6b.6 Vectorize GDN inner loop — P4b, -2.8 ms
`for i in 0..128: nv = dec*r[i] + k[i]*dj; r[i]=nv; acc += nv*q[i];`
Scalar, serial fp64 acc 128 deep => 512 cycles per (j,h,t). 4 fp64
accumulators + one hsum. Order change -> re-baseline.

### 6b.7 Transpose GDN/PLE conv — P4b, -3 ms, EXACT
`for c: for t: for k:` => 4 loads/channel with 40 KB stride between taps.
t outer, c inner, 8-wide over c, taps in registers. Bit-exact.

### 6b.8 Sliced pinning by need — P4c prerequisite, EXACT
See §6c.1. **One expert tensor per range; a DMA never spans two.**

### 6b.9 Two-pass exact top-k — P9, EXACT SELECTION
Single-pass TF32 with a per-block error bound; re-score in 3xTF32 only
where the bound reaches the query's cut-off. +5.2% @256K on a 3090.
Copy their `SELECT_TWO_PASS_CHECK=1` diagnostic (assert zero differing ids).

### 6b.10 Async checkpoint / park — P6, EXACT
Card-to-card into a VRAM stage, host copy on a background thread; gather
37 small D2H into one. Their figures: checkpoint 104->34 ms, restore
114->28, park 212->64.

### 6b.11 Prefill VRAM borrowing — P8, EXACT
`PF_GROUP_SCRATCH` (one expert group's rows), `PF_HC_REGION` (HC scratch
shares the attention/MoE region), `--prefill-head-alias` (head's 521 MB
holds prompt buffers, "for 8 GB cards"). Freed 0.3-0.5 GiB for them.
Combined with segmented-cache lending => ubatch ~16384 (§4).

### 6b.12 Other sm_86 defaults worth copying
`SIDE_MIXER=2`, `ATTN_DAILY=1`, `QSA_ROWS=1` (§6h), `GR_UP75`/`HC_UPMIX`
(fuse up-GEMV + sigmoid gate + stream mean), `GU_SWIGLU` (done),
`B6_MMVQ_ROWS` (activation-fragment reuse across rows),
`PROMPT_ATTN_IMMA` (int8-KV prompt attention, rounding level),
`PLE_COMPACT`+`PLE_COPY_STREAM`+`EMBED_VRAM`+`DEQUANT_SIDE` (all bitwise,
+2.2-2.6% prompt for the four).

### 6b.13 Not applicable
AVX-512/VNNI (Zen3 has neither); `PF_FUSED` defaults only on sm_120 with
>=80 SMs (we have 48 on sm_86); `GDN_CHUNKED`/`GDN_TC` need 122 KB smem and
128+ SMs; Intel/AMD/Metal; monitor on motherboard (no iGPU); Linux launch
overhead.

---

## 6c. TinyInfer-derived optimizations

### 6c.1 Pin by need, not pin everything — P4c, EXACT
Their 44 GiB pin works on this box but our log shows **116 s for 50 GB**.
The PCIe tier only streams the hot MISS set: with ~1300 resident and
profile-ranked, the next ~2900 cover ~99% of streamed misses.
```
pin ~6 GB (~2900 profile-ranked non-resident experts) -> +15 s startup
misses outside the pinned set -> CPU (no DMA attempt)
```
Order (mandatory):
1. upload dense weights, **verify resident > 0**
2. size the segmented cache with >= 1024 MiB reserve
3. check Windows commit (pagefile >= 16 GB fixed)
4. pin slices ranked by profile, holding 640 MiB then 160 MiB back
5. on slice failure: stop pinning, report, continue smaller — never
   continue with a failed dense path
**Each expert tensor is its own range. An expert's gate/up/down are 3
ranges, so 3 DMA copies. Never one copy spanning ranges (Finding 13).**

### 6c.2 R rows per warp, autotuned — P4b, EXACT
Our GEMV is at 34% of peak. Their fix: down 54->79%, Llama-2-7B down
45->81%, Q 63->82%. A lane issues R independent loads per step; staged x
shared across 8xR rows. **Autotune R in {1,2,4} per shape at load** (~20
shapes, few ms). Their choices were counter-intuitive (R=2 down, R=1 most).
Per-row accumulation order unchanged => bit-exact. Also unroll the `b`
loop by 2-4. **Applies to the BIG matrices; the small ones are
latency-bound and need the graph (§0.7).**

### 6c.3 16-byte loads, bit-exact route — P4b
(a) NOT exact: `uchar4` at `lane*4` permutes the shuffle-reduction tree.
(b) **EXACT (do first):** stage the block header into shared with `uint4`
    (128 B of ql = 8 lanes x 16 B), then read from shared with the existing
    per-lane byte pattern. Global loads become 16 B/lane; the reduction
    order is untouched.

### 6c.4 Exponent-trick int->float — P4b, EXACT
I2F is quarter-rate on Ampere. For q6 in [0,63] wanting q6-32:
`f = bitcast(0x4B000000u|q6) - 8388640.0f` (LOP3+FADD), then
`w = dsc*f - dsc32` (one FMA). 2 ops replace I2F+SUB+MUL+MUL.
Applies to Q4_K/Q5_K/Q6_K. NOT to IQ4_NL/IQ4_XS (non-uniform grid).

### 6c.5 Merge grouped tensors into ONE kernel — P4b, EXACT
`blockIdx.y` selects the tensor; format uniform per block => no
divergence. Merges GDN qkv+gate (same format), QSA k+v, HC down+inject
(320+4 — the 4-row inject wastes half a block and a whole launch),
router+shexp, PLE key+value. ~641 launches -> ~193.

### 6c.6 GQA tiled attention — P3b, 3.6x theirs, order change
Our group is **12**. Block copies a K/V tile into shared ONCE; each warp
one query head; each lane scores one timestep; 2 warp reductions per tile
instead of 12. **Worse at 128 ctx (8.0->12.6 us) and for group=1
(219->269)** — keep the simple path for short context, guard on group>1.
See §6e for the bank-conflict trap and Q8 tile sizing.

### 6c.7 Correctness harness additions
Non-multiple-of-8 row counts (333x11008 class), GQA groups 1/2/3/12,
contexts crossing tile boundaries, every autotuned R value.

---

## 6d. llamAmpere-derived optimizations

### 6d.1 Synthetic acceptance benchmarking — P8a, DO FIRST, ~50 lines
`--spec-synth-rates P0,P1,...` / `--spec-synth-len L` replace verification
with synthetic decisions. Output is not valid model output — it is a cost
measurement. Ours: `fnx_infer --synth-width k --synth-accept L`. Sweep
k=1..12, L=1..k+1. **Gates all of P11.**

### 6d.2 Draft microbatch cap — P11, MANDATORY
"The draft's compute buffer grows with its microbatch (on Flash-Next
about **0.8 MiB per row**: 1,672 MiB at 2,048, 6,634 MiB at 8,192)."
Their default caps at 2048 => 1.67 GB, our entire cache.
**Hard cap 64 rows => ~51 MB.**

### 6d.3 Draft vocabulary shortlist — P11, -160 MB
`auto:24576 + hot 2048` for the Qwen3.8 tokenizer / qwen35 arch
(`atxr_24576_h2048.txt`). Our MTP head 178 MB -> 17.6 MB. Needs a d2t map.
Every draft token is still verified against the FULL vocabulary.
Do not apply logit_bias inside a shortlist draft graph.

### 6d.4 GPU verification — P5/P11
`=greedy`: argmax on device, ids only. Eligibility: temp<=0, no dynamic
temp, no mirostat, n_probs=0, no grammar, penalties/DRY inactive,
typical_p>=1, top_n_sigma<0, xtc_probability 0, truncation disabled.
**Both sides break ties on the lowest token id.**
`=1` (sampled): removes (k+1) x 0.99 MB D2H + CPU sampling ~= 0.5 ms/window.
RNG caveat: CPU draws per row as consumed, backend draws n_rows up front.
Compare acceptance and throughput, not content hashes.

### 6d.5 DFlash / DSpark — P11 evaluation
DFlash: block diffusion, whole block per forward pass, injects target
hidden states, several layers. DSpark adds a semi-autoregressive Markov
head + `--spec-draft-p-min P` confidence truncation. **Not draft-free** =>
competes for VRAM. Still needed: layer count, hidden width, trained block
size, confidence head presence, selector layout.

### 6d.6 MTP hidden-state buffer — P11
`GGML_MTP_PREFILL_DEVICE=1` retains (n_batch + n_seq_max) FP32 rows.
**Ours reads the WIDE 10240 residual: 4096 x 10240 x 4 = 168 MB**, not 42.

### 6d.7 KV quantization policy — P3b/P9
`TURBO_AUTO_ASYMMETRIC=1` rewrites symmetric low-bit K to q8_0 on GQA>=6.
**Ours is 12.** Floor is Q8_0 K.
| scheme | bits/value | RAM @262K | verdict |
|---|---|---|---|
| Q8_0 K + Q8_0 V | 8.5 | 3.42 GB | baseline |
| Q8_0 K + WHT Q4 V | ~6.4 | 2.57 GB | gated; 23% less, prompts 2-5% slower |
| SJ-KVaRN 4/4 | 4.28 | **1.72 GB** | gated; +626 MiB to the expert allocator |
| turbo2/3 K | 2.1/3.1 | — | **REJECT** |

### 6d.8 Free VRAM: stack limit — P4b
`cudaDeviceSetLimit(cudaLimitStackSize, 0)` at init: **+67 MB** on 48 SMs.

### 6d.9 Split-cost model for streamed decode attention — P9
`GGML_CUDA_SJ_FILL` is explicitly sm_80/sm_86. SM count + occupancy balance
attention vs partial-reduction at widths 1-8, enough blocks to cover every
SM. Changing splits changes FP reduction order => **measure once, persist.**

### 6d.10 Strip staging + fail-closed — P9
Copy the union of needed 16-token strips over query rows and heads.
**"Attention stops if a needed strip lacks a device copy."** Copy that.

### 6d.11 Determinism improvement over their design — P9
Their span tuner picks a variant by wall-clock trial => different results
run-to-run. **Ours measures once at load and persists the choice.**

### 6d.12 Phase classification for verify windows — P9
Their server never calls `llama_set_decode_phase()`, so every verify batch
is classified "prompt" and **zero decode deadline feedback is collected**
(`samples 0, copy busy 0.0%`). **Ours sizes the generation-phase layout for
MAX VERIFY WIDTH and collects feedback on EVERY window.**

### 6d.13 Speculative rollback is bookkeeping-only — P11
`seq_rm` only edits cell bookkeeping => turnover, slot reuse and draft
rollback all work with a streamed cache. Prompt caching and state
save/restore work (host buffer is full-size and authoritative). Context
shift and `seq_cp` do not — we need neither.

---

## 6e. FlashAttention — pure C++/CUDA, no Python

**FA is an algorithm, not a library.** llama.cpp's `fattn.cu` is
hand-written CUDA with `mma.sync`, zero Python. FA4's CuTeDSL is a Python
code GENERATOR, not a runtime dependency.

| FA | Features | sm_86 |
|---|---|---|
| FA1 | tiling, online softmax, never materialize S | the core |
| **FA2** | split-Q across warps, fewer non-matmul FLOPs, 2 reductions/tile | **our target** |
| FA3 | warp specialization, TMA, async MMA | Hopper only |
| FA4 | tensor memory, 2-CTA MMA, emulated exp, CuTeDSL | Blackwell only |

```
m_new = max(m_old, rowmax(S_tile))
l_new = l_old*exp(m_old-m_new) + rowsum(exp(S_tile-m_new))
O_new = O_old*exp(m_old-m_new) + exp(S_tile-m_new) @ V_tile
final: O /= l
```

Scope: Dh=256, Hq=24, Hkv=2 (group 12), causal, Q8_0+Hadamard, selected-cell
gather, widths 1-12. ~800-1200 lines.

**Four traps:**
1. **Bank conflicts.** Dh=256 floats => stride 256 => bank = (r*256+i)%32 = i
   for every r. 32 lanes walking their own rows at the same i => **32-way
   conflict.** Pad the stride to 257 (or Q8 272+4). Our GEMV is conflict-free
   because its stride is exactly 32 — do NOT carry that assumption over.
2. **Q8 KV makes the tile fit.** FP32 64-step tile = 128 KB > 100 KB smem/SM.
   Q8_0: 64 x 272 x 2 = 34.8 KB => 128-step tiles fit. **Q8 KV before the tile kernel.**
3. **Hadamard is self-inverse.** H·H = n·I => H⁻¹ = H/n. One butterfly,
   8 stages x 128 adds. K/V write 48 vectors/token, output inverse 288. Trivial.
4. **SFU is not our bottleneck.** 24,576 exps/token decode; ~201M per
   8192-token chunk => 0.15 ms. Use `__expf`, skip the polynomial.

**Hard invariant:** streamed attention reads Q8_0 directly. The F16
fallback is **8.7x slower at 39K**, O(n^1.7).
**Do NOT build multi-row K/V sharing at decode widths** — Strata measured
the bound at ~0.1-0.2 ms/row on 8 layers and called it not worth it.

---

## 6f. NEW — segmented expert cache, elastic lending, exchange rotation

### 6f.1 Segmented cache with a per-expert pointer table — P4c, EXACT
Strata uses CUDA VMM (`--vram-elastic`, 512 MiB segments, min 64) and
`POST /v1/vram {"reserve_mib": N}` to map/unmap trailing segments.
**Our simpler design: multiple `cudaMalloc` segments, no VMM.**
- Replace `size_t* boff` with a device array of per-expert pointers
  (24,576 x 8 B = 196 KB). Kernels dereference `ptrs[e]` instead of
  `base + boff[e]`. Same arithmetic, same bits.
- Segment size 256 MiB (finer than theirs; our cache is only 2.66 GB).
- Removes their "driver refused to release a segment" failure mode
  entirely: `cudaFree` either succeeds or we detect it via `cudaMemGetInfo`.
- Floor: keep enough segments for 128 experts + the smallest prompt loan.

**Fail-closed, unlike theirs.** They document two untested failure paths:
release refused => "the slot count is already updated; the residency table
of the experts is not repaired in this path"; refill failed => "segments
are mapped, some experts are not back in them." Both answer 400 and keep
serving; their own advice is "I would not trust its cache table any more."
**Ours: on any release or refill failure, mark the table invalid and
rebuild it, or refuse to serve. Never serve with holes.**

**Resize only at a request boundary with the stream idle.** No in-flight
batch may reference a freed segment. Their guards ("a prompt's loan is
still out", "not while batch slots are decoding") are exactly this.

### 6f.2 Prefill-only elastic lending — P8, EXACT
Shrink the cache to ~0.3 GB during a cold prompt, add the head's 0.52 GB
via alias, grow the ring to ~3.3 GB => **ubatch ~16384**. Restore the full
cache before decode.
**Their 0.978 objection does not apply:** they measured the elastic
*encoder* path (reader-on-card 99.7-102.9 t/s vs on-demand-shrinking-cache
96.8-99.8, slower in 4 of 5 pairs) because the cache stayed smaller during
decode. Ours restores fully. And we use CPU vision, so the encoder case
does not exist for us.
Note: `--vram-elastic` turns `--kv-grow` off in their engine (both asked
=> whole KV in VRAM). Ours streams KV independently, so no conflict.

### 6f.3 Exchange rotation, per-block-size spares — P4c, EXACT
On an adaptive swap the evicted expert lands in a temp host buffer, then
is memcpy'd into the promoted expert's old RAM slot. **Rotation hands
buffer ownership over instead: the temp becomes resident, the old RAM
slot becomes the next temp.** No host copy.
**Worth MORE to us than to them:** their cache held 44% of experts, ours
5.3%. At 64 swaps/window the copy path moves **131 MB/window** on the
decode thread (~6.5 ms single-threaded, ~1.6 ms with 4 threads). Their
measurement: rotated, the tier's part of a window is **0.06 ms**.
**Budget, derived from §2b:** 7 distinct sizes, sum 14.24 MB.
`64 swaps x 14.24 MB = 911 MB page-locked.` Affordable at 64; their 160
would need 2.28 GB which we do not have. **Cap swaps at 64.**
Requirements: the RAM complement pinned AND GPU-mapped, and the spares
pinned+mapped. Our pin-by-need subset (~6 GB) covers exactly the hot miss
set the swaps draw from, so rotation works for the swaps that matter.
Spares are kept **per size class**; an exchange takes a spare of its
layer's size and hands back one of the same size. Their first version
required one size for all layers and could not rotate IQ3_S at all.
Ownership: atomic slot IDs pairing (host pointer, GPU alias); compute
readers and transfers must finish before the serialized commit.
Reserve the max exchange capacity up front — growing a live exchange
arena is refused because it can hold resident experts.
**Test plan (copy theirs):** byte preservation, pointer/alias ownership,
guards, invalid operations, concurrent residency queries across >10,000
exchanges; a CUDA fixture in 3 modes (copy+pinned, rotation+pinned,
rotation requested with pageable RAM => fallback); compute-sanitizer.
Their evidence: 1,024 identical output IDs, 5.26 GB avoided, +8.1%.

---

## 6g. NEW — KVA: why it cannot be lossless, and what beats it

### 6g.1 What KVA does
Reads early layers exactly; for layers >= split (36 of 48) builds **only
their recurrent state** — GDN recurrence + conv history, QSA K/V + indexer
keys — skipping attention output, output projection, and the whole MoE
half. The last `suffix` (2048) positions are read fully. `identity` mode
reuses the residual entering the split layer as every late layer's input.

### 6g.2 Why it is fundamentally lossy — PROOF
The hyper-connection residual is a **single shared chain**. Layer L's MoE
output at position t feeds layer L+1's input at t, which produces that
layer's K/V and state. Skip any MoE and every downstream input is wrong.
Their oracle mode (capture the real per-layer inputs, replay them)
reproduces the exact answer — **confirming the only missing piece is the
correct per-layer input.** Their fitted rank-256 projector was **worse
than identity**, never below 0.80 relative error: "the residual is moved
by routing and attention decisions a linear map cannot follow."

### 6g.3 The half that CAN be made bit-exact — DERIVED
GDN error contracts. With `S_t = dec_t*S_{t-1} + k_t (x) d_t` and
`d_t = (v_t - dec_t*S_{t-1}k_t)*bet_t`:
```
dS_t = dec_t * (I - bet_t*k_t*k_t^T) * dS_{t-1}
||I - bet*k*k^T|| <= 1   (bet in (0,1), k L2-normalised)
=> ||dS_t|| <= dec_t * ||dS_{t-1}||
```
A wrong starting state washes out at least as fast as the state itself.
**After H tokens where the product of decays underflows fp32, the GDN
state is bit-exact regardless of what came before.** H is measurable
(§17d). This also proves the GDN state is **self-healing** against a
corrupted value (the failure class Strata documents in their Metal port).

### 6g.4 Why that does not rescue KVA
**QSA has no decay.** A K/V cell written from a wrong input stays wrong for
all 262K positions; no tail length fixes it. Making the QSA layers exact
requires their inputs exact, which requires the GDN MoE outputs we skipped.
**Circular. There is no lossless KVA.**
Their split-24 evidence: agents **0/10**, extraction 556 vs 585 facts,
records silently dropped, an invented row. Split-36 is within noise
(6/10 vs exact's 4 and 7) but still KL 0.018-0.020 against a 0.0013-0.0032
control floor. **REJECT, no env override** — same class as tail-skip,
route-prior, mb-MTP.

### 6g.5 Four lossless levers that dominate it

**(1) Prefix cache + document-boundary pinning (P6).** KVA only helps COLD
prompts. An OMP turn is system prompt + growing conversation + a 200-2000
token suffix. With P6, cold 262K happens once per project. Their
`strata_prefix` measurement: a question after a long document re-reads up
to 16K tokens (55 s at 262K) without it. **For our workload P6 makes KVA
unnecessary.**

**(2) Exact dead-code elimination — P8, ~2%, BIT-EXACT.**
L47 is the last layer and is QSA. Its K/V write comes from `cur[t]` BEFORE
attention. Its attention output -> attn_output -> hc_combine -> res[t] ->
hc_ffn -> MoE -> head. **During prefill the head is computed only at T-1,
so at every t < T-1 layer 47's attention, indexer q_proj + scoring,
attn_output, hc_ffn mix, MoE and final combine are provably dead.**
~2% of prefill compute, 2.1% of expert traffic. Cannot extend to L46: its
output feeds L47's K/V, which is live.
**The deliverable is the liveness analysis, not the specific 2%.** Run a
backward liveness pass over the prefill graph with roots = {final residual
at T-1, all GDN states/conv at T-1, all QSA K/V + indexer keys at every t}.

**(3) int8 MMA for prefill compute — P8, gated.** 2x rate on sm_86. Their
fused int8 prompt path measured KL **0.009 at 32K vs 0.012 for the FP16
path it replaced** — quality-neutral or better. Gate with the KL yardstick.

**(4) Bigger chunks, with the §0.8 correction.** Prefill is launch-bound
then compute-bound, NOT transfer-bound (4.2 GB/s needed vs 25 available at
U=8192). Chunk growth amortises per-chunk fixed costs and is enabled by
§6f.2 lending. Chunk-boundary rounding is ~1e-4 KL — **200x smaller than
KVA's 0.02** for a comparable-or-better speedup on transfer-bound boxes.

---

## 6h. NEW — QSA_ROWS: the 6-shuffle scatter reduction

### 6h.1 The trick — P9, BIT-EXACT
Our indexer has 4 Q heads x 128 dim => per lane 4 heads x 4 floats = 16
floats per query, held in registers for the whole kernel (their register
counts: 44/63/78/94 for NQ=1..4, no stack).
Naive: 4 independent warp sums = 4 x 5 = **20 shuffles** per (key block,
query). Their scatter:
- **xor 16, then xor 8** — these early butterfly steps also PERMUTE the
  four heads into disjoint 8-lane groups, so each lane ends up holding one
  head's running sum.
- **xor 4, 2, 1** — completes all four reductions in parallel across the
  disjoint groups.
- 3 shuffles to gather on lane 0 in head order.
**6 shuffles instead of 20.** Bit-exact because every addition adds the
same two operands at the same `warp_sum` level (float addition commutes),
the product expression is unchanged, and the relus are summed in head
order. Tail block and the `+1e9` sentinel unchanged.

### 6h.2 Why it matters for us
Their 131K per-row cost: +18.0 us (2080 Ti) / +40.0 us (3060) naive ->
**+6.1 / +22.3 us** with the trick. At 262K our indexer would be ~2x their
131K cost. 12 QSA layers x 4 rows x ~40 us = 1.9 ms/window naive vs
0.6 ms with the trick => **~1.3 ms/window saved at 262K.**
Cap NQ at 4; beyond that, with `active_blocks`, or on the prompt path,
fall back to the multi kernel (their design).

### 6h.3 What NOT to build
"A multi-row attention kernel (K/V of a cell read once for all the rows
that selected it) is possible bit for bit only if every row keeps its own
chunk partition; at the decode window's sizes (cap 2051 cells, T <= 4) the
blocks of all rows fit in one wave and the kernel is bound by its block's
latency chain, so the gain is bounded by ~0.1-0.2 ms per row on 8 layers:
not worth it here." **Skip it.**

### 6h.4 Test plan (copy theirs)
`fnx_bench --qsa-rows`: synthetic data at the real geometry (24 Q heads x
256, 2 KV heads, indexer 4 x 128, blocks of 4 cells, top-k 2048), int8
pools, no model. Compare scores AND top-k ids **bit for bit (memcmp)** at
T=1..4 at 131K and at a short context (cells 100-103, a full tail block).
Exit non-zero on any parity failure.

---

## 7. Long-context design

**KV:** Q8_0 + Hadamard (WHT256) baseline; K stays 8-bit (GQA 12 policy).
K8V4 and SJ-KVaRN 4/4 are gated upgrades. Allocate lazily, lending
expert-cache segments as context grows.

**Decode attention:** resident 4096-cell tail in VRAM + gather selected
older 4-token micro-blocks from pinned host KV. 12 x 2048 x 1088 B =
26 MB/token ~= 1.05 ms at 25 GB/s. Group-12 tile kernel, split-K over
tiles, native Q8 reads, padded row stride.

**Indexer pools:** FP16, fully VRAM-resident (201 MB), ~0.4 ms/token of
VRAM reads. Never stream pools (~8 ms). QSA_ROWS scatter (§6h).

**Prefill attention:** <= 32K dense causal FA2. > 64K block-major
block-sparse FA: invert the selection (block -> query-tile lists), stream
each K/V block once per batch. Two-pass exact top-k for the scorer.

**Arena discipline:** compute the streamed kernel's transient scratch
worst case from head count/dim and ubatch, and REFUSE construction if it
does not fit. Size the generation-phase layout for max verify width.

**Rollback:** ring-buffer KV + pools truncate (`seq_rm` is bookkeeping
only); recurrent state from checkpoints. The GDN decay horizon (§17d)
bounds how much history any state reconstruction needs.

---

## 8. Expert cache and scheduler

- **Segmented** (§6f.1), auto-sized from free VRAM minus fixed allocations
  minus 1024 MiB. 2.15 GB / 1062 / 43% now -> ~2.66 GB / ~1300 / ~50% after
  HC Q8 and the free-VRAM reclaims -> **~58-60% with adaptive admission.**
- Byte-sized slabs, 256 B alignment (their Finding 8 confirms this is
  worth +13% vs slot sizing — we already do it).
- Residency ranked by the prefill routing profile; persist per-project
  profiles, warm-start.
- **Admission from the PCIe stream, applied 2 windows late; evict
  immediately, admit only when the copy lands.**
- **Exchange rotation with 7 size-class spares, 64 swaps, 911 MB pinned.**
- GPU batch submitted BEFORE the CPU phases, finished after.
- **PCIe miss tier at f ~ 0.51, autotuned; pinned-by-need subset only;
  3 DMA copies per expert.**
- CPU work: multi-accumulator rows, `_mm_prefetch`, **vectorized i-quant
  grid lookup (the real lever)**, task-granular partitioning, lossless
  repack interleaving gate/up per row-block, CCD-pinned assignment.
- **Do NOT reserve foresight slots** (their FS_SLOTS lost on every box).
  Predictive prefetch into the *existing* ring is unproven — try later.

---

## 9. Session prefix cache

```
Checkpoint = { QSA KV length + cells, indexer pool length,
               GDN states (113 MB), conv states (4.4 MB),
               PLE conv history (0.37 MB), last-3-token window, token count }
```
Rolling-hash the prompt in 1K blocks -> longest checkpointed prefix ->
restore -> prefill only the suffix. Checkpoints at turn boundaries (last
2), at document boundaries (pinned), and at draft-start. Async/gathered
copies once state is on device. Report `cached_tokens`; target >= 95%.
OMP hygiene: `appendOnlyContext: "on"`, compaction threshold 200K,
artifact spill 10 KB. Log invalidation loudly.

**This is the lossless answer to KVA for our workload (§6g.5).**
Suffix cost honesty: a 200-token suffix touches ~98% of experts once
(~31 GB of union reads before cache hits). Expect **0.8-2.5 s TTFT**.

---

## 10. Speculative decoding — OPTIONAL, two regimes

| regime | window | union growth | E[acc] | ESTIMATE gain |
|---|---|---|---|---|
| MTP / DFlash, novel prose | **2-4** | ~10·k^0.82 | 2.4-3.2 | 1.2-1.35x |
| ngram, copy-heavy text | **24-64** | ~10+2k, saturating | 30-50 | **2.5-3.5x** |

A verify window reads each **distinct** expert's weights ONCE. ngram only
fires on a 24-token exact match, i.e. repeated text, where the union
saturates — hence "MoEs require long drafts" applies to ngram, not MTP.
Vendor cross-check (dense 27B): MTP 1.6x short, 1.87x at 9748 resident,
**1.28x actively streaming**.
**Do NOT split a window into sub-groups to overlap CPU/GPU** — exact but
7% slower (their Finding 5).
**GATE: measure with the synthetic-acceptance harness before writing any
drafter.**

Option A ngram (HIGH, P8): ~16 MB pool, no VRAM, exact. +11-14% on file
rewrites and agent edit turns at max-t 12; 16 gains 1-3 points more and
costs 3-4% on some prose. Windows past 8 run as two groups of 8; each
width is its own graph (~20-35 MiB).
Option B MTP (MEDIUM, P11): ubatch<=64, vocab shortlist, hidden buffer
budgeted for the 10240 residual. Adaptive depth floor 2, ceiling 4.
Option C DFlash2/DSpark (MEDIUM, needs pack details).
**Rejected: mb-MTP** ("mode-biased acceptance can change output").

---

## 11. CPU vision (mmproj Q8_0, 588 MB)

ViT 27 x 1152, 16 heads, FFN 4304, `gelu_pytorch_tanh`, patch 16 /
temporal 2, 2x2 merge -> 2560, 2304 interpolated positions, no deepstack.
AVX2 Q8_0 GEMM (`maddubs`, FP32 accum), 11 threads, normal RAM (0.6 GB).
**1-3 s per 1024^2 image**, once before prefill. **Zero VRAM** — so the
elastic-encoder tradeoff (§6f.2) does not exist for us.
mrope (t,y,x) interleaved [11,11,10]; image tokens hash as id 248056;
`<|vision_start|><|image_pad|><|vision_end|>`.
Gate: image->caption greedy match vs llama.cpp on 10 screenshots/diagrams.

---

## 12. OMP integration (core deliverable)

OpenAI Chat Completions + Anthropic Messages, `GET /v1/models`, SSE with
`reasoning_content` deltas, tool-call parsing, `thinking_token_budget`,
`reasoning_effort` low/medium/xhigh, abort-on-disconnect with rollback,
`cached_tokens`, token-healing SSE + keep-alive.
Tool-parsing hardening (98.3% vs 92.9% on 1,462 agent turns): recover a
*declared* tool's call written as `<parameter=NAME>`, as JSON inside a tool
call, as a bare function block, or with a drifted envelope. Never guess
names. Never run an undeclared tool — return it as text with
`rejected_tool_calls`. Repair only array/object arguments.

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
`task/smol/tiny/commit: low`; `task.maxConcurrency: 1`;
`tools.artifactSpillThreshold: 10`; `compaction.thresholdTokens: 200000`;
`provider.appendOnlyContext: "on"`; stream timeouts 900 s.

---

## 13. Rejected approaches — DO NOT RE-ATTEMPT

| Approach | Evidence | Verdict |
|---|---|---|
| **`ROUTE_TAIL_SKIP`** | KL 0.0126 vs 0, top-1 97.3%; **user saw looping in OMP** | HARD REJECT |
| **`ROUTE_PRIOR`** | 4.5/10 agent tasks vs 5.6/10; owner reverted the default | HARD REJECT |
| **mb-MTP** | "mode-biased acceptance can change output" | HARD REJECT |
| **KVA (any split)** | split-24 agents 0/10, dropped records, invented row; split-36 KL 0.018-0.020 vs a 0.0013-0.0032 floor; **§6g.2 proves no lossless form exists** | **HARD REJECT.** Use §6g.5 instead |
| **KVA linear projector** | rank-256 fit worse than identity, never below 0.80 rel error | REJECT |
| **Splitting a verify window into token sub-groups** | exact but **7% slower** (85.8 vs 91.8 t/s); dense read twice | REJECT (Finding 5) |
| **`FS_SLOTS` foresight reservation** | "the smaller cache cost more than the slots returned in every box measured" | REJECT |
| **Multi-row K/V sharing at decode widths** | bound ~0.1-0.2 ms/row on 8 layers, latency-chain-bound | REJECT (QSA_ROWS "Not done") |
| **Copy-kernel PCIe reads** | sat on the GPU critical path; >20% of misses made decoding slower | REJECT — use DMA from the CPU thread |
| **LSA / D-LSA selection** | "do not establish a validated superiority claim"; all Holm-adjusted p=1 | REJECT the mechanism, keep the engineering |
| **F16-expanded streamed attention** | 8.7x slower at 39K, O(n^1.7) | REJECT |
| **turbo2 K / low-bit K on GQA>=6** | refused in their own code | REJECT |
| **Draft ubatch > 64 rows** | 0.8 MiB/row; 1,672 MiB at the 2048 default | HARD CAP 64 |
| **Exchange rotation at 160 swaps** | 7 sizes x 160 = 2.28 GB pinned; we have ~2.2 GB headroom | CAP AT 64 (911 MB) |
| Per-GEMV CUDA graphs | +9 ms/token measured | Whole-step only |
| Pinned x/y staging for dense GEMV | +5.3 ms/token | Default OFF |
| MoE **down-only** VRAM cache | +6 ms/token | Superseded by full-expert cache |
| Expert-granular CPU parallelism | caps a layer at 10 experts vs 11 threads | Row/task-granular |
| FP32 dense upload path | +2.5 GB VRAM, RMS 2.527 | Native residency |
| `VirtualLock` the whole arena | 13-28 s, no gain | Working-set raise + sliced pin-by-need |
| `MEM_LARGE_PAGES` | err 1450, both engines, this box | Unavailable |
| **Whole-arena `cudaHostRegister`** | 22:45: `resident=0.00 GB, fallback=33816` | CORRECTED: VRAM alloc failed after pinning. Sliced + reserve + verify-resident REQUIRED |
| **Pinning all 50 GB** | 116 s registration | Pin by need (~6 GB) |
| **A DMA spanning two pinned ranges** | Finding 13 | 3 copies per expert |
| HC norms/sigmoid on GPU standalone | HC CPU total 1.41 ms | Goes to device for the round-trips |
| **HC Q8 as a bandwidth win** | their HC: 1.0 ms bound / 4.0 measured => latency-bound | Do it for the **593 MB VRAM**, not the bytes |
| **Multi-accumulator CPU rows as a 2x win** | i-quants arithmetic-bound at ~5 GB/s/core; we are at ~90% of their normalised rate | 15-25%, not 2x |
| Deep MTP windows (k>=6) on prose | 0.74x at k=12; width-12 warm-up 2.7x width-1 | Cap prose at 2-4 |
| Non-deterministic variant selection | their span tuner changes results run-to-run | Measure once, persist |
| AVX-512 / VNNI / `PF_FUSED` / `GDN_TC` | Zen3 has neither; 48 SMs on sm_86 | N/A |
| Arena load with 1 reader | 24.5 s vs 14 s | 4 readers |

---

## 14. Performance targets — the ladder

**Current measured baseline (22:30, 8-step mean, 4K, 53-token prompt):**
```
69.6 ms/token = 14.4 t/s
  dense       26.9   (kernel ~18 at 194 GB/s; h2d 3.7 launch 4.1 sync 0.2)
  moe_routed  26.2   (A 16.0 + B 7.6 + reduce 0.5 + rest 2.1)
  gdn_recur    4.8
  head         1.6
  gap        ~10.0
CPU expert traffic ~561 MB/token @ ~24 GB/s (ARITHMETIC-bound, ~90% of
Strata's per-core rate for this format class)
```

| block | now | P4b kernels | **P4c pin+PCIe** | P5 graph+HC Q8+adaptive |
|---|---|---|---|---|
| dense | 27.0 | 19.5 | 19.5 | 8.2 |
| moe CPU | 23.6 | 19.0 | **11.5** | 8.5 |
| moe rest | 2.6 | 2.6 | 2.6 | 0.5 |
| gdn | 4.8 | 2.0 | 2.0 | 2.0 |
| head | 1.6 | 1.2 | 1.2 | 1.2 |
| gap | 10.0 | 5.0 | 5.0 | 3.5 |
| **total ms** | **69.6** | **49.3** | **41.8** | **23.9** |
| **t/s** | **14.4** | **20.3** | **23.9** | **41.8** |

P4b = kernel work only. Big matrices 34%->66%; i-quant grid lookup
vectorized; GDN/conv; merged groups; stack limit. **No 2x CPU claim.**
P4c = sliced pin-by-need + segmented cache + PCIe f~0.51 + adaptive
admission + evict-now/admit-on-landing + exchange rotation.
**The largest single step, and it is mostly plumbing, not kernels.**
P5 = whole-step graph + device HC/GDN/router/sampler + HC Q8 + cache
growth to ~1300 with ~58-60% hit.

| Metric | Target | Basis |
|---|---|---|
| Decode @4K, lossless | **38-42 t/s** | ladder |
| Decode @4K, + MTP k=2-4 | **48-57 t/s** | §10, 1.2-1.35x |
| Decode @128K | 36-40 t/s | +0.7 ms KV gather |
| Decode @262K | 34-39 t/s | +1.05 ms KV + 0.4 ms indexer |
| Copy/edit-heavy + ngram | **85-130 t/s effective** | 2.5-3.5x |
| **TTFT, cached OMP turn** | **0.8-2.5 s** | suffix-only + async restore |
| Cold prefill @32K | **500-900 t/s** | fused GEMM + FA2, launch-bound then compute-bound |
| Cold prefill @262K | **4-7 min** | 3.15 PFLOP / ~8 TFLOP/s achieved |
| Vision 1024^2 | 1-3 s (CPU) | 0.55B Q8, AVX2 int8 |
| Startup | **< 40 s** | 50 GB at 3.5 GB/s + ~15 s pin-by-need |

**Prefill compute derivation:** 262,144 tokens x 12 GFLOP = 3.15 PFLOP.
3070 Ti FP16 tensor with FP32 accum: 48 SM x 128 FMA/cycle x 2 x 1.7 GHz
= 20.9 TFLOP/s peak. Their 5070 achieves 15.6 TFLOP/s = ~39% of its peak.
At 39% of ours: 8.2 TFLOP/s => **680 t/s => 385 s = 6.4 min.**
Transfer at U=8192: 32 chunks x 50 GB = 1.6 TB / 25 GB/s = 64 s.
**Compute dominates 6:1. Prefill is NOT transfer-bound (§0.8).**

**Conditions for beating Strata's 45 t/s lossless:**
1. Big dense matrices >= 400 GB/s (currently 194).
2. The graph removes the ~480 small launches and the HC/router latency.
3. Adaptive admission reaches ~58% hit (their curve says +22 pp is available).
4. gap <= 3.5 ms.
If all four land we are at ~22 ms = 45 t/s. If adaptive underdelivers we
are at ~40 and behind. **This is the honest statement of the risk.**

**Why we can beat them structurally:**
- Their cache is 911 / 39.9% (MTP + vision + reserve eat the card). Ours
  can be ~1300 / ~58%.
- `CPU_IQ_ALL_EXACT1` (their sm_86 default) deliberately uses a slower
  exact-float-order row kernel (-11% per row on a 5600X). Our fp64
  accumulation frees us to use the fastest kernel shape.
- One graph per width with everything inside, vs their 7 captured widths
  with host round-trips.
- We fix three of their known issues by design: deterministic variant
  selection, verify-width phase classification, and fail-closed cache
  resize (their two elastic failure paths are unrepaired).
- Exchange rotation is worth more to us (5.3% cache vs their 44% => far
  more churn).

---

## 15. Phase plan

**4K-speed track: P4a -> P4c -> P4b -> P5.** Note the reorder: P4c now
precedes P4b because it is the larger, lower-risk win.
**262K track: P3b -> P9.** **Product track: P6 -> P7.**

| Phase | Deliverable | Gate | Status |
|---|---|---|---|
| **P0** | GGUF reader (13 formats), `fnx_pack --inspect`, census, VS2026/CUDA solution, expert arena | census matches allocation histogram | **DONE** |
| **P1** | CPU reference math, tokenizer, qwen4exp formulas, `fnx_vtest` | 100% greedy parity vs pinned llama.cpp | **PARTIAL — gate NOT met.** top-1 match, top-20 17/20, **RMS 0.845685**. §16.1 |
| **P2** | Native dense GEMV x7, GPU output head | parity; 20-30 t/s | **DONE** |
| **P3a** | GDN recurrent + conv, QSA dense decode, PLE | parity; state correct across turns | **DONE** |
| **P4** | AVX2 expert kernels x7, row-granular phases, persistent pool, full-expert cache + overlap | 40-50 t/s | **PARTIAL** — 14.4 t/s |
| **P4a** | **`fnx_bench --gemv --rows --ram --decay`** | GB/s per dense shape; c/elem + GB/s per expert format; RAM ceiling; **GDN decay horizon H** (§17d) | **NEXT** |
| **P4c** | **Sliced pin-by-need (~6 GB) + commit check + SEGMENTED cache + per-expert pointer table + PCIe ring at f~0.51 (3 copies/expert) + adaptive admission (lag 2, evict-now/admit-on-landing) + exchange rotation (7 sizes, 64 swaps, 911 MB)** | **24 t/s @4K**; pinned GiB, PCIe GB/s, f, hit rate logged; hit >= 55%; startup < 40 s; `resident > 0` verified; rotation ownership test >10,000 exchanges + compute-sanitizer clean | **NEXT (highest value)** |
| **P4b** | R-rows GEMV autotune + 16B smem-staged loads + I2F trick + merged group kernel; **vectorized i-quant grid lookup**; multi-accumulator CPU rows; vectorized GDN; transposed conv; stack-limit 0 | **28 t/s @4K**; big dense shapes >= 400 GB/s; vtest EXACT spikes; RMS re-baselined | TODO |
| **P5** | **Whole-step graph per width** + device HC/GDN/router/sampler + spin-flag handshake + **HC Q8_0** + device pos/n_kv + free-VRAM reclaims + cache to ~1300 | **38-42 t/s @4K**; ONE sync per token; KL yardstick pass on HC Q8 | TODO |
| **P3b** | Q8_0 KV + Hadamard WHT256 + `flash_decode` (group-12 tile, padded stride, native Q8, split-K) | parity incl. rotated path; KV <= 3.42 GB @262K; attention >= 3x scalar @2K | TODO (262K) |
| **P6** | PLE Q8 direct-IO + row LRU + hot-set preload; lossless repack; **prefix cache + document-boundary pinning + async/gathered checkpoints** | cached-turn TTFT < 2.5 s on a 100K conversation; **this is the lossless KVA replacement** | TODO |
| **P7** | OMP server: OpenAI + Anthropic, SSE, tools (+ recovery), thinking budget, abort, `cached_tokens` | full OMP session; >= 95% cache hits | TODO |
| **P8a** | Synthetic-acceptance harness | ms/accepted-token table k=1..12, L=1..k+1. Gates P11 | TODO |
| **P8** | **Fused grouped prefill GEMM** (int8 MMA gated) + FA2 prefill + **prefill liveness analysis** + ubatch autotune + **elastic prefill lending to ~16384** + ngram drafter (24-64) | 500-900 t/s @32K; ~2% from dead-code elimination verified bit-exact; 2.5-3.5x on file-repro | TODO |
| **P9** | **262K**: indexer + **QSA_ROWS 6-shuffle scatter** + two-pass exact top-2048, KV streaming arena sized for max verify width, block-major sparse FA, FP16 pools, strip staging + fail-closed, deterministic variant selection | needle pass @262K; `--qsa-rows` memcmp 0 differ at T=1..4; cold 262K < 7 min; streamed prefill within 6% of resident | TODO |
| **P10** | CPU vision Q8 + mrope + image API | image parity; OMP screenshot task | TODO |
| **P11** | Optional neural drafter — only after P8a + pack details; ubatch<=64, vocab shortlist, hidden buffer budgeted | exact at temp 0; net >= 1.15x after displacement | OPTIONAL |
| **P12** | Gated dense requant; gated K8V4 / SJ-KVaRN; UEFI unlock A/B; thermal soak; profile persistence; README + OMP configs | KL yardstick within budget; documented vs Strata/llama.cpp | TODO |

**UEFI tensor unlock:** lifts the half-rate FP16/BF16 tensor cap on sm_86
under Windows (~2.00x FP16 rate, no VBIOS flash). Decode ~0%. Prefill
ceiling ~2x, end-to-end +10-25% — **worth more now that we know prefill is
compute-bound.** Keep FP32 accumulation. Validate with `fnx_bench --gemm`
+ 1 h soak; stock-rate fallback automatic.

---

## 16. Risks, ranked

1. **P1 parity gate not met (HIGHEST).** RMS **0.845685**, top-20 17/20.
   Candidates: HC formula details (1/4 scaling, inject order), PLE
   signed-sqrt gate, GDN head<->group mapping, partial-RoPE layout, or the
   golden's config. **Divergence hunt before P5.** Bisect with per-layer
   residual dumps at L0, L1 (PLE), L3 (first QSA), L47.
2. **QSA indexer entirely absent.** Current attention is dense; correct
   only while n_kv <= 2048+tail. Any test beyond ~2K is silently wrong.
3. **Adaptive admission may underdeliver.** The ladder assumes 43% -> 58%.
   Their +22 pp was measured at 4500 slots (18% of experts); ours is 1300
   (5.3%), where the churn is higher and the marginal hit may be lower.
   **Measure the hit-rate curve on our own routing traces before P5.**
4. **Exchange rotation RAM cost.** 911 MB of the ~2.2 GB headroom. If the
   probe shows pressure, drop to 32 swaps (456 MB) or shrink the PLE cache.
5. **Segmented-cache resize hazards.** Their two unrepaired failure paths
   are the model for what NOT to do. Ours must be fail-closed and tested
   with fault injection, not just the happy path.
6. **Big dense matrices must reach 400 GB/s.** Currently 194. The small
   ones will NOT improve until the graph — do not mistake that for a
   kernel failure.
7. **i-quant CPU ceiling is real.** ~90% of Strata's per-core rate already.
   The remaining lever is the grid lookup's instruction count, not
   accumulators. If pshufb-page lookup does not help, P4b's CPU term stays
   at ~23 ms and P4c carries the whole MoE gain.
8. **FA bank conflicts and tile sizing.** Dh=256 gives a 32-way conflict
   unpadded; FP32 K/V tiles do not fit. Both designed around, both must be
   verified by a kernel-level test.
9. **Streamed attention must read Q8 directly.** 8.7x penalty otherwise.
10. **Block-major sparse FA** is the hardest kernel. <=32K dense fallback
    + correctness fuzz vs dense attention.
11. **Prefix-cache invalidation** — recurrent state + PLE hash window must
    checkpoint together. Restore-and-continue parity test.
12. **VRAM paging cliff.** Their log hit 610 MiB free at request start on
    this box. Reserve >= 1024 MiB + `Prefer No Sysmem Fallback`.
13. **Windows commit + pinning startup.** 116 s for 50 GB measured;
    pin-by-need caps it at ~15 s. Fixed pagefile >= 16 GB.
14. **Lossy steps may not pass the gate** (HC Q8, dense requant, K8V4,
    SJ-KVaRN, int8 prefill MMA). Each independently reversible and gated.
15. **Speculation may not pay.** P8a measures before P11 builds.
16. **Unlock stability.** P12 soak; stock-rate fallback automatic.

---

## 17. Benchmark protocol

- Warm-up discarded, >= 2 measured runs, report mean AND spread.
- `gdn_recur` is the CPU-clock tell. After P4b it drops to ~2 ms;
  recalibrate the reject threshold then. The `cpu probe` is noise
  (731-1788 ns within one run); do not gate on it.
- Parity gates every round: `fnx_vtest --type all` spikes EXACT;
  `fnx_fwd` RMS and top-20; `fnx_infer` greedy ids.
- Kernel tests: non-multiple-of-8 rows, GQA groups 1/2/3/12, contexts
  crossing tile boundaries, every autotuned R, **QSA_ROWS memcmp at
  T=1..4**, **rotation ownership >10,000 exchanges + fault injection**.
- Diagnostics: phase ms, sub ms, gemv stage ms + groups, **GB/s per dense
  shape split by BIG vs SMALL**, moe cpu traffic + GB/s + **c/elem**,
  **pinned GiB**, **PCIe GB/s and f**, **cache hit rate**, **swaps/window
  and rotated bytes avoided**, **segment map/free**, KV copy busy %.
- Compare against Strata and llama.cpp on the same IQ3_S files, same
  machine, **tail skip and route prior OFF in both**.

### 17b. The KL yardstick
Fixed set: 5 x 1000 tokens (code, docs, English prose, multilingual, agent
transcript). Teacher-forced through the real verify windows, experts on
CPU (one VRAM slot), no adaptation, no PCIe share, FP16 K/V. Per position
record the next token's logprob and the top-64 distribution. Report top-1
agreement, mean KL(ref||test), KL p99, perplexity.
Calibration: Q6_K_XL 94.6% / 0.033; Q4_K_XL 93.1% / 0.056; IQ3_S 87.7% /
0.144; tail-skip 97.3% / 0.0126; **KVA 0.018-0.020 vs a 0.0013-0.0032 floor**.
**Budget: HC Q8 above 99% top-1 and below KL 0.005 vs the current build.**

### 17c. Synthetic acceptance
`fnx_infer --synth-width k --synth-accept L`. Also support a constant
conditional p from a target mean length (solve `p + p^2 + ... + p^k = L-1`).
**Gates P11.**

### 17d. NEW — GDN decay-horizon probe (`fnx_bench --decay`)
Dump `gg[L][h][t] = softplus(alpha + dt) * ssm_a` for a real 32K prompt,
all 36 GDN layers x 48 heads. Compute the cumulative log-decay
`Lambda(t,T) = sum_{s=t+1..T} gg[s]` (gg is negative). Report **H**, the
smallest horizon where `exp(Lambda) < 2^-149` (fp32 subnormal floor), per
layer/head and the max.
Why it matters (§6g.3): `||dS_t|| <= dec_t * ||dS_{t-1}||`, so a wrong
starting state converges to the identical fp32 state after H tokens.
- If H is small (< ~16K): the GDN state is **exactly reconstructible from
  H tokens of history**, and it is **self-healing** against a corrupted
  value. Bounds any future prompt approximation's GDN error to zero.
- If H is large (> 100K): neither property is useful; record it and move on.
**This is the measurement that tells us how much of KVA could ever have
been made exact. It does NOT make KVA lossless — QSA has no decay (§6g.4).**

---

## 18. Windows / machine checklist

- BIOS: XMP DDR4-3600, FCLK 1800 (1:1). **Verify with `fnx_bench --ram`.**
- Ultimate Performance power plan; HIGH_PRIORITY_CLASS.
- NVIDIA panel: CUDA - Sysmem Fallback Policy = **Prefer No Sysmem
  Fallback**; Power = Prefer maximum performance.
- Defender exclusion + indexing off for the model folder.
- **Fixed pagefile >= 16 GB.** Check commit before pinning.
- Close GPU apps; refuse to start if free VRAM < preset.
- TDR: decode graphs ~25 ms safe; prefill kernels chunked < 100 ms.
- Do NOT enable "Lock pages in memory" expecting large pages (err 1450).
- `cudaDeviceSetLimit(cudaLimitStackSize, 0)` at init: **+67 MB**.
- Arena: `VirtualAlloc` + working-set raise, 4 KB pages, 4 readers. Then
  sliced pin-by-need AFTER dense upload. **One range per expert tensor.**
- Threads: 11 workers on logical 2,4,...,22, host on 0.
- Task Scheduler: Priority = Normal, "Run with highest privileges"
  (their measurement: 0.05 GiB/s load with the defaults vs 1.42 with both).
- Unavailable: monitor on the motherboard (no iGPU on the 5900X).

---

## 19. Source layout

```
src/core/    model_spec, quant_ref, log, expert_arena (sliced pin-by-need),
             thread_pool, config, autotune_profile (persisted, deterministic)
src/cpu/     vec_dot_avx2 (7 formats, multi-acc, pshufb grid pages),
             iq_grids, tokenizer, bpe, unicode (vendored)
src/cuda/    gemv_quant.cu (dense pool + groups + MoE cache/kernels), gpu_mat
             [P4c] expert_segments.cu (N x cudaMalloc + per-expert ptr table,
                                       fail-closed resize)
                   dma_ring.cu, pcie_tier.cu (3 copies/expert),
                   admission.cu (evict-now / admit-on-landing),
                   exchange_rotate.cu (7 size classes, ownership atomics)
             [P4b] gemv_rows.cu (R rows/warp, 16B smem staging, I2F trick,
                                 merged group kernel)
             [P5]  graphs.cu, hc_fused.cu (Q8), gdn_recurrent.cu, router.cu,
                   sampler.cu, handshake.cu, dev_counters.cu
             [P3b] hadamard.cu (WHT256, self-inverse),
                   flash_decode.cu (group-12 tile, padded stride, Q8 direct)
             [P8]  gemm_mma.cu (fused grouped, int8 option),
                   flash_prefill.cu (FA2 m16n8k16 + cp.async),
                   prefill_scratch.cu, prefill_liveness.cpp
             [P9]  qsa_indexer.cu, qsa_rows.cu (6-shuffle scatter),
                   qsa_topk2.cu (error-bound two-pass),
                   flash_sparse.cu, kv_arena.cu, strip_stage.cu
src/engine/  forward.cpp, infer_context, [P6] state.cpp (async ckpt),
             ple_io.cpp, [P8] spec_ngram.cpp, [P11] spec_mtp.cpp,
             [P7] server.cpp, chat_template.cpp, tool_parse.cpp
apps/        fnx_fwd, fnx_infer (+ --synth-width/--synth-accept),
             fnx_vtest, fnx_meta, fnx_pack,
             fnx_bench (--gemv --rows --ram --gemm --decay --qsa-rows),
             fnx_quality (KL yardstick)
```
Vendored MIT with attribution: ggml block structs + grid tables, scalar
reference dequant, llama.cpp `unicode.cpp/.h`. Everything on the hot path
hand-written. **No Python at build time or run time.**

Build: nvcc `-arch=sm_86 -O3 -use_fast_math -std=c++20 -lineinfo
-Xptxas=-v,-O3`; MSVC `/std:c++20 /O2 /arch:AVX2 /GL /fp:fast`
(parity/reference `/fp:precise`), `/LTCG`, `/STACK:8388608`.

---

## 20. Documents received / still needed

**Received and mined:** Strata_Engine_DETAILS.md, Strata_HOW_IT_WORKS.md,
Strata_QUANTS.md, Strata_SETTINGS.md, **Strata-Paper.pdf**, **Strata_KVA.md**,
**Strata_QSAROWS.md**, **Strata_EXCHANGE_ROTATION.md**,
**Strata_VRAM_ELASTIC.md**, strata-iq3_s.json, strata_log.txt,
Tiny_infer.pdf, llamAmpere_speculative.md,
llamAmpere_KV-cache-quantization.md, llamAmpere_kv-stream.md,
Flash_Attention.pdf.

**Still needed:**
- **DFlash2 pack details**: layer count, hidden width, trained block size,
  confidence head presence, selector table layout.
- Per-phase source, on request:
  - P4c: the pin-by-need ranker; the PCIe ring's DMA issue path;
    `ADAPT_FETCH` admission; `exchange_storage_test.cpp` and
    `file_expert_source_test.cpp --rotation-gpu` (the ownership fixtures).
  - P4b: TinyInfer's R-rows kernel + autotuner; Strata's `B6_MMVQ_ROWS`
    and `native_mmvq_il`; ggml's AVX2 IQ3_XXS grid lookup (to beat).
  - P5: `nv_defaults.hpp`, verify-window capture, device pos/n_kv plumbing.
  - P8: the fused grouped prompt kernel; `--prefill-head-alias`;
    `ngram-mod` hasher.
  - P9: **`qsa_select.cu`'s `block_scores_rows_kernel<NQ>`** (the scatter);
    `qsa_two_pass.hpp` (the bound and re-score rule);
    `qsa_rows_bench` (the parity fixture); strip staging; `SJ_FILL`.
  - P11: `spec-draft-vocab-map` d2t construction + `atxr_24576_h2048.txt`;
    the adaptive-depth hysteresis controller.