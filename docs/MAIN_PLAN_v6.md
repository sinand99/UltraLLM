# MAIN_PLAN.md — fnx: Qwen3.8-Flash-Next engine for OMP
# v6 FINAL — execution-ordered, gain-ranked, scope-cut for a ~5-week build
# Supersedes plan1, plan2_updated, MAIN_PLAN v3/v4/v5
# 2026-11-23

GOAL: a fast, OMP-usable 262K engine on this box. Beat Strata where it
matters. No quality sacrifice. Guaranteed big wins first, micro ones last.

---

## 0. Corrections that changed the plan

1. "24.7 GB/s is the machine's expert bandwidth" — WRONG, it is our kernel.
2. "CPU and GPU cannot overlap" — WRONG, PCIe-streamed and CPU-computed
   experts do overlap.
3. "cudaHostRegister is catastrophic" — MIS-ATTRIBUTED. The 22:45 log shows
   `resident=0.00 GB, fallback=33816`: dense VRAM allocation failed AFTER
   pinning. Pin-by-need after dense upload is a prerequisite, not a hazard.
4. "The whole-step graph fixes dense" — WRONG. Dense kernel is ~18 ms at
   194 GB/s (34% of peak). The graph removes only ~8 ms of submit.
5. "Strata's CPU hits 94-100% of RAM so we have 2x headroom" — WRONG FOR
   OUR FORMAT. That table is K-quants. Paper Finding 7: i-quants are
   ARITHMETIC-bound at ~5 GB/s/core. We are at 2.25 GB/s/core on AVX2 =
   ~90% of their vector-width-normalised rate. Accumulators buy 15-25%,
   not 2x. Consequence: PCIe fraction rises to ~0.51 and the split is
   worth -12 ms, not -4.5.
6. Small dense kernels are LATENCY-bound even in Strata (HC 0.67 GB:
   1.0 ms bound / 4.0 measured). HC Q8's value is the 593 MB it frees.
7. Prefill is launch- then compute-bound, NOT transfer-bound (4.2 GB/s
   needed vs 25 available at chunk 8192).
8. **NEW — "ubatch 16384 on an 8 GB card" was fantasy.** Measured on an
   8151 MiB Windows AVX2 card: chunk 2048 with head-alias, and every chunk
   above 768 without it needed 0 MiB free. Plan for 2048, stretch 4096.
   Autotune the ladder by allocating, do not predict.
9. **NEW — the 9.5 ms/token "gap" is three uninstrumented loops**, not
   mystery overhead. See §2. This is the cheapest big win on the board.
10. **NEW — multi-column dense GEMV is a PREREQUISITE for speculation**,
    not an optimization. Without weight-load reuse across verify columns,
    a k=3 window costs 3x the dense read and speculation gains nothing.

---

## 1. Machine, model, baseline

| | |
|---|---|
| CPU | Ryzen 9 5900X, 12C/24T, 2 CCDs x 6 x 32 MB L3, AVX2, no AVX-512/VNNI, no iGPU |
| RAM | 64 GB DDR4 dual-channel (XMP 3600 / FCLK 1800 — VERIFY) |
| GPU | RTX 3070 Ti 8 GB, sm_86 GA104, 48 SMs, GDDR6X 608 GB/s peak, WDDM, drives display |
| Stack | Windows, VS2026 + CUDA 13.4, C++20, no CMake/WSL/Docker/Python |
| Model | 125B / ~6B active, 48 layers, 512 experts (top-10 + 1 shared) |
| Pack | GSQ-RCO IQ3_S 54.8 GB + Q8_0 n-gram 54.4 GB |
| Ctx | 262,144 |

Verified shape: hidden 2560, vocab 248320, 12x(3 GDN + 1 QSA), QSA at
L3,7,...,47 (**L47 is QSA and is last**). GDN 16 QK x 128, 48 V x 128,
conv k=4, state 128x128 F32, qkv 10240, inner 6144, dt_rank 48.
QSA **24 Q / 2 KV x 256 => GQA group 12**, partial RoPE 64 theta 1e7,
indexer 4 Q x 128 / 1 shared K, top_k 2048. HC 4 streams (W=10240),
low-rank 320. PLE L1 only, ngram 3, 16 heads x 160, conv k=4 dil 3.
Expert avg **2.0465 MB measured**. 7 distinct expert sizes 1,510,400 to
2,662,400 B (matches EXCHANGE_ROTATION exactly).

**Measured baseline (22:30, 8-step mean, 4K, 53-token prompt):**
```
69.6 ms/token = 14.4 t/s
  dense       26.9   kernel ~18 @ 194 GB/s; h2d 3.7 launch 4.1 sync 0.2
  moe_routed  26.2   A 16.0 + B 7.6 + reduce 0.5 + rest 2.1
  gdn_recur    4.8
  head         1.6   521 MB @ 326 GB/s (54% of peak)
  gap         ~9.5   <-- see §2
expert cache 1062 / 2.15 GB / 43% hit; CPU traffic ~561 MB @ ~24 GB/s
prefill 53 tokens = 4471 ms = 11.9 t/s  (decode path, T=53 inner loops)
fwd parity: top1 MATCH, top20 17/20, logprob RMS 0.845685  ** GATE NOT MET **
```

---

## 2. The gap, attributed (DERIVED — this picks the next step)

Sub-timers cover 60.5 ms of 69.6. The remaining 9.5 ms:

```
GDN conv, 36 layers, SINGLE-THREADED:
  for c in 0..10240: for t: for k in 0..4
    reads qkv[src][c], stride between taps = 10240*4 = 40,960 B
  40,960 cache lines/layer x 36 = 1.47M lines/token
  working set 4 x 40 KB = 160 KB/layer -> L2 hits ~12 cycles
  1.47M * 12 / 4.5e9                                   = 3.9 ms

silu inside that loop: 10240 scalar expf x 36 = 369K
  ~25 cycles each = 9.2M cycles                        = 2.0 ms

Act allocations: v.assign(n, 0.0f) per layer for every buffer
  GDN 131 KB x 36 + QSA 129 KB x 12 + MoE part/hb 128 KB x 48
  ~12 MB malloc+memset/token, ~2000 allocations        = 1.6 ms

PLE conv (L1, dil 3, hist 9)                           = 0.5 ms
misc (embed dequant, logits assign, logging)           = 1.5 ms
                                                 total ~9.5 ms  ✓
```

Fix: transpose `ssm_conv1d`/`ple_conv1d` to `[K][C]` once at load; the
inner loop becomes 4 contiguous 8-wide mul+add per channel block =
184K ops/token = **0.04 ms**. Vectorize silu. Grow-only scratch.
**~200 lines, -7.4 ms, bit-exact, no dependency, no architecture change.**

---

## 3. RANKED OPTIMIZATIONS

Gain x confidence. LOW = uncertain magnitude or <2 ms; do last or never.
Effort in focused days.

| # | Optimization | Gain | Conf | Days | Phase |
|---|---|---|---|---|---|
| 1 | Transposed + vectorized GDN/PLE conv | **-4 ms** | HIGH | 0.5 | **G** |
| 2 | Vectorized silu/sigmoid on hot loops | **-2 ms** | HIGH | 0.5 | **G** |
| 3 | Grow-only scratch, no per-token malloc | **-1.4 ms** | HIGH | 0.5 | **G** |
| 4 | PCIe miss tier f~0.51 + pin-by-need | **-12 ms** | HIGH | 3 | **C** |
| 5 | Adaptive admission + evict-now/admit-landed | **-4 ms** | HIGH | 1.5 | **C** |
| 6 | R-rows + hoisted 16B loads + I2F trick, T=1 | **-9 ms** | MED-HIGH | 4 | **B** |
| 7 | Vectorized GDN inner loop (4 fp64 acc) | -2.8 ms | HIGH | 0.5 | G |
| 8 | Head-alias overlaid + pinned source | **2.3x prefill** | HIGH | 1.5 | **P8** |
| 9 | Prefill dense+expert GEMM | **9 -> 400-600 t/s** | HIGH | 1-5 | **P8** |
| 10 | Prefix cache: root+tail+spread+rewind-keep | **TTFT min->s** | HIGH | 2.5 | **P6** |
| 11 | HC Q8_0 (+593 MB -> +290 experts) | -3 ms | HIGH | 1 | C |
| 12 | Small CPU->GPU fusion + section graphs | -5 ms | MED-HIGH | 3 | P5a |
| 13 | PLE direct-IO + row LRU | -0.3 ms, unblocks 262K | HIGH | 1.5 | P6 |
| 14 | Q8 KV + Hadamard + FA-decode | enables 262K | HIGH | 3 | P9 |
| 15 | QSA indexer + exact top-2048 | enables 262K | HIGH | 3 | P9 |
| 16 | Merged group kernel (N launches -> 1) | -0.5 ms | HIGH | 0.5 | B |
| 17 | OMP server | required | HIGH | 3 | P7 |
| 18 | Exchange rotation (7 sizes, 64 swaps) | -1.5 ms | **LOW** | 1.5 | defer |
| 19 | Batched DMA (cudaMemcpyBatchAsync) | -0.8 ms | **LOW** | 0.3 | defer |
| 20 | Segmented elastic cache | bigger chunk? | **LOW** | 1.5 | defer |
| 21 | Whole-step graph + device GDN + handshake | -8 ms | HIGH | **8** | **P5b** |
| 22 | Multi-column q8_1 dense GEMV | spec prereq | HIGH | 2.5 | defer |
| 23 | ngram drafter (24-64) | 2.5-3.5x copy | MED-HIGH | 1.5 | defer |
| 24 | QSA_ROWS 6-shuffle scatter | -1.3 ms @262K | **LOW** | 1 | defer |
| 25 | Two-pass exact top-k | +5% @256K | **LOW** | 1 | defer |
| 26 | MTP / DFlash2 drafter | 1.2-1.35x | **LOW** | 4 | defer |
| 27 | GDN decay-horizon probe | knowledge | **LOW** | 0.3 | defer |
| 28 | CPU vision | feature | HIGH | 2 | defer |
| 29 | Dense requant / K8V4 / SJ-KVaRN | -2 ms + VRAM | **LOW** | 2 | defer |
| 30 | UEFI tensor unlock | +10-25% prefill | **LOW** | 1 | defer |

### Why 18-20 are LOW despite good writeups
- **Rotation**: measured on a 44%-cache card, ours is 5.3%. Direction says
  it helps more, but 911 MB of pinned spares competes with pin-by-need's
  6 GB. Do only if C's measured submission cost is high.
- **Batched DMA**: -83% host submission but **-1.3% transfer**, and their
  own full-model screen was 30.3 vs 30.0 tok/s. No established gain.
- **Elastic cache**: their own elastic-encoder A/B was **0.978, slower in
  4 of 5 pairs**. Do only if the chunk ladder proves it buys a chunk step.

### #21 is the honest tradeoff
Items 1-17 land ~36 t/s. #21 lands ~43. It is 8 days for 7 t/s.
**Ship at P5a, measure, then decide.** See §7.

---

## 4. NEXT STEP — phase G, one commit

Add the missing sub-timers FIRST (conv, silu, alloc) so §2 is proved.

**G.1 Transpose conv weights at load** (into `g_flat_cache`):
```cpp
static std::vector<float> conv_transpose(const std::vector<float>& w,
                                         int64_t C, int64_t K) {
    std::vector<float> t((size_t)C * K);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t c = 0; c < C; ++c)
            t[(size_t)k * C + c] = w[(size_t)c * K + k];
    return t;
}
```

**G.2 One conv routine for GDN (dil 1) and PLE (dil 3):**
```cpp
// Bit-exact vs the scalar loop: same k-ascending order, mul+add NOT fma,
// skipped taps contribute nothing exactly as the scalar branch did.
static void conv_rows(const float* wT, int64_t C, int64_t K,
                      const float* const* srcs, float* dst) {
    int64_t c = 0;
    for (; c + 8 <= C; c += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int64_t k = 0; k < K; ++k) {
            if (!srcs[k]) continue;
            acc = _mm256_add_ps(acc, _mm256_mul_ps(
                      _mm256_loadu_ps(wT + k * C + c),
                      _mm256_loadu_ps(srcs[k] + c)));
        }
        _mm256_storeu_ps(dst + c, acc);
    }
    for (; c < C; ++c) {
        float acc = 0.f;
        for (int64_t k = 0; k < K; ++k)
            if (srcs[k]) acc += wT[(size_t)k * C + c] * srcs[k][c];
        dst[c] = acc;
    }
}
```
Caller resolves K row pointers once per t:
GDN `src = t + k - (K-1)`; PLE `src = t - (K-1-k)*dil`.
Then `conv_rows`, then `silu_inplace(dst, C)`. `parallel_for` over channel
blocks when T > 1.

**G.3 Grow-only scratch.** Fully-written before read: qkv, z, al, be, gg,
conv, qn, kn, o, Qf, Kf, Vf, q, k, v, g, ao, sc, part, hb. Only MoE `acc`
needs zeroing. Hoist to per-forward scratch sized to max-T-seen; never
shrink, never re-zero.

**G.4 Vectorized GDN inner loop** (#7): 4 fp64 accumulators + one hsum
instead of a 128-deep serial fp64 chain. Rounding change — re-baseline.

**GATE:** vtest spikes EXACT; fwd RMS **0.845685 unchanged** for G.1-G.3
(bit-exact) and re-baselined for G.4; top-20 17/20; the 8 generated ids
identical; new sub-timers show conv+silu+alloc falling from ~7.5 to <0.5 ms.
**Expected 69.6 -> 62 ms = 16 t/s (G.1-3), -> 59 ms = 17 t/s (with G.4).**
If RMS moves on G.1-G.3 the transpose is wrong. Hard stop, not re-baseline.

---

## 5. PHASE PLAN — execution order

### Track A: decode speed (14 days, 14.4 -> ~36 t/s)

**G — gap kill (2 days).** §4. -7.4 ms guaranteed + -2.8 ms GDN.
No dependency. Do it first.

**C — CPU/GPU split (5.5 days).** The largest remaining lever, pure plumbing.
- C.1 Pin-by-need: dense upload FIRST, verify `resident > 0`, check Windows
  commit (fixed pagefile >= 16 GB), then pin ~6 GB of profile-ranked
  non-resident experts in slices, holding 640 then 160 MiB back.
  **One expert tensor = one pinned range. 3 DMA copies per expert, never
  one spanning ranges** (Paper Finding 13). Pinning all 50 GB took 116 s
  in our own log and starves WDDM (confirmed again by PREFILL_HEAD_ALIAS's
  port check needing `ARENA_PIN_GIB=auto`).
- C.2 PCIe miss ring, f autotuned. Derivation: CPU is arithmetic-bound so
  DMA and CPU compute are independent resources.
  `274 misses x 2.0465 MB; CPU 274(1-f)/24 GB/s, PCIe 274f/25 GB/s;
   equal at f = 25/49 = 0.51 -> both 11.5 ms (CPU-only 23.4)`.
  Strata measured 0.55 for i-quants, 0.20 for Q2_0. **Issue as DMA from the
  CPU thread the moment it plans the layer, NOT as a copy kernel** (their
  Finding 9: a copy kernel sat on the GPU critical path and >20% of misses
  made decoding slower). GPU computes cached experts first, streamed on landing.
- C.3 Adaptive admission: admit a streamed miss routed >= 1.00 and 0.50
  more than the least-routed resident the window did not route. Apply 2
  windows late. **Evict immediately, admit only when the copy lands**
  (their F10: 91.7 -> 94.4). Their Fig 3: profile 0.50 -> adaptive 0.72.
  Ours 43% -> target 58%. **Admission MOVES the ring pointer into the cache
  slot; never hold the same expert twice** (the DISJOINT principle).
- C.4 HC BF16 -> Q8_0: 1265 -> 672 MB/token, frees **593 MB => +290 experts**.
  Value is the VRAM, not the bytes (HC is latency-bound). KL-gated.
- C.5 `cudaDeviceSetLimit(cudaLimitStackSize, 0)` at init: **+67 MB free**
  (1024 B x 1536 x 48 SM reserved, regrows to actual). One API call.
GATE: 24 t/s @4K; hit >= 55%; pinned GiB / PCIe GB/s / f logged;
startup < 40 s; `resident > 0` verified after every allocation phase.

**B — dense GEMV (4.5 days).** We are at 194 GB/s = 34% of peak.
- B.1 R rows/warp, R in {1,2,4}, **FP32 x** (bit-exact per row).
- B.2 Hoisted 16-byte loads: stage the block header into smem with `uint4`,
  keep the per-lane byte pattern. Their `MMVQ_IL_PF` confirms this is
  **Q6_K-specific** — which is 1.75 GiB of our pack incl. the 521 MB head.
- B.3 Exponent-trick int->float for Q4_K/Q5_K/Q6_K:
  `f = bitcast(0x4B000000u|q6) - 8388640.0f; w = dsc*f - dsc32`.
  LOP3+FMA replaces I2F+SUB+MUL+MUL. I2F is quarter-rate on Ampere.
  NOT for IQ4_NL/IQ4_XS (non-uniform grid).
- B.4 Merged group kernel: `blockIdx.y` selects the tensor, format uniform
  per block, no divergence. ~641 launches -> ~193.
- B.5 **Autotune with their discipline, verbatim**: table indexed by
  [type][row-class], classes `<2048 / 4096 / 8192 / 12288 / >12288`.
  Interleaved rounds, medians, **>=3% to switch, disagreeing shapes -> 0,
  unmeasured class copies its neighbour below.** Their Ada table flipped
  10-14 of 20 entries between runs of the same card — noise is real.
  ~20 distinct shapes x 3 R x 2 variants x 100 calls ~= 0.3 s at load.
  Persist the table; deterministic across runs.
GATE: 28 t/s @4K; big dense shapes >= 400 GB/s reported per shape;
vtest EXACT; RMS re-baselined and recorded.

**P5a — small CPU->GPU fusion + section graphs (3 days).**
Move only the tiny arithmetic that sits between GEMVs: hc_norm (4x2560
rms), silu(320), hc_combine (4x2560), GDN prologue/epilogue, router
softmax+top-10, shexp silu. ~400 lines of simple kernels. Then capture a
graph per *section* (hc_mix becomes 5 nodes, GDN dense becomes 3).
~480 launches -> ~150. Does NOT require device GDN state or the MoE
handshake — that is P5b.
GATE: ~36 t/s @4K; gap <= 2.5 ms; launches/token logged.

### Track B: OMP usable (11 days)

**P6 — prefix cache + PLE IO (4 days).** The product win. Their installed
config on THIS box logged `conversation cache off: not enough free RAM`.
**We will have it and they do not.**
- Checkpoint = {QSA KV len+cells, indexer pool len, GDN states 113 MB,
  conv 4.4 MB, PLE history 0.37 MB, last-3-token window, token count}.
- Rolling-hash the prompt in 1K blocks; longest checkpointed prefix;
  restore; prefill the suffix only.
- **Four eviction/placement policies, all cheap and exact:**
  root pin (system prompt, never dropped);
  **near-tail** (one extra mark at the first chunk boundary within one
  chunk of the prompt end, **evicted first**, never splits chunks);
  **spread** (evict the mark whose removal leaves the smallest gap —
  measured 40.0 s -> 10.2 s on a rewritten-turn resume);
  **rewind-keep N** (client strips reasoning and resumes <= N tokens back
  -> rewind the live session, do not park; avoids a full KV copy).
  **OMP strips reasoning. rewind-keep is written for our client.**
- Checkpoint at turn boundaries (last 2), document boundaries (pinned),
  and assistant-turn start (= the rewind target).
- PLE: IOCP direct-IO on the Q8 shard + row LRU + hot-set preload.
GATE: cached-turn TTFT < 2.5 s on a 100K conversation; >= 95% cached_tokens
on append-only; restore-and-continue parity.

**P8 — prefill (5 days).** Currently 11.9 t/s. A 10K system prompt would
take 14 minutes. **Not optional.**
- P8.1 **Head-alias, done better than theirs.** Their measured 2.33x on a
  29.8K cold prompt on an 8 GB Windows AVX2 card. Two fixes:
  (a) **overlay prompt scratch INTO the head's allocation**, never free it
      -> no address change, no graph invalidation, their only hard failure
      mode removed;
  (b) **pin the head's 521 MB host source** -> reload ~21 ms not their
      255 ms pageable. That flips their own cost table (they lost 640 ms
      on reads <= 64 tokens; ~90% of it was the pageable reload).
  (c) **threshold on fresh tokens** (~384). Below: keep the head.
- P8.2 Chunk ladder **2048 / 1536 / 1024 / 512**, picked by what actually
  allocates with 512 MiB spare. Do not predict; their 8 GB card got 2048.
- P8.3 Dense + expert GEMM. **DECISION POINT:**
  **Option A (recommended for schedule):** dequant experts to FP16 into a
  ring, cuBLASLt GEMM. ~1 day, ~80% of the fused-kernel speed (their FP16
  path is what the fused int8 kernels beat by 16-22%). Costs one DLL and
  breaks the "no cuBLAS at runtime" rule from plan1.
  **Option B (pure):** hand `mma.sync.m16n8k16.f32.f16.f16.f32` + `cp.async`
  grouped GEMM with fused dequant. ~5 days, no new dependency.
  Same interface either way (`gemm_prefill` behind one function pointer),
  so A now and B later is a clean swap.
- P8.4 Multi-column dense GEMV over the chunk (one weight read, T dots).
  This alone takes prefill dense from 53x to ~1x.
GATE: 400-600 t/s @32K; head reload < 40 ms; chunk ladder logged with free
VRAM at each step; never 0 MiB free during decode.

**P7 — OMP server (3 days).** OpenAI Chat Completions + Anthropic Messages,
`/v1/models`, SSE with `reasoning_content`, tool-call parsing,
`thinking_token_budget`, `reasoning_effort` low/medium/xhigh,
abort-on-disconnect with rollback, `cached_tokens`, token-healing SSE.
Tool-parsing hardening (their 98.3% vs 92.9% on 1,462 agent turns): recover
a **declared** tool's call written as `<parameter=NAME>`, as JSON inside a
tool call, as a bare function block, or with a drifted envelope. Never
guess names. Never run an undeclared tool — return it as text with
`rejected_tool_calls`. Repair only array/object arguments.
GATE: full OMP coding session end to end.

### Track C: 262K (6 days)

**P9.** Q8_0 KV + Hadamard WHT256 (self-inverse, H·H = n·I, one butterfly,
8 stages x 128 adds). `flash_decode`: group-12 shared K/V tile, online
softmax, split-K, **native Q8 reads — never F16-expand** (llamAmpere
measured the fallback at **8.7x slower at 39K**, O(n^1.7)).
**Pad the row stride to 257** — Dh=256 floats gives bank = (r*256+i)%32 = i
for every r, so 32 lanes walking their own rows collide 32-way. Our GEMV is
conflict-free at stride 32; do NOT carry that assumption here.
Q8 KV first: an FP32 64-step tile is 128 KB > 100 KB smem/SM; Q8 is 34.8 KB.
Indexer + exact top-2048 (4 Q heads x 128, mean-pool 4, ReLU-sum/sqrt(128)).
FP16 pools fully VRAM-resident (201 MB, ~0.4 ms/token).
**Ship correct-but-simple gather attention first**; block-major sparse FA
is the optimization, not the correctness path.
GATE: needle pass @262K; cold 262K < 8 min; KV <= 3.42 GB.

### Deferred (explicit, with the reason)

| Item | Reason to defer |
|---|---|
| **P5b whole-step graph** | -8 ms for 8 days. Decide after P5a measures. |
| Multi-column q8_1 GEMV | Only needed for speculation; ~1e-4 rounding, gated |
| ngram / MTP / DFlash2 | Needs the above first. 1.2-3.5x but +4-8 days |
| Exchange rotation | LOW: 911 MB pinned competes with pin-by-need |
| Batched DMA | LOW: their own model screen showed no gain |
| Elastic segmented cache | LOW: their own A/B was 0.978 (slower) |
| QSA_ROWS scatter | LOW: only matters at 131K+ with a verify window |
| Two-pass top-k | LOW: +5% on a 3090 at 256K |
| GDN decay probe | LOW: knowledge, no perf payoff |
| CPU vision | Feature, not speed. Not needed for coding |
| Dense requant / K8V4 / SJ-KVaRN | LOW: quality gate, -2 ms |
| UEFI unlock | LOW: never measured on a 3070 Ti |

### HARD REJECTED — do not re-attempt

| | Evidence |
|---|---|
| ROUTE_TAIL_SKIP (any rank) | KL 0.0126, top-1 97.3%; **user saw looping in OMP** |
| ROUTE_PRIOR (any weight) | 4.5/10 agent tasks vs 5.6/10; owner reverted the default |
| **KVA (any split)** | split-24 agents **0/10**, dropped records, invented row; split-36 KL 0.018-0.020 vs a 0.0013-0.0032 floor. **No lossless form exists**: the HC residual is one shared chain, so skipping any MoE corrupts every downstream input. GDN error contracts (`||dS_t|| <= dec_t*||dS_{t-1}||`) so a long exact tail makes the GDN state bit-exact — but QSA K/V has no decay and stays wrong forever, and making QSA exact needs the GDN MoE we skipped. Circular. |
| mb-MTP | "mode-biased acceptance can change output" |
| LSA / D-LSA selection | "do not establish a validated superiority claim"; all Holm-adjusted p=1 |
| Checkpoint-grid patch | "changes chunk boundaries... failed its local paired numerical gate" |
| F16-expanded streamed attention | 8.7x slower at 39K |
| turbo2 K / low-bit K on GQA>=6 | refused in their own code; our GQA is 12 |
| Splitting a verify window into sub-groups | exact but **7% slower** (85.8 vs 91.8) |
| FS_SLOTS foresight reservation | "the smaller cache cost more than the slots returned in every box" |
| Per-GEMV CUDA graphs | **+9 ms/token measured here** |
| Pinned x/y staging for dense GEMV | **+5.3 ms/token measured here** |
| MoE down-only VRAM cache | **+6 ms/token measured here** |
| Expert-granular CPU parallelism | caps a layer at 10 experts vs 11 threads |
| Whole-arena cudaHostRegister | our 22:45 log: resident=0.00 GB, fallback=33816 |
| Pinning all 50 GB | our log: 116 s; their port check needed ARENA_PIN_GIB=auto |
| MEM_LARGE_PAGES | err 1450, both engines, this box |
| A DMA spanning two pinned ranges | their Finding 13 |
| Non-deterministic kernel-variant selection | their span tuner changes results run-to-run |

---

## 6. Memory map

**VRAM (8 GB, ~7.4 usable):**
| | GB |
|---|---|
| Dense, native format | 4.11 -> **3.52** after HC Q8 |
| GDN F32 states + conv + PLE history | 0.118 (host today -> VRAM in P5b) |
| Indexer pools FP16, 262K | 0.201 |
| KV resident tail 4096 x 12 x 1088 B | 0.054 |
| Workspace + graphs + DMA ring | 0.40 |
| **Expert cache (remainder, reserve >= 1024 MiB)** | **2.15 -> ~2.66** |
Free reclaims: stack-limit 0 (+67 MB), shared scratch pool, in-place
output transform. **Reserve 1024 MiB, not their 768** — their log hit
610 MiB free at request start on this box. NVIDIA panel:
`CUDA - Sysmem Fallback Policy = Prefer No Sysmem Fallback`.

**Prefill (P8):** head overlay 497 MiB + cache lend -> chunk **2048**
baseline, 4096 stretch. Autotune the ladder by allocating.

**RAM (64 GB):**
| | GB |
|---|---|
| Routed experts, 4 KB pages, working-set raised | 50.3 |
| — of which sliced-pinned by need | **~6** |
| **Pinned head host source (P8)** | **0.52** |
| Full Q8_0 KV + Hadamard, 262K | 3.42 |
| PLE row cache (raw 170 B Q8 blocks) | 1.5 |
| Session checkpoints | 0.3 |
| Prefill staging ring | 1.6 |
| Engine + IO + HTTP | 0.5 |
| Windows minimal | ~4 |
| **Total** | **~62.2** |
Fixed pagefile >= 16 GB. Every WDDM cudaMalloc and pinned byte is charged
to commit. Check commit BEFORE pinning.

---

## 7. Targets and the ship decision

| stage | ms/token | t/s | days cumulative |
|---|---|---|---|
| now | 69.6 | 14.4 | 0 |
| **G** gap kill | 62 | 16 | 2 |
| **G** + GDN inner | 59 | 17 | 2.5 |
| **C** split + adaptive + HC Q8 | 43 | 23 | 8 |
| **B** dense GEMV | 34 | 29 | 12.5 |
| **P5a** fusion + section graphs | **28** | **~36** | **15.5** |
| P5b whole-step graph (deferred) | 23 | ~43 | 23.5 |

| Metric | Target | Basis |
|---|---|---|
| Decode @4K after P5a | **34-38 t/s** | ladder |
| Decode @128K | 32-36 | +0.7 ms KV gather |
| Decode @262K | 30-35 | +1.05 ms KV + 0.4 ms indexer |
| **TTFT, cached OMP turn** | **0.8-2.5 s** | suffix-only + restore |
| Cold prefill @32K | **400-600 t/s** | head-alias + GEMM |
| Cold prefill @262K | 5-8 min | 3.15 PFLOP / ~8 TFLOP/s |
| Startup | < 40 s | 50 GB @ 3.5 GB/s + ~15 s pin-by-need |

**Prefill compute check:** 262,144 x 12 GFLOP = 3.15 PFLOP. 3070 Ti FP16
tensor with FP32 accum: 48 SM x 128 FMA/cycle x 2 x 1.7 GHz = 20.9 TFLOP/s
peak. Their 5070 achieves 15.6 = ~39% of its peak. At 39% of ours:
8.2 TFLOP/s => 680 t/s => 385 s. Transfer at chunk 8192 is 64 s.
**Compute dominates 6:1.**

**THE SHIP DECISION.** Strata measured **37.6 t/s** on this box (user
reports up to 45 in the monitor). P5a lands ~36 — parity. P5b lands ~43 —
ahead. That is 8 days for 7 t/s.

**Recommendation: ship at P5a + P6 + P7 + P8 + P9 (~27 days) and win on
TTFT instead of decode.** Their installed config on this machine logged
`conversation cache off: not enough free RAM to park conversations`. Our
P6 gives cached OMP turns in 0.8-2.5 s where theirs re-reads. For an agent
loop that is worth more than 7 t/s of decode. Then measure, and buy P5b
only if the decode gap actually bothers you.

**Structural edges we keep regardless:**
- Their cache here is 911 / 39.9% (MTP + vision + reserve eat the card).
  Ours can be ~1300 / ~58%.
- `CPU_IQ_ALL_EXACT1` (their sm_86 default) deliberately uses a slower
  exact-float-order row kernel (-11%/row on a 5600X). Our fp64 accumulation
  frees us to use the fastest kernel shape.
- We fix four of their known issues by design: deterministic variant
  selection, verify-width phase classification, fail-closed cache resize,
  and head-alias that cannot invalidate a graph.
- One model, one pack, no format dispatch, no server baggage, no Python.

---

## 8. Risks

1. **P1 parity gate not met (HIGHEST).** RMS **0.845685**, top-20 17/20,
   stable across every run. Candidates: HC 1/4 scaling / inject order, PLE
   signed-sqrt gate, GDN head<->group mapping, partial-RoPE layout, or the
   golden's own config. **Bisect with per-layer residual dumps at L0, L1
   (PLE), L3 (first QSA), L47 before P5a.** G.1-G.3 must not move it.
2. **QSA indexer absent.** Current attention is dense; correct only while
   n_kv <= 2048+tail. **Any test beyond ~2K tokens is silently wrong.**
3. **Adaptive admission may underdeliver.** Ladder assumes 43 -> 58%. Their
   +22 pp was at 4500 slots (18% of experts); ours is 1300 (5.3%) where
   churn is higher. Measure the hit curve on our own routing traces.
4. **Dense 400 GB/s is a target, not a measurement.** If B lands 300, we
   finish at ~32 t/s not 36.
5. **cuBLASLt decision (P8.3)** breaks a stated constraint. Choose explicitly.
6. **FA bank conflicts / tile sizing.** Dh=256 unpadded = 32-way conflict;
   FP32 K/V tiles do not fit smem. Both designed around, both need a
   kernel-level test.
7. **Streamed attention must read Q8 directly.** 8.7x penalty otherwise.
8. **VRAM paging cliff.** Their log hit 610 MiB free at request start here.
9. **Windows commit + pinning startup.** 116 s for 50 GB measured.
10. **Prefix-cache invalidation** — GDN + conv + PLE window must checkpoint
    together. Restore-and-continue parity test.

---

## 9. Gates and protocol

- Warm-up discarded, >= 2 measured runs, mean AND spread.
- `gdn_recur` is the CPU-clock tell; recalibrate after G.4. The `cpu probe`
  is noise (731-1788 ns within one run) — do not gate on it.
- Every round: `fnx_vtest --type all` spikes EXACT; `fnx_fwd` RMS + top-20;
  `fnx_infer` greedy ids.
- New kernel tests: non-multiple-of-8 rows, GQA groups 1/2/3/12, contexts
  crossing tile boundaries, every autotuned R.
- Diagnostics to keep: phase ms; **sub ms incl. conv/silu/alloc (new)**;
  gemv stage ms + groups; **GB/s per dense shape split BIG vs SMALL**;
  moe cpu traffic + GB/s + c/elem; **pinned GiB**; **PCIe GB/s and f**;
  **cache hit rate**; **launches/token**; KV copy busy %.
- Compare against Strata and llama.cpp on the same IQ3_S files, same
  machine, **tail skip and route prior OFF in both**.

**KL yardstick** (for HC Q8 and any gated change): 5 x 1000 tokens (code,
docs, English prose, multilingual, agent transcript), teacher-forced
through the real verify windows, experts on CPU (one VRAM slot), no
adaptation, no PCIe share, FP16 K/V. Record next-token logprob + top-64.
Report top-1 agreement, mean KL(ref||test), KL p99, perplexity.
Calibration: Q6_K_XL 94.6%/0.033; Q4_K_XL 93.1%/0.056; IQ3_S 87.7%/0.144;
tail-skip 97.3%/0.0126; KVA 0.018-0.020 vs a 0.0013-0.0032 floor.
**Budget: HC Q8 above 99% top-1 and below KL 0.005 vs the current build.**

---

## 10. Windows checklist

- BIOS XMP DDR4-3600, FCLK 1800 (1:1). Verify by probe.
- Ultimate Performance power plan; HIGH_PRIORITY_CLASS.
- NVIDIA: Sysmem Fallback = **Prefer No Sysmem Fallback**; Prefer max perf.
- Defender exclusion + indexing off for the model folder.
- **Fixed pagefile >= 16 GB.** Check commit before pinning.
- Close GPU apps; refuse to start if free VRAM < preset.
- TDR: decode graphs ~25 ms safe; prefill kernels chunked < 100 ms.
- Do NOT enable "Lock pages in memory" expecting large pages (err 1450).
- `cudaDeviceSetLimit(cudaLimitStackSize, 0)` at init: +67 MB.
- Arena: VirtualAlloc + working-set raise, 4 KB pages, 4 readers. Then
  sliced pin-by-need AFTER dense upload. One range per expert tensor.
- Threads: 11 workers on logical 2,4,...,22, host on 0.
- Task Scheduler: Priority = Normal, "Run with highest privileges"
  (their measurement: 0.05 GiB/s load with defaults vs 1.42 with both).
- Unavailable: monitor on motherboard (no iGPU on 5900X); Linux launch
  overhead (we pay WDDM's ~5.8 us/call vs ~2 us).

---

## 11. Source layout

```
src/core/    model_spec, quant_ref, log, expert_arena (sliced pin-by-need),
             thread_pool, config, autotune_profile (persisted, deterministic)
src/cpu/     vec_dot_avx2 (7 formats), iq_grids, conv_simd (G),
             scratch_pool (G), tokenizer, bpe, unicode (vendored)
src/cuda/    gemv_quant.cu (dense pool + groups + MoE cache/kernels), gpu_mat
             [C]  pin_ranker, dma_ring (3 copies/expert), admission
                  (evict-now / admit-landed / moves ring ptr), hc_q8
             [B]  gemv_rows.cu (R rows/warp, hoisted 16B, I2F trick,
                                merged group kernel), gemv_autotune
             [P5a] hc_fused.cu, gdn_prologue.cu, router.cu, section_graphs.cu
             [P8]  head_alias.cu (overlay + pinned source), chunk_ladder,
                   gemm_prefill (cuBLASLt OR mma.m16n8k16 + cp.async)
             [P9]  hadamard.cu (WHT256), flash_decode.cu (group-12,
                   padded stride 257, Q8 direct), qsa_indexer, qsa_topk
             [P5b] graphs.cu, gdn_recurrent.cu, sampler.cu, handshake.cu
src/engine/  forward.cpp, infer_context, [P6] state.cpp (root/tail/spread/
             rewind-keep), ple_io.cpp, [P7] server.cpp, chat_template.cpp,
             tool_parse.cpp
apps/        fnx_fwd, fnx_infer, fnx_vtest, fnx_meta, fnx_pack,
             fnx_bench (--gemv --rows --ram), fnx_quality (KL yardstick)
```
Vendored MIT with attribution: ggml block structs + grid tables, scalar
reference dequant, llama.cpp `unicode.cpp/.h`. Hot path hand-written.
**No Python at build or run time.**

Build: nvcc `-arch=sm_86 -O3 -use_fast_math -std=c++20 -lineinfo
-Xptxas=-v,-O3`; MSVC `/std:c++20 /O2 /arch:AVX2 /GL /fp:fast`
(parity/reference `/fp:precise`), `/LTCG`, `/STACK:8388608`.

---

## 12. All documents received

Strata: Engine_DETAILS, HOW_IT_WORKS, QUANTS, SETTINGS, Paper.pdf, KVA,
QSAROWS, EXCHANGE_ROTATION, VRAM_ELASTIC, **BATCHED_DMA**,
**DISJOINT_EXPERT_CACHE**, **MMVQ_IL_TABLE**, **PREFILL_HEAD_ALIAS**,
**PROMPT_CACHE_TAIL**, strata-iq3_s.json, strata_log.txt.
Other: Tiny_infer.pdf, llamAmpere_speculative, llamAmpere_KV-cache-
quantization, llamAmpere_kv-stream, Flash_Attention.pdf.
Ours: forward.cpp (5 revisions), gemv_quant.cu/.cuh (4 revisions),
vec_dot_avx2.cpp, model_spec.cpp/.h, quant_ref.cpp, expert_arena.h,
main.cpp (vtest), ~60 fnx_infer/fwd/vtest logs.

**Nothing further needed to execute G, C, B, P5a, P6, P7, P8, P9.**
Only if a deferred item is revived: DFlash2 pack layout (layers, width,
block size, confidence head, selector tables).