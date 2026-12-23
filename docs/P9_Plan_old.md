# P9_Plan.md — KV cache and attention
**Created:** 2026-12-13 · **Box:** Ryzen 9 5900X (12c/24t, AVX2) · 64 GB DDR4 · RTX 3070 Ti 8 GB (sm_86, 48 SM) · Windows/WDDM
**Model:** Qwen3.8-Flash-Next GSQ-RCO IQ3_S · 48 layers (36 GDN + 12 QSA) · E=2560 hc=4 W=10240 · 512 experts top-10
**QSA geometry:** Hq=24, Hkv=2, grp=12, Dh=256, kv_dim=512 · kpool=4, top_k=2048 cells -> 512 pools, dense-exact to 2051

> Living document. Check the boxes in §10 as work lands. Every number is tagged
> VERIFIED (measured here), DERIVED (arithmetic from our logs), VENDOR (Strata), or READ (from source).
> A number without a tag is a bug in this document.

---

## 0. Decisions locked

**Order (mandated):** P9a WHT256 -> P9b flash_decode -> P9d.1 bit-exact scan -> P9c streaming -> P9d.2/3.

**KV format policy:**
- **int8 (Q8_0) is the DEFAULT.** Already implemented and verified; stays opt-in only until P9b removes
  its decode penalty, then becomes the default.
- **K8V4 is OPTIONAL, behind `FNX_KV_K8V4=1`, default OFF.** VENDOR: 23% less KV memory than int8,
  more precise than q4_0 on long documents, but **prompts 2-5% slower**. It buys VRAM for experts at a
  speed cost. Decide by measurement (§7), not by the vendor's summary.
- **q4_0 is REJECTED for now.** VENDOR: perplexity +8-12% on long documents. Not worth 4% at 128K.

**Standing constraints (do not violate):**
- The MoE expert cache is NEVER shrunk. Weights -> head -> cache maximal -> everything else shrinks.
- FIND/REPLACE against read source only. No prose insertion points.
- Measure before code. One run must be able to falsify the claim.
- KL gates; RMS is reported (C30). 32/32 ids is one sample of a near-tie at position 22 (C31).
- Any attention-kernel change runs `--nan-sweep` AND `--replay-sweep` (C17: FA2 shipped broken because
  every benchmark prompt avoided a partial tail tile).

---

## 1. Baseline — VERIFIED 2026-12-13

    decode @53 ctx, 32 steps        71.3 ms mean = 14.04 t/s   (tier ON, autotune f 0.585)
    decode @3416 ctx, fp32 KV       qsa att 16.1-16.8 ms   idxmask 2.8-3.0 ms
    decode @3416 ctx, Q8 KV         qsa att 23.3-26.0 ms   wall 107-126 ms
    prefill 3416 @chunk 512         72.1-72.4 s = 47.4 t/s
    prefill 3416 @chunk 2048        63.4 s = 53.9 t/s   (REVERTED: costs 719.4 MB VRAM)
    expert cache @chunk 512         1295 experts / 2.62 GB, self-check 1.273e-11
    vramFree at decode              0.44-0.53 GB
    arena registered                44.00 GiB, tail 2906 MiB VirtualLock-only
    hot arena                       1050 experts / 2.15 GB, route coverage 40.3%

KV allocation — VERIFIED at 32768, DERIVED at 262144:

    format      B/row (kv_dim 512)   @32768      @262144
    fp32        2048                 1610.6 MB   12.88 GB   <- current default
    Q8_0        544                  427.8 MB    3.42 GB    <- implemented, opt-in
    K8V4        832 (DERIVED)        327.7 MB    2.62 GB    <- not built

Q8_0 codec: 34 B per 32 values = FP16 scale + 32 int8 (correction #14: NOT 36).
K8V4 DERIVED from our codec: K8 544 + V4 (512/32 x 18 = 288) = 832 B/row = 76.5% of 1088 -> 23.5% less.
Matches VENDOR "23% less". NOTE: Strata's generate.cpp:1191 says "816 B/cell" — a 16 B discrepancy
against our arithmetic. Resolve by reading kv_q4.hpp before sizing anything (§9).

qsa att scaling at max_ctx 32768, chunk 512 — VERIFIED, first long-context measurement:

    chunk  n_kv end   qsa att ms   delta    idxmask ms
    0      512        252.4        --       0.0
    1      1024       319.1        +66.7    0.0
    2      1536       386.6        +67.5    0.0
    3      2048       457.5        +70.9    0.0
    4      2560       508.2        +50.7    187.5
    5      3072       530.7        +22.5    223.5
    6      3416(T344) 389.0        --       167.8

Growth DECELERATES past the 2051 ceiling: dots saturate at 2048 cells, only the scan and score_pick
keep growing. Confirms C28 by measurement. idxmask is zero below the ceiling.

T-scaled workspace cost, maxT 512 -> 2048 — VERIFIED by per-mark VRAM census:

    gt_buf +132.1 MB · moe_pin_ensure +211.8 · FA2 +157.4 · rd_buf/HC-T +218.1  =  719.4 MB

That is why chunk 2048 was reverted. Post-P9 fix: tile these four, do not shrink the cache.

---

## 2. P9a — Hadamard WHT256

**Purpose:** outlier suppression so low-bit V becomes viable, and an enabler for the streaming tier.
VENDOR: `STRATA_IDX_FP16_CHECK` is annotated "the KV-streaming design's last question"
(prefill.cpp:5198) — rotation and FP16 pools are what make streaming affordable.

**What Strata does — READ:**

    kv_q4.cu:23    FWHT N=256: one warp per row, 8 values per lane in registers
    kv_q4.cu:179   "head_dim must be 256 (the Hadamard transform's size)"
    kv_q4.cu:186   fwht256_cuda(src, dst, n_rows, stream)
                   launch dim3(num_blocks), dim3(32, rows_per_block)
    layer.cpp:1235-1237   if (kv_rot) { fwht256(kcur); fwht256(vcur); }   before store
    layer.cpp:1277        if (kv_rot) fwht256(qcur)                       "<Hq,Hk> = <q,k>"
    layer.cpp:1306        if (kv_rot||hybrid) fwht256(attn)               "H is self-inverse"
    layer.cpp:1222-1226   K8V4 rotates V ONLY; scores pair unrotated q with unrotated INT8 K;
                          the output is rotated back after attention
    generate.cpp:4725     STRATA_KV_ROT=1 for INT8 is OPT-IN with a first-token KL gate

**Our Dh = 256 exactly.** No adaptation of the transform size.

**Build:**
1. `fwht256_kernel` + `fwht256_inplace` in gemv_quant.cu, one warp per row, 8 values/lane, scale
   convention copied from kv_q4.cu (read it, do not assume 1/sqrt(256) placement).
2. Three rotation sites, all conditional on the format flag: K/V before store, q before scores,
   attention output after. For K8V4: V and output only.
3. Host reference + 4-test parity harness, copied from `kv_q4_parity.cpp:44-180`:
   T1 FWHT256 CUDA vs exact host reference, max diff < 1e-5
   T2 self-inverse H*H*x == x
   T3 Q4_0 blocks bitwise vs host after rotation (K8V4 path)
   T4 dot invariance (H*q).(H*k) == q.k
4. **Park flag bit4 = rotated.** Strata guards the snapshot format:
   `conversation_snapshot.cpp:58  rotated = kv_rot && !kv_q4 && !kv_hybrid ? 16 : 0`
   with a test asserting BOTH mismatched restores are rejected (test:421-429). Our header has
   bit3 = Q8; rotation needs bit4 and `park_scatter` must refuse a rotated image into an unrotated
   state. Not optional — otherwise a park silently restores garbage.

**Gate:** 4/4 parity tests; KL <= 0.0080 and top-1 vs the unrotated arm at 3416; `--nan-sweep` 20/20
and `--replay-sweep` 20/20; park round-trip refuses both mismatch directions.

**Default:** rotation OFF until §7 decides the format. The transform lands first, gated.

---

## 3. P9b — flash_decode

**Measured need:** decode attention is CPU-only. `flash_decode` and `q8_dot` do not exist (grep).
Q8 KV costs **+7.5 ms/token** at 3416 ctx because `kv_row_f32` dequantizes 8 blocks per head slice
on the CPU. fp32 costs 16.1-16.8 ms over <=2048 selected cells x 24 heads x 256 dims x 12 layers
~= 302 M MACs — trivial on 48 SMs.

**Why the existing kernel cannot serve T=1 — READ from fa2_prefill_q8:**

    constexpr int GRP = 12, ST = 8;
    dim3 grid(Hkv, T), blk(GRP*32);
    smem = (GRP*DH*2 + ST*DH*2 + GRP*2)*4 = 24,664 B

At T=1 that is grid(2,1) = 2 blocks x 384 threads = 768 threads on 48 SMs, and it uploads the WHOLE
n_kv x row_bytes of K8 and V8 every call. Both fatal at decode.

**Strata's shape — READ. Two kernels, not one:**

    qsa_decode_attn.cu:729    attn_merge_kernel      <<<dim3(n_head, n_q), HD>>>
    qsa_decode_attn.cu:804    attn_merge_v2_kernel   (bitwise identical, batched loads)
    qsa_prompt_attn.cu:2383   qsa_decode_attn_split  — cells split among up to 20 blocks
    qsa_prompt_attn.cu:1031   decode_attn_merge_kernel <<<dim3(n_q, n_head), HD>>>
    layer.cpp:542             why-string "the split-K decode attention is off"

Partials are (part_acc, part_m, part_l) per chunk. Merge: M = fmaxf over chunks, then for each chunk
with m != -FLT_MAX rescale and add, IN CHUNK ORDER (deterministic). `qsa_merge_daily_parity` proves
v1 == v2 bit-for-bit. VENDOR measured: 600 cells 45.9/74.6/105/137 -> 28.6/32.8/33.5/33.3 us.

**Decisive structural fact:** it walks SELECTED cells (`ids, steps, cap`), not n_kv. That is why
Strata's prompt speed is flat with context (F11) and why work is bounded at 2048 cells even at 262K.

**Our design:**

    block   12 warps = 384 threads, one warp per query head in the group
    tile    32 timesteps, one lane per timestep -> 2 warp reductions per tile, not 12
    shared  32 x 272 B x 2 = 17.4 KB (Q8 head slice = 8 blocks x 34 B)
    grid    (Hkv=2, S); S chosen so 2*S >= 48 -> S=24 at 3416 (107 tiles / 24 ~= 4.5 each)
    merge   per-split (m,l,o) -> online-softmax combine, second small kernel
    stride  padded to 257 to kill bank conflicts (plan 7b.6)

**Reuse, do not reinvent:** lift the Q8 block dequant from `fa2_prefill_kernel<256,GRP,ST,true>`
verbatim so decode and prefill produce identical values. Prefill already passed its gate.

**Guard:** keep the CPU path for short context. The plan records GQA tiling WORSE at 128 ctx
(8.0 -> 12.6 us) and for group=1 (219 -> 269). Gate on n_kv >= threshold and grp > 1, measured once
and persisted.

**Gate:** `qsa att` <= 3 ms @3416 with Q8; KL + top-1 vs the CPU arm; a SHORT-CONTEXT arm proving the
guard; `--nan-sweep` and `--replay-sweep` both 20/20; merge v1 vs v2 bit-identical.

**Then:** Q8 KV becomes the default (it is currently opt-in only because of this penalty).

---

## 4. P9d.1 — the bit-exact O(n_kv) scan

Mostly subsumed by P9b: a GPU kernel over `ids` never visits unselected cells. But the CPU path stays
as the short-context fallback, so the hoist still matters there.

**Change:** in `qsa_body` (forward.cpp:3674) and `qsa_tiled` (3739), hoist the causal/mask test out of
the per-head loop, or walk only kept pools. NO arithmetic change.

**Gate:** bit-exact — KL identical to six digits, ids identical, `qsa att` down at 3416.
03-12 §9 item 1 called this "the next thing to scope"; the §1 scaling table now quantifies it.

---

## 5. P9c — KV streaming arena + strip staging

**Not on the critical path for 262K** (12-05: Q8 alone fits at 61.5 of 64 GB), but it is what unblocks
P7a bit0 and what buys VRAM back for experts.

**Strata's mechanism — READ:**

    kv_stream_resolve(map, pools, host, format, ids, steps, n_q, cap, ...)
    kv_stage_from_host(pools_of(stage, ident_table), host, ...)
    kv_unstage_to_host(...)
    prefill.cpp:1693  STRATA_KV_STAGE_OWN: staging pool gets its own allocation
                      instead of BORROWED EXPERT SLOTS
    prefill.cpp:4365  "Reuse one KV pool only after its last attention reader completes"
    layer.cpp:585     kv_host_alloc: STRATA_KV_HOST_REGISTER=1 register-first, 0 alloc-first
    layer.cpp:578     "cudaHostAlloc(Mapped) may pin at about 1 GiB in all, while
                      cudaHostRegister of ordinary memory is not capped there"

**One staging pool, borrowed from expert slots** — the same shape as the MoE borrow shipped today.
`ident_table` is its identity page table; `page_table`/`page_size` page the host copy.

**VENDOR sizing cross-check:** `--kv-streaming` costs "about 13.7 KB of RAM per context token
(1.7 GB at 128K)". DERIVED from our geometry: 2 x 544 B x 12 QSA layers = 13,056 B = 12.75 KB/token,
plus indexer pools -> ~13.7 KB. Matches. At 262144: 3.59 GB.
VENDOR: setup enables it from 64K when RAM has room; never under WSL. `--kv-resident 32768` is the
VRAM-resident window.

**Constraints fixed by the plan:**
- size the arena for MAX VERIFY WIDTH, not T=1 (7c.12)
- copy the union of needed 16-token strips over query rows and heads
- FAIL-CLOSED: "attention stops if a needed strip lacks a device copy" (7c.10)
- deterministic split selection, measured once and persisted (7c.11)

**Also here:** FP16 indexer pools. `STRATA_IDX_FP16_CHECK` rounds pooled keys to FP16 and re-selects
to prove the same cells are chosen. Halves indexer RAM: 50.4 MB @32K -> 25 MB; 0.19 GB @262K -> 0.1 GB.

**Depends on P9b** — the strip consumer is the decode kernel. Build order P9b -> P9c -> P7a bit0.

**Gate:** needle pass @262K; cold 262K < 8 min; arena refuses construction when scratch does not fit;
FP16-pool selection ids identical.

---

## 6. P9d.2/3 — two-pass exact top-k, then block-major sparse FA

**Strata's contract — READ (prefill.cpp:5093-5175):**
- `STRATA_SELECT_TWO_PASS=1`, fires when the call has >= `STRATA_SELECT_TWO_PASS_MIN` blocks
- single-pass TF32 for every block, re-score in 3xTF32 where the bound reaches the cut-off
- `STRATA_SELECT_TWO_PASS_CHECK=1` -> `qsa_two_pass_check(sel_scores, sel_ids, ref_sc, ref_ids, ...)`
  against `qsa_block_scores_tc`
- `qsa_two_pass_stats` reports `kStCalls`

Our `qsa_score_kernel` already uses `__fadd_rn`/`__fmul_rn` with a host-computed scale — that exactness
discipline is the reference the bound must be measured against.

**Measured target:** idxmask 187.5 / 223.5 / 167.8 ms per chunk past the ceiling (§1), 2.8-3.0 ms per
decode step.

**Order:** two-pass first (gated on ZERO differing ids), then block-major sparse FA — the kept-set
layout decides the block shape.

**Gate:** `SELECT_TWO_PASS_CHECK` 0 differing ids; `--qsa-rows` memcmp 0 differ at T=1..4;
sparse-vs-dense fuzz clean.

---

## 7. KV format decision — the test that decides int8 vs K8V4

Run all three arms at the SAME prompt and context, one variable per pair, same session.

    arm A  FNX_KV_Q8=1                      int8 K + int8 V   (candidate default)
    arm B  FNX_KV_Q8=1 FNX_KV_K8V4=1        int8 K + rot Q4 V (optional)
    arm C  (neither)                        fp32              (reference)

**Measure, per arm:**
1. KV bytes at 32768 and the derived 262144 figure
2. **experts resident** — the whole point of K8V4 is more VRAM for the cache
3. prefill wall at 3416 (VENDOR says prompts 2-5% slower — verify on our box)
4. decode wall mean over 32 steps at 53 AND at 3416 ctx
5. **KL vs llama.cpp teacher-forced** at <= 2K, and chosen-lp KL at 3416
6. top-1 agreement; ids reported, not gating alone (C31)
7. **needle test** at long context — VENDOR says q4_0's needle tests pass while perplexity rises
   8-12%, so perplexity-style evidence is needed, not just needle

**Decision rule:** K8V4 stays optional unless it buys enough experts to overcome its own prompt
slowdown AND KL stays inside the 0.022 cross-engine band. If it does, document the crossover context
length where it starts to pay. Do not make it the default on the vendor's summary.

**q4_0:** not built. VENDOR perplexity +8-12% on long documents is disqualifying for a coding agent.

---

## 8. Park format flags — current and required

    bit0  device blocks       reserved; park_scatter REFUSES (infer_context.cpp:582) until P9c
    bit1  SEALED              payload complete; scatter refuses without it (:550)
    bit2  per-region crc32    present when with_crc (:537)
    bit3  KV rows are Q8_0    set when kv_q8 (:538); scatter refuses a mismatch (:576)
    bit4  KV rows are ROTATED **TO ADD in P9a** — same refusal discipline as bit3

Strata's equivalent adds +16 to the snapshot format for rotated INT8 and tests both rejection
directions. Without bit4 a rotated park restores into an unrotated state as garbage.

---

## 9. Reads outstanding before code

    kv_q4.cu:1-200                 FWHT kernel + scale convention + the 816 vs 832 B/cell question
    kv_q4.hpp                      Q4_0 block layout (resolve the 16 B discrepancy)
    kv_q4_parity.cpp:44-180        host reference + the four gates
    qsa_decode_attn.cu:600-830     chunk kernel + both merge kernels
    qsa_prompt_attn.cu:2380-2430   split dispatch, nsp choice
    fa2_prefill_kernel Q8 branch   the dequant to lift verbatim into decode
    kv_stream.cu (full)            resolve / stage / unstage
    prefill.cpp:4340-4400          staging pool lifetime
    prefill.cpp:4980-5060          stage / unstage / STRATA_KV_HOST_DMA

---

## 10. Progress tracker

P9a — WHT256
  [ ] read kv_q4.cu + kv_q4.hpp; resolve 816 vs 832 B/cell
  [ ] fwht256 kernel + inplace wrapper
  [ ] host reference + 4-test parity harness (T1-T4 all pass)
  [ ] three rotation sites, format-conditional
  [ ] park bit4 + both-direction refusal test
  [ ] KL gate vs unrotated arm; nan-sweep + replay-sweep 20/20

P9b — flash_decode
  [ ] read the chunk + merge kernels and the Q8 dequant branch
  [ ] chunk kernel: 12 warps, 32-cell tile, native Q8, stride 257
  [ ] merge kernel: (m,l,o) partials, chunk-order combine
  [ ] short-context guard, measured and persisted
  [ ] qsa att <= 3 ms @3416 with Q8; merge v1 == v2 bitwise
  [ ] nan-sweep + replay-sweep 20/20
  [ ] **Q8 KV promoted to DEFAULT**

P9d.1 — bit-exact scan
  [ ] hoist causal/mask test in qsa_body and qsa_tiled
  [ ] KL identical to six digits, ids identical

P9c — streaming
  [ ] read kv_stream.cu + pool lifetime
  [ ] staging pool borrowed from expert slots, fail-closed on missing strip
  [ ] arena sized for max verify width
  [ ] FP16 indexer pools + selection-id equality check
  [ ] needle @262K; cold 262K < 8 min
  [ ] P7a bit0 unblocked

P9d.2/3 — two-pass + sparse FA
  [ ] two-pass TF32 / 3xTF32 with per-block bound
  [ ] SELECT_TWO_PASS_CHECK: 0 differing ids
  [ ] block-major sparse FA + fuzz vs dense

§7 format decision
  [ ] three arms measured: bytes, experts, prefill, decode, KL, top-1, needle
  [ ] K8V4 keep-optional or promote, with the crossover context recorded
  [ ] decision written back into this file and the dated STATUS

---

## 11. Corrections carried (do not re-propose)

| Claim | Status | Evidence |
|---|---|---|
| P6a indexer is open; >2051 is "mathematically incorrect" | WRONG | closed 12-02 on KL 0.0116; C1 sub-ceiling control at 1960 still diverged |
| P6d gives 13.0 -> ~1 ms/token | WRONG | shipped 12-02, -2.0% prefill, 1.15x on the converted portion |
| P6e grouped expert GEMM needs cuBLAS | WRONG | WMMA port shipped 12-04, 1.82x; fused dequant avoids 4x the PCIe bytes |
| FA2 is incompatible with Q8 KV | WRONG | `fa2_prefill_q8` exists and is dispatched; verified 427.8 MB, ids identical |
| Per-copy cost scales with registration size, so slice the arena | FALSIFIED | 22 x 2048 MiB slices gave the SAME 3.29 GB/s at 2 MiB, plus 3 CPU fallbacks and self-check 1e30 |
| Pre-fault before register fixes the 3.29 GB/s | FALSIFIED | 3.1 s cost, loader 3.97 -> 3.42 GB/s, rate unchanged |
| The hot arena is redundant now that 44 GiB is pinned | WRONG | 2 MiB: main arena 3.3 GB/s vs hot arena 25.6 — 7.8x. Expert-sized copies need the small registration |
| WDDM sysmem fallback absorbed the slab over-subscription | WRONG | fallback is disabled globally on this box; the 2684-with-2440-free discrepancy is UNEXPLAINED |
| Chunk 2048 is a free prefill win | WRONG | +719.4 MB of T-scaled workspaces, taken from the expert cache. Reverted to 512 |
| PadMap hot-set placement is an open lever | OBSOLETE | fill is already rank-descending; coverage is capped by the WDDM remainder (2.15 GB), not placement |
| Turning the PCIe tier off is the fix | REJECTED | architectural (plan §5 decision 1). Measured -2.4 ms is a coverage symptom: f_eff 0.08-0.33 |