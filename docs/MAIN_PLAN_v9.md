# UltraLLM MAIN_PLAN_v9 — Faithful Strata port, speed first (2026-12-26)

Supersedes MAIN_PLAN_v8.md (its P14 section is folded in here as V9-1/V9-2). Owner directive:
"Speed is the top priority. Plan a full faithful port." Everything below is grounded in a fresh
full scan of the Strata source (G:/AI/Text/Apps/Strata, 176k non-test lines) and today's measured
census from both engines on THIS box (RTX 3070 Ti, unlocked: FP16 68 TF, int8 ~136 TOPS, PCIe
25 GB/s measured, 8 GB VRAM).

## 0. Measured gap (both engines, same machine, same model, 2026-12-25)

| | Strata (strata-iq3_s.log) | UltraLLM (fnx_fwd_20261225_194037.log) |
|---|---|---|
| Prefill | 922–934 t/s (chunks auto-cut 1765–2035 tok) | 18.6 t/s @53-tok (was 56 pre-graph); MoE section 982 ms/2849 ms |
| Decode | served with `--spec 4`; cache hits 36–48%; 16–20% picks read by GPU DIRECT over PCIe | 6.9 t/s: arrive=81 ms/tok = stage 60.7 + work 23.3; tiers res/stg/cpu=303/177/177 |
| MoE transport | prefill: MMQ stream, gather-ahead overlap, direct tab for cached; decode: q8_1 activations, native blobs, pcie kernel/direct reads | prefill: WMMA-f16 grouped, copy→compute SERIAL, CPU-tier split; decode: every miss STAGED before compute |

Why we are slow is now measurable, not theoretical:
- Prefill: `copy=267.5` (issue) + `SYNC=669.5` + `gemm=9.5` — serialized; Strata overlaps
  gather(g+1) with compute(g) (`prefill.cpp` group callback, `STRATA_PREFILL_STREAM_AHEAD` default on)
  and uses zero-copy direct launches for cached experts (`m.cache`, pointer table).
- Decode: `stage=60.7 ms/tok` is per-pick upload of misses. Strata never stages: the GPU kernel reads
  the miss share directly from the pinned RAM copy over PCIe (`--pcie-mode auto|dma|kernel|direct`,
  `--pcie-frac` default 0.2 direct for Q2_0 pack, refined by PcieAuto against the probed link), and
  36–48% of picks hit ~200 VRAM expert slots (`core/expert_cache.*`).
- Chunk: we run `g_planned_chunk = 512`; Strata's prefill auto-cuts 1765–2035-token chunks
  (`--prefill auto`), amortizing per-chunk fixed costs and keeping one pipeline in flight.
- q8_1 activations: Strata quantizes `x_f` to q8_1 per layer (contract in
  `include/strata/core/expert_source.hpp`: same pinned buffer every layer, one 2560-elem pass against
  a 0.3 ms/layer budget) and every expert kernel (GPU `i8_expert.cuh`/`native_mmvq.cu` and CPU
  `kernels/cpu/iq_avx2.cpp` `cpu_oracle_q8_0`) consumes int8 activations. We pass float activations.

## 1. Strata architecture map (fresh scan) → port status

| Subsystem | Strata files | UltraLLM status | v9 action |
|---|---|---|---|
| Serve/decode loop, graphs, doorbells | program/generate.cpp (23k) | BUILT (graph-svc, doorbell, P11-D close-out pending) | keep; fix eager-parity per v8 P11-D |
| Prefill pipeline (chunks, phases, HC regions) | prefill/prefill.cpp (9k) | PARTIAL (chunked, phases; no gather-ahead, small chunks) | V9-1, V9-3 |
| Prefill MoE = MMQ stream | prefill/moe_mmq.cu, moe_mmq_tab.cuh, moe_helpers.cu, quantize in mmq; `run_tab` | PORTED kernel layer (P11-E probe PASS, 8fe0684e08); pipeline NOT wired | V9-1 |
| Expert supply: cache/RAM/PCIe | core/expert_cache.*, core/expert_source.cpp, resident_ram_copy.hpp, pcie_share_rule.hpp | PARTIAL: VRAM cache (P11-C) + pinned arena + f-tuned DMA staging | V9-1 (direct tab), V9-2 (kernel/direct reads) |
| Decode experts | kernels/cuda/i8_expert.cuh (1.2k), native_mmvq.cu (4k, llama port), s2_expert_grouped.cu | MISSING (we have moe_gu_swiglu/moe_down float-act kernels) | V9-2 |
| Decode dense | layer.cpp + native_mmvq for K-quant dense | BUILT differently (our MC GEMV multi-col, shipped) | keep; parity-check |
| CPU expert pool | kernels/cpu/pool.cpp + iq_avx2 + x86_dots.inc | BUILT (thread pool; float act today) | V9-2b: q8_1 act contract (cpu_oracle_q8_0 parity) |
| Router | native_router pinned fused 512-top-10 GPU router | host softmax+topk (prefill), device argmax (decode graphs) | V9-5 |
| Attention QSA (indexer+attn) | kernels/cuda/qsa_select.cu, qsa_prompt_attn.cu, qsa_decode_attn.cu | BUILT (FNX QSA) | kernel-fidelity pass V9-5 |
| GDN linear-attn | prefill/gdn_chunk.cu, gdn_tc.cuh; decode fused step | BUILT (GDN dev/chunk/graph) | keep |
| HC / hyper-connections | prefill HC regions, layer.cpp | BUILT (hc chains) | keep |
| KV: int8 + kv-resident + KVA | --kv int8 --kv-resident 4096, kv_* kernels, KVA | BUILT (Q8 KV product setting; kv stream as built) | V9-3 residency check |
| Speculation | core/verify.cpp (5.5k), verify_kernels.cu (B6_MMVQ_ROWS), spec/draft_policy.cpp (suffix draft), ngram.cpp + ngram/ple_reader.cpp (PLE ngram) | PARTIAL: MC verify GEMV BUILT; drafter NOT built (v8 P11-F pending) | V9-4 |
| DFlash2 / MTP | core/dflash2.*, kernels/cuda/dflash2.cu, core/mtp.cpp | NOT built | V9-6 |
| Session/conversation, vision, control vectors | core/conversation_*, image/*, cvec | NOT built (not speed path) | V9-6 |
| sm_86 speed switches | ADAPT_LAG CPU_IQ_ALL_EXACT1 SIDE_MIXER ATTN_DAILY GR_UP75 GU_SWIGLU QSA_ROWS B6_MMVQ_ROWS (`sm_86 (Ampere): 8 exact speed switches on by default`) | NOT ported | V9-5 |
| PLE (prefix lookup embed) | ngram/ple_reader, PLE gguf | BUILT (FNX_PLE_*) | keep |

## 2. Speed model (targets, from the same scan)

- Prefill token cost floor = expert bytes read once per chunk ÷ link:
  bytes/chunk ≈ distinct active experts/layer × 1.38 MB (native blob BLOB=1,382,400 in the
  expert_source contract) × 48 layers; at 25–30 GB/s overlapped ≈ 19–25 MB/tok floor →
  1000–1300 t/s ceiling; Strata delivers 922–934 = ~85–95% of that floor. Our current 18.6 t/s is
  60×+ off because copy+compute serialize and rows split to CPU.
- Decode token cost = res picks (VRAM BW) + direct-PCIe picks (link, kernel-read) + CPU tail +
  dense+attn (mmvq/MC) + verifier rows. Strata hits 36–48% cache, 16–20% direct, rest CPU with
  int8 activations. Target: `arrive` with NO stage term → 20–30 t/s unspec'd, 45–70 with `--spec 4`
  parity (V9-4).
- The MMQ int8 2× only matters when the pipeline is not copy-bound; V9-1 measures it in the census
  (`gemm_gu+gemm_dn < 5 ms`) as proof, but its gain comes from overlap + direct + no-CPU-split.

## 3. Phases (strict order, each with hard gates; §5 protocol applies to all)

### V9-1 — Prefill MoE = Strata's streaming pipeline  [biggest prefill delta]
1. Replace `moe_grouped_gemm` (WMMA-f16) in `moe_grouped_layer` (src/cuda/gemv_quant.cu) with the
   ported MMQ (`src/cuda/mmq_port/`): q8_1 X/H planes via `quantize_mmq_q8_1` (ids = row→token),
   ids/bounds per group (verified P11-E.3a/b, all 6 model formats), device dst.
2. Gather-ahead double buffer: ping-pong G/U/D pools; H2D of group g+1 on a copy stream overlapped
   with compute of group g on the work stream (Strata: stream-ahead default on). Section →
   max(copy, compute).
3. Direct mode: for experts already resident (g_moe_off), launch with the pointer table
   (`mul_mat_q_tab_case`, host table per launch — Strata's design) with ZERO gather; LRU-admit hot
   misses (the STRP profile we already load = their expert-profile policy).
4. No CPU-tier split for prefill rows (Strata prefill never uses the CPU pool); keep the flag to
   A/B (`FNX_MQ_PF_CPU=1` restores).
Gates: `grp ms` census — copy hidden (SUBMIT ≈ compute), `gemm_gu+gemm_dn < 5 ms`; §4 parity;
prefill ≥ 56 t/s @53-tok, ≥ 400 t/s on test_long first milestone, target band 900+.

### V9-2 — Decode GPU-first experts  [biggest decode delta]
1. Port Strata decode expert kernels: `i8_expert.cuh` + the expert rows of `native_mmvq.cu`
   (llama-derived, docs/native-mmvq.md scope) against OUR blob layout (gate/up/down separate —
   keep 3 launches or repack blobs to their [gate|up|down] native blob at load; decide by probe).
2. q8_1 decode activations: quantize x per layer to a pinned q8_1 buffer (their 0.3 ms/layer
   contract); GPU res-tier AND CPU pool consume int8 (port `cpu_oracle_q8_0`/iq_avx2 q8 paths).
3. Miss path: implement `pcie_mode kernel|direct` (GPU reads pinned RAM directly) + keep our DMA
   mode as `dma`; adopt PcieAuto (probe link, refine f in first decode windows). Delete the
   stage-then-compute path (stage 60.7 ms/tok must go to ~0).
4. Match cache sizing to their ~200-slot hit rates (36–48%) with the STRP ranking.
Gates: decode census `stage≈0`, `arrive≈work`; unspec'd ≥ 20 t/s; tiers vs Strata parity
(res/direct/cpu shares within reason); §4 parity.

### V9-3 — Chunk + residency policy parity
`g_planned_chunk` 512 → auto 1765–2035 at 262K ctx (Strata `--prefill auto`); KV/QSA residency at
2K chunks; one prefill pipeline in flight (no per-512 sync walls). Gate: no correctness drift,
per-chunk census clean, prefill scales linearly with chunk to the V9-1 ceiling.

### V9-4 — Speculation parity (after V9-2, multiplier)
Suffix drafter (v8 P11-F.1 = Strata `--spec 4` = suffix first, weightless) + ngram draft from PLE
(their ngram.cpp/ple_reader), batch-row verify (`B6_MMVQ_ROWS`, verify_kernels.cu; our MC kernels
exist — port the row-batching + accept/rollback cost model). Gate: served ×1.5–2.5 at ≥99%
top-1 parity, same KL band as §4.

### V9-5 — sm_86 exact speed switches (kernel fidelity)
Port/replicate the 8 Strata default-on switches where our code has the twin:
GR_UP75 + GU_SWIGLU (fused gate/up + swiglu single kernel, `fused_gr.cu`, `swiglu_quant`),
QSA_ROWS + ATTN_DAILY (attention row batching), SIDE_MIXER, ADAPT_LAG, B6_MMVQ_ROWS (V9-4),
CPU_IQ_ALL_EXACT1 (CPU pool int8 exactness — V9-2b). Native fused top-10 router (their
`--native-router`) ported and tested; host router kept as fallback.
Gates: per-switch A/B census win or it does not ship (their switches are "exact" = parity-preserving).

### V9-6 — Remaining faithful port (non speed-path)
MTP head + DFlash2 taps (v8 P12 unchanged), vision, session/conversation parity, control vectors.

## 4. Accuracy gates (unchanged from v8 §4)
top-1 match + top-20 overlap ≥18/20 + mass >99% + KL <0.060 @53 tok AND @long; PARITY line 20/20.
Every phase ships only through these; "exact" switches must show a zero-diff line.

## 5. Measurement protocol (so every phase is verifiable)
- Keep the `perf:` prefill/decode line (never revert) as the regression line.
- Prefill MoE: extend `fwd: grp ms` census to report copy/quant/gemm/swiglu per phase + wall, and a
  per-chunk "copy hidden %" figure (SUBMIT vs GPU-busy overlap).
- Decode: `graph-svc arrive/work/stage` + tiers stay; V9-2 replaces `stg` with `direct` counter
  (picks read over PCIe by kernel) and `pcie_bytes`.
- Strata side references to compare: `decode expert cache hit rate` lines, `chunk N tokens` lines.

## 6. Knob parity table (STRATA_* / flags → FNX_*)
| Strata | UltraLLM |
|---|---|
| --prefill auto (chunks 1765–2035) | FNX_PLANNED_CHUNK/auto (V9-3) |
| --pcie-frac / --pcie-mode auto|dma|kernel|direct + PcieAuto | existing f knob + FNX_PCIE_MODE (V9-2) |
| --expert-cache auto | existing cache knobs (P11-C) + STRP ranking (V9-2) |
| STRATA_RESIDENT_PIN / resident budget | pinned arena (built) |
| --spec 4 (suffix) | FNX_SPEC (V9-4) |
| STRATA_PREFILL_STREAM_AHEAD | always-on in V9-1 (A/B via FNX_MQ_* ) |
| --kv int8 --kv-resident 4096 | Q8 KV built; residency check V9-3 |
| sm_86 switch list | FNX_SW_* gate names in V9-5 |

## 7. Kept as built (do not touch)
QSA design + kernels (ours), GDN device state/recurrence, HC chains, MC verify GEMV, pinned arena,
expert cache structure (P11-C), PLE store, dense GEMV multi-col. v8's P13 items (long-context,
large pages) stay parked. The whole-step-graph line (P11-D) stays as the narrow eager-parity
close-out only — no further graph investment until MoE transport matches (it is not what makes
Strata fast).
