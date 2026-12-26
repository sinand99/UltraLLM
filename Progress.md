# Progress.md — working log (compact; rewritten 2026-12-26)

Full history of every pre-v9 work session: docs/progress_old.md (4220 lines, archived verbatim)
and `git log --follow docs/progress_old.md`. STATUS_*.md in docs/ are older phase snapshots —
historical only. THE plan is docs/MAIN_PLAN_v9.md (frozen, feature-complete); §23 is the single
source of task order and per-row status. Do not restate the plan here — append short work lines.

## Status right now

- Plan: v9 FROZEN & feature-complete. Commits: §16.7/§16.8 edge ledgers, §9.3 lifecycle,
  §18.5 data folder, §18.6 tools/intake fixtures, §23 requirement merge. Awaiting owner GO.
- Code: UNCHANGED since 2026-12-25 baseline. Known live state: P11-C priority decode (30.5);
  GDN/conv/norm/HC subgraphs exist; P11-H verify-graphs FAILED (why: §16.8); P11-Adapt E2
  partial; T1/T2/T4 (scale-hoist, R-autotune, device argmax) merged & verified. Per-row truth
  is the §23 table, not this file.
- Baseline (2026-12-25, verified): prefill 18.6 t/s @512; decode 6.9 t/s. Strata bar on this
  box: 922-934 prefill / 35.7 decode (Appendix A). Judge every phase against §3 + §22.

## Big-picture plan (v9 strategy; every detail stays in MAIN_PLAN_v9 — this is the shape, not a restatement)

- **The engine will end up mostly identical to Strata — that is the point of v9.** The whole §23 line
  (1.1→1.2→1.3→1.4, then 2.1→2.2→2.3→3.1→3.2→4.1→4.3→5.1→5.2→6.1) ports Strata's verified machinery
  one-for-one: q8_1 activation contract, streamed-walk + grouped MMQ prefill, auto-chunk rules, three-tier
  expert supply (VRAM cache / PCIe-direct / CPU int8 pool), two-graphs-per-layer with doorbells, spec
  controller + suffix drafter, adaptive cache admission, conversation/prefix cache, vision last. No invented
  architecture; every mechanism ships in Strata today on this exact GPU class (Appendix A log).
- **Why faithful-first is the fastest path:** our entire measured gap (§3: prefill 18.6, decode 6.9 vs
  Strata 922 / 35.7 on the same box) is explained component-by-component by machinery we lack, not by
  anything we do better. Closing that gap with Strata's exact designs is arithmetic; inventing our own is
  the P11-D/P11-H failure mode (both failure classes are already structurally fixed in §7.4/§16.8 — do not
  re-litigate them).
- **Two absolute gates on every row:** §1 arena/pin discipline (one monolithic 44 GiB registration on this
  driver — §1.1b) and §2 capture-safety (whole-project rule). Plus the ids/KL parity gate: a number that
  changes tokens only counts where the row explicitly allows it (e.g. layer-major would be its own decision).
- **Acceptance = Strata's own numbers on this box, measured with their harness definitions** (§22: standard-v1
  prompts, their timing formulas, §22.3 tables per phase). Bars: prefill 900–1800, decode 30–37 base. The
  AGENTS goals (2000+ prefill, 45+ decode, 60–70 served) are END-GAME targets (owner 2026-12-27): the state
  after the full port + the §24 candidate queue is worked through — possibly higher from the web-sweep set;
  they are not row gates. Long-context runs start only after base bars are met, in OMP-conversation shape,
  never one synthetic 262K prompt (§22.3).
- **BEATING Strata comes AFTER the parity engine exists, as a ranked, gated queue.** Tier 1 free: the sm_86
  default switch stack (§10.1 — 8 switches, +14.6% measured on our card class) — ported as part of the rows,
  each kept only by drop-one A/B. Tier 2 = §24 candidates in priority order (routed-stream, elastic-KV/VMM,
  MoE audit + importance-seeded admission, few-row MMQ, INT8 prompt attention, Zen3 repack panels, graphs
  with conditional nodes; layer-major is NOT here — it is plan core in row 1.3, owner 2026-12-27): each
  starts as a ktest micro, then a §22 A/B; wins merge, losses stay in §24 with the measurement.
- **MTP stays parked (owner 2026-12-27):** accuracy-for-speed risk + the repeating-loop failure mode; OMP's
  guards are not always enough. v9 builds the ACCURATE BASE engine first — an early MTP would disturb its
  debugging. The 60–70+ served target is end-game; base decode (45+) is the target that must be reached
  without it.
- **Legitimate ways we can exceed Strata on THIS box** (already inside the plan): 262K preset + the Q8 PLE
  table (their config runs 200K with the smaller one), the §1.1b single-registration memory layout, and the
  OMP-specific server behavior (§9.1–9.3 — the real product surface; their conversation cache is generic).
- **Test reuse over test writing:** Strata's tests/ (every rule + kernel has one, §20) and bench/
  (frozen corpus, §22.1) are our acceptance harness first; we write new tests only where we are NOT a port.
- **External bar, second reference engine:** ik_llama.cpp is the fastest off-the-shelf engine for this model
  (§25.1). It stays a numbers-only bar until engine-complete; row 7.1 mines it afterwards, porting only what
  still beats our finished code.
- **Execution rhythm per row (unchanged, now binding for every phase):** finish the row's feature → build
  via build.md → autopilot bats only (test_short/test_long/test_prefill) → §22.3 table + token parity →
  update §23 status + commit with summary. Never between-edits builds; never a reverted perf line.
**Below-bar rule (owner 2026-12-27):** a completed row that misses its expected effect is investigated and
debugged; NO next row until the gate is met or the owner accepts "as is".
- **What changes when §23 is done:** the tree holds an architectural twin of Strata at this box's limits;
  from that day the work is pure optimization science — one variable at a time, A/B + parity gate, §24 as the
  ledger. Speed beyond Strata is then a queue to burn down, not a design question.

## Next action (single line, keep updated)

- AWAIT GO -> §23 row 1.1 (q8_1 contract + fixture metadata test).

## Rules that live HERE (operational, not in the plan)

- NEVER run the engine or engine tools while this session runs (crash incident 2026-12-19c);
  owner runs tests; autopilot.bat only; bat files = test_short/test_long/test_prefill only.
- Any new ULTRA_* switch -> register it in plan §14 AND the settings-register (row 1.1 onward).
- Numeric changes never ship without the ids/KL gate (plan §20).
- Compaction recovery: read this file + MAIN_PLAN_v9.md §23 + latest engine log.
- Deep env/flag survey of prefill.cpp+generate.cpp vs plan (446 switches): found & added: KV_HOST_DMA unstage
  rule (CUDA default; §4 KV row + row 5.2), §9.3 concurrency scope decision (queue + warm slots; BATCH_* out),
  row 3.1 SPEC_ADAPT/SPEC_COST opt-in-only warning, §24.2 FS_SLOTS foresight candidate, row 1.3 constants
  (LEND_PCT 85 / LM_MARGIN 96 / KV_GROW_INIT 16384). sm_86 nv_defaults table re-verified == plan §10 (8 switches,
  ADAPT_NOWAIT not default).
- Deep-scan COMPLETE (2026-12-26/27): full-code read of Strata's 13 core `.cpp` files + header sweep. All
  per-file digests live in `docs/deep_scan.md` (appendix; owner decision — the plan itself does NOT grow,
  §23 header links it). CRITICAL findings were woven into the plan sections: §1 (RAM decisions ordered and
  mutual; mapped-view working-set trim), §2.2 (capture-safety per-arg AUDIT + one step-state buffer;
  launch-bound 0.028 ms/launch + 1.51x graph numbers; stuck-flag UINT32_MAX watchdog), §5 (2c: never
  `std::ifstream` for tensor reads — MSVC 4095-byte split; 2d: pre-load expert-tensor validation checklist),
  §7.3 item 5 (pool epoch-wake protocol + host-core pinning 26.9→36.3 GB/s + shared activation — the direct
  fix for our "pool slow wake 2–20 ms" line in §3), §7.4 guards (decision-once-in-Launch, scale-matched hit
  quantizer 80/80-chunk divergence, zeroed hit rows, plan-before-CPU, hit_poke), §8 (MTP dense-attention
  <2051 cells = no indexer state for draft cells; prompt-room in-place lend; 0.89/0.86/0.85 probe baseline),
  §23 rows 2.1/2.3/3.1 updated with the new implementation guards.
- §23 AUDIT (2026-12-27): cross-checked every plan-body requirement against the table. Gaps found + fixed:
  prefill attention TC + indexer radix-select/topk_512 (were "V9-1/V9-2 acceptance items" with no row -> now
  row 1.3); row 2.1 now names the `stg`-kill (pcie_share_rule), on-device router, dense Q8_K/BF16 activation
  split (§4 1b); row 5.1 now carries the §9.2 API/sampler-chain contract; stuck-flag watchdog confirmed present
  in 2.3; ordering note: 4.1/4.3 before 3.1's measurements, 1.3/1.4 interleaveable after 1.2; candidates
  listed: gdn_chunk prefill ktest (§24.1), PLE-ngram drafter (§24.6). Post-audit: engine-complete == §23 rows
  + C.x = complete Strata parity.
- Deep-scan EXTENDED (2026-12-26/27): FULL read of `prefill/prefill.cpp` (9053 ln) + `program/generate.cpp`
  (23145 ln, all engine-relevant regions). Digests appended to `docs/deep_scan.md` (2 new sections). Woven
  into the plan: §6.3 item 3 (group-gather/one-wait/one-event, issuer thread, quantize_scatter — from their
  measured WDDM costs), §7.4 guards (window warm-up capture at startup; zero per-token allocs), §10 new
  "WDDM event/wait discipline" rule (event record ~80us / wait ~45us / per-expert bubble ~10us — batch per
  GROUP, sparse events, dedupe), §24.1 candidates (layer-major super-chunk prefill ~8× PCIe cut — NOT
  bit-identical, own parity decision; routed-stream drop), §24.2 candidates (elastic K/V via VMM taking
  cache slots, addresses stable for graphs; fill-is-policy + per-layer admission + coverage-curve math;
  routing-trace off-by-one guard for our profile tool). Also verified already-planned items against source:
  FNX_MQ_DIRECT == STRATA_MMQ_DIRECT incl. slot-guard; F-2 fused write+next-norm; union scratch region;
  XN_F16 write-FP16-direct; CPU-share auto-balance (alt-arms + prime probes) matches §9 gate intent.
- §10.1 added: per-switch implementation mechanics for the whole sm_86 default set (SIDE_MIXER graph branches
  mode1/2, ATTN_DAILY pre75 chunk kernel, GR_UP75 latency-removed HC up-proj (LR=320, T>=3), GU_SWIGLU fused
  epilogue, QSA_ROWS register-resident NQ<=4 scoring, B6_MMVQ_ROWS activation-fragment reuse + kIL table gen for
  our card, CPU_IQ_ALL_EXACT1 AVX2 exact single-token rows). We will implement all and enable by default with
  drop-one A/B + parity mirrors in ktest.

## §23 row 1.1 DONE (2026-12-27) — three test deliverables, zero engine-code change
- **A. q8_1 activation contract test** `apps/fnx_ktest/act_q81_parity.{cu,cuh}` (called from fnx_ktest.cpp):
  host scalar reference reproduces quantize_mmq_q8_1 BYTE-FOR-BYTE: d_inv=127/amax, q=(char)roundf(x*d_inv),
  d=1/d_inv; all 3 ds-layouts via the types that select them (IQ3_S/IQ3_XXS→D4, Q5_K/Q4_K→DS4, Q2_K→D2S6);
  exact shuffle-butterfly sum trees (sum4=((x0+x1)+x2)+x3; sum16=((s0+s2)+(s1+s3)); sum32 as in file);
  rows: pow2/gaussian/zero-subblocks/denormals; ids identity+perm; scatter perm+dup (uncovered rows stay
  0xAA). PASS 20/20; full ktest = 0 failed (same as baseline).
  Found+fixed during bring-up: (1) MY ref fed row-start to every block k instead of row+k*128; (2) LNK2005:
  shim/launcher defs are header-global — made ggml_cuda_info/set/get fwd-decls + quantize(_scatter)_mmq_q8_1_cuda
  defs `static` (ADAPTED notes; per-TU copy = same single-GPU state).
- **CRITICAL BUILD FACT discovered: `fnx.common.props` sets `<FastMath>true</FastMath>` globally** →
  quantize_mmq_q8_1 compiled as-is gives MUFU.RCP approximates (no FCHK) + FTZ (SASS-proved via cuobjdump
  on fnx_ktest.exe): D4 `d4` comes out 1 ulp below the IEEE rule, denormal paths flushed. The doc'd q8_1
  rule therefore holds ONLY with -prec-div=true -prec-sqrt=true -ftz=false; added per-CudaCompile override
  to act_q81_parity.cu + mmq_probe.cu (same mechanism as gdn_ab at fnx_core.vcxproj:58). RULE FOR ROWS 1.2/1.3/2.x:
  every engine TU that instantiates the quantize_mmq/MMQ ports MUST carry these flags, or the contract is void.
- **B. metadata-contract test vs pinned fixture**: `fnx_meta --json FILE` (apps/fnx_meta/main.cpp, 2nd
  independent parse pass; all kv values full, arrays as {elem_type,count,items}, tensor table). Fixed
  array-close bug ("]}" missing ']"). Fixture vendored from Strata: data/fixtures/fn_ista_iq3_s.json.gz.
  Checker `tools/meta_fixture_check.py`: RESULT PASS — 67/67 kv keys + values match, 1223/1223 tensor rows
  exact (attr-diffs=0), shard1 size matches disk exactly (54817524224); shard2 correctly INFO-only
  (fixture 28800138432 = original IQ4_NL vs on-disk Q8-E4M3 54400261312 per §18). Owner confirmed
  tokenizer.chat_template is intentionally not consumed (native same-template in ultrallm/chat_template.cpp) —
  checker records that as INFO.
- **C. settings-register mechanism** `tools/settings_register.py`: scans src/ultrallm/apps for FNX_/ULTRA_
  literals → data/settings_register.json (180 names, 577 sites, 3 dynamic reads) + `--test` mode diffs
  against the committed register (PASS). Already useful: 36 comment-only ("orphaned") names listed
  (FNX_DOT_FP32, FNX_USE_FUSED_VDOT, FNX_VW_TEST, FNX_REF_* planning notes...) — §7.4's orphan problem
  now fails a test if it regrows.
- Verified end-to-end under autopilot only (test_meta.bat, removed after use): logs/ktest_actq81.txt
  (act_q81 PASS, ktest 0 failed), logs/meta_json.txt (2 files complete). Plan §23 row 1.1 → DONE.
- NEXT: row 1.2 (prefill MoE streamed walk + grouped IQ kernel) per §23 — await owner GO.

## Standing practice (owner, 2026-12-27)
- BEFORE starting coding on ANY §23 row: (1) write the concrete coding plan into this file (survives
  compaction), (2) re-read MAIN_PLAN §1 (arena/pin/alloc ORDER rules) and §2 (CUDA-graph capture-safe
  rules) — both are "obey everywhere, every phase" sections, not reference material.
- NEVER edit a live kernel or math function directly (coding_rules.md "# Kernels" — variant+gate or
  spike_ pattern). Any NEW device kernel or math function that can change numeric parity is written
  INSIDE the ktest project first, with a selftest function; it is integrated into the engine ONLY
  after it passes all ktest tests. (row 1.2 step A follows exactly this.)

## §23 row 1.2 — coding plan (GO 2026-12-27): prefill MoE = MMQ grouped pipeline (V9-1)
AUDIT (what "PARTIAL" actually is, verified in code):
- Live prefill MoE GPU path = our own `fnx::cuda::moe_grouped_layer` (src/cuda/gemv_quant.cu:9908+):
  FP16-dequant engine (X half planes, NG=16 G/U/D staging rings, gr_rb for raw types 18/22/21/23 gu +
  20/42 dn), default ON (FNX_MOE_PF_GPU), device reduce moe_reduce_kernel, scratch = slab borrow
  (GlRegions, moe_scratch_alloc — §1-compliant, no cudaMalloc after pin). This is §16.1's "FP16 dequant
  path = last resort" — hence 18.6 t/s.
- MMQ assets ported + green (ktest 2026-12-27 run: 0 failed): mul_mat_q (+tab variant), moe_mmq_tab
  pointer-table launch, mmq-probe tab3 (scatter ids) + tab4 (bounds pad-skip) PASS at model shapes,
  quantize_mmq_q8_1 + quantize_scatter launchers, act_q81 q8_1 contract PASS. Strata's run_tab admits
  exactly our model's types (Q2_0/IQ2_*/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS/Q8_0, moe_mmq.cu:154) — our tab
  instances must be extended to the same list (check moe_mmq_tab.cuh instances first).
- NOT started = the row: MMQ branch + q8_1 activation plane (quantize_scatter currently called by
  nobody) + device-side dst/SwiGLU chain + per-group ids/bounds tables + gather-ahead/ISSUER +
  direct-in-place for residents + removing residual CPU row split in prefill.
STEPS (each committed after verification):
  A. ktest grouped probe FIRST (apps/fnx_ktest, new pf_grouped or extend mmq_probe): the full grouped
     sequence at model shapes L0/L47 types: quantize_scatter(cur,ids) -> gate/up mul_mat_q_tab ->
     device SwiGLU -> quantize H -> down mul_mat_q_tab -> device reduce; vs CPU fused vec_dot reference.
     Correctness + per-stage timings. Locks the pipeline contract off-engine. §2 discipline: every launch
     capture-safe (ids/bounds/counts in device buffers only; no sync/memcpy in body).
  B. Engine: add MMQ branch INSIDE moe_grouped_layer (same signature; forward.cpp:4432 dispatch
     unchanged), selected by FNX_MOE_PF_MMQ (default ON when run_tab admits the layer's types; FP16
     branch kept as fallback). New GlRegions members: XQ q8_1 plane (T rows, scatter fan-out ids),
     Yg/Yu (reuse), H q8_1, bounds/ids device tables, dst device-side (moe_reduce_kernel path reused).
     Sizes bounded by g_planned_chunk(512): reserve up-front via slab borrow only (§1 order).
  C. Pipeline per §6.3-3: ONE gather launch per expert group on a dedicated copy stream; single wait
     after last copy of the group; single release (bounds sub-tables, pad-skip semantics tab4);
     FNX_MQ_CAP sub-range table; pinned HOST ISSUER thread owns all blob uploads so the launch thread
     never blocks; direct-in-place: resident experts (P11-C cache) go straight into mmq_x_tab, zero
     gather, FNX_MQ_DIRECT=1.
  D. Item 5: no CPU row split for prefill rows once MMQ branch is up (CPU path stays only for
     non-admitting types/Verify phase; count and report).
  GATES: §6.3: phase census aligned (gather+wait-copy <15% of MoE section; gemm visible); prefill ≥400
     t/s on test_long, push toward 900; §7 parity: KL < 0.080 prefill, ids non-garbage. Numeric
     yardstick = KL (int path not bit-equal to FP16/CPU — same stance as P6e note at forward.cpp:4331).
  COMPILE RULE: every new .cu touching mmq_port carries -prec-div=true -prec-sqrt=true -ftz=false
  (§23 header note). act_q81_selftest stays green.
DATA/CODE AVAILABILITY: model GGUF + pack profile ok; Strata refs local: prefill.cpp (orchestrator,
full-read digest in deep_scan.md), moe_mmq.cu (run_tab/chain), moe_mmq_tab.{cuh,hpp} (already ported),
moe_fused_iq.cu (fallback target if MMQ misses the bar — 3383 ln, only if below-bar rule triggers);
ktest harness + CPU reference vec_dot exist. Chunk auto-policy/streamed-walk floor = V9-2, not here.
RISKS: WDDM pinned budget for new planes (use §1 reserve protocol; measure GlRegions growth at 512);
ISSUER thread + WDDM submission (§10 WDDM rule: batch, sparse events); V9-4 graph-capture later is the
reason A must be capture-clean from day one.

### Row 1.2 step A RESULT — grouped MMQ pipeline probe: PASS (2026-12-27)
- apps/fnx_ktest/pf_grouped_parity.cu(+.cuh) added (fnx_ktest.vcxproj with the IEEE compile rule,
  fnx_ktest.cpp default suite + `pfg` flag). ktest.exe pfg = PASS.
- What it verifies (all model type pairs IQ3_XXS/IQ2_S/IQ3_S/IQ4_XS x IQ4_NL/Q2_0, single group,
  bounds = per-expert column windows over pair rows, ids = pair->dst row, quantize_scatter Xq plane,
  gate/up as ONE 1280-row table launch, swiglu, quantize(H), down, combine):
  gu & down rows vs CPU dots on the GPU's own q8_1 planes: <=4.6e-7 relative; Hq vs host q8_1
  quantizer: BYTE-EXACT (270/480-block mismatch was the probe's own bug, see below); swiglu 4e-7 rel;
  table-pointing-at-resident vs table-pointing-at-gather-slab: BIT-IDENTICAL; reruns bit-stable;
  sentinel pre-zero: zero unwritten cells.
- Timing (64-token chunk, 16-expert group, 26.2 MiB weights): FULL group 1.11 ms
  (quant_act .13 / gu .39 / swiglu .13 / quant_h .14 / dn .18 / combine .14 ms) - small-chunk launch-
  bound cost, engine chunks amortize; not a gate.
- DEBUG LESSONS (root cause of the long tail): the "garbage/NaN/stream-k" scare was a PROBE bug -
  quantize_mmq_q8_1's non-scatter form takes ids[pair] -> SOURCE ROW; I passed the (t,s)->pair map as
  that table, so it read rows past the 6-token x plane. Always use quantize_scatter (Strata's default).
  Second real trap: absolute error gates are meaningless for random-byte weights (outputs O(1e7));
  gates are RELATIVE to plane magnitude. Third: MSBuild "succeeded" while NOT relinking after edits -
  always `touch src; msbuild; ls -l exe; run` in one command.
- Pipeline contract for step B is now pinned exactly as Strata's (prefill.cpp 6073-6135):
  bounds_host = absolute cumulative rows per expert (order-sorted), bounds[n]=rows_local; per-group
  RELATIVE bounds for down at bounds_host[n+1+g*(MG+1)+i]; ids = identity with margin
  roundup(maxr,128)+128 (mmq_ids_margin.hpp); Xq = one quantize_scatter per layer; dn xq = quantize(H)
  over the group's H rows. Engine walk must produce exactly these tables.
NEXT: step B - MMQ branch inside moe_grouped_layer (gemv_quant.cu:9908) per the plan:
  FNX_MOE_PF_MMQ gate, GlRegions planes (Xq/Hq q8_1, bounds/ids device tables), gather-ahead per
  group (copy stream, single wait/release), residents via table->cache pointers (FNX_MQ_DIRECT),
  device reduce unchanged; then D (no CPU rows) + engine tests (test_prefill/test_long, KL).
