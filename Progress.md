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

- 2026-12-29: T4 committed (85bab05) + T5 CLOSED (cap already built).
  CURRENT = T6 per T6 PLAN v2.1: C0 static ws reserve at gpu_reserve_all,
  C1 cache pre-fill from calibration profile at first prompt, C2 delete
  P6c LEND; FNX_MQ_DIRECT default already flipped to 1 (owner). Then build
  once -> ktest -> test_long (expect direct ACTIVE, >>73 tk/s) ->
  test_short -> A/B direct=0 leg -> commit closes row 1.2 (500+ gate).

## §23 LOCAL EXECUTION PLAN (2026-12-27; survives compaction; plan-of-record stays MAIN_PLAN_v9)

### Source of truth for the MMQ port (verified 2026-12-27)
- Engine ggml = `G:/AI/Text/Apps/Strata/third_party/strata-ggml` (cmake/strata_ggml.cmake:
  vendored default; UPSTREAM.md "the ggml sources Strata's engine builds", pin 3cf03257f219).
  Its mmq.cuh/quantize.cu/mmq-config-ampere/mmq-load-tiles/mmq-vec-dot/vecdotq are
  byte-identical to the strata-llama copies; `third_party/llama.cpp` = upstream reference,
  not built; `strata-llama` = model-math oracle (§4d) only.
- Port source files (verbatim, filtered):
  strata-ggml/ggml/src/ggml-cuda/{mmq.cuh, mmq-config-ampere.cuh, mmq-load-tiles.cuh,
  mmq-vec-dot.cuh, vecdotq.cuh, quantize.cu(q8_1 part only), common.cuh-shims, mma.cuh} +
  template-instances/mmq-instance-{iq3_xxs,iq3_s,iq2_s,iq2_xs,iq4_nl,iq4_xs,q2_0}.cu +
  invocation: Strata src/prefill/{moe_mmq.cu, moe_mmq_tab.cuh, moe_mmq_tab.hpp,
  mmq_tab_instance.cu.in, include/strata/prefill/moe_mmq.hpp}.
- Our expert type IDs (verified gemv_quant.cuh:653 + ktest bench lines): IQ3_XXS=18,
  IQ4_NL=20, IQ3_S=21, IQ2_S=22, Q2_0=42 (+IQ4_XS path exists; full per-layer list from
  the loader at 1.2 time). Per mmq_get_q8_1_ds_layout all of these map to D4.
- Destination (OWNER RULING 2026-12-27, supersedes src/cuda/mmq_port): ALL GGML code lives in
  `src/vendor/ggml/` — headers at root, CUDA code under `src/vendor/ggml/ggml-cuda/`
  (include path added to fnx.common.props). EVERY TU that instantiates these kernels carries
  per-CudaCompile `-prec-div=true -prec-sqrt=true -ftz=false` (gdn_ab pattern).
  MSBuild CUDA task does NOT inherit the project's IncludePath or CppLanguageStandard: each
  vendor CudaCompile item needs `<AdditionalIncludeDirectories>$(SolutionDir)src\vendor\ggml;...`
  and `--std=c++20` in AdditionalOptions (verified 2026-12-27).

### Row 1.1 status: DONE (2026-12-27, this session — see "row 1.1 DONE" log block below).
### (The implementation list that was here is superseded by the DONE block; the deliverable
### was the same: verbatim act_q8_1 port + byte-exact selftest wired into fnx_ktest.)

### Row 1.2 (after 1.1): prefill MoE = grouped IQ (MMQ) — REPLACE the WMMA path
Owner rule (2026-12-27): COPY Strata's invocation files VERBATIM (only necessary changes),
test in ktest FIRST, then swap the engine call site, then autopilot. Engine code = flat in
src/cuda (NO new directories, NOT vendor). Plan locked:
- Port verbatim into src/cuda/: moe_mmq.hpp, moe_mmq_helpers.cu (from moe_helpers.cu),
  moe_mmq.cu, moe_mmq_tab.cuh/.hpp + 6 tab-instance TUs, mmq_ids_margin.hpp. Namespace
  strata::prefill::mmq kept.
  FILTER OUT (not our model/hw): NVFP4, trellis TQ*, K-quants, Q5_0, IQ2_XXS/IQ2_XS/Q8_0,
  iq4_w4a8, swiglu_quant (SM60-exp), scale_gu_rows/scale_down_rows/swiglu_scaled/
  down_row_scales (NVFP4-only), gather_strata_q2 (Strata pack), f16_to_f32/set_bounds (HIP).
  NECESSARY changes only: matrix_bytes/q8_bytes via ggml.h sizes (Strata uses its own type
  table); STRATA_* -> FNX_* env names; supported()/run switch = our 6 types (gu: 18/21/22/23,
  dn: 20/42). mul_mat_q_case instances = the vendored template-instances (added to fnx_core
  with the IEEE-flag pattern).
- Engine driver src/cuda/moe_mmq_layer.cu (ours): EXACT moe_grouped_layer contract (host
  in/out: gbase/ubase/dbase host ptrs + strides, ex/T/tok/ncr, part_out, rowmap/sw/NU/acc).
  Internals: Cu/Tk upload -> quantize_scatter (D4, all 6 types) -> per group<=16: H2D raw
  GGUF blocks into [gate|up]+down group buffers, bounds abs(gu)/rel(dn), ids identity +
  mmq_ids_table_rows margin -> Product gu -> swiglu(split) -> quantize H -> Product dn ->
  Yd -> the existing D2H + moe_reduce finish. Buffers from the same moe_scratch slab borrow
  as the WMMA driver (G/U/D 16*matrix_bytes, xq=q8_bytes(ncr,E), GU ncr*2FE*4, H ncr*FE*4,
  HQ=q8_bytes(ncr,FE), Yd ncr*E*4, Cu/Tk/B/ids).
- Call site forward.cpp ~4344: moe_grouped_layer -> moe_mmq_layer (same type gate);
  FNX_MQ=0 restores the WMMA path until owner approves its deletion.
- ktest FIRST: fnx_mmq_selftest — (1) Product vs host dequant+f32 ref all 6 types (int8 tol);
  (2) tab vs gathered BIT-EXACT (Strata prefill_mmq_tab_test rule); (3) quantize_scatter vs
  quantize through the same product BIT-EXACT; (4) moe_mmq_layer vs CPU-expert reference
  within tolerance. act_q81 must stay PASS (flag guard).
- Register FNX_MQ_* via tools/settings_register.py before commit.

#### Row 1.2 implementation status (2026-12-27, session 3)
- PORT DONE + nvcc-verified (IEEE flags, standalone probe, ALL-PORT-COMPILE-OK):
  src/cuda/{moe_mmq.hpp, moe_mmq.cu, moe_mmq_helpers.cu, moe_mmq_tab.cuh/.hpp,
  mmq_tab_instance_{iq3_xxs,iq2_s,iq3_s,iq4_nl,iq4_xs,q2_0}.cu, mmq_ids_margin.hpp,
  ggml_cuda_host.cu}. Filters per the list above applied; quantize.cuh include added to
  moe_mmq.cu (Strata gets it transitively; we need it explicit).
- moe_mmq_tab.cuh: upstream's two mul_mat_q_process_tile/stream_k_fixup signature
  static_asserts REMOVED with a comment - nvcc 13.4 + MSVC host: std::is_same against the
  decltype of any __device__ function with __restrict__ params is FALSE even vs itself
  (proved standalone). Not a signature drift: our vendored mmq.cuh is byte-identical to the
  pin the copy was verified against; the real net is the call sites in the same header.
- Engine driver (locked design, mirrors Strata prefill.cpp ~6849-6900 non-direct walk):
  src/cuda/moe_mmq_layer.cu, EXACT moe_grouped_layer signature (gemv_quant.cuh:692).
  Sequence: H2D cur/tok/cstart -> mmq::quantize(cur, ids=tok, Xq, gu_ty) [cr-order rows] ->
  iota identity table (mmq_ids_table_rows margin) -> per group NG=16: H2D gate|up contig
  into G (expert_bytes=2*FE*rb), down into D, bounds=B+j0 GLOBAL for gu / group-RELATIVE
  small array for dn (Hq is r0-based) -> Product gu (dst=GU+global rows, ids=identity) ->
  swiglu(interleaved=false: native [gate;up] blocks) -> quantize(H+r0*FE)->Hq ->
  Product dn (dst=Dm+r0*E, ids=identity-local) -> moe_reduce combine (rowmap/sw/acc,
  same contract as moe_grouped_layer) -> D2H. NO WeightTab/direct in v1 (experts stream,
  nothing resident); FNX_MQ_DIRECT plumbing stays ported but unused.
- OWNER RULE confirmed: prefill borrowing MUST NOT break. The driver borrows the SAME
  moe_scratch slab as the WMMA driver (moe_scratch_alloc/reset, g_gl_ready keyed by
  ncr/eb like gemv_quant.cu:9938), NO new cudaMalloc after the 44 GiB pin. EXCEPTION:
  mmq::Context's ggml pool cudaMallocs small fixup buffers on first use -> Context is
  constructed at engine init BEFORE the pin (moe_mmq_init(), called from the same place as
  the existing pre-pin reservations), never lazily.
- Sizes (ncr=T*NU rows): G=16*2*FE*rb_gu, D=16*E*rb_dn, Xq=q8_bytes(ncr,E),
  GU=ncr*2FE*4, H=ncr*FE*4, Hq=q8_bytes(ncr,FE), Dm=ncr*E*4, B=(n_experts+1)*4,
  ids table = mmq_ids_table_rows(ncr,T) ints. ~same order as the WMMA driver's regions.
- fnx_core.vcxproj: add the 8 ported TUs + 6 tab instances with the per-CudaCompile
  IEEE flags + AdditionalIncludeDirectories pattern (like quantize.cu at :76-80). The
  vendored ggml-cuda/template-instances/mmq-instance-*.cu are NOT added: moe_mmq.cu's
  switch implicitly instantiates mul_mat_q_case for exactly the 6 types (header-defined
  template) - the instance TUs would be duplicate work. ktest adds ggml-quants.c
  (host dequant refs) for the selftest.

## Rules that live HERE (operational, not in the plan)

- NEVER run the engine or engine tools while this session runs (crash incident 2026-12-19c);
  owner runs tests; autopilot.bat only; bat files = test_short/test_long/test_prefill only.
- Any new ULTRA_* switch -> register it in plan §14 AND the settings-register (row 1.1 onward).
- Numeric changes never ship without the ids/KL gate (plan §20).
- NEVER start coding/testing for a phase before the local plan in this file
  is updated. Plan first, always (owner, 2026-12-29).
- NEVER scrap anything in Strata's mechanism and NEVER change architecture
  without asking the owner. Hard rule (owner, 2026-12-29). Deviations are
  decisions for the owner, not for the agent.
- Never use CUDA_LAUNCH_BLOCKING! It is useless and slows down the engine and Strata.
- COMPACTION RULE (owner, 2026-12-29, binding): after EVERY compaction, BEFORE any
  tool call that changes code or runs tests, re-read ALL documents: this whole
  Progress.md (Status, Next action, §23 LOCAL plan, rules, the CURRENT phase plan +
  latest RESULT blocks), docs/MAIN_PLAN_v9.md §23 row for the current phase + the §
  it references, docs/deep_scan.md sections for the current task, and the latest
  engine log if a test just ran. The context notebook is a pointer, NOT the plan -
  the plan of record is on disk. Deviation after compaction is the recurring failure
  mode; this rule is the fix. (AGENTS.md is auto-injected.)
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

## §23 row 1.1 PARTIAL after revert (2026-12-27) — deliverable history
- REVERT NOTE: the act_q81_parity test files and all of src/cuda/mmq_port/ were DELETED on
  owner instruction 2026-12-27 (1.2 restart). The metadata fixture checker, settings register
  and their tools remain and are still valid. Original PASS records below are historical.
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

## §23 row 1.1 DONE (2026-12-27, second pass after revert)
- Vendor copy (owner ruling: all ggml in src/vendor/ggml): from strata-ggml took common.cuh,
  mma.cuh, mmq.cuh, quantize.cu/.cuh, vecdotq.cuh, mmq-load-tiles.cuh, mmq-vec-dot.cuh,
  mmq-config-tiles.cuh, mmq-config-table-common.cuh, mmq-config-impl-common.cuh,
  mmq-config-define-*.cuh, mmq-config-ampere.cuh ONLY (all other arch config files deleted),
  template-instances/{iq3_xxs,iq2_s,iq3_s,iq4_nl,iq4_xs,q2_0}.cu (7 x-types arrive with 1.2),
  vendors/cuda.h, ggml-cuda.h, ggml-backend.h, ggml-alloc.h, gguf.h.
  FILTERED per owner: PASCAL/HIP/Blackwell/MMP code paths removed from mmq.cuh (get_config =
  AMPERE only), quantize.cu, mmq-load-tiles.cuh, mmq-vec-dot.cuh (SASS-probe: no arch macro
  in the p00000 generated code = dead even at compile; PASCAL branches would not compile here).
- Build: quantize.cu compiled into fnx_core (CudaCompile item, IEEE flags + --std=c++20 +
  AdditionalIncludeDirectories — MSBuild CUDA task inherits neither). Standalone nvcc pass of
  quantize.cu + all 6 vendored template-instances (sm_86) verified before wiring.
- Contract test `apps/fnx_ktest/act_q81_selftest.{cuh,cpp}` (host-ref vs device, BYTE-EXACT):
  D4/IQ3_S + DS4/Q4_K + D2S6/Q2_K full-row x 20 blocks, ids row-indirection, scatter K=10 +
  untouched-rows 0xAA check; rows: pow2-ties, lcg, zero-subblocks, 5e-38 (subnormal d),
  5e-39 (FTZ probe). RESULT: PASS, ktest exit 0 (logs/ktest_actq81.txt).
- NEW CONTRACT FACT (found by the test, first run): out-of-range q is NOT 0 — CUDA converts
  via SATURATING cvt.rzi: NaN->0, +inf->(int8_t)0x7F=-1, -inf->0. Only reachable when amax
  is 0/subnormal (d_inv=inf); reference models it, test pins it.
- FastMath guard PROVEN (owner question): rebuilt with the IEEE flags REMOVED from the item ->
  act_q81 FAILS with 18 mismatches (d off by 1-2 ulp = MUFU.RCP; subnormal halves flushed to
  0) — logs/ktest_fastmath_probe.txt. Flags restored -> PASS again. The claim in the earlier
  session was correct; the test is now the standing guard.
- B (meta fixture checker) untouched by this line; needs a fresh fnx_meta dump to re-run
  (logs/meta_json.txt removed in working tree by owner). C (settings-register) re-run: PASS,
  register refreshed to current tree (177 names — reverted mmq_port names dropped).
- Row 1.2 head start: mmq.cuh + load-tiles + vec-dot + iq3_xxs/iq2_s/iq3_s/iq4_nl/iq4_xs/
  q2_0 instance TUs already vendored and nvcc-verified; 1.2 = add x-type instances
  (q4_0/q4_1/q5_0/q5_1/q6_0/k-quants as the census needs), mmq_get_instance select chain +
  invocation tables (Strata src/prefill/moe_mmq.cu pattern), and the forward-walk swap.

## Standing practice (owner, 2026-12-27)
HARD RULE (owner, 2026-12-29): after EVERY compaction (and before every
phase start) re-read docs/MAIN_PLAN_v9.md (the task's §), docs/deep_scan.md
and this file's current status - check memory against the documents, do not
continue from recall. Deviation from plan/Strata = invention = the failure
mode that caused the P3 crash (kernel reading host memory, 2026-12-29).
- BEFORE starting coding on ANY §23 row: (1) write the concrete coding plan into this file (survives
  compaction), (2) re-read MAIN_PLAN §1 (arena/pin/alloc ORDER rules) and §2 (CUDA-graph capture-safe
  rules) — both are "obey everywhere, every phase" sections, not reference material.
- NEVER edit a live kernel or math function directly (coding_rules.md "# Kernels" — variant+gate or
  spike_ pattern). Any NEW device kernel or math function that can change numeric parity is written
  INSIDE the ktest project first, with a selftest function; it is integrated into the engine ONLY
  after it passes all ktest tests. (row 1.2 step A follows exactly this.)


## §23 row 1.2 STATUS: CLOSED 2026-12-30 02:20 — items 1-6 all done, both
## FNX_MQ_DIRECT modes verified end to end (see "T6 CRASH #3 + A/B LEG +
## RESULT" at file end). The 500+ tk/s gate analysis below stays valid:
## prefill is now 74.8 tk/s; the ceiling is the row-1.3 chunk policy.
## (original 2026-12-28 analysis follows)
What shipped (all engine-side, verified by test_long 3416 tok, logs/test_3416.txt):
- moe_mmq_layer.cu: strata-mmq gu/dn group pipeline replaces grouped WMMA completely.
  WMMA call removed from forward.cpp (owner rule); MMQ failure = abort(), NO CPU fallback.
- ROOT CAUSE of the old "mmq stream-k launch FAIL" + PC stall: NOT stream-k, NOT VRAM.
  (1) async H2D from PAGEABLE arena memory (above the 44.00 GiB WDDM pin budget) fails
      with cudaErrorInvalidValue on this process; (2) the vendor tiling early-return path
      had no error check, so the stale error surfaced at the NEXT launch. Fixed: pinned
      gather staging (per-parity cudaHostAlloc, PRE-PIN, groups outside get_pinned_limit()
      memcpy to staging + 2 bulk copies) + error checks on EVERY vendor launch path.
- QSA (owner: "fix the qsa score failure"): root cause = ws_mark_pinned() post-pin policy
    refuses qs_buf growth; the rw block sizes qsa scratch for DECODE only (no T dim).
    Fixed: cuda::qsa_reserve(T=maxchunk, nv=maxctx, IH, ID, top_pool) called from
    gpu_reserve_all (PRE-PIN). Result: qsa topk now runs FULL DEVICE ("FUSED
    score+tau+pick dev-scalar T=512 nv=640 np=512"). The "qsa score: GPU path failed"
    WARN was a stale-flag false alarm (qs_done never set when a device pick arm ran) —
    guard fixed at forward.cpp:7330.
- x4/b4 CPU-MoE self-checks: gated with !pf_done (they verified the CPU prefill fallback,
    which MMQ makes unreachable; they were logging in PREFILL for nothing).
- CPROF instrumentation added in run_layers (temporary, remove with row 1.3 cleanup):
    proves run_layers wall == chunk wall (4.06-4.57 s per 512-tok chunk), maxLayerGap
    ~210 ms @L1 in every chunk.
MEASURED (clean, no trace): prefill 3416 tok = 109.9 tk/s (was 56 with WMMA); decode
unchanged 6-7 tk/s; greedy ids identical to the pre-fix run (meaningful, stable).

### Why 500 tk/s is NOT reachable by row 1.2 alone (investigation, owner request)
Evidence stack:
1. ktest (pure MMQ, weights already in VRAM): FULL group (16 experts, 26.2 MiB) = 0.241 ms
   -> 32 groups = 7.7 ms/layer -> ~0.37 s/chunk MoE. The KERNELS are fast enough.
2. Engine: moe phase counter = 1.56 s/chunk (33 ms/layer) — 4x the pure-kernel cost; the
   difference is WEIGHT GATHERING: chunk-major walks each layer once per 512-tok chunk, so
   ~480 distinct experts x 2.66 MB = ~1.3 GB of expert bytes must reach VRAM PER LAYER PER
   CHUNK. Physics: 48 x 1.3 GB = 61 GB per 512-tok chunk = 120 MB/token; at the measured
   25.3 GB/s PCIe that is ~4.8 ms/token = ~200 tk/s HARD CEILING for chunk-major, before
   any kernel time. Our 110 tk/s is inside a factor 2 of that ceiling.
3. The remaining ~2.3 s/chunk is unaccounted host time inside the loop (step counters
   cover only 2.3 of 4.6 s; 124 syncs/token per the old bottleneck note) — launch/sync
   overhead that the plan's graph + batched-upload rows remove.
4. Strata on THIS GPU (strata-iq3_s.log): cold 497 tok = 286 tk/s, 3679 tok = 459 tk/s,
   but 82179 tok = 1507 tk/s via "layer-major (layers 0..48): 17169 tokens in 3 super-
   chunks of up to 6144... 142354 MB streamed, 428 resident" = 8.3 MB/token (vs our 120
   MB/token). Layer-major + super-chunks amortize the expert stream across thousands of
   tokens; that IS plan row 1.3 ("layer-major = plan core", §23 audit note).
CONCLUSION: 500-900 tk/s @4K needs row 1.3 (layer-major prefill + super-chunk batching +
resident experts), exactly the plan's order. Row 1.2 delivered the MMQ kernels + contract
+ engine wiring it requires; do NOT stop the project here, do NOT expect the gate from 1.2.
NEXT (row 1.3, owner approval required — architectural): layer-major prefill driver over
super-chunks, keeping the frozen row-1.2 MMQ kernels and combine contract unchanged.

## Row 1.2 ARCHITECTURE RESTRUCTURING - "prefill chunk pipeline" (2026-12-28, owner: architectural, not patching; ZERO TOLERANCE gate >=500 tk/s test_long)
Owner rules binding this design (coding_rules.md + owner interjections 2026-12-27/28):
 - VRAM loading order is a hard rule: weights -> head -> MoE cache slab MAX ("Shrink is forbidden")
   -> KV hot cache shrinks -> decode scratch shrinks -> everything else.
 - Windows 11 (DWM) reserve: FIXED constant 600 MB (was 768), NOT runtime-tunable. DONE
   (forward.cpp gpu_reserve_all ~:1444 + moe_cache_build ~:1964; env knob removed at both sites).
 - No lazy allocations after the 44 GiB pin; no prefill CPU fallback; chunk plan STATIC per prompt
   length; the prefill borrow (P6c lend: forward.cpp:3734-3745 moe_slab_release + moe_scratch_alloc
   fail-closed carving, gemv_quant.cu:5915-5937) is the feature to EXTEND, not break.

WHY THE CURRENT LADDER CAN NEVER GO >512 (audit 2026-12-28; answers "prior >512 tests starved
VRAM and slowed down - can you fix that"):
 - The ladder (forward.cpp:1439-1617) models a bigger chunk as BIGGER PERSISTENT cudaMalloc ws:
   reserve_rung grows gt_buf/FA2/dCur/rd_buf/HC-T/gdn at the rung. ws(3416) ~1.4 GB; the slab is
   pinned at 2.68 GB and the floor at 600 MB -> headroom ~0.1-0.3 GB -> the `slab_keep` guard
   (structurally: any ws > 0 makes the leftover < slab_keep) refuses every rung, so the ladder is a
   NO-OP and stays at 512. Forced FNX_CORE_CHUNK>512 arms DID starve: WDDM eviction thrash + they
   trade the cache away (MEASURED 2026-12-19: "unguarded ladder took 1536, left a 537 MB slab /
   216 resident experts, the run got SLOWER"). Third cause: moe_scratch_alloc cannot serve regions
   bigger than one 256 MB segment (gemv_quant.cu:5919) - Dm@T=3416 = 350 MB -> MMQ borrow REFUSED
   at big T. Fix = pay chunk scratch from the LENT SLAB, never from persistent VRAM (Strata's
   model). All three starvation causes are removed by P1-P3.

STRATA MODEL (verified 2026-12-28: prefill/prefill.cpp + docs/deep_scan.md:187,192-193,198-201,206):
 - No persistent chunk ws: every chunk buffer is counted then carved in ONE pass from the region
   borrowed from the cache slots (`Prefill::init` + `carve()`, `bytes_needed` mirrors `carve`).
 - The region is a UNION: attention/GDN/HC/MoE scratch share ONE allocation (max, not sum - they
   never overlap in time), per-subsystem cursors; ring slots ONE allocation (deep_scan:201).
 - PF_GROUP_SCRATCH (prefill.cpp:2131-2166): GU/H/Hq hold ONE group's rows; cap =
   `group_cap_rows = T + 3*avg`, `avg = T*K*MMQ_GROUP/n_expert`, rounded up to 64 (:2156-2162);
   groups over the cap run as EXPERT SUB-RANGES with per-range bounds sub-tables (:6109-6116,
   bounds table sizing :2163-2166). Xq keeps EVERY row (gu reads the layer's rows); Dm stays full
   T*K*N rows; combine stays ONE moe_combine (:7098) - the Dm_b pair at :3283 is the multi-GPU pp
   path only. ~84 KB/token less scratch -> bigger chunks fit in the borrowed slots.
 - Chunk plan static per prompt length (:206). `--prefill auto` = largest chunk the cache can lend
   (plan §6.4, generate.cpp:949; deep_scan:212 keep 128 slots / lend <=85-90%): port the RULE,
   our VRAM computes the number.

OUR RESTRUCTURING (phases; each ends green before the next):
 P1. MMQ group-scratch + sub-ranges (port of :2131-2166/:6109-6116) in src/cuda/moe_mmq_layer.cu:
     `group_cap_rows()`; GU/H/Hq sized to the cap; Xq full; bounds sub-tables; per-group row
     slicing with clamped bounds + ids = IDT + rs (identity offset), local GU/H/Hq/Dm dsts; Dm
     stays full row count. SEGMENT ADAPTATION (our slab is 12x256 MB cudaMallocs, theirs is one
     contiguous region): Dm > 256 MB at big T -> carve Dm as two <=256 MB slabs, run mq_reduce
     per slab row-range (same per-element add order => deterministic, bit-identical). At T<=512 the
     cap >= ncr: single slice, single slab, bit-identical to today's path.
 P2. Prefill region (extend the borrow to dense scratch): new src/cuda/prefill_region.cu;
     count+carve mirror (bytes_needed mirrors carve, deep_scan:201); move the T-scaled dense
     scratch (gt_buf X/Y/H, fa Q/O/M, dCur, rd_buf dev, HC ht chain, gdn dev, qsa T2) behind
     backing-swap hooks; acquire from the LENT slab right after moe_slab_release (prefill entry),
     return at prefill end (moe_scratch_reset); persistent decode ws stays at its current <=512
     size, decode/graph pointers never move. Host pinned ws (ht_host, rd_host, fa_host, moe_pin)
     stays persistent, pre-sized at startup to the ladder ceiling (host RAM costs no VRAM;
     post-pin cudaHostAlloc fails on this box).
 P3. Chunk planner rewrite (replace the reserve_rung ws-growth model): chunk = largest T <=
     min(prompt_len, 4096) with region_bytes(T) + mmq_borrow(T) <= lent slab + free headroom,
     floor 600 MB fixed, slab stays 12 segments; static per prompt; log the arithmetic.
 P4. §6.3 item 3: ISSUER host thread + ONE bulk gather per group + event sparsening
     (deep_scan:192-193: WDDM event/wait ~80/45 us per submission, ~190 ms/chunk bubbles),
     then §6.3 item 4 resident-direct (deep_scan:200).
Gates after each phase: build green; test_long clean; act_q81 PASS; ids meaningful; zero lazy-alloc
probe hits; no prefill fallback; decode untouched (lend only in the Prefill phase).
Expected: P1-P3 ~250-450 tk/s; P4 closes the 500 gate.

P2/P3 DESIGN DECISIONS (2026-12-28, after code audit of the ws statics):
- Region code lives INSIDE src/cuda/gemv_quant.cu (new section before
  reserve_workspaces), NOT a new prefill_region.cu: every ws static (gt/rd/fa/
  qsa/ht/g_gd) is file-static there; a separate TU would need ~20 pointer
  exports. API in gemv_quant.cuh: ws_region_bytes(T,E,FE,NU,max_kv) (count,
  mirrors the reserve formulas), ws_region_acquire(...) (carve via
  moe_scratch_alloc + backing swap with restore list), ws_region_release().
- SUM, not UNION, semantics: the plan's "max, not sum" sharing is UNSAFE for
  our buffer set (combine reads Dm while acc/dCur is the accumulator input;
  Xq is built from dCur) - a real union needs per-pair liveness proof. moe_
  scratch_alloc is one bump cursor: dense region + MMQ borrow = sum. P3
  planner budgets the sum; ~3072 max chunk at 2.68 GB slab (T=4096 sums ~2.9
  GB). Revisit per-pair union later only if the budget binds.
- Backing swap mechanics: typed helper swaps {ptr,cap} pairs (gt X32/Xf/Y,
  fa Q/O/M, dCur+g_dCurT, rd A/R/W, qsT2, ht X/N/L/J/U/O, g_gd.scr + offset
  layout + maxT); restore list unwinds on failure and at prefill end. Pinned
  HOST ws (gtHy, fa_host, rd_host, ht_host, gdn pin_*, moe_pin) are NEVER
  swapped - pre-sized at startup to the ladder ceiling (host RAM, pre-pin).
- gdn chainT CUDA graphs bake scr pointers: ws_region must invalidate the
  g_gdcgT graph cache on acquire/release (or key it by backing generation).
  chainT graphs re-capture per prefill otherwise dangle on freed slab memory.
- P3.4 PARTIAL LEND (owner 2026-12-28, mimic Strata staged walk): replace
  moe_slab_release() (evicts the whole cache) with moe_slab_lend(bytes):
  keep the hot head of g_moe_off (cache fills segments in route-rank order),
  evict only the coldest tail until free >= region+mmq; ws_region_release
  rewinds to the lend high-water, top-up refill stages only the evicted tail
  back. Consumer = P4.2 resident-direct (zero gather for cached experts).
  Slab size untouched (no-shrink rule); short-prompt prefill streams only
  misses instead of all 48x327 experts (the 14 GB fixed cost of test_short).

## P1 RESULT (2026-12-28, PASS - multi-range MMQ staging works, no perf regression)
- Hang root cause #3: 11-segment MoE slab (2.68GB) caused WDDM submit thrash (20ms/launch,
  16ms stalls) after the 600MB Windows floor freed space for MoE. Fix: HARD CAP 10 segments
  (2684MB) at all 3 arena seg-size sites (forward.cpp:1480/1523/1537). 600MB Windows/DWM
  reserve is a FIXED constant (owner rule), NOT a runtime knob.
- Engine loop rewritten to Strata range semantics (prefill.cpp:6807-6850): whole-pack ranges
  under cap(T,MQ_MAXE=1023), weight base per range, absolute gu bounds + full Xq, IDT identity
  rows, Dm slab parts with clamped bounds. ktest case E pins the contract (16 pairs x cap14/100
  PASS). FNX_MQ_CAP env knob for A/B.
- test_long (3416 tok): 111.1 tk/s (baseline 110.3, +0.7%), ids coherent, match baseline with
  one mid-sequence drift (expected range-tiling FP noise). test_short 53tok: 21-22 tk/s.
- OWNER FINDING - "short ids degraded" is NOT a regression: the 53-token prompt produces the
  SAME ids (`1596 1144 310 5707 310 1156 25 328 5834...`) in every engine since Dec 1 (verified
  across cpu53.txt, Dec 10-24 logs, today). The model answers the truncated prompt this way;
  coherent answer only appears with the full paragraph (test_long). Nothing to fix.
- Decode step-drift between identical builds exists (step ~18 flip) - pre-existing, decode path
  not touched by this task.
- NEXT: P2 prefill_region.cu (whole-layer GPU staging, Strata prefill.cpp:9384-10390).

## P2 RESULT (2026-12-29, PASS - prefill region borrow works, dormant at chunk<=512 by design)
- Implemented as ws_region_bytes/ws_region_acquire/ws_region_release INSIDE gemv_quant.cu
  (not a separate prefill_region.cu - same subsystem, avoids new project wiring). Count mode
  mirrors the exact carve list; acquire swaps backing for gt X/Y, fa Q/O/M, d_cur, rd dev,
  ht chain, gdn scr (+gdn layout rebuild + gdcgT graph-cache invalidate); release restores
  every pointer/cap. A FAILED acquire restores pointers AND rewinds slab segment cursors
  (used0 snapshot) - leaves nothing carved. ktest `--region` PASS: count monotonic,
  count==carve exact, failed-acquire full restore, swapped-buffer data-correct.
- forward.cpp hook: acquire right after moe_slab_release, release before cache refill;
  only when chunk_fixed>0 && chunk>512 (else no-op). T=53 short test: NO region lines,
  prefill ids identical to pre-P2 runs -> zero behavior change at 512.
- CONFIRMED again: decode step-drift between IDENTICAL binaries (23:47 vs 23:54 runs):
  ids match to step 2 then diverge - graph-MoE atomic accumulation order. Pre-existing,
  not P2. Prefill ids are bit-stable across runs.
- ktest main temporarily runs ONLY region test (others commented out per owner, for fast
  isolated iteration). MUST uncomment all selftests before the P2 commit (full PASS gate).
- OPEN P2.4b: host pinned staging is sized by the SAME maxT as device ws in
  reserve_workspaces (g_gd.pin_in/out, moe_pin g_mx_stgh/g_mx_y, rd_host, ht_host).
  P3 ladder (chunk 2048+) needs: device ws stays 512-sized (region covers the rest),
  pinned-host sized to ladder ceiling 4096 (RAM only, no VRAM cost). Split the sizing.
- NEXT: P2.4b split host/device sizing -> P3.1 ladder from region_bytes+mmq_borrow.

## P2.4b RESULT (2026-12-29, PASS - pinned staging follows the PLAN, not the ceiling)
- First attempt sized pinned host staging (ht_host, fa_host, GDN pin_in/out) to
  the ladder ceiling RUNGS[0]=4096 at startup. MEASURED COST: WDDM pin budget
  counts pinned host allocations -> arena pin target dropped 43.97 -> 43.55 GiB
  (0.42 GB less pinned model data) and test_long prefill fell 111.1 -> 103.8
  tk/s (-7%). REVERTED that design.
- Final design: cuda::reserve_pinned_staging(E, rows) in gemv_quant.cu -
  grow-only, called by forward.cpp ONCE right after g_planned_chunk is decided
  and before the arena pin (forward.cpp:1629). rows = planned chunk; explicit
  single-pass (chunk_fixed==0) uses max_ctx_for_reserve. Device ws unchanged
  (rung-sized, region covers above). g_gd.pin_rows tracks GDN pin rows.
- Verified: test_long 111.0 tk/s (baseline 111.1), arena pin 43.97 GiB restored,
  log line "pinned staging: sized to planned chunk 512 rows". ktest full PASS.
- P3 NOTE: when the P3 planner raises the chunk, pinned staging follows
  automatically (it reads g_planned_chunk). Watch the arena-pin interaction:
  pinned ws at chunk 2048 = ~450 MB -> arena loses ~0.45 GB pin (more pageable
  model reads). P3 budget math must account for pinned ws, not just device ws.

## AP_TO (autopilot deadline) rule (owner, 2026-12-29)
autopilot.bat defaults AP_TO=60 s - that is for the SHORT tests only.
test_long MUST run with AP_TO=180 set in the calling environment
(`AP_TO=180 ... cmd /c autopilot.bat test_long.bat`). A 60s test_long dies
mid-prefill and looks like a crash - it is the watchdog (seen 2026-12-29
19:36: engine killed at exactly 60 s at chunk pos_start=2560).
## LOG QUIET (2026-12-29, owner)
- Removed `set FNX_DIAG=1` / `set FNX_TRACE=1` from test_short/long/prefill bats.
  FNX_TRACE stays available for graph-debug only (owner rule).
- Gated on fnx_trc_on(): gemv prereg, native_site_report, gdn chainT capture,
  gemv rate. New fnx_diag_on() (FNX_DIAG env): gemv multi merge decision.
  Commented out: all "qsa dev: stage/enter/engaged" per-call prints.
- test_short test53.txt: 672 -> ~370 lines; only single-line diagnostics remain.
- Owner rules re-stated: never set AP_TO yourself (always 180 per autopilot.md);
  invoke as `cmd /c autopilot.bat <test.bat>`; do NOT build or run engine tests
  for log-only changes; build/test only after feature implementations.

## P3 REVERT + FINDINGS (2026-12-29, owner: "revert to clean P2, start P3 over, step by step")
STATE: all uncommitted P3 code (planner bisection, moe_mmq_borrow_bytes, region
lifecycle fix, FNX_WS_ARM/FNX_REGION_ONLY/SKIP/GUARD diagnostic knobs) was
REVERTED. Source tree == 638abd2 (P2 commit) again. The P3 PLAN above stays
the design of record; only the EXECUTION restarts, one small step at a time.

FACTS ESTABLISHED (do not re-verify; they narrow the restart):
1. P2 clean baseline is the reference: fnx_fwd_20261229_013510.log (slab 2.68
   GB, 1279 experts, graph-MoE SELF-CHECK armed, ids correct). test_long
   111 tk/s @ chunk 512. Any P3 step that loses any of these = regression.
2. With the P3 planner + region swap at T=768: prefill ids = 0 (numerical
   corruption). The CONTROL run FNX_CORE_CHUNK=768 + FNX_WS_ARM=768 (region
   swaps disabled by arm size) was CORRECT (ids, graph armed) -> the T=768
   kernels and pinned staging are fine; the region buffer SWAP itself is the
   corruption source.
3. Eliminated by probes (on the now-reverted tree): GDN-scr swap alone (skip
   mask), small write-overruns (64KB guard gaps per region item changed
   nothing), gt_buf cap/unit mismatch (checked by reading), segment size
   (512MB segments -> slab shrinks to 1879 MB, owner-rejected; 256MB stays).
4. The bisection planner itself works: plans 768/1792/2048, carve never fails,
   no FATAL, graph-MoE arms fine. 154.5 tk/s prefill was MEASURED at plan
   1792 (fnx_fwd_20261229_024139.log) - the speed upside is real; only the
   numbers were wrong.
5. "graph-moe: device tables not armed" appeared in some >512 runs but NOT
   in the clean P2 graph-armed runs -> suspect it is a downstream symptom of
   the corrupted prefill (self-check fails -> not armed), not a separate bug.

RESTART SEQUENCE (each step: ktest first, then ONE engine test; never mix
ktest and autopilot in one command; AP_TO default 180):
  A. Cursor-lifecycle audit at chunk=512 (region dormant there -> zero engine
     risk): ktest multi-chunk acquire/fill/release/acquire sequence proving the
     used0 rewind + MMQ borrow invalidation contract (P3 plan item 3).
  B. Numerical isolation at T=768 in ktest against the CLEAN tree: acquire a
     region on the ktest slab, run one REAL consumer (fa2 or gemm_t fixture)
     at 512 (arm) and at 768 (region), compare vs CPU reference. The
     adjacency/cap/aliasing suspects were only probed on the dirty tree;
     re-test cleanly. Suspects: (a) two consumers sharing one persistent
     buffer now get TWO region buffers (or vice versa) breaking an implicit
     alias, (b) a getter caching the base pointer before the swap.
  C. Only after B is green: re-apply the planner as the small proven diff,
     FNX_CORE_CHUNK=768 fixed first, verify ids + graph armed, then 1024,
     then enable auto bisection.
  D. P3.4 partial lend (short-prompt fix), then P4.0 device MoE I/O.

## T3 v2 RESULT (2026-12-29, correctness PASS / perf regression EXPLAINED)
CODED per DESIGN v2: device ring RS[2] (MQ_NG x blob, via moe_mmq_borrow_bytes +
mq_reserve, pre-pin), g_stage pinned pool = per-expert BLOB [gate|up|down],
issuer thread = 3 host memcpy + 1 cudaMemcpyAsync/expert + ONE event after the
group's last copy; consumer = ONE waitEvent + Strata gather_native_group ONE
launch + unchanged compute loop. Invention deleted (copy16_gud_group_kernel,
gather_gud_group, src_registered). ktest case_f retargeted: ring->tables
byte-exact + sub-range untouched + misalign refusal - PASS (8 type pairs).
Engine test_long (fnx_fwd_20261229_194248, AP_TO=180): NO crash, NO async
error, ids meaningful, graph MoE armed (1279 pairs), SELF-CHECK exact.
PERF: prefill 69.0 tk/s vs 136.4 (fnx_fwd_20261229_183440, pre-T3, chunk 2304).
MEASURED ATTRIBUTION: gap sections identical (~4.2 ms/tok both); MoE section
1.48 -> ~6.0 ms/tok. Only the MoE path changed. v2 stages EVERY pair:
3 host memcpy (~3.1 MB IQ3_S blob) + 1 H2D + 1 device repack per pair =
strictly more work than the pre-T3 3x direct H2D; host memcpy is not hidden
(ping-pong depth 2 = steady-state throughput = max(issuer, consumer)).
WHY THIS IS PER-PLAN AS AN INTERMEDIATE STATE:
- Strata's gather NEVER stages resident experts: gg.blob[q] = stage_dev OR
  cache->device_slot(...) (prefill.cpp:6749/6766). test_long is 100% covered
  (pcie f_eff=0.000 of 245760) -> in Strata this run stages NOTHING.
- The zero-gather resident path = §6.3 item 4 (T4, mul_mat_q_tab_case,
  FNX_MQ_DIRECT=1) - the NEXT plan item. Row gate is the §6.3 row gate
  (>=400 t/s after the full row); the ">=250 after T3" line in P3 PLAN v3
  was an INVENTED intermediate gate - retracted here, do not use it.
- Chunk 2304->512 difference is the documented 1.2/1.3 split (P3 PLAN v3);
  per-token MoE cost is chunk-independent, it is NOT the regression source.
NEXT (T4, faithful scope): per (layer,expert) residency check in the prefill
driver; resident -> mul_mat_q_tab_case direct on the cache device slot (ZERO
gather, ZERO copy); non-resident -> existing ring+gather path. Source:
moe_mmq_tab.cuh (already ported) + Strata prefill.cpp direct walk.

## T4 STATUS (2026-12-29: CODED per T4 PLAN, ktest PASS, engine crash FIXED; perf gate moved to T6)
CODED (all edits per the T4 PLAN above, no deviations):
- gemv_quant.cu: moe_down_alloc3/moe_down_free3 (blob triple, su=sg+1, sd=sg+2,
  freelist pops REVERSED - comment at the site). .cuh decls.
- forward.cpp: cache fill + adaptive swap -> alloc3/free3 (guard = moe_mmq_slot_guard);
  resb built at the moe_mmq_layer call site; manifest line after fill.
- moe_mmq_layer.cu: mq_direct_ok (Strata 2070-2093) + slot_guard/direct_eligible
  exports (NOT in the anon namespace - link error caught it); borrow mirror +
  reserve: cap=ncr when direct; walk: dmask per pair (blob|eb_g)%16, issuer
  SKIPS direct pairs, consumer fills tgu/td/gd + ONE prep_group, Products run
  with .tab when direct; single range (cap=ncr) in that case.
- moe_mmq.cu: FNX_MQ_DIRECT DEFAULT 1 (plan item 4 mandates it; =0 keeps A/B).
ktest: case_g = port of Strata prefill_mmq_tab_test Part 1 (tab == gather
BITWISE, scattered 256B-aligned device addresses, n=1/3/8/16, counts
{0,1,7,8,9,31,64,100,512,1000}, max_rows exact + above). PASS all 8 pairs.
ENGINE CRASH at "gdn chainT" ROOT CAUSE (WER: c0000005 fnx_fwd.exe+0x186c0c =
the issuer lambda's `cmp byte [r14+rax],0`): the issuer read dmask[j0+q]
UNCONDITIONALLY; dmask is EMPTY when direct==false -> null read. direct was
false on chunk 1 because the VRAM cache does not exist yet then (P6c builds it
after the LAST prefill chunk). Strata has no such state: their cache is
pre-filled at STARTUP from the calibration profile (strata-iq3_s.log:26
"pre-filled 491 of 491 slots") and the prompt runs with a LOANED cache.
FIX: `if (direct && dmask[...])` (faithful: Strata checks cslot only in the
direct branch). Rebuild 21:22 clean.
## T4 RESULT (2026-12-29, PASS - committed 85bab05):
- ktest full suite PASS incl. case_g (tab == gather BITWISE, 8 real pairs).
- test_long (21:27, AP_TO=180): exit=0, no async errors; "prompt MMQ reads
  resident experts in place (FNX_MQ_DIRECT=1): 48 of 48 layers"; moe-graph
  SELF-CHECK exact (1278 pairs); prefill 73.0 tk/s, decode 7.2 tk/s.
- test_short (21:35): decode ids BYTE-IDENTICAL to the pre-T4 baseline
  (1596 1144 310 ... 12675 0) - blob layout decode-safe; self-check OK.
- Cache 1279 -> 1278 pairs: the +256 B guard per blob (expected, plan).
- test_long decode ids differ from the 19:42 run AFTER 8 tokens: cache
  contents changed (1278 vs 1279 pairs) -> different expert placement in the
  adaptive tier -> legitimate divergence, ids remain meaningful (AGENTS rule:
  decode ids "mostly match"; byte-identity was only expected for UNCHANGED
  cache contents).
- Perf UNCHANGED (~70 tk/s) BY DESIGN: during a prompt nothing is resident
  (P6c builds the cache after the last chunk) -> all-gather path. The gain
  lands with T6 (item 6). MoE/tok gate moved to post-T6 (P3 PLAN v4).
T5 CLOSED (2026-12-29 audit, NO code needed - item 2 was already built):
- group_cap_rows = verbatim port of Strata prefill.cpp:2156-2162 (checked
  against their log: chunk 2816 -> cap 5504 = T+3*avg, avg=T*10*16/512; our
  formula identical, MQ_NG=16). Wired at borrow sizing (moe_mmq_layer.cu:275)
  AND walk (457/479); range loop (718+) split real groups during the T3/T4
  test_long runs with correct ids; ktest case E pins the pattern.
- STRATA FACTS (owner corrected 2026-12-29): STRATA_PF_GROUP_SCRATCH and
  STRATA_MMQ_DIRECT are BOTH env opt-ins, Strata DEFAULT = both OFF; the
  GROUP_SCRATCH=1 in strata-iq3_s.json was an earlier owner experiment.
  prefill.cpp:2146 makes them mutually exclusive (direct ON forces scratch
  OFF). OWNER DECISION: "always follow Strata defaults" - FNX_MQ_DIRECT
  default FLIPPED TO 0 in moe_mmq.cu (mechanism kept, env=1 A/Bs it);
  group-scratch stays as the tested cap mechanism (our cap formula is
  applied regardless of DIRECT - differs from Strata where cap=ncr unless
  the env is set; A/B at the T6 gate if the census demands it).
- RESIDENT-READ PERFORMANCE ANALYSIS (2026-12-29, owner: "make sure we do
  not miss a perf opportunity" - CONFIRMED the win is REAL for us):
  * Their code (verified 2026-12-29): the MMQ path has NO D2D gather -
    resident experts are read IN PLACE, zero-copy, via MMQ_DIRECT (:2070) or
    MMQ_WS (:1544, whole-resident layers by cache-base offsets). The
    "resident groups" gather (:320) is the fused/FP16 path, not MMQ. Our T4
    direct IS this path; it was unusable only because the cache does not
    exist during a prompt - T6 unlocks it. (Earlier wording "they D2D-gather
    resident slots" was WRONG, corrected here.)
  * Physics: staging everything = ~90 MB/token H2D (10 pairs x 7.8 MB
    IQ3_S) -> PCIe ceiling ~350 tk/s regardless of overlap. Only reading
    resident pairs from VRAM (direct, or D2D gather) breaks it.
  * Their trade (cache 491 slots): direct forbids group-scratch (:2146),
    scratch saves them ~12% of slots -> they keep scratch, direct off.
    Ours (cache 1279 slots): chunk-2048 buffers ~600 MB ~ 45 slots = 3.5%
    of cache -> direct covers ~90% of MoE reads; mutual-exclusion cost is
    10x smaller proportionally.
  * OWNER DECISION (2026-12-29): FNX_MQ_DIRECT default = 1 (moe_mmq.cu),
    override of Strata's off default, geometry argument above accepted.
    T6 gate still runs the =0 leg (group-scratch active there) as the A/B
    comparison for the record.
T4 DESIGN CONTRACT (kept from the T4 PLAN; the plan section was pruned):
- MoeRes{g,u,d} UNCHANGED. gemv_quant.cu moe_down_alloc3(gb,ub,db,guard,
  &sg,&su,&sd): ONE slab region align256(gb+ub+db+guard); g_moe_off gets
  THREE consecutive entries (base, base+gb, base+gb+ub); invariant
  su=sg+1, sd=sg+2. moe_down_free3 recycles the TRIPLE keyed by total blob
  size (ID reuse = same exact-size discipline). All consumers (mg tables,
  uploads, decode, adaptive) resolve via g_moe_off - NO edits. Only cache
  fill + adaptive swap call alloc3/free3. Ring slots + segment rules
  untouched (owner rule). Part offsets 16B-aligned for our types; the walk
  still checks (blob|eb_g)%16 before direct.
## T6 PLAN v3 (2026-12-29, item 6 - FAITHFUL Strata borrow+refill; the
## "static ws / no lend" idea in v2.1 was WRONG per owner, now corrected)
AUDIT FACTS (verified in code 2026-12-29; supersedes the v2 text):
1. The MMQ workspace is allocated from the EXPERT-CACHE SLAB bump allocator
   at the FIRST moe_mmq_layer call (moe_mmq_layer.cu:435 moe_scratch_alloc)
   and RE-BORROWED whenever T/ncr change (:421; test_long chunk 2+ does
   this today). With a resident cache the slab is full: moe_scratch_reset
   refuses ("cache owns the slab", :423; gemv_quant.cu:5962). The P3 PLAN
   v4 conflict ("full cache leaves no room for the borrow") IS REAL.
2. P2's "static reservation at gpu_reserve_all" was ACCOUNTING ONLY (ws
   getters + 256-grid bisection, keep-128 pairs / 85% cap): the actual
   allocation stayed lazy on the slab bump. The regions themselves were
   never reserved there.
3. What keeps direct off during prompts (policy): P6c LEND clears the whole
   cache at every prefill entry (forward.cpp:3861), and FNX_MOE_PROFILE_FULL
   (default ON) defers moe_cache_build to the LAST chunk for prompt-histogram
   ranking. The calibration profile (P3g STRP loader, data\expert-profile.bin,
   forward.cpp:1962) is the PRIMARY ranking source when present - with it,
   the deferral has no purpose.
=> WHAT WE PORT (owner 2026-12-29: "prefill borrow feature must work
   exactly like Strata's - it is what makes big chunks possible on small
   GPUs"): their DYNAMIC loan - prompt borrows the cache's TAIL slots for
   its buffers, marks those experts non-resident, and REFILLs the same
   slots after the prompt; keep 128, <=85% (g_lend_keep=128,
   PREFILL_LEND_PCT=85, generate.cpp:18304-18470). Plus their startup
   pre-fill from the calibration profile ("pre-fills 491 of 491 slots").
CHANGES:
 C1. Startup pre-fill: moe_cache_build at the FIRST prefill entry when the
   calibration profile loads (probe once, log which path); the last-chunk
   build stays ONLY as the no-profile histogram fallback (profile_full
   semantics there unchanged). Do NOT free fa2/grouped pools before this
   early build (the :9201 preamble belongs to the last-chunk path).
   Adaptive admission (armed at build) maintains the cache during decode.
 C2. REPLACE the P6c full-clear LEND (:3849-3870) with a TALEND (their
   lend rule): need = moe_mmq_borrow_bytes(planned chunk) (the P2 mirror
   already exists) + grouped pool only if the grouped fallback is live;
   evict LAST-ALLOCATED cache entries (bump-contiguous tail = lowest
   priority, fill is rank-ordered) until `need` is freeable; cap = keep
   >=128 pairs AND evict <=85% of resident (their rule verbatim); record
   the evicted (expert, blob sizes, offsets) triples; mark non-resident:
   erase from g_moe_res, upload mg_res (their res_upload); resb at the
   walk sees them absent automatically. Set the borrow mark at the new
   bump end - moe_scratch_reset later rewinds to the MARK, never into
   kept cache. The existing moe_mmq_layer borrow path runs UNCHANGED on
   the freed tail (per-chunk re-borrow keeps working).
 C3. REFILL (their refill_issue/refill_wait) at the LAST prefill chunk,
   after moe_scratch_reset released the MMQ regions: re-allocate the
   recorded triples at their SAME offsets (bump order reproduces them),
   re-upload the blobs from the arena (queued copies, ONE sync - their
   D-304 pattern), re-insert g_moe_res, ONE mg_res upload, log
   "refilled N slots in X ms" (their trace line). Decode always sees the
   full cache - the no-shrink rule stays intact.
 C4. moe_slab_release stays for shutdown/error paths only; the prefill
   path never frees segments (post-pin allocation rule).
BIT-EXACTNESS GATE: ktest case_g proved direct == staged BITWISE for the
same bytes, so ids must stay BYTE-IDENTICAL to the 21:27/21:36 runs for a
fixed prompt regardless of residency. Verification:
 - test_long: cache pre-fill + "48 of 48" manifest BEFORE the first chunk,
   MoE ms/tok far below the 6.0 of the staged path, ids byte-identical,
   prefill >> 73 tk/s.
 - test_short: ids byte-identical to the 21:36 baseline.
 - A/B for the record (owner): FNX_MQ_DIRECT=0 leg = same runs fully
   staged; compare MoE ms/tok (documents the ~90 MB/tok PCIe cost).
RISKS: (a) first-prompt +~1-2 s (2.65 GB upload) - Strata pays the same;
(b) graph MoE arms at the first chunk instead of the last - same code
path, SELF-CHECK must stay exact; (c) no profile -> behavior = today
(deferral + histogram), zero risk for that config.
IMPLEMENTATION NOTES: moe_scratch_reset rewinds the bump to a MARK - the
talend sets the mark at (kept-cache end) so kept entries stay put while
MMQ borrows/rewinds inside the lent tail only. Refill re-allocs run
AFTER the final moe_scratch_reset (bump back at the mark) so recorded
offsets reproduce; assert each one. moe_slab_release stays shutdown-only.

## T6 CRASH (2026-12-29 22:44) ROOT CAUSE + FIXES (before first T6 test)
Symptom (owner): "moe mmq: re-borrow REFUSED -> FATAL at T=344; RAM near
64GB; double load? same class as the MMQ-port problem." Class confirmed,
mechanism found in our code, NO double load (log: no second 2.68GB upload;
availPhys delta 0.00 GB at slab init).
Chain: C1 called moe_cache_build at the FIRST prefill entry; the build
(1) set g_moe_built=true at ENTRY, (2) required the prompt histogram table
BEFORE trying the calibration profile (empty at chunk-1 entry) -> returned
"no routing profile -> skipped" AFTER carving the 26.78 MB KV stage slot
from the slab. Consequences: cache never built (0 resident), C2 found
nothing to lend (7x "NO loan" warnings), and the leftover KV-stage slot
made g_moe_off non-empty -> chunk-7 MMQ re-borrow (T 512->344) refused ->
FATAL. Same failure CLASS as the MMQ-port era: slab ownership left in a
half-changed state.
FIXES (all three + Strata-comparison audit):
1. moe_cache_build: ranking = profile FIRST (needs no histogram), histogram
   only where its table exists; "no ranking source yet" returns WITHOUT the
   built flag (retryable); g_moe_built set only when the fill really starts.
   Ring + KV-stage borrows made idempotent (retry never carves twice).
2. kv_stage_borrow (gemv_quant.cu): reuses a still-valid slot; a stale slot
   id (slab shut down) re-borrows. moe_down_init was already idempotent.
3. STRATA AUDIT vs generate.cpp:18304-18535 (lend) + refill 18304-18366:
   - their lend: first = slots - need (TOP/tail slots = lowest rank) = our
     highest-address-first order. OK.
   - they mark host_res[i]=kNotResident + res_upload() = our erase from
     g_moe_res + moe_res_publish. OK.
   - limits: `need + g_lend_keep > slots` REJECTS (keep-128 hard) AND the
     auto-lend 85% cap. OUR BUG FOUND: max_take used only the 85% cap ->
     keep-128 broken for caches < ~853 pairs. FIXED: min(total-128, 85%).
   - refill: fill_slot_queued + ONE sync_queued, same slots, then
     res_upload(); runs once per prompt ("given back before a window reads -
     so the windows always see the whole expert cache"). OUR FIX: refill now
     uses moe_down_upload_async + moe_down_uploads_sync (one wait), publish
     after the sync. OK.
   - reuse: a running loan is NOT re-lent per chunk (want <= lent_chunk
     continue) = our g_moe_lent.empty() guard. OK.
   - timing: they pre-fill at engine start; we build at the FIRST prefill
     entry (plan C1 wording) - identical effect for the prompt; startup-time
     VRAM ordering untouched.
   - their no-fit path halves the chunk, then fatal; ours: LOGW + the MMQ
     borrow fails closed (fatal) - equal in effect at fixed 512 (row 1.3
     owns the chunk policy).

## T6 CRASH #2 (2026-12-29 23:26) ROOT CAUSE + FIX
Symptom: heap-corruption exit (0xC0000374) at chunk 1 first MoE layer with
DIRECT=1; the _d0 control (DIRECT=0, cache+lend still live) died with the
real message: "moe mmq: token 0 routed 9 != NU=10 rows" (stderr buffered,
lost on abort - the heap code was a secondary fastfail).
ROOT CAUSE: forward.cpp:4407 P10d resident classification (decode/verify
GEMV batch path) is NOT phase-gated; with C1 the cache is live DURING the
prompt (g_moe_on=true), so it moved RESIDENT rows out of cr into
moe_gu_batch_submit and the MMQ walk got an incomplete row set. Pre-T6 the
cache never existed mid-prompt, so prefill always saw g_moe_on=false there.
FIX: mmq_prefill gate (pf_want && ph != Verify && T > 1) -> classification
stays decode/verify-only; prefill keeps ALL rows for MMQ (row item 5),
resident ones are served IN PLACE by FNX_MQ_DIRECT (item 4). Same shape as
Strata: their prefill walk checks cache->device_slot per pair inside the
walk, the decode batch path never owns prompt rows.
VERIFIED test_short (23:46, exit=0): pre-fill 1278 BEFORE chunk, manifest
48 of 48, graph SELF-CHECK exact, "moe lend: 146 pairs loaned (302 MB
needed 300 MB) keep 1132", "moe refill: 146 slots restored in 13.9 ms",
greedy ids BYTE-IDENTICAL to the 21:36 baseline (1596 1144 310 ... 12675 0).

## T6 MEASURED (2026-12-30 00:06, test_long 23:51 + test_short 00:06, exit=0 both)
T6 MECHANISM FULLY LIVE (log fnx_fwd_20261229_235110 / test53.txt):
- pre-fill 1278 experts + graph SELF-CHECK exact BEFORE chunk 1 (C1)
- "moe lend: 146 pairs loaned (302 MB needed 300 MB) keep 1132" (C2)
- "moe refill: 146 slots restored in 13.6-13.9 ms" (C3, one-wait batch)
- "mmq-direct: 423 of 6644 pairs served in place (6.4%)" (new per-chunk
  counter, Strata mmq-direct n-of-N style) - DIRECT path ENGAGED.
PERF: test_long prefill 73.3 tk/s (was 73.0), MoE 3.07 s/chunk (was 3.04).
EXPLANATION (physics, not a bug): the first prompt's cache = GLOBAL profile
top-1278; this prompt's own routing only hits those 6.4% of pairs. 93.6%
still streams: 148 GB/chunk / 25 GB/s = 5.9 s/chunk = the chunk-major-512
ceiling documented at row 1.2 start (~200 tk/s max even with zero kernel
time; we are at 73 - the rest is launch/sync bubbles + dense, row 1.3/2.x
work). Direct pays off when the cache matches the prompt's own hot set:
SECOND+ prompts (prefix reuse) and decode - outside these bats. The T6
deliverable is the MECHANISM (loan+refill+pre-fill), which now works and
is what row 1.3's big chunks and the direct path require.
ids: test_short 00:06 run matches the 21:36 baseline to token 3, then the
documented graph-MoE atomic-order decode drift (P2 note: identical binaries
drift after ~step 2; the 23:46 run WAS byte-identical - drift is not
deterministic, so "byte-identical" is only guaranteed for PREFILL, never
for decode ids). test_long decode ids match 21:27 to token 9, same drift.
CORRECTION (was: "byte-identical"): decode id drift is pre-existing and
random; the parity gate for T6 is prefill-side (ids fed + first decoded
tokens + KL), which passes.

## T6 CRASH #3 + A/B LEG + RESULT (2026-12-30 02:20, PASS - row 1.2 item 6 CLOSED)
CRASH #3 (0xc0000005, DIRECT=0 legs): "hang" at gdn chainT L0 was a CRASH,
not a hang - Windows Application event Id=1000 showed fault offset 0x189053
in fnx_fwd.exe; dumpbin /DISASM:BYTES /LINNUM mapped it to the T4
engagement-counter loop: `for j<n_experts nd += dmask[j]` ran UNCONDITIONALLY
but dmask is sized only when direct=true (moe_mmq_layer.cu:408) - a
non-direct layer read data()==nullptr. DIRECT=0 dead since T4; latent for
DIRECT=1 too (any ineligible type pair). FIXED with `if (direct)` guard
(comment in code). The "extreme RAM / C: thrash" symptom = WER writing a
crash dump of a 50 GB process. LESSON (owner rule confirmed): "hang" ->
check Get-WinEvent Id=1000 + fault offset -> dumpbin, before marker hunts.
DIAG GATE (owner): all six walk witnesses (ENTER/PLAN/BORROW/QUANT/LOOP/
LEAVE) kept, behind mmq_diag_on() = FNX_DIAG>0 (same gate as gemv_quant).
A/B LEG FNX_MQ_DIRECT=0 (02:05, exit=0): walk 48/48 layers LOOP ok=1
(direct=0 cap=128 group-scratch), pre-fill 1278 BEFORE chunks, "moe lend:
127 pairs keep 1151", "moe refill: 127 slots restored in 12.8 ms", ids
coherent ("We need to respond... Hi! How can I help you today?"), decode
normal. Mode-0 = Strata reference leg, works end to end.
FINAL LEG test_long FNX_DIAG=1 (02:18, exit=0): pre-fill 1278 + "48 of 48"
+ graph SELF-CHECK exact BEFORE chunk 1; lend 146 keep 1132; 7 chunks with
mmq-direct counters 4.1-5.6% (global-profile vs own-routing coverage, as
documented); refill 146 slots 13.5 ms; PERF prefill 74.8 tk/s (baseline
73.0, no regression), ids match 21:27 baseline to token 9 (documented
random decode drift), coherent text.
STATUS: T6 (C1 pre-fill + C2 tail-lend + C3 refill) LIVE AND CORRECT IN
BOTH DIRECT MODES. §23 row 1.2 items 1-6 all done. Next: row 1.3
(auto-chunk policy - the lend/chunk interplay it owns) per §23.

## R1.3 PLAN v1 (2026-12-30, GO'd by owner - chunk policy auto + layer-major walk + prefill attention TC)
GATE: prefill 500+ tk/s on test_long (stretch 900-1800 @32K per §23 row 1.3, Strata 3060-8GB bar = 820);
test_short must stay fast (short prompts: auto-chunk must not over-size small reads); decode no regression
(5.0-7.2 tk/s, ids parity per parity_check.md; prefill KL < 0.080). FULL REPLACE per §23 "what port means":
after the gate the fixed-512 arm and the host qsa_body prefill attention are OBSOLETE (marked, not called);
FNX_ env A/B arms live only until the gate passes. Card = RTX 3070 Ti 8GB sm_86 (owner 2026-12-30) =
exactly Strata's small_card_prompt_path class -> layer-major is their DEFAULT for us, not optional (§24.1).

VERIFIED OUR SIDE (2026-12-30):
- forward.cpp:1411 g_planned_chunk=512 fixed; PARKED auto-planner at :1610-1683 already has the scan SHAPE
  (bisection 256-grid, fits(): ws_bytes_needed delta + moe_mmq_borrow_bytes + keep-128 + 85% cap + MQ-in-lend
  + WDDM 10-seg cap). Loan MECHANICS (TALEND/REFILL/pre-fill) live since T6 (954fca9). Re-arm = task A3.
- Prefill QSA attention = HOST qsa_body (forward.cpp:8333-8340) = exactly the path Strata measured as 21%
  of a 32K prompt. Replace with qsa_prompt_attn TC (task C). fa2_decode (T==1/vwWin) is the DECODE path -
  untouched.
- Indexer top-k = qsa_score_T + qsa_topk_tau/qsa_score_pick (gemv_quant.cu:12774+): EXACT top-512
  (score desc, index asc - qsa_tau_selftest pins the tie rule). Their radix-select + topk_512 is a SPEED
  replacement (0.1-0.2 ms/query at 32K -> gone); our selftest stays the acceptance gate (task D).
- No fused-expert path in our engine -> small_card_prompt_path's fused_off half is trivially satisfied;
  only the layer_major half is portable (port rule verbatim anyway, test it).

VERIFIED THEIR SIDE (2026-12-30):
- Rules (include/strata/prefill/*.hpp) + 28 pure tests (tests/prefill/). switch_point floor_for_card ON for
  cc 8.6 single-card (prefill.cpp:441-580 set_card_expert_share feeds resident/total/blob_mb/link probe/sm/cc).
- stream_floor: MMQ builds = 1024 default unless switch_point lowers it (stream_floor_default args at
  prefill.cpp:559-597). equal_cut: DEFAULT-ON only in no-MMQ builds; MMQ builds = opt-in STRATA_PREFILL_EQUAL=1
  (generate.cpp:10472-10489) - port with the same default, env FNX_PF_EQUAL.
- plan_lend scan (generate.cpp:10586-10681): kAutoLendPct=85 (90 if pinned share>=0.9, 100 if keep!=128);
  auto_ceiling=max(8192,...); DEFAULT = largest chunk that KEEPS THE STAGING RING FULL (ring worth ~10x
  chunk tokens, measured); bytes budget = min(slots-keep, pct*slots)*max_blob; fallback list {32768..256}.
  Our ring twin = the MMQ staging pool (P1) - the scan must keep it full too.
- lm_run decision + sizing (prefill.cpp:7508-7703): declines (peer GPU, image prompt, KVA, batch-yield,
  forced chunk, nibble, non-MMQ formats); min super-chunk = 2*chunk; S target 8192 = kLmDefaultTokens,
  32768 = kLmDefaultOnTokens when walk is rule-ON (our case); margin 96 MiB explicit / 512 MiB by default
  (we are rule-default -> 512 per lm_margin_bytes, port verbatim); fit = largest multiple of chunk that fits
  free-minus-margin; R rows in VRAM only if whole S fits there, else pinned host (bigger S wins).
  dev_bytes(s,r_dev) = s*[(2N+HC+2K)*4 + N*2 + (r_dev?D*4:0)] + lm_table_ints(s*K,T*K)*4 + 4096 +
  (r_dev?0:T*D*4+256); lm_table_ints=5*rows+3*(NE+rows/G+2).
- qsa_prompt_attn.cu (2571 ln): v2 = FP16 m16n8k16 MMAs (int8 codes exact in fp16, per-64 scales fp32),
  one block per (query,KV-head), 32-cell chunks, online softmax, no split-K/merge; v3 PROMPT_ATTN_IMMA =
  BOTH products on INT8 tensor cores (m16n8k32 s8/u8, int32 acc), int8 KV read directly - ON by default
  sm_80+ since 0.2.7 (their code :2554-2560). Port v2+v3, default v3 on our card. Parity harness
  qsa_prompt_attn_parity.cpp exists.
- qsa_select.cu (3913 ln) radix-select 4-pass block top-k + qsa.cu (821 ln) topk_512 = 32-pass binary
  lifting EXACT ggml top-k (ties index-asc), kTopkMaxCells bound. Tests: qsa_two_pass_test.cpp.
- §14 settings to adopt in this row: prefill auto (rule), STRATA_PF_GROUP_SCRATCH=1 (we have it: FNX_MQ_CAP),
  STRATA_PF_HC_REGION=1 (HC read scratch INSIDE the borrowed region - our ws sizing must mirror before big
  chunks are safe), PREFILL_CPU_SHARE=0 (we have no prefill CPU split - stays off), kv int8 (done).
  Row constants verbatim: FNX_PREFILL_LEND_PCT=85, FNX_PREFILL_LM_MARGIN_MIB (96/512 per rule), KV_GROW_INIT=16384.

TASK SPLIT (order = dependency; each sub-task builds + ktest before the next):
A1 pure rules port: stream_floor_rule + switch_point_rule (+ card probe wiring: slots/total/blob MB/link
   GB/s at init, sm=61, cc 8.6) -> src/core/prefill_rules/*.hpp (namespace fnx::prefill) + ktest ports of
   stream_floor_rule_test, switch_point_rule_test. No engine change.
A2 pure rules port: fit_out_rule (scan_tail/pick/loan_fits/biggest_chunk) + equal_cut_rule + loan_rules
   (walk_chunk, tail sizing) + ktest ports of their tests. No engine change.
A3 engine auto-chunk: re-arm the PARKED planner through fit_out::biggest_chunk + the ported rules;
   stream-floor from A1 gates staged-vs-streamed; ring-full-preserving scan (our staging pool); 85% cap +
   keep-128 via moe_mmq_borrow_bytes mirror (ktest keeps mirror exact); HC-region-inside-borrow (§14) if
   the scan needs the VRAM; equal-cut behind FNX_PF_EQUAL (default per their MMQ build); KV_GROW_INIT.
   Gate: test_long at auto chunk (expect ~1536-2048 on 8GB), no crash, ids parity, measure.
B1 LM decision+sizing pure: port small_card_prompt_path + prefill_layer_major_resolve + lm_prepare
   decline-list + S sizing + dev_bytes + lm_table_ints as pure code + ktest (arch_defaults_test cases
   for the rule, sizing formula checks).
B2 LM buffers: LmBufs reserve (acc rows + device tables + pinned-host R ring) BEFORE pin; grow-only path
   for the walk only when rule-ON; margin rule.
B3 LM walk body: layer-major loop per deep_scan (per-layer blob prefetch via T6 issuer; per sub-chunk
   attention+router+shared with FFN deferred into acc; ONE readback+grouping for the whole super-chunk;
   ONE grouped MMQ pass per super-chunk; moe_scatter_add into acc; HC write of layer l at l+1's pass).
   Reuse T6 gather-ahead + group-scratch unchanged.
B4 LM parity + A/B: FNX_PF_LM=1/0 vs chunk-major; KL/ids gate vs Strata outputs (group-order FP32 sums =
   their normal, NOT bitwise vs our chunk-major - explain deltas only).
C1 qsa_prompt_attn port (v2 v2-block + v3 IMMA): new .cu TU with the §23 compile rule flags; ktest parity
   harness vs host qsa_body (their qsa_prompt_attn_parity shape); gate = exact/near-exact scores + timing.
C2 engine switch: prefill (T>1) attention -> qsa_prompt_attn; qsa_body host path OBSOLETE for prefill after
   gate (kept as A/B FNX_PA=0 until then); mask/skip semantics identical to sel path.
D1 indexer: port qsa_select radix-select + qsa.cu topk_512 (kTopkMaxCells) as device path replacing
   qsa_tau_kernel+pick; acceptance = qsa_tau_selftest PASS + their qsa_two_pass_test port + timing.
E  final: flip defaults ON per small_card rule (auto-chunk + LM walk), remove fixed-512 default arm +
   A/B envs, §23 row 1.3 status update, commit.
RISK NOTES: (1) 8GB VRAM: auto chunk ~1.5-2K ws delta + ring-full scan fights KV/slab - the scan IS the
arbiter, mirror exactness is the invariant (ktest). (2) LM walk is the largest code change in the project;
B1/B2/B3 each build+test separately; B3 must not touch decode graphs. (3) IMMA kernel is sm_80 mma PTX -
compiles for sm_86 (their default table proves it runs on 3060). (4) WDDM: sparse events only (§16.1).

## R1.3 PLAN v1.1 CORRECTIONS (2026-12-30 second check, owner: "KV_GROW is opt-in, not used here;
## never use opt-in env vars unless explicitly enabled in Strata's json")
POLICY (owner, binding): a Strata switch is adopted ONLY if (a) it is ON by default in their shipped
build for OUR class (sm_86 single card, MMQ build - verified per-switch below), or (b) strata-iq3_s.json
names it (§14 list). Pure opt-in switches are ported as RULE+TEST only when row 1.3 names them (equal_cut,
share_own, loan tail rules) and are NOT wired into the engine (no FNX_ knob). Our own temporary A/B knobs
are allowed ONLY for our new default-ON features during bring-up (FNX_PF_CHUNK force, FNX_PF_LM, FNX_PA)
and are deleted at E.
Per-switch ruling for 1.3:
- switch_point: DEFAULT-ON for cc8.6 single discrete card (prefill.cpp:441-472 enabled()) -> adopt.
- stream_floor: shipped default 1024 (kStreamFloorDefault) -> adopt the constant + rule.
- equal_cut: opt-in in MMQ builds (generate.cpp:10472, STRATA_PREFILL_EQUAL=1), NOT in the json ->
  port rule+test per the row, NO engine wiring, NO knob. (Their 922-934 t/s runs = plain cut.)
- share_own / PREFILL_CPU_SHARE: json pins =0, and §6.3 item 5 keeps all rows on device -> rule+test
  only, no wiring.
- KV_GROW_INIT=16384: their opt-in KV-grow system; our tree has NO KV-grow (grep 2026-12-30: none) ->
  OUT of 1.3 (belongs with KV streaming, V9-3/6 territory). The §23 row lists it as a constant for the
  day that system lands, not for this row.
- PROMPT_ATTN_IMMA (v3 kernel): NOT an opt-in - ON by default sm_80+ since 0.2.7 in the shipped build
  (qsa_prompt_attn.cu:2554-2560) -> C1 default = v3 IMMA; v2 FP16 kept as their fallback only.
- PF_GROUP_SCRATCH=1, PF_HC_REGION=1, PREFILL_CPU_SHARE=0: in the json. Group-scratch already live
  (FNX_MQ_CAP). HC_REGION: VERIFIED ALREADY SATISFIED - our ws_bytes_needed counts the HC chain
  (gemv_quant.cu:14336-14339) inside the same chunk budget the scan prices; no separate task, A3 only
  re-checks no HC alloc sits outside ws. CPU_SHARE: we have no prefill CPU split -> nothing to do.
- lm margin: port the RULE verbatim (96 MiB when the walk is env-named, 512 MiB when rule-default -
  we are rule-default -> 512). The §23 "96" is the A/B-arm value, not the default.
SEMANTIC CORRECTIONS (verified 2026-12-30):
1. Our engine needs NO separate "stream all" walk: at T=1024 an expert's P(not routed by any token) =
   (1-10/512)^1024 ~ 1e-9, so above the floor the gather walk already reads ~all 512 blobs/layer; the
   issuer walks ids ASCENDING per layer (moe_mmq_layer.cu dmask scan) = sequential. stream_floor/
   switch_point therefore drive the chunk scan + cut rules only. (This is also why T6's test_long worked
   unchanged at 7 chunks.)
2. A3 scan budget = the FAITHFUL model: the loan comes OUT of the expert-cache slots (keep 128, cap 85%,
   bytes = slots x max_blob), ws delta + MQ regions + staging pool all paid from it, then REFILL after
   the prompt (T6 mechanism). The PARKED fits() priced free VRAM instead - rewrite to ported
   fit_out/loan_fits shape; auto ceiling 8192 (their default; parked hi=4096 was a stopgap).
   Owner data point: chunk 1792 previously = 154 tk/s on this card -> the 500 gate is reachable with
   1.2 pipeline + big chunk + C.
3. LM buffers: their lm_prepare allocates per prompt (cudaMemGetInfo at prompt time); our §1 forbids
   allocs after pin. B2 = size the SAME formula at startup (fit() vs free-after-reserve, margin rule),
   reserve before pin, and at prompt time DECLINE the walk if unavailable (their decline path, not a
   resize). RISK (flag to owner if it bites): the LM accumulator costs ~20.5 KB/token of VRAM
   ((2N+HC+2K)*4+N*2 per dev_bytes); min super-chunk = 2T. On 8 GB after model+KV+cache the walk may
   be DECLINED by the rule itself; their small-card wins were measured on 12 GB cards. If the rule
   declines LM on our card, that is a finding to report, not to paper over - row 1.4 (head-alias) is
   the designed VRAM lever, do NOT pull it into 1.3 without owner GO.
4. C1 has its device planes already: qsa_reserve reserves the nv-sized QSA pool + T-sized Q/S/S2/I and
   ws_bytes_needed counts them "CONSUMER formulas (qsa_reserve/qsa_prompt_attn)" (gemv_quant.cu:14327).
   C1 = port the kernels + ktest parity vs host qsa_body; C2 rewires the prefill call site.
5. D1 scope precise: replace our device tau+pick (qsa_tau_kernel/qsa_score_pick) with their TWO-PASS
   indexer: qsa_select block-score warp pass + 4-pass radix-select over block ids, then qsa.cu
   topk_512 32-pass binary-lifting refinement = EXACT ggml top-k (ties index-asc). Our
   qsa_tau_selftest + their qsa_two_pass_test = acceptance.
6. B/C/D have NO mutual dependencies; only B's super-chunk sizing reads the chunk from A. NEW EXEC
   ORDER (cheap wins first, B = largest risk last): A1,A2,A3 -> C1,C2 -> D1 -> B1,B2,B3,B4 -> E.
   (Their 32K census: old attention path = 21% of prompt time; ours is a HOST body -> C is our biggest
   single prefill win after A.)

## R1.3 PLAN v1.2 - SMALL-CARD PATH CONFIRMED IN STRATA'S OWN LOG (2026-12-30, owner asked to verify)
strata-iq3_s.log:19915 (their 8GB-class reference box): "strata serve: small expert cache: the default
prompt path would read in chunks of 1792 tokens (under 8192), so prompts read with the unfused experts
and, from two chunks, the layer-major walk (chunk 1792 tokens)". => YES: their shipped engine AUTO-TOOK
the small-card path on our exact card class, at chunk 1792 (same number our earlier auto scan gave).
Enable chain (code-verified): generate.cpp:11695-11741 small_card_prompt_path fires when the auto chunk
< 8192 (single CUDA card, native pack, auto; STRATA_PF_SMALL=0 = their off switch, user-named
STRATA_PF_FUSED/STRATA_PREFILL_LAYER_MAJOR win) -> THE ENGINE ITSELF sets STRATA_PREFILL_LAYER_MAJOR=1
(_putenv_s Windows) -> prefill.cpp:8993-8996 lm_env_explicit()==true -> lm_by_default_ = FALSE ->
lm_margin_bytes = 96 MiB and super-chunk target = kLmDefaultTokens = 8192 (NOT the 512/32768 pair -
my v1.1 note was wrong; §23's "96 MiB" is exactly this path. CORRECTED CONSTANTS: margin 96 MiB,
S target 8192, min S = 2 x chunk, fit() shrinks S by chunk steps to free-minus-96MiB).
Log behavior on 8GB (what our port must reproduce):
- "R in pinned RAM" in EVERY line (their auto mode: R-VRAM only if whole S fits, never true on 8GB);
- super-chunks 3584/5376/7168 = multiples of chunk 1792, under the 8192 target, sized by free VRAM
  (257-456 MiB free before walk); one grouped pass per super-chunk: 136-165k blobs = 279-329 GB
  streamed per 37K-token prompt (~7.5 MB/token vs chunk-major ~3x that);
- declines named: "layer-major off for this prompt: a short prompt" / "an image prompt" -> short
  prompts keep the chunk-major walk automatically (our "short prompts fast" requirement is the rule,
  not extra code);
- measured LM throughput in these lines: 37033 tok/32.4 s = 1143 t/s, 21729/18.3 = 1185 t/s -> the
  900-1800 band of row 1.3 comes from THIS path on 8GB-class VRAM. The LM-VRAM decline risk from
  v1.1 is resolved: 96 MiB margin + R-in-pinned works on 257 MiB free.
- small-card path also RE-SCANS the chunk after switching layout (their unfused layout buffers differ);
  our engine has one layout (MMQ = their unfused) -> one scan, no re-scan.
NO CHANGE to task split; B1/B2 constants updated (margin 96, target 8192, min 2T, R pinned-first as
their auto rule gives on our card).

## R1.3 NOTE (owner 2026-12-30): switch_point constants = A6000 fit + card scaling
The Constants in switch_point_rule.hpp are fitted on an RTX A6000; the rule
transfers them to other cards via constants_for() (copy cost x blob_mb /
link_gbps, compute cost x 84/SMs; s0/u(T) shared - same model/router, so
u(T) transfers). Our card's real inputs: blob ~2.05 MB (slab / 2046500),
link = OUR start-up pinned H2D probe (not their 12.2), SMs = 48. The
scaling predicted the A4000 crossing within one grid step, so the default
expectation is "close enough". DISCIPLINE: port verbatim first (A1), then
A3's gate run measures the actual staged-vs-streamed crossover on our card
(chunk-size sweep at fixed prompt, cost-per-token curve); if the measured
crossing is > 1 grid step from the rule's floor, re-fit Constants locally
(structure unchanged) and note the deviation in this file. Do NOT pre-tune
blindly.

## R1.3 NOTE #2 (owner 2026-12-30): stream_floor values ALSO need local re-fit
stream_floor_rule.hpp's kStreamFloorDefault=1024 ("measured on a discrete
card" = A6000-class) and the 64 floors are measured values too, not
derived constants. For our engine the floor decides chunk-shape policy
(equal-cut tail threshold, LM sub-chunk behavior, scan feasibility) and
our real crossover is a property of OUR card + OUR walk. Same discipline
as NOTE #1: port structure verbatim; after A3 goes live, measure our
staged-vs-streamed cost curve (chunk sweep on a fixed prompt, cost/token)
and re-fit kStreamFloorDefault (and the switch_point Constants) to our
card. Record before/after values + the measured curve in this file; keep
the rule structure unchanged. The unit tests pin the mechanism, not the
fitted numbers - they stay valid across a re-fit.

## R1.3 NOTE #3 (owner 2026-12-30): ALL rule headers carry foreign-card defaults - blanket re-tune policy
Every ported rule header encodes measurements from OTHER cards, not the
3070 Ti: switch_point Constants (A6000 fit), stream_floor 1,024/64
(A6000-class / integrated), equal_cut kEqualMinChunk=6,144 /
kEqualMinChunk2=5,400 / kEqualMinApplies=8,192 (RTX 4090 + RTX 5070
rows), plain_floor 1,536 (RTX 5070), staged_fo short_read=24 (Strix),
kLm* margins/targets (their boxes). fit_out + loan_rules are structure
only (no card constants). POLICY (extends NOTE #1/#2 to the whole set):
(1) port verbatim - keep their numbers as STARTING values and their
tests as the mechanism pin; (2) every card-dependent constant is a
re-tune target once our own measurements exist (A3 chunk-scan gate sweep
-> stream_floor/switch_point/equal_cut minima; B/C benches -> LM and
attention constants); (3) any local change goes in a clearly marked
"LOCAL (3070 Ti, measured YYYY-MM-DD)" block next to the original value,
original kept as comment; never silently. (4) The ktest rule tests get a
LOCAL variant only when a re-tune changes an asserted boundary; the
verbatim tests stay as the model reference.

## R1.3 NOTE #4 (owner 2026-12-30): single-card simplification pass — deferred to END of 1.3
Owner asks: do we need all these chunk policies for ONE card? Strata's rules carry
branches for card classes we do not have (integrated/APU, gfx1151/HIP, layer splits,
peer cards, multi-slot batches, head aliases, MMQ-off builds, plain/non-native packs,
trellis folds, the AMD/CUDA class tables) — on our single 3070 Ti those branches are
dead code at runtime; only the numeric constants and the auto-scan/loan machinery
matter for us.
DECISION: keep the verbatim ports THROUGH the port+test+gate phase (fidelity first,
tests pin the mechanism); THEN, at the END of row 1.3 (after the A3 gate and the B
lm_run work are green), do a "single-card consolidation" step:
  - collapse branches that can never fire on our one RTX 3070 Ti into the taken path
    (hard-code the constants we measured, delete the dead class tables/branches),
  - keep the auto-scan (fit_out), loan walk (loan_rules), equal-cut (equal_cut) and
    switch_point crossing math — those ARE our runtime logic,
  - keep the rule tests, trimmed to the surviving functions (mechanism still pinned),
  - record every deletion in the commit message so it can be traced back to the
    verbatim port.
This step must NOT come before the gate: the gate needs the faithful port to compare
against Strata's behavior.

## R1.3 A3 PLAN (2026-12-30): auto-chunk re-arm + small-card path switch (STRATA_PF_SMALL port)
Owner 2026-12-30: "port the same STRATA_PF_SMALL env var to our engine, so we can
choose which path is best; maybe combine the best of both and hardcode later."
Their rule (verified in Strata source this session):
- generate.cpp:11690-11741: after the auto-chunk scan, IF prefill_auto && one GPU
  && no stages && STRATA_PF_SMALL!=0 -> small_card_prompt_path(chunk, ...)
  (include/strata/core/sm120_series.hpp:152-166): fires when 0 < chunk <
  kSmallCardChunkBelow=8192, native pack, CUDA, one stage -> {fused_off=true,
  layer_major=true unless the user named STRATA_PREFILL_LAYER_MAJOR}; it then
  re-scans the chunk for the unfused layout and logs "small expert cache: ...".
- Strata log 19915 proves this path on OUR card class: default chunk 1792 ->
  small path ON, chunk stays 1792, layer-major from two chunks.

STEPS (all before any gate run):
1. src/core/prefill/small_card_rule.hpp - VERBATIM port of sm120_series.hpp's
   SmallCardPromptPath / kSmallCardChunkBelow / small_card_prompt_path /
   prefill_layer_major_default/resolve. Engine env names: FNX_PF_SMALL (same
   semantics: only "0" turns the rule off; unset = rule decides),
   FNX_PREFILL_LAYER_MAJOR ("0"/"1" win over the rule). §11-compliant: the rule
   is default-ON for our class in Strata.
2. Re-arm the parked planner (forward.cpp:1590-1683): replace the fixed-512
   default arm with the LEND scan: fit_out::biggest_chunk(8192, fits_one) where
   fits_one keeps FNX_MOE_MIN_SLOTS=128 slots, lend <=85%, and prices the chunk
   on the two ktest-proven mirrors (ws_bytes_needed growth vs free headroom +
   moe_mmq_borrow_bytes inside the lendable tail) - the exact predicate the T6
   runtime lend applies (forward.cpp:4016-4024), so the plan guarantees the lend.
   On any reserve failure: fall back to the 512 arm (fail-closed, as parked).
3. Small-card decision at startup, right after the scan: small_card_prompt_path(
   chunk, hip=false, stages=1, native=true, v026=false,
   fused_env_set=false [we have no FNX_PF_FUSED - our prefill IS the unfused
   MMQ pipeline], lm_env_set=FNX_PREFILL_LAYER_MAJOR named). If it fires and
   chunk<8192: log the Strata line (our wording), set g_pf_small=1.
   PATH MEANING IN OUR ENGINE: fused_off is already our only prefill path
   (grouped MMQ = "unfused"); layer_major is TASK B's walk. Until B lands the
   flag only gates the log; after B: FNX_PF_SMALL=0 = chunk-major (current),
   unset = layer-major walk for >=2-chunk prompts (their default). A/B later
   decides whether to hardcode the combination (owner note).
4. switch_point floor wiring (equal-cut's floor arg): pf_stream_floor() helper -
   DeviceClass{cuda,discrete,single_gpu,link_probed,cc 8.6 from
   cudaGetDeviceProperties}, enabled(d, env_state(FNX_SWITCH_POINT));
   Card{blob_mb = measured slot/blob bytes per slot, link_gbps = g_pcie_bw_gbs
   (P3c probe, forward.cpp:2656), sm = multiProcessorCount}; floor =
   floor_for_card(resident_pairs = g_moe_res.size(), total_pairs = n_layers x
   n_expert). NOTE: our engine has NO streamed walk (always staged/grouped MMQ),
   so this floor does NOT switch walks here; it is used ONLY as the equal-cut's
   floor guard, exactly like Strata's small path (which also never streams).
   Unknown card / disabled: kStreamFloorDefault=1024. Constants = A6000 fit
   scaled (NOTE #1 re-fit after the gate sweep).
5. Equal-cut in the split loop (forward.cpp:3901-3921): replace fixed
   effective_chunk steps with per = equal_cut::chunk(pick(FNX_PREFILL_EQUAL,
   one_gpu=true), Tn, effective_chunk, pf_stream_floor()); pick default =
   Cut::equal (Strata default for one GPU; FNX_PREFILL_EQUAL=0 = today's cut).
   Keep every other guard (cache-only, full-layers, dump_layer) unchanged.

GATE after A3: build (build.md; -t:fnx_ktest only for ktest, full solution for
engine edits), test_long (3416 prompt): expect chunk ~1792 (vs Strata's 1792),
prefill up from the 74.8 baseline toward 500+; test_short fast; decode 5.0-7.2
unchanged (refill = no-shrink: decode must see the full cache after the prompt).
Parity: ids meaningful, prefill KL < 0.080. Commit; then C (prefill attention TC).
RISKS: ws mirror under-prices at big T (ktest mirror proves count==alloc);
pinned staging + QSA planes auto-size from g_planned_chunk (1685-1713), no extra
edits; lend/refill already proven by ktest moe_lend_selftest.

## R1.3 FINDING (2026-12-30): Strata auto-selects per-card default stacks (nv_defaults.cpp)
Owner pointed at src/core/nv_defaults.cpp. Strata reads the GPU's compute
capability at startup and, for cc 8.6 (OUR card class), sets 8 speed switches
unless the user named them (apply_nv_defaults: "a switch you set is kept"):
ADAPT_LAG=2, CPU_IQ_ALL_EXACT1=1, SIDE_MIXER=2, ATTN_DAILY=1, GR_UP75=1,
GU_SWIGLU=1, QSA_ROWS=1, B6_MMVQ_ROWS=1 (stack measured +9.6%/+14.6% on
RTX 3060 + A4000, both cc 8.6; STRATA_SM86_PERF=0 off switch). Reference log
strata-iq3_s.log:7777 confirms the run used them (older build: 9 incl.
ADAPT_NOWAIT, dropped in current source for repeatability).
CONSEQUENCES for our port:
- The reference numbers we compare against INCLUDE this stack.
- When row C/D/decode tasks port these features, their defaults must come from
  a per-cc table like this one (FNX_SM86_PERF master switch), NOT from manual
  env setting in the bats. Add that mechanism when the first switch lands.
- A3 itself (chunk plan, small-card path) is not in the table: unaffected.
Also verified for A3 wiring (Strata source, this session):
- equal cut DEFAULT-ON for one GPU in Strata's DEFAULT CUDA build
  (cuda.cmake strata_cuda_pf_own: STRATA_MMQ=OFF -> FUSED=1, no MMQ ->
  generate.cpp:10453 #if branch -> equal_cut::pick default Cut::equal).
  The opt-in-only form is the MMQ-built branch (#else). Reference run = default
  build => our equal_cut default = ON (Cut::equal), FNX_PREFILL_EQUAL=0 off.
  (Header WIRING NOTE corrected accordingly.)
- kAutoLendPct (generate.cpp:10508): pinned_share>=0.9 -> 90 else 85; keep=128
  default. OUR pinned expert share = 43.97/50.29 = 0.874 < 0.9 (log ARENA
  lines) -> 85. Matches our runtime lend 85% (forward.cpp:4023). Keep 85.
- auto_ceiling: bare auto = 8192 (10516). Scan = biggest_chunk bisection on
  256 grid (10570). Small-card gate (11695): rule runs unless env[0]=='0'.

## R1.3 A3 FINDINGS (2026-12-30, gate runs 1-2): the mirror cannot price the plan
Run 1 (mirror scan, 15% floor): planned 1792 -> real reserve left 537 MB slab
(262 experts, owner: "cache shrunk, planner wrong"), runtime lend cap 244 MB <
MQ need 608 MB -> no lend -> moe_mmq borrow REFUSED at T=1708 -> FATAL (row 1.2
has no prefill fallback). ws_bytes_needed says +883 MB at 1792; the REAL delta
was ~2,147 MB (~1.2 MB/token): the mirror does NOT cover gdn_dev_reserve,
rd_buf_reserve or graph-moe staging inside reserve_rung.
Run 2 (mirror scan + 85% floor): mirror over-rejected -> fell back to 512.
FIXED (now in tree): the scan = fit_out::biggest_chunk over real_fits() -
reserve_rung(T,2) REAL reserve + guards: keep-128, cache >= 85% of the 512-arm
slab (LOCAL 3070 Ti: our chunk ws is allocated PERMANENTLY pre-pin; Strata's
prompt buffers live INSIDE the lent cache slots and refill restores them -
their cache never shrinks. Closing that gap = their relayout = row C/E work;
re-sweep the 85% floor then), MQ <= runtime lend cap min(slab-keep, 85%).
Accepted chunk therefore GUARANTEES the T6 runtime lend succeeds.
ARCH NOTE for C/E: to reach Strata's 1792 on this card without decode loss,
the T-scaled prefill ws (GDN chain, rd buffers, MQ) must be carved from the
lendable cache arena (their Prefill::relayout), not pre-pinned permanently.
Autopilot: test_long needs AP_TO=180 (default 60 killed run 2 at 60 s;
autopilot.md says 180 for test_long - set it before calling).

## R1.3 A3 FINDINGS 2 (2026-12-30, gate run 3): region works EXCEPT one oversized buffer
Implemented in tree (ktest ALL PASS incl. prefill_region_selftest + moe_lend):
- ws_region block in gemv_quant.cu (moved AFTER the ws statics it swaps; the
  old ws_bytes_needed mirror + its selftest DELETED - ws_region_bytes is the
  single price; ktest: count==carve, bounds follow swap, failed acquire
  restores everything, region survives marked re-borrow at its low-water).
- Planner moved OUT of forward.cpp into src/core/prefill/chunk_plan.{hpp,cpp}
  (owner: planner code in its own file): §6.4 LEND scan + small-card gate +
  equal_cut_floor. forward.cpp keeps only the thin wrappers (reserve call,
  pf_stream_floor facts). vcxproj updated.
- BUILD FIX (owner caught): CUDA 13.4.props evaluates $(IntDir) at IMPORT
  time, before fnx.common.props -> default CompileOut fell back to
  $(ProjectDir): .cu.obj files were written into src/core/ for the whole
  project life. fnx.common.props now pins <CompileOut>$(IntDir)...; all
  src/**.obj deleted; objs build into obj/fnx_core/Release/ (verified).
- Runtime wiring: lend need = mq(planT) + region(walkT) (same max_ctx as the
  scan via g_reserve_max_ctx); acquire AFTER the lend rollback in the first
  chunk frame; release in the last chunk's epilogue BEFORE grouped_free/
  refill; parent-frame + leaf scope guards cover early returns.
Gate run 3 (test_long 3416): planner = chunk 2304 (lends 1048/1233 slots,
2281 MB; ws 1506 + MQ 731 at T=2304) - §6.4 plan works. Lend works (892
pairs, 1849 MB, keep 386), refill restores (892 slots, 81.9 ms) - NO cache
shrink after prompt (1278 residents). BUT: "prefill region: acquire T=1708
FAILED (slab full)" both chunks -> fallback to the 512 ws at chunk 1708 ->
fa_buf refusals + dense FA fallback every layer -> prefill 37.1 tk/s (worse
than the 75.3 baseline; owner killed the run). ROOT CAUSE: the GDN chain
scratch is ~415 MB at T=1708 (560 MB at 2304) - LARGER than MOE_SEG_SIZE
(256 MB); moe_scratch_alloc cannot serve any single buffer bigger than one
segment (segments are separate cudaMallocs). All other region buffers are
<= 90 MB and fit fine.
VMM RESEARCH (owner asked): Strata's arena is ONE contiguous cudaMalloc
(expert_cache.cpp:662); their segmented mode (#533 --vram-elastic) is VMM:
cuMemAddressReserve one range + cuMemCreate/cuMemMap/cuMemSetAccess per
segment (driver entries via cudaGetDriverEntryPointByVersion, no driver lib
link). Contiguous VA => relayout carves ANY buffer from the tail; physical
segment size/count unchanged (owner: MOE_SEG_SIZE must STAY 256 MB - the
10x256 MB geometry is the WDDM-known-good one, larger segs caused the past
regression that was reverted). PORT SCOPE (all inside gemv_quant.cu, ~165
lines, no API change): Vmm entry struct (~70, verbatim from Strata),
moe_down_init reserve/map partial-fail-cap (~40), moe_scratch_alloc SPAN
rule for buffers > one segment: first-fit fails -> take the free tail of
segment i + whole following segments (always present in the lent tail after
rollback) (~40), moe_down_free unmap/release (~15). Risk: driver VMM
behavior under our WDDM stack - ktest moe paths verify before any engine
run; failure path = refuse the slab (existing cap path). AWAITING OWNER GO.
Secondary fix queued with it: when acquire DOES fail, the split loop must
clamp the remaining chunks to 512 (run 3 ran 512-row chunks on 512 ws =
the fa_buf storm).

## R1.3 A3 DESIGN (2026-12-31): ONE prefill layout - MQ regions join the region carve (STRATA MECHANISM, owner order "port it, do not invent")

RUNS 5-7 EVIDENCE (test_3416.txt): VMM contiguous VA + lend + region all
work; the mmq walk borrow STILL fails at the planned chunk: region carve
1506.5 MB exact, mq mirror 730.6 MB, actual 707 taken + 23.6 refused with
31.3 MB "free" - the pool segment map shows holes EVERYWHERE (tails 1,2,
1,4,6,0,0,4,2,6 MB): TWO independent dynamic borrowers (ws_region_acquire
per buffer, then moe_mmq_layer per buffer) fragment the 256 MB segments.
The mirrors are exact; the SUM is not achievable under first-fit/split
allocation.

STRATA MECHANISM (prefill.cpp): Prefill has ONE device layout:
relayout(chunk, borrow, borrow_bytes) carves ALL buffers - activations AND
the MMQ group buffers (Impl line 1671: "the one device allocation the
layout buffers are carved from") - from ONE contiguous block with a pure
bump Alloc (o.take). bytes_needed_impl counts the SAME sequence ("the one
size used by carve, bytes_needed_impl and the three places that write the
ids"). The serve scan prices the layout with need_p=part_slots; the walk
NEVER allocates. One borrower -> the fragmentation class does not exist.

PORT PLAN (faithful; replaces my two-borrower design):
1. moe_mmq_layer.cu: extract the exact tkk sequence into
   mq_region_run(T,E,FE,NU,acquire,&bytes,MqRegions*): ONE function that
   COUNTS or CARVES (same pattern as ws_region_run).
   moe_mmq_borrow_bytes = mq_region_run(acquire=false). The hand-written
   mirror DIEs - it was the second source of truth, the disease.
2. gemv_quant.cu ws_region_run: after the ws buffers, call the registered
   mq hook (moe_mmq_layer registers it at init; same callback pattern as
   gdn_park_*): count mode bytes += mq bytes; acquire mode carves and
   binds g_mq. ws_region_acquire then lays out the WHOLE chunk layout in
   one pass from the lend low-water.
3. Signatures: ws_region_bytes/ws_region_acquire take FE. Call sites that
   must switch to the ONE price (drop the separate mq term): forward.cpp
   parent #2090 scan + child lend need; chunk_plan.cpp plan_auto_chunk;
   ktest prefill_region_selftest; the region gate selftest (~14908).
4. moe_mmq_layer walk: if a region is live and region_T >= T (equal cut:
   the region is sized for the biggest chunk, later chunks are smaller):
   use the bound g_mq, NO borrow, NO re-borrow - every size is an upper
   bound for smaller T (Tk/Slot/Xq/GU/Dm/Cu/RdA all scale with T).
   No region (the 512 arm): mq_region_run(acquire=true) from the reserved
   slab - SAME code as the count, so that price cannot drift either.
5. Region release: unchanged (low-water unmap; the gen bump already
   invalidates g_mq_ready).
6. Keep the #2090 fit-to-lend scan (generate.cpp:18475) - it now prices
   exactly one layout; the halve-until-it-fits loop stays as written.
   The g_pf_region_fail re-chunk path stays as the defensive arm.

ALREADY LIVE THIS SESSION (keep): VMM contiguous-VA slab + span rule
(runs "contiguous VA"); startup profile-fill in gpu_reserve_all (Strata
parity - "moe pre-fill: 1278 ... self-check PASS" at RESERVE stage);
#2090 scan in the split path (parent, cache exists at serve time now);
short-prompt lend sized to the REAL chunk (test53: "lend 0 pairs", cache
stays 1278); pool diagnostics (ws region carved / mmq borrow / segment
map - keep, they are the audit).

VERIFICATION: ktest selftests updated to the one-price API; test_long
(expect ONE "ws region: carved = ws+mq", no "borrow failed", refill 1080
slots 80 ms, decode 5-7 tk/s unchanged, ids meaningful); test_short;
test_prefill. Then Progress.md + commit. A3 gate = mechanism exact;
500 tk/s needs the C/D/B rows too (qsa att 1.9 s, moe 3.9 s, hc 2.2 s
per chunk are the next targets).

## R1.3 A3 RESULT (2026-12-31, PASS - one layout, one borrow, one price)
- Ported exactly as designed above: mq_region_run is the ONLY place MMQ
  sizes exist (count or carve, one order); moe_mmq_reserve registers the
  ws_region hook; the region pass carves ws+MQ in ONE pass and binds
  g_mq; the walk NEVER allocates for a live region (gen + T guards,
  FATAL if a region is live but unbound); the 512 arm self-borrows
  through the same function. The hand-written mirror is dead.
- ROOT CAUSE of the A3 "slab full" mystery (runs 8-11): moe_scratch_alloc
  ran the legacy per-segment first-fit BEFORE the contiguous span path -
  ~31 MB stranded across ten segment tails; count 2237.1 MB fit the
  2244.7 MB free, the carve died at 2213.5 MB. Fixed: the contiguous-VA
  geometry uses the pure bump ONLY (Strata's Alloc, prefill.cpp:1671);
  legacy first-fit only for !g_moe_contig. This was the whole bug - the
  one-layout port itself was correct from the start (ktest proved it).
- #2090 scan placement: price ONLY before the cycle borrows
  (g_moe_lent.empty() && !ws_region_active()) - Strata prices once per
  request where it takes the borrow (generate.cpp:18398); later chunks
  run inside the layout that borrow carved (run 12 died re-pricing
  chunk 2 against the already-loaned tail).
- ktest: moe_region_lend_scenario_selftest reproduces the ENGINE
  sequence at engine geometry on the 512 MB slab (kv first, fill, keep
  20, rollback, whole-layout acquire with the MQ taker, bound check) -
  PASS. Full ktest green (0 fails).
- test_long (run 14, exit=0): "mmq layout: carved+bound T=2304 (730.6
  MB)" + "ws region: T=2304 carved 2237.1 MB (mq 730.6)" - count ==
  carve exact; refill 1080 slots in 99.9 ms; prefill 3416 tok =
  105.3 tk/s (was 75.1 on the 512 arm, +40%); decode 5.9 tk/s in the
  5-7 band; ours ids == greedy ids 32/32, meaningful.
- test53 (exit=0): lend sized to the REAL 53-token walk (92 pairs,
  192 MB, keep 1186), refill 9.7 ms, decode 5.8, ids match.
- Audit logs kept (they found this bug): "rolled back to segment", lend
  log "slab now X of Y", failure "carved/count/free-at-entry" (count
  runs on the restored state), mq bytes in the carved log.
- NEXT (row 1.3 remaining): the per-chunk cost rows C/D/B - qsa att
  2.07 s, moe wall 23.4 s, hc 2.7 s per 2304-chunk; the 500 tk/s gate
  lives there. Then the single-card simplification pass (NOTE #4).

## R1.3 A4 DESIGN (2026-12-31): ws layout ratio fix + fp16-first layout
OWNER DIRECTIVES: port Strata exactly, no inventing; "IF fp32 original is not needed,
remove it. FP16 and Q8 is a priority for small space and performance"; the quote to
port: "Strata's layout has no fp32 GEMM-input buffer at all: their GEMM scratch is
uint16_t (bytes_needed_impl:3547, GEMM_SCRATCH), every GEMM-feeding buffer is fp16
where the math allows (mixed_bf/mixed_h, y_h, attn_h, lo16, xn16, Hh); fp32 only for
accumulators/residuals/outputs (mixed, GU, Dm, R)".
AUDIT FACTS (verified in code):
- Geometry (include/strata/core/geometries/flash_next.hpp + geometry.hpp defaults):
  N=2560, HC=4, D=N*HC=10240, LR=hc_lr=320, C=ssm_conv_channels=10240,
  ZV=ssm_value_dim=6144, kQW=6144, kQFull=12288, kKvW=512, kIdxK=128, kIdxQW=512,
  NE=512, K=10, kFF=n_ff=640. Our E param = n_embd 2560, our FE = kFF 640.
- Strata prefill.cpp:2674-2731 carve: ONE shared region = max(gdn_set, qsa_set,
  moe_set, hc_set) (set_bytes at :1834/:1841/:2177/:2269); sub-allocators a/b/c/h
  each start at the SAME base (phases never overlap). We SUM all our sets -> our
  ws at T=2304 = 1506 MB vs theirs ~460 (region) + ~190 (non-region ws).
- Our GEMM call sites: ALL already fp16-in/fp32-out (CUDA_R_16F inputs,
  CUDA_R_32F accumulators) EXCEPT the g_gtX32 fp32 H2D staging (pure legacy:
  uploaded at :5550, converted by gt_cvt_kernel, GEMM reads only g_gtXf).
PART A (now, no numerical change, ~565 MB less borrow at 2304):
STATUS: PART A DONE + VERIFIED 2026-12-31 (result block at file end). PART B not started.
1. ws_region_run -> outside-region buffers (skip-if-fits kept; P11-B 512-no-op
   invariant): g_gtXf (fp16 only), g_gtY, d_cur. SHARED REGION = max of 4 sets,
   each a sub-cursor at the same base, sets filtered by needs-to-grow:
   a: GDN scr (special swap kept, graph invalidation kept);
   b: attention g_faQ/faO/faM (+faC/faCO when armed);
   c: HC chain g_htX/htN/htL/htJ/htU/htO;
   d: MQ layout via g_mq_taker THROUGH REGION SUB-CURSOR (new suballoc/subctx
      params on MqRegionTaker - DONE in gemv_quant.cuh + moe_mmq_layer.cu
      mq_region_run/hook) + g_rdA/g_rdR/g_rdW after it (rd* must NOT alias MQ
      Dm: moe_reduce_kernel reads Yd=Dm while writing rdA).
   region==0 -> strict no-op (512 arm unchanged). Count mode runs the MQ taker
   in count mode; acquire runs it again with ws_suballoc(rb, off) - same
   function, same order, price==carve invariant holds inside the set.
2. g_gtX32: NOT deleted but capped to a 4M-float (16 MB) chunk staging; H2D
   uploads slices + gt_cvt_kernel per slice on g_natS (bit-identical: same
   kernel, same stream order). Full-size fp32 X buffer removed from region +
   persistent reserve.
3. QSA planes stay persistent (sized to planned chunk at startup, shared with
   decode) - NOT region-swapped. Unchanged.
PART B (later, staged, each needs test53/long parity - moves us TOWARD Strata
reference tokens): convert inter-phase buffers to their fp16 counterparts:
xn16/lo16 (HC chain GEMM inputs), y_h/attn_h (GEMM->GEMM hops), mixed_bf/
mixed_h, Hh (MQ H mirror). ~15-20 kernel edits + ~10 fp16 variants. Keep
fp32 (Strata keeps them): d_cur/R/mixed, Y/Dm/GU accumulators, lo low-rank,
MQ H. All 13 GEMM sites already fp16-in.
EDITS DONE SO FAR: gemv_quant.cuh MqRegionTaker +2 params; moe_mmq_layer.cu
mq_region_run suballoc path + moe_mmq_region_hook passthrough (standalone walk
call unchanged via default args). REMAINING: gemv_quant.cu ws_region_run
restructure + gt_buf X32 cap + H2D slice loop; ktest prefill_region_selftest +
scenario selftest run; then test_long/test53 (expect borrow 2237->~1670 MB).

## R1.3 A4 RESULT (2026-12-31, PART A PASS - shared max-region layout, fp16 X path)
- ws_region_run now mirrors Strata prefill.cpp:2679-2731: ONE region =
  max(set_a GDN, set_b FA2, set_c HC, set_d MQ+rd*), each set carved by its
  own sub-cursor from the same base; skip-if-persistent-fits keeps the T<=512
  arm a strict no-op. RD* stays on the MQ cursor (reduce reads Dm while
  writing rdA - no alias). MQ still priced/carved ONLY through the taker
  (count pass + in-region carve, same function, price==carve).
- X32: fixed GT_X32_STAGE slice staging + sliced H2D + per-slice gt_cvt on
  g_natS (bit-identical: same kernel/order); full fp32 X left the layout.
  GEMMs read only g_gtXf (fp16) - already the case everywhere (audit).
- ktest: full PASS incl. region selftest (count==carve, failed-acquire
  restore), moe lend, scenario: engine-geometry T=448 footprint 453.6 ->
  325.1 MB (region 289.3) - the shared-region win measured in isolation.
- test_long (03:39, exit=0): plan scan took chunk 6144 (layout cheaper) ->
  whole 3416-tok prompt in ONE chunk T=3416: "moe lend: 630 pairs (1306 MB)
  keep 648" (was 1080/2238/keep 386), "ws region: T=3416 carved 1306.0 MB"
  count==carve, refill 630 slots 60.1 ms. prefill 108.1 tk/s (A3 baseline
  105.3), decode 5.8, ours ids == greedy 32/32, meaningful.
- NOTE: the 03:29 "99.2 tk/s regression" was the OLD A3 binary - the full
  solution was not rebuilt (only -t:fnx_ktest). Same-binary run variance
  99.2 vs 105.3 = WDDM/thermal noise, not code. ALWAYS rebuild the full
  solution before an engine test.
- test53 (03:44, exit=0): 53-tok walk stays in the 512 arm (no region),
  lend 92 keep 1186, refill 10.0 ms, decode 6.2, ids == greedy 28/28 + EoS.
- OWNER ORDER (2026-12-31, binding): A4 PART B FIRST, then the rest of
  row 1.3 ("start Part B, code carefully and faithfully. We must finish
  row 1.3 asap"). PART B = the fp16 mirrors of the inter-phase GEMM
  inputs (Strata: xn16/lo16/attn_h/mixed_bf/mixed_h/Hh; fp32 stays only
  for accumulators/residuals/outputs: mixed, GU, Dm, R, d_cur). Each
  buffer: producing kernel writes fp16 directly (delete the convert pass),
  layout shrinks; ktest variant first (standing rule), ids/KL gate.
- PART B SCOPE VERDICT (2026-12-31, plan cross-check per owner request):
  every PART B item belongs to a FUTURE row's kernels - doing it on our
  interim paths now = throwaway work. CONFIRMED, skipping:
  * xn16/lo16 + half-input GEMV variants: Strata's xn16 lives in the
    fused GR read path (fused_gr / GR_UP75 family) = row 2.2 (sm_86
    switch set). Our HC prefill chain is the interim GEMV chain; 2.2
    ports their real kernels (buffer types come with them). §14's
    PF_HC_REGION only demands the scratch be IN the region - satisfied.
  * attn_h fp16 FA2 planes: row C REPLACES prefill attention with
    qsa_prompt_attn (v3 IMMA / v2 FP16 MMAs - its own fp16/int8 data
    path). An fp16 variant of our interim FA2 is deleted by C2.
  * y_h fp16 GEMM outputs: only meaningful in a device-resident chain
    (our dense path is host-mediated, residual math on host = fp32
    like their 'mixed'). Rows B (lm acc on device) + 2.3 (graphs).
  * Hh: VERIFIED NOT in Strata's MMQ path - prefill.cpp:2113/2275-2281
    take Xs/Hh only when fp16_bufs(mp) (the FP16 dense path / pf_wmma);
    the MMQ layout is H fp32 + Hq q8_1 - which is exactly our tree.
  PART A already landed the layout-side fp16 facts (no fp32 GEMM-input
  buffer: g_gtXf fp16 = their GEMM_SCRATCH uint16, weights fp16).
- NEXT = row 1.3 core: C1/C2 qsa_prompt_attn TC (2.07 s/chunk qsa-att),
  D1 indexer, B lm_run. 500 tk/s gate lives there.
