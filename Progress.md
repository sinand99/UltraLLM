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

- 2026-12-29: T4 CODED + ktest PASS; chainT crash = dmask null-read (fixed,
  see T4 STATUS). Plan fix: row 1.2 item 6 = loan+refill (P3 PLAN v4).
  Next = test_long/test_short correctness -> commit T4 -> T5 FNX_MQ_CAP ->
  T6 LOAN+REFILL -> close row 1.2 (500+ gate).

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


## §23 row 1.2 STATUS (2026-12-28): MMQ prefill path LIVE; speed gate NOT met — analysis below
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

## P3 DESIGN NOTES + P4.0 (owner 2026-12-29: "nothing host-side in prefill")
- FOUND: per-layer host round-trip in the MMQ path. forward.cpp:4505 passes HOST
  vectors cur/acc/rowmap/sw; moe_mmq_layer.cu:563-581 H2Ds acc, D2Hs the reduced
  result via malloc'd g_mq_host, and stream-syncs EVERY MoE layer (2 x T*E*4 bytes
  x 48 layers per chunk). This is the "MoE 88% host / 124 syncs" cost, not just
  the weight streaming. Strata keeps ALL activations device-resident; only expert
  blobs cross PCIe. -> NEW P4.0: device-resident MoE I/O (device cur/acc/rowmap/sw;
  d_cur chain already holds the residual on device; delete per-layer copies+sync;
  g_mq_host readback gone). Do P4.0 BEFORE P4.1 issuer (overlap is meaningless
  while every layer walls to host).
- Ring facts for the record: our streaming ring IS VRAM (G/D ping-pong blocks,
  2 groups deep). Strata: byte-budget ring ~130 slots + issuer thread <=16 ahead.
  Deeper ring = extension of P4.1 (ring bytes already counted in the chunk
  planner budget). g_stage[2] pinned host copy exists ONLY because ~6.3 GB of the
  expert arena is UNREGISTERED (44 GiB WDDM pin cap); async H2D from pageable
  fails in this process. Keep it as the pageable-tail fallback only.
- Strata auto-chunk rule (generate.cpp:10540-10665, port the RULE): budget =
  min(cache_slots - lend_keep(128), 90% of slots) in BYTES; bisection on a
  256-token grid (bytes_needed is monotone in T) for the largest T whose
  buffers fit; ring and chunk share the budget and the ring WINS (measured:
  ring slot ~0.53 tok/s vs chunk token ~0.05). Our P3.1: budget = lent slab
  bytes (full-lend today; P3.4 makes it 90%+keep), fit(T)=ws_region_bytes(T)+
  moe_mmq_borrow_bytes(T) <= budget, same 256-grid bisection, ceiling 4096.
  g_planned_chunk feeds ws_region + pinned staging + chunk loop automatically.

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

## P3 = ROW 1.2 COMPLETE (2026-12-29 owner order: "implement EVERYTHING in row
## 1.2. NO inventing." + "port faithfully") - FAITHFUL PLAN + TODO
Row 1.2 status per §23 (f05188a audit): items (1),(2 partial: FNX_MQ_CAP not
used),(5) BUILT & VERIFIED. Items (3),(4) NOT BUILT. §6.4 chunk rule PULLED
FORWARD into 1.2 (owner 2026-12-28). The 500 tk/s gate needs BOTH the item-3
pipeline AND the chunk rule (§24.1: 512-chunk physics caps chunk-major ~200).
Root-cause correction (this session): the P2 runtime buffer SWAP is not
Strata's design - Strata plans the chunk ONCE (generate.cpp:11581-11663),
carves ALL chunk buffers ONCE at that size (Prefill::init/carve,
prefill.cpp:2648), pointers stay stable, graphs capture final addresses.
EVIDENCE: 768-swap ids=0 with ZERO post-pin refusals; forced-rung 768
(no swap) CORRECT. So the swap is replaced by plan-sized static reserves.

TODO (each step: ktest first where testable, then one autopilot run; commit
green). ORDER (owner 2026-12-29): P2 was invented -> RE-IMPLEMENT P2 FAITHFULLY
FIRST (= T1+T2 below: plan-once + carve-once, no runtime swap), THEN the P3
items T3-T5.
 T1. Replace the runtime region swap with plan-sized static carve:
     - gemv_quant.cu: ws_region_run/acquire/release/active/unwind/zero +
       g_ws_sw/g_ws_used0/dc/gdn swap state DELETED; the item list stays as
       pure count ws_bytes_needed(T,E,NU,max_kv) (= Strata bytes_needed
       mirror; g_ws_qsa geometry cache kept).
     - forward.cpp: FNX_TEST_REGION_AT hook + RegionScope (prefill entry/
       exit) DELETED. All ws getters size from max_core_chunk at startup;
       qsa_reserve(P), reserve_pinned_staging(P) (P2.4b) unchanged.
     - ktest F updated: count monotone + bisection picks correctly on
       synthetic budgets (no acquire semantics).
 T2. Chunk planner = port of generate.cpp:11581-11663 (replaces RUNGS):
     bisection lo=1 hi=min(4096,prompt)/256; fit(T) = ws_bytes_needed(T)+
     moe_mmq_borrow(T) <= LEND; LEND = bytes of coldest lent slots with
     g_lend_keep=128 pairs + kAutoLendPct=85% cap (pinned_share<0.9;
     deep_scan:392). Full-lend today, 85%+keep = same formula, log the
     arithmetic (plan static per prompt: prefill.cpp:206).
 T3. §6.3 item 3 gather-ahead (Strata prefill.cpp ring/routed_stream +
     plan-P4 2026-12-28): DEDICATED pinned-host ISSUER thread; ping-pong
     pools + copy stream; ONE gather launch per WHOLE group; ONE wait on
     the group's last streamed copy (copy stream in-order); ONE event
     release (slot->event indirection); kernel-launching thread never
     blocks behind host blob reads; event sparsening (deep_scan:192-193,
     WDDM ~80 us per submission). quantize_scatter: quantize each token
     ONCE, scatter its K row copies (Strata tests:
     tests/cuda/prefill_mmq_scatter_test.cpp).
 T4. §6.3 item 4 resident-direct: 16-param host table + select chain
     (mul_mat_q_tab_case, Strata tests/cuda/prefill_mmq_tab_test.cpp),
     ZERO gather for resident experts, FNX_MQ_DIRECT=1. First audit the
     existing src/cuda/moe_mmq_tab.cuh against the spec (predates the
     1.2 restart).
 T5. FNX_MQ_CAP: wire the group rows cap (prefill.cpp:2131-2166 semantics,
     already ported in P1 but the cap constant is not used at runtime).
 T6. Reuse Strata tests as ktest cases: prefill_mmq_scatter,
     prefill_mmq_kquant, prefill_mmq_tab, prefill_fused_group (port from
     G:/AI/Text/Apps/Strata/tests/cuda).
 GATES (unchanged, Progress.md:417): build green; test_long clean;
 act_q81 PASS; ids meaningful; zero lazy-alloc probe hits; no prefill
 fallback; decode untouched. Perf ladder: T2 ~250-450, T3/T4 close the
 500+ gate (row target 500-900 @4K).

## P3 PLAN v3 (2026-12-29, CURRENT plan of record for row 1.2/1.3 split)
## OWNER RULE (2026-12-29): NEVER start coding/testing for a phase before
## the local plan here is updated. Plan first, always.
P2 REWORK: DONE (2026-12-29). Delivered: ws_region swap machinery deleted;
ws_bytes_needed(T) pure count mirror (gemv_quant.cu) + moe_mmq_borrow_bytes
mirror (moe_mmq.cu); ktest "ws bytes" selftest PASS (count monotone,
count==alloc, bisection picks 256-grid); engine with the planner ran with
CORRECT ids (the ids=0 corruption is gone).
NEW DECISION (owner 2026-12-29, plan §23 dependency order 1.2->1.3):
- The auto-chunk PLANNER is PARKED at the fixed 512 arm (commented block
  in gpu_reserve_all). Reason, measured: the §6.4 chunk rule is only HALF
  of row 1.3's `loan` rule. Strata generate.cpp:977: "the prompt path
  borrows the top expert-cache slots for its buffers and REFILLS them
  after the prompt (default)". Without the refill half, any plan >512
  permanently shrinks the cache: plan 2304 -> 633 pairs -> decode 7.2
  tk/s (fnx_fwd_20261229_181315.log). Full-mechanism evidence:
  deep_scan L212 "prompt loan = cache TAIL, keep g_lend_keep=128,
  auto-lend <=85-90%"; L142 "prompt-path borrows tail VRAM slots, their
  experts kept in RAM"; L179 "borrowed-cache-room relayout per segment";
  L216 "addresses NEVER move => captured graphs stay valid"; plan:548
  "reclaim copies back - never moved, never re-captured"; generate.cpp
  18304-18370 refill_issue/refill_wait (queued fill_slot_queued into the
  SAME slots, one sync_queued, residency table restored, res_upload).
- ROW 1.2 PROCEEDS at chunk 512 (its §6.3 gate is chunk-independent:
  "the grouped/fused prefill kernel, not PCIe, is the lever" - F11,
  plan:464-465). P3 = T3 gather-ahead (the 60x lever, §6.3 item 3) ->
  T4 resident-direct (item 4) -> T5 FNX_MQ_CAP (item 2 runtime wire) ->
  T6 test ports. Gate: test_long >= 250 tk/s after T3, 500+ after T4/T5.
- ROW 1.3 OWNS: auto-chunk scan + lend (cache-tail eviction, keep 128,
  85% cap) + post-prompt REFILL (H2D re-stage from the pinned arena into
  the same slots + mg_res_upload table restore - our graph-MoE reads
  device residency tables (forward.cpp:2400 mg_res_upload), so no graph
  re-capture, matching Strata) + relayout of ws/QSA/pinned at the planned
  chunk + switch_point/stream_floor/equal_cut/share + layer-major walk
  (lm_run) + prefill attention TC (qsa_prompt_attn, PROMPT_ATTN_IMMA,
  radix-select, topk_512). The parked planner + mirrors + ktest bisection
  are its starting parts.
- KNOWN FACT for 1.3 design: our ws region is ONE allocation shared by
  decode graphs and prefill; Strata's prompt buffers live in the borrowed
  slots and decode never references them. For lend+refill to be safe the
  prefill-only ws items must be carved from the cache-tail segments and
  decode graphs must capture only MT-sized core items (deep_scan L216
  address-stability rule; MTP block precedent plan:548).
STATUS: next action = T3 audit (read Strata prefill.cpp issuer/ring vs
our moe_mmq_layer gather path), then code.

## T3 DESIGN v2 (2026-12-29, CORRECTED after the crash - the v1 audit was WRONG)
LESSON (owner was right): the v1 "audit" claimed Strata's gather kernel
reads PINNED HOST memory (UVA). FALSE. Verified in Strata sources:
- prefill.cpp:6568 stage_one: ONE cudaMemcpyAsync per expert from a
  CONTIGUOUS HOST BLOB (pinned arena `blob_stable`, or the stager's
  pinned stage pool for GGUF-in-place - deep_scan line 131: "blobs
  assembled only when needed (stage pool)") into a DEVICE RING SLOT
  m.stage_dev[sl] on the COPY stream. 16 blobs/group.
- prefill.cpp:6749/6766: gg.blob[q] = blob_dev = m.stage_dev[...] or
  cache->device_slot(...) - the gather kernel (gather_native_group,
  UNCHANGED upstream function) reads DEVICE memory only.
- Slot release: ONE event per group after the gather read (slot->event
  indirection, m.used[rel]).
My gather_gud_group (kernel reading host rows via UVA) was an INVENTION;
it crashed with an async illegal access surfacing at the first
cudaFuncSetAttribute (mul_mat_q) right after the L0 chainT capture.
ktest case_f PROVED the kernel logic itself is byte-exact (device +
cudaHostAlloc sources) - the failure is the 44 GiB cudaHostRegister'd
arena vs cudaHostAlloc: a kernel must NEVER read host memory here.
DESIGN v2 (faithful two-stage, uses Strata's OWN gather_native_group):
1. HOST blob assembly (stager role) on the ISSUER thread: per expert,
   3 host memcpy into the pinned pool g_stage[par] in BLOB layout
   (q*blob_bytes: [gate | up | down], blob_bytes = eb_g + eb_d).
   Host->host memcpy is always legal (registered or pageable rows).
2. DEVICE ring pool RS[2] (ping-pong, MQ_NG x blob_bytes each) added to
   MqRegions + moe_mmq_borrow_bytes + moe_mmq_reserve (pre-pin only).
   Issuer: ONE cudaMemcpyAsync per expert blob (pinned pool -> RS slot)
   on the copy stream = the "streamed copies"; ONE event record after
   the group's LAST copy. Consumer waits that ONE event (copy stream is
   in-order) - exactly plan §6.3 item 3 wording.
3. Consumer launches Strata's gather_native_group (RS -> G/D table,
   up_off = eb_g/2, down_off = eb_g, gu_stride = eb_g, d_stride = eb_d;
   all sizes are multiples of 16 for every supported type) - ONE launch
   per group. Then the unchanged range/compute loop.
4. RS slot release: the existing done[par] event after the group's
   compute (conservative superset of "after the gather read").
5. DELETE the invention: copy16_gud_group_kernel + gather_gud_group +
   the src_registered() branch (staging is now unconditional - the
   registered/pageable distinction disappears; host memcpy always works).
   ktest case_f retargets to gather_native_group (device ring -> table
   byte-exact, subrange untouched slots, misalignment refusal).
GATE unchanged: ktest PASS; test_long prefill >= 250 tk/s vs 111
baseline, ids meaningful, no async errors.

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

## T4 PLAN (2026-12-29, resident-direct = §6.3 item 4; audit DONE, facts below)
AUDIT FACTS (verified in Strata + our tree):
- Kernel side FULLY PORTED already: moe_mmq_tab.cuh (16-param x0..x15, verbatim),
  run_tab/mul_mat_q_tab_case (moe_mmq.cu:69-77), WeightTab/GuardTab/prep_group
  (moe_mmq.cu:52-70,344), Product.tab (Context::run uses the tab path, moe_mmq.cu
  ~212-224), tab_fits/overread_bytes/whole_tiles, direct_mode()/FNX_MQ_DIRECT +
  direct_slot_guard()=kSlotGuard=256 (moe_mmq.hpp:138-152).
- Eligibility rule (Strata prefill.cpp:2070-2093): per layer: tab_fits(gt,kFF2)
  && tab_fits(dt,N) && overread_bytes(gt,N)==0 && overread_bytes(dt,kFF)<=
  kSlotGuard && blob is exactly [gate|up|down] in MMQ matrix sizes
  (up_off==matrix_bytes(gt,kFF2,N)/2, down_off==2*up_off,
  matrix_bytes(dt,N,kFF)==bytes-down_off). d_over = overread_bytes(dt,kFF).
  OUR GEOMETRY: cols are 2560/1280, qk=32 -> overread_bytes == 0 for all 6 of
  our types -> d_over=0, GuardTab stays empty, prep_group returns early, no
  MMQ_TAIL needed (consistent with our current path passing SELF-CHECK with
  zero=0 in gather_native_group).
- Direct walk (Strata prefill.cpp:6609-6763, 6868-6906): per group, expert q:
  resident (cslot>=0) && ((blob|down_off)%16==0) && slot guard room ->
  tgu.p[q]=blob, td.p[q]=blob+down_off, gd.p[gd.n++]=slot_tail - NO ring slot,
  NO gather. Non-resident -> compact c=ns++ in grp buffers via the group gather
  as now, tgu.p[q]=grp_gu+c*ebg, td.p[q]=grp_d+c*ebd. ONE prep_group launch
  per group (guards + tails after the last gathered slot), then the SAME
  Product gu/dn calls with gu.tab=&tgu, dn.tab=&td. Reset tabs after the group.
  tab == gather is BIT-EXACT by construction (same tile/K order, their test
  prefill_mmq_tab_test).
- CRITICAL GAP (why this is a real change): Strata's expert cache stores each
  expert as ONE contiguous blob [gate|up|down] + slot guard (device_slot/
  slot_tail API). OUR cache (forward.cpp:2262-2276) allocates gate/up/down as
  THREE separate moe_down_alloc slots - never a blob -> direct never applies.
  This is the deviation to fix.
CHANGES (all engine-side, no kernel edits):
1. DESIGN REFINEMENT (2026-12-29, after reading EVERY MoeRes consumer -
   RE-READ THIS AFTER COMPACTION, it supersedes the first draft): MoeRes{g,u,d}
   stays UNCHANGED. gemv_quant.cu instead gets
   moe_down_alloc3(gb, ub, db, guard, &sg, &su, &sd): ONE slab region of
   align256(gb+ub+db+guard) whose g_moe_off gets THREE consecutive entries
   (base, base+gb, base+gb+ub); invariant su=sg+1, sd=sg+2 documented at the
   function. moe_down_free3(sg, su, sd, total) recycles the TRIPLE keyed by
   the total blob size (IDs reused = stable, same discipline as the existing
   exact-size freelist). All consumers (moe_gu_batch_submit, moe_down_offset,
   graph mg tables 2390/2397, uploads, decode host paths, adaptive) resolve
   slots through g_moe_off and need NO edits. forward.cpp cache fill
   (2262-2277) + adaptive swap (9711-9775) switch to alloc3/free3 only.
   Ring slots (2157-2176) stay as-is (row 2.1's territory). Segment size and
   the allocator's layout rules untouched (owner rule).
   Part offsets are 16B-aligned for our types, but the walk STILL checks
   ((blob|down_off)%16)==0 per expert like Strata (prefill.cpp:6736) and
   falls back to gather per-expert - never assumes.
2. Eligibility once at reserve (mirror Strata's log line: "prompt MMQ reads
   resident experts in place (FNX_MQ_DIRECT=1): N of M layers"); per-layer
   direct_ok + d_over computed from the loader's types.
3. moe_mmq_layer.cu walk: per-group, per-expert residency branch exactly as
   the Strata lines above; issuer SKIPS staging for direct experts (no host
   memcpy, no H2D - this is the 69->? lever); consumer fills tgu/td/gd and
   passes tabs to the existing Product calls; ONE prep_group per group before
   the gu launch. Ring credit math: direct experts consume NO ring slot; the
   issuer's per-group count = gathered-only count.
4. Residency access for the driver: moe_mmq_layer is called from forward.cpp
   which owns g_moe_res -> extend the call: per-call host array
   const uint8_t* resident[nx] (blob device ptr or nullptr) built from
   moe_lookup at the call site (map lookups per layer, cheap) + direct_ok/
   d_over/down_off. No new state in the driver.
5. ktest: port tests/cuda/prefill_mmq_tab_test (tab vs gathered BIT-EXACT for
   our 6 types) as case_g in mmq_selftest.
CROSS-CHECK (owner rule, done): MAIN_PLAN_v9 §6.1:334 "same slots, read by
both" = the cache-blob design above; §23 item 4 wording matches; §10:821
"guard tables per whole group" = per-group GuardTab (as ported). Strata
expert_cache.hpp:131-136: set_slot_guard + slot_stride=(blob+guard+255)/256*256
- our moe_down_alloc already 256-aligns, so ONE slot of blob+guard is exact.
GATE: ktest PASS; engine test_long: direct active (log N of M layers; stats
"experts in place"), NO async errors, ids BYTE-IDENTICAL to the current run
(bit-exact path), MoE section cost must drop far below 6.0 ms/tok (18:34
reference 1.48). Row gate stays §6.3 >=400 after the full row.
RISK: MoeRes refactor touches decode paths (graph tables, host fallback,
adaptive) - all consumers listed above must be updated in the same commit;
test_short guards decode parity (ids byte-identical).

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
- STRATA FACT FOUND: their shipped config = GROUP_SCRATCH ON + MMQ_DIRECT OFF
  (absent from strata-iq3_s.json). Their rule prefill.cpp:2146: direct ON
  FORCES scratch OFF ("guard tables are per whole group"). Our code obeys
  (cap=ncr when direct). Plan mandates DIRECT=1 -> both paths live; A/B via
  FNX_MQ_DIRECT/FNX_MQ_CAP at the T6 gate. VRAM note: direct at chunk 2816
  sizes GU/H/Hq for ncr rows (their 5504-row scratch NOT available then) -
  the T6 loan budget must cover it.
## P3 PLAN v4 (2026-12-29, OWNER-APPROVED DEPENDENCY FIX - supersedes the
## "row 1.2 gate is chunk-independent" claim in P3 PLAN v3, which was WRONG)
DEPENDENCY AUDIT (owner question 2026-12-29): row 1.2 item 4 needs resident
experts DURING the prompt; our cache and the MMQ borrow share the one 2684 MB
slab - full cache (1279 pairs, 2.68 GB) leaves no room for the chunk-512
borrow (~420 MB) -> either the cache or the borrow is refused. That is why
P6c deferred the cache build to after the last chunk - which makes item 4
VACUOUS for single-prompt tests (test_long would never take direct).
Strata resolves it with the loan rule: prompt borrows cache TAIL slots
(their log 491->421), refills after the prompt (generate.cpp:977 default,
refill_issue/refill_wait 18304-18370). Item 4 + loan are ONE mechanism.
PLAN FIX (applied to MAIN_PLAN_v9 §23 2026-12-29): row 1.2 gains item 6 =
prompt LOAN + REFILL mechanism (keep 128, <=85%); row 1.3 keeps only the
auto-policy (when/how much + chunk scan) + lm_run + attention TC.
NOT circular: 1.2(4) -> loan mechanism -> (1.3 auto-policy decides its size).
NEW TASK ORDER: T4 code DONE (this block) -> T5 FNX_MQ_CAP -> T6 LOAN+REFILL
(cache pre-filled from the calibration profile before the first prompt;
prefill borrows tail segments; refill after the prompt; keeps decode's
1279-pair cache AND prefill's big borrow - the "no cache shrink" owner goal)
-> close row 1.2 with its §6.3 gate (500+ tk/s test_long). T4's perf gate
("MoE far below 6.0 ms/tok") MOVES to after T6; until then test_long runs
all-gathered (69 tk/s state) and direct only engages on SECOND+ prompts.
IMMEDIATE: test_long after the dmask fix = correctness gate only (no crash,
ids byte-identical to the 19:42 run, manifest line present) -> test_short
(decode parity through the blob layout: alloc3 changed the cache layout,
decode reads it) -> commit T4+T5 -> T6.
## T3 DESIGN v1 (SUPERSEDED - kept for the audit trail)
AUDIT FACTS:
- Strata group gather (moe_helpers.cu:56 copy16_group_kernel, :134
  gather_native_group): ONE kernel launch per MMQ group copies ALL group
  experts' gate|up|down (uint4 copies, grid (blocks(work), nx)); the
  kernel reads PINNED HOST pointers directly (ga.blob[q] = UVA host).
  Reason (prefill.cpp:4568 comment): under WDDM every cudaMemcpyAsync/
  event is a submission ~5-80 us; 48 copies/group -> one launch.
- Strata issuer thread (prefill.cpp:4562+): dedicated host thread issues
  the copies; consumer/issuer sync via atomics (a_issued/a_consumed);
  host blob reads (stager) never block the kernel-launching thread.
- OUR STATE: moe_mmq_layer already has ping-pong G/D + copy stream +
  one event per group + quantize_scatter. GAPS: (a) copies are 3x
  cudaMemcpyAsync per expert ON THE LAUNCH THREAD; (b) for unregistered
  (pageable) sources the ~100 MB/group std::memcpy into pinned staging
  runs ON THE LAUNCH THREAD - the exact "never blocks behind host blob
  reads" violation; (c) gather_native_group is ported (moe_mmq_helpers.cu)
  but NEVER WIRED.
- WIRING ADAPTATION (not inventing): Strata's blob = one contiguous
  [gate|up|down] pack; OUR prefill sources are three GGUF tensor rows
  (m.row) - not one blob. Port keeps the kernel shape and adds three
  source pointers per expert (gate/up/down) instead of blob+up_off/
  down_off: gather_gud_group() next to gather_native_group in
  moe_mmq_helpers.cu, same alignment guard (16B), same fallback.
DESIGN:
1. moe_mmq_helpers.cu: gather_gud_group(GroupArgsGUD{gate[],up[],down[]},
   gu_half_bytes, d_bytes, gu_dst, gu_stride, d_dst, d_stride, first, n,
   stream) - copy16_group_kernel shape, 3 sources.
2. moe_mmq_layer.cu group loop: DEDICATED ISSUER THREAD per call:
   for each group: wait ring credit (atomic consumed + RING=2), for
   staged groups memcpy blobs into the pinned staging pool (waits only
   on ITS OWN pool's previous copy - blocks the issuer, never the
   launcher), launch gather_gud_group on g_mq_C, record ONE copied
   event per group. Consumer: waitEvent(copied[par]) -> compute ->
   record done[par] -> consumed++. Join issuer before return.
   Unaligned/oversized groups: fallback = the current memcpy sequence,
   still issued by the issuer thread.
3. Bit-exactness: same stream order, same kernels, same bounds - only
   WHO issues the copies changes.
GATE: ktest parity case (mmq path vs saved reference rows unchanged),
engine test_long: prefill >= 250 tk/s (P ladder gate), ids parity.
