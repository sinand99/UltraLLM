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
