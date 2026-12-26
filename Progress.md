# Progress.md — working ledger

Read this FIRST before starting work. Status snapshots live in docs/STATUS_*.md;
this file is the running work log + next-action queue.

## Where we are (verified, from logs/dcur_reserved.txt 16-12 06:17 run)

- Prefill, exact log lines (512-tk chunks, logs/dcur_reserved.txt:429,517):
  cold: dense=4840.8 moe=2265.7 gdn=108.4 head=1.5 sum=7216.4 wall=8781.9 gap=1565.5
  warm: dense=3130.9 moe=2254.1 gdn= 82.5 head=1.5 sum=5468.9 wall=6586.2 gap=1117.2
  -> 12.9 ms/tk warm = ~77 t/s. Target 900-1800 t/s (Strata 643).
- Decode @3416 (:2062): step dense=19.5 moe=36.3 gdn=4.9 head=1.5 sum=62.1
  wall=76.7 -> 13 t/s. Target 30-37 t/s.
- MoE prefill staging (:454): 30.65 GB, 14919 experts -> 13.5 GB/s (ceiling ~25).
- Dense prefill: multi_t path active (kind_t=11040 calls, fallback=0), MC<T>
  kernels Q6_K/Q5_K/Q8_0 ON; dense warm = 3.13 s = 47% of the chunk wall.

## Locked order (docs/P10_plan.md §0, user decision)

P10b done -> P10d+P6d (MC GEMV completion) -> P10c (device prefill chain)
+ P10a (whole-step graph). Decode MoE fixes (arena W2 etc.) DEFERRED by plan.

## Session 17-12-2026 (this one)

Done:
1. Re-read STATUS_15, P10_plan, open_issues; re-derived the prefill cost
   split from dcur_reserved.txt: dense=47-55% of chunk wall; the multi_t
   stage census attributes ~4.0 s of it to host-side stream sync waits
   ("launch 105.2 d2h=814.6 sync=4027.95", 06:16 cold run).
2. Read Strata native_mmvq.hpp (vendored): their MC design quantizes x to
   Q8_1 (36 B/32 el) and pins bit-exactness to THEIR single-column Q8_1 path,
   not to fp32. Adopting it changes numerics -> needs the ids/KL gate. Held.
3. P10e (new, plan-compliant attack on the "sync=4028ms" wall):
   native_gemv_multi_t is now a 2-deep software pipeline over tiles:
   H2D tile k+1 + kernels enqueued while tile k-1's output is drained from a
   PINNED host sink via plain memcpy; per-tile hard cudaStreamSynchronize is
   gone (event-per-buffer, sync before slot reuse). Kernels, order, inputs
   bitwise unchanged -> outputs bitwise identical. A/B: FNX_GEMV_PIPE=0 = old
   path (also the fallback if the pinned sink or events fail).
   - src/cuda/gemv_quant.cu: mt_stage() (events + pinned sink, pre-sized in
     reserve_workspaces), gemv_pipe_wanted(), rewritten tile loop in
     native_gemv_multi_t (~4197+).
   - Build: MSBuild Release x64 OK (50 s incremental).
   - Gate: p10e_pipe.bat (long 3050-id prompt, PIPE=0 vs PIPE=1, ids MUST be
     identical, "fwd: step dense=" must not regress).

P10e RESULT (verified, logs/p10e_{off,on}.txt, 2026-12-17):
- IDS IDENTICAL (bit-exact as designed). PASS.
- Perf: host-side stall removed (d2h=809->213 ms, sync=4798->4013 per
  chunk) but dense wall only 4834->4730 (-2%), chunk wall 8404->8262.
  => The 4 s "sync" was REAL GPU GEMV work, not host overhead. Keep the
  pipeline (small win, cleaner), but the wall is inside the kernels.
- Kernel-level read (gemv_quant.cu): MC kernels (q6k_T, q8_0_MC, q5k_MC)
  are T-wide but R=1: every lane loads x[c] (4 B) once PER (weight element,
  column) pair. That x traffic = elements x 512 x 4B ~ 7.9 TB per 512-token
  chunk and is INDEPENDENT of T (elements x T per pass x 512/T passes).
  Weight reads are only ~250 GB/chunk. ~2 instr/MAC issue-bound estimate:
  fp32-GEMV floor here is ~2 s/chunk; measured 4.7 s -> the x traffic is
  the plausible gap.

P10d.2 (implemented, awaiting test): row-blocking R rows/warp inside the
three MC kernels. One x load feeds R rows -> x traffic /R. Per-row (b,k)
accumulation order and shuffle tree unchanged => bit-identical by
construction.
- gemv_quant.cu: gemv_q6k_T_kernel<T,R>, gemv_q8_0_MC_kernel<T,R>,
  gemv_q5k_MC_kernel<T,R>; dispatch in launch_kind_t via mc_r_val()
  (env FNX_MC_R, default 2; 1=previous p10e behaviour, 4=test).
- NEW gate gemv_q6kMC_selftest: MC<T,R> vs single-column bit-exact,
  T=2/4/8 x R=1/2/4 x 5 shapes (q6k MC had NO selftest until now);
  q8MC/q5MC selftests extended to the R matrix. All three gate init.
- Build: MSBuild Release x64 OK (40 s incremental).
- Gate: p10d2_r.bat (R=1/2/4, ids must be identical across all three;
  "fwd: step dense=" expected to drop with R).
P10d.2 RESULT (2026-12-18, logs/p10d2_r{1,2,4}.txt):
- ids IDENTICAL across R=1/2/4. All three MC selftests BIT-EXACT PASS
  at every (T,R). (The bat's fc FAIL was harness noise: it compared
  whole log lines incl. timestamps; fixed to strip the prefix.)
- PERF: dense 4681/4739/4717 ms per 512-tok chunk (R=1/2/4) -> R is
  NEUTRAL. The x-reload traffic was NOT the wall. Default kept R=1.
- Where the wall IS (same logs): kind_t 11040 calls, 0 fallbacks - the
  MC path is fully active; hc_T "launch 7.1 sync 3982.2" - the sync
  time is GPU execution, not host. Measured dense GEMV rate:
  ~2.25e12 MAC/chunk in 4.0 s ~= 1.1 TFLOP/s FMA ~= 50% of this GPU's
  fp32 CUDA-core peak (2.17 T). A pure-fp32 GEMV prefill can NEVER
  beat ~150 tk/s on this hardware. Strata here: 643 tk/s -> above the
  fp32 peak -> it uses tensor cores. The remaining prefill gap is an
  ARITHMETIC gap, not an orchestration gap. Plan §3c's "bandwidth
  bound at 720 ms" is FALSIFIED by measurement.
Measured ceiling note: full fp32-GEMV prefill on this GPU tops out around
~100-150 tk/s whatever R is. 900+ tk/s needs x->Q8_1 (plan §3.1, DECISION
POINT - changes numerics) or tensor cores (TF32). Separate decision.

Next (queue, in order):
1. DECISION POINT (asked user, see below): the prefill arithmetic gap.
   Options: (A) WMMA fp16 tiled dense GEMM for the 512-token chunk
   (in-kernel dequant, no VRAM cost; Strata's gemm_iq_f16 pattern;
   we already have P6e grouped-expert WMMA to extend); (B) Strata's
   q8_1 requant of dense weights + dp4a (VRAM +1.7 GB, cuts MoE
   cache); (C) stop at ~150 tk/s bit-exact and do P10c/P10a only.
2. P10d checklist residue: MC for kinds 2/3/6 + BF16 RT-loop audit
   (gemv_bf16_RT_kernel re-reads weights per column; 248 MB BF16 tensors,
   census shows them as the top-2 launch sites).
3. After prefill: P10c (device-resident dense chain: d_cur exists but has NO
   callers - forward.cpp never wired it; native_gemm_t_dev/native_gemv_group_dev
   exist for GDN/HC only), then P10a whole-step graph.

## Standing gates (from P10_plan §8 — re-apply every change)

- ids parity requires the SAME prompt; a decode sample alone is not a
  measurement; FNX_DIAG=1, discard first step.
- Any numeric change -> three-arm 34K ids gate + KL report before accepting.
- Do NOT build on src/core/graph.* (old dead infra); use forward.cpp graph path.

---

## 2026-12-19 session — ARCHITECTURE ANALYSIS written (docs/ARCHITECTURE_ANALYSIS.md)

Owner directive: read both engines fully and produce the big-picture map
before more optimization work. Done: full-read maps of Strata generate.cpp /
verify.cpp / prefill.cpp / session.cpp / expert_cache / spec / mtp / dflash2 /
cpu pool / vmm (4 subagents, all file:line cited) merged with our own
forward.cpp map. Report = docs/ARCHITECTURE_ANALYSIS.md (targets table, byte
physics, both architectures, 14-row delta table with pros/cons, root causes,
ordered decision list A-F).

Headline findings [all VERIFIED from strata-iq3_s.log on THIS machine + our logs]:
- Strata here: prefill 922-934 tk/s (chunks auto-cut 1765-2035 tokens),
  decode 37.6-39.2 tk/s WITH --spec 4 (base ~25-30 [E]). AGENTS.md targets
  = exactly Strata's numbers.
- Prefill ceiling is a byte law: expert bytes/chunk ~53.6 GB constant ->
  104.7 MB/token at chunk 512 -> 251 tk/s PCIe ceiling at ANY compute.
  900-1800 tk/s REQUIRES chunk 2048-4096 (auto-borrowed from the expert
  cache's VRAM - the mechanism we lack) AND TC arithmetic.
- Decode base ceiling all-streamed: 1046 MB experts/token / 26.3 GB/s =
  25 tk/s. Strata beats it with 36.9-48% cache hits from only ~200 slots
  (offline profile over all 24576 pairs + gain-swap adaptation, learned
  save-on-exit) + a 33.7 GB/s pinned CPU pool INSIDE the one-graph window
  via mapped-pinned doorbells. Our 5.6% hits from 1565 slots proves policy
  beats size.
- Their decode = ONE CUDA graph per T-window, 1 launch + 1 sync/token,
  device sampler into mapped memory. Our 15-17 ms gap + 124 syncs/token is
  the G3 half.
- Dense: they keep 4.522 GiB dense arena permanently resident (KV int8/VMM
  elastic pays for it); prefill dense = dequant->FP16 scratch + cuBLAS TC;
  experts = int8 MMQ, activations q8_1 once/token, weights never dequantized.
- Their chunk = largest the cache can lend (prompt scratch and expert slots
  are one fungible budget with a degradation ladder). Prefill never runs the
  LM head; tail merges into first decode window.

Implication for the open DECISION POINT (prefill arithmetic): recommend (A')
= Strata's own pattern: dequant dense to reusable FP16/BF16 device scratch +
cublasLt TC GEMM over a once-built input image; NOT q8_1+dp4a (no TC win on
Ampere dense, costs 1.7 GB cache). This supersedes option (B) in the queue
above. Full decision list A-F + suggested re-ordering in the report §7.
No code changed this session. Build untouched.

## Session 2026-12-19 (part 2): TinyInfer analysis added to the report

Read the WHOLE tinyinfer engine (G:\AI\Text\Apps\tinyinfer: kernels.cu 714l,
gpu_engine.cu 334l, headers, README bench tables, FORMAT.md) and added
ARCHITECTURE_ANALYSIS.md section 8 (TinyInfer) + synthesis 8.6 + exec point 5.
Their box is an RTX 3050 (different HW): numbers are existence proofs, not
comparisons. What is proven liftable, with our current status CHECKED IN CODE:

T1 GEMV instruction budget (THE cheap decode lever, orthogonal to DECISION A):
   their q8/q4 loops accumulate RAW integer dots and multiply the group scale
   ONCE (kernels.cu:118-124,145-152); our gemv_q8_0 does (d*qs)*x per element
   (gemv_quant.cu:112-115) = one extra multiply per weight. Decode dense
   19.3 ms vs ~7.4 ms resident-GDDR floor [E] is instruction-bound -> fix here.
   We ALREADY have: 2^23 exponent trick (:214,274-279,2907), row blocking (R).
T2 Load-time autotune of rows-per-warp per (rows,cols,quant) (3 warm + 20
   timed x R={1,2,4}, prefer smaller unless >2%: gpu_engine.cu:203-212)
   -> replaces our static FNX_MC_R (:4244-4248). Log choices like census.
T3 Whole-step CUDA graph with token/pos/argmax as DEVICE ints = one graph,
   all positions, no re-instantiation, on Windows/WDDM (gpu_engine.cu:150-161,
   capture at load). Minimal existence proof for P10a/DECISION D.
T4 Argmax IN GRAPH, host reads 4 bytes; we D2H ~1 MB logits + host-scan
   (head=1.5 ms/token). Prerequisite for D's graph tail.
T5 GQA split-K tiled attention: KV tile in smem once per (kv head, chunk),
   one-lane-per-timestep scoring from padded K rows (KS=HD/2+1), 2 warp
   reductions per TILE. Their neg result G=1 -> slower; gate G>=2. Our
   window path has G=12, HD=256 -> fits sm_86 optin as dyn-smem variant.
   FLAGGED EXPERIMENT for fa2_decode device-window, not a claim.
T6 Per-shape bench harness (% of runtime-probed peak, gpu_engine.cu:14-32)
   -> add to fnx tools against VRAM census; turns "19.3 ms = 3x floor" into
   per-class instruction-vs-traffic verdict before any rewrite.
NOT from TinyInfer: no prefill (roadmap), no MoE/streaming/cache, fp16 KV.
Partition stands: Strata = architecture for 101GB-on-8GB (DECISIONS A-F);
TinyInfer = kernel+graph mechanics for P10a and the GEMV fix list above.
No code changed this session; report + Progress only. Next action unchanged:
await owner decision on DECISION A (report section 7 order A->F), T1/T2/T4/T6
can start independently of that decision (pure decode-side, no architecture risk).

## Session 2026-12-19 (part 3): llamAmpere analysis added to the report

Read llamAmpere (G:\AI\Text\Apps\llamAmpere): QWEN_AMPERE.md + docs/KV-cache-
quantization.md, kv-stream.md, speculative.md, mtp-vocabulary-shortlist.md,
flash-next-mtp-quants.md in full; deep code map of the MoE-cache/KV memory
system via scout (agent://MoeKvCode, 176 lines); key kernel files existence-
verified in ggml/src/ggml-cuda (hc-fused.cu, whole-graph.cu, q8tc.cu,
fattn-svkble.cu, qsa-*.cu, gdn-mma, mmvq.cu:2916 indexed-row draft head).
Also read our docs/NVIDIA_Ampere_Architecture_Tuning_Guide.pdf in full for
sm_86 facts (cc8.6: fp32 2x vs 8.0, mma int8 m16n8k32 = 2x fp16 MMA,
100 KB smem, redux.async, L2 persistence API; GA104 L2 = 4 MB).

Report now covers 4 engines: ARCHITECTURE_ANALYSIS.md section 9 (llamAmpere)
+ 9.7 delta table + exec point 6 + cross-check bullet in section 10 + new
[R] tag for their-docs numbers. Their headline t/s NOT comparable (3090 Ti
class cards, resident dense models, or different MoE presets) - value =
mechanisms + sm_86 evidence + they run OUR model family (GDN+QSA+hc4+MTP,
artifact names Swift-Qwen3.8-Flash-Next-GSQ-RCO).

Key transfers, folded into decisions:
C  cache policy menu [V in their code]: CRF-decay LRU half-life 128 tok +
   8 recency classes, victim=max(age/2^class) (llama-moe-cache.cpp:42-245);
   heat persistence across sessions (policy.h:13-17); CPU-vs-PCIe split by
   ONLINE cost fit, clamped 10-60% PCIe (policy.h:118-171); run-coalesced
   uploads; auto-size fit line free-VRAM-minus-explicit-reserve
   (llama-context.cpp:2762-2918). This is the concrete design our G2 needs.
D  ONEGRAPH: device-tensor slot table, worker plans vs pinned mirror, no
   scheduler split/sync (llama-moe-cache.cpp:2034-2060) = reference shape
   for our device-resident MoE residency under CUDA graph. hc-fused.cu =
   2-kernel hc=4 whole-HC round trip (their header names Flash-Next); our
   HC is multi-launch today.
F  draft-vocab shortlist: indexed-row read of ~65K rows of the resident
   output head, 0.19 vs 1.1-1.5 ms full head, +8.45% E2E [R]; GPU verify
   argmax in-graph; WSTABLE bit-identical-across-verify-widths trick
   (wstable.cu [V]); n-gram drafter +16.4% at IQ3_S [R] (3rd corroboration).
E  q8-act + int8-weight TC paths (q8tc/q8a16moe/mmq-q8pf [V]) on sm_86 =
   2nd independent engine confirming DECISION E's arithmetic shape.
G3 HOSTOVL measurement: OpenMP barrier 9-14 ms for a trivial CPU graph part
   [R] -> single-thread submit for glue ops; matches our 19 ms host overhead.
New candidate (NOT scheduled): P11-KV4 region-tiered low-bit QSA KV
   (2.125-4.125 bpw sealed 128-tok records + hi-bit sink/edge layers,
   PolarQuant formats ggml-common.h:348-436 [V]) -> ~1.4 GiB back to expert
   cache at 262K [R their card]. After the speed plan, KL-gated.

No code changed this session; report + Progress only. Architecture-analysis
task from AGENTS.md #1 is now COMPLETE (4 engines mapped, diffs, root causes,
ordered plan). Independent-of-A quick wins: T1 GEMV scale hoist (done),
T2 autotune (done), T4 device argmax (done 19-12b below), T6 in-engine.

---

## 2026-12-19b: T1/T2 verified done; P10-T4 device argmax (NEW, awaiting gate)

1. T1 (group-scale hoist in q8/q5/q6/q4 GEMV): VERIFIED PRESENT (applied
   in an earlier segment; MC + single column; owner ran the three MC
   selftests 18-12: BIT-EXACT).
2. T2 (per-shape R autotune replacing static FNX_MC_R): VERIFIED PRESENT
   (r_pick + "gemv autotune:" log + .\fnx_gemv_r_table.txt persistence).
   Fixed now: autotune GB/s byte math uses row_bytes_kind(kind) for all
   kinds (was Q6K/BF16-only). FNX_MC_R = override only; =0 disables.
   "Log chosen configs like vramcensus": satisfied by those log lines.
3. T4 device greedy argmax (TinyInfer T4 / llamaAmpere WSTABLE pattern):
   - gemv_quant.cu: argmax_f32_kernel, one 1024-thread block over g_natY,
     stream-ordered right after the head GEMV in BOTH nat_run paths
     (graph replay: after cudaGraphLaunch; direct: before the D2H, zero
     extra syncs). Result -> 4-byte cudaHostAlloc pinned, host reads it
     after the existing sync. Tie rule == the old host '>' scan (first
     max wins, NaN loses) so ids cannot change.
   - q6k_gemv_top1(slot,x,y,r,c,&top1) exported (.cu+.cuh).
   - forward.cpp: head_gpu optional top1 out, FNX_TOP1 env gate (default
     ON); ONE-TIME fail-closed self-check: first decode head ALSO runs the
     host scan, mismatch -> LOGE + permanent fallback (g_top1_dead).
   - FwdOutput.top1 (-1 = not available). Consumers prefer it, fall back
     to the host scan otherwise: ultrallm/fnx_engine.cpp generate loop
     (NaN/flat guards kept first), apps/fnx_fwd/main.cpp x4 (4-step
     greedy, log_softmax eval, cache replay x2).
   - Removes the ~1 ms/token 248320-float host scan from decode; is the
     id-inside-graph prerequisite for P10a (kernel has no host address in
     it -> graph-capturable as-is).
   Build: MSBuild Release x64 clean, all exes relinked.
   Gate (OWNER): p10_t4.bat — top1 ON vs FNX_TOP1=0 vs the known-good
   p10d2 ids string (GATE1a/b) + "no top1 self-check" (GATE2); prints
   autotune/table lines + per-chunk timings both runs.

Next (unchanged order, updated state):
1. p10_t4 ran: GATE1b/GATE2 PASS (top1 is id-neutral), GATE1a FAIL (ids drift
   from p10d2 gold from token 1). Only functional delta since that build =
   T2 autotune R>1 (the old committed table was effectively all-R=1, no
   kind=5 rows). OWNER RUN p10_t4b.bat (FNX_GEMV_R=1): ids==gold pins T2's
   R>1 paths; ids==drift points elsewhere. Then fix + commit.
2. DECISION A' (dequant-to-fp16 + TC dense GEMM) etc. per report §7 —
   owner call.

## 2026-12-19c: t4b bisect result + ONE-ENGINE GUARD (owner crashed the PC)

- p10_t4b (FNX_GEMV_R=1): ids == the DRIFTED string (== t4 run A exactly,
  16/16 prefix; full 32 re-converges on gold's tail at tok 17+). => T2's
  R>1 autotune is NOT the drift cause. Static audit since: MoE phaseA/B +
  reduce_rows + head_body are all row-partitioned (bit-exact vs thread
  count); r_pick runs only pre-upload (memo), r_seed_x cannot clobber a
  live x; VRAM census identical between gold and drift runs (pool=151MB
  slab=2684MB dense=736). Unresolved suspects: none left statically;
  needs a numeric bisection against the Dec-18 build (see next).
- CRASH INCIDENT: I ran bin/fnx_fwd.exe myself for a quick parity probe
  while Strata (my own host LLM) was live -> the PC crashed (each engine
  run takes all RAM+VRAM). RULE (now in AGENTS.md): NEVER run fnx_fwd /
  ultrallm / any engine tool while the session is running. Owner runs all
  engine tests.
- FIX SHIPPED: startup process guard in both entry points. fnx::running_
  engine() (src/core/sysinfo.cpp, tlhelp32 snapshot, skips own PID) checks
  fnx_fwd.exe, ultrallm.exe, strata.exe, llama-server.exe; on hit both
  mains print "FATAL: <exe> is already running...", log STARTUP error
  (fnx_fwd), and exit 1 BEFORE any model/RAM/VRAM work. Escape hatch:
  FNX_ALLOW_ENGINE=1. ultrallm uses _dupenv_s (its vcxproj = Wx).
  Build: MSBuild Release x64 clean (0 errors). Live check: fnx_fwd a b
  -> refused strata.exe, exit=1, instant, no allocation. Proven working.

## Parity regression bisect (in progress, 12-19)
- Facts: same 53-token probe. 12-18 00:14 ssmout_gemm_gate.txt PASS KL=0.051 (pre-MC build, ~2940ae2).
  12-18 03:24 lg_cmp.txt FAIL KL=0.302, top1 still 1596 (first build with MC selftests; commits 3362ffe..de2af7a = graph infra + GDN device chain).
  12-19 17:51 + pb_a..d (current tree): FAIL KL=10.19, top1 WRONG, ALL FOUR GEMV env variants (MULTI=0/PIPE=0/R=1/MC_Q8+Q5=0) bit-identical -> GEMV subsystem exonerated.
- Experiment running: stash "session-edits-1219-for-bisect" (today's T2/T4/815-line gemv edits), HEAD 9963a64 built clean.
  User to run forward.bat. KL~0.30 -> my uncommitted diff caused the 10.19 break (bisect my diff next).
  KL=10.19 -> break is in committed 12-18 code (graph infra/GDN-dev/resident 163526d); bisect commits next.

## ROOT CAUSE FOUND (2026-12-19d): IQ4_XS scales_h codemod broke L47 experts

Chain of evidence, end to end:
1. Timeline from log greps: last clean long-prompt run = p10d2 (12-18 23:05,
   ids "1596 1144 4087 1156 579 3296 13 2570 3766..."). First broken run =
   today 16:03 p10_t4 ("760 1156 369 9859...", token 1). => the break is in
   my UNCOMMITTED 12-19 diff, not in any 12-18 commit (p10d2 tree = HEAD +
   pipeline + MC_R + q6kMC, all clean, ids bit-identical across MC_R=1/2/4).
2. All semantic counters match between clean and broken full logs (moe split,
   NX/NU/FS, native ok counts, graph counters) -> identical control flow,
   pure NUMERIC drift. p10_parity_bisect's conclusion "GEMV exonerated
   (all env variants identical)" was WRONG: the broken code is not env-gated.
3. Reading the diff hunks: a scale-extract "optimization" was applied to
   10 sites in gemv_quant.cu:
     q6 = nib | ((g<=2) ? ((hb<<(4-2g))&0x30) : ((hb>>2)&0x30))   [7 sites]
     ls = lo  | ((ib<=2) ? ((sh<<(4-2ib))&0x30) : ((sh>>2)&0x30)) [3 sites]
   For Q6_K (g in 0..3) the rewrite is algebraically identical - harmless.
   For IQ4_XS scales (ib in 0..7, scales_h carries 2 bits per 32-block)
   the else-branch pins every ib>=3 to bits[5:4] (= ib 2's bits). 5 of 8
   sub-blocks decode WRONG in: the IQ4_XS GEMV (2 kernels), the verify
   reference, and gt_deq_kernel. The model's L47 experts are IQ4_XS
   (gemv_quant.cu:7626 "L47 is IQ4_XS (ty23)") -> one whole MoE layer
   mis-weighted on GPU paths -> KL 10.19 / 10.24, top1 flips at token 1.
   Short 53-token probes partially hide it (top1 survives to ~token 10 in
   some configs), long prompts diverge immediately.
4. Fix: reverted all 10 sites to the original (((sh>> (2*ib)) & 3) << 4)
   form. Build clean (MSBuild Enterprise VS2026, see build.md; incremental
   39 s). Selftests re-execute at startup and gate.

GATE (owner): p10_fix_idcmp.bat
  [1] long-prompt ids must == logs\p10d2_ids_1.txt
  [2] 53-token: top1=1596, KL ~= 0.07 (HEAD level)
If both pass -> commit this session (T2 rates + selftest, T4 device top1,
process guard, this revert), then resume P10c/P10a per locked order.

Corrections for the record (Progress.md earlier claims):
- "GEMV subsystem exonerated" (pb_a..d): false - the bug sat inside GEMV
  decoders that no env switch can disable.
- HEAD 9963a64 53-token KL measured today = 0.070 with top1 1596 (not the
  0.3025 of the 12-18 03:24 lg_cmp episode; that state did not persist).
- OWNER NOTE: part of the KL baseline drift (0.051 era -> later levels) is
  EXPECTED: commit 648a406 (12-17 22:55) "FNX_DOT_FP32 = 1 ON by default,
  Port fp64 code to fp32 for graph" deliberately moved the CPU dot
  accumulation from fp64 to fp32 (forward.cpp:302-303, FNX_DOT_FP32=0
  restores the fp64 arm for A/B). Exact KL after that change was not
  written down then; recorded now from logs: pre-change 0.0512
  (ssmout_gemm_gate 12-18 00:14), 0.3025 at lg_cmp (12-18 03:24, other
  GDN-graph changes in that build), 0.070 at HEAD 9963a64 (12-19 17:51).
  => The correct parity comparison point for ANY later change is the
  same-commit measurement, not the pre-FP32 0.051 gate. If a strict KL
  gate is re-enabled, its bound must be re-based on the fp32-dot baseline.

Also today: build.md added (working MSBuild command), p10_fix_idcmp.bat
added. LESSON (add to STATUS rules): a codemod that "looks algebraically
equal" must be checked at BOTH ends of the index range (g 0..3 != ib 0..7);
run the ids gate on the LONG probe after any decoder-level edit - the
53-token gate tolerated a whole broken MoE layer.

## 2026-12-19e: MAIN_PLAN_v8 created (plan replaced)

Owner decision: v8 replaces MAIN_PLAN_v7 as the executable plan (single
whole-plan approval model). AGENTS.md now points at docs/MAIN_PLAN_v8.md
and ARCHITECTURE_ANALYSIS.md §5-10 (evidence). docs/P10_plan.md closed as
a plan: P10b/P10d done, P10a -> P11-D re-scoped, P10c -> P11-F.

v8 content written from: ARCHITECTURE_ANALYSIS §7 ordering + §8 (TinyInfer)
+ §9 (llamAmpere) + web survey (graph O(1) launch, grouped GEMM in cuBLAS
12.9+/13.x, MoE prefetch research: PreScope/SP-MoE/KTransformers/Klotski/
fMoE/cross-layer prediction) + local NVIDIA docs (Ampere Tuning Guide,
CUDA Best Practices, CUBLAS Library - §1 plan-reuse semantics cited).
New sections v7 did not have: Optimization Notes (§5 incl. rejected list),
Environment Variables register (§6, all 107 FNX_* vars enumerated from
source, defaults verified from code comments; list in logs/fnx_env_names.txt).

Locked invariants (v8 §1, the no-rework list): L1 fp16 device activation
image; L2 dense weights stay resident GGUF-quant (no q8_1 arena); L3 experts
never dequantized - MMQ int8 TC + q8_1 contract both tiers; L4 KV stays Q8
(llamAmpere K4V4 = P13-KV4 opt-in only, never default); L3/L4 VRAM: one
fungible expert-cache<->KV<->scratch budget; L5 device-int graph state +
device slot table; L6 KL/top-1 gate replaces bit-exactness at TC/int8
boundaries; L7 GGUF geometry + CPU reference kept.

Order: P11-Q (instruction budget: per-group scale, R autotune, % -of-peak
bench) -> P11-A (DECISION A, extend existing FNX_GEMM_T to all dense) ->
P11-B (fungible budget + streamed walk) -> P11-C (cache policy + CPU tier)
-> P11-D (whole-step graph) -> P11-E (MMQ) -> P11-F (suffix spec) ->
P12 (MTP/DFlash2) -> P13 (KV4 etc., opt-in).
Reasoning for A-before-B-before-C-before-D is in v8 §1a; the owner-approved
principle: no core decision may change later, so every cross-cutting
contract (activation dtype, residency tables, VRAM budget, KL gate) is
decided before its consumers are written.

Awaiting: owner approval of v8 as a whole, then P11-Q starts.

--------------------------------------------------------------------------------
P11-Q IMPLEMENTED - 2026-12-19 (build clean, gates pending owner run of p11q.bat)

v8 approved by owner ("Ok, approved. Start P11-Q."). All four code items landed
in one work session on top of 3fbcf19. Files touched: src/cuda/gemv_quant.cu
(+226/-46), src/core/forward.cpp (+10/-2), new p11q.bat. No behaviour was
wired in without its selftest gate; all pre-existing MC/Q8 selftests still
pass per the last owner-run transcript.

Q1 INSTRUCTION BUDGET - what was actually harvestable (finding):
- Added i8_to_f() (bitcast(0x4B000000+v) - 2^23, exact for |v|<2^23). I2F is
  quarter-rate on sm_86 [NVIDIA Tuning Guide, integer->float]; replaced the
  remaining `(float)` I2Fs in: q8_0 scalar (gemv_quant.cu:126), q8_0 T/R/MC
  unpack (282, 2131, 2174, 2976), IQ4_XS scalar+T scale decode (424, 1940).
  NOT a reassociation - expression order untouched => bit-identical by
  construction (same precedent as P4b).
- The "apply scale once per group" part of [Tik 8.2] does NOT transfer to our
  layout in q5k/q6k/q4k: one element per lane per scale-group there, so every
  (scale, element) product is already computed exactly once (verified by
  reading every hot kernel). q8_0 is at 470-540 of ~608 GB/s (near-peak,
  instruction slack does not pay). No-op recorded, not forced.

Q2 MC R AUTOTUNE (v8 P11-Q.2):
- FNX_MC_R semantics changed: unset = MEASURED. mc_r_measure(): x=seeded
  g_natX, y=g_tuneY (never real output), events on g_natS via ev_pool_init(2);
  warm 3 + 3 timed per R in {1,2,4}, adopt only on >=3% win, median of 2nd
  round (driver floor ~0.12 ms round 1 [VERIFIED p10-series]).
- Persisted to fnx_gemv_mc_r_table.txt keyed (kind,rows,cols), version-guarded
  like the existing R table; one census line per shape with GB/s + % of peak.
- Shared launch_mc_kernel() is now the ONE launch site for q6k/q8_0/q5k MC
  (real path and tuner), so the measured kernel is exactly the launched one.
- Expected outcome per p10d2 full-prefill A/B: R=1 wins most shapes; the
  autotune exists to catch the exceptions per-shape, and to make FNX_MC_R A/B
  arms explicit again.

Q4 PEAK-GBS PROBE (v8 P11-Q.4):
- peak_gbs_probe(): cudaDeviceGetAttribute(MemoryClockRate, GlobalMemoryBusWidth)
  -> 2*memclk*buswidth (DDR). 3070 Ti: 9.5 GHz * 2 * 32 B = 608 GB/s
  [DERIVED; matches the hand-measured census numbers]. CUDA 13 removed these
  fields from cudaDeviceProp - build caught it, attributes API is the fix.
  FNX_GEMV_PEAK_GBS still wins if set. Every GEMV census/bench line now prints
  "x% of peak" -> instruction-vs-bandwidth verdict per class is now automatic.

Q5 GLUE SINGLE-THREAD SUBMIT (v8 P11-Q.5, llamAmpere 9.5 wake lesson):
- forward.cpp GDN a/b projections (the one default-path glue region; 2*Hv=96
  rows at T=1, ~2.2 ms serial vs 2-16 ms pool wake): parallel_for(pnt) with
  pnt=1 below 128 row-vectors. Row dots independent => bit-identical at any
  split. Other parallel_for regions are real compute (thousands of rows) - left
  on the pool by design.

GATES (owner runs p11q.bat; I do NOT run the engine):
1 long ids == p10d2 gold line; 2 53-token: top1=1596, 18/20, KL ~0.070;
3 FNX_GEMV_R=1+FNX_MC_R=1 arm == arm A ids bit-for-bit (R-independence);
4 exactly one "gemv peak: probed ... GB/s" line.
Q1 changes are bit-exact by construction, so ANY id move = a bug, not drift.

Build note: build.md command verified again, unchanged (VS18 path is correct;
my first build attempt used a wrong path and lost - ignore that failure).

Reference added by owner: llama.cpp local clone at G:\AI\Text\Apps\llama.cpp
(ggml/src/ggml-common.h for block layouts, ggml-cuDA mmvq.cu for per-group
scale reference implementations - use before P11-A dequant work).

## 2026-12-19 evening - P11-Q REGRESSION, one-step bisection

p11q run (owner) FAILED: both arms MISMATCH (top1 17, overlap 7/20, KL 2.15;
p10d2 gold: top1 1596, 18/20, KL 0.070). Long ids match gold for 16 tokens
then diverge. Same binary reproduced FAIL, and run B (FNX_GEMV_R=1 FNX_MC_R=1,
no MC picker effect at all) FAILed identically -> MC R selection is NOT the
cause. Prime suspect: the i8_to_f helper (7 q8_0/iq4xs decode sites) despite
its exhaustive exactness argument.

BISECTION RULES (owner, standing):
- One change at a time. git commit + owner test after every step.
- NEVER edit a live kernel: copy it under a new name (variant) and gate, or
  follow the spike_ pattern (spike_deq_q6k_fp16 / spike_dense_gemm,
  gemv_quant.cu:3899+). Reverting to HEAD text in place is allowed.
- NEVER run the engine; NEVER anything that could end strata.exe. Owner runs
  all tests.

STEP 1 (owner test 21:51 - PASS on all discriminating gates):
- LONG IDS A == p10d2 baseline: PASS
- R-PATH BITEQUALITY A==B: PASS (MC picker provably bit-inert, as designed)
- 53-token: top1 1596 MATCH, 18/20, KL 0.070191 == accepted p10d2 number
  (the KL<0.060 PARITY line is the pre-existing strict gate, same as p10d2)
- peak probe line present once: 608.1 GB/s (9501000 kHz x 256 bit) - fixed.

VERDICT: the i8_to_f 2^23-binade trick WAS the regression, despite the
exhaustive scalar exactness argument (0x4B000000+v then -8388608.0f is
value-exact for every int8). Lesson: a per-value exactness proof does NOT
cover compiler reassociation/contraction at the call sites in a hot kernel.
Any future int8->float fast path must land as a VARIANT kernel (copy under a
new name, env gate) and pass the same ids/KL gate before touching live code.

The remaining P11-Q pieces (MC R autotune picker, corrected peak probe,
single-row glue pnt) are now the committed baseline; MC picker bit-inert is
directly verified by the A==B arm.

## 2026-12-19 night - P11-A implemented (TC path at T>1 for the last three sites)

Built clean (exit=0, only pre-existing nvcc warnings). OWNER TEST PENDING: run
p11a.bat (run A defaults / run B FNX_GEMM_T_IDX=0 FNX_GEMM_T_RT=0 FNX_GEMM_T_HC=0).
Gates: G1 run B long ids == p10d2 baseline bit-exact (gates inert when 0);
G2 run A 53-token top1 == 1596; report top20 overlap, KL, TC drift on long ids
(expected: TC drift is allowed by v8 L6 - bit-exactness ends by design here).

What was implemented (all sites call the EXISTING native_gemm_t, no new kernels):
- forward.cpp indexer group (was gemv_gpu_multi_t): now gemv_gpu_group_t ->
  native_gemm_t first, multi_t on refusal. Gate FNX_GEMM_T_IDX, default ON.
- forward.cpp router + ffn_gate_shexp + ffn_up_shexp group (was multi_t): same
  pattern. Gate FNX_GEMM_T_RT, default ON.
- forward.cpp hc_mix_T: NEW host-mirror path for T>1: rms_norm*scale on host
  (identical arithmetic to the host fallback), down+inject as ONE 2-tensor
  group_t from the normalized xn, silu on host, up as one group_t, combine =
  verbatim copy of the default host branch (incl. AVX fast_sig path). Placed
  BEFORE the native_hc_mix_T device-chain attempt; gate FNX_GEMM_T_HC default
  ON (device chain remains the fallback when the gate is 0 or TC refuses).
- gemv_quant.cu reserve_workspaces: gt_buf nx reservation raised maxT*6144 ->
  maxT*10240 (HC down/inject x is T x Wr, Wr=hc*E=10240). Without this the
  first HC chunk would allocate mid-run (the pinned-WDDM trap).

SEMANTICS NOTE (verified from all three implementations, resolves an ambiguity
that was latent in the old code): HC inject reads the NORMALIZED xn in the host
default path, in native_hc_fused and in native_hc_mix_T (ki kernel reads g_htN).
Only the g_ref reference mode (hc_inj==1) feeds raw x. The TC path follows xn.

NOT done from v8 L1, deliberately:
- output head at T>1: no call site exists (logits only for the last token;
  multi-token verify is P10c/L6). Head stays multi_t; will be batched with the
  ngram verify path. Documented decision, not an omission.
- GDN/QKV projections were already group_t -> TC (measured earlier).

Numerical expectation: idx (pool selection), rt (expert selection) and hc all
change rounding at T>1; long ids may drift from p10d2 after this gate passes.
Decode T=1 paths are untouched (T==1 short-circuits to the original group path).

================================================================================
## P11-B - fungible VRAM budget: chunk rung chosen at startup (2026-12-19)

Goal (v8 P11-B): chunk size and the expert-cache slab are ONE budget, picked once
before the arena pin. The old flow probed free VRAM at prefill start with a
270 KB/token model, and gpu_reserve_all sized ws/slab independently.

What was implemented:
- gemv_quant.cu/cuh: NEW release_grown_workspaces() - frees every T-scaled
  grow-only workspace (mt X/Y/YP, gt W/X32/Xf/Y/Hy, moe bx/by, mx stage/h/o/y,
  fa Q/K/V/O/K8/V8/M/H, rd A/R/W/H, d_cur, gdn device chain) and resets caps.
  Only safe BEFORE the pin; the only caller is the rung probe in gpu_reserve_all.
- forward.cpp gpu_reserve_all: FNX_CORE_LADDER=1 + no FNX_CORE_CHUNK => walk
  RUNGS {4096..256} top-down: reserve_workspaces/gdn/rd_buf at the rung, and if
  they fail OR the leftover free (<fb_after - FNX_VRAM_RESERVE_MIB floor, round
  DOWN, cap 12 segs = 3072 MB) cannot seat FNX_MOE_MIN_SLOTS experts (default
  128, ~2.1 MB/expert), call release_grown_workspaces and drop a rung. The
  first rung that fits sets g_planned_chunk; the slab is the leftover. Log line:
  "vram budget: auto chunk=N ...".
  Fixed runs are bit-identical to p10d2: no ladder -> T = max_core_chunk (or
  FNX_CORE_CHUNK if set, ws reserved at that rung), slab formula stays
  ceil-from-entry-free. FNX_CORE_CHUNK=0 still means single-pass.
  gdn/rd allocation moved INTO the reservation step (was mid-function before;
  same order, now parameterized by the rung T).
- forward.cpp forward_run chunk block: the P6c free-VRAM probe + 270 KB/tok
  model + ladder_rung are GONE. effective_chunk = FNX_CORE_CHUNK if set, else
  planned_chunk() (startup-chosen; default 512 = old behavior if no planner ran).

Why this is safe: all T-scaled DEVICE buffers are exactly the set that
reserve_workspaces reserves; Act res/part/hb are host std::vector (system RAM),
not VRAM, so no device growth can happen after the pin at the planned rung.
The recursive re-chunk bug (outer call picks 2048, inner re-probes 512) cannot
recur: nothing re-probes.

Test: new p11_b.bat - run A (baseline, no envs) must stay bit-identical to
p10d2 ids; run B (FNX_CORE_LADDER=1) must print the budget line and a
chunk > 512, long-prompt ids MAY differ (chunk changes activation splits),
decode ids after chunking must be stable. Then commit if both pass.

Build: full solution Release x64 OK (only pre-existing LNK4020 PDB warnings).
Not yet run on hardware - owner runs the logs, next turn reads them.

P11-B correction (after owner test 2026-12-19):
- First ladder run took chunk 1536 with a 537 MB slab -> 216 resident experts ->
  decode SLOWER. Owner restated the hard rule: MoE cache maximal, SHRINK
  FORBIDDEN; KV hot cache / decode scratch / everything else shrink first.
- Ladder now refuses any rung whose leftover slab < the default 512 arm slab
  (slab_keep). With today-s sizes it declines ALL rungs and stays at default;
  the log says so explicitly. FNX_MOE_MIN_SLOTS stays as absolute floor only.
- Run A ids verified == p10d2 baseline (1596 1144 4087 ... 17593) - the
  GATE1 "FAIL" was only the bat pointing at a non-existent ids_ref file; the
  real default arm was inert. p11b.bat now derives the reference from
  logs\p10d2_ids_1.txt itself. Re-test: run p11b.bat again.

KV-in-VRAM audit (2026-12-19, owner question): ALREADY IMPLEMENTED by P9c, no work needed.
Window = 12x2x4096x544 = 53.5 MB (kv_dev_reserve, gemv_quant.cu:10217) = Strata's
kv_stream minimum exactly (Strata layer.cpp:771: least KV streamed sessions keep = 4096).
Above 4096 cells the fixed 2051-cell stage streams from RAM (26.8 MB, any context).
Costs zero experts (slab ceiling absorbs it). No 262K-scaled KV allocation exists.
Found for later accounting: fa2 fa_buf scratch scales with min(max_ctx,32768) - decode-scratch
category, cap it when P12 needs room.

P11-C0 MoE tier census (built fd6eb3aab6, owner test 2026-12-20):
- Gates PASS: ids == p10d2 baseline; threads=11 now the CODE DEFAULT
  (default_cpu_threads() = physical cores - 1; --threads still overrides).
- 53-token parity on the new default: top1 MATCH, 18/20, KL 0.0515 -> PARITY
  PASS (was 0.0702 FAIL). Not a numeric change from census; the KL band moves
  with autotune/thread-count, this one landed inside the 0.058 gate.
- DECODE census, 16-token greedy after 3416-token prefill (the number that
  matters for P11-C):
    slots=1289  resident=37-55/480 (7.7-11.5%)  stream=177-181 (37%)
    cpu=248-262 (52-55%)  stream 358-367 MB/step
  i.e. with the cache at MAX (1289 experts, 2.6 GB) the DECODE hit rate is
  still only ~10%. Prefill census shows slots=0 (cache is built AFTER prefill,
  prefill never uses it).
- Cause found in the same log: "moe cache: no calibration profile
  (FNX_EXPERT_PROFILE unset) -- prompt histogram". The loader
  (forward.cpp:1677) exists but NOTHING in the repo ever writes a profile;
  ranking = current-prompt prefill histogram, which anti-correlates with what
  DECODE needs. Adaptive admission is armed (interval=64) but a 16-token
  generation never reaches a second arm - never converges.
- Open question for C-1/C-2 sizing: is 10% the steady state or just cold
  start? p11c0b.bat runs 256 --no-stop tokens; the census trend at tokens
  100-250 decides whether C-1 (produce+load a calibration profile) and C-2
  (decay/half-life) are the fix or whether replacement policy is broken.

P11-C1 profile A/B (p11c1.bat, 2026-12-20, 256 tok no-stop):
- Strata's STRP file HELPS: resident 13.3% -> 24.5% (63.7 -> 117.8 of 480/step),
  CPU 237.5 -> 191.8, median decode wall 80.6 -> 77.1 ms (+4.5% t/s),
  slots 1289 -> 1261 (different size classes taken first, still capacity-fill).
- STRATA FACTS (source read): expert-profile.bin is FIXED, built offline by
  tools/make_profile.py from --dump-routing traces; --serve-only
  --expert-profile-save writes learned adaptive counts. Not vocabulary based.
  Their own doc: make_profile says 94% predicted vs 69% measured at 5805 slots -
  the ranking is approximate even for them.
- STRATA BENCHMARK (their log): decode hit 35-45% VRAM + ~20% PCIe-served.
  Us with their profile: 24.5% + 35% = same GPU-served total, weaker first
  tier. Gap = calibration on OUR workload, not loader bugs.
- CHANGE: profile is now DEFAULT-ON. data/expert-profile.bin (their file,
  byte-identical) + moe_profile_load resolves FNX_EXPERT_PROFILE, else
  exe-dir ../ [../] data\expert-profile.bin, else cwd. Logs the path used.
- C-1b CLOSED WITHOUT CODE (owner, 2026-12-20): expert-profile.bin was shipped
  inside Strata's first commit - a fixed asset the author pre-generated with
  make_profile.py; nothing runs on the user PC produce it. expert_profile_save
  (learned file) is a separate opt-in Strata feature that was NEVER enabled
  here, so their 35-45% steady-state hits come from the RUNTIME adaptive tier
  over long serve sessions, not from any second profile. Decision: skip the
  learned/extra-profile layer entirely. The gap closer is C-2: tune our P3f
  runtime admission (interval/decay/admission rule) against the census line.

## P11-C C-2 MEASURED (2026-12-20, p11c2 A/B, fixed async binary)
- A/B (same session, 32-step decode): interval=1 vs 64:
  dense +0.8 (per-step scan), gap +3.8 (~10 swaps x 2 MB PCIe/step even
  async), moe -1.6, wall NET +3.3. Hit rate 25% -> 35.4% still rising.
- Swap budget NEVER binds: max 29 tries/tick of the 160 cap. 64 vs 160 is
  a no-op; the cost is tick COUNT x swap DMA, not the cap.
- moe time barely responds to hit rate because CPU-expert cost is dominated
  by thread-pool wake latency (known bottleneck), not queue volume.
- ASYNC FIX (commit 402ac87): tick used moe_down_upload (stream-sync per
  2 MB segment) = +5.6 ms/step before the fix. Now moe_down_upload_async
  on g_natS, stream-ordered, proven ids-identical both arms.
- OWNER DECISION: keep Strata machine values 1/160/0.97 as default even
  with the -3.3 ms/step cost; re-evaluate AFTER the thread-wake fix makes
  VRAM hits pay off (that fix is where the moe time actually lives).

## P11-C CLOSED (owner 2026-12-20) - remaining items -> OPEN ISSUES
P11-C cache-policy half met its gate (ids bit-neutral across all arms, hit
bar 35% reached, defaults = Strata machine values). CPU-tier half deferred:
OI-1. FEWROW_CPU: misses routed to <=R CPU rows, lowest-CRF first, and
      zero-slot CPU fallback (v8 §2c item "miss = decision, not stall").
OI-2. Replace static FNX_PCIE_F autotune with llamAmpere online cost fit
      (a+d*n_pcie vs g+g*n_pcie, minimize max, EWMA, >=8 samples, clamp
      [0.10,0.60]) (ARCH §9.1).
OI-3. Warm cpu_now re-probe (current cold probe assumes 10-12 GB/s).
OI-4. Pool default single-socket-core layout + main thread participates in
      pool tasks (FNX_CORE_PIN exists, default off/legacy).
OI-5. Thread-pool wake latency: moe time floors at ~35-40 ms in BOTH A/B
      arms regardless of hit rate. Revisit when P11-D doorbell lands; if
      still dominant after the graph, fix the pool itself.
OI-6. Batched gap-bridged DMA upload coalescing for swaps (address-run
      merge across planes; per-swap async is sufficient for now).

## P11-D step 1 CLOSED: device-arg rope (owner 2026-12-20, p11d A/B)
- rope_kernel/rope_kv_kernel take `long long pos_start` (first arg, first
  use of the pinned g_step device block via cudaGetSymbolAddress at startup;
  FNX_POS_DEV=0 = argument path, default = device path).
- rope_dev selftest: BIT-EXACT both layouts, all T in {1,4,16}, all pos
  branches. Gates: run A ids == run B ids == p10d2 baseline; 53-token
  verdict KL 0.071095 unchanged, top1 MATCH. Dense stays 19-20 ms/token
  (no perf claim - this is graph-readiness, not speed).
- NOTE: the "device-arg" plumbing pattern is reusable - a kernel arg baked
  at capture is free if the VALUE lives in device memory and the kernel
  reads it (g_step). This is what P10b graphs need for per-token positions.

## P11-D step 2 CLOSED: device-scalar QSA chain (owner 2026-12-20, p11d A/B)
- GATES (p11d 04:14, fresh exe 04:10): qsa_dev selftest BIT-EXACT PASS in
  both logs; run A prints the dev-scalar arm tag, run B (FNX_QSA_DEV=0)
  prints arg; greedy ids A == B == p10d2 baseline, character-identical.
- LESSON (owner 12-20): I handed off p11d.bat with a stale exe (built
  03:17, sources last written 03:44-03:51) - the first run proved nothing.
  build.md now requires build + mtime proof + marker-strings check in the
  SAME turn as any handoff; verify exe freshness before asking for a test.
- What: verbatim copies qsa_score_TM_dev (grid-stride over the FIXED
  buffer extent T*n_stride, row bounds from g_step.n_vis), qsa_tau_dev,
  qsa_pick_dev (same order, same reductions; only nv -> g_step.n_vis and
  the row stride stays a kernel arg >= n_vis). Entry qsa_score_pick_dev
  mirrors qsa_score_pick; forward.cpp prefers it when FNX_QSA_DEV != 0.
- Why graph-safe: capture bakes kernel ARGS and the GRID. Bounds that vary
  per token (c, n_vis) become device reads; the grid is sized for the
  fixed buffer extent; rows outside the live range write their padding
  (still exactly once, no re-ordering) so scores/indices stay bit-exact.
- Fail-closed: if g_step.n_vis != the entry's n_vis the entry refuses and
  the argument path runs unchanged. qsa_dev_selftest compares BOTH chains
  end-to-end (score bits, tau bits, pick indices) - BIT-EXACT required.
- Risk noted: no perf gain expected now (extra D2H already gone); the win
  is that the chain becomes capturable for P10b whole-step graphs.

## P11-D step 3 IN TESTING: fa2_decode DEVP (graph-safe decode attention args)
- fa2_decode_kernel/fa2_merge_kernel gained <NSFZ, DEVP> template arms:
  n_kv / split-count / pos read from g_step (same StepParams the rope/QSA
  chains already use); the partial-slot STRIDE and grid.z become the FIXED
  constant 24 (the ns cap every caller uses). Blocks with z >= g_step.nsplit
  return without writing partials; the merge loops only the real split count
  with the same stride. Bit-exact by construction: same work partitioning,
  only slot addressing differs (g_step.nsplit IS the runtime ns).
- Entry fa2_decode(..., bool dev_args): uploads g_step via step_upload() on
  every call (a graph replaces this with an in-graph mapped-copy node in the
  capture step); dev_args requires dev_kv (device KV window path only).
- fa2_dev_selftest(): DEVP vs argument path over the SAME device KV at
  n_kv 513/2562/8540 (both ns branches), BIT-EXACT required; runs at init,
  result gates fa2_dev_ready().
- forward.cpp: FNX_ATTN_DEV=0 falls back to the argument path; default uses
  it only when fa2_dev_ready(). First-success log now prints devargs=0/1.
- Files: src/cuda/gemv_quant.cu (kernels + entry + selftest), gemv_quant.cuh
  (dev_args param, fa2_dev_ready), src/core/forward.cpp (call-site gate).
- TEST: p11dattn.bat. run A default (expect "fa2 dev selftest ... BIT-EXACT
  PASS" and "device KV window live (..., devargs 1)"); run B FNX_ATTN_DEV=0.
  Gate: ids A == B == p11a/p10d2 baseline, character-identical.
  NOT YET RUN by owner.

## Owner rule (2026-12-21): NEVER put FNX_EXPERT_PROFILE= in test bats
The Strata expert-profile.bin is already integrated (default path search:
data\expert-profile.bin fallback in forward.cpp:1705-1708). Test scripts must
not set FNX_EXPERT_PROFILE at all; the default lookup applies.
- Owner rule (2026-12-21): do NOT pass --threads 11 in test commands; it is
  the code default now. Same for FNX_EXPERT_PROFILE (auto-loaded).

## P11-D step 3 CLOSED: fa2_decode DEVP (owner 2026-12-21, p11dattn A/B)
- GATES: fa2_dev selftest BIT-EXACT PASS in both logs; run A devargs=1,
  run B (FNX_ATTN_DEV=0) devargs=0; ids first-16 A == B == p11a baseline.
  Decode walls unchanged (83-94 ms) - expected: graph-readiness, not speed.
- Now ALL per-token scalars for rope, QSA chain, and FA decode live in
  g_step device memory with fixed grids/strides. The remaining P11-D items
  are the capture harness itself: verify.{h,cpp} + graph_step.cu boundary
  kernels (copy_i32_from_mapped / wait_flag_ge / doorbell) + per-width
  capture, per ARCH/plan P11-D file shape.

## P11-D step 4a (NEW): graph_step.cu boundary kernels + WDDM capture proof (awaiting owner test)
- New files (plan §2d file shape): `src/cuda/graph_step.cu/.cuh` -
  `wait_flag_ge` (1x1 spin node, __nanosleep backoff, system fence),
  `copy_i32_from_mapped` (grid-stride volatile reads, <=64x128 blocks),
  `doorbell_publish` (fence + seq++ to mapped pinned) - transcribed from
  Strata verify_kernels.cu / elementwise.cu. `src/core/host_graph_launch.hpp`
  = clone of Strata host_graph_launch.hpp (helper-thread cudaGraphLaunch +
  release-waits-on-early-return).
- `graph_step_selftest()` = the plan's "WDDM proof to clone"
  (host_graph_launch_test.cu): capture wait-node + 4096 tick nodes ->
  instantiate + cudaGraphUpload + launch threaded; prove the graph WAITS for
  host service (query()==NotReady), service drains it (count==4096), then
  early-return destructor releases flag and drains (#267 path, count==8192).
  Prints "graph step selftest: PASS (4097-node graph, ...)". FNX_GRAPH_STEP=0 skips.
- Call sites: apps/fnx_fwd/main.cpp startup (test harness) AND
  ultrallm/fnx_engine.cpp init (owner rule 2026-12-20: anything fnx_fwd
  gets must live in the product too - shared engine, both binaries).
- Flag protocol confirmed from Strata verify.cpp: window-local ring counter
  (reset 0 at :3084, host raises = cur_layer+1 at :3798), wait value baked
  at capture; host may run ahead within a window. Our next step uses the
  same protocol in the Verifier.
- GraphRegistry (graph_capture.*) exists and is unused so far; it already
  carries zero-node check + bounded wait_ms. Verifier will extend it.
- Build green (logs\build_p11d_graph.txt), gate strings present in both
  bin\fnx_fwd.exe and x64\Release\ultrallm.exe. Test: p11dgraph.bat
  (A default must PASS, B FNX_GRAPH_STEP=0 must print skipped, ids A==B).
- R1 FAIL (owner run): selftest test-2 checked `released` INSIDE the scope;
  release happens in the destructor. Fixed (check after scope), rebuilt.
  LESSON: re-audit the test's control flow against the original before
  handoff - wasted one owner test cycle (owner note 2026-12-21).

## P11-D step 4a CLOSED (owner run 2026-12-21, p11dgraph A/B)
- GATES: run A prints "graph step selftest: PASS (4097-node graph, in-graph
 host-flag wait, helper-thread launch, early-release drain)"; run B prints
 "skipped"; greedy ids A==B identical. WDDM graph proof holds on this box:
 capture -> instantiate -> cudaGraphUpload -> helper-thread launch, an in-graph
 wait_flag_ge node really stalls the graph, host service drains all 4097 nodes,
 and an early-returning launcher releases the GPU waits and still drains (#267).
- Next: Verifier record_step(1) per-layer pre/post split + doorbell handshake
 (verify.{h,cpp}); per-layer decode-loop audit first (fixed-pointer check).

## P11-D step 4b: capture-feasibility audit of the decode layer loop (static, 2026-12-21)
- Owner clarification recorded in MAIN_PLAN_v8 §2d: keep Strata's window shape
  exactly (doorbell family, per-layer pre/post split); "MoE on GPU" is served by
  P11-C hit-rate + P11-E device MMQ, NOT by a graph restructure.
- Existing pieces found (no new work needed to USE them in the graph):
  * device router exists: cuda::native_router_top10 (gemv_quant.cuh:94, P5a port).
  * attention decode is already graph-safe: FNX_ATTN_DEV device args pos/n_kv/split
    via g_step (forward.cpp:4729), default on, fa2_dev_selftest gates it.
  * fa2 grid ns=min(24,(n_kv+63)/64) is host-computed -> graph bakes the grid;
    V1: re-capture when ns bucket changes (<= every 64 tokens), documented.
- Insertion points in the layer loop (forward.cpp):
  * pre-segment = layer body start (3367 loop body) .. end of router logits D2H,
    before the eager MoE block (MoE region 4841-5645: router group GEMVs 4856-4924,
    shared expert 4925, resident-experts GPU 4983, PCIe miss tier 5025, GPU MoE
    T>1 5227, CPU phase B 5524, collect GPU batch 5646).
  * MoE region stays eager in V1 (host reads logits -> plans -> launches),
    exactly Strata's host-served window; doorbell (mapped-pinned plan publish,
    no D2H+sync) is step 4c.
  * post-segment = after "collect the GPU batch" .. hc_combine (5805) .. end of
    layer. NOTE: hc_combine is a HOST function on host vectors at 5805; the post
    "graph" may be empty for many layers until dev HC path is used - fine,
    zero-node captures are hard errors, so skip graphing empty segments.
- Capture-illegal calls in the layer range: exactly ONE cudaStreamSynchronize in
  forward.cpp (3900, ssm output D2H) - becomes the pre/post boundary itself, no
  change needed. The real blockers are the TERMINAL cudaStreamSynchronize calls
  inside gemv_quant.cu wrappers (723, 997, 1527, 1815, 2699, 3105, 3161...):
  add a capture-safe variant - skip the final sync iff the launching stream is
  in thread-local capture (cudaStreamIsCapturing); eager behaviour untouched.
- Next slice 4c: verify.{h,cpp} skeleton + capture guards + per-layer pre-graph
  for T=1 decode; gate: graph ids == eager ids bit-exact, then measure wall.

---
## P11-D concrete plan (2026-12-21, survives compaction)
Feasibility audit result (details in MAIN_PLAN_v8.md §2d "Feasibility audit"):
the layer body is host-cursor but everything crosses through PINNED staging, so
captured graphs CAN span wrapper boundaries. Only two things block a whole-layer
capture: (a) host elementwise epilogues between device chains (hc_combine at
forward.cpp:4831 and :5805 - plain host adds), (b) terminal cudaStreamSync
hides inside gemv_quant.cu wrappers (723, 997, 1527, 1815, 2699, 3105).
Device chains (rope/gdn/qsa/hc-mix) are default-on; chains already self-graph.

Slice order (strict, one commit + one test round each):
- D1: `hc_combine_dev` kernel in graph_step.cu (float-identical formula to
  host hc_combine at forward.cpp ~517: w=2*sig(inj[h]/hc), res[h*E+i]+=blk[i]*w;
  host sig = 1/(1+expf(-x)), fp32). Startup selftest bit-exact vs host
  reference on random patterns. Wire at 4831+5805 behind FNX_GRAPH_HC
  (default 0). BEFORE wiring, check each site's next consumer is the native
  hc_mix chain (dispatch ~forward.cpp:2973) so async order is stream-safe;
  if a site's consumer can be host code, leave that site host-side.
  Test A: FNX_GRAPH_HC=1 -> ids == p11a baseline; B: default -> untouched.
- D2: capture guard `sync_or_capture(stream)` in graph_step.cu; replace the
  terminal syncs in the dense-chain wrapper finish paths (list above).
  Eager-identical when not capturing (calls the same sync); no A/B arm needed,
  but run B == baseline as usual hygiene.
- D3: src/core/verify.{h,cpp} (Strata Verifier counterpart): per-layer exec
  cache; pre-graph = layer body start (3367) .. before MoE block (4841,
  i.e. after hc_mix publishes cur); MoE+router eager (Strata window shape);
  capture on token 1 per layer, replay tokens 2+; zero-node capture = skip.
  FNX_GRAPH_DECODE default 0 until gates green. Gate: long ids bit-exact ==
  p11a baseline + 53-token verdict top1 1596 + KL 0.070191; then wall A/B.
- After D3 green: doorbell replaces the one remaining per-layer sync boundary;
  then verify-width families for P11-F.
Rules re-asserted: no new engine runs by me; one change -> commit -> owner test;
copy-not-modify for kernels only when behavior changes; bat = env+exe only.

## P11-D D1 result (2026-12-21) - device hc_combine node + blocker inventory
DONE this commit:
- graph_step.cu: `hc_combine_dev` kernel (exact host float expression of the
  layer-loop merge at forward.cpp:4831/:5805), + 3-leg selftest wired into
  fnx_fwd startup behind FNX_GRAPH_STEP: (1) formula vs host MSVC reference
  <=4 ulp on device buffers, (2) same through mapped pinned host memory,
  (3) BeginCapture->instantiate->launch round-trip proves it records as a
  graph node. Prints "hc combine selftest: PASS (max ulp N)". NOT called by
  the layer loop (no behavior change; default run bit-identical to p11a).
- Finding (changes the P11-D order, v8 2d addendum corrected):
  * Act/res buffers are PAGEABLE host memory - act_pinned_wanted DEFAULT OFF
    (forward.cpp:2622, corrupt-generation bisect from 2026-11-26). No UVA
    node over them; pageable memcpy cannot be a graph node.
  * Consequence: the whole-layer graph needs the residual chain
    DEVICE-RESIDENT first (res/cur/blk/inj on permanent device scratch,
    native_* chains take device in/out, no land/H2D-per-call). That is the
    next slice (D2), and it removes ~2.6 MB/token PCIe traffic on its own.
  - hc_dev/native_hc_mix (forward.cpp:2758) and native_hc_mix_T (T>1) exist
    and are DEFAULT ON; they self-graph internally and nest-safe via
    cudaStreamIsCapturing (gemv_quant.cu:6526 pattern).
Build: green (exit=0), bin/fnx_fwd.exe 06:19 > sources; marker "hc combine
selftest" present in bin/fnx_fwd.exe. ultrallm.exe relinked (no call site -
selftest lives in fnx_fwd only, same gate as graph_step_selftest).
Next (P11-D D2): device-resident res/cur scratch for T=1 decode; re-wire
native_* in/out to device pointers; then the pre-graph boundary at 4841 and
the hc_combine kernels go in together (ids-bit-exact gate).

### ktest tool + selftest fixes (2026-12-21, p11d1 follow-up)
p11d1 showed "hc combine selftest: FAIL (max ulp 1584)". Diagnosis: the
kernel is correct; the METRIC was wrong - ulp of the SUM is meaningless
where the test pattern lets res cancel blk*w, and -use_fast_math puts
~1e-6 on w (measured, below). Selftest leg 1 now bounds the error on the
PRODUCT: max|got-want|/(1+|blk|) <= 1e-5. Legs 2/3 = bit-identical
(mapped-pinned, and after capture->instantiate->replay).
Real bug found and fixed: gs_run_selftest() printed PASS but ended with
`return false` (success never reached the latch; engine callers ignore the
return, so it was latent). `pass` hoisted to function scope, returned.
New app (user suggestion): apps/ktest = fnx_ktest.vcxproj in fnx.sln,
bin\ktest.exe. Links fnx_core and runs the ENGINE's selftest functions
(no model, no engine boot - safe to run, unlike fnx_fwd/ultrallm).
Also probe.cu measures what FastMath actually costs for our elementwise:
  fastmath probe (sm_86, project flags): max|w-ref| proj=1.023e-06
  __expf=1.023e-06 __fdividef=1.023e-06 | max rel(|x|<=20) = 2.281e-06
  -> with -use_fast_math, plain expf and __expf compile IDENTICAL; no
  accuracy is available from explicit intrinsics, none is lost either.
Current measured hc combine vs host formula: max abs 1.53e-05, rel 3.99e-07.
Build+run loop without touching the engine:
  MSBuild fnx.sln ... && bin\ktest.exe   (exit code = failed count)

# P11-D D2 PLAN - device-resident residual chain for T=1 decode (concrete)
Evidence (two scout maps, 2026-12-21):
- ONE layer loop: forward_run (forward.cpp:3102), loop :3367-5818. :4831/:5805
  are hc_attn/hc_ffn combines of the SAME layer. T=1 decode is this loop.
- Per decode token per layer: ~4 H2D + 5 D2H + 5 stream syncs. The hc_mix
  islands (native_hc_mix, cu:6441+) H2D the 40 KB res row twice per layer and
  D2H cur/inj back; GDN re-uploads cur at :3548; ssm-out D2Hs at :3898.
- Already device: native_gemv_group_dev (cuh:186), native_gemm_t_dev, GDN
  device chain (gdn_dev_*), hc_combine_dev (graph_step), boundary nodes,
  HostGraphLaunch. Orphan device residual mirror d_cur_* (cu:3302, reserved
  pre-pin cu:10656, NO consumer) - the pattern to promote, not duplicate.
- Strata (StrataRef map): one bump cudaMalloc arena (verify.cpp:1078-1123),
  residual in-place via fused_gr (R_out==R, :1602), host crossings ONLY
  through mapped-pinned + doorbell/wait_flag kernels; graph-safe because
  addresses are permanent.

D2 slice (gated FNX_RES_DEV, default ON after parity gate):
1. gemv_quant: permanent chain buffers reserved pre-pin in reserve_workspaces
   (fixed size, NOT in release_grown_workspaces - hd_ensure pattern cu:10565):
   res_d[10240], cur_d[2560], blk_d[2560], inj_d[8] floats + pinned mirrors
   cur_p, blk_p. ~60 KB device + 20 KB pinned. T=1 only; prefill/verify
   untouched (T>1 keeps the host path).
2. native_hc_mix_dev: same HcDevG graph machinery, but boundary edges become
   D2D: read res_d directly (kills the 2x40 KB H2D per layer), write cur_d,
   inj_d, plus one D2H edge cur_d->cur_p for host consumers (router/experts
   keep reading host). Graph keyed separately ("dev" suffix) since edges bake.
3. forward.cpp sites (T==1 decode only):
   - seed: after res.alloc/embed fill at :3283, upload res once per token.
   - :3478/:4836 -> native_hc_mix_dev (cur_p mirror feeds existing host reads;
     keep the one sync before host consumers - doorbell removes it in D3).
   - GDN :3548 H2D removed: native_gemv_group_dev reads cur_d directly.
   - ssm-out :3893 y = blk_d directly (no :3898 D2H).
   - :4831/:5805 -> cuda::hc_combine_dev(res_d, blk_d, inj_d).
   - QSA 12 layers keep host ao/attn path; their blk Act gets one H2D edge
     (unchanged bytes; device-resident producer comes with the graph).
   - end: one D2H res_d -> Act before output_hc/head (:6148). Per token
     instead of per layer.
4. Numerics: hc_combine_dev w uses device fast-math sigmoid (measured rel
   2.3e-6 vs MSVC); gate = long ids + KL band like P11-A (0.071095 was the
   drift reference), NOT bit-exact. FNX_RES_DEV=0 arm = exact old path.
Value: removes ~90 KB/token/layer of PCIe + most per-layer syncs; it is the
hard prerequisite for whole-step capture (D3 = graph record/replay).
Test bat: p11d2.bat run A (FNX_RES_DEV=1 default) vs run B (0, must equal
p11a baseline byte-exact).

# P11-D D2 - AS BUILT (2026-12-20, build green, awaiting p11d2 run)
- One production combine kernel: graph_step.cu's hc_combine_dev (D1, self-
  tested). My first cut duplicated it in gemv_quant.cu - removed; the chain
  only supplies device buffers. forward.cpp calls it with native_stream().
- Chain graph rides the hd graph machinery (hd_ensure/g_hd*), keyed
  "mixA_dev"/"mixF_dev" when the chain is active - same boundary nodes, one
  D2D (rc->hdR) in, one D2D (cur->rc) out, one D2H edge cur->host.
  host-mix variant keeps the old keys, never sees the chain.
- rc_res_upload runs after PLE islan + act emb (res final at that point);
  combine after MoE (and after attention QSA block, line ~4874) uploads
  host blk+inj then combines on-device; D2H only at head (line ~6222) and
  before any host read path (logprob/dump arms force the flush).
- Fallback ladder: chain graph refuses -> host mix + host combine, res stays
  host-authoritative; combine launch fails -> rc_res_download flush, resdev
  flips false mid-token (rare). GDN dx keeps xn host source (its device GEMV
  path unchanged) - the GDN xk/rc_cur device feed is the D3 step.
- Gates (p11d2.bat): A default - log must show "fwd: D2 device residual
  chain active (T=1)", no "rc:" errors, decode wall/dense down, ids within
  near-tie tolerance of p11a baseline; B arm FNX_RES_DEV=0 - byte-identical
  ids to p11a baseline. Run A/B + 53-tok, all with --ids-file long prompt.
- NOT expected: bit-exactness. Same float ops, but D2 removes 2 per-layer
  D2H+H2D of res (40 KB/layer/token) and their syncs on the decode path.

## P11-D D2 run verdict (2026-12-20, logs/p11d2_{a,53,b}.txt)
- "D2 device residual chain active (T=1)" exactly once; zero rc: errors,
  zero fallback lines in run A.
- ids GATE: 3416-token greedy-16 A == B == p11a baseline (bit-identical
  ids despite ulp-different device combine - no near-tie crossed in 16
  steps). 53-token run A: top1 1596, normal continuation; no older 53-id
  baseline exists to diff, top1 gate only.
- Timing (same-session A/B, n=16 steady-state decode steps):
  dense 21.6 -> 18.7 ms, sum 66.7 -> 63.2 ms (-3.5); wall 83.9 -> 84.9
  (flat, within noise); gap 17.2 -> 21.7 (+4.5). The removed D2H/H2D was
  NOT on the critical path - it overlaps; wall gain comes only when the
  whole-step graph removes the sync structure (D3) and P11-C fixes MoE.
- Verdict: commit as structural prerequisite. Per P10 rule, this is a
  sub-timer change, not a throughput change; D3 cannot exist without it.

## P11-D step 4 verdict (QSA device-scalar chain, logs/p11d_a.txt logs/p11d_b.txt)
- qsa_dev selftest BIT-EXACT PASS both runs; "DEV-SCALAR arm active" only
  in run A (gate respected); zero ERROR lines; ids A == B == p10d2 gold.
- The one "qsa score: GPU path failed, CPU" line at pos_start=2048 exists
  identically in the p11a baseline (pre-existing, same count 1/1/1). NOT a
  regression from this change.
- Perf: decode A == B (the chain is plumbing for D3 capture, no win alone).
  Decode wall 94->82 ms/tk vs p11a appears in BOTH arms and is entirely in
  the moe column (51->38) = MoE cache-hit session variance, not this change.
- VERDICT: commit as structural prerequisite (graph-capturable QSA chain).

## P11-D remaining-item status audit (user asked: Doorbell / T=1 self-commit /
##   Overlap / Capture discipline)
- Doorbell: kernels existed (bare seq++), no payload block, no host spin,
  not tested. NOW BUILT as D3a (below).
- T=1 windows SELF-COMMIT: already satisfied for GDN - device state is
  advanced in place by the device chain (gemv_quant.cu:1240 "State is
  DEVICE-AUTHORITATIVE"), no commit step needed; Verifier must keep that.
- Overlap inside graph (shared-expert side stream, event fork/join): NOT
  built. Strata gates it ON by default but it is an after-single-group
  candidate; do not start before Verifier replays green.
- Capture discipline: WDDM proof DONE (D1-era: graph_step_selftest =
  cloned host_graph_launch_test, 4097 nodes + in-graph flag wait + helper-
  thread launch; PASS in ktest + engine gate). graph_capture.cpp record()
  checks GetLastError BEFORE EndCapture + zero-node hard error. Missing:
  GraphUpload+evict-retry on the GraphRegistry path (production graphs all
  upload themselves e.g. g_rtEx) - low priority, registry path unused.
- g_step input path exists: step_upload() = pinned memcpy + async
  cudaMemcpyToSymbol(g_step) -> capturable, re-read every replay (the
  "inputs cross as kernels, never as args" contract; copy_i32_from_mapped
  and wait_flag_ge exist in graph_step.cu, used only by the selftest).

## P11-D D3 slices (final order; user approved splitting P11-D finer)
- D3a (THIS commit, built + ktest-green, NOT wired): mapped-pinned
  doorbell in graph_step.cu: Doorbell block (seq + ids + weights, 64B
  apart), doorbell_publish_ids (one warp copies payload, fence.sys, seq++
  - capture-safe graph node), doorbell_wait (host spin, ~2 ms
  cudaStreamQuery poke per Strata NOTE 1, bounded timeout), doorbell_free.
  doorbell_selftest: capture+instantiate+3 replays, host spin sees every
  payload, bounded-timeout probe (20 ms, fails as expected). Wired into
  ktest (ktest exit code) and fnx_fwd startup gate ("doorbell selftest:
  PASS"). No production call site yet.
- D3b: src/core/verify.{h,cpp} Verifier per earlier plan (per-layer pre-
  graph = layer body .. before MoE block; MoE+router eager; capture on
  token 1, replay 2+; FNX_GRAPH_DECODE default 0; gate ids bit-exact ==
  p11a baseline + 53-tok KL 0.070191, then A/B wall).
- D3c: doorbell wiring: router publishes plan rows (ids/weights) into the
  mapped block instead of D2H+streamSync (the existing rt graph body gains
  one publish node); host plans MoE from the mapped mirror. Removes 48
  D2H+sync round-trips/token. Only after D3b green.

## P11-D D3a build evidence
- MSBuild exit=0; bin/fnx_fwd.exe + bin/ktest.exe newer than sources;
- bin\ktest.exe: "doorbell selftest: PASS", ktest: PASS (0 failed).
Test bat: p11d3.bat - one engine run, gate = startup shows all three
selftest PASS lines and ids == p10d2 gold (pure no-regression gate; the
doorbell itself is not on any data path yet).

## P11-D D3a engine run CONFIRMED (2026-12-20, logs/p11d3_a.txt)
- All three startup proofs PASS in-engine: graph step / hc combine /
  "doorbell selftest: PASS". qsa_dev + all older selftests PASS.
- 0 ERROR lines; greedy ids == p10d2 gold exactly. D3a closed.

## P11-D D3b-1: deferred GDN chain replay (built 2026-12-20)
From the DecodeFlowInv flow map: each GDN layer pays TWO host round-
trips - chain graph sync + o harvest, then the ssm blk D2H sync. The
o-harvest is dead weight on the device path: the only real consumer of
the chain output is the ssm GEMV, which reads gdn_dev_o() on DEVICE,
same stream g_natS. D3b-1 removes the first round-trip; the blk sync
stays (the MoE host path needs blk).

Change:
- gemv_quant.cu: pin_in/pin_out gain one slot per gidx ([maxT ..
  maxT+n); the T>1 shared area [0..maxT) is untouched and stays
  synchronous). gdn_chain_enqueue bakes those per-layer slots.
  native_gdn_chain gains a defer arg: launch the graph and return
  immediately (the in-graph D2H into the layer's slot stays, so the
  slot always holds a valid o). native_gdn_chain_harvest(gidx,o) =
  one sync + pull, used ONLY by fallbacks.
- forward.cpp: call site passes gdn_chain_deferred() (default ON;
  FNX_GDN_SYNC=1 restores the old per-layer sync); every host-o
  fallback harvests before using o.
Safety: everything (chain graphs, ssm GEMV, blk D2H, release) runs on
g_natS - stream order serializes chain_N -> ssm_N -> chain_N+1. Slots
are written by the host right before their own launch and drained by
the blk D2H sync in the same iteration, so no slot is ever rewritten
while its graph is in flight. gdn_dev_release already syncs g_natS.

Build evidence: MSBuild exit=0; fnx_fwd/ktest exes newer than sources;
marker "gdn chain harvest failed" in exe; ktest: PASS (0 failed).
Test bat: p11d3b.bat (A = defaults, B = FNX_GDN_SYNC=1). Gates:
  1. A ids == B ids == p10d2 gold (1596 1144 4087 ... 760 17593);
  2. B timings ~= p11d3_a (OFF arm inert): dense 17-18, gdn 4.4-4.7,
     decode wall 80-90 per chunk;
  3. A vs that baseline: removes 36 host round-trips/token - watch
     decode wall + gap; expect a few ms/token, not more at this step.

## P11-D D3b-1 engine run CONFIRMED (2026-12-20, logs/p11d3b_a/b.txt)
- ids A == B == p10d2 gold; 0 ERROR; 3 startup selftests PASS. D3b-1 closed.
- Subtimer shift worked as designed: gdn 4.7 -> 1.0 ms (the sync left the
  gdn timer), B arm (FNX_GDN_SYNC=1) == p11d3_a baseline (off arm inert).
- HONEST RESULT: wall is UNCHANGED (~80-82 ms/chunk both arms; gap grew
  19->25 ms because the wait moved from the gdn timer into gap, not into
  overlap). Why: after the ssm blk D2H the host MUST wait anyway (MoE host
  path reads blk), and the next layer's GG/BE dots need the mix mirror -
  the dependency chain GG/BE(N) -> chain(N) -> ssm(N) -> blk-sync is
  strict, so removing the chain sync moves latency, it cannot hide it.
  This is the proven prerequisite for D3b-2 (pre-graph per layer): only a
  captured graph removes the per-layer submit/launch overhead as a unit.
- Keep D3b-1 merged: fewer host ops, per-layer slots are what the pre-
  graph and the doorbell both need.

## P11-D D3b-2 plan (CONCRETE, 2026-12-20): attn-body graph per GDN layer
Read of the real decode path (forward.cpp 3528-3990, 4893-4905):
per GDN layer today = mix graph(+mirror sync) -> host GG/BE dots ->
qkv/gate gemv_group_dev (submitted BEFORE the dots, overlaps CPU) ->
chain graph launch -> ssm gemv_group_dev -> blk D2H + FULL STREAM SYNC
-> rc_blk_upload + rc_inj_upload + hc_combine_dev -> FFN mix -> MoE.
KEY FACT: on the resdev+mixA_chain path the host blk copy is DEAD -
host blk is only re-uploaded to rc_blk_dev for the combine. The D2H
36x40 KB + the 36 stream syncs exist only because the combine inputs
were host-produced. With resdev they are not.
D3b-2 (one graph, per gidx, "attn body"):
  [chain body (unchanged nodes, reads pinned gg/be + device qkv/z from
   the already-submitted gemv group) + ssm gemv_group_dev (slot baked)
   + D2D gdn_dev_z -> rc_blk_dev + hc_combine_dev(res,blk,inj)]
captured once per layer on g_natS; launched right after the host
GG/BE dots write pinned ab. qkv/gate group stays a separate submit
BEFORE the dots (keeps the CPU-dot/GPU overlap - P4d design).
Result per layer: 5 submits + 1 sync -> 1 submit + 0 sync. The next
sync is the FFN-mix mirror sync (MoE needs host cur) - unchanged.
Arm gate: T==1 && gdn_dev && resdev && mixA_chain && ssm tensor
resolvable; any miss -> the exact today-path (flag attnBodyDone=false
also skips the dead blk D2H, rc_blk_upload, and combine when done).
Gates: FNX_GDN_PRE=0 must be BIT-EXACT == p11d3b_b; ON ids == same.
Fallback inside: graph refuse -> chain path as today.
Expected: -36 stream syncs, -4 submits x36, -36x40 KB dead D2H/token.
Budget at stake: the 19-25 ms gap. QSA layers + MoE unchanged (next).

## Log: D3b-2 whole-GDN-layer graph — BUILT, handed to the owner 2026-12-20 20:40

:::steps
- ✓ `gemv_quant.cu`: `gdn_chain_body()` (chain ops minus the o D2H; the
  chain path itself untouched) + `native_gdn_body()`: per-layer graph =
  chain body + ssm_out GEMV (device out straight into the rc blk buffer,
  no z D2D needed) + hc_combine into the device residual. Keyed by layer;
  refuses on any pointer/value change or API error; first call syncs,
  captures, instantiates, uploads — later tokens only write the pin
  inputs (320 B H2D) and launch.
- ✓ `forward.cpp` `attnBody` flag: arm needs T==1 + resdev + mixA_chain +
  ssm_out resolvable at (inner,E). When set, host skips the ssm GEMV, the
  blk D2H + full-stream sync, the rc uploads, and the combine.
- ✓ Kill-switch `FNX_GDN_BODY=0` restores the exact pre-D3b-2 path.
- ✓ build.md command, full `fnx.sln`: exit=0, only the pre-existing
  C4018/LNK4020 warnings; `bin/fnx_fwd.exe` (20:37) newer than the last
  source write (20:35); marker "whole-body graph" grep-able in the exe;
  `bin/ktest.exe` exit=0 — all selftests PASS (hc combine, graph step).
- ○ Not run on the model (agents.md: the owner runs the engine bats).
:::

What to look for in the run: `graph: GDN layer N whole-body graph, X nodes`
for all 36 GDN layers; the `decode.sample phase=gdn` `sync` sub-entry gone
(-19..-25 ms/token, up to ~+3 t/s); `p11d` ids vs gold UNCHANGED.
:::warning
Self-warming design: if the ssm R-config isn't in the table at capture
time the group GEMV refuses inside capture -> that layer falls back for
ONE token and arms the next. If a layer NEVER prints the marker, send
the log instead of fighting it.
:::
NEXT after owner verification: measure, commit, then the D3b verdict
decides P10a.

### p11d3 run A result (2026-12-20 20:40) + fix

Arming: `graph: GDN layer N whole-body graph` x36 ✓. Timing: gap
24.6 -> 18.4/18.7 ms, gdn 1.0 -> 0.8, wall 82-87 -> 78-82 (noisy, one
sample each; dense attribution moved 17.1 -> 21.7 - the old ssm-GEMV
submit + D2H + sync was counted there). Not a throughput conclusion yet.

**Ids FAIL at step 9**: ours `... 2570 2640 25 328 9333 ...` vs gold
`... 2570 3766 11173 13753 ...` (p11d3b ran == gold, confirmed both
arms). Root cause: the step path's combine always got the HOST inj via
`rc_inj_upload`; the mix chain ALSO writes `g_rcInj` with its own
device-computed inj (gemv_quant.cu:6454) and the upload overwrote it.
The body graph dropped the upload -> combine used the device inj ->
values differ -> greedy tie broke at step 9. Lesson: **the mix chain's
device inj is NOT bit-equal to the host inj; every consumer that used
the uploaded host copy must keep it.**
Fix attempt 1 (20:46): h_inj param + host->g_rcInj H2D before the
launch. Re-run 20:48: ids STILL diverged (same tokens) — the inj
theory was wrong/unproven. TRUE root cause, found by DIFFING
gdn_chain_body against the real gdn_chain_enqueue: the hand-copied
body DROPPED the two native_gdn_l2(dq/dk) normalize nodes — the
graph ran the recurrence on UN-normalized q/k. Fixed 20:52 (l2 calls
restored; the h_inj upload kept regardless — it is exactly what the
step-path combine consumes). Build green, exe 20:52 > src 20:51.
LESSON: never hand-copy a kernel sequence from memory — diff against
the original; a graph with a missing node is silent.
NEXT: re-run p11d3; ids must equal p11d3b/gold, then measure.

p11d3.bat rewritten as a self-verifying A/B gate (20:55): run A graph
ON, run B FNX_GDN_BODY=0, then prints the capture-marker count (want
36), both ids lines, and `fc /L` of ids A vs B (want: no differences).
One bat, one verdict, no manual comparison.

## D3b-2 measurement system (2026-12-21, per owner: "measurements were made
## for the pre-graph system; make them reliable")
VERDICT on the old instrumentation: the dense/moe/gdn step windows are host
stopwatches; with graphs their syncs absorb other phases' queued GPU work,
so per-phase deltas after the body graph are NOT attributable (the apparent
"dense +9 ms" in the first A/B run is exactly this artifact). Reliable now:
1. Host launch API cost - std::chrono around cudaGraphLaunch for both chain
   and body graphs (g_gd_launch_ns / g_gd_body_launch_ns).
2. Device time per graph - cudaEventRecord pair around each launch on
   g_natS, read back with cudaEventQuery (never a sync). Same pair around
   the native_gemv_group_dev kernel batch. This matches NVIDIA's own
   cudaGraphPerfScaling sample method (launch API time + event-pair device
   time); events also expose any in-launch graph upload cost, which is the
   WDDM failure mode to watch for.
Sampling: 1-in-8 calls (counter%288<36), printed every 1152 calls:
  "  gdn chain: N replays, M graphs, launch us=..., gpu us=..."
  "  gdn body: N replays, launch us=..., gpu us=..."
  "  gemv dev: N calls, gpu us=..."
Cross-arm identity to check: body-gpu ~= chain-gpu + ssm-part of gemv-gpu.
If body's gpu-us exceeds that, the GPU really is slower in-graph (WDDM
re-upload/preemption), not the host. p11d3.bat now prints both arms' timers.
BUILD NOTE: first builds today omitted -p:Configuration=Release -> mixed
Debug/Release objects in fnx_core.lib (LNK2038) and ultrallm include errors
(its include dirs exist only in the Release item group; ultrallm.exe output
is x64\Release\ultrallm.exe, that is normal - ultrallm.bat uses it). Fixed
with a full -t:Rebuild -p:Configuration=Release; rule pinned in build.md.

## D3b-2 CLOSED + D3c measured (p11d3 runs 22:09/22:10, 2026-12-21)
GATE: 36 body captures, ids A == B == every prior run (1596 1144 4087 ... 17593),
fc clean. VERDICT: accepted, body graph default ON; FNX_GDN_BODY=0 stays as hatch.

BUILD INCIDENT (recurring, pinned here): two "BUILD_DONE"s were `MSBuild.exe:
command not found` (exit 127) swallowed by the grep pipe - no PATH in this
shell. Always use the full VS18 path from build.md and ls/strings-prove the
exe. The 21:49 A/B run used the 21:28 exe; its log has no chain-replay line
while the 22:02 exe prints it - binary state ambiguous, behavior settled by
the diag anyway (see below), no perf consequence.

CHAIN REPLAY MYSTERY CLOSED: "gdn chain diag: ent=576 ok=575 refus[all 0]" -
the chain arm replays its graph for every GDN layer of every token, zero
refusals; the earlier silence was the print sitting after `if (defer) return
true;` (fixed 21:2x) plus possibly the stale-binary issue. Diag stays in
source (marked temporary) until P10a.0 completes.

WALL TRUTH (16 decode steps, ~8.5K ctx, last 14 steps averaged):
  A body-graph ON:  wall 80.6 ms avg (76.0-87.8) = 12.4 t/s
  B chain+step:     wall 80.5 ms avg (75.9-92.7) = 12.4 t/s
  body: host 19.6 us launch, GPU 11.3 us/layer; gemv dev = qkv/gate only
        (576 = 36x16) -> ssm_out + combine inside the graph, confirmed.
  chain: host 27.9 us, GPU 7.0 us/layer + step ssm groups (1152 calls).
dense(+3.7)/gap(-3.4) window mirror = the KNOWN attribution artifact; do not
read phase deltas across arms. Only wall and per-graph launch/gpu are real.

WHY NEUTRAL: chain graphs already removed the GDN host cost in both arms.
One less submit per layer is worth <1 ms/step here. D3b-2's value is as the
P10a building block: one launch per GDN layer, chain+ssm+combine device-
resident, no host in between. KEPT for that, not for this number.

D3c (pinned inj staging, 32B/layer): stays - removes a WDDM pageable-copy
stall class; A's body gpu event no longer shows inflated gaps (11.3 us/layer
is plausible chain+ssm+combine time). qkv/gate bake-into-body DELAYED: the
step-path CPU alpha/beta dot runs between the qkv GEMV and the body launch;
baking would serialize the GEMV behind that CPU work. Needs the dot device-
side first (same prerequisite as P10a.2/P10a.4).

REMAINING DECODE WALL (~80 ms/token): moe window ~32-50 (avg ~37), dense
18-22, gap 19-22 (OUTSIDE the layer loop, unattributed), head 1.6, gdn host
1.1. New concrete finding: hc mix graph = 84 launches/step x 28.7 us =
2.4 ms/step in cudaGraphLaunch host calls ALONE.
NEXT per plan SS5b: P10a.0 gap attribution (0.2 d) - instrument the 19-22 ms
outside the windows (moe worker wake/join, sync points, Act flush) before
any whole-step capture. Owner approval required before that build.

## AUTHORITY CORRECTION (2026-12-21, owner)
docs/MAIN_PLAN_v8.md + docs/ARCHITECTURE_ANALYSIS.md (sections 5-10) are the
ONLY authoritative plan/evidence sources. docs/P10_plan.md is OBSOLETE - the
"P10a/P10b/P10c/P10d/P6d" items DO NOT EXIST any more. All work, naming and
planning follows v8 from here on. (Earlier "P10x is next" proposals in this
session were hallucinated from the obsolete file - withdrawn.)

## D3c DOORBELL WIRING - design locked (2026-12-21, before code)
Goal (v8 2d, last P11-D sync item): replace the per-layer `cudaStreamSynchronize`
that follows the mix-graph and router-graph D2H mirrors with the mapped-pinned
doorbell (spin + ~2 ms `cudaStreamQuery` poke, Strata graph.hpp NOTE 1).
No numeric change: ids must stay bit-exact vs the p11d3 baseline.

ALL PRIMITIVES EXIST (graph_step.cuh/.cu, D3a): `Doorbell` struct,
`doorbell_init/free`, `doorbell_publish(volatile uint32_t* seq, stream)` node,
`doorbell_wait(db, want, poke_stream, timeout_ms)`. Wiring only.

### Sites (verified anchors, gemv_quant.cu line numbers of current file)
1. hc mix chain graphs (`native_hc_mix_impl`, key "<pfx>#rc", built at ~6473):
   - `hd_enqueue` (~6450-6472): after the last chain edge
     (`cudaMemcpyAsync(g_rcInj, g_hdY+lr, D2D)`) add
     `if (G.db) doorbell_publish(G.db->d_seq, g_natS);`.
     hd_enqueue is used by BOTH capture and eager-enqueue arms -> protocol
     identical in both. No graph-identity key change needed IF the graph is
     only ever replayed by a caller that knows db (chain key guarantees it;
     non-chain graphs never get a publish node).
   - replay tail (~6574): `if (G.db) { uint32_t want = *G.db->h_seq + 1;
     <launch>; doorbell_wait(G.db, want, g_natS, 500); if timeout ->
     cudaStreamSynchronize fallback + count }` else the existing streamSync.
     Then unchanged `memcpy(out/inj, g_hdHy, ...)`.
   - `want` exactness: one db per site, host strictly alternates
     wait->launch per site, so before any launch `*h_seq` == published count.
     Prefill uses non-chain graphs (no publish) -> seq untouched -> safe when
     decode resumes. Fallback to non-chain mid-run (resdev off) -> host stops
     waiting, seq just stops advancing. Consistent.
   - site choice: key suffix "hc_attn" -> g_db_mixA, "hc_ffn" -> g_db_mixF
     (forward.cpp passes pfx = L_name(L,"hc_attn"/"hc_ffn"), forward.cpp:3533,
     4939; same match the code already does at forward.cpp:893). Store
     `Doorbell* db` in HcDevG at creation; identity check must compare
     `G.db == wanted(key,chain)` so a re-keyed graph can never replay without
     its publish consumer.
2. router graph (rt, ~11181-11300): capture region records the two D2H
   memcpyAsync into g_rtHy (~11212-13); add publish node after them (gate on
   db ok at capture; FNX_DB latched once at startup -> one g_rtEx, stable).
   Replay (~11281-88): same want/wait/fallback replacement, then unchanged
   memcpy(h_ids/h_weights). The FNX_RT_PROBE block's extra launches advance
   seq; the real call recomputes `want` from current `*h_seq` AFTER the probe
   (code order already does that) -> safe.

### Init / lifecycle
- `cudaHostAlloc(...cudaHostAllocMapped...)` x3 (64 B each) MUST happen in
  `reserve_workspaces` next to `rc_ensure()` (~line 10994), BEFORE arena
  cudaHostRegister pinning (rule: no cudaMalloc after pinning).
  On any failure -> db inactive, old sync path (fail-closed).
- Env: `FNX_DB` default ON; =0 -> no publish nodes recorded, host keeps
  streamSync. Read once (latched), like other graph switches.
- Diagnostics: extend the existing per-1536 stats lines ("hc graph:",
  "rt graph:") with `db: waits= pokes= max_spin_us= timeouts=` per site.

### Ordering note (NOT in this slice)
Reordering so the qkv group launch rides between mix-launch and wait
(device-input groups make it legal) is deferred to the Verifier step
(v8: record_step window, one launch). D3c keeps current submit order; the
ab-dot still overlaps the qkv GEMV exactly as today.

### Gates (p11d3.bat + small bat additions, no PS in bats)
- ids A (defaults, db ON) == ids B (FNX_DB=0) == p11d3 baseline, `fc` clean.
- no "db timeout" lines in run A.
- wall A/B on 16 decode steps; expect the ~48 mix syncs (2/token-layer x 24
  ... actually 48 mix graph waits/token = 2 x (36 GDN + 12 QSA ... mix runs
  every layer? mix = 48/token: attn+ffn per 24-layer? -> count from log
  "hc graph: N replays" and verify) gone from the host critical path.
  Measured target: remove ~100-200 us WDDM round-trip x 96/token max.
  Honest ceiling: ~2-5 ms/token of the 19-22 ms gap. Sub-timer win != wall
  win; report wall only.

### Post-D3c remaining P11-D ledger (v8 2d)
- Verifier record_step(1): pre[l]/post[l] split + MoE plan/flagA/flagB
  handshake (Strata verify.cpp:2763/3390/3440 pattern) = the T=1
  self-commit window.
- Capture discipline lines (upload-once, no-alloc-in-capture audit) - mostly
  in place, needs an explicit audit pass.
- Then P11-E per v8 plan.

### D3c implementation (2026-12-21, awaiting p11db.bat run)
DONE in one pass, all in gemv_quant.cu (design above was correct):
- statics at :787: g_db_mixA/g_db_mixF/g_rt_db, db_wanted() (FNX_DB,
  default ON), db_init_all() called right after rc_ensure() in
  reserve_workspaces (pre-pin, fail-closed), db_for_key() suffix match.
- HcDevG.db field; set at create (chain only), part of graph identity.
- hd_enqueue chain tail: doorbell_publish(G.db->d_seq) after the g_rcInj
  D2D edge (covers capture AND eager-chain arms, both call hd_enqueue).
- mix replay tail: want read pre-launch, doorbell_wait(500 ms), timeout ->
  fprintf "db: mix timeout" + cudaStreamSynchronize fallback + t/o count.
- rt_enqueue: publish after both D2H edges; rt replay: same wait/fallback
  ("db: rt timeout"). Direct (FNX_RT_GRAPH=0) path untouched.
- stats: "db: mixA w= p= | mixF ... | rt ... | t/o=" line in the
  launch-sites report.
BUILD: MSBuild Release green (50 s). Fresh-exe proof: exe mtime > source,
3 new marker strings in fnx_fwd.exe. ktest.exe: PASS 0 failed (doorbell
selftest PASS re-ran).
TEST: p11db.bat (A defaults, B FNX_DB=0). Gates: ids A == B == p11d3
baseline (1596 1144 4087 ...); no "db: mix timeout"/"db: rt timeout"
lines; "db:" stats line shows waits == replays per site; wall A/B from
"step dense" lines (expect the 48x2 mix syncs + 48 rt syncs gone from
the host path; honest ceiling 2-5 ms/token, report wall only).
NOTE for the run: graph identity changed (publish nodes), so ALL mix +
rt graphs re-capture on first run - warm-up cost identical to p11d3.

## P11-D remaining: staged plan to the window graph (2026-12-21, after D3c 9e95afa)
p11db result: ALL gates PASS (ids A==B==baseline, 36/36 captures, zero
timeouts, pokes=0 - every wait resolved from memory). WALL NEUTRAL:
A 80.2 vs B 78.5 us/token (+-2 noise). Honest read: those syncs were
never blocking (tiny payload, GPU done first); the launch API is the
real per-op cost. Doorbell stays ON as the protocol prerequisite.
P11-D checklist now:
  DONE: device GDN state+recurrence (FNX_GDN_DEV), GDN body graph
  (FNX_GDN_BODY), device sampler (FNX_TOP1), device pos/n_kv
  (FNX_POS_DEV/FNX_ATTN_DEV), mix+router graphs (FNX_RT_GRAPH, chain),
  doorbell publish/wait (FNX_DB), graph_step_selftest + HostGraphLaunch
  port (ktest green).
  TODO (stages, each bit-exact-gated, own bat, own commit):
  D4  QSA layer device-resident (12/48 layers are still host-staged
      islands per DecodeFlowInv scout §1-QSA). Sub-stages:
      D4a projections device-fed (native_gemv_group_dev like GDN :3593
          pattern) + NEW qsa_split_norm device kernel (port of the
          host per-head rms_norm_w+split loop, exact op order) +
          rope stays via a device-args variant of the existing rope
          kernel (no host staging). Host mirror ONCE (q,k,v,g) for the
          still-host cache write + fa2 q feed. Fallback arm = today's
          code, FNX_QSA_DEV=0 bit-exact.
      D4b indexer: q/k projections device-fed; pool append stays host
          (F16 rounding order), pool window H2D stays; DONE when the
          whole QSA layer has no host GEMV landing (s_land).
      D4c selection expand (fill_cells/fill_mask) -> device (qsa_pick
          selftest kernels already exist); fa2 q feed device-D2D;
          ao stays host (fa2_out pinned), fwht stays host for now.
      D4d pool device mirror (kill per-layer pool H2D - the single
          biggest QSA upload, scout §1 step 8q).
  D5  MoE boundary device-side: expert result rows into graph-visible
      device buffer (resident experts already g_mx_o; CPU rows via
      pinned), device reduce+shexp-collect (port :5745-5854), blk ->
      g_rcRes directly (kill host blk). Host keeps: plan, CPU pool
      execution, flag raise. This is the MoE half of the window.
  D6  Verifier (src/core/verify.{h,cpp} + graph_capture extension):
      T=1 window capture of the whole 48-layer step with MoE split
      (pre[l] ends at route+doorbell; host serves plan; wait_flag_ge
      in-graph), T=1 SELF-COMMIT (plan 2d fact: no commit graph at
      T=1), eager path stays fallback (FNX_VERIFY=0). Capture
      discipline per graph.cpp: GetLastError BEFORE EndCapture,
      zero-node = hard error, instantiate+upload+sync, OOM evict other
      widths, all buffers pre-reserved (NOTE 3).
Rules that keep applying: no cudaMalloc after pinning (all new buffers
in reserve_workspaces); no new bats with findstr; agent reads logs;
ktest for kernel selftests (no model load); one commit per green gate.

## P11-D D4a - QSA head chain on device (BUILT 2026-12-21, owner test p11d4)
What: the 12 QSA layers' front half (attn_q/k/v GEMV -> split+rms_norm ->
rope) now runs as ONE device sequence at T=1, like the GDN chain, instead of
host-staged GEMV + per-head AVX loop on CPU + separate rope staging.
- src/cuda/gemv_quant.cu: GdnDev gets oqf/oqa/okq/oqv/ogq/onq/onk regions
  (single T=1 frame, bounds Hq<=32 Hkv<=4 Dh<=256). Raw Kf/Vf use the orq
  rope-staging block (unused while this path runs) - no new allocations,
  reserve_workspaces unchanged. New fnx_qsa_split_norm_kernel: thread per
  head row, reproduces sq_sum_f32's EXACT two-accumulator AVX order
  (a0/a1 per 16, s[j]=a0+a1, t[j]=s[j]+s[j+4], acc=(t0+t1)+(t2+t3), no
  tail since Dh%16==0 is a hard gate) and (x*sc)*w order -> bit-exact vs
  forward.cpp rms_norm_w. q rows also copy the gate row (Qf interleaved
  [q|g]); k rows write normed k; v is raw.
- native_qsa_head_dev(): lazy selftest at the REAL shape (24/2/256) vs a
  scalar host reproduction of the same order ("qsa head selftest: split_norm
  BIT-EXACT PASS"), then group GEMV (device dx = rc_cur_dev when mixA ran on
  chain, else one H2D into gdn_dev_x) -> split_norm -> rope via the existing
  device-args table (same pos_dev+rope_dev_selftest gate as rope_staged)
  -> ONE D2H of q,k,v,g + ONE sync. FNX_POS_DEV off => refuse (no capture
  of the host-args rope in this path).
- src/core/forward.cpp QSA branch: qsaDev computed BEFORE the old blocks;
  GEMV group and split loop skipped when qsaDev; rope block gets
  rope_dev=qsaDev so both rope arms are skipped. FNX_QSA_DEV=0 = old code.
Gates (p11d4.bat, I read the logs myself): ids A (default) vs ids B
(FNX_QSA_DEV=0) MUST be byte-identical; A must show "qsa head selftest:
split_norm BIT-EXACT PASS" + "qsa dev: head chain engaged"; B must show
neither. If split_norm is not bit-exact the ids will drift after step ~7
(like the p10_fix episode) - that is the fail signal, not a tuning issue.
Perf target: removes 3 host GEMV launches + 26 rms_norm_w calls + rope
staging per QSA layer per token -> kills ~24 P_GEMV/P_NORM timers worth of
host work; D3b measurement shows hc graph 28-30 us/replay launch cost, the
GEMV group path was ~3 launches + 1 sync per QSA layer = the rest of the
window cost for those layers.

D4b STATUS (2026-12-21, p11d4): run B (FNX_QSA_DEV=0) PASS - 16/16 ids
match p11d3 baseline. Run A (chain ON) died mid first-decode-step: log
stops right after "gdn chain: L2 captured 10 nodes" + the rows=640 indexer
GEMV R-table line, i.e. at QSA layer 1's attn head. No selftest/chain
print reached. Static review clean: scratch regions in-bounds (new oqf..
onk appended after orq, scr sized), group-dev declines on null dM, kernel
configs match rope_staged usage. Binary 23:51 adds one-shot stderr stage
markers: "qsa dev: block reached layer N" (forward.cpp), "qsa dev: enter/
stage gemv/stage rope/stage tail-sync", "qsa selftest: enter/kernel done".
p11d4.bat now runs A only; next run localizes the death to one stage.

D4b RESOLVED (2026-12-22, two root causes found via ktest loop):
1) CRASH: selftest host reference reduced with `for j<8 t[j]=...` into a
   float t[4] - stack smash, process died before any marker. Fixed to j<4
   (matches sq_sum_f32 fold order exactly: s=a0+a1, t[j]=s[j]+s[j+4],
   acc=(t0+t1)+(t2+t3)).
2) 2655/6656 ULP diffs: fnx.common.props sets CudaCompile FastMath=true ->
   kernel `1.0f/sqrtf(acc/Dh+eps)` compiled to div.approx+rsqrt.approx.
   Fixed kernel to __fdiv_rn/__fsqrt_rn (exact, matches host SSE divss/
   sqrtss bit-for-bit). LESSON: every new device kernel that must be
   bit-exact vs host must use _rn intrinsics for any /, sqrt, sin, exp -
   FastMath is ON for the whole .cu translation unit.
VERIFIED: ktest "qsa head selftest: split_norm BIT-EXACT PASS".
ktest now runs the real gate standalone: fnx::cuda::qsa_head_selftest()
(nat_init + tiny gdn_dev_reserve inside). ktest builds need
-p:SolutionDir="D:\\dev\\proj\\personal\\UltraLLM\\" when building
apps/ktest/ktest.vcxproj directly (Import uses SolutionDir).
Next: owner runs p11d4.bat - expect PASS lines + ids A == B == p11d3.

D4b GATE1 FAIL analysis (p11d4 run A, ids diverged at token 8):
Chain ran all 192 calls, GEMV bits provably equal (group and group_dev
both use r_pick per-member R; P4c merge is bit-verified by multi_verify
or falls back), split_norm BIT-EXACT in ktest. ROOT CAUSE: my chain
called fnx_rope_table_dev_kernel WITHOUT step_upload() - the table reads
g_step.pos_start, so it used the PREVIOUS token's pos (off-by-one rope
for the first QSA consumer each step). rope_staged always uploads its
own StepParams; the chain now does too (same zero-filled n_vis fields,
matching run B's interleaving). LESSON: any kernel reading g_step MUST
be preceded by an upload in the same stream position - the address is
stable, the VALUES are not.

D4a CLOSED (p11d4 rerun, 00:42): run A ids == baseline byte-for-byte
(16/16), 192/192 chain runs, selftests green. dense 21.7 -> 19.0 ms/tok
(QSA head GEMVs + split_norm + rope all device, zero host round-trips
per layer). GATE = ids equality; verdict/KL not run (no --gold-file in
bat - id parity is the phase gate). Next: D5 = drop the chain tail-sync
(Qf/Kf/Vf D2H) by feeding attn from device regions; then D6 whole-layer
graph capture incl. this chain.

## D5 plan (concrete, written before code) - "zero host reads in QSA decode"
Target: the last host round-trips in a QSA decode layer. Measured prey in
run A per step: idxmask=3.1, qsa att=3.4 (host upload/read side; the
fa2 device window itself is only 2.1 ms/step total), kvwrite=0.3, plus
the chain's tail-sync (kept only because q/k/v land on host). Total
~6.5-7 ms/step out of wall ~77. Also REQUIRED by D6: a captured whole-
step graph cannot contain host reads.
Sub-steps, each gated before the next:
- D5a DEVICE KV WRITE: device kernels for the decode-row KV update:
  FWHT-256 on v (existing fwht256 kernel; must be BIT-identical to host
  fwht256_row - verify), then a q8 quant kernel mirroring fnx::q8_quant_row
  byte-for-byte, writing the 544B rows straight into the device KV window
  (kv_dev) AND a D2H mirror into the host pools (2 rows/layer, keeps the
  CPU fallback + prompt cache consistent). Gate: new selftest compares
  device-produced Q8 bytes vs host quantizer on the same rows: EXACT;
  live run: greedy ids == baseline.
- D5b DEVICE MASK for the window path: qsa pick output stays on device,
  fill-mask kernel writes the selection mask into a DEVICE buffer handed
  to fa2 as dev_args. Host mask build remains only for the CPU-fallback
  path. Gate: mask bytes identical (sampled compare), ids == baseline,
  idxmask counter collapses to launch cost.
- D5c DEVICE q + ao: indexer and fa2 take q directly from the chain's
  device region (no H2D), fa2 writes ao on device, attn_output GEMV runs
  from device x (existing group/x_dev machinery). THEN drop the chain
  tail-sync entirely. Gate: ids == baseline; expect -5..6 ms/step.
Fallbacks stay: any refusal path keeps today's host flow byte-exact.

D5 details found while reading (facts):
- FNX_KV_F16 default OFF (kv_f16_wanted false) -> no f16 hook in the
  default path; device quant input = the chain's dka/dva directly.
- decode order (host today): indexer pool-append (rms_norm+rope of the
  current k into the pool, host, NOT inside any sub-timer - real prey
  bigger than idxmask alone) -> fwht256_row(v) -> q8_quant_row(k/v) ->
  host pools + kv_dev_put mirror. Attention OUT also fwht256's ao
  (4921) before attn_output - device FWHT needed there too (D5c).
- qsa pool lives in HOST memory; qsa_score_pick_dev H2Ds pool rows per
  call. D5b must move pool append AND scoring to device (pool becomes
  device-resident, host keeps a mirror only for the fallback).
- q8 quant device mirror: replicate q8_quant_row exactly: amax scan,
  d=max/-127, fp16 RNE (host bit-trick == __float2half_rn, verify in
  selftest), id=1/f16_rt(d), q=(int)roundf(x*id) (roundf = half away
  from zero == __float2int_rn), clamp +-127/-128.
- device FWHT exists (fwht256_rows, shfl butterfly) but selftest is
  TOLERANCE-based (1e-5), not bit-exact vs host order. For byte-exact
  KV I will write a scalar kernel mirroring fwht256_host_inplace's
  exact loop order (only 2 rows/layer/token; perf irrelevant) and gate
  it on BYTES, not float tolerance.

## P11-D D5a - device KV row quantization (BUILT 2026-12-21)
What landed:
- gemv_quant.cu: fnx_fwht256_scalar_kernel (exact host loop order, one
  thread per 256-slice), fnx_q8_quant_kernel (byte-mirror of
  q8_quant_row: ggsl amax, __float2half_rn scale, floorf/ceilf roundf
  ties, clamp), qsa_kv_selftest (rand x3, zero, spike, all-ties cases;
  BYTE-EXACT gate, runs once on first use, gates the path), and
  qsa_kv_row_dev next to kv_dev_put (window rows via D2D + D2H host
  pool mirror + kv_dev_put-identical fill bookkeeping + streamSync so
  host pool readers see the bytes).
- native_qsa_head_dev grew float** dk_out/dv_out (default null): exposes
  the chain's device dka/dva regions for the caller.
- forward.cpp: in the kv_q8 write branch, if qsaDev && qsaDevK/V &&
  FNX_KV_DEV!=0 -> qsa_kv_row_dev writes window+pool; host quant+
  kv_dev_put kept as the !kvdev arm (byte-identical flow). Host v
  rotation stays (CPU fallback reads it). Env gates: FNX_KV_DEV=0 tests
  this path only; FNX_QSA_DEV=0 the whole chain.
- Marker logs: "kvq selftest: fwht+Q8 BYTES EXACT" (first use),
  "kvq dev: device row quant active" (first row).
Test: p11d5.bat A(defaults)/B(FNX_KV_DEV=0)/C(FNX_QSA_DEV=0) - three
greedy-16 id lines must be identical; I read the logs.
NOTE forward.cpp has MIXED CRLF line endings: edit-tool finds fail on the
CRLF region; strip CR with sed for the block first (done at 4293-4320).
Next after green: D5b (device mask) per plan; D5c drops the tail-sync.

### fast_math gotcha (found by kvq selftest, 2026-12-21)
The whole CUDA build uses -use_fast_math: any '/' or '1.0f/x' in a NEW
device kernel compiles to approximate reciprocal unless written as
__fdiv_rn/__frcp_rn. The kvq selftest caught this on the spike case
(scale byte agreed, codes differed: 0x97 vs 0x80). RULE: bit-exact
device mirrors of host float math MUST use __fdiv_rn/__frcp_rn and
__float2half_rn explicitly.

### P11-D D5a pre-test audit fixes (2026-12-21, before p11d5 re-run)
Static review found 3 latent bugs, all fixed:
1. roundf: device used floorf(v+0.5f) which differs from roundf for
   v just under .5 (float add rounds up). Now (int)roundf(x*id), same
   as host. (fast_math does NOT approximate roundf.)
2. guard: okvr scratch caps Hkv at 4 but the old rb-based guard allowed
   8. Now `Hkv > 4` refuses.
3. selftest replica st_kv_f32_to_f16 lacked the host mantissa->exponent
   carry (half==0x400 -> e2++); made an exact copy of the host fn.
   Device side uses __float2half_rn (hardware) which is what the host
   bit-trick emulates.
Also pinned all new kernels to g_natS explicitly (g_natS is the default
stream today; explicit arg keeps it correct if that ever changes).
Verified host vs device parity chain: q8_quant_row == replica ==
device kernel (IEEE div rn via __fdiv_rn/__frcp_rn, roundf, fp16 RNE);
fwht256_host_inplace == replica == scalar kernel (exact loop order).

## D5a run 01:34 analysis + two cross-cutting fixes (2026-12-21)
Run A/B/C: ids A==C==baseline, B drifted at token 12; selftest still
FAILed (same bytes 97 vs 80 as before). Both explained:

1. SELFTEST ORACLE BUG (not the device kernel): the reported bytes are
   hex: 0x97=-105 (device, CORRECT per hand-computed float model of the
   spike row) vs 0x80=-128 (replica). My st_kv_f16_to_f32 replica started
   the denormal normalize loop at s=-1 (host counts from exp=127-15+1,
   i.e. s=0) -> f16 denormal decodes to half the true value -> id 2x ->
   clamps -128. Fixed s=0. The device path was right all along; the
   fast_math __fdiv_rn/__frcp_rn fix stays (needed to match host IEEE
   '/'), roundf fix stays (floorf(v+0.5) != roundf near .5).
   D5a device path is therefore expected to PASS and activate next run.

2. id NON-DETERMINISM ROOT CAUSE (explains run B drift, token 12):
   the PCIe/CPU expert split fraction f was autotuned from measured
   wall-clock bandwidths, UNQUANTIZED (seed 0.523; probe gave 25.28 vs
   25.58 GB/s across runs; logs show gpu=261..329 experts/step).
   Whether an expert runs streamed-on-GPU or on-CPU changes its FP
   output -> greedy near-ties flip BETWEEN runs of the same build.
   Strata's answer (pcie_share_rule.hpp, read): share = round(raw*20)/20
   (0.05 grid), clamped [0.10, ceiling]; their inputs are nominal link
   rate + pool rate, so jitter quantizes away. Adopted: our autotuned
   f is now rounded to 0.05 too (forward.cpp ~6493). Determinism within
   a grid cell; FNX_PCIE_F override still exact.
   => Gate caveat until now: any phase A/B id-compare was luck-sensitive
   across sessions. Strata-style rounding restores a usable gate.

## P11-D5 PASS + determinism follow-ups (2026-12-21 02:10)
p11d5 run 01:53: ALL GATES GREEN.
- A (defaults): no "kvq selftest" FAIL line; "kvq dev: device row quant
  active" present -> device KV-row path live.
- ids A == B (FNX_KV_DEV=0) == C (FNX_QSA_DEV=0) == p11d3 baseline
  (1596 1144 4087 ... 760 17593).
- Strata share-rule comment written at forward.cpp g_pcie_f (full rule +
  why the 0.05 round matters); autotune site points to it.

Two honest caveats found while verifying (NOT regressions, document-only):
1. Autotune never completes in the 16-token probe runs: completion needs
   24 decode steps (g_f_warmup_left=24, forward.cpp:2135), logs show
   "f=0.523 (warmup)" twice then decode ends. In production (long
   generations) it fires after token 24; in these test runs f is the
   constant seed -> the 0.05-round fix is a no-op there.
2. Residual timing race in the stream tier (forward.cpp ~5262-5316):
   plan-level k = round(mc*f) is deterministic, but per-expert admission
   can fail at execution (!s.contig or moe_down_upload_async full ->
   cold.push_back -> CPU). str= counters visibly vary per step
   (137..172). A fallback-to-CPU expert computes in a different FP
   domain -> near-tie flips remain possible even with f quantized.
   That, not the autotune, is the most likely true cause of the one-off
   run B drift at step 12. Options if it ever bites: (a) retry the
   upload once before cold fallback, (b) raise ring slots for the hot
   class, (c) accept: rare near-tie only, gates currently stable.

## pcie share k-factor port (2026-12-21 02:20, PENDING p11d6 test)
User caught: Strata json pins pcie-frac 0.35, our seed is 0.523.
Same knob (share of VRAM-missing experts streamed vs CPU'd).
Cause of the gap: Strata's share = L/(L + k(R)*R), k=1.85 for pools
>=30 GB/s down to 0.8 at <=12 (DETAILS.md:1054) — pool reads and H2D
DMA contend for DRAM, so measured pool rate overestimates absorbable
load. Our seed used naive L/(L+R) = 25.6/(25.6+23) = 0.523. With k:
~0.44 -> 0.45 grid; at k=1.85 -> 0.35 = their pinned value. Their 0.35
is a hand-tuned value on THIS box -> strong prior.
Done: strata_pool_k() ported into the autotune (forward.cpp:1634,6510);
autotune line now logs k. Seed 0.523 UNCHANGED for now (gates stay
byte-identical: 16-token probes never reach the step-24 autotune).
Test: p11d6.bat A=0.523 B=0.35 C=autotune, compare decode wall/moe.
If B wins -> change seed (needs user approval, it changes FP domain
mix and may flip near-tie ids in the first 24 tokens).

## D6/D7 result: FNX_PCIE_F pinned 0.35 by default (2026-12-21 02:38)
p11d6 A/B/C (32 steps, medians/trimmed): f=0.35 beats 0.523 ~2%
(wall 79.7 vs 81.8 trimmed); ids identical in ALL arms. Autotune
opt-in test (C) landed f=0.70 -> biased high: our R = cpu_bytes /
moe-wall is throughput incl. wake overhead (13.2 GB/s), not pool rate;
k(13.2)=0.87 -> f up instead of down. Strata measure pool time per
missed expert over windows, <=3 refinements.
OWNER DECISIONS:
- Default g_pcie_f pinned 0.35 (= Strata's tuned value for this box).
- Autotune ONLY when FNX_PCIE_F=-1 set explicitly (opt-in); FNX_PCIE_F=
  <v> pins v. Implemented in pcie_f_override(); seed literal now 0.35.
- v8 plan env table updated (FNX_PCIE_F row).
Gate: p11d7.bat (A: default logs "f=0.350 (code default)", ids ==
baseline; B: FNX_PCIE_F=-1 shows autotune line at step 24).
Build 02:36:29 exit=0.

## P11-D AUDIT + gap-attribution plan (2026-12-21 02:5x, owner: continue P11-D)
AUDIT vs v8 §2d: primitives ALL done (dev state, sampler, pos/n_kv, GDN body
graph 36/36, QSA head chain D4, KV row D5, doorbell D3c, graph_step.cu
boundary kernels, HostGraphLaunch port, capture discipline in
graph_capture.cpp). MISSING (the core deliverable): src/core/verify.{h,cpp}
whole-window Verifier, per-width family T=1/2/4/8, graph_replay census,
forward.cpp delegation. Wall proof it is needed: decode still 12.4 t/s,
hc mix alone 84 graph launches/step ~2.4 ms/step host.
FACTS FROM p11d7_a (current default, decode): layerloop 68-81 ms, gap
(wall-sum) 22.0-22.4 ms CONSTANT. So ~22 ms/token is inside the layer loop
but outside the 4 phase buckets = the prime Verifier target.

## P11-D D8 RESULT + D9 plan (2026-12-21)
D8 RESULT (p11d8_a, committed): gap fully attributed, ids == baseline.
in_loop=74.5, covered=60.5 (dense 19 + moe 38.5 + gdn 1.1), unacc=13.5
(of which db_wait 9.9 / 144 calls = plan-wait, glue ~3.6),
out_of_loop=8.1 (embed, head 1.6, sampler). 180 graph replays + 1.9 M
direct launches/step. dense 19 ms includes ~5 ms of graph-launch host cost
(180 x 28.7 us). "gdn ab" sub-timer: 1.1 ms/step of host fp32/fp64 dots.
D9 = device GDN alpha/beta (unblocks qkv/gate bake-into-body AND removes
1.1 ms/step host glue). Files: NEW src/cuda/gdn_ab.cu/.cuh (task-based,
Strata-style naming; ktest selftest first, engine wiring only after green).
- gdn_ab_dot_kernel: ONE thread per output row, verbatim replica of
  forward.cpp dot() FNX_DOT_FP32=1 branch (two float[8] accumulator sets,
  fmaf, fixed combine order (t0+t1)+(t2+t3), tail in double). Bit-exact by
  construction (IEEE fp32 fma = AVX2 vfmadd; per-lane order identical).
  n=2560=160x16 blocks exactly; kernel handles partial-8 + scalar tail too.
- Phase B probe: sig()/splus() (forward.cpp:319-321) device vs MSVC
  expf/log1pf bit-diff over 2M samples + sweep near the x=20 branch.
  If zero mismatches -> full device gg/be (no D2H, bake unblocked).
  Else phase A: kernel emits al/be, 96-float D2H, host sig/splus as today.
- ktest gate first (safe to run here); engine unit next.
STEP 1 (now, diag-only): gap attribution.
- ScopedNs gains depth tracking (shared host-thread depth counter; pool
  lambdas contain only SubNs, verified: parallel_for joins inside the
  enclosing window), g_ns_covered = outermost-window time only.
- The manual MoE window (:5164/:5910) shares the depth counter at its
  exact boundaries so the moe number stays comparable.
- doorbell_wait self-accounts (wait ns / calls / pokes) in graph_step.cu.
- graph_launch() wrapper counts every cudaGraphLaunch (target: O(width)).
- deep diag adds: "gap split: in_loop_unacc = layerloop - covered;
  out_of_loop = wall - layerloop" + db/graph-launch counters.
Gate: ids unchanged (no behavior change), new diag line prints.
STEP 2: verify.{h,cpp} Verifier T=1 window over existing body/mix/router/
head graphs + doorbell service loop; ids character-identical vs current
path. STEP 3: widths 2/4/8 + census line.

## P11-D D9: device alpha/beta dots BUILT (2026-12-21, owner test p11d9)
Files: NEW src/cuda/gdn_ab.cu/.cuh (task-based naming per plan rule).
- Contract PROVEN by ktest before wiring: "gdn ab: dot bit-exact over 10
  lengths x 256 rows: PASS" (2560-wide rows, 16-block exact path + tail
  cases). One device thread per output row, verbatim replica of the
  FNX_DOT_FP32=1 host branch (two float[8] accumulator sets, fma chain,
  fixed combine order, scalar tail). expf/log1pf are NOT bit-identical
  device-vs-MSVC (probe: sig 475772/2.1M mism) -> Phase A only: kernel
  emits raw al/be; host keeps sig/splus (they are 96 floats, free).
- Plumbing: weight mirror in cudaMalloc'd g_gd scratch (~35 MB =
  36 layers x 2 x 48 x 2560 x 4B; allocated inside gdn_dev_reserve, the
  pre-pinning window - "no cudaMalloc after arena pinning" respected).
  gdn_ab_pair_submit (device dots, same stream as the preceding cur H2D
  -> ordering guaranteed), gdn_dev_ab_fetch (D2H 96 floats + record
  event), gdn_dev_ab_wait (eventSync ONLY - the qkv/gate GEMV group
  stays in flight while the host runs sig/splus, same overlap shape the
  host-dot path had).
- forward.cpp order: dots queued BEFORE native_gemv_group_dev (dots read
  only cur/dx, never the GEMV output); the sig-loop wait is the event,
  not a streamSync (a streamSync there would serialize GEMV into the
  critical path - the exact thing D3b-1 removed). Fallback: any plumbing
  failure -> host dots recompute (idempotent), abdev stays false.
  FNX_GDN_AB_DEV=0 = old host path (run B arm).
- Payoff today ~= 0 wall (1.1 ms host dots were hidden under GEMV).
  Payoff later: removes the last host-reads-GEMV-output glue in the GDN
  head, so the qkv/gate GEMVs can move INTO the body graph (D3c-bake /
  whole-step graph prerequisite).
- ktest + build green (exit 0, gdn ab gate PASS). Owner test: p11d9.bat
  (run A default, run B FNX_GDN_AB_DEV=0). Gates: ids A == B ==
  standing baseline char-identical; one "gdn ab: weight mirror" line in
  run A; "sub ms: gdn ab" ~0 in run A; RESERVE/expert-cache lines
  unchanged (35 MB extra is inside the pre-pinning reserve).

## D9 p11d9 RESULT (2026-12-21, logs/p11d9_a,b.txt)
ALL CORRECTNESS GATES PASS:
- ids A == B == baseline char-identical (device dot bit-exact CONFIRMED
  end-to-end, not just ktest).
- "gdn ab: weight mirror 35.4 MB" once per run; moe slab identical
  (2684 MB, profile-calibrated) - 35 MB did NOT squeeze the expert cache.
- decode "sub ms: gdn ab": A=0.0 vs B=1.3 (host dots gone). Prefill
  unaffected (5110 vs 5053 ms = noise).
PERF: A = +4.3 ms/step vs B (wall 100.0 vs 95.7, gap 32.5 vs 27.5,
steady-state means over 13 steps). Machine drift is large today: run B
(== p11d8 code path) itself measures gap 27.5 vs p11d8's 22.1 six hours
earlier - only A-vs-B consecutive comparison is valid.
ROOT CAUSE (structural, not a bug): the pre-sig eventSynchronize is a
real host-GPU lockstep at the gdn head of EVERY layer: it waits for all
work queued on the native stream up to dot-L (incl. earlier layers'
graphs/kernels). Old path never synced there - the 1.3 ms of host dot
work covered the same window while the host kept enqueuing ahead, which
kept the launch queue deep. Phase A cannot be wall-neutral BY
CONSTRUCTION: it deletes the host's only useful work at that point
without moving the transform itself to the device.
=> Value only arrives with Phase B (sig/splus on device, no D2H, no
wait), which is also the hard prerequisite for baking qkv/gate GEMVs
into the body graph. Phase B blocker: device expf/log1pf are NOT
MSVC-bit-identical (probe: 475772/2.1M sig mism at random inputs).
Owner decision pending: accept device-math re-gate (ids may shift on
ULP flips; gold verdict + KL are the arbiter) vs park FNX_GDN_AB_DEV
default-off and do phase B later.
## P11-D D9 phase B: GDN gate chain on device BUILT (2026-12-21, owner test p11dgate)
Decision taken: Phase B (device math) - the A-phase host lockstep is
unacceptable by construction, and Strata runs on the same device math.
Design (Strata RULE: whole per-token head on device, host only launches):
- gemv_quant.cu: fnx_gdn_beta_gate_kernel / fnx_gdn_gate_kernel (the
  P10-ported Strata kernels, threshold 20 = host splus rule) now WIRED.
  beta sigmoid in-place on dbe; gate=softplus(alpha+dt)*sa -> dgg.
- gdn_dev_load_gate(gidx,dt,sa): dt/sa mirrors only (const region),
  one-time, syncs; must run before capture. gdn_dev_load still copies
  the same values later (idempotent, harmless).
- gdn_chain_enqueue/gdn_chain_body take ab_dev: graph captured WITHOUT
  the pinned-AB H2D nodes (chain graph: 10 -> 8 nodes expected).
  native_gdn_chain/body: gdev = process-global FNX_GDN_GATE_DEV
  (default ON); with gdev caller may pass null gg/be (graph reads
  dgg/dbe); a host caller (the !ok fallback) streams its values via
  async H2D into dgg/dbe ahead of the replay, same stream.
- forward.cpp: ab block queues pair_submit (alpha->abo dev scratch,
  beta->dbe) + beta_gate + gate BEFORE the qkv/gate GEMV group; host
  sig/splus loop, host dots and the event wait all gated off by
  gatedev. Fallbacks: qkv GEMV refusal -> gatedev/abdev cleared before
  the host-dot blocks; chain/body !ok -> inline host dots+transform,
  gatedev=0, CPU path proceeds. T==1 only (chain_T/prefill unchanged).
- Gates for p11dgate: run B (FNX_GDN_GATE_DEV=0) byte-identical with
  the p11db/p11d9 baselines. Run A: captured-node count drops by 2;
  the A-phase +4.3 ms lockstep must disappear (gap back to p11db or
  better). ids may shift on ULP flips - gold verdict + KL decide
  (p11d9 baseline: top1 id 1596, top20 18/20, KL 0.070191).
- Build green (exit 0, fresh bin/fnx_fwd.exe has FNX_GDN_GATE_DEV
  string), ktest PASS 0 failed (dot bit-exact, graph step selftest,
  qsa split_norm, graph step, doorbell all green).

## P11-D D9-B p11dgate RESULT + in-graph gate fix (2026-12-21)
p11dgate RESULT (logs/p11dgate_a,b.txt, run A = phase B host-side gate):
- Graphs 10 -> 8 nodes/layer (H2D AB nodes gone) as designed; ids A == B ==
  p11db baseline BIT-IDENTICAL; "gdn ab" subtimer 0.0 in decode (was ~0.5-1.3
  in A-phase runs). gap improved 28.3 -> 24.0 (A-phase lockstep gone).
- BUT dense regressed 21.0 -> 28.0 ms/step, net wall 90.4 -> 93 (wash).
  Timer audit (forward.cpp:3706-3721 + 3835): the dense ScopedNs covers
  ONLY native_gemv_group_dev in BOTH arms - placement identical and correct;
  the ab block sits in no scope (counts as gap). So the +7 ms is NOT a
  measurement artifact: it is launch-queue blocking landing inside the next
  scoped call. Run A queued 3 kernels/layer (pair+beta_gate+gate) ahead of
  the GEMV; run B's event-wait per layer drains the WDDM command queue
  every layer, so its launches never block. Extra 72 launches/step saturate
  the queue -> GEMV launch blocks -> dense grows. GPU work is equal; only
  the attribution shifted (gap -4.3, dense +7, wall wash).
FIX (built, ktest green): gate pair moved INTO the graph. gdn_chain_enqueue/
gdn_chain_body take ab_dev -> capture prepends beta_gate(dbe in-place) +
gate(ab_out, dt, sa -> dgg) as the first nodes. Stream order: pair_submit
(forward, per step) -> GEMV group -> graph replay (gate, conv, l2, step,
epi, ssm GEMV, combine). Host per step: pair + graph = back to A-phase
launch count, lockstep stays gone.
- Refusal rule now: gdev graph + caller passes h_gg -> refuse (cfail(3)/
  false). The graph recomputes dgg/dbe itself; host values would be clobbered
  by the gate nodes -> caller's host path takes over (bit-identical CPU path).
- Expected node counts: chain graph 10 again (8+2 gate), body graph +2.
- Verification for owner (p11dgate again): run A dense must return to ~21,
  gdn ~0.6-1.0, gap ~24, wall < 90; ids must stay == p11db baseline; run B
  (FNX_GDN_GATE_DEV=0) unchanged behavior, ids == baseline.

## D9-B FINAL: in-graph gate verified (2026-12-21, logs/p11dgate_a,b.txt)
run A (gate nodes in graph) vs run B (A-phase, FNX_GDN_GATE_DEV=0):
- ids A == B == p11db baseline, 16/16 BIT-IDENTICAL. Prefill unchanged both
  arms (~5.0-5.3 s/chunk, T>1 path untouched).
- 36 chain graphs @ 10 nodes (8 + 2 gate) + 36 body graphs captured.
- decode gap: A 21.0 vs B 27.3 (-6.3: the per-layer event-wait is gone).
  vs the host-launch gate run earlier: gap 24.0 -> 21.0, wall 93 -> ~87.
- dense stays 28.2 (A) vs 21.1 (B) -> NOT launch count (A now has FEWER
  host commands than B: pair+GEMV+graph vs pair+2 memcpy+record+GEMV+graph).
  It is queue PACING: B's per-layer wait drains the queue (time lands in
  gap); A runs ahead and blocks inside the GEMV launch (time lands in
  dense). dense+gap: A 49.3 vs B 48.4 - identical. Wall at matched MoE str:
  equal or slightly better (str=133: 97.4 vs 101.1; str=98: 85.8 vs 84.6).
CONCLUSION: Strata rule satisfied for the decode head: host launches pair +
GEMV group + ONE graph per layer; no D2H, no event, no host math, no
per-step gate launches. Remaining dense/gap floor is per-layer launch
pacing across 36 layers - only the whole-step graph (next P11-D item)
collapses it. D9 CLOSED: FNX_GDN_GATE_DEV stays default ON.

## P11-D D10 - whole-step graph (DESIGN DRAFT 2026-12-21, owner constraint:
## every slice must be at parity with or better than Strata's system)

### 0. What Strata's system actually is (source-verified, ARCH §G3/D6)
- ONE cudaGraphLaunch per token across ALL 48 layers (`verify.cpp:3390`),
  per-width graph families captured at setup; two families: doorbell `exec_`
  and zero-doorbell `exec_nr_` (switch `refresh_ar()` `:2746`).
- Inside the graph, per layer: attn -> mixer -> norm -> moe_route ->
  **doorbell** -> shared expert -> device copy of the CPU's rows -> combine
  -> HC write. Deliberate split at every layer boundary (`layer.hpp:149-176`,
  the L100 bug: a late CPU answer must not mix layer l+1 weights with layer
  l's experts).
- Doorbell = graph kernel writes rows+ids+weights into MAPPED PINNED, seq++;
  host spins, runs the CPU expert tier for that layer, writes result rows,
  sets the flag back. Host CUDA calls per token: 1 launch + 1 sync.
- CPU expert rows reach the device via a graph node ("device copy of the
  CPU's rows") - no host H2D call per layer.
- Graph upload + evict-retry discipline in `graph.cpp`; wait_ms event poll.

### 1. Our baseline at D10 entry (measured, p11dgate run A, matched-str)
dense 28.2 + gap 21.0 + gdn 0.6 + head 1.6, moe 32-50, wall 76-93 ms
(~11-13 tk/s). Host commands per token today: 48 router graphs (g_rtEx),
48 hc graphs (~28.6 us launch each), 48 GEMV-group launches, 36 GDN pair +
36 GDN body graphs, QSA chain + fa2 + attn GEMV per QSA layer, expert GEMV
groups (~250, MoE side), head. Per-layer head cost is pure WDDM submission
pacing (proven D9: dense+gap invariant, attribution split).

### 2. Design decisions (each with the Strata answer it matches/exceeds)
- D10.1 STREAM SPLIT: whole-step graph captures and replays on the native
  decode stream; host-served MoE work (CPU tiers, GPU expert GEMVs, streamed
  uploads) runs on the existing native/expert submission stream while the
  graph blocks on an in-graph wait_flag node. Rejoin = host sets the go flag
  ONLY after the expert work is complete (bounded streamQuery poll, Strata's
  wait_ms pattern). Parity: exactly Strata's window service loop.
- D10.2 BOUNDARY = publish + wait nodes in-graph (doorbell_publish_ids +
  wait_flag_ge, both built and proven in D3a/graph_step.cu). L100 invariant
  adopted verbatim: capture emits layer l's combine->HC write before l+1's
  first node; no host code reads device state between layers.
- D10.3 STEP INPUTS: token/pos/n_kv written by host into a mapped-pinned
  block; in-graph copy_i32_from_mapped refreshes g_step at token start
  (built, selftested). EXCEEDS Strata's per-token 8 B memcpyAsync: zero copy
  calls. Token out: head argmax node -> 4 B mapped readback (extends the
  proven FNX_TOP1 path). Matches their device sampler.
- D10.4 CPU-TIER ROWS: per layer the graph gains a copy-from-mapped node
  that ingests the host-computed expert rows (their "device copy of the
  CPU's rows"). Until then those H2Ds stay host-side between flag waits
  (correct, not slower than today). Parity item in D10c.
- D10.5 SHARED EXPERT: fixed weights -> becomes a node inside the graph
  between the wait and combine (theirs is in-graph, side-stream overlapped).
  Parity item in D10c; overlap fork/join after (D10d).
- D10.6 RECORD PROTOCOL: lazy capture per (phase,T=1) on the first decode
  token of that shape, registered in graph_capture (already keyed
  (phase,n_tokens)); capture walk is fail-closed (any pageable memcpy, sync,
  or R-table miss outside capture-aware wrappers -> abandon, eager fallback
  arm for the run; one retry at most). Theirs are eager per-width captures
  at setup - steady state identical, startup cheaper. Upload + evict-retry
  discipline ported per their graph.cpp (already flagged; do it on this path).
- D10.7 CHILD GRAPHS: the existing gdcg/gdbody/g_hcM/g_rtEx instantiated
  graphs re-launch INSIDE the capture as child-graph nodes (legal, CUDA
  >= 11.1); no need to re-record their bodies. GEMV groups without an
  internal graph record as ordinary kernel nodes. This is why D10 can go
  whole-step without rewriting any chain.

### 3. Parity ledger (owner constraint)
| slice | Strata | ours after slice | verdict |
|---|---|---|---|
| D10a QSA body graph | (no per-layer graphs; whole-step covers it) | QSA layer capturable like GDN since D3b-2 | enabler, not the endpoint |
| D10b whole-step T=1, doorbell, host-served MoE | 1 graph launch + window loop, CPU rows via host H2D outside | SAME structure; dense+router+head+inputs in ONE graph | PARITY |
| D10c CPU-row ingest node + shared expert in-graph | both in-graph | both in-graph | PARITY |
| D10d side-stream overlap (shared/streamed expert) fork/join inside graph | default ON | same | PARITY |
| D10e GPU-resident experts as fixed-grid device-table-driven nodes (persistent grid reads device plan/residency table, exits idle slots) | llamAmpere ONEGRAPH is the proof, Strata partial | EXCEEDS: removes ~250 host expert launches/token too | BETTER (optional, gate-gated) |
| zero-doorbell family (exec_nr_) | present, autotuned | deferred (plan §2d excluded it from P11-D) | BELOW for now - flag for owner at D10 close |
| per-width families T=2..12 | present | P11-F | deferred by plan |
| CPU expert tier quality | 40% hits, adaptive swaps | P11-C territory, not D10 | separate |

**D10.7 MEASURED (2026-12-31, fnx_ktest):** `cudaGraphLaunch` during stream capture is
REFUSED on this CUDA 13 box - child graphs cannot be nested in a host-built capture.
Strata's tree confirms the design anyway (no AddChildGraph anywhere): the whole-step
verify graph records every module body INLINE. `inline_step_graph_selftest` (graph_step.cu)
proves that exact shape and PASSES: two wait-flag nodes + work bodies in ONE capture,
ONE monotonic mapped flag (values 1/2 baked at capture - the Strata ring), host raises
it AFTER launch, window A observed on a separate peek stream while B is still held,
2 replays. `graph_step_selftest` (4097 nodes, helper-thread launch per Strata's WDDM
comment, early-release drain) PASSES too. D10b therefore records layer bodies INLINE;
for the exec-wrapped bodies (gdbody/g_hcM/gdcg) the record walk re-opens their capture
builders un-wrapped instead of launching their execs.

### 3.1 Slices, order, gates
- D10a: QSA body graph = one graph per QSA layer from qsa chain through
  fa2_decode + attn_out GEMV (device out) + hc_combine_dev, mirroring the
  GDN body graph (D3b-2) exactly. All pieces already device-resident
  (D4a/D5 qsa split_norm, fa2 dev args, KV dev row). Fallback flag
  FNX_QSA_BODY=0 keeps chain path. Gate: ids 16/16 == p11dgate baseline,
  QSA-layer host command count down, decode wall non-regression at matched str.
- D10b: Verifier per plan §file-shape: src/core/verify.{h,cpp}; record via
  capture-aware walk of the existing decode loop (forward.cpp delegates when
  FNX_GRAPH_DECODE=1, default OFF until engine gate green); boundaries from
  D10.2/3; expert service loop reuses the D3a doorbell host code. Gates:
  ids 16/16 bit-exact vs eager arm; one "graph-step: captured" line; wall
  A/B at matched str - expect dense+gap 49 ms -> single-digit ms, wall
  76-93 -> 55-70 (ceiling is MoE 32-50 ms, untouched by D10).
- D10c: CPU-tier row ingest node + shared-expert node in-graph (D10.4/.5);
  remove the per-layer host H2D + shared GEMV launch. Gate: ids bit-exact,
  expert-side host calls per token ~0 except flag service.
- D10d: overlap fork/join (shared expert vs streamed upload on side
  streams) inside the graph. Gate: ids bit-exact + wall improvement or
  revert.
- D10e (optional): device-plan-driven expert nodes (D10.7 ledger BETTER).
- CLOSE: flip FNX_GRAPH_DECODE default ON; env table entry; then P11-D
  checklist audit (T=1 self-commit: already satisfied; capture discipline:
  upload/evict done in D10b; overlap: D10d).

### 4. Risks / invariants
- Node budget: ~15-25 nodes/layer x 48 + child graphs < the 4097-node WDDM
  proof (D1-era). Fail-closed on capture error.
- NO cudaMalloc anywhere in the walk (arena rule); census already proves
  decode-time allocation is zero.
- In-graph wait spins one block per boundary - 48 blocks max, negligible
  vs 48 SMs, but measure gdn/moe subtimers for drift.
- WDDM whole-graph launch cost: measure once with the existing FNX_RT_PROBE
  pattern (host-side probe); if a >200 us single launch appears, split into
  per-layer window graphs (still >= D10a state, report to owner).
- Device state consistency: recording happens between tokens; T=1 heads are
  device-authoritative/self-commit (audit note), so no rollback machinery is
  needed at T=1.

## P11-D D10a CORRECTED + D10a-1 BUILT (2026-12-21, owner test p11d10a)
D10a design check found the earlier claim "all pieces already device-resident"
WRONG. Inventory (forward.cpp:4169-4660, verified this session):
- indexer q/k GEMV: host (group_t/multi_t -> IQr/IKr host Acts)
- pool ring/sum/rms/rope/pool write: HOST (forward.cpp:4348-4370)
- scoring: dev chain (qsa_score_pick_dev) but H2Ds the whole host pool per
  call: n_vis rows x 512 B. Window cap 1024 rows = 0.52 MB/layer/token
  (0.44 MB at 3416 ctx) x 12 layers ~= 5-6 MB pageable H2D per decode token.
- pick -> D2H + streamSync; fill_mask + sel host; fa2 q H2D, ao D2H.
D10a slices (each: ids 16/16 bit-exact vs p11dgate baseline + arm-off gate):
- D10a-1 device pool mirror + scoring arm (THIS one)
- D10a-2 indexer GEMV dev from d_cur; norm/rope dev; pick/mask/q/ao stay
  device; host keeps only sel list + one sync per layer (like today's).
- D10a-3 QSA body graph per layer, mirror of the D3b-2 GDN body graph.
D10a-1 design (Strata match: native_qsa_score reads L.pooled device-side,
layer.hpp L.pooled device array + append inside window graph; ours matches):
- State g_qplDev per QSA layer: ring(KP x ID) | gamma(ID) | cs(2*half) |
  pool(rows x ID), rows = window/KP+1 = 1025. 525 KB/layer, 6.3 MB total.
  Reserved in reserve_workspaces next to kv_dev_reserve (arena rule: no
  cudaMalloc after pin).
- Per token: H2D the host ring slot (host already f16-corrected, zero extra
  logic) -> device ring slot. On block-close: fnx_qsa_pool_close_kernel =
  sequential KP sum, *inv_kp, AVX2-order rms (fmaf lanes, __fdiv_rn/
  __fsqrt_rn, gamma) -> pool row; rope = the EXISTING bit-exact table+apply
  kernels at pos=b*KP; f16 row kernel when idx_f16 on.
- Gate qsa_pool_selftest: BIT-EXACT vs a host replica of the forward.cpp
  builder across block boundaries, f16 off/on, gptj both arms.
- Scoring arm qsa_score_pick_dev_pool(qi,...): identical chain, pool H2D
  removed; requires fill counter >= n_vis (rows past window -> old arm).
- Env: FNX_QSA_POOL default ON, only attempted when FNX_QSA_DEV arm active.
  qsa_pool_reset() beside kv_dev_reset (context reset).
- Host pool builder stays: fallback + byte-authority for the mirror inputs.
Gates p11d10a.bat: run A defaults (expect "qsa pool dev:" line, ids ==
p11dgate), run B FNX_QSA_POOL=0 (must be byte-identical to run A ids).
Next: D10a-2 (indexer chain to device), then D10a-3 graph, then D10b.

## P11-D4 device pool mirror - IMPLEMENTED (build clean), awaiting p11d10.bat
Files: gemv_quant.cu (append kernel+arm, selftest, reserve in
reserve_workspaces right after the qsa_dev gate), gemv_quant.cuh decls,
forward.cpp qsa_pool_wanted() + append call in the indexer token loop +
pool-first scoring arm. Test bat renamed p11d10.bat (not p11d10a).
Deviations from the design above:
- No reset hook: append self-heals - when pos restarts below the mirror's
  fill (new context) it rewinds fill to 0 and skips the first token;
  a forward gap poisons the layer (fill=-1) until next context rewind.
- Reserve is unconditional after the qsa_dev selftest passes (12x1025 rows
  = 6.5 MB, pre-pin, before any arena cudaMalloc).
- Selftest arms call qsa_pool_reset() between arms (fill counters).

---
## AUTOPILOT MODE (procedure, owner-mandated) - added 2026-12-17
Root file `autopilot.bat` runs unattended test cycles. Procedure:
1. Finish all code edits for the current plan item; build clean.
2. Prepare the standard test bat (example: p11dgraph.bat: env vars + exe only,
   NO git, NO build, NO powershell/findstr - plain set/call lines).
3. Run: autopilot.bat <testbat>  (this KILLS my session: step 1 of the bat
   force-kills strata.exe = the local model server that serves me).
   autopilot.bat: kill strata+tools -> 5s -> run testbat -> 5s -> start
   G:\AI\Text\Apps\Strata\run-iq3_s.bat -> poll http://127.0.0.1:8080 until
   up (max ~180 s) -> paste "Latest test complete. Read the logs and
   continue." + Enter into the OMP terminal window -> session resumes.
4. On resume: DO NOT rely on receiving that exact prompt text (paste is
   best-effort). Treat ANY resume input as: read the newest logs/p11*.txt
   (+ Strata's log tail), compare vs gates, update Progress.md, continue.
5. Loop until every P11 item in docs/MAIN_PLAN_v8.md is done. NO questions
   during autopilot - follow MAIN_PLAN_v8.md exactly.
Window matching detail (verified 2026-12-17): the OMP terminal window title's
pi glyph is mangled by Windows to ASCII: it starts with "p ? " (U+0070 U+0020
U+003F). Detection must match prefix: [0]==U+03C0 OR ([0]=='p'/'P' AND [2]=='?').
Do NOT match on "UltraLLM"/"ULLM" session text - titles change per session.

## p11d10 first run result + fix (2026-12-21)
- Autopilot full cycle: WORKED end-to-end (kill -> p11d10 -> Strata restart
  -> 8080 poll -> paste resume).
- Gates: ids A == B == baseline PASS. Selftest FAIL: pool rope rows differed
  1 ulp at 3/256 sampled values. Root cause: fnx_rope_table_kernel computes
  double pow/cos on device; CUDA's double pow/cos differ ~1 ulp from MSVC
  host ones (host pool builder is the byte authority here). The earlier
  rope_dev selftest never caught it (device-vs-device only).
- Fix: pool path now builds the 2x64 cs table HOST-side (exact forward.cpp
  lambda formula) + 512 B H2D per closed block, and uses a pool-only rope
  apply with __fmul_rn/__fsub_rn (no FMA contraction; head chain keeps the
  shared kernel, its baseline is device-native).
- Rebuild clean; marker fnx_qsa_pool_rope_apply_kernel present in exe.

## D10a-1 BUG FIX: pool rope must be PARTIAL rotary (2026-12-21 19:45)

First p11d10 run: mirror active + replica selftest PASS, but ids A drift
at step 8. Static compare vs forward.cpp found: rope lambda is partial
rotary - rotates ONLY first nr=hp.rope_dims elements (exponent 2i/nr,
loop nr/2). Model has rope.dimension_count=64 (meta_tpl.txt:35), not 128.
Mirror roped all 128 with wrong freqs -> every pool row differs from the
real builder; the selftest replica shared the same wrong formula, so it
could not catch it.

Fix: qsa_idx_append_dev takes nr param (forward passes hp.rope_dims);
cs table + rope kernel use half=nr/2, elements >= nr untouched; selftest
replica replicated with NR=64. fail-closed on bad nr.

New verification (the missing layer): qsa_pool_cmp_row + FNX_QSA_POOLDBG=1
in forward.cpp byte-compares EVERY device mirror row against the REAL
builder output at block close (this was the gap between replica-PASS and
ids-FAIL). p11d10b.bat runs it.

ktest now runs qsa_pool_gate (reserve+selftest). IMPORTANT: the solution's
ktest target outputs bin\fnx_ktest.exe (bin\ktest.exe was a stale binary
that made a no-op run look green). Pool selftest PASSES locally (36 rows
x 4 arms) with the partial-rotary replica. build.md updated.

## Autopilot rule fix: NEVER kill terminal host windows (2026-12-21)

autopilot.bat killed the owner pid of the "Strata IQ3_S" window - that pid
is the shared terminal host (WindowsTerminal/conhost) which also owns the
OMP session window: ALL terminal windows died, the agent session with it.
Fixed: step 1 now PostMessage(WM_CLOSE) the Strata window ONLY, then
Stop-Process the engine/tool processes by name. The strata.exe kill makes
its run-iq3_s.bat window exit on its own; WM_CLOSE cleans up any leftover.
RULE: the only window autopilot may close is the one titled 'Strata IQ3_S'.

## P11-D D10a-2 PLAN: indexer chain on device (2026-12-21)
State today per QSA layer per decode token (verified forward.cpp:4235-4660):
- head chain dev (native_qsa_head_dev) - OK, one D2H tail
- indexer q/k GEMV: native_gemv_group (H2D cur 40KB + internal D2H+SYNC)
- ring/pool/iqz: host loops; mirror append H2D per token (D10a-1)
- scoring: qsa_score_pick_dev_pool H2Ds qzbuf (2KB), D2H pick + sync
= 3+ syncs and ~43KB pageable H2D per layer/token -> target: ONE sync.

Design (all in gemv_quant.cu next to the qpl state; state locality beats
file split for this slice - native_qsa.cu split deferred to after D10a-3):
- Extend qplStride: + 2*(QPL_IH*QPL_ID) + QPL_ID + 2*QPL_HALF new float
  = d_iqr(512) | d_ikr(128) | d_iqz(512) | dCs2(128 for token-position
  rope cs). QPL_IH=4 fixed (hp.idx_heads). ~2.6 KB/layer more.
- qsa_idx_dev_chain(qi, slots[2], kinds, rows, cols, d_x, gamma_q, gamma_k,
  eps, f16, rope_base, nr, gptj, pos):
  1. native_gemv_group_dev(2, ..., d_x, {d_iqr,d_ikr})  [bit-exact kernel,
     same one the head chain uses; x=d_x bit-equal to cur.at(0) - the head
     arm already guarantees that]
  2. ring copy kernel d_ikr -> ring[j] (+f16 round flag)   [device-side,
     replaces the 512B H2D]
  3. H2D gamma_q/gamma_k (512B each) + dCs (pool, pos/KP*KP as today)
     + dCs2 (token rope at pos) - pow built host-side, same values
  4. if j==KP-1: EXISTING fnx_qsa_pool_close_kernel (unchanged)
  5. qsa_iqz_dev_kernel: per head bit-exact rms(d_iqr+h*ID, gamma_q) +
     rope via dCs2 (gptj flag) -> d_iqz (NO f16 round - matches host)
- qsa_score_pick_dev_qdev(qi, ...): identical chain, q reads d_iqz
  directly (no g_qsQ copy at all). Host D2Hs pick only + ONE sync.
- forward.cpp gate FNX_QSA_IDX_DEV (default ON) requires: idx_on, T==1,
  !g_ref, qsaDev (head chain ran -> d_x valid), qsa_pool_wanted(),
  qsa_idx_dev_fits(pos_start+T-1) (pos/KP < g_qplRows), selftest ok.
  On chain success: SKIP host gemv group, ring/pool loops, iqz loops,
  qzbuf; scoring uses _qdev. Host pool stale -> fallback per TOKEN only
  (pos-window feasibility checked up front keeps pool authority clean).
  Mid-run CUDA error: one LOGW, sticky-disable for the context.
- FNX_QSA_POOLDBG: pool row compare stays, but on the dev-idx path the
  host builder does not run, so POOLDBG must not fire (host row is absent).
- ktest: qsa_idx_dev_gate - fills d_iqr/d_ikr from a host pattern, runs
  steps 2-5 across block boundaries, f16 off/on, gptj both, compares vs
  host replica BIT-EXACT. GEMV stage is gated by the head-chain selftest
  (identical kernel).
Gates p11d11.bat: run A defaults (ids == p11d10b baseline 16/16, "qsa idx
dev: chain active" once, zero "qsa idx dev:" refusal lines);
run B FNX_QSA_IDX_DEV=0 (ids == same baseline). Decode step lines:
expect dense sync count and host time down (measure gap=18-23 today).
Perf projection: removes 1 H2D 40KB + 1 H2D 2KB + 1 H2D 512B + 2 D2H +
2 syncs + host rms/rope loops per layer -> est. 1-3 ms/token decode
(12 layers); big win comes when D10a-3 graphs the chain.

## D10a-2 chain device-q - BUILT + gate bug fixed (2026-12-29, owner session)
What landed this pass:
- forward.cpp: chain wired at T=1 (gate qsaDev+idx_on+idxdev_fused+pool+fits,
  FNX_QSA_DEV/ FNX_QSA_FUSED arms); host idx_batch/idx_tc paths guarded
  `&& !idxDev`; per-t loop guarded `&& !idxDev` (compilation broke on an
  undeclared `idx_b` - fixed to the declared `idx_batch`).
- gemv_quant.cu chain: reject-reason prints at every silent `return false`
  (state / nr / pos / fill / gemv group / ikr_ring / ...).
- FOUND+FIXED (numerical-critical): the chain's first guard required
  g_qplSelfOk, but that flag is set only AFTER the gate's selftest pair
  returns (12561) - the chain could never run inside its own gate test.
  selfOk dropped from the chain guard (comment over code explains why);
  runtime guard stays g_qplDev/g_natS/layer/pos/fill - fail-closed.
- fnx_ktest renamed by owner: apps/ktest -> apps/fnx_ktest (git mv),
  fnx_ktest.vcxproj/sln paths updated, autopilot kill-list -> fnx_ktest,
  build.md section updated. bin/ktest.exe + .pdb deleted (stale, owner ok).
Gate: fnx_ktest exit=0; "qsa idx chain selftest: PASS (144 tokens x 4 arms)".
Next: owner run p11d11.bat (A defaults = chain active, ids == p11d10b
baseline; B FNX_QSA_DEV=0 -> same baseline; zero "chain reject" lines).

## Autopilot launch mechanics (2026-12-29, learned the hard way)
Running autopilot.bat as a direct child of my bash call kills it when the
bat's first step kills strata.exe (my session dies mid-call, "aborted",
the test bat never runs). Launch it detached instead:
  start /MIN cmd /c autopilot.bat <testbat>
then END the turn immediately. The cycle posts "Latest test complete.
Read the logs and continue." into the OMP window; on resume read the
logs\p11dNN_*.txt files. Never poll/wait for it - the message is the signal.

## P11-D D10a-3 PLAN - device-resident QSA selection -> attention (2026-12-21)
Goal: the QSA decode window path carries NO host round-trip between the
device pick and the fa2 kernel: pick stays in g_qsI, the mask is built on
device into g_faM, fa2 reads q from the chain's device row (dIqz) and the
mask from g_faM. Zero D2H of pick, zero H2D of q/mask, zero host sync.
This is the last pre-graph requirement for the QSA body graph (D10a-4).
- gemv_quant.cu:
  * qsa_score_pick_dev_qdev_keep() - score+tau+pick launch only, pick stays
    in g_qsI (no D2H/sync). qdev arm = keep + qsa_pick_dev_fetch() so the
    existing behaviour is a strict composition (bit-exact by construction).
  * qsa_mask_from_pick_dev(n_kv,pos,kpool,np,nv,nt,dense_prefix):
    bm-zero kernel, bm-set kernel (reads g_qsI), mask kernel over n_kv bytes
    into g_faM - EXACT replica of qsa::fill_mask + the host tail memset.
    qsa_pick_dev_upload()/qsa_mask_dev_fetch() for the gate.
  * fa2_decode gains q_dev (D2D copy to g_faQ instead of H2D) and mask_dev
    (mask already in g_faM; skip H2D). Both require dev_args - fail-closed.
- forward.cpp: gate qsa_mask_dev_selftest() (device mask vs host fill_mask,
  dense-prefix + sparse + every tail remainder, BIT-EXACT) runs at wiring.
  FNX_QSA_MASKDEV=1 default. Arm taken only when: T==1, idxDev chain,
  window live (n_kv>=FNX_FA2_DEC_MIN, kv_dev_ready, fa2_dev_ready,
  fa2_want) and NOT dense_exact. Recovery if fa2 refuses mid-call:
  qsa_pick_dev_fetch + host fill_mask + sel scan, then the old paths.
- Host rms/rope recompute in the mask loop is SKIPPED when the device arm
  is taken (the IQr host act is stale under the chain anyway - the loop
  output was only ever used by the host scorer fallback).
- Gate: run A ids == p11d11 baseline bit-exact; selftest line once;
  run B FNX_QSA_MASKDEV=0 == baseline too. "chain reject" zero.

## D10b LANDED (device mask + device mask selftest) - built 2026-12-21 21:53, UNTESTED
gemv_quant.cu: qsa_mask_from_pick_dev (bm-set from g_qsI + mask kernel into
g_faM; identity nv*kpool+nt==rank+1 CHECKED in C++ and in the selftest),
qsa_mask_dev_fetch (recovery D2H; qs_host sized n_kv/4+8 ELEMENTS - correct),
qsa_mask_dev_ok() gate, selftest 8 ranks (2047..4094: dense boundary, all
4 tail phases, above). g_qsMaskOk is SEPARATE from g_qplSelfOk (a mask
failure must not disable the chain).
fa2_decode: mask_dev param (dev_args-only, mk must be null); window kernel
passes (mk||mask_dev)?g_faM - verified.
forward.cpp D10b arm: pick stays in g_qsI after qdev/pool arms (both write
g_qsI, D2H after) - no keep-call needed, no extra transfers. Arm only when
maskdev_want && qsa_mask_dev_ok && attn_dev && fa2_dev_ready && T==1 &&
pick_done && qsa_dev_used && kv_dev_ready. Host mask loop + sel scan +
fa2 H2D all skipped; recovery on fa2 refusal = qsa_mask_dev_fetch into
imask + mk (simpler than the drafted pick-fetch; attention consumers only
need mk; the staged path can only trigger when the gate was already false).
DEFERRED to D10a-4 (QSA graph): q_dev param (q D2D instead of H2D).
Gate bat: p11d10.bat (A defaults, B FNX_QSA_MASKDEV=0). ids must equal
the standing baseline (1596 1144 4087 ... 17593) in BOTH runs.
env: FNX_QSA_MASKDEV default ON (1); =0 forces the old host mask path.

## MODE: AUTOPILOT ON (2026-12-21, owner) - full autopilot tonight, do not ask
- Loop: finish code edits -> build (build.md command) -> prove fresh binaries ->
  prepare gate bat (env+exe only, no git/build/findstr/powershell) ->
  run autopilot.bat <bat> -> session resumes on log paste -> read logs, gate,
  commit (git commit with detailed review, no push) -> next slice.
- Never ask the owner anything overnight; apply v8-plan decisions only.
- Current: P11-D D10b built & awaiting first gate (p11d10.bat A/B).
- Autopilot invocation from this shell: `cmd /c autopilot.bat <test.bat>`
  (NOT bare `autopilot.bat`, NOT `cmd //c` - that opens an empty interactive cmd.)

## P11-D-D10b LANDED + GATED PASS (2026-12-17 22:14)
- Device-resident QSA attention mask (qsa_mask_from_pick_dev + fa2 mask_dev
  gate): build-on-device, consumer reads the device pointer directly. No H2D,
  no host allocation, no D2H for the row.
- VERIFIED (p11d10b, FNX_QSA_MASKDBG=1 live verifier): ZERO byte mismatches
  between the device row and host fill_mask at every QSA layer, every decode
  step; exactly one DEVICE row marker; greedy ids == p11d10 baseline
  character-identical (maskdbg kept the maskdev path ACTIVE, it only verifies).
- D10b is COMPLETE. The only P11-D remainder is D9 (overlap inside the graph)
  — deferred by decision (needs a parallel non-capture gdn stream restructure).

## P11-D D10a-4a - QSA layer with ZERO host round-trips (design, 2026-12-17)
Correction of an earlier note: "D10b complete, remainder D9" was a numbering
slip. Real P11-D remainder: D10a-4 QSA body graph -> whole-step Verifier
(D10 ledger "D10b") -> D10c ingest/shared-expert -> D10d overlap -> default
flip. Device mask (p11d10b GATE PASS) was ledger slice D10a-3.

D10a-4a (this one) removes the last two host round-trips inside a decode
QSA layer so the layer is capturable:
1. q_dev: native_qsa_head_dev keeps roped q in g_gd oqa (dqa); expose via
   dq_out param (same pattern as dk_out/dv_out). fa2_decode gains
   q_dev param (default null): when set + dev_args, g_faQ is filled by a
   D2D copy instead of the 24 KB pageable H2D. dqa is live across the
   layer (nothing between head chain and fa2 writes g_gd.oqa - checked).
2. pick stays on device: when the window+maskdev gate is up BEFORE scoring,
   use qsa_score_pick_dev_qdev_keep (already built) instead of the
   keep+fetch variant; pick_dev flag replaces pick_done for the maskdev
   gate; the CPU fallback chain (score_T, fill_mask, partial_sort) must
   not see pick_dev (guarded). fa2-refusal recovery already uses
   qsa_mask_dev_fetch -> no pick needed.
Host cost removed per QSA layer/token: 1 D2H pick + 1 streamSync + 1 H2D
24 KB + host partial_sort path. 12 layers -> ~12 fewer syncs/token and the
QSA layer becomes graph-safe (D10a-4b prerequisite).
Gate p11d12.bat: A defaults ids == p11d10b baseline 16/16; B FNX_QSA_MASKDEV=0
(host pick+mask, q H2D) == same baseline; zero "chain reject"/REFUSED lines.

## P11-D D10b - whole-step Verifier T=1 (next task after p11d12 gate)
Files (Strata-mimic, new): src/core/verify.cpp + src/core/graph.cpp (own files,
not forward.cpp inline). Keep engine delegate: forward.cpp calls
verify::step_graph(ctx,...) when FNX_GRAPH_DECODE=1 (default OFF until green).
Design (v8 §P11-D ledger, all pieces PROVEN separately):
1. RECORD: walk the existing per-layer decode body once with stream capture
   (thread-local capture mode flag in forward.cpp - every host branch must
   take its device path or the walk refuses). Child graphs gdcg/gdbody/
   g_hcM/g_rtEx re-instantiate inside (D10.7 - FIRST ktest probe: capture a
   graph that replays gdbody, then replay parent, compare).
2. MoE stays host-served: per MoE layer the captured sequence is
   [combine prep] -> in-graph wait_flag_ge(seq) ; host publishes after CPU/
   expert work (D3c doorbell code path, already default). NO graph node may
   depend on host-launched GEMVs: expert GEMVs go on the expert stream,
   ordered before the go-flag publish (same as today's str= path).
3. STEP INPUTS: one copy_i32_from_mapped node at step start refreshes g_step
   (token,pos,n_kv) from the mapped block; token OUT: head argmax node ->
   4 B mapped readback (extend FNX_TOP1: write id into mapped, host reads).
4. CPU-tier rows: keep host H2D between flag waits for now (correct; D10c
   turns them into ingest nodes).
5. Capture: lazy at first decode token per (phase,T=1); registered in
   graph_capture; fail-closed walk; ONE eager fallback arm for the run.
Gates: ids 16/16 bit-exact vs eager arm; one "graph-step: captured" line;
wall A/B at matched str (expect dense ~22 -> ~2 ms; ceiling = MoE 32-50 ms).
D10a-4a p11d12 gate: A defaults / B FNX_QSA_MASKDEV=0, ids==baseline, zero
"recovery fetch failed"/"DECLINED"/"chain reject"; ktest 0 failed. Build ok.

## D10a-4a gate result + ROOT CAUSE of the long-ids drift (p11d12/p11d13/p11d14)
- p11d12: arm B (FNX_QSA_MASKDEV=0) ids == baseline bit-exact -> new code inert
  when gate off. Arm A drifted at step 5 (id 1622 vs 3296).
- p11d13 determinism probe: 3x identical default runs -> ids bit-IDENTICAL
  across runs (1596...1622...). Drift is DETERMINISTIC, not a race.
- ROOT CAUSE: not a numeric bug in D10a-4a. Removing 12 syncs/token shifts
  decode timing -> MoE expert placement changes (step gpu=212/236/243/250 A vs
  214/236/243/247 B, str= counts differ). GPU expert kernels are NOT bit-exact
  vs CPU reference BY DESIGN (comment gemv_quant.cu:5406: "Not bit-exact ...
  by construction ... Gate: ids + KL. NOT memcmp", self-check tol 2e-5).
  Near-tie at step 5 flips. => long-prompt bit-exact ids is NOT a valid gate
  across arms that change decode timing. Valid gates: (1) determinism repeat,
  (2) 53-token VERDICT KL band ~0.070 (p11d14), (3) arm-off == baseline when
  timing is unchanged.
- p11d14 (verdict A vs B, no --greedy): pending result. 53-token greedy ids
  A==B bit-identical already (same placement at short ctx).
- Fix gate policy going forward: D10b+ gates use verdict KL band + determinism
  probe, not cross-timing bit-exact ids.
- p11d14 RESULT: PASS. A (defaults) top1=1596 MATCH, 18/20, KL=0.071029;
  B (MASKDEV=0) same, KL=0.071095 (= p11a baseline exactly). dKL=6.6e-5 ->
  inside GPU-MoE band. D10a-4a CLOSED. Next: D10b whole-step Verifier T=1.

## p11d10d/e follow-up (2026-12-22): drift fully closed, gate policy re-verified
- p11d10d: default arm and FNX_QSA_MASKDEV=0 BOTH drift from the old p11dgate
  long-prompt ids (step 5 vs step 10). MASKDEV is NOT the cause.
- p11d10e: two identical runs -> ids byte-identical (1596...1622...16561).
  Decode remains deterministic per build. This matches p11d13 and confirms the
  ROOT CAUSE already recorded (D10a-4a): removing host syncs shifts MoE
  expert placement (str= counts differ) -> GPU-expert tier changes -> the
  GPU/CPU expert paths are NOT bit-exact BY DESIGN (gemv_quant.cu:5406).
  Long-prompt bit-exact ids across timing-changing arms stays INVALID.
- Valid gates (standing policy, Progress p11d14): determinism repeat PASS,
  53-token verdict KL in band (p11d14: 0.071029 vs 0.071095), arm-off
  equality ONLY where timing is unchanged.
- Note: --dump-logits/--compare-logits code at fnx_fwd/main.cpp:1722 never
  runs on --greedy runs (it is in the no-greedy verdict path); do not put
  those flags on greedy bats.
- NEXT: D10b whole-step Verifier T=1 (verify.cpp + graph.cpp) per the
  D10 ledger + D10b design entry above.

## P11-D D10b C1 - step-graph plumbing (2026-12-22, this commit)
Files (per v8 §verify/graph split, Strata-mimic): src/core/graph.{h,cpp},
src/core/verify.{h,cpp}. Registered in fnx_core.vcxproj; ktest calls the
selftest after inline_step_graph_selftest.
- graph.h: fnx::gstep::StepGraph + capture()/replay()/drop(). One capture
  walk on the caller stream (native decode stream, D10.1), instantiate once,
  replay per token. Any capture error -> abandon, refused=true = eager
  fallback for the run (D10.6, one retry max). No child graphs (REFUSED on
  this box; inline bodies per inline_step_graph_selftest proof).
- verify.cpp C1: STEP-SHAPE harness only (no engine walk yet):
  mapped {ring,seq} block; record: copy_i32_from_mapped -> wait(ring,1) ->
  work k -> doorbell_publish -> wait(ring,2) -> work k -> publish.
  Host: launch from helper thread (graph_step.cu pattern), raise ring,
  bounded seq spin with driver poke on a probe stream, 2 replays, payload
  bytes verified after D2H. Prints "verify step graph: ... PASS/FAIL".
- enabled() = FNX_GRAPH_DECODE=1 (default OFF until the engine gate is green).
C2 (next): capture-aware branches in the chain replay code (gdbody/g_hcM/
g_rtEx/gdcg record INLINE while a capture walk is active instead of
cudaGraphLaunch) + host-contact refusals in the T=1 layer walk.
C3: full token walk (embed/PLE stay host islands before launch; MoE
boundaries = wait nodes + host service loop with experts-stream H2D rows
and bounded streamQuery poll before raising the go flag; head top1 writes
the token id into the mapped block + publish). fnx_fwd greedy loop calls
verify::step under the flag. Gate: determinism repeat + 53-token KL band
(0.071), NOT cross-timing ids.

### C1 RESULT (2026-12-22): PASS
fnx_ktest: "verify step graph: PASS (7 nodes, mapped copy + ring gates 1/3
+ publish, A served while B held, 2 replays)", ktest exit 0, all other
selftests green. First run deadlocked: host waited for seq>=1 before ever
raising ring=1 (gate-serve order bug - fixed: raise ring 1 immediately
after launch; the held-window proof is gate 2, checked via seq==1 + peek
D2H showing dC still zero). build.md MSBuild path note confirmed: it is
"C:\Program Files\Microsoft Visual Studio\18\..." (no slash between
Microsoft and Visual Studio) - my first invocation used the wrong path.

## D10b C2/C3 CONCRETE IMPLEMENTATION PLAN (2026-12-22, after C1 PASS)
Authoritative flow map: agent://DecodeFlowInv (per-op table, line refs).
Current state facts (verified this session):
- QSA body is GRAPH-READY (D10a-4a: zero host copies q-chain -> rope ->
  indexer -> score/pick -> fa2 -> attn_out GEMV; all device-fed, g_step
  scalars). NO per-layer QSA body graph exists yet - the step graph will
  subsume it (D10a's "QSA body graph" item is absorbed into D10b; do NOT
  build a second mechanism).
- GDN: g_gdcg chain graph + g_gdbody whole-body graph (chain_body +
  ssm group GEMV + hc_combine) - built from gdn_chain_body(...) inline
  sequence in gemv_quant.cu:~7890. hc_mix: g_hcg graphs from hd_enqueue.
  Router: g_rtEx from rt body capture ~10975. These body sequences ARE
  the inline-recording material for C2.
- Child graph launches are REFUSED inside a capture on this runtime
  (b8d9994 probe). So under a step-capture walk every wrapper must
  record its BODY instead of launching its graph.

### C2 - capture-aware arms (this next commit)
1. gemv_quant.cu: `static bool g_step_cap` + exported `step_capture_begin/end()`
   (declared in .cuh). verify/gstep::capture sets it around the walk.
2. At each graph-replay site add `if (g_step_cap) { <enqueue body inline>; }`:
   - native_hc_mix_dev (replay ~7846/7977 sites): hd_enqueue directly;
     SKIP the post-launch host mirror memcpy (pinned g_hdHy stays the
     host-visible source; forward.cpp host readers switch to the pinned
     slot getters under the flag).
   - native_gdn_chain / native_gdn_body: call gdn_chain_body + group GEMV
     + hc_combine sequence directly (the exact code the graph-capture
     branch runs); no pre-capture stream drain needed (we never sync
     mid-step-capture).
   - native_router_top10: rt body enqueue inline; skip host mirror copy.
   - per-tensor GEMV graph replay (3664, FNX_CUDA_GRAPH path): enqueue_pinned
     inline. (Head q6k top1 graph default OFF - no branch needed yet.)
3. Host-contact audit inside the walk = forward.cpp layer loop under
   FNX_GRAPH_DECODE: every streamSync / pageable memcpy / host-side read
   of a just-computed row while INSIDE the capture must go through the
   capture branch (skip; service loop reads pinned mirrors instead).
   Fail-closed: gstep::capture checks lastError after walk; any refusal
   -> eager arm for the run (one retry max).
4. PLE layers stay HOST ISLANDS: for PLE layers the walk SPLITS the
   capture: [part A graph] -> host PLE island -> [part B graph]. (Strata
   does the same - host islands end the window.) Not per-layer graphs:
   split only at the few PLE layers (hp.has_ple), everything else one
   graph per segment between islands + MoE service points stay wait nodes.

### C3 - the token loop (after C2 compiles)
verify::decode_step(ctx, tok): seeds (emb dequant H2D from pinned,
rc_res_upload, mapped step block {pos,n_kv}) -> gstep::capture on first
token of the run -> per token: write mapped block, reset ring/seq,
graph_launch (helper thread not needed: cg selftest shows launch returns
early), service loop: for each MoE boundary k: doorbell_wait(seq>=k) ->
read ids from mapped -> CPU-tier experts on host -> moe_gu_batch rows
H2D on EXPERTS stream -> bounded streamQuery(experts) poll until H2D
done -> ring=k (the wait nodes bake 1,2,3...). Graph tail = head top1 ->
id into mapped + publish. Host reads next token id from mapped after
final publish. Zero streamSync/token.
Gate: FNX_GRAPH_DECODE=1 ids vs eager arm (same run determinism first,
then vs p11d14 baseline - MoE timing drift allowed, KL band decisive,
per D10a-4a root-cause note in this file); wall decode step drop.

### Order of work (survives compaction)
C2.1 flag plumbing + GDN body inline arm -> build ktest-only? NO ktest
does not run the loop; compile-check only.
C2.2 hc_mix + router inline arms. C2.3 forward.cpp walk under flag.
C3.1 token loop + service loop. C3.2 gates via p11d10f.bat.

## D10b C2 DONE (commit cdb28e5 plan -> c... actual: see git log; C2 commit = "P11-D D10b C2")
Built green (logs/build_p11d_c2.txt), fnx_ktest PASS (0 failed), committed.
Gate in flight: autopilot p11d14.bat (must equal previous verdict:
top1 1596, 18/20, KL ~0.070 band, both arms) -> logs p11d14_a/b.
What C2 added (all inert unless step_capture flag set):
- gemv_quant.cu: g_step_cap + step_capture_begin/end/active (namespace fnx::cuda)
- native_hc_mix_impl: hd_enqueue inline (chain arm only)
- native_gdn_chain: gdn_chain_enqueue inline; native_gdn_body: shared
  gdn_body_enqueue(gidx,...,tiled,gdev,ssm...) used by builder + capture
- rt_tail split + native_router_top10_dev(d_logits) (device-fed router)
- nat_run + host native_router_top10 REFUSE under capture (fail-closed)
- graph.cpp gstep::capture sets the flag around walk()

## C3 STARTING STATE (next session, after p11d14 verdict read)
Plan §D10b C3 unchanged. Decisions made during C2:
1. Walk = the EXISTING forward.cpp decode layer loop run under
   FNX_GRAPH_DECODE=1 + gstep::capture; NOT a copy. Host glue points in
   the loop branch on step_capture_active():
   - MoE service call -> record progress-publish + wait(go>=k) nodes
     (primitives in graph_step.cuh: doorbell_publish_ids/wait_flag_ge, D3a).
   - router host call -> native_router_top10_dev(device router logits).
2. Per-token reset protocol (graph mode only): all site seq counters and
   the single go flag reset to 0 by host BEFORE each replay; graph nodes
   bake fixed values (publish k = progress+k at that site; wait go>=k).
   Non-graph mode keeps the D3c monotonic protocol untouched.
3. First decode token of a shape = EAGER (arms chain/body/R tables).
   Capture attempted at token 2; on refusal: eager for the run (one retry).
4. Head: keep OUTSIDE graph for first gate: after replay, host waits last
   publish, needs final hidden mirror -> CHECK where forward.cpp reads the
   host hidden for the head GEMV (grep head_gemm / native_gemv_head in
   forward.cpp) and mirror it via an extra in-graph D2H-to-pinned node if
   needed. In-graph head+token feedback = later item (D10.3).
5. PLE layers = host islands: split capture into segments between PLE
   layers (hp.has_ple); MoE boundaries stay wait nodes (no split).
Files to touch next: apps/fnx_fwd? NO - forward.cpp (core), verify.cpp
(graph loop host service), graph_step.cuh if new node helper needed.

## D10b C3 — WHOLE-STEP GRAPH OVER THE TOKEN (design, final — from reading forward.cpp:3476-6476)
C2 GATE RESULT (p11d14, autopilot): both arms = exact p11d14 baseline verdict
(top1 1596, 18/20, KL 0.071095 both). C2 inert in engine = PASS. (exit code 6 of
the bat = the deliberate PARITY: FAIL line, ignored per owner rule.)

### Site map (verified by reading the loop, not by guess)
- Layer loop: forward.cpp:3478 (`for L in 0..NL`), single fused prefill/decode path, T=1 for decode.
- hc_mix (MoE input) + D3c publish: already capture-aware (C2). Its graph body ends
  with doorbell publish -> that publish IS the boundary "progress" signal for boundary k.
- MoE service block to functionize: forward.cpp ~5443-6010:
  router GEMV (5443), resident-GPU experts moe_gu_batch_submit (5550-5795),
  CPU-tier rows (5916+), down rows, moe_gu_batch_finish. Reads host cur.at(0) mirror.
- Layer combine: forward.cpp ~6378-6390: rc_inj_upload + hc_combine_dev(res,blk,inj)
  (resdev path; identical kernel as the GDN body's combine). UNDER GRAPH: combine node
  stays IN the graph; the inj bytes reach device via the existing upload (host-side
  between flags in C3b; becomes a copy-from-mapped node in D10c per plan D10.4/.5).
- Pageable-memory refusals to expect under capture (fail-closed, D10.6): any
  memcpyAsync from pageable host inside the walk (rc_inj_upload, host k8/v8 mirrors,
  gdn/mask/pick harvests feeding host code). Under capture the walk SKIPS host-side
  harvest/service work; device chain keeps state. Any leftover R-table miss -> abandon
  capture once, eager arm for the run (plan D10.6).

### Protocol (per token, all state reset per replay)
- Capture once per (phase=decode,T=1) on token 2 (token 1 eager arms buffers).
- Graph node order per layer: [mix body + publish(k)] -> [wait_flag_ge(go_dev, k)] ->
  attention/QSA chain nodes -> [combine node]. L100 invariant holds: no host reads
  device state between layers.
- Replay service loop (host, concurrent): k=0..47: bounded-poll h_progress>=k+1
  (Strata wait_ms pattern) -> moe_service_layer(L) -> rc_inj_upload stays host-submitted
  -> set go_dev=k (mapped write). Reset h_progress/go_dev before each replay.
- Inputs: FNX_POS_DEV mapped block already writes tok/pos/n_kv (D1). Output: head
  argmax -> 4 B mapped readback (FNX_TOP1 path, D3a).

### Splits (each committed separately)
- C3a: mechanical extraction of 5443-6010 into `static bool moe_service_layer(...)`
  inside forward.cpp; eager loop calls it unchanged. GATE: ids 16/16 == p11dgate
  baseline, verdict byte-identical.
- C3b: walk = the layer loop under gstep::capture with capture-aware skips;
  service loop as above; FNX_GRAPH_DECODE=1 opt-in (default OFF). GATE: ids
  bit-exact vs eager arm; one "graph-step: captured" line.
- C3c: wall A/B at matched str (expect dense 21ms + gap 19ms -> single-digit ms;
  MoE 33-44ms untouched = ceiling). Then flip default ON.

### C3b FINAL implementation decisions (written with the code, 2026-12-31)
All CUDA-side primitives were already built (D3a/D3c/C2): step_go_init/reset/raise,
step_wait_node, step_service_mode (rc_up_stream -> subm), native_subm_set,
graph-mode mixF service wait (native_mixf_wait/seq), hc_mix_mirror (g_hdHy),
chain bodies record inline under step_capture_active. Added now:
- gemv_quant: g_svcS service stream + step_service_stream(); rc_uploads_finish()
  (sync service stream after the two uploads, before go); native_router_top10
  returns false when g_step_svc -> service uses the bit-exact host top-10 path
  (the rt graph would queue behind the whole-step graph on native = deadlock).
- forward.cpp: layer loop (4451..6408) wrapped verbatim in a run_layers lambda
  (bool; inner `return false` keeps abort semantics at the call site); capture =
  ThreadLocal capture on native around the walk, instantiate + upload once,
  sticky-refused on any failure with the reason logged (eager arm for the run);
  boundary recording at the old moe_service call site: under step_capture_active
  skip moe_service + the two rc uploads, record step_wait_node(L+1) only; the
  mix body's own publish node is the boundary progress signal; combine nodes
  (hc_combine_dev / body-graph combine) stay recorded in-graph.
- Replay service loop (host, FNX_GRAPH_DECODE=1, decode T=1 only, no dump):
  base=mixf_seq; go reset; graph launch on native; for L=0..NL-1:
  native_mixf_wait(base+L+1) -> hc_mix_mirror(cur,inj) -> moe_service(L)
  (subm=service stream) -> rc blk/inj uploads (service stream) ->
  rc_uploads_finish() -> step_go_raise(L+1). Failure: raise remaining gos,
  drain, sticky-refuse, abort the run (state already consumed).
- Capture attempt: token 2 of the shape (token 1 eager warms lazy builders -
  same protocol as every chain builder).
- GATE: ids 16/16 == p11d3 baseline with FNX_GRAPH_DECODE=1, "graph-step:
  captured" once; a refusal reason in the log names the next fix.

## 2026-12-22 D10b C3 STATUS: IMPLEMENTED, BUILD GREEN, TEST PENDING (p11d10b.bat)
Implementation as landed (supersedes the plan sketches above):
- run_layers lambda = the original decode layer loop verbatim (forward.cpp ~4516-6500);
  eager call site unchanged. FNX_GRAPH_DECODE=1 = opt-in, default OFF.
- Capture walk deltas: under step_capture_active the walk records step_wait_node(L+1)
  at the old moe_service call site, SKIPS moe_service + rc blk/inj host uploads,
  host combine fails closed (resdev chain required); mix chains and QSA bodies
  record inline (their existing step_capture arms); head/out stay host-side
  (final res downloaded by the existing pre-head rc_res_download).
- Replay: one cudaGraphLaunch on g_natS + service loop (mixf_seq gate ->
  host mirror refresh -> moe_service -> uploads on service stream ->
  rc_uploads_finish -> step_go_raise). go/seq reset per replay. On service-loop
  failure: raise all gos, drain native, disable graph for the run (state consumed).
- Lazy capture at decode token>=2 (T==1, no dump, need_logits), upload +
  instantiate once; any capture failure -> abandon once, eager arm for the run.
- g_svcS service stream + step_service_mode() switch subm target while serving.
- One compile bug fixed post-compact: name collision `conv` (local) vs
  `namespace fnx::cuda::conv` in run_layers -> local renamed gdnC.
Verification run: p11d10b.bat (A = FNX_GRAPH_DECODE=1, B = eager). Gates: ids 16/16
== standing baseline both arms; exactly one "graph-step: captured" line in A; zero
post-capture fallbacks; decode step lines show dense/gap collapse, wall delta is the
MoE floor (unchanged by D10). Next after green: D10c (CPU-tier row ingest node +
shared-expert node in-graph), then D10d overlap, then P11-D checklist close.
Autopilot invocation: `cmd /c autopilot.bat p11d10b.bat` (NOT bare autopilot.bat).

## P11-D D10b C3b v2 - SEGMENTED CAPTURE around the PLE host island (2026-12-22 03:30)
p11d10b v1 result: run A "capture refused (walk aborted)" -> eager; ids A==B but
differ from the old p11dgate long-prompt sequence. NOT a bug: per the closed
D10a-4a root cause, timing shifts move MoE placement -> CPU/GPU expert bit
differences -> near-tie flips. Gate policy (from that closure) applies:
determinism repeat + 53-token KL band + capture markers, not cross-timing ids.
Two fixes:
1. step_go_init/step_service_stream moved BEFORE the capture attempt (the walk's
   step_wait_node reads g_goMap; null at capture was the first abort site).
   Refusal log now prints the walk's own err (exact fail-closed site).
2. PLE is a host island (gemv_gpu_group syncs, host RMS/dot/conv) -> a single
   whole-step capture can never span it. Strata keeps PLE host-side too and
   graphs around it. Implemented: two graph segments split at the PLE layer:
   - run_layers(L0,L1,mode): 0=normal, 1=skip PLE (segment B capture),
     2=ONLY the PLE island (runs eagerly between the segments, never captured).
   - capture: segment A = [0,ple), segment B = [ple,NL) with PLE skipped;
     empty segments skipped (no PLE -> single segment as before).
   - replay: launch A; service loop [0,ple); PLE island eager (its own
     rc_res_download/gemv syncs order it after segment A); launch B; service
     [ple,NL). go/mixF counters are absolute layer indices - unchanged.
   - multi-PLE-layer models decline capture (this model has exactly 1).
Build green (fresh exe, marker strings proven). Gates now: capture line with
"split at PLE layer N", A==A2 byte-identical ids, 53-token KL in band, wall
delta vs eager logs = the perf question.

## P11-D D10b C3b v3 - REFERENCE POINTS + WALK PROBES (2026-12-22 04:10)
p11d10b v2 (logs/p11d10b_a2.txt): capture still refused, walk err =
"rc: combine/flush failed" (first layer reached is unknown - the err text
exists at BOTH combine sites, and the sticky-error mechanism hides the true
poison source; capchk boundaries showed success, so the abort is a plain
fail-closed return, not an invalidation).
Facts to keep:
- CUDA 13 runtime on this box: cudaGraphLaunch DURING a stream capture is
  REFUSED. All module bodies must be recorded INLINE in the step capture
  (g_step_cap branches in body/chain/mix do exactly that; verified by
  graph_step.cu cg_run_selftest = PASS, 4 nodes, 2 inline bodies).
- native_gdn_body refuses via plain `return false` -> caller falls back;
  during the walk that fallback path then hits the host-row combine.
Probes added (this run):
1. forward.cpp both combine sites: on refusal during walk, err now names
   "walk attn combine refused L<n>" / "walk moe combine refused L<n>" plus
   res/blk/inj pointer state, E, hc, and the sticky lasterr name.
   (Refactored the upload short-circuit into explicit ?: arms - same
   evaluation order for eager.)
2. gemv_quant.cu native_gdn_body: bdref(code) helper prints
   "gdn body walk refuse L<gidx> code=<n>" once per code, walk only.
   1 args, 3 shape, 4 gemv-pending, 5 rc buffers, 6 R-table, 7 dev_o,
   9/10 builder graph, 12 inj H2D, 13 inline enqueue refusal, 14 chain-not-armed.
Next: run `cmd /c autopilot.bat p11d10b.bat`; read logs/p11d10b_a2.txt for
"refuse" / "refused" lines -> fixes the exact next abort site. Repeat
probe-fix cycles until the "graph-step: captured" line appears once, then
gate per the C3b v2 paragraph above.

## P11-D D10b - ROOT CAUSE of capture invalidation (2026-12-22 04:35)
Probe round p11d10b v3 proved: hc_combine_dev launch refused with
cudaErrorStreamCaptureInvalidated at L0 attn combine; all args ok.
Root cause chain (fixed, all three):
1. native_gdn_body: with G.ex not yet built, the standalone-graph BUILDER ran
   during the walk (cudaStreamSynchronize(g_natS) + nested BeginCapture) ->
   invalidates the capture. Guard: builder + guard branches now
   `if (G.ex && !g_step_cap)` / `else if (!g_step_cap)`; the walk records the
   body inline via gdn_body_enqueue (already existed at the step branch).
2. Shared-expert async GEMV (forward.cpp ShAsyncGuard, native_gemv_submit on
   subm_stream): finish() syncs -> illegal inside capture. Walk now skips
   async submit, uses the capture-aware sync path (sh_ob batch, same as the
   prefill path; records nodes, no sync).
3. gdn_async group submit gated the same way (was unreachable via gdn_dev,
   but is on the fail-closed path).
Also added: walk-only refusal prints (bdref codes in native_gdn_body,
"walk: ssm_out native resolve failed", hc_combine_dev launch-error print).
Build green 04:34, exe newer than sources. Next run: expect walk to advance
past L0; remaining suspects are deeper in MoE service path. Iterate probes
until "graph-step: captured" once, then gate ids/bit-exact + walls.

## P11-D D10b round 2 (2026-12-22 08:52) - L3 window gate + hang
Walk1 now dies at native_gdn_body code=12: rc_inj_pin's FIRST cudaHostAlloc
ran inside the capture -> invalidated. Retry protocol (D10.6, 1 retry) added;
walk2 then reached L3: qsa_kv_row_dev's host-visibility cudaStreamSynchronize
illegally synced the capture stream -> row fill never advanced -> window gate
false -> host pick/staging fallback cascade (pageable H2Ds invalidate) ->
combine refused; then the eager resume HUNG (cause not yet proven; bounded
doorbell waits rule out the spin-forever class; timeout guard added).
Fixes built:
- forward.cpp: capture retry x1, then eager (was: hard-stop on first refusal).
- gemv_quant.cu qsa_kv_row_dev: visibility sync SKIPPED when g_step_cap;
  fill advances anyway (row nodes precede every reader in stream order -
  the comment's own "D5c removes the need" path).
- autopilot.bat: hard AP_TIMEOUT (default 1800 s) around the test bat; on
  timeout the engines are killed and the loop continues (exit 124).
Next evidence wanted: walk reaches "graph-step: captured" or names the next
illegal op; if the eager resume hangs again, AP_TIMEOUT cuts it and the last
log line localizes it.

## D10b round 3 (09:33): QSA chain tail-sync was the L3 blocker
Log decode of the 08:52 run: retry protocol worked (walk1 refused L0 = the
rc_inj_pin first-alloc inside capture; token 2 eager armed everything - 36
body graphs; walk2 passed L0-L2, died at L3 QSA). Root cause: qsa chain
stage "tail-sync" cudaStreamSynchronize (feeds host q/k/v/g readers that the
graph path does NOT use) -> refused -> host cascade -> window not ready ->
skip_mask host sel -> staging REFUSED -> combine refused. Fix: sync skipped
under g_step_cap (D2H nodes recorded; stream order keeps readers after them).
Built 09:33. Also autopilot.bat: AP_TO echo order fixed, Kill($true) takes
the test cmd tree. NOTE (my side): invoke autopilot with NO tool deadline
(cmd /c autopilot.bat X.bat, timeout 0) - the 300 s tool default killed the
whole chain at 300 s, which is why Strata never relaunched, not a bat bug.
Next suspects deeper in the walk: qsa_idx_append_dev host-pool H2D, head/
argmax section, anything else that syncs or reads recorded work host-side.

## D10b round 4 (10:1x): the L3 walk reject root-caused + graph-safe KV addressing
09:34 log: walk2 ran PAST all GDN bodies, reached QSA L3, died at
"qsa pick: recovery fetch failed" - because maskdev gate (window_ok) was
false: qsa_kv_row_dev DECLINED inside capture. Its pageable D2H host-pool
mirror + its FIXED window addresses are not capture-safe. Two bugs, one fix:
A) Addressing: a captured graph bakes the window-row target address; at
   replay for later tokens it must land at cell=current pos. Adopt the
   proven g_step pattern (rope/gdn/fa2): new fnx_kv_row_store_kernel reads
   cell from __device__ g_step (pos_start), window BASE is static per layer.
   Both D2D copies in qsa_kv_row_dev become this kernel (same bytes; eager
   path unchanged semantically - g_step already uploaded before the chain).
B) Host-pool mirror (pageable D2H) stays out of the graph: during capture
   skip it; the graph-service block flushes it AFTER the token's stream
   sync with plain D2H from the window row at the current cell
   (kv_mirror_sync export). Rows exist in-window then; bytes equal the old
   inline D2H. Eager (non-graph) path keeps the inline D2H verbatim.
Also fixed tonight: AP child cleanup on every exit (user: an orphan fnx_fwd
survived a killed test and blocked Strata's VRAM); ALWAYS call autopilot as
`cmd /c autopilot.bat <bat>` with NO tool deadline (I keep re-making that).
Next walk failures (device-row H2Ds elsewhere, head section) will surface
one by one; protocol + retry hold.

## D10b round 5 (11:3x): half-capture guard + service-stream routing + named rejections
Run F evidence: capture refused at L3 "qsa recovery-fetch (sync) at pos 3418"
(handled -> eager), but run A then HUNG in service loop L0. Root causes:
1) HALF-CAPTURE: B's walk failed after A's graph was built; replay gate was
   (g_sgA.exec || g_sgB.exec) -> A alone replays, service waits a boundary
   whose go-flag nobody publishes. Fix: step_graph_clear() destroys partial
   execs on refusal (forward.cpp ~3237), replay gate now conjunctive
   ((noA||g_sgA.exec)&&(noB||g_sgB.exec)) ~6687.
2) STREAM DEADLOCK: service-loop MoE work (moe_down_upload, moe_gu_batch_*
   H2D/2 swiglu+2 down GEMVs/D2H, both finish syncs) was on g_natS - the
   stream the graph occupies. Re-routed to subm_stream() (gemv_quant.cu
   6409-6527). g_step_svc declared early (3417); native_mixf_wait FAILS
   CLOSED + names itself when a go-flag wait can't complete inside the
   service window (3439). Outside service subm_stream()==g_natS: inert.
3) SILENT L3 REJECT: qsa_mask_from_pick_dev guards unnamed -> added FNX_REJ
   for pos>n_kv and the identity rule nv*kpool+nt==pos_start+1 (12117-12130).
   Strong suspect for the L3 decline: walk nv/nt vs pos at ctx 3418.
Built 11:30 clean; markers proven in exe (strings). Test: p11d10f.bat single
run, FNX_TRACE=1, AP_TO=180. Expect: either capture succeeds now (L3 reject
was the ONLY walk failure after the maskdev fix) OR the named FNX_REJ tells
which identity guard mis-fires -> fix that next round.

## D10b round 6 (11:4x): walk reaches L3 every time; new facts
p11d10f_a (round-5 build): no hang. Sequence per token:
 token2: walk #1 "capture INVALIDATED at L0 after GDN arm state=2" -> retry
 token3: walk #2 passes ALL 36 GDN arms (gdbody children captured), passes
   every QSA chain ("stage gemv/rope/tail-sync"), dies at the mask gate:
   "walk: qsa recovery-fetch (sync)" at FIRST QSA L3. -> eager, ids ran.
Facts: mask gate for normal (eager) decode WORKS ("qsa mask: DEVICE row
(n_kv=3417)" logged at token1). The decline in-capture printed NO named
FNX_REJ -> it must come from a guard I had not instrumented. Added FNX_REJ
to ALL remaining silent declines in qsa_mask_from_pick_dev (dev_off, args,
bm_build launch, mask launch - gemv_quant.cu 12113-12153) and a ONE-SHOT
state dump at the walk recovery branch (window_ok/qsa_dev/pick_done/
pick_dev/maskdev/np/nvmax/n_kv + layer id) (forward.cpp 5961-5976).
Built 11:45.

SEPARATE ISSUE FOUND - decode ids are NOT run-to-run deterministic:
same binary, same prompt: p11d10_b/c_c/d11/d12_b == baseline
(1596...3296...18922 25 328 760 17593) but p11d10_a/c_a/d_a, d12_a,
d13_a1/a2, d10f_a drift at step5 (3296->1622) and later. Diverge ->
re-converge pattern = near-tie flips. Suspect: expert-cache residency is
schedule-dependent (str= varies 124-172), CPU vs GPU expert paths are not
bit-identical -> which experts are resident changes logits in last bits.
This breaks the "ids bit-exact vs baseline" gate ACROSS runs. Not caused
by round-5 edits (subm routing is inert outside service window). MUST
root-cause at D10b close (bit-exact graph-vs-eager IN ONE RUN is still
valid and is what D10 gates on). Log only, no edits yet.

## D10b ROOT CAUSE FOUND (2026-12-22 12:0x) - fixed
Diag dump: "walk qsa-recovery diag: L=0 pos=3418 win_ok=1 qsa_dev=0
pick_done=0 pick_dev=1 maskdev=0 np=512 nvmax=854" (L=qi, QSA index).
The bug: forward.cpp 5851 gate was `if (!pick_done && fused_want && ...)`
- it MISSED `!pick_dev`. The dev-keep arm (5813/5828) sets pick_dev=true
with pick_done=false, so the host-ARGS arm re-ran anyway: scored the STALE
host qzbuf (chain never rebuilds it), and in-capture it declined ->
qsa_dev_used overwritten true->false -> mask gate 5896 skipped -> maskdev=0
-> recovery-fetch (sync) -> capture refused, EVERY token, L3.
In eager it was only wasted work (args arm succeeded, re-overwrote to true;
mask still came from g_qsI = correct). Fix: added `!pick_dev` to the 5857
gate (mirrors the CPU arm at 5861 which already had it).
Walk #1 "INVALIDATED at L0 state=2" remains explained-away: per-token
retry absorbs it; gdbody children already exist from eager steps. If walk
#2 now completes -> "graph-step: captured" expected next run.
Next: run p11d10f.bat again (FNX_TRACE=1). Gate: "graph-step: captured"
line + ids 16/16 vs this run's eager behavior + decode step wall.

## D10b round 7 (12:1x): mask gate reached; fa_buf exact-size realloc bug
With the !pick_dev fix the walk now reaches the mask gate (diag shows
qsa_dev=1 pick_dev=1) but mask_from_pick declines in-capture:
"mask_dev rej: mask buf n_kv=3419" - fa_buf() is exact-size free+malloc;
g_faM (mask row) grows +1 byte per token -> realloc INSIDE the capture.
Also a latent graph bug: realloc would dangle the g_faM pointer baked into
an instantiated step graph. Fix: slack growth (1.5x+4096) for g_faM and
g_qsBM only, in qsa_mask_from_pick_dev (gemv_quant.cu 12135-12143).
Reallocs then happen on eager steps before capture; baked pointers stable.
NOTE: ids this run also drifted (18922/13753 swap at step 10) - same
run-to-run nondeterminism family as the step5 drift. Track after D10b.

## D10b round 8 (12:2x): proportional-slack bug -> block-rounded
Round 7 fix used slack=n+n/2+4096 which INCREASES every token
(slack(3419)=9224 > cap from token2 = 9221) -> still declined at the walk.
Now slack = round_up(n,4096)*2 (stable across 8K-token stretches; reallocs
only on eager steps, never in-capture mid-graph). Built 12:21.

## D10b round 9 (12:4x): silent capture invalidation - H2D/D2H during capture
Symptom (older log): "fa2_decode: LAUNCH failed ... previous error during
capture" at the first QSA layer, while ALL earlier named guards (score/
pick/mask launch checks) were clean. Root cause class found by reading
CUDA capture rules + Strata's host_graph_launch pattern:
**a host<->device cudaMemcpyAsync during stream capture is NOT recorded -
it INVALIDATES the capture, returns cudaSuccess, and the failure only
surfaces at the next launch guard.** No error check can see it earlier.
Offenders on the QSA decode path (all fixed, capture-only branches):
1. step_upload() = cudaMemcpyToSymbolAsync H2D (g_step scalars), called
   from the qsa head chain (rope table), qsa_score_pick_dev* arms, and
   fa2 dev_args. FIX: capture-aware step_upload - host writes the value
   into a MAPPED pinned slot (ST_ROPE/ST_IDX/ST_FA2 in step_mapped_host
   block, 3 slots) + records the in-graph copy_i32_from_mapped node
   (D3a pattern). Per-consumer slots so rope/indexer/fa2 params stay
   distinct at replay; verifier will write all slots per token.
   step_mapped_init now allocates ST_NSLOT slots; cuh decl updated.
2. qsa head chain tail: 4x D2H into h_q/h_k/h_v/h_g pinned mirrors +
   stream sync. Only feed CPU attention/host scoring - skipped under cap.
3. fa2_decode tail: D2H to g_faH + sync + memcpy(ao_out) - skipped under
   cap (output stays in g_faO device buffer).
4. qsa_score_pick_dev / _dev_pool arms upload q/pool (H2D) - now refuse
   outright under cap (qdev_keep is the graph arm; fail-closed).
5. fa2 head: explicit named refusal "fa2 dec: graph REFUSED (devargs/
   q8/devkv/mk/qdev)" when capture is active and the window is not fully
   device-resident.
6. forward.cpp: named walk refusal BEFORE the host attention tail
   (un-rotate fwht256 + gate + attn_out host-X GEMV):
   "walk: attn tail host (un-rotate/gate/attn_out) L<n>". The device
   tail (fa2 out stays device -> gate+attn_out GEMV dev -> blk dev) is
   the NEXT required D10a-completion item - until it exists, the walk
   stops there by design, with a name, instead of poisoning silently.
## PINNING LESSONS - READ BEFORE TOUCHING ANY MEMORY CODE (2026-12-24)
HARD RULES (owner, binding):
1. The arena registration is ONE MONOLITHIC cudaHostRegister - ALWAYS. Sliced /
   multi-range pinning is BLOCKED by the NVIDIA driver on this box. Never change
   it, never "improve" it, never reintroduce slices.
2. The proven operating point is `registered 44.00 GiB in 1 slice` + tail
   VirtualLock (2906 MiB) + hot arena 2.15 GB (one allocation, own registration).
   Re-verified green 2026-12-24 05:28: ids 1596 1144 310 5707 310 1156 25 328...,
   self-check 1.637e-11. Baseline = b83220e9.
3. Do NOT touch expert_arena pinning code. If a design needs different memory
   coverage, change the CONSUMERS (graph tables, tiering), not the pin. Default
   values change only with owner approval.

WHAT WENT WRONG (Option A, role-based registration) - the mistake to never repeat:
- Plan: replace the 44 GiB prefix with ~2400-3500 small per-role cudaHostRegister
  ranges (all pairs except VRAM/hot copies), total ~45.3 GiB < WDDM budget 47.16.
- Measured (fnx_fwd_20261224_050625.log): scan/merge clean (69891 raw -> 3529
  merged ranges, 17 ms), then the process DIED mid-registration at 768/3529
  ranges, 14.01 GiB mapped. Task Manager: "shared GPU memory" climbs to ~13 GB,
  stalls, process crashes; the OMP harness died too. Same ~13 GB signature as the
  2026-12-13 pin bug, but CRASH instead of clean refusal.
- Root lesson: budget arithmetic (total bytes vs WDDM budget) is NOT the
  constraint that matters here - the driver's handling of MANY separate pinned
  memobjs is. A single 44.00 GiB registration succeeds where 14 GiB spread over
  ~750 ranges kills the process. "It fits the budget" is not evidence it works.
- Process lesson: the owner already spent days (2026-12-13, see
  docs/STATUS_13-12-2026.md §3.1 + its falsified-hypotheses list) getting pinning
  right. Pin changes are the highest-risk changes in this project: they need the
  STATUS_13-12 discipline (env-flag gate, A/B against the known-good, instrument
  the whole window FIRST) and explicit owner approval. Option A skipped that.
- Kept as good practice: the checkpoint LOGIs I added (scan done / merged count /
  progress every 128 ranges) localized the crash position in ONE run - keep that
  pattern for any risky init code.
- Consequence for P11-G: full-pin/role-pin is DEAD. Graph MoE must be built to
   the pinned memory that exists (prefix 44 + hot 2.15), via Strata's own method
   (see P11-G sections below), NOT by re-plumbing the pin.

## Owner rules (persisted, never re-ask)
- ALWAYS record working state/decisions/progress in Progress.md - NEVER in the
  agent's internal context-notes. This file IS the persistent memory. (2026-12-22)
- NEVER set FNX_EXPERT_PROFILE in test bats; the loader finds the file by
  default. NEVER pass --threads (default is in code). NEVER run the engine
  directly - always via autopilot (it kills strata.exe first; the engine
  refuses to start when strata.exe is running, which wastes a run).
- Autopilot: `cmd /c autopilot.bat <test.bat>` (bash mangles `cmd //c`).
- Autopilot AP_TO default 180 s; do NOT raise it to hundreds of seconds.
- autopilot.bat now: 3x taskkill retry (3 s apart) for fnx_fwd/ultrallm on
  timeout, and step 3b = NEVER start Strata while the test engine lives.
- ARENA PINNING IS NEVER TO BE TOUCHED: one monolithic cudaHostRegister only,
  44.00 GiB operating point; sliced/multi-range registration is blocked by this
  NVIDIA driver (crashes the process ~13-14 GB). Design around the pin. (2026-12-24)

## P11-D D10b current state (2026-12-22 15:10)
Device attn tail (qsa_attn_tail_dev: un-rotate+sigmoid+attn_out GEMV into
rc blk) + named fa2 graph-arm refuse + half-capture guard: ALL IN, built.
p11d10g run 1 (14:53): walk #1 died at L0 (GDN body graph not yet built,
code=12, retry-once handled it); walk #2 passed L0-L2, refused at L3 with
"qsa attention host body, no fa2 dev arm". Root cause found by static
read: forward.cpp window_ok gate + skip_mask gate call kv_dev_ready, which
requires host fill >= n_kv - impossible while the current row is only a
RECORDED node. FIXED: kv_dev_ready relaxes to n_kv-1 while g_step_cap
(Strata rule: readiness in a graph comes from graph order, not host state);
forward.cpp now uses the single kv_dev_ready convention (old ptr-only
relaxation deleted).
Build 15:07 green. NEXT (p11d10g via autopilot): expect walk to record
L3 device chain+mask+fa2+tail; then remaining QSA layers; gate = ids A ==
ids B (eager) byte-exact + "captured" line + decode wall drop.
If L0 code=12 repeats on every first token: acceptable (retry once works),
but consider suppressing walk attempts until per-layer body graphs exist.

## P11-D D10b root cause #2 + fix (2026-12-22 15:45)
15:09 run: walk #2 STILL died at L3 right after "qsa dev: stage gemv",
then "qsa recovery-fetch (sync)" -> fa2 host body -> named refuse. Trace
shows the QSA head chain refused INSIDE itself between stage gemv and
stage rope: lines 7754-7756 did a PER-CALL pageable H2D of the QSA norm
weights (h_nq/h_nk) into g_gd.scr. Legal eager; during capture the memcpy
INVALIDATES the capture (call returns success, capture poisoned) -> chain
returns false -> host fallback. (Matches the walk log exactly; the old
fa2 "graph REFUSED" fprintf at 11106 never printed because its guard sat
BELOW the q-upload memcpy - reordering it up also surfaces any future
miss by name.)
FIX (built 15:42, markers in exe): norm weights are per-layer constants.
qsn_w_row(): pool of 2x24 device rows reserved inside gdn_dev_reserve
(NO cudaMalloc after arena pinning - pool is part of the setup block,
qsn_w_row never allocates); upload once on first eager use keyed by host
pointer, pure lookup under capture, refuse by name ("norm weight not
resident") if unknown while capturing. fa2 graph-arm guard moved before
all memcpys + renamed. split_norm kernel now reads the resident rows.
NEXT (p11d10g via autopilot): gate unchanged - walk must pass L3..L12,
"captured" line, ids A == eager B byte-exact, wall drop.

## P11-D D10c: capture-illegal ops inside the walk = the REFUSED cascade (2026-12-22 16:30)
ROOT CAUSE (final, evidence p11d10g_a.txt): per-call pageable H2D/D2H inside the
captured bodies. STRATA RULE (already quoted at gemv_quant.cu:7377): during capture
ANY host<->device memcpy invalidates the stream; the call itself returns success, so
the only symptom is "capture INVALIDATED ... q=cudaSuccess state=2" at the next
layer check + the device-arm refusals downstream. Two offenders:
  A) GDN arm (L0 invalidator): somewhere in the GDN chain still copies host data
     per call (suspect: rcInj/PAB are pinned = OK, so find by probe, see P below).
  B) qsa_idx_dev_chain (forward.cpp:5493, silent reject at :5498) - CONFIRMED offenders:
     per-call H2D gamma_q/gamma_k (weights!), per-call stack `hcs` cos/sin table H2D,
     per-call D2H into hostRing/hostPool (pageable), host-side j/b/boundary values.

FIX PLAN (file: src/cuda/gemv_quant.cu unless noted) - "no pageable copy in a capture":
1. wprobe(tag) helper after step_mapped_host() (~7427): if g_step_cap,
   cudaStreamGetCaptureInfo(g_natS,...); first non-Active -> fprintf
   "  walk: capture lost after <tag>" (static fired flag). Call sites: GDN chain
   after rcInj upload + after gdn_body_enqueue success; idx chain after ring,
   after iqz_norm, after rope_rows, after close; fa2 graph args guard.
2. idx chain: qpl_cs_stage(rope_base,nr,pos): ONE cudaHostAlloc pinned block
   (2 tables x 2*QPL_HALF floats, lazy, first call); host computes cos/sin EXACTLY
   as the old hcs/hcq loops into pinned; ALL cs copies become pinned->dCsTok /
   pinned->dCsPool memcpyAsync (capturable node; replays re-read current values).
3. idx chain: gamma_q/gamma_k upload ONCE per layer: static vector<const float*>
   g_qplGamQ/K keyed by pointer identity; skip when unchanged; if changed while
   g_step_cap -> refuse by name "chain reject: gamma not resident". Token-1 eager
   (forward.cpp comment at :6680: first decode token always runs eager) arms it.
4. idx chain: graph-mode device args (StepParams g_step already has pos_start;
   ST_IDX slot + step_upload copy-node infra already exist at 7393):
   - call step_upload(sp{pos,1,0,0,0}, ST_IDX) when g_step_cap (records copy node);
   - fnx_qsa_ikr_ring_kernel: add `int devj=0`; if devj: dst = ringbase +
     (g_step.pos_start % QPL_KP)*QPL_ID. Eager call passes explicit slot (devj=0)
     -> bit-exact unchanged.
   - NEW fnx_qsa_pool_close_dev_kernel(ring,gamma,pool,cs,inv_kp,eps,f16,half,gj):
     guard `if (g_step.pos_start % QPL_KP != QPL_KP-1) return;` = exact copy of
     fnx_qsa_pool_close_kernel norm, then rope into shared (i<half pairs,
     fmul_rn/fsub_rn/fadd_rn like fnx_qsa_pool_rope_apply_kernel), then f16 if set,
     then out = pool + (pos/QPL_KP)*QPL_ID. Capture records it EVERY token (no-op
     unless boundary at replay). Eager keeps old 3-kernel path untouched.
   - hostRing/hostPool D2H wrapped in `!g_step_cap` (host mirrors unused while
     graphed; eager fallback re-runs the chain and refreshes them).
   - g_qplFill[qi] = b+1 update kept for BOTH paths at real boundary (host j).
5. step_note_token(long long pos) NEW export (after qpl_cs_stage) + decl in
   gemv_quant.cuh near line 102: per-token host hook, NO CUDA calls:
   - static StepParams g_slotCapt[ST_NSLOT]; bool g_slotSet[ST_NSLOT]; set inside
     step_upload when g_step_cap records slot s (g_slotCapt[s]=p).
   - for each set slot: p = captured; d = pos - c.pos_start; p.pos_start=pos;
     p.n_vis += d if nonzero; p.n_kv += d if nonzero; refuse (return false) if
     ((c.n_kv + d) >> 11) != (c.n_kv >> 11)  // fa2 window plan change
     then memcpy into g_stepMapH + s*sizeof(StepParams)/4.
   - qpl_cs_stage(g_qplNoteBase,Nr,pos) refresh tables (chain saves these three
     statics when called: g_qplNoteBase/Nr/Gj).
   - advance fill mirror: for qi: if g_qplFill[qi]==pos/QPL_KP && boundary -> =b+1.
6. forward.cpp (~6739): in the replay branch, BEFORE `const uint32_t base =
   cuda::native_mixf_seq();` call cuda::step_note_token((long long)pos_start);
   on false: g_sgA.refused=g_sgB.refused=true; LOGW("graph-step: window plan
   changed -> eager for this run"); wrap existing body in `if (noteOk)`.
GATES (p11d10h.bat, autopilot): G1 walk completes: "graph-step: captured" line
   appears; if refused, the new "walk: capture lost after X" line names the exact
   invalidating op (fix that op next round - no guessing). G2 ids A (graph) ==
   eager arm == p11d10 baseline 16 ids (no numeric change intended: gamma/cs
   values byte-identical, eager path untouched). G3 decode wall improvement.
ORDER OF EDITS: (1) wprobe, (2) qpl_cs_stage + note statics, (3) gamma once,
(4) ring devj + close_dev kernel + chain graph branch, (5) step_note_token +
header decl, (6) forward.cpp hook, (7) build (build.md VS2026 Enterprise),
(8) p11d10h.bat + autopilot: cmd /c autopilot.bat p11d10h.bat

## ROUND (post-p11d10g): L0 GDN body refusal code=12 - ROOT CAUSE FOUND
Evidence (p11d10g_a.txt): walk TRC shows [TRC] run_layers cap=1, then
  "  gdn body walk refuse L0 code=12"  then  "capture INVALIDATED ... state=2".
Chain of facts:
- code=12 in native_gdn_body = the 32 B inj H2D (gemv_quant.cu ~8263) failed.
- Under the step-capture walk it can only fail if rc_inj_pin() returned NULL
  (pinned H2D is legal in capture, pageable is not).
- rc_inj_pin() lazily cudaHostAlloc's 2 KB at the FIRST body call in the
  process. With body never standalone-arming (forward falls back to chain on
  token 1, walk tries body at token 2), the first alloc attempt happens
  INSIDE the capture walk, where it fails on this WDDM box after the 44 GiB
  host-arena cudaHostRegister.
FIX (this round, minimal, no numerics change):
1. gemv_quant.cu: rc_inj_pin_ensure() helper next to GdnDev (line ~1414);
   called from gdn_dev_reserve (same point that successfully pins pin_in/
   pin_out - headroom exists there) AND from rc_inj_pin() as fallback.
   One-time stderr diagnostic if the 2 KB alloc ever fails.
2. rc_inj_pin() uses the helper (lazy retry kept).
3. native_gdn_body: if !pinj && g_step_cap -> clean bdref(12) BEFORE the
   memcpy, so a future miss refuses cleanly instead of silently invalidating
   the capture (capchk would blame "GDN arm" with no cause again).
NEXT ROUND (after test): walk will advance past L0 -> named stage-capchk lines
will expose the next refused op (expected candidates: QSA chain inline path,
fa2 stage tail). Fix by named rejection, iterate. GATES unchanged: capture
line present, ids == p11d10 eager baseline, wall improvement at matched str.

## ROUND (post-p11d10h): walk reaches L3 fa2; mark(0) timing sync killed it (2026-12-22 18:2x)
p11d10h results (logs/p11d10h_a.txt):
- GATES: ids A==B identical (no regression); walk got MUCH further: L0-L2 GDN
  clean, QSA chain graph arm recorded ("chain recorded in step graph"),
  died at fa2 LAUNCH: "operation failed due to a previous error during capture".
- ROOT CAUSE #1: fa2_decode's timing lambda `mark(0)` runs
  cudaStreamSynchronize whenever rep!=null - forward always passes rp.
  The sync sits right after wprobe("fa2 args") -> capture invalidated between
  probe and launch, silently. FIX: mark() returns immediately when
  g_step_cap (timing a recording is meaningless anyway). gemv_quant ~11327.
- FACT (evidence, corrects the STRATA-RULE comment at ~7890): PINNED H2D
  memcpy IS capture-safe here (rcInj at 8339 passed inside the walk at L0-L2).
  Only PAGEABLE host copies and stream SYNCs invalidate.
- wprobe was blind to invalidation: cudaStreamGetCaptureInfo itself ERRORS
  once the capture is invalid; that branch now prints
  "walk: capture probe error after <tag>: <err>". (p11d10i confirmed:
  zero silent invalidations, all refusals named.)
- Defensive (kept): qs_buf/g_qsS statics moved above qsa_pool_reserve and
  g_qsS pre-sized to pool capacity there; qdev_keep graph arm REFUSES
  instead of realloc when rows > g_qsSc. (Pre-pin block at 13540 already
  sized g_qsS to 2048, so this never fires - belt only.)

## ROUND (post-p11d10i): attn_out GEMV autotune refused at L3 - pre-arm added (2026-12-22 18:3x)
p11d10i results: ALL silent invalidations gone ("capture probe error" count 0).
Single named refusal: L3 "qsa tail: attn_out GEMV refused (slot 50 kind 2
rows 2560 cols 6144)" -> walk refuses cleanly, ids still A==B.
- ROOT CAUSE #2: native_gemv_group_dev refuses while capturing if the slot's
  R-variant isn't picked yet; r_pick autotunes with stream syncs. The eager
  decode tail uses host gemv_gpu_group_t, so the attn_output slots were
  never warmed for the DEVICE group GEMV. Token 2 walk = first call in
  capture -> refuse.
- FIX: cuda::native_gemv_arm(slot,kind,rows,cols) (gemv ~7131, .cuh decl) -
  runs r_pick outside capture only. forward.cpp eager attention tail
  (~6566) arms each layer's attn_output on the first eager decode step,
  before the token-2 walk. Numerics untouched (r_pick for kind 2 only
  rates bandwidth into g_tuneY; launch unchanged).
NEXT suspects (named refuse will pinpoint): MoE/router device GEMVs at
first MoE layer, hc device chain internals, anything after L3 attn tail.
ORDER: run p11d10j (built 18:34, exit=0) -> fix named refuses iteratively.

## P11-D REBUILD (2026-12-23) — CURRENT TREE ONLY (owner directive)
OLD PARALLEL GRAPH WORK IS OBSOLETE: g_stepCap/g_stepPin/g_capRec
(graphs.cpp/gemv) do NOT exist in this tree; do not restore old
sections. Work strictly from the current code + logs.

WORKING PLAN (todo mirror, in order):
A. URGENT FIRST — fix ALL lazy allocations (docs/Lazy_Allocs.md §B/§C).
   RULE (owner): nothing may allocate after the arena pin
   (forward.cpp:6573 -> cuda::host_register). In src/cuda/gemv_quant.cu:
   1. Add static bool g_ws_pinned latch; set it in host_register (1959).
      Add ws_grow_refused() once-log helper.
   2. Refuse grow branches (return false):
      iq4_nl_upload (715), nat_xy/pin_xy/nat_upload (1985-2036),
      probe_buf (2603), land_pin cudaHostRegister (3620),
      d_cur_reserve (3648), mt_stage/mt_buf (4469-92), gt_buf (5277+),
      moe_pin_ensure (6234), fa_buf/fa_host (9690-9705), qs_buf/qs_host
      (11413), fd_buf/fd_pin/fd_pin_src (11005-11050), rd_buf/rd_host
      (9287), ht_dev/ht_host (12895), hd_norm_dev (6808), step_upload
      lazy g_stepPin (7471) -> allocate in step_mapped_init (7450) instead.
   3. Pre-reserve what is missing at reserve_workspaces (13050):
      - hd_norm: new cuda::hc_norm_admit(key,host,n) wrapper + forward
        prearm of every L_name(L,"hc_attn")/"hc_ffn"/"output_hc" norm
        (keys used by native_hc_mix/_T at 4714/6609/7168 path).
      - qsa_pool_reserve(12,1025) rows -> max_kv/KP-bounded (cap 9216
        rows = 36864 ctx; graph refuses beyond, P4b/L4b later); add
        pinned cs staging sized from pool rows.
      - qs_buf g_qsS ns -> pool-rows scale (was 2048-fixed: grew
        post-pin when n_vis>2048 — one of the real corruptions).
      - g_qsBM (lazy in qsa_mask_from_pick_dev 12308) -> reserve at
        qplRows+64 once; make the runtime request constant so it never
        grows.
   4. Build; then B.
B. GRAPH CORRECTNESS per Strata docs (docs/Strata_Arch_Decode.md):
   - fa2_decode mark() must not streamSync while the walk captures
     (guard); FNX_FA2_DEC_MIN gate (forward 6403) must not skip the dev
     arm while the walk walks for capture (capture gate: force dev+rep
     during walks).
   - qsa idx chain (10637-10707): capture branch = skip gammas H2D
     (already device-resident after eager tokens), cs tables from NEW
     pinned staging, hostRing/hostPool D2H forbidden -> read g_step
     ring/close in-kernel (new g_step dev-arg variants like rope's),
     remove j==KP-1 special case (always read dev ring tail).
   - score/tau/pick kernels already take n_vis/pos from g_step device
     (11959+); replace baked np/npad args with per-row np_eff =
     min(nvb,np) inside tau/pick/bm kernels; qdev_keep arm: nvmax from
     host must stay < pool rows else REFUSE (walk gate ctx<=pool);
     score grid nb baked from T*n_vis -> fixed capacity under capture.
   - qsa_mask_from_pick_dev bakes n_kv/rank/pre/nt/dense (12330): add
     g_step dev-arg kernel variant for graph use.
   - qsa_kv_row_dev window cell (10624): replace with a fnx_kv_place
     device read of g_step.pos_start (mirror host kv_place chain after
     graph steps).
   - fa2 dev arm baked window base (kv_dev 4096) -> graph arm valid only
     for ctx<=4096 today (kv_dev_reserve(12,4096,544)); keep, gate.
   - per-token: step_upload(ST_ROPE/ST_IDX/ST_FA2) + cs staging writes
     at graph launch time for EVERY token (not just capture).
   - iteratively run FNX_GRAPH_DECODE=1 test_short (bash env prefix:
     `FNX_GRAPH_DECODE=1 AP_TO=180 cmd /c autopilot.bat test_short.bat`),
     read logs for capture/refusals, fix, until capture passes L48,
     then parity gate per AGENTS (ids meaningful, decode KL ~0).
C. Update this file, then COMMIT working tree (owner pre-approved;
   ignore the deleted D10c section — removal is intentional).

## P11-E: per-token parameter rebuild (supersedes the P11-D item list above)

Root cause class (p11d runs 22:13-22:27): graph nodes FREEZE kernel args and
memcpy addresses at capture; the walk still baked per-token values (kv cell,
mask n_kv/rank/nt, pool ring j / close row b) and did pageable H2D inside
capture (gammas, rope cs tables). Also: fa2 buffers were freed after prefill
(fa2_free) -> post-pin re-alloc OOM; dense-rank walk passed q via host.
Fixed: fa2_free skipped when graph decode on; q_dev passed under capture.
fa2 DEVP kernels already read g_step (verified 10331-10333); GDN/HC/graphs
pass L0-L2. What remains = make the QSA indexer/mask/KV-append parameters
device-read, exactly like the rope table already is (Strata: "everything that
varies per window is read from DEVICE memory, never graph params").

Work items (all in gemv_quant.cu + forward.cpp service loop):
1. Step record per replay token: before launching A/B, host writes g_stepMapH
   slots ST_ROPE/ST_IDX/ST_FA2 (pos, n_vis, n_kv, nsplit) via
   step_mapped_host() - zero CUDA calls; csTok/csPool float tables into a
   pinned staging pair (host-authority pow/cos preserved). g_qplFill advanced
   in the service loop (host bookkeeping, keeps future captures valid).
2. idx chain capture branch (g_step_cap):
   - gammas: skip H2D, verify host pointer == the pointer uploaded pre-capture
     (per-qi cache); mismatch = FNX_REJ.
   - ring write + pool close/rope/f16: dev-arg kernel variants reading
     g_step.pos_start (j=pos%KP, b=pos/KP, early-return when j!=KP-1); the
     host j==KP-1 branch no longer decides graph shape.
   - csTok/csPool: host computes into pinned, in-graph cudaMemcpyAsync from
     the pinned pair (legal capture node, re-read every replay).
   - hostRing/hostPool D2H mirrors: skipped under capture.
3. Mask: dev-arg kernel pair (bitmap + mask) reading pos/n_vis/n_kv from
   g_step; dense/nt/pre computed IN kernel; fixed grid over the reserved
   mask capacity, cells past n_kv forced 0.
4. KV append: dev variant places the row at cell=g_step.pos_start inside a
   kernel (window layout is linear in cell, base per qidx is fixed); host
   pool row mirror moved out of graph: service loop D2Hs window -> host
   pool rows after each replay (12x2x544 B, host code).
5. Service loop (forward ~6806): per token pre-launch writes from item 1 +
   post-replay pool-row mirror; walk passes nullptr hostRing/hostPool,
   cell=-1 dev mode, mask dev variant when step_capture_active().
Validation: test_short (capture must build A+B, ids meaningful), then
test_long (graph path at real ctx), parity per AGENTS; then graph timings
vs eager. Only ONE recapture retry stays (already there).

### P11-E status (implementation complete, first walk evidence)

Items 1-5 are ALL implemented (chain dev args + gamma/cs cache, mask dev
pair with fixed window-cap grid, KV place-row kernel + post-replay host
mirror via qsa_token_stage, service loop step_slot_write/gemv pre-reg/
window-cap gate). Exported API: step_slot_write(pos), qsa_token_stage(pos),
kv_window_cap(), gemv_dev_prereg().
p11d walk 23:19 (test_short, capture token 2): L0-L2 pass; at L3 the
device chain, score/pick-keep, device mask, KV place-row and fa2 dev ALL
executed under capture ("fa2 dec: device KV window live (n_kv=55 ns=1
devargs=1)") - the P11-E device-parameter rework works. Only the attn_out
TAIL group-GEMV refused: its autotune plan (g_gdR) never existed because
the eager path never calls the group path for attn_out, and r_pick syncs
so capture must refuse. Fix applied: forward pre-registers every QSA-layer
attn_out plan via cuda::gemv_dev_prereg() right before step_graph_capture.
## P11-G: graph-native MoE (Strata parity) - OWNER DIRECTIVE 2026-12-23
(Historical directive. The split/ ExpertCache port described here was NOT the
decode path - see P11-G CANONICAL PLAN below for what is real and implemented.
The VRAM load order and "no allocation after pin" rule below REMAIN BINDING.)

Owner: the step graph must have ZERO host-side MoE round-trips. Current
A/B split + per-layer host moe_service (router on host D2H, host
bucket/dispatch, host-issued DMA, CPU expert tier) is NOT acceptable for
the graph path. Port Strata's design (verified in
G:/AI/Text/Apps/Strata/src/split/src: engine.cu 929-975, kernels.cu
1241/1837/2114, moe.cuh cache_plan, model.hpp ExpertCache):
 - ONE device kernel chain per layer: k_router_route (router GEMV +
   topk + Job list build on device), k_cache_plan (1 warp CLOCK slot
   plan for window's non-resident experts), k_cache_copy (160x256 kernel
   copies planned experts pinned-host -> VRAM slot, reading host via
   UVA), then the gate/up + down GEMV kernels index the DEVICE pointer
   tables ep_gu/ep_dn ([NL*NEXP] entries pointing at slot memory OR at
   the pinned host copy - reading RAM directly is legal and used as the
   miss fallback). No host touches anything per token.
 - ExpertCache tables (device): slot_of, owner, ref, hand, ep_gu/ep_dn,
   host_gu/host_dn; pools per expert-size; CLOCK eviction; slots
   pre-filled with the HOTTEST experts by routing profile.

VRAM load order (owner, FIXED):
 1. dense weights (fixed), 2. decode head 521 MB (fixed),
 3. MAX possible MoE expert slots, hottest-first (from g_moe_route /
    FNX_QSA profile data), 4. KV window (shrink to fit),
 5. decode scratch (shrink to fit), 6. everything else (shrink to fit).
 "No allocation after pin" rule stands - all of this is sized at init.

Existing assets to reuse (do NOT duplicate): device router top10
(native_router_top10), GPU expert slot pools (moe_down_init/resident),
pinned MAIN arena (44 GiB registered) + packed HOT arena, ring-class
streaming (g_ring_cls), device grouped GEMM (moe_grouped_gemm /
moe_gu_batch_submit / moe_down_batch), profile counts (g_moe_route,
g_adapt_cnt). The CPU arithmetic tier and host bucket/dispatch are
REMOVED from the graph path; eager may keep them until it is retired.

(G1-G6 port order from 2026-12-23 SUPERSEDED - replaced by the token-graph
plan below; kept out to avoid a third competing plan in this file.)

Known follow-up (not a blocker while capture fails): after a REFUSED walk
the eager fallback hits "chain rejected at pos N (fill)" - the walk
tokens' host ring/pool mirrors were skipped by design, so host pool state
is stale for those blocks. Only matters if the walk still fails; the
prereg should remove that failure mode.
Next: build, test_short (expect "graph-step: captured" + meaningful ids),
then test_long (window-cap gate logs if ctx > 4096), parity, timings.

## P11-G FULL-PIN EXPERIMENT + PIN BUDGET WALL (2026-12-24 02:43)

Code changes (all built green, 0 errors):
- IQ4_XS (type 23) added as gu kind 3: moe_gu_swiglu_kernel IQ4_XS branch (block_iq4_xs, c_iq4nl_values; nibble/scale mapping copied VERBATIM from the proven gt_deq kind=3 path at gemv_quant.cu:5244). Needed because the RCO allocation uses IQ4_XS gate/up for blk.47 (docs allocation table: L47 = IQ4_XS; all other layers use IQ3_XXS/IQ2_S/IQ3_S which were already supported). forward.cpp moe_gu_kind maps 23->3.
- moe-graph scan now reports the exact (L,e,reason) when a pair is not addressable.
- Fail-closed graph arm: no eager fallback when FNX_GRAPH_DECODE=1 (owner principle: device graph or fail). Token-1 now CAPTURES immediately (Strata parity, no eager first token; a capture walk runs no kernels, the one retry pays only host-side lazy inits).
- Ring classes NOT reserved in the graph arm (their consumers do not exist); 12-segment slab cap KEPT (owner: revisit after graph works).
- expert_arena.cpp: removed the hard 44.00 GiB "Strata operating point" cap; added FNX_WDDM_HEADROOM_MIB env. test_short.bat now sets FNX_ARENA_PIN_GIB=47 FNX_WDDM_HEADROOM_MIB=256.

Measured (fnx_fwd_20261224_024331.log):
- cudaHostRegister 45.86 GiB OK (was 44.00): the WDDM guard (budget - used - headroom) binds, NOT our cap. "WDDM after pin: budget 47.16 GiB, used 46.91, free 0.25".
- Consequence: arena tail 998 MB stays VirtualLock-only (NOT device-readable) and the hot arena register DIES at chunk 18 (938 MB -> pageable). Budget arithmetic: main span 46.96 + hot copy 2.15 = 49.1 > 47.16 budget. Total pinning budget is the wall; prefix-order pinning cannot cover main+hot.
- moe-graph still declines ("host blob not device-accessible") => graph arm fail-closed error on decode. Test is a controlled failure (exit 0, ids not produced).

PENDING OWNER DECISION (not yet approved - do NOT implement without it):
- Option A (recommended): ROLE-BASED PINNING. At arena pin, skip cudaHostRegister ONLY on the main-arena copies of pairs that are deterministically duplicated elsewhere (top profile ranks covering slab 2684 MB = exactly the VRAM-resident set moe_cache_build picks; plus top remaining ranks within the hot cap = exactly the hot set; these two sets are one prefix of the global profile ranking). Register everything else as per-tensor-slice ranges (registration cost measured ~70 ms/GiB regardless of range count). Graph tables then read: resident -> VRAM slot, hot -> hot-arena pinned copy (mg must be built AFTER hot arena - reorder in moe_cache_build), other -> main (registered). Budget: 42.2 main + 2.15 hot = 44.35 <= 46.1 available, ~1.8 GB margin. APIs confirmed: ModelSpec::build_hot_arena/hot_base (model_spec.cpp:1024+), arena pin logic (expert_arena.cpp:179/580+).
- Option B: keep prefix pinning => ~1 GB of main stays unreadable => graph MoE stays off. Dead end.
- Pagefile change REJECTED by owner (Windows-managed, would break other apps).

Strata reality check on THIS box (strata-iq3_s.log, current runs, drafts DISABLED):
- Their VRAM expert cache is only ~491 slots / 0.95 GiB (auto), hit rate 24-44%; misses: ~35% of them DMA'd to GPU (--pcie-frac 0.35, verify.cpp:2431) + the rest on the CPU pool (layer.cpp:426, expert_source.cpp:3957) - NOT fully GPU-resident.
- ~40 t/s decode without drafts per owner; prefill cold ~1380 tk/s.
- All-GPU (no CPU tier) on our cache sizes is PCIe-bound: ~40% x 480 picks x 2.06 MB ~ 400 MB/token at ~25 GB/s ~ 16 ms floor. Owner believes all-GPU still wins with the hot tier; we measure once pinning lands.

## P11-G OPTION A: ROLE-BASED PINNING - CANCELLED 2026-12-24 (crashed, see PINNING LESSONS)
All Option A code REVERTED to b83220e9 (expert_arena.{h,cpp}, forward.cpp,
test_short.bat clean; baseline re-verified green 05:28). History below kept for
reference only.

Design (approved): in graph mode, do NOT register an arena prefix at startup. At end of
first prefill (moe_cache_build), AFTER the hot arena is built, register exactly the
main-arena bytes of pairs that have no other device-visible copy. Excluded set E =
VRAM-resident set + hot-arena set (~4.8 GB) -> registration ~42.2 GiB main + 2.15 hot
= 44.35 total < WDDM budget (47.16, ~1.8 GB headroom left). Physical RAM unchanged
(span already committed + VirtualLock-ed). Prefill host-copies of E pairs become
pageable (~5% of streamed bytes, acceptable; noted for the prefill phase).

Safety guards (from owner Q&A, all verified in code):
- Lend/restore is safe: rebuild ranks from frozen expert-profile.bin + same budget =
  identical sets (forward.cpp:3563+); prefill never uses graph MoE.
- CPU tier (P11-C/D plan) stays compatible: host reads need no cudaHostRegister.
- Admission guard REQUIRED: g_mg_prot flags E pairs; the P3d tick must never evict
  them (their main copy is host-only). Filter in_cache collection.

APPLIED (uncommitted, on top of checkpoint b83220e9):
- expert_arena.h: register_late decl. expert_arena.cpp: ExpertArena::register_late()
  (page-aligned range, WDDM-budgeted, counts stats, returns bytes) + init(): when
  FNX_GRAPH_DECODE=1 and FNX_ARENA_PIN_GIB UNSET -> prefix target = 0 (role mode).
  Env vars all KEPT (owner rule): FNX_ARENA_PIN_GIB overrides, FNX_WDDM_HEADROOM_MIB respected.
- forward.cpp: g_mg_prot static declaration added (near g_moe_route, ~line 1739).

REMAINING (in this order, next actions):
1. forward.cpp moe_cache_build: move the hot-arena block BEFORE the
   "// ---- P11-G: graph MoE address tables ----" block (hot must exist first).
2. Insert role-pin block before the address-table block: build E via
   moe_lookup||hot_find, g_mg_prot flags, per-pair (g,u,d) byte ranges from
   m.row + tensor nbytes/NX slice sizes, 4 KiB align, sort+merge, ar->register_late
   each range, LOGI "moe role-pin: registered ... GiB in N ranges".
   ONE-SHOT guard s_role_done; failure => address scan refuses (fail-closed stays).
3. mg table walk: non-resident pair with hot_find -> point at hot_base+he->off
   (+gb, +gb+ub); else main (registered). Count nhot in armed log.
4. Admission tick (~line 7540): skip g_mg_prot-set pairs from in_cache.
5. Skip the "pcie probe main-arena base/tail" probe when g_mg_prot non-empty
   (it assumes a contiguous registered prefix - would be misleading).
6. test_short.bat / test_long.bat: remove FNX_ARENA_PIN_GIB=47 line (role mode is
   now the graph-mode default; keep FNX_WDDM_HEADROOM_MIB=256).
7. Build (build.md), owner runs test_short: expect "moe role-pin: registered ~42 GiB",
   "hot arena: registered 2.15 GB of 2.15 GB", "moe-graph: SELF-CHECK exact",
   "graph-step: captured", 32 greedy ids == baseline, tk/s. Then test_long.
8. Commit after green test.

Expected log signature of success: registered 44.3 GiB total, SELF-CHECK exact,
captured graph at token 1 (attempt 2), decode tk/s improvement measurable in
"step dense=... wall=..." lines vs 531 ms baseline.

## P11-G CANONICAL PLAN — TOKEN-GRAPH MoE, 4 tiers (2026-12-24: THE plan, aligned with the real code)
This is the ONLY current P11-G plan; every earlier P11-G plan section is marked
SUPERSEDED. Code names below are actual (src/cuda/moe_graph.cu/.cuh,
forward.cpp moe_graph_body + graph-svc + replay loop). Audit evidence follows
in the PORTING AUDIT section; ARCHITECTURE_ANALYSIS.md 4.3 keeps the Strata
path proof.

DESIGN (source-verified, do not re-litigate):
- ONE graph per token; our g_sgA/g_sgB pair (PLE island eager between = our
  constraint). Ring = seq*NL + L + 1 MONOTONIC across tokens, computed
  IN-KERNEL from mb->seq (never a captured kernel argument value).
- In-graph, per layer (moe_graph_body -> mg_moe_tiers):
  router GEMV group (4 tensors, incl. the 1-row ffn_gate_inp_shexp) +
  top-10 on device + mg_resplan (device residency-table check; ALL-resident
  layers write the plan and the skip word, host is skipped entirely) +
  shared-expert chain (sh swiglu + down GEMV) ->
  wait(flagA >= ring; bounded 20 s; flagE = (L+1)<<8 | ebit) ->
  plancopy (pinned -> g_dp, host-owned fields) ->
  mg_stagecopy_kernel (pinned staging mirrors -> device slots, uint4,
  skip/nstg-gated; a KERNEL, never a copy node) ->
  mg_rowcopy_kernel (pinned CPU rows -> parts, skip isgpu rows) ->
  resident GEMV (plan-bounded, moe_step_gu_dn) ->
  staged GEMV (plan-bounded) -> combine (parts*w + shared*sigmoid).
- ONE FLAG PER LAYER (flagA) - session_run_token shape. flagB/flagR exist in
  the mailbox but are unused (the verify-window A/B/R protocol was dropped).
- Host service (graph-svc): read ids/w/x from the pinned mailbox; classify:
  resident (moe_lookup) -> plan entries only; misses -> up to pcie-frac 0.35
  staged: plain memcpy from hot arena (FIRST) or main arena into the PINNED
  mirrors (mg_stage_hbuf), plan gh/uh/dh + bG/bU/bD; the rest computed on
  CPU (fused-dot, hot-first) into mb->rows; fence; raise flagA ONCE.
  No CUDA call runs in the service path.
- 4 tiers (owner GO): 1 resident VRAM, 2 PCIe-staged (pinned publish +
  in-graph copy kernel), 3 CPU pool, 4 the graph itself.
- ALL allocations pre-pin: gpu_reserve_all computes prearm (5 group names,
  incl. the 1-D sh-gate via n_dims==1) + mg bytes -> reserve_workspaces(...,
  &mi0) -> mg_init (device buffers, pinned mailbox, pinned staging mirrors,
  g_mg_sx, moe_step_ensure). moe_cache_build only arms (upload + SELF-CHECK).
- Self-check fail-closed: top resident pair through proven path vs the
  graph's bounded launch must be byte-identical; any refusal -> eager path.

PARTS + STATUS:
- P1 doorbell + plan + resident + CPU pool, single flag: CODE DONE, testing.
- P2 PCIe staging via pinned mirrors + stagecopy kernel: CODE DONE, testing.
- P3 all-resident skip: DONE (mg_resplan skip word), exercised implicitly.
- P4 CPU-pool parallel workers, cache promotion, fusions: PENDING, only
  after P1/P2 pass ids.
RULES unchanged: no arena/pin changes; hot arena read-first; pcie-frac 0.35
and adapt defaults untouched; tests ONLY via autopilot bats (test_short then
test_long); ids MUST equal the 32 baseline ids.

## P11-G PORTING AUDIT vs STRATA source (2026-12-24, owner: "fix faithful to Strata immediately")
Source read: Strata src/kernels/cuda/native_moe.cu (combine kernels ONLY),
src/core/session.cpp (session_capture_token + session_run_token = the REAL plain-decode
driver), src/kernels/cuda/verify_kernels.cu (wait_flag_ge family).
MATCHES (keep): combine order/weights/shared-gate expression; host loop shape
(ring>=want spin, StreamQuery grace flush ~2ms, 20s timeout, fence then raise flag);
wait kernel *flag >= value; row copy = KERNEL not copy node; bounded GEMV via
device plan (their p_dst/count pattern).
DEVIATIONS FOUND (fixing now - owner approved faithful shape):
1. STRATA PLAIN DECODE HAS ONE FLAG PER LAYER, NOT flagA/flagB/flagR. Their graph:
   moe_hit_select/quantize/moe_hit_grouped (device-side second tier, Q8 hits cache,
   BEFORE the wait) -> doorbell_wait -> host pool() writes CPU results + streams
   weights DIRECTLY into pinned/host buffers -> raise flag -> device does
   copy_from_mapped(parts) + moe_hit_add + combine as graph nodes. NO cudaMemcpyAsync
   of any kind inside the token graph (a kernel, never a copy node; their measured
   reason: copy-engine nodes split the WDDM submission).
   OUR CURRENT CODE ported the verify-window A/B/R 3-flag protocol instead - this is
   the mechanism that carries the 20 s host stall (pageable mmap -> H2D mid-graph).
2. Fix: single flag per layer (flagA). Graph node order per layer:
   resplan+doorbell -> resident GEMVs -> wait(flagA) -> ONE copy kernel
   (mailbox plan mirror -> g_dp host-owned fields; pinned staging slots -> staged
   slots; mailbox rows -> parts) -> staged GEMVs -> combine. flagB/flagR removed.
   Host service = pure memory writes into the pinned mailbox/slots + raise flagA.
   (Pinned staging slots: new cudaHostAlloc regions sized like g_stg*, reserved in
   mg_init = reserve_workspaces = PRE-PIN.)
3. Strata's 2nd tier = Q8 hits cache streamed to VRAM by overlap_main OUTSIDE the
   token + device-side hit_select; not per-token full-precision staging. Our PCIe
   0.35 staged tier stays (owner: "Strata uses PCIe tier, they stream expert caches
   from RAM") but its data transfer happens as the in-graph copy kernel from pinned,
   exactly like copy_from_mapped. Promotion/policy untouched (adapt stays).
4. Strata wait is UNBOUNDED on device + host-side 20 s fault detection; ours keeps
   bounded 20 s wait + flagE (superset, fail-closed same).
ALREADY FIXED TODAY (built, uncommitted):
- ALL token-graph allocations moved PRE-PIN: mg_init called from
  reserve_workspaces(..., const MgInit* mg) - forward.cpp computes mg geometry +
  native prearm (5 group names incl. 1-D sh-gate) BEFORE any rung; selftest x row
  is now g_mg_sx reserved in mg_init (was a post-pin cudaMalloc). Log markers:
  "gpu_reserve_all: graph-moe native prearm ok=", "rw: after mg_init".
- LAZY_ALLOC SCAN (whole tree): moe_graph.cu all allocs = mg_init only;
  graph_step.cu allocs = selftests (ktest) + db_init_all/step_out_init (already in
  reserve); gdn_ab.cu = selftest only (pair_submit alloc-free); gemm.cu gemv_fp32
  DEAD; gpu_mat.cu GpuMat = load-time admit path; verify.cpp/bench.cu not on decode
  path; host_graph_launch.hpp alloc-free; act_pin default OFF. Nothing else post-pin.
STATUS of last full test before this refactor (09:22 binary, mg_init still post-pin):
replay L0..L6 clean, L7 host service stalled 20 s in stage-upload (pageable H2D),
device waitA timed out -> fail-closed. Post-pin allocs now removed; protocol fix (1)
removes the whole pageable-H2D class. Rebuild + test_short after the protocol edit.
NEXT (strict order): (a) implement single-flag copy-kernel protocol (moe_graph.cu +
forward.cpp service), (b) build, (c) autopilot test_short -> ids MUST equal baseline,
(d) test_long, (e) commit.

## P11-G debug: token-graph verifier + resdump (2026-12-24, built green)
CONTEXT: graph MOE replays run (2918 nodes) but decode ids CORRUPT from the first
graph token (248068 loop). Eager ids = baseline exactly. FNX_PCIE_F irrelevant
(owner, twice). All graph-path MoE code (moe_graph.*) is NEW and never was
token-parity-tested -> suspect ANY of it; the plan/kernels/combine were audited
line-by-line against Strata session.cpp/native_moe/moe_hit_*: launch order,
plan indexing (row=dres/dstg pick-index), skip-word handling, one-flag protocol,
combine semantics (eager verified: shared IS sigmoid(rsh.cur)-weighted, forward.cpp
4758 - matches mg_combine_kernel). No bug found statically -> built the tool that
names it instead of guessing again.
NEW TOOLS (env-gated, zero cost when off):
1. FNX_MG_VERIFY=1 - one-shot verifier INSIDE the graph token. moe_graph.cu
   mg_record_capture/mg_record_res: D2H copy nodes recorded right after each
   layer's combine capture that layer's actual inputs/outputs into pinned
   buffers (x, device ids/w, parts rows, blk, shlogit, sho, res-after-layer).
   After the FIRST replay, forward.cpp recomputes per layer, on the host via
   the proven fused_dot path (hot-arena-first, same as mg_service), what every
   expert row and blk MUST be from the RECORDED ids/w/x, and logs
   "mg-verify L<n> parts max=... combine max=..." + "FIRST MISMATCH at L<n>"
   or "ALL layers match ... MoE graph math is correct". Buffers allocated in
   mg_init (PRE-PIN rule kept; MgInit gained HCn for res sizing).
2. FNX_RESDUMP=1 - eager path appends every decode token's per-layer output
   residual to logs/resdump_eager.bin (resdump_row in forward.cpp); the graph
   side writes logs/resdump_graph.bin (token 0, same layout) from the verifier
   buffers. Diffing the two files on the SAME first token finds the first
   divergent LAYER regardless of which part of the layer is wrong.
3. FNX_GRAPH_MOE=0 fix: step_graph_wanted() now declines the whole graph when
   FNX_GRAPH_MOE=0 (log "graph-step: FNX_GRAPH_MOE=0 -> whole-step graph
   disabled, eager pipeline") instead of the old armed-error crash. A/B of
   graph vs eager no longer breaks.
NEXT (strict order): (a) autopilot test_short with FNX_GRAPH_DECODE=1
FNX_MG_VERIFY=1 FNX_RESDUMP=1 -> read mg-verify lines: they name the broken
STAGE (parts-row -> plan/GEMV; combine -> weights/sum; all-clean -> dense
graph body, then diff resdump_graph vs resdump_eager from an eager
FNX_RESDUMP=1 run). (b) fix, re-test until ids == baseline
(1596 1144 310 5707 ... per git logs/test53.txt). (c) test_long. (d) commit.
## Autopilot mode ON
## P11-G RESULT: graph decode CORRECT (2026-12-24 16:35)

Token parity achieved on both tests, graph == eager, bit-identical:
- test_short FNX_GRAPH_DECODE=1: 32/32 ids == eager baseline (16:34 run).
  Earlier 30/32 drift at token 18 was NOT reproduced after the QSA fix +
  arrive() rewrite; graph path is deterministic now.
- test_long (3416-token prompt): graph and eager both complete; answers
  coherent and grounded ("...archive keeps three LED...").
- MoE 4-tier verifier (FNX_MG_VERIFY=1): res 0.0, stg <=2e-7 (host-dot
  noise), cpu 0.0 on ALL 48 layers. The graph MoE math is bit-exact vs
  the host reference.

Fixes this milestone (all in-tree):
1. moe_graph.cu mg_doorbell_kernel: loop bound max(K,E) -> K+E. The last
   K=10 floats of every FFN input row were NEVER published to the mailbox
   (carried the previous replay tail) -> CPU-tier rows subtly wrong,
   deterministic. THE root cause of the graph token corruption.
2. mg_svc_arrive: removed the "graph ended" stream-idle heuristic (the
   launch lives on HostGraphLaunch's worker thread; an idle stream proves
   nothing). Completion evidence = mailbox ring/doorbell/skipw only;
   failure = 25 s deadline. In-graph waits are bounded (flagE) so the
   graph can never hang unobserved. Per-iteration cudaStreamQuery kept
   (Strata session_run 195/287 pinned-visibility rule).
3. gemv_quant.cu fnx_qsa_pool_close_dev_kernel: RING INDEX BUG - ring is
   a QPL_KP-slot circular buffer but the kernel read
   ring + (pos/KP*KP)*QPL_ID as if linear: every pool row b>=1 was
   computed from garbage (gamma/pool regions) since that kernel existed.
   Only bites above the 2051-token dense-exact boundary - this is why
   every short test passed and test_long refused ("device arm refused":
   the qsa_idx_dev_selftest failed -> g_qsMaskOk=0 -> window arm off ->
   non-keep arm refused at 3416). Selftest replicas now stage rope cs via
   qpl_cs_pin (production path). Both selftests PASS:
   "qsa idx chain selftest: PASS (144 tokens x 4 arms)",
   "qsa mask dev selftest: PASS (8 ranks)".

PERF BASELINE (the open problem, P11-G2):
- eager decode: wall 90-103 ms/token (sum~65: dense 28 + moe 34 + gdn + head).
- graph decode: wall 297-350 ms/token, "gap" 295 ms. Measured phases inside
  mg_service: work=5.1 ms/layer x 46 = ~235 ms. Node order makes it fully
  serial: doorbell(L) -> wait(flagA L) -> stagecopy/rowcopy/GEMVs(L);
  the L+1 doorbell cannot ring until flagA(L), so service work never
  overlaps anything. eager hides the same cost in an async pipeline.
NEXT: study Strata overlap (overlap_main.cpp, their wait placement) then
pipeline service work; keep 32/32 parity as the gate.

## P11-G2: STRATA OVERLAP IMPLEMENTED (2026-12-24 17:06, built green)

Strata study (session.cpp session_loop 590-840, graph.cpp CapturedGraph):
their decode graphs are PER LAYER: pre[l] = dense+router+doorbell-ring,
post[l] = MoE combine + rest of layer. There is NO in-graph wait. The host
loop: launch pre[0]; per L: spin the mailbox until pre[l] RINGS (returns
MID-GRAPH - "the overlap"), enqueue hit-tier (VRAM-resident) expert
kernels dynamically (HitPhase::Launch), run pool() for the non-resident
experts ON THE CPU WHILE THE GPU RUNS THE RESIDENT GEMVs, copy y_miss
H2D, launch post[l], immediately launch pre[l+1]. Overlap = max(CPU pool,
GPU resident GEMV); everything else is a genuine serial chain (FFN output
feeds L+1). pool() itself is a parallel worker pool. Their own
rings_mid_graph/ms_host counters measure exactly these two intervals.

Our port keeps the whole-segment graphs + flags (bit-exact P11-G path) but
changes the ORDER exactly once per layer, same semantics:
1. moe_graph.cu mg_resplan_kernel: now builds the COMPACTED resident
   segment of the DEVICE plan for EVERY layer (ballot+popc compaction,
   dres[c]=lane, nres always valid) - not only the all-resident skip case.
   Values identical to the host tier-1 classification (verifier already
   proved res tier parity), and the skip path already used these fields.
2. mg_moe_tiers: resident GEMVs moved BEFORE the wait(flagA) node.
   Graph order per layer: router -> resplan+doorbell(RING) -> resident
   GEMVs -> wait(flagA L) -> plancopy -> stagecopy -> rowcopy -> staged
   GEMVs -> combine. The service thread arrives at the ring and does its
   ~5 ms of CPU work WHILE the resident GEMVs execute on the GPU.
3. forward.cpp mg_service: Strata pool() shape - staged-plane memcpys and
   fused_dot CPU rows are collected as jobs (single-threaded pointer
   resolution), then run on the engine's WorkPool (parallel_for,
   <= nt workers, one flagA after the join). Per-job targets are disjoint
   (own pinned mirror slot / own mailbox row); dot order per row is
   untouched -> bit-exactness must hold: test gate is 32/32 short parity.
Expected effect: per-layer cost becomes max(CPU service, resident GEMV)
instead of their SUM, and the ~5 ms service itself shrinks by the pool
fan-out (~6 rows x fused_dot).
RESULT (measured 17:09/17:14 runs, 32/32 parity both): wall 297-350 ->
130-205 ms/token. The overlap is real but the chain
doorbell(L) -> rows/stage(L) -> flagA(L) -> GPU stays the critical
path: host service ~45-55 ms/token (400+ CPU fused_dot rows + 16-32 ms
stage copies) + GPU 75-96 ms, only partially overlapped. STILL SLOWER
than eager (87-103). The infrastructure (compact device plan, GEMVs
before the wait, pooled service) is correct and is the base P11-H
needs; see P11-G2b below for the dead-admission bug this exposed.

## P11-G2b: ADAPTIVE ADMISSION WAS DEAD IN GRAPH MODE (fixed 12-24 17:42)

Graph runs logged "moe adapt: 0 swaps / 0 tries, 0 classes, 2326
unclassed" since P11-G: the P3d admission silently did nothing.
Three independent causes, all fixed:
1. Counting: g_adapt_cnt was only accumulated inside the eager MoE
   walk (forward.cpp ~3993), which never runs in a graph step. Fix:
   mg_service accumulates every pick with identical semantics
   (use_cache, per-pick, per-layer).
2. Classes: g_ring_cls is the size-triple pairing table the tick's
   cls_of uses; it was only registered when ring_wanted, and
   ring_wanted = pcie_tier && !graph_moe -> empty in graph mode ->
   "0 classes, 2326 unclassed". Fix: class registration is now
   unconditional in moe_cache_build; only the 4-per-class ring SLOT
   allocation stays behind ring_wanted. All ring consumers are gated
   on g_ring_ok (still false in graph mode) -> no other behavior.
3. Latent: cuda::mg_res_set had ZERO callers - cache swaps never
   updated the DEVICE residency tables resplan/mg_service classify
   with. Fix: the swap path zeroes the evicted cell and publishes the
   admitted cell when graph is armed (tick runs after logits, before
   the next forward_run -> the next replay sees both tables updated).
Post-fix measurements (same build, exe 17:42):
- test_short graph: ids 32/32 == baseline; adapt 1->8 swaps/token;
  resident hits 33 -> 121/480 within 32 tokens; wall 126-148 ms.
- test_long graph (3416-tok ctx): hits 97 -> 151 -> 201/480 (42%,
  Strata-level steady state); ids coherent, match the old eager long
  ids to step 7 then normal decode drift; wall 144-199 ms (GPU chain
  grows with QSA/GDN at long ctx).
- eager regression (graph OFF = default): wall 87-93, ids 32/32 ==
  baseline, adapt live (4 swaps/token) - unchanged vs baseline.
KEY STRATA GAP -> P11-H: our tier-2 pays TWO moves per pick
(arena -> pinned-mirror host memcpy, then H2D into a VRAM stage slot).
Strata's PCIe tier is ZERO-COPY: "further 16268 read by GPU via PCIe"
- their GEMV kernels read pinned host experts directly over PCIe, no
staging (their whole arena is pinned, pinned.cu). Ours: hot arena
(pinned, 2326 experts) + main arena (unpinned). P11-H: device GEMV
path over hot-arena pointers for tier-2 picks; keep the staged path
only for main-arena misses; evaluate the same for eager mode.

## STRATA GRAPH/ADAPT RULES (read from their code 2026-12-24 - follow these, no invention)

Sources traced: src/core/session.cpp:843-905 (session_capture_token),
src/program/generate.cpp:10262-10346 (d_res/host_res), :14100-14160
(res_sync), src/kernels/cuda/verify_kernels.cu:662/771 (res_patch),
include/strata/core/adapt_async_default.hpp, src/program/adapt_decay_test.cpp.

1. CAPTURE NEVER HAPPENS DURING DECODE. The whole token graph (all 48
   layers: block_layer_pre[l] -> moe_hit_select+resident GEMV ->
   doorbell_wait -> copy_from_mapped -> block_layer_post[l]) is captured
   ONCE, after prefill and BEFORE the decode loop starts (generate.cpp
   10339-10347), on a dedicated freshly created stream. `if (tg.captured)
   return true;` - one capture per process. We do NOT do this yet: our
   token graph captures inside the FIRST decode forward. Consequence:
   every one-time probe (autotune, verify, R table, lazy buffers) must
   already be warm before capture - Strata's are, because PREFILL runs the
   SAME block_layer code first and warms them. Our decode-only shapes
   (T=1 GEMV groups like the L0 HC mix kind=5 cols=10240) have NO prefill
   counterpart - they must be pre-warmed explicitly or never probed
   inside a capture.
2. CAPTURE FAILURE IS FATAL, NO RETRY. generate.cpp returns 1 on capture
   error. (Our old "retry once" was our invention - REMOVED 12-24: any
   refusal marks refused + fails the graph path; fix the lazy side
   effect instead.)
3. NO SYNC / D2H / OTHER-STREAM WORK INSIDE A CAPTURE. Empirical (our
   engine, twice): multi_verify's stream-sync + D2H on the capturing
   stream AND a side-stream launch from the capturing thread both give
   cudaErrorStreamCaptureInvalidated. Rule: cudaStreamIsCapturing ->
   take the bit-exact safe path, do not probe, do not cache.
4. DEVICE RESIDENCY TABLE SYNC = BATCHED PATCH KERNEL FROM MAPPED MEMORY.
   host_res (int32 slots, NL*NX) -> d_res on device. Swaps mark
   res_dirty_idx; at window end res_patch_kernel reads {idx,value} pairs
   from cudaHostAlloc(MAPPED|Portable) and writes the device table, on
   the stream the graph replays on. >16384 pairs or no mapped memory:
   full-table re-upload. NEVER a per-cell sync memcpy.
   (Ported as mg_res_patch/kMgResPatchCap in moe_graph.cu - 12-24.)
5. ADAPT PARAMS (owner's Strata config, keep identical): --adapt-every 1,
   --adapt-swaps 160, --adapt-decay 0.97 (clamped 0..1, invalid -> default),
   STRATA_ADAPT_FETCH=2: admit when routed-count >= 1.00 AND >=
   victim.count+0.5, matched by size CLASS (exact gate|up|down triple) so
   freed slots always fit; counters decay *0.97 per window, candidates
   class-ordered, round-robin across classes, tries capped per window.
   Ticks/patches run BETWEEN decode windows, never mid-graph.
6. PCIe TIER IS ZERO-COPY: their expert arena is fully PINNED (pinned.cu)
   and the GPU reads non-resident experts DIRECTLY over PCIe inside the
   kernels ("further 16268 read by GPU via PCIe") - no staging copies.
   P11-H target for us (hot arena is pinned; main arena is not).
7. copy_from_mapped is a KERNEL, not cudaMemcpy: "a copy-engine node
   splits the WDDM flush" (their measured 67 flushes/token). Keep copy
   work on the compute stream via kernels.
 8. ADAPT_ASYNC (their self-measuring async-swap tier, adapt_async_default
    .hpp): only worth it when the swap wait is >=5% of a window; measure
    64 windows blocking, trial 64 async, revert if >2% slower. Our swap
    uploads are already stream-async - revisit only if graph-svc work=
    shows the tick blocking windows.
 9. CAPTURE-SAFE IS A HARD RULE for every function reachable from the
    captured walk (the walk IS the decode path in graph mode). Forbidden
    inside a capture: cudaMalloc/cudaHostAlloc, stream/event sync,
    blocking cudaMemcpy, autotune/rate/verify probes, nested BeginCapture,
    any first-call setup. Required pattern:
    (a) one-time init must be MEMOIZED and PRE-WARMED before capture -
    the warm list now: gemv R tables + group slots via gemv_dev_prereg
    (attn_out, attn_qkv/attn_gate/ssm_out, the 5 MoE names) and
    native_hc_mix_dev_warm for all 96 chain mixes (hd buffers, norm dev
    upload, R/multi decisions, subgraph build - all eager), plus the GDN
    device one-time inits (gdn_dev_acquire/load/load_gate/ab_bind per
    layer);
    (b) if a probe still hits a capturing stream, answer from the
    persisted table / safe default WITHOUT caching (r_pick, mc_r_pick,
    multi_decide do this now);
    (c) graph builders (gdn chain/body, hc chain) must INLINE enqueue
    when g_step_cap (never BeginCapture under a capture);
    (d) when adding anything to the walk ask: "does this allocate, sync,
    or probe on first use?" - if yes, add it to the warm list.
    gemv_quant.cu's comment "the first call is always uncaptured" is the
    invariant the engine must enforce; graph decode had broken it (the
    "capture INVALIDATED ... state=2" refusals, 12-24).

## P11-G2b: L3 fa2 REFUSED - QSA head chain never engaged under capture (12-24 19:47)
Progress ladder (each fix exposes the next stage): L0 mix/GDN fixed,
device router fixed (router_ensure+pin_xy back in reserve), walk now
reaches L3 (first full-attention layer) and dies with
"qsa attention host body, no fa2 dev arm L3" + "fa2 dec: device path
REFUSED (n_kv=54 ns=1)".

Root cause: the QSA head device arm (native_qsa_head_dev) was NEVER
reachable: attn_q/attn_k/attn_v slots were not pre-registered (same
class as the GDN qkv/gate bug), so the walk silently fell back to the
host/CPU path and fa2 got q_dev=null (FNX_REJ "fa2 graph args ...
qdev=0"). Also latent first-call state in that function: qsa_split_norm
selftest + rope_dev_selftest SYNC, qsn_w_row lazily H2Ds the q/k norm
rows, and g_qsn_ok/rope_dev_ok start at -1 (selftests run at first
call, INSIDE the capture would poison it).

Fixes applied (19:41 + 19:47 builds):
1. forward.cpp reserve region: pre-register attn_q/attn_k/attn_v slots
   AND run native_qsa_head_dev ONCE eager for every QSA layer (warm
   norm rows + selftests + r_pick plans). Verified: log shows
   "qsa head warm: 12/12 layers" (12 = all full-attention layers).
2. fa2's silent refuse sites now name themselves (step_upload ST_FA2,
   merge launch) - fa2_decode had three bare "return false" exits.
3. Walk instrumented: capchk("after QSA head"), capchk("before fa2"),
   fatal capchk("after fa2") - next refusal names the exact stage.
 STATUS (19:48 run): "after QSA head" PASSED (head warm worked); the
 invalidation is between head and fa2 = the SCORER region: with the
 indexer chain rejected (indexer.q_proj/k_proj slots not preregistered)
 the walk falls to qsa_score_pick_dev_POOL, which D2Hs the pick and
 cudaStreamSynchronize - a bare sync = capture poison.
 FIX (19:56 build): extended the QSA warm - pre-register indexer.q_proj
 / indexer.k_proj, run qsa_idx_dev_chain once (arms gamma + pool
 mirror), then qsa_score_pick_dev_qdev_keep + qsa_mask_from_pick_dev
 exactly as the walk's window_ok arm. Audit result: chain, keep and
 mask are capture-safe BY DESIGN (host mirrors guarded by g_step_cap,
 slack bufs, fixed grids); only the non-keep score arms sync.
 19:57 run: "idx chain 12/12" but keep+mask 0/12 - expected: warm is
 EAGER so kv_dev_ready needs fill=n (54) but only 53 rows exist before
 the current token; during CAPTURE it needs n-1 and passes. No lazy
 state in keep/mask (all buffers reserved), so warm skipping them is
 harmless. The REAL 19:57 poison: qsa_kv_row_dev lazily runs
 qsa_kv_selftest() on FIRST call (statics g_kvq_ok<0) - kernel +
 cudaStreamSynchronize INSIDE the capture = "INVALIDATED at L3
 before fa2". Same pattern audit: rope_dev_ok/qsn_ok (warmed by the
 QSA head warm), fa2_dev_ok (set at reserve) - only kvq was missing.
 FIX (20:11 build): cuda::qsa_kv_gate() runs the selftest in the
 pre-capture warm right after the GDN warm (g_gd must be live).
  Added capchk("after kv append") to name any residual case.

 ## P11-G2b MILESTONE: FIRST-TRY GRAPH CAPTURE WORKS (12-24 20:12)

 test_short with FNX_GRAPH_DECODE=1: NO refusals, NO retry, NO eager
 fallback. "graph-step: captured (55 + 2789 nodes, split at PLE layer 1,
 48 boundary waits)" at the first decode token; every following step
 replays ("graph launch A/B", mode=2). kvq selftest PASS pre-capture,
 "kvq dev: device row quant active" inside the graph.
 ids (28 steps to EoS): 1596 1144 5707 310 1156 328 5834 3158 14235
 1534 4087 13 8722 40719 13 198 248069 271 12675 0 2500 628 353 1438
 488 3242 30 248046 = "We need respond to the user "hi". Need final
 answer. Simple greeting. Hi! How can I help you today?" - fully
 meaningful, semantically correct (parity rule: ids not corrupt).
 Diverges from the old eager baseline at step 2 (both continuations
 valid; GPU numeric path differs - acceptable for decode per parity.md).

 ROOT CAUSE CHAIN (all the same bug class, all fixed): every function
 on the walk armed lazy first-call state INSIDE the capture (alloc /
 SYNC / probe): mix chain, GDN acquire/load/gate/ab, router_ensure,
 pin_xy, qsa head (+selftests+norm rows), indexer chain (+gamma),
 qsa_kv_selftest (the LAST poison: qsa_kv_row_dev's lazy gate SYNCed
 inside the capture = "INVALIDATED at L3 before fa2").
 NOTE: warm keep+mask 0/12 is EXPECTED (kv_dev_ready eager needs
 fill=n which only exists after the current token; during capture the
 need is n-1 and passes). No lazy state in keep/mask - reserved.

 test_long CONFIRMED (20:19): captured 55+2873 nodes first try, zero
 refusals; ids coherent ("...how many ledgers does the archive keep?").
 QSA pick/keep/mask arms under graph: PASS. Committed 24ebd871b3.

 ## P11-G2c: A/B GRAPH vs EAGER (12-24 20:33) - GRAPH IS SLOWER, WHY

 Same binary, defaults only (FNX_POOL_SPIN stays 0 per owner ruling -
 the earlier spin=200000 numbers are kept below as mechanism probes).
 test_short, wall = the engine's own "fwd: step ... wall=" diag:
   eager, defaults:              med 96.3 ms  (min 87)
   graph,  defaults:             med 151.2 ms (min 137.7)
   graph,  spin=200k (probe):    med 92.7 ms
   graph long spin=200k (probe): med 139.9 ms
 Graph diag per step: "dense=0.3 sum=1.9 wall=149.7 gap=147.8 |
 layerloop=0.0 ms" - the GPU replay is NEAR-FREE, launch overhead is
 truly gone. The whole regression is the HOST HANDOFF:
   "graph-svc arrive=75.99 work=62.87 (stage=47.58 rows=249) tiers
    res/cpu/stg=54/426/156"
 1) arrive=76 ms: the MoE service thread wakes late - the general pool
    sleeps at spin=0 and every boundary doorbell pays a wake;
 2) work=63 ms is SERIALIZED between graph segments (48 waits): eager
    pipelined the same 60 ms of MoE CPU rows UNDER the GPU dense work;
 3) 76 + 63 ~= 139 = wall. Proof of mechanism: hot workers (spin probe)
    restore parity (92.7 vs 96.3).
 CONCLUSION: graph decode pays only when the MoE host handoff is gone.
 Fixes (in order, NO env workarounds):
  a) dedicated always-hot MoE service executor (Strata keeps its
    overlap threads hot - overlap_main.cpp; copy that model);
  b) EARLY service start: the router row for layer L exists in the
    graph before the wait; the boundary wait must be a JOIN of work
    already started in parallel, not a START;
  c) P11-G3 device-resident MoE: removes the handoff entirely - the
    actual payoff of the whole-step graph.

## P11-G4: STRATA GRAPH/MISS AUDIT + ADMISSION REPAIR (12-24 21:30)

Traced Strata's decode to the end, per owner instruction. Findings,
each with file:line:
1) Strata decode for a NATIVE (IQ3_S) pack never computes experts on
   the single-token path: expert_pool_dispatch REFUSES native packs
   (expert_source.cpp:4804 "the single-token expert path does not take
   a native (IQ) pack"). Their decode runs verify WINDOWS with a suffix
   draft (verify.cpp + expert_pool_dispatch_multi); the single-token
   session_loop is the non-native path.
2) The tier split is EXACTLY what we already do: kind per entry
   "-1 CPU, 0 VRAM, 1 PCIe" (expert_source.cpp:4994); PCIe share =
   (nmiss * pcie_num)>>8 = 35% OF THE MISSES (not of all picks); the
   rest of the misses is CPU work, run beside the GPU ("the copy
   engine, beside the CPU's work"). So the CPU tier is Strata-faithful;
   do NOT move all miss compute to GPU (their own measurement:
   expert_source.cpp:3961 the GPU PCIe share was NOT faster than CPU
   on the RTX 5070).
3) With STRATA_ADAPT_FETCH=2 (owner config; same as our FNX_ADAPT_FETCH)
   the PCIe share = the MOST-ROUTED misses (usage-ranked), and each
   fetched expert is ADMITTED on the fly (fetch_admit, :5141-5170):
   swap the most-routed miss against the least-routed resident the
   window does not route, DMA the blob into the freed slot, update the
   residency tables (res_dirty). Admission rides the PCIe traffic.
4) packs/iq3_s (owner find): native_experts.txt = per-expert contiguous
   blobs (offset blob_bytes + internal g/u/d offsets, 512/layer,
   50.29 GB) read in place - no per-token repack; dense.bin = pre-packed
   dense weights (native_dense.cpp), one load. Their GGUF *is* the arena.
   No per-token cost for us today (we read GGUF-layout rows), but the
   blob-contiguous layout is the right format when the graph-MoE streams
   more; note for P11-G3.

ROOT CAUSE of "0 swaps / 0 tries" (why hit rate never moved): our
adaptive tick's swap-in candidates were restricted to hot-arena members
(m.hot_find). The hot arena (1047 calibration-ranked experts) is
already inside the 1279-slot resident seed -> candidate list always
empty -> tries=0 every tick. Strata's candidates are the usage counters
themselves (any non-resident expert with count>0, most-routed first);
hot arena is only a READ SOURCE.

FIX APPLIED (forward.cpp tick, ~8426/8492/8501/8543):
- candidates: any non-resident (L,e) with count>0 (class-matched as
  before); hot.cnt >= 1.0 and hot.cnt >= cold.cnt+0.5 gates kept;
- upload source: hot arena when present, else the registered main-arena
  rows (3 plane uploads) - read order unchanged (VRAM -> hot -> main).
Expected: real swaps from token 2 on, tier res/ hits rise, graph-svc
work= + arrive= shrink as misses shrink. VERIFY NEXT RUN: "moe adapt:
N swaps" N>0, tiers res/cpu/stg shift, no KL blowup (parity: ids).

Not done (deliberate): CPU->GPU for all misses (Strata says no, and
bandwidth math says no: 636 rows x ~2 MB/token = 1.27 GB/token > PCIe
budget); grouped native CPU kernel (their native_grouped_parity -
candidate P11-G6 for the 63 ms rows); suffix-draft windowing
(P11-F, amortizes doorbells + dedups rows).

## P11-G5 IQ3_XXS q8_K port - CORRECTED (2026-12-24, applied)
Claim "our IQ3_XXS is the 98 B variant Strata's kernel cannot decode" was
WRONG (misread from the FP32 TQ path). Facts: gguf type 18 = 98 B blocks
(2 d + qs[64] + 32 B sign words) = standard llama.cpp IQ3_XXS layout;
our FP32 vdot_iq3_xxs already decodes it with the same
llamaquant/iq3_grid + per-32-values (0.5+ls)*0.5 semantics as ggml. The
first hand-written port failed selftest ONLY because I hand-modified the
kernel (wrong superblock loop bound + dropped 0.25f factor).
- Re-ported VERBATIM from Strata's pinned ggml-cpu
  ggml_vec_dot_iq3_xxs_q8k (quants.c:3260, AVX2): 8 superblocks of 32,
  sign from q8_esigns[(aux>>7k)&127] via _mm256_set_epi64x, scale
  (2*(aux>>28)+1), accum + final 0.25f.
- vdf_q8_selftest now covers t=18 (98 B rows, n=512): PASS.
- ktest bench, real row shapes (2560 cols, 64 MB):
  IQ3_XXS 0.38 -> 0.21 us/row = 1.80x; IQ3_S 0.43 -> 0.30 = 1.43x;
  IQ4_NL q8_0 5.7 vs 5.6-6.0 GB/s = NO gain -> down rows stay FP32
  fused kernel (vdf_q80_* kept as measured-and-rejected reference only).
- Engine (forward.cpp mg_service): q8_K gate/up path RE-ENABLED for any
  supported weight type (18/21) with n%256==0; activation quantized once
  per layer-token (~9 us, amortized over 1280 rows); down rows stay on
  fused_dot FP32. Log line "q8_K integer gate/up path armed" on first use.
- Expected: gate/up dots on CPU-resident rows 1.8x; per layer
  (0.38-0.21) us * 2 dots * ncpu_rows~86 - 9 us quant ~ +25 us/layer,
  ~1.2 ms/token. Real gain proportional to the cpu-row count. MEASURE on
  the next decode wall.

## P11-G6 DECODE WALL ANATOMY + ORDERED NEXT STEPS (2026-12-24 23:55, evidence-locked)

MEASURED (test_short with graph, correct ids; per-step med wall 137-156ms):
- graph path itself healthy: capture 55+2873 nodes, refused=0, ids meaningful
  at 53-tok AND 3416-tok prompts (test_long exit=0, ids ok).
- decode wall split per token: graph-svc arrive=70-100ms (48 windows,
  ~1.5ms GPU-before-window each), work=40-75ms (pool rows=63-145ms AGGREGATED
  over up to 3 worker threads, stage=5-20ms). dense/head/gdn host time ~0.
- tier mix (matches Strata policy): res 211-319, cpu 164-327, stg 41-90 picks.
- NEW ktest bench (bench_scattered, full gate/up/down expert triplets at
  RANDOM offsets = the engine's real access pattern):
    FP32: 486 us/expert | q8: 287 us/expert (kernel gain holds: 1.7x)
  The earlier 4.6 GB/s was SEQUENTIAL-stream locality; scattered random 175KB
  blocks across the 98GB arena run at ~0.6 GB/s (TLB + prefetcher reset).
  CONCLUSION: the CPU tier's 287us/expert is NOT a kernel bug - it is
  memory-locality-bound, and it reproduces the engine's rows= counters 1:1.

IMPLICATION: CPU tier arithmetic optimizations (q8 helped 1.7x, is shipped)
cannot close the gap to 30+ t/s: 200-300 CPU experts/step * ~0.3-0.5ms =
the wall. Strata's margin comes from computing streamed experts ON THE GPU
(their census: 36-40% VRAM-hit + 19-22% "read by the GPU over PCIe", CPU is
a small remainder). We must move the miss tier to the GPU.

ORDERED PLAN (this supersedes any earlier P11-G to-do list):
1. [P11-D close-out, small] graph_replay census line (gate item, missing);
   verify-width capture T=2/4/8 + commit graph (P11-F dependency, Strata
   capture(T) families). Optional: G=2 two-group split later.
2. [P11-E core, BIG - this is the speed item] device MoE for the MISS tier:
   graph MoE batch kernels take host-mapped (cudaHostRegistered arena) expert
   pointers directly for misses (Strata d_ptrs / "read by the GPU over PCIe"),
   instead of CPU-computing them. pcie-frac becomes the stream budget, CPU
   tier = fallback only. Keep the existing staged-VRAM path as the pinned
   variant. Validate against eager on resdump + selftest; then A/B wall.
3. [P11-F] suffix/ngram drafter + verify widths + accept economics
   (Strata --spec 4 = suffix draft, weightless; served tk/s x~1.5-2.5).
Do NOT re-litigate pool/wake/admission tuning - hot-hold (20ms) is in,
wake lines gone, remaining pool time is real memory work.

## P11-G4b GPU-side format audit (2026-12-24, superseded by P11-G5 above)

AUDIT answer to "is Strata's GPU side fp32 or q8": traced their decode
kernels (native_mmvq.cu = the real graph decode GEMV path):
- Dense weights: Q8_0 packed (native_dense.cpp STRATA_HC_Q8=1) - we ALREADY
  match this (P3e quantize_bf16_to_q8_0 + gemv_q8_0_{T,R,MC}).
- Activations on GPU: fp16 half2 (llama.cpp-style). NOT worth porting for
  us: our GEMVs are weight-bandwidth-bound, the x-vector is L2-resident;
  fp32->fp16 activations change nothing measurable.
- CPU expert path: integer q8_K activation + vpdpbusd/maddubs
  (their s2_gemv_q8.cu header states this outright). THAT was the gap.

PORT-BENCH MEASURED (fnx_ktest, Strata iq_avx2 Fmt32<121> +
row_dot_ggml_one NT=1 vs our vdot_iq3_s, same 64 MB IQ3_S stream):
- ours fp32-act: 0.43 us/2560-col row, 2.5 GB/s
- Strata q8-act: 0.30 us/row, 3.8 GB/s = 1.43x
- q8_K quant of x: ~14 us ONCE per layer-token, shared by all rows
- expected: svc rows 150 -> ~105 ms/token (work= down ~30%)

APPLIED (this build):
1. src/cpu/vec_dot_avx2.{h,cpp}: vdf_q8_{dot_supported,bytes,quant,dot} -
   verbatim port (Fmt32<121> gather decode + maddubs/madd row_dot_121,
   iq::iq3s_grid). vdf_q8_selftest(): integer dot vs vec_dot_fused fed
   the DEQUANTIZED activation, rel<1e-5 - proves gather/shift/sign/scale
   wiring against the bit-exact reference. Wired into fnx_ktest: PASS.
2. forward.cpp mg_service: q8_K path for all IQ3_S expert rows (gate/up
   vs xq8 quantized once per layer; down vs per-expert hbq of the
   SwiGLU intermediate). Other types keep the old fused_dot path.
3. thread_pool.h P11-G5 hot-hold: WorkPool::keep_hot(us) - workers poll
   until the armed deadline instead of parking after the fixed
   20000-pause budget; mg_service re-arms 3 ms per layer (Strata
   pool.cpp keeps its expert pool hot between layers). Kills the
   2-20 ms/layer condvar wakes (46 ms/token, the "pool: slow wake"
   lines + the spin=200000 A/B). FNX_POOL_SPIN default untouched.
4. fnx_ktest qsa idx chain selftest: pre-warm step_mapped_init(). The
   chain feeds step_upload which REFUSES post-pin allocation (correct per
   the lazy-alloc rule); the test never armed it. Now PASS 144 tokens.

VERIFY NEXT TEST (test_short then test_long):
- ids meaningful (q8 changes numerics at their level; parity rule applies)
- graph-svc work= phase must DROP (rows ~105 vs 150 ms); "pool: slow
  wake" lines gone; wall target 139 -> ~100 ms/token median.

## Autopilot mode ON
:::
You are running in autopilot mode. Read autopilot.md and run it after building test bat file.
You will NEVER pause or stop working in the autopilot mode. Work until all items in the
docs/MAIN_PLAN_v8.md are finished. Keep this section ALWAYS at the tail of progress.md
:::


## P11-H VERIFICATION WINDOWS (verify-width capture T=2/4/8 + commit graph) - DESIGN (2026-12-25, owner-ordered)
Goal (P11-F dependency): a T-row window (1 accepted + T-1 draft tokens) runs as ONE graph
capture per width T in {2,4,8}; per-row argmax in-graph; a per-width COMMIT graph applies
the accepted prefix r to persistent state. Strata's Verifier (verify.cpp) is spec-only -
traced: normal Strata decode uses session.cpp per-layer graphs. We adopt their STATE
DISCIPLINE only (not their code): "the window never mutates live state; per-row inputs are
staged; the commit advances the accepted prefix." T=1 keeps today's self-commit graph
(unchanged, works - don't touch that path).

Shape (our infra, per capture_commit:2930-3070 reading):
1) WINDOW graph (family T): walk with T rows; positions ALWAYS device-derived:
   pos(row t) = g_step.pos_start + t (g_step single base is enough - rows are contiguous).
   - rope/indexer: per-row tables (pos+t) - extend table kernels with row dim.
   - QSA head/indexer chains: per-row IQ/IK + rope; KV rows written to window cells
     (cell = pos_g + t) - already cell-indexed, needs t dim only.
   - indexer POOL: window must NOT append to the live pool; it stages idx_raw rows into
     [qi][T] slots (window-start tail snapshot taken by host BEFORE launch).
   - score/mask: per-row mask rows (nm=T*n_kv already sized), per-row score/pick nodes.
   - GDN: fnx_gdn_step_T (already T-row, sequential-in-kernel) BUT live state must stay
     untouched during the window: window stages per-row q/k/v/gate/beta into per-layer
     row buffers; a gdn_step_T variant reads row-count r from MAPPED memory (rows >= r
     no-op) and runs in the COMMIT graph instead.
   - MoE: doorbell publishes T rows x K picks (ids/w/x per row); MgMail/MgPlan extended
     to [T][MG_MAXK] rows (T<=8, K<=10: plan slots 80, rows 80*E floats ~1.3 MB pinned);
     service classifies T*K picks per layer; flags unchanged (one per layer).
   - head: multi-row head GEMV (multi_verify P10d exists) + per-row argmax kernel ->
     T token ids into mapped memory; host reads them (exact acceptance vs draft).
2) COMMIT graph (one per family, captured once): reads r (accepted count) from mapped
   memory via in-graph copy nodes: per GDN layer advance r rows from staged rows;
   restore indexer pool tails from snapshot; append accepted indexer rows (device steps,
   r-bounded); PLE history = host-side (island is eager anyway); KV rows: only accepted
   rows get mirrored to the host pool (qsa_token_stage(T->r) host code at commit time).
3) FAMILIES: SgState g_sgA/g_sgB per width idx (T=1,2,4,8); capture happens at first use
   of that width (same no-retry fail-closed discipline); graph_replay census line per family.
4) SELF-TEST (this phase's gate): FNX_VW_TEST=1 in fnx_fwd: after normal graph decode,
   replay T=2/4/8 windows over fed tokens with r=T (all accept) and compare token ids +
   next-token logits vs plain sequential decode: must be identical/within numeric floor
   (width-invariance, WSTABLE). r<T commit path tested by same run with r=T-1: state after
   commit + following T=1 graph token must match eager.

ORDER (two commits):
A) ktest-proven CUDA primitives: rope table per-row, kv-cell per-row, mask/score per-row,
   gdn_step_T with mapped row-cap, per-row argmax, mail/plan T-row structs + copy nodes,
   window/mirror buffers sized. All unit-tested in fnx_ktest (no model, fast).
B) engine wiring: family capture, walk T-row staging (T>=2 window path), commit graph,
   FNX_VW_TEST; test_short must show T=1 path unchanged (ids/perf), FNX_VW_TEST log
   PASS; commit.

Facts kept: multi_verify at gemv_quant.cu:3374 (P10d batched-row GEMV probe), argmax_f32
P10-T4 :3840 (runs AFTER graph on subm stream today), fnx_gdn_step_T_kernel :1183 +
native_gdn_step_T :1274 (T-row recurrence, mutates live state today), gdn_dev_reserve
:1328 (device state/const per layer), step_slot_write :11407 (single pos), chains all
T=1-shaped (native_qsa_head_dev :8011, qsa_idx_dev_chain :11126, score/mask :12601/12824,
kv_row_dev :10748), fa2 already per-row (:10528-10545 pos_g+blockIdx.y).

## P11-H STAGE A DONE (commit A, 2026-12-25): window primitives + ktest GREEN
- qsa_idx_dev_chain: rowoff param (pos+rowoff for ring slot/block guards/pool
  close/rope/f16; per-row pinned cs slots rowoff*(4*QPL_HALF); csPin reserve
  now VW_MAXT(8) rows). Default rowoff=0 = old behavior bit-identical
  (existing chain selftest PASS 144 tokens x 4 arms covers it).
- New kernels+wrappers (gemv_quant.cu, .cuh exported):
  native_gdn_conv_win (per-row silu(conv), hist untouched),
  native_gdn_hist_commit (advance hist R=min(T,*rdev) rows),
  native_gdn_step_TR (step_T + rdev bound + writeback flag),
  native_argmax_rows (T rows -> host-MAPPED int ids, no D2H), vw_ids_pin.
- vw_selftest (ktest): conv BIT-EXACT, step_TR BIT-EXACT (full R=T ==
  production step_T; R=2 == two-step reference; writeback=0 leaves state
  bytes unchanged while all T outputs still correct), argmax_rows PASS
  (vocab 151936, tie->lowest-index), chain rowoff BYTE-EXACT (window arm ==
  sequential calls: host mirrors + device ring + pool rows). ktest: PASS 0
  failed. Engine (T=1) path untouched semantically; no engine test needed
  for this stage (chain default path IS the changed code and its selftest
  passes). NEXT: commit B = engine wiring (families, window walk, commit
  graph, FNX_VW_TEST), then test_short regression + VW selftest in engine.

## P11-H GATED OFF (2026-12-25, owner decision) - "we wasted too much time"
State: ALL of P11-H (verify windows T=2/4/8) is behind FNX_VW_ENABLE, default OFF.
- Engine gate: forward.cpp vwWin requires FNX_VW_ENABLE=1 (static, read at first
  forward). main.cpp: FNX_VW_TEST in the test bats NO LONGER runs the self-test;
  only the explicit --vw flag opts in (it sets FNX_VW_ENABLE at parse time).
- Debug tooling KEPT but reserved only when its env is set (no RAM waste):
  gdnh_reserve (143MB pinned) behind FNX_VW_DUMP; vw_nan/vw_hash reserves behind
  FNX_VW_DUMP/FNX_VW_NAN. capchk capture-probe lines stay (free).
- REAL BUG FOUND + FIXED (kept): window walk addressed res rows at t*E (2560)
  while mix/upload/download/PLE use rc_res_dev(rowoff)=t*HD_WR (16384). W=10240
  rows OVERLAPPED at t*E -> cross-row contamination (W-dependent row0 values).
  All walk res-row sites now use the rowoff accessor (T=1: rowoff 0, unchanged).
- REMAINING (shelved): with the stride fixed, window rows still do not match
  sequential ids (all-zero argmax; hash forensics show divergence already at
  the L0 staged qkv row, i.e. upstream of the GEMM output). Forensics tooling
  (apps/vw_hash_diff.py) is ready for a resumed effort.
- VERIFIED gate-off clean (log fnx_fwd_20261225_183854): no vw lines, capture
  55+2789 nodes refused=0, perf line 18.9 prefill / 5.5 decode tk/s - identical
  to the pre-gate run (18:26), no regression.
- NEXT (owner plan 2026-12-25): (1) P11-D close-out, Strata shape: non-res picks
  -> staged (no CPU rows at decode); service runs AHEAD of the graph (flagA
  pre-raised; graph wait = pure backpressure). Target wall ~1.25-1.65 ms/boundary
  -> 13-16 t/s. (2) P11-E: llama.cpp mmq.cuh/mma.cuh verbatim + q8_1 + grouped
  16-expert launches, same contract on CPU tier. (3) P11-F suffix spec.

## P11-D CLOSE-OUT ITEM 1: no CPU rows at graph decode (2026-12-25 18:52, owner-ordered)
Change (small, per plan): mg_service stages EVERY non-resident pick (want_stg=ncpu;
pinned mirror -> device slot -> GPU staged GEMV). CPU tier remains only as the
fallback when stage slots/source rows are unavailable. MG_NSTG 4 -> 16 (=MG_MAXK)
so all K picks fit; buffers are the same per-slot sizes (total +~3.4MB pinned/VRAM).
FNX_PCIE_F still forces the old split for A/B (g_pcie_f untouched for prefill eager).
MEASURED (log 18:50:34, test_short): decode 5.5 -> 7.1 tk/s; service rows=0.00 ms,
tiers res/cpu/stg = ~312/168->0cpu/168stg per token (all misses staged); work=
40-75 -> 23-30 ms/token (now pure stage memcpy). ids meaningful ("...How can I help
you today?"), EoS at step 27.
ANALYSIS: wall now = GPU body ~3.0 ms/boundary (all 10 picks on GPU with fp32-acc
IQ3_S GEMVs) - exactly why the plan's item 2 (P11-E device MMQ, ~2x on expert
GEMVs) is the speed item; the "1.25-1.65 ms/boundary" target assumes it.
NEXT: P11-E proper (llama.cpp mmq.cuh/mma.cuh verbatim + q8_1 + grouped launches).

## CLARIFICATION (2026-12-25 19:35, owner): "GPU reads over PCIe" = DMA PULL, not direct GEMV
Strata expert_source.cpp:3957 exact wording: the registered-arena misses are
"read by the GPU over PCIe (... copied by DMA)" - i.e. the GPU issues the copy
sysmem->VRAM slot itself (their d_ptrs at generate.cpp:3059 is unrelated: pointer
table for the transcoder). NO Strata kernel computes experts with GEMV reads
straight out of host memory. The G6 line "take host-mapped pointers" means the
COPY's SOURCE pointer is the host-mapped arena (GPU-issued DMA), not the GEMV's.
Applied: staged tier = in-graph stage copy reads the arena pointer directly
(gh/uh/dh = arena rows, zero host memcpys) into device slots; GEMVs read slots.
GEMV-from-sysmem kept only as FNX_MG_DIRECT=gemv experiment (faults here:
cudaErrorIllegalAddress on this driver/WDDM).

## P11-E STATUS (2026-12-25 20:00): MG_DIRECT gated OFF; MMQ port is P11-E proper
- FNX_MG_DIRECT default = off. Our direct-read attempts (GEMV-from-sysmem,
  in-graph GPU DMA pull from registered arena) fault cudaErrorIllegalAddress -
  our code is buggy, NOT a driver limitation (Strata does exactly this and it
  works). FNX_MG_DIRECT=off shape verified working (same as 8.2 t/s stagecopy
  baseline). Root cause not chased yet (owner: cost too much; re-approach by
  reading Strata's real implementation first, not the comments).
- Plan item 2 (P11-E proper) = verbatim llama.cpp mmq.cuh/mma.cuh port + q8_1
  x-quantize + grouped 16-expert launches + q8_1 contract on CPU tier.
  Files copied verbatim into src/cuda/mmq_port/: mma.cuh mmq.cuh
  mmq-config-ampere.cuh mmq-load-tiles.cuh mmq-vec-dot.cuh vecdotq.cuh.
  ggml_cuda_mmq_config + get_config are INSIDE mmq.cuh (165/230) - good.
  Shim (mmq_common_shim.cuh) must supply: GGML_ABORT/ASSERT/PAD/UNUSED,
  GGML_CUDA_CC_* constants, ggml_cuda_info()/get_device()/get_physical_warp_size
  (cc, smpbo), ggml_type enum + block structs + iq grids (vendor ggml-common.h
  has them), enum ggml_cuda_mmq_sram_layout is inside mmq.cuh:122.
  First target: ktest unit (q8_1 quantize + mmq IQ3_S dot vs CPU reference).

## P11-E PLAN REFRESH (2026-12-25 20:20, re-read MAIN_PLAN_v8 §2e verbatim items)
Decision E = device MMQ for experts (ARCH §7.5). Full item list, none forgotten:
1. q8_1 activations quantized ONCE per token ON THE DEVICE (port llama
   quantize_q8_1 kernel verbatim from Strata llama ggml-cuda/quantize.cu:54).
2. Expert weights consumed IN GGUF BLOCK FORM by MMQ-style INT8 TC kernels
   (mma.sync m16n8k32, cp.async tile staging, redux warp reduce - ARCH §9.4
   llamAmpere q8pf shape; Strata PF_FUSED). Port verbatim: mmq.cuh mma.cuh
   vecdotq.cuh mmq-load-tiles.cuh mmq-vec-dot.cuh + ALL mmq-config-*.cuh
   (10 files - only ampere copied so far, copy the other 9; mmq.cuh #includes
   them so verbatim requires all).
3. SAME q8_1 contract on the CPU tier (CPU/GPU experts interchangeable;
   ARCH §10: port both sides or accept asymmetric KL). = port ggml_vec_dot_
   iq3_xxs_q8_K / iq3_s_q8_K / iq2_s_q8_K / iq4_xs_q8_K from ggml-cpu.c into
   our CPU expert path (expert quants in this model: kinds 0 IQ3_XXS(18),
   1 IQ2_S(22), 2 IQ3_S(21), 3 IQ4_XS(23) - forward.cpp:1846).
4. REPLACES: WMMA fp16 grouped prefill expert path AND GPU-resident decode
   expert GEMV path. Grouped launch per expert-run like Strata (one launch per
   run of experts; mmq_args.ids_dst/expert_bounds do the per-row expert id).
5. cuBLAS grouped-GEMM alt: plan pre-answered - llama MMQ + Strata PF_FUSED
   prove hand-written fine on Ampere; do NOT chase cuBLASLt grouped.
6. GATES: KL band both tiers (KL<0.060 @53 + long probe, top-20 >=18/20),
   grouped-identical selftest REUSING QTEST INFRA (apps/fnx_qtest), 34K decode
   + prefill re-measure (three-session rule, >=34K context), FNX_* env gate
   default OFF until its gate passes, keep OFF arm until phase closes.
7. Expectation from plan: prefill is DMA-bound by then - MMQ buys last ~30%
   of prefill + decode-resident expert rate. Owner speed note: 68->~136 TOPS
   int8 on this unlocked card.
Port status: 6 verbatim files in src/cuda/mmq_port/ (need 9 more config .cuh);
mmq.cuh first include = mmq_common_shim.cuh (NOT YET WRITTEN - this is the
next step). ggml_cuda_mmq_config/get_config/get_stream_k + sram_layout enum +
mul_mat_q kernel + launch_mul_mat_q + mul_mat_q_case + explicit template
instantiations are ALL inside mmq.cuh (1378-1605) - verified. ctx only used
via ctx.pool(id) for stream-k fixup workspace -> shim provides a minimal
ggml_backend_cuda_context::pool returning a PRE-ALLOCATED fixed buffer (no
lazy allocs). Shim must also supply (extracted from llama common.cuh, verbatim
where possible): GGML_ABORT/ASSERT/UNUSED/PAD, GGML_CUDA_CC_* (50-63),
GGML_CUDA_CC_IS_NVIDIA, CUDA_SET_SHARED_MEMORY_LIMIT, init_fastdiv_values,
fastdiv_modulo, ggml_cuda_type_traits<>::qk, ggml_cuda_info()/get_device()/
warp_size/smpbo, CUDA_CHECK, and vendor ggml-common.h types + iq grids
(our src/vendor/ggml/ has all blocks + grids; ggml-quants.c defines them).
ktest integration: apps/fnx_ktest already has CudaCompile pattern (probe.cu);
add mmq_port .cuh files + one mmq_probe.cu there; then E.2 benchmark MMQ
IQ3_XXS/IQ3_S vs current moe_gu_swiglu GEMV timings (2x premise check).
Also still open P11-E.a (d_ptrs direct reads): our buggy code, not driver
(Strata does it); re-approach ONLY by porting Strata's real staged-copy
implementation after MMQ works. FNX_MG_DIRECT default=off until then.

## P11-E.2 RESULT (2026-12-25 23:55): MMQ port CORRECT for all 6 model formats
- Port audit: src/cuda/mmq_port/{mmq.cuh,mmq-vec-dot.cuh,mmq-load-tiles.cuh,quantize_mmq.cuh,vecdotq.cuh,mma.cuh} = byte-identical to Strata's copies (diffs empty; 1605 lines mmq.cuh both sides).
- PROBE ROOT CAUSE (garbage rows at K=640): NOT the kernel - my mmq_probe.cu filled mmq_args WRONG. This mmq.cuh version's semantics (authoritative fill = Strata src/prefill/moe_mmq.cu:371): {x=W, y=xq(q8_1_mmq D4), ids_dst, expert_bounds, dst, ncols_x=K, nrows_x=W_rows, ncols_dst=TOKEN_COLUMNS (drives tile_y_max_j masking!), stride_row_x=K/qk, ncols_y=TOKEN_COLUMNS, nrows_dst=stride_col_dst=W_rows, ..., ncols_max=ncols_opt=TOKEN_COLUMNS}. Old probe passed ncols_dst=NR(W_rows) -> J-tile y-column garbage never masked -> overwrote neighbours' outputs (gu shapes survived only because valid data sat exactly at j=0 and garbage went past the dst allocation).
- Correctness gate (final): kernel output vs CPU vec_dot_fused over the EXACT dequantized q8_1 activations (D4: 144 B/128 vals = float d4[4]+qs[128], confirmed byte-level): max abs 9.5e-7..4.4e-3 for IQ3_XXS/IQ2_S/IQ3_S/IQ4_XS (640x2560) and IQ4_NL/Q2_0 (2560x640) = fp32 roundoff. Deviation vs exact float x = accepted q8_1 activation-quant noise (0.02..40 abs on random probes).
- y-buffer facts: quantize_mmq_q8_1 masks x over-reads itself (i0<ne00 -> 0), ne0 = pad128(K) (Strata uses pad512); ids/bounds NULL = plain path, works; Strata's MoE always uses ids+bounds+ptr-table (mul_mat_q_tab_case, moe_mmq_tab.cuh) - kernels upstream-identical.
- Timings (upper bounds, Strata co-running): single 640x2560 GEMV 15-30 us typical; not final.
- STRATA FACTS recorded: prefill MoE MMQ = ptr-table tab variant (<=kGatherGroupMax experts/launch, ids row-table needs margin = roundup(max_rows,128)+128 entries because mul_mat_q(_stream_k_fixup) reads ids past last row - Xid31 lesson, mmq_ids_margin.hpp). Strata DECODE MoE = i8_expert.cuh/native_mmvq.cu, NOT mmq. quantize_scatter_mmq_q8_1_cuda = token-scatter quant (ids inverse map).
- NEXT: E.3 engine integration (see plan refresh): engine shim pool = pre-reserved fixed tmp_fixup; per-token device quant into per-K padded q8_1 buffer reserved in reserve_workspaces; MMQ replaces GPU expert GEMV (gu K=2560 + down K=640) behind FNX_MMQ default-off; graph-capturable (fixed grids at T=1/4/8); then CPU-tier q8_K contract item; then E.4 parity gates.

### P11-E.3a RESULT (2026-12-25 late): tab (pointer-table) MMQ port verified in ktest
- Files: src/cuda/mmq_port/moe_mmq_tab.cuh + moe_mmq_tab.hpp (Strata src/prefill/moe_mmq_tab.cuh/.port, namespace fnx_mmq, FNX_MMQ_TAB_* macros). Code-only diff vs Strata original = ZERO semantic drift (all diff hunks alignment-only after macro rename).
- Toolchain fact: Strata's signature tripwire formulation static_assert(is_same<decltype(&mul_mat_q_process_tile<...>), void(*)(...)>) does NOT compile on CUDA 13.4 + MSVC (decltype of an uninstantiated __device__ function-TEMPLATE specialization fails is_same even against ITSELF; minimal repro verified; plain __device__ fn and plain template fn both pass). Replaced with assignment-form tripwire (__device__ fnptr globals initialized from the specializations) = same safety property, compiles. If mmq.cuh signatures ever change, the initializer goes ill-formed.
- ktest probe (apps/fnx_ktest/mmq_probe.cu): explicit instantiations for all 6 formats; tab1 = same args as plain path, all 16 table entries = same weight buffer -> memcmp dst == 0 (BIT-EXACT) for IQ3_XXS/IQ2_S/IQ3_S/IQ4_XS/IQ4_NL/Q2_0. tab2 = 2-expert pointer table (p[0]=w, p[1]=w2, nchannels_y=2, nchannels_x=2->ratio 1, stride_channel_dst=NR): each half matches its own q8_1-decoded CPU ref (max abs 9.5e-7..4.4e-3, same band as E.2). PASS.
- Probe bug found+fixed: kernel writes args.dst DIRECTLY (device) - host-pointer dst faults illegal-access. Engine integration must pass device dst (graph-reserved), never host buffers.
- NEXT (E.3 engine integration, unchanged): new src/cuda moe_mmq TU for fnx engine; engine shim pool pre-reserved in reserve_workspaces (same ~16MB tmp_fixup budget as ktest); device q8_1 quant of x per token (gu K=2560, down K=640, pad 512) into reserved buffers; replace GPU expert GEMV (moe_step_gu_dn in gemv_quant.cu) with tab launches behind FNX_MMQ default-off; ids=nullptr shared-x decode; graph-capturable fixed grids.

### P11-E.3b RESULT (2026-12-26 00:30): bounds/ids scatter + pad-skip verified; DEVTAB idea removed (not in Strata)
- ktest probe extended (all 6 formats): tab3 = ids scatter (dst-row permutation via ids_dst) with identity
  expert_bounds windows -> each row matches its own q8_1-decoded CPU ref (max abs 9.5e-7..4.4e-3, same band).
  tab4 = padded channels (bounds tail -> col_diff == 0) write NOTHING: untouched dst stays 0, active row exact. PASS.
- KEY LAYOUT FACTS confirmed vs real code (mul_mat_q_process_tile by0 + quantize_mmq_q8_1 in Strata):
  y-plane is k-block-major interleaved: block idx = k_block*ncols_y + col (144 B blocks); args.ncols_y MUST be the
  column count. ids/bounds tables need margin = roundup(rows,128)+128 entries (512 used in probe).
- DEVTAB variant (device array of 16 pointers, graph-friendly): implemented in the port, kernel failed at sync
  (why=2, device-table indirection). DECISION: removed - Strata's real design is the host table passed as 16 kernel
  params with a compile-time select chain (their comment: dynamically indexed table lands in local memory, 1.2-2.5x
  slower; measured). Strata's prefill MoE runs EAGER (host launches per chunk), not graph-captured. Engine
  integration will follow Strata exactly: host mmq_x_tab per launch, no device table.
- Probe now PASS full suite (plain, tab1 bit-exact, tab2 two-expert, tab3 scatter, tab4 pad-skip x 6 formats).
- NEXT (E.3 engine integration): new engine TU wrapping the port; pre-reserve q8_1 y-buffers (K=2560 gu, K=640 down,
  144B/128-vals layout, k-block-major) + ids/bounds tables in reserve_workspaces; quant via quantize_mmq_q8_1 port;
  replace GPU expert GEMV inside moe_step_gu_dn behind FNX_MMQ default-off; gu = ids=nullptr shared-x (tab2-proven),
  down = bounds/ids scatter into g_mx_o parts rows (combine weights unchanged).

## P11-E.3b + v9 PLAN SWITCH (2026-12-26)
- E.3b verified: ktest probe tab3 (ids scatter) + tab4 (bounds pad-skip) PASS for all 6 model formats; committed 8fe0684e08. DEVTAB (device pointer table) tried, kernel failed at sync, REMOVED - Strata's real design is the HOST 16-param table + select chain (their comment: dynamic table idx 1.2-2.5x slower); their prefill MoE is eager host launches, no graph.
- Fresh census (fnx_fwd_20261225_194037.log, 53-tok): prefill 18.6 t/s / decode 6.9 t/s. Prefill MoE section 982ms/2849ms: copy=267.5 (issue) SYNC=669.5 gemm=9.5 SERIAL. Decode per-tok arrive=81.0 = stage 60.7 (per-pick STAGED uploads, 177 picks) + work 23.3; tiers res/stg/cpu=303/177/177; f=0.35 tuned; chunk=512.
- Strata same box (strata-iq3_s.log): prefill 922-934 t/s chunks auto 1765-2035; decode cache hits 36-48%, 16-20% picks read by GPU DIRECT over PCIe (pcie_mode kernel/direct, PcieAuto), never stages; q8_1 activations end to end (expert_source.hpp contract: pinned x_f q8_1 per layer, cpu_oracle_q8_0 for the CPU pool); native blobs BLOB=1,382,400; sm_86 default-on switch list (ADAPT_LAG CPU_IQ_ALL_EXACT1 SIDE_MIXER ATTN_DAILY GR_UP75 GU_SWIGLU QSA_ROWS B6_MMVQ_ROWS).
- Owner verdict: v8 plan did not reach Strata; graphs regressed. NEW PLAN docs/MAIN_PLAN_v9.md written from a full fresh Strata source scan (architecture map + port status + phases V9-1..V9-6 ordered by speed impact, census acceptance gates, knob parity table). v8 P14 section folded into V9-1/V9-2. AGENTS.md now points to v9. v8 P11-D close-out kept as narrow eager-parity only; no more graph investment before MoE transport matches.
- CURRENT PHASE: V9-1 prefill MoE streaming (MMQ q8_1 + gather-ahead double buffer + direct-tab for cached experts + no CPU split). Engine-side port files exist (src/cuda/mmq_port/, probe-verified); next: moe_mmq_engine.cu TU for fnx_core + moe_grouped_layer MMQ branch + overlap, then qtest/prefill parity + census gates.
- v9 DETAILED (owner: "too coarse; take v7 parts missing in v8; categorize"): MAIN_PLAN_v9.md rewritten by category: formats/loading/prefill/decode/spec/server/cross-cutting + execution order table. New facts from source scan: native_experts.txt v3 per-layer quant types (18/20,22/42...); session.hpp = per-LAYER graphs + host doorbell loop (NOT whole-step - explains graph regression; V9-4 adopts their shape); dense activations split Q8_K+BF16 (layer.hpp traps list); PfPhase 26-name census == our grp names; STRATA_MMQ_DIRECT + PF_GROUP_SCRATCH are their opt-ins; spec = Lookup(suffix)/MTP + CostModel controller K_MAX=8, "rejected rows never enter recurrent state"; vmm.cpp elastic KV; conversation cache = our v7-endorsed edge. v7 §14/§16/§17b/§19b carried into v9 verbatim-scoped. Committed.
- v9-detail update (owner): added §1d = full contract scan of strata-llama qwen4exp.cpp (authoritative graph spec: metadata keys incl per-layer n_ff_exp array + PLE key group; wq [q|gate] interleaved + sigmoid attn gate; HC (1+w) gammas, silu(1/hc), 2*sigmoid(inject/hc) combine, no final norm; QSA block-mean pooled raw-cached indexer keys, relu-then-sum scores, width=top_k+r-1, Hadamard pre-cache; GDN sigmoid(z) gate; PLE xor-hash spec + dilated conv + dual add; TAG_RECURRENT_ROLLBACK_SPLITS conv-state rollback slots -> V9-5 prerequisite). Baseline note: Strata decode figures = spec DISABLED base speed.
- v9 appendix §10 (owner: "scan docs/strata_files.txt, be thorough"): file-by-file verified notes - session.cpp TWO graphs/layer split at router + doorbell mechanics; nv_defaults.cpp sm_86 stack +9.6/+14.6% with per-switch drop-one points; pcie_share_rule exact constants (k 1.85→0.8, ceil 0.60/0.95); expert_cache header numbers (CPU pool 16.2ms/token, hides 1.055/19.035; 4105 slots h=0.6447 LOO); --prefill auto = largest chunk the cache can lend (cap 8192/6144); verify.cpp HostGraphLaunch + commit(n_keep) exact protocol; dflash2 taps/layers/selector; moe_fused_iq magic-constant int8 mma (kept v9-X); serve/ python API+conversation-cache flags (prompt-cache 6, tail/spread/first-boundary, park_gain, ckpt pool); vmm 2MiB lending; load 8thr/16MB cold<=60s.
- v9 §11 added: strata-iq3_s.json fully decoded (every flag/env -> code effect + file:line): expert-profile pre-load, expert-cache auto, pcie-frac 0.35 + ADAPT_FETCH=2 + adapt every/160/0.97 (default decay 0.7 overridden), RESIDENT_HEADROOM_GIB 2.5 (default 8/4), kv int8 + kv-resident 4096 (raised to qsa_kv_resident_min 20480 pages; freed VRAM -> expert slots = the cache-size lever), prefill auto + PF_GROUP_SCRATCH + PF_HC_REGION + PREFILL_CPU_SHARE=0 (their default auto splits <1024-token chunks; they pin bytes), spec 4 + spec-min-p 0.50 (window extends while dprob>=P), short-read 0, HC_Q8=1 (Q8_0 HC reads from GGUF), cvec speed-projection (off for us), ROUTE_TAIL_SKIP/ROUTE_PRIOR/KVA all 0 = our rejects confirmed in THEIR config. Defaults policy per phase stated. Owner: values are OUR defaults; doc in plan only (Strata_SETTINGS.md untouched).
- v9 §12 added: src/kernels/cuda (55 files) scanned; important ones classified: Tier-1 must-mirror = iq_kernels.cu (IQ family vec_dot + iq_mmvq multi-column + native_expert_grouped WMMA grouped experts + EXPDEC), s2_expert_grouped (pure dp4a grouped expert algebra), qsa_prompt_attn (tensor-core prefill attention, online softmax, no merge kernel; kills the 21%-of-prompt path), qsa_select (warp-per-block scores + 4-pass radix select; exact top-k = binary-lifting threshold, no sort), qsa_decode_attn (split-K over pools via page table, 12 heads/read), kv_q8 MULTI-write + kv_q4 FWHT + kv_stream block copies, router_top10/native_router (stable argsort on device), verify_kernels (multi-token kernels bit-identical to decode - V9-5 rule), native_mmvq (ncols 1..8 GEMV for verify windows). Tier-2: fused_gr/gr warp-per-row HC (262ms->8.9 story), gdn window forms, quantize_act/s2_gemv_q8 activation-contract invariant (Q2_0->Q8_0 activations; CPU/GPU mismatch 0.95% if skipped), sampler chain order penalties->top_k->top_p->min_p->temp. Negatives to NOT copy: s2_gemv_fast levers, s_gemv __constant__ codebook (2.12x loss), i8/q8_sm60 (no-tensor-core cards), qsa_pattn (sm_6x), route_prior (output change, rejected), gr <<<1,256>>> grid-sizing sin.
- v9 §13 added: mechanism map of src/prefill (two-walk chunk machine: staged<1024 / streamed≥; switch_point_rule ON-default for cc8.6 PCIe class = ours; equal_cut; loan==walk sizing; host page-cache chunk cap; moe_fused_iq = native-GGUF IQ fused int8 TC path with GPU grouping + in-place pointers + exact int32->float mma trick; routed_stream drops non-routed copies 47%!!; WDDM event-record ~80us -> sparse events/marks; PLE_COMPACT 7x less PCIe; gdn_chunk FlashQLA option), src/program (conversation cache = prefix-chain radix checkpoints + reply_branch = V9-7 design; split_walk spill ladder; stage_reserve window term; watchdog stack dumps), src/spec (controller E/tokens max with 5% min-gain; draft_policy measured-cost compare; suffix_drafter pure-host trigram index = portable EARLY; DF2_LOOKUP_SKIP), src/ngram (PLE 4KiB DirectFile issue/collect split, embed+layer0 window, batched sorted reads, clock row-cache 20-34% hit), src/quant (Arith-vs-Isa contract discipline, tie-rounding differs per ggml flavour, exact-row selfchecks, FMA-contraction pins). §13.6 lists the phase deltas (no phase changes).
- v9 §14 added: third_party/strata-ggml scanned = PRISTINE ggml at pin 3cf03257 (base+cpu+MMQ subset only; strata-quant-common.h = ggml-common.h + 1 Metal guard line). Format ground truth extracted: IQ3_S 110B/256 layout (qs 2b + qh 3rd-bit + signs + 4-bit-per-64 nibble scales (1+2n), 9-bit idx into static iq3s_grid[512] magnitudes, sign XOR via __vsub4), q8_1 activation block incl s=d*sum (required by CUDA dots; our current paths use FP16 act -> must pick one contract before V9-1), Q2_0 code_bias=-1 fold, IQ4_XS grid runtime-built (iq4xs_init_tensor), vec_dot_iq3_s_q8_1 (vecdotq.cuh:1211) + dequantize_row_iq3_s (ggml-quants.c:2607) = our scalar references. MMQ Ampere config HAS IQ3_S tiles (256x1, K128, Q8_0 sram) + instances for our types = V9-1 shape proof. Strata-only: TQ trellis types 144-149 out-of-tree (TQ2_T 34B/128w, 2048-codebook, int8 LUT decode; Gyro research, not a phase). Grid tables must be embedded verbatim from THIS pin.
- v9 §15 added: Strata-data asset inventory. Model = RCO MIX (3.50 bpw target): experts gate/up IQ3_XXS|IQ3_S|IQ2_S per layer, down IQ4_NL|Q2_0 (50.29 GB in shard1; rco-allocation.txt = authoritative type map, 1223 tensors). OWNER CORRECTION recorded: n-gram shard2 = Q8/FP8-E4M3 table (160 B/row, 51.2 GB), NOT the IQ4_NL 90 B/26.8 GB one — our PLE code must use FP8 rows. MTP drafter = full block: 512 Q2_0 experts (mtp-q2_0.gguf 888MB; rt/ runtime form; draft_vocab.bin 163KB; BF16 source tensors + sha256 manifests). Packs/iq3_s = dense.bin pack + native_experts.txt v3 map (reference only; we stay GGUF-direct). mmproj vision files noted (no phase).
- v9 §16 added: vision encoder details (tools/vision). strata-vision = separate resident process, SVE1 embedding records, stdin ENC/QUIT protocol; two towers (llama.cpp mtmd fallback / own in-house --tower own|auto). own/ tower: gguf_lite mmproj reader (F32/F16/BF16/Q8_0), data-driven qwen3vl_merger geometry (no hardcoded dims), image_prep step-for-step mtmd (smart_resize + Pillow fixed-point bicubic + black canvas + CHW norm), vit_ref f32 oracle (double sums), vit_gpu = weights stay BF16/F16 + GemmEx 16-in/f32-acc + TILED ONLINE-SOFTMAX attention (head 72), per-matrix BF16->F16 re-store rule, CPU tiers + cpu_team, gates: answers_gate (identical-answer end-to-end), rule1 cosine, bench_enc (ms + GPU MiB). src/image = Qwen-Image GENERATION pipeline -> SKIP (owner). Engine hooks small: --vision (t,h,w) mrope table in every rope kernel (kernels/mrope.hpp), GENI serve protocol, SVE1 width check, reader VRAM reserve. Added as FINAL phase V9-8 (after V9-7).
- v9 §17 added: Strata tests corpus map (tests/): core(38) prefill-rules(28 pure-logic) cuda(16 golden/parity .cu) quant(parity+oracle+selftest+golden gens) program gdn ngram fixtures(data/native_experts, unsloth_v31 mmproj-style) snapshot/tuning/terminal. RULE ADDED TO PLAN: search tests/ FIRST whenever test code is needed; port test+rule together; copy their tiny check() harness + parity-vs-CPU-reference convention.
- v9 §18 added: Strata docs scan (G:/AI/Text/Apps/Strata/docs, 82 files) - only 19 relevant linked (local file:// links), each with 1-line finding + target phase. Key measured facts: 8GB prefill==chunk table (256->151..1280->514 t/s, head-alias trick); EXPERTDEC shared-mem activation staging (extra verify row = 60% of expert if not staged); QSAROWS register QSA (sm_86); MMVQ_IL shared table = RTX 3060 class; GDN qh=vh%16 trap; KVA state-only late layers split36+2048 tail; KV_PREFETCH second-stream KV upload; KVA/BATCHED_DMA(CUDA13)/VRAM_ELASTIC/BENCHMARK_PROTOCOL. Non-relevant docs intentionally NOT linked.
- §19 added: bench formats + comparable-hardware results. standard-v1 corpus/request schema + timing defs (fresh tokens*1000/prompt_ms, engine decode, client TTFT, median[min-max]x3, nonce no-cache) = our acceptance format. Comparable-box references: RTX3060-12GB/64GB/Win26300 IQ3_S 569@4K..803@128K prompt, 19-20 decode (no spec); AVX2 E5 box +14.8% from kernel+adapt improvements; 2080Ti-11GB IQ3_S 497/40 (small-VRAM shape); 2x4060Ti 2221@128K (prefill>2k exists). Runs: existing bats -> logs/bench/<date>-<phase>.md, median of 3.
- Appendix A added to plan: verbatim Strata run log (our exact GPU RTX 3070 Ti sm_86, IQ3_S native pack, vision+spec4). Key facts to use as defaults/baselines: sm_86 auto-enables 8 perf switches (ADAPT_LAG CPU_IQ_ALL_EXACT1 SIDE_MIXER ATTN_DAILY GR_UP75 GU_SWIGLU QSA_ROWS B6_MMVQ...); prefill auto may chunk to 32768 (NV_CHUNK); kv int8 4096 resident -> log shows KV OVERFLOW (8803 MiB from RAM) = why they run 32768 resident; PLE direct read 136211 rows/s fine; expert cache hit 36.5%; decode 35.7 t/s with drafts 25/55 accepted; serve-side checkpoint pool exists.
- FINAL src/ sweep (split/ excluded per owner): findings folded into sections, no new scan-section. §12: new "sm_86 shipped-default perf table" subsection (core/nv_defaults.cpp: 8 switches default-ON for cc8.6, stack +9.6%/+14.6% drop-one-verified, identity gate IDENTICAL; each mapped to a V9 phase); cvec line expanded (ESP control vector = model-level steering used in their reference run -> V9-X); graph-safe native_flash_attn/native_qsa split note. §18: B6_MMVQ_ROWS note on MMVQ bullet. §8: V9-X adds ESP. §20 NEW: refreshed coding plan - detailed phase list table (Task | Current status | Expected gain), dependency-ordered 1.1..6.1, cross-cutting 0.x row; supersedes §8 table for ordering/status.
- §20 gained 5th column "Where to look (Strata source)": every row cites the exact file(s) to diff/copy against (prefill.cpp, moe_fused_iq.cu, native_moe.cu, rule headers, quantize_act.cu, iq_kernels.cu expdec, native_mmvq.cu+b6 bench, nv_defaults.cpp, session.cpp:226/graph.cpp/layer.cpp, src/spec/*, expert_cache.cpp+auto_cache/page_cache_drop, kv_stream.cu+kv_grow_rules, conversation_state/file/snapshot.cpp, kv_stream+prefill ordering, kva_test.cpp, tools/vision/* + include/strata/kernels/mrope.hpp + rope.cu). All cited paths existence-verified on disk.
- §21 CRITICAL added: Expert-arena pinning system (their code: include/strata/core/pinned.hpp, src/core/pinned.cu, pin_budget.hpp; tests pin_budget/pinned_alias/pinned_shared). Full lifecycle verified: SOFT 640+HARD 160 MiB reserves BEFORE arena pins (WDDM ~half-RAM cap; soft released after arena placed, hard via host_allocator for first post-arena pinned alloc; reserve shrink/skip - start never fails); large pages opportunistic (SeLockMemoryPrivilege, size multiple; fallback NORMAL pages allowed but MUST be reported - TLB math); cudaHostRegister BEFORE touching any page ("pins what is resident now"); whole->sliced registration fallback with prefix bookkeeping + caps STRATA_ARENA_PIN_GIB(N/0/auto=budget-used-4GiB reserved for post-arena allocs); unregistered remainder via working-set lock (region-exact unlock in dtor); pin-by-need (hot ranges first, stop at first refusal, holes locked); deferred registration on worker thread (~2.5s for 34 GiB); #3431 alias held-address-space bookkeeping; UMA=never register; unregister at Linux exit. Rules for us: no allocation after pin without reserve; strict order reserve->back->register->touch->use->unlock (dtor reverses); register-before-touch always; pinning never fails start; always log backing/pinned/refusals; test knob like STRATA_TEST_PIN_BUDGET_MIB. §20 4.1 cross-refs it.
- §22 added REQUIRED & CRITICAL: Strata CUDA Graph system. Code: include/strata/core/graph.hpp (GraphRegistry/CapturedGraph, 3 measured interface facts), src/core/graph.cpp, host_graph_launch.hpp (launch off-thread when graph waits on doorbells), session.cpp:226 TWO GRAPHS PER LAYER split at router (pre ends with doorbell ring; host pool; post combines), session loop doorbell from :592, verify.cpp window graphs (zero-doorbell all-resident vs doorbell; PLE flag = the single device wait), doorbell kernels in kernels/cuda/elementwise.cu. Facts: host wait must poll DRIVER event not memory (WDDM batches submission; measured), graph re-reads input BUFFERS at replay but NOT kernel ARGS, registry keys (layer_type,n_tokens), zero-node capture = error, no stream-sync in layer loop (wait_ms event poll), ThreadLocal capture, instantiate failure names sync-in-layer. OUR RULES: ALL CODE CAPTURE-SAFE (whole project), variable data in device buffers never args, fixed addresses forever (alloc final before capture, ties into §21), host handoff only doorbell or device-wait-kernel, closed small shape set + warmup, out-of-thread launch, parity tests run in captured form. §20: GLOBAL CONSTRAINTS note added; 2.3 where-to-look updated.
- RENUMBERED MAIN_PLAN_v9.md (user: critical sections first): §21->§1 (arena pinning), §22->§2 (graphs/capture-safe), old §0..§20 -> §3..§23. READ FIRST banner at top. All §cross-refs and ### subsections remapped (qwen4exp §1d->§4d); v7/v8 cross-plan refs untouched. Phase rows are now §23 rows (1.1..6.1). Notebook updated.
- §24 added: OPTIMIZATION CANDIDATES FROM THE WEB (links + details, each needs ktest A/B first): prefill few-row MMQ (llama #31533, sglang #43427 routing), i-quant MMQ third-party proof (sglang #35019/#36122), fusion-chain order (llama discussion #17621 + PRs), SageAttention INT8-QK prefill + INT8-KV flash-attn (links), W4A8 3090 field report; decode: llama.cpp MoE cache+audit JSONL, DAOP one-layer-ahead prefetch, HybriMoE importance seeding (we have the npz!), KTransformers policy; graphs: CUDA conditional nodes (verify sm_86 first), graph launch-size findings + llama.cpp chunked-graphs PR #30804; CPU Zen3: q4_K_8x4 AVX2 repack PR #35890 (top CPU candidate), pdep microcode on Zen (#33293) audit, block_iqp_x8 panel, thread discipline; GEMV doctrine refs; spec: EAGLE-3 (V9-X only), long-context acceptance collapse (2612.03576 — measure at 262K), spec-on-real-prompts caution (2601.11580). All entries carry their URLs for later visits.
- §25 added: fastest-engine + platform facts for Qwen3.8-Flash-Next (all linked). Key: ik_llama.cpp is the off-the-shelf speed king for this architecture (study on HF unsloth/Qwen3.8-Flash-Next-GGUF/discussions/68: PP +15-160%, decode +22-36%, fused CPU MoE + fused delta-net PR #1315, MTP merged #2369 = 45→90 t/s reports; MTP ×1.9-2.1 at 131-262k, n-gram spec ~0 on code). Measured calibration: --no-op-offload flag = 8-10× PP (same disease as our §3), gather-latency binds CPU decode, +0.3-0.5 t/s per expert layer made resident, ub 1024 +42% PP, PLE stays RAM-only, cache-prompt required, RSS 55-106 GB at 262k+ (our 64 GB box marginal >131k w/ ngram on), half-populated DIMMs = decode ceiling (RAM population tip), pinning caution GGML_CUDA_NO_PINNED (pin only what §1 allows). PROPOSAL pending owner: evaluate MTP draft asset (mtp/ shared-Q8 2.8GB) after row 3.1; optional ik_llama harness row in §22.3.
- ik_llama.cpp added as REFERENCE ENGINE #2 in plan header (mine AFTER engine complete; benchmark bar until then) + §23 row 7.1 tracks the post-completion mining pass.
- §9 expanded with 9.1 (how OMP works: full-context re-send per turn, spilling+auto-compaction, session TREES, roles/subagents concurrency) + 9.2 exact compat checklist (real context window in /v1/models, SSE+usage-in-stream, tool calling strictness, compat field tolerance, keep-alive). Sources: omp.sh/docs/how-it-works, /context, /custom-models.
- §16.7 EDGE-CASE LEDGER added (user: extract the under-specified subsystems): PLE reader edges (2*PAGE jobs, 8-way row cache, sticky error+drain, keep-alive edges, stats ring), verify/spec edge semantics (position-keyed Philot RNG invariant, accepted-prefix pinned validation, accepted-rows-only state commit + batched commit launches, two commit graph shapes, VRAM-resident hard check), generate.cpp driver map (positional-vs-recurrent state split, checkpoint pool+park budgets, ADAPT_LAG race rule, iGPU early-fail, per-request VRAM once). Anchored with file:line; files stay authoritative.
## 2026-12-26 (2) §16.8 scan: verify-width capture + commit graph (Strata verify.cpp)
Scanned because our P11-H (T=2/4/8 verify graphs) failed. Structure added to plan §16.8: single kWindowMaxT
constant (window_limits.hpp; <=8 rows keep old instantiations); ONE MT-sized buffer set for all T allocated before
capture; graph table [variant][T] captured ON DEMAND; instantiate_evicting (graphs are VRAM, evict); two graphs
per window (forward + commit) + batch shape with CB=2+max_t_ rows, pinned h_commit_ with -1 terminators; positions
and sampler counters NEVER baked (device draw counter, pinned pos arrays); next-stage capture hidden in current
window. Mapped our 5 P11-H failure modes onto these rules. §23 row 2.3 now cites §16.8 + ktest gate.
- Feature-completeness audit (user asked): found ONE real gap — request lifecycle edges — added §9.3
  (four end states stop/length/cancel/nonfinite, flag-based cancel at window boundaries, cancelled prompt KEEPS
  read KV, nonfinite end state, window watchdog). Verified against Strata generate.cpp 10373,13427-13431,15998.
  All other areas confirmed covered (§1-25 map). Declaring v9 feature-complete; coding still awaits GO.
- §18.5 added: Strata `data/` folder scan — expert-profile*.bin (VRAM tier pre-load + save, coder profile; row 2.1 adopts),
  draft_vocab*.bin (drafter vocab subsets; row 3.1 full-vocab parity first), quant_quality/v1 corpus (reused by our §20 gate),
  settings-register.json (1071-entry auto register + test; adopt mechanism in row 1.1), ggml-fingerprints (loader guard).
- §18.6 added: tools/ scan + qwen4_intake_fixtures/fn_ista_iq3_s.json.gz = complete authoritative metadata
  contract for our exact model (67 keys, repo+rev pin). Adopt: dependency-free gguf reader, machine quant
  tables, q4geo_synth synthetic models for unit tests, make_profile format, check_cuda_spills PTX spill gate
  into §22, intake metadata check in row 1.1.
- §23 rows updated from new data: 1.1 fixture-metadata contract test + settings-register start; 2.3 explicit
  §16.8 rebuild spec; 3.1 RNG hard rule + full-vocab-first; 3.2 CB=2+MT pinned -1 row format; 4.1 profile
  pre-load/save; 5.1 §9.3 lifecycle + state split; 0.x test infra (spill gate, corpus, synth tests).
