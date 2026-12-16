# P10_Plan.md — speculation, multi-column GEMV, and the whole-step graph
**Created:** 2026-12-16 · **Box:** Ryzen 9 5900X (12c/24t, AVX2) · 64 GB DDR4 · RTX 3070 Ti 8 GB (sm_86, 48 SM) · Windows/WDDM
**Model:** Qwen3.8-Flash-Next GSQ-RCO IQ3_S · 48 layers (36 GDN + 12 QSA) · E=2560 hc=4 W=10240 · 512 experts top-10
**QSA:** Hq=24, Hkv=2, grp=12, Dh=256, kv_dim=512 · kpool=4, top_k=2048 cells → 512 pools, dense-exact to 2051
**Repo:** github.com/sinand99/UltraLLM @ main, pushed 2026-12-15T22:20:22Z, 2189 files.
`api.github.com` REACHABLE. `raw.githubusercontent.com` BLOCKED (connection reset).
**Strata source is VENDORED at `third-party/Strata/`** — full src + include + tests. No external fetch needed.

> Living document. Check §8 as work lands. Every number tagged VERIFIED (measured here),
> DERIVED (arithmetic from our logs), VENDOR (Strata, labelled), READ (from source), or ESTIMATE.
> A number without a tag is a bug in this document.

---

## 0. Decisions locked — and the ceiling this plan cannot break

**Order (mandated by the owner):** P10b → P10d + P6d together → P10c + P10a. Everything else deferred.

**THE HONEST CEILING, stated before any work.** At 34160 ctx our decode is ~100–118 ms:

    dense 26 · moe 50-81 · gdn 3 · head 1.7 · gap 18-37 · attention 5.5   [VERIFIED 16-12]

**MoE and gap are 70–115 ms of it. Neither is a P10 item.**

| after | mechanism | decode @34K | note |
|---|---|---|---|
| P10a alone | gap 25 → ~5 | ~81 ms = **12.4 t/s** | DERIVED, assumes gap is launch-bound |
| + P10c at 2.5× | copy-heavy only | ~32 t/s effective | ESTIMATE, acceptance unmeasured |
| prose, no draft | — | ~12 t/s | Strata is at 37.6 |

**P10 cannot reach 34–38 t/s on prose.** The wall is MoE at 50–81 ms, caused by the
decode cache-hit collapse (13-12 O2: 1035 residents over 20815 candidates = 5% coverage;
decode resident 4–10%, cpu 79–91%). That is deferred by decision, not by ignorance.
**This plan should be judged on prefill and on copy-heavy decode, not on prose decode.**

**Prefill is where P10 pays.** P6d at NC=8 gives DERIVED 8× on the dense weight-read term:
5740 → ~720 ms/chunk, prefill 10.1 → ~5.1 s/chunk, **44.8 → ~90 t/s**. That is the real prize.

**Standing constraints (do not violate):**
- The MoE expert cache is NEVER shrunk for a workspace. Weights → head → cache → rest.
- FIND/REPLACE against READ source only, with the function's distinguishing context in the anchor.
- **Never add a feature to a kernel shared by multiple live paths. COPY it.** (16-12: editing
  `fa2_prefill_kernel` broke all three of its callers; the revert's ambiguous anchor broke a fourth.)
- Selftest BEFORE wiring. Every kernel gated in isolation worked first time; the one wired
  without a gate cost two crashes and an hour.
- KL gates; RMS reported (C30). 32/32 ids is one near-tie sample, not a certificate (C31).
- Any attention/kernel change runs `--nan-sweep` AND `--replay-sweep` (C17).
- One decode sample is not a measurement. The first step is cold (68–71 ms vs 5.3 steady). `FNX_DIAG=1`.

---

## 1. Baseline — VERIFIED 2026-12-16

    decode @53 ctx      71.3 ms = 14.0 t/s
    decode @3416        ~111 ms =  9.0 t/s
    decode @34160       100-118 ms = ~9.5 t/s
    prefill @3416       63.4 s  = 53.9 t/s   (chunk 2048, shexp FP16)
    prefill @10248      177-208 s = 50-58 t/s
    prefill @34160      763 s   = 44.8 t/s   (67 chunks)
    Strata this box     decode 37.6 t/s · prefill 643.1 t/s with head-alias

Per-chunk prefill at 34160, first → last (the 16-12 attribution):

    dense   5745.5 → 5739.7   FLAT
    moe     2216.1 → 2424.5   +208 (spiky)
    gdn      630.8 →  629.7   FLAT
    gap     1702.6 → 3095.6   +1393  (ALL of it idxmask; now 219.8 after the fused top-k)
    qsa att  406.7 →  631.1   sparse, flat

**The P6d evidence, and it is decisive:**

    dense/token at T=1    26.0 ms
    dense/token at T=512  11.2 ms      ratio 2.32x

2.32× is launch amortisation. A true multi-column GEMV reads the weights ONCE for NC
columns; the ratio would be ~NC. Cross-check by bytes:

    512 tokens x 3.49 GB = 1787 GB per chunk / 5.74 s = 311 GB/s   [DERIVED]
    peak 608 GB/s ⇒ 51% of peak, reading the SAME weights 512 times

**Independent confirmation.** Upstream llama.cpp had exactly this defect and fixed it:
"MMVQ dispatch launches a separate kernel per column, reading the full weight matrix N
times. Port the multi-column optimization from the CUDA backend" [[21]]. And: "looping MMVQ
needs no copy at all. every token paid a full warp reduction per column. Upstream now
assigns four columns per warp itself" [[19]].

**Our `gemv_gpu_multi_t` is a T-loop of the T=1 kernel.** 12-02 recorded 120 `gemm_t` calls
against 61488 `multi_t` tiles at T=2048; only GDN qkv/gate and QSA q/k/v reach cuBLAS.
`ssm_out`, indexer, router, shexp use `multi_t`; shexp moved to FP16 on 13-12.

---

## 2. P10b — synthetic acceptance, AND the acceptance-rate probe

**Two probes, not one. The plan has only the first, and that is a gap.**

### 2a. Cost probe (the plan's P10b)

`fnx_infer --synth-width k --synth-accept L` replaces verification with synthetic decisions.
Output is NOT valid model output — it is a cost measurement. Sweep k = 1..12, L = 1..k+1.
Also support a constant conditional p from a target mean length: solve `p + p² + … + p^k = L−1`.

Report **ms per accepted token** = round_ms / L. That table gates P10c and P10e.

**Critical for us:** without multi-column verify GEMV a k=3 window costs 3× the dense read.
At T=1 dense is 26 ms; a naive k=3 window is ~78 ms for ≤3 tokens = 26 ms/token — **zero gain**.
The cost probe will show this immediately and it is the argument for doing P10d first.

### 2b. Acceptance-rate probe — NEW, and it is the one that decides P10c

The cost probe assumes L. **Nothing in our plan measures L on our workload.** Two independent
reports contradict the plan's 2.5–3.5×:

- "Tested every llama.cpp speculative-decode mode on Qwen3.6-35B … None of the spec-decode
  modes — ngram-cache, ngram-mod (including srogmann's recommended n=24 –draft-min 48
  –draft-max 64), or classic --model-draft" produced gains [[7]].
- "llama.cpp's n-gram mode guesses by copying text that already appeared. With its defaults
  it stayed within 5% of plain decoding on code" [[9]].

The plan's 2.5–3.5× is VENDOR, on Strata's box, on their traces. **It is not established here.**

`fnx_bench --ngram-rate <ids-file> [--n 24] [--max-draft 64]`: walk a real token stream,
at each position find the longest suffix match of length ≥ n in the history, count how many
of the following m tokens equal the actual continuation. Report the acceptance-length
histogram and E[L] per n ∈ {8,16,24,32} and per draft cap ∈ {16,24,48,64}.

**Corpus:** our own OMP-shaped traces — a file-reproduction task, an agent edit turn, and
prose. ~100 lines, no model, no GPU. **Gate: E[L] ≥ 2.0 on the copy-heavy trace, or P10c is
not built.** At E[L] = 1.2 the whole phase is noise and we will have proved it for 0.2 days.

### 2c. Acceptance semantics — READ from `spec_prob.hpp`, and it is a correctness minefield

    greedy:  accept iff draft == the token the target produced (exact match)
    sampled: rejection sampling, accept with min(1, p(d)/q(d)),
             on reject sample from norm(max(0, p - q))

**Three traps, all documented as real bugs upstream:**

1. **`p` MUST be the POST-CHAIN distribution** — after penalties → top_k → top_p → min_p →
   temperature, renormalised. "NOT the raw softmax: using it would accept tokens the chain
   never emits (the llama.cpp #29924 class of bug)."
2. **"NO q MEANS POINT MASS, NEVER q = 0."** A drafter without a candidate list (prompt
   lookup, suffix, ngram) proposes one token for sure: q is a delta at d, accept prob p(d),
   residual p with d removed. Treating "no list" as q=0 rejects every such draft — same bug.
3. **Row independence.** Three disjoint Philox counter spaces keyed by the row's position:
   `u_pick = pos`, `u_accept = pos | 1<<62`, `u_resid = pos | 1<<63`, drafter `pos | 1<<61`.

**Host acceptance loop, verbatim from their header:**

    while (a < T-1 && window[a+1] == out[a]) ++a;   // accepted prefix; out[a] is the bonus token

Rows after the first reject are computed and ignored. **Our rollback is bookkeeping-only**
(§7c.13 of the main plan) so this works with the streamed KV cache.

**Scope decision:** P10c ships **greedy-only exact match** first. Sampled rejection sampling
is a separate, later gate — it needs the post-chain p list on device and the three Philox
spaces, and getting it wrong changes output distribution silently.

---

## 3. P10d + P6d — one multi-column kernel, two consumers

**These are the same kernel.** P10d is T=2..8 (verify), P6d is T=512 (prefill chunk). Build
once, autotune per `[type][tokens][row-class]`. This removes 2.5 days from the plan's P10d.

### 3a. What Strata does — READ from `src/kernels/cuda/q8_1_il.cuh`

    template <int NC, bool PM> struct Q81Il {
        static constexpr int CP = native_q8_1_il_cp(NC);
        // block-major (PM false): q + (b*8 + p) * CP
        // position-major (PM true): q + (p*nb + b) * CP
        // CP == 2 -> one int2 load; else one int4 (plus a second int4 for NC > 4)
        static constexpr int QB = PM ? CP : 8 * CP, DB = CP;
    };

- Activations are quantised to **q8_1** and stored **INTERLEAVED across NC columns**, so
  one 8/16-byte load per lane yields the same block of all NC columns.
- **One weight load serves NC dots.** That is the entire win.
- `PM` selects position-major vs block-major; the PF (hoisted-load) variant strength-reduces
  the pointer, and then **`__ldg` is REQUIRED** — "s comes from an asm (madw), so the front
  end no longer knows it is global".
- NC ∈ 2..8. `native_q8_1_il_cp(NC)` gives the ints per (block, position) group.

### 3b. Our build

1. **`quantize_x_q8_1_il`** — quantise T activation rows into the interleaved layout, NC at a
   time. **READ `include/strata/kernels/quantize_act.hpp` and `native_mmvq.hpp` first** for
   `block_q8_1`'s exact layout and `native_q8_1_il_cp`. Do not assume 36 vs 40 bytes — that
   is correction #14's failure class exactly.
2. **`gemv_mc_kernel<KIND, NC>`** — copy the existing single-column kernel per format and add
   the NC accumulator array. **A COPY, not an edit** — the T=1 kernel serves every decode path.
3. **`gemv_gpu_mc(in, rows, cols, x_il, NC, out)`** — dispatcher. Prefill calls it in groups of
   NC over the chunk; verify calls it with NC = window width.
4. **Autotune** NC ∈ {2,4,8} per `[type][row-class]`, classes `<2048/4096/8192/12288/>12288`,
   interleaved rounds, medians, **≥3% to switch, disagreeing shapes → 0, unmeasured class
   copies its neighbour below.** Persist the table. Their Ada table flipped 10–14 of 20
   entries between runs of the same card — the noise is real.

### 3c. Expected gain — DERIVED, with the assumption stated

    NC=8: weight reads per chunk 512 → 64.  dense 5740 → ~720 ms/chunk
    prefill 10.1 → ~5.1 s/chunk  ⇒  44.8 → ~90 t/s
    compute floor: ~9.2 GFLOP/token x 512 = 4.7 TFLOP / ~20 TFLOP/s FP32 = 235 ms/chunk
    ⇒ at 720 ms we are still bandwidth-bound, so NC=8 is achievable, not compute-limited

**NC=8 is the ceiling, not NC=512.** Register pressure caps the accumulator array. Do not
project a 512× win; the plan's "53× → ~1×" was already falsified twice (02-12 C9/C19).

### 3d. Gates

- Per-column parity vs the T=1 kernel, **bit-exact per column** (accumulation order per
  column unchanged; only the weight load is shared).
- Non-multiple-of-8 row counts (the 333×11008 class), every autotuned NC, T not a multiple of NC.
- Head at T=5 **≥1.8×** vs T=1×5 (VENDOR: Q5_K head 899 → 491 µs).
- `--nan-sweep` and `--replay-sweep` 20/20.
- **Prefill wall must improve.** A per-kernel win that does not move the chunk wall is not
  a win — 16-12's lesson: −67% on idxmask was ~3% of wall.

---

## 4. P10c — ngram drafter, gated on §2b

**Mechanism** (ik_llama.cpp): "looks for the last n-gram in history that matches the current
n-gram and creates a draft using the m tokens following the matched n-gram" [[3]].

**Strata prefers lookup over the neural draft when the match is long — READ from
`window_rule.hpp`:** "DFlash2 with a LONG suffix match: the lookup window is taken without a
DFlash2 draft round… when the match is long the lookup is the likelier winner and the draft
(2.4 ms on Metal, 1.2 ms on the RTX PRO 5000) would be thrown away. The round's draft is then
DEFERRED to the start of the next iteration." **This validates P10c before P10e.**

**Build:** suffix match over the live token window (n=24 default), draft cap from §2b's
table, exact-match verification (§2c greedy rule), rollback by `seq_rm` bookkeeping.
~16 MB pool, **zero VRAM**.

**Windows past 8 run as two groups of 8** — but note the main plan's REJECT: splitting a
window into token sub-groups to overlap CPU/GPU is exact but **7% slower** (Paper F5). The
two-group split here is for GRAPH WIDTH, not overlap. Do not conflate them.

**Gate:** E[L] ≥ 2.0 from §2b BEFORE building; then ≥2.5× on a file-reproduction task with
greedy ids identical to the non-speculative arm.

**If §2b says E[L] < 2.0, do not build this.** Report it and move to P10a.

---

## 5. P10a — whole-step graph. THE WDDM FINDING CHANGES THE DESIGN.

### 5a. Three measured facts — READ from `include/strata/core/graph.hpp`

**1. THE WAIT MUST POLL THE DRIVER, NOT MEMORY.** Their comment, verbatim:

> "A spin that only reads memory NEVER RUNS THE KERNEL: 5,907,703 spins over 500 ms, and the
> datum flips to 1 the instant anything calls into the driver and never before. On Windows the
> display driver model BATCHES command submission, and a thread that only reads memory gives
> it no reason to flush. Hence `wait_ms`, which polls an event — a QUERY and not a blocking
> sync … and it costs 0.021 ms."

**Our main plan §7a.5 specifies a "spin-flag MoE handshake". On WDDM that DEADLOCKS.** The
handshake must poll `cudaEventQuery`, not a host-mapped flag. This is the single most
important finding in this document and it invalidates a design line in MAIN_PLAN v7.

**2. A GRAPH RE-READS ITS INPUT BUFFERS AT REPLAY, BUT NOT ITS KERNEL ARGUMENTS.** Verified
with eight replays and a different pinned input each time. "Anything that changes per step —
a position, a page-table base, a token id — must be DATA in a device buffer, never an
argument." Our `pos_start`, `n_kv`, `qi`, `T` are all kernel arguments today.

**3. FIXED ADDRESSES ARE THE CALLER'S OBLIGATION.** Every buffer a captured body touches must
be allocated before record and never reallocated. **Our `Act` buffers grow.** That is
correction #12's failure class — grow-only arenas are a PREREQUISITE, not a nicety.

Also: a capture producing **ZERO nodes is an ERROR**, not an empty graph to replay forever.
Their registry is keyed `(layer_type, n_tokens)`; ours must be keyed by **verify width**.

### 5b. Prerequisites, in order — none optional

    P10a.0  ATTRIBUTE THE GAP. 18-37 ms at 34K is unattributed. A graph captures whatever is
            there, including waste. Instrument first; do not capture blind.
    P10a.1  Grow-only arenas for every buffer the graph touches; verify no realloc across
            1000 steps. (13-12 P2b did this for scratch; Act is separate.)
    P10a.2  Move pos/n_kv/T/layer-index into a device counter block. One H2D of a few ints,
            or device-side increment.
    P10a.3  Replace the memory spin with cudaEventQuery polling. Prove it with a minimal
            capture/replay test BEFORE building on it — their own instruction.
    P10a.4  Device GDN state + recurrence (113 MB host → VRAM). Budget it against the cache.
    P10a.5  Device sampler (greedy argmax first; sampled later).
    P10a.6  Capture per verify width, replay, ONE sync per token.

### 5c. Honest re-pricing

The main plan prices P10a at 8 days for 7 t/s, **assuming gap is already 2.1 ms**. Ours is
18–37 ms. So either:
- the gap is launch-bound → the graph is worth far MORE than 7 t/s, or
- the gap is something else → the graph captures it and gains little.

**P10a.0 decides which, and it costs 0.2 days.** Do not start the 8-day build before it.

Dynamic-shape note: capture at the max width and use `cudaGraphExecUpdate` /
`cudaGraphExecKernelNodeSetParams` for smaller widths [[10]][18]], but remember fact 2 —
node params CAN be updated between launches, buffers are re-read, arguments are not.
Per-width graphs (Strata: 1,2,3,4,5,6,12 = 109.5 MiB, capture 9.4–18.1 ms) avoid the update
path entirely and are the simpler choice.

---

## 6. Reads outstanding before code

All vendored, all reachable via `api.github.com/repos/sinand99/UltraLLM/contents/<path>?ref=main`.

    include/strata/kernels/native_mmvq.hpp        block_q8_1 layout + native_q8_1_il_cp(NC)
    include/strata/kernels/quantize_act.hpp       the interleaved quantiser contract
    src/kernels/cuda/native_mmvq.cu               the NC dot loop and the PF variant
    src/kernels/mmvq_il_parity.cpp                their parity gate — copy its shape list
    src/kernels/mmvq_multi_parity.cpp             multi-column parity
    src/core/graph.cpp                            wait_ms, zero-node check, registry keys
    include/strata/core/host_graph_launch.hpp     the launch wrapper
    tests/core/host_graph_launch_test.cu          the minimal WDDM capture test to copy
    src/kernels/ngram.cpp + kernels/ngram.hpp     the suffix matcher
    src/spec/{controller,draft_policy,suffix_drafter}.cpp   window + rollback wiring
    include/strata/core/draft_cap.hpp             the ubatch cap (0.8 MiB/row)
    src/core/verify.cpp + kernels/cuda/verify_kernels.cu    device verification

**Our own files to read before editing:** `gemv_gpu_multi_t` and every caller;
`Act` growth policy; the `forward_run` step loop and every kernel argument that varies
per step; `fnx_infer`'s greedy loop.

**Repo freshness:** last push 2026-12-15T22:20:22Z. The 16-12 session's final edits
(the slab borrow, verify-width sizing) may be UNCOMMITTED. **Diff the working tree against
main before any FIND/REPLACE, or the anchors will not match.**

---

## 7. What this plan deliberately does not do

Deferred by owner decision, recorded so they are not silently forgotten:

- **O2 decode cache-hit collapse.** The 50–81 ms MoE term. **This is the prose-decode wall.**
- **O1 decode regression vs 12-10.** Cheapest test remains f=0.30 with autotune off.
- FP16 indexer pools (+ park bit5), K8V4, §7 format decision, QSA_ROWS (N/A here).
- P6b head alias — **unverified, and VENDOR says 2.33× prefill.** Logs show the head held
  resident through prefill, which is the opposite of aliasing. Worth one grep before P6d,
  because if it is missing it is a bigger prefill lever than NC=8.
- KL yardstick (§19b) — still not run. Every P9 gate was ids or a selftest bound.
- 34K three-arm parity — the overnight job.

---

## 8. Progress tracker

P10b — probes
  [x] 2b probe written; 3 selftest cases PASS (periodic 4.9345, distinct 1.0000,
        short-period 3.8776 h8=0)
  [x] 2b history-bound bug fixed and confirmed
  [x] 2b INDEPENDENT VALIDATION: corpus B match% = (100 + A)/2 to 0.1pp at all
        four n (59.2/54.1/52.5/51.9 predicted vs 59.2/54.1/52.5/51.8 observed)
  [x] 2b fnx_tok --encode: binary, round-trip FAIL-CLOSED. Both corpora OK.
  [x] 2b TOKENIZER IS QUADRATIC: 40KB 30.60s, 80KB 127.68s => O(n^2.06).
        Full 290KB forward.cpp ~29 min. Do not attempt. 4KB ~0.3s.
  [x] 2b GATE PASS on real code: 13760 tokens forward.cpp, best n=8 cap=64
        E[L]=2.967, exit 0. Inside the VENDOR 2.5-3.5 band.
  [x] 2b FINDING: n=8 beats n=24 decisively (match 18.4% vs 5.0%). The plan's
        n=24 is VENDOR, measured elsewhere. Let the sweep choose.
  [x] 2b FINDING: a=0 is 84.4%. Marginal acceptance/row 0.028 -> 0.017 -> 0.0096
        across cap 16->24->48->64. Argues for SMALL caps; the plan's 24-64 is
        likely a loss on our workload. Cost probe decides.
  [x] 2b corpus B ceiling: E[L] 32.4, exit 3 as designed. NOT a gate.
  [x] 2a DESIGN CORRECTED: separate cost from acceptance. The plan's
        --synth-width k --synth-accept L needs k*(k+1) model runs; acceptance is
        already measured in 2b and cost is independent of L, so ONE sweep over k
        plus arithmetic gives the whole grid. No drafter, no rollback, no decode
        loop changes.
  [x] 2a DECISION RULE: window pays iff forward_ms(k)/forward_ms(1) < E[L](k).
  [x] 2a PREDICTION (DERIVED, to be falsified): with E[L] from real code and
        NC=8 multi-column, break-even cap is ~8-16, NOT the plan's 24-64.
        cap16 ratio 2 < 2.187 marginal; cap24 3 > 2.409; cap64 8 > 2.967.
        Cause: 84.4% of positions accept nothing.
  [x] 2a cost sweep DONE. base_ctx=13760, 9 widths x 3 reps, park restore verified.
        k=1 83.61ms | k=2 421.76 | k=4 487.44 | k=8 667.11 | k=16 993.14
        k=24 1298.33 | k=32 1586.48 | k=48 1988.66 | k=64 2477.63
  [x] 2a VERDICT: NO width pays. ratio 5.04 at k=2 vs E[L] ~2; 29.63 at k=64 vs
        2.967. P10c is DEAD as specified. My k=8-16 break-even prediction was
        optimistic -- it assumed NC=8 multi-column that does not exist.
  [x] 2a THE REAL BLOCKER: ~500 ms FIXED cost per T>1 call + ~31 ms/row
        (DERIVED, fit k=16..64: slope 30.93, intercept 498.2). The whole T=1 step
        is 83.61 ms, so T>1 spends 6x a decode step before doing work.
        Multi-column attacks the 31 ms/row term, NOT the 500 ms.
  [x] 2a design waste: reused the 13760-token corpus. The sweep is 64 s; prefill
        was 275 s. A 3416 prompt gives the same answer 4x faster.
  [x] FIX: probe prefill loop now sets cfg.need_logits per chunk (FwdConfig's
        documented contract). ZERO moe lend during prefill, was 7. Prefill
        73.5 -> 71.9 s; chunk-0 gap 3199 -> 1756 ms.
  [x] Window churn CONFIRMED architectural: 32 lends, one per k>=2 call.
        T>1 && need_logits cannot be distinguished from a last prefill chunk.
  [x] k=1 BASELINE STILL NOT CONVERGED. Four calls 380.1/197.3/167.6/100.5,
        monotone; head resident only at rep 3. Median 167.6 vs steady ~100.5
        (13-12 records 110.9 at 3416). ONE warm-up is insufficient -- I wrote
        that rule into the plan and then violated it in my own probe.
  [x] Reported ratios were OPTIMISTIC. Against converged k=1: k2 3.97, k8 6.80,
        k16 9.94, k64 22.93. Still no break-even cap reported.
  [x] FwdPhase enum added (Auto/Prefill/Decode/Verify), Auto preserves all callers.
        Lend now gated on phase; prefill churn ZERO (was 7 per prompt).
  [x] FAILURE: Verify has NO COMPUTE PATH. The T>1 grouped MoE streams expert
        weights THROUGH the slab (30.65 GB / 15021 experts per T=512 chunk); the
        slab IS its streaming buffer, not scratch. Resident cache starves it ->
        alloc=1 -> CPU on all 48 layers. I named the failure wrong (predicted
        "re-borrow REFUSED") and shipped without building the path.
  [x] Measured both columns: Verify wins k<=16 (k2 191.6 vs 400.9), loses k>=24
        (k64 2794 vs 2294). Crossover k~16-24. Neither acceptable.
  [x] Probe reverted to Auto. Enum kept.
  [x] alloc=1 IS A CONSTANT. The only writer of alloc_ok=false is behind
        `if (false)` (upload loop DISABLED 2026-12-04). The fallback log prints
        a dead value. Two of my diagnoses were built on it.
  [x] FALLBACK IS EXACTLY moe_grouped_layer(...) == false. Nothing else in the
        block can fail. Slab confirmed irrelevant: upload loop disabled, guard
        comment "slab unused: the grouped driver owns its pool".
  [x] My "slab IS its streaming buffer" claim: WRONG, contradicted by the code.
        13-12 O12 explicitly said "Do not assert redundancy" about this exact
        relationship; I asserted a dependency in the opposite direction.

P10d + P6d — multi-column
  [ ] read native_mmvq.hpp / quantize_act.hpp; resolve block_q8_1 byte layout
  [ ] quantize_x_q8_1_il (NC columns interleaved)
  [ ] gemv_mc_kernel<KIND,NC> as a COPY per format; T=1 kernel untouched
  [ ] dispatcher + autotune table [type][tokens][row-class], >=3% rule, persisted
  [ ] per-column bit-parity; non-multiple-of-8 rows; T not a multiple of NC
  [ ] head at T=5 >= 1.8x vs T=1x5
  [ ] prefill WALL improves (not just the kernel); nan-sweep + replay-sweep 20/20

P10c — ngram (only if 2b passes)
  [ ] suffix matcher, n and cap from 2b
  [ ] exact verification + bookkeeping rollback
  [ ] >= 2.5x on file reproduction, greedy ids identical

P10a — graph
  [ ] P10a.0 attribute the 18-37 ms gap  <-- DECIDES WHETHER TO BUILD AT ALL
  [ ] P10a.1 grow-only arenas, no realloc over 1000 steps
  [ ] P10a.2 device counters for pos/n_kv/T/layer
  [ ] P10a.3 cudaEventQuery handshake + minimal WDDM capture test
  [ ] P10a.4 device GDN state, budgeted against the cache
  [ ] P10a.5 device greedy sampler
  [ ] P10a.6 per-width capture, ONE sync per token, ids identical

---

## 9. Corrections carried — do not re-propose

| Claim | Status | Evidence |
|---|---|---|
| P6d gives 53× → ~1× | FALSIFIED twice | 02-12 C9/C19: shipped −2.0% prefill, 1.15× on the converted portion |
| P6e needs cuBLASLt | WRONG | 04-12: WMMA port shipped, 1.82×; cuBLASLt is NOT Strata's fast path |
| 400–600 t/s is a P6e gate | WRONG | 03-12 §3: "NOT a P6e task" — needs P9b/c/d plus batching |
| ngram gives 2.5–3.5× | **VENDOR, NOT ESTABLISHED HERE** | [[7]] no gain on Qwen3.6-35B incl. n=24/48/64; [[9]] within 5% on code. §2b gates it |
| A spin-flag MoE handshake works | **WRONG ON WDDM** | graph.hpp: 5,907,703 memory spins over 500 ms never ran the kernel. Poll the driver |
| Kernel arguments are re-read at replay | **WRONG** | graph.hpp: buffers yes, arguments no. Per-step values must be device DATA |
| Splitting a window to overlap CPU/GPU helps | REJECT | Paper F5: exact but 7% slower |
| Deep MTP windows (k≥6) on prose | REJECT | 0.74× at k=12; cap prose at 2–4 |
| Draft ubatch > 64 rows | HARD CAP 64 | 0.8 MiB/row; 1672 MiB at the 2048 default = our whole cache |
| mb-MTP | HARD REJECT | "mode-biased acceptance can change output" |
| Per-GEMV CUDA graphs | REJECT | +9 ms/token measured here. Whole-step only |
| `emulate.hpp` is the synthetic-acceptance harness | WRONG | READ: it is STRATA_EMULATE_CC, compute-capability emulation for tests |
| `apps/fnx_spec` is a speculation app | WRONG | READ: it is a ModelSpec dumper, 112 lines, no drafting |

---

## 10. Discipline — carried and extended

- Read the docs in date order before proposing work.
- **Read the source before writing an edit** (05-12 §8.4). Re-violated nine times on the pin
  and twice more on 16-12.
- **A FIND anchor must carry its function's distinguishing context.** Two functions with
  identical argument text at identical indentation are one edit from a silent conversion.
- **Never edit a kernel shared by multiple live paths. Copy it.**
- **Selftest before wiring.** Isolated gates worked first time; the ungated one cost an hour.
- KL gates; RMS reported. 32/32 ids is one near-tie sample.
- **A sub-timer win is not a throughput win.** Say which one you measured.
- **Ids parity requires the SAME prompt.**
- **One decode sample is not a measurement.** `FNX_DIAG=1`, discard the cold first step.
- **A phase gate must be re-measured at the context length the product uses.** Every P9 gate
  passed at 3416/10248; the failure that matters only appears at 34K where the cache profile
  dilutes. Short-context gates have hidden long-context failures for three sessions.
- Instruction counts are trustworthy; peak-rate and bandwidth models are not.
- Bisect before theorising.
- Do NOT build on `src/core/runtime.h` — parallel architecture. All verified work lives on
  ModelSpec + ExpertArena + InferContext.