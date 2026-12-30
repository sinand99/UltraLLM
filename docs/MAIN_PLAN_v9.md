# MAIN_PLAN_v9 — UltraLLM: faithful Strata port, speed first

2026-12-26. Supersedes MAIN_PLAN_v8.md (its open phases are folded in below at the right place).
Built from: (a) a full re-scan of Strata source on this box, subsystem by subsystem; (b) the v7
plan's engineering detail that v8 dropped (ranked gains, machine facts, rejected list, KL yardstick,
TinyInfer/llamAmpere items, OMP integration); (c) the measured 2026-12-25 census from both engines
on this box. Owner rule: speed is the top priority; full faithful port; no invented architecture.

Reference engine #1: https://github.com/Niko1221/Strata — local clone `G:/AI/Text/Apps/Strata`
(176k non-test lines) — the design + implementation authority for everything in this plan.
Our target model: Qwen3.8-Flash-Next-GSQ-RCO IQ3_S (2-shard GGUF,
architecture `qwen4exp`, 48 layers = **12 QSA + 36 GDN**, 512 experts/layer, top-10 + shared).

Reference engine #2 (owner decision 2026-12-26): https://github.com/ikawrakow/ik_llama.cpp — the
fastest off-the-shelf engine for this exact model (§25.1). Mining it for optimizations is scheduled
AFTER the UltraLLM engine is complete: compare our finished CPU expert tier, GDN kernels, and spec
verify path against its fused CPU-MoE / fused delta-net / Q8_K_R8 repack / MTP implementations and
port what still wins. Until then it is a BENCHMARK BAR (§25.1 numbers), not a design source.

---

> **READ FIRST (CRITICAL): §1 arena pinning and §2 CUDA-graph capture-safety are placed at the top of this plan deliberately — every phase below is gated by them.**

## 1. CRITICAL — Expert-arena pinning (read before touching ANY memory code)

Where the code is: `include/strata/core/pinned.hpp` + `src/core/pinned.cu` (the arena),
`include/strata/core/pin_budget.hpp` (the reserves), `pinned_ring.hpp`; tests: `pin_budget_test.cpp`,
`pinned_alias_test.cpp`, `pinned_shared_test.cpp`, `memory_test.cpp`. Their startup line in Appendix A
("pinned-memory headroom: holding 800 MiB…") is this system.

### 1.1 How Strata does it (verified from source)
The host arena holding ALL expert weights — for OUR model ~50 GB (Strata's run: arena 50,295,996,416 B; whole-arena
`cudaHostRegister` FAILS on this box; 45 slices = **43 GiB pinned** + working-set lock for the rest — Appendix A;
we pin 44 GB today, same posture) — must be page-locked or the copy engine never reaches full bandwidth.
`PinnedArena` lifecycle, in strict order:
1. **RESERVE FIRST (`pin_budget.hpp`)**: on Windows/WDDM a process may page-lock only ~half of RAM (the shared
   memory segment). Before the arena pins anything the engine takes a SOFT reserve (640 MiB) and a HARD reserve
   (160 MiB = quarter of soft). Soft is released right after the arena is placed; hard stays held until the
   first post-arena pinned allocation (verify staging, KV copy tables) — that allocation uses
   `host_allocator` and succeeds by drawing on it. A reserve that can't be taken is shrunk, then skipped:
   pinning NEVER fails a start. (Linux: off — the NVIDIA driver pins past RLIMIT_MEMLOCK, no ceiling.)
2. **Back the arena with large pages when possible** (Linux `MAP_HUGETLB`, Windows
   `VirtualAlloc(MEM_LARGE_PAGES)` — needs SeLockMemoryPrivilege AND size = exact multiple of the large-page
   size). 4 KB pages cost 8.3M TLB entries → TLB misses on every expert matvec. **The fallback to normal
   pages is the common case, not an error — but it MUST be reported in the startup line, never silent.**
3. **`cudaHostRegister` BEFORE any page is touched** (pinned.cu:795: "Register with CUDA BEFORE any page is
   touched: cudaHostRegister pins what is resident now"). Never interleave touching and registering.
4. **Full-arena registration, then SLICED fallback**: if the whole-arena register is refused, register
   slice-by-slice from the start until the driver refuses; the pinned prefix (`registered_bytes`) is visible so
   copies that stay inside one slice use DMA directly. Cap via `STRATA_ARENA_PIN_GIB` = N GiB / 0 (whole) /
   unset (engine decides) / `auto`: auto = GPU shared-memory budget − used − **4 GiB kept free for allocations
   after the arena** (`sliced_pin_limit`).
5. **Unregistered remainder stays resident via the working-set lock** (lock_resident/unlock_resident; partial
   locks unlock region-by-region in the destructor; unlock of never-locked pages is harmless).
6. **Pin-by-need variant** (`STRATA_PIN_BY_NEED=1`): register only the hot byte-ranges, order = engine's
   hotness; stop at the first driver refusal ("the WDDM budget is not something we can raise; we choose WHAT
   to pin"); the holes get the working-set lock instead. Registered before touching, as always.
7. **Deferred registration** (#285): reserve, then register slices on a worker thread while readers fill the
   already-registered ones, publishing a `ready` counter — one 33 GiB registration costs ~2.5 s otherwise.
8. **Windows/HIP GPU alias bookkeeping** (#3431): every registered range gets a second (GPU) address; main
   holds address-space reservations (`set_held_address_space`, `alias_claims`, `set_idle_thread_stack`) so the
   aliases always land in known, held windows.
9. UMA/iGPU special case: arena is NOT registered at all (a userptr eviction resets the GPU queues mid-kernel);
   working-set lock only. Linux exit path: `unregister_arena_ranges()` before process teardown.
10. The arena always REPORTS: backing chosen + why, GiB pinned + slices + cap reason, reserves held — these
    exact lines are the debugging surface (see Appendix A "pinned-memory headroom" line).

### 1.1b OUR mechanism (coding_rules.md — DO NOT "improve" this)
We register the arena **monolithically: one `cudaHostRegister` of 44.00 GiB** + `VirtualLock` on the unregistered
tail (2906 MiB) + the hot arena (2.1 GiB) as one separate registration. `registered 44.00 GiB in 1 slice` is
the proven operating point. **Sliced/multi-range registration is BANNED on this machine: this NVIDIA driver
crashes the process around 13-14 GB when registering in slices** (that is exactly why Strata's 45-slice scheme
is NOT portable code for us — port their *bookkeeping*, never their slicing). Consequences for §1.2:
- Fallback ladder changes: whole-arena register fails -> do NOT slice; continue on working-set lock + VirtualLock
  only, with the loud log line. Never a second registration attempt at a different split.
- The 44 GiB point is a MEASURED constant of this driver+RAM config, not a knob; changing it is an owner decision.
- Their pin-by-need / deferred-registration worker (#285) is still useful IF load time becomes a gate —
  but registration must remain a single call.

### 1.2 CRITICAL rules for UltraLLM (obey everywhere, every phase)
- **NO allocation after the pin without a pre-taken reserve.** Every pinned/mapped allocation that can happen
  after arena setup goes through the guarded path (soft/hard reserve protocol, `host_allocator`-style retry).
  This is why their old bug killed startup on a PC with 64 GB free RAM.
- **Reserve → back → register → touch → use → unlock, in that order, always**; the destructor reverses it
  exactly. No lazy allocation anywhere near the arena (existing plan rule, now with its reason).
- **Register before touching pages. Never touch, then register.**
- Treat the Windows pinned budget as ~½ RAM and never assume it. On our machine the mechanism is §1.1b:
  **ONE monolithic 44.00 GiB registration — no slices, no caps knob** (driver kills the process when slicing);
  **pinning must never fail engine start** — a failed registration degrades to working-set lock/VirtualLock
  only and CONTINUES, with a loud log line.
- **Always log what we got** (backing, pinned bytes, slices, refusal reason, reserves) — these lines are the
  only way this system is debuggable; silence = bug.
- Keep large-page usage opportunistic (privilege may be missing); a normal-page fallback is correct behavior,
  a silent fallback is a bug.
- One owner for the arena (expert_cache); the pin state (prefix, slices, locks) is its private bookkeeping —
  readers/copies only read `registered_bytes`/`pin_ranges` to decide DMA-vs-copy paths.
- Reproduce-exhaustion knob: their `STRATA_TEST_PIN_BUDGET_MIB=N` simulates the WDDM ceiling in any test —
  copy the idea for our own unit tests.
- **RAM decisions are ORDERED and MUTUAL (deep-scan 2026-12-27):** the PLE-table lock policy must price in the
  expert arena still to be filled (their 64 GB PC: table admitted, arena then failed with quota error 1453);
  and a held table lock is GIVEN BACK when what it would grow is worth more (their #4518: conversation cache
  1.1 s park vs 30 s re-read > measured 2–3% prompt speed from the lock). Verdicts are an explicit ladder —
  load / fall-back-to-file-reads / warn / refuse (container limit) — never "try it and hope" (`ple_residency.hpp`).
- **Windows counts mapped model-file pages in OUR working set (deep-scan):** their complement copy periodically
  `VirtualUnlock`s the just-read mapped layers (pages -> standby, data unchanged) and trims after the copy;
  without it available RAM fell 19 -> 0.44 GiB mid-load (#467/R5070). Any bulk read through our GGUF mappings
  needs the same trim.

## 2. REQUIRED & CRITICAL — The CUDA Graph system (every kernel must be capture-safe)

Where the code is: `include/strata/core/graph.hpp` + `src/core/graph.cpp` (GraphRegistry / CapturedGraph),
`include/strata/core/host_graph_launch.hpp` (launch off-thread), `src/core/session.cpp` (the layer loop:
capture ~line 226, doorbell loop from ~592), `src/core/verify.cpp` (the verify-window graph: zero-doorbell
all-resident mode vs doorbell mode, ~line 1270-1407, 2193-2270), doorbell kernels in
`src/kernels/cuda/elementwise.cu` (`doorbell_ring/publish/wait`), tests: `tests/core/host_graph_launch_test.cu`,
`src/kernels/decode_cluster_parity.cpp` and the `*_parity.cpp` kernel tests run in captured form.
Their three interface facts come from a micro-benchmark written to prove them (`bench/micro/graph_capture.cu`,
cited in graph.hpp; file since cleaned from the tree) — "verify on the installed CUDA version with a minimal
test before building on it".

### 2.1 How Strata does it (verified from source)
- **Shape: TWO GRAPHS PER LAYER, SPLIT AT THE ROUTER** (session.cpp:226). `pre` graph = everything up to and
  including the router + a DOORBELL ring (device publishes ids_/weights to pinned host memory and bumps a seq);
  the host expert pool then runs on what the doorbell published; `post` graph = MoE combine + rest, using THIS
  layer's weights. A single whole-layer graph is impossible because `moe_combine` needs the pool's answer and
  the pool needs the router's output. (When experts are 100% VRAM-resident, verify.cpp switches to a
  ZERO-DOORBELL all-resident window graph - one graph, no host round trip.)
- **GraphRegistry** (`graph.hpp`): capture-once-replay-many keyed by `(layer_type, n_tokens)`; static input/
  output buffers at fixed addresses; `record()` runs the callable exactly once (on capture); a capture that
  produced ZERO nodes is an error ("wiring mistake", never replayed happily).
- **Completion without stream-sync**: each graph records a done-event; the host uses `wait_ms` (poll the
  DRIVER's event, never a memory spin — a memory-only spin starves the WDDM batched submission: measured
  5,907 spins with the flag never flipping until any driver call). Timeouts = hard failures ("a hang, not
  'probably fine'"). Zero `cudaStreamSynchronize` inside the layer loop.
- **`HostGraphLaunch`**: a graph containing device doorbell-waits can block the launching thread inside the
  instrumented launch; therefore the graph is launched on a helper thread while the service thread keeps
  servicing doorbells; the launcher joins after, and an early failure first releases the GPU's mapped waits.
- **Device-side waits inside graphs**: `doorbell_wait` (spin on the pinned doorbell flag), the PLE-ready flag
  wait (verify.cpp: "the zero-doorbell window graph has one host wait, the PLE flag…") — the graph itself
  waits for host-produced data instead of ending and re-launching.
- **Warmup of every shape**: the registry records on first use of each `(layer_type, n_tokens)` key; window
  sizes are a fixed small set (tokens-per-window ∈ spec window sizes), never per-step dynamic.

### 2.2 REQUIRED & CRITICAL rules for UltraLLM
- **ALL CODE IS CAPTURE-SAFE. This is a whole-project rule.** Every kernel/launcher added in any phase must
  be safe to run inside `cudaStreamBeginCapture(ThreadLocal)`: no `cudaStreamSynchronize`/`cudaDeviceSync`/
  event-sync/`cudaMemcpy` (blocking) inside a captured body — their instantiate error literally names this
  ("a synchronous call in the layer?"); no host reads of device data mid-body; no lazy allocation; no host
  control flow that depends on device values. Host-decides/launches-per-op code (our current CUDAGraph node
  replay) does not qualify; the body must ONLY LAUNCH.
- **Anything that changes per step lives in DEVICE memory, never in kernel arguments**: token positions, M-RoPE
  indices, sequence offsets, window ids, expert ids (args are baked at capture; buffer CONTENTS are re-read at
  replay — that is exactly what makes two-graph replay work). Our existing per-token position rule generalizes
  to ALL variable data.
- **Fixed addresses forever**: every buffer a captured body touches is allocated before capture (during init,
  §1 order) and never reallocated/moved; the graph owns no memory. Combined with §1: allocation plan is
  final before any capture.
- **Host<->graph handoffs are explicit and only two kinds**: (a) DOORBELL (device publishes to pinned mapped
  memory + seq; host polls the seq, runs the pool, post-graph consumes results) or (b) DEVICE WAIT KERNEL
  inside the graph on a pinned flag (PLE-ready, expert-ready). Never end-and-sync mid-layer; never assume a
  host memory spin will observe device writes (poll a driver event for graph completion).
- **Graph shape set is closed and small**: keyed by (layer type, token count); new shapes only via explicit
  capture, with zero-node capture treated as a bug. Warmup run before first replay of a shape; capture errors
  abort startup, never fall back silently.
- **Graph-launched-but-waiting patterns go through the out-of-thread launcher** (HostGraphLaunch) when the
  same thread must service doorbells; the launching thread must never be the one the doorbell service needs.
- Testing rule (copy theirs): kernel parity tests run in graph-captured form, not just direct-launched, so a
  kernel that breaks capture fails CI immediately.
- **Capture-safety AUDIT per entry point (deep-scan, `qsa.hpp`):** before capturing any body, list its arguments
  that CHANGE PER TOKEN (their list: pos, n_kv, n_bid, selection width) and move ALL of them into ONE small
  device step-state buffer (`step[0]=pos, step[1]=n_kv, step[2]=n_bid, step[3]=width`) — args become constant,
  the buffer is updated once per token. The uncaptured failure is not a crash: every token at position 0,
  attention over one cell — "finite, plausible, and indistinguishable from 'the model has no context'".
- **Why graphs, in their numbers (deep-scan, `session.hpp`):** the engine is LAUNCH-BOUND, not bandwidth-bound —
  every kernel measured ~0.028 ms including a 48-element one (that is the null-stream launch cost); replaying
  the 43-node layer graph: 1.585 ms vs 2.393 ms launched directly = 1.51x pure launch overhead. This is our
  §3 host-overhead cause, quantified on a comparable driver.
- **Stuck-flag watchdog (deep-scan, verify.cpp #267):** any window/graph whose spin-kernel waits can get stuck —
  on give-up raise EVERY flag word past any ring value (UINT32_MAX) so waiting kernels exit, wait a bounded
  time, then refuse further work on that verifier. Without it a stuck graph stays resident and the GPU is dead
  until power cycle. Copy this into our doorbell/flag design from day one.


## 3. Measured baseline (2026-12-25, same box, same model) — this plan is judged against it

| Metric | Strata (`strata-iq3_s.log`) | UltraLLM (`fnx_fwd_20261225_194037.log`) | Gap cause (measured, not theory) |
|---|---|---|---|
| Prefill | **922–934 t/s**, chunk auto-cut 1765–2035 tok | **18.6 t/s** @53-tok (56 pre-graph) | MoE section: `copy=267.5` issue + `SYNC=669.5` + compute=9.5 — fully serialized; chunks 512 |
| Decode (BASE, spec OFF) | **cache hit 36–48%**, **16–20% picks read by GPU directly over PCIe**, rest CPU int8 | **6.9 t/s**: arrive 81.0 = **stage 60.7** + work 23.3; tiers res/stg/cpu = 303/177/177 | every miss STAGED (H2D) before compute; float activations everywhere |
| Machine facts | PCIe link 25 GB/s (probed); VRAM 8 GB (~7.4 usable); unlocked FP16 68 TF / int8 ~136 TOPS | same | — |

**Note (owner, 2026-12-26): Strata's reference figures are the ones stated in AGENTS.md, measured
with speculative decoding DISABLED — that is its BASE speed: decode ≈ 30–37 tk/s, prefill ≈
900–1800 tk/s (the "catch up" bar).** Final goals (AGENTS.md): decode 45+ tk/s base, 60–70+ with
speculation, prefill 2000+ tk/s — **end-game targets (owner, 2026-12-27): the status AFTER the full Strata
port is complete AND the §24 optimization candidates are worked through** (they can be exceeded further from
the web-sweep set); they are NOT row-level acceptance criteria — rows are judged only against the §3 bars
and §11/§22.3 gates. `--spec 4` is only the multiplier on top (V9-5 territory). All
decode comparisons in this plan are base-vs-base until V9-5 ships.

v7's carried machine facts stay in force (v7 §3): dense GEMV bandwidth analysis, i-quant CPU ~5 GB/s
/core arithmetic-bound, `f = 25/49 ≈ 0.51` CPU/PCIe equal-split, Strata paper Table 5 calibration.

**Speed model (updated with today's census):**
- Prefill floor = distinct-expert bytes read once per chunk at ~25 GB/s overlapped + WMMA compute
  (~39% of 68 TF usable, Strata's own calibration). Strata delivers 922–934 t/s; that is the bar.
- Decode floor = cache-hit picks at VRAM BW + direct-PCIe picks at link BW + CPU int8 rows for the
  remainder + dense/attention via mmvq-class kernels. Strata unspec'd ~30–37 t/s on this box
  (v7 §17c: 37.6 measured, up to 45 in monitor); spec turns it into 45–70 served.
- Per-token wall must go through **overlap**, not throughput: Strata's whole design pipelines
  (gather‖compute in prefill, CPU pool‖next-layer graph in decode).

---

## 4. Model formats & data contracts

Strata side (verified in source):

| Contract | Where | Detail |
|---|---|---|
| Expert quants are **per-layer different** | `Strata-data/packs/iq3_s/native_experts.txt` v3: `layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard]` | L0 = types 18/20, L1 = 22/42 … six GGML types across the model (GSQ-RCO). Total ~50.3 GB of expert quants (matches the 50,295,996,416 B arena in §1.1; the "5.03" in earlier notes was a decimal error), offsets absolute in the GGUF or named shard beside it |
| Expert blob | `core/expert_source.cpp` + `native_experts.txt` per-line `blob_bytes` | blob = native repack (gate\|up\|down contiguous) — the unit DMA/cache slots move. Their constant `BLOB = 1,382,400 B` holds ONLY for their uniform-type native pack (24,576 x that = the 33.97 GB in their load rules). **For OUR mixed-type file the blob size differs per layer — the cache pool must be sized in BYTES with per-layer slot sizes, never one max-slot** (paper F8 claims +13% decode from per-layer sizing — secondary claim; the authoritative per-layer sizes are the `blob_bytes` values in native_experts.txt, verify before coding row 2.1) |
| Dense activations | `core/layer.hpp` docstring | **three formats, not one**: `attn_qkv/attn_gate/ssm_out` = K-quants read via **Q8_K activations** (`s2_gemv_q8.cu`), `ssm_alpha/ssm_beta` = **BF16** (`bf16_gemv.cu`). One format for all = 0.3–0.6% error (their parity tests `s_gemv_q8k_parity`, `bf16_gemv_parity`) |
| Expert activations | `kernels/cuda/quantize_act.cu`, `expert_source.hpp` | **q8_1**, one pinned buffer per layer (2560 elems, 0.3 ms/layer budget); the SAME buffer feeds GPU `i8_expert.cuh`/`native_mmvq.cu` and CPU `cpu_oracle_q8_0` (quant/x86) — identical int8 contract on both sides |
| KV | `kernels/cuda/kv_q8.cu`, `kv_q4.cu`, `kv_stream.cu` | product config `--kv int8`; Q4 V is gated, low-bit K rejected at GQA≥6 (ours is 12) — v7 §7c.7 table stands. **KV_HOST_DMA (`include/strata/core/kv_host_dma.hpp`, CUDA DEFAULT ON): with a streamed (kv-resident) layer, the prompt path's append writes new cells into the VRAM one-layer staging pool, then ONE DMA per array moves them to the pinned host copy, stream-ordered (readers see identical bytes). Per-value kernel stores to host cost ~50 us/prompt-token (~0.24 GB/s); DMA runs at link rate — our append MUST use the unstage-DMA shape; the fallback (no pool -> append writes host directly) must exist too** |
| HC | v7 7a.4, `STRATA_HC_Q8` | HC residuals Q8_0 — worth **+593 MB VRAM ≈ +290 expert slots ≈ +7pp hit rate**, not a bandwidth win |

UltraLLM status: GGUF direct load (no pack), per-layer types already handled by our dequant/MMQ
paths (all 6 formats probe-PASS, commit 8fe0684e08). Float activations everywhere.

v9 tasks (no phase — contracts enforced inside V9-1/V9-3):
- 1a. q8_1 activation buffers as the single expert contract (GPU + CPU pool + MMQ). [V9-1, V9-3]
- 1b. Dense decode GEMV keeps its Q8_K/BF16 split parity check against ours [V9-3 acceptance].
- 1c. HC Q8_0 as VRAM play [V9-6].
- Pack format (dense.bin/native_experts.txt): **do not adopt** — we load GGUF directly and it works;
  a pack would only cut startup — CONFIRMED against their loader: kernels read the ENGINE arena, never the pack; `weights.cpp`/`weights.hpp` do pack->engine form changes at load (BF16 shrink to fit VRAM, fp16 scale widening). Pack = install-artifact convenience (their --pack config), zero t/s effect; costs us a second format to maintain. Parked (v9-X list).

### 4d. Authoritative graph/math reference — `third_party/strata-llama/src/models/qwen4exp.cpp` (1294 ln, owner-flagged 2026-12-26)
Strata keeps a llama.cpp fork; this file IS our architecture (`qwen4exp`, 48 ln → `LLM_TYPE_A3B`).
Use it as the cross-check oracle for every math edge in our kernels — same math as `core/layer.cpp`,
but written as explicit graph ops (op names, shapes, constants). Verified contract:
- **Metadata (GGUF KV)**: per-layer `EXPERT_FEED_FORWARD_LENGTH` **array** (n_ff_exp varies by
  layer!), `n_ff_shexp` scalar, `dsv4_compress_ratios` array, `HYPER_CONNECTION_COUNT` (>1 enforced)
  + `HYPER_CONNECTION_LOW_RANK` (HC down/up are low-rank hc_dim→lr→hc_dim), indexer
  heads/k-length/top-k, `rope_sections[4]` (IMRoPE), PLE keys: `PLE_LAYERS` (exactly ONE layer
  allowed), `PLE_NGRAM_SIZE`, `PLE_HEADS_PER_NGRAM`, `PLE_CONV_KERNEL`, `PLE_{LAYER_MULTIPLIERS,
  HEAD_OFFSETS,HEAD_VOCAB_SIZES}` (offsets/vocabs stored u64), `EMBEDDING_LENGTH_PER_LAYER`,
  `PLE_EOS/IMAGE_TOKEN_ID`. Missing PLE key group ⇒ PLE off (all fields zero).
- **Tensor layout**: `wq` = single Q-projection with **[q|gate] interleaved per head** (Qwen3Next);
  attention output gated `out*sigmoid(gate)` before `wo`; per-head RMSNorms on q,k; `wqkv` single
  [q|k|v] + separate `wqkv_gate`(z); GDN conv channels = `2*key_dim+value_dim` (**sized from wqkv,
  not ssm_d_inner**); experts = 512, gate/up may be fused `ffn_gate_up_exps`; shared expert has its
  own **sigmoid** scalar gate from `ffn_gate_inp_shexp`.
- **HC math** (two modules/layer + head): gamma stored as **(1+w)** already (grouped RMSNorm ×
  w[n_embd,hc]); down GEMV → `silu(scale=1/hc)` → up GEMV → mix = mean over streams of
  `(xn*sigmoid(gate))/hc`… exactly the `GR_UP75`-shaped fusion (`dsv4_hc_pre_gated`); inject =
  `w_inject` GEMV; combine weight = **`2*sigmoid(inject/hc)`** (zero inject = plain residual);
  every stream adds `block_out*w[s]`; head module = same mix with no inject = the final output norm
  (NO separate final norm exists).
- **QSA top-k (exact edges)**: indexer k cached **raw** (norm+rope applied AFTER block-mean pool —
  "one meaned indexer key scores each block"); pool = mean over `compress_ratio` block members, then
  rms_norm + `rope_multi(blk_pos)`; score = per indexer-head dot → **relu** → sum heads (lightning
  indexer rectification); causal block-bias added at block granularity (1/r ratio of cells); top-k
  width = **`indexer_top_k + r - 1`** (whole blocks + tail; cut on block boundary); attention =
  dense GQA restricted to selected cells, mask built via set_rows unmask; **Hadamard rotations on
  q/k/v before they enter the quantized cache, own-inverse undone on the V side of the output**.
  rms_norm launch trap: ne2 grid cap 65535 (262144/4 = 65536 — reshape pattern matters).
- **GDN math** (matches layer.hpp docstring): beta=sigmoid, gate = `-A*softplus(alphaW+dt_bias)`,
  l2norm q,k **not v**, k-heads repeated to v-heads only in unfused path, output gated norm =
  **rms_norm(out)*sigmoid(z)** (Qwen3.5 used silu — different!), then `ssm_out`.
- **PLE (full spec — our PLE store must match this exactly)**: host-side int64 hash —
  `mixed_n = (t0*m0) ^ (t1*m1) ^ … (n-gram window, n = 2..ngram_size)`,
  `row = mixed % ple_head_vocab_sizes[h] + ple_head_offsets[h]`, heads ordered
  `(n-2)*heads_per_ngram + g`; **EOS in window resets all at-or-before it** (missing predecessor =
  EOS; the token's own EOS does NOT cut its context); image/embd batches substitute
  `ple_image_token_id` (fallback EOS); predecessor tokens come from attention KV cells (`ext.tok`).
  Math: key/value GEMVs from gathered emb; grouped norms on key/query/conv-in;
  `gate = sigmoid(sign(s)*sqrt(clamp(|s|,1e-6,inf)))`, `s = Σ key·query / sqrt(n_embd)`;
  **`hidden += gated_value + silu(conv(gated_normed(gated_value)))`** — the gated value is added
  BOTH raw and through the conv; depthwise conv is **dilated by ngram_size**, history kept in the
  recurrent state row (`get_p_l`), so chunked prefill == single-shot.
- **State rollback for speculation (directly feeds V9-5)**: `TAG_RECURRENT_ROLLBACK_SPLITS` — conv
  histories are written into **`n_rs_seq+1` rollback slots**, slot s holding the tail s tokens
  earlier, so a verify reject of s tokens just reads slot s ("rejected rows never enter recurrent
  state" = bookkeeping). Our conv-state buffers need the same slot layout before V9-5.
Cross-check duty (every phase touching model math): diff our kernels against this file's op order +
constants; where Strata's own engine (`core/layer.cpp`) and this file agree, our kernel must agree
with both. Our built QSA/GDN/HC/PLE passed parity vs `ref/gdn.py`/our python ref — this file adds
the edge semantics above; re-verify PLE hash (multipliers/xor/EOS reset) and HC (1+hw, 2*sigmoid)
against it at first touching phase.

## 5. Loading & memory system

Strata: `artifact/gguf_reader.cpp` (mmap, no ggml, arch guard `qwen4exp`, multi-shard) →
`core/weights.cpp` residency → `core/pinned.cu` + `platform/memory.cpp` (sliced pin-by-need —
v7 7a.8, each expert = 3 ranges; `STRATA_RESIDENT_PIN`, auto RAM budget, NUMA) →
`core/vmm.cpp` (**CUDA VMM elastic KV**: one reserved VA range, physical mapped in 2 MiB chunks by
`--kv-grow`, so graphs/captured pointers stay valid while KV grows) → `core/expert_cache.cpp`
(~200 VRAM slots, auto sizing) → PLE gguf DirectIO + `EMBED_VRAM`.
Rejected (v7 §16, still true): whole-arena `cudaHostRegister`, pin-all-50GB, `VirtualLock`,
`MEM_LARGE_PAGES` (err 1450), single reader (use 4), DMA spanning two pinned ranges (3 copies/expert).

UltraLLM status: GGUF loader OK, pinned arena OK (post-Lazy_Allocs fixes), VRAM budget hardcoded,
expert cache structure exists (P11-C). Missing: VMM elastic KV, sliced pin-by-need granularity audit,
HC Q8 sizing gain.

v9 tasks:
- 2a. Keep startup sequence; re-verify pin-by-need covers the pcie-direct working set (V9-3 dep).
- 2b. VMM/elastic KV so expert-cache and KV do not fight for the last MB at 262K [parked until V9-5;
  v7 §7e segmented cache is the design, vmm.cpp is the mechanism].
- 2c. **(deep-scan) Loader read path: never read tensors through `std::ifstream`.** MSVC splits ifstream reads
  into 4095-byte pieces — their expert load ran at 0.44 GB/s that way (their #230); use `FILE*`/ReadFile with
  multi-MB reads (and `FILE_FLAG_NO_BUFFERING` 4 KiB-aligned windows, 16-expert chunks, when the file cache
  cannot keep the bytes — `expert_source.cpp` load paths).
- 2d. **(deep-scan) Pre-load validation of every expert tensor BEFORE any allocation** — their `check_experts_gguf`
  checklist is the contract test: tensor present in the named shard, GGUF type == expected per role, shape
  [cols, rows, n_expert], payload bytes per expert match, `data_start+offset` == expected, run stays inside the
  shard (catches truncated shards and wrong packs as a message, not as 44 GB of plausible wrong experts).

## 6. PREFILL — the biggest gap (18.6 → 900+ t/s)

### 6.1 Strata mechanism (verified)
- `prefill/prefill.cpp` = one class, **26 instrumented phases** (`PfPhase`: embed+steps, hc*, gdn*,
  qsa proj/indexer/select/attn, **router+shared, host grouping, gather, wait copy, dequant, gemm
  gate/up, gemm down, combine**, ple, kv stage…). `STRATA_PREFILL_TIMING` prints the same census
  we added — our `fwd: grp ms` maps onto `kPfNames` one-to-one; compare phase by phase.
- **Chunking: `--prefill auto` → 1765–2035-token chunks** on this box. Everything per-chunk fixed
  (router, tables, KV staging) amortizes 4× better than our 512.
- **MoE = MMQ stream**: q8_1 X/H planes; groups bounded by `STRATA_PF_GROUP_CAP` with
  `STRATA_PF_GROUP_SCRATCH` — GU/H/Hq hold only `group_cap` rows; groups bigger than the cap run as
  **sub-ranges** with per-range bounds tables (bounded pipeline, not monolithic).
- **Gather-ahead** (`STRATA_PREFILL_STREAM_AHEAD` default on): H2D of group g+1 overlaps compute of
  group g. Their census shows `gather`/`wait copy` small exactly because of this.
- **`STRATA_MMQ_DIRECT=1`**: resident experts are read **in place in their cache slots** via the
  pointer-table MMQ — zero gather for them (per-layer counter `mmq-direct nd of N`). This is the
  bridge from prefill into the decode cache: same slots, read by both.
- Dense projections: grouped WMMA f16 (`prefill/gemm.cu`, `pf_wmma`), multi-token rows.
- Attention: `qsa_prompt_attn.cu` + `PROMPT_ATTN_IMMA` (int8-KV prompt attention), `qsa_select.cu`
  **two-pass exact top-k** (7a.9: single-pass bound, re-score 3xTF32 only near cut-off).
- GDN prefill: their `gdn_chunk`/`GDN_TC` need 122 KB smem/128 SMs — **N/A on our 48-SM card**
  (v7 7a.13). Our chunked GDN path stays; keep its phase cost low.
- VRAM: `--prefill-head-alias`, `PF_HC_REGION`, head output aliased — prefill borrows the decode
  regions; they freed 0.3–0.5 GiB. (We already do prefill borrowing — keep, and use it to raise the
  cache/cap sizes, not to save startup.)

### 6.2 UltraLLM status
Phases exist (chunked prefill, host grouping → gather → WMMA-f16 grouped `moe_grouped_layer`);
**serial**: copy→sync→compute; 512-token chunks; CPU-tier row split at prefill (Strata never splits
prefill rows to CPU); no direct-in-place reads; MMQ kernels ported and probe-verified but not wired.

### 6.3 Phase V9-1 — Prefill MoE = their pipeline (kernels already ported)
1. `moe_grouped_layer` MMQ branch: q8_1 planes via `quantize_mmq_q8_1` (ids = row→token),
   ids/bounds per group incl. bounds pad-skip (probe tab3/tab4 PASS); device-side dst.
2. Group-scratch + sub-range semantics (`FNX_MQ_CAP` rows cap; bounds sub-tables) — their exact
   bounded-pipeline shape.
3. Gather-ahead: ping-pong pools + copy stream; delete the inter-group sync. Per the
   prefill.cpp full scan (deep_scan): copy the WHOLE group's blobs in ONE gather launch,
   wait ONCE on the group's last streamed copy (copy stream is in-order), release all the
   group's ring slots with ONE event (slot→event indirection); keep a dedicated pinned
   host ISSUER thread for all ring copies so the kernel-launching thread never blocks
   behind host blob reads; activations via `quantize_scatter` = quantize each token ONCE,
   scatter its K row copies.
4. Direct-in-place for resident experts: 16-param host table + select chain (`mul_mat_q_tab_case`),
   zero gather; `FNX_MQ_DIRECT=1`.
5. Prefill keeps all rows on device (no CPU split).
Gate: phase census aligned to `kPfNames` — `gather`/`wait copy` < 15% of MoE section;
`gemm_gu+gemm_dn` visible; prefill ≥ 400 t/s on test_long, ceiling attempt 900+. §7 parity gates.
Expected: 10–25× on prefill. (v7 #8/#9/#20 measured 2.33× from head alias alone; the 60× here is
serialization removal, which is what Strata's own census shows.)

### 6.4 Phase V9-2 — Chunk & policy parity
Their `--prefill auto` definition (generate.cpp:949): **the largest chunk whose buffers the expert
cache can lend**, default ceiling 8192, `auto:16384/32768` raises it; a bare auto stops at 6144 on
the capped builds; a user-named chunk is uncapped. On this box that computes to 1765–2035. Port the
*rule* (budget-derived chunk from lent VRAM — v7 §7e elastic lending), not the constant.
`g_planned_chunk` 512 → same auto rule; KV/QSA staging sized for it; no per-chunk host walls. Gate: cold prefill linear in chunk to the V9-1 ceiling; TTFT on OMP turns
improves proportionally. Expected: further 2–4× on top of V9-1 (their numbers: chunk is why fixed
costs vanish; our SYNC=669.5 is the per-chunk walls).

## 7. DECODE — 6.9 → 25–37 t/s unspec'd

### 7.1 Strata mechanism (verified)
- **Orchestration (`core/session.hpp`, `core/graph.hpp`)**: ONE token through 48 layers; a graph
  unit is **ONE LAYER** (`GraphRegistry` keyed by `(layer_type, n_tokens)`, static fixed-address
  buffers; per-token position/step counts arrive via fixed device buffers — rounds 211–214).
  **The layer loop is NOT captured** — deliberately: "the HOST decides when each layer runs. That
  decision is the whole point — it is what lets the CPU expert pool start while the GPU is still
  working on the next layer." Doorbell protocol between layers. 12 QSA + 36 GDN state sets; GDN
  scratch shared, QSA scratch shared.
- Dense per-layer (`core/layer.cpp`, docstring order = `ref/gdn.py` verbatim; the four traps:
  SiLU before split, v not normalized, q scaled 1/√S **after** l2norm, state transposed):
  Q8_K/BF16 activation split; `fused_gr.cu` (**GR_UP75**: gate-GEMV + sigmoid + stream mean fused),
  `native_gr_norm/postops.cu`, `side mixer SIDE_MIXER=2`, `ATTN_DAILY`.
- **Expert supply (`core/expert_source.cpp`, `expert_cache.cpp`, `pcie_share_rule.hpp`)** — three
  tiers, never staged:
  1. VRAM cache slots (~auto-sized, ~200 here; STRP profile ranking;
     **adaptive admission** `ADAPT_FETCH=2` + `ADAPT_LAG=2`: 0.50→0.72 hit measured by them;
     **evict-now / admit-on-landed** (their F10: +2.7% just from not copying up to 96 experts
     between rounds)).
  2. **PCIe-direct**: `--pcie-mode auto|dma|kernel|direct`, `--pcie-frac` 0.55 native-pack default
     (0.2 for Q2_0). PcieAuto exact rule (`core/pcie_share_rule.hpp`, read 2026-12-26): missed-expert
     share carried by the link = `link / (link + k·R)`, R = pool GB/s of expert bytes, k = 1.85 at
     R≥30 falling linear to 0.8 at R≤12, rounded to 0.05, clamped [0.10, ceiling]; ceiling 0.60
     shipped, 0.95 with the HYBRID pool-follow rule; `STRATA_ADAPT_NOWAIT` NOT default (breaks
     verify-window repeatability). GPU kernels read the pinned RAM copy directly (zero copy). v7
     already established: copy-kernel reads > 20% misses are SLOWER. **No stage-then-compute path
     exists in their code.**
  3. CPU pool (`kernels/cpu/pool.cpp`, `quant/x86`): q8_1 activations (`cpu_oracle_q8_0`),
     `CPU_IQ_ALL_EXACT1`; row/task-granular (never expert-granular — v7 §16).
- Expert kernels: `i8_expert.cuh` + `native_mmvq.cu` (llama MMVQ port, docs/native-mmvq.md),
  `moe_fused_iq`, `GU_SWIGLU` fused swiglu, `B6_MMVQ_ROWS` (activation-fragment reuse across rows —
  feeds spec verify rows too), `native_moe.cu` dispatch, `s2_expert_grouped.cu`.
- Router on-device: `native_router.cu` + `router_top10.cu` — one fused 512-top-10 kernel.
- Attention decode: `qsa_decode_attn.cu` + `qsa_select.cu` two-pass; KV `kv_stream.cu` strip
  staging **fail-closed** (v7 7c.10: "attention stops if a needed strip lacks a device copy").
- Sampler: fused (`kernels/sampler` + `sampler_parity`).
- v7 #6 carries: **R-rows + hoisted 16 B loads + I2F trick (−9 ms)** — our multi-col GEMV took this;
  re-check against `native_mmvq` dispatch for any format we do not cover.

### 7.2 UltraLLM status
Whole-step graph attempt (REGRESSED vs eager at parity; P11-D close-out pending), service threads
OK, CPU pool OK (float act), tiers: res 303 / **staged 177** / cpu 177 — the `stg` tier is invented
by us, does not exist in Strata. Float activations. Host top-k (prefill) / small device argmax.

### 7.3 Phase V9-3 — Decode experts GPU-first + int8 activations
1. Port `i8_expert.cuh` + native_mmvq expert rows against our blob layout (3 launches vs blob
   repack — probe decides, both exist in their code).
2. q8_1 activation contract end-to-end; CPU pool consumes the same q8_1 buffer (port
   `cpu_oracle_q8_0` + x86 int8 dots; Zen3 = AVX2 path, no VNNI).
 3. Kill the `stg` tier: implement `pcie_mode kernel|direct` share — port `pcie_share_rule.hpp`
    verbatim (constants above; our pool R and link L already measured: 25 GB/s, pool ~5 GB/s/core)
    + PcieAuto probe windows + DMA share from the CPU thread (already built); no staged uploads.
4. `B6_MMVQ_ROWS`-style row reuse where our GEMVs read the same activation (dense + future verify).
5. **Pool wake protocol = theirs (deep-scan `pool.cpp/.hpp` — this is the direct fix for our
   "pool: slow wake 2–20 ms" bottleneck):** a wake is ONE `fetch_add` on an epoch word; worker claims are a
   CAS on one 64-bit word `epoch | njobs | index`, so a late-waking worker's claim fails automatically
   (their issue #29: a woken sleeper still counted as parked → `done != n` could never end: the host must
   wait for `done == n` **AND** parked, and the epoch makes the race moot). The wait loop: check the epoch
   every iteration, read the clock only every 1024 pauses, and NO shared atomic counter in the wait loop
   (their removed `pauses_` counter: workers ping-ponging a line the host also writes). cv-sleep only after
   the spin-before-sleep timeout. **The host thread must be pinned and joins the drain** — measured 26.9 vs
   36.3 GB/s when an unpinned spinning host lands on a worker core (placement alone = 1.35x). One worker per
   PHYSICAL core (SMT siblings halve the DRAM bandwidth the expert kernel is bound by); the host's core is
   excluded from the pool. Activation quantized ONCE per layer and shared across the batch (saves 480
   conversions/token); zero allocations in the token path; the done-wait has a progress-reset stall timer
   that prints pool diagnostics and aborts rather than hanging.
Gate: census `stage≈0`, new `direct` counter + `pcie_bytes`; arrive≈work; unspec'd ≥ 20 t/s
(interim), V9-4 gate below. Parity: §7 gates + dense GEMV parity vs Q8_K/BF16 split.
Expected: 3–5× (stage 60.7 ms gone, CPU rows int8 ~2×, hit-rate work in V9-6 adds more).

### 7.4 Phase V9-4 — Decode orchestration = their shape (TWO graphs per layer, split at the router)

Source discipline (applies to everything below): `docs/Strata-Paper.pdf` is a September-2026 writeup about
an RTX 5070 box and earlier model naming — its numbers are SECONDARY. Where paper and code/Appendix-A
measurements differ, CODE + MEASURED LOGS win; paper claims are kept only as design warnings or corroboration.
(read fully 2026-12-26; findings F1-F13):
- **F5 (do NOT try):** splitting a verify window into two token-groups so one group's CPU experts overlap the
  other's GPU work — exact but ~7% SLOWER (dense weights read twice, fewer shared experts per group).
  Their paid alternative: move a SHARE of misses to the copy engine (F9, 55% for i-quants = +10-16%) and
  next-layer prediction (paper §7; our §24 DAOP candidate). Consistent with §3's "overlap, not throughput".
- **F1 balance is the target, not a defect:** at 4K/Q2_0 the round is ~14.6 ms GPU + ~13.4 ms CPU waiting on
  each other; "no single upgrade doubles speed" — set expectations for §11 acceptance accordingly.
- **F8 cache sizing:** bytes-per-layer slots (see §4 contract above), not uniform slots, not slot counts.
- **F11 confirms row 1.2:** their prefill was bound by per-expert kernel launches + fp16 dequant (only ~7 of
  26 GB/s PCIe used) — the grouped/fused prefill kernel, not PCIe, is the lever. Matches §6.
- **F12 confirms §4.3:** at 262K, KV pressure removes ~2,900 cached experts (4,500 -> 1,600) and acceptance
  drops; 95 -> 56 t/s. Our long-context cliff plan is the same problem.
- Free hardware knobs they name (paper §7): RAM at rated speed (EXPO/XMP ON — owner to verify our box), keep
  the display off the inference GPU, WDDM launch overhead >> Linux — another reason graphs are mandatory for us.
Replace the whole-step graph attempt with their design, verified in `core/session.cpp:226`:
**"TWO GRAPHS PER LAYER, SPLIT AT THE ROUTER. `pre` ends with the doorbell rung; the host then runs
the pool on the bytes the doorbell published… then the `post` graph."** Graphs keyed by
`(layer_type, n_tokens)`; per-token position/step counts via fixed-address device buffers; the doorbell
is pinned memory (`h_x_f` host-mapped, ring kernel + host probe, `cpu_relax` spin); the pool's answers
land in a baked-in `parts` address the post-graph reads. This makes the CPU pool start while the GPU is
already on the next layer — the exact thing our whole-step graph cannot do (our P11-D failure mode). This *is* P11-D's intent, done structurally instead of patched;
v7 §16 already rejected per-GEMV graphs (+9 ms) — per-LAYER graphs are what Strata runs.
**Deep-scan guards when building this loop (full read of `expert_source.cpp`, 2026-12-27 — every one is a
bug class Strata already paid for; we must not rediscover them):**
- The GPU/CPU split is decided EXACTLY ONCE, in the `Launch` phase, on THIS layer's ids; the pool consumes
  that decision and decides nothing itself (their R4.2c: deciding on the pool side fed the previous layer's
  ids into this layer's rows — mean KL 9.69e-02 → 1.03e+00).
- The GPU hit path and the CPU pool use the SAME activation quantizer — same rule, fp32 scales. The stock
  Q8 quantizer (fp16 `d`) differed from the pool's scaled rule in 80/80 chunks, up to 4.76e-04 relative:
  a hit silently ≠ a miss (their R4.2h; `bench/micro/act_quant_parity` is the model for our parity test).
- Re-quantize the activation EVERY layer: `x_f` is one fixed pinned buffer — anything keyed on its pointer is
  layer 0's activation used 48 times.
- Zero hit rows before the GPU writes them (a row that hit last layer and misses this one is summed as-is —
  "finite, plausible, wrong"); skip the zeroing ONLY where a device kernel already zeroes those rows.
- Run activation quantization only for tokens that actually have CPU rows (all-GPU token → no CPU activation,
  their #578).
- Publish the expert plan BEFORE starting CPU work; the copy-engine DMA then runs beside the pool. One
  `cudaEventQuery` on the hit event after launch ("hit_poke") is what lets WDDM enter the driver and start
  the GPU work while the host is still in the pool — same effect as our §2.1 5,907-spin observation; and
  measure `hit_ready` vs `hit_late` (did the GPU finish while the pool ran?) as a first-class counter.
 - For verify windows later: per-entry kind (vram/pcie/peer/cpu/skip), dedupe distinct experts, split jobs at
   MAXT tokens, per-row weighted combine stays the GPU's — the pool answer is NEVER weighted.
 - Capture every window width BEFORE serving: one dummy window per allowed width at
   startup, then `session_zero` the state (Strata's window warm-up — capture paid inside
   the first real request cost them +60 ms mid-request); and the token path allocates
   NOTHING at steady state — per-token `cudaHostAlloc/cudaFreeHost` is a hidden
   device-wide sync (their P2.T10; scratch + pins made once). Both from the generate.cpp
   scan, deep_scan.
Gate: eager-vs-graph parity line gone (graph strictly faster); wall ≈ GPU body 1.25–1.65 ms/layer
group → unspec 25–37 t/s; this closes P11-D and P10d's verify-width capture need (widths 1,2,3,4,
5,6,12 per theirs).

### 7.5 Phase V9-6 — Cache policy fidelity (hit-rate climb)
Adaptive admission (ADAPT_FETCH=2, start every 4 windows / 64 swaps / decay 0.97 — our STRP profile
loads already; their sm_86 default adds ADAPT_LAG=2), evict-now/admit-on-landed (F10), HC Q8_0
(+290 slots). Gate: `cache hit rate` in our log reaches 36–48% like theirs; decode tier census
res-share rises accordingly. Expected: −3–5 ms/tok (v7 #5: −4 ms).

## 8. SPECULATIVE DECODING — the 1.5–2.5× multiplier (after V9-3/4)

Strata (verified): **drafter = suffix/"lookup" (weightless, ~0.01 ms/token) or MTP (1.2 ms/tok)**;
`spec/controller.cpp` = cost-model chooser: `CostModel{dense_ratio[1..8], distinct_ratio[1..8],
hit_rate, extra_use_cost=0.25, sync_ms=2.4, mtp_draft_ms, lookup_draft_ms}` → picks k maximizing
tokens_per_ms; EMA-adapted accept rates (`observe(accepted, lookup_match)`); `K_MAX=8`, `--spec 4`
caps at 4. Their measured union-of-misses cost: T=2 → 1.75× one token's misses, T=3 → 2.4×, T=4 →
3.05× (verify.hpp docstring) — same shape as our `distinct_ratio` needs. Verify = `core/verify.cpp` batch rows (`B6_MMVQ_ROWS`, `fuse_rows` "143-amdk",
`attn_rows` batching), draft KV planning (`draft_kv_plan`), and the hard rule: **"rejected draft
rows must not enter recurrent state"** — their exact commit protocol (verify.hpp, read 2026-12-26):
T tokens go through all 48 layers in ONE captured graph; every kernel is single-token-exact (multi-col
MMVQ exact mode, T-token GDN kernels, multi-token CPU expert rows) so accept == what greedy would
produce, bit-for-bit. The window appends K/V + indexer keys for ALL T positions but touches no GDN
state; `commit(n_keep)` replays the accepted prefix into GDN conv/recurrent from stored inputs,
restores the indexer tail from snapshot and re-appends accepted keys, and resets PLE history to its
snapshot; rejected KV cells are simply overwritten next time. ngram drafter from PLE
(`src/ngram`, `kernels/ngram.cpp`) for copy/edit-heavy turns (v7 #25: 2.5–3.5× there, cap 24–64
rows). DFlash2 (dflash2.hpp): 5-layer block drafter, hidden 2560, reads target hidden taps after
layers 5/15/25/35/45 (mean of 4 HC streams), produces 7 drafts in one pass, top-16 path selector,
Q8_0-packed; ring keeps only committed rows so it needs no rollback; graphs per context-row count
n=1..8. (LOW priority, v7 #27.) Draft microbatch cap 64 rows (v7 7c.2 MANDATORY).
Prerequisite found 2026-12-26 (§4d): recurrent-state **rollback slot layout**
(`TAG_RECURRENT_ROLLBACK_SPLITS`, qwen4exp.cpp) — conv histories in `n_rs_seq+1` slots, slot s =
tail s tokens earlier; verify-reject = read slot s. Our conv-state buffers need this before V9-5.

**MTP stays parked (owner decision 2026-12-27):** two named risks — it can trade accuracy for speed, and it
can trigger the repeating-loop failure mode (the engine loops the same words until stopped; OMP's guards
exist but are not always enough). v9's mandate is an ACCURATE BASE engine first; adding MTP early would
interfere with exactly the debugging this build-out needs. Re-open only at V9-X, after the base + suffix
stack is verified. Facts below for that visit.
MTP protocol facts (deep-scan `mtp.cpp/.hpp`, for when V9-X picks it up): the draft layer's attention is
DENSE over every cell it has seen — below 2,051 cells that is identical to the model's sparse selection —
so draft/rejected cells never touch indexer state and are simply overwritten when their position is redone
(no draft-KV rollback). All 512 draft experts (~708 MB at IQ3_S) are VRAM-resident; during a prompt that
block is LENT to the prefill ring IN PLACE (the graphs baked its address; reclaim copies back — never moved,
never re-captured) and no draft step runs while lent. Probe acceptance baseline: 0.89/0.86/0.85 at draft
steps 1–3 (`tools/mtp_probe.py`). Catch-up window = accepted+1 rows (a rejected row's K/V is never replayed —
no later read reaches past the drafted cell). Draft head may run over a vocabulary subset (shipped language
heads 40–60K rows; OOM error names a smaller one), and its rows are shared with DFlash2 when bytes identical.
UltraLLM status: MC verify GEMV built (P10d, default ON); verify-width capture exists; **no drafter,
no controller** (P11-F shelved mid-flight when vw-selftests stalled — the selftests must be redone
against `verify_kernels.cu`/`spec_verify_parity.cpp` behavior, not re-derived).

Phase V9-5: suffix drafter (port from `verify.cpp` suffix path + `spec/suffix_drafter.cpp`
interfaces) + Controller (port `spec/controller.cpp` CostModel verbatim, retune our measured
dense_ratio/distinct_ratio from our census) + verify batch rows on the MC kernels + state rollback
rule above. Gate: v7 §19c synthetic acceptance harness first; then served t/s ×1.5–2.5 on
copy/edit workloads, ≥99% top-1 parity, KL unchanged.

## 9. SERVER / OMP INTEGRATION — the TTFT deliverable (v7 §10/§13, dropped by v8)

Strata: `--serve` OpenAI-compatible (`ultrallm.exe` twin), `core/conversation_*`:
park/checkpoint/restore (async checkpoint: 104→34 ms, restore 114→28, park 212→64 — v7 7a.10),
`conversation_cache.hpp` = CPU-only ownership + token-equality/image-identity/steering reuse.
Prefix cache (v7 §10): **root + tail + spread + rewind** → cached OMP turn TTFT 0.8–2.5 s.
`keep_alive` + session ownership (`core/session.cpp`).

UltraLLM: HTTP server built; **no conversation/prefix cache**. This is our v7-endorsed edge over
Strata on this box (their log: "conversation cache off: not enough free RAM").
Phase V9-7: port conversation cache + async checkpoint (single-batched 37 D2H — v7 7a.10) + prefix
policy. Gate: second identical prompt TTFT ≤ 2.5 s; no decode-path regression.

### 9.1 How OMP actually drives our server (from the official docs — read https://omp.sh/docs/how-it-works , https://omp.sh/docs/context , https://omp.sh/docs/custom-models )
- **Every turn = one full-context re-send over an OpenAI-compatible chat API.** Context = system prompt +
  project files (AGENTS.md/RULES.md loaded every session) + full tool definitions + conversation turns +
  tool results. Nothing is incremental at the protocol level → our value is 100% in KV reuse
  (conversation/prefix cache, §9 design above). A stable system-prompt handling + chat template is a hard
  requirement: if our template or tool-schema rendering changes between turns, our prefix cache never hits.
- **Client-side context management**: output spilling (long tool outputs replaced by summaries; full text in
  local:// files — these come back as our `read` results) and **auto-compaction near the window edge**:
  older turns are replaced by a summary checkpoint. At compaction the prefix CHANGES (legit cache miss for
  the summarized region) — our checkpoint/session logic must treat a post-compact turn as a new prefix, not
  a bug. Their auto-compact fires at window-minus-reserve → with our advertised 262k we will see a compact
  cycle in long sessions; checkpoints must make the post-compact re-prefill cheap too.
- **Sessions are TREES** (`/tree` rewind, `/fork`, `/wt`): one client conversation = many branch variants
  re-sent with common prefixes; keep-alive + per-conversation ownership + tail checkpoints (the Strata model)
  is exactly the right structure; never global LRU-eject the main conversation when any other context arrives.
- **Roles + subagents**: OMP routes model ROLES (default/smol/slow/task/commit/...) — pointed at our one
  local model, all roles hit OUR endpoint, and `task` subagents run **concurrently with fresh contexts**.
  `--parallel 1` would serialize them (correct but slow); the real requirement is a session slot table
  (main + a few subagent contexts co-resident, §9 park/checkpoint) or user-side config: single role, no
  subagents. Decide at V9-7 with measurements (KV size per role, 262k budget).

### 9.2 Exact server compatibility checklist for ultrallm.exe (from https://omp.sh/docs/custom-models )
- `/v1/models` must report the REAL context window (262148) and max output — OMP meters context and
  auto-compacts from what we advertise; wrong numbers = premature compaction or overflow errors.
- Discovery: act like the llama.cpp engine (auto-probed at `:8080`, then `:8989`) or be added via
  `~/.omp/agent/models.yml` with `api: openai-completions`, `auth: none`.
- MUST support: SSE streaming; OpenAI tool/function calling (OMP always sends full tool schemas); tool-result
  message rounds; **token usage inside the stream** (final chunk `usage`, incl. cached tokens) — their
  fallback `compat.supportsUsageInStreaming:false` exists for engines that skip it; we should send it.
- Field tolerance (their `compat` switches tell us exactly what older servers get asked about): accept both
  `max_completion_tokens` and `max_completion_tokens`; accept or 400-doc `developer` role; support
  `tool_choice` or they disable it; ignore `reasoning_effort`; if emitting thinking, use the
  `reasoning_content` field (qwen-chat-template convention).
- Robustness: never 400 on unknown request fields (ignore them); correct 404 shape; graceful "context
  overflow" error (their compactor retries); keep session KV warm across idle (approvals/tool runs take
  minutes — keep_alive + parked conversations, §9 design).
- Their docs warn small local models fail the TOOL LOOP, not chat. Our differentiator: a model that CAN
  drive the tool loop; therefore JSON-strict tool-call emission is a correctness requirement — one malformed
  call = their client re-sends the whole context = our TTFT ×2.
### 9.3 Request lifecycle edge semantics — the one area §9.2 did not cover (scan of Strata driver, 2026-12-26)
Grounded in `generate.cpp` (anchors); ultrallm.exe must ship the same semantics — they are user-visible:
- **Terminal states are exactly four**: `stop | length | cancel | nonfinite` (generate.cpp 10303 note;
  15998,16224,16434). Map to API: stop token→`finish_reason=stop`, cap→`length`, client cancel→`cancel`,
  NaN logits→`nonfinite` (log + end, never a NaN into the stream).
- **Cancellation is flag-based, checked at window/chunk boundaries only** (`sl.stop`, 15998+): a running graph
  window is never killed mid-window; the flag ends the loop at the next boundary. Our verify windows = the
  scheduling quantum; nothing preempts mid-window.
- **A cancelled or failed PROMPT keeps what it already read** (13427-13431: the position the prompt pass read
  up to is what a cancelled request preserves). Cancel != discard: the KV/prefix stays warm and reusable.
- **Concurrency scope (explicit decision, from the generate.cpp BATCH_*/pipeline survey)**: V9 ships ONE
  generation stream at a time with **queued admission**; all sessions keep warm KV and hit the prefix cache,
  so OMP's parallel subagents serialize but each gets warm-start TTFT — that is the measured win. Their
  multi-slot machinery (pipelined groups, `STRATA_BATCH_DECODE_SHARE`, `HANDOFF_PIPE`, YIELD_CHUNKS,
  BATCH_SELF_COMMIT — docs/BATCHING.md) is deliberately OUT of V9 (their own defaults are Linux/multi-card
  skewed); re-open only if the §22.5 concurrency bench (1-512 sessions) shows serialization hurting served
  time materially. The verify `capture_batch` shape (§16.7.2) stays in — it is for force-check/parallel
  replay, not request concurrency.
- **Non-finite output handling exists as a first-class end state** — sampler guards NaN/Inf (our sampler must
  too; it is in the four-state closure above).
- Watchdog/stall reports reference Appendix A stall lines (#2065: VRAM-at-request-start logged; a card that
  full is the named cause of a never-finishing window) — our server logs the same on any window >1 s.

## 10. Cross-cutting

- **sm_86 default-on switches (`nv_defaults.cpp`, exact table read 2026-12-26)**: ADAPT_LAG=2,
  CPU_IQ_ALL_EXACT1, SIDE_MIXER=2, ATTN_DAILY, GR_UP75, GU_SWIGLU (done), QSA_ROWS, B6_MMVQ_ROWS.
  The stack is **+9.6% / +14.6%** on RTX 3060 + A4000 (8/8 pairs, identity gate IDENTICAL); an
  entry only ever ships if drop-one costs speed on some card: ADAPT_LAG (−6.3 on 3060 with LAG),
  CPU_IQ_ALL_EXACT1 (−3.3/−0.6), SIDE_MIXER (−1.2/−2.3), ATTN_DAILY (−1.2/−1.3), GR_UP75
  (−0.9/−1.8), GU_SWIGLU (−0.8/−1.4), QSA_ROWS (−0.5/−1.2), B6_MMVQ_ROWS (0/−1.7).
  ADAPT_NOWAIT was REMOVED from defaults in 0.2.15: it broke verify-window repeatability (7/24 vs
  24/24 identical); its −1% cost is accepted. All are "exact" (parity-preserving); we port each as
  an A/B-gated switch — any that doesn't win a census A/B on our box doesn't ship.
  [spread across V9-3/4/5/6]
- **WDDM event/wait discipline (prefill.cpp full scan, 2026-12-27 — measured in their comments)**:
  under WDDM `cudaEventRecord` ≈ 80 us and a cross-stream `cudaStreamWaitEvent` ≈ 45 us PER
  SUBMISSION (vs ~3/~0 us on Linux); one gather+wait+record per streamed expert ≈ 10 us GPU
  bubble each — 226 ms of their 32K prompt. Rules for every host-orchestrated section we run
  (prompt path above all): batch per GROUP (one gather launch, one wait on the group's last
  copy, one release event covering all group slots via an event-index indirection); sparse
  copied-events (record every Nth, consumer waits the first recorded entry ≥ needed — copy
  stream is in-order) + wait dedupe (same release event ⇒ skip); never per-op timing events —
  dedupe same-phase marks. Their defaults are exactly this; our §6.3/§7.4 wording follows it.
#### 10.1 How Strata implements each sm_86 default switch (implementation detail for our port, code-read 2026-12-26)
We implement ALL of these and enable them by default (same "exact or it does not ship" rule). Mechanics:
- **SIDE_MIXER=2** (`verify.cpp:259-278,1373-1384`; forks 34a35db+b063c13): mode 1 puts the mixer's
  input-only work (GDN gates, QSA indexer) on **branches of the window graph** (side stream `side_`,
  event fork/join via `branch()`); mode 2 additionally branches the GDN gate PROJECTIONS and the QSA
  queries. Outputs bitwise identical; side stream is only created when mode>=1; interacts with
  GRAPH_PRIO (high-priority branch). Our port = graph branch split AFTER row 2.3 windows exist.
- **ATTN_DAILY** (`qsa_decode_attn.cu:862-885`; parity: `qsa_merge_daily_parity`): the fork's decode
  attention on every CUDA card = `attn_chunk_kernel_pre75<M,2,false>` — line-for-line the chunk kernel
  (NC=2, reduce12 score butterflies, cell-major probabilities, four-cell value fold) except `spt` shares
  `sq` storage; bit-identical partials vs the default kernel; `ATTN_PRE75=0` keeps the old one.
- **GR_UP75** (`fused_gr.cu:554-566,1546-1566`; bench `fused_gr_bench`): HC up-projection with the
  latency removed from the warp chain: all 8 rows/warp of w_up pre-loaded before any dot (two batches of
  4 in flight), activations staged to smem once for all 8 rows, the 8 xor-reductions INTERLEAVED
  (independent shuffles per stage instead of 5-deep chains per row), each row's last 8 chunks packed
  4-rows-per-uint4 and their dots shuffled to the owning lane so per-lane sum ORDER is unchanged.
  Bitwise == `gr_up_multi_kernel`; requires LR==320 tail (our model has exactly 320) and runs only for
  T>=3 (the multi-row verify widths). Measured: T3 27.3->24.6us, T4 33.2->28.7, T6 46.6->36.6.
- **GU_SWIGLU** (`iq_kernels.cu:2874-2880,4251-4257`): one launch = gate+up rows (16-lane
  `row_dot_80_sub16`, same NVFP4 tail scale) + SwiGLU + q8_1 quantization: a block owns 32 consecutive
  hidden columns, each sub-warp computes gate row r and up row r, warp k quantizes its 32 entries with
  `q8_1_store`. Bit-identical `hq`; saves the gate/up memory round-trip + one launch/layer. (already
  implemented on our side — keep the parity test name mirrored).
- **QSA_ROWS** (`qsa_select.cu:1067-1075`, docs/QSAROWS.md; bench `qsa_rows_bench`): indexer block-scores
  for NQ<=4 (verify-window rows): the per-lane query slices (4 heads x 4 floats) live in REGISTERS for the
  whole kernel; the four heads' products are reduce-scattered with xor pairing (16,8 then 4,2,1: 6
  shuffles for all four heads) + 3 gathers to lane 0 — vs 20 shuffles + 4x LDS.128 per (block,query) in
  the multi kernel, which is ISSUE-bound (~+20 us per call per window row on 2080Ti+3060). Same adds in
  the same order at the same level => bitwise.
- **B6_MMVQ_ROWS** (`native_mmvq.cu:1225-1233,1383-1385`; bench `b6_mmvq_bench`, table from
  `mmvq_il_parity --emit-table`): exact multi-column layout where each column's ACTIVATION FRAGMENT is
  loaded ONCE per weight block and reused across ROWS rows (the default reloads it per row; K-quant scales
  once per column); thread-to-block mapping kbx=tid/T keeps fragments hot. Mode read at FIRST USE so the
  nv_defaults value is honored; the tuned per-shape rows table (`kIL`) must be GENERATED FOR OUR CARD —
  that generation step is part of row 3.2, not an afterthought.
- **CPU_IQ_ALL_EXACT1** (`cpu/native_expert.cpp:476-499`): on AVX2-only CPUs (flavour avx2, no AVX-512 —
  our box): for a SINGLE-token i-quant expert row pair where the multi-token rule (#152 mt_min) does not
  apply, use `iq256_gu_rows_exact_one` (own AVX2 exact-rows kernel for gu types 16/17/18/21/22 = our
  per-layer types) instead of calling into ggml-cpu; bit-identical to ggml's AVX2 single-token dot, and
  requires our ggml-equivalent also be AVX2-built (flavour guard, #2215). "ALL" = all i-quant gu types,
  "EXACT1" = exact single-token rows.
- Parity mirrors to create in ktest: daily-merge, fused_gr, gu-swiglu, qsa-rows, mmvq-il (table gen),
  cpu exact-one rows — all must be zero-diff, then the drop-one A/B per §22 decides ship/keep on OUR box.

- **Native fused router** (`router_top10.cu`): port + A/B; v8 already measured host→device move as
  neutral for the tiny work — deprioritized, do not spend more there until MoE transport matches.
- **Numerical gates (v7 §19b carried verbatim)**: KL yardstick + top-1/top-20 overlap gates +
  PARITY line; "exact" switches must show zero-diff. Never trust a speed win that moves ids.
- **v7 §16 REJECTED list carried verbatim** — do not re-attempt anything in it (copy-kernel PCIe
  >20%, whole-arena pin, KVA any split, ROUTE_TAIL_SKIP, multi-row KV sharing at decode widths,
  down-only MoE cache, FP32 dense upload, …). v7 §7a.13 N/A list carries too (AVX-512/VNNI,
  PF_FUSED, GDN_TC, MXFP4/NVFP4 = Blackwell-only).
- **Measurement protocol** (this plan is numeric or nothing):
  keep the `perf:` line as the regression line; `fwd: grp ms` names aligned 1:1 to `kPfNames`;
  decode census keeps arrive/work/tiers, `stg`→`direct` rename in V9-3; compare against Strata's
  own lines (`decode expert cache hit rate`, `chunk N tokens`, STRATA_PREFILL_TIMING phase print).
  One test = one of `test_short/test_prefill/test_long` via autopilot; never run the engine directly.

## 11. Execution order, expected effect, acceptance

| # | Phase | Subsystem | Expected (measured basis) | Acceptance gate |
|---|---|---|---|---|
| V9-1 | Prefill MoE streaming (MMQ+overlap+direct, no CPU split) | §6.3 | prefill 18.6→400+ | phase census: copy hidden; §7 parity |
| V9-2 | Chunk auto + pipeline policy | §6.4 | prefill →900 band | chunk scales to V9-1 ceiling |
| V9-3 | Decode experts GPU-first + q8_1 e2e + pcie-direct, kill `stg` | §7.3 | decode 6.9→15–20 | `stage≈0`; §7 parity |
| V9-4 | Per-layer graphs + doorbells (Strata shape, closes P11-D) | §7.4 | decode →25–37 | graph strictly > eager; wall ≈ GPU body |
| V9-5 | Spec: suffix drafter + Controller + verify rows + **conv-state rollback slots** (qwen4exp §4d) | §8 | served ×1.5–2.5 | synthetic acceptance + parity |
| V9-6 | Cache policy: adaptive admission, F10, HC Q8_0 | §7.5 | +2–5 t/s + VRAM | hit-rate log 36–48% |
| V9-7 | Conversation/prefix cache + async checkpoint (OMP TTFT) | §9 | TTFT 0.8–2.5 s cached | cold-run parity, warm-run TTFT |
| V9-8 | **Vision encoder (final, owner 2026-12-26)**: ultrallm-vision helper + engine hooks | §19 | image Q&A works | identical-answer gate vs Strata arms; encode ≤ mtmd; zero text-stream effect |
| V9-X | Parked: MTP/DFlash2, pack format, VMM KV, ngram drafter beyond cap policy, Qwen-Image generation pipeline, speed-projection control vector / ESP (model-level steering, §15 cvec) | — | — | revisit only when a measurement asks |

Rules of execution (unchanged): build via VS2026 (read build.md each time); no lazy allocations —
reserve in `reserve_workspaces()`/`mg_init` only; no new bat files; AP_TO default 180; commit each
verified step (with Progress.md); NEVER revert the perf line; compare against Strata source at EVERY
implementation step — real code beats documentation; no subagents for my own code; if unsure, ask
implementation step — real code beats documentation; no subagents for my own code; if unsure, ask
before critical architecture changes.
**Below-bar rule (owner, 2026-12-27):** when a FULLY completed task misses its row's expected effect, the
reasons are investigated and debugged; NO proceeding to the next row until the gate is met or the owner
explicitly accepts the result "as is".
**Opt-in rule (owner, 2026-12-30 — GLOBAL, every row):** a Strata switch/env/constant is adopted ONLY if
(a) it is ON by default in their shipped build for OUR class (sm_86, one discrete card, MMQ build — verify
the per-switch default in their code, e.g. `nv_defaults.cpp`, `switch_point::enabled`, the prompt-attention
default at `qsa_prompt_attn.cu:2554`), or (b) `strata-iq3_s.json` names it (§14). Pure opt-in switches
(`STRATA_PREFILL_EQUAL`, KV-grow `KV_GROW_INIT`, `STRATA_PREFILL_LM_*` tuning, cross-class `=1` flips, …)
are NOT wired into the engine and get NO FNX_ env knob; where a row names such a rule we port the RULE +
THEIR TEST only, no call site. Temporary FNX_ A/B knobs are allowed only for features that ARE default-on
for our class (auto-chunk, layer-major, prompt-attention TC) during bring-up, and are deleted when the
row's gate passes. Constants belonging to systems we do not have yet (KV-grow) wait with those systems.

## 12. Port status snapshot (for resumption)

BUILT and keep: GGUF loader, pinned arena, expert cache (P11-C), QSA (design+kernels), GDN
(device/chunked paths), HC chains, PLE store, MC verify GEMV (idle until V9-5), dense multi-col
GEMV, HTTP server, service threads, MMQ kernel layer (src/cuda/mmq_port/, probe PASS; q8_1 contract test PASS).
PARTIAL → this plan: prefill MoE pipeline (V9-1/2), decode expert transport (V9-3), graph shape
(V9-4), spec stack (V9-5), cache admission (V9-6).
NOT STARTED: conversation/prefix cache (V9-7), vision encoder (V9-8, final), MTP/DFlash2, VMM KV, HC Q8 (V9-6).
SHELVED by owner verdict: whole-step-graph investment beyond P11-D; P11-H as-is (gated off, commit
kept); any phase not in this file needs owner approval first.

## 13. Appendix — file-level verified notes (every file in docs/strata_files.txt, 2026-12-26)

Header/docstring + flow read for each. These are the facts the phases above cite; keep them here so
implementation never re-guesses.

**Model / formats**
- `third_party/strata-llama/src/models/qwen4exp.cpp` — full contract in §4d. Also: no separate
  output norm (HC head mixer IS the norm); output weight may be duplicated token-embd; PLE table is
  one flat `[head_dim, rows]` gather target sized by head ranges; HC norm gammas pre-converted to
  (1+w); `build_gdn_l2_norm` on q,k only; attention `wq` = [q|gate] interleaved per head.
- `third_party/llama.cpp/conversion/qwen4exp.py` — GGUF conversion source of the metadata (per-layer
  n_ff_exp array etc.); read when our loader meets an unknown key.
- `packs/iq3_s/` — `dense.bin` (pre-repacked dense tensors, pool 1,538,035,200 B, align 64, 1079
  tensors via `index.txt`) + `native_experts.txt` v3 (per-layer types 18/20, 22/42…; absolute GGUF
  offsets; experts are NOT pre-repacked — the engine maps them) + tokenizer. `tools/iq_pack.py` builds
  packs. We stay GGUF-direct (v9-X).
- `prefill/mmq_kq_loader.cpp` — K-quant MMQ prompt kernels live in an optional side-library
  (`strata_kq` from `mmq_kq_lib.cu`), loaded once, version-checked; without it → FP16 prompt path
  with one log line. Our analog: mmq_port is compiled in, keep it mandatory (no fallback silently).
- `prefill/moe_mmq.cu` — llama.cpp MMQ compiled from the pinned ggml; Gyro trellis types (ids
  144–146) handled natively (128 weights / 34,26,30 B blocks).
- `prefill/moe_fused_iq.cu` (#136) — the i-quant prompt path: activations int8 blocks of 32
  (x = d_x·a, layout per 64 values = 64 codes + {d0,d1} + 8 unused = 80 B, same size as the Q2_0
  path); weights dequantized to int8 codebook values in-register; `sum w·x = d_w·d_x·Σ q·a` with
  |Σ| < 2^22 → exact int32→float via mma from C=0x4B400000 (magic 1.5·2^23); mma.sync m16n8k32
  (m16n8k16 for per-16-scale formats); load stage: 16-bit loads of 2-byte-aligned blocks, 1 stage
  ahead in regs + 2 in L2, cp.async 4 deep for activations, codebooks in smem (≤8 KB); epilogues
  shared with moe_fused.cu (SwiGLU, H→int8 per 32, down→rows). NOTE: this is their i-quant
  *dequant-into-mma* alternative to MMQ; our V9-1 MMQ port already covers the 6 model formats
  (probe-PASS) — moe_fused_iq stays as a later kernel-fidelity candidate (v9-X).
- Geometry constants (`expert_source.hpp`): H=2560, FF=640, native cache BLOB=1,382,400 B per
  expert (gate|up|down contiguous, blob layout = the unit the cache copies).

**Loading / memory**
- `artifact/gguf_reader.cpp` — mmap, no ggml dep, multi-shard, arch guard `qwen4exp`, Python-parity
  `--check` mode. `weights.cpp` = dense-weight loader (header carries the engine-vs-pack naming);
  `native_dense.cpp`: one cudaMalloc per projection is FORBIDDEN — driver backs requests with 2 MiB
  granules (measured 5060: 300×6.73 MiB asked 2019 MiB, cost 2400) → pack buffers to granules.
- `core/load_main.cpp` — arena load targets ≤60 s cold / ≤10 s warm for 33.97 GB; 8 threads, 16 MB
  chunks, per-layer checksum; sizes are flags to allow projection. `pinned.cu` — 64-bit file I/O on
  Windows (42.9 GB > 2^31); sliced pin-by-need ranges (3 per expert).
- `core/vmm.cpp` + `core/expert_cache.cpp` — VRAM via CUDA VMM (2 MiB granules): the **chunk auto
  rule and the KV-grow both ride on lending** — one address range, physical pages moved between the
  prefill pipeline, the expert cache and the KV arena without invalidating graphs or pointers.
- `core/expert_cache.cpp` header (key numbers): CPU pool = **663.6 MB/token ÷ ~40 GB/s = 16.2 ms of
  a ~53 ms token, pipeline hides only 1.055 of 19.035 ms** (why the cache exists); h=0.6447 at
  4,105 slots (leave-one-out; 0.6573 was in-sample); h_layer = 0.0456 → all-resident layers are
  rare, three-way split is mandatory; slot table = int32 index or -1; profile learned during run
  (`--expert-profile`, written between requests / at QUIT), `--expert-cache auto` sizes slots.
- `core/native_head.cpp` / `native_ple_postops` / PLE gguf — PLE table via DirectIO + row LRU
  (v7 #14, ours built). `platform/memory.cpp` — resident pin budget + NUMA placement of the
  complement arena (first-touch per slice).

**Decode engine**
- `core/session.hpp/.cpp` — one token, 48 layers; TWO graphs per layer split at the router (§7.4);
  doorbell = pinned struct, ring-kernel + host volatile probe, x86 pause spin (`cpu_relax`);
  per-token staging must be refreshed before each replay (fixed baked addresses); GDN scratch shared
  across 36 layers, QSA scratch across 12 (never concurrent); `parts` buffer baked into post-graph.
- `program/generate.cpp` — the token pipeline: `embed_row → 48 layer-graph pairs (pool behind the
  doorbell) → lm_head(R) → sample → embed_row(next)`; prompts arrive as IDS (tokenization is the
  serve layer's job); `--prompt-cache 6` checkpoints (~118 MB each), `--prefill auto` = §6.4 rule;
  learned-profile persistence; batch slots (`--batch N`, per-sequence state, OOM message names it).
- `core/layer.cpp` — GDN layer composition; the four traps + three dense-activation formats (§4d).
- `core/verify.cpp` — verify window internals: batched rows (`batch_slots`, `attn_rows`,
  `fuse_rows` #143), `HostGraphLaunch` (graph may launch from a helper thread so the main thread
  services doorbells), reject handling, spec telemetry.

**Prefill pipeline**
- `prefill/prefill.cpp` — 26-phase census (§6.1); group bounded by cap → sub-ranges with per-range
  bounds tables (`STRATA_PF_GROUP_CAP/SCRATCH`); gather-ahead default; `STRATA_MMQ_DIRECT` =
  in-place read of resident slots via pointer-table MMQ (guard tables per whole group → why the
  cap exists); KV/QSA staging inside the chunk loop (kPfKvStage); PLE phase per chunk.
- `prefill/gemm.cu` / `kernels.cu` — prompt GEMMs + elementwise/rope/mask/KV kernels; HIP shims
  noted there (irrelevant for us).

**CPU pool**
- `kernels/cpu/pool.cpp` + `quant/x86` + `quant/` registry — portable ISA dispatch (avx2 path for
  Zen3), `cpu_oracle_q8_0` q8_1 activation contract with the GPU (clauses in `expert_source.hpp`:
  same pinned buffer each layer, no pointer-keyed cache; pool does NOT apply router weights —
  `moe_combine` does on GPU; geometry fixed by artifact). `CPU_IQ_ALL_EXACT1` = exact int8 path.

**Serve layer (python `serve/`)** — our ultrallm.exe has no python; the v9-7 deliverables:
- `serve/server.py` (10.5k ln) — OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` +
  `/v1/models /health /props /metrics(Prometheus names)`; one sequence FIFO; prompt > ctx → 400,
  never truncate; max-tokens auto-fit to room left (CTX_SLACK); engine over stdin/stdout
  (`BGEN/BGENI/GENI/STOP/QUIT`), one resident process, ids both sides.
- Conversation cache policy (server flags in generate.cpp §1057-1096): park N checkpoints
  (root + `prompt_cache_tail` + `prompt_cache_spread` + first-turn-boundary checkpoint = v7 §10),
  `conversation-cache-mib` auto from free RAM (≤8192), slots ≤4, park only ≥N tokens and only if
  advanced ≥`park_gain` past the copy it replaces; `STRATA_PARK_ASYNC` + checkpoint pool
  (`STRATA_CKPT_POOL`, ready checkpoints ~118 MB each) + RAM floor (`--memory-limit-mib 2560`).
- Extras: `--batch N` serving slots; `lifeline/keepawake/winjob` (process-tree safety);
  `telemetry.py` (1 Hz sampling → their monitor); `cache_drop.py` (return page cache on stop);
  `mcp.py` (MCP tools only for requests that ask); images via `strata-vision` embeddings (GENI).

**Adaptation / misc**
- `core/adapt_*` — ADAPT_FETCH/ADAPT_LAG/evict-now (§7.5); io_window_tick + `warm_scored` (prefetch
  of likely-next-window experts ahead, §1151) — candidate for V9-6.
- `src/ngram` + `kernels/ngram.cpp` — drafter from PLE n-gram state; `toolformat.py` (chat-template
  tool spelling); `plan/plan_main.cpp` = the sizing planner tool (chunk/cache feasibility queries —
  same math our V9-2 budget rule needs).

## 14. Settings baseline — `strata-iq3_s.json` decoded (each value = our default)

Every flag/env in `G:/AI/Text/Apps/Strata/strata-iq3_s.json`, with its verified code effect. This is
the configuration that produced the 922–934 t/s prefill / 30–37 t/s decode bars in §3. Adopting it is
a phase-zero task that runs inside V9-1/V9-3 (the values that matter are the MoE/KV/cache ones).

### Model & assets
- `--native <GGUF>` — native model path (all native kernels, required by prefill/cache/verify);
  `gguf_split_paths()` finds the 2nd shard automatically (generate.cpp:4793).
- `--pack packs/iq3_s` — dense.bin pre-repacked dense tensors + `native_experts.txt` expert index
  (per-layer quant types + GGUF offsets). **We stay GGUF-direct** (no pack); only the expert index
  info matters and our loader already reads GGUF metadata.
- `--ple-gguf shard2.gguf` — PLE n-gram table lives in the 2nd shard; DirectIO + row LRU (our PLE
  store already equivalent).
- `--expert-profile data/expert-profile.bin` — pre-load the static residency table (learned profile,
  `make_profile.py` format) so the cache starts hot; `--expert-profile-save` (serve) rewrites it
  between requests/at QUIT. We already load STRP profiles (P11-C) — keep, and start from ours.
- `--control-vector-scaled FILE:1.0` + `--control-vector-layer-range 4 44` + `--cvec-mode project`
  + `--cvec-dir per-layer` — experimental **speed-projection**: after each layer's FFN write
  `h -= s_l(h·v_l)v_l` per residual stream (unit v from GGUF `direction.<l>`, layers 4..44).
  Flag off → bit-identical (device switch, same graphs). NOT default for us (no direction file);
  note only — it changes content, not engine speed.

### MoE cache & transport (the speed core)
- `--expert-cache auto` — VMM slot tier sized to free VRAM (§13 expert_cache numbers: ~4,105 slots
  fit on their box; ours will be smaller on 8 GB). Gate: our log prints chosen slot count.
- `--pcie-frac 0.35` — hand-pinned link share (their PcieAuto would compute
  `25/(25+k·R)`; they clamp with `--pcie-frac`; 0.35 here matches what PcieAuto tuned for our box
  before). V9-3 ports `pcie_share_rule.hpp` and keeps a manual override knob.
- env `STRATA_ADAPT_FETCH=2` — adaptive admission rule (route ≥1.00 and >0.50 over least-routed
  window-miss). Their hit-rate driver (0.50→0.72).
- `--adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97` — adapt every window, ≤160 swaps/window,
  usage decay 0.97 (default 0.7 — they run slow-decay because our profile is hot). Matches their
  Figure-3 settings; our default must be exactly these when V9-6 lands.
- env `STRATA_RESIDENT_HEADROOM_GIB=2.5` — RAM-copy sizing: resident complement = as much of the
  expert set as fits with 2.5 GiB free-RAM headroom (defaults 8/4 GiB otherwise — 2.5 uses more RAM
  and gets more of the 50 GB pinned). On our 64 GB box: keep 2.5.
- env `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_ROUTE_PRIOR=0`, `STRATA_KVA=0` — the three accuracy
  shortcuts kept OFF (v7 §16 hard-rejects confirmed in their own config).
- env `STRATA_PREFILL_CPU_SHARE=0` — prefill CPU-tier split OFF even for small chunks (their default
  auto hands <1024-token chunks to the CPU pool for −20..−35%; they force 0 — with 1765–2035-token
  chunks it's off anyway, and `=0` pins bit-stable prefill bytes). V9-1 item 5 matches this exactly.

### KV / attention
- `--kv int8` — KV = int8 codes + fp16 scale per 64 (half of fp16, their shipped product setting).
  Ours: Q8 KV built — keep.
- `--kv-resident 4096` — KV streaming: only 4096 cells (=floor `qsa_kv_resident_min` 20480, raised
  to page multiple in the walk at generate.cpp:7084) resident per QSA layer; full K/V in pinned RAM;
  freed VRAM → expert slots. **This is the VRAM lever that buys their cache size.** V9-3/V9-6 task:
  same residency floor + slot count re-derived from freed KV VRAM.
- `--max-context 200704` — KV/state capacity (≈ their VRAM+KV-stream budget at int8; our 262K
  preset differs — keep ours, this number is *their* budget, not a magic constant).

### Prefill
- `--prefill auto` — chunk = largest the expert cache can lend (§6.4 rule; yields 1765–2035 here).
  V9-2 adopts the rule verbatim.
- env `STRATA_PF_GROUP_SCRATCH=1` — MMQ group-scratch bounded pipeline (GU/H/Hq bounded; groups run
  as sub-ranges). V9-1 item 2 = exactly this.
- env `STRATA_PF_HC_REGION=1` — HC read scratch (xn16/lo/lo16/gated + BF16 low halves) taken inside
  the borrowed region, not top of VRAM (prefill VRAM borrowing, v7 7a.11). Mirror in our prefill.

### Decode / speculation
- `--spec 4` — spec controller max window 4 (suffix/lookup drafter + MTP path exists; base-speed
  §3 bar was run WITHOUT it; with it the served rate is the AGENTS goal 45+).
- `--spec-min-p 0.50` — verify window extends while draft per-token prob ≥ 0.50
  (`window_rule.cpp` loop `while (T < cap && dprob[T-1] >= spec_min_p) ++T`). Port with V9-5.
- `--short-read 0` — read ≤N fresh tokens via decode windows instead of prefill path (default 64);
  0 = OFF here. Keep OFF (short reads via prefill are correct-by-construction).
- `draft_vocab "en"` — draft-vocab shortlist (v7 7c.3, −160 MB); applies to MTP/DFlash2 drafters
  (V9-X).

### Serve / process
- `--serve` protocol = stdin BGEN/GENI/STOP/QUIT; `port 8080`, `gpu 0`, `idle_unload_s 0` (never
  unload), `fit_max_tokens true` (max_tokens clamped to context room, prompt-too-long = 400),
  sampling defaults (temp 1.0, top_p 0.95, top_k 20, min_p 0). Our ultrallm.exe already serves;
  fit_max_tokens + sampling defaults = V9-7 checklist items.
- env `STRATA_HC_Q8=1` — HC projections run as **Q8_0 bytes** (from the GGUF's own Q8_0 or a Q8_0
  copy made at load for bf16 packs) for the verify/decode reads (native_dense.cpp:46) → VRAM +
  bandwidth (v7 7a.4 +593 MB VRAM). V9-6 adopts: first check whether our GSQ-RCO GGUF carries Q8_0
  HC tensors (Strata's does); then make our HC path consume them directly.

**Defaults policy:** V9-1 inherits {PF_GROUP_SCRATCH on, PREFILL_CPU_SHARE off, prefill auto};
V9-3 inherits {pcie rule + 0.35 floor, kv-resident floor 20480-pages, HC Q8, RESIDENT_HEADROOM 2.5};
V9-5 inherits {spec 4, spec-min-p 0.50}; V9-6 inherits {ADAPT_FETCH=2, adapt every/160/0.97}.
Nothing else in the json changes engine speed for us; `--control-vector-*` stays off (no file).

**Opt-in rule (owner, 2026-12-30 — global, see §11 footer):** adopt a Strata switch ONLY if it is
default-ON in their shipped build for our class (sm_86 single-card MMQ) or named in this json. Opt-in
switches (`STRATA_PREFILL_EQUAL`, KV-grow `KV_GROW_INIT`, `STRATA_PREFILL_LM_*` tuning knobs, …) are
portable as rule+test only where a row names them — never wired, never given an FNX_ env. Default-on
for our class and therefore adopted: `switch_point` (cc 8.6), stream floor 1024, prompt-attention IMMA v3
(sm_80+ since 0.2.7), `PF_GROUP_SCRATCH`, `PF_HC_REGION`, `PREFILL_CPU_SHARE=0`, layer-major walk
(small-card rule, §24.1). Temporary FNX_ A/B knobs only for those, deleted at the row's gate.

## 15. CUDA kernel inventory (`src/kernels/cuda`, 55 files) — important ones only

Read 2026-12-26. Sizes: iq_kernels 403 KB, qsa_select 216, native_mmvq 202, fused_gr 201,
qsa_prompt_attn 138, verify_kernels 96, s2_expert_grouped 78, sampler 78, qsa_decode_attn 72,
i8_expert.cuh 72, dflash2 62, qsa 44, s_gemv 41; the rest < 31 KB each. `native_*` = ports/adaptations
of the pinned llama.cpp (3cf03257) kernels for the native path; the rest are Strata-original.

### Tier 1 — must port or mirror (they ARE the speed)
- **iq_kernels.cu** — the whole quant-op stack for GGUF types incl. IQ2/IQ3/IQ4 families + Q/K-quants,
  activations = q8_1 (llama.cpp CUDA contract). Contains: `vec_dot`/dequant transcribed from ggml;
  `iq_mmvq` multi-column GEMV (decodes each weight block ONCE, applies to all columns);
  **`native_expert_grouped`** — the prompt-path grouped expert GEMM: per-group block rows from
  `grp_ptr/grp_start`, `gemm_iq_f16_grouped` WMMA f16 form, EXPDEC (shared-staged q8_1 activations),
  GROUPED_V1 A/B form, parity harness `native_grouped_parity`. V9-1 = mirror this structure (our WMMA
  probe 8fe0684e08 already passes). `native_expert_scratch_bytes` sizes its scratch.
- **s2_expert_grouped.cu** — R4 grouped GPU expert on Q2_0/S2 planes: pure `__dp4a` over int, ZERO
  dequant in the inner loop, one float fma per 32-element chunk (scales outside). Same arithmetic as
  the CPU expert (`sum c*xhat - sum xhat` trick). Read for the batching algebra even though our
  GGUF is IQ3_S.
- **qsa_prompt_attn.cu/.hpp** — prefill QSA attention on tensor cores: one block per (query, KV head)
  walks its selected cells in 32-cell chunks with online softmax, NO split-K scratch, NO merge
  kernel; q·k and p·v as m16n8 FP16 MMAs over the 12 query heads per KV head (int8 codes exact in
  fp16, per-64 scales applied in fp32). Their measurement: the old decode-kernel-per-query path was
  21% of a 32K prompt (5.6 s of 26 s) at ~150 GB/s / 3.4 TFLOP/s issue-limited. This is our
  biggest single prefill-attention win; V9-1/V9-2 acceptance item.
- **qsa_select.cu/.hpp** — prefill indexer: one warp per (query, block) FP32 block scores + 4-pass
  **radix select** over block ids (replaces 32 bit-serial topk passes; 0.1-0.2 ms/query at 32K ->
  gone). `qsa.cu` companion: `topk_512` threshold search by 32-pass binary lifting = EXACT ggml
  top-k with ascending-index ties, no sort, no scratch — the exact-selection invariant for token
  parity; `kTopkMaxCells` bounds it.
- **qsa_decode_attn.cu/.hpp** — decode attention, split-K over the KV POOLS through the page table
  (no gather copy), grid (chunks × kv-head), one chunk read serves all 12 query heads of the KV
  head, log-sum-exp merge kernel. The decode-attention shape we mirror for V9-3.
- **kv_q8.cu / kv_q4.cu / kv_stream.cu** — KV write/read kernels: one block per 64-value group,
  MULTI form (STRATA_LFUSE) writes K+V for several tokens in ONE launch (per-token planes);
  q4_0 KV with 256-wide Walsh-Hadamard rotation (warp FWHT, deterministic group-max — tie rule
  matters: all lanes must agree on the scale); `kv_stream` = block-granularity pinned→VRAM copies
  (16 B/thread, block prefix-sum for sizes). V9-3/V9-6: multi-token KV writes + the streaming copy
  kernel for the kv-resident tier.
- **router_top10.cu + native_router.cu** — on-device softmax/top-k/renorm, stable argsort semantics
  (ties by index ascending; weights gathered from the full-512 softmax, not the top-k).
  native_router = ggml topk-moe port for the graph path. V9-3: our router must be this (graph-
  capturable, no host round-trip).
- **verify_kernels.cu** — the rule that makes spec safe: EVERY kernel in it is the per-token
  arithmetic of the decode original transcribed with the same operation order, so **a verify window
  reproduces plain decode bit for bit** (multi-token GDN/elementwise variants). V9-5 must follow
  the same rule: window kernels ≡ single-token kernels bitwise.
- **native_mmvq.cu + q8_1_il.cuh** — all-GGUF-type multi-column quantized GEMV, ncols 1..8, one
  launch per weight for a whole verify window; weight block decoded once per column-set; interleaved
  q8_1 activation copies for the dot products. This is how they make a T=4 window cost ~1 GEMV per
  projection, not 4. V9-5 core + helps batched decode generally. (`--use_fast_math` contract.)

### Tier 2 — needed at the stated phase
- **fused_gr.cu / gr.cu / native_gr_norm.cu / native_gr_postops.cu** — HC/gated-residual:
  norm = block per residual stream, down/gate = ONE WARP PER ROW striding K (the coalescing fix:
  262 ms/token -> 8.9); fused_gr folds the HC-read gate into the GEMV epilogue (single kernel);
  GR multi-token latency-hidden variants; dsv4-hc scale/unary ports. Mirror for V9-4 graph + our
  HC host-side elimination.
- **gdn.cu / fused_gdn.cu / native_gdn.cu / native_gdn_preprocess.cu** — GDN: state = one thread
  per (head, column) LINE, recurrence needs NO barrier (column-local); heads-per-block is a
  latency-hiding knob (was set wrong, documented); fused_gdn = whole-step fused kernel with
  multi-token windows + SiLU-vs-sigmoid compile flag (Qwen3.6 gate is SiLU); native_gdn keeps
  state rows in registers per warp. V9-4/V9-5: our graph GDN must use the window form.
- **ple.cu / native_ple_postops.cu** — PLE GPU half; note the parity detail: ggml rms_norm sums
  `(double)(x*x)` of f32-rounded products — copy exactly if we touch it.
- **quantize_act.cu + s2_gemv_q8.cu** — the activation contract: ggml converts the ACTIVATION to the
  weight's vec_dot_type before any dot (Q2_0 -> Q8_0). Skipping it = 0.9498% relative mismatch
  BETWEEN CPU and GPU experts of the SAME token (not a tolerance issue). Any CPU/GPU mix we run
  must quantize activations identically — V9-1/V9-3 acceptance check.
- **sampler.cu** — chain order IS the content: penalties -> top_k -> top_p -> min_p -> temperature
  (llama.cpp order; they fixed their own wrong order in issue #53). V9-7 parity checklist item.
- **shared_expert.cu** — shared expert + scalar sigmoid gate transcription (SiLU on GATE, not up —
  documented gotcha).
- **dflash2.cu** — DFlash2 drafter kernels (V9-X when the drafter lands).
- **native_flash_attn.cu / native_qsa*.cu split** — prompt-attention + QSA scoring/select as separate
  graph-safe kernels; mirror the split shape in V9-1 prefill attention.
- **elementwise.cu / rope.cu / native_rope.cu / bf16_gemv.cu / dequant_bf16.cu** — glue:
  bf16_gemv = warp-per-row coalesced GEMV (same shape fix as gr); NEOX/IMRoPE ports; dequant
  tables for the bf16 pack path.
- **cvec.cu** — control-vector steering on the residual (`cvec_apply` in layer.cpp/verify.cpp per covered layer).
  Their reference run (Appendix A) uses it with the published "speed projection" control-vector GGUF
  (`--control-vector-s ...:1.0 --cvec-dir per-layer --control-vector-scaled ...:1.0`, layers 4..44, bench
  2026-09-27-esp) — model-level steering, changes OUTPUT text (shorter/faster answers), NOT architecture.
  → parked V9-X with a quality gate if ever wanted.

### sm_86 shipped-default perf table (`core/nv_defaults.cpp`, found in final src sweep 2026-12-26)
Their engine ON BY DEFAULT for cc 8.6 (our GPU), each switch kept because a drop-one A/B on RTX 3060+A4000
lost speed (8 pairs; stack +9.6% A4000 / +14.6% RTX 3060, identity gate IDENTICAL). Free measured
optimization set for our exact GPU — port alongside the named phases:
- `STRATA_ADAPT_LAG=2` — a swapped-in expert gets 2 windows before use (determinism: 24/24 identical runs vs
  24/24 without lag). → V9-6 cache policy must copy the lag semantics (ADAPT_NOWAIT deliberately NOT default).
- `STRATA_CPU_IQ_ALL_EXACT1=1` — CPU IQ expert kernels "all exact-1" variant (`kernels/cpu/native_expert.cpp`)
  → V9-3 CPU-side expert path parity (AVX2 boxes: their E5-box run gained +15% total with these).
- `STRATA_SIDE_MIXER=2` (A4000 -1.2, 3060 -2.3) — expert-combine side mixer stage → V9-3.
- `STRATA_ATTN_DAILY=1` — merged QSA decode attention (`qsa_decode_attn.cu:499`, parity `qsa_merge_daily_parity.cpp`)
  → V9-4 attention graph shape.
- `STRATA_GR_UP75=1` — GR GEMV variant (`gr_*` family) → V9-4 (same family as §15 Tier-2 gr notes).
- `STRATA_GU_SWIGLU=1` — `native_gu_multi_kernel` folds gate+up rows + SwiGLU + q8_1 ACTIVATION quantization
  into ONE kernel (`iq_kernels.cu:2874`) — exactly our q8_1 activation contract, fused → V9-1/V9-3.
- `STRATA_QSA_ROWS=1` — register-resident QSA block scoring (doc §21) → QSA decode, V9-4/5.
- `STRATA_B6_MMVQ_ROWS=1` — verify-window dense GEMV multi-row mode; measure our card with
  `kernels/b6_mmvq_bench.cpp` + `mmvq_il_parity --emit-table` (method in §21 MMVQ_IL_TABLE) → V9-5.
`STRATA_SM86_PERF=0` returns stock; a switch the user sets is kept. Also new: `defaults_026.hpp` names the
whole historical default stack by version — our §14 already copies the values; keep the switch names for A/B.
### Explicit negative results / do-NOT copy (their own findings)
- **s2_gemv_fast.cu**: "named FAST, is NOT faster" — its two own levers were negative/neutral; instruction-count
  reductions beyond load-amortisation did nothing. Don't adopt.
- **s2_gemv_quads.cu**: instruction-issue diagnosis chain (66 G weights/s ~ 7.2 inst/cycle vs the
  4/cycle issue ceiling). The positive result is recorded in s2_gemv_fast's header: L5's LOAD
  AMORTISATION took S2 GEMV 10.5 -> 86.2 G weights/s — copy that principle into our GEMVs.
- **s_gemv.cu**: `__constant__` for the non-linear IQ4 codebook cost **2.12x** (constant memory is
  only fast when all lanes read the same address). Keep codebooks in registers/L1-friendly loads.
- **i8_expert.cuh** (dp4a tile path) and **q8_sm60.cuh**: for cards WITHOUT usable tensor cores
  (Pascal/RDNA2). Our WMMA path is the right one — skip.
- **qsa_pattn.cu**: bit-exact sm_6x fallback for prompt attention — unnecessary once we have the
  tensor-core path.
- **route_prior.cu / native_qsa* variants of topk**: cache-conditioned routing changes output —
  already rejected (v7 §16); they keep it off too.
- **gr.cu original sin**: launching `<<<1,256>>>` to fit scratch in shared memory = 1 SM of 48 =
  262 ms/token. Never size a grid by "what fits"; size by parallelism, shrink the per-thread data.

## 16. Mechanism map — prefill orchestrator, driver, spec engine, n-gram reader, quant layer
(read 2026-12-26, `src/prefill`, `src/program`, `src/quant`, `src/spec`, `src/ngram` + their `include/strata/*` headers)

### 16.1 Prefill (`src/prefill` 1.9 MB + `include/strata/prefill`) — the chunk machine
Contract (prefill.hpp): positions [pos0, pos0+n) run through ALL layers in chunks, leaving session state (GDN
recurrence/conv, QSA KV+indexer, PLE history) exactly where per-token decode would have left it. Needs `--native`.

**Two walks, one threshold** (prefill.cpp `stream_all_min()`):
- STAGED (below the floor): only the experts the chunk ROUTES to are staged (small ring, group-bounded refill);
- STREAMED (floor and up): EVERY non-resident expert of EVERY layer goes through a big ring in layer order,
  so the copy engine works THROUGH the attention halves instead of waiting for the layer's routing
  (at ≥1,024 tokens nearly all experts route anyway). Floor 1,024 since 0.1.30 (measured: 1.5K 621→785,
  2K 727→934 tok/s, same output); STRATA_PREFILL_STREAM_MIN for A/B.
- **switch_point_rule.hpp: ON BY DEFAULT for our exact card class** (CUDA, one NVIDIA PCIe discrete card,
  cc 8.6): the floor is estimated from the card's non-resident-expert share by cost model
  `P(T)=c_p*X+a_p*T` instead of fixed 1024. V9-2 ports this decision rule.
- equal_cut_rule: a segment > chunk is cut into `ceil(tokens/chunk)` chunks of EQUAL size (a sub-floor
  remainder otherwise pays a near-full staged pass; 0.93 at 20-32K tokens).
- loan_rules: the slot loan is sized from the SAME walk as the request (grid-rounding mismatch once cost
  +478 streamed experts = 275 ms/1000 tokens). fit_out_rule: the auto-chunk scan prices real layouts
  (tail 0 under equal cut), which RAISES the auto chunk. prefill_plan: prices against the HOST too — if
  the file set (experts in neither VRAM nor RAM copy) exceeds the OS page cache, every chunk re-reads it
  (measured 28-45 GB for one 29K prompt vs 0.9-1.4 GB at a smaller chunk): chunk size is RAM-capped.

**Expert engines** (per layer, at runtime): MMQ (llama.cpp int8 TC path) | **moe_fused_iq.cu = the native GGUF
IQ-family fused int8 TC path** (sm_80+, STRATA_PF_FUSED=1, default-on in CUDA builds per staged_group_rule):
GPU-side grouping, per-expert POINTERS into cache/ring slots (NO gather), one launch per expert-batch: gate/up
with SwiGLU + int8-of-H folded into the epilogue, then down; i-quant blocks decode to int8 in shared memory
(codebook+sign lookups once per tile); the int32→float exact trick: mma starts at C=0x4B400000, result minus
1.5·2^23 (|sum| < 2^22 — no rounding, one float add). Covers IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS gate/up; Q2_0/IQ4_NL
down. = V9-1 target, structure confirmed. | FP16 dequant path = last resort, and stream_floor_rule/
staged_fo_rule exist precisely to keep chunks away from it.

**Copy/overlap machinery** (all on the copy stream): routed_stream: drop ring entries NO token of the chunk
routes to (measured 47% of streamed copies unused at 1,045 tokens!), issuer keeps ≤ depth copies queued.
copy_events: one completion event per copy is default; N-th-only rule exists because **under WDDM every
cudaEventRecord is a submission (~80 µs)** — timer_marks has the same rule for timing marks: two marks in one
phase are one too many. (Our box is Windows — adopt both disciplines in V9-1: sparse events, sparse timing marks.)
PLE_COMPACT/PLE_COPY_STREAM: PLE rows go up as raw IQ4_NL and dequantize on device (7× less PCIe) on their own
stream (4.7 MB = 2.9 ms idle otherwise). kva (late-layer state-only approximation): off for us (v7 §16).
GDN prefill: kernels.cu walks the chunk token-by-token inside one kernel; **gdn_chunk.cu** = FlashQLA-style
chunked recurrence (cumsum → kkt → fwd, 64-token chunks, dense matmuls replace the serial chain, triangular
solve; written FP32, TC later) — sm_70-origin; worth a ktrial for our sm_86 GDN prefill.
BF16X2 (two bf16 images ≈16 mantissa bits) + FP16 saturation guard (no inf→NaN via down-proj).

### 16.2 Driver (`src/program/generate.cpp` 1.64 MB monolith + include/program)
Composition line: `embed_row -> 48 captured layer graphs (CPU experts behind a doorbell) -> lm_head -> sample`.
The prompt is IDS in, no tokenizer inside. Everything else is policy:
- **Conversation cache** (generate.cpp:2428 + conv_cache.hpp): checkpoints of running state (GDN/PLE/indexer
  tails) form a PREFIX CHAIN (only prefixes of the current prompt survive — one KV branch at a time) = a radix
  cache; slot-budget eviction policy in conv_cache.hpp; reply_branch.hpp detects the OpenAI re-send shape
  (same turn opened again → park live branch, resume from the turn checkpoint). THIS is our V9-7 design.
- **VRAM-short walk** (split_walk.hpp): mildest-first spill steps (trim stage weights → smaller slot loan →
  prompt buffers → output head to pinned host → shrink KV window) — same ladder we need for the 262K plan;
  stage_reserve.hpp: reserve = base + a per-graph WINDOW term (verify graphs captured on first use OOM'd a
  card by 42 MB); split_ring: the ring size must be chosen BEFORE bytes_needed sizes the loans (ordering bug,
  kept as a rule).
- **Batch** (batch_read/batch_groups): prompt reads stop at chunk multiples to interleave decode windows;
  pipelined slot groups across stages; pipe_probe/par_counters = zero-cost-off pipeline accounting.
- Watchdog prints module list + thread stack dumps on a stall (Windows) — copy for our hangs.
- PcieAuto (§14), GatedDraftLimit (draft gating), NibbleCache (4-bit lossless transcode of IQ2_S/IQ3_* gate/up
  slots — GP100-only, NOT for us), adaptive_range/adapt_decay (adaptive-tier batched copy bookkeeping),
  gpu_report (names the processes holding VRAM when a start allocation fails — cheap win for ultrallm.exe).

### 16.3 Spec engine (`src/spec`) — pure decision logic, portable without CUDA
- controller.hpp: each round maximize E[committed tokens]/T over {none, suffix≤proposal, MTP≤K_MAX}; keep k=0
  unless +5% min_gain. Acceptance = per-position EMA (MTP) / per-match-length-bucket EMA (lookup). Cost model
  = MEASURED numbers: dense per-token ratio from MMVQ multi-column benches, distinct experts per window from
  the routing trace, CPU extra-token cost — all dated bench files in docs.
- draft_policy: lookup window only if its best E/cost (E(k)=1+q+…+q^k by match bucket) beats MTP's measured
  E/cost by a margin; window costs are EMA'd measured round times with a prior for unseen sizes.
- suffix_drafter: trigram open-addressing index of prompt+accepted output, WAYS most-recent ends, ~20 B/token
  bounded, O(1) append; extend-back up to max_match, longest wins, min_match gate. NO weights, no GPU —
  we can port this whole file class early; it is what makes coding-style repeats (edits/refactors) fast.
- window_rule: per-round rule switches by ACTIVE source; DF2_LOOKUP_SKIP: with a long suffix match, skip the
  DFlash2 draft round entirely (its first-token test would be thrown away; saves 1.2-2.4 ms) and defer the
  draft. draft_source: extra sources (e.g. retrieval) append to the SAME window; longest match wins.
- draft_vocab: a DFlash2-alone start REQUIRES the draft-vocab subset (whole head = +0.7 ms/round; missing file
  = start error). spec_start.hpp: "position 0" vs "-1 = off" confusion — an off-by-one story worth remembering
  when we wire our loop entry.
V9-5 = port controller + draft_policy + suffix_drafter as host-side pure logic + verify-window windows
(costs from OUR measured (k+1)-token round times).

### 16.4 N-gram / PLE read (`src/ngram/ple_reader.cpp`)
320,001,536 rows NEVER resident; every row = unbuffered 4 KiB DirectFile read. (OUR table = the Q8/FP8-E4M3
160 B/row form, 51.2 GB — owner replaced the IQ4_NL 90 B/26.8 GiB one, see §18.)
Split API is the mechanism: `Ticket t = issue(rows, out)` as soon as the token id is known → embedding+layer0
runs → `collect(t)` before layer 1. A token needs 16 rows on 16 pages — hiding window = embed+layer0. Prefill:
issue ALL 16×N rows of the NEXT chunk while the current chunk computes (pages deduped, sorted, max-inflight
cap). Optional bounded row cache (clock eviction): 95 MB cache served ~82% at frozen corpus; 20-34% recurrence
inside one long prompt. Our PLE store must keep this issue/collect shape and the sorted-deduped batch reads.

### 16.5 Quant layer (`src/quant`) — the arithmetic-contract discipline
Own CPU quant stack: `Arith` (whose bits: ggml-cpu's AVX/AVX2/Generic flavours differ in accumulation order and
in ROUNDING — Q8_0/Q8_1 tie rounding: NEAREST on AVX vs HALF-AWAY in generic `_ref`) is a first-class type,
separate from `Isa` (what the CPU can run). A kernel must give its contract's bits whatever lane width it runs
in. selfcheck = power-of-two-scale synthetic rows so every contract op is EXACT (catches wrong lane/shuffle/
table); the ORDER is oracle-checked against ggml-cpu per flavour; float contraction (FMA fusing) is pinned in
the build flags (STRATA_NOFUSE). Our CPU expert + activation-quant path needs the same discipline: pick ONE
flavour, verify kernels against a scalar reference with exact-input rows, and never let MSVC contraction change
tokens silently.

### 16.6 Concrete additions to phases from this scan (no phase changes)
- V9-1: sparse-events rule for WDDM (copy_events/timer_marks discipline); GPU-side grouping + in-place expert
  pointers (no gather) in our prefill MoE; exact int32→float mma trick where we use s8 mma.
- V9-2: switch_point_rule floor estimation (our cc = 8.6 PCIe class = their default-on), equal_cut,
  loan==walk sizing, host page-cache pricing of the chunk (RAM cap).
- V9-3: routed_stream: drop non-routed streamed entries + bounded-depth issuer.
- V9-5: suffix_drafter (pure host) can land EARLY — it needs no CUDA, only the committed-token feed;
  controller/draft_policy as pure logic with our own measured costs; verify windows ride the V9-4 graphs.
- V9-7: conversation cache = prefix-chain checkpoints (conv_cache/reply_branch design), turn-token 248045.
- Cross: quant-arithmetic-contract discipline for any CPU/GPU mixed path (one flavour, exact-row selfcheck);
  PLE issue/collect overlap shape; gpu_report-style allocation-failure report.

### 16.7 Edge-case ledger — the three under-specified subsystems, extracted from code (2026-12-26)
Purpose: these areas exist in the plan only at design level; their EDGE semantics live only in code.
This ledger records them once, with file:line anchors, so porting phases cannot silently miss them.
(Not full specs — the files remain authoritative; re-read code at phase time before coding.)

16.7.1 PLE / n-gram reader (`src/ngram/ple_reader.cpp`, 625 ln) — edges:
- Reads only whole pages; a table row straddling a page boundary issues a `2*PAGE` job (line 82).
- Row cache: 8-way set-associative, hash-mix of row index, round-robin replace INSIDE a set, bounded by
  construction (34-70). Deterministic; copy verbatim.
- One dedicated IO thread owns the file handle; caller `issue()` only builds jobs (hot-loop cleanliness,
  103-130). Jobs bounded by `max_inflight` slots; a reader ERROR is sticky and `cancel_queued()` drains
  pending work (143,269).
- Tickets = per-token batch completion; slots map rows to destinations — our reader needs the same
  ticket contract (the PLE consume side waits per ticket).
- Keep-alive reads stop the SSD sleeping; a keep-alive failure disables keep-alive, NOT the reader (165,218);
  rows past the table end and short reads inside the table are errors (201,242).
- Stats: latency ring (65536 samples) + percentile() — copy the observability; we debugged without it.

16.7.2 Verify/spec edge semantics (`src/core/verify.cpp`, 5476 ln) — edges:
- RNG discipline: draw = Philox(seed, POSITION) — tied to token position, never to window partitioning
  (a captured graph would replay baked args forever); a REJECTED row's draw is DISCARDED; no kept decision
  depends on a reused draw. Same seed ⇒ same text regardless of draft layout. Hard invariant for our
  multi-row verify + graphs (~3605-3615).
- Accepted-prefix count per slot lives in PINNED memory read by the graph at run time; an out-of-range count
  ("accepted prefix outside slot group") is a hard error, never a clamp (4373-4390, 4847-4853).
- State commit ONLY for accepted rows: GDN commit is one batched launch across GDN layers (~2960-2985),
  QSA tail-restore + indexer append one launch per window; a rejected draft row must NEVER enter GDN state,
  KV tail, or the indexer (4273, 4390 — PLE host-side commit also accepted-rows-only).
- Two commit shapes: capture path vs replay-from-saved-rows (accepted prefixes from `commitd_`, 4273-4380) —
  our verify needs both (force-checker/batch admission use the second).
- "Expert expected resident is not resident" aborts the window loudly (3599) — never silently re-stage
  inside a graph (matches §2 rule).

16.7.3 `generate.cpp` driver map (23k ln — map only, do NOT port wholesale):
- `main()` at file end (23127); `engine_main` (3534); per-request VRAM-free snapshot read ONCE at request
  start (#2065 stall reporting, 1864) — never per step; signal/crash handlers (348-385).
- **State-split rule** (2398+): a sequence's residue splits into POSITIONAL state (KV cells — per-position,
  cheap slot copy incl. KV-only variant, line 184) and RECURRENNT state (GDN/conv/PLE — the only part a
  checkpoint copies). Our §5.1/§9 session design must implement exactly this split; it is what makes
  checkpoint/restore 30 ms-class.
- CheckpointPool (2484-2548): dropped checkpoints' buffers recycled (cap `STRATA_CKPT_POOL`), marks cleared
  on give, taken empty when none; `ParkPoolsBudget` shrinks idle memory — segment pool first, checkpoints
  second (2550+). Memory edge for long serve sessions on 64 GB.
- `STRATA_CKPT_THREADS` job fan-out for checkpoint saves (2560+).
- iGPU pre-flight probe (2088-2110): stream+fill+wait attempted BEFORE reading any prompt → fail early.
  Pattern applies to our start-up OOM checks even though we have no iGPU.
- Adaptive-cache vs in-flight window race: a window takes the cache's swaps only when ≥N windows old,
  otherwise waits for their copies (`STRATA_ADAPT_LAG`, 2150-2157) — the exact race our P11-Adapt E2/E3
  hit; their rule is the reference.
- Multi-device ownership (1600-1633): each device-part owns dense weights copy + cache + window + prompt
  path; drafter lives on the head's device. Reference only (single GPU now).

### 16.8 Verify-width capture + commit graph — structure scan (2026-12-26)
Why: our P11-H attempt (verify graphs for T=2/4/8) failed. Strata ships exactly this; this is the structure that
makes it tractable — a DESIGN correction to §7.3/§8, not new phases. Anchors in `src/core/verify.cpp`.
1. ONE window ceiling, single source of truth (`include/strata/kernels/window_limits.hpp`): `kWindowMaxT`
   (build-time 8/12/16) sizes every per-row array, pool table and plan block. Rule: windows <= 8 rows keep the
   old instantiations exactly; wider code only at 9..16. We copy this: one constant, nothing derives T limits.
2. ONE buffer set sized at `MT = max_t_` (909,1358), allocated BEFORE any capture, shared by all T variants
   (strides `MT * C`, 2960-2975). Graphs differ only in node count, never storage. (P11-H bug class: per-T
   buffers.)
3. Graph table `[variant][T]` (2766,3216): capture ON DEMAND at first use of a T (2764-2767 early-return if it
   exists), never eagerly for all T at start; hard errors for out-of-range T (3216,3276,4601
   `min(max_t_, kWindowMaxT)`). Caution #871: sampler-variant doubling (`exec_nr_`, `sel_long_`) multiplies the
   graph set — we keep exactly ONE variant.
4. `instantiate_evicting` (2913): graph execs cost VRAM; instantiation reports the cost and EVICTS older execs
   when the card is tight. On our 12 GB this WILL trigger — the eviction rule must exist from day one.
5. Nothing dynamic is baked: positions from pinned host arrays (`h_pos_`, `pk`/`pi` at 3072); sampler draws come
   from a per-launch device counter ("a captured sampler would bake the draws", 2642,3605-3615); accepted-prefix
   table `h_commit_[2 + t]` written per window on host with **-1 terminators** (3897,4384), read by the commit
   graph from pinned memory.
6. TWO graphs per window by design: `capture(T)` = the forward; `capture_commit()` (2930) = the state-commit
   graph (batched GDN commit + QSA tail-restore/indexer append, 2960-3058). Third shape `capture_batch()`
   (4027) = multi-slot windows over the shared `CB = 2 + max_t_` row format (4003). P11-H folded commit into the
   window graph -> the accepted prefix could never be re-staged. Keep them separate.
7. Next stage's `capture(T)` runs on the host thread while the current window executes (3291-3297): capture
   latency hidden under compute, not eliminated.

P11-H failure map (all five were ours): (a) per-T storage -> VRAM blowup; (b) eager capture of every T; (c) no
separate commit graph -> no accepted-prefix re-stage; (c) baked positions/sampler -> wrong tokens; (d) no pinned
`-1`-terminated row format -> OOB reads. §23 row 2.3: rebuild on this structure, ktest gate §22 before wiring.

## 17. `third_party/strata-ggml` — the format ground truth (read 2026-12-26)

Content: ggml frozen at pin `3cf03257f219…` (llama.cpp, 20 Sep 2026): ggml-base + ggml-cpu (x86/Arm) + ONLY the
ggml-cuda MMQ subset (`mmq*.cuh`, `vecdotq.cuh`, `quantize.cu`, `template-instances/*`) — CUDA fattn etc. not
present. `strata-quant-common.h` is byte-identical to pristine `ggml-common.h` except ONE guard extension
(iq1s_grid visibility for a Metal kernel). Everything format-related below is PRISTINE ggml data — the same
bytes our GGUFs are written in, so these are the definitions our kernels must reproduce exactly.

### 17.1 Formats that matter to us — exact data (from ggml-common.h at the pin)
All i-quants/Q2_0 use QK_K=256 blocks; activation partner for tensor-core dots = **q8_1** (32×int8 +
fp16 `d` + fp16 `s = d*Σqs` — the sum is part of the block and our activation quantizer MUST write it);
dp4a fallback uses q8_0. Verified per-format facts:
- **IQ3_S** (our experts): 110 B/256 (3.4375 bpw) = `d` + qs(64 B, low 2 bits) + qh(8 B, 3rd bit) +
  signs(32 B, per value) + scales(4 B: two 4-bit nibbles per 64 values). Dequant:
  `w = d*(1+2*nib) * grid[qs | qh_bit<<8] * sign` — the 9-bit index selects one of **512 uint8×4 magnitude
  entries `iq3s_grid`** (static data in ggml-common.h); signs applied by XOR. CUDA scalar path
  (`vec_dot_iq3_s_q8_1`, vecdotq.cuh:1211): 8× dp4a per 32 values with the grid bytes XOR-masked by
  `__vsub4(grid ^ s, s)`; per-32 scale folded with `d`. This is the spec for our IQ3_S GEMV/grouped kernels.
- **IQ2_S / IQ2_XS / IQ2_XXS, IQ3_XXS**: same structure with grid tables iq2s_grid(1024×8B),
  iq2xs_grid(512), iq2xxs_grid(256), iq3xxs_grid(256) (paired sign codes inside the grid).
- **IQ4_NL** (PLE rows path): 32-value blocks, `kvalues_iq4nl[16]` codebook; **IQ4_XS**: its grid
  (`iq4xs_offsets`) is COMPUTED at init (`iq4xs_init_tensor`) — not static — one of the few runtime-built tables.
- **Q2_0** (their S2 pack canonical): 2 bits LSB-first + fp scale per 64; `code_bias = -1` folded into
  activation sums (the identity s2_expert_grouped uses).
- **Q8_0/Q8_1/Q8_K**: activation & HC formats (Q8_0 per 32; Q8_1 per 32 with sum; Q8_K per 256 for
  K-quant dots). fp16 scale = GGML's `GGML_FP32_TO_FP16` — same rounding rule everywhere.
- Grid/codebook arrays are static data; embedding them in our kernels/loader must be taken from THIS pin
  (a different llama.cpp revision can regenerate different grid data → different tokens).
- K-quants structs present + MMQ instances compiled (Q4_K/Q5_K/Q5_1/Q6_K — used only for the UD-Q4_K_XL sets;
  not for our model).

### 17.2 MMQ (batched int8 tensor-core) support at our arch — proof of feasibility
`mmq-config-ampere.cuh` (sm_80/86 configs) carries full tile tables for **GGML_TYPE_IQ3_S: tile 256×1, K=128,
sram layout Q8_0, batched + dp4a vec-dot (`VDR_IQ3_S_Q8_1_MMQ`)**, and instances exist for Q2_0, IQ2_XXS/XS/S,
IQ3_XXS/S, IQ4_NL/XS, Q8_0, Q4_K/Q5_K/Q5_1/Q6_K. Device activation quantizer = `quantize_mmq_q8_1<D4>`
(quantize.cu). Our V9-1 grouped-kernel design matches this shape (int8 weights staged in shared memory,
q8_1 activations, mma s8×s8→s32); the scale-folding differs only in where `d_w*d_x` lands.

### 17.2b Strata-only addition: the trellis (Gyro) types — research, not in our phases
`ggml/src/ggml-cuda-tq/` + enumerators TQ2_T=144, TQK6=145, TQK7=146, TQP5..7=147-149 (outside ggml's type
table; known only to the TQ build). Format (tq.cuh): 128-weight block = 34 B (TQ2_T): 32 trellis steps ×
4 weights, chained state, 2048-entry codebook (int8 LUT form in tq_lut_i8.cuh: 0.002 relative RMS vs codebook std),
MMQ lane packing = 16 int8/lane with one scale — i.e. weights read with NO dequant in the dot. They have
Ampere MMQ instances for these too. [INFERENCE] This is Strata's accuracy-per-byte research track
(2-bit trellis ≈ better than IQ2 at similar bpw); if we ever chase model-size/perplexity, the format and
their int8-LUT decode are the reference. Not a v9 phase.

### 17.3 Actions for us
- Loader: read block sizes/type ids from ggml.h enum + ggml-common.h structs AT THIS PIN; hard-embed
  `iq3s_grid`/`kvalues_iq4nl` verbatim in our kernel headers (copy bytes, don't regenerate).
- Parity: `dequantize_row_iq3_s` (ggml-quants.c:2607) and `vec_dot_iq3_s_q8_1` are our scalar/dot references
  — same role as §16.5's selfcheck pattern.
- Our grouped/int8 kernels must add a q8_1 activation writer (`s = d*Σqs` fp16 in the block); our current
  paths use FP16 activations (f16 WMMA probe), which is exactly the inconsistency §16.5/§15 flag — pick ONE
  activation contract per weight type before V9-1 coding starts.
- Nothing in Strata's copy is a fork of ggml's numbers; their engine adds types only out-of-tree (TQ ids
  above 143). Our GGUFs stay plain-GGUF compatible.

## 18. Asset inventory — `G:\AI\Text\Apps\Strata-data` (scanned 2026-12-26; big GGUFs NOT opened — owner: they are in use by Strata; properties from their sidecar files)

### models/ — the model + vision projectors
- `IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` — 54,817,524,224 B. Transformer weights:
  dense projections + 48×512 experts (50,292,326,400 B of expert blobs live in this shard per
  native_experts.txt). NOT uniform IQ3_S — the RCO mix (see sidecar below).
- `models/IQ3_S/IQ3_S.rco-allocation.txt` — the full per-tensor type map (authoritative properties without
  reading the GGUF): target 3.50 bpw, GGUF v3, 67 KV, 1223 tensors. Type counts: BF16=484, F32=292,
  Q6_K=129, IQ4_NL=86, IQ4_XS=45, Q4_K=47, Q5_K=35, IQ2_S=40, IQ3_S=20, IQ3_XXS=34, Q2_0=9, Q8_0=1, F16=1.
  Concretely: attn qkv Q6_K/Q4_K, attn_gate Q4_K; ffn gate/up experts = MIXED PER LAYER IQ3_XXS / IQ3_S /
  IQ2_S; down experts = IQ4_NL or Q2_0; shared experts Q4_K/IQ4_XS/IQ4_NL; token_embd IQ4_XS; output Q6_K;
  all HC/router-inp weights BF16, all norms F32. → our kernels MUST cover all five expert formats
  (IQ3_XXS, IQ3_S, IQ2_S + IQ4_NL/Q2_0 down) — exactly the moe_fused_iq/MMQ instance set in §15/§17.
- `models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` — 54,400,261,312 B = the n-gram
  table shard (`per_layer_token_embd`, 51.2B params). **CORRECTION (owner, 2026-12-26): the original
  IQ4_NL table (90 B/row, 26.8 GiB) was REPLACED here by the Q8-grade table (FP8 E4M3, 160 B/row,
  51.2 GB) — much better accuracy; the 54.4 GB on disk IS the Q8 one.** Any PLE/n-gram code of ours must
  read the 160 B/row FP8 format, not 90 B IQ4_NL (§16.4's ple_reader header lists both row formats —
  we use the 160 B one). A deleted `…Q8_0-PLE…` download stub remains in .cache (earlier experiment).
- `models/mmproj-Qwen3.8-Flash-Next-BF16.gguf` — 907,548,800 B vision encoder+projector (BF16, shared by
  all quant builds). `models/Qwen3.8-Flash-Next-Uncensored.mmproj-Q8_0.gguf` — 616,703,616 B, uncensored
  variant's vision projector. Vision is not part of our phases (note only). `.done` files = download markers.

### packs/iq3_s/ — Strata's pack form (we do NOT use it, see §14; kept for reference)
- `dense.bin` — 1,538,035,200 B, "pack index v3" (index.txt: 1079 tensors, 64-align): all DENSE weights
  re-laid-out (Q6_K/IQ4_XS/output kept, HC mixers + router inps as BF16/F32 planes). Purpose: contiguous
  arena loads + no GGUF block parsing at runtime.
- `native_experts.txt` — v3 per-layer expert map: `layer gu_type d_type offset blob_bytes gate_off up_off
  down_off [shard]`; 512 experts/layer, blobs = contiguous [gate|up|down] slices of the GGUF, total
  50,292,326,400 B in shard 1. gu types per layer ∈ {IQ3_XXS(18), IQ3_S(21), IQ2_S(22)}, down = IQ4_NL(20)
  or Q2_0(42). This is exactly the `NativeExpertLayout` our loader derives from GGUF metadata instead.
- `tokenizer/` — vocab.json 5.7 MB, merges.txt 3.6 MB, token_type.json, chat_template.jinja 9.9 KB,
  tokenizer config. (Our tokenizer path already equivalent.)

### mtp/ — the MTP drafter block (V9-X material)
- `tensors/` — 31 raw BF16 tensors (5.21 GB) lifted from the BF16 checkpoint's `model-00xxxx-of-000131
  .safetensors` (manifest: exact shard/offset/sha256 per tensor; verified.json = hash+time checks).
  Shapes: 1 full transformer-block-equivalent drafter — 512 experts (gate_up 3355 MB, down 1678 MB BF16),
  attention w/ indexer + QSA pieces, HC mixers, fc_embedding/fc_hidden 2560×2560, pre-Fc norms.
- `mtp-q2_0.gguf` — 889,017,216 B: the MTP block with experts quantized to **Q2_0** (down 235.9 MB,
  gate_up 471.9 MB; report notes rel RMS err ~0.42 on the first experts, 76.7+159.5 s quant time),
  everything else BF16/F32. Purpose: the MTP draft model at acceptable drafter accuracy.
- `rt/` — runtime-ready preprocessed form (what the engine actually loads): `dense.bin` 116 MB (Q8_0/BF16/F32
  planes per dense.txt) + `experts.bin` 707 MB (Q2_0 expert blobs) + `draft_vocab.bin` 163 KB (draft-vocab
  shortlist, §14 `draft_vocab "en"`) + layout txts.

### What this changes for us
1. PLE/n-gram reader: table = 320,001,536 rows × **160 B FP8 E4M3** (owner-replaced Q8 version). Update
   any 90 B/IQ4_NL assumption in our PLE store; row format per ple_reader (FP8 E4M3 variant).
2. Expert kernels must handle the RCO mix formats (IQ2_S/IQ3_XXS/IQ3_S gate/up; IQ4_NL/Q2_0 down),
   per-layer from GGUF metadata — the type tables in §17 cover exactly these.
3. MTP: the drafter is a full extra block (512 experts Q2_0, 888 MB GGUF / 815 MB rt form) with its own
   QSA/HC — confirms V9-X's integration scope; `rt/` layout (dense planes + expert blobs + vocab shortlist)
   is a sane shape for our loader when V9-5+ lands.
4. Packs: no action (GGUF-direct stays), but native_experts.txt confirms the [gate|up|down] contiguous
   blob layout our grouped kernels should target.
4. HC-Q8 (§14) cross-check vs §18: the RCO map shows all `hc_*/hyper_connection` weights are BF16 in our
   GGUF (Q8_0 count = 1, not HC) — so adopting HC-Q8 means Strata's OTHER branch: "a Q8_0 copy quantized at
   load" (native_dense.cpp:46). VRAM/BW win applies to the 48×(2×6.55 MB up/down + injects) HC set.

### 18.5 `G:\AI\Text\Apps\Strata\data` — the engine data folder (scan 2026-12-26; 3.3 MB, no GGUFs)
Engine *operational* data, not weights. Four items we must replicate or adopt; each maps to a phase.
1. **`expert-profile*.bin` (96/196 KB: default + coder + sycl)** — pre-learned VRAM expert tier:
   `--expert-profile P` pre-loads the resident set instead of a cold cache (generate.cpp:1357);
   `--expert-profile-save` persists what --serve learned (#477: on idle/quit + every N min, default 10);
   profile format is versioned, cross-release mismatch is a hard error (expert_cache.cpp:204); a coder
   workload profile exists. => §7.4/row 2.1: cache profile preload + periodic save is part of the cache
   design from day one; our OMP steady state starts warm, never cold.
2. **`draft_vocab*.bin` (162-427 KB: full, en, cyrillic, french, latin)** — pruned token subsets the drafter
   head samples over (`sampler.cu:803` sub_to_id mapping); mtp.cpp:572,770 keep the full-vocab reference head
   to MEASURE the subset's accept-rate cost. => row 3.1: parity on full vocab first; subset vocab is a gated
   §24-style optimization after, never the parity baseline.
3. **`quant_quality/v1/`** — quant-quality corpus: 5 domain prompt files + `set.ids.json` (pre-tokenized ids),
   consumed by `tools/quant_quality.py` + trellis tools (make_corpus, run_parts, swap_compare). Our §20
   quant-quality gate reuses THIS corpus (same corpus = comparable numbers vs Strata); we write our own runner.
4. **`settings-register.json` (1 MB)** — machine-generated register of ALL 1071 STRATA_* settings: every read
   site (file:line), parse form, doc status, lifecycle, first commit; kept honest by a test
   (tools/settings_register.py + test_settings_register.py). => adopt the mechanism for our ULTRA_* surface in
   row 1.1, when the first switches land — before they multiply.
Plus: `ggml-fingerprints.json` (model identity fingerprints — loader guard against wrong/wrong-version GGUF,
one line per §17); `dflash2-tuned/` = LICENSE/NOTICE only (weights are the Strata-data ones, §18).
### 18.6 `tools/` Python utilities + `qwen4_intake_fixtures/` — model-info ground truth & tool patterns (scan 2026-12-26)
**`tools/qwen4_intake_fixtures/fn_ista_iq3_s.json.gz` — OUR model's authoritative info file.** It pins:
HF repo + commit `ed59f920…`, exact shard sizes, alignment 32, and the COMPLETE GGUF metadata dump (67 keys)
for our exact IQ3_S file — every `qwen4exp.*` value §4/§17 contract against (head counts, indexer top_k 2048,
HC count 4/low_rank 320, full_attention_interval 4, per-layer compress_ratios list, RoPE sections [64]+[100000]
sections, ALL PLE arrays incl. `head_offsets`/`head_vocab_sizes`/`image_token_id`, EOS/BOS ids, tokenizer
hashes, imatrix provenance). This fixture IS our loader's parity oracle: row 1.1 loads real model metadata
against this file (no need to open the GGUF in tests), and intake = repo+rev+size+digest check (their
`qwen4_intake.py` pattern). Siblings exist for every model variant they support (ds4/ud/q36/mmproj…) — the
pattern, not all files, is what we adopt.
Tools worth mirroring (Python, no ggml dep — ours will mirror the same split):
- `gguf_reader.py`/`gguf_writer.py` (+ `test_gguf_reader_malformed.py`, `test_gguf_paths.py`) — standalone
  GGUF header reader/writer; doc note: gguf-py can't even type 42 — keep our reader dependency-free.
- `quant_formats.py` + `gen_strata_quant_tables.py` — machine tables of every quant format's block math;
  generate OUR C++ header from the same idea => §17 stays code, not prose.
- `q4geo_synth.py` — SYNTHETIC tiny qwen4exp GGUF generator for unit tests; adopt for ktest/loader tests
  (real model never needed in unit tests).
- `make_profile.py`/`make_profile_mix.py` + tests — expert-profile builders (§18.5 item 1's producers); reuse
  format for ours.
- `check_cuda_spills.py` + `cuda_spill_baseline.json` — PTX/register-spill regression gate over kernels.
  Directly relevant: sm_86 + our K-rows; adopt as CI check in §22.
- `build_standard_corpus.py`, `strata_bench.py`, `agent_turns_bench.py`, `conversation_cache_*` suite
  (disabled/isolation/soak/restore-speed), `early_close_test.py`, `batch_interleave_test.py` — the server-layer
  bench+CI suite; structure of our §22 bench+CI for rows V9-6/7.
- `force_check.py` — token-force harness (drives the verify's forced-decode path; §16.8 note: second graph
  shape exists for this).
- `settings_register.py` (see §18.5 item 4), `check_isa_guard.py` (ISA-guard check), `release_manifest.py`
  (release file manifest+digests), `bench_host.py` (bench result index).
Actions: §4 loader contract cites the fixture as the metadata oracle; §20 adds intake-style metadata check +
synthetic-model unit tests; §22 adopts the spill gate + the conversation-cache test suite shapes; row 1.1's
parity test uses the fixture metadata, not raw GGUF opens.
## 19. Vision encoder — `tools/vision/` (scan 2026-12-26) → Phase V9-8 (final)

Note: `src/image/` is the Qwen-Image **generation** pipeline (DiT + Wan VAE + flow sampler + Qwen3-VL text
encoder) — owner: NOT what we want, skip. The vision ENCODER for our multimodal model is the standalone
**`strata-vision`** helper in `tools/vision/`, plus small engine-side hooks in generate.cpp.

### 19.1 The split of work (their architecture — keep it)
- `strata_vision.cpp` (21 KB) = standalone RESIDENT image reader: prints `READY <n_embd> <reader>`; stdin
  `ENC <image> <out>` → `OK <n_tokens> <nx> <ny> <ms>` / `ERR msg`; `QUIT`. Output = **SVE1 record**:
  int32 {magic 'SVE1', n_tokens, nx, ny, n_embd} + float32 [n][n_embd], row i at grid (i%nx, i/nx).
  A separate PROCESS: owns its own GPU memory, never blocks the token loop, restartable.
- Two interchangeable towers behind one protocol: llama.cpp **mtmd** (default/fallback) and **`--tower own`**
  (Strata's in-house tower; `auto` = own when `supported()`, else mtmd; env STRATA_VIT_TOWER).
- Engine side (`generate.cpp`, few hundred lines): `--vision` starts it → allocates the per-cell **(t,h,w)
  position table** (int32 table `mrope` on each device) that EVERY rope kernel reads (kernels/mrope.hpp);
  `--serve GENI <max_new> <sve file> <ids…>` = image request: embeddings spliced at `<|image_pad|>` tokens;
  SVE1 width validated vs model n_embd; `reader_room_reserve_mib` keeps VRAM free for the reader; images
  participate in conversation-cache validation (image identity). This is the whole engine-side surface.

### 19.2 `own/` — the in-house tower (what we port), ~15 files, no ggml
- `gguf_lite` — tiny GGUF v2/v3 reader for mmproj: tensor dir + F32/F16/BF16/Q8_0 → f32; shapes as stored.
- `vit_geometry` — tower shape 100% from the mmproj file (layers, dims, heads, patch/merge, pos-grid resize,
  output dim, image limits). The only known op-set = **Qwen3-VL family ("qwen3vl_merger")**: LayerNorm, fused
  QKV, 2D rotary, GLOBAL attention, tanh-GELU MLP, 2×2 merger. "A tower of that family with other numbers is
  a new file, not new code" — exactly the data-driven rule we follow.
- `image_prep` — decode (stb_image → RGB8) → HF `smart_resize` (sides aligned to patch*merge, token limits
  → pixel limits) → **Pillow-compatible fixed-point bicubic (a=−0.5, 22-bit fixed point)** ported from mtmd
  `resize_pillow` → centred on black padded canvas (ceil rounding, mtmd `resize_pillow`+`pad_black`) →
  normalize (v−mean)/std planar CHW f32. Step-for-step mtmd so pixels are bit-same.
- `vit_ref` — float32 CPU REFERENCE (double sums for norms/softmax): patchify (patch×patch, 2 temporal
  frames summed) + pos-table bilinear resize → N×{x += attn(LN x); x += down(gelu_up(LN x))} with 2D RoPE
  on q,k + global attn → post-LN → merger (4 patch rows → linear → gelu → linear) → 1 row per 2×2 block.
  The parity oracle for every backend (and itself checked against mtmd first).
- `vit_gpu.cu` (CUDA+HIP one source) — product path: weights stay BF16/F16 on device (F32→BF16, Q8_0→F16 at
  load), activations f32, every product cuBLAS/hipBLASLt GemmEx 16-in/f32-acc (same as ggml-cuda), attention
  = own tiled online-softmax kernel in f32 (head_size 72 → no tensor-core shape fits; score matrix would be
  1 GB at 4096 tokens). Knobs: STRATA_VIT_ROWS/SCORES; `vit_f16.h` = exact rule when a BF16 mmproj may be
  re-stored as F16 (per-matrix scan: any value outside F16 range keeps it BF16; STRATA_VIT_BF16_AS_F16).
  `prefer_mtmd()` = measured list where mtmd GPU wins (Pascal…) — ours wins elsewhere incl. default
  accuracy-first policy ("our code is the default where its accuracy gates pass, even where somewhat slower").
- CPU path: `vit_cpu` + `cpu_kernels_impl.h` + three ISA tiers (avx512/avx2/portable) with strict tier
  discipline (anon-namespaces + out-of-line baseline helpers — same pattern as our gemv tiers), tiled
  online-softmax attention, persistent fork-join team (`cpu_team`, tagged-CAS task claim — the expert-pool
  protocol), `cpu_caps` ISA probe with STRATA_FORCE_ISA. Metal + SYCL backends exist too.
- Gates (copy these ideas): `answers_gate.py` / `answers_q36.py` = END-TO-END gate — same pictures → .sve
  per reader arm → engine greedy answers → count identical answers across arms (semantic gate, not just
  cosine); `compare_tower.py` + `gate_gpu.py` = row-wise cosine ("rule 1": ours ≈0.9999 vs mtmd-CPU,
  mtmd-GPU-F16 ≈0.983 — the reason their own tower exists); `bench_enc.py` = per-picture encode ms + peak
  GPU MiB (tunables A/B); `make_sve.py`/`oracle_prep` fixtures; `test_*` unit tests per component.

### 19.3 Phase V9-8 (final): vision encoder in UltraLLM
Port `own/` tower (gguf_lite + geometry + image_prep + f32 reference + GPU path with tiled online-softmax
attention + GemmEx 16-in/f32-acc products) into our engine as a SEPARATE resident helper process
(`ultrallm-vision`) speaking the SVE1 protocol, plus the engine-side hooks: `--vision` mrope table read by
our rope kernels, GENI request path in ultrallm.exe, pad-token splice. Assets exist (mmproj BF16 907 MB /
Q8_0 617 MB, §18). Acceptance: identical greedy answers vs Strata arms on a fixed picture set (answers-gate
style), encode time ≤ mtmd's on our GPU, ZERO effect on the text token stream when no images are used.
Order AFTER V9-7 (owner: final phase). It also inherits the mmproj-accuracy question: default BF16 mmproj
(our files); F16 re-store only via the vit_f16 per-matrix rule.

## 20. Strata test corpus — `G:/AI/Text/Apps/Strata/tests`

**SEARCH THIS FOLDER FIRST WHENEVER WE NEED TEST CODE. NO NEED TO WRITE FROM SCRATCH.** (owner 2026-12-26)

Map of what's there (counts from scan 2026-12-26):
- `core/` (38 C++): expert-cache segment/slot/profile tests, GGUF geometry+split readers, VMM, host-graph
  launch, DMA batch parity, KV-grow rules, memory guard, resident RAM copy, reader room. Directly reusable
  for our expert cache / loader / V9-6 work.
- `prefill/` (28, pure C++): a UNIT TEST FOR EVERY DECISION RULE header — stream_floor/switch_point/
  equal_cut/loan/share/staged_fo/fp16_rows/fit_out/routed_stream/timer_marks… These are pure-function tests
  with zero GPU: exactly the style of our §16.1 rules port (V9-2) — port test + rule together.
- `cuda/` (16 .cu): the golden set for prefill kernels — `prefill_decode_golden.{cu,txt}` (prefill==decode
  golden), fused IQ/grouped/Q36/MMQ path tests, swiglu-quant, WS parity, HC-Q8 stream, expert-path benches,
  pa_bench. Our V9-1/V9-3 acceptance harnesses are already written here.
- `gdn/gdn_fixture.hpp`, `ngram/ple_issue_bench.cpp`, `platform/` (DirectFile async, IO priority, cpu affinity).
- `program/` (9): prefill_plan, split_walk/rules, batch_read, adaptive_range, gpu_report — driver-logic tests.
- `quant/` (11): `quant_parity.cpp` + `run_oracle.sh` (bit-for-bit vs ggml per ISA flavour), `quant_selftest`
  (exact power-of-two rows), `type_geometry_test`, `quant_bench` (+ ggml comparison), golden generator
  scripts — the whole §16.5 discipline is already implemented; lift it for our V9-1 activation-contract test.
- `fixtures/unsloth_v31`, `data/native_experts`, `data/gpu_roles_vectors.json`: test fixtures incl. an
  mmproj-style GGUF to feed our vision loader (V9-8) and native_experts data.
- `snapshot/` (config/behaviour golden harness: python driver + normalize + golden dir), `tuning/` (autotune
  units), `terminal/` (236 pty-lifecycle tests — mostly their TUI, not ours), `time_skip/`, `desktop/`,
  `split/`, `hip|sycl` (backend mirrors of cuda tests).
Convention to copy: one test binary per rule/kernel, tiny `check()` harness, no framework; GPU tests carry a
`*_parity`/`*_golden` form against a CPU reference; pure-logic rules get CPU-only tests. For every V9 phase,
check `tests/<subsystem>/` for an existing test before writing ours.


## 21. Strata docs folder (`G:/AI/Text/Apps/Strata/docs`) — relevant files only (scan 2026-12-26)

All 82 files + 7 subfolders checked; only the ones relevant to our box (RTX 3070 Ti 8 GB sm_86, 5900X, 64 GB)
and model are linked below. The rest (product/user guides, other hardware, other models, TUI docs, changelogs)
intentionally omitted. RULE: before implementing/tuning anything in a phase, check this list first — several
findings are measured on our exact hardware class.

- [PREFILL_HEAD_ALIAS.md](file:///G:/AI/Text/Apps/Strata/docs/PREFILL_HEAD_ALIAS.md) — THE 8 GB prefill table: chunk IS the prefill lever on a small card (256->151, 512->293, 768->387, 1024->443, 1280->514 t/s); alias the 417 MiB output head's VRAM into prompt buffers while prefilling. → V9-1/V9-2 VRAM budgeting
- [EXPERTDEC.md](file:///G:/AI/Text/Apps/Strata/docs/EXPERTDEC.md) — verify-window expert kernel for OUR shapes (IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S @ n_embd 2560, down Q8_0 @ n_ff 640): stage q8_1 activations in shared memory instead of 9 scattered 4-B re-reads; otherwise one extra verify row costs 60% of a whole expert (2080 Ti). Bitwise identical output. → V9-3/V9-5 experts
- [QSAROWS.md](file:///G:/AI/Text/Apps/Strata/docs/QSAROWS.md) — sm_86-measured (RTX 3060): long-context QSA block scoring is shared-memory/shuffle-issue bound (~20 us per query at 32K blocks); queries stay in registers, 6 shuffles instead of 20. → QSA decode + spec windows
- [MMVQ_IL_TABLE.md](file:///G:/AI/Text/Apps/Strata/docs/MMVQ_IL_TABLE.md) — 2-4-token dense GEMV row-take tables; kIlRowsShared measured on an RTX 3060 = our class; full method to measure our card (mmvq_il_parity --bench --emit-table, 3% rule, STRATA_MMVQ_IL_ROWS A/B without rebuild). → V9-5 verify dense path
  NOTE: `STRATA_B6_MMVQ_ROWS=1` is in their sm_86 default table (§15) — measure our card with
  `b6_mmvq_bench.cpp` + `mmvq_il_parity --bench --emit-table` during V9-5.
- [GDN_CONTRACT.md](file:///G:/AI/Text/Apps/Strata/docs/GDN_CONTRACT.md) — GDN prompt-path contract read from their source: S=128, HK=16, HV=16 - value head uses key head vh % 16, NOT vh/3 (FLA groups differently - silent-correctness trap); stage split conv+gates / recurrence / out-proj; harness tests/gdn/gdn_fixture.hpp. → audit our GDN before touching it
- [KV_PREFETCH.md](file:///G:/AI/Text/Apps/Strata/docs/KV_PREFETCH.md) — overlap the next attention layer's cached-KV upload on a second stream during prefill; validated on Qwen3.8-Flash-Next IQ3_S 131K INT8 KV over PCIe 3.0 (closest box to ours). → V9-7 prefix restore
- [KVA.md](file:///G:/AI/Text/Apps/Strata/docs/KVA.md) — faster long cold prompts: early layers exact, late layers build ONLY the recurrent state (GDN state, QSA K/V pages, indexer tokens) - skip attention output + MoE; defaults split 36 (layers 36-47 of 48) + 2048 exact tail. Big TTFT lever for 262K sessions. → V9-7 candidate / V9-X decision
- [PROMPT_CACHE_TAIL.md](file:///G:/AI/Text/Apps/Strata/docs/PROMPT_CACHE_TAIL.md) — one extra near-tail checkpoint at a real chunk boundary, evict-first, bounded. → V9-7 checkpoint policy
- [MESSAGE_BOUNDARY_CACHE.md](file:///G:/AI/Text/Apps/Strata/docs/MESSAGE_BOUNDARY_CACHE.md) — checkpoint at the previous turn boundary (prefix >= 8192, tail <= 1 chunk) - the 'user edited their last message' reuse case. → V9-7 checkpoint policy
- [BATCHED_DMA.md](file:///G:/AI/Text/Apps/Strata/docs/BATCHED_DMA.md) — cudaMemcpyBatchAsync batched expert uploads, CUDA 13+ only (we build 12.8 -> N/A now); pinned immutable sources, >128 falls back to per-copy. → toolchain note
- [VRAM_ELASTIC.md](file:///G:/AI/Text/Apps/Strata/docs/VRAM_ELASTIC.md) — expert cache allocated as 512 MiB segments, map/unmap on demand; exactly what must stay fixed (dense, KV, context, prompt buffers). → V9-8 VRAM pattern
- [BENCHMARK_PROTOCOL.md](file:///G:/AI/Text/Apps/Strata/docs/BENCHMARK_PROTOCOL.md) — frozen-corpus standard bench ('strata bench run', 2-4 min, JSON result schema). → model for our V9 acceptance harness
- [BATCHING.md](file:///G:/AI/Text/Apps/Strata/docs/BATCHING.md) — --batch N: decode N conversations in one verify window, weights read once for all slots - same mechanism spec decoding uses. → reference
- [RESEARCH_RUNS.md](file:///G:/AI/Text/Apps/Strata/docs/RESEARCH_RUNS.md) — their experiment log incl. negative results - skim before trying any new idea so we don't repeat a failed one. → before any new experiment
- [QUANTS.md](file:///G:/AI/Text/Apps/Strata/docs/QUANTS.md) — their quant quality table. → cross-check §17
- [DETAILS.md](file:///G:/AI/Text/Apps/Strata/docs/DETAILS.md) — the big engine/server technical reference (speed tables, HTTP API, every setting, memory modes, dated measurements). → read matching section before any tuning
- [SETTINGS.md](file:///G:/AI/Text/Apps/Strata/docs/SETTINGS.md) — settings reference. → before changing any setting
- [CAPABILITIES.md](file:///G:/AI/Text/Apps/Strata/docs/CAPABILITIES.md) — feature matrix by model/hardware. → scope checks
- [IMAGES.md](file:///G:/AI/Text/Apps/Strata/docs/IMAGES.md) — image input product docs (what images do to the prompt/serve path). → V9-8 background

### Extracted facts worth keeping at hand
1. On an 8 GB card prefill speed scales with chunk up to 1280+ tokens — free VRAM IS the prefill budget; alias the output head during prompt reads (PREFILL_HEAD_ALIAS.md).
2. sm_86 QSA block scoring is shuffle/shared-memory-issue bound at long context; register-resident queries fix it (QSAROWS.md).
3. A verify-window extra expert row costs ~60% of a whole expert unless activations are staged in shared memory (EXPERTDEC.md).
4. Dense small-batch GEMV has per-card row-take tables; `kIlRowsShared` = RTX 3060-class measurements = our class (MMVQ_IL_TABLE.md).
5. GDN head mapping trap: qh = vh % HK, NOT vh/3 (GDN_CONTRACT.md).
6. Long cold prompts can skip late-layer compute entirely, building state only (split 36 + 2048 exact tail) (KVA.md).
7. Cached-KV upload belongs on a second stream during prefill (KV_PREFETCH.md).

## 22. Benchmarking — Strata bench folder (G:/AI/Text/Apps/Strata/bench) (scan 2026-12-26)

Rule added: our V9 acceptance numbers use THEIR measurement definitions and (where practical) their request
files; our runs stay driven by the existing bats (no new bat files) and read from engine logs.

### 22.1 The standard format (use this shape for our per-phase acceptance runs)
- Corpus: [bench/prompts/standard-v1/](file:///G:/AI/Text/Apps/Strata/bench/prompts/standard-v1/) — frozen request
  JSONs + `build.json` + `MANIFEST.sha256` (corpus SHA ties results to exact text). Synthetic requests =
  deterministic `recordNNNNNN: alpha beta ... theta.` lines to a target token count (2% tolerance), per-trial
  nonce = zero prefix-cache reuse; `[case-<id>]` marker line inside.
- Request schema fields: `id, phase, case_id, repetition, round, seed, max_output_tokens, concurrency, category,
  target_input_tokens, tools, expected, input_tokens_frozen, max_shared_prefix_tokens`. Phases: warmup(1) →
  performance (short/4k/16k ×3 reps, 512 tok out) → concurrency matrix (3 rounds × 1-4 concurrent) →
  sanity probes T/R/I (recall, refusal, instruction).
- Timing definitions (copy verbatim): prompt tok/s = freshly read tokens ×1000 / engine prompt_ms; decode tok/s
  from the engine, not wall/token; TTFT measured client-side at first nonempty delta; report median [min–max]
  over ≥3 reps; every launch gets a 512-token warmup; cache warm within a launch, state cold between launches.
- Their runner conventions worth copying ([bench_vs_llama.py](file:///G:/AI/Text/Apps/Strata/bench/bench_vs_llama.py)):
  both engines via OpenAI-compatible HTTP with SAME GGUF/prompt/sampler; one ROUND = each config once, rounds
  interleave; peak VRAM via nvidia-smi minus idle baseline; RAM via process RSS; engine holds a machine GPU lock.
  CELLS default (4k ×2, 32k ×1), GEN=256.
- Results record format ([bench/results/](file:///G:/AI/Text/Apps/Strata/bench/results/)): one dated folder per
  run; README states version+hardware+method, `launches.json` (every launch's full args/env), `requests.csv`
  (one row/request with token counts + engine timings), `model-manifest.json` (SHA of every file incl. packs).
  142 folders; index generated by `tools/bench_results_index.py`.
- Micro/probes: [bench/prompts/profile_corpus.json] + `gdn_chunk_bench.cpp`, `qsa_*_bench.cpp` = kernel-level
  benches with their own inputs (pair with tests/ per §20).

NOTE (owner 2026-12-26): **use these prompts for extensive benchmarking** — the frozen set in
[bench/prompts/standard-v1/requests/](file:///G:/AI/Text/Apps/Strata/bench/prompts/standard-v1/requests/), 34 files:
- `warmup.json` (warmup, max_out 128)
- performance (conc 1, max_out 512): `performance-short-r1..r3`, `performance-prompt-4k-r1..r3` (4,096 tok in),
  `performance-prompt-16k-r1..r3` (16,384 in)
- concurrency (512 out): `concurrency-r1..r3` × `-c1..c4` (12 files = 3 rounds × 4 cases fired in 4-way bursts)
- sanity (max_out 2048): `sanity-T1..T4` (task following), `sanity-R1..R4` (needle recall — R1/R2 at 4K, R3/R4 at
  16K; `expected` field carries the check), `sanity-I1..I4` (instruction/refusal edges)
Generator + text pin: `build.json` + `MANIFEST.sha256` (corpus SHA per BENCHMARK_PROTOCOL, §21). Feed these files
directly to ultrallm's OpenAI endpoint for V9-7+ runs; token counts must match `input_tokens_frozen` before any
timing is trusted.

### 22.2 Published results on OUR class (8-12 GB GPU, 64 GB RAM, AVX2/PCIe3) — reference targets
All same model family (ISTA-DASLab GSQ-RCO / UD quants). Numbers are their engine versions at the date — useful
as hardware envelopes, not as Strata's current speed.
- [2026-10-09-community-rtx-3060-0141](file:///G:/AI/Text/Apps/Strata/bench/results/2026-10-09-community-rtx-3060-0141/README.md) — closest full sweep: RTX 3060 12 GB, i7-12700, 64 GB DDR4, Windows 11 26300 (our OS), CUDA 13, NO spec decode, 131K→262K context, INT8 KV + resident pool: IQ3_S prompt 50→569 (4K)→803 (128K) t/s, decode 19-20 t/s at all lengths; IQ3_XXS ~26; Q2_0 882/981 prompt, 45/38 decode. 260K rows: 739-873 t/s prompt. This is the published box nearest our VRAM/OS/model — our targets beat it (we have the unlocked-TFLOPS card; their card has FP16 ~25 TF).
- [2026-10-05-community-e5-2673v3-rtx-4060ti](file:///G:/AI/Text/Apps/Strata/bench/results/2026-10-05-community-e5-2673v3-rtx-4060ti) — CPU-side twin of our box: AVX2 Xeon (no AVX-512), PCIe 3.0 x8 probed 6.2 GB/s, 96 GB DDR3; IQ3_S decode 30.5 → **35.0 t/s (+14.8%)** from kernel improvements + busier adaptive tier (`--adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97`); 3454-token prompt 439 t/s. Direct evidence our §16.4 adapt defaults + transport fixes move ~15% on AVX2 machines.
- [2026-10-02-community-rtx2080ti-11gb](file:///G:/AI/Text/Apps/Strata/bench/results/2026-10-02-community-rtx2080ti-11gb/README.md) — 11 GB card, 24c Zen2, 128 GB, 3.25 GiB expert cache + KV streaming: IQ3_S prompt 497 (4K) / 637 (32K) / 566 (128K), decode 34-40, 250K prompt read 537 s, next-turn resume 4.6 s (prompt-cache effect to beat in V9-7).
- [2026-10-05-community-2x-rtx-4060ti](file:///G:/AI/Text/Apps/Strata/bench/results/2026-10-05-community-2x-rtx-4060ti/README.md) — the only published runs crossing 2,000 t/s prefill on small cards: 2×4060 Ti 16 GB layer-split, UD-IQ4_XS, 131K: 4K/32K/128K prompt 880/1,917/2,221, decode 54-57 (MTP on). Upper bound for what prefill>2000 looks like with spec off/on small cards.
- [2026-10-06-community-rtx3090-egpu-64gb](file:///G:/AI/Text/Apps/Strata/bench/results/2026-10-06-community-rtx3090-egpu-64gb/README.md) — 64 GB RAM ceiling behavior (their RAM-guard math on a 64 GB box = our budget class).
- Method docs inside results: how they state "freshly read tokens / reused tokens = 0" per request (nonce trick) — adopt the nonce for our test_long/test_prefill comparisons (already the case in our prompts).

### 22.3 Our per-phase acceptance runs (what we run, where results go)
Per V9 phase: run `test_short.bat` + `test_long.bat` + `test_prefill.bat` (existing), parse the same fields as
their requests.csv into a small `logs/bench/<date>-<phase>.md` table (prompt/decode t/s, TTFT, fresh/reused
tokens, peak VRAM from engine log lines), median [min–max] of 3, with the §22.1 timing formulas. Compare
against the baseline 56/11 and the phase's expected column in §11. The standard-v1 request JSONs can be fed
through our server directly when V9-7 (conversation cache) needs multi-turn/concurrency workloads — corpus files
are reusable as-is (OpenAI request shape).
**Long-context acceptance (rows 4.3/5.x; owner 2026-12-27):** long-context runs start ONLY after the §22.1
4k/16k cells reach Strata's base bars — we are not there yet; and the shape is an OMP-style CONVERSATION
(multi-turn accumulation builds the long context; §9.1), never one synthetic 262K prompt. The existing
Strata bench prompt set (§22.1/§22.2) is the base corpus for those runs; log VRAM/RAM-free lines per §25.2 #8.

## 23. Refreshed coding plan — detailed phase list (2026-12-26; after §20-§22 scans)

**Deep-scan appendix:** full-code digests of Strata's 13 core `.cpp` files + the header sweep live in
`docs/deep_scan.md` (read 2026-12-26/27). Its CRITICAL findings are already woven into §1, §2, §2.2, §5,
§7.3–§7.4, §8 and the rows below; the appendix holds the rest and does NOT extend this plan.

Single source of truth for task order and status. Ordered by dependency (each row unblocks the next).
Detailed specs stay in the sections named. All work follows the execution rules (§11 footer). Status legend:

**What "port" means (owner ruling, 2026-12-27):** every row below that says port/replace is a FULL
ARCHITECTURAL change, done as re-structuring, NOT mix-and-match. The flow switches to the new form
completely; the old form is RETIRED (marked OBSOLETE, no longer called) and may stay in the tree only
as un-referenced code until that row's parity gate passes, then it is deleted. Wiring new kernels into
the old data flow, or keeping both flows live behind a switch, is NOT a port.

**Compile rule for every row that instantiates `src/cuda/mmq_port/` kernels (1.2, 1.3, 2.1, 2.3 — found
by §23 row 1.1, 2026-12-27):** the solution-wide `FastMath=true` (fnx.common.props) breaks the q8_1
activation bit contract pinned by `act_q81_selftest` — `127.0f/amax` and `1.0f/d_inv` lower to bare
`MUFU.RCP` + FTZ (SASS-proved; D4 `d` off 1 ulp, denormals flushed). Any NEW engine TU that compiles
those ports must carry per-CudaCompile `-prec-div=true -prec-sqrt=true -ftz=false` (same mechanism as
gdn_ab, src/core/fnx_core.vcxproj:58). Row acceptance runs must show `act_q81_selftest` PASS in the
fnx_ktest output — it is the guard that the flags are actually present.
DONE = committed & verified; PARTIAL = exists, needs the listed change; NOT-STARTED = analysis done, code not written.

| # | Task | Current status | Expected gain (measured basis) | Where to look (Strata source) |
|---|---|---|---|---|
| 1.1 | **Activation contract fixed: q8_1 everywhere** (docs §16.1, §17; `quantize_act` rules; parity test style = tests/prefill `prefill_ws_parity`) + **loader metadata-contract test vs `fn_ista_iq3_s.json.gz` fixture (§18.6 — no raw GGUF opens)**; + settings-register generator+test with the first ULTRA_* switches (§18.5 #4)| **DONE (second pass, 2026-12-27; Progress.md "row 1.1 DONE")**: q8_1 contract test re-landed as `apps/fnx_ktest/act_q81_selftest.cpp` (host scalar reference reproduces `quantize_mmq_q8_1` BYTE-FOR-BYTE, all 3 ds-layouts, exact sum trees) and runs inside `fnx_ktest` on every build; metadata fixture checker `tools/meta_fixture_check.py` PASS vs fn_ista_iq3_s.json.gz (67 kv + 1223 tensors exact); `tools/settings_register.py` gen+--test PASS (180 FNX_* names) | zero-cost correctness lock; unblocks 1.2/2.1 mixing CPU/GPU experts | `src/kernels/cuda/quantize_act.cu` + `quantize_act_parity.cpp`; `src/prefill/moe_ws.cu` (activation blocks) |
| 1.2 | **Prefill MoE = the FULL §6.3 pipeline — all 5 items are the row (owner audit 2026-12-28: the row must enumerate §6.3, pointers don't gate):** (1) `moe_grouped_layer` MMQ branch: q8_1 planes via `quantize_mmq_q8_1` (ids = row→token), per-group ids/bounds incl. bounds pad-skip, device-side dst; (2) group-scratch + sub-range semantics (`FNX_MQ_CAP` rows cap; bounds sub-tables); (3) **gather-ahead: ping-pong pools + copy stream + a DEDICATED pinned-host ISSUER thread; the WHOLE group's blobs in ONE gather launch, ONE wait on the group's last streamed copy, ONE event release (slot→event); the kernel-launching thread never blocks behind host blob reads; `quantize_scatter` = one quantize per token** — this is the 60× lever ("serialization removal", §6.3); (4) **direct-in-place for resident experts: 16-param host table + select chain (`mul_mat_q_tab_case`), ZERO gather, `FNX_MQ_DIRECT=1`**; (5) all rows on device, no CPU split; (6) **prompt LOAN + REFILL mechanism** (the §6.4 `loan` MECHANICS: prefill borrows the expert cache's TAIL slots for its buffers — keep 128, ≤`PREFILL_LEND_PCT` 85% — and REFILLs them after the prompt; PULLED FORWARD from 1.3 by owner order 2026-12-29: item 4 cannot function while the cache and the prefill borrow share one slab — full cache leaves no room for the chunk-512 MMQ borrow (~420 MB); Strata's prompt path ALWAYS runs with a loaned cache: `generate.cpp:977` "borrows the top expert-cache slots and REFILLS them after the prompt (default)", `refill_issue/refill_wait` 18304-18370, their log shows 491→421 slots per prompt). Reuse tests/cuda `prefill_fused_iq/grouped`, tests/prefill | **DONE (closed 2026-12-30 02:20, all six items verified in BOTH `FNX_MQ_DIRECT` modes; full evidence + commit list in Progress.md "§23 row 1.2 STATUS: CLOSED" and "T6 CRASH #3 + A/B LEG + RESULT"). Historical build log: items 1, 5 BUILT & VERIFIED (f05188a: test_long 110.3 tk/s, zero fallbacks); item 3 BUILT & COMMITTED (2ddd0c0 T3 v2: dedicated ISSUER thread + device ring + ONE gather launch + ONE wait + ONE event; `quantize_scatter`; ktest case_f) — correctness PASS, perf 69-73 tk/s because the ALL-gathered path stages every pair; item 4 CODED (T4: blob cache `moe_down_alloc3`, direct walk + pointer tables; `FNX_MQ_DIRECT` default = 0 per Strata default, owner order 2026-12-29 "always follow Strata defaults" — mechanism built+tested, env=1 A/Bs it; ktest case_g tab==gather BITWISE all 8 pairs; engine logs "prompt MMQ reads resident... 48 of 48", moe-graph SELF-CHECK exact) but it CANNOT ENGAGE during a prompt until item 6 exists (cache and MMQ borrow share the slab; the cache build is deferred past the last chunk); item 2 BUILT & VERIFIED (2026-12-29 audit: `group_cap_rows` = verbatim port of their rule; sized at borrow AND walk; the range loop split real groups during the T3/T4 `test_long` runs — correct ids; ktest case E pins the pattern; `FNX_MQ_CAP` = their test knob ported. NOTE: Strata's shipped config runs GROUP_SCRATCH ON + DIRECT OFF (their rule: direct ⇒ scratch off, `prefill.cpp:2146` — we obey it: direct sizes cap=ncr); the plan mandates DIRECT=1 (item 4), so both paths are live and A/B-able via `FNX_MQ_DIRECT`/`FNX_MQ_CAP` at the T6 gate); item 6 BUILT & VERIFIED 2026-12-30 (T6: startup pre-fill 1278 from calibration profile, tail-LEND keep-128/85%, REFILL same slots one-wait 13.5 ms; test_long 3416 tok exit=0: "48 of 48" direct manifest before chunk 1, lend 146/keep 1132, mmq-direct counters every chunk, ids coherent; DIRECT=0 A/B leg walks 48/48 after the dmask null-read fix - Progress.md CRASH #3). Fixed-512 perf: 74.8 tk/s; the 500+ gate is owned by row 1.3 (chunk auto-policy + layer-major walk), §24.1 ceiling analysis. §23 per-TU IEEE-flag rule ACTIVE** | prefill 18.6 → 500-900 @4K (published 3060 box: 569-803; our GPU ≈2× its dense class) | `src/prefill/prefill.cpp` (orchestrator), `src/prefill/moe_fused_iq.cu`, `src/kernels/cuda/native_moe.cu` (grouped), `include/strata/prefill/routed_stream.hpp` |
| 1.3 | **Chunk policy auto + layer-major walk + prefill attention TC** — port `switch_point/stream_floor/equal_cut/share` rules (the `loan` MECHANISM moved to row 1.2 item 6, 2026-12-29 dependency fix — 1.2's item 4 and the pulled-forward chunk rule both need it; 1.3 keeps only its auto-policy part: when/how much to lend + the chunk scan) AND the `lm_run` layer-major walk rule (their small-cache-card default = our card class — owner 2026-12-27: NOT optional, see §24.1 wording); PLUS the prefill-attention tensor-core path (`qsa_prompt_attn` + `PROMPT_ATTN_IMMA`) and indexer radix-select + `topk_512` EXACT top-k (§15 Tier-1 names these as V9-1/V9-2 acceptance items — added to a row by the 2026-12-27 audit; they had none) + THEIR unit tests (§20) | NOT-STARTED (rules fully transcribed §16.1); §23 compile rule for its q8_1/IMMA TUs. **Plan-of-record verified 2026-12-30 (Progress.md "R1.3 PLAN v1.1/v1.2"): Strata's own log CONFIRMS the small-card path runs on our exact class — `strata-iq3_s.log:19915` auto-took chunk 1792 + layer-major ("from two chunks"), engine sets `STRATA_PREFILL_LAYER_MAJOR=1` itself (generate.cpp:11715) → `lm_by_default_`=false → effective constants margin **96 MiB**, super-chunk target **8192**, min 2×chunk, R-in-pinned on 8GB (log lines 19946+: super-chunks 3584–7168 at 257–456 MiB free, 1143–1185 t/s on 21–37K prompts = the band below); short/image prompts auto-decline to chunk-major (named declines in log). Per §11/§14 opt-in rule: equal_cut + share_own + loan-tail = rule+test port ONLY (no wiring, no knob); KV_GROW not wired. Our engine needs no separate streamed walk: at T≥1024 routing coverage ≈100% ((1-10/512)^1024≈1e-9) and the issuer already walks blobs ascending. QSA device planes + ws mirror already cover the PA path (gemv_quant.cu:14327). EXEC ORDER A(rules+auto-chunk)→C(PA-TC)→D(indexer)→B(LM walk)→E(defaults+cleanup), gate 500+ tk/s after A/C, full band with B** | long-prompt 900-1800 @32K (3060 820; 2×4060Ti 1917; chunk IS the 8GB lever §21); port their built-in constants verbatim as our starting values: lend cap 85% (`PREFILL_LEND_PCT`), layer-major margin 96 MiB + super-chunk target 8192 (`PREFILL_LM_MARGIN_MIB`/`PREFILL_LM_TOKENS` defaults — the small-card path SETS `STRATA_PREFILL_LAYER_MAJOR=1` itself (generate.cpp:11715), so `lm_by_default_`=false and 96/8192 are the values in force for our class; their log lines 19915+ prove it runs on 8GB-class VRAM, R in pinned RAM, 1143-1185 t/s; verified 2026-12-30), kv-grow init 16384 (`KV_GROW_INIT` — their opt-in KV-grow system, we have none; NOT wired in 1.3 per §11/§14 opt-in rule 2026-12-30) | `include/strata/prefill/{switch_point,stream_floor,equal_cut,loan,share_own,plain_floor,staged_fo,staged_group,fit_out}_rule.hpp` + `tests/prefill/` |
| 1.4 | **VRAM budget for chunks**: head-alias during prefill (PREFILL_HEAD_ALIAS §21) + NV chunk ceiling review (their sm_86 allows 32K chunks §15) | NOT-STARTED | +30-100% prefill on long prompts by chunk size alone (their table §21) | `src/prefill/prefill.cpp` (chunk sizing), `src/program/generate.cpp` (`--prefill-head-alias`, VRAM probe), `src/core/graph.cpp` (allocations) |
| 2.1 | **Decode experts GPU-first**: resident-first scheduling + transport overlap + `EXPERTDEC` shared-mem activation staging + CPU_IQ_ALL_EXACT1 CPU twin; **pool wake protocol + host-core pinning + shared activation = §7.3 item 5 (deep-scan `pool.cpp`)**; **kill the `stg` tier** = `pcie_mode kernel|direct` share, port `pcie_share_rule` verbatim (§7.3 item 3); **on-device router** (`native_router`/`router_top10`, exact tie/argsort semantics — §15 Tier-1, required by 2.3's split point); **dense activation split per §4** (Q8_K activations for Q/K-quant projections, BF16 for ssm_alpha/beta — `s2_gemv_q8`/`bf16_gemv` parity = §4 1b); §23 compile rule for its q8_1 TUs | PARTIAL: P11-C GPU-priority decode done (30.5); staged-activation kernel NOT-STARTED | decode 30.5 → 35-38 (AVX2-box evidence +14.8% §22.2; extra verify row 60%→<10% §21 EXPERTDEC) | `src/kernels/cuda/iq_kernels.cu` (`expdec_gu_kernel`), `src/kernels/cpu/native_expert.cpp`, `src/kernels/cuda/native_moe.cu`, `src/core/expert_source.cpp`, `src/core/pcie_share_rule.hpp`, `src/kernels/cuda/router_top10.cu` + `native_router.cu`, `src/kernels/cuda/s2_gemv_q8.cu` + `bf16_gemv.cu` |
| 2.2 | **sm_86 default switch set ported** (§15 nv_defaults table): SIDE_MIXER, ATTN_DAILY, GR_UP75, GU_SWIGLU fused epilogue, QSA_ROWS, B6_MMVQ_ROWS | NOT-STARTED (each = measured kernel, files+parity tests listed in §15) | +14.6% decode stack (their 3060 measurement; each switch drop-one-verified) | `src/core/nv_defaults.cpp` (table) + impls: `src/kernels/cuda/qsa_select.cu` (QSA_ROWS), `qsa_decode_attn.cu` (ATTN_DAILY), `iq_kernels.cu:2874` (GU_SWIGLU), `gr.cu`/`native_moe.cu` (GR_UP75/SIDE_MIXER), `native_mmvq.cu` (B6 rows) |
| 2.3 | **Two graphs per layer at the router** (P11-D finish §7.4) — REBUILD per §16.8 (why P11-H failed): one kWindowMaxT constant, ONE `MT`-sized buffer set for all T, on-demand capture of `[variant][T]` (ONE variant), `instantiate_evicting`, two graphs + `CB=2+MT` pinned row format, nothing baked, next-stage capture hidden; **§7.4 deep-scan guards apply (decision-once-in-Launch, scale-matched hit quantizer, zeroed hit rows, hit_poke, stuck-flag watchdog)** | PARTIAL: GDN/conv/norm/HC graphs exist; router-session graph NOT-STARTED | remove ~19 ms/token host overhead → 35-37 unspec'd decode (their GPU: 35.7 Appendix A) | `src/core/session.cpp:226` (two-graph capture), `include/strata/core/graph.hpp` + `src/core/graph.cpp`, `host_graph_launch.hpp`, `src/core/verify.cpp` (window graph + doorbell/zero-doorbell), doorbell kernels `src/kernels/cuda/elementwise.cu`; full rules §2 REQUIRED |
| 3.1 | **Spec: suffix drafter + controller + window rules** — port `src/spec` (suffix_drafter.cpp, controller.cpp, draft_policy.cpp, window_rule) + their tests (§16.3); hard rules: position-keyed RNG (§16.7.2), full-vocab draft sampler first (subset = later §24 gate, §18.5 #2); the MTP-vs-lookup chooser is `draft_policy.cpp` (expected-committed-tokens-per-ms learner) — also port its FIXED-COST-TABLE pattern (their measured-cost EMA changes window choice between runs, i.e. changes tokens; a frozen table keeps runs reproducible); do NOT port SPEC_ADAPT/SPEC_COST as defaults — on sm_86 they are OPT-IN ONLY (0.2.15 A/B did not reproduce their gains, nv_defaults.cpp:196-200); `window_rule` dprob gating is what we port| NOT-STARTED | ×1.5-2.5 served decode (their 35.7 on our GPU with spec 4, 25/55 accepted) | `src/spec/suffix_drafter.cpp`, `controller.cpp`, `draft_policy.cpp`, `draft_policy_test.cpp`, `window_rule_test.cpp`; accept path in `src/core/verify.cpp` |
| 3.2 | **Verify-window kernels multi-row**: B6_MMVQ rows table for OUR card (`b6_mmvq_bench` + `mmvq_il_parity --emit-table` §21), EXPERTDEC verify rows, conv-state rollback slots (§4d); row format per §16.8 #5: `CB=2+MT` pinned, `-1`-terminated; state commit accepted-rows-only| NOT-STARTED (method fully documented) | makes drafts nearly free; reaches 60-70 target with 3.1 | `src/kernels/cuda/native_mmvq.cu` (`kIlRowsShared` table), `src/kernels/b6_mmvq_bench.cpp`, `src/kernels/mmvq_il_parity.cpp`, GDN conv rollback: `src/prefill/gdn_chunk.cu` + qwen4exp §4d |
| 4.1 | **Cache policy fidelity**: adaptive admission every-turn + page-cache cap + ADAPT_LAG=2 semantics (no NOWAIT) + hit-rate logging; + expert-profile pre-load & periodic save (§18.5 #1, `make_profile.py` format, version mismatch = hard error); ADAPT_LAG rule = §16.7.3 reference| PARTIAL: P11-Adapt E2 adaptive exists; lag/cap/logging missing | hit-rate 36%→48% (their 36.5% log Appendix A vs F10 target §7.5) → +2-5 t/s | `src/core/expert_cache.cpp` (adaptive+lag+logging), `src/core/expert_source.cpp`, `include/strata/core/auto_cache.hpp`, `page_cache_drop.hpp`, `pcie_share_rule.hpp`; memory/arena rules = §1 (`pinned.cu`, `pin_budget.hpp`) — CRITICAL |
| 4.3 | **KV sizing decision with data**: kv-resident cell count vs the OVERFLOW line (84% hit, 8.8 GiB from RAM at 4096 cells §Appendix A); VRAM_ELASTIC pattern for co-tenants | NOT-STARTED | removes long-context decode cliff (19→35 t/s range seen when starved) | `src/kernels/cuda/kv_stream.cu`, `include/strata/core/kv_grow_rules.hpp`, `src/core/session.cpp`; elastic pattern: `src/program/generate.cpp` (`--vram-elastic`) |
| 5.1 | **Conversation/prefix cache + serve contract** (§9) + tail/message-boundary checkpoint policies (§21 docs) + async checkpoint; implements §9.3 lifecycle (4 end states, flag-cancel at window boundaries) + positional-vs-recurrent state split (§16.7.3); + the §9.2 API contract for ultrallm.exe (real 262148 context in `/v1/models`, usage-in-stream, tool-call rounds, fit_max_tokens) + sampler chain-order parity (§15 sampler note) — §14/§15 name these V9-7 checklist items; row added by 2026-12-27 audit| NOT-STARTED | OMP TTFT 40s+ → 0.8-2.5s on warm turns (their serve log: 53K prompt = 53.4K reused) | `src/core/conversation_state.cpp`, `conversation_file.cpp`, `conversation_snapshot.cpp`, `include/strata/core/conversation_cache.hpp`, `src/program/message_boundary_test.cpp`; validation: `conversation_validation_test.cpp` |
| 5.2 | **KV_PREFETCH second-stream upload during prefix restore** (KV_PREFETCH §21) + **KV unstage-DMA for prefill appends (§4 KV row / kv_host_dma.hpp — CUDA default; staging pool required)** | NOT-STARTED | cuts long-history restore time ≈ half; unstage-DMA removes ~50 us/prompt-token host stores on streamed layers | `src/kernels/cuda/kv_stream.cu` + upload ordering in `src/prefill/prefill.cpp`; `kv_unstage_to_host` (kv_host_dma.hpp) |
| 5.3 | KVA option evaluation (state-only late layers; needs accuracy gate + owner) | PARKED-V9-X candidate | big cold-TTFT lever if accuracy passes | `src/prefill/kva_test.cpp` + KVA branch in `src/prefill/prefill.cpp` (`STRATA_KVA*`) |
| 6.1 | **ultrallm-vision helper** (port tools/vision own-tower §19; SVE1; mrope table; GENI splice) | NOT-STARTED (design+assets complete §18/§19) | image Q&A feature; zero text-path cost | `tools/vision/strata_vision.cpp` + `tools/vision/own/` (§19.2 file list); engine hooks: `src/program/generate.cpp` (`--vision`, GENI), `include/strata/kernels/mrope.hpp` + `src/kernels/cuda/rope.cu` (position table read by rope kernels) |
| C.x | **Cross-cutting (not a sequence row — runs continuously across ALL rows above and below)**: §22.3 bench tables per phase (standard-v1 prompts §22.1); parity-first test reuse (§20); Progress.md notes; + PTX spill gate (§18.6 pattern), quant-quality on THEIR corpus (§18.5 #3), q4geo-synth unit tests, settings-register mechanism| harness PARTIAL (bats exist; bench md tables + standard-v1 feed NOT-STARTED) | measurable acceptance every step | `bench/prompts/standard-v1/` + `bench/bench_vs_llama.py` (method); `tests/` per subsystem (§20 map) |
| 7.1 | **AFTER engine complete: mine ik_llama.cpp (reference engine #2, header)** — fused CPU-MoE kernels, fused delta-net, Q8_K_R8-style repack, MTP verify path — port ONLY what still beats our finished code | NOT-STARTED (post-par by design) | unknown; expected CPU-tier + spec leftovers (bars in §25.1) | https://github.com/ikawrakow/ik_llama.cpp PRs #1315 (delta-net), #531/#533 (CPU PP repack), #2369 (MTP); ours: kernels/cpu/*, spec verify path |

Dependency edges: 1.1→1.2→1.3→1.4 (prefill line); 1.2 kernels → 2.1 → 2.2 → 2.3 (decode line); 2.2+2.3 → 3.1→3.2; 2.1 → 4.1→4.3; 1.3+4.x → 5.1→5.2; 2.3 (graphs stable) → 6.1.
Ordering clarifications (2026-12-27 audit): 4.1→4.3 depend only on 2.1 — land them BEFORE 3.1's acceptance
measurements (spec gains must be measured at a realistic hit rate; 2.3's wall target assumes their cache
behavior); 1.3/1.4 may interleave with the 2.x line once 1.2's kernels are merged (no dependency between them).
GLOBAL CONSTRAINTS applying to EVERY row above: §1 arena-pinning rules (reserve order, no alloc after pin) and
§2 **ALL CODE IS CAPTURE-SAFE** (every kernel/launcher must be graph-capturable; parity tests run in captured form).
Owner decisions already made: V9-8 is final; ESP/control vector, MTP/DFlash2, pack format, VMM KV stay parked (V9-X).

## 24. Optimization candidates found on the web (2026-12-26 web sweep; details + links for later visits)

RULE OF USE: everything here is a CANDIDATE, not plan-core. Each must pass a `ktest` micro-bench A/B on this
box (method = §22) before entering any phase. None may violate §1/§2. Links kept for later deep visits.

### 24.1 Prefill (prompt processing)
- **Few-row MMQ for small M (verify windows, small GEMMs)** — llama.cpp merged "CUDA: few-row MMQ for BS
  2-24" (Nov 2026): int8 tensor-core MMQ path extended down to tiny batch sizes instead of falling back to
  per-row kernels. Exactly the shape of our multi-row verify windows (B=2..8) and HC small matmuls; pairs with
  our §16.6 few-row `mmvq_moe` plan. Related: sglang "use MMQ from 2 rows" routing rule (PR #43427) — their
  threshold logic for choosing GEMV vs MMQ per row count, worth copying as our kernel-selection table.
  Candidate AFTER the single-row `mmvq_moe` is parity-clean.
  Links: https://github.com/ggml-org/llama.cpp/pull/31533 , https://github.com/sgl-project/sglang/pull/43427
- **i-quant → Q8-tile MMQ is the right shape (third-party proof + a MoE MMQ to study)** — sglang issue
  #35019: engines WITHOUT an MMQ-equivalent for i-quants run prefill 4-6x slower on the same weights
  (matches our §3 18.6 vs 922 gap exactly); sglang then ported llama.cpp's MMQ for EIGHT i-quant types
  INCLUDING dense + MoE paths (PR #36122) — a second, recent implementation of exactly our `mmvq_moe`
  problem; worth skimming for their MoE MMQ organization vs ours. llama.cpp's own path started with
  IQ4/IQ2/IQ3 MMQ (PR #8278) and MMVQ coverage (PR #14858).
  Links: https://github.com/sgl-project/sglang/issues/35019 ,
  https://github.com/sgl-project/sglang/pull/36122 , https://github.com/ggml-org/llama.cpp/pull/8278 ,
  https://github.com/ggml-org/llama.cpp/pull/15504
- **Kernel-fusion campaign + concurrent streams (ordering reference)** — the llama.cpp CUDA token-generation
  campaign (discussion #17621 + fusion PRs: add-chain fusion, add+RMSNorm fusion, general GEMV bias/GLU
  fusion): their biggest TG wins came from fusing CHAINS (norm+add+activation into the GEMV epilogue) and
  from independent-stream concurrency, with the caveat that fusion gains shrink as you approach the bandwidth
  wall. Matches our §15 epilogization doctrine; use their ORDER (adds→norm→GLU fusion first).
  Links: https://github.com/ggml-org/llama.cpp/discussions/17621 ,
  https://github.com/ggml-org/llama.cpp/pull/16715 , https://github.com/ggml-org/llama.cpp/pull/15631
- **INT8 prefill attention (SageAttention line)** — INT8 QK^T with per-row/per-block requant gives ~2× the
  FP16 MMA rate on Ampere consumer cards (their bench suite covers RTX 3090; on sm_86 the Triton kernel is
  the supported path). At 262K context prefill attention is a large slice of PP time; our `attention_causal`
  is FP16 flash-style. CANDIDATE: INT8-QK prefill attention behind strict parity (this is logits — must clear
  the §11 parity yardstick; keep FP16 fallback). Related: a FlashAttention-style kernel that reads **INT8 KV in
  place** on sm86 (Ampere/Ada) — would pair with the Q8-KV plan (V9-5, §7.3).
  Links: https://github.com/thu-ml/SageAttention/blob/main/bench/README.md ,
  https://github.com/noon-at-cgn/pth-flash-attn , https://ollie.academy/curated/flash-attention/sageattention-int8-fp8
- **W4A8/W8A8 prefill field report on RTX 3090 (sm_86, WSL2)** — confirms int8-activation stacks help on our
  exact GPU class but modestly (+6.3% e2e measured; +9-13% on Q4/Q6 paths), vs much larger gains on datacenter
  cards — keeps expectations honest for any W8A8 experiment we try.
  Link: https://github.com/syv-ai/HyperQwen/issues/62

- **Layer-major prefill (super-chunk; their `lm_run`, full scan 2026-12-27) — PLAN CORE, ported in row 1.3
  (owner 2026-12-27: not a candidate — their engine runs this walk BY DEFAULT for small-cache cards, which is
  our class: Appendix A "small expert cache … from two chunks, the layer-major walk (chunk 1536 tokens)"; the
  1,416–1,530 t/s prompt lines were produced this way. Parity baseline = Strata's own outputs, which use LM
  for big prompts; chunk-major stays our internal A/B reference only.** Mechanics below — what row 1.3
  implements:
- **Layer-major mechanics (super-chunk; their `lm_run`, full scan 2026-12-27)** — read a super-chunk
  (default 8K, rule-on 32K) LAYER BY LAYER: per layer, prefetch all non-resident expert blobs on
  host threads while the sub-chunks' attention halves run, run attention+router+shared for every
  sub-chunk (FFN write deferred into the accumulator), then run that layer's experts ONCE for the
  whole super-chunk: each expert blob crosses PCIe exactly once per layer instead of once per chunk
  (8× traffic cut at 8K/1K), one host grouping over all rows, results scattered per token
  (`moe_scatter_add` + weighted tables); super-chunk R rows live in pinned host (ping-pong on the
  copy stream) or VRAM when they fit. Expert sums accumulate in group order (FP32) — their normal behavior,
  matches their outputs; our internal chunk-major↔LM A/B must only explain deltas, not gate LM itself.
  What remains CANDIDATE here is tuning beyond their shipped defaults: super-chunk size beyond their
  defaults, R-in-VRAM thresholds beyond the rule. Full digest: deep_scan prefill.cpp.
- **Routed stream (copy-on-demand for streamed experts, `STRATA_PREFILL_ROUTED_STREAM`)** — issuer keeps
  ≤16 copies queued ahead of the link; each layer's host grouping publishes its counts; entries not yet
  issued that NO token of the chunk routes to are dropped before copying (same bits, less PCIe). Needs
  our grouping to run before the copy walk passes that layer — natural once §6.3 ordering lands. Candidate
  census after V9-1 (their gate metric: `experts_streamed` MB drop at equal tokens).
- **GDN chunked prefill (their `gdn_chunk.cu`, FlashQLA-style)** — cumsum→kkt→fwd over 64-token chunks with
  dense matmuls replacing the serial recurrence (written FP32; their `GDN_TC` variant needs 122 KB smem/SM =
  N/A for our card; the plain FP32 `gdn_chunk` form is what to ktest at our SM/smem budget — method §16.1).
  GDN phases are a visible slice of a 32K census (§6.1).
  Candidate after 1.3 (prefill ≥ bar first). Source §16.1; their harness: `tests/gdn/gdn_fixture.hpp`.

### 24.2 Decode + MoE cache
- **llama.cpp MoE cache = independent convergence on Strata's design** — their current `-cmoe`/`--moe-cache-*`
  system (hot experts resident for decode+spec; cold uploads; new HYBRID mode: profiled-hot on GPU, cold
  computed on CPU; plus a `--moe-cache-audit` JSONL recording hit rates, resident ids, transfer cost per run).
  Two things to COPY: (a) the hybrid mode's split matches our V9-3 targets; (b) the AUDIT JSONL artifact — a
  machine-readable per-run cache report beats log-scraping for our §22-style A/B harness.
  Links: https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md ,
  https://github.com/ggml-org/llama.cpp/pull/30594 , https://github.com/ggml-org/llama.cpp/pull/30966
- **DAOP: predictive expert pre-calculation** — overlaps the NEXT layer's expert transfer one layer early
  (choose-and-prefetch one layer ahead, hide transfer behind current compute). Our V9-3 overlap only covers the
  CURRENT layer. CANDIDATE after V9-3: one-layer-early router prediction (cheap on device; risk: wrong
  prediction evicts something hot — needs the §14 admission stats to guard).
  Link: https://arxiv.org/abs/2501.10375
- **HybriMoE: importance-based residency instead of frequency-only** — keeps experts resident by offline-profiled
  IMPORTANCE (activation magnitude), not just hit frequency; big simulated gains on hybrid boxes. We have the
  asset already (`moe_expert_importance.npz`, §14). CANDIDATE experiment for §23 row 4.1: seed the cache
  admission policy with the importance profile for the first N turns, then let frequency-LRU adapt.
  Link: https://arxiv.org/abs/2504.05897
- **KTransformers (paper + code)** — the CPU/GPU hybrid MoE design: GPU keeps attention + shared experts,
  CPU computes routed experts with repacked q4_K_8x8×q8_K GEMM (AVX-512 on Xeon). Transferable = the POLICY
  (what stays where, prefill splitting, overlap); their CPU kernels need ISA we do not have, but the repack
  panel shape matches 24.4 item 1.
  Links: https://arxiv.org/abs/2508.00673 , https://github.com/kvcache-ai/KTransformers

- **Foresight swap slots (`STRATA_FS_SLOTS`, generate.cpp 9613/13770, opt-in)**: a pinned pread staging
  ring so the expert look-ahead prefetch ALSO works for experts that are pinned-RAM-resident (not just cached
  ones): gathers land in FS slots instead of racing the arena. Cheap memory, hides pread latency ahead of the
  router. Gate against our look-ahead gather in row 2.1 with ktest/bench before adopting.
- **Elastic K/V via VMM borrowing cache slots (their `--kv-grow`, generate.cpp scan 2026-12-27)** — the
  262K-context K/V pools (≈3.35 GiB at int8 incl. drafter) reserve VRAM the cache needs; instead map
  physical VMM chunks only for cells a request reaches; growth takes whole chunks from the expert
  cache's cool slots below the prompt loan (floor 128 slots, 8192-cell steps, heat-ranked swap keeps the
  hotter expert), short requests hand chunks back and slots refill from the profile. Addresses NEVER move,
  so captured graphs stay valid — direct fit for §7.4 + §9.1 and the long-context cliff noted there.
  Same machinery also gives runtime cache resize between requests (`VRAM [mib]`, segments; evicted slots
  become ordinary CPU misses).
- **Cache sizing math + fill policy (their driver scan)** — (a) admission FILL is the policy: rank-order
  fill once at startup until full, PER-LAYER admission so one hot layer cannot starve the rest; advise/
  read-ahead 256 pairs, unbuffered reads batched 64; (b) held-fraction coverage model H(f)=1−(1−f)^3
  fits their measured hit mass vs slots (power-law fits are rig-specific — reuse the CURVE, not their
  numbers) to price cache-vs-KV-vs-buffers trades; (c) after fill, release VRAM-held pairs' pages from an
  mmap arena and prefetch the non-held ones. Our profile tooling (row 5.x) must guard their trace
  off-by-one: the pool adapter advances `layers` as it consumes — capture the layer index BEFORE the
  dispatch consumes it, or bounds-check.

### 24.3 CUDA graphs
- **Conditional graph nodes (CUDA 12.4+)** — IF/WHILE/SWITCH-style conditional nodes: the 48-layer loop and
  router-dependent branches can live INSIDE one device-side graph, removing per-layer graph launches AND the
  doorbell round-trips for device-decidable branches. This is the endgame form of our V9-4 session graph.
  MUST verify sm_86 support on our installed driver in ktest before designing on it (docs gate on CUDA 12.4+;
  the blog demos CUDA 12.4-12.8).
  Links: https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-device-graph-launch/ ,
  https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-device-graph-launch/ (conditional
  nodes section) , https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#graph-conditional-nodes
- **Graph launch cost vs graph size — two directly relevant findings** — (a) NVIDIA: newer CUDA/driver does
  CONSTANT-TIME launch for straight-line graphs (and faster instantiation); (b) llama.cpp "chunk graphs to
  amortize graph launch" (ORippler idea, merged): launch cost scales with graph node count, so chunked
  per-layer graphs beat one mega-graph for TG. Our §2 two-graphs-per-layer choice matches (b); run our own
  launch-vs-size micro (their style) to pick chunk granularity for 48×48. NOTE: their numbers say multi-GPU
  unchanged — relevant only if split-KV ever lands.
  Links: https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/ ,
  https://github.com/ggml-org/llama.cpp/pull/30804 , https://github.com/ggml-org/llama.cpp/issues/6763
- **Device-graph launch (half host launch overhead)** — launching a graph from device code ≈2× cheaper launch
  than host, but device-graph management constraints (stream, upload) are strict. Only worth revisiting if the
  §22 doorbell structure ever moves fully on-device (see conditional nodes). Note only.
  Link: https://developer.nvidia.com/blog/enabling-dynamic-control-flow-in-cuda-graphs-with-device-graph-launch/

### 24.4 CPU (Ryzen 5000 = Zen 3: AVX2 + BMI2, no AVX-512, no AVX-VNNI)
- **8x4 repacked-panel GEMV/GEMM for AVX2 (top CPU candidate)** — llama.cpp PR #35890 "add AVX2 q4_K_8x4 and
  q8_K_4x4 repack kernels" (opened Dec 2026; the 8x8 repack infra it builds on is upstream in
  `ggml/src/ggml-cpu/repack.h/.cuh` — see also the VNNI upgrade #33343): interleaved 8xN weight panels remove
  per-subblock shuffle work from the inner loop on plain AVX2. Directly transferable to our `iq3_gemm`/CPU-tier
  GEMV (IQ3_S = superblocks of subweights; same nibble/8-bit unpack structure). Must dump-and-verify against
  current `ggml_vec_dot_iq3_s_q8_K` output (FMA order!).
  Links: https://github.com/ggml-org/llama.cpp/pull/35890 ,
  https://github.com/ggml-org/llama.cpp/pull/33343 ,
  https://github.com/ggml-org/llama.cpp/pull/35845 (separate PR: kills `vpsignb` in the AVX2 Q4_K GEMM via
  amortized shifted-sum, their title claims +6-17% PP — same class of instruction diet for our kernels)
- **BMI `pdep` is microcoded and slow on AMD Zen before Zen4** — llama.cpp hit exactly this in the IQ1_S
  AVX2 dot (`_pdep_u64` for grid-index extraction = microcoded on Zen), and special-cased AMD. AUDIT ACTION
  for us: grep our AVX2 i-quant kernels for `_pdep_u64`/`_pext_u64` — IQ3_S code uses the same bit-trick
  style; if present, replace with table-based decode on Zen targets.
  Link: https://github.com/ggml-org/llama.cpp/pull/33293
- **i-quant AVX2 GEMM panel (`block_iqp_x8`)** — llama.cpp's AVX2 i-quant GEMM path uses 8-row weight panels
  with per-row float dequant factors + int32 bias (`ggml/src/ggml-cpu/llamafile/sgemm.cpp`, `block_iqp_x8`) —
  same structure we should mirror for CPU-tier expert GEMM when B>1 (multi-row verify on CPU). Start reading
  from that file's `block_iqp_x8` / `iq3_mm` code rather than an issue thread.
  Link: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/llamafile/sgemm.cpp
- **Decode CPU thread discipline** — community baseline + thread-flag docs agree: beyond physical cores (or
  ~4-8 threads on small cores) bandwidth-bound decode REGRESSES; prefill scales further with more threads.
  Rule for us: separate thread counts for CPU-tier decode workers vs CPU prefill participation; pin to cores
  (we have no SMT here, but workers compete with the main thread — same lesson).
  Links: https://www.multigrid.ai/learn/llamacpp-threads-flag ,
  https://github.com/MrLordCat/llama.cpp-rdna-lab/blob/master/docs/research/cpu-perf/D078_CPU_BASELINE_AND_HOTSPOTS.md

### 24.5 GEMM vs GEMV doctrine (external confirmation + one paper to read)
- **Flat-GEMM/GEMV doctrine page** — clean statement of what §15 already encodes: decode kernels are judged by
  achieved memory bandwidth while streaming W; M=1 needs no tensor cores; multi-row only matters when we
  deliberately grow B (verify windows, drafts). Good citation for the plan's kernel-selection table.
  Link: https://mseyfi.github.io/llm-vlm/inference/linear-operators-gemm-gemv-and-flat-gemm.html
- **Quantized GEMV via tensor cores (journal paper)** — dequant→int8 MMA GEMV designs incl. Ampere
  mma.int8 analysis — same mechanism as our `mmvq`/`mmq`; useful for the "when does tensor-core GEMV beat
  CUDA-core GEMV" crossover question (their crossover: model must not be fully L2-resident).
  Link: https://link.springer.com/article/10.1007/s11227-025-06993-6

### 24.6 Speculative decoding
- **EAGLE-3 (NeurIPS 2025)** — feature-level drafter with multi-layer feature fusion + "training-time test";
  the strongest published drafter line to date (their paper reports up to ~6.5× over vanilla decode on
  favorable workloads). NOT free for us: requires a trained head on this model — V9-X material ONLY (same
  slot as MTP/DFlash2). If a compatible head ever exists, plug it into the §8 drafter interface, nothing else.
  Links: https://arxiv.org/abs/2503.01840 ,
  https://proceedings.neurips.cc/paper_files/paper/2025/hash/c7b5a35ea35ee5a24262654427770575-Abstract-Conference.html
- **"Far, Not Long" — spec acceptance collapses at long context** (Dec 2026): measures why draft acceptance
  falls off on long contexts and fixes it ("FreeLong") — EAGLE 1.7→2.0× recovered. CRITICAL for us: our OMP
  use is 262K context; §23 row 3.1 acceptance targets MUST be measured at long context, not 4K. Candidate
  technique: anchor draft selection to far/recent structure rather than plain n-gram recency.
  Link: https://arxiv.org/abs/2612.03576
- **"Speculative Decoding: Reality or Illusion?"** — end-to-end study: on real interactive workloads the
  speedup is far below paper numbers when prompts dominate; supports our "prefill speed first, spec second"
  §11 ordering and warns over-tuning accept-rate on toy prompts.
  Link: https://arxiv.org/abs/2601.11580
- **PLE n-gram drafter (their `src/ngram` + `kernels/ngram.cpp`)** — a drafter driven by the PLE n-gram
  state (not the suffix index): strong on copy/edit-heavy turns (v7 #25 measured 2.5–3.5× there, cap 24–64
  rows). Second drafter behind the same §8/16.3 controller interface; candidate AFTER 3.1's suffix+controller
  is in place (the controller decides among sources — adding one is a policy change, must re-pass the §22
  acceptance harness). Listed here by the 2026-12-27 audit so the mechanism from §8 is not lost.

### 24.7 TinyInfer mechanisms (code-read earlier; now also the author's blog — same content, better numbers)
Link: https://aadithya.hashnode.dev/how-i-built-an-llm-inference-engine-from-scratch-in-cuda-235-tokens-s-on-a-6-gb-laptop-gpu
(= the Medium/`Tiny_Infer.pdf` article). RTX 3050 Laptop (sm_80, 168 GB/s) — same Ampere family as ours;
TinyLlama-1.1B 4-bit, 235 t/s = **77% of the bandwidth ceiling**, one-token decode path only (no prefill, no MoE).
Existence proofs + our status:
- **Ceiling-first method**: tokens/s = BW / weight-bytes-per-token, then measure every kernel as % of that.
  (Adopt for C.x: our ceiling calc already exists in §3 — the per-kernel % harness is the missing part.)
- **Autotuned multi-row GEMV (R at load)**: +17..27 pts of kernel bandwidth on short-wide shapes; measured
  choices: R=2 for down-proj, R=1 most others, R=4 rarely. **We already have this** (r_pick + table) — verified.
- **Scale-hoist integer GEMV + 2^23-mantissa trick**: **already ours**. One-row-per-warp + one padding float per
  32 in smem: standard; keep.
- **Device argmax + whole-token graph**: **already ours** (T4 done); blog re-proves one-launch/token on Windows.
- **GQA attention variant rule (NEW for our §15 attention work)**: tiled flash-decode (64-step K/V tile in smem,
  ONE LANE PER TIMESTEP, rows padded +1 element for banks, softmax = 2 warp-reductions per TILE not per step)
  beats per-head 3.6x at 2048 ctx — but LOSES to the naive per-head kernel at 128 ctx, and pure split-K was
  WORSE at short ctx due to latency chains (8 heads x 5 dependent shuffles per step), not bytes.
  => decode attention must pick variant by (G, ctx-length), not one kernel for all. Our G=12, HD=256 — tile in
  smem needs 64 x (256+pad) x 2B ~ 33 KB: fits dynamic smem on sm_86. ktest before any §15 swap.
- **Correctness layering to copy into §20**: CPU reference engine -> HF logits compare -> EVERY kernel vs CPU
  ref at ODD shapes (33x11008, G=1/3/4/8, contexts crossing tile boundaries) -> whole-engine --verify N ->
  tokenizer ids exact. Our ktest + parity suite = same shape; adopt the odd-shape mandate explicitly.
- **Fusion of qkv/gate-up at load (row concat)**: fewer launches + better small-matrix utilization; inside our
  graphs launch cost is moot, but the small-K/V-matrix merge into the QKV row block still helps utilization —
  check our dense layout in row 2.2 (we have fused GU kernels already; QKV concat = verify then do).

## 25. "Fastest engine for Qwen3.8-Flash-Next" — external engine data + platform tips (web sweep 2026-12-26; details + links)

Source of record: a full measured tuning study on THIS exact model (Unsloth dynamic GGUFs of
Qwen3.8-Flash-Next, the same 48-layer/512-expert + PLE-n-gram architecture, same GGUF family we run), on a
dual-Xeon-E5 + 2×V100 box, llama.cpp vs ik_llama.cpp at 32k/131k/262k/500k/1M, with ready INI presets:
https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/discussions/68 — read it before acting on anything here.

### 25.1 Which off-the-shelf engine is fastest for our model — and why
- **ik_llama.cpp is the fastest off-the-shelf engine for this architecture today.** Evidence from the study:
  it wins nearly every cell — PP +15-160% and decode +22-36% at ≥262k over mainline llama.cpp (its fused
  CPU MoE kernels sustain 13-21 GB/s expert-gather RAM reads vs mainline 11-15; MTP merged natively at ik
  PR #2369); community reports on this model report ~45→90 t/s from adding MTP to ik. Also relevant: ik's
  fused delta-net (GDN) PR gives large CPU PP/TG gains for Qwen3-Next/Flash-Next.
  Links: https://github.com/ikawrakow/ik_llama.cpp ,
  https://github.com/ikawrakow/ik_llama.cpp/pull/1315 (fused delta-net),
  https://github.com/ikawrakow/ik_llama.cpp/pull/531 (CPU PP via Q8_K_R8 repack — same repack doctrine as §24.4),
  https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/discussions/68
- **Mainline llama.cpp: best SERVER features, weaker MoE/PP kernels for this model.** Its Qwen3.8-Flash-Next
  support needed patches (qwen4exp PR #27742, kv-cells #28040, and an UNMERGED PR #28623 for PLE-resident +
  host-weight scheduling + MTP + QSA head-dim-256) to run this model decently. Useful as harness baseline and
  as the source of MoE-cache/conversation-cache ideas (§24/§9), not as the speed king.
  Links: https://github.com/ggml-org/llama.cpp/pull/27742 , https://github.com/ggml-org/llama.cpp/pull/28040 ,
  https://github.com/ggml-org/llama.cpp/pull/28623
- **Ruled out for our box**: vLLM/SGLang (want weights GPU-resident; 80B-class at Q4 = ~81 GB ≫ our 8+12 GB;
  their GGUF+MoE support is young), KTransformers (AVX-512/AMX CPU — we are Zen3 AVX2; POLICY value only,
  §24.2), MLX (Apple), Ollama/LM Studio (llama.cpp front-ends — same engine, never faster). SGLang's i-quant
  MMQ (§24.1) is their path toward our regime; watch, don't adopt.
  Link (feature matrix incl. MoE offload per engine): https://github.com/noonghunna/club-3090/blob/master/docs/INFERENCE_ENGINES.md
- **Consequence for us (the honest bar):** ik_llama at 131k on a much slower GPU box already serves
  26-29 t/s with MTP (and ~180 PP peak). Our plan's numbers (Strata 922 PP / 35.7 decode unspec on THIS
  3070 Ti box) remain the primary target, but adding an **optional harness row**: build ik_llama (WSL2),
  run §22.3 standard-v1 → a free external "beat the open world" check. No engine code changes; owner's call
  whether to run it.

### 25.2 Measured tuning facts we must not get wrong (all from the study above unless linked)
1. **Never stream expert weights per-op over PCIe**: llama.cpp without `--no-op-offload` collapsed to
   **11 t/s PP**; the same setup with the flag did 92-115 t/s (8-10× from one setting). This is the same
   failure mode as our §3 `stage/sync` profile — our V9-1 streamed-walk + resident-cache design is the cure.
2. **Decode on CPU experts is bound by GATHER LATENCY, not streaming bandwidth**: 10/512 experts/layer/token
   = 1.0-1.5 GB/token pointer-chased reads; only 13-21 GB/s sustained of a 76 GB/s ceiling. The two proven
   escapes: (a) keep more experts resident (our cache work, §24 candidates), (b) amortize the gather across
   tokens with speculation (their MTP ×1.9-2.1; our 3.1/3.2).
3. **Price of residency**: each expert layer moved to VRAM measured **+0.3-0.5 t/s decode** (between
   `-ncmoe` steps) — direct calibration for §7.4/row 4.3 budget math.
4. **Spec method ranking on THIS model** (their data): MTP draft = strongest (×1.9-2.1 at 131-262k;
   `n_max` 5-7 optimal); plain n-gram/ngram-map spec only helps repetitive copy (+14%) and is ZERO on
   code/prose turns. The MTP draft asset is already on disk (§18 `mtp/`: shared-Q8 2.8 GB / full 4.1 GB).
   OWNER VERDICT (2026-12-27): MTP stays PARKED at V9-X — accuracy-vs-speed risk and the repeating-loop
   failure mode (§8); an accurate base engine comes first and early MTP would disturb its debugging. If ever
   taken up: evaluate as a second drafter behind the §8 interface after row 3.1 is verified, VRAM cost priced
   against §7.4 (shared-Q8 variant first).
5. **Chunk/ubatch scaling**: ik PP +42% from ubatch 256→1024; mainline sweet spot ub 768 (OOM at 1024).
   V9-1 chunk rules: tune chunk/ub UP toward VRAM limit; our 1536→2048 idea (V9-1) is in this direction.
6. **PLE (the ~27-29 GB n-gram table) must stay RAM/mmap and out of VRAM** — llama.cpp needed a dedicated
   flag just to stop mis-scheduling it; Strata's mmap reader is the right design (already ported).
7. **Conversation/prefix cache is a serving requirement** (every preset uses `cache-prompt=true`) — our §9/
   row 5.1 confirmed as must-have, not nice-to-have.
8. **RAM capacity planning**: their serving RSS reached 55-106 GB (model + n-gram + KV at 262k+). Our 64 GB
   box with the n-gram asset ON is marginal beyond ~131k → §23 4.3 (KV budget) and 5.1 (checkpoint RAM)
   need explicit RAM budgets, and §22.3 long-context runs should log `free`.

### 25.3 Platform / hardware tips for this box class
- **RAM population IS the decode ceiling** when experts live on CPU: their host ran 4 of 8 DIMM slots
  (76.8/~153 GB/s) and "populate RAM then re-test" is their #1 hardware note. For us: both channels always
  populated (2×48 GB beats 4×16 GB for headroom+bandwidth), XMP enabled, keep the n-gram table + KV inside
  RAM. Re-measure §24.4 CPU candidates after any RAM change.
- Single-socket box: NUMA interleave tricks do NOT apply (their `numactl --interleave=all` is for the
  dual-Xeon); DO pin engine threads and stop OS migration instead (worker affinity, §24.4).
- **Two-GPU balancing shape**: resident experts are ALWAYS a suffix of layers (`[-ncmoe, 48)`) and `-ts`
  moves the card boundary; unbalanced split idles a card. If UltraLLM ever uses 3060+3070 Ti together
  (Strata has multi-device paths in `q36_engine.*`, §13), keep this layer-suffix shape.
- **Pinning caution in the other direction**: ik REQUIRES `GGML_CUDA_NO_PINNED=1` because their `-ncmoe`
  auto-pins expert staging and that broke mmap PLE — i.e. pin what you must (§1 reserves), never pin what
  you stream. §1's order/caps already handle this; keep it that way.
- Community sizing table for 12/16 GB cards with this exact model (IQ3_XXS ~44 GB model + ~27 GB n-gram
  asset): https://aliteq.com/best-moe-models-for-12gb-16gb-gpu ; per-model speed aggregator
  https://llamaperf.com/model/qwen3-next (community-run numbers, ±30%).
- ik fused-delta-net result says GDN fusion gains on CUDA are modest — keep GDN optimization CUDA-side
  (graphs/kernels §16.1), no CPU GDN tier needed.

## Appendix A — Recorded log of one Strata run (verbatim copy of G:/AI/Text/Apps/Strata/strata_log.txt, added 2026-12-26)
Same GPU as our box (RTX 3070 Ti, sm_86), same model/quant (IQ3_S native pack), sm_86 perf switches ON by default, vision reader active, spec 4, control-vector projection. Use as the reference log shape + default set for every V9 phase comparison.

```text
strata-vision: own tower (qwen3vl_merger, 27 layers, width 1152) loaded in 0.6 s, on the CPU, 12 threads
[strata] 2026-12-25 19:41:22 engine started: G:\AI\Text\Apps\Strata\engine\strata.exe --serve --pack G:\AI\Text\Apps\Strata-data\packs\iq3_s --native G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --ple-gguf G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf --expert-profile G:\AI\Text\Apps\Strata\data\expert-profile.bin --expert-cache auto --prefill auto --spec 4 --max-context 200704 --kv int8 --kv-resident 4096 --vision --control-vector-scaled G:\AI\Text\Apps\Strata\data\experimental-speed-projection\Qwen3.8-Flash-Next-experimental-speed-projection.gguf:1.0 --control-vector-layer-range 4 44 --cvec-mode project --cvec-dir per-layer --pcie-frac 0.35 --spec-min-p 0.50 --adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97 --vram-reserve-mib 768 --short-read 0
strata: sm_86 (Ampere): 8 exact speed switches on by default (STRATA_SM86_PERF=0 turns them off; a switch you set is kept): ADAPT_LAG CPU_IQ_ALL_EXACT1 SIDE_MIXER ATTN_DAILY GR_UP75 GU_SWIGLU QSA_ROWS B6_MMVQ_ROWS
strata generate: NVIDIA: --prefill auto may take chunks up to 32768 (STRATA_NV_CHUNK=0 keeps 8192, =16 keeps 16384)
strata generate: memory guard: limit 63.9 GiB (source: meminfo), current 8.0 GiB, reclaimable cache credited 0.0 GiB; available 55.9 GiB (MemAvailable 55.9 GiB), floor 2560 MiB
strata generate: CPU expert kernels: AVX-2
strata generate: native pack: G:\AI\Text\Apps\Strata-data\packs\iq3_s experts (largest blob 2.66 MB), token embedding IQ4_XS in mapped host memory (322 MiB, 0.4 s)
strata generate: 266 MiB of weights loaded from G:\AI\Text\Apps\Strata-data\packs\iq3_s in 0.1 s (494 canonical tensors skipped: served natively)
strata: STRATA_HC_Q8=1: 0.62 GiB of Q8_0 hyper-connection projections for the verify read
strata generate: 496 native projection matrices, 2656.38 MiB of weights, in 1.9 s
strata generate: control vector mode = project, dir = per-layer, layers 4..44 (41 steered)
strata generate: PLE direct read probe: 136211 rows/s (fine)
strata generate: the SSD is kept awake while rows are read: one page of the table after 100 ms without a read, until 60 s after the last request (STRATA_SSD_KEEPALIVE=0 turns it off)
strata generate: profile G:\AI\Text\Apps\Strata\data\expert-profile.bin: 24576 ranked pairs, built for 24576 slots
strata generate: KV streaming: 4096 of 200704 cells per QSA layer in VRAM, the K/V in 2.37 GiB of pinned RAM
strata generate: PLE on, table 320001536 rows of G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
strata generate: experimental native Q5_K head, 521472000 bytes, in 0.3 s
strata generate: GPU 0: NVIDIA GeForce RTX 3070 Ti, compute capability 8.6
strata: pinned-memory headroom: holding 800 MiB for the buffers allocated after the expert arena (released after it: 640 MiB; kept until needed: 160 MiB; STRATA_PIN_RESERVE_MIB changes it)
strata generate: expert arena read unbuffered (1 of 16 probe reads from the file cache; 5.5 GiB available, 51.1 GiB of files)
strata: pinned-memory headroom: 640 MiB handed back after the expert arena
strata generate: expert arena: locked 3502 MiB via working-set minimum + VirtualLock; cudaHostRegister of the whole arena FAILED (out of memory); 45 slices pinned (43 GiB); large pages refused for 50295996416 B (GetLargePageMinimum=2097152, VirtualAlloc error 1450); using 4 KB pages
strata generate: loaded 46.84 GiB at 3.62 GiB/s
strata generate: CPU pool tasks/phase: 36 (automatic), participating threads: 12
strata generate: CPU pool: 11 workers by default (12 physical cores, 24 logical processors; bounded by every physical core but the host's)
strata generate: 11 pool workers on logical processors 2,4,6,8,10,12,14,16,18,20,22, the host thread on 0 (draining too) (--host-core first)
strata generate: CPU workers on logical processors 2,4,...,22 (11 workers, one per physical core; host on 0)
strata aux cpus: not available on this system
strata prefill: STRATA_PF_GROUP_SCRATCH=1 is ignored: the prompt path runs the FP16 path or pf_wmma here, not MMQ
strata generate: expert cache auto: 2.64 GiB free, 768 MiB reserved (+0 MiB for the draft head, +256 MiB for what is allocated after the cache) -> 661 slots
strata generate: expert cache 849 slots, 1.64 GiB of VRAM; policy is
strata generate: the GPU computes the experts in the cache; it rounds differently from the CPU,
                 so a reply can differ slightly from a run without the cache (same quality:
                 bench/results/2026-09-27-cache-parity).
                 PROFILE, ranked by routing frequency, no eviction.
strata generate: pre-filled 849 of 849 slots from the profile in 0.1 s (21323 MB/s); slot 0 verified
strata generate: R4 hit path ON - resident experts are computed on the GPU
strata generate: 11 expert-pool workers + the host thread
strata generate: session is up (engine 0.1.60)
strata generate: token graph hit path: 849 resident experts, decided on the device
strata serve: Windows commit: 56.6 GiB left of a 127.5 GiB limit (RAM + page file)
strata: prompt kernels: chunks of 1024 tokens or more run 48 of 48 layers on the fused kernels; shorter chunks run 48 on the staged fused entry.
strata serve: small expert cache: the default prompt path would read in chunks of 512 tokens (under 8192), so prompts are read the way that suits a card with little memory and, from two chunks, the layer-major walk (chunk 1536 tokens); STRATA_PF_SMALL=0 keeps the default path, STRATA_PF_FUSED / STRATA_PREFILL_LAYER_MAJOR set by hand win
strata serve: prompt chunk auto: 1536 tokens, a 199-slot ring
strata serve: the prompt path borrows 714 CUDA0 cache slots (1.38 GiB)
strata prefill: chunk 1536 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata hc: CUDA0: the hyper-connection read runs as staged (the norm per token and stream, the down projection's activations staged ahead by cp.async); checked bit for bit against the plain read on this card (STRATA_HC_SPLIT=1 or 0 for the earlier ones)
strata verify: window up to 12 tokens, 110.3 MiB of device buffers
strata serve: conversation cache sized from the free RAM: 1024 MiB for up to 4 parked conversations, so an agent's next turn reuses its prompt (--conversation-cache-mib N sets it, 0 turns it off)
strata serve: STRATA_ADAPT_FETCH=2: the PCIe share takes each layer's most-routed misses and admits those routed >= 1.00 and 0.50 more than a resident one; the tier's own copies are off
strata serve: adaptive overlap: off: not with STRATA_ADAPT_LAG / STRATA_ADAPT_NOWAIT
strata serve: the adaptive tier's evictions reach the device's table before the next window (STRATA_ADAPT_EVICT_SYNC=0: when its copies land)
strata serve: adaptive tier: blocking, and the asynchronous tier is tried once the session shows the swaps hold the windows up (--adapt-async 0 or STRATA_ADAPT_ASYNC=0: never)
strata serve: 690 MiB of VRAM free with everything loaded
strata verify: capturing the 1-token window (680 MiB of VRAM free)
strata verify: captured the 1-token window (upload no error, sync no error) in 10.4 ms
strata ab: GATE=STRATA_CPU_IQ_ALL_EXACT1 active=1
strata verify: capturing the 2-token window (676 MiB of VRAM free)
strata verify: captured the 2-token window (upload no error, sync no error) in 10.4 ms
strata verify: capturing the 3-token window (661 MiB of VRAM free)
strata verify: captured the 3-token window (upload no error, sync no error) in 12.0 ms
strata verify: capturing the 4-token window (648 MiB of VRAM free)
strata verify: captured the 4-token window (upload no error, sync no error) in 10.3 ms
strata verify: capturing the 5-token window (550 MiB of VRAM free)
strata verify: captured the 5-token window (upload no error, sync no error) in 10.6 ms
strata verify: capturing the 6-token window (513 MiB of VRAM free)
strata verify: captured the 6-token window (upload no error, sync no error) in 10.1 ms
strata verify: capturing the 12-token window (602 MiB of VRAM free)
strata verify: captured the 12-token window (upload no error, sync no error) in 18.9 ms
strata serve: window warm-up: ms per width 1:32 2:37 3:37 4:37 5:40 6:43 12:87, total 396 ms
strata serve: --lookup-max-t 12: MTP windows up to 4 tokens, window sizes 1,2,3,4,5,6,12
strata serve: WARNING: only 563 MiB of VRAM free at the start of this request (below 1024 MiB): when the card is this full the driver can page GPU memory to system RAM, decode falls to a few tok/s and a window may never finish (#2065). Add --vram-reserve-mib 1280 to the config's args, or lower --max-context / --batch
strata prefill: chunk 1448 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata prefill: layer-major (layers 0..48): 20259 tokens in 3 super-chunk(s) of up to 7240 (R in pinned RAM, 447 MiB VRAM free before), 70176 expert blobs streamed (143570.3 MB), 445 resident, 4480 expert groups (0 on the FP16 path, 4480 fused); 13702 ms (host: enqueueing the attention halves 2167, the experts 11534: waiting for the attention halves 9847, the routing tables 92)
strata prefill: chunk 1526 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata prefill: layer-major (layers 0..48): 166277 tokens in 22 super-chunk(s) of up to 7630 (R in pinned RAM, 531 MiB VRAM free before), 514230 expert blobs streamed (1051650.7 MB), 2981 resident, 32796 expert groups (0 on the FP16 path, 32796 fused); 117550 ms (host: enqueueing the attention halves 15316, the experts 102224: waiting for the attention halves 90502, the routing tables 732)
strata prefill: layer-major off for this prompt: a short prompt
strata prefill: QSA layers: norm + rope in one pass on, attention gate in the attention epilogue off
strata serve: prompt 186541 tokens = 0 reused + 186541 read in 131731 ms (1416.1 tok/s), 952 generated in 27739 ms (34.3 tok/s), drafts accepted 21 of 70, 6 checkpoints
strata serve: checkpoint pool: this request took 2 checkpoints ready from the pool and allocated 7 fresh
strata serve: decode expert cache hit rate: 43.3% (170326 hits / 393754 lookups); 86726 more read by the GPU over PCIe or from another GPU (18.0% of all 480480 routed)
strata serve: KV streaming: 74.22% of 6168168 block reads hit VRAM, 6405.6 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 25 windows, 21 of 70 drafts accepted
strata serve: WARNING: only 398 MiB of VRAM free at the start of this request (below 1024 MiB): when the card is this full the driver can page GPU memory to system RAM, decode falls to a few tok/s and a window may never finish (#2065). Add --vram-reserve-mib 1408 to the config's args, or lower --max-context / --batch
strata serve: conversation cache: skip parking (snapshot 3332 MiB exceeds available budget)
strata prefill: chunk 256 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 186617 tokens = 186536 reused + 81 read in 1265 ms (64.0 tok/s), 1548 generated in 43408 ms (35.7 tok/s), drafts accepted 39 of 73, 6 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 46.5% (294592 hits / 633142 lookups); 126218 more read by the GPU over PCIe or from another GPU (16.6% of all 759360 routed)
strata serve: KV streaming: 73.64% of 15916452 block reads hit VRAM, 16902.0 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 57 windows, 39 of 73 drafts accepted
strata serve: conversation cache: skip parking (snapshot 3341 MiB exceeds available budget)
strata serve: prompt 186701 tokens = 186612 reused + 89 read in 1196 ms (74.4 tok/s), 1171 generated in 32708 ms (35.8 tok/s), drafts accepted 167 of 243, 6 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 37.7% (179654 hits / 476458 lookups); 122102 more read by the GPU over PCIe or from another GPU (20.4% of all 598560 routed)
strata serve: KV streaming: 73.23% of 23600424 block reads hit VRAM, 25447.8 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 166 windows, 167 of 243 drafts accepted
strata prefill: chunk 768 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 188435 tokens = 187871 reused + 564 read in 2179 ms (258.9 tok/s), 265 generated in 7940 ms (33.4 tok/s), drafts accepted 26 of 58, 6 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 36.7% (41350 hits / 112710 lookups); 29850 more read by the GPU over PCIe or from another GPU (20.9% of all 142560 routed)
strata serve: KV streaming: 73.09% of 25430496 block reads hit VRAM, 27570.4 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 43 windows, 26 of 58 drafts accepted
strata prefill: chunk 256 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 188723 tokens = 188699 reused + 24 read in 778 ms (30.9 tok/s), 136 generated in 3599 ms (37.8 tok/s), drafts accepted 40 of 55, 6 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 40.3% (23024 hits / 57130 lookups); 15350 more read by the GPU over PCIe or from another GPU (21.2% of all 72480 routed)
strata serve: KV streaming: 73.10% of 26360928 block reads hit VRAM, 28560.1 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 30 windows, 40 of 55 drafts accepted
strata prefill: chunk 512 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 189199 tokens = 188858 reused + 341 read in 1648 ms (206.9 tok/s), 150 generated in 4285 ms (35.0 tok/s), drafts accepted 37 of 62, 6 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 34.7% (22181 hits / 64004 lookups); 19996 more read by the GPU over PCIe or from another GPU (23.8% of all 84000 routed)
strata serve: KV streaming: 73.19% of 27439260 block reads hit VRAM, 29632.3 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 17 windows, 37 of 62 drafts accepted
strata prefill: chunk 256 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 189372 tokens = 189348 reused + 24 read in 776 ms (30.9 tok/s), 180 generated in 4225 ms (42.6 tok/s), drafts accepted 85 of 116, 6 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 40.1% (30591 hits / 76313 lookups); 24967 more read by the GPU over PCIe or from another GPU (24.7% of all 101280 routed)
strata serve: KV streaming: 73.56% of 28739448 block reads hit VRAM, 30605.4 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 29 windows, 85 of 116 drafts accepted
strata prefill: chunk 512 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 189900 tokens = 189551 reused + 349 read in 1808 ms (193.0 tok/s), 226 generated in 6331 ms (35.7 tok/s), drafts accepted 48 of 76, 6 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 36.3% (34360 hits / 94654 lookups); 27266 more read by the GPU over PCIe or from another GPU (22.4% of all 121920 routed)
strata serve: KV streaming: 73.81% of 30304584 block reads hit VRAM, 31976.2 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 18 windows, 48 of 76 drafts accepted
strata prefill: chunk 768 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 190801 tokens = 190125 reused + 676 read in 2176 ms (310.6 tok/s), 213 generated in 5864 ms (36.3 tok/s), drafts accepted 42 of 69, 6 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 39.3% (35559 hits / 90413 lookups); 24787 more read by the GPU over PCIe or from another GPU (21.5% of all 115200 routed)
strata serve: KV streaming: 74.04% of 31783464 block reads hit VRAM, 33240.1 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 23 windows, 42 of 69 drafts accepted
strata serve: conversation cache: skip parking (snapshot 3380 MiB exceeds available budget)
strata prefill: chunk 1496 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata prefill: layer-major (layers 0..48): 20941 tokens in 3 super-chunk(s) of up to 7480 (R in pinned RAM, 432 MiB VRAM free before), 69430 expert blobs streamed (142058.1 MB), 429 resident, 4429 expert groups (0 on the FP16 path, 4429 fused); 13643 ms (host: enqueueing the attention halves 1613, the experts 12029: waiting for the attention halves 10456, the routing tables 91)
strata serve: prompt 41205 tokens = 20259 reused + 20946 read in 13930 ms (1503.6 tok/s), 2883 generated in 77277 ms (37.3 tok/s), drafts accepted 156 of 254, 2 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 42.6% (498564 hits / 1171148 lookups); 259732 more read by the GPU over PCIe or from another GPU (18.2% of all 1430880 routed)
strata serve: KV streaming: 77.80% of 50152356 block reads hit VRAM, 44856.8 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 229 windows, 156 of 254 drafts accepted
strata prefill: chunk 512 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 44349 tokens = 44087 reused + 262 read in 1555 ms (168.5 tok/s), 171 generated in 4874 ms (35.1 tok/s), drafts accepted 12 of 17, 3 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 33.3% (22284 hits / 66878 lookups); 17602 more read by the GPU over PCIe or from another GPU (20.8% of all 84480 routed)
strata serve: KV streaming: 77.89% of 51236880 block reads hit VRAM, 45644.3 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 17 windows, 12 of 17 drafts accepted
strata prefill: chunk 1023 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 45314 tokens = 44519 reused + 795 read in 2077 ms (382.8 tok/s), 417 generated in 10812 ms (38.6 tok/s), drafts accepted 100 of 125, 4 checkpoints
strata serve: checkpoint pool: this request took 0 checkpoints ready from the pool and allocated 1 fresh
strata serve: decode expert cache hit rate: 35.9% (59735 hits / 166396 lookups); 45764 more read by the GPU over PCIe or from another GPU (21.6% of all 212160 routed)
strata serve: KV streaming: 78.24% of 53960472 block reads hit VRAM, 47303.2 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 50 windows, 100 of 125 drafts accepted
strata prefill: chunk 256 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 45971 tokens = 45730 reused + 241 read in 1686 ms (143.0 tok/s), 2272 generated in 61093 ms (37.2 tok/s), drafts accepted 190 of 316, 5 checkpoints
strata serve: checkpoint pool: this request took 0 checkpoints ready from the pool and allocated 1 fresh
strata serve: decode expert cache hit rate: 41.6% (390024 hits / 936441 lookups); 214599 more read by the GPU over PCIe or from another GPU (18.6% of all 1151040 routed)
strata serve: KV streaming: 79.52% of 68736864 block reads hit VRAM, 56701.5 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 216 windows, 190 of 316 drafts accepted
strata serve: prompt 48362 tokens = 48242 reused + 120 read in 1333 ms (90.0 tok/s), 185 generated in 4690 ms (39.4 tok/s), drafts accepted 88 of 129, 6 checkpoints
strata serve: checkpoint pool: this request took 0 checkpoints ready from the pool and allocated 1 fresh
strata serve: decode expert cache hit rate: 30.8% (25575 hits / 82996 lookups); 25484 more read by the GPU over PCIe or from another GPU (23.5% of all 108480 routed)
strata serve: KV streaming: 79.59% of 70129476 block reads hit VRAM, 57648.7 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 39 windows, 88 of 129 drafts accepted
strata serve: prompt 48728 tokens = 48546 reused + 182 read in 1529 ms (119.0 tok/s), 312 generated in 13884 ms (22.5 tok/s), drafts accepted 145 of 182, 6 checkpoints
strata serve: checkpoint pool: this request took 0 checkpoints ready from the pool and allocated 1 fresh
strata serve: decode expert cache hit rate: 33.5% (43654 hits / 130330 lookups); 37190 more read by the GPU over PCIe or from another GPU (22.2% of all 167520 routed)
strata serve: KV streaming: 79.77% of 72280044 block reads hit VRAM, 58904.2 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 59 windows, 145 of 182 drafts accepted
strata serve: conversation cache: skip parking (snapshot 1453 MiB exceeds available budget)
strata prefill: chunk 1369 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata prefill: layer-major (layers 0..48): 2738 tokens in 1 super-chunk(s) of up to 2738 (R in VRAM, 423 MiB VRAM free before), 22340 expert blobs streamed (45669.7 MB), 161 resident, 1427 expert groups (0 on the FP16 path, 1427 fused); 2744 ms (host: enqueueing the attention halves 186, the experts 2558: waiting for the attention halves 1971, the routing tables 21)
strata: prompt experts on the fused int8 kernels (STRATA_PF_FUSED=1, #136)
strata serve: prompt 3877 tokens = 0 reused + 3877 read in 5129 ms (756.0 tok/s), 673 generated in 18386 ms (36.6 tok/s), drafts accepted 3 of 33, 2 checkpoints
strata serve: checkpoint pool: this request took 2 checkpoints ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 41.1% (113590 hits / 276456 lookups); 60984 more read by the GPU over PCIe or from another GPU (18.1% of all 337440 routed)
strata serve: KV streaming: 99.55% of 4331892 block reads hit VRAM, 78.8 MiB read from RAM
strata serve: suffix drafts: 3 windows, 3 of 33 drafts accepted
strata serve: conversation cache: parked 4549 tokens in 89.2 ms; parked=1 bytes=418913756 evictions=0 snapshot_bytes=418913756 reused_kv_bytes=0
strata prefill: chunk 1023 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 914 tokens = 0 reused + 914 read in 2070 ms (441.6 tok/s), 120 generated in 3064 ms (39.2 tok/s), drafts accepted 11 of 11, 1 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 35.7% (16454 hits / 46123 lookups); 11477 more read by the GPU over PCIe or from another GPU (19.9% of all 57600 routed)
strata serve: KV streaming: 99.11% of 351000 block reads hit VRAM, 12.5 MiB read from RAM
strata serve: suffix drafts: 1 windows, 11 of 11 drafts accepted
strata serve: conversation cache: parked 1033 tokens in 37.9 ms; parked=2 bytes=669848804 evictions=0 snapshot_bytes=250935048 reused_kv_bytes=0
strata prefill: chunk 1448 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata prefill: layer-major (layers 0..48): 20259 tokens in 3 super-chunk(s) of up to 7240 (R in pinned RAM, 474 MiB VRAM free before), 70175 expert blobs streamed (143567.5 MB), 446 resident, 4480 expert groups (0 on the FP16 path, 4480 fused); 13019 ms (host: enqueueing the attention halves 1765, the experts 11252: waiting for the attention halves 9693, the routing tables 86)
strata prefill: chunk 1534 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata prefill: layer-major (layers 0..48): 29140 tokens in 4 super-chunk(s) of up to 7670 (R in pinned RAM, 538 MiB VRAM free before), 92799 expert blobs streamed (189828.7 MB), 539 resident, 5926 expert groups (0 on the FP16 path, 5926 fused); 18847 ms (host: enqueueing the attention halves 2309, the experts 16536: waiting for the attention halves 14442, the routing tables 125)
strata serve: prompt 49404 tokens = 0 reused + 49404 read in 32291 ms (1530.0 tok/s), 410 generated in 11304 ms (36.3 tok/s), drafts accepted 37 of 88, 3 checkpoints
strata serve: checkpoint pool: this request took 2 checkpoints ready from the pool and allocated 2 fresh
strata serve: decode expert cache hit rate: 40.0% (71477 hits / 178693 lookups); 42587 more read by the GPU over PCIe or from another GPU (19.2% of all 221280 routed)
strata serve: KV streaming: 81.76% of 2840688 block reads hit VRAM, 2087.3 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 8 windows, 37 of 88 drafts accepted
strata prefill: chunk 512 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 50271 tokens = 49813 reused + 458 read in 1879 ms (243.7 tok/s), 453 generated in 12444 ms (36.4 tok/s), drafts accepted 30 of 66, 4 checkpoints
strata serve: checkpoint pool: this request took 0 checkpoints ready from the pool and allocated 1 fresh
strata serve: decode expert cache hit rate: 42.3% (81197 hits / 191765 lookups); 42955 more read by the GPU over PCIe or from another GPU (18.3% of all 234720 routed)
strata serve: KV streaming: 84.07% of 5853900 block reads hit VRAM, 3757.3 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 6 windows, 30 of 66 drafts accepted
strata prefill: chunk 256 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 50885 tokens = 50723 reused + 162 read in 1155 ms (140.3 tok/s), 180 generated in 4303 ms (41.8 tok/s), drafts accepted 45 of 55, 5 checkpoints
strata serve: checkpoint pool: this request took 0 checkpoints ready from the pool and allocated 1 fresh
strata serve: decode expert cache hit rate: 40.0% (29250 hits / 73089 lookups); 18111 more read by the GPU over PCIe or from another GPU (19.9% of all 91200 routed)
strata serve: KV streaming: 84.41% of 7024668 block reads hit VRAM, 4412.9 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 5 windows, 45 of 55 drafts accepted
strata prefill: chunk 512 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 51439 tokens = 51064 reused + 375 read in 1509 ms (248.5 tok/s), 325 generated in 9306 ms (34.9 tok/s), drafts accepted 48 of 121, 6 checkpoints
strata serve: checkpoint pool: this request took 0 checkpoints ready from the pool and allocated 1 fresh
strata serve: decode expert cache hit rate: 39.9% (61097 hits / 153313 lookups); 37727 more read by the GPU over PCIe or from another GPU (19.7% of all 191040 routed)
strata serve: KV streaming: 85.29% of 9477132 block reads hit VRAM, 5617.3 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 11 windows, 48 of 121 drafts accepted
strata prefill: chunk 1280 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 52804 tokens = 51763 reused + 1041 read in 2390 ms (435.5 tok/s), 129 generated in 3181 ms (40.6 tok/s), drafts accepted 48 of 77, 6 checkpoints
strata serve: checkpoint pool: this request took 0 checkpoints ready from the pool and allocated 1 fresh
strata serve: decode expert cache hit rate: 37.6% (22302 hits / 59251 lookups); 16589 more read by the GPU over PCIe or from another GPU (21.9% of all 75840 routed)
strata serve: KV streaming: 85.46% of 10450728 block reads hit VRAM, 6121.3 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 7 windows, 48 of 77 drafts accepted
strata prefill: chunk 256 tokens: STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);
strata serve: prompt 53116 tokens = 52932 reused + 184 read in 1224 ms (150.3 tok/s), 292 generated in 8152 ms (35.8 tok/s), drafts accepted 6 of 33, 6 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 44.8% (56712 hits / 126696 lookups); 26424 more read by the GPU over PCIe or from another GPU (17.3% of all 153120 routed)
strata serve: KV streaming: 84.92% of 12416412 block reads hit VRAM, 7542.2 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 3 windows, 6 of 33 drafts accepted
strata serve: prompt 53546 tokens = 53407 reused + 139 read in 1250 ms (111.2 tok/s), 202 generated in 5662 ms (35.7 tok/s), drafts accepted 25 of 55, 6 checkpoints
strata serve: checkpoint pool: this request took 1 checkpoint ready from the pool and allocated 0 fresh
strata serve: decode expert cache hit rate: 36.5% (32420 hits / 88870 lookups); 22490 more read by the GPU over PCIe or from another GPU (20.2% of all 111360 routed)
strata serve: KV streaming: 84.22% of 13846008 block reads hit VRAM, 8803.0 MiB read from RAM - OVERFLOW (too few resident cells)
strata serve: suffix drafts: 5 windows, 25 of 55 drafts accepted
```
