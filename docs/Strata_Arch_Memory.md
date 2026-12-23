# STRATA (G:\AI\Text\Apps\Strata) — architecture notes for the UltraLLM comparison

All paths relative to `G:\AI\Text\Apps\Strata`. **V** = read in code, **E** = my estimate/derived.
Model geometry is compiled-in and identical to ours: 48 layers, QSA every 4th (`qsa_interval=4` → 12 QSA + 36 GDN), n_embd 2560, hc=4 (hc_dim 10240), 512 experts top-10, n_head_kv=2, head_dim=256, idx_top_k=2048 → `include/strata/core/geometry.hpp:24-54`.

---

## 1. Startup VRAM budget — exact order (src/program/generate.cpp)

Order is literal, and the code says so: *"The arena is allocated first, before the KV and expert caches"* (`src/program/generate.cpp:5651-5657`).

| # | What | Size | Evidence |
|---|---|---|---|
| 1 | CUDA context | — | V |
| 2 | **Dense weight arena** — one `cudaMalloc(pool_bytes)`, then `WeightTable::load` fills it | **4.522 GiB** engine form (pack is 5.305+0.444 GiB; loader re-rounds BF16-in-F32 to 16-bit and *widens* fp16 scale planes to f32: +10.88 MiB) | `core/weights.hpp:18-22`, `generate.cpp:5622-5676` V |
| 3 | Optional `NativeDense`: GGUF-native projection blocks kept in their native quant (prefill **requires** native weights) | per-GGUF | `weights.hpp:100-106`, `generate.cpp:5690-5700`, `prefill/prefill.hpp:11` V |
| 4 | Optional `STRATA_HC_REQ8`: hyper-connection projections requantized to int8+fp32/32 scales (~0.56× bytes), freed VRAM goes to the expert cache | ~0.56× of HC | `generate.cpp:5613-5621, 5678-5684` V |
| 5 | **PLE table** host-side (not VRAM) — see §6 | 26.8–28.8 GiB, RAM/disk | `generate.cpp:5893-6045` V |
| 6 | **Session state**: `cudaMalloc(session_bytes(g, max_context, k, layer_lo, layer_hi))` = QSA KV pools + indexer pools + rope tables + GDN recurrences/conv + PLE history, all for the **whole `--max_context`** | fp16 KV: 1024 values/QSA-layer/cell → 2 KB → 12 layers = 24.6 KB/cell → 262 144 cells ≈ **6.3 GiB** [E]; int8 KV ≈ **3.24 GiB** [E]; the code's own number for 262K *"3.35 GiB with the drafter's at int8"* | `core/session.cpp:38-72`, `generate.cpp:7302-7306`, `generate.cpp:10785-10790` V |
| 6a | Elastic KV opt-in (`--kv-grow`): the QSA pools become VMM ranges mapped for only 16 384 cells | — | `generate.cpp:7281-7301`, `core/vmm.cpp` V |
| 7 | Output head (native head) and the **drafter** (MTP ≈ **0.9 GB**, of which its 512 routed experts **708 MB**, all VRAM) | 0.9 GB | `core/mtp.hpp:19,47` V |
| 8 | **Expert VRAM cache LAST** — sized from whatever is still free | slots × blob | `generate.cpp:8493-8760` V |
| 9 | Profile-driven pre-fill of 100 % of those slots | — | `generate.cpp:9068-9175` V |

### The sizing rule (`core/auto_cache.hpp` + `generate.cpp:8539-8760`)
`slots = (device_free − reserve) / blob`, `reserve = --vram-reserve-mib (default 700) + prefill_mib + mtp_bind + pipe_first + kLateAllocMib(256 MiB)` (`auto_cache.hpp:23`, `generate.cpp:8564`).
Escalation ladder when that leaves too few slots (each step is measured, not theoretical):
1. Windows discrete GPU → auto-raise the reserve to **2560 MiB** (`kWddmAutoReserveMib`, `generate.cpp:8538,8549-8554`).
2. Prompt path may leave the cache only **16** slots instead of 128 (`kTightKeep`, 8680-8697).
3. Reserve shrinks toward `kSmallReserveMib = 300` (8687-8699).
4. Cache below `min_slots` → the prompt path allocates **its own** buffers (1024/512/256-token chunks priced) and the cache takes the rest (8700+).
5. Last resort: the output head moves to mapped **host** memory (0.41 GiB) — decode ~3× slower, *"12.7 against 36.1 tok/s"*, but the start works (8703-8712).

Blob sizes: canonical Q2_0 pack blob = **1,382,400 B** (`kernels/cpu/expert.hpp:49`); native IQ3_S packs have **per-layer** blob sizes from `native_experts.txt` (`kernels/cpu/expert_layout.hpp:18-38`) and the full RAM arena for IQ3_S is **51 GiB** (`generate.cpp:5928`) → ≈2.18 MB/expert [E]. 24 576 = 48×512 pairs.
Real 12 GB-box numbers in-code: **24 576 pairs of which 13 207 resident**, decode **94.6 vs 86.1 tok/s** at 8K on p620/IQ3_S (`generate.cpp:2758-2760`); *"8 GB NVIDIA, 128K: 112-212 slots"* (`generate.cpp:8669-8673`).

`device_free_bytes()` handles UMA and **WDDM**: on Windows+NVIDIA, `STRATA_VRAM_FREE=device` takes `min(cudaMemGetInfo, NVML whole-card)` because *"under WDDM cudaMemGetInfo does not count what other processes hold"* (`core/expert_cache.hpp:76-83`).

---

## 2. Expert residency, admission, swap protocol

**Cache unit = one full expert blob** (gate|up|down concatenated), per-layer size from `expert_layout().blob_bytes(layer)`. Slot = `blob` bytes of device memory; `[n_layers × n_expert]` int32 residency table → slot or -1 (`expert_cache.hpp:93,266`).

- **The cache never evicts** — *"eviction policy is a separate question"* (`expert_cache.hpp:158`). `admit()` hands out slots in arrival order (one counter), or per-layer slot ranges with `--expert-cache-per-layer` (`expert_cache.hpp:160-187`).
- **The plan is static and applied exactly once** at startup from a profile file: *"This is the only place the plan is applied… the cache is full when this returns, so the decode-time admission finds no room. That is what makes the profile the policy rather than a hint."* (`generate.cpp:9068-9072`). Ranked by routing frequency from `tools/make_profile.py`; a profile built on one prompt is scored on another (858-866). Measured value of the profile vs first-touch: h=0.4864 → **0.6447**; with no cache h_layer = **0.0456** (`expert_cache.hpp:5-16, 58-66`) — i.e. only 4.6 % of (layer,token) pairs get all 10 experts resident.
- One slot is **read back and byte-compared** at startup (one 1.38 MB D2H) because a wrong residency index produces a plausible token, never an error (`generate.cpp:9141-9147`).
- **Host tier**: `ArenaExpertSource` — every expert blob copied into a pinned RAM arena at start (`--mmap-experts` = read the GGUF in place instead); `blob_stable(layer,expert)` returns a stable host pointer; `prefetch/advises` for the fill (`include/strata/core/expert_source.hpp` 764-1423: `StageBuf`, `fetch_seq_`, `stage_busy_`, `adapt_fetch` staging machinery; `pin_blobs` locks the source pages on AMD/Windows so a swap's source can't be evicted, `generate.cpp:575-633`).
- **Runtime swaps (the "adaptive tier")** — `generate.cpp:14185-14330`:
  - cadence `--adapt-every 4` **verify rounds** (default 1024 field value 4), max `--adapt-swaps 96` per round (`generate.cpp:1024,1060`).
  - per layer: candidates = non-resident experts with decayed `usage ≥ 2.0`; victims = resident with the lowest usage; take a swap only if `usage_cand ≥ usage_victim + adapt_min_gain`; sort all swaps by gain, keep 96 (`14195-14225`).
  - copies go on a **dedicated `adapt_stream`**, optionally as one `cudaMemcpyBatchAsync` (`STRATA_DMA_BATCH`, 14270-14300); source pages pinned first (14249-14255).
  - the **device** residency table is patched incrementally (`strata::kernels::res_patch` over a ≤16 384-pair patch list, falling back to a full upload), with an optional pre-launch check that the device table matches the host one (`14119-14165`).
  - `AdaptGate` (`agate.has[layer]`) tells the verify window "an expert of layer *l* is still in flight": the host **waits at that layer's doorbell** before serving it (`generate.cpp:14227-14237`, `verify.cpp:3493-3496`). In all-resident mode the gate is waited *before* the launch (`verify.cpp:3357-3359`).
  - Eviction ordering is fenced: evicted pairs are marked non-resident in the host table, then an `adapt_fence()` waits for already-queued window work, before their slots are overwritten (14257-14268) — needed because with `--pipeline-windows` two windows are in flight.
- **Heat** for KV-grow slot stealing = `usage*1048576 − profile_rank`; a hot expert in a doomed slot is **moved** (device copy) into the loan region and the coldest slot is given up instead (`generate.cpp:10858-10873`).
- Learned profile is written back so the next start begins where this one ended (`expert_cache.hpp:58-70`, `--expert-profile-save`).

---

## 3. KV / QSA / GDN state

`QsaState` = the layer's *persistent* state for one sequence: KV pool, indexer pooled keys, rope tables, per-token step buffer — *"None of it is scratch — it survives every token"* (`core/layer.hpp:203-208`).

- **Formats** (`layer.hpp:210-238`): `k_pool/v_pool` fp16 `[page][kv_head][page_size][head_dim]` (default, `--kv fp16`, `generate.cpp:804`); INT8 codes + one fp16 scale per 64 (`--kv int8`, half VRAM, optional Hadamard rotate); Q4_0 with rotation; hybrid **K8V4 = 816 B/cell**.
- **Modes** (`layer.hpp:233-238`): `0` = every page in VRAM, identity table (default); `1` = **KV streaming** — authoritative K/V in pinned RAM, `--kv-resident` cells in VRAM, `map` resolves the selection on device; `2` = **ring** (`block % n_slots`) for the MTP drafter's window, with a host copy for resume.
- **Elastic KV (`--kv-grow`)** — the answer to "262K KV vs 8 GB": pools are CUDA **VMM** ranges of 2 MiB chunks reserved for the whole context but only *committed* for the cells reached (`core/vmm.cpp` = `cuMemAddressReserve/cuMemCreate/cuMemMap/cuMemSetAccess/cuMemUnmap` wrapper, plus the HIP equivalent). Grows in `STRATA_KV_GROW_STEP=8192`-cell steps by **taking the expert cache's top slots down to a floor of 128**; short requests hand chunks back and the slots are refilled with the profile's hottest experts. *"Neither side's addresses move, so every captured graph stays valid."* (`generate.cpp:10785-10950`).
- **Indexer**: pooled keys per layer (`idx_pooled`, `idx_dead`, `idx_block_pos`) with a per-token selection budget of `idx_top_k = 2048` cells (`geometry.hpp:46`, `layer.hpp:241-249`). A **cell** = one token's KV cell in the QSA pool; **cell0** = the first cell of a prompt-window range (`prefill/prefill.cpp:2925-2992`).
- **GDN (36 layers)**: `gdn_state_floats(g)` recurrent state + conv history, one contiguous carve per session, pinned-and-fixed buffers so captured graphs keep their pointers (`core/session.cpp:38-46,72-128,144-191`).
- **PLE history**: `NG_HIST = (conv_kernel−1)·ngram_size = 9` rows of `hc_dim` *normalized* gated values (`kernels/ngram.hpp:44`, `kernels/ple.hpp:1-30`).
- `window_ensure()` exists only in the Metal engine (`metal/src/engine/window.cpp:3497`), called from `prefill.cpp:2376` — on CUDA the equivalent is the VMM grow above. Do not cite it as CUDA behaviour.

---

## 4. Prompt / conversation persistence (`--serve`)

The design note is the best part (`generate.cpp:2428-2440`), **V**:
- *Positional* state (12 QSA KV pools + pooled indexer keys + drafter KV) is **never copied** — a cell is written once and read only later, so rewinding = writing from there again.
- *Running* state (36 GDN recurrences + conv, each QSA layer's indexer tail, PLE history) **is** a checkpoint: **≈118 MB**.
- `ConversationCheckpoint` = ids, image keys, `gdn/ple/tails/dead/block_pos` byte blobs, `dev_tag` (tag of a **VRAM copy** of GDN, `STRATA_CKPT_VRAM_SLOTS`), a read-only shared-prefix `pinned` flag for `key pin=N` fan-out, and a `PromptPlan` (chunk, loan, pipe value) so a resumed read continues in the same chunks (`core/conversation_cache.hpp:38-72`).
- Budget: `--conversation-cache-mib` (default sized from free RAM, cap 8192 MiB) and `--conversation-cache-slots 4` (`generate.cpp:1253-1254`). Parked K/V lives in `ConversationBuffer` 16 MiB segments (`core/conversation_buffer.hpp:37`), optionally from a shared **segment pool** `STRATA_PARK_SEGPOOL_MIB` (≤ ¼ of the conversation cache) (`generate.cpp:514-519`).
- Parked conversations' **VRAM** K/V copies give way to the live K/V under KV-grow, but the longest parked conversation's cells stay reserved (`generate.cpp:10922,10943-10947`).
- Multi-slot serving: `Verifier::init_slots/run_slots/run_slot_rows/batch_poll/batch_serve` put **S sessions' rows into the same window graph**, with `batch_serve` making *no CUDA call* until every layer has rung (`core/verify.hpp:252-298`).
- `--pipeline-windows N` (`generate.cpp:1104-1108, 6161-6250, 8472-8478`): a **second Verifier graph** (`ver_b`) alternating windows on the same session so a 2-stage layer split overlaps odd/even windows; costs a priced `kPipeWindowMib` out of the expert cache.

---

## 5. Speculation control flow — the load-bearing part

### Drafters (three, all optional, one per round)
| Drafter | How | Cost |
|---|---|---|
| **MTP** (`core/mtp.hpp`, `src/core/mtp.cpp`) | the model's own 1 MTP layer, captured graphs `round_exec_[T]` (batched first step) + `step_exec_[j]` per further step (`mtp.cpp:1798-1803, 1839-1868, 2005-2008`); own QSA K/V **ring**; **all 512 experts resident in VRAM (708 MB)** run through the grouped hit kernels; projections as Q8_0 through multi-column MMVQ; ~0.9 GB total (`mtp.hpp:10-19,47`) | graph launches + 1 sync |
| **DFlash2** (`core/dflash2.hpp`) | block drafter: 5 layers, hidden 2560, reads the target's hidden-state **taps** (mean of the 4 HC streams after layers 5,15,25,35,45) as context; anchor + 7 mask tokens → **7 drafts in one pass**; path chosen by a top-16-per-row + rank-256 bilinear selector; a ring of context taps plus an int8 *lineage log* (2.9 KB/position vs 40 KB K/V, 51 KB taps) with a 256 MiB stash for rebuilds (`dflash2.hpp:1-30, 105-113`) | graph + tap gather |
| **Suffix / prompt lookup** (`spec/suffix_drafter.hpp`) | trigram hash, 4 ways, ~20 B/token, O(1) append, extend-longest-match; **no weights, no GPU, microseconds** | ~0 |

**Policy**: per round, maximize `E[tokens committed]/T(round)` over {none, lookup k ≤ proposal, MTP k ≤ 8}, with per-position acceptance EMAs (lookup bucketed by match length) and a **measured** cost model (`spec/controller.hpp:1-45`); `draft_policy.hpp:1-30` adds the same comparison with online cost tables and drift/spike/order-violation detection. Defaults: `--spec` is 0 on CUDA (`generate.cpp:991-993`) but prompt-lookup on by default *raises* it to `--spec+2 ≤ 8` (`generate.cpp:4737-4762`); DFlash2 uses `--draft-cap` (8 on iGPU / Blackwell-48 GB, 6 on other Blackwell).

### The verify window = **one CUDA graph for all 48 layers**
- `cudaGraphLaunch(exec_[sel_long_][T], cs_)` — a single launch per window, graphs keyed by (long/narrow, T); a separate family `exec_nr_` is the doorbell variant (`verify.cpp:3386-3392, 664-665`).
- Per layer, inside the graph: `attn → mixer → gr_write → gr_read → moe_route → **doorbell** → shared expert → (device copy of the CPU's outputs) → combine → gr_write`. Deliberately split into `block_layer_pre[l]` / `block_layer_post[l]` because a one-layer-delayed CPU answer would combine layer *l+1*'s weights with layer *l*'s experts (the "L100 bug": fluent, wrong tokens) — *"the fix is to split the graph, not to delay the answer"* (`core/layer.hpp:149-176`).
- **Device→host coupling is a mapped-memory doorbell**, not a sync: the graph's `doorbell_publish[_res]` kernel writes the activation rows, ids and (optionally) routing weights into **host-mapped pinned** buffers `m_x_/m_ids_/m_w_` and increments `m_seq_` (`verify.cpp:2270-2281`, buffers allocated mapped+pinned at `verify.cpp:774, 988`). The host spins on `*seq < want` (`verify.cpp:3447-3450`), then runs the CPU expert pool for that layer (`verify.cpp:3507`), then writes `*flag = want` (`3539`). Flag A = the device-side plan is in place; flag B = the PCIe-share DMAs landed (`verify.hpp:708-711`).
- **Host compute**: `kernels/cpu/pool.hpp` `ExpertPool` — workers pinned to every physical core except core 0, **the host thread also drains** (`host_works=true`), measured *33.7 GB/s = 663.6 MB of expert blobs in 19.71 ms/token on 6 cores* (`pool.hpp:183-235`). AVX-512/AVX2 quant kernels under `src/quant/`.
- **Miss split is a measured ratio**: `--pcie-frac` = the share of missed experts whose weights are streamed H2D and computed on the GPU; default **0.55** for native packs (x16 link), 0.2 for canonical Q2_0, **0.15 on gfx12** (measured 94.6 vs 86.1 tok/s at 8K); scaled from a measured PCIe probe (`pcie_frac_for_gbps`, 5187-5230) and **auto-refined in the first decode windows** from the pool's µs/miss (`PcieAuto`, 13868-13891); optional per-layer rebalancing (`STRATA_PCIE_BALANCE`, `Verifier::set_pcie_balance`, `verify.cpp:3510-3513, 3745-3784`).
- **Zero-doorbell mode**: when the *device* residency table says every routed expert of the stage is resident, the graph plans the hits itself (`resident_plan`, `verify.cpp:2261-2266`) and the host does nothing for the whole window (`verify.hpp:579-585`, `verify.cpp:3430-3443`).
- **Synchronizations per window (steady state)**: 1 `cudaGraphLaunch` + 1 `cudaStreamSynchronize(cs_)` (+1 on the copy stream if the PCIe share was used) (`verify.cpp:3588-3602`), + 1 commit-graph launch which is **not waited** by default (`STRATA_COMMIT_ASYNC`, event `commit_done_` instead, `verify.cpp:3923-3940`), + 1 event wait for the commit only when the next stage/driver needs it (`wait_commit`, 3960-3975). Plus 48 host doorbell hand-offs — or **zero** in all-resident mode.
- **Head**: the argmax/sampling runs on device writing ids into **host-mapped** `h_out_` (*"m_out_ is the mapped h_out_: synced, it is readable"*), then the host reads them with plain volatile loads (`verify.cpp:3640-3662`). Greedy needs no extra sync at all.
- **Acceptance is exact by construction**: every kernel in the window is either the single-token kernel per token or a multi-token kernel whose per-token arithmetic is bit-identical, so *a draft is accepted exactly when greedy decode would have produced it* (`core/verify.hpp:1-16`). Acceptance itself is a host loop: `while (a < T-1 && window[a+1] == outv[a]) ++a;` (`generate.cpp:20664`).
- **Commit**: `Verifier::commit(n_keep)` launches `commit_exec_`, replaying the GDN conv/recurrent advance and indexer tail for the kept prefix and publishing the rejected tail as dead (`verify.cpp:3888-3945`); **T=1 windows self-commit and skip the commit graph** (3899-3902). The window appends K/V and indexer keys for all T positions and leaves GDN state untouched (`verify.hpp:1-16`).
- The speculative round therefore costs: (optional adapt thread) → drafter graph(s) → window graph (1 launch, 1 sync) → accept → commit graph (async). The drafter runs on **its own stream** and only reads this window's final rows (`verify.cpp:3925-3933`).

### Prefill (batched prompt path)
`prefill/prefill.hpp:1-11`: chunks of `chunk` tokens through all 48 layers; projections as **tensor-core GEMMs** (quantized weights dequantized to FP16 on the fly, BF16 used as-is); recurrences walk the chunk inside one kernel; **experts grouped by expert** — resident ones read from the VRAM tier (optionally MMQ reading cache slots directly, `STRATA_MMQ_DIRECT`), the rest **streamed from the pinned arena through a pinned ring on a copy stream**; a measured share computed on the CPU pool instead (`PrefillStats.experts_cpu`, `cpu_share_balanced` EMA, `prefill.hpp:33-49`).
Prompt scratch is **borrowed from the top slots of the expert cache** (`init(..., borrow, borrow_bytes)`, `prefill.hpp:76-83`; sizing/fallback in `generate.cpp:8566-8576, 8669-8712`) — buffers and expert slots trade the same memory.
`Prefill::draft_kv` (`prefill.cpp:2880-2960`) builds the **MTP drafter's K/V for prompt cells** in batches straight from the prompt's final residual rows (batch size = scratch/`per_row` rounded to 64, Q8_0 MMQ or FP16 GEMMs), instead of running the drafter once per prompt token.
Numbers in-code: prompt **2125 / 2368 / 2611 tok/s** for PLE direct/mmap/RAM on p620 IQ3_S 8K (`generate.cpp:5933-5935`); **2189 tok/s** prefill on an RX 7900 XTX (`generate.cpp:2777-2779`).

---

## 6. Weights loading, packs, PLE

- **Pack** = `<pack_dir>/index.txt` + `.bin` files written by Python tools; the loader is a *dumb* copier: flat index → one arena at recorded offsets as **plane segments** (codes / scales / offset), because a scale plane changes width (`core/weights.hpp:24-33`). Kinds: `Verbatim`, `Bf16InF32` (take the high 16 bits — free), `F32`, `F16InF32` (`weights.hpp:36-42`). fp16 scale planes are widened to f32 once at load (`weights.hpp:11-16`). Staging is 8 MiB source chunks read+uploaded pipelined (`weights.cpp:27-31`); `LoadReport` reports `re_rounded`, `bytes_saved`, `read_ms`, `upload_ms` (`weights.hpp:110-117`). `pool_bytes()` gives the arena size *without loading* so a plan that cannot fit is refused at startup (`weights.hpp:119-124`).
- **PLE = the model's n-gram side network** (per-layer token embedding + gated conv), not a cache: `ngram_rows()` is a **host** hash of the last three token ids → 16 row indices (64-bit multiply/xor, `% head_vocab_size`, EOS cuts propagate forward) because "ggml has no int64 and no xor" (`kernels/ngram.hpp:8-14, 90-100`); the table `per_layer_token_embd.weight` is `[160, 320001536]` **IQ4_NL = 28.8 GB**, 90 B/row, and is the *only* tensor read from the original GGUF rather than the pack (`ngram.hpp:10-12, 50-57`). Formats IQ4_NL/Q5_0/F8_E4M3/Q5_1/Q8_0/Q4_0/BF16/NVFP4 in one table-driven list (`ngram.hpp:60-77`).
- `PleTable` I/O modes: **Direct** (default, `io_thread`, `max_inflight`, row cache, **SSD keep-alive** 100 ms because some SSDs stall 50-150 ms after 250 ms idle), **Mmap**, **ram** (`generate.cpp:5897-5927`); a startup probe measures rows/s and only *recommends* mmap (`5996-6045`). Auto-lock-in-RAM policy requires `table + full expert arena + 8 GiB` free (`core/ple_residency.hpp:25`, `generate.cpp:5929-5970`; the test pins IQ3_S on 64 GB = **not** admitted, `ple_residency_test.cpp:22-38`).
- In the decode graph the window's PLE rows are gathered by the **host** into mapped `h_ple_` and the flag ordering deliberately overlaps those NVMe reads with the drafter and layer 0 (`verify.cpp:3310-3331, 3434-3442, 3535-3541`).

---

## 7. Steady-state memory map (IQ3_S, 8 GB-class box)

| Tier | Contents | Size | Movement protocol |
|---|---|---|---|
| **VRAM** | dense arena (4.522 GiB engine form) | 4.522 GiB | written once at load |
| | session: GDN recurrences+conv, PLE hist, rope, indexer pools, QSA KV (fp16/int8/Q4/K8V4; either full, streamed, or VMM-elastic) | 0.1 GiB state + 3.2–6.3 GiB KV @262K [E] | device-only; elastic = 2 MiB VMM commit/unmap |
| | MTP drafter (incl. 512 experts) | ~0.9 GB | static; *lent* to the prompt ring under `STRATA_MTP_ROOM_MIN` |
| | output head | 0.41 GiB | may fall back to mapped host RAM |
| | expert cache = everything that is left, pre-filled from the profile | slots × blob (112-212 slots cited for 8 GB/128K) | H2D copies on `adapt_stream`, ≤96 per 4 rounds; incremental device-table patch |
| **Pinned RAM** | full expert arena (51 GiB IQ3_S) or file-backed mmap; KV host copy for `kv_mode 1/2`; the mapped staging buffers of every captured graph (`h_x_, h_ids_, h_w_, h_ymiss_, h_ple_, h_out_, h_seq_, h_flag*`); prompt ring | tens of GiB | `pin_blobs` on swap windows; ring for prefill; doorbells by plain store/load |
| **RAM (pageable)** | conversation checkpoints (~118 MB each) + parked K/V segments (16 MiB segments / segment pool) | `--conversation-cache-mib`, ≤8 GiB, ≤4 slots | copy on park/resume; VRAM copies evictable |
| **Disk** | pack (`index.txt` + `.bin`), GGUF shards (native projections, PLE table), `profile.txt` | — | profile read at startup; PLE rows Direct/Mmap; learned profile written on exit |

## 8. What Strata has that we don't (architecture deltas)
1. **One graph per token/round**, not per layer — with device→host **doorbells in mapped pinned memory** and host-side CPU expert execution injected *inside* the graph (`layer.hpp:149-176`, `verify.cpp:2270,3447-3539`).
2. **Zero full syncs per layer**: 1 stream sync per window; 0 host involvement at all when the device residency table is all-resident.
3. A **CPU expert pool with the host thread included**, sized to all physical cores, used as a first-class compute tier, with the CPU/GPU miss split continuously re-balanced against measured link bandwidth (`pool.hpp:183-235`, `generate.cpp:5187-5236, 13868-13891`).
4. **Static profile plan + online gain-based swaps**, never LRU eviction; the cache is full from the first token.
5. **Elastic KV sharing the same device arena as the expert cache** via CUDA VMM, so a long context buys cells with expert slots and back — with graphs still valid because no address moves (`generate.cpp:10785-10950`, `core/vmm.cpp`).
6. **Speculation as an economics problem**: per-round source/k selection against a measured cost model, plus a free suffix drafter, and exact-by-construction acceptance (`spec/controller.hpp`, `verify.hpp:1-16`).
7. Prompt scratch, expert slots, parked-conversation VRAM and the output head are all **one fungible budget** with an explicit degradation ladder instead of a failed start (`generate.cpp:8539-8760`).

**Not inspected in this pass** (flagging so the report doesn't overclaim): `src/split/**` beyond headers — it is a *separate* `fnx`-namespace engine for FF-sliced multi-GPU runs (`split/src/engine.cu:1-3`, `split/src/expert_residency.hpp` picks cold experts for RAM under a window floor); `src/quant/**` kernel internals; `src/kernels/qsa.hpp` selection internals beyond the header contract; `conversation_file.cpp` session save/load.