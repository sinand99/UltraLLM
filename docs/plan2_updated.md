# Plan v2 — 262K coding engine for OMP, no MTP, big expert cache, Q8 n-gram, CPU vision

Refreshed against the new constraints. I re-checked the OMP (oh-my-pi) provider requirements, the Q8 mmproj file, and the UEFI tensor-unlock tooling before rewriting the affected sections. Everything not mentioned here (GGUF reader, CPU reference-first parity strategy, AVX2 expert kernels, CUDA-graph decode, spin-flag CPU/GPU handshake, large pages, CCD pinning, lossless repack) carries over from v1 unchanged.

---

## 1. What changed and why it matters

| v1 | v2 | Consequence |
|---|---|---|
| MTP drafter in VRAM (~1.1 GB) | **Dropped** | ~1.1 GB freed → expert cache grows; no MTP phase, no quimmedes download. **Prompt-lookup drafting stays** — it is not MTP, it's lossless, and it's the big win for coding (file reproduction/edit tasks) |
| 32K default, 262K optional | **262K is the design target** | KV streaming + block-sparse prefill attention become core, not optional; **session prefix caching becomes the #1 feature** |
| ~1 GB expert cache | **~2.4–2.7 GB (~1,100–1,300 experts)** | CPU expert bytes/token drop ~40–50% on skewed coding routing |
| KV mostly VRAM-resident | **Minimum VRAM KV**: 4K tail + staging only; full Q8 KV in RAM | ~1 ms/token PCIe gather at 262K — cheap because QSA only reads 2048 selected cells + tail per layer |
| IQ4_NL n-gram shard (28.8 GB) | **Q8_0 shard, 50.6 GiB** (= 54.4 GB decimal; 51.2B params × 8.5 bpw) | Near-lossless table (quality ↑), trivial dequant (speed ↑), row stride 90 B → **170 B**, still 16 rows/token |
| Vision optional/deferred | **CPU vision, mmproj Q8_0 (588 MB)** | Zero VRAM cost; the ggml-org `mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` is the right file [[19]] |
| Stock tensor rates | **UEFI-unlocked FP16/BF16/TF32 (~2×)** | Prefill GEMM ceiling doubles; design is already PCIe-bound, so this is headroom, not 2× end-to-end [[23]][[27]] |
| HTTP server optional | **Core deliverable (P7)** | OMP is the target client; it needs OpenAI Chat Completions (or Anthropic Messages), SSE, tool calls, and `thinking_token_budget` [[2]][[6]] |

**The single most important finding for your use case:** the measured OMP tuning writeup (Qwen3.8-27B on local GPUs) cut average turn latency from ~28 s to ~7 s mostly via **warm prefix cache + thinking budget + append-only context**, not raw tok/s [[6]]. A follow-up turn on a cached conversation should start in **under ~2 seconds regardless of conversation length** — that is the metric this engine must hit, and it's exactly what a 262K agent conversation needs. Cold-prefilling 100–260K tokens every turn would take minutes; we will never do that twice.

---

## 2. Refreshed memory map (262K preset)

**VRAM — 8 GB (~7.4 GB usable after WDDM/desktop ~0.6 GB):**

| Component | GB | Notes |
|---|---|---|
| Dense weights (all non-expert) | 3.65 | unchanged from v1 |
| GDN F32 states + conv + PLE conv history | 0.12 | must be resident, updated every token |
| **Indexer pool cache, FP16, full 262K** | 0.20 | 12 layers × 65,536 pools × 128 × 2 B. **Stays fully resident** — it's scored every token (201 MB/token of VRAM reads ≈ 0.4 ms); streaming it over PCIe would cost ~8 ms/token. F32 toggle = 0.40 GB if parity tests ever demand it |
| **KV: 4K-token resident tail + gather staging** | ~0.12 | QSA always keeps the tail; recent cells hit VRAM, older selected blocks stream |
| Workspace + graphs + DMA ring | 0.40 | |
| **Expert cache (auto-sized remainder)** | **~2.4–2.7** | ~1,100–1,300 experts (avg 2.1 MB; variable-size slabs per layer quant class) |

**RAM — 64 GB:**

| Component | GB |
|---|---|
| Routed experts, pinned large pages | 50 |
| **Full Q8_0 KV + Hadamard, 262K** (13.7 KB/token) | 3.6 |
| PLE row cache (raw 170 B Q8 blocks → ~15M rows) | 2.5 |
| Vision Q8 weights | 0.6 |
| Session checkpoints (GDN snapshots ×2–4 + conv/PLE history) | 0.3–0.5 |
| Engine + IO + HTTP | 0.5 |
| Windows minimal | ~4 |
| **Total** | **~61.5–62** ✓ |

**Disk:** shard 1 (54.8 GB) + Q8 n-gram shard (54.4 GB) + mmproj (0.59 GB) + repacked expert arena (~50 GB) ≈ **165 GB → keep ≥ 200 GB free**. Note: DASLab's own shard 2 is IQ4_NL for all four variants [[8]], so your Q8 table is an alternate shard-2 replacement (a format Strata's engine explicitly supports). The loader must key off the tensor's GGUF type, not the filename: same tensor `per_layer_token_embd.weight [160, 320001536]`, type Q8_0, row = 5 blocks × 34 B = 170 B.

**Two-session preset (optional):** OMP subagents issue concurrent requests. Default = **1 active session @262K, requests queued FIFO**; optional 2-session mode caps each at 128K (2 × 1.8 GB KV). Recommend `task.maxConcurrency: 1` (or 2 in the 128K mode) — this box serves one agent well; more just splits the same prefill rate [[6]].

---

## 3. Long-context KV design (minimum VRAM, stream from RAM)

- **KV format: Q8_0 + Hadamard rotation** (rotate K/V before quantize, inverse on the value output — the llama.cpp/Strata technique). **Not q4** — Strata measured q4 KV as "measurably less precise on long documents" (+8–12% perplexity); you said no quality sacrifice, so q8 is the floor.
- **Decode attention:** the flash-decode kernel reads the resident 4K tail from VRAM and **gathers selected older blocks directly from pinned host KV over PCIe (zero-copy)** — 12 layers × 2048 cells × 1 KB ≈ 25 MB/token ≈ ~1 ms at PCIe 4.0 speeds. Selection is in 4-token micro-blocks → contiguous 4 KB reads, coalesced. No DMA descriptor lists, no extra kernel.
- **Prefill attention (the hard kernel, flagged honestly):** never materialize masks, never gather per-query. Above ~64K context use **block-major block-sparse flash attention**: invert the indexer selection (block → query-tile lists), stream each K/V block once per batch, accumulate into all queries that selected it. This bounds K/V traffic by *context size* per batch (~3.2 GB), not by queries × budget (which would be ~200 GB/batch and kill prefill). ≤32K context: plain dense causal FA is cheaper and simpler.
- **Indexer scoring** at 262K prefill ≈ 105 TFLOP total — ~2–3 s on the unlocked card, pools resident, fine.
- **Rollback/truncation** is trivial with ring-buffer KV + pool caches; recurrent-state rollback uses checkpoints (§5).

---

## 4. Bigger expert cache + the scheduler

- **Auto-sized at load:** cache = free VRAM − fixed allocations − 0.25 GB margin. Slab allocator with size classes (IQ2_S-layer experts ~1.4–2.0 MB, IQ3_XXS ~1.6–2.2, IQ3_S ~2.3, IQ4_XS ~2.7).
- **Policy:** LFU with exponential decay + **persisted per-project routing profile** (learned expert frequencies saved to disk; warm-start on launch — coding sessions reactivate the same expert population). Promotion is async over the DMA ring during GPU idle windows; never evict mid-token.
- **Predictive promotion:** during the CPU-bound phase of token *t*, prefetch the union of token *t−1*'s top-10 and the session hot set for the next layers — routing is temporally correlated, especially inside a code span.
- **CPU/GPU split autotuner** (from v1) now rebalances around the bigger cache: with ~45% of activations cache-hit on coding workloads, CPU reads ~0.55 GB/token (~11 ms) while GPU does dense (6.6 ms) + indexer (0.4) + KV stream (~1.0) + ~70–100 streamed non-cached slots (~6–8 ms) → **~14–16 ms/token**.
- **Phase-adaptive VRAM (new tweak):** during *cold prefill* the cache is cold anyway — temporarily shrink it to ~0.5 GB and grow activation buffers to run **ubatch 8192** (halves per-token expert PCIe traffic vs 4096). Restore the big cache when decode starts. Lossless, and it makes full-context prefill ~2× cheaper.

---

## 5. Session prefix cache — the feature that makes OMP usable

Agent turns resend the whole conversation; the cache must survive **all** recurrent state, not just KV:

**Checkpoint = {QSA KV length + cells, indexer pool length, GDN states (113 MB), conv states (4.4 MB), PLE conv history (0.37 MB), last-3-token window (for the n-gram hash), token count}.**

- On each request: tokenize → rolling-hash the prompt in 1K-token blocks → find the longest checkpointed prefix → `memcpy` restore (~5 ms for 113 MB) → **prefill only the suffix**.
- Checkpoints taken at turn boundaries (keep last 2–4 per session, ~0.5 GB RAM) and at draft-start (for prompt-lookup rejection rollback: recompute the accepted prefix through GDN, ~0.1 ms/token).
- **Cache-hit reporting:** return `usage.prompt_tokens_details.cached_tokens` — OMP users watch this number; target ≥95% on append-only conversations [[6]].
- **Hygiene that keeps hits high (document in README, configure in OMP):** `appendOnlyContext: "on"`, compaction threshold 200K (late compaction), artifact spill 10 KB so giant tool outputs don't rewrite the prompt head [[6]]. Compaction or an early-prompt edit invalidates everything after it — that's inherent, and the engine should log it loudly.
- Optional later: persist checkpoints to NVMe for resume across engine restarts.

**Suffix prefill cost honesty:** even a 200-token suffix touches ~98% of experts in one batch (~31 GB of union reads before cache hits). With cache hits + CPU/GPU parallel share, expect **~0.5–2 s TTFT per cached turn** — matching the "under 2 seconds however long the conversation" reference [[6]].

---

## 6. Lossless speed tweaks (added/kept, ranked for coding)

1. **Session prefix cache** (§5) — minutes → seconds per turn [[6]].
2. **Prompt-lookup / suffix drafting**, adaptive span 8–64 tokens, verified in one batched pass. On copy-heavy edits the drafted tokens repeat context, so expert unions stay small and acceptance runs 50–60 tokens (the measured 3× case). Autotune span from acceptance + union size; exact output guaranteed. This replaces MTP's role at zero VRAM cost.
3. **`thinking_token_budget` + per-role effort** (harness-side, biggest token-count lever): the template defaults to `xhigh` when no effort is sent, which costs ~6–7× the tokens/time of medium [[6]]. Engine implements the hard budget (force-close the think block at N tokens, then answer) and `reasoning_effort` low/medium/xhigh; OMP sends budget via `compat.extraBody` [[6]].
4. **Phase-adaptive VRAM + ubatch 8192** (§4).
5. **Expert cache warm profiles + predictive promotion** (§4).
6. **PLE hot-set preload:** at startup load the top ~2M rows from the persisted coding frequency profile (~340 MB of the 2.5 GB row cache) — most bigram lookups never touch the SSD during a session. Q8 rows dequant in-register on gather (cheaper than IQ4_NL's LUT).
7. **Fused router → top-10 → dispatch** on GPU writing slot lists straight to pinned memory; CPU workers spin on flags, zero host round-trips.
8. **KV tail residency + zero-copy block gather fused into flash-decode** (§3).
9. Carried from v1: whole-step CUDA graph with device-side sampling, spin-flag handshake, Q8_0 activation quant + `maddubs` AVX2 dots, large pages, 6-threads/CCD pinning, prefetch, double-buffered DMA ring, persisted autotune profile, token-healing SSE + keep-alive.

**Quality guards (non-negotiable):** Q8_0+Hadamard KV, FP16 indexer pools (F32 toggle), FP32 accumulation everywhere, F32 GDN state, Q8_0 n-gram table, exact verification of every drafted token, parity gates vs the pinned llama.cpp oracle at 4K/32K/128K/262K + needle tests + a code-edit regression suite.

---

## 7. CPU vision (mmproj Q8_0, 588 MB)

- File: `ggml-org/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` [[19]]. ViT: 27 layers × 1152 hidden, 16 heads, FFN 4304, `gelu_pytorch_tanh`, patch 16 / temporal 2, 2×2 spatial merge → projector to 2560, 2304 position embeddings (interpolated), **no deepstack** (simpler than Qwen3-VL).
- **AVX2 Q8_0 GEMM** (`maddubs` int8 dot, FP32 accum), 12 threads, weights in normal RAM (0.6 GB). ~0.55B params → **~1–3 s per 1024×1024 image** (~0.7 s at 512²), runs once before prefill; GPU VRAM untouched.
- Integration details that must be right: **mrope positions (t,y,x)** with interleaved sections [11,11,10] for image tokens (text tokens use t=y=x — v1's text-only RoPE simplification ends here); image tokens hash as `image_token_id 248056` in the PLE window; `<|vision_start|><|image_pad|><|vision_end|>` framing per the chat template; OpenAI `image_url` and Anthropic image blocks both accepted.
- Parity gate: image→caption greedy match vs llama.cpp's mmproj path on 10 screenshots/diagrams.

---

## 8. UEFI tensor unlock — what it actually buys

The tooling is real and covers your card: `nv-uefi-unlocker` boots from USB and lifts NVIDIA's half-rate FP16/BF16 tensor cap on RTX 20/30/40 under Windows, with the consolidated suite reporting the full **2.00× FP16→FP16 rate**, no VBIOS flash [[23]][[27]][[28]].

- **Decode: ~0% change.** Decode GEMV is memory-bandwidth-bound; tensor issue rate is irrelevant.
- **Prefill: ceiling ~2×, end-to-end +10–25%.** Our design already streams experts over PCIe (~26 GB/s), which is the binding constraint; the unlock guarantees the MMA GEMMs (even at ubatch 8192, N≈160 tokens/expert) and the sparse-FA/indexer math never become the bottleneck, and it shrinks the compute term that does overlap imperfectly.
- **Keep FP32 accumulation** — the unlock restores rate, not precision; no quality trade.
- **Validation & stability:** `fnx_bench --gemm` before/after to confirm the 2× on sm_86; 1-hour soak at full prefill load watching GDDR6X junction temps and clocks (consider a slight power limit/undervolt); re-apply after clean driver installs; note it's a runtime UEFI patch, so a failed boot path just leaves stock rates [[28]].

---

## 9. OMP integration (core deliverable)

OMP auto-discovers llama.cpp on `:8080` but for a custom engine you declare a provider; it speaks `openai-completions`, `openai-responses`, or `anthropic-messages` [[2]]. We implement **OpenAI Chat Completions + Anthropic Messages** (both cheap once the core exists), `GET /v1/models` for discovery, SSE streaming with `reasoning_content` deltas (qwen thinking format), tool-call parsing (Qwen XML → OpenAI `tool_calls` / Anthropic `tool_use`), `thinking_token_budget`, `reasoning_effort`, abort-on-disconnect with state rollback, and `cached_tokens` usage reporting [[2]][[6]].

Ready-to-ship `~/.omp/agent/models.yml`:
```yaml
providers:
  fnx:
    baseUrl: http://127.0.0.1:8080/v1
    api: openai-completions
    auth: none
    models:
      - id: qwen3.8-flash-next
        name: Qwen3.8 Flash Next (fnx)
        contextWindow: 262144
        maxTokens: 32768          # thinking + full file writes, no truncation
        reasoning: true
        input: [text, image]
        tokenizer: qwen3
        thinking:
          mode: effort
          efforts: [low, medium, xhigh]
          defaultLevel: medium
        compat:
          extraBody:
            thinking_token_budget: 7500
```
And `config.yml` essentials (adapted from the measured tuning run [[6]]): roles `default: medium`, `plan/slow: xhigh`, `task/smol/tiny/commit: low`; `task.maxConcurrency: 1` (2 only in the 128K two-session preset); `tools.artifactSpillThreshold: 10` (+10 KB head/tail); `compaction.thresholdTokens: 200000`; `provider.appendOnlyContext: "on"`; `streamFirstEventTimeoutSeconds: 900`, `streamIdleTimeoutSeconds: 900`. `maxTokens: 32768` matters: with a 7.5K thinking budget, the old 8192 default truncated file writes mid-tool-call [[6]].

---

## 10. Refreshed performance targets

| Metric | Target (realistic) | Basis |
|---|---|---|
| Decode, ≤32K ctx | **60–75 t/s** | dense 6.6 ms + small KV term; CPU ~0.55 GB after cache hits |
| Decode, 128K | 55–68 t/s | +~0.7 ms KV stream |
| Decode, 262K | **50–65 t/s** | +~1.0 ms KV stream, 0.4 ms indexer |
| Edit/copy-heavy tasks (prompt-lookup) | **100–180 t/s effective** | 50–60-token accepted spans, exact output |
| **TTFT, cached OMP turn** (200–2K new tokens) | **~0.5–2 s** | suffix-only prefill + checkpoint restore |
| Cold prefill, 32K | 500–1,000 t/s | PCIe-streamed experts, ubatch 4096–8192 |
| Cold prefill, full 262K | **~1.5–3 min** | ~32 ubatches × ~42 GB PCIe + sparse-FA/indexer; unlock keeps compute off the critical path |
| Vision, 1024² image | ~1–3 s (CPU) | 0.55B Q8 params, AVX2 int8 |
| Startup | < 25 s | 50 GB arena read + pin + warm profiles |

---

## 11. Refreshed phase plan

| Phase | Deliverable | Gate |
|---|---|---|
| P0 | Downloads (IQ3_S shard 1, **Q8 n-gram shard**, **mmproj Q8** [[19]], allocation txt) + SHA256; VS2026/CUDA 13.4 solution; GGUF reader accepting Q8_0 shard 2 | `fnx_pack --inspect` matches allocation histogram |
| P1 | FP32 CPU reference (text), tokenizer, all qwen4exp math | 100% greedy parity vs pinned llama.cpp oracle |
| P2 | CUDA dense GEMV + fused HC + embed/output | parity; ~20–30 t/s |
| P3 | GDN recurrent + QSA decode + **Q8 KV + Hadamard** | parity incl. rotated-KV path |
| P4 | AVX2 expert kernels (6 formats) + CCD pool + large pages + overlap | ~40–50 t/s |
| P5 | Whole-step graph + DMA ring + **auto-sized ~2.5 GB expert cache** + split autotuner | 55–70 t/s @32K |
| P6 | PLE Q8 direct-IO + row LRU + hot-set preload; repack; **session prefix cache + checkpoints** | cached-turn TTFT < 2 s on a 100K-token conversation |
| P7 | **OMP server**: OpenAI + Anthropic, SSE, tools, thinking budget, `/v1/models`, abort, `cached_tokens` | full OMP coding session end-to-end; ≥95% cache hits on append-only turns |
| P8 | Prefill MMA + expert streaming + dispatch + **ubatch 8192 prefill-mode**; **prompt-lookup drafter** | 500–1,000 t/s @32K; ×2–3 on file-repro task |
| P9 | **262K**: KV streaming window + **block-major sparse FA** + FP16 pools; 2-session preset | needle pass @262K; code-edit regression clean; cold 262K < 3 min |
| P10 | **CPU vision Q8 + mrope + image API** | image parity vs llama.cpp; OMP screenshot task works |
| P11 | **Unlock A/B bench**, thermal soak, profile persistence, bench protocol (varied prompts, warmup discarded, spreads), README + OMP configs | beat Strata/llama.cpp on this box, documented |

**Risk deltas:** MTP risks removed. New top risks: (1) block-major sparse FA is the hardest kernel — mitigate with the ≤32K dense fallback and a dedicated correctness fuzz vs dense attention; (2) prefix-cache invalidation subtleties (recurrent state + PLE hash window must checkpoint together) — covered by P6's restore-and-continue parity test; (3) RAM pressure in 2-session mode — preset caps contexts, engine refuses overcommit; (4) unlock stability — P11 soak, stock-rate fallback is automatic.

Want me to start with P0 + the P6 checkpoint format design (it touches every later phase), or with the P7 server skeleton so you can wire OMP up early against a stub engine?