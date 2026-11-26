I've got the model card. Now let me dig into the base model architecture, the two arXiv papers (GSQ and RCO), and the three example engines in parallel.
The model card, papers, and example engines are clear so far. Now I need the exact tensor/quant allocation for IQ3_S, the model config, GGUF metadata, and details of how existing engines split this hybrid model between an 8 GB GPU and system RAM. Let me dig deeper.
# Research complete — here is the full picture and the build plan

Sinan, I read the DASLab model card, both shards' GGUF metadata, the **actual per-tensor RCO allocation file**, the base model's `config.json`, the GSQ/RCO arXiv papers, the `qwen4exp` graph implementation in llama.cpp, Strata's engine docs, and all three example engines. Below is everything that matters, then a concrete, machine-specific plan.

---

## 1. Executive summary

**What you're running:** Qwen3.8-Flash-Next is a 125B-param hybrid MoE (6B active/token) + a 51.2B-param n-gram lookup table, 48 layers, 512 experts/layer (10 routed + 1 shared active), Gated DeltaNet linear attention in 36 layers + Qwen Sparse Attention (QSA) in 12, a 4-branch "hyper-connection" residual stream, and a 1-layer MTP draft head (not in this GGUF — available separately) [[4]].

**The single most important finding:** the "IQ3_S" file is **not** uniformly IQ3_S. RCO assigned **10 different quant formats** per tensor. Your engine must implement exactly this set — nothing more:

| Role | Formats actually present in IQ3_S shard 1 |
|---|---|
| Routed expert gate/up (48 layers) | **IQ2_S ×20 layers, IQ3_XXS ×17, IQ3_S ×10, IQ4_XS ×1** |
| Routed expert down | **IQ4_NL ×39 layers, Q2_0 ×9** |
| Dense (attn/SSM/shared/router) | Q6_K, Q5_K, Q4_K, IQ4_XS, Q8_0 (1 tensor), BF16, F32, F16 (1 tensor) |
| Embeddings / output head | IQ4_XS / Q6_K |
| N-gram table (shard 2) | IQ4_NL only |

(From `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.rco-allocation.txt`: `BF16=484, F16=1, F32=292, IQ2_S=40, IQ3_S=20, IQ3_XXS=34, IQ4_NL=86, IQ4_XS=45, Q2_0=9, Q4_K=47, Q5_K=35, Q6_K=129, Q8_0=1`.)

**GSQ/RCO runtime implication: zero.** GSQ learns grid assignments + scales at quantization time via Gumbel-Softmax and *projects back into standard GGUF scalar formats*; RCO is a budget-constrained type-assignment search (arXiv 2604.18556 / 2605.00649). The shipped files "are standard GGUF and run unmodified in llama.cpp" — so **no special kernels, no codebooks beyond the standard GGUF ones**. The papers tell you the quality is near-BF16 (task avg 93.26 vs 93.12 BF16), so IQ3_S is the right quality pick; they change nothing about how you execute it.

**The proven memory split for your box** (this is exactly what Strata does on 8 GB cards, and what the DASLab card's memory section implies):
- **VRAM (8 GB):** all non-expert weights (~3.65 GB), KV + GDN states, MTP drafter, and a hot-expert cache.
- **RAM (64 GB):** all 24,576 routed experts (~50 GB), pinned; CPU computes the ones the GPU doesn't hold, *in parallel* with the GPU.
- **NVMe:** the 28.8 GB n-gram table, memory-mapped/direct-IO, **16 rows × 90 bytes per token** — tiny, sparse reads.

**Realistic targets on 5900X + 3070 Ti + 64 GB DDR4** (derived roofline in §3, sanity-checked against Strata's published 53 t/s IQ3_S on a 12 GB RTX 5070 + 6-core 7600): **45–60 tok/s decode** tuned, **65–90 effective with MTP + prompt-lookup speculation**, **~500–1,000 tok/s prefill** at large ubatch. Baseline llama.cpp on this class of hardware is ~30 t/s [[44]].

---

## 2. Research findings (the details that drive the design)

### 2.1 Exact architecture (from `config.json` + GGUF metadata + `qwen4exp.cpp`)

| Parameter | Value |
|---|---|
| Hidden / layers / vocab | 2560 / 48 / 248,320 |
| Layer pattern | 12 × (3× GDN→MoE, 1× QSA→MoE); QSA at layers 3,7,…,47 |
| GDN | 16 QK heads × 128, 48 V heads × 128 (3 V heads share each K head), conv kernel 4, state 128×128/V-head, F32 state (`mamba_ssm_dtype: float32`) |
| QSA | 24 Q heads / 2 KV heads × **256** dim, partial RoPE 64 (θ=1e7, mrope sections [11,11,10] — text-only ⇒ plain partial RoPE), per-head Q/K RMSNorm, sigmoid output gate |
| QSA indexer | MQA: 4 Q heads × 128, 1 shared K head; keys mean-pooled in **blocks of 4**, norm+RoPE; score = Σₕ ReLU(qₕ·k_pool)/√128; **top-512 pools (=2048 tokens) + incomplete tail always kept** |
| MoE | 512 experts, top-10 softmax + renormalize, SwiGLU 640 intermediate; shared expert 640 with sigmoid gate |
| Hyper-connections | 4 residual streams (10240-wide), low-rank 320 gates: grouped RMSNorm → down(+inject) → ×¼ → SiLU → up → sigmoid read-gate → mean of streams; write = 2·sigmoid(inject); **the final HC mixer replaces output_norm** |
| PLE / n-gram | Layer 1 only; 16 heads (8 bigram + 8 trigram); `row = (XOR of tokenᵢ×multiplierᵢ) % vocab[h] + offset[h]` (uint64, EOS resets window); gather 16×160 = 2560-dim; key/value proj + signed-sqrt-sigmoid gate + depthwise conv k=4 **dilation 3** + SiLU |
| Context | 262,144 native |
| MTP | 1 QSA layer + own MoE/HC, fed by `[enorm(embed(t+1)); hnorm(h_t)] → eh_proj` per stream; reads the **wide 10240 residual** before the final mixer; shares embed/output |

Key sources: the GGUF metadata (`qwen4exp.*` keys, tensor shapes like `attn_qkv [2560,10240]`, `ffn_down_exps [640,2560,512]`), and llama.cpp's `src/models/qwen4exp.cpp` which I read in full — it is your **ground-truth spec** for every formula above (HC mix/combine, PLE hash, indexer pooling/top-k/tail, gated delta rule wiring, MTP graph).

Two consequences that make this model *fast on weak hardware*:
1. **QSA caps attention reads at ~2048 tokens/layer regardless of context** → long-context decode stays cheap; only the tiny indexer pool cache (≈384 B/token) grows linearly [[3]].
2. **The n-gram table is a pure lookup** (16 scattered 90-byte rows/token ≈ ≤16 4K pages) → SSD-resident is fine; DASLab explicitly documents this tier ("shard 2 can stay memory-mapped on disk… keep it on an SSD").

### 2.2 The files

| File | Size | Notes |
|---|---|---|
| `IQ3_S/…-IQ3_S-00001-of-00002.gguf` | 54.8 GB | 1223 tensors; SHA256 `4c1eb2ce…f40a14d75f8620fb…` (full hash on the file page) |
| `IQ3_S/…-IQ3_S-00002-of-00002.gguf` | 28.8 GB | 1 tensor: `per_layer_token_embd.weight [160, 320001536]` IQ4_NL |
| `tensor-allocation/…IQ3_S-00001-of-00002.rco-allocation.txt` | 39.4 kB | per-tensor types — **parse this in your loader tests** |
| `mmproj-…-BF16.gguf` | 0.91 GB | optional vision (ViT 27×1152, patch 16, merge 2, no deepstack) |
| MTP drafter (separate repo `quimmedes/Qwen3.8-Flash-Next-MTP-GGUF`) | Q2_0 1.18 GB / Q4_0 2.36 GB | the DASLab GGUF **drops the MTP head** (converter limitation); these re-converted packs work [[50]] |

Download with built-in `curl.exe` (no Python needed):
```
curl.exe -L -C - -o IQ3_S-00001.gguf "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
```
(same pattern for shard 2, allocation txt, mmproj, and the MTP file). Verify SHA256 with `certutil -hashfile`.

### 2.3 What the example engines teach (and what to take)

- **Strata** (MIT, C++/CUDA, runs on RTX 30 via CUDA 12/13 packages): the architecture to beat. Its docs state the exact split: *GPU = attention/DeltaNet mixers, gated-residual weights, routers, shared experts, output head, MTP layer, KV, + adaptive expert cache; RAM = all 24,576 experts pinned, CPU computes non-cached experts with AVX2 ggml i-quant kernels concurrently; SSD = n-gram table read unbuffered (`--ple-io direct`)*. Measured IQ3_S: **53 t/s chat / 46 t/s @128K / 1,620 t/s prefill @32K** on RTX 5070 12 GB + Ryzen 5 7600 + DDR5-5200, MTP on (`--spec 4 --spec-min-p 0.5`). Also: KV streaming (KV in RAM, 32K resident window) and q4/q8 KV with Hadamard rotation. **Your engine should replicate this tiering with hand-written kernels and a better CPU/GPU split scheduler.**
- **Basalt** (MIT): Blackwell sm_120-only — **won't run on your 3070 Ti**, but its "resident experts / expert tier" design and one-pass loader validate the approach.
- **tinyinfer** (MIT, ~2,200 LOC, zero deps, MSVC + CUDA 13, sm_86): the *philosophy* to copy — hand GEMV (warp-per-row, R rows/warp autotuned, 16 B loads, int8/int4 dequant fused), split-K GQA flash-decoding, **whole-decode-step CUDA graph capture with token/pos read on device**, CPU reference + kernel-vs-reference tests, 77% of peak bandwidth achieved. Your engine is "tinyinfer grown up for qwen4exp."
- **llama.cpp**: qwen4exp supported since v0.4.0 [[34]]; use a **prebuilt Windows release binary as your correctness oracle and speed baseline** (no CMake needed — you never build it). Note its i-quant decode cost: DASLab measured Q2_0 at **1.9× decode / 3.4× prefill** vs IQ2_XS purely from format decode cost — grid-lookup dequant is the enemy; your IQ3_S mix (IQ2_S-heavy) is cheaper than IQ2_XS but still needs careful SIMD.

### 2.4 Speculation findings (important nuance)

- On a top-10-of-512 MoE, verifying *k* draft tokens activates the **union** of experts → weight traffic grows with *k*; classic "amortize one weight read" reasoning breaks. Measured MTP gains: ~1.16× prose (vLLM), +35% single-caller (Spark), 1.3–1.7× claimed by Unsloth [[53]][[54]].
- **Prompt-lookup / n-gram drafting is the big cheap win**: accepts 50–60-token spans on copy-heavy tasks (file reproduction, edits) → ~3×; zero cost, exact output [[53]]. Strata combines both drafters.
- MTP k=2 acceptance ~50–70% [[50]]; Strata defaults to depth 4 with min-p 0.5. Plan: implement both, autotune depth, benchmark honestly (vary prompts, discard first run, report spreads — the 0xBakeer doc's measurement pitfalls are real).

---

## 3. Machine-fit analysis (why the plan is shaped this way)

Assumptions: DDR4-3600 CL16 dual-channel (enable XMP, FCLK 1800; at 3200 subtract ~12%), PCIe 4.0 x16 (~26 GB/s effective), 3070 Ti 608 GB/s peak (~500 GB/s achievable GEMV), 5900X = 2 CCDs × 6 cores, 32 MB L3 each, AVX2 (no AVX-512).

**Per-token decode work (batch 1):**

| Component | Bytes read | Where | Time |
|---|---|---|---|
| Dense matmul weights (36 GDN ~60 MB + 12 QSA ~45 MB + PLE 66 MB + output Q6_K 521 MB + head HC) | **~3.3 GB** | VRAM | ~6.6 ms |
| KV (QSA-capped 2048 cells × 12 layers, q8) + indexer pools @32K | ~75 MB | VRAM | ~0.15 ms |
| Routed experts: 10 × 48 × ~2.1 MB avg (IQ2_S/IQ3_XXS/IQ3_S gate/up + IQ4_NL/Q2_0 down) | **~1.0 GB** | RAM | ~21 ms @48 GB/s |
| N-gram rows | ≤16 pages | NVMe/cache | ~0.1–0.2 ms async |

→ Naive overlap gives ~22 ms/token ≈ 45 t/s ceiling; CPU-bound. **The fix: the GPU is idle ~14 ms/token.** Stream ~150 of the 480 expert-slots over PCIe into a small VRAM ring (2.1 MB each ≈ 81 µs DMA, GEMV ~10 µs) while the CPU does the rest:

- GPU: 6.6 ms dense + ~12 ms streamed experts ≈ 18.6 ms
- CPU: ~330 slots ≈ 700 MB ≈ 15 ms
- → **~19 ms/token ≈ 53 t/s**, before cache hits. A ~1 GB LFU hot-expert cache (≈500 experts) removes more CPU bytes (routing is skewed); MTP + prompt-lookup multiply effective throughput. **Target: 45–60 real t/s, 65–90 effective.**

**Prefill:** at ubatch 2048–4096 every expert is touched (~80 tokens/expert at 4096), so the 50 GB expert set is read **once per batch**. Stream ~85% over PCIe (42.5 GB ≈ 1.6 s) into a double-buffered ring, dequant in-kernel, FP16 tensor-core GEMM (19 TFLOP total is trivial for GA104); CPU takes ~15% in parallel. → **~1,200–1,800 t/s ceiling, 500–1,000 t/s realistic** — consistent with Strata's 1,620 on a faster-PCIe box.

**Memory map (default 32K preset):**

| VRAM ~7.3 GB usable | GB | | RAM 64 GB | GB |
|---|---|---|---|---|
| WDDM desktop + CUDA ctx | 0.6 | | Experts (pinned, large pages) | 50 |
| Dense weights | 3.65 | | PLE row cache (dequantized FP16) | 3 |
| KV q8 @32K + pools + GDN/conv states | 0.57 | | KV spill (long-ctx preset, 13.7 KB/tok) | 0–3.6 |
| Workspace + graphs + DMA ring | 0.4 | | Engine + IO buffers | 0.5 |
| MTP Q2_0 drafter | 1.1 | | Windows minimal | ~4 |
| Hot-expert cache | ~1.0 | | **Total** | **~58–61** |

Long-ctx preset (128–262K): drop MTP to RAM/off, KV streaming with 32K VRAM window (QSA makes the per-token gather only ~25 MB), keep cache. Strata's docs confirm IQ3_S fits 64 GB RAM "with little else open" — matches your "everything closed" constraint.

---

## 4. Engine architecture ("fnx" — working name)

```
                       ┌──────────────────────── RTX 3070 Ti (sm_86) ───────────────────────┐
 token ─► embed ─► [HC mix ─► GDN/QSA ─► HC combine ─► HC mix ─► router+shared ─┐            │
   ×48 layers, ONE CUDA graph per decode step                                   ▼            │
                       │  hidden (pinned, 10KB)                        expert slot list      │
                       ▼                                                │                   │
   CPU workers (12, pinned 6/CCD) ◄── spin-flag handshake ──► GPU expert GEMV (cache hit     │
   AVX2 vec_dot on IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL/Q2_0      or DMA ring from pinned RAM)  │
                       └────────────────────────────────────────────────────────────────────┘
 PLE: IOCP direct-IO row cache ◄── NVMe shard 2 (prefetch at tokenize/draft time)
 MTP drafter (GPU) + prompt-lookup drafter (CPU) ─► batched verify ─► accept prefix ─► state rollback
```

Core decisions:
1. **Three tiers, Strata-style, but with a measured-bandwidth autotuner** deciding per-layer how many expert slots go to GPU (cache-hit first, then DMA ring) vs CPU. This is the piece that squeezes the idle GPU.
2. **One CUDA graph per decode step** (tinyinfer trick: token/pos read from device memory). CPU↔GPU handshakes via **volatile pinned flags + 1-block spin-wait kernels** inside the graph — avoids 96 WDDM launch/sync round-trips (~1–2 ms saved/token).
3. **Lossless offline repack** (`fnx_pack`): same quantized values, reordered for coalesced GPU loads / sequential AVX2 streaming, scales pre-expanded, experts grouped into a `experts.bin`-style arena. GGUF stays the source of truth; repack is a pure layout transform (this is allowed — it changes no numbers).
4. **Numerics:** FP32 accumulation everywhere; GDN/conv/PLE states F32; KV Q8_0 (+Hadamard rotation, ported) default, F16 option; activations FP32 on the wire; router/norms FP32.
5. **Speculation:** prompt-lookup first (free, huge on copy tasks), MTP depth ≤4 with min-p gate; exact speculative sampling for temp>0; GDN/conv/PLE state snapshot at draft start + cheap recompute of accepted prefix (rank-1 deltas make this ~0.1 ms); QSA KV/pool caches truncate cleanly.

---

## 5. Software stack & Visual Studio 2026 setup (no CMake, no WSL, no Docker)

**Stack = C++20 + CUDA 13.4 runtime API + Win32. Nothing else.**
- No cuBLAS/cuDNN/ggml/TensorRT at runtime. Hand-written MMA (`mma.sync.m16n8k16.f32.f16.f16.f32`, `cp.async` — both sm_80/86 features) for prefill GEMMs; hand GEMV for decode. (Optional compile-time toggle to link cuBLASLt *for A/B benchmarking only* — it ships with the toolkit, but default is hand kernels to honor "minimal code"; cuBLASLt's DLL is ~0.5 GB of bloat you don't need.)
- **Vendored MIT source (not libraries), with attribution:** `ggml-common.h` block structs + grid tables (`iq2s_grid[1024]`, `iq3xs_grid[256]`, `iq3s_grid[512]`, `iq4nl_values[16]`, ksigns tables), scalar reference dequant for tests, and llama.cpp's `unicode.cpp/.h` for the qwen35 pre-tokenizer. Everything on the hot path is written by you.
- Win32 directly: `VirtualAlloc(MEM_LARGE_PAGES)`, `cudaHostRegister`, `CreateFileMapping/MapViewOfFile`, `CreateFile(FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED)` + IOCP, `SetThreadAffinityMask`, QPC timers, raw Winsock for the optional OpenAI-compatible endpoint. Hand-rolled ~300-line JSON for config/API (bounded schema).

**Solution layout (`.sln` + `.vcxproj`, CUDA 13.4 Build Customizations imported via its `.props/.targets` — no CMake anywhere):**

| Project | Type | Purpose |
|---|---|---|
| `fnx` | static lib | engine core (CPU+CUDA) |
| `fnx_cli` | exe | chat / prompt / bench / verify |
| `fnx_pack` | exe | GGUF inspect / verify / lossless repack |
| `fnx_tests` | exe | kernel-vs-CPU-reference, tokenizer, hash, top-k, rollback tests |
| `fnx_bench` | exe | kernel microbench + end-to-end protocol |

Key flags: nvcc `-arch=sm_86 -O3 -use_fast_math -std=c++20 -lineinfo -Xptxas=-v,-O3`; MSVC `/std:c++20 /O2 /arch:AVX2 /GL /fp:fast` (except reference/parity files: `/fp:precise`), `/LTCG`, `/STACK:8388608` (Strata hit MSVC 1 MB stack overflows — pre-empt it). Install CUDA **after** VS2026 so the integration lands; if nvcc balks at the v145 toolset, `-allow-unsupported-compiler` is the documented escape hatch. Nsight Systems/Compute (bundled with the toolkit) for profiling.

**Source tree:**
```
src/core/    gguf_reader, pack_format, config, log, arena (large pages), threadpool (CCD-pinned)
src/model/   hparams, tensor_map, hc.cpp, gdn.cpp, qsa.cpp, moe.cpp, ple.cpp, mtp.cpp   (graph orchestration)
src/cpu/     ref_engine.cpp (FP32 oracle), quant_ref.cpp, vec_dot_avx2.cpp (6 formats × nrhs 1..32),
             expert_workers.cpp, ple_io.cpp (IOCP + row LRU), tokenizer.cpp, bpe.cpp, unicode.cpp (vendored)
src/cuda/    gemv_quant.cu, gemm_mma.cu, expert_gemv.cu, gdn_recurrent.cu, gdn_conv.cu,
             qsa_indexer.cu, qsa_topk.cu, flash_decode.cu, flash_prefill.cu, hc_fused.cu,
             ple_gather.cu, router.cu, sampler.cu, hadamard.cu, handshake.cu, graphs.cu, dma_ring.cu
src/engine/  scheduler.cpp (CPU/GPU split autotuner), expert_cache.cpp (LFU + async promote),
             kv_cache.cpp (q8/f16 + streaming window), state.cpp (snapshot/rollback),
             spec.cpp (prompt-lookup + MTP verify), chat_template.cpp, server.cpp (optional)
```
Expected size: ~12–18k LOC hand-written + ~3k vendored. That is "minimal native" for a model of this complexity (Strata is ~100k+ LOC with app/server baggage you won't carry).

---

## 6. Kernel specifications (the performance-critical parts)

**GPU (all sm_86, FP32 accum):**
| Kernel | Spec |
|---|---|
| `gemv_quant<T>` | warp-per-row, R∈{1,2,4} rows/warp autotuned per shape at load; 16 B coalesced loads; K-quant 6-bit scales pre-expanded by repack; fused residual/scale epilogue (tinyinfer-proven) |
| `gemm_mma<T>` | prefill dense + expert GEMM: dequant blocks → FP16 smem tiles (grids in constant/smem, decode via `__byte_perm`), double-buffered `cp.async`, m16n8k16 MMA; N = tokens-per-expert (up to ~80) |
| `expert_gemv` | decode/verify N≤8; reads VRAM cache slot or DMA ring slot; SwiGLU fused; weighted atomicAdd into layer output |
| `gdn_recurrent` | **one block per V-head (48), state 128×128 F32 in registers (64 floats/thread @256 threads)**; loops over T tokens *inside* the kernel (no per-token launches); decay→delta→rank-1 update→output; q/k L2-norm + conv4+SiLU fused prologue; gated RMSNorm(z) epilogue |
| `qsa_indexer` + `qsa_topk` | pool-key update (mean of 4 → RMSNorm → RoPE); ReLU-sum scoring over pools; **exact top-512 via two-pass radix select** (must match reference bit-for-bit in selection) |
| `flash_decode` | GQA 24/2, head 256, gather selected 2048+tail cells, online softmax, split-K; Q8/F16 KV; optional Hadamard rotate on K/V write + inverse on output |
| `flash_prefill` | causal dense for chunks ≤2048; block-sparse gather-FA beyond (per-query index lists — never materialize a 4096×262144 mask) |
| `hc_fused` | grouped RMSNorm + down/inject + SiLU + up + sigmoid + stream-mean in 2 kernels; combine fused into the next stage |
| `ple_gather` + PLE module | 16-row IQ4_NL dequant; key/value GEMV, signed-sqrt-sigmoid gate, dilated conv (history 9) |
| `sampler` | on-device temp/top-k/top-p/min-p + argmax (4 bytes back per token), xorshift RNG |
| `handshake` | 1-block spin kernels on pinned flags; whole-step graph capture with device-side pos/token |

**CPU (AVX2, 12 threads, 6/CCD):** activation vector quantized once per layer to Q8_K-style int8 blocks; per-format `vec_dot` with `pshufb` grid decode (no gathers), `nrhs` 1–32 for verify/prefill weight reuse; `_mm_prefetch` next expert blocks; static expert→CCD assignment (each CCD's 32 MB L3 holds its ~10 MB/layer working set); large pages eliminate ~13 M 4K-PTE TLB pressure on the 50 GB arena.

**Correctness harness (built from day 1, tinyinfer-style):** every CUDA kernel unit-tested vs the FP32 CPU reference; whole-engine greedy parity vs a **pinned prebuilt llama.cpp Windows release** (qwen4exp supported [[34]]) — target 100% greedy token match over 10k tokens at F16 KV, ≥99.9% at Q8 KV; perplexity within +0.5% of llama.cpp on the same file.

---

## 7. Windows / machine tuning checklist (bake into the engine + README)

- BIOS: XMP DDR4-3600, FCLK 1800 (1:1), resizable BAR irrelevant here.
- "Lock pages in memory" policy for your user → `MEM_LARGE_PAGES` arena; fallback chain: large pages → `VirtualLock` + raised working-set quota → mmap + `PrefetchVirtualMemory`.
- `cudaHostRegister` the expert arena (Strata pins 23–50 GB routinely); if registration fails, fall back to pageable DMA (slower ring) and report it.
- NVIDIA panel: **CUDA – Sysmem Fallback Policy = Prefer No Sysmem Fallback** (silent VRAM oversubscription is a perf cliff), Power = Prefer maximum performance.
- Ultimate Performance power plan; process `HIGH_PRIORITY_CLASS`; test HAGS on/off; Defender exclusion + indexing off for the model folder; fixed/pagefile headroom for commit (~16 GB).
- Close GPU apps before run (you already assumed this); engine refuses to start if free VRAM < preset requirement and prints the tier table.
- TDR: decode graphs ~20 ms are safe; prefill kernels chunked < 100 ms each.

---

## 8. Phased build plan (each phase has a hard acceptance gate)

| Phase | Work | Gate / expected result |
|---|---|---|
| **P0** (wk 1) | Downloads + SHA256; VS solution + CUDA props; GGUF reader + metadata/tensor dumper; allocation parser; pin llama.cpp prebuilt oracle | `fnx_pack --inspect` reproduces the allocation histogram exactly |
| **P1** (wk 2) | **FP32 single-thread CPU reference engine**: tokenizer (vendored unicode + hand BPE), HC, GDN, QSA (dense ≤2048 + indexer), MoE, PLE via mmap, greedy | 100% greedy token parity vs llama.cpp on 20 diverse prompts. *This de-risks all math before any CUDA.* |
| **P2** (wk 3) | CUDA arena, dense GEMV kernels + autotune, embed/output, fused HC/norms; naive per-layer sync; CPU experts still reference | parity holds; ~20–30 t/s |
| **P3** (wk 4) | GDN recurrent + conv kernels; QSA indexer/top-k/flash-decode; Q8/F16 KV | parity; ~30–40 t/s |
| **P4** (wk 5) | AVX2 expert vec_dot (6 formats), CCD-pinned pool, large pages, spin-flag overlap scheduler | ~40–50 t/s; TLB/prefetch counters in bench |
| **P5** (wk 6) | Whole-step CUDA graph; DMA ring + GPU expert share autotuner; LFU VRAM expert cache + async promotion | **50–60 t/s** |
| **P6** (wk 7) | PLE IOCP direct-IO + row LRU + prefetch; `fnx_pack` lossless repack; load-time autotune; presets | startup < 20 s; stable 1 h run; no page-fault stalls on hot path |
| **P7** (wk 8–9) | Prefill: MMA GEMMs, expert dispatch/gather, streamed expert GEMM, block-sparse FA, ubatch autotune 1024–4096 | **500–1,000 t/s @32K** |
| **P8** (wk 10) | MTP drafter (quimmedes Q2_0/Q4_0 repacked) + batched verify + state snapshot/rollback + prompt-lookup drafter + exact spec-sampling | ×1.3–2.5 effective; identical output distribution at temp 0 |
| **P9** (wk 11) | KV streaming window (128–262K presets), q4 KV option; chat template (think blocks, `reasoning_effort`, tool XML); optional Winsock OpenAI endpoint | 262K run passes needle test; API works with your coding tools |
| **P10** (wk 12) | Nsight profiling pass, thermal/power soak, bench protocol (varied prompts, warmup discarded, spreads reported [[53]]), README, fallback paths | beat Strata + llama.cpp on this machine, documented |
| P11 (optional) | Vision mmproj (BF16 ViT on GPU, evict cache during encode) | image chat parity |

**Benchmark protocol:** DASLab-style category mix (coding/math/QA/RAG/reasoning/prose…), separate prefill/decode/latency, plus the copy-heavy edit task where prompt-lookup shines; always compare against Strata's Windows package and llama.cpp on the *same* IQ3_S files.

---

## 9. Risks & fallbacks

1. **Math subtleties (GDN decay order, gated-norm activation, PLE hashing, indexer tail handling)** → P1 reference-first + llama.cpp source as spec; these are exactly where community builds produced garbage output early on [[32]].
2. **i-quant CPU decode cost** (DASLab: 1.9× decode penalty class) → your mix is IQ2_S-heavy (direct sign bits, cheaper than IQ2_XS); GPU share absorbs the rest; Q2_0 down layers are nearly free.
3. **8 GB VRAM pressure** → presets drop MTP first, then shrink cache; KV streaming keeps 262K viable.
4. **Pinning 50 GB on Windows** → documented fallback chain (§7); never silent.
5. **MTP gains vary by workload** (union-of-experts effect [[53]]) → autotune depth per workload, prompt-lookup always on.
6. **CUDA 13.4 × VS2026 integration** → `-allow-unsupported-compiler` escape hatch; keep a CUDA 13.x fallback note.
7. **If you ever want raw speed over quality:** the engine already implements every format in the Q2_0 build except none — Q2_0/IQ4_NL/IQ4_XS/K-quants cover it, so switching packs later is a config change (DASLab measured Q2_0 at 93.8 t/s decode / 367 t/s prefill vs IQ2_XS's 70.3/108 on their rig).

**What we deliberately don't build:** batching server/scheduler for many users, training/LoRA, quantization tooling, Jinja engine (hardcode the Qwen template), GGUF writing, non-sm_86 targets, Linux paths. One model, one machine, maximum speed.

---

### Key sources
DASLab model card + IQ3_S shard metadata + RCO allocation file (huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF); base `config.json` [[1]]; QwenLM README [[4]]; Ollama model page [[3]]; Unsloth run guide [[2]]; GSQ (arXiv 2604.18556, NeurIPS 2026) [[10]] and RCO (arXiv 2605.00649) abstracts; llama.cpp `src/models/qwen4exp.cpp` + `ggml-common.h` (MIT) and v0.4.0 release notes [[34]]; Strata `DETAILS.md`/`MODELS.md`/`CAPABILITIES.md` [[44]][[49]]; Basalt README; tinyinfer README; quimmedes MTP-GGUF card [[50]]; 0xBakeer speculative-decoding measurements [[53]]; Unsloth MTP claims [[54]]; Andrew Zhu's RTX MTP writeup [[44]].

If you want, next step I can write the P0 skeleton: the `.sln`/`.vcxproj` files with CUDA 13.4 props wired for sm_86, the GGUF reader, and the `fnx_pack --inspect` tool — so you can verify the allocation against your downloaded shards on day one.