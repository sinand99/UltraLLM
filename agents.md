# UltraLLM

This is a custom LLM inference engine project for IQ3_S version of Qwen3.8-Flash-Next-GSQ-RCO-GGUF model by ISTA-DASLab.
(Model URL: https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)

Project's Github repository: https://github.com/sinand99/UltraLLM
Project's current local location: D:\dev\proj\personal\UltraLLM

In docs folder:
- Read docs/MAIN_PLAN_v9.md file to learn the details (v9 is the single plan of record; §23 = task order & status).
- Read Model_README.md file to learn about the model.
- Read Strata_Engine_DETAILS.md to learn how Strata works.

In the root folder:

- Read Progress.md to learn about the current progress, findings, notes, corrections, next steps etc.
- Read build.md to learn how to build with VS2026.
- Read autopilot.md to learn how to run the engine in the autonomous way.

The reference engine we base on is Strata https://github.com/Niko1221/Strata
(Some of its source code in third-party folder)
Local git clone here: G:\AI\Text\Apps\Strata (Use this copy for reading files, online version is different)

Other engines we take inspirations and extract optimizations from:
TinyInfer: https://github.com/Aadithya-kl/tinyinfer   Local clone here: G:\AI\Text\Apps\tinyinfer
llamAmpere: https://github.com/JakeATX/llamAmpere/tree/main  Local clone here:  G:\AI\Text\Apps\llamAmpere

## Files

There are CUDA programming reference pdfs, Strata documents, other useful documents in the docs folder.
Data files location: G:\AI\Text\Apps\Strata-data
Model files (2 shards) location: G:\AI\Text\Apps\Strata-data\models\IQ3_S
Strata's main log file: G:\AI\Text\Apps\Strata\strata-iq3_s.log  (Read this to compare with our log)
Strata's engine settings file: G:\AI\Text\Apps\Strata\strata-iq3_s.json (Read this to see their values)

## Goals
Our main goal is the catch up and then beat Strata. Reaching maximum speed without losing accuracy.
- Decoding (Answering) speed target: 45+ tk/s (60-70+ tk/s with speculative decoding (MTP/DFlash2))
- Prompt Processing (Prefill) speed target: 2000+ tk/s
- The engine will be used for coding with harness clients like OMP (https://omp.sh) with 262K context width. 

## Status

- The project is not fully completed yet. Plan v9 is frozen/feature-complete; coding not started yet — awaiting owner GO for §23 row 1.1.
- CUDA graph Infrastructure partially done (GDN + HC + Router). Whole-step graph is to be implemented.
- Main engine exe is ultrallm.exe (in ultrallm folder). It is a OpenAI API compatible http server.
- There are various tools in apps folder for inference testing, metadata extracting, dump comparing, benchmarking etc.
- We are seriously far behind the plan targets.
- This PC uses UEFI GPU Unlocker tool (https://github.com/physicsdolphin/nv-uefi-unlocker) which unlocks full tensor compute performance. (Measured avg. perf: FP16: 68 TFLOPS, BF16: 68 TFLOPS, TF32: 37 TFLOPS)
  The fastest results are achieved with FP16/BF16 formats, reaching up to 90 TFLOPS on GEMM type kernels. (Read docs\CUDA_Stress_Test_Results.txt)
  So, prefer to use FP16/BF16 GEMM kernels for maximum performance.

## Current open issues:

Bottleneck report:

The data shows three critical issues:

1. MoE is overwhelmingly CPU-bound
Only 5-27% of MoE work is GPU-resident
48-67% runs on CPU
23-27% streams over PCIe
With only 1285 experts cached in 2.6 GB (vs 480 total), the cache hit rate is terrible — most tokens need experts that aren't cached

2. Thread pool wake latency is massive
Comments explicitly state: "slowest wake reached 16.4ms"
Typical wakes: "2.4 / 3.1 ms"
The "pool: slow wake" messages show 2-20ms latencies
With 48 MoE layers, even 3ms wake latency × 48 = 144ms overhead per token

3. Page faults are constant
15M starting faults, +20-60K per decode step
These aren't disk faults (the arena is already in RAM), but page table updates still cost ~0.5-1μs each
60K faults × 1μs = 60ms overhead per token

The architecture is fundamentally broken:
MoE workers sleep between tasks (good for power, bad for latency)
When woken, they take 3-16ms to become active
Most MoE computation runs on CPU because the expert cache is too small
The CPU reads trigger page faults because the arena pages aren't locked

Dense phase (26.9ms total):
GPU kernel time: 7.9ms (29%)
Host overhead: ~19ms (71%)
124 stream synchronizations
Host-side GDN conv/norm/recurrence/epilogue operations
H2D/D2H transfers between layers

MoE phase (~40ms total):
CPU expert execution: ~35ms (88%)
Router: 2.7-3.1ms (7%)
Remaining overhead: ~2ms (5%)

Identified Bottlenecks
Dense synchronization: 124 syncs/token suggests we're round-tripping to host between operations that could stay on device
MoE CPU dominance: 88% of MoE time is CPU execution, not PCIe transfer
Router: Moving to device didn't help - the work is too small

Architecture Gap Analysis
Current Architecture (UltraLLM):

Host-controlled orchestration: CPU launches each operation individually → 124 syncs per token
CPU-dominant MoE: 88% of MoE phase runs on CPU (27.5ms of 31.3ms)
Per-token processing: Dense operations for each token separately
Host-side routing: softmax + top-k on CPU before expert dispatch

Strata's Architecture:

GPU-native control flow: Minimal host intervention, device-side routing
Chunk-based processing: Batch operations across multiple tokens
Device-side expert routing: Softmax + top-k on GPU
Graph capture: Entire layer sequences captured as CUDA graphs

Performance Target Analysis
Current: 56 t/s (prefill)
Target: 2000+ t/s
Required: 35.7× improvement

Breakdown by component (from logs):
Dense: 26.9 ms → ~5.4 ms (5× from multi-token batching + graph)
MoE: 31.3 ms → ~1.5 ms (20× from GPU routing + batched kernels)
GDN: 3.0 ms → ~0.5 ms (6× from graph capture)
Head: 1.5 ms → ~0.3 ms (5× from graph)
Total: ~62.7 ms/token → ~7.7 ms/token

Implementation Strategy

Phase 1: CUDA Graph Infrastructure
Goal: Eliminate per-operation host overhead by capturing entire forward pass
Key Changes:
Create graph capture/execution infrastructure
Convert all kernel launches to graph-compatible form
Implement per-token position tracking in device memory
Add graph warmup and validation

Phase 2: Batch Embedding Upload
Goal: Reduce H2D transfer overhead by batching all embeddings for a chunk
Key Changes:
Collect all token embeddings before upload
Single cudaMemcpyAsync for entire batch
Device-side indexing into batched embeddings

Phase 3: Device-side Expert Routing
Goal: Move softmax + top-k to GPU to eliminate CPU bottleneck
Key Changes:
Port Strata's router_top10_kernel (already analyzed)
Implement device-side expert selection
Modify MoE dispatch to use device indices
Ensure graph-compatible implementation
Critical Constraint: Must work with CUDA Graph capture → no dynamic kernel launches, all operations must be graph-capturable

## Your tasks:

1. Make required edits and architectural changes to catch up with Strata performance. (decode: around 30-37tk/s, prefill: around 900-1800 tk/s)
2. After catching up, complete the remaining project phases with my approval on each one, without any regression.
3. Find various optimizations compatible for this hardware from the web and our other reference engines: TinyInfer and llamAmpere (you will use their local clone folders to read the code.)
4. Apply those optimizations until we maximize the performance on this hardware and reach our targets. (When coding and deciding formats, consider the unlocked TFLOPS values of this GPU)
5. Save your progress, new findings, coding / implementation plans, notes and corrections into progress.md file. Save often. Read it at the start of each session and every time a compaction occurs.
6. New plan has been saved to "docs/MAIN_PLAN_v9.md" (faithful Strata port, speed first; supersedes v8) Follow it strictly. Do NOT deviate from the plan!
7. If you can't figure out how to implement a feature, scan Strata's code and directly port their code (copy verbatim if compatible).
8. Never invent new things from your memory. If you are unsure about something, search the web. Do not use shortcuts or workarounds. Always double check your code. Numerical bugs will break token parity, so be extra careful with kernel / math codes.
9. Use detailed commenting. ALWAYS write what the code does and also critical info and warnings as comments over the code.

## Testing:

- You will work phase by phase, apply code changes carefully and build the project (fnx.sln) successfully via existing VS2026 build system. (Read build.md)
- You cannot run the engine directly, you have to launch autopilot.bat. Read Autopilot mode section below. NEVER launch third-party tools like Nvidia Nsys which can crash your session and freeze the computer.
- If everything is ok, apply the git commit with detailed review text (do not push to the repo, I will do that later), then we move to the next phase until the project is complete.
- IMPORTANT: Commit after every important feature change is completed & tested. So we can revert easily later.
- After the test, read the tail of progres.md again and write the status of tests to the progress.md
- When you are unsure about something, you will pause and ask me. You will not proceed without taking my approval, especially about critical architectural changes. (This is only valid if you are not in autopilot mode)
- Check token parities after each test. Read parity_check.md. Main rule is ids must not be corrupt, they must be meaningful words. For prefill, KL < 0.080 is enough, for decode, this can change depending on GPU code, but it should mostly match.

## Rules:

- COMPACTION RULE: after EVERY compaction, BEFORE any tool call that changes code or runs tests, re-read ALL documents: 
  Progress.md, docs/MAIN_PLAN_v9.md §23, docs/deep_scan.md
- Do not run subagents for your own code. They take hours to complete. Because they read files slow and it slows you down because it spends same PC resources. You can grep files yourself
- Use subagents sparingly and ONLY if it is absolutely necessary. They are slow and inefficient.
- Do not blindly copy code from Strata. Confirm if it is actually used by the engine by tracing and scanning the code files. Strata support multiple models. We only work with Qwen3.8 Flash Next. (internal name is qwen4exp. Other names like qwen35 and q36 are NOT our engine) So only take the code that runs that model. Read the docs\strata_files.txt
- For technical and coding rules, read coding_rules.md in the root folder.
- NEVER start coding before reading docs/MAIN_PLAN_v9.md and every document it references for that task (§ sections, deep_scan.md, Progress.md status). Reading the plan is step zero of every task.
- All logs and outputs must go to logs folder.
- Do not delete any files from the root folder without my approval.
- Do not litter the root folder. Always delete temp files after usage.

## Building

- Read build.md before each build.
- Building and testing takes time. Do not build and launch test for just a few lines of changes. ONLY build & test after you completed a full feature and fixed bugs.

## How to do isolated tests:

- To test CUDA functions or other kernels, there is a small CUDA-enabled project called ktest. You can edit and build this interdependently
to do self-tests, unit-tests, trials, code comparisons, data dumping etc.

## Autopilot mode

- NEVER run the engine directly! Use autopilot.bat by feeding it the bat file you want to test.
- Use test_short.bat for fixed 53 token test, use test_prefill.bat for prefill only test, use test_long.bat for long prompts. Do not edit these bat files. Only set necessary env vars. Do not create extra bat files.
- Read autopilot.md




