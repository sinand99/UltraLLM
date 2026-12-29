# Arena Pin: 

- ARENA PINNING IS NEVER TO BE TOUCHED: one monolithic cudaHostRegister only,
  44.00 GiB operating point; sliced/multi-range registration is blocked by this
  NVIDIA driver (crashes the process at ~13-14 GB). Never change it, never "improve" it, never reintroduce slices.
  The proven operating point is `registered 44.00 GiB in 1 slice` + tail
  VirtualLock (2906 MiB) + hot arena 2.15 GB (one allocation, own registration).
- No lazy allocations after the arena pin. It will corrupt the graph silently. Use reserve methods for allocation.

# Kernels:

- NEVER edit a live kernel: Copy it under a new name (variant) and gate, or
  follow the spike_ pattern (spike_deq_q6k_fp16 / spike_dense_gemm,
  gemv_quant.cu:3899+).
  
# CUDA Graph:

- The engine will always work with whole-step graph. The graph will not be disabled. NO eager fallback.
- CAPTURE-SAFE IS A HARD RULE for every function reachable from the
    captured walk (the walk IS the decode path in graph mode). Forbidden
    inside a capture: cudaMalloc/cudaHostAlloc, stream/event sync,
    blocking cudaMemcpy, autotune/rate/verify probes, nested BeginCapture,
    any first-call setup.
	
# VRAM:

Following VRAM loading order will be respected by all codes:

- Load the weights. (fixed)
- Load output head: 521 MB fixed.
- Load as many MoE cache experts as possible. (And load the most used hot ones first, not random nor sequential) Shrink is forbidden here. More cache hits give us more speed.
- KV hot cache: Shrink down until it fits. 
- Decode scratch: Shrink down until it fits.
- Anything else: Shrink down until it fits.

# Refactoring:

- For new implementations: Use task-based filing like Strata does. Add one file for each specific task and keep its code there (example: native_moe.cu, native_qsa.cu, native_dense.cpp, iq_kernels.cu, expert_cache.cpp)
- gemv_quant.cu file is getting large, so splitting the code into multiple files is important. Make sure you do not lose inline performance.
 
# Env vars

- Never use CUDA_LAUNCH_BLOCKING! It is useless and slows down the engine and Strata.
