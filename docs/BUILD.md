# Build (VS2026 + CUDA 13.4, Windows only, no CMake)
1. VS2026: "Desktop development with C++" workload.
2. CUDA Toolkit 13.4 AFTER VS (so BuildCustomizations land). Verify:
   %VCTargetsPath%\BuildCustomizations\CUDA 13.4.props exists.
   If nvcc rejects the v145 toolset: add -allow-unsupported-compiler to CudaCompile.
3. Open fnx.sln → Release | x64 → Build Solution. Output: bin\fnx_pack.exe, bin\fnx_bench.exe.
4. Large pages (for the 50 GiB expert arena later): secpol.msc → Local Policies →
   User Rights Assignment → "Lock pages in memory" → add your user → sign out/in.
   Without it, fnx falls back to normal pages + VirtualLock (logged).
5. NVIDIA Control Panel: CUDA - Sysmem Fallback Policy = Prefer No Sysmem Fallback;
   Power management = Prefer maximum performance.
6. Defender exclusion + indexing off for the model folder.

# Expected numbers on this machine (sanity checks)
- RAM read (12 pinned threads, DDR4-3600): ~45–52 GB/s. If ~25, you're on one CCD or XMP off.
- VRAM read: ~480–560 GB/s (of 608 theoretical).
- PCIe H2D pinned: ~24–28 GB/s (4.0 x16). Zero-copy host read: ~20–25 GB/s.
- MMA FP16/BF16 (FP32 acc): ~43 TFLOPS stock, ~85+ unlocked. TF32 ~half of FP16.
- NVMe unbuffered seq: your drive's rate (3–7 GB/s typical).
- PLE cold random rows: ~150k–400k rows/s → ~40–110 µs/token emulated (cache removes most).

# What to send me after the first run
- logs\fnx_bench_*.log and logs\fnx_pack_*.log
- the "MEMORY PLAN" block from --inspect (exact expert/dense GiB)
- MMA TFLOPS before/after the UEFI unlock
- any ALLOCATION MISMATCH lines (should be zero)