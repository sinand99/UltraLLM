# fnx session checkpoint format v1 (P6)

Purpose: restore a conversation prefix exactly, so an OMP turn prefills only new tokens.
Covers ALL persistent state: QSA KV, indexer pools, GDN states, conv states, PLE history.

## Invariants
- A checkpoint is valid only for the exact model fingerprint + tokenizer + engine version.
- Restore is exact: greedy continuation after restore == uninterrupted run (parity gate).
- Checkpoints are immutable once sealed; capture copies state (single writer = engine thread).

## Fingerprint (invalidates everything on change)
fnx_model_id = SHA256(
  shard1 header KV bytes (excluding general.name/description) ||
  sorted tensor directory (name, dims, ggml type, nbytes) ||
  shard2 tensor (name, dims, type) ||
  repack layout version || rope/rope-sections/eps/hparams digest || tokenizer merges hash)

## Region layout (RAM struct; disk file identical, 4 KiB aligned regions)
Header (4096 B):
  magic 'FNXC' u32, version u32=1, header_bytes u32=4096
  model_id[32] u8, tokenizer_id[32] u8
  session_id u64, created_unix_ms u64
  n_tokens u64, n_blocks u64           // block = 1024 tokens
  last_tokens[3] i32                   // PLE hash window (EOS-reset semantics applied)
  mrope_tail[3] i32                    // last (t,y,x) positions
  kv_format u32 (0=q8_0+hadamard,1=f16), pool_format u32 (0=f16,1=f32)
  region_count u32, flags u32 (bit0: has_images, bit1: sealed)
  region_table_offset u64, crc32 u32

Region table (variable, padded to 4096):
  { kind u32, offset u64, bytes u64, crc32 u32, count u64 }
Kinds:
  1 BLOCK_HASHES   n_blocks × u64 (xxh3 of 1024 token ids, seed 0)
  2 TOKEN_IDS      n_tokens × i32 (optional; needed for prompt-lookup drafter + audit)
  3 KV_QSA         12 layers × cells × (2 KV heads × 256) × K/V, q8_0 blocks or f16
  4 POOLS          12 layers × ceil(n_tokens/4) × 128 × f16|f32
  5 GDN_STATE      36 × 48 × 128 × 128 × f32   (113 MiB)
  6 CONV_STATE     36 × 3 × 10240 × f32        (4.4 MiB)
  7 PLE_HISTORY    9 × 10240 × f32             (0.37 MiB; layer 1, dilation 3, kernel 4)
  8 IMAGE_SPANS    optional {start_tok,len,width,height,hash[32]}
  9 EXPERT_PROFILE optional per-expert u32 counters (warm cache hint)
 10 RNG_STATE      sampler xorshift state (reproducibility)

## Sizes at 262144 tokens (q8 KV, f16 pools)
  KV      3.22 GiB (+6.25% q8 scales ≈ 3.42 GiB)
  POOLS   192 MiB
  GDN     108 MiB, CONV 4.2 MiB, PLE 0.35 MiB
  tokens  1 MiB, hashes 2 KiB
  => ~3.7 GiB per full-length checkpoint. RAM ring keeps 2 (7.4 GiB) ONLY in 2-session
     128K mode; default keeps 1 full KV live + 2 state-only snapshots (GDN/CONV/PLE ≈ 113 MiB each).

## Default RAM policy (64 GiB box)
- Live session KV lives in the RAM KV arena (not duplicated per checkpoint).
- Checkpoint = {region 1,2,5,6,7,8,10} + KV/pool *lengths and cell map*; KV bytes are
  copy-on-write: cells before the checkpoint boundary are never overwritten (append-only ring),
  so a checkpoint references them without copying. Only recurrent states are memcpy'd (~113 MiB, ~5 ms).
- Keep last 3 turn-boundary checkpoints per session (≈340 MiB).

## Capture (engine thread, at turn boundary or draft start)
1. quiesce: finish current token's GPU graph + CPU expert tasks
2. record lengths, last_tokens, mrope tail
3. memcpy GDN/CONV/PLE into snapshot slot (staged buffer, then seal)
4. compute block hashes incrementally (rolling, O(new tokens))
5. seal: crc32 each region, set flags.sealed

## Prefix match (per request)
1. tokenize prompt; compute rolling block hashes
2. for each stored checkpoint (newest first): compare model_id, then block hashes up to
   min(n_blocks); find last equal block; verify tail tokens inside that block
3. best match → restore; prefill suffix only. Report cached_tokens = matched length.
4. mismatch at block k → truncate KV/pools to k*1024, restore recurrent state from the
   nearest checkpoint ≤ that point, recompute forward through the partial block if needed.

## Restore
1. verify model_id + crc32
2. set KV/pool lengths + cell map; GDN/CONV/PLE memcpy back
3. set last_tokens/mrope tail; RNG state
4. PLE: prefetch rows for the next window before layer 1

## Draft rollback (prompt-lookup rejection)
- Snapshot at draft start (recurrent states only, ~113 MiB).
- After verify accepts k of n drafted tokens: restore snapshot, then re-run the accepted
  k tokens through GDN/conv/PLE (≈0.1 ms/token) — do NOT algebraically undo rank-1 deltas
  (numerically unsafe). KV/pools truncate to accepted length.

## Disk persistence (optional, P9+)
- File = header + region table + regions, all 4 KiB aligned; written with FILE_FLAG_NO_BUFFERING.
- Load = map regions; KV region streamed into the RAM arena; states memcpy'd to VRAM.
- Naming: sessions/<session_id>_<n_tokens>.fnxc ; GC by mtime, cap 20 GiB.

## Concurrency
- Single engine writer; HTTP threads only read sealed checkpoints.
- 2-session mode: separate KV arenas + state slots; scheduler runs one forward at a time.

## Test gates (P6)
- restore-and-continue: 200 prompts, greedy, byte-identical tokens vs uninterrupted
- prefix fuzz: random edits at random depths → correct invalidation, no silent reuse
- image prompts: mrope tail + image spans restore correctly
- crash-safety: kill during capture → unsealed checkpoint discarded on load