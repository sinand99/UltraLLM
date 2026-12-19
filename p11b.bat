@echo off
rem P11-B gate. Chunk rung chosen inside gpu_reserve_all before the arena pin.
rem VRAM order rule: MoE cache maximal (SHRINK FORBIDDEN); a larger chunk is
rem only accepted when the leftover slab is still >= the default 512 arm's.
rem Without FNX_CORE_LADDER nothing probes VRAM at runtime.
rem
rem run A: defaults - must be bit-identical to p10d2, no "vram budget" lines.
rem run B: FNX_CORE_LADDER=1 - must refuse every rung, log "staying at
rem        default", chunk stays 512, ids identical.
rem run C: FNX_CORE_CHUNK=1024 - forced bigger scratch, ws reserved at it.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

set FNX_DIAG=1

echo [p11b] run A: defaults ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11b_long.txt 2>&1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 32 > logs\p11b_53.txt 2>&1

echo [p11b] run B: FNX_CORE_LADDER=1 ...
set FNX_CORE_LADDER=1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11b_long_b.txt 2>&1
set FNX_CORE_LADDER=

echo [p11b] run C: FNX_CORE_CHUNK=1024 ...
set FNX_CORE_CHUNK=1024
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11b_long_c.txt 2>&1
set FNX_CORE_CHUNK=

echo [p11b] done: logs\p11b_long.txt logs\p11b_53.txt logs\p11b_long_b.txt logs\p11b_long_c.txt
