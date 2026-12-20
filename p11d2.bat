@echo off
rem P11-D D2 gate: device-resident residual chain for T=1 decode.
rem run A: defaults (FNX_RES_DEV on). Log must show
rem   "fwd: D2 device residual chain active (T=1)"
rem   and no "rc: combine/flush failed". Decode t/s should improve or be flat;
rem   ids compared against the p11a baseline (logs\p11a_long.txt). The device
rem   combine sigmoid differs from the host exp at the ulp level, so a
rem   near-tie divergence is evaluated, not auto-rejected (same policy as
rem   the native mix path).
rem run B: FNX_RES_DEV=0 - must be BYTE-IDENTICAL to the p11a baseline ids
rem   (the whole feature is gated off; host chain untouched).
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

set FNX_DIAG=1

echo [p11d2] run A: defaults (chain active) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d2_a.txt 2>&1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 32 > logs\p11d2_53.txt 2>&1

echo [p11d2] run B: FNX_RES_DEV=0 (off arm) ...
set FNX_RES_DEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d2_b.txt 2>&1
set FNX_RES_DEV=

echo [p11d2] done: logs\p11d2_a.txt logs\p11d2_53.txt logs\p11d2_b.txt
