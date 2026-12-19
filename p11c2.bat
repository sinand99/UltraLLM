@echo off
rem P11-C cache policy A/B (v8 P11-C items 2+3):
rem   change 1: hot arena ranked by the calibration profile (default on)
rem   change 2: adaptive tick defaults = Strata machine json (every=1,
rem             swaps=160, decay=0.97; old hardcoded: every=64, swaps=64)
rem Baseline for comparison: logs\p11c1_prof.txt (same prompt, same args).
rem HERMETIC: setlocal keeps these vars inside this bat; run A starts clean
rem regardless of what an earlier run left in the console.
setlocal
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

set FNX_HOT_PROFILE=
set FNX_ADAPT_INTERVAL=
set FNX_ADAPT_SWAPS=
set FNX_ADAPT_DECAY=

echo [p11c2] run A: new defaults (profile-ranked hot arena, tick 1/160/0.97) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --max-ctx 4096 --chunk 512 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --no-stop > logs\p11c2_new.txt 2>&1

echo [p11c2] run B: old behavior (histogram hot arena, tick 64/0.97) ...
set FNX_HOT_PROFILE=0
set FNX_ADAPT_INTERVAL=64
set FNX_ADAPT_SWAPS=64
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --max-ctx 4096 --chunk 512 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --no-stop > logs\p11c2_old.txt 2>&1

endlocal
echo [p11c2] done: logs\p11c2_new.txt logs\p11c2_old.txt
