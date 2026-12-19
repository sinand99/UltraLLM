@echo off
rem P10e gate: pipelined multi-column GEMV tiles (default ON) vs the old
rem per-tile-sync path. Gate 1: the greedy ids MUST be character-identical
rem (the change is bitwise by construction). Gate 2: prefill chunk wall
rem (the "fwd: step dense=" lines) must not regress; expect a drop.
cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_DIAG=1

echo [p10e] run A: FNX_GEMV_PIPE=0 (old path) ...
set FNX_GEMV_PIPE=0
bin\fnx_fwd.exe "%S1%" "%S2%" --interleaved --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p10e_off.txt 2>&1

echo [p10e] run B: FNX_GEMV_PIPE=1 (pipelined) ...
set FNX_GEMV_PIPE=1
bin\fnx_fwd.exe "%S1%" "%S2%" --interleaved --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p10e_on.txt 2>&1

findstr /C:"greedy ids:" logs\p10e_off.txt > logs\p10e_ids_off.txt
findstr /C:"greedy ids:" logs\p10e_on.txt  > logs\p10e_ids_on.txt
fc /L logs\p10e_ids_off.txt logs\p10e_ids_on.txt > logs\p10e_idcmp.txt 2>&1
if errorlevel 1 (echo *** IDS DIFFER - see logs\p10e_idcmp.txt ***) else (echo IDS IDENTICAL: pass)

echo.
echo ---- greedy ids (both runs) ----
type logs\p10e_ids_off.txt
type logs\p10e_ids_on.txt
echo.
echo ---- per-chunk timing: OLD (off) ----
findstr /C:"fwd: step" logs\p10e_off.txt
echo.
echo ---- per-chunk timing: NEW (on) ----
findstr /C:"fwd: step" logs\p10e_on.txt
echo.
echo Full logs: logs\p10e_off.txt  logs\p10e_on.txt
pause
