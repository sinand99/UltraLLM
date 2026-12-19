@echo off
rem P10 T4b - BISECT the p10_t4 id drift.
rem Run A: FNX_GEMV_R=1 forces every single-shape GEMV back to R=1 (what the
rem committed R table effectively gave the p10d2 gold build). If ids come back
rem equal to the p10d2 gold string, the T2 autotune R>1 paths are the cause.
setlocal
cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

set FNX_DIAG=1

echo [p10t4b] run A: FNX_GEMV_R=1 (no autotune, single-row GEMV) ...
set FNX_GEMV_R=1
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --max-ctx 4096 --chunk 512 > logs\p10_t4b_on.txt 2>&1
if errorlevel 1 ( echo [p10t4b] FAILED early - see logs\p10_t4b_on.txt & exit /b 1 )
if not exist logs\p10_t4b_on.txt ( echo [p10t4b] NO LOG - the run did not start. & exit /b 1 )
set FNX_GEMV_R=

powershell -NoProfile -ExecutionPolicy Bypass -File p10_t4b_ids.ps1 logs\p10_t4b_on.txt
if errorlevel 1 ( echo *** ID BISECT FAILED - details in logs\p10_t4b_on.txt ***) else ( echo *** ID BISECT RESOLVED ***)
endlocal
