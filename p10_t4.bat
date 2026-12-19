@echo off
rem P10-T4 + T2 gate. Changes under test:
rem  - device greedy argmax after the head GEMV (FNX_TOP1, default ON):
rem    the id comes from a stream-ordered argmax kernel into 4-byte pinned
rem    memory instead of a 248320-float host scan. A one-time self-check
rem    compares it to the host scan on first use; any mismatch logs
rem    "top1 self-check" and disables the path permanently.
rem  - T1 instruction fixes + per-shape R autotune (r_pick): first run per
rem    shape prints "gemv autotune:" lines and writes .\fnx_gemv_r_table.txt;
rem    later runs load it ("gemv table:" line).
rem GATE 1: greedy ids must equal the known-good p10d2 string EXACTLY.
rem GATE 2: no "top1 self-check" line (device id == host id).
setlocal
cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

del /q fnx_gemv_r_table.txt 2>nul

echo [p10t4] run A: top1 ON (default), autotune pass 1 ...
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --max-ctx 4096 --chunk 512 > logs\p10_t4_on.txt 2>&1

echo [p10_t4] run B: FNX_TOP1=0 (host scan), same ids expected ...
set FNX_TOP1=0
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --max-ctx 4096 --chunk 512 > logs\p10_t4_off.txt 2>&1
set FNX_TOP1=

echo.
powershell -NoProfile -ExecutionPolicy Bypass -File p10_t4_ids.ps1
if errorlevel 1 (echo *** ID GATE FAILED - details above and in logs\p10_t4_*.txt ***) else (echo ALL ID GATES PASS)

echo.
echo ---- autotune lines (run A, first time per shape) ----
findstr /C:"gemv autotune" logs\p10_t4_on.txt
echo ---- table load (run B) ----
findstr /C:"gemv R table" logs\p10_t4_off.txt
echo ---- MC selftests (both runs) ----
findstr /C:"selftest" logs\p10_t4_on.txt
echo.
echo ---- per-chunk timing: top1 ON ----
findstr /C:"fwd: step" logs\p10_t4_on.txt
echo.
echo ---- per-chunk timing: top1 OFF ----
findstr /C:"fwd: step" logs\p10_t4_off.txt
echo.
echo Full logs: logs\p10_t4_on.txt  logs\p10_t4_off.txt
pause
