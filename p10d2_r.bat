@echo off
rem P10d.2 gate: row-blocking (R rows/warp) inside the multi-column GEMV
rem kernels. The x reload traffic (elements x 512 cols x 4B ~ 7.9 TB per
rem 512-token chunk) is independent of TILE=T; R is the only bit-preserving
rem way to divide it. R=1 is the previous (p10e) behaviour.
rem Gate 1: greedy ids MUST be character-identical for every R (the kernels
rem are bit-for-bit equal by construction, proven by gemv_q6kMC/q8MC/q5MC
rem selftests). Gate 2: prefill "fwd: step dense=" must drop with R.
cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_DIAG=1

echo [p10d2] run A: FNX_MC_R=1 (baseline = p10e) ...
set FNX_MC_R=1
bin\fnx_fwd.exe "%S1%" "%S2%" --interleaved --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p10d2_r1.txt 2>&1

echo [p10d2] run B: FNX_MC_R=2 (new default) ...
set FNX_MC_R=2
bin\fnx_fwd.exe "%S1%" "%S2%" --interleaved --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p10d2_r2.txt 2>&1

echo [p10d2] run C: FNX_MC_R=4 (deeper block) ...
set FNX_MC_R=4
bin\fnx_fwd.exe "%S1%" "%S2%" --interleaved --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p10d2_r4.txt 2>&1

rem Compare ONLY the id strings: the log prefix (timestamp, ctx counter)
rem differs between runs by design and made fc report a false FAIL.
powershell -NoProfile -Command "1..4 | %{ if($_ -ne 2){$n=@('1','2','4')[$_-1]; (Select-String -Path logs\p10d2_r$n.txt -Pattern 'greedy ids:').Line -replace '.*greedy ids: ','' | Set-Content logs\p10d2_ids_$n.txt} }"
fc /L logs\p10d2_ids_1.txt logs\p10d2_ids_2.txt > logs\p10d2_idcmp.txt 2>&1
if errorlevel 1 (echo *** IDS R1 vs R2 DIFFER - see logs\p10d2_idcmp.txt ***) else (echo IDS R1==R2: pass)
fc /L logs\p10d2_ids_1.txt logs\p10d2_ids_4.txt >> logs\p10d2_idcmp.txt 2>&1
if errorlevel 1 (echo *** IDS R1 vs R4 DIFFER - see logs\p10d2_idcmp.txt ***) else (echo IDS R1==R4: pass)
findstr /C:"selftest" logs\p10d2_r1.txt | findstr /C:"MC"

echo.
echo ---- greedy ids (all runs) ----
type logs\p10d2_ids_1.txt
type logs\p10d2_ids_2.txt
type logs\p10d2_ids_4.txt
echo.
echo ---- per-chunk timing: R=1 ----
findstr /C:"fwd: step" logs\p10d2_r1.txt
echo.
echo ---- per-chunk timing: R=2 ----
findstr /C:"fwd: step" logs\p10d2_r2.txt
echo.
echo ---- per-chunk timing: R=4 ----
findstr /C:"fwd: step" logs\p10d2_r4.txt
echo.
echo Full logs: logs\p10d2_r1.txt  logs\p10d2_r2.txt  logs\p10d2_r4.txt
pause
