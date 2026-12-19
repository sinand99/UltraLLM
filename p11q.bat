@echo off
rem P11-Q gate. Proves the instruction-budget changes (I2F removal, per-group
rem scale decode, MC treatment), the MC R autotune picker, the VRAM peak-GBS
rem probe and the single-thread glue submit keep every accepted number.
rem
rem Expected:
rem   [1] long-prompt ids == the p10d2 baseline (logs\p10d2_ids_1.txt) - character-identical
rem   [2] 53-token probe: top1 = 1596 "We", top20 overlap 18/20, KL ~= 0.070
rem       (the accepted p10_fix / HEAD numerics)
rem   [3] run B (FNX_GEMV_R=1 FNX_MC_R=1: single-column kernels, no autotune)
rem       produces the SAME long ids as run A - R choice must never move bits
rem   [4] one "gemv peak: probed" line in run A (probe fires, theoretical GB/s)
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_DIAG=1

echo [p11q] run A: defaults (autotune + MC picker + peak probe) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11q_long.txt 2>&1
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --max-ctx 4096 > logs\p11q_53.txt 2>&1

echo [p11q] run B: FNX_GEMV_R=1 FNX_MC_R=1 (single-column path) ...
set FNX_GEMV_R=1
set FNX_MC_R=1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11q_long_b.txt 2>&1
set FNX_GEMV_R=
set FNX_MC_R=

powershell -NoProfile -Command "(Select-String -Path logs\p11q_long.txt -Pattern 'greedy ids:').Line -replace '^.*greedy ids:\s*','' | Set-Content logs\p11q_ids_a.txt; (Select-String -Path logs\p11q_long_b.txt -Pattern 'greedy ids:').Line -replace '^.*greedy ids:\s*','' | Set-Content logs\p11q_ids_b.txt; (Select-String -Path logs\p10d2_ids_1.txt -Pattern 'greedy ids:').Line -replace '^.*greedy ids:\s*','' | Set-Content logs\p10d2_ids_g.txt"
fc /L logs\p11q_ids_a.txt logs\p10d2_ids_g.txt > logs\p11q_idcmp.txt 2>&1
if errorlevel 1 (echo *** LONG IDS A vs p10d2 DIFFER - see logs\p11q_idcmp.txt ***) else (echo LONG IDS A == p10d2 baseline: PASS)
fc /L logs\p11q_ids_a.txt logs\p11q_ids_b.txt > nul 2>&1
if errorlevel 1 (echo *** LONG IDS A vs B DIFFER - autotune/R is NOT bit-neutral ***) else (echo R-PATH BITEQUALITY A==B: PASS)

echo.
echo ---- 53-token verdict (run A) ----
findstr /C:"KL(gold" /C:"PARITY" /C:"top1  " /C:"top20" logs\p11q_53.txt
echo.
echo ---- peak probe line (must appear exactly once in run A log) ----
findstr /C:"gemv peak:" logs\p11q_long.txt
echo.
echo Full logs: logs\p11q_long.txt  logs\p11q_53.txt  logs\p11q_long_b.txt
