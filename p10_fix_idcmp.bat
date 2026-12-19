@echo off
rem P10 fix gate: the IQ4_XS scales_h codemod (ib<=2 trick) corrupted every
rem IQ4_XS weight decode for sub-blocks ib=3..7 (L47 experts are IQ4_XS).
rem Reverted to the original (sh >> (2*ib)) & 3 form. This bat proves the
rem fix restored the accepted numerics.
rem
rem Expected after the fix:
rem   [1] long-prompt ids == logs\p10d2_ids_1.txt (the "13 2570 3766" line,
rem       the accepted baseline since the 12-18 gdnT change)
rem   [2] 53-token probe: top1 = 1596 and KL ~= 0.07 (== the HEAD 9963a64
rem       headcheck level). Corrupted tree gave top1 WRONG, KL 10.19.
rem       (The 12-18 03:24 lg_cmp 0.3025 episode does NOT persist at HEAD,
rem       so 0.07 is the right comparison point.)
cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_DIAG=1

echo [fix] run 1: long prompt (3416 ids), same command as p10d2_r.bat A ...
bin\fnx_fwd.exe "%S1%" "%S2%" --interleaved --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p10_fix_long.txt 2>&1

echo [fix] run 2: 53-token probe with gold parity ...
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --max-ctx 4096 > logs\p10_fix_53.txt 2>&1
set FNX_DIAG=

rem Normalize BOTH sides to bare id strings (the p10d2_ids_1.txt file keeps
rem full log lines; comparing raw vs stripped produced a false FAIL 12-19).
powershell -NoProfile -Command "(Select-String -Path logs\p10_fix_long.txt -Pattern 'greedy ids:').Line -replace '^.*greedy ids:\s*','' | Set-Content logs\p10_fix_ids.txt; (Select-String -Path logs\p10d2_ids_1.txt -Pattern 'greedy ids:').Line -replace '^.*greedy ids:\s*','' | Set-Content logs\p10d2_ids_g.txt"
fc /L logs\p10_fix_ids.txt logs\p10d2_ids_g.txt > logs\p10_fix_idcmp.txt 2>&1
if errorlevel 1 (echo *** LONG IDS DIFFER from p10d2 baseline - see logs\p10_fix_idcmp.txt ***) else (echo LONG IDS == p10d2 baseline: PASS)

echo.
echo ---- 53-token verdict ----
findstr /C:"KL(gold" /C:"PARITY" /C:"top1" logs\p10_fix_53.txt | findstr /V /C:"p10"
echo.
echo ---- greedy ids (long) ----
type logs\p10_fix_ids.txt
echo.
echo Full logs: logs\p10_fix_long.txt  logs\p10_fix_53.txt
