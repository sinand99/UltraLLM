@echo off
rem P11-A gate. TC path (dequant -> FP16 + cuBLAS over all T columns) added to
rem three sites: QSA indexer projections (FNX_GEMM_T_IDX), router + shared-expert
rem gate/up (FNX_GEMM_T_RT), HC mix down/inject/up (FNX_GEMM_T_HC). All default
rem ON at T>1. The bit-exact multi_t tiles stay reachable with value "0".
rem
rem Expected:
rem   [1] run B (all three gates =0): long ids == the p10d2 baseline string,
rem       bit-exact -> proves the new code is inert when disabled.
rem   [2] run A (TC ON): 53-token verdict keeps top1 = id 1596 'We' and
rem       top20 overlap >= 18/20. TC is NOT bit-exact: KL and long ids MAY
rem       drift; both are reported and compared against the p10d2 string.
rem   [3] run A long log contains the "gemm_t_dev: warm-up done" line (the TC
rem       path actually ran).
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

set FNX_DIAG=1

echo [p11a] run A: defaults (TC ON for idx, rt, hc at T>1) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11a_long.txt 2>&1
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --max-ctx 4096 > logs\p11a_53.txt 2>&1

echo [p11a] run B: FNX_GEMM_T_IDX=0 FNX_GEMM_T_RT=0 FNX_GEMM_T_HC=0 (bit-exact paths) ...
set FNX_GEMM_T_IDX=0
set FNX_GEMM_T_RT=0
set FNX_GEMM_T_HC=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11a_long_b.txt 2>&1
set FNX_GEMM_T_IDX=
set FNX_GEMM_T_RT=
set FNX_GEMM_T_HC=

powershell -NoProfile -Command "(Select-String -Path logs\p11a_long.txt -Pattern 'greedy ids:').Line -replace '.*greedy ids:\s*','' | Set-Content logs\p11a_ids_a.txt; (Select-String -Path logs\p11a_long_b.txt -Pattern 'greedy ids:').Line -replace '.*greedy ids:\s*','' | Set-Content logs\p11a_ids_b.txt; (Select-String -Path logs\p10d2_ids_1.txt -Pattern 'greedy ids:').Line -replace '.*greedy ids:\s*','' | Set-Content logs\p10d2_ids_ref.txt"
fc /L logs\p11a_ids_b.txt logs\p10d2_ids_ref.txt > nul 2>&1
if errorlevel 1 (echo *** GATE1 FAIL: run B ids differ from the p10d2 baseline - gates NOT inert ***) else (echo GATE1 run B == p10d2 baseline bit-exact: PASS)
fc /L logs\p11a_ids_a.txt logs\p10d2_ids_ref.txt > nul 2>&1
if errorlevel 1 (echo NOTE: run A TC ids differ from baseline - TC drift, compare verdicts below) else (echo NOTE: run A TC ids == baseline, no visible TC drift)

echo.
echo ---- run A 53-token verdict ----
findstr /C:"'We'  -> MATCH" logs\p11a_53.txt > nul && (echo GATE2 top1 == id 1596: PASS) || (echo *** GATE2 FAIL: top1 is not 1596 ***)
findstr /C:"top20 overlap" /C:"KL(gold" /C:"PARITY" logs\p11a_53.txt
echo ---- run B long-run verdict (must match p11q: 18/20, KL 0.070191) ----
findstr /C:"top20 overlap" /C:"KL(gold" logs\p11a_long_b.txt

echo.
echo ---- TC evidence: warm-up line count in run A (expect 1) ----
findstr /C:"gemm_t_dev: warm-up done" logs\p11a_long.txt
echo ---- per-chunk timing: run A prefill chunks (compare p11q wall ~7.9 s) ----
findstr /C:"fwd: step" logs\p11a_long.txt | findstr PREFILL
echo ---- per-chunk timing: run A decode ----
findstr /C:"fwd: step" logs\p11a_long.txt | findstr DECODE

echo.
echo Full logs: logs\p11a_long.txt  logs\p11a_53.txt  logs\p11a_long_b.txt
