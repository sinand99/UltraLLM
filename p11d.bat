@echo off
rem P11-D step 2: device-scalar QSA chain (graph-safe plumbing).
rem Run A: default (FNX_QSA_DEV default-ON). Gates in logs:
rem   1. "qsa_dev_selftest ... BIT-EXACT ... PASS" line present
rem   2. "qsa topk: ... dev-scalar" line present (dev arm active)
rem   3. run A greedy ids == run B ids == p11a baseline (p10d2 gold)
rem Run B: FNX_QSA_DEV=0 (argument path; must be bit-exact with run A).
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d] run A: defaults (QSA dev-scalar chain active) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d_a.txt 2>&1

echo [p11d] run B: FNX_QSA_DEV=0 (argument path, must be bit-exact) ...
set FNX_QSA_DEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d_b.txt 2>&1
set FNX_QSA_DEV=

echo [p11d] done: logs\p11d_a.txt logs\p11d_b.txt
