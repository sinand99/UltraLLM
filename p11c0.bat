@echo off
rem P11-C step 0: MoE tier census (measurement only, zero behaviour change).
rem Expect: ids identical to the p10d2 baseline, and one "moe census:" line per
rem deep diag sample giving slots / routes / resident% / stream% / cpu%.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11c0] run A: long prompt + greedy 16 ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > "logs\p11c_long.txt" 2>&1

echo [p11c0] run B: default 53-token prompt ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 > "logs\p11c_53.txt" 2>&1

echo [p11c0] done: logs\p11c_long.txt logs\p11c_53.txt
