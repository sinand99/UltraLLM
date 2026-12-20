@echo off
rem P11-D D3a gate: doorbell kernel built + self-tested; NO production call
rem site yet. Gate = pure no-regression run:
rem   1. log shows "graph step selftest: PASS", "hc combine selftest: PASS",
rem      "doorbell selftest: PASS" (three startup proofs)
rem   2. greedy ids == p10d2 gold (1596 1144 4087 ... 760 17593)
rem   3. zero ERROR lines
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d3] run A: defaults (all selftests on) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d3_a.txt 2>&1

echo [p11d3] done: logs\p11d3_a.txt
