@echo off
rem P11-D D1: hc combine selftest gate. One long run, defaults.
rem Gates in the log: 1) "hc combine selftest: PASS" and "graph step selftest: PASS" lines
rem 2) long ids == p11a baseline (this commit changes no behavior).
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
echo [p11d1] run A: defaults (selftests run) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d1_a.txt 2>&1
echo [p11d1] done: logs\p11d1_a.txt
