@echo off
rem Determinism probe: run the SAME default config twice.
rem If ids A1 != A2, greedy drift is MoE placement nondeterminism
rem (str/gpu counts already differ run to run), not a code change.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d13] run A1: defaults ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d13_a1.txt 2>&1

echo [p11d13] run A2: defaults (identical) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d13_a2.txt 2>&1

echo [p11d13] done: logs\p11d13_a1.txt logs\p11d13_a2.txt
