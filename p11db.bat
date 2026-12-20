@echo off
rem P11-D D3c gate: publish doorbells on the mix + router graphs.
rem run A = defaults (FNX_DB default ON), run B = FNX_DB=0 (old sync path).
rem Both arms must be bit-exact with the p11d3 baseline ids.
rem No post-processing here - the agent reads logs\p11db_a.txt / p11db_b.txt.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11db] run A: defaults (doorbells ON) ...
set FNX_DB=1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11db_a.txt 2>&1

echo [p11db] run B: FNX_DB=0 (streamSync path) ...
set FNX_DB=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11db_b.txt 2>&1
set FNX_DB=

echo [p11db] done: logs\p11db_a.txt logs\p11db_b.txt
