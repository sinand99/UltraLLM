@echo off
rem P11-D D5a gate: device KV row quantization from the head chain.
rem Run A = defaults (chain + device kv), B = FNX_KV_DEV=0 (host quant),
rem C = FNX_QSA_DEV=0 (whole chain off). All three ids lines must be equal.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d5] run A: defaults (chain + device KV row) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d5_a.txt 2>&1

echo [p11d5] run B: FNX_KV_DEV=0 (host quant, chain stays on) ...
set FNX_KV_DEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d5_b.txt 2>&1
set FNX_KV_DEV=

echo [p11d5] run C: FNX_QSA_DEV=0 (whole head chain off) ...
set FNX_QSA_DEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d5_c.txt 2>&1
set FNX_QSA_DEV=

echo [p11d5] done: logs\p11d5_a.txt logs\p11d5_b.txt logs\p11d5_c.txt
