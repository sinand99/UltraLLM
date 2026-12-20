@echo off
rem P11-D fa2 DEVP (graph-safe decode args: pos/n_kv/split-count via g_step,
rem fixed slot stride 24). Gate: fa2 dev selftest BIT-EXACT line in both runs;
rem run A uses devargs=1 ("device KV window live ... devargs 1"), run B
rem (FNX_ATTN_DEV=0) must be bit-exact identical ids. IDs must match the
rem p11a baseline (logs\p11a_long.txt).
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
echo [p11dattn] run A: defaults (DEVP on) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 32 > "logs\p11dattn_a.txt" 2>&1
set FNX_ATTN_DEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > "logs\p11dattn_b.txt" 2>&1
set FNX_ATTN_DEV=
echo [p11dattn] done: logs\p11dattn_a.txt logs\p11dattn_b.txt
