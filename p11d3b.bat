@echo off
rem P11-D D3b-1 gate: deferred GDN chain replay (no per-layer chain sync).
rem run A = defaults (defer ON), run B = FNX_GDN_SYNC=1 (old sync path).
rem Gates (I read the logs): A ids == B ids == p10d2 gold;
rem B decode ~= p11d3_a (OFF arm inert); A decode wall/gap vs p11d3_a.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d3b] run A: defaults (chain launch deferred) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d3b_a.txt 2>&1

echo [p11d3b] run B: FNX_GDN_SYNC=1 (old per-layer sync path) ...
set FNX_GDN_SYNC=1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d3b_b.txt 2>&1
set FNX_GDN_SYNC=

echo [p11d3b] done: logs\p11d3b_a.txt logs\p11d3b_b.txt
