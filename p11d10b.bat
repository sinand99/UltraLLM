@echo off
rem P11-D D10b debug: live byte-compare of the device mask row vs host
rem fill_mask on the SAME pick, every QSA layer, every decode step.
rem Run A = defaults + FNX_QSA_MASKDBG=1. Zero MISMATCH lines == the device
rem row is provably equal on live data; then the id divergence has another
rem cause. MISMATCH lines name layer + rank + first differing byte.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

set FNX_QSA_MASKDBG=1
echo [p11d10b] run A: defaults + live mask byte-compare ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10b_a.txt 2>&1

echo [p11d10b] done: logs\p11d10b_a.txt
