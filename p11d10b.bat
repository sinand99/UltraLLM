@echo off
rem P11-D D10a-1 DEBUG: ids drifted with the pool mirror at step 8.
rem This run byte-compares every device mirror pool row against the REAL
rem forward.cpp builder output (FNX_QSA_POOLDBG=1). Diff lines name the
rem layer, row index, and first differing float. No diff lines + drifting
rem ids would mean the divergence is NOT in pool row bytes.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_QSA_POOLDBG=1

echo [p11d10b] run A: defaults + pool row byte-compare ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10b_a.txt 2>&1

echo [p11d10b] done: logs\p11d10b_a.txt
