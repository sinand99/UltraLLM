@echo off
rem P11-D D4a run A only (run B completed earlier, logs\p11d4_b.txt kept).
rem Run A died after first-decode L2 capture; this run locates the stage.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_QSA_DEV=1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d4_a.txt 2>&1
echo [p11d4] done: logs\p11d4_a.txt
