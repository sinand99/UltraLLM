@echo off
rem P11-D D8: gap-attribution instrumentation only (no behavior change).
rem Check in logs\p11d8_a.txt:
rem  - ids == the standing baseline (1596 1144 4087 ... 17593)
rem  - one "fwd: gap split:" line per decode step; its "unacc" explains the
rem    old constant ~22 ms gap; db_wait must be <= unacc
rem  - "fwd: graph:" census now shows the GLOBAL launch count (replays >>
rem    the old single-site number)
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d8] run A: long prompt + greedy 16 ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d8_a.txt 2>&1

echo [p11d8] done: logs\p11d8_a.txt
