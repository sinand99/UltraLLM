@echo off
rem P11-D determinism gate. p11d10d showed BOTH arms (default and
rem FNX_QSA_MASKDEV=0) drifting from the p11dgate baseline ids, and run A
rem drifting differently than its own earlier runs of the same code.
rem Hypothesis: decode is run-to-run non-deterministic at near-ties
rem (MoE cache adapt timing -> CPU/GPU expert tier flips?), so flag-based
rem bisect was chasing noise.
rem Same build, same args, two runs; ids must be byte-identical.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d10e] run A1: defaults, long prompt ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10e_a1.txt 2>&1

echo [p11d10e] run A2: identical args again ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10e_a2.txt 2>&1

findstr /C:"ours ids:" logs\p11d10e_a1.txt > logs\p11d10e_ids_a1.txt
findstr /C:"ours ids:" logs\p11d10e_a2.txt > logs\p11d10e_ids_a2.txt
echo [p11d10e] ids run 1:
type logs\p11d10e_ids_a1.txt
echo [p11d10e] ids run 2:
type logs\p11d10e_ids_a2.txt
echo [p11d10e] DIFF (identical runs -> "FC: no differences encountered"):
fc logs\p11d10e_ids_a1.txt logs\p11d10e_ids_a2.txt

echo [p11d10e] done: logs\p11d10e_a1.txt logs\p11d10e_a2.txt
