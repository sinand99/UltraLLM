@echo off
rem P11-D D10b v2: whole-step decode graph, two segments split at the PLE host
rem island (PLE runs eagerly between them; FNX_GRAPH_DECODE=1 on ALL runs here;
rem the default-off arm was proven inert minutes ago in p11d10b_b.txt).
rem Gates (I read the logs after this runs):
rem  - run A: "graph-step: captured (... split at PLE layer N ...)" appears,
rem    NO "capture refused" / "replay/service failure" lines
rem  - run A ids byte-identical to run A2 (determinism, same timing)
rem  - run V: 53-token verdict, top1=1596, KL in band (~0.070), no crash
rem  - decode wall A vs the previous eager logs = the performance gate
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_GRAPH_DECODE=1

echo [p11d10b] run A: whole-step graph, long prompt + greedy 16 ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10b_a.txt 2>&1

echo [p11d10b] run A2: identical repeat (determinism check) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10b_a2.txt 2>&1

echo [p11d10b] run V: 53-token verdict with the graph on ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 > logs\p11d10b_v.txt 2>&1

echo [p11d10b] done: logs\p11d10b_a.txt logs\p11d10b_a2.txt logs\p11d10b_v.txt
