@echo off
rem P11-D step 4a: graph_step boundary kernels + WDDM capture/launch proof.
rem Gate (I check the logs): run A must print exactly one
rem "graph step selftest: PASS (4097-node graph, in-graph host-flag wait, ..."
rem line near startup; run B (FNX_GRAPH_STEP=0) must print "skipped" instead.
rem Inference is untouched: greedy ids A == B and == the default 53-token
rem baseline ids (same as logs\p11c*_old.txt / p11d runs).
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
echo [p11dgraph] run A: defaults (graph-step selftest runs) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 > "logs\p11dgraph_a.txt" 2>&1
set FNX_GRAPH_STEP=0
echo [p11dgraph] run B: FNX_GRAPH_STEP=0 (selftest must be skipped) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 > "logs\p11dgraph_b.txt" 2>&1
set FNX_GRAPH_STEP=
echo [p11dgraph] done: logs\p11dgraph_a.txt logs\p11dgraph_b.txt
