@echo off
rem P11-D D10b: capture diagnostics round. The walk must now NAME its refusal
rem (capchk state, walk: lines, mask_dev rej / kv_ready / gdn body code=).
rem run A = FNX_GRAPH_DECODE=1: expect ONE "graph-step: captured" line, or a
rem   single named "capture refused (...)" line naming the exact stage.
rem run B = FNX_GRAPH_DECODE=1 FNX_TRACE=1: [TRC] enter/exit markers locate a
rem   hang by the unclosed marker; every QSA/window/pick reject prints a name.
rem run C = defaults (graph off) control: ids must match p11d10c_a exactly
rem   (the maskdev drift bug is separate, NOT this gate).
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d10e] run A: FNX_GRAPH_DECODE=1 ...
set FNX_GRAPH_DECODE=1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10e_a.txt 2>&1

echo [p11d10e] run B: FNX_GRAPH_DECODE=1 FNX_TRACE=1 ...
set FNX_TRACE=1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10e_b.txt 2>&1
set FNX_TRACE=
set FNX_GRAPH_DECODE=

echo [p11d10e] run C: defaults control ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10e_c.txt 2>&1

echo [p11d10e] done: logs\p11d10e_a.txt logs\p11d10e_b.txt logs\p11d10e_c.txt
