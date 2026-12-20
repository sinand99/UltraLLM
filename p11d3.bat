@echo off
rem P11-D D3b-2 gate: GDN whole-body graph. VERDICT = three lines at the end:
rem   A) marker count must be 36 (all GDN layers captured)
rem   B) ids line count 2 = both arms produced ids
rem   C) fc /L must report "no differences encountered" (ON == OFF == gold)
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d3] run A: D3b-2 graph ON (default) ...
set FNX_GDN_BODY=1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d3_a.txt 2>&1

echo [p11d3] run B: FNX_GDN_BODY=0 (chain+step path) ...
set FNX_GDN_BODY=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d3_b.txt 2>&1
set FNX_GDN_BODY=

findstr /C:"whole-body graph" logs\p11d3_a.txt | find /c /v "" > logs\p11d3_markers.txt
findstr /C:"ours ids" logs\p11d3_a.txt > logs\p11d3_ids_a.txt
findstr /C:"ours ids" logs\p11d3_b.txt > logs\p11d3_ids_b.txt
echo [p11d3] captured-layer markers (want 36):
type logs\p11d3_markers.txt
echo [p11d3] ids A:
type logs\p11d3_ids_a.txt
echo [p11d3] ids B:
type logs\p11d3_ids_b.txt
echo [p11d3] diff A vs B (want: FC: no differences encountered):
fc /L logs\p11d3_ids_a.txt logs\p11d3_ids_b.txt
echo [p11d3] A timers (launch us = host cost, gpu us = device cost):
findstr /C:"replays," /C:"gemv dev:" /C:"chain diag" logs\p11d3_a.txt
echo [p11d3] B timers:
findstr /C:"replays," /C:"gemv dev:" /C:"chain diag" logs\p11d3_b.txt
echo [p11d3] decode step lines (wall truth):
findstr /C:"step dense" logs\p11d3_a.txt | findstr /V "layerloop" | more +9
findstr /C:"step dense" logs\p11d3_b.txt | findstr /V "layerloop" | more +9
