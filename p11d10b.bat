@echo off
rem P11-D D10b verification (engine level). D10b = whole-step T=1 graph prep:
rem probes + inputs. run A = defaults (graph step path active).
rem run B = FNX_QSA_MASKDEV=0 (host mask path; must stay bit-identical).
rem Gates (read from logs after the run):
rem  - run A: "inline step graph selftest: PASS" exactly once at startup
rem    (replaces the old "child graph selftest" line - child graphs are
rem    refused on this CUDA 13 box; Strata records module bodies inline)
rem  - run A: "graph step selftest: PASS" + "doorbell selftest: PASS"
rem  - run A ids == run B ids == p11d2 baseline (1596 1144 4087 1156 579
rem    3296 13 2570 3766 11173 13753 18922 25 328 760 17593)
rem  - decode wall: compare step lines str-matched vs logs\p11d10_a.txt
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d10b] run A: defaults (graph path active, inline probe) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10b_a.txt 2>&1

echo [p11d10b] run B: FNX_QSA_MASKDEV=0 (host mask path) ...
set FNX_QSA_MASKDEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10b_b.txt 2>&1
set FNX_QSA_MASKDEV=

echo [p11d10b] done: logs\p11d10b_a.txt logs\p11d10b_b.txt
