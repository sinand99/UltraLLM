@echo off
rem P11-D D7: FNX_PCIE_F default pinned to 0.35 (Strata's tuned value for
rem this box); autotune only when FNX_PCIE_F=-1 is set explicitly.
rem Run A: defaults -> log must show "pcie tier: f=0.350 (code default)";
rem        ids must equal the p11d3/p11d5 baseline (B in p11d6 proved 0.35
rem        keeps ids identical on this prompt).
rem Run B: FNX_PCIE_F=-1 -> autotune opt-in; with 32 steps the log must show
rem        "pcie tier: autotune cpu=... k=... -> f=..." at step 24.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d7] run A: defaults (pinned 0.35) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11d7_a.txt 2>&1

echo [p11d7] run B: FNX_PCIE_F=-1 (autotune opt-in) ...
set FNX_PCIE_F=-1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 32 > logs\p11d7_b.txt 2>&1
set FNX_PCIE_F=

echo [p11d7] done: logs\p11d7_a.txt logs\p11d7_b.txt
