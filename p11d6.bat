@echo off
rem P11-D D6: PCIe share (g_pcie_f) A/B. Strata's json pins 0.35 on this box;
rem our seed is 0.523 (naive L/(L+R), no pool-contention factor).
rem Run A = pinned 0.523 (current effective value), B = pinned 0.35 (Strata),
rem C = default autotune (seed 0.523, completes at decode step 24 with the
rem ported k(R) formula -> expect a "pcie tier: autotune ... k=..." line).
rem Compare DECODE step wall/moe averages between A and B. Not an ids gate:
rem streamed vs CPU FP differ, near-tie id drift is expected here.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d6] run A: FNX_PCIE_F=0.523 (current share) ...
set FNX_PCIE_F=0.523
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 32 > logs\p11d6_a.txt 2>&1

echo [p11d6] run B: FNX_PCIE_F=0.35 (Strata tuned value) ...
set FNX_PCIE_F=0.35
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 32 > logs\p11d6_b.txt 2>&1
set FNX_PCIE_F=

echo [p11d6] run C: default autotune (k-factor, completes at step 24) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 32 > logs\p11d6_c.txt 2>&1

echo [p11d6] done: logs\p11d6_a.txt logs\p11d6_b.txt logs\p11d6_c.txt
