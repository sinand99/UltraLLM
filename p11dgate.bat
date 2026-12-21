@echo off
rem P11-D D9 phase B: GDN gate chain (dots + sigmoid + softplus) on device.
rem run A = defaults (FNX_GDN_GATE_DEV default ON: no ab D2H, graphs built
rem         without the pinned-AB H2D nodes).
rem run B = FNX_GDN_GATE_DEV=0 (A-phase raw-dot round trip; must be
rem         bit-identical with the p11d9/p11db baseline ids).
rem No post-processing here - the agent reads logs\p11dgate_a.txt / _b.txt.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11dgate] run A: defaults (device gate chain active) ...
set FNX_GDN_GATE_DEV=1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11dgate_a.txt 2>&1

echo [p11dgate] run B: FNX_GDN_GATE_DEV=0 (A-phase path, must equal baseline) ...
set FNX_GDN_GATE_DEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 16 > logs\p11dgate_b.txt 2>&1
set FNX_GDN_GATE_DEV=

echo [p11dgate] done: logs\p11dgate_a.txt logs\p11dgate_b.txt
