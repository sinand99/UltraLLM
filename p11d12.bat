@echo off
rem P11-D D10a-4a: QSA layer with zero host round-trips.
rem  - pick stays in g_qsI when the device window is armed (no D2H fetch,
rem    no streamSync); q for the window is a D2D copy of the device q
rem    (g_gd.oqa), no 24 KB H2D.
rem run A = defaults (keep + q_dev active).
rem run B = FNX_QSA_MASKDEV=0 (window/mask off: fetch variant + host mask
rem         + q H2D - the D10b path; must stay bit-exact to the baseline).
rem Gates (read logs p11d12_a/b):
rem  - run A ids == run B ids == baseline
rem    (1596 1144 4087 1156 579 3296 13 2570 3766 11173 13753 18922 25 328 760 17593)
rem  - run A: ZERO "qsa pick: recovery fetch failed", ZERO "chain reject",
rem    ZERO "qsa mask: device row DECLINED"; "DEVICE row" mask line present.
rem  - decode step lines: dense sub-timer should DROP vs p11d11 (~18 -> less);
rem    MoE/gap unchanged.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d12] run A: defaults (pick keep + q_dev D2D) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d12_a.txt 2>&1

echo [p11d12] run B: FNX_QSA_MASKDEV=0 (D10b path control) ...
set FNX_QSA_MASKDEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d12_b.txt 2>&1
set FNX_QSA_MASKDEV=

echo [p11d12] done: logs\p11d12_a.txt logs\p11d12_b.txt
