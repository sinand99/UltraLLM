@echo off
rem P11-D D10b bisect: default-path ids diverged from the p11d2 baseline
rem (p11d10_a at step ~10, p11d10b_a at step ~5; MASKDEV=0 arm stayed exact).
rem run A = defaults (repro; compare ids with p11d10b_a).
rem run B = FNX_QSA_MASKDBG=1 (byte-compares the LIVE device mask row vs the
rem         host fill_mask every layer/step; now fetches the keep-variant pick
rem         first - that fetch was missing, the gate never really ran).
rem         Numerically identical to run A expected.
rem run C = FNX_QSA_MASKDEV=0 (host mask; control, must stay = baseline).
rem Gates:
rem  - run B: ZERO "maskdbg: MISMATCH" lines  -> mask contents equal (bug is
rem    NOT mask bytes). Any MISMATCH line = root cause with layer/rank/byte.
rem  - run B ids == run A ids (debug arm must not change numbers).
rem  - run C ids == baseline (1596 1144 4087 1156 579 3296 13 2570 3766
rem    11173 13753 18922 25 328 760 17593).
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d10c] run A: defaults ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10c_a.txt 2>&1

echo [p11d10c] run B: FNX_QSA_MASKDBG=1 ...
set FNX_QSA_MASKDBG=1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10c_b.txt 2>&1
set FNX_QSA_MASKDBG=

echo [p11d10c] run C: FNX_QSA_MASKDEV=0 (control) ...
set FNX_QSA_MASKDEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10c_c.txt 2>&1
set FNX_QSA_MASKDEV=

echo [p11d10c] done: logs\p11d10c_a.txt logs\p11d10c_b.txt logs\p11d10c_c.txt
