@echo off
rem P11-D D10a-2: indexer chain on device (q/k gemv + ring + pool close +
rem q norm/rope run on device at T=1; scorer q reads the device buffer).
rem run A = defaults (chain ON).
rem run B = FNX_QSA_DEV=0 (head chain + indexer chain + KV row OFF - the
rem         original host path; must stay bit-exact to the baseline).
rem Gates (I read the logs after you run this):
rem  - run A: ONE "qsa idx chain selftest: PASS" line and ONE
rem    "qsa idx dev: indexer chain active" line; ZERO "chain reject" lines.
rem  - run A ids == run B ids == standing baseline
rem    (1596 1144 4087 1156 579 3296 13 2570 3766 11173 13753 18922 25 328 760 17593)
rem  - decode step lines: dense/head sub-timers drop (fewer syncs); MoE unchanged.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d11] run A: defaults (indexer chain on device) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d11_a.txt 2>&1

echo [p11d11] run B: FNX_QSA_DEV=0 (host path) ...
set FNX_QSA_DEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d11_b.txt 2>&1

echo [p11d11] done: logs\p11d11_a.txt logs\p11d11_b.txt
