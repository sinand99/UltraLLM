@echo off
rem P11-D D10b: QSA selection mask built on device (T==1, device window live).
rem run A = defaults (device mask row in g_faM, host fill_mask + H2D skipped).
rem run B = FNX_QSA_MASKDEV=0 (host fill_mask + H2D; must be bit-identical).
rem Gates (I read the logs after you run this):
rem  - both runs: "qsa mask dev selftest: PASS (8 ranks)" at init (device row
rem    == host fill_mask at 8 ranks across the dense ceiling + all tail phases)
rem  - run A: exactly ONE "qsa mask: DEVICE row" line (or DECLINED + reason);
rem    run B: ZERO such lines
rem  - run A ids == run B ids == standing baseline (1596 1144 4087 ... 17593)
rem  - run A "fa2 dec: kern" per-layer time drops by the mask H2D
rem    (sub-timer evidence only, not a throughput gate)
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d10] run A: defaults (device mask row) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10_a.txt 2>&1

echo [p11d10] run B: FNX_QSA_MASKDEV=0 (host mask path) ...
set FNX_QSA_MASKDEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10_b.txt 2>&1

echo [p11d10] done: logs\p11d10_a.txt logs\p11d10_b.txt
