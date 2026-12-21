@echo off
rem P11-D D9: device GDN alpha/beta dots (bit-exact replica of host dot()).
rem run A = defaults (device dots + D2H + host sig/splus).
rem run B = FNX_GDN_AB_DEV=0 (host dots; must be byte-identical to the old build).
rem Gates (I read the logs after you run this):
rem  - run A ids == run B ids == standing baseline (1596 1144 4087 ... 17593):
rem    the kernel was gated bit-exact in fnx_ktest ("dot bit-exact over 10 lengths")
rem  - run A: exactly ONE "gdn ab: weight mirror" line (~35 MB) and the
rem    RESERVE/expert-cache lines stay at the p11d8 level
rem  - run A: the "sub ms: gdn ab" diag drops to ~0 / disappears (host dots
rem    skipped); sub-timer evidence only, not a throughput gate
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d9] run A: defaults (device alpha/beta dots) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d9_a.txt 2>&1

echo [p11d9] run B: FNX_GDN_AB_DEV=0 (host dots) ...
set FNX_GDN_AB_DEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d9_b.txt 2>&1

echo [p11d9] done: logs\p11d9_a.txt logs\p11d9_b.txt
