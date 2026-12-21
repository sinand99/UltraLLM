@echo off
rem P11-D D10a-1: device pool mirror (qsa pool rows built on device; decode
rem scoring skips the per-token pooled H2D; q H2D only).
rem run A = defaults (chain + device KV row + pool mirror).
rem run B = FNX_QSA_POOL=0 (old pooled-H2D path; must be bit-exact to A).
rem Gates (I read the logs after you run this):
rem  - run A: ONE "qsa pool selftest: PASS" line and ONE "device pool mirror
rem    active" line (mirror active = pool rows actually used)
rem  - run A ids == run B ids == standing baseline (1596 1144 4087 ... 17593)
rem  - run A decode step lines: dense/gdn/head unchanged; MoE unchanged
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d10] run A: defaults (device pool mirror ON) ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10_a.txt 2>&1

echo [p11d10] run B: FNX_QSA_POOL=0 (pooled H2D path) ...
set FNX_QSA_POOL=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt > logs\p11d10_b.txt 2>&1

echo [p11d10] done: logs\p11d10_a.txt logs\p11d10_b.txt
