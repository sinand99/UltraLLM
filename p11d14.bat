@echo off
rem P11-D D10a-4a numeric gate via the 53-token VERDICT (top1/20-overlap/KL).
rem Long-prompt ids drift A-vs-B was proven to be MoE expert-placement
rem sensitivity (GPU/CPU expert rounding, documented "not bit-exact by
rem construction", gate = ids+KL not memcmp). Three identical default runs
rem are mutually bit-identical -> code is deterministic.
rem Gates (I read logs):
rem  - both arms: top1 = id 1596 MATCH, top20 overlap 18/20,
rem    KL within ~0.070 band (parity_check.txt / p11a: 0.071095).
rem  - run A must NOT contain "recovery fetch failed" / "DECLINED".
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d14] run A: defaults 53-token verdict ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 > logs\p11d14_a.txt 2>&1

echo [p11d14] run B: FNX_QSA_MASKDEV=0 53-token verdict ...
set FNX_QSA_MASKDEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 > logs\p11d14_b.txt 2>&1
set FNX_QSA_MASKDEV=

echo [p11d14] done: logs\p11d14_a.txt logs\p11d14_b.txt
