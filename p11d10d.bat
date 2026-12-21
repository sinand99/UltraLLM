@echo off
rem P11-D D10b severity gate. The long-prompt ids of the default (maskdev/
rem keep/qsaDevQ) arm drift from the FNX_QSA_MASKDEV=0 control (step ~5).
rem Both arms produce IDENTICAL top-20 at the last prompt token in the ids
rem line, but downstream decode diverges - so there is a real logit delta
rem with argmax luck hiding it at first. --dump-logits + --compare-logits
rem gives the exact delta (tol 0) at that token: magnitude + first differing
rem index. If the delta is zero the divergence is NOT from this token's
rem logits and the search moves to the decode-step path.
rem run A: defaults, dump logits.
rem run B: FNX_QSA_MASKDEV=0, compare against A's dump.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11d10d] run A: defaults, long prompt, dump logits ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt --dump-logits logs\p11d10d_a.fnxd > logs\p11d10d_a.txt 2>&1

echo [p11d10d] run B: control arm, compare logits vs A ...
set FNX_QSA_MASKDEV=0
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 16 --ids-file probe_long\long_prompt_ids.txt --compare-logits logs\p11d10d_a.fnxd > logs\p11d10d_b.txt 2>&1
set FNX_QSA_MASKDEV=

echo [p11d10d] done: logs\p11d10d_a.txt logs\p11d10d_b.txt logs\p11d10d_a.fnxd
