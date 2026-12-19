@echo off
rem P11-C1: calibration profile A/B. Same 256-token no-stop decode.
rem Run A: no profile (prompt-histogram ranking) - cold-start + convergence.
rem Run B: FNX_EXPERT_PROFILE = Strata's shipped STRP file (coder profile not
rem used; the 196632-B one byte-confirmed against our loader).
rem Compare "moe census" hit-rate trends and decode walls between A and B.
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11c1] run A: no profile ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 256 --no-stop > "logs\p11c1_noprof.txt" 2>&1

echo [p11c1] run B: FNX_EXPERT_PROFILE=Strata expert-profile.bin ...
set FNX_EXPERT_PROFILE=G:\AI\Text\Apps\Strata\data\expert-profile.bin
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 256 --no-stop > "logs\p11c1_prof.txt" 2>&1

echo [p11c1] done: logs\p11c1_noprof.txt logs\p11c1_prof.txt
