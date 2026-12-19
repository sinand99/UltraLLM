@echo off
rem P11-C step 0b: steady-state MoE census. Long generation so adaptive
rem admission (interval=64) actually converges. Watch: "moe census" lines over
rem the run (hit-rate trend) and decode step walls (t/s trend).
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [p11c0b] 256-token decode, no stop ...
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt --greedy 256 --no-stop > "logs\p11c0b.txt" 2>&1

echo [p11c0b] done: logs\p11c0b.txt
