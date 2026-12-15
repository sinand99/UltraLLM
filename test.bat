cd /d D:\dev\proj\personal\UltraLLM
set FNX_DIAG=1
set FNX_FA2=0
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --ids-file probe_long\long8k_ids.txt --greedy 8 --max-ctx 11264 > logs\pf_cpu.txt 2>&1
set FNX_FA2=
set FNX_DIAG=
findstr /C:"qsa att" /C:"idxmask" /C:"greedy ids" logs\pf_cpu.txt
pause