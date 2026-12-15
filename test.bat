cd /d D:\dev\proj\personal\UltraLLM
set FNX_DIAG=1
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --ids-file probe_long\long8k_ids.txt --greedy 8 --max-ctx 11264 > logs\tau10k.txt 2>&1
set FNX_DIAG=
findstr /C:"tau failed" /C:"illegal" /C:"SPARSE" /C:"STAGED" /C:"greedy ids" logs\tau10k.txt
findstr /C:"idxmask" logs\tau10k.txt
pause