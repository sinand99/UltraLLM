cd /d D:\dev\proj\personal\UltraLLM
set FNX_CORE_CHUNK=2048
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 8 --max-ctx 4096 > logs\borrow2.txt 2>&1
set FNX_CORE_CHUNK=
findstr /C:"borrow" /C:"REFUSED" /C:"moe staging" /C:"moe cache:" /C:"step dense" /C:"greedy ids" logs\borrow2.txt
pause