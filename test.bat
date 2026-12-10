cd /d D:\dev\proj\personal\UltraLLM
set FNX_CORE_LADDER=1
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 8 --cached --max-ctx 4096 --chunk 2048 > logs\ladder.txt 2>&1
set FNX_CORE_LADDER=
findstr /C:"core ladder" /C:"core chunk" /C:"moe cache:" /C:"moe slab:" /C:"step dense" /C:"residency risk" logs\ladder.txt
pause