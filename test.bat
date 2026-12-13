cd /d D:\dev\proj\personal\UltraLLM
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 8 --max-ctx 4096 > logs\split.txt 2>&1
findstr /C:"using pre-reserved" /C:"moe cache:" /C:"hot arena:" /C:"moe grp:" /C:"fell back to CPU" /C:"moe split:" /C:"step dense" /C:"greedy ids" logs\split.txt
pause