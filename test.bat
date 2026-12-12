cd /d D:\dev\proj\personal\UltraLLM
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 8 --max-ctx 4096 > logs\evpool.txt 2>&1
findstr /C:"workspaces reserved" /C:"R table" /C:"moe grp:" /C:"fa2:" /C:"gemm_t" /C:"vramFree" /C:"step dense" /C:"greedy ids" logs\evpool.txt
pause