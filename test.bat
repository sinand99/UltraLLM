cd /d D:\dev\proj\personal\UltraLLM
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 8 --max-ctx 4096 > logs\softws.txt 2>&1
findstr /C:"VirtualAlloc" /C:"registered" /C:"right after register" /C:"write complete" /C:"tail locked" /C:"moe grp:" /C:"step dense" /C:"greedy ids" logs\softws.txt
pause