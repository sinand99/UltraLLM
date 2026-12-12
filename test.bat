cd /d D:\dev\proj\personal\UltraLLM
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 8 --max-ctx 4096 > logs\sliced.txt 2>&1
findstr /C:"registered" /C:"REFUSED" /C:"right after register" /C:"arena write" /C:"WDDM after pin" /C:"moe cache:" /C:"moe grp:" /C:"step dense" /C:"greedy ids" logs\sliced.txt
pause