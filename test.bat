cd /d D:\dev\proj\personal\UltraLLM
set FNX_VRAM_RESERVE_MIB=768
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 32 --cached --max-ctx 4096 > logs\res768.txt 2>&1
set FNX_VRAM_RESERVE_MIB=1024
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 32 --cached --max-ctx 4096 > logs\res1024.txt 2>&1
set FNX_VRAM_RESERVE_MIB=1536
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 32 --cached --max-ctx 4096 > logs\res1536.txt 2>&1
set FNX_VRAM_RESERVE_MIB=
findstr /C:"moe cache:" /C:"moe slab:" /C:"vramFree" /C:"step dense" logs\res768.txt logs\res1024.txt logs\res1536.txt
pause