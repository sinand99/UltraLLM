cd /d D:\dev\proj\personal\UltraLLM
set FNX_ARENA_PIN_GIB=8
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 8 --max-ctx 4096 > logs\pin8.txt 2>&1
set FNX_ARENA_PIN_GIB=
findstr /C:"cudaHostRegister=" /C:"pcie tier:" /C:"vramFree" /C:"GPU native:" /C:"step dense" /C:"greedy ids" logs\pin8.txt
pause