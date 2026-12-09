set FNX_ARENA_PIN_GIB=0
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 8 --cached --max-ctx 4096 > logs\cache_nopin.txt 2>&1
set FNX_ARENA_PIN_GIB=
findstr /C:"moe cache:" /C:"moe slab:" /C:"kind=Q6_K" /C:"resident=" /C:"step dense" logs\cache_nopin.txt
pause