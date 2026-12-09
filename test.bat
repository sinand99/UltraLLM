set FNX_ARENA_PIN_GIB=
set FNX_PIN_HEADROOM_GIB=
for %R in (1 2 3) do bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 > logs\rev_%R.txt 2>&1
findstr /C:"cudaHostRegister=" /C:"tail locked" /C:"step dense" /C:"KL(" logs\rev_*.txt
pause