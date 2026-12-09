set FNX_PIN_HEADROOM_GIB=-1
set FNX_ARENA_PIN_GIB=12
set FNX_PIN_CEILING_MIB=12288
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 > logs\rel12b.txt 2>&1
set FNX_ARENA_PIN_GIB=14
set FNX_PIN_CEILING_MIB=14336
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 > logs\rel14b.txt 2>&1
set FNX_ARENA_PIN_GIB=
set FNX_PIN_CEILING_MIB=
set FNX_PIN_HEADROOM_GIB=
findstr /C:"budget clamped" /C:"cudaHostRegister=" /C:"CUDA init failed" /C:"KL(" logs\rel12b.txt logs\rel14b.txt
pause