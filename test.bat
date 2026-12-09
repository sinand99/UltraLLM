set FNX_PIN_HEADROOM_GIB=-1
set FNX_ARENA_PIN_GIB=44
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 > logs\ple44.txt 2>&1
set FNX_ARENA_PIN_GIB=
set FNX_PIN_HEADROOM_GIB=
findstr /C:"views released" /C:"views restored" /C:"cudaHostRegister=" /C:"tail locked" /C:"CUDA init failed" /C:"KL(" logs\ple44.txt
pause