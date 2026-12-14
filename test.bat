set FNX_CUDA_PROBE=1
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 8 --max-ctx 4096 > logs\prefault.txt 2>&1
set FNX_CUDA_PROBE=
findstr /C:"pre-faulted" /C:"H2D" /C:"registered" /C:"pinned 144" logs\prefault.txt
pause