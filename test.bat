cd /d D:\dev\proj\personal\UltraLLM
set FNX_CUDA_PROBE=1
set FNX_ARENA_MONOLITHIC=0
set FNX_ARENA_SLICE_MIB=2048
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 8 --max-ctx 4096 > logs\sliced2.txt 2>&1
set FNX_ARENA_MONOLITHIC=
set FNX_ARENA_SLICE_MIB=
set FNX_CUDA_PROBE=
findstr /C:"registered" /C:"H2D" /C:"moe cache:" /C:"self-check" /C:"fell back" /C:"greedy ids" logs\sliced2.txt
pause