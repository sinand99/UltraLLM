cd /d D:\dev\proj\personal\UltraLLM
set FNX_GEMM_T=1
set FNX_GEMM_T_SSMOUT=0
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 8 --max-ctx 4096 > logs\gemmt.txt 2>&1
set FNX_GEMM_T=
findstr /C:"gemm_t" /C:"step dense" /C:"merged" /C:"greedy ids" /C:"max_rms" logs\gemmt.txt
pause