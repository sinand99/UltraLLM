cd /d D:\dev\proj\personal\UltraLLM
set FNX_GEMM_T_SHEXP=1
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 8 --max-ctx 4096 > logs\gtsh.txt 2>&1
set FNX_GEMM_T_SHEXP=
findstr /C:"gemm_t" /C:"multi_t" /C:"step dense" /C:"greedy ids" logs\gtsh.txt
pause