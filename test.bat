cd /d D:\dev\proj\personal\UltraLLM
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 8 --max-ctx 4096 > logs\resv.txt 2>&1
findstr /C:"workspaces reserved" /C:"dense_prewarm" /C:"head: resident" /C:"gpu_reserve_all" /C:"whole arena registered" /C:"gemm_t" /C:"nat_upload" /C:"moe grp:" /C:"fa2:" /C:"vramFree" /C:"step dense" /C:"greedy ids" logs\resv.txt
pause