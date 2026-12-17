cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_DIAG=1
set FNX_GDN_DEV=1
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --max-ctx 4096 --chunk 512 > logs\gdnT.txt 2>&1
set FNX_GDN_DEV=
findstr /C:"gdn chainT" /C:"gemm_t_dev" /C:"greedy ids" logs\gdnT.txt
findstr /C:"PREFILL" logs\gdnT.txt | findstr /C:"gdn="
findstr /C:"sub ms: gdn" logs\gdnT.txt
pause