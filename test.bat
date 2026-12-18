cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_DIAG=1
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --greedy 4 --max-ctx 4096 > logs\dcur_alloc.txt 2>&1
findstr /C:"d_cur_reserve" /C:"workspaces reserved" logs\dcur_alloc.txt
pause